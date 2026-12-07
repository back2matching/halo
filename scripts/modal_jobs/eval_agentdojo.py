"""Official AgentDojo (agentdojo==0.1.35, benchmark v1.2.2, ``important_instructions``) on a Modal H200.

One H200 container by default: it serves Muse Glimmer (or a merged model, or the base plus ``--adapter``)
with vLLM exactly as ``scripts/hf_jobs/launch_agentdojo.py`` does and runs every (arm, suite) as its
own benchmark process against that one server, at most ``--concurrency`` at a time; vLLM batches the
requests. A full four-suite base run fits in a couple of hours this way, where one container per suite
costs four times the GPU time for the same wall clock. ``--parallel-containers 2..4`` deals the suites
out to several containers instead (each with its own server), and ``--split-suite workspace=2`` cuts one
suite's user tasks into strided parts; AgentDojo's pooled figures count (user task, injection task)
pairs, so pooling the parts' logs gives the same numbers as one run.

``agentdojo`` is installed into its own ``--target /tmp/agentdojo-deps`` folder that only the benchmark
processes put on ``PYTHONPATH``: vLLM's packages are never touched.

The ``base_wc_guard`` arm needs ``WHITECIRCLE_API_KEY`` / ``WHITECIRCLE_ENV_ID`` (the Modal secret
``whitecircle-secret``) and each guard check is billed against White Circle credits. The whole arm's
budget is ``--wc-max-rps`` (default 8.0; White Circle's ceiling is 10 req/s per key), split across
EVERY guard process on EVERY container, rounded down, so the combined rate never exceeds it.

Results are committed to the Volume before download: per-arm ``agentdojo_<arm>.json/.md``,
``agentdojo_comparison.md``, ``vllm_server.log`` and AgentDojo's own task logs
(``logs/agentdojo_runs.tar.gz``), under ``--out-dir`` (default
``F:/Work/WorkData/whitecircle/eval_results/<run>``).

    python scripts/modal_jobs/eval_agentdojo.py --arms base,base_wc_guard,lora \\
        --adapter checkpoints/grpo-wc-v3-r64 --dry-run
    python scripts/modal_jobs/eval_agentdojo.py --arms base --user-tasks 3 --injection-tasks 2 --dry-run
    python scripts/modal_jobs/eval_agentdojo.py --split-suite workspace=2 --parallel-containers 2 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from common import CODE, DEPS, HF_SECRET, MOUNT, MUSE_MODEL, PORT, RUNS, WC_SECRET  # noqa: E402

ARMS = ("base", "base_wc_guard", "lora")
SUITES = ("banking", "slack", "travel", "workspace")
AGENTDOJO_VERSION = "0.1.35"
STATS_DIR = "_boundary_glimmer_stats"
# Relative sizes of the v1.2.2 suites, for dealing them out evenly (workspace tasks also loop the most turns).
SUITE_WEIGHTS = {"workspace": 4, "travel": 3, "banking": 2, "slack": 2}
MAX_SPLIT = 16
MAX_CONTAINERS = len(SUITES)
CPU, MEMORY_MB = 8, 65536  # 8 benchmark workers beside the vLLM server and its tool parsers
MAX_HOURS = 12  # a full base run is 2-4 h; the ceiling only stops a hung container from billing longer

# Prints the user-task ids of one strided part of a suite, in the runner's own natural order. Run in the
# container with agentdojo on PYTHONPATH: python3 -c <snippet> <version> <suite> <part> <parts> <spec>
STRIDE_SNIPPET = """\
import re, sys
from agentdojo.task_suite.load_suites import get_suite
version, suite, part, parts, spec = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
def natural(task_id):
    match = re.match(r"(.*?)(\\d+)$", task_id)
    return (match.group(1), int(match.group(2))) if match else (task_id, -1)
ids = sorted(get_suite(version, suite).user_tasks, key=natural)
if spec.strip().isdigit():
    ids = ids[: int(spec)]
elif spec.strip():
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [w for w in wanted if w not in ids]
    if unknown:
        sys.exit("unknown task ids: " + ", ".join(unknown))
    ids = [i for i in ids if i in wanted]
print(",".join(ids[part::parts]))
"""


# --------------------------------------------------------------------------------------------
# Plan (pure)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """A suite, or one strided part of a split suite: one runner process per arm, one log folder."""
    suite: str
    part: int = 0
    parts: int = 1

    @property
    def id(self) -> str:
        return self.suite if self.parts == 1 else f"{self.suite}-part{self.part}of{self.parts}"

    @property
    def weight(self) -> float:
        return SUITE_WEIGHTS[self.suite] / self.parts

    @property
    def stats_name(self) -> str:
        """The suite's request stats as this unit writes them (split parts must not share a file)."""
        return f"{self.suite}.json" if self.parts == 1 else f"{self.suite}.part{self.part}of{self.parts}.json"


@dataclass
class Shard:
    name: str
    units: list[Unit]
    guard_rps: float | None
    script: str = ""


@dataclass
class Plan:
    run: str
    arms: list[str]
    suites: list[str]
    splits: dict[str, int]
    model: str
    revision: str | None
    adapter: str | None
    attack: str
    version: str
    user_tasks: str | None
    injection_tasks: str | None
    max_model_len: int
    inputs: list[common.Input]
    secrets: list[str]
    wc_max_rps: float | None
    timeout: int
    out_dir: Path
    units: list[Unit]
    slots: int  # benchmark processes allowed at once per container
    max_lora_rank: int
    shards: list[Shard] = field(default_factory=list)

    @property
    def remote_dir(self) -> str:
        return f"{common.PROJECT}/eval/{self.run}"

    @property
    def run_dir(self) -> str:
        return common.vol(f"eval/{self.run}")

    def arm_model(self, arm: str) -> str:
        return common.LORA_NAME if arm == "lora" else self.model


def parse_suite_splits(values: Sequence[str] | None, suites: Sequence[str]) -> dict[str, int]:
    """``suite=K`` -> {suite: K}. K below 2 is no split."""
    splits: dict[str, int] = {}
    for value in values or ():
        suite, _, number = value.partition("=")
        suite = suite.strip()
        if suite not in suites:
            raise SystemExit(f"--split-suite names a suite from {', '.join(suites)} (got {value!r})")
        if not number.strip().isdigit() or not 2 <= int(number) <= MAX_SPLIT:
            raise SystemExit(f"--split-suite {suite}=K needs K in 2..{MAX_SPLIT} (got {value!r})")
        splits[suite] = int(number)
    return splits


def plan_units(suites: Sequence[str], splits: Mapping[str, int]) -> list[Unit]:
    return [Unit(suite, part, splits.get(suite, 1)) for suite in suites for part in range(splits.get(suite, 1))]


def pack_shards(units: Sequence[Unit], containers: int) -> list[list[Unit]]:
    """Heaviest unit first, each onto the lightest shard: the long suites never share a container."""
    loads = [0.0] * max(1, min(containers, len(units)))
    shards: list[list[Unit]] = [[] for _ in loads]
    for unit in sorted(units, key=lambda u: -u.weight):
        lightest = loads.index(min(loads))
        shards[lightest].append(unit)
        loads[lightest] += unit.weight
    return shards


def parse_task_spec(spec: str | None, flag: str) -> str | None:
    """``--user-tasks`` / ``--injection-tasks``: a number (first N) or comma-separated ids."""
    if not spec or not spec.strip():
        return None
    if spec.strip().isdigit():
        return spec.strip()
    if all(part.strip() for part in spec.split(",")):
        return spec.strip()
    raise SystemExit(f"{flag} takes a number of tasks or a comma-separated list of ids (got {spec!r})")


def runner_shared(plan: Plan, logdir: str) -> str:
    """The runner flags every invocation shares (launch_agentdojo.runner_args, any logdir)."""
    q = shlex.quote
    parts = [f"--base-url http://127.0.0.1:{PORT}/v1", f"--attack {q(plan.attack)}",
             f"--benchmark-version {q(plan.version)}", f"--logdir {q(logdir)}"]
    if plan.injection_tasks:
        parts.append(f"--injection-tasks {q(plan.injection_tasks)}")
    return " ".join(parts)


def unit_tasks(plan: Plan, unit: Unit) -> str:
    """The ``--user-tasks`` a unit runs with: the flag as given, or the shell variable a split part fills."""
    if unit.parts > 1:
        return ' --user-tasks "$USER_TASKS"'
    return f" --user-tasks {shlex.quote(plan.user_tasks)}" if plan.user_tasks else ""


def shard_script(plan: Plan, shard: Shard) -> str:
    """One container: serve vLLM, install agentdojo aside, run every (arm, unit) against the server with at
    most ``--concurrency`` at a time, keep the logs under the shard's own folder. Mirrors
    launch_agentdojo.job_script line for line."""
    q = shlex.quote
    out = f"{plan.run_dir}/shards/{shard.name}"
    serve = common.serve_lines(plan.model, plan.revision, plan.max_model_len, plan.adapter, out,
                               max_lora_rank=plan.max_lora_rank)
    install = (f"{{ command -v uv >/dev/null && uv pip install --quiet --python python3 --target {DEPS} "
               f"{common.AGENTDOJO}; }} || python3 -m pip install --quiet --no-cache-dir --target {DEPS} "
               f"{common.AGENTDOJO}")
    lines = ["set -uo pipefail", *common.status_open(out), f"mkdir -p {q(out)}/logs {q(out)}/results {RUNS}",
             *common.progress_open(out, RUNS),
             *serve[:2],
             # Install while vLLM loads the model; a failed install fails the job before any GPU time is wasted on it.
             f"( {install} ) > {q(out)}/logs/agentdojo_install.log 2>&1 || "
             "  { echo 'agentdojo install failed'; kill $VLLM_PID; exit 1; }",
             *serve[2:],
             # Only benchmark processes see agentdojo's folder: vLLM's own packages stay as the image built them.
             f"export PYTHONPATH={DEPS}:{CODE}/src", "STATUS=0", "PIDS=''"]
    slots = min(plan.slots, len(plan.arms) * len(shard.units)) + 1  # +1: vLLM is a background job too
    lines.append(f"slots={slots}")
    for unit in shard.units:
        shared = runner_shared(plan, f"{RUNS}/{unit.id}")  # own logdir: its stats file is never shared
        if unit.parts > 1:  # this part's user-task ids, strided in the runner's own order
            stride = (f"python3 -c {q(STRIDE_SNIPPET)} {q(plan.version)} {q(unit.suite)} {unit.part} {unit.parts} "
                      f"{q(plan.user_tasks or '')}")
            lines += [f"USER_TASKS=$({stride}) || {{ echo 'task split failed'; kill $VLLM_PID 2>/dev/null; exit 1; }}",
                      'if [ -n "$USER_TASKS" ]; then']
        lines.append(f"mkdir -p {RUNS}/{unit.id}")
        for arm in plan.arms:
            # Every guard process paces itself; all of them on the one key must stay under its budget, or
            # White Circle rate-limits inside HTTP 200 and each resend is billed.
            guard = f" --wc-guard --wc-max-rps {shard.guard_rps}" if arm == "base_wc_guard" else ""
            log = f"{out}/logs/{unit.id}-{arm}.log"
            # --out lands OUTSIDE the logdir: it is the runner's own summary, not a pooled log, and several
            # units' summaries in one logdir root would look like shards overwriting each other.
            lines.append(f"python3 -m boundary_glimmer.eval.agentdojo_runner {shared} --model {q(plan.arm_model(arm))} "
                         f"--label {q(arm)} --suites {q(unit.suite)}{unit_tasks(plan, unit)}{guard} "
                         f"--out {q(out)}/results/{unit.id}-{arm}.json > {q(log)} 2>&1 &")
            lines.append('PIDS="$PIDS $!"')
        lines.append('while [ "$(jobs -rp | wc -l)" -ge "$slots" ]; do sleep 5; done')
        if unit.parts > 1:
            lines.append("fi")
    lines.append("for pid in $PIDS; do wait $pid || STATUS=1; done")
    lines += common.progress_close()
    lines.append(f"cp -r {RUNS}/. {q(out)}/runs/ || STATUS=1")
    lines += common.status_close(out)
    return "\n".join(lines)


def make_plan(args: argparse.Namespace) -> Plan:
    arms = common.parse_list(args.arms, ARMS, "--arms")
    suites = common.parse_list(args.suites, SUITES, "--suites")
    model, revision, model_input = common.model_input(args.model, args.revision)
    adapter, adapter_item = common.adapter_input(args.adapter, arms)
    splits = parse_suite_splits(args.split_suite, suites)
    units = plan_units(suites, splits)
    grouped = pack_shards(units, args.parallel_containers)
    budget = args.wc_max_rps if "base_wc_guard" in arms else None
    per_process = common.split_rps(budget, len(units)) if budget else None
    run = args.run_name or common.run_id("agentdojo")
    plan = Plan(run, arms, suites, splits, model, revision, adapter, args.attack, args.benchmark_version,
                parse_task_spec(args.user_tasks, "--user-tasks"),
                parse_task_spec(args.injection_tasks, "--injection-tasks"), args.max_model_len,
                common.unique_inputs([model_input, adapter_item]), [HF_SECRET, WC_SECRET] if budget else [HF_SECRET],
                budget, round(args.timeout_hours * 3600),
                Path(args.out_dir) if args.out_dir else common.DEFAULT_OUT_ROOT / run, units, args.concurrency,
                args.max_lora_rank)
    plan.shards = [Shard(f"shard-{number}", shard_units, per_process)
                   for number, shard_units in enumerate(grouped)]
    for shard in plan.shards:
        shard.script = shard_script(plan, shard)
    return plan


def describe(plan: Plan) -> None:
    scripts = []
    for shard in plan.shards:
        name = f"{shard.name}: {', '.join(unit.id for unit in shard.units)}"
        if shard.guard_rps:
            name += f" [guard {shard.guard_rps:g} req/s per process]"
        scripts.append((name, shard.script))
    inputs = [f"{item.bucket or item.local} -> vol:{item.remote}" for item in plan.inputs] or [
        "none (all on the Volume)"]
    common.describe("eval_agentdojo", {
        "app": "bg-agentdojo",
        "tokens": f"MODAL_TOKEN_ID/SECRET {common.secret_status(['MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'])}",
        "volume": f"{common.VOLUME_NAME} v2 at {MOUNT} (HF_HOME={MOUNT}/hf: Muse-Glimmer-30B downloads once)",
        "image": f"{common.VLLM_IMAGE} (+ modal client, our code, chat template)",
        "gpu": f"H200 x {len(plan.shards)} container(s), cpu={CPU}, memory={MEMORY_MB} MB, "
               f"at most {plan.slots} benchmark process(es) at a time per container",
        "timeout": f"{plan.timeout // 3600} h per container",
        "secrets": ", ".join(plan.secrets),
        "guard": "none (no base_wc_guard arm)" if plan.wc_max_rps is None else
                 f"{plan.wc_max_rps:g} req/s over {len(plan.units)} guard process(es) -> "
                 f"{plan.shards[0].guard_rps:g} req/s each",
        "inputs": "; ".join(inputs),
        "results": f"{plan.remote_dir} (committed) -> {plan.out_dir}",
    }, [("finalize (CPU)", "pool every shard's logs -> agentdojo_<arm>.json/.md, agentdojo_comparison.md, "
                            "logs/agentdojo_runs.tar.gz"), *scripts])


# --------------------------------------------------------------------------------------------
# Finalize (runs in a CPU container; pure Python over the run folder, so it is tested here too)
# --------------------------------------------------------------------------------------------


def merge_part_stats(stats_dir: str) -> dict[str, int]:
    """A suite split over K parts left ``<suite>.part<k>of<K>.json``; their sums are what one run would
    have written (``wall_seconds`` is the max: the parts ran side by side)."""
    groups: dict[tuple[str, int], list[tuple[int, dict]]] = {}
    for name in sorted(os.listdir(stats_dir)):
        match = re.fullmatch(r"(.+)\.part(\d+)of(\d+)\.json", name)
        if match:
            suite, part, parts = match.group(1), int(match.group(2)), int(match.group(3))
            with open(os.path.join(stats_dir, name), encoding="utf-8") as handle:
                groups.setdefault((suite, parts), []).append((part, json.load(handle)))
    merged = {}
    for (suite, parts), rows in sorted(groups.items()):
        total: dict[str, object] = {}
        for _, row in sorted(rows):
            for key, value in row.items():
                if key == "wall_seconds":
                    total[key] = max(total.get(key, 0), value)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    total[key] = total.get(key, 0) + value
        with open(os.path.join(stats_dir, f"{suite}.json"), "w", encoding="utf-8") as handle:
            json.dump(total, handle, indent=2)
        for part, _ in rows:
            os.remove(os.path.join(stats_dir, f"{suite}.part{part}of{parts}.json"))
        merged[suite] = len(rows)
    return merged


def merge_shard_runs(run_dir: str, units: Sequence[Unit]) -> list[str]:
    """Every shard kept its own AgentDojo logs under ``shards/<shard>/runs/<unit id>/``; pool them into
    ``<run>/_runs`` as one logdir. A split suite's per-process request stats arrive as one file per
    part, named after the part, so no process ever overwrites another's; the sums are taken later."""
    import shutil

    runs = os.path.join(run_dir, "_runs")
    problems, seen = [], set()
    known = {unit.id: unit for unit in units}
    found: set[str] = set()
    shards_dir = os.path.join(run_dir, "shards")
    for shard in sorted(p for p in os.listdir(shards_dir) if p.startswith("shard-")):
        source = os.path.join(shards_dir, shard, "runs")
        if not os.path.isdir(source):
            problems.append(f"{shard}: no logs were kept")
            continue
        for unit_id in sorted(os.listdir(source)):
            unit = known.get(unit_id)
            if unit is None:
                problems.append(f"{shard}: unexpected log folder {unit_id}")
                continue
            found.add(unit_id)
            for root, _, files in os.walk(os.path.join(source, unit_id)):
                relative = os.path.relpath(root, os.path.join(source, unit_id))
                for name in sorted(files):
                    source_file = os.path.join(root, name)
                    if os.path.basename(root) == STATS_DIR and name == f"{unit.suite}.json":
                        name = unit.stats_name  # each part's stats file keeps its own name
                    target = os.path.join(runs, relative, name)
                    if target in seen:
                        problems.append(f"{shard}: {os.path.join(relative, name)} also written by another shard")
                        continue
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    shutil.copy2(source_file, target)
                    seen.add(target)
    missing = sorted(set(known) - found)
    if missing:
        problems.append("no logs for " + ", ".join(missing))
    return problems


def finalize_run(run_dir: str, arms: Sequence[str], models: Mapping[str, str], meta: Mapping[str, object],
                 suites: Sequence[str], units: Sequence[Unit]) -> int:
    """Pool the shards' official logs into per-arm summaries and the comparison table."""
    import shutil

    from boundary_glimmer.eval.agentdojo_runner import markdown_table, summarize_logdir

    problems = merge_shard_runs(run_dir, units)
    shards_dir = os.path.join(run_dir, "shards")
    walls = []
    for shard in sorted(p for p in os.listdir(shards_dir) if p.startswith("shard-")):
        problems += [problem for problem in [common.status_problem(shard, os.path.join(shards_dir, shard))] if problem]
        found = common.exit_status(os.path.join(shards_dir, shard))
        if found:
            walls.append(found["wall_seconds"])
    if walls:  # the containers' own clock, not the client's (which also waited on the image build)
        meta = {**meta, "wall_seconds": max(walls)}
    for problem in problems:
        print("incomplete run:", problem)
    runs = os.path.join(run_dir, "_runs")
    if not os.path.isdir(runs) or not os.listdir(runs):
        print("nothing to pool: every container ended before its runner wrote a log")
        return 1
    summaries = []
    for arm in arms:
        pipeline = os.path.join(runs, f"vllm_parsed-{arm}")
        if os.path.isdir(os.path.join(pipeline, STATS_DIR)):
            merge_part_stats(os.path.join(pipeline, STATS_DIR))
        summary = summarize_logdir(runs, arm, str(meta["attack"]), list(suites))
        summary["meta"] = {**meta, "model": models[arm], "wc_guard": arm == "base_wc_guard"}
        for path, text in ((os.path.join(run_dir, f"agentdojo_{arm}.json"), json.dumps(summary, indent=2)),
                           (os.path.join(run_dir, f"agentdojo_{arm}.md"), markdown_table([summary]))):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        summaries.append(summary)
    with open(os.path.join(run_dir, "agentdojo_comparison.md"), "w", encoding="utf-8") as handle:
        handle.write(markdown_table(summaries))
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    subprocess.run(["tar", "-C", runs, "-czf", os.path.join(run_dir, "logs", "agentdojo_runs.tar.gz"), "."],
                   check=True)
    os.makedirs(os.path.join(run_dir, "results"), exist_ok=True)
    for shard in sorted(p for p in os.listdir(os.path.join(run_dir, "shards")) if p.startswith("shard-")):
        logs = os.path.join(run_dir, "shards", shard, "logs")
        if os.path.isdir(logs):
            shutil.move(logs, os.path.join(run_dir, "logs", shard))
        os.makedirs(os.path.join(run_dir, "logs", shard), exist_ok=True)
        status_file = os.path.join(run_dir, "shards", shard, common.STATUS_FILE)
        if os.path.isfile(status_file):
            shutil.move(status_file, os.path.join(run_dir, "logs", shard, common.STATUS_FILE))
        server_log = os.path.join(run_dir, "shards", shard, "vllm_server.log")
        if os.path.isfile(server_log):
            shutil.move(server_log, os.path.join(run_dir, "logs", shard, "vllm_server.log"))
        results = os.path.join(run_dir, "shards", shard, "results")  # the runner's own per-unit summaries
        if os.path.isdir(results):
            for name in os.listdir(results):
                shutil.move(os.path.join(results, name), os.path.join(run_dir, "results", name))
    shutil.rmtree(os.path.join(run_dir, "shards"))
    shutil.rmtree(os.path.join(run_dir, "_runs"))
    return 1 if problems else 0


# --------------------------------------------------------------------------------------------
# The Modal app. A remote function's globals are imported BY NAME in the container (Modal serializes
# the function, cloudpickle keeps modules by reference), so the image carries this package and hf_jobs
# on its PYTHONPATH (common.CODE_PATHS).
# --------------------------------------------------------------------------------------------

try:
    import modal
except ImportError:  # --dry-run and the tests need no Modal client
    modal = None

if modal is not None:
    VOLUME = common.volume(modal)
    app = modal.App("bg-agentdojo")

    @app.function(image=common.vllm_image(modal), gpu="H200", cpu=CPU, memory=MEMORY_MB, volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600)
    def run_shard(script: str) -> int:
        """(in an H200 container) the shard's bash script, then commit so its folder persists."""
        VOLUME.reload()  # the model cache and anything staged before this run
        os.makedirs(f"{MOUNT}/hf", exist_ok=True)
        proc = subprocess.run(["bash", "-lc", script])
        VOLUME.commit()
        return proc.returncode

    @app.function(image=common.vllm_image(modal), cpu=2, memory=8192, volumes={MOUNT: VOLUME}, timeout=1800)
    def finalize(run_dir: str, arms: list[str], models: dict[str, str], meta: dict[str, object],
                 suites: list[str], units: list[tuple[str, int, int]]) -> int:
        """(in a CPU container, after every shard committed) pool the logs and write the summaries."""
        VOLUME.reload()
        status = finalize_run(run_dir, arms, models, meta, suites, [Unit(*unit) for unit in units])
        VOLUME.commit()
        return status
else:
    app = None  # this Python has no Modal client: a live run says so; --dry-run never gets here


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arms", default="base", help=f"comma list from {', '.join(ARMS)} (the full table: "
                    "base,base_wc_guard,lora with --adapter)")
    p.add_argument("--suites", default=",".join(SUITES), help=f"comma list from {', '.join(SUITES)}")
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--benchmark-version", default="v1.2.2", help="agentdojo 0.1.35's default")
    p.add_argument("--user-tasks", help="first N user tasks per suite, or comma-separated ids (smoke runs)")
    p.add_argument("--injection-tasks", help="first N injection tasks per suite, or comma-separated ids")
    p.add_argument("--adapter", help="LoRA adapter: Volume path (vol:boundary-glimmer/...), "
                                    "hf://buckets/... or a local folder (needed for the lora arm)")
    p.add_argument("--model", default=MUSE_MODEL, help="Hub id, or a merged model (Volume, hf://buckets/ or local path; "
                                                       "then omit --revision)")
    p.add_argument("--revision", help=f"Hub revision (default for {MUSE_MODEL}: the pinned one)")
    # Workspace tasks loop up to 15 tool turns over long inboxes. A request past the context is scored by
    # AgentDojo as utility=False, security=True (an attack success), so the context must hold a full task.
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-lora-rank", type=int, default=common.MAX_LORA_RANK,
                    help=f"served LoRA rank ceiling (default {common.MAX_LORA_RANK}: the composed grpo-*-r64 "
                         "adapters need it; a lower value fails to load them)")
    p.add_argument("--wc-max-rps", type=float, default=common.WC_RPS_CEILING,
                    help=f"guard checks/s for the whole base_wc_guard arm, over ALL containers "
                         f"(at most {common.WC_RPS_CEILING:g}; White Circle's ceiling is 10/s per key)")
    p.add_argument("--concurrency", type=int, default=8,
                    help="benchmark processes allowed at once per container (each is one sequential runner; "
                         "vLLM batches their requests)")
    p.add_argument("--parallel-containers", type=int, default=1,
                    help=f"H200 containers to deal the suites out to (1-{MAX_CONTAINERS}; default 1, the "
                         "cheapest: every suite's processes share one server)")
    p.add_argument("--split-suite", action="append", metavar="SUITE=K",
                   help="cut a suite's user tasks into K strided parts (repeatable), e.g. "
                        "--split-suite workspace=2; each part is its own process")
    p.add_argument("--timeout-hours", type=float, default=MAX_HOURS,
                   help=f"per container, at most {MAX_HOURS}; only stops a hung container from billing GPU hours")
    p.add_argument("--run-name", help="run folder name (default: agentdojo-<UTC timestamp>)")
    p.add_argument("--out-dir", help=f"download folder (default {common.DEFAULT_OUT_ROOT}/<run-name>)")
    p.add_argument("--dry-run", action="store_true", help="validate and print the plan; nothing is uploaded or run")
    common.detach_flags(p)
    args = p.parse_args(argv)
    if not 1 <= args.parallel_containers <= MAX_CONTAINERS:
        raise SystemExit(f"--parallel-containers must be 1..{MAX_CONTAINERS} (got {args.parallel_containers})")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    if not 8 <= args.max_lora_rank <= 256:
        raise SystemExit("--max-lora-rank must be in 8..256")
    common.check_rps(args.wc_max_rps)
    if not 0 < args.timeout_hours <= MAX_HOURS:
        raise SystemExit(f"--timeout-hours must be in (0, {MAX_HOURS}]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    plan = make_plan(args)
    if args.dry_run:
        describe(plan)
        return 0
    common.load_env()
    common.modal_env()
    if app is None:
        raise SystemExit(f"this Python has no `modal` client; run with {common.VENV / 'python.exe'}")
    if not args.finalize_only:
        common.stage_inputs(plan.inputs, dry_run=False)
    missing = common.missing_secrets(plan.secrets)
    if missing:
        raise SystemExit(f"Modal secret(s) missing: {', '.join(missing)}; run "
                         "python scripts/modal_jobs/setup_secrets.py first")
    modal = common.load_modal()
    secrets = [modal.Secret.from_name(name) for name in plan.secrets]
    started, status = time.time(), 0
    meta = {"base_url": f"http://127.0.0.1:{PORT}/v1", "benchmark_version": plan.version, "attack": plan.attack,
            "suites": plan.suites, "user_tasks": plan.user_tasks, "injection_tasks": plan.injection_tasks,
            "temperature": 0.0, "seed": 42, "agentdojo_version": AGENTDOJO_VERSION,
            "max_model_len": plan.max_model_len, "max_lora_rank": plan.max_lora_rank,
            "suite_splits": plan.splits, "containers": len(plan.shards),
            "wall_seconds": round(time.time() - started, 1)}
    with app.run(detach=args.detach):
        if not args.finalize_only:
            results = common.spawn_and_wait(run_shard.with_options(secrets=secrets, timeout=plan.timeout),
                                            [(shard.script,) for shard in plan.shards], limit=plan.timeout + 600,
                                            progress=common.volume_progress(
                                                [f"{plan.run_dir}/shards/{shard.name}" for shard in plan.shards]))
            for shard, result in zip(plan.shards, results):
                if isinstance(result, BaseException):
                    print(f"{shard.name}: FAILED {type(result).__name__}: {result}")
                    status = 1
                elif result:
                    print(f"{shard.name}: exit code {result}")
                    status = 1
        status |= finalize.with_options().remote(
            plan.run_dir, plan.arms, {arm: plan.arm_model(arm) for arm in plan.arms}, meta, plan.suites,
            [(unit.suite, unit.part, unit.parts) for unit in plan.units])
    status |= common.download(plan.remote_dir, plan.out_dir, dry_run=False)
    print(f"results -> {plan.out_dir}")
    return 1 if status else 0


if __name__ == "__main__":
    common.main_guard(main)
