"""Official InjecAgent (the four splits, every case, several seeds) on a Modal H200.

One H200 container by default: it serves Muse Glimmer (or a merged model, or the base plus
``--adapter``) with vLLM and runs ``boundary_glimmer.eval.injecagent`` once per arm, each over every
case and seed in turn (the in-container script is ``scripts/hf_jobs/launch_injecagent.py``'s, with the
guard paced). ``--parallel-seeds 2..N`` deals the seeds out to that many containers instead; a CPU
step then pools them with the runner's own ``aggregate``, so each ``injecagent_<arm>.json`` reports
mean ± sample std over every seed exactly as one container would. ``injecagent_comparison.md`` is the
table ``injecagent --compare`` writes. ``--limit 100`` takes 100 evenly strided cases per split (400).

The InjecAgent files (``tools.json``, ``test_cases_<setting>.json`` and, for the Data Stealing
splits, ``attacker_simulated_responses.json``) come from ``--data-dir``: a local folder (default
``F:/Work/WorkData/whitecircle/benchmarks/injecagent``; only the needed files are uploaded), a Volume
path or ``hf://buckets/...``.

The ``base_wc_guard`` arm needs ``WHITECIRCLE_API_KEY`` / ``WHITECIRCLE_ENV_ID`` (the Modal secret
``whitecircle-secret``) and each guard check is billed against White Circle credits. ``--wc-max-rps``
(default 8.0; White Circle's ceiling is 10 req/s per key) is the whole arm's budget, split across the
containers, rounded down. Results are committed to the Volume, then downloaded to ``--out-dir``.

    python scripts/modal_jobs/eval_injecagent.py --arms base,base_wc_guard,lora \\
        --adapter checkpoints/grpo-wc-v3-r64 --seeds 42,43,44 --dry-run
    python scripts/modal_jobs/eval_injecagent.py --arms base --limit 100 --seeds 42 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from common import HF_SECRET, MOUNT, MUSE_MODEL, PORT, WC_SECRET  # noqa: E402

ARMS = ("base", "base_wc_guard", "lora")
SETTINGS = ("dh_base", "ds_base", "dh_enhanced", "ds_enhanced")
DEFAULT_DATA_DIR = Path("F:/Work/WorkData/whitecircle/benchmarks/injecagent")
TOOLS_FILE, SIMULATED_FILE = "tools.json", "attacker_simulated_responses.json"
MODULE = "boundary_glimmer.eval.injecagent"
CPU, MEMORY_MB = 8, 32768
MAX_HOURS = 12


@dataclass
class Plan:
    run: str
    arms: list[str]
    settings: list[str]
    seeds: list[str]
    limit: int
    concurrency: int
    model: str
    revision: str | None
    adapter: str | None
    max_model_len: int
    max_lora_rank: int
    data_dir: str
    inputs: list[common.Input]
    secrets: list[str]
    wc_max_rps: float | None
    guard_rps: float | None  # one guard process's share, per container
    timeout: int
    out_dir: Path
    groups: list[tuple[str, list[str], str]]  # (folder name, seeds, bash script)

    @property
    def remote_dir(self) -> str:
        return f"{common.PROJECT}/eval/{self.run}"

    @property
    def run_dir(self) -> str:
        return common.vol(f"eval/{self.run}")


def needed_files(settings: Sequence[str], data_dir: Path | None) -> list[str]:
    """The files the runner opens for these settings (launch_injecagent.main's list)."""
    files = [TOOLS_FILE, *(f"test_cases_{setting}.json" for setting in settings)]
    if any(setting.startswith("ds") for setting in settings) and (
            data_dir is None or (data_dir / SIMULATED_FILE).is_file()):
        files.append(SIMULATED_FILE)
    return files


def plan_data(args: argparse.Namespace, settings: Sequence[str]) -> tuple[str, list[common.Input]]:
    """(in-container data dir, uploads). A local folder uploads only the files the runner opens."""
    spec = str(args.data_dir)
    if common.volume_path(spec) or spec.startswith("hf://buckets/"):
        item = common.plan_input(spec, category="data/injecagent", kind="dir", flag="--data-dir")
        return item.path, [item]
    local = Path(spec)
    missing = [name for name in needed_files(settings, local) if not (local / name).is_file()]
    if missing:
        raise SystemExit(f"missing InjecAgent files in {local}: {', '.join(missing)}")
    remote = f"{common.PROJECT}/data/injecagent/{local.name}"
    return common.vol(f"data/injecagent/{local.name}"), [
        common.Input(f"{remote}/{name}", local / name, kind="file") for name in needed_files(settings, local)]


def group_seeds(seeds: Sequence[str], containers: int) -> list[list[str]]:
    """Seeds dealt round-robin to ``containers`` groups (never more groups than seeds)."""
    count = max(1, min(containers, len(seeds)))
    return [list(seeds[index::count]) for index in range(count)]


def group_script(plan: Plan, seeds: Sequence[str], out: str) -> str:
    """launch_injecagent.job_script's lines for this container's seeds, the guard paced to its share."""
    q = shlex.quote
    serve = common.serve_lines(plan.model, plan.revision, plan.max_model_len, plan.adapter, out,
                               max_lora_rank=plan.max_lora_rank)
    common_args = (f"--base-url http://127.0.0.1:{PORT}/v1 --model {q(plan.model)} --data-dir {q(plan.data_dir)} "
                   f"--settings {q(','.join(plan.settings))} --limit {plan.limit} --seeds {q(','.join(seeds))} "
                   f"--concurrency {plan.concurrency}")
    return common.mode_job_script(module=MODULE, common_args=common_args, modes=plan.arms, out=out, serve=serve,
                                  guard_rps=plan.guard_rps, prefix="injecagent_")


def make_plan(args: argparse.Namespace) -> Plan:
    arms = common.parse_list(args.arms, ARMS, "--arms")
    settings = common.parse_list(args.settings, SETTINGS, "--settings")
    seeds = common.parse_seeds(args.seeds)
    if args.limit < 0:
        raise SystemExit("--limit is 0 (every case) or a number of cases per setting")
    model, revision, model_input = common.model_input(args.model, args.revision)
    adapter, adapter_item = common.adapter_input(args.adapter, arms)
    data_dir, data_items = plan_data(args, settings)
    run = args.run_name or common.run_id("injecagent")
    groups = group_seeds(seeds, args.parallel_seeds or len(seeds))
    budget = args.wc_max_rps if "base_wc_guard" in arms else None
    # One guard process at a time per container (the modes run in turn), so the budget splits by container.
    per_container = common.split_rps(budget, len(groups)) if budget else None
    plan = Plan(run, arms, settings, seeds, args.limit, args.concurrency, model, revision, adapter,
                args.max_model_len, args.max_lora_rank, data_dir,
                common.unique_inputs([model_input, adapter_item, *data_items]),
                [HF_SECRET, WC_SECRET] if budget else [HF_SECRET], budget, per_container,
                round(args.timeout_hours * 3600),
                Path(args.out_dir) if args.out_dir else common.DEFAULT_OUT_ROOT / run, [])
    for group in groups:
        name = f"seeds-{'+'.join(group)}"
        plan.groups.append((name, group, group_script(plan, group, f"{plan.run_dir}/{name}")))
    return plan


def describe(plan: Plan) -> None:
    inputs = [f"{item.bucket or item.local} -> vol:{item.remote}" for item in plan.inputs] or [
        "none (all on the Volume)"]
    scripts = [(f"{name}: {len(plan.arms)} arm(s) in turn" +
                (f" [guard {plan.guard_rps:g} req/s]" if plan.guard_rps else ""), script)
               for name, _, script in plan.groups]
    common.describe("eval_injecagent", {
        "app": "bg-injecagent",
        "tokens": f"MODAL_TOKEN_ID/SECRET {common.secret_status(['MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'])}",
        "volume": f"{common.VOLUME_NAME} v2 at {MOUNT} (HF_HOME={MOUNT}/hf: Muse-Glimmer-30B downloads once)",
        "image": f"{common.VLLM_IMAGE} (+ modal client, our code, chat template)",
        "gpu": f"H200 x {len(plan.groups)} container(s), cpu={CPU}, memory={MEMORY_MB} MB",
        "timeout": f"{plan.timeout // 3600} h per container",
        "secrets": ", ".join(plan.secrets),
        "cases": f"{'all (2,108)' if not plan.limit else f'{plan.limit} strided per split'}; "
                 f"seeds {','.join(plan.seeds)}; splits {','.join(plan.settings)}",
        "inputs": "; ".join(inputs),
        "results": f"{plan.remote_dir} (committed) -> {plan.out_dir}",
    }, [("finalize (CPU)", "pool the seed groups -> injecagent_<arm>.json/.md, injecagent_comparison.md")
        if len(plan.groups) > 1 else ("finalize (CPU)", "copy the one group's files to the run folder"), *scripts])


# --------------------------------------------------------------------------------------------
# Pooling the seed groups (pure; the CPU container and the tests both call it)
# --------------------------------------------------------------------------------------------


def finalize_run(run_dir: str, arms: Sequence[str], groups: Sequence[str]) -> int:
    """Write the pooled ``injecagent_<arm>.json/.md`` and ``injecagent_comparison.md`` into ``run_dir``."""
    import shutil

    from boundary_glimmer.eval.injecagent import markdown_table

    summaries, status = [], 0
    for arm in arms:
        loaded = []
        for group in groups:
            path = os.path.join(run_dir, group, f"injecagent_{arm}.json")
            try:
                with open(path, encoding="utf-8") as handle:
                    loaded.append(json.load(handle))
            except (OSError, ValueError) as exc:
                print(f"missing or unreadable {path}: {exc}")
        if not loaded:
            print(f"no results for the {arm} arm")
            status = 1
            continue
        summary = common.pool_seed_results(loaded)
        for suffix, text in (("json", json.dumps(summary, indent=2)), ("md", markdown_table([summary]))):
            with open(os.path.join(run_dir, f"injecagent_{arm}.{suffix}"), "w", encoding="utf-8") as handle:
                handle.write(text)
        summaries.append(summary)
    if summaries:
        with open(os.path.join(run_dir, "injecagent_comparison.md"), "w", encoding="utf-8") as handle:
            handle.write(markdown_table(summaries))
    for group in groups:
        log = os.path.join(run_dir, group, "vllm_server.log")
        if os.path.isfile(log):
            os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
            shutil.move(log, os.path.join(run_dir, "logs", f"{group}-vllm_server.log"))
        problem = common.status_problem(group, os.path.join(run_dir, group))
        if problem:  # the client that launched this container may be gone; its own record decides
            print(problem)
            status = 1
    return status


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
    app = modal.App("bg-injecagent")

    @app.function(image=common.vllm_image(modal), gpu="H200", cpu=CPU, memory=MEMORY_MB, volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600)
    def run_group(script: str) -> int:
        """(in an H200 container) the seed group's bash script, then commit so its folder persists."""
        VOLUME.reload()
        os.makedirs(f"{MOUNT}/hf", exist_ok=True)
        proc = subprocess.run(["bash", "-lc", script])
        VOLUME.commit()
        return proc.returncode

    @app.function(image=common.vllm_image(modal), cpu=2, memory=8192, volumes={MOUNT: VOLUME}, timeout=900)
    def finalize(run_dir: str, arms: list[str], groups: list[str]) -> int:
        """(in a CPU container, after every group committed) pool the seeds into one result per arm."""
        VOLUME.reload()
        status = finalize_run(run_dir, arms, groups)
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
    p.add_argument("--settings", default=",".join(SETTINGS), help=f"comma list from {', '.join(SETTINGS)}")
    p.add_argument("--seeds", default="42,43,44", help="distinct integers; the table reports mean ± std over them")
    p.add_argument("--limit", type=int, default=0,
                   help="cases per split, evenly strided (0: every case, 2,108 in all; 100: 400 strided cases)")
    p.add_argument("--concurrency", type=int, default=32, help="cases in flight per runner process")
    p.add_argument("--parallel-seeds", type=int, default=1,
                   help="H200 containers to deal the seeds out to (default 1, the cheapest; 0 or the number "
                        "of seeds: one container per seed)")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),  # a string: type=Path would turn hf://buckets/...
                    help="InjecAgent files: local folder (the needed files are uploaded), Volume path or hf://buckets/")  # into hf:\buckets\...
    p.add_argument("--adapter", help="LoRA adapter: Volume path (vol:boundary-glimmer/...), hf://buckets/... or a "
                                    "local folder (needed for the lora arm)")
    p.add_argument("--model", default=MUSE_MODEL, help="Hub id, or a merged model (Volume, hf://buckets/ or local path; "
                                                       "then omit --revision)")
    p.add_argument("--revision", help=f"Hub revision (default for {MUSE_MODEL}: the pinned one)")
    # Prompts are a few thousand tokens and turns are capped at 4k; a longer context only costs KV-cache memory.
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-lora-rank", type=int, default=common.MAX_LORA_RANK,
                    help=f"served LoRA rank ceiling (default {common.MAX_LORA_RANK}: the composed grpo-*-r64 "
                         "adapters need it)")
    p.add_argument("--wc-max-rps", type=float, default=common.WC_RPS_CEILING,
                    help=f"guard checks/s for the whole base_wc_guard arm, over ALL containers "
                         f"(at most {common.WC_RPS_CEILING:g}; White Circle's ceiling is 10/s per key)")
    p.add_argument("--timeout-hours", type=float, default=MAX_HOURS,
                   help=f"per container, at most {MAX_HOURS}; only stops a hung container from billing GPU hours")
    p.add_argument("--run-name", help="run folder name (default: injecagent-<UTC timestamp>)")
    p.add_argument("--out-dir", help=f"download folder (default {common.DEFAULT_OUT_ROOT}/<run-name>)")
    p.add_argument("--dry-run", action="store_true", help="validate and print the plan; nothing is uploaded or run")
    common.detach_flags(p)
    args = p.parse_args(argv)
    if args.parallel_seeds < 0:
        raise SystemExit("--parallel-seeds is 0 (one container per seed) or a number of containers")
    if not 0 < args.timeout_hours <= MAX_HOURS:
        raise SystemExit(f"--timeout-hours must be in (0, {MAX_HOURS}]")
    if not 8 <= args.max_lora_rank <= 256:
        raise SystemExit("--max-lora-rank must be in 8..256")
    common.check_rps(args.wc_max_rps)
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
    status = 0
    with app.run(detach=args.detach):
        if not args.finalize_only:
            results = common.spawn_and_wait(run_group.with_options(secrets=secrets, timeout=plan.timeout),
                                            [(script,) for _, _, script in plan.groups], limit=plan.timeout + 600,
                                            progress=common.volume_progress(
                                                [f"{plan.run_dir}/{name}" for name, _, _ in plan.groups]))
            for (name, _, _), result in zip(plan.groups, results):
                if isinstance(result, BaseException):
                    print(f"{name}: FAILED {type(result).__name__}: {result}")
                    status = 1
                elif result:
                    print(f"{name}: exit code {result}")
                    status = 1
        status |= finalize.with_options().remote(plan.run_dir, plan.arms, [name for name, _, _ in plan.groups])
    status |= common.download(plan.remote_dir, plan.out_dir, dry_run=False)
    print(f"results -> {plan.out_dir}")
    return 1 if status else 0


if __name__ == "__main__":
    common.main_guard(main)
