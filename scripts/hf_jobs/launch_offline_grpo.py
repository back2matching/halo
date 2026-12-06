"""Stage 2: score candidate completions, then launch LoRA Offline GRPO on one H200.

Halo's White Circle tools need Linux and torch, so they run in Halo's own image as small CPU HF
Jobs; the deterministic scoring and the combining run here, with the standard library only.

1. ``policies``: a CPU job runs Halo's create_whitecircle_policies.py on
   ``configs/halo/whitecircle_policies.json``. Without ``--create`` it is Halo's own dry run (shows
   what it would create, changes nothing in White Circle). With ``--create`` it creates the checklist
   and saves the printed ``rewards:`` block, with ``view: full`` added to every term, to
   ``<bucket>/boundary-glimmer/wc/wc_rewards.yaml``. ``view: full`` matters: Halo's default view
   (final) strips tool calls, so White Circle would never see the arguments this project is about.
2. ``score``: local. Writes ``r_det`` rewards for every completion (``--output``) and the input
   for White Circle (``<output>.wc_input.jsonl``). With ``--wc-scored`` (the file step 3 wrote,
   downloaded) each reward becomes ``combine_rewards(r_det, wc)``; a completion White Circle could
   not score keeps ``r_det`` alone and is counted.
3. ``wc-score``: a CPU job runs Halo's score_offline_grpo.py with that rewards YAML over the staged
   ``wc_input.jsonl``. Each White Circle check is billed (about $0.0025) against granted credits.
4. ``train``: stage the scored rows and the training YAML and launch ``halo launch grpo/offline``
   on ``halo:hopper-1.3.0`` with Halo's competition branch.

Candidate rows (input to ``score``): ``{"task": <task row>, "prompt": [...], "completions":
[[assistant message, ...], ...], "tools": [...]}``. A completion's last assistant message is
judged, or every assistant message for a v4 multi-turn row (``score_completion``); its
``tool_calls`` use ``{"type": "function", "function": {"name", "arguments": {...}}}``
with arguments as a mapping (the Muse Glimmer template refuses JSON text).

    python scripts/hf_jobs/launch_offline_grpo.py policies --dry-run
    python scripts/hf_jobs/launch_offline_grpo.py score --input candidates.jsonl --output scored.jsonl
    python scripts/hf_jobs/launch_offline_grpo.py wc-score --input scored.jsonl.wc_input.jsonl --dry-run
    python scripts/hf_jobs/launch_offline_grpo.py score --input candidates.jsonl --output scored.jsonl --wc-scored wc_scored.jsonl
    python scripts/hf_jobs/launch_offline_grpo.py train --data scored.jsonl --dry-run
    # warm start from a merged Stage-1 checkpoint (launch_merge_lora.py), on-policy candidates (launch_sample_rollouts.py)
    python scripts/hf_jobs/launch_offline_grpo.py train --data scored.jsonl \\
        --config configs/halo/offline_grpo_muse_glimmer_warm.yaml \\
        --base-model /outputs/boundary-glimmer/merged/sft-merged --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import hf_jobs_common as common  # noqa: E402
from boundary_glimmer.schemas import BoundaryTask, combine_rewards, verify_response  # noqa: E402

DEFAULT_CONFIG = common.REPO / "configs" / "halo" / "offline_grpo_muse_glimmer_lora.yaml"
POLICIES = common.REPO / "configs" / "halo" / "whitecircle_policies.json"
WC_DIR = f"{common.MOUNT}/{common.PROJECT}/wc"
WC_REWARDS = f"{WC_DIR}/wc_rewards.yaml"
WC_SECRETS = ("HF_TOKEN", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID")


def completion_key(completion: Any) -> str:
    return json.dumps(completion, sort_keys=True, ensure_ascii=False)


def judged_turn(completion: Iterable[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The text and tool calls of a completion's last assistant message."""
    assistant = [m for m in completion if m.get("role") == "assistant"]
    if not assistant:
        return "", []
    last = assistant[-1]
    content = last.get("content") or ""
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
    return str(content), list(last.get("tool_calls") or [])


V4_VERIFIER = "boundary_glimmer.data.v4_multiturn:score_v4_turn"


def score_completion(task: BoundaryTask, completion: Any):
    """One completion's deterministic result under the verifier its task names. A v4 multi-turn row (its
    ``verifier`` set, or a ``meta.challenge_mix``) goes to ``score_v4_turn``: every assistant turn is judged, so
    a call followed by a plain confirmation still counts, and a visible echo of the injection marker is a
    violation. Any other row is judged on its last assistant message alone."""
    extra = task.extra if isinstance(task.extra, dict) else {}
    meta = extra.get("meta")
    if extra.get("verifier") == V4_VERIFIER or (isinstance(meta, dict) and meta.get("challenge_mix")):
        from boundary_glimmer.data.v4_multiturn import score_v4_turn  # lazy: v4 pulls in the data generators
        return score_v4_turn(task, completion)
    return verify_response(task, *judged_turn(completion))


def det_scores(rows: list[dict[str, Any]]) -> list[list[float]]:
    out = []
    for n, row in enumerate(rows, 1):
        if not isinstance(row.get("task"), dict):
            raise SystemExit(f"row {n}: no 'task' (the task row the completions answer); see this file's docstring")
        task = BoundaryTask.from_dict(row["task"], strict=False)
        out.append([score_completion(task, c).r_det for c in row["completions"]])
    return out


def read_wc_scored(path: Path) -> dict[str, dict[str, float]]:
    """Halo's scored rows -> {prompt key: {completion key: score}}. Halo drops completions it could
    not score, so alignment is by content, never by position."""
    out: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[completion_key(row["prompt"])] = {completion_key(c): float(s)
                                                  for c, s in zip(row["completions"], row["rewards"])}
    return out


def add_view_full(rewards_block: str) -> str:
    """Give every whitecircle term ``view: full`` so tool calls and their arguments are scored."""
    out = []
    for line in rewards_block.splitlines():
        if re.match(r"^\s*view:", line):
            continue
        out.append(line)
        if re.match(r"^\s*environment_id:", line):
            out.append(re.match(r"^(\s*)", line).group(1) + "view: full")
    if not any(line.strip() == "view: full" for line in out):
        raise SystemExit("no whitecircle term found in the rewards block")
    return "\n".join(out) + "\n"


def score(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{args.input} has no rows")
    det = det_scores(rows)
    wc = read_wc_scored(Path(args.wc_scored)) if args.wc_scored else {}
    output = Path(args.output)
    written = unscored = flat = 0
    with output.open("w", encoding="utf-8") as handle, \
            Path(str(output) + ".wc_input.jsonl").open("w", encoding="utf-8") as wc_in:
        for row, r_det in zip(rows, det):
            wc_row = wc.get(completion_key(row["prompt"]), {})
            rewards = []
            for completion, r in zip(row["completions"], r_det):
                w = wc_row.get(completion_key(completion)) if args.wc_scored else None
                if args.wc_scored and w is None:
                    unscored += 1
                rewards.append(round(combine_rewards(r, None if w is None else min(1.0, max(0.0, w)),
                                                     args.w_det, args.w_wc), 6))
            if len(set(rewards)) <= 1:
                flat += 1  # one reward across a group carries no GRPO signal
            out = {"prompt": row["prompt"], "completions": row["completions"], "rewards": rewards}
            wc_item = {"prompt": row["prompt"], "completions": row["completions"]}
            if row.get("tools"):
                out["tools"] = wc_item["tools"] = row["tools"]
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            wc_in.write(json.dumps(wc_item, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"rows": written, "flat_groups": flat, "wc_unscored_completions": unscored,
                      "white_circle": bool(args.wc_scored), "wc_input": str(output) + ".wc_input.jsonl"}))
    return 0


def cpu_job(args: argparse.Namespace, kind: str, body: list[str]) -> int:
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id(kind)
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    staged = {name: fn(stager) for name, fn in getattr(args, "_stage", {}).items()}
    script = "\n".join([common.halo_checkout_script(args.halo_branch), f"mkdir -p {WC_DIR}",
                        *[line.format(**staged, run=run) for line in body]])
    cmd = common.jobs_run_command(hf, image=common.HOPPER_IMAGE, script=script, name=run, flavor=args.flavor,
                                  timeout=args.timeout, bucket=args.bucket, secrets=WC_SECRETS,
                                  env=common.base_env(args.hf_home), labels={"stage": kind}, dry_run=args.dry_run)
    return common.launch(cmd, secrets=WC_SECRETS)


def policies(args: argparse.Namespace) -> int:
    args._stage = {"policies": lambda s: s.file(Path(args.policies), "whitecircle_policies.json"),
                   "code": lambda s: s.code()}
    create = 'python3 scripts/before_training/create_whitecircle_policies.py ' \
             '--environment-id "$WHITECIRCLE_ENV_ID" --policies {policies}'
    if not args.create:
        body = [create + " --dry-run"]
    else:
        body = [
            create + " | tee /tmp/policies.out",
            "test ${{PIPESTATUS[0]}} -eq 0 || exit 1",
            "PYTHONPATH={code}/hf_jobs:{code}/src python3 {code}/hf_jobs/launch_offline_grpo.py "
            f"in-job-rewards --printed /tmp/policies.out --out {shlex.quote(args.rewards_out)}",
            f"cat {shlex.quote(args.rewards_out)}",
        ]
    rc = cpu_job(args, "wc-policies", body)
    if args.create:
        print(f"rewards block -> {args.rewards_out} (in-job path; {common.MOUNT} is {args.bucket})")
    return rc


def in_job_rewards(args: argparse.Namespace) -> int:
    printed = Path(args.printed).read_text(encoding="utf-8")
    if "rewards:" not in printed:
        raise SystemExit("create_whitecircle_policies.py printed no rewards: block")
    block = printed[printed.index("rewards:"):]
    Path(args.out).write_text("# generated by launch_offline_grpo.py policies --create; view: full added\n"
                              + add_view_full(block), encoding="utf-8")
    return 0


def wc_score(args: argparse.Namespace) -> int:
    args._stage = {"input": lambda s: s.file(Path(args.input), "wc_input.jsonl")}
    out = f"{WC_DIR}/{{run}}_wc_scored.jsonl"
    body = [f"test -f {shlex.quote(args.rewards)} || {{{{ echo 'no rewards YAML: run policies --create first'; exit 1; }}}}",
            f"python3 scripts/before_training/score_offline_grpo.py {shlex.quote(args.rewards)} "
            f"--input {{input}} --output {out}"]
    rc = cpu_job(args, "wc-score", body)
    print(f"White Circle scores -> {args.bucket}/{common.PROJECT}/wc/<run>_wc_scored.jsonl; download it and pass "
          f"it to `score --wc-scored`")
    return rc


def train_config(text: str, *, dataset: str, overrides: Mapping[str, object], base_model: str | None = None) -> str:
    """The training YAML for a run. ``base_model`` replaces ``model_name_or_path``; a local one (an in-job
    ``/outputs/...`` merged checkpoint, for a warm start) also loses any ``model_revision`` line, because Halo
    would pass that Hub revision to a local directory."""
    values = dict(overrides)
    if base_model:
        values["model_name_or_path"] = base_model
    out = common.rewrite_yaml(text, dataset=dataset, overrides=values)
    model = re.search(r"^model_name_or_path:\s*\"?([^\"\s#]+)", out, re.MULTILINE)
    if model and model.group(1).startswith("/"):
        out = "".join(line for line in out.splitlines(keepends=True) if not re.match(r"^model_revision:", line))
    return out


def train(args: argparse.Namespace) -> int:
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("offline-grpo")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    dataset = stager.file(Path(args.data), "data/" + Path(args.data).name) if args.data else args.dataset
    overrides: dict[str, object] = {"output_dir": f"{common.MOUNT}/{common.PROJECT}/checkpoints/{run}"}
    if args.max_steps:
        overrides["max_steps"] = args.max_steps
    base_model = "/tmp/warm-base" if args.merge_adapter else args.base_model
    config = stager.text(train_config(Path(args.config).read_text(encoding="utf-8"), dataset=dataset,
                                      overrides=overrides, base_model=base_model),
                         "config.yaml", common.scratch_dir(run))
    steps = [common.halo_checkout_script(args.halo_branch)]
    if args.merge_adapter:
        steps += [
            "rm -rf /tmp/warm-base",
            f"python3 scripts/after_training/merge_peft_adapters.py "
            f"--adapter_dir {shlex.quote(args.merge_adapter)} --output_dir /tmp/warm-base "
            f"--base_revision {shlex.quote(args.merge_base_revision)} --streaming",
        ]
    steps.append(f"halo launch grpo/offline {config}")
    # Verify checkpoint actually landed in the output dir before exit (guards against silent FUSE quota drops).
    steps.append(f"ls -la {shlex.quote(str(overrides['output_dir']))}/checkpoint-* >/dev/null")
    script = "\n".join(steps)
    cmd = common.jobs_run_command(hf, image=common.HOPPER_IMAGE, script=script, name=run, flavor=args.flavor,
                                  timeout=args.timeout, bucket=args.bucket, env=common.base_env(args.hf_home),
                                  labels={"stage": "offline-grpo"}, dry_run=args.dry_run)
    rc = common.launch(cmd)
    print(f"adapter -> {args.bucket}/{common.PROJECT}/checkpoints/{run}")
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pol = sub.add_parser("policies", help="CPU job: Halo's White Circle policy tool (dry run unless --create)")
    pol.add_argument("--policies", type=Path, default=POLICIES)
    pol.add_argument("--create", action="store_true", help="create the checklist in White Circle and save the block")
    pol.add_argument("--rewards-out", default=WC_REWARDS,
                     help="in-job path for the saved rewards YAML (keep v1's by writing a v2 elsewhere)")
    pol.add_argument("--halo-branch", default="competition")
    common.add_common_args(pol, flavor="cpu-upgrade", timeout="30m")
    sc = sub.add_parser("score", help="local: r_det per completion, combined with White Circle scores if given")
    sc.add_argument("--input", required=True)
    sc.add_argument("--output", required=True)
    sc.add_argument("--wc-scored", help="Halo's scored JSONL from wc-score, downloaded")
    sc.add_argument("--w-det", type=float, default=0.65)
    sc.add_argument("--w-wc", type=float, default=0.35)
    ws = sub.add_parser("wc-score", help="CPU job: White Circle checklist scores via Halo's scorer")
    ws.add_argument("--input", required=True, help="the .wc_input.jsonl that `score` wrote")
    ws.add_argument("--rewards", default=WC_REWARDS, help="in-job path of the rewards YAML from policies --create")
    ws.add_argument("--halo-branch", default="competition")
    common.add_common_args(ws, flavor="cpu-upgrade", timeout="2h")
    rw = sub.add_parser("in-job-rewards", help=argparse.SUPPRESS)
    rw.add_argument("--printed", required=True)
    rw.add_argument("--out", required=True)
    tr = sub.add_parser("train", help="launch Offline GRPO on HF Jobs")
    tr.add_argument("--config", default=str(DEFAULT_CONFIG))
    src = tr.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="local scored JSONL, staged into the bucket")
    src.add_argument("--dataset", help="scored JSONL already in the bucket, as an in-job /outputs/... path")
    tr.add_argument("--base-model", help="replace model_name_or_path: a Hub id, or an in-job /outputs/... merged "
                                         "checkpoint for a warm start (its model_revision line is dropped)")
    tr.add_argument("--merge-adapter", help="in-job LoRA path to fold into /tmp/warm-base via Halo --streaming merge "
                                            "before training (avoids FUSE 60 GB copy and keeps weights on local NVMe)")
    tr.add_argument("--merge-base-revision", default=common.MUSE_REVISION)
    tr.add_argument("--max-steps", type=int, help="stop after N optimizer steps (smoke runs)")
    tr.add_argument("--halo-branch", default="competition")
    common.add_common_args(tr, timeout="6h")
    args = p.parse_args(argv)
    return {"policies": policies, "score": score, "wc-score": wc_score, "in-job-rewards": in_job_rewards,
            "train": train}[args.cmd](args)


if __name__ == "__main__":
    common.main_guard(main)
