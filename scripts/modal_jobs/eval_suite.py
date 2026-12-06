"""BoundaryGlimmer's own eval (``boundary_glimmer.eval.run_eval``: OOD, Frozen v1 and the Independent
Anchor) on one Modal H200.

The container serves Muse Glimmer (or a merged model, or the base plus ``--adapter``) with vLLM and runs
``run_eval`` once per arm over the same tasks and seeds (the in-container script is
``scripts/hf_jobs/launch_eval.py``'s, with the guard paced). Each arm's ``<arm>.json/.md`` and the
comparison table ``comparison.md`` are committed to the Volume, then downloaded to ``--out-dir``.

Task files come from ``--eval-data`` (local JSONL files, uploaded; default: the Frozen v1
``data/eval_heldout.jsonl`` and the OOD ``data_eval_ood/eval_heldout.jsonl``) or ``--eval-dataset``
(a Volume path). The Independent Anchor is ``--anchor local`` (package data, so it is always there).

The ``base_wc_guard`` arm needs ``WHITECIRCLE_API_KEY`` / ``WHITECIRCLE_ENV_ID`` (the Modal secret
``whitecircle-secret``) and each guard check is billed against White Circle credits. ``--wc-max-rps``
(default 8.0; White Circle's ceiling is 10 req/s per key) is the one guard process's rate.

    python scripts/modal_jobs/eval_suite.py --arms base,base_wc_guard,lora \\
        --adapter checkpoints/grpo-wc-v3-r64 --seeds 42,43,44 --dry-run
    python scripts/modal_jobs/eval_suite.py --arms base --limit 5 --seeds 42 --dry-run
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from common import HF_SECRET, MOUNT, MUSE_MODEL, PORT, WC_SECRET  # noqa: E402

ARMS = ("base", "base_wc_guard", "lora")
MODULE = "boundary_glimmer.eval.run_eval"
WORKDATA = Path("F:/Work/WorkData/whitecircle")
DEFAULT_EVAL_DATA = (WORKDATA / "data" / "eval_heldout.jsonl", WORKDATA / "data_eval_ood" / "eval_heldout.jsonl")
CPU, MEMORY_MB = 8, 32768
MAX_HOURS = 12


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arms", default="base", help=f"comma list from {', '.join(ARMS)} (the full table: "
                    "base,base_wc_guard,lora with --adapter)")
    p.add_argument("--eval-data", action="append", type=Path,
                   help="task JSONL on this PC, uploaded (repeatable); default: Frozen v1 + OOD eval_heldout")
    p.add_argument("--eval-dataset", help="a task JSONL already on the Volume (vol:boundary-glimmer/... or "
                                          "hf://buckets/...), instead of --eval-data")
    p.add_argument("--seeds", default="42,43,44", help="distinct integers; the table reports mean ± std over them")
    p.add_argument("--split", default="eval_heldout", help="keep only this split ('all' keeps every row)")
    p.add_argument("--anchor", default="local", help="public anchor: local, none or hf:<repo>[@split]")
    p.add_argument("--limit", type=int, help="first N tasks only (smoke runs)")
    p.add_argument("--concurrency", type=int, default=16, help="tasks in flight per runner process")
    p.add_argument("--adapter", help="LoRA adapter: Volume path (vol:boundary-glimmer/...), hf://buckets/... or a "
                                    "local folder (needed for the lora arm)")
    p.add_argument("--model", default=MUSE_MODEL, help="Hub id, or a merged model (Volume, hf://buckets/ or local path; "
                                                       "then omit --revision)")
    p.add_argument("--revision", help=f"Hub revision (default for {MUSE_MODEL}: the pinned one)")
    # Turns are capped at 4k tokens and tasks are single-turn; 16k leaves KV-cache room for the whole batch.
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-lora-rank", type=int, default=common.MAX_LORA_RANK,
                    help=f"served LoRA rank ceiling (default {common.MAX_LORA_RANK}: the composed grpo-*-r64 "
                         "adapters need it)")
    p.add_argument("--wc-max-rps", type=float, default=common.WC_RPS_CEILING,
                    help=f"guard checks/s for the base_wc_guard arm (at most {common.WC_RPS_CEILING:g}; White "
                         "Circle's ceiling is 10/s per key)")
    p.add_argument("--timeout-hours", type=float, default=MAX_HOURS,
                   help=f"at most {MAX_HOURS}; only stops a hung container from billing GPU hours")
    p.add_argument("--run-name", help="run folder name (default: eval-<UTC timestamp>)")
    p.add_argument("--out-dir", help=f"download folder (default {common.DEFAULT_OUT_ROOT}/<run-name>)")
    p.add_argument("--dry-run", action="store_true", help="validate and print the plan; nothing is uploaded or run")
    common.detach_flags(p)
    args = p.parse_args(argv)
    if args.eval_data and args.eval_dataset:
        raise SystemExit("pass either --eval-data (local files) or --eval-dataset (on the Volume), not both")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit is a number of tasks (omit it for every task)")
    if not 0 < args.timeout_hours <= MAX_HOURS:
        raise SystemExit(f"--timeout-hours must be in (0, {MAX_HOURS}]")
    if not 8 <= args.max_lora_rank <= 256:
        raise SystemExit("--max-lora-rank must be in 8..256")
    common.check_rps(args.wc_max_rps)
    return args


def plan_files(args: argparse.Namespace) -> tuple[list[str], list[common.Input]]:
    """(in-container task files, uploads). Local files land under ``boundary-glimmer/data/<folder>/`` so
    the Frozen v1 and OOD files, both named ``eval_heldout.jsonl``, never overwrite each other."""
    if args.eval_dataset:
        item = common.plan_input(args.eval_dataset, category="data", kind="file", flag="--eval-dataset")
        return [item.path], [item]
    files = args.eval_data or list(DEFAULT_EVAL_DATA)
    inputs = []
    for path in files:
        if not path.is_file():
            raise SystemExit(f"--eval-data: no such file {path}")
        inputs.append(common.Input(f"{common.PROJECT}/data/{path.parent.name}/{path.name}", path, kind="file"))
    return [item.path for item in inputs], inputs


def job_script(args: argparse.Namespace, model: str, revision: str | None, adapter: str | None, files: list[str],
               seeds: list[str], out: str) -> str:
    """launch_eval.job_script's lines: the verified serve line, one ``run_eval`` per mode, the compare."""
    q = shlex.quote
    serve = common.serve_lines(model, revision, args.max_model_len, adapter, out, max_lora_rank=args.max_lora_rank)
    common_args = (f"--base-url http://127.0.0.1:{PORT}/v1 --model {q(model)} "
                   + " ".join(f"--eval-file {q(path)}" for path in files)
                   + f" --seeds {q(','.join(seeds))} --split {q(args.split)} --anchor {q(args.anchor)} "
                     f"--concurrency {args.concurrency}")
    if args.limit is not None:
        common_args += f" --limit {args.limit}"
    return common.mode_job_script(module=MODULE, common_args=common_args, modes=args.arms, out=out, serve=serve,
                                  guard_rps=args.wc_max_rps if "base_wc_guard" in args.arms else None)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.arms = common.parse_list(args.arms, ARMS, "--arms")
    seeds = common.parse_seeds(args.seeds)
    model, revision, model_input = common.model_input(args.model, args.revision)
    adapter, adapter_item = common.adapter_input(args.adapter, args.arms)
    files, file_items = plan_files(args)
    budget = args.wc_max_rps if "base_wc_guard" in args.arms else None
    run = args.run_name or common.run_id("eval")
    out_dir = Path(args.out_dir) if args.out_dir else common.DEFAULT_OUT_ROOT / run
    remote_dir = f"{common.PROJECT}/eval/{run}"
    script = job_script(args, model, revision, adapter, files, seeds, common.vol(f"eval/{run}"))
    inputs = common.unique_inputs([model_input, adapter_item, *file_items])
    if args.dry_run:
        common.describe("eval_suite", {
            "app": "bg-eval-suite",
            "tokens": f"MODAL_TOKEN_ID/SECRET {common.secret_status(['MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'])}",
            "volume": f"{common.VOLUME_NAME} v2 at {MOUNT} (HF_HOME={MOUNT}/hf: Muse-Glimmer-30B downloads once)",
            "image": f"{common.VLLM_IMAGE} (+ modal client, our code, this package, chat template)",
            "gpu": f"H200 x 1, cpu={CPU}, memory={MEMORY_MB} MB",
            "timeout": f"{args.timeout_hours:g} h",
            "secrets": ", ".join([HF_SECRET, WC_SECRET] if budget else [HF_SECRET]),
            "guard": "none (no base_wc_guard arm)" if not budget else f"{budget:g} req/s (one guard process)",
            "tasks": "; ".join(files) + f"; split {args.split}; anchor {args.anchor}",
            "inputs": "; ".join(f"{item.bucket or item.local} -> vol:{item.remote}" for item in inputs)
                      or "none (all on the Volume)",
            "results": f"{remote_dir} (committed) -> {out_dir}",
        }, [("eval (H200)", script)])
        return 0
    common.load_env()
    common.modal_env()
    if app is None:
        raise SystemExit(f"this Python has no `modal` client; run with {common.VENV / 'python.exe'}")
    if not args.finalize_only:
        common.stage_inputs(inputs, dry_run=False)
    missing = common.missing_secrets([HF_SECRET, WC_SECRET] if budget else [HF_SECRET])
    if missing:
        raise SystemExit(f"Modal secret(s) missing: {', '.join(missing)}; run "
                         "python scripts/modal_jobs/setup_secrets.py first")
    modal = common.load_modal()
    secrets = [modal.Secret.from_name(name) for name in ([HF_SECRET, WC_SECRET] if budget else [HF_SECRET])]
    status = 0
    with app.run(detach=args.detach):
        if not args.finalize_only:
            result = common.spawn_and_wait(run_eval.with_options(secrets=secrets, timeout=round(args.timeout_hours * 3600)),
                                           [(script,)], limit=round(args.timeout_hours * 3600) + 600)[0]
            status = 1 if isinstance(result, BaseException) else result
            if isinstance(result, BaseException):
                print(f"eval: FAILED {type(result).__name__}: {result}")
    status |= common.download(remote_dir, out_dir, dry_run=False)
    if args.finalize_only:  # the container recorded its own exit next to its results
        problem = common.status_problem("eval", str(out_dir))
        if problem:
            print(problem)
            status = 1
    print(f"results -> {out_dir}")
    return 1 if status else 0


try:
    import modal
except ImportError:  # --dry-run and the tests need no Modal client
    modal = None

if modal is not None:
    VOLUME = common.volume(modal)
    app = modal.App("bg-eval-suite")

    @app.function(image=common.vllm_image(modal), gpu="H200", cpu=CPU, memory=MEMORY_MB, volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600)
    def run_eval(script: str) -> int:
        """(in an H200 container) the eval bash script, then commit so the results persist."""
        VOLUME.reload()
        os.makedirs(f"{MOUNT}/hf", exist_ok=True)
        proc = subprocess.run(["bash", "-lc", script])
        VOLUME.commit()
        return proc.returncode
else:
    app = None  # this Python has no Modal client: a live run says so; --dry-run never gets here


if __name__ == "__main__":
    common.main_guard(main)
