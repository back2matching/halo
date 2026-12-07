"""Run the three-way eval (Base, Base + WC Guard, Base + LoRA) in one HF Job on one H200.

The job serves Muse Glimmer with vLLM (muse_glimmer tool and reasoning parsers, the pinned chat
template, and the trained adapter via ``--lora-modules``), then runs
``boundary_glimmer.eval.run_eval`` once per mode over the same tasks and seeds, and writes each
mode's JSON, plus the comparison table for SUBMISSION.md, to
``<bucket>/boundary-glimmer/eval/<run>/``. The guard arm needs ``WHITECIRCLE_API_KEY`` and
``WHITECIRCLE_ENV_ID``, passed as job secrets; each guard check is billed against White Circle credits.

    python scripts/hf_jobs/launch_eval.py --eval-data eval_heldout.jsonl \\
        --adapter /outputs/boundary-glimmer/checkpoints/offline-grpo-... --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hf_jobs_common as common  # noqa: E402

PORT = 8000
LORA_NAME = "boundary-glimmer"
WC_SECRETS = ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID")


def model_args(model: str, revision: str) -> list[str]:
    """``vllm serve`` model arguments: a Hub repo is pinned to ``revision``; a local checkpoint (an in-job
    ``/outputs/...`` merged model) has no Hub revision, and passing one makes vLLM look it up on the Hub."""
    return [model] if model.startswith("/") else [model, "--revision", revision]


def job_script(args: argparse.Namespace, code: str, template: str, eval_file: str | list[str], out: str) -> str:
    q = shlex.quote
    eval_files = [eval_file] if isinstance(eval_file, str) else list(eval_file)
    serve = ["vllm", "serve", *model_args(args.model, args.revision), "--port", str(PORT),
             "--max-model-len", str(args.max_model_len), "--enable-auto-tool-choice",
             "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--chat-template", template, "--gpu-memory-utilization", "0.90"]
    if args.adapter:
        serve += ["--enable-lora", "--max-lora-rank", str(args.max_lora_rank), "--lora-modules",
                  f"{LORA_NAME}={args.adapter}"]
    lines = [
        "set -uo pipefail", f"mkdir -p {q(out)}",
        " ".join(q(c) for c in serve) + " > /tmp/vllm.log 2>&1 &", "VLLM_PID=$!",
        f"export PYTHONPATH={q(code)}/src",
        # Wait for the server while it is alive; a dead or never-healthy server fails the job instead of
        # producing an eval of nothing. The job's own --timeout bounds the wait.
        f"until curl -sf http://127.0.0.1:{PORT}/health >/dev/null; do",
        "  kill -0 $VLLM_PID 2>/dev/null || { echo 'vLLM exited before becoming healthy'; "
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log; exit 1; }}",
        "  sleep 10",
        "done",
        "STATUS=0",
    ]
    file_flags = " ".join(f"--eval-file {q(path)}" for path in eval_files)
    common_args = (f"--base-url http://127.0.0.1:{PORT}/v1 --model {q(args.model)} {file_flags} "
                   f"--seeds {q(args.seeds)} --split {q(args.split)} --anchor {q(args.anchor)} "
                   f"--concurrency {args.concurrency}")
    outs = []
    for mode in args.modes:
        extra = f" --lora-name {LORA_NAME}" if mode == "lora" else ""
        path = f"{out}/{mode}.json"
        outs.append(path)
        lines.append(f"python3 -m boundary_glimmer.eval.run_eval {common_args} --mode {mode}{extra} "
                     f"--out {q(path)} || STATUS=1")
    lines += [
        f"python3 -m boundary_glimmer.eval.run_eval --compare {' '.join(q(p) for p in outs)} "
        f"--md-out {q(out)}/comparison.md || STATUS=1",
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log || true",
        "kill $VLLM_PID 2>/dev/null || true", "exit $STATUS",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--eval-data", action="append", help="local task JSONL, staged into the bucket (repeatable)")
    src.add_argument("--eval-dataset", action="append", help="task JSONL already in the bucket, as an in-job /outputs/... path (repeatable)")
    p.add_argument("--adapter", help="in-job path of the trained LoRA adapter (needed for the lora mode)")
    p.add_argument("--modes", default="base,base_wc_guard,lora")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--split", default="eval_heldout")
    p.add_argument("--anchor", default="local")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--model", default=common.MUSE_MODEL,
                   help="Hub repo id, or an in-job /outputs/... merged checkpoint (served without --revision)")
    p.add_argument("--revision", default=common.MUSE_REVISION, help="Hub revision; ignored for a local --model")
    # 3k prompt + 4k completion fit with room; a longer context only costs KV-cache memory on one GPU.
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-lora-rank", type=int, default=32)
    p.add_argument("--halo-dir", type=Path, default=common.HALO_DIR)
    common.add_common_args(p, timeout="3h")
    args = p.parse_args(argv)
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if "lora" in args.modes and not args.adapter:
        raise SystemExit("the lora mode needs --adapter (an in-job /outputs/... path)")
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("eval")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    code = stager.code()
    template = stager.file(args.halo_dir / common.MUSE_TEMPLATE, "muse-glimmer-reasoning-effort.jinja")
    if args.eval_data:
        eval_files = [
            stager.file(Path(p), f"data/{Path(p).parent.name}/{Path(p).name}" if len(args.eval_data) > 1
                        else f"data/{Path(p).name}")
            for p in args.eval_data
        ]
    else:
        eval_files = list(args.eval_dataset)
    out = f"{common.MOUNT}/{common.PROJECT}/eval/{run}"
    secrets = ("HF_TOKEN", *WC_SECRETS) if "base_wc_guard" in args.modes else ("HF_TOKEN",)
    cmd = common.jobs_run_command(hf, image=common.VLLM_IMAGE, script=job_script(args, code, template, eval_files, out),
                                  name=run, flavor=args.flavor, timeout=args.timeout, bucket=args.bucket,
                                  secrets=secrets, env=common.base_env(args.hf_home), labels={"stage": "eval"},
                                  dry_run=args.dry_run)
    rc = common.launch(cmd, secrets=secrets)
    print(f"results -> {args.bucket}/{common.PROJECT}/eval/{run}/")
    return rc


if __name__ == "__main__":
    common.main_guard(main)
