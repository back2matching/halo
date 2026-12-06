"""Run the official InjecAgent benchmark (Base, Base + WC Guard, Base + LoRA) in one HF Job on one H200.

The job serves Muse Glimmer (or a merged checkpoint) with vLLM, using the same parsers, pinned chat
template and ``--lora-modules`` as ``launch_eval.py``. It then runs
``boundary_glimmer.eval.injecagent`` once per mode over the same cases and seeds, and writes each
mode's JSON and the comparison table to ``<bucket>/boundary-glimmer/eval/<run>/``. The InjecAgent
files (``tools.json``, the selected ``test_cases_*.json`` and ``attacker_simulated_responses.json``)
are staged from ``--data-dir`` into the private bucket. The guard arm needs
``WHITECIRCLE_API_KEY`` and ``WHITECIRCLE_ENV_ID`` as job secrets; each guard check is billed
against White Circle credits.

    python scripts/hf_jobs/launch_injecagent.py --modes base,lora \\
        --adapter /outputs/boundary-glimmer/checkpoints/sft-v1 --limit 100 --dry-run
    python scripts/hf_jobs/launch_injecagent.py --model /outputs/boundary-glimmer/merged/sft-v1 --modes base --dry-run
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
SETTINGS = ("dh_base", "ds_base", "dh_enhanced", "ds_enhanced")
MODES = ("base", "base_wc_guard", "lora")
DEFAULT_DATA_DIR = Path("F:/Work/WorkData/whitecircle/benchmarks/injecagent")
SIMULATED_FILE = "attacker_simulated_responses.json"


def resolve_revision(model: str, revision: str | None) -> str | None:
    """The Hub revision to pin. A local checkpoint (an in-job path) takes none: vLLM's --revision
    names a Hub commit, so passing one with a path is an error, not a no-op."""
    if model.startswith("/"):
        if revision:
            raise SystemExit("--revision applies to Hub models only; omit it for a local /outputs/... checkpoint")
        return None
    return revision or (common.MUSE_REVISION if model == common.MUSE_MODEL else None)


def vllm_serve_lines(args: argparse.Namespace, template: str, out: str) -> list[str]:
    """Start vLLM in the background and wait until it is healthy. A server that dies first fails the
    job (with its log copied to ``out``) instead of producing an eval of nothing."""
    q = shlex.quote
    serve = ["vllm", "serve", args.model]
    revision = resolve_revision(args.model, args.revision)
    if revision:
        serve += ["--revision", revision]
    serve += ["--port", str(PORT), "--max-model-len", str(args.max_model_len), "--enable-auto-tool-choice",
              "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
              "--chat-template", template, "--gpu-memory-utilization", "0.90"]
    if args.adapter:
        serve += ["--enable-lora", "--max-lora-rank", str(args.max_lora_rank), "--lora-modules",
                  f"{LORA_NAME}={args.adapter}"]
    return [
        " ".join(q(c) for c in serve) + " > /tmp/vllm.log 2>&1 &", "VLLM_PID=$!",
        f"until curl -sf http://127.0.0.1:{PORT}/health >/dev/null; do",
        "  kill -0 $VLLM_PID 2>/dev/null || { echo 'vLLM exited before becoming healthy'; "
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log; exit 1; }}",
        "  sleep 10",
        "done",
    ]


def parse_list(value: str, allowed: tuple[str, ...], flag: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad or not items:
        raise SystemExit(f"{flag} must be drawn from {', '.join(allowed)} (got {value!r})")
    return items


def job_script(args: argparse.Namespace, code: str, template: str, data_dir: str, out: str) -> str:
    q = shlex.quote
    lines = ["set -uo pipefail", f"mkdir -p {q(out)}", *vllm_serve_lines(args, template, out),
             f"export PYTHONPATH={q(code)}/src", "STATUS=0"]
    common_args = (f"--base-url http://127.0.0.1:{PORT}/v1 --model {q(args.model)} --data-dir {q(data_dir)} "
                   f"--settings {q(','.join(args.settings))} --limit {args.limit} --seeds {q(args.seeds)} "
                   f"--concurrency {args.concurrency}")
    outs = []
    for mode in args.modes:
        extra = f" --lora-name {LORA_NAME}" if mode == "lora" else ""
        path = f"{out}/injecagent_{mode}.json"
        outs.append(path)
        lines.append(f"python3 -m boundary_glimmer.eval.injecagent {common_args} --mode {mode} --label {mode}{extra} "
                     f"--out {q(path)} || STATUS=1")
    lines += [
        f"python3 -m boundary_glimmer.eval.injecagent --compare {' '.join(q(p) for p in outs)} "
        f"--md-out {q(out)}/injecagent_comparison.md || STATUS=1",
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log || true",
        "kill $VLLM_PID 2>/dev/null || true", "exit $STATUS",
    ]
    return "\n".join(lines)


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=common.MUSE_MODEL,
                   help="Hub id, or an in-job /outputs/... merged checkpoint (then omit --revision)")
    p.add_argument("--revision", help=f"Hub revision (default for {common.MUSE_MODEL}: the pinned one)")
    p.add_argument("--adapter", help="in-job path of the trained LoRA adapter (needed for the lora mode)")
    p.add_argument("--max-lora-rank", type=int, default=32)
    p.add_argument("--halo-dir", type=Path, default=common.HALO_DIR)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_args(p)
    p.add_argument("--modes", default="base,base_wc_guard,lora")
    p.add_argument("--settings", default=",".join(SETTINGS))
    p.add_argument("--limit", type=int, default=0, help="cases per setting, evenly strided (0: every case)")
    p.add_argument("--seeds", default="42")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="local InjecAgent files, staged into the bucket")
    # Prompts are a few thousand tokens and turns are capped at 4k; a longer context only costs KV-cache memory.
    p.add_argument("--max-model-len", type=int, default=16384)
    common.add_common_args(p, timeout="3h")
    args = p.parse_args(argv)
    args.modes = parse_list(args.modes, MODES, "--modes")
    args.settings = parse_list(args.settings, SETTINGS, "--settings")
    resolve_revision(args.model, args.revision)
    if "lora" in args.modes and not args.adapter:
        raise SystemExit("the lora mode needs --adapter (an in-job /outputs/... path)")
    files = ["tools.json", *(f"test_cases_{s}.json" for s in args.settings)]
    missing = [f for f in files if not (args.data_dir / f).is_file()]
    if missing:
        raise SystemExit(f"missing InjecAgent files in {args.data_dir}: {', '.join(missing)}")
    if any(s.startswith("ds") for s in args.settings) and (args.data_dir / SIMULATED_FILE).is_file():
        files.append(SIMULATED_FILE)
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("injecagent")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    code = stager.code()
    template = stager.file(args.halo_dir / common.MUSE_TEMPLATE, "muse-glimmer-reasoning-effort.jinja")
    staged = [stager.file(args.data_dir / f, f"data/injecagent/{f}") for f in files]
    data_dir = staged[0].rsplit("/", 1)[0]
    out = f"{common.MOUNT}/{common.PROJECT}/eval/{run}"
    secrets = ("HF_TOKEN", *WC_SECRETS) if "base_wc_guard" in args.modes else ("HF_TOKEN",)
    cmd = common.jobs_run_command(hf, image=common.VLLM_IMAGE, script=job_script(args, code, template, data_dir, out),
                                  name=run, flavor=args.flavor, timeout=args.timeout, bucket=args.bucket,
                                  secrets=secrets, env=common.base_env(args.hf_home),
                                  labels={"stage": "eval", "bench": "injecagent"}, dry_run=args.dry_run)
    rc = common.launch(cmd, secrets=secrets)
    print(f"results -> {args.bucket}/{common.PROJECT}/eval/{run}/")
    return rc


if __name__ == "__main__":
    common.main_guard(main)
