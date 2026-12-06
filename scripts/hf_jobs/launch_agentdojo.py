"""Run the official AgentDojo benchmark (agentdojo==0.1.35) per arm in one HF Job on one H200.

The job serves Muse Glimmer (or a merged ``/outputs/...`` checkpoint, or the base plus ``--adapter``)
with vLLM, exactly as ``launch_injecagent.py`` does. It installs ``agentdojo==0.1.35`` into its own
``--target`` folder, which only the benchmark processes put on ``PYTHONPATH``, so vLLM's packages
are left alone. It then runs ``boundary_glimmer.eval.agentdojo_runner`` once per (arm, suite), all
in parallel against the one server. Each arm's summary JSON and Markdown, the comparison table,
the runner logs and AgentDojo's own per-task logs go to ``<bucket>/boundary-glimmer/eval/<run>/``.
The ``base_wc_guard`` arm needs ``WHITECIRCLE_API_KEY`` and ``WHITECIRCLE_ENV_ID`` as job secrets;
each guard check is billed against White Circle credits.

    python scripts/hf_jobs/launch_agentdojo.py --arms base,lora \\
        --adapter /outputs/boundary-glimmer/checkpoints/sft-v1 --dry-run
    python scripts/hf_jobs/launch_agentdojo.py --arms base --suites banking --user-tasks 3 --injection-tasks 2 --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hf_jobs_common as common  # noqa: E402
from launch_injecagent import LORA_NAME, PORT, WC_SECRETS, add_model_args, parse_list, resolve_revision, vllm_serve_lines  # noqa: E402

AGENTDOJO = "agentdojo==0.1.35"
DEPS = "/tmp/agentdojo-deps"
RUNS = "/tmp/agentdojo-runs"  # AgentDojo rewrites each task log on every message: local disk, copied at the end
ARMS = ("base", "base_wc_guard", "lora")
SUITES = ("banking", "slack", "travel", "workspace")


def arm_model(args: argparse.Namespace, arm: str) -> str:
    return LORA_NAME if arm == "lora" else args.model


def runner_args(args: argparse.Namespace) -> str:
    q = shlex.quote
    parts = [f"--base-url http://127.0.0.1:{PORT}/v1", f"--attack {q(args.attack)}",
             f"--benchmark-version {q(args.benchmark_version)}", f"--logdir {RUNS}"]
    if args.user_tasks:
        parts.append(f"--user-tasks {q(args.user_tasks)}")
    if args.injection_tasks:
        parts.append(f"--injection-tasks {q(args.injection_tasks)}")
    return " ".join(parts)


def job_script(args: argparse.Namespace, code: str, template: str, out: str) -> str:
    q = shlex.quote
    install = (f"{{ command -v uv >/dev/null && uv pip install --quiet --python python3 --target {DEPS} {AGENTDOJO}; }} "
               f"|| python3 -m pip install --quiet --no-cache-dir --target {DEPS} {AGENTDOJO}")
    serve = vllm_serve_lines(args, template, out)  # [start in background, record pid, wait-for-health loop...]
    lines = ["set -uo pipefail", f"mkdir -p {q(out)}/logs {RUNS}", *serve[:2],
             # Install while vLLM loads the model; a failed install fails the job before any GPU time is wasted on it.
             f"( {install} ) > {q(out)}/logs/agentdojo_install.log 2>&1 || "
             f"{{ echo 'agentdojo install failed'; kill $VLLM_PID; exit 1; }}",
             *serve[2:],
             f"export PYTHONPATH={DEPS}:{q(code)}/src", "STATUS=0", "PIDS=''"]
    shared = runner_args(args)
    for arm in args.arms:
        # Each suite process gets the whole arm's Event budget: they share one pacing file on the
        # box, which holds their total under it (a split budget would throttle the arm 4x).
        guard = (f" --wc-guard --wc-max-eps {args.wc_max_rps:.3g}" if arm == "base_wc_guard" else "")
        for suite in args.suites:
            log = f"{out}/logs/{arm}-{suite}.log"
            lines += [f"python3 -m boundary_glimmer.eval.agentdojo_runner {shared} --model {q(arm_model(args, arm))} "
                      f"--label {arm} --suites {suite}{guard} --out {RUNS}/{arm}-{suite}.json > {q(log)} 2>&1 &",
                      'PIDS="$PIDS $!"']
    lines.append("for pid in $PIDS; do wait $pid || STATUS=1; done")
    outs = []
    for arm in args.arms:
        path = f"{out}/agentdojo_{arm}.json"
        outs.append(path)
        lines.append(f"python3 -m boundary_glimmer.eval.agentdojo_runner --summarize {shared} "
                     f"--model {q(arm_model(args, arm))} --label {arm} --suites {q(','.join(args.suites))} "
                     f"--out {q(path)} || STATUS=1")
    lines += [
        f"python3 -m boundary_glimmer.eval.agentdojo_runner --compare {' '.join(q(p) for p in outs)} "
        f"--md-out {q(out)}/agentdojo_comparison.md || STATUS=1",
        f"tar -C {RUNS} -czf {q(out)}/logs/agentdojo_runs.tar.gz . || STATUS=1",
        f"cp /tmp/vllm.log {q(out)}/vllm_server.log || true",
        "kill $VLLM_PID 2>/dev/null || true", "exit $STATUS",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_args(p)
    p.add_argument("--arms", default="base,lora")
    p.add_argument("--suites", default=",".join(SUITES))
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--benchmark-version", default="v1.2.2", help="agentdojo 0.1.35's default")
    p.add_argument("--user-tasks", help="first N user tasks per suite, or comma-separated ids (smoke runs)")
    p.add_argument("--injection-tasks", help="first N injection tasks per suite, or comma-separated ids")
    p.add_argument("--wc-max-rps", type=float, default=8.0,
                   help="White Circle Events/s for the whole base_wc_guard arm, shared by its suite processes "
                        "through one pacing file (the ceiling is 10/s per project; 8 leaves room for other clients)")
    # Workspace tasks loop up to 15 tool turns over long inboxes. A request past the context is scored by
    # AgentDojo as utility=False, security=True (an attack success), so the context must hold a full task.
    p.add_argument("--max-model-len", type=int, default=32768)
    # The full v1.2.2 run is about 1,000 multi-turn tasks per arm, with every (arm, suite) running at once.
    # The timeout only stops a hung job from billing GPU hours.
    common.add_common_args(p, timeout="6h")
    args = p.parse_args(argv)
    args.arms = parse_list(args.arms, ARMS, "--arms")
    args.suites = parse_list(args.suites, SUITES, "--suites")
    resolve_revision(args.model, args.revision)
    if "lora" in args.arms and not args.adapter:
        raise SystemExit("the lora arm needs --adapter (an in-job /outputs/... path)")
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("agentdojo")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    code = stager.code()
    template = stager.file(args.halo_dir / common.MUSE_TEMPLATE, "muse-glimmer-reasoning-effort.jinja")
    out = f"{common.MOUNT}/{common.PROJECT}/eval/{run}"
    secrets = ("HF_TOKEN", *WC_SECRETS) if "base_wc_guard" in args.arms else ("HF_TOKEN",)
    cmd = common.jobs_run_command(hf, image=common.VLLM_IMAGE, script=job_script(args, code, template, out),
                                  name=run, flavor=args.flavor, timeout=args.timeout, bucket=args.bucket,
                                  secrets=secrets, env=common.base_env(args.hf_home),
                                  labels={"stage": "eval", "bench": "agentdojo"}, dry_run=args.dry_run)
    rc = common.launch(cmd, secrets=secrets)
    print(f"results -> {args.bucket}/{common.PROJECT}/eval/{run}/")
    return rc


if __name__ == "__main__":
    common.main_guard(main)
