"""Merge a trained LoRA adapter into Muse Glimmer with Halo's own merge script, as one HF Job.

The merged checkpoint is the warm start for Stage-2 GRPO (launch_offline_grpo.py train --base-model) and a
model vLLM serves directly (launch_eval.py / launch_sample_rollouts.py --model /outputs/...).

``--streaming`` (default) folds the adapter shard by shard without loading the 60 GB model, so a CPU flavor
does it; ``--flavor h200`` / ``--no-streaming`` stay available. The merge writes to the container's local
disk (``/tmp/merged``), because many small random writes on the FUSE bucket mount are slow, is checked there
(``verify``), and only then is copied whole to ``/outputs/boundary-glimmer/merged/<run>`` and checked again
there: a merge or a copy that fails its check never stays in the bucket looking like a model.

    python scripts/hf_jobs/launch_merge_lora.py --adapter /outputs/boundary-glimmer/checkpoints/sft-v1 --dry-run
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hf_jobs_common as common  # noqa: E402

LOCAL_OUT = "/tmp/merged"


def verify_merged(directory: str | Path) -> dict:
    """What Halo and vLLM need from a merged checkpoint: ``config.json``, at least one ``*.safetensors``, and
    no top-level ``adapter_config.json`` (Halo's reject_adapter_directory refuses a model directory holding
    one). Raises SystemExit naming every problem; returns the file list and total size."""
    root = Path(directory)
    if not root.is_dir():
        raise SystemExit(f"merged output {root} does not exist")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    top = {p.name for p in root.iterdir() if p.is_file()}
    problems = []
    if "config.json" not in top:
        problems.append("no config.json")
    if not any(name.endswith(".safetensors") for name in top):
        problems.append("no *.safetensors weights")
    if "adapter_config.json" in top:
        problems.append("adapter_config.json at the top level (Halo would refuse it as an adapter directory)")
    if problems:
        raise SystemExit(f"merged output {root} is not a usable model: " + "; ".join(problems))
    sizes = {p.relative_to(root).as_posix(): p.stat().st_size for p in files}
    return {"dir": str(root), "files": len(sizes), "total_bytes": sum(sizes.values()),
            "total_gb": round(sum(sizes.values()) / 1e9, 2),
            "safetensors": sum(1 for name in sizes if name.endswith(".safetensors")),
            "has_tokenizer": "tokenizer_config.json" in top, "file_list": sizes}


def job_script(args: argparse.Namespace, code: str, out: str) -> str:
    q = shlex.quote
    merge = ["python3", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", args.adapter,
             "--output_dir", LOCAL_OUT]
    if args.base_revision:
        merge += ["--base_revision", args.base_revision]
    if args.streaming:
        merge.append("--streaming")
    verify = f"PYTHONPATH={q(code)}/hf_jobs:{q(code)}/src python3 {q(code)}/hf_jobs/launch_merge_lora.py verify --dir"
    lines = [
        common.halo_checkout_script(args.halo_branch),
        f"test -f {q(args.adapter)}/adapter_config.json || {{ echo 'no adapter_config.json in {args.adapter}'; exit 1; }}",
        f"rm -rf {LOCAL_OUT}", "df -h /tmp",
        " ".join(q(c) for c in merge),
        f"{verify} {LOCAL_OUT}",
    ]
    if getattr(args, "private_hub_repo", None):
        repo = args.private_hub_repo
        lines += [
            "python3 -c " + q(
                f"import os; from huggingface_hub import HfApi; api = HfApi(token=os.environ['HF_TOKEN']); "
                f"api.create_repo({repo!r}, repo_type='model', private=True, exist_ok=True); "
                f"info = api.repo_info({repo!r}, repo_type='model'); "
                f"assert info.private is True, f'refusing non-private repo: {repo}'; "
                f"api.upload_folder(folder_path={LOCAL_OUT!r}, repo_id={repo!r}, repo_type='model'); "
                f"print('uploaded merged model to private Hub repo:', {repo!r})"
            ),
        ]
    else:
        # Use synchronous hf buckets sync (falling back to cp + sync) because FUSE bucket mounts flush 60 GB
        # asynchronously and can drop shards if the job exits right after cp -r.
        remote_target = f"{args.bucket.rstrip('/')}/{common.PROJECT}/merged/{args.run_name or Path(out).name}"
        lines += [
            f"test ! -e {q(out)} || {{ echo '{out} already exists; pick another --run-name'; exit 1; }}",
            f"(command -v hf >/dev/null && hf buckets sync {LOCAL_OUT} {q(remote_target)}) || "
            f"{{ mkdir -p {q(out)} && cp -r {LOCAL_OUT}/. {q(out)}/ && sync; }}",
            f"echo 'merged model -> {out}'",
        ]
    return "\n".join(lines)


def launch(args: argparse.Namespace) -> int:
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    run = args.run_name or common.run_id("merge")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    code = stager.code()
    out = f"{common.MOUNT}/{common.PROJECT}/merged/{run}"
    cmd = common.jobs_run_command(hf, image=common.HOPPER_IMAGE, script=job_script(args, code, out), name=run,
                                  flavor=args.flavor, timeout=args.timeout, bucket=args.bucket,
                                  env=common.base_env(args.hf_home), labels={"stage": "merge"}, dry_run=args.dry_run)
    rc = common.launch(cmd)
    print(f"merged model -> {args.bucket}/{common.PROJECT}/merged/{run} (in-job: {out})")
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd")
    v = sub.add_parser("verify", help="in-job: check a merged directory and print its files and size")
    v.add_argument("--dir", required=True)
    p.add_argument("--adapter", help="in-job path of the LoRA adapter directory (/outputs/boundary-glimmer/checkpoints/...)")
    p.add_argument("--base-revision", default=common.MUSE_REVISION,
                   help="Hub revision of the base the adapter was trained on ('' keeps the adapter's own record)")
    p.add_argument("--no-streaming", dest="streaming", action="store_false",
                   help="load the model and merge in memory (needs a GPU flavor's memory)")
    p.add_argument("--private-hub-repo",
                   help="upload merged model atomically to a PRIVATE HF Hub repo (asserts private=True)")
    p.add_argument("--halo-branch", default="competition")
    # Two hours covers the 60 GB base download, the shard-by-shard fold and the bucket copy on a CPU flavor.
    common.add_common_args(p, flavor="cpu-upgrade", timeout="2h")
    args = p.parse_args(argv)
    if args.cmd == "verify":
        report = verify_merged(args.dir)
        print(json.dumps(report, indent=1))
        return 0
    if not args.adapter:
        p.error("--adapter is required")
    if not args.adapter.startswith("/"):
        p.error("--adapter is an in-job path, e.g. /outputs/boundary-glimmer/checkpoints/<run>")
    return launch(args)


if __name__ == "__main__":
    common.main_guard(main)
