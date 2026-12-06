"""Stage 1: launch the verifier-filtered LoRA SFT warm start on one H200 (HF Jobs, Halo hopper-1.3.0).

Stages the training YAML (its ``dataset`` and ``output_dir`` pointed at the private bucket) and,
with ``--data``, a local JSONL into ``<bucket>/boundary-glimmer/jobs/<run>/``, then runs
``halo launch sft`` on Halo's competition branch. The adapter lands in
``<bucket>/boundary-glimmer/checkpoints/<run>``.

    python scripts/hf_jobs/launch_sft.py --data sft_train.jsonl --dry-run      # free
    python scripts/hf_jobs/launch_sft.py --data sft_train.jsonl                # paid: one H200
    python scripts/hf_jobs/launch_sft.py --config configs/halo/sft_gpt_oss_lora_fallback.yaml --dataset /outputs/...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hf_jobs_common as common  # noqa: E402

DEFAULT_CONFIG = common.REPO / "configs" / "halo" / "sft_muse_glimmer_lora.yaml"


def build(args: argparse.Namespace, hf: str) -> list[str]:
    run = args.run_name or common.run_id("sft")
    stager = common.Stager(hf, args.bucket, run, args.dry_run)
    dataset = stager.file(Path(args.data), "data/" + Path(args.data).name) if args.data else args.dataset
    overrides: dict[str, object] = {"output_dir": f"{common.MOUNT}/{common.PROJECT}/checkpoints/{run}"}
    if args.max_steps:
        overrides["max_steps"] = args.max_steps
    text = common.rewrite_yaml(Path(args.config).read_text(encoding="utf-8"), dataset=dataset, overrides=overrides)
    config = stager.text(text, "config.yaml", common.scratch_dir(run))
    script = "\n".join([common.halo_checkout_script(args.halo_branch), f"halo launch sft {config}"])
    print(f"adapter -> {args.bucket}/{common.PROJECT}/checkpoints/{run}")
    return common.jobs_run_command(hf, image=common.HOPPER_IMAGE, script=script, name=run, flavor=args.flavor,
                                   timeout=args.timeout, bucket=args.bucket, env=common.base_env(args.hf_home),
                                   labels={"stage": "sft"}, dry_run=args.dry_run)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="local SFT JSONL ({messages, tools}), staged into the bucket")
    src.add_argument("--dataset", help="SFT JSONL already in the bucket, as an in-job /outputs/... path")
    p.add_argument("--max-steps", type=int, help="stop after N optimizer steps (smoke runs)")
    p.add_argument("--halo-branch", default="competition")
    common.add_common_args(p, timeout="6h")
    args = p.parse_args(argv)
    common.load_env()
    hf = common.find_hf()
    common.ensure_private_bucket(hf, args.bucket)
    return common.launch(build(args, hf))


if __name__ == "__main__":
    common.main_guard(main)
