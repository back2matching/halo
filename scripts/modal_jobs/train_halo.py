"""Halo training on Modal GPUs (H200 or B200): SFT, rollout sampling, warm offline GRPO, merging.

Every job overlays Halo's ``competition`` branch onto ``/workspace`` (``scripts/hf_jobs``' checkout step),
writes its outputs under the Volume's ``boundary-glimmer/<kind>/<run>/`` and commits them, so the model
cache (``HF_HOME=/mnt/halo/hf``, the 60 GB Muse-Glimmer-30B downloaded once) is shared by every job.
The in-container steps are the HF Jobs launchers' own (``launch_sft``, ``launch_sample_rollouts``,
``launch_offline_grpo``, ``launch_merge_lora``), with the Volume path in place of the bucket mount.

    python scripts/modal_jobs/train_halo.py sft --data data/halo_sft_train.jsonl --max-steps 20 --dry-run
    python scripts/modal_jobs/train_halo.py sample-rollouts --data data/train.jsonl \\
        --adapter checkpoints/sft-rft-v3 --dry-run
    python scripts/modal_jobs/train_halo.py grpo-offline --score --candidates-run rollouts-20261206-010203 \\
        --merge-adapter checkpoints/sft-rft-v3 --compose-with checkpoints/sft-rft-v3 --dry-run
    python scripts/modal_jobs/train_halo.py grpo-offline --score --wc-score --wc-rewards wc_rewards.yaml \\
        --candidates-run rollouts-20261206-010203 --dry-run
    python scripts/modal_jobs/train_halo.py merge --adapter checkpoints/sft-rft-v3 --gpu none --dry-run

``--sync`` copies a finished run to the private bucket ``hf://buckets/back2matching/halo-runs/`` through
this PC (the bucket is checked to be private first; nothing is ever made public). ``--download`` or
``--out-dir`` also fetches it here. White Circle credits: ``--wc-score`` scores every candidate with
Halo's ``score_offline_grpo.py`` (the ``whitecircle-secret``); the other steps spend none.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf_jobs"))

import common  # noqa: E402
import launch_offline_grpo  # noqa: E402  the verified config rewrite and in-job scoring step
import launch_sample_rollouts  # noqa: E402  the verified rollout job script
from common import CODE, HF_SECRET, MOUNT, MUSE_MODEL, MUSE_REVISION, TEMPLATE, WC_SECRET  # noqa: E402

CONFIGS = common.REPO / "configs" / "halo"
SFT_CONFIG = CONFIGS / "sft_muse_glimmer_lora.yaml"
GRPO_CONFIG = CONFIGS / "offline_grpo_muse_glimmer_lora.yaml"
KINDS = ("sft", "sample-rollouts", "grpo-offline", "merge")
WARM_BASE = "/tmp/warm-base"  # merged weights on the container's own disk (60 GB): that job takes the big disk
MERGED_OUT = "/tmp/merged"
BIG_DISK_MB = 512 * 1024  # Modal ephemeral_disk minimum is 524288 MiB (512 GiB; max 3145728 MiB)
CPU, MEMORY_MB = 16, 65536
DEFAULT_HOURS = {"sft": 6.0, "sample-rollouts": 3.0, "grpo-offline": 6.0, "merge": 2.0}
MAX_HOURS = 24  # whole hours: Modal's timeout is whole seconds and takes an int (a float fails at app.run)
COMPOSED = "composed-r64"


REMOTE_KIND = {"sft": "checkpoints", "sample-rollouts": "grpo", "grpo-offline": "checkpoints", "merge": "merged"}


@dataclass
class Plan:
    kind: str
    run: str
    gpu: str | None  # None: CPU only (merge)
    script: str
    inputs: list[common.Input]
    secrets: list[str]
    timeout: int
    out_dir: Path | None  # download here afterwards (None: leave it on the Volume)
    sync: str | None  # bucket path to copy the run to
    big_disk: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def remote_out(self) -> str:
        """The Volume-relative folder the job writes (what download and ``modal volume ls`` take)."""
        return f"{common.PROJECT}/{REMOTE_KIND[self.kind]}/{self.run}"

    @property
    def image_kind(self) -> str:
        return "vllm" if self.kind == "sample-rollouts" else "halo"


# --------------------------------------------------------------------------------------------
# Helpers (pure)
# --------------------------------------------------------------------------------------------


def heredoc(path: str, text: str, marker: str = "BG_CONFIG_EOF") -> str:
    if any(line.strip() == marker for line in text.splitlines()):
        raise SystemExit("config text contains the heredoc marker")
    return f"cat > {shlex.quote(path)} <<'{marker}'\n{text.rstrip()}\n{marker}"


def landed(output_dir: str) -> str:
    """Fail the job when no checkpoint landed in the output dir (guards against silent drops)."""
    return (f"ls -d {shlex.quote(output_dir)}/checkpoint-*/ >/dev/null || "
            f"{{ echo 'no checkpoint landed in {output_dir}'; exit 1; }}")


def checkout(branch: str) -> str:
    return common.hf.halo_checkout_script(branch)


def dir_input(item: common.Input) -> common.Input:
    return common.Input(item.remote, item.local, item.bucket, kind="dir")


def stage_dataset(args: argparse.Namespace, category: str) -> tuple[str, common.Input | None]:
    """``--data`` (local file, uploaded) or ``--dataset`` (already on the Volume) -> (container path, upload)."""
    if bool(args.data) == bool(args.dataset):
        raise SystemExit("pass exactly one of --data (a local file) and --dataset (a Volume path)")
    spec, flag = (str(args.data), "--data") if args.data else (str(args.dataset), "--dataset")
    item = common.plan_input(spec, category=category, kind="file", flag=flag)
    return item.path, item


def resolve_config(spec: str, default: Path) -> Path:
    config = Path(spec)
    if not config.is_absolute() and not config.exists():
        config = CONFIGS / spec
    if not config.is_file():
        raise SystemExit(f"--config: no such file {spec}")
    return config


def gpu_choice(args: argparse.Namespace) -> str | None:
    # The vLLM image is a Hopper build: rollouts always run on H200, whatever --gpu says.
    allowed = ("H200", "B200", "none") if args.kind == "merge" else (
        ("H200",) if args.kind == "sample-rollouts" else tuple(common.GPU_IMAGES))
    if args.gpu not in allowed:
        raise SystemExit(f"--gpu must be one of {', '.join(allowed)} for {args.kind} (got {args.gpu!r})")
    return None if args.gpu == "none" else args.gpu


# --------------------------------------------------------------------------------------------
# Subcommand plans (pure: build the script and the uploads, nothing is staged)
# --------------------------------------------------------------------------------------------


def plan_sft(args: argparse.Namespace) -> Plan:
    dataset, data_item = stage_dataset(args, "data")
    config = resolve_config(args.config, SFT_CONFIG)
    run = args.run_name or common.run_id("sft")
    output_dir = common.vol(f"checkpoints/{run}")
    overrides: dict[str, object] = {"output_dir": output_dir}
    if args.max_steps:
        # A smoke run evaluates and saves on its last step: the YAML's own 40 would never be reached, and the
        # landed check below could not then tell a broken save path from a short run.
        overrides.update(max_steps=args.max_steps, eval_steps=args.max_steps, save_steps=args.max_steps)
    text = common.hf.rewrite_yaml(config.read_text(encoding="utf-8"), dataset=dataset, overrides=overrides)
    cfg = f"{CODE}/config-{run}.yaml"
    script = "\n".join([checkout(args.halo_branch), heredoc(cfg, text), f"halo launch sft {shlex.quote(cfg)}",
                        landed(output_dir)])
    return Plan("sft", run, gpu_choice(args), script, common.unique_inputs([data_item]), [HF_SECRET],
                round(args.timeout_hours * 3600), out_dir(args, run), sync_target(args, run),
                notes=[f"dataset {dataset}", f"config {config.name} -> {cfg}"])


def plan_rollouts(args: argparse.Namespace) -> Plan:
    tasks, task_item = stage_dataset(args, "data")
    model, revision, model_item = common.model_input(args.model, args.revision)
    adapter, adapter_item = common.adapter_input(args.adapter, ["lora"] if args.adapter else [])
    run = args.run_name or common.run_id("rollouts")
    out = common.vol(f"grpo/{run}")
    ns = SimpleNamespace(model=model, revision=revision, max_model_len=args.max_model_len, adapter=adapter,
                         max_lora_rank=args.max_lora_rank, k=args.k, policy_k=args.policy_k, base_k=args.base_k,
                         temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                         concurrency=args.concurrency, seed=args.seed, split=args.split, limit=args.limit)
    script = launch_sample_rollouts.job_script(ns, CODE, TEMPLATE, tasks, out)
    return Plan("sample-rollouts", run, gpu_choice(args), script,
                common.unique_inputs([model_item, adapter_item, task_item]), [HF_SECRET],
                round(args.timeout_hours * 3600), out_dir(args, run), sync_target(args, run),
                notes=[f"tasks {tasks} (split {args.split})", f"K={args.k} per task, "
                      f"policy_k={ns.policy_k if ns.policy_k is not None else args.k - args.base_k}"])


def plan_grpo(args: argparse.Namespace) -> Plan:
    run = args.run_name or common.run_id("offline-grpo")
    out = common.vol(f"grpo/{run}")
    inputs: list[common.Input | None] = []
    secrets = [HF_SECRET]
    steps, notes = [checkout(args.halo_branch), f"mkdir -p {shlex.quote(out)}"], []

    # 1. The scored dataset: candidates scored in-job (--score), or a scored JSONL given.
    if args.score or args.wc_score:
        if not args.candidates and not args.candidates_run:
            raise SystemExit("--score needs --candidates (a Volume candidates.jsonl) or --candidates-run "
                             "(a sample-rollouts run name)")
        if args.candidates and args.candidates_run:
            raise SystemExit("--candidates and --candidates-run name the same file: give one")
        if args.candidates and not common.volume_path(args.candidates):
            raise SystemExit("--candidates is a Volume path: vol:boundary-glimmer/grpo/<run>/candidates.jsonl "
                             "(upload a local file with: python scripts/modal_jobs/sync_volume.py put)")
        candidates = (common.volume_path(args.candidates) if args.candidates
                      else common.vol(f"grpo/{args.candidates_run}/candidates.jsonl"))
        scored, wc_scored = f"{out}/scored.jsonl", f"{out}/wc_scored.jsonl"
        score = [f"PYTHONPATH={CODE}/hf_jobs:{CODE}/src python3 {CODE}/hf_jobs/launch_offline_grpo.py score "
                 f"--input {shlex.quote(candidates)} --output {shlex.quote(scored)} "
                 f"--w-det {args.w_det} --w-wc {args.w_wc}"]
        steps.append(" ".join(score))  # deterministic r_det; also writes the .wc_input.jsonl White Circle scores
        if args.wc_score:
            if not args.wc_rewards:
                raise SystemExit("--wc-score needs --wc-rewards: the rewards YAML from "
                                 "`launch_offline_grpo.py policies --create` (local or Volume path)")
            rewards = common.plan_input(args.wc_rewards, category="wc", kind="file", flag="--wc-rewards")
            inputs.append(rewards)
            secrets.append(WC_SECRET)
            steps += [f"python3 scripts/before_training/score_offline_grpo.py {shlex.quote(rewards.path)} "
                      f"--input {shlex.quote(scored + '.wc_input.jsonl')} --output {shlex.quote(wc_scored)}",
                      " ".join(score + ["--wc-scored", shlex.quote(wc_scored)])]
            notes.append("White Circle scores every candidate before training (billed against WC credits)")
        dataset = scored
        notes.append(f"candidates {candidates}")
    else:
        dataset, dataset_item = stage_dataset(args, "grpo")
        inputs.append(dataset_item)

    # 2. The base model: the config's Hub model, a merged model, or an adapter folded in first (warm start).
    base_model, model_item = args.base_model or None, None
    if args.base_model:
        base_model, _, model_item = common.model_input(args.base_model, args.base_revision, "--base-model")
        inputs.append(model_item)
    big_disk = False
    if args.merge_adapter:
        adapter_item = dir_input(common.plan_input(args.merge_adapter, category="adapters", kind="dir",
                                                    flag="--merge-adapter"))
        inputs.append(adapter_item)
        base_model, big_disk = WARM_BASE, True
        steps += ["rm -rf " + WARM_BASE, "df -h /tmp",
                  f"test -f {shlex.quote(adapter_item.path)}/adapter_config.json || "
                  f"{{ echo 'no adapter_config.json in {adapter_item.path}'; exit 1; }}",
                  "python3 scripts/after_training/merge_peft_adapters.py "
                  f"--adapter_dir {shlex.quote(adapter_item.path)} --output_dir {WARM_BASE} "
                  f"--base_revision {shlex.quote(args.merge_base_revision)} --streaming"]
        notes.append(f"warm start: {adapter_item.path} folded into {WARM_BASE}")

    # 3. The training YAML: dataset, output_dir, base model (a local base loses its Hub revision line).
    config = resolve_config(args.config, GRPO_CONFIG)
    output_dir = common.vol(f"checkpoints/{run}")
    overrides: dict[str, object] = {"output_dir": output_dir}
    if args.max_steps:
        overrides["max_steps"] = args.max_steps
    text = launch_offline_grpo.train_config(config.read_text(encoding="utf-8"), dataset=dataset,
                                            overrides=overrides, base_model=base_model)
    cfg = f"{CODE}/config-{run}.yaml"
    steps += [heredoc(cfg, text), f"halo launch grpo/offline {shlex.quote(cfg)}", landed(output_dir)]

    # 4. Optional: compose the trained adapter with another (two rank-32 adapters -> one rank-64).
    if args.compose_with:
        other = dir_input(common.plan_input(args.compose_with, category="adapters", kind="dir", flag="--compose-with"))
        inputs.append(other)
        composed = f"{output_dir}/{COMPOSED}"
        steps += [f"LAST=$(ls -d {shlex.quote(output_dir)}/checkpoint-* | sort -V | tail -1)",
                  f"PYTHONPATH={CODE}/src python3 -m boundary_glimmer.compose_lora --adapter1 \"$LAST\" "
                  f"--adapter2 {shlex.quote(other.path)} --out {shlex.quote(composed)}"]
        notes.append(f"composed adapter -> {composed}")
    return Plan("grpo-offline", run, gpu_choice(args), "\n".join(steps), common.unique_inputs(inputs), secrets,
                round(args.timeout_hours * 3600), out_dir(args, run), sync_target(args, run),
                big_disk, notes)


def plan_merge(args: argparse.Namespace) -> Plan:
    adapter_item = dir_input(common.plan_input(args.adapter, category="adapters", kind="dir", flag="--adapter"))
    run = args.run_name or common.run_id("merged")
    out = common.vol(f"merged/{run}")
    merge = ["python3", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_item.path,
             "--output_dir", MERGED_OUT]
    if args.base_revision:
        merge += ["--base_revision", args.base_revision]
    if args.streaming:
        merge.append("--streaming")
    verify = f"PYTHONPATH={CODE}/hf_jobs:{CODE}/src python3 {CODE}/hf_jobs/launch_merge_lora.py verify --dir {MERGED_OUT}"
    script = "\n".join([
        checkout(args.halo_branch),
        f"test -f {shlex.quote(adapter_item.path)}/adapter_config.json || "
        f"{{ echo 'no adapter_config.json in {adapter_item.path}'; exit 1; }}",
        "rm -rf " + MERGED_OUT, "df -h /tmp", " ".join(shlex.quote(c) for c in merge), verify,
        f"test ! -e {shlex.quote(out)} || {{ echo '{out} already exists; pick another --run-name'; exit 1; }}",
        f"mkdir -p {shlex.quote(out)} && cp -r {MERGED_OUT}/. {shlex.quote(out)}/ && sync",
        f"echo 'merged model -> {out}'"])
    return Plan("merge", run, gpu_choice(args), script, common.unique_inputs([adapter_item]), [HF_SECRET],
                round(args.timeout_hours * 3600), out_dir(args, run), sync_target(args, run),
                big_disk=True, notes=[f"adapter {adapter_item.path} -> {out}"])


def out_dir(args: argparse.Namespace, run: str) -> Path | None:
    if args.out_dir:
        return Path(args.out_dir)
    return common.DEFAULT_OUT_ROOT / run if args.download else None


def sync_target(args: argparse.Namespace, run: str) -> str | None:
    if not args.sync:
        return None
    return f"{args.bucket.rstrip('/')}/{common.PROJECT}/{REMOTE_KIND[args.kind]}/{run}"


def describe(plan: Plan) -> None:
    facts = {
        "app": f"bg-{plan.kind}",
        "tokens": f"MODAL_TOKEN_ID/SECRET {common.secret_status(['MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'])}",
        "volume": f"{common.VOLUME_NAME} v2 at {MOUNT} (HF_HOME={MOUNT}/hf: Muse-Glimmer-30B downloads once)",
        "image": (f"{common.VLLM_IMAGE} (+ modal client, our code, chat template)" if plan.image_kind == "vllm"
                  else f"{common.GPU_IMAGES[plan.gpu or 'H200']} (+ Halo checkout, modal client, our code)"),
        "gpu": plan.gpu or "none (CPU)",
        "cpu": f"cpu={CPU}, memory={MEMORY_MB} MB"
               + (f", ephemeral disk {BIG_DISK_MB // 1024} GB" if plan.big_disk else ""),
        "timeout": f"{plan.timeout // 3600} h",
        "secrets": ", ".join(plan.secrets),
        "inputs": "; ".join(f"{item.bucket or item.local} -> vol:{item.remote}" for item in plan.inputs)
                  or "none (all on the Volume)",
        "outputs": f"vol:{plan.remote_out} (committed)" + (f" -> {plan.out_dir}" if plan.out_dir else "")
                   + (f" -> {plan.sync}" if plan.sync else ""),
    }
    for number, note in enumerate(plan.notes, start=1):
        facts[f"note {number}"] = note
    common.describe(f"train_halo {plan.kind}", facts, [(plan.kind, plan.script)])


# --------------------------------------------------------------------------------------------
# The Modal app (remote functions use only stdlib names, their arguments, this module's own
# functions and the module-level VOLUME; never `common`)
# --------------------------------------------------------------------------------------------

try:
    import modal
except ImportError:  # --dry-run and the tests need no Modal client
    modal = None

if modal is not None:
    VOLUME = common.volume(modal)
    app = modal.App("bg-train-halo")

    def _run(script: str) -> int:
        VOLUME.reload()
        for sub in ("hf", "hf/datasets", "tmp", "boundary-glimmer"):
            os.makedirs(f"{MOUNT}/{sub}", exist_ok=True)
        proc = subprocess.run(["bash", "-lc", script])
        VOLUME.commit()
        return proc.returncode

    # An image binds at the decorator and with_options cannot change it: one function per GPU image. A CPU
    # job needs its own function too: with_options(gpu=None) cannot unset a decorator's GPU in Modal 1.7.
    @app.function(image=common.halo_image(modal, "H200"), volumes={MOUNT: VOLUME}, timeout=MAX_HOURS * 3600,
                  cpu=CPU, memory=MEMORY_MB, ephemeral_disk=BIG_DISK_MB)
    def run_halo_cpu(script: str) -> int:
        """(no GPU) a CPU merge, with the container disk a 60 GB merged base model needs."""
        return _run(script)

    @app.function(image=common.halo_image(modal, "H200"), gpu="H200", volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600, cpu=CPU, memory=MEMORY_MB)
    def run_halo_h200(script: str) -> int:
        """(in a Halo hopper container) one training job's bash script, then commit."""
        return _run(script)

    @app.function(image=common.halo_image(modal, "H200"), gpu="H200", volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600, cpu=CPU, memory=MEMORY_MB, ephemeral_disk=BIG_DISK_MB)
    def run_halo_big_h200(script: str) -> int:
        """Same, with the container disk a 60 GB merged base model needs (warm start, merge)."""
        return _run(script)

    @app.function(image=common.halo_image(modal, "B200"), gpu="B200", volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600, cpu=CPU, memory=MEMORY_MB)
    def run_halo_b200(script: str) -> int:
        """(in a Halo blackwell container) one training job's bash script, then commit."""
        return _run(script)

    @app.function(image=common.halo_image(modal, "B200"), gpu="B200", volumes={MOUNT: VOLUME},
                  timeout=MAX_HOURS * 3600, cpu=CPU, memory=MEMORY_MB, ephemeral_disk=BIG_DISK_MB)
    def run_halo_big_b200(script: str) -> int:
        """Same, with the container disk a 60 GB merged base model needs (warm start, merge)."""
        return _run(script)

    FUNCTIONS = {("H200", False): run_halo_h200, ("H200", True): run_halo_big_h200,
                 ("B200", False): run_halo_b200, ("B200", True): run_halo_big_b200,
                 (None, True): run_halo_cpu}  # a CPU job only ever comes with big_disk (the merge)

    @app.function(image=common.vllm_image(modal), volumes={MOUNT: VOLUME}, timeout=MAX_HOURS * 3600,
                  cpu=CPU, memory=MEMORY_MB, gpu="H200")
    def run_vllm(script: str) -> int:
        """(in the vLLM image) the rollout job's bash script, then commit."""
        return _run(script)
else:
    app = None  # this Python has no Modal client: a live run says so; --dry-run never gets here


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _add_common(sp: argparse.ArgumentParser, kind: str) -> None:
    if kind == "sample-rollouts":
        gpu_help = "H200 only (the vLLM image is a Hopper build)"
    elif kind == "merge":
        gpu_help = "H200 (hopper image), B200 (blackwell image) or none (merge on CPU)"
    else:
        gpu_help = "H200 (hopper image) or B200 (blackwell image)"
    sp.add_argument("--gpu", default="H200", help=gpu_help)
    sp.add_argument("--halo-branch", default="competition")
    sp.add_argument("--timeout-hours", type=float, default=DEFAULT_HOURS[kind],
                    help=f"at most {MAX_HOURS:g}; only stops a hung container from billing GPU hours")
    sp.add_argument("--run-name", help=f"run folder name (default: <kind>-<UTC timestamp>)")
    sp.add_argument("--out-dir", help="download the run folder here afterwards")
    sp.add_argument("--download", action="store_true",
                    help=f"download the run folder to {common.DEFAULT_OUT_ROOT}/<run>")
    sp.add_argument("--sync", action="store_true", help="also copy the run to the private bucket (--bucket)")
    sp.add_argument("--bucket", default=common.DEFAULT_BUCKET, help="private bucket for --sync")
    sp.add_argument("--dry-run", action="store_true", help="validate and print the plan; nothing is uploaded or run")
    common.detach_flags(sp)
    sp.set_defaults(kind=kind)


def _add_data_source(sp: argparse.ArgumentParser, what: str) -> None:
    src = sp.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help=f"local {what}, uploaded to the Volume")
    src.add_argument("--dataset", help=f"{what} already on the Volume (vol:boundary-glimmer/... or hf://buckets/...)")


def _add_adapter(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--adapter", help="LoRA adapter: Volume path (vol:boundary-glimmer/...), hf://buckets/... "
                                      "or a local folder")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="kind", required=True)

    sft = sub.add_parser("sft", help="Halo SFT from a {messages, tools} JSONL")
    _add_data_source(sft, "SFT JSONL")
    sft.add_argument("--config", default=str(SFT_CONFIG), help="Halo SFT YAML (a repo path or a file)")
    sft.add_argument("--max-steps", type=int, help="stop after N optimizer steps (smoke runs)")
    _add_common(sft, "sft")

    ro = sub.add_parser("sample-rollouts", help="serve the policy with vLLM and sample GRPO candidates")
    _add_data_source(ro, "task JSONL (BoundaryTask rows)")
    ro.add_argument("--model", default=MUSE_MODEL, help="Hub id (the base), or a merged model path (no --revision)")
    ro.add_argument("--revision", help="Hub revision (default for Muse Glimmer: the pinned one)")
    _add_adapter(ro)
    ro.add_argument("--k", type=int, default=6, help="completions per task")
    ro.add_argument("--policy-k", type=int, help="completions from the policy (default: k - base-k)")
    ro.add_argument("--base-k", type=int, default=0, help="completions from Base (adapter serving only)")
    ro.add_argument("--max-model-len", type=int, default=16384)
    ro.add_argument("--max-lora-rank", type=int, default=common.MAX_LORA_RANK,
                    help=f"served LoRA rank ceiling (default {common.MAX_LORA_RANK})")
    ro.add_argument("--split", default="train", help="task split to sample ('all' = train and val)")
    ro.add_argument("--limit", type=int, help="first N tasks only (smoke runs)")
    ro.add_argument("--temperature", type=float, default=0.9)
    ro.add_argument("--top-p", type=float, default=0.95)
    ro.add_argument("--max-tokens", type=int, default=2048)
    ro.add_argument("--concurrency", type=int, default=16)
    ro.add_argument("--seed", type=int, default=1000)
    _add_common(ro, "sample-rollouts")

    gr = sub.add_parser("grpo-offline", help="offline GRPO from a scored dataset (or candidates, with --score)")
    data = gr.add_mutually_exclusive_group()
    data.add_argument("--data", help="local scored JSONL, uploaded")
    data.add_argument("--dataset", help="scored JSONL already on the Volume")
    gr.add_argument("--score", action="store_true", help="score candidates in-job (deterministic r_det) first")
    gr.add_argument("--wc-score", action="store_true",
                    help="also score every candidate with White Circle (Halo's score_offline_grpo.py; credits)")
    gr.add_argument("--candidates", help="candidates.jsonl on the Volume (vol:boundary-glimmer/grpo/<run>/...)")
    gr.add_argument("--candidates-run", help="a sample-rollouts run name (its candidates.jsonl)")
    gr.add_argument("--wc-rewards", help="the rewards YAML from `launch_offline_grpo.py policies --create`")
    gr.add_argument("--w-det", type=float, default=0.65)
    gr.add_argument("--w-wc", type=float, default=0.35)
    gr.add_argument("--base-model", help="replace model_name_or_path: a Hub id or a merged model path (warm start)")
    gr.add_argument("--base-revision", help="Hub revision for a Hub --base-model")
    gr.add_argument("--merge-adapter", help="LoRA adapter folded into the base before training (warm start)")
    gr.add_argument("--merge-base-revision", default=MUSE_REVISION)
    gr.add_argument("--compose-with", help="LoRA adapter to compose the trained one with -> composed-r64")
    gr.add_argument("--config", default=str(GRPO_CONFIG), help="Halo offline GRPO YAML (a repo path or a file)")
    gr.add_argument("--max-steps", type=int, help="stop after N optimizer steps (smoke runs)")
    _add_common(gr, "grpo-offline")

    mg = sub.add_parser("merge", help="fold a LoRA adapter into the base: a merged model vLLM serves directly")
    mg.add_argument("--adapter", required=True, help="LoRA adapter: Volume path, hf://buckets/... or local folder")
    mg.add_argument("--base-revision", default=MUSE_REVISION)
    mg.add_argument("--streaming", action="store_true", default=True,
                    help="stream shard by shard (default; the only mode that fits beside the base weights)")
    _add_common(mg, "merge")

    args = p.parse_args(argv)
    if not 0 < args.timeout_hours <= MAX_HOURS:
        raise SystemExit(f"--timeout-hours must be in (0, {MAX_HOURS:g}]")
    if args.finalize_only and not args.run_name:
        raise SystemExit("--finalize-only needs --run-name (the run folder already on the Volume)")
    return args


def make_plan(args: argparse.Namespace) -> Plan:
    return {"sft": plan_sft, "sample-rollouts": plan_rollouts, "grpo-offline": plan_grpo, "merge": plan_merge}[
        args.kind](args)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    plan = make_plan(args)
    if args.dry_run:
        describe(plan)
        return 0
    common.load_env()
    common.modal_env()
    status = 0
    if not args.finalize_only:
        if app is None:
            raise SystemExit(f"this Python has no `modal` client; run with {common.VENV / 'python.exe'}")
        function = run_vllm if plan.image_kind == "vllm" else FUNCTIONS[(plan.gpu, plan.big_disk)]
        common.stage_inputs(plan.inputs, dry_run=False)
        missing = common.missing_secrets(plan.secrets)
        if missing:
            raise SystemExit(f"Modal secret(s) missing: {', '.join(missing)}; run "
                             "python scripts/modal_jobs/setup_secrets.py first")
        modal = common.load_modal()
        secrets = [modal.Secret.from_name(name) for name in plan.secrets]
        options: dict[str, object] = {"secrets": secrets, "timeout": plan.timeout}  # the GPU is the decorator's
        with app.run(detach=args.detach):
            result = common.spawn_and_wait(function.with_options(**options), [(plan.script,)],
                                           limit=plan.timeout + 600)[0]
        status = 1 if isinstance(result, BaseException) else result
        if isinstance(result, BaseException):
            print(f"{plan.kind}: FAILED {type(result).__name__}: {result}")
    if plan.out_dir:
        status |= common.download(plan.remote_out, plan.out_dir, dry_run=False)
    if plan.sync:
        local, scratch = plan.out_dir, None
        if local is None:
            scratch = Path(tempfile.mkdtemp(prefix="bg-modal-sync-"))
            local = scratch / plan.run
            status |= common.download(plan.remote_out, local, dry_run=False)
        if local.is_dir() and any(local.iterdir()):  # a failed download must not push an empty folder
            common.push_bucket(local, plan.sync, dry_run=False)  # exits with a message if the upload fails
        else:
            print(f"not syncing {plan.sync}: {local} is empty (the run or the download did not finish)")
            status = status or 1
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    print(f"run -> vol:{plan.remote_out}" + (f" and {plan.out_dir}" if plan.out_dir else "")
          + (f" and {plan.sync}" if plan.sync else ""))
    return 1 if status else 0


if __name__ == "__main__":
    common.main_guard(main)
