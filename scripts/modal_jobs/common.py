"""Shared plumbing for the BoundaryGlimmer Modal runners (``scripts/modal_jobs/*.py``).

Every job keeps its files on the Modal Volume v2 ``boundary-glimmer-runs``, mounted at ``/mnt/halo``:

    /mnt/halo/hf/                                 HF cache (HF_HOME): Muse-Glimmer-30B (60 GB) downloads once
    /mnt/halo/boundary-glimmer/checkpoints/<run>  Halo adapters (sft, grpo-offline)
    /mnt/halo/boundary-glimmer/merged/<run>       merged (base + adapter) models vLLM serves directly
    /mnt/halo/boundary-glimmer/data/...           datasets, task files, InjecAgent files
    /mnt/halo/boundary-glimmer/adapters/<name>    adapters uploaded from this PC or the private HF bucket
    /mnt/halo/boundary-glimmer/eval/<run>/        eval outputs (downloaded to --out-dir afterwards)
    /mnt/halo/boundary-glimmer/grpo/<run>/        rollout candidates

A job input (``--adapter``, ``--data``, a merged ``--model``) is one of:

* a Volume path: ``/mnt/halo/boundary-glimmer/...`` or ``vol:boundary-glimmer/...`` (used as is);
* ``hf://buckets/<owner>/<name>/...``: pulled to this PC, then uploaded (the bucket must be private;
  ``hf://buckets/back2matching/halo-runs/boundary-glimmer/...`` mirrors to the same Volume path);
* a local path on this PC: uploaded to ``boundary-glimmer/<category>/<name>``.

Modal reads ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` from the environment, loaded here from
``boundary_glimmer.paths.ENV_FILE``; ``~/.modal.toml`` is never relied on. Secret values are not
printed. ``--dry-run`` of every script validates and prints its plan without the network, the Modal
client or any spend, so this module imports nothing from Modal at load time.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import time
import sys
import re
import shlex
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
if not (REPO / "scripts" / "hf_jobs").is_dir():  # in a Modal container the package sits at /root/code
    REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "hf_jobs"))

import hf_jobs_common as hf  # noqa: E402  the verified HF Jobs plumbing: bucket gate, YAML rewrite, Halo checkout
import launch_injecagent  # noqa: E402  the verified vLLM serve line and Hub-revision rule

WORKDATA, ENV_FILE = hf.WORKDATA, hf.ENV_FILE  # boundary_glimmer.paths: BOUNDARY_GLIMMER_HOME / _ENV, else the pointer file
VENV = WORKDATA / ".venv" / ("Scripts" if os.name == "nt" else "bin")
VOLUME_NAME = "boundary-glimmer-runs"
MOUNT = "/mnt/halo"
PROJECT = hf.PROJECT  # "boundary-glimmer": every path this project writes sits under it
VOL_ROOT = f"{MOUNT}/{PROJECT}"
HOPPER_IMAGE = hf.HOPPER_IMAGE
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = hf.VLLM_IMAGE
GPU_IMAGES = {"H200": HOPPER_IMAGE, "B200": BLACKWELL_IMAGE}
MUSE_MODEL, MUSE_REVISION, MUSE_TEMPLATE = hf.MUSE_MODEL, hf.MUSE_REVISION, hf.MUSE_TEMPLATE
HALO_DIR = hf.HALO_DIR
IMAGE_BUILDER_VERSION = "2025.06"  # keeps Modal's runtime apart from Halo's Python packages (human-docs/modal.md)
HF_SECRET = "huggingface-secret"
WC_SECRET = "whitecircle-secret"
HF_SECRET_KEYS = ("HF_TOKEN",)
WC_SECRET_KEYS = ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_ENVIRONMENT_ID")
AGENTDOJO = "agentdojo==0.1.35"
AGENTDOJO_VERSION = "0.1.35"
DEPS = "/tmp/agentdojo-deps"  # agentdojo's own --target folder: only benchmark processes put it on PYTHONPATH
RUNS = "/tmp/agentdojo-runs"  # AgentDojo rewrites each task log on every message: local disk, copied at the end
CODE = "/root/code"  # in the image: /root/code/src/boundary_glimmer, /root/code/hf_jobs, /root/code/templates
TEMPLATE = f"{CODE}/templates/muse-glimmer-reasoning-effort.jinja"
LORA_NAME = "boundary-glimmer"
PORT = 8000
MAX_LORA_RANK = 64  # serves our composed rank-64 grpo-*-r64 adapters (and any lower rank)
WC_RPS_CEILING = 8.0  # White Circle allows 10 req/s per key; 8 leaves room for other clients
DEFAULT_OUT_ROOT = WORKDATA / "eval_results"


# --------------------------------------------------------------------------------------------
# Environment, secrets, the modal CLI
# --------------------------------------------------------------------------------------------


def env_file_keys(path: Path = ENV_FILE) -> set[str]:
    """The key names a .env file defines (no values leave this function). A dry run reports presence
    without importing the file into the process: tests run scripts in-process, and the real .env must
    not reach them (2026-12-06, a landing's gate read a real environment id)."""
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            keys.add(line.partition("=")[0].strip())
    return keys


def load_env(path: Path = ENV_FILE) -> None:
    """KEY=VALUE lines into os.environ without overriding what is already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    if "WHITECIRCLE_ENV_ID" in os.environ:
        os.environ.setdefault("WHITECIRCLE_ENVIRONMENT_ID", os.environ["WHITECIRCLE_ENV_ID"])


def secret_status(keys: Sequence[str]) -> str:
    """``present`` or ``missing`` per key name; never a value."""
    return ", ".join(f"{key}={'present' if os.environ.get(key) else 'MISSING'}" for key in keys)


def modal_env() -> dict[str, str]:
    """The environment for the `modal` CLI: the tokens from .env, never ~/.modal.toml."""
    missing = [key for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET") if not os.environ.get(key)]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)} in the environment (see {ENV_FILE}); "
                         "~/.modal.toml is not relied on")
    env = dict(os.environ)
    env.setdefault("MODAL_IMAGE_BUILDER_VERSION", IMAGE_BUILDER_VERSION)
    # The CLI prints a "✓" after a successful upload: under a cp1252 console (Windows) the child dies
    # with UnicodeEncodeError after the work is done and the runner reads a success as a failure.
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def load_modal():
    """The `modal` module for this interpreter, with the image builder version set."""
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", IMAGE_BUILDER_VERSION)
    try:
        import modal
    except ImportError:
        raise SystemExit(f"the modal client is not installed for {sys.executable}; run with "
                         f"{VENV / ('python.exe' if os.name == 'nt' else 'python')} (modal 1.7.0) or `pip install modal`") from None
    return modal


def find_modal() -> str:
    for candidate in (shutil.which("modal"), str(VENV / ("modal.exe" if os.name == "nt" else "modal"))):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit(f"the `modal` CLI is not installed (expected {VENV / ('modal.exe' if os.name == 'nt' else 'modal')})")


def quote(command: Sequence[object]) -> str:
    return " ".join(shlex.quote(str(c)) for c in command)


def modal_cli(args: Sequence[str], *, dry_run: bool = False, check: bool = True, capture: bool = False):
    """Run ``modal <args>`` with the token environment. A dry run prints the command and returns 0."""
    command = [find_modal(), *[str(a) for a in args]]
    if dry_run:
        print("[dry-run] $ " + quote(command))
        return 0
    print("$ " + quote(command), flush=True)
    done = subprocess.run(command, env=modal_env(), capture_output=capture, text=True, encoding="utf-8",
                          errors="replace")
    if check and done.returncode:
        detail = ((done.stderr or "") + (done.stdout or "")).strip()[-400:]  # either may be uncaptured
        raise SystemExit(f"`modal {' '.join(str(a) for a in args[:2])}` failed (exit {done.returncode}): {detail}")
    return done.stdout if capture else done.returncode


def missing_secrets(names: Sequence[str]) -> list[str]:
    """Named Modal secrets that do not exist yet (read from `modal secret list --json`)."""
    listed = json.loads(modal_cli(["secret", "list", "--json"], capture=True) or "[]")
    return [name for name in names if name not in {entry.get("name") for entry in listed}]


def run_id(prefix: str) -> str:
    return hf.run_id(prefix)


# --------------------------------------------------------------------------------------------
# Volume paths and job inputs
# --------------------------------------------------------------------------------------------


def vol(relative: str) -> str:
    """Project-relative Volume path -> the path a container sees."""
    return f"{VOL_ROOT}/{relative.strip('/')}"


def volume_path(spec: str) -> str | None:
    """``/mnt/halo/...`` or ``vol:...`` -> the container path; anything else -> None. No ``..``."""
    text = spec.strip()
    if text.startswith("vol:"):
        text = f"{MOUNT}/{text[4:]}"
    if not text.startswith(f"{MOUNT}/"):
        return None
    parts = text[len(MOUNT) + 1:].split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SystemExit(f"{spec!r} is not a clean Volume path")
    return text


@dataclass(frozen=True)
class Input:
    """A job input's place on the Volume. ``local`` is None when it is there already."""
    remote: str  # Volume-relative path
    local: Path | None = None
    bucket: str | None = None  # hf://buckets/<owner>/<name> the local copy is pulled from first
    kind: str = "file"  # "file" | "dir"

    @property
    def path(self) -> str:
        return f"{MOUNT}/{self.remote}"


def bucket_split(spec: str) -> tuple[str, str]:
    """``hf://buckets/<owner>/<name>/<rest>`` -> (base bucket, rest). The HF Jobs gate and the `hf` CLI
    take the base bucket only, so every path under one is split here, once."""
    if not spec.startswith("hf://buckets/"):
        raise SystemExit(f"not a bucket path (hf://buckets/<owner>/<name>/...): {spec!r}")
    match = re.fullmatch(r"hf://buckets/([^/]+/[^/]+)(?:/(.+?))?", spec.strip().rstrip("/"))
    if not match:
        raise SystemExit(f"bucket path must look like hf://buckets/<owner>/<name>/..., got {spec!r}")
    return f"hf://buckets/{match.group(1)}", match.group(2) or ""


def plan_input(spec: str, *, category: str, kind: str, flag: str) -> Input:
    """Where a job input lives in the container (see the module docstring for the three forms)."""
    if not spec:
        raise SystemExit(f"{flag} is empty")
    on_volume = volume_path(spec)
    if on_volume:
        return Input(on_volume[len(MOUNT) + 1:], kind=kind)
    if spec.startswith("hf://buckets/"):
        bucket, rest = bucket_split(spec)
        if not rest:
            raise SystemExit(f"{flag}: name a path inside the bucket, e.g. {bucket}/{PROJECT}/checkpoints/<run>")
        remote = rest if rest.startswith(f"{PROJECT}/") else f"{PROJECT}/{category}/{Path(rest).name}"
        # ``local`` is only a placeholder here: a live run pulls the folder to this PC first (stage_inputs).
        return Input(remote, Path(rest), bucket=f"{bucket}/{rest}", kind=kind)
    if spec.startswith("/outputs"):
        raise SystemExit(f"{flag}: {spec!r} is an HF Jobs in-job path. On Modal use the Volume path "
                         f"(vol:{PROJECT}/...) or hf://buckets/back2matching/halo-runs/{PROJECT}/...")
    local = Path(spec)
    if not local.exists():
        raise SystemExit(f"{flag}: no such local path {spec} (a Volume path starts with /mnt/halo/ or vol:, "
                         "a bucket path with hf://buckets/)")
    return Input(f"{PROJECT}/{category}/{local.name}", local, kind=kind)


def unique_inputs(inputs: Sequence[Input | None]) -> list[Input]:
    """Inputs that need an upload, each Volume path once, in order."""
    seen: set[str] = set()
    return [item for item in inputs if item and item.local is not None
            and not (item.remote in seen or seen.add(item.remote))]


def ensure_private_bucket(bucket: str) -> None:
    """Refuse to read a bucket that is not verifiably private (the HF Jobs gate, unchanged)."""
    hf.ensure_private_bucket(hf.find_hf(), bucket)


def fetch_bucket(item: Input, scratch: Path) -> Path:
    """Pull a private-bucket input to this PC (the `hf` CLI lives here, not in the job images)."""
    ensure_private_bucket(bucket_split(item.bucket)[0])
    target = scratch / Path(item.bucket).name
    command = [hf.find_hf(), "buckets", "sync" if item.kind == "dir" else "cp", item.bucket, str(target)]
    print("$ " + quote(command), flush=True)
    done = subprocess.run(command, env=dict(os.environ), capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"pulling {item.bucket} failed: {done.stderr.strip()[-400:]}")
    return target


def stage_inputs(inputs: Sequence[Input], *, dry_run: bool) -> None:
    """Upload job inputs to the Volume: local paths and private-bucket paths (pulled here first)."""
    scratch: Path | None = None
    try:
        for item in unique_inputs(inputs):
            local = item.local
            if item.bucket:
                if dry_run:
                    kind = "sync" if item.kind == "dir" else "cp"
                    print(f"[dry-run] $ hf buckets {kind} {item.bucket} <temp>  (after checking the bucket is private)")
                    local = Path("<temp>") / Path(item.bucket).name
                else:
                    scratch = scratch or Path(tempfile.mkdtemp(prefix="bg-modal-"))
                    local = fetch_bucket(item, scratch)
            modal_cli(["volume", "put", VOLUME_NAME, str(local), item.remote, "--force"], dry_run=dry_run)
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)


def download(remote: str, local: Path | str, *, dry_run: bool) -> int:
    """Download the Volume folder ``remote`` so that its CONTENTS are at ``local`` (recursive).

    ``modal volume get`` names each file relative to the remote folder's PARENT and writes it under the
    destination when that is an existing folder, or onto the destination path itself when it is not (every
    file replacing the previous one). So: into the destination's parent, the folder's own name lands as
    ``<parent>/<name>``; if ``local`` is not that path, it is moved there. Nothing else gets that rule right."""
    remote = remote.rstrip("/")
    local = Path(local).absolute()
    name = remote.rsplit("/", 1)[-1]
    landed = local.parent / name
    local.parent.mkdir(parents=True, exist_ok=True)
    if local == landed:  # the folder's own name is the one asked for: one download, nothing to move
        return modal_cli(["volume", "get", VOLUME_NAME, remote, str(local.parent), "--force"], dry_run=dry_run,
                         check=False)
    # Otherwise download beside it in a private folder, then swap it in: nothing of the user's is removed
    # and an existing ``local`` is replaced whole, never nested. (A single remote FILE lands as one file
    # under the same parent-relative rule, so it is swapped in the same way.)
    holding = Path(tempfile.mkdtemp(prefix=".bg-download-", dir=local.parent))
    try:
        status = modal_cli(["volume", "get", VOLUME_NAME, remote, str(holding), "--force"], dry_run=dry_run,
                           check=False)
        if status:
            print(f"download of {remote} ended with exit code {status}: the Volume copy is the record "
                  f"(fetch it with `modal volume get {VOLUME_NAME} {remote} <folder>` or --finalize-only)")
        if status or dry_run:
            return status
        fresh = holding / name
        if not fresh.exists():  # the remote path is a file: the CLI writes it under its own name
            fresh = next((p for p in holding.rglob(name) if p.is_file()), None)
        if fresh is None:
            raise SystemExit(f"nothing landed for {remote}: check `modal volume ls {VOLUME_NAME} "
                             f"{Path(remote).parent.as_posix()}`")
        if local.exists():
            if local.is_dir():
                shutil.rmtree(local)
            else:
                local.unlink()
        shutil.move(str(fresh), str(local))
        return 0
    finally:
        shutil.rmtree(holding, ignore_errors=True)


DEFAULT_BUCKET = hf.DEFAULT_BUCKET  # hf://buckets/back2matching/halo-runs, private


def push_bucket(local: Path, bucket_path: str, *, dry_run: bool) -> None:
    """Upload a local folder to a PRIVATE bucket path (``hf buckets sync``, directory either way). The
    private check comes first: this is the only way anything leaves the PC or the Volume for HF."""
    base = bucket_split(bucket_path)[0]
    if dry_run:
        print(f"[dry-run] $ hf buckets sync {local} {bucket_path}  (after checking the bucket is private)")
        return
    ensure_private_bucket(base)
    if not local.is_dir():
        raise SystemExit(f"nothing to upload at {local}")
    command = [hf.find_hf(), "buckets", "sync", str(local), bucket_path]
    print("$ " + quote(command), flush=True)
    done = subprocess.run(command, env=dict(os.environ), capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"upload to {bucket_path} failed: {done.stderr.strip()[-400:]}")


def model_input(model: str, revision: str | None, flag: str = "--model") -> tuple[str, str | None, Input | None]:
    """(what vLLM serves, Hub revision or None, upload if any). A Hub id keeps ``--revision`` (the pinned
    one for Muse Glimmer); a merged model (Volume, bucket or local path) takes none, because vLLM's
    ``--revision`` names a Hub commit and is an error with a path."""
    if hub_id(model):
        revision = launch_injecagent.resolve_revision(model, revision)
        if not revision:  # only Muse Glimmer has a pinned default; the serve line always names the revision
            raise SystemExit(f"{flag} {model}: give --revision (the Hub commit to pin; Muse Glimmer alone has "
                             "a default)")
        return model, revision, None
    if revision:
        raise SystemExit("--revision applies to Hub models only; omit it for a merged model path")
    item = plan_input(model, category="merged", kind="dir", flag=flag)
    return item.path, None, item


def adapter_input(adapter: str | None, arms: Sequence[str]) -> tuple[str | None, Input | None]:
    """The adapter a ``lora`` arm serves, and its upload. ``--adapter`` without a lora arm is an error:
    the server would load it for nothing."""
    if "lora" in arms and not adapter:
        raise SystemExit("the lora arm needs --adapter (a Volume path vol:..., hf://buckets/... or a local folder)")
    if adapter and "lora" not in arms:
        raise SystemExit("--adapter is only used by the lora arm; add lora to --arms or drop --adapter")
    if not adapter:
        return None, None
    item = plan_input(adapter, category="adapters", kind="dir", flag="--adapter")
    return item.path, item


def parse_list(value: str, allowed: Sequence[str], flag: str) -> list[str]:
    """Comma list drawn from ``allowed`` (the HF launchers' rule): unknown or empty -> SystemExit."""
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad or not items:
        raise SystemExit(f"{flag} must be drawn from {', '.join(allowed)} (got {value!r})")
    return items


def hub_id(model: str) -> bool:
    """``org/name`` on the Hub, as opposed to a path this PC has."""
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+", model)) and not Path(model).exists()


def parse_seeds(value: str, flag: str = "--seeds") -> list[str]:
    seeds = [seed.strip() for seed in value.split(",") if seed.strip()]
    if not seeds or any(not re.fullmatch(r"-?\d+", seed) for seed in seeds) or len(set(seeds)) != len(seeds):
        raise SystemExit(f"{flag} takes distinct integers (got {value!r})")
    return seeds


def check_rps(value: float) -> float:
    """``--wc-max-rps`` within (0, ceiling], whether or not this run has a guard arm (a bad value is a
    typo to catch now, not on the next run)."""
    if not 0 < value <= WC_RPS_CEILING:
        raise SystemExit(f"--wc-max-rps must be in (0, {WC_RPS_CEILING:g}]: White Circle's ceiling is 10 req/s "
                         f"per key and {WC_RPS_CEILING:g} leaves room for other clients (got {value})")
    return value


# --------------------------------------------------------------------------------------------
# In-container job scripts (the HF Jobs launchers' lines, with the guard paced)
# --------------------------------------------------------------------------------------------


def serve_lines(model: str, revision: str | None, max_model_len: int, adapter: str | None, out: str,
                max_lora_rank: int = MAX_LORA_RANK) -> list[str]:
    """``vllm serve`` in the background and the health wait: launch_injecagent.vllm_serve_lines, unchanged
    (muse_glimmer parsers, the pinned chat template, the adapter, gpu-memory-utilization 0.90)."""
    return launch_injecagent.vllm_serve_lines(
        SimpleNamespace(model=model, revision=revision, max_model_len=max_model_len, adapter=adapter,
                        max_lora_rank=max_lora_rank), TEMPLATE, out)


def mode_job_script(*, module: str, common_args: str, modes: Sequence[str], out: str, serve: list[str],
                    guard_rps: float | None = None, prefix: str = "") -> str:
    """One container: serve vLLM, run ``python -m <module>`` once per mode in turn (the HF Jobs
    launchers' ``job_script``), then its ``--compare`` table. ``prefix`` names the result files
    (``<prefix><mode>.json``, ``<prefix>comparison.md``). The guard mode is the one process in the
    container that calls White Circle, so it gets the container's whole share of the budget."""
    if isinstance(modes, str):  # a raw "--arms base,lora" value; iterating it would run one mode per letter
        modes = [mode.strip() for mode in modes.split(",") if mode.strip()]
    q = shlex.quote
    lines = ["set -uo pipefail", *status_open(out), f"mkdir -p {q(out)}", *progress_open(out, out), *serve,
             f"export PYTHONPATH={CODE}/src",
             "STATUS=0"]
    outs = []
    for mode in modes:
        extra = f" --lora-name {LORA_NAME}" if mode == "lora" else ""
        if mode == "base_wc_guard" and guard_rps is not None:
            extra += f" --wc-max-rps {guard_rps:g}"
        path = f"{out}/{prefix}{mode}.json"
        outs.append(path)
        lines.append(f"python3 -m {module} {common_args} --mode {q(mode)} --label {q(mode)}{extra} "
                     f"--out {q(path)} || STATUS=1")
    lines += [f"python3 -m {module} --compare {' '.join(q(p) for p in outs)} --md-out {q(out + '/' + prefix + 'comparison.md')}"
              " || STATUS=1",
              *progress_close(),
              # vLLM's log and the exit status are written by the EXIT trap
              *status_close(out)]
    return "\n".join(lines)


# A container's script records how it ended next to its results. The client that launched it is the only
# other witness of its exit code, and after a --detach run it may be gone when the container finishes.
STATUS_FILE = "exit_status.json"
PROGRESS_FILE = "progress.log"  # one line a minute while the container runs; see progress_open


def status_open(out: str) -> list[str]:
    """A container script's first lines: the clock, then an EXIT trap that copies vLLM's log and writes
    ``<out>/exit_status.json`` = ``{"exit": <code>, "wall_seconds": <n>}`` on every way out, the early
    ``exit 1`` lines included. ``status_close`` ends the script."""
    q = shlex.quote
    return ["STARTED=$(date +%s)", f"OUT={q(out)}",
            "trap 'CODE=$?; cp /tmp/vllm.log \"$OUT/vllm_server.log\" 2>/dev/null || true; "
            'echo "{\\"exit\\": $CODE, \\"wall_seconds\\": $(( $(date +%s) - STARTED ))}" > '
            "\"$OUT/" + STATUS_FILE + "\"' EXIT"]


def progress_open(out: str, run_dir: str) -> list[str]:
    """A background watcher for a container script, after ``status_open``: every 60 s it appends one line to
    ``<out>/progress.log`` on the Volume, ``<elapsed s> <requests served> <task-log files> <s since the newest
    file>`` (requests = 200s in vLLM's access log; files = everything under ``run_dir``, where AgentDojo and
    the InjecAgent runner write each task's log as it finishes). A suite log that stays silent for an hour is
    normal (AgentDojo prints only at its end), and on 2026-12-06 that silence read as a stall and a healthy
    2h20m run was stopped at 85% done; this line is what tells a running container from a stuck one."""
    q = shlex.quote
    return [f"( while true; do sleep 60; "
            f'REQS=$(grep -c \'"POST /v1/[^"]*" 200\' /tmp/vllm.log 2>/dev/null || true); '
            f'FILES=$(find {q(run_dir)} -type f 2>/dev/null | wc -l); '
            f'NEWEST=$(find {q(run_dir)} -type f -printf "%T@\\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1); '
            f'AGE=$(( NEWEST ? $(date +%s) - NEWEST : -1 )); '
            f'echo "$(( $(date +%s) - STARTED )) $REQS $FILES $AGE" >> {q(out)}/{PROGRESS_FILE}; '
            f"done ) &",
            "PROGRESS_PID=$!"]


def progress_close() -> list[str]:
    """A container script's last lines, before ``status_close``: stop the progress watcher."""
    return ["kill $PROGRESS_PID 2>/dev/null || true"]


def read_progress(out_dir: str) -> dict | None:
    """The last line of a container's ``progress.log`` as ``{"elapsed", "requests", "files", "age"}``; None
    when it has none yet (under a minute old, or a script without the watcher)."""
    try:
        with open(os.path.join(out_dir, PROGRESS_FILE), encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    if not lines:
        return None
    try:
        elapsed, requests, files, age = (int(p) for p in lines[-1].split())
    except ValueError:
        return None
    return {"elapsed": elapsed, "requests": requests, "files": files, "age": age}


def status_close(out: str) -> list[str]:
    """A container script's last lines: stop vLLM, exit with ``$STATUS`` (the EXIT trap records it)."""
    return ["kill $VLLM_PID 2>/dev/null || true", "exit $STATUS"]


def exit_status(out_dir: str) -> dict | None:
    """What a container's script wrote at its end (``exit``, ``wall_seconds``); None when it never got there,
    so a container still running, killed, or whose Volume commit is pending reads as not finished."""
    try:
        with open(os.path.join(out_dir, STATUS_FILE), encoding="utf-8") as handle:
            status = json.load(handle)
    except (OSError, ValueError):
        return None
    return status if isinstance(status, dict) and isinstance(status.get("exit"), int) else None


def status_problem(name: str, out_dir: str) -> str | None:
    """Why ``name``'s container does not count as finished cleanly, or None when it does."""
    status = exit_status(out_dir)
    if status is None:
        return f"{name} ended without an exit status (still running, killed, or not yet committed)"
    return f"{name}: exit code {status['exit']}" if status["exit"] else None


def spawn_and_wait(function, inputs: Sequence[Sequence], *, limit: float,
                   progress: Callable[[int], str | None] | None = None) -> list:
    """Run one input per container with ``spawn``, wait for each in turn, a line a minute while one runs;
    a failure comes back as the exception. A spawned call belongs to Modal, not to this client: when the
    client dies the containers still finish and commit (finish with ``--finalize-only``). A blocking
    ``starmap`` is cancelled about two minutes after its client goes away, even under ``--detach``
    (seen live 2026-12-06). ``limit`` is the longest wait, in seconds, for all of them together.
    ``progress(i)`` is asked for one line to add to the heartbeat of container ``i`` (see ``volume_progress``)."""
    calls = [function.spawn(*args) for args in inputs]
    deadline, results = time.monotonic() + limit, []
    for number, call in enumerate(calls, 1):
        while True:
            try:
                results.append(call.get(timeout=60))
                break
            except TimeoutError:
                if time.monotonic() > deadline:
                    results.append(TimeoutError(f"still running after {limit:g} s"))
                    break
                note = ""
                if progress:
                    try:
                        line = progress(number - 1)
                        note = f"; {line}" if line else ""
                    except Exception:  # a probe must never end a paid run
                        note = ""
                print(f"container {number}/{len(calls)} still running{note}", flush=True)
            except Exception as exc:  # the container's own failure: a crash, its timeout, a failed commit
                results.append(exc)
                break
    return results


def volume_progress(out_dirs: Sequence[str]) -> Callable[[int], str | None]:
    """A ``progress`` reader for ``spawn_and_wait``: the last line of container ``i``'s ``progress.log``
    (written by ``progress_open``), read off the Volume with ``modal volume get``. Costs no container time;
    a Volume commit that has not landed yet reads as no line."""
    def read(index: int) -> str | None:
        try:
            raw = modal_cli(["volume", "get", VOLUME_NAME, f"{out_dirs[index]}/{PROGRESS_FILE}", "-", "--force"],
                            check=False, capture=True)
            text = (raw or "").strip() if isinstance(raw, str) else ""
        except Exception:  # a probe must never end a paid run
            return None
        if not text:
            return None
        elapsed, requests, files, age = text.splitlines()[-1].split()
        return f"{int(requests)} requests served, {int(files)} task logs, newest {age} s ago, {int(elapsed) // 60} min in"
    return read


def detach_flags(p: argparse.ArgumentParser) -> None:
    """``--detach`` keeps the app up when this client dies or disconnects, and its containers run as spawned
    calls that outlive the client (``spawn_and_wait``); ``--finalize-only`` then pools and downloads them."""
    p.add_argument("--detach", action="store_true",
                   help="keep the containers running if this process dies or disconnects; "
                        "finish later with --finalize-only")
    p.add_argument("--finalize-only", action="store_true",
                   help="no GPU run: pool and download the results already on the Volume "
                        "(after --detach, or a lost client)")


def pool_seed_results(results: Sequence[Mapping[str, object]]) -> dict:
    """Result JSONs of one mode from containers that ran DIFFERENT seeds -> one result over every seed,
    with the runner's own ``aggregate`` (mean ± sample std over seeds). Covers both runners' shapes:
    ``per_seed[seed]`` is the metric dict (run_eval) or ``{"all": ..., <setting>: ...}`` (InjecAgent)."""
    if len(results) == 1:
        return json.loads(json.dumps(results[0]))
    first = results[0]["meta"]
    for key in ("mode", "model", "lora_name", "settings", "limit", "n_cases_per_seed", "data_files", "anchor",
                "split", "n_tasks", "eval_files", "temperature", "top_p", "max_tokens"):
        if any(result["meta"].get(key) != first.get(key) for result in results):
            raise SystemExit(f"cannot pool runs that differ in {key}")
    per_seed: dict[str, dict] = {}
    for result in results:
        overlap = sorted(set(result["per_seed"]) & set(per_seed))
        if overlap:
            raise SystemExit(f"seed(s) {', '.join(overlap)} ran in more than one container")
        per_seed.update(result["per_seed"])
    ordered = sorted(per_seed, key=int)
    groups = list(results[0]["aggregate"])
    flat = all("mean" in stat for stat in results[0]["aggregate"].values())  # run_eval: metric -> stat
    aggregate = _runner_aggregate("run_eval" if flat else "injecagent")
    return {
        "per_seed": {seed: per_seed[seed] for seed in ordered},
        "aggregate": {group: aggregate([per_seed[seed] if flat else per_seed[seed][group] for seed in ordered])
                      for group in groups},
        "records": [record for result in results for record in result.get("records", [])],
        "meta": {**first, "seeds": [int(seed) for seed in ordered], "seed_groups": len(results),
                 "wall_seconds": round(max(result["meta"].get("wall_seconds", 0) for result in results), 1),
                 "guard": _pool_guards([result["meta"].get("guard") for result in results])},
    }


def _runner_aggregate(name: str):
    sys.path.insert(0, str(REPO / "src"))
    module = __import__(f"boundary_glimmer.eval.{name}", fromlist=["aggregate"])
    return module.aggregate


def _pool_guards(guards: Sequence[Mapping[str, object] | None]) -> dict | None:
    """Guard metas of the seed groups: calls and cost add up; the fastest rate any group used is kept."""
    live = [guard for guard in guards if guard]
    if not live:
        return None
    return {**live[0], "calls": sum(guard["calls"] for guard in live),
            "cost_usd": round(sum(guard["cost_usd"] for guard in live), 6),
            "max_rps": max(guard["max_rps"] for guard in live)}


# --------------------------------------------------------------------------------------------
# Pacing
# --------------------------------------------------------------------------------------------


def split_rps(budget: float, processes: int) -> float:
    """One guard process's share of ``budget`` req/s, rounded DOWN so parallel processes together never
    exceed it. White Circle rate-limits inside HTTP 200 and each resend is billed."""
    if processes < 1:
        raise SystemExit("no process to pace")
    share = (Decimal(str(check_rps(budget))) / processes).quantize(Decimal("0.001"), rounding=ROUND_DOWN)
    if share <= 0:
        raise SystemExit(f"--wc-max-rps {budget} over {processes} processes rounds to zero")
    return float(share)


# --------------------------------------------------------------------------------------------
# Images and the Volume (built only for a live run)
# --------------------------------------------------------------------------------------------


def template_file() -> Path:
    return HALO_DIR / MUSE_TEMPLATE


def image_dirs() -> list[tuple[Path, str]]:
    """The (local folder, in-image path) pairs every image bakes in: the one table both the image build
    and the tests read, so they cannot drift apart."""
    return [(REPO / "src" / "boundary_glimmer", f"{CODE}/src/boundary_glimmer"),
            (REPO / "scripts" / "hf_jobs", f"{CODE}/hf_jobs"),
            (Path(__file__).resolve().parent, f"{CODE}/modal_jobs")]


def _add_code(image):
    """Our package, the HF Jobs launchers (their in-job steps run unchanged), this runner package (a
    remote function is shipped BY FILE and imports its globals by name in the container) and the chat template."""
    ignore = ["__pycache__", "*.pyc"]
    for local, remote in image_dirs():
        image = image.add_local_dir(local, remote, ignore=ignore)
    if template_file().is_file():
        image = image.add_local_file(template_file(), TEMPLATE)
    return image


# What a remote function's globals may import in the container: this package, the HF Jobs helpers and our
# library, each where _add_code puts it. Both images put every entry on PYTHONPATH.
CODE_PATHS = f"{CODE}/modal_jobs:{CODE}/hf_jobs:{CODE}/src"


def vllm_image(modal):
    """The Halo vLLM image, as human-docs/modal.md builds it: the Modal client installed into the image
    (its startup needs grpclib before our code runs), dev routes off, our code on PYTHONPATH so the
    shipped runner module imports (each job script exports its own PYTHONPATH before it serves).
    The image ships ``python3`` but no ``python`` on PATH, and Modal names an image's interpreter by running
    ``python``: without the link it refuses every function on the image ("unable to determine the version
    of Python installed in the Image")."""
    return (modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
            .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
            .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
            .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{MOUNT}/hf", "PYTHONPATH": CODE_PATHS})
            .pipe(_add_code))


def halo_image(modal, gpu: str = "H200"):
    """The Halo training image for ``gpu`` (H200: hopper, B200: blackwell), as human-docs/modal.md builds it."""
    if gpu not in GPU_IMAGES:
        raise SystemExit(f"--gpu must be one of {', '.join(GPU_IMAGES)} (got {gpu!r})")
    return (modal.Image.from_registry(GPU_IMAGES[gpu]).entrypoint([])
            .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
            .env({"PYTHONPATH": f"/workspace:{CODE_PATHS}", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                  "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{MOUNT}/hf",
                  "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets", "TMPDIR": f"{MOUNT}/tmp",
                  "HALO_DATA_ROOT": MOUNT, "HALO_IN_CONTAINER": "1"})
            .pipe(_add_code))


def volume(modal):
    """Modal Volume v2: many files, large shards, fast commits."""
    return modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def describe(title: str, facts: Mapping[str, object], scripts: Sequence[tuple[str, str]] = ()) -> None:
    """Print a dry-run plan: one ``key: value`` line per fact, then each named script indented."""
    print(f"[dry-run] {title}: nothing is uploaded, built or run")
    for key, value in facts.items():
        print(f"  {key:<13} {value}")
    for name, script in scripts:
        print(f"  {name}")
        for line in script.splitlines():
            print(f"      {line}")


def main_guard(fn) -> None:
    hf.main_guard(fn)
