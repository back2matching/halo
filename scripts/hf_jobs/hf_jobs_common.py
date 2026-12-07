"""Shared plumbing for the BoundaryGlimmer HF Jobs launchers.

Every job mounts the PRIVATE bucket (default ``hf://buckets/back2matching/halo-runs``, override with
``--bucket`` or ``HF_BUCKET``) at ``/outputs`` and writes only there. Before anything is staged or
launched, the bucket is checked to be private (`ensure_private_bucket`); a public or unreadable
bucket stops the launch. Job inputs (configs, our code, templates) are staged into the bucket
with ``hf buckets cp/sync`` rather than ``-v ./local:/mount``, because a local-dir mount syncs
into a bucket whose visibility this script does not control.

``--dry-run`` stages nothing and passes ``--dry-run`` to ``hf jobs run``, which prints the
resolved job without submitting it (free). Secrets travel as ``--secrets NAME`` (values read
from the environment, loaded from ``boundary_glimmer.paths.ENV_FILE``), never on the command line.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
if not (REPO / "src").is_dir():  # staged in a job container as <code>/hf_jobs beside <code>/src
    REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from boundary_glimmer.paths import ENV_FILE, WORKDATA  # noqa: E402

DEFAULT_BUCKET = "hf://buckets/back2matching/halo-runs"
HALO_DIR = Path(os.environ.get("HALO_DIR") or WORKDATA / "halo")
HALO_GIT = "https://github.com/whitecircle/halo"
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MUSE_MODEL = "meta-models/Muse-Glimmer-30B"
MUSE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MUSE_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
MOUNT = "/outputs"
PROJECT = "boundary-glimmer"  # every path this project writes sits under <bucket>/boundary-glimmer/


def load_env(path: Path = ENV_FILE) -> None:
    """KEY=VALUE lines into os.environ, without overriding what is already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    if "WHITECIRCLE_ENV_ID" in os.environ:
        os.environ.setdefault("WHITECIRCLE_ENVIRONMENT_ID", os.environ["WHITECIRCLE_ENV_ID"])


def bucket_id(bucket: str) -> str:
    """``hf://buckets/owner/name`` -> ``owner/name``."""
    match = re.fullmatch(r"hf://buckets/([^/]+/[^/]+)/?", bucket.strip())
    if not match:
        raise SystemExit(f"bucket must look like hf://buckets/<owner>/<name>, got {bucket!r}")
    return match.group(1)


def find_hf() -> str:
    exe = "hf.exe" if os.name == "nt" else "hf"
    # On PATH; else beside this Python; else in the project venv under the data folder.
    venv = [WORKDATA / ".venv" / sub / exe for sub in ("Scripts", "bin")]
    for candidate in (shutil.which("hf"), str(Path(sys.executable).parent / exe), *map(str, venv)):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("the `hf` CLI (huggingface_hub>=1.8) is not installed: pip install -U huggingface_hub")


def run_id(prefix: str) -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"


def add_common_args(parser: argparse.ArgumentParser, *, flavor: str = "h200", timeout: str = "2h") -> None:
    parser.add_argument("--bucket", default=os.environ.get("HF_BUCKET", DEFAULT_BUCKET),
                        help="private bucket mounted at /outputs (env HF_BUCKET)")
    parser.add_argument("--flavor", default=flavor)
    # A job bills until it ends: the timeout stops a hung job (a stuck download, a deadlocked server)
    # from billing GPU hours. Each default is the expected run with room; raise it for longer runs.
    parser.add_argument("--timeout", default=timeout, help="HF Jobs max duration, e.g. 45m, 2h (stops a hung job billing)")
    parser.add_argument("--run-name", help="run folder name (default: <kind>-<UTC timestamp>)")
    parser.add_argument("--dry-run", action="store_true", help="stage nothing; print the resolved job (free)")
    # The bucket mount is FUSE: it breaks the HF cache's symlinks (a live Gate B run lost shard 2) and is
    # slow, so the model cache stays on the container's local NVMe; /outputs holds outputs only.
    parser.add_argument("--hf-home", default="/tmp/hf", help="model cache inside the job (local disk; never /outputs)")


def ensure_private_bucket(hf: str, bucket: str) -> None:
    """Refuse to touch a bucket that is not verifiably private."""
    done = subprocess.run([hf, "buckets", "info", bucket_id(bucket)], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"cannot read bucket {bucket}: {done.stderr.strip()[:300]}")
    match = re.search(r"\{.*\}", done.stdout, re.DOTALL)
    try:
        info = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        info = {}
    if info.get("private") is not True:
        raise SystemExit(f"refusing: bucket {bucket} is not reported private ({done.stdout.strip()[:200]})")


class Stager:
    """Copies job inputs into ``<bucket>/boundary-glimmer/jobs/<run>/`` and maps them to in-job paths."""

    def __init__(self, hf: str, bucket: str, run: str, dry_run: bool):
        self.hf, self.bucket, self.run, self.dry_run = hf, bucket.rstrip("/"), run, dry_run
        self.planned: list[tuple[str, str]] = []

    @property
    def remote_root(self) -> str:
        return f"{self.bucket}/{PROJECT}/jobs/{self.run}"

    @property
    def job_root(self) -> str:
        return f"{MOUNT}/{PROJECT}/jobs/{self.run}"

    def _do(self, args: list[str], local: str, rel: str) -> str:
        self.planned.append((local, f"{self.remote_root}/{rel}"))
        if self.dry_run:
            print(f"[dry-run] would stage {local} -> {self.remote_root}/{rel}")
        else:
            done = subprocess.run(args, capture_output=True, text=True)
            if done.returncode != 0:
                raise SystemExit(f"staging {local} failed: {done.stderr.strip()[:300]}")
        return f"{self.job_root}/{rel}"

    def file(self, local: Path, rel: str) -> str:
        if not local.is_file():
            raise SystemExit(f"missing {local}")
        return self._do([self.hf, "buckets", "cp", str(local), f"{self.remote_root}/{rel}"], str(local), rel)

    def text(self, content: str, rel: str, scratch: Path) -> str:
        scratch.mkdir(parents=True, exist_ok=True)
        path = scratch / Path(rel).name
        path.write_text(content, encoding="utf-8")
        return self.file(path, rel)

    def tree(self, local: Path, rel: str) -> str:
        if not local.is_dir():
            raise SystemExit(f"missing {local}")
        return self._do([self.hf, "buckets", "sync", str(local), f"{self.remote_root}/{rel}"], str(local), rel)

    def code(self) -> str:
        """Our package and these launchers, so in-job steps run the same verifier and parser."""
        self.tree(REPO / "src" / "boundary_glimmer", "code/src/boundary_glimmer")
        self.tree(REPO / "scripts" / "hf_jobs", "code/hf_jobs")
        return f"{self.job_root}/code"


def rewrite_yaml(text: str, *, dataset: str | None = None, overrides: Mapping[str, object] | None = None) -> str:
    """Set top-level keys of a Halo YAML without a YAML library: replace each ``key:`` line (and a
    following indented block), append missing keys. ``dataset`` becomes a one-item list (the HF Jobs
    path cannot override ``dataset`` on the command line)."""
    values: dict[str, object] = dict(overrides or {})
    if dataset is not None:
        values["dataset"] = [dataset]
    lines = text.splitlines()
    out: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(lines):
        line = lines[i]
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):(\s|$)", line)
        if match and match.group(1) in values:
            key = match.group(1)
            seen.add(key)
            out.extend(_yaml_entry(key, values[key]))
            i += 1
            while i < len(lines) and (lines[i].startswith((" ", "-", "\t")) and lines[i].strip()):
                i += 1
            continue
        out.append(line)
        i += 1
    missing = [k for k in values if k not in seen]
    if missing:
        out.append("")
        out.append("# --- set by the BoundaryGlimmer launcher ---")
        for key in missing:
            out.extend(_yaml_entry(key, values[key]))
    return "\n".join(out) + "\n"


def _yaml_entry(key: str, value: object) -> list[str]:
    if isinstance(value, list):
        return [f"{key}:"] + [f"- {json.dumps(v) if isinstance(v, str) else v}" for v in value]
    if isinstance(value, bool):
        return [f"{key}: {'true' if value else 'false'}"]
    if isinstance(value, str):
        return [f"{key}: {json.dumps(value)}"]
    return [f"{key}: {value}"]


def halo_checkout_script(branch: str | None) -> str:
    """Shell that overlays Halo's ``branch`` onto /workspace (the image bakes 1.3.0, which predates the
    competition branch's Muse Glimmer support), then runs from /workspace so relative template paths resolve."""
    lines = ["set -euo pipefail", "export PYTHONPATH=/workspace${PYTHONPATH:+:$PYTHONPATH}"]
    if branch:
        lines += [
            f"git clone --depth 1 --branch {shlex.quote(branch)} {HALO_GIT} /tmp/halo-src",
            "cp -a /tmp/halo-src/. /workspace/",
            "echo \"halo checkout: $(git -C /tmp/halo-src rev-parse HEAD) ({branch})\"".replace("{branch}", branch),
        ]
    lines.append("cd /workspace")
    return "\n".join(lines)


def jobs_run_command(hf: str, *, image: str, script: str, name: str, flavor: str, timeout: str, bucket: str,
                     secrets: Sequence[str] = ("HF_TOKEN",), env: Mapping[str, str] | None = None,
                     labels: Mapping[str, str] | None = None, dry_run: bool = False) -> list[str]:
    cmd = [hf, "jobs", "run", "--name", name, "--flavor", flavor, "--timeout", timeout]
    cmd += ["--dry-run"] if dry_run else ["--detach"]
    for secret in secrets:
        cmd += ["--secrets", secret]
    for key, value in (env or {}).items():
        cmd += ["-e", f"{key}={value}"]
    for key, value in {"project": PROJECT, **(labels or {})}.items():
        cmd += ["--label", f"{key}={value}"]
    cmd += ["-v", f"{bucket.rstrip('/')}:{MOUNT}", image, "--", "bash", "-lc", script]
    return cmd


def launch(cmd: list[str], *, secrets: Sequence[str] = ("HF_TOKEN",)) -> int:
    missing = [s for s in secrets if not os.environ.get(s)]
    if missing:
        raise SystemExit(f"missing secrets in the environment: {', '.join(missing)} (see {ENV_FILE})")
    shown = [c if len(c) < 400 else c[:400] + "...<script>" for c in cmd]
    print("$ " + " ".join(shlex.quote(c) for c in shown), flush=True)
    return subprocess.run(cmd).returncode


def base_env(hf_home: str) -> dict[str, str]:
    if hf_home.rstrip("/").startswith(MOUNT):
        raise SystemExit(f"--hf-home {hf_home} is on the FUSE bucket mount, which breaks the HF cache; use /tmp/hf")
    return {"HF_HOME": hf_home, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}


def scratch_dir(run: str) -> Path:
    path = Path(os.environ.get("TEMP", "/tmp")) / "boundary-glimmer-jobs" / run
    path.mkdir(parents=True, exist_ok=True)
    return path


def main_guard(fn) -> None:
    try:
        sys.exit(fn())
    except KeyboardInterrupt:
        sys.exit(130)
