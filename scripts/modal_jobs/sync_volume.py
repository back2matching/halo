"""Sync adapters, datasets, results and base models with the Modal Volume v2.

Moves files between this PC, the Modal Volume v2 ``boundary-glimmer-runs``
(mounted at ``/mnt/halo``), and the strictly PRIVATE Hugging Face bucket
``hf://buckets/back2matching/halo-runs``. No public upload exists in this
script: every bucket read or write verifies the target bucket is private
(``common.ensure_private_bucket``) before transferring anything.

All writable Volume paths must stay under the project prefix
``boundary-glimmer/`` so the shared HF cache (``/mnt/halo/hf``) is never
overwritten by mistake.

Usage::

    python scripts/modal_jobs/sync_volume.py ls --dry-run
    python scripts/modal_jobs/sync_volume.py put F:/Work/WorkData/whitecircle/data/eval_heldout.jsonl boundary-glimmer/data/eval_heldout.jsonl --dry-run
    python scripts/modal_jobs/sync_volume.py get boundary-glimmer/eval/run1 ./out --dry-run
    python scripts/modal_jobs/sync_volume.py from-bucket hf://buckets/back2matching/halo-runs/boundary-glimmer/checkpoints/sft-v1 boundary-glimmer/checkpoints/sft-v1 --dry-run
    python scripts/modal_jobs/sync_volume.py to-bucket boundary-glimmer/eval/run1 hf://buckets/back2matching/halo-runs/boundary-glimmer/eval/run1 --dry-run
    python scripts/modal_jobs/sync_volume.py pull-model --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", common.IMAGE_BUILDER_VERSION)
try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    VOLUME = common.volume(modal)
    app = modal.App("bg-pull-model")

    @app.function(
        image=common.vllm_image(modal),
        volumes={common.MOUNT: VOLUME},
        secrets=[modal.Secret.from_name(common.HF_SECRET)],
        timeout=2 * 3600,
        cpu=2,
    )
    def pull(model: str, revision: str) -> int:
        from pathlib import Path as _Path
        from huggingface_hub import snapshot_download

        _Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
        cached = snapshot_download(model, revision=revision)
        print(f"cached {model}@{revision} -> {cached}", flush=True)
        VOLUME.commit()
        return 0
else:
    VOLUME = None
    app = None
    pull = None


def clean_volume_rel(path: str) -> str:
    """Normalize a Volume path to a clean ``boundary-glimmer/...`` relative path.

    Accepts ``boundary-glimmer/...``, ``vol:boundary-glimmer/...`` or
    ``/mnt/halo/boundary-glimmer/...``. Raises SystemExit for empty segments,
    ``..``, or anything outside ``boundary-glimmer/``.
    """
    text = path.strip()
    if not text:
        raise SystemExit("volume path is empty")
    if text.startswith("vol:"):
        rel = text[4:]
    elif text.startswith(f"{common.MOUNT}/"):
        rel = text[len(common.MOUNT) + 1:]
    else:
        rel = text
    if rel.endswith("/") and not rel.endswith("//"):
        rel = rel[:-1]
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SystemExit(f"volume path {path!r} contains empty or relative ('..') segments")
    if parts[0] != common.PROJECT or len(parts) < 2:
        raise SystemExit(f"volume path {path!r} must be under {common.PROJECT}/")
    return "/".join(parts)


def _clean_ls_rel(path: str) -> str:
    """Normalize an optional ``ls`` Volume path; empty lists the Volume root."""
    text = path.strip()
    if not text or text in ("/", common.MOUNT, f"{common.MOUNT}/", "vol:", "vol:/"):
        return ""
    if text.startswith("vol:"):
        rel = text[4:]
    elif text.startswith(f"{common.MOUNT}/"):
        rel = text[len(common.MOUNT) + 1:]
    else:
        rel = text
    if rel.endswith("/") and not rel.endswith("//"):
        rel = rel[:-1]
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SystemExit(f"volume path {path!r} contains empty or relative ('..') segments")
    return "/".join(parts)


def bucket_plan(spec: str) -> tuple[str, str]:
    """Split ``hf://buckets/<owner>/<name>/<inner>`` into ``(base_bucket, inner_path)``."""
    text = spec.strip()
    if not text.startswith("hf://buckets/"):
        raise SystemExit(f"bucket path must be hf://buckets/<owner>/<name>/<path>, got {spec!r}")
    rest = text[len("hf://buckets/"):]
    if rest.endswith("/") and not rest.endswith("//"):
        rest = rest[:-1]
    parts = rest.split("/")
    if len(parts) < 3 or any(part in ("", ".", "..") for part in parts):
        raise SystemExit(
            f"bucket path must be hf://buckets/<owner>/<name>/<path> with no empty or '..' segments, got {spec!r}"
        )
    base = f"hf://buckets/{parts[0]}/{parts[1]}"
    common.hf.bucket_id(base)
    return base, "/".join(parts[2:])


def validate_model_id(model: str) -> str:
    """Verify ``model`` has the ``org/name`` form."""
    text = model.strip()
    parts = text.split("/")
    if len(parts) != 2 or any(not part or part in (".", "..") or any(c.isspace() for c in part) for part in parts):
        raise SystemExit(f"--model must be of the form org/name, got {model!r}")
    return text


def put_command(local: str | Path, rel: str) -> list[str]:
    """Modal CLI arguments for uploading ``local`` to Volume-relative ``rel``."""
    return ["volume", "put", common.VOLUME_NAME, str(local), rel, "--force"]


def get_command(rel: str, local: str | Path) -> list[str]:
    """Modal CLI arguments for downloading Volume-relative ``rel`` to ``local``."""
    return ["volume", "get", common.VOLUME_NAME, rel, str(local), "--force"]


def ls_command(rel: str = "") -> list[str]:
    """Modal CLI arguments for listing Volume-relative ``rel`` (or the Volume root)."""
    args = ["volume", "ls", common.VOLUME_NAME]
    if rel:
        args.append(rel)
    return args


def bucket_command(kind: str, src: str | Path, dst: str | Path, *, hf_bin: str = "hf") -> list[str]:
    """Build the ``hf buckets sync|cp`` argv list."""
    if kind in ("dir", "sync"):
        verb = "sync"
    elif kind in ("file", "cp"):
        verb = "cp"
    else:
        raise SystemExit(f"bucket transfer kind must be 'dir' or 'file', got {kind!r}")
    return [hf_bin, "buckets", verb, str(src), str(dst)]


def _infer_kind(path_text: str) -> str:
    return "file" if Path(path_text).suffix else "dir"


def _run_hf(command: Sequence[str], label: str) -> None:
    print("$ " + common.quote(command), flush=True)
    done = subprocess.run(list(command), env=dict(os.environ), capture_output=True, text=True)
    if done.returncode:
        detail = (done.stderr or done.stdout).strip()[-400:]
        raise SystemExit(f"{label} failed (exit {done.returncode}): {detail}")


def _cmd_put(args: argparse.Namespace) -> int:
    local = Path(args.local)
    if not local.exists():
        raise SystemExit(f"local path does not exist: {local}")
    rel = clean_volume_rel(args.volume_path)
    if args.dry_run:
        common.describe(
            "upload local path -> Modal Volume",
            {
                "local": local,
                "volume": f"{common.VOLUME_NAME}:{rel}",
                "kind": "dir" if local.is_dir() else "file",
            },
        )
        print("[dry-run] $ modal " + common.quote(put_command(local, rel)))
        return 0
    common.load_env()
    return int(common.modal_cli(put_command(local, rel), dry_run=False))


def _cmd_get(args: argparse.Namespace) -> int:
    rel = clean_volume_rel(args.volume_path)
    if not args.local.strip():
        raise SystemExit("local destination path is empty")
    if args.dry_run:
        common.describe(
            "download Modal Volume -> local path",
            {"volume": f"{common.VOLUME_NAME}:{rel}", "local": args.local},
        )
        print("[dry-run] $ modal " + common.quote(get_command(rel, args.local)))
        return 0
    common.load_env()
    return int(common.download(rel, args.local, dry_run=False))


def _cmd_ls(args: argparse.Namespace) -> int:
    rel = _clean_ls_rel(args.volume_path)
    if args.dry_run:
        common.describe(
            "list Modal Volume",
            {"volume": common.VOLUME_NAME, "path": rel or "/"},
        )
        print("[dry-run] $ modal " + common.quote(ls_command(rel)))
        return 0
    common.load_env()
    return int(common.modal_cli(ls_command(rel), dry_run=False))


def _cmd_from_bucket(args: argparse.Namespace) -> int:
    base, inner = bucket_plan(args.bucket_path)
    rel = clean_volume_rel(args.volume_path)
    full_bucket = f"{base}/{inner}"
    kind = args.kind or _infer_kind(inner)
    leaf = Path(inner).name

    if args.dry_run:
        common.describe(
            "copy private HF bucket -> Modal Volume",
            {
                "bucket": base,
                "source": full_bucket,
                "volume": f"{common.VOLUME_NAME}:{rel}",
                "kind": kind,
                "privacy": "private check required before pull",
            },
        )
        tmp_placeholder = f"<temp>/{leaf}"
        print("[dry-run] $ " + common.quote(bucket_command(kind, full_bucket, tmp_placeholder))
              + "  (after checking the bucket is private)")
        print("[dry-run] $ modal " + common.quote(put_command(tmp_placeholder, rel)))
        return 0

    common.load_env()
    common.ensure_private_bucket(base)
    hf_bin = common.hf.find_hf()
    scratch = Path(tempfile.mkdtemp(prefix="bg-modal-"))
    try:
        target = scratch / leaf
        _run_hf(bucket_command(kind, full_bucket, target, hf_bin=hf_bin), f"pulling {full_bucket}")
        common.modal_cli(put_command(target, rel))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


def _cmd_to_bucket(args: argparse.Namespace) -> int:
    rel = clean_volume_rel(args.volume_path)
    base, inner = bucket_plan(args.bucket_path)
    full_bucket = f"{base}/{inner}"
    leaf = Path(rel).name

    if args.dry_run:
        kind = args.kind or _infer_kind(rel)
        common.describe(
            "copy Modal Volume -> private HF bucket",
            {
                "volume": f"{common.VOLUME_NAME}:{rel}",
                "bucket": base,
                "destination": full_bucket,
                "kind": kind,
                "privacy": "private check required before upload",
            },
        )
        tmp_placeholder = f"<temp>/{leaf}"
        print("[dry-run] $ modal " + common.quote(get_command(rel, tmp_placeholder)))
        print("[dry-run] $ " + common.quote(bucket_command(kind, tmp_placeholder, full_bucket))
              + "  (after checking the bucket is private)")
        return 0

    common.load_env()
    common.ensure_private_bucket(base)
    hf_bin = common.hf.find_hf()
    scratch = Path(tempfile.mkdtemp(prefix="bg-modal-"))
    try:
        target = scratch / leaf  # common.download puts the folder's CONTENTS here
        status = common.download(rel, target, dry_run=False)
        if status:
            return status
        kind = args.kind or ("dir" if target.is_dir() else "file")
        _run_hf(bucket_command(kind, target, full_bucket, hf_bin=hf_bin), f"pushing {full_bucket}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


def _cmd_pull_model(args: argparse.Namespace) -> int:
    model = validate_model_id(args.model)
    revision = args.revision.strip()
    if not revision or any(c.isspace() for c in revision):
        raise SystemExit(f"--revision must be non-empty with no whitespace, got {args.revision!r}")

    if args.dry_run:
        common.describe(
            "pull HF model into Modal Volume cache",
            {
                "model": model,
                "revision": revision,
                "image": common.VLLM_IMAGE,
                "compute": "CPU-only (cpu=2, no GPU)",
                "volume": f"{common.VOLUME_NAME} mounted at {common.MOUNT}",
                "cache": f"{common.MOUNT}/hf (one-time download; reused by later GPU jobs)",
                "secret": common.HF_SECRET,
                "timeout": "2h",
            },
        )
        print(f"[dry-run] modal app bg-pull-model -> pull({model!r}, {revision!r})")
        return 0

    common.load_env()
    common.modal_env()
    common.load_modal()
    if app is None or pull is None:
        raise SystemExit("modal app was not initialized; run with the venv Python that has modal installed")
    with app.run():
        rc = pull.remote(model, revision)
    return int(rc)


def _add_dry_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help="validate inputs and print planned commands without touching the network or Modal",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", default=False, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_put = sub.add_parser("put", help="upload a local file or directory to the Modal Volume")
    p_put.add_argument("local", help="existing local file or directory")
    p_put.add_argument("volume_path", help="Volume destination under boundary-glimmer/")
    _add_dry_run(p_put)
    p_put.set_defaults(handler=_cmd_put)

    p_get = sub.add_parser("get", help="download a file or directory from the Modal Volume")
    p_get.add_argument("volume_path", help="Volume source under boundary-glimmer/")
    p_get.add_argument("local", help="local destination path")
    _add_dry_run(p_get)
    p_get.set_defaults(handler=_cmd_get)

    p_ls = sub.add_parser("ls", help="list the Modal Volume")
    p_ls.add_argument("volume_path", nargs="?", default="", help="optional Volume path (default: root)")
    _add_dry_run(p_ls)
    p_ls.set_defaults(handler=_cmd_ls)

    p_from = sub.add_parser("from-bucket", help="copy from a PRIVATE HF bucket to the Modal Volume")
    p_from.add_argument("bucket_path", help="hf://buckets/<owner>/<name>/<path>")
    p_from.add_argument("volume_path", help="Volume destination under boundary-glimmer/")
    p_from.add_argument("--kind", choices=("dir", "file"), help="override transfer mode (dir=sync, file=cp)")
    _add_dry_run(p_from)
    p_from.set_defaults(handler=_cmd_from_bucket)

    p_to = sub.add_parser("to-bucket", help="copy from the Modal Volume to a PRIVATE HF bucket")
    p_to.add_argument("volume_path", help="Volume source under boundary-glimmer/")
    p_to.add_argument("bucket_path", help="hf://buckets/<owner>/<name>/<path>")
    p_to.add_argument("--kind", choices=("dir", "file"), help="override transfer mode (dir=sync, file=cp)")
    _add_dry_run(p_to)
    p_to.set_defaults(handler=_cmd_to_bucket)

    p_pull = sub.add_parser("pull-model", help="cache a base HF model into /mnt/halo/hf on a CPU-only container")
    p_pull.add_argument("--model", default=common.MUSE_MODEL, help=f"HF model id (default: {common.MUSE_MODEL})")
    p_pull.add_argument("--revision", default=common.MUSE_REVISION, help=f"HF revision (default: {common.MUSE_REVISION})")
    _add_dry_run(p_pull)
    p_pull.set_defaults(handler=_cmd_pull_model)

    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    common.main_guard(main)
