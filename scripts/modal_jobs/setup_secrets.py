"""Create or update the Modal secrets that BoundaryGlimmer containers attach.

Syncs two Modal secrets from the local environment (loaded from
``F:/Work/WorkData/whitecircle/.env`` via ``common.load_env()``):

* ``huggingface-secret``: ``HF_TOKEN``
* ``whitecircle-secret``: ``WHITECIRCLE_API_KEY``, ``WHITECIRCLE_ENV_ID``,
  ``WHITECIRCLE_ENVIRONMENT_ID``

Values are written to a short-lived temporary dotenv file passed to
``modal secret create --from-dotenv ... --force`` so secrets never appear on
the command line or in output. Secret values are never printed.

Usage::

    python scripts/modal_jobs/setup_secrets.py --dry-run
    python scripts/modal_jobs/setup_secrets.py --only huggingface --dry-run
    python scripts/modal_jobs/setup_secrets.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SECRET_ALIASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "huggingface": (common.HF_SECRET, common.HF_SECRET_KEYS),
    "whitecircle": (common.WC_SECRET, common.WC_SECRET_KEYS),
}


def secret_plan(only: str | None = None) -> dict[str, list[str]]:
    """Return ``{modal_secret_name: [env_key, ...]}`` for all or one target secret."""
    if only is None:
        return {name: list(keys) for name, keys in SECRET_ALIASES.values()}
    if only not in SECRET_ALIASES:
        choices = ", ".join(SECRET_ALIASES)
        raise SystemExit(f"--only must be one of {choices} (got {only!r})")
    name, keys = SECRET_ALIASES[only]
    return {name: list(keys)}


def missing_keys(keys: Sequence[str], env: Mapping[str, str] | None = None) -> list[str]:
    """Key names that are unset or empty in ``env`` (defaults to ``os.environ``)."""
    source = os.environ if env is None else env
    return [key for key in keys if not source.get(key)]


def dotenv_text(keys: Sequence[str], env: Mapping[str, str] | None = None) -> str:
    """Render ``KEY=value`` lines for ``keys``; raises SystemExit naming missing keys only."""
    missing = missing_keys(keys, env)
    if missing:
        raise SystemExit(
            f"missing required secret key(s): {', '.join(missing)} (see {common.ENV_FILE})"
        )
    source = os.environ if env is None else env
    return "\n".join(f"{key}={source[key]}" for key in keys) + "\n"


def secret_command(name: str, dotenv_path: str | Path) -> list[str]:
    """Modal CLI arguments to create or update ``name`` from ``dotenv_path``."""
    return ["secret", "create", name, "--from-dotenv", str(dotenv_path), "--force"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--only",
        choices=tuple(SECRET_ALIASES),
        help="create or update only one secret",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print key presence and planned modal commands without writing files or calling Modal",
    )
    args = parser.parse_args(argv)

    plan = secret_plan(args.only)
    if args.dry_run:
        # Presence is read from the file, not imported: a dry run leaves the process environment as it was.
        present = common.env_file_keys() | set(os.environ)
        facts: dict[str, object] = {"env file": common.ENV_FILE}
        for name, keys in plan.items():
            facts[name] = ", ".join(f"{key}={'present' if key in present else 'MISSING'}" for key in keys)
        common.describe("setup Modal secrets", facts)
        for name in plan:
            print(f"[dry-run] $ modal secret create {name} --from-dotenv <temp file> --force")
        return 0
    common.load_env()

    payloads = {name: dotenv_text(keys) for name, keys in plan.items()}
    for name, content in payloads.items():
        scratch = Path(tempfile.mkdtemp(prefix="bg-modal-"))
        try:
            dotenv_file = scratch / f"{name}.env"
            dotenv_file.write_text(content, encoding="utf-8")
            common.modal_cli(secret_command(name, dotenv_file))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    still_missing = common.missing_secrets(list(plan))
    if still_missing:
        print(f"Modal secret(s) still missing after create: {', '.join(still_missing)}", file=sys.stderr)
        return 1
    print(f"verified Modal secret(s): {', '.join(plan)}")
    return 0


if __name__ == "__main__":
    common.main_guard(main)
