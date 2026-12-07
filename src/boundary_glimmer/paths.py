"""Where BoundaryGlimmer keeps what stays out of Git: data, eval results, benchmarks, the Halo checkout, keys.

``workdata_dir()`` is that folder, found in this order:

1. ``BOUNDARY_GLIMMER_HOME``, when set;
2. the pointer file ``~/.config/boundary-glimmer/home``, whose first line names the folder, so a machine
   that keeps its data elsewhere says so once and every shell, job launcher and test sees it;
3. ``~/.cache/boundary-glimmer`` (the system temp folder when there is no home folder): a clean checkout
   on a fresh machine works with no setup and writes nowhere inside the repo.

``env_file()`` is ``BOUNDARY_GLIMMER_ENV`` or ``<workdata>/.env``. Every loader treats a missing file as
empty, so a machine without keys (the judges') runs everything that needs none.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Mapping

HOME_VAR = "BOUNDARY_GLIMMER_HOME"
ENV_VAR = "BOUNDARY_GLIMMER_ENV"


def pointer_file() -> Path | None:
    try:
        return Path.home() / ".config" / "boundary-glimmer" / "home"
    except RuntimeError:  # no home folder can be determined
        return None


def _fallback() -> Path:
    try:
        return Path.home() / ".cache" / "boundary-glimmer"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / "boundary-glimmer"


def workdata_dir(environ: Mapping[str, str] | None = None, pointer: Path | None = None) -> Path:
    """The data folder; ``environ`` and ``pointer`` are for tests (default: the process's own)."""
    environ = os.environ if environ is None else environ
    if environ.get(HOME_VAR, "").strip():
        return Path(environ[HOME_VAR].strip()).expanduser()
    pointer = pointer_file() if pointer is None else pointer
    if pointer is not None and pointer.is_file():
        lines = pointer.read_text(encoding="utf-8").strip().splitlines()
        if lines and lines[0].strip():
            return Path(lines[0].strip()).expanduser()
    return _fallback()


def env_file(environ: Mapping[str, str] | None = None, pointer: Path | None = None) -> Path:
    """The optional KEY=VALUE file the loaders read; it need not exist."""
    environ = os.environ if environ is None else environ
    if environ.get(ENV_VAR, "").strip():
        return Path(environ[ENV_VAR].strip()).expanduser()
    return workdata_dir(environ, pointer) / ".env"


WORKDATA = workdata_dir()
ENV_FILE = env_file()
