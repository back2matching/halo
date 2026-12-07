"""BoundaryGlimmer data pipeline: Firecrawl corpus -> Nebius scenarios -> verified rows -> Halo JSONL.

Everything this package writes (scraped pages, generated rows, provenance) goes under
DATA_ROOT, outside Git. Keys are read at run time from ENV_PATH and never written anywhere.
Both default under boundary_glimmer.paths (BOUNDARY_GLIMMER_HOME); WHITECIRCLE_DATA_DIR / WHITECIRCLE_ENV_FILE
still move either one.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from .. import paths

DATA_ROOT = Path(os.environ.get("WHITECIRCLE_DATA_DIR") or paths.WORKDATA / "data")
ENV_PATH = Path(os.environ.get("WHITECIRCLE_ENV_FILE") or paths.ENV_FILE)

_PROVENANCE_LOCK = threading.Lock()


def load_env(path: Path | str = ENV_PATH) -> dict[str, str]:
    """KEY=VALUE pairs from the .env file, with the process environment winning."""
    values: dict[str, str] = {}
    path = Path(path)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip().removeprefix("export ").strip()
            values[key] = value.strip().strip('"').strip("'")
    for key, value in os.environ.items():
        if key in values or key.endswith("_API_KEY"):
            values[key] = value
    return values


def write_json_atomic(path: Path | str, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


def update_provenance(path: Path | str, section: str, payload: dict[str, Any]) -> None:
    """Merge one section (firecrawl, generator, dataset, ...) into provenance.json."""
    path = Path(path)
    with _PROVENANCE_LOCK:
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                data = {}
        data[section] = payload
        write_json_atomic(path, data)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
