"""Owned XFdtd sidecars; vendor project and result bytes are not re-encoded."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from metaclaw_core.yaml_io import dumps, loads

ENCODING = "metaclaw.remcom-xfdtd-yaml/2"


def document_bytes(value: Any) -> bytes:
    return dumps(value, sort_keys=True).encode("utf-8")


def identity(value: Any, kind: str) -> str:
    if kind not in {"project-inventory", "dependency-inventory", "builder-payload", "builder-capabilities"}:
        raise ValueError("Unknown XFdtd identity domain")
    return hashlib.sha256((ENCODING + "\n" + kind + "\n").encode("ascii") + document_bytes(value)).hexdigest()


def yaml_path(path: Path | str) -> Path:
    path = Path(path)
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Current XFdtd owned records require a YAML filename")
    return path


def read_retained_record(path: Path | str, *, current_schema: str, original_schema: str) -> dict[str, Any]:
    """Inspect a record without granting execution or rewriting old evidence."""
    path = Path(path)
    with path.open("rb") as stream:
        value = loads(stream.read(16 * 1024 * 1024 + 1))
    if not isinstance(value, dict):
        raise ValueError("XFdtd record must be a mapping")
    original = path.suffix.lower() == ".json"
    if original:
        if value.get("schema") != original_schema or "encoding" in value:
            raise ValueError("Original XFdtd record schema differs")
    elif (path.suffix.lower() not in {".yaml", ".yml"}
          or value.get("schema") != current_schema or value.get("encoding") != ENCODING):
        raise ValueError("Current XFdtd record schema/encoding differs")
    return {"document": value, "read_only_legacy": original, "launch_permitted": False}
