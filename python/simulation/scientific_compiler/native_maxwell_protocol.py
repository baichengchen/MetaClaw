"""Current native Maxwell research records; original JSON is inspection-only.

The exact canonical codec source is reused through an isolated file load, so
standalone/retained workers need neither mutable import paths nor another parser.
Retained workers carry this file as retained-data-protocol.py and the unchanged
canonical codec as retained-yaml-io.py. These sources are bound by the broker.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
from typing import Any

ENCODING = "metaclaw.native-maxwell-yaml/2"
MAX_BYTES = 64 * 1024 * 1024
SOURCE_PATH = Path(__file__).resolve()
CODEC_PATH = (
    SOURCE_PATH.with_name("retained-yaml-io.py")
    if SOURCE_PATH.name == "retained-data-protocol.py"
    else SOURCE_PATH.parents[2] / "metaclaw_core" / "yaml_io.py"
)
if not CODEC_PATH.is_file() or CODEC_PATH.is_symlink() or bool(
    getattr(CODEC_PATH.stat(), "st_file_attributes", 0) & 0x400
):
    raise ValueError("canonical YAML codec must be a regular non-reparse source")
_codec = SimpleNamespace(**runpy.run_path(str(CODEC_PATH)))


def canonical_text(value: Any, *, max_bytes: int = MAX_BYTES) -> str:
    """Versioned canonical preimage, also a valid deterministic YAML document."""
    prefix = "# " + ENCODING + "\n"
    return prefix + _codec.dumps(value, sort_keys=True, max_bytes=max_bytes-len(prefix))


def canonical_bytes(value: Any, *, max_bytes: int = MAX_BYTES) -> bytes:
    return canonical_text(value, max_bytes=max_bytes).encode("utf-8")


def identity(value: Any, *, max_bytes: int = MAX_BYTES) -> str:
    return hashlib.sha256(canonical_bytes(value, max_bytes=max_bytes)).hexdigest()


def loads(raw: str | bytes, *, max_bytes: int = MAX_BYTES) -> Any:
    return _codec.loads(raw, max_bytes=max_bytes)


def require_current_path(path: Path | str) -> Path:
    result = Path(path)
    if result.suffix.lower() != ".yaml":
        raise ValueError("current native Maxwell records require .yaml; original JSON is read-only")
    return result


def read_record(path: Path | str, *, schema: str | None = None,
                max_bytes: int = MAX_BYTES) -> dict[str, Any]:
    source = require_current_path(path)
    if not source.is_file() or source.is_symlink() or bool(
        getattr(source.stat(), "st_file_attributes", 0) & 0x400
    ) or source.stat().st_size > max_bytes:
        raise ValueError("record must be a bounded regular non-reparse file")
    value = loads(source.read_bytes(), max_bytes=max_bytes)
    if not isinstance(value, dict):
        raise ValueError("record must be a YAML mapping")
    if schema is not None and value.get("schema") != schema:
        raise ValueError("current native Maxwell record schema mismatch")
    return value


def write_record(path: Path | str, value: Any) -> None:
    """Publish once, without modifying an existing original or current record."""
    target = require_current_path(path)
    if not target.parent.is_dir() or target.parent.is_symlink() or bool(
        getattr(target.parent.stat(), "st_file_attributes", 0) & 0x400
    ):
        raise ValueError("output parent must be a regular non-reparse directory")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    payload = canonical_bytes(value)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    created = False
    try:
        with temporary.open("xb") as stream:
            created = True
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        if created:
            temporary.unlink()
