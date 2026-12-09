"""Bounded owned YAML input, including explicit legacy flow-document imports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from metaclaw_core.yaml_io import YamlError, loads

MAX_REQUEST_BYTES = 1024 * 1024


class StrictYamlError(ValueError):
    """Raised when request data is ambiguous, unsafe, or outside bounds."""


def load_strict_yaml(path: str | Path) -> Any:
    """Read bounded regular UTF-8 YAML, accepting legacy flow syntax on import."""
    candidate = Path(path)
    try:
        metadata = candidate.lstat()
        if candidate.is_symlink() or not candidate.is_file():
            raise StrictYamlError("request must be a regular non-link file")
        if metadata.st_size <= 0 or metadata.st_size > MAX_REQUEST_BYTES:
            raise StrictYamlError(f"request size must be between 1 and {MAX_REQUEST_BYTES} bytes")
        with candidate.open("rb") as stream:
            payload = stream.read(MAX_REQUEST_BYTES + 1)
        after = candidate.lstat()
    except StrictYamlError:
        raise
    except OSError as exc:
        raise StrictYamlError(f"request could not be read: {candidate}") from exc
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if len(payload) != metadata.st_size or identity(metadata) != identity(after):
        raise StrictYamlError("request changed while it was read")
    try:
        return loads(payload.decode("utf-8-sig"), max_bytes=MAX_REQUEST_BYTES)
    except (UnicodeError, YamlError) as exc:
        raise StrictYamlError(f"request is not valid UTF-8 YAML: {candidate}") from exc


__all__ = ["MAX_REQUEST_BYTES", "StrictYamlError", "load_strict_yaml"]
