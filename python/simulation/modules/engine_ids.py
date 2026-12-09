"""Fail-closed loader for MetaClaw's cross-runtime engine vocabulary."""

from __future__ import annotations

from pathlib import Path
import re

from metaclaw_core import yaml_io


ENGINE_IDS_SCHEMA = "metaclaw.simulation-engine-ids/1.0"
ENGINE_IDS_PATH = Path(__file__).resolve().parent.parent / "engine_ids.yaml"
_ENGINE_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class EngineIdsError(ValueError):
    """Raised when the shared engine registry is unavailable or ambiguous."""


def load_registered_engine_ids(path: Path = ENGINE_IDS_PATH) -> frozenset[str]:
    try:
        payload = yaml_io.read_yaml(path, max_bytes=256 * 1024)
    except (OSError, yaml_io.YamlError) as exc:
        raise EngineIdsError(f"engine registry could not be read: {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != ENGINE_IDS_SCHEMA:
        raise EngineIdsError(f"engine registry schema must be {ENGINE_IDS_SCHEMA!r}")
    engines = payload.get("engines")
    if not isinstance(engines, list) or not engines:
        raise EngineIdsError("engine registry must contain a non-empty engines list")
    if any(not isinstance(item, str) or not _ENGINE_ID.fullmatch(item) for item in engines):
        raise EngineIdsError("engine registry contains a non-canonical engine id")
    if len(engines) != len(set(engines)):
        raise EngineIdsError("engine registry contains duplicate engine ids")
    return frozenset(engines)


try:
    REGISTERED_ENGINE_IDS = load_registered_engine_ids()
    ENGINE_IDS_LOAD_ERROR = ""
except EngineIdsError as exc:
    REGISTERED_ENGINE_IDS = frozenset()
    ENGINE_IDS_LOAD_ERROR = str(exc)


__all__ = [
    "ENGINE_IDS_LOAD_ERROR",
    "ENGINE_IDS_PATH",
    "ENGINE_IDS_SCHEMA",
    "EngineIdsError",
    "REGISTERED_ENGINE_IDS",
    "load_registered_engine_ids",
]
