"""Owned HFSS selection, review and accepted-repair record format contracts."""
from __future__ import annotations
import hashlib
from pathlib import Path
import re
from collections.abc import Mapping

from metaclaw_core.yaml_io import dumps, read_yaml

ENCODING = "metaclaw.yaml-data/1;sorted-keys;indent=2"
ROLES = frozenset({"hfss_selection", "mesh_policy_review", "accepted_simir_repair"})


def new_record_fields(role):
    if role not in ROLES:
        raise ValueError("Unknown artifact record role.")
    return {"schema_version": 2, "record_kind": role, "canonical_encoding": ENCODING}


def record_version(record):
    if not isinstance(record, Mapping) or type(record.get("schema_version")) is not int:
        raise ValueError("Artifact record version is missing.")
    version = record["schema_version"]
    if version == 2:
        if record.get("canonical_encoding") != ENCODING or record.get("record_kind") not in ROLES:
            raise ValueError("Artifact record encoding or role is unknown.")
    elif version == 1:
        if "canonical_encoding" in record or "record_kind" in record:
            raise ValueError("Historical artifact record carries a mixed format.")
    else:
        raise ValueError("Unknown artifact record version.")
    return version


def preferred_record_path(canonical):
    """Legacy import only when the named YAML record is absent, never invalid."""
    path = Path(canonical)
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Canonical artifact record must name YAML.")
    return path if path.exists() or path.is_symlink() else path.with_suffix(".json")


def validate_record(record, path, role, *, latest=False):
    if role not in ROLES:
        raise ValueError("Unknown artifact record role.")
    version = record_version(record)
    path = Path(path)
    suffixes = {".yaml", ".yml"} if version == 2 else {".json"}
    if path.suffix.lower() not in suffixes:
        raise ValueError("Artifact record filename/version differs.")
    if version == 2 and record["record_kind"] != role:
        raise ValueError("Artifact record belongs to a different approval scope.")
    if role != "hfss_selection":
        identifier = record.get("review_id" if role == "mesh_policy_review" else "audit_id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", identifier):
            raise ValueError("Artifact record identifier is invalid.")
        expected = "latest" if latest else identifier
        if path.stem != expected:
            raise ValueError("Artifact record basename differs from its identity.")
    return record


def read_record(path, role, *, latest=False):
    return validate_record(read_yaml(path), path, role, latest=latest)


def canonical_bytes(payload, record, *, legacy_ascii=False):
    if record_version(record) == 2:
        return dumps(payload, sort_keys=True, indent=2).encode("utf-8")
    # This import is reachable only for explicitly retained v1 verification.
    try:
        from .legacy_artifact_records import historical_json_bytes
    except ImportError:
        from legacy_artifact_records import historical_json_bytes
    return historical_json_bytes(payload, ensure_ascii=legacy_ascii)


def value_digest(payload, record, *, legacy_ascii=False):
    return hashlib.sha256(canonical_bytes(payload, record, legacy_ascii=legacy_ascii)).hexdigest()
