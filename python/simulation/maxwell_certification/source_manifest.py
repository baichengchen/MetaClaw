"""Transitive source identity for the Maxwell certification experiment."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from .core import identity_yaml


SOURCE_MANIFEST_SCHEMA = "metaclaw.maxwell-certification-source-manifest/2.0"
PACKAGE_FILES = (
    "__init__.py",
    "cli.py",
    "core.py",
    "data_protocol.py",
    "original_records.py",
    "../../metaclaw_core/yaml_io.py",
    "dataset.py",
    "fixtures.py",
    "native_ingest.py",
    "pipeline.py",
    "publication_gate.py",
    "publication_manifest.py",
    "publication_suite.py",
    "reporting.py",
    "source_manifest.py",
)


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def build_source_manifest(*, package_root: Path | None = None) -> dict[str, Any]:
    root = (package_root or Path(__file__).resolve().parent).resolve()
    entries: list[dict[str, Any]] = []
    for relative in PACKAGE_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"source file missing or linked: {relative}")
        digest, size = _sha256_file(path)
        entries.append(
            {"relative_path": relative, "sha256": digest, "size_bytes": size}
        )
    body = {
        "schema": SOURCE_MANIFEST_SCHEMA,
        "file_count": len(entries),
        "files": entries,
    }
    return {**body, "manifest_sha256": identity_yaml(body)}


def verify_source_manifest(
    manifest: dict[str, Any], *, package_root: Path | None = None
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        current = build_source_manifest(package_root=package_root)
    except Exception as exc:
        return {"valid": False, "errors": [f"source_manifest_build_failed:{exc}"]}
    if manifest != current:
        errors.append("source_manifest_mismatch")
    return {
        "schema": "metaclaw.maxwell-certification-source-manifest-verification/2.0",
        "valid": not errors,
        "errors": errors,
        "current_manifest_sha256": current["manifest_sha256"],
    }
