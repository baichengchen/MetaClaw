"""Plan/apply service for hash-bound AEDT edit manifests."""

from __future__ import annotations

import hashlib
from metaclaw_core.yaml_io import dumps as dump_yaml
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .static_inventory import (
    StaticInventoryError,
    inventory_text_aedt,
)
from .document import AedtDocument, AedtDocumentError
from .model import EditManifest, ManifestError
from .operations import apply_operations, evaluate_assertions
from .transaction import (
    AedtEditRefusal,
    publish_create_only,
    sha256_bytes,
    validate_source,
    validate_target_absent,
)


PLAN_SCHEMA = "metaclaw.aedt_edit_plan/2.0"
EVIDENCE_SCHEMA = "metaclaw.aedt_edit_evidence/2.0"


def _canonical_sha256(value: Any) -> str:
    payload = dump_yaml(value, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _coerce_manifest(value: EditManifest | dict[str, Any]) -> EditManifest:
    return value if isinstance(value, EditManifest) else EditManifest.from_mapping(value)


def _prepare(manifest: EditManifest) -> tuple[Any, AedtDocument, list[dict[str, object]]]:
    source = validate_source(manifest.source, manifest.expected_source_sha256)
    validate_target_absent(manifest.target)
    try:
        document = AedtDocument(source.payload)
        apply_operations(document, manifest.operations)
        assertions = evaluate_assertions(document, manifest.assertions)
    except AedtDocumentError as exc:
        raise AedtEditRefusal(f"AEDT edit refused: {exc}") from exc
    if document.payload == source.payload:
        raise AedtEditRefusal("edit manifest produced no byte changes")
    return source, document, assertions


def _plan_body(
    manifest: EditManifest,
    source: Any,
    document: AedtDocument,
    assertions: list[dict[str, object]],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "accepted": True,
        "dry_run": True,
        "manifest_sha256": manifest.sha256,
        "source": {
            "path": str(source.path),
            "sha256": source.sha256,
            "byte_count": len(source.payload),
            "unchanged": True,
        },
        "target": {
            "path": str(manifest.target),
            "would_create": True,
            "sha256": sha256_bytes(document.payload),
            "byte_count": len(document.payload),
        },
        "operations": [
            {
                "id": record.operation_id,
                "type": record.operation_type,
                "selector": list(record.selector),
                "match_count": record.match_count,
                "before_byte_count": record.before_byte_count,
                "after_byte_count": record.after_byte_count,
            }
            for record in document.records
        ],
        "assertions": assertions,
        "metadata": dict(manifest.metadata),
        "safety": {
            "copy_on_write": True,
            "source_hash_bound": True,
            "source_lock_checked": True,
            "target_lock_checked": True,
            "target_create_only": True,
            "byte_preserving_outside_edit_spans": True,
            "aedt_launched": False,
            "pyaedt_imported": False,
            "external_process_started": False,
            "solve_performed": False,
        },
        "limitations": [
            "A static text edit does not prove that AEDT can open or solve the project.",
            "Geometry-kernel topology is not inferred; recipes must add domain postconditions.",
            "Only the closed operation types in the manifest schema are supported.",
        ],
    }
    body["plan_sha256"] = _canonical_sha256(body)
    return body


def plan_manifest(value: EditManifest | dict[str, Any]) -> dict[str, Any]:
    manifest = _coerce_manifest(value)
    source, document, assertions = _prepare(manifest)
    return _plan_body(manifest, source, document, assertions)


def _independent_inventory(path: Path) -> dict[str, Any]:
    try:
        result = inventory_text_aedt(path)
    except StaticInventoryError as exc:
        raise AedtEditRefusal(f"independent AEDT reparse refused output: {exc}") from exc
    if not result.designs:
        raise AedtEditRefusal("independent AEDT reparse found no HFSS design")
    return {
        "parser": "metaclaw_core.aedt_edit.static_inventory.inventory_text_aedt",
        "project_sha256": result.project_sha256,
        "project_byte_count": result.project_byte_count,
        "design_names": [item.name for item in result.designs],
        "issues": list(result.issues),
        "scope": "static_structure_only_not_native_aedt_readback",
    }


def apply_manifest(value: EditManifest | dict[str, Any]) -> dict[str, Any]:
    manifest = _coerce_manifest(value)
    source, document, assertions = _prepare(manifest)
    plan = _plan_body(manifest, source, document, assertions)
    publication = publish_create_only(
        source=source,
        target=manifest.target,
        payload=document.payload,
        independent_verify=_independent_inventory,
    )
    body: dict[str, Any] = {
        "schema": EVIDENCE_SCHEMA,
        "accepted": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "manifest_sha256": manifest.sha256,
        "plan_sha256": plan["plan_sha256"],
        "source": plan["source"],
        "output": publication,
        "operations": plan["operations"],
        "assertions": assertions,
        "metadata": dict(manifest.metadata),
        "safety": plan["safety"],
        "limitations": plan["limitations"],
    }
    body["evidence_sha256"] = _canonical_sha256(body)
    return body
