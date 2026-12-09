#!/usr/bin/env python3
"""Build the deterministic no-launch HFSS catalog-to-AEDT backlog.

This repository audit reads the runtime skill catalog and its exact supporting
contracts.  It never imports a solver module, PyAEDT, or the AEDT editor and it
never creates or changes an AEDT project.  The generated plan distinguishes a
bound static AEDT artifact from SimIR, inert source, and native materialization.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import sys
from typing import Any, Iterable, Mapping


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from metaclaw_core import yaml_io


PLAN_SCHEMA = "metaclaw.hfss-catalog-to-aedt-plan/2.0"
EXTERNAL_SNAPSHOT_SCHEMA = "metaclaw.hfss-catalog-external-queue-snapshot/2.0"
OWNED_BINDING_ENCODING = "metaclaw.yaml-data/1;sorted-keys;indent=2"
RUNTIME_PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0"
RECIPE_CATALOG_SCHEMA = "metaclaw.aedt_edit_recipe_catalog/1.0"
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_PROFILE_COUNT = 128
MAX_ARTIFACT_BINDINGS = 32
MAX_EXTERNAL_FILE_BYTES = 64 * 1024 * 1024
MAX_EXTERNAL_TREE_BYTES = 256 * 1024 * 1024
MAX_EXTERNAL_FILES = 64
MAX_EXTERNAL_RECORDS = 20_000
MAX_EXTERNAL_RECORD_BYTES = 2 * 1024 * 1024
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
KEY_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}\Z")
RECIPE_ID_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*\Z")
REPARSE_POINT = 0x400

DEFAULT_OUTPUT = Path("scripts/hfss-catalog-aedt-backlog.yaml")
DEFAULT_EXTERNAL_SNAPSHOT = Path("scripts/hfss-catalog-external-queue-snapshot.yaml")
SUPPORT_PATHS = (
    "scripts/hfss_catalog_aedt_plan.py",
    "scripts/hfss-catalog-aedt-plan.schema.yaml",
    "python/simulation/runtime_skill_profile.schema.yaml",
    "python/simulation/hfss_skill_profile.schema.yaml",
    "python/simulation/adapters/catalog.yaml",
    "python/simulation/engine_ids.yaml",
    "skills/catalog.yaml",
    "python/metaclaw_core/aedt_edit/recipes.py",
)

ROUTE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "registered_static_aedt_recipe",
        "input_format": "hash_bound_existing_aedt_handoff",
        "highest_no_launch_output": "hash_bound_plain_text_aedt",
        "native_aedt_without_launch": True,
        "entrypoint": "python -m metaclaw_core.aedt_edit --recipe <id> <request.json>",
        "limits": [
            "Only an exact registered recipe and closed hash-bound request are accepted.",
            "Static structure does not prove native openability, execution, or results.",
        ],
    },
    {
        "id": "direct_profile_canonical_extraction",
        "input_format": "direct_hfss_profile_1_0_0",
        "highest_no_launch_output": "validated_simir_and_generated_runner_preflight",
        "native_aedt_without_launch": False,
        "entrypoint": "skills/hfss-desktop-pyaedt/scripts/extract_canonical.ps1",
        "limits": [
            "Only reviewed production passive-cuboid profiles are admitted.",
            "A native AEDT project still requires the separately authorized v242 runtime.",
        ],
    },
    {
        "id": "canonical_compiler_inert_source",
        "input_format": "hfss_canonical_control_plane_1_0",
        "highest_no_launch_output": "hash_bound_inert_pyaedt_source",
        "native_aedt_without_launch": False,
        "entrypoint": "canonical control-plane compiler DAG",
        "limits": [
            "Compiler output is inert source, not an AEDT project.",
            "Native materialization remains separately authorized and externally gated.",
        ],
    },
    {
        "id": "simir_generated_runner",
        "input_format": "hfss_simir_0_1",
        "highest_no_launch_output": "generated_runner_preflight",
        "native_aedt_without_launch": False,
        "entrypoint": "HfssPyaedtAdapter.translate then generated runner --preflight",
        "limits": [
            "A caller-supplied SimIR must be independently bound when no fixture is cataloged.",
            "Runner preflight is not native AEDT materialization or solver evidence.",
        ],
    },
    {
        "id": "remediate_direct_profile",
        "input_format": "nonproduction_direct_hfss_profile",
        "highest_no_launch_output": "backlog_only",
        "native_aedt_without_launch": False,
        "entrypoint": None,
        "limits": [
            "Missing topology, dimensions, material, port, boundary, study, or output semantics are never inferred.",
            "Profile promotion requires a reviewed direct lowering and failure-mode regressions.",
        ],
    },
    {
        "id": "replace_llm_hfss_prompt",
        "input_format": "legacy_llm_hfss_prompt",
        "highest_no_launch_output": "backlog_only",
        "native_aedt_without_launch": False,
        "entrypoint": None,
        "limits": [
            "Free-form generated PyAEDT is not a deterministic catalog-to-AEDT contract.",
            "Replace with closed SimIR, canonical compiler, or a registered static recipe.",
        ],
    },
)

EXTERNAL_QUEUE_ROUTES: tuple[dict[str, Any], ...] = (
    {
        "id": "published_translation_construction_job",
        "lane": "translation",
        "highest_no_launch_output": "validated_published_job_binding",
        "native_aedt_without_launch": False,
        "limits": [
            "The published job is held until its exact runtime admission and authenticated readback contract are satisfied.",
            "A job binding is not materialization, openability, execution, convergence, or scientific evidence.",
        ],
    },
    {
        "id": "published_native_nonmutating_open_job",
        "lane": "native_aedt",
        "highest_no_launch_output": "validated_published_job_binding",
        "native_aedt_without_launch": True,
        "limits": [
            "The catalog binds an existing native identity; it does not reproduce or authenticate that project.",
            "The published nonmutating-open job remains held and no authenticated readback receipt exists.",
        ],
    },
    {
        "id": "held_native_no_safe_automation",
        "lane": "native_aedt",
        "highest_no_launch_output": "validated_hold_only",
        "native_aedt_without_launch": False,
        "limits": [
            "The exact construction exclusion is retained; no repair, conversion, or format downgrade is inferred.",
        ],
    },
    {
        "id": "legacy_hfss_conversion_authority_required",
        "lane": "legacy_hfss",
        "highest_no_launch_output": "validated_hold_only",
        "native_aedt_without_launch": False,
        "limits": [
            "Legacy .hfss identities require a separately reviewed, authenticated conversion and readback authority.",
        ],
    },
)

ISSUANCE_CONTRACT_SCHEMA = "metaclaw.hfss-construction-readback-receipt-issuance-contract/2.0"
ISSUANCE_ACCEPTANCE = {
    "dual_feature_gate_must_bind_same_owned_session": True,
    "runner_producer_executor_and_wnua_must_bind_same_route_attempt": True,
    "selected_execution_inputs_must_match_static_route_binding": True,
    "separate_trusted_receipt_allowlist_membership_required": True,
    "separately_sealed_manifest_membership_required": True,
    "signed_sp05_plus_runtime_identity_required": True,
    "standalone_or_unlisted_receipt_accepted": False,
    "watchdog_and_release_must_bind_same_owned_pid": True,
}

CANDIDATE_KEYS = frozenset({
    "candidate_record_sha256", "candidate_state", "claims", "global_ordinal",
    "goal_subset", "group", "lane", "package_id", "planner_record_sha256",
    "replacement_package_id", "route_id", "route_replacement_required", "schema",
    "simulation_admitted", "simulation_job_seeded", "solve_eligible_at_seed",
    "source_identity", "wave_id",
})
PROMOTION_BINDING_KEYS = frozenset({
    "binding_record_sha256", "candidate_global_ordinal", "candidate_lane",
    "candidate_record_sha256", "candidate_route_id", "claims",
    "construction_authority_manifest_semantic_sha256",
    "construction_authority_manifest_sha256", "construction_job_id",
    "construction_job_record_sha256", "construction_promotion_source_record_sha256",
    "construction_queue_id", "construction_receipt_contract_sha256",
    "construction_route_record_sha256", "construction_run_receipt_schema_sha256",
    "issued_receipt_present", "promotable_at_publication", "schema",
    "simulation_admitted", "simulation_job_created", "simulation_queue_id",
    "simulation_stage_created", "trusted_receipt_authority_present",
})
NONACTIONABLE_KEYS = frozenset({
    "candidate_global_ordinal", "candidate_lane", "candidate_record_sha256",
    "candidate_route_id", "claims", "construction_excluded_record_sha256",
    "reason", "record_sha256", "schema", "simulation_admitted",
    "simulation_job_created", "simulation_queue_id", "simulation_stage_ids",
})
CONSTRUCTION_JOB_KEYS = frozenset({
    "attempt_count", "claims", "execution_admitted", "future_initial_route",
    "held_stage_ids", "hold_reason", "job_id", "lease_count", "operation",
    "predecessor_job_id", "predecessor_job_record_sha256", "predecessor_queue_id",
    "queue_id", "record_sha256", "route_id", "schema", "source_lane", "state",
})
CONSTRUCTION_STAGE_KEYS = frozenset({
    "attempt_count", "claims", "depends_on_stage_id", "execution_admitted",
    "hold_reason", "job_id", "lease_count", "operation", "predecessor_queue_id",
    "predecessor_stage_id", "predecessor_stage_record_sha256", "queue_id",
    "record_sha256", "route_id", "schema", "stage_id", "stage_name",
    "stage_ordinal", "state",
})
CONSTRUCTION_EXCLUSION_KEYS = frozenset({
    "claims", "corrupt_candidate_source_equivalence_asserted", "exclusion_lane",
    "hold_reason", "job_created", "native_workspace_route_record_sha256",
    "open_job_created", "planner_global_ordinal", "planner_wave_id",
    "predecessor_excluded_record_sha256", "predecessor_queue_id", "project_sha256",
    "queue_id", "readback_job_created", "record_sha256", "route_id", "schema",
    "stage_ids", "staging_job_created", "workspace_binding",
})
CONSTRUCTION_PROMOTION_KEYS = frozenset({
    "claims", "held_stage_ids", "issuance_contract_sha256", "issued_receipt_present",
    "job_id", "operation", "promotable_at_publication", "queue_id",
    "receipt_contract_sha256", "record_sha256", "route_id", "route_record_sha256",
    "run_receipt_schema_sha256", "schema", "simulation_v3_accepts_this_queue_at_publication",
    "source_authority_manifest_sha256", "source_lane", "source_record_sha256",
    "standalone_receipt_accepted", "trusted_allowlist_membership_required",
})
CONSTRUCTION_ROUTE_KEYS = frozenset({
    "authoritative_source_baseline", "claims", "execution_admitted",
    "execution_input_binding", "future_initial_route", "future_simulation_gate_sha256",
    "held_stage_ids", "hold_reason", "job_id", "operation", "original_source_binding",
    "planner_global_ordinal", "planner_record_sha256", "predecessor_queue_id",
    "predecessor_route_record_sha256", "queue_id", "queue_ordinal",
    "receipt_contract_sha256", "receipt_issuance_contract_sha256", "record_sha256",
    "route_id", "run_receipt_schema_sha256", "schema", "source_lane", "state",
    "wave_id",
})


class HfssCatalogPlanError(ValueError):
    """Raised when catalog coverage or a required binding is unsafe or ambiguous."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise HfssCatalogPlanError(message)


def _is_reparse(path: Path) -> bool:
    return bool(int(getattr(path.lstat(), "st_file_attributes", 0)) & REPARSE_POINT)


def _repository_root(path: Path) -> Path:
    candidate = Path(path)
    try:
        candidate.lstat()
        root = candidate.resolve(strict=True)
    except OSError as exc:
        raise HfssCatalogPlanError("repository root is unavailable") from exc
    _require(candidate.is_dir() and not candidate.is_symlink() and not _is_reparse(candidate) and
             root.is_dir() and not _is_reparse(root),
             "repository root must be a regular non-reparse directory")
    return root


def _relative_path(value: object, label: str) -> str:
    _require(isinstance(value, str) and value == value.strip() and bool(value),
             f"{label} must be a non-empty trimmed string")
    assert isinstance(value, str)
    _require("\\" not in value and not re.match(r"^[A-Za-z]:", value),
             f"{label} must use repository-relative POSIX syntax")
    pure = PurePosixPath(value)
    _require(not pure.is_absolute() and all(part not in {"", ".", ".."} for part in pure.parts),
             f"{label} is not a safe repository-relative path")
    return pure.as_posix()


def _read_regular(root: Path, relative: str, *, max_bytes: int = MAX_SOURCE_BYTES) -> bytes:
    normalized = _relative_path(relative, "source path")
    candidate = root.joinpath(*PurePosixPath(normalized).parts)
    try:
        before = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise HfssCatalogPlanError(f"required source is unavailable: {normalized}") from exc
    _require(resolved.is_file() and not candidate.is_symlink() and not _is_reparse(candidate),
             f"required source must be a regular non-reparse file: {normalized}")
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise HfssCatalogPlanError(f"required source escaped the repository: {normalized}") from exc
    ancestor = root
    for part in PurePosixPath(normalized).parts[:-1]:
        ancestor /= part
        _require(ancestor.is_dir() and not ancestor.is_symlink() and not _is_reparse(ancestor),
                 f"source parent cannot be a link or reparse point: {normalized}")
    _require(0 < before.st_size <= max_bytes,
             f"source size is outside the bounded contract: {normalized}")
    data = resolved.read_bytes()
    after = resolved.stat()
    _require(len(data) == before.st_size and
             (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
             f"source changed while read: {normalized}")
    return data


def _reject_duplicate_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise HfssCatalogPlanError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_legacy_json(root: Path, relative: str) -> tuple[dict[str, Any], bytes]:
    """Read-only compatibility for original native/SimIR evidence and explicit v1 import."""
    data = _read_regular(root, relative, max_bytes=MAX_JSON_BYTES)
    try:
        value = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HfssCatalogPlanError(f"invalid JSON: {relative}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {relative}")
    return value, data


def _read_yaml(root: Path, relative: str) -> tuple[dict[str, Any], bytes]:
    data = _read_regular(root, relative, max_bytes=MAX_JSON_BYTES)
    try:
        value = yaml_io.loads(data)
    except yaml_io.YamlError as exc:
        raise HfssCatalogPlanError(f"invalid YAML: {relative}") from exc
    _require(isinstance(value, dict), f"YAML root must be a mapping: {relative}")
    return value, data


def _canonical_yaml(value: object) -> bytes:
    return yaml_io.dumps(value, sort_keys=True).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact_view(relative: str, data: bytes) -> dict[str, Any]:
    return {"path": relative, "byte_count": len(data), "sha256": _sha256(data)}


def _canonical_legacy_json(value: object) -> bytes:
    """Preserve the original semantic seal of immutable external queue/SimIR records."""
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise HfssCatalogPlanError("catalog contains a non-canonical JSON value") from exc
    return text.encode("utf-8")


def _validate_false_claims(value: object, label: str) -> None:
    _require(isinstance(value, dict) and bool(value), f"{label}: claims must be a non-empty object")
    assert isinstance(value, dict)
    _require(
        all(isinstance(key, str) and isinstance(flag, bool) and flag is False for key, flag in value.items()),
        f"{label}: every current claim must be the boolean false",
    )


def _validate_sha(value: object, label: str) -> str:
    _require(isinstance(value, str) and SHA256_RE.fullmatch(value) is not None,
             f"{label}: expected a lowercase SHA-256")
    return str(value)


def _validate_count(value: object, label: str, *, minimum: int = 0) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
             f"{label}: expected an integer >= {minimum}")
    return int(value)


def _validate_record_hash(record: Mapping[str, Any], field: str, label: str) -> None:
    expected = _validate_sha(record.get(field), f"{label}.{field}")
    actual = _sha256(_canonical_legacy_json({key: value for key, value in record.items() if key != field}))
    _require(actual == expected, f"{label}: semantic record SHA-256 mismatch")


def _external_root(path: Path, label: str) -> Path:
    try:
        candidate = Path(path)
        candidate.lstat()
        root = candidate.resolve(strict=True)
    except OSError as exc:
        raise HfssCatalogPlanError(f"{label} is unavailable") from exc
    _require(candidate.is_dir() and not candidate.is_symlink() and not _is_reparse(candidate) and
             root.is_dir() and not _is_reparse(root),
             f"{label} must be a regular non-reparse directory")
    return root


def _read_external_regular(
    root: Path,
    relative: str,
    *,
    max_bytes: int = MAX_EXTERNAL_FILE_BYTES,
    allow_empty: bool = False,
) -> bytes:
    normalized = _relative_path(relative, "external queue path")
    candidate = root.joinpath(*PurePosixPath(normalized).parts)
    try:
        before = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise HfssCatalogPlanError(f"external queue member is unavailable: {normalized}") from exc
    _require(resolved.is_file() and not candidate.is_symlink() and not _is_reparse(candidate),
             f"external queue member must be a regular non-reparse file: {normalized}")
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise HfssCatalogPlanError(f"external queue member escaped its root: {normalized}") from exc
    ancestor = root
    for part in PurePosixPath(normalized).parts[:-1]:
        ancestor /= part
        _require(ancestor.is_dir() and not ancestor.is_symlink() and not _is_reparse(ancestor),
                 f"external queue parent cannot be a link or reparse point: {normalized}")
    minimum = 0 if allow_empty else 1
    _require(minimum <= before.st_size <= max_bytes,
             f"external queue member size is outside the bounded contract: {normalized}")
    data = resolved.read_bytes()
    after = resolved.stat()
    _require(len(data) == before.st_size and
             (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
             f"external queue member changed while read: {normalized}")
    return data


def _decode_json_object(data: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HfssCatalogPlanError(f"invalid JSON: {label}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {label}")
    return value


def _semantic_self_hash(document: Mapping[str, Any], field: str, label: str) -> None:
    expected = _validate_sha(document.get(field), f"{label}.{field}")
    actual = _sha256(_canonical_legacy_json({key: value for key, value in document.items() if key != field}))
    _require(actual == expected, f"{label}: semantic self-hash mismatch")


def _scan_external_tree(root: Path) -> list[str]:
    observed: list[str] = []
    for current_text, directory_names, file_names in os.walk(root, followlinks=False):
        current = Path(current_text)
        _require(current.is_dir() and not current.is_symlink() and not _is_reparse(current),
                 "external queue contains a linked or reparse directory")
        for name in sorted(directory_names):
            child = current / name
            _require(child.is_dir() and not child.is_symlink() and not _is_reparse(child),
                     "external queue contains a linked or reparse directory")
        for name in sorted(file_names):
            child = current / name
            _require(child.is_file() and not child.is_symlink() and not _is_reparse(child),
                     "external queue contains a non-regular file")
            observed.append(child.relative_to(root).as_posix())
    observed.sort()
    _require(0 < len(observed) <= MAX_EXTERNAL_FILES,
             "external queue file count is outside the bounded contract")
    return observed


def _validate_external_manifest(
    root: Path, *, expected_schema: str, label: str
) -> tuple[dict[str, Any], bytes, dict[str, dict[str, Any]]]:
    manifest_data = _read_external_regular(root, "manifest.json", max_bytes=MAX_JSON_BYTES)
    manifest = _decode_json_object(manifest_data, f"{label}/manifest.json")
    _require(manifest.get("schema") == expected_schema, f"{label}: unsupported manifest schema")
    _semantic_self_hash(manifest, "manifest_semantic_sha256", f"{label}/manifest.json")
    _validate_false_claims(manifest.get("claims"), f"{label}/manifest.json")
    _require(
        manifest.get("published") is True
        and manifest.get("immutable") is True
        and manifest.get("create_once") is True
        and manifest.get("local_candidate_only") is False
        and manifest.get("mutable_queue_state_present") is False,
        f"{label}: source is not a published immutable create-once authority",
    )
    _validate_sha(manifest.get("queue_id"), f"{label}.queue_id")
    declared_raw = manifest.get("files")
    _require(isinstance(declared_raw, list) and 0 < len(declared_raw) <= MAX_EXTERNAL_FILES,
             f"{label}: manifest inventory is not a bounded list")
    declared: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for index, item in enumerate(declared_raw):
        _require(isinstance(item, dict) and set(item) == {"relative_path", "sha256", "byte_count"},
                 f"{label}: inventory record {index} is not closed")
        relative = _relative_path(item.get("relative_path"), f"{label} inventory path")
        _require(relative != "manifest.json" and relative not in declared,
                 f"{label}: inventory path is reserved or repeated: {relative}")
        byte_count = _validate_count(item.get("byte_count"), f"{label}:{relative}.byte_count")
        digest = _validate_sha(item.get("sha256"), f"{label}:{relative}.sha256")
        _require(byte_count <= MAX_EXTERNAL_FILE_BYTES,
                 f"{label}: inventory member exceeds the bounded file limit: {relative}")
        total_bytes += byte_count
        _require(total_bytes <= MAX_EXTERNAL_TREE_BYTES,
                 f"{label}: declared inventory exceeds the bounded tree limit")
        data = _read_external_regular(
            root,
            relative,
            max_bytes=MAX_EXTERNAL_FILE_BYTES,
            allow_empty=byte_count == 0,
        )
        _require(len(data) == byte_count and _sha256(data) == digest,
                 f"{label}: declared inventory binding mismatch: {relative}")
        declared[relative] = {"relative_path": relative, "byte_count": byte_count, "sha256": digest}
    _require(list(declared) == sorted(declared), f"{label}: inventory must be path-sorted")
    observed = _scan_external_tree(root)
    _require(observed == sorted(["manifest.json", *declared]),
             f"{label}: undeclared, missing, or renamed queue member")
    _require(_sha256(_canonical_legacy_json(declared_raw)) == manifest.get("content_tree_sha256"),
             f"{label}: content-tree SHA-256 mismatch")
    return manifest, manifest_data, declared


def _read_declared_json(
    root: Path, declared: Mapping[str, Mapping[str, Any]], relative: str, label: str
) -> dict[str, Any]:
    _require(relative in declared, f"{label}: required JSON is absent from the manifest: {relative}")
    record = declared[relative]
    data = _read_external_regular(root, relative, allow_empty=False)
    _require(len(data) == record["byte_count"] and _sha256(data) == record["sha256"],
             f"{label}: JSON changed after manifest validation: {relative}")
    return _decode_json_object(data, f"{label}/{relative}")


def _read_declared_jsonl(
    root: Path,
    declared: Mapping[str, Mapping[str, Any]],
    relative: str,
    *,
    label: str,
    expected_schema: str,
    required_keys: frozenset[str],
    hash_field: str,
    optional_keys: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    _require(relative in declared, f"{label}: required JSONL is absent from the manifest: {relative}")
    binding = declared[relative]
    data = _read_external_regular(root, relative, allow_empty=False)
    _require(len(data) == binding["byte_count"] and _sha256(data) == binding["sha256"],
             f"{label}: JSONL changed after manifest validation: {relative}")
    _require(data.endswith(b"\n"), f"{label}/{relative}: JSONL must end with one complete record")
    raw_lines = data.splitlines()
    _require(0 < len(raw_lines) <= MAX_EXTERNAL_RECORDS,
             f"{label}/{relative}: record count is outside the bounded contract")
    records: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_lines):
        _require(0 < len(raw) <= MAX_EXTERNAL_RECORD_BYTES,
                 f"{label}/{relative}:{index + 1}: record size is outside the bounded contract")
        record = _decode_json_object(raw, f"{label}/{relative}:{index + 1}")
        keys = frozenset(record)
        _require(required_keys <= keys and keys <= required_keys | optional_keys,
                 f"{label}/{relative}:{index + 1}: record keys are not closed")
        _require(record.get("schema") == expected_schema,
                 f"{label}/{relative}:{index + 1}: record schema mismatch")
        _validate_record_hash(record, hash_field, f"{label}/{relative}:{index + 1}")
        _validate_false_claims(record.get("claims"), f"{label}/{relative}:{index + 1}")
        records.append(record)
    return records


def _require_false_fields(record: Mapping[str, Any], fields: Iterable[str], label: str) -> None:
    _require(all(record.get(field) is False for field in fields),
             f"{label}: positive or missing runtime state is not admissible")


def _require_empty_roster(document: Mapping[str, Any], label: str, semantic_field: str) -> None:
    _semantic_self_hash(document, semantic_field, label)
    _require(document.get("entries") == [], f"{label}: roster must be empty")
    counts = document.get("counts")
    _require(isinstance(counts, dict) and counts and
             all(isinstance(value, int) and not isinstance(value, bool) and value == 0
                 for value in counts.values()),
             f"{label}: every roster count must be integer zero")


def _validate_issuance_contract(document: Mapping[str, Any], label: str) -> None:
    _require(document.get("schema") == ISSUANCE_CONTRACT_SCHEMA,
             f"{label}: issuance contract schema mismatch")
    _require(
        _validate_count(document.get("issued_receipts_at_publication"),
                        f"{label}.issued_receipts_at_publication") == 0
        and _validate_count(document.get("promotion_claims_at_publication"),
                            f"{label}.promotion_claims_at_publication") == 0,
        f"{label}: issuance contract publication counts must remain zero",
    )
    _require(
        document.get("separate_trusted_receipt_allowlist_membership_required") is True
        and document.get("standalone_self_hashed_receipt_accepted") is False,
        f"{label}: issuance contract trust/standalone policy mismatch",
    )
    _require(document.get("acceptance") == ISSUANCE_ACCEPTANCE,
             f"{label}: issuance contract acceptance policy mismatch")


def _validate_construction_queue(root: Path) -> dict[str, Any]:
    label = "construction_v3"
    manifest, manifest_data, declared = _validate_external_manifest(
        root,
        expected_schema="metaclaw.hfss-construction-readback-queue-manifest/3.0",
        label=label,
    )
    queue_id = _validate_sha(manifest.get("queue_id"), f"{label}.queue_id")
    summary = _read_declared_json(root, declared, "summary.json", label)
    _require(summary.get("schema") == "metaclaw.hfss-construction-readback-queue-summary/3.0",
             f"{label}: unsupported summary schema")
    _semantic_self_hash(summary, "summary_semantic_sha256", f"{label}/summary.json")
    _validate_false_claims(summary.get("claims"), f"{label}/summary.json")
    _require(summary.get("queue_id") == queue_id and summary.get("counts") == manifest.get("counts"),
             f"{label}: summary does not bind the manifest queue/counts")
    counts = summary.get("counts")
    _require(isinstance(counts, dict), f"{label}: counts must be an object")

    jobs = _read_declared_jsonl(
        root, declared, "jobs.jsonl", label=label,
        expected_schema="metaclaw.hfss-construction-readback-job/3.0",
        required_keys=CONSTRUCTION_JOB_KEYS, hash_field="record_sha256",
    )
    stages = _read_declared_jsonl(
        root, declared, "held-stages.jsonl", label=label,
        expected_schema="metaclaw.hfss-construction-readback-held-stage/3.0",
        required_keys=CONSTRUCTION_STAGE_KEYS, hash_field="record_sha256",
    )
    routes = _read_declared_jsonl(
        root, declared, "actionable-routes.jsonl", label=label,
        expected_schema="metaclaw.hfss-construction-readback-route/3.0",
        required_keys=CONSTRUCTION_ROUTE_KEYS, hash_field="record_sha256",
    )
    promotions = _read_declared_jsonl(
        root, declared, "promotion-source-roster.jsonl", label=label,
        expected_schema="metaclaw.hfss-construction-readback-promotion-source/3.0",
        required_keys=CONSTRUCTION_PROMOTION_KEYS, hash_field="record_sha256",
    )
    exclusions = _read_declared_jsonl(
        root, declared, "excluded-native.jsonl", label=label,
        expected_schema="metaclaw.hfss-construction-readback-excluded-native/3.0",
        required_keys=CONSTRUCTION_EXCLUSION_KEYS, hash_field="record_sha256",
    )

    receipt_contract = _read_declared_json(root, declared, "receipt-contract.json", label)
    issuance_contract = _read_declared_json(root, declared, "receipt-issuance-contract.json", label)
    future_gate = _read_declared_json(root, declared, "future-simulation-gate.json", label)
    receipt_roster = _read_declared_json(root, declared, "issued-receipt-roster.json", label)
    trusted_roster = _read_declared_json(root, declared, "trusted-receipt-allowlist.json", label)
    _semantic_self_hash(receipt_contract, "contract_sha256", f"{label}/receipt-contract.json")
    _semantic_self_hash(issuance_contract, "contract_sha256", f"{label}/receipt-issuance-contract.json")
    _semantic_self_hash(future_gate, "contract_sha256", f"{label}/future-simulation-gate.json")
    _validate_issuance_contract(issuance_contract, f"{label}/receipt-issuance-contract.json")
    _validate_false_claims(receipt_contract.get("claims_at_publication"), f"{label}/receipt-contract.json")
    _validate_false_claims(future_gate.get("claims_at_publication"), f"{label}/future-simulation-gate.json")
    _require(future_gate.get("admitted") is False and future_gate.get("this_queue_can_admit_simulation") is False,
             f"{label}: future simulation gate is unexpectedly open")
    _require_empty_roster(receipt_roster, f"{label}/issued-receipt-roster.json", "roster_semantic_sha256")
    _require_empty_roster(trusted_roster, f"{label}/trusted-receipt-allowlist.json", "allowlist_semantic_sha256")
    run_receipt_schema_sha256 = declared["run-receipt.schema.json"]["sha256"]

    _require(
        manifest.get("receipt_contract_sha256") == receipt_contract.get("contract_sha256")
        and manifest.get("receipt_issuance_contract_sha256") == issuance_contract.get("contract_sha256")
        and manifest.get("future_simulation_gate_sha256") == future_gate.get("contract_sha256")
        and manifest.get("run_receipt_schema_sha256") == run_receipt_schema_sha256,
        f"{label}: contract hashes do not match the declared files",
    )

    runtime_hold_reason = summary.get("runtime_hold_reason")
    _require(isinstance(runtime_hold_reason, str) and runtime_hold_reason == runtime_hold_reason.strip()
             and bool(runtime_hold_reason), f"{label}: runtime hold reason is invalid")
    stage_names = manifest.get("stage_names")
    _require(isinstance(stage_names, list) and len(stage_names) == len(set(stage_names)) and
             all(isinstance(item, str) and item for item in stage_names),
             f"{label}: stage-name contract is invalid")

    jobs_by_id: dict[str, dict[str, Any]] = {}
    jobs_by_record: dict[str, dict[str, Any]] = {}
    for index, job in enumerate(jobs):
        item_label = f"{label}/jobs.jsonl:{index + 1}"
        job_id = _validate_sha(job.get("job_id"), f"{item_label}.job_id")
        record_sha = _validate_sha(job.get("record_sha256"), f"{item_label}.record_sha256")
        route_id = _validate_sha(job.get("route_id"), f"{item_label}.route_id")
        source_lane = job.get("source_lane")
        operation = job.get("operation")
        expected_operation = {"translation": "native_construction", "native_existing": "nonmutating_native_open"}.get(source_lane)
        _require(expected_operation is not None and operation == expected_operation,
                 f"{item_label}: unsupported source lane/operation pair")
        _require(job.get("queue_id") == queue_id and job.get("state") == "held" and
                 job.get("hold_reason") == runtime_hold_reason,
                 f"{item_label}: job is not held by the declared runtime reason")
        _require_false_fields(job, ("execution_admitted",), item_label)
        _require(_validate_count(job.get("attempt_count"), f"{item_label}.attempt_count") == 0 and
                 _validate_count(job.get("lease_count"), f"{item_label}.lease_count") == 0,
                 f"{item_label}: attempts and leases must remain zero")
        held = job.get("held_stage_ids")
        _require(isinstance(held, list) and len(held) == len(stage_names) and
                 len(set(held)) == len(held) and all(isinstance(item, str) and SHA256_RE.fullmatch(item) for item in held),
                 f"{item_label}: held stage IDs do not cover the stage contract")
        _require(job_id not in jobs_by_id and record_sha not in jobs_by_record,
                 f"{item_label}: repeated job identity")
        jobs_by_id[job_id] = job
        jobs_by_record[record_sha] = job
        _validate_sha(route_id, f"{item_label}.route_id")

    stages_by_id: dict[str, dict[str, Any]] = {}
    stages_by_job: dict[str, list[dict[str, Any]]] = {}
    for index, stage in enumerate(stages):
        item_label = f"{label}/held-stages.jsonl:{index + 1}"
        stage_id = _validate_sha(stage.get("stage_id"), f"{item_label}.stage_id")
        job_id = _validate_sha(stage.get("job_id"), f"{item_label}.job_id")
        _require(stage_id not in stages_by_id and job_id in jobs_by_id,
                 f"{item_label}: repeated stage or unknown job")
        job = jobs_by_id[job_id]
        ordinal = _validate_count(stage.get("stage_ordinal"), f"{item_label}.stage_ordinal")
        _require(ordinal < len(stage_names) and stage.get("stage_name") == stage_names[ordinal],
                 f"{item_label}: stage ordinal/name mismatch")
        expected_stage_operation = (
            job.get("operation")
            if stage_names[ordinal] == "native_construction_or_nonmutating_open"
            else stage_names[ordinal]
        )
        _require(stage.get("queue_id") == queue_id and stage.get("route_id") == job.get("route_id") and
                 stage.get("operation") == expected_stage_operation and stage.get("state") == "held" and
                 stage.get("hold_reason") == runtime_hold_reason,
                 f"{item_label}: held stage does not match its job/runtime hold")
        _require_false_fields(stage, ("execution_admitted",), item_label)
        _require(_validate_count(stage.get("attempt_count"), f"{item_label}.attempt_count") == 0 and
                 _validate_count(stage.get("lease_count"), f"{item_label}.lease_count") == 0,
                 f"{item_label}: attempts and leases must remain zero")
        stages_by_id[stage_id] = stage
        stages_by_job.setdefault(job_id, []).append(stage)
    for job_id, job in jobs_by_id.items():
        attached = sorted(stages_by_job.get(job_id, []), key=lambda item: item["stage_ordinal"])
        _require([item["stage_id"] for item in attached] == job["held_stage_ids"],
                 f"{label}: job held-stage join mismatch: {job_id}")

    routes_by_id: dict[str, dict[str, Any]] = {}
    routes_by_record: dict[str, dict[str, Any]] = {}
    route_ordinals: list[int] = []
    for index, route in enumerate(routes):
        item_label = f"{label}/actionable-routes.jsonl:{index + 1}"
        route_id = _validate_sha(route.get("route_id"), f"{item_label}.route_id")
        record_sha = _validate_sha(route.get("record_sha256"), f"{item_label}.record_sha256")
        job_id = _validate_sha(route.get("job_id"), f"{item_label}.job_id")
        _require(route_id not in routes_by_id and record_sha not in routes_by_record and job_id in jobs_by_id,
                 f"{item_label}: repeated route or unknown job")
        job = jobs_by_id[job_id]
        _require(route.get("queue_id") == queue_id and route.get("state") == "held" and
                 route.get("hold_reason") == runtime_hold_reason and route.get("route_id") == job.get("route_id") and
                 route.get("source_lane") == job.get("source_lane") and route.get("operation") == job.get("operation") and
                 route.get("held_stage_ids") == job.get("held_stage_ids") and
                 route.get("future_initial_route") == job.get("future_initial_route"),
                 f"{item_label}: route/job binding mismatch")
        _require(
            route.get("receipt_contract_sha256") == receipt_contract.get("contract_sha256")
            and route.get("receipt_issuance_contract_sha256") == issuance_contract.get("contract_sha256")
            and route.get("future_simulation_gate_sha256") == future_gate.get("contract_sha256")
            and route.get("run_receipt_schema_sha256") == run_receipt_schema_sha256,
            f"{item_label}: route contract hash binding mismatch",
        )
        _require_false_fields(route, ("execution_admitted",), item_label)
        route_ordinals.append(_validate_count(route.get("queue_ordinal"), f"{item_label}.queue_ordinal"))
        routes_by_id[route_id] = route
        routes_by_record[record_sha] = route
    _require(sorted(route_ordinals) == list(range(len(routes))),
             f"{label}: route ordinals are not complete and contiguous")

    promotions_by_record: dict[str, dict[str, Any]] = {}
    promotions_by_job: dict[str, dict[str, Any]] = {}
    for index, promotion in enumerate(promotions):
        item_label = f"{label}/promotion-source-roster.jsonl:{index + 1}"
        record_sha = _validate_sha(promotion.get("record_sha256"), f"{item_label}.record_sha256")
        job_id = _validate_sha(promotion.get("job_id"), f"{item_label}.job_id")
        route_id = _validate_sha(promotion.get("route_id"), f"{item_label}.route_id")
        _require(record_sha not in promotions_by_record and job_id not in promotions_by_job and
                 job_id in jobs_by_id and route_id in routes_by_id,
                 f"{item_label}: repeated promotion source or unknown job/route")
        job, route = jobs_by_id[job_id], routes_by_id[route_id]
        _require(promotion.get("queue_id") == queue_id and promotion.get("route_record_sha256") == route.get("record_sha256") and
                 promotion.get("source_lane") == job.get("source_lane") and promotion.get("operation") == job.get("operation") and
                 promotion.get("held_stage_ids") == job.get("held_stage_ids"),
                 f"{item_label}: promotion source binding mismatch")
        _require(
            promotion.get("issuance_contract_sha256") == issuance_contract.get("contract_sha256")
            and promotion.get("receipt_contract_sha256") == receipt_contract.get("contract_sha256")
            and promotion.get("run_receipt_schema_sha256") == run_receipt_schema_sha256,
            f"{item_label}: promotion contract hash binding mismatch",
        )
        _require_false_fields(
            promotion,
            ("issued_receipt_present", "promotable_at_publication", "simulation_v3_accepts_this_queue_at_publication", "standalone_receipt_accepted"),
            item_label,
        )
        _require(promotion.get("trusted_allowlist_membership_required") is True,
                 f"{item_label}: trusted authority membership must remain required")
        promotions_by_record[record_sha] = promotion
        promotions_by_job[job_id] = promotion

    exclusions_by_record: dict[str, dict[str, Any]] = {}
    exclusions_by_route: dict[str, dict[str, Any]] = {}
    for index, exclusion in enumerate(exclusions):
        item_label = f"{label}/excluded-native.jsonl:{index + 1}"
        record_sha = _validate_sha(exclusion.get("record_sha256"), f"{item_label}.record_sha256")
        route_id = _validate_sha(exclusion.get("route_id"), f"{item_label}.route_id")
        _require(record_sha not in exclusions_by_record and route_id not in exclusions_by_route,
                 f"{item_label}: repeated exclusion identity")
        _require(exclusion.get("queue_id") == queue_id and exclusion.get("exclusion_lane") in
                 {"companion_held", "corrupt_human_held", "forward_version_held"},
                 f"{item_label}: exclusion queue/lane mismatch")
        reason = exclusion.get("hold_reason")
        _require(isinstance(reason, str) and reason == reason.strip() and bool(reason),
                 f"{item_label}: exclusion hold reason is invalid")
        _require_false_fields(
            exclusion,
            ("corrupt_candidate_source_equivalence_asserted", "job_created", "open_job_created", "readback_job_created", "staging_job_created"),
            item_label,
        )
        _require(exclusion.get("stage_ids") == [], f"{item_label}: excluded route cannot have stages")
        exclusions_by_record[record_sha] = exclusion
        exclusions_by_route[route_id] = exclusion

    derived_counts = {
        "actionable_routes": len(routes),
        "jobs": len(jobs),
        "held_stages": len(stages),
        "translation_actionable": sum(job["source_lane"] == "translation" for job in jobs),
        "native_actionable": sum(job["source_lane"] == "native_existing" for job in jobs),
        "native_excluded": len(exclusions),
        "native_companion_held": sum(item["exclusion_lane"] == "companion_held" for item in exclusions),
        "native_corrupt_human_held": sum(item["exclusion_lane"] == "corrupt_human_held" for item in exclusions),
        "native_forward_version_held": sum(item["exclusion_lane"] == "forward_version_held" for item in exclusions),
        "future_initial_routes": sum(item.get("future_initial_route") is True for item in jobs),
        "attempts": sum(int(item["attempt_count"]) for item in jobs),
        "leases": sum(int(item["lease_count"]) for item in jobs),
        "issued_receipts": 0,
        "promotable_receipts": 0,
        "trusted_receipt_authorities": 0,
        "aedt_materialized": 0,
        "authenticated_native_readbacks": 0,
        "execution_admissions": 0,
        "field_bundles_validated": 0,
        "ready_to_simulate": 0,
        "solver_verified": 0,
    }
    for key, value in derived_counts.items():
        _require(counts.get(key) == value, f"{label}: summary count mismatch for {key}")
    _require(len(jobs_by_id) == len(routes_by_id) == len(promotions_by_job) and
             set(jobs_by_id) == set(promotions_by_job),
             f"{label}: job/route/promotion coverage is incomplete")

    exclusion_reason_counts = dict(sorted(Counter(item["hold_reason"] for item in exclusions).items()))
    return {
        "root_label": root.name,
        "manifest_schema": manifest["schema"],
        "manifest_sha256": _sha256(manifest_data),
        "manifest_semantic_sha256": manifest["manifest_semantic_sha256"],
        "content_tree_sha256": manifest["content_tree_sha256"],
        "queue_id": queue_id,
        "counts": dict(sorted(counts.items())),
        "runtime_hold_reason": runtime_hold_reason,
        "exclusion_hold_reason_counts": exclusion_reason_counts,
        "inventory": [declared[path] for path in sorted(declared)],
        "_jobs_by_id": jobs_by_id,
        "_routes_by_record": routes_by_record,
        "_promotions_by_record": promotions_by_record,
        "_exclusions_by_record": exclusions_by_record,
        "_contract_hashes": {
            "receipt_contract_sha256": receipt_contract["contract_sha256"],
            "receipt_issuance_contract_sha256": issuance_contract["contract_sha256"],
            "future_simulation_gate_sha256": future_gate["contract_sha256"],
            "run_receipt_schema_sha256": run_receipt_schema_sha256,
        },
    }


def _validate_simulation_queue(root: Path, construction: Mapping[str, Any]) -> dict[str, Any]:
    label = "simulation_v4"
    manifest, manifest_data, declared = _validate_external_manifest(
        root,
        expected_schema="metaclaw.hfss-separate-simulation-queue-manifest/4.0",
        label=label,
    )
    queue_id = _validate_sha(manifest.get("queue_id"), f"{label}.queue_id")
    summary = _read_declared_json(root, declared, "summary.json", label)
    _require(summary.get("schema") == "metaclaw.hfss-separate-simulation-queue-summary/4.0",
             f"{label}: unsupported summary schema")
    _semantic_self_hash(summary, "summary_semantic_sha256", f"{label}/summary.json")
    _validate_false_claims(summary.get("claims"), f"{label}/summary.json")
    _require(summary.get("queue_id") == queue_id and summary.get("counts") == manifest.get("counts"),
             f"{label}: summary does not bind the manifest queue/counts")
    counts = summary.get("counts")
    _require(isinstance(counts, dict), f"{label}: counts must be an object")
    published_construction = manifest.get("published_construction_v3")
    _require(isinstance(published_construction, dict), f"{label}: construction-v3 binding is absent")
    construction_bindings = {
        "manifest_sha256": construction["manifest_sha256"],
        "manifest_semantic_sha256": construction["manifest_semantic_sha256"],
        "content_tree_sha256": construction["content_tree_sha256"],
        "queue_id": construction["queue_id"],
    }
    _require(all(published_construction.get(key) == value for key, value in construction_bindings.items()) and
             published_construction.get("issued_receipts") == 0 and
             published_construction.get("trusted_receipt_authorities") == 0,
             f"{label}: published construction-v3 binding mismatch")
    _require(summary.get("construction_queue_id") == construction["queue_id"],
             f"{label}: summary construction queue ID mismatch")

    candidates = _read_declared_jsonl(
        root, declared, "candidates.jsonl", label=label,
        expected_schema="metaclaw.hfss-simulation-candidate/1.0",
        required_keys=CANDIDATE_KEYS, optional_keys=frozenset({"v11_planner_global_ordinal"}),
        hash_field="candidate_record_sha256",
    )
    bindings = _read_declared_jsonl(
        root, declared, "construction-promotion-sources.jsonl", label=label,
        expected_schema="metaclaw.hfss-simulation-construction-source-binding/4.0",
        required_keys=PROMOTION_BINDING_KEYS, hash_field="binding_record_sha256",
    )
    nonactionable = _read_declared_jsonl(
        root, declared, "nonactionable-candidates.jsonl", label=label,
        expected_schema="metaclaw.hfss-simulation-nonactionable-candidate/4.0",
        required_keys=NONACTIONABLE_KEYS, hash_field="record_sha256",
    )

    candidates_by_ordinal: dict[int, dict[str, Any]] = {}
    route_ids: set[str] = set()
    for index, candidate in enumerate(candidates):
        item_label = f"{label}/candidates.jsonl:{index + 1}"
        ordinal = _validate_count(candidate.get("global_ordinal"), f"{item_label}.global_ordinal")
        route_id = _validate_sha(candidate.get("route_id"), f"{item_label}.route_id")
        _validate_sha(candidate.get("candidate_record_sha256"), f"{item_label}.candidate_record_sha256")
        _validate_sha(candidate.get("planner_record_sha256"), f"{item_label}.planner_record_sha256")
        _validate_sha(candidate.get("source_identity"), f"{item_label}.source_identity")
        _require(ordinal not in candidates_by_ordinal and route_id not in route_ids,
                 f"{item_label}: repeated candidate ordinal or route")
        lane = candidate.get("lane")
        _require(lane in {"translation", "native_aedt", "legacy_hfss"},
                 f"{item_label}: unsupported candidate lane")
        _require(candidate.get("candidate_state") in
                 {"awaiting_independent_promotion_receipt", "awaiting_construction_readback_source_receipt"},
                 f"{item_label}: unsupported candidate state")
        _require_false_fields(
            candidate,
            ("route_replacement_required", "simulation_admitted", "simulation_job_seeded", "solve_eligible_at_seed"),
            item_label,
        )
        if "v11_planner_global_ordinal" in candidate:
            _validate_count(candidate["v11_planner_global_ordinal"], f"{item_label}.v11_planner_global_ordinal")
        package_id = candidate.get("package_id")
        if lane == "translation":
            _validate_sha(package_id, f"{item_label}.package_id")
        else:
            _require(package_id is None, f"{item_label}: non-translation package_id must be null")
        _require(candidate.get("replacement_package_id") is None,
                 f"{item_label}: replacement package is outside the admitted v4 contract")
        candidates_by_ordinal[ordinal] = candidate
        route_ids.add(route_id)
    _require(sorted(candidates_by_ordinal) == list(range(len(candidates))),
             f"{label}: candidate ordinals are not complete and contiguous")

    construction_jobs = construction["_jobs_by_id"]
    construction_routes = construction["_routes_by_record"]
    construction_promotions = construction["_promotions_by_record"]
    construction_exclusions = construction["_exclusions_by_record"]
    bindings_by_ordinal: dict[int, dict[str, Any]] = {}
    for index, binding in enumerate(bindings):
        item_label = f"{label}/construction-promotion-sources.jsonl:{index + 1}"
        ordinal = _validate_count(binding.get("candidate_global_ordinal"), f"{item_label}.candidate_global_ordinal")
        _require(ordinal in candidates_by_ordinal and ordinal not in bindings_by_ordinal,
                 f"{item_label}: unknown or repeated candidate ordinal")
        candidate = candidates_by_ordinal[ordinal]
        _require(binding.get("simulation_queue_id") == queue_id and
                 binding.get("construction_queue_id") == construction["queue_id"] and
                 binding.get("construction_authority_manifest_sha256") == construction["manifest_sha256"] and
                 binding.get("construction_authority_manifest_semantic_sha256") == construction["manifest_semantic_sha256"],
                 f"{item_label}: queue/authority binding mismatch")
        _require(binding.get("candidate_lane") == candidate.get("lane") and
                 binding.get("candidate_record_sha256") == candidate.get("candidate_record_sha256") and
                 binding.get("candidate_route_id") == candidate.get("route_id"),
                 f"{item_label}: candidate binding mismatch")
        job_id = _validate_sha(binding.get("construction_job_id"), f"{item_label}.construction_job_id")
        route_record_sha = _validate_sha(binding.get("construction_route_record_sha256"),
                                         f"{item_label}.construction_route_record_sha256")
        promotion_record_sha = _validate_sha(binding.get("construction_promotion_source_record_sha256"),
                                             f"{item_label}.construction_promotion_source_record_sha256")
        _require(job_id in construction_jobs and route_record_sha in construction_routes and
                 promotion_record_sha in construction_promotions,
                 f"{item_label}: referenced construction record is absent")
        job = construction_jobs[job_id]
        route = construction_routes[route_record_sha]
        promotion = construction_promotions[promotion_record_sha]
        expected_source_lane = {"translation": "translation", "native_aedt": "native_existing"}.get(candidate["lane"])
        _require(expected_source_lane is not None and job.get("source_lane") == expected_source_lane and
                 binding.get("construction_job_record_sha256") == job.get("record_sha256") and
                 route.get("job_id") == job_id and route.get("route_id") == candidate.get("route_id") and
                 promotion.get("job_id") == job_id and promotion.get("route_id") == candidate.get("route_id"),
                 f"{item_label}: construction job/route/promotion join mismatch")
        _require(binding.get("construction_receipt_contract_sha256") ==
                 construction["_contract_hashes"]["receipt_contract_sha256"] and
                 binding.get("construction_run_receipt_schema_sha256") ==
                 construction["_contract_hashes"]["run_receipt_schema_sha256"],
                 f"{item_label}: construction contract binding mismatch")
        _require_false_fields(
            binding,
            ("issued_receipt_present", "promotable_at_publication", "simulation_admitted",
             "simulation_job_created", "simulation_stage_created", "trusted_receipt_authority_present"),
            item_label,
        )
        bindings_by_ordinal[ordinal] = binding

    nonactionable_by_ordinal: dict[int, dict[str, Any]] = {}
    for index, item in enumerate(nonactionable):
        item_label = f"{label}/nonactionable-candidates.jsonl:{index + 1}"
        ordinal = _validate_count(item.get("candidate_global_ordinal"), f"{item_label}.candidate_global_ordinal")
        _require(ordinal in candidates_by_ordinal and ordinal not in nonactionable_by_ordinal,
                 f"{item_label}: unknown or repeated candidate ordinal")
        candidate = candidates_by_ordinal[ordinal]
        _require(item.get("simulation_queue_id") == queue_id and
                 item.get("candidate_lane") == candidate.get("lane") and
                 item.get("candidate_record_sha256") == candidate.get("candidate_record_sha256") and
                 item.get("candidate_route_id") == candidate.get("route_id") and
                 item.get("simulation_stage_ids") == [],
                 f"{item_label}: candidate/nonactionable binding mismatch")
        _require_false_fields(item, ("simulation_admitted", "simulation_job_created"), item_label)
        reason = item.get("reason")
        if candidate["lane"] == "legacy_hfss":
            _require(reason == "legacy_hfss_requires_separate_authenticated_conversion_and_readback_authority" and
                     item.get("construction_excluded_record_sha256") is None,
                     f"{item_label}: legacy hold contract mismatch")
        elif candidate["lane"] == "native_aedt":
            excluded_sha = _validate_sha(item.get("construction_excluded_record_sha256"),
                                         f"{item_label}.construction_excluded_record_sha256")
            _require(reason == "published_construction_v3_native_exclusion" and
                     excluded_sha in construction_exclusions and
                     construction_exclusions[excluded_sha].get("route_id") == candidate.get("route_id"),
                     f"{item_label}: native exclusion binding mismatch")
        else:
            raise HfssCatalogPlanError(f"{item_label}: translation candidate cannot be nonactionable")
        nonactionable_by_ordinal[ordinal] = item

    actionable_ordinals = set(bindings_by_ordinal)
    held_ordinals = set(nonactionable_by_ordinal)
    _require(not actionable_ordinals & held_ordinals and
             actionable_ordinals | held_ordinals == set(candidates_by_ordinal),
             f"{label}: actionable/nonactionable partition is incomplete or overlapping")

    issued = _read_declared_json(root, declared, "issued-construction-readback-receipts.json", label)
    trusted = _read_declared_json(root, declared, "trusted-construction-receipt-authorities.json", label)
    _require_empty_roster(issued, f"{label}/issued-construction-readback-receipts.json", "roster_semantic_sha256")
    _require_empty_roster(trusted, f"{label}/trusted-construction-receipt-authorities.json", "roster_semantic_sha256")
    for relative in ("simulation-admissions.jsonl", "simulation-jobs.jsonl", "simulation-stages.jsonl"):
        _require(relative in declared and declared[relative]["byte_count"] == 0 and
                 declared[relative]["sha256"] == _sha256(b""),
                 f"{label}: mutable simulation roster must be declared empty: {relative}")
        _require(_read_external_regular(root, relative, allow_empty=True) == b"",
                 f"{label}: mutable simulation roster is not empty: {relative}")

    lane_counts = dict(sorted(Counter(item["lane"] for item in candidates).items()))
    binding_lane_counts = Counter(item["candidate_lane"] for item in bindings)
    nonactionable_lane_counts = Counter(item["candidate_lane"] for item in nonactionable)
    derived_counts = {
        "all_candidates": len(candidates),
        "construction_sources": len(bindings),
        "translation_candidates": lane_counts.get("translation", 0),
        "native_candidates": lane_counts.get("native_aedt", 0),
        "legacy_candidates": lane_counts.get("legacy_hfss", 0),
        "translation_construction_sources": binding_lane_counts.get("translation", 0),
        "native_construction_sources": binding_lane_counts.get("native_aedt", 0),
        "held_native_candidates": nonactionable_lane_counts.get("native_aedt", 0),
        "legacy_nonactionable_candidates": nonactionable_lane_counts.get("legacy_hfss", 0),
        "nonactionable_candidates": len(nonactionable),
        "issued_construction_success_receipts": 0,
        "promotable_construction_receipts": 0,
        "trusted_construction_receipt_authorities": 0,
        "simulation_admissions": 0,
        "simulation_jobs": 0,
        "simulation_stages": 0,
    }
    for key, value in derived_counts.items():
        _require(counts.get(key) == value, f"{label}: summary count mismatch for {key}")
    _require(construction["counts"]["jobs"] == len(bindings),
             f"{label}: construction-v3 job coverage does not match actionable candidates")

    candidate_plans: list[dict[str, Any]] = []
    held_reason_counter: Counter[tuple[str, str]] = Counter()
    for ordinal in range(len(candidates)):
        candidate = candidates_by_ordinal[ordinal]
        holds: list[dict[str, str]] = []
        if ordinal in bindings_by_ordinal:
            binding = bindings_by_ordinal[ordinal]
            job = construction_jobs[binding["construction_job_id"]]
            route_id = (
                "published_translation_construction_job"
                if candidate["lane"] == "translation"
                else "published_native_nonmutating_open_job"
            )
            holds.append({"source": "construction_v3_job", "reason": job["hold_reason"]})
            construction_job_id: str | None = job["job_id"]
            plan_state = "published_job_held_no_receipt"
        else:
            nonaction = nonactionable_by_ordinal[ordinal]
            holds.append({"source": "simulation_v4_nonactionable", "reason": nonaction["reason"]})
            if candidate["lane"] == "native_aedt":
                exclusion = construction_exclusions[nonaction["construction_excluded_record_sha256"]]
                holds.append({"source": "construction_v3_exclusion", "reason": exclusion["hold_reason"]})
                route_id = "held_native_no_safe_automation"
            else:
                route_id = "legacy_hfss_conversion_authority_required"
            construction_job_id = None
            plan_state = "nonactionable_hold"
        for hold in holds:
            held_reason_counter[(hold["source"], hold["reason"])] += 1
        candidate_plans.append({
            "global_ordinal": ordinal,
            "lane": candidate["lane"],
            "source_identity": candidate["source_identity"],
            "candidate_record_sha256": candidate["candidate_record_sha256"],
            "candidate_route_id": candidate["route_id"],
            "candidate_state": candidate["candidate_state"],
            "route_id": route_id,
            "plan_state": plan_state,
            "construction_job_id": construction_job_id,
            "held_reasons": holds,
        })

    held_reason_counts = [
        {"source": source, "reason": reason, "count": count}
        for (source, reason), count in sorted(held_reason_counter.items())
    ]
    return {
        "root_label": root.name,
        "manifest_schema": manifest["schema"],
        "manifest_sha256": _sha256(manifest_data),
        "manifest_semantic_sha256": manifest["manifest_semantic_sha256"],
        "content_tree_sha256": manifest["content_tree_sha256"],
        "queue_id": queue_id,
        "counts": dict(sorted(counts.items())),
        "inventory": [declared[path] for path in sorted(declared)],
        "lane_counts": lane_counts,
        "candidate_state_counts": dict(sorted(Counter(item["candidate_state"] for item in candidates).items())),
        "route_counts": dict(sorted(Counter(item["route_id"] for item in candidate_plans).items())),
        "held_reason_counts": held_reason_counts,
        "candidate_plans": candidate_plans,
    }


def audit_external_queues(simulation_queue_root: Path, construction_queue_root: Path) -> dict[str, Any]:
    """Validate two immutable queue authorities and return a path-sanitized backlog."""

    simulation_root = _external_root(simulation_queue_root, "simulation queue root")
    construction_root = _external_root(construction_queue_root, "construction queue root")
    _require(simulation_root != construction_root, "simulation and construction queue roots must be distinct")
    construction = _validate_construction_queue(construction_root)
    simulation = _validate_simulation_queue(simulation_root, construction)
    # Detect an authority swap after all cross-queue joins have been checked.
    _require(
        _sha256(_read_external_regular(simulation_root, "manifest.json", max_bytes=MAX_JSON_BYTES))
        == simulation["manifest_sha256"]
        and _sha256(_read_external_regular(construction_root, "manifest.json", max_bytes=MAX_JSON_BYTES))
        == construction["manifest_sha256"],
        "external queue manifest changed during audit",
    )
    public_construction = {key: value for key, value in construction.items() if not key.startswith("_")}
    candidate_plans = simulation.pop("candidate_plans")
    public_simulation = dict(simulation)
    body: dict[str, Any] = {
        "schema": EXTERNAL_SNAPSHOT_SCHEMA,
        "binding_encoding": OWNED_BINDING_ENCODING,
        "schema_document": "scripts/hfss-catalog-aedt-plan.schema.yaml",
        "source_authorities": {
            "simulation_v4": public_simulation,
            "construction_v3": public_construction,
        },
        "routes": list(EXTERNAL_QUEUE_ROUTES),
        "candidates": candidate_plans,
        "summary": {
            "candidate_count": len(candidate_plans),
            "lane_counts": public_simulation["lane_counts"],
            "route_counts": public_simulation["route_counts"],
            "candidate_state_counts": public_simulation["candidate_state_counts"],
            "held_reason_counts": public_simulation["held_reason_counts"],
            "construction_job_count": public_construction["counts"]["jobs"],
            "construction_issued_receipt_count": public_construction["counts"]["issued_receipts"],
            "all_candidates_classified": True,
            "absolute_source_paths_retained": False,
            "aedt_files_mutated": False,
            "aedt_launched": False,
            "license_queried": False,
        },
        "claim_boundaries": {
            "published_queue_binding_is_native_materialization": False,
            "existing_native_identity_is_authenticated_openability": False,
            "held_construction_job_is_execution_or_completion": False,
            "static_compatibility_is_solver_or_convergence_evidence": False,
            "scientific_result_validation_performed": False,
        },
    }
    return {**body, "snapshot_sha256": _sha256(_canonical_yaml(body))}


def _contains_absolute_source_path(value: object) -> bool:
    if isinstance(value, str):
        return bool(
            re.search(r"[A-Za-z]:[\\/]", value)
            or value.startswith(("/", "\\\\"))
            or re.search(r"\s/(?:[^/\s]|$)", value)
            or "\\\\" in value
        )
    if isinstance(value, list):
        return any(_contains_absolute_source_path(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_absolute_source_path(item) for item in value.values())
    return False


def _validate_snapshot_authority(authority: object, *, construction: bool) -> dict[str, Any]:
    _require(isinstance(authority, dict), "external snapshot authority must be an object")
    assert isinstance(authority, dict)
    common = {
        "root_label", "manifest_schema", "manifest_sha256", "manifest_semantic_sha256",
        "content_tree_sha256", "queue_id", "counts", "inventory",
    }
    specific = (
        {"runtime_hold_reason", "exclusion_hold_reason_counts"}
        if construction
        else {"lane_counts", "candidate_state_counts", "route_counts", "held_reason_counts"}
    )
    _require(set(authority) == common | specific, "external snapshot authority keys are not closed")
    root_label = authority.get("root_label")
    _require(isinstance(root_label, str) and root_label == Path(root_label).name and
             root_label not in {"", ".", ".."} and "/" not in root_label and "\\" not in root_label,
             "external snapshot root label is invalid")
    for key in ("manifest_sha256", "manifest_semantic_sha256", "content_tree_sha256", "queue_id"):
        _validate_sha(authority.get(key), f"external snapshot authority.{key}")
    _require(isinstance(authority.get("manifest_schema"), str) and
             isinstance(authority.get("counts"), dict), "external snapshot authority schema/counts are invalid")
    counts = authority["counts"]
    _require(all(isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool) and value >= 0
                 for key, value in counts.items()), "external snapshot authority counts are invalid")
    inventory = authority.get("inventory")
    _require(isinstance(inventory, list) and 0 < len(inventory) <= MAX_EXTERNAL_FILES,
             "external snapshot authority inventory is not bounded")
    previous = ""
    for item in inventory:
        _require(isinstance(item, dict) and set(item) == {"relative_path", "byte_count", "sha256"},
                 "external snapshot inventory record is not closed")
        relative = _relative_path(item.get("relative_path"), "external snapshot inventory path")
        _require(relative > previous, "external snapshot inventory is not uniquely path-sorted")
        previous = relative
        _validate_count(item.get("byte_count"), "external snapshot inventory byte_count")
        _validate_sha(item.get("sha256"), "external snapshot inventory sha256")
    if construction:
        reason = authority.get("runtime_hold_reason")
        _require(isinstance(reason, str) and reason == reason.strip() and bool(reason),
                 "external construction runtime hold reason is invalid")
        reason_counts = authority.get("exclusion_hold_reason_counts")
        _require(isinstance(reason_counts, dict) and
                 all(isinstance(key, str) and key and isinstance(value, int) and not isinstance(value, bool) and value > 0
                     for key, value in reason_counts.items()),
                 "external construction exclusion reason counts are invalid")
    else:
        for key in ("lane_counts", "candidate_state_counts", "route_counts"):
            value = authority.get(key)
            _require(isinstance(value, dict) and
                     all(isinstance(item_key, str) and item_key and isinstance(count, int) and
                         not isinstance(count, bool) and count > 0 for item_key, count in value.items()),
                     f"external simulation {key} is invalid")
        _require(isinstance(authority.get("held_reason_counts"), list),
                 "external simulation held reason counts are invalid")
    return authority


def validate_external_snapshot(snapshot: Mapping[str, Any], *, allow_legacy: bool = False) -> None:
    """Validate the closed, sanitized form used for deterministic offline checks."""

    top_keys = {"schema", "schema_document", "source_authorities", "routes", "candidates", "summary", "claim_boundaries", "snapshot_sha256"}
    legacy = allow_legacy and snapshot.get("schema") == "metaclaw.hfss-catalog-external-queue-snapshot/1.0"
    if not legacy:
        top_keys.add("binding_encoding")
    expected_schema = "metaclaw.hfss-catalog-external-queue-snapshot/1.0" if legacy else EXTERNAL_SNAPSHOT_SCHEMA
    expected_document = "scripts/hfss-catalog-aedt-plan.schema.json" if legacy else "scripts/hfss-catalog-aedt-plan.schema.yaml"
    _require(set(snapshot) == top_keys and snapshot.get("schema") == expected_schema and
             snapshot.get("schema_document") == expected_document and
             (legacy or snapshot.get("binding_encoding") == OWNED_BINDING_ENCODING),
             "external snapshot root is not closed or has an unsupported schema")
    expected_hash = _validate_sha(snapshot.get("snapshot_sha256"), "external snapshot.snapshot_sha256")
    body = {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
    _require(_sha256((_canonical_legacy_json if legacy else _canonical_yaml)(body)) == expected_hash, "external snapshot semantic binding mismatch")
    _require(not _contains_absolute_source_path(snapshot),
             "external snapshot retained a machine-local absolute path")
    authorities = snapshot.get("source_authorities")
    _require(isinstance(authorities, dict) and set(authorities) == {"simulation_v4", "construction_v3"},
             "external snapshot authorities are not closed")
    simulation = _validate_snapshot_authority(authorities["simulation_v4"], construction=False)
    construction = _validate_snapshot_authority(authorities["construction_v3"], construction=True)
    _require(snapshot.get("routes") == list(EXTERNAL_QUEUE_ROUTES),
             "external snapshot route catalog differs from the reviewed contract")

    candidates = snapshot.get("candidates")
    _require(isinstance(candidates, list) and 0 < len(candidates) <= MAX_EXTERNAL_RECORDS,
             "external snapshot candidate list is not bounded")
    candidate_keys = {
        "global_ordinal", "lane", "source_identity", "candidate_record_sha256",
        "candidate_route_id", "candidate_state", "route_id", "plan_state",
        "construction_job_id", "held_reasons",
    }
    lane_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    state_counts: Counter[str] = Counter()
    reason_counts: Counter[tuple[str, str]] = Counter()
    route_by_lane_state = {
        ("translation", "published_job_held_no_receipt"): "published_translation_construction_job",
        ("native_aedt", "published_job_held_no_receipt"): "published_native_nonmutating_open_job",
        ("native_aedt", "nonactionable_hold"): "held_native_no_safe_automation",
        ("legacy_hfss", "nonactionable_hold"): "legacy_hfss_conversion_authority_required",
    }
    for index, candidate in enumerate(candidates):
        label = f"external snapshot candidate {index}"
        _require(isinstance(candidate, dict) and set(candidate) == candidate_keys,
                 f"{label}: keys are not closed")
        _require(candidate.get("global_ordinal") == index, f"{label}: ordinal mismatch")
        lane, plan_state = candidate.get("lane"), candidate.get("plan_state")
        _require((lane, plan_state) in route_by_lane_state and
                 candidate.get("route_id") == route_by_lane_state[(lane, plan_state)],
                 f"{label}: lane/state/route mismatch")
        for key in ("source_identity", "candidate_record_sha256", "candidate_route_id"):
            _validate_sha(candidate.get(key), f"{label}.{key}")
        candidate_state = candidate.get("candidate_state")
        _require(candidate_state in
                 {"awaiting_independent_promotion_receipt", "awaiting_construction_readback_source_receipt"},
                 f"{label}: candidate state is invalid")
        job_id = candidate.get("construction_job_id")
        if plan_state == "published_job_held_no_receipt":
            _validate_sha(job_id, f"{label}.construction_job_id")
        else:
            _require(job_id is None, f"{label}: nonactionable candidate cannot bind a job")
        holds = candidate.get("held_reasons")
        _require(isinstance(holds, list) and 1 <= len(holds) <= 2,
                 f"{label}: held reasons are not bounded")
        observed_sources: set[str] = set()
        for hold in holds:
            _require(isinstance(hold, dict) and set(hold) == {"source", "reason"},
                     f"{label}: held reason is not closed")
            source, reason = hold.get("source"), hold.get("reason")
            _require(isinstance(source, str) and source in
                     {"construction_v3_job", "construction_v3_exclusion", "simulation_v4_nonactionable"}
                     and source not in observed_sources and isinstance(reason, str) and reason == reason.strip() and bool(reason),
                     f"{label}: held reason source/value is invalid")
            observed_sources.add(source)
            reason_counts[(source, reason)] += 1
        if plan_state == "published_job_held_no_receipt":
            _require(holds == [{"source": "construction_v3_job", "reason": construction["runtime_hold_reason"]}],
                     f"{label}: actionable job hold differs from construction authority")
        elif lane == "native_aedt":
            _require(observed_sources == {"simulation_v4_nonactionable", "construction_v3_exclusion"},
                     f"{label}: native exclusion must preserve both authority reasons")
        else:
            _require(observed_sources == {"simulation_v4_nonactionable"},
                     f"{label}: legacy hold source mismatch")
        lane_counts[str(lane)] += 1
        route_counts[str(candidate["route_id"])] += 1
        state_counts[str(candidate_state)] += 1

    summary = snapshot.get("summary")
    summary_keys = {
        "candidate_count", "lane_counts", "route_counts", "candidate_state_counts",
        "held_reason_counts", "construction_job_count", "construction_issued_receipt_count",
        "all_candidates_classified", "absolute_source_paths_retained", "aedt_files_mutated",
        "aedt_launched", "license_queried",
    }
    _require(isinstance(summary, dict) and set(summary) == summary_keys,
             "external snapshot summary is not closed")
    expected_reason_counts = [
        {"source": source, "reason": reason, "count": count}
        for (source, reason), count in sorted(reason_counts.items())
    ]
    _require(
        summary["candidate_count"] == len(candidates)
        and summary["lane_counts"] == dict(sorted(lane_counts.items()))
        and summary["route_counts"] == dict(sorted(route_counts.items()))
        and summary["candidate_state_counts"] == dict(sorted(state_counts.items()))
        and summary["held_reason_counts"] == expected_reason_counts
        and summary["lane_counts"] == simulation["lane_counts"]
        and summary["route_counts"] == simulation["route_counts"]
        and summary["candidate_state_counts"] == simulation["candidate_state_counts"]
        and summary["held_reason_counts"] == simulation["held_reason_counts"]
        and summary["construction_job_count"] == construction["counts"].get("jobs")
        and summary["construction_issued_receipt_count"] == construction["counts"].get("issued_receipts"),
        "external snapshot summary does not match its candidate/authority facts",
    )
    _require(summary["candidate_count"] == simulation["counts"].get("all_candidates") and
             summary["lane_counts"].get("translation", 0) == simulation["counts"].get("translation_candidates") and
             summary["lane_counts"].get("native_aedt", 0) == simulation["counts"].get("native_candidates") and
             summary["lane_counts"].get("legacy_hfss", 0) == simulation["counts"].get("legacy_candidates"),
             "external snapshot lane counts do not match the source summary")
    _require(
        summary["all_candidates_classified"] is True
        and all(summary[key] is False for key in
                ("absolute_source_paths_retained", "aedt_files_mutated", "aedt_launched", "license_queried")),
        "external snapshot summary contains a positive mutation/runtime claim",
    )
    boundaries = snapshot.get("claim_boundaries")
    _require(isinstance(boundaries, dict) and set(boundaries) == {
        "published_queue_binding_is_native_materialization",
        "existing_native_identity_is_authenticated_openability",
        "held_construction_job_is_execution_or_completion",
        "static_compatibility_is_solver_or_convergence_evidence",
        "scientific_result_validation_performed",
    } and all(value is False for value in boundaries.values()),
             "external snapshot claim boundaries are not closed false assertions")


def _load_external_snapshot(root: Path, relative: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized = _relative_path(relative.as_posix(), "external snapshot path")
    snapshot, data = _read_yaml(root, normalized)
    validate_external_snapshot(snapshot)
    return snapshot, _artifact_view(normalized, data)


def _profile_files(root: Path) -> list[str]:
    directory = root / "python" / "simulation" / "skills"
    _require(directory.is_dir() and not directory.is_symlink() and not _is_reparse(directory),
             "runtime profile directory must be a regular non-reparse directory")
    paths: list[str] = []
    for candidate in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if candidate.suffix.casefold() != ".yaml":
            continue
        paths.append(candidate.relative_to(root).as_posix())
    _require(0 < len(paths) <= MAX_PROFILE_COUNT,
             "runtime profile count is outside the bounded contract")
    return paths


def _recipe_ids(root: Path) -> tuple[tuple[str, ...], dict[str, Any]]:
    relative = "python/metaclaw_core/aedt_edit/recipes.py"
    data = _read_regular(root, relative)
    try:
        tree = ast.parse(data.decode("utf-8"), filename=relative)
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise HfssCatalogPlanError("AEDT recipe registry source is invalid") from exc
    ids: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        if name != "RecipeDescriptor":
            continue
        for keyword in node.keywords:
            if keyword.arg == "recipe_id" and isinstance(keyword.value, ast.Constant):
                value = keyword.value.value
                _require(isinstance(value, str) and RECIPE_ID_RE.fullmatch(value) is not None,
                         "AEDT recipe registry contains an invalid literal recipe ID")
                ids.append(value)
    _require(ids and len(ids) == len(set(ids)),
             "AEDT recipe registry has no recipes or repeats an ID")
    return tuple(sorted(ids)), _artifact_view(relative, data)


def _validate_artifact_bindings(
    root: Path, profile: Mapping[str, Any], profile_key: str
) -> dict[str, dict[str, Any]]:
    raw = profile.get("artifact_bindings", [])
    _require(isinstance(raw, list) and len(raw) <= MAX_ARTIFACT_BINDINGS,
             f"{profile_key}: artifact_bindings is not a bounded list")
    by_role: dict[str, dict[str, Any]] = {}
    required = {"role", "path", "sha256", "byte_count", "evidence_scope"}
    for index, binding in enumerate(raw):
        _require(isinstance(binding, dict) and set(binding) == required,
                 f"{profile_key}: artifact binding {index} is not closed")
        role = binding.get("role")
        _require(isinstance(role, str) and KEY_RE.fullmatch(role) is not None and role not in by_role,
                 f"{profile_key}: artifact binding role is invalid or repeated")
        relative = _relative_path(binding.get("path"), f"{profile_key} artifact path")
        digest = binding.get("sha256")
        byte_count = binding.get("byte_count")
        scope = binding.get("evidence_scope")
        _require(isinstance(digest, str) and SHA256_RE.fullmatch(digest) is not None,
                 f"{profile_key}: artifact SHA-256 is invalid")
        _require(isinstance(byte_count, int) and not isinstance(byte_count, bool) and byte_count > 0,
                 f"{profile_key}: artifact byte count is invalid")
        _require(isinstance(scope, str) and scope == scope.strip() and bool(scope),
                 f"{profile_key}: artifact evidence scope is invalid")
        data = _read_regular(root, relative)
        _require(len(data) == byte_count and _sha256(data) == digest,
                 f"{profile_key}: artifact binding does not match repository bytes: {relative}")
        by_role[role] = {
            **_artifact_view(relative, data),
            "role": role,
            "evidence_scope": scope,
        }
    return by_role


def _validate_simir_fixture(
    root: Path, profile: Mapping[str, Any], profile_key: str
) -> dict[str, Any] | None:
    fixture = profile.get("simir_fixture")
    if fixture is None:
        return None
    _require(isinstance(fixture, dict), f"{profile_key}: simir_fixture must be an object")
    required = {"path", "path_base", "schema_name", "schema_version", "simir_id", "sha256"}
    _require(set(fixture) == required, f"{profile_key}: simir_fixture is not closed")
    _require(fixture.get("path_base") == "python/simulation",
             f"{profile_key}: unsupported SimIR fixture base")
    fixture_path = _relative_path(fixture.get("path"), f"{profile_key} fixture path")
    relative = f"python/simulation/{fixture_path}"
    document, data = _read_legacy_json(root, relative)
    _require(fixture.get("sha256") == _sha256(data),
             f"{profile_key}: SimIR fixture SHA-256 mismatch")
    _require(fixture.get("schema_name") == "metaclaw.simir" and
             fixture.get("schema_version") == "0.1" and
             document.get("schema") == {"name": "metaclaw.simir", "version": "0.1"},
             f"{profile_key}: SimIR fixture schema mismatch")
    metadata = document.get("metadata")
    _require(isinstance(metadata, dict) and metadata.get("id") == fixture.get("simir_id"),
             f"{profile_key}: SimIR fixture ID mismatch")
    return _artifact_view(relative, data)


def _validate_extraction_bundle(
    root: Path, profile_path: str, profile: Mapping[str, Any], profile_key: str
) -> dict[str, Any] | None:
    current = f"src/agents/ir/canonical/{profile_key}.canonical-extraction.yaml"
    current_sidecar = f"src/agents/ir/canonical/{profile_key}.simir.yaml"
    is_current = (root / current).exists() or (root / current_sidecar).exists()
    bundle_path = current if is_current else current.removesuffix(".yaml") + ".json"
    simir_path = current_sidecar if is_current else current_sidecar.removesuffix(".yaml") + ".json"
    if not (root / bundle_path).exists() and not (root / simir_path).exists():
        return None
    _require((root / bundle_path).exists() and (root / simir_path).exists(),
             f"{profile_key}: canonical extraction pair is incomplete")
    reader = _read_yaml if is_current else _read_legacy_json
    bundle, bundle_data = reader(root, bundle_path)
    simir, simir_data = reader(root, simir_path)
    source = bundle.get("source")
    extracted = bundle.get("simir")
    validation = bundle.get("validation")
    _require(bundle.get("schema") == {"name": "metaclaw.canonical_extraction", "version": "2.0" if is_current else "1.0"},
             f"{profile_key}: canonical extraction schema mismatch")
    basis = "metaclaw.canonical-extraction-yaml/2" if is_current else "canonical_sorted_compact_utf8_json"
    source_bytes = (b"# metaclaw.canonical-extraction-yaml/2\n" + _canonical_yaml(profile)) if is_current else _canonical_legacy_json(profile)
    # The retained v1 extraction names the old profile filename. Admit that
    # exact predecessor only when its complete typed document and original
    # semantic seal still match; do not rewrite the original evidence.
    _require(isinstance(source, dict) and source.get("path") in {profile_path, str(PurePosixPath(profile_path).with_suffix(".json"))} and
             source.get("skill_key") == profile_key and source.get("document") == profile and
             source.get("hash_basis") == basis and
             source.get("sha256") == _sha256(source_bytes),
             f"{profile_key}: canonical extraction source binding mismatch")
    _require(isinstance(extracted, dict) and extracted.get("document") == simir and
             simir.get("schema") == {"name": "metaclaw.simir", "version": "0.1"},
             f"{profile_key}: canonical extraction SimIR binding mismatch")
    _require(isinstance(validation, dict) and
             validation.get("canonical", {}).get("valid") is True and
             validation.get("simir", {}).get("valid") is True and
             validation.get("canonical_simir", {}).get("consistent") is True and
             validation.get("hfss_adapter", {}).get("compatible") is True and
             validation.get("hfss_adapter", {}).get("severity_counts", {}).get("error") == 0 and
             validation.get("extraction", {}).get("status") in {"complete", "complete_with_warnings"},
             f"{profile_key}: canonical extraction validation is not accepted")
    return {
        "bundle": _artifact_view(bundle_path, bundle_data),
        "simir": _artifact_view(simir_path, simir_data),
    }


def _baseline_profile(profile: Mapping[str, Any], path: str) -> tuple[str, str, str]:
    _require(profile.get("catalog_schema_version") == RUNTIME_PROFILE_SCHEMA,
             f"{path}: unsupported runtime profile schema")
    key = profile.get("key")
    _require(isinstance(key, str) and KEY_RE.fullmatch(key) is not None and
             key == PurePosixPath(path).stem,
             f"{path}: profile key is invalid or does not match its filename")
    engine = profile.get("engine")
    _require(isinstance(engine, str) and KEY_RE.fullmatch(engine) is not None,
             f"{path}: engine is invalid")
    _require(isinstance(profile.get("defaults"), dict), f"{path}: defaults must be an object")
    _require(isinstance(profile.get("implemented"), bool) and
             isinstance(profile.get("ui_enabled"), bool),
             f"{path}: explicit boolean execution flags are required")
    lifecycle = profile.get("status") or profile.get("maturity")
    _require(isinstance(lifecycle, str) and lifecycle == lifecycle.strip() and bool(lifecycle),
             f"{path}: explicit lifecycle is required")
    return key, engine, lifecycle


def _codex_hfss_bindings(
    root: Path, profile_keys: set[str]
) -> tuple[dict[str, str], dict[str, Any]]:
    relative = "skills/catalog.yaml"
    catalog, data = _read_yaml(root, relative)
    _require(catalog.get("schema") == "metaclaw.codex-solver-skill-catalog/1.0",
             "unsupported Codex solver skill catalog schema")
    skills = catalog.get("skills")
    _require(isinstance(skills, list), "Codex solver skill catalog has no skill list")
    matches = [item for item in skills if isinstance(item, dict) and item.get("id") == "hfss-desktop-pyaedt"]
    _require(len(matches) == 1, "Codex solver skill catalog must contain one HFSS skill")
    runtime_profiles = matches[0].get("runtime_profiles")
    _require(isinstance(runtime_profiles, list), "HFSS skill runtime profile bindings are invalid")
    bindings: dict[str, str] = {}
    for item in runtime_profiles:
        _require(isinstance(item, dict) and set(item) == {"key", "relationship"},
                 "HFSS skill runtime profile binding is not closed")
        key, relationship = item.get("key"), item.get("relationship")
        _require(isinstance(key, str) and key in profile_keys and key not in bindings and
                 isinstance(relationship, str) and relationship == relationship.strip() and bool(relationship),
                 "HFSS skill runtime profile binding is invalid, repeated, or unknown")
        bindings[key] = relationship
    return bindings, _artifact_view(relative, data)


def _adapter_engines(root: Path) -> tuple[set[str], dict[str, Any]]:
    relative = "python/simulation/adapters/catalog.yaml"
    catalog, data = _read_yaml(root, relative)
    _require(catalog.get("schema") == "metaclaw.solver-adapter-catalog/1.0",
             "unsupported solver adapter catalog schema")
    adapters = catalog.get("adapters")
    _require(isinstance(adapters, list), "solver adapter catalog has no adapter list")
    hfss = [item for item in adapters if isinstance(item, dict) and item.get("variant_group") == "hfss"]
    selected = [item for item in hfss if item.get("runtime_selected") is True]
    _require(len(selected) == 1 and selected[0].get("id") == "hfss_adapter" and
             selected[0].get("engine") == "hfss_simir" and
             selected[0].get("runtime_packaged") is True,
             "HFSS adapter selection is not the reviewed packaged adapter")
    engines = {str(item.get("engine")) for item in hfss if isinstance(item.get("engine"), str)}
    return engines, _artifact_view(relative, data)


def _profile_entry(
    root: Path,
    *,
    path: str,
    profile: dict[str, Any],
    data: bytes,
    adapter_engines: set[str],
    recipe_ids: set[str],
    codex_bindings: Mapping[str, str],
) -> dict[str, Any] | None:
    key, engine, lifecycle = _baseline_profile(profile, path)
    alternates = profile.get("engines", [])
    _require(isinstance(alternates, list) and all(isinstance(item, str) for item in alternates),
             f"{key}: engines must be a string list")
    relevant_engines = {"hfss", "llm_hfss", *adapter_engines}
    simulation = profile.get("simulation")
    targets_hfss = isinstance(simulation, dict) and simulation.get("target") == "hfss_pyaedt"
    relevant = engine in relevant_engines or any(item in relevant_engines for item in alternates) or targets_hfss
    if not relevant:
        return None
    _require(engine in relevant_engines,
             f"{key}: HFSS-targeting profile uses an unreviewed primary engine {engine!r}")

    artifact_bindings = _validate_artifact_bindings(root, profile, key)
    fixture = _validate_simir_fixture(root, profile, key)
    extraction = _validate_extraction_bundle(root, path, profile, key)
    blockers: list[str] = []
    requirements: list[str] = []
    ready_artifacts: list[dict[str, Any]] = []

    if profile.get("source_type") == "hash_bound_existing_aedt_handoff":
        _require(engine == "hfss" and profile.get("execution_interface") is None,
                 f"{key}: existing AEDT handoff has an invalid engine/interface")
        _require(key in recipe_ids, f"{key}: no exact registered static AEDT recipe")
        _require("canonical_aedt_project" in artifact_bindings and "static_edit_evidence" in artifact_bindings,
                 f"{key}: existing AEDT handoff lacks its project/evidence bindings")
        execution = profile.get("execution_contract")
        _require(isinstance(execution, dict) and execution.get("execution_authorized") is False and
                 execution.get("allow_launch") is False and
                 execution.get("license_query_authorized") is False,
                 f"{key}: existing AEDT handoff is not explicitly no-launch")
        format_id = "hash_bound_existing_aedt_handoff"
        route_id = "registered_static_aedt_recipe"
        state = "bound_static_aedt_available"
        native_state = "available_hash_bound_static_artifact"
        ready_artifacts.extend(
            artifact_bindings[role] for role in ("canonical_aedt_project", "static_edit_evidence")
        )
        requirements.append(
            "regeneration requires exact hash-bound source/template inputs, an absent target, and the closed registered recipe request"
        )
    elif engine == "hfss" and profile.get("execution_interface") == "canonical_control_plane":
        compiler = profile.get("canonical_compiler")
        _require(isinstance(compiler, dict) and
                 compiler.get("schema_version") == "metaclaw.canonical-skill-compiler/1.0" and
                 compiler.get("solver") == "hfss" and
                 isinstance(compiler.get("compiler_manifest_sha256"), str) and
                 SHA256_RE.fullmatch(compiler["compiler_manifest_sha256"]) is not None and
                 profile.get("implemented") is True and profile.get("ui_enabled") is False,
                 f"{key}: canonical compiler binding is incomplete")
        format_id = "hfss_canonical_control_plane_1_0"
        route_id = "canonical_compiler_inert_source"
        state = "inert_source_generation_ready"
        native_state = "blocked_requires_authorized_aedt_runtime"
        blockers.append("native_aedt_materialization_requires_authorized_v242_runtime")
    elif engine == "hfss":
        _require(profile.get("execution_interface") in {None, ""} and
                 profile.get("profile_schema_version") == "1.0.0",
                 f"{key}: direct HFSS profile format is unsupported")
        format_id = "direct_hfss_profile_1_0_0"
        if (
            lifecycle == "production"
            and profile.get("implemented") is True
            and profile.get("ui_enabled") is True
            and profile.get("author_verified") is True
            and profile.get("hfss_pattern") == "passive_cuboid"
        ):
            route_id = "direct_profile_canonical_extraction"
            native_state = "blocked_requires_authorized_aedt_runtime"
            blockers.append("native_aedt_materialization_requires_authorized_v242_runtime")
            if extraction is None:
                state = "canonical_extraction_required"
                requirements.append("create and validate a hash-bound canonical-extraction bundle")
            else:
                state = "validated_simir_ready"
                ready_artifacts.extend((extraction["bundle"], extraction["simir"]))
        else:
            route_id = "remediate_direct_profile"
            state = "profile_remediation_required"
            native_state = "blocked_profile_not_admitted"
            blockers.extend(("profile_lifecycle_not_admitted", "deterministic_direct_lowering_not_admitted"))
            canonical = profile.get("canonical")
            pattern_params = canonical.get("pattern_params") if isinstance(canonical, dict) else None
            if profile.get("hfss_pattern") != "passive_cuboid" and not pattern_params:
                blockers.append("pattern_dimensions_or_topology_not_closed")
            if profile.get("author_verified") is not True:
                blockers.append("author_review_not_attested")
    elif engine == "hfss_simir":
        _require(profile.get("execution_interface") in {None, ""},
                 f"{key}: HFSS SimIR profile has an unsupported interface")
        format_id = "hfss_simir_0_1"
        route_id = "simir_generated_runner"
        native_state = "blocked_requires_authorized_aedt_runtime"
        blockers.append("native_aedt_materialization_requires_authorized_v242_runtime")
        if fixture is None:
            state = "caller_bound_simir_required"
            blockers.append("caller_bound_simir_not_cataloged")
        else:
            state = "validated_simir_ready"
            ready_artifacts.append(fixture)
    elif engine in adapter_engines:
        format_id = "experimental_hfss_adapter_profile"
        route_id = "remediate_direct_profile"
        state = "profile_remediation_required"
        native_state = "blocked_unselected_adapter"
        blockers.append("adapter_is_not_packaged_or_runtime_selected")
    elif engine == "llm_hfss":
        format_id = "legacy_llm_hfss_prompt"
        route_id = "replace_llm_hfss_prompt"
        state = "nondeterministic_route_blocked"
        native_state = "blocked_nondeterministic_generator"
        blockers.extend((
            "free_form_llm_generated_pyaedt_not_admissible",
            "no_hash_bound_simir_canonical_compiler_or_static_recipe",
        ))
    else:  # pragma: no cover - guarded by relevant engine check
        raise HfssCatalogPlanError(f"{key}: unclassified HFSS profile")

    return {
        "key": key,
        "source": _artifact_view(path, data),
        "catalog_schema_version": profile["catalog_schema_version"],
        "profile_format": format_id,
        "engine": engine,
        "alternate_engines": alternates,
        "lifecycle": lifecycle,
        "implemented": profile["implemented"],
        "ui_enabled": profile["ui_enabled"],
        "codex_skill_binding": codex_bindings.get(key),
        "route_id": route_id,
        "plan_state": state,
        "native_aedt_no_launch_state": native_state,
        "ready_artifacts": ready_artifacts,
        "requirements": requirements,
        "blockers": list(dict.fromkeys(blockers)),
        "next_safe_action": {
            "bound_static_aedt_available": "retain or copy through the registered hash-bound static recipe contract",
            "validated_simir_ready": "run adapter assessment and generated-runner preflight only",
            "canonical_extraction_required": "produce and validate canonical extraction plus SimIR",
            "inert_source_generation_ready": "compile hash-bound inert PyAEDT source only",
            "caller_bound_simir_required": "supply and validate an absolute hash-bound SimIR input",
            "profile_remediation_required": "close missing profile semantics and add a reviewed lowering before conversion",
            "nondeterministic_route_blocked": "replace free-form prompt generation with SimIR, canonical compiler, or static recipe",
        }[state],
    }


def build_plan(
    repository: Path,
    external_snapshot: Path = DEFAULT_EXTERNAL_SNAPSHOT,
) -> dict[str, Any]:
    """Return one complete deterministic plan for every HFSS-related profile."""

    root = _repository_root(repository)
    queue_snapshot, queue_snapshot_source = _load_external_snapshot(root, external_snapshot)
    support: dict[str, dict[str, Any]] = {}
    for relative in SUPPORT_PATHS:
        data = _read_regular(root, relative)
        support[relative] = _artifact_view(relative, data)

    runtime_schema, _ = _read_yaml(root, "python/simulation/runtime_skill_profile.schema.yaml")
    hfss_schema, _ = _read_yaml(root, "python/simulation/hfss_skill_profile.schema.yaml")
    engine_catalog, _ = _read_yaml(root, "python/simulation/engine_ids.yaml")
    _require(runtime_schema.get("properties", {}).get("catalog_schema_version", {}).get("const") == RUNTIME_PROFILE_SCHEMA,
             "runtime profile schema does not declare the supported catalog version")
    _require(hfss_schema.get("properties", {}).get("profile_schema_version", {}).get("const") == "1.0.0",
             "direct HFSS profile schema does not declare version 1.0.0")
    engines = engine_catalog.get("engines")
    _require(engine_catalog.get("schema") == "metaclaw.simulation-engine-ids/1.0" and
             isinstance(engines, list) and all(isinstance(item, str) for item in engines),
             "simulation engine catalog is invalid")

    adapter_engines, adapter_source = _adapter_engines(root)
    support[adapter_source["path"]] = adapter_source
    recipe_ids, recipe_source = _recipe_ids(root)
    support[recipe_source["path"]] = recipe_source

    loaded: list[tuple[str, dict[str, Any], bytes]] = []
    keys: set[str] = set()
    for path in _profile_files(root):
        profile, data = _read_yaml(root, path)
        key, engine, _ = _baseline_profile(profile, path)
        _require(engine in engines, f"{key}: engine is not registered")
        _require(key not in keys, f"duplicate runtime profile key: {key}")
        keys.add(key)
        loaded.append((path, profile, data))

    codex_bindings, skill_source = _codex_hfss_bindings(root, keys)
    support[skill_source["path"]] = skill_source
    entries: list[dict[str, Any]] = []
    for path, profile, data in loaded:
        entry = _profile_entry(
            root,
            path=path,
            profile=profile,
            data=data,
            adapter_engines=adapter_engines,
            recipe_ids=set(recipe_ids),
            codex_bindings=codex_bindings,
        )
        if entry is not None:
            entries.append(entry)
    entries.sort(key=lambda item: item["key"])
    _require(entries, "HFSS-related profile inventory is empty")
    relevant_keys = {entry["key"] for entry in entries}
    _require(set(codex_bindings) <= relevant_keys,
             "Codex HFSS skill binds a profile outside the HFSS plan")

    source_records = sorted(
        (_artifact_view(path, data) for path, _, data in loaded),
        key=lambda item: item["path"],
    )
    inventory_digest = _sha256(_canonical_yaml(source_records))
    format_counts = dict(sorted(Counter(entry["profile_format"] for entry in entries).items()))
    state_counts = dict(sorted(Counter(entry["plan_state"] for entry in entries).items()))
    native_counts = dict(sorted(Counter(entry["native_aedt_no_launch_state"] for entry in entries).items()))

    body: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "binding_encoding": OWNED_BINDING_ENCODING,
        "schema_document": "scripts/hfss-catalog-aedt-plan.schema.yaml",
        "catalog": {
            "profile_root": "python/simulation/skills",
            "total_profile_count": len(loaded),
            "hfss_related_profile_count": len(entries),
            "excluded_non_hfss_profile_count": len(loaded) - len(entries),
            "hfss_related_keys": [entry["key"] for entry in entries],
            "profile_inventory_sha256": inventory_digest,
            "format_counts": format_counts,
        },
        "source_contracts": [support[path] for path in sorted(support)],
        "registered_static_recipe_ids": list(recipe_ids),
        "codex_hfss_runtime_profile_keys": sorted(codex_bindings),
        "routes": list(ROUTE_CATALOG),
        "profiles": entries,
        "external_queue_catalog": {
            "snapshot": queue_snapshot_source,
            "candidate_plans_location": queue_snapshot_source["path"],
            "candidate_plans_sha256": _sha256(_canonical_yaml(queue_snapshot["candidates"])),
            "source_authorities": {
                key: {
                    "root_label": value["root_label"],
                    "manifest_schema": value["manifest_schema"],
                    "manifest_sha256": value["manifest_sha256"],
                    "manifest_semantic_sha256": value["manifest_semantic_sha256"],
                    "content_tree_sha256": value["content_tree_sha256"],
                    "queue_id": value["queue_id"],
                }
                for key, value in sorted(queue_snapshot["source_authorities"].items())
            },
            "routes": queue_snapshot["routes"],
            "summary": queue_snapshot["summary"],
        },
        "summary": {
            "plan_state_counts": state_counts,
            "native_aedt_no_launch_state_counts": native_counts,
            "bound_static_aedt_available_count": state_counts.get("bound_static_aedt_available", 0),
            "all_hfss_related_profiles_classified": True,
            "catalog_mutated": False,
            "aedt_files_mutated": False,
            "aedt_launched": False,
            "license_queried": False,
            "external_queue_candidate_count": queue_snapshot["summary"]["candidate_count"],
            "external_queue_candidates_classified": queue_snapshot["summary"]["all_candidates_classified"],
        },
        "claim_boundaries": {
            "profile_or_artifact_byte_identity_is_native_openability": False,
            "simir_or_inert_source_is_aedt_project": False,
            "generated_runner_preflight_is_solver_execution": False,
            "static_aedt_serialization_is_native_readback": False,
            "solver_execution_or_convergence_verified": False,
            "scientific_result_validation_performed": False,
        },
    }
    return {**body, "plan_sha256": _sha256(_canonical_yaml(body))}


def render_plan(plan: Mapping[str, Any]) -> bytes:
    return _canonical_yaml(dict(plan))


def _write_repository_payload(repository: Path, output: Path, payload: bytes) -> Path:
    root = _repository_root(repository)
    relative = _relative_path(output.as_posix(), "plan output path")
    target = root.joinpath(*PurePosixPath(relative).parts)
    _require(target.suffix.casefold() == ".yaml", "owned plan/snapshot output must use .yaml")
    parent = target.parent.resolve(strict=True)
    _require(parent.is_dir() and not parent.is_symlink() and not _is_reparse(parent) and
             (parent == root or root in parent.parents),
             "plan output parent must be a regular directory inside the repository")
    if target.exists() or target.is_symlink():
        _require(target.is_file() and not target.is_symlink() and not _is_reparse(target),
                 "generated output target must be absent or a regular non-reparse file")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return target


def write_external_snapshot(
    repository: Path,
    simulation_queue_root: Path,
    construction_queue_root: Path,
    output: Path = DEFAULT_EXTERNAL_SNAPSHOT,
) -> Path:
    snapshot = audit_external_queues(simulation_queue_root, construction_queue_root)
    validate_external_snapshot(snapshot)
    return _write_repository_payload(repository, output, render_plan(snapshot))


def import_legacy_snapshot(repository: Path, legacy_path: Path, output: Path = DEFAULT_EXTERNAL_SNAPSHOT) -> Path:
    """Import an immutable v1 snapshot; original bytes and native authority records stay unchanged."""
    root = _repository_root(repository)
    _require(not (root / output).exists(), "import destination already exists")
    legacy, _ = _read_legacy_json(root, _relative_path(legacy_path.as_posix(), "legacy snapshot path"))
    validate_external_snapshot(legacy, allow_legacy=True)
    body = {key: value for key, value in legacy.items() if key != "snapshot_sha256"}
    body.update(schema=EXTERNAL_SNAPSHOT_SCHEMA, binding_encoding=OWNED_BINDING_ENCODING,
                schema_document="scripts/hfss-catalog-aedt-plan.schema.yaml")
    converted = {**body, "snapshot_sha256": _sha256(_canonical_yaml(body))}
    validate_external_snapshot(converted)
    return _write_repository_payload(root, output, render_plan(converted))


def write_plan(
    repository: Path,
    output: Path = DEFAULT_OUTPUT,
    external_snapshot: Path = DEFAULT_EXTERNAL_SNAPSHOT,
) -> Path:
    root = _repository_root(repository)
    return _write_repository_payload(root, output, render_plan(build_plan(root, external_snapshot)))


def check_plan(
    repository: Path,
    output: Path = DEFAULT_OUTPUT,
    external_snapshot: Path = DEFAULT_EXTERNAL_SNAPSHOT,
) -> None:
    root = _repository_root(repository)
    relative = _relative_path(output.as_posix(), "plan output path")
    observed = _read_regular(root, relative)
    expected = render_plan(build_plan(root, external_snapshot))
    _require(observed == expected, f"HFSS catalog-to-AEDT plan is stale: {relative}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--external-snapshot", type=Path, default=DEFAULT_EXTERNAL_SNAPSHOT)
    parser.add_argument("--simulation-queue-root", type=Path)
    parser.add_argument("--construction-queue-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true", help="print the complete plan")
    mode.add_argument("--write", action="store_true", help="write the deterministic YAML plan")
    mode.add_argument("--import-legacy-snapshot", type=Path, help="import one retained v1 JSON snapshot to new YAML without changing the original")
    mode.add_argument("--check", action="store_true", help="fail when the committed plan is stale")
    mode.add_argument(
        "--snapshot-write",
        action="store_true",
        help="validate explicitly supplied immutable queues and write the sanitized snapshot",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.import_legacy_snapshot is not None:
            path = import_legacy_snapshot(arguments.repository, arguments.import_legacy_snapshot, arguments.external_snapshot)
            print(f"Wrote {path}")
            return 0
        if arguments.snapshot_write:
            _require(arguments.simulation_queue_root is not None and arguments.construction_queue_root is not None,
                     "--snapshot-write requires --simulation-queue-root and --construction-queue-root")
            path = write_external_snapshot(
                arguments.repository,
                arguments.simulation_queue_root,
                arguments.construction_queue_root,
                arguments.external_snapshot,
            )
            print(f"Wrote {path}")
        else:
            _require(arguments.simulation_queue_root is None and arguments.construction_queue_root is None,
                     "live queue roots are accepted only with --snapshot-write")
        if arguments.describe:
            print(render_plan(build_plan(arguments.repository, arguments.external_snapshot)).decode("utf-8"), end="")
        elif arguments.write:
            path = write_plan(arguments.repository, arguments.output, arguments.external_snapshot)
            print(f"Wrote {path}")
        elif arguments.check:
            check_plan(arguments.repository, arguments.output, arguments.external_snapshot)
            print("HFSS catalog-to-AEDT plan is current")
    except (HfssCatalogPlanError, OSError) as exc:
        print(f"HFSS catalog-to-AEDT plan failed: {exc}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
