"""Actual control-runtime helpers, isolated from app startup and native work."""
from __future__ import annotations
import ast
import copy
from datetime import datetime
import hashlib
import hmac
import json  # Retained v1 fixture bytes only.
import os
from pathlib import Path
import threading
import typing
import uuid

import pytest

from metaclaw_core.yaml_io import loads, dumps, read_yaml, write_yaml
from simulation import artifact_records as records


@pytest.fixture
def api(tmp_path):
    """Execute source functions without importing production app/settings/jobs."""
    source = Path(__file__).with_name("app.py")
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    names = {"_persist_hfss_artifact_state", "_restore_hfss_artifact_state", "_clear_hfss_artifact_state",
             "_persist_accepted_simir_repair_artifact", "_verify_accepted_simir_repair_reference",
             "_persist_hfss_mesh_policy_review_audit", "_verify_hfss_mesh_policy_review_audit_reference",
             "_latest_hfss_mesh_policy_review_audit", "_resolve_simir_artifact_file",
             "_simir_artifact_candidates_from_mapping"}
    while True:
        dependencies = {node.func.id for name in names for node in ast.walk(functions[name])
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)} & functions.keys()
        extra = dependencies - names
        if not extra:
            break
        names |= extra
    keys = ("last_hfss_manifest_path", "last_hfss_manifest_source", "last_simir_artifact_path",
            "last_simir_artifact_source", "last_hfss_artifact_updated_at")
    namespace = {**vars(typing), "__name__": "isolated_artifact_app", "Path": Path, "os": os,
                 "datetime": datetime, "hashlib": hashlib, "hmac": hmac, "uuid": uuid,
                 "read_yaml": read_yaml, "write_yaml": write_yaml, "load_yaml": loads, "dump_yaml": dumps,
                 "new_record_fields": records.new_record_fields, "record_version": records.record_version,
                 "preferred_record_path": records.preferred_record_path,
                 "_read_artifact_record_data": records.read_record,
                 "_artifact_canonical_bytes": records.canonical_bytes, "_artifact_value_sha256": records.value_digest,
                 "STATE": {key: "" for key in keys}, "STATE_LOCK": threading.RLock(),
                 "_HFSS_ARTIFACT_STATE_KEYS": keys, "PROJECT_ROOT": tmp_path, "ROOT": tmp_path,
                 "HFSS_ARTIFACT_STATE_FILE": tmp_path / "selection.yaml",
                 "HFSS_MESH_POLICY_REVIEW_DIR": tmp_path / "reviews",
                 "ACCEPTED_SIMIR_REPAIR_DIR": tmp_path / "accepted",
                 "HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV": "METACLAW_FIXTURE_ARTIFACT_KEY",
                 "HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ID_ENV": "METACLAW_FIXTURE_ARTIFACT_KEY_ID",
                 "HFSS_MESH_POLICY_REVIEW_REQUIRE_HMAC_ENV": "METACLAW_FIXTURE_ARTIFACT_REQUIRE_HMAC"}
    projected = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                 *[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]], type_ignores=[])
    exec(compile(ast.fix_missing_locations(projected), str(source), "exec"), namespace)
    return namespace


def create_repair(api):
    from simir.adapter_selection import scene_ir_compatibility_payload
    scene = scene_ir_compatibility_payload([
        {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3, "wall_material": "drywall"},
        {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20, "antenna_type": "omni"},
        {"op": "rx", "pos": [8, 6, 1], "antenna_type": "omni"},
        {"op": "frequency", "center_ghz": 60},
    ])["simir"]
    audit = {"kind": "fixture_material", "execution_policy": {"solver_execution": False, "artifact_translation": False}}
    return api["_persist_accepted_simir_repair_artifact"](simir=scene, repair_audit=audit, surface="fixture")


def mesh_review(api, tmp_path):
    manifest = tmp_path / "hfss_manifest.json"
    manifest.write_bytes(b'{"mesh_policy_recommendations":[]}')
    return api["_persist_hfss_mesh_policy_review_audit"](manifest_path=manifest, review_note="Inspected fixture mesh only.",
        mesh_policy={"recommendation_count": 1}, gate_report={"status": "fixture", "mesh_policy_gate": {}},
        gate_report_path=tmp_path / "never-executed-gate-report.json")


def check_review(api, tmp_path, review):
    return api["_verify_hfss_mesh_policy_review_audit_reference"](manifest_path=tmp_path / "hfss_manifest.json",
        review_note="Inspected fixture mesh only.", review_id=review["review_id"], manifest_sha256=review["manifest_sha256"])


def test_selection_import_and_clear_tombstone_do_not_resurrect_or_modify_legacy(api):
    legacy = api["HFSS_ARTIFACT_STATE_FILE"].with_suffix(".json")
    value = {"schema_version": 1, "last_simir_artifact_path": "historical selection"}
    raw = json.dumps(value).encode(); legacy.write_bytes(raw)
    assert api["_restore_hfss_artifact_state"]()["restored"]
    assert api["STATE"]["last_simir_artifact_path"] == "historical selection"
    assert api["_clear_hfss_artifact_state"]()["cleared"]
    cleared = read_yaml(api["HFSS_ARTIFACT_STATE_FILE"])
    assert cleared["schema_version"] == 2 and cleared["cleared"] is True
    api["STATE"]["last_simir_artifact_path"] = "stale process memory"
    assert api["_restore_hfss_artifact_state"]()["reason"] == "state_cleared"
    assert not api["STATE"]["last_simir_artifact_path"]
    assert legacy.read_bytes() == raw
    api["HFSS_ARTIFACT_STATE_FILE"].write_text("schema_version: 2\nschema_version: 1")
    assert api["_restore_hfss_artifact_state"]()["reason"] == "state_file_read_error"
    assert legacy.read_bytes() == raw


def test_new_repair_writes_yaml_and_verifies_actual_simir_without_issuing_execution(api):
    artifact = create_repair(api)
    assert artifact["schema_version"] == 2 and artifact["canonical_encoding"] == records.ENCODING
    assert Path(artifact["path"]).suffix == ".yaml"
    assert Path(artifact["simir_artifact_path"]).name.endswith(".simir.yaml")
    assert not artifact["execution_policy"]["solver_execution"]
    assert not artifact["execution_policy"]["artifact_translation"]
    assert api["_verify_accepted_simir_repair_reference"]({"accepted_repair": artifact})["verified"]
    assert api["_verify_accepted_simir_repair_reference"]({"accepted_repair_yaml": dumps(artifact)})["verified"]
    minimal = {"audit_id": artifact["audit_id"]}
    assert api["_verify_accepted_simir_repair_reference"]({"accepted_repair": minimal})["verified"]


def test_failed_clear_preserves_selection_and_legacy_bytes(api):
    legacy = api["HFSS_ARTIFACT_STATE_FILE"].with_suffix(".json")
    raw = b'{"schema_version":1,"last_simir_artifact_path":"retained"}'
    legacy.write_bytes(raw)
    api["STATE"]["last_simir_artifact_path"] = "retained"
    def fail_write(*args, **kwargs):
        raise OSError("fixture publication failure")
    api["write_yaml"] = fail_write
    assert not api["_clear_hfss_artifact_state"]()["success"]
    assert api["STATE"]["last_simir_artifact_path"] == "retained"
    assert legacy.read_bytes() == raw
    assert not api["HFSS_ARTIFACT_STATE_FILE"].exists()


@pytest.mark.parametrize("change", ["schema", "encoding", "role", "basename", "reference", "policy", "simir", "duplicate", "missing_policy_identity", "missing_simir_identity"])
def test_repair_rejects_wrong_version_scope_path_policy_or_bytes(api, change):
    artifact = create_repair(api); path = Path(artifact["path"]); record = read_yaml(path)
    reference = {"audit_id": artifact["audit_id"], "path": str(path)}
    if change == "schema": record["schema_version"] = 99
    if change == "encoding": record["canonical_encoding"] = "guessed"
    if change == "role": record["record_kind"] = "mesh_policy_review"
    if change == "basename":
        path = path.with_name("another.yaml"); reference["path"] = str(path)
    if change == "reference": reference["schema_version"] = 1
    if change.startswith("missing_"):
        record.pop("repair_audit_policy_sha256" if change == "missing_policy_identity" else "simir_file_sha256")
        record["record_integrity_sha256"] = api["_audit_integrity_sha256"](record)
    if change == "policy":
        record["repair_audit"]["execution_policy"]["solver_execution"] = True
        record["record_integrity_sha256"] = api["_audit_integrity_sha256"](record)
    if change == "simir":
        target = Path(record["simir_artifact_path"])
        simir = read_yaml(target); simir["unexpected"] = "changed"; write_yaml(target, simir, overwrite=True)
    write_yaml(path, record, overwrite=True)
    if change == "duplicate": path.write_text(path.read_text() + "schema_version: 2\n")
    with pytest.raises(ValueError): api["_verify_accepted_simir_repair_reference"]({"accepted_repair": reference})


def test_v1_repair_identity_verifies_unchanged_and_malformed_v2_does_not_fall_back(api):
    new = create_repair(api); current = read_yaml(new["path"])
    simir = read_yaml(new["simir_artifact_path"])
    legacy_simir = Path(new["simir_artifact_path"]).with_suffix(".json")
    legacy_simir.write_text(json.dumps(simir, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    old = {key: value for key, value in current.items() if key not in {"record_kind", "canonical_encoding", "record_integrity_sha256"}}
    old["schema_version"] = 1; old["simir_artifact_path"] = str(legacy_simir)
    for key, value in [("simir_sha256", simir), ("repair_audit_sha256", old["repair_audit"]), ("repair_audit_policy_sha256", old["repair_audit_policy"])]:
        old[key] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    old["simir_file_sha256"] = api["_sha256_file"](legacy_simir)
    # Retain the exact original v1 integrity encoding.
    old["record_integrity_sha256"] = hashlib.sha256(json.dumps(api["_audit_integrity_payload"](old), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    legacy_record = Path(new["path"]).with_suffix(".json")
    raw = json.dumps(old).encode(); legacy_record.write_bytes(raw)
    reference = {"audit_id": old["audit_id"], "path": str(legacy_record)}
    assert api["_verify_accepted_simir_repair_reference"]({"accepted_repair_json": json.dumps(reference)})["verified"]
    assert legacy_record.read_bytes() == raw
    Path(new["path"]).write_text("schema_version: 2\nschema_version: 1")
    with pytest.raises(ValueError): api["_verify_accepted_simir_repair_reference"]({"accepted_repair": {"audit_id": old["audit_id"]}})
    assert legacy_record.read_bytes() == raw


def test_mesh_review_hmac_and_latest_binding_stay_enforced(api, tmp_path, monkeypatch):
    monkeypatch.setenv(api["HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV"], "synthetic fixture key")
    review = mesh_review(api, tmp_path)
    assert check_review(api, tmp_path, review)["audit_attestation_verified"]
    # A second identical review creates a distinct immutable record.
    again = mesh_review(api, tmp_path)
    assert again["review_id"] != review["review_id"]
    assert not check_review(api, tmp_path, review)["success"]
    path = Path(again["path"]); record = read_yaml(path)
    record["attestation"]["signature"] = "0" * 64
    write_yaml(path, record, overwrite=True)
    latest = read_yaml(again["latest_path"])
    latest["audit_file_sha256"] = api["_sha256_file"](path)
    write_yaml(again["latest_path"], latest, overwrite=True)
    assert check_review(api, tmp_path, again)["reason"] == "hfss_mesh_policy_review_attestation_mismatch"


def test_historical_mesh_hmac_verifies_exact_old_bytes_without_issuing_v1(api, tmp_path, monkeypatch):
    key = "synthetic fixture key"
    monkeypatch.setenv(api["HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV"], key)
    review = mesh_review(api, tmp_path)
    record = read_yaml(review["path"])
    for field in ("record_kind", "canonical_encoding", "record_integrity_sha256", "attestation"):
        record.pop(field)
    record["schema_version"] = 1
    record["review_note"] = "Historical Unicode Ω note remains escaped in the v1 identity."
    record["review_note_sha256"] = hashlib.sha256(record["review_note"].encode()).hexdigest()
    canonical = json.dumps(api["_audit_integrity_payload"](record), sort_keys=True, separators=(",", ":")).encode()
    record["record_integrity_sha256"] = hashlib.sha256(canonical).hexdigest()
    record["attestation"] = {"scheme": "hmac-sha256", "key_id": api["_hfss_mesh_policy_review_hmac_key_id"](key),
        "payload_sha256": hashlib.sha256(canonical).hexdigest(),
        "signature": hmac.new(key.encode(), canonical, hashlib.sha256).hexdigest()}
    path = Path(review["path"]).with_suffix(".json")
    raw = json.dumps(record, indent=2).encode(); path.write_bytes(raw)
    latest_path = Path(review["latest_path"])
    latest_path.unlink()  # Fixture-only: simulate a historical installation without YAML.
    legacy_latest = latest_path.with_suffix(".json")
    pointer = {**record, "path": str(path), "audit_file_sha256": api["_sha256_file"](path)}
    pointer_raw = json.dumps(pointer).encode(); legacy_latest.write_bytes(pointer_raw)
    verified = api["_verify_hfss_mesh_policy_review_audit_reference"](manifest_path=tmp_path / "hfss_manifest.json",
        review_note=record["review_note"], review_id=record["review_id"], manifest_sha256=record["manifest_sha256"])
    assert verified["success"] and verified["audit_attestation_verified"]
    assert path.read_bytes() == raw and legacy_latest.read_bytes() == pointer_raw
    with pytest.raises(ValueError, match="version 2"):
        api["_sign_hfss_mesh_policy_review_audit_record"](record)


@pytest.mark.parametrize("change", ["mixed_version", "missing_file_identity"])
def test_mesh_pointer_mixed_version_or_missing_identity_rejects(api, tmp_path, change):
    review = mesh_review(api, tmp_path)
    latest = read_yaml(review["latest_path"])
    if change == "mixed_version":
        latest.update(schema_version=1)
    else:
        latest.pop("audit_file_sha256")
    write_yaml(review["latest_path"], latest, overwrite=True)
    assert not check_review(api, tmp_path, review)["success"]


@pytest.mark.parametrize("suffix", [".simir.yaml", ".simir.yml"])
def test_simir_picker_recognizes_yaml_without_renaming_native_originals(api, tmp_path, suffix):
    path = tmp_path / ("fixture" + suffix); path.write_text("schema: fixture\n")
    assert api["_resolve_simir_artifact_file"](path) == path.resolve()


def test_directory_discovery_prefers_yaml_without_selecting_retained_json(api, tmp_path):
    (tmp_path / "simir_input.json").write_text('{"historical":true}')
    yaml_path = tmp_path / "simir_input.yml"; yaml_path.write_text("selected: true\n")
    candidates = api["_simir_artifact_candidates_from_mapping"]({"output_dir": str(tmp_path)}, source="fixture")
    assert [item["path"] for item in candidates] == [str(yaml_path.resolve())]


def test_action_params_preserve_mapping_and_yaml_reference_fields():
    source = Path(__file__).with_name("app.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_extract_action_params")
    namespace = {**vars(typing), "_extract_params": lambda source: {}}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    for field, value in [("accepted_repair", {"audit_id": "fixture"}), ("accepted_repair_yaml", "audit_id: fixture\n")]:
        assert namespace["_extract_action_params"]("simulate", {field: value})[field] == value
