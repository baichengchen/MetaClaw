"""Storage/consumer tests only: no native translation, license probe or process work."""
from __future__ import annotations

import ast
from copy import deepcopy
from datetime import datetime
import json  # Original historical report fixtures only.
from pathlib import Path
import typing

import pytest

from metaclaw_core.yaml_io import loads, read_yaml, write_yaml
from simulation.validation import report_storage as storage
from simulation.validation import hfss_dynamic_scene_gate as dynamic
from simulation.validation import hfss_generated_runner_matrix as matrix
from simulation.validation import hfss_stackup_terminal_smoke as stackup
from simulation.validation import motion_snapshot_batch as motion
from simulation import design_iteration_loop as iteration


def original(path, payload):
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return raw


@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".json"])
def test_absent_report_is_missing_without_creating_a_file(tmp_path, suffix):
    path = tmp_path / ("motion_snapshot_batch_latest" + suffix)
    assert storage.read_report(path) == {}
    assert list(tmp_path.iterdir()) == []


def motion_payload():
    return {"success": True, "status": "completed", "created_at": datetime.now().astimezone().isoformat(),
            "snapshot_count": 1, "translated_snapshot_count": 1, "fixtures": [{"snapshots": [{
                "success": True, "translation_status": "translated", "snapshot_id": "fixture",
                "motion_policy": {"interpolation_policy": "explicit_samples_only",
                                  "relation_policy": "preserve_strict_relation_offsets",
                                  "relation_check_count": 1, "motion_sensitive_relation_count": 1}}]}]}


def matrix_payload():
    return {"success": False, "status": "fixture_only", "created_at": "2026-09-01T00:00:00Z",
            "allow_launch": False, "case_count": 1, "live_case_count": 0,
            "cases": [{"id": "retained-case", "status": "blocked", "cleanup": {},
                       "export_check": {"attestation": {"success": False, "binding": "retained opaque value"}}}]}


def test_yaml_write_preserves_original_and_exact_payload(tmp_path):
    legacy = tmp_path / "motion_snapshot_batch_latest.json"
    payload = {"success": False, "attestation": {"opaque": "untouched", "timestamp_ns": 1780000000000000001},
               "numbers": [1.25, -0.0], "text": "µm\nsecond line", "native_path": "hfss_manifest.json"}
    before = original(legacy, payload)
    assert storage.read_report(legacy) == payload
    target = storage.write_report(legacy, payload)
    assert target == legacy.with_suffix(".yaml")
    assert legacy.read_bytes() == before
    assert read_yaml(target) == {"storage_format": storage.FORMAT, "report": payload}
    assert storage.read_report(legacy) == payload


@pytest.mark.parametrize("bad", ["storage_format: [\n", "storage_format: unknown\nreport: {}\n",
                                  "success: true\n", "storage_format: metaclaw.validation-report/yaml/1\nreport: []\n"])
def test_invalid_current_never_uses_valid_legacy(tmp_path, bad):
    path = tmp_path / "gate.json"
    old = original(path, {"ready": True})
    path.with_suffix(".yaml").write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        storage.read_report(path)
    assert path.read_bytes() == old


def test_yml_reader_and_mixed_legacy_are_explicit(tmp_path):
    path = tmp_path / "gate.yaml"
    storage.write_report(path.with_suffix(".yml"), {"ready": False})
    assert storage.preferred_report_path(path).suffix == ".yml"
    assert storage.read_report(path) == {"ready": False}
    mixed = tmp_path / "mixed.json"
    original(mixed, {"storage_format": storage.FORMAT, "report": {}})
    with pytest.raises(ValueError, match="mixed"):
        storage.read_report(mixed)


def test_dynamic_motion_gate_reads_yaml_and_blocks_malformed_current(tmp_path):
    path = tmp_path / "motion_snapshot_batch_latest.json"
    payload = motion_payload()
    old = original(path, payload)
    assert dynamic._motion_snapshot_gate(path, max_report_age_seconds=3600)["ready"]
    storage.write_report(path, payload)
    current = dynamic._motion_snapshot_gate(path, max_report_age_seconds=3600)
    assert current["ready"] and current["report_path"].endswith(".yaml")
    path.with_suffix(".yaml").write_text("storage_format: unknown\nreport: {}\n", encoding="utf-8")
    blocked = dynamic._motion_snapshot_gate(path, max_report_age_seconds=3600)
    assert not blocked["ready"]
    assert blocked["blockers"][0]["reason"] == "motion_snapshot_batch_report_unreadable"
    assert path.read_bytes() == old


def test_dynamic_gate_producer_uses_storage_without_invoking_gates(tmp_path, monkeypatch):
    for name in ("_motion_snapshot_gate", "_process_gate", "_license_gate", "_mesh_policy_gate"):
        monkeypatch.setattr(dynamic, name, lambda *a, **k: {"ready": False, "blockers": [{"code": "fixture_block"}], "warnings": []})
    path = tmp_path / "gate.json"
    report = dynamic.run_hfss_dynamic_scene_live_gate(motion_report_path=tmp_path / "motion.yaml", report_path=path)
    assert report["ready"] is False and report["execution"]["attempted"] is False
    assert storage.read_report(path) == report
    assert report["report_path"] == str(path.with_suffix(".yaml"))
    assert not path.exists()


def test_stackup_history_retains_old_records_and_normalizes_new_paths(tmp_path):
    history = tmp_path / "history.json"
    old_record = {"started_at": "historical", "status": "fixture_only", "message": "unchanged"}
    old = original(history, {"schema_version": 1, "records": [old_record]})
    target = tmp_path / "stackup.json"
    report = {"success": False, "status": "fixture_only", "started_at": "new",
              "history_path": str(history), "execution": {"attempted": False}}
    result = stackup._finalize_report(report, target)
    saved = storage.read_report(history)
    assert saved["records"][0] == old_record
    assert saved["record_count"] == 2 and saved["live_success_count"] == 0
    assert result["history_path"] == str(history.with_suffix(".yaml"))
    assert storage.read_report(target) == result
    assert history.read_bytes() == old


def test_history_corruption_is_not_erased(tmp_path):
    legacy = tmp_path / "history.json"
    old = original(legacy, {"records": [{"status": "fixture_only"}]})
    current = legacy.with_suffix(".yaml")
    bad = b"storage_format: unknown\nreport: {}\n"
    current.write_bytes(bad)
    for loader in (stackup._load_history, matrix._load_live_history):
        with pytest.raises(ValueError):
            loader(legacy)
    with pytest.raises(ValueError):
        stackup._update_history({"status": "fixture_only"}, legacy, None)
    assert current.read_bytes() == bad and legacy.read_bytes() == old


def test_matrix_report_summary_and_validation_keep_scientific_payload(tmp_path):
    payload = matrix_payload()
    original_cases = deepcopy(payload["cases"])
    full = tmp_path / "full.json"
    summary = tmp_path / "summary.json"
    report = matrix._finalize_report(payload, full, tmp_path / "history.json", summary)
    assert report["cases"] == original_cases
    assert report["live_history_path"].endswith("history.yaml")
    assert storage.read_report(full) == report
    assert matrix.validate_compact_matrix_summary_artifacts(full, summary)["success"]
    modified = storage.read_report(summary)
    modified["live_case_count"] = 99
    storage.write_report(summary, modified)
    validation = matrix.validate_compact_matrix_summary_artifacts(full, summary)
    assert not validation["success"]
    assert "summary_field:live_case_count" in validation["errors"]
    path = matrix.write_compact_matrix_summary_validation_report(validation, tmp_path / "validation.json")
    assert path.suffix == ".yaml" and storage.read_report(path)["success"] is False


def test_artifact_only_cli_reads_legacy_writes_yaml_no_execution(tmp_path, monkeypatch, capsys):
    report = matrix_payload()
    full = tmp_path / "full.json"
    summary = tmp_path / "summary.json"
    old_full = original(full, report)
    old_summary = original(summary, matrix._compact_matrix_summary(report))
    monkeypatch.setattr(matrix, "run_hfss_generated_runner_matrix", lambda **k: pytest.fail("no native/translation execution"))
    validation = tmp_path / "validation.json"
    assert matrix.main(["--validate-summary-report", "--report", str(full), "--summary-report", str(summary),
                        "--summary-validation-report", str(validation)]) == 0
    emitted = loads(capsys.readouterr().out)
    assert emitted["success"] and emitted["validation_report_path"] == str(validation.with_suffix(".yaml"))
    assert full.read_bytes() == old_full and summary.read_bytes() == old_summary
    assert not validation.exists()


def test_motion_batch_prefers_yaml_fixture_without_translation(tmp_path, monkeypatch):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    original(fixtures / "example.simir.json", {"legacy": True})
    write_yaml(fixtures / "example.simir.yaml", {"new": True})
    observed = []
    def inspect_only(path, output):
        observed.append(path)
        return {"has_motion": False, "snapshots": [], "expansion_errors": []}
    monkeypatch.setattr(motion, "_validate_fixture_motion_snapshots", inspect_only)
    report = motion.run_motion_snapshot_batch_validation(fixtures_dir=fixtures, output_dir=tmp_path / "output",
                                                         report_path=tmp_path / "motion.json", clean_output=False)
    assert observed == [fixtures / "example.simir.yaml"]
    assert storage.read_report(tmp_path / "motion.yaml") == report


def test_actual_app_storage_helpers_and_iteration_reader(tmp_path):
    source = Path(__file__).with_name("app.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"_read_validation_report", "_write_dynamic_scene_gate_report"}
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {**vars(typing), "Path": Path, "read_report": storage.read_report, "write_report": storage.write_report}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    path = tmp_path / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_retry_latest.json"
    payload = {"success": False, "ready": False, "status": "fixture_only", "execution": {"attempted": False}}
    namespace["_write_dynamic_scene_gate_report"](payload, path)
    assert namespace["_read_validation_report"](path) == payload
    assert iteration._read_data(path) == payload
    status = iteration.hfss_generated_runner_matrix_retry_status(tmp_path)
    assert status["available"] and status["report_path"].endswith(".yaml")
    path.with_suffix(".yaml").write_text("storage_format: unknown\nreport: {}\n", encoding="utf-8")
    assert "read_error" in namespace["_read_validation_report"](path)


def test_report_creation_timestamps_include_timezone_and_milliseconds():
    for module in (motion, dynamic, stackup, matrix):
        value = module._now_iso()
        parsed = datetime.fromisoformat(value)
        assert parsed.tzinfo is not None and "." in value
