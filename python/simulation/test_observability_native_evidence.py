from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from scripts import yaml_data as yaml_io
from scripts.verify_observability_native_openems import (
    SCHEMA as CURRENT_SCHEMA,
    _self_hash,
    verify,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT = (
    ROOT
    / "research"
    / "artifacts"
    / "observability_native_openems_v4"
    / "native-calibration-report.json"
)


# Re-pinned on current source (owner decision A8, 2026-11-29, basis ca6e8110).
# The retained v4 record is original JSON; the current YAML5 verifier refuses it
# before any replay or runtime check, with or without require_local_runtime.
# Earlier pins (verified True, 5 artifacts, generator source identity True) no
# longer hold: the retained generator hash does not match the current
# scripts/run_observability_native_openems.py, and that record now needs its
# retained original verifier.
ORIGINAL_REFUSAL = (
    "Original calibration requires its retained original verifier; "
    "current YAML5 required"
)


def test_retained_native_trace_is_refused_by_current_verifier_and_left_unchanged() -> None:
    before = REPORT.read_bytes()
    with pytest.raises(ValueError, match=ORIGINAL_REFUSAL):
        verify(REPORT)
    assert REPORT.read_bytes() == before
    retained = json.loads(before)
    assert retained["schema"] != CURRENT_SCHEMA


def test_retained_native_trace_is_refused_when_local_runtime_is_required() -> None:
    with pytest.raises(ValueError, match=ORIGINAL_REFUSAL):
        verify(REPORT, require_local_runtime=True)


def _write_current_yaml5_fixture(report: dict[str, object], path: Path) -> Path:
    """Write a current-schema YAML5 mutation fixture (never retained evidence).

    The retained v4 record is original JSON and stays read-only; the current
    verifier refuses it and admits only YAML5.  Tamper tests therefore build a
    current fixture in ``tmp_path`` from the retained values.  Its generator
    source record is kept as retained, so the fixture can never verify as a
    whole: it fails at least on generator source identity.
    """

    current = copy.deepcopy(report)
    current["schema"] = CURRENT_SCHEMA
    current["report_sha256"] = _self_hash(current)
    path.write_text(yaml_io.dumps(current, sort_keys=True), encoding="utf-8")
    return path


def test_current_verifier_refuses_original_json_record() -> None:
    with pytest.raises(ValueError, match="current YAML5 required"):
        verify(REPORT)


@pytest.mark.parametrize("original_calibration", [False, True])
def test_explicit_relocated_executable_requires_recorded_identity(
    tmp_path: Path, original_calibration: bool
) -> None:
    evidence_root = tmp_path / "evidence"
    shutil.copytree(REPORT.parent, evidence_root)
    report_path = evidence_root / REPORT.name
    if not original_calibration:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report_path = _write_current_yaml5_fixture(report, evidence_root / "control.yaml")
    recorded_bytes = report_path.read_bytes()
    executable = tmp_path / "openEMS.exe"
    executable.write_bytes(b"unrelated executable bytes")

    result = verify(
        report_path,
        original_calibration=original_calibration,
        local_runtime_executable=executable,
    )

    assert result["verified"] is False
    assert result["verified_artifact_count"] == 5
    assert result["local_runtime_identity_verified"] is False
    assert "local_runtime_identity_not_verified" in result["errors"]
    assert "report_self_hash_mismatch" not in result["errors"]
    assert report_path.read_bytes() == recorded_bytes


def test_original_calibration_flag_does_not_accept_a_yaml_report(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Original JSON4"):
        verify(tmp_path / "current.yaml", original_calibration=True)


def test_self_rehashed_metric_tamper_fails_semantic_replay(tmp_path: Path) -> None:
    evidence_root = tmp_path / "evidence"
    shutil.copytree(REPORT.parent, evidence_root)
    report = json.loads(REPORT.read_text(encoding="utf-8"))

    control = verify(
        _write_current_yaml5_fixture(report, evidence_root / "control.yaml")
    )
    assert control["verified"] is False
    assert control["errors"] == ["generator_source_identity_not_verified"]
    assert control["verified_artifact_count"] == 5

    tampered = copy.deepcopy(report)
    tampered["probe_calibration"]["selected_frequency_index"] = 0
    result = verify(
        _write_current_yaml5_fixture(tampered, evidence_root / "tampered.yaml")
    )

    assert result["verified"] is False
    assert "selected_frequency_index_mismatch" in result["errors"]
    assert "report_self_hash_mismatch" not in result["errors"]


def test_empty_raw_inventory_and_fake_npz_are_rejected(tmp_path: Path) -> None:
    fake_array = tmp_path / "native-sparameters.npz"
    fake_array.write_text("not an npz", encoding="utf-8")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["raw_artifacts"] = []
    report["array_artifact"] = {
        "name": fake_array.name,
        "size_bytes": fake_array.stat().st_size,
        "sha256": hashlib.sha256(fake_array.read_bytes()).hexdigest(),
    }

    result = verify(
        _write_current_yaml5_fixture(report, tmp_path / "native-calibration-report.yaml")
    )

    assert result["verified"] is False
    assert "raw_artifact_inventory_mismatch" in result["errors"]
    assert any(
        error.startswith("native_array_parse_failed:") for error in result["errors"]
    )
