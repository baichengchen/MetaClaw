"""No-launch artifact and failure-semantics tests for demo_true_branched."""

from hashlib import sha256
from metaclaw_core import yaml_io
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from filterlib import hfss_validate
from filterlib.demo_true_branched import main, run_demo
from filterlib.export import write_touchstone
from touchstone_utils import parse_touchstone


def test_demo_writes_reproducible_no_launch_bundle(tmp_path):
    out = tmp_path / "branched"
    result = run_demo(
        out_dir=out, npts=121, starts=4, include_scan=False, hfss=False
    )
    assert result["status"] == "circuit_and_geometry_complete_hfss_not_run"
    assert result["circuit"]["circuit_exact"] is True
    assert result["circuit"]["dense_complex_response_residual"] < 1e-6
    assert result["fidelity"]["circuit"]["label"] == "circuit_exact"
    assert result["fidelity"]["geometry"]["label"] == "empirical_geometry_first_pass"
    assert result["fidelity"]["geometry"]["fullwave_verified"] is False
    assert result["fidelity"]["hfss"]["label"] == "not_run"

    expected = {
        "spec.yaml", "coupling_matrix.yaml", "circuit_metrics.yaml",
        "circuit_response.s2p", "circuit_response.svg", "topology.svg",
        "geometry.yaml", "layout.svg", "layout.dxf", "fidelity.yaml",
        "design_report.md", "manifest.yaml",
    }
    assert expected == {path.name for path in out.iterdir() if path.is_file()}
    touchstone = parse_touchstone(str(out / "circuit_response.s2p"))
    assert touchstone["n_ports"] == 2
    assert touchstone["n_points"] == 121
    geometry = hfss_validate.load_geometry(out / "geometry.yaml")
    assert geometry["layout_diagnostics"]["diagonal_isolation_gate_passed"] is True

    manifest = yaml_io.loads((out / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["status"] == result["status"]
    for entry in manifest["artifacts"]:
        payload = (out / entry["path"]).read_bytes()
        assert entry["bytes"] == len(payload)
        assert entry["sha256"] == sha256(payload).hexdigest()


def test_demo_rejects_unrequested_correction_without_hfss(tmp_path):
    with pytest.raises(ValueError, match="requires hfss=True"):
        run_demo(out_dir=tmp_path / "bad", include_scan=False, correct=True)
    assert main(["--out", str(tmp_path / "bad-cli"), "--skip-scan", "--correct"]) == 2


def test_public_hfss_path_fails_closed_before_outputs(tmp_path):
    out = tmp_path / "blocked-hfss"
    with pytest.raises(ValueError, match="not admitted"):
        run_demo(out_dir=out, include_scan=False, hfss=True)
    assert not out.exists()
    assert main(["--out", str(out), "--skip-scan", "--hfss"]) == 2
    assert not out.exists()


def test_hfss_failure_is_retained_and_never_promoted(tmp_path):
    def fail(*_args, **_kwargs):
        raise RuntimeError("planted no-launch HFSS failure")

    out = tmp_path / "hfss-failure"
    result = run_demo(
        out_dir=out, npts=51, starts=1, include_scan=False, hfss=True,
        hfss_npts=11, hfss_runner=fail,
    )
    assert result["status"] == "hfss_attempt_failed"
    assert result["fidelity"]["circuit"]["verified"] is True
    assert result["fidelity"]["geometry"]["fullwave_verified"] is False
    assert result["fidelity"]["hfss"]["label"] == "attempt_failed"
    assert result["fidelity"]["hfss"]["solver_execution_verified"] is False
    metrics = yaml_io.loads((out / "hfss_metrics.yaml").read_text(encoding="utf-8"))
    assert metrics["iterations"] == []
    assert metrics["failure"]["message"] == "planted no-launch HFSS failure"
    assert not (out / "hfss_response.s2p").exists()


def test_optional_single_correction_calls_injected_runner_twice(tmp_path):
    calls = []

    def fake_validate(geometry_path, fstart_hz, fstop_hz, *, npts, out_s2p,
                      project_dir, version):
        calls.append(Path(geometry_path).name)
        f_hz = np.linspace(fstart_hz, fstop_hz, int(npts))
        # A deterministic synthetic test double only; production artifacts use
        # the real validator.  Closed -3 dB crossings surround 2.44 GHz.
        s21_db = -20.0 * ((f_hz - 2.44e9) / 0.30e9) ** 2
        s11_db = np.full(f_hz.shape, -18.0)
        write_touchstone(
            str(out_s2p), f_hz,
            {"S11": 10.0 ** (s11_db / 20.0),
             "S21": 10.0 ** (s21_db / 20.0),
             "S22": 10.0 ** (s11_db / 20.0)},
        )
        Path(project_dir).mkdir(parents=True, exist_ok=True)
        project_path = Path(project_dir) / "fake.aedt"
        project_path.write_bytes(b"no-launch test double only")
        return {
            "s2p_path": str(out_s2p),
            "project_path": str(project_path),
            "f_hz": f_hz.tolist(),
            "s11_db": s11_db.tolist(),
            "s21_db": s21_db.tolist(),
        }

    out = tmp_path / "hfss-correct"
    result = run_demo(
        out_dir=out, npts=51, starts=1, include_scan=False, hfss=True,
        correct=True, hfss_npts=61, hfss_runner=fake_validate,
    )
    assert calls == ["geometry.yaml", "geometry_corrected.yaml"]
    assert result["status"] == "legacy_hfss_two_iteration_artifacts_complete"
    assert result["fidelity"]["hfss"]["label"] == "legacy_hfss_touchstone_exported_unverified"
    assert result["fidelity"]["hfss"]["legacy_validator_returned_success"] is True
    assert result["fidelity"]["hfss"]["touchstone_semantically_validated"] is True
    assert result["fidelity"]["hfss"]["solver_execution_verified"] is False
    assert result["fidelity"]["hfss"]["scientific_spec_validated"] is False
    assert result["fidelity"]["geometry"]["legacy_fullwave_path_completed"] is True
    assert result["fidelity"]["geometry"]["fullwave_verified"] is False
    assert len(result["hfss"]["iterations"]) == 2
    assert all(
        iteration["artifact_evidence"]["touchstone_semantically_validated"]
        for iteration in result["hfss"]["iterations"]
    )
    assert result["hfss"]["correction"]["improvement_not_assumed"] is True
    hfss_validate.load_geometry(out / "geometry_corrected.yaml")
