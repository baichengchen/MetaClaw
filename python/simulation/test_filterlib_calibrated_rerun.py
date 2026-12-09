"""No-launch tests for the calibrated flagship rerun.

Every HFSS-enabled case injects a local fake runner.  The real
``hfss_validate`` module is never resolved and AEDT is never launched.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from filterlib import demo_calibrated_rerun as rerun
from filterlib import export as fexport
from filterlib import realization


def _fit_fixture(k0: float, alpha: float, gaps: list[float]) -> dict:
    h_mm = 0.508
    return {
        "k0": k0,
        "alpha": alpha,
        "r2": 1.0,
        "points": [
            {
                "gap_mm": gap,
                "k_extracted": k0 * math.exp(-alpha * gap / h_mm),
            }
            for gap in gaps
        ],
    }


def _sample_calibration() -> dict:
    return {
        "electric": _fit_fixture(0.29, 3.2, [0.3, 0.45, 0.6]),
        "magnetic": _fit_fixture(0.18, 1.7, [0.15, 0.25, 0.5]),
        "mixed": _fit_fixture(0.20, 2.2, [0.15, 0.25, 0.5]),
        "qe": {"tap_mm": 0.8, "qe_extracted": 12.0},
        "provenance": {
            "date": "2026-08-15T00:00:00",
            "hfss_version": "2024.2",
            "method": "test fixture; no solver launched",
            "substrate": {"h_mm": 0.508},
        },
    }


def _write_calibration(path: Path, value: dict | None = None) -> Path:
    path.write_text(
        yaml_io.dumps(value or _sample_calibration(), indent=2), encoding="utf-8"
    )
    return path


def _calib_snapshot() -> dict:
    return {name: dict(values) for name, values in realization.CALIB.items()}


def _fake_hfss(calls: list) -> rerun.HfssRunner:
    def validate(
        geometry_path,
        fstart_hz,
        fstop_hz,
        *,
        npts,
        out_s2p,
        project_dir,
        version,
    ):
        geometry_path = Path(geometry_path)
        geometry = yaml_io.loads(geometry_path.read_text(encoding="utf-8"))
        calls.append(
            {
                "geometry_path": geometry_path,
                "geometry": geometry,
                "npts": npts,
                "project_dir": Path(project_dir),
                "version": version,
            }
        )
        f_hz = np.linspace(float(fstart_hz), float(fstop_hz), 41)
        x = (f_hz - 2.44e9) / 1.1e8
        s21_db = -35.0 + 34.0 * np.exp(-(x * x))
        s11_db = -4.0 - 12.0 * np.exp(-(x * x))
        s11 = 10.0 ** (s11_db / 20.0) + 0.0j
        s21 = 10.0 ** (s21_db / 20.0) + 0.0j
        fexport.write_touchstone(
            str(out_s2p),
            f_hz,
            {"S11": s11, "S21": s21, "S22": s11},
        )
        return {
            "s2p_path": str(out_s2p),
            "f_hz": f_hz.tolist(),
            "s11_db": s11_db.tolist(),
            "s21_db": s21_db.tolist(),
            "project_path": str(Path(project_dir) / "fake.aedt"),
        }

    return validate


def _metric(
    *,
    shift_pct: float | None,
    f0_est_hz: float | None,
    worst_s11_db: float,
) -> dict:
    return {
        "s21_peak_db": -1.0,
        "f0_est_hz": f0_est_hz,
        "f0_target_hz": 2.44e9,
        "f0_shift_pct": shift_pct,
        "bw_3db_hz": 205e6 if f0_est_hz is not None else None,
        "worst_inband_rl_db": worst_s11_db,
        "zero_freqs_hz": [],
    }


def test_no_hfss_run_is_deterministic_and_restores_calib(tmp_path) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    before = _calib_snapshot()
    first = rerun.run_calibrated_rerun(
        calibration_path, tmp_path / "run-a", circuit_npts=101
    )
    second = rerun.run_calibrated_rerun(
        calibration_path, tmp_path / "run-b", circuit_npts=101
    )
    assert realization.CALIB == before

    required = {
        "spec.yaml",
        "calibration_snapshot.yaml",
        "geometry.yaml",
        "layout.svg",
        "layout.dxf",
        "circuit_response.s2p",
        "circuit_metrics.yaml",
        "validation_metrics.yaml",
        "design_report.md",
        "run_manifest.yaml",
    }
    assert required <= set(first["artifacts"])
    for name in required:
        assert (tmp_path / "run-a" / name).read_bytes() == (
            tmp_path / "run-b" / name
        ).read_bytes()

    geometry = yaml_io.loads((tmp_path / "run-a" / "geometry.yaml").read_text())
    assert geometry["schema"] == "metaclaw.filter-geometry/1.0"
    assert geometry["meta"]["fidelity"] == rerun.GEOMETRY_FIDELITY
    assert "Applied fitted CALIB curves" in geometry["design_log"][0]
    assert geometry["couplings"]["gaps_mm"]
    validation = yaml_io.loads(
        (tmp_path / "run-a" / "validation_metrics.yaml").read_text()
    )
    assert validation["requested"] is False
    assert validation["iterations"] == []
    assert validation["baseline_comparison"]["status"] == "not-evaluated"
    report = (tmp_path / "run-a" / "design_report.md").read_text()
    assert rerun.CIRCUIT_FIDELITY in report
    assert rerun.HFSS_FIDELITY in report
    assert "-4.88 dB" in report
    assert "not evaluated" in report


def test_incomplete_calibration_fails_closed_without_mutation(tmp_path) -> None:
    calibration = _sample_calibration()
    del calibration["mixed"]
    path = _write_calibration(tmp_path / "incomplete.yaml", calibration)
    before = _calib_snapshot()
    with pytest.raises(rerun.CalibrationInputError, match="mixed"):
        rerun.run_calibrated_rerun(path, tmp_path / "out", circuit_npts=51)
    assert realization.CALIB == before
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda fit: fit.__setitem__("r2", 0.899), "fit-quality gate"),
        (lambda fit: fit.pop("r2"), "numeric r2"),
        (lambda fit: fit.__setitem__("points", fit["points"][:2]), "measured points"),
        (
            lambda fit: fit.__setitem__(
                "points", [dict(fit["points"][0]) for _ in range(3)]
            ),
            "distinct measured gaps",
        ),
        (
            lambda fit: fit["points"][1].__setitem__(
                "k_extracted", fit["points"][0]["k_extracted"] * 1.01
            ),
            "failed recomputed fit-quality gates",
        ),
        (
            lambda fit: fit["points"][1].__setitem__(
                "k_extracted", fit["points"][1]["k_extracted"] * 0.70
            ),
            "failed recomputed fit-quality gates",
        ),
        (lambda fit: fit.__setitem__("k0", fit["k0"] * 1.01), "does not match"),
    ],
)
def test_low_quality_calibration_fails_closed_without_output(
    tmp_path, mutation, message
) -> None:
    calibration = _sample_calibration()
    mutation(calibration["electric"])
    path = _write_calibration(tmp_path / "bad-quality.yaml", calibration)
    before = _calib_snapshot()
    with pytest.raises(rerun.CalibrationInputError, match=message):
        rerun.run_calibrated_rerun(path, tmp_path / "out", circuit_npts=51)
    assert realization.CALIB == before
    assert not (tmp_path / "out").exists()


def test_exactly_one_percent_shift_does_not_redesign(monkeypatch, tmp_path) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    hfss_calls: list = []
    design_calls: list = []
    real_design = realization.design_open_loop_filter

    def design_spy(spec, matrix):
        design_calls.append(asdict(spec))
        return real_design(spec, matrix)

    monkeypatch.setattr(realization, "design_open_loop_filter", design_spy)
    monkeypatch.setattr(
        rerun,
        "_metrics_from_hfss",
        lambda *args, **kwargs: _metric(
            shift_pct=1.0, f0_est_hz=2.44e9 * 1.01, worst_s11_db=-7.0
        ),
    )
    result = rerun.run_calibrated_rerun(
        calibration_path,
        tmp_path / "out",
        hfss=True,
        hfss_runner=_fake_hfss(hfss_calls),
        circuit_npts=81,
        hfss_npts=41,
    )
    assert len(hfss_calls) == 1
    assert len(design_calls) == 1
    assert result["validation"]["redesign"]["triggered"] is False
    assert len(result["validation"]["iterations"]) == 1
    assert not (tmp_path / "out" / "geometry_redesign.yaml").exists()
    assert result["validation"]["iterations"][0]["fidelity"] == rerun.HFSS_FIDELITY


def test_shift_over_one_percent_regenerates_once_and_runs_exactly_twice(
    monkeypatch, tmp_path
) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    hfss_calls: list = []
    design_calls: list = []
    real_design = realization.design_open_loop_filter
    target_f0 = 2.44e9
    first_f0 = target_f0 * 1.025
    metrics = iter(
        [
            _metric(shift_pct=2.5, f0_est_hz=first_f0, worst_s11_db=-6.0),
            _metric(shift_pct=0.2, f0_est_hz=target_f0 * 1.002, worst_s11_db=-10.0),
        ]
    )

    def design_spy(spec, matrix):
        design_calls.append(asdict(spec))
        return real_design(spec, matrix)

    def metric_fake(*args, **kwargs):
        return next(metrics)

    monkeypatch.setattr(realization, "design_open_loop_filter", design_spy)
    monkeypatch.setattr(rerun, "_metrics_from_hfss", metric_fake)
    monkeypatch.setattr(
        rerun.flagship,
        "_scale_resonators",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("polygon scaling must never be called")
        ),
    )

    result = rerun.run_calibrated_rerun(
        calibration_path,
        tmp_path / "out",
        hfss=True,
        hfss_runner=_fake_hfss(hfss_calls),
        circuit_npts=81,
        hfss_npts=41,
    )
    assert len(hfss_calls) == 2
    assert len(design_calls) == 2
    assert hfss_calls[0]["geometry_path"].name == "geometry.yaml"
    assert hfss_calls[1]["geometry_path"].name == "geometry_redesign.yaml"
    assert design_calls[0]["f0_hz"] == pytest.approx(target_f0)
    expected_ratio = target_f0 / first_f0
    assert design_calls[1]["f0_hz"] == pytest.approx(target_f0 * expected_ratio)
    assert design_calls[1]["bw_hz"] == pytest.approx(200e6 * expected_ratio)
    assert (
        design_calls[1]["bw_hz"] / design_calls[1]["f0_hz"]
        == pytest.approx(200e6 / target_f0)
    )

    validation = result["validation"]
    assert validation["redesign"]["triggered"] is True
    assert validation["redesign"]["method"] == "design_open_loop_filter"
    assert validation["redesign"]["geometric_scaling_used"] is False
    assert len(validation["iterations"]) == 2
    comparison = validation["baseline_comparison"]
    assert comparison["status"] == "improved"
    assert comparison["return_loss_change_db"] == pytest.approx(5.12)

    redesign_geometry = yaml_io.loads(
        (tmp_path / "out" / "geometry_redesign.yaml").read_text()
    )
    regeneration = redesign_geometry["meta"]["regeneration"]
    assert regeneration["method"] == "design_open_loop_filter"
    assert regeneration["geometric_scaling_used"] is False
    assert (tmp_path / "out" / "spec_redesign.yaml").is_file()
    assert (tmp_path / "out" / "hfss_response_iteration2.s2p").is_file()
    assert not (tmp_path / "out" / "hfss_response_iteration3.s2p").exists()


def test_missing_hfss_center_frequency_skips_redesign(monkeypatch, tmp_path) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    hfss_calls: list = []
    monkeypatch.setattr(
        rerun,
        "_metrics_from_hfss",
        lambda *args, **kwargs: _metric(
            shift_pct=None, f0_est_hz=None, worst_s11_db=-4.0
        ),
    )
    result = rerun.run_calibrated_rerun(
        calibration_path,
        tmp_path / "out",
        hfss=True,
        hfss_runner=_fake_hfss(hfss_calls),
        circuit_npts=51,
        hfss_npts=41,
    )
    assert len(hfss_calls) == 1
    assert result["validation"]["redesign"]["triggered"] is False
    assert "no extractable" in result["validation"]["redesign"]["reason"]


def test_hfss_touchstone_is_required_and_calib_is_restored(monkeypatch, tmp_path) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    before = _calib_snapshot()

    def fake_without_artifact(*args, **kwargs):
        f_hz = np.linspace(1.8e9, 3.2e9, 5)
        return {
            "f_hz": f_hz.tolist(),
            "s11_db": [-10.0] * 5,
            "s21_db": [-3.0] * 5,
        }

    with pytest.raises(RuntimeError, match="Touchstone artifact"):
        rerun.run_calibrated_rerun(
            calibration_path,
            tmp_path / "out",
            hfss=True,
            hfss_runner=fake_without_artifact,
            circuit_npts=51,
        )
    assert realization.CALIB == before


def test_cli_defaults_to_no_hfss_and_missing_calibration_is_input_error(
    monkeypatch, tmp_path
) -> None:
    args = rerun.parse_args([])
    assert args.hfss is False
    assert Path(args.calibration) == rerun.DEFAULT_CALIBRATION_PATH
    assert Path(args.out_dir) == rerun.DEFAULT_OUT_DIR

    rc = rerun.main(
        [
            "--calibration",
            str(tmp_path / "missing.yaml"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 2
    assert not (tmp_path / "out").exists()


def test_public_hfss_path_fails_closed_before_outputs(tmp_path) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    out = tmp_path / "blocked-hfss"
    with pytest.raises(rerun.CalibrationInputError, match="not admitted"):
        rerun.run_calibrated_rerun(calibration_path, out, hfss=True)
    assert not out.exists()
    assert rerun.main([
        "--calibration", str(calibration_path),
        "--out-dir", str(out),
        "--hfss",
    ]) == 2
    assert not out.exists()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"fstart_hz": 3e9, "fstop_hz": 2e9}, "fstart"),
        ({"circuit_npts": 2}, "npts"),
        ({"hfss_npts": 2}, "hfss_npts"),
    ],
)
def test_invalid_sweep_inputs_fail_before_outputs(tmp_path, kwargs, message) -> None:
    calibration_path = _write_calibration(tmp_path / "calib_hfss.yaml")
    with pytest.raises(rerun.CalibrationInputError, match=message):
        rerun.run_calibrated_rerun(
            calibration_path, tmp_path / "out", **kwargs
        )
    assert not (tmp_path / "out").exists()
