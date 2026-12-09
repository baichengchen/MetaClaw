from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from metaclaw_core import yaml_io
from filterlib.artifact_io import artifact_identity
from pathlib import Path

import numpy as np
import pytest

from filterlib.demo_multimode_filter import (
    default_spec,
    deterministic_calibration_fixture,
    parse_args,
    run_demo,
)
from filterlib.export import write_touchstone
from filterlib.hfss_validate import validate_geometry_dict
from filterlib.multimode import (
    CALIBRATION_SCHEMA,
    MODE_LABELS,
    CalibrationError,
    LiveCalibrationRefused,
    SplitPeakProbe,
    coupling_from_split_peaks,
    dual_mode_coupling_matrix,
    dual_mode_square_loop_geometry,
    find_split_peaks,
    fit_corner_perturbation_calibration,
    four_mode_network,
    multimode_sparameters,
    perturbation_for_modal_coupling,
    predict_modal_coupling,
    preflight_live_hfss_calibration,
    run_live_hfss_calibration,
    run_per_launch_compatibility_calibration,
    run_three_probe_campaign,
    single_loop_calibration_probe_geometry,
    split_peaks_for_coupling,
)
from filterlib.response import cm_sparams_bandpass
from filterlib.spec import FilterSpec
from touchstone_utils import parse_touchstone


def _fixture(
    *,
    sizes: tuple[float, float, float] = (0.30, 0.50, 0.70),
    couplings: tuple[float, float, float] = (0.03, 0.05, 0.07),
    loop_side_mm: float = 20.0,
    strict: bool = True,
) -> dict:
    probes = []
    for size, coupling in zip(sizes, couplings):
        f_low, f_high = split_peaks_for_coupling(2.44e9, coupling)
        probes.append(SplitPeakProbe(size, f_low, f_high))
    return fit_corner_perturbation_calibration(
        probes, loop_side_mm, strict=strict
    )


def _double_peak_touchstone(path: Path, coupling: float) -> dict:
    f_low, f_high = split_peaks_for_coupling(2.44e9, coupling)
    f_hz = np.linspace(2.15e9, 2.73e9, 581)
    sigma = 8.0e6
    s21_db = (
        -55.0
        + 49.0 * np.exp(-0.5 * ((f_hz - f_low) / sigma) ** 2)
        + 47.0 * np.exp(-0.5 * ((f_hz - f_high) / sigma) ** 2)
    )
    s21 = 10.0 ** (s21_db / 20.0) + 0j
    s11 = np.sqrt(np.maximum(0.0, 1.0 - np.abs(s21) ** 2)) + 0j
    write_touchstone(
        str(path),
        f_hz,
        {"S11": s11, "S21": s21, "S22": s11},
    )
    extracted = find_split_peaks(f_hz, s21_db)
    return {
        "path": path,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "f_low_hz": extracted["f_low_hz"],
        "f_high_hz": extracted["f_high_hz"],
    }


def _hfss_probe(path: Path, size: float, coupling: float) -> SplitPeakProbe:
    artifact = _double_peak_touchstone(path, coupling)
    return SplitPeakProbe(
        perturbation_mm=size,
        f_low_hz=artifact["f_low_hz"],
        f_high_hz=artifact["f_high_hz"],
        source="hfss",
        touchstone_path=str(path),
        touchstone_sha256=artifact["sha256"],
        solver_succeeded=True,
    )


def _polygon_area(points) -> float:
    return 0.5 * sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )


def test_split_peak_coupling_round_trip() -> None:
    for coupling in (0.001, 0.035, 0.20, 0.75):
        f_low, f_high = split_peaks_for_coupling(2.44e9, coupling)
        assert np.sqrt(f_low * f_high) == pytest.approx(2.44e9)
        assert coupling_from_split_peaks(f_low, f_high) == pytest.approx(coupling, abs=1e-14)


@pytest.mark.parametrize(
    "f_low,f_high",
    [(0.0, 2.0), (-1.0, 2.0), (2.0, 2.0), (3.0, 2.0)],
)
def test_split_peak_coupling_rejects_invalid_order_or_frequency(f_low, f_high) -> None:
    with pytest.raises(ValueError):
        coupling_from_split_peaks(f_low, f_high)


def test_peak_extractor_selects_two_most_prominent_peaks(tmp_path: Path) -> None:
    artifact = _double_peak_touchstone(tmp_path / "split.s2p", 0.05)
    parsed = parse_touchstone(str(artifact["path"]))
    result = find_split_peaks(parsed["freq_hz"], parsed["S21_mag_db"])
    assert result["f_low_hz"] == pytest.approx(artifact["f_low_hz"], abs=1.0e6)
    assert result["f_high_hz"] == pytest.approx(artifact["f_high_hz"], abs=1.0e6)
    assert result["candidate_peak_count"] >= 2


def test_peak_extractor_fails_closed_when_modes_are_unresolved() -> None:
    f_hz = np.linspace(2.0e9, 3.0e9, 101)
    one_peak = -40.0 + 35.0 * np.exp(-((f_hz - 2.44e9) / 30e6) ** 2)
    with pytest.raises(CalibrationError, match="resolve two peaks"):
        find_split_peaks(f_hz, one_peak)


def test_three_probe_fixture_fit_is_deterministic_and_invertible() -> None:
    calibration_1 = _fixture()
    calibration_2 = _fixture()
    assert calibration_1 == calibration_2
    assert calibration_1["schema"] == CALIBRATION_SCHEMA
    assert calibration_1["validation"]["passed"] is True
    assert calibration_1["validation"]["r2"] == pytest.approx(1.0)
    assert calibration_1["evidence"] == {
        "scope": "deterministic_fixture_only",
        "scientific_evidence": False,
        "solver_claimed": False,
        "probe_count": 3,
        "all_artifacts_hash_verified": False,
    }
    assert predict_modal_coupling(calibration_1, 0.42) == pytest.approx(0.042)
    assert perturbation_for_modal_coupling(calibration_1, 0.042) == pytest.approx(0.42)


def test_calibration_sorts_inputs_but_requires_three_distinct_sizes() -> None:
    f1a, f1b = split_peaks_for_coupling(2.44e9, 0.03)
    f2a, f2b = split_peaks_for_coupling(2.44e9, 0.05)
    f3a, f3b = split_peaks_for_coupling(2.44e9, 0.07)
    probes = [
        SplitPeakProbe(0.7, f3a, f3b),
        SplitPeakProbe(0.3, f1a, f1b),
        SplitPeakProbe(0.5, f2a, f2b),
    ]
    fitted = fit_corner_perturbation_calibration(probes, 20.0)
    assert [p["perturbation_mm"] for p in fitted["points"]] == [0.3, 0.5, 0.7]
    with pytest.raises(CalibrationError, match="exactly 3"):
        fit_corner_perturbation_calibration(probes[:2], 20.0)
    with pytest.raises(CalibrationError, match="distinct"):
        fit_corner_perturbation_calibration([probes[0], probes[0], probes[1]], 20.0)


def test_calibration_rejects_nonmonotonic_measurements() -> None:
    with pytest.raises(CalibrationError, match="increase"):
        _fixture(couplings=(0.03, 0.08, 0.07))


def test_calibration_can_return_but_not_use_failed_validation() -> None:
    calibration = _fixture(couplings=(0.01, 0.05, 0.09), strict=False)
    assert calibration["validation"]["passed"] is False
    with pytest.raises(CalibrationError, match="not passed"):
        predict_modal_coupling(calibration, 0.5)


def test_calibration_refuses_extrapolation_and_fixture_as_hfss() -> None:
    calibration = _fixture()
    with pytest.raises(CalibrationError, match="outside calibrated range"):
        predict_modal_coupling(calibration, 0.9)
    assert predict_modal_coupling(calibration, 0.9, allow_extrapolation=True) == pytest.approx(0.09)
    with pytest.raises(CalibrationError, match="production HFSS calibration evidence is unavailable"):
        predict_modal_coupling(calibration, 0.5, require_hfss_evidence=True)


def test_forged_and_rehashed_hfss_scope_is_not_an_attestation() -> None:
    forged = _fixture()
    forged["evidence"]["scope"] = "hfss_solved_single_owned_session"
    forged["evidence"]["scientific_evidence"] = True
    forged.pop("calibration_sha256")
    forged["calibration_sha256"] = artifact_identity(forged)
    with pytest.raises(CalibrationError, match="self-declared scopes"):
        predict_modal_coupling(
            forged, 0.5, require_hfss_evidence=True
        )


def test_calibration_hash_detects_content_tampering() -> None:
    calibration = _fixture()
    calibration["slope_per_mm"] = 999.0
    with pytest.raises(CalibrationError, match="SHA256|sha256"):
        predict_modal_coupling(calibration, 0.5)


def test_fixture_cannot_claim_solver_success() -> None:
    f_low, f_high = split_peaks_for_coupling(2.44e9, 0.05)
    with pytest.raises(CalibrationError, match="cannot claim"):
        fit_corner_perturbation_calibration(
            [
                SplitPeakProbe(size, f_low, f_high, solver_succeeded=True)
                for size in (0.3, 0.5, 0.7)
            ],
            20.0,
        )


def test_hfss_fit_reextracts_and_hash_verifies_all_three_artifacts(tmp_path: Path) -> None:
    probes = [
        _hfss_probe(tmp_path / f"p{index}.s2p", size, 0.1 * size)
        for index, size in enumerate((0.3, 0.5, 0.7), start=1)
    ]
    calibration = fit_corner_perturbation_calibration(probes, 20.0)
    assert calibration["validation"]["passed"] is True
    assert calibration["evidence"]["scope"] == "hash_bound_hfss_touchstone_unattested"
    assert calibration["evidence"]["scientific_evidence"] is False
    assert calibration["evidence"]["solver_claimed"] is True
    assert calibration["evidence"]["all_artifacts_hash_verified"] is True
    assert all(point["evidence"]["touchstone_points"] == 581 for point in calibration["points"])
    assert all(point["evidence"]["scientific_evidence"] is False for point in calibration["points"])
    assert all(point["evidence"]["solver_claimed"] is True for point in calibration["points"])


def test_hfss_fit_rejects_hash_mismatch_and_peak_mismatch(tmp_path: Path) -> None:
    good = _hfss_probe(tmp_path / "good.s2p", 0.3, 0.03)
    bad_hash = SplitPeakProbe(
        **{**good.__dict__, "touchstone_sha256": "0" * 64}
    )
    with pytest.raises(CalibrationError, match="hash mismatch"):
        fit_corner_perturbation_calibration([bad_hash, good, good], 20.0)
    bad_peaks = SplitPeakProbe(
        **{**good.__dict__, "f_low_hz": good.f_low_hz - 20e6}
    )
    with pytest.raises(CalibrationError, match="do not match"):
        fit_corner_perturbation_calibration([bad_peaks, good, good], 20.0)


def test_default_four_mode_matrix_is_explicit_symmetric_chain() -> None:
    spec = default_spec()
    matrix = dual_mode_coupling_matrix(spec)
    assert matrix.shape == (6, 6)
    assert np.array_equal(matrix, matrix.T)
    allowed = {(i, i) for i in range(6)}
    allowed.update((i, i + 1) for i in range(5))
    allowed.update((i + 1, i) for i in range(5))
    assert all(matrix[i, j] == 0.0 for i in range(6) for j in range(6) if (i, j) not in allowed)
    network = four_mode_network(spec)
    assert network["mode_labels"] == list(MODE_LABELS)
    assert network["physical_resonators"] == {
        "loop_a": ["loop_a_mode_x", "loop_a_mode_y"],
        "loop_b": ["loop_b_mode_x", "loop_b_mode_y"],
    }


def test_calibrated_modal_couplings_only_replace_the_two_internal_edges() -> None:
    spec = default_spec()
    baseline = dual_mode_coupling_matrix(spec)
    replaced = dual_mode_coupling_matrix(spec, loop_modal_couplings=(0.04, 0.06))
    changed = np.argwhere(np.abs(replaced - baseline) > 1e-14)
    assert {tuple(index) for index in changed} == {(1, 2), (2, 1), (3, 4), (4, 3)}
    fbw = spec.bw_hz / spec.f0_hz
    assert replaced[1, 2] * fbw == pytest.approx(0.04)
    assert replaced[3, 4] * fbw == pytest.approx(0.06)


def test_multimode_sparameters_delegate_exactly_and_conserve_lossless_power() -> None:
    spec = default_spec()
    matrix = dual_mode_coupling_matrix(spec)
    f_hz = np.linspace(1.9e9, 3.0e9, 777)
    actual = multimode_sparameters(matrix, f_hz, spec.f0_hz, spec.bw_hz)
    reference = cm_sparams_bandpass(matrix, f_hz, spec.f0_hz, spec.bw_hz)
    for key in ("S11", "S21", "S22"):
        assert np.array_equal(actual[key], reference[key])
    balance = np.abs(actual["S11"]) ** 2 + np.abs(actual["S21"]) ** 2
    assert np.max(np.abs(balance - 1.0)) < 1e-12
    assert actual["evidence_scope"] == "circuit_exact"
    assert actual["full_wave_validated"] is False


def test_four_mode_model_rejects_wrong_order_and_unmapped_finite_zeros() -> None:
    wrong_order = FilterSpec(2.44e9, 200e6, 3, 20.0, [])
    with pytest.raises(ValueError, match="order == 4"):
        dual_mode_coupling_matrix(wrong_order)
    finite_zero = FilterSpec(2.44e9, 200e6, 4, 20.0, [1.8, -1.8])
    with pytest.raises(ValueError, match="finite transmission-zero"):
        dual_mode_coupling_matrix(finite_zero)
    wrong_technology = FilterSpec(
        2.44e9,
        200e6,
        4,
        20.0,
        [],
        technology="microstrip_open_loop",
    )
    with pytest.raises(ValueError, match="microstrip_dual_mode_square_loop"):
        dual_mode_coupling_matrix(wrong_technology)


def test_two_loop_geometry_matches_pinned_contract_and_has_ccw_shapes() -> None:
    spec = default_spec()
    provisional = four_mode_network(spec)
    geometry = dual_mode_square_loop_geometry(spec, provisional, (0.5, 0.6))
    validate_geometry_dict(geometry)
    assert geometry["meta"]["physical_resonator_count"] == 2
    assert geometry["meta"]["resonant_mode_count"] == 4
    ids = {shape["id"] for shape in geometry["shapes"]}
    assert {"loop_a_corner_perturbation", "loop_b_corner_perturbation", "feed_in", "feed_out"} <= ids
    assert all(_polygon_area(shape["points_mm"]) > 0.0 for shape in geometry["shapes"])
    assert geometry["meta"]["fidelity"]["hfss_validated"] is False
    assert geometry["meta"]["fidelity"]["performance_claim"] is False
    assert geometry["meta"]["network_sha256"] == provisional["network_sha256"]


def test_geometry_rejects_network_tampering_and_calibration_tab_mismatch() -> None:
    spec = default_spec()
    with pytest.raises(CalibrationError, match="loop_side_mm"):
        four_mode_network(
            spec,
            calibration=_fixture(loop_side_mm=20.0),
            perturbations_mm=(0.4, 0.5),
        )
    provisional = dual_mode_square_loop_geometry(
        spec, four_mode_network(spec), (0.4, 0.5)
    )
    loop_side = provisional["meta"]["dimensions"]["outer_side_mm"]
    calibration = _fixture(loop_side_mm=loop_side)
    network = four_mode_network(
        spec, calibration=calibration, perturbations_mm=(0.4, 0.5)
    )
    with pytest.raises(CalibrationError, match="do not match"):
        dual_mode_square_loop_geometry(spec, network, (0.4, 0.6))
    tampered = yaml_io.loads(yaml_io.dumps(network))
    tampered["coupling_matrix"][1][2] += 1.0
    with pytest.raises(ValueError, match="network_sha256"):
        dual_mode_square_loop_geometry(spec, tampered, (0.4, 0.5))


def test_isolated_probe_geometry_is_distinct_and_valid() -> None:
    geometry = single_loop_calibration_probe_geometry(default_spec(), 0.55)
    validate_geometry_dict(geometry)
    assert geometry["meta"]["calibration_probe"] is True
    assert geometry["meta"]["fidelity"]["solver_status"] == "not_run"
    assert len([s for s in geometry["shapes"] if s["id"].startswith("probe_loop")]) == 5


def test_single_session_campaign_keeps_three_unattested_artifacts_in_one_context(tmp_path: Path) -> None:
    counts = {"factory": 0, "enter": 0, "exit": 0, "solve": 0}
    session = object()

    @contextmanager
    def factory():
        counts["factory"] += 1
        counts["enter"] += 1
        try:
            yield session
        finally:
            counts["exit"] += 1

    def solve(received, size: float, index: int):
        assert received is session
        counts["solve"] += 1
        path = tmp_path / f"probe_{index}.s2p"
        _double_peak_touchstone(path, 0.1 * size)
        return {"solver_succeeded": True, "touchstone_path": str(path)}

    calibration = run_three_probe_campaign(
        (0.7, 0.3, 0.5),
        session_factory=factory,
        probe_solver=solve,
        loop_side_mm=20.0,
    )
    assert counts == {"factory": 1, "enter": 1, "exit": 1, "solve": 3}
    assert calibration["execution"]["mode"] == "single_owned_session"
    assert calibration["execution"]["session_count"] == 1
    assert calibration["execution"]["probe_count"] == 3
    assert calibration["execution"]["live_provenance_attested"] is False
    assert calibration["execution"]["synthetic_exclusion_verified"] is False
    assert calibration["execution"]["provenance"] == "unattested injected session and artifacts"
    assert len(calibration["execution"]["probe_artifacts"]) == 3
    assert calibration["evidence"]["scope"] == "hash_bound_hfss_touchstone_unattested"
    assert calibration["evidence"]["scientific_evidence"] is False


def test_single_session_campaign_fails_closed_on_missing_artifact(tmp_path: Path) -> None:
    @contextmanager
    def factory():
        yield object()

    def solve(_session, _size, _index):
        return {"solver_succeeded": True, "touchstone_path": tmp_path / "missing.s2p"}

    with pytest.raises(CalibrationError, match="missing"):
        run_three_probe_campaign(
            (0.3, 0.5, 0.7),
            session_factory=factory,
            probe_solver=solve,
            loop_side_mm=20.0,
        )


def test_live_route_refuses_before_session_factory_when_launch_is_not_authorized(
    monkeypatch, tmp_path: Path
) -> None:
    def explode(*_args, **_kwargs):
        raise AssertionError("session factory must not be touched")

    monkeypatch.setattr("filterlib.multimode._owned_pyaedt_desktop", explode)
    with pytest.raises(LiveCalibrationRefused):
        run_live_hfss_calibration(
            default_spec(),
            (0.3, 0.5, 0.7),
            tmp_path / "live",
            allow_launch=False,
            coordination_confirmed=False,
        )
    assert not (tmp_path / "live").exists()


def test_per_launch_fallback_is_never_automatic(tmp_path: Path) -> None:
    with pytest.raises(LiveCalibrationRefused, match="acknowledge"):
        run_per_launch_compatibility_calibration(
            default_spec(),
            (0.3, 0.5, 0.7),
            tmp_path / "fallback",
            acknowledge_no_session_reuse=False,
        )


def test_preflight_is_no_launch_and_describes_both_routes() -> None:
    preflight = preflight_live_hfss_calibration(
        (0.3, 0.5, 0.7), allow_launch=False, coordination_confirmed=False
    )
    assert preflight["route"] == "pyaedt-single-owned-desktop-three-probe-campaign"
    assert preflight["checks"]["launch_authorized"] is False
    assert preflight["can_launch"] is False
    assert preflight["session_reuse"]["verified_live_in_this_artifact"] is False
    assert preflight["compatibility_fallback"]["automatic"] is False
    assert preflight["checks"]["production_evidence_contract_ready"] is False
    assert preflight["session_reuse"]["production_admitted"] is False


def test_even_fully_authorized_flags_cannot_bypass_production_evidence_gate(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("filterlib.multimode._aedt_process_inventory", lambda: ([], None))

    def explode(*_args, **_kwargs):
        raise AssertionError("PyAEDT factory must remain unreachable")

    monkeypatch.setattr("filterlib.multimode._owned_pyaedt_desktop", explode)
    with pytest.raises(LiveCalibrationRefused, match="not admitted"):
        run_live_hfss_calibration(
            default_spec(),
            (0.3, 0.5, 0.7),
            tmp_path / "live",
            allow_launch=True,
            coordination_confirmed=True,
        )
    assert not (tmp_path / "live").exists()
    with pytest.raises(LiveCalibrationRefused, match="not admitted"):
        run_per_launch_compatibility_calibration(
            default_spec(),
            (0.3, 0.5, 0.7),
            tmp_path / "fallback",
            acknowledge_no_session_reuse=True,
            allow_launch=True,
            coordination_confirmed=True,
        )
    assert not (tmp_path / "fallback").exists()


def test_demo_generates_self_consistent_no_launch_evidence_bundle(tmp_path: Path) -> None:
    manifest = run_demo(tmp_path)
    assert manifest["outcome"] == "no_launch_circuit_and_geometry_artifacts_generated"
    assert manifest["synthetic_success_path"] is False
    expected = {
        "spec.yaml",
        "calibration_fixture.yaml",
        "calibration_used.yaml",
        "hfss_preflight.yaml",
        "coupling_matrix.yaml",
        "circuit_response.s2p",
        "circuit_response.yaml",
        "circuit_response.svg",
        "geometry.yaml",
        "geometry.svg",
        "geometry.dxf",
        "fidelity.yaml",
        "design_report.md",
    }
    assert {item["path"] for item in manifest["artifacts"]} == expected
    for artifact in manifest["artifacts"]:
        path = tmp_path / artifact["path"]
        assert path.stat().st_size == artifact["bytes"]
        assert sha256(path.read_bytes()).hexdigest() == artifact["sha256"]
    fixture = yaml_io.loads((tmp_path / "calibration_fixture.yaml").read_text())
    used = yaml_io.loads((tmp_path / "calibration_used.yaml").read_text())
    fidelity = yaml_io.loads((tmp_path / "fidelity.yaml").read_text())
    geometry = yaml_io.read_yaml(tmp_path / "geometry.yaml")
    parsed = parse_touchstone(str(tmp_path / "circuit_response.s2p"))
    assert fixture["evidence"]["scope"] == "deterministic_fixture_only"
    assert fixture["fixture_declaration"]["hfss_run"] is False
    assert used["calibration_sha256"] == manifest["calibration_sha256"]
    assert fidelity["geometry"]["hfss_validated"] is False
    assert fidelity["no_synthetic_success_path"] is True
    validate_geometry_dict(geometry)
    assert parsed["parse_complete"] is True
    assert parsed["n_ports"] == 2
    assert parsed["n_points"] == 1401
    assert all(manifest["design_binding"].values())
    report = (tmp_path / "design_report.md").read_text(encoding="utf-8")
    assert "not HFSS calibration evidence" in report
    assert "No HFSS solve was launched" in report


def test_demo_cli_defaults_remain_no_launch() -> None:
    args = parse_args([])
    assert args.live_hfss is False
    assert args.allow_launch is False
    assert args.coordination_confirmed is False
    assert args.per_launch_compatibility_fallback is False
