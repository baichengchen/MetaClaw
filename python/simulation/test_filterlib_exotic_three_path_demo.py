"""No-launch artifact tests for the deterministic Hydra-6 bundle."""

from __future__ import annotations

from hashlib import sha256
from metaclaw_core import yaml_io
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from filterlib.demo_exotic_three_path import (
    DEFAULT_QU,
    HYDRA_CROSS_COUPLINGS,
    HYDRA_EDGES,
    HYDRA_INITIAL_MATRIX,
    NODE_LABELS,
    PASSBAND_METRIC_POINTS,
    TOLERANCE_PASSBAND_POINTS,
    default_spec,
    main,
    parse_args,
    run_demo,
)
from touchstone_utils import parse_touchstone


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    out_dir = tmp_path_factory.mktemp("hydra6") / "bundle"
    manifest = run_demo(
        out_dir,
        npts=501,
        tolerance_trials=32,
        cascade_starts=1,
    )
    return out_dir, manifest


def _yaml(path: Path) -> dict:
    return yaml_io.loads(path.read_text(encoding="utf-8"))


def test_default_spec_is_the_canonical_lumped_no_geometry_contract() -> None:
    spec = default_spec()
    assert spec.f0_hz == 2.44e9
    assert spec.bw_hz == 200e6
    assert spec.order == 6
    assert spec.return_loss_db == 20.0
    assert spec.tx_zeros == [-2.4, -1.35, 1.55, 2.8]
    assert spec.topology == "parallel_3x2_6"
    assert spec.technology == "lumped"
    assert spec.substrate is None


def test_bundle_is_complete_hash_bound_and_touchstone_parseable(bundle) -> None:
    out_dir, manifest = bundle
    assert manifest["status"] == "circuit_exact_no_fullwave"
    assert manifest["circuit_contract_satisfied"] is True
    assert manifest["fullwave_validated"] is False
    assert manifest["synthetic_success_path"] is False
    expected = {
        "spec.yaml",
        "topology_contract.yaml",
        "coupling_matrix.yaml",
        "circuit_metrics.yaml",
        "strict_cascade_negative_control.yaml",
        "tolerance_summary.yaml",
        "tolerance_samples.csv",
        "fidelity.yaml",
        "circuit_response.s2p",
        "circuit_response_qu600.s2p",
        "circuit_response.svg",
        "topology.svg",
        "concept_mapping.svg",
        "design_report.md",
    }
    assert {entry["path"] for entry in manifest["artifacts"]} == expected
    for entry in manifest["artifacts"]:
        path = out_dir / entry["path"]
        content = path.read_bytes()
        assert len(content) == entry["bytes"]
        assert sha256(content).hexdigest() == entry["sha256"]
    assert all(manifest["design_binding"].values())
    persisted = _yaml(out_dir / "manifest.yaml")
    assert persisted == manifest

    ideal = parse_touchstone(str(out_dir / "circuit_response.s2p"))
    qu600 = parse_touchstone(str(out_dir / "circuit_response_qu600.s2p"))
    for parsed in (ideal, qu600):
        assert parsed["parse_complete"] is True
        assert parsed["n_ports"] == 2
        assert parsed["n_points"] == 501


def test_topology_has_three_paths_recombination_and_exact_pinned_triangle(bundle) -> None:
    out_dir, _manifest = bundle
    topology = _yaml(out_dir / "topology_contract.yaml")
    matrix_payload = _yaml(out_dir / "coupling_matrix.yaml")
    matrix = np.asarray(matrix_payload["matrix"], dtype=float)
    assert topology["node_order"] == list(NODE_LABELS)
    assert topology["divider_edges"] == [[0, 1], [0, 3], [0, 5]]
    assert topology["recombiner_edges"] == [[2, 7], [4, 7], [6, 7]]
    assert {tuple(edge) for edge in topology["all_edges"]} == HYDRA_EDGES
    assert [path["mode_nodes"] for path in topology["paths"]] == [
        [1, 2], [3, 4], [5, 6]
    ]
    assert matrix.shape == (8, 8)
    assert np.array_equal(matrix, matrix.T)
    for edge, expected in HYDRA_CROSS_COUPLINGS:
        assert matrix[edge] == expected
    initial_matrix = np.asarray(matrix_payload["initial_matrix"], dtype="<f8")
    assert np.array_equal(initial_matrix, HYDRA_INITIAL_MATRIX)
    hashes = matrix_payload["initial_matrix_hashes"]
    canonical_yaml = yaml_io.dumps(initial_matrix.tolist(), sort_keys=True).encode("utf-8")
    assert hashes["canonical_yaml_utf8_sha256"] == sha256(canonical_yaml).hexdigest()
    float64le = np.ascontiguousarray(initial_matrix, dtype="<f8").tobytes()
    assert hashes["float64le_c_contiguous_sha256"] == sha256(float64le).hexdigest()
    synthesis = matrix_payload["synthesis"]
    diagnostics = synthesis["fit"]["diagnostics"]
    assert diagnostics["initial_matrix_sha256_encoding"] == "float64le_c_contiguous"
    assert diagnostics["initial_matrix_sha256"] == hashes[
        "float64le_c_contiguous_sha256"
    ]
    assert synthesis["fit"]["circuit_exact"] is True
    assert synthesis["fit"]["verification_residual"] < 1e-6
    assert synthesis["fidelity"]["physical_mapping"] == "not_provided"
    assert synthesis["fidelity"]["full_wave_validation"] == "not_run"


def test_circuit_metrics_are_exact_passive_reciprocal_and_finite_q_honest(bundle) -> None:
    out_dir, _manifest = bundle
    metrics = _yaml(out_dir / "circuit_metrics.yaml")
    assert metrics["circuit_exact"] is True
    assert metrics["dense_complex_response_residual"] < metrics["exact_tolerance"]
    ideal = metrics["ideal"]
    lossy = metrics["qu600"]
    assert ideal["model"] == "lossless"
    assert ideal["passivity_passed"] is True
    assert ideal["reciprocity_passed"] is True
    assert ideal["reciprocity_max_abs_s12_minus_s21"] < 1e-12
    assert ideal["unitarity_max_abs_matrix_error"] < 1e-12
    assert ideal["passband_metric_grid"] == {
        "coordinate": "normalized_lowpass_omega",
        "points": PASSBAND_METRIC_POINTS,
        "bounds": [-1.0, 1.0],
        "includes_exact_negative_edge_center_positive_edge": True,
    }
    assert ideal["response_export_grid"]["used_for_reported_passband_extrema"] is False
    assert ideal["worst_passband_s11_db"] <= -19.9
    assert ideal["minimum_passband_s21_db"] > -0.1
    assert max(zero["s21_db"] for zero in ideal["transmission_zeros"]) < -200.0

    assert lossy["model"] == "finite_unloaded_q"
    assert lossy["qu"] == DEFAULT_QU
    assert lossy["passivity_passed"] is True
    assert lossy["reciprocity_passed"] is True
    assert lossy["maximum_scattering_singular_value"] < 1.0
    assert lossy["center_s21_db"] < 0.0
    assert lossy["passband_metric_grid"]["points"] == PASSBAND_METRIC_POINTS
    assert lossy["worst_passband_s11_db"] == pytest.approx(-19.5396696608, abs=2e-6)
    assert lossy["minimum_passband_s21_db"] == pytest.approx(-2.0445589753, abs=2e-6)
    assert max(zero["s21_db"] for zero in lossy["transmission_zeros"]) < -40.0


def test_strict_same_order_cascade_is_retained_as_failure(bundle) -> None:
    out_dir, _manifest = bundle
    control = _yaml(out_dir / "strict_cascade_negative_control.yaml")
    assert control["same_electrical_order"] is True
    assert control["same_target_specification"] is True
    assert control["expected_exact"] is False
    assert control["observed_exact"] is False
    assert control["finite_zero_bound"] == 0
    assert control["requested_finite_zeros"] == 4
    assert control["minimum_path_condition_satisfied"] is False
    assert control["residual"] > 0.1
    reasons = control["diagnostics"]["failure_reasons"]
    assert "requested_zeros_exceed_minimum_path_bound" in reasons
    assert "dense_response_residual_above_exact_tolerance" in reasons
    assert "topology-specific" in control["claim_boundary"]


def test_tolerance_study_is_bounded_common_random_and_not_a_yield_claim(bundle) -> None:
    out_dir, _manifest = bundle
    tolerance = _yaml(out_dir / "tolerance_summary.yaml")
    model = tolerance["perturbation_model"]
    assert tolerance["trial_count"] == 32
    assert tolerance["seed"] == 20260815
    assert tolerance["common_random_numbers"] is True
    assert len(tolerance["draws_sha256"]) == 64
    assert tolerance["passband_evaluation_grid"]["points"] == TOLERANCE_PASSBAND_POINTS
    assert tolerance["passband_evaluation_grid"]["scope"] == "bounded_tolerance_summary_only"
    assert model["distribution"] == "independent_uniform_bounded"
    assert model["active_coupling_relative_error_bounds"] == [-0.02, 0.02]
    assert model["resonator_diagonal_additive_omega_bounds"] == [-0.02, 0.02]
    assert model["manufacturing_distribution_claim"] is False
    assert model["measured_yield_claim"] is False
    for layer in ("lossless", "qu600"):
        result = tolerance[layer]
        assert 0.0 <= result["acceptance_fraction"] <= 1.0
        assert result["all_four_blockers_threshold_db"] == -25.0
        assert 0.0 <= result["all_four_blockers_le_minus25_db_fraction"] <= 1.0
        assert 0.0 <= result["joint_passband_and_all_four_blockers_fraction"] <= 1.0
        assert len(result["blocker_s21_db"]) == 4
        assert [entry["prototype_omega"] for entry in result["blocker_s21_db"]] == [
            -2.4, -1.35, 1.55, 2.8
        ]
        for blocker in result["blocker_s21_db"]:
            statistics = blocker["statistics"]
            assert statistics["minimum"] <= statistics["p05"]
            assert statistics["p05"] <= statistics["median"] <= statistics["p95"]
            assert statistics["p95"] <= statistics["maximum"]
            assert blocker["worst_shallowest_db"] == statistics["maximum"]
        for metric in (
            "worst_passband_s11_db", "minimum_passband_s21_db", "center_s21_db"
        ):
            summary = result[metric]
            assert summary["minimum"] <= summary["p05"]
            assert summary["p05"] <= summary["median"] <= summary["p95"]
            assert summary["p95"] <= summary["maximum"]
    csv_lines = (out_dir / "tolerance_samples.csv").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(csv_lines) == 33


def test_visuals_are_local_well_formed_and_explicitly_conceptual(bundle) -> None:
    out_dir, _manifest = bundle
    for name in ("circuit_response.svg", "topology.svg", "concept_mapping.svg"):
        text = (out_dir / name).read_text(encoding="utf-8")
        root = ET.fromstring(text)
        assert root.tag.endswith("svg")
        assert "<script" not in text.lower()
        assert "http://" not in text.replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in text
    concept = (out_dir / "concept_mapping.svg").read_text(encoding="utf-8")
    topology = (out_dir / "topology.svg").read_text(encoding="utf-8")
    assert "not fabrication geometry" in concept
    assert "not EM validated" in concept
    assert "Circuit topology only" in topology


def test_fidelity_and_report_do_not_promote_physical_or_novelty_claims(bundle) -> None:
    out_dir, _manifest = bundle
    fidelity = _yaml(out_dir / "fidelity.yaml")
    assert fidelity["circuit"]["label"] == "circuit_exact_with_pinned_cross_couplings"
    assert fidelity["finite_q"]["measured"] is False
    assert fidelity["robustness"]["measured_yield"] is False
    assert fidelity["robustness"]["superiority_claim"] is False
    assert fidelity["physical"]["label"] == "conceptual_three_dual_mode_paths_unrealized"
    assert fidelity["physical"]["dimensions_supplied"] is False
    assert fidelity["hfss"]["label"] == "not_run"
    assert fidelity["novelty"]["label"] == "hypothesis_only"
    assert fidelity["novelty"]["novelty_claim"] is False
    assert fidelity["novelty"]["unprecedented_claim"] is False
    report = (out_dir / "design_report.md").read_text(encoding="utf-8")
    assert "No physical dimensions were synthesized" in report
    assert "no HFSS/PyAEDT" in report
    assert "does not establish universal realizability, novelty" in report


def test_generation_is_byte_deterministic(bundle, tmp_path: Path) -> None:
    first, _manifest = bundle
    second = tmp_path / "second"
    run_demo(second, npts=501, tolerance_trials=32, cascade_starts=1)
    first_names = sorted(path.name for path in first.iterdir())
    second_names = sorted(path.name for path in second.iterdir())
    assert first_names == second_names
    for name in first_names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"npts": 100}, "npts"),
        ({"npts": 101.5}, "npts"),
        ({"tolerance_trials": 15}, "trial_count"),
        ({"tolerance_trials": 16.5}, "trial_count"),
        ({"cascade_starts": 0}, "cascade_starts"),
        ({"cascade_starts": 1.5}, "cascade_starts"),
    ],
)
def test_invalid_controls_fail_before_artifacts(
    tmp_path: Path, kwargs: dict, message: str
) -> None:
    out_dir = tmp_path / "blocked"
    with pytest.raises(ValueError, match=message):
        run_demo(out_dir, **kwargs)
    assert not out_dir.exists()


def test_cli_exposes_no_solver_launch_switch(tmp_path: Path) -> None:
    args = parse_args([])
    assert not hasattr(args, "hfss")
    assert not hasattr(args, "allow_launch")
    out_dir = tmp_path / "bad"
    assert main(["--out", str(out_dir), "--npts", "100"]) == 2
    assert not out_dir.exists()
    source = Path(sys.modules[run_demo.__module__].__file__).read_text(encoding="utf-8")
    assert "import pyaedt" not in source.lower()
    assert "import subprocess" not in source.lower()
