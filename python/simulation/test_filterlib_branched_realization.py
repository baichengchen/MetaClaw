"""No-launch tests for the extended-box 2 x 2 physical realization."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from filterlib.branched import synthesize_topology
from filterlib.branched_realization import (
    EXTENDED_BOX_EDGES,
    MIN_DIAGONAL_GAP_RATIO,
    design_extended_box_filter,
)
from filterlib.hfss_validate import validate_geometry_dict
from filterlib.spec import FilterSpec
from filterlib.synthesis import generalized_chebyshev


@pytest.fixture(scope="module")
def exact_case():
    spec = FilterSpec(
        f0_hz=2.44e9,
        bw_hz=200e6,
        order=4,
        return_loss_db=20.0,
        tx_zeros=[1.8],
        topology="extended_box_4",
        technology="microstrip_open_loop",
    )
    synth = generalized_chebyshev(4, 20.0, [1.8])
    fitted = synthesize_topology(
        synth, "extended_box_4", n_starts=4, seed=20260815
    )
    assert fitted.exact
    return spec, fitted


def _shape_bbox(geometry, shape_id):
    shape = next(shape for shape in geometry["shapes"] if shape["id"] == shape_id)
    points = np.asarray(shape["points_mm"], dtype=float)
    return points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()


def _axis_aligned_bbox_clearance(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return float(np.hypot(dx, dy))


def test_extended_box_layout_is_valid_deterministic_and_true_2x2(exact_case):
    spec, fitted = exact_case
    first = design_extended_box_filter(spec, fitted.M)
    second = design_extended_box_filter(spec, fitted.M)
    assert first == second
    assert validate_geometry_dict(first) is first

    assert first["meta"]["topology"] == "extended_box_4"
    assert {tuple(edge) for edge in first["meta"]["topology_edges"]} == set(EXTENDED_BOX_EDGES)
    assert [shape["id"] for shape in first["shapes"]] == [
        "feed_in", "res1", "res2", "res3", "res4", "feed_out"
    ]
    assert first["layout_diagnostics"]["layout"] == "sheared_2x2_box"
    assert first["layout_diagnostics"]["nominal_cells"] == {
        "res1": "upper_left",
        "res2": "lower_left",
        "res3": "upper_right",
        "res4": "lower_right",
    }

    centers = first["layout_diagnostics"]["resonator_centers_mm"]
    assert centers["res1"][1] > centers["res2"][1]
    assert centers["res3"][1] > centers["res4"][1]
    assert centers["res3"][0] > centers["res1"][0]
    assert centers["res4"][0] > centers["res2"][0]


def test_res2_res3_diagonal_isolation_gate_and_gap_readback(exact_case):
    spec, fitted = exact_case
    geometry = design_extended_box_filter(spec, fitted.M)
    diag = geometry["layout_diagnostics"]
    assert diag["uncoupled_diagonal_pair"] == [2, 3]
    assert diag["diagonal_separation_definition"] == "axis_aligned_outer_bbox_clearance_lower_bound"
    assert diag["diagonal_isolation_gate_passed"] is True
    assert diag["res2_res3_diagonal_separation_mm"] >= (
        MIN_DIAGONAL_GAP_RATIO * diag["largest_intended_gap_mm"]
    )
    assert diag["actual_diagonal_gap_ratio"] >= MIN_DIAGONAL_GAP_RATIO

    # Independently recompute the separately reported copper-box clearance.
    clearance = _axis_aligned_bbox_clearance(
        _shape_bbox(geometry, "res2"), _shape_bbox(geometry, "res3")
    )
    assert clearance == pytest.approx(diag["res2_res3_bbox_clearance_mm"], abs=2e-6)
    assert clearance >= MIN_DIAGONAL_GAP_RATIO * diag["largest_intended_gap_mm"]

    gaps = geometry["couplings"]["gaps_mm"]
    assert set(gaps) == {"1-2", "1-3", "2-4", "3-4"}
    assert all(value >= 0.10 for value in gaps.values())
    for edge, intended_gap in gaps.items():
        i, j = map(int, edge.split("-"))
        placed = _axis_aligned_bbox_clearance(
            _shape_bbox(geometry, f"res{i}"), _shape_bbox(geometry, f"res{j}")
        )
        assert placed == pytest.approx(intended_gap, abs=2e-6), edge


def test_fidelity_labels_do_not_promote_geometry_to_hfss(exact_case):
    spec, fitted = exact_case
    geometry = design_extended_box_filter(spec, fitted.M)
    assert fitted.diagnostics["terminal"] == "circuit_exact"
    assert geometry["fidelity"]["circuit"]["label"] == "not_evaluated_by_geometry_mapper"
    assert geometry["fidelity"]["geometry"]["label"] == "empirical_geometry_first_pass"
    assert geometry["fidelity"]["geometry"]["fullwave_verified"] is False
    assert geometry["fidelity"]["hfss"] == {"label": "not_run", "verified": False}
    assert geometry["couplings"]["signed_coupling_fullwave_verified"] is False


def test_realizer_rejects_wrong_topology_and_weakened_isolation(exact_case):
    spec, fitted = exact_case
    wrong = fitted.M.copy()
    wrong[2, 3] = wrong[3, 2] = 0.01
    with pytest.raises(ValueError, match="outside extended_box_4"):
        design_extended_box_filter(spec, wrong)
    with pytest.raises(ValueError, match="diagonal_gap_ratio"):
        design_extended_box_filter(spec, fitted.M, diagonal_gap_ratio=2.49)
    with pytest.raises(ValueError, match="6x6"):
        design_extended_box_filter(spec, np.eye(5))
