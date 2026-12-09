"""No-launch regressions for the FIL-005 combline retune and mask."""

from copy import deepcopy

import numpy as np
import pytest

from filterlib.hydra_chain_retune import (
    ChainPerturbation,
    chain_features,
    check_chain_circuit_mask,
    plan_chain_step,
)
from filterlib.response import cm_sparams_bandpass


def _fit():
    return {
        "diag": dict(Ax=0, Ay=0, Bx=2, By=3, Cx=4, Cy=5),
        "couplings": {
            "S-Ax": 2, "S-Bx": 0, "S-Cx": 0, "L-Ay": 2, "L-By": 0, "L-Cy": 0,
            "Ax-Ay": 4, "Ay-By": 0, "Bx-By": 0, "By-Cy": 0, "Cx-Cy": 0,
        },
        "rms_complex_residual": 0.01,
        "max_abs_s21_err_band": 0.03,
    }


def _matrix(fit):
    nodes = ("S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L")
    matrix = np.diag([0, *(fit["diag"][node] for node in nodes[1:-1]), 0]).astype(float)
    for edge, value in fit["couplings"].items():
        left, right = map(nodes.index, edge.split("-"))
        matrix[left, right] = matrix[right, left] = value
    return matrix


def _change(fit, key, value):
    changed = deepcopy(fit)
    changed["diag"][key] = value
    return changed


def test_loaded_poles_and_reflection_zeros_are_basis_invariant():
    fit = _fit()
    fit["couplings"]["Ay-By"] = 0.23
    fit["couplings"]["L-By"] = 0.11
    equivalent = deepcopy(fit)
    for edge in ("L-Ay", "Ax-Ay", "Ay-By"):
        equivalent["couplings"][edge] *= -1
    roots = chain_features(fit)
    # Two exactly tied real parts can sort in either order under roundoff.
    for actual, expected in zip(chain_features(equivalent), roots, strict=True):
        np.testing.assert_allclose(np.sort_complex(actual.round(9)), np.sort_complex(expected.round(9)))
    assert roots.shape == (2, 6)


def test_mask_passes_across_the_band_and_can_report_unresolved():
    assert check_chain_circuit_mask(_fit()).verdict == "pass"
    assert check_chain_circuit_mask(_fit(), qu=None).verdict == "pass"
    assert check_chain_circuit_mask(_fit(), max_intervals=1).verdict == "unresolved"


def test_pec_mask_catches_narrow_dark_mode_between_grid_points():
    fit = _change(_fit(), "By", 0.137869)
    fit["couplings"]["Ay-By"] = 0.003
    band = np.linspace(2342048320.5702543, 2542048320.570254, 121)
    matrix = _matrix(fit)
    response = cm_sparams_bandpass(matrix, band, 2.44e9, 200e6)
    assert np.min(abs(response["S21"])) > 10 ** (-3 / 20)
    assert np.max(abs(response["S11"])) < 10 ** (-10 / 20)

    check = check_chain_circuit_mask(fit, qu=None)
    assert check.verdict == "fail"
    assert band[0] < check.witness_hz < band[-1]
    assert check.insertion_loss_db > 3 and check.return_loss_db < 10
    response = cm_sparams_bandpass(matrix, np.array([check.witness_hz]), 2.44e9, 200e6)
    assert abs(response["S21"][0]) == pytest.approx(10 ** (-check.insertion_loss_db / 20), abs=1e-8)


def test_singular_pec_response_cannot_receive_a_mask_pass():
    fit = _change(_fit(), "By", 0.137869)
    assert check_chain_circuit_mask(fit, qu=None).verdict == "unresolved"


def test_bounded_step_tracks_complex_roots_using_geometry_changes():
    fit = _fit()
    baseline = ChainPerturbation({"ax": 1.0, "bx": 2.0, "slot": 18.4}, fit)
    samples = [
        ChainPerturbation({**baseline.geometry_mm, "ax": 1.1}, _change(fit, "Ax", -0.1)),
        ChainPerturbation({**baseline.geometry_mm, "bx": 1.8}, _change(fit, "Bx", 2.1)),
    ]
    target = _change(_change(fit, "Ax", -0.2), "Bx", 2.05)
    step = plan_chain_step(baseline, target, samples)
    assert step.jacobian_mhz_per_mm.shape == (24, 2)
    assert step.geometry_mm["ax"] == pytest.approx(1.1)
    assert step.geometry_mm["bx"] == pytest.approx(1.9, abs=0.001)
    assert step.geometry_mm["slot"] == 18.4
    assert step.predicted_residual_mhz < step.residual_before_mhz


@pytest.mark.parametrize("field,value", [
    ("rms_complex_residual", 0.021),
    ("max_abs_s21_err_band", 0.051),
    ("max_abs_s21_err_band", float("nan")),
])
def test_step_refuses_unadmitted_fit(field, value):
    fit = _fit()
    base = ChainPerturbation({"tap": 2.0}, fit)
    perturbation = ChainPerturbation({"tap": 2.4}, {**fit, field: value})
    with pytest.raises(ValueError, match=field):
        plan_chain_step(base, fit, [perturbation])


@pytest.mark.parametrize("samples", [
    [{"a": 1.2, "b": 2.1}],
    [{"a": 1.2, "b": 2.0}, {"a": 0.9, "b": 2.0}],
])
def test_step_refuses_mixed_or_duplicate_columns(samples):
    fit = _fit()
    baseline = ChainPerturbation({"a": 1.0, "b": 2.0}, fit)
    with pytest.raises(ValueError, match="one distinct knob"):
        plan_chain_step(baseline, fit, [ChainPerturbation(geometry, fit) for geometry in samples])
