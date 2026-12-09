from copy import deepcopy

import numpy as np
import pytest

from metaclaw_core.hemisphere_contract import default_scene
from metaclaw_core.hemisphere_contract import C0
from metaclaw_solvers.lens.hemisphere import compile_candidate, evaluate, patch_geometry
from metaclaw_solvers.lens.hemisphere_symmetry import evaluate_axial


def scene():
    value = default_scene()
    value["shell"]["inner_radius_m"] = 0.04
    value["shell"]["nominal_pitch_m"] = 0.004
    value["target_m"] = [0.0, 0.0, 3.0]
    value["observation"]["offsets_m"] = [[0, 0, 0], [0, 0, -1], [0, 0, 1]]
    return value


def field(result):
    parts = result["observation"]["lens"]
    return np.array(parts["real"]) + 1j * np.array(parts["imag"])


@pytest.mark.parametrize("control", ["bare", "uniform", "design"])
@pytest.mark.parametrize("shift", [False, True])
def test_ring_grouping_matches_actual_full_patch_evaluator(control, shift):
    value = scene()
    value["design"]["coefficients_rad"] = [0.2, -0.4, 0.3, 0.0]
    value["source_m"][2] = 0.005
    if shift:
        translation = [0.2, -0.3, 0.5]
        for key in ("center_m", "source_m", "target_m"):
            value[key] = [x + y for x, y in zip(value[key], translation)]
    candidate = compile_candidate(value, control=control)
    original = deepcopy((value, candidate))
    full, reduced = evaluate(value, candidate, use_symmetry=False), evaluate_axial(value, candidate)
    np.testing.assert_allclose(field(reduced), field(full), rtol=1e-10, atol=1e-12)
    assert reduced["local_slab_transmission_fraction"] == pytest.approx(full["metrics"]["local_slab_transmission_fraction"], rel=1e-12)
    assert reduced["evaluation"]["represented_patch_count"] == full["evaluation"]["physical_patch_count"]
    assert reduced["evaluation"]["full_wave"] is False
    assert (value, candidate) == original


@pytest.mark.parametrize("invalid", ["source", "target", "probe", "astigmatism"])
def test_rejects_broken_admission(invalid):
    value = scene()
    if invalid == "source":
        value["source_m"][0] = 1e-12
    elif invalid == "target":
        value["target_m"][0] = 1e-12
    elif invalid == "probe":
        value["observation"]["offsets_m"][1][0] = 1e-12
    else:
        value["design"]["coefficients_rad"][3] = 0.1
    with pytest.raises(ValueError, match="axis|astigmatism"):
        evaluate_axial(value)


def test_full_size_counts_without_full_patch_expansion():
    value = default_scene()
    value["observation"]["offsets_m"] = [[0, 0, 0], [0, 0, -1000], [0, 0, 1000]]
    reduced = evaluate_axial(value)
    assert reduced["evaluation"]["represented_patch_count"] == 99860316
    assert reduced["evaluation"]["evaluated_ring_count"] == 6262
    assert np.isfinite(field(reduced)).all()


def test_cancel_before_work():
    with pytest.raises(InterruptedError):
        evaluate_axial(scene(), cancelled=lambda: True)


@pytest.mark.parametrize("boundary", ["wrap", "round"])
def test_rejects_quantization_discontinuity(boundary):
    value = scene()
    point = patch_geometry(value, [0])["points_m"][0]
    k = 2 * np.pi * value["frequency_Hz"] / C0
    phase = k * (np.linalg.norm(point) + np.linalg.norm(np.array(value["target_m"]) - point) - 3)
    slope = k * (np.sqrt(value["material"]["epsilon_r"]) - 1)
    desired_remainder = 0 if boundary == "wrap" else slope * value["realization"]["thickness_step_m"] * 0.5
    low = (2 * np.pi * 4 - phase - desired_remainder) / slope
    value["realization"]["min_thickness_m"] = float(low)
    value["realization"]["max_thickness_m"] = float(low + 0.01)
    with pytest.raises(ValueError, match="quantization boundary"):
        evaluate_axial(value)
    candidate = compile_candidate(value)
    result = evaluate(value, candidate)
    full = evaluate(value, candidate, use_symmetry=False)
    np.testing.assert_array_equal(field(result), field(full))
    assert "quantization boundary" in result["evaluation"]["symmetry"]["reason"]
    assert result["evaluation"]["symmetry"]["axial_probe_indices"] == []
