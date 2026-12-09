"""Geometry and bounded numerical controls for the v2 hemispherical shell."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
import pytest

from metaclaw_core.hemisphere_contract import (
    C0, MAX_PATCHES, default_scene, patch_count, ring_layout, validate_scene,
)
from metaclaw_solvers.lens.hemisphere import (
    compile_candidate, evaluate, patch_geometry, thicknesses,
)


def small_scene():
    scene = default_scene()
    scene["shell"]["inner_radius_m"] = 0.02
    scene["shell"]["nominal_pitch_m"] = C0 / scene["frequency_Hz"] / 2
    scene["target_m"] = [0.0, 0.0, 3.0]
    scene["observation"]["offsets_m"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]]
    return validate_scene(scene)


def test_default_is_compact_true_hemisphere_under_patch_limit():
    scene = validate_scene(default_scene())
    counts, offsets = ring_layout(scene)
    assert len(counts) == 6262
    assert offsets[-1] == 99_860_316
    assert offsets[-1] <= MAX_PATCHES
    assert len(offsets) == len(counts) + 1
    assert scene["shell"]["inner_radius_m"] == 2.49
    assert math.isclose(scene["shell"]["nominal_pitch_m"], C0 / 60e9 / 8)


def test_patch_ids_cover_exact_hemisphere_area_with_outward_normals():
    scene = small_scene()
    counts, offsets = ring_layout(scene)
    ids = np.arange(patch_count(scene), dtype=np.int64)
    geometry = patch_geometry(scene, ids)
    radius = scene["shell"]["inner_radius_m"]
    assert np.array_equal(geometry["ring"][np.asarray(offsets[:-1])], np.arange(len(counts)))
    assert np.array_equal(geometry["sector"][np.asarray(offsets[:-1])], np.zeros(len(counts)))
    assert np.array_equal(geometry["ring"][np.asarray(offsets[1:]) - 1], np.arange(len(counts)))
    assert np.all(geometry["areas_m2"] > 0)
    assert math.isclose(float(np.sum(geometry["areas_m2"])), 2 * math.pi * radius**2, rel_tol=1e-14)
    assert np.allclose(np.linalg.norm(geometry["normals"], axis=1), 1, atol=1e-14)
    assert np.allclose(geometry["points_m"], radius * geometry["normals"], atol=1e-14)
    assert np.min(geometry["points_m"][:, 2]) > 0
    for j in range(len(counts)):
        first, last = offsets[j], offsets[j + 1]
        assert geometry["phi_low_rad"][first] == 0
        assert math.isclose(geometry["phi_high_rad"][last - 1], 2 * math.pi)
        assert np.allclose(geometry["phi_high_rad"][first:last - 1],
                           geometry["phi_low_rad"][first + 1:last])
        if j + 1 < len(counts):
            assert geometry["theta_high_rad"][last - 1] == geometry["theta_low_rad"][last]
    with pytest.raises(ValueError, match="in-range"):
        patch_geometry(scene, [-1])
    with pytest.raises(ValueError, match="in-range"):
        patch_geometry(scene, [offsets[-1]])
    with pytest.raises(ValueError, match="integer"):
        patch_geometry(scene, [1.5])


def test_geometry_and_phase_follow_a_translated_shell():
    scene = small_scene()
    candidate = compile_candidate(scene)
    ids = np.array([0, 1, patch_count(scene) // 2, patch_count(scene) - 1])
    before = patch_geometry(scene, ids)
    before_thickness = thicknesses(scene, candidate, before)
    shifted = deepcopy(scene)
    shift = [1.25, -2.5, 0.75]
    for key in ("center_m", "source_m", "target_m"):
        shifted[key] = [v + dv for v, dv in zip(shifted[key], shift)]
    after = patch_geometry(shifted, ids)
    after_thickness = thicknesses(shifted, candidate, after)
    lo = scene["realization"]["min_thickness_m"]
    hi = scene["realization"]["max_thickness_m"]
    step = scene["realization"]["thickness_step_m"]
    assert np.all((before_thickness >= lo) & (before_thickness <= hi))
    assert np.allclose((before_thickness - lo) / step,
                       np.rint((before_thickness - lo) / step), atol=1e-10)
    assert np.allclose(after["points_m"], before["points_m"] + shift)
    assert np.allclose(after["normals"], before["normals"])
    assert np.allclose(after["areas_m2"], before["areas_m2"])
    assert np.allclose(after_thickness, before_thickness)


def test_bounded_scalar_evaluation_keeps_native_claim_false():
    scene = small_scene()
    result = evaluate(scene)
    evaluation = result["evaluation"]
    assert evaluation["physical_patch_count"] == patch_count(scene)
    assert evaluation["evaluated_patch_count"] == patch_count(scene)
    assert evaluation["full_surface_evaluated"] is True
    assert evaluation["full_wave"] is False
    assert evaluation["surface_rule"] == "spherical_ring_exact_area_midpoint"
    assert result["fidelity"] == "analytical"
    assert result["provenance"]["scientific_validation"] is False
    assert result["candidate_id"] == result["candidate"]["id"]
    assert len(result["observation"]["lens"]["real"]) == 2
    assert math.isfinite(result["metrics"]["target_intensity"])
    assert len(result["geometry_preview"]["patch_ids"]) < patch_count(scene)


def test_shell_rejects_overbudget_partition_and_unsupported_fidelity():
    scene = default_scene()
    scene["shell"]["inner_radius_m"] = 2.5
    with pytest.raises(ValueError, match="100 million"):
        validate_scene(scene)
    scene = small_scene()
    scene["solver"]["fidelity"] = "full_wave"
    with pytest.raises(ValueError, match="scalar analytical"):
        validate_scene(scene)


def _field(result):
    value = result["observation"]["lens"]
    return np.asarray(value["real"]) + 1j * np.asarray(value["imag"])


@pytest.mark.parametrize("control", ["design", "uniform"])
def test_runtime_groups_only_axial_probes_and_keeps_every_off_axis_probe(control):
    scene = small_scene()
    scene["observation"]["offsets_m"] = [[0, 0, 0], [.01, 0, 0],
        [0, -.02, 0], [0, 0, -.5], [0, 0, .5]]
    candidate = compile_candidate(scene, control=control)
    original = deepcopy((scene, candidate))
    reference = evaluate(scene, candidate, use_symmetry=False)
    result = evaluate(scene, candidate)
    np.testing.assert_allclose(_field(result), _field(reference), rtol=1e-10, atol=1e-12)
    assert result["observation"]["points_m"] == reference["observation"]["points_m"]
    assert result["metrics"]["local_slab_transmission_fraction"] == reference["metrics"]["local_slab_transmission_fraction"]
    symmetry = result["evaluation"]["symmetry"]
    assert symmetry["axial_probe_indices"] == [0, 3, 4]
    assert symmetry["full_patch_probe_indices"] == [1, 2]
    assert symmetry["full_patch_geometry_samples"] == patch_count(scene)
    assert symmetry["evaluated_ring_count"] == len(ring_layout(scene)[0])
    assert (scene, candidate) == original


@pytest.mark.parametrize("change", ["source", "target", "astigmatism"])
def test_runtime_keeps_full_sum_when_axial_admission_is_broken(change):
    scene = small_scene()
    if change == "source":
        scene["source_m"][0] = .001
    elif change == "target":
        scene["target_m"][0] = .001
    else:
        scene["design"]["coefficients_rad"][3] = .1
    candidate = compile_candidate(scene)
    got = evaluate(scene, candidate)
    reference = evaluate(scene, candidate, use_symmetry=False)
    np.testing.assert_array_equal(_field(got), _field(reference))
    assert got["evaluation"]["symmetry"]["axial_probe_indices"] == []
    assert got["evaluation"]["symmetry"]["full_patch_geometry_samples"] == patch_count(scene)


def test_full_size_axial_runtime_uses_ring_work_without_expanding_the_surface(monkeypatch):
    from metaclaw_solvers.lens import hemisphere, hemisphere_symmetry
    scene = default_scene()
    scene["observation"]["offsets_m"] = [[0, 0, 0], [0, 0, -1000], [0, 0, 1000]]
    original = hemisphere.patch_geometry
    sample_sizes = []

    def bounded_geometry(value, indices):
        sample_sizes.append(len(indices))
        assert len(indices) <= 6262
        return original(value, indices)

    monkeypatch.setattr(hemisphere, "patch_geometry", bounded_geometry)
    monkeypatch.setattr(hemisphere_symmetry, "patch_geometry", bounded_geometry)
    result = evaluate(scene)
    symmetry = result["evaluation"]["symmetry"]
    assert result["evaluation"]["physical_patch_count"] == 99_860_316
    assert result["evaluation"]["full_surface_evaluated"]
    assert not result["evaluation"]["full_wave"]
    assert symmetry["evaluated_ring_count"] == 6262
    assert symmetry["full_patch_geometry_samples"] == 0
    assert sample_sizes and max(sample_sizes) <= 6262


@pytest.mark.parametrize("control", ["bare", "uniform", "design"])
def test_cancelled_runtime_does_not_return_a_scalar_result(control):
    scene = small_scene()
    with pytest.raises(InterruptedError, match="cancelled"):
        evaluate(scene, compile_candidate(scene, control=control), cancelled=lambda: True)
