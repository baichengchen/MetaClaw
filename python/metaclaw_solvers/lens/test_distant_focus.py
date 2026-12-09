from copy import deepcopy

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core.lens_contract import default_scene, distant_focus_scene
from .analytical import source_basis
from .distant_focus import Screen, half_power, rs_direct, rs_plane, source_field, surface_grid, synthesize


@pytest.mark.parametrize("model", ["isotropic_scalar", "cosine", "dipole"])
def test_streamed_source_matches_vector_port_basis(model):
    aperture = default_scene()["tx"]
    aperture["element_model"] = model
    aperture["transform"]["position_m"] = [.03, -.02, -.5]
    aperture["transform"]["rotation_deg"] = [12, -8, 19]
    aperture["response"] = [.8, .15]
    rng = np.random.default_rng(24)
    weights = rng.normal(size=64)+1j*rng.normal(size=64); weights /= np.linalg.norm(weights)
    points = rng.uniform([-.2, -.1, .2], [.2, .1, 3], size=(17, 3))
    actual = source_field(aperture, weights, points, 63e9)
    expected = source_basis(aperture, points, 63e9)@weights
    assert np.allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_fft_linear_convolution_matches_independent_direct_with_half_pixel_and_world_shift():
    lens = distant_focus_scene()["lenses"][0]
    lens["size_m"] = [.08, .06]
    lens["grid_shape"] = [4, 4]
    lens["transform"]["position_m"] = [.012, -.009, .03]
    count = 12
    points, _, area = surface_grid(lens, count)
    rng = np.random.default_rng(5)
    correction = rng.normal(size=(count, count, 3))+1j*rng.normal(size=(count, count, 3))
    x, y, actual, padding = rs_plane(correction, lens, .7, 3e9, center=(.013, -.007))
    xx, yy = np.meshgrid(x, y); observations = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, .7)))
    expected = rs_direct(observations, points, correction.reshape(-1, 3), area, 3e9).reshape(count, count, 3)
    assert padding >= 3*count-2
    assert np.linalg.norm(actual-expected)/np.linalg.norm(expected) < 2e-13
    enlarged = rs_plane(correction, lens, .7, 3e9, center=(.013, -.007), padding_scale=1.7)[2]
    assert np.allclose(enlarged, actual, rtol=2e-13, atol=2e-13)
    with pytest.raises(ValueError, match="truncate"):
        rs_plane(correction, lens, .7, 3e9, padding_scale=.5)


def test_zero_thickness_retains_bypass_exactly_and_range_does_not_change_old_probes():
    spec = distant_focus_scene(); lens = deepcopy(spec["lenses"][0])
    lens["grid_shape"] = [4, 4]; lens["phase_rad"] = [0.]*16; lens["thickness_m"] = [0.]*16
    weights = np.ones(64)/8
    screen = Screen(spec["tx"], weights, lens, 3e9, 16)
    points = np.array([[0, 0, 3], [.01, 0, 2], [.3, -.2, 9.]])
    assert np.array_equal(screen.field(points), source_field(spec["tx"], weights, points, 3e9))
    assert np.array_equal(screen.field(points), screen.field(np.vstack((points, [0, 0, 20])))[:3])


def test_axial_symmetry_folding_sums_actual_asymmetric_complex_corrections():
    spec = distant_focus_scene(); lens = deepcopy(spec["lenses"][0])
    lens.update(grid_shape=[4, 4], phase_rad=[0.]*16, thickness_m=np.linspace(.0004, .007, 16).tolist())
    rng = np.random.default_rng(184); weights = rng.normal(size=64)+1j*rng.normal(size=64); weights /= np.linalg.norm(weights)
    screen = Screen(spec["tx"], weights, lens, 63e9, 32)
    for points in (np.array([[0.,0.,1.], [0.,0.,2.], [0.,0.,3.]]), np.array([[.013,0.,2.], [.016,0.,4.]])):
        expected = source_field(spec["tx"], weights, points, 63e9)+rs_direct(points, screen.surface, screen.correction, screen.area, 63e9)
        assert np.allclose(screen.field(points), expected, rtol=1e-11, atol=1e-11)


def test_half_power_does_not_turn_boundary_or_missing_crossing_into_focus_width():
    x = np.linspace(-2, 2, 4001)
    measured = half_power(x, np.exp(-x*x))
    assert measured["width"] == pytest.approx(2*np.sqrt(np.log(2)), abs=2e-6)
    assert half_power(x, np.exp(x))["width"] is None
    assert half_power(x, 2-np.abs(x)/10)["width"] is None


def test_physical_synthesis_preserves_adopted_cells_when_target_changes():
    spec = distant_focus_scene(); spec["lenses"][0]["grid_shape"] = [4, 4]
    candidate = synthesize(spec)
    assert len(candidate["lenses"][0]["thickness_m"]) == 16
    spec["initial_candidate"] = candidate
    spec["distant_focus"]["phase_design_target_m"] = [.02, 0, 4.]
    retained = synthesize(spec)
    assert retained["lenses"] == candidate["lenses"]


def test_small_result_is_yaml_serializable_observation_moves_without_retuning(monkeypatch):
    from . import distant_focus as module
    spec = distant_focus_scene(); spec["lenses"][0]["grid_shape"] = [4, 4]
    spec["lenses"][0]["size_m"] = [.08, .08]
    spec["lenses"][0]["min_feature_m"] = .001
    spec["distant_focus"].update(surface_samples=32, reference_surface_samples=32, xy_extent_m=.01, xy_step_m=.005,
                                  axial_step_m=.05, observation_plane_z_m=.35, requested_target_m=[0, 0, .3],
                                  phase_design_target_m=[0, 0, .33], robustness_cases=0)
    spec["observation"]["range_m"] = [.1, .4]
    spec["beams"][0]["goal"]["points_m"] = [[0, 0, .3]]
    spec["initial_candidate"] = synthesize(spec)
    spec["distant_focus"]["operation"] = "observe"
    result = module.run(spec, run_id="a123456789ab")
    assert result["candidate"]["lenses"] == spec["initial_candidate"]["lenses"]
    assert result["distant_focus"]["power_grid"]["z_m"] == .35
    assert result["distant_focus"]["requested_target_m"] == [0, 0, .3]
    assert result["distant_focus"]["numerical_status"] == "unverified"
    assert result["distant_focus"]["acceptance"]["passed"] is False
    arrays = result.pop("_distant_focus_arrays")
    assert arrays and all(np.issubdtype(a.dtype, np.number) and np.isfinite(a).all() for a in arrays.values())
    encoded = yaml_io.dumps(result, max_bytes=16*1024**2)
    assert yaml_io.loads(encoded, max_bytes=16*1024**2)["distant_focus"]["run_id"] == "a123456789ab"


def test_observation_preserves_deterministic_electronic_state_from_declared_base():
    from .distant_focus import run
    spec = distant_focus_scene()
    spec["lenses"][0].update(grid_shape=[4, 4], size_m=[.08, .08], min_feature_m=.001)
    spec["distant_focus"].update(surface_samples=32, reference_surface_samples=32, xy_extent_m=.01, xy_step_m=.005,
        axial_step_m=.05, requested_target_m=[0, 0, .3], phase_design_target_m=[0, 0, .33],
        observation_plane_z_m=.3, robustness_cases=0)
    spec["observation"]["range_m"] = [.1, .4]
    spec["beams"][0]["goal"]["points_m"] = [[0, 0, .3]]
    spec["initial_candidate"] = synthesize(spec)
    base_state = deepcopy(spec["beams"][0]["tx"])
    spec["distant_focus"].update(operation="array_control", array_control="phase_perturbation")
    controlled = run(spec)
    # An adopted recorded scene still contains the declared base, not an already
    # perturbed vector to which the deterministic transform would be applied twice.
    observed_spec = deepcopy(controlled["scene"])
    observed_spec["distant_focus"].update(operation="observe", observation_plane_z_m=.35)
    observed = run(observed_spec)
    assert controlled["scene"]["beams"][0]["tx"] == base_state
    assert observed["records"][0]["weights"] == controlled["records"][0]["weights"]
    assert observed["candidate"]["lenses"] == controlled["candidate"]["lenses"]
    assert observed["distant_focus"]["power_grid"]["z_m"] == .35
    assert observed["records"][0]["metrics"] == controlled["records"][0]["metrics"]
    assert observed["surfaces"][0]["incident_tx"] == controlled["surfaces"][0]["incident_tx"]


def test_complete_small_campaign_ledger_binary_names_and_serialization():
    from .distant_focus import run
    spec = distant_focus_scene()
    spec["frequencies_Hz"] = [3e9]; spec["reference_frequency_Hz"] = 3e9
    for side in ("tx", "rx"):
        spec[side]["counts"] = [2, 2]
        spec["beams"][0][side]["weights"] = [[.5, 0.]]*4
    spec["lenses"][0].update(size_m=[.08, .08], grid_shape=[4, 4], min_feature_m=.001)
    spec["distant_focus"].update(surface_samples=32, reference_surface_samples=32, xy_extent_m=.01, xy_step_m=.005,
                                  axial_step_m=.05, observation_plane_z_m=.35, requested_target_m=[0, 0, .3],
                                  phase_design_target_m=[0, 0, .33], robustness_cases=2)
    spec["observation"]["range_m"] = [.1, 1.6]
    spec["beams"][0]["goal"]["points_m"] = [[0, 0, .3]]
    result = run(spec, run_id="b123456789ab")
    extension = result["distant_focus"]
    assert len(extension["cases"]) == extension["campaign"]["evaluations"] == 24
    assert len(extension["robustness"]["cases"]) == 9
    assert extension["numerical_verification"]["convergence_performed"] is True
    arrays = result.pop("_distant_focus_arrays")
    assert all(name.replace("_", "").isalnum() for name in arrays)
    assert sum(a.nbytes for a in arrays.values()) < 48*1024**2
    prefix = len(arrays["axial_coordinate_m"])
    assert np.array_equal(arrays["range_extension_coordinate_m"][:prefix], arrays["axial_coordinate_m"])
    assert np.array_equal(arrays["range_extension_E"][:prefix], arrays["realized_lens_axial_E"])
    assert len(arrays["range_extension_E"]) > prefix
    assert extension["numerical_verification"]["range_extension"]["prefix_reuse_is_solver_test"] is False
    planes = extension["observation_planes"]
    assert planes and {plane["z_m"] for plane in planes} == {.3, 1.5}
    assert np.array_equal(arrays[planes[0]["binary_array"]], arrays["realized_lens_plane_E"])
    assert planes[0]["transverse_fwhm_m"] == next(row for row in extension["cases"] if row["id"] == "realized_lens")["metrics"]["transverse_fwhm_m"]
    assert not np.array_equal(arrays[planes[0]["binary_array"]], arrays[planes[1]["binary_array"]])
    for case in extension["cases"]:
        metric = case["metrics"]
        expected = 10*np.log10(max(metric["target_power"], 1e-30)/max(metric["own_identical_drive_bare_target_power"], 1e-30))
        assert metric["identical_drive_improvement_dB"] == pytest.approx(expected)
    assert yaml_io.loads(yaml_io.dumps(result, max_bytes=16*1024**2), max_bytes=16*1024**2)["run_id"] == "b123456789ab"
