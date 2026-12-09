from __future__ import annotations

import copy
import numpy as np
import pytest

from metaclaw_core.lens_contract import C0, default_scene, validate_scene
from metaclaw_core.yaml_io import dumps, loads
from metaclaw_solvers.lens.analytical import (
    analytical_fields, aperture_elements, compile_candidate, evaluate, excitation_weights,
    goal_points, lens_grid, phase_seed, propagate_correction, rotation_matrix,
    slab_transmission, source_basis, source_fields, transform_points)


def small_scene():
    scene = default_scene()
    scene["frequencies_Hz"] = [63e9]
    for side in ("tx", "rx"):
        scene[side]["kind"] = "single"
        scene[side]["element_model"] = "isotropic_scalar"
    scene["lenses"][0]["size_m"] = [0.02, 0.02]
    scene["lenses"][0]["grid_shape"] = [8, 8]
    scene["observation"]["grid_shape"] = [9, 11]
    return scene


@pytest.mark.parametrize("mode", ["colocated", "bistatic"])
@pytest.mark.parametrize("tx_kind,rx_kind", [("single", "single"), ("single", "planar"), ("planar", "single"), ("planar", "planar")])
def test_scene_modes_and_all_single_array_combinations(mode, tx_kind, rx_kind):
    scene = small_scene()
    scene["mode"] = mode
    scene["shared_aperture"] = False
    scene["tx"]["kind"], scene["rx"]["kind"] = tx_kind, rx_kind
    if mode == "bistatic":
        scene["rx"]["transform"]["position_m"][0] = 0.02
    result = evaluate(scene)
    assert result["metrics"]["target_intensity"] > 0
    assert result["metrics"]["two_way_sensitivity"] > 0
    assert result["candidate_id"] == result["records"][0]["candidate_id"]
    assert result["provenance"]["scientific_validation"] is False


def test_single_is_one_element_and_superposition():
    s = small_scene()
    p = np.array([[0.01, 0.02, 0.2], [-0.03, 0.01, 0.3]])
    single = source_fields(s, "tx", s["beams"][0], p, 63e9)
    s["tx"].update(kind="custom", elements=[{"position_m": [0, 0, 0]}])
    np.testing.assert_allclose(single, source_fields(s, "tx", s["beams"][0], p, 63e9))
    s["tx"].update(kind="ula", counts=[3, 1])
    basis = source_basis(s["tx"], p, 63e9)
    weights = excitation_weights(s["tx"], s["beams"][0]["tx"], 63e9)
    np.testing.assert_allclose(source_fields(s, "tx", s["beams"][0], p, 63e9), np.einsum("pcn,n->pc", basis, weights))


def test_steering_sign_and_finite_array_focus():
    s = small_scene()
    a = s["tx"]
    a.update(kind="ula", counts=[8, 1])
    beam = s["beams"][0]
    u = [0.5, 0, np.sqrt(0.75)]
    beam["tx"].update(kind="steer", direction=u)
    p = np.array([u, [-0.5, 0, np.sqrt(0.75)]])*20
    e = source_fields(s, "tx", beam, p, 63e9)
    assert np.linalg.norm(e[0]) > 20*np.linalg.norm(e[1])
    beam["tx"].update(kind="focus", focus_m=[0.03, 0, 0.08])
    weights = excitation_weights(a, beam["tx"], 63e9)
    distance = np.linalg.norm(aperture_elements(a)-beam["tx"]["focus_m"], axis=1)
    summed = weights*np.exp(-1j*2*np.pi*63e9/C0*distance)/distance
    assert abs(sum(summed)) == pytest.approx(sum(abs(summed)), rel=1e-12)


def test_fixed_phase_and_ttd_distinct_across_band_and_quantization():
    s = small_scene()
    a, state = s["tx"], s["beams"][0]["tx"]
    a.update(kind="ula", counts=[8, 1])
    state.update(kind="steer", direction=[0.4, 0, np.sqrt(0.84)])
    fixed = excitation_weights(a, state, 70e9, 63e9)
    np.testing.assert_allclose(fixed, excitation_weights(a, state, 63e9, 63e9))
    state["phase_model"] = "true_time_delay"
    assert np.linalg.norm(fixed-excitation_weights(a, state, 70e9, 63e9)) > 0.1
    state["phase_bits"] = 2
    phase = np.angle(excitation_weights(a, state, 70e9, 63e9))/(np.pi/2)
    np.testing.assert_allclose(phase, np.round(phase), atol=1e-12)


def test_constructive_lens_focus_and_collimation_sign():
    s = small_scene()
    lens = s["lenses"][0]
    points, cells, _, _ = lens_grid(lens)
    inc = source_fields(s, "tx", s["beams"][0], points, 63e9)[:, 0]
    phase = phase_seed(s, lens)[cells]
    q = np.array(s["beams"][0]["goal"]["points_m"][0])
    r = np.linalg.norm(q-points, axis=1)
    contributions = inc*np.exp(1j*phase-1j*2*np.pi*63e9/C0*r)/r
    assert abs(sum(contributions)) == pytest.approx(sum(abs(contributions)), rel=1e-12)
    s["beams"][0]["goal"].update(kind="collimation", direction=[0.3, 0, np.sqrt(0.91)])
    phase = phase_seed(s, lens)[cells]
    u = np.array(s["beams"][0]["goal"]["direction"])
    contributions = inc*np.exp(1j*phase+1j*2*np.pi*63e9/C0*(points @ u))
    assert abs(sum(contributions)) == pytest.approx(sum(abs(contributions)), rel=1e-12)


def test_global_phase_invariance_and_relative_fourth_power():
    s = small_scene()
    s["lenses"] = []
    base = evaluate(s)
    for side in ("tx", "rx"):
        s["beams"][0][side].update(kind="explicit", weights=[[float(np.cos(0.7)), float(np.sin(0.7))]])
    shifted = evaluate(s)
    assert base["metrics"]["target_intensity"] == pytest.approx(shifted["metrics"]["target_intensity"])
    assert base["metrics"]["two_way_sensitivity"] == pytest.approx(base["metrics"]["target_intensity"]**2)
    assert shifted["metrics"]["two_way_sensitivity"] == pytest.approx(base["metrics"]["two_way_sensitivity"])


def test_coordinate_transform_and_reciprocal_interchange():
    rot = rotation_matrix([0, 0, 90])
    np.testing.assert_allclose(rot @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(transform_points([[1, 0, 0]], {"position_m": [2, 3, 4], "rotation_deg": [0, 0, 90]}), [[2, 4, 4]])
    s = small_scene()
    s["mode"], s["shared_aperture"] = "bistatic", False
    s["rx"]["transform"]["position_m"] = [0.015, 0, 0]
    s["lenses"] = []
    a = evaluate(s)
    s["tx"], s["rx"] = s["rx"], s["tx"]
    b = evaluate(s)
    assert a["metrics"]["two_way_sensitivity"] == pytest.approx(b["metrics"]["two_way_sensitivity"])


def test_lens_no_lens_consistency_and_passivity():
    s = small_scene()
    lens = s["lenses"][0]
    lens.update(family="ideal_phase_sheet")
    candidate = compile_candidate(s)
    candidate["lenses"][0]["phase_rad"] = [0.0]*64
    fields = analytical_fields(s, candidate, np.array([[0, 0, 0.2], [0.05, 0, 0.1]]), 63e9, s["beams"][0])
    np.testing.assert_array_equal(fields["tx"], fields["bare_tx"])
    t = slab_transmission(np.linspace(0, 0.2, 2001), 63e9, lens["material"])
    assert np.max(abs(t)) <= 1+1e-12
    assert t[0] == pytest.approx(1)
    no_loss = {**lens["material"], "loss_tangent": 0}
    assert np.max(abs(slab_transmission(np.linspace(0, 0.2, 1000), 63e9, no_loss))) <= 1+1e-12


def test_scalar_quadrature_converges_with_refinement():
    s = small_scene()
    candidate = compile_candidate(s)
    q = np.array([[0.004, 0, 0.15], [0.01, 0.004, 0.2]])
    values = []
    for order in (1, 2, 4, 8):
        s["solver"]["quadrature_order"] = order
        values.append(analytical_fields(s, candidate, q, 63e9, s["beams"][0])["tx"])
    differences = [np.linalg.norm(values[i]-values[-1])/np.linalg.norm(values[-1]) for i in range(3)]
    assert differences[2] < differences[1] < differences[0]
    assert differences[2] < 0.01


def test_real_geometry_changes_fields_and_history_is_immutable():
    s = small_scene()
    candidate = compile_candidate(s)
    first = evaluate(s, candidate)
    altered = copy.deepcopy(candidate)
    altered["id"] = "changed-thickness"
    altered["lenses"][0]["thickness_m"][10] += 0.002
    second = evaluate(s, altered)
    assert first["metrics"]["target_intensity"] != second["metrics"]["target_intensity"]
    assert first["candidate"]["lenses"][0]["thickness_m"][10] == candidate["lenses"][0]["thickness_m"][10]
    s["tx"]["transform"]["position_m"][0] += 1
    assert first["scene"]["tx"]["transform"]["position_m"][0] == 0


def test_shared_lens_has_one_geometry_across_beams_frequency_and_region():
    s = small_scene()
    s["beams"].append(copy.deepcopy(s["beams"][0]))
    s["beams"][1]["id"] = "beam-two"
    s["beams"][1]["goal"].update(kind="region", points_m=[[0.02, 0, 0.23]])
    assert len(goal_points(s, s["beams"][1])[0]) == 9
    r = evaluate(s)
    assert len(r["candidate"]["lenses"]) == 1
    assert {row["candidate_id"] for row in r["records"]} == {r["candidate_id"]}


@pytest.mark.parametrize("change,match", [
    (lambda s: s["lenses"][0].update(family="metal_zone_plate", interaction="reflective"), "Reflective"),
    (lambda s: s["lenses"][0].update(family="dielectric_grin"), "characterized"),
    (lambda s: s["beams"][0]["tx"].update(coherence="independent"), "MIMO"),
    (lambda s: s["lenses"][0].update(grid_shape=[64, 64]), "minimum feature"),
    (lambda s: s["optimization"].update(objectives=[{"metric": "gain_dBi", "weight": 1}]), "Objective"),
])
def test_unsupported_physics_fails_closed(change, match):
    s = small_scene()
    change(s)
    with pytest.raises(ValueError, match=match):
        validate_scene(s)


def test_cancel_obsolete_evaluation():
    with pytest.raises(InterruptedError, match="cancelled"):
        evaluate(small_scene(), cancelled=lambda: True)


def test_per_port_channel_matches_actual_complex_transmit_receive_combining():
    s = small_scene()
    for side in ("tx", "rx"):
        s[side].update(kind="ula", counts=[2, 1])
    s["beams"][0]["tx"].update(kind="explicit", weights=[[1, 0], [0.5, 0.5]])
    s["beams"][0]["rx"].update(kind="explicit", weights=[[0.2, 0.9], [1, 0]])
    result = evaluate(s)
    row = result["records"][0]
    matrix = row["target_channel"]["matrix"]
    matrix = np.asarray(matrix["real"])+1j*np.asarray(matrix["imag"])
    wt = excitation_weights(s["tx"], s["beams"][0]["tx"], 63e9)
    wr = excitation_weights(s["rx"], s["beams"][0]["rx"], 63e9, receive=True)
    combined = wr @ matrix[0] @ wt
    assert abs(combined)**2 == pytest.approx(result["metrics"]["two_way_sensitivity"], rel=1e-10)


def test_collected_concentration_metrics_do_not_depend_on_display_sampling():
    s = small_scene()
    first = evaluate(s)
    s["observation"]["grid_shape"] = [23, 19]
    second = evaluate(s, first["candidate"])
    for key in ("spot_size_m", "focal_region_fraction", "sidelobe_ratio", "target_intensity"):
        assert first["metrics"][key] == pytest.approx(second["metrics"][key], rel=1e-12)


def test_analytical_observation_inside_physical_thickness_fails():
    s = small_scene()
    c = compile_candidate(s)
    c["lenses"][0]["thickness_m"] = [0.1]*64
    with pytest.raises(ValueError, match="physical dielectric thickness"):
        evaluate(s, c)


def test_pngf_local_slab_objective_never_acquires_physical_flux_claim():
    s = small_scene()
    s["optimization"]["objectives"] = [{"metric": "local_slab_transmission_fraction", "weight": 1}]
    with pytest.raises(ValueError, match="analytical auxiliary"):
        evaluate(s, fidelity="pngf")


@pytest.mark.parametrize("beam_weight", [1, 1.0])
def test_complete_default_scene_yaml_transport_roundtrip_evaluates(beam_weight):
    original = default_scene()
    # JavaScript YAML emits integral numeric controls as integer scalars; both
    # representations are equivalent legal scene data.
    original["beams"][0]["weight"] = beam_weight
    scene = loads(dumps(original))
    result = evaluate(scene)
    assert len(result["records"]) == 3
    assert result["metrics"]["target_intensity"] > 0
    assert all(np.isfinite(result["metrics"][key]) for key in result["metrics"])


@pytest.mark.parametrize("goal_reference", ["world", "lens-1"])
def test_adopted_optimized_geometry_reevaluates_exact_stored_physical_map(goal_reference):
    s = small_scene()
    s["beams"][0]["goal"]["reference"] = goal_reference
    optimized = compile_candidate(s)
    optimized["id"] = "historical-optimized-physical-design"
    optimized["lenses"][0]["thickness_m"] = [0.004]*64
    optimized["lenses"][0]["thickness_m"][7] = 0.006
    optimized["lenses"][0]["transform"]["position_m"][2] = 0.034
    historical = evaluate(s, optimized)
    adopted = copy.deepcopy(historical["scene"])
    adopted["initial_candidate"] = copy.deepcopy(historical["candidate"])
    adopted["lenses"][0]["transform"] = copy.deepcopy(optimized["lenses"][0]["transform"])
    reopened = loads(dumps(adopted))
    result = evaluate(reopened)
    assert result["candidate"]["lenses"] == optimized["lenses"]
    assert result["candidate"]["seed_candidate_id"] == optimized["id"]
    assert result["candidate"]["id"] != optimized["id"]
    assert result["metrics"] == historical["metrics"]
    assert result["records"][0]["fields"] == historical["records"][0]["fields"]
    if goal_reference == "lens-1":
        assert result["records"][0]["metrics"]["requested_focus_m"][0][2] == pytest.approx(0.264)
        assert historical["scene"]["lenses"][0]["transform"]["position_m"][2] == 0.034


def test_seed_survives_source_goal_frequency_edits_and_pose_edit_moves_it():
    s = small_scene()
    seed = compile_candidate(s)
    seed["lenses"][0]["thickness_m"] = [0.004]*64
    s["initial_candidate"] = copy.deepcopy(seed)
    s["beams"][0]["goal"]["points_m"] = [[0.02, 0, 0.3]]
    s["frequencies_Hz"] = [62.5e9, 63e9, 63.5e9]
    for side in ("tx", "rx"):
        s[side]["kind"] = "ula"
        s[side]["counts"] = [3, 1]
        s["beams"][0][side]["kind"] = "focus"
    s["lenses"][0]["transform"]["position_m"][2] = 0.037
    s["lenses"][0]["phase_offset_rad"] = 1.7
    moved = compile_candidate(s)
    assert moved["lenses"][0]["thickness_m"] == seed["lenses"][0]["thickness_m"]
    assert moved["lenses"][0]["phase_rad"] == seed["lenses"][0]["phase_rad"]
    assert moved["lenses"][0]["transform"] == s["lenses"][0]["transform"]
    assert s["initial_candidate"] == seed


@pytest.mark.parametrize("edit,match", [
    (lambda s: s["lenses"][0].update(grid_shape=[4, 4]), "Candidate grid_shape"),
    (lambda s: s["lenses"][0]["material"].update(epsilon_r=3.0), "Candidate material"),
    (lambda s: s["lenses"][0].update(family="ideal_phase_sheet"), "Candidate family"),
    (lambda s: s["initial_candidate"]["lenses"][0]["thickness_m"].__setitem__(0, float("nan")), "finite"),
    (lambda s: s["initial_candidate"]["lenses"][0]["thickness_m"].__setitem__(0, 0.201), "fabrication bounds"),
])
def test_incompatible_or_invalid_retained_seed_fails_closed(edit, match):
    s = small_scene()
    s["initial_candidate"] = compile_candidate(s)
    edit(s)
    with pytest.raises(ValueError, match=match):
        compile_candidate(s)


def test_explicit_candidate_takes_priority_and_resynthesis_requires_clear_seed():
    s = small_scene()
    seed = compile_candidate(s)
    seed["lenses"][0]["thickness_m"] = [0.004]*64
    s["initial_candidate"] = seed
    explicit = copy.deepcopy(seed)
    explicit["id"] = "explicit-physical-candidate"
    explicit["lenses"][0]["thickness_m"] = [0.006]*64
    assert compile_candidate(s, explicit) == explicit
    s["initial_candidate"] = None
    rebuilt = compile_candidate(s)
    assert rebuilt["lenses"][0]["thickness_m"] != seed["lenses"][0]["thickness_m"]


def test_boundary_maximum_does_not_invent_an_interior_focus():
    s = small_scene()
    s["lenses"] = []
    result = evaluate(s)
    metric = result["records"][0]["metrics"]
    assert metric["sampled_peak_status"] == "maximum_on_observation_boundary_no_interior_focus_identified"
    assert metric["sampled_peak_m"] != metric["requested_focus_m"][0]
