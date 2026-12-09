"""No-launch tests; all network and field arrays below are synthetic controls."""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.hfss60 import (
    build_hfss_request, check_hfss_adaptation, check_native_geometry,
    check_passive_power, check_refinement, compare_fields, compare_networks,
    independent_geometry_manifest, rectilinear_prisms, translate_hfss_request,
    modal_source_settings, reconstruct_coherent_fields,
)


def scene():
    def body(identity, y0, y1):
        return {"object_id": identity, "layer_id": "metal", "net_id": identity,
                "outer_um": [[0, y0], [10, y0], [10, y1], [0, y1]], "holes_um": [],
                "z_min_um": 0., "thickness_um": 1., "conductivity_S_m": 3e7, "relative_permittivity": 1.}
    return {"schema": "metahz.rfic-physical60/1", "study_id": "ihp_sg13g2_60ghz_sft_pngf_v1",
            "candidate_id": "synthetic_coupon", "parent_candidate_id": None, "family_id": "test", "revision": "r1", "units": "um",
            "parameters": {}, "lineage": {"source": "synthetic_no_launch_fixture"}, "technology": {}, "bias": {}, "layout": {},
            "numerical_geometry": {"units": "um", "conductors": [body("signal", 1, 2), body("return", -2, -1)], "background_volumes": []},
            "ports": [{"id": "input", "positive_node": "in", "negative_node": "gnd", "positive_object_ids": ["signal"],
                       "negative_object_ids": ["return"], "reference_ohm": 50., "normalization": "rms_power_waves", "current_direction": "into_passive",
                       "aperture_um": [[0, -1, 0], [0, 1, 0], [0, 1, 1], [0, -1, 1]],
                       "integration_line_um": [[0, -1, .5], [0, 1, .5]], "reference_plane": {"axis": "x", "position_um": 0.},
                       "qualification": {"status": "pending", "evidence": []}}],
            "partition": {"compact_interior_em_fields": "excluded"},
            "domain": {"bounds_um": [-5, -5, -5, 15, 5, 5], "boundary": "radiation"},
            "qualification": {"status": "unqualified", "blockers": ["Synthetic fixture; never native proof"]}}


def network(value=.1):
    return {"candidate_id": "test", "geometry_revision": "r1", "port_contract_id": "signed", "source_basis_id": "unit-rms-waves",
            "frequencies_hz": [58e9, 59e9, 60e9, 61e9, 62e9], "port_ids": ["p1", "p2"], "reference_ohm": [50., 50.],
            "s": np.full((5, 2, 2), value, complex), "directly_solved": [True]*5,
            "phasor_convention": "rms_exp_positive_j_omega_t", "current_direction": "into_passive_region"}


def build(value=None):
    return build_hfss_request(value or scene(), created_at="2026-09-25T03:00:00.000+00:00",
        frequencies_hz=[58e9, 59e9, 60e9, 61e9, 62e9], adaptive_frequency_hz=60e9,
        maximum_passes=12, local_max_length_um=.5, source_basis_id="test-rms-basis")


def test_hole_and_nonconvex_geometry_are_exact_not_bounding_boxes():
    boxes = rectilinear_prisms([[0, 0], [10, 0], [10, 10], [0, 10]],
        [[[3, 3], [7, 3], [7, 7], [3, 7]]], z_min_um=2, thickness_um=.4)
    assert sum(np.prod(np.array(b)[3:]-b[:3]) for b in boxes) == pytest.approx(84*.4)
    assert not any(b[0] < 5 < b[3] and b[1] < 5 < b[4] for b in boxes)
    lshape = rectilinear_prisms([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]], [], z_min_um=0, thickness_um=1)
    assert sum(np.prod(np.array(b)[3:]-b[:3]) for b in lshape) == 7
    assert len(lshape) == 2


@pytest.mark.parametrize("outer,holes", [
    ([[0, 0], [2, 0], [1, 2]], []),
    ([[0, 0], [10, 0], [10, 10], [0, 10]], [[[0, 2], [2, 2], [2, 4], [0, 4]]]),
    ([[0, 0], [10, 0], [10, 10], [0, 10]], [[[20, 2], [22, 2], [22, 4], [20, 4]]]),
    ([[0, 0], [10, 0], [10, 10], [0, 10]], [[[2, 2], [8, 2], [8, 8], [2, 8]], [[3, 3], [4, 3], [4, 4], [3, 4]]]),
])
def test_unsupported_diagonal_or_invalid_holes_rejected(outer, holes):
    with pytest.raises(ValueError):
        rectilinear_prisms(outer, holes, z_min_um=0, thickness_um=1)


def test_geometry_manifest_preserves_materials_units_and_exclusions():
    value = independent_geometry_manifest(scene())
    assert value["canonical_object_count"] == 2
    assert value["native_primitive_count"] == 2
    assert value["objects"][0]["material"]["conductivity_S_m"] == 3e7
    assert not value["uses_pngf_voxel_geometry"]
    assert value["compact_interiors"]["compact_interior_em_fields"] == "excluded"


def test_readback_detects_missing_body_thickness_and_material():
    manifest = independent_geometry_manifest(scene())
    readback = deepcopy(manifest["objects"])
    assert check_native_geometry(manifest, readback, coordinate_tolerance_um=1e-5, volume_relative_tolerance=1e-5)["passed"]
    readback[0]["bounds_um"][5] += .01
    readback[0]["material"]["conductivity_S_m"] = 1e7
    result = check_native_geometry(manifest, readback, coordinate_tolerance_um=1e-5, volume_relative_tolerance=1e-5)
    assert not result["passed"]
    with pytest.raises(ValueError, match="inventory"):
        check_native_geometry(manifest, readback[:1], coordinate_tolerance_um=1e-5, volume_relative_tolerance=1e-5)


def test_hfss_lowering_uses_exact_domain_lumped_planes_and_discrete_multiport(tmp_path):
    result = build()
    assert result["simir"]["units"]["length"] == "um"
    assert len(result["simir"]["boundaries"]) == 6
    port = result["simir"]["excitations"][0]
    assert port["waveform"]["integration_line"]["start"] == [0., -1., .5]
    assert port["waveform"]["reference_node"] == "body_1_0"
    assert port["waveform"]["signal_node"] == "body_0_0"
    assert not port["waveform"]["deembed"]
    study = result["simir"]["studies"][0]
    assert study["outputs"][0]["target"] == "full_network"
    assert study["solver_hints"]["evidence_policy"]["max_delta_s"] == .01
    assert not result["native_input_qualified"]
    translated = translate_hfss_request(result, tmp_path / "translated")
    assert translated.success
    assert (tmp_path / "translated" / "run_hfss.py").is_file()
    with pytest.raises(ValueError, match="unqualified"):
        translate_hfss_request(result, tmp_path / "refused", require_native=True)
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("defect", ["unresolved_aperture", "floating_contact", "missing_domain", "diagonal_aperture"])
def test_unresolved_or_fabricated_geometry_cannot_lower(defect):
    value = scene()
    if defect == "unresolved_aperture":
        value["ports"][0]["aperture_um"] = None
    elif defect == "floating_contact":
        value["ports"][0]["integration_line_um"][1][1] = .8
    elif defect == "missing_domain":
        value["domain"] = None
    else:
        value["ports"][0]["aperture_um"][2][0] = .1
    with pytest.raises(ValueError):
        build(value)


def test_complex_comparison_keeps_deep_null_entries():
    a, b = network(.001), network(.001)
    b["s"][3, 0, 0] = .04j
    result = compare_networks(a, b)
    assert not result["numerical_comparison_passed"]
    assert result["phase_tested_entries"] == 0
    assert result["worst_entry"] == {"frequency_hz": 61e9, "output_port": "p1", "input_port": "p1"}


def test_complex_port_reference_cannot_silently_become_real():
    a, b = network(), network()
    # NumPy casts complex arrays to real with a warning; discarding reactance
    # would compare two physically different wave-normalization contracts.
    b["reference_ohm"] = np.array([50 + 4j, 50 + 0j])
    with pytest.raises(ValueError, match="real"):
        compare_networks(a, b)


def test_no_fitted_phase_or_undefined_significant_transmission():
    a, b = network(.2), network(.2*np.exp(1j*np.deg2rad(6)))
    assert not compare_networks(a, b)["numerical_comparison_passed"]
    b["s"][:, 1, 0] = 0
    assert compare_networks(a, b)["undefined_significant_phase_entries"] == 5


@pytest.mark.parametrize("defect", ["candidate", "frequency", "order", "nan", "interpolated", "sparse"])
def test_cross_solver_binding_and_complete_frequency_coverage(defect):
    a, b = network(), network()
    if defect == "candidate": b["candidate_id"] = "other"
    elif defect == "frequency": b["frequencies_hz"][1] += 1
    elif defect == "order": b["port_ids"].reverse()
    elif defect == "nan": b["s"][0, 0, 0] = np.nan
    elif defect == "interpolated": b["directly_solved"][0] = False
    else:
        for row in (a, b):
            row["frequencies_hz"] = [60e9]
            row["s"] = row["s"][:1]
            row["directly_solved"] = [True]
    with pytest.raises(ValueError): compare_networks(a, b)


def test_refinement_requires_three_distinct_resolutions_and_final_adjacent_limits():
    levels = [{"maximum_cell_m": dx, "network": network(s), "coupled_gain_db": [gain]*5}
              for dx, s, gain in ((1e-6, .12, 10.), (.5e-6, .104, 10.4), (.25e-6, .1, 10.5))]
    assert check_refinement(levels)["passed"]
    with pytest.raises(ValueError, match="three"): check_refinement(levels[:2])
    levels[-1]["maximum_cell_m"] = .5e-6
    with pytest.raises(ValueError, match="decreasing"): check_refinement(levels)


def test_hfss_last_two_passes_required_and_true_is_not_integer_one():
    kwargs = dict(terminal_status="  Normal   completion ", analyze_returned=True, fresh_errors=0)
    assert check_hfss_adaptation(delta_s_passes=[.1, .009, .008], **kwargs)["passed"]
    assert not check_hfss_adaptation(delta_s_passes=[.1, .02, .008], **kwargs)["passed"]
    kwargs["analyze_returned"] = 1
    assert not check_hfss_adaptation(delta_s_passes=[.009, .008], **kwargs)["passed"]


def fields(value):
    return {"candidate_id": "c1", "geometry_revision": "r1", "port_contract_id": "ports", "source_basis_id": "basis",
            "excitation_id": "coherent-amplifier", "field_quantity": "E", "units": "V/m", "phasor_convention": "rms_exp_positive_j_omega_t",
            "frequencies_hz": [60e9], "coordinates_m": [[0, 0, 0], [1e-6, 0, 0]], "values": np.full((1, 2, 3), value, complex)}


def test_field_phase_units_and_mask_fail_closed():
    a, b = fields(1), fields(1j)
    assert not compare_fields(a, b, frozen_mask=[True, True], denominator_floor=1e-6)["passed"]
    b["values"] = a["values"]*1.01
    assert compare_fields(a, b, frozen_mask=[True, False], denominator_floor=1e-6)["passed"]
    b["units"] = "normalized"
    with pytest.raises(ValueError, match="units"):
        compare_fields(a, b, frozen_mask=[True, True], denominator_floor=1e-6)
    with pytest.raises(ValueError):
        compare_fields(a, a, frozen_mask=[False, False], denominator_floor=1e-6)


def test_passive_power_does_not_invent_heat():
    kwargs = dict(accepted_w=[1., 0.], conductor_loss_w=[.1, 0.], dielectric_loss_w=[.2, 0.], outward_radiation_w=[.7, 0.], denominator_floor_w=1e-12)
    assert check_passive_power(**kwargs)["passed"]
    kwargs["outward_radiation_w"] = [.5, 0.]
    assert not check_passive_power(**kwargs)["passed"]


def test_fields_use_actual_source_basis_inverse_and_zero_drive():
    basis = np.array([[[2., .2j], [.1, 3.]]], complex)
    coefficients = np.array([[1j, 2.]], complex)
    target = np.einsum("fps,fs->fp", basis, coefficients)
    e = np.arange(12).reshape(1, 2, 2, 3).astype(complex) + 2j
    h = .01 * e
    result = reconstruct_coherent_fields(incident_response=basis, desired_incident_waves=target,
        e_basis=e, h_basis=h, condition_limit=100., residual_limit=1e-12)
    np.testing.assert_allclose(result["coefficients"], coefficients, atol=1e-14)
    np.testing.assert_allclose(result["e"], 1j*e[:, 0] + 2*e[:, 1])
    wrong_terminal_coefficient_sum = np.einsum("fs,fsrv->frv", target, e)
    assert not np.allclose(result["e"], wrong_terminal_coefficient_sum)
    zero = reconstruct_coherent_fields(incident_response=basis, desired_incident_waves=np.zeros_like(target),
        e_basis=e, h_basis=h, condition_limit=100., residual_limit=1e-12)
    assert not np.any(zero["e"])
    assert not np.any(zero["h"])
    with pytest.raises(ValueError, match="rank-deficient"):
        reconstruct_coherent_fields(incident_response=np.ones((1, 2, 2)), desired_incident_waves=target,
            e_basis=e, h_basis=h, condition_limit=100., residual_limit=1e-12)


def test_modal_edit_sources_uses_power_not_voltage_or_wave_amplitude():
    result = modal_source_settings([{"native_excitation": "P1"}, {"native_excitation": "P2"}], [.5j, 0])
    assert result["assignment"] == {"P1:1": ("0.25W", "90deg"), "P2:1": ("0W", "0deg")}
    assert not result["use_incident_voltage"]
    assert not result["native_execution_verified"]


def test_mutated_lowering_and_reference_plane_cannot_masquerade_as_same_candidate(tmp_path):
    result = build()
    result["simir"]["nodes"][0]["geometry"]["parameters"]["size"][0] += 1
    with pytest.raises(ValueError, match="canonical input"):
        translate_hfss_request(result, tmp_path / "stale")
    assert not (tmp_path / "stale").exists()
    value = scene()
    value["ports"][0]["reference_plane"]["position_um"] = .1
    with pytest.raises(ValueError, match="reference_plane"):
        build(value)


def test_compact_bulk_exclusion_subtracts_only_owned_background_without_filling_holes():
    value=scene();value["ports"][0]["positive_node"]="BN"
    value["numerical_geometry"]["background_volumes"]=[dict(object_id="substrate",layer_id="si",
        outer_um=[[0,-3],[10,-3],[10,3],[0,3]],holes_um=[],z_min_um=-3.,thickness_um=2.,
        conductivity_S_m=1.,relative_permittivity=11.9,relative_permeability=1.,loss_tangent=0.)]
    value["partition"]["bn"]={"node":"BN","physical_aperture":{"port_id":"input","source_evidence":["synthetic"]},
        "exclusion_volume":{"units":"um","bounds_um":[1,-1,-3,3,1,-1],"object_ids":["substrate"],
                            "ownership":"compact_model","source_evidence":["synthetic"]}}
    result=independent_geometry_manifest(value)
    bodies=[row for row in result["objects"] if row["role"]=="background"]
    assert sum(row["volume_um3"] for row in bodies)==pytest.approx(112.)
    assert not any(all(row["bounds_um"][k]<p<row["bounds_um"][k+3] for k,p in enumerate([2,0,-2])) for row in bodies)
    assert result["compact_exclusion_numerical_fill"]=="vacuum_fixture_no_physical_field_admission"
    assert build(value)["geometry_manifest"]==result


def test_background_may_end_at_declared_domain_face_but_conductor_may_not():
    value=scene()
    value["numerical_geometry"]["background_volumes"]=[dict(object_id="substrate",outer_um=[[-5,-5],[15,-5],[15,5],[-5,5]],
        holes_um=[],z_min_um=-5.,thickness_um=1.,conductivity_S_m=0.,relative_permittivity=3.,relative_permeability=1.,loss_tangent=0.)]
    assert build(value)["geometry_manifest"]["canonical_object_count"]==3
    value["numerical_geometry"]["conductors"][0]["outer_um"][0][0]=-5
    value["numerical_geometry"]["conductors"][0]["outer_um"][3][0]=-5
    with pytest.raises(ValueError,match="strictly inside"):build(value)


def test_comparison_policy_cannot_weaken_frozen_study_limits():
    from metaclaw_solvers.rfic_inverse.hfss60 import ComparisonPolicy
    for name,value in vars(ComparisonPolicy()).items():
        with pytest.raises(ValueError,match="frozen"):
            ComparisonPolicy(**{name:value*2})
