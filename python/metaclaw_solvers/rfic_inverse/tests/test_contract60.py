from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse.contract60 import (
    SCHEMA, STUDY_ID, frozen_specification, invalidate_descendant, validate_scene, validate_native_inputs,
)


def scene():
    return dict(schema=SCHEMA, study_id=STUDY_ID, candidate_id="seed", parent_candidate_id=None,
                family_id="ce", revision="r1", units="um", parameters={}, lineage={},
                technology={}, bias={}, layout={}, partition={},
                numerical_geometry=dict(units="um", conductors=[dict(object_id="route", layer_id="M1",
                    outer_um=[[0, 0], [1, 0], [1, 1], [0, 1]], holes_um=[], z_min_um=0.,
                    thickness_um=.4, conductivity_S_m=3e7, relative_permittivity=1., net_id="B")]),
                ports=[dict(id="B", positive_node="B", negative_node="return",
                    positive_object_ids=["route"], negative_object_ids=[], reference_ohm=50.,
                    aperture_um=None, integration_line_um=None, reference_plane=None,
                    normalization="rms_power_waves", current_direction="into_passive",
                    qualification=dict(status="pending", evidence=[]))], domain=None,
                qualification=dict(status="unqualified", blockers=["Shared bulk unresolved"]))


def test_saved_development_scene_does_not_become_native_ready():
    value = scene()
    assert validate_scene(value) == value
    with pytest.raises(ValueError, match="finite aperture unresolved"):
        validate_scene(value, require_native=True)


@pytest.mark.parametrize("mutation", [
    lambda s: s["numerical_geometry"]["conductors"][0].update(thickness_um=float("nan")),
    lambda s: s["numerical_geometry"]["conductors"].append(deepcopy(s["numerical_geometry"]["conductors"][0])),
    lambda s: s["ports"][0].update(positive_object_ids=["nonexistent"]),
    lambda s: s["ports"][0].update(negative_node="B"),
    lambda s: s.update(domain=dict(bounds_um=[0, 0, 0, 1, 1, -1], boundary="radiation")),
])
def test_invalid_geometry_or_terminal_binding_rejected(mutation):
    value = scene()
    mutation(value)
    with pytest.raises(ValueError):
        validate_scene(value)


def test_bias_edit_invalidates_coupled_fields_and_independent_verification():
    parent = scene()
    parent.update(fields={"old": True}, verification={"hfss_passed": True}, results={"gain": 15})
    child = invalidate_descendant(parent, candidate_id="changed", bias={"vcc_V": 1.3})
    assert child["parent_candidate_id"] == "seed"
    assert not {"fields", "verification", "results"}.intersection(child)
    assert parent["fields"] == {"old": True}
    with pytest.raises(ValueError, match="requires recompilation"):
        validate_scene(child, require_native=True)
    assert child["geometry_status"]=="recompilation_required"
    assert all(p["qualification"]=={"status":"pending","evidence":[]} for p in child["ports"])


def test_target_is_fixed_and_coverage_is_not_inferred_from_device_measurements():
    spec = frozen_specification(created_at="2026-09-24T20:12:00.000-07:00")
    assert spec["targets"]["gain_min_dB"] == 10
    assert len(spec["final_frequencies_hz"]) == 201
    assert spec["final_frequencies_hz"][0] == 55e9
    assert spec["final_frequencies_hz"][-1] == 65e9
    assert not spec["stability"]["admitted_evaluation_frequencies_hz"]
    assert spec["planning_allocation"]["compute_authorized"] is False
    with pytest.raises(ValueError, match="timezone"):
        frozen_specification(created_at="2026-09-24T20:12:00")


def complete_calibration_scene():
    value=scene()
    return_body=deepcopy(value["numerical_geometry"]["conductors"][0])
    return_body.update(object_id="return",outer_um=[[3.,0.],[4.,0.],[4.,1.],[3.,1.]],net_id="RETURN")
    value["numerical_geometry"]["conductors"].append(return_body)
    value["numerical_geometry"]["background_volumes"]=[]
    value["ports"][0].update(negative_object_ids=["return"],
        aperture_um=[[1.,.5,.2],[3.,.5,.2],[3.,.5,.3],[1.,.5,.3]],
        integration_line_um=[[3.,.5,.25],[1.,.5,.25]],
        reference_plane={"axis":"y","position_um":.5})
    value["domain"]={"bounds_um":[-1.,-1.,-1.,5.,2.,1.],"boundary":"radiation"}
    value["qualification"]={"status":"unqualified","blockers":["Calibration has not yet run"]}
    return value


def test_complete_calibration_can_run_before_its_future_qualification_result():
    value=complete_calibration_scene()
    assert validate_native_inputs(value,purpose="qualification")==value
    with pytest.raises(ValueError,match="not qualified"):
        validate_native_inputs(value,purpose="search")
    with pytest.raises(ValueError,match="Explicit qualification"):
        validate_native_inputs(value,purpose="bypass")


def test_calibration_still_requires_actual_finite_physical_inputs():
    value=complete_calibration_scene()
    value["partition"]["bn"]={"physical_aperture":None,"exclusion_volume":None}
    with pytest.raises(ValueError,match="Shared BN"):
        validate_native_inputs(value,purpose="qualification")
    value=complete_calibration_scene()
    value["ports"][0]["integration_line_um"][1]=[2.,.5,.25]
    with pytest.raises(ValueError,match="misses its physical contact"):
        validate_native_inputs(value,purpose="qualification")
    value=complete_calibration_scene()
    value["ports"][0]["aperture_um"][0][1]=.6
    with pytest.raises(ValueError,match="nonplanar"):
        validate_scene(value)


@pytest.mark.parametrize("change",[{"loss_tangent":-.1},{"relative_permittivity":float("nan")},
                                   {"thickness_um":0.},{"conductivity_S_m":-.1}])
def test_invalid_background_materials_fail_closed(change):
    value=complete_calibration_scene()
    value["numerical_geometry"]["background_volumes"]=[dict(object_id="substrate",
        outer_um=[[-1.,-1.],[5.,-1.],[5.,2.],[-1.,2.]],holes_um=[],z_min_um=-1.,thickness_um=.5,
        relative_permittivity=11.9,relative_permeability=1.,conductivity_S_m=2.,loss_tangent=0.)]
    value["numerical_geometry"]["background_volumes"][0].update(change)
    with pytest.raises(ValueError):validate_scene(value)


def test_foreign_candidate_qualification_cannot_admit_search():
    value=complete_calibration_scene()
    value["qualification"]={"status":"qualified","blockers":[],"evidence":["retained.json"],"candidate_id":"someone_else"}
    value["ports"][0]["qualification"]={"status":"passed","evidence":["ports.json"],"candidate_id":"someone_else"}
    with pytest.raises(ValueError,match="different or unspecified candidate"):
        validate_native_inputs(value,purpose="search")


def complete_bn_scene():
    """Synthetic ownership coupon, not a physically qualified IHP fixture."""
    value = complete_calibration_scene()
    value["ports"][0].update(id="BN", positive_node="BN")
    value["numerical_geometry"]["conductors"][0]["net_id"] = "BN"
    value["numerical_geometry"]["background_volumes"] = [dict(object_id="bulk",
        outer_um=[[-1.,-1.],[5.,-1.],[5.,2.],[-1.,2.]], holes_um=[], z_min_um=-1., thickness_um=.5,
        relative_permittivity=11.9, relative_permeability=1., conductivity_S_m=2., loss_tangent=0.)]
    value["partition"]["bn"] = dict(node="BN",
        physical_aperture={"port_id":"BN", "source_evidence":["synthetic contact fixture"]},
        exclusion_volume={"units":"um", "bounds_um":[.1,.1,-1.,.9,.9,-.5], "object_ids":["bulk"],
                          "ownership":"compact_model", "source_evidence":["synthetic declared compact ownership"]})
    return value


def test_explicit_bn_ownership_admits_only_a_complete_qualification_input():
    value = complete_bn_scene()
    assert validate_native_inputs(value, purpose="qualification") == value
    assert value["qualification"]["status"] == "unqualified"
    with pytest.raises(ValueError, match="not qualified"):
        validate_native_inputs(value, purpose="verification")
    value["ports"][0]["aperture_um"] = None
    with pytest.raises(ValueError, match="Shared BN port aperture"):
        validate_native_inputs(value, purpose="qualification")


@pytest.mark.parametrize("change", [
    lambda b: b.update(physical_aperture=True),
    lambda b: b.update(exclusion_volume=True),
    lambda b: b["physical_aperture"].update(port_id="nonexistent"),
    lambda b: b.update(node="wrong_terminal"),
    lambda b: b["physical_aperture"].update(source_evidence=[]),
    lambda b: b["exclusion_volume"].update(bounds_um=[0,0,float("nan"),1,1,0]),
    lambda b: b["exclusion_volume"].update(bounds_um=[0,0,-1,1,1,-1]),
    lambda b: b["exclusion_volume"].update(bounds_um=[0,0,-2,1,1,-1]),
    lambda b: b["exclusion_volume"].update(bounds_um=[.1,.1,-.4,.9,.9,-.2]),
    lambda b: b["exclusion_volume"].update(bounds_um=[.1,.1,-.8,.9,.9,.2]),
    lambda b: b["exclusion_volume"].update(object_ids=["route"]),
    lambda b: b["exclusion_volume"].update(object_ids=["bulk","bulk"]),
    lambda b: b["exclusion_volume"].update(ownership="unspecified"),
    lambda b: b["exclusion_volume"].update(source_evidence=True),
])
def test_bn_placeholder_or_inconsistent_physical_ownership_is_rejected(change):
    value = complete_bn_scene()
    change(value["partition"]["bn"])
    with pytest.raises(ValueError):
        validate_native_inputs(value, purpose="qualification")


def test_bn_exclusion_cannot_leave_overlapping_background_unclaimed():
    value = complete_bn_scene()
    extra = deepcopy(value["numerical_geometry"]["background_volumes"][0])
    extra["object_id"] = "other_bulk"
    value["numerical_geometry"]["background_volumes"].append(extra)
    with pytest.raises(ValueError, match="omits intersecting"):
        validate_native_inputs(value, purpose="qualification")


def test_bn_exclusion_uses_polygon_holes_instead_of_background_bounding_box():
    value = complete_bn_scene()
    value["numerical_geometry"]["background_volumes"][0]["holes_um"] = [[[0,0],[1,0],[1,1],[0,1]]]
    with pytest.raises(ValueError, match="intersect every named"):
        validate_native_inputs(value, purpose="qualification")
