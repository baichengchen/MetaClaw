"""Finite-volume input gates; fake native APIs, no Desktop or license use."""
from copy import deepcopy
import pytest
from simulation.adapters.hfss_construction import material_assignment as material
from simulation.test_hfss_construction_material_assignment import App, contracts, fresh_project
from metaclaw_solvers.rfic_inverse.tests.test_hfss60 import build


def binding():
    return {"candidate_id":"synthetic", "node_id":"body_0_0", "canonical_object_id":"copper", "role":"conductor"}


def simir():
    return {"metadata":{"rfic60":{"canonical_scene":{"candidate_id":"synthetic",
        "numerical_geometry":{"conductors":[{"object_id":"copper"}],"background_volumes":[]}},
        "finite_volume_material_policy":{"schema":material.FINITE_VOLUME_POLICY_SCHEMA,"candidate_id":"synthetic",
            "solve_inside":True,"objects":[{key:value for key,value in binding().items() if key!="candidate_id"}]}}},
        "nodes":[{"id":"body_0_0","geometry":{"kind":"box"},"material_slots":[{"material_id":"mat_copper"}]}]}


def assigned():
    app=App();receipt=material.try_assign_literal(app,"solid",**contracts(),finite_volume_binding=binding())
    return app,receipt


def test_default_copper_surface_policy_is_preserved_but_rfic_explicit_volume_is_true():
    generic=material.plan_literal_assignment(**contracts())
    explicit=material.plan_literal_assignment(**contracts(),finite_volume_binding=binding())
    assert generic["solve_inside"] is False and "finite_volume_binding" not in generic
    assert explicit["solve_inside"] is True and explicit["policy"]=="rfic60_explicit_finite_volume"
    app,receipt=assigned()
    assert app.oeditor.calls[0][1][app.oeditor.calls[0][1].index("SolveInside:=")+1] is True
    assert material.verify_reopened_assignments(fresh_project(app),[receipt])["verified"] is True


def test_lowerer_explicitly_binds_all_finite_objects_and_radiation_volume():
    lowered=build();bindings=material.rfic60_finite_volume_policy(lowered["simir"])
    assert set(bindings)=={row["native_id"] for row in lowered["geometry_manifest"]["objects"]}|{"physical_domain"}
    assert bindings["body_0_0"]["canonical_object_id"]=="signal"
    assert bindings["physical_domain"]["role"]=="domain"


@pytest.mark.parametrize("phase",["construction","reopened_pre_solve"])
def test_independent_native_readback_does_not_mutate_or_read_wrapper_caches(phase):
    app,receipt=assigned();original=deepcopy(receipt)
    result=material.verify_rfic60_finite_volumes(app,simir(),{"body_0_0":["solid"]},[receipt],phase=phase)
    assert result["schema"]==material.FINITE_VOLUME_READBACK_SCHEMA and result["verified"]
    assert result["objects"][0]["raw_solve_inside_readback"]=="true"
    assert not result["native_assignment_performed"] and len(app.oeditor.calls)==1 and receipt==original


@pytest.mark.parametrize("change",[
    lambda app,receipt,doc,mapping:setattr(app.oeditor,"inside","false"),
    lambda app,receipt,doc,mapping:setattr(app.oeditor,"material",'"vacuum"'),
    lambda app,receipt,doc,mapping:setattr(app.oeditor,"object_id",18),
    lambda app,receipt,doc,mapping:setattr(app.oeditor,"solid",False),
    lambda app,receipt,doc,mapping:app.definition.__setitem__(-1,"1"),
    lambda app,receipt,doc,mapping:mapping.clear(),
    lambda app,receipt,doc,mapping:receipt["finite_volume_binding"].update(candidate_id="other"),
    lambda app,receipt,doc,mapping:receipt["finite_volume_binding"].update(canonical_object_id="other"),
    lambda app,receipt,doc,mapping:doc["nodes"][0]["material_slots"][0].update(material_id="other"),
])
def test_fresh_native_or_canonical_drift_fails_before_solve(change):
    app,receipt=assigned();doc=simir();mapping={"body_0_0":["solid"]};change(app,receipt,doc,mapping)
    with pytest.raises(ValueError):material.verify_rfic60_finite_volumes(app,doc,mapping,[receipt],phase="reopened_pre_solve")
    assert len(app.oeditor.calls)==1


@pytest.mark.parametrize("change",[
    lambda policy:policy.update(solve_inside=False),
    lambda policy:policy.update(candidate_id="other"),
    lambda policy:policy.update(objects=[]),
    lambda policy:policy["objects"].append(deepcopy(policy["objects"][0])),
    lambda policy:policy["objects"][0].update(node_id="missing"),
    lambda policy:policy["objects"][0].update(role="surface_impedance"),
    lambda policy:policy["objects"][0].update(role="background"),
    lambda policy:policy["objects"][0].update(canonical_object_id="other"),
    lambda policy:policy.update(callback="external.module"),
])
def test_closed_roster_and_policy_cannot_omit_or_relabel_volumes(change):
    doc=simir();change(doc["metadata"]["rfic60"]["finite_volume_material_policy"])
    with pytest.raises(ValueError):material.rfic60_finite_volume_policy(doc)


def test_actual_old_false_assignment_is_not_admitted_as_volume_evidence():
    app=App();old=material.try_assign_literal(app,"solid",**contracts())
    assert old["solve_inside"] is False
    with pytest.raises(ValueError,match="assignment differs"):
        material.verify_rfic60_finite_volumes(app,simir(),{"body_0_0":["solid"]},[old],phase="reopened_pre_solve")


def test_native_refusal_to_set_inside_is_hard_failure():
    app=App();app.oeditor.corrupt_inside="false"
    with pytest.raises(ValueError,match="Solve Inside"):
        material.try_assign_literal(app,"solid",**contracts(),finite_volume_binding=binding())


def test_reviewed_geometry_assigner_passes_policy_to_native_assignmaterial():
    from simulation.test_hfss_construction_material_assignment_integration import fixture
    from simulation.adapters.hfss_construction.geometry import box_material_assigner
    from simulation.adapters.hfss_construction.backend import load_backend
    app,obj,context=fixture();receipts=[]
    callback=box_material_assigner(app,load_backend(),context,receipts,finite_volume_materials={"mat_copper":binding()})
    load_backend().assign_material_if_needed(app,obj,"mc_copper_nominal",native_assigner=callback)
    assert receipts[0]["finite_volume_binding"]==binding() and app.oeditor.inside=="true"
    assert obj._solve_inside is True
