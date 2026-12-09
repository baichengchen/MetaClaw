"""Finite EM reference preflight/rebinding on fake native APIs only."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction.model_preparation_finite_reference import GUARDS
from simulation.test_hfss_model_preparation_contract import finite,compile_spec
from simulation.test_hfss_model_preparation_reference_reuse import Modeler


PROOF={"native_registry_verified":True,"saved_boundary_source_values_verified":True,"setup_mesh_semantics_verified":True,
       "saved_report_expression_source_semantics_require_additional_readback":False}


def canonical(name,*,extra=False,pending=False):
    spec=finite(tpu=pending);spec["model_id"]=name
    for row in spec["interior_field_sampling"]["regions"]:
        row["post_export_xy_mask"]["radius_mm"]=.5
        row["center_xy_mm"]=[.5,.5]
    if extra and not pending:
        spec["installed_damper_assets"]=[{"component_id":"ATTACHMENT","asset_path":"C:/models/attachment.stl",
            "length_unit":"mm","material_role":"conductive_pla","expected_solid_count":1,
            "bounds_mm":[[2,0,0],[5,2,3]],"volume_mm3":18.,"transform_matrix4x4":deepcopy(geometry_matrix())}]
    return compile_spec(spec)


def geometry_matrix():
    return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]


@pytest.fixture
def state(tmp_path,monkeypatch,request):
    family=getattr(request,"param","damping")
    source=canonical("FINITE_BASELINE" if family=="baseline" else "FINITE_DMP00",extra=family!="baseline")
    target=canonical("FINITE_STB01" if family=="baseline" else "FINITE_CLD01" if family=="clearance" else "FINITE_DMP01",extra=True)
    bodies={};mapping=[]
    for index,asset in enumerate(source["geometry_assets"],1):
        name="Guard_"+asset["asset_id"] if asset["asset_id"] in GUARDS else "DonorAttachment"
        bounds=asset["expected_bounds_mm"]
        bodies[name]={"id":index,"type":"solid","bounds":list(bounds[0])+list(bounds[1]),
                      "material":"mh81_conductive_pla","model":True}
        mapping.append({"asset_id":asset["asset_id"],"asset_path":asset["path"],"object_names":[name],
                        "material_role":asset["material_role"],"transform_matrix4x4":deepcopy(asset["transform_matrix4x4"]),
                        "applied_transform_count":1,"native_transform_trace":[],"source_geometry":{}})
    names=[name for row in mapping for name in row["object_names"]]
    flags={name:{"material":row["material"],"model":row["model"],"solve_inside":True} for name,row in bodies.items()}
    physical=[min(b["bounds"][i] for b in bodies.values()) for i in range(3)]+[max(b["bounds"][i] for b in bodies.values()) for i in range(3,6)]
    bounds=em.expected_region_bounds(source,physical)
    bodies[em.REGION_NAME]={"id":100,"type":"solid","bounds":bounds,"material":em.AIR_MATERIAL_NAME,"model":True}
    s=SimpleNamespace(root=tmp_path,events=[],fault=None,source=source,target=target,bodies=bodies,names=names,
                      mapping={"assets":mapping},project_name="construction")
    class FiniteModeler(Modeler):
        @property
        def object_names(self):return list(self.state.bodies)
        def GetProperties(self,tab,server):
            if tab=="Geometry3DAttributeTab":return ["Model"] if not self.state.bodies[server]["model"] else ["Model","Material","Solve Inside"]
            return super().GetProperties(tab,server)
        def GetPropertyValue(self,tab,name,key):
            if not self.state.bodies[name]["model"] and key in ("Material","Solve Inside"):
                raise AssertionError("Hidden non-model attributes must not be queried")
            return super().GetPropertyValue(tab,name,key)
    modeler=FiniteModeler(s)
    faces=em._select_region_faces(modeler[em.REGION_NAME],bounds)
    old=em.expected_em_plan(source,geometry_records=[{"name":name,**row} for name,row in flags.items()],
        physical_bounds_mm=physical,region_faces=faces)
    for index,row in enumerate(old["native_physical_output_definitions"]["sampling_objects"],200):
        bodies[row["name"]]={"id":index,"type":row["kind"],"bounds":row["bounds_mm"],"material":em.AIR_MATERIAL_NAME,"model":False}
    field_names={row["name"] for row in old["native_field_definitions"]}|{"ComplexMag_E"}
    for key in ("normalized_field_expressions","material_absorption_expressions","independent_flux_expressions"):
        field_names.update(row["name"] for row in old["native_physical_output_definitions"][key])
    s.field_names=field_names;s.mesh={row["name"]:list(row["objects"]) for row in old["mesh"]}
    original_ids={name:body["id"] for name,body in bodies.items()}
    def record(name,*args):s.events.append((name,deepcopy(args)))
    class Fields:
        def DoesNamedExpressionExists(self,name):return name in field_names
        def DeleteNamedExpr(self,name):
            record("DeleteNamedExpr",name)
            if s.fault!="delete_ignored":field_names.remove(name)
        def AddNamedExpression(self,name,folder):
            record("AddNamedExpression",name,folder)
            if s.fault!="add_ignored":field_names.add(name)
        def __getattr__(self,name):return lambda *args:record(name,*args)
    class Mesh:
        def GetOperationNames(self,kind):return list(s.mesh)
        def GetMeshOpAssignment(self,name):
            return [bodies[item]["id"] if item in bodies else original_ids[item] for item in s.mesh[name]]
        def EditLengthOp(self,*args):record("EditLengthOp",*args)
        def ReassignOp(self,name,args):
            record("ReassignOp",name,args)
            if s.fault!="mesh_ignored":s.mesh[name]=list(args[1])
    fields,mesh=Fields(),Mesh()
    s.working=tmp_path/"construction.aedt";s.working.write_text("MUTABLE COPIED STOCK")
    s.donor=tmp_path/"source.aedt";s.donor.write_text("IMMUTABLE SOURCE")
    app=SimpleNamespace(modeler=modeler,desktop_class=SimpleNamespace(aedt_process_id=1234,port=50001),
        oproject=SimpleNamespace(GetName=lambda:s.project_name,GetPath=lambda:str(tmp_path)),
        odesign=SimpleNamespace(GetName=lambda:"Model",GetModule=lambda name:{"FieldsReporter":fields,"MeshSetup":mesh}[name]),
        oboundary=SimpleNamespace(ReassignBoundary=lambda *args:record("ReassignBoundary",*args)),
        oreportsetup=SimpleNamespace(GetAllReportNames=lambda:[row["name"] for row in old["native_reports"]]),
        osolution=SimpleNamespace(GetSourceContexts=lambda:[row["id"] for row in source["original_spec"]["excitations"]]))
    class App:
        def __getattr__(self,name):return getattr(app,name)
        def __setitem__(self,name,value):record("set_variable",name,value)
    s.app=App()
    inventory=geometry._native_inventory(s.app)
    historical={"accepted":True,"native_inventory":deepcopy(inventory),"full_geometry_verified":True,
                "connected_components_verified":True,"connected_component_verification_pending":False}
    receipt={"schema":"metaclaw.hfss_model_preparation_receipt/1","case_id":source["model_id"],"accepted":True,
        "native_saved":True,"native_reopened":True,"retained_native_saved":True,"retained_native_reopen_verified":True,
        "retained_project_closed":True,"retained_project_path":str(s.donor),"retained_native_project_path":str(s.donor),
        "analyze_calls":0,"qualified":False,"solved":False,"converged":False,"scientifically_validated":False,
        "construction_geometry":{"asset_mapping":s.mapping},"retained_geometry":historical,"construction_em":old,"retained_em":deepcopy(PROOF)}
    s.reference={"canonical":source,"preparation_receipt":receipt};s.old=old;s.receipt=receipt
    def verify(canonical,mapped,observed,*,require_connected_components=True):
        assert canonical==source and mapped==s.mapping
        record("verify_geometry",require_connected_components)
        if require_connected_components:assert observed==historical
        else:assert observed["connected_components_verified"] is False
        return observed
    def read(app,canonical,mapped,*,project_path,verify_connected_components):
        assert app is s.app and canonical==source and mapped==s.mapping and Path(project_path)==s.working
        assert verify_connected_components is False
        record("read_current_geometry",)
        rows=[{"asset_id":row["asset_id"],"objects":[geometry._observe_object(s.app,name,inventory) for name in row["object_names"]]} for row in mapping]
        observed={"accepted":True,"full_geometry_verified":False,"connected_components_verified":False,
                  "connected_component_verification_pending":True,"native_inventory":deepcopy(inventory),"assets":rows}
        return verify(canonical,mapped,observed,require_connected_components=False)
    def read_em(app,canonical,plan,*,project_path):
        assert app is s.app and canonical==source and plan==old and Path(project_path)==s.working
        record("read_current_em",)
        if s.fault=="readback":raise ValueError("current copied EM differs")
        return deepcopy(PROOF)
    monkeypatch.setattr(geometry,"verify_geometry_readback",verify)
    monkeypatch.setattr(geometry,"readback_geometry",read)
    monkeypatch.setattr(em,"readback_em",read_em)
    monkeypatch.setattr(em,"observe_plane_wave_configuration",lambda *args:{"native_mutations":False})
    return s


def replace_geometry(s,*,pending=False,checkpoint=False):
    for name in s.preflight["deletion_names"]:
        s.events.append(("delete_attachment",(name,)));s.bodies.pop(name)
    s.target=canonical(s.target["model_id"],extra=not pending,pending=pending)
    names=list(s.preflight["guard_names"])
    for index,asset in enumerate(s.target["geometry_assets"][8:],800):
        name="TargetAttachment"+str(index);bounds=asset["expected_bounds_mm"]
        s.bodies[name]={"id":index,"type":"solid","bounds":list(bounds[0])+list(bounds[1]),
                       "material":"mh81_conductive_pla" if asset["model"] else "mh81_pending_tpu_geometry_only","model":asset["model"]}
        names.append(name)
    if checkpoint:
        path=s.root/"geometry-only-checkpoint.aedt";path.write_text("MUTABLE CHECKPOINT")
        s.project_name=path.stem;s.preflight["post_geometry_project_path"]=str(path)
    return names


def reuse(s,names,**options):
    return em.prepare_em(s.app,s.target,names,reuse_existing=True,
        reference={**s.reference,"finite_preparation":s.preflight},**options)


def test_begin_verifies_actual_copy_then_deletes_only_geometry_bound_losses_in_reverse_dependency_order(state):
    s=state;before=deepcopy(s.reference)
    result=em.begin_finite_reference(s.app,s.target,s.reference)
    assert s.reference==before and result["source_owner_release_claimed"] is False
    assert result["guard_asset_mapping"]=={"assets":s.mapping["assets"][:8]}
    assert result["deletion_names"]==["DonorAttachment"]
    assert len(result["guard_native_observations"])==8
    labels=[event[0] for event in s.events]
    assert labels[:4]==["verify_geometry","read_current_geometry","verify_geometry","read_current_em"]
    removed=[event[1][0] for event in s.events if event[0]=="DeleteNamedExpr"]
    assert removed==[row["name"] for row in reversed(s.old["native_physical_output_definitions"]["material_absorption_expressions"])]
    assert all(row["name"] in s.field_names for row in s.old["native_field_definitions"])
    assert "ComplexMag_E" in s.field_names and "DonorAttachment" in s.bodies
    assert s.donor.read_text()=="IMMUTABLE SOURCE"


@pytest.mark.parametrize("pending,checkpoint",[(False,False),(False,True),(True,True)])
def test_finite_reuse_rebinds_mesh_losses_and_air_without_recreating_sources_reports_or_studies(state,pending,checkpoint):
    s=state;s.preflight=em.begin_finite_reference(s.app,s.target,s.reference)
    names=replace_geometry(s,pending=pending,checkpoint=checkpoint)
    before=deepcopy(s.bodies);result=reuse(s,names)
    modeled=[name for name in names if s.bodies[name]["model"]]
    assert all(row["objects"]==modeled for row in result["mesh"])
    assert [row["material_object"] for row in result["native_physical_output_definitions"]["material_absorption_expressions"] if "material_object" in row]==modeled
    assert result["native_created"] is False and result["saved_reopened_verified"] is False and result["analyze_calls"]==0
    assert result["reference_reuse"]["sources_contexts_reports_studies_sweep_inherited_unchanged"]
    assert result["native_enabled_source_contexts"]["independently_verified"]
    assert result["sources"]==s.target["original_spec"]["excitations"] and len(result["native_reports"])==12
    assert all(s.bodies[name]==before[name] for name in names)
    assert not {event[0] for event in s.events}&{"CreateReport","AssignRadiation","plane_wave","create_setup","EditSources","SetSourceContexts"}
    first_delete=next(i for i,event in enumerate(s.events) if event[0]=="delete_attachment")
    assert all(i<first_delete for i,event in enumerate(s.events) if event[0]=="DeleteNamedExpr")
    assert s.donor.read_text()=="IMMUTABLE SOURCE"


def test_changed_enclosure_resizes_existing_air_and_rebinds_radiation_faces(state):
    s=state;s.preflight=em.begin_finite_reference(s.app,s.target,s.reference);names=replace_geometry(s)
    s.bodies[names[-1]]["bounds"][3]+=3
    result=reuse(s,names)
    expected=s.bodies[names[-1]]["bounds"][3]+s.target["original_spec"]["boundaries"]["initial_air_padding_mm"]
    assert result["region"]["bounds_mm"][3]==expected
    edits=[event for event in result["reference_reuse"]["events"] if event.get("name")==em.REGION_NAME]
    assert edits[0]["disposition"]=="edited_inherited_creation_history"
    assert any(event[0]=="ReassignBoundary" for event in s.events)


@pytest.mark.parametrize("state",["baseline","clearance"],indirect=True)
def test_both_finite_stock_families_retain_all_eight_guards_with_only_target_attachments_rebound(state):
    s=state;s.preflight=em.begin_finite_reference(s.app,s.target,s.reference)
    old_guard_ids={name:s.bodies[name]["id"] for name in s.preflight["guard_names"]}
    names=replace_geometry(s);result=reuse(s,names)
    assert {name:s.bodies[name]["id"] for name in s.preflight["guard_names"]}==old_guard_ids
    assert result["reference_reuse"]["donor_case_id"]==s.source["model_id"]
    assert result["reference_reuse"]["source_owner_release_claimed"] is False
    assert result["mesh"][0]["objects"]==names and len(names)==9
    assert all(result[key] is False for key in ("solved","converged","scientifically_validated","qualified","saved_reopened_verified"))
    assert bool(s.preflight["deletion_names"]) is (s.source["model_id"]=="FINITE_DMP00")


@pytest.mark.parametrize("fault",["wrong_family","source_failed","source_unclosed","source_analyzed","source_original_path",
    "unknown_object","readback","reports_changed","sampling_identity","source_vector","study"])
def test_preflight_incomplete_or_incompatible_stock_refuses_before_loss_deletion(state,fault):
    s=state
    if fault=="wrong_family":s.target["model_id"]="FINITE_SHAPE_SQUARE"
    elif fault=="source_failed":s.receipt["accepted"]=False
    elif fault=="source_unclosed":s.receipt["retained_project_closed"]=False
    elif fault=="source_analyzed":s.receipt["analyze_calls"]=1
    elif fault=="source_original_path":s.receipt["retained_project_path"]=str(s.working)
    elif fault=="unknown_object":s.bodies["Unexpected"]=deepcopy(s.bodies["DonorAttachment"])
    elif fault=="readback":s.fault="readback"
    elif fault=="reports_changed":s.old["native_reports"][0]["expressions"].append("GainTotal")
    elif fault=="sampling_identity":s.target["original_spec"]["interior_field_sampling"]["diagnostic_z_planes_mm"].append(99)
    elif fault=="source_vector":s.old["sources"][0]["peak_electric_field_v_m"]=2
    elif fault=="study":s.old["setup"]["properties"]["MaximumPasses"]=99
    with pytest.raises(ValueError):em.begin_finite_reference(s.app,s.target,s.reference)
    assert not any(event[0]=="DeleteNamedExpr" for event in s.events)


@pytest.mark.parametrize("fault",["delete_ignored","mesh_ignored","add_ignored","guard_changed","wrong_project","wrong_contexts"])
def test_actual_rebinding_failure_never_claims_saved_reopen_success(state,fault):
    s=state
    if fault=="delete_ignored":
        s.fault=fault
        with pytest.raises(ValueError) as failure:em.begin_finite_reference(s.app,s.target,s.reference)
    else:
        s.preflight=em.begin_finite_reference(s.app,s.target,s.reference);names=replace_geometry(s)
        if fault=="guard_changed":s.bodies[names[0]]["bounds"][0]-=1
        elif fault=="wrong_project":s.preflight["post_geometry_project_path"]=str(s.root/"unrelated.aedt")
        elif fault=="wrong_contexts":s.app.osolution.GetSourceContexts=lambda:["wrong"]
        else:s.fault=fault
        with pytest.raises(ValueError) as failure:reuse(s,names)
    diagnostic=getattr(failure.value,"hfss_reference_reuse_diagnostic",None)
    if diagnostic:assert diagnostic["accepted"] is False and diagnostic["final_saved_reopen_verified"] is False
    assert s.donor.read_text()=="IMMUTABLE SOURCE"
