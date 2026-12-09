"""Fake-only original-cache and pending-TPU native transaction regressions."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_cache_diagnostic as diagnostic
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import units
from simulation.test_hfss_model_preparation_contract import finite
from simulation.test_hfss_model_preparation_asset_cache import write_tetra
from simulation.test_hfss_model_preparation_import_diagnostic import NativeApp,NativeDesktop


@pytest.fixture
def probe(monkeypatch,request):
    scratch=Path(__file__).parents[2]/"tmp";scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-cache-probe-",dir=scratch) as folder:
        root=Path(folder);runtime=root/"runtime";runtime.mkdir()
        write_tetra(runtime / "original.stl")
        spec=finite(tpu=True);canonical=contract.compile_model_spec(spec,source_path="C:/models/MODEL_SPEC.json")
        asset=canonical["geometry_assets"][0] if getattr(request,"param",None)=="conductive" else canonical["geometry_assets"][-1]
        desktop=NativeDesktop(root);app=NativeApp(desktop,desktop.projects["initial"])
        descriptor={"kind":"native_source_cache_probe","asset_id":asset["asset_id"]}
        target=root/"model.aedt";delivery=root/"retained/model.aedt";fault={"value":None};views=[];apps=[];reads=[]
        def cache(target_app,node,path,options):
            desktop.events.append(("cache_callback",str(path),deepcopy(options)))
            assert target_app is app
            if fault["value"]=="bad_proof":return {"verified":False}
            target_app.oproject.state.update({"part1":{"type":"solid","faces":12,"model":asset["model"],"role":asset["material_role"],"solve_inside":asset["solve_inside"]},
                "part2":{"type":"solid","faces":12,"model":asset["model"],"role":asset["material_role"],"solve_inside":asset["solve_inside"]}})
            return {"verified":True,"operation":"native_source_coordinate_support_copy","requested_source_path":str(path),
                    "assignment":["part1","part2"],"actual_native_format":"step" if fault["value"]=="derivative" else "stl",
                    "analyze_calls":0,"cache_hit":False,"ordinary_target_reopen_validation_still_required":True}
        def prepare(hfss,view,*,native_importer,geometry_checkpoint_path,**options):
            assert hfss is app and view is not canonical and view["geometry_assets"]==[asset] and view["control_geometry"]==[]
            assert set(view["materials"])=={asset["material_role"],"air"}
            assert view["materials"][asset["material_role"]]==canonical["materials"][asset["material_role"]]
            views.append(deepcopy(view));opts={"healing":False,"reduce_stl":False,"merge_planar_faces":False,"input_file_unit":"mm"}
            if fault["value"]=="bad_policy":opts["healing"]=True
            if fault["value"]=="no_callback":result={"assignment":["part1","part2"]}
            else:result=native_importer(hfss,{"id":asset["asset_id"]},runtime/("wrong.stl" if fault["value"]=="wrong_source" else "original.stl"),opts)
            if asset["model"] is False:
                assert Path(geometry_checkpoint_path)==target.with_name("cache-geometry-checkpoint.aedt")
                assert hfss.save_project(str(geometry_checkpoint_path)) is True and Path(geometry_checkpoint_path).stat().st_size>0
            else:assert geometry_checkpoint_path is None
            return {"asset_mapping":{"assets":[{"asset_id":asset["asset_id"],"object_names":result["assignment"],
                "material_role":asset["material_role"],"transform_matrix4x4":deepcopy(asset["transform_matrix4x4"]),"applied_transform_count":1}]}}
        def read(hfss,view,mapping,*,project_path,**options):
            desktop.events.append(("read_geometry",str(project_path)));reads.append(hfss)
            assert view["geometry_assets"]==[asset] and len(mapping["assets"])==1
            if asset["model"] is False:
                assert Path(project_path).is_file() and hfss.oproject.path==Path(project_path).parent
            phase=len(reads)-1
            if fault["value"]==f"material{phase}":raise RuntimeError("pending non-model material identity differs")
            for row in hfss.oproject.state.values():
                if row["type"]=="solid" and "role" in row:
                    assert row["model"]==asset["model"] and row["solve_inside"]==asset["solve_inside"] and row["role"]==asset["material_role"]
            extra=sorted(set(hfss.modeler.object_names)-{"part1","part2"})
            if fault["value"]==f"extra{phase}":extra.append("UnexpectedSolid")
            return {"unmapped_native_objects":extra,"material_readback":{"role":asset["material_role"],"pending":asset["model"] is False},
                    "assets":[{"asset_id":asset["asset_id"],"connected_solid_count":2,"model":asset["model"]}]}
        def factory(**options):
            desktop.events.append(("bind",deepcopy(options)))
            if fault["value"]=="stale":return app
            fresh=NativeApp(desktop,desktop.projects[options["project"]],fresh=True);apps.append(fresh)
            return fresh
        monkeypatch.setattr(geometry,"prepare_geometry",prepare);monkeypatch.setattr(geometry,"readback_geometry",read)
        monkeypatch.setattr(units,"set_native_length_unit",lambda modeler,unit:{"native_length_unit":unit})
        def run(**changes):
            options=dict(descriptor=descriptor,runtime=runtime,desktop=desktop,hfss_factory=factory,backend=object(),
                asset_paths={asset["path"]:str(runtime/"original.stl")},native_importer=cache,delivery_path=delivery)
            options.update(changes)
            return diagnostic.prepare_source_cache_diagnostic(app,canonical,target,**options)
        yield SimpleNamespace(**locals())


@pytest.mark.parametrize("probe",["pending","conductive"],indirect=True)
def test_one_original_role_transform_and_every_cache_body_survive_fresh_c_and_j_readbacks(probe):
    p=probe;before=deepcopy(p.canonical);report=p.run()
    assert p.canonical==before and len(p.views)==1 and p.views[0]["geometry_assets"]==[p.asset]
    assert report["accepted"] and report["native_reopened"] and report["retained_native_reopen_verified"]
    assert report["source_asset"]==p.asset and report["source_format"]=="stl" and not report["derivative_used"]
    assert report["diagnostic_only"] and report["excluded_from_campaign_project_index"] and not report["parent_condition_prepared"]
    assert not report["qualified"] and not report["full_contract_verified"] and not report["native_cache_admitted_for_campaign"]
    assert report["authorizations"]==contract.AUTHORIZATIONS and report["analyze_calls"]==0
    assert not report["broad_native_speedup_claimed"] and not report["solved"]
    assert len(p.reads)==3 and len({id(app) for app in p.reads})==3
    assert len([row for row in p.desktop.events if row[0]=="cache_callback"])==1
    assert not p.desktop.projects
    if p.asset["model"] is False:
        assert report["rf_material_properties_pending"] and report["canonical_model_flag"] is False
        assert Path(report["geometry_checkpoint_path"]).is_file()


@pytest.mark.parametrize("probe",["conductive"],indirect=True)
@pytest.mark.parametrize("fault",[None,"face_count","export_false","empty_export","missing_raw_parameter"])
def test_exact_raw_tolerance_probe_keeps_parent_pose_and_requires_all_fresh_native_facet_exports(probe,monkeypatch,fault):
    p=probe;original=deepcopy(p.canonical);views=[]
    # This diagnostic tests a source coordinate frame separately from the
    # parent assembly declaration; neither source nor parent is rewritten.
    p.asset["transform_matrix4x4"][0][3]=12.
    original=deepcopy(p.canonical)
    monkeypatch.setattr(diagnostic,"validate_preparation_contract",lambda value:None)
    source_bounds=[[0.,0.,0.],[2.,3.,4.]]
    monkeypatch.setattr(geometry,"source_stl_summary",lambda path:{"bounds_mm":source_bounds,"triangle_count":24})
    identity=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
    def prepare(app,view,*,native_importer,**options):
        views.append(deepcopy(view));asset=view["geometry_assets"][0]
        assert asset["transform_matrix4x4"]==identity and asset["expected_bounds_mm"]==source_bounds
        result=native_importer(app,{"id":asset["asset_id"]},p.runtime/"original.stl",
            {"healing":False,"reduce_stl":False,"merge_planar_faces":False,"input_file_unit":"mm"})
        return {"asset_mapping":{"assets":[{"asset_id":asset["asset_id"],"object_names":result["assignment"],
            "material_role":asset["material_role"],"transform_matrix4x4":identity,"applied_transform_count":1}]}}
    def read(app,view,mapping,**options):
        assert view["geometry_assets"][0]["transform_matrix4x4"]==identity
        return {"unmapped_native_objects":[]}
    def cache(*args,**kwargs):
        observation=p.cache(*args,**kwargs)
        observation.update(native_import_interpretation={"point_coincidence_tolerance":1e-9,"units_documented":False},
                           actual_import_call={"point_coincidence_tolerance":1e-9})
        if fault=="missing_raw_parameter":observation.pop("native_import_interpretation")
        if fault=="face_count":p.app.oproject.state["part1"]["faces"]=11
        return observation
    def export(modeler,*,file_name,file_path,file_format,assignment_to_export):
        assert file_format==".step" and assignment_to_export==["part1","part2"]
        p.desktop.events.append(("facet_export",file_name))
        if fault=="export_false":return False
        (Path(file_path)/(file_name+file_format)).write_bytes(b"" if fault=="empty_export" else b"FAKE_STEP_NOT_NATIVE")
        return True
    monkeypatch.setattr(geometry,"prepare_geometry",prepare);monkeypatch.setattr(geometry,"readback_geometry",read)
    monkeypatch.setattr(type(p.app.modeler),"export_3d_model",export)
    descriptor={**p.descriptor,"point_coincidence_tolerance":1e-9,"source_coordinate_frame":"identity","verify_native_facets":True}
    if fault:
        with pytest.raises(RuntimeError) as caught:p.run(descriptor=descriptor,native_importer=cache)
        assert not caught.value.preparation_receipt["accepted"]
    else:
        report=p.run(descriptor=descriptor,native_importer=cache)
        assert report["accepted"] and report["source_asset"]==p.asset
        assert report["diagnostic_asset"]["transform_matrix4x4"]==identity
        assert report["parent_assembly_transform_tested"] is False
        assert report["point_coincidence_tolerance_units_documented"] is False
        assert report["full_native_facet_comparison_pending"] is True
        assert report["exact_native_facet_equivalence_verified"] is False
        assert set(report["native_geometry_exports"])=={"before-save","after-reopen","retained-reopen"}
        assert all(row["native_face_count"]==24 and Path(row["path"]).is_file() for row in report["native_geometry_exports"].values())
    assert p.canonical==original


@pytest.mark.parametrize("probe",["conductive"],indirect=True)
@pytest.mark.parametrize("fault",[None,"source_extent","target_extent","reopen_extent","incomplete_capture"])
def test_original_extent100_probe_requires_both_owned_designs_and_complete_native_c_j_evidence(probe,monkeypatch,fault):
    from simulation.adapters.hfss_construction import model_preparation_import_diagnostic as native_data
    p=probe;original=deepcopy(p.canonical);identity=deepcopy(contract.IDENTITY)
    source_bounds=[[0.,0.,0.],[2.,3.,4.]]
    monkeypatch.setattr(geometry,"source_stl_summary",lambda path:{"bounds_mm":source_bounds,"triangle_count":24,"source_edge_count":36})
    def prepare(app,view,*,native_importer,**options):
        asset=view["geometry_assets"][0];assert asset["transform_matrix4x4"]==identity
        result=native_importer(app,{"id":asset["asset_id"]},p.runtime/"original.stl",
            {"healing":False,"reduce_stl":False,"merge_planar_faces":False,"input_file_unit":"mm"})
        return {"asset_mapping":{"assets":[{"asset_id":asset["asset_id"],"object_names":result["assignment"],
            "material_role":asset["material_role"],"transform_matrix4x4":identity,"applied_transform_count":1}]}}
    def cache(*args,**kwargs):
        observation=p.cache(*args,**kwargs)
        observation.update(native_import_interpretation={"native_model_extent":100,"units":"mm",
                "internal_scaling_documentation":"extent100_disables_default_divide100"},
            actual_source_extent_observation={"model_extent":10000 if fault=="source_extent" else 100},
            target_extent_observation={"model_extent":10000 if fault=="target_extent" else 100})
        return observation
    def observe(app,*,expected,project_path=None):
        if fault=="reopen_extent" and app.fresh:raise RuntimeError("saved native model extent100 not preserved")
        return {"units":"mm","model_extent":100,"saved_project_path":str(project_path),"design_name":"Model"}
    def capture(app,names,path,**options):
        path.parent.mkdir(exist_ok=True);path.write_text('EXPLICIT_FAKE_NATIVE_DATA\n')
        if fault=="incomplete_capture":raise RuntimeError("complete native coordinate getter failed")
        return {"path":str(path),"complete":True,"sampled":False,"face_count":24,"edge_count":36,"closed_two_face_shell":True}
    def export(modeler,*,file_name,file_path,file_format,assignment_to_export):
        assert assignment_to_export==["part1","part2"]
        (Path(file_path)/(file_name+file_format)).write_bytes(b"FAKE_NATIVE_STEP_NOT_GEOMETRY")
        return True
    monkeypatch.setattr(geometry,"prepare_geometry",prepare)
    monkeypatch.setattr(geometry,"readback_geometry",lambda *args,**kwargs:{"unmapped_native_objects":[]})
    monkeypatch.setattr(units,"observe_native_model_extent",observe,raising=False)
    monkeypatch.setattr(native_data,"_capture_native_coordinates",capture)
    monkeypatch.setattr(type(p.app.modeler),"export_3d_model",export)
    descriptor={**p.descriptor,"native_model_extent":100,"source_coordinate_frame":"identity","verify_native_facets":True}
    if fault:
        with pytest.raises(RuntimeError) as caught:p.run(descriptor=descriptor,native_importer=cache)
        assert not caught.value.preparation_receipt["accepted"]
    else:
        report=p.run(descriptor=descriptor,native_importer=cache)
        assert report["accepted"] and not report["derivative_used"] and not report["raw_point_tolerance_override"]
        assert report["construction_scale_power"]==0 and report["native_scale_allowed"] is False
        assert len(report["direct_native_coordinate_captures"])==3 and len(report["native_extent_readbacks"])==3
        assert all(row["complete"] and not row["sampled"] for row in report["direct_native_coordinate_captures"].values())
        assert report["exact_native_facet_equivalence_verified"] is False
    assert p.canonical==original


@pytest.mark.parametrize("probe",["pending","conductive"],indirect=True)
@pytest.mark.parametrize("strategy",["clipboard_clone","native_duplicate_translate"])
def test_explicit_probe_strategy_reaches_construction_and_every_saved_readback(probe,monkeypatch,strategy):
    p=probe;calls=[]
    def prepare(*args,**kwargs):calls.append(("prepare",deepcopy(kwargs)));return p.prepare(*args,**kwargs)
    def read(*args,**kwargs):calls.append(("read",deepcopy(kwargs)));return p.read(*args,**kwargs)
    monkeypatch.setattr(geometry,"prepare_geometry",prepare);monkeypatch.setattr(geometry,"readback_geometry",read)
    result=p.run(component_probe_strategy=strategy)
    assert result["accepted"] and result["component_probe_strategy"]==strategy
    assert [kind for kind,_ in calls]==["prepare","read","read","read"]
    if strategy=="clipboard_clone":assert all("component_probe_strategy" not in options for _,options in calls)
    else:assert all(options["component_probe_strategy"]==strategy for _,options in calls)
    assert result["canonical_model_flag"]==p.asset["model"] and result["canonical_solve_inside"]==p.asset["solve_inside"]


def test_unknown_component_probe_strategy_refuses_before_cache_or_native_model_changes(probe):
    with pytest.raises(RuntimeError,match="Unknown component probe strategy"):
        probe.run(component_probe_strategy="unverified")
    assert not probe.desktop.events and not probe.target.exists() and not probe.delivery.exists()


def test_native_probe_failure_retains_existing_measurements_for_future_diagnostic_receipt(probe,monkeypatch):
    measured={"strategy":"native_duplicate_translate","original":{"name":"part1","volume_mm3":2.0},
              "duplicate":{"name":"probe1","volume_mm3":1.5},"cleanup_verified":True,"error":"duplicate volume differs"}
    def fail(*args,**kwargs):
        error=RuntimeError("duplicate volume differs");error.hfss_component_probe_diagnostic=deepcopy(measured);raise error
    monkeypatch.setattr(geometry,"readback_geometry",fail)
    with pytest.raises(RuntimeError) as error:probe.run(component_probe_strategy="native_duplicate_translate")
    assert error.value.preparation_receipt["hfss_component_probe_diagnostic"]==measured
    assert not error.value.preparation_receipt["accepted"]
    assert not probe.target.exists() and not probe.delivery.exists()


@pytest.mark.parametrize("fault",["kind","asset","format","unit","outside","target_exists","retained_exists","checkpoint_exists"])
def test_invalid_source_or_targets_fail_before_any_cache_import(probe,fault):
    p=probe;options={}
    if fault=="kind":p.descriptor["kind"]="faceted_step_source_probe"
    if fault=="asset":p.descriptor["asset_id"]="MISSING"
    if fault in {"format","unit"}:
        # Full canonical validation itself must catch this; no truncated view can evade it.
        p.asset["format" if fault=="format" else "length_unit"]="step" if fault=="format" else "m"
    if fault=="outside":
        outside=p.root/"outside.stl";outside.write_bytes(b"FAKE")
        options["asset_paths"]={p.asset["path"]:str(outside)}
    if fault=="target_exists":p.target.write_bytes(b"PRESERVE")
    if fault=="retained_exists":p.delivery.parent.mkdir();p.delivery.write_bytes(b"PRESERVE")
    if fault=="checkpoint_exists":p.target.with_name("cache-geometry-checkpoint.aedt").write_bytes(b"PRESERVE")
    with pytest.raises((RuntimeError,ValueError)):p.run(**options)
    assert not any(row[0]=="cache_callback" for row in p.desktop.events)


@pytest.mark.parametrize("fault",["wrong_source","bad_policy","bad_proof","derivative","no_callback","not_callable"])
def test_actual_original_source_cache_callback_is_mandatory_and_cannot_substitute_a_derivative(probe,fault):
    p=probe;p.fault["value"]=fault
    with pytest.raises(RuntimeError):p.run(**({"native_importer":None} if fault=="not_callable" else {}))
    assert not p.target.exists() and not p.delivery.exists()


@pytest.mark.parametrize("fault",["save_false","empty_save","reopen_none","wrong_design","unexpected_object",
    "retained_save_false","retained_empty_save","retained_close"])
def test_native_save_close_reopen_and_full_unknown_inventory_fail_closed(probe,fault):
    p=probe;p.desktop.fault=fault
    with pytest.raises((RuntimeError,AssertionError)) as caught:p.run()
    report=caught.value.preparation_receipt
    assert report["accepted"] is False and not report.get("retained_native_reopen_verified",False)
    assert not report["native_cache_admitted_for_campaign"] and report["diagnostic_only"]


@pytest.mark.parametrize("phase",[0,1,2])
def test_pending_nonmodel_material_readback_must_pass_before_save_and_after_both_reopens(probe,phase):
    p=probe;p.fault["value"]=f"material{phase}"
    with pytest.raises(RuntimeError,match="material identity") as caught:p.run()
    assert not caught.value.preparation_receipt["accepted"]
    if phase==0:assert not p.target.exists()


def test_nonempty_design_or_unexpected_em_registry_cannot_be_used_for_cache_diagnostic(probe):
    p=probe
    p.app.oproject.state["ExistingSolid"]={"type":"solid","faces":4}
    with pytest.raises(RuntimeError,match="empty native design"):p.run()
    p.app.oproject.state.clear();p.app.oboundary.GetExcitations=lambda:["UnexpectedSource"]
    with pytest.raises(RuntimeError,match="Geometry-only native draft"):p.run()
    assert not any(row[0]=="cache_callback" for row in p.desktop.events)


def test_stale_wrapper_cannot_satisfy_reopened_native_proof(probe):
    p=probe;p.fault["value"]="stale"
    with pytest.raises(RuntimeError,match="fresh wrapper identity") as caught:p.run()
    assert not caught.value.preparation_receipt["accepted"]
