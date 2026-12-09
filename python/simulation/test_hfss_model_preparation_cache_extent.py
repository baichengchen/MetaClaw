"""Explicit raw-STL extent100 diagnostic fences; no AEDT process is started."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import data_protocol
from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_import_diagnostic as diagnostic
from simulation.adapters.hfss_construction import units
from simulation.test_hfss_model_preparation_asset_cache import environment, clipboard_lock, import_asset, write_tetra
from simulation.test_hfss_model_preparation_cache_integration import source_contracts, construct
from simulation.test_hfss_model_preparation_cache_point_tolerance import raw_backend, ORDINARY, staged_source_probe
from simulation.test_hfss_model_preparation_import_diagnostic import support


RAW_SET = ["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False, "Max Model Extent:=", 100]


def geometry_core_text(*, extent=100, unit="mm", design="Model"):
    return f"""$begin 'AnsoftProject'
$begin 'HFSSModel'
Name='{design}'
$begin 'ModelSetup'
$begin 'GeometryCore'
Units='{unit}'
ModelExtents={extent}
$end 'GeometryCore'
$end 'ModelSetup'
$end 'HFSSModel'
$end 'AnsoftProject'
"""


@pytest.fixture
def saved_extent(tmp_path):
    state = SimpleNamespace(path=tmp_path/"original.aedt", extent=10000, unit="mm", design="Model",
                            ignore_setter=False, events=[])
    def set_units(arguments):
        state.events.append(("set",deepcopy(arguments)))
        if not state.ignore_setter: state.extent = arguments[-1]
    editor = SimpleNamespace(GetModelUnits=lambda:state.unit,SetModelUnits=set_units)
    app = SimpleNamespace(modeler=SimpleNamespace(oeditor=editor),
        oproject=SimpleNamespace(GetPath=lambda:str(state.path.parent),GetName=lambda:state.path.stem),
        odesign=SimpleNamespace(GetName=lambda:state.design))
    def save(path):
        state.path=Path(path)
        state.events.append(("save",str(path)))
        state.path.write_text(geometry_core_text(extent=state.extent,unit=state.unit,design=state.design),encoding="utf-8")
        return True
    app.save_project=save
    save(state.path)
    state.events.clear()
    return SimpleNamespace(app=app,state=state,root=tmp_path)


def test_extent_helper_uses_exact_verified_native_literal_then_fresh_design_bound_save(saved_extent):
    env=saved_extent
    target=env.root/"extent100.aedt"
    result=units.apply_native_model_extent(env.app,100,target)
    assert env.state.events==[("set",RAW_SET),("save",str(target))]
    assert result=={"units":"mm","model_extent":100,"saved_project_path":str(target),"design_name":"Model",
        "observation_source":"current design-bound saved native GeometryCore",
        "native_setter_used_for_observation":False}
    before=list(env.state.events)
    assert units.observe_native_model_extent(env.app,100,target)==result
    assert env.state.events==before
    assert env.root.joinpath("original.aedt").read_text().count("ModelExtents=10000")==1


@pytest.mark.parametrize("extent",[None,True,100.0,"100",0,8,10000])
def test_extent_setter_refuses_any_other_selection_before_native_mutation(saved_extent,extent):
    with pytest.raises(ValueError):units.apply_native_model_extent(saved_extent.app,extent,saved_extent.root/"new.aedt")
    assert not saved_extent.state.events


@pytest.mark.parametrize("fault",["existing","wrong_unit","ignored_setter"])
def test_extent_setter_cannot_claim_unsaved_or_unpreserved_parameter(saved_extent,fault):
    env=saved_extent; target=env.root/"new.aedt"
    if fault=="existing":target.write_text("preserve")
    elif fault=="wrong_unit":env.state.unit="cm"
    else:env.state.ignore_setter=True
    with pytest.raises((ValueError,RuntimeError)):units.apply_native_model_extent(env.app,100,target)
    if fault=="existing":assert target.read_text()=="preserve" and not env.state.events
    elif fault=="wrong_unit":assert not env.state.events
    else:assert env.state.events[0]==("set",RAW_SET)


@pytest.mark.parametrize("fault",["default_reset","bool","float","wrong_unit","wrong_design","duplicate_core","wrong_path"])
def test_extent_observation_is_strictly_saved_current_design_bound_and_read_only(saved_extent,fault):
    env=saved_extent
    text=geometry_core_text()
    if fault=="default_reset":text=geometry_core_text(extent=10000)
    elif fault=="bool":text=geometry_core_text(extent="true")
    elif fault=="float":text=geometry_core_text(extent="100.0")
    elif fault=="wrong_unit":text=geometry_core_text(unit="cm")
    elif fault=="wrong_design":text=geometry_core_text(design="Other")
    elif fault=="duplicate_core":text=text.replace("$end 'ModelSetup'",text[text.index("$begin 'GeometryCore'"):text.index("$end 'GeometryCore'")+len("$end 'GeometryCore'")]+"\n$end 'ModelSetup'")
    env.state.path.write_text(text,encoding="utf-8")
    with pytest.raises((RuntimeError,ValueError)):
        units.observe_native_model_extent(env.app,100,env.state.path.with_name("other.aedt") if fault=="wrong_path" else None)
    assert not env.state.events


def test_model_preparation_extent_helpers_do_not_change_standalone_unit_lowering():
    source=units.render_standalone_helpers()
    assert "def apply_native_model_extent" not in source and "Max Model Extent" not in source


@pytest.fixture
def extent_cache(environment,monkeypatch):
    env=environment; events=[]; captures=[]
    env.backend.allowed_app=env.support
    for app in (env.support,env.target):
        app.extent=10000
        app.saved_extent=None
        original=app.save_project
        def save(path,app=app,original=original):
            Path(path).parent.mkdir(parents=True,exist_ok=True)
            answer=original(path)
            app.saved_extent=app.extent
            events.append(("save",app,app.extent,str(path)))
            return answer
        monkeypatch.setattr(app,"save_project",save)
    def observe(app,expected=100,project_path=None):
        assert expected==100 and (project_path is None or Path(project_path)==app.saved_path)
        events.append(("observe",app,app.saved_extent))
        if app.saved_extent!=100:raise RuntimeError("saved native extent100 differs")
        return {"units":"mm","model_extent":100,"saved_project_path":str(app.saved_path),"design_name":app.design,
                "observation_source":"current design-bound saved native GeometryCore","native_setter_used_for_observation":False}
    def apply(app,extent,path):
        assert extent==100 and not Path(path).exists()
        events.append(("apply",app))
        app.extent=100
        app.save_project(str(path))
        return observe(app,extent,path)
    monkeypatch.setattr(units,"observe_native_model_extent",observe)
    monkeypatch.setattr(units,"apply_native_model_extent",apply)
    env.support.extent=100
    env.support.save_project(str(env.root/"SupportInitial.aedt"))
    env.target.save_project(str(env.root/"PhysicalInitial.aedt"))
    options={"native_model_extent":100,"source_capture_path":env.root/"native-coordinate-captures/source-import.jsonl"}
    capture_result={"complete":True,"closed_two_face_shell":True,"face_count":4}
    capture_fault=[None]
    def capture(app,names,path,*,phase,frame):
        assert app is env.support and phase=="source-import" and frame=="original_source_identity"
        assert names and not env.target.bodies
        captures.append({"names":list(names),"kinds":[app.bodies[name]["object_type"] for name in names],"extent":app.extent})
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        Path(path).write_text("source getter records\n")
        if capture_fault[0] is not None:raise capture_fault[0]
        return {"path":str(path),**capture_result}
    monkeypatch.setattr(diagnostic,"_capture_native_coordinates",capture)
    return SimpleNamespace(env=env,events=events,captures=captures,options=options,capture_result=capture_result,capture_fault=capture_fault)


def test_raw_extent_reapplies_after_unit_reset_before_import_and_copy_without_scale_or_raw_tolerance(extent_cache,monkeypatch):
    state=extent_cache;env=state.env
    calls=raw_backend(env,monkeypatch)
    original=env.backend.create_imported_cad
    def reset_units(*args,**kwargs):
        env.support.extent=10000
        return original(*args,**kwargs)
    monkeypatch.setattr(env.backend,"create_imported_cad",reset_units)
    env.backend.after_import=lambda:state.events.append(("native_import_extent",env.support.extent))
    cache=env.make(**state.options)
    result=import_asset(cache,env)
    assert calls==[ORDINARY] and ("native_import_extent",100) in state.events
    assert state.captures==[{"names":result["cold_native_import_registration"]["imported_names"],"kinds":["solid"],"extent":100}]
    assert result["actual_native_format"]=="stl" and result["actual_import_call"]==ORDINARY
    assert result["native_import_interpretation"]=={"native_model_extent":100,"units":"mm",
        "internal_scaling_documentation":"extent100_disables_default_divide100"}
    assert result["actual_source_extent_observation"]["model_extent"]==result["target_extent_observation"]["model_extent"]==100
    assert result["source_connected_components_verified"] and result["target_connected_components_verified"]
    assert result["target_material_assignment_pending"] and result["target_one_time_transform_pending"]
    assert ("__native_model_extent",100) in next(iter(cache.entries.values()))["key"][2]
    assert cache.context["project"]==env.support.project and env.support.saved_extent==env.target.saved_extent==100
    assert [row["phase"] for row in cache.evidence()["extent_observations"]]==[
        "source-before-import","source-after-import","source-before-copy","target-before-copy","target-after-copy"]
    assert env.support.bodies[next(iter(env.support.bodies))]["bounds_mm"]==[[0,0,0],[1,1,1]]


@pytest.mark.parametrize("capture_fails",[False,True])
def test_sheet_retains_full_source_getters_and_primary_type_failure_even_if_getter_fails(extent_cache,monkeypatch,capture_fails):
    state=extent_cache;env=state.env
    raw_backend(env,monkeypatch,object_type="sheet")
    if capture_fails:state.capture_fault[0]=RuntimeError("GetVertexPosition unsupported")
    cache=env.make(**state.options)
    with pytest.raises(RuntimeError,match="positive-solid inventory") as failure:import_asset(cache,env)
    proof=failure.value.hfss_cache_cold_import_diagnostic
    assert state.captures[0]["kinds"]==["sheet"]
    assert proof["source_native_coordinate_capture"]["path"]==str(state.options["source_capture_path"])
    assert proof["source_native_coordinate_capture"]["complete"] is (not capture_fails)
    assert bool(proof["source_capture_error"]) is capture_fails
    assert proof["actual_source_extent_observation"]["model_extent"]==100
    assert proof["cleanup_verified"] and not cache.entries and not env.target.bodies


@pytest.mark.parametrize("fault",["incomplete","not_closed","face_count","source_extent"])
def test_positive_solid_requires_all_source_capture_facets_and_preserved_extent_before_target_copy(extent_cache,monkeypatch,fault):
    state=extent_cache;env=state.env
    raw_backend(env,monkeypatch)
    if fault=="incomplete":state.capture_result["complete"]=False
    elif fault=="not_closed":state.capture_result["closed_two_face_shell"]=False
    elif fault=="face_count":state.capture_result["face_count"]=3
    else:env.backend.after_import=lambda:setattr(env.support,"extent",10000)
    cache=env.make(**state.options)
    with pytest.raises(RuntimeError):import_asset(cache,env)
    assert state.captures and not env.target.bodies and not cache.entries
    assert cache.last_cold_failure["source_native_coordinate_capture"]["face_count"]==state.capture_result["face_count"]
    if fault=="source_extent":assert cache.last_cold_failure["source_extent_error"]


def test_target_extent_reset_during_copy_rejects_and_cleans_only_target_delta(extent_cache,monkeypatch):
    state=extent_cache;env=state.env
    raw_backend(env,monkeypatch)
    env.target.paste_mutation=lambda app:setattr(app,"extent",10000)
    cache=env.make(**state.options)
    with pytest.raises(RuntimeError,match="saved native extent100 differs") as failure:import_asset(cache,env)
    proof=failure.value.hfss_cache_native_copy_diagnostic
    assert proof["cleanup_verified"] and len(env.support.bodies)==1 and not env.target.bodies
    assert proof["actual_source_extent_observation"]["model_extent"]==100
    assert proof["source_native_coordinate_capture"]["complete"] is True


@pytest.mark.parametrize("selection",[False,True,100.0,"100",8,10000])
def test_cache_extent_ctor_refuses_wrong_types_before_import(environment,selection):
    with pytest.raises(RuntimeError,match="extent100"):environment.make(native_model_extent=selection)
    assert environment.backend.calls==0


@pytest.mark.parametrize("fault",["missing_capture","relative_capture","raw_tolerance","native_dup"])
def test_cache_extent_optin_cannot_mix_settings_or_omit_retained_capture(extent_cache,fault):
    state=extent_cache;options=deepcopy(state.options)
    if fault=="missing_capture":options.pop("source_capture_path")
    elif fault=="relative_capture":options["source_capture_path"]=Path("relative.jsonl")
    elif fault=="raw_tolerance":options["point_coincidence_tolerance"]=1e-9
    else:options["component_probe_strategy"]="native_duplicate_translate"
    with pytest.raises(RuntimeError):state.env.make(**options)
    assert state.env.backend.calls==0


def test_common_cache_factory_applies_extent_only_after_standard_units_and_binds_capture_path(source_contracts,monkeypatch):
    state=source_contracts
    state.config["cases"]=state.config["cases"][:1]
    state.config["cases"][0]["project_path"]="outputs/001/model.aedt"
    state.config["native_diagnostic"]={"kind":"native_source_cache_probe","asset_id":"NW_LOWER",
        "native_model_extent":100,"source_coordinate_frame":"identity","verify_native_facets":True}
    def apply(app,extent,path):state.calls.append(("extent",app,extent,path))
    monkeypatch.setattr(units,"apply_native_model_extent",apply)
    original=deepcopy(state.config)
    result=construct(state)
    assert [row[0] for row in state.calls]==["bind","units","extent","cache"]
    assert state.calls[2][2:]==(100,state.runtime.parent/"native-support/extent100-initial-cache-001.aedt")
    assert result.kwargs["native_model_extent"]==100
    assert result.kwargs["source_capture_path"]==state.runtime.parent/"outputs/001/native-coordinate-captures/source-import.jsonl"
    assert "point_coincidence_tolerance" not in result.kwargs and state.config==original


def extent_snapshot(support):
    root,path,config,descriptor=staged_source_probe(support)
    descriptor.update(native_model_extent=100,source_coordinate_frame="identity",verify_native_facets=True)
    staged=Path(next(iter(config["asset_paths"].values())))
    write_tetra(staged)
    return root,path,config,descriptor


def test_common_extent_preflight_uses_original_stl_identity_without_step_or_native_files(support):
    root,path,config,descriptor=extent_snapshot(support)
    canonical=root/"runtime"/config["cases"][0]["canonical_path"]
    original=canonical.read_bytes()
    path.write_text(data_protocol.dumps(config),encoding="utf-8")
    assert worker.validate_snapshot_config(root)["native_diagnostic"]==descriptor
    assert canonical.read_bytes()==original and not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("fault",["float","bool","raw_tolerance","power","native_dup","frame","facets","nonmodel","role","range"])
def test_common_extent_preflight_rejects_mixed_unsafe_or_nonphysical_source_before_desktop(support,fault):
    root,path,config,descriptor=extent_snapshot(support)
    if fault=="float":descriptor["native_model_extent"]=100.0
    elif fault=="bool":descriptor["native_model_extent"]=True
    elif fault=="raw_tolerance":descriptor["point_coincidence_tolerance"]=1e-9
    elif fault=="power":descriptor["construction_scale_power"]=8
    elif fault=="native_dup":config["component_probe_strategy"]="native_duplicate_translate"
    elif fault=="frame":descriptor["source_coordinate_frame"]="assembly"
    elif fault=="facets":descriptor["verify_native_facets"]=False
    elif fault=="range":write_tetra(Path(next(iter(config["asset_paths"].values()))),displacement=500)
    else:
        import json
        canonical=root/"runtime"/config["cases"][0]["canonical_path"]
        document=json.loads(canonical.read_text())
        asset=document["geometry_assets"][0]
        if fault=="nonmodel":asset["model"]=False
        else:asset["material_role"]="tpu"
        canonical.write_text(json.dumps(document))
    path.write_text(data_protocol.dumps(config),encoding="utf-8")
    with pytest.raises((RuntimeError,ValueError)):worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))
