"""Fake-native cache/ownership/LRU regressions; no native process is started."""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import struct
import threading
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_asset_cache as cache_module
from simulation.adapters.hfss_construction.model_preparation_geometry import _observe_object, source_stl_summary


@pytest.fixture(autouse=True)
def clipboard_lock(monkeypatch):
    from simulation.adapters.hfss_construction import model_preparation_clipboard as clipboard
    state={"active":False,"events":[]}
    @contextmanager
    def locked(*,timeout_seconds):
        assert timeout_seconds==3600 and state["active"] is False
        state["active"]=True;state["events"].append("enter")
        try:yield
        finally:state["active"]=False;state["events"].append("exit")
    monkeypatch.setattr(clipboard,"native_clipboard_transaction",locked)
    return state


def write_tetra(path, *, displacement=0):
    vertices = [(displacement,0,0),(displacement+1,0,0),(displacement,1,0),(displacement,0,1)]
    faces = [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]
    payload = bytearray(b"Owned cache test fixture".ljust(80,b" "))+struct.pack("<I",4)
    for face in faces:
        coordinates = [value for index in face for value in vertices[index]]
        payload.extend(struct.pack("<12fH",0,0,0,*coordinates,0))
    path.write_bytes(payload)


class NativeEditor:
    def __init__(self, app):
        self.app = app

    def GetModelUnits(self):
        return self.app.unit

    def GetObjectBoundingBox(self, name):
        return [value for row in self.app.bodies[name]["bounds_mm"] for value in row]

    def GetObjectIDByName(self, name):
        return self.app.bodies[name]["object_id"]

    def GetObjectVolume(self, name):
        return self.app.bodies[name]["volume_mm3"]

    def GetFaceIDs(self, name):
        body = self.app.bodies[name]
        offset = body.get("face_id_offset", 0)
        return list(range(offset+1, offset+body["face_count"]+1))

    def GetPropertyValue(self, tab, name, property_name):
        assert tab == "Geometry3DAttributeTab"
        if property_name in {"Material","Solve Inside"} and not self.app.bodies[name]["model"]:
            raise RuntimeError("Native non-model solid attribute is hidden")
        key = {"Model": "model", "Solve Inside": "solve_inside", "Material": "material"}[property_name]
        return self.app.bodies[name][key]

    def Copy(self, arguments):
        self.app.cluster.clipboard = [deepcopy(self.app.bodies[name]) for name in arguments[-1].split(",")]

    def Paste(self):
        for body in self.app.cluster.clipboard:
            copied = deepcopy(body)
            copied["object_name"] = self.app.new_name("Pasted")
            copied["object_id"] = self.app.cluster.next_id()
            self.app.bodies[copied["object_name"]] = copied
        if self.app.paste_mutation:
            self.app.paste_mutation(self.app)


class NativeObject:
    def __init__(self, body):
        self.body = body

    @property
    def is_model(self):
        return self.body["model"]

    @is_model.setter
    def is_model(self, value):
        self.body["model"] = value

    @property
    def solve_inside(self):
        return self.body["solve_inside"]

    @solve_inside.setter
    def solve_inside(self, value):
        if self.body["material"] == "vacuum" and value is False:
            raise RuntimeError("An object assigned zero-conductivity vacuum must have Solve Inside enabled")
        # The installed PyAEDT setter promotes a non-model object first.
        self.body["model"] = True
        self.body["solve_inside"] = value


class NativeModeler:
    def __init__(self, app):
        self.app, self.oeditor = app, NativeEditor(app)

    def __getitem__(self, name):
        return NativeObject(self.app.bodies[name])

    def refresh_all_ids(self):
        pass

    def delete(self, names):
        for name in names:
            del self.app.bodies[name]
        return True


class NativeProjectApi:
    def __init__(self, app):
        self.app = app

    def GetName(self):
        return self.app.project

    def GetPath(self):
        return str(self.app.saved_path.parent)


class NativeDesktop:
    def __init__(self, cluster):
        self.cluster = cluster

    def GetProjectList(self):
        return list(self.cluster.projects)

    def CloseProject(self, name):
        del self.cluster.projects[name]

    def OpenProject(self, path):
        app = self.cluster.saved[path]
        self.cluster.projects[app.project] = app
        return app.oproject


class NativeCluster:
    def __init__(self):
        self.projects, self.saved, self.clipboard = {}, {}, []
        self.counter = 0
        self.desktop_api = NativeDesktop(self)

    def next_id(self):
        self.counter += 1
        return self.counter


class NativeApp:
    def __init__(self, cluster, project, design="Model"):
        self.cluster, self.project, self.design = cluster, project, design
        self.saved_path=Path.cwd()/"inert-initial-support.aedt"
        self.bodies, self.unit, self.paste_mutation = {}, "mm", None
        self.material_assignments=[]
        self.oproject = NativeProjectApi(self)
        self.odesign = SimpleNamespace(GetName=lambda: self.design)
        self.modeler = NativeModeler(self)
        self.oboundary = SimpleNamespace(GetBoundaries=lambda:[],GetExcitations=lambda:[])
        self.oanalysis = SimpleNamespace(GetSetups=lambda:[])
        self.desktop_class = SimpleNamespace(aedt_process_id=123,port=9000,aedt_version_id="2024.2",is_grpc_api=True,
                                             odesktop=cluster.desktop_api)
        cluster.projects[project] = self

    def new_name(self, prefix):
        return prefix+str(self.cluster.next_id())

    def assign_material(self,name,material):
        self.material_assignments.append((name,material))
        self.bodies[name]["material"]=material
        self.bodies[name]["solve_inside"]=True
        return True

    def save_project(self, path):
        self.saved_path=Path(path)
        self.project = Path(path).stem
        self.cluster.projects[self.project] = self
        self.cluster.saved[path] = self
        Path(path).write_bytes(b"Native support project fixture")
        return True


class Backend:
    def __init__(self):
        self.calls = 0
        self.after_import = None
        self.split_components = False

    def create_imported_cad(self, app, node, frames, materials, unit, simir, input_directory):
        assert app.project.startswith("Support") or app is getattr(self,"allowed_app",None)
        assert not frames and not node.get("frame")
        assert node["geometry"]["asset"]["import_options"] == {"length_unit":"mm","heal":False}
        assert node["material_slots"][0]["material_id"] == "cache_reference_vacuum"
        self.calls += 1
        source = source_stl_summary(node["geometry"]["asset"]["path"])
        records = source["components"] if self.split_components else [source]
        names = []
        for record in records:
            name = app.new_name("Imported")
            body = {"object_name":name,"object_id":app.cluster.next_id(),"object_type":"solid",
                    "material":"vacuum","model":True,"solve_inside":True,
                    "bounds_mm":record["bounds_mm"],"volume_mm3":record["volume_mm3"],
                    "face_count":record["triangle_count"],
                    "components":[record] if self.split_components else source["components"]}
            app.bodies[name] = body
            names.append(name)
        if self.after_import:
            self.after_import()
        return {"imported_names":names,"verified":True,"asset_path":node["geometry"]["asset"]["path"],"import_call":{"healing":False,"input_file_unit":"mm","reduce_stl":False,"merge_planar_faces":False}}


@pytest.fixture
def environment(tmp_path, monkeypatch):
    first, second = tmp_path/"one.stl", tmp_path/"two.stl"
    write_tetra(first)
    write_tetra(second,displacement=3)
    cluster = NativeCluster()
    support, target = NativeApp(cluster,"SupportCache"), NativeApp(cluster,"PhysicalCase")
    backend, memory = Backend(), [0]
    monkeypatch.setattr(cache_module,"_owned_process",lambda lease:SimpleNamespace(pid=123))
    monkeypatch.setattr(cache_module,"_commitment",lambda lease:memory[0])
    monkeypatch.setattr(cache_module,"_native_inventory",lambda app:{name:body["object_type"] for name,body in app.bodies.items()})
    # Exercise the production direct native observer. A stale hand-built shape
    # previously hid the removal of full face-ID rosters from its contract.
    monkeypatch.setattr(cache_module,"_observe_object",_observe_object)
    def components(app,name):
        body = app.bodies[name]
        return {"component_count":len(body["components"]),"cleanup_verified":True,"originals_modified":False,
                "components":[{"object_name":name+"_component"+str(index),"object_type":"solid",
                               "bounds_mm":deepcopy(component["bounds_mm"]),"volume_mm3":component["volume_mm3"]}
                              for index,component in enumerate(body["components"])]}
    monkeypatch.setattr(cache_module,"_components",components)
    contracts = {}
    for path in (first,second):
        facts=source_stl_summary(path)
        contracts[str(path)]={"source_bounds_mm":facts["bounds_mm"],"expected_connected_solids":1,
                             "bounds_tolerance_mm":1e-4,"volume_relative_tolerance":1e-4}
    created=[]
    def make(**options):
        selected_contracts=options.pop("asset_contracts",contracts)
        cache=cache_module.NativeImportedAssetCache(support,backend=backend,owned_session={"pid":123,"creation_time":1},
            asset_contracts=selected_contracts,**options)
        created.append(cache)
        return cache
    yield SimpleNamespace(first=first,second=second,support=support,target=target,backend=backend,memory=memory,make=make,root=tmp_path,cluster=cluster)
    memory[0]=0
    for cache in created:
        if not cache.closed:
            cache.close()
    target_path=tmp_path.resolve()
    assert target_path.parent==tmp_path.parent.resolve()
    shutil.rmtree(target_path)


def import_asset(cache,environment,path=None,*,role="conductive_pla",target=None,options=None):
    path=path or environment.first
    node={"id":"TargetInstance","geometry":{"kind":"imported_asset","asset":{"format":"stl","path":str(path),
          "import_options":{"length_unit":"mm","heal":False}}},"material_slots":[{"slot":"bulk","material_id":role}]}
    return cache.native_importer(target or environment.target,node,path,
        options or {"healing":False,"input_file_unit":"mm","reduce_stl":False,"merge_planar_faces":False})


def test_one_cold_import_serves_multiple_target_roles_without_caching_installed_transforms(environment):
    cache=environment.make()
    first=import_asset(cache,environment)
    initial_name=first["assignment"][0]
    environment.target.bodies[initial_name]["bounds_mm"]=[[10,0,0],[11,1,1]]
    environment.target.bodies[initial_name]["material"]="mh81_conductive_pla"
    environment.target.bodies[initial_name]["model"]=True
    second=import_asset(cache,environment,role="tpu")
    assert environment.backend.calls==1
    assert first["cache_hit"] is False and second["cache_hit"] is True
    assert second["copied_native_objects"][0]["bounds_mm"]==[[0,0,0],[1,1,1]]
    assert second["target_material_assignment_pending"] is True
    assert second["target_one_time_transform_pending"] is True
    assert second["native_import_equivalence_claimed"] is False
    assert len(environment.support.bodies)==1 and len(environment.target.bodies)==2


def test_cache_consumes_complete_face_counts_without_requiring_face_id_rosters(environment):
    cache=environment.make()
    def renumber_native_faces(app):
        app.bodies[next(reversed(app.bodies))]["face_id_offset"]=1000
    environment.target.paste_mutation=renumber_native_faces
    first=import_asset(cache,environment)
    second=import_asset(cache,environment)
    assert first["cache_hit"] is False and second["cache_hit"] is True
    assert environment.backend.calls==1
    for result in (first,second):
        for body in result["source_coordinate_objects"]+result["copied_native_objects"]:
            assert body["face_count"]==4
            assert "face_ids" not in body
            assert body["face_id_roster_retained"] is False
            assert body["face_count_readback_api"]=="oeditor.GetFaceIDs"
            assert body["wrapper_cache_used"] is False


@pytest.mark.parametrize("defer", [False, True])
def test_explicit_target_deferral_retains_cold_proof_and_avoids_only_target_probes(environment,monkeypatch,defer):
    original = cache_module._components
    calls = []
    def observe(app, name):
        calls.append(app.project)
        return original(app, name)
    monkeypatch.setattr(cache_module, "_components", observe)
    cache = environment.make(defer_target_component_verification=defer)
    first = import_asset(cache, environment)
    second = import_asset(cache, environment)
    assert calls == (["SupportCache"] if defer else ["SupportCache", "PhysicalCase", "PhysicalCase"])
    assert environment.backend.calls == 1 and first["cache_hit"] is False and second["cache_hit"] is True
    assert len(next(iter(cache.entries.values()))["native_components"]) == 1
    for result in (first, second):
        assert result["source_connected_components_verified"] is True
        assert result["target_connected_components_verified"] is not defer
        assert result["target_connected_component_verification_pending"] is defer
        assert result["target_connected_component_verification_required_at_saved_reopen"] is defer
        assert result["copy_event"]["copied_connected_solid_count"] == (None if defer else 1)
        assert (result["copied_connected_components"] is None) is defer
        assert result["copied_native_objects"][0]["face_count"] == 4
    assert cache.evidence()["defer_target_component_verification"] is defer


@pytest.mark.parametrize("defer",[False,True])
def test_cache_forwards_native_probe_strategy_to_cold_warm_and_reference_reopen_checks(environment,monkeypatch,defer):
    original,calls=cache_module._components,[]
    def probe(app,name,**options):
        assert options=={"component_probe_strategy":"native_duplicate_translate"}
        calls.append(app.project)
        return original(app,name)
    monkeypatch.setattr(cache_module,"_components",probe)
    cache=environment.make(component_probe_strategy="native_duplicate_translate",defer_target_component_verification=defer)
    first=import_asset(cache,environment);second=import_asset(cache,environment)
    cache._verify_entry_components(next(iter(cache.entries.values())))
    assert calls==(["SupportCache","SupportCache"] if defer else
                  ["SupportCache","PhysicalCase","PhysicalCase","SupportCache"])
    assert all(result["component_probe_strategy"]=="native_duplicate_translate" for result in (first,second))
    assert cache.evidence()["component_probe_strategy"]=="native_duplicate_translate"


@pytest.mark.parametrize("invalid",[None,False,1,[],"unknown"])
def test_cache_refuses_unknown_probe_strategy_before_native_access(environment,invalid):
    with pytest.raises(RuntimeError,match="component probe strategy"):
        environment.make(component_probe_strategy=invalid)
    assert environment.backend.calls==0


@pytest.mark.parametrize("bad", [None, 0, 1, "true", []])
def test_cache_target_deferral_requires_boolean_before_native_access(environment,bad):
    with pytest.raises(RuntimeError, match="explicit boolean"):
        environment.make(defer_target_component_verification=bad)
    assert environment.backend.calls == 0 and not environment.support.bodies


def test_deferred_target_still_requires_exact_cold_source_component_match(environment,monkeypatch):
    cache = environment.make(defer_target_component_verification=True)
    mismatch_probe(monkeypatch)
    with pytest.raises(ValueError) as caught:
        import_asset(cache, environment)
    proof = caught.value.hfss_cache_cold_import_diagnostic["component_comparison_failure"]
    assert proof["native_components"][0]["volume_mm3"] == pytest.approx(1/3)
    assert proof["source_components"][0]["volume_mm3"] == pytest.approx(1/6)
    assert not environment.support.bodies and not environment.target.bodies


@pytest.mark.parametrize("key,value", [("volume_mm3",1.), ("bounds_mm",[[0,0,0],[2,1,1]]),
    ("face_count",3), ("material","pec"), ("model",False), ("solve_inside",False)])
def test_deferred_target_still_rejects_complete_object_copy_drift(environment,key,value):
    cache = environment.make(defer_target_component_verification=True)
    def mutate(app):
        app.bodies[next(reversed(app.bodies))][key] = value
    environment.target.paste_mutation = mutate
    with pytest.raises((RuntimeError, ValueError)):
        import_asset(cache, environment)
    assert not environment.target.bodies and len(environment.support.bodies) == 1


def test_copy_reference_flags_use_native_boolean_readback_without_wrapper_getters(environment,monkeypatch):
    # Stale wrapper flags cannot replace current uncached native booleans.
    monkeypatch.setattr(NativeObject,"is_model",property(lambda self:False,NativeObject.is_model.fset))
    monkeypatch.setattr(NativeObject,"solve_inside",property(lambda self:False,NativeObject.solve_inside.fset))
    cache=environment.make()
    result=import_asset(cache,environment)
    for body in result["source_coordinate_objects"]+result["copied_native_objects"]:
        assert body["model"] is True and body["solve_inside"] is True


@pytest.mark.parametrize("definition",["boundary","excitation","setup"])
def test_modeled_support_references_cannot_acquire_rf_definitions(environment,definition):
    if definition=="boundary":environment.support.oboundary.GetBoundaries=lambda:["Radiation","Radiation"]
    elif definition=="excitation":environment.support.oboundary.GetExcitations=lambda:["P1","Floquet Port"]
    else:environment.support.oanalysis.GetSetups=lambda:["Pilot81"]
    with pytest.raises(RuntimeError,match="no RF boundary"):
        environment.make()
    assert environment.backend.calls==0 and environment.target.bodies=={}


def test_lru_evicts_only_owned_support_geometry(environment):
    cache=environment.make(max_assets=1)
    first=import_asset(cache,environment)
    second=import_asset(cache,environment,environment.second)
    assert len(environment.support.bodies)==1
    assert len(environment.target.bodies)==2
    assert first["assignment"][0] in environment.target.bodies
    assert second["copied_native_objects"][0]["bounds_mm"]==[[3,0,0],[4,1,1]]
    assert any(event["operation"]=="evicted" for event in cache.evidence()["events"])


def test_modified_source_identity_refuses_warm_reuse_without_hashing(environment):
    cache=environment.make()
    import_asset(cache,environment)
    environment.first.write_bytes(environment.first.read_bytes()+b"changed")
    with pytest.raises(RuntimeError,match="bound source file changed"):
        import_asset(cache,environment)
    assert environment.backend.calls==1


@pytest.mark.parametrize("mutation",["missing","extra","sheet","moved","face_count"])
def test_bad_copy_delta_or_geometry_is_removed_without_touching_old_target(environment,mutation):
    cache=environment.make()
    old=import_asset(cache,environment)["assignment"][0]
    original=deepcopy(environment.target.bodies[old])
    def mutate(app):
        newest=next(reversed(app.bodies))
        if mutation=="missing":del app.bodies[newest]
        elif mutation=="extra":
            body=deepcopy(app.bodies[newest]);body["object_name"]="unexpected";app.bodies["unexpected"]=body
        elif mutation=="sheet":app.bodies[newest]["object_type"]="sheet"
        elif mutation=="face_count":app.bodies[newest]["face_count"]+=1
        else:app.bodies[newest]["bounds_mm"][0][0]=.1
    environment.target.paste_mutation=mutate
    with pytest.raises(RuntimeError):import_asset(cache,environment)
    assert environment.target.bodies=={old:original}
    assert len(environment.support.bodies)==1


def test_wrong_desktop_project_or_units_are_refused_before_copy(environment):
    cache=environment.make()
    environment.target.desktop_class.aedt_process_id=124
    with pytest.raises(RuntimeError,match="same owned"):import_asset(cache,environment)
    environment.target.desktop_class.aedt_process_id=123
    environment.target.unit="cm"
    with pytest.raises(RuntimeError,match="must be mm"):import_asset(cache,environment)
    environment.target.unit="mm"
    with pytest.raises(RuntimeError,match="distinct project"):import_asset(cache,environment,target=environment.support)
    assert environment.backend.calls==0


@pytest.mark.parametrize("name,value",[("healing",True),("reduce_stl",True),("merge_planar_faces",True),("input_file_unit","m")])
def test_import_alteration_or_wrong_units_are_refused(environment,name,value):
    cache=environment.make()
    options={"healing":False,"input_file_unit":"mm","reduce_stl":False,"merge_planar_faces":False,name:value}
    with pytest.raises(RuntimeError,match="semantics"):import_asset(cache,environment,options=options)
    assert environment.backend.calls==0


def test_private_commitment_budget_blocks_cold_growth_and_preserves_target(environment):
    cache=environment.make(max_committed_bytes=1024)
    environment.backend.after_import=lambda:environment.memory.__setitem__(0,2048)
    with pytest.raises(RuntimeError,match="commitment"):import_asset(cache,environment)
    assert environment.support.bodies=={}
    assert environment.target.bodies=={}


def test_support_save_close_reopen_retains_source_coordinate_cache(environment):
    cache=environment.make()
    import_asset(cache,environment)
    report=cache.checkpoint(environment.root/"SupportSaved.aedt",
        reopen_factory=lambda project,design:environment.cluster.projects[project])
    assert report["operation"]=="support_checkpoint_reopened_verified"
    assert report["physical_condition_count"]==0
    assert import_asset(cache,environment)["cache_hit"] is True
    assert environment.backend.calls==1


def test_cache_rejects_cross_thread_native_clipboard_operations(environment):
    cache=environment.make()
    errors=[]
    def other_thread():
        try:import_asset(cache,environment)
        except Exception as error:errors.append(str(error))
    thread=threading.Thread(target=other_thread)
    thread.start();thread.join()
    assert len(errors)==1 and "original active controller thread" in errors[0]
    assert environment.backend.calls==0


def test_one_cache_owner_per_native_desktop(environment):
    environment.make()
    with pytest.raises(RuntimeError,match="one controller-owned"):
        environment.make()


def test_reuse_plan_preserves_material_roles_without_claiming_measured_speedup(environment):
    cases=[{"model_id":"DMP00","geometry_assets":[{"path":str(environment.first),"material_role":"conductive_pla"}]*2},
           {"model_id":"DMP01","geometry_assets":[{"path":str(environment.first),"material_role":"tpu"}]}]
    plan=cache_module.reuse_plan(cases)
    assert plan["source_asset_count"]==1 and plan["target_instance_count"]==3
    assert plan["maximum_avoidable_repeated_imports_without_eviction"]==2
    assert plan["repeated_assets"][0]["material_roles"]==["conductive_pla","tpu"]
    assert plan["native_speedup_measured"] is False


@pytest.mark.parametrize("split",[False,True])
def test_every_connected_solid_and_every_native_object_is_copied(environment,split):
    path=environment.root/"compound.stl"
    path.write_bytes(environment.first.read_bytes()[:80]+struct.pack("<I",8)+
                     environment.first.read_bytes()[84:]+environment.second.read_bytes()[84:])
    facts=source_stl_summary(path)
    declaration={"source_bounds_mm":facts["bounds_mm"],"expected_connected_solids":2,
                 "bounds_tolerance_mm":1e-4,"volume_relative_tolerance":1e-4}
    environment.backend.split_components=split
    cache=environment.make(asset_contracts={str(path):declaration})
    result=import_asset(cache,environment,path)
    assert len(result["assignment"])==(2 if split else 1)
    assert len(result["copied_connected_components"])==2
    assert len(environment.target.bodies)==(2 if split else 1)


def test_one_large_asset_cannot_bypass_native_object_count_budget(environment):
    path=environment.root/"compound.stl"
    path.write_bytes(environment.first.read_bytes()[:80]+struct.pack("<I",8)+
                     environment.first.read_bytes()[84:]+environment.second.read_bytes()[84:])
    facts=source_stl_summary(path)
    declaration={"source_bounds_mm":facts["bounds_mm"],"expected_connected_solids":2,
                 "bounds_tolerance_mm":1e-4,"volume_relative_tolerance":1e-4}
    environment.backend.split_components=True
    cache=environment.make(asset_contracts={str(path):declaration},max_native_objects=1)
    with pytest.raises(RuntimeError,match="object budget"):
        import_asset(cache,environment,path)
    assert environment.support.bodies==environment.target.bodies=={}


def alias_contracts(environment, *, name="copied-name.stl", mutate=None):
    alias=environment.root/name
    alias.write_bytes(environment.first.read_bytes())
    facts=source_stl_summary(environment.first)
    expected={"format":"stl","length_unit":"mm","source_bounds_mm":facts["bounds_mm"],
              "expected_connected_solids":1,"expected_volume_mm3":facts["volume_mm3"],
              "bounds_tolerance_mm":1e-4,"volume_relative_tolerance":1e-4,
              "material_role":"conductive_pla","transform_matrix4x4":deepcopy(cache_module.IDENTITY)}
    requested=deepcopy(expected)
    if mutate:mutate(requested)
    return alias,{str(environment.first):expected,str(alias):requested}


@pytest.mark.parametrize("selection",[None,0,1,"true",{}])
def test_exact_byte_alias_selection_requires_literal_boolean(environment,selection):
    with pytest.raises(RuntimeError,match="explicit boolean"):
        environment.make(permit_byte_identical_aliases=selection)
    assert environment.backend.calls==0 and environment.support.bodies=={}


def test_exact_byte_alias_mode_has_a_hard_16_resident_comparison_bound(environment):
    with pytest.raises(RuntimeError,match="at most 16"):
        environment.make(permit_byte_identical_aliases=True,max_assets=17)


def test_default_cache_keeps_different_identical_paths_separate(environment):
    alias,contracts=alias_contracts(environment)
    cache=environment.make(asset_contracts=contracts)
    import_asset(cache,environment)
    result=import_asset(cache,environment,alias)
    assert result["cache_hit"] is False and result["exact_byte_alias_used"] is False
    assert result["exact_byte_alias_evidence"] is None and environment.backend.calls==2
    assert not any(event["operation"]=="exact_byte_alias_comparison" for event in cache.events)


def test_exact_byte_alias_retains_requested_authority_with_distinct_material_and_transform(environment):
    def change(asset):
        asset.update(material_role="tpu",model=False,solve_inside=True)
        asset["transform_matrix4x4"][0][3]=15
    alias,contracts=alias_contracts(environment,mutate=change)
    original=deepcopy(contracts)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True)
    import_asset(cache,environment)
    result=import_asset(cache,environment,alias,role="tpu")
    assert contracts==original and environment.backend.calls==1
    assert result["cache_hit"] is True and result["exact_byte_alias_used"] is True
    assert result["requested_source_path"]==str(alias.resolve())
    assert result["resident_source_path"]==str(environment.first.resolve())
    assert result["source_asset_file_identity"][0]==str(alias.resolve())
    assert result["cold_native_import_registration"]["asset_path"]==str(environment.first.resolve())
    proof=result["exact_byte_alias_evidence"]
    assert proof["verified"] is proof["comparison_complete"] is True
    assert proof["compared_equal_bytes_per_file"]==alias.stat().st_size
    assert proof["stream_bytes_read"]==2*alias.stat().st_size
    assert proof["source_geometry_invariants_equal"] is True
    assert "transform_matrix4x4" not in proof["source_geometry_invariants"]
    assert "material_role" not in proof["source_geometry_invariants"]
    assert result["target_material_assignment_pending"] is result["target_one_time_transform_pending"] is True
    assert result["copied_native_objects"][0]["bounds_mm"]==[[0,0,0],[1,1,1]]
    assert result["ordinary_target_reopen_validation_still_required"] is True


def test_same_geometry_bounds_count_and_volume_do_not_replace_complete_byte_equality(environment):
    alias,contracts=alias_contracts(environment)
    payload=bytearray(alias.read_bytes())
    payload[0]^=1  # Inert STL header: every geometric quantity stays identical.
    alias.write_bytes(payload)
    assert source_stl_summary(alias)==source_stl_summary(environment.first)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True)
    import_asset(cache,environment)
    result=import_asset(cache,environment,alias)
    assert result["cache_hit"] is False and result["exact_byte_alias_used"] is False
    assert environment.backend.calls==2
    comparison=next(event for event in cache.events if event["operation"]=="exact_byte_alias_comparison")
    assert comparison["verified"] is False and comparison["comparison_complete"] is False


@pytest.mark.parametrize("mutation",["alias_rewrite","resident_rewrite","alias_missing"])
def test_exact_byte_alias_reuse_rejects_changed_identity_even_when_file_bytes_match(environment,mutation):
    alias,contracts=alias_contracts(environment)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True)
    import_asset(cache,environment)
    import_asset(cache,environment,alias)
    before=deepcopy(environment.target.bodies)
    changed=environment.first if mutation=="resident_rewrite" else alias
    if mutation=="alias_missing":changed.unlink()
    else:
        info=changed.stat()
        os.utime(changed,ns=(info.st_atime_ns,info.st_mtime_ns+1_000_000))
        assert alias.read_bytes()==environment.first.read_bytes()
    with pytest.raises(RuntimeError,match="bound source|snapshot CAD"):
        import_asset(cache,environment,alias)
    assert environment.backend.calls==1 and environment.target.bodies==before


def test_requested_alias_identity_remains_frozen_after_resident_eviction(environment):
    alias,contracts=alias_contracts(environment)
    second=source_stl_summary(environment.second)
    contracts[str(environment.second)]={**deepcopy(contracts[str(environment.first)]),"source_bounds_mm":second["bounds_mm"]}
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True,max_assets=1)
    import_asset(cache,environment)
    import_asset(cache,environment,alias)
    import_asset(cache,environment,environment.second)
    info=alias.stat()
    os.utime(alias,ns=(info.st_atime_ns,info.st_mtime_ns+1_000_000))
    with pytest.raises(RuntimeError,match="after its first exact-byte"):
        import_asset(cache,environment,alias)
    assert environment.backend.calls==2


@pytest.mark.parametrize("changed_file",["requested","resident"])
def test_source_identity_change_during_stream_comparison_rejects_before_copy(environment,monkeypatch,changed_file):
    alias,contracts=alias_contracts(environment)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True)
    import_asset(cache,environment)
    before=deepcopy(environment.target.bodies)
    selected=alias if changed_file=="requested" else environment.first
    original_open=Path.open
    mutated=[]
    class Stream:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):self.stream.__enter__();return self
        def __exit__(self,*args):return self.stream.__exit__(*args)
        def read(self,size):
            assert size==cache_module.ALIAS_BUFFER_BYTES
            result=self.stream.read(size)
            if not mutated:
                info=selected.stat()
                os.utime(selected,ns=(info.st_atime_ns,info.st_mtime_ns+1_000_000))
                mutated.append(True)
            return result
    def opening(path,*args,**kwargs):
        stream=original_open(path,*args,**kwargs)
        return Stream(stream) if path==selected and args==("rb",) else stream
    monkeypatch.setattr(Path,"open",opening)
    with pytest.raises(RuntimeError,match="during exact byte comparison"):
        import_asset(cache,environment,alias)
    assert mutated and environment.backend.calls==1 and environment.target.bodies==before


def test_alias_component_proof_is_against_the_requested_source(environment,monkeypatch):
    alias,contracts=alias_contracts(environment)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True)
    import_asset(cache,environment)
    before=deepcopy(environment.target.bodies)
    reads=[]
    def altered(path):
        reads.append(Path(path))
        source=deepcopy(source_stl_summary(path))
        if Path(path)==alias:source["components"][0]["volume_mm3"]*=2
        return source
    monkeypatch.setattr(cache_module,"source_stl_summary",altered)
    with pytest.raises(ValueError,match="connected-volume multiset"):
        import_asset(cache,environment,alias)
    assert reads==[alias] and environment.target.bodies==before


@pytest.mark.parametrize("invariant",["source_bounds_mm","expected_connected_solids","volume_relative_tolerance"])
def test_identical_bytes_with_unmatched_static_source_contract_cannot_alias(environment,invariant):
    def change(asset):
        if invariant=="source_bounds_mm":asset[invariant]=[[0,0,0],[2,1,1]]
        elif invariant=="expected_connected_solids":asset[invariant]=2
        else:asset[invariant]=1e-3
    alias,contracts=alias_contracts(environment,mutate=change)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True)
    import_asset(cache,environment)
    if invariant=="volume_relative_tolerance":
        result=import_asset(cache,environment,alias)
        assert result["exact_byte_alias_used"] is False and result["cache_hit"] is False
    else:
        before=deepcopy(environment.target.bodies)
        with pytest.raises(RuntimeError,match="source coordinates|connected-volume"):
            import_asset(cache,environment,alias)
        assert environment.target.bodies==before and len(environment.support.bodies)==1
    assert environment.backend.calls==2
    assert not any(event["operation"]=="exact_byte_alias_comparison" for event in cache.events)


def test_alias_search_compares_at_most_16_complete_declared_resident_sources(environment):
    alias,contracts=alias_contracts(environment)
    paths=[environment.first]
    for index in range(1,16):
        path=environment.root/(str(index)+".stl")
        payload=bytearray(environment.first.read_bytes())
        payload[0]=index
        path.write_bytes(payload)
        contracts[str(path)]=deepcopy(contracts[str(environment.first)])
        paths.append(path)
    cache=environment.make(asset_contracts=contracts,permit_byte_identical_aliases=True,max_assets=16)
    for path in paths:import_asset(cache,environment,path)
    prior=len(cache.events)
    result=import_asset(cache,environment,alias)
    comparisons=[event for event in cache.events[prior:] if event["operation"]=="exact_byte_alias_comparison"]
    assert len(comparisons)==16 and comparisons[-1]["verified"] is True
    assert result["exact_byte_alias_used"] is True and environment.backend.calls==16


def mismatch_probe(monkeypatch,*,kind="volume"):
    original=cache_module._components
    def probe(app,name):
        result=deepcopy(original(app,name))
        if kind=="bounds":result["components"][0]["bounds_mm"][0][0]+=.1
        else:result["components"][0]["volume_mm3"]*=2
        return result
    monkeypatch.setattr(cache_module,"_components",probe)


def test_source_copy_paste_and_id_refresh_are_one_locked_transaction(environment,clipboard_lock,monkeypatch):
    copy,paste,refresh=NativeEditor.Copy,NativeEditor.Paste,NativeModeler.refresh_all_ids
    def copying(self,args):assert clipboard_lock["active"] is True;return copy(self,args)
    def pasting(self):assert clipboard_lock["active"] is True;return paste(self)
    def refreshing(self):assert clipboard_lock["active"] is True;return refresh(self)
    monkeypatch.setattr(NativeEditor,"Copy",copying)
    monkeypatch.setattr(NativeEditor,"Paste",pasting)
    monkeypatch.setattr(NativeModeler,"refresh_all_ids",refreshing)
    import_asset(environment.make(),environment)
    assert clipboard_lock["events"]==["enter","exit"]


@pytest.mark.parametrize("kind",["volume","bounds"])
def test_cold_failure_retains_original_and_probe_values_before_cleanup(environment,monkeypatch,kind):
    mismatch_probe(monkeypatch,kind=kind)
    cache=environment.make()
    with pytest.raises(ValueError) as caught:import_asset(cache,environment)
    diagnostic=caught.value.hfss_cache_cold_import_diagnostic
    assert diagnostic["original_source_coordinate_objects"][0]["volume_mm3"]==pytest.approx(1/6)
    actual=diagnostic["native_components"][0]
    if kind=="volume":assert actual["volume_mm3"]==pytest.approx(1/3)
    else:assert actual["bounds_mm"][0][0]==.1
    assert diagnostic["source_geometry"]["volume_mm3"]==pytest.approx(1/6)
    assert diagnostic["component_comparison_failure"]==caught.value.hfss_source_component_diagnostic
    assert diagnostic["component_probes"][0]["cleanup_verified"] is True
    assert diagnostic["cleanup_verified"] is True and environment.support.bodies=={}
    assert diagnostic["failed_source_checkpoint"]["requested"] is False
    assert cache.evidence()["last_cold_import_failure"]==diagnostic
    assert not list(environment.root.glob("*.aedt"))


def test_cold_import_volume_change_is_distinguished_from_clone_volume_change(environment):
    def imported_change():
        body=environment.support.bodies[next(reversed(environment.support.bodies))]
        body["volume_mm3"]*=2
        body["components"][0]["volume_mm3"]*=2
    environment.backend.after_import=imported_change
    cache=environment.make()
    with pytest.raises(ValueError) as caught:import_asset(cache,environment)
    diagnostic=caught.value.hfss_cache_cold_import_diagnostic
    assert diagnostic["original_source_coordinate_objects"][0]["volume_mm3"]==pytest.approx(1/3)
    assert diagnostic["native_components"][0]["volume_mm3"]==pytest.approx(1/3)
    assert diagnostic["source_geometry"]["volume_mm3"]==pytest.approx(1/6)


def test_explicit_failed_source_checkpoint_saves_before_cleanup_and_updates_support_identity(environment,monkeypatch):
    mismatch_probe(monkeypatch)
    target=environment.root/"failed-source.aedt"
    cache=environment.make(failed_source_checkpoint_path=target)
    events=[]
    save=environment.support.save_project
    delete=environment.support.modeler.delete
    def saving(path):
        events.append("save")
        assert environment.support.bodies
        return save(path)
    def deleting(names):events.append("delete");return delete(names)
    monkeypatch.setattr(environment.support,"save_project",saving)
    monkeypatch.setattr(environment.support.modeler,"delete",deleting)
    with pytest.raises(ValueError) as caught:import_asset(cache,environment)
    checkpoint=caught.value.hfss_cache_cold_import_diagnostic["failed_source_checkpoint"]
    assert events==["save","delete"] and target.is_file()
    assert checkpoint["native_saved"] is True and checkpoint["native_reopened"] is False
    assert checkpoint["geometry_readback_verified"] is False
    assert cache.context["project"]=="failed-source" and environment.support.bodies=={}
    cache.close()


@pytest.mark.parametrize("failure",["save_false","existing_after_admission","cleanup_false"])
def test_checkpoint_and_cleanup_failures_do_not_mask_original_component_error(environment,monkeypatch,failure):
    mismatch_probe(monkeypatch)
    target=environment.root/"failed-source.aedt"
    cache=environment.make(failed_source_checkpoint_path=target)
    if failure=="save_false":monkeypatch.setattr(environment.support,"save_project",lambda path:False)
    elif failure=="existing_after_admission":target.write_bytes(b"PRESERVE_EXISTING")
    else:monkeypatch.setattr(environment.support.modeler,"delete",lambda names:False)
    with pytest.raises(ValueError,match="connected-volume multiset") as caught:import_asset(cache,environment)
    diagnostic=caught.value.hfss_cache_cold_import_diagnostic
    assert diagnostic["component_comparison_failure"] is not None
    if failure=="cleanup_false":assert diagnostic["cleanup_verified"] is False and "cleanup_error" in diagnostic
    else:
        assert diagnostic["cleanup_verified"] is True and diagnostic["failed_source_checkpoint"]["native_saved"] is False
        assert "error" in diagnostic["failed_source_checkpoint"]
    if failure=="existing_after_admission":assert target.read_bytes()==b"PRESERVE_EXISTING"


@pytest.mark.parametrize("path_kind",["relative","existing","suffix"])
def test_failed_source_checkpoint_path_is_explicit_fresh_and_absolute(environment,path_kind):
    target=Path("relative.aedt") if path_kind=="relative" else environment.root/("existing.aedt" if path_kind=="existing" else "bad.txt")
    if path_kind=="existing":target.write_bytes(b"PRESERVE")
    with pytest.raises(RuntimeError,match="fresh absolute"):
        environment.make(failed_source_checkpoint_path=target)


def test_support_reference_explicitly_assigns_and_reads_vacuum_after_nonvacuum_import(environment):
    def imported_copper():environment.support.bodies[next(reversed(environment.support.bodies))]["material"]="copper"
    environment.backend.after_import=imported_copper
    cache=environment.make()
    result=import_asset(cache,environment)
    assert environment.support.material_assignments and all(material=="vacuum" for name,material in environment.support.material_assignments)
    assert all(body["material"]=="vacuum" and body["model"] is True and body["solve_inside"] is True
        for body in result["source_coordinate_objects"]+result["copied_native_objects"])
    assert result["support_reference_material"]=="vacuum" and result["target_material_assignment_pending"] is True
    assert result["support_reference_solve_inside"] is True
    assert cache.evidence()["support_reference_solve_inside"] is True


def test_native_like_vacuum_requires_solve_inside_and_cold_copy_uses_that_exact_state(environment):
    # d01 native v242 rejected the old vacuum/Model=True/SolveInside=False
    # combination and persisted True. Reject that invalid request in all fakes.
    body={"material":"vacuum","model":True,"solve_inside":True}
    obj=NativeObject(body)
    with pytest.raises(RuntimeError,match="zero-conductivity vacuum"):
        obj.solve_inside=False
    assert body["solve_inside"] is True
    cache=environment.make()
    first=import_asset(cache,environment)
    second=import_asset(cache,environment,role="tpu")
    for result in (first,second):
        assert result["support_reference_material"]=="vacuum"
        assert result["support_reference_model"] is True and result["support_reference_solve_inside"] is True
        assert all(record["material"]=="vacuum" and record["model"] is True and record["solve_inside"] is True
                   for record in result["source_coordinate_objects"]+result["copied_native_objects"])
        assert result["target_material_assignment_pending"] is True
        assert result["target_one_time_transform_pending"] is True


@pytest.mark.parametrize("failure",["return","material","inside","model"])
def test_support_normalization_rejects_api_failure_or_native_readback_mismatch(environment,monkeypatch,failure):
    if failure in {"return","material"}:
        environment.backend.after_import=lambda:environment.support.bodies[next(reversed(environment.support.bodies))].update(material="copper")
        original=environment.support.assign_material
        def assigning(name,material):
            if failure=="material":return True
            original(name,material)
            return False
        monkeypatch.setattr(environment.support,"assign_material",assigning)
    elif failure=="inside":
        monkeypatch.setattr(NativeObject,"solve_inside",property(NativeObject.solve_inside.fget,lambda self,value:self.body.update(solve_inside=False)))
    else:
        monkeypatch.setattr(NativeObject,"is_model",property(NativeObject.is_model.fget,lambda self,value:self.body.update(model=False)))
    cache=environment.make()
    with pytest.raises(RuntimeError,match="support reference") as caught:import_asset(cache,environment)
    assert caught.value.hfss_cache_cold_import_diagnostic["cleanup_verified"] is True
    assert environment.support.bodies==environment.target.bodies=={}


def step_compound(environment, **cache_options):
    path=environment.root/"compound.step"
    first,second=environment.first.read_bytes(),environment.second.read_bytes()
    path.write_bytes(first[:80]+struct.pack("<I",8)+first[84:]+second[84:])
    source=source_stl_summary(path)
    contract={"format":"step","source_bounds_mm":source["bounds_mm"],"expected_connected_solids":2,
              "expected_volume_mm3":source["volume_mm3"],"bounds_tolerance_mm":1e-4,"volume_relative_tolerance":1e-4}
    node={"id":"CAD","geometry":{"kind":"imported_asset","asset":{"format":"step","path":str(path),
        "import_options":{"length_unit":"mm","heal":False}}},"material_slots":[{"slot":"bulk","material_id":"conductive_pla"}]}
    cache=environment.make(asset_contracts={str(path):contract}, **cache_options)
    return path,node,cache


@pytest.mark.parametrize("mutation",[None,"order","volume","bounds","cleanup_failure"])
@pytest.mark.parametrize("defer", [False, True])
def test_non_stl_copy_verifies_each_component_and_preserves_failure_measurements(environment,monkeypatch,mutation,defer):
    path,node,cache=step_compound(environment,defer_target_component_verification=defer)
    if mutation:
        def alter(app):
            body=app.bodies[next(reversed(app.bodies))]
            if mutation=="order":body["components"].reverse()
            elif mutation in {"volume","cleanup_failure"}:
                body["components"][0]["volume_mm3"]+=.01
                body["components"][1]["volume_mm3"]-=.01
            else:body["components"][0]["bounds_mm"][0][0]+=.1
        environment.target.paste_mutation=alter
    if mutation=="cleanup_failure":monkeypatch.setattr(environment.target.modeler,"delete",lambda names:False)
    if mutation in {None,"order"}:
        result=cache.native_importer(environment.target,node,path,{"healing":False})
        proof=result["native_reference_component_comparison"]
        assert proof["verified"] is True and len(proof["matches"])==2
        assert result["target_connected_components_verified"] is True
        assert result["target_connected_component_verification_pending"] is False
        assert proof["bounds_tolerance_mm"]==1e-4 and proof["volume_relative_tolerance"]==1e-7
    else:
        with pytest.raises(RuntimeError,match="native reference connected-volume multiset") as caught:
            cache.native_importer(environment.target,node,path,{"healing":False})
        proof=caught.value.hfss_cache_native_component_diagnostic
        assert proof["verified"] is False and len(proof["reference_components"])==len(proof["observed_components"])==2
        failure=caught.value.hfss_cache_native_copy_diagnostic
        assert failure["component_comparison_failure"]==proof and failure["native_equivalence_verified"] is False
        assert cache.evidence()["last_native_copy_failure"]==failure
        if mutation=="cleanup_failure":assert failure["cleanup_verified"] is False and "cleanup_error" in failure
        else:assert failure["cleanup_verified"] is True and environment.target.bodies=={}


def test_native_reference_component_matching_handles_ambiguous_candidates_without_greedy_loss():
    reference=[{"object_name":"r0","bounds_mm":[[0,0,0],[1,1,1]],"volume_mm3":1.},
               {"object_name":"r1","bounds_mm":[[0,0,0],[1,1,1]],"volume_mm3":1.+5e-8}]
    observed=[{**deepcopy(reference[1]),"object_name":"a1"},{**deepcopy(reference[0]),"object_name":"a0"}]
    proof=cache_module._compare_native_components(reference,observed,phase="test_only")
    assert proof["verified"] is True and len({row["observed_component_name"] for row in proof["matches"]})==2
