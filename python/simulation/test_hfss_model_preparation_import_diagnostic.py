"""Fake-only support-import transaction; never a finite campaign admission."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_import_diagnostic as diagnostic
from simulation.adapters.hfss_construction import model_preparation_faceted_step as facets
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_inventory as inventory
from simulation.adapters.hfss_construction import data_protocol, units
from simulation.test_hfss_model_preparation_contract import finite
from simulation.test_hfss_model_preparation_inventory import campaign, attempt


class NativeProject:
    def __init__(self, name, path, state): self.name, self.path, self.state, self.closed = name, Path(path), state, False
    def GetName(self):
        if self.closed: raise RuntimeError("GetName after native close")
        return self.name
    def GetPath(self):
        if self.closed: raise RuntimeError("GetPath after native close")
        return str(self.path)


class NativeModeler:
    def __init__(self, app): self.app, self.oeditor, self.model_units = app, self, "mm"
    @property
    def object_names(self): return list(self.app.oproject.state)
    def GetModelUnits(self): return self.model_units
    def GetObjectsInGroup(self, group):
        types = {"Solids": "solid", "Sheets": "sheet", "Lines": "line", "Unclassified": "unclassified"}
        return [name for name, row in self.app.oproject.state.items() if row["type"] == types[group]]
    def GetFaceIDs(self, name): return list(range(1, self.app.oproject.state[name]["faces"] + 1))
    def GetObjectVolume(self, name):
        if self.app.desktop_class.fault == "volume_getter":raise RuntimeError("native volume observation unavailable")
        return 3.0 if name=="small" else 5.0
    def import_3d_cad(self, path, **kwargs):
        desktop = self.app.desktop_class
        desktop.events.append(("import", str(path), kwargs))
        if desktop.fault == "import_false": return False
        self.app.oproject.state.update({"small": {"type": "solid", "faces": 2}, "large": {"type": "solid", "faces": 4}})
        if desktop.fault == "sheet": self.app.oproject.state["small"]["type"] = "sheet"
        if desktop.fault == "initial_faces": self.app.oproject.state["large"]["faces"] = 3
        return True
    def export_3d_model(self, *, file_name, file_path, file_format, assignment_to_export):
        desktop = self.app.desktop_class
        assert file_format == ".step" and set(assignment_to_export) == {"small", "large"}
        desktop.events.append(("export", file_name, str(file_path), list(assignment_to_export)))
        if desktop.fault == "export_false": return False
        path = Path(file_path) / (file_name + file_format)
        path.write_bytes(b"" if desktop.fault == "empty_export" else b"FAKE_NATIVE_EXPORT_NOT_REAL_CAD")
        return True


class NativeApp:
    def __init__(self, desktop, project, *, fresh=False):
        self.desktop_class, self.oproject, self.fresh = desktop, project, fresh
        self.modeler = NativeModeler(self)
        wrong = desktop.fault == "wrong_design" and fresh
        self.odesign = SimpleNamespace(GetName=lambda: "WrongDesign" if wrong else "Model")
        self.oboundary = SimpleNamespace(GetBoundaries=lambda: [], GetExcitations=lambda: [])
        self.oanalysis = SimpleNamespace(GetSetups=lambda: [])
    def save_project(self, path):
        desktop, target = self.desktop_class, Path(path)
        desktop.events.append(("save", str(target)))
        if desktop.fault == "save_false" or desktop.fault == "retained_save_false" and self.fresh: return False
        empty = desktop.fault == "empty_save" or desktop.fault == "retained_empty_save" and self.fresh
        target.write_bytes(b"" if empty else b"FAKE_AEDT_TEST_ARTIFACT_ONLY")
        desktop.saved[str(target.resolve())] = deepcopy(self.oproject.state)
        old = self.oproject.name
        self.oproject.name, self.oproject.path = target.stem, target.parent
        desktop.projects[self.oproject.name] = desktop.projects.pop(old)
        return True
    def analyze_setup(self, *args, **kwargs): raise AssertionError("No Analyze in a support import diagnostic")


class NativeDesktop:
    port, aedt_process_id = 50052, 123
    def __init__(self, root):
        self.odesktop, self.root, self.fault, self.events = self, root, None, []
        self.projects = {"initial": NativeProject("initial", root, {})}
        self.saved, self.close_count, self.open_count = {}, 0, 0
    def GetProjectList(self): return list(self.projects)
    def CloseProject(self, name):
        self.events.append(("close", name))
        self.close_count += 1
        if self.fault == "retained_close" and self.close_count == 2: return
        self.projects.pop(name).closed = True
    def OpenProject(self, path):
        self.events.append(("open", str(path)))
        self.open_count += 1
        if self.fault == "reopen_none": return None
        state = deepcopy(self.saved[str(Path(path).resolve())])
        if self.fault == "reopened_faces" and self.open_count == 1: state["large"]["faces"] = 3
        if self.fault == "retained_faces" and self.open_count == 2: state["large"]["faces"] = 3
        if self.fault == "unexpected_object" and self.open_count == 1: state["unmapped"] = {"type": "solid", "faces": 8}
        project = NativeProject(Path(path).stem, Path(path).parent, state)
        self.projects[project.name] = project
        return project


@pytest.fixture
def support(monkeypatch, request):
    scratch = Path(__file__).parents[2] / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-import-probe-", dir=scratch) as folder:
        root = Path(folder)
        runtime = root / "runtime"
        runtime.mkdir()
        for name in ("source.step", "conversion.json", "facets.jsonl", "schema.json", "source.stl"):
            (runtime / name).write_bytes(b"EXPLICIT_FAKE_SUPPORT_FIXTURE")
        spec = finite(tpu=True)
        spec["model_id"], spec["condition_id"] = "FINITE_BASELINE", "BASELINE"
        spec["guard_instances"][0]["expected_solid_count"] = 2
        spec["guard_instances"][0]["transform_matrix4x4"] = [[-1., 0., 0., 10.], [0., -1., 0., 20.], [0., 0., 1., 30.], [0., 0., 0., 1.]]
        if getattr(request, "param", None) == "tpu": spec["installed_damper_assets"][0]["expected_solid_count"] = 2
        canonical = contract.compile_model_spec(spec, source_path="C:/models/MODEL_SPEC.json")
        asset = canonical["geometry_assets"][-1] if getattr(request, "param", None) == "tpu" else canonical["geometry_assets"][0]
        descriptor = {"kind": "faceted_step_source_probe", "asset_id": asset["asset_id"], "step_path": "source.step",
                      "conversion_receipt_path": "conversion.json", "facet_evidence_path": "facets.jsonl", "schema_receipt_path": "schema.json"}
        desktop = NativeDesktop(root)
        app = NativeApp(desktop, desktop.projects["initial"])
        observed_views, apps = [], []
        proof = {"static_derivative_validated": True, "support_diagnostic_only": True,
                 "expected_native_topology_counts": {"face_count": 6, "solid_count": 2, "edge_count": 9, "vertex_count": 7}}
        def validate(original, step, **kwargs):
            assert Path(original) == runtime / "source.stl" and Path(step) == runtime / "source.step"
            assert kwargs["source_authority_path"] == asset["path"]
            if desktop.fault == "static_validation": raise ValueError("static derivative not exact")
            desktop.events.append(("static_validate",))
            return deepcopy(proof)
        def prepare(hfss, view, *, native_importer, **kwargs):
            assert hfss is app and view is not canonical
            assert len(view["geometry_assets"]) == 1 and view["geometry_assets"][0] == asset
            assert view["control_geometry"] == [] and set(view["materials"]) == {asset["material_role"], "air"}
            observed_views.append(deepcopy(view))
            options = {"healing": False, "reduce_stl": False, "merge_planar_faces": False, "input_file_unit": "mm"}
            if desktop.fault == "wrong_import_policy": options["merge_planar_faces"] = True
            original = runtime / ("wrong.stl" if desktop.fault == "wrong_callback_source" else "source.stl")
            result = native_importer(hfss, {"id": asset["asset_id"]}, original, options)
            assert result["assignment"] == ["small", "large"]
            assert result["native_full_facet_equivalence_verified"] is False
            return {"asset_mapping": {"assets": [{"asset_id": asset["asset_id"], "object_names": result["assignment"]}]}}
        def readback(hfss, view, mapping, **kwargs):
            assert hfss.fresh and hfss is not app and view["geometry_assets"][0] == asset
            names = mapping["assets"][0]["object_names"]
            desktop.events.append(("geometry_readback", id(hfss)))
            rows = [{"object_name": name, "face_count": len(hfss.modeler.GetFaceIDs(name))} for name in names]
            return {"accepted": True, "assets": [{"asset_id": asset["asset_id"], "objects": rows}],
                    "unmapped_native_objects": sorted(set(hfss.modeler.object_names) - set(names))}
        def factory(**kwargs):
            desktop.events.append(("bind", kwargs))
            fresh = NativeApp(desktop, desktop.projects[kwargs["project"]], fresh=True)
            apps.append(fresh)
            return fresh
        monkeypatch.setattr(facets, "validate_faceted_derivative", validate)
        monkeypatch.setattr(geometry, "prepare_geometry", prepare)
        monkeypatch.setattr(geometry, "readback_geometry", readback)
        monkeypatch.setattr(units, "set_native_length_unit", lambda modeler, length: {"native_length_unit": length})
        yield SimpleNamespace(root=root, runtime=runtime, canonical=canonical, asset=asset, descriptor=descriptor,
                              desktop=desktop, app=app, factory=factory, views=observed_views, apps=apps)


def run(state, *, delivery=True):
    return diagnostic.prepare_import_diagnostic(state.app, state.canonical, state.root / "model.aedt",
        descriptor=state.descriptor, runtime=state.runtime, desktop=state.desktop, hfss_factory=state.factory,
        backend=object(), asset_paths={state.asset["path"]: str(state.runtime / "source.stl")},
        delivery_path=state.root / "retained" / "model.aedt" if delivery else None)


def test_support_import_retains_source_role_transform_all_bodies_and_never_admits_full_parent(support):
    state = support
    original = deepcopy(state.canonical)
    report = run(state)
    assert state.canonical == original and len(state.canonical["geometry_assets"]) == 9
    assert report["case_id"] == "DIAG_FACETED_FINITE_BASELINE_" + state.asset["asset_id"]
    assert report["source_case_id"] == "FINITE_BASELINE" and report["diagnostic_only"] is True
    assert report["excluded_from_campaign_project_index"] is True and report["accepted"] is True
    assert report["native_import_admitted_for_campaign"] is False and report["native_full_facet_equivalence_verified"] is False
    assert report["full_contract_verified"] is False and report["qualified"] is False and not any(report["authorizations"].values())
    assert report["native_derivative_import"]["native_face_count"] == 6
    assert report["native_derivative_import"]["assignment"] == ["small", "large"]
    assert report["native_reopened"] is True and report["retained_native_reopen_verified"] is True
    assert report["native_export_retained_reopen"]["all_imported_objects"] == ["small", "large"]
    assert report["native_export_retained_reopen"]["source_asset_transform"] == state.asset["transform_matrix4x4"]
    assert len([e for e in state.desktop.events if e[0] == "export"]) == 3
    assert len([e for e in state.desktop.events if e[0] == "geometry_readback"]) == 2
    assert state.desktop.GetProjectList() == [] and report["analyze_calls"] == 0 and report["solved"] is False


@pytest.mark.parametrize("support", ["tpu"], indirect=True)
def test_support_probe_retains_pending_tpu_identity_and_installed_identity_transform(support):
    state = support
    original = deepcopy(state.canonical)
    report = run(state)
    view = state.views[0]
    assert view["geometry_assets"][0]["material_role"] == "tpu"
    assert view["geometry_assets"][0]["model"] is False
    assert view["geometry_assets"][0]["transform_matrix4x4"] == contract.IDENTITY
    assert set(view["materials"]) == {"tpu", "air"} and view["materials"]["tpu"]["eps_r_real"] is None
    assert state.canonical == original and report["native_import_admitted_for_campaign"] is False


@pytest.mark.parametrize("fault", ["static_validation", "wrong_callback_source", "wrong_import_policy", "import_false",
    "sheet", "initial_faces", "reopened_faces", "retained_faces", "unexpected_object", "save_false", "empty_save",
    "retained_save_false", "retained_empty_save", "reopen_none", "wrong_design", "retained_close", "export_false", "empty_export"])
def test_invalid_support_import_never_becomes_native_campaign_admission(support, fault):
    state = support
    state.desktop.fault = fault
    with pytest.raises(Exception) as caught:
        run(state)
    receipt = getattr(caught.value, "preparation_receipt", None)
    if receipt is not None:
        assert receipt["accepted"] is False and receipt["native_import_admitted_for_campaign"] is False
        assert receipt["native_full_facet_equivalence_verified"] is False
    if fault in {"static_validation", "wrong_callback_source", "wrong_import_policy"}:
        assert not any(e[0] == "import" for e in state.desktop.events)


def test_existing_native_target_is_rejected_before_any_native_import_or_export(support):
    state = support
    target = state.root / "model.aedt"
    target.write_bytes(b"PRESERVE_EXISTING_NATIVE_PROJECT")
    with pytest.raises(Exception): run(state)
    assert target.read_bytes() == b"PRESERVE_EXISTING_NATIVE_PROJECT"
    assert not any(e[0] in {"import", "export", "save"} for e in state.desktop.events)


@pytest.mark.parametrize("fault",["sheet","initial_faces"])
def test_rejected_translator_output_retains_actual_types_counts_volumes_and_failed_artifacts(support,fault):
    state=support;state.desktop.fault=fault
    with pytest.raises(RuntimeError) as caught:run(state)
    receipt=caught.value.preparation_receipt;observation=receipt["native_derivative_import_observation"]
    assert receipt["accepted"] is False and receipt["native_saved"] is False
    assert observation["native_inventory_before"]=={}
    assert observation["native_inventory_after"]=={"small":"sheet" if fault=="sheet" else "solid","large":"solid"}
    assert observation["native_face_count"]==(6 if fault=="sheet" else 5)
    assert {row["name"]:row["native_volume_return"] for row in observation["native_bodies"]}=={"small":"3.0","large":"5.0"}
    assert observation["source_coordinate_frame"] is True and observation["installed_transform_applied"] is False
    assert observation["admitted"] is False
    assert receipt["partial_native_saved"] is True and receipt["partial_native_reopen_verified"] is False
    failed=receipt["failed_native_geometry_export"]
    assert failed["exported"] is True and Path(failed["path"]).is_file()
    assert failed["admitted"] is False and failed["full_facet_comparison_performed"] is False


def test_failed_evidence_export_cannot_mask_original_facet_rejection(support,monkeypatch):
    state=support;state.desktop.fault="initial_faces"
    monkeypatch.setattr(state.app.modeler,"export_3d_model",lambda **kwargs:False)
    with pytest.raises(RuntimeError,match="complete original triangular-face count") as caught:run(state)
    receipt=caught.value.preparation_receipt
    assert receipt["native_derivative_import_observation"]["native_face_count"]==5
    assert receipt["partial_native_saved"] is True
    assert "could not export" in receipt["failure_geometry_export_error"]


def test_volume_observation_error_is_retained_without_becoming_an_acceptance_gate(support):
    state=support;state.desktop.fault="volume_getter"
    receipt=run(state)
    assert receipt["accepted"] is True
    assert all(row["volume_error"]=="native volume observation unavailable"
               for row in receipt["native_derivative_import_observation"]["native_bodies"])


def conditioned(support,monkeypatch,*,fault=None,extent=False):
    s=support;s.descriptor["construction_scale_power"]=8
    if extent:s.descriptor.pop("construction_scale_power");s.descriptor["native_model_extent"]=100
    vertices={1:[0.,0.,0.],2:[1.,0.,0.],3:[0.,1.,0.],101:[2.,0.,0.],102:[3.,0.,0.],103:[2.,1.,0.],104:[2.,0.,1.]}
    edge_vertices={1:[1,2],2:[2,3],3:[3,1],101:[101,102],102:[102,103],103:[103,101],104:[101,104],105:[102,104],106:[103,104]}
    face_vertices={1:[1,2,3],2:[3,2,1],101:[101,102,103],102:[101,104,102],103:[102,104,103],104:[103,104,101]}
    face_edges={1:[1,2,3],2:[3,2,1],101:[101,102,103],102:[104,105,101],103:[105,106,102],104:[106,104,103]}
    s.desktop.native_scale=1. if extent else 256.;s.desktop.native_wcs="Local";s.desktop.placed=False
    s.desktop.native_extent=10000
    old_validate=facets.validate_faceted_derivative;old_prepare=geometry.prepare_geometry
    def validate(*args,**kwargs):
        if not extent:assert kwargs.pop("construction_scale_power")==8
        else:assert "construction_scale_power" not in kwargs
        proof=old_validate(*args,**kwargs)
        proof.update(construction_scale_power=8,source_to_construction_scale=256,construction_to_source_scale=0.00390625,
            required_native_model_extent=10000,
            source_components=[{"bounds_mm":[[0.,0.,0.],[1.,1.,0.]],"volume_mm3":3.},
                               {"bounds_mm":[[2.,0.,0.],[3.,1.,1.]],"volume_mm3":5.}])
        return proof
    def prepare(*args,**kwargs):
        result=old_prepare(*args,**kwargs);s.desktop.placed=True
        return result
    def position(identity):
        if fault=="coordinate_error" and identity==1:raise RuntimeError("native direct coordinate getter failed")
        p=[value*s.desktop.native_scale for value in vertices[int(identity)]]
        if s.desktop.placed:
            matrix=s.asset["transform_matrix4x4"]
            p=[sum(matrix[i][j]*p[j] for j in range(3))+matrix[i][3] for i in range(3)]
        return p
    def get_faces(self,name):
        count=self.app.oproject.state[name]["faces"]
        return list(range(1,count+1)) if name=="small" else list(range(101,101+count))
    def set_cs(self,name):s.desktop.events.append(("set_wcs",name));s.desktop.native_wcs=name;return True
    def scale(self,names,*,x,y,z):
        assert names==["small","large"] and x==y==z==0.00390625
        assert s.desktop.native_wcs=="Global"
        s.desktop.events.append(("inverse_scale",x,y,z))
        if fault=="scale_false":return False
        if fault!="scale_no_effect":s.desktop.native_scale*=x
        if fault=="scale_topology":self.app.oproject.state["large"]["faces"]-=1
        return True
    monkeypatch.setattr(facets,"validate_faceted_derivative",validate);monkeypatch.setattr(geometry,"prepare_geometry",prepare)
    from simulation.adapters.hfss_construction import model_preparation_saved_attributes as saved
    monkeypatch.setattr(saved,"saved_attribute_context",lambda app,path:{"design_name":"Model","design":{
        "name":"HFSSModel","values":{"Name":"Model"},"children":[{"name":"ModelSetup","values":{},"children":[{
            "name":"GeometryCore","values":{"Units":"mm","ModelExtents":s.desktop.native_extent if extent else
                100 if fault=="wrong_extent" else 10000},"children":[]}]}]}})
    if extent:
        original_setattr=NativeModeler.__setattr__
        def setattr_modeler(self,name,value):
            if name=="model_units" and name in self.__dict__:
                s.desktop.events.append(("standard_same_mm_setter",value))
                if fault=="units_reset":s.desktop.native_extent=10000
            original_setattr(self,name,value)
        def set_units(self,args):
            assert args==["NAME:Units Parameter","Units:=","mm","Rescale:=",False,"Max Model Extent:=",100]
            s.desktop.events.append(("explicit_extent_parameter",100))
            if fault!="extent_ignored":s.desktop.native_extent=100
        monkeypatch.setattr(NativeModeler,"__setattr__",setattr_modeler)
        monkeypatch.setattr(NativeModeler,"SetModelUnits",set_units,raising=False)
    monkeypatch.setattr(NativeModeler,"GetFaceIDs",get_faces)
    monkeypatch.setattr(NativeModeler,"GetObjectIDByName",lambda self,name:1 if name=="small" else 2,raising=False)
    monkeypatch.setattr(NativeModeler,"GetVertexIDsFromObject",lambda self,name:[1,2,3] if name=="small" else [101,102,103,104],raising=False)
    monkeypatch.setattr(NativeModeler,"GetEdgeIDsFromObject",lambda self,name:[1,2,3] if name=="small" else list(range(101,107)),raising=False)
    monkeypatch.setattr(NativeModeler,"GetVertexPosition",lambda self,identity:position(identity),raising=False)
    monkeypatch.setattr(NativeModeler,"GetVertexIDsFromEdge",lambda self,identity:edge_vertices[identity],raising=False)
    monkeypatch.setattr(NativeModeler,"GetVertexIDsFromFace",lambda self,identity:face_vertices[identity],raising=False)
    monkeypatch.setattr(NativeModeler,"GetEdgeIDsFromFace",lambda self,identity:face_edges[identity],raising=False)
    monkeypatch.setattr(NativeModeler,"GetEdgePositionAtNormalizedParameter",lambda self,identity,t:
        [position(edge_vertices[identity][0])[i]*(1-t)+position(edge_vertices[identity][1])[i]*t for i in range(3)],raising=False)
    monkeypatch.setattr(NativeModeler,"GetActiveCoordinateSystem",lambda self:"Wrong" if fault=="wrong_wcs" else s.desktop.native_wcs,raising=False)
    monkeypatch.setattr(NativeModeler,"set_working_coordinate_system",set_cs,raising=False)
    monkeypatch.setattr(NativeModeler,"scale",scale,raising=False)
    monkeypatch.setattr(NativeModeler,"GetObjectVolume",lambda self,name:(3. if name=="small" else 5.)*s.desktop.native_scale**3)
    return s


def test_power8_conditioning_captures_every_native_entity_and_inverts_before_original_placement(support,monkeypatch):
    s=conditioned(support,monkeypatch);original=deepcopy(s.canonical)
    report=run(s)
    assert s.canonical==original and report["accepted"] is True
    assert report["native_inverse_scale_call_count"]==1 and report["native_inverse_scale_wcs"]=="Global"
    assert report["native_inverse_scale_bounds_mm"]==[[0.,0.,0.],[3.,1.,1.]]
    assert report["native_inverse_scale_volume_mm3"]==8.
    assert report["canonical_transform_applied_by_conditioner"] is False
    assert len([row for row in s.desktop.events if row[0]=="inverse_scale"])==1
    captures=report["direct_native_coordinate_captures"]
    assert set(captures)=={"before-inverse","after-inverse","after-reopen","retained-reopen"}
    for label,capture in captures.items():
        rows=[json.loads(line) for line in Path(capture["path"]).read_text().splitlines()]
        assert capture["complete"] is True and capture["sampled"] is False
        assert [capture[k] for k in ("vertex_count","edge_count","face_count","body_count")]==[7,9,6,2]
        assert sum(row["record"]=="vertex" for row in rows)==7
        assert sum(row["record"]=="edge" for row in rows)==9
        assert sum(row["record"]=="face" for row in rows)==6
        assert rows[-1]["record"]=="completion"
        assert capture["oriented_facet_equivalence_verified"] is False
    assert captures["before-inverse"]["vertex_bounds_mm"]==[[0.,0.,0.],[768.,256.,256.]]
    assert captures["after-inverse"]["vertex_bounds_mm"]==[[0.,0.,0.],[3.,1.,1.]]
    assert report["native_full_facet_equivalence_verified"] is False


@pytest.mark.parametrize("fault",["wrong_extent","wrong_wcs","coordinate_error","scale_false","scale_no_effect","scale_topology"])
def test_conditioning_rejects_unobserved_or_incomplete_inverse_geometry(support,monkeypatch,fault):
    s=conditioned(support,monkeypatch,fault=fault)
    with pytest.raises(RuntimeError) as caught:run(s)
    report=caught.value.preparation_receipt
    assert report["accepted"] is False and report["native_full_facet_equivalence_verified"] is False
    assert report["native_saved"] is False and report["native_reopened"] is False
    assert report["failure_conditioning_state"]
    if fault=="coordinate_error":
        capture=report["direct_native_coordinate_captures"]["before-inverse"]
        assert capture["complete"] is False and "getter failed" in capture["error"]


@pytest.mark.parametrize("fault",[None,"units_reset"])
def test_native_extent100_is_saved_observed_reapplied_after_units_and_read_only_verified_at_fresh_c_j(support,monkeypatch,fault):
    s=conditioned(support,monkeypatch,fault=fault,extent=True);before=deepcopy(s.canonical)
    report=run(s)
    assert report["accepted"] and s.canonical==before and report["construction_scale_power"]==0
    assert report["native_inverse_scale_call_count"]==0
    assert not any(event[0]=="inverse_scale" for event in s.desktop.events)
    observations=report["native_extent_observations"]
    assert observations["extent-after-exploratory-parameter"]["model_extent"]==100
    assert observations["extent-after-standard-same-mm-setter"]["model_extent"]==(10000 if fault else 100)
    assert observations["extent-before-import-after-unit-setters"]["model_extent"]==100
    assert observations["extent-fresh-working-reopen"]["model_extent"]==100
    assert observations["extent-fresh-retained-reopen"]["model_extent"]==100
    assert report["standard_same_mm_setter_preserved_extent100"] is (fault is None)
    assert len(report["native_extent_parameter_invocations"])==2
    assert set(report["direct_native_coordinate_captures"])=={"post-import-source-identity","after-reopen","retained-reopen"}
    assert all(row["complete"] and not row["sampled"] for row in report["direct_native_coordinate_captures"].values())
    assert report["native_full_facet_equivalence_verified"] is False


def test_ignored_extent_parameter_stops_empty_capability_probe_before_any_geometry(support,monkeypatch):
    s=conditioned(support,monkeypatch,fault="extent_ignored",extent=True)
    with pytest.raises(RuntimeError,match="not verified/preserved") as caught:run(s)
    report=caught.value.preparation_receipt
    assert report["native_extent_observations"]["extent-after-exploratory-parameter"]["model_extent"]==10000
    assert report["native_extent_parameter_invoked"]["observed_success"] is False
    assert report["native_created"] is False and report["native_saved"] is False
    assert not any(event[0] in ("import","inverse_scale","export") for event in s.desktop.events)


def test_existing_native_export_is_never_overwritten(support):
    state = support
    path = state.root / "native-geometry-exports" / "before-save.step"
    path.parent.mkdir()
    path.write_bytes(b"PRESERVE_EXISTING_NATIVE_EXPORT")
    with pytest.raises(Exception): run(state)
    assert path.read_bytes() == b"PRESERVE_EXISTING_NATIVE_EXPORT"


def test_support_import_requires_an_empty_design(support):
    state = support
    state.app.oproject.state["preexisting"] = {"type": "solid", "faces": 4}
    with pytest.raises(Exception): run(state)
    assert not any(e[0] == "import" for e in state.desktop.events)


@pytest.mark.parametrize("flag", ["diagnostic_only", "excluded_from_campaign_project_index", "config_descriptor"])
def test_support_attempt_cannot_mark_its_parent_physical_condition_as_attempted(campaign, flag):
    root, report, _ = attempt(campaign, models=("FINITE_BASELINE",))
    if flag == "config_descriptor":
        path = root / "runtime" / "prep-config.yaml"
        config = data_protocol.loads(path.read_bytes())
        config["native_diagnostic"] = {"kind": "faceted_step_source_probe"}
        path.write_text(data_protocol.dumps(config), encoding="utf-8")
    else:
        report[flag] = True
        (root / "prep-report.yaml").write_text(data_protocol.dumps(report), encoding="utf-8")
    result = inventory.build_inventory(campaign.canonical_root, [root], created_at="2026-11-01T12:34:56.789+00:00")
    parent = next(row for row in result["cases"] if row["model_id"] == "FINITE_BASELINE")
    assert parent["status"] == "unattempted" and parent["attempt_history"] == []
    assert result["native_preparation_complete_count"] == result["native_readback_verified_count"] == 0


def staging_fixture(state):
    source = state.root / "stage-source.stl"
    source.write_bytes(b"INERT_SOURCE_BYTES_NO_NATIVE_IMPORT")
    spec = finite()
    for asset in spec["guard_instances"]: asset["asset_path"] = str(source)
    model = contract.compile_model_spec(spec, source_path=str(state.root / "MODEL_SPEC.json"))
    retained = state.root / "canonical-package"
    path = retained / "canonical" / (model["model_id"] + ".json")
    path.parent.mkdir(parents=True)
    path.write_bytes(cli._json_bytes(model))
    index = retained / "CANONICAL_INDEX.json"
    index.write_text("{}\n", encoding="utf-8")
    compilation = {"canonical": [model], "output": str(retained), "index_path": str(index)}
    modules = state.root / "inert-modules"
    modules.mkdir()
    for name in cli.MODULE_NAMES: (modules / name).write_text('"""Inert staged support fixture."""\n', encoding="utf-8")
    descriptor = {"kind": "faceted_step_source_probe", "asset_id": model["geometry_assets"][0]["asset_id"],
                  "step_path": str(state.runtime / "source.step"), "conversion_receipt_path": str(state.runtime / "conversion.json"),
                  "facet_evidence_path": str(state.runtime / "facets.jsonl"), "schema_receipt_path": str(state.runtime / "schema.json")}
    return compilation, modules, descriptor, path


def test_support_descriptor_is_bound_into_existing_worker_without_rewriting_parent_or_launching(support):
    state = support
    compilation, modules, descriptor, canonical_path = staging_fixture(state)
    original_bytes, original = canonical_path.read_bytes(), deepcopy(compilation["canonical"])
    root = state.root / "staging-run"
    receipt = cli.stage_snapshot(compilation, root, module_directory=modules,
                                 helper_source='"""Inert active-adapter fixture."""\n', native_diagnostic=descriptor)
    config = data_protocol.loads((root / "runtime" / "prep-config.yaml").read_bytes())
    assert receipt["native_launched"] is False and receipt["analyze_calls"] == 0
    assert compilation["canonical"] == original and canonical_path.read_bytes() == original_bytes
    row = config["cases"][0]
    assert row["model_id"] == original[0]["model_id"] and "DIAG_FACETED_" in row["retained_project_path"]
    assert len(json.loads((root / "runtime" / row["canonical_path"]).read_text())["geometry_assets"]) == 8
    assert (root / "runtime" / row["canonical_path"]).read_bytes() == original_bytes
    assert config["solve_requested"] is False and config["analyze_calls_required"] == 0
    bound = data_protocol.loads((root / "runtime" / "input-manifest.yaml").read_bytes())["files"]
    for key in ("step_path", "conversion_receipt_path", "facet_evidence_path", "schema_receipt_path"):
        relative = config["native_diagnostic"][key]
        assert relative in bound and (root / "runtime" / relative).read_bytes() == Path(descriptor[key]).read_bytes()
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("invalid", ["kind", "missing_asset", "non_stl_asset", "multiple_parent_cases"])
def test_support_stage_refuses_ambiguous_or_unsupported_scope_before_creating_run(support, invalid):
    state = support
    compilation, modules, descriptor, _ = staging_fixture(state)
    if invalid == "kind": descriptor["kind"] = "whole_campaign_replacement"
    elif invalid == "missing_asset": descriptor["asset_id"] = "DOES_NOT_EXIST"
    elif invalid == "non_stl_asset": compilation["canonical"][0]["geometry_assets"][0]["format"] = "step"
    else: compilation["canonical"].append(deepcopy(compilation["canonical"][0]))
    target = state.root / "invalid-stage"
    with pytest.raises(ValueError):
        cli.stage_snapshot(compilation, target, module_directory=modules,
                           helper_source='"""Inert fixture."""\n', native_diagnostic=descriptor)
    assert not target.exists()


def test_conditioned_descriptor_and_explicit_native_probe_are_bound_without_modifying_canonical(support):
    s=support;compilation,modules,descriptor,path=staging_fixture(s)
    descriptor["construction_scale_power"]=8;before=path.read_bytes();root=s.root/"conditioned-stage"
    cli.stage_snapshot(compilation,root,module_directory=modules,helper_source='"""Inert fixture."""\n',
        native_diagnostic=descriptor,component_probe_strategy="native_duplicate_translate",timeout_seconds=7200)
    config=data_protocol.loads((root/"runtime/prep-config.yaml").read_bytes())
    assert config["native_diagnostic"]["construction_scale_power"]==8
    assert config["component_probe_strategy"]=="native_duplicate_translate" and config["timeout_seconds"]==7200
    assert path.read_bytes()==before
    assert (root/"runtime"/config["cases"][0]["canonical_path"]).read_bytes()==before
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("fault",["zero","bool","float","other","extra_raw_tolerance","nonmodel","tpu","unconditioned_native"])
def test_conditioned_staging_refuses_unbound_scale_and_unsupported_scope_before_writes(support,fault):
    s=support;compilation,modules,descriptor,path=staging_fixture(s)
    descriptor["construction_scale_power"]=8
    if fault in ("zero","bool","float","other"):
        descriptor["construction_scale_power"]={"zero":0,"bool":True,"float":10.,"other":9}[fault]
    elif fault=="extra_raw_tolerance":descriptor["point_coincidence_tolerance"]=1e-9
    elif fault=="nonmodel":compilation["canonical"][0]["geometry_assets"][0]["model"]=False
    elif fault=="tpu":compilation["canonical"][0]["geometry_assets"][0]["material_role"]="tpu"
    elif fault=="unconditioned_native":descriptor.pop("construction_scale_power")
    root=s.root/"invalid-conditioned-stage"
    with pytest.raises(ValueError):
        cli.stage_snapshot(compilation,root,module_directory=modules,helper_source='"""Inert fixture."""\n',
            native_diagnostic=descriptor,component_probe_strategy="native_duplicate_translate")
    assert not root.exists()


def test_extent100_descriptor_is_frozen_as_unscaled_clipboard_support_only(support):
    s=support;compilation,modules,descriptor,path=staging_fixture(s)
    descriptor["native_model_extent"]=100;before=path.read_bytes();root=s.root/"extent-stage"
    cli.stage_snapshot(compilation,root,module_directory=modules,helper_source='"""Inert fixture."""\n',
        native_diagnostic=descriptor,component_probe_strategy="clipboard_clone",timeout_seconds=7200)
    config=data_protocol.loads((root/"runtime/prep-config.yaml").read_bytes())
    assert config["native_diagnostic"]["native_model_extent"]==100
    assert "construction_scale_power" not in config["native_diagnostic"]
    assert config["component_probe_strategy"]=="clipboard_clone"
    assert path.read_bytes()==before and not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("fault",["float","bool","other","mixed_scale","native_duplicate"])
def test_extent_stage_refuses_unverified_types_mixed_conditioning_and_unbounded_probe(support,fault):
    s=support;compilation,modules,descriptor,path=staging_fixture(s);descriptor["native_model_extent"]=100
    if fault in ("float","bool","other"):descriptor["native_model_extent"]={"float":100.,"bool":True,"other":10000}[fault]
    if fault=="mixed_scale":descriptor["construction_scale_power"]=8
    root=s.root/"invalid-extent-stage"
    with pytest.raises(ValueError):
        cli.stage_snapshot(compilation,root,module_directory=modules,helper_source='"""Inert fixture."""\n',
            native_diagnostic=descriptor,component_probe_strategy="native_duplicate_translate" if fault=="native_duplicate" else "clipboard_clone")
    assert not root.exists()
