"""Generic prepare facade lifecycle against independent fake native projects."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
from simulation.adapters.hfss_construction import project_preparation as prep


class Native:
    objectID = 41
    def __Invoke__(self, name, arguments):
        return arguments[0]()
    def call(self, name, operation):
        return self.__Invoke__(name, [operation])


class Editor(Native):
    def __init__(self):
        self.material = '"external_dielectric"'
        self.model = True
        self.bounds = [0, 0, 0, 4, 3, 2]
    def GetModelUnits(self): return "mm"
    def GetModelBoundingBox(self): return list(self.bounds)
    def GetObjectsInGroup(self, group): return ["external_body"] if group == "Solids" else []
    def GetObjectBoundingBox(self, name): return list(self.bounds)
    def GetProperties(self, tab, name): return ["Material", "Solve Inside", "Model"]
    def GetPropertyValue(self, tab, name, prop):
        return {"Material": self.material, "Solve Inside": True, "Model": self.model}[prop]
    def GetObjectIDByName(self, name): return 83


class Design(Native):
    def __init__(self):
        self.editor = Editor()
        self.setup_names = ["ExternalRF"]
        self.excitations = ["external_wave", "Plane Incident Wave"]
    def GetName(self): return "1;Model"
    def GetDesignType(self): return "HFSS"
    def GetSolutionType(self): return "HFSS Modal Network"
    def GetVariables(self): return []
    def SetActiveEditor(self, name): return self.editor
    def GetModule(self, name): return self
    def GetBoundaries(self): return ["outer", "Radiation"]
    def GetExcitations(self): return list(self.excitations)
    def GetSetups(self): return list(self.setup_names)
    def GetSweeps(self, setup): return ["ExternalBand"]
    def GetOperationNames(self, kind): return []


class Project(Native):
    def __init__(self, path):
        self.path = Path(path)
        self.design = Design()
        self.permittivity = "3.7"
    def GetName(self): return self.path.stem
    def GetPath(self): return str(self.path.parent)
    def GetVariables(self): return []
    def GetDesigns(self): return [self.design]
    def GetDefinitionManager(self): return self
    def GetManager(self, name): return self
    def GetData(self, name): return ["NAME:" + name, "permittivity:=", self.permittivity]


class Desktop(Native):
    aedt_process_id = 500
    port = 51000
    def __init__(self):
        self.odesktop = self
        self.projects = {"foreign": object()}
        self.saved = {}
        self.events = []
        self.drift = None
        self.close_failure = False
        self.open_failure = False
        self.wrappers = []
    def GetProjectList(self): return list(self.projects)
    def CloseProject(self, name):
        def close():
            self.events.append(("close", name))
            if not self.close_failure:
                del self.projects[name]
        return self.call("CloseProject", close)
    def OpenProject(self, path):
        def open_project():
            self.events.append(("open", path))
            if self.open_failure:
                return None
            project = deepcopy(self.saved[path])
            if self.drift:
                self.drift(project)
            self.projects[project.GetName()] = project
            return project
        return self.call("OpenProject", open_project)
    def factory(self, **kwargs):
        assert kwargs["new_desktop"] is False and kwargs["close_on_exit"] is False
        assert kwargs["version"] == "2024.2" and kwargs["aedt_process_id"] == self.aedt_process_id
        selected = kwargs["project"]
        if selected not in self.projects:
            project = Project(selected)
            self.projects[project.GetName()] = project
        else:
            project = self.projects[selected]
        app = SimpleNamespace(oproject=project, desktop_class=self)
        self.wrappers.append(app)
        return app


@pytest.fixture
def source():
    path = Path(__file__).resolve().parents[2] / "src/agents/ir/fixtures/object_patch.simir.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["metadata"]["id"] = "independent-project-2.45GHz"
    data["metadata"]["assumption_ledger"] = {"contact": "pending", "material_rf": "pending"}
    data["studies"][0]["frequency"] = {"value": 2.45, "unit": "GHz"}
    return data


@pytest.fixture
def environment(monkeypatch, tmp_path):
    desktop = Desktop()
    owner = {"pid": 500, "creation_time": 6, "executable": "v242", "port": 51000}
    monkeypatch.setattr(prep, "_owned_session", lambda actual, lease: deepcopy(owner))
    monkeypatch.setattr(prep, "_wrapper_class", lambda: Native)
    seen = []
    def build(app, source, inputs, output, progress=None, backend=None):
        seen.append(deepcopy(source))
        progress("generic_builder")
        desktop.call("Save", lambda: output.write_text("native fake project fixture"))
        desktop.saved[str(output)] = deepcopy(app.oproject)
        return {"accepted": True, "material_definitions": {"dielectric": {"native_name": "external_dielectric"}},
                "native_mesh_readback": {"operations": []}, "literal_material_assignments": [], "geometry_readback": []}
    monkeypatch.setattr(prep.workflow, "build_one", build)
    def run(data, **options):
        return HfssPyaedtAdapter().prepare_project(data, tmp_path / "prepared.aedt", input_dir=tmp_path,
            desktop=desktop, hfss_factory=desktop.factory, owned_session=owner, **options)
    return desktop, seen, run


def test_external_project_generic_frequency_preserves_input_and_fresh_reopens(environment, source):
    desktop, seen, run = environment
    original = deepcopy(source)
    phases = []
    receipt = run(source, progress=phases.append)
    assert seen == [original] and source == original
    assert receipt["accepted"] is True and receipt["status"] == "prepared_saved_reopened"
    assert receipt["source_assumptions"] == original["metadata"]["assumption_ledger"]
    assert all(receipt[key] is True for key in ("created", "saved", "reopened", "native_persistence_verified", "project_closed"))
    assert all(receipt[key] is False for key in ("solve_requested", "solve_authorized", "solved", "converged", "scientifically_qualified"))
    assert desktop.wrappers[0] is not desktop.wrappers[1]
    assert desktop.wrappers[0].oproject is not desktop.wrappers[1].oproject
    assert [event[0] for event in desktop.events] == ["close", "open", "close"]
    assert desktop.GetProjectList() == ["foreign"]
    assert receipt["native_call_trace"]["native_method_counts"] == {"CloseProject": 2, "OpenProject": 1, "Save": 1}
    assert receipt["analyze_calls"] == 0 and "generic_builder" in phases


@pytest.mark.parametrize("drift", [
    lambda p: setattr(p, "permittivity", "9.9"),
    lambda p: setattr(p.design.editor, "material", '"another_material"'),
    lambda p: setattr(p.design.editor, "bounds", [0, 0, 0, 9, 9, 9]),
    lambda p: setattr(p.design.editor, "model", False),
    lambda p: setattr(p.design, "excitations", ["wrong_source", "Plane Incident Wave"]),
    lambda p: setattr(p.design, "setup_names", ["different_study"]),
])
def test_independent_native_drift_refuses_prepared_status_and_closes_only_owned(environment, source, drift):
    desktop, _, run = environment
    desktop.drift = drift
    with pytest.raises(prep.ProjectPreparationFailure, match="changed across fresh reopen") as caught:
        run(source)
    assert caught.value.receipt["native_persistence_verified"] is False
    assert caught.value.receipt["project_closed"] is True
    assert desktop.GetProjectList() == ["foreign"]


def test_native_analysis_is_blocked_before_dispatch_and_partial_project_closed(environment, source, monkeypatch):
    desktop, _, run = environment
    dispatched = []
    def build(*args, **kwargs):
        desktop.call("AnalyzeAll", lambda: dispatched.append(True))
    monkeypatch.setattr(prep.workflow, "build_one", build)
    with pytest.raises(prep.ProjectPreparationFailure, match="forbidden") as caught:
        run(source)
    assert dispatched == [] and desktop.GetProjectList() == ["foreign"]
    assert caught.value.receipt["native_call_trace"]["blocked_analysis_attempts"][0]["method"] == "AnalyzeAll"


def test_enclosing_native_trace_is_preserved(environment, source):
    import io
    desktop, _, run = environment
    trace = prep.NativeCallTrace(io.StringIO())
    original = Native.__Invoke__
    with trace.installed(Native):
        parent_fence = Native.__Invoke__
        assert run(source)["accepted"] is True
        assert Native.__Invoke__ is parent_fence
    assert Native.__Invoke__ is original
    assert trace.summary()["native_method_counts"]["Save"] == 1


def test_native_close_failure_is_a_failed_transaction(environment, source):
    desktop, _, run = environment
    desktop.close_failure = True
    with pytest.raises(prep.ProjectPreparationFailure, match="remained open") as caught:
        run(source)
    assert caught.value.receipt["accepted"] is False
    assert "cleanup_error" in caught.value.receipt
    assert "foreign" in desktop.projects


def test_reopen_failure_does_not_claim_fresh_native_verification(environment, source):
    desktop, _, run = environment
    desktop.open_failure = True
    with pytest.raises(prep.ProjectPreparationFailure, match="fresh reopen failed") as caught:
        run(source)
    assert caught.value.receipt["saved"] is True
    assert caught.value.receipt["reopened"] is False
    assert desktop.GetProjectList() == ["foreign"]


def test_loaded_name_is_not_closed_or_overwritten(environment, source):
    desktop, seen, run = environment
    desktop.projects["prepared"] = object()
    with pytest.raises(RuntimeError, match="already loaded"):
        run(source)
    assert seen == [] and desktop.events == []


def test_unsupported_input_refuses_before_native_creation(environment, source):
    desktop, seen, run = environment
    source["nodes"][0]["geometry"]["kind"] = "unsupported_external_geometry"
    with pytest.raises(RuntimeError, match="incompatible"):
        run(source)
    assert seen == [] and desktop.wrappers == []


def test_existing_project_is_never_overwritten(environment, source, tmp_path):
    desktop, _, run = environment
    target = tmp_path / "prepared.aedt"
    target.write_text("keep external native project")
    with pytest.raises(RuntimeError, match="new absolute"):
        run(source)
    assert target.read_text() == "keep external native project" and desktop.wrappers == []
