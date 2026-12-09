from __future__ import annotations

import copy
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest

from hfss_designer import native as n


def request(tmp_path):
    source = tmp_path / "source.aedt"
    source.write_text("$begin 'AnsoftProject'\n  $begin 'HFSSModel'\n    Name='Design1'\n    $begin 'ModelSetup'\n    $end 'ModelSetup'\n  $end 'HFSSModel'\n$end 'AnsoftProject'\n")
    return {"schema": n.SCHEMA, "operation": "inspect", "project_id": "test", "source_revision": 0,
            "source_path": str(source), "design_name": "Design1", "output_directory": str(tmp_path / "out"),
            "parameter_bounds": [{"native_name": "width", "min": 1, "max": 10, "unit": "mm"}]}


def test_closed_request_rejects_code_and_nonfinite(tmp_path):
    value = request(tmp_path)
    value["python"] = "exec('bad')"
    with pytest.raises(n.NativeDesignerError): n.validate_request(value)
    del value["python"]
    value["parameter_bounds"][0]["min"] = float("nan")
    with pytest.raises(n.NativeDesignerError): n.validate_request(value)


def test_readonly_null_material_and_duplicates(tmp_path):
    value = request(tmp_path)
    value["materials"] = [{"id": "metal", "native_name": "pec", "properties": None, "editable_scalar": False}]
    n.validate_request(value)
    value["materials"][0]["editable_scalar"] = True
    with pytest.raises(n.NativeDesignerError): n.validate_request(value)
    value["materials"][0]["editable_scalar"] = False
    value["materials"] *= 2
    with pytest.raises(n.NativeDesignerError): n.validate_request(value)


def test_literals_refuse_expressions_and_unknown_units():
    assert n.literal("1.25 mm") == (1.25, "mm")
    assert n.literal("-2e-3m") == (-0.002, "m")
    assert n.literal("width*2") is None
    assert n.literal("1GHz") is None
    assert n.literal("nan") is None


def test_json_duplicate_and_nonfinite_refused(tmp_path):
    p = tmp_path / "input.json"
    for text in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
        p.write_text(text)
        with pytest.raises(n.NativeDesignerError): n.read_json(p)


def test_exact_design_admission_does_not_create_missing_design(tmp_path):
    value = request(tmp_path)
    raw = Path(value["source_path"]).read_bytes()
    n.require_existing_design(raw, "Design1")
    with pytest.raises(n.NativeDesignerError): n.require_existing_design(raw, "missing")
    with pytest.raises(n.NativeDesignerError): n.require_existing_design(raw.replace(b"HFSSModel", b"Circuit"), "Design1")


def test_same_numbers_tolerance_and_structural_difference():
    assert n.same_numbers({"v": [1.0, 2.0]}, {"v": [1.0 + 1e-12, 2.0]})
    assert not n.same_numbers({"v": [1.0]}, {"v": [2.0]})
    assert not n.same_numbers({"v": [1.0]}, {"other": [1.0]})


def test_baseline_changes_refuse_before_native_edit():
    original = {key: [] for key in ("parameters", "bodies", "materials", "settings")}
    original.update(design_name="D", model_units="mm", solution_type="Modal")
    changed = copy.deepcopy(original)
    changed["settings"] = ["different port"]
    with pytest.raises(n.NativeDesignerError, match="settings"): n.check_baseline(original, changed)


def test_boundary_assignment_readback_includes_faces_and_port_modes():
    settings = {"Boundaries": {"children": {"Copper": {}}},
                "Excitations": {"children": {"P1": {}}}}
    boundary = SimpleNamespace(GetBoundaries=lambda: ["Copper", "Finite Conductivity"],
        GetExcitations=lambda: ["P1:1", "Wave Port", "P1:2", "Wave Port"],
        GetBoundaryAssignment=lambda name: ["80", 60] if name == "Copper" else [2372])
    result = n.boundary_assignments(SimpleNamespace(oboundary=boundary), settings)
    assert result == {"Copper": {"type": "Finite Conductivity", "entity_ids": [60, 80]},
                      "P1": {"type": "Wave Port", "entity_ids": [2372]}}
    boundary.GetBoundaryAssignment = lambda name: [60, 60]
    with pytest.raises(n.NativeDesignerError, match="duplicate"):
        n.boundary_assignments(SimpleNamespace(oboundary=boundary), settings)
    boundary.GetExcitations = lambda: []
    with pytest.raises(n.NativeDesignerError, match="omits"):
        n.boundary_assignments(SimpleNamespace(oboundary=boundary), settings)


def test_boundary_assignment_readback_errors_cannot_become_empty_evidence():
    settings = {"Boundaries": {"children": {"Copper": {}}}}
    def unreadable(name):
        raise RuntimeError("native getter failed")
    boundary = SimpleNamespace(GetBoundaries=lambda: ["Copper", "Finite Conductivity"],
        GetExcitations=lambda: [], GetBoundaryAssignment=unreadable)
    with pytest.raises(RuntimeError, match="native getter failed"):
        n.boundary_assignments(SimpleNamespace(oboundary=boundary), settings)


def test_import_preserves_derived_variables_readonly(tmp_path):
    value = request(tmp_path)
    facts = {"parameters": [{"native_name": "width", "literal": False, "expression": "a*2"}],
             "materials": [], "bodies": [], "project_name": "Native"}
    with pytest.raises(n.NativeDesignerError, match="Derived"): n.import_projection(value, facts, tmp_path / "facts.json", tmp_path / "report.json")


def test_import_converts_units_and_enforces_explicit_bounds(tmp_path):
    value = request(tmp_path)
    facts = {"parameters": [{"native_name": "width", "literal": True, "value": 0.005, "unit": "m"}],
             "materials": [], "bodies": [], "project_name": "Native"}
    result = n.import_projection(value, facts, tmp_path / "facts.json", tmp_path / "report.json")
    assert result["parameters"][0]["value"] == 5
    value["parameter_bounds"][0]["max"] = 4
    with pytest.raises(n.NativeDesignerError, match="bounds"): n.import_projection(value, facts, tmp_path / "facts.json", tmp_path / "report.json")


def test_source_and_target_are_create_only(tmp_path):
    value = request(tmp_path)
    Path(value["output_directory"]).mkdir()
    original = Path(value["source_path"]).read_bytes()
    with pytest.raises(n.NativeDesignerError, match="already exists"): n.execute(value, tmp_path / "report.json")
    assert Path(value["source_path"]).read_bytes() == original


def test_duplicate_report_is_never_overwritten(tmp_path):
    p = tmp_path / "report.json"
    n.write_new(p, {"first": True})
    with pytest.raises(FileExistsError): n.write_new(p, {"first": False})
    assert json.loads(p.read_text()) == {"first": True}


def test_foreign_session_return_is_never_closed(tmp_path, monkeypatch):
    value = request(tmp_path)
    identity = {"pid": 9, "created_epoch": 1.0, "executable": str(n.AEDT_EXE)}
    calls = []
    launches = []
    foreign = SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=9),
                              release_desktop=lambda **kwargs: calls.append(kwargs))
    def foreign_constructor(**kwargs):
        launches.append(kwargs)
        return foreign
    module = ModuleType("ansys.aedt.core"); module.Hfss = foreign_constructor
    settings = ModuleType("ansys.aedt.core.generic.settings"); settings.settings = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ansys.aedt.core", module)
    monkeypatch.setitem(sys.modules, "ansys.aedt.core.generic.settings", settings)
    monkeypatch.setattr(n, "aedt_processes", lambda: [identity])
    monkeypatch.setattr(n, "process_identity", lambda pid: identity)
    monkeypatch.setattr(n, "alive", lambda item: True)
    monkeypatch.setattr(n, "positive_license_gate", lambda: {"accepted": True})
    report = n.execute(value, tmp_path / "report.json")
    assert calls == []
    assert launches[0]["new_desktop"] is True
    assert launches[0]["close_on_exit"] is False
    assert report["status"] == "unknown"
    assert report["original_preserved"]
    assert not report["cleanup_verified"]


def test_clean_postlaunch_readback_failure_retains_observations_and_is_failed(tmp_path, monkeypatch):
    value = request(tmp_path)
    identity = {"pid": 91, "created_epoch": 1.0, "executable": str(n.AEDT_EXE)}
    running = [True]
    released = []
    def release(**kwargs):
        released.append(kwargs)
        running[0] = False
        return True
    hfss = SimpleNamespace(
        desktop_class=SimpleNamespace(aedt_process_id=91, is_grpc_api=True, aedt_version_id="2024.2"),
        project_file=str(Path(value["output_directory"])/"model.aedt"), design_name="Design1", project_name="model",
        save_project=lambda: True, close_project=lambda *args, **kwargs: True,
        load_project=lambda *args, **kwargs: True, release_desktop=release)
    module = ModuleType("ansys.aedt.core"); module.Hfss = lambda **kwargs: hfss
    settings = ModuleType("ansys.aedt.core.generic.settings"); settings.settings = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ansys.aedt.core", module)
    monkeypatch.setitem(sys.modules, "ansys.aedt.core.generic.settings", settings)
    import psutil
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(parents=lambda: [SimpleNamespace(pid=n.os.getpid())]))
    monkeypatch.setattr(n, "aedt_processes", lambda: [])
    monkeypatch.setattr(n, "process_identity", lambda pid: identity)
    monkeypatch.setattr(n, "alive", lambda item: running[0])
    monkeypatch.setattr(n, "positive_license_gate", lambda: {"accepted": True})
    baseline = {"design_name": "Design1", "model_units": "mm", "solution_type": "Modal",
                "parameters": [], "bodies": [], "materials": [], "settings": {"ports": ["1", "2"]}}
    changed = copy.deepcopy(baseline); changed["settings"] = {"ports": []}
    observations = iter([baseline, copy.deepcopy(baseline), changed])
    monkeypatch.setattr(n, "observe", lambda *args: next(observations))
    report = n.execute(value, tmp_path/"report.json")
    assert report["status"] == "failed"
    assert report["launch_attempted"] and report["cleanup_verified"] and report["original_preserved"]
    assert released == [{"close_projects": True, "close_desktop": True}]
    assert "verification" not in report
    paths = report["observation_paths"]
    assert n.read_json(Path(paths["edited"]))["settings"] == {"ports": ["1", "2"]}
    assert n.read_json(Path(paths["reopened"]))["settings"] == {"ports": []}
    final = n.adjudicate_result(value, report, helper_exit_code=0, timed_out=False,
        owned=[identity], foreign_preserved=True,
        termination={"owned_processes_exited": True, "terminated_owned_processes": [], "errors": []})
    assert final["status"] == "failed"


def test_sync_rejects_changed_entire_source_before_launch(tmp_path, monkeypatch):
    value = request(tmp_path)
    source = Path(value["source_path"])
    frozen = tmp_path / "frozen.aedt"
    frozen.write_bytes(source.read_bytes())
    baseline = tmp_path / "facts.json"
    baseline.write_text(json.dumps({"source_snapshot_path": str(frozen)}))
    value.update(operation="sync", parameters=[], materials=[], bodies=[], baseline_facts_path=str(baseline))
    source.write_bytes(source.read_bytes()+b"\n# external change outside selected design\n")
    called = []
    monkeypatch.setattr(n, "positive_license_gate", lambda: called.append(True))
    with pytest.raises(n.NativeDesignerError, match="admitted source snapshot"):
        n.execute(value, tmp_path / "report.json")
    assert not called
    assert not Path(value["output_directory"]).exists()


def test_json_depth_bound(tmp_path):
    path = tmp_path / "deep.json"
    path.write_text('{"data":'+ '['*50 + '0' + ']'*50 + '}')
    with pytest.raises(n.NativeDesignerError, match="bounded"):
        n.read_json(path)


def test_json_exponent_overflow_is_rejected(tmp_path):
    path = tmp_path / "overflow.json"
    path.write_text('{"nested": [1e309]}')
    with pytest.raises(n.NativeDesignerError, match="Nonfinite JSON"):
        n.read_json(path)


def test_constructor_failure_requires_supervisor_cleanup_before_known_failure(tmp_path, monkeypatch):
    value = request(tmp_path)
    calls = []
    def failed_constructor(**kwargs):
        calls.append("launched_then_raised")
        raise RuntimeError("project open failed after starting owned AEDT")
    module = ModuleType("ansys.aedt.core"); module.Hfss = failed_constructor
    settings = ModuleType("ansys.aedt.core.generic.settings"); settings.settings = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ansys.aedt.core", module)
    monkeypatch.setitem(sys.modules, "ansys.aedt.core.generic.settings", settings)
    monkeypatch.setattr(n, "aedt_processes", lambda: [])
    monkeypatch.setattr(n, "positive_license_gate", lambda: {"accepted": True})
    report = n.execute(value, tmp_path / "worker.json")
    assert calls == ["launched_then_raised"]
    assert report["launch_attempted"]
    assert report["status"] == "unknown"
    owned = [{"pid": 123, "created_epoch": 1.0, "executable": str(n.AEDT_EXE)}]
    final = n.adjudicate_result(value, report, helper_exit_code=0, timed_out=False,
                               owned=owned, foreign_preserved=True,
                               termination={"owned_processes_exited": True, "terminated_owned_processes": owned, "errors": []})
    assert report["status"] == "unknown"  # The worker evidence is retained.
    assert final["status"] == "failed"
    assert final["cleanup"]["verified"] and final["cleanup"]["owned_processes"] == owned
    assert final["supervision"]["failure_settled_after_owned_cleanup"]
    assert final["supervision"]["termination"]["terminated_owned_processes"] == owned
    for override in ({"owned": []}, {"timed_out": True}, {"foreign_preserved": False},
                     {"termination": {"owned_processes_exited": False, "errors": []}},
                     {"termination": {"owned_processes_exited": True, "errors": [{"error": "AccessDenied"}]}}):
        args = dict(helper_exit_code=0, timed_out=False, owned=owned, foreign_preserved=True,
                    termination={"owned_processes_exited": True, "terminated_owned_processes": owned, "errors": []})
        args.update(override)
        assert n.adjudicate_result(value, report, **args)["status"] == "unknown"


def test_deadline_cannot_publish_late_worker_success(tmp_path):
    value = request(tmp_path)
    worker = {"schema": n.REPORT_SCHEMA, "request": value, "status": "verified",
              "cleanup": {"verified": True}, "original_preserved": True}
    final = n.adjudicate_result(value, worker, helper_exit_code=0, timed_out=True, owned=[],
                               foreign_preserved=True,
                               termination={"owned_processes_exited": True, "terminated_owned_processes": [], "errors": []})
    assert worker["status"] == "verified"  # The retained intermediate is immutable.
    assert final["status"] == "unknown"
    assert final["error"]["type"] == "NativeDeadline"
    assert final["supervision"]["timed_out"]


def test_termination_refuses_reused_owned_pid(monkeypatch):
    import psutil
    calls = []
    monkeypatch.setattr(n, "alive", lambda identity: False)
    monkeypatch.setattr(psutil, "Process", lambda pid: calls.append(pid))
    result = n.terminate_recorded([{"pid": 9, "created_epoch": 1.0, "executable": str(n.AEDT_EXE)}])
    assert calls == []
    assert result["owned_processes_exited"]


def test_vendor_path_only_normalizes_extended_windows_prefix():
    assert n.vendor_path(Path(r"\\?\C:\MetaClaw\project.aedt")) == r"C:\MetaClaw\project.aedt"
    assert n.vendor_path(Path(r"\\?\UNC\server\share\project.aedt")) == r"\\server\share\project.aedt"


def test_helper_exit_during_descendant_enumeration_is_safe(monkeypatch):
    import psutil
    monkeypatch.setattr(n, "alive", lambda identity: True)
    def already_exited(pid):
        raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(psutil, "Process", already_exited)
    assert n.observe_owned_descendants({"pid": 123}, []) == []


def test_worker_cannot_launch_before_parent_identity_admission(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(n, "execute", lambda *args: calls.append(args))
    admission = SimpleNamespace(wait=lambda timeout: False)
    n._worker(request(tmp_path), str(tmp_path / "worker.json"), admission)
    assert not calls
    assert not (tmp_path / "worker.json").exists()


@pytest.mark.parametrize("exit_code", [0, 1, None])
def test_failed_helper_identity_uses_exact_child_exit_without_granting_admission(tmp_path, monkeypatch, exit_code):
    import multiprocessing
    import psutil
    calls = []
    process = SimpleNamespace(pid=123, exitcode=exit_code, start=lambda: calls.append("start"),
                              join=lambda timeout: calls.append("join"),
                              terminate=lambda: calls.append("terminate"))
    admission = SimpleNamespace(set=lambda: calls.append("admit"))
    context = SimpleNamespace(Event=lambda: admission, Process=lambda **kwargs: process)
    monkeypatch.setattr(multiprocessing, "get_context", lambda method: context)
    monkeypatch.setattr(n, "aedt_processes", lambda: [])
    def denied(pid):
        raise psutil.AccessDenied(pid)
    monkeypatch.setattr(n, "process_identity", denied)
    final = n.supervise(request(tmp_path), tmp_path / "public.json")
    assert calls == ["start", "join"]
    assert final["status"] == ("unknown" if exit_code is None else "failed")
    assert final["launch_attempted"] is False
    assert final["supervision"]["admission_granted"] is False
    assert final["supervision"]["helper_reaped"] == (exit_code is not None)
    assert final["cleanup"]["verified"] == (exit_code is not None)


def projection_facts():
    material = {"native_name": "vacuum", "properties": {"relative_permittivity": 1.0,
                "conductivity_s_m": 0.0, "loss_tangent": 0.0}, "editable_scalar": True,
                "fixed_em_properties": {"permeability": 1.0, "magnetic_loss_tangent": 0.0},
                "native_definition": ["NAME:vacuum"]}
    body = {"native_name": "air", "material_native_name": "vacuum", "object_type": "Solid",
            "solve_inside": True, "material_assignable": True, "bounds": [0, 0, 0, 1, 1, 1],
            "vertices": [[0, 0, 0], [1, 1, 1]], "face_count": 6, "volume": 1.0}
    before = {"parameters": [{"native_name": "width", "literal": True, "expression": "5mm", "value": 5.0, "unit": "mm"}],
              "materials": [material], "bodies": [body], "settings": {"port": "unchanged", "native_boundary_assignments": {}},
              "solution_type": "Modal", "model_units": "mm"}
    request = {"parameters": [{"id": "width", "native_name": "width", "value": 5.0, "unit": "mm"}],
               "materials": [{"id": "mat", "native_name": "vacuum", "properties": copy.deepcopy(material["properties"])}],
               "bodies": [{"id": "body", "native_name": "air", "material_id": "mat"}]}
    return request, before


def test_unused_material_revision_requires_native_readback():
    value, before = projection_facts()
    value["materials"][0]["properties"]["relative_permittivity"] = 2.0
    value["bodies"] = []
    with pytest.raises(n.NativeDesignerError, match="revision was not observed"):
        n.verify_projection(value, before, copy.deepcopy(before), {"mat": "MC_mat_r1"})
    after = copy.deepcopy(before)
    revision = copy.deepcopy(before["materials"][0])
    revision.update(native_name="MC_mat_r1", properties=copy.deepcopy(value["materials"][0]["properties"]))
    after["materials"].append(revision)
    n.verify_projection(value, before, after, {"mat": "MC_mat_r1"})
    after["materials"][-1]["properties"]["relative_permittivity"] = 3.0
    with pytest.raises(n.NativeDesignerError, match="property readback mismatch"):
        n.verify_projection(value, before, after, {"mat": "MC_mat_r1"})


def test_material_edit_preserves_geometry_and_noneditable_body_properties():
    value, before = projection_facts()
    after = copy.deepcopy(before)
    after["bodies"][0]["vertices"][1][0] = 2.0
    with pytest.raises(n.NativeDesignerError, match="changed native geometry"):
        n.verify_projection(value, before, after, {"mat": "vacuum"})
    after = copy.deepcopy(before)
    after["bodies"][0]["solve_inside"] = False
    with pytest.raises(n.NativeDesignerError, match="Noneditable body property"):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


def effects_projection(tmp_path):
    projection, before = projection_facts()
    value = request(tmp_path)
    value.update(projection, operation="sync", source_revision=7,
                 baseline_facts_path=str(tmp_path/"baseline.json"))
    value["parameters"][0]["value"] = 6.
    before["parameter_admission"] = [{"native_name": "width", "min": 1., "max": 10., "unit": "mm"}]
    inner = copy.deepcopy(before["bodies"][0])
    inner.update(native_name="inner", bounds=[10., 20., 30., 11., 22., 33.],
                 vertices=[[10., 20., 30.], [11., 22., 33.]], volume=6.)
    line = copy.deepcopy(before["bodies"][0])
    line.update(native_name="reference_line", material_native_name=None, object_type="Line",
                solve_inside=None, material_assignable=False, face_count=0, volume=None)
    before["bodies"].extend([inner, line])
    value["bodies"].append({"id": "inner_id", "native_name": "inner", "material_id": "mat"})
    value["expected_effects"] = {
        "source_revision": 7, "model_units": "mm",
        "body_inventory": ["air", "inner", "reference_line"],
        "preserved_bodies": ["air", "reference_line"], "allowed_changed_bodies": ["inner"],
        "translations": [{"native_name": "inner", "delta": [1., -2., .5], "unit": "mm"}],
    }
    after = copy.deepcopy(before)
    after["parameters"][0].update(value=6., expression="6mm")
    after["bodies"][1].update(bounds=[11., 18., 30.5, 12., 20., 33.5],
        vertices=[[11., 18., 30.5], [12., 20., 33.5]])
    return value, before, after


def test_expected_effects_accepts_exact_placement_and_preserves_full_inventory(tmp_path):
    value, before, after = effects_projection(tmp_path)
    n.validate_request(value)
    n.verify_admission(value, before)
    n.verify_projection(value, before, after, {"mat": "vacuum"})
    assert before["bodies"][1]["bounds"] == [10., 20., 30., 11., 22., 33.]
    assert value["expected_effects"]["translations"][0]["delta"] == [1., -2., .5]


@pytest.mark.parametrize("change", [
    lambda e: e.update(extra="not allowed"),
    lambda e: e.update(source_revision=8),
    lambda e: e.update(source_revision="7"),
    lambda e: e.update(model_units="cm"),
    lambda e: e["body_inventory"].append("inner"),
    lambda e: e["preserved_bodies"].append("inner"),
    lambda e: e.update(preserved_bodies=["air"]),
    lambda e: e.update(body_inventory=["air", "inner", "reference_line", "unaccounted"]),
    lambda e: e["translations"][0].update(native_name="air"),
    lambda e: e["translations"][0].update(unit="1"),
    lambda e: e["translations"][0].update(delta=[0., 1.]),
    lambda e: e["translations"][0].update(delta=[0., float("inf"), 1.]),
    lambda e: e["translations"][0].update(delta=[True, 0., 0.]),
    lambda e: e["translations"][0].update(command="Translate"),
    lambda e: e["translations"].append(copy.deepcopy(e["translations"][0])),
    lambda e: e.update(body_inventory=["x"]*(n.MAX_OBJECTS+1)),
])
def test_expected_effects_closed_revision_partition_and_numeric_contract(tmp_path, change):
    value, _, _ = effects_projection(tmp_path)
    change(value["expected_effects"])
    with pytest.raises(n.NativeDesignerError):
        n.validate_request(value)


def test_expected_effects_inspection_baseline_and_unadmitted_changes_refuse(tmp_path):
    value, before, _ = effects_projection(tmp_path)
    value["operation"] = "inspect"
    with pytest.raises(n.NativeDesignerError, match="sync"):
        n.validate_request(value)
    value["operation"] = "sync"
    baseline = copy.deepcopy(before)
    baseline["bodies"].pop()
    with pytest.raises(n.NativeDesignerError, match="inventory"):
        n.verify_admission(value, baseline)
    baseline = copy.deepcopy(before)
    baseline["model_units"] = "m"
    with pytest.raises(n.NativeDesignerError, match="model units"):
        n.verify_admission(value, baseline)
    value["expected_effects"].update(preserved_bodies=["air"], allowed_changed_bodies=["inner", "reference_line"])
    # Even a dishonest body projection cannot make an unassignable native line editable.
    value["bodies"].append({"id": "line", "native_name": "reference_line", "material_id": "mat"})
    with pytest.raises(n.NativeDesignerError, match="unadmitted body"):
        n.verify_admission(value, before)


@pytest.mark.parametrize("body_index,key,new_value", [
    (0, "bounds", [0, 0, 0, 2, 1, 1]),
    (2, "vertices", [[0, 0, 0], [2, 1, 1]]),
])
def test_parameter_change_does_not_license_unselected_body_geometry(tmp_path, body_index, key, new_value):
    value, before, after = effects_projection(tmp_path)
    after["bodies"][body_index][key] = new_value
    with pytest.raises(n.NativeDesignerError, match="preserved body"):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


@pytest.mark.parametrize("key,new_value,message", [
    ("bounds", [11., 18., 30.5, 12.1, 20., 33.5], "displacement"),
    ("vertices", [[11., 18., 30.5], [12., 20.1, 33.5]], "displacement"),
    ("vertices", [[11., 18., 30.5]], "vertex count"),
    ("face_count", 7, "topology or volume"),
    ("volume", 7., "topology or volume"),
])
def test_translation_requires_every_vertex_bound_and_immutable_shape(tmp_path, key, new_value, message):
    value, before, after = effects_projection(tmp_path)
    after["bodies"][1][key] = new_value
    with pytest.raises(n.NativeDesignerError, match=message):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


def test_translation_units_are_physical_and_material_only_cannot_move_geometry(tmp_path):
    value, before, after = effects_projection(tmp_path)
    value["expected_effects"]["translations"][0].update(delta=[.001, -.002, .0005], unit="m")
    n.verify_projection(value, before, after, {"mat": "vacuum"})
    for fact in (before, after):
        fact["model_units"] = "um"
        for body in fact["bodies"]:
            body["bounds"] = [coordinate*1000 for coordinate in body["bounds"]]
            body["vertices"] = [[coordinate*1000 for coordinate in point] for point in body["vertices"]]
            if body["volume"] is not None:
                body["volume"] *= 1000**3
    value["expected_effects"]["model_units"] = "um"
    n.verify_projection(value, before, after, {"mat": "vacuum"})
    value["parameters"][0]["value"] = 5.
    after["parameters"] = copy.deepcopy(before["parameters"])
    with pytest.raises(n.NativeDesignerError, match="Material-only"):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


def test_declared_resize_can_change_only_its_allowed_body_and_legacy_is_unchanged(tmp_path):
    value, before, after = effects_projection(tmp_path)
    value["expected_effects"]["translations"] = []
    after["bodies"][1]["volume"] = 8.
    n.verify_projection(value, before, after, {"mat": "vacuum"})
    del value["expected_effects"]
    after["bodies"][0]["bounds"][-1] = 2.
    n.verify_projection(value, before, after, {"mat": "vacuum"})


def test_geometry_effects_v2_accepts_translation_and_zero_geometry_permissions(tmp_path):
    value, before, after = effects_projection(tmp_path)
    value["expected_effects"]["schema"] = "metaclaw.designer-geometry-effects/2"
    n.validate_request(value)
    n.verify_admission(value, before)
    n.verify_projection(value, before, after, {"mat": "vacuum"})
    value["expected_effects"].update(
        preserved_bodies=value["expected_effects"]["body_inventory"].copy(),
        allowed_changed_bodies=[], translations=[])
    n.validate_request(value)
    unchanged = copy.deepcopy(before)
    unchanged["parameters"] = copy.deepcopy(after["parameters"])
    n.verify_projection(value, before, unchanged, {"mat": "vacuum"})


@pytest.mark.parametrize("schema", [None, True, 2, "metaclaw.designer-geometry-effects/1",
                                     "metaclaw.designer-geometry-effects/3", {}])
def test_geometry_effects_schema_presence_requires_exact_v2(tmp_path, schema):
    value, _, _ = effects_projection(tmp_path)
    value["expected_effects"]["schema"] = schema
    with pytest.raises(n.NativeDesignerError, match="effects schema"):
        n.validate_request(value)


@pytest.mark.parametrize("mixed", [False, True])
def test_geometry_effects_v2_refuses_unasserted_resize_or_mixed_body_permissions(tmp_path, mixed):
    value, before, after = effects_projection(tmp_path)
    value["expected_effects"]["schema"] = "metaclaw.designer-geometry-effects/2"
    if mixed:
        # A valid inner translation cannot cover an additional allowed resize.
        value["expected_effects"].update(preserved_bodies=["reference_line"],
                                         allowed_changed_bodies=["air", "inner"])
    else:
        # The legacy resize permission is deliberately not a v2 assertion.
        value["expected_effects"]["translations"] = []
    after["bodies"][1]["volume"] = 8.
    with pytest.raises(n.NativeDesignerError, match="translation assertion for every allowed body"):
        n.validate_request(value)
    with pytest.raises(n.NativeDesignerError, match="translation assertion for every allowed body"):
        n.verify_admission(value, before)
    with pytest.raises(n.NativeDesignerError, match="translation assertion for every allowed body"):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


@pytest.mark.parametrize("key,new_value,message", [
    ("bounds", [11., 18., 30.5, 12.1, 20., 33.5], "displacement"),
    ("vertices", [[11., 18., 30.5], [12., 20.1, 33.5]], "displacement"),
    ("face_count", 7, "topology or volume"),
    ("volume", 7., "topology or volume"),
])
def test_geometry_effects_v2_cannot_hide_deformation_behind_translation(tmp_path, key, new_value, message):
    value, before, after = effects_projection(tmp_path)
    value["expected_effects"]["schema"] = "metaclaw.designer-geometry-effects/2"
    after["bodies"][1][key] = new_value
    with pytest.raises(n.NativeDesignerError, match=message):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


def test_boundary_face_loss_is_refused_even_when_port_properties_survive():
    value, before = projection_facts()
    before["settings"]["native_boundary_assignments"] = {"Copper": {"type": "Finite Conductivity", "entity_ids": [60, 80]}}
    after = copy.deepcopy(before)
    after["settings"]["native_boundary_assignments"]["Copper"]["entity_ids"] = [60]
    with pytest.raises(n.NativeDesignerError, match="boundary/setup/mesh"):
        n.verify_projection(value, before, after, {"mat": "vacuum"})


def test_parameter_edit_changes_only_value_and_skips_unchanged_projection():
    value, before = projection_facts()
    calls = []
    hfss = SimpleNamespace(odesign=SimpleNamespace(ChangeProperty=lambda arg: calls.append(arg)))
    n.apply_projection(hfss, value, before)
    assert calls == []
    value["parameters"][0]["value"] = 6
    n.apply_projection(hfss, value, before)
    assert calls == [["NAME:AllTabs", ["NAME:LocalVariableTab", ["NAME:PropServers", "LocalVariables"],
        ["NAME:ChangedProps", ["NAME:width", "Value:=", "6mm"]]]]]


def test_material_revision_preserves_fixed_electromagnetic_properties():
    value, before = projection_facts()
    after = copy.deepcopy(before)
    revision = copy.deepcopy(before["materials"][0])
    revision["native_name"] = "MC_mat_r1"
    revision["fixed_em_properties"]["magnetic_loss_tangent"] = 0.1
    after["materials"].append(revision)
    after["bodies"][0]["material_native_name"] = "MC_mat_r1"
    with pytest.raises(n.NativeDesignerError, match="Unedited electromagnetic"):
        n.verify_projection(value, before, after, {"mat": "MC_mat_r1"})


def test_outer_worker_exception_cannot_erase_possible_native_launch(tmp_path, monkeypatch):
    value = request(tmp_path)
    def escaped_finalizer(*args):
        output = Path(value["output_directory"])
        output.mkdir()
        (output / "INTENT.json").write_text("{}")
        raise PermissionError("original source readback failed during finalization")
    monkeypatch.setattr(n, "execute", escaped_finalizer)
    report_path = tmp_path / "worker.json"
    n._worker(value, str(report_path))
    report = n.read_json(report_path)
    assert report["status"] == "unknown"
    assert report["launch_attempted"] is None
    assert report["cleanup"]["verified"] is False


def test_sync_rechecks_persisted_parameter_admission_and_full_material_catalog():
    value, before = projection_facts()
    before["parameter_admission"] = [{"native_name": "width", "min": 1.0, "max": 10.0, "unit": "mm"}]
    value["parameters"][0].update(value=0.005, unit="m")
    n.verify_admission(value, before)
    value["parameters"][0].update(value=0.02, min=0, max=100)
    with pytest.raises(n.NativeDesignerError, match="persisted admission bounds"):
        n.verify_admission(value, before)
    value["parameters"][0].update(value=0.005)
    value["materials"] = []
    with pytest.raises(n.NativeDesignerError, match="full admitted native material"):
        n.verify_admission(value, before)
    value, _ = projection_facts()
    value["parameters"].append({"native_name": "unadmitted", "value": 5, "unit": "mm"})
    with pytest.raises(n.NativeDesignerError, match="exactly the admitted"):
        n.verify_admission(value, before)
    del before["settings"]["native_boundary_assignments"]
    with pytest.raises(n.NativeDesignerError, match="boundary assignment evidence; reimport"):
        n.verify_admission(value, before)


def test_readonly_material_observations_align_with_core_without_admitting_edits(tmp_path):
    value = request(tmp_path)
    props = {"relative_permittivity": 0.5, "conductivity_s_m": 1e30, "loss_tangent": 1.5}
    value["materials"] = [{"id": "observed", "native_name": "observed", "editable_scalar": False, "properties": props}]
    n.validate_request(value)
    value["materials"][0]["editable_scalar"] = True
    with pytest.raises(n.NativeDesignerError, match="admitted bounds"):
        n.validate_request(value)
    for key, invalid in (("relative_permittivity", 1e6+1), ("conductivity_s_m", 1e10+1), ("loss_tangent", 1.01)):
        value["materials"][0]["properties"] = {"relative_permittivity": 1.0, "conductivity_s_m": 0, "loss_tangent": 0, key: invalid}
        with pytest.raises(n.NativeDesignerError, match="admitted bounds"):
            n.validate_request(value)
    projection, before = projection_facts()
    before["materials"][0].update(editable_scalar=False, properties=copy.deepcopy(props))
    projection["materials"][0].update(editable_scalar=True, properties={"relative_permittivity": 2.0, "conductivity_s_m": 0, "loss_tangent": 0})
    with pytest.raises(n.NativeDesignerError, match="not admitted"):
        n.apply_projection(SimpleNamespace(), projection, before)


def test_clone_collision_is_case_insensitive_and_never_calls_native_add():
    projection, before = projection_facts()
    projection["source_revision"] = 3
    projection["materials"][0].update(editable_scalar=True)
    projection["materials"][0]["properties"]["relative_permittivity"] = 2
    calls = []
    material = SimpleNamespace(material_keys={"mc_mat_r3": object()}, add_material=lambda *a, **k: calls.append(a))
    with pytest.raises(n.NativeDesignerError, match="already exists"):
        n.apply_projection(SimpleNamespace(materials=material), projection, before)
    assert calls == []


def test_process_identity_access_denied_is_never_reported_as_exit(monkeypatch):
    import psutil
    identity = {"pid": 123, "created_epoch": 1.0, "executable": str(n.AEDT_EXE)}
    def denied(pid):
        raise psutil.AccessDenied(pid)
    monkeypatch.setattr(n, "process_identity", denied)
    with pytest.raises(psutil.AccessDenied):
        n.alive(identity)
    presence = n.process_presence([identity])
    assert not presence["all_absent"] and not presence["all_present"]
    calls = []
    monkeypatch.setattr(psutil, "Process", lambda pid: calls.append(pid))
    outcome = n.terminate_recorded([identity])
    assert calls == [] and not outcome["owned_processes_exited"] and outcome["errors"]
    def gone(pid):
        raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(n, "process_identity", gone)
    assert not n.alive(identity)
    assert n.process_presence([identity])["all_absent"]


def test_process_reuse_during_enumeration_cannot_admit_foreign_descendants(monkeypatch):
    import psutil
    helper = {"pid": 123, "created_epoch": 1.0, "executable": "python.exe"}
    calls = []
    reused = SimpleNamespace(pid=123, create_time=lambda: 2.0, exe=lambda: "python.exe",
        children=lambda **kwargs: calls.append("children"), terminate=lambda: calls.append("terminate"))
    monkeypatch.setattr(n, "alive", lambda identity: True)
    monkeypatch.setattr(psutil, "Process", lambda pid: reused)
    assert n.observe_owned_descendants(helper, []) == []
    assert calls == []
    # The per-handle check also prevents terminating a PID reused after alive().
    monkeypatch.setattr(n, "process_presence", lambda identities: {"present": [], "errors": [], "all_absent": True})
    assert n.terminate_recorded([helper])["owned_processes_exited"]
    assert calls == []


@pytest.mark.parametrize("permittivity,conductivity,loss", [(0.5, 0, 0), (2, 0, 1.5), (1e6+1, 0, 0), (1, 1e30, 0)])
def test_native_out_of_edit_domain_material_stays_readonly(permittivity, conductivity, loss):
    prop = SimpleNamespace(type="simple")
    material = SimpleNamespace(_props={"PhysicsTypes": ["Electromagnetic"]}, permittivity=prop,
        conductivity=prop, dielectric_loss_tangent=prop, permeability=prop, magnetic_loss_tangent=prop)
    definition = ["NAME:observed", "permittivity:=", str(permittivity), "conductivity:=", str(conductivity),
                  "dielectric_loss_tangent:=", str(loss)]
    hfss = SimpleNamespace(materials={"observed": material},
        odefinition_manager=SimpleNamespace(GetManager=lambda name: SimpleNamespace(GetData=lambda name: definition)))
    result = n.scalar_material(hfss, "observed")
    assert not result["editable_scalar"]
    assert result["properties"] == {"relative_permittivity": permittivity, "conductivity_s_m": conductivity, "loss_tangent": loss}


@pytest.mark.parametrize("failure", ["validation", "inventory"])
def test_supervisor_preflight_refusal_is_bound_failed_without_launch(tmp_path, monkeypatch, failure):
    import multiprocessing
    import psutil
    value = request(tmp_path)
    calls = []
    if failure == "validation":
        value["unexpected_command"] = "not admitted"
    def denied_inventory():
        calls.append("inventory")
        raise psutil.AccessDenied(123)
    monkeypatch.setattr(n, "aedt_processes", denied_inventory)
    monkeypatch.setattr(multiprocessing, "get_context", lambda *args: calls.append("spawn"))
    output = tmp_path / "public.json"
    result = n.supervise(value, output)
    assert n.read_json(output) == result
    assert result["request"] == value and result["status"] == "failed"
    assert result["launch_attempted"] is False and result["cleanup"]["verified"] is True
    assert result["cleanup"]["owned_processes"] == [] and result["cleanup"]["foreign_processes_preserved"] is True
    assert calls == ([] if failure == "validation" else ["inventory"])
    retained = output.read_bytes()
    with pytest.raises(n.NativeDesignerError, match="overwrite"):
        n.supervise(value, output)
    assert output.read_bytes() == retained


def test_supervisor_unreadable_owned_identity_remains_unknown(tmp_path, monkeypatch):
    import multiprocessing
    import psutil
    value = request(tmp_path)
    helper = {"pid": 123, "created_epoch": 1.0, "executable": "python.exe"}
    owned = {"pid": 124, "created_epoch": 1.1, "executable": str(n.AEDT_EXE)}
    alive_states = iter([True, False, False])
    process = SimpleNamespace(pid=123, exitcode=0, start=lambda: None, join=lambda timeout: None,
        is_alive=lambda: next(alive_states))
    worker = {"schema": n.REPORT_SCHEMA, "request": value, "status": "unknown", "launch_attempted": True,
        "original_preserved": True, "error": {"type": "RuntimeError", "message": "constructor failure"},
        "cleanup": {"verified": False, "owned_processes": [], "foreign_processes_preserved": True}}
    def admitted():
        n.write_new(tmp_path/"public-worker.json", worker)
    context = SimpleNamespace(Event=lambda: SimpleNamespace(set=admitted), Process=lambda **kwargs: process)
    monkeypatch.setattr(multiprocessing, "get_context", lambda *args: context)
    monkeypatch.setattr(n, "aedt_processes", lambda: [])
    monkeypatch.setattr(n, "observe_owned_descendants", lambda *args: [owned])
    def identity(pid):
        if pid == 123:
            return helper
        raise psutil.AccessDenied(pid)
    monkeypatch.setattr(n, "process_identity", identity)
    result = n.supervise(value, tmp_path/"public.json")
    assert result["status"] == "unknown" and result["cleanup"]["verified"] is False
    assert result["supervision"]["termination"]["errors"]


@pytest.mark.parametrize("inventory_error", [False, True])
def test_final_inventory_uncertainty_cannot_settle_constructor_failure(tmp_path, monkeypatch, inventory_error):
    import multiprocessing
    import psutil
    value = request(tmp_path)
    helper = {"pid": 123, "created_epoch": 1.0, "executable": "python.exe"}
    owned = {"pid": 124, "created_epoch": 1.1, "executable": str(n.AEDT_EXE)}
    foreign_late = {"pid": 125, "created_epoch": 1.2, "executable": str(n.AEDT_EXE)}
    alive_states = iter([True, False, False])
    process = SimpleNamespace(pid=123, exitcode=0, start=lambda: None, join=lambda timeout: None,
        is_alive=lambda: next(alive_states))
    worker = {"schema": n.REPORT_SCHEMA, "request": value, "status": "unknown", "launch_attempted": True,
        "original_preserved": True, "error": {"type": "RuntimeError", "message": "constructor failure"},
        "cleanup": {"verified": False, "owned_processes": [], "foreign_processes_preserved": True}}
    def admitted():
        n.write_new(tmp_path/"public-worker.json", worker)
    context = SimpleNamespace(Event=lambda: SimpleNamespace(set=admitted), Process=lambda **kwargs: process)
    monkeypatch.setattr(multiprocessing, "get_context", lambda *args: context)
    inventories = [0]
    def inventory():
        inventories[0] += 1
        if inventories[0] == 1:
            return []
        if inventory_error:
            raise psutil.AccessDenied(125)
        return [foreign_late]
    monkeypatch.setattr(n, "aedt_processes", inventory)
    monkeypatch.setattr(n, "observe_owned_descendants", lambda *args: [owned])
    monkeypatch.setattr(n, "process_identity", lambda pid: helper)
    monkeypatch.setattr(n, "alive", lambda item: False)
    result = n.supervise(value, tmp_path/"public.json")
    assert result["status"] == "unknown" and result["cleanup"]["verified"] is False
    assert result["supervision"]["observation_errors"] == ["FinalNativeInventory:AccessDenied" if inventory_error else "UnrecordedNativeProcess"]


@pytest.mark.parametrize("state", ["verified", "unknown"])
def test_oversized_report_retains_details_and_publishes_readable_failure(tmp_path, monkeypatch, state):
    monkeypatch.setattr(n, "MAX_JSON_BYTES", 4096)
    value = request(tmp_path)
    report = {"schema": n.REPORT_SCHEMA, "request": value, "status": state, "launch_attempted": True,
        "original_preserved": True, "cleanup": {"verified": True, "owned_processes": [{"pid": 123}],
        "foreign_processes_preserved": True}, "observed": {"large_definition": "x" * 8192}}
    output = tmp_path / "public.json"
    result = n.publish_report(output, report)
    assert result["status"] == ("failed" if state == "verified" else "unknown")
    assert result["error"]["type"] == "NativeEvidenceBound"
    assert result["request"] == value and result["original_preserved"]
    assert n.read_json(output) == result
    assert json.loads(Path(result["details_path"]).read_text()) == report
    assert report["status"] == state


@pytest.mark.parametrize("name", ["x"*129, "界"*86, "   ", "bad\nname"])
@pytest.mark.parametrize("kind", ["material", "body"])
def test_inspection_cannot_admit_names_that_future_sync_refuses(tmp_path, name, kind):
    value = request(tmp_path)
    value["parameter_bounds"] = []
    _, observed = projection_facts()
    observed["project_name"] = "model"
    if kind == "material":
        observed["materials"][0]["native_name"] = name
        observed["bodies"][0]["material_native_name"] = name
    else:
        observed["bodies"][0]["native_name"] = name
    with pytest.raises(n.NativeDesignerError, match="Unsupported native name"):
        n.import_projection(value, observed, tmp_path/"facts.json", tmp_path/"report.json")


def test_imported_name_bound_accepts_unicode_within_core_and_native_limits(tmp_path):
    value = request(tmp_path)
    value["parameter_bounds"] = []
    _, observed = projection_facts()
    observed["project_name"] = "model"
    observed["bodies"][0]["native_name"] = "é"*128  # 128 characters / 256 UTF-8 bytes.
    result = n.import_projection(value, observed, tmp_path/"facts.json", tmp_path/"report.json")
    assert result["bodies"][0]["native_name"] == "é"*128


@pytest.mark.parametrize("failure", ["missing", "malformed", "duplicate", "nonfinite", "read_denied"])
def test_request_read_failure_retains_command_bound_preflight_sidecar(tmp_path, monkeypatch, failure):
    value = request(tmp_path)
    path = tmp_path/"native-request.json"
    if failure != "missing":
        path.write_text({"malformed": "{", "duplicate": '{"schema":1,"schema":2}',
                         "nonfinite": '{"schema":NaN}'}.get(failure, json.dumps(value)))
    if failure == "read_denied":
        original = n.read_json
        def denied_request(candidate):
            if candidate == path:
                raise PermissionError("request cannot be read")
            return original(candidate)
        monkeypatch.setattr(n, "read_json", denied_request)
    calls = []
    monkeypatch.setattr(n, "supervise", lambda *a, **k: calls.append("launch"))
    evidence = tmp_path/"native-report.json"
    assert n.main(["--request", str(path), "--evidence", str(evidence)]) == 2
    sidecar = n.read_json(tmp_path/"native-preflight.json")
    assert not calls and not evidence.exists()
    assert sidecar["schema"] == n.PREFLIGHT_SCHEMA and sidecar["status"] == "failed"
    assert sidecar["request_path"] == str(path) and sidecar["evidence_path"] == str(evidence)
    assert sidecar["request"] is None and sidecar["helper_started"] is False and sidecar["launch_attempted"] is False
    retained = (tmp_path/"native-preflight.json").read_bytes()
    assert n.main(["--request", str(path), "--evidence", str(evidence)]) == 2
    assert (tmp_path/"native-preflight.json").read_bytes() == retained


@pytest.mark.parametrize("failure", ["occupied", "worker_occupied", "relative"])
def test_report_target_refusal_keeps_existing_evidence_and_records_preflight(tmp_path, monkeypatch, failure):
    value = request(tmp_path)
    path = tmp_path/"native-request.json"
    path.write_text(json.dumps(value))
    evidence = Path("relative-report.json") if failure == "relative" else tmp_path/"native-report.json"
    existing = None
    if failure in ("occupied", "worker_occupied"):
        existing = evidence if failure == "occupied" else tmp_path/"native-report-worker.json"
        existing.write_text('{"retained":"original evidence"}')
    calls = []
    monkeypatch.setattr(n, "aedt_processes", lambda: calls.append("inventory"))
    assert n.main(["--request", str(path), "--evidence", str(evidence)]) == 2
    sidecar = n.read_json(tmp_path/"native-preflight.json")
    assert not calls
    assert sidecar["schema"] == n.PREFLIGHT_SCHEMA and sidecar["request"] == value
    assert sidecar["evidence_path"] == str(evidence) and sidecar["helper_started"] is False
    if existing:
        assert existing.read_text() == '{"retained":"original evidence"}'
