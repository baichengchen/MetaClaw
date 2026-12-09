"""No-launch regressions for Boolean inventory and owned template reuse."""
from __future__ import annotations

import copy
import hashlib
import re
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from simulation.adapters.hfss_construction import geometry
from simulation.adapters.hfss_construction.session import TemplateSession


@pytest.fixture(scope="module")
def backend():
    module = types.ModuleType("geometry_session_test_backend")
    module.__file__ = __file__
    exec(compile(render_hfss_pyaedt_script(), "<active-hfss-helper>", "exec"), module.__dict__)
    return module


def numeric_mm(expression):
    """Decode only the reviewed primitive helper's literal mm expressions."""
    text = str(expression)
    half = re.fullmatch(r"-\(([-+0-9.eE]+)mm\)/2", text)
    if half:
        return -float(half[1]) / 2
    literal = re.fullmatch(r"([-+0-9.eE]+)mm", text)
    if literal:
        return float(literal[1])
    raise AssertionError(f"Unexpected fake-model expression {expression!r}")


class FakeObject:
    def __init__(self, name, bounds, *, sheet=False):
        self.name = name
        self.bounding_box = list(bounds)
        self.material_name = "vacuum"
        self.faces = [types.SimpleNamespace(id=401)] if sheet else []


class FakeModeler:
    def __init__(self, *, final_bounds=None, subtract_result=True, hide_unconsumed_sheet=False):
        self.objects = {}
        self.model_units = "mm"
        self.oeditor = self
        self.subtractions = []
        self.final_bbox_queries = []
        self.final_bounds = final_bounds
        self.subtract_result = subtract_result
        self.hide_unconsumed_sheet = hide_unconsumed_sheet

    @property
    def object_names(self):
        if self.hide_unconsumed_sheet and self.subtractions:
            return [name for name in self.objects if name != "port_sheet"]
        return list(self.objects)

    def __getitem__(self, name):
        return self.objects[name]

    def create_box(self, *, origin, sizes, name):
        start, span = list(map(numeric_mm, origin)), list(map(numeric_mm, sizes))
        obj = FakeObject(name, start + [start[i] + span[i] for i in range(3)])
        self.objects[name] = obj
        return obj

    def create_rectangle(self, *, orientation, origin, sizes, name):
        assert orientation == "XY"
        start, span = list(map(numeric_mm, origin)), list(map(numeric_mm, sizes))
        obj = FakeObject(name, start + [start[0] + span[0], start[1] + span[1], start[2]], sheet=True)
        self.objects[name] = obj
        return obj

    def subtract(self, blank_list, tool_list, *, keep_originals):
        assert keep_originals is False
        self.subtractions.append((blank_list, tool_list, keep_originals))
        if self.subtract_result is True:
            del self.objects[tool_list]
        return self.subtract_result

    def GetObjectBoundingBox(self, name):
        self.final_bbox_queries.append(name)
        if self.final_bounds is not None and name == "body":
            return list(self.final_bounds)
        return self.objects[name].bounding_box


def boolean_input():
    return {
        "units": {"length": "mm"}, "materials": [], "studies": [],
        "frames": [{"id": "world", "parent": None, "transform": {"translation": [0, 0, 0], "scale": [1, 1, 1],
                    "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]}}}],
        "nodes": [
            {"id": "body", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [4, 4, 4]}}, "material_slots": []},
            {"id": "cutout", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []},
            {"id": "port_sheet", "frame": "world", "geometry": {"kind": "plane", "parameters": {"orientation": "XY", "size": [2, 2]}},
             "material_slots": [], "semantic_tags": ["port_sheet"]},
        ],
        "relations": [{"id": "remove_cutout", "kind": "boolean_subtract", "source": "cutout", "target": "body", "properties": {"keep_originals": False}}],
    }


def geometry_context(simir, directory):
    phases = []

    @contextmanager
    def phase(name):
        phases.append(name)
        yield

    return {"frames": {f["id"]: f for f in simir["frames"]}, "length_unit": "mm", "objects": {},
            "materials_by_id": {}, "material_readbacks": {}, "input_dir": directory, "phase": phase,
            "observed_phases": phases}


def test_boolean_subtract_consumed_source_is_excluded_from_measured_inventory(backend, tmp_path):
    source = boolean_input()
    unchanged = copy.deepcopy(source)
    hfss = types.SimpleNamespace(modeler=FakeModeler())
    ctx = geometry_context(source, tmp_path)
    report = geometry.apply(hfss, source, backend, ctx)
    # These calls pass through the active generated Boolean helper, whose
    # contract removes consumed source IDs from the objects-by-node mapping.
    assert hfss.modeler.subtractions == [("body", "cutout", False)]
    assert set(ctx["objects"]) == {"body", "port_sheet"}
    assert hfss.modeler.final_bbox_queries == ["body", "port_sheet"]
    assert report["geometry_booleans"][0]["source_consumed"] is True
    assert report["measured_geometry"]["boolean_consumed_node_ids"] == ["cutout"]
    assert report["measured_geometry"]["objects"] == [
        {"name": "body", "node_id": "body", "bounds": [-2, -2, -2, 2, 2, 2], "semantic_tags": []},
        {"name": "port_sheet", "node_id": "port_sheet", "bounds": [-1, -1, 0, 1, 1, 0], "semantic_tags": ["port_sheet"], "face_ids": [401]},
    ]
    # Creation evidence still records both operands; post-Boolean evidence
    # explicitly records only surviving native objects.
    assert [r["node_id"] for r in report["geometry_readback"]] == ["body", "cutout", "port_sheet"]
    assert source == unchanged


@pytest.mark.parametrize("bounds,match", [([float("nan"), -2, -2, 2, 2, 2], "Invalid native bounds"),
                                          ([3, -2, -2, 2, 2, 2], "Reversed native bounds")])
def test_post_boolean_measurement_rejects_invalid_native_bounds(backend, tmp_path, bounds, match):
    simir = boolean_input()
    hfss = types.SimpleNamespace(modeler=FakeModeler(final_bounds=bounds))
    with pytest.raises(RuntimeError, match=match):
        geometry.apply(hfss, simir, backend, geometry_context(simir, tmp_path))


def test_failed_boolean_does_not_advance_to_successful_measurement(backend, tmp_path):
    simir = boolean_input()
    hfss = types.SimpleNamespace(modeler=FakeModeler(subtract_result=False))
    ctx = geometry_context(simir, tmp_path)
    with pytest.raises(RuntimeError, match="subtract did not return literal True"):
        geometry.apply(hfss, simir, backend, ctx)
    assert "measured_geometry" not in ctx
    assert hfss.modeler.final_bbox_queries == []


def test_unexpected_missing_survivor_is_not_silently_treated_as_consumed(backend, tmp_path):
    simir = boolean_input()
    hfss = types.SimpleNamespace(modeler=FakeModeler(hide_unconsumed_sheet=True))
    ctx = geometry_context(simir, tmp_path)
    with pytest.raises(RuntimeError, match="Mapped surviving object 'port_sheet' is missing"):
        geometry.apply(hfss, simir, backend, ctx)
    assert "port_sheet" in ctx["objects"]
    assert "cutout" not in ctx["objects"]
    assert "measured_geometry" not in ctx


class FakeDesktop:
    def __init__(self, pid=9123):
        self.aedt_process_id = pid
        self.port = 50123
        self.odesktop = self
        self.opens = []

    def OpenProject(self, path):
        contents = Path(path).read_bytes()
        name = f"OpenedProject{len(self.opens) + 1}"
        self.opens.append({"path": path, "bytes": contents, "project_name": name})
        return types.SimpleNamespace(GetName=lambda: name)


class FreshWrapperFactory:
    def __init__(self, pid=9123):
        self.pid = pid
        self.calls = []
        self.wrappers = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        app = types.SimpleNamespace(desktop_class=types.SimpleNamespace(aedt_process_id=self.pid),
                                    material_cache={}, geometry_cache={}, port_cache={})
        self.wrappers.append(app)
        return app


def template_fixture(tmp_path):
    raw = b"$begin 'AnsoftProject'\n\tName='NativeBlankTemplate'\n$end 'AnsoftProject'\n"
    template = tmp_path / "verified_template.aedt"
    template.write_bytes(raw)
    return template, raw, hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize('runtime_version', ['2024.2', '2025.2'])
def test_template_session_reuses_owned_desktop_with_independent_exact_copies_and_caches(tmp_path, runtime_version):
    template, raw, digest = template_fixture(tmp_path)
    desktop, factory = FakeDesktop(), FreshWrapperFactory()
    session = TemplateSession(desktop, factory, template, digest, 9123,
        **({'version': runtime_version} if runtime_version != '2024.2' else {}))
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    app1, timing1 = session.open_design(first, solution_type="Modal")
    app1.material_cache["copper"] = {"conductivity": 58e6}
    app1.geometry_cache["body"] = [1, 2, 3]
    app1.port_cache["P1"] = {"modes": 1}
    first_cache = copy.deepcopy((app1.material_cache, app1.geometry_cache, app1.port_cache))
    app2, timing2 = session.open_design(second, solution_type="Terminal")
    assert app1 is not app2
    assert (app2.material_cache, app2.geometry_cache, app2.port_cache) == ({}, {}, {})
    assert (app1.material_cache, app1.geometry_cache, app1.port_cache) == first_cache
    assert (first / "seed.aedt").read_bytes() == raw == (second / "seed.aedt").read_bytes() == template.read_bytes()
    assert desktop.opens[0]["path"] != desktop.opens[1]["path"]
    for index, solution in enumerate(("Modal", "Terminal")):
        assert factory.calls[index] == {
            "version": runtime_version, "project": desktop.opens[index]["project_name"], "design": "Model",
            "solution_type": solution, "non_graphical": True, "new_desktop": False, "close_on_exit": False,
            "machine": "127.0.0.1", "port": 50123, "aedt_process_id": 9123,
        }
    for timing in (timing1, timing2):
        assert timing["template_sha256"] == digest
        assert timing["native_design_insert_performed"] is False
        assert all(timing[key] >= 0 for key in ("template_open_seconds", "project_wrapper_seconds", "template_copy_open_bind_seconds"))
    # A working seed can change independently of both the source template and
    # another job's seed. They are copies, not shared mutable links.
    (first / "seed.aedt").write_bytes(b"per-model working change")
    assert template.read_bytes() == raw == (second / "seed.aedt").read_bytes()


def test_changed_template_rejected_before_seed_copy_or_project_open(tmp_path):
    template, raw, digest = template_fixture(tmp_path)
    desktop, factory = FakeDesktop(), FreshWrapperFactory()
    session = TemplateSession(desktop, factory, template, digest, 9123)
    directory = tmp_path / "job"
    directory.mkdir()
    template.write_bytes(raw.replace(b"NativeBlankTemplate", b"ChangedTemplateName"))
    with pytest.raises(RuntimeError, match="template bytes changed"):
        session.open_design(directory, solution_type="Modal")
    assert not (directory / "seed.aedt").exists()
    assert desktop.opens == [] and factory.calls == []


def test_preexisting_seed_is_preserved_and_rejected(tmp_path):
    template, _, digest = template_fixture(tmp_path)
    desktop, factory = FakeDesktop(), FreshWrapperFactory()
    session = TemplateSession(desktop, factory, template, digest, 9123)
    directory = tmp_path / "job"
    directory.mkdir()
    seed = directory / "seed.aedt"
    seed.write_bytes(b"existing user work")
    with pytest.raises(FileExistsError, match="already exists"):
        session.open_design(directory, solution_type="Modal")
    assert seed.read_bytes() == b"existing user work"
    assert desktop.opens == [] and factory.calls == []


def test_template_session_rechecks_desktop_ownership_before_each_open(tmp_path):
    template, _, digest = template_fixture(tmp_path)
    desktop, factory = FakeDesktop(), FreshWrapperFactory()
    session = TemplateSession(desktop, factory, template, digest, 9123)
    directory = tmp_path / "job"
    directory.mkdir()
    desktop.aedt_process_id = 9999
    with pytest.raises(RuntimeError, match="ownership changed"):
        session.open_design(directory, solution_type="Modal")
    assert not (directory / "seed.aedt").exists()
    assert desktop.opens == [] and factory.calls == []


def test_wrong_wrapper_desktop_is_rejected_after_bind(tmp_path):
    template, _, digest = template_fixture(tmp_path)
    desktop, factory = FakeDesktop(), FreshWrapperFactory(pid=9999)
    session = TemplateSession(desktop, factory, template, digest, 9123)
    directory = tmp_path / "job"
    directory.mkdir()
    with pytest.raises(RuntimeError, match="unexpected Desktop"):
        session.open_design(directory, solution_type="Modal")
    assert len(desktop.opens) == len(factory.calls) == 1


def test_template_session_does_not_create_unspecified_working_directories(tmp_path):
    template, _, digest = template_fixture(tmp_path)
    desktop, factory = FakeDesktop(), FreshWrapperFactory()
    session = TemplateSession(desktop, factory, template, digest, 9123)
    directory = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        session.open_design(directory, solution_type="Modal")
    assert not directory.exists()
    assert desktop.opens == [] and factory.calls == []
