"""Model-facing geometry tools over a draft (scripted calls; no model, no solve)."""
import json

import pytest

from metaclaw_core import geometry as g, materials
from metaclaw_core.geometry import assistant_tools as T, drafts
from metaclaw_core.tool_schema import validate


class NoKernel:
    """A geometry service whose kernel is absent."""

    def available(self):
        return False


@pytest.fixture
def box(tmp_path):
    store = drafts.DraftStore(tmp_path)
    return T.Toolbox(store, store.create("ms")["id"], NoKernel())


def ok(result):
    assert result["status"] == "ok", result["summary"]
    assert len(result["summary"]) <= T.SUMMARY_LIMIT
    return result


GROUND = {"part": "ground", "role": "conductor", "material": "copper",
          "points_mm": [[0, 0], [20, 0], [20, 10], [0, 10]], "z0_mm": -0.035, "height_mm": 0.035}
SUBSTRATE = {"part": "substrate", "role": "dielectric", "material": "ro4350", "min_mm": [0, 0, 0],
             "size_mm": [20, 10, 0.508]}
TRACE = {"part": "trace", "role": "conductor", "material": "copper", "points_mm": [[0, 5], [20, 5]],
         "width_mm": 1.1, "z0_mm": 0.508, "thickness_mm": 0.035}


def step_fits(surface, step):
    """The host's parse_step in short: one branch per tool or reply, arguments against the tool schema."""
    branches = {b["properties"]["tool"]["enum"][0]: b for b in surface["step_schema"]["anyOf"]}
    branch = branches[step["tool"]]
    if set(step) - set(branch["properties"]):
        return False
    if step["tool"] == "reply":
        return isinstance(step.get("message"), str) and bool(step["message"].strip())
    return validate(branch["properties"]["arguments"], step.get("arguments", {})) == []


def test_tool_surface_is_ordered_text_the_host_accepts(box):
    surface = box.tools({"features": ["finish", "unknown"]})
    assert surface["features"] == [] and surface["schema"] == T.TOOLS_SCHEMA and "accepts_edits" not in surface
    names = [t["name"] for t in surface["tools"]]
    assert names[:4] == ["list_materials", "list_parts", "describe_part", "model_summary"] and len(names) == 19
    for tool in surface["tools"]:
        assert json.loads(tool["parameters_text"]) == tool["parameters"]
    add_box = next(t for t in surface["tools"] if t["name"] == "add_box")
    text = add_box["parameters_text"]
    assert text.index('"part"') < text.index('"role"') < text.index('"material"') < text.index('"min_mm"') \
        < text.index('"size_mm"')
    assert add_box["parameters"]["properties"]["material"]["enum"] == materials.ids()
    step = json.loads(surface["step_schema_text"])
    assert step == surface["step_schema"] and len(step["anyOf"]) == len(names) + 1
    assert all(list(b["properties"])[0] == "tool" for b in step["anyOf"])
    assert step_fits(surface, {"tool": "add_box", "arguments": SUBSTRATE})
    assert step_fits(surface, {"tool": "reply", "message": "Done."})
    assert not step_fits(surface, {"tool": "add_box", "arguments": {**SUBSTRATE, "material": "unobtainium"}})
    assert "Nothing is solved or exported by a tool." in surface["guidance_text"]
    assert "add_trace" in surface["catalog_text"] and "arguments schema:" in surface["catalog_text"]
    assert "no parts yet" in surface["context"]["text"] and "not available" in surface["context"]["text"]
    with pytest.raises(T.ToolError):
        box.tools({"board": 1})


def test_read_tools(box):
    expected = json.loads(materials.PATH.read_text(encoding="utf-8"))["materials"]
    assert ok(box.call("list_materials"))["result"]["materials"] == expected
    rows = ok(box.call("list_materials", {"category": "conductor"}))
    assert [r["id"] for r in rows["result"]["materials"]] == materials.ids("conductor")
    assert "conductivity 5.8e+07 S/m" in rows["summary"]
    assert [r["id"] for r in ok(box.call("list_materials", {"name_contains": "4350"}))["result"]["materials"]] == ["ro4350"]
    ok(box.call("add_box", SUBSTRATE))
    ok(box.call("add_trace", TRACE))
    parts = ok(box.call("list_parts", {"role": "conductor"}))
    assert [p["id"] for p in parts["result"]["parts"]] == ["trace"]
    described = ok(box.call("describe_part", {"part": "trace"}))
    assert described["result"]["kind"] == "trace" and described["result"]["fields"] == ["width", "z0", "thickness"]
    assert "width 1.1 mm" in described["summary"] and "y 4.45 to 5.55" in described["summary"]
    summary = ok(box.call("model_summary"))
    assert summary["result"]["by_role"] == {"dielectric": 1, "conductor": 1}
    assert summary["result"]["bounds_mm"] == [0, 0, 0, 20, 10, 0.543] and "not available" in summary["summary"]


def test_add_tools_and_their_refusals(box):
    ok(box.call("add_cylinder", {"part": "via", "role": "conductor", "material": "pec", "base_mm": [1, 1, 0],
                                 "radius_mm": 0.2, "height_mm": 0.5, "axis": "z"}))
    ok(box.call("add_sphere", {"part": "ball", "role": "dielectric", "material": "teflon", "center_mm": [5, 5, 5],
                               "radius_mm": 1}))
    ok(box.call("add_prism", GROUND))
    wire = ok(box.call("add_wire", {"part": "w", "role": "conductor", "material": "gold",
                                    "points_mm": [[0, 0, 1], [3, 0, 1], [3, 3, 1]], "radius_mm": 0.1}))
    assert wire["revision"] == 4 and wire["changed"]
    refusals = [
        ({"part": "x", "role": "dielectric", "material": "copper", "min_mm": [0, 0, 0], "size_mm": [1, 1, 1]},
         "a dielectric needs a material that is not a conductor"),
        ({"part": "x", "role": "conductor", "material": "ro4350", "min_mm": [0, 0, 0], "size_mm": [1, 1, 1]},
         "a conductor needs a conductor material"),
        ({"part": "x", "role": "conductor", "material": "unobtainium", "min_mm": [0, 0, 0], "size_mm": [1, 1, 1]},
         "arguments.material must be one of"),
        ({"part": "x", "role": "conductor", "material": "pec", "min_mm": [0, 0, 0], "size_mm": [0, 1, 1]},
         "arguments.size_mm[0] must be a number from 0.0001"),
        ({"part": "x", "role": "conductor", "material": "pec", "min_mm": [0, 0], "size_mm": [1, 1, 1]},
         "arguments.min_mm must have 3 to 3 items"),
        ({"part": "via", "role": "conductor", "material": "pec", "min_mm": [0, 0, 0], "size_mm": [1, 1, 1]},
         "a part 'via' already exists"),
        ({"part": "bad id", "role": "conductor", "material": "pec", "min_mm": [0, 0, 0], "size_mm": [1, 1, 1]},
         "must match"),
        ({"part": "x", "role": "conductor", "material": "pec", "min_mm": [0, 0, "a"], "size_mm": [1, 1, 1]},
         "must be a number"),
    ]
    for arguments, text in refusals:
        result = box.call("add_box", arguments)
        assert result["status"] == "invalid_arguments" and text in result["summary"], result["summary"]
        assert not result["changed"] and result["revision"] == 4
    assert "encloses no area" in box.call("add_prism", {**GROUND, "part": "flat",
                                                        "points_mm": [[0, 0], [1, 1], [2, 2]]})["summary"]
    assert "160 degrees" in box.call("add_wire", {"part": "w2", "role": "conductor", "material": "pec",
                                                  "points_mm": [[0, 0, 0], [1, 0, 0], [0, 0.01, 0]],
                                                  "radius_mm": 0.1})["summary"]
    assert "folds back" in box.call("add_trace", {**TRACE, "part": "t2", "points_mm": [[0, 0], [1, 0], [0, 0]]})["summary"]
    assert box.call("add_boxx", {})["status"] == "unknown_tool"
    assert "Did you mean add_box?" in box.call("add_boxx", {})["summary"]


def test_change_tools(box):
    for name, args in (("add_prism", GROUND), ("add_box", SUBSTRATE), ("add_trace", TRACE)):
        ok(box.call(name, args))
    assert "ro4350 -> fr4_epoxy" in ok(box.call("set_material", {"part": "substrate", "material": "fr4_epoxy"}))["summary"]
    assert "a dielectric needs" in box.call("set_material", {"part": "substrate", "material": "silver"})["summary"]
    sized = ok(box.call("set_dimension", {"part": "substrate", "field": "size_z", "value_mm": 0.8}))
    assert "size_z 0.508 mm -> 0.8 mm" in sized["summary"]
    assert "its fields are min_x" in box.call("set_dimension", {"part": "substrate", "field": "width",
                                                                 "value_mm": 1})["summary"]
    assert "must be at least 0.0001 mm" in box.call("set_dimension", {"part": "substrate", "field": "size_x",
                                                                       "value_mm": -1})["summary"]
    moved = ok(box.call("move_part", {"part": "trace", "by_mm": [0, 1, 0.292]}))
    assert "now x 0 to 20, y 5.45 to 6.55, z 0.8 to 0.835 mm" in moved["summary"]
    assert box.draft()["parts"][2]["source"]["points_mm"] == [[0, 6], [20, 6]]
    ok(box.call("set_dimension", {"part": "trace", "field": "width", "value_mm": 1.5}))
    assert box.draft()["parts"][2]["shape"]["points"][0] == [0.0, 5.25]
    rotated = ok(box.call("rotate_part", {"part": "ground", "about_mm": [0, 0, 0], "axis": "z", "angle_deg": 90}))
    assert "set_dimension no longer applies" in rotated["summary"]
    assert "combined or rotated" in box.call("describe_part", {"part": "ground"})["summary"]
    assert "set_dimension changes only" in box.call("set_dimension", {"part": "ground", "field": "z0",
                                                                       "value_mm": 0})["summary"]
    renamed = ok(box.call("rename_part", {"part": "ground", "new_id": "gnd"}))
    assert "Renamed ground to gnd" in renamed["summary"]
    assert "already exists" in box.call("rename_part", {"part": "gnd", "new_id": "trace"})["summary"]
    ok(box.call("add_cylinder", {"part": "hole", "role": "conductor", "material": "pec", "base_mm": [10, 2, -1],
                                 "radius_mm": 0.5, "height_mm": 3, "axis": "z"}))
    assert "base and others" in box.call("combine_parts", {"part": "c", "operation": "union", "base": "gnd",
                                                           "others": ["gnd"]})["summary"]
    combined = ok(box.call("combine_parts", {"part": "substrate", "operation": "difference", "base": "substrate",
                                             "others": ["hole"]}))
    assert "the inputs were removed" in combined["summary"]
    parts = {p["id"]: p for p in box.draft()["parts"]}
    assert set(parts) == {"gnd", "substrate", "trace"} and parts["substrate"]["shape"]["op"] == "difference"
    assert parts["substrate"]["material"] == "fr4_epoxy" and parts["substrate"]["role"] == "dielectric"
    removed = ok(box.call("remove_part", {"part": "gnd"}))
    assert "2 parts remain" in removed["summary"]
    unknown = box.call("move_part", {"part": "substrat", "by_mm": [0, 0, 1]})
    assert unknown["status"] == "invalid_arguments" and "closest ids: substrate" in unknown["summary"]
    g.BrepModel.from_dict(drafts.export(box.draft()))


def test_microstrip_session_width_change_undo_and_export(box):
    """A scripted session as a model would drive it: build, change the width, undo, export."""
    revisions = [ok(box.call(name, args))["revision"] for name, args in
                 (("add_prism", GROUND), ("add_box", SUBSTRATE), ("add_trace", TRACE))]
    assert revisions == [1, 2, 3]
    changed = ok(box.call("set_dimension", {"part": "trace", "field": "width", "value_mm": 1.4}))
    assert changed["summary"].startswith("Draft revision 4 written (was 3).")
    assert "width 1.1 mm -> 1.4 mm" in changed["summary"]
    assert box.draft()["parts"][2]["source"]["width_mm"] == 1.4
    undone = box.store.undo(box.model_id)
    assert undone == {"undone": 4, "undone_change": undone["undone_change"], "revision": 3}
    trace = box.draft()["parts"][2]
    assert trace["source"]["width_mm"] == 1.1 and trace["shape"] == g.trace([(0, 5), (20, 5)], 1.1, 0.508, 0.035)
    document = box.store.document(box.model_id)
    model = g.BrepModel.from_dict(document)
    assert [p["id"] for p in model.parts] == ["ground", "substrate", "trace"]
    assert model.materials["ro4350"] == materials.model_record("ro4350")
    assert model.materials["copper"] == materials.model_record("copper")
    assert box.call("check_model")["result"]["problems"] == []


def test_check_model_without_the_kernel_runs_the_pure_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("METACLAW_GEOMETRY_PYTHON", str(tmp_path / "no-python.exe"))
    store = drafts.DraftStore(tmp_path)
    box = T.Toolbox(store, store.create()["id"])          # the real service: its interpreter is absent
    ok(box.call("add_box", SUBSTRATE))
    ok(box.call("add_box", {**SUBSTRATE, "part": "metal", "role": "conductor", "material": "copper",
                            "min_mm": [5, 5, 0.25]}))
    result = ok(box.call("check_model"))
    assert result["result"]["kernel"]["ran"] is False and result["result"]["kernel"]["available"] is False
    assert "Only the pure-Python checks ran: no interpreter with usd_brep was found" in result["summary"]
    assert "bounding boxes of substrate (ro4350) and metal (copper) overlap" in result["summary"]
    assert "not proof" in result["summary"] and result["result"]["problems"] == []
    empty = T.Toolbox(store, store.create()["id"])
    assert "the model has no parts" in ok(empty.call("check_model"))["summary"]


def test_check_draft_reports_bad_stored_parts():
    draft = {"name": "bad", "parts": [
        {"id": "a", "role": "dielectric", "material": "copper", "shape": g.box((0, 0, 0), (1, 1, 1))},
        {"id": "a", "role": "conductor", "material": "pec", "shape": {"op": "box", "min": [0, 0, 0],
                                                                      "size": [0, 1, 1]}}]}
    report = T.check_draft(draft, NoKernel())
    assert any("duplicate part id" in p for p in report["problems"])
    assert any("must be positive" in p for p in report["problems"])
    assert any("a dielectric needs" in p for p in report["problems"])


@pytest.mark.skipif(g.geometry_python() is None, reason="no interpreter with usd_brep")
def test_check_model_builds_with_the_kernel(tmp_path):
    store = drafts.DraftStore(tmp_path)
    box = T.Toolbox(store, store.create()["id"])
    for name, args in (("add_prism", GROUND), ("add_box", SUBSTRATE), ("add_trace", TRACE)):
        ok(box.call(name, args))
    result = ok(box.call("check_model"))
    kernel = result["result"]["kernel"]
    assert kernel["ran"] and kernel["refused"] is None, result["summary"]
    volumes = {p["id"]: p["volume_mm3"] for p in kernel["parts"]}
    assert abs(volumes["substrate"] - 20 * 10 * 0.508) < 1e-6 and abs(volumes["trace"] - 20 * 1.1 * 0.035) < 1e-6
    assert "CAD kernel built every part" in result["summary"]
