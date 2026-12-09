"""Assistant read tools over materials and named parts (SOL-004): list_materials, list_parts, describe_part."""
import json

import pytest

pytest.importorskip("shapely", reason="Board assistant tools require shapely")

from metaclaw_board import assistant_tools as A, brep, materials as M
from metaclaw_board.service import BoardService

from . import edit_boards as EB
from .test_assistant_tools import RF, _uploaded

EARLIER = ["describe_selection", "list_nets", "list_components", "net_line_details", "plan_impedance_target",
           "plan_track_width", "plan_mounting_holes_per_edge", "check_candidate", "explain_limits",
           "list_revisions", "compare_revisions"]
NEW = ["list_materials", "list_parts", "describe_part"]


@pytest.fixture
def board(tmp_path):
    call = _uploaded(BoardService(tmp_path / "data", kicad_cli=False), EB.write(tmp_path).read_bytes())
    yield call
    call.svc.close()


def _ok(out):
    assert out["status"] == "ok", out["summary"]
    assert out["candidate"] is None and out["summary_stands_alone"] is False
    assert len(out["summary"]) <= A.SUMMARY_LIMIT
    return out


def test_new_tools_follow_the_earlier_ones_and_change_nothing(board):
    for features in ([], ["finish"]):
        tools = board("assistant-tools", {"selection": RF, "features": features})["tools"]
        names = [t["name"] for t in tools]
        # Later tools (WEB-041 ports) follow these; their own test pins them.
        assert names[:len(EARLIER)] == EARLIER and names[len(EARLIER):len(EARLIER) + len(NEW)] == NEW
        for t in tools[len(EARLIER):len(EARLIER) + len(NEW)]:
            assert t["produces_candidate"] is False and t.get("finish", False) is False
            assert t["parameters_text"] == A.ordered_text(t["parameters"]) and not t["parameters"]["required"]
    rows = {t["name"]: t for t in A.tool_definitions(["F.Cu", "B.Cu"])}
    assert list(rows["list_materials"]["parameters"]["properties"]) == ["catalogue", "category", "name_contains"]
    assert rows["list_materials"]["parameters"]["properties"]["category"]["enum"] == list(M.catalogue.CATEGORIES)
    assert list(rows["list_parts"]["parameters"]["properties"]) == ["net", "layer", "kind", "limit"]
    assert list(rows["describe_part"]["parameters"]["properties"]) == ["id", "net", "layer"]


def test_list_materials_board_stack_and_catalogue(board):
    out = _ok(board.tool("list_materials"))
    assert "'FR4' -> catalogue fr4_epoxy" in out["summary"]
    assert "epsilon r differs: file 4.2, catalogue 4.4" in out["summary"] and "not applied" in out["summary"]
    assert out["result"]["source"] == "board" and out["result"]["assumed"] is False
    expected = json.loads(M.catalogue.PATH.read_text(encoding="utf-8"))["materials"]
    assert _ok(board.tool("list_materials", {"catalogue": True}))["result"]["materials"] == expected
    listed = _ok(board.tool("list_materials", {"name_contains": "rogers"}))
    assert [r["id"] for r in listed["result"]["materials"]] == ["ro4003", "ro4350", "rt5880"]
    conductors = _ok(board.tool("list_materials", {"catalogue": True, "category": "conductor"}))
    assert "copper (copper, conductor): conductivity 5.8e+07 S/m" in conductors["summary"]
    bad = board.tool("list_materials", {"category": "metal"})
    assert bad["status"] == "invalid_arguments" and '"dielectric"' in bad["summary"]


def test_list_parts_filters_and_refusals(board):
    out = _ok(board.tool("list_parts"))
    assert out["result"]["total"] == 5 and "frame: mm" in out["summary"]
    assert [p["id"] for p in out["result"]["parts"]] == ["cu.F.Cu.AUX", "cu.F.Cu.GND", "cu.F.Cu.RF", "cu.B.Cu.GND",
                                                         "die.dielectric_1"]
    assert [p["id"] for p in _ok(board.tool("list_parts", {"net": "GND"}))["result"]["parts"]] == \
        ["cu.F.Cu.GND", "cu.B.Cu.GND"]
    assert [p["id"] for p in _ok(board.tool("list_parts", {"kind": "dielectric"}))["result"]["parts"]] == \
        ["die.dielectric_1"]
    assert _ok(board.tool("list_parts", {"layer": "dielectric 1"}))["result"]["total"] == 1
    limited = _ok(board.tool("list_parts", {"layer": "F.Cu", "limit": 2}))
    assert limited["result"]["total"] == 3 and len(limited["result"]["parts"]) == 2 and "(showing 2)" in limited["summary"]
    for args, text in (({"net": "RFX"}, "closest names: RF"), ({"layer": "F.Cux"}, "layers with parts: F.Cu"),
                       ({"kind": "pad"}, "must be one of"), ({"limit": 99}, "from 1 to 50")):
        bad = board.tool("list_parts", args)
        assert bad["status"] == "invalid_arguments" and text in bad["summary"], bad["summary"]


def test_describe_part_by_id_and_by_net_and_layer(board):
    by_id = _ok(board.tool("describe_part", {"id": "cu.F.Cu.RF"}))
    by_net = _ok(board.tool("describe_part", {"net": "RF", "layer": "F.Cu"}))
    assert by_id["summary"] == by_net["summary"] and by_id["result"]["id"] == "cu.F.Cu.RF"
    text = by_id["summary"]
    assert "copper of net RF on F.Cu" in text and "conductivity 5.8e+07 S/m" in text and "catalogue" in text
    assert "thickness 0.035 mm" in text and "2 track segment(s) on F.Cu" in text and "J1.1" in text
    assert "z 0.535 to 0.57 mm" in text and "area 16.5 mm2" in text
    die = _ok(board.tool("describe_part", {"id": "die.dielectric_1"}))["summary"]
    assert "eps_r 4.2, loss tangent 0.02 from the board file" in die and "resolves to catalogue fr4_epoxy" in die
    for args, text in (({"id": "cu.F.Cu.R"}, "closest ids: cu.F.Cu.RF"), ({}, "pass id"),
                       ({"net": "RF"}, "pass id"), ({"id": "cu.F.Cu.RF", "net": "RF"}, "pass id alone"),
                       ({"net": "AUX", "layer": "B.Cu"}, "has no copper on B.Cu; it has copper on F.Cu")):
        bad = board.tool("describe_part", args)
        assert bad["status"] == "invalid_arguments" and text in bad["summary"], bad["summary"]


def test_parts_index_is_built_once_per_revision(board, monkeypatch):
    calls = []
    real = brep.board_model
    monkeypatch.setattr(brep, "board_model", lambda *a, **k: calls.append(1) or real(*a, **k))
    for _ in range(2):
        _ok(board.tool("list_parts"))
        _ok(board.tool("describe_part", {"id": "cu.F.Cu.RF"}))
    assert len(calls) == 1


def test_tools_refuse_without_the_catalogue(board, monkeypatch):
    monkeypatch.setattr(M, "catalogue", None)
    for name in NEW:
        out = board.tool(name, {"id": "cu.F.Cu.RF"} if name == "describe_part" else {})
        assert out["status"] == "refused" and M.UNAVAILABLE in out["summary"]
