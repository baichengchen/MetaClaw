"""WBA1 tool surface: definitions, ordered schema text, validation, results, scripted demos."""
import inspect
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board assistant tools require numpy")
pytest.importorskip("shapely", reason="Board assistant tools require shapely")

from metaclaw_board import assistant_tools as A, checks, service as service_module
from metaclaw_board.service import BoardService

from . import edit_boards as EB
from .scripted_planner import ScriptedPlannerForTests

CLI = checks.find_kicad_cli()
needs_kicad = pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")
BOARD = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
needs_board = pytest.mark.skipif(not BOARD.is_file(), reason=f"read-only real board {BOARD} is absent")
TOOL_NAMES = ["describe_selection", "list_nets", "list_components", "net_line_details", "plan_impedance_target",
              "plan_track_width", "plan_mounting_holes_per_edge", "check_candidate", "explain_limits",
              "list_revisions", "compare_revisions", "list_materials", "list_parts", "describe_part",
              "list_ports", "plan_add_port", "plan_edit_port", "plan_remove_port"]          # WEB-041 port tools last
RF = {"kind": "net", "id": "RF", "layer": "F.Cu"}


def _uploaded(svc, raw):
    up = svc.dispatch("POST", "/api/board/boards", raw, "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/"

    def call(op, body=None):
        return svc.dispatch("POST", route + op, json.dumps(body or {}).encode(), "application/json")

    def tool(name, arguments=None, selection=RF, **extra):
        body = {"tool": name, "arguments": {} if arguments is None else arguments, **extra}
        if selection is not None:
            body["selection"] = selection
        return call("assistant-call", body)
    call.tool, call.svc, call.id = tool, svc, up["id"]
    return call


@pytest.fixture
def board(tmp_path):
    return _uploaded(BoardService(tmp_path / "data", kicad_cli=False), EB.write(tmp_path).read_bytes())


def keys_in_order(text):
    """Every object's key list, in document order, as parsed from ``text``."""
    seen = []
    json.loads(text, object_pairs_hook=lambda pairs: seen.append([k for k, _ in pairs]) or dict(pairs))
    return seen


# ---- definitions and ordered text ------------------------------------------------

def test_ordered_text_keeps_declared_order_and_is_deterministic():
    schema = {"type": "object", "properties": {"zeta": {"type": "number", "minimum": 0.5},
                                               "alpha": {"type": "string", "enum": ["b", "a"]},
                                               "mid": {"type": "array", "items": {"type": "integer"}}},
              "required": ["zeta"], "additionalProperties": False}
    text = A.ordered_text(schema)
    assert text == A.ordered_text(json.loads(text)) and json.loads(text) == schema
    assert text.index('"zeta"') < text.index('"alpha"') < text.index('"mid"')
    assert text != json.dumps(schema, sort_keys=True, separators=(",", ":"))
    assert keys_in_order(text)[-1] == ["type", "properties", "required", "additionalProperties"]
    assert ["zeta", "alpha", "mid"] in keys_in_order(text)
    assert A.ordered_text({"a": [1, 2.5, True, None, "\u03a9"]}) == '{"a":[1,2.5,true,null,"\\u03a9"]}'
    for bad in ({"a": {1, 2}}, {"a": float("nan")}):
        with pytest.raises((TypeError, ValueError)):
            A.ordered_text(bad)


def test_tool_definitions_and_step_schema(board):
    out = board("assistant-tools", {"selection": RF})
    assert out["schema"] == A.TOOLS_SCHEMA and out["accepts_edits"] is False
    tools = out["tools"]
    assert [t["name"] for t in tools] == TOOL_NAMES
    assert not any("accept" in t["name"] or "apply" in t["name"] or "write" in t["name"] for t in tools)
    for t in tools:
        assert json.loads(t["parameters_text"]) == t["parameters"]
        assert t["parameters_text"] == A.ordered_text(t["parameters"])
        order = list(t["parameters"]["properties"])
        assert keys_in_order(t["parameters_text"])[-1] == ["type", "properties", "required", "additionalProperties"]
        if order:
            assert order in keys_in_order(t["parameters_text"])
        assert t["produces_candidate"] == t["name"].startswith("plan_")
        assert 40 < len(t["description"]) < 600
    imp = next(t for t in tools if t["name"] == "plan_impedance_target")["parameters"]
    assert list(imp["properties"]) == ["target_ohm", "net", "layer", "segments", "zones"]
    assert imp["required"] == ["target_ohm"] and imp["properties"]["layer"]["enum"] == ["F.Cu", "B.Cu"]
    step = json.loads(out["step_schema_text"])
    assert step == out["step_schema"] and len(step["anyOf"]) == len(tools) + 1
    for branch, name in zip(step["anyOf"], TOOL_NAMES + ["reply"]):
        assert list(branch["properties"])[0] == "tool" and branch["properties"]["tool"]["enum"] == [name]
    assert out["step_schema_text"] == A.ordered_text(out["step_schema"])
    # Deterministic: a second request renders byte-identical text.
    assert board("assistant-tools", {"selection": RF})["step_schema_text"] == out["step_schema_text"]
    ctx = out["context"]
    assert ctx["selection"]["valid"] and ctx["outline_edges"] == 8
    assert "8 straight edges" in ctx["text"] and "net RF on layer F.Cu" in ctx["text"]
    assert "never write the board file" in out["guidance_text"].replace("You never", "never")
    caps = board.svc.dispatch("GET", "/api/board/capabilities", b"", "")
    assert caps["assistant"]["routes"] == ["assistant-tools", "assistant-call"] and not caps["assistant"]["accepts_edits"]
    with pytest.raises(service_module.RequestError):
        board("assistant-tools", {"selection": RF, "other": 1})


# ---- selection -------------------------------------------------------------------

def test_selection_context_is_validated_against_the_board(board):
    sel = lambda s: board.tool("list_revisions", selection=s)["selection"]
    assert sel(RF)["valid"] and sel(RF)["net"] == "RF"
    assert sel(None)["kind"] is None and sel(None)["valid"]
    track = sel({"kind": "track", "id": EB.RF_SEG2})
    assert track["valid"] and (track["net"], track["layer"]) == ("RF", "F.Cu")
    bad = {"selected net 'NOPE' is not on this board": {"kind": "net", "id": "NOPE"},
           "has no tracks on B.Cu": {"kind": "net", "id": "RF", "layer": "B.Cu"},
           "is not a copper layer": {"kind": "net", "id": "RF", "layer": "F.SilkS"},
           "kind must be one of": {"kind": "pin", "id": "x"},
           "unknown field(s) colour": {"kind": "net", "id": "RF", "colour": "red"},
           "is on F.Cu, not B.Cu": {"kind": "track", "id": EB.RF_SEG1, "layer": "B.Cu"},
           "selected component 'no-such-id'": {"kind": "component", "id": "no-such-id"},
           "selected via 'no-such-via'": {"kind": "via", "id": "no-such-via"}}
    for expected, value in bad.items():
        got = sel(value)
        assert not got["valid"] and any(expected in p for p in got["problems"]), (expected, got)
        assert expected in got["text"]
    # A tool that defaults from an invalid selection says so instead of guessing.
    out = board.tool("plan_impedance_target", {"target_ohm": 50}, selection={"kind": "net", "id": "NOPE"})
    assert out["status"] == "invalid_arguments" and "selection is not valid" in out["summary"]
    assert board.tool("describe_selection", selection={"kind": "net", "id": "NOPE"})["status"] == "invalid_selection"
    rows = board.svc.app(board.id).assistant.objects()[0]
    r1 = next(c for c in rows if c["reference"] == "R1")
    described = board.tool("describe_selection", selection={"kind": "component", "id": r1["id"]})
    assert described["status"] == "ok" and "R1" in described["summary"] and "AUX" in described["summary"]


# ---- argument errors are results -------------------------------------------------

@pytest.mark.parametrize("tool,arguments,expected", [
    ("plan_impedance_target", {}, "target_ohm is required"),
    ("plan_impedance_target", {"target_ohm": "50 ohm"}, "must be a number from 1 to 500"),
    ("plan_impedance_target", {"target_ohm": 5000}, "must be a number from 1 to 500"),
    ("plan_impedance_target", {"target_ohm": 50, "ohms": 50}, "unknown field(s) ohms"),
    ("plan_impedance_target", {"target_ohm": 50, "layer": "B.Cu"}, "no tracks on B.Cu"),
    ("plan_impedance_target", {"target_ohm": 50, "net": "RFX"}, "closest names: RF"),
    ("plan_impedance_target", {"target_ohm": 50, "net": "GND"}, "ground/reference net"),
    ("plan_impedance_target", {"target_ohm": 50, "segments": ["ffffffff"]}, "not a segment of"),
    ("plan_mounting_holes_per_edge", {"hole": "M4"}, "M4 is not supported, so nothing was planned"),
    ("plan_mounting_holes_per_edge", {"hole": ""}, "must have 1 to 20 characters"),
    ("plan_mounting_holes_per_edge", {"edges": [1.5]}, "must be an integer"),
    ("check_candidate", {"candidate": "abc"}, "must match"),
    ("check_candidate", {"candidate": "0123456789abcdef"}, "unknown or expired"),
    ("compare_revisions", {"a": "r0009", "b": "r0000"}, "r0009 does not exist"),
    ("describe_selection", {"anything": 1}, "allowed: no arguments"),
    ("plan_track_width", [], "must be a object"),
])
def test_bad_arguments_come_back_as_results(board, tool, arguments, expected):
    out = board.tool(tool, arguments)
    assert out["ok"] and out["status"] == "invalid_arguments" and out["candidate"] is None, out
    assert expected in out["summary"], out["summary"]
    assert "Allowed arguments" in out["summary"] or "was not run" in out["summary"]
    assert out["result"]["errors"] and len(out["summary"]) <= A.SUMMARY_LIMIT


def test_unknown_tool_unknown_fields_and_nulls(board):
    for name in ("accept_edit", "edit-accept", None, 7):
        out = board.tool(name)
        assert out["status"] == "unknown_tool" and "No tool accepts an edit" in out["summary"]
    assert "Did you mean plan_track_width" in board.tool("plan_track_widths")["summary"]
    assert board.tool("list_nets", None)["status"] == "ok"
    out = board.tool("list_nets", {"layer": None, "limit": None})          # null means "use the default"
    assert out["status"] == "ok" and out["result"]["total"] == 2
    assert board.tool("list_nets", extra=1)["status"] == "invalid_request"


# ---- results -------------------------------------------------------------------------

def test_every_tool_answers_with_a_bounded_text_summary(board):
    calls = [("describe_selection", {}), ("list_nets", {}), ("list_components", {"reference_prefix": "J"}),
             ("net_line_details", {"target_ohm": 50}), ("plan_impedance_target", {"target_ohm": 50}),
             ("explain_limits", {}), ("check_candidate", {}), ("plan_track_width", {"width_mm": 0.5}),
             ("explain_limits", {}), ("plan_mounting_holes_per_edge", {"plated": True}), ("explain_limits", {}),
             ("list_revisions", {})]
    for name, arguments in calls:
        out = board.tool(name, arguments)
        assert out["schema"] == A.RESULT_SCHEMA and out["tool"] == name
        assert out["status"] in ("ok", "unavailable"), (name, out["summary"])
        text = out["summary"]
        # A successful plan_ summary is the answer the user reads and has its own, larger limit.
        limit = A.PLAN_SUMMARY_LIMIT if name.startswith("plan_") and out["status"] == "ok" else A.SUMMARY_LIMIT
        assert 20 < len(text) <= limit and not text.lstrip().startswith(("{", "[")), (name, text)
        json.dumps(out["result"], allow_nan=False)
    assert A.clip("x\n" * 2000).endswith("[... more rows in the structured result]")
    assert len(A.clip("y" * 5000)) <= A.SUMMARY_LIMIT


def test_impedance_tool_returns_candidate_and_per_segment_limits(board):
    nl = board.tool("net_line_details", {"target_ohm": 50})
    assert "0.3 mm -> Z0 90.73 ohm" in nl["summary"] and "50 ohm needs 0.998 mm" in nl["summary"]
    out = board.tool("plan_impedance_target", {"target_ohm": 50})
    cand = out["candidate"]
    stored = board.svc.app(board.id).editor.candidates[cand["id"]]["candidate"]
    assert cand["operation"] == "impedance_target" and cand["admissible"] and stored["accepted"] is False
    assert out["result"]["candidate"]["id"] == cand["id"]
    assert stored["zones"]["mode"] == "fixed"                # no kicad-cli: refill is not faked
    assert "kicad-cli is not installed, so ground pours stay fixed" in out["summary"]
    text = out["summary"]
    assert "1 of 2 segments reach it; 1 is limited" in text and "NOT applied" in text
    assert "0.3 -> 0.8 mm, 90.73 -> 56.87 ohm, LIMITED by track" in text and "[AUX], gap 0.2 mm (rule 0.2 mm)" in text
    assert "0.3 -> 0.998 mm, 90.73 -> 49.99 ohm, reached" in text
    explained = board.tool("explain_limits", {"candidate": cand["id"]})
    assert "stops at 0.8 mm (56.87 ohm)" in explained["summary"] and "[AUX]" in explained["summary"]
    assert explained["result"]["limits"][0]["limited_by"][0]["nearest"]["net"] == "AUX"
    assert "Rule source for copper_clearance" in explained["summary"]
    check = board.tool("check_candidate", {"candidate": cand["id"]})
    assert check["status"] == "unavailable" and "waiver" in check["summary"]
    # Narrower target: the minimum width rule limits it, explained in plain terms.
    ambiguous = board.tool("plan_impedance_target", {"target_ohm": 150, "segments": [EB.RF_SEG1[:-1]]})
    assert ambiguous["status"] == "invalid_arguments" and "is ambiguous" in ambiguous["summary"]
    narrow = board.tool("plan_impedance_target", {"target_ohm": 150, "segments": [EB.RF_SEG1]})
    assert narrow["status"] == "ok" and narrow["result"]["candidate"]["results"]["segments"][0]["new_width_mm"] < 0.3


def test_hole_tool_per_edge_positions_and_refusals(board):
    out = board.tool("plan_mounting_holes_per_edge", {"hole": "M3", "plated": True})
    res = out["result"]["candidate"]["results"]
    assert out["status"] == "ok" and res["placed"] == 8 and out["candidate"]["id"]
    rows = [line for line in out["summary"].splitlines() if line.startswith("- e")]
    assert len(rows) == 8 and all("inset" in r and " to " in r for r in rows)
    # The top edge (0) is under U1's courtyard at the minimum inset: refused with the reason.
    one = board.tool("plan_mounting_holes_per_edge", {"plated": True, "edges": [0], "max_inset_mm": 0})
    assert one["status"] == "refused" and "edge 0" in one["summary"] and "U1" in one["summary"]
    two = board.tool("plan_mounting_holes_per_edge", {"plated": True, "edges": [0, 1], "max_inset_mm": 0})
    assert two["status"] == "ok" and "- edge 0: REFUSED" in two["summary"]
    assert "Edge 0 has no hole" in board.tool("explain_limits")["summary"]
    # Without kicad-cli the non-plated hole cannot refill ground pours; the engine refuses, stated as a result.
    npth = board.tool("plan_mounting_holes_per_edge", {})
    assert npth["status"] == "refused" and "No edge has a legal mounting-hole position" in npth["summary"]


def test_no_tool_accepts_and_compare_after_user_acceptance(board):
    plan = board.tool("plan_track_width", {"width_mm": 0.5})
    assert plan["status"] == "ok" and board("revisions")["head"] == "r0000"
    # Acceptance is the page's action, not a tool.
    board("edit-accept", {"candidate": plan["candidate"]["id"], "waive_kicad_drc": True})
    listed = board.tool("list_revisions")
    assert "Current revision (head): r0001" in listed["summary"] and listed["revision"] == "r0001"
    diff = board.tool("compare_revisions")
    assert diff["status"] == "ok" and "r0000 -> r0001: 2 segment modified" in diff["summary"]
    assert "width 0.3 -> 0.5 mm" in diff["summary"]
    # Tools now read the head revision.
    assert "0.5 mm -> Z0" in board.tool("net_line_details", {})["summary"]


def test_scripted_planner_is_test_only():
    for module in (A, service_module):
        assert "scripted" not in inspect.getsource(module).lower()
    worker = Path(service_module.__file__).with_name("worker.py").read_text(encoding="utf-8")
    assert "scripted" not in worker.lower()


def test_scripted_planner_on_synthetic_board(board):
    run = ScriptedPlannerForTests(lambda t, a: board.tool(t, a)).run("modify it to 50 ohm, or as close as possible")
    assert [s["tool"] for s in run["steps"]] == ["describe_selection", "net_line_details", "plan_impedance_target",
                                                 "check_candidate", "explain_limits"]
    assert len(run["candidates"]) == 1 and board("revisions")["head"] == "r0000"
    refused = ScriptedPlannerForTests(lambda t, a: board.tool(t, a, selection=None)).run("add m4 screw holes")
    assert refused["steps"][0]["status"] == "invalid_arguments" and "M3" in refused["reply"]


def test_assistant_routes_through_the_real_worker_pipe(tmp_path):
    from .test_worker import PipeWorker
    worker = PipeWorker(tmp_path / "pipe-data")
    try:
        assert "assistant-call" in worker.request("GET", "capabilities")["assistant"]["routes"]
        route = "boards/" + worker.upload()["id"]
        tools = worker.request("POST", route + "/assistant-tools", {})
        assert [t["name"] for t in tools["tools"]] == TOOL_NAMES
        out = worker.request("POST", route + "/assistant-call", {"tool": "list_nets", "arguments": {}})
        assert out["status"] == "ok" and "RF" in out["summary"]
        assert worker.request("POST", route + "/assistant-call", {"tool": "x"})["status"] == "unknown_tool"
    finally:
        worker.close()


# ---- real board: the owner's two demo sentences -----------------------------------------

@pytest.fixture(scope="module")
def real(tmp_path_factory):
    if not BOARD.is_file():
        pytest.skip(f"read-only real board {BOARD} is absent")
    svc = BoardService(tmp_path_factory.mktemp("lmx-assistant") / "data", kicad_cli=CLI or False)
    return _uploaded(svc, BOARD.read_bytes())


@needs_board
@needs_kicad
def test_scripted_50_ohm_request_on_the_real_board(real):
    from .test_edit_real_board import IMPEDANCE_REFILL, LAYER, NET
    selection = {"kind": "net", "id": NET, "layer": LAYER}
    run = ScriptedPlannerForTests(lambda t, a: real.tool(t, a, selection=selection)).run(
        "modify it to 50 ohm, or as close as possible")
    assert [s["status"] for s in run["steps"]] == ["ok"] * 5 and len(run["candidates"]) == 1
    assert "0.381 mm -> Z0 81.84-87.41 ohm" in run["steps"][0]["summary"]
    assert "50 ohm needs 1.054-1.155 mm by segment" in run["steps"][1]["summary"]
    # Per segment alone with the pour refilled: 59472f3c loses pour near the GND via, so it needs 1.07 mm.
    assert run["steps"][1]["summary"].count("GCPW 0.5|0.5 81.84 ohm needs 1.054") == 5
    assert "59472f3c 5.36 mm GCPW 0.5|0.5 81.84 ohm needs 1.07," in run["steps"][1]["summary"]
    assert run["steps"][1]["summary"].count("MS (ground 1 side) 87.41 ohm needs 1.155") == 2
    cand = real.svc.app(real.id).editor.candidates[run["candidates"][0]]["candidate"]
    rows = {s["segment"]: s for s in cand["results"]["segments"]}
    assert set(rows) == set(IMPEDANCE_REFILL)
    for seg, (_, width, z_new, outcome, limit, *_) in IMPEDANCE_REFILL.items():
        assert rows[seg]["new_width_mm"] == pytest.approx(width) and rows[seg]["new_z0_ohm"] == pytest.approx(z_new)
        assert rows[seg]["outcome"] == outcome
        if limit:
            near = rows[seg]["limited_by"][0]["nearest"]
            assert (near["kind"], near["id"], near["net"]) == limit
    plan = run["steps"][2]["summary"]
    assert "5 of 8 segments reach it; 3 are limited" in plan
    # Eight rows do not fit the 1200-character summary in the long wording, so the terse rows are used.
    # Widening the whole net removes the pour right of 1e97c258 (KiCad's island and minimum-thickness
    # removal), so it reaches 50 ohm as microstrip; 59472f3c keeps pour beyond the clearance.
    assert plan.count("0.381->1.055, 81.84->49.98, reached; GCPW 0.5|0.5") == 3
    assert plan.count("0.381->1.156, 87.41->49.99, reached; MS (ground 1 side)") == 1
    assert plan.count("0.381->1.156, 81.84->49.99, reached; GCPW 0.5|0.5 -> MS (ground 1 side)") == 1
    assert "0.381->0.616, 81.84->68.31, LIMITED by via 3d0ff72c [GND] 0.2/0.2; GCPW 0.5|0.5 -> GCPW 0.61|0.71" in plan
    assert "differs from the predicted pour" not in plan          # KiCad's refill agrees with the prediction
    assert plan.count("LIMITED by via") == 3 and len([l for l in plan.splitlines() if l.startswith("- ")]) == 8
    for via, net in (("c9c7ab1b", "NetJ2_10"), ("3d0ff72c", "GND"), ("68120030", "GND")):
        assert f"via {via} [{net}]" in plan and f"via {via} [{net}]" in run["steps"][4]["summary"]
    assert "0 new" in run["steps"][3]["summary"] and "Passed" in run["steps"][3]["summary"]
    assert real("revisions")["head"] == "r0000"                       # the tools accepted nothing


@needs_board
def test_real_board_line_details_keep_every_layer_and_segment(real):
    out = real.tool("net_line_details", {"target_ohm": 50}, selection={"kind": "net", "id": "NetJ2_9"})
    text = out["summary"]
    assert out["status"] == "ok" and len(text) <= A.SUMMARY_LIMIT and "more rows" not in text
    assert "\nF.Cu: " in text and "\nB.Cu: " in text
    for layer in out["result"]["layers"]:
        for seg in layer["segments"]:
            assert seg["segment"][:8] in text
    assert text.count("GCPW 0.5|0.5") == 6 and text.count("MS (ground 1 side)") == 2


# Nets whose net_line_details lost their last layer to the summary limit once the line model
# and gaps were added to every segment entry (verifier contract check, 2026-11-12).
CUT_NETS = ("MUTE", "MUXOUT", "NetC11_1", "NetC19_1", "NetC3LF_1", "SCK", "VCCDIG")


def _shown_ids(text, segments):
    return [s["segment"] for s in segments if s["segment"][:8] in text]


@needs_board
@pytest.mark.parametrize("net", CUT_NETS)
def test_real_board_line_details_keep_every_layer_within_the_limit(real, net):
    for args, selection in (({"net": net, "target_ohm": 50}, None), ({"net": net}, None),
                            ({}, {"kind": "net", "id": net})):
        tool = "describe_selection" if selection else "net_line_details"
        out = real.tool(tool, args, selection=selection)
        text = out["summary"]
        assert out["status"] == "ok" and len(text) <= A.SUMMARY_LIMIT and "more rows" not in text, (tool, args)
        for layer in out["result"]["layers"]:
            assert f"\n{layer['layer']}: " in text, (net, layer["layer"], args)
            shown = _shown_ids(text, layer["segments"])
            assert len(shown) >= min(len(layer["segments"]), 10), (net, layer["layer"], args, len(shown))


@needs_board
@needs_kicad
def test_real_board_fixed_zone_plan_and_limits_name_every_segment(real):
    from .test_edit_real_board import LAYER, NET
    plan = real.tool("plan_impedance_target", {"net": NET, "layer": LAYER, "target_ohm": 50, "zones": "fixed"})
    text = plan["summary"]
    segs = plan["result"]["candidate"]["results"]["segments"]
    assert len(segs) == 8 and len(text) <= A.PLAN_SUMMARY_LIMIT and "more rows" not in text
    assert len(_shown_ids(text, segs)) == 8
    limits = real.tool("explain_limits", {})["summary"]
    assert len(limits) <= A.SUMMARY_LIMIT and "more rows" not in limits and len(_shown_ids(limits, segs)) == 8


@needs_board
def test_real_board_plan_without_kicad_cli_names_every_segment(tmp_path):
    from .test_edit_real_board import LAYER, NET
    real = _uploaded(BoardService(tmp_path / "data", kicad_cli=False), BOARD.read_bytes())
    plan = real.tool("plan_impedance_target", {"net": NET, "layer": LAYER, "target_ohm": 50})
    text = plan["summary"]
    segs = plan["result"]["candidate"]["results"]["segments"]
    assert text.startswith("kicad-cli is not installed") or "kicad-cli is not installed" in text
    assert len(text) <= A.PLAN_SUMMARY_LIMIT and "more rows" not in text and len(_shown_ids(text, segs)) == 8
    width = real.tool("plan_track_width", {"net": NET, "layer": LAYER, "width_mm": 0.5})["summary"]
    assert len(width) <= A.PLAN_SUMMARY_LIMIT and "more rows" not in width and "FAILS" in width


@needs_board
@needs_kicad
def test_scripted_m3_request_on_the_real_board(real):
    from .test_edit_real_board import HOLES_NPTH
    run = ScriptedPlannerForTests(lambda t, a: real.tool(t, a, selection=None)).run(
        "add m3 screw hole on each of the eight edge's side, make sure it does not interfere with existing components")
    assert [s["tool"] for s in run["steps"]] == ["plan_mounting_holes_per_edge", "check_candidate", "explain_limits"]
    assert [s["status"] for s in run["steps"]] == ["ok"] * 3
    cand = real.svc.app(real.id).editor.candidates[run["candidates"][0]]["candidate"]
    edges = cand["results"]["edges"]
    assert cand["results"]["placed"] == 8 and cand["admissible"]
    for e in edges:
        assert e["position_mm"] == pytest.approx(HOLES_NPTH[e["edge"]][0], abs=1e-6)
    assert "8 of 8 edges placed" in run["steps"][0]["summary"]
    assert len([l for l in run["steps"][0]["summary"].splitlines() if l.startswith("- e")]) == 8
    assert "0 new" in run["steps"][1]["summary"] and cand["kicad_drc"]["passed"]
    assert real("revisions")["head"] == "r0000"


# ---- fast turn: the finish feature, summaries that stand as the answer, timing -----------------

def test_step_schema_with_and_without_the_finish_feature(board):
    plain = board("assistant-tools", {"selection": RF})
    same = board("assistant-tools", {"selection": RF, "features": []})
    unknown = board("assistant-tools", {"selection": RF, "features": ["telepathy"]})      # unknown names are ignored
    fast = board("assistant-tools", {"selection": RF, "features": ["finish", "telepathy"]})
    for out in (plain, same, unknown):
        assert out["features"] == [] and out["guidance_text"] == A.GUIDANCE and "(8)" not in out["guidance_text"]
        assert all("finish" not in t for t in out["tools"])
        assert all(list(b["properties"]) in (["tool", "arguments"], ["tool", "message"])
                   for b in out["step_schema"]["anyOf"])
        assert out["step_schema_text"] == plain["step_schema_text"]
    assert fast["features"] == ["finish"]
    assert [t["name"] for t in fast["tools"]] == TOOL_NAMES
    assert all(t["finish"] is t["produces_candidate"] is t["name"].startswith("plan_") for t in fast["tools"])
    branches = fast["step_schema"]["anyOf"]
    assert len(branches) == len(plain["step_schema"]["anyOf"]) == len(TOOL_NAMES) + 1     # branch count unchanged
    for branch, name in zip(branches, TOOL_NAMES + ["reply"]):
        assert branch["required"] == (["tool", "message"] if name == "reply" else ["tool", "arguments"])
        if name.startswith("plan_"):
            assert list(branch["properties"]) == ["tool", "arguments", "finish"]
            assert branch["properties"]["finish"] == {"type": "boolean", "description": A.FINISH_ARG["description"]}
        else:
            assert "finish" not in branch["properties"]
    assert fast["step_schema_text"] == A.ordered_text(fast["step_schema"])               # ordered text of the same schema
    assert json.loads(fast["step_schema_text"]) == fast["step_schema"]
    assert ["tool", "arguments", "finish"] in keys_in_order(fast["step_schema_text"])
    assert len(fast["step_schema_text"]) < 12000                                          # the command line limit is 32,000
    # Without the feature the schema is exactly the one without any finish property.
    stripped = json.loads(fast["step_schema_text"])
    for branch in stripped["anyOf"]:
        branch["properties"].pop("finish", None)
    assert stripped == plain["step_schema"]
    assert fast["guidance_text"] == A.guidance_text(True) == A.GUIDANCE + A.GUIDANCE_FINISH
    assert fast["summary_limit"] == A.SUMMARY_LIMIT and fast["plan_summary_limit"] == A.PLAN_SUMMARY_LIMIT == 2400
    caps = board.svc.dispatch("GET", "/api/board/capabilities", b"", "")
    assert caps["assistant"]["features"] == ["finish"] and caps["assistant"]["plan_summary_limit"] == 2400
    assert caps["assistant"]["summary_limit"] == 1200 and caps["edits"]["plan_produces_drc"] is False
    for bad in ({"features": "finish"}, {"features": [1]}):
        with pytest.raises(service_module.RequestError):
            board("assistant-tools", bad)


def test_guidance_says_when_to_finish_and_keeps_the_refusal_rule():
    rules = A.GUIDANCE
    for number in range(1, 8):
        assert f"({number})" in rules
    assert "(8)" not in rules and "(8)" in A.GUIDANCE_FINISH
    # (2) one plan call carries the checks and the DRC verdict; (4) the reply does not retype the rows.
    assert "call the matching plan_ tool once" in rules and "KiCad's DRC verdict" in rules
    assert "check_candidate only if the result says KiCad DRC was not run" in rules
    assert "explain_limits only if the user asks why" in rules and "do not plan the same edit twice" in rules
    assert "do not retype its rows" in rules and "the DRC verdict" in rules
    # (7) is the rule that keeps "M2" and "corners" from being planned as something else.
    assert "(7) Never substitute a different request" in rules and "another hole size" in rules
    assert "holes at corners instead of edges" in rules and "plan nothing unless the user agrees" in rules
    finish = A.GUIDANCE_FINISH
    assert '"finish": true' in finish and "ends your turn" in finish and "otherwise you get the TOOL RESULT" in finish
    assert "only for a direct edit request" in finish and "the user's own sizes and values" in finish
    # "it" with a net and layer selected means that layer: the plan for it is the whole request, so the turn ends in
    # one model step also when the context names other layers of the net (the result names them).
    assert ("When the user says it, this trace or this net and a net and layer are selected, the selected net on "
            "the selected layer is what was asked (rule 1)") in finish
    assert "also when the context says the net has segments on another layer, so set finish" in finish
    assert "the result names the layers it did not change" in finish
    # The explicit whole-net request still must not finish on a one-layer plan.
    assert "the whole net or every trace was asked and the net has segments on another layer" in finish
    for never in ("a question", "explain, compare or refuse", "rule (7) applies", "more than one tool call"):
        assert never in finish
    check = next(t for t in A.tool_definitions(["F.Cu", "B.Cu"]) if t["name"] == "check_candidate")
    assert "Call it after a plan_ tool" not in check["description"] and "already carries it" in check["description"]


def _lines(text):
    return text.split("\n")


def test_plan_summaries_carry_every_required_element_in_order(board):
    imp = board.tool("plan_impedance_target", {"target_ohm": 50})
    cand = imp["result"]["candidate"]
    lines = _lines(imp["summary"])
    assert lines[0] == (f"Candidate {cand['id']} planned from revision r0000, NOT applied: nothing is applied until "
                        "you press Accept in Edit review.")
    assert lines[1].startswith("Impedance target 50 ohm on RF F.Cu (over B.Cu): the line model needs 0.998 mm. "
                               "1 of 2 segments reach it; 1 is limited: ")
    # The limited segment: id, final width and Z0, the limiting object, gap and rule in mm.
    assert f"{EB.RF_SEG2} stops at 0.8 mm (56.87 ohm) at track" in lines[1]
    assert "[AUX], gap 0.2 mm, rule 0.2 mm." in lines[1]
    assert lines[2].endswith("Ground pours kept fixed. Clearance checks pass.")
    assert lines[3] == "KiCad DRC not run: kicad-cli is not installed; the page can accept only with an explicit waiver."
    assert lines[4] == "Z0 values are analytical line-model estimates, not field solves."
    assert lines[5].startswith("Per segment: id, length: width before -> after, Z0 before -> after, outcome")
    rows = lines[6:]
    assert len(rows) == 2 and all(r.startswith("- ") for r in rows)
    assert rows[0] == f"- {EB.RF_SEG1}, 26 mm: 0.3 -> 0.998 mm, 90.73 -> 49.99 ohm, reached; MS"
    assert "repaired" not in imp["summary"] and "check_candidate" not in imp["summary"]
    assert imp["result"]["kicad_drc"] is None and imp["candidate"]["kicad_drc_passed"] is None
    assert imp["summary_stands_alone"] is True                # DRC not available, and the summary says why

    width = board.tool("plan_track_width", {"width_mm": 0.5})
    lines = _lines(width["summary"])
    assert lines[0].startswith(f"Candidate {width['candidate']['id']} planned from revision r0000, NOT applied")
    assert lines[1] == ("Width 0.5 mm on RF F.Cu: 2 segments changed from 0.3 mm; estimated Z0 at the new width "
                        "72.57 ohm (MS).")
    assert lines[2].endswith("Ground pours kept fixed. Clearance checks pass.")
    assert lines[3].startswith("KiCad DRC not run: kicad-cli is not installed")
    assert lines[4] == "Z0 values are analytical line-model estimates, not field solves." and len(lines) == 5
    assert width["summary_stands_alone"] is True

    holes = board.tool("plan_mounting_holes_per_edge", {"hole": "M3", "plated": True, "edges": [0, 1],
                                                        "max_inset_mm": 0})
    lines = _lines(holes["summary"])
    assert lines[0].startswith(f"Candidate {holes['candidate']['id']} planned from revision r0000, NOT applied")
    assert lines[1] == ("M3 holes (3.2 mm drill, plated pad on GND), one per straight outline edge: 1 of 2 edges "
                        "placed (outline has 8 edges; minimum inset 3.7 mm).")
    assert lines[2].endswith("Ground pours kept fixed. Clearance checks pass.")
    assert lines[3].startswith("KiCad DRC not run: kicad-cli is not installed")
    assert lines[4].startswith("Per edge: reference, position (x, y) mm in the KiCad frame, inset from the edge")
    assert lines[5].startswith("- edge 0: REFUSED, no legal position on this edge") and "U1" in lines[5]
    # Reference, position, inset and the tightest clearance as measured/rule to what.
    assert lines[6] == "- e1 H1 (3.88, 9.36) inset 3.7: to_edge 0.5/0.5 to board edge" and len(lines) == 7
    assert holes["summary_stands_alone"] is True
    for out in (imp, width, holes):
        assert len(out["summary"]) <= A.PLAN_SUMMARY_LIMIT and "more rows" not in out["summary"]
        assert out["result"]["candidate"]["kicad_drc"] is out["result"]["kicad_drc"] is None
        assert out["result"]["candidate"]["id"] == out["candidate"]["id"]


def test_summary_stands_alone_only_for_an_acceptable_plan(board):
    ok = board.tool("plan_track_width", {"width_mm": 0.5})
    assert ok["status"] == "ok" and ok["summary_stands_alone"] is True
    # A plan whose clearance checks fail needs the model to explain: not an answer by itself.
    failing = board.tool("plan_track_width", {"width_mm": 1.2})
    assert failing["status"] == "ok" and failing["candidate"]["admissible"] is False
    assert failing["summary_stands_alone"] is False and "clearance checks FAIL" in failing["summary"]
    # The refusal sentences: another hole size plans nothing, with no candidate.
    for size in ("M2", "M4", "m2.5"):
        refused = board.tool("plan_mounting_holes_per_edge", {"hole": size})
        assert refused["status"] == "invalid_arguments" and refused["candidate"] is None
        assert refused["summary_stands_alone"] is False and refused["timing"] is None
        assert "nothing was planned" in refused["summary"] and refused["result"]["errors"]
    engine = board.tool("plan_mounting_holes_per_edge", {})            # refused by the edit engine
    assert engine["status"] == "refused" and engine["candidate"] is None and engine["summary_stands_alone"] is False
    for name in ("describe_selection", "list_nets", "explain_limits", "check_candidate", "list_revisions"):
        out = board.tool(name)
        assert out["summary_stands_alone"] is False and "timing" in out, name
    assert board.tool("accept_edit")["summary_stands_alone"] is False
    assert board("revisions")["head"] == "r0000"                         # nothing was accepted by any tool


def test_plan_timing_shape_is_measured_and_complete(board):
    out = board.tool("plan_impedance_target", {"target_ohm": 50})
    timing = out["timing"]
    assert set(timing) == {"schema", "total_seconds", "phases", "kicad", "baseline_drc", "caches"}
    assert timing["schema"] == "metaclaw.board-timing/1"
    assert [p["phase"] for p in timing["phases"]] == ["prepare", "solve", "edit", "kicad", "splice",
                                                      "candidate_geometry", "checks", "drc_compare", "summary"]
    assert all(type(p["seconds"]) is float and p["seconds"] >= 0 for p in timing["phases"])
    assert 0 < timing["total_seconds"] and sum(p["seconds"] for p in timing["phases"]) <= timing["total_seconds"] + 0.01
    assert timing["kicad"] == [] and timing["baseline_drc"] is None       # no kicad-cli in this fixture
    assert set(timing["caches"]) == {"board", "scene", "document", "region", "profiles", "silk"}
    assert set(timing["caches"].values()) <= {"ready", "waited", "computed", "not_needed"}
    assert "timing" not in out["result"]["candidate"]                      # candidate content stays comparable
    holes = board.tool("plan_mounting_holes_per_edge", {"plated": True})["timing"]
    assert [p["phase"] for p in holes["phases"]][1] == "placement" and holes["caches"]["silk"] == "not_needed"
    assert board.tool("list_nets")["timing"] is None


@needs_board
@needs_kicad
def test_real_board_plan_summary_is_the_answer(real):
    from .test_edit_real_board import LAYER, NET
    selection = {"kind": "net", "id": NET, "layer": LAYER}
    plan = real.tool("plan_impedance_target", {"target_ohm": 50}, selection=selection)
    cand, lines = plan["result"]["candidate"], _lines(plan["summary"])
    assert plan["status"] == "ok" and plan["summary_stands_alone"] is True
    assert plan["candidate"]["kicad_drc_passed"] is True and plan["result"]["kicad_drc"] is cand["kicad_drc"]
    assert lines[0] == (f"Candidate {cand['id']} planned from revision {cand['base']}, NOT applied: nothing is "
                        "applied until you press Accept in Edit review.")
    assert lines[1].startswith(f"Impedance target 50 ohm on {NET} {LAYER} (over In2.Cu): the line model needs "
                               "1.054-1.155 mm. 5 of 8 segments reach it; 3 are limited: ")
    for seg, stop, via in (("40e7b4cd", "0.87 mm (58.89 ohm)", "via c9c7ab1b [NetJ2_10]"),
                           ("59472f3c", "0.616 mm (68.31 ohm)", "via 3d0ff72c [GND]"),
                           ("760cb36b", "0.888 mm (55.01 ohm)", "via 68120030 [GND]")):
        assert f"{seg} stops at {stop} at {via}, gap 0.2 mm, rule 0.2 mm" in lines[1]
    # The net has copper on another layer that a one-layer plan does not change: the answer says so.
    assert lines[2] == ("Only B.Cu is changed: NetJ2_9 also has 4 segments (11.05 mm) on F.Cu, which this candidate "
                        "leaves as they are.")
    assert plan["result"]["scope"]["layers_not_changed"] == [{"layer": "F.Cu", "segments": 4, "length_mm": 11.053901}]
    assert plan["summary_held_by"] == []
    assert lines[3] == "KiCad refilled 1 ground zone. Clearance checks pass."
    drc = cand["kicad_drc"]
    assert lines[4] == (f"KiCad {drc['kicad_version']} DRC: {drc['base_count']} violations before, "
                        f"{drc['candidate_count']} after, 0 new: passed.")
    assert lines[5] == "Z0 values are analytical line-model estimates, not field solves."
    assert lines[6].startswith("Rows: id length mm: width mm, Z0 ohm before->after, outcome")
    assert len(lines) == 15 and all(line.startswith("- ") for line in lines[7:])
    assert "repaired" not in plan["summary"] and len(plan["summary"]) <= A.PLAN_SUMMARY_LIMIT
    # One KiCad pass made the candidate and its verdict; check_candidate has nothing left to run.
    timing = plan["timing"]
    assert [k["purpose"] for k in timing["kicad"] if k["purpose"] != "baseline_drc"] == ["refill_save_drc"]
    check = real.tool("check_candidate", {"candidate": cand["id"]}, selection=selection)
    assert "(from the plan's KiCad pass)" in check["summary"] and "0 new. Passed" in check["summary"]
    assert check["result"] == {"candidate": cand["id"], "kicad_drc": drc, "cached": True,
                               "source": "plan_refill_run"} and check["timing"]["kicad"] == []
    holes = real.tool("plan_mounting_holes_per_edge", {"hole": "M3"}, selection=None)
    lines = _lines(holes["summary"])
    assert holes["summary_stands_alone"] is True and lines[1].startswith("M3 holes (3.2 mm drill, non-plated)")
    assert "8 of 8 edges placed" in lines[1] and lines[2] == "KiCad refilled 4 ground zones. Clearance checks pass."
    assert lines[3].endswith("0 new: passed.") and len([l for l in lines if l.startswith("- e")]) == 8
    assert "- e3 H4 (168.75, 151.6) inset 4.2: to_component 0.036/0 to J15 (fabrication)" in lines
    refused = real.tool("plan_mounting_holes_per_edge", {"hole": "M2"}, selection=None)
    assert refused["status"] == "invalid_arguments" and refused["candidate"] is None
    assert refused["summary_stands_alone"] is False
    assert real("revisions")["head"] == "r0000"
