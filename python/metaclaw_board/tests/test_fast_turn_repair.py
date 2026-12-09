"""Regressions for the review of the one-step assistant turn (FAST-TURN repair, 2026-11-13).

Each test pins one reviewed defect: a plan answer that left out copper of the
net on another layer without saying so, a plan wider than the selected track
segment that ended the turn, a readback mismatch reported without segment or
value, an accept of a candidate whose base is no longer the head, and a plan
that was not idempotent on its own accepted result.
"""
import json

import pytest

pytest.importorskip("numpy", reason="Board edit engine requires numpy")
pytest.importorskip("shapely", reason="Board edit engine requires shapely")

from metaclaw_board import assistant_tools as A, editing
from metaclaw_board.service import BoardService, RequestError

from . import edit_boards as EB
from .test_assistant_tools import _uploaded
from .test_fast_turn import FakeKicad, opened

RF = {"kind": "net", "id": "RF", "layer": "F.Cu"}
RF_BACK = "00000000-0000-0000-0000-00000000b001"


def two_layer_board():
    """The edit fixture with one more RF segment (10 mm) on B.Cu."""
    text = EB.board_text()
    extra = EB._seg(RF_BACK, (10, 10), (20, 10), 0.3, "RF", "B.Cu")
    head, _, tail = text.rpartition(")\n")
    assert not tail
    return (head + extra + ")\n").encode("utf-8")


@pytest.fixture
def two_layers(tmp_path):
    return _uploaded(BoardService(tmp_path / "data", kicad_cli=False), two_layer_board())


@pytest.fixture
def board(tmp_path):
    return _uploaded(BoardService(tmp_path / "data", kicad_cli=False), EB.write(tmp_path).read_bytes())


# ---- a net with copper on another layer --------------------------------------------------------

def test_context_and_details_name_the_layers_a_selection_leaves_out(two_layers):
    context = two_layers("assistant-tools", {"selection": RF})["context"]
    assert ("Selected in the page: net RF on layer F.Cu (2 segments, 52 mm). The net also has track segments on "
            "B.Cu (1 segment, 10 mm), which the selected layer does not include.") in context["text"]
    assert context["selection"]["net_layers"] == [{"layer": "F.Cu", "segments": 2, "length_mm": 52.0},
                                                  {"layer": "B.Cu", "segments": 1, "length_mm": 10.0}]
    # A net the model names is described on every layer, as the tool description says ...
    named = two_layers.tool("net_line_details", {"net": "RF"})
    assert [row["layer"] for row in named["result"]["layers"]] == ["F.Cu", "B.Cu"]
    assert named["result"]["layers_not_listed"] == [] and "B.Cu:" in named["summary"]
    # ... and "the selection" (no net) follows the selected layer and says what it leaves out.
    selected = two_layers.tool("net_line_details", {})
    assert [row["layer"] for row in selected["result"]["layers"]] == ["F.Cu"]
    assert "Only F.Cu is listed: the net also has 1 segment (10 mm) on B.Cu." in selected["summary"]
    assert selected["result"]["layers_not_listed"] == [{"layer": "B.Cu", "segments": 1, "length_mm": 10.0}]
    described = two_layers.tool("describe_selection")
    assert "Only F.Cu is listed: the net also has 1 segment (10 mm) on B.Cu." in described["summary"]
    # Without a selected layer nothing is narrowed.
    free = two_layers.tool("net_line_details", {}, selection={"kind": "net", "id": "RF"})
    assert [row["layer"] for row in free["result"]["layers"]] == ["F.Cu", "B.Cu"]
    text = two_layers("assistant-tools", {"selection": {"kind": "net", "id": "RF"}})["context"]["text"]
    assert "no layer chosen; tracks on F.Cu: 2 segments, 52 mm; B.Cu: 1 segment, 10 mm" in text


@pytest.mark.parametrize("tool,arguments", [("plan_impedance_target", {"target_ohm": 50}),
                                            ("plan_impedance_target", {"target_ohm": 50, "net": "RF"}),
                                            ("plan_track_width", {"width_mm": 0.5})])
def test_plan_answer_says_which_layer_of_the_net_is_not_changed(two_layers, tool, arguments):
    plan = two_layers.tool(tool, arguments)
    sentence = "Only F.Cu is changed: RF also has 1 segment (10 mm) on B.Cu, which this candidate leaves as it is."
    assert plan["status"] == "ok" and sentence in plan["summary"].splitlines()
    scope = plan["result"]["scope"]
    assert scope["layer"] == "F.Cu" and scope["segments_changed"] == 2
    assert scope["layers_not_changed"] == [{"layer": "B.Cu", "segments": 1, "length_mm": 10.0}]
    changed = {c["id"] for c in plan["result"]["candidate"]["objects_changed"] if c["kind"] == "track"}
    assert changed == {EB.RF_SEG1, EB.RF_SEG2} and RF_BACK not in changed
    # The answer states the gap, so it may stand; nothing else holds it.
    assert plan["summary_stands_alone"] is True and plan["summary_held_by"] == []


def test_plan_on_a_one_layer_net_has_no_scope_sentence(board):
    plan = board.tool("plan_impedance_target", {"target_ohm": 50})
    assert "Only F.Cu is changed" not in plan["summary"] and plan["result"]["scope"]["layers_not_changed"] == []
    assert plan["summary_stands_alone"] is True and plan["summary_held_by"] == []
    assert "The net also has" not in board("assistant-tools", {"selection": RF})["context"]["text"]
    assert "is listed" not in board.tool("net_line_details", {})["summary"]


def test_guidance_covers_scope_and_one_candidate_per_revision():
    text = A.guidance_text(True)
    assert "pass its id in segments" in text and "A plan changes one layer" in text
    assert "can no longer be accepted and has to be planned again" in text
    assert "covers less or more than the user asked" in text
    assert "covers less or more" not in A.guidance_text(False)        # rule (8) only with the feature
    # Rule (7) is untouched.
    assert "(7) Never substitute a different request" in text


# ---- one selected track segment ------------------------------------------------------------------

@pytest.mark.parametrize("tool,arguments", [("plan_impedance_target", {"target_ohm": 50}),
                                            ("plan_track_width", {"width_mm": 0.5})])
def test_plan_wider_than_the_selected_segment_does_not_stand_alone(board, tool, arguments):
    track = {"kind": "track", "id": EB.RF_SEG1}
    context = board("assistant-tools", {"selection": track})["context"]
    assert ("Selected in the page: ONE track segment, 00000000 (26 mm), of net RF on layer F.Cu; the net has 2 "
            "segments on that layer.") in context["text"]
    wide = board.tool(tool, arguments, selection=track)
    assert wide["status"] == "ok" and wide["candidate"]["admissible"] is True
    assert ("The page selection is the single segment 00000000; this candidate covers all 2 segments of RF on F.Cu."
            in wide["summary"])
    assert wide["result"]["scope"]["wider_than_selection"] is True
    assert wide["result"]["scope"]["selected_segment"] == EB.RF_SEG1
    assert wide["summary_stands_alone"] is False
    assert wide["summary_held_by"] == ["the candidate covers every segment of the net on the layer although one "
                                       "track segment is selected"]
    # With the segment named, the plan is the selection and its summary stands.
    one = board.tool(tool, {**arguments, "segments": [EB.RF_SEG1]}, selection=track)
    changed = [c["id"] for c in one["result"]["candidate"]["objects_changed"] if c["kind"] == "track"]
    assert changed == [EB.RF_SEG1] and "The page selection is the single segment" not in one["summary"]
    assert one["result"]["scope"]["wider_than_selection"] is False
    assert one["summary_stands_alone"] is True and one["summary_held_by"] == []
    # A net selection is not a single segment.
    net = board.tool(tool, arguments, selection=RF)
    assert net["summary_stands_alone"] is True and net["result"]["scope"]["selected_segment"] is None


# ---- candidate readback against the prediction ---------------------------------------------------

def test_readback_mismatch_names_segment_and_values_and_does_not_stand_alone(tmp_path, monkeypatch):
    call, editor, _ = opened(tmp_path, monkeypatch, FakeKicad())
    plain = editing.Editor._readback

    def off(scene, board, region, layer, results, run=None):
        out = plain(scene, board, region, layer, results, run)
        seg = next(s for s in results["segments"] if s["segment"] == EB.RF_SEG2)
        line = json.loads(json.dumps(seg["line_after"]))
        line["gap_mm"] = {"left": 0.639347, "right": None}
        line["z0_ohm"] = round(seg["line_after"]["z0_ohm"] + 0.4, 3)
        seg["line_after"] = {**seg["line_after"], "gap_mm": {"left": 0.670742, "right": None}}
        seg["line_candidate"], seg["candidate_matches_prediction"] = line, False
        return {**out, "mismatched": [EB.RF_SEG2]}
    monkeypatch.setattr(editing.Editor, "_readback", staticmethod(off))
    body = {"tool": "plan_impedance_target", "arguments": {"target_ohm": 50, "zones": "refill"}, "selection": RF}
    plan = call("assistant-call", body)
    assert plan["status"] == "ok" and plan["candidate"]["kicad_drc_passed"] is True
    seg = next(s for s in plan["result"]["candidate"]["results"]["segments"] if s["segment"] == EB.RF_SEG2)
    name = A.short_ids([EB.RF_SEG1, EB.RF_SEG2])[EB.RF_SEG2]
    want = (f"On 1 segment the pour KiCad refilled on the candidate differs from the predicted one (tolerance 0.02 "
            f"mm per gap, 0.1 ohm): {name}: left gap 0.671 mm predicted, 0.639 mm measured, Z0 "
            f"{A._f(seg['line_after']['z0_ohm'], 2)} ohm predicted, {A._f(seg['line_candidate']['z0_ohm'], 2)} ohm "
            f"measured. Its row shows the predicted values.")
    assert want in plan["summary"] and "line_candidate in the result" not in plan["summary"]
    assert plan["summary_stands_alone"] is False
    assert plan["summary_held_by"] == ["the candidate readback differs from the prediction on 1 segment"]
    # Without a mismatch the same plan stands.
    monkeypatch.setattr(editing.Editor, "_readback", staticmethod(plain))
    again = call("assistant-call", body)
    assert again["result"]["candidate"]["results"]["candidate_readback"]["mismatched"] == []
    assert again["summary_stands_alone"] is True and "differs from the predicted one" not in again["summary"]
    call.svc.close()


# ---- accept of a candidate whose base is no longer the head -----------------------------------------

def test_accept_refuses_a_candidate_planned_from_an_older_head(board):
    width = board.tool("plan_track_width", {"width_mm": 0.5})["candidate"]
    holes = board.tool("plan_mounting_holes_per_edge", {"hole": "M3", "plated": True})["candidate"]
    assert width["base"] == holes["base"] == "r0000"
    assert board("edit-accept", {"candidate": width["id"], "waive_kicad_drc": True})["head"] == "r0001"
    with pytest.raises(RequestError) as refused:
        board("edit-accept", {"candidate": holes["id"], "waive_kicad_drc": True})
    assert refused.value.status == 409
    assert (f"Candidate {holes['id']} was planned from revision r0000, but the head is now r0001"
            in str(refused.value)) and "Plan the edit again from r0001" in str(refused.value)
    listing = board("revisions")
    assert listing["head"] == "r0001" and [r["id"] for r in listing["revisions"]] == ["r0000", "r0001"]
    # The accepted width is still what the head holds.
    assert board("selection", {"net": "RF", "revision": "r0001"})["widths"] == [0.5]
    # Planned again from the head, the same edit is accepted on top of the first one.
    again = board.tool("plan_mounting_holes_per_edge", {"hole": "M3", "plated": True})["candidate"]
    assert again["base"] == "r0001"
    rev = board("edit-accept", {"candidate": again["id"], "waive_kicad_drc": True})["revision"]
    assert rev["id"] == "r0002" and rev["parent"] == "r0001"
    assert board("selection", {"net": "RF", "revision": "r0002"})["widths"] == [0.5]
    # A branch from the older base is an explicit request, never the default.
    with pytest.raises(RequestError):
        board("edit-accept", {"candidate": holes["id"], "waive_kicad_drc": True, "branch": "yes"})
    branch = board("edit-accept", {"candidate": holes["id"], "waive_kicad_drc": True, "branch": True})["revision"]
    assert branch["id"] == "r0003" and branch["parent"] == "r0000"


# ---- a plan repeated on its own accepted result ---------------------------------------------------

def test_impedance_plan_is_idempotent_on_its_accepted_result(board):
    first = board.tool("plan_impedance_target", {"target_ohm": 50})
    rows = {s["segment"]: s for s in first["result"]["candidate"]["results"]["segments"]}
    assert rows[EB.RF_SEG1]["new_width_mm"] == 0.998 and rows[EB.RF_SEG1]["outcome"] == "target reached"
    assert rows[EB.RF_SEG2]["new_width_mm"] == 0.8 and rows[EB.RF_SEG2]["outcome"] == "clearance limited"
    board("edit-accept", {"candidate": first["candidate"]["id"], "waive_kicad_drc": True})
    editor = board.svc.app(board.id).editor
    known = set(editor.candidates)
    again = board.tool("plan_impedance_target", {"target_ohm": 50})
    assert again["status"] == "refused" and again["candidate"] is None and again["summary_stands_alone"] is False
    assert "Nothing to change on RF F.Cu for 50 ohm: every chosen segment keeps its present width" in again["summary"]
    assert "1 already has the width the line model needs for 50 ohm, to the 1 um width grid" in again["summary"]
    assert ("1 cannot move closer: 00000000 at 0.8 mm / 56.874 ohm by track 00000000 [AUX] (gap 0.2 mm, rule 0.2 mm)"
            in again["summary"])
    assert "No candidate was planned" in again["summary"] and set(editor.candidates) == known
    assert board("revisions")["head"] == "r0001"
    # The engine route says the same, and a different target still plans.
    with pytest.raises(RequestError) as refused:
        board("edit-plan", {"operation": "impedance_target",
                            "arguments": {"net": "RF", "layer": "F.Cu", "target_ohm": 50}})
    assert refused.value.status == 400 and "Nothing to change" in str(refused.value)
    other = board.tool("plan_impedance_target", {"target_ohm": 60})
    assert other["status"] == "ok" and other["candidate"]["base"] == "r0001"


def test_choose_keeps_a_width_next_to_the_required_one_on_the_grid(board):
    from metaclaw_board import checks, impedance, region as R
    from shapely.geometry import LineString
    from metaclaw_board import geom
    editor = board.svc.app(board.id).editor
    scene = editor.scene("r0000", checks.design_rules(editor.store.original), R.guess_reference(editor.board("r0000")))
    track = next(t for t in editor.board("r0000").tracks if t.uuid == EB.RF_SEG1)
    core = LineString(geom.track_points(track))
    baseline = checks.track_checks(scene, "RF", "F.Cu", track.uuid, core, track.width)
    choose = lambda required: impedance._choose(scene, "RF", "F.Cu", track, core, baseline, lambda item: False,
                                                required)
    # 0.3 mm is the grid value above 0.2995 and below 0.3004: kept either way.
    assert choose(0.2995) == (0.3, "target reached") and choose(0.3004) == (0.3, "target reached")
    assert choose(0.3) == (0.3, "target reached")
    # One grid step further the segment moves as before: up when widening, down when narrowing.
    assert choose(0.3015) == (0.302, "target reached") and choose(0.2985) == (0.298, "target reached")
