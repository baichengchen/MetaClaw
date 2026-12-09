"""Explicit 50-ohm port objects (WEB-041, owner decision 2026-12-02).

A created board has no component pads, so ports are placed as port objects: one ``metaclaw.port/1`` text
item on Cmts.User per port, validated by the service, added, changed and removed through edit candidates
and revisions, and used by the analytical estimate and the HARP planner instead of pads. Software checks
on generated boards; the KiCad round trip runs only where kicad-cli (KiCad 10) is installed. Nothing is
solved here: a HARP plan is planning only.
"""
from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from metaclaw_board import assistant_tools as A, checks, editing, ports as P, region as R, worker as W
from metaclaw_board.board import Board
from metaclaw_board.service import PREFIX, BoardService, RequestError

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"

CLI = checks.find_kicad_cli()
needs_kicad = pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")

GROUND = [[0.5, 0.5], [29.5, 0.5], [29.5, 19.5], [0.5, 19.5]]
LINE = {"schema": W.DRAFT_SCHEMA, "name": "created-line", "copper_layers": 2,
        "outline_mm": [[0, 0], [30, 0], [30, 20], [0, 20]],
        "tracks": [{"net": "RF", "layer": "F.Cu", "width_mm": 2.9, "points_mm": [[3, 10], [27, 10]]}],
        "zones": [{"net": "GND", "layer": "B.Cu", "points_mm": GROUND}]}
TWO_PORTS = [{"name": "P1", "net": "RF", "layer": "F.Cu", "at_mm": [3, 10], "width_mm": 2.9,
              "reference_net": "GND", "reference_layer": "B.Cu"},
             {"name": "P2", "net": "RF", "layer": "F.Cu", "at_mm": [27, 10], "width_mm": 2.9,
              "reference_net": "GND", "reference_layer": "B.Cu"}]
HOST = {"maximum_wall_seconds": 86400, "maximum_artifact_bytes": 1 << 30, "settings": {"device": "cuda:0"},
        "device_inventory": [{"ordinal": 0, "name": "fixture GPU", "free_bytes": 30 * 2**30,
                              "total_bytes": 32 * 2**30, "compute_capability": "8.9"}]}


def filled(text):
    """The board text with its ground zone filled over its whole outline, as a KiCad refill of this simple board
    would be (no other copper on B.Cu): lets the planner tests run without kicad-cli."""
    points = " ".join(f"(xy {x} {y})" for x, y in GROUND)
    return text.replace("(polygon (pts", f'(filled_polygon (layer "B.Cu") (pts {points}))\n\t\t(polygon (pts', 1)


@pytest.fixture
def svc(tmp_path):
    service = BoardService(tmp_path / "data", kicad_cli=False)
    try:
        yield service
    finally:
        service.close()


def post(service, route, body=None):
    return service.dispatch("POST", PREFIX + route, json.dumps(body or {}).encode("utf-8"), "application/json")


def upload(service, text):
    return service.dispatch("POST", PREFIX + "boards", text.encode("utf-8"), "application/octet-stream")["id"]


def plan(service, board, operation, **arguments):
    return post(service, f"boards/{board}/edit-plan", {"operation": operation, "arguments": arguments})["candidate"]


def accept(service, board, candidate):
    return post(service, f"boards/{board}/edit-accept", {"candidate": candidate["id"], "waive_kicad_drc": True})


# ---- the stored form --------------------------------------------------------------------------------

def test_port_text_round_trips_and_refuses_malformed_fields():
    text = P.format_text("P1", "RF", "F.Cu", 2.9, "GND", "B.Cu", 50, "x")
    assert text == ("metaclaw.port/1 name=P1 net=RF layer=F.Cu width_mm=2.9 reference_net=GND "
                    "reference_layer=B.Cu z0_ohm=50 axis=x")
    assert P.parse_fields(text) == {"name": "P1", "net": "RF", "layer": "F.Cu", "width": 2.9, "z0": 50.0,
                                    "reference_net": "GND", "reference_layer": "B.Cu", "axis": "x"}
    for bad, match in ((text.replace("width_mm=2.9", "width_mm=0"), "width_mm"),
                       (text.replace("name=P1", "name=1P"), "name"),
                       (text + " colour=red", "unknown port field colour"),
                       (text.replace(" z0_ohm=50", ""), "lacks z0_ohm"),
                       (text.replace("axis=x", "axis=z"), "axis")):
        with pytest.raises(P.PortTextError, match=match):
            P.parse_fields(bad)


def test_board_reads_port_items_and_zone_outlines_only_from_their_own_form(tmp_path):
    text, _ = W.board_text_from_draft({**LINE, "ports": TWO_PORTS})
    text = text.replace(")\n", "", 0)
    extra = ('\t(gr_text "metaclaw.port/1 name=BAD" (at 1 1 0) (layer "Cmts.User") (uuid "aaaaaaaa-0000-4000-8000-000000000001"))\n'
             '\t(gr_text "metaclaw.port/1 name=P9 net=RF layer=F.Cu width_mm=1 reference_net=GND reference_layer=B.Cu z0_ohm=50"'
             ' (at 9 10 0) (layer "F.SilkS") (uuid "aaaaaaaa-0000-4000-8000-000000000002"))\n')
    text = text[:text.rstrip().rfind(")")] + extra + ")\n"
    board = Board(tmp_path / "b.kicad_pcb", text=text)
    assert sorted(p.name for p in board.ports) == ["BAD", "P1", "P2"]          # silkscreen text is not a port
    assert [(z.net, z.layers) for z in board.zone_outlines] == [("GND", ("B.Cu",))]
    rows = {r["name"]: r for r in P.rows(board)}
    assert rows["P1"]["usable"] and rows["P1"]["reference_found"] == "zone_outline" and rows["P1"]["at_track_end"]
    assert rows["P1"]["position_mm"] == [3.0, 10.0] and rows["P1"]["axis"] == "x"
    assert not rows["BAD"]["usable"] and "lacks" in rows["BAD"]["problems"][0]


def test_port_checks_name_each_problem(tmp_path):
    ports = [dict(TWO_PORTS[0]), {**TWO_PORTS[1], "name": "P1"},
             {**TWO_PORTS[0], "name": "OFF", "at_mm": [15, 16]},
             {**TWO_PORTS[0], "name": "WIDE", "at_mm": [15, 10], "width_mm": 5},
             {**TWO_PORTS[0], "name": "SAME", "reference_layer": "F.Cu"},
             {**TWO_PORTS[0], "name": "BACK", "at_mm": [10, 10], "width_mm": 2, "reference_net": "RF"}]
    text, _ = W.board_text_from_draft({**LINE, "ports": ports})
    rows = P.rows(Board(tmp_path / "b.kicad_pcb", text=text))
    problems = {(r["name"], r["position_mm"][0]): r["problems"] for r in rows}
    assert problems[("P1", 27.0)] == ["name P1 is used by another port"]
    assert "is not fully on copper of RF on F.Cu" in problems[("OFF", 15.0)][0]
    assert "5 mm aperture" in problems[("WIDE", 15.0)][0]
    assert problems[("SAME", 3.0)] == ["the reference layer must differ from the port's layer",
                                       "another port is at the same point on the same layer"]
    assert problems[("BACK", 10.0)] == ["the reference net must differ from the port's net"]
    assert problems[("P1", 3.0)] == ["name P1 is used by another port", "another port is at the same point on the same layer"]


# ---- create, list, edit, remove -----------------------------------------------------------------------

def test_draft_ports_are_stored_listed_and_counted(svc):
    created = post(svc, "boards/create-from-draft", {**LINE, "ports": TWO_PORTS})
    assert created["created"]["counts"]["ports"] == 2
    listed = post(svc, f"boards/{created['id']}/ports")
    assert listed["schema"] == "metaclaw.board-ports/1" and listed["revision"] == "r0000"
    assert [(r["name"], r["usable"], r["reference_found"]) for r in listed["ports"]] == [
        ("P1", True, "zone_outline"), ("P2", True, "zone_outline")]
    assert svc.dispatch("GET", PREFIX + f"boards/{created['id']}/ports", b"", "")["ports"] == listed["ports"]
    document = svc.dispatch("GET", PREFIX + f"boards/{created['id']}", b"", "")["board"]
    assert [r["name"] for r in document["ports"]] == ["P1", "P2"]
    caps = svc.dispatch("GET", PREFIX + "capabilities", b"", "")
    assert caps["ports"]["operations"] == list(editing.PORT_OPERATIONS)
    assert set(editing.PORT_OPERATIONS) <= set(caps["edits"]["operations"])


@pytest.mark.parametrize("update, match", [
    ({"ports": [{**TWO_PORTS[0], "colour": "red"}]}, "ports\\[0\\] has unknown field colour"),
    ({"ports": [{**TWO_PORTS[0], "layer": "In1.Cu"}]}, "ports\\[0\\].layer must be one of F.Cu, B.Cu"),
    ({"ports": [{**TWO_PORTS[0], "name": "1st"}]}, "ports\\[0\\]: name must start with a letter"),
    ({"ports": [{**TWO_PORTS[0], "at_mm": [15, 16]}]}, "port P1: the port's 2.9 mm aperture"),
    ({"ports": [TWO_PORTS[0], {**TWO_PORTS[1], "name": "P1"}]}, "port P1: name P1 is used by another port"),
])
def test_draft_port_refusals_store_nothing(svc, update, match):
    with pytest.raises(RequestError, match=match) as caught:
        post(svc, "boards/create-from-draft", {**LINE, **update})
    assert caught.value.status == 400 and caught.value.kind == "DraftRefused"
    assert svc.dispatch("GET", PREFIX + "boards", b"", "")["boards"] == []


def test_add_edit_remove_ports_through_candidates_and_revisions(svc):
    board = post(svc, "boards/create-from-draft", LINE)["id"]
    head = lambda: post(svc, f"boards/{board}/revisions")["head"]
    # A pick near the track end snaps to it; net, width, name and reference come from the board.
    first = plan(svc, board, "add_port", x_mm=3.2, y_mm=10.1, layer="F.Cu")
    change = first["objects_changed"][0]
    assert first["admissible"] and first["accepted"] is False and head() == "r0000"
    assert change["kind"] == "port" and change["snapped_from_mm"] == [3.2, 10.1]
    assert change["after"] == {"name": "P1", "net": "RF", "layer": "F.Cu", "position_mm": [3.0, 10.0],
                               "width_mm": 2.9, "z0_ohm": 50.0, "reference": {"net": "GND", "layer": "B.Cu"},
                               "axis": None}
    assert [r["check"] for r in first["checks"]] == ["port_usable"] and first["checks"][0]["passed"]
    assert accept(svc, board, first)["head"] == "r0001"
    second = plan(svc, board, "add_port", x_mm=27, y_mm=10, name="OUT")
    accept(svc, board, second)
    assert [(r["name"], r["position_mm"]) for r in post(svc, f"boards/{board}/ports")["ports"]] == [
        ("OUT", [27.0, 10.0]), ("P1", [3.0, 10.0])]
    # A port the board already names is refused by the candidate's checks; the head does not move.
    clash = plan(svc, board, "add_port", x_mm=27, y_mm=10, name="P1")
    assert not clash["admissible"] and any("is used by another port" in r for r in clash["refusals"])
    with pytest.raises(RequestError, match="Candidate fails its checks"):
        post(svc, f"boards/{board}/edit-accept", {"candidate": clash["id"], "waive_kicad_drc": True})
    renamed = plan(svc, board, "edit_port", port="OUT", name="P2")
    assert renamed["objects_changed"][0]["before"]["name"] == "OUT" and renamed["objects_changed"][0]["after"]["name"] == "P2"
    accept(svc, board, renamed)
    rows = post(svc, f"boards/{board}/ports")["ports"]
    assert [r["name"] for r in rows] == ["P1", "P2"] and rows[1]["position_mm"] == [27.0, 10.0]
    removed = plan(svc, board, "remove_port", port=rows[1]["id"])
    accept(svc, board, removed)
    assert [r["name"] for r in post(svc, f"boards/{board}/ports")["ports"]] == ["P1"]
    assert post(svc, f"boards/{board}/revisions")["head"] == "r0004"
    # Undo restores the port; nothing is deleted from the revision store.
    post(svc, f"boards/{board}/revision-undo")
    assert [r["name"] for r in post(svc, f"boards/{board}/ports")["ports"]] == ["P1", "P2"]


@pytest.mark.parametrize("arguments, match", [
    ({"x_mm": 15, "y_mm": 16, "layer": "F.Cu"}, "net is needed: no copper is at \\(15, 16\\) mm on F.Cu"),
    ({"x_mm": 15, "y_mm": 10, "layer": "F.Cu"}, "width_mm is needed: \\(15, 10\\) mm is not at a track end"),
    ({"x_mm": 3, "y_mm": 10, "layer": "F.Cu", "reference_net": "GND", "reference_layer": "In1.Cu"},
     "reference_layer must be one of F.Cu, B.Cu"),
    ({"x_mm": 3, "y_mm": 10, "colour": "red"}, "Unknown add_port arguments"),
    ({"x_mm": 3, "y_mm": 10, "name": "a b"}, "name must start with a letter"),
])
def test_add_port_refusals_name_what_is_missing(svc, arguments, match):
    board = post(svc, "boards/create-from-draft", LINE)["id"]
    with pytest.raises(RequestError, match=match):
        plan(svc, board, "add_port", **arguments)
    with pytest.raises(RequestError, match="Port P7 is not on this revision"):
        plan(svc, board, "remove_port", port="P7")


def test_assistant_port_tools_only_propose(svc):
    board = post(svc, "boards/create-from-draft", {**LINE, "ports": TWO_PORTS[:1]})["id"]
    tools = post(svc, f"boards/{board}/assistant-tools", {})["tools"]
    rows = {t["name"]: t for t in tools}
    assert [t["name"] for t in tools][-4:] == ["list_ports", "plan_add_port", "plan_edit_port", "plan_remove_port"]
    assert rows["plan_add_port"]["produces_candidate"] and not rows["list_ports"]["produces_candidate"]
    assert rows["plan_add_port"]["parameters"]["required"] == ["x_mm", "y_mm"]
    call = lambda tool, arguments: post(svc, f"boards/{board}/assistant-call", {"tool": tool, "arguments": arguments})
    listed = call("list_ports", {})
    assert listed["status"] == "ok" and "- P1: RF on F.Cu at (3, 10) mm" in listed["summary"]
    added = call("plan_add_port", {"x_mm": 26.8, "y_mm": 10})
    assert added["status"] == "ok" and added["candidate"]["admissible"] and A.NOT_APPLIED in added["summary"]
    assert "snapped to the track end" in added["summary"]
    assert post(svc, f"boards/{board}/revisions")["head"] == "r0000"            # nothing applied by a tool
    assert call("plan_edit_port", {"port": "P1", "x_mm": 3})["status"] == "invalid_arguments"
    assert call("plan_remove_port", {"port": "P1"})["candidate"]["operation"] == "remove_port"


# ---- planners -------------------------------------------------------------------------------------------

def test_two_ports_admit_a_created_board_to_the_harp_planner(svc):
    text, _ = W.board_text_from_draft({**LINE, "ports": TWO_PORTS})
    board = upload(svc, filled(text))
    result = post(svc, f"boards/{board}/harp-plan", {"net": "RF", **HOST})
    assert result["admissible"], result["violations"]
    assert [p["name"] for p in result["ports"]] == ["port:P1", "port:P2"]
    native = result["request"]["input"]["ports"]
    assert [(p["at_mm"], p["width_mm"], p["axis"], p["reference_ohms"]) for p in native] == [
        ([3.0, -10.0], 2.9, "x", 50.0), ([27.0, -10.0], 2.9, "x", 50.0)]
    estimate = post(svc, f"boards/{board}/estimate", {"net": "RF", "f_min": 1e9, "f_max": 2e9, "n": 3})
    assert [p["name"] for p in estimate["ports"]] == ["port:P1", "port:P2"] and len(estimate["s"][0]) == 2
    reduced = post(svc, f"boards/{board}/reduce", {"key": estimate["key"], "from": 1, "to": 2, "others": "parts"})
    assert reduced["not_included"] == []


def test_wrong_port_counts_keep_the_planners_refusals(svc):
    one = W.board_text_from_draft({**LINE, "ports": TWO_PORTS[:1]})[0]
    three = W.board_text_from_draft({**LINE, "ports": [*TWO_PORTS, {**TWO_PORTS[0], "name": "P3", "at_mm": [15, 10],
                                                                    "width_mm": 2}]})[0]
    for text, count in ((one, 1), (three, 3)):
        board = upload(svc, filled(text))
        result = post(svc, f"boards/{board}/harp-plan", {"net": "RF", **HOST})
        assert not result["admissible"] and result["violations"] == ["HARP layout requires exactly two 50-ohm ports"]
        assert len(result["ports"]) == count
    board = upload(svc, filled(W.board_text_from_draft(LINE)[0]))          # no ports and no pads
    with pytest.raises(RequestError, match=re.escape("Analytical model requires 1..32 ports")):
        post(svc, f"boards/{board}/estimate", {"net": "RF"})
    assert post(svc, f"boards/{board}/harp-plan", {"net": "RF", **HOST})["violations"] == [
        "HARP layout requires exactly two 50-ohm ports"]


def test_unusable_ports_replace_pads_and_say_why(svc):
    ports = [TWO_PORTS[0], {**TWO_PORTS[1], "reference_net": "GND", "reference_layer": "B.Cu", "at_mm": [27, 10]}]
    text = filled(W.board_text_from_draft({**LINE, "ports": ports})[0])
    text = text.replace("name=P2", "name=P2 colour=red")                        # a text the reader cannot use
    board = upload(svc, text)
    result = post(svc, f"boards/{board}/harp-plan", {"net": "RF", **HOST})
    assert [p["name"] for p in result["ports"]] == ["port:P1"]
    assert result["violations"] == ["HARP layout requires exactly two 50-ohm ports"]


def test_unfilled_reference_zone_is_named_in_the_plan(svc):
    board = post(svc, "boards/create-from-draft", {**LINE, "ports": TWO_PORTS})["id"]
    result = post(svc, f"boards/{board}/harp-plan", {"net": "RF", **HOST})
    assert not result["admissible"] and any("are not filled" in note for note in result["notes"])


def test_imported_boards_keep_pad_ports_and_region_identity():
    for name in ("fx_line", "fx_stub", "fx_two_pad", "fx_kicad10"):
        board = Board(FIXTURES / f"{name}.kicad_pcb")
        assert board.ports == []
        for net in [n for n in board.nets() if n not in R.guess_reference(board)]:
            region = R.extract(board, net)
            assert all(p.kind == "pin" for p in region.ports)
            assert not any(w["type"] == "port_unusable" for w in region.warnings)


# ---- KiCad 10 ------------------------------------------------------------------------------------------

@needs_kicad
def test_kicad_keeps_port_items_when_it_saves_the_board(tmp_path):
    text, _ = W.board_text_from_draft({**LINE, "ports": TWO_PORTS})
    run = checks.run_drc(CLI, text, tmp_path, refill=True)
    saved = Board(tmp_path / "saved.kicad_pcb", text=run["saved_text"])
    before = [r for r in P.rows(Board(tmp_path / "b.kicad_pcb", text=text))]
    after = P.rows(saved)
    assert [{k: r[k] for k in ("id", "name", "net", "layer", "position_mm", "width_mm", "reference")} for r in after] == [
        {k: r[k] for k in ("id", "name", "net", "layer", "position_mm", "width_mm", "reference")} for r in before]
    assert saved.unfilled_zones == 0 and all(r["reference_found"] == "copper" for r in after)
    assert not any(v["type"].startswith("text") for v in run["report"]["violations"])


@needs_kicad
def test_created_board_with_kicad_gets_ports_and_a_harp_plan(tmp_path):
    service = BoardService(tmp_path / "data", kicad_cli=CLI)
    try:
        board = post(service, "boards/create-from-draft", LINE)["id"]
        first = plan(service, board, "add_port", x_mm=3, y_mm=10, layer="F.Cu")
        # The first port edit fills the unfilled ground zone; the baseline DRC is KiCad's after its own refill,
        # so the fill's isolated pour is not new and the candidate passes without a waiver.
        assert first["zones"]["mode"] == "refill" and first["kicad_drc"]["passed"], first["kicad_drc"]
        post(service, f"boards/{board}/edit-accept", {"candidate": first["id"]})
        second = plan(service, board, "add_port", x_mm=27, y_mm=10, layer="F.Cu")
        assert second["zones"]["mode"] == "fixed" and second["kicad_drc"]["passed"]
        post(service, f"boards/{board}/edit-accept", {"candidate": second["id"]})
        rows = post(service, f"boards/{board}/ports")["ports"]
        assert [(r["name"], r["reference_found"]) for r in rows] == [("P1", "copper"), ("P2", "copper")]
        result = post(service, f"boards/{board}/harp-plan", {"net": "RF", **HOST})
        assert result["revision"] == "r0002" and result["admissible"], result["violations"]
    finally:
        service.close()


# ---- WEB-071: HARP result ports carry the board names -----------------------------------------------------

def test_harp_result_names_its_ports_from_the_planned_board_ports(svc):
    from metaclaw_board.tests.test_harp_result_route import result as harp_record
    text, _ = W.board_text_from_draft({**LINE, "ports": TWO_PORTS})
    board = upload(svc, filled(text))
    plan = post(svc, f"boards/{board}/harp-plan", {"net": "RF", **HOST})
    assert plan["admissible"], plan["violations"]
    record = harp_record()
    record["dataset"]["source_input"]["ports"] = plan["request"]["input"]["ports"]
    body = {"net": "RF", "job_id": "0123456789abcdef01234567", "client_request_id": "board-fixture", "result": record}
    out = post(svc, f"boards/{board}/harp-result", body)
    assert [p["name"] for p in out["ports"]] == ["port:P1", "port:P2"]
    estimate = post(svc, f"boards/{board}/estimate", {"net": "RF", "f_min": 1e9, "f_max": 2e9, "n": 3})
    assert [p["name"] for p in estimate["ports"]] == [p["name"] for p in out["ports"]]   # the chart's comparison
    moved = harp_record()
    moved["dataset"]["source_input"]["ports"] = [{**port, "at_mm": [port["at_mm"][0] + 0.5, port["at_mm"][1]]}
                                                 for port in plan["request"]["input"]["ports"]]
    unnamed = post(svc, f"boards/{board}/harp-result", {**body, "result": moved})
    assert all("name" not in p for p in unnamed["ports"])                               # no guessed names
