"""Board edit operations beyond the three planners (WEB-038): vias and component moves.

Byte preservation of each primitive, the candidate-only lifecycle through the
service routes and the worker pipe, and the checks that refuse a candidate.
"""
import json

import pytest

pytest.importorskip("numpy", reason="Board edit engine requires numpy")
pytest.importorskip("shapely", reason="Board edit engine requires shapely")

from metaclaw_board import checks, edit, editing, sexpr
from metaclaw_board.service import BoardService, RequestError

from . import edit_boards as EB

CLI = checks.find_kicad_cli()
needs_kicad = pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")

GND_VIA1 = "00000000-0000-0000-0000-00000000b001"
GND_VIA2 = "00000000-0000-0000-0000-00000000b002"
AUX_VIA = "00000000-0000-0000-0000-00000000b003"
TOP_ZONE = "00000000-0000-0000-0000-00000000b004"
C9 = "00000000-0000-0000-0000-00000000b010"
NEW_OPERATIONS = ("set_via_drill_and_size", "add_stitching_via", "remove_net_vias", "move_component")


def _via(identity, x, y, net, size=0.6, drill=0.3):
    return (f'\t(via (at {x} {y}) (size {size}) (drill {drill}) (layers "F.Cu" "B.Cu") (net "{net}") '
            f'(uuid "{identity}"))\n')


def board_text(newline="\n"):
    """The edit fixture with a top-side ground pour, two stitching vias, a routing via and a free part C9."""
    text = EB.board_text("\n")
    assert text.endswith(")\n")
    ids = iter(f"00000000-0000-0000-0000-00000000b{n:03d}" for n in range(10, 20))
    part = EB._fp("C9", 40, 10, [EB._pad("1", 0.5, 0, 0.5, 0.6, "GND"), EB._pad("2", -0.5, 0, 0.5, 0.6, "GND")],
                  (-1.2, -0.7, 1.2, 0.7))
    while "FIXTURE_ID" in part:
        part = part.replace("FIXTURE_ID", next(ids), 1)
    extra = part
    extra += _via(GND_VIA1, 12, 12, "GND") + _via(GND_VIA2, 16, 12, "GND") + _via(AUX_VIA, 48, 30, "AUX")
    extra += (f'\t(zone (net "GND") (layer "F.Cu") (uuid "{TOP_ZONE}") (hatch edge 0.5) (priority 0)\n'
              f'\t\t(connect_pads (clearance 0.3)) (min_thickness 0.2) (filled_areas_thickness no)\n'
              f'\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))\n'
              f'\t\t(polygon (pts (xy 6 8) (xy 26 8) (xy 26 17) (xy 6 17)))\n'
              f'\t\t(filled_polygon (layer "F.Cu") (pts (xy 6 8) (xy 26 8) (xy 26 17) (xy 6 17)))\n\t)\n')
    return (text[:-2] + extra + ")\n").replace("\n", newline)


def top_level(text):
    doc = edit.Document(text)
    return [(edit.node_uuid(n), sexpr.dumps(n)) for n in doc.root.items[1:] if isinstance(n, sexpr.Node)], doc


@pytest.fixture
def service(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    raw = board_text().encode("utf-8")
    up = svc.dispatch("POST", "/api/board/boards", raw, "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/"

    def call(op, body=None, status=None):
        try:
            return svc.dispatch("POST", route + op, json.dumps(body or {}).encode(), "application/json")
        except RequestError as exc:
            if status is None:
                raise
            assert exc.status == status, str(exc)
            return {"error": str(exc), "status": exc.status}

    def plan(operation, **arguments):
        return call("edit-plan", {"operation": operation, "arguments": arguments})["candidate"]
    call.svc, call.id, call.raw, call.plan, call.route = svc, up["id"], raw, plan, route
    call.stored = tmp_path / "data" / "boards" / up["id"] / "board.kicad_pcb"
    yield call
    svc.close()


# ---- byte preservation of the primitives ------------------------------------------

@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_via_size_edit_changes_only_the_two_number_atoms(newline):
    text = board_text(newline)
    doc = edit.Document(text)
    changes = edit.set_via_size(doc, 0.8, 0.4, net="GND")
    assert {c["id"] for c in changes} == {GND_VIA1, GND_VIA2}
    assert changes[0]["before"] == {"size_mm": 0.6, "drill_mm": 0.3}
    assert changes[0]["after"] == {"size_mm": 0.8, "drill_mm": 0.4}
    new = doc.text()
    before, _ = top_level(text)
    after, _ = top_level(new)
    assert len(before) == len(after)
    assert sorted(a[0] for a, b in zip(before, after) if a[1] != b[1]) == sorted([GND_VIA1, GND_VIA2])
    for identity in (GND_VIA1, GND_VIA2):      # the AUX via keeps its numbers
        old = next(t for i, t in before if i == identity)
        assert next(t for i, t in after if i == identity) == old.replace("(size 0.6) (drill 0.3)",
                                                                         "(size 0.8) (drill 0.4)")
    assert ("\r\n" in new) == (newline == "\r\n")
    # Setting the old numbers again gives the original file, byte for byte.
    edit.set_via_size(doc, 0.6, 0.3, net="GND")
    assert doc.text() == text


def test_via_size_can_change_one_number_and_choose_by_id():
    doc = edit.Document(board_text())
    changes = edit.set_via_size(doc, drill=0.25, vias=[AUX_VIA])
    assert [(c["id"], c["after"]) for c in changes] == [(AUX_VIA, {"size_mm": 0.6, "drill_mm": 0.25})]
    assert edit.set_via_size(doc, drill=0.25, vias=[AUX_VIA]) == []          # already so: nothing changes
    assert doc.text() == board_text().replace(
        f'(drill 0.3) (layers "F.Cu" "B.Cu") (net "AUX") (uuid "{AUX_VIA}")',
        f'(drill 0.25) (layers "F.Cu" "B.Cu") (net "AUX") (uuid "{AUX_VIA}")')


def test_via_size_refusals_change_nothing():
    text = board_text()
    doc = edit.Document(text)
    for kwargs, message in (
            ({}, "needs size_mm"),
            ({"size": 0.8}, "needs vias"),
            ({"size": 0.8, "net": "RF"}, "no vias"),
            ({"size": 0.8, "vias": ["missing"]}, "not on this board"),
            ({"size": 0.8, "vias": [GND_VIA1, GND_VIA1]}, "duplicate"),
            ({"size": 0.8, "vias": [AUX_VIA], "net": "GND"}, "not 'GND'"),
            ({"size": 0.3, "net": "GND"}, "smaller than its pad"),
            ({"drill": 0.6, "net": "GND"}, "smaller than its pad"),
            ({"size": float("nan"), "net": "GND"}, "finite"),
            ({"size": True, "net": "GND"}, "finite"),
            ({"size": 50.0, "net": "GND"}, "finite")):
        with pytest.raises(edit.EditError, match=message):
            edit.set_via_size(doc, **kwargs)
    assert doc.text() == text


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_via_insert_then_remove_restores_exact_bytes(newline):
    text = board_text(newline)
    doc = edit.Document(text)
    change = edit.add_via(doc, 14, 13, 0.6, 0.3, "GND")
    assert change["change"] == "added" and change["kind"] == "via" and change["net"] == "GND"
    new = doc.text()
    before, _ = top_level(text)
    after, parsed = top_level(new)
    assert [row for row in after if row[0] != change["id"]] == before
    inserted = sexpr.dumps(parsed.find_top(change["id"]))
    # The file's own style: one line, the quoted net name of its tracks, after the last via.
    assert inserted == (f'{newline}\t(via (at 14 13) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (free yes) '
                        f'(net "GND") (uuid "{change["id"]}"))')
    order = [identity for identity, _ in after]
    assert order.index(change["id"]) == order.index(AUX_VIA) + 1
    assert [c["id"] for c in edit.remove_vias(doc, [change["id"]])] == [change["id"]]
    assert doc.text() == text


def test_via_block_follows_a_multi_line_file_with_numbered_nets():
    text = ('(kicad_pcb\n\t(version 20221018)\n\t(net 0 "")\n\t(net 1 "GND")\n\t(net 2 "SIG")\n'
            '\t(segment\n\t\t(start 0 0)\n\t\t(end 1 0)\n\t\t(width 0.2)\n\t\t(layer "F.Cu")\n\t\t(net 2)\n'
            '\t\t(tstamp "00000000-0000-0000-0000-0000000000c1")\n\t)\n)\n')
    doc = edit.Document(text)
    change = edit.add_via(doc, 5, 5, 0.6, 0.3, "GND", identity="00000000-0000-0000-0000-0000000000c2")
    assert doc.text() == text.replace(
        '\t)\n)\n', '\t)\n\t(via\n\t\t(at 5 5)\n\t\t(size 0.6)\n\t\t(drill 0.3)\n\t\t(layers "F.Cu" "B.Cu")\n'
        '\t\t(free)\n\t\t(net 1)\n\t\t(tstamp "00000000-0000-0000-0000-0000000000c2")\n\t)\n)\n')
    assert [(v["id"], v["net"]) for v in edit.vias(doc)] == [(change["id"], "GND")]
    # A net already on a routed item is written exactly as that item writes it.
    assert edit.net_reference(doc, "SIG") == "(net 2)"


def test_via_insert_refusals_change_nothing():
    text = board_text()
    doc = edit.Document(text)
    for args, message in (((14, 13, 0.6, 0.3, "NOPE"), "not on this board"),
                          ((14, 13, 0.3, 0.3, "GND"), "smaller than the via pad"),
                          ((12, 12, 0.6, 0.3, "GND"), "already at"),
                          ((float("inf"), 13, 0.6, 0.3, "GND"), "finite coordinate"),
                          ((14, 13, 0.6, 0.3, ""), "nonempty net name")):
        with pytest.raises(edit.EditError, match=message):
            edit.add_via(doc, *args)
    bare = edit.Document('(kicad_pcb\n\t(version 20260206)\n\t(net 1 "GND")\n)\n')
    with pytest.raises(edit.EditError, match="without guessing"):
        edit.add_via(bare, 1, 1, 0.6, 0.3, "GND")
    assert doc.text() == text


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_component_move_changes_only_its_position_atoms(newline):
    text = board_text(newline)
    doc = edit.Document(text)
    change = edit.move_footprint(doc, "C9", 42.5, 11)
    assert change["id"] == C9 and change["reference"] == "C9"
    assert change["before"] == {"position_mm": [40.0, 10.0]} and change["after"] == {"position_mm": [42.5, 11.0]}
    new = doc.text()
    assert new == text.replace(f'(uuid "{C9}") (at 40 10)', f'(uuid "{C9}") (at 42.5 11)') and new != text
    edit.move_footprint(doc, C9, 40, 10)        # by id, back: the original bytes
    assert doc.text() == text


def test_component_move_keeps_the_rotation_atom_and_refuses_what_would_not_follow():
    text = board_text().replace(f'(uuid "{C9}") (at 40 10)', f'(uuid "{C9}") (at 40 10 90)')
    doc = edit.Document(text)
    edit.move_footprint(doc, "C9", 41, 10)
    assert f'(uuid "{C9}") (at 41 10 90)' in doc.text()
    for mutate, message in (
            (lambda t: t.replace('(footprint "test:C9" ', '(footprint "test:C9" (locked yes) '), "locked"),
            (lambda t: t.replace('(footprint "test:C9" ', '(footprint "test:C9" locked '), "locked"),
            (lambda t: t.replace(f'(uuid "{C9}") (at 40 10 90)', f'(uuid "{C9}") (at 40 10 90) (zone (keepout '
                                 '(tracks not_allowed)) (polygon (pts (xy 39 9) (xy 41 9) (xy 41 11))))'),
             "rule area"),
            (lambda t: t.replace('"Reference" "J2"', '"Reference" "C9"'), "2 components are called C9")):
        changed = mutate(text)
        assert changed != text
        blocked = edit.Document(changed)
        with pytest.raises(edit.EditError, match=message):
            edit.move_footprint(blocked, "C9", 45, 10)
        assert blocked.text() == changed
    with pytest.raises(edit.EditError, match="already at"):
        edit.move_footprint(edit.Document(text), "C9", 40, 10)
    with pytest.raises(edit.EditError, match="not on this board"):
        edit.move_footprint(edit.Document(text), "Q7", 1, 1)


# ---- candidate lifecycle through the service routes --------------------------------

PLANS = {
    "set_via_drill_and_size": ({"net": "GND", "size_mm": 0.8, "drill_mm": 0.4}, ("modified", "via", 2)),
    "add_stitching_via": ({"x_mm": 14, "y_mm": 13}, ("added", "via", 1)),
    "remove_net_vias": ({"net": "GND"}, ("removed", "via", 2)),
    "move_component": ({"component": "C9", "dx_mm": 2.5}, ("modified", "footprint", 1)),
}


def test_capabilities_list_the_new_operations_and_no_assistant_accept(service):
    caps = service.svc.dispatch("GET", "/api/board/capabilities", b"", "")
    assert set(NEW_OPERATIONS) <= set(caps["edits"]["operations"])
    assert set(editing.OPERATIONS) == set(caps["edits"]["operations"])
    assert caps["assistant"]["accepts_edits"] is False
    tools = service("assistant-tools", {})
    assert tools["accepts_edits"] is False
    assert not [t["name"] for t in tools["tools"] if "accept" in t["name"].lower()]


@pytest.mark.parametrize("operation", NEW_OPERATIONS)
def test_every_operation_plans_a_candidate_and_only_accept_writes_a_revision(service, operation):
    arguments, (change, kind, count) = PLANS[operation]
    cand = service.plan(operation, **arguments)
    assert cand["schema"] == editing.SCHEMA and cand["operation"] == operation and cand["base"] == "r0000"
    assert cand["accepted"] is False and cand["admissible"], cand["refusals"]
    rows = cand["objects_changed"]
    assert [(r["change"], r["kind"]) for r in rows] == [(change, kind)] * count
    # An inspectable diff: every change says what the object was and what it becomes.
    assert all(("before" in r and "after" in r and r["before"] != r["after"]) for r in rows)
    assert cand["checks"] and all({"check", "object", "passed", "rule_source"} <= set(r) for r in cand["checks"])
    assert cand["kicad_drc"] is None                      # no kicad-cli in this fixture: the verdict stays open
    # Planning stored nothing: the opened board, the head and the revision list are as they were.
    assert service.stored.read_bytes() == service.raw
    listing = service("revisions")
    assert listing["head"] == "r0000" and [r["id"] for r in listing["revisions"]] == ["r0000"]
    # Without KiCad's verdict an accept needs the caller's explicit waiver; then it is one new revision.
    service("edit-accept", {"candidate": cand["id"]}, status=409)
    assert service("revisions")["head"] == "r0000"
    saved = service("edit-accept", {"candidate": cand["id"], "waive_kicad_drc": True})
    assert saved["head"] == "r0001" and saved["revision"]["operation"] == operation
    assert saved["revision"]["parent"] == "r0000" and saved["revision"]["candidate"] == cand["id"]
    assert service.stored.read_bytes() == service.raw     # the opened board is never overwritten
    compare = service("revision-compare", {"a": "r0000", "b": "r0001"})
    assert sorted(r["id"] for r in compare["changes"]) == sorted(r["id"] for r in rows)
    assert {r["change"] for r in compare["changes"]} == {change}
    revision_text = service.svc.dispatch("GET", service.route + "revisions/r0001/file", b"", "").data.decode()
    assert revision_text != service.raw.decode()
    # Everything but the edited top-level items is the opened board's text.
    before, _ = top_level(service.raw.decode())
    after, _ = top_level(revision_text)
    touched = {r["id"] for r in rows}
    assert [row for row in after if row[0] not in touched] == [row for row in before if row[0] not in touched]


def test_assistant_and_plan_routes_never_move_the_head(service):
    for operation in NEW_OPERATIONS:
        service.plan(operation, **PLANS[operation][0])
    service("edit-prewarm", {})
    service("assistant-tools", {})
    assert service("revisions")["head"] == "r0000"
    assert service.stored.read_bytes() == service.raw
    # The assistant surface has no route that accepts: edit-accept is not an assistant call.
    for tool in ("edit-accept", "accept", "edit_accept"):
        assert service("assistant-call", {"tool": tool, "arguments": {}})["status"] == "unknown_tool"
    assert service("revisions")["head"] == "r0000"


def test_stitching_via_takes_the_nets_via_size_and_round_trips_through_remove_added(service):
    cand = service.plan("add_stitching_via", x_mm=14, y_mm=13)
    change = cand["objects_changed"][0]
    assert change["net"] == "GND"                          # the ground net, when none is named
    assert change["after"] == {"position_mm": [14.0, 13.0], "size_mm": 0.6, "drill_mm": 0.3, "free": True}
    rows = {r["check"]: r for r in cand["checks"]}
    assert rows["stitched_layers"]["passed"] and rows["stitched_layers"]["layers"] == ["F.Cu", "B.Cu"]
    assert rows["annular_ring"]["measured_mm"] == 0.15 and rows["annular_ring"]["rule_mm"] == 0.1
    assert rows["hole_to_hole"]["passed"] and rows["hole_to_hole"]["nearest"]["id"] in (GND_VIA1, GND_VIA2)
    service("edit-accept", {"candidate": cand["id"], "waive_kicad_drc": True})
    via = service("via", {"id": change["id"]})["via"]
    assert via["net"] == "GND" and via["position"] == [14.0, 13.0] and via["pad_size"] == 0.6
    undo = service.plan("remove_added", object_id=change["id"])
    assert undo["admissible"] and undo["objects_changed"][0]["kind"] == "via"
    service("edit-accept", {"candidate": undo["id"], "waive_kicad_drc": True})
    text = service.svc.dispatch("GET", service.route + "file", b"", "").data
    assert text == service.raw                             # lossless: the opened board's bytes again


def test_stitching_via_refusals_are_candidates_that_cannot_be_accepted(service):
    lonely = service.plan("add_stitching_via", x_mm=40, y_mm=30)     # ground copper on B.Cu only
    assert not lonely["admissible"]
    assert any("stitched_layers" in r and "1 layer (B.Cu); 2 are needed" in r for r in lonely["refusals"])
    close = service.plan("add_stitching_via", x_mm=20, y_mm=19.5, net="GND")     # 0.05 mm from the RF track
    row = next(r for r in close["checks"] if r["check"] == "copper_clearance")
    assert not row["passed"] and row["nearest"]["id"] == EB.RF_SEG1 and row["measured_mm"] == pytest.approx(0.05)
    thin = service.plan("add_stitching_via", x_mm=14, y_mm=13, size_mm=0.4, drill_mm=0.3)
    assert [r["check"] for r in thin["checks"] if not r["passed"]] == ["annular_ring", "via_diameter"]
    for cand in (lonely, close, thin):
        reply = service("edit-accept", {"candidate": cand["id"], "waive_kicad_drc": True}, status=409)
        assert "fails its checks" in reply["error"]
    assert service("revisions")["head"] == "r0000"
    for arguments, message in (({"x_mm": 14}, "y_mm"), ({"x_mm": 14, "y_mm": 13, "net": "NOPE"}, "not on this board"),
                               ({"x_mm": 12, "y_mm": 12}, "already at"),
                               ({"x_mm": 14, "y_mm": 13, "layers": ["F.Cu"]}, "Unknown add_stitching_via"),
                               ({"x_mm": 14, "y_mm": 13, "zones": "maybe"}, "zones must be one of")):
        reply = service("edit-plan", {"operation": "add_stitching_via", "arguments": arguments}, status=400)
        assert message in reply["error"]


def test_via_size_checks_use_project_minimums_and_tolerate_what_was_already_so(service):
    # The AUX via stands in the bottom ground pour: a clearance violation the board already has.
    cand = service.plan("set_via_drill_and_size", vias=[AUX_VIA], drill_mm=0.35)
    row = next(r for r in cand["checks"] if r["check"] == "copper_clearance")
    assert row["passed"] and "pre-existing violation must not get worse" in row["rule_source"]
    assert cand["admissible"], cand["refusals"]
    grown = service.plan("set_via_drill_and_size", vias=[AUX_VIA], size_mm=0.9)
    row = next(r for r in grown["checks"] if r["check"] == "copper_clearance")
    assert not row["passed"] and row["measured_mm"] < row["pre_existing_mm"]
    thin = service.plan("set_via_drill_and_size", net="GND", drill_mm=0.5)
    assert {r["check"] for r in thin["checks"] if not r["passed"]} == {"annular_ring"}
    # The project's own minimum replaces KiCad's default once the project file is stored.
    project = {"meta": {"version": 3}, "board": {"design_settings": {"rules": {"min_via_annular_width": 0.04}}}}
    service.svc.dispatch("POST", service.route + "project", json.dumps(project).encode(), "application/json")
    thin = service.plan("set_via_drill_and_size", net="GND", drill_mm=0.5)
    ring = next(r for r in thin["checks"] if r["check"] == "annular_ring")
    assert ring["passed"] and ring["rule_mm"] == 0.04 and "min_via_annular_width" in ring["rule_source"]
    reply = service("edit-plan", {"operation": "set_via_drill_and_size",
                                  "arguments": {"net": "GND", "size_mm": 0.6, "drill_mm": 0.3}}, status=400)
    assert "already has that pad and drill" in reply["error"]


def test_removing_a_via_that_carries_a_route_is_refused(service):
    cand = service.plan("remove_net_vias", net="AUX")
    assert not cand["admissible"] and cand["objects_changed"][0]["id"] == AUX_VIA
    row = cand["checks"][0]
    assert row["check"] == "routed_tracks" and row["track_ends"] == 2 and row["nearest"]["kind"] == "track"
    assert "2 track ends of AUX on this via" in cand["refusals"][0]
    service("edit-accept", {"candidate": cand["id"], "waive_kicad_drc": True}, status=409)
    one = service.plan("remove_net_vias", net="GND", vias=[GND_VIA2])
    assert one["admissible"] and [c["id"] for c in one["objects_changed"]] == [GND_VIA2]
    reply = service("edit-plan", {"operation": "remove_net_vias", "arguments": {"net": "GND", "vias": [AUX_VIA]}},
                    status=400)
    assert "not 'GND'" in reply["error"]
    reply = service("edit-plan", {"operation": "remove_net_vias", "arguments": {"vias": [GND_VIA1]}}, status=400)
    assert "net must be a nonempty string" in reply["error"]


def test_component_move_checks_and_the_moved_pads(service):
    cand = service.plan("move_component", component="C9", x_mm=42.5, y_mm=11)
    assert cand["admissible"], cand["refusals"]
    assert {r["check"] for r in cand["checks"]} >= {"copper_clearance", "edge_clearance", "courtyard_overlap",
                                                    "inside_board", "attached_routing", "keepout"}
    service("edit-accept", {"candidate": cand["id"], "waive_kicad_drc": True})
    part = service("component", {"reference": "C9"})
    assert part["revision"] == "r0001" and part["component"]["position"] == [42.5, 11.0]
    assert sorted(p["position"] for p in part["component"]["pads"]) == [[42.0, 11.0], [43.0, 11.0]]
    # A part without pads moves too (the blocker U1), by an offset.
    moved = service.plan("move_component", component="U1", dy_mm=1)
    assert moved["admissible"] and moved["objects_changed"][0]["after"] == {"position_mm": [30.0, 5.5]}


def test_component_move_refusals(service):
    routed = service.plan("move_component", component="R1", dx_mm=3)
    row = next(r for r in routed["checks"] if r["check"] == "attached_routing")
    assert not row["passed"] and row["attached"] == 1 and row["nearest"]["kind"] == "track"
    overlap = service.plan("move_component", component="C9", x_mm=40, y_mm=4)
    row = next(r for r in overlap["checks"] if r["check"] == "courtyard_overlap")
    assert not row["passed"] and row["overlap_mm2"] > 0 and "U1" in row["nearest"]["label"]
    outside = service.plan("move_component", component="C9", x_mm=59.5, y_mm=1)
    failed = {r["check"] for r in outside["checks"] if not r["passed"]}
    assert {"inside_board", "edge_clearance"} <= failed
    near = service.plan("move_component", component="C9", x_mm=20, y_mm=19.4)      # pads beside the RF track
    row = next(r for r in near["checks"] if r["check"] == "copper_clearance")
    assert not row["passed"] and row["nearest"]["id"] == EB.RF_SEG1
    for cand in (routed, overlap, outside, near):
        assert not cand["admissible"]
        service("edit-accept", {"candidate": cand["id"], "waive_kicad_drc": True}, status=409)
    assert service("revisions")["head"] == "r0000"
    for arguments, message in (({"component": "C9"}, "needs x_mm and y_mm"),
                               ({"component": "C9", "x_mm": 1}, "needs x_mm and y_mm"),
                               ({"component": "C9", "x_mm": 1, "y_mm": 1, "dx_mm": 1}, "needs x_mm and y_mm"),
                               ({"component": "Q7", "dx_mm": 1}, "not on this board"),
                               ({"component": "C9", "dx_mm": 0}, "already at"),
                               ({"component": "C9", "dx_mm": 1, "rotation": 90}, "Unknown move_component")):
        reply = service("edit-plan", {"operation": "move_component", "arguments": arguments}, status=400)
        assert message in reply["error"]


def test_a_candidate_from_an_older_head_is_refused_after_another_accept(service):
    first = service.plan("add_stitching_via", x_mm=14, y_mm=13)
    second = service.plan("move_component", component="C9", dx_mm=2.5)
    service("edit-accept", {"candidate": first["id"], "waive_kicad_drc": True})
    reply = service("edit-accept", {"candidate": second["id"], "waive_kicad_drc": True}, status=409)
    assert "the head is now r0001" in reply["error"]
    again = service.plan("move_component", component="C9", dx_mm=2.5)
    assert again["base"] == "r0001"
    assert service("edit-accept", {"candidate": again["id"], "waive_kicad_drc": True})["head"] == "r0002"
    assert service("revision-undo")["head"] == "r0001"


# ---- the worker pipe and KiCad's referee -------------------------------------------

def test_new_operations_through_the_real_worker_pipe(tmp_path):
    from .test_worker import PipeWorker
    worker = PipeWorker(tmp_path / "pipe-data")
    try:
        caps = worker.request("GET", "capabilities")
        assert set(NEW_OPERATIONS) <= set(caps["edits"]["operations"])
        uploaded = worker.request("POST", "boards", raw=board_text("\r\n").encode("utf-8"),
                                  content_type="application/octet-stream")
        route = "boards/" + uploaded["id"]
        for number, operation in enumerate(NEW_OPERATIONS, start=1):
            if operation == "remove_net_vias":
                arguments = {"net": "GND", "vias": [GND_VIA2]}
            else:
                arguments = PLANS[operation][0]
            cand = worker.request("POST", route + "/edit-plan", {"operation": operation,
                                                                 "arguments": arguments})["candidate"]
            assert cand["admissible"], cand["refusals"]
            assert worker.request("POST", route + "/revisions")["head"] == f"r{number - 1:04d}"
            saved = worker.request("POST", route + "/edit-accept", {"candidate": cand["id"],
                                                                    "waive_kicad_drc": True})
            assert saved["head"] == f"r{number:04d}"
        refused = worker.request("POST", route + "/edit-plan", {"operation": "remove_net_vias",
                                                                "arguments": {"net": "AUX"}})["candidate"]
        assert not refused["admissible"]
        error = worker.request("POST", route + "/edit-accept", {"candidate": refused["id"],
                                                                "waive_kicad_drc": True}, status=409)
        assert error["kind"] == "EditRefused"
    finally:
        worker.close()


@needs_kicad
def test_kicad_referees_a_stitching_via_and_a_via_size_change(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=CLI)
    try:
        up = svc.dispatch("POST", "/api/board/boards", board_text().encode("utf-8"), "application/octet-stream")
        call = lambda op, body: svc.dispatch("POST", f"/api/board/boards/{up['id']}/{op}",
                                             json.dumps(body).encode(), "application/json")
        cand = call("edit-plan", {"operation": "add_stitching_via", "arguments": {"x_mm": 14, "y_mm": 13}})["candidate"]
        assert cand["admissible"], cand["refusals"]
        assert cand["kicad_drc"] is not None and cand["kicad_drc"]["run"]
        assert cand["kicad_drc"]["passed"], cand["kicad_drc"]["new"]
        saved = call("edit-accept", {"candidate": cand["id"]})
        assert saved["head"] == "r0001" and saved["revision"]["kicad_drc"]["passed"]
        cand = call("edit-plan", {"operation": "set_via_drill_and_size",
                                  "arguments": {"net": "GND", "size_mm": 0.8, "drill_mm": 0.4}})["candidate"]
        assert len(cand["objects_changed"]) == 3 and cand["admissible"], cand["refusals"]
        assert cand["kicad_drc"]["run"] and cand["kicad_drc"]["passed"], cand["kicad_drc"]["new"]
        # A moved part keeps the violations it already had (library note, unrouted pads), now reported
        # at its new place: they are not new, so KiCad's comparison passes.
        moved = call("edit-plan", {"operation": "move_component",
                                   "arguments": {"component": "C9", "dx_mm": 2.5}})["candidate"]
        assert moved["admissible"], moved["refusals"]
        assert moved["kicad_drc"]["run"] and moved["kicad_drc"]["passed"], moved["kicad_drc"]["new"]
        assert moved["kicad_drc"]["base_count"] == moved["kicad_drc"]["candidate_count"]
        # A via beside the RF track fails the geometry checks and KiCad's comparison alike.
        bad = call("edit-plan", {"operation": "add_stitching_via",
                                 "arguments": {"x_mm": 20, "y_mm": 19.5, "net": "GND"}})["candidate"]
        assert not bad["admissible"] and not bad["kicad_drc"]["passed"]
    finally:
        svc.close()
