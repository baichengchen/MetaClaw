"""Board edit engine on synthetic boards: byte preservation, checks, solvers, revisions, service."""
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board edit engine requires numpy")
pytest.importorskip("shapely", reason="Board edit engine requires shapely")

from metaclaw_board import checks, edit, impedance, placement, region as R, sexpr
from metaclaw_board.board import Board
from metaclaw_board.service import App, BoardService, RequestError

from . import edit_boards as EB

CLI = checks.find_kicad_cli()
needs_kicad = pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")


def top_level(text):
    doc = edit.Document(text)
    return [(edit.node_uuid(n) if isinstance(n, sexpr.Node) else None, sexpr.dumps(n)) for n in doc.root.items[1:]], doc


def atoms(node):
    out = []

    def walk(x):
        if isinstance(x, sexpr.Atom):
            out.append(x.text)
        else:
            for c in x.items:
                walk(c)
    walk(node)
    return out


@pytest.fixture
def service(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    source = EB.write(tmp_path)
    up = svc.dispatch("POST", "/api/board/boards", source.read_bytes(), "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/"

    def call(op, body=None, status=None):
        try:
            return svc.dispatch("POST", route + op, json.dumps(body or {}).encode(), "application/json")
        except RequestError as exc:
            if status is None:
                raise
            assert exc.status == status, str(exc)
            return {"error": str(exc), "status": exc.status}
    call.svc, call.id, call.source = svc, up["id"], source
    call.stored = tmp_path / "data" / "boards" / up["id"] / "board.kicad_pcb"
    return call


# ---- byte preservation -------------------------------------------------------

@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_width_edit_changes_only_width_atoms(newline):
    text = EB.board_text(newline)
    doc = edit.Document(text)
    assert doc.text() == text
    changes = edit.set_track_width(doc, "RF", "F.Cu", 0.5)
    assert {c["id"] for c in changes} == {EB.RF_SEG1, EB.RF_SEG2}
    new = doc.text()
    before, a = top_level(text)
    after, b = top_level(new)
    assert len(before) == len(after) and a.tail == b.tail
    differing = [(x, y) for x, y in zip(before, after) if x[1] != y[1]]
    assert sorted(x[0] for x, _ in differing) == sorted([EB.RF_SEG1, EB.RF_SEG2])
    for x, y in differing:
        na, nb = atoms(a.find_top(x[0])), atoms(b.find_top(x[0]))
        diff = [(p, q) for p, q in zip(na, nb) if p != q]
        assert len(na) == len(nb) and diff == [("0.3", "0.5")]
    # Only those bytes differ: replacing back the two width atoms gives the original.
    assert new.replace("(width 0.5)", "(width 0.3)") == text
    assert ("\r\n" in new) == (newline == "\r\n")


def test_hole_insert_then_remove_restores_exact_bytes():
    text = EB.board_text("\r\n")
    doc = edit.Document(text)
    change = edit.add_mounting_hole(doc, 10, 36, edit.hole_spec())
    new = doc.text()
    before, _ = top_level(text)
    after, b = top_level(new)
    assert len(after) == len(before) + 1
    assert [x for x in after if x[0] != change["id"]] == before
    inserted = b.find_top(change["id"])
    assert inserted.head == "footprint" and "\n" not in sexpr.dumps(inserted).replace("\r\n", "")
    assert sexpr.dumps(inserted).startswith("\r\n\t(footprint \"MountingHole_3.2mm_M3\"")
    edit.remove_object(doc, change["id"])
    assert doc.text() == text


def test_set_track_width_refusals():
    doc = edit.Document(EB.board_text())
    with pytest.raises(edit.EditError, match="not on this board"):
        edit.set_track_width(doc, "RF", "F.Cu", 0.5, ["missing"])
    with pytest.raises(edit.EditError, match="not 'RF'"):
        edit.set_track_width(doc, "RF", "F.Cu", 0.5, [EB.AUX_SEG])
    with pytest.raises(edit.EditError, match="duplicate"):
        edit.set_track_width(doc, "RF", "F.Cu", 0.5, [EB.RF_SEG1, EB.RF_SEG1])
    with pytest.raises(edit.EditError, match="width"):
        edit.set_track_width(doc, "RF", "F.Cu", 0.0)
    with pytest.raises(edit.EditError, match="no tracks on B.Cu"):
        edit.set_track_width(doc, "RF", "B.Cu", 0.5)
    assert doc.text() == EB.board_text()


def test_mounting_hole_footprint_matches_kicad_library():
    if CLI is None:
        pytest.skip("kicad-cli and its footprint library are not installed")
    library = Path(CLI).parents[1] / "share" / "kicad" / "footprints" / "MountingHole.pretty"
    for plated in (False, True):
        name = "MountingHole_3.2mm_M3" + ("_Pad" if plated else "")
        source = library / f"{name}.kicad_mod"
        if not source.is_file():
            pytest.skip(f"{source} is absent")
        ref, _ = sexpr.parse(source.read_text(encoding="utf-8"))
        spec = edit.hole_spec(plated=plated, net="GND" if plated else None)
        mine, _ = sexpr.parse(edit.mounting_hole_block(spec, 1, 2, "H1"))
        assert mine.vals()[0] == name
        assert mine.find("descr").vals() == ref.find("descr").vals()
        for key in ("size", "drill", "layers"):
            assert mine.find("pad").find(key).vals() == ref.find("pad").find(key).vals()
        assert mine.find("pad").vals()[1:] == ref.find("pad").vals()[1:]
        circles = lambda n: sorted((c.find("layer").vals()[0], c.find("end").vals()) for c in n.find_all("fp_circle"))
        assert circles(mine) == circles(ref)


# ---- checks ----------------------------------------------------------------

def test_design_rules_from_project_and_overrides(tmp_path):
    board = EB.write(tmp_path)
    rules = checks.design_rules(board)
    assert rules["clearance_mm"] == 0.2 and rules.sources["clearance_mm"].startswith("KiCad 10 default")
    board.with_suffix(".kicad_pro").write_text(json.dumps({
        "board": {"design_settings": {"rules": {"min_clearance": 0.1, "min_copper_edge_clearance": 0.3}}},
        "net_settings": {"classes": [{"name": "Default", "clearance": 0.15}, {"name": "RFC", "clearance": 0.4}],
                         "netclass_patterns": [{"netclass": "RFC", "pattern": "RF*"}]}}), encoding="utf-8")
    rules = checks.design_rules(board, {"hole_clearance_mm": 0.3})
    assert rules["clearance_mm"] == 0.15 and rules["copper_edge_clearance_mm"] == 0.3
    assert rules["hole_clearance_mm"] == 0.3 and rules.sources["hole_clearance_mm"] == "request override"
    assert rules.clearance("RF", "AUX")[0] == 0.4 and rules.clearance("GND", "AUX")[0] == 0.15
    with pytest.raises(ValueError, match="Unknown design rule"):
        checks.design_rules(board, {"bogus": 1})
    with pytest.raises(ValueError, match="finite"):
        checks.design_rules(board, {"clearance_mm": -1})


def test_compare_drc_rule():
    def v(kind, *items):
        return {"type": kind, "items": [{"uuid": u, "pos": {"x": x, "y": 0}} for u, x in items]}
    base = {"violations": [v("a", ("1", 0)), v("bridge", ("m", 1), ("t", 2)), v("bridge", ("n", 3), ("s", 4))]}
    same = {"violations": [v("a", ("1", 0)), v("bridge", ("m", 1), ("u", 5)), v("bridge", ("o", 6), ("p", 7))]}
    out = checks.compare_drc(base, same)
    assert (out["matched_exactly"], out["matched_partially"], out["repaired_count"], out["passed"]) == (1, 1, 1, True)
    more = {"violations": same["violations"] + [v("bridge", ("q", 8), ("r", 9))]}
    assert checks.compare_drc(base, more)["new_count"] == 1
    touched = {"violations": [v("a", ("1", 0)), v("bridge", ("m", 1), ("t", 2)), v("bridge", ("hole", 6), ("p", 7))]}
    out = checks.compare_drc(base, touched, edited_ids={"hole"})
    assert out["new_count"] == 1 and out["new"][0]["items"][0]["uuid"] == "hole"
    assert checks.compare_drc(base, {"violations": [v("clearance", ("1", 0))]})["passed"] is False


def test_silkscreen_svg_parser():
    svg = ('<svg><g style="fill:none; stroke:#000; stroke-width:0.2;">'
           '<path d="M1 1\nL3 1\n" /><circle cx="10" cy="10" r="1" /></g>'
           '<path style="fill:#F2EDA1; stroke:none;" d="M 20,20 22,20 22,22 20,22 Z" /></svg>')
    g = checks.silkscreen_svg(svg)
    from shapely.geometry import Point
    assert g.distance(Point(2, 2)) == pytest.approx(0.9, abs=1e-3)       # stroke half width 0.1
    assert g.distance(Point(10, 10)) == pytest.approx(0.9, abs=2e-3)     # ring, inner radius 0.9
    assert g.contains(Point(21, 21))


def scene_of(text, tmp_path, **rules):
    path = tmp_path / "scene.kicad_pcb"
    path.write_bytes(text.encode())
    board = Board(path, text=text)
    return board, checks.Scene(board, checks.design_rules(path, rules or None), R.guess_reference(board))


def test_track_checks_measure_exact_gaps(tmp_path):
    board, scene = scene_of(EB.board_text(), tmp_path)
    from shapely.geometry import LineString
    core = LineString([(30, 20), (56, 20)])
    rows = {r["check"]: r for r in checks.track_checks(scene, "RF", "F.Cu", EB.RF_SEG2, core, 0.8)}
    gap = EB.AUX_OFFSET - EB.AUX_WIDTH / 2 - 0.4
    assert rows["copper_clearance"]["measured_mm"] == pytest.approx(gap, abs=1e-9)
    assert rows["copper_clearance"]["nearest"]["net"] == "AUX" and rows["copper_clearance"]["passed"]
    bad = {r["check"]: r for r in checks.track_checks(scene, "RF", "F.Cu", EB.RF_SEG2, core, 0.9)}
    assert not bad["copper_clearance"]["passed"] and bad["copper_clearance"]["rule_mm"] == 0.2


def test_hole_checks_each_rule(tmp_path):
    board, scene = scene_of(EB.board_text(), tmp_path)
    npth = edit.hole_spec()
    pad = edit.hole_spec(plated=True, net="GND")
    fail = lambda rows: {r["check"]: r for r in rows if not r["passed"]}
    on_track = fail(checks.hole_checks(scene, 12, 20, npth, "clear"))
    assert on_track["hole_to_copper"]["nearest"]["net"] == "RF"
    assert on_track["hole_to_ground_copper"]["nearest"]["kind"] == "zone_fill"
    assert set(fail(checks.hole_checks(scene, 12, 20, npth, "clear", skip_ground_fills=True))) == {"hole_to_copper"}
    assert set(fail(checks.hole_checks(scene, 10, 36, pad, "bond"))) == set()
    edge = fail(checks.hole_checks(scene, 10, 37, pad, "bond"))
    assert set(edge) == {"hole_to_edge"} and edge["hole_to_edge"]["measured_mm"] == pytest.approx(-0.2, abs=1e-9)
    comp = fail(checks.hole_checks(scene, 30, 8, pad, "bond"))
    assert comp["hole_to_component"]["nearest"]["label"].startswith("U1")
    near_pad = fail(checks.hole_checks(scene, 28, 34, pad, "bond"))
    assert "hole_to_pad" in near_pad or "hole_to_component" in near_pad
    with pytest.raises(ValueError, match="bond"):
        checks.hole_checks(scene, 10, 36, npth, "bond")


# ---- solvers ---------------------------------------------------------------

def test_impedance_solver_reaches_target_or_names_neighbour(tmp_path):
    board, scene = scene_of(EB.board_text(), tmp_path)
    region = R.extract(board, "RF")
    required = impedance.width_for(region, "F.Cu", 50.0)
    assert impedance.line_estimate(region, "F.Cu", required)[0] == pytest.approx(50.0, abs=1e-6)
    result = impedance.solve(board, scene, region, "RF", "F.Cu", 50.0)
    seg = {s["segment"]: s for s in result["segments"]}
    one, two = seg[EB.RF_SEG1], seg[EB.RF_SEG2]
    assert one["outcome"] == "target reached" and one["new_width_mm"] == pytest.approx(impedance.ceil_grid(required))
    assert one["new_z0_ohm"] == pytest.approx(50.0, abs=0.05) and one["limited_by"] is None
    expected = round(2 * (EB.AUX_OFFSET - EB.AUX_WIDTH / 2 - 0.2), 6)
    assert two["outcome"] == "clearance limited" and two["new_width_mm"] == pytest.approx(expected, abs=1e-9)
    limit = two["limited_by"][0]
    assert limit["check"] == "copper_clearance" and limit["nearest"]["net"] == "AUX"
    assert limit["measured_mm_at_final_width"] == pytest.approx(0.2, abs=1e-6) and limit["rule_mm"] == 0.2
    assert two["old_z0_ohm"] == one["old_z0_ohm"] and two["new_z0_ohm"] > 50
    # Same estimate as the selection details of the service.
    app = App(tmp_path / "scene.kicad_pcb")
    line = app.selection_json("RF")["lines"][0]
    assert line["width"] == 0.3 and line["z0"] == round(one["old_z0_ohm"], 2)


def test_impedance_solver_reports_segment_that_cannot_improve(tmp_path):
    board, scene = scene_of(EB.board_text(), tmp_path, clearance_mm=EB.AUX_OFFSET - EB.AUX_WIDTH / 2 - 0.15)
    region = R.extract(board, "RF")
    two = next(s for s in impedance.solve(board, scene, region, "RF", "F.Cu", 50.0)["segments"]
               if s["segment"] == EB.RF_SEG2)
    assert two["outcome"] == "cannot widen" and not two["improved"]
    assert two["new_width_mm"] == 0.3 and two["limited_by"][0]["nearest"]["net"] == "AUX"


def test_placement_one_per_edge_with_refusal(tmp_path):
    board, scene = scene_of(EB.board_text(), tmp_path)
    assert len(placement.straight_edges(scene.outline)) == 8
    pad = edit.hole_spec(plated=True, net="GND")
    result = placement.place(scene, pad, "bond", "fixed")
    edges = {e["edge"]: e for e in result["edges"]}
    top = next(i for i, e in edges.items() if e["start_mm"][1] == 0 and e["end_mm"][1] == 0)
    assert edges[top]["refused"] and "U1" in edges[top]["refusal"]
    placed = [e for e in edges.values() if not e["refused"]]
    assert len(placed) == result["placed"] == 6
    for e in edges.values():
        if e["refused"]:
            assert e["refusal"].startswith("no legal position") and any(not r["passed"] for r in e["checks"])
    for e in placed:
        assert all(r["passed"] for r in e["checks"]) and e["min_slack_mm"] >= 0
        assert e["inset_mm"] == pytest.approx(placement.inset_for(pad, scene.rules))
    # Deeper insets find a legal position below the blocker.
    deeper = placement.place(scene, pad, "bond", "fixed", edges=[top], inset_search_mm=6)["edges"][0]
    assert not deeper["refused"] and deeper["inset_mm"] > placement.inset_for(pad, scene.rules)
    # Without the blocker every one of the eight edges gets a hole, all checks passing.
    _, open_scene = scene_of(EB.board_text(blocker=False), tmp_path)
    free = placement.place(open_scene, pad, "bond", "fixed")
    assert free["placed"] == 8 and all(all(r["passed"] for r in e["checks"]) for e in free["edges"])
    # A non-plated hole that must clear ground refuses every edge over the fixed ground fill.
    npth = placement.place(scene, edit.hole_spec(), "clear", "fixed")
    assert npth["placed"] == 0
    assert all("hole_to_ground_copper" in e["refusal"] for e in npth["edges"] if e["candidates"])


# ---- service: plan, accept, revisions ---------------------------------------

def test_service_width_edit_revision_cycle(service):
    original = service.stored.read_bytes()
    plan = service("edit-plan", {"operation": "set_track_width",
                                 "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.5}})["candidate"]
    assert plan["admissible"] and plan["base"] == "r0000" and plan["kicad_drc"] is None
    assert {c["id"] for c in plan["objects_changed"]} == {EB.RF_SEG1, EB.RF_SEG2}
    assert all(r["measured_mm"] is not None for r in plan["checks"] if r["check"] == "copper_clearance")
    refused = service("edit-accept", {"candidate": plan["id"]}, status=409)
    assert "kicad-cli" in refused["error"]
    accepted = service("edit-accept", {"candidate": plan["id"], "waive_kicad_drc": True})
    rev = accepted["revision"]
    assert accepted["head"] == rev["id"] == "r0001" and rev["parent"] == "r0000"
    assert rev["kicad_drc"]["run"] is False and rev["kicad_drc"]["waived_by"] == "caller"
    assert rev["operation"] == "set_track_width" and rev["checks"] and rev["created_at"].endswith("+00:00")
    assert service.stored.read_bytes() == original                      # the opened board is untouched
    stored = service.svc.revision_root / service.id / "r0001" / "board.kicad_pcb"
    assert stored.read_bytes().replace(b"(width 0.5)", b"(width 0.3)") == original
    listed = service.svc.dispatch("GET", f"/api/board/boards/{service.id}/revisions", b"", "")
    assert [r["id"] for r in listed["revisions"]] == ["r0000", "r0001"] and listed["head"] == "r0001"
    # Each row names the candidate the revision was accepted from (none for the opened board), as its record does.
    assert [r["candidate"] for r in listed["revisions"]] == [None, plan["id"]] and rev["candidate"] == plan["id"]
    diff = service("revision-compare", {"a": "r0000", "b": "r0001"})
    assert sorted(c["id"] for c in diff["changes"]) == sorted([EB.RF_SEG1, EB.RF_SEG2])
    assert {(c["before"]["width_mm"], c["after"]["width_mm"]) for c in diff["changes"]} == {(0.3, 0.5)}
    assert diff["changes"][0]["after"]["svg"] and diff["changes"][0]["before"]["points_mm"]
    assert service("revision-undo") == {"ok": True, "head": "r0000", "undone": "r0001"}
    assert service("revision-undo", status=409)["status"] == 409
    assert service("revision-restore", {"revision": "r0001"})["head"] == "r0001"
    assert service("revision-restore", {"revision": "r0009"}, status=404)["status"] == 404
    layer = service("revision-layer", {"revision": "r0001", "name": "F.Cu"})
    assert any(p["net"] == "RF" for p in layer["paths"])
    assert service("revision", {"revision": "r0001"})["revision"]["id"] == "r0001"
    # A later edit builds on the head and records its parent.
    second = service("edit-plan", {"operation": "set_track_width",
                                   "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.6,
                                                 "segments": [EB.RF_SEG1]}})["candidate"]
    assert second["base"] == "r0001"
    rev2 = service("edit-accept", {"candidate": second["id"], "waive_kicad_drc": True})["revision"]
    assert rev2["parent"] == "r0001"


def test_service_refusals(service):
    wide = service("edit-plan", {"operation": "set_track_width",
                                 "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 1.2,
                                               "segments": [EB.RF_SEG2]}})["candidate"]
    assert not wide["admissible"]
    assert any("copper_clearance" in r and "AUX" in r for r in wide["refusals"])
    row = next(r for r in wide["checks"] if r["check"] == "copper_clearance")
    assert row["measured_mm"] == pytest.approx(EB.AUX_OFFSET - EB.AUX_WIDTH / 2 - 0.6, abs=1e-9)
    assert service("edit-accept", {"candidate": wide["id"], "waive_kicad_drc": True}, status=409)["status"] == 409
    assert service("edit-plan", {"operation": "explode"}, status=400)["status"] == 400
    assert service("edit-plan", {"operation": "set_track_width", "arguments": {"net": "RF"}}, status=400)
    assert service("edit-plan", {"operation": "set_track_width", "arguments": {
        "net": "RF", "layer": "F.Cu", "width_mm": 0.5, "segments": [EB.AUX_SEG]}}, status=400)
    assert service("edit-plan", {"operation": "add_mounting_hole", "arguments": {"x_mm": 10, "y_mm": 36}},
                   status=409)["error"].startswith("zones refill requires kicad-cli")
    assert service("edit-check", {"candidate": wide["id"]}, status=409)["status"] == 409
    assert service("edit-accept", {"candidate": "feedfeed"}, status=404)["status"] == 404
    assert service("edit-plan", {"operation": "remove_added", "arguments": {"object_id": EB.RF_SEG1}},
                   status=400)["error"].startswith("Object")
    assert service("edit-plan", {"operation": "set_track_width", "base": "r0042",
                                 "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.5}}, status=404)


def test_service_hole_add_and_remove_restore_bytes(service):
    original = service.stored.read_bytes()
    plan = service("edit-plan", {"operation": "add_mounting_hole", "arguments": {
        "x_mm": 10, "y_mm": 36, "plated": True, "zones": "fixed"}})["candidate"]
    assert plan["admissible"], plan["refusals"]
    rows = {r["check"]: r for r in plan["checks"]}
    assert rows["hole_to_ground_copper"]["rule_mm"] is None                    # bonded
    assert rows["hole_to_silkscreen"]["silk_measured"] is False                     # no kicad-cli
    hole = plan["objects_changed"][0]
    assert hole["kind"] == "mounting_hole" and hole["after"]["plated"] and hole["net"] == "GND"
    service("edit-accept", {"candidate": plan["id"], "waive_kicad_drc": True})
    removal = service("edit-plan", {"operation": "remove_added", "arguments": {"object_id": hole["id"]}})
    removal = removal["candidate"]
    assert removal["admissible"] and removal["base"] == "r0001"
    entry = service.svc.app(service.id).editor.candidates[removal["id"]]
    assert entry["text"].encode() == original                                 # byte-identical to the opened board
    service("edit-accept", {"candidate": removal["id"], "waive_kicad_drc": True})
    diff = service("revision-compare", {"a": "r0000", "b": "r0002"})
    assert diff["changes"] == []
    blocked = service("edit-plan", {"operation": "add_mounting_hole", "arguments": {
        "x_mm": 12, "y_mm": 20, "zones": "fixed"}})["candidate"]
    assert not blocked["admissible"]
    assert any(r.startswith("hole_to_copper") and "RF" in r for r in blocked["refusals"])
    assert any(r.startswith("hole_to_ground_copper") and "zone fill" in r for r in blocked["refusals"])


def test_service_solvers(service):
    imp = service("edit-plan", {"operation": "impedance_target",
                                "arguments": {"net": "RF", "layer": "F.Cu", "target_ohm": 50}})["candidate"]
    assert imp["admissible"] and imp["summary"].startswith("Impedance target 50.0 ohm: 2 segments, 1 reached")
    holes = service("edit-plan", {"operation": "mounting_holes_per_edge",
                                  "arguments": {"plated": True, "zones": "fixed"}})["candidate"]
    assert holes["admissible"] and holes["results"]["placed"] == 6
    assert sum(c["kind"] == "mounting_hole" for c in holes["objects_changed"]) == 6
    refs = sorted(c["reference"] for c in holes["objects_changed"])
    assert refs == sorted(f"H{i}" for i in range(1, 7))


def test_revision_storage_is_removed_with_board(service):
    plan = service("edit-plan", {"operation": "set_track_width",
                                 "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.5}})["candidate"]
    service("edit-accept", {"candidate": plan["id"], "waive_kicad_drc": True})
    folder = service.svc.revision_root / service.id
    assert folder.is_dir()
    assert service("remove") == {"ok": True, "id": service.id}
    assert not folder.exists()


# ---- KiCad referee on the synthetic board ------------------------------------

@needs_kicad
def test_kicad_refill_drc_and_accept_npth(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=CLI)
    source = EB.write(tmp_path, blocker=False)
    up = svc.dispatch("POST", "/api/board/boards", source.read_bytes(), "application/octet-stream")
    call = lambda op, body: svc.dispatch("POST", f"/api/board/boards/{up['id']}/{op}",
                                         json.dumps(body).encode(), "application/json")
    plan = call("edit-plan", {"operation": "add_mounting_hole", "arguments": {"x_mm": 10, "y_mm": 36}})["candidate"]
    assert plan["admissible"], plan["refusals"]
    zones = plan["zones"]["zones_changed"]
    assert [z["id"] for z in zones] == [EB.GND_ZONE]
    area = zones[0]["layers"]["B.Cu"]
    assert area["area_after_mm2"] < area["area_before_mm2"]
    rows = {r["check"]: r for r in plan["checks"]}
    assert rows["hole_to_ground_copper"]["passed"] and rows["hole_to_ground_copper"]["measured_mm"] >= 0.25
    assert rows["hole_to_silkscreen"].get("silk_measured") is not False
    drc = call("edit-check", {"candidate": plan["id"]})["kicad_drc"]
    assert drc["run"] and drc["passed"], drc["new"]
    rev = call("edit-accept", {"candidate": plan["id"]})["revision"]
    assert rev["kicad_drc"]["passed"] and rev["id"] == "r0001"


def test_edit_routes_through_the_real_worker_pipe(tmp_path):
    from .test_worker import PipeWorker
    worker = PipeWorker(tmp_path / "pipe-data")
    try:
        caps = worker.request("GET", "capabilities")
        assert "edit-plan" in caps["edits"]["routes"] and "impedance_target" in caps["edits"]["operations"]
        uploaded = worker.upload()
        route = "boards/" + uploaded["id"]
        plan = worker.request("POST", route + "/edit-plan", {"operation": "set_track_width", "arguments": {
            "net": "RF", "layer": "F.Cu", "width_mm": 0.6}})["candidate"]
        assert plan["admissible"] and plan["objects_changed"][0]["after"]["width_mm"] == 0.6
        rev = worker.request("POST", route + "/edit-accept", {"candidate": plan["id"], "waive_kicad_drc": True})
        assert rev["head"] == "r0001"
        assert worker.request("GET", route + "/revisions")["head"] == "r0001"
        refused = worker.request("POST", route + "/edit-accept", {"candidate": "nope"}, status=404)
        assert refused["kind"] == "EditRefused"
        # RT-017: selection defaults to head (r0001) and explicit r0000 still reads the opened board.
        assert worker.request("POST", route + "/selection", {"net": "RF"})["widths"] == [0.6]
        assert worker.request("POST", route + "/selection", {"net": "RF", "revision": "r0000"})["widths"] == [0.55]
    finally:
        worker.close()
