"""The requests the page sends after Accept: same answers as before, computed once (CLOSE-PY, 2026-11-13).

``revision-layer``, ``revision-compare`` and ``selection`` of an accepted
revision are checked against the formulas they replaced (``geom.copper`` with
``geom.svg_path``; ``objects.components`` for a footprint row) and against a
new service that reads the same data root with nothing prepared. The parts
they are built from (a document parsed from its parent, merged copper taken
over per net, one footprint's row, the request gate) have their own tests.
"""
import json
from pathlib import Path
import sys
import threading
import time

import pytest

pytest.importorskip("numpy", reason="Board edit engine requires numpy")
pytest.importorskip("shapely", reason="Board edit engine requires shapely")

from metaclaw_board import checks, edit, editing, geom, objects, region as R, sexpr
from metaclaw_board.board import Board
from metaclaw_board.prewarm import Gate
from metaclaw_board.service import BoardService

from . import edit_boards as EB
from .test_fast_turn import FakeKicad, _items, opened, quiet

REAL_BOARD = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
CLI = checks.find_kicad_cli()
WIDTH = {"operation": "set_track_width", "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.5}}
HOLES = {"operation": "mounting_holes_per_edge", "arguments": {"plated": True, "zones": "fixed"}}


def same_tree(a, b):
    """Token for token: the same atoms, nodes and whitespace."""
    if isinstance(a, sexpr.Atom) or isinstance(b, sexpr.Atom):
        return type(a) is type(b) and a.text == b.text and a.ws == b.ws
    return (a.ws == b.ws and a.ws_close == b.ws_close and len(a.items) == len(b.items)
            and all(same_tree(x, y) for x, y in zip(a.items, b.items)))


def old_layer(board, revision, name):
    """The ``revision-layer`` reply as it was computed before the per-revision copper index."""
    ref = set(R.guess_reference(board))
    copper = geom.copper(board)[name]
    return {"ok": True, "revision": revision, "name": name, "paths": [
        {"net": n, "d": geom.svg_path(g), "ref": n in ref} for n, g in sorted(copper.items()) if not g.is_empty]}


def old_compare(editor, a, b):
    """The ``revision-compare`` reply as it was computed before (every item dumped, ``components`` per footprint)."""
    da, db = (edit.Document(editor.text(r)) for r in (a, b))
    ba, bb = (Board.from_tree(editor.store.path(r), d.root, d.tail) for r, d in ((a, da), (b, db)))
    na = {edit.node_uuid(n): n for n in da.top() if edit.node_uuid(n)}
    nb = {edit.node_uuid(n): n for n in db.top() if edit.node_uuid(n)}
    changed = [k for k in na if k in nb and sexpr.dumps(na[k]).lstrip() != sexpr.dumps(nb[k]).lstrip()]
    added, removed = [k for k in nb if k not in na], [k for k in na if k not in nb]

    def describe(board, node):
        head, identity = node.head, edit.node_uuid(node)
        if head in ("segment", "arc"):
            t = next(t for t in board.tracks if t.uuid == identity)
            return {"net": t.net, "layer": t.layer, "width_mm": t.width,
                    "points_mm": [list(p) for p in geom.track_points(t)], "svg": geom.svg_path(geom.track_polygon(t))}
        if head == "via":
            v = next(v for v in board.vias if v.uuid == identity)
            return {"net": v.net, "position_mm": [v.x, v.y], "size_mm": v.size, "drill_mm": v.drill}
        if head == "footprint":
            row = next((c for c in objects.components(board) if c["id"] == identity), None)
            return row and {k: row[k] for k in ("reference", "value", "footprint_name", "layer", "position",
                                                 "rotation", "bbox", "outline", "pads")}
        if head == "zone":
            g = editing.Editor._zone_geom(board, node)
            return {"net": board._net_of(node), "layers": {l: {"area_mm2": editing._area(v)} for l, v in g.items()}}
        return {"text_bytes": len(node.items)}
    rows = []
    for kind, keys in (("modified", changed), ("added", added), ("removed", removed)):
        for k in keys:
            node = nb.get(k) or na.get(k)
            row = {"change": kind, "kind": node.head, "id": k, "before": describe(ba, na[k]) if k in na else None,
                   "after": describe(bb, nb[k]) if k in nb else None}
            if node.head == "zone" and k in na and k in nb:
                row["difference"] = editing.Editor._zone_difference(editing.Editor._zone_geom(ba, na[k]),
                                                                    editing.Editor._zone_geom(bb, nb[k]))
            rows.append(row)
    anonymous = sum(1 for n in da.top() if not edit.node_uuid(n)) != sum(1 for n in db.top() if not edit.node_uuid(n))
    return {"ok": True, "a": a, "b": b, "changes": rows, "unidentified_items_differ": anonymous,
            "frame": "KiCad board frame, mm, y down"}


def plain(value):
    """As the worker sends it: through JSON."""
    return json.loads(json.dumps(value, allow_nan=False))


# ---- a document parsed from its parent ------------------------------------------------------------

@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_document_from_base_equals_the_parsed_text_and_shares_what_did_not_change(newline):
    text = EB.board_text(newline)
    base = edit.Document(text).freeze(text)
    fork = base.fork()
    edit.set_track_width(fork, "RF", "F.Cu", 0.5, [EB.RF_SEG2])
    hole = edit.add_mounting_hole(fork, 30.0, 12.0, edit.hole_spec())
    edit.remove_object(fork, EB.AUX_SEG)
    edited = fork.text()
    doc = edit.Document.from_base(base, edited)
    full = edit.Document(edited)
    assert doc is not None and doc.frozen and doc.text() == edited and doc.newline == newline
    assert same_tree(doc.root, full.root) and doc.tail == full.tail
    shared = sum(1 for a in doc.top() if any(a is b for b in base.top()))
    assert shared == len(base.top()) - 2 and len(doc.top()) == len(base.top())      # one changed, one removed, one new
    assert doc.find_top(EB.RF_SEG1) is base.find_top(EB.RF_SEG1)
    assert doc.find_top(EB.RF_SEG2) is not base.find_top(EB.RF_SEG2) and doc.find_top(hole["id"]) is not None
    assert base.text() == text
    # Each item's remembered text is its exact text, and a fork of it writes the same file.
    assert all(doc.node_text(n) == sexpr.dumps(n) for n in doc.top()) and doc.fork().text() == edited
    # The same text gives the base's own items back.
    again = edit.Document.from_base(base, text)
    assert again.text() == text and all(a is b for a, b in zip(again.top(), base.top()))


def test_document_from_base_keeps_two_items_with_the_same_text_apart_and_refuses_what_it_cannot_show():
    text = EB.board_text()
    base = edit.Document(text).freeze(text)
    first = sexpr.dumps(base.find_top(EB.AUX_SEG))
    doubled = text.replace(first, first + first, 1)
    doc = edit.Document.from_base(base, doubled)
    assert doc.text() == doubled and same_tree(doc.root, edit.Document(doubled).root)
    copies = [n for n in doc.top() if edit.node_uuid(n) == EB.AUX_SEG]
    assert len(copies) == 2 and copies[0] is not copies[1] and copies[0] is base.find_top(EB.AUX_SEG)
    # Not shown cheaply: the caller parses the whole text.
    assert edit.Document.from_base(edit.Document(text), text) is None                  # base not frozen
    assert edit.Document.from_base(base, text.replace("(kicad_pcb", "(kicad_pcb extra", 1)) is None
    assert edit.Document.from_base(base, text.replace(first, first + " stray", 1)) is None
    assert edit.Document.from_base(base, text[:-3]) is None and edit.Document.from_base(base, None) is None
    assert edit.Document.from_base(base, "(kicad_pcb)") is None
    # An atom between the items of the root is legal for the parser; here the whole text is parsed.
    stray = text.replace(first, first + " stray", 1)
    assert edit.Document(stray).text() == stray


# ---- merged copper taken over per net ----------------------------------------------------------------

def _wkb(copper):
    return {layer: {net: g.wkb_hex for net, g in nets.items()} for layer, nets in copper.items()}


def test_copper_index_equals_geom_copper_and_takes_over_untouched_nets(tmp_path):
    text = EB.board_text()
    base_doc = edit.Document(text).freeze(text)
    base_board = Board.from_tree(tmp_path / "b.kicad_pcb", base_doc.root, base_doc.tail)
    base = geom.CopperIndex(base_board)
    want = geom.copper(base_board)
    assert base.layers == list(base_board.copper_layers)
    assert _wkb({l: base.merged(l) for l in base.layers}) == _wkb(want)
    for layer in base.layers:
        assert base.paths(layer) == [(n, geom.svg_path(g)) for n, g in sorted(want[layer].items()) if not g.is_empty]
    fork = base_doc.fork()
    edit.set_track_width(fork, "RF", "F.Cu", 0.5, [EB.RF_SEG2])
    edit.add_mounting_hole(fork, 30.0, 12.0, edit.hole_spec(plated=True, net="GND"))
    doc = edit.Document.from_base(base_doc, fork.text())
    board = Board.from_tree(tmp_path / "b.kicad_pcb", doc.root, doc.tail, base_board)
    fresh = Board(tmp_path / "b.kicad_pcb", text=fork.text())
    index = geom.CopperIndex(board, base)
    want = geom.copper(fresh)
    assert _wkb({l: index.merged(l) for l in index.layers}) == _wkb(want)
    for layer in index.layers:
        assert index.paths(layer) == [(n, geom.svg_path(g)) for n, g in sorted(want[layer].items()) if not g.is_empty]
    # AUX was not touched: its union and its path are the base's own objects; RF and GND were computed.
    assert index._rows["F.Cu"]["AUX"] is base._rows["F.Cu"]["AUX"]
    assert index._rows["F.Cu"]["RF"] is not base._rows["F.Cu"]["RF"]
    assert index._rows["B.Cu"]["GND"] is not base._rows["B.Cu"]["GND"]
    # An index built on its own, and one whose base has merged nothing yet, give the same.
    alone = geom.CopperIndex(fresh)
    lazy = geom.CopperIndex(board, geom.CopperIndex(base_board))
    for layer in index.layers:
        assert alone.paths(layer) == lazy.paths(layer) == index.paths(layer)


def test_one_component_row_equals_its_row_in_components(tmp_path):
    board = Board(EB.write(tmp_path))
    rows = objects.components(board)
    assert len(rows) == 4 and len({r["id"] for r in rows}) == 4
    for row in rows:
        assert objects.component(board, row["id"]) == row
    assert objects.component(board, "no-such-id") is None
    # Footprints without an id, or with a repeated one, get the ids components gives them.
    for fp in board.footprints[:2]:
        fp.uuid = ""
    board.footprints[3].uuid = board.footprints[2].uuid
    rows = objects.components(board)
    assert [r["id"] for r in rows] == ["component-0", "component-1", rows[2]["id"], rows[2]["id"] + "-3"]
    for row in rows:
        assert objects.component(board, row["id"]) == row


# ---- the routes after Accept ----------------------------------------------------------------------

@pytest.mark.parametrize("order", ["at_once", "after_background"])
def test_routes_after_accept_equal_the_old_formulas_and_a_new_service(tmp_path, monkeypatch, order):
    call, editor, _ = opened(tmp_path, monkeypatch, FakeKicad())
    seen = {}
    for request in (WIDTH, HOLES):
        candidate = call("edit-plan", request)["candidate"]
        if order == "after_background":
            quiet(editor)                                # the plan's background work has prepared the revision
        revision = call("edit-accept", {"candidate": candidate["id"]})["revision"]
        rev, parent = revision["id"], revision["parent"]
        board = Board(editor.store.path(rev), text=editor.text(rev))
        for layer in ("F.Cu", "B.Cu"):
            got = call("revision-layer", {"revision": rev, "name": layer})
            assert got == old_layer(board, rev, layer)
            seen[rev, layer] = plain(got)
        for a, b in ((parent, rev), (rev, parent), ("r0000", rev), (rev, rev)):
            got = call("revision-compare", {"a": a, "b": b})
            assert plain(got) == plain(old_compare(editor, a, b)), (a, b)
            seen["compare", a, b] = plain(got)
        seen[rev, "selection"] = plain(call("selection", {"net": "RF", "revision": rev}))
    assert [c["kind"] for c in seen["compare", "r0000", "r0001"]["changes"]] == ["segment", "segment"]
    added = [c for c in seen["compare", "r0001", "r0002"]["changes"] if c["change"] == "added"]
    assert len(added) == 6 and all(c["kind"] == "footprint" and c["after"]["pads"] for c in added)
    assert [c["change"] for c in seen["compare", "r0002", "r0001"]["changes"]] == ["removed"] * 6
    # The accepted revision's board and scene are those a parse of its file gives.
    rules, ground = checks.design_rules(editor.store.original), ["GND"]
    for rev in ("r0001", "r0002"):
        text = editor.text(rev)
        assert same_tree(editor.document(rev).root, edit.Document(text).root)
        fresh = Board(editor.store.path(rev), text=text)
        for name in ("tracks", "vias", "footprints", "fills", "edges", "unfilled_zones", "copper_layers", "path"):
            assert getattr(editor.board(rev), name) == getattr(fresh, name), name
        scene = editor.scene(rev, rules, ground)
        assert _items(scene) == _items(checks.Scene(fresh, rules, ground))
        assert scene.reused > 0 and scene.board is editor.board(rev)      # taken over from the parent's scene
    call.svc.close()
    # A new service on the same data root, nothing prepared: the same answers.
    monkeypatch.setattr(checks, "_run_cli", FakeKicad())
    cold = BoardService(tmp_path / "data", kicad_cli=sys.executable)
    post = lambda op, body: plain(cold.dispatch("POST", f"/api/board/boards/{call.id}/{op}", json.dumps(body).encode(),
                                                "application/json"))
    for key, want in seen.items():
        if key[0] == "compare":
            assert post("revision-compare", {"a": key[1], "b": key[2]}) == want, key
        elif key[1] == "selection":
            assert post("selection", {"net": "RF", "revision": key[0]}) == want, key
        else:
            assert post("revision-layer", {"revision": key[0], "name": key[1]}) == want, key
    cold.close()


def test_compare_and_drawing_of_a_revision_are_computed_once(tmp_path, monkeypatch):
    call, editor, _ = opened(tmp_path, monkeypatch, FakeKicad())
    compared, unions = [], []
    inner = editing.Editor._compare_docs
    monkeypatch.setattr(editing.Editor, "_compare_docs",
                        lambda self, *args: compared.append(1) or inner(self, *args))
    union = geom.unary_union
    monkeypatch.setattr(geom, "unary_union", lambda polygons: unions.append(len(polygons)) or union(polygons))
    candidate = call("edit-plan", HOLES)["candidate"]
    quiet(editor)
    assert compared == [1]                               # prepared by the plan's background work
    prepared = len(unions)
    rev = call("edit-accept", {"candidate": candidate["id"]})["revision"]["id"]
    first = call("revision-compare", {"a": "r0000", "b": rev})
    layers = [call("revision-layer", {"revision": rev, "name": name}) for name in ("F.Cu", "B.Cu")]
    assert compared == [1] and len(unions) == prepared   # the requests after Accept computed nothing again
    assert call("revision-compare", {"a": "r0000", "b": rev}) == first
    assert [call("revision-layer", {"revision": rev, "name": name}) for name in ("F.Cu", "B.Cu")] == layers
    assert compared == [1] and len(unions) == prepared
    call("revision-compare", {"a": rev, "b": "r0000"})   # another pair is another comparison
    assert compared == [1, 1]
    # A candidate that cannot be accepted is not prepared.
    wide = call("edit-plan", {"operation": "set_track_width",
                              "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 1.4}})["candidate"]
    quiet(editor)
    assert wide["admissible"] is False and compared == [1, 1]
    assert editor._flights.state(("ahead-doc", wide["id"])) == "absent"
    assert editor._flights.state(("ahead-doc", candidate["id"])) == "ready"
    call.svc.close()


def test_accept_before_the_background_work_started_still_gives_the_same(tmp_path, monkeypatch):
    call, editor, _ = opened(tmp_path, monkeypatch)
    monkeypatch.setattr(editor, "_look_ahead", lambda identity: None)      # as if Accept came at once
    candidate = call("edit-plan", WIDTH)["candidate"]
    rev = call("edit-accept", {"candidate": candidate["id"], "waive_kicad_drc": True})["revision"]["id"]
    board = Board(editor.store.path(rev), text=editor.text(rev))
    assert call("revision-layer", {"revision": rev, "name": "F.Cu"}) == old_layer(board, rev, "F.Cu")
    assert plain(call("revision-compare", {"a": "r0000", "b": rev})) == plain(old_compare(editor, "r0000", rev))
    # The candidate is forgotten (as after many later plans): the revision is read from its file.
    editor.candidates.clear()
    again = call("edit-plan", {"operation": "set_track_width",
                               "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.4}})["candidate"]
    assert again["base"] == rev
    call.svc.close()


@pytest.mark.skipif(not REAL_BOARD.is_file(), reason=f"read-only real board {REAL_BOARD} is absent")
@pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")
def test_real_board_routes_after_accept_equal_the_old_formulas_and_a_new_service(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=CLI)
    up = svc.dispatch("POST", "/api/board/boards", REAL_BOARD.read_bytes(), "application/octet-stream")
    call = lambda op, body, s=svc: s.dispatch("POST", f"/api/board/boards/{up['id']}/{op}", json.dumps(body).encode(),
                                              "application/json")
    editor = svc.app(up["id"]).editor
    seen = {}
    # The two requests of the recorded demos, as the assistant's tools plan them.
    for request in ({"tool": "plan_impedance_target", "arguments": {"target_ohm": 50},
                     "selection": {"kind": "net", "id": "NetJ2_9", "layer": "B.Cu"}},
                    {"tool": "plan_mounting_holes_per_edge", "arguments": {"hole": "M3"}}):
        candidate = call("assistant-call", request)["result"]["candidate"]
        assert candidate["admissible"] and candidate["kicad_drc"]["passed"]
        if request["tool"] == "plan_impedance_target":
            quiet(editor, 120.0)                         # prepared in the background; the hole edit is not
        revision = call("edit-accept", {"candidate": candidate["id"]})["revision"]
        rev, parent = revision["id"], revision["parent"]
        for layer in editor.board(rev).copper_layers:
            seen[rev, layer] = plain(call("revision-layer", {"revision": rev, "name": layer}))
        seen["compare", parent, rev] = plain(call("revision-compare", {"a": parent, "b": rev}))
        seen["compare", rev, parent] = plain(call("revision-compare", {"a": rev, "b": parent}))
        seen[rev, "selection"] = plain(call("selection", {"net": "NetJ2_9", "revision": rev}))
    holes = seen["compare", "r0001", "r0002"]["changes"]
    assert sorted((c["change"], c["kind"]) for c in holes) == [("added", "footprint")] * 8 + [("modified", "zone")] * 4
    assert len(seen["compare", "r0000", "r0001"]["changes"]) == 9             # eight segments and one zone
    # The old formulas, on boards parsed from the stored files.
    board = Board(editor.store.path("r0002"), text=editor.text("r0002"))
    for layer in ("F.Cu", "B.Cu"):
        assert seen["r0002", layer] == plain(old_layer(board, "r0002", layer))
    assert seen["compare", "r0000", "r0001"] == plain(old_compare(editor, "r0000", "r0001"))
    assert seen["compare", "r0001", "r0002"] == plain(old_compare(editor, "r0001", "r0002"))
    svc.close()
    cold = BoardService(tmp_path / "data", kicad_cli=False)
    for key, want in seen.items():
        if key[0] == "compare":
            assert plain(call("revision-compare", {"a": key[1], "b": key[2]}, cold)) == want, key
        elif key[1] == "selection":
            assert plain(call("selection", {"net": "NetJ2_9", "revision": key[0]}, cold)) == want, key
        else:
            assert plain(call("revision-layer", {"revision": key[0], "name": key[1]}, cold)) == want, key
    cold.close()


# ---- the request gate ---------------------------------------------------------------------------------

def test_gate_holds_background_work_until_requests_are_quiet():
    gate = Gate(quiet=0.15, limit=5.0)
    events, done = [], threading.Event()

    def background():
        gate.wait_quiet()
        events.append(("background", time.monotonic()))
        done.set()
    with gate:
        thread = threading.Thread(target=background, daemon=True)
        thread.start()
        time.sleep(0.25)
        assert not done.is_set()                         # a request is in flight
        events.append(("request ended", time.monotonic()))
    with gate:                                           # the next request follows at once
        time.sleep(0.05)
        assert not done.is_set()
        events.append(("second ended", time.monotonic()))
    assert done.wait(5.0)
    thread.join(5.0)
    assert [name for name, _ in events] == ["request ended", "second ended", "background"]
    assert events[2][1] - events[1][1] >= 0.14           # the quiet time after the last request


def test_gate_never_holds_work_past_its_limit_and_opens_on_close():
    gate = Gate(quiet=0.2, limit=0.3)
    with gate:
        start = time.monotonic()
        gate.wait_quiet()                                # the request never ends: the limit applies
        assert 0.25 <= time.monotonic() - start < 2.0
    gate = Gate(quiet=30.0, limit=30.0)
    released = threading.Event()
    thread = threading.Thread(target=lambda: (gate.wait_quiet(), released.set()), daemon=True)
    thread.start()
    time.sleep(0.05)
    assert not released.is_set()
    gate.close()
    assert released.wait(5.0)
    thread.join(5.0)


def test_service_requests_enter_the_gate_and_the_editor_uses_it(tmp_path, monkeypatch):
    call, editor, _ = opened(tmp_path, monkeypatch)
    svc = call.svc
    assert editor.gate is svc.gate and svc.gate._busy == 0
    seen = []
    inner = svc._dispatch
    monkeypatch.setattr(svc, "_dispatch", lambda *args: seen.append(svc.gate._busy) or inner(*args))
    call("revisions")
    with pytest.raises(Exception):
        call("edit-plan", {"operation": "nothing"})
    assert seen == [1, 1] and svc.gate._busy == 0        # left again, also after a refusal
    # Background precompute started by a request does not begin while that request is being answered.
    started = []
    scene = editing.Editor.scene
    monkeypatch.setattr(editing.Editor, "scene", lambda self, *a, **k: started.append(svc.gate._busy) or scene(self, *a, **k))
    svc.gate.quiet, svc.gate.limit = 0.2, 10.0
    with svc.gate:
        editor._flights.forget(next(k for k in list(editor._flights._ready["scene"])))
        for key in list(editor._flights._ready.get("scene", ())):
            editor._flights.forget(key)
        editor.prewarm()
        time.sleep(0.5)
        assert started == []
    quiet(editor)
    assert started and set(started) == {0}
    svc.close()
    assert svc.gate._closed
