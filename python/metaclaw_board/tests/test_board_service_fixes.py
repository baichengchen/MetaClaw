"""Board service fixes of 2026-11-15 (lane runtime-board-service, tmp/rfic-edit/understand):

host and worker limits, the board's project rules, reads of the head revision after each edit
operation, revision downloads, outline cut-outs, IC classes and exposed-pad openings.
"""
import base64
import fnmatch
import json
import math
from pathlib import Path
import re
import subprocess

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from shapely.geometry import LineString

from metaclaw_board import blocks, checks, geom, objects, sexpr
from metaclaw_board import settings as S
from metaclaw_board.board import Board
from metaclaw_board.service import App, BoardService, FileReply, RequestError
from metaclaw_board.worker import Worker

from . import edit_boards as EB

REPO = Path(__file__).resolve().parents[3]
# The MetaCapsule RX32 receiver array: one rigid board, the repository's KiCad master copy.
RX32_FOLDER = REPO / "demos/metacapsule_rx32/kicad_array/rx32_board"
RX32_PROJECT = RX32_FOLDER / "rx32_board.kicad_pro"
RX32_BOARD = RX32_FOLDER / "rx32_board.kicad_pcb"
CLI = checks.find_kicad_cli()
needs_kicad = pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")
PREFIX = "/api/board/"


def _rx32(path):
    """A file of the RX32 project. The project is part of the repository, so its absence is a failure."""
    if not path.is_file():
        pytest.fail(f"the RX32 KiCad project is absent: looked for {path}")
    return path


def _project_facts(raw):
    """What this test reads in a ``.kicad_pro`` itself (JSON only, nothing of metaclaw_board): the board's
    rule values, the clearance of every net class and the (class, pattern) rows in file order."""
    data = json.loads(raw)
    rules = data["board"]["design_settings"]["rules"]
    classes = {row["name"]: row["clearance"] for row in data["net_settings"]["classes"]}
    patterns = [[row["netclass"], row["pattern"]] for row in data["net_settings"]["netclass_patterns"]]
    return rules, classes, patterns


@pytest.fixture
def stored(tmp_path):
    """The synthetic edit board, uploaded to a service without kicad-cli; call(op, body) posts to it."""
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    source = EB.write(tmp_path)
    up = svc.dispatch("POST", PREFIX + "boards", source.read_bytes(), "application/octet-stream")
    route = f"{PREFIX}boards/{up['id']}"

    def call(op, body=None):
        return svc.dispatch("POST", f"{route}/{op}", json.dumps(body or {}).encode(), "application/json")

    def get(tail=""):
        return svc.dispatch("GET", route + tail, b"", "")

    call.svc, call.id, call.source, call.get, call.upload = svc, up["id"], source, get, up
    yield call
    svc.close()


def roundtrip(value):
    return json.loads(json.dumps(value))


# ---- 1. host and worker limits ----------------------------------------------------------------

def test_host_limits_lower_the_limits_in_force_and_a_larger_host_changes_nothing(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    own = svc.dispatch("GET", PREFIX + "capabilities", b"", "")
    assert own["limits"]["maximum_request_bytes"] == own["uploads"]["maximum_bytes"] == S.MAX_REQUEST_BYTES
    smaller = {"maximum_request_bytes": 8 << 20, "maximum_response_bytes": 1 << 20, "request_timeout_seconds": 60}
    caps = svc.dispatch("GET", PREFIX + "capabilities", json.dumps({"host_limits": smaller}).encode(),
                        "application/json")
    assert caps["limits"]["maximum_request_bytes"] == caps["uploads"]["maximum_bytes"] == 8 << 20
    assert caps["limits"]["maximum_response_bytes"] == 1 << 20
    assert caps["limits"]["request_timeout_seconds"] == caps["uploads"]["deadline_seconds"] == 60
    # The host's smaller bound is enforced here too; a later capabilities read keeps it.
    with pytest.raises(RequestError) as refused:
        svc.dispatch("POST", PREFIX + "boards", b" " * ((8 << 20) + 1), "application/octet-stream")
    assert refused.value.status == 413
    assert svc.dispatch("GET", PREFIX + "capabilities", b"", "")["uploads"]["maximum_bytes"] == 8 << 20
    # A host that admits more than this worker leaves the worker's own limits in force.
    larger = {"maximum_request_bytes": 64 << 20, "maximum_response_bytes": 128 << 20, "request_timeout_seconds": 600}
    caps = svc.dispatch("GET", PREFIX + "capabilities", json.dumps({"host_limits": larger}).encode(),
                        "application/json")
    assert caps["limits"]["maximum_request_bytes"] == S.MAX_REQUEST_BYTES
    assert caps["limits"]["maximum_response_bytes"] == S.MAX_RESPONSE_BYTES
    assert caps["limits"]["request_timeout_seconds"] == S.REQUEST_TIMEOUT_SECONDS
    for bad in ({"bogus": 1}, {"maximum_request_bytes": 0}, {"maximum_request_bytes": 1.5}, []):
        with pytest.raises(RequestError) as refused:
            svc.dispatch("GET", PREFIX + "capabilities", json.dumps({"host_limits": bad}).encode(),
                         "application/json")
        assert refused.value.status == 400
    svc.close()


def test_worker_refuses_a_reply_above_the_hosts_response_bound(tmp_path):
    worker = Worker(tmp_path / "data", kicad_cli=None)
    try:
        def ask(identity, path, body=b"", content_type=""):
            return worker.handle({"id": identity, "method": "GET", "path": PREFIX + path, "query": "",
                                  "owner": "desktop:board-studio", "content_type": content_type,
                                  "body_b64": base64.b64encode(body).decode()})
        first = ask(1, "capabilities", json.dumps({"host_limits": {"maximum_response_bytes": 400}}).encode(),
                    "application/json")
        # The capabilities reply itself is larger than 400 bytes: refused with the bounded sentence.
        assert first["status"] == 413
        assert json.loads(base64.b64decode(first["body_b64"]))["error"] == "Response body is too large"
        small = ask(2, "boards")
        assert small["status"] == 200 and json.loads(base64.b64decode(small["body_b64"])) == {"ok": True,
                                                                                              "boards": []}
    finally:
        worker.service.close()


# ---- 3. the board's project rules --------------------------------------------------------------

def test_project_file_rules_reach_document_checks_editor_and_kicad(stored, monkeypatch):
    document = stored.upload["board"]
    assert document["design_rules"]["source"] == "defaults"
    assert document["design_rules"]["values"]["clearance_mm"] == 0.2
    raw = _rx32(RX32_PROJECT).read_bytes()
    # Expected values: the project file's own JSON, read here (no number of the board is written in this test).
    in_file, classes, patterns = _project_facts(raw)
    default = classes["Default"]
    # The file's values differ from the defaults in force before the upload, so equality below shows they arrived.
    before = document["design_rules"]["values"]
    assert default != before["clearance_mm"] and in_file["min_clearance"] != before["min_clearance_mm"]
    assert in_file["min_track_width"] != before["min_track_width_mm"]
    assert in_file["min_copper_edge_clearance"] != before["copper_edge_clearance_mm"]
    assert len(classes) > 1 and len(set(classes.values())) > 1 and patterns
    reply = stored.svc.dispatch("POST", f"{PREFIX}boards/{stored.id}/project", raw, "application/json")
    rules = reply["design_rules"]
    assert reply["ok"] and reply["project"]["size_bytes"] == len(raw)
    assert rules["source"] == "project"
    assert rules["values"]["clearance_mm"] == default
    assert rules["values"]["min_clearance_mm"] == in_file["min_clearance"]
    assert rules["values"]["min_track_width_mm"] == in_file["min_track_width"]
    assert rules["values"]["copper_edge_clearance_mm"] == in_file["min_copper_edge_clearance"]
    assert rules["netclasses"] == classes
    assert rules["patterns"] == patterns                                     # every row, in file order
    folder = stored.svc.boards / stored.id
    assert (folder / "board.kicad_pro").read_bytes() == raw                 # exact bytes beside the board
    assert stored.get()["board"]["design_rules"] == rules                    # the board document says so
    app = stored.svc.app(stored.id)
    assert app.rules()["clearance_mm"] == default and app.scene().rules["clearance_mm"] == default
    # A netclass pattern applies: a net made from the first pattern whose class asks for more than the Default
    # class and the board minimum (wildcards filled in), against a net that no pattern names.
    floor = max(default, in_file["min_clearance"])
    wide = next(pattern for cls, pattern in patterns if classes[cls] > floor)
    net = wide.replace("*", "/E1").replace("?", "1")
    first = next(cls for cls, pattern in patterns if fnmatch.fnmatchcase(net, pattern))
    assert classes[first] > floor and not any(fnmatch.fnmatchcase("GND", pattern) for _, pattern in patterns)
    assert app.rules().clearance(net, "GND")[0] == classes[first]
    # The edit engine's KiCad referee gets the same project beside the board it checks.
    assert app.editor.project() == {"project": raw}
    seen = {}

    def fake_cli(command, timeout, scratch=None):
        board = Path(command[-1])
        project = board.with_suffix(".kicad_pro")
        seen["project"] = project.read_bytes() if project.is_file() else None
        Path(command[command.index("-o") + 1]).write_text(json.dumps({"violations": []}), encoding="utf-8")
        return 0, "", "", 0.01

    monkeypatch.setattr(checks, "_run_cli", fake_cli)
    run = checks.run_drc("kicad-cli", EB.board_text(), stored.svc.scratch, **app.editor.project())
    assert seen["project"] == raw and run["rules"] == "project"
    assert checks.run_drc("kicad-cli", EB.board_text(), stored.svc.scratch)["rules"] == "defaults"
    assert seen["project"] is None
    # A board with a project can still be removed; a second project replaces the first.
    second = json.loads(raw)
    other = round(default + 0.005, 6)
    for row in second["net_settings"]["classes"]:
        if row["name"] == "Default":
            row["clearance"] = other
    stored.svc.dispatch("POST", f"{PREFIX}boards/{stored.id}/project", json.dumps(second).encode(),
                        "application/json")
    assert stored.get()["board"]["design_rules"]["values"]["clearance_mm"] == other
    assert stored("remove") == {"ok": True, "id": stored.id}
    assert not folder.exists()


def test_project_upload_refusals(stored):
    route = f"{PREFIX}boards/{stored.id}/project"
    for raw, media, status in ((b"{}", "application/octet-stream", 415), (b"", "application/json", 400),
                               (b"not json", "application/json", 400), (b"[1]", "application/json", 400),
                               (b'{"meta": {}}', "application/json", 400),
                               (b" " * (S.MAX_PROJECT_BYTES + 1), "application/json", 413)):
        with pytest.raises(RequestError) as refused:
            stored.svc.dispatch("POST", route, raw, media)
        assert refused.value.status == status, raw[:20]
    assert not (stored.svc.boards / stored.id / "board.kicad_pro").exists()
    assert stored.get()["board"]["design_rules"]["source"] == "defaults"


def _gap_board(gap):
    """Two 0.2 mm tracks of different nets whose copper is ``gap`` mm apart, inside a board outline."""
    y = 10 + 0.2 + gap
    return (EB.HEAD
            + '\t(gr_rect (start 0 0) (end 30 20) (stroke (width 0.1) (type default)) (fill none) '
              '(layer "Edge.Cuts") (uuid "00000000-0000-0000-0000-0000000e0001"))\n'
            + f'\t(segment (start 5 10) (end 25 10) (width 0.2) (layer "F.Cu") (net 2) '
              f'(uuid "00000000-0000-0000-0000-0000000e0002"))\n'
            + f'\t(segment (start 5 {y:g}) (end 25 {y:g}) (width 0.2) (layer "F.Cu") (net 3) '
              f'(uuid "00000000-0000-0000-0000-0000000e0003"))\n)\n')


@needs_kicad
def test_kicad_drc_uses_the_projects_clearance_when_it_is_beside_the_board(tmp_path):
    # A gap between copper halfway from the project's clearance (read from its file) to KiCad's default:
    # a violation under the default, none under the RX32 board's project.
    raw = _rx32(RX32_PROJECT).read_bytes()
    in_file, classes, _ = _project_facts(raw)
    project_clearance = max(classes["Default"], in_file["min_clearance"])
    default = checks.KICAD_DEFAULTS["clearance_mm"]
    assert project_clearance + 0.02 < default
    text = _gap_board(round((project_clearance + default) / 2, 3))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    clearance = lambda run: [v for v in run["report"].get("violations") or [] if v.get("type") == "clearance"]
    alone = checks.run_drc(CLI, text, scratch)
    with_project = checks.run_drc(CLI, text, scratch, project=raw)
    assert len(clearance(alone)) == 1 and alone["rules"] == "defaults"
    assert clearance(with_project) == [] and with_project["rules"] == "project"


# ---- 4 and 5. reads of the head revision after each edit, and its bytes ------------------------

def _head_matches(stored, revision):
    """Every read without a revision describes ``revision``, the head (components, vias, nets)."""
    editor = stored.svc.app(stored.id).editor
    assert editor.store.head() == revision
    board = editor.board(revision)
    reply = stored.get()
    assert reply["revision"] == revision
    document = reply["board"]
    assert document["components"] == roundtrip(objects.components(board))
    assert document["vias"] == roundtrip(objects.vias(board))
    assert len(document["inventory"]["blocks"]) == len(blocks.inventory(board)["blocks"])
    assert stored("document", {})["revision"] == revision and stored("inventory", {})["revision"] == revision
    assert stored.get("/blocks")["revision"] == revision
    # The download is that revision's exact bytes.
    data = stored.get("/file")
    assert isinstance(data, FileReply) and data.data == editor.store.path(revision).read_bytes()
    assert data.filename == f"board-{stored.id}-{revision}.kicad_pcb"
    return document


def _widths(document, net="RF"):
    return next(n["widths"] for n in document["nets"] if n["name"] == net)


def _accept(stored, operation, arguments):
    plan = stored("edit-plan", {"operation": operation, "arguments": arguments})["candidate"]
    assert plan["admissible"], plan["refusals"]
    return plan, stored("edit-accept", {"candidate": plan["id"], "waive_kicad_drc": True})["head"]


def test_reads_follow_the_head_after_each_of_the_five_edit_operations(stored):
    opened = _head_matches(stored, "r0000")
    assert _widths(opened) == [0.3]
    # set_track_width
    _, head = _accept(stored, "set_track_width", {"net": "RF", "layer": "F.Cu", "width_mm": 0.5})
    assert _widths(_head_matches(stored, head)) == [0.5]
    assert _widths(stored("document", {"revision": "r0000"})["board"]) == [0.3]   # a named revision
    # add_mounting_hole
    plan, head = _accept(stored, "add_mounting_hole", {"x_mm": 10, "y_mm": 36, "plated": True, "zones": "fixed"})
    hole = plan["objects_changed"][0]["id"]
    document = _head_matches(stored, head)
    assert any(c["id"] == hole for c in document["components"])
    assert stored("component", {"id": hole}) == {"ok": True, "revision": head,
                                                 "component": next(c for c in document["components"]
                                                                   if c["id"] == hole)}
    with pytest.raises(RequestError) as missing:
        stored("component", {"id": hole, "revision": "r0001"})
    assert missing.value.status == 404
    with_hole = head
    # remove_added
    _, head = _accept(stored, "remove_added", {"object_id": hole})
    document = _head_matches(stored, head)
    assert not any(c["id"] == hole for c in document["components"])
    with pytest.raises(RequestError):
        stored("component", {"id": hole})
    assert stored("component", {"id": hole, "revision": with_hole})["revision"] == with_hole
    # impedance_target
    before = _widths(document)
    _, head = _accept(stored, "impedance_target", {"net": "RF", "layer": "F.Cu", "target_ohm": 50})
    after = _widths(_head_matches(stored, head))
    assert after != before
    selection = stored("selection", {"net": "RF", "revision": head})
    assert selection["revision"] == head and selection["widths"] == after
    # mounting_holes_per_edge
    count = len(stored.get()["board"]["components"])
    plan, head = _accept(stored, "mounting_holes_per_edge", {"plated": True, "zones": "fixed"})
    document = _head_matches(stored, head)
    assert len(document["components"]) == count + plan["results"]["placed"] == count + 6
    # Undo moves the head back, and the reads with it.
    stored("revision-undo", {})
    assert len(_head_matches(stored, stored.svc.app(stored.id).editor.store.head())["components"]) == count


def test_revision_download_is_the_exact_bytes_of_each_revision(stored):
    _, head = _accept(stored, "set_track_width", {"net": "RF", "layer": "F.Cu", "width_mm": 0.5})
    original = stored.source.read_bytes()
    first = stored.get("/revisions/r0000/file")
    assert first.data == original and first.content_type == "application/octet-stream"
    edited = stored.get(f"/revisions/{head}/file")
    assert edited.data == (stored.svc.revision_root / stored.id / head / "board.kicad_pcb").read_bytes()
    assert edited.data != original and edited.data.replace(b"(width 0.5)", b"(width 0.3)") == original
    assert stored.get("/file").data == edited.data                      # the head
    for bad, status in (("r0009", 404), ("head", 400)):
        with pytest.raises(RequestError) as refused:
            stored.get(f"/revisions/{bad}/file")
        assert refused.value.status == status
    # Through the worker's JSON-lines envelope: its own content type, an attachment, the same bytes.
    reply = Worker.file_response(7, edited)
    assert reply["content_type"] == "application/octet-stream" and reply["status"] == 200
    assert reply["headers"]["Content-Disposition"] == f'attachment; filename="board-{stored.id}-{head}.kicad_pcb"'
    assert base64.b64decode(reply["body_b64"]) == edited.data
    assert Worker.file_response(7, edited, limit=len(edited.data) - 1)["status"] == 413


def test_upload_with_inventory_later_leaves_it_to_its_route(stored):
    light = stored.svc.dispatch("POST", PREFIX + "boards", stored.source.read_bytes(),
                                "application/octet-stream; inventory=later")
    assert "inventory" not in light["board"] and "parts" not in light["board"] and light["revision"] == "r0000"
    full = stored.svc.dispatch("GET", f"{PREFIX}boards/{light['id']}/inventory", b"", "")
    assert full["inventory"] == stored.upload["board"]["inventory"] and full["parts"] == stored.upload["board"]["parts"]
    assert {k: v for k, v in stored.upload["board"].items() if k not in ("inventory", "parts")} == light["board"]


def test_components_are_computed_once_per_board_document(monkeypatch, tmp_path):
    calls = []
    original = objects.components
    monkeypatch.setattr("metaclaw_board.service.components", lambda board: calls.append(1) or original(board))
    monkeypatch.setattr(objects, "components", lambda board: calls.append(2) or original(board))
    App(EB.write(tmp_path)).board_json()
    assert calls == [1]


# ---- 6. outline cut-outs ------------------------------------------------------------------------

CUTOUT_BOARD = EB.HEAD + '''\t(gr_rect (start 0 0) (end 40 30) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts") (uuid "00000000-0000-0000-0000-0000000c0001"))
\t(gr_circle (center 10 10) (end 12 10) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts") (uuid "00000000-0000-0000-0000-0000000c0002"))
\t(gr_rect (start 20 5) (end 35 25) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts") (uuid "00000000-0000-0000-0000-0000000c0003"))
\t(gr_rect (start 25 10) (end 30 20) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts") (uuid "00000000-0000-0000-0000-0000000c0004"))
\t(footprint "test:Slot" (layer "F.Cu") (uuid "00000000-0000-0000-0000-0000000c0005") (at 10 22 90)
\t\t(property "Reference" "SL1" (at 0 0 0) (layer "F.Fab") (uuid "00000000-0000-0000-0000-0000000c0006") (effects (font (size 0.5 0.5) (thickness 0.1))))
\t\t(fp_rect (start -2 -1) (end 2 1) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts") (uuid "00000000-0000-0000-0000-0000000c0007"))
\t)
\t(segment (start 2 2) (end 5 2) (width 0.2) (layer "F.Cu") (net 2) (uuid "00000000-0000-0000-0000-0000000c0008"))
)
'''


def test_outline_faces_keep_every_cutout_and_island(tmp_path):
    path = tmp_path / "cutout.kicad_pcb"
    path.write_text(CUTOUT_BOARD, encoding="utf-8")
    board = Board(path)
    # The existing outline: the largest face, holding only the board-level loops inside it.
    largest = geom.outline(board)
    assert len(largest.interiors) == 2
    region = geom.outline_faces(board)
    assert region.geom_type == "MultiPolygon" and len(region.geoms) == 2
    main, island = sorted(region.geoms, key=lambda p: -p.area)
    assert island.bounds == (25.0, 10.0, 30.0, 20.0) and not island.interiors
    holes = sorted(tuple(round(v, 6) for v in ring.bounds) for ring in main.interiors)
    assert len(holes) == 3
    assert (9.0, 20.0, 11.0, 24.0) in holes                              # the footprint slot, turned by 90 deg
    assert (20.0, 5.0, 35.0, 25.0) in holes
    circle = math.pi * 4
    assert main.area == pytest.approx(1200 - 300 - 8 - circle, rel=2e-3)
    document = App(path).document()
    assert document["outline"] == geom.svg_path(largest)                 # present readers see what they saw
    faces = document["outline_faces"]
    assert len(faces) == 2 and len(faces[0]["holes"]) == 3 and faces[1]["holes"] == []
    assert document["outline_holes"] == faces[0]["holes"]
    assert faces[1]["outer"].startswith("M") and faces[1]["outer"].count("L") == 3     # four corners


def test_outline_faces_of_a_plain_board_are_its_outline():
    board = Board(Path(__file__).parent / "fixtures" / "fx_line.kicad_pcb")
    faces = geom.outline_json(board)
    assert len(faces["outline_faces"]) == 1 and faces["outline_holes"] == []
    assert geom.outline_faces(board).equals(geom.outline(board))


# ---- 8. IC classes and exposed-pad openings on RX32 footprints ------------------------------------

def _footprint_blocks(text):
    """(reference, value, text) of every footprint of a board file's text, in file order."""
    for head, start, end in sexpr.top_level_spans(text):
        if head == "footprint":
            block = text[start:end]
            reference = re.search(r'\(property "Reference" "([^"]*)"', block)
            value = re.search(r'\(property "Value" "([^"]*)"', block)
            yield reference.group(1) if reference else "", value.group(1) if value else "", block


def _rx32_footprints(text, references):
    """A small board of the RX32 file's header and the footprints of ``references`` (KiCad 10 inline nets)."""
    keep = [text[start:end] for head, start, end in sexpr.top_level_spans(text)
            if head in ("version", "generator", "generator_version", "general", "paper", "layers", "setup")]
    keep += [block for reference, _, block in _footprint_blocks(text) if reference in references]
    return "(kicad_pcb\n\t" + "\n\t".join(keep) + "\n)\n"


def _pads_in_text(block):
    """(number, kind, has copper) of every pad in a footprint's text: this test's own walk of the
    parentheses (quoted strings skipped), not metaclaw_board's board reader."""
    pads = []
    for found in re.finditer(r'\(pad "((?:[^"\\]|\\.)*)" (\w+) ', block):
        depth, i, quoted = 0, found.start(), False
        while True:
            c = block[i]
            if quoted:
                if c == "\\":
                    i += 1
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        layers = re.search(r'\(layers ([^)]*)\)', block[found.start():i + 1])
        names = re.findall(r'"([^"]*)"', layers.group(1)) if layers else []
        pads.append((found.group(1), found.group(2), any(name.endswith(".Cu") for name in names)))
    return pads


# The part families this case is about (the leading characters of the board Value) and what the inventory
# must call them. Which footprints carry them, and how many pads and openings those have, is read from the
# board file at every run.
_RX32_FAMILIES = (
    ("SN74LVC1G08", "componentN", "logic"),      # single gate (live-probe problem 10)
    ("SN74CB3Q3245", "componentN", "logic"),     # bus switch
    ("SN74LVC138A", "componentN", "logic"),      # decoder
    ("TLV75733", "componentN", "power"),         # LDO
    ("TPS259470", "componentN", "power"),        # eFuse
    ("ESP32-S3", "rfic", None),                  # an RF SoC stays an RF IC
)


def test_rx32_ics_are_classified_by_family_and_exposed_pad_openings_are_not_pins(tmp_path):
    text = _rx32(RX32_BOARD).read_text(encoding="utf-8")
    chosen = {}                                   # family -> (reference, footprint text): the first in the file
    for reference, value, block in _footprint_blocks(text):
        for family, _, _ in _RX32_FAMILIES:
            if value.startswith(family) and family not in chosen:
                chosen[family] = (reference, block)
    assert sorted(chosen) == sorted(family for family, _, _ in _RX32_FAMILIES), "a part family left the board"
    references = {reference for reference, _ in chosen.values()}
    assert len(references) == len(chosen)
    cut = tmp_path / "rx32_cut.kicad_pcb"
    cut.write_text(_rx32_footprints(text, references), encoding="utf-8")
    kinds = {}
    for block in blocks.inventory(Board(cut))["blocks"]:
        if block["type"] not in ("interconnect", "transition", "external"):
            kinds[block["reference"]] = (block["type"], block.get("ic_function"))
    for family, kind, function in _RX32_FAMILIES:
        assert kinds[chosen[family][0]] == (kind, function), family
    rows = {row["reference"]: row for row in objects.components(Board(cut))}
    # An unnumbered pad without copper (a paste opening of an exposed pad) is not a pin. Expected counts: this
    # test's own reading of each footprint's text.
    openings = {}
    for family, (reference, block) in chosen.items():
        in_text = _pads_in_text(block)
        opening = [p for p in in_text if not p[0] and not p[2] and p[1] != "np_thru_hole"]
        openings[family] = len(opening)
        row = rows[reference]
        assert len(row["apertures"]) == len(opening), family
        assert len(row["pads"]) == len(in_text) - len(opening), family
        assert all(not a["layers"] and not a["number"] for a in row["apertures"]), family
    # The subject is on the board: the SoC, the bus switch and the LDO have openings, the decoder has none.
    assert openings["ESP32-S3"] > 1 and openings["SN74CB3Q3245"] > 0 and openings["TLV75733"] > 0
    assert openings["SN74LVC138A"] == 0 and rows[chosen["SN74LVC138A"][0]]["apertures"] == []
    esp = rows[chosen["ESP32-S3"][0]]
    assert all(p["number"] for p in esp["pads"])
    exposed = {a["of_pad"] for a in esp["apertures"]}
    assert len(exposed) == 1 and exposed != {None}
    assert any(p["number"] in exposed and p["layers"] for p in esp["pads"])       # they lie on the exposed pad



# ---- RT-016. the project's clearance (RX32 hub 0.09 mm, arm 0.075 mm) agrees with kicad-cli DRC --------

def _clearance_project(clearance):
    """A ``.kicad_pro`` whose Default net class and board minimum are ``clearance`` mm and which names no
    other class for the test nets: the RX32 project's JSON (part of the repository) with only those
    values replaced and its patterns and assignments removed."""
    data = json.loads(_rx32(RX32_PROJECT).read_bytes())
    data["board"]["design_settings"]["rules"]["min_clearance"] = clearance
    for row in data["net_settings"]["classes"]:
        if row["name"] == "Default":
            row["clearance"] = clearance
    data["net_settings"]["netclass_patterns"] = []
    data["net_settings"]["netclass_assignments"] = None
    return json.dumps(data, indent=2).encode("utf-8")


def _drc_on_folder(folder, out):
    """kicad-cli pcb drc on ``folder/board.kicad_pcb`` with whatever project lies beside it; the clearance
    violations of its JSON report."""
    out.mkdir()
    report = out / "drc.json"
    done = subprocess.run([CLI, "pcb", "drc", "--format", "json", "--severity-all", "--units", "mm",
                           "-o", str(report), str(folder / "board.kicad_pcb")],
                          capture_output=True, text=True, timeout=180)
    assert done.returncode in (0, 5) and report.is_file(), (done.returncode, done.stderr[-400:])
    data = json.loads(report.read_text(encoding="utf-8"))
    return [v for v in data.get("violations") or [] if v.get("type") == "clearance"]


def test_rx32_hub_project_clearance_is_0_09_mm():
    """The hub value of the RT-016 gate is the RX32 project's own (its file, not a number of this test)."""
    in_file, classes, _ = _project_facts(_rx32(RX32_PROJECT).read_bytes())
    assert in_file["min_clearance"] == classes["Default"] == 0.09


@needs_kicad
@pytest.mark.parametrize("style, clearance", [("hub", 0.09), ("arm", 0.075)])
def test_project_clearance_agrees_with_kicad_cli_drc_on_the_project_folder(tmp_path, style, clearance):
    """RT-016: a stored board with its uploaded project: the service's rules, its own copper-clearance check
    and kicad-cli DRC on the stored project folder agree below, at and above the project's clearance."""
    raw = _clearance_project(clearance)
    default = checks.KICAD_DEFAULTS["clearance_mm"]
    assert clearance + 0.02 < default          # each case below is a violation under KiCad's default
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    try:
        for gap, violates in ((round(clearance - 0.01, 3), True), (clearance, False),
                              (round(clearance + 0.01, 3), False)):
            up = svc.dispatch("POST", PREFIX + "boards", _gap_board(gap).encode("utf-8"),
                              "application/octet-stream")
            reply = svc.dispatch("POST", f"{PREFIX}boards/{up['id']}/project", raw, "application/json")
            assert reply["design_rules"]["source"] == "project"
            assert reply["design_rules"]["values"]["clearance_mm"] == clearance
            assert reply["design_rules"]["values"]["min_clearance_mm"] == clearance
            app = svc.app(up["id"])
            track = next(t for t in app.board.tracks if t.net == "RF")
            core = LineString(geom.track_points(track))
            ours = next(row for row in checks.track_checks(app.scene(), track.net, track.layer, track.uuid, core,
                                                           track.width) if row["check"] == "copper_clearance")
            assert ours["rule_mm"] == clearance and ours["measured_mm"] == pytest.approx(gap, abs=1e-6)
            # kicad-cli on a copy of the stored folder: the board and the project exactly as stored.
            folder = svc.boards / up["id"]
            project_folder = tmp_path / f"{style}-{gap:g}"
            project_folder.mkdir()
            for leaf in ("board.kicad_pcb", "board.kicad_pro"):
                (project_folder / leaf).write_bytes((folder / leaf).read_bytes())
            assert (project_folder / "board.kicad_pro").read_bytes() == raw
            kicad = _drc_on_folder(project_folder, tmp_path / f"{style}-{gap:g}-report")
            assert (len(kicad) == 1) is violates and ours["passed"] is (not violates), (style, gap, kicad, ours)
            # The same board without its project violates KiCad's default clearance.
            (project_folder / "board.kicad_pro").unlink()
            assert len(_drc_on_folder(project_folder, tmp_path / f"{style}-{gap:g}-alone")) == 1
    finally:
        svc.close()


# ---- RT-017. reads without a revision answer for the head, selection included -------------------------

VIA_UUID = "00000000-0000-0000-0000-0000000f0001"


def _edit_board_with_via(folder):
    """The synthetic edit board with one ground via far from the RF line."""
    text = EB.board_text().rstrip()
    assert text.endswith(")")
    via = (f'\t(via (at 50 30) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1) '
           f'(uuid "{VIA_UUID}"))\n')
    path = folder / "edit_via.kicad_pcb"
    path.write_bytes((text[:-1] + via + ")\n").encode("utf-8"))
    return path


def test_worker_reads_without_a_revision_answer_for_the_head_after_an_accept(tmp_path):
    worker = Worker(tmp_path / "data", kicad_cli=None)
    try:
        sequence = iter(range(1, 1000))

        def ask(method, path, body=None, content_type="application/json", raw=None):
            data = raw if raw is not None else json.dumps(body or {}).encode() if method == "POST" else b""
            reply = worker.handle({"id": next(sequence), "method": method, "path": PREFIX + path, "query": "",
                                   "owner": "desktop:board-studio", "content_type": content_type if data else "",
                                   "body_b64": base64.b64encode(data).decode()})
            assert reply["status"] == 200, base64.b64decode(reply["body_b64"])[:400]
            return json.loads(base64.b64decode(reply["body_b64"]))

        up = ask("POST", "boards", raw=_edit_board_with_via(tmp_path).read_bytes(),
                 content_type="application/octet-stream")
        route = f"boards/{up['id']}"
        component = next(c for c in up["board"]["components"] if c["reference"] == "J1")
        assert len(up["board"]["vias"]) == 1
        via = up["board"]["vias"][0]
        # Before any edit the head is r0000, with or without the field.
        assert ask("POST", f"{route}/selection", {"net": "RF"})["revision"] == "r0000"
        plan = ask("POST", f"{route}/edit-plan", {"operation": "set_track_width",
                                                  "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.5}})
        assert plan["candidate"]["admissible"], plan["candidate"]["refusals"]
        head = ask("POST", f"{route}/edit-accept", {"candidate": plan["candidate"]["id"],
                                                    "waive_kicad_drc": True})["head"]
        assert head != "r0000"
        reads = {
            "component": lambda extra: ask("POST", f"{route}/component", {"id": component["id"], **extra}),
            "via": lambda extra: ask("POST", f"{route}/via", {"id": via["id"], **extra}),
            # board_json: the GET form takes no revision; its POST form (document) does.
            "board_json": lambda extra: ask("POST", f"{route}/document", extra) if extra else ask("GET", route),
            "selection": lambda extra: ask("POST", f"{route}/selection", {"net": "RF", **extra}),
        }
        for name, read in reads.items():
            assert read({})["revision"] == head, name
            assert read({"revision": "r0000"})["revision"] == "r0000", name
            assert read({"revision": head})["revision"] == head, name
        assert ask("POST", f"{route}/document", {})["revision"] == head
        # The content follows: the head's RF width is the edit's, r0000's the opened board's.
        assert ask("POST", f"{route}/selection", {"net": "RF"})["widths"] == [0.5]
        assert ask("POST", f"{route}/selection", {"net": "RF", "revision": "r0000"})["widths"] == [0.3]
        assert _widths(ask("GET", route)["board"]) == [0.5]
        assert _widths(ask("POST", f"{route}/document", {"revision": "r0000"})["board"]) == [0.3]
        # Objects the edit left alone read the same in both revisions, apart from the revision they name.
        for name in ("component", "via"):
            at_head, at_root = reads[name]({}), reads[name]({"revision": "r0000"})
            assert {k: v for k, v in at_head.items() if k != "revision"} == \
                   {k: v for k, v in at_root.items() if k != "revision"}, name
        # After undo the head is r0000 again and the unnamed selection follows it.
        ask("POST", f"{route}/revision-undo", {})
        assert ask("POST", f"{route}/selection", {"net": "RF"})["revision"] == "r0000"
    finally:
        worker.service.close()


# ---- RT-018. outline_faces area against KiCad's own board outline (pcbnew) ----------------------------

def _kicad_python():
    """KiCad's bundled Python (it carries pcbnew), beside kicad-cli; None without KiCad."""
    if CLI is None:
        return None
    candidate = Path(CLI).with_name("python.exe" if Path(CLI).suffix.lower() == ".exe" else "python3")
    return candidate if candidate.is_file() else None


KICAD_PYTHON = _kicad_python()

PCBNEW_OUTLINE = """import json, sys
import pcbnew
board = pcbnew.LoadBoard(sys.argv[1])
shape = pcbnew.SHAPE_POLY_SET()
ok = board.GetBoardPolygonOutlines(shape, False)
faces = [{"holes": shape.HoleCount(i), "area_mm2": shape.Outline(i).Area() / 1e12
          - sum(shape.Hole(i, h).Area() / 1e12 for h in range(shape.HoleCount(i)))}
         for i in range(shape.OutlineCount())]
print(json.dumps({"ok": bool(ok), "area_mm2": shape.Area() / 1e12, "faces": faces,
                  "version": pcbnew.Version()}))
"""


@pytest.mark.skipif(KICAD_PYTHON is None, reason="KiCad (kicad-cli with its bundled pcbnew Python) is not installed")
def test_outline_faces_area_matches_kicad_pcbnew_board_outline(tmp_path):
    board_path = tmp_path / "cutout.kicad_pcb"
    board_path.write_text(CUTOUT_BOARD, encoding="utf-8")
    script = tmp_path / "scripts" / "outline.py"           # kept apart from the board's folder
    script.parent.mkdir()
    script.write_text(PCBNEW_OUTLINE, encoding="utf-8")
    done = subprocess.run([str(KICAD_PYTHON), "-I", str(script), str(board_path)], capture_output=True,
                          text=True, timeout=180, cwd=str(script.parent))
    assert done.returncode == 0, done.stderr[-800:]
    kicad = json.loads(done.stdout.strip().splitlines()[-1])
    assert kicad["ok"]
    region = geom.outline_faces(Board(board_path))
    ours = sorted(({"holes": len(p.interiors), "area_mm2": p.area} for p in region.geoms),
                  key=lambda f: -f["area_mm2"])
    theirs = sorted(kicad["faces"], key=lambda f: -f["area_mm2"])
    # The same faces (the board with three cut-outs, the rotated footprint slot among them, and the island
    # inside the large cut-out) and the same area, to within the arc approximation of the circular cut-out.
    assert [f["holes"] for f in ours] == [f["holes"] for f in theirs] == [3, 0]
    for a, b in zip(ours, theirs):
        assert a["area_mm2"] == pytest.approx(b["area_mm2"], rel=1e-4)
    assert region.area == pytest.approx(kicad["area_mm2"], rel=1e-4)
    print(f"\nRT-018 outline area: metaclaw {region.area:.6f} mm2, KiCad {kicad['version']} pcbnew "
          f"{kicad['area_mm2']:.6f} mm2, relative difference {abs(region.area / kicad['area_mm2'] - 1):.2e}")
