"""Edit engine on the read-only LMX2820 board (demos 1 and 3).

The board is read in place and uploaded into a temporary service data root; it
is never copied into the repository. KiCad-refereed cases also need kicad-cli.
Pinned values were measured on this host with KiCad 10.0.8 on 2026-11-12. The line
model values were re-pinned the same day when same-layer ground (grounded
coplanar waveguide, ``metaclaw_board.coplanar``) replaced plain microstrip: six
B.Cu segments of NetJ2_9 run between GND pour at the pour's 0.5 mm clearance.
The refill rows were re-pinned again on 2026-11-12 when the refill prediction
became two-dimensional (``coplanar.Pour``): widening the net removes the GND
pour beside 1e97c258 (island/minimum thickness, as KiCad's refill does), so it
needs the microstrip width, and the refilled pour beside 59472f3c stays beyond
the clearance near the GND via, the NetR38_1 via and the VCCDIG track.
"""
import json
import os
from pathlib import Path
import re

import pytest

pytest.importorskip("numpy", reason="Board edit engine requires numpy")
pytest.importorskip("shapely", reason="Board edit engine requires shapely")

from shapely.geometry import LineString

from metaclaw_board import checks, edit, geom, impedance, region as R, sexpr
from metaclaw_board.board import Board
from metaclaw_board.service import BoardService, RequestError

BOARD = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
CLI = checks.find_kicad_cli()
pytestmark = pytest.mark.skipif(not BOARD.is_file(), reason=f"read-only real board {BOARD} is absent")
needs_kicad = pytest.mark.skipif(CLI is None, reason="kicad-cli (KiCad 10) is not installed on this host")

NET, LAYER = "NetJ2_9", "B.Cu"
ZONE_BCU_GND = "6e3ab094-876c-4899-90d8-0555cfd43628"
# segment: (length mm, new width mm, new Z0 ohm, outcome, limiting (kind, id, net) or None,
#           model after, predicted gap left|right after mm, required width mm with the refill)
IMPEDANCE_REFILL = {
    "1e97c258-8350-4e79-9380-8d80de156f0b": (3.81, 1.156, 49.987, "target reached", None,
                                             "microstrip", (0.5, None), 1.155493),
    "34ef6d03-4f25-4340-82a0-a36bb223f4ae": (5.891048, 1.055, 49.975, "target reached", None,
                                             "grounded coplanar waveguide", (0.5, 0.5), 1.054082),
    "40e7b4cd-a02d-491a-846c-741e73baecd9": (11.43, 0.87, 58.894, "clearance limited",
                                             ("via", "c9c7ab1b-f82c-4bbe-a8f0-f106d2b9acd2", "NetJ2_10"),
                                             "microstrip", (0.5, None), 1.155493),
    "4e1e48c1-2508-43e0-bd86-e89daf59bf62": (2.334867, 1.156, 49.987, "target reached", None,
                                             "microstrip", (None, 0.5), 1.155493),
    "55f0894f-682b-4e7e-a57b-9fd1f9464d3e": (17.78, 1.055, 49.975, "target reached", None,
                                             "grounded coplanar waveguide", (0.5, 0.5), 1.054082),
    "59472f3c-09ed-46e6-8547-2ccdb34095d9": (5.3594, 0.616, 68.308, "clearance limited",
                                             ("via", "3d0ff72c-5256-4855-a3f4-4ced1676c123", "GND"),
                                             "grounded coplanar waveguide", (0.610136, 0.707409), 1.070245),
    "5c933b8c-097f-49ae-833d-d68343e2df95": (3.592102, 1.055, 49.975, "target reached", None,
                                             "grounded coplanar waveguide", (0.5, 0.5), 1.054082),
    "760cb36b-8d6b-4696-a510-b8c8cfde81a1": (7.72302, 0.888, 55.007, "clearance limited",
                                             ("via", "68120030-85bd-493b-b685-2009952cc09d", "GND"),
                                             "grounded coplanar waveguide", (0.5, 0.5), 1.054082),
}
GCPW, MS = "grounded coplanar waveguide", "microstrip"
# segment: (line model at 0.381 mm, measured GND pour gap left, right in mm (None: no ground within reach),
#           Z0 before ohm, 50 ohm width with pours refilled around this segment alone mm)
LINES = {
    "1e97c258-8350-4e79-9380-8d80de156f0b": (GCPW, 0.5005, 0.5005, 81.842, 1.054082),
    "34ef6d03-4f25-4340-82a0-a36bb223f4ae": (GCPW, 0.500501, 0.5005, 81.842, 1.054082),
    "40e7b4cd-a02d-491a-846c-741e73baecd9": (MS, 0.5005, None, 87.409, 1.155493),
    "4e1e48c1-2508-43e0-bd86-e89daf59bf62": (MS, None, 0.5005, 87.409, 1.155493),
    "55f0894f-682b-4e7e-a57b-9fd1f9464d3e": (GCPW, 0.5005, 0.5005, 81.842, 1.054082),
    "59472f3c-09ed-46e6-8547-2ccdb34095d9": (GCPW, 0.5005, 0.5005, 81.842, 1.070393),   # pour lost near GND via
    "5c933b8c-097f-49ae-833d-d68343e2df95": (GCPW, 0.500501, 0.5005, 81.842, 1.054082),
    "760cb36b-8d6b-4696-a510-b8c8cfde81a1": (GCPW, 0.5005, 0.500501, 81.842, 1.054082),
}
# edge: (position mm, inset mm, minimum slack mm, hole_to_component mm, hole_to_ground_copper mm)
HOLES_NPTH = {
    0: ([123.150396, 63.38944], 3.45, 0.570433, 4.347402, 0.820433),
    1: ([102.4011, 84.2536], 4.7, 0.098385, 1.001815, 0.348385),
    2: ([122.266513, 140.077022], 7.45, 0.19403, 0.19403, 2.82111),
    3: ([168.7511, 151.6036], 4.2, 0.035995, 0.035995, 0.768079),
    4: ([174.02858, 146.440983], 3.45, 0.43688, 0.48271, 0.68688),
    5: ([195.8511, 87.2536], 3.45, 0.565869, 0.716365, 0.815869),
    6: ([173.851804, 63.38944], 3.45, 0.570433, 3.985996, 0.820433),
    7: ([163.7511, 57.6536], 3.45, 0.905618, 2.714354, 1.155618),
}
# edge: (position mm, inset mm, minimum slack mm, hole_to_copper mm) for the plated GND pad
HOLES_PAD = {
    0: ([104.76562, 82.12777], 3.7, 0.584568, 19.512895),
    1: ([106.1511, 108.0036], 8.45, 0.0025, 0.305423),
    2: ([121.91296, 138.309255], 8.45, 0.205966, 1.299836),
    3: ([168.7511, 151.3536], 4.45, 0.035995, 4.11251),
    4: ([174.02858, 146.08743], 3.7, 0.453006, 1.055491),
    5: ([195.6011, 117.7536], 3.7, 0.746944, 29.211509),
    6: ([171.90726, 61.79845], 3.7, 0.573473, 2.638407),
    7: ([163.7511, 57.9036], 3.7, 0.881892, 2.9695),
}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    svc = BoardService(tmp_path_factory.mktemp("lmx-edits") / "data", kicad_cli=CLI or False)
    up = svc.dispatch("POST", "/api/board/boards", BOARD.read_bytes(), "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/"

    def call(op, body=None):
        return svc.dispatch("POST", route + op, json.dumps(body or {}).encode(), "application/json")
    call.svc, call.id = svc, up["id"]
    return call


def test_longest_bcu_net_and_its_estimate_before(real):
    board = Board(BOARD)
    lengths = {}
    for t in board.tracks:
        if t.layer == LAYER:
            lengths[t.net] = lengths.get(t.net, 0.0) + geom.track_length(t)
    longest = max(lengths, key=lengths.get)
    assert longest == NET and lengths[NET] == pytest.approx(57.920437, abs=1e-6)
    segs = [t for t in board.tracks if t.net == NET and t.layer == LAYER]
    assert len(segs) == 8 and {t.width for t in segs} == {0.381}
    region = R.extract(board, NET)
    ref = region.ref_of[LAYER]
    assert ref["layer"] == "In2.Cu" and ref["h"] == pytest.approx(0.57912) and ref["eps_r"] == 4.2
    # The strip alone (no profile) keeps the microstrip estimate it had before same-layer ground was modelled.
    z0 = impedance.line_estimate(region, LAYER, 0.381)[0]
    assert z0 == pytest.approx(87.409, abs=5e-4)
    assert impedance.width_for(region, LAYER, 50.0) == pytest.approx(1.155493, abs=1e-6)
    # Per segment: the GND pour on B.Cu sits at its 0.5 mm clearance on both sides of six segments.
    scene = checks.Scene(board, checks.design_rules(BOARD), region.ref_nets)
    profiles = impedance.segment_profiles(scene, region, LAYER, segs)
    for seg, (model, left, right, z_before, need) in LINES.items():
        row = impedance.segment_estimate(region, LAYER, 0.381, profiles[seg])
        assert row["model"] == model and row["z0_ohm"] == pytest.approx(z_before, abs=5e-4)
        for side, gap in (("left", left), ("right", right)):
            assert row["gap_mm"][side] == (None if gap is None else pytest.approx(gap, abs=2e-6))
        assert row["model_reason"] == ("both_sides" if model == GCPW else "one_side")
        assert impedance.width_for(region, LAYER, 50.0, profile=profiles[seg], zones="refill") == pytest.approx(
            need, abs=1e-6)
    selection = real("selection", {"net": NET})
    line = next(l for l in selection["lines"] if l["layer"] == LAYER)
    # The page's line row is the estimate shared by the most length (44.16 of 57.92 mm are GCPW).
    assert line["z0"] == 81.84 and line["model"] == GCPW and line["z0_range"] == [81.84, 87.41]
    rows = {r["segment"]: r for r in selection["segments"]}
    assert {s: rows[s]["model"] for s in LINES} == {s: v[0] for s, v in LINES.items()}


def test_width_and_hole_edits_preserve_every_other_byte():
    text = edit.load_text(BOARD)
    assert "\r\n" in text
    doc = edit.Document(text)
    assert doc.text() == text
    changes = edit.set_track_width(doc, NET, LAYER, 1.156)
    ids = {c["id"] for c in changes}
    assert len(ids) == 8
    new = doc.text()
    a, b = edit.Document(text), edit.Document(new)
    pairs = list(zip(a.root.items[1:], b.root.items[1:]))
    assert len(a.root.items) == len(b.root.items) and a.tail == b.tail
    differing = [x for x, y in pairs if sexpr.dumps(x) != sexpr.dumps(y)]
    assert {edit.node_uuid(x) for x in differing} == ids
    assert new.replace("(width 1.156)", "(width 0.381)") == text and new.count("(width 1.156)") == 8
    hole = edit.add_mounting_hole(doc, 123.150396, 63.38944, edit.hole_spec())
    edit.remove_object(doc, hole["id"])
    assert doc.text() == new


@needs_kicad
def test_impedance_target_50_ohm_with_zone_refill(real):
    cand = real("edit-plan", {"operation": "impedance_target",
                              "arguments": {"net": NET, "layer": LAYER, "target_ohm": 50, "zones": "refill"}})
    cand = cand["candidate"]
    assert cand["admissible"], cand["refusals"]
    assert cand["results"]["required_width_mm"] == pytest.approx(1.054082, abs=1e-6)
    assert cand["results"]["required_width_range_mm"] == pytest.approx([1.054082, 1.155493], abs=1e-6)
    assert [z["id"] for z in cand["zones"]["zones_changed"]] == [ZONE_BCU_GND]
    assert cand["zones"]["identical_to_kicad_save"] is True
    readback = cand["results"]["candidate_readback"]
    assert readback["segments"] == 8 and readback["mismatched"] == []
    rows = {s["segment"]: s for s in cand["results"]["segments"]}
    assert set(rows) == set(IMPEDANCE_REFILL)
    for seg, (length, width, z_new, outcome, limit, model_after, gaps, need) in IMPEDANCE_REFILL.items():
        row = rows[seg]
        model, _, _, z_before, _ = LINES[seg]
        assert (row["length_mm"], row["old_width_mm"], row["old_z0_ohm"]) == (pytest.approx(length, abs=1e-6),
                                                                             0.381, z_before)
        assert row["model_before"] == model and row["model"] == model_after
        assert row["required_width_mm"] == pytest.approx(need, abs=1e-6)
        for side, gap in zip(("left", "right"), gaps):
            assert row["gap_mm"][side] == (None if gap is None else pytest.approx(gap, abs=2e-6))
        # KiCad's refilled candidate, read back with the same measurement, agrees with the prediction.
        assert row["candidate_matches_prediction"] is True, (seg, row["line_after"], row["line_candidate"])
        assert row["line_candidate"]["model"] == model_after
        assert row["line_candidate"]["z0_ohm"] == pytest.approx(z_new, abs=0.1)
        assert row["new_width_mm"] == pytest.approx(width, abs=1e-9)
        assert row["new_z0_ohm"] == pytest.approx(z_new, abs=1e-3) and row["outcome"] == outcome
        if limit is None:
            assert row["limited_by"] is None
        else:
            near = row["limited_by"][0]
            assert (near["nearest"]["kind"], near["nearest"]["id"], near["nearest"]["net"]) == limit
            assert near["measured_mm_at_final_width"] == pytest.approx(0.2, abs=5e-5) and near["rule_mm"] == 0.2
    drc = real("edit-check", {"candidate": cand["id"]})["kicad_drc"]
    assert drc["passed"] and drc["new_count"] == 0 and drc["base_count"] == 1004
    rev = real("edit-accept", {"candidate": cand["id"]})["revision"]
    stored = real.svc.revision_root / real.id / rev["id"] / "board.kicad_pcb"
    loaded = checks.run_drc(CLI, edit.load_text(stored), real.svc.scratch)
    assert checks.compare_drc(real.svc.app(real.id).editor.base_drc("r0000")["report"], loaded["report"],
                              set(IMPEDANCE_REFILL) | {ZONE_BCU_GND})["passed"]


def test_impedance_target_50_ohm_with_fixed_zones(real):
    cand = real("edit-plan", {"operation": "impedance_target", "base": "r0000",
                              "arguments": {"net": NET, "layer": LAYER, "target_ohm": 50}})["candidate"]
    assert cand["admissible"] and cand["zones"]["mode"] == "fixed"
    rows = cand["results"]["segments"]
    assert sorted(r["new_width_mm"] for r in rows) == [0.381] + [0.382] * 7
    for row in rows:
        near = row["limited_by"][0]["nearest"]
        assert near["kind"] == "zone_fill" and near["id"].startswith(ZONE_BCU_GND) and near["net"] == "GND"
        assert row["limited_by"][0]["rule_mm"] == 0.5          # the zone's own clearance, as KiCad applies it
    cannot = [r for r in rows if r["outcome"] == "cannot widen"]
    assert [r["segment"] for r in cannot] == ["34ef6d03-4f25-4340-82a0-a36bb223f4ae"] and not cannot[0]["improved"]


def _holes(real, plated):
    cand = real("edit-plan", {"operation": "mounting_holes_per_edge", "base": "r0000",
                              "arguments": {"plated": plated, "inset_search_mm": 15}})["candidate"]
    assert cand["admissible"], cand["refusals"]
    return cand


@needs_kicad
def test_eight_m3_holes_non_plated(real):
    cand = _holes(real, False)
    edges = cand["results"]["edges"]
    assert cand["results"]["edge_count"] == 8 and cand["results"]["placed"] == 8
    for e in edges:
        pos, inset, slack, comp, ground = HOLES_NPTH[e["edge"]]
        rows = {c["check"]: c for c in e["checks"]}
        assert e["position_mm"] == pytest.approx(pos, abs=1e-6) and e["inset_mm"] == pytest.approx(inset)
        assert e["min_slack_mm"] == pytest.approx(slack, abs=1e-6)
        assert rows["hole_to_component"]["measured_mm"] == pytest.approx(comp, abs=1e-6)
        assert rows["hole_to_ground_copper"]["measured_mm"] == pytest.approx(ground, abs=1e-6)
        assert all(c["passed"] for c in e["checks"]) and rows["hole_to_silkscreen"]["measured_mm"] is not None
    # The refilled ground zones keep the hole clearance on the candidate itself.
    final = [c for c in cand["checks"] if c["check"] == "hole_to_ground_copper"]
    assert len(final) == 8 and all(c["passed"] and c["measured_mm"] >= 0.25 for c in final)
    assert len(cand["zones"]["zones_changed"]) == 4
    drc = real("edit-check", {"candidate": cand["id"]})["kicad_drc"]
    assert drc["passed"] and drc["new_count"] == 0
    # The impedance test above moved the head to r0001. This candidate starts from the opened board on
    # purpose (base r0000), so accepting it is a branch and has to be asked for.
    with pytest.raises(RequestError) as stale:
        real("edit-accept", {"candidate": cand["id"]})
    assert stale.value.status == 409 and "the head is now r0001" in str(stale.value)
    rev = real("edit-accept", {"candidate": cand["id"], "branch": True})["revision"]
    assert rev["parent"] == "r0000"
    stored = real.svc.revision_root / real.id / rev["id"] / "board.kicad_pcb"
    editor = real.svc.app(real.id).editor
    loaded = checks.run_drc(CLI, edit.load_text(stored), real.svc.scratch)
    assert checks.compare_drc(editor.base_drc("r0000")["report"], loaded["report"],
                              editor.candidates[cand["id"]]["edited"])["passed"]
    diff = real("revision-compare", {"a": "r0000", "b": rev["id"]})
    kinds = sorted((c["change"], c["kind"]) for c in diff["changes"])
    assert kinds == [("added", "footprint")] * 8 + [("modified", "zone")] * 4
    holes = {c["id"] for c in rev["objects_changed"] if c["kind"] == "mounting_hole"}
    assert {c["id"] for c in diff["changes"] if c["change"] == "added"} == holes
    for c in diff["changes"]:
        if c["kind"] == "zone":
            assert any(v["removed_area_mm2"] > 0 for v in c["difference"].values())


@needs_kicad
def test_eight_m3_holes_plated_ground_pad(real):
    cand = _holes(real, True)
    assert cand["results"]["placed"] == 8 and cand["results"]["ground_copper"] == "bond"
    for e in cand["results"]["edges"]:
        pos, inset, slack, copper = HOLES_PAD[e["edge"]]
        rows = {c["check"]: c for c in e["checks"]}
        assert e["position_mm"] == pytest.approx(pos, abs=1e-6) and e["inset_mm"] == pytest.approx(inset)
        assert e["min_slack_mm"] == pytest.approx(slack, abs=1e-6)
        assert rows["hole_to_copper"]["measured_mm"] == pytest.approx(copper, abs=1e-6)
        assert rows["hole_to_ground_copper"]["rule_mm"] is None          # bonded to ground
    drc = real("edit-check", {"candidate": cand["id"]})["kicad_drc"]
    assert drc["passed"] and drc["new_count"] == 0


# ---- fast turn: the faster plan reproduces the frozen reference (contract section 3.8) ----------

# Written by tmp/board-kit-harp/fast-turn/make_golden.py from the source state before the fast-turn
# changes (2026-11-12T23:12Z). Scratch evidence, not shipped: the comparison is skipped where it is absent.
GOLDEN = Path(os.environ.get("METACLAW_BOARD_GOLDEN") or
              Path(__file__).resolve().parents[3] / "tmp" / "board-kit-harp" / "fast-turn" / "golden-20261112")
VERDICT = ("base_count", "candidate_count", "new_count", "new", "count_by_type", "passed", "rule")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
SAVE_FLAG = re.compile(r'"identical_to_kicad_save": (true|false)')
SELECTION = {"kind": "net", "id": NET, "layer": LAYER}


def _renamer(known):
    """Generated UUIDs (not in the opened board) by their order of first appearance."""
    mapping = {}
    return lambda m: m.group(0) if m.group(0) in known else mapping.setdefault(m.group(0), f"NEW-{len(mapping):04d}")


def _canon_candidate(cand, known):
    cand = {k: v for k, v in cand.items() if k not in ("id", "kicad_drc")}
    return UUID.sub(_renamer(known), json.dumps(cand, indent=1, sort_keys=True))


def _canon_board(text, known):
    """(text without the added top-level items, the added items): KiCad orders footprints by their generated UUID."""
    doc = edit.Document(text)
    added = [n for n in doc.top() if edit.node_uuid(n) and edit.node_uuid(n) not in known]
    for node in added:
        doc.root.items.remove(node)
    return doc.text(), sorted(UUID.sub(_renamer(known), sexpr.dumps(n)) for n in added)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    """Its own upload: nothing is accepted here, so every plan starts from the opened board."""
    svc = BoardService(tmp_path_factory.mktemp("lmx-reference") / "data", kicad_cli=CLI or False)
    up = svc.dispatch("POST", "/api/board/boards", BOARD.read_bytes(), "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/"

    def tool(name, arguments, selection=None):
        body = {"tool": name, "arguments": arguments, "selection": selection or {}}
        return svc.dispatch("POST", route + "assistant-call", json.dumps(body).encode(), "application/json")
    tool.svc, tool.editor = svc, svc.app(up["id"]).editor
    tool.known = set(UUID.findall(BOARD.read_bytes().decode("utf-8")))
    yield tool
    svc.close()


@needs_kicad
@pytest.mark.parametrize("label,name,arguments,selection", [
    ("impedance_50_NetJ2_9_B.Cu", "plan_impedance_target", {"target_ohm": 50}, SELECTION),
    ("holes_M3_per_edge", "plan_mounting_holes_per_edge", {"hole": "M3"}, None)])
def test_plan_reproduces_the_frozen_reference(fresh, label, name, arguments, selection):
    if not (GOLDEN / f"{label}.candidate.json").is_file():
        pytest.skip(f"frozen reference {GOLDEN} is absent")
    plan = fresh(name, arguments, selection)
    assert plan["status"] == "ok"
    cand = plan["result"]["candidate"]
    text = fresh.editor.candidates[cand["id"]]["text"]
    want = json.loads((GOLDEN / f"{label}.candidate.json").read_text(encoding="utf-8"))
    want_text = (GOLDEN / f"{label}.candidate_board.kicad_pcb").read_bytes().decode("utf-8")
    want_verdict = json.loads((GOLDEN / f"{label}.drc_verdict.json").read_text(encoding="utf-8"))
    holes = cand["operation"] == "mounting_holes_per_edge"
    # Whether KiCad's save equals a hole candidate varies with the generated footprint UUIDs
    # (KiCad orders footprints by UUID; seen with the unchanged code too), so it is not compared there.
    flag = (lambda t: SAVE_FLAG.sub("", t)) if holes else (lambda t: t)
    assert flag(_canon_candidate(cand, fresh.known)) == flag(_canon_candidate(want, fresh.known))
    if not holes:
        assert text == want_text                                     # the candidate board, byte for byte
    assert _canon_board(text, fresh.known) == _canon_board(want_text, fresh.known)
    # The plan's own verdict, and the one check_candidate returns, are the reference's seven verdict fields
    # (KiCad pairs items differently from run to run, so the pairing counts are not compared).
    assert {k: cand["kicad_drc"][k] for k in VERDICT} == want_verdict
    check = fresh("check_candidate", {"candidate": cand["id"]}, selection)
    assert {k: check["result"]["kicad_drc"][k] for k in VERDICT} == want_verdict
    refused = fresh("plan_mounting_holes_per_edge", {"hole": "M2"})
    assert refused["status"] == "invalid_arguments" and refused["candidate"] is None


@needs_kicad
def test_plan_verdict_is_the_separate_check_and_fast_paths_equal_plain_ones(fresh):
    from .test_fast_turn import _items
    editor = fresh.editor
    first = fresh("plan_impedance_target", {"target_ohm": 50}, SELECTION)
    cand = first["result"]["candidate"]
    entry = editor.candidates[cand["id"]]
    text = entry["text"]
    # 1. One KiCad pass: the refill run's report is the candidate's (KiCad saved exactly these bytes).
    assert cand["zones"]["identical_to_kicad_save"] is True and entry["drc_source"] == "plan_refill_run"
    assert [k["purpose"] for k in first["timing"]["kicad"] if k["purpose"] != "baseline_drc"] == ["refill_save_drc"]
    separate = checks.run_drc(CLI, text, fresh.svc.scratch)           # what check_candidate ran before
    old = checks.compare_drc(editor.base_drc("r0000")["report"], separate["report"], entry["edited"])
    assert {k: cand["kicad_drc"][k] for k in VERDICT} == {k: old[k] for k in VERDICT}
    assert "--refill-zones" in cand["kicad_drc"]["command"] and "--refill-zones" not in separate["command"]
    # 2. A second plan of the same request differs only in its id.
    second = fresh("plan_impedance_target", {"target_ohm": 50}, SELECTION)["result"]["candidate"]
    strip = lambda c: json.dumps({k: v for k, v in c.items() if k not in ("id", "kicad_drc")}, sort_keys=True)
    assert strip(cand) == strip(second) and editor.candidates[second["id"]]["text"] == text
    assert {k: second["kicad_drc"][k] for k in VERDICT} == {k: cand["kicad_drc"][k] for k in VERDICT}
    # 3. The cached document of the base revision is untouched by the plans.
    base_doc = editor.document("r0000")
    assert base_doc.text() == editor.text("r0000") == edit.load_text(BOARD)
    # 4. The candidate rebuilt on a fork is the candidate text; its board and scene built from the base
    #    ones (items of untouched board items taken over) equal the ones parsed and collected afresh.
    doc = base_doc.fork()
    table = edit.tracks(doc)
    for change in cand["objects_changed"]:
        if change["kind"] == "track":
            edit.set_track_width(doc, NET, LAYER, change["after"]["width_mm"], [change["id"]], table)
    version, zones = edit.zones_from_text(text)
    assert version == doc.root.find("version").vals()
    assert edit.splice_zones(doc, zones) == [ZONE_BCU_GND]
    assert doc.text() == text
    rules, ground = checks.design_rules(editor.store.original), R.guess_reference(editor.board("r0000"))
    base_scene = editor.scene("r0000", rules, ground)
    fast_board = Board.from_tree(BOARD, doc.root, doc.tail, editor.board("r0000"))
    plain_board = Board(BOARD, text=text)
    for name in ("tracks", "vias", "footprints", "fills", "edges", "unfilled_zones", "copper_layers"):
        assert getattr(fast_board, name) == getattr(plain_board, name), name
    derived = checks.Scene.derived(base_scene, fast_board, (), None)
    plain = checks.Scene(plain_board, rules, ground)
    assert _items(derived) == _items(plain)
    assert derived.reused == len(base_scene._chunks) - 9             # eight tracks and one zone were edited
    assert derived.outline.equals_exact(plain.outline, 0) and len(derived.keepouts) == len(plain.keepouts)
    for change in cand["objects_changed"]:
        if change["kind"] == "track":
            t = next(t for t in plain_board.tracks if t.uuid == change["id"])
            core = LineString(geom.track_points(t))
            assert checks.track_checks(derived, t.net, t.layer, t.uuid, core, t.width) == checks.track_checks(
                plain, t.net, t.layer, t.uuid, core, t.width)
    # 5. The solve on shared profiles and a pool is the sequential solve on its own profiles.
    region = editor.region("r0000", NET)
    skip = lambda item: item.kind == "zone_fill" and item.net in set(ground)
    sequential = impedance.solve(editor.board("r0000"), base_scene, region, NET, LAYER, 50.0, None, skip,
                                 zones="refill")
    results = json.loads(json.dumps(cand["results"]))
    results.pop("candidate_readback")
    for seg in results["segments"]:
        for key in ("final_checks_on_candidate", "line_candidate", "candidate_matches_prediction"):
            seg.pop(key, None)
    assert json.loads(json.dumps(sequential)) == results
