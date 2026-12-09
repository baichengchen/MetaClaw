"""Fast assistant turn: one KiCad pass per plan, per-revision precompute, and work that is no longer repeated.

KiCad is replaced by ``FakeKicad`` where only the number, kind and timing of
kicad-cli launches matter (it stands in for ``checks._run_cli``, the one place
every kicad-cli process starts). Equalities between the fast paths and the
plain ones (pool against sequential solve, memoized against plain placement,
derived against fresh scene, forked against parsed document) are checked on
the synthetic boards; the real board is in ``test_edit_real_board``.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time

import pytest

pytest.importorskip("numpy", reason="Board edit engine requires numpy")
pytest.importorskip("shapely", reason="Board edit engine requires shapely")

import numpy as np

from metaclaw_board import assistant_tools as A, checks, coplanar, edit, editing, impedance, placement, region as R
from metaclaw_board import sexpr
from metaclaw_board.board import Board
from metaclaw_board.prewarm import Flights
from metaclaw_board.service import BoardService, RequestError

from . import cpw_boards as CB, edit_boards as EB

RF = {"kind": "net", "id": "RF", "layer": "F.Cu"}
WIDTH = {"operation": "set_track_width", "arguments": {"net": "RF", "layer": "F.Cu", "width_mm": 0.5}}


class FakeKicad:
    """Stands in for ``checks._run_cli``: writes the DRC report or SVG a real run would, and records the launch."""

    def __init__(self, version="fake-1", delay=0.0, alter=None, violations=()):
        self.version, self.delay, self.alter, self.violations = version, delay, alter, list(violations)
        self.calls, self.lock = [], threading.Lock()

    def __call__(self, command, timeout, scratch=None):
        start = time.perf_counter()
        board = Path(command[-1])
        text = board.read_bytes()
        kind = "drc" if command[1:3] == ["pcb", "drc"] else "svg"
        if self.delay:
            time.sleep(self.delay)
        target = Path(command[command.index("-o") + 1])
        if kind == "drc":
            target.write_text(json.dumps({"kicad_version": self.version, "violations": self.violations,
                                          "unconnected_items": []}), encoding="utf-8")
            if "--save-board" in command and self.alter:
                board.write_bytes(self.alter(text))
        else:
            target.write_text("<svg></svg>", encoding="utf-8")
        end = time.perf_counter()
        with self.lock:
            self.calls.append({"kind": kind, "refill": "--refill-zones" in command, "start": start, "end": end,
                               "thread": threading.current_thread().name, "text": text})
        return 0, "", "", end - start

    def drc(self, since=0):
        with self.lock:
            return [c for c in self.calls[since:] if c["kind"] == "drc"]

    def mark(self):
        with self.lock:
            return len(self.calls)


def quiet(editor, limit=30.0):
    """Wait until the editor's background precompute has nothing queued or running."""
    end = time.monotonic() + limit
    while editor._flights.busy():
        assert time.monotonic() < end, "background precompute did not finish"
        time.sleep(0.01)


def opened(tmp_path, monkeypatch, fake=None, raw=None, wait=True):
    """(call, editor, fake): a service with ``fake`` as its kicad-cli (None: no kicad-cli) and one uploaded board."""
    if fake is not None:
        monkeypatch.setattr(checks, "_run_cli", fake)
    svc = BoardService(tmp_path / "data", kicad_cli=sys.executable if fake is not None else False)
    up = svc.dispatch("POST", "/api/board/boards", raw or EB.board_text().encode("utf-8"),
                      "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/"

    def call(op, body=None):
        return svc.dispatch("POST", route + op, json.dumps(body or {}).encode(), "application/json")
    editor = svc.app(up["id"]).editor
    call.svc, call.id = svc, up["id"]
    if wait:
        quiet(editor)
    return call, editor, fake


# ---- the single-flight memo -----------------------------------------------------------

def test_flights_compute_once_and_share_the_running_flight():
    flights = Flights(size=2)
    made, gate = [], threading.Event()

    def make():
        made.append(threading.current_thread().name)
        gate.wait(5)
        return len(made)
    results = []
    threads = [threading.Thread(target=lambda: results.append(flights.fetch(("k", 1), make))) for _ in range(2)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 5
    while flights.state(("k", 1)) != "running" and time.monotonic() < deadline:
        time.sleep(0.005)
    assert flights.state(("k", 1)) == "running"
    time.sleep(0.05)
    gate.set()
    for thread in threads:
        thread.join(5)
    assert len(made) == 1 and sorted(r[1] for r in results) == ["computed", "waited"]
    assert [r[0] for r in results] == [1, 1] and flights.state(("k", 1)) == "ready"
    assert flights.fetch(("k", 1), make)[:2] == (1, "ready") and len(made) == 1
    # Least recently used per kind (the first element of the key); another kind does not evict.
    for n in (2, 3):
        flights.get(("k", n), lambda n=n: n)
    flights.get(("other", 1), lambda: "x")
    assert flights.state(("k", 1)) == "absent" and flights.state(("k", 3)) == "ready"
    assert flights.state_of("k") == "ready" and flights.state_of("none") == "absent"
    flights.forget(("k", 3))
    assert flights.state(("k", 3)) == "absent" and flights.peek(("k", 2)) == 2
    flights.close()


def test_flights_exception_reaches_every_waiter_and_is_not_cached():
    flights = Flights()
    gate, attempts = threading.Event(), []

    def fail():
        attempts.append(1)
        gate.wait(5)
        raise ValueError("no")
    errors = []

    def wait():
        try:
            flights.get(("k",), fail)
        except ValueError as exc:
            errors.append(exc)
    threads = [threading.Thread(target=wait) for _ in range(3)]
    for thread in threads:
        thread.start()
    time.sleep(0.05)
    gate.set()
    for thread in threads:
        thread.join(5)
    assert len(errors) == 3 and len(attempts) == 1 and len({id(e) for e in errors}) == 1
    assert flights.state(("k",)) == "absent"
    assert flights.get(("k",), lambda: "recovered") == "recovered"       # computed again, not the cached error
    flights.close()


def test_flights_background_start_and_takeover():
    flights = Flights(workers=1)
    gate, order = threading.Event(), []
    flights.start(("slow",), lambda: (gate.wait(5), order.append("slow"))[1])
    flights.start(("queued",), lambda: order.append("background") or "background")
    flights.start(("queued",), lambda: order.append("twice") or "twice")       # already queued: no second copy
    assert flights.state(("queued",)) == "running" and flights.busy()
    # The one worker is busy: the caller computes the queued value itself instead of waiting behind it.
    value, how, _ = flights.fetch(("queued",), lambda: order.append("caller") or "caller")
    assert (value, how) == ("caller", "computed")
    gate.set()
    deadline = time.monotonic() + 5
    while flights.busy() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert order == ["caller", "slow"] and flights.peek(("queued",)) == "caller"
    flights.close()
    flights.start(("late",), lambda: 1)
    assert flights.state(("late",)) == "absent"                               # closed: nothing starts


# ---- one KiCad pass per plan -------------------------------------------------------------

def test_refill_plan_with_a_ready_baseline_runs_kicad_once(tmp_path, monkeypatch):
    call, editor, fake = opened(tmp_path, monkeypatch, FakeKicad())
    assert [c["refill"] for c in fake.drc()] == [False]                    # the baseline, at open
    assert fake.drc()[0]["thread"].startswith("board-prewarm")
    assert editor.prewarm_state()["items"] == {"drc": "ready", "silk": "ready", "board": "ready",
                                               "scene": "ready", "document": "ready"}
    mark = fake.mark()
    plan = call("edit-plan", {**WIDTH, "arguments": {**WIDTH["arguments"], "zones": "refill"}})
    cand, timing = plan["candidate"], plan["timing"]
    runs = fake.drc(mark)
    assert [c["refill"] for c in runs] == [True] and len(fake.calls) == mark + 1      # one process, no other
    assert cand["zones"]["identical_to_kicad_save"] is True
    drc = cand["kicad_drc"]
    assert drc["run"] and drc["passed"] and drc["kicad_version"] == "fake-1"
    assert "--refill-zones" in drc["command"] and "--save-board" in drc["command"]
    assert timing["kicad"] == [{"purpose": "refill_save_drc", "seconds": timing["kicad"][0]["seconds"]}]
    assert timing["baseline_drc"]["source"] == "prewarmed" and timing["baseline_drc"]["waited_seconds"] == 0.0
    assert editor.candidates[cand["id"]]["drc_source"] == "plan_refill_run"
    # check_candidate and edit-check answer from the plan's verdict: no process.
    mark = fake.mark()
    check = call("edit-check", {"candidate": cand["id"]})
    assert check == {"ok": True, "candidate": cand["id"], "kicad_drc": drc, "cached": True,
                     "source": "plan_refill_run"}
    tool = call("assistant-call", {"tool": "check_candidate", "arguments": {"candidate": cand["id"]}})
    assert "(from the plan's KiCad pass)" in tool["summary"] and tool["result"]["cached"] is True
    assert tool["timing"] == {"schema": editing.TIMING_SCHEMA, "total_seconds": 0.0, "phases": [], "kicad": [],
                              "baseline_drc": None, "caches": {}}
    assert fake.mark() == mark
    # Accept needs no DRC of its own; the new head's baseline then starts in the background.
    accepted = call("edit-accept", {"candidate": cand["id"]})
    assert accepted["head"] == "r0001" and accepted["revision"]["kicad_drc"] == drc
    quiet(editor)
    after = fake.drc(mark)
    assert [c["refill"] for c in after] == [False] and after[0]["thread"].startswith("board-prewarm")
    assert after[0]["text"] == editor.text("r0001").encode("utf-8")
    assert not any(c["thread"] == threading.current_thread().name for c in fake.calls[mark:])
    call.svc.close()


def test_fixed_zones_plan_runs_one_drc_on_the_candidate_text(tmp_path, monkeypatch):
    violation = {"type": "clearance", "severity": "error", "description": "old", "items": [
        {"uuid": "u-1", "pos": {"x": 1.0, "y": 2.0}, "description": "pad"}]}
    call, editor, fake = opened(tmp_path, monkeypatch, FakeKicad(violations=[violation]))
    mark = fake.mark()
    plan = call("edit-plan", WIDTH)
    cand, timing = plan["candidate"], plan["timing"]
    runs = fake.drc(mark)
    assert [c["refill"] for c in runs] == [False] and len(fake.calls) == mark + 1
    assert runs[0]["text"] == editor.candidates[cand["id"]]["text"].encode("utf-8")
    assert runs[0]["thread"].startswith("board-plan")                    # beside the geometry and the checks
    assert cand["zones"] == {"mode": "fixed", "zones_changed": []}
    assert timing["kicad"][0]["purpose"] == "candidate_drc" and len(timing["kicad"]) == 1
    assert editor.candidates[cand["id"]]["drc_source"] == "plan_drc_run"
    # The verdict is today's comparison of the two reports.
    expected = checks.compare_drc(editor.base_drc("r0000")["report"], {
        "kicad_version": "fake-1", "violations": [violation], "unconnected_items": []},
        editor.candidates[cand["id"]]["edited"])
    assert {k: cand["kicad_drc"][k] for k in expected} == expected
    assert (cand["kicad_drc"]["base_count"], cand["kicad_drc"]["new_count"], cand["kicad_drc"]["passed"]) == (1, 0, True)
    assert "--refill-zones" not in cand["kicad_drc"]["command"]
    assert [p["phase"] for p in timing["phases"]] == list(editing.PHASES)
    assert timing["schema"] == editing.TIMING_SCHEMA and timing["total_seconds"] >= 0
    assert timing["caches"] == {"board": "ready", "document": "ready", "scene": "ready", "silk": "not_needed",
                                "region": "not_needed", "profiles": "not_needed"}
    call.svc.close()


def test_plan_directly_after_open_overlaps_the_baseline_with_its_own_pass(tmp_path, monkeypatch):
    call, editor, fake = opened(tmp_path, monkeypatch, FakeKicad(delay=0.4), wait=False)
    plan = call("edit-plan", {**WIDTH, "arguments": {**WIDTH["arguments"], "zones": "refill"}})
    runs = fake.drc()
    assert sorted(c["refill"] for c in runs) == [False, True]              # the baseline and the plan's pass
    base, own = sorted(runs, key=lambda c: c["refill"])
    assert max(base["start"], own["start"]) < min(base["end"], own["end"])    # side by side, not one after the other
    timing = plan["timing"]
    assert timing["baseline_drc"]["source"] in ("waited", "computed_in_plan")
    assert sorted(k["purpose"] for k in timing["kicad"] if k["purpose"].endswith("drc")) == [
        "baseline_drc", "refill_save_drc"]
    assert plan["candidate"]["kicad_drc"]["passed"] is True
    quiet(editor)
    assert len(fake.drc()) == 2                                             # no second baseline afterwards
    call.svc.close()


def test_a_kicad_save_that_differs_from_the_candidate_gets_its_own_drc(tmp_path, monkeypatch):
    # KiCad's save differs outside the zones, so its report is not a report on the candidate bytes.
    fake = FakeKicad(alter=lambda raw: raw.replace(b'(generator "metaclaw-test")', b'(generator "pcbnew")'))
    call, editor, _ = opened(tmp_path, monkeypatch, fake)
    mark = fake.mark()
    plan = call("edit-plan", {**WIDTH, "arguments": {**WIDTH["arguments"], "zones": "refill"}})
    cand = plan["candidate"]
    assert cand["zones"]["identical_to_kicad_save"] is False
    runs = fake.drc(mark)
    assert [c["refill"] for c in runs] == [True, False]
    assert runs[1]["text"] == editor.candidates[cand["id"]]["text"].encode("utf-8")
    assert [k["purpose"] for k in plan["timing"]["kicad"]] == ["refill_save_drc", "candidate_drc"]
    assert editor.candidates[cand["id"]]["drc_source"] == "plan_drc_run"
    assert "--refill-zones" not in cand["kicad_drc"]["command"] and cand["kicad_drc"]["passed"]
    call.svc.close()


def test_baseline_from_another_kicad_version_is_computed_again(tmp_path, monkeypatch):
    call, editor, fake = opened(tmp_path, monkeypatch, FakeKicad(version="fake-1"))
    assert editor.base_drc("r0000")["kicad_version"] == "fake-1"
    fake.version = "fake-2"                                                  # KiCad was replaced meanwhile
    mark = fake.mark()
    plan = call("edit-plan", WIDTH)
    runs = fake.drc(mark)
    assert len(runs) == 2 and sum(c["text"] == editor.text("r0000").encode("utf-8") for c in runs) == 1
    assert plan["candidate"]["kicad_drc"]["kicad_version"] == "fake-2"
    assert editor.base_drc("r0000")["kicad_version"] == "fake-2"
    assert plan["timing"]["baseline_drc"]["source"] == "computed_in_plan"
    mark = fake.mark()
    call("edit-plan", WIDTH)
    assert len(fake.drc(mark)) == 1                                          # the new baseline is kept
    call.svc.close()


def test_a_failed_drc_leaves_the_verdict_open_for_check(tmp_path, monkeypatch):
    call, editor, fake = opened(tmp_path, monkeypatch, FakeKicad())
    real = checks.run_drc

    def broken(cli, text, scratch, refill=False, timeout=110):
        raise RuntimeError("kicad-cli pcb drc failed with exit code 3: boom")
    monkeypatch.setattr(checks, "run_drc", broken)
    plan = call("assistant-call", {"tool": "plan_track_width", "arguments": {"width_mm": 0.5, "zones": "fixed"},
                                   "selection": RF})
    assert plan["status"] == "ok" and plan["result"]["kicad_drc"] is None and plan["candidate"]["kicad_drc_passed"] is None
    assert "KiCad DRC not run: kicad-cli pcb drc failed" in plan["summary"] and "check_candidate" in plan["summary"]
    assert plan["summary_stands_alone"] is False
    with pytest.raises(RuntimeError):
        call("edit-check", {"candidate": plan["candidate"]["id"]})
    with pytest.raises(RuntimeError):                                        # accept still needs the verdict
        call("edit-accept", {"candidate": plan["candidate"]["id"]})
    monkeypatch.setattr(checks, "run_drc", real)
    check = call("edit-check", {"candidate": plan["candidate"]["id"]})
    assert check["cached"] is False and check["source"] == "check_run" and check["kicad_drc"]["passed"]
    assert call("edit-check", {"candidate": plan["candidate"]["id"]})["cached"] is True
    call.svc.close()


def test_plan_without_kicad_cli_runs_nothing_and_says_so(tmp_path, monkeypatch):
    launches = []
    monkeypatch.setattr(checks, "_run_cli", lambda *a, **k: launches.append(a) or (1, "", "", 0.0))
    call, editor, _ = opened(tmp_path, monkeypatch)
    plan = call("edit-plan", WIDTH)
    assert plan["candidate"]["kicad_drc"] is None and plan["timing"]["kicad"] == []
    assert plan["timing"]["baseline_drc"] is None and plan["timing"]["caches"]["silk"] == "not_needed"
    assert editor.prewarm_state()["items"]["drc"] == "absent" and not launches
    with pytest.raises(RequestError) as refused:
        call("edit-check", {"candidate": plan["candidate"]["id"]})
    assert refused.value.status == 409


# ---- precompute per revision ---------------------------------------------------------------

def test_prewarm_after_open_accept_restore_undo_and_tool_request(tmp_path, monkeypatch):
    call, editor, fake = opened(tmp_path, monkeypatch, FakeKicad())
    head = lambda: fake.drc()[-1]["text"]
    state = lambda rev: editor.prewarm_state(rev)["items"]
    assert state("r0000")["drc"] == "ready" and len(fake.drc()) == 1
    plan = call("edit-plan", WIDTH)["candidate"]
    call("edit-accept", {"candidate": plan["id"]})
    quiet(editor)
    assert set(state("r0001").values()) == {"ready"} and head() == editor.text("r0001").encode("utf-8")
    drc_runs = len(fake.drc())
    assert call("revision-undo")["head"] == "r0000"
    assert call("revision-restore", {"revision": "r0001"})["head"] == "r0001"
    quiet(editor)
    assert len(fake.drc()) == drc_runs                                      # both revisions were ready already
    # The tool request of a turn precomputes what a plan on the selected net needs.
    assert editor._flights.state_of("profiles", "r0001") == "absent"
    tools = call("assistant-tools", {"selection": RF})
    assert tools["context"]["selection"]["net"] == "RF"
    quiet(editor)
    assert editor._flights.state_of("region", "r0001", "RF") == "ready"
    assert editor._flights.state_of("profiles", "r0001") == "ready"
    mark = fake.mark()
    out = call("assistant-call", {"tool": "plan_impedance_target", "arguments": {"target_ohm": 60, "zones": "fixed"},
                                  "selection": RF})
    assert out["timing"]["caches"]["region"] == "ready" and out["timing"]["caches"]["profiles"] == "ready"
    assert out["timing"]["baseline_drc"]["source"] == "prewarmed" and len(fake.drc(mark)) == 1
    # The route for the page and for tests.
    reply = call("edit-prewarm", {"selection": RF})
    assert reply["ok"] and reply["revision"] == "r0001" and reply["state"]["items"]["drc"] == "ready"
    assert call("edit-prewarm")["state"]["revision"] == "r0001"
    with pytest.raises(RequestError):
        call("edit-prewarm", {"other": 1})
    caps = call.svc.dispatch("GET", "/api/board/capabilities", b"", "")
    assert "edit-prewarm" in caps["edits"]["routes"] and caps["edits"]["prewarm"] is True
    assert caps["edits"]["plan_produces_drc"] is True
    call.svc.close()


def test_cached_values_follow_the_revision(tmp_path, monkeypatch):
    call, editor, _ = opened(tmp_path, monkeypatch)
    base = editor.document("r0000")
    assert base.frozen and base.text() == editor.text("r0000") and editor.document("r0000") is base
    assert editor.board("r0000").root is base.root                          # one parse serves both
    with pytest.raises(edit.EditError):
        edit.set_track_width(base, "RF", "F.Cu", 0.5)
    plan = call("edit-plan", WIDTH)["candidate"]
    assert editor.document("r0000").text() == editor.text("r0000")          # the plan edited a fork
    assert {t.width for t in editor.board("r0000").tracks if t.net == "RF"} == {0.3}
    call("edit-accept", {"candidate": plan["id"], "waive_kicad_drc": True})
    assert {t.width for t in editor.board("r0001").tracks if t.net == "RF"} == {0.5}
    assert editor.document("r0001").text() == editor.candidates[plan["id"]]["text"]
    rules, ground = checks.design_rules(editor.store.original), ["GND"]
    assert editor.scene("r0001", rules, ground) is not editor.scene("r0000", rules, ground)
    assert editor.region("r0001", "RF") is editor.region("r0001", "RF")
    # The selection route describes head by default (RT-017) or the explicit revision requested.
    opened_board = call("selection", {"net": "RF", "revision": "r0000"})
    assert opened_board["revision"] == "r0000" and opened_board["widths"] == [0.3] and opened_board["tracks"] == 2
    default_head = call("selection", {"net": "RF"})
    assert default_head["revision"] == "r0001" and default_head["widths"] == [0.5] and default_head["length_mm"] == 52.0
    head = call("selection", {"net": "RF", "revision": "r0001"})
    assert head["revision"] == "r0001" and head["widths"] == [0.5] and head["length_mm"] == 52.0
    assert {s["width"] for s in head["segments"]} == {0.5} and head["lines"][0]["z0"] < opened_board["lines"][0]["z0"]
    same = call("selection", {"net": "RF", "revision": "r0000"})
    assert {k: v for k, v in same.items()} == opened_board
    for bad, status in (("r0009", 404), ("head", 400), (7, 400)):
        with pytest.raises(RequestError) as refused:
            call("selection", {"net": "RF", "revision": bad})
        assert refused.value.status == status
    call.svc.close()


def test_close_ends_a_running_kicad_child_and_leaves_no_run_folder(tmp_path, monkeypatch):
    real = checks._run_cli
    started = threading.Event()

    def sleeper(command, timeout, scratch=None):
        started.set()
        return real([sys.executable, "-c", "import time; time.sleep(60)"], timeout, scratch)
    monkeypatch.setattr(checks, "_run_cli", sleeper)
    call, editor, _ = opened(tmp_path, monkeypatch, fake=sleeper, wait=False)
    assert started.wait(10)
    deadline = time.monotonic() + 5
    while not checks._LIVE and time.monotonic() < deadline:
        time.sleep(0.01)
    scratch = call.svc.scratch
    assert any(p.name.startswith(("drc-", "silk-")) for p in scratch.iterdir())
    begun = time.perf_counter()
    call.svc.close()
    assert time.perf_counter() - begun < 0.5                                # the host waits 250 ms after stdin ends
    deadline = time.monotonic() + 5
    while (checks._LIVE or any(p.name.startswith(("drc-", "silk-")) for p in scratch.iterdir())) \
            and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not checks._LIVE and not [p.name for p in scratch.iterdir() if p.name.startswith(("drc-", "silk-"))]
    assert editor.prewarm_state()["items"]["drc"] == "absent"               # the failed run is not kept


def test_leftover_run_folders_are_swept_when_old(tmp_path):
    scratch = tmp_path / "data" / "tmp"
    scratch.mkdir(parents=True)
    import os
    old, new, other = scratch / "drc-old", scratch / "silk-new", scratch / "plan-old"
    for folder in (old, new, other):
        folder.mkdir()
        (folder / "board.kicad_pcb").write_text("x", encoding="utf-8")
    stamp = time.time() - 3600
    for folder in (old, other):
        os.utime(folder, (stamp, stamp))
    BoardService(tmp_path / "data", kicad_cli=False)
    assert not old.exists() and new.exists() and other.exists()


# ---- same values, computed once -----------------------------------------------------------

def _scene(tmp_path, text, name="b.kicad_pcb"):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    board = Board(path)
    return board, checks.Scene(board, checks.design_rules(path), ["GND"])


def test_solve_on_a_pool_equals_the_sequential_solve(tmp_path):
    pool = ThreadPoolExecutor(4)
    try:
        for index, (text, zones) in enumerate((
                (EB.board_text(), "fixed"), (CB.board_text(), "refill"),
                (CB.board_text(gap_top=0.6, gap_bottom=0.6), "refill"),
                (CB.board_text(vias=((20, 19.2), (40, 20.8))), "refill"))):
            board, scene = _scene(tmp_path, text, f"b{index}.kicad_pcb")
            region = R.extract(board, "RF")
            tracks = [t for t in board.tracks if t.net == "RF" and t.layer == "F.Cu"]
            plain = impedance.solve(board, scene, region, "RF", "F.Cu", 50.0, zones=zones)
            shared = impedance.segment_profiles(scene, region, "F.Cu", tracks)
            seen = []
            fast = impedance.solve(board, scene, region, "RF", "F.Cu", 50.0, zones=zones, profiles=shared,
                                   pool=pool, on_widths=seen.append)
            again = impedance.solve(board, scene, region, "RF", "F.Cu", 50.0, zones=zones, profiles=shared,
                                    pool=pool)                           # the shared profiles' memo is warm now
            assert json.dumps(plain, sort_keys=True) == json.dumps(fast, sort_keys=True) == json.dumps(
                again, sort_keys=True)
            assert seen == [[(s["segment"], s["old_width_mm"], s["new_width_mm"]) for s in plain["segments"]]]
    finally:
        pool.shutdown()


def test_rays_cast_in_parts_equal_the_single_cast(tmp_path, monkeypatch):
    board, scene = _scene(tmp_path, CB.board_text(vias=((20, 19.2), (40, 20.8))))
    region = R.extract(board, "RF")
    track = next(t for t in board.tracks if t.net == "RF")
    monkeypatch.setattr(coplanar, "RAY_THREADS", None)
    one = coplanar.measure(scene, region, "F.Cu", track)
    wide_one = one.gaps(0.6, "refill")
    monkeypatch.setattr(coplanar, "RAY_THREADS", 8)
    parts = coplanar.measure(scene, region, "F.Cu", track)
    wide_parts = parts.gaps(0.6, "refill")
    assert one.samples >= 4 * coplanar.RAY_PART_MIN                        # the set really is split
    for side in coplanar.SIDES:
        assert np.array_equal(one.fixed[side], parts.fixed[side]) and np.array_equal(wide_one[side], wide_parts[side])
        for (rule_a, a), (rule_b, b) in zip(one.zones[side], parts.zones[side]):
            assert rule_a == rule_b and np.array_equal(a, b)
    # Without the ray box the same rays give the same gaps on this board (to rounding; see the README).
    monkeypatch.setattr(coplanar, "RAY_BOX_MM", None)
    unclipped = coplanar.measure(scene, region, "F.Cu", track).gaps(0.6, "refill")
    for side in coplanar.SIDES:
        assert np.array_equal(np.isfinite(unclipped[side]), np.isfinite(wide_parts[side]))
        finite = np.isfinite(unclipped[side])
        assert np.allclose(unclipped[side][finite], wide_parts[side][finite], rtol=0, atol=1e-9)


def test_hole_checks_are_measure_then_rows_and_placement_memo_changes_nothing(tmp_path):
    board, scene = _scene(tmp_path, EB.board_text())
    spec = edit.hole_spec(plated=True, net="GND")
    extra = [{"x": 12.0, "y": 30.0, "spec": spec, "id": "edge-1", "label": "new hole on edge 1"}]
    for x, y in ((10.0, 30.0), (30.0, 12.0), (48.0, 26.0), (5.0, 20.0)):
        for policy, fills in (("bond", False), ("clear", True)):
            measure = checks.hole_measure(scene, x, y, spec, policy, fills)
            for others in ((), extra):
                whole = checks.hole_checks(scene, x, y, spec, policy, skip_ground_fills=fills, extra=others)
                assert whole == checks.hole_rows(measure, others)
            assert checks.hole_rows(measure, extra) != checks.hole_rows(measure, ())      # the memo is not changed
            assert checks.hole_rows(measure, ()) == checks.hole_checks(scene, x, y, spec, policy,
                                                                      skip_ground_fills=fills)
    for options in ({}, {"inset_search_mm": 6.0}, {"edges": [1, 2, 5], "step_mm": 0.5}):
        memo = placement.place(scene, spec, "bond", "fixed", **options)
        plain = placement.place(scene, spec, "bond", "fixed", memo=False, **options)
        assert json.dumps(memo, sort_keys=True) == json.dumps(plain, sort_keys=True)
    assert placement.place(scene, spec, "bond", "fixed")["placed"] == 6


def _items(scene):
    rows = []
    groups = [("copper:" + layer, items) for layer, items in scene.copper.items()]
    groups += [("holes", scene.holes), ("components", scene.components)]
    groups += [("mask:" + side, items) for side, items in scene.masks.items()]
    for name, items in groups:
        for item in items:
            rows.append((name, item.kind, item.id, item.label, item.net, item.layer, item.radius, item.local,
                         item.plated, item.core.wkb_hex))
    return rows


def test_derived_scene_and_board_equal_fresh_ones(tmp_path):
    text = EB.board_text()
    base_doc = edit.Document(text).freeze(text)
    base_board = Board.from_tree(tmp_path / "b.kicad_pcb", base_doc.root, base_doc.tail)
    base_scene = checks.Scene(base_board, checks.design_rules(tmp_path / "b.kicad_pcb"), ["GND"])
    doc = base_doc.fork()
    edit.set_track_width(doc, "RF", "F.Cu", 0.5, [EB.RF_SEG2])
    spec = edit.hole_spec()
    hole = edit.add_mounting_hole(doc, 30.0, 12.0, spec)
    zone = doc.find_top(EB.GND_ZONE)
    smaller = sexpr.parse(sexpr.dumps(zone).lstrip().replace("(xy 0.5 8.207107)", "(xy 0.6 8.3)"))[0]
    assert sexpr.dumps(smaller) != sexpr.dumps(zone).lstrip()
    doc.replace(EB.GND_ZONE, smaller)
    assert base_doc.text() == text                                            # copy on write
    fresh_board = Board(tmp_path / "b.kicad_pcb", text=doc.text())
    board = Board.from_tree(tmp_path / "b.kicad_pcb", doc.root, doc.tail, base_board)
    for name in ("tracks", "vias", "footprints", "fills", "edges", "unfilled_zones", "copper_layers", "version"):
        assert getattr(board, name) == getattr(fresh_board, name), name
    derived = checks.Scene.derived(base_scene, board, (), None)
    fresh = checks.Scene(fresh_board, base_scene.rules, ["GND"])
    plain = checks.Scene(board, base_scene.rules, ["GND"])
    assert _items(derived) == _items(fresh) == _items(plain)
    top_level = len([c for c in doc.root.items[1:] if isinstance(c, sexpr.Node)
                     and c.head in ("segment", "arc", "via", "footprint", "zone", "gr_text", "gr_poly")])
    assert derived.reused == top_level - 3 and plain.reused == 0             # all but the three edited items
    assert fresh.keepouts == derived.keepouts and derived.outline.equals_exact(fresh.outline, 0)
    assert json.dumps({k: {x: str(y) for x, y in v.items()} for k, v in derived.zone_settings.items()},
                      sort_keys=True) == json.dumps(
        {k: {x: str(y) for x, y in v.items()} for k, v in fresh.zone_settings.items()}, sort_keys=True)
    track = next(t for t in board.tracks if t.uuid == EB.RF_SEG2)
    from shapely.geometry import LineString
    core = LineString([track.start, track.end])
    assert checks.track_checks(derived, "RF", "F.Cu", track.uuid, core, track.width) == checks.track_checks(
        fresh, "RF", "F.Cu", track.uuid, core, track.width)
    x, y = hole["after"]["position_mm"]
    own = {hole["id"]}
    skip = lambda item: item.id in own
    assert checks.hole_checks(derived, x, y, spec, "clear", skip=skip) == checks.hole_checks(
        fresh, x, y, spec, "clear", skip=skip)
    # A board parsed on its own shares no node: nothing is reused and the scene is still the same.
    unshared = checks.Scene.derived(base_scene, fresh_board, (), None)
    assert unshared.reused == 0 and _items(unshared) == _items(fresh)
    # An id named as changed is collected again even when its node is shared.
    named = checks.Scene.derived(base_scene, base_board, {EB.RF_SEG1}, None)
    assert named.reused == len(base_scene._chunks) - 1 and _items(named) == _items(base_scene)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_forked_document_and_zone_texts_match_the_parsed_file(newline):
    text = EB.board_text(newline)
    doc = edit.Document(text)
    spans = sexpr.top_level_spans(text)
    nodes = doc.top()
    assert [n.head for n in nodes] == [head for head, _, _ in spans]
    assert all(sexpr.dumps(n).lstrip() == text[a:b] for n, (_, a, b) in zip(nodes, spans))
    version, zones = edit.zones_from_text(text)
    assert version == doc.root.find("version").vals() and list(zones) == [EB.GND_ZONE]
    assert zones[EB.GND_ZONE] == sexpr.dumps(doc.find_top(EB.GND_ZONE)).lstrip()
    frozen = edit.Document(text).freeze(text)
    assert frozen.text() == text and edit.Document(text).freeze().text() == text
    fork, direct = frozen.fork(), edit.Document(text)
    table = edit.tracks(fork)
    for target in (fork, direct):
        changes = [edit.set_track_width(target, "RF", "F.Cu", width, [seg], table if target is fork else None)
                   for seg, width in ((EB.RF_SEG1, 0.45), (EB.RF_SEG2, 0.6), (EB.RF_SEG1, 0.5))]
        assert [c[0]["before"]["width_mm"] for c in changes] == [0.3, 0.3, 0.45]
    assert fork.text() == direct.text() != text and frozen.text() == text
    # KiCad's refilled zones are spliced from their text; the result is the parsed splice.
    refilled = text.replace("(xy 0.5 8.207107)", "(xy 0.6 8.3)")
    assert refilled != text
    assert edit.splice_zones(fork, edit.zones_from_text(refilled)[1]) == [EB.GND_ZONE]
    assert edit.splice_zones(direct, edit.Document(refilled)) == [EB.GND_ZONE]
    assert fork.text() == direct.text() and frozen.text() == text
    assert edit.splice_zones(fork, edit.zones_from_text(refilled)[1]) == []
    known = edit.references(fork)
    first = edit.add_mounting_hole(fork, 10, 30, edit.hole_spec(), edit.next_reference(fork, known=known),
                                   known=known)
    second = edit.add_mounting_hole(fork, 20, 30, edit.hole_spec(), edit.next_reference(fork, known=known),
                                    known=known)
    assert (first["reference"], second["reference"]) == ("H1", "H2") and known == edit.references(fork)
    with pytest.raises(edit.EditError):
        edit.add_mounting_hole(fork, 25, 30, edit.hole_spec(), "H2", known=known)
    with pytest.raises(ValueError):
        sexpr.top_level_spans("(a (b)")


def test_two_plans_of_one_request_differ_only_in_id(tmp_path, monkeypatch):
    call, editor, _ = opened(tmp_path, monkeypatch, FakeKicad())
    body = {"operation": "impedance_target", "arguments": {"net": "RF", "layer": "F.Cu", "target_ohm": 50,
                                                           "zones": "refill"}}
    first, second = call("edit-plan", body)["candidate"], call("edit-plan", body)["candidate"]
    assert first["id"] != second["id"]
    strip = lambda cand: json.dumps({k: v for k, v in cand.items() if k != "id"}, sort_keys=True)
    assert strip(first) == strip(second)
    assert editor.candidates[first["id"]]["text"] == editor.candidates[second["id"]]["text"]
    call.svc.close()


def test_plan_summary_limits_and_capabilities():
    assert A.PLAN_SUMMARY_LIMIT == 2400 and A.SUMMARY_LIMIT == 1200 and A.FEATURES == ("finish",)
    assert editing.PHASES == ("prepare", "solve", "edit", "kicad", "splice", "candidate_geometry", "checks",
                              "drc_compare", "summary")


def test_mounting_hole_is_inserted_among_the_front_side_footprints():
    # KiCad writes front-side footprints first, then back-side ones, each group by UUID. A hole whose
    # UUID is above every front-side footprint still belongs before the back-side group; then KiCad's
    # save equals the candidate and the plan needs no second DRC run.
    text = EB.board_text().replace('(footprint "test:U1" (layer "F.Cu")', '(footprint "test:U1" (layer "B.Cu")')
    assert text != EB.board_text()

    def order(first):
        doc = edit.Document(text)
        ids = [first] + [f"99999999-0000-4000-8000-00000000000{k}" for k in range(8)]
        hole = edit.add_mounting_hole(doc, 30.0, 12.0, edit.hole_spec(), identities=ids)
        assert hole["id"] == first
        return [(edit._layer_of(n), "hole" if edit.node_uuid(n) == first else n.items[1].value)
                for n in doc.top() if n.head == "footprint"]
    j1, j2, r1, u1 = ("F.Cu", "test:J1"), ("F.Cu", "test:J2"), ("F.Cu", "test:R1"), ("B.Cu", "test:U1")
    hole = ("F.Cu", "hole")
    assert order("ffffffff-0000-4000-8000-000000000000") == [j1, j2, r1, hole, u1]   # above every UUID on the board
    assert order("00000000-0000-0000-0000-000000000008") == [j1, j2, hole, r1, u1]   # between J2 (..06) and R1 (..11)
    assert order("00000000-0000-0000-0000-000000000000") == [hole, j1, j2, r1, u1]
    only_back = edit.Document(text.replace('(layer "F.Cu") (uuid', '(layer "B.Cu") (uuid'))
    edit.add_mounting_hole(only_back, 30.0, 12.0, edit.hole_spec())
    sides = [edit._layer_of(n) for n in only_back.top() if n.head == "footprint"]
    assert sides == ["F.Cu", "B.Cu", "B.Cu", "B.Cu", "B.Cu"]                         # the front-side group comes first
