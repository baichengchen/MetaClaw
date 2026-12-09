"""The sentences the board worker writes when it refuses a request, fails or closes, compared as text.

WEB-044 (N2): what the worker sends names "the board service". Each case produces one sentence with the
code that raises it and compares the whole text, so a reworded sentence fails here. The site's wording test
reads service.py and worker.py from source; the three closing sentences are read by nothing else.

Software checks only: no kicad-cli and no solver starts. The two process cases start the worker itself.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading

import pytest

pytest.importorskip("numpy", reason="Board worker tests require numpy")
pytest.importorskip("shapely", reason="Board worker tests require shapely")

from metaclaw_board import checks, editing, settings as S, worker as W
from metaclaw_board.prewarm import Flights
from metaclaw_board.service import BoardService, RequestError

from .test_worker import LAUNCH, PACKAGE

# The retired name, kept out of one literal: the release check searches this package for it.
RETIRED = "Board" + " " + "Studio"
ROUTE = "Unknown board service route"
QUERY = "Board service routes do not accept query strings"
REQUEST_FAILED = "Board service worker request failed"
INITIALIZATION = "Board service initialization failed"
HELP = "Isolated JSON-lines transport for the persistent board service."
CLOSING = "The board service is closing"
CLI_CLOSING = "kicad-cli was not started: the board service is closing"


def envelope(identity, path, query=""):
    return {"id": identity, "method": "GET", "path": path, "query": query, "owner": "desktop:board",
            "content_type": "", "body_b64": ""}


def body(reply):
    return json.loads(base64.b64decode(reply["body_b64"], validate=True))


def run_worker(folder, *arguments):
    """The worker as the host starts it (tests/test_worker.py), run to its end with ``arguments``."""
    return subprocess.run([sys.executable, "-I", "-B", "-c", LAUNCH, str(PACKAGE), *arguments],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=120, cwd=folder,
                          env={**os.environ, "COLUMNS": "200"})


def test_unknown_route_sentence_at_both_places(tmp_path):
    service = BoardService(tmp_path)
    raised_at = set()
    try:
        # Outside /api/board/, then inside it with no such route: two different raise statements.
        for path in ("/api/other/capabilities", "/api/board/no-such-route"):
            with pytest.raises(RequestError) as caught:
                service.dispatch("GET", path, b"", "")
            assert (str(caught.value), caught.value.status, caught.value.kind) == (ROUTE, 404, "ValueError")
            raised_at.add(caught.traceback[-1].lineno)
    finally:
        service.close()
    assert len(raised_at) == 2


def test_worker_query_string_and_failed_request_sentences(tmp_path, monkeypatch):
    worker = W.Worker(tmp_path)
    try:
        reply = worker.handle(envelope(1, "/api/board/capabilities", "a=1"))
        assert (reply["status"], body(reply)) == (400, {"error": QUERY, "kind": "ValueError"})
        reply = worker.handle(envelope(2, "/api/other"))
        assert (reply["status"], body(reply)) == (404, {"error": ROUTE, "kind": "ValueError"})

        def fail(*_):
            raise RuntimeError("raised by the wording test")
        monkeypatch.setattr(worker.service, "dispatch", fail)
        reply = worker.handle(envelope(3, "/api/board/capabilities"))
        assert (reply["status"], body(reply)) == (503, {"error": REQUEST_FAILED, "kind": "WorkerError"})
    finally:
        monkeypatch.undo()
        worker.service.close()


def test_initialization_failure_sentence_from_a_real_process(tmp_path):
    done = run_worker(tmp_path)                                     # no --root: the worker cannot start
    lines = done.stdout.splitlines()
    assert done.returncode == 1 and len(lines) == 1
    assert json.loads(lines[0]) == {"schema": S.SCHEMA, "ready": False, "error": INITIALIZATION}
    assert RETIRED.encode() not in done.stdout + done.stderr


def test_help_text_names_the_board_service(tmp_path):
    done = run_worker(tmp_path, "--help")
    written = " ".join(done.stderr.decode("utf-8", "replace").split())
    assert HELP in written
    assert RETIRED not in written and RETIRED.encode() not in done.stdout
    for line in done.stdout.splitlines():                           # the protocol stream carries JSON only
        json.loads(line)


def test_closing_sentences_after_the_editor_closes(tmp_path):
    editor = editing.Editor(None, tmp_path)
    try:
        editor.close()                                              # the service shutdown of one board's editor
        with pytest.raises(RuntimeError) as background:
            editor._quiet(None)                                     # the step every background chain takes first
        assert str(background.value) == CLOSING
        # The refusal comes before any process start; without it this name raises FileNotFoundError instead.
        with pytest.raises(RuntimeError) as start:
            checks._run_cli([str(tmp_path / "no-such-program")], 1, tmp_path)
        assert str(start.value) == CLI_CLOSING
    finally:
        checks.reopen(tmp_path)


def test_closing_sentence_on_background_work_that_never_started():
    flights = Flights(workers=1)
    started, release = threading.Event(), threading.Event()
    flights.spawn(lambda: (started.set(), release.wait(30)))        # occupies the one background thread
    try:
        assert started.wait(30)
        flights.start(("wording", 1), lambda: "never computed")
        queued = flights._running[("wording", 1)]                   # no caller can wait on unstarted work
        flights.close(0.0)
    finally:
        release.set()
    assert queued.done.is_set() and isinstance(queued.error, RuntimeError)
    assert str(queued.error) == CLOSING
    assert flights.state(("wording", 1)) == "absent"
