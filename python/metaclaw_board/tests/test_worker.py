"""Installed-style JSON-lines Board Studio contract, exercised through real pipes.

These are software/protocol checks on synthetic boards, not native HARP solves.
"""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

import pytest

pytest.importorskip("numpy", reason="Board worker tests require numpy")
pytest.importorskip("shapely", reason="Board worker tests require shapely; managed locks belong to WP9")

PACKAGE = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
LAUNCH = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
          "runpy.run_module('metaclaw_board.worker',run_name='__main__')")
# The same worker with a lowered response bound (settings is imported before the worker runs).
LAUNCH_RESPONSE_LIMIT = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                         "import metaclaw_board.settings as S;S.MAX_RESPONSE_BYTES=int(sys.argv.pop(1));"
                         "runpy.run_module('metaclaw_board.worker',run_name='__main__')")


class PipeWorker:
    def __init__(self, root: Path, response_limit: int | None = None):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.stderr = (root / "test-worker.stderr.log").open("w+b")
        launch = [LAUNCH, str(PACKAGE)] if response_limit is None else [
            LAUNCH_RESPONSE_LIMIT, str(PACKAGE), str(response_limit)]
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", *launch, "--root", str(root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            cwd=root,
        )
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.serial = 0
        self.ready = self.read()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def read(self):
        try:
            line = self.lines.get(timeout=45)
        except queue.Empty:
            self.process.kill()
            self.process.wait(timeout=10)
            self.stderr.seek(0)
            pytest.fail("Board worker timed out: " + self.stderr.read().decode("utf-8", "replace"))
        if line is None:
            self.stderr.seek(0)
            pytest.fail("Board worker exited: " + self.stderr.read().decode("utf-8", "replace"))
        assert line.endswith(b"\n"), "Every protocol message must have a newline"
        return json.loads(line)

    def exchange(self, envelope):
        self.process.stdin.write(json.dumps(envelope, allow_nan=False).encode("utf-8") + b"\n")
        self.process.stdin.flush()
        reply = self.read()
        assert 200 <= reply["status"] <= 599
        assert reply["content_type"] == "application/json; charset=utf-8"
        assert reply["occupied"] is False
        assert isinstance(reply["headers"], dict)
        body = json.loads(base64.b64decode(reply["body_b64"], validate=True))
        return reply, body

    def request(self, method, route, body=None, *, raw=None, content_type=None, status=200):
        self.serial += 1
        if raw is None:
            raw = b"" if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        envelope = {"id": self.serial, "method": method, "path": "/api/board/" + route,
                    "query": "", "owner": "desktop:board", "content_type": content_type or
                    ("application/json" if body is not None else ""),
                    "body_b64": base64.b64encode(raw).decode("ascii")}
        reply, result = self.exchange(envelope)
        assert reply["id"] == self.serial
        assert reply["status"] == status, result
        if status >= 400:
            assert set(result) == {"error", "kind"}
            assert isinstance(result["error"], str) and result["error"]
            assert "traceback" not in json.dumps(result).lower()
        return result

    def upload(self, fixture="fx_line.kicad_pcb"):
        result = self.request("POST", "boards", raw=(FIXTURES / fixture).read_bytes(),
                              content_type="application/octet-stream")
        assert result["ok"] is True
        assert re.fullmatch(r"[0-9a-f]{24}", result["id"])
        assert isinstance(result["board"], dict)
        return result

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
        self.process.stdout.close()
        self.reader.join(timeout=2)
        self.stderr.close()


@pytest.fixture
def worker(tmp_path):
    running = PipeWorker(tmp_path / "board-data")
    try:
        yield running
    finally:
        running.close()


def plan_body(**updates):
    body = {"net": "RF", "band": [1e8, 2e10], "settings": {"device": "cpu"}, "attempt": 0,
            "maximum_wall_seconds": 50000, "maximum_artifact_bytes": 64 << 20}
    body.update(updates)
    return body


def test_ready_handshake_and_capabilities(worker):
    assert worker.ready == {"schema": "metaclaw.board-worker/1", "ready": True,
                            "pid": worker.process.pid}
    caps = worker.request("GET", "capabilities")
    assert caps["schema"] == "metaclaw.board-worker/1"
    assert caps["ready"] is True
    assert caps["uploads"]["content_type"] == "application/octet-stream"
    assert caps["uploads"]["maximum_bytes"] == 32 << 20  # UP-1: the pinned limit, was 8 << 20
    assert caps["uploads"]["deadline_seconds"] == 120
    assert caps["uploads"]["deadline_owner"] == "host"
    assert caps["limits"]["request_timeout_seconds"] == 120
    assert caps["dependencies"] == {"numpy": True, "shapely": True, "scipy": True}


# Blocks SciPy alone (NumPy and Shapely stay importable) before the worker starts.
BLOCK_SCIPY = ("import sys\n"
               "class _NoScipy:\n"
               "    def find_spec(self, name, path=None, target=None):\n"
               "        if name == 'scipy' or name.startswith('scipy.'):\n"
               "            raise ModuleNotFoundError(\"No module named 'scipy'\")\n"
               "sys.meta_path.insert(0, _NoScipy())\n")


def test_missing_scipy_produces_failed_ready_handshake(tmp_path):
    # Regression: SciPy was imported lazily by the GCPW estimate, so a worker without it passed
    # admission and failed later with ImportError on the first segment with ground on both sides.
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", BLOCK_SCIPY + LAUNCH, str(PACKAGE), "--root", str(tmp_path)],
        input=b"", stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, cwd=tmp_path)
    assert result.returncode != 0
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    ready = json.loads(lines[0])
    assert ready["schema"] == "metaclaw.board-worker/1" and ready["ready"] is False
    assert b"scipy" in result.stderr.lower()          # the reason is logged, not sent


def test_missing_dependencies_produce_failed_ready_handshake(tmp_path):
    # -S removes the managed site-packages, making NumPy unavailable without
    # changing the installed environment or a product source file.
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", LAUNCH, str(PACKAGE), "--root", str(tmp_path)],
        input=b"", stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, cwd=tmp_path)
    assert result.returncode != 0
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    ready = json.loads(lines[0])
    assert ready["schema"] == "metaclaw.board-worker/1" and ready["ready"] is False
    assert ready["error"] and "traceback" not in result.stdout.decode().lower()


def test_store_list_reopen_and_remove_survive_worker_restart(tmp_path):
    root = tmp_path / "board-data"
    first = PipeWorker(root)
    try:
        uploaded = first.upload()
        stored_id = uploaded["id"]
        listed = first.request("GET", "boards")
        row = next(row for row in listed["boards"] if row["id"] == stored_id)
        assert row["size_bytes"] == (FIXTURES / "fx_line.kicad_pcb").stat().st_size
        assert row["name"] and row["created_at"]
        assert first.request("GET", "boards/" + stored_id) == uploaded
        assert (root / "boards" / stored_id / "board.kicad_pcb").read_bytes() == (
            FIXTURES / "fx_line.kicad_pcb").read_bytes()
        assert (root / "boards" / stored_id / "meta.json").is_file()
    finally:
        first.close()
    second = PipeWorker(root)
    try:
        assert second.request("GET", "boards/" + stored_id) == uploaded
        assert second.request("POST", "boards/" + stored_id + "/remove", {}) == {
            "ok": True, "id": stored_id}
        assert second.request("GET", "boards")["boards"] == []
        second.request("GET", "boards/" + stored_id, status=404)
    finally:
        second.close()


def test_viewer_metadata_layers_selection_and_estimate(worker):
    uploaded = worker.upload()
    board, route = uploaded["board"], "boards/" + uploaded["id"]
    assert board["layers"] == [{"name": "F.Cu"}, {"name": "B.Cu"}]
    assert board["bbox"] == [0, 0, 30, 10]
    net = next(row for row in board["nets"] if row["name"] == "RF")
    assert net["refs"] == ["J1", "J2"]
    assert net["widths"] == [0.55]
    assert net["bbox"] == pytest.approx([4.5, 4.725, 25.5, 5.275])
    top = worker.request("POST", route + "/layer", {"name": "F.Cu"})
    assert top["ok"] and top["name"] == "F.Cu"
    assert any(p["net"] == "RF" and p["d"] and p["ref"] is False for p in top["paths"])
    assert worker.request("POST", route + "/layer", {"name": "F.Cu"}) == top
    bottom = worker.request("POST", route + "/layer", {"name": "B.Cu"})
    assert next(p for p in bottom["paths"] if p["net"] == "GND")["ref"] is True
    selected = worker.request("POST", route + "/selection", {"net": "RF"})
    assert selected["ok"] and selected["widths"] == [0.55]
    assert selected["reference_of"]["F.Cu"]["layer"] == "B.Cu"
    line = selected["lines"][0]
    assert line["layer"] == "F.Cu" and line["width"] == 0.55
    assert 40 < line["z0"] < 60
    assert worker.request("POST", route + "/selection", {"net": "RF"}) == selected
    estimated = worker.request("POST", route + "/estimate", {"net": "RF", "n": 11})
    assert estimated["ok"] and estimated["model"] == "analytical-line-estimate"
    assert "ideal" in estimated["description"].lower()
    assert "not a field solve" in estimated["description"].lower()
    assert [p["name"] for p in estimated["ports"]] == ["pin:J1.1", "pin:J2.1"]
    assert all(row["z0"] == line["z0"] for row in estimated["lines"])
    assert len(estimated["freqs"]) == len(estimated["s"]) == 11
    assert estimated["extent"] and estimated["reference_of"]
    assert "# Hz S RI R 50" in estimated["touchstone"]
    assert "analytical" in estimated["touchstone"].lower()
    for route_name, body in (("layer", {"name": "invalid"}), ("selection", {"net": "missing"}),
                             ("selection", {"net": "GND"})):
        worker.request("POST", route + "/" + route_name, body, status=400)


@pytest.mark.parametrize("fixture", ["fx_kicad10.kicad_pcb", "fx_two_pad.kicad_pcb"])
def test_component_and_via_operations_match_board_entries(worker, fixture):
    uploaded = worker.upload(fixture)
    route, board = "boards/" + uploaded["id"], uploaded["board"]
    assert board["components"] and board["vias"]
    for component in board["components"]:
        assert {"id", "reference", "value", "footprint_name", "layer", "position", "rotation",
                "bbox", "outline", "pads", "two_pad_nets"} <= component.keys()
        assert len(component["position"]) == 2
        assert len(component["bbox"]) == 4
        if component["pads"]:
            assert component["outline"]
        # Reads say which revision they describe (the head: the opened board here).
        assert worker.request("POST", route + "/component", {"id": component["id"]}) == {
            "ok": True, "component": component, "revision": "r0000"}
        assert worker.request("POST", route + "/component", {"reference": component["reference"]}) == {
            "ok": True, "component": component, "revision": "r0000"}
        assert all("net" in pad and "position" in pad for pad in component["pads"])
        if len(component["pads"]) == 2:
            assert component["two_pad_nets"] == [pad["net"] for pad in component["pads"]]
    for via in board["vias"]:
        assert {"id", "position", "drill", "pad_size", "layers", "net"} <= via.keys()
        assert worker.request("POST", route + "/via", {"id": via["id"]}) == {"ok": True, "via": via,
                                                                             "revision": "r0000"}
    if fixture == "fx_kicad10.kicad_pcb":
        assert board["vias"][0]["layers"] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        top = worker.request("POST", route + "/layer", {"name": "In1.Cu"})
        assert top["name"] == "In1.Cu" and top["paths"]
    else:
        assert any(len(set(c["two_pad_nets"] or [])) == 2 for c in board["components"])


@pytest.mark.parametrize("others", ["z0", "open", "parts"])
def test_reduce_analytical_result(worker, others):
    uploaded = worker.upload()
    route = "boards/" + uploaded["id"]
    result = worker.request("POST", route + "/estimate", {"net": "RF", "n": 5})
    reduced = worker.request("POST", route + "/reduce", {
        "key": result["key"], "from": 1, "to": 2, "others": others})
    assert reduced["ok"] and reduced["model"] == "analytical-line-estimate"
    assert reduced["freqs"] == result["freqs"]
    assert reduced["s"] == result["s"]
    one = worker.request("POST", route + "/reduce", {
        "key": result["key"], "from": 2, "to": 2, "others": "z0"})
    assert one["s"] == [[[matrix[1][1]]] for matrix in result["s"]]
    worker.request("POST", route + "/reduce", {
        "key": "a-harp-result", "from": 1, "to": 2}, status=404)
    for updates in ({"from": 0}, {"to": 3}, {"others": "short"}):
        worker.request("POST", route + "/reduce", {
            "key": result["key"], "from": 1, "to": 2, **updates}, status=400)


def test_reduce_really_terminates_an_internal_port(worker):
    from .make_fixtures import board, port, seg

    load = '''  (footprint "kit:R" (layer "F.Cu") (at 15 12)
      (fp_text reference "R1" (at 0 0) (layer "F.SilkS"))
      (fp_text value "50R" (at 0 0) (layer "F.Fab"))
      (pad "1" smd rect (at 0 0) (size 1 0.55) (layers "F.Cu") (net 2 "RF"))
      (pad "2" smd rect (at 0 1.5) (size 1 0.55) (layers "F.Cu") (net 1 "GND")))
'''
    raw = board(30, 16, port("J1", 5, 5) + port("J2", 25, 5) + load
                + seg((5, 5), (25, 5)) + seg((15, 5), (15, 12))).encode("utf-8")
    uploaded = worker.request("POST", "boards", raw=raw, content_type="application/octet-stream")
    route = "boards/" + uploaded["id"]
    original = worker.request("POST", route + "/estimate", {"net": "RF", "n": 5})
    assert len(original["ports"]) == 3
    results = {mode: worker.request("POST", route + "/reduce", {
        "key": original["key"], "from": 1, "to": 2, "others": mode})
        for mode in ("z0", "open", "parts")}
    assert results["z0"]["s"] != results["open"]["s"]
    assert results["parts"]["s"] == results["z0"]["s"]


def test_harp_plan_is_deterministic_bounded_and_attempt_specific(worker):
    uploaded = worker.upload()
    route = "boards/" + uploaded["id"] + "/harp-plan"
    body = plan_body()
    first = worker.request("POST", route, body)
    assert first == worker.request("POST", route, body)
    assert first["ok"] and first["request"]["schema"] == "metaclaw.layout-em-request/1"
    native = first["request"]["input"]
    assert native["schema"] == "metahz.layout-em-input/2"
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", first["client_request_id"])
    assert len(json.dumps(first["request"], separators=(",", ":")).encode("utf-8")) <= 4 << 20
    assert native["settings"]["max_cell_mm"] == pytest.approx(native["substrate"]["thickness_mm"] / 6)
    assert native["settings"]["device"] == "cpu"
    assert native["settings"]["max_wall_s"] == 50000
    assert first["cost"]["max_wall_s"] == 50000
    assert first["maximum_artifact_bytes"] == 64 << 20
    assert isinstance(first["admissible"], bool) and isinstance(first["violations"], list)
    second = worker.request("POST", route, plan_body(attempt=1))
    assert second["request"] == first["request"]
    assert second["client_request_id"] != first["client_request_id"]


def test_harp_plan_deterministic_across_restarts(tmp_path):
    root = tmp_path / "board-data"
    first = PipeWorker(root)
    try:
        uploaded = first.upload()
        route = "boards/" + uploaded["id"] + "/harp-plan"
        expected = first.request("POST", route, plan_body())
    finally:
        first.close()
    second = PipeWorker(root)
    try:
        assert second.request("POST", route, plan_body()) == expected
    finally:
        second.close()


def test_harp_plan_host_limits_are_required_and_wall_is_clamped(worker):
    uploaded = worker.upload()
    route = "boards/" + uploaded["id"] + "/harp-plan"
    for name in ("maximum_wall_seconds", "maximum_artifact_bytes"):
        missing = plan_body()
        missing.pop(name)
        worker.request("POST", route, missing, status=400)
    result = worker.request("POST", route, plan_body(
        maximum_wall_seconds=60, settings={"device": "cpu", "max_wall_s": 1000}))
    assert result["request"]["input"]["settings"]["max_wall_s"] == 60
    assert result["cost"]["max_wall_s"] == 60
    if result["cost"]["estimated_wall_s"] > 60:
        assert result["admissible"] is False and result["violations"]
    smaller = worker.request("POST", route, plan_body(
        maximum_wall_seconds=1000, settings={"device": "cpu", "max_wall_s": 30}))
    assert smaller["request"]["input"]["settings"]["max_wall_s"] == 30


def test_harp_refusal_includes_reasons_and_never_falls_back_from_cuda(worker):
    uploaded = worker.upload()
    route = "boards/" + uploaded["id"] + "/harp-plan"
    result = worker.request("POST", route, plan_body(settings={"device": "cuda:0"}))
    assert result["request"]["input"]["settings"]["device"] == "cuda:0"
    assert result["admissible"] is False
    assert any("memory" in reason.lower() for reason in result["violations"])
    # A padless stub is still a supported two-port net; a four-layer imported
    # synthetic board is refused when the selected net changes layers.
    multi = worker.upload("fx_kicad10.kicad_pcb")
    refused = worker.request("POST", "boards/" + multi["id"] + "/harp-plan", plan_body())
    assert refused["admissible"] is False and refused["violations"]


def test_upload_size_content_type_and_malformed_board_refusals(worker):
    worker.request("POST", "boards", raw=b" " * ((32 << 20) + 1),  # UP-1: was (8 << 20) + 1
                   content_type="application/octet-stream", status=413)
    worker.request("POST", "boards", raw=(FIXTURES / "fx_line.kicad_pcb").read_bytes(),
                   content_type="text/html", status=415)
    for raw in (b"not a KiCad board", b"(kicad_pcb (", b"\xff\xfe", b"()"):
        worker.request("POST", "boards", raw=raw, content_type="application/octet-stream", status=400)
    assert worker.request("GET", "boards")["boards"] == []
    assert worker.upload()["ok"]  # Refusals do not poison the persistent stream.


def test_upload_at_exact_eight_mib_limit_is_accepted(worker):
    raw = (FIXTURES / "fx_line.kicad_pcb").read_bytes()
    padded = raw + b" " * ((8 << 20) - len(raw))
    uploaded = worker.request("POST", "boards", raw=padded, content_type="application/octet-stream")
    assert uploaded["ok"]
    metadata = worker.request("GET", "boards")["boards"][0]
    assert metadata["size_bytes"] == 8 << 20


def test_upload_just_under_and_just_over_the_32_mib_limit(worker):
    # UP-1: a board file one byte below the 32 MiB limit is stored; one byte above
    # it is refused with the service's existing sentence, and the stream continues.
    caps = worker.request("GET", "capabilities")
    assert caps["uploads"]["maximum_bytes"] == 32 << 20
    assert caps["limits"]["maximum_board_cache_bytes"] == 2 << 30
    raw = (FIXTURES / "fx_line.kicad_pcb").read_bytes()
    under = raw + b" " * ((32 << 20) - 1 - len(raw))
    stored = worker.request("POST", "boards", raw=under, content_type="application/octet-stream")
    assert stored["ok"] is True
    assert worker.request("GET", "boards")["boards"][0]["size_bytes"] == (32 << 20) - 1
    over = raw + b" " * ((32 << 20) + 1 - len(raw))
    refused = worker.request("POST", "boards", raw=over, content_type="application/octet-stream",
                             status=413)
    assert refused == {"error": "Request body is too large", "kind": "ValueError"}
    assert len(worker.request("GET", "boards")["boards"]) == 1
    assert worker.request("GET", "boards/" + stored["id"]) == stored


def test_upload_whose_reply_is_over_the_response_bound_is_refused_and_not_stored(worker, tmp_path):
    # UP-1 repair: an admitted upload whose board reply would exceed the worker's response
    # bound is refused before anything is stored, so it is never listed or left unopenable.
    measured = worker.upload()
    reply_bytes = len(json.dumps(measured, allow_nan=False, separators=(",", ":")).encode("utf-8"))
    for limit, stored in ((reply_bytes - 1, False), (reply_bytes, True)):
        root = tmp_path / f"limit-{limit}"
        limited = PipeWorker(root, response_limit=limit)
        try:
            assert limited.request("GET", "capabilities")["limits"]["maximum_response_bytes"] == limit
            if not stored:
                refused = limited.request("POST", "boards", raw=(FIXTURES / "fx_line.kicad_pcb").read_bytes(),
                                          content_type="application/octet-stream", status=413)
                assert refused == {"error": "Response body is too large", "kind": "ValueError"}
                assert limited.request("GET", "boards")["boards"] == []
                assert [p.name for p in (root / "boards").iterdir()] == []
                assert [p.name for p in (root / "tmp").iterdir()] == []  # no upload folder left behind
                assert limited.request("GET", "capabilities")["ready"]  # the stream continues
            else:
                uploaded = limited.upload()
                assert [row["id"] for row in limited.request("GET", "boards")["boards"]] == [uploaded["id"]]
                assert limited.request("GET", "boards/" + uploaded["id"]) == uploaded
        finally:
            limited.close()


def test_oversize_line_is_drained_then_next_request_succeeds(worker):
    worker.process.stdin.write(b" " * ((48 << 20) + 1) + b"\n")  # UP-1: was (12 << 20) + 1
    worker.process.stdin.flush()
    reply = worker.read()
    assert reply["id"] is None and reply["status"] == 413 and reply["occupied"] is False
    result = json.loads(base64.b64decode(reply["body_b64"], validate=True))
    assert set(result) == {"error", "kind"}
    assert "line" in result["error"].lower()
    assert worker.request("GET", "capabilities")["ready"]


@pytest.mark.parametrize("update", [{"query": "net=RF"}, {"path": "/api/board/boards?net=RF"},
                                    {"path": "/api/board/boards/%2e%2e"},
                                    {"path": "/api/board/boards#fragment"},
                                    {"body_b64": "!not-base64!"}, {"owner": ""}])
def test_malformed_envelopes_are_bounded_errors(worker, update):
    envelope = {"id": 1, "method": "GET", "path": "/api/board/capabilities", "query": "",
                "owner": "desktop:board", "content_type": "", "body_b64": "", **update}
    reply, result = worker.exchange(envelope)
    assert 400 <= reply["status"] < 500
    assert set(result) == {"error", "kind"}
    assert "traceback" not in json.dumps(result).lower()
    assert worker.request("GET", "capabilities")["ready"]


def test_malformed_json_and_unknown_routes_do_not_break_worker(worker):
    worker.process.stdin.write(b"{not JSON}\n")
    worker.process.stdin.flush()
    reply = worker.read()
    assert reply["status"] == 400 and reply["occupied"] is False
    result = json.loads(base64.b64decode(reply["body_b64"], validate=True))
    assert set(result) == {"error", "kind"}
    worker.request("GET", "missing", status=404)
    worker.request("GET", "boards/" + "0" * 24, status=404)
    assert worker.request("GET", "capabilities")["ready"]


def test_worker_service_settings_do_not_import_process_or_network_apis():
    forbidden = {"subprocess", "socket", "http", "urllib", "requests", "httpx", "multiprocessing"}
    for name in ("worker.py", "service.py", "settings.py", "objects.py"):
        tree = ast.parse((PACKAGE / "metaclaw_board" / name).read_text(encoding="utf-8"))
        imports = {node.module.split(".")[0] for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module}
        imports.update(alias.name.split(".")[0] for node in ast.walk(tree)
                       if isinstance(node, ast.Import) for alias in node.names)
        assert not imports & forbidden, name
        assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                       and isinstance(node.func.value, ast.Name) and node.func.value.id == "os"
                       and node.func.attr in {"system", "popen", "fork", "spawnl", "spawnv"}
                       for node in ast.walk(tree)), name


# ---- fast turn: precompute route, features and shutdown ----------------------------------------

def test_edit_prewarm_route_features_and_clean_shutdown(tmp_path):
    import time
    root = tmp_path / "board-data"
    running = PipeWorker(root)
    try:
        caps = running.request("GET", "capabilities")
        assert "edit-prewarm" in caps["edits"]["routes"] and caps["edits"]["prewarm"] is True
        assert caps["edits"]["plan_produces_drc"] is caps["edits"]["kicad_drc"]
        assert caps["assistant"]["features"] == ["finish"] and caps["assistant"]["plan_summary_limit"] == 2400
        route = "boards/" + running.upload()["id"]
        reply = running.request("POST", route + "/edit-prewarm", {})
        assert reply["ok"] is True and reply["revision"] == "r0000" and reply["state"]["revision"] == "r0000"
        assert set(reply["state"]["items"]) == {"drc", "silk", "board", "scene", "document"}
        assert set(reply["state"]["items"].values()) <= {"ready", "running", "absent"}
        selected = running.request("POST", route + "/edit-prewarm", {"selection": {"kind": "net", "id": "RF"}})
        assert selected["ok"] is True
        running.request("POST", route + "/edit-prewarm", {"extra": 1}, status=400)
        tools = running.request("POST", route + "/assistant-tools", {"features": ["finish"]})
        assert tools["features"] == ["finish"] and "(8)" in tools["guidance_text"]
        assert running.request("POST", route + "/assistant-tools", {})["features"] == []
        described = running.request("POST", route + "/selection", {"net": "RF", "revision": "r0000"})
        assert described["revision"] == "r0000" and described["widths"] == [0.55]
        running.request("POST", route + "/selection", {"net": "RF", "revision": "r0007"}, status=404)
    finally:
        # Standard input ends while the precompute of the upload may still run a kicad-cli child.
        begun = time.monotonic()
        running.close()
        elapsed = time.monotonic() - begun
    assert running.process.returncode == 0 and elapsed < 5.0
    scratch = root / "tmp"
    deadline = time.monotonic() + 3
    while any(p.name.startswith(("drc-", "silk-")) for p in scratch.iterdir()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not [p.name for p in scratch.iterdir() if p.name.startswith(("drc-", "silk-"))]
