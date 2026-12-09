"""Geometry worker: routes driven in-process and one real subprocess handshake (no model, no solve)."""
import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

from metaclaw_core import geometry as g
from metaclaw_core.geometry import assistant_worker as W

PACKAGE_ROOT = Path(__file__).resolve().parents[3]


class NoKernel:
    def available(self):
        return False


def request(identity, method, path, body=None):
    raw = b"" if body is None else json.dumps(body).encode()
    return {"id": identity, "method": method, "path": path, "query": "", "owner": "desktop:geometry",
            "content_type": "application/json" if raw else "", "body_b64": base64.b64encode(raw).decode()}


def body(reply):
    return json.loads(base64.b64decode(reply["body_b64"]))


@pytest.fixture
def worker(tmp_path):
    return W.Worker(tmp_path, NoKernel())


def call(worker, method, path, payload=None, status=200):
    reply = worker.handle(request(7, method, path, payload))
    assert reply["id"] in (7, None) and reply["occupied"] is False
    assert reply["status"] == status, body(reply)
    return body(reply)


def test_capabilities_and_host_limits(worker):
    caps = call(worker, "GET", "/api/geometry/capabilities")
    assert caps["schema"] == W.SCHEMA and caps["ready"] is True
    assert caps["assistant"]["routes"] == ["assistant-tools", "assistant-call"]
    assert caps["assistant"]["tools_schema"] == "metaclaw.geometry-assistant-tools/1"
    assert caps["kernel"] == {"available": False, "reason": caps["kernel"]["reason"]}
    assert caps["limits"]["maximum_request_bytes"] == W.MAX_REQUEST_BYTES
    lowered = call(worker, "GET", "/api/geometry/capabilities",
                   {"host_limits": {"maximum_request_bytes": 1024, "maximum_response_bytes": 1 << 30,
                                    "request_timeout_seconds": 30}})
    assert lowered["limits"] == {"maximum_request_bytes": 1024, "maximum_response_bytes": W.MAX_RESPONSE_BYTES,
                                 "request_timeout_seconds": 30}
    assert "host_limits must be" in call(worker, "GET", "/api/geometry/capabilities", {"host_limits": {"x": 1}},
                                         400)["error"]


def test_model_routes_assistant_tools_call_and_undo(worker):
    created = call(worker, "POST", "/api/geometry/models", {"name": "ms"})
    ident = created["id"]
    assert len(ident) == 16 and created["model"] == {"id": ident, "name": "ms", "parts": 0, "revision": 0}
    assert call(worker, "GET", "/api/geometry/models")["models"] == [created["model"]]
    surface = call(worker, "POST", f"/api/geometry/models/{ident}/assistant-tools", {"selection": {"kind": "part",
                                                                                                  "id": "x"}})
    assert surface["tools"] and "selected part" in surface["context"]["text"]
    result = call(worker, "POST", f"/api/geometry/models/{ident}/assistant-call",
                  {"tool": "add_box", "arguments": {"part": "sub", "role": "dielectric", "material": "ro4350",
                                                    "min_mm": [0, 0, 0], "size_mm": [10, 5, 0.508]}})
    assert result["status"] == "ok" and result["revision"] == 1 and result["candidate"] is None
    bad = call(worker, "POST", f"/api/geometry/models/{ident}/assistant-call",
               {"tool": "add_box", "arguments": {"part": "x"}})
    assert bad["status"] == "invalid_arguments"
    odd = call(worker, "POST", f"/api/geometry/models/{ident}/assistant-call", {"tool": "list_parts", "extra": 1})
    assert odd["status"] == "invalid_request"
    model = call(worker, "GET", f"/api/geometry/models/{ident}")
    assert model["revision"] == 1 and g.BrepModel.from_dict(model["document"]).parts[0]["id"] == "sub"
    assert "1 parts" not in model["summary"]
    undone = call(worker, "POST", f"/api/geometry/models/{ident}/undo")
    assert undone["undone"] == 1 and undone["revision"] == 0 and undone["document"]["parts"] == []
    assert "nothing to undo" in call(worker, "POST", f"/api/geometry/models/{ident}/undo", status=409)["error"]


def test_create_from_document_and_refusals(worker):
    model = g.BrepModel("doc")
    model.use_material("ro4350")
    model.add_part("sub", g.box((0, 0, 0), (1, 1, 1)), role="dielectric", material="ro4350")
    created = call(worker, "POST", "/api/geometry/models", {"document": model.to_dict()})
    assert created["model"]["parts"] == 1 and created["model"]["name"] == "doc"
    assert "not a valid" in call(worker, "POST", "/api/geometry/models", {"document": {"schema": "x"}}, 400)["error"]
    assert "name and document only" in call(worker, "POST", "/api/geometry/models", {"board": 1}, 400)["error"]
    assert call(worker, "GET", "/api/geometry/models/0123456789abcdef", status=404)["error"] == "Model not found"
    assert call(worker, "GET", "/api/geometry/models/NOTANID", status=400)["error"] == "Invalid model id"
    assert call(worker, "GET", "/api/geometry/elsewhere", status=404)
    assert call(worker, "GET", "/api/board/capabilities", status=404)
    occupancy = worker.handle({"id": 3, "method": "OCCUPANCY"})
    assert occupancy == {"id": 3, "status": 200, "content_type": "application/json", "headers": {}, "body_b64": "",
                         "occupied": False}
    assert worker.handle({"id": "x"})["status"] == 400
    with_query = {**request(4, "GET", "/api/geometry/models"), "query": "a=1"}
    assert worker.handle(with_query)["status"] == 400
    assert worker.handle({**request(5, "PUT", "/api/geometry/models")})["status"] == 400


def test_subprocess_handshake_and_capabilities(tmp_path):
    root = tmp_path / "data"
    launch = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
              "runpy.run_module('metaclaw_core.geometry.assistant_worker',run_name='__main__')")
    process = subprocess.Popen([sys.executable, "-I", "-B", "-c", launch, str(PACKAGE_ROOT), "--root", str(root)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(tmp_path))
    try:
        ready = json.loads(process.stdout.readline())
        assert ready == {"schema": W.SCHEMA, "ready": True, "pid": process.pid}
        process.stdin.write((json.dumps(request(1, "GET", "/api/geometry/capabilities")) + "\n").encode())
        process.stdin.flush()
        reply = json.loads(process.stdout.readline())
        assert reply["id"] == 1 and reply["status"] == 200
        caps = body(reply)
        assert caps["schema"] == W.SCHEMA and caps["assistant"]["summary_limit"] == 1200
        process.stdin.close()
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()
    assert (root / "models").is_dir()
