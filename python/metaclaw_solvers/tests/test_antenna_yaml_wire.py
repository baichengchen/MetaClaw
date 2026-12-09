"""Mocked solver dispatch through real owned HTTP handlers; no native work."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from flask import Response
import pytest

from metaclaw_core import yaml_io, yaml_wire as wire
from metaclaw_solvers.pngf_gpu.live_service_v2 import handler_v2
from metaclaw_solvers.witwin_fdtd.service import Reply, create_app


@pytest.fixture
def pngf(tmp_path, monkeypatch):
    calls = []
    def command(name, body):
        calls.append((name, body))
        return {"status": "queued", "fixture": True}
    service = SimpleNamespace(
        lock=threading.RLock(), status=lambda: {"status": "fixture-only"},
        start=lambda body: command("jobs", body),
        cancel_job=lambda identifier: command("cancel", identifier),
        workspace=SimpleNamespace(dispatch=lambda method, parts, body: (202, command("workspace", body))),
        surface3d=object(), create_environment=lambda body: command("environment", body),
        environments=SimpleNamespace(cancel=lambda identifier: command("environment-cancel", identifier)),
        job=lambda _: SimpleNamespace(output=tmp_path))
    from metaclaw_solvers.pngf_gpu import surface3d_service
    monkeypatch.setattr(surface3d_service, "dispatch", lambda *_args, **_kwargs: (command("surface", _args[3]), 202))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_v2(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(path, body=None, *, media=wire.MEDIA_TYPE, accept=wire.MEDIA_TYPE, headers=None):
        request = Request(f"http://127.0.0.1:{server.server_port}" + path, data=body,
                          headers={"Content-Type": media, "Accept": accept, **(headers or {})})
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, response.headers, response.read()
    yield request, calls, tmp_path
    server.shutdown(); server.server_close(); thread.join(3)


def test_pngf_all_mutating_route_families_use_yaml(pngf):
    request, calls, _ = pngf
    for path, body in [("/jobs", {}), ("/workspace/prepare", {}), ("/surface3d/ado/jobs", {}),
                       ("/environments", {"definition": {}}), ("/jobs/" + "a"*32 + "/cancel", {})]:
        status, headers, raw = request(path, wire.encode_payload(body))
        assert status in (200, 202)
        assert headers.get_content_type() == wire.MEDIA_TYPE
        assert headers[wire.FORMAT_HEADER] == wire.FORMAT_VERSION
        assert yaml_io.loads(raw)["fixture"]
    assert len(calls) == 5


def test_pngf_rejects_bad_wire_and_browser_workspace_before_dispatch(pngf):
    request, calls, _ = pngf
    for body, opts, expected in [
        (b"{}", {"media": "application/json"}, 415),
        (b"x: 1\nx: 2", {}, 400), (b"x: .inf", {}, 400),
        (b"[]", {}, 400), (b"{}", {"accept": "application/json"}, 406),
        # Advertise the excessive size without racing Windows' connection
        # reset while sending a body the server has already rejected.
        (b"{}", {"headers": {"Content-Length": str(2*1024*1024 + 1)}}, 413),
        (b"{}", {"headers": {"Origin": "https://metahz.ai"}}, 403)]:
        status, _, raw = request("/workspace/prepare", body, **opts)
        assert status == expected and "error" in yaml_io.loads(raw)
    assert calls == []


def test_pngf_native_artifact_bytes_and_type_remain_exact(pngf):
    request, calls, root = pngf
    original = b'{"retained_native_binding":true}\n'
    (root / "c000001.result.json").write_bytes(original)
    status, headers, raw = request("/jobs/" + "a"*32 + "/artifacts/c000001.result.json", accept="application/json")
    assert status == 200 and raw == original
    assert headers.get_content_type() == "application/json" and wire.FORMAT_HEADER not in headers
    assert calls == []


def test_witwin_yaml_security_errors_and_opaque_artifacts():
    calls = []
    native = b'{"immutable":"fixture"}'
    def dispatch(parts, method, body, after):
        calls.append((parts, method, body, after))
        return Reply(200, body=native, content_type="application/json") if "artifacts" in parts else Reply(202, {"accepted": body})
    client = create_app(SimpleNamespace(dispatch=dispatch)).test_client()
    response = client.post("/jobs", data=wire.encode_payload({"iterations": 1}), content_type=wire.CONTENT_TYPE)
    assert response.status_code == 202 and yaml_io.loads(response.data) == {"accepted": {"iterations": 1}}
    assert response.headers[wire.FORMAT_HEADER] == wire.FORMAT_VERSION
    calls.clear()
    for headers, raw, expected in [
        ({"Host": "evil.example"}, b"{}", 403), ({"Origin": "https://metahz.ai"}, b"{}", 403),
        ({"Accept": "application/json"}, b"{}", 406), ({}, b"a: 1\na: 2", 400),
        ({"Content-Type": "application/json"}, b"{}", 415)]:
        response = client.post("/jobs", data=raw, headers={"Content-Type": wire.MEDIA_TYPE, **headers})
        assert response.status_code == expected and "error" in yaml_io.loads(response.data)
    assert calls == []
    response = client.get("/jobs/fixture/artifacts/candidates/c000001/result.json", headers={"Accept": "application/json"})
    assert response.data == native and response.mimetype == "application/json"


def test_surface_coordinator_client_uses_yaml_without_http_execution(monkeypatch):
    from simulation.antenna_proxy import AntennaProxy
    from simulation.surface3d_ado_runtime import worker_request
    sent = []
    def fetch(self, host, port, target, body, *, method):
        sent.append((host, port, target, yaml_io.loads(body), method))
        return Response(wire.encode_payload({"status": "queued"}), content_type=wire.CONTENT_TYPE)
    monkeypatch.setattr(AntennaProxy, "_fetch", fetch)
    assert worker_request("http://127.0.0.1:8794", "jobs", {"fixture": True}) == {"status": "queued"}
    assert sent == [("127.0.0.1", 8794, "/surface3d/ado/jobs", {"fixture": True}, "POST")]
    monkeypatch.setattr(AntennaProxy, "_fetch", lambda *_args, **_kwargs: Response(b'{}', content_type="application/json"))
    with pytest.raises(ValueError, match="invalid data"):
        worker_request("http://127.0.0.1:8794", "status")
