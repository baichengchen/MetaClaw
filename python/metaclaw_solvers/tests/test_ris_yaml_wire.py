"""Owned RIS transport checks with inert service objects, no native imports/run."""
from http.server import ThreadingHTTPServer
import importlib
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from metaclaw_core import yaml_io, yaml_wire as wire


@pytest.mark.parametrize("package", ["witwin_ris", "sionna_ris"])
def test_ris_service_yaml_commands_reject_bad_wire_before_dispatch(package):
    module = importlib.import_module("metaclaw_solvers." + package + ".service")
    calls = []
    def command(body):
        calls.append(body)
        return {"schema": "inert-test-only", "body": body}
    service = SimpleNamespace(status=lambda: {"ready": False}, start=command, cancel=command,
                              get=command, result=command)
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def call(path, body=None, media=wire.CONTENT_TYPE, accept=wire.MEDIA_TYPE):
        req = Request(f"http://127.0.0.1:{server.server_port}" + path, data=body,
                      headers={"Content-Type": media, "Accept": accept})
        try:
            response = urlopen(req, timeout=3)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, response.headers, yaml_io.loads(response.read())
    try:
        status, headers, data = call("/jobs", wire.encode_payload({"fixture": True}))
        assert status == 202 and data["body"] == {"fixture": True}
        assert headers.get_content_type() == wire.MEDIA_TYPE
        assert headers[wire.FORMAT_HEADER] == wire.FORMAT_VERSION
        calls.clear()
        for body, media, accept, code in [
            (b"{}", "application/json", wire.MEDIA_TYPE, 415),
            (b"x: 1\nx: 2", wire.MEDIA_TYPE, wire.MEDIA_TYPE, 400),
            (b"[]", wire.MEDIA_TYPE, wire.MEDIA_TYPE, 400),
            (b"{}", wire.MEDIA_TYPE, "application/json", 406),
            (b" " * 2049, wire.MEDIA_TYPE, wire.MEDIA_TYPE, 413)]:
            assert call("/jobs", body, media, accept)[0] == code
        assert calls == []
        assert call("/status")[2] == {"ready": False}
        assert call("/jobs/" + "a"*32 + "/cancel", b"{}")[0] == 202
        assert calls == ["a"*32]
    finally:
        server.shutdown(); server.server_close(); thread.join(3)
