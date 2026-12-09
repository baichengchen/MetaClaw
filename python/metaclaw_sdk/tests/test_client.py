"""Unit tests for the MetaClaw 0.2.0 Python SDK using an in-process HTTP server."""

from __future__ import annotations

import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from metaclaw import (
    AMPLIFIER_FIELD_POINT,
    MetaClawAPIError,
    MetaClawClient,
    __version__,
    inspect_aedt,
    parse_aedt_text,
)
from metaclaw.cli import main as cli_main


class _MockRuntimeHandler(http.server.BaseHTTPRequestHandler):
    last_auth: str | None = None

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        type(self).last_auth = self.headers.get("Authorization")
        routes = {
            "/api/engine-health": {"status": "healthy", "readiness": "healthy"},
            "/api/suite/status": {"suite": "suite-20261208T203930.760Z"},
            "/api/rfic/amplifier/model": {
                "project": {"layout_revision": "ihp-academy-core-20260921"},
                "capabilities": {"fields": {"ready": False}},
            },
            "/api/antenna/live/workspace": {"presets": ["metamaterial", "metarayban"]},
            "/api/antenna/live/workspace/discoveries/disc-1": {"id": "disc-1", "status": "running"},
            "/api/unit-cell/harp/capabilities": {"solver": "harp", "ready": True},
            "/api/unit-cell/harp/jobs/harp-1": {"id": "harp-1", "status": "completed"},
            "/api/board/capabilities": {"kicad": True},
            "/api/board/boards": {"boards": []},
            "/api/board/boards/b-1": {"id": "b-1"},
            "/api/filter/studio/presets": {"presets": ["hydra6"]},
            "/api/lens/capabilities": {"ready": True},
            "/api/lens/jobs": {"jobs": []},
            "/api/lens/jobs/lens-1": {"id": "lens-1", "status": "completed"},
            "/api/lens/jobs/lens-1/result": {"id": "lens-1", "gain_db": 18.4},
        }
        if self.path in routes:
            self._send_json(200, routes[self.path])
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        type(self).last_auth = self.headers.get("Authorization")
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/api/vna/export-touchstone":
            raw = b"# GHz S RI R 50\n2.4 0.1 -0.2\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/api/rfic/amplifier/model":
            proj = body.get("project") or {}
            ready = proj.get("layout_revision") == AMPLIFIER_FIELD_POINT["layout_revision"]
            self._send_json(200, {"project": proj, "capabilities": {"fields": {"ready": ready}}})
            return
        post_routes = {
            "/api/vna/analyze",
            "/api/rfic-math/v1/filter",
            "/api/antenna/live/workspace/discoveries",
            "/api/antenna/live/workspace/discoveries/disc-1/stop",
            "/api/unit-cell/harp/jobs",
            "/api/unit-cell/harp/jobs/harp-1/stop",
            "/api/board/boards/create-empty",
            "/api/board/boards/create-from-draft",
            "/api/filter/designer/evaluate",
            "/api/filter/designer/synthesize",
            "/api/lens/jobs",
        }
        if self.path in post_routes:
            self._send_json(200, {"ok": True, "path": self.path, "echo": body})
            return
        self._send_json(400, {"error": "unsupported route"})


class MetaClawClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockRuntimeHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_health_suite_and_auth(self) -> None:
        client = MetaClawClient(self.base_url, token="test-token")
        self.assertEqual(client.health()["status"], "healthy")
        self.assertEqual(_MockRuntimeHandler.last_auth, "Bearer test-token")
        self.assertEqual(client.suite_status()["suite"], "suite-20261208T203930.760Z")

    def test_vna_and_rfic(self) -> None:
        client = MetaClawClient(self.base_url)
        self.assertTrue(client.vna.analyze({"preset": "hydra6-p2-t5"})["ok"])
        self.assertIn("# GHz S RI R 50", client.vna.export_touchstone({"preset": "hydra6-p2-t5"}))
        default_model = client.rfic.amplifier_model()
        proj = client.rfic.coupled_field_overlay_project(default_model["project"])
        self.assertTrue(client.rfic.amplifier_model(proj)["capabilities"]["fields"]["ready"])
        self.assertTrue(client.rfic.math("filter", {"operation": "prototype"})["ok"])

    def test_em_harp_board_filter_lens(self) -> None:
        client = MetaClawClient(self.base_url)
        self.assertIn("metamaterial", client.em.workspace()["presets"])
        self.assertTrue(client.em.start_discovery({"preset": "metamaterial"})["ok"])
        self.assertEqual(client.em.discovery("disc-1")["status"], "running")
        self.assertTrue(client.em.stop_discovery("disc-1")["ok"])

        self.assertTrue(client.harp.capabilities()["ready"])
        self.assertTrue(client.harp.submit_job({"cells": 1})["ok"])
        self.assertEqual(client.harp.job("harp-1")["status"], "completed")
        self.assertTrue(client.harp.stop_job("harp-1")["ok"])

        self.assertTrue(client.board.capabilities()["kicad"])
        self.assertEqual(client.board.list_boards()["boards"], [])
        self.assertEqual(client.board.get_board("b-1")["id"], "b-1")
        self.assertTrue(client.board.create_empty({"name": "demo"})["ok"])
        self.assertTrue(client.board.create_from_draft({"name": "demo"})["ok"])

        self.assertTrue(client.filter.evaluate({"order": 3})["ok"])
        self.assertTrue(client.filter.synthesize({"order": 3})["ok"])
        self.assertIn("hydra6", client.filter.studio("presets")["presets"])

        self.assertTrue(client.lens.capabilities()["ready"])
        self.assertEqual(client.lens.list_jobs()["jobs"], [])
        self.assertTrue(client.lens.submit_job({"diameter_mm": 40})["ok"])
        self.assertEqual(client.lens.job("lens-1")["status"], "completed")
        self.assertEqual(client.lens.job_result("lens-1")["gain_db"], 18.4)

    def test_offline_aedt_inspector(self) -> None:
        sample = (
            "$begin 'AnsoftProject'\n"
            "\t$begin 'HFSSModel'\n"
            "\t\tName='PatchAntenna'\n"
            "\t\tSolutionType='DrivenModal'\n"
            "\t\tVariableProp('patch_w', 'UD', '', '12.5mm')\n"
            "\t\tVariableProp('sub_h', 'UD', '', '0.8mm')\n"
            "\t$end 'HFSSModel'\n"
            "$end 'AnsoftProject'\n"
        )
        parsed = parse_aedt_text(sample)
        self.assertEqual(parsed.designs, ("PatchAntenna",))
        self.assertEqual(parsed.solution_types, ("DrivenModal",))
        self.assertEqual(parsed.variables["patch_w"], "12.5mm")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "demo.aedt"
            p.write_text(sample, encoding="utf-8")
            self.assertEqual(inspect_aedt(p).designs, ("PatchAntenna",))
            self.assertEqual(cli_main(["inspect-aedt", str(p)]), 0)

    def test_error_and_cli(self) -> None:
        client = MetaClawClient(self.base_url)
        with self.assertRaises(MetaClawAPIError) as ctx:
            client.request("GET", "/api/does-not-exist")
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(cli_main(["version"]), 0)
        self.assertEqual(cli_main(["--url", self.base_url, "health"]), 0)
        self.assertEqual(__version__, "0.2.0")


if __name__ == "__main__":
    unittest.main()
