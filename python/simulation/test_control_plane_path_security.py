from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from metaclaw_core.yaml_io import loads, dumps


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def yaml_reply(response):
    assert response.mimetype == "application/yaml"
    return loads(response.get_data())


class ControlPlanePathSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        import app

        self.app_module = app
        self.client = app.app.test_client()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name).resolve()
        self.skills_root = self.root / "skills"
        self.output_root = self.root / "challenge-output"
        self.papers_root = self.root / "papers"
        self.skills_root.mkdir()
        self.output_root.mkdir()
        self.papers_root.mkdir()
        self.originals = {
            "CHALLENGE_INDEX_INPUT_ROOT": app.CHALLENGE_INDEX_INPUT_ROOT,
            "CHALLENGE_INDEX_OUTPUT_ROOT": app.CHALLENGE_INDEX_OUTPUT_ROOT,
            "CHALLENGE_INDEX_PATH": app.CHALLENGE_INDEX_PATH,
            "PAPERS_DIR": app.PAPERS_DIR,
        }
        app.CHALLENGE_INDEX_INPUT_ROOT = self.skills_root
        app.CHALLENGE_INDEX_OUTPUT_ROOT = self.output_root
        app.CHALLENGE_INDEX_PATH = self.output_root / "challenge_index.json"
        app.PAPERS_DIR = self.papers_root

    def tearDown(self) -> None:
        for name, value in self.originals.items():
            setattr(self.app_module, name, value)
        self.temp_dir.cleanup()

    def test_challenge_rebuild_rejects_arbitrary_output_write(self) -> None:
        outside = self.root / "outside.json"

        response = self.client.post(
            "/api/challenge-index/rebuild",
            data=dumps({"input_dir": str(self.skills_root), "output_path": str(outside)}), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 422, response.get_data(as_text=True))
        self.assertFalse(yaml_reply(response)["success"])
        self.assertFalse(outside.exists())

    def test_challenge_rebuild_rejects_arbitrary_input_directory(self) -> None:
        outside = self.root / "outside-input"
        outside.mkdir()

        response = self.client.post(
            "/api/challenge-index/rebuild",
            data=dumps({"input_dir": str(outside)}), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 422, response.get_data(as_text=True))
        self.assertFalse(yaml_reply(response)["success"])

    def test_paper_extraction_rejects_file_outside_papers_root(self) -> None:
        outside = self.root / "outside.pdf"
        outside.write_bytes(b"%PDF-1.4\n")

        response = self.client.post(
            "/api/extract-paper",
            data=dumps({"paper_path": str(outside)}), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 422, response.get_data(as_text=True))
        self.assertFalse(yaml_reply(response)["success"])

    def test_paper_extraction_accepts_regular_pdf_inside_root(self) -> None:
        paper = self.papers_root / "fixture.pdf"
        paper.write_bytes(b"%PDF-1.4\n")
        with patch(
            "paper_extractor.extract_from_pdf",
            return_value=({"schema_version": "fixture"}, []),
        ) as extract:
            response = self.client.post(
                "/api/extract-paper",
                data=dumps({"paper_path": "fixture.pdf"}), content_type="application/yaml",
            )

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertTrue(yaml_reply(response)["success"])
        extract.assert_called_once_with(str(paper))

    def test_twin_export_rejects_traversal_skill_identifier(self) -> None:
        response = self.client.post(
            "/api/twin-export",
            data=dumps({
                "ops": [{"op": "scene_begin", "args": {}}],
                "skill_keys": ["../outside"],
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 422, response.get_data(as_text=True))
        self.assertFalse(yaml_reply(response)["success"])
        self.assertIn("invalid skill identifier", yaml_reply(response)["error"])

    def test_stateful_split_solver_actions_are_rejected(self) -> None:
        for action in ("run_simulation", "generate_reports"):
            with self.subTest(action=action):
                response = self.client.post("/api/action", data={"action": action})
                self.assertEqual(response.status_code, 409, response.get_data(as_text=True))
                self.assertIn("atomic", yaml_reply(response)["error"])

    def test_command_route_rejects_non_object_json(self) -> None:
        response = self.client.post("/api/command", data=dumps(["status"]), content_type="application/yaml")

        self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
        self.assertEqual(yaml_reply(response)["error"], "A YAML mapping is required.")

    def test_command_route_does_not_expose_internal_exception_details(self) -> None:
        with patch.object(
            self.app_module,
            "_dispatch_shared_command_text",
            side_effect=RuntimeError("secret path: C:\\licensed-solver\\token"),
        ):
            response = self.client.post("/api/command", data=dumps({"command": "status"}), content_type="application/yaml")

        self.assertEqual(response.status_code, 500, response.get_data(as_text=True))
        payload = yaml_reply(response)
        self.assertEqual(payload["error"], "Command dispatch failed.")
        self.assertNotIn("licensed-solver", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
