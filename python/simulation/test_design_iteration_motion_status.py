from __future__ import annotations

import json
from metaclaw_core import yaml_io
from simulation.validation.report_storage import write_report
import sys
import tempfile
import unittest
from pathlib import Path


def _yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class DesignIterationMotionStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        import app

        self.app_module = app
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.original_report_file = app.MOTION_SNAPSHOT_BATCH_REPORT_FILE
        app.MOTION_SNAPSHOT_BATCH_REPORT_FILE = self.root / "motion_snapshot_batch_latest.yaml"
        self.client = app.app.test_client()

    def tearDown(self) -> None:
        self.app_module.MOTION_SNAPSHOT_BATCH_REPORT_FILE = self.original_report_file
        self.temp_dir.cleanup()

    def test_motion_snapshot_batch_status_summarizes_report_and_endpoint_exposes_it(self) -> None:
        report_path = self.app_module.MOTION_SNAPSHOT_BATCH_REPORT_FILE
        write_report(report_path, {
                    "success": False,
                    "status": "completed",
                    "created_at": "2026-06-19T10:00:00",
                    "fixtures_dir": str(self.root / "fixtures"),
                    "output_dir": str(self.root / "tmp" / "motion_snapshot_batch"),
                    "fixtures": [
                        {
                            "fixture": str(self.root / "fixtures" / "dynamic.simir.json"),
                            "fixture_id": "fixture_dynamic",
                            "has_motion": True,
                            "snapshots": [
                                {
                                    "snapshot_id": "fixture_dynamic_snapshot_0ns",
                                    "time": {"value": 0.0, "unit": "ns"},
                                    "moved_nodes": ["node_body", "node_box_air"],
                                    "success": True,
                                    "translation_success": True,
                                    "translation_status": "translated",
                                    "loss_codes": ["unsupported_material_domain", "unsupported_material_domain"],
                                    "artifacts": [{"kind": "manifest"}],
                                    "artifact_checks": [{"kind": "manifest", "success": True}],
                                    "artifact_failures": [],
                                    "errors": [],
                                    "simir_path": str(self.root / "snapshot.simir.json"),
                                },
                                {
                                    "snapshot_id": "fixture_dynamic_snapshot_1ns",
                                    "time": {"value": 1.0, "unit": "ns"},
                                    "moved_nodes": ["node_body"],
                                    "success": False,
                                    "translation_success": False,
                                    "translation_status": "failed",
                                    "artifact_checks": [{"kind": "manifest", "success": False}],
                                    "artifact_failures": [{"kind": "manifest"}],
                                    "errors": ["translation failed"],
                                },
                            ],
                        }
                    ],
                })

        summary = self.app_module._motion_snapshot_batch_status_payload()

        self.assertTrue(summary["available"])
        self.assertFalse(summary["success"])
        self.assertEqual(summary["snapshot_count"], 2)
        self.assertEqual(summary["translated_snapshot_count"], 1)
        self.assertEqual(summary["failed_snapshot_count"], 1)
        self.assertEqual(summary["artifact_failure_count"], 2)
        self.assertEqual(summary["fixtures"][0]["snapshots"][0]["time_label"], "0 ns")
        self.assertEqual(summary["fixtures"][0]["snapshots"][0]["loss_codes"], ["unsupported_material_domain"])

        response = self.client.get("/api/design-iteration/state")
        self.assertEqual(response.status_code, 200)
        payload = _yaml_body(response)
        batch = payload["design_iteration"]["motion_snapshot_batch"]
        self.assertEqual(batch["report_path"], str(report_path))
        self.assertEqual(batch["snapshot_count"], 2)

    def test_motion_snapshot_batch_status_reports_missing_and_corrupt_files_honestly(self) -> None:
        missing = self.app_module._motion_snapshot_batch_status_payload()
        self.assertFalse(missing["available"])
        self.assertEqual(missing["status"], "missing")

        self.app_module.MOTION_SNAPSHOT_BATCH_REPORT_FILE.write_text("{not-json", encoding="utf-8")
        corrupt = self.app_module._motion_snapshot_batch_status_payload()
        self.assertFalse(corrupt["available"])
        self.assertEqual(corrupt["status"], "error")
        self.assertIn("error", corrupt)



if __name__ == "__main__":
    unittest.main()
