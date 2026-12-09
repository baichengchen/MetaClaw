from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path
from metaclaw_core.yaml_io import loads as load_yaml, read_yaml
from simulation.validation.report_storage import read_report, canonical_report_path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validation.motion_snapshot_batch import run_motion_snapshot_batch_validation  # noqa: E402


class MotionSnapshotBatchValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_motion_snapshot_batch"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def test_batch_expands_moving_fixture_and_validates_hfss_artifacts(self):
        report_path = self.tmp_root / "motion_snapshot_batch_report.json"

        report = run_motion_snapshot_batch_validation(
            output_dir=self.tmp_root / "artifacts",
            report_path=report_path,
        )

        self.assertTrue(report["success"], report)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["moving_fixture_count"], 1)
        self.assertEqual(report["snapshot_count"], 3)
        self.assertEqual(report["translated_snapshot_count"], 3)
        self.assertEqual(report["failed_snapshots"], [])
        self.assertEqual(report["artifact_failures"], [])
        self.assertTrue(canonical_report_path(report_path).is_file())
        persisted = read_report(report_path)
        self.assertEqual(persisted["snapshot_count"], 3)

        fixtures = {fixture["fixture_id"]: fixture for fixture in report["fixtures"]}
        fixture = fixtures["fixture_dynamic_body_packaged_fruit"]
        snapshots = {snapshot["snapshot_id"]: snapshot for snapshot in fixture["snapshots"]}
        snapshot = snapshots["fixture_dynamic_body_packaged_fruit_snapshot_20ns"]
        self.assertTrue(snapshot["success"])
        self.assertEqual(snapshot["translation_status"], "translated")
        self.assertEqual(snapshot["time"], {"value": 20.0, "unit": "ns"})
        self.assertEqual(snapshot["moved_nodes"], ["node_body_torso", "node_box_air"])
        self.assertIn("hfss_near_field_volume_auto_export", snapshot["loss_codes"])
        self.assertNotIn("unsupported_node_motion", snapshot["loss_codes"])
        self.assertEqual(snapshot["policy_checks"]["interpolation_policy"], "explicit_samples_only")
        self.assertEqual(snapshot["policy_checks"]["relation_policy"], "preserve_strict_relation_offsets")
        self.assertGreaterEqual(snapshot["policy_checks"]["relation_check_count"], 10)
        self.assertEqual(snapshot["motion_policy"]["interpolation_policy"], "explicit_samples_only")
        self.assertEqual(snapshot["motion_policy"]["relation_policy"], "preserve_strict_relation_offsets")
        self.assertTrue(Path(snapshot["simir_path"]).is_file())
        self.assertTrue(all(check["success"] for check in snapshot["artifact_checks"]))

        snapshot_simir = read_yaml(Path(snapshot["simir_path"]))
        self.assertEqual(snapshot_simir["metadata"]["motion_snapshot"]["time"], {"value": 20.0, "unit": "ns"})
        self.assertEqual(snapshot_simir["metadata"]["motion_snapshot"]["relation_policy"], "preserve_strict_relation_offsets")
        self.assertFalse(any("motion" in node for node in snapshot_simir["nodes"]))

    def test_refuses_to_clean_output_outside_tmp(self):
        with self.assertRaises(ValueError):
            run_motion_snapshot_batch_validation(output_dir=REPO_ROOT / "research", report_path=None)


if __name__ == "__main__":
    unittest.main()
