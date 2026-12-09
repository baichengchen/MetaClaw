from __future__ import annotations

import copy
import json
from metaclaw_core import yaml_io
import shutil
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters.hfss_adapter import HfssPyaedtAdapter  # noqa: E402
from simir import expand_motion_snapshots, validate_simir  # noqa: E402


class SimIRMotionSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_simir_motion"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def load_fixture(self, name: str):
        path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / name
        return json.loads(path.read_text(encoding="utf-8"))

    def test_expands_dynamic_fixture_into_valid_static_snapshots(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")

        result = expand_motion_snapshots(simir)

        self.assertTrue(result.success, result.errors)
        self.assertEqual(len(result.snapshots), 3)
        self.assertEqual([snapshot.time["value"] for snapshot in result.snapshots], [0.0, 20.0, 40.0])
        last_snapshot = result.snapshots[-1].simir
        self.assertEqual(validate_simir(last_snapshot), [])
        self.assertEqual(last_snapshot["metadata"]["id"], "fixture_dynamic_body_packaged_fruit_snapshot_40ns")
        self.assertEqual(last_snapshot["metadata"]["motion_snapshot"]["source_document_id"], "fixture_dynamic_body_packaged_fruit")
        self.assertEqual(
            last_snapshot["metadata"]["motion_snapshot"]["moved_nodes"],
            ["node_body_torso", "node_box_air"],
        )
        self.assertFalse(any("motion" in node for node in last_snapshot["nodes"]))

        frames = {frame["id"]: frame for frame in last_snapshot["frames"]}
        self.assertEqual(frames["frame_body_torso"]["transform"]["translation"], [-150.0, 30.0, 320.0])
        self.assertEqual(self.absolute_translation(frames, "frame_body_head"), [-150.0, 30.0, 650.0])
        self.assertEqual(self.absolute_translation(frames, "frame_body_arm"), [-60.0, -45.0, 420.0])
        self.assertEqual(frames["frame_box_air"]["transform"]["translation"], [70.0, -131.0, 128.0])
        self.assertEqual(self.absolute_translation(frames, "frame_box_front"), [70.0, -182.5, 128.0])
        self.assertEqual(self.absolute_translation(frames, "frame_bag_top"), [70.0, -131.0, 160.9])
        self.assertEqual(self.absolute_translation(frames, "frame_fruit"), [70.0, -131.0, 133.0])

        for study in last_snapshot["studies"]:
            self.assertEqual(study["solver_hints"]["motion_expansion"], "static_frame_snapshot")
            self.assertEqual(study["solver_hints"]["motion_snapshot_time"], {"value": 40.0, "unit": "ns"})

        motion_snapshot = last_snapshot["metadata"]["motion_snapshot"]
        self.assertEqual(motion_snapshot["interpolation_policy"], "explicit_samples_only")
        self.assertEqual(motion_snapshot["relation_policy"], "preserve_strict_relation_offsets")
        self.assertGreaterEqual(motion_snapshot["relation_check_count"], 10)
        self.assertIn("inside", motion_snapshot["strict_relation_kinds"])
        self.assertIn("semantic_part_of", motion_snapshot["strict_relation_kinds"])
        self.assertEqual(result.snapshots[-1].policy_checks["relation_policy"], "preserve_strict_relation_offsets")

    def test_expanded_snapshots_translate_to_hfss_without_motion_warning(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")
        result = expand_motion_snapshots(simir, requested_times=[{"value": 20, "unit": "ns"}])
        self.assertTrue(result.success, result.errors)

        translation = HfssPyaedtAdapter().translate(result.snapshots[0].simir, self.tmp_root / "snapshot_20ns")

        self.assertTrue(translation.success)
        loss_codes = [loss.code for loss in translation.losses]
        self.assertNotIn("unsupported_node_motion", loss_codes)
        self.assertIn("hfss_near_field_volume_auto_export", loss_codes)
        self.assertNotIn("hfss_near_field_volume_grid_inferred", loss_codes)
        self.assertNotIn("hfss_excitation_manual_review", loss_codes)
        self.assertNotIn("hfss_boundary_manual_review", loss_codes)
        manifest = yaml_io.read_yaml(self.tmp_root / "snapshot_20ns" / "hfss_manifest.yaml")
        exports = {item["kind"]: item for item in manifest["output_exports"]}
        self.assertEqual(exports["near_field_volume"]["grid_samples"], [11, 9, 5])
        self.assertFalse(exports["near_field_volume"]["inferred_grid"])

    def test_reports_missing_motion_sample_for_requested_time(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")

        result = expand_motion_snapshots(simir, requested_times=[{"value": 10, "unit": "ns"}])

        self.assertFalse(result.success)
        self.assertTrue(any("has no sample at '10ns'" in error for error in result.errors))
        self.assertEqual(len(result.snapshots), 1)

    def test_rejects_unsupported_motion_coordinate_frame(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")
        edited = copy.deepcopy(simir)
        edited["nodes"][0]["motion"]["coordinate_frame"] = "camera_frame"

        result = expand_motion_snapshots(edited)

        self.assertFalse(result.success)
        self.assertTrue(any("coordinate_frame 'camera_frame' is not supported" in error for error in result.errors))

    def test_rejects_linear_interpolation_policy(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")
        edited = copy.deepcopy(simir)
        edited["nodes"][0]["motion"]["interpolation_policy"] = "linear"

        result = expand_motion_snapshots(edited)

        self.assertFalse(result.success)
        self.assertTrue(any("interpolation_policy 'linear' is not supported" in error for error in result.errors))

    def test_rejects_unsupported_relation_inheritance_policy(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")
        edited = copy.deepcopy(simir)
        edited["relations"][9]["motion_inheritance"] = "interpolate_contact"

        result = expand_motion_snapshots(edited)

        self.assertFalse(result.success)
        self.assertTrue(any("motion_inheritance 'interpolate_contact' is not supported" in error for error in result.errors))

    def test_rejects_containment_relation_drift_for_moving_container(self):
        simir = self.load_fixture("dynamic_body_packaged_fruit.simir.json")
        edited = copy.deepcopy(simir)
        for frame in edited["frames"]:
            if frame["id"] == "frame_fruit":
                frame["parent"] = "world"
                frame["transform"]["translation"] = [0, 0, 3]
                break

        result = expand_motion_snapshots(edited, requested_times=[{"value": 20, "unit": "ns"}])

        self.assertFalse(result.success)
        self.assertTrue(
            any("rel_fruit_inside_bag" in error and "does not preserve relative frame offset" in error for error in result.errors),
            result.errors,
        )

    def absolute_translation(self, frames, frame_id):
        frame = frames[frame_id]
        local = frame["transform"]["translation"]
        parent = frame.get("parent")
        if not parent:
            return local
        parent_abs = self.absolute_translation(frames, parent)
        return [round(parent_abs[index] + local[index], 10) for index in range(3)]


if __name__ == "__main__":
    unittest.main()
