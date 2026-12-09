from __future__ import annotations

from metaclaw_core import yaml_io
import shutil
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validation.cross_solver import run_cross_solver_validation  # noqa: E402


class CrossSolverValidationTest(unittest.TestCase):
    def test_current_yaml_fixtures_preserve_physics_and_select_owned_output_format(self):
        root = REPO_ROOT / "src/agents/ir/fixtures"
        for name in ("multi_object_packaged_fruit", "scene_office_ris"):
            with self.subTest(fixture=name):
                expected = yaml_io.loads((root / f"{name}.simir.json").read_bytes())
                for study in expected["studies"]:
                    for output in study.get("outputs", []):
                        if output.get("format") == "json":
                            output["format"] = "yaml"
                self.assertEqual(yaml_io.loads((root / f"{name}.simir.yaml").read_bytes()), expected)

    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_cross_solver_validation"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def test_fixture_validation_runs_adapters_and_reports_gaps(self):
        report = run_cross_solver_validation(
            output_dir=self.tmp_root / "artifacts",
            report_path=self.tmp_root / "cross_solver_report.json",
            load_sionna_scene=False,
        )

        self.assertTrue(report["success"])
        self.assertEqual(report["fixture_count"], 5)
        self.assertEqual(report["adapter_count"], 2)
        self.assertGreaterEqual(report["translated_adapter_runs"], 4)
        self.assertTrue(Path(report["report_path"]).is_file())

        fixtures = {item["fixture_id"]: item for item in report["fixtures"]}
        for name in ("multi_object_packaged_fruit", "scene_office_ris"):
            self.assertEqual(Path(fixtures[f"fixture_{name}"]["fixture"]).name, f"{name}.simir.yaml")
        patch_hfss = self.adapter_result(fixtures["fixture_object_patch"], "hfss_pyaedt")
        self.assertEqual(patch_hfss["status"], "translated")
        self.assertTrue(all(check["success"] for check in patch_hfss["artifact_checks"]))
        patch_hfss_loss_codes = [loss["code"] for loss in patch_hfss["losses"]]
        self.assertNotIn("hfss_excitation_manual_review", patch_hfss_loss_codes)
        self.assertIn("hfss_floquet_auto_port_sheet", patch_hfss_loss_codes)
        self.assertIn("hfss_periodic_auto_boundary_sheets", patch_hfss_loss_codes)
        self.assertIn("hfss_radiation_covered_by_floquet_port", patch_hfss_loss_codes)
        self.assertIn("hfss_sparameter_touchstone_auto_export", patch_hfss_loss_codes)
        self.assertIn("hfss_far_field_csv_auto_export", patch_hfss_loss_codes)
        self.assertNotIn("hfss_far_field_output_manual_review", patch_hfss_loss_codes)
        self.assertEqual(patch_hfss_loss_codes.count("hfss_boundary_manual_review"), 0)
        patch_manifest_artifact = next(artifact for artifact in patch_hfss["artifacts"] if artifact["kind"] == "manifest")
        patch_manifest = yaml_io.loads(Path(patch_manifest_artifact["path"]).read_text(encoding="utf-8"))
        patch_exports = {item["kind"]: item for item in patch_manifest["output_exports"]}
        self.assertEqual(set(patch_exports), {"sparameter_touchstone", "far_field_csv"})
        self.assertEqual(patch_exports["sparameter_touchstone"]["format"], "touchstone")
        self.assertEqual(patch_exports["far_field_csv"]["format"], "csv")

        scene_sionna = self.adapter_result(fixtures["fixture_scene_office_ris"], "sionna_rt")
        self.assertEqual(scene_sionna["status"], "translated")
        self.assertTrue(any(loss["code"] == "sionna_ris_passive_geometry" for loss in scene_sionna["losses"]))

        fruit_hfss = self.adapter_result(fixtures["fixture_multi_object_packaged_fruit"], "hfss_pyaedt")
        self.assertEqual(fruit_hfss["status"], "translated")
        fruit_hfss_loss_codes = [loss["code"] for loss in fruit_hfss["losses"]]
        self.assertNotIn("unsupported_geometry", fruit_hfss_loss_codes)
        self.assertNotIn("hfss_boundary_manual_review", fruit_hfss_loss_codes)
        self.assertNotIn("hfss_excitation_manual_review", fruit_hfss_loss_codes)
        self.assertNotIn("unsupported_output_format", fruit_hfss_loss_codes)
        self.assertIn("hfss_near_field_volume_auto_export", fruit_hfss_loss_codes)
        manifest_artifact = next(artifact for artifact in fruit_hfss["artifacts"] if artifact["kind"] == "manifest")
        manifest = yaml_io.loads(Path(manifest_artifact["path"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["output_exports"][0]["kind"], "near_field_volume")
        self.assertEqual(manifest["output_exports"][0]["format"], "volume")

        body_hfss = self.adapter_result(fixtures["fixture_body_material_grid"], "hfss_pyaedt")
        self.assertEqual(body_hfss["status"], "translated")
        body_hfss_loss_codes = [loss["code"] for loss in body_hfss["losses"]]
        self.assertIn("hfss_near_field_volume_auto_export", body_hfss_loss_codes)
        self.assertNotIn("hfss_near_field_volume_grid_inferred", body_hfss_loss_codes)
        self.assertTrue(
            any(loss["code"] == "unsupported_material_domain" and loss["severity"] == "warning" for loss in body_hfss["losses"])
        )
        body_manifest_artifact = next(artifact for artifact in body_hfss["artifacts"] if artifact["kind"] == "manifest")
        body_manifest = yaml_io.loads(Path(body_manifest_artifact["path"]).read_text(encoding="utf-8"))
        body_exports = {item["kind"]: item for item in body_manifest["output_exports"]}
        self.assertEqual(body_exports["near_field_volume"]["grid_samples"], [9, 7, 5])
        self.assertFalse(body_exports["near_field_volume"]["inferred_grid"])

        dynamic_hfss = self.adapter_result(fixtures["fixture_dynamic_body_packaged_fruit"], "hfss_pyaedt")
        self.assertEqual(dynamic_hfss["status"], "translated")
        dynamic_loss_codes = [loss["code"] for loss in dynamic_hfss["losses"]]
        self.assertIn("unsupported_node_motion", dynamic_loss_codes)
        self.assertIn("hfss_near_field_volume_auto_export", dynamic_loss_codes)
        self.assertNotIn("hfss_near_field_volume_grid_inferred", dynamic_loss_codes)
        self.assertNotIn("hfss_excitation_manual_review", dynamic_loss_codes)
        self.assertNotIn("hfss_boundary_manual_review", dynamic_loss_codes)
        dynamic_manifest_artifact = next(artifact for artifact in dynamic_hfss["artifacts"] if artifact["kind"] == "manifest")
        dynamic_manifest = yaml_io.loads(Path(dynamic_manifest_artifact["path"]).read_text(encoding="utf-8"))
        dynamic_exports = {item["kind"]: item for item in dynamic_manifest["output_exports"]}
        self.assertEqual(dynamic_exports["near_field_volume"]["grid_samples"], [11, 9, 5])
        self.assertFalse(dynamic_exports["near_field_volume"]["inferred_grid"])
        self.assertTrue(report["all_preferred_supported"])

    def test_live_sionna_scene_load_check_is_recorded_when_enabled(self):
        report = run_cross_solver_validation(
            output_dir=self.tmp_root / "artifacts_live",
            report_path=self.tmp_root / "cross_solver_report_live.json",
            load_sionna_scene=True,
        )
        fixtures = {item["fixture_id"]: item for item in report["fixtures"]}
        scene_sionna = self.adapter_result(fixtures["fixture_scene_office_ris"], "sionna_rt")
        live_checks = [check for check in scene_sionna["artifact_checks"] if check["kind"] == "sionna_load_scene"]
        self.assertEqual(len(live_checks), 1)
        if live_checks[0].get("status") != "skipped_unavailable":
            self.assertTrue(live_checks[0]["success"])
            self.assertGreaterEqual(live_checks[0].get("scene_object_count", 0), 1)
            self.assertEqual(live_checks[0].get("lifecycle_cleanup"), "complete")

    def adapter_result(self, fixture, adapter_id):
        for item in fixture["adapters"]:
            if item["adapter_id"] == adapter_id:
                return item
        self.fail(f"Adapter {adapter_id} missing from fixture {fixture['fixture_id']}")


if __name__ == "__main__":
    unittest.main()
