from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from simulation.validation.report_storage import read_report, canonical_report_path
from validation.hfss_manual_review_regression import HFSS_MANUAL_REVIEW_CODES, run_hfss_manual_review_regression


class HfssManualReviewRegressionTests(unittest.TestCase):
    def test_manual_review_regression_covers_lowerable_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            output_dir = Path(tmp) / "manual_review_regression"

            report = run_hfss_manual_review_regression(output_dir=output_dir, report_path=report_path, clean_output=False)

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["lowerable_case_count"], 9)
            self.assertEqual(report["failed_cases"], [])
            self.assertTrue(canonical_report_path(report_path).is_file())
            self.assertEqual(read_report(report_path)["lowerable_case_count"], 9)

            cases = {case["name"]: case for case in report["cases"]}
            self.assertIn("weighted_source_group_far_field", cases)
            self.assertIn("lumped_port_touchstone", cases)
            self.assertIn("wave_port_touchstone", cases)
            self.assertIn("body_material_grid_near_field_explicit_grid", cases)
            self.assertIn("dynamic_body_packaging_static_snapshot_with_motion_warning", cases)
            self.assertIn("dynamic_body_packaging_expanded_snapshot_without_motion_warning", cases)
            self.assertEqual(cases["patch_baseline_sources_boundaries_far_field"]["manual_review_codes_present"], [])
            self.assertIn("hfss_far_field_source_group_weighted_auto_export", cases["weighted_source_group_far_field"]["loss_codes"])
            self.assertIn("hfss_lumped_port_auto_sheet", cases["lumped_port_touchstone"]["loss_codes"])
            self.assertIn("hfss_wave_port_auto_sheet", cases["wave_port_touchstone"]["loss_codes"])
            self.assertIn("hfss_near_field_volume_auto_export", cases["near_field_volume"]["loss_codes"])
            body_grid_case = cases["body_material_grid_near_field_explicit_grid"]
            self.assertIn("hfss_near_field_volume_auto_export", body_grid_case["loss_codes"])
            self.assertIn("hfss_mesh_length_auto_refinement", body_grid_case["loss_codes"])
            self.assertNotIn("hfss_near_field_volume_grid_inferred", body_grid_case["loss_codes"])
            dynamic_case = cases["dynamic_body_packaging_static_snapshot_with_motion_warning"]
            self.assertIn("hfss_near_field_volume_auto_export", dynamic_case["loss_codes"])
            self.assertIn("hfss_mesh_length_auto_refinement", dynamic_case["loss_codes"])
            self.assertIn("unsupported_node_motion", dynamic_case["loss_codes"])
            self.assertNotIn("hfss_near_field_volume_grid_inferred", dynamic_case["loss_codes"])
            expanded_case = cases["dynamic_body_packaging_expanded_snapshot_without_motion_warning"]
            self.assertIn("hfss_near_field_volume_auto_export", expanded_case["loss_codes"])
            self.assertIn("hfss_mesh_length_auto_refinement", expanded_case["loss_codes"])
            self.assertNotIn("unsupported_node_motion", expanded_case["loss_codes"])
            self.assertNotIn("hfss_near_field_volume_grid_inferred", expanded_case["loss_codes"])

            for case in report["cases"]:
                if case["kind"] != "lowerable":
                    continue
                forbidden = set(case["forbidden_manual_review_codes"])
                self.assertFalse(forbidden.intersection(case["loss_codes"]), case["name"])

    def test_manual_review_regression_covers_expected_manual_review_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_hfss_manual_review_regression(
                output_dir=Path(tmp) / "manual_review_regression",
                report_path=None,
                clean_output=False,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["manual_review_case_count"], 6)
            cases = {case["name"]: case for case in report["cases"] if case["kind"] == "manual_review"}
            self.assertEqual(
                set(cases),
                {
                    "invalid_far_field_source_context",
                    "touchstone_without_lowerable_ports",
                    "invalid_sparameter_csv_report",
                    "incomplete_lumped_port",
                    "unsupported_periodic_boundary",
                    "unsupported_volume_output",
                },
            )
            source_context_case = cases["invalid_far_field_source_context"]
            self.assertIn("hfss_far_field_source_context_unsupported", source_context_case["loss_codes"])
            self.assertNotIn("hfss_far_field_output_manual_review", source_context_case["loss_codes"])
            for case in cases.values():
                expected = set(case["expected_manual_review_codes"])
                forbidden = set(case["forbidden_auto_codes"])
                self.assertTrue(expected.issubset(case["loss_codes"]), case["name"])
                self.assertFalse(forbidden.intersection(case["loss_codes"]), case["name"])

    def test_manual_review_code_inventory_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_hfss_manual_review_regression(
                output_dir=Path(tmp) / "manual_review_regression",
                report_path=None,
                clean_output=False,
            )

            self.assertEqual(set(report["manual_review_codes"]), HFSS_MANUAL_REVIEW_CODES)


if __name__ == "__main__":
    unittest.main()
