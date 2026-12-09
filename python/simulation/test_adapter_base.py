from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters import AdapterCapability, AdapterLossSeverity, assess_simir_against_capability  # noqa: E402


class AdapterBaseTest(unittest.TestCase):
    def load_fixture(self, name: str):
        path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / name
        return json.loads(path.read_text(encoding="utf-8"))

    def test_supported_capability_accepts_patch_fixture(self):
        simir = self.load_fixture("object_patch.simir.json")
        capability = AdapterCapability(
            adapter_id="unit_hfss_like",
            display_name="Unit HFSS-like translator",
            solver_family="hfss",
            physics_domains=["em"],
            geometry_kinds=["box", "plane"],
            material_domains=["em", "thermal"],
            study_types=["fem_frequency_domain"],
            output_formats=["touchstone", "json", "csv"],
        )

        assessment = assess_simir_against_capability(simir, capability)
        self.assertTrue(assessment.compatible)
        self.assertEqual(assessment.losses, [])

    def test_reports_unsupported_geometry_and_study_without_execution(self):
        simir = self.load_fixture("multi_object_packaged_fruit.simir.json")
        capability = AdapterCapability(
            adapter_id="unit_minimal",
            display_name="Unit minimal translator",
            solver_family="minimal",
            physics_domains=["em"],
            geometry_kinds=["box"],
            material_domains=["em"],
            study_types=["frequency_domain"],
            output_formats=["json"],
        )

        assessment = assess_simir_against_capability(simir, capability)
        self.assertFalse(assessment.compatible)
        codes = [loss.code for loss in assessment.losses]
        self.assertIn("unsupported_geometry", codes)
        self.assertIn("unsupported_study_type", codes)
        self.assertTrue(any(loss.severity == AdapterLossSeverity.ERROR for loss in assessment.losses))

    def test_reports_schema_errors_as_adapter_losses(self):
        simir = self.load_fixture("object_patch.simir.json")
        simir["nodes"][0]["frame"] = "missing_frame"
        capability = AdapterCapability(
            adapter_id="unit_any",
            display_name="Unit any translator",
            solver_family="unit",
            physics_domains=["em"],
            geometry_kinds=["box", "plane"],
            material_domains=["em"],
            study_types=["frequency_domain"],
            output_formats=["touchstone"],
        )

        assessment = assess_simir_against_capability(simir, capability)
        self.assertFalse(assessment.compatible)
        self.assertIn("invalid_simir", [loss.code for loss in assessment.losses])

    def test_reports_node_motion_without_execution(self):
        simir = self.load_fixture("object_patch.simir.json")
        simir["nodes"][0]["motion"] = {
            "kind": "trajectory",
            "samples": [
                {"time": {"value": 0, "unit": "ns"}, "translation": [0, 0, 0]},
                {"time": {"value": 25, "unit": "ns"}, "translation": [2, 0, 0]},
            ],
            "snapshot_policy": "translate_initial_frame_only",
        }
        capability = AdapterCapability(
            adapter_id="unit_static_solver",
            display_name="Unit static translator",
            solver_family="unit",
            physics_domains=["em"],
            geometry_kinds=["box", "plane"],
            material_domains=["em", "thermal"],
            study_types=["fem_frequency_domain"],
            output_formats=["touchstone", "json", "csv"],
        )

        assessment = assess_simir_against_capability(simir, capability)

        self.assertTrue(assessment.compatible)
        motion_losses = [loss for loss in assessment.losses if loss.code == "unsupported_node_motion"]
        self.assertEqual(len(motion_losses), 1)
        self.assertEqual(motion_losses[0].severity, AdapterLossSeverity.WARNING)
        self.assertEqual(motion_losses[0].unsupported_value["sample_count"], 2)


if __name__ == "__main__":
    unittest.main()
