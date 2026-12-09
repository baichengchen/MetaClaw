from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from simir import validate_simir


class SimIRFixtureTests(unittest.TestCase):
    def test_yaml_output_format_is_admitted_and_unknown_format_remains_rejected(self) -> None:
        fixture_path = REPO_ROOT / "src/agents/ir/fixtures/multi_object_packaged_fruit.simir.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.assertEqual(validate_simir(payload), [])
        output = payload["studies"][0]["outputs"][0]
        output["format"] = "yaml"
        self.assertEqual(validate_simir(payload), [])
        output["format"] = "unregistered-format"
        errors = validate_simir(payload)
        self.assertTrue(any("studies[0].outputs[0].format:" in error and "not one of" in error for error in errors))

    def test_all_golden_fixtures_validate(self) -> None:
        fixture_dir = REPO_ROOT / "src" / "agents" / "ir" / "fixtures"
        fixtures = sorted(fixture_dir.glob("*.simir.json"))

        self.assertGreaterEqual(len(fixtures), 5)
        for fixture in fixtures:
            with self.subTest(fixture=fixture.name):
                payload = json.loads(fixture.read_text(encoding="utf-8"))
                self.assertEqual(validate_simir(payload), [])

    def test_fixture_catalog_covers_object_multi_object_and_scene_levels(self) -> None:
        fixture_dir = REPO_ROOT / "src" / "agents" / "ir" / "fixtures"
        fixture_names = {path.name for path in fixture_dir.glob("*.simir.json")}

        self.assertIn("object_patch.simir.json", fixture_names)
        self.assertIn("multi_object_packaged_fruit.simir.json", fixture_names)
        self.assertIn("scene_office_ris.simir.json", fixture_names)
        self.assertIn("body_material_grid.simir.json", fixture_names)
        self.assertIn("dynamic_body_packaged_fruit.simir.json", fixture_names)

    def test_frequency_sweep_contract_accepts_declared_output_reference(self) -> None:
        fixture_path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        study = payload["studies"][0]
        study["frequency_sweeps"] = [
            {
                "name": "Sweep1",
                "start": {"value": 5.6, "unit": "GHz"},
                "stop": {"value": 6.0, "unit": "GHz"},
                "points": 9,
                "sweep_type": "Interpolating",
                "save_fields": True,
            }
        ]
        study["outputs"].append(
            {
                "kind": "s_parameters",
                "target": "S11",
                "format": "csv",
                "properties": {
                    "report_name": "Patch_S11_Sweep1",
                    "expression": "dB(S(1,1))",
                    "setup_sweep": "Sweep1",
                },
            }
        )

        self.assertEqual(validate_simir(payload), [])

    def test_frequency_sweep_contract_rejects_bad_range_duplicate_and_missing_reference(self) -> None:
        fixture_path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        study = payload["studies"][0]
        study["frequency_sweeps"] = [
            {
                "name": "Sweep1",
                "start": {"value": 6.0, "unit": "GHz"},
                "stop": {"value": 5.6, "unit": "GHz"},
                "points": 9,
            },
            {
                "name": "Sweep1",
                "start": {"value": 5.6, "unit": "GHz"},
                "stop": {"value": 6.0, "unit": "MHz"},
                "points": 9,
            },
        ]
        study["outputs"].append(
            {
                "kind": "s_parameters",
                "target": "S11",
                "format": "csv",
                "properties": {
                    "report_name": "Patch_S11_MissingSweep",
                    "expression": "dB(S(1,1))",
                    "setup_sweep": "MissingSweep",
                },
            }
        )

        errors = validate_simir(payload)

        self.assertTrue(any("frequency_sweeps[0].stop must be greater than start" in item for item in errors))
        self.assertTrue(any("frequency_sweeps[1].name duplicates frequency sweep 'Sweep1'" in item for item in errors))
        self.assertTrue(any("frequency_sweeps[1].start and stop must use the same unit" in item for item in errors))
        self.assertTrue(any("setup_sweep references missing frequency sweep 'MissingSweep'" in item for item in errors))

    def test_material_frequency_range_accepts_covered_study_and_sweep(self) -> None:
        fixture_path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        substrate = next(material for material in payload["materials"] if material["id"] == "mat_fr4")
        substrate["domains"]["em"]["relative_permittivity"]["valid_range"] = {
            "frequency": {
                "start": {"value": 5.0, "unit": "GHz"},
                "stop": {"value": 6.2, "unit": "GHz"},
            }
        }
        study = payload["studies"][0]
        study["frequency_sweeps"] = [
            {
                "name": "CoveredSweep",
                "start": {"value": 5.6, "unit": "GHz"},
                "stop": {"value": 6.0, "unit": "GHz"},
                "points": 9,
            }
        ]

        self.assertEqual(validate_simir(payload), [])

    def test_material_frequency_range_rejects_out_of_range_named_sweep(self) -> None:
        fixture_path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        substrate = next(material for material in payload["materials"] if material["id"] == "mat_fr4")
        substrate["domains"]["em"]["relative_permittivity"]["valid_range"] = {
            "frequency": {
                "start": {"value": 2.4, "unit": "GHz"},
                "stop": {"value": 2.5, "unit": "GHz"},
            }
        }
        study = payload["studies"][0]
        study["frequency"] = {"value": 2.45, "unit": "GHz"}
        study["frequency_sweeps"] = [
            {
                "name": "WideSweep",
                "start": {"value": 2.4, "unit": "GHz"},
                "stop": {"value": 2.6, "unit": "GHz"},
                "points": 9,
            }
        ]

        errors = validate_simir(payload)

        self.assertTrue(
            any(
                "frequency request frequency_sweeps[0] WideSweep" in item
                and "material 'mat_fr4' EM property 'relative_permittivity'" in item
                for item in errors
            ),
            errors,
        )
        self.assertFalse(any("frequency request frequency (" in item for item in errors), errors)


if __name__ == "__main__":
    unittest.main()
