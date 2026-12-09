"""No-launch integration tests for the HFSS modeler's catalog gate."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import modeler  # noqa: E402
from modules.skill_profiles import SkillProfileValidationError  # noqa: E402


class HfssModelerCatalogGateTests(unittest.TestCase):
    def test_load_skills_uses_strict_catalog_and_filters_other_engines(self) -> None:
        catalog = {
            "direct": {
                "key": "direct",
                "engine": "hfss",
                "status": "planned",
                "implemented": False,
                "ui_enabled": False,
            },
            "llm": {"key": "llm", "engine": "llm_hfss"},
            "tmm": {"key": "tmm", "engine": "tmm"},
        }
        instance = modeler.HFSSModeler.__new__(modeler.HFSSModeler)
        with patch.object(modeler, "load_skill_profiles", return_value=catalog) as loader:
            loaded = instance._load_skills()

        loader.assert_called_once_with(modeler.SKILLS_DIR)
        self.assertEqual(["direct"], list(loaded))
        self.assertEqual(
            str(modeler.SKILLS_DIR / "direct.yaml"),
            loaded["direct"]["skill_file"],
        )

    def test_strict_catalog_errors_propagate(self) -> None:
        instance = modeler.HFSSModeler.__new__(modeler.HFSSModeler)
        expected = SkillProfileValidationError(["broken.json: duplicate JSON key 'key'"])
        with patch.object(modeler, "load_skill_profiles", side_effect=expected):
            with self.assertRaises(SkillProfileValidationError) as caught:
                instance._load_skills()
        self.assertIs(expected, caught.exception)

    def test_planned_placeholder_and_concept_skills_cannot_start_hfss(self) -> None:
        instance = modeler.HFSSModeler()
        blocked = {
            "automs": "placeholder",
            "rflens": "placeholder",
            "automs_77ghz": "planned",
            "rf_latching_retroreflector_button": "concept",
        }
        for key, expected_status in blocked.items():
            with self.subTest(skill=key):
                logs: list[str] = []
                with patch.object(
                    instance,
                    "start_hfss",
                    side_effect=AssertionError("HFSS launch must not be attempted"),
                ):
                    result = instance.model_unit_cell(key, None, logs.append)
                self.assertFalse(result["success"])
                self.assertEqual("hfss_skill_not_production", result["error_code"])
                self.assertEqual(expected_status, result["skill_status"])
                self.assertIn("Only validated production skills", result["error"])
                self.assertEqual([result["error"]], logs)

    def test_all_three_production_flags_are_required(self) -> None:
        instance = modeler.HFSSModeler()
        production = instance.get_skill("millimirror")
        self.assertIsNone(instance._production_gate_error(production))

        for field, value in (
            ("status", "planned"),
            ("implemented", False),
            ("ui_enabled", False),
        ):
            with self.subTest(field=field):
                tampered = copy.deepcopy(production)
                tampered[field] = value
                error = instance._production_gate_error(tampered)
                self.assertIsNotNone(error)
                self.assertEqual("hfss_skill_not_production", error["error_code"])

    def test_actual_modeler_catalog_excludes_llm_hfss_and_tmm(self) -> None:
        instance = modeler.HFSSModeler()
        self.assertNotIn("capacitive_touch_sensor", instance._skills)
        self.assertNotIn("metabioliq_60ghz", instance._skills)
        self.assertIn("millimirror", instance._skills)
        self.assertIn("automs", instance._skills)


if __name__ == "__main__":
    unittest.main()
