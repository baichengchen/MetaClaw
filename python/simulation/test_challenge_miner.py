"""Tests for deterministic paper challenge mining."""

from __future__ import annotations

from metaclaw_core.yaml_io import loads, dumps
import copy
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from challenge_miner import build_challenge_entry, build_index_from_directory


def _coverage_skill() -> dict:
    return {
        "label": "RFlens 5 GHz",
        "paper_title": "RFlens: Reconfigurable Intelligent Surface as a Flat Lens",
        "paper_file": "rflens_mobicom2022.pdf",
        "description": "Indoor WiFi coverage steering with a wall-mounted RIS transmitarray.",
        "canonical": {
            "physics_domain": "rf",
            "unit_cell": {"width_mm": 24.0, "height_mm": 24.0},
            "layers": [
                {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
                {"name": "substrate", "role": "dielectric", "material": "F4B", "thickness_mm": 3.0, "eps_r": 2.65},
            ],
            "pattern": "patch",
            "frequency": {"center_ghz": 5.5},
            "outputs": ["S11", "S21"],
            "design_flags": {"reconfigurable": True},
            "application_context": {"task_type": "coverage", "objective": "Indoor WiFi coverage steering"},
            "control_loop": {"closed_loop": False, "control_target": "PIN diode states", "update_policy": "static"},
            "fabrication": {"fabricated": True, "process": "pcb"},
            "measurement": {"measured": True, "instrument_types": ["VNA"]},
            "deployment": {"mounting_surface": "wall", "environment_type": "indoor_room"},
        },
    }


def _foundation_sensing_skill() -> dict:
    return {
        "label": "Wearable Glucose",
        "paper_title": "Foundation RF Sensing for Wearable Glucose Monitoring",
        "paper_file": "glucose_sensys2024.pdf",
        "canonical": {
            "physics_domain": "rf",
            "unit_cell": {"width_mm": 12.0, "height_mm": 12.0},
            "layers": [
                {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
                {"name": "substrate", "role": "dielectric", "material": "Rogers RO4350B", "thickness_mm": 0.8, "eps_r": 3.66},
            ],
            "pattern": "patch",
            "frequency": {"center_ghz": 60.0},
            "outputs": ["S11", "phase_S11"],
            "application_context": {"task_type": "health_sensing", "objective": "On-body glucose estimation"},
            "modality": {"primary": "mmwave", "data_sources": ["synthetic_em_sweeps", "VNA_trace"]},
            "model_stack": {
                "family": "foundation_model",
                "backbone": "transformer",
                "deployment_target": "npu",
                "synthetic_data": True,
            },
            "measurement": {"measured": True, "instrument_types": ["VNA"]},
            "deployment": {"environment_type": "on_body", "mounting_surface": "body", "real_world_validated": True},
        },
    }


class ChallengeMinerTests(unittest.TestCase):
    def test_real_structured_pattern_is_classified_without_changing_the_handoff(self) -> None:
        profile = loads((THIS_DIR / "skills" / "polar_srr_flowform.yaml").read_text(encoding="utf-8"))
        original = copy.deepcopy(profile)
        pattern = profile["canonical"]["pattern"]
        self.assertEqual(pattern["family"], "split_ring_resonator")
        self.assertIsInstance(pattern["boolean_sequence"], list)
        entry = build_challenge_entry({"title": "Structured geometry", "canonical": {"pattern": pattern}})
        self.assertEqual(entry["category"], "metasurface_design")
        self.assertIn("non-trivial pattern definition", entry["classification_reasons"])
        # The complete runtime profile caused the actual startup traceback.
        self.assertEqual(build_challenge_entry(profile)["title"], profile["label"])
        self.assertEqual(profile, original)

    def test_empty_or_malformed_patterns_do_not_crash_or_claim_pattern_evidence(self) -> None:
        for pattern in (
            None, "", "none", " NONE ", {}, [], ["patch"], True, False, 1,
            {"family": None}, {"family": ""}, {"family": "none"}, {"family": " NONE "},
            {"family": {"name": "patch"}}, {"family": ["patch"]}, {"w_mm": 0.4},
        ):
            with self.subTest(pattern=pattern):
                entry = build_challenge_entry({"canonical": {"pattern": pattern}})
                self.assertEqual(entry["category"], "other")
                self.assertNotIn("non-trivial pattern definition", entry["classification_reasons"])

    def test_legacy_named_pattern_retains_design_classification(self) -> None:
        for pattern in ("patch", "split_ring", " strip "):
            with self.subTest(pattern=pattern):
                entry = build_challenge_entry({"canonical": {"pattern": pattern}})
                self.assertEqual(entry["category"], "metasurface_design")
                self.assertIn("non-trivial pattern definition", entry["classification_reasons"])

    def test_directory_index_accepts_structured_and_legacy_pattern_profiles_together(self) -> None:
        profile = (THIS_DIR / "skills" / "polar_srr_flowform.yaml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "structured.yaml").write_text(profile, encoding="utf-8")
            (root / "legacy.json").write_text(dumps(_coverage_skill()), encoding="utf-8")
            entries = build_index_from_directory(root)
        self.assertEqual(len(entries), 2)
        self.assertEqual(
            {entry["title"] for entry in entries},
            {loads(profile)["label"], _coverage_skill()["paper_title"]},
        )

    def test_coverage_skill_maps_to_coverage_optimization(self) -> None:
        entry = build_challenge_entry(_coverage_skill())
        self.assertEqual(entry["category"], "coverage_optimization")
        self.assertEqual(entry["metaclaw_relevance"], "high")
        self.assertIn("coverage", entry["challenge_summary"].lower())
        self.assertIn("scene_agent", entry["metaclaw_tool"])

    def test_foundation_sensing_skill_keeps_rf_primary_and_llm_secondary(self) -> None:
        entry = build_challenge_entry(_foundation_sensing_skill())
        self.assertEqual(entry["category"], "rf_sensing")
        self.assertIn("on_device_llm", entry["secondary_categories"])
        self.assertEqual(entry["metaclaw_relevance"], "high")

    def test_build_index_from_directory_ignores_non_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "valid.yaml").write_text(dumps(_coverage_skill()), encoding="utf-8")
            (root / "notes.yaml").write_text(dumps({"hello": "world"}), encoding="utf-8")
            entries = build_index_from_directory(root)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["title"], "RFlens: Reconfigurable Intelligent Surface as a Flat Lens")


if __name__ == "__main__":
    unittest.main()
