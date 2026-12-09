"""Tests for paper-to-twin grounding and measurement attachment."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from paper_grounding import attach_measurement_artifacts, paper_to_twin_record


def _coverage_record() -> dict:
    return {
        "key": "rflens_5ghz",
        "paper_file": "rflens_mobicom2022.pdf",
        "canonical": {
            "schema_version": "1.0.0",
            "physics_domain": "rf",
            "unit_cell": {"width_mm": 24.0, "height_mm": 24.0},
            "layers": [
                {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
                {"name": "substrate", "role": "dielectric", "material": "F4B", "thickness_mm": 3.0, "eps_r": 2.65},
            ],
            "pattern": "patch",
            "pattern_params": {"slot_type": "C_shaped"},
            "frequency": {"center_ghz": 5.5},
            "outputs": ["S11", "S21"],
            "design_flags": {"reconfigurable": True, "is_unit_cell": True},
            "application_context": {"task_type": "coverage", "objective": "Indoor WiFi coverage steering"},
            "control_loop": {"closed_loop": False, "control_target": "PIN diode states", "update_policy": "static"},
            "deployment": {"environment_type": "indoor_room", "mounting_surface": "wall"},
            "provenance": {"paper_source": "RFlens_MobiCom2022"},
        },
    }


class PaperGroundingTests(unittest.TestCase):
    def test_paper_to_twin_record_adds_twin_metadata(self) -> None:
        result = paper_to_twin_record(_coverage_record(), scene_ref="office_10x8_5g8")
        canonical = result["canonical"]
        surface = result["surface_instance"]

        self.assertEqual(canonical["digital_twin"]["scene_ref"], "office_10x8_5g8")
        self.assertEqual(canonical["digital_twin"]["scene_kind"], "room")
        self.assertEqual(canonical["digital_twin"]["twin_format"], "metaclaw_twin_v1")
        self.assertEqual(canonical["deployment"]["mounting_surface"], "wall")
        self.assertEqual(surface["scene_ref"], "office_10x8_5g8")
        self.assertEqual(surface["mount_surface"], "wall")
        self.assertEqual(surface["rows"], 8)
        self.assertEqual(surface["cols"], 8)
        self.assertEqual(result["validation_errors"], [])

    def test_attach_measurement_artifacts_parses_touchstone_and_delta(self) -> None:
        record = _coverage_record()
        with tempfile.TemporaryDirectory() as tmp:
            s2p_path = Path(tmp) / "rflens_measured.s2p"
            s2p_path.write_text(
                "\n".join(
                    [
                        "# GHZ S DB R 50",
                        "5.0 -7.0 0 -1.5 0 -1.5 0 -7.0 0",
                        "5.5 -12.0 0 -0.8 0 -0.8 0 -12.0 0",
                        "6.0 -8.5 0 -1.2 0 -1.2 0 -8.5 0",
                    ]
                ),
                encoding="utf-8",
            )

            result = attach_measurement_artifacts(
                record,
                [str(s2p_path)],
                simulation_summary={"resonance_freq_ghz": 5.4, "min_S11_db": -10.0},
            )

        canonical = result["canonical"]
        measurement = canonical["measurement"]
        provenance = canonical["provenance"]
        ref = measurement["measurement_files"][0]

        self.assertIn("touchstone", measurement["artifact_types"])
        self.assertIn("VNA", measurement["instrument_types"])
        self.assertTrue(measurement["measured"])
        self.assertIn(ref, measurement["artifact_summaries"])
        self.assertIn(ref, provenance["measurement_files"])
        self.assertIn(ref, provenance["sim_to_real_delta"])
        delta = provenance["sim_to_real_delta"][ref]
        self.assertAlmostEqual(delta["resonance_freq_error_ghz"], 0.1, places=6)
        self.assertAlmostEqual(delta["min_S11_error_db"], -2.0, places=6)
        self.assertEqual(result["validation_errors"], [])


if __name__ == "__main__":
    unittest.main()
