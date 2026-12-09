from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class CadGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Either kernel serves: USD BRep through metaclaw_core.geometry, or CadQuery.
        sys.path.insert(0, str(HERE.parent))
        from metaclaw_core.geometry import GeometryService

        if GeometryService().available():
            return
        try:
            import cadquery  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on local optional engine install
            raise unittest.SkipTest(f"No CAD kernel is installed: {exc}") from exc

    def test_generic_button_keeps_plain_geometry(self) -> None:
        from cad_generator import generate_basic_shape

        with tempfile.TemporaryDirectory(prefix="metaclaw-cad-generic-") as tmp:
            result = generate_basic_shape(
                shape="button",
                description="plain button actuator",
                name="plain_button",
                output_root=tmp,
            )

            self.assertEqual(result["shape"], "button")
            self.assertFalse(result["enhanced_geometry"])
            self.assertEqual(result["enhancement"], "")
            self.assertEqual(result["features"], [])
            self.assertNotIn("preview_file", result)
            self.assertNotIn("top_preview_file", result)
            self.assertTrue(Path(result["step_file"]).is_file())
            self.assertTrue(Path(result["stl_file"]).is_file())

    def test_rf_latching_button_gets_mechanism_and_retro_reflector_features(self) -> None:
        from cad_generator import generate_basic_shape

        description = (
            "60 GHz retro-reflective latching button with Van Atta metasurface top "
            "and range-spectrum state signatures"
        )
        with tempfile.TemporaryDirectory(prefix="metaclaw-cad-rf-button-") as tmp:
            result = generate_basic_shape(
                shape="button",
                description=description,
                name="rf_latching_button",
                output_root=tmp,
            )

            self.assertEqual(result["shape"], "button")
            self.assertTrue(result["enhanced_geometry"])
            self.assertEqual(result["enhancement"], "rf_latching_button_mechanism_retro_reflector_top")
            self.assertEqual(result["geometry_profile"], "minimal_circular_push_push_latching_button")
            self.assertIn("circular cylindrical base/housing", result["features"])
            self.assertIn("central cylindrical plunger with printable clearance", result["features"])
            self.assertIn("round top press cap", result["features"])
            self.assertIn("short annular guide wall with plunger clearance", result["features"])
            self.assertIn("single compliant cantilever snap tab", result["features"])
            self.assertIn("ramped push-push detent ledges on the plunger", result["features"])
            self.assertIn("integrated compliant return flexure under the plunger", result["features"])
            self.assertIn("two simple unlatched-up/latched-down state markers", result["features"])
            self.assertIn("large raised Van Atta / RoS-inspired retroreflective patch pairs on the round top", result["features"])
            self.assertFalse(any("tray" in feature.lower() for feature in result["features"]))
            self.assertFalse(any("rib" in feature.lower() for feature in result["features"]))
            self.assertEqual(result["rf_metadata"]["frequency_ghz"], 60.0)
            self.assertAlmostEqual(result["rf_metadata"]["wavelength_mm"], 5.0, delta=0.1)
            self.assertIn("circular", result["rf_metadata"]["mechanism_visual_style"])
            self.assertIn("minimal", result["rf_metadata"]["mechanism_visual_style"])
            self.assertIn("push-push", result["rf_metadata"]["mechanism_visual_style"])
            self.assertEqual(result["rf_metadata"]["planform"], "circular")
            self.assertEqual(
                result["rf_metadata"]["top_surface"],
                "Van Atta / RoS-inspired retroreflective patch array",
            )
            self.assertEqual(result["rf_metadata"]["top_patch_pairs"], 4)
            self.assertIn("radar line of sight", result["rf_metadata"]["plunger_travel_axis"])
            self.assertIn("range-spectrum", result["rf_metadata"]["classification_observable"])
            self.assertEqual(result["rf_metadata"]["mechanism_type"], "two_state_push_push_latching_button")
            self.assertEqual(result["rf_metadata"]["states"], ["unlatched_up", "latched_down"])
            self.assertEqual(result["rf_metadata"]["travel_axis"], "z")
            self.assertGreater(result["rf_metadata"]["travel_distance_mm"], 0.0)
            self.assertGreaterEqual(result["rf_metadata"]["clearance_mm"], 0.3)
            self.assertLessEqual(result["rf_metadata"]["clearance_mm"], 0.5)
            self.assertEqual(result["rf_metadata"]["latch_type"], "push_push_snap_detent")
            self.assertEqual(result["rf_metadata"]["return_type"], "compliant_return_flexure")
            self.assertEqual(
                result["rf_metadata"]["spring_type"],
                "integrated_compliant_return_flexure",
            )
            self.assertEqual(result["rf_metadata"]["snap_tab_type"], "single_compliant_cantilever_snap_tab")
            self.assertEqual(result["rf_metadata"]["first_push_action"], "moves_down_and_latches")
            self.assertEqual(
                result["rf_metadata"]["second_push_action"],
                "releases_latch_and_returns_up",
            )
            self.assertEqual(
                result["rf_metadata"]["mechanical_functionality"],
                "physically_plausible_push_push_latch_not_validated",
            )
            self.assertEqual(result["rf_metadata"]["delta_phi_model"], "4*pi*delta_z/lambda")
            self.assertTrue(Path(result["step_file"]).is_file())
            self.assertTrue(Path(result["stl_file"]).is_file())
            self.assertTrue(Path(result["preview_file"]).is_file())
            self.assertTrue(Path(result["top_preview_file"]).is_file())
            self.assertEqual(result["files"]["preview"], result["preview_file"])
            self.assertEqual(result["files"]["top_preview"], result["top_preview_file"])

            if result["geometry_kernel"] == "usd-brep":
                # Counted by OpenCASCADE when the exported STEP file was read back and checked.
                self.assertGreaterEqual(result["step_solids"], 2)
                self.assertGreater(result["volume_mm3"], 0.0)
            else:
                import cadquery as cq

                model = cq.importers.importStep(result["step_file"])
                self.assertGreaterEqual(len(model.solids().vals()), 2)

    def test_rf_latching_button_enhancement_triggers_on_required_terms(self) -> None:
        from cad_generator import _should_enhance_rf_button

        terms = [
            "latching",
            "switch",
            "retro-reflective",
            "retro reflector",
            "Van Atta",
            "RoS",
            "metasurface",
            "range-spectrum",
        ]
        for term in terms:
            with self.subTest(term=term):
                self.assertTrue(_should_enhance_rf_button(f"button with {term} behavior"))


if __name__ == "__main__":
    unittest.main()
