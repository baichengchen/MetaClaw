from __future__ import annotations

import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from design_rule_workflow import (
    WORKFLOW_TRACE_ORDER,
    build_latching_button_workflow,
    derive_latching_button_parameters,
    search_design_rule_skills,
)


COMMAND = "give me a retro reflector at 60 ghz that acts as a latching switch"


class DesignRuleWorkflowTests(unittest.TestCase):
    def test_latching_button_design_rule_is_discoverable(self) -> None:
        result = search_design_rule_skills(COMMAND)
        selected = result["selected"]

        self.assertIsNotNone(selected)
        self.assertEqual(selected["skill"]["key"], "rf_latching_retroreflector_button")
        matched = " ".join(selected["matched_keywords"]).lower()
        for term in ("latching", "retro", "60"):
            self.assertIn(term, matched)

        for query in ("latching", "retro-reflector", "Van Atta", "RoS", "60 GHz"):
            with self.subTest(query=query):
                query_result = search_design_rule_skills(query)
                query_selected = query_result["selected"]
                self.assertIsNotNone(query_selected)
                self.assertEqual(query_selected["skill"]["key"], "rf_latching_retroreflector_button")
                self.assertEqual(query_selected["skill"]["paper_file"], "Nolan_Qian_SIGCOMM21_RoS.pdf")

    def test_formula_derivation_returns_five_mm_wavelength_at_60ghz(self) -> None:
        params = derive_latching_button_parameters(COMMAND)

        self.assertEqual(params["frequency_ghz"], 60.0)
        self.assertAlmostEqual(params["wavelength_mm"], 5.0, delta=0.1)
        self.assertGreater(params["travel_distance_mm"], 0.0)
        self.assertEqual(params["top_patch_pairs"], 4)
        self.assertIn("round_trip_phase_shift_rad", params)

    def test_workflow_trace_has_expected_order(self) -> None:
        workflow = build_latching_button_workflow(COMMAND)
        steps = [item["step"] for item in workflow["workflow_trace"]]
        selected = workflow["selected_skill"]

        for step in WORKFLOW_TRACE_ORDER:
            self.assertIn(step, steps)
        self.assertLess(steps.index("command_received"), steps.index("skill_search"))
        self.assertLess(steps.index("skill_search"), steps.index("formula_extraction"))
        self.assertLess(steps.index("formula_extraction"), steps.index("parameter_derivation"))
        self.assertLess(steps.index("parameter_derivation"), steps.index("cad_generation"))
        self.assertLess(steps.index("cad_generation"), steps.index("hfss_setup"))
        self.assertLess(steps.index("hfss_setup"), steps.index("hfss_readback"))
        self.assertEqual(selected["source_type"], "local paper/design-rule")
        self.assertEqual(selected["paper_file"], "Nolan_Qian_SIGCOMM21_RoS.pdf")
        self.assertEqual(Path(selected["paper_path"]).name, "Nolan_Qian_SIGCOMM21_RoS.pdf")
        self.assertTrue(Path(selected["paper_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
