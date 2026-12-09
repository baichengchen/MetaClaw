from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from multiphysics_fewshots import (
    MULTIPHYSICS_FEWSHOT_EXAMPLES,
    build_multiphysics_fewshot_section,
)
from multiphysics_router import (
    ELECTROMECH_SYSTEM_PROMPT,
    build_rescue_cadquery_payload,
    normalize_cadquery_payload,
    parse_multiphysics_response,
)


LATCHING_SWITCH_PROMPT = "give me a retro reflector at 60 ghz that acts as a latching switch"
VALID_FEWSHOT_SHAPES = {"button", "cylinder", "box"}


class MultiphysicsFewshotTests(unittest.TestCase):
    def test_fewshot_helper_contains_latching_switch_example(self) -> None:
        section = build_multiphysics_fewshot_section()
        self.assertIn("latching switch", section.lower())
        self.assertIn("60 ghz", section.lower())
        self.assertIn("van atta", section.lower())
        self.assertIn("range-spectrum", section.lower())
        self.assertIn('shape: button', section)

    def test_prompt_includes_fewshot_section(self) -> None:
        self.assertIn("Compact MetaClaw-native few-shot examples", ELECTROMECH_SYSTEM_PROMPT)
        self.assertIn("latching switch", ELECTROMECH_SYSTEM_PROMPT.lower())
        self.assertIn("van atta", ELECTROMECH_SYSTEM_PROMPT.lower())
        self.assertIn("range-spectrum", ELECTROMECH_SYSTEM_PROMPT.lower())

    def test_fewshot_examples_only_use_supported_shapes(self) -> None:
        self.assertGreaterEqual(len(MULTIPHYSICS_FEWSHOT_EXAMPLES), 8)
        self.assertLessEqual(len(MULTIPHYSICS_FEWSHOT_EXAMPLES), 10)
        for example in MULTIPHYSICS_FEWSHOT_EXAMPLES:
            with self.subTest(user=example["user"]):
                shape = example["cadquery"].get("shape")
                self.assertIn(shape, VALID_FEWSHOT_SHAPES)
                self.assertNotIn("|", str(shape))

    def test_fewshot_examples_do_not_include_union_placeholders(self) -> None:
        serialized = json.dumps(MULTIPHYSICS_FEWSHOT_EXAMPLES, separators=(",", ":"))
        self.assertNotIn("button|cylinder|box", serialized)


class MultiphysicsRouterShapeTests(unittest.TestCase):
    def test_latching_switch_prompt_chooses_button(self) -> None:
        payload = normalize_cadquery_payload({}, LATCHING_SWITCH_PROMPT)
        self.assertEqual(payload["shape"], "button")
        self.assertIn("range-spectrum", payload["description"])

    def test_rescue_payload_preserves_rf_latching_button_semantics(self) -> None:
        payload = build_rescue_cadquery_payload(LATCHING_SWITCH_PROMPT)
        self.assertEqual(payload["shape"], "button")
        description = payload["description"].lower()
        self.assertTrue(
            any(term in description for term in ("retro-reflective", "van atta", "range-spectrum")),
            description,
        )

    def test_union_placeholder_shape_normalizes_to_button_for_latching_switch(self) -> None:
        response = """
```cadquery
{"shape":"button|cylinder|box","name":"bad_schema_copy","description":"physical dimensions in plain text","dimensions_mm":{"radius_mm":5.0,"height_mm":2.0}}
```

```pyaedt
{"step_file":"{{STEP_FILE}}","units":"mm","rf_traces":[],"simulation":{"frequency_ghz":60.0}}
```
"""
        parsed = parse_multiphysics_response(response, LATCHING_SWITCH_PROMPT)
        self.assertEqual(parsed["cadquery_payload"]["shape"], "button")
        self.assertTrue(
            any("button|cylinder|box" in warning and "button" in warning for warning in parsed["warnings"])
        )

    def test_unknown_invalid_shape_defaults_to_box(self) -> None:
        payload = normalize_cadquery_payload(
            {"shape": "schema_placeholder", "description": "generate a passive CAD body"},
            "generate a passive CAD body",
        )
        self.assertEqual(payload["shape"], "box")

    def test_valid_shapes_pass_unchanged(self) -> None:
        for shape in ("button", "cylinder", "box"):
            with self.subTest(shape=shape):
                payload = normalize_cadquery_payload(
                    {"shape": shape, "description": f"generate a {shape}"},
                    f"generate a {shape}",
                )
                self.assertEqual(payload["shape"], shape)

    def test_python_like_or_executable_blocks_are_never_promoted_to_payload_code(self) -> None:
        response = """
```cadquery
{'shape': 'box', 'description': 'python literal, not JSON'}
```

```pyaedt-python
__import__('os').system('echo should-not-run')
```
"""
        with self.assertRaisesRegex(ValueError, "Payload block must contain one YAML mapping"):
            parse_multiphysics_response(response, "generate a passive RF box")
        self.assertIn("Never emit Python or executable code", ELECTROMECH_SYSTEM_PROMPT)


class MultiphysicsEndpointRescueTests(unittest.TestCase):
    _cad_output_dir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import cadquery  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on local optional engine install
            raise unittest.SkipTest(f"CadQuery is not installed: {exc}") from exc

        cls._cad_output_dir = tempfile.TemporaryDirectory(prefix="metaclaw-cad-test-")
        os.environ["METACLAW_CAD_OUTPUT_DIR"] = cls._cad_output_dir.name
        from app import app

        cls.app = app

    @classmethod
    def tearDownClass(cls) -> None:
        cls._cad_output_dir.cleanup()

    def test_endpoint_rescues_union_shape_before_cadquery(self) -> None:
        llm_response = """
```cadquery
{"shape":"button|cylinder|box","name":"bad_schema_copy","description":"physical dimensions in plain text","dimensions_mm":{"radius_mm":5.0,"height_mm":2.0}}
```

```pyaedt
{"step_file":"{{STEP_FILE}}","units":"mm","rf_traces":[],"simulation":{"frequency_ghz":60.0}}
```
"""
        with self.app.test_client() as client:
            response = client.post(
                "/api/multiphysics-generate",
                json={
                    "description": LATCHING_SWITCH_PROMPT,
                    "llm_response": llm_response,
                    "queue_pyaedt": False,
                },
            )

        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        self.assertTrue(body["success"])
        self.assertEqual(body["source"], "provided_normalized")
        self.assertEqual(body["cad_payload"]["shape"], "button")
        self.assertEqual(body["cad_payload_shape"], "button")
        self.assertEqual(body["normalized_cad_shape"], "button")
        self.assertEqual(body["cad"]["shape"], "button")
        self.assertEqual(body["generated_cad_shape"], "button")
        self.assertTrue(Path(body["cad"]["step_file"]).is_file())
        self.assertTrue(body["deterministic_fallback_used"])
        self.assertTrue(any("normalized" in warning.lower() for warning in body["warnings"]))
        trace_steps = [item["step"] for item in body["workflow_trace"]]
        self.assertLess(trace_steps.index("command_received"), trace_steps.index("skill_search"))
        self.assertLess(trace_steps.index("skill_search"), trace_steps.index("formula_extraction"))
        self.assertLess(trace_steps.index("formula_extraction"), trace_steps.index("parameter_derivation"))
        self.assertLess(trace_steps.index("parameter_derivation"), trace_steps.index("cad_generation"))
        self.assertLess(trace_steps.index("cad_generation"), trace_steps.index("hfss_setup"))
        self.assertEqual(body["selected_skill"]["key"], "rf_latching_retroreflector_button")
        self.assertEqual(body["selected_skill"]["source_type"], "local paper/design-rule")
        self.assertEqual(body["selected_skill"]["paper_file"], "Nolan_Qian_SIGCOMM21_RoS.pdf")
        self.assertTrue(Path(body["selected_skill"]["paper_path"]).is_file())
        self.assertAlmostEqual(float(body["derived_parameters"]["wavelength_mm"]), 5.0, delta=0.1)
        self.assertEqual(int(body["derived_parameters"]["top_patch_pairs"]), 4)
        self.assertEqual(body["cad"]["geometry_profile"], "minimal_circular_push_push_latching_button")
        self.assertEqual(body["cad"]["rf_metadata"]["mechanism_type"], "two_state_push_push_latching_button")
        self.assertEqual(body["cad"]["rf_metadata"]["states"], ["unlatched_up", "latched_down"])
        self.assertEqual(body["cad"]["rf_metadata"]["planform"], "circular")
        self.assertEqual(body["cad"]["rf_metadata"]["latch_type"], "push_push_snap_detent")
        self.assertEqual(body["cad"]["rf_metadata"]["return_type"], "compliant_return_flexure")
        self.assertEqual(
            body["cad"]["rf_metadata"]["spring_type"],
            "integrated_compliant_return_flexure",
        )
        self.assertEqual(body["cad"]["rf_metadata"]["first_push_action"], "moves_down_and_latches")
        self.assertEqual(
            body["cad"]["rf_metadata"]["second_push_action"],
            "releases_latch_and_returns_up",
        )
        self.assertEqual(
            body["cad"]["rf_metadata"]["mechanical_functionality"],
            "physically_plausible_push_push_latch_not_validated",
        )
        self.assertEqual(
            body["cad"]["rf_metadata"]["top_surface"],
            "Van Atta / RoS-inspired retroreflective patch array",
        )
        self.assertFalse(any("tray" in feature.lower() for feature in body["cad"]["features"]))
        self.assertEqual(body["hfss_readback"]["status"], "not_requested")

    def test_legacy_launch_flags_are_ignored_without_queue_or_native_readback(self) -> None:
        import app as app_module

        llm_response = """
```cadquery
{"shape":"box","name":"safe_preparation","description":"passive RF enclosure","dimensions_mm":{"width_mm":10.0,"depth_mm":8.0,"height_mm":2.0}}
```

```pyaedt
{"step_file":"{{STEP_FILE}}","units":"mm","rf_traces":[],"simulation":{"frequency_ghz":60.0}}
```
"""
        with (
            mock.patch.object(
                app_module,
                "_start_action_job",
                side_effect=AssertionError("legacy PyAEDT queue must not be reached"),
            ) as start_job,
            mock.patch.object(
                app_module,
                "_run_multiphysics_pyaedt",
                side_effect=AssertionError("native PyAEDT readback must not be reached"),
            ) as run_pyaedt,
            self.app.test_client() as client,
        ):
            response = client.post(
                "/api/multiphysics-generate",
                json={
                    "description": "prepare a passive 60 GHz enclosure",
                    "llm_response": llm_response,
                    "queue_pyaedt": True,
                    "inline_hfss_readback": True,
                },
            )

        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        self.assertTrue(body["success"])
        self.assertEqual(body["stage"], "cad_and_solver_payload_prepared")
        self.assertEqual(body["execution_mode"], "preparation_only")
        self.assertFalse(body["allow_launch"])
        self.assertFalse(body["launch_attempted"])
        self.assertFalse(body["native_executed"])
        self.assertFalse(body["scientific_success"])
        self.assertIsNone(body["pyaedt_job_id"])
        self.assertIsNone(body["pyaedt_result"])
        self.assertEqual(body["hfss_setup"], {})
        self.assertEqual(body["hfss_release"], {})
        self.assertEqual(body["hfss_readback"]["status"], "not_requested")
        self.assertEqual(body["status"], "generated")
        self.assertTrue(any("flags were ignored" in item for item in body["warnings"]))
        start_job.assert_not_called()
        run_pyaedt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
