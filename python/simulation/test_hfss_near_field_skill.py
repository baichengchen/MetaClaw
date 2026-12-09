"""No-launch contract tests for the selectable HFSS near-field skill."""

from __future__ import annotations

import copy
import hashlib
import json
from metaclaw_core import yaml_io
import re
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
FIXTURE_PATH = HERE / "fixtures" / "hfss_near_field_explicit_grid.simir.json"
SKILL_PATH = HERE / "skills" / "hfss_near_field_explicit_grid.yaml"
TEMPLATE_PATH = HERE / "templates" / "index.html"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters.hfss_adapter import HfssPyaedtAdapter  # noqa: E402
from modules.hfss_simir_integration import (  # noqa: E402
    HfssSimirBackendError,
    _validate_catalog_fixture_binding,
)
from modules.skill_profiles import load_skill_profiles  # noqa: E402
from simir import validate_simir  # noqa: E402


class HfssNearFieldSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.skill = yaml_io.loads(SKILL_PATH.read_text(encoding="utf-8"))
        cls.simir = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_skill_is_selectable_preflight_first_and_hash_bound(self) -> None:
        profile = load_skill_profiles()["hfss_near_field_explicit_grid"]

        self.assertEqual(profile["engine"], "hfss_simir")
        self.assertEqual(profile["status"], "production")
        self.assertEqual(profile["maturity"], "production")
        self.assertIs(profile["implemented"], True)
        self.assertIs(profile["ui_enabled"], True)
        self.assertIs(profile["author_verified"], True)
        self.assertIs(profile["defaults"]["allow_launch"], False)
        self.assertEqual(
            HERE / profile["defaults"]["simir_path"],
            FIXTURE_PATH,
        )

        fixture_contract = profile["simir_fixture"]
        self.assertEqual(fixture_contract["path"], profile["defaults"]["simir_path"])
        self.assertEqual(
            hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest(),
            fixture_contract["sha256"],
        )
        self.assertIn("preflight_only", profile["verification_scope"])
        self.assertIn("result_semantics_unverified", profile["verification_scope"])

    def test_runtime_profile_binding_rejects_replacement_simir(self) -> None:
        source = {
            "kind": "simir_path",
            "source_file_sha256": hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest(),
        }
        accepted = _validate_catalog_fixture_binding(
            "hfss_near_field_explicit_grid", self.simir, source
        )
        self.assertTrue(accepted["bound"])
        self.assertEqual(accepted["simir_id"], self.simir["metadata"]["id"])

        replacement_source = {**source, "source_file_sha256": "0" * 64}
        with self.assertRaisesRegex(
            HfssSimirBackendError, "catalog fixture SHA-256"
        ):
            _validate_catalog_fixture_binding(
                "hfss_near_field_explicit_grid", self.simir, replacement_source
            )

        with self.assertRaisesRegex(HfssSimirBackendError, "fixture path"):
            _validate_catalog_fixture_binding(
                "hfss_near_field_explicit_grid",
                self.simir,
                {"kind": "nested_simir"},
            )

    def test_live_contract_names_exact_runtime_transport_and_license_gates(self) -> None:
        live = self.skill["execution_contract"]["live_launch_requires"]

        self.assertIs(live["allow_launch"], True)
        self.assertIs(live["immutable_preflight_evidence"], True)
        self.assertEqual(
            live["runtime"],
            {
                "python": "3.11.7",
                "pyaedt": "1.0.1",
                "pythonnet": "3.1.0",
                "aedt": "2024.2",
                "transport": "grpc_plaintext_loopback",
            },
        )
        self.assertEqual(
            live["fresh_license_features"],
            ["electronics_desktop", "elec_solve_hfss"],
        )
        self.assertIs(live["input_runner_hash_binding"], True)
        self.assertIs(live["process_and_listener_ownership"], True)

    def test_fixture_is_valid_and_truthfully_scoped(self) -> None:
        self.assertEqual(validate_simir(self.simir), [])
        self.assertEqual(
            self.simir["metadata"]["id"],
            self.skill["simir_fixture"]["simir_id"],
        )
        verification = self.simir["metadata"]["verification"]
        self.assertEqual(
            verification["scope"],
            "schema_adapter_and_generated_runner_preflight_contract",
        )
        self.assertIs(verification["live_solver_executed"], False)
        self.assertIs(verification["convergence_verified"], False)
        self.assertIs(verification["result_semantics_verified"], False)
        self.assertIs(self.simir["adapter_policy"]["allow_surrogates"], False)
        self.assertEqual(
            self.simir["studies"][0]["solver_hints"]["execution_mode"],
            "translate_only",
        )

    def test_fixture_declares_the_exact_complex_magnitude_grid(self) -> None:
        output = self.simir["studies"][0]["outputs"]
        self.assertEqual(len(output), 1)
        output = output[0]
        properties = output["properties"]

        self.assertEqual(
            (output["kind"], output["format"], output["target"]),
            ("near_field", "volume", "study_target_nodes"),
        )
        self.assertEqual(properties["quantity"], "ComplexMag_E")
        self.assertEqual(properties["grid_type"], "Cartesian")
        self.assertEqual(properties["grid_samples"], [41, 31, 21])
        self.assertEqual(properties["padding"], {"value": 10, "unit": "mm"})
        self.assertEqual(properties["coordinate_system"], "Global")
        self.assertIs(properties["is_vector"], False)
        self.assertIs(properties["export_with_sample_points"], True)
        self.assertIs(properties["export_in_si_system"], False)
        self.assertIs(properties["export_field_in_reference"], True)
        self.assertEqual(
            self.skill["output_contract"]["point_count"],
            41 * 31 * 21,
        )

    def test_adapter_manifest_matches_the_skill_output_contract(self) -> None:
        adapter = HfssPyaedtAdapter()
        assessment = adapter.assess(self.simir)
        severities = [loss.severity.value for loss in assessment.losses]
        loss_codes = {loss.code for loss in assessment.losses}

        self.assertTrue(assessment.compatible)
        self.assertNotIn("error", severities)
        self.assertNotIn("warning", severities)
        self.assertIn("hfss_near_field_volume_auto_export", loss_codes)
        self.assertNotIn("hfss_near_field_volume_grid_inferred", loss_codes)
        self.assertNotIn("hfss_mesh_policy_recommendations", loss_codes)

        tmp_root = REPO_ROOT / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="hfss-near-field-skill-",
            dir=tmp_root,
        ) as directory:
            output_dir = Path(directory) / "translation"
            result = adapter.translate(self.simir, output_dir)
            manifest = yaml_io.read_yaml(output_dir / "hfss_manifest.yaml")
            runner_source = (output_dir / "run_hfss.py").read_text(encoding="utf-8")

        self.assertTrue(result.success)
        self.assertIs(manifest["solver_execution_verified"], False)
        self.assertEqual(manifest["mesh_policy_recommendations"], [])
        self.assertEqual(len(manifest["output_exports"]), 1)
        export = manifest["output_exports"][0]
        contract = self.skill["output_contract"]
        self.assertEqual(export["kind"], "near_field_volume")
        self.assertEqual(export["quantity"], contract["quantity"])
        self.assertEqual(export["grid_type"], contract["grid_type"])
        self.assertEqual(export["grid_start"], contract["grid_start_mm"])
        self.assertEqual(export["grid_stop"], contract["grid_stop_mm"])
        self.assertEqual(export["grid_samples"], contract["grid_samples"])
        self.assertEqual(export["grid_step"], contract["grid_step_mm"])
        self.assertIs(export["inferred_grid"], False)

        imported_before = {name for name in sys.modules if name.startswith("ansys.aedt")}
        namespace = {"__name__": "hfss_near_field_contract_test", "__file__": str(output_dir / "run_hfss.py")}
        exec(compile(runner_source, "run_hfss.py", "exec"), namespace)
        imported_after = {name for name in sys.modules if name.startswith("ansys.aedt")}
        self.assertEqual(imported_after, imported_before)
        preflight_output = namespace["output_lowering_validation_payload"](self.simir)
        self.assertTrue(preflight_output["valid"])
        self.assertEqual(preflight_output["output_lowering_contract_count"], 1)
        lowering = preflight_output["output_lowering_contracts"][0]
        self.assertEqual(
            lowering["command"],
            "oDesign.GetModule('FieldsReporter').ExportOnGrid",
        )
        self.assertEqual(lowering["quantity"], "ComplexMag_E")
        self.assertEqual(
            lowering["expected_output_file"],
            "<export_dir>/" + contract["expected_output_file"],
        )
        recipe = lowering["native_field_calculator_recipe"]
        self.assertEqual(recipe["named_expression"], "ComplexMag_E")
        self.assertEqual(
            recipe["intrinsics"],
            {"Freq": "5.8GHz", "Phase": "0deg"},
        )

    def test_invalid_grid_fails_generated_preflight_contract(self) -> None:
        adapter = HfssPyaedtAdapter()
        tmp_root = REPO_ROOT / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="hfss-near-field-invalid-grid-",
            dir=tmp_root,
        ) as directory:
            output_dir = Path(directory) / "translation"
            result = adapter.translate(self.simir, output_dir)
            runner_source = (output_dir / "run_hfss.py").read_text(encoding="utf-8")

        self.assertTrue(result.success)
        invalid = copy.deepcopy(self.simir)
        invalid["studies"][0]["outputs"][0]["properties"]["grid_samples"] = [1, 31, 21]
        namespace = {"__name__": "hfss_near_field_invalid_grid_test", "__file__": str(output_dir / "run_hfss.py")}
        exec(compile(runner_source, "run_hfss.py", "exec"), namespace)
        preflight_output = namespace["output_lowering_validation_payload"](invalid)

        self.assertFalse(preflight_output["valid"])
        self.assertEqual(preflight_output["output_lowering_contract_count"], 0)
        self.assertEqual(preflight_output["invalid_count"], 1)
        diagnostic = preflight_output["invalid_outputs"][0]
        self.assertEqual(
            diagnostic["diagnostic_code"],
            "hfss_near_field_volume_grid_invalid",
        )
        self.assertEqual(diagnostic["unsupported_value"]["field"], "grid_samples")



if __name__ == "__main__":
    unittest.main()
