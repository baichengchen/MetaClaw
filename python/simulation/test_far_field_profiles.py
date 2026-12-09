"""No-launch production contracts for HFSS, COMSOL, and XFdtd far fields."""

from __future__ import annotations

import copy
import hashlib
import json
from metaclaw_core import yaml_io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
HFSS_FIXTURE = HERE / "fixtures" / "hfss_far_field_realized_gain.simir.json"
HFSS_PROFILE = HERE / "skills" / "hfss_far_field_realized_gain.yaml"
COMSOL_PROFILE = HERE / "skills" / "comsol_farfield.yaml"
XFDTD_PROFILE = HERE / "skills" / "remcom_xfdtd_farfield.yaml"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters.hfss_adapter import HfssPyaedtAdapter  # noqa: E402
from modules.comsol_integration import (  # noqa: E402
    COMSOL_APPROVED_BATCH_SHA256_ENV,
    COMSOL_APPROVED_COMPILE_SHA256_ENV,
    COMSOL_APPROVED_PROBLEM_SHA256_ENV,
    COMSOL_APPROVED_PROFILE_ID_ENV,
    COMSOL_APPROVED_TEMPLATE_SHA256_ENV,
    COMSOL_NATIVE_EXECUTION_POLICY_ENV,
    COMSOL_REVIEWED_NATIVE_PROFILE_ID,
    ComsolEngineBackend,
    resolve_far_field_output_contracts,
    run_comsol_problem,
)
from modules.hfss_simir_integration import (  # noqa: E402
    HfssSimirBackendError,
    _validate_catalog_fixture_binding,
)
from modules.remcom_xfdtd_integration import RemcomXfdtdEngineBackend  # noqa: E402
from modules.skill_profiles import load_skill_profiles  # noqa: E402
from multiphysics_ir import validate_multiphysics_problem  # noqa: E402
from simir import validate_simir  # noqa: E402
from test_remcom_xfdtd import WritingRunner, make_installation, make_project  # noqa: E402


class HfssFarFieldProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = yaml_io.loads(HFSS_PROFILE.read_text(encoding="utf-8"))
        cls.simir = json.loads(HFSS_FIXTURE.read_text(encoding="utf-8"))

    def test_profile_is_selectable_preflight_first_and_hash_bound(self) -> None:
        profile = load_skill_profiles()["hfss_far_field_realized_gain"]

        self.assertEqual(profile["engine"], "hfss_simir")
        self.assertEqual(profile["status"], "production")
        self.assertIs(profile["implemented"], True)
        self.assertIs(profile["ui_enabled"], True)
        self.assertIs(profile["defaults"]["allow_launch"], False)
        self.assertEqual(
            hashlib.sha256(HFSS_FIXTURE.read_bytes()).hexdigest(),
            profile["simir_fixture"]["sha256"],
        )
        self.assertIn("preflight_only", profile["verification_scope"])
        self.assertIn("result_semantics_unverified", profile["verification_scope"])

    def test_fixture_binds_geometry_material_source_setup_and_output(self) -> None:
        self.assertEqual(validate_simir(self.simir), [])
        self.assertEqual(
            self.simir["metadata"]["id"],
            self.profile["simir_fixture"]["simir_id"],
        )
        self.assertEqual(
            {node["id"] for node in self.simir["nodes"]},
            set(self.profile["model_contract"]["geometry_nodes"]),
        )
        actual_materials = {
            node["id"]: node["material_slots"][0]["material_id"]
            for node in self.simir["nodes"]
        }
        self.assertEqual(actual_materials, self.profile["model_contract"]["material_bindings"])
        self.assertEqual(
            self.simir["excitations"][0]["id"],
            self.profile["model_contract"]["excitation"],
        )
        study = self.simir["studies"][0]
        self.assertEqual(study["id"], self.profile["model_contract"]["study"])
        self.assertEqual(study["frequency"], {"value": 5.8, "unit": "GHz"})
        output = study["outputs"][0]
        contract = self.profile["output_contract"]
        self.assertEqual((output["kind"], output["format"]), ("far_field", "csv"))
        self.assertEqual(output["properties"]["expression"], contract["quantity"])
        self.assertEqual(output["properties"]["source_context"], contract["source_context"])
        self.assertEqual(contract["point_count"], 37 * 72)

    def test_adapter_and_generated_runner_lower_exact_far_field_contract_without_importing_pyaedt(self) -> None:
        adapter = HfssPyaedtAdapter()
        assessment = adapter.assess(self.simir)
        severities = {loss.severity.value for loss in assessment.losses}
        codes = {loss.code for loss in assessment.losses}
        self.assertTrue(assessment.compatible)
        self.assertNotIn("error", severities)
        self.assertNotIn("warning", severities)
        self.assertIn("hfss_far_field_source_context_auto_export", codes)
        self.assertNotIn("hfss_far_field_output_manual_review", codes)

        tmp_root = REPO_ROOT / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="hfss-far-field-", dir=tmp_root) as directory:
            output_dir = Path(directory) / "translation"
            result = adapter.translate(self.simir, output_dir)
            manifest = yaml_io.read_yaml(output_dir / "hfss_manifest.yaml")
            runner_source = (output_dir / "run_hfss.py").read_text(encoding="utf-8")

        self.assertTrue(result.success)
        self.assertIs(manifest["solver_execution_verified"], False)
        self.assertEqual(len(manifest["output_exports"]), 1)
        export = manifest["output_exports"][0]
        self.assertEqual(export["kind"], "far_field_csv")
        self.assertEqual(export["expression"], "RealizedGainTotal")
        self.assertEqual(export["source_context"], "excitation_floquet_top:1")
        self.assertEqual(export["sphere_name"], "MetaClaw_Infinite_Sphere")

        imported_before = {name for name in sys.modules if name.startswith("ansys.aedt")}
        namespace = {"__name__": "hfss_far_field_contract_test", "__file__": str(output_dir / "run_hfss.py")}
        exec(compile(runner_source, "run_hfss.py", "exec"), namespace)
        imported_after = {name for name in sys.modules if name.startswith("ansys.aedt")}
        self.assertEqual(imported_after, imported_before)
        preflight = namespace["output_lowering_validation_payload"](self.simir)
        self.assertTrue(preflight["valid"])
        self.assertEqual(preflight["output_lowering_contract_count"], 1)
        lowering = preflight["output_lowering_contracts"][0]
        self.assertEqual(lowering["setup_command"], "hfss.insert_infinite_sphere")
        self.assertEqual(
            lowering["report_creation_command"],
            "hfss.post.reports_by_category.far_field",
        )
        self.assertEqual(lowering["command"], "report.get_solution_data().export_data_to_csv")
        self.assertEqual(lowering["report_call_kwargs"]["source_context"], "excitation_floquet_top:1")

    def test_runtime_binding_rejects_replaced_far_field_fixture(self) -> None:
        source_hash = hashlib.sha256(HFSS_FIXTURE.read_bytes()).hexdigest()
        accepted = _validate_catalog_fixture_binding(
            "hfss_far_field_realized_gain",
            self.simir,
            {"kind": "simir_path", "source_file_sha256": source_hash},
        )
        self.assertTrue(accepted["bound"])
        with self.assertRaisesRegex(HfssSimirBackendError, "catalog fixture SHA-256"):
            _validate_catalog_fixture_binding(
                "hfss_far_field_realized_gain",
                self.simir,
                {"kind": "simir_path", "source_file_sha256": "0" * 64},
            )


class ComsolFarFieldProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = yaml_io.loads(COMSOL_PROFILE.read_text(encoding="utf-8"))
        cls.problem = cls.profile["defaults"]["multiphysics_problem"]

    def test_profile_is_valid_immutable_and_explicitly_no_launch(self) -> None:
        profile = load_skill_profiles()["comsol_farfield"]
        self.assertEqual(validate_multiphysics_problem(self.problem), [])
        self.assertIs(profile["defaults"]["allow_launch"], False)
        self.assertIs(profile["defaults"]["export_fields"], False)
        self.assertEqual(
            set(profile["immutable_defaults"]),
            {"allow_launch", "export_fields", "multiphysics_problem"},
        )
        self.assertIs(profile["ui_enabled"], False)
        self.assertIs(profile["observable_contract"]["live_launch_supported"], False)

    def test_lowering_plan_binds_reviewed_geometry_material_source_study_and_angular_output(self) -> None:
        contracts = resolve_far_field_output_contracts(self.problem)
        self.assertEqual(len(contracts), 1)
        contract = contracts[0]
        self.assertEqual(contract["kind"], "far_field_csv")
        self.assertEqual(contract["operator"], "emw.rGaindBEfar")
        self.assertEqual(contract["source_normalization"], "accepted_power_port_realized_gain")
        self.assertEqual(contract["grid_samples"], [37, 72])
        self.assertEqual(contract["point_count"], 2664)
        self.assertEqual(contract["feature_bindings"]["source_feature_tag"], "port1")
        self.assertEqual(contract["feature_bindings"]["study_tag"], "std1")
        self.assertEqual(contract["feature_bindings"]["dataset_tag"], "dset1")
        self.assertEqual(contract["feature_bindings"]["far_field_domain_feature_tag"], "ffd1")
        self.assertEqual(contract["feature_bindings"]["far_field_calculation_feature_tag"], "ffc1")
        self.assertEqual(contract["geometry_material_excitation_setup_mutation"], "forbidden")
        self.assertIs(contract["near_field_mesh_vertex_interp_reuse"], False)
        self.assertIs(contract["live_export_supported"], False)

    def test_backend_preflight_returns_contract_without_discovery_or_launch(self) -> None:
        backend = ComsolEngineBackend()
        with patch(
            "modules.comsol_integration.discover_comsol",
            side_effect=AssertionError("COMSOL discovery must not run during far-field preflight"),
        ):
            result = backend.simulate_skill("comsol_farfield", {}, lambda _line: None)

        self.assertTrue(result["success"])
        self.assertEqual(result["execution_mode"], "preflight_only")
        self.assertIs(result["allow_launch"], False)
        self.assertIs(result["launch_attempted"], False)
        self.assertIs(result["live_process_launched"], False)
        self.assertEqual(len(result["output_lowering_contracts"]), 1)

    def test_direct_live_boundary_blocks_before_discovery(self) -> None:
        approvals = {
            "expected_problem_sha256": "1" * 64,
            "expected_template_sha256": "2" * 64,
            "expected_batch_sha256": "3" * 64,
            "expected_compile_sha256": "4" * 64,
        }
        resources = {
            "allow_launch": True,
            "reviewed_profile_id": COMSOL_REVIEWED_NATIVE_PROFILE_ID,
            **approvals,
        }
        environ = {
            COMSOL_NATIVE_EXECUTION_POLICY_ENV: "1",
            COMSOL_APPROVED_PROFILE_ID_ENV: COMSOL_REVIEWED_NATIVE_PROFILE_ID,
            COMSOL_APPROVED_PROBLEM_SHA256_ENV: approvals["expected_problem_sha256"],
            COMSOL_APPROVED_TEMPLATE_SHA256_ENV: approvals["expected_template_sha256"],
            COMSOL_APPROVED_BATCH_SHA256_ENV: approvals["expected_batch_sha256"],
            COMSOL_APPROVED_COMPILE_SHA256_ENV: approvals["expected_compile_sha256"],
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "modules.comsol_integration.discover_comsol",
            side_effect=AssertionError("COMSOL discovery must not run for unsupported far-field execution"),
        ):
            result = run_comsol_problem(
                self.problem,
                Path(directory),
                resource_assignment=resources,
                environ=environ,
            )

        self.assertFalse(result["success"])
        self.assertEqual(result["failure"]["category"], "far_field_live_export_not_implemented")
        self.assertEqual(len(result["output_lowering_contracts"]), 1)
        self.assertEqual(result["solver"]["convergence"]["state"], "not_run")

    def test_invalid_angular_grid_is_rejected(self) -> None:
        invalid = copy.deepcopy(self.problem)
        invalid["far_field_outputs"][0]["theta"]["step"] = 7
        errors = validate_multiphysics_problem(invalid)
        self.assertTrue(any("integral number of steps" in error for error in errors), errors)
        with self.assertRaisesRegex(ValueError, "integral number of steps"):
            resolve_far_field_output_contracts(invalid)

    def test_profile_cannot_be_relabelled_for_live_execution(self) -> None:
        backend = ComsolEngineBackend()
        result = backend.simulate_skill(
            "comsol_farfield",
            {"allow_launch": True},
            lambda _line: None,
        )
        self.assertFalse(result["success"])
        self.assertEqual(result["failure"]["category"], "invalid_request")
        self.assertIn("does not allow overriding", result["failure"]["message"])


class XfdtdFarFieldProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = yaml_io.loads(XFDTD_PROFILE.read_text(encoding="utf-8"))

    def test_profile_reuses_existing_input_runner_without_claiming_project_lowering(self) -> None:
        profile = load_skill_profiles()["remcom_xfdtd_farfield"]
        self.assertEqual(profile["engine"], "remcom_xfdtd")
        self.assertIs(profile["defaults"]["allow_launch"], False)
        self.assertIs(profile["model_contract"]["project_mutation_supported"], False)
        self.assertIs(profile["model_contract"]["simulation_generation_supported"], False)
        self.assertIs(profile["observable_contract"]["scientific_result_parser_available"], False)
        self.assertIs(profile["observable_contract"]["scientific_semantics_verified"], False)

    def test_far_field_request_preflights_without_calling_xfsolver(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project, simulation_dir = make_project(root / "source", simulation=True)
            installation = make_installation(root / "install")
            output_root = root / "output"
            output_root.mkdir()
            runner = WritingRunner(relative_output="output/far-field.bin")
            backend = RemcomXfdtdEngineBackend(
                installation,
                environ={},
                process_runner=runner,
            )
            result = backend.simulate_skill(
                "remcom_xfdtd_farfield",
                {
                    "project_dir": str(project),
                    "simulation_dir": str(simulation_dir),
                    "output_root": str(output_root.resolve()),
                    "expected_outputs": ["output/far-field.bin"],
                },
                lambda _line: None,
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["skill_key"], "remcom_xfdtd_farfield")
        self.assertEqual(result["execution_mode"], "preflight_only")
        self.assertIs(result["allow_launch"], False)
        self.assertIs(result["launch_attempted"], False)
        self.assertFalse(result["ready_for_native_execution"])
        self.assertEqual(runner.calls, [])
        self.assertFalse(result["solver_execution_verified"])
        self.assertFalse(result["result_semantics_verified"])


if __name__ == "__main__":
    unittest.main()
