from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
from metaclaw_core import yaml_io
import sys
import tempfile
import unittest
from pathlib import Path
from metaclaw_core.yaml_io import loads as load_yaml, read_yaml
from simulation.validation.report_storage import read_report, canonical_report_path
from types import SimpleNamespace
from unittest import mock


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from validation.hfss_generated_runner_matrix import (
    DEFAULT_FIXTURES_DIR,
    DEFAULT_LIVE_HISTORY_PATH,
    MATRIX_GROUND_Z_MM,
    MATRIX_PATCH_TOP_Z_MM,
    MATRIX_PORT_CENTER_Z_MM,
    MATRIX_PORT_HEIGHT_MM,
    MATRIX_PORT_X_WIDTH_MM,
    MATRIX_PORT_Y_MM,
    _compact_matrix_summary,
    _auto_loss_script_contract_summary,
    _backfill_live_history_from_existing_report,
    _finalize_report,
    _generation_checks,
    _matrix_auto_loss_script_contract_summary,
    _matrix_cases,
    _terminal_lumped_source_group_fixture_validation,
    _update_live_history,
    main as matrix_main,
    run_hfss_generated_runner_matrix,
    run_hfss_generated_runner_matrix_license_gated_retry,
    validate_compact_matrix_summary,
    validate_compact_matrix_summary_artifacts,
    write_compact_matrix_summary_validation_report,
)
from validation.hfss_output_evidence import capture_file_attestation


def _pyaedt_available() -> bool:
    return importlib.util.find_spec("ansys.aedt.core") is not None


class HfssGeneratedRunnerMatrixTests(unittest.TestCase):
    def test_matrix_translates_expected_fixture_variants_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report_path = Path(tmp) / "matrix_report.json"

            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=report_path,
                run_generated_preflight=False,
                clean_output=False,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "translated")
            self.assertEqual(report["case_count"], 10)
            self.assertEqual(report["live_case_count"], 0)
            self.assertEqual(report["failed_cases"], [])
            self.assertTrue(canonical_report_path(report_path).is_file())
            contract_summary = report["auto_loss_script_contract_summary"]
            self.assertTrue(contract_summary["checked"])
            self.assertTrue(contract_summary["success"])
            self.assertGreater(contract_summary["checked_case_count"], 0)
            self.assertEqual(contract_summary["unmapped_codes"], [])
            self.assertIn("hfss_floquet_auto_port_sheet", contract_summary["mapped_codes"])
            self.assertIn("hfss_far_field_terminal_source_weighted_auto_export", contract_summary["mapped_codes"])

            cases = {case["id"]: case for case in report["cases"]}
            self.assertEqual(
                set(cases),
                {
                    "weighted_floquet_source_group",
                    "mixed_source_group_reports",
                    "terminal_sheet_source_group",
                    "terminal_lumped_source_group",
                    "lumped_port_touchstone",
                    "wave_port_touchstone",
                    "near_field_explicit_grid",
                    "layered_packaging_material_grid",
                    "body_material_grid_mesh_refinement",
                    "dynamic_body_packaging_mesh_refinement",
                },
            )
            for case in cases.values():
                self.assertTrue(case["success"], case["id"])
                self.assertFalse(case["execution"]["attempted"])
                self.assertTrue(all(check["success"] for check in case["artifact_checks"]))
                self.assertTrue(all(check["success"] for check in case["checks"]))
                if case["id"] == "terminal_lumped_source_group":
                    self.assertEqual(case["status"], "translation_blocked_expected")
                    self.assertFalse((Path(case["output_dir"]) / "run_hfss.py").exists())
                    self.assertFalse((Path(case["output_dir"]) / "hfss_manifest.yaml").exists())
                else:
                    self.assertEqual(case["status"], "translated")
                    self.assertTrue((Path(case["output_dir"]) / "run_hfss.py").is_file())
                    self.assertTrue((Path(case["output_dir"]) / "hfss_manifest.yaml").is_file())

            weighted_contract = cases["weighted_floquet_source_group"]["auto_loss_script_contract_summary"]
            self.assertTrue(weighted_contract["success"])
            self.assertIn("hfss_periodic_auto_boundary_sheets", weighted_contract["mapped_codes"])
            self.assertIn("hfss_mesh_length_auto_refinement", weighted_contract["mapped_codes"])
            weighted_manifest = yaml_io.loads(
                (Path(cases["weighted_floquet_source_group"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            weighted_mesh_refinements = {
                item["target_node"]: item for item in weighted_manifest["mesh_refinements"]
            }
            self.assertEqual(weighted_mesh_refinements["node_substrate"]["maximum_length_expr"], "0.8mm")
            self.assertEqual(weighted_mesh_refinements["node_patch"]["maximum_length_expr"], "0.0175mm")
            self.assertEqual(weighted_manifest["mesh_policy_recommendations"], [])
            mixed_contract = cases["mixed_source_group_reports"]["auto_loss_script_contract_summary"]
            self.assertTrue(mixed_contract["success"])
            self.assertIn("hfss_mesh_length_auto_refinement", mixed_contract["mapped_codes"])
            mixed_manifest = yaml_io.loads(
                (Path(cases["mixed_source_group_reports"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            mixed_mesh_refinements = {
                item["target_node"]: item for item in mixed_manifest["mesh_refinements"]
            }
            self.assertEqual(mixed_mesh_refinements["node_substrate"]["maximum_length_expr"], "0.8mm")
            self.assertEqual(mixed_mesh_refinements["node_patch"]["maximum_length_expr"], "0.0175mm")
            self.assertEqual(mixed_manifest["mesh_policy_recommendations"], [])
            terminal_contract = cases["terminal_lumped_source_group"]["auto_loss_script_contract_summary"]
            self.assertFalse(terminal_contract["checked"])

            terminal_sheet_contract = cases["terminal_sheet_source_group"]["auto_loss_script_contract_summary"]
            self.assertTrue(terminal_sheet_contract["success"])
            self.assertIn(
                "hfss_far_field_terminal_source_weighted_auto_export",
                terminal_sheet_contract["mapped_codes"],
            )
            self.assertIn("hfss_mesh_length_auto_refinement", terminal_sheet_contract["mapped_codes"])
            terminal_sheet_manifest = yaml_io.loads(
                (Path(cases["terminal_sheet_source_group"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            terminal_sheet_exports = {item["kind"]: item for item in terminal_sheet_manifest["output_exports"]}
            self.assertEqual(terminal_sheet_exports["far_field_csv"]["hfss_solution_type"], "Terminal")
            self.assertTrue(terminal_sheet_exports["far_field_csv"]["terminal_source_settings"])
            self.assertEqual(
                terminal_sheet_exports["far_field_csv"]["source_group_weights"],
                {
                    "excitation_lumped_feed:1": {
                        "magnitude": "1W",
                        "phase": "0deg",
                        "terminated": False,
                    }
                },
            )
            terminal_sheet_mesh_refinements = {
                item["target_node"]: item for item in terminal_sheet_manifest["mesh_refinements"]
            }
            self.assertEqual(terminal_sheet_mesh_refinements["node_substrate"]["maximum_length_expr"], "0.8mm")
            self.assertEqual(terminal_sheet_mesh_refinements["node_patch"]["maximum_length_expr"], "0.0175mm")
            self.assertEqual(terminal_sheet_manifest["mesh_policy_recommendations"], [])
            lumped_contract = cases["lumped_port_touchstone"]["auto_loss_script_contract_summary"]
            self.assertTrue(lumped_contract["success"])
            self.assertIn("hfss_mesh_length_auto_refinement", lumped_contract["mapped_codes"])
            lumped_manifest = yaml_io.loads(
                (Path(cases["lumped_port_touchstone"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            lumped_mesh_refinements = {
                item["target_node"]: item for item in lumped_manifest["mesh_refinements"]
            }
            self.assertEqual(lumped_mesh_refinements["node_substrate"]["maximum_length_expr"], "0.8mm")
            self.assertEqual(lumped_mesh_refinements["node_patch"]["maximum_length_expr"], "0.0175mm")
            self.assertEqual(lumped_manifest["mesh_policy_recommendations"], [])
            wave_contract = cases["wave_port_touchstone"]["auto_loss_script_contract_summary"]
            self.assertTrue(wave_contract["success"])
            self.assertIn("hfss_mesh_length_auto_refinement", wave_contract["mapped_codes"])
            wave_manifest = yaml_io.loads(
                (Path(cases["wave_port_touchstone"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            wave_mesh_refinements = {
                item["target_node"]: item for item in wave_manifest["mesh_refinements"]
            }
            self.assertEqual(wave_mesh_refinements["node_substrate"]["maximum_length_expr"], "0.8mm")
            self.assertEqual(wave_mesh_refinements["node_patch"]["maximum_length_expr"], "0.0175mm")
            self.assertEqual(wave_manifest["mesh_policy_recommendations"], [])
            near_field_contract = cases["near_field_explicit_grid"]["auto_loss_script_contract_summary"]
            self.assertTrue(near_field_contract["success"])
            self.assertIn("hfss_mesh_length_auto_refinement", near_field_contract["mapped_codes"])
            near_field_manifest = yaml_io.loads(
                (Path(cases["near_field_explicit_grid"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            near_field_mesh_refinements = {
                item["target_node"]: item for item in near_field_manifest["mesh_refinements"]
            }
            self.assertEqual(near_field_mesh_refinements["node_box"]["assignment_name"], "cardboard_box")
            self.assertEqual(near_field_mesh_refinements["node_box"]["maximum_length_expr"], "1mm")
            self.assertEqual(near_field_mesh_refinements["node_bag"]["assignment_name"], "plastic_bag")
            self.assertEqual(near_field_mesh_refinements["node_bag"]["maximum_length_expr"], "0.025mm")
            self.assertEqual(near_field_manifest["mesh_policy_recommendations"], [])

            terminal_losses = {
                loss["code"]: loss for loss in cases["terminal_lumped_source_group"]["translation"]["losses"]
            }
            self.assertIn("hfss_terminal_lumped_port_solid_conductors_unsupported", terminal_losses)
            self.assertEqual(
                terminal_losses["hfss_terminal_lumped_port_solid_conductors_unsupported"]["severity"],
                "error",
            )
            terminal_repair = terminal_losses["hfss_terminal_lumped_port_solid_conductors_unsupported"][
                "unsupported_value"
            ]["repair"]
            self.assertEqual(terminal_repair["kind"], "terminal_sheet_conductor_conversion")
            self.assertEqual(terminal_repair["status"], "manual_user_action_required")
            self.assertFalse(terminal_repair["execution_policy"]["solver_execution"])
            self.assertEqual(
                [operation["operation"] for operation in terminal_repair["operations"]],
                [
                    "add_explicit_sheet_conductor",
                    "rewire_lumped_port_waveform",
                    "validate_terminal_integration_line",
                    "rerun_adapter_compatibility_check",
                ],
            )
            compact_summary = _compact_matrix_summary(report)
            self.assertEqual(
                compact_summary["translation_blocks"][0]["case_id"],
                "terminal_lumped_source_group",
            )
            self.assertEqual(
                compact_summary["translation_blocks"][0]["expected_error_codes"],
                ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
            )
            self.assertEqual(
                compact_summary["translation_blocks"][0]["error_codes"],
                ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
            )
            repair_summary = compact_summary["translation_blocks"][0]["repair_summaries"][0]
            self.assertEqual(repair_summary["code"], "hfss_terminal_lumped_port_solid_conductors_unsupported")
            self.assertEqual(repair_summary["kind"], "terminal_sheet_conductor_conversion")
            self.assertEqual(repair_summary["status"], "manual_user_action_required")
            self.assertEqual(repair_summary["validation_status"], "preflight_supported_live_unproven")
            self.assertEqual(repair_summary["supported_fixture"], "terminal_sheet_source_group")
            self.assertEqual(
                repair_summary["expected_absent_loss_code"],
                "hfss_terminal_lumped_port_solid_conductors_unsupported",
            )
            self.assertFalse(repair_summary["solver_execution"])
            self.assertFalse(repair_summary["artifact_translation"])
            self.assertTrue(repair_summary["requires_user_acceptance"])
            self.assertEqual(repair_summary["blocked_conductor_count"], 1)
            self.assertEqual(repair_summary["candidate_sheet_nodes"], ["node_patch_terminal_sheet"])
            self.assertEqual(
                repair_summary["operation_names"],
                [
                    "add_explicit_sheet_conductor",
                    "rewire_lumped_port_waveform",
                    "validate_terminal_integration_line",
                    "rerun_adapter_compatibility_check",
                ],
            )
            validation = validate_compact_matrix_summary(report, compact_summary)
            self.assertTrue(validation["success"])
            self.assertIn(
                "summary_translation_block_repair_policy",
                [check["name"] for check in validation["checks"]],
            )

            unsafe_report = json.loads(json.dumps(report))
            unsafe_cases = {case["id"]: case for case in unsafe_report["cases"]}
            unsafe_terminal_loss = next(
                loss
                for loss in unsafe_cases["terminal_lumped_source_group"]["translation"]["losses"]
                if loss.get("code") == "hfss_terminal_lumped_port_solid_conductors_unsupported"
            )
            unsafe_terminal_loss["unsupported_value"]["repair"]["execution_policy"]["solver_execution"] = True
            unsafe_summary = _compact_matrix_summary(unsafe_report)
            unsafe_validation = validate_compact_matrix_summary(unsafe_report, unsafe_summary)
            self.assertFalse(unsafe_validation["success"])
            self.assertIn("summary_translation_block_repair_policy", unsafe_validation["errors"])
            repair_policy_check = next(
                check
                for check in unsafe_validation["checks"]
                if check["name"] == "summary_translation_block_repair_policy"
            )
            self.assertIn(
                "terminal_lumped_source_group:repair_0:solver_execution_not_false",
                repair_policy_check["actual"],
            )
            self.assertEqual(compact_summary["mesh_policy_review"]["checked_case_count"], 9)
            self.assertEqual(
                compact_summary["mesh_policy_review"]["ready_case_ids"],
                [
                    "weighted_floquet_source_group",
                    "mixed_source_group_reports",
                    "terminal_sheet_source_group",
                    "lumped_port_touchstone",
                    "wave_port_touchstone",
                    "near_field_explicit_grid",
                    "layered_packaging_material_grid",
                    "body_material_grid_mesh_refinement",
                    "dynamic_body_packaging_mesh_refinement",
                ],
            )
            self.assertEqual(compact_summary["mesh_policy_review"]["blocked_case_count"], 0)
            self.assertEqual(compact_summary["mesh_policy_review"]["total_recommendation_count"], 0)
            self.assertNotIn(
                "weighted_floquet_source_group",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "mixed_source_group_reports",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "terminal_sheet_source_group",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "lumped_port_touchstone",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "wave_port_touchstone",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "near_field_explicit_grid",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "layered_packaging_material_grid",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "body_material_grid_mesh_refinement",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertNotIn(
                "dynamic_body_packaging_mesh_refinement",
                compact_summary["mesh_policy_review"]["blocked_case_ids"],
            )
            self.assertEqual(compact_summary["mesh_policy_review"]["blocker_reasons"], [])
            mesh_review_cases = {
                item["case_id"]: item for item in compact_summary["mesh_policy_review"]["cases"]
            }
            self.assertTrue(mesh_review_cases["weighted_floquet_source_group"]["ready"])
            self.assertEqual(mesh_review_cases["weighted_floquet_source_group"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["mixed_source_group_reports"]["ready"])
            self.assertEqual(mesh_review_cases["mixed_source_group_reports"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["terminal_sheet_source_group"]["ready"])
            self.assertEqual(mesh_review_cases["terminal_sheet_source_group"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["lumped_port_touchstone"]["ready"])
            self.assertEqual(mesh_review_cases["lumped_port_touchstone"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["wave_port_touchstone"]["ready"])
            self.assertEqual(mesh_review_cases["wave_port_touchstone"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["near_field_explicit_grid"]["ready"])
            self.assertEqual(mesh_review_cases["near_field_explicit_grid"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["layered_packaging_material_grid"]["ready"])
            self.assertEqual(mesh_review_cases["layered_packaging_material_grid"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["body_material_grid_mesh_refinement"]["ready"])
            self.assertEqual(mesh_review_cases["body_material_grid_mesh_refinement"]["recommendation_count"], 0)
            self.assertTrue(mesh_review_cases["dynamic_body_packaging_mesh_refinement"]["ready"])
            self.assertEqual(mesh_review_cases["dynamic_body_packaging_mesh_refinement"]["recommendation_count"], 0)

            near_field_exports = {
                item["kind"]: item
                for item in near_field_manifest["output_exports"]
            }
            self.assertEqual(near_field_exports["near_field_volume"]["grid_samples"], [7, 5, 3])

            layered_manifest = yaml_io.loads(
                (Path(cases["layered_packaging_material_grid"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            layered_exports = {item["kind"]: item for item in layered_manifest["output_exports"]}
            self.assertEqual(layered_exports["near_field_volume"]["grid_samples"], [13, 7, 5])
            layered_mesh_refinements = {
                item["target_node"]: item for item in layered_manifest["mesh_refinements"]
            }
            self.assertEqual(layered_mesh_refinements["node_box"]["assignment_name"], "cardboard_box")
            self.assertEqual(layered_mesh_refinements["node_box"]["maximum_length_expr"], "1mm")
            self.assertEqual(layered_mesh_refinements["node_bag"]["assignment_name"], "plastic_bag")
            self.assertEqual(layered_mesh_refinements["node_bag"]["maximum_length_expr"], "0.025mm")
            self.assertEqual(layered_mesh_refinements["node_apple"]["assignment_name"], "apple")
            self.assertEqual(layered_mesh_refinements["node_apple"]["maximum_length_expr"], "15mm")
            self.assertEqual(layered_manifest["mesh_policy_recommendations"], [])

            body_manifest = yaml_io.loads(
                (Path(cases["body_material_grid_mesh_refinement"]["output_dir"]) / "hfss_manifest.yaml").read_text(
                    encoding="utf-8"
                )
            )
            mesh_refinements = body_manifest["mesh_refinements"]
            self.assertEqual(len(mesh_refinements), 2)
            self.assertEqual(mesh_refinements[0]["target_node"], "node_body_torso")
            self.assertEqual(mesh_refinements[0]["maximum_length_expr"], "1mm")
            self.assertEqual(mesh_refinements[1]["target_node"], "node_grid_glass")
            self.assertEqual(mesh_refinements[1]["maximum_length_expr"], "8mm")
            self.assertEqual(body_manifest["mesh_policy_recommendations"], [])

            dynamic_manifest = yaml_io.loads(
                (
                    Path(cases["dynamic_body_packaging_mesh_refinement"]["output_dir"]) / "hfss_manifest.yaml"
                ).read_text(encoding="utf-8")
            )
            dynamic_mesh_refinements = dynamic_manifest["mesh_refinements"]
            dynamic_mesh = {item["target_node"]: item for item in dynamic_mesh_refinements}
            self.assertEqual(len(dynamic_mesh_refinements), 14)
            self.assertEqual(dynamic_mesh["node_body_arm"]["maximum_length_expr"], "18mm")
            self.assertEqual(dynamic_mesh["node_body_torso"]["assignment_name"], "moving_torso_phantom")
            self.assertEqual(dynamic_mesh["node_body_torso"]["maximum_length_expr"], "1mm")
            self.assertEqual(dynamic_mesh["node_box_front"]["maximum_length_expr"], "1mm")
            self.assertEqual(dynamic_mesh["node_box_back"]["maximum_length_expr"], "1mm")
            self.assertEqual(dynamic_mesh["node_box_top"]["maximum_length_expr"], "1mm")
            self.assertEqual(dynamic_mesh["node_bag_front"]["maximum_length_expr"], "0.1mm")
            self.assertEqual(dynamic_mesh["node_bag_back"]["maximum_length_expr"], "0.1mm")
            self.assertEqual(dynamic_mesh["node_bag_top"]["maximum_length_expr"], "0.1mm")
            self.assertEqual(dynamic_manifest["mesh_policy_recommendations"], [])

    def test_matrix_redacts_mesh_policy_review_note_in_saved_report(self) -> None:
        review_note = "matrix test reviewed unresolved HFSS mesh policy recommendations"
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report_path = Path(tmp) / "matrix_report.json"

            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=report_path,
                case_ids=["body_material_grid_mesh_refinement"],
                run_generated_preflight=False,
                clean_output=False,
                allow_mesh_policy_warnings=True,
                mesh_policy_review_note=review_note,
            )

            self.assertTrue(report["success"])
            self.assertNotIn("mesh_policy_review_note", report)
            note_audit = report["mesh_policy_review_note_audit"]
            self.assertTrue(note_audit["present"])
            self.assertEqual(note_audit["sha256"], hashlib.sha256(review_note.encode("utf-8")).hexdigest())
            self.assertEqual(note_audit["line_count"], 1)
            self.assertEqual(note_audit["char_count"], len(review_note))
            case = report["cases"][0]
            self.assertIn("--mesh-policy-review-note", case["runner_command"])
            self.assertIn("<redacted:mesh_policy_review_note>", case["runner_command"])
            self.assertNotIn(review_note, case["runner_command"])
            self.assertNotIn(review_note, canonical_report_path(report_path).read_text(encoding="utf-8"))

    def test_expected_loss_codes_imply_generated_script_needles(self) -> None:
        script_needles = [
            "create_plane_wave_excitations",
            "hfss.plane_wave",
            "create_open_region_boundaries",
            "hfss.create_open_region",
            "export_near_field_volume_outputs",
            "hfss.post.export_field_file_on_grid",
            "apply_length_mesh_refinements",
            "mesh_refinement_specs",
            "assign_length_mesh",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "run_hfss.py"
            script_path.write_text("\n".join(script_needles), encoding="utf-8")
            case = {
                "expected_loss_codes": [
                    "hfss_plane_wave_auto_excitation",
                    "hfss_open_region_auto_boundary",
                    "hfss_near_field_volume_auto_export",
                    "hfss_mesh_length_auto_refinement",
                ],
                "script_needles": [],
            }
            translation = SimpleNamespace(
                losses=[SimpleNamespace(code=code) for code in case["expected_loss_codes"]]
            )

            checks = _generation_checks(case, translation, {}, script_path, [])

        checks_by_name = {check["name"]: check for check in checks}
        for needle in script_needles:
            check_name = f"script_contains:{needle}"
            self.assertIn(check_name, checks_by_name)
            self.assertTrue(checks_by_name[check_name]["success"], check_name)

    def test_observed_auto_loss_codes_imply_generated_script_needles(self) -> None:
        script_needles = [
            "create_floquet_port_excitations",
            "hfss.create_floquet_port",
            "create_periodic_boundaries",
            "hfss.assign_lattice_pair",
            "export_sparameter_touchstone_outputs",
            "hfss.export_touchstone",
        ]
        observed_loss_codes = [
            "hfss_floquet_auto_port_sheet",
            "hfss_periodic_auto_boundary_sheets",
            "hfss_sparameter_touchstone_auto_export",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "run_hfss.py"
            script_path.write_text("\n".join(script_needles), encoding="utf-8")
            case = {
                "expected_loss_codes": [],
                "script_needles": [],
            }
            translation = SimpleNamespace(losses=[SimpleNamespace(code=code) for code in observed_loss_codes])

            checks = _generation_checks(case, translation, {}, script_path, [])

        checks_by_name = {check["name"]: check for check in checks}
        for needle in script_needles:
            check_name = f"script_contains:{needle}"
            self.assertIn(check_name, checks_by_name)
            self.assertTrue(checks_by_name[check_name]["success"], check_name)
        for code in observed_loss_codes:
            check_name = f"auto_loss_script_contract:{code}"
            self.assertIn(check_name, checks_by_name)
            self.assertTrue(checks_by_name[check_name]["success"], check_name)

    def test_unmapped_observed_auto_loss_code_fails_script_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "run_hfss.py"
            script_path.write_text("", encoding="utf-8")
            case = {
                "expected_loss_codes": [],
                "script_needles": [],
            }
            translation = SimpleNamespace(losses=[SimpleNamespace(code="hfss_new_auto_lowering")])

            checks = _generation_checks(case, translation, {}, script_path, [])

        checks_by_name = {check["name"]: check for check in checks}
        contract_check = checks_by_name["auto_loss_script_contract:hfss_new_auto_lowering"]
        self.assertFalse(contract_check["success"])
        self.assertIn("must define generated-runner script needles", contract_check["message"])
        case_summary = _auto_loss_script_contract_summary(checks)
        self.assertFalse(case_summary["success"])
        self.assertEqual(case_summary["unmapped_codes"], ["hfss_new_auto_lowering"])
        matrix_summary = _matrix_auto_loss_script_contract_summary(
            [{"id": "synthetic_unmapped", "auto_loss_script_contract_summary": case_summary}]
        )
        self.assertFalse(matrix_summary["success"])
        self.assertEqual(matrix_summary["checked_case_count"], 1)
        self.assertEqual(matrix_summary["unmapped_codes"], ["hfss_new_auto_lowering"])
        self.assertEqual(matrix_summary["failures"][0]["case_id"], "synthetic_unmapped")

    @unittest.skipUnless(_pyaedt_available(), "PyAEDT is not importable; generated-runner preflight requires it.")
    def test_matrix_runs_real_generated_preflight_for_terminal_sheet_source_group_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=Path(tmp) / "matrix_report.json",
                case_ids=["terminal_sheet_source_group"],
                run_generated_preflight=True,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["case_count"], 1)
            case = report["cases"][0]
            self.assertEqual(case["id"], "terminal_sheet_source_group")
            self.assertEqual(case["status"], "preflight_ready")
            self.assertTrue(case["fixture_validation"]["success"])
            self.assertTrue(case["generated_runner_preflight"]["attempted"])
            self.assertTrue(case["generated_runner_preflight"]["success"], case["generated_runner_preflight"])
            self.assertEqual(case["generated_runner_preflight"]["runner_report"]["solution_type"], "Terminal")
            checks = {check["name"]: check for check in case["checks"]}
            self.assertTrue(checks["expected_loss:hfss_far_field_terminal_source_weighted_auto_export"]["success"])
            self.assertTrue(checks["expected_loss:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(
                checks["auto_loss_script_contract:hfss_far_field_terminal_source_weighted_auto_export"]["success"]
            )
            self.assertTrue(checks["auto_loss_script_contract:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(case["mesh_policy_launch_gate"]["ready"])
            self.assertEqual(case["mesh_policy_launch_gate"]["blockers"], [])
            self.assertTrue(checks["generated_preflight_solution_type"]["success"])
            self.assertFalse(case["execution"]["attempted"])

    @unittest.skipUnless(_pyaedt_available(), "PyAEDT is not importable; generated-runner preflight requires it.")
    def test_matrix_runs_real_generated_preflight_for_lumped_port_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=Path(tmp) / "matrix_report.json",
                case_ids=["lumped_port_touchstone"],
                run_generated_preflight=True,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["case_count"], 1)
            self.assertEqual(report["live_case_count"], 0)
            self.assertEqual(report["failed_cases"], [])
            case = report["cases"][0]
            self.assertEqual(case["id"], "lumped_port_touchstone")
            self.assertEqual(case["status"], "preflight_ready")
            self.assertFalse(case["live_attempted"])
            self.assertFalse(case["execution"]["attempted"])
            self.assertFalse(case["export_check"]["attempted"])

            preflight = case["generated_runner_preflight"]
            self.assertTrue(preflight["attempted"])
            self.assertTrue(preflight["success"], preflight)
            self.assertEqual(preflight["returncode"], 0)
            self.assertIn("--preflight", preflight["command"])
            self.assertNotIn("--solve", preflight["command"])
            runner_report = preflight["runner_report"]
            self.assertEqual(runner_report["status"], "preflight_passed")
            self.assertEqual(runner_report["solution_type"], "Modal")
            runtime = runner_report["runtime_contract"]
            python_version = ".".join(map(str, sys.version_info[:3]))
            self.assertEqual(runtime["expected"]["python"], python_version)
            self.assertEqual(runtime["observed"]["python"], python_version)
            self.assertEqual(runtime["observed"]["python_implementation"], "cpython")
            self.assertEqual(runtime["observed"]["python_executable"], str(Path(sys.executable).resolve()))
            self.assertEqual(runtime["observed"]["python_release_level"], "final")
            self.assertEqual(runtime["observed"]["python_release_serial"], 0)
            self.assertEqual(runtime["preflight"], {
                "python_versions": ["3.11.7", "3.12.16"], "python_implementation": "cpython",
                "python_release_level": "final", "native_execution_authorized": False, "native_python": "3.11.7",
            })
            self.assertEqual(
                runner_report["release_desktop"],
                {"attempted": False, "reason": "preflight_no_desktop_created"},
            )
            checks = {check["name"]: check for check in case["checks"]}
            self.assertTrue(checks["expected_loss:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(checks["auto_loss_script_contract:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(case["mesh_policy_launch_gate"]["ready"])
            self.assertEqual(case["mesh_policy_launch_gate"]["blockers"], [])
            compact_summary = _compact_matrix_summary(report)
            contract_preflight = compact_summary["contract_preflight"]
            self.assertEqual(contract_preflight["checked_case_count"], 1)
            self.assertEqual(contract_preflight["success_case_count"], 1)
            self.assertGreaterEqual(contract_preflight["totals"]["setup_contract_count"], 1)
            self.assertGreaterEqual(contract_preflight["totals"]["source_boundary_call_kwargs_contract_count"], 1)
            self.assertGreaterEqual(contract_preflight["totals"]["output_call_kwargs_contract_count"], 1)
            case_contracts = contract_preflight["cases"][0]
            self.assertEqual(case_contracts["case_id"], "lumped_port_touchstone")
            self.assertTrue(case_contracts["setup"]["success"])
            self.assertTrue(case_contracts["source_boundary"]["success"])
            self.assertTrue(case_contracts["outputs"]["success"])

    @unittest.skipUnless(_pyaedt_available(), "PyAEDT is not importable; generated-runner preflight requires it.")
    def test_matrix_runs_real_generated_preflight_for_body_mesh_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=Path(tmp) / "matrix_report.json",
                case_ids=["body_material_grid_mesh_refinement"],
                run_generated_preflight=True,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["case_count"], 1)
            case = report["cases"][0]
            self.assertEqual(case["id"], "body_material_grid_mesh_refinement")
            self.assertEqual(case["status"], "preflight_ready")
            self.assertFalse(case["live_attempted"])
            self.assertFalse(case["execution"]["attempted"])

            checks = {check["name"]: check for check in case["checks"]}
            self.assertTrue(checks["expected_loss:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(checks["forbidden_loss:hfss_mesh_policy_recommendations"]["success"])
            torso_mesh_check = next(
                check
                for check in case["checks"]
                if check["name"].startswith("expected_mesh_refinement:")
                and check.get("expected", {}).get("target_node") == "node_body_torso"
            )
            self.assertTrue(torso_mesh_check["success"])
            preflight = case["generated_runner_preflight"]
            self.assertTrue(preflight["attempted"])
            self.assertTrue(preflight["success"], preflight)
            self.assertEqual(preflight["returncode"], 0)
            self.assertEqual(preflight["runner_report"]["status"], "preflight_passed")
            self.assertEqual(preflight["runner_report"]["solution_type"], "Modal")

    @unittest.skipUnless(_pyaedt_available(), "PyAEDT is not importable; generated-runner preflight requires it.")
    def test_matrix_runs_real_generated_preflight_for_layered_packaging_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=Path(tmp) / "matrix_report.json",
                case_ids=["layered_packaging_material_grid"],
                run_generated_preflight=True,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["case_count"], 1)
            case = report["cases"][0]
            self.assertEqual(case["id"], "layered_packaging_material_grid")
            self.assertEqual(case["status"], "preflight_ready")
            self.assertFalse(case["live_attempted"])
            self.assertFalse(case["execution"]["attempted"])

            checks = {check["name"]: check for check in case["checks"]}
            self.assertTrue(checks["expected_loss:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(checks["forbidden_loss:hfss_mesh_policy_recommendations"]["success"])
            bag_mesh_check = next(
                check
                for check in case["checks"]
                if check["name"].startswith("expected_mesh_refinement:")
                and check.get("expected", {}).get("target_node") == "node_bag"
            )
            self.assertTrue(bag_mesh_check["success"])
            preflight = case["generated_runner_preflight"]
            self.assertTrue(preflight["attempted"])
            self.assertTrue(preflight["success"], preflight)
            self.assertEqual(preflight["returncode"], 0)
            self.assertEqual(preflight["runner_report"]["status"], "preflight_passed")
            self.assertEqual(preflight["runner_report"]["solution_type"], "Modal")

    @unittest.skipUnless(_pyaedt_available(), "PyAEDT is not importable; generated-runner preflight requires it.")
    def test_matrix_runs_real_generated_preflight_for_dynamic_mesh_case(self) -> None:
        # The generated project/result names are deliberately long. Keep this
        # preflight fixture independent of a checkout or release snapshot's depth.
        scratch_root = Path(tempfile.gettempdir()).parent / "tmp"
        scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch_root, prefix="h-") as tmp:
            output_dir = Path(tmp)
            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=Path(tmp) / "matrix_report.json",
                case_ids=["dynamic_body_packaging_mesh_refinement"],
                run_generated_preflight=True,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["case_count"], 1)
            case = report["cases"][0]
            self.assertEqual(case["id"], "dynamic_body_packaging_mesh_refinement")
            self.assertEqual(case["status"], "preflight_ready")
            self.assertFalse(case["live_attempted"])
            self.assertFalse(case["execution"]["attempted"])

            checks = {check["name"]: check for check in case["checks"]}
            self.assertTrue(checks["expected_loss:unsupported_node_motion"]["success"])
            self.assertTrue(checks["expected_loss:hfss_mesh_length_auto_refinement"]["success"])
            self.assertTrue(checks["forbidden_loss:hfss_mesh_policy_recommendations"]["success"])
            bag_mesh_check = next(
                check
                for check in case["checks"]
                if check["name"].startswith("expected_mesh_refinement:")
                and check.get("expected", {}).get("target_node") == "node_bag_back"
            )
            self.assertTrue(bag_mesh_check["success"])
            preflight = case["generated_runner_preflight"]
            self.assertTrue(preflight["attempted"])
            self.assertTrue(preflight["success"], preflight)
            self.assertEqual(preflight["returncode"], 0)
            self.assertEqual(preflight["runner_report"]["status"], "preflight_passed")
            self.assertEqual(preflight["runner_report"]["solution_type"], "Modal")

    def test_matrix_blocks_known_bad_terminal_case_before_generated_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=Path(tmp) / "matrix_report.json",
                case_ids=["terminal_lumped_source_group"],
                run_generated_preflight=True,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["case_count"], 1)
            case = report["cases"][0]
            self.assertEqual(case["id"], "terminal_lumped_source_group")
            self.assertEqual(case["status"], "translation_blocked_expected")
            self.assertFalse(case["generated_runner_preflight"]["attempted"])
            self.assertFalse(case["execution"]["attempted"])
            self.assertEqual(case["runner_command"], [])
            self.assertEqual(case["manifest_path"], "")
            self.assertTrue(case["fixture_validation"]["checked"])
            self.assertTrue(case["fixture_validation"]["success"])
            checks = {check["name"]: check for check in case["checks"]}
            self.assertTrue(
                checks["expected_translation_error:hfss_terminal_lumped_port_solid_conductors_unsupported"]["success"]
            )
            self.assertTrue(checks["translation_success_false"]["success"])
            self.assertTrue(checks["fixture_validation:terminal_fixture_line_start_contacts_signal"]["success"])
            self.assertTrue(checks["fixture_validation:terminal_fixture_line_end_contacts_reference"]["success"])
            self.assertFalse((output_dir / "terminal_lumped_source_group" / "run_hfss.py").exists())

    def test_matrix_allows_ready_dynamic_case_through_mesh_policy_gate(self) -> None:
        retained_hash_before = (
            hashlib.sha256(DEFAULT_LIVE_HISTORY_PATH.read_bytes()).hexdigest()
            if DEFAULT_LIVE_HISTORY_PATH.is_file()
            else None
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            with mock.patch(
                "validation.hfss_generated_runner_matrix.smoke._execute_generated_runner_preflight",
                return_value={"attempted": True, "success": True, "runner_report": {"status": "preflight_passed", "solution_type": "Modal"}},
            ), mock.patch(
                "validation.hfss_generated_runner_matrix.smoke._live_run_preflight",
                return_value=_available_license_live_preflight(available_count=1),
            ), mock.patch(
                "validation.hfss_generated_runner_matrix._validate_live_output_manifest",
                return_value={"success": True, "exported_files": ["dynamic_body_packaging_mesh_refinement.fld"]},
            ), mock.patch("validation.hfss_generated_runner_matrix.smoke._execute_generated_runner") as execute_mock:
                execute_mock.return_value = {
                    "status": "completed",
                    "returncode": 0,
                    "runner_pid": 12345,
                    "runner_started_at": "2026-06-24T09:40:00",
                    "runner_finished_at": "2026-06-24T09:40:01",
                    "stdout_tail": "",
                    "stderr_tail": "",
                    "message": "Generated HFSS runner completed.",
                }
                report = run_hfss_generated_runner_matrix(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "matrix_report.json",
                    case_ids=["dynamic_body_packaging_mesh_refinement"],
                    live_case_ids=["dynamic_body_packaging_mesh_refinement"],
                    allow_launch=True,
                    run_generated_preflight=True,
                    clean_output=False,
                    check_processes=False,
                    timeout_seconds=120,
                )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["failed_cases"], [])
            self.assertEqual(report["live_case_count"], 1)
            case = report["cases"][0]
            self.assertEqual(case["status"], "completed")
            self.assertTrue(case["live_attempted"])
            self.assertTrue(case["execution"]["attempted"])
            self.assertTrue(case["mesh_policy_launch_gate"]["ready"])
            self.assertEqual(case["mesh_policy_launch_gate"]["blockers"], [])
            execute_mock.assert_called_once()
        retained_hash_after = (
            hashlib.sha256(DEFAULT_LIVE_HISTORY_PATH.read_bytes()).hexdigest()
            if DEFAULT_LIVE_HISTORY_PATH.is_file()
            else None
        )
        self.assertEqual(retained_hash_after, retained_hash_before)

    def test_matrix_blocks_zero_license_feature_before_live_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "matrix"
            with mock.patch(
                "validation.hfss_generated_runner_matrix.smoke._execute_generated_runner_preflight",
                return_value={"attempted": True, "success": True, "runner_report": {"status": "preflight_passed", "solution_type": "Modal"}},
            ), mock.patch(
                "validation.hfss_generated_runner_matrix.smoke._live_run_preflight",
                return_value=_zero_license_live_preflight(),
            ), mock.patch("validation.hfss_generated_runner_matrix.smoke._execute_generated_runner") as execute_mock:
                report = run_hfss_generated_runner_matrix(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "matrix_report.json",
                    case_ids=["lumped_port_touchstone"],
                    live_case_ids=["lumped_port_touchstone"],
                    allow_launch=True,
                    run_generated_preflight=True,
                    clean_output=False,
                    check_processes=False,
                    timeout_seconds=120,
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "failed")
            case = report["cases"][0]
            self.assertEqual(case["status"], "live_preflight_blocked")
            self.assertEqual(case["reason"], "license_feature_unavailable")
            self.assertFalse(case["live_attempted"])
            self.assertFalse(case["execution"]["attempted"])
            self.assertTrue(case["live_license_feature_gate"]["blocked"])
            self.assertEqual(case["live_license_feature_gate"]["available_count"], 0)
            execute_mock.assert_not_called()

    def test_matrix_license_gated_retry_defers_zero_license_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_matrix.smoke._hfss_processes",
            return_value=[],
        ), mock.patch(
            "validation.hfss_generated_runner_matrix.smoke._execute_generated_runner_preflight",
            return_value={"attempted": True, "success": True, "runner_report": {"status": "preflight_passed", "solution_type": "Modal"}},
        ), mock.patch(
            "validation.hfss_generated_runner_matrix.smoke._live_run_preflight",
            return_value=_zero_license_live_preflight(),
        ), mock.patch("validation.hfss_generated_runner_matrix.smoke._execute_generated_runner") as execute_mock:
            root = Path(tmp)
            report = run_hfss_generated_runner_matrix_license_gated_retry(
                output_dir=root / "matrix",
                report_path=root / "retry.json",
                live_history_path=None,
                case_id="lumped_port_touchstone",
                allow_launch=True,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "deferred_license_unavailable")
            self.assertFalse(report["ready"])
            self.assertFalse(report["live_attempted"])
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["license_gate"]["reason"], "license_feature_unavailable")
            self.assertEqual(report["license_gate"]["available_count"], 0)
            self.assertEqual(report["retry_decision"]["decision"], "defer_before_launch")
            self.assertEqual(report["retry_decision"]["reason"], "license_feature_unavailable")
            self.assertTrue(report["retry_decision"]["live_requested"])
            self.assertFalse(report["retry_decision"]["live_attempted"])
            self.assertEqual(report["retry_decision"]["license_available_count"], 0)
            written = read_report(root / "retry.json")
            self.assertEqual(written["status"], "deferred_license_unavailable")
            self.assertEqual(written["retry_decision"]["decision"], "defer_before_launch")
            execute_mock.assert_not_called()

    def test_matrix_license_gated_retry_reports_ready_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_matrix.smoke._hfss_processes",
            return_value=[],
        ), mock.patch(
            "validation.hfss_generated_runner_matrix.smoke._execute_generated_runner_preflight",
            return_value={"attempted": True, "success": True, "runner_report": {"status": "preflight_passed", "solution_type": "Modal"}},
        ), mock.patch(
            "validation.hfss_generated_runner_matrix.smoke._live_run_preflight",
            return_value=_available_license_live_preflight(available_count=2),
        ):
            report = run_hfss_generated_runner_matrix_license_gated_retry(
                output_dir=Path(tmp) / "matrix",
                report_path=Path(tmp) / "retry.json",
                live_history_path=None,
                case_id="lumped_port_touchstone",
                allow_launch=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "ready_for_live_retry")
            self.assertTrue(report["ready"])
            self.assertFalse(report["live_attempted"])
            self.assertEqual(report["license_gate"]["available_count"], 2)
            self.assertEqual(report["retry_decision"]["decision"], "ready_for_supervised_launch")
            self.assertFalse(report["retry_decision"]["live_requested"])
            self.assertTrue(report["retry_decision"]["license_ready"])

    def test_terminal_matrix_fixture_port_sheet_touches_patch_and_ground(self) -> None:
        terminal_case = next(case for case in _matrix_cases(DEFAULT_FIXTURES_DIR) if case["id"] == "terminal_lumped_source_group")
        simir = terminal_case["simir"]
        feed_frame = next(frame for frame in simir["frames"] if frame["id"] == "frame_feed_port")
        port_node = next(node for node in simir["nodes"] if node["id"] == "node_lumped_port_sheet")
        excitation = simir["excitations"][0]

        self.assertEqual(feed_frame["transform"]["translation"], [0.0, MATRIX_PORT_Y_MM, MATRIX_PORT_CENTER_Z_MM])
        self.assertEqual(
            simir["boundaries"],
            [
                {
                    "id": "boundary_terminal_open_region",
                    "kind": "radiation",
                    "target": "domain",
                    "properties": {"all_sides": True},
                }
            ],
        )
        self.assertEqual(port_node["geometry"]["parameters"]["orientation"], "ZX")
        self.assertEqual(port_node["geometry"]["parameters"]["size"], [MATRIX_PORT_HEIGHT_MM, MATRIX_PORT_X_WIDTH_MM])
        self.assertEqual(
            excitation["waveform"]["integration_line"],
            {
                "start": [0.0, MATRIX_PORT_Y_MM, MATRIX_PATCH_TOP_Z_MM],
                "end": [0.0, MATRIX_PORT_Y_MM, MATRIX_GROUND_Z_MM],
            },
        )

    def test_terminal_matrix_fixture_validation_rejects_detached_integration_line(self) -> None:
        terminal_case = next(case for case in _matrix_cases(DEFAULT_FIXTURES_DIR) if case["id"] == "terminal_lumped_source_group")
        simir = json.loads(json.dumps(terminal_case["simir"]))
        simir["excitations"][0]["waveform"]["integration_line"]["start"] = [6.0, MATRIX_PORT_Y_MM, MATRIX_PATCH_TOP_Z_MM]

        validation = _terminal_lumped_source_group_fixture_validation(simir)

        self.assertTrue(validation["checked"])
        self.assertFalse(validation["success"])
        self.assertIn("terminal_fixture_line_in_port_sheet", validation["errors"])
        self.assertIn("terminal_fixture_line_start_contacts_signal", validation["errors"])

    def test_live_history_merges_successful_case_evidence_by_case_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_path = root / "history.json"
            first_report_path = root / "first_report.json"
            second_report_path = root / "second_report.json"

            first_history = _update_live_history(
                _live_report("weighted_floquet_source_group", root),
                history_path,
                first_report_path,
            )
            self.assertEqual(first_history["completed_case_ids"], ["weighted_floquet_source_group"])

            second_history = _update_live_history(
                _live_report("terminal_lumped_source_group", root),
                history_path,
                second_report_path,
            )
            self.assertEqual(
                second_history["completed_case_ids"],
                ["terminal_lumped_source_group", "weighted_floquet_source_group"],
            )
            persisted = read_report(history_path)
            self.assertIn("weighted_floquet_source_group", persisted["case_results"])
            self.assertIn("terminal_lumped_source_group", persisted["case_results"])

            blocked = _live_report("near_field_explicit_grid", root)
            blocked["cases"][0]["cleanup"]["remaining_project_artifacts"] = ["near_field_explicit_grid.aedt"]
            blocked_history = _update_live_history(blocked, history_path, root / "blocked_report.json")
            self.assertEqual(blocked_history, {})
            persisted_after_blocked = read_report(history_path)
            self.assertNotIn("near_field_explicit_grid", persisted_after_blocked["case_results"])

    def test_live_history_backfills_existing_latest_report_before_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "latest.json"
            history_path = root / "history.json"
            report_path.write_text(json.dumps(_live_report("weighted_floquet_source_group", root)), encoding="utf-8")

            history = _backfill_live_history_from_existing_report(report_path, history_path)

            self.assertEqual(history["completed_case_ids"], ["weighted_floquet_source_group"])
            persisted = read_report(history_path)
            self.assertIn("weighted_floquet_source_group", persisted["case_results"])

    def test_live_history_rejects_test_double_evidence_without_mutating_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_path = root / "history.json"
            history_path.write_text('{"schema_version": 2, "case_results": {}}\n', encoding="utf-8")
            before_hash = hashlib.sha256(history_path.read_bytes()).hexdigest()
            report = _live_report("weighted_floquet_source_group", root)
            report["cases"][0]["execution"]["evidence_mode"] = "test_double_or_unattested_executor"

            history = _update_live_history(report, history_path, root / "mocked_report.json")

            self.assertEqual(history, {})
            self.assertEqual(hashlib.sha256(history_path.read_bytes()).hexdigest(), before_hash)

    def test_matrix_finalize_sanitizes_legacy_mesh_policy_review_note_leaks(self) -> None:
        review_note = "legacy matrix reviewed unresolved HFSS mesh policy recommendations"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "latest.json"
            history_path = root / "history.json"
            report = _live_report("weighted_floquet_source_group", root)
            report["mesh_policy_review_note"] = review_note
            case = report["cases"][0]
            case["runner_command"] = [
                "python",
                "run_hfss.py",
                "--mesh-policy-review-note",
                review_note,
            ]
            case["mesh_policy_launch_gate"] = {
                "review_override": {
                    "review_note": review_note,
                }
            }

            finalized = _finalize_report(report, report_path, history_path)
            saved_text = canonical_report_path(report_path).read_text(encoding="utf-8")
            history_text = canonical_report_path(history_path).read_text(encoding="utf-8")

        self.assertNotIn(review_note, saved_text)
        self.assertNotIn(review_note, history_text)
        self.assertEqual(finalized["mesh_policy_review_note"], "<redacted:mesh_policy_review_note>")
        self.assertEqual(finalized["cases"][0]["runner_command"][-1], "<redacted:mesh_policy_review_note>")
        self.assertEqual(
            finalized["cases"][0]["mesh_policy_launch_gate"]["review_override"]["review_note"],
            "<redacted:mesh_policy_review_note>",
        )

    def test_compact_summary_surfaces_contract_preflight_and_cleanup_status(self) -> None:
        report = {
            "success": True,
            "status": "preflight_ready",
            "message": "summary test",
            "created_at": "2026-06-23T22:15:00",
            "report_path": "C:/tmp/latest.json",
            "live_history_path": "C:/tmp/history.json",
            "output_dir": "C:/tmp/matrix",
            "allow_launch": False,
            "run_generated_preflight": True,
            "check_processes": True,
            "case_count": 2,
            "live_case_count": 0,
            "failed_cases": [],
            "auto_loss_script_contract_summary": {
                "checked": True,
                "success": True,
                "case_count": 2,
                "checked_case_count": 1,
                "total_code_checks": 3,
                "mapped_codes": [
                    "hfss_plane_wave_auto_excitation",
                    "hfss_near_field_volume_auto_export",
                    "hfss_mesh_length_auto_refinement",
                ],
                "unmapped_codes": [],
                "failures": [],
            },
            "cases": [
                {
                    "id": "synthetic_mesh_policy_blocker",
                    "status": "preflight_ready",
                    "generated_runner_preflight": {
                        "attempted": True,
                        "success": True,
                        "runner_report": {
                            "checks": [
                                {
                                    "name": "setup_lowering_contracts_valid",
                                    "success": True,
                                    "checked_count": 1,
                                    "invalid_count": 0,
                                    "setup_contract_count": 1,
                                    "frequency_sweep_contract_count": 2,
                                    "setup_contracts": [{"command": "hfss.create_setup"}],
                                    "frequency_sweep_contracts": [
                                        {"command": "hfss.create_linear_count_sweep"},
                                        {"command": "hfss.create_linear_count_sweep"},
                                    ],
                                },
                                {
                                    "name": "source_boundary_lowering_valid",
                                    "success": True,
                                    "checked_excitation_count": 1,
                                    "invalid_excitation_count": 0,
                                    "checked_boundary_count": 1,
                                    "invalid_boundary_count": 0,
                                    "lowering_contract_count": 2,
                                    "source_lowering_contracts": [
                                        {"command": "hfss.lumped_port", "call_kwargs": {"assignment": "patch"}},
                                    ],
                                    "boundary_lowering_contracts": [
                                        {
                                            "command": "hfss.assign_radiation_boundary_to_objects",
                                            "sheet_call_kwargs": {"name": "radiation_sheet"},
                                            "call_kwargs": {"assignment": "radiation_sheet"},
                                        },
                                    ],
                                },
                                {
                                    "name": "outputs_lowering_valid",
                                    "success": True,
                                    "checked_count": 2,
                                    "invalid_count": 0,
                                    "lowerable_output_count": 2,
                                    "output_lowering_contract_count": 2,
                                    "output_lowering_contracts": [
                                        {"command": "hfss.export_touchstone", "call_kwargs": {"sweep": "LastAdaptive"}},
                                        {
                                            "command": "hfss.post.export_report_to_csv",
                                            "report_call_kwargs": {"expressions": "GainTotal"},
                                            "setup_call_kwargs": {"name": "MetaClaw_Sphere"},
                                        },
                                    ],
                                },
                            ],
                        },
                    },
                    "mesh_policy_launch_gate": {
                        "checked": True,
                        "ready": False,
                        "blockers": [
                            {
                                "reason": "hfss_mesh_policy_recommendations",
                                "recommendations": [
                                    {
                                        "target_node": "node_body_torso",
                                        "status": "missing_local_refinement",
                                        "reason_codes": ["material_slot_thickness"],
                                        "recommended_max_cell_size_expr": "1mm",
                                        "existing_max_cell_size_expr": "",
                                    }
                                ],
                            }
                        ],
                    },
                    "cleanup": {
                        "cleanup_errors": [],
                        "processes_remaining_after_cleanup": [],
                        "project_stem_leftovers": [],
                        "remaining_project_artifacts": [],
                    },
                },
                {
                    "id": "terminal_lumped_source_group",
                    "status": "translation_blocked_expected",
                    "message": "HFSS adapter blocked a known unsupported case before generating or launching AEDT artifacts.",
                    "translation": {
                        "losses": [
                            {
                                "code": "hfss_terminal_lumped_port_solid_conductors_unsupported",
                                "severity": "error",
                            }
                        ],
                    },
                    "checks": [
                        {
                            "name": "expected_translation_error:hfss_terminal_lumped_port_solid_conductors_unsupported",
                            "success": True,
                        }
                    ],
                    "generated_runner_preflight": {"attempted": False},
                    "cleanup": {},
                },
            ],
        }

        summary = _compact_matrix_summary(report)

        self.assertNotIn("cases", summary)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["case_count"], 2)
        self.assertEqual(summary["case_statuses"]["synthetic_mesh_policy_blocker"], "preflight_ready")
        self.assertEqual(summary["translation_blocked_expected_case_ids"], ["terminal_lumped_source_group"])
        self.assertEqual(
            summary["translation_blocks"],
            [
                {
                    "case_id": "terminal_lumped_source_group",
                    "message": "HFSS adapter blocked a known unsupported case before generating or launching AEDT artifacts.",
                    "expected_error_codes": ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
                    "failed_expected_error_codes": [],
                    "error_codes": ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
                    "loss_codes": ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
                }
            ],
        )
        self.assertEqual(summary["mesh_policy_review"]["checked_case_count"], 1)
        self.assertEqual(summary["mesh_policy_review"]["blocked_case_ids"], ["synthetic_mesh_policy_blocker"])
        self.assertEqual(summary["mesh_policy_review"]["blocked_case_count"], 1)
        self.assertEqual(summary["mesh_policy_review"]["blocker_reasons"], ["hfss_mesh_policy_recommendations"])
        self.assertEqual(summary["mesh_policy_review"]["total_recommendation_count"], 1)
        self.assertEqual(
            summary["mesh_policy_review"]["cases"][0]["recommendations"],
            [
                {
                    "target_node": "node_body_torso",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                    "existing_max_cell_size_expr": "",
                }
            ],
        )
        self.assertEqual(summary["generated_preflight"]["attempted_count"], 1)
        self.assertEqual(summary["generated_preflight"]["success_count"], 1)
        self.assertEqual(summary["contract_preflight"]["checked_case_count"], 1)
        self.assertEqual(summary["contract_preflight"]["success_case_count"], 1)
        self.assertEqual(summary["contract_preflight"]["failed_case_ids"], [])
        self.assertEqual(
            summary["contract_preflight"]["totals"],
            {
                "setup_contract_count": 1,
                "frequency_sweep_contract_count": 2,
                "setup_call_kwargs_contract_count": 0,
                "source_boundary_contract_count": 2,
                "source_boundary_call_kwargs_contract_count": 2,
                "output_contract_count": 2,
                "output_call_kwargs_contract_count": 2,
            },
        )
        self.assertEqual(
            summary["contract_preflight"]["cases"][0],
            {
                "case_id": "synthetic_mesh_policy_blocker",
                "preflight_success": True,
                "setup": {
                    "checked": True,
                    "success": True,
                    "checked_count": 1,
                    "invalid_count": 0,
                    "setup_contract_count": 1,
                    "frequency_sweep_contract_count": 2,
                    "call_kwargs_contract_count": 0,
                },
                "source_boundary": {
                    "checked": True,
                    "success": True,
                    "checked_excitation_count": 1,
                    "invalid_excitation_count": 0,
                    "checked_boundary_count": 1,
                    "invalid_boundary_count": 0,
                    "source_contract_count": 1,
                    "boundary_contract_count": 1,
                    "lowering_contract_count": 2,
                    "call_kwargs_contract_count": 2,
                },
                "outputs": {
                    "checked": True,
                    "success": True,
                    "checked_count": 2,
                    "invalid_count": 0,
                    "lowerable_output_count": 2,
                    "output_contract_count": 2,
                    "call_kwargs_contract_count": 2,
                },
            },
        )
        self.assertEqual(summary["auto_loss_script_contract"]["mapped_code_count"], 3)
        self.assertIn(
            "hfss_near_field_volume_auto_export",
            summary["auto_loss_script_contract"]["mapped_codes"],
        )
        self.assertIn(
            "hfss_mesh_length_auto_refinement",
            summary["auto_loss_script_contract"]["mapped_codes"],
        )
        self.assertEqual(summary["process_hygiene"]["cases_with_remaining_processes"], [])

    def test_compact_summary_validator_rejects_cases_payload(self) -> None:
        report = {
            "success": True,
            "status": "preflight_ready",
            "message": "summary validation test",
            "created_at": "2026-06-23T23:15:00",
            "report_path": "C:/tmp/latest.json",
            "summary_report_path": "C:/tmp/latest_summary.json",
            "live_history_path": "C:/tmp/history.json",
            "output_dir": "C:/tmp/matrix",
            "allow_launch": False,
            "run_generated_preflight": True,
            "check_processes": True,
            "case_count": 1,
            "live_case_count": 0,
            "failed_cases": [],
            "auto_loss_script_contract_summary": {
                "checked": True,
                "success": True,
                "case_count": 1,
                "checked_case_count": 1,
                "total_code_checks": 1,
                "mapped_codes": ["hfss_lumped_port_auto_sheet"],
                "unmapped_codes": [],
                "failures": [],
            },
            "cases": [
                {
                    "id": "lumped_port_touchstone",
                    "status": "preflight_ready",
                    "generated_runner_preflight": {"attempted": True, "success": True},
                    "cleanup": {},
                }
            ],
        }
        summary = _compact_matrix_summary(report)
        corrupted_summary = dict(summary)
        corrupted_summary["cases"] = report["cases"]

        validation = validate_compact_matrix_summary(report, corrupted_summary)

        self.assertTrue(validation["checked"])
        self.assertFalse(validation["success"])
        self.assertIn("summary_no_cases_payload", validation["errors"])
        self.assertIn("summary_no_unexpected_fields", validation["errors"])

    def test_validate_summary_report_cli_checks_existing_artifacts_without_rerun(self) -> None:
        report = {
            "success": True,
            "status": "preflight_ready",
            "message": "summary artifact validation",
            "created_at": "2026-06-23T23:45:00",
            "allow_launch": False,
            "run_generated_preflight": True,
            "check_processes": True,
            "case_count": 1,
            "live_case_count": 0,
            "failed_cases": [],
            "auto_loss_script_contract_summary": {
                "checked": True,
                "success": True,
                "case_count": 1,
                "checked_case_count": 1,
                "total_code_checks": 1,
                "mapped_codes": ["hfss_lumped_port_auto_sheet"],
                "unmapped_codes": [],
                "failures": [],
            },
            "cases": [
                {
                    "id": "lumped_port_touchstone",
                    "status": "preflight_ready",
                    "generated_runner_preflight": {"attempted": True, "success": True},
                    "cleanup": {},
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "matrix_report.json"
            summary_path = root / "matrix_summary.json"
            validation_path = root / "matrix_summary_validation.json"
            report["report_path"] = str(report_path)
            report["summary_report_path"] = str(summary_path)
            summary = _compact_matrix_summary(report)
            report["summary_report_validation"] = validate_compact_matrix_summary(report, summary)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            persisted_validation_path = root / "manual_validation.json"
            write_compact_matrix_summary_validation_report(
                validate_compact_matrix_summary_artifacts(report_path, summary_path),
                persisted_validation_path,
            )
            self.assertTrue(canonical_report_path(persisted_validation_path).is_file())
            self.assertTrue(read_report(persisted_validation_path)["success"])

            stdout = io.StringIO()
            with mock.patch(
                "validation.hfss_generated_runner_matrix.run_hfss_generated_runner_matrix",
                side_effect=AssertionError("matrix should not rerun for artifact validation"),
            ), contextlib.redirect_stdout(stdout):
                exit_code = matrix_main(
                    [
                        "--validate-summary-report",
                        "--report",
                        str(report_path),
                        "--summary-report",
                        str(summary_path),
                        "--summary-validation-report",
                        str(validation_path),
                    ]
                )

            payload = load_yaml(stdout.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertTrue(payload["success"])
            self.assertEqual(payload["errors"], [])
            self.assertEqual(payload["validation_report_path"], str(canonical_report_path(validation_path)))
            saved_validation = read_report(validation_path)
            self.assertTrue(saved_validation["success"])
            self.assertEqual(saved_validation["validation_report_path"], str(canonical_report_path(validation_path)))
            self.assertTrue(validate_compact_matrix_summary_artifacts(report_path, summary_path)["success"])

            corrupted_summary = dict(summary)
            corrupted_summary["cases"] = report["cases"]
            summary_path.write_text(json.dumps(corrupted_summary, indent=2) + "\n", encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = matrix_main(
                    [
                        "--validate-summary-report",
                        "--report",
                        str(report_path),
                        "--summary-report",
                        str(summary_path),
                        "--summary-validation-report",
                        str(validation_path),
                    ]
                )

            payload = load_yaml(stdout.getvalue())
            self.assertEqual(exit_code, 4)
            self.assertFalse(payload["success"])
            self.assertIn("summary_no_cases_payload", payload["errors"])
            saved_validation = read_report(validation_path)
            self.assertFalse(saved_validation["success"])
            self.assertIn("summary_no_cases_payload", saved_validation["errors"])

    def test_main_summary_prints_compact_payload_without_full_cases(self) -> None:
        report = {
            "success": True,
            "status": "preflight_ready",
            "message": "mocked summary",
            "case_count": 1,
            "live_case_count": 0,
            "failed_cases": [],
            "run_generated_preflight": True,
            "auto_loss_script_contract_summary": {
                "checked": True,
                "success": True,
                "mapped_codes": ["hfss_lumped_port_auto_sheet"],
                "unmapped_codes": [],
                "failures": [],
            },
            "cases": [
                {
                    "id": "lumped_port_touchstone",
                    "status": "preflight_ready",
                    "generated_runner_preflight": {"attempted": True, "success": True},
                    "cleanup": {},
                }
            ],
        }
        stdout = io.StringIO()

        with mock.patch(
            "validation.hfss_generated_runner_matrix.run_hfss_generated_runner_matrix",
            return_value=report,
        ), contextlib.redirect_stdout(stdout):
            exit_code = matrix_main(["--summary"])

        payload = load_yaml(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertNotIn("cases", payload)
        self.assertEqual(payload["case_statuses"], {"lumped_port_touchstone": "preflight_ready"})
        self.assertEqual(payload["generated_preflight"]["attempted_count"], 1)

    def test_matrix_writes_compact_summary_report_from_real_translation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "matrix_report.json"
            summary_path = root / "matrix_summary.json"
            output_dir = root / "matrix"

            report = run_hfss_generated_runner_matrix(
                output_dir=output_dir,
                report_path=report_path,
                live_history_path=None,
                summary_report_path=summary_path,
                case_ids=["terminal_sheet_source_group"],
                run_generated_preflight=False,
                clean_output=False,
                timeout_seconds=120,
            )

            self.assertTrue(report["success"], report)
            self.assertEqual(report["summary_report_path"], str(canonical_report_path(summary_path)))
            self.assertTrue(report["summary_report_validation"]["success"])
            self.assertTrue(canonical_report_path(report_path).is_file())
            self.assertTrue(canonical_report_path(summary_path).is_file())
            full_report = read_report(report_path)
            summary = read_report(summary_path)
            self.assertIn("cases", full_report)
            self.assertTrue(full_report["summary_report_validation"]["success"])
            self.assertNotIn("cases", summary)
            self.assertEqual(summary["case_count"], 1)
            self.assertEqual(summary["case_statuses"], {"terminal_sheet_source_group": "translated"})
            self.assertEqual(summary["summary_report_path"], str(canonical_report_path(summary_path)))
            self.assertEqual(summary["generated_preflight"]["attempted_count"], 0)
            self.assertEqual(summary["contract_preflight"]["checked_case_count"], 0)
            self.assertTrue(summary["auto_loss_script_contract"]["success"])
            self.assertTrue(validate_compact_matrix_summary(full_report, summary)["success"])
            self.assertIn(
                "hfss_far_field_terminal_source_weighted_auto_export",
                summary["auto_loss_script_contract"]["mapped_codes"],
            )


def _zero_license_live_preflight() -> dict:
    return _available_license_live_preflight(available_count=0)


def _available_license_live_preflight(*, available_count: int) -> dict:
    return {
        "success": True,
        "checks": [],
        "warnings": [],
        "errors": [],
        "diagnostics": {
            "license_feature_probe": {
                "completed": True,
                "feature": "electronics_desktop",
                "available_count": available_count,
                "raw_available": available_count,
            }
        },
    }


def _live_report(case_id: str, root: Path) -> dict:
    output_dir = Path(root) / case_id
    results_dir = output_dir / "hfss_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    runner_path = output_dir / "run_hfss.py"
    simir_path = output_dir / "simir_input.json"
    output_manifest_path = results_dir / "hfss_output_manifest.json"
    runner_report_path = results_dir / "hfss_run_report.json"
    result_path = results_dir / "result.csv"
    runner_path.write_text("print('attested test fixture')\n", encoding="utf-8")
    simir_path.write_text(json.dumps({"metadata": {"id": case_id}}) + "\n", encoding="utf-8")
    result_path.write_text("Freq [GHz],S11\n5.8,-10\n", encoding="utf-8")
    bindings = {
        "success": True,
        "status": "completed",
        "input": str(simir_path),
        "project": str(output_dir / f"{case_id}.aedt"),
        "simir_id": case_id,
    }
    output_manifest_path.write_text(
        json.dumps({**bindings, "exported_files": [str(result_path)]}) + "\n",
        encoding="utf-8",
    )
    runner_report_path.write_text(json.dumps({**bindings, "solve": True}) + "\n", encoding="utf-8")
    file_check = capture_file_attestation(result_path)
    file_check.update(
        {
            "inside_results_dir": True,
            "run_bound": True,
            "semantic": {"kind": "csv", "success": True, "errors": []},
            "success": True,
        }
    )
    attestation = {
        "schema_version": 1,
        "success": True,
        "evidence_mode": "real_subprocess",
        "errors": [],
        "runner_source": capture_file_attestation(runner_path),
        "simir_source": capture_file_attestation(simir_path),
        "runner_report": capture_file_attestation(runner_report_path),
        "output_manifest": capture_file_attestation(output_manifest_path),
    }
    return {
        "success": True,
        "status": "completed",
        "created_at": "2026-06-19T01:00:00",
        "cases": [
            {
                "id": case_id,
                "description": f"{case_id} test case",
                "project_path": str(output_dir / f"{case_id}.aedt"),
                "output_dir": str(output_dir),
                "success": True,
                "status": "completed",
                "live_attempted": True,
                "execution": {
                    "status": "completed",
                    "returncode": 0,
                    "evidence_mode": "real_subprocess",
                    "runner_pid": 1234,
                    "runner_started_at": "2026-06-19T01:00:00",
                    "runner_finished_at": "2026-06-19T01:01:00",
                    "runner_started_epoch_ns": 1,
                    "runner_finished_epoch_ns": 2,
                },
                "export_check": {
                    "success": True,
                    "evidence_eligible": True,
                    "evidence_mode": "real_subprocess",
                    "path": str(output_manifest_path),
                    "exported_files": [str(result_path)],
                    "existing_files": [str(result_path)],
                    "missing_patterns": [],
                    "file_checks": [file_check],
                    "attestation": attestation,
                },
                "cleanup": {
                    "removed_artifacts": [f"C:/tmp/{case_id}.aedt"],
                    "cleanup_errors": [],
                    "processes_remaining_after_cleanup": [],
                    "project_stem_leftovers": [],
                    "remaining_project_artifacts": [],
                },
            }
        ],
    }


if __name__ == "__main__":
    unittest.main()
