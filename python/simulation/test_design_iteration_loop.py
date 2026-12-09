from __future__ import annotations

import json
from metaclaw_core import yaml_io
from validation.report_storage import read_report, write_report
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from design_iteration_loop import (
    DEFAULT_OBJECTIVE,
    STACKUP_ADDITIONAL_OFFLINE_FIXTURE_ACTION,
    STACKUP_LICENSE_DEFERRED_ACTION,
    STACKUP_LICENSE_RETRY_ACTION,
    STACKUP_LIVE_ACTION,
    STACKUP_MOTION_GATE_INTEGRATION_ACTION,
    STACKUP_MOTION_GATE_TRANSCRIPT_ACTION,
    STACKUP_MOTION_LIVE_GATE_ACTION,
    STACKUP_MOTION_BATCH_VALIDATION_ACTION,
    STACKUP_MOTION_RELATION_POLICY_ACTION,
    STACKUP_MOTION_ROUTING_ACTION,
    STACKUP_MOTION_UI_TRACE_ACTION,
    STACKUP_OFFLINE_FIXTURE_ACTION,
    STACKUP_REMAINING_MATRIX_ACTION,
    _stackup_terminal_followup_recommendation,
    _stackup_terminal_live_recommendation,
    assess_project,
    hfss_generated_runner_live_succeeded,
    hfss_generated_runner_matrix_auto_contract_summary,
    hfss_generated_runner_matrix_retry_deferred,
    hfss_generated_runner_matrix_retry_status,
    hfss_generated_runner_matrix_summary_validation_status,
    hfss_generated_runner_matrix_live_succeeded,
    hfss_stackup_terminal_license_feature_unavailable,
    hfss_stackup_terminal_retry_deferred,
    hfss_stackup_terminal_live_succeeded,
    load_latest_design_iteration_state,
    refresh_hfss_compact_summary_validation,
    render_handoff_summary,
    run_design_iteration_loop,
)
from validation.hfss_generated_runner_matrix import (
    _compact_matrix_summary,
    validate_compact_matrix_summary,
)


class DesignIterationLoopTests(unittest.TestCase):
    def test_loop_writes_timestamped_handoff_state_and_research_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_design_iteration_loop(
                "Productionize MetaClaw for conversational RF simulation.",
                max_iterations=2,
                output_root=root,
            )

            self.assertTrue(result["success"])
            self.assertEqual(len(result["iterations"]), 2)

            handoff = Path(result["handoff_file"])
            research_handoff = Path(result["research_handoff_file"])
            state = Path(result["state_file"])
            result_file = Path(result["result_file"])

            self.assertTrue(handoff.is_file())
            self.assertTrue(research_handoff.is_file())
            self.assertTrue(state.is_file())
            self.assertTrue(result_file.is_file())
            self.assertRegex(handoff.name, r"design_iteration_handoff_\d{8}_\d{6}_\d{3}Z\.md")
            self.assertIn("Recommended Next Implementation Steps", handoff.read_text(encoding="utf-8"))

            state_payload = yaml_io.read_yaml(state)
            self.assertEqual(state_payload["iteration_count"], 2)
            self.assertGreaterEqual(state_payload["phase_count"], 1)
            self.assertTrue(state_payload["next_actions"])
            self.assertIn("hfss_auto_loss_script_contract", state_payload)
            self.assertIn("hfss_compact_summary_validation", state_payload)
            self.assertIn("hfss_generated_runner_matrix_retry", state_payload)

    def test_rendered_handoff_includes_all_phase_evidence(self) -> None:
        handoff = render_handoff_summary(
            {
                "status": "ready_for_next_increment",
                "objective": "Keep design-loop handoffs transparent.",
                "assessment": {
                    "phases": [
                        {
                            "id": "transparent_iteration",
                            "title": "Transparent automated design iteration",
                            "status": "complete",
                            "detail": "Provides state JSON, timestamped handoffs, dashboard status, and queued job execution.",
                            "evidence": [
                                "Loop module exists.",
                                "Dashboard panel exists.",
                                "App-backed design-loop HFSS summary refresh validator detected.",
                                "Latest app-backed design-loop refresh report detected.",
                                "CI/npm wrapper for app-backed design-loop refresh validation detected.",
                            ],
                            "next_actions": [],
                        }
                    ],
                    "next_actions": [],
                },
                "iterations": [],
            }
        )

        self.assertIn("Latest app-backed design-loop refresh report detected.", handoff)
        self.assertIn("CI/npm wrapper for app-backed design-loop refresh validation detected.", handoff)

    def test_rendered_handoff_surfaces_hfss_translation_blocks(self) -> None:
        handoff = render_handoff_summary(
            {
                "status": "ready_for_next_increment",
                "objective": "Keep HFSS expected blocks explainable.",
                "assessment": {
                    "phases": [],
                    "next_actions": [],
                    "hfss_compact_summary_validation": {
                        "available": True,
                        "success": True,
                        "checked": True,
                        "check_count": 21,
                        "report_path": "C:/tmp/matrix.json",
                        "summary_report_path": "C:/tmp/matrix_summary.json",
                        "summary_report_exists": True,
                        "summary_has_cases_payload": False,
                        "translation_blocks": [
                            {
                                "case_id": "terminal_lumped_source_group",
                                "error_codes": ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
                                "failed_expected_error_codes": [],
                                "repair_summaries": [
                                    {"kind": "terminal_sheet_conductor_conversion"},
                                ],
                            }
                        ],
                        "mesh_policy_review": {
                            "checked_case_count": 1,
                            "blocked_case_count": 1,
                            "total_recommendation_count": 1,
                            "cases": [
                                {
                                    "case_id": "body_material_grid_mesh_refinement",
                                    "ready": False,
                                    "blocker_reasons": ["hfss_mesh_policy_recommendations"],
                                    "recommendation_count": 1,
                                    "recommendations": [
                                        {
                                            "target_node": "node_body_torso",
                                            "status": "explicit_refinement_coarser_than_policy",
                                        }
                                    ],
                                }
                            ],
                        },
                        "contract_preflight": {
                            "checked_case_count": 2,
                            "totals": {
                                "setup_contract_count": 2,
                                "frequency_sweep_contract_count": 3,
                                "source_boundary_contract_count": 4,
                                "source_boundary_call_kwargs_contract_count": 4,
                                "output_contract_count": 5,
                                "output_call_kwargs_contract_count": 5,
                            },
                        },
                    },
                },
                "iterations": [],
            }
        )

        self.assertIn("Translation blocks: 1 expected block(s).", handoff)
        self.assertIn(
            "terminal_lumped_source_group: error codes=hfss_terminal_lumped_port_solid_conductors_unsupported",
            handoff,
        )
        self.assertIn("repair=terminal_sheet_conductor_conversion", handoff)
        self.assertIn(
            "Mesh-policy review: 1 checked case(s), 1 blocked for live launch, 1 recommendation(s).",
            handoff,
        )
        self.assertIn(
            "body_material_grid_mesh_refinement: hfss_mesh_policy_recommendations, recommendations=1, first targets=node_body_torso",
            handoff,
        )
        self.assertIn(
            "Contract preflight counts: 2 checked case(s), setup=2, sweeps=3, source/boundary=4 (call kwargs=4), outputs=5 (call kwargs=5).",
            handoff,
        )

    def test_loop_refreshes_hfss_compact_summary_validation_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation_dir = root / ".metaclaw" / "validation"
            validation_dir.mkdir(parents=True)
            report_path = validation_dir / "hfss_generated_runner_matrix_latest.yaml"
            summary_path = validation_dir / "hfss_generated_runner_matrix_summary_latest.yaml"
            validation_path = validation_dir / "hfss_generated_runner_matrix_summary_validation_latest.yaml"

            report = {
                "success": True,
                "status": "preflight_ready",
                "message": "summary artifact validation",
                "created_at": "2026-06-24T01:15:00",
                "report_path": str(report_path),
                "summary_report_path": str(summary_path),
                "live_history_path": str(validation_dir / "hfss_generated_runner_matrix_live_history.yaml"),
                "output_dir": str(root / "tmp" / "hfss_generated_runner_matrix"),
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
                        "generated_runner_preflight": {
                            "attempted": True,
                            "success": True,
                        },
                        "cleanup": {},
                    }
                ],
            }
            summary = _compact_matrix_summary(report)
            report["summary_report_validation"] = validate_compact_matrix_summary(report, summary)
            write_report(report_path, report)
            write_report(summary_path, summary)
            self.assertFalse(validation_path.exists())

            verification = refresh_hfss_compact_summary_validation(root)
            self.assertTrue(verification["success"], verification)
            self.assertTrue(validation_path.is_file())
            saved_validation = read_report(validation_path)
            self.assertTrue(saved_validation["success"], saved_validation)

            result = run_design_iteration_loop(
                "Refresh compact summary validation.",
                max_iterations=1,
                output_root=root,
                verify_hfss_summary=True,
            )

            self.assertTrue(result["success"], result)
            self.assertTrue(result["hfss_compact_summary_verification"]["success"])
            handoff_text = Path(result["research_handoff_file"]).read_text(encoding="utf-8")
            self.assertIn("HFSS Compact Summary Verification Refresh", handoff_text)
            state = yaml_io.read_yaml(result["state_file"])
            self.assertTrue(state["hfss_compact_summary_verification"]["success"])
            self.assertTrue(state["hfss_compact_summary_validation"]["success"])

    def test_assessment_marks_foundational_artifacts_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "research" / "corpus" / "pdfs").mkdir(parents=True)
            (root / "research" / "metaclaw_production_architecture_redesign.md").write_text("# report\n", encoding="utf-8")
            material_dir = root / "python" / "simulation" / "materials"
            material_dir.mkdir(parents=True)
            (material_dir / "material_library.schema.yaml").write_text("{}\n", encoding="utf-8")
            (root / "research" / "local_simulator_inventory.md").write_text("# inventory\n", encoding="utf-8")
            papers = {"papers": [{"title": f"paper {i}"} for i in range(120)]}
            (root / "research" / "corpus" / "rf_mobile_paper_corpus.json").write_text(
                json.dumps(papers),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            foundation = next(item for item in assessment["phases"] if item["id"] == "research_foundation")
            self.assertEqual(foundation["status"], "complete")
            self.assertEqual(assessment["paper_count"], 120)

    def test_assessment_detects_app_backed_design_iteration_refresh_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design_loop_path = root / "python" / "simulation" / "design_iteration_loop.py"
            design_loop_path.parent.mkdir(parents=True)
            design_loop_path.write_text("# design loop\n", encoding="utf-8")
            template_path = root / "python" / "simulation" / "templates" / "index.html"
            template_path.parent.mkdir(parents=True)
            template_path.write_text("<div>Design Iteration Loop</div>\n", encoding="utf-8")
            validator_path = root / "python" / "simulation" / "validation" / "design_iteration_app_refresh.py"
            validator_path.parent.mkdir(parents=True)
            validator_path.write_text(
                "\n".join(
                    [
                        "DEFAULT_REPORT_PATH = object()",
                        "def run_design_iteration_app_refresh():",
                        "    return {'hfss_compact_summary_verification': True}",
                        "verify_hfss_summary = True",
                    ]
                ),
                encoding="utf-8",
            )
            test_path = root / "python" / "simulation" / "test_design_iteration_app_refresh.py"
            test_path.write_text(
                "\n".join(
                    [
                        "def test_app_refresh_command_runs_design_loop_and_validates_hfss_summary(): pass",
                        "def test_app_refresh_command_reports_missing_summary_artifacts_as_failure(): pass",
                    ]
                ),
                encoding="utf-8",
            )
            report_path = root / ".metaclaw" / "validation" / "design_iteration_app_refresh_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(json.dumps({"success": True}), encoding="utf-8")
            package_path = root / "package.json"
            package_path.write_text(
                json.dumps({"scripts": {"validate:design-loop-refresh": "node scripts/validate-design-loop-refresh.mjs"}}),
                encoding="utf-8",
            )
            wrapper_path = root / "scripts" / "validate-design-loop-refresh.mjs"
            wrapper_path.parent.mkdir(parents=True)
            wrapper_path.write_text(
                "spawnSync('python', ['python/simulation/validation/design_iteration_app_refresh.py']);\n"
                "const python = process.env.METACLAW_PYTHON;\n",
                encoding="utf-8",
            )
            wrapper_test_path = root / "src" / "__tests__" / "design-loop-refresh-script.test.ts"
            wrapper_test_path.parent.mkdir(parents=True)
            wrapper_test_path.write_text(
                "expect(packageJson.scripts['validate:design-loop-refresh']).toBeTruthy();\n"
                "expect(wrapper).toContain('design_iteration_app_refresh.py');\n",
                encoding="utf-8",
            )
            vitest_config_path = root / "vitest.config.ts"
            vitest_config_path.write_text(
                'include: ["src/__tests__/**/*.test.ts"],\nexclude: ["mobileapp/**", "python/**"],\n',
                encoding="utf-8",
            )
            vitest_config_test_path = root / "src" / "__tests__" / "vitest-config.test.ts"
            vitest_config_test_path.write_text(
                "it('keeps mobile Firebase emulator tests out of root Vitest discovery', () => {});\n",
                encoding="utf-8",
            )
            mobile_package_path = root / "mobileapp" / "package.json"
            mobile_package_path.parent.mkdir(parents=True)
            mobile_package_path.write_text(
                json.dumps(
                    {
                        "scripts": {
                            "test:rules": "node scripts/run-firestore-rules-test.mjs"
                        },
                        "devDependencies": {"firebase-tools": "^15.22.1"},
                    }
                ),
                encoding="utf-8",
            )
            mobile_runner_path = root / "mobileapp" / "scripts" / "run-firestore-rules-test.mjs"
            mobile_runner_path.parent.mkdir(parents=True)
            mobile_runner_path.write_text(
                'spawnSync(process.execPath, ["firebase-tools/lib/bin/firebase.js", "emulators:exec", "node --test test/firestore_rules.test.mjs"]);\n'
                'const log = "tmp/mobileapp/firestore-rules/firestore-debug.log";\n',
                encoding="utf-8",
            )
            package_payload = json.loads(package_path.read_text(encoding="utf-8"))
            package_payload["scripts"]["test:mobile-rules"] = "npm --prefix mobileapp run test:rules"
            package_path.write_text(json.dumps(package_payload), encoding="utf-8")
            mobile_rules_script_test_path = root / "src" / "__tests__" / "mobile-rules-script.test.ts"
            mobile_rules_script_test_path.write_text(
                "it('delegates to the mobile Firebase emulator suite', () => {});\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "transparent_iteration")

            self.assertIn(
                "App-backed design-loop HFSS summary refresh validator detected.",
                phase["evidence"],
            )
            self.assertIn(
                "Latest app-backed design-loop refresh report detected.",
                phase["evidence"],
            )
            self.assertIn(
                "CI/npm wrapper for app-backed design-loop refresh validation detected.",
                phase["evidence"],
            )
            self.assertIn(
                "Root Vitest discovery is scoped away from mobile Firebase emulator tests.",
                phase["evidence"],
            )
            self.assertIn(
                "Root mobile Firestore rules command delegates to the Firebase emulator suite.",
                phase["evidence"],
            )

    def test_assessment_detects_hfss_source_context_report_context_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        'AUTO_EXPORT_CODE = "hfss_far_field_source_context_auto_export"',
                        "",
                        "def normalize_hfss_source_context(value):",
                        "    return value",
                        "",
                        "def hfss_source_context_candidates(simir, frames, unit):",
                        "    return []",
                        "",
                        "def far_field_report_contexts(spec, source_context):",
                        '    return [{"label": "source_context", "context": ["Context:=", spec["sphere_name"], "SourceContext:=", source_context]},',
                        '            {"label": "source_context_dict", "context": {"Context": spec["sphere_name"], "SourceContext": source_context}}]',
                        "",
                        "def write_export(spec, source_context):",
                        '    return f"source_context={source_context}"',
                        "",
                        '"report_context_variants": far_field_report_contexts(spec, source_context)',
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_translates_far_field_csv_with_source_context_to_hfss_export():",
                        "    pass",
                        "",
                        "def test_reports_unsupported_far_field_source_context_as_actionable_hfss_diagnostic():",
                        "    pass",
                        "",
                        "def test_rendered_script_preflight_reports_unsupported_far_field_source_context_without_launch():",
                        "    pass",
                        "",
                        "def test_rendered_script_preflight_reports_source_context_output_contract_without_launch():",
                        "    pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS source-context far-field report variants detected.", phase["evidence"])
            self.assertIn("HFSS source-context far-field report tests detected.", phase["evidence"])

    def test_assessment_detects_hfss_mesh_refinement_lowering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        'AUTO_MESH_CODE = "hfss_mesh_length_auto_refinement"',
                        "mesh_refinements = []",
                        "",
                        "def apply_length_mesh_refinements(hfss, simir, length_unit, objects_by_node_id):",
                        "    return hfss.mesh.assign_length_mesh(assignment=['obj'], maximum_length='1mm')",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_lowers_body_material_grid_mesh_refinements_to_hfss_length_mesh():",
                        "    pass",
                        "",
                        "def test_generated_mesh_refinement_reports_missing_pyaedt_mesh_api():",
                        "    pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS local length-mesh refinement lowering detected.", phase["evidence"])
            self.assertIn("HFSS local length-mesh refinement tests detected.", phase["evidence"])

    def test_assessment_detects_hfss_material_mesh_policy_recommendations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "def _hfss_mesh_policy_recommendations(simir):",
                        "    return [{'reason_codes': ['material_slot_thickness', 'thin_geometry']}]",
                        "mesh_policy_recommendations = _hfss_mesh_policy_recommendations({})",
                        'LOSS_CODE = "hfss_mesh_policy_recommendations"',
                        "def _hfss_mesh_policy_loss_summary(recommendation):",
                        "    return {'recommendation_count': 1}",
                        "recommendation_count = 1",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "def test_reports_material_aware_mesh_policy_recommendations():\n    pass\n",
                encoding="utf-8",
            )
            smoke_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_smoke.py"
            smoke_path.parent.mkdir(parents=True, exist_ok=True)
            smoke_path.write_text(
                "\n".join(
                    [
                        "def _mesh_policy_launch_gate(manifest, *, allow_mesh_policy_warnings=False, mesh_policy_review_note=''):",
                        "    return {'ready': False}",
                        "allow_mesh_policy_warnings = False",
                        "mesh_policy_review_note = ''",
                    ]
                ),
                encoding="utf-8",
            )
            smoke_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_smoke.py"
            smoke_test_path.write_text(
                "def test_generated_runner_smoke_blocks_live_launch_with_unreviewed_mesh_policy():\n    pass\n",
                encoding="utf-8",
            )
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.write_text(
                "def test_matrix_allows_ready_dynamic_case_through_mesh_policy_gate():\n    pass\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS material-aware mesh policy recommendations detected.", phase["evidence"])
            self.assertIn("HFSS material-aware mesh policy warning surfacing detected.", phase["evidence"])
            self.assertIn("HFSS mesh-policy live-launch gate detected.", phase["evidence"])

    def test_assessment_detects_generated_runner_mesh_policy_solve_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "mesh_policy_recommendations_reviewed = True",
                        "def mesh_policy_solve_errors(simir, allow_mesh_policy_warnings=False, mesh_policy_review_note=''):",
                        "    return {}",
                        "'--allow-mesh-policy-warnings'",
                        "'--mesh-policy-review-note'",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_warns_for_mesh_policy_without_launch():",
                        "    pass",
                        "",
                        "def test_rendered_script_rejects_unreviewed_mesh_policy_before_solve_hfss_construction():",
                        "    pass",
                        "",
                        "def test_rendered_script_requires_mesh_policy_review_note_before_solve_hfss_construction():",
                        "    pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated-runner direct solve mesh-policy gate detected.", phase["evidence"])

    def test_assessment_detects_generated_runner_mesh_policy_review_audit_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "def mesh_policy_review_audit_payload(mesh_policy_payload, review_note):",
                        "    return {'review_note_sha256': 'abc', 'review_override': True}",
                        "review_note_sha256 = 'abc'",
                        "input_sha256 = 'def'",
                        "recommendations_sha256 = 'ghi'",
                        "audit_integrity_sha256 = 'jkl'",
                        "review_override = {'accepted': True}",
                        "review_override_integrity = {'valid': True}",
                        "def verify_mesh_policy_review_audit_payload(audit_payload):",
                        "    return {'checked': True, 'valid': True}",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_records_mesh_policy_review_audit_metadata():",
                        "    pass",
                        "",
                        "def test_rendered_script_detects_tampered_mesh_policy_review_audit_metadata():",
                        "    pass",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated-runner mesh-policy review audit metadata detected.", phase["evidence"])

    def test_assessment_detects_generated_runner_review_note_report_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smoke_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_smoke.py"
            smoke_path.parent.mkdir(parents=True)
            smoke_path.write_text(
                "\n".join(
                    [
                        "def _review_note_report_metadata(review_note):",
                        "    return {'present': bool(review_note), 'sha256': 'abc'}",
                        "def _redacted_runner_command(command):",
                        "    return ['<redacted:mesh_policy_review_note>']",
                        "def _sanitize_report_for_persistence(value):",
                        "    return value",
                        "mesh_policy_review_note_audit = {'sha256': 'abc'}",
                    ]
                ),
                encoding="utf-8",
            )
            matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
            matrix_path.write_text(
                "\n".join(
                    [
                        "mesh_policy_review_note_audit = {'sha256': 'abc'}",
                        "report = smoke._sanitize_report_for_persistence(report)",
                        "case_report['runner_command'] = smoke._redacted_runner_command(runner_command)",
                    ]
                ),
                encoding="utf-8",
            )
            smoke_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_smoke.py"
            smoke_test_path.parent.mkdir(parents=True, exist_ok=True)
            smoke_test_path.write_text(
                "\n".join(
                    [
                        "def test_generated_runner_smoke_live_command_uses_solve_and_cleans_artifacts():",
                        "    assert '<redacted:mesh_policy_review_note>'",
                        "",
                        "def test_execute_generated_runner_preflight_runs_real_script_and_reads_report():",
                        "    assert '<redacted:mesh_policy_review_note>'",
                        "",
                        "def test_finalize_report_sanitizes_legacy_mesh_policy_review_note_leaks():",
                        "    assert '<redacted:mesh_policy_review_note>'",
                    ]
                ),
                encoding="utf-8",
            )
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.write_text(
                "\n".join(
                    [
                        "def test_matrix_redacts_mesh_policy_review_note_in_saved_report():",
                        "    pass",
                        "",
                        "def test_matrix_finalize_sanitizes_legacy_mesh_policy_review_note_leaks():",
                        "    pass",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated-runner validation report review-note redaction detected.", phase["evidence"])

    def test_assessment_detects_dynamic_scene_gate_review_note_report_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate_path = root / "python" / "simulation" / "validation" / "hfss_dynamic_scene_gate.py"
            gate_path.parent.mkdir(parents=True)
            gate_path.write_text(
                "\n".join(
                    [
                        "def run_hfss_dynamic_scene_live_gate():",
                        "    return {'mesh_policy_review_note_audit': True}",
                        "report = generated_smoke._sanitize_report_for_persistence(report)",
                        "mesh_policy_review_note_audit = {'sha256': 'abc'}",
                    ]
                ),
                encoding="utf-8",
            )
            gate_test_path = root / "python" / "simulation" / "test_hfss_dynamic_scene_gate.py"
            gate_test_path.parent.mkdir(parents=True, exist_ok=True)
            gate_test_path.write_text(
                "\n".join(
                    [
                        "def test_gate_blocks_zero_electronics_desktop_license():",
                        "    pass",
                        "",
                        "def test_gate_accepts_reviewed_mesh_policy_manifest_recommendations():",
                        "    pass",
                        "",
                        "def test_finalize_report_sanitizes_legacy_review_note_fields():",
                        "    pass",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS dynamic-scene gate review-note report redaction detected.", phase["evidence"])

    def test_assessment_detects_hfss_output_name_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "def _sparameter_csv_output_spec():",
                        '    return {"report_name": _safe_name(report_name)}',
                        "",
                        "def _far_field_csv_output_spec():",
                        '    return {"report_name": _safe_name(report_name), "sphere_name": _safe_name(sphere_name)}',
                        "",
                        "hfss_far_field_csv_auto_export = True",
                        "create_far_field_setups = True",
                        "export_far_field_csv_outputs = True",
                        "insert_infinite_sphere = True",
                        "reports_by_category.far_field",
                        "export_report_to_csv = True",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_reports_far_field_csv_without_radiation_context_as_actionable_hfss_diagnostic():",
                        "    pass",
                        "",
                        "def test_sanitizes_hfss_report_and_sphere_names_in_manifest_and_script_specs():",
                        "    pass",
                        "",
                        "hfss_far_field_csv_auto_export = True",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated output report/sphere name sanitization detected.", phase["evidence"])

    def test_assessment_detects_hfss_output_name_length_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "HFSS_SAFE_NAME_MAX_LENGTH = 64",
                        "HFSS_SAFE_NAME_HASH_CHARS = 10",
                        'suffix = hashlib.sha256(text.encode("utf-8")).hexdigest()',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_caps_long_hfss_report_and_sphere_names_with_stable_hash_suffix():",
                        "    pass",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated output report/sphere name length cap detected.", phase["evidence"])

    def test_assessment_detects_hfss_output_name_collision_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "def hfss_output_name_conflicts():",
                        "    return {'output_name_conflicts': True}",
                        "",
                        "hfss_output_report_name_collision = True",
                        "hfss_far_field_sphere_name_collision = True",
                        "output_name_conflicts = []",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rejects_duplicate_sanitized_hfss_report_names_before_manifest():",
                        "    pass",
                        "",
                        "def test_rendered_script_preflight_fails_for_duplicate_hfss_report_names_without_launch():",
                        "    pass",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated output report/sphere name collision gate detected.", phase["evidence"])

    def test_assessment_detects_hfss_output_name_diagnostic_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "hfss_output_report_name_normalized = True",
                        "hfss_far_field_sphere_name_normalized = True",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            app_path = root / "python" / "simulation" / "app.py"
            app_path.write_text(
                "\n".join(
                    [
                        "def _simir_diagnostic_log_lines():",
                        "    return 'HFSS name normalized recommended_action'",
                        "def _compact_simir_log_value(value):",
                        "    return value",
                        "def _hfss_name_collision_detail_line(gap):",
                        "    return 'HFSS name collision details'",
                        "def _bounded_simir_diagnostic_lines(lines, max_lines=10):",
                        "    return ['Diagnostic log truncated']",
                        "def _simir_diagnostic_truncation_line(lines):",
                        "    return 'including 1 error(s), 2 warning(s), 3 action item(s)'",
                        "SIMIR_DIAGNOSTIC_COLLISION_DETAIL_MAX_OUTPUTS = 4",
                        "SIMIR_DIAGNOSTIC_VALUE_DISPLAY_PREFIX_CHARS = 72",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            api_test_path = root / "python" / "simulation" / "test_simir_api_compatibility.py"
            api_test_path.write_text(
                "\n".join(
                    [
                        "def test_hfss_name_diagnostics_surface_in_compatibility_logs():",
                        "    pass",
                        "",
                        "def test_hfss_name_diagnostics_compact_long_original_values():",
                        "    pass",
                        "",
                        "def test_hfss_far_field_sphere_collision_logs_affected_outputs():",
                        "    pass",
                        "",
                        "def test_hfss_collision_details_cap_affected_output_list():",
                        "    pass",
                        "",
                        "def test_simir_diagnostic_logs_report_truncation():",
                        "    pass",
                        "",
                        "including 1 error(s), 2 warning(s), 3 action item(s)",
                        "",
                        "HFSS name collision details",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated output name diagnostics visible, bounded, and actionable in SimIR logs detected.", phase["evidence"])

    def test_assessment_detects_current_hfss_generated_runner_matrix_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_text(
                "\n".join(
                    [
                        "def run_hfss_generated_runner_matrix():",
                        "    pass",
                        "",
                        "def run_hfss_generated_runner_matrix_license_gated_retry():",
                        "    pass",
                        "",
                        'CASES = ["weighted_floquet_source_group", "mixed_source_group_reports",',
                        '    "terminal_sheet_source_group", "terminal_lumped_source_group", "lumped_port_touchstone",',
                        '    "wave_port_touchstone", "near_field_explicit_grid",',
                        '    "layered_packaging_material_grid",',
                        '    "body_material_grid_mesh_refinement",',
                        '    "dynamic_body_packaging_mesh_refinement"]',
                        "node_terminal_signal_sheet = object()",
                        "hfss_far_field_terminal_source_weighted_auto_export = object()",
                        "expected_mesh_refinements = []",
                        "expected_loss = 'unsupported_node_motion'",
                        "target_node = 'node_bag_front'",
                        "_execute_generated_runner_preflight = object()",
                        "_finish_live_cleanup = object()",
                        "def _compact_matrix_summary(report): return {}",
                        "def _contract_preflight_summary(cases): return {'contract_preflight': True}",
                        "hfss_generated_runner_matrix_retry_latest.yaml",
                        "live_license_feature_gate = object()",
                        "license_feature_unavailable = object()",
                        "source_boundary_call_kwargs_contract_count = 0",
                        "output_call_kwargs_contract_count = 0",
                        "def _translation_block_summary(cases):",
                        "    return [{'translation_blocks': True, 'repair_summaries': True, 'expected_translation_error:hfss_terminal_lumped_port_solid_conductors_unsupported': True}]",
                        "def _translation_block_repair_summaries(losses): return [{'repair_summaries': True}]",
                        "def _compact_summary_repair_policy_issues(summary): return []",
                        "summary_translation_block_repair_policy = object()",
                        "requires_user_acceptance_not_true = object()",
                        "solver_execution_not_false = object()",
                        "translation_blocks = []",
                        "DEFAULT_SUMMARY_REPORT_PATH = object()",
                        "summary_report_path = object()",
                        "summary_report_validation = object()",
                        "def validate_compact_matrix_summary(report, summary): return {}",
                        "def validate_compact_matrix_summary_artifacts(report_path, summary_path): return {}",
                        "DEFAULT_SUMMARY_VALIDATION_REPORT_PATH = object()",
                        "def write_compact_matrix_summary_validation_report(validation, report_path): return report_path",
                        "summary_no_cases_payload = object()",
                        "return 0 if validation.get(\"success\") else 4",
                        '"--summary-report"',
                        '"--no-summary-report"',
                        '"--validate-summary-report"',
                        '"--summary-validation-report"',
                        '"--no-summary-validation-report"',
                        '"--license-gated-retry"',
                        '"--summary"',
                    ]
                ),
                encoding="utf-8",
            )
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.write_text(
                "\n".join(
                    [
                        "def test_matrix_translates_expected_fixture_variants_without_launch():",
                        '    assert "mixed_source_group_reports"',
                        '    assert "terminal_lumped_source_group"',
                        '    assert "near_field_explicit_grid"',
                        "",
                        "def test_matrix_runs_real_generated_preflight_for_lumped_port_case():",
                        "    pass",
                        "",
                        "def test_matrix_blocks_known_bad_terminal_case_before_generated_preflight():",
                        "    pass",
                        "",
                        "def test_matrix_runs_real_generated_preflight_for_terminal_sheet_source_group_case():",
                        '    assert "terminal_sheet_source_group"',
                        "    assert 'generated_runner_preflight'",
                        "",
                        "def test_compact_summary_surfaces_contract_preflight_and_cleanup_status():",
                        "    assert 'contract_preflight'",
                        "    pass",
                        "",
                        "def test_main_summary_prints_compact_payload_without_full_cases():",
                        "    pass",
                        "",
                        "def test_matrix_writes_compact_summary_report_from_real_translation():",
                        "    pass",
                        "",
                        "def test_matrix_license_gated_retry_defers_zero_license_without_launch():",
                        "    pass",
                        "",
                        "def test_matrix_blocks_zero_license_feature_before_live_launch():",
                        "    pass",
                        "",
                        "def test_compact_summary_validator_rejects_cases_payload():",
                        "    assert 'summary_no_cases_payload'",
                        "    assert 'validate_compact_matrix_summary(full_report, summary)'",
                        "",
                        "def test_compact_summary_includes_translation_blocks():",
                        "    assert 'translation_blocks'",
                        "    assert 'hfss_terminal_lumped_port_solid_conductors_unsupported'",
                        "    assert 'repair_summaries'",
                        "    assert 'summary_translation_block_repair_policy'",
                        "    assert 'solver_execution_not_false'",
                        "",
                        "def test_validate_summary_report_cli_checks_existing_artifacts_without_rerun():",
                        "    assert 'matrix should not rerun for artifact validation'",
                        "    assert 'matrix_summary_validation.json'",
                        "    assert 'validation_report_path'",
                        "",
                        "def test_terminal_matrix_fixture_port_sheet_touches_patch_and_ground():",
                        "    pass",
                        "",
                        "def test_matrix_runs_real_generated_preflight_for_body_mesh_case():",
                        '    assert "body_material_grid_mesh_refinement"',
                        '    assert "mesh_refinements"',
                        "",
                        "def test_matrix_runs_real_generated_preflight_for_layered_packaging_case():",
                        '    assert "layered_packaging_material_grid"',
                        "",
                        "def test_matrix_runs_real_generated_preflight_for_dynamic_mesh_case():",
                        '    assert "dynamic_body_packaging_mesh_refinement"',
                        '    assert "expected_loss:unsupported_node_motion"',
                    ]
                ),
                encoding="utf-8",
            )
            design_loop_path = root / "python" / "simulation" / "design_iteration_loop.py"
            design_loop_path.write_text(
                "\n".join(
                    [
                        "def refresh_hfss_compact_summary_validation(root): return {}",
                        "def _hfss_compact_summary_contract_preflight(summary_report): return {}",
                        "verify_hfss_summary = True",
                        '"--verify-hfss-summary"',
                        "hfss_compact_summary_verification = object()",
                        "repair_summaries = []",
                    ]
                ),
                encoding="utf-8",
            )
            loop_test_path = root / "python" / "simulation" / "test_design_iteration_loop.py"
            loop_test_path.write_text(
                "def test_loop_refreshes_hfss_compact_summary_validation_artifact(): pass\n",
                encoding="utf-8",
            )
            app_path = root / "python" / "simulation" / "app.py"
            app_path.write_text(
                "\n".join(
                    [
                        "verify_hfss_summary=verify_hfss_summary",
                        "no_hfss_summary_verification = True",
                    ]
                ),
                encoding="utf-8",
            )
            template_path = root / "python" / "simulation" / "templates" / "index.html"
            template_path.parent.mkdir(parents=True)
            template_path.write_text(
                "function queueDesignIterationLoop(){ return {verify_hfss_summary: 'true'}; }\n",
                encoding="utf-8",
            )
            dynamic_app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            dynamic_app_test_path.write_text(
                "def test_design_iteration_job_refreshes_hfss_summary_by_default(): pass\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn("HFSS generated-runner fixture matrix detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner fixture matrix tests detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix mesh-refinement case detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix mesh-refinement preflight tests detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix dynamic mesh-refinement case detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix dynamic mesh-refinement preflight tests detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner layered packaging/material-grid preflight case detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner Terminal sheet source-group preflight case detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix compact summary CLI detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix compact summary artifact detected.", phase["evidence"])
            self.assertIn(
                "HFSS generated-runner matrix compact summary consistency validation detected.",
                phase["evidence"],
            )
            self.assertIn("HFSS generated-runner matrix compact summary validation CLI detected.", phase["evidence"])
            self.assertIn("HFSS generated-runner matrix compact summary validation artifact detected.", phase["evidence"])
            self.assertIn(
                "HFSS generated-runner matrix compact summary design-loop refresh command detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix compact summary refresh is wired into the UI/backend design-loop action.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix compact contract-count summary detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix compact translation-block detail detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix compact translation-block repair summary detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix compact translation-block repair policy validation detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix license-gated retry wrapper detected.",
                phase["evidence"],
            )

    def test_assessment_detects_dynamic_scene_dynamic_body_readiness_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.parent.mkdir(parents=True)
            matrix_test_path.write_text(
                "def test_matrix_runs_real_generated_preflight_for_dynamic_body_case():\n"
                "    assert 'dynamic_body_packaging_mesh_refinement'\n",
                encoding="utf-8",
            )
            gate_test_path = root / "python" / "simulation" / "test_hfss_dynamic_scene_gate.py"
            gate_test_path.write_text(
                "def test_gate_accepts_dynamic_body_manifest_after_mesh_policy_refinement():\n"
                "    assert 'dynamic_body_packaging_mesh_refinement'\n",
                encoding="utf-8",
            )
            app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            app_test_path.write_text(
                "def test_design_iteration_status_surfaces_generated_dynamic_body_gate_readiness():\n"
                "    assert 'mesh_policy_ready'\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS dynamic-scene dynamic body/packaging mesh-policy readiness fixture detected.",
                phase["evidence"],
            )

    def test_assessment_detects_hfss_auto_loss_contract_state_ui_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_text(
                "\n".join(
                    [
                        "AUTO_LOWERING_SCRIPT_NEEDLES = {}",
                        "def _script_needles_for_case(case): return []",
                        "def _auto_lowering_loss_codes(case): return []",
                        "auto_loss_script_contract = True",
                        "def _matrix_auto_loss_script_contract_summary(cases): return {}",
                        "auto_loss_script_contract_summary = {}",
                        "observed_loss_codes = []",
                        '"hfss_floquet_auto_port_sheet"',
                        "hfss.assign_lattice_pair",
                        '"hfss_far_field_terminal_source_weighted_auto_export"',
                        '"hfss_near_field_volume_auto_export"',
                        "hfss.post.export_field_file_on_grid",
                    ]
                ),
                encoding="utf-8",
            )
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.write_text(
                "\n".join(
                    [
                        "def test_expected_loss_codes_imply_generated_script_needles(): pass",
                        "def test_observed_auto_loss_codes_imply_generated_script_needles(): pass",
                        "def test_unmapped_observed_auto_loss_code_fails_script_contract(): pass",
                        "synthetic_unmapped = True",
                    ]
                ),
                encoding="utf-8",
            )
            design_loop_path = root / "python" / "simulation" / "design_iteration_loop.py"
            design_loop_path.write_text(
                "hfss_generated_runner_matrix_auto_contract_summary = object()\n"
                "hfss_auto_loss_script_contract = object()\n",
                encoding="utf-8",
            )
            template_path = root / "python" / "simulation" / "templates" / "index.html"
            template_path.parent.mkdir(parents=True)
            template_path.write_text(
                "Design Iteration Loop\n"
                "renderHfssAutoLossScriptContract\n"
                "design-iteration-hfss-auto-loss-contract\n",
                encoding="utf-8",
            )
            app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            app_test_path.write_text("hfss_auto_loss_script_contract = True\n", encoding="utf-8")
            report_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(
                json.dumps(
                    {
                        "status": "preflight_ready",
                        "auto_loss_script_contract_summary": {
                            "checked": True,
                            "success": True,
                            "case_count": 2,
                            "checked_case_count": 2,
                            "total_code_checks": 3,
                            "mapped_codes": ["hfss_floquet_auto_port_sheet"],
                            "unmapped_codes": [],
                            "failures": [],
                        },
                    }
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner matrix auto-loss script contract summary is surfaced in design iteration state/UI.",
                phase["evidence"],
            )
            self.assertIn(
                "Latest HFSS generated-runner auto-loss script contract summary succeeded (2 checked case(s), 3 code check(s), 1 mapped code(s)).",
                phase["evidence"],
            )
            self.assertTrue(assessment["hfss_auto_loss_script_contract"]["success"])

    def test_assessment_surfaces_hfss_compact_summary_validation_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_text(
                "\n".join(
                    [
                        "def validate_compact_matrix_summary_artifacts(report_path, summary_path): return {}",
                        '"--validate-summary-report"',
                        'return 0 if validation.get("success") else 4',
                    ]
                ),
                encoding="utf-8",
            )
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.write_text(
                "\n".join(
                    [
                        "def test_validate_summary_report_cli_checks_existing_artifacts_without_rerun():",
                        "    assert 'matrix should not rerun for artifact validation'",
                    ]
                ),
                encoding="utf-8",
            )
            design_loop_path = root / "python" / "simulation" / "design_iteration_loop.py"
            design_loop_path.write_text(
                "def hfss_generated_runner_matrix_summary_validation_status(root): return {}\n"
                "hfss_compact_summary_validation = object()\n"
                "def _hfss_compact_summary_validation_evidence(summary): return ''\n",
                encoding="utf-8",
            )
            template_path = root / "python" / "simulation" / "templates" / "index.html"
            template_path.parent.mkdir(parents=True)
            template_path.write_text("renderHfssCompactSummaryValidation\n", encoding="utf-8")
            app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            app_test_path.write_text("hfss_compact_summary_validation = True\n", encoding="utf-8")
            report_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.json"
            summary_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_latest.json"
            validation_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_validation_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "preflight_ready",
                        "created_at": "2026-06-24T00:05:00",
                        "summary_report_validation": {
                            "checked": True,
                            "success": True,
                            "check_count": 20,
                            "errors": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            summary_path.write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "preflight_ready",
                        "case_count": 10,
                        "translation_blocks": [
                            {
                                "case_id": "terminal_lumped_source_group",
                                "message": "HFSS adapter blocked a known unsupported case before generating or launching AEDT artifacts.",
                                "expected_error_codes": [
                                    "hfss_terminal_lumped_port_solid_conductors_unsupported"
                                ],
                                "failed_expected_error_codes": [],
                                "error_codes": ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
                                "loss_codes": [
                                    "hfss_terminal_lumped_port_solid_conductors_unsupported",
                                    "hfss_open_region_auto_boundary",
                                ],
                                "repair_summaries": [
                                    {
                                        "code": "hfss_terminal_lumped_port_solid_conductors_unsupported",
                                        "kind": "terminal_sheet_conductor_conversion",
                                        "status": "manual_user_action_required",
                                        "validation_status": "preflight_supported_live_unproven",
                                        "supported_fixture": "terminal_sheet_source_group",
                                        "expected_absent_loss_code": "hfss_terminal_lumped_port_solid_conductors_unsupported",
                                        "solver_execution": False,
                                        "artifact_translation": False,
                                        "requires_user_acceptance": True,
                                        "operation_names": [
                                            "add_explicit_sheet_conductor",
                                            "rewire_lumped_port_waveform",
                                            "validate_terminal_integration_line",
                                            "rerun_adapter_compatibility_check",
                                        ],
                                        "blocked_conductor_count": 1,
                                        "candidate_sheet_nodes": ["node_patch_terminal_sheet"],
                                    }
                                ],
                            }
                        ],
                        "mesh_policy_review": {
                            "checked_case_count": 1,
                            "ready_case_ids": [],
                            "blocked_case_ids": ["body_material_grid_mesh_refinement"],
                            "blocked_case_count": 1,
                            "blocker_reasons": ["hfss_mesh_policy_recommendations"],
                            "total_recommendation_count": 1,
                            "cases": [
                                {
                                    "case_id": "body_material_grid_mesh_refinement",
                                    "ready": False,
                                    "blocker_reasons": ["hfss_mesh_policy_recommendations"],
                                    "recommendation_count": 1,
                                    "recommendations": [
                                        {
                                            "target_node": "node_body_torso",
                                            "status": "explicit_refinement_coarser_than_policy",
                                            "reason_codes": ["material_slot_thickness"],
                                            "recommended_max_cell_size_expr": "1mm",
                                        }
                                    ],
                                }
                            ],
                        },
                        "contract_preflight": {
                            "checked_case_count": 2,
                            "success_case_count": 2,
                            "failed_case_ids": [],
                            "totals": {
                                "setup_contract_count": 2,
                                "frequency_sweep_contract_count": 3,
                                "setup_call_kwargs_contract_count": 0,
                                "source_boundary_contract_count": 4,
                                "source_boundary_call_kwargs_contract_count": 4,
                                "output_contract_count": 5,
                                "output_call_kwargs_contract_count": 5,
                            },
                            "cases": [
                                {
                                    "case_id": "lumped_port_touchstone",
                                    "preflight_success": True,
                                    "setup": {
                                        "checked": True,
                                        "success": True,
                                        "checked_count": 1,
                                        "invalid_count": 0,
                                        "setup_contract_count": 1,
                                        "frequency_sweep_contract_count": 1,
                                        "call_kwargs_contract_count": 0,
                                    },
                                    "source_boundary": {
                                        "checked": True,
                                        "success": True,
                                        "source_contract_count": 1,
                                        "boundary_contract_count": 1,
                                        "lowering_contract_count": 2,
                                        "call_kwargs_contract_count": 2,
                                    },
                                    "outputs": {
                                        "checked": True,
                                        "success": True,
                                        "output_contract_count": 2,
                                        "call_kwargs_contract_count": 2,
                                        "checked_count": 2,
                                        "invalid_count": 0,
                                    },
                                }
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            validation_path.write_text(json.dumps({"success": True, "check_count": 20}), encoding="utf-8")

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner matrix compact summary validation is surfaced in design iteration state/UI.",
                phase["evidence"],
            )
            self.assertIn(
                "Latest HFSS compact summary validation succeeded (20 check(s), compact artifact present, no cases payload).",
                phase["evidence"],
            )
            self.assertTrue(assessment["hfss_compact_summary_validation"]["success"])
            status = hfss_generated_runner_matrix_summary_validation_status(root)
            self.assertTrue(status["success"])
            self.assertTrue(status["validation_report_exists"])
            self.assertEqual(status["validation_report_path"], str(validation_path))
            self.assertEqual(status["translation_block_count"], 1)
            self.assertEqual(
                status["translation_block_error_codes"],
                ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
            )
            self.assertEqual(status["translation_blocks"][0]["case_id"], "terminal_lumped_source_group")
            repair_summary = status["translation_blocks"][0]["repair_summaries"][0]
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
            self.assertEqual(status["mesh_policy_blocked_case_count"], 1)
            self.assertEqual(status["mesh_policy_blocker_reasons"], ["hfss_mesh_policy_recommendations"])
            self.assertEqual(
                status["mesh_policy_review"]["cases"][0]["recommendations"][0]["target_node"],
                "node_body_torso",
            )
            self.assertEqual(status["contract_preflight_checked_case_count"], 2)
            self.assertEqual(status["contract_preflight_totals"]["source_boundary_call_kwargs_contract_count"], 4)
            self.assertEqual(status["contract_preflight_totals"]["output_call_kwargs_contract_count"], 5)
            self.assertEqual(status["contract_preflight"]["cases"][0]["case_id"], "lumped_port_touchstone")
            self.assertEqual(status["contract_preflight"]["cases"][0]["outputs"]["output_contract_count"], 2)

    def test_assessment_detects_terminal_fixture_geometry_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_text(
                "\n".join(
                    [
                        "def _terminal_lumped_source_group_fixture_validation(simir): return {}",
                        "fixture_validation = True",
                        "terminal_fixture_line_start_contacts_signal = True",
                        "terminal_fixture_line_end_contacts_reference = True",
                    ]
                ),
                encoding="utf-8",
            )
            matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
            matrix_test_path.parent.mkdir(parents=True, exist_ok=True)
            matrix_test_path.write_text(
                "\n".join(
                    [
                        "def test_terminal_matrix_fixture_validation_rejects_detached_integration_line(): pass",
                        '"fixture_validation:terminal_fixture_line_start_contacts_signal"',
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner terminal fixture geometry validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_setup_frequency_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "setup_frequency_valid = True",
                        "def setup_frequency_validation_payload(simir): return {}",
                        "def setup_frequency_errors(simir): return []",
                        "def study_setup_frequency_expr(study): return '1GHz'",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_fails_for_missing_study_frequency_without_launch(): pass",
                        "def test_rendered_script_rejects_missing_setup_frequency_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner setup-frequency preflight validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_setup_sweep_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "setup_frequency_valid = True",
                        "def setup_frequency_validation_payload(simir): return {}",
                        "def setup_frequency_errors(simir): return []",
                        "def study_setup_frequency_expr(study): return '1GHz'",
                        "setup_sweep_references_valid = True",
                        "def setup_sweep_reference_validation_payload(simir): return {}",
                        "def setup_sweep_reference_errors(simir): return []",
                        "def output_setup_sweep_value(output): return None",
                        "setup_lowering_contracts_valid = True",
                        "def setup_lowering_contracts_payload(simir): return {}",
                        "frequency_sweep_contracts = []",
                        '{"command": "hfss.create_setup"}',
                        '{"command": "hfss.create_linear_count_sweep"}',
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_fails_for_missing_study_frequency_without_launch(): pass",
                        "def test_rendered_script_rejects_missing_setup_frequency_before_constructing_hfss(): pass",
                        "def test_rendered_script_preflight_fails_for_unsupported_output_setup_sweep_without_launch(): pass",
                        "def test_rendered_script_rejects_unsupported_setup_sweep_before_constructing_hfss(): pass",
                        "setup_lowering_contracts_valid",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner setup-sweep reference preflight validation detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner setup/sweep command contract preflight trace detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_port_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "port_excitations_valid = True",
                        "def port_excitation_validation_payload(simir): return {}",
                        "def port_excitation_errors(simir): return []",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_reports_lowerable_port_excitations_without_launch(): pass",
                        "def test_rendered_script_preflight_fails_for_malformed_port_without_launch(): pass",
                        "def test_rendered_script_rejects_malformed_port_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner port-excitation preflight validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_material_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "material_references_valid = True",
                        "def material_reference_validation_payload(simir): return {}",
                        "def material_reference_errors(simir): return []",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_reports_material_references_without_launch(): pass",
                        "def test_rendered_script_preflight_fails_for_missing_material_reference_without_launch(): pass",
                        "def test_rendered_script_rejects_missing_material_reference_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner material-reference preflight validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_geometry_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "geometry_lowering_valid = True",
                        "def geometry_lowering_validation_payload(simir): return {}",
                        "def geometry_lowering_errors(simir): return []",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_reports_geometry_lowering_without_launch(): pass",
                        "def test_rendered_script_preflight_fails_for_unsupported_geometry_without_launch(): pass",
                        "def test_rendered_script_rejects_malformed_geometry_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_primitive_lowering")

            self.assertIn(
                "HFSS generated-runner geometry-lowering preflight validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_source_boundary_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "source_boundary_lowering_valid = True",
                        "def source_boundary_lowering_validation_payload(simir): return {}",
                        "def source_boundary_lowering_errors(simir): return {}",
                        "source_lowering_contracts = []",
                        "boundary_lowering_contracts = []",
                        "lowering_contract_count = 0",
                        '"call_kwargs": {}',
                        '"sheet_call_kwargs": {}',
                        "def planned_object_assignment_name(simir, node_id): return str(node_id)",
                        "def planned_axis_direction_from_line(line): return 'ZNeg'",
                        '{"command": "hfss.create_floquet_port"}',
                        '{"command": "hfss.plane_wave"}',
                        '{"command": "hfss.create_open_region"}',
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_reports_source_boundary_lowering_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_plane_wave_open_region_contract_without_launch(): pass",
                        '"call_kwargs"',
                        "def test_rendered_script_preflight_fails_for_unsupported_source_boundary_without_launch(): pass",
                        "def test_rendered_script_rejects_unsupported_boundary_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner source/boundary lowering preflight validation detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner source/boundary command contract preflight trace detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner source/boundary PyAEDT call-kwargs contract trace detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_mesh_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "mesh_refinements_valid = True",
                        "def mesh_refinement_validation_payload(simir): return {}",
                        "def mesh_refinement_errors(simir): return []",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_reports_mesh_refinements_without_launch(): pass",
                        "def test_rendered_script_preflight_fails_for_invalid_mesh_refinement_without_launch(): pass",
                        "def test_rendered_script_rejects_invalid_mesh_refinement_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner mesh-refinement preflight validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_output_preflight_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "outputs_lowering_valid = True",
                        "def output_lowering_validation_payload(simir): return {}",
                        "def output_lowering_errors(simir): return []",
                        "output_lowering_contracts = []",
                        "output_lowering_contract_count = 0",
                        "hfss_near_field_volume_grid_invalid",
                        "def near_field_volume_grid_validation_issue(): return {}",
                        "hfss_near_field_volume_target_unsupported",
                        "def near_field_volume_target_validation_issue(): return {}",
                        "hfss_near_field_volume_padding_invalid",
                        "def near_field_volume_padding_validation_issue(): return {}",
                        "hfss_near_field_volume_output_text_invalid",
                        "def near_field_volume_output_text_validation_issue(): return {}",
                        "hfss_near_field_volume_grid_type_unsupported",
                        "def near_field_volume_grid_type_validation_issue(): return {}",
                        "hfss_near_field_volume_export_option_unsupported",
                        "def near_field_volume_export_option_validation_issue(): return {}",
                        "hfss_near_field_volume_bounds_invalid",
                        "def near_field_volume_bounds_validation_issue(): return {}",
                        "hfss_far_field_sweep_unsupported",
                        "def far_field_sweep_validation_issue(): return {}",
                        "hfss_far_field_setup_sweep_unsupported",
                        "def far_field_setup_sweep_validation_issue(): return {}",
                        "def valid_frequency_sweep_names_for_study(): return {}",
                        "hfss_far_field_frequency_invalid",
                        "def far_field_frequency_validation_issue(): return {}",
                        "hfss_far_field_report_name_invalid",
                        "def far_field_report_name_validation_issue(): return {}",
                        "hfss_far_field_expression_unsupported",
                        "def far_field_expression_validation_issue(): return {}",
                        "hfss_far_field_sphere_invalid",
                        "def far_field_sphere_validation_issue(): return {}",
                        "hfss_far_field_radiation_context_missing",
                        "def far_field_radiation_context_validation_issue(): return {}",
                        "hfss_far_field_source_context_unsupported",
                        "def far_field_source_context_validation_issue(): return {}",
                        "hfss_far_field_source_selector_conflict",
                        "def far_field_source_selector_conflict_validation_issue(): return {}",
                        "hfss_far_field_source_group_invalid",
                        "def far_field_source_group_validation_issue(): return {}",
                        '"setup_call_kwargs": {}',
                        '"report_call_kwargs": {}',
                        '"report_context_variants": []',
                        '"source_context_dict"',
                        '"edit_sources_call_kwargs": {}',
                        '"export_call_args": []',
                        "def planned_edit_sources_assignment(spec): return {}",
                        "def planned_far_field_report_source_context(spec): return None",
                        '{"command": "hfss.export_touchstone"}',
                        '{"command": "hfss.post.export_report_to_csv"}',
                        '{"command": "hfss.post.export_field_file_on_grid"}',
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_reports_lowerable_outputs_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_near_field_output_contract_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_near_field_grid_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_near_field_target_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_near_field_padding_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_near_field_output_text_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_near_field_grid_type_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_near_field_export_option_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_near_field_bounds_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_far_field_sweep_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_far_field_setup_sweep_without_launch(): pass",
                        "def test_translates_far_field_csv_with_declared_setup_sweep_to_hfss_export(): pass",
                        "def test_rendered_script_preflight_accepts_explicit_far_field_setup_sweep_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_far_field_frequency_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_far_field_report_name_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_far_field_expression_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_far_field_sphere_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_far_field_angle_range_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_missing_far_field_radiation_context_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_unsupported_far_field_source_context_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_source_context_output_contract_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_ambiguous_far_field_source_selector_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_far_field_source_group_source_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_invalid_far_field_source_group_weight_without_launch(): pass",
                        "def test_rendered_script_preflight_reports_weighted_source_group_output_contract_without_launch(): pass",
                        "def test_rendered_script_preflight_fails_for_unsupported_output_without_launch(): pass",
                        "def test_rendered_script_rejects_unsupported_output_before_constructing_hfss(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner output-lowering preflight validation detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner output command contract preflight trace detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner output/export PyAEDT call-kwargs contract trace detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume invalid-grid diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume unsupported-target diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume invalid-padding diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume invalid output text diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume unsupported grid-type diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume unsupported export-option diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS near-field volume invalid bounds diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field unsupported sweep diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field unsupported setup-sweep diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field explicit setup-sweep acceptance coverage detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field invalid frequency diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field invalid report-name diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field unsupported expression diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field invalid sphere/angle diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field missing radiation-context diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field unsupported source-context diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field source-selector conflict diagnostics detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS far-field source-group invalid-structure diagnostics detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_frequency_sweep_lowering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
            adapter_path.parent.mkdir(parents=True)
            adapter_path.write_text(
                "\n".join(
                    [
                        "frequency_sweeps_valid = True",
                        "def frequency_sweep_validation_payload(simir): return {}",
                        "def apply_frequency_sweeps(hfss, setup, study): return hfss.create_linear_count_sweep()",
                        "create_linear_count_sweep = True",
                    ]
                ),
                encoding="utf-8",
            )
            hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
            hfss_adapter_test_path.parent.mkdir(parents=True, exist_ok=True)
            hfss_adapter_test_path.write_text(
                "\n".join(
                    [
                        "def test_rendered_script_preflight_accepts_explicit_frequency_sweep_reference_without_launch(): pass",
                        "def test_rendered_script_preflight_fails_for_invalid_frequency_sweep_without_launch(): pass",
                        "def test_rendered_script_lowers_explicit_frequency_sweep(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner explicit frequency sweep lowering detected.",
                phase["evidence"],
            )

    def test_assessment_detects_simir_frequency_sweep_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema_path = root / "src" / "agents" / "ir" / "simir.schema.yaml"
            schema_path.parent.mkdir(parents=True)
            schema_path.write_text(
                "\n".join(
                    [
                        '"FrequencySweepSpec": {}',
                        '"frequency_sweeps": []',
                        '"sweeps": []',
                    ]
                ),
                encoding="utf-8",
            )
            validate_path = root / "python" / "simulation" / "simir" / "validate.py"
            validate_path.parent.mkdir(parents=True)
            validate_path.write_text(
                "\n".join(
                    [
                        "def _validate_study_frequency_sweeps(index, study): return []",
                        "def _output_setup_sweep(output): return None",
                    ]
                ),
                encoding="utf-8",
            )
            schema_test_path = root / "python" / "simulation" / "test_simir_schema.py"
            schema_test_path.write_text(
                "def test_study_frequency_sweeps_are_schema_backed(): pass",
                encoding="utf-8",
            )
            fixture_test_path = root / "python" / "simulation" / "test_simir_fixtures.py"
            fixture_test_path.write_text(
                "\n".join(
                    [
                        "def test_frequency_sweep_contract_accepts_declared_output_reference(): pass",
                        "def test_frequency_sweep_contract_rejects_bad_range_duplicate_and_missing_reference(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "simir")

            self.assertIn(
                "SimIR named frequency-sweep contract and semantic validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_simir_material_frequency_range_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema_path = root / "src" / "agents" / "ir" / "simir.schema.yaml"
            schema_path.parent.mkdir(parents=True)
            schema_path.write_text('"FrequencySweepSpec": {}', encoding="utf-8")
            validate_path = root / "python" / "simulation" / "simir" / "validate.py"
            validate_path.parent.mkdir(parents=True)
            validate_path.write_text(
                "\n".join(
                    [
                        "def _validate_material_frequency_coverage(index, study, nodes, materials): return []",
                        "def _study_requested_frequency_ranges_hz(study): return []",
                        "def _property_frequency_valid_ranges_hz(prop): return []",
                        "valid_range = True",
                        "valid_ranges = True",
                    ]
                ),
                encoding="utf-8",
            )
            fixture_test_path = root / "python" / "simulation" / "test_simir_fixtures.py"
            fixture_test_path.write_text(
                "\n".join(
                    [
                        "def test_material_frequency_range_accepts_covered_study_and_sweep(): pass",
                        "def test_material_frequency_range_rejects_out_of_range_named_sweep(): pass",
                    ]
                ),
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "simir")

            self.assertIn(
                "SimIR material-frequency range compatibility validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_material_frequency_schema_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_selection_path = root / "python" / "simulation" / "simir" / "adapter_selection.py"
            adapter_selection_path.parent.mkdir(parents=True)
            adapter_selection_path.write_text(
                "\n".join(
                    [
                        "schema_diagnostics = []",
                        "code = 'material_frequency_range'",
                        "recommended_action = 'Choose a material record valid over the requested range.'",
                        '"repair"',
                    ]
                ),
                encoding="utf-8",
            )
            material_store_path = root / "python" / "simulation" / "materials" / "store.py"
            material_store_path.parent.mkdir(parents=True)
            material_store_path.write_text("def search_frequency_compatible(): pass", encoding="utf-8")
            material_grounding_path = root / "python" / "simulation" / "simir" / "material_grounding.py"
            material_grounding_path.write_text("def material_frequency_repair_payload(): pass", encoding="utf-8")
            material_repair_path = root / "python" / "simulation" / "simir" / "material_repair.py"
            material_repair_path.write_text(
                "\n".join(["def apply_material_frequency_repair(): pass", "validate_simir", "repair_audit", "material_slot_path"]),
                encoding="utf-8",
            )
            app_path = root / "python" / "simulation" / "app.py"
            app_path.write_text(
                "\n".join(
                    [
                        "def _simir_diagnostic_log_lines(payload): return ['Material-frequency mismatch Action: Choose a material record']",
                        "def _append_simir_diagnostics(logs, payload): pass",
                        "Material-frequency mismatch",
                        "Action: {action}",
                        "/api/simir/apply-material-repair",
                        "build_adapter_compatibility_report",
                        "/api/simir/accept-repair",
                        "/api/simir/accept-material-repair",
                        "ACCEPTED_SIMIR_REPAIR_DIR",
                        "_persist_accepted_simir_repair_artifact",
                        "_accepted_repair_audit_policy",
                        "repair_audit_policy_failed",
                        "Accepted repair audit policy violation",
                        "repair_audit_policy_sha256",
                        "Accepted repair audit policy mismatch",
                        "_verify_accepted_simir_repair_reference",
                        "_enforce_accepted_repair_reference_for_solver_request",
                        "requires_accepted_repair",
                        "_verify_requested_accepted_repair_reference_for_request",
                        "context=\"scene analysis\"",
                        "context=\"scene sweep\"",
                        "context=\"scene RIS optimization\"",
                    ]
                ),
                encoding="utf-8",
            )
            compat_test_path = root / "python" / "simulation" / "test_simir_api_compatibility.py"
            compat_test_path.write_text(
                "\n".join(
                    [
                        "def test_geometry_payload_reports_material_frequency_diagnostics(): pass",
                        "def test_material_frequency_diagnostic_logs_include_action_marker(): pass",
                        "def test_geometry_payload_reports_material_frequency_repair_candidates(): pass",
                        "def test_material_repair_route_returns_validated_compatibility_payload_without_solver_launch(): pass",
                        "def test_accept_material_repair_route_persists_validated_artifact_without_solver_launch(): pass",
                        "def test_accept_repair_route_persists_terminal_repair_artifact_without_solver_launch(): pass",
                        "def test_accept_repair_route_rejects_terminal_audit_policy_violation_without_persisting(): pass",
                        "def test_accepted_repair_reference_verifier_rejects_stale_policy_metadata_without_solver_launch(): pass",
                        "def test_action_route_rejects_solver_job_when_accepted_repair_required_without_reference(): pass",
                        "def test_accepted_repair_reference_verifier_rejects_tampered_artifact_without_solver_launch(): pass",
                        "def test_scene_routes_verify_accepted_repair_reference_without_solver_launch(): pass",
                        "def test_scene_sweep_rejects_tampered_accepted_repair_reference_without_solver_launch(): pass",
                        "repair_audit_policy",
                        "repair_audit",
                    ]
                ),
                encoding="utf-8",
            )
            dynamic_app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            dynamic_app_test_path.write_text(
                "repair.candidates\nCandidate materials\ndata-repair-token\nrenderRepairAudit\ndata-repair-action\naccepted_repair",
                encoding="utf-8",
            )
            template_dir = root / "python" / "simulation" / "templates"
            template_dir.mkdir(parents=True)
            for name in ("3d.html", "scene.html"):
                (template_dir / name).write_text(
                    "\n".join(
                        [
                            "renderApiLogs(data.logs)",
                            "renderCompatibilityDiagnostics(data)",
                            "schema_diagnostics",
                            "recommended_action",
                            "Material frequency mismatch",
                            "requested_start_hz",
                            "repair.candidates",
                            "Candidate materials",
                            "currentSimirDocument",
                            "applyMaterialRepair",
                            "/api/simir/apply-material-repair",
                            "material-repair-btn",
                            "data-repair-token",
                            "renderRepairAudit",
                            "Repair Audit",
                            "repair_audit",
                            "material_slot_path",
                            "renderRepairDecisionControls",
                            "applyRepairDecision",
                            "hasPendingRepairDecision",
                            "activeRepairedSimirDocument",
                            "data-repair-action",
                            "/api/simir/accept-repair",
                            "accepted_repair",
                            "activeAcceptedRepairArtifact",
                            "requires_accepted_repair",
                            "acceptedRepairRequestPayload",
                        ]
                    ),
                    encoding="utf-8",
                )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "compatibility_log_visibility")

            self.assertIn(
                "Material-frequency compatibility diagnostics surface recommended actions.",
                phase["evidence"],
            )
            self.assertIn(
                "3D and scene UI render structured SimIR schema diagnostics.",
                phase["evidence"],
            )
            self.assertIn(
                "Material-frequency repair candidates are queried from the material library.",
                phase["evidence"],
            )
            self.assertIn(
                "3D and scene UI render material-frequency repair candidates.",
                phase["evidence"],
            )
            self.assertIn(
                "Material-frequency repair application validates patched SimIR before adapter compatibility.",
                phase["evidence"],
            )
            self.assertIn(
                "3D and scene UI can apply material-frequency repair candidates through the validated repair API.",
                phase["evidence"],
            )
            self.assertIn(
                "Material-frequency repair audit/diff details are returned by the repair API and rendered in chat.",
                phase["evidence"],
            )
            self.assertIn(
                "3D and scene UI expose repair accept/undo controls and gate follow-up simulation actions while a repair is pending.",
                phase["evidence"],
            )
            self.assertIn(
                "Accepted repairs persist validated SimIR artifacts with audit IDs before becoming active.",
                phase["evidence"],
            )
            self.assertIn(
                "Accepted repair artifacts validate no-launch repair audit policy before persistence and replay.",
                phase["evidence"],
            )
            self.assertIn(
                "Accepted repair artifacts verify stored repair audit policy metadata against recomputed policy digests.",
                phase["evidence"],
            )
            self.assertIn(
                "Solver-bound repaired SimIR requests verify accepted artifact references before enqueue/execution.",
                phase["evidence"],
            )
            self.assertIn(
                "Scene analysis, sweep, and RIS optimization requests propagate and verify accepted repair artifacts.",
                phase["evidence"],
            )

    def test_load_latest_state_returns_assessed_not_started_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = load_latest_design_iteration_state(Path(tmp))

            self.assertEqual(state["status"], "not_started")
            self.assertEqual(state["objective"], DEFAULT_OBJECTIVE)
            self.assertGreaterEqual(state["phase_count"], 1)
            self.assertIn("hfss_auto_loss_script_contract", state)
            self.assertIn("hfss_compact_summary_validation", state)
            self.assertIn("hfss_generated_runner_matrix_retry", state)

    def test_hfss_generated_runner_live_success_requires_solve_export_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_smoke_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "completed",
                        "allow_launch": True,
                        "execution": {"status": "completed", "returncode": 0},
                        "export_check": {"success": True},
                        "cleanup": {
                            "processes_remaining_after_cleanup": [],
                            "project_stem_leftovers": [],
                            "remaining_project_artifacts": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(hfss_generated_runner_live_succeeded(root))

            payload = json.loads(report_path.read_text(encoding="utf-8"))
            payload["cleanup"]["processes_remaining_after_cleanup"] = [{"Id": 1234}]
            report_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(hfss_generated_runner_live_succeeded(root))

    def test_hfss_generated_runner_matrix_auto_contract_summary_sanitizes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(
                json.dumps(
                    {
                        "status": "preflight_ready",
                        "created_at": "2026-06-23T04:51:00",
                        "auto_loss_script_contract_summary": {
                            "checked": True,
                            "success": False,
                            "case_count": "8",
                            "checked_case_count": "7",
                            "total_code_checks": "30",
                            "mapped_codes": ["hfss_floquet_auto_port_sheet", ""],
                            "unmapped_codes": ["hfss_new_auto_export"],
                            "failures": [
                                {
                                    "case_id": "synthetic_unmapped",
                                    "code": "hfss_new_auto_export",
                                    "message": "No script needle mapping.",
                                },
                                {"case_id": ""},
                                "ignored",
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = hfss_generated_runner_matrix_auto_contract_summary(root)

            self.assertTrue(summary["available"])
            self.assertTrue(summary["checked"])
            self.assertFalse(summary["success"])
            self.assertEqual(summary["case_count"], 8)
            self.assertEqual(summary["checked_case_count"], 7)
            self.assertEqual(summary["total_code_checks"], 30)
            self.assertEqual(summary["mapped_codes"], ["hfss_floquet_auto_port_sheet"])
            self.assertEqual(summary["unmapped_codes"], ["hfss_new_auto_export"])
            self.assertEqual(summary["failures"][0]["case_id"], "synthetic_unmapped")
            self.assertEqual(len(summary["failures"]), 1)

    def test_hfss_generated_runner_matrix_live_success_tracks_selected_case_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "completed",
                        "allow_launch": True,
                        "cases": [
                            {
                                "id": "weighted_floquet_source_group",
                                "success": True,
                                "status": "completed",
                                "live_attempted": True,
                                "execution": {"status": "completed", "returncode": 0},
                                "export_check": {"success": True},
                                "cleanup": {
                                    "processes_remaining_after_cleanup": [],
                                    "project_stem_leftovers": [],
                                    "remaining_project_artifacts": [],
                                },
                            },
                            {
                                "id": "terminal_lumped_source_group",
                                "success": True,
                                "status": "preflight_ready",
                                "live_attempted": False,
                                "execution": {"attempted": False},
                                "export_check": {"attempted": False},
                                "cleanup": {},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(hfss_generated_runner_matrix_live_succeeded(root))
            self.assertTrue(
                hfss_generated_runner_matrix_live_succeeded(
                    root,
                    "weighted_floquet_source_group",
                )
            )
            self.assertFalse(
                hfss_generated_runner_matrix_live_succeeded(
                    root,
                    "terminal_lumped_source_group",
                )
            )

            payload = json.loads(report_path.read_text(encoding="utf-8"))
            payload["cases"][0]["cleanup"]["remaining_project_artifacts"] = ["weighted_floquet_source_group.aedt"]
            report_path.write_text(json.dumps(payload), encoding="utf-8")

            self.assertFalse(hfss_generated_runner_matrix_live_succeeded(root))
            self.assertFalse(
                hfss_generated_runner_matrix_live_succeeded(
                    root,
                    "weighted_floquet_source_group",
                )
            )

    def test_hfss_generated_runner_matrix_live_success_reads_cumulative_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_path = root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_live_history.json"
            history_path.parent.mkdir(parents=True)
            history_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "completed_case_ids": ["weighted_floquet_source_group", "terminal_lumped_source_group"],
                        "case_results": {
                            "weighted_floquet_source_group": _matrix_history_case("weighted_floquet_source_group"),
                            "terminal_lumped_source_group": _matrix_history_case("terminal_lumped_source_group"),
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(hfss_generated_runner_matrix_live_succeeded(root))
            self.assertTrue(
                hfss_generated_runner_matrix_live_succeeded(
                    root,
                    "weighted_floquet_source_group",
                )
            )
            self.assertTrue(
                hfss_generated_runner_matrix_live_succeeded(
                    root,
                    "terminal_lumped_source_group",
                )
            )
            self.assertFalse(
                hfss_generated_runner_matrix_live_succeeded(
                    root,
                    "near_field_explicit_grid",
                )
            )

    def test_hfss_generated_runner_matrix_retry_status_surfaces_license_defer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation_dir = root / ".metaclaw" / "validation"
            validation_dir.mkdir(parents=True)
            report_path = validation_dir / "hfss_generated_runner_matrix_retry_latest.yaml"
            write_report(
                report_path,
                    {
                        "success": True,
                        "status": "deferred_license_unavailable",
                        "created_at": "2026-06-24T17:03:31",
                        "case_id": "lumped_port_touchstone",
                        "allow_launch": False,
                        "preflight_only": False,
                        "ready": False,
                        "live_attempted": False,
                        "live_success": False,
                        "execution": {"attempted": False},
                        "license_gate": {
                            "checked": True,
                            "ready": False,
                            "reason": "license_feature_unavailable",
                            "available_count": 0,
                            "message": "No electronics_desktop license features are reported as available.",
                        },
                        "retry_decision": {
                            "decision": "not_ready_for_supervised_launch",
                            "reason": "license_feature_unavailable",
                            "license_checked": True,
                            "license_ready": False,
                            "license_available_count": 0,
                            "license_reason": "license_feature_unavailable",
                            "live_attempted": False,
                            "live_success": False,
                            "matrix_status": "preflight_ready",
                            "case_status": "preflight_ready",
                        },
                        "matrix_preflight": {"status": "preflight_ready"},
                        "case_preflight": {"id": "lumped_port_touchstone", "status": "preflight_ready"},
                    }
            )

            status = hfss_generated_runner_matrix_retry_status(root)

            self.assertTrue(status["available"])
            self.assertTrue(status["success"])
            self.assertTrue(status["deferred"])
            self.assertFalse(status["ready"])
            self.assertFalse(status["live_attempted"])
            self.assertFalse(status["execution_attempted"])
            self.assertEqual(status["case_id"], "lumped_port_touchstone")
            self.assertEqual(status["license_available_count"], 0)
            self.assertEqual(status["license_reason"], "license_feature_unavailable")
            self.assertEqual(status["decision"], "not_ready_for_supervised_launch")
            self.assertTrue(hfss_generated_runner_matrix_retry_deferred(root))

            handoff = render_handoff_summary(
                {
                    "status": "ready_for_next_increment",
                    "objective": "Surface matrix retry status.",
                    "assessment": {
                        "phases": [],
                        "next_actions": [],
                        "hfss_generated_runner_matrix_retry": status,
                    },
                    "iterations": [],
                }
            )
            self.assertIn("HFSS Generated-Runner Matrix Retry Status", handoff)
            self.assertIn("Status: deferred_by_license", handoff)
            self.assertIn("available_count=0", handoff)
            self.assertIn("attempted=False", handoff)

            payload = read_report(report_path)
            payload["execution"]["attempted"] = True
            write_report(report_path, payload)
            unsafe_status = hfss_generated_runner_matrix_retry_status(root)
            self.assertFalse(unsafe_status["success"])
            self.assertFalse(unsafe_status["deferred"])
            self.assertTrue(unsafe_status["execution_attempted"])
            self.assertFalse(hfss_generated_runner_matrix_retry_deferred(root))

    def test_hfss_stackup_terminal_live_success_requires_export_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_latest.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "completed",
                        "allow_launch": True,
                        "export_check": {"success": True, "exported_files": ["stackup.s1p"]},
                        "cleanup": {
                            "cleanup_errors": [],
                            "processes_remaining_after_cleanup": [],
                            "project_stem_leftovers": [],
                            "remaining_project_artifacts": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(hfss_stackup_terminal_live_succeeded(root))

            payload = json.loads(report_path.read_text(encoding="utf-8"))
            payload["cleanup"]["project_stem_leftovers"] = ["metaclaw_hfss_stackup_terminal_smoke.aedt.lock"]
            report_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(hfss_stackup_terminal_live_succeeded(root))

    def test_hfss_stackup_terminal_live_success_reads_cumulative_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation_dir = root / ".metaclaw" / "validation"
            validation_dir.mkdir(parents=True)
            (validation_dir / "hfss_stackup_terminal_smoke_latest.json").write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "preflight_passed",
                        "allow_launch": False,
                        "execution": {"attempted": False},
                        "export_check": {"success": False},
                        "cleanup": {},
                    }
                ),
                encoding="utf-8",
            )
            (validation_dir / "hfss_stackup_terminal_smoke_history.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "latest_live_success": {
                            "success": True,
                            "status": "completed",
                            "allow_launch": True,
                            "execution_attempted": True,
                            "exported_file_count": 1,
                            "cleanup_error_count": 0,
                            "processes_remaining_after_cleanup_count": 0,
                            "project_stem_leftover_count": 0,
                            "remaining_project_artifact_count": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(hfss_stackup_terminal_live_succeeded(root))

    def test_hfss_stackup_terminal_license_feature_unavailable_reads_history_and_latest_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation_dir = root / ".metaclaw" / "validation"
            validation_dir.mkdir(parents=True)
            history_path = validation_dir / "hfss_stackup_terminal_smoke_history.json"
            history_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "latest_record": {
                            "status": "live_preflight_blocked",
                            "reason": "license_feature_unavailable",
                            "license_gate_blocked": True,
                            "license_available_count": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(hfss_stackup_terminal_license_feature_unavailable(root))

            history_path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            (validation_dir / "hfss_stackup_terminal_smoke_latest.json").write_text(
                json.dumps(
                    {
                        "status": "live_preflight_blocked",
                        "reason": "license_feature_unavailable",
                        "live_license_feature_gate": {
                            "reason": "license_feature_unavailable",
                            "available_count": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(hfss_stackup_terminal_license_feature_unavailable(root))

    def test_hfss_stackup_terminal_retry_deferred_requires_no_live_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation_dir = root / ".metaclaw" / "validation"
            validation_dir.mkdir(parents=True)
            report_path = validation_dir / "hfss_stackup_terminal_retry_latest.json"
            report_path.write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": "deferred_license_unavailable",
                        "reason": "license_feature_unavailable",
                        "ready": False,
                        "live_attempted": False,
                        "live_success": False,
                        "execution": {"attempted": False},
                        "license_gate": {
                            "reason": "license_feature_unavailable",
                            "available_count": 0,
                        },
                        "retry_decision": {
                            "decision": "defer_before_launch",
                            "reason": "license_feature_unavailable",
                            "live_attempted": False,
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(hfss_stackup_terminal_retry_deferred(root))
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            payload["execution"]["attempted"] = True
            report_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(hfss_stackup_terminal_retry_deferred(root))
            payload["execution"]["attempted"] = False
            payload["retry_decision"]["decision"] = "ready_for_supervised_launch"
            report_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(hfss_stackup_terminal_retry_deferred(root))
            payload["allow_launch"] = False
            payload["preflight_only"] = True
            payload["retry_decision"]["decision"] = "not_ready_for_supervised_launch"
            payload["retry_decision"]["reason"] = "license_feature_unavailable"
            report_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(hfss_stackup_terminal_retry_deferred(root))

    def test_assessment_detects_stackup_retry_decision_ui_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_path = root / "python" / "simulation" / "app.py"
            app_path.parent.mkdir(parents=True)
            app_path.write_text(
                "\n".join(
                    [
                        "STACKUP_TERMINAL_RETRY_REPORT_FILE = object()",
                        "def _stackup_terminal_retry_status_payload():",
                        "    return {'stackup_terminal_retry': True, 'report_age_seconds': 1, 'report_is_stale': False, 'stackup_build_plan_available': True, 'stackup_build_plan_validation_success': True}",
                        "def _run_stackup_terminal_retry_refresh_job():",
                        "    return {'action': 'hfss_stackup_retry_refresh'}",
                        "def _design_iteration_state_payload():",
                        "    return {'stackup_terminal_retry': _stackup_terminal_retry_status_payload()}",
                        '"defer_before_launch"',
                        '"ready_for_supervised_launch"',
                        '"not_ready_for_supervised_launch"',
                        "hfss_stackup_retry_refresh = _run_stackup_terminal_retry_refresh_job",
                    ]
                ),
                encoding="utf-8",
            )
            template_path = root / "python" / "simulation" / "templates" / "index.html"
            template_path.parent.mkdir(parents=True)
            template_path.write_text(
                "\n".join(
                    [
                        "<div id=\"design-iteration-stackup-retry-details\"></div>",
                        "<button onclick=\"queueStackupRetryRefresh()\">Refresh Stackup Retry</button>",
                        "<script>",
                        "function renderStackupTerminalRetry(retry) { return retry.stackup_terminal_retry; }",
                        "function queueStackupRetryRefresh() { return 'hfss_stackup_retry_refresh'; }",
                        "const retryFreshness = retry.report_freshness_status;",
                        "const buildPlan = retry.stackup_build_plan;",
                        "'build plan ready'",
                        "'build plan validation passed'",
                        "</script>",
                    ]
                ),
                encoding="utf-8",
            )
            stackup_path = root / "python" / "simulation" / "validation" / "hfss_stackup_terminal_smoke.py"
            stackup_path.parent.mkdir(parents=True, exist_ok=True)
            stackup_path.write_text(
                "def _stackup_terminal_build_plan(): return {'stackup_build_plan': True}\n"
                "def _validate_stackup_terminal_build_plan(plan): return {'stackup_build_plan_validation': True}\n"
                "'stackup_build_plan_frequency_expression_matches_hz'\n"
                "'stackup_build_plan_port_type_lumped'\n"
                "'stackup_build_plan_port_reference_layer_is_ground'\n"
                "'stackup_build_plan_setup_pass_contract'\n"
                "stackup_build_plan = _stackup_terminal_build_plan()\n",
                encoding="utf-8",
            )
            test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            test_path.write_text(
                "def test_stackup_terminal_retry_refresh_job_runs_no_launch():\n"
                "    assert 'stackup_terminal_retry'\n"
                "    assert 'report_freshness_status'\n",
                encoding="utf-8",
            )
            stackup_test_path = root / "python" / "simulation" / "test_hfss_stackup_terminal_smoke.py"
            stackup_test_path.write_text(
                "def test_stackup_terminal_preflight_accepts_injected_modules_without_launch():\n"
                "    assert 'stackup_build_plan'\n",
                encoding="utf-8",
            )
            stackup_test_path.write_text(
                stackup_test_path.read_text(encoding="utf-8")
                + "def test_stackup_terminal_build_plan_validation_rejects_bad_port_reference():\n"
                + "    assert 'stackup_build_plan_validation'\n",
                encoding="utf-8",
            )
            stackup_test_path.write_text(
                stackup_test_path.read_text(encoding="utf-8")
                + "def test_stackup_terminal_build_plan_validation_rejects_port_on_non_ground_layer():\n"
                + "    assert 'stackup_build_plan_port_reference_layer_is_ground'\n"
                + "def test_stackup_terminal_build_plan_validation_rejects_bad_setup_contract():\n"
                + "    assert 'stackup_build_plan_setup_pass_contract'\n",
                encoding="utf-8",
            )
            test_path.write_text(
                test_path.read_text(encoding="utf-8")
                + "def test_stackup_terminal_retry_payload_surfaces_build_plan():\n"
                + "    assert 'stackup_build_plan'\n"
                + "    assert 'stackup_build_plan_validation_success'\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS Stackup3D Terminal retry decision is surfaced in design iteration state/UI.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS Stackup3D Terminal retry report freshness is surfaced in design iteration state/UI.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS Stackup3D Terminal retry readiness can be refreshed without launching AEDT/HFSS.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS Stackup3D Terminal no-launch build plan is surfaced in retry reports and UI.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS Stackup3D Terminal no-launch build plan validation gate detected.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS Stackup3D Terminal setup/pass and lumped-port reference contract validation detected.",
                phase["evidence"],
            )

    def test_assessment_detects_generated_runner_matrix_retry_refresh_action(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_path = root / "python" / "simulation" / "app.py"
            app_path.parent.mkdir(parents=True)
            app_path.write_text(
                "\n".join(
                    [
                        "GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE = object()",
                        "def _generated_runner_matrix_retry_status_payload():",
                        "    return {'generated_runner_matrix_retry': True, 'report_age_seconds': 1, 'report_is_stale': False, 'report_freshness_status': 'fresh'}",
                        "def _run_generated_runner_matrix_retry_refresh_job():",
                        "    return {'action': 'hfss_matrix_retry_refresh'}",
                        "def _design_iteration_state_payload():",
                        "    return {'generated_runner_matrix_retry': _generated_runner_matrix_retry_status_payload()}",
                        "hfss_matrix_retry_refresh = _run_generated_runner_matrix_retry_refresh_job",
                    ]
                ),
                encoding="utf-8",
            )
            template_path = root / "python" / "simulation" / "templates" / "index.html"
            template_path.parent.mkdir(parents=True)
            template_path.write_text(
                "\n".join(
                    [
                        "<div id=\"design-iteration-matrix-retry-details\"></div>",
                        "<button onclick=\"queueGeneratedRunnerMatrixRetryRefresh()\">Refresh Matrix Retry</button>",
                        "<script>",
                        "function renderGeneratedRunnerMatrixRetry(retry) { return retry.generated_runner_matrix_retry; }",
                        "function queueGeneratedRunnerMatrixRetryRefresh() { return 'hfss_matrix_retry_refresh'; }",
                        "const retryFreshness = retry.report_freshness_status;",
                        "const matrixStatus = retry.matrix_status;",
                        "const caseStatus = retry.case_status;",
                        "</script>",
                    ]
                ),
                encoding="utf-8",
            )
            test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
            test_path.write_text(
                "def test_generated_runner_matrix_retry_refresh_job_runs_no_launch():\n"
                "    assert 'generated_runner_matrix_retry'\n"
                "    assert 'report_freshness_status'\n",
                encoding="utf-8",
            )

            assessment = assess_project(root)
            phase = next(item for item in assessment["phases"] if item["id"] == "hfss_setup_lowering")

            self.assertIn(
                "HFSS generated-runner matrix retry decision is surfaced in design iteration state/UI.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix retry report freshness is surfaced in design iteration state/UI.",
                phase["evidence"],
            )
            self.assertIn(
                "HFSS generated-runner matrix retry readiness can be refreshed without launching AEDT/HFSS.",
                phase["evidence"],
            )

    def test_stackup_terminal_live_recommendation_respects_license_gate(self) -> None:
        self.assertEqual(
            _stackup_terminal_live_recommendation(live_success=False, license_unavailable=True),
            STACKUP_OFFLINE_FIXTURE_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
            ),
            STACKUP_ADDITIONAL_OFFLINE_FIXTURE_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
            ),
            STACKUP_MOTION_ROUTING_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
            ),
            STACKUP_MOTION_BATCH_VALIDATION_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
            ),
            STACKUP_MOTION_UI_TRACE_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
                motion_ui_traceable=True,
            ),
            STACKUP_MOTION_RELATION_POLICY_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
                motion_ui_traceable=True,
                motion_relation_policy_validated=True,
            ),
            STACKUP_MOTION_LIVE_GATE_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
                motion_ui_traceable=True,
                motion_relation_policy_validated=True,
                motion_live_gate_present=True,
            ),
            STACKUP_MOTION_GATE_INTEGRATION_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
                motion_ui_traceable=True,
                motion_relation_policy_validated=True,
                motion_live_gate_present=True,
                motion_gate_integrated=True,
            ),
            STACKUP_MOTION_GATE_TRANSCRIPT_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
                motion_ui_traceable=True,
                motion_relation_policy_validated=True,
                motion_live_gate_present=True,
                motion_gate_integrated=True,
                motion_gate_transcript_covered=True,
            ),
            STACKUP_LICENSE_RETRY_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(
                live_success=False,
                license_unavailable=True,
                offline_fixture_expanded=True,
                dynamic_fixture_expanded=True,
                motion_snapshot_expanded=True,
                motion_batch_validated=True,
                motion_ui_traceable=True,
                motion_relation_policy_validated=True,
                motion_live_gate_present=True,
                motion_gate_integrated=True,
                motion_gate_transcript_covered=True,
                stackup_license_retry_deferred=True,
            ),
            STACKUP_LICENSE_DEFERRED_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_followup_recommendation(live_success=False, license_unavailable=True),
            STACKUP_LICENSE_RETRY_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(live_success=False, license_unavailable=False),
            STACKUP_LIVE_ACTION,
        )
        self.assertEqual(
            _stackup_terminal_live_recommendation(live_success=True, license_unavailable=True),
            STACKUP_REMAINING_MATRIX_ACTION,
        )


def _matrix_history_case(case_id: str) -> dict:
    return {
        "id": case_id,
        "success": True,
        "status": "completed",
        "execution": {"status": "completed", "returncode": 0},
        "export_check": {"success": True},
        "cleanup": {
            "cleanup_errors": [],
            "processes_remaining_after_cleanup": [],
            "project_stem_leftovers": [],
            "remaining_project_artifacts": [],
        },
    }


if __name__ == "__main__":
    unittest.main()
