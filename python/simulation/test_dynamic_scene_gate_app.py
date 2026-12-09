from __future__ import annotations

import json
from metaclaw_core import yaml_io
from simulation.validation.report_storage import write_report
from metaclaw_core.yaml_io import read_yaml, dumps as dump_yaml
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock


def _yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validation.hfss_generated_runner_matrix import run_hfss_generated_runner_matrix


class DynamicSceneGateAppTests(unittest.TestCase):
    def setUp(self) -> None:
        import app

        self.app_module = app
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.original_gate_report = app.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE
        self.original_stackup_retry_report = app.STACKUP_TERMINAL_RETRY_REPORT_FILE
        self.original_matrix_retry_report = app.GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE
        self.original_matrix_retry_output_dir = app.GENERATED_RUNNER_MATRIX_RETRY_OUTPUT_DIR
        self.original_artifact_state_file = app.HFSS_ARTIFACT_STATE_FILE
        self.original_review_audit_dir = app.HFSS_MESH_POLICY_REVIEW_DIR
        self.original_stackup_retry_stale_env = os.environ.get(app.STACKUP_TERMINAL_RETRY_STALE_AFTER_SECONDS_ENV)
        self.original_matrix_retry_stale_env = os.environ.get(
            app.GENERATED_RUNNER_MATRIX_RETRY_STALE_AFTER_SECONDS_ENV
        )
        self.original_review_hmac_env = {
            name: os.environ.get(name)
            for name in (
                app.HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV,
                app.HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ID_ENV,
                app.HFSS_MESH_POLICY_REVIEW_REQUIRE_HMAC_ENV,
            )
        }
        for name in self.original_review_hmac_env:
            os.environ.pop(name, None)
        os.environ.pop(app.STACKUP_TERMINAL_RETRY_STALE_AFTER_SECONDS_ENV, None)
        os.environ.pop(app.GENERATED_RUNNER_MATRIX_RETRY_STALE_AFTER_SECONDS_ENV, None)
        app.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE = self.root / "hfss_dynamic_scene_live_gate_latest.yaml"
        app.STACKUP_TERMINAL_RETRY_REPORT_FILE = self.root / "hfss_stackup_terminal_retry_latest.yaml"
        app.GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE = (
            self.root / "hfss_generated_runner_matrix_retry_latest.yaml"
        )
        app.GENERATED_RUNNER_MATRIX_RETRY_OUTPUT_DIR = self.root / "hfss_generated_runner_matrix_retry"
        app.HFSS_ARTIFACT_STATE_FILE = self.root / "hfss_artifact_state.yaml"
        app.HFSS_MESH_POLICY_REVIEW_DIR = self.root / "hfss_mesh_policy_reviews"
        with app.STATE_LOCK:
            self.original_artifact_state = {
                "last_hfss_manifest_path": app.STATE.get("last_hfss_manifest_path", ""),
                "last_hfss_manifest_source": app.STATE.get("last_hfss_manifest_source", ""),
                "last_simir_artifact_path": app.STATE.get("last_simir_artifact_path", ""),
                "last_simir_artifact_source": app.STATE.get("last_simir_artifact_source", ""),
                "last_hfss_artifact_updated_at": app.STATE.get("last_hfss_artifact_updated_at", ""),
            }
            app.STATE.update(
                {
                    "last_hfss_manifest_path": "",
                    "last_hfss_manifest_source": "",
                    "last_simir_artifact_path": "",
                    "last_simir_artifact_source": "",
                    "last_hfss_artifact_updated_at": "",
                }
            )

    def tearDown(self) -> None:
        self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE = self.original_gate_report
        self.app_module.STACKUP_TERMINAL_RETRY_REPORT_FILE = self.original_stackup_retry_report
        self.app_module.GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE = self.original_matrix_retry_report
        self.app_module.GENERATED_RUNNER_MATRIX_RETRY_OUTPUT_DIR = self.original_matrix_retry_output_dir
        self.app_module.HFSS_ARTIFACT_STATE_FILE = self.original_artifact_state_file
        self.app_module.HFSS_MESH_POLICY_REVIEW_DIR = self.original_review_audit_dir
        for name, value in self.original_review_hmac_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if self.original_stackup_retry_stale_env is None:
            os.environ.pop(self.app_module.STACKUP_TERMINAL_RETRY_STALE_AFTER_SECONDS_ENV, None)
        else:
            os.environ[self.app_module.STACKUP_TERMINAL_RETRY_STALE_AFTER_SECONDS_ENV] = self.original_stackup_retry_stale_env
        if self.original_matrix_retry_stale_env is None:
            os.environ.pop(self.app_module.GENERATED_RUNNER_MATRIX_RETRY_STALE_AFTER_SECONDS_ENV, None)
        else:
            os.environ[
                self.app_module.GENERATED_RUNNER_MATRIX_RETRY_STALE_AFTER_SECONDS_ENV
            ] = self.original_matrix_retry_stale_env
        with self.app_module.STATE_LOCK:
            self.app_module.STATE.update(self.original_artifact_state)
        self.temp_dir.cleanup()

    def _clear_jobs(self) -> None:
        with self.app_module.JOB_QUEUE_CONDITION:
            self.app_module.JOB_QUEUE.clear()
        with self.app_module.JOBS_LOCK:
            self.app_module.JOBS.clear()
        with self.app_module.STATE_LOCK:
            self.app_module.STATE["active_job_id"] = None
            self.app_module.STATE["console_lines"] = []
            self.app_module.STATE["last_hfss_manifest_path"] = ""
            self.app_module.STATE["last_hfss_manifest_source"] = ""
            self.app_module.STATE["last_simir_artifact_path"] = ""
            self.app_module.STATE["last_simir_artifact_source"] = ""
            self.app_module.STATE["last_hfss_artifact_updated_at"] = ""

    def _wait_for_job(self, client: object, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.time() + timeout
        latest: dict = {}
        while time.time() < deadline:
            response = client.get(f"/api/job/{job_id}")
            latest = _yaml_body(response)
            if latest.get("status") in {"success", "error"}:
                return latest
            time.sleep(0.05)
        self.fail(f"Timed out waiting for job {job_id}; latest={latest}")

    def _write_hfss_manifest(self, output_dir: Path, mesh_policy_recommendations: list | None = None) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = output_dir / "hfss_manifest.yaml"
        manifest.write_text(
            dump_yaml({"mesh_policy_recommendations": mesh_policy_recommendations or []}, indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest

    def _write_motion_report(self, path: Path, *, created_at: datetime | None = None) -> None:
        policy = {
            "interpolation_policy": "explicit_samples_only",
            "relation_policy": "preserve_strict_relation_offsets",
            "relation_check_count": 18,
            "motion_sensitive_relation_count": 18,
            "strict_relation_kinds": ["contains", "inside", "semantic_part_of"],
        }
        snapshot = {
            "snapshot_id": "fixture_dynamic_snapshot_0ns",
            "time": {"value": 0.0, "unit": "ns"},
            "moved_nodes": ["node_body_torso", "node_box_air"],
            "success": True,
            "translation_status": "translated",
            "translation_success": True,
            "errors": [],
            "artifact_failures": [],
            "artifact_checks": [{"kind": "manifest", "success": True}],
            "artifacts": [{"kind": "manifest"}],
            "policy_checks": policy,
            "motion_policy": policy,
        }
        payload = {
            "success": True,
            "status": "completed",
            "created_at": (created_at or datetime.now()).isoformat(timespec="seconds"),
            "fixture_count": 1,
            "moving_fixture_count": 1,
            "snapshot_count": 1,
            "translated_snapshot_count": 1,
            "failed_snapshots": [],
            "artifact_failures": [],
            "expansion_errors": [],
            "fixtures": [
                {
                    "fixture_id": "fixture_dynamic",
                    "has_motion": True,
                    "snapshots": [snapshot],
                }
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        write_report(path, payload)

    def _write_dynamic_body_packaging_manifest(self, output_dir: Path) -> Path:
        report = run_hfss_generated_runner_matrix(
            output_dir=output_dir,
            report_path=output_dir.parent / "dynamic_body_matrix_report.yaml",
            live_history_path=output_dir.parent / "dynamic_body_matrix_live_history.yaml",
            case_ids=["dynamic_body_packaging_mesh_refinement"],
            run_generated_preflight=False,
            clean_output=False,
            check_processes=False,
        )
        self.assertTrue(report["success"], report)
        self.assertEqual(report["case_count"], 1)
        case = report["cases"][0]
        self.assertEqual(case["id"], "dynamic_body_packaging_mesh_refinement")
        manifest_path = Path(case["manifest_path"])
        self.assertTrue(manifest_path.is_file())
        manifest = read_yaml(manifest_path)
        self.assertEqual(manifest.get("mesh_policy_recommendations"), [])
        mesh_refinements = {
            item.get("target_node"): item.get("maximum_length_expr")
            for item in manifest.get("mesh_refinements", [])
        }
        self.assertEqual(mesh_refinements["node_body_torso"], "1mm")
        self.assertEqual(mesh_refinements["node_box_front"], "1mm")
        self.assertEqual(mesh_refinements["node_box_back"], "1mm")
        self.assertEqual(mesh_refinements["node_bag_front"], "0.1mm")
        self.assertEqual(mesh_refinements["node_bag_back"], "0.1mm")
        return manifest_path

    def test_enforces_gate_for_explicit_dynamic_live_launch(self) -> None:
        gate_report = {
            "ready": False,
            "success": False,
            "status": "live_preflight_blocked",
            "message": "blocked",
            "blockers": [{"reason": "license_feature_unavailable", "message": "No license."}],
        }

        with mock.patch.object(self.app_module, "_run_dynamic_scene_live_gate_report", return_value=gate_report):
            result = self.app_module._enforce_dynamic_scene_live_gate(
                "run_simulation",
                {"dynamic_scene": "true", "allow_launch": "true"},
                lambda _message: None,
            )

        self.assertIsNotNone(result)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "dynamic_scene_live_gate_blocked")
        self.assertEqual(result["blockers"], ["license_feature_unavailable"])
        self.assertFalse(result["gate_report"]["ready"])

    def test_plain_dynamic_scene_live_command_sets_gate_params(self) -> None:
        with mock.patch.object(self.app_module, "_start_action_job", return_value="job-dynamic") as start_job:
            job_id = self.app_module._try_start_native_command_job(
                "simulate a dynamic scene with moving fruit in a plastic bag --allow-launch in HFSS"
            )

        self.assertEqual(job_id, "job-dynamic")
        action, params = start_job.call_args.args
        self.assertEqual(action, "run_simulation")
        self.assertEqual(params["dynamic_scene"], "true")
        self.assertEqual(params["dynamic_scene_live"], "true")
        self.assertEqual(params["requires_dynamic_scene_gate"], "true")
        self.assertEqual(params["motion_snapshot_gate"], "true")
        self.assertEqual(params["requires_mesh_policy_gate"], "true")
        self.assertEqual(params["allow_launch"], "true")
        self.assertEqual(params["live_solve"], "true")
        self.assertIn("moving fruit", params["description"])

    def test_dynamic_scene_live_command_parses_mesh_policy_review_controls(self) -> None:
        with mock.patch.object(self.app_module, "_start_action_job", return_value="job-dynamic") as start_job:
            job_id = self.app_module._try_start_native_command_job(
                (
                    "simulate a dynamic scene with moving fruit in a plastic bag --allow-launch in HFSS "
                    "--mesh-manifest \"C:\\tmp\\hfss_manifest.yaml\" "
                    "--allow-mesh-policy-warnings "
                    "--mesh-policy-review-note \"reviewed bag film and body tissue mesh\""
                )
            )

        self.assertEqual(job_id, "job-dynamic")
        _action, params = start_job.call_args.args
        self.assertEqual(params["mesh_manifest_path"], "C:\\tmp\\hfss_manifest.yaml")
        self.assertEqual(params["allow_mesh_policy_warnings"], "true")
        self.assertEqual(params["mesh_policy_review_note"], "reviewed bag film and body tissue mesh")
        self.assertEqual(params["requires_mesh_policy_gate"], "true")

    def test_dynamic_scene_live_gate_report_forwards_mesh_policy_controls(self) -> None:
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {"checked": True, "ready": True, "recommendation_count": 0},
        }

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "mesh_manifest_path": "C:\\tmp\\hfss_manifest.yaml",
                    "requires_mesh_policy_gate": "true",
                    "allow_mesh_policy_warnings": "true",
                    "mesh_policy_review_note": "reviewed recommendations",
                },
                lambda _message: None,
            )

        self.assertTrue(report["ready"])
        kwargs = run_gate.call_args.kwargs
        self.assertEqual(str(kwargs["mesh_manifest_path"]), "C:\\tmp\\hfss_manifest.yaml")
        self.assertTrue(kwargs["require_mesh_policy_manifest"])
        self.assertTrue(kwargs["allow_mesh_policy_warnings"])
        self.assertEqual(kwargs["mesh_policy_review_note"], "reviewed recommendations")

    def test_dynamic_scene_live_gate_report_auto_discovers_manifest_from_output_dir(self) -> None:
        manifest = self._write_hfss_manifest(self.root / "generated_case")
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {"checked": True, "ready": True, "recommendation_count": 0},
        }

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "output_dir": str(manifest.parent),
                    "requires_mesh_policy_gate": "true",
                },
                lambda _message: None,
            )

        kwargs = run_gate.call_args.kwargs
        self.assertEqual(Path(kwargs["mesh_manifest_path"]), manifest.resolve())
        self.assertTrue(kwargs["require_mesh_policy_manifest"])
        self.assertTrue(report["mesh_manifest_resolution"]["auto_discovered"])
        self.assertIn("request_params", report["mesh_manifest_resolution"]["source"])

    def test_design_iteration_status_surfaces_generated_dynamic_body_gate_readiness(self) -> None:
        manifest = self._write_dynamic_body_packaging_manifest(self.root / "generated_dynamic_body_case")
        motion_report = self.root / "motion_snapshot_batch.json"
        self._write_motion_report(motion_report)
        logs: list[str] = []

        diagnostics = {
            "installed_versions": {"2026.1": "C:\\Program Files\\AnsysEM\\v261"},
            "current_version": "2026.1",
            "latest_version": "2026.1",
        }
        selected = {
            "requested_version": "",
            "candidate_versions": [],
            "version": "2026.1",
            "install_path": "C:\\Program Files\\AnsysEM\\v261",
            "matched": True,
            "ansysedt_executable": "C:\\Program Files\\AnsysEM\\v261\\Win64\\ansysedt.exe",
        }
        probe = {
            "completed": True,
            "feature": "electronics_desktop",
            "available_count": 2,
        }

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.generated_smoke._aedt_installation_diagnostics",
            return_value=diagnostics,
        ), mock.patch(
            "validation.hfss_dynamic_scene_gate.generated_smoke._select_aedt_installation",
            return_value=selected,
        ), mock.patch(
            "validation.hfss_dynamic_scene_gate.generated_smoke._license_feature_probe",
            return_value=probe,
        ), mock.patch(
            "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
            return_value=[],
        ):
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "output_dir": str(manifest.parent),
                    "motion_report_path": str(motion_report),
                    "requires_mesh_policy_gate": "true",
                },
                logs.append,
            )

        state = self.app_module._design_iteration_state_payload()
        gate = state["dynamic_scene_live_gate"]

        self.assertTrue(report["ready"], report)
        self.assertEqual(report["status"], "live_preflight_ready")
        self.assertEqual([item.get("reason") for item in report["blockers"]], [])
        self.assertTrue(gate["available"])
        self.assertTrue(gate["ready"])
        self.assertTrue(gate["motion_ready"])
        self.assertTrue(gate["process_ready"])
        self.assertTrue(gate["license_ready"])
        self.assertTrue(gate["mesh_policy_checked"])
        self.assertTrue(gate["mesh_policy_ready"])
        self.assertTrue(gate["mesh_policy_required"])
        self.assertEqual(gate["mesh_policy_recommendation_count"], 0)
        self.assertEqual(gate["mesh_policy_recommendations"], [])
        self.assertEqual(gate["blocker_reasons"], [])
        self.assertEqual(Path(gate["mesh_manifest_path"]), manifest.resolve())
        self.assertEqual(gate["mesh_manifest_source"], "request_params:$.output_dir")
        self.assertTrue(gate["mesh_manifest_auto_discovered"])
        self.assertTrue(
            any("Dynamic-scene HFSS live gate ready: motion, process, license, and mesh-policy checks passed." in line for line in logs)
        )

    def test_dynamic_scene_live_gate_report_prefers_explicit_manifest_over_auto_discovery(self) -> None:
        auto_manifest = self._write_hfss_manifest(self.root / "auto_case")
        explicit_manifest = self._write_hfss_manifest(self.root / "explicit_case")
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {"checked": True, "ready": True, "recommendation_count": 0},
        }

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "output_dir": str(auto_manifest.parent),
                    "mesh_manifest_path": str(explicit_manifest),
                    "requires_mesh_policy_gate": "true",
                },
                lambda _message: None,
            )

        kwargs = run_gate.call_args.kwargs
        self.assertEqual(Path(kwargs["mesh_manifest_path"]), explicit_manifest)
        self.assertFalse(report["mesh_manifest_resolution"]["auto_discovered"])
        self.assertEqual(report["mesh_manifest_resolution"]["source"], "explicit_param")

    def test_records_hfss_artifact_state_from_adapter_artifact_payload(self) -> None:
        manifest = self._write_hfss_manifest(self.root / "state_case")
        simir = manifest.parent / "simir_input.json"
        simir.write_text("{}\n", encoding="utf-8")

        result = self.app_module._record_hfss_artifact_state(
            {
                "translation": {
                    "success": True,
                    "artifacts": [
                        {"kind": "simir_input", "path": str(simir)},
                        {"kind": "manifest", "path": str(manifest)},
                    ],
                }
            },
            source="test_translation",
        )
        state = self.app_module._hfss_artifact_state_payload()

        self.assertTrue(result["updated"])
        self.assertEqual(Path(state["last_hfss_manifest_path"]), manifest.resolve())
        self.assertEqual(Path(state["last_simir_artifact_path"]), simir.resolve())
        self.assertTrue(state["last_hfss_manifest_exists"])
        self.assertTrue(state["last_simir_artifact_exists"])
        self.assertIn("test_translation", state["last_hfss_manifest_source"])

    def test_records_hfss_artifact_state_persists_and_restores(self) -> None:
        manifest = self._write_hfss_manifest(self.root / "durable_state_case")
        simir = manifest.parent / "simir_input.json"
        simir.write_text("{}\n", encoding="utf-8")

        result = self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(manifest), "simir_artifact_path": str(simir)},
            source="test_durable_state",
        )

        self.assertTrue(result["updated"])
        self.assertTrue(result["persistence"]["success"])
        self.assertTrue(self.app_module.HFSS_ARTIFACT_STATE_FILE.is_file())

        persisted = read_yaml(self.app_module.HFSS_ARTIFACT_STATE_FILE)
        self.assertEqual(persisted["schema_version"], 2)
        self.assertEqual(Path(persisted["last_hfss_manifest_path"]), manifest.resolve())
        self.assertEqual(Path(persisted["last_simir_artifact_path"]), simir.resolve())

        with self.app_module.STATE_LOCK:
            for key in self.app_module._HFSS_ARTIFACT_STATE_KEYS:
                self.app_module.STATE[key] = ""

        restored = self.app_module._restore_hfss_artifact_state()
        state = self.app_module._hfss_artifact_state_payload()

        self.assertTrue(restored["success"])
        self.assertTrue(restored["restored"])
        self.assertEqual(Path(state["last_hfss_manifest_path"]), manifest.resolve())
        self.assertEqual(Path(state["last_simir_artifact_path"]), simir.resolve())
        self.assertTrue(state["last_hfss_manifest_exists"])
        self.assertTrue(state["last_simir_artifact_exists"])
        self.assertTrue(state["state_file_exists"])

    def test_hfss_artifact_state_includes_mesh_policy_recommendations_from_manifest(self) -> None:
        recommendations = [
            {
                "target_node": "node_body_torso",
                "assignment_name": "moving_torso_phantom",
                "status": "missing_local_refinement",
                "reason_codes": ["material_slot_thickness"],
                "recommended_max_cell_size_expr": "1mm",
            },
            {
                "target_node": "node_bag_front",
                "assignment_name": "plastic_bag_front",
                "status": "explicit_refinement_coarser_than_policy",
                "reason_codes": ["thin_geometry"],
                "recommended_max_cell_size_expr": "0.1mm",
                "existing_max_cell_size_expr": "1mm",
            },
        ]
        manifest = self._write_hfss_manifest(
            self.root / "mesh_review_state_case",
            mesh_policy_recommendations=recommendations,
        )
        self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(manifest)},
            source="test_mesh_policy_summary",
        )

        state = self.app_module._hfss_artifact_state_payload()
        mesh_policy = state["mesh_policy"]

        self.assertTrue(mesh_policy["available"])
        self.assertTrue(mesh_policy["checked"])
        self.assertFalse(mesh_policy["ready"])
        self.assertEqual(mesh_policy["recommendation_count"], 2)
        self.assertEqual(mesh_policy["status_counts"]["missing_local_refinement"], 1)
        self.assertEqual(mesh_policy["reason_counts"]["thin_geometry"], 1)
        self.assertEqual(mesh_policy["recommendations"][0]["target_node"], "node_body_torso")
        self.assertEqual(mesh_policy["recommendations"][1]["existing_max_cell_size_expr"], "1mm")

    def test_clear_hfss_artifact_state_retains_clear_tombstone_and_clears_memory(self) -> None:
        manifest = self._write_hfss_manifest(self.root / "clear_state_case")
        simir = manifest.parent / "simir_input.json"
        simir.write_text("{}\n", encoding="utf-8")
        self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(manifest), "simir_artifact_path": str(simir)},
            source="test_clear_state",
        )

        self.assertTrue(self.app_module.HFSS_ARTIFACT_STATE_FILE.is_file())

        result = self.app_module._clear_hfss_artifact_state()
        state = self.app_module._hfss_artifact_state_payload()
        restored = self.app_module._restore_hfss_artifact_state()

        self.assertTrue(result["success"])
        self.assertTrue(result["cleared"])
        self.assertTrue(result["state_file_existed"])
        self.assertTrue(self.app_module.HFSS_ARTIFACT_STATE_FILE.exists())
        self.assertEqual(state["last_hfss_manifest_path"], "")
        self.assertEqual(state["last_simir_artifact_path"], "")
        self.assertFalse(state["last_hfss_manifest_exists"])
        self.assertFalse(state["last_simir_artifact_exists"])
        self.assertTrue(state["state_file_exists"])
        self.assertTrue(restored["success"])
        self.assertEqual(restored["reason"], "state_cleared")
        self.assertEqual(self.app_module._current_hfss_artifact_state_candidates(), [])

    def test_hfss_artifact_state_api_exposes_and_clears_state(self) -> None:
        manifest = self._write_hfss_manifest(self.root / "clear_api_state_case")
        self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(manifest)},
            source="test_clear_api",
        )

        with self.app_module.app.test_client() as client:
            state_response = client.get("/api/hfss-artifacts/state")
            state_payload = _yaml_body(state_response)
            clear_response = client.post("/api/hfss-artifacts/clear")
            clear_payload = _yaml_body(clear_response)

        self.assertEqual(state_response.status_code, 200)
        self.assertTrue(state_payload["success"])
        self.assertEqual(Path(state_payload["hfss_artifacts"]["last_hfss_manifest_path"]), manifest.resolve())
        self.assertEqual(clear_response.status_code, 200)
        self.assertTrue(clear_payload["success"])
        self.assertTrue(clear_payload["cleared"])
        self.assertEqual(clear_payload["hfss_artifacts"]["last_hfss_manifest_path"], "")
        self.assertTrue(clear_payload["hfss_artifacts"]["state_file_exists"])
        tombstone = self.app_module._read_owned_artifact_record(
            self.app_module.HFSS_ARTIFACT_STATE_FILE, "hfss_selection"
        )
        self.assertTrue(tombstone["cleared"])
        self.assertTrue(all(tombstone[key] == "" for key in self.app_module._HFSS_ARTIFACT_STATE_KEYS))

    def test_hfss_artifact_review_note_scaffold_requires_edit(self) -> None:
        recommendations = [
            {
                "target_node": "node_body_torso",
                "assignment_name": "moving_torso_phantom",
                "status": "missing_local_refinement",
                "reason_codes": ["material_slot_thickness"],
                "recommended_max_cell_size_expr": "1mm",
            }
        ]
        manifest = self._write_hfss_manifest(
            self.root / "review_scaffold_state_case",
            mesh_policy_recommendations=recommendations,
        )
        self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(manifest)},
            source="test_review_scaffold",
        )

        with self.app_module.app.test_client() as client:
            response = client.get("/api/hfss-artifacts/review-note-scaffold")
            payload = _yaml_body(response)

        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["success"])
        self.assertTrue(payload["available"])
        self.assertTrue(payload["requires_edit"])
        self.assertEqual(payload["recommendation_count"], 1)
        self.assertIn("node_body_torso", payload["scaffold"])
        self.assertIn("EDIT BEFORE USE", payload["scaffold"])
        self.assertTrue(self.app_module._mesh_policy_review_note_is_unedited_scaffold(payload["scaffold"], manifest))
        self.assertTrue(self.app_module._mesh_policy_review_note_has_placeholder(payload["scaffold"]))
        edited = (
            payload["scaffold"]
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: keep blocked until refinements are applied.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: lab owner.")
        )
        self.assertFalse(self.app_module._mesh_policy_review_note_is_unedited_scaffold(edited, manifest))
        self.assertFalse(self.app_module._mesh_policy_review_note_has_placeholder(edited))

    def test_dynamic_scene_live_gate_blocks_unedited_review_note_scaffold(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "unedited_review_scaffold_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "mesh_manifest_path": str(manifest),
                    "requires_mesh_policy_gate": "true",
                    "allow_mesh_policy_warnings": "true",
                    "mesh_policy_review_note": scaffold,
                },
                lambda _message: None,
            )

        kwargs = run_gate.call_args.kwargs
        self.assertFalse(kwargs["allow_mesh_policy_warnings"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["success"])
        self.assertIn(
            "hfss_mesh_policy_review_note_unedited",
            [item.get("reason") for item in report["blockers"]],
        )
        self.assertTrue(report["mesh_policy_gate"]["review_note_scaffold_unedited"])

    def test_dynamic_scene_live_gate_persists_edited_review_note_audit(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "edited_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "assignment_name": "moving_torso_phantom",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: inspected torso mesh and accepts temporary warning for offline blocked gate test.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "mesh_manifest_path": str(manifest),
                    "requires_mesh_policy_gate": "true",
                    "allow_mesh_policy_warnings": "true",
                    "mesh_policy_review_note": edited_note,
                },
                lambda _message: None,
        )

        kwargs = run_gate.call_args.kwargs
        self.assertFalse(kwargs["allow_mesh_policy_warnings"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["success"])
        self.assertEqual(
            report["mesh_policy_review_audit_reference"]["reason"],
            "hfss_mesh_policy_review_audit_reference_required",
        )
        self.assertIn(
            "hfss_mesh_policy_review_audit_reference_required",
            [item.get("reason") for item in report["blockers"]],
        )
        audit = report["mesh_policy_review_audit"]
        self.assertTrue(audit["success"])
        audit_path = Path(audit["path"])
        latest_path = self.app_module.HFSS_MESH_POLICY_REVIEW_DIR / "latest.yaml"
        self.assertTrue(audit_path.is_file())
        self.assertTrue(latest_path.is_file())

        audit_payload = read_yaml(audit_path)
        latest_payload = read_yaml(latest_path)
        state = self.app_module._hfss_artifact_state_payload()

        self.assertEqual(audit_payload["manifest_path"], str(manifest.resolve()))
        self.assertEqual(audit_payload["review_note"], edited_note)
        self.assertEqual(audit_payload["recommendation_count"], 1)
        self.assertEqual(audit_payload["gate_report_path"], str(self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE))
        self.assertEqual(audit_payload["gate_status"], "live_preflight_blocked")
        self.assertEqual(latest_payload["review_id"], audit_payload["review_id"])
        self.assertTrue(state["latest_mesh_policy_review_audit"]["available"])
        self.assertEqual(state["latest_mesh_policy_review_audit"]["review_id"], audit_payload["review_id"])

    def test_dynamic_scene_live_gate_allows_reviewed_mesh_with_matching_latest_audit(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "matching_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "assignment_name": "moving_torso_phantom",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: inspected torso mesh and accepts temporary warning for matching audit test.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }
        seed_audit = self.app_module._persist_hfss_mesh_policy_review_audit(
            manifest_path=manifest,
            review_note=edited_note,
            mesh_policy=self.app_module._hfss_manifest_mesh_policy_payload(str(manifest)),
            gate_report=gate_report,
            gate_report_path=self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE,
        )
        self.assertTrue(seed_audit["success"])

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "mesh_manifest_path": str(manifest),
                    "requires_mesh_policy_gate": "true",
                    "allow_mesh_policy_warnings": "true",
                    "mesh_policy_review_note": edited_note,
                    "mesh_policy_review_audit_id": seed_audit["review_id"],
                    "mesh_policy_review_manifest_sha256": seed_audit["manifest_sha256"],
                },
                lambda _message: None,
            )

        kwargs = run_gate.call_args.kwargs
        self.assertTrue(kwargs["allow_mesh_policy_warnings"])
        self.assertTrue(report["ready"])
        self.assertTrue(report["success"])
        self.assertTrue(report["mesh_policy_review_audit_reference"]["success"])
        self.assertEqual(report["mesh_policy_review_audit_reference"]["review_id"], seed_audit["review_id"])
        self.assertEqual(report["mesh_policy_review_audit_reference"]["manifest_sha256"], seed_audit["manifest_sha256"])
        self.assertTrue(report["mesh_policy_review_audit_reference"]["audit_record_verified"])
        self.assertEqual(
            report["mesh_policy_review_audit_reference"]["audit_file_sha256"],
            seed_audit["audit_file_sha256"],
        )

    def test_dynamic_scene_live_gate_allows_reviewed_mesh_with_hmac_attestation(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "hmac_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "assignment_name": "moving_torso_phantom",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a signed live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: signed audit test accepts temporary mesh warning.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }

        with mock.patch.dict(
            os.environ,
            {
                self.app_module.HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV: "unit-test-review-secret",
                self.app_module.HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ID_ENV: "unit-test-key",
            },
        ):
            seed_audit = self.app_module._persist_hfss_mesh_policy_review_audit(
                manifest_path=manifest,
                review_note=edited_note,
                mesh_policy=self.app_module._hfss_manifest_mesh_policy_payload(str(manifest)),
                gate_report=gate_report,
                gate_report_path=self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE,
            )
            self.assertTrue(seed_audit["success"])
            self.assertTrue(seed_audit["attestation_present"])
            self.assertEqual(seed_audit["attestation"]["scheme"], "hmac-sha256")
            self.assertEqual(seed_audit["attestation"]["key_id"], "unit-test-key")

            with mock.patch(
                "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
                return_value=gate_report,
            ) as run_gate:
                report = self.app_module._run_dynamic_scene_live_gate_report(
                    {
                        "mesh_manifest_path": str(manifest),
                        "requires_mesh_policy_gate": "true",
                        "allow_mesh_policy_warnings": "true",
                        "mesh_policy_review_note": edited_note,
                        "mesh_policy_review_audit_id": seed_audit["review_id"],
                        "mesh_policy_review_manifest_sha256": seed_audit["manifest_sha256"],
                    },
                    lambda _message: None,
                )

        kwargs = run_gate.call_args.kwargs
        self.assertTrue(kwargs["allow_mesh_policy_warnings"])
        self.assertTrue(report["ready"])
        self.assertTrue(report["success"])
        self.assertTrue(report["mesh_policy_review_audit_reference"]["audit_attestation_required"])
        self.assertTrue(report["mesh_policy_review_audit_reference"]["audit_attestation_verified"])
        self.assertEqual(report["mesh_policy_review_audit_reference"]["audit_attestation_key_id"], "unit-test-key")

    def test_dynamic_scene_live_gate_blocks_reviewed_mesh_when_hmac_attestation_is_tampered(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "hmac_tampered_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a signed live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: signature tamper test accepts temporary mesh warning.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }

        with mock.patch.dict(
            os.environ,
            {
                self.app_module.HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV: "unit-test-review-secret",
                self.app_module.HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ID_ENV: "unit-test-key",
            },
        ):
            seed_audit = self.app_module._persist_hfss_mesh_policy_review_audit(
                manifest_path=manifest,
                review_note=edited_note,
                mesh_policy=self.app_module._hfss_manifest_mesh_policy_payload(str(manifest)),
                gate_report=gate_report,
                gate_report_path=self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE,
            )
            self.assertTrue(seed_audit["success"])

            audit_path = Path(seed_audit["path"])
            audit_payload = read_yaml(audit_path)
            audit_payload["attestation"]["signature"] = "0" * 64
            audit_path.write_text(dump_yaml(audit_payload), encoding="utf-8")
            latest_path = self.app_module.HFSS_MESH_POLICY_REVIEW_DIR / "latest.yaml"
            latest_payload = read_yaml(latest_path)
            latest_payload["audit_file_sha256"] = self.app_module._sha256_file(audit_path)
            latest_path.write_text(dump_yaml(latest_payload), encoding="utf-8")

            with mock.patch(
                "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
                return_value=gate_report,
            ) as run_gate:
                report = self.app_module._run_dynamic_scene_live_gate_report(
                    {
                        "mesh_manifest_path": str(manifest),
                        "requires_mesh_policy_gate": "true",
                        "allow_mesh_policy_warnings": "true",
                        "mesh_policy_review_note": edited_note,
                        "mesh_policy_review_audit_id": seed_audit["review_id"],
                        "mesh_policy_review_manifest_sha256": seed_audit["manifest_sha256"],
                    },
                    lambda _message: None,
                )

        kwargs = run_gate.call_args.kwargs
        self.assertFalse(kwargs["allow_mesh_policy_warnings"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["success"])
        self.assertEqual(
            report["mesh_policy_review_audit_reference"]["reason"],
            "hfss_mesh_policy_review_attestation_mismatch",
        )
        self.assertIn(
            "hfss_mesh_policy_review_attestation_mismatch",
            [item.get("reason") for item in report["blockers"]],
        )

    def test_dynamic_scene_live_gate_blocks_unsigned_review_audit_when_hmac_is_required(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "hmac_required_unsigned_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a strict live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: strict signature mode should reject unsigned records.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }
        seed_audit = self.app_module._persist_hfss_mesh_policy_review_audit(
            manifest_path=manifest,
            review_note=edited_note,
            mesh_policy=self.app_module._hfss_manifest_mesh_policy_payload(str(manifest)),
            gate_report=gate_report,
            gate_report_path=self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE,
        )
        self.assertTrue(seed_audit["success"])
        self.assertFalse(seed_audit["attestation_present"])

        with mock.patch.dict(
            os.environ,
            {self.app_module.HFSS_MESH_POLICY_REVIEW_REQUIRE_HMAC_ENV: "true"},
        ):
            with mock.patch(
                "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
                return_value=gate_report,
            ) as run_gate:
                report = self.app_module._run_dynamic_scene_live_gate_report(
                    {
                        "mesh_manifest_path": str(manifest),
                        "requires_mesh_policy_gate": "true",
                        "allow_mesh_policy_warnings": "true",
                        "mesh_policy_review_note": edited_note,
                        "mesh_policy_review_audit_id": seed_audit["review_id"],
                        "mesh_policy_review_manifest_sha256": seed_audit["manifest_sha256"],
                    },
                    lambda _message: None,
                )

        kwargs = run_gate.call_args.kwargs
        self.assertFalse(kwargs["allow_mesh_policy_warnings"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["success"])
        self.assertEqual(
            report["mesh_policy_review_audit_reference"]["reason"],
            "hfss_mesh_policy_review_attestation_key_missing",
        )

    def test_dynamic_scene_live_gate_blocks_reviewed_mesh_when_latest_audit_manifest_hash_mismatches(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "mismatched_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: inspected original manifest before it changed.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }
        seed_audit = self.app_module._persist_hfss_mesh_policy_review_audit(
            manifest_path=manifest,
            review_note=edited_note,
            mesh_policy=self.app_module._hfss_manifest_mesh_policy_payload(str(manifest)),
            gate_report=gate_report,
            gate_report_path=self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE,
        )
        self.assertTrue(seed_audit["success"])
        manifest.write_text(
            dump_yaml(
                {
                    "mesh_policy_recommendations": [
                        {
                            "target_node": "node_body_torso",
                            "status": "missing_local_refinement",
                            "reason_codes": ["material_slot_thickness"],
                            "recommended_max_cell_size_expr": "1mm",
                        },
                        {
                            "target_node": "node_bag_front",
                            "status": "missing_local_refinement",
                            "reason_codes": ["thin_geometry"],
                            "recommended_max_cell_size_expr": "0.1mm",
                        },
                    ]
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "mesh_manifest_path": str(manifest),
                    "requires_mesh_policy_gate": "true",
                    "allow_mesh_policy_warnings": "true",
                    "mesh_policy_review_note": edited_note,
                    "mesh_policy_review_audit_id": seed_audit["review_id"],
                },
                lambda _message: None,
            )

        kwargs = run_gate.call_args.kwargs
        self.assertFalse(kwargs["allow_mesh_policy_warnings"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["success"])
        self.assertEqual(
            report["mesh_policy_review_audit_reference"]["reason"],
            "hfss_mesh_policy_review_audit_manifest_mismatch",
        )
        self.assertIn(
            "hfss_mesh_policy_review_audit_manifest_mismatch",
            [item.get("reason") for item in report["blockers"]],
        )

    def test_dynamic_scene_live_gate_blocks_reviewed_mesh_when_audit_record_is_tampered(self) -> None:
        manifest = self._write_hfss_manifest(
            self.root / "tampered_review_audit_case",
            mesh_policy_recommendations=[
                {
                    "target_node": "node_body_torso",
                    "status": "missing_local_refinement",
                    "reason_codes": ["material_slot_thickness"],
                    "recommended_max_cell_size_expr": "1mm",
                }
            ],
        )
        scaffold = self.app_module._hfss_mesh_policy_review_note_scaffold(manifest)["scaffold"]
        edited_note = (
            scaffold
            .replace(
                "EDIT BEFORE USE: HFSS mesh-policy recommendations require human review before allowing a live launch override.",
                "Reviewed HFSS mesh-policy recommendations before considering a live launch override.",
            )
            .replace(
                "Reviewer decision: EDIT THIS LINE with inspected mesh rationale or planned refinements before enabling reviewed mesh.",
                "Reviewer decision: inspected original audit before tamper test.",
            )
            .replace("Reviewer identity: EDIT THIS LINE.", "Reviewer identity: automated unit test.")
        )
        gate_report = {
            "ready": True,
            "success": True,
            "status": "live_preflight_ready",
            "blockers": [],
            "mesh_policy_gate": {
                "checked": True,
                "ready": True,
                "recommendation_count": 1,
                "recommendations": [{"target_node": "node_body_torso"}],
            },
        }
        seed_audit = self.app_module._persist_hfss_mesh_policy_review_audit(
            manifest_path=manifest,
            review_note=edited_note,
            mesh_policy=self.app_module._hfss_manifest_mesh_policy_payload(str(manifest)),
            gate_report=gate_report,
            gate_report_path=self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE,
        )
        self.assertTrue(seed_audit["success"])
        audit_path = Path(seed_audit["path"])
        audit_payload = read_yaml(audit_path)
        audit_payload["gate_status"] = "tampered_after_review"
        audit_path.write_text(dump_yaml(audit_payload), encoding="utf-8")

        with mock.patch(
            "validation.hfss_dynamic_scene_gate.run_hfss_dynamic_scene_live_gate",
            return_value=gate_report,
        ) as run_gate:
            report = self.app_module._run_dynamic_scene_live_gate_report(
                {
                    "mesh_manifest_path": str(manifest),
                    "requires_mesh_policy_gate": "true",
                    "allow_mesh_policy_warnings": "true",
                    "mesh_policy_review_note": edited_note,
                    "mesh_policy_review_audit_id": seed_audit["review_id"],
                    "mesh_policy_review_manifest_sha256": seed_audit["manifest_sha256"],
                },
                lambda _message: None,
            )

        kwargs = run_gate.call_args.kwargs
        self.assertFalse(kwargs["allow_mesh_policy_warnings"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["success"])
        self.assertEqual(
            report["mesh_policy_review_audit_reference"]["reason"],
            "hfss_mesh_policy_review_audit_file_sha256_mismatch",
        )
        self.assertIn(
            "hfss_mesh_policy_review_audit_file_sha256_mismatch",
            [item.get("reason") for item in report["blockers"]],
        )

    def test_dynamic_scene_resolver_prefers_recorded_state_before_output_dir_discovery(self) -> None:
        state_manifest = self._write_hfss_manifest(self.root / "state_case")
        output_manifest = self._write_hfss_manifest(self.root / "output_case")
        self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(state_manifest)},
            source="state_fixture",
        )

        resolved = self.app_module._resolve_dynamic_scene_mesh_manifest(
            {"output_dir": str(output_manifest.parent)}
        )

        self.assertEqual(Path(resolved["path"]), state_manifest.resolve())
        self.assertEqual(resolved["source"], "state_fixture:$.manifest_path")
        self.assertTrue(resolved["auto_discovered"])

    def test_web_command_dynamic_scene_gate_blocker_reaches_job_transcript(self) -> None:
        self._clear_jobs()
        gate_report = {
            "ready": False,
            "success": False,
            "status": "live_preflight_blocked",
            "message": "Dynamic-scene HFSS live solve gate blocked launch before AEDT was started.",
            "blockers": [
                {
                    "reason": "license_feature_unavailable",
                    "message": "PyAEDT reported zero available electronics_desktop license features.",
                    "available_count": 0,
                }
            ],
        }

        def gate_side_effect(_params: dict, log: object, _phase: object = None) -> dict:
            log("Dynamic-scene HFSS live gate blocked launch: license_feature_unavailable")
            return gate_report

        with self.app_module.app.test_client() as client:
            with mock.patch.object(self.app_module, "_run_dynamic_scene_live_gate_report", side_effect=gate_side_effect):
                with mock.patch.object(self.app_module, "get_engine") as get_engine:
                    unsafe_response = client.post(
                        "/api/command",
                        data=yaml_io.dumps({
                            "command": (
                                "simulate a dynamic scene with a human body, fruit, and a plastic bag "
                                "--allow-launch in HFSS"
                            )
                        }), content_type="application/yaml",
                    )
                    unsafe_payload = _yaml_body(unsafe_response)
                    self.assertEqual(unsafe_response.status_code, 409)
                    self.assertFalse(unsafe_payload["success"])
                    self.assertNotIn("job_id", unsafe_payload)
                    self.assertIn("one atomic model-solve-report transaction", unsafe_payload["error"])

                    response = client.post(
                        "/api/command",
                        data=yaml_io.dumps({"command": "dynamic scene gate"}), content_type="application/yaml",
                    )
                    payload = _yaml_body(response)
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(payload["success"])
                    self.assertEqual(payload["status"], "queued")
                    final = self._wait_for_job(client, payload["job_id"])
                    get_engine.assert_not_called()

        self.assertEqual(final["status"], "success")
        self.assertFalse(final["result"]["ready"])
        joined_logs = "\n".join(final["logs"])
        self.assertIn("Action requested: HFSS Dynamic Scene Gate", joined_logs)
        self.assertIn("Dynamic-scene HFSS live gate blocked launch: license_feature_unavailable", joined_logs)


    def test_3d_template_renders_structured_simir_schema_diagnostics(self) -> None:
        templates = [
            ("3d.html", (HERE / "templates" / "3d.html").read_text(encoding="utf-8")),
        ]

        for template_name, template in templates:
            with self.subTest(template=template_name):
                self.assertIn("function renderCompatibilityDiagnostics(data)", template)
                self.assertIn("schema_diagnostics", template)
                self.assertIn("repair_candidates", template)
                self.assertIn("recommended_action", template)
                self.assertIn("Material frequency mismatch", template)
                self.assertIn("requested_start_hz", template)
                self.assertIn("repair.candidates", template)
                self.assertIn("Candidate materials", template)
                self.assertIn("function renderSolverRepairCandidates", template)
                self.assertIn("Solver repair candidate", template)
                self.assertIn("solver-repair-preview", template)
                self.assertIn("solver-repair-btn", template)
                self.assertIn("candidate_sheet_node", template)
                self.assertIn("formatSolverRepairPolicy", template)
                self.assertIn("solverRepairCandidatesByToken", template)
                self.assertIn("function applySolverRepair", template)
                self.assertIn("function canApplySolverRepair", template)
                self.assertIn("/api/simir/apply-terminal-repair", template)
                self.assertIn("data-solver-repair-token", template)
                self.assertIn("Apply validated repair", template)
                # The repair card now says in plain words whether the fix is automatic; the long
                # "Validated apply:" / "Unsupported preview:" process sentences are gone.
                self.assertIn("Can be fixed automatically", template)
                self.assertIn("Needs manual fix", template)
                self.assertNotIn("Validated apply:", template)
                self.assertNotIn("Unsupported preview:", template)
                self.assertNotIn("no solver execution or artifact translation", template)
                self.assertIn("currentSimirDocument", template)
                self.assertIn("repairDiagnosticsByToken", template)
                self.assertIn("function applyMaterialRepair", template)
                self.assertIn("/api/simir/apply-material-repair", template)
                self.assertIn("material-repair-btn", template)
                self.assertIn("data-repair-token", template)
                self.assertIn("SimIR compatibility is valid after repair.", template)
                self.assertIn("function renderRepairAudit(data)", template)
                self.assertIn("repair_audit", template)
                self.assertIn("material_slot_path", template)
                self.assertIn("selected_material", template)
                self.assertIn("waveform_updates", template)
                self.assertIn("Added sheets", template)
                self.assertIn("Repair Audit", template)
                self.assertIn("activeRepairedSimirDocument", template)
                self.assertIn("activeAcceptedRepairArtifact", template)
                self.assertIn("pendingRepairDecision", template)
                self.assertIn("repairDecisionsByToken", template)
                self.assertIn("function renderRepairDecisionControls", template)
                self.assertIn("function applyRepairDecision", template)
                self.assertIn("function persistAcceptedRepair", template)
                self.assertIn("/api/simir/accept-repair", template)
                self.assertIn("function hasPendingRepairDecision", template)
                self.assertIn("data-repair-action", template)
                self.assertIn("data-repair-decision", template)
                self.assertIn("Accept repair", template)
                self.assertIn("Undo repair", template)
                self.assertIn("accepted_repair", template)
                self.assertIn("accepted`);", template)
                self.assertNotIn("artifact.audit_id", template)
                self.assertIn("pending_acceptance", template)
                self.assertIn("renderCompatibilityDiagnostics(data);", template)

    def test_does_not_gate_static_hfss_run(self) -> None:
        with mock.patch.object(self.app_module, "_run_dynamic_scene_live_gate_report") as gate:
            result = self.app_module._enforce_dynamic_scene_live_gate(
                "run_simulation",
                {"allow_launch": "true"},
                lambda _message: None,
            )

        self.assertIsNone(result)
        gate.assert_not_called()

    def test_gate_check_action_is_successful_even_when_launch_is_blocked(self) -> None:
        gate_report = {
            "ready": False,
            "success": False,
            "status": "live_preflight_blocked",
            "message": "Dynamic-scene HFSS live solve gate blocked launch before AEDT was started.",
            "blockers": [{"reason": "license_feature_unavailable"}],
        }

        with mock.patch.object(self.app_module, "_run_dynamic_scene_live_gate_report", return_value=gate_report):
            result = self.app_module._run_dynamic_scene_live_gate_check_job({}, lambda _message: None)

        self.assertTrue(result["success"])
        self.assertFalse(result["ready"])
        self.assertEqual(result["status"], "live_preflight_blocked")

    def test_design_iteration_state_includes_latest_dynamic_gate_report(self) -> None:
        recorded_manifest = self._write_hfss_manifest(self.root / "design_state_artifact_case")
        self.app_module._record_hfss_artifact_state(
            {"manifest_path": str(recorded_manifest)},
            source="design_state_test",
        )
        write_report(self.app_module.DYNAMIC_SCENE_LIVE_GATE_REPORT_FILE, {
                    "ready": False,
                    "success": False,
                    "status": "live_preflight_blocked",
                    "created_at": "2026-06-19T11:27:00",
                    "message": "blocked",
                    "blockers": [{"reason": "license_feature_unavailable", "message": "No license."}],
                    "motion_snapshot_gate": {
                        "ready": True,
                        "snapshot_count": 3,
                        "translated_snapshot_count": 3,
                        "policy_checked_snapshot_count": 3,
                        "strict_relation_check_count": 54,
                    },
                    "process_gate": {"ready": True, "process_count": 0},
                    "license_gate": {"ready": False, "available_count": 0},
                    "mesh_policy_gate": {
                        "checked": True,
                        "ready": False,
                        "required": True,
                        "manifest_path": "C:\\tmp\\hfss_manifest.yaml",
                        "recommendation_count": 1,
                        "review_note_present": False,
                        "recommendations": [
                            {
                                "target_node": "node_body_tissue",
                                "reason_codes": ["material_slot_thickness"],
                                "recommended_max_cell_size_expr": "1mm",
                            }
                        ],
                    },
                    "mesh_manifest_resolution": {
                        "source": "request_params:$.output_dir",
                        "auto_discovered": True,
                    },
                })
        retry_finished_at = datetime.now().isoformat(timespec="seconds")
        retry_started_at = (datetime.now() - timedelta(seconds=1)).isoformat(timespec="seconds")
        write_report(self.app_module.STACKUP_TERMINAL_RETRY_REPORT_FILE, {
                    "success": True,
                    "status": "deferred_license_unavailable",
                    "started_at": retry_started_at,
                    "finished_at": retry_finished_at,
                    "allow_launch": True,
                    "preflight_only": False,
                    "ready": False,
                    "live_attempted": False,
                    "live_success": False,
                    "execution": {"attempted": False},
                    "output_dir": "C:\\tmp\\hfss_stackup_terminal_smoke",
                    "stackup_report_path": "C:\\tmp\\hfss_stackup_terminal_smoke_latest.json",
                    "history_path": "C:\\tmp\\hfss_stackup_terminal_smoke_history.json",
                    "stackup_terminal_smoke": {
                        "status": "live_preflight_blocked",
                        "reason": "license_feature_unavailable",
                        "execution": {"attempted": False},
                    },
                    "license_gate": {
                        "checked": True,
                        "ready": False,
                        "feature": "electronics_desktop",
                        "available_count": 0,
                        "reason": "license_feature_unavailable",
                    },
                    "retry_decision": {
                        "decided_at": retry_finished_at,
                        "live_requested": True,
                        "live_attempted": False,
                        "live_success": False,
                        "preflight_only": False,
                        "license_checked": True,
                        "license_ready": False,
                        "license_available_count": 0,
                        "license_reason": "license_feature_unavailable",
                        "stackup_status": "live_preflight_blocked",
                        "stackup_reason": "license_feature_unavailable",
                        "stackup_execution_attempted": False,
                        "decision": "defer_before_launch",
                        "reason": "license_feature_unavailable",
                        "message": "Stackup3D Terminal live retry was not launched because license readiness was not green.",
                    },
                    "reason": "license_feature_unavailable",
                    "message": "Stackup3D Terminal live retry was deferred.",
                })
        write_report(self.app_module.GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE, {
                    "success": True,
                    "status": "deferred_license_unavailable",
                    "created_at": retry_started_at,
                    "finished_at": retry_finished_at,
                    "case_id": "lumped_port_touchstone",
                    "allow_launch": False,
                    "preflight_only": True,
                    "ready": False,
                    "live_attempted": False,
                    "live_success": False,
                    "execution": {"attempted": False},
                    "output_dir": "C:\\tmp\\hfss_generated_runner_matrix_retry",
                    "live_history_path": "C:\\tmp\\hfss_generated_runner_matrix_live_history.json",
                    "matrix_preflight": {"status": "preflight_ready"},
                    "case_preflight": {"id": "lumped_port_touchstone", "status": "preflight_ready"},
                    "license_gate": {
                        "checked": True,
                        "ready": False,
                        "feature": "electronics_desktop",
                        "available_count": 0,
                        "reason": "license_feature_unavailable",
                    },
                    "retry_decision": {
                        "decided_at": retry_finished_at,
                        "case_id": "lumped_port_touchstone",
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
                    "reason": "license_feature_unavailable",
                    "message": "Generated-runner matrix live retry was deferred.",
                })

        state = self.app_module._design_iteration_state_payload()
        gate = state["dynamic_scene_live_gate"]

        self.assertTrue(gate["available"])
        self.assertFalse(gate["ready"])
        self.assertEqual(gate["blocker_reasons"], ["license_feature_unavailable"])
        self.assertTrue(gate["motion_ready"])
        self.assertTrue(gate["process_ready"])
        self.assertFalse(gate["license_ready"])
        self.assertEqual(gate["strict_relation_check_count"], 54)
        self.assertTrue(gate["mesh_policy_checked"])
        self.assertFalse(gate["mesh_policy_ready"])
        self.assertTrue(gate["mesh_policy_required"])
        self.assertEqual(gate["mesh_policy_recommendation_count"], 1)
        self.assertEqual(gate["mesh_policy_recommendations"][0]["target_node"], "node_body_tissue")
        self.assertEqual(gate["mesh_manifest_source"], "request_params:$.output_dir")
        self.assertTrue(gate["mesh_manifest_auto_discovered"])
        artifacts = state["hfss_artifacts"]
        self.assertEqual(Path(artifacts["last_hfss_manifest_path"]), recorded_manifest.resolve())
        self.assertEqual(artifacts["last_hfss_manifest_source"], "design_state_test:$.manifest_path")
        self.assertTrue(artifacts["last_hfss_manifest_exists"])
        self.assertTrue(artifacts["state_file_exists"])
        self.assertIsInstance(state["hfss_auto_loss_script_contract"], dict)
        self.assertIsInstance(state["hfss_compact_summary_validation"], dict)
        retry = state["stackup_terminal_retry"]
        self.assertTrue(retry["available"])
        self.assertEqual(retry["status"], "deferred_license_unavailable")
        self.assertEqual(retry["decision"], "defer_before_launch")
        self.assertEqual(retry["reason"], "license_feature_unavailable")
        self.assertFalse(retry["ready"])
        self.assertTrue(retry["success"])
        self.assertTrue(retry["license_checked"])
        self.assertFalse(retry["license_ready"])
        self.assertEqual(retry["license_available_count"], 0)
        self.assertFalse(retry["live_attempted"])
        self.assertFalse(retry["execution_attempted"])
        self.assertEqual(retry["stackup_status"], "live_preflight_blocked")
        self.assertEqual(retry["report_updated_at"], retry_finished_at)
        self.assertEqual(retry["report_timestamp_source"], "finished_at")
        self.assertIsInstance(retry["report_age_seconds"], int)
        self.assertLessEqual(retry["report_age_seconds"], 5)
        self.assertEqual(retry["report_stale_after_seconds"], 3600)
        self.assertFalse(retry["report_is_stale"])
        self.assertEqual(retry["report_freshness_status"], "fresh")
        self.assertIn("stale after 3600 seconds", retry["report_freshness_message"])
        matrix_retry = state["generated_runner_matrix_retry"]
        self.assertTrue(matrix_retry["available"])
        self.assertEqual(matrix_retry["status"], "deferred_license_unavailable")
        self.assertTrue(matrix_retry["deferred"])
        self.assertTrue(matrix_retry["success"])
        self.assertEqual(matrix_retry["case_id"], "lumped_port_touchstone")
        self.assertEqual(matrix_retry["decision"], "not_ready_for_supervised_launch")
        self.assertEqual(matrix_retry["reason"], "license_feature_unavailable")
        self.assertEqual(matrix_retry["license_available_count"], 0)
        self.assertFalse(matrix_retry["live_attempted"])
        self.assertFalse(matrix_retry["execution_attempted"])
        self.assertEqual(matrix_retry["matrix_status"], "preflight_ready")
        self.assertEqual(matrix_retry["case_status"], "preflight_ready")
        self.assertEqual(state["hfss_generated_runner_matrix_retry"]["case_id"], "lumped_port_touchstone")

    def test_stackup_terminal_retry_payload_marks_stale_report(self) -> None:
        stale_finished_at = (datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds")
        os.environ[self.app_module.STACKUP_TERMINAL_RETRY_STALE_AFTER_SECONDS_ENV] = "60"
        write_report(self.app_module.STACKUP_TERMINAL_RETRY_REPORT_FILE, {
                    "success": "true",
                    "status": "deferred_license_unavailable",
                    "finished_at": stale_finished_at,
                    "ready": "false",
                    "live_attempted": "false",
                    "execution": {"attempted": "false"},
                    "license_gate": {
                        "checked": "true",
                        "ready": "false",
                        "feature": "electronics_desktop",
                        "available_count": 0,
                        "reason": "license_feature_unavailable",
                    },
                    "retry_decision": {
                        "decision": "defer_before_launch",
                        "reason": "license_feature_unavailable",
                        "live_attempted": "false",
                        "license_checked": "true",
                        "license_ready": "false",
                        "license_available_count": 0,
                    },
                })

        retry = self.app_module._stackup_terminal_retry_status_payload()

        self.assertTrue(retry["available"])
        self.assertEqual(retry["report_timestamp_source"], "finished_at")
        self.assertGreater(retry["report_age_seconds"], 60)
        self.assertEqual(retry["report_stale_after_seconds"], 60)
        self.assertTrue(retry["report_is_stale"])
        self.assertEqual(retry["report_freshness_status"], "stale")
        self.assertTrue(retry["success"])
        self.assertFalse(retry["ready"])
        self.assertFalse(retry["live_attempted"])
        self.assertFalse(retry["execution_attempted"])

    def test_stackup_terminal_retry_payload_surfaces_build_plan(self) -> None:
        build_plan = {
            "schema_version": 1,
            "solution_type": "Terminal",
            "frequency_expr": "5.8GHz",
            "layers": [
                {"kind": "ground", "name": "MetaClaw_Ground"},
                {"kind": "dielectric", "name": "MetaClaw_Dielectric"},
                {"kind": "signal", "name": "MetaClaw_Signal"},
            ],
            "patch": {"name": "MetaClaw_Stackup_Terminal_Patch"},
            "port": {"name": "MetaClaw_Stackup_Terminal_Port"},
        }
        write_report(self.app_module.STACKUP_TERMINAL_RETRY_REPORT_FILE, {
                    "success": True,
                    "status": "ready_for_live_retry",
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                    "ready": True,
                    "stackup_build_plan": build_plan,
                    "stackup_build_plan_validation": {
                        "success": True,
                        "errors": [],
                        "warnings": [],
                    },
                    "license_gate": {
                        "checked": True,
                        "ready": True,
                        "feature": "electronics_desktop",
                        "available_count": 1,
                    },
                    "retry_decision": {
                        "decision": "ready_for_supervised_launch",
                        "reason": "license_ready",
                        "license_checked": True,
                        "license_ready": True,
                        "license_available_count": 1,
                    },
                })

        retry = self.app_module._stackup_terminal_retry_status_payload()

        self.assertTrue(retry["available"])
        self.assertTrue(retry["stackup_build_plan_available"])
        self.assertEqual(retry["stackup_layer_count"], 3)
        self.assertEqual(retry["stackup_patch_name"], "MetaClaw_Stackup_Terminal_Patch")
        self.assertEqual(retry["stackup_port_name"], "MetaClaw_Stackup_Terminal_Port")
        self.assertEqual(retry["stackup_frequency_expr"], "5.8GHz")
        self.assertEqual(retry["stackup_solution_type"], "Terminal")
        self.assertTrue(retry["stackup_build_plan_validation_success"])
        self.assertEqual(retry["stackup_build_plan_validation_error_count"], 0)
        self.assertEqual(retry["stackup_build_plan_validation_warning_count"], 0)
        self.assertEqual(retry["stackup_build_plan"]["layers"][2]["name"], "MetaClaw_Signal")

    def test_stackup_terminal_retry_refresh_job_runs_no_launch(self) -> None:
        retry_finished_at = datetime.now().isoformat(timespec="seconds")

        def fake_retry(**kwargs: object) -> dict:
            self.assertFalse(kwargs["allow_launch"])
            self.assertTrue(kwargs["preflight_only"])
            self.assertFalse(kwargs["keep_project"])
            report_path = Path(str(kwargs["report_path"]))
            payload = {
                "success": True,
                "status": "ready_for_live_retry",
                "finished_at": retry_finished_at,
                "allow_launch": False,
                "preflight_only": True,
                "ready": True,
                "live_attempted": False,
                "live_success": False,
                "execution": {"attempted": False},
                "output_dir": str(kwargs["output_dir"]),
                "stackup_report_path": str(kwargs["stackup_report_path"]),
                "history_path": str(kwargs["history_path"] or ""),
                "license_gate": {
                    "checked": True,
                    "ready": True,
                    "feature": "electronics_desktop",
                    "available_count": 1,
                },
                "retry_decision": {
                    "decided_at": retry_finished_at,
                    "decision": "ready_for_supervised_launch",
                    "reason": "license_ready",
                    "live_requested": False,
                    "live_attempted": False,
                    "live_success": False,
                    "preflight_only": True,
                    "license_checked": True,
                    "license_ready": True,
                    "license_available_count": 1,
                    "message": "Stackup3D Terminal retry is ready for a supervised live launch.",
                },
                "message": "Stackup3D Terminal no-launch checks are ready for a supervised --allow-launch retry.",
            }
            report_path.parent.mkdir(parents=True, exist_ok=True)
            write_report(report_path, payload)
            return payload

        logs: list[str] = []
        phases: list[tuple[str, str, float]] = []
        with mock.patch(
            "validation.hfss_stackup_terminal_smoke.run_hfss_stackup_terminal_license_gated_retry",
            side_effect=fake_retry,
        ) as run_retry:
            result = self.app_module._run_stackup_terminal_retry_refresh_job(
                {
                    "allow_launch": "true",
                    "output_dir": str(self.root / "stackup_retry_refresh"),
                    "stackup_report_path": str(self.root / "stackup_smoke_latest.json"),
                    "history_path": str(self.root / "stackup_history.json"),
                },
                logs.append,
                lambda phase, detail, progress: phases.append((phase, detail, progress)),
            )

        kwargs = run_retry.call_args.kwargs
        self.assertFalse(kwargs["allow_launch"])
        self.assertTrue(kwargs["preflight_only"])
        self.assertTrue(result["success"])
        self.assertFalse(result["allow_launch"])
        self.assertFalse(result["live_attempted"])
        self.assertFalse(result["execution_attempted"])
        self.assertIn("no-launch", " ".join(logs).lower())
        self.assertTrue(any(phase[0] == "Stackup3D Retry" for phase in phases))
        retry = result["stackup_terminal_retry"]
        self.assertTrue(retry["available"])
        self.assertEqual(retry["decision"], "ready_for_supervised_launch")
        self.assertEqual(retry["license_available_count"], 1)
        self.assertEqual(retry["report_freshness_status"], "fresh")

    def test_generated_runner_matrix_retry_payload_marks_stale_report(self) -> None:
        stale_finished_at = (datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds")
        os.environ[self.app_module.GENERATED_RUNNER_MATRIX_RETRY_STALE_AFTER_SECONDS_ENV] = "60"
        write_report(self.app_module.GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE, {
                    "success": "true",
                    "status": "deferred_license_unavailable",
                    "finished_at": stale_finished_at,
                    "case_id": "lumped_port_touchstone",
                    "ready": "false",
                    "live_attempted": "false",
                    "execution": {"attempted": "false"},
                    "matrix_preflight": {"status": "preflight_ready"},
                    "case_preflight": {"status": "preflight_ready"},
                    "license_gate": {
                        "checked": "true",
                        "ready": "false",
                        "feature": "electronics_desktop",
                        "available_count": 0,
                        "reason": "license_feature_unavailable",
                    },
                    "retry_decision": {
                        "case_id": "lumped_port_touchstone",
                        "decision": "not_ready_for_supervised_launch",
                        "reason": "license_feature_unavailable",
                        "live_attempted": "false",
                        "license_checked": "true",
                        "license_ready": "false",
                        "license_available_count": 0,
                        "matrix_status": "preflight_ready",
                        "case_status": "preflight_ready",
                    },
                })

        retry = self.app_module._generated_runner_matrix_retry_status_payload()

        self.assertTrue(retry["available"])
        self.assertEqual(retry["report_timestamp_source"], "finished_at")
        self.assertGreater(retry["report_age_seconds"], 60)
        self.assertEqual(retry["report_stale_after_seconds"], 60)
        self.assertTrue(retry["report_is_stale"])
        self.assertEqual(retry["report_freshness_status"], "stale")
        self.assertTrue(retry["success"])
        self.assertTrue(retry["deferred"])
        self.assertFalse(retry["ready"])
        self.assertFalse(retry["live_attempted"])
        self.assertFalse(retry["execution_attempted"])
        self.assertEqual(retry["matrix_status"], "preflight_ready")
        self.assertEqual(retry["case_status"], "preflight_ready")

    def test_generated_runner_matrix_retry_refresh_job_runs_no_launch(self) -> None:
        retry_finished_at = datetime.now().isoformat(timespec="seconds")

        def fake_retry(**kwargs: object) -> dict:
            self.assertFalse(kwargs["allow_launch"])
            self.assertTrue(kwargs["preflight_only"])
            self.assertFalse(kwargs["keep_project"])
            report_path = Path(str(kwargs["report_path"]))
            payload = {
                "success": True,
                "status": "ready_for_live_retry",
                "finished_at": retry_finished_at,
                "case_id": kwargs["case_id"],
                "allow_launch": False,
                "preflight_only": True,
                "ready": True,
                "live_attempted": False,
                "live_success": False,
                "execution": {"attempted": False},
                "output_dir": str(kwargs["output_dir"]),
                "live_history_path": str(kwargs["live_history_path"] or ""),
                "matrix_preflight": {"status": "preflight_ready"},
                "case_preflight": {"id": kwargs["case_id"], "status": "preflight_ready"},
                "license_gate": {
                    "checked": True,
                    "ready": True,
                    "feature": "electronics_desktop",
                    "available_count": 1,
                },
                "retry_decision": {
                    "decided_at": retry_finished_at,
                    "case_id": kwargs["case_id"],
                    "decision": "ready_for_supervised_launch",
                    "reason": "license_ready",
                    "live_requested": False,
                    "live_attempted": False,
                    "live_success": False,
                    "preflight_only": True,
                    "license_checked": True,
                    "license_ready": True,
                    "license_available_count": 1,
                    "matrix_status": "preflight_ready",
                    "case_status": "preflight_ready",
                    "message": "Generated-runner matrix retry is ready for a supervised live launch.",
                },
                "message": "Generated-runner matrix no-launch checks are ready for a supervised --allow-launch retry.",
            }
            report_path.parent.mkdir(parents=True, exist_ok=True)
            write_report(report_path, payload)
            return payload

        logs: list[str] = []
        phases: list[tuple[str, str, float]] = []
        with mock.patch(
            "validation.hfss_generated_runner_matrix.run_hfss_generated_runner_matrix_license_gated_retry",
            side_effect=fake_retry,
        ) as run_retry:
            result = self.app_module._run_generated_runner_matrix_retry_refresh_job(
                {
                    "allow_launch": "true",
                    "output_dir": str(self.root / "matrix_retry_refresh"),
                    "retry_report_path": str(self.root / "matrix_retry_latest.json"),
                    "live_history_path": str(self.root / "matrix_live_history.json"),
                    "retry_case": "lumped_port_touchstone",
                },
                logs.append,
                lambda phase, detail, progress: phases.append((phase, detail, progress)),
            )

        kwargs = run_retry.call_args.kwargs
        self.assertFalse(kwargs["allow_launch"])
        self.assertTrue(kwargs["preflight_only"])
        self.assertTrue(result["success"])
        self.assertFalse(result["allow_launch"])
        self.assertFalse(result["live_attempted"])
        self.assertFalse(result["execution_attempted"])
        self.assertIn("no-launch", " ".join(logs).lower())
        self.assertTrue(any(phase[0] == "Matrix Retry" for phase in phases))
        retry = result["generated_runner_matrix_retry"]
        self.assertTrue(retry["available"])
        self.assertEqual(retry["decision"], "ready_for_supervised_launch")
        self.assertEqual(retry["case_id"], "lumped_port_touchstone")
        self.assertEqual(retry["license_available_count"], 1)
        self.assertEqual(retry["matrix_status"], "preflight_ready")
        self.assertEqual(retry["case_status"], "preflight_ready")
        self.assertEqual(retry["report_freshness_status"], "fresh")

    def test_design_iteration_job_refreshes_hfss_summary_by_default(self) -> None:
        import design_iteration_loop

        logs: list[str] = []
        phases: list[tuple[str, str, float]] = []
        with mock.patch.object(
            design_iteration_loop,
            "run_design_iteration_loop",
            return_value={
                "success": True,
                "message": "Design iteration complete.",
                "hfss_compact_summary_verification": {"attempted": True, "success": True},
            },
        ) as run_loop:
            result = self.app_module._run_design_iteration_loop_job(
                {"objective": "Refresh validation before UI consumption.", "max_iterations": "2"},
                logs.append,
                lambda phase, detail, progress: phases.append((phase, detail, progress)),
            )

        self.assertTrue(result["success"])
        self.assertEqual(run_loop.call_args.args[0], "Refresh validation before UI consumption.")
        self.assertEqual(run_loop.call_args.kwargs["max_iterations"], 2)
        self.assertTrue(run_loop.call_args.kwargs["verify_hfss_summary"])
        self.assertTrue(phases or logs or result)

    def test_design_iteration_job_allows_explicit_hfss_summary_refresh_opt_out(self) -> None:
        import design_iteration_loop

        with mock.patch.object(
            design_iteration_loop,
            "run_design_iteration_loop",
            return_value={"success": True, "message": "Design iteration complete."},
        ) as run_loop:
            result = self.app_module._run_design_iteration_loop_job(
                {
                    "objective": "Diagnostic loop without summary refresh.",
                    "max_iterations": "1",
                    "no_hfss_summary_verification": "true",
                },
                lambda _message: None,
            )

        self.assertTrue(result["success"])
        self.assertFalse(run_loop.call_args.kwargs["verify_hfss_summary"])



if __name__ == "__main__":
    unittest.main()
