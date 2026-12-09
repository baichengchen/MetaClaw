from __future__ import annotations

import hashlib
import json
from metaclaw_core import yaml_io
import sys
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from metaclaw_core.yaml_io import loads as load_yaml, read_yaml
from simulation.validation.report_storage import read_report, canonical_report_path
from unittest import mock


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validation.hfss_dynamic_scene_gate import run_hfss_dynamic_scene_live_gate
from validation.hfss_generated_runner_matrix import run_hfss_generated_runner_matrix


class HfssDynamicSceneGateTests(unittest.TestCase):
    def test_gate_ready_requires_green_motion_policy_license_and_empty_processes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    report_path=root / "gate.json",
                )

            self.assertTrue(report["ready"], report)
            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "live_preflight_ready")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["motion_snapshot_gate"]["policy_checked_snapshot_count"], 1)
            self.assertEqual(report["motion_snapshot_gate"]["strict_relation_check_count"], 18)
            self.assertEqual(report["license_gate"]["available_count"], 2)
            self.assertFalse(report["mesh_policy_gate"]["checked"])
            self.assertEqual(report["blockers"], [])

    def test_gate_blocks_stale_motion_snapshot_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report, created_at=datetime.now() - timedelta(days=2))

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    report_path=root / "gate.json",
                    max_report_age_seconds=60,
                )

            self.assertFalse(report["ready"])
            self.assertIn("motion_snapshot_batch_report_stale", self._reasons(report))
            self.assertFalse(report["execution"]["attempted"])

    def test_gate_blocks_missing_motion_policy_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report, include_policy=False)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    report_path=root / "gate.json",
                )

            self.assertFalse(report["ready"])
            self.assertIn("motion_snapshot_policy_missing", self._reasons(report))

    def test_gate_blocks_existing_hfss_processes_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report)
            existing = [{"ProcessName": "ansysedt.exe", "Id": 1234, "Path": "C:\\AnsysEM\\ansysedt.exe"}]

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=existing,
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    report_path=root / "gate.json",
                )

            self.assertFalse(report["ready"])
            self.assertIn("existing_hfss_processes", self._reasons(report))
            self.assertFalse(report["execution"]["attempted"])

    def test_gate_blocks_zero_electronics_desktop_license(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report)

            with self._patched_license(available_count=0), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    report_path=root / "gate.json",
                )

            self.assertFalse(report["ready"])
            self.assertIn("license_feature_unavailable", self._reasons(report))
            self.assertEqual(report["license_gate"]["available_count"], 0)
            self.assertFalse(report["execution"]["attempted"])

    def test_gate_blocks_unreviewed_mesh_policy_manifest_recommendations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            manifest = root / "hfss_manifest.json"
            self._write_motion_report(motion_report)
            self._write_mesh_manifest(manifest)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    mesh_manifest_path=manifest,
                    report_path=root / "gate.json",
                )

            self.assertFalse(report["ready"])
            self.assertIn("hfss_mesh_policy_recommendations", self._reasons(report))
            self.assertTrue(report["mesh_policy_gate"]["checked"])
            self.assertFalse(report["mesh_policy_gate"]["ready"])
            self.assertEqual(report["mesh_policy_gate"]["recommendation_count"], 1)
            self.assertFalse(report["execution"]["attempted"])

    def test_gate_accepts_dynamic_body_manifest_after_mesh_policy_refinement(self) -> None:
        with self._temporary_workspace("dynamic_body_packaging_gate_") as root:
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report)
            manifest = self._write_dynamic_body_packaging_manifest(root)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    mesh_manifest_path=manifest,
                    require_mesh_policy_manifest=True,
                    report_path=root / "gate.json",
                )

            gate = report["mesh_policy_gate"]

            self.assertTrue(report["ready"], report)
            self.assertFalse(report["execution"]["attempted"])
            self.assertNotIn("hfss_mesh_policy_recommendations", self._reasons(report))
            self.assertTrue(gate["checked"])
            self.assertTrue(gate["required"])
            self.assertTrue(gate["ready"])
            self.assertFalse(gate["review_note_present"])
            self.assertEqual(gate["recommendation_count"], 0)
            self.assertEqual(gate["recommendations"], [])

    def test_gate_requires_review_note_for_mesh_policy_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            manifest = root / "hfss_manifest.json"
            self._write_motion_report(motion_report)
            self._write_mesh_manifest(manifest)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    mesh_manifest_path=manifest,
                    allow_mesh_policy_warnings=True,
                    report_path=root / "gate.json",
                )

            self.assertFalse(report["ready"])
            self.assertIn("mesh_policy_review_note_missing", self._reasons(report))

    def test_gate_accepts_reviewed_mesh_policy_manifest_recommendations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            manifest = root / "hfss_manifest.json"
            report_path = root / "gate.json"
            review_note = "Reviewed body slot and bag film mesh recommendations for this run."
            self._write_motion_report(motion_report)
            self._write_mesh_manifest(manifest)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    mesh_manifest_path=manifest,
                    allow_mesh_policy_warnings=True,
                    mesh_policy_review_note=review_note,
                    report_path=report_path,
                )

            self.assertTrue(report["ready"], report)
            self.assertTrue(report["mesh_policy_gate"]["review_override"]["accepted"])
            self.assertNotIn("mesh_policy_review_note", report)
            note_audit = report["mesh_policy_review_note_audit"]
            self.assertTrue(note_audit["present"])
            self.assertEqual(note_audit["sha256"], hashlib.sha256(review_note.encode("utf-8")).hexdigest())
            self.assertNotIn(review_note, canonical_report_path(report_path).read_text(encoding="utf-8"))
            self.assertEqual(report["blockers"], [])

    def test_finalize_report_sanitizes_legacy_review_note_fields(self) -> None:
        from validation import hfss_dynamic_scene_gate as gate_module

        review_note = "legacy dynamic gate reviewed unresolved mesh policy recommendations"
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "gate.json"
            report = {
                "success": True,
                "mesh_policy_review_note": review_note,
                "mesh_policy_gate": {
                    "review_override": {
                        "review_note": review_note,
                    }
                },
            }

            finalized = gate_module._finalize_report(report, report_path)
            saved_text = canonical_report_path(report_path).read_text(encoding="utf-8")

        self.assertNotIn(review_note, saved_text)
        self.assertEqual(finalized["mesh_policy_review_note"], "<redacted:mesh_policy_review_note>")
        self.assertEqual(
            finalized["mesh_policy_gate"]["review_override"]["review_note"],
            "<redacted:mesh_policy_review_note>",
        )

    def test_gate_blocks_required_missing_mesh_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion_report = root / "motion_snapshot_batch.json"
            self._write_motion_report(motion_report)

            with self._patched_license(available_count=2), mock.patch(
                "validation.hfss_dynamic_scene_gate.generated_smoke._hfss_processes",
                return_value=[],
            ):
                report = run_hfss_dynamic_scene_live_gate(
                    motion_report_path=motion_report,
                    require_mesh_policy_manifest=True,
                    report_path=root / "gate.json",
                )

            self.assertFalse(report["ready"])
            self.assertIn("hfss_mesh_policy_manifest_required", self._reasons(report))
            self.assertFalse(report["mesh_policy_gate"]["checked"])

    @contextmanager
    def _temporary_workspace(self, prefix: str):
        tmp_parent = HERE.parents[1] / "tmp"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=prefix, dir=tmp_parent) as tmp:
            yield Path(tmp)

    def _write_dynamic_body_packaging_manifest(self, root: Path) -> Path:
        report = run_hfss_generated_runner_matrix(
            output_dir=root / "matrix",
            report_path=root / "matrix_report.json",
            live_history_path=root / "matrix_live_history.json",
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
        manifest = yaml_io.loads(manifest_path.read_text(encoding="utf-8"))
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

    def _write_motion_report(self, path: Path, *, created_at: datetime | None = None, include_policy: bool = True) -> None:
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
        }
        if include_policy:
            snapshot["policy_checks"] = policy
            snapshot["motion_policy"] = policy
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
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _write_mesh_manifest(self, path: Path) -> None:
        payload = {
            "mesh_policy_recommendations": [
                {
                    "target_node": "node_body_tissue",
                    "status": "recommend_refinement",
                    "reason_codes": ["material_slot_thickness", "thin_geometry"],
                    "recommended_max_cell_size": {"value": 1.0, "unit": "mm"},
                    "recommended_max_cell_size_expr": "1mm",
                    "existing_max_cell_size": {"value": 5.0, "unit": "mm"},
                    "existing_max_cell_size_expr": "5mm",
                }
            ]
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @contextmanager
    def _patched_license(self, *, available_count: int):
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
            "available_count": available_count,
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
        ):
            yield

    def _reasons(self, report):
        return {item["reason"] for item in report.get("blockers", [])}


if __name__ == "__main__":
    unittest.main()
