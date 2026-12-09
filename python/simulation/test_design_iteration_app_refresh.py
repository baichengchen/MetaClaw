from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from metaclaw_core.yaml_io import loads as load_yaml, read_yaml
from simulation.validation.report_storage import read_report, canonical_report_path


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validation.design_iteration_app_refresh import run_design_iteration_app_refresh
from validation.hfss_generated_runner_matrix import _compact_matrix_summary, validate_compact_matrix_summary


def _write_valid_hfss_summary_artifacts(root: Path) -> None:
    validation_dir = root / ".metaclaw" / "validation"
    validation_dir.mkdir(parents=True)
    report_path = validation_dir / "hfss_generated_runner_matrix_latest.json"
    summary_path = validation_dir / "hfss_generated_runner_matrix_summary_latest.json"
    report = {
        "success": True,
        "status": "preflight_ready",
        "message": "summary artifact validation",
        "created_at": "2026-06-24T02:10:00",
        "report_path": str(report_path),
        "summary_report_path": str(summary_path),
        "live_history_path": str(validation_dir / "hfss_generated_runner_matrix_live_history.json"),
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
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


class DesignIterationAppRefreshTests(unittest.TestCase):
    def test_app_refresh_command_runs_design_loop_and_validates_hfss_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_valid_hfss_summary_artifacts(root)
            report_path = root / ".metaclaw" / "validation" / "design_iteration_app_refresh_latest.json"

            report = run_design_iteration_app_refresh(
                project_root=root,
                report_path=report_path,
                objective="Validate app-backed design-loop refresh.",
                max_iterations=1,
            )

            self.assertTrue(report["success"], report)
            self.assertTrue(canonical_report_path(report_path).is_file())
            saved = read_report(report_path)
            self.assertTrue(saved["success"], saved)
            self.assertTrue(saved["app_params"]["verify_hfss_summary"])
            self.assertTrue(saved["hfss_compact_summary_verification"]["success"])
            self.assertEqual(saved["validation_artifact"]["errors"], [])
            self.assertTrue((root / ".metaclaw" / "runtime" / "design_iteration_state.yaml").is_file())
            self.assertTrue(
                (root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_validation_latest.yaml").is_file()
            )

    def test_app_refresh_command_reports_missing_summary_artifacts_as_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / ".metaclaw" / "validation" / "design_iteration_app_refresh_latest.json"

            report = run_design_iteration_app_refresh(
                project_root=root,
                report_path=report_path,
                objective="Validate failure when summary artifacts are missing.",
                max_iterations=1,
            )

            self.assertFalse(report["success"], report)
            self.assertTrue(canonical_report_path(report_path).is_file())
            self.assertIn("verification_success", report["errors"])
            self.assertIn("validation_artifact_success", report["errors"])
            self.assertTrue(report["hfss_compact_summary_verification"]["attempted"])
            self.assertFalse(report["hfss_compact_summary_verification"]["success"])


if __name__ == "__main__":
    unittest.main()
