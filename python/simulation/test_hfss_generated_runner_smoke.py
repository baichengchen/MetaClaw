from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from validation import hfss_generated_runner_smoke as smoke
from simulation.validation.report_storage import read_report, canonical_report_path
from metaclaw_hfss.runtime import native_protocol as data_protocol
from validation.hfss_generated_runner_smoke import run_hfss_generated_runner_smoke


def _ok_live_preflight() -> dict:
    return {"success": True, "checks": [], "warnings": [], "errors": [], "diagnostics": {}}


def _ok_generated_runner_preflight() -> dict:
    return {
        "attempted": True,
        "success": True,
        "command": [sys.executable, "run_hfss.py", "--preflight"],
        "errors": [],
        "runner_report": {"success": True, "status": "preflight_passed"},
    }


def _reviewed_mesh_policy_kwargs() -> dict:
    return {
        "allow_mesh_policy_warnings": True,
        "mesh_policy_review_note": "unit test reviewed unresolved HFSS mesh policy recommendations",
    }


class _FakeRunnerProcess:
    def __init__(
        self,
        command,
        cwd=None,
        *,
        pid=4321,
        returncode=0,
        stdout_text="runner ok\n",
        stderr_text="",
        create_outputs=True,
        create_project=True,
        leftover_name=None,
    ):
        self.command = list(command)
        self.cwd = cwd
        self.pid = pid
        self.returncode = returncode
        self._stdout_text = stdout_text
        self._stderr_text = stderr_text
        self.killed = False

        output_dir = Path(cwd or Path.cwd())
        if "--project" in self.command:
            project_path = Path(self.command[self.command.index("--project") + 1])
            if create_project:
                project_path.write_text("fake aedt project\n", encoding="utf-8")
                Path(str(project_path) + ".auto").write_text("fake aedt autosave\n", encoding="utf-8")
                project_path.with_suffix(".aedtresults").mkdir(exist_ok=True)
                (output_dir / f"{project_path.stem}.pyaedt").mkdir(exist_ok=True)
            if leftover_name:
                (output_dir / leftover_name).write_text("leftover\n", encoding="utf-8")
        if create_outputs:
            results_dir = output_dir / "hfss_results"
            results_dir.mkdir(exist_ok=True)
            csv_path = results_dir / "MetaClaw_Weighted_Gain.csv"
            csv_path.write_text("Phi,Theta,GainTotal\n0,0,1\n", encoding="utf-8")
            input_path = Path(self.command[self.command.index("--input") + 1])
            project_path = Path(self.command[self.command.index("--project") + 1])
            simir = yaml_io.loads(input_path.read_text(encoding="utf-8"))
            simir_id = simir.get("metadata", {}).get("id", "")
            (results_dir / "hfss_output_manifest.yaml").write_text(
                yaml_io.dumps({
                        "success": True,
                        "status": "completed",
                        "input": str(input_path),
                        "project": str(project_path),
                        "simir_id": simir_id,
                        "setup": "study_patch_frequency",
                        "study_id": "study_patch_frequency",
                        "exported_files": [str(csv_path)],
                    })
                + "\n",
                encoding="utf-8",
            )
            (results_dir / "hfss_run_report.yaml").write_text(
                yaml_io.dumps({
                        "success": True,
                        "status": "completed",
                        "solve": True,
                        "input": str(input_path),
                        "project": str(project_path),
                        "simir_id": simir_id,
                    })
                + "\n",
                encoding="utf-8",
            )

    def communicate(self, timeout=None):
        return self._stdout_text, self._stderr_text

    def kill(self):
        self.killed = True


def _fake_runner_popen(calls, **kwargs):
    def fake_popen(command, cwd=None, text=None, stdout=None, stderr=None):
        calls.append({"command": list(command), "cwd": cwd, "text": text, "stdout": stdout, "stderr": stderr})
        return _FakeRunnerProcess(command, cwd=cwd, **kwargs)

    return fake_popen


class HfssGeneratedRunnerSmokeTests(unittest.TestCase):
    def test_generated_runner_smoke_skip_generates_weighted_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            report_path = Path(tmp) / "report.json"

            report = run_hfss_generated_runner_smoke(
                output_dir=output_dir,
                report_path=report_path,
                allow_launch=False,
                clean_output=False,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "skipped")
            self.assertEqual(report["reason"], "live_hfss_not_enabled")
            self.assertTrue((output_dir / "run_hfss.py").is_file())
            self.assertTrue((output_dir / "simir_input.yaml").is_file())
            self.assertTrue(all(check["success"] for check in report["artifact_checks"]))
            self.assertTrue(all(check["success"] for check in report["weighted_far_field_checks"]))
            self.assertIn("--solve", report["runner_command"])

            manifest = yaml_io.loads((output_dir / "hfss_manifest.yaml").read_text(encoding="utf-8"))
            exports = {item["kind"]: item for item in manifest["output_exports"]}
            self.assertEqual(exports["far_field_csv"]["report_name"], "MetaClaw_Weighted_Gain")
            self.assertEqual(exports["far_field_csv"]["source_group"], "MetaClaw_GeneratedRunner_Weighted_Group")
            self.assertEqual(
                exports["far_field_csv"]["source_group_weights"],
                {
                    "excitation_floquet_top:1": {"magnitude": "1W", "phase": "0deg"},
                    "excitation_floquet_top:2": {"magnitude": "0.25W", "phase": "90deg"},
                },
            )

            saved_report = read_report(report_path)
            self.assertEqual(saved_report["status"], "skipped")

    def test_generated_runner_smoke_live_command_uses_solve_and_cleans_artifacts(self) -> None:
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            report_path = Path(tmp) / "report.json"
            review_note = _reviewed_mesh_policy_kwargs()["mesh_policy_review_note"]
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen",
                side_effect=_fake_runner_popen(calls),
            ):
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=report_path,
                    allow_launch=True,
                    clean_output=False,
                    check_processes=False,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertTrue(report["live_preflight"]["success"])
            self.assertTrue(report["generated_runner_preflight"]["success"])
            self.assertEqual(len(calls), 1)
            self.assertIn("--solve", calls[0]["command"])
            self.assertIn("--project", calls[0]["command"])
            self.assertIn("--allow-mesh-policy-warnings", calls[0]["command"])
            self.assertIn("--mesh-policy-review-note", calls[0]["command"])
            self.assertIn(review_note, calls[0]["command"])
            self.assertIn("--mesh-policy-review-note", report["runner_command"])
            self.assertIn("<redacted:mesh_policy_review_note>", report["runner_command"])
            self.assertNotIn(review_note, report["runner_command"])
            self.assertNotIn("mesh_policy_review_note", report)
            note_audit = report["mesh_policy_review_note_audit"]
            self.assertTrue(note_audit["present"])
            self.assertEqual(note_audit["sha256"], hashlib.sha256(review_note.encode("utf-8")).hexdigest())
            self.assertEqual(note_audit["line_count"], 1)
            self.assertEqual(note_audit["char_count"], len(review_note))
            review_override = report["mesh_policy_launch_gate"]["review_override"]
            self.assertNotIn("review_note", review_override)
            self.assertEqual(review_override["audit_kind"], "hfss_generated_runner_smoke_mesh_policy_review_override")
            self.assertEqual(review_override["review_note_audit"], note_audit)
            saved_report_text = canonical_report_path(report_path).read_text(encoding="utf-8")
            self.assertNotIn(review_note, saved_report_text)
            self.assertEqual(report["execution"]["returncode"], 0)
            self.assertEqual(report["execution"]["runner_pid"], 4321)
            self.assertIn("runner_started_at", report["execution"])
            self.assertIn("runner_finished_at", report["execution"])
            self.assertTrue(report["export_check"]["success"])
            self.assertEqual(report["cleanup"]["project_stem_leftovers"], [])
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.aedt").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.aedt.auto").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.aedtresults").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.pyaedt").exists())

    def test_generated_runner_smoke_failure_still_removes_project_artifacts(self) -> None:
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen",
                side_effect=_fake_runner_popen(
                    calls,
                    returncode=9,
                    stdout_text="",
                    stderr_text="runner failed\n",
                    create_outputs=False,
                ),
            ):
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    check_processes=False,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "runner_failed")
            self.assertIn("runner failed", report["execution"]["stderr_tail"])
            self.assertEqual(report["execution"]["runner_pid"], 4321)
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.aedt").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.aedt.auto").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_generated_runner_smoke.aedtresults").exists())

    def test_execute_generated_runner_records_real_runner_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = smoke._execute_generated_runner(
                [sys.executable, "-c", "print('owned subprocess ok')"],
                Path(tmp),
                timeout_seconds=30,
            )

        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["returncode"], 0)
        self.assertGreater(report["runner_pid"], 0)
        self.assertIn("owned subprocess ok", report["stdout_tail"])
        self.assertIn("runner_started_at", report)
        self.assertIn("runner_finished_at", report)

    def test_new_hfss_processes_treats_same_pid_different_creation_as_new(self) -> None:
        before = [
            {
                "ProcessName": "ansysedt.exe",
                "Id": 9001,
                "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe",
                "CreationDate": "20260618010101.000000-420",
            }
        ]
        after = [
            dict(before[0]),
            {
                "ProcessName": "ansysedt.exe",
                "Id": 9001,
                "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe",
                "CreationDate": "20260618010201.000000-420",
            },
            {
                "ProcessName": "hfss.exe",
                "Id": 9002,
                "Path": "C:\\Program Files\\AnsysEM\\hfss.exe",
                "CreationDate": "20260618010203.000000-420",
            },
        ]

        delta = smoke._new_hfss_processes(before, after)

        self.assertEqual([item["Id"] for item in delta], [9001, 9002])

    def test_project_stem_leftovers_reports_unlisted_same_stem_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            output_dir.mkdir()
            project_path = output_dir / "metaclaw_hfss_generated_runner_smoke.aedt"
            leftover = output_dir / "metaclaw_hfss_generated_runner_smoke.unremoved"
            nested = output_dir / "nested" / "metaclaw_hfss_generated_runner_smoke.extra"
            result_export = output_dir / "hfss_results" / "metaclaw_hfss_generated_runner_smoke_1.s1p"
            nested.parent.mkdir()
            result_export.parent.mkdir()
            leftover.write_text("leftover\n", encoding="utf-8")
            nested.write_text("nested leftover\n", encoding="utf-8")
            result_export.write_text("legitimate solver export\n", encoding="utf-8")
            (output_dir / "unrelated.aedt").write_text("not a match\n", encoding="utf-8")

            leftovers = smoke._project_stem_leftovers(project_path, output_dir)

        self.assertEqual(set(leftovers), {str(leftover), str(nested)})

    def test_generated_runner_smoke_records_process_delta_and_close_result(self) -> None:
        calls = []
        started = [
            {
                "ProcessName": "ansysedt.exe",
                "Id": 9001,
                "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe",
                "CreationDate": "20260618010201.000000-420",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen",
                side_effect=_fake_runner_popen(calls),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                side_effect=[[], started, []],
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._run_close_hfss",
                return_value={"returncode": 0},
            ) as close_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    check_processes=True,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["cleanup"]["runner_pid"], 4321)
            self.assertEqual(report["cleanup"]["processes_started_during_runner"], started)
            self.assertEqual(report["cleanup"]["processes_remaining_after_cleanup"], [])
            self.assertEqual(report["cleanup"]["close_hfss_result"]["returncode"], 0)
            close_mock.assert_called_once()

    def test_generated_runner_smoke_terminates_new_process_delta_after_close(self) -> None:
        calls = []
        started = [
            {
                "ProcessName": "apip-standalone-service.exe",
                "Id": 11828,
                "Path": "C:\\Program Files\\AnsysEM\\v242\\Win64\\apip-standalone-service.exe",
                "CreationDate": "20260618010201.000000-420",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen",
                side_effect=_fake_runner_popen(calls),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                side_effect=[[], started, started, []],
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._run_close_hfss",
                return_value={"returncode": 0},
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._terminate_hfss_processes",
                return_value={"attempted": True, "pids": [11828], "returncode": 0},
            ) as terminate_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    check_processes=True,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["cleanup"]["process_delta_after_close"], started)
            self.assertEqual(report["cleanup"]["processes_remaining_after_cleanup"], [])
            self.assertEqual(report["cleanup"]["process_termination_result"]["pids"], [11828])
            terminate_mock.assert_called_once_with(started)

    def test_generated_runner_smoke_fails_cleanup_when_project_stem_leftover_remains(self) -> None:
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen",
                side_effect=_fake_runner_popen(
                    calls,
                    leftover_name="metaclaw_hfss_generated_runner_smoke.unremoved",
                ),
            ):
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    check_processes=False,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "cleanup_failed")
            self.assertTrue(report["cleanup"]["project_stem_leftovers"])
            self.assertTrue((output_dir / "metaclaw_hfss_generated_runner_smoke.unremoved").is_file())

    def test_generated_runner_smoke_does_not_close_global_hfss_when_existing_processes_are_allowed(self) -> None:
        calls = []
        existing = [
            {
                "ProcessName": "ansysedt.exe",
                "Id": 5001,
                "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe",
                "CreationDate": "20260618010101.000000-420",
            }
        ]
        started = [
            dict(existing[0]),
            {
                "ProcessName": "ansysedt.exe",
                "Id": 5002,
                "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe",
                "CreationDate": "20260618010201.000000-420",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen",
                side_effect=_fake_runner_popen(calls),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                side_effect=[existing, started],
            ), mock.patch("validation.hfss_generated_runner_smoke._run_close_hfss") as close_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    allow_existing_hfss=True,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "cleanup_failed")
            self.assertEqual(report["cleanup"]["processes_started_during_runner"], [started[1]])
            self.assertEqual(report["cleanup"]["processes_remaining_after_cleanup"], [started[1]])
            close_mock.assert_not_called()

    def test_generated_runner_smoke_fails_before_launch_when_live_preflight_fails(self) -> None:
        failed_preflight = {
            "success": False,
            "checks": [],
            "warnings": [],
            "errors": [{"name": "pyaedt_hfss_class_callable", "success": False, "message": "Hfss unavailable"}],
            "diagnostics": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=failed_preflight,
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    check_processes=False,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_failed")
            self.assertEqual(report["reason"], "live_preflight_checks_failed")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["preflight_errors"], failed_preflight["errors"])
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_blocks_launch_when_generated_preflight_fails(self) -> None:
        failed_generated_preflight = {
            "attempted": True,
            "success": False,
            "errors": [{"name": "pyaedt_hfss_importable", "success": False, "message": "PyAEDT unavailable"}],
            "runner_report": {"success": False, "status": "preflight_failed"},
        }

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=failed_generated_preflight,
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    check_processes=False,
                    **_reviewed_mesh_policy_kwargs(),
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "generated_runner_preflight_failed")
            self.assertEqual(report["reason"], "generated_runner_preflight_checks_failed")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["preflight_errors"], failed_generated_preflight["errors"])
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_can_run_generated_preflight_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ) as preflight_mock, mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                return_value=[],
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=False,
                    run_generated_preflight=True,
                    clean_output=False,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "preflight_ready")
            self.assertEqual(report["reason"], "live_hfss_not_enabled_after_generated_preflight")
            self.assertTrue(report["generated_runner_preflight"]["success"])
            self.assertTrue(report["live_launch_readiness"]["checked"])
            self.assertFalse(report["live_launch_readiness"]["ready"])
            self.assertEqual(report["live_launch_readiness"]["blockers"][0]["reason"], "hfss_mesh_policy_recommendations")
            self.assertGreater(report["live_launch_readiness"]["mesh_policy_gate"]["recommendation_count"], 0)
            self.assertEqual(report["cleanup"]["processes_before"], [])
            preflight_command = preflight_mock.call_args.args[0]
            self.assertIn("--preflight", preflight_command)
            self.assertNotIn("--solve", preflight_command)
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_preflight_ready_reports_existing_process_blocker(self) -> None:
        existing = [{"ProcessName": "ansysedt.exe", "Id": 4242, "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe"}]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                return_value=existing,
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=False,
                    run_generated_preflight=True,
                    clean_output=False,
                )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "preflight_ready")
            self.assertFalse(report["live_launch_readiness"]["ready"])
            self.assertEqual(report["live_launch_readiness"]["process_count"], 1)
            self.assertEqual(report["live_launch_readiness"]["blockers"][0]["reason"], "existing_hfss_processes")
            self.assertEqual(report["cleanup"]["processes_before"], existing)
            self.assertFalse(report["execution"]["attempted"])
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_blocks_live_launch_with_unreviewed_mesh_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                return_value=[],
            ), mock.patch(
                "validation.hfss_generated_runner_smoke._live_run_preflight",
                return_value=_ok_live_preflight(),
            ) as live_preflight_mock, mock.patch(
                "validation.hfss_generated_runner_smoke._execute_generated_runner_preflight",
                return_value=_ok_generated_runner_preflight(),
            ) as generated_preflight_mock, mock.patch(
                "validation.hfss_generated_runner_smoke.subprocess.Popen"
            ) as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_blocked")
            self.assertEqual(report["reason"], "hfss_mesh_policy_recommendations")
            self.assertFalse(report["execution"]["attempted"])
            self.assertFalse(report["mesh_policy_launch_gate"]["ready"])
            self.assertGreater(report["mesh_policy_launch_gate"]["recommendation_count"], 0)
            self.assertEqual(report["preflight_errors"][0]["reason"], "hfss_mesh_policy_recommendations")
            live_preflight_mock.assert_not_called()
            generated_preflight_mock.assert_not_called()
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_requires_review_note_for_mesh_policy_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                return_value=[],
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                    allow_mesh_policy_warnings=True,
                    mesh_policy_review_note="",
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_blocked")
            self.assertEqual(report["reason"], "mesh_policy_review_note_missing")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["mesh_policy_launch_gate"]["blockers"][0]["reason"], "mesh_policy_review_note_missing")
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_fail_on_skip_treats_preflight_ready_as_no_live_solve(self) -> None:
        with mock.patch(
            "validation.hfss_generated_runner_smoke.run_hfss_generated_runner_smoke",
            return_value={"success": True, "status": "preflight_ready"},
        ):
            result = smoke.main(["--run-generated-preflight", "--fail-on-skip"])

        self.assertEqual(result, 3)

    def test_execute_generated_runner_preflight_runs_real_script_and_reads_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            output_dir.mkdir()
            script_path = output_dir / "fake_run_hfss.py"
            input_path = output_dir / "simir_input.yaml"
            project_path = output_dir / "smoke.aedt"
            input_path.write_text('{"metadata": {"id": "preflight-test"}}\n', encoding="utf-8")
            stale_report = output_dir / "hfss_results" / "hfss_run_report.yaml"
            stale_report.parent.mkdir()
            stale_report.write_text('{"success": false, "status": "stale"}\n', encoding="utf-8")
            script_path.write_text(
                data_protocol.codec_source() + "\n" + """
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--project", required=True)
parser.add_argument("--preflight", action="store_true")
parser.add_argument("--allow-mesh-policy-warnings", action="store_true")
parser.add_argument("--mesh-policy-review-note", default="")
args = parser.parse_args()

report_path = Path("hfss_results") / "hfss_run_report.yaml"
report_path.parent.mkdir(exist_ok=True)
report_path.write_text(dumps({
    "success": bool(args.preflight),
    "status": "preflight_passed" if args.preflight else "preflight_failed",
    "checks": [{"name": "script_preflight_flag", "success": bool(args.preflight)}],
    "input_path": args.input,
    "project_path": args.project,
}) + "\\n", encoding="utf-8")
print("generated preflight ok")
""".lstrip(),
                encoding="utf-8",
            )

            review_note = "preflight test reviewed unresolved HFSS mesh policy recommendations"
            report = smoke._execute_generated_runner_preflight(
                [
                    sys.executable,
                    str(script_path),
                    "--input",
                    str(input_path),
                    "--project",
                    str(project_path),
                    "--allow-mesh-policy-warnings",
                    "--mesh-policy-review-note",
                    review_note,
                    "--preflight",
                ],
                output_dir,
                timeout_seconds=30,
            )

        self.assertTrue(report["success"])
        self.assertEqual(report["returncode"], 0)
        self.assertTrue(report["report_exists"])
        self.assertTrue(report["removed_stale_report"])
        self.assertIn("generated preflight ok", report["stdout_tail"])
        self.assertEqual(report["runner_report"]["status"], "preflight_passed")
        self.assertIn("--mesh-policy-review-note", report["command"])
        self.assertIn("<redacted:mesh_policy_review_note>", report["command"])
        self.assertNotIn(review_note, report["command"])

    def test_finalize_report_sanitizes_legacy_mesh_policy_review_note_leaks(self) -> None:
        review_note = "legacy report reviewed unresolved HFSS mesh policy recommendations"
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            report = {
                "success": True,
                "mesh_policy_review_note": review_note,
                "runner_command": [
                    "python",
                    "run_hfss.py",
                    "--mesh-policy-review-note",
                    review_note,
                ],
                "nested": {
                    "review_note": review_note,
                    "command": [
                        "python",
                        "run_hfss.py",
                        f"--mesh-policy-review-note={review_note}",
                    ],
                },
            }

            finalized = smoke._finalize_report(report, report_path)
            saved_text = canonical_report_path(report_path).read_text(encoding="utf-8")

        self.assertNotIn(review_note, saved_text)
        self.assertEqual(finalized["mesh_policy_review_note"], "<redacted:mesh_policy_review_note>")
        self.assertEqual(finalized["runner_command"][-1], "<redacted:mesh_policy_review_note>")
        self.assertEqual(finalized["nested"]["review_note"], "<redacted:mesh_policy_review_note>")
        self.assertEqual(
            finalized["nested"]["command"][-1],
            "--mesh-policy-review-note=<redacted:mesh_policy_review_note>",
        )

    def test_live_preflight_validates_import_install_executable_and_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            install_dir = Path(tmp) / "AnsysEM" / "v242" / "Win64"
            install_dir.mkdir(parents=True)
            (install_dir / "ansysedt.exe").write_text("fake exe marker\n", encoding="utf-8")
            output_dir = Path(tmp) / "generated_runner"
            project_path = output_dir / "metaclaw_hfss_generated_runner_smoke.aedt"
            fake_module = types.SimpleNamespace(
                Hfss=object,
                __file__="C:\\fake\\ansys\\aedt\\core\\__init__.py",
                __version__="1.0.1",
            )
            pyaedt_probe = {
                "module": "ansys.aedt.core",
                "find_spec_available": True,
                "module_importable": True,
                "hfss_class_callable": True,
                "origin": fake_module.__file__,
                "version": fake_module.__version__,
                "hfss_class_repr": "<class 'ansys.aedt.core.hfss.Hfss'>",
            }
            license_probe = {
                "completed": True,
                "feature": "electronics_desktop",
                "input_dir": str(install_dir),
                "available_count": 2,
            }

            with mock.patch.object(smoke, "_pyaedt_import_probe", return_value=pyaedt_probe), mock.patch.object(
                smoke,
                "_aedt_installation_diagnostics",
                return_value={
                    "installed_versions": {"2024.2": str(install_dir)},
                    "current_version": "2024.2",
                    "latest_version": "2024.2",
                    "list_installed_ansysem": ["ANSYSEM_ROOT242"],
                },
            ), mock.patch.object(
                smoke,
                "_license_feature_probe",
                return_value=license_probe,
            ), mock.patch.dict(os.environ, {"ANSYSLMD_LICENSE_FILE": "1055@example"}, clear=False):
                preflight = smoke._live_run_preflight(
                    version=None,
                    output_dir=output_dir,
                    project_path=project_path,
                    report_path=Path(tmp) / "report.json",
                )

            self.assertTrue(preflight["success"])
            checks = {check["name"]: check for check in preflight["checks"]}
            self.assertTrue(checks["pyaedt_module_importable"]["success"])
            self.assertTrue(checks["pyaedt_hfss_class_callable"]["success"])
            self.assertTrue(checks["aedt_versions_discovered"]["success"])
            self.assertTrue(checks["default_aedt_version_available"]["success"])
            self.assertTrue(checks["ansysedt_executable_exists"]["success"])
            self.assertTrue(checks["output_dir_writable"]["success"])
            self.assertTrue(checks["report_dir_writable"]["success"])
            self.assertTrue(checks["project_path_inside_output_dir"]["success"])
            self.assertTrue(checks["license_environment_hint_present"]["success"])
            self.assertTrue(checks["license_feature_probe_completed"]["success"])
            self.assertTrue(checks["license_feature_available"]["success"])
            self.assertEqual(list(output_dir.glob(".metaclaw_hfss_preflight_write_test*")), [])

    def test_generated_runner_smoke_blocks_live_launch_with_existing_hfss_processes_by_default(self) -> None:
        existing = [{"ProcessName": "ansysedt", "Id": 4242, "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe"}]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                return_value=existing,
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_blocked")
            self.assertEqual(report["reason"], "existing_hfss_processes")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["cleanup"]["processes_before"], existing)
            self.assertIn("--solve", report["runner_command"])
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_fails_live_launch_when_process_probe_fails(self) -> None:
        probe_failure = [{"error": "process query failed", "returncode": 1}]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "generated_runner"
            with mock.patch(
                "validation.hfss_generated_runner_smoke._hfss_processes",
                return_value=probe_failure,
            ), mock.patch("validation.hfss_generated_runner_smoke.subprocess.Popen") as popen_mock:
                report = run_hfss_generated_runner_smoke(
                    output_dir=output_dir,
                    report_path=Path(tmp) / "report.json",
                    allow_launch=True,
                    clean_output=False,
                )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_failed")
            self.assertEqual(report["reason"], "hfss_process_probe_failed")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["preflight_errors"], probe_failure)
            popen_mock.assert_not_called()

    def test_generated_runner_smoke_resolves_relative_output_dir_for_runner_command(self) -> None:
        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                report = run_hfss_generated_runner_smoke(
                    output_dir=Path("generated_runner"),
                    report_path=Path("report.json"),
                    allow_launch=False,
                    clean_output=False,
                )
            finally:
                os.chdir(previous_cwd)

            self.assertTrue(report["success"])
            self.assertTrue(Path(report["output_dir"]).is_absolute())
            self.assertTrue(Path(report["runner_command"][1]).is_absolute())
            self.assertTrue(Path(report["runner_command"][3]).is_absolute())
            self.assertTrue(Path(report["runner_command"][5]).is_absolute())
            self.assertTrue((Path(tmp) / "generated_runner" / "run_hfss.py").is_file())


if __name__ == "__main__":
    unittest.main()
