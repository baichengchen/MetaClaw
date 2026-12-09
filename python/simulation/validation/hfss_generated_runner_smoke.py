from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
from metaclaw_core import yaml_io
from metaclaw_core.powershell_yaml import FLAT_RECORD_WRITER
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters.hfss_adapter import HfssPyaedtAdapter
from validation.cross_solver import validate_adapter_artifacts
from validation.hfss_output_evidence import capture_runner_sources, validate_generated_runner_outputs


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURE_PATH = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "hfss_generated_runner_smoke"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_generated_runner_smoke_latest.yaml"
DEFAULT_PROJECT_NAME = "metaclaw_hfss_generated_runner_smoke.aedt"
DEFAULT_TIMEOUT_SECONDS = 1800
_REAL_POPEN_TYPE = subprocess.Popen


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _review_note_report_metadata(review_note: str) -> Dict[str, Any]:
    note_text = str(review_note or "").strip()
    return {
        "present": bool(note_text),
        "sha256": hashlib.sha256(note_text.encode("utf-8")).hexdigest() if note_text else "",
        "line_count": len(note_text.splitlines()) if note_text else 0,
        "char_count": len(note_text),
    }


def _redacted_runner_command(command: Sequence[str]) -> List[str]:
    redacted: List[str] = []
    redact_next = False
    for item in command:
        item_text = str(item)
        if redact_next:
            redacted.append("<redacted:mesh_policy_review_note>")
            redact_next = False
            continue
        if item_text.startswith("--mesh-policy-review-note="):
            redacted.append("--mesh-policy-review-note=<redacted:mesh_policy_review_note>")
            continue
        redacted.append(item_text)
        if item_text == "--mesh-policy-review-note":
            redact_next = True
    return redacted


def _sanitize_report_for_persistence(value: Any) -> Any:
    if isinstance(value, Mapping):
        sanitized: Dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text in {"mesh_policy_review_note", "review_note"}:
                sanitized[key_text] = "<redacted:mesh_policy_review_note>" if str(item or "").strip() else ""
            else:
                sanitized[key_text] = _sanitize_report_for_persistence(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        sanitized_items: List[Any] = []
        redact_next = False
        for item in value:
            item_text = str(item)
            if redact_next:
                sanitized_items.append("<redacted:mesh_policy_review_note>")
                redact_next = False
                continue
            if item_text.startswith("--mesh-policy-review-note="):
                sanitized_items.append("--mesh-policy-review-note=<redacted:mesh_policy_review_note>")
                continue
            sanitized_items.append(_sanitize_report_for_persistence(item))
            if item_text == "--mesh-policy-review-note":
                redact_next = True
        return sanitized_items
    return value


def run_hfss_generated_runner_smoke(
    *,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    allow_launch: bool = False,
    run_generated_preflight: bool = False,
    graphical: bool = False,
    version: Optional[str] = None,
    project_name: str = DEFAULT_PROJECT_NAME,
    keep_project: bool = False,
    clean_output: bool = True,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    check_processes: bool = True,
    allow_existing_hfss: bool = False,
    allow_mesh_policy_warnings: bool = False,
    mesh_policy_review_note: str = "",
) -> Dict[str, Any]:
    """Validate the generated HFSS runner for weighted far-field exports.

    The default path translates a real weighted-source-group SimIR through the
    production HFSS adapter and validates generated artifacts without launching
    AEDT. Passing ``run_generated_preflight=True`` executes the generated
    ``run_hfss.py`` with ``--preflight`` as a real subprocess without launching
    AEDT. Passing ``allow_launch=True`` always requires that generated-runner
    preflight to pass before executing ``--solve``, then validates exported
    files and cleans the throwaway HFSS project artifacts.
    """

    fixture_path = Path(fixture_path)
    output_dir = Path(output_dir).resolve()
    project_path = _project_path(output_dir, project_name)
    report: Dict[str, Any] = {
        "success": True,
        "status": "pending",
        "created_at": _now_iso(),
        "fixture_path": str(fixture_path),
        "output_dir": str(output_dir),
        "project_path": str(project_path),
        "allow_launch": bool(allow_launch),
        "run_generated_preflight": bool(run_generated_preflight),
        "graphical": bool(graphical),
        "version": version or "",
        "keep_project": bool(keep_project),
        "clean_output": bool(clean_output),
        "timeout_seconds": int(timeout_seconds),
        "check_processes": bool(check_processes),
        "allow_existing_hfss": bool(allow_existing_hfss),
        "allow_mesh_policy_warnings": bool(allow_mesh_policy_warnings),
        "mesh_policy_review_note_audit": _review_note_report_metadata(mesh_policy_review_note),
        "environment": _environment_summary(),
        "translation": {},
        "artifact_checks": [],
        "weighted_far_field_checks": [],
        "runner_command": [],
        "execution": {"attempted": False},
        "generated_runner_preflight": {"attempted": False},
        "live_launch_readiness": {"checked": False},
        "mesh_policy_launch_gate": {"checked": False},
        "live_preflight": {},
        "cleanup": _empty_cleanup_report(),
    }

    try:
        if clean_output and output_dir.exists():
            _safe_clean_output_dir(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        simir = _weighted_far_field_simir(fixture_path)
        translation = HfssPyaedtAdapter().translate(simir, output_dir)
        report["translation"] = {
            "adapter_id": translation.adapter_id,
            "success": bool(translation.success),
            "losses": [loss.to_dict() for loss in translation.losses],
            "artifacts": [artifact.to_dict() for artifact in translation.artifacts],
        }
        report["artifact_checks"] = validate_adapter_artifacts(
            translation.artifacts,
            adapter_id="hfss_pyaedt",
            load_sionna_scene=False,
        )
        if not translation.success:
            report.update(
                {
                    "success": False,
                    "status": "translation_failed",
                    "message": "HFSS adapter could not translate the weighted far-field smoke SimIR.",
                }
            )
            return _finalize_report(report, report_path)

        script_path = output_dir / "run_hfss.py"
        simir_path = output_dir / "simir_input.yaml"
        manifest_path = output_dir / "hfss_manifest.yaml"
        manifest = _read_json(manifest_path)
        report["manifest_path"] = str(manifest_path)
        report["weighted_far_field_checks"] = _validate_weighted_far_field_generation(manifest, script_path)
        failed_checks = [check for check in report["weighted_far_field_checks"] if not check.get("success")]
        failed_artifacts = [check for check in report["artifact_checks"] if not check.get("success")]
        if failed_checks or failed_artifacts:
            report.update(
                {
                    "success": False,
                    "status": "artifact_validation_failed",
                    "message": "Generated HFSS runner artifacts did not satisfy weighted far-field smoke requirements.",
                }
            )
            return _finalize_report(report, report_path)

        command = _runner_command(
            script_path,
            simir_path,
            project_path,
            graphical=graphical,
            version=version,
            allow_mesh_policy_warnings=allow_mesh_policy_warnings,
            mesh_policy_review_note=mesh_policy_review_note,
        )
        report["runner_command"] = _redacted_runner_command(command)
        if run_generated_preflight and not allow_launch:
            generated_preflight = _execute_generated_runner_preflight(
                _runner_preflight_command(command),
                output_dir,
                timeout_seconds=min(max(1, int(timeout_seconds)), 300),
            )
            report["generated_runner_preflight"] = generated_preflight
            if not generated_preflight.get("success"):
                report.update(
                    {
                        "success": False,
                        "status": "generated_runner_preflight_failed",
                        "reason": "generated_runner_preflight_checks_failed",
                        "message": "Generated HFSS runner --preflight failed before any AEDT launch.",
                        "preflight_errors": generated_preflight.get("errors", []),
                    }
                )
                return _finalize_report(report, report_path)
            readiness = _live_launch_readiness_report(
                check_processes=check_processes,
                allow_existing_hfss=allow_existing_hfss,
                manifest=manifest,
                allow_mesh_policy_warnings=allow_mesh_policy_warnings,
                mesh_policy_review_note=mesh_policy_review_note,
            )
            report["live_launch_readiness"] = readiness
            report["mesh_policy_launch_gate"] = readiness.get("mesh_policy_gate", {"checked": False})
            if readiness.get("checked"):
                report["cleanup"]["processes_before"] = readiness.get("processes", [])
        if not allow_launch:
            live_status = "preflight_ready" if run_generated_preflight else "skipped"
            live_reason = (
                "live_hfss_not_enabled_after_generated_preflight"
                if run_generated_preflight
                else "live_hfss_not_enabled"
            )
            live_message = (
                "Generated HFSS runner artifacts and generated --preflight passed; live AEDT/HFSS launch was not run. "
                "Pass --allow-launch to run AEDT/HFSS with --solve."
                if run_generated_preflight
                else "Generated HFSS runner was validated but not launched. Pass --allow-launch to run AEDT/HFSS with --solve."
            )
            report.update(
                {
                    "success": True,
                    "status": live_status,
                    "reason": live_reason,
                    "message": live_message,
                }
            )
            return _finalize_report(report, report_path)

        before_processes = _hfss_processes() if check_processes else []
        report["cleanup"]["processes_before"] = before_processes
        process_probe_errors = _process_probe_errors(before_processes)
        if check_processes and process_probe_errors:
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_failed",
                    "reason": "hfss_process_probe_failed",
                    "message": (
                        "HFSS/AEDT process inspection failed before live launch, so the generated-runner "
                        "smoke was not started. Fix process inspection or pass --no-process-check only for "
                        "a supervised manual run."
                    ),
                    "preflight_errors": process_probe_errors,
                }
            )
            return _finalize_report(report, report_path)
        if check_processes and before_processes and not allow_existing_hfss:
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_blocked",
                    "reason": "existing_hfss_processes",
                    "message": (
                        "Existing HFSS/AEDT processes were detected before launch, so the generated-runner "
                        "live smoke was not started. Close those sessions first, or pass --allow-existing-hfss "
                        "if you explicitly accept that cleanup may not be able to identify runner-owned processes."
                    ),
                }
            )
            return _finalize_report(report, report_path)

        mesh_policy_gate = _mesh_policy_launch_gate(
            manifest,
            allow_mesh_policy_warnings=allow_mesh_policy_warnings,
            mesh_policy_review_note=mesh_policy_review_note,
        )
        report["mesh_policy_launch_gate"] = mesh_policy_gate
        if not mesh_policy_gate.get("ready", True):
            blockers = list(mesh_policy_gate.get("blockers", []))
            report["live_launch_readiness"] = {
                "checked": bool(check_processes),
                "ready": False,
                "allow_existing_hfss": bool(allow_existing_hfss),
                "processes": before_processes,
                "process_count": len([process for process in before_processes if not _process_probe_errors([process])]),
                "process_probe_errors": [],
                "mesh_policy_gate": mesh_policy_gate,
                "blockers": blockers,
                "message": "Generated-runner live launch is blocked by unresolved HFSS mesh-policy recommendations.",
            }
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_blocked",
                    "reason": blockers[0]["reason"] if blockers else "hfss_mesh_policy_recommendations",
                    "message": "Generated HFSS runner live launch was not started because mesh-policy recommendations require review.",
                    "preflight_errors": blockers,
                }
            )
            return _finalize_report(report, report_path)

        live_preflight = _live_run_preflight(
            version=version,
            output_dir=output_dir,
            project_path=project_path,
            report_path=report_path,
        )
        report["live_preflight"] = live_preflight
        if not live_preflight.get("success"):
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_failed",
                    "reason": "live_preflight_checks_failed",
                    "message": "Generated HFSS runner live preflight failed before AEDT launch.",
                    "preflight_errors": live_preflight.get("errors", []),
                }
            )
            return _finalize_report(report, report_path)

        generated_preflight = _execute_generated_runner_preflight(
            _runner_preflight_command(command),
            output_dir,
            timeout_seconds=min(max(1, int(timeout_seconds)), 300),
        )
        report["generated_runner_preflight"] = generated_preflight
        if not generated_preflight.get("success"):
            report.update(
                {
                    "success": False,
                    "status": "generated_runner_preflight_failed",
                    "reason": "generated_runner_preflight_checks_failed",
                    "message": "Generated HFSS runner --preflight failed before any AEDT launch.",
                    "preflight_errors": generated_preflight.get("errors", []),
                }
            )
            return _finalize_report(report, report_path)

        report["cleanup"]["prelaunch_removed_artifacts"] = (
            [] if keep_project else _safe_remove_project_artifacts(project_path, output_dir)
        )
        report["execution"]["attempted"] = True
        execution = _execute_generated_runner(command, output_dir, timeout_seconds)
        execution["attempted"] = True
        report["execution"] = execution
        if execution.get("status") == "timeout":
            report.update({"success": False, "status": "runner_timeout", "message": execution.get("message", "")})
        elif execution.get("returncode") != 0:
            report.update({"success": False, "status": "runner_failed", "message": execution.get("message", "")})
        else:
            export_check = _validate_hfss_export_manifest(
                output_dir / "hfss_results" / "hfss_output_manifest.yaml",
                simir=simir,
                execution=execution,
                runner_command=command,
                output_dir=output_dir,
            )
            report["export_check"] = export_check
            if not export_check.get("success"):
                report.update(
                    {
                        "success": False,
                        "status": "export_validation_failed",
                        "message": export_check.get("message", "HFSS runner did not produce expected exports."),
                    }
                )
            else:
                report.update(
                    {
                        "success": True,
                        "status": "completed",
                        "message": "Generated HFSS runner solved and exported weighted far-field outputs.",
                    }
                )
    except Exception as exc:
        report.update(
            {
                "success": False,
                "status": "failed",
                "message": str(exc),
                "exception": traceback.format_exc(),
            }
        )
    finally:
        if allow_launch:
            _finish_live_cleanup(report, project_path, output_dir, keep_project=keep_project, check_processes=check_processes)
        _finalize_report(report, report_path)
    return report


def _weighted_far_field_simir(fixture_path: Path) -> Dict[str, Any]:
    simir = copy.deepcopy(_read_json(fixture_path))
    metadata = simir.setdefault("metadata", {})
    if isinstance(metadata, dict):
        metadata["id"] = "fixture_hfss_generated_runner_weighted_far_field"
        intent = metadata.setdefault("intent", {})
        if isinstance(intent, dict):
            intent["summary"] = "Generated-runner smoke fixture for weighted HFSS far-field source groups."

    studies = simir.get("studies")
    if not isinstance(studies, list) or not studies:
        raise ValueError(f"Fixture {fixture_path} has no studies to adapt for HFSS generated-runner smoke.")
    study = studies[0]
    if not isinstance(study, dict):
        raise ValueError(f"Fixture {fixture_path} first study is not an object.")
    outputs = study.get("outputs")
    if not isinstance(outputs, list):
        raise ValueError(f"Fixture {fixture_path} first study has no outputs list.")
    far_field = next((item for item in outputs if isinstance(item, dict) and item.get("kind") == "far_field"), None)
    if far_field is None:
        raise ValueError(f"Fixture {fixture_path} does not contain a far_field output.")
    properties = far_field.setdefault("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("Far-field output properties must be an object.")
    far_field["report_name"] = "MetaClaw_Weighted_Gain"
    properties["report_name"] = "MetaClaw_Weighted_Gain"
    properties["source_group"] = {
        "name": "MetaClaw_GeneratedRunner_Weighted_Group",
        "include_port_post_processing": False,
        "max_available_power": {"value": 2, "unit": "W"},
        "sources": [
            {
                "source": "excitation_floquet_top",
                "mode": 1,
                "magnitude": {"value": 1, "unit": "W"},
                "phase": {"value": 0, "unit": "deg"},
            },
            {
                "source": "excitation_floquet_top",
                "mode": 2,
                "magnitude": "0.25W",
                "phase": "90deg",
            },
        ],
    }
    return simir


def _validate_weighted_far_field_generation(manifest: Mapping[str, Any], script_path: Path) -> List[Dict[str, Any]]:
    checks = []
    exports = manifest.get("output_exports") if isinstance(manifest.get("output_exports"), list) else []
    far_field_exports = [item for item in exports if isinstance(item, Mapping) and item.get("kind") == "far_field_csv"]
    weighted = next(
        (
            item
            for item in far_field_exports
            if item.get("report_name") == "MetaClaw_Weighted_Gain"
        ),
        None,
    )
    checks.append(
        {
            "name": "weighted_far_field_export_present",
            "success": weighted is not None,
            "message": "Weighted far-field export appears in hfss_manifest.yaml."
            if weighted is not None
            else "Weighted far-field export is missing from hfss_manifest.yaml.",
        }
    )
    if weighted is not None:
        weights = weighted.get("source_group_weights") if isinstance(weighted.get("source_group_weights"), Mapping) else {}
        checks.extend(
            [
                {
                    "name": "source_group_created",
                    "success": bool(weighted.get("create_source_group")),
                    "message": "Far-field export requests source-group creation.",
                },
                {
                    "name": "source_group_weights_present",
                    "success": set(weights) >= {"excitation_floquet_top:1", "excitation_floquet_top:2"},
                    "message": "Far-field export includes both Floquet-mode source weights.",
                },
                {
                    "name": "max_available_power_lowered",
                    "success": weighted.get("max_available_power") == "2W",
                    "message": "Far-field export preserves max available power.",
                },
            ]
        )
    script = script_path.read_text(encoding="utf-8") if script_path.is_file() else ""
    for name, needle in (
        ("runner_applies_source_weights", "apply_hfss_source_group_weights"),
        ("runner_calls_edit_sources", "hfss.edit_sources"),
        ("runner_exports_far_field_csv", "export_far_field_csv_outputs"),
        ("runner_releases_desktop", "release_desktop(close_projects=True, close_desktop=True)"),
    ):
        checks.append(
            {
                "name": name,
                "success": needle in script,
                "message": f"Generated runner contains {needle!r}.",
            }
        )
    return checks


def _runner_command(
    script_path: Path,
    simir_path: Path,
    project_path: Path,
    *,
    graphical: bool,
    version: Optional[str],
    allow_mesh_policy_warnings: bool = False,
    mesh_policy_review_note: str = "",
) -> List[str]:
    command = [
        sys.executable,
        str(script_path),
        "--input",
        str(simir_path),
        "--project",
        str(project_path),
        "--solve",
    ]
    if version:
        command.extend(["--version", version])
    if graphical:
        command.append("--graphical")
    if allow_mesh_policy_warnings:
        command.append("--allow-mesh-policy-warnings")
        if mesh_policy_review_note:
            command.extend(["--mesh-policy-review-note", str(mesh_policy_review_note)])
    return command


def _runner_preflight_command(command: Sequence[str]) -> List[str]:
    preflight_command = [str(item) for item in command if str(item) != "--solve"]
    if "--preflight" not in preflight_command:
        preflight_command.append("--preflight")
    return preflight_command


def _execute_generated_runner_preflight(
    command: Sequence[str],
    output_dir: Path,
    timeout_seconds: int,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    run_report_path = output_dir / "hfss_results" / "hfss_run_report.yaml"
    started_at = _now_iso()
    report: Dict[str, Any] = {
        "attempted": True,
        "command": _redacted_runner_command(command),
        "report_path": str(run_report_path),
        "report_exists": False,
        "removed_stale_report": False,
        "started_at": started_at,
        "finished_at": "",
        "returncode": None,
        "stdout_tail": "",
        "stderr_tail": "",
        "success": False,
        "errors": [],
        "runner_report": {},
    }

    try:
        if run_report_path.exists():
            run_report_path.unlink()
            report["removed_stale_report"] = True
        completed = subprocess.run(
            list(command),
            cwd=str(output_dir),
            text=True,
            capture_output=True,
            timeout=max(1, int(timeout_seconds)),
        )
        report.update(
            {
                "finished_at": _now_iso(),
                "returncode": int(completed.returncode),
                "stdout_tail": _tail(completed.stdout),
                "stderr_tail": _tail(completed.stderr),
            }
        )
    except subprocess.TimeoutExpired as exc:
        report.update(
            {
                "finished_at": _now_iso(),
                "timeout": True,
                "timeout_seconds": int(timeout_seconds),
                "stdout_tail": _tail(exc.stdout),
                "stderr_tail": _tail(exc.stderr),
                "message": f"Generated HFSS runner --preflight timed out after {timeout_seconds} seconds.",
                "errors": [
                    {
                        "name": "generated_runner_preflight_timeout",
                        "success": False,
                        "severity": "error",
                        "message": f"Generated HFSS runner --preflight timed out after {timeout_seconds} seconds.",
                    }
                ],
            }
        )
        return report
    except Exception as exc:
        report.update(
            {
                "finished_at": _now_iso(),
                "message": f"Generated HFSS runner --preflight could not be executed: {exc}",
                "errors": [
                    {
                        "name": "generated_runner_preflight_execution_error",
                        "success": False,
                        "severity": "error",
                        "message": str(exc),
                    }
                ],
            }
        )
        return report

    errors: List[Dict[str, Any]] = []
    if report["returncode"] != 0:
        errors.append(
            {
                "name": "generated_runner_preflight_returncode",
                "success": False,
                "severity": "error",
                "returncode": report["returncode"],
                "message": f"Generated HFSS runner --preflight returned {report['returncode']}.",
            }
        )

    report["report_exists"] = run_report_path.is_file()
    runner_report: Dict[str, Any] = {}
    if not run_report_path.is_file():
        errors.append(
            {
                "name": "generated_runner_preflight_report_exists",
                "success": False,
                "severity": "error",
                "message": "Generated HFSS runner --preflight did not write hfss_run_report.yaml.",
            }
        )
    else:
        try:
            runner_report = _read_json(run_report_path)
            report["runner_report"] = _json_safe(runner_report)
        except Exception as exc:
            errors.append(
                {
                    "name": "generated_runner_preflight_report_parse",
                    "success": False,
                    "severity": "error",
                    "message": f"Generated HFSS runner preflight report could not be parsed: {exc}",
                }
            )

    checks = runner_report.get("checks") if isinstance(runner_report.get("checks"), list) else []
    for check in checks:
        if not isinstance(check, Mapping):
            continue
        if check.get("success") is False and check.get("severity", "error") != "warning":
            errors.append(dict(check))
    runner_status_ok = bool(runner_report.get("success")) and runner_report.get("status") == "preflight_passed"
    if runner_report and not runner_status_ok:
        errors.append(
            {
                "name": "generated_runner_preflight_status",
                "success": False,
                "severity": "error",
                "runner_success": bool(runner_report.get("success")),
                "runner_status": str(runner_report.get("status", "")),
                "message": "Generated HFSS runner preflight report did not indicate preflight_passed.",
            }
        )

    report["errors"] = _json_safe(errors)
    report["success"] = not errors
    report["message"] = (
        "Generated HFSS runner --preflight completed successfully without launching AEDT."
        if report["success"]
        else "Generated HFSS runner --preflight failed before any AEDT launch."
    )
    return report


def _execute_generated_runner(command: Sequence[str], output_dir: Path, timeout_seconds: int) -> Dict[str, Any]:
    process: Optional[subprocess.Popen[str]] = None
    started_at = _now_iso()
    started_epoch_ns = time.time_ns()
    source_attestation = capture_runner_sources(command)
    try:
        process = subprocess.Popen(
            list(command),
            cwd=str(output_dir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        evidence_mode = "real_subprocess" if isinstance(process, _REAL_POPEN_TYPE) else "test_double_or_unattested_executor"
        stdout, stderr = process.communicate(timeout=max(1, int(timeout_seconds)))
        return {
            "status": "completed",
            "evidence_mode": evidence_mode,
            "source_attestation": source_attestation,
            "runner_pid": int(process.pid),
            "runner_started_at": started_at,
            "runner_started_epoch_ns": started_epoch_ns,
            "runner_finished_at": _now_iso(),
            "runner_finished_epoch_ns": time.time_ns(),
            "returncode": int(process.returncode),
            "stdout_tail": _tail(stdout),
            "stderr_tail": _tail(stderr),
            "message": "Generated HFSS runner completed." if process.returncode == 0 else "Generated HFSS runner returned non-zero.",
        }
    except subprocess.TimeoutExpired as exc:
        killed = False
        stdout = exc.stdout
        stderr = exc.stderr
        if process is not None:
            try:
                process.kill()
                killed = True
                stdout, stderr = process.communicate(timeout=30)
            except Exception:
                pass
        return {
            "status": "timeout",
            "evidence_mode": (
                "real_subprocess"
                if process is not None and isinstance(process, _REAL_POPEN_TYPE)
                else "test_double_or_unattested_executor"
            ),
            "source_attestation": source_attestation,
            "runner_pid": int(process.pid) if process is not None else None,
            "runner_started_at": started_at,
            "runner_started_epoch_ns": started_epoch_ns,
            "runner_finished_at": _now_iso(),
            "runner_finished_epoch_ns": time.time_ns(),
            "returncode": None,
            "killed": killed,
            "stdout_tail": _tail(stdout),
            "stderr_tail": _tail(stderr),
            "message": f"Generated HFSS runner timed out after {timeout_seconds} seconds.",
        }


def _validate_hfss_export_manifest(
    output_manifest_path: Path,
    *,
    simir: Optional[Mapping[str, Any]] = None,
    execution: Optional[Mapping[str, Any]] = None,
    runner_command: Sequence[str] = (),
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    return validate_generated_runner_outputs(
        output_manifest_path,
        expected_patterns=["MetaClaw_Weighted_Gain.csv"],
        simir=simir,
        execution=execution,
        runner_command=runner_command,
        output_dir=output_dir or Path(output_manifest_path).resolve().parents[1],
    )


def _finish_live_cleanup(
    report: Dict[str, Any],
    project_path: Path,
    output_dir: Path,
    *,
    keep_project: bool,
    check_processes: bool,
) -> None:
    cleanup = report.setdefault("cleanup", _empty_cleanup_report())
    runner_attempted = bool(
        isinstance(report.get("execution"), Mapping) and report.get("execution", {}).get("attempted")
    )
    if check_processes:
        after = _hfss_processes()
        cleanup["processes_after_runner"] = after
        after_errors = _process_probe_errors(after)
        if after_errors:
            cleanup["cleanup_errors"].append("HFSS/AEDT process inspection failed after generated-runner execution.")
            cleanup["process_probe_errors_after_runner"] = after_errors
            if report.get("success"):
                report.update(
                    {
                        "success": False,
                        "status": "cleanup_failed",
                        "message": "HFSS/AEDT process inspection failed after generated-runner execution.",
                    }
                )
        before = cleanup.get("processes_before") if isinstance(cleanup.get("processes_before"), list) else []
        processes_started = _new_hfss_processes(before, after)
        cleanup["processes_started_during_runner"] = processes_started
        cleanup["process_delta_after_runner"] = processes_started
        execution = report.get("execution") if isinstance(report.get("execution"), Mapping) else {}
        cleanup["runner_pid"] = execution.get("runner_pid")
        if runner_attempted and processes_started:
            if before:
                cleanup["processes_remaining_after_cleanup"] = processes_started
                cleanup["process_delta_after_close"] = processes_started
                cleanup["cleanup_errors"].append(
                    "New HFSS/AEDT processes were detected after the generated runner while preexisting "
                    "sessions were allowed; global close_hfss cleanup was not run."
                )
                if report.get("success"):
                    report.update(
                        {
                            "success": False,
                            "status": "cleanup_failed",
                            "message": (
                                "New HFSS/AEDT processes remained after generated-runner execution, "
                                "and preexisting sessions prevented safe global cleanup."
                            ),
                        }
                    )
            else:
                close_result = _run_close_hfss()
                cleanup["close_hfss_result"] = close_result
                cleanup["processes_after_close"] = _hfss_processes()
                remaining = _new_hfss_processes(before, cleanup["processes_after_close"])
                cleanup["processes_remaining_after_cleanup"] = remaining
                cleanup["process_delta_after_close"] = remaining
                close_errors = _process_probe_errors(cleanup["processes_after_close"])
                if close_errors:
                    cleanup["process_probe_errors_after_close"] = close_errors
                    cleanup["cleanup_errors"].append("HFSS/AEDT process inspection failed after close_hfss cleanup.")
                if remaining:
                    termination_result = _terminate_hfss_processes(remaining)
                    cleanup["process_termination_result"] = termination_result
                    cleanup["processes_after_termination"] = _hfss_processes()
                    termination_errors = _process_probe_errors(cleanup["processes_after_termination"])
                    if termination_errors:
                        cleanup["process_probe_errors_after_termination"] = termination_errors
                        cleanup["cleanup_errors"].append("HFSS/AEDT process inspection failed after process termination.")
                    remaining_after_termination = _new_hfss_processes(before, cleanup["processes_after_termination"])
                    cleanup["processes_remaining_after_cleanup"] = remaining_after_termination
                    cleanup["process_delta_after_termination"] = remaining_after_termination
                    if termination_result.get("error"):
                        cleanup["cleanup_errors"].append("HFSS/AEDT process termination failed after close_hfss cleanup.")
                    if remaining_after_termination:
                        cleanup["cleanup_errors"].append("New HFSS/AEDT processes remained after close_hfss cleanup.")
                        if report.get("success"):
                            report.update(
                                {
                                    "success": False,
                                    "status": "cleanup_failed",
                                    "message": "New HFSS/AEDT processes remained after generated-runner cleanup.",
                                }
                            )
        else:
            cleanup["processes_remaining_after_cleanup"] = []
    if not keep_project:
        try:
            cleanup["removed_artifacts"].extend(_safe_remove_project_artifacts(project_path, output_dir))
        except Exception as exc:
            cleanup["cleanup_errors"].append(str(exc))
            if report.get("success"):
                report.update(
                    {
                        "success": False,
                        "status": "cleanup_failed",
                        "message": f"Generated-runner project cleanup failed: {exc}",
                    }
                )
        leftovers = _project_stem_leftovers(project_path, output_dir)
        cleanup["project_stem_leftovers"] = leftovers
        cleanup["remaining_project_artifacts"] = leftovers
        if leftovers:
            cleanup["cleanup_errors"].append("HFSS project-stem artifacts remained after generated-runner cleanup.")
            if report.get("success"):
                report.update(
                    {
                        "success": False,
                        "status": "cleanup_failed",
                        "message": "HFSS project-stem artifacts remained after generated-runner cleanup.",
                    }
                )


def _live_launch_readiness_report(
    *,
    check_processes: bool,
    allow_existing_hfss: bool,
    manifest: Optional[Mapping[str, Any]] = None,
    allow_mesh_policy_warnings: bool = False,
    mesh_policy_review_note: str = "",
) -> Dict[str, Any]:
    mesh_policy_gate = _mesh_policy_launch_gate(
        manifest,
        allow_mesh_policy_warnings=allow_mesh_policy_warnings,
        mesh_policy_review_note=mesh_policy_review_note,
    )
    readiness: Dict[str, Any] = {
        "checked": bool(check_processes),
        "ready": False,
        "allow_existing_hfss": bool(allow_existing_hfss),
        "processes": [],
        "process_count": 0,
        "process_probe_errors": [],
        "mesh_policy_gate": mesh_policy_gate,
        "blockers": [],
        "message": "",
    }
    if not check_processes:
        readiness["message"] = "HFSS/AEDT process readiness was not checked because process checks are disabled."
        readiness["blockers"] = [
            {
                "reason": "process_check_disabled",
                "message": "Run without --no-process-check before treating preflight readiness as live-launch readiness.",
            }
        ] + list(mesh_policy_gate.get("blockers", []))
        return readiness

    processes = _hfss_processes()
    errors = _process_probe_errors(processes)
    readiness["processes"] = processes
    readiness["process_count"] = len([process for process in processes if not _process_probe_errors([process])])
    readiness["process_probe_errors"] = errors
    blockers: List[Dict[str, Any]] = []
    if errors:
        blockers.append(
            {
                "reason": "hfss_process_probe_failed",
                "message": "HFSS/AEDT process inspection failed; live launch should not proceed automatically.",
                "errors": errors,
            }
        )
    elif processes and not allow_existing_hfss:
        blockers.append(
            {
                "reason": "existing_hfss_processes",
                "message": "Existing HFSS/AEDT processes would block a safe generated-runner live launch.",
                "process_count": readiness["process_count"],
            }
        )
    blockers.extend(mesh_policy_gate.get("blockers", []))
    readiness["blockers"] = blockers
    readiness["ready"] = not blockers
    readiness["message"] = (
        "No HFSS/AEDT process blockers were detected for a generated-runner live launch."
        if readiness["ready"]
        else "Generated-runner preflight passed, but live launch readiness has blockers."
    )
    return readiness


def _mesh_policy_launch_gate(
    manifest: Optional[Mapping[str, Any]],
    *,
    allow_mesh_policy_warnings: bool,
    mesh_policy_review_note: str,
) -> Dict[str, Any]:
    recommendations = _manifest_mesh_policy_recommendations(manifest)
    review_note = str(mesh_policy_review_note or "").strip()
    gate: Dict[str, Any] = {
        "checked": isinstance(manifest, Mapping),
        "ready": True,
        "allow_mesh_policy_warnings": bool(allow_mesh_policy_warnings),
        "review_note_present": bool(review_note),
        "recommendation_count": len(recommendations),
        "recommendations": [_mesh_policy_recommendation_summary(item) for item in recommendations],
        "blockers": [],
        "message": "",
    }
    if not isinstance(manifest, Mapping):
        gate["message"] = "No HFSS manifest was available for mesh-policy live-launch gating."
        return gate
    if not recommendations:
        gate["message"] = "No unresolved HFSS mesh-policy recommendations were present."
        return gate
    if allow_mesh_policy_warnings and review_note:
        gate["review_override"] = {
            "schema_version": 1,
            "audit_kind": "hfss_generated_runner_smoke_mesh_policy_review_override",
            "accepted": True,
            "review_note_audit": _review_note_report_metadata(review_note),
            "recommendation_count": len(recommendations),
        }
        gate["message"] = "HFSS mesh-policy recommendations were explicitly reviewed and allowed for this live launch."
        return gate
    reason = "mesh_policy_review_note_missing" if allow_mesh_policy_warnings else "hfss_mesh_policy_recommendations"
    message = (
        "A non-empty mesh policy review note is required when allowing unresolved HFSS mesh-policy recommendations."
        if allow_mesh_policy_warnings
        else "Unresolved HFSS mesh-policy recommendations must be tightened or explicitly reviewed before live launch."
    )
    gate["blockers"] = [
        {
            "reason": reason,
            "message": message,
            "recommendation_count": len(recommendations),
            "recommendations": gate["recommendations"],
        }
    ]
    gate["ready"] = False
    gate["message"] = message
    return gate


def _manifest_mesh_policy_recommendations(manifest: Optional[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    if not isinstance(manifest, Mapping):
        return []
    raw = manifest.get("mesh_policy_recommendations")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _mesh_policy_recommendation_summary(recommendation: Mapping[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "target_node": recommendation.get("target_node"),
        "status": recommendation.get("status"),
        "reason_codes": recommendation.get("reason_codes", []),
        "recommended_max_cell_size": recommendation.get("recommended_max_cell_size"),
        "recommended_max_cell_size_expr": recommendation.get("recommended_max_cell_size_expr"),
    }
    if recommendation.get("existing_max_cell_size") is not None:
        summary["existing_max_cell_size"] = recommendation.get("existing_max_cell_size")
        summary["existing_max_cell_size_expr"] = recommendation.get("existing_max_cell_size_expr")
    return summary


def _environment_summary() -> Dict[str, Any]:
    modules: Dict[str, Dict[str, Any]] = {}
    for name in ("ansys.aedt.core",):
        try:
            spec = importlib.util.find_spec(name)
        except Exception as exc:
            modules[name] = {"available": False, "error": str(exc)}
        else:
            modules[name] = {"available": spec is not None, "origin": spec.origin if spec else ""}
    return {"python": sys.executable, "modules": modules}


def _live_run_preflight(
    *,
    version: Optional[str],
    output_dir: Path,
    project_path: Path,
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    preflight: Dict[str, Any] = {
        "success": True,
        "checks": [],
        "warnings": [],
        "errors": [],
        "diagnostics": {},
    }

    pyaedt_probe = _pyaedt_import_probe()
    preflight["diagnostics"]["pyaedt"] = pyaedt_probe
    _add_preflight_check(
        preflight,
        "pyaedt_module_importable",
        bool(pyaedt_probe.get("module_importable")),
        "ansys.aedt.core imported successfully in a timeout-bound subprocess without launching AEDT."
        if pyaedt_probe.get("module_importable")
        else "ansys.aedt.core could not be imported in a timeout-bound subprocess.",
        **pyaedt_probe,
    )
    _add_preflight_check(
        preflight,
        "pyaedt_hfss_class_callable",
        bool(pyaedt_probe.get("hfss_class_callable")),
        "ansys.aedt.core.Hfss is callable."
        if pyaedt_probe.get("hfss_class_callable")
        else "ansys.aedt.core.Hfss is not callable.",
        class_repr=str(pyaedt_probe.get("hfss_class_repr", "")),
    )

    versions = _aedt_installation_diagnostics()
    preflight["diagnostics"]["aedt_versions"] = versions
    installed_versions = versions.get("installed_versions") if isinstance(versions.get("installed_versions"), Mapping) else {}
    _add_preflight_check(
        preflight,
        "aedt_versions_discovered",
        bool(installed_versions),
        "AEDT installations were discovered from Ansys environment variables."
        if installed_versions
        else "No AEDT installations were discovered from Ansys environment variables.",
        installed_versions=installed_versions,
    )

    selected = _select_aedt_installation(str(version or ""), installed_versions, versions)
    preflight["diagnostics"]["selected_aedt"] = selected
    if version:
        _add_preflight_check(
            preflight,
            "requested_aedt_version_available",
            bool(selected.get("matched")),
            f"Requested AEDT version {version!r} is available."
            if selected.get("matched")
            else f"Requested AEDT version {version!r} was not found in installed AEDT versions.",
            requested_version=str(version),
            selected=selected,
        )
    else:
        _add_preflight_check(
            preflight,
            "default_aedt_version_available",
            bool(selected.get("version") and selected.get("install_path")),
            f"Default AEDT version {selected.get('version')!r} is available."
            if selected.get("version") and selected.get("install_path")
            else "No default AEDT version could be selected from installed AEDT versions.",
            selected=selected,
        )

    executable = selected.get("ansysedt_executable")
    _add_preflight_check(
        preflight,
        "ansysedt_executable_exists",
        bool(executable and Path(str(executable)).is_file()),
        f"ansysedt.exe exists at {executable}."
        if executable and Path(str(executable)).is_file()
        else "ansysedt.exe was not found for the selected AEDT installation.",
        executable=str(executable or ""),
    )

    write_probes = _writable_path_probes(output_dir=output_dir, report_path=report_path)
    preflight["diagnostics"]["write_probes"] = write_probes
    preflight["diagnostics"]["output_write_probe"] = next(
        (probe for probe in write_probes if probe.get("name") == "output_dir_writable"),
        {},
    )
    for probe in write_probes:
        _add_preflight_check(
            preflight,
            str(probe.get("name", "path_writable")),
            bool(probe.get("success")),
            str(probe.get("message", "Writable path probe finished.")),
            severity=str(probe.get("severity", "error")),
            **{key: value for key, value in probe.items() if key not in {"name", "success", "message", "severity"}},
        )

    _add_preflight_check(
        preflight,
        "project_path_inside_output_dir",
        _is_relative_to(project_path.resolve(), output_dir.resolve()),
        "HFSS project path is inside the generated-runner output directory."
        if _is_relative_to(project_path.resolve(), output_dir.resolve())
        else "HFSS project path escapes the generated-runner output directory.",
        project_path=str(project_path),
        output_dir=str(output_dir),
    )

    license_env = _license_environment_summary()
    preflight["diagnostics"]["license_environment"] = license_env
    _add_preflight_check(
        preflight,
        "license_environment_hint_present",
        bool(license_env),
        "Ansys license-server environment variables are present."
        if license_env
        else "No Ansys license-server environment variables were found; license checkout is not proven by preflight.",
        severity="warning",
        license_environment=license_env,
    )
    license_probe = _license_feature_probe(selected)
    preflight["diagnostics"]["license_feature_probe"] = license_probe
    _add_preflight_check(
        preflight,
        "license_feature_probe_completed",
        bool(license_probe.get("completed")),
        "PyAEDT license feature probe completed without launching AEDT."
        if license_probe.get("completed")
        else "PyAEDT license feature probe did not complete; license checkout is not proven by preflight.",
        severity="warning",
        **license_probe,
    )
    available_count = license_probe.get("available_count")
    if isinstance(available_count, int):
        _add_preflight_check(
            preflight,
            "license_feature_available",
            available_count > 0,
            f"PyAEDT reported {available_count} available electronics_desktop license feature(s)."
            if available_count > 0
            else "PyAEDT reported no available electronics_desktop license features.",
            severity="warning",
            available_count=available_count,
        )

    preflight["success"] = not preflight["errors"]
    return preflight


def _pyaedt_import_probe(timeout_seconds: int = 30) -> Dict[str, Any]:
    code = r"""
import importlib.util
from metaclaw_core import yaml_io
report = {
    "module": "ansys.aedt.core",
    "find_spec_available": False,
    "module_importable": False,
    "hfss_class_callable": False,
}
try:
    spec = importlib.util.find_spec("ansys.aedt.core")
    report["find_spec_available"] = spec is not None
    report["origin"] = spec.origin if spec else ""
    if spec is not None:
        import ansys.aedt.core as aedt_core
        report["module_importable"] = True
        report["origin"] = str(getattr(aedt_core, "__file__", report.get("origin", "")))
        report["version"] = str(getattr(aedt_core, "__version__", ""))
        hfss_class = getattr(aedt_core, "Hfss", None)
        report["hfss_class_callable"] = callable(hfss_class)
        report["hfss_class_repr"] = str(hfss_class)
except Exception as exc:
    report["error"] = str(exc)
print(yaml_io.dumps(report))
"""
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            text=True,
            capture_output=True,
            timeout=max(1, int(timeout_seconds)),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "module": "ansys.aedt.core",
            "module_importable": False,
            "hfss_class_callable": False,
            "timeout": True,
            "timeout_seconds": timeout_seconds,
            "stdout_tail": _tail(exc.stdout),
            "stderr_tail": _tail(exc.stderr),
        }
    report: Dict[str, Any] = {
        "module": "ansys.aedt.core",
        "returncode": completed.returncode,
        "stdout_tail": _tail(completed.stdout),
        "stderr_tail": _tail(completed.stderr),
        "module_importable": False,
        "hfss_class_callable": False,
    }
    try:
        payload = yaml_io.loads((completed.stdout or "").strip() or "{}")
        if isinstance(payload, Mapping):
            report.update(dict(payload))
    except Exception as exc:
        report["parse_error"] = str(exc)
    if completed.returncode != 0:
        report["module_importable"] = False
        report["error"] = report.get("error") or _tail(completed.stderr) or f"subprocess returned {completed.returncode}"
    return report


def _add_preflight_check(
    preflight: Dict[str, Any],
    name: str,
    success: bool,
    message: str,
    *,
    severity: str = "error",
    **details: Any,
) -> None:
    check = {"name": name, "success": bool(success), "severity": severity, "message": message}
    check.update({key: _json_safe(value) for key, value in details.items()})
    preflight["checks"].append(check)
    if success:
        return
    if severity == "warning":
        preflight["warnings"].append(check)
    else:
        preflight["errors"].append(check)


def _aedt_installation_diagnostics() -> Dict[str, Any]:
    try:
        from ansys.aedt.core.internal.aedt_versions import aedt_versions
    except Exception as exc:
        return {"error": str(exc), "installed_versions": {}}

    diagnostics: Dict[str, Any] = {}
    for name in ("installed_versions", "current_version", "current_student_version", "latest_version", "list_installed_ansysem"):
        try:
            diagnostics[name] = _json_safe(getattr(aedt_versions, name))
        except Exception as exc:
            diagnostics[name] = {"error": str(exc)}
    return diagnostics


def _select_aedt_installation(
    requested_version: str,
    installed_versions: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
) -> Dict[str, Any]:
    normalized = _candidate_aedt_version_keys(requested_version)
    selected_version = ""
    install_path = ""
    matched = False
    if requested_version:
        for candidate in normalized:
            if candidate in installed_versions:
                selected_version = candidate
                install_path = str(installed_versions[candidate])
                matched = True
                break
    else:
        for candidate in (
            str(diagnostics.get("current_version") or ""),
            str(diagnostics.get("latest_version") or ""),
            *(str(key) for key in installed_versions),
        ):
            if candidate and candidate in installed_versions:
                selected_version = candidate
                install_path = str(installed_versions[candidate])
                matched = True
                break

    executable = _find_ansysedt_executable(Path(install_path)) if install_path else None
    return {
        "requested_version": requested_version,
        "candidate_versions": normalized,
        "version": selected_version,
        "install_path": install_path,
        "matched": matched,
        "ansysedt_executable": str(executable) if executable else "",
    }


def _candidate_aedt_version_keys(version: str) -> List[str]:
    text = str(version or "").strip()
    if not text:
        return []
    result = [text]
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) == 3:
        result.append(f"20{digits[:2]}.{digits[2]}")
    if len(digits) == 4 and text.startswith("v"):
        result.append(f"20{digits[:2]}.{digits[2]}")
    if text.startswith("20") and "." in text:
        parts = text.split(".", 1)
        if len(parts[0]) == 4 and parts[0].isdigit() and parts[1][:1].isdigit():
            result.append(f"{parts[0]}.{parts[1][0]}")
    deduped: List[str] = []
    for item in result:
        if item and item not in deduped:
            deduped.append(item)
    return deduped


def _find_ansysedt_executable(install_path: Path) -> Optional[Path]:
    if not install_path:
        return None
    candidates = [
        Path(install_path) / "ansysedt.exe",
        Path(install_path) / "Win64" / "ansysedt.exe",
        Path(install_path) / "AnsysEM" / "Win64" / "ansysedt.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _probe_output_writable(output_dir: Path) -> Dict[str, Any]:
    return _probe_writable_path("output_dir_writable", Path(output_dir), severity="error")


def _writable_path_probes(*, output_dir: Path, report_path: Optional[Path]) -> List[Dict[str, Any]]:
    probes = [_probe_writable_path("output_dir_writable", Path(output_dir), severity="error")]
    if report_path is not None:
        probes.append(_probe_writable_path("report_dir_writable", Path(report_path).parent, severity="error"))
    probes.append(_probe_writable_path("python_temp_dir_writable", Path(tempfile.gettempdir()), severity="error"))
    for env_name in ("TMP", "TEMP"):
        value = os.environ.get(env_name)
        probe_name = f"env_{env_name.lower()}_dir_writable"
        if value:
            probe = _probe_writable_path(probe_name, Path(value), severity="error")
            probe["env_var"] = env_name
            probes.append(probe)
        else:
            probes.append(
                {
                    "name": probe_name,
                    "success": False,
                    "severity": "warning",
                    "env_var": env_name,
                    "path": "",
                    "message": f"{env_name} is not set; Python tempfile directory remains the authoritative fallback.",
                }
            )
    return probes


def _probe_writable_path(name: str, directory: Path, *, severity: str) -> Dict[str, Any]:
    directory = Path(directory)
    sentinel = directory / f".metaclaw_hfss_preflight_write_test_{os.getpid()}"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("metaclaw hfss generated-runner preflight\n", encoding="utf-8")
        if sentinel.read_text(encoding="utf-8") != "metaclaw hfss generated-runner preflight\n":
            return {
                "name": name,
                "success": False,
                "severity": severity,
                "path": str(directory),
                "sentinel": str(sentinel),
                "message": f"Writable-path probe readback failed for {directory}.",
            }
        sentinel.unlink()
        return {
            "name": name,
            "success": True,
            "severity": severity,
            "path": str(directory),
            "sentinel": str(sentinel),
            "message": f"{directory} is writable.",
        }
    except Exception as exc:
        try:
            if sentinel.exists():
                sentinel.unlink()
        except Exception:
            pass
        return {
            "name": name,
            "success": False,
            "severity": severity,
            "path": str(directory),
            "sentinel": str(sentinel),
            "message": f"Writable-path probe failed for {directory}: {exc}",
        }


def _license_feature_probe(selected_aedt: Mapping[str, Any], timeout_seconds: int = 15) -> Dict[str, Any]:
    install_path = str(selected_aedt.get("install_path") or "")
    if not install_path:
        return {
            "completed": False,
            "skipped": True,
            "reason": "no_selected_aedt_installation",
            "feature": "electronics_desktop",
        }
    code = r"""
from metaclaw_core import yaml_io
import sys
report = {"completed": False, "feature": "electronics_desktop", "input_dir": sys.argv[1]}
try:
    from ansys.aedt.core.generic.file_utils import available_license_feature
    count = available_license_feature(feature="electronics_desktop", input_dir=sys.argv[1])
    report["completed"] = True
    report["raw_available"] = count
    report["available_count"] = int(count) if isinstance(count, (bool, int)) else count
except Exception as exc:
    report["error"] = str(exc)
print(yaml_io.dumps(report))
"""
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code, install_path],
            text=True,
            capture_output=True,
            timeout=max(1, int(timeout_seconds)),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "completed": False,
            "timeout": True,
            "timeout_seconds": timeout_seconds,
            "feature": "electronics_desktop",
            "input_dir": install_path,
            "stdout_tail": _tail(exc.stdout),
            "stderr_tail": _tail(exc.stderr),
        }
    report: Dict[str, Any] = {
        "completed": False,
        "feature": "electronics_desktop",
        "input_dir": install_path,
        "returncode": completed.returncode,
        "stdout_tail": _tail(completed.stdout),
        "stderr_tail": _tail(completed.stderr),
    }
    try:
        payload = yaml_io.loads((completed.stdout or "").strip() or "{}")
        if isinstance(payload, Mapping):
            report.update(dict(payload))
    except Exception as exc:
        report["parse_error"] = str(exc)
    if completed.returncode != 0:
        report["completed"] = False
        report["error"] = report.get("error") or _tail(completed.stderr) or f"subprocess returned {completed.returncode}"
    return report


def _license_environment_summary() -> Dict[str, str]:
    names = ("ANSYSLMD_LICENSE_FILE", "ANSYSLI_SERVERS", "LM_LICENSE_FILE")
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _read_json(path: Path) -> Dict[str, Any]:
    payload = yaml_io.read_yaml(Path(path), max_bytes=64 * 1024 * 1024)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _project_path(output_dir: Path, project_name: str) -> Path:
    output_dir = Path(output_dir)
    safe_name = Path(str(project_name or DEFAULT_PROJECT_NAME)).name
    if not safe_name.endswith(".aedt"):
        safe_name = f"{safe_name}.aedt"
    project_path = (output_dir / safe_name).resolve()
    if not _is_relative_to(project_path, output_dir.resolve()):
        raise ValueError(f"HFSS generated-runner smoke project must stay inside output_dir: {project_path}")
    return project_path


def _safe_clean_output_dir(output_dir: Path) -> None:
    resolved = Path(output_dir).resolve()
    tmp_root = (REPO_ROOT / "tmp").resolve()
    if not _is_relative_to(resolved, tmp_root):
        raise ValueError(f"Refusing to clean HFSS generated-runner output outside repo tmp/: {output_dir}")
    shutil.rmtree(output_dir)


def _empty_cleanup_report() -> Dict[str, Any]:
    return {
        "prelaunch_removed_artifacts": [],
        "removed_artifacts": [],
        "cleanup_errors": [],
        "processes_before": [],
        "processes_after_runner": [],
        "processes_after_close": [],
        "processes_started_during_runner": [],
        "processes_remaining_after_cleanup": [],
        "project_stem_leftovers": [],
        "remaining_project_artifacts": [],
        "close_hfss_result": {},
    }


def _safe_remove_project_artifacts(project_path: Path, output_root: Path) -> List[str]:
    output_root = Path(output_root).resolve()
    project_path = Path(project_path)
    candidates = [
        project_path,
        Path(str(project_path) + ".auto"),
        Path(str(project_path) + ".lock"),
        project_path.with_suffix(project_path.suffix + ".lock"),
        project_path.with_suffix(".aedtresults"),
        project_path.with_suffix(".aedb"),
        project_path.parent / f"{project_path.stem}.aedt.auto",
        project_path.parent / f"{project_path.stem}.aedtresults",
        project_path.parent / f"{project_path.stem}.aedb",
        project_path.parent / f"{project_path.stem}.pyaedt",
    ]
    removed: List[str] = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if str(resolved) in seen:
            continue
        seen.add(str(resolved))
        if not _is_relative_to(resolved, output_root):
            raise ValueError(f"Refusing to remove HFSS artifact outside output_dir: {candidate}")
        if candidate.is_dir():
            shutil.rmtree(candidate)
            removed.append(str(candidate))
        elif candidate.exists():
            candidate.unlink()
            removed.append(str(candidate))
    return removed


def _project_stem_leftovers(project_path: Path, output_root: Path) -> List[str]:
    output_root = Path(output_root).resolve()
    results_root = (output_root / "hfss_results").resolve()
    project_path = Path(project_path)
    if not output_root.exists():
        return []
    leftovers: List[str] = []
    for candidate in output_root.rglob(f"{project_path.stem}*"):
        resolved = candidate.resolve()
        if not _is_relative_to(resolved, output_root):
            raise ValueError(f"Refusing to inspect HFSS artifact outside output_dir: {candidate}")
        if _is_relative_to(resolved, results_root):
            continue
        leftovers.append(str(candidate))
    return sorted(set(leftovers))


def _hfss_processes() -> List[Dict[str, Any]]:
    if os.name != "nt":
        return []
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        FLAT_RECORD_WRITER + "\n"
        "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
        "$pattern = 'ansys|aedt|hfss|ansysedt'; "
        "$records = @(Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -match $pattern -or $_.ExecutablePath -match $pattern } | "
        "Select-Object @{Name='ProcessName';Expression={$_.Name}},"
        "@{Name='Id';Expression={$_.ProcessId}},ParentProcessId,"
        "@{Name='Path';Expression={$_.ExecutablePath}},ExecutablePath,CommandLine,CreationDate); "
        "ConvertTo-MetaClawYamlRecords -Records $records",

    ]
    try:
        completed = subprocess.run(command, text=True, encoding="utf-8", capture_output=True, timeout=20)
    except Exception as exc:
        return [{"error": str(exc)}]
    text = (completed.stdout or "").strip()
    if completed.returncode != 0:
        return [{"error": _tail(completed.stderr), "returncode": completed.returncode}]
    if not text:
        return []
    try:
        payload = yaml_io.loads(text)
    except Exception:
        return [{"raw": text}]
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, Mapping):
        return [dict(payload)]
    return []


def _new_hfss_processes(
    before: Sequence[Mapping[str, Any]],
    after: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    before_identities = {
        identity
        for process in before
        if isinstance(process, Mapping) and not _process_probe_errors([process])
        for identity in [_process_identity(process)]
        if identity is not None
    }
    new_processes: List[Dict[str, Any]] = []
    for process in after:
        if not isinstance(process, Mapping) or _process_probe_errors([process]):
            continue
        identity = _process_identity(process)
        if identity is None or identity not in before_identities:
            new_processes.append(dict(process))
    return new_processes


def _process_identity(process: Mapping[str, Any]) -> Optional[str]:
    pid = _process_id(process)
    name = _normal_process_field(process.get("ProcessName") or process.get("Name"))
    path = _normal_process_field(process.get("ExecutablePath") or process.get("Path"))
    created = _normal_process_field(process.get("CreationDate") or process.get("StartTime"))
    command_line = _normal_process_field(process.get("CommandLine"))
    if pid is not None:
        return f"pid={pid}|created={created}|path={path}|name={name}"
    if name or path or created or command_line:
        return f"pid=unknown|created={created}|path={path}|name={name}|cmd={command_line}"
    return None


def _process_id(process: Mapping[str, Any]) -> Optional[int]:
    for key in ("Id", "ProcessId", "process_id", "pid"):
        value = process.get(key)
        try:
            if value is not None and str(value).strip() != "":
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _normal_process_field(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().casefold()


def _process_probe_errors(processes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    errors = []
    for process in processes:
        if not isinstance(process, Mapping):
            continue
        if "error" in process or "raw" in process:
            errors.append(dict(process))
    return errors


def _terminate_hfss_processes(processes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    pids = sorted(
        {
            pid
            for process in processes
            if isinstance(process, Mapping)
            for pid in [_process_id(process)]
            if pid is not None and pid != os.getpid()
        }
    )
    result: Dict[str, Any] = {"attempted": bool(pids), "pids": pids}
    if not pids:
        result["reason"] = "no_process_ids"
        return result
    if os.name != "nt":
        result["error"] = "process_termination_only_supported_on_windows"
        return result
    powershell_pids = ",".join(str(pid) for pid in pids)
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            f"$ids=@({powershell_pids}); "
            "foreach ($id in $ids) { "
            "Stop-Process -Id $id -Force -ErrorAction Stop "
            "}"
        ),
    ]
    result["command"] = command
    try:
        completed = subprocess.run(command, text=True, capture_output=True, timeout=30)
        result.update(
            {
                "returncode": completed.returncode,
                "stdout_tail": _tail(completed.stdout),
                "stderr_tail": _tail(completed.stderr),
            }
        )
        if completed.returncode != 0:
            result["error"] = "stop_process_failed"
    except Exception as exc:
        result["error"] = str(exc)
    return result


def _run_close_hfss() -> Dict[str, Any]:
    command = [sys.executable, str(REPO_ROOT / "python" / "simulation" / "close_hfss.py")]
    try:
        completed = subprocess.run(command, cwd=str(SIMULATION_ROOT), text=True, capture_output=True, timeout=90)
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout_tail": _tail(completed.stdout),
            "stderr_tail": _tail(completed.stderr),
        }
    except Exception as exc:
        return {"command": command, "error": str(exc)}


def _tail(value: Any, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value)
    return text[-limit:]


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _finalize_report(report: Dict[str, Any], report_path: Optional[Path]) -> Dict[str, Any]:
    sanitized_report = _sanitize_report_for_persistence(report)
    report.clear()
    report.update(sanitized_report)
    if report_path is not None:
        from simulation.validation.report_storage import canonical_report_path, write_report
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        write_report(report_path, report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the generated HFSS runner for weighted far-field exports.")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--project-name", default=DEFAULT_PROJECT_NAME)
    parser.add_argument("--version", default=None, help="AEDT version, for example 2026.1 or 261.")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--allow-launch", action="store_true", help="Actually launch the generated HFSS runner with --solve.")
    parser.add_argument(
        "--run-generated-preflight",
        action="store_true",
        help="Run generated run_hfss.py with --preflight even when --allow-launch is not set.",
    )
    parser.add_argument("--graphical", action="store_true", help="Launch graphical AEDT instead of non-graphical mode.")
    parser.add_argument("--keep-project", action="store_true", help="Keep generated HFSS project artifacts after the run.")
    parser.add_argument("--no-clean-output", action="store_true", help="Do not clean the smoke output directory before translation.")
    parser.add_argument("--no-process-check", action="store_true", help="Skip post-run HFSS/AEDT process checks.")
    parser.add_argument(
        "--allow-existing-hfss",
        action="store_true",
        help=(
            "Allow launch even when HFSS/AEDT processes already exist. By default live launch is skipped "
            "because cleanup cannot safely identify runner-owned processes in that state."
        ),
    )
    parser.add_argument(
        "--allow-mesh-policy-warnings",
        action="store_true",
        help="Allow live launch with unresolved HFSS mesh-policy recommendations only when --mesh-policy-review-note is also set.",
    )
    parser.add_argument(
        "--mesh-policy-review-note",
        default="",
        help="Required audit note when --allow-mesh-policy-warnings is used for a live launch.",
    )
    parser.add_argument("--fail-on-skip", action="store_true", help="Return non-zero when live execution is skipped.")
    args = parser.parse_args(argv)

    report = run_hfss_generated_runner_smoke(
        fixture_path=args.fixture,
        output_dir=args.output_dir,
        report_path=args.report,
        allow_launch=args.allow_launch,
        run_generated_preflight=args.run_generated_preflight,
        graphical=args.graphical,
        version=args.version,
        project_name=args.project_name,
        keep_project=args.keep_project,
        clean_output=not args.no_clean_output,
        timeout_seconds=args.timeout_seconds,
        check_processes=not args.no_process_check,
        allow_existing_hfss=args.allow_existing_hfss,
        allow_mesh_policy_warnings=args.allow_mesh_policy_warnings,
        mesh_policy_review_note=args.mesh_policy_review_note,
    )
    print(yaml_io.dumps(report))
    if not report.get("success"):
        return 2
    if args.fail_on_skip and report.get("status") in {"skipped", "preflight_ready"}:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
