from __future__ import annotations

import argparse
import importlib
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from metaclaw_core.yaml_io import dumps as dump_yaml, read_yaml
from simulation.validation.report_storage import canonical_report_path, preferred_report_path, read_report, write_report
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from validation import hfss_generated_runner_smoke as generated_smoke
from validation import hfss_live_smoke as live_smoke


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "hfss_stackup_terminal_smoke"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_latest.yaml"
DEFAULT_HISTORY_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_history.yaml"
DEFAULT_RETRY_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_stackup_terminal_retry_latest.yaml"
DEFAULT_PROJECT_NAME = "metaclaw_hfss_stackup_terminal_smoke.aedt"
DEFAULT_DESIGN_NAME = "MetaClaw_HFSS_StackupTerminalSmoke"
DEFAULT_SETUP_NAME = "MetaClaw_Stackup_Terminal_Setup"
STACKUP_MODULE_NAME = "ansys.aedt.core.modeler.advanced_cad.stackup_3d"
STACKUP_GROUND_LAYER = {
    "kind": "ground",
    "name": "MetaClaw_Ground",
    "material": "copper",
    "thickness_mm": 0.035,
    "fill_material": "air",
}
STACKUP_DIELECTRIC_LAYER = {
    "kind": "dielectric",
    "name": "MetaClaw_Dielectric",
    "material": "Duroid (tm)",
    "thickness_mm": 1.5,
}
STACKUP_SIGNAL_LAYER = {
    "kind": "signal",
    "name": "MetaClaw_Signal",
    "material": "copper",
    "thickness_mm": 0.035,
    "fill_material": "air",
}
STACKUP_PATCH = {
    "name": "MetaClaw_Stackup_Terminal_Patch",
    "length_mm": 9.57,
    "width_mm": 9.25,
}
STACKUP_PORT = {
    "name": "MetaClaw_Stackup_Terminal_Port",
    "type": "lumped",
    "reference_layer": STACKUP_GROUND_LAYER["name"],
}
ImportModuleFn = Callable[[str], Any]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def run_hfss_stackup_terminal_license_gated_retry(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_RETRY_REPORT_PATH,
    stackup_report_path: Path = DEFAULT_REPORT_PATH,
    history_path: Optional[Path] = DEFAULT_HISTORY_PATH,
    allow_launch: bool = False,
    preflight_only: bool = False,
    graphical: bool = False,
    version: Optional[str] = None,
    project_name: str = DEFAULT_PROJECT_NAME,
    design_name: str = DEFAULT_DESIGN_NAME,
    keep_project: bool = False,
    check_processes: bool = True,
    allow_existing_hfss: bool = False,
    include_aedt_environment_preflight: bool = True,
    frequency_hz: float = 5.8e9,
    max_passes: int = 1,
    pyaedt_module: Optional[Any] = None,
    stackup_module: Optional[Any] = None,
    import_module_func: ImportModuleFn = importlib.import_module,
) -> Dict[str, Any]:
    """Retry Stackup3D Terminal live proof only when license readiness is green.

    This is an orchestration/readiness report, not a fake executor. With
    ``allow_launch=False`` it performs the same real no-launch preflight used by
    the live validator and reports whether a future live retry is ready. With
    ``allow_launch=True`` it delegates to ``run_hfss_stackup_terminal_smoke``;
    if the license gate is unavailable, the retry is marked deferred and AEDT is
    not launched.
    """

    report_path = canonical_report_path(report_path)
    stackup_report_path = canonical_report_path(stackup_report_path)
    history_path = canonical_report_path(history_path) if history_path is not None else None
    build_plan = _stackup_terminal_build_plan(
        project_path=generated_smoke._project_path(Path(output_dir).resolve(), project_name),
        design_name=design_name,
        frequency_hz=frequency_hz,
        max_passes=max_passes,
        graphical=graphical,
    )
    report: Dict[str, Any] = {
        "success": True,
        "status": "started",
        "started_at": _now_iso(),
        "tool": "hfss_stackup_terminal_license_gated_retry",
        "allow_launch": bool(allow_launch),
        "preflight_only": bool(preflight_only),
        "ready": False,
        "live_attempted": False,
        "live_success": False,
        "execution": {"attempted": False},
        "output_dir": str(Path(output_dir).resolve()),
        "stackup_report_path": str(stackup_report_path),
        "history_path": str(history_path) if history_path is not None else "",
        "stackup_build_plan": build_plan,
        "stackup_build_plan_validation": _validate_stackup_terminal_build_plan(build_plan),
    }

    stackup_report = run_hfss_stackup_terminal_smoke(
        output_dir=output_dir,
        report_path=stackup_report_path,
        history_path=history_path,
        allow_launch=bool(allow_launch and not preflight_only),
        preflight=not allow_launch or bool(preflight_only),
        graphical=graphical,
        version=version,
        project_name=project_name,
        design_name=design_name,
        keep_project=keep_project,
        check_processes=check_processes,
        allow_existing_hfss=allow_existing_hfss,
        allow_unavailable_license_feature=False,
        fail_on_skip=False,
        include_aedt_environment_preflight=include_aedt_environment_preflight,
        frequency_hz=frequency_hz,
        max_passes=max_passes,
        pyaedt_module=pyaedt_module,
        stackup_module=stackup_module,
        import_module_func=import_module_func,
    )
    report["stackup_terminal_smoke"] = generated_smoke._json_safe(stackup_report)
    if isinstance(stackup_report.get("stackup_build_plan"), Mapping):
        report["stackup_build_plan"] = generated_smoke._json_safe(stackup_report["stackup_build_plan"])
    if isinstance(stackup_report.get("stackup_build_plan_validation"), Mapping):
        report["stackup_build_plan_validation"] = generated_smoke._json_safe(
            stackup_report["stackup_build_plan_validation"]
        )
    execution = stackup_report.get("execution") if isinstance(stackup_report.get("execution"), Mapping) else {}
    report["live_attempted"] = bool(execution.get("attempted"))
    report["execution"] = {"attempted": bool(execution.get("attempted"))}
    report["live_success"] = _history_record_live_succeeded(_history_record(stackup_report, stackup_report_path))

    retry_gate = _retry_license_gate_from_stackup_report(stackup_report)
    report["license_gate"] = retry_gate
    report["ready"] = bool(retry_gate.get("ready"))
    report["retry_decision"] = _stackup_terminal_retry_decision(
        report,
        stackup_report=stackup_report,
        retry_gate=retry_gate,
    )

    if report["live_success"]:
        report.update(
            {
                "success": True,
                "status": "live_retry_completed",
                "message": "Stackup3D Terminal licensed retry solved, exported results, and completed cleanup.",
            }
        )
    elif retry_gate.get("reason") == "license_feature_unavailable":
        report.update(
            {
                "success": True,
                "status": "deferred_license_unavailable",
                "reason": "license_feature_unavailable",
                "message": (
                    "Stackup3D Terminal live retry was deferred because the real no-launch "
                    "PyAEDT probe reported zero available electronics_desktop features."
                ),
            }
        )
    elif not report["ready"]:
        report.update(
            {
                "success": False,
                "status": "retry_preflight_not_ready",
                "reason": str(retry_gate.get("reason") or stackup_report.get("reason") or "retry_preflight_not_ready"),
                "message": str(retry_gate.get("message") or stackup_report.get("message") or "Stackup3D Terminal retry is not ready."),
            }
        )
    elif allow_launch and not report["live_success"]:
        report.update(
            {
                "success": False,
                "status": "live_retry_failed",
                "reason": str(stackup_report.get("reason") or "live_retry_failed"),
                "message": str(stackup_report.get("message") or "Stackup3D Terminal live retry did not complete successfully."),
            }
        )
    else:
        report.update(
            {
                "success": True,
                "status": "ready_for_live_retry",
                "message": "Stackup3D Terminal no-launch checks are ready for a supervised --allow-launch retry.",
            }
        )

    return _write_retry_report(report, report_path)


def run_hfss_stackup_terminal_smoke(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    history_path: Optional[Path] = DEFAULT_HISTORY_PATH,
    allow_launch: bool = False,
    preflight: bool = False,
    graphical: bool = False,
    version: Optional[str] = None,
    project_name: str = DEFAULT_PROJECT_NAME,
    design_name: str = DEFAULT_DESIGN_NAME,
    keep_project: bool = False,
    check_processes: bool = True,
    allow_existing_hfss: bool = False,
    allow_unavailable_license_feature: bool = False,
    fail_on_skip: bool = False,
    include_aedt_environment_preflight: bool = True,
    frequency_hz: float = 5.8e9,
    max_passes: int = 1,
    pyaedt_module: Optional[Any] = None,
    stackup_module: Optional[Any] = None,
    import_module_func: ImportModuleFn = importlib.import_module,
) -> Dict[str, Any]:
    """Run a live-gated HFSS Terminal proof using PyAEDT ``Stackup3D`` layers.

    The default mode writes an honest skipped report and never imports PyAEDT or
    launches AEDT. ``preflight=True`` performs no-launch import/environment
    checks. ``allow_launch=True`` creates a throwaway Terminal HFSS project,
    builds a signal/dielectric/ground stackup, solves a single-pass setup,
    exports real HFSS results, releases the desktop, and audits cleanup.
    """

    report_path = canonical_report_path(report_path) if report_path is not None else None
    history_path = canonical_report_path(history_path) if history_path is not None else None
    output_dir = Path(output_dir).resolve()
    project_path = generated_smoke._project_path(output_dir, project_name)
    export_dir = output_dir / "hfss_results"
    build_plan = _stackup_terminal_build_plan(
        project_path=project_path,
        design_name=design_name,
        frequency_hz=frequency_hz,
        max_passes=max_passes,
        graphical=graphical,
    )
    _backfill_history_from_existing_report(report_path, history_path)
    report: Dict[str, Any] = {
        "success": True,
        "status": "started",
        "started_at": _now_iso(),
        "tool": "hfss_stackup_terminal_smoke",
        "mode": "live" if allow_launch else "preflight" if preflight else "skipped",
        "allow_launch": bool(allow_launch),
        "preflight_requested": bool(preflight),
        "graphical": bool(graphical),
        "version": str(version or ""),
        "project_name": project_path.name,
        "project_path": str(project_path),
        "history_path": str(history_path) if history_path is not None else "",
        "design_name": design_name,
        "output_dir": str(output_dir),
        "export_dir": str(export_dir),
        "frequency_hz": float(frequency_hz),
        "max_passes": int(max_passes),
        "stackup_build_plan": build_plan,
        "stackup_build_plan_validation": _validate_stackup_terminal_build_plan(build_plan),
        "keep_project": bool(keep_project),
        "allow_unavailable_license_feature": bool(allow_unavailable_license_feature),
        "cleanup": generated_smoke._empty_cleanup_report(),
        "execution": {"attempted": False},
        "export_check": {"attempted": False, "success": False, "exported_files": []},
    }

    hfss = None
    launched = False
    try:
        if preflight and not allow_launch:
            stackup_preflight = _run_stackup_terminal_preflight(
                output_dir=output_dir,
                project_path=project_path,
                report_path=report_path,
                version=version,
                include_aedt_environment_preflight=include_aedt_environment_preflight,
                frequency_hz=frequency_hz,
                max_passes=max_passes,
                design_name=design_name,
                graphical=graphical,
                pyaedt_module=pyaedt_module,
                stackup_module=stackup_module,
                import_module_func=import_module_func,
            )
            report["stackup_preflight"] = stackup_preflight
            if not stackup_preflight.get("success"):
                report.update(
                    {
                        "success": False,
                        "status": "preflight_failed" if preflight and not allow_launch else "live_preflight_failed",
                        "reason": "stackup_terminal_preflight_checks_failed",
                        "message": "HFSS Stackup3D Terminal preflight failed before any AEDT launch.",
                        "preflight_errors": stackup_preflight.get("errors", []),
                    }
                )
                return _finalize_report(report, report_path)

            report.update(
                {
                    "success": True,
                    "status": "preflight_passed",
                    "reason": "live_hfss_not_enabled_after_stackup_preflight",
                    "message": "HFSS Stackup3D Terminal preflight passed without launching AEDT.",
                }
            )
            return _finalize_report(report, report_path)

        if not allow_launch:
            report.update(
                {
                    "success": not fail_on_skip,
                    "status": "skipped",
                    "reason": "live_hfss_not_enabled",
                    "message": (
                        "HFSS Stackup3D Terminal live proof was not launched. "
                        "Pass --preflight for no-launch checks or --allow-launch to solve in AEDT/HFSS."
                    ),
                }
            )
            if fail_on_skip:
                report["message"] = "Live HFSS launch was required but --allow-launch was not provided."
            return _finalize_report(report, report_path)

        output_dir.mkdir(parents=True, exist_ok=True)
        before_processes = generated_smoke._hfss_processes() if check_processes else []
        report["cleanup"]["processes_before"] = before_processes
        process_probe_errors = generated_smoke._process_probe_errors(before_processes)
        if check_processes and process_probe_errors:
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_failed",
                    "reason": "hfss_process_probe_failed",
                    "message": (
                        "HFSS/AEDT process inspection failed before Stackup3D Terminal launch, "
                        "so AEDT was not started."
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
                        "Existing HFSS/AEDT processes were detected before launch, so the Stackup3D "
                        "Terminal live proof was not started. Close those sessions first, or pass "
                        "--allow-existing-hfss if cleanup ownership is acceptable for a supervised run."
                    ),
                }
            )
            return _finalize_report(report, report_path)

        stackup_preflight = _run_stackup_terminal_preflight(
            output_dir=output_dir,
            project_path=project_path,
            report_path=report_path,
            version=version,
            include_aedt_environment_preflight=include_aedt_environment_preflight,
            frequency_hz=frequency_hz,
            max_passes=max_passes,
            design_name=design_name,
            graphical=graphical,
            pyaedt_module=pyaedt_module,
            stackup_module=stackup_module,
            import_module_func=import_module_func,
        )
        report["stackup_preflight"] = stackup_preflight
        if not stackup_preflight.get("success"):
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_failed",
                    "reason": "stackup_terminal_preflight_checks_failed",
                    "message": "HFSS Stackup3D Terminal preflight failed before any AEDT launch.",
                    "preflight_errors": stackup_preflight.get("errors", []),
                }
            )
            return _finalize_report(report, report_path)
        license_gate = _live_license_feature_gate(
            stackup_preflight,
            allow_unavailable_license_feature=allow_unavailable_license_feature,
        )
        report["live_license_feature_gate"] = license_gate
        if license_gate.get("blocked"):
            report.update(
                {
                    "success": False,
                    "status": "live_preflight_blocked",
                    "reason": "license_feature_unavailable",
                    "message": (
                        "HFSS Stackup3D Terminal live launch was not started because the no-launch "
                        "PyAEDT license probe reported zero available electronics_desktop features."
                    ),
                    "preflight_errors": [license_gate],
                }
            )
            return _finalize_report(report, report_path)

        modules = _load_stackup_modules(
            pyaedt_module=pyaedt_module,
            stackup_module=stackup_module,
            import_module_func=import_module_func,
        )
        Hfss = modules["Hfss"]
        Stackup3D = modules["Stackup3D"]

        if not keep_project:
            report["cleanup"]["prelaunch_removed_artifacts"] = generated_smoke._safe_remove_project_artifacts(
                project_path,
                output_dir,
            )
        launch_kwargs: Dict[str, Any] = {
            "project": str(project_path),
            "design": design_name,
            "solution_type": "Terminal",
            "non_graphical": not graphical,
            "new_desktop": True,
            "close_on_exit": True,
        }
        if version:
            launch_kwargs["version"] = version
        report["launch_kwargs"] = dict(launch_kwargs)
        report["execution"] = {"attempted": True, "started_at": _now_iso(), "host_pid": os.getpid()}
        hfss = Hfss(**launch_kwargs)
        launched = True

        design_report = _create_stackup_terminal_design(
            hfss=hfss,
            Stackup3D=Stackup3D,
            frequency_hz=frequency_hz,
        )
        report["stackup_design"] = design_report
        setup_report = _create_and_solve_setup(
            hfss=hfss,
            setup_name=DEFAULT_SETUP_NAME,
            frequency_hz=frequency_hz,
            max_passes=max_passes,
        )
        report["setup"] = setup_report

        save_project = getattr(hfss, "save_project", None)
        if callable(save_project):
            report["save_project_result"] = save_project()

        export_dir.mkdir(parents=True, exist_ok=True)
        export_report = _export_hfss_results(hfss, export_dir)
        report["export_check"] = export_report
        if not export_report.get("success"):
            report.update(
                {
                    "success": False,
                    "status": "export_validation_failed",
                    "message": export_report.get("message", "HFSS Stackup3D Terminal proof did not export result files."),
                }
            )
        else:
            report.update(
                {
                    "success": True,
                    "status": "completed",
                    "message": "HFSS Stackup3D Terminal proof solved and exported real HFSS result files.",
                }
            )
        report["execution"]["finished_at"] = _now_iso()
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
        if launched:
            session_cleanup = live_smoke._cleanup_hfss_session(hfss)
            report["cleanup"]["session_cleanup"] = session_cleanup
            session_errors = session_cleanup.get("cleanup_errors") if isinstance(session_cleanup, Mapping) else []
            if session_errors:
                report["cleanup"]["cleanup_errors"].extend(str(error) for error in session_errors)
                if report.get("success"):
                    report.update(
                        {
                            "success": False,
                            "status": "cleanup_failed",
                            "message": "HFSS Stackup3D Terminal session cleanup reported errors.",
                        }
                    )
            generated_smoke._finish_live_cleanup(
                report,
                project_path,
                output_dir,
                keep_project=keep_project,
                check_processes=check_processes,
            )
        _finalize_report(report, report_path)
    return report


def _run_stackup_terminal_preflight(
    *,
    output_dir: Path,
    project_path: Path,
    report_path: Optional[Path],
    version: Optional[str],
    include_aedt_environment_preflight: bool,
    frequency_hz: float,
    max_passes: int,
    design_name: str,
    graphical: bool,
    pyaedt_module: Optional[Any],
    stackup_module: Optional[Any],
    import_module_func: ImportModuleFn,
) -> Dict[str, Any]:
    build_plan = _stackup_terminal_build_plan(
        project_path=project_path,
        design_name=design_name,
        frequency_hz=frequency_hz,
        max_passes=max_passes,
        graphical=graphical,
    )
    build_plan_validation = _validate_stackup_terminal_build_plan(build_plan)
    preflight: Dict[str, Any] = {
        "success": True,
        "checks": list(build_plan_validation["checks"]),
        "warnings": list(build_plan_validation["warnings"]),
        "errors": list(build_plan_validation["errors"]),
        "diagnostics": {},
        "stackup_build_plan": build_plan,
        "stackup_build_plan_validation": build_plan_validation,
    }
    if include_aedt_environment_preflight and pyaedt_module is None:
        environment_preflight = generated_smoke._live_run_preflight(
            version=version,
            output_dir=output_dir,
            project_path=project_path,
            report_path=report_path,
        )
        preflight["diagnostics"]["aedt_environment"] = environment_preflight
        _add_check(
            preflight,
            "aedt_environment_preflight",
            bool(environment_preflight.get("success")),
            "AEDT/PyAEDT environment preflight passed without launching AEDT."
            if environment_preflight.get("success")
            else "AEDT/PyAEDT environment preflight failed before any launch.",
            errors=environment_preflight.get("errors", []),
            warnings=environment_preflight.get("warnings", []),
        )

    for probe in generated_smoke._writable_path_probes(output_dir=output_dir, report_path=report_path):
        _add_check(
            preflight,
            str(probe.get("name", "path_writable")),
            bool(probe.get("success")),
            str(probe.get("message", "Writable path probe finished.")),
            severity=str(probe.get("severity", "error")),
            **{key: value for key, value in probe.items() if key not in {"name", "success", "message", "severity"}},
        )

    _add_check(
        preflight,
        "project_path_inside_output_dir",
        generated_smoke._is_relative_to(project_path.resolve(), output_dir.resolve()),
        "HFSS Stackup3D Terminal project path is inside the output directory."
        if generated_smoke._is_relative_to(project_path.resolve(), output_dir.resolve())
        else "HFSS Stackup3D Terminal project path escapes the output directory.",
        project_path=str(project_path),
        output_dir=str(output_dir),
    )
    license_env = generated_smoke._license_environment_summary()
    preflight["diagnostics"]["license_environment"] = license_env
    _add_check(
        preflight,
        "license_environment_hint_present",
        bool(license_env),
        "Ansys license-server environment variables are present."
        if license_env
        else "No Ansys license-server environment variables were found; live launch may still fail at checkout.",
        severity="warning",
        license_environment=license_env,
    )

    try:
        modules = _load_stackup_modules(
            pyaedt_module=pyaedt_module,
            stackup_module=stackup_module,
            import_module_func=import_module_func,
        )
    except Exception as exc:
        preflight["diagnostics"]["module_import_error"] = str(exc)
        _add_check(
            preflight,
            "stackup_terminal_modules_importable",
            False,
            f"HFSS Stackup3D Terminal modules could not be imported: {exc}",
        )
    else:
        preflight["diagnostics"]["modules"] = {
            "pyaedt": _module_summary(modules["pyaedt_module"]),
            "stackup": _module_summary(modules["stackup_module"]),
        }
        _add_check(preflight, "pyaedt_hfss_class_callable", True, "ansys.aedt.core.Hfss is callable.")
        _add_check(preflight, "stackup3d_class_callable", True, "PyAEDT Stackup3D is callable.")

    preflight["success"] = not preflight["errors"]
    return preflight


def _load_stackup_modules(
    *,
    pyaedt_module: Optional[Any],
    stackup_module: Optional[Any],
    import_module_func: ImportModuleFn,
) -> Dict[str, Any]:
    pyaedt = pyaedt_module if pyaedt_module is not None else import_module_func("ansys.aedt.core")
    stackup = stackup_module if stackup_module is not None else import_module_func(STACKUP_MODULE_NAME)
    Hfss = getattr(pyaedt, "Hfss", None)
    Stackup3D = getattr(stackup, "Stackup3D", None)
    if not callable(Hfss):
        raise RuntimeError("ansys.aedt.core.Hfss is not callable.")
    if not callable(Stackup3D):
        raise RuntimeError(f"{STACKUP_MODULE_NAME}.Stackup3D is not callable.")
    return {"pyaedt_module": pyaedt, "stackup_module": stackup, "Hfss": Hfss, "Stackup3D": Stackup3D}


def _live_license_feature_gate(
    stackup_preflight: Mapping[str, Any],
    *,
    allow_unavailable_license_feature: bool,
) -> Dict[str, Any]:
    gate: Dict[str, Any] = {
        "checked": False,
        "blocked": False,
        "allow_unavailable_license_feature": bool(allow_unavailable_license_feature),
        "feature": "electronics_desktop",
        "message": "License feature availability was not conclusively checked.",
    }
    diagnostics = stackup_preflight.get("diagnostics") if isinstance(stackup_preflight.get("diagnostics"), Mapping) else {}
    environment = diagnostics.get("aedt_environment") if isinstance(diagnostics.get("aedt_environment"), Mapping) else {}
    environment_diagnostics = environment.get("diagnostics") if isinstance(environment.get("diagnostics"), Mapping) else {}
    probe = (
        environment_diagnostics.get("license_feature_probe")
        if isinstance(environment_diagnostics.get("license_feature_probe"), Mapping)
        else {}
    )
    if not probe:
        return gate

    gate["checked"] = True
    gate["probe"] = generated_smoke._json_safe(probe)
    gate["completed"] = bool(probe.get("completed"))
    available_count = _coerce_int(probe.get("available_count"))
    if available_count is not None:
        gate["available_count"] = available_count
    if not probe.get("completed"):
        gate["message"] = "License feature probe did not complete; live launch is not blocked by this gate."
        return gate
    if available_count is None:
        gate["message"] = "License feature probe completed but did not return a numeric availability count."
        return gate
    if available_count <= 0:
        gate["blocked"] = not allow_unavailable_license_feature
        gate["reason"] = "license_feature_unavailable"
        gate["message"] = (
            "No electronics_desktop license features are reported as available."
            if gate["blocked"]
            else "No electronics_desktop license features are reported, but the explicit override allows live launch."
        )
        return gate
    gate["message"] = f"PyAEDT reported {available_count} available electronics_desktop license feature(s)."
    return gate


def _coerce_int(value: Any) -> Optional[int]:
    try:
        if isinstance(value, bool):
            return int(value)
        if value is not None and str(value).strip() != "":
            return int(value)
    except (TypeError, ValueError):
        return None
    return None


def _coerce_float(value: Any) -> Optional[float]:
    try:
        if isinstance(value, bool):
            return float(value)
        if value is not None and str(value).strip() != "":
            return float(value)
    except (TypeError, ValueError):
        return None
    return None


def _stackup_terminal_build_plan(
    *,
    project_path: Path,
    design_name: str,
    frequency_hz: float,
    max_passes: int,
    graphical: bool,
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "solver": "hfss",
        "modeler": "Stackup3D",
        "solution_type": "Terminal",
        "project_name": Path(project_path).name,
        "project_path": str(project_path),
        "design_name": str(design_name),
        "non_graphical": not bool(graphical),
        "frequency_hz": float(frequency_hz),
        "frequency_expr": _frequency_ghz_string(frequency_hz),
        "max_passes": int(max(1, max_passes)),
        "units": {"length": "mm", "frequency": "Hz"},
        "layers": [
            dict(STACKUP_GROUND_LAYER),
            dict(STACKUP_DIELECTRIC_LAYER),
            dict(STACKUP_SIGNAL_LAYER),
        ],
        "patch": dict(STACKUP_PATCH),
        "port": dict(STACKUP_PORT),
        "setup": {
            "name": DEFAULT_SETUP_NAME,
            "setup_type": "HFSSDriven",
            "frequency": _frequency_ghz_string(frequency_hz),
            "maximum_passes": int(max(1, max_passes)),
            "minimum_passes": 1,
            "minimum_converged_passes": 1,
            "save_fields": False,
        },
    }


def _validate_stackup_terminal_build_plan(build_plan: Mapping[str, Any]) -> Dict[str, Any]:
    validation: Dict[str, Any] = {
        "success": False,
        "checks": [],
        "warnings": [],
        "errors": [],
    }

    def add_check(name: str, success: bool, message: str, *, severity: str = "error", **details: Any) -> None:
        check = {"name": name, "success": bool(success), "severity": severity, "message": message}
        check.update({key: generated_smoke._json_safe(value) for key, value in details.items()})
        validation["checks"].append(check)
        if success:
            return
        if severity == "warning":
            validation["warnings"].append(check)
        else:
            validation["errors"].append(check)

    if not isinstance(build_plan, Mapping):
        add_check(
            "stackup_build_plan_mapping",
            False,
            "Stackup3D Terminal build plan must be a mapping.",
        )
        return validation

    layers = [item for item in _as_iterable(build_plan.get("layers")) if isinstance(item, Mapping)]
    layer_kinds = [str(layer.get("kind") or "").strip() for layer in layers]
    layer_names = [str(layer.get("name") or "").strip() for layer in layers]
    layer_name_set = {name for name in layer_names if name}
    layer_kind_by_name = {name: kind for name, kind in zip(layer_names, layer_kinds) if name}
    frequency_hz = _coerce_float(build_plan.get("frequency_hz"))
    frequency_expr = str(build_plan.get("frequency_expr") or "").strip()
    expected_frequency_expr = _frequency_ghz_string(frequency_hz) if frequency_hz is not None else ""
    max_passes = _coerce_int(build_plan.get("max_passes"))
    units = build_plan.get("units") if isinstance(build_plan.get("units"), Mapping) else {}
    patch = build_plan.get("patch") if isinstance(build_plan.get("patch"), Mapping) else {}
    port = build_plan.get("port") if isinstance(build_plan.get("port"), Mapping) else {}
    port_reference_layer = str(port.get("reference_layer") or "").strip()
    port_reference_exists = bool(port_reference_layer and port_reference_layer in layer_name_set)
    port_reference_kind = layer_kind_by_name.get(port_reference_layer, "")
    setup = build_plan.get("setup") if isinstance(build_plan.get("setup"), Mapping) else {}
    setup_maximum_passes = _coerce_int(setup.get("maximum_passes"))
    setup_minimum_passes = _coerce_int(setup.get("minimum_passes"))
    setup_minimum_converged_passes = _coerce_int(setup.get("minimum_converged_passes"))

    add_check(
        "stackup_build_plan_solution_type",
        str(build_plan.get("solution_type") or "") == "Terminal",
        "Stackup3D Terminal build plan uses HFSS Terminal solution type.",
        solution_type=build_plan.get("solution_type"),
    )
    add_check(
        "stackup_build_plan_units_declared",
        str(units.get("length") or "").strip().lower() == "mm"
        and str(units.get("frequency") or "").strip().lower() == "hz",
        "Stackup3D Terminal build plan must declare millimeter geometry and Hz frequency units.",
        units=units,
    )
    add_check(
        "stackup_build_plan_frequency_positive",
        frequency_hz is not None and frequency_hz > 0,
        "Stackup3D Terminal build frequency must be positive.",
        frequency_hz=build_plan.get("frequency_hz"),
    )
    add_check(
        "stackup_build_plan_frequency_expression_matches_hz",
        frequency_hz is not None and frequency_hz > 0 and frequency_expr == expected_frequency_expr,
        "Stackup3D Terminal frequency expression must be derived from the Hz build-plan frequency.",
        frequency_hz=build_plan.get("frequency_hz"),
        frequency_expr=build_plan.get("frequency_expr"),
        expected_frequency_expr=expected_frequency_expr,
    )
    add_check(
        "stackup_build_plan_layer_topology",
        layer_kinds == ["ground", "dielectric", "signal"],
        "Stackup3D Terminal build plan must contain ground, dielectric, and signal layers in order.",
        layer_kinds=layer_kinds,
    )
    add_check(
        "stackup_build_plan_layer_names_unique",
        len(layer_names) == len(layer_name_set) and len(layer_names) == len(layers),
        "Stackup3D Terminal layer names must be present and unique.",
        layer_names=layer_names,
    )
    for layer in layers:
        layer_name = str(layer.get("name") or "").strip()
        thickness = _coerce_float(layer.get("thickness_mm"))
        add_check(
            f"stackup_build_plan_layer_thickness_positive:{layer_name or 'unnamed'}",
            thickness is not None and thickness > 0,
            "Stackup3D Terminal layer thickness must be positive.",
            layer=layer_name,
            thickness_mm=layer.get("thickness_mm"),
        )
        add_check(
            f"stackup_build_plan_layer_material_present:{layer_name or 'unnamed'}",
            bool(str(layer.get("material") or "").strip()),
            "Stackup3D Terminal layer material must be explicit.",
            layer=layer_name,
            material=layer.get("material"),
        )
    add_check(
        "stackup_build_plan_patch_dimensions_positive",
        _coerce_float(patch.get("length_mm")) is not None
        and _coerce_float(patch.get("length_mm")) > 0
        and _coerce_float(patch.get("width_mm")) is not None
        and _coerce_float(patch.get("width_mm")) > 0,
        "Stackup3D Terminal patch dimensions must be positive.",
        patch=patch,
    )
    add_check(
        "stackup_build_plan_port_name_present",
        bool(str(port.get("name") or "").strip()),
        "Stackup3D Terminal port name must be explicit.",
        port=port,
    )
    add_check(
        "stackup_build_plan_port_type_lumped",
        str(port.get("type") or "").strip().lower() == "lumped",
        "Stackup3D Terminal port must be a lumped terminal port.",
        port=port,
    )
    add_check(
        "stackup_build_plan_port_reference_layer_exists",
        port_reference_exists,
        "Stackup3D Terminal port must reference an existing layer.",
        port=port,
        layer_names=sorted(layer_name_set),
    )
    add_check(
        "stackup_build_plan_port_reference_layer_is_ground",
        (not port_reference_layer or not port_reference_exists) or port_reference_kind == "ground",
        "Stackup3D Terminal lumped port reference layer must be the ground layer when it exists.",
        port=port,
        reference_layer_kind=port_reference_kind,
    )
    add_check(
        "stackup_build_plan_setup_type_hfss_driven",
        str(setup.get("setup_type") or "") == "HFSSDriven",
        "Stackup3D Terminal setup must use the HFSSDriven setup type.",
        setup=setup,
    )
    add_check(
        "stackup_build_plan_setup_matches_frequency",
        str(setup.get("frequency") or "") == str(build_plan.get("frequency_expr") or ""),
        "Stackup3D Terminal setup frequency must match the build-plan frequency expression.",
        setup_frequency=setup.get("frequency"),
        frequency_expr=build_plan.get("frequency_expr"),
    )
    add_check(
        "stackup_build_plan_setup_passes_positive",
        max_passes is not None and max_passes >= 1 and setup_maximum_passes == max_passes,
        "Stackup3D Terminal setup maximum pass count must be positive and match the build plan.",
        max_passes=build_plan.get("max_passes"),
        setup_maximum_passes=setup.get("maximum_passes"),
    )
    add_check(
        "stackup_build_plan_setup_pass_contract",
        max_passes is not None
        and max_passes >= 1
        and setup_maximum_passes == max_passes
        and setup_minimum_passes == 1
        and setup_minimum_converged_passes == 1
        and setup_minimum_passes <= setup_minimum_converged_passes <= setup_maximum_passes
        and setup.get("save_fields") is False,
        "Stackup3D Terminal setup pass contract must be deterministic and no-field-save for smoke validation.",
        max_passes=build_plan.get("max_passes"),
        setup_maximum_passes=setup.get("maximum_passes"),
        setup_minimum_passes=setup.get("minimum_passes"),
        setup_minimum_converged_passes=setup.get("minimum_converged_passes"),
        save_fields=setup.get("save_fields"),
    )
    validation["success"] = not validation["errors"]
    return validation


def _create_stackup_terminal_design(*, hfss: Any, Stackup3D: Any, frequency_hz: float) -> Dict[str, Any]:
    stackup = Stackup3D(hfss, frequency_hz)
    ground = _call_required(
        stackup,
        "add_ground_layer",
        STACKUP_GROUND_LAYER["name"],
        material=STACKUP_GROUND_LAYER["material"],
        thickness=STACKUP_GROUND_LAYER["thickness_mm"],
        fill_material=STACKUP_GROUND_LAYER["fill_material"],
    )
    dielectric = _call_required(
        stackup,
        "add_dielectric_layer",
        STACKUP_DIELECTRIC_LAYER["name"],
        thickness=STACKUP_DIELECTRIC_LAYER["thickness_mm"],
        material=STACKUP_DIELECTRIC_LAYER["material"],
    )
    signal = _call_required(
        stackup,
        "add_signal_layer",
        STACKUP_SIGNAL_LAYER["name"],
        material=STACKUP_SIGNAL_LAYER["material"],
        thickness=STACKUP_SIGNAL_LAYER["thickness_mm"],
        fill_material=STACKUP_SIGNAL_LAYER["fill_material"],
    )
    patch = _call_required(
        signal,
        "add_patch",
        patch_length=STACKUP_PATCH["length_mm"],
        patch_width=STACKUP_PATCH["width_mm"],
        patch_name=STACKUP_PATCH["name"],
    )
    resize_result = _call_required(stackup, "resize_around_element", patch)
    port = _call_required(patch, "create_lumped_port", ground, port_name=STACKUP_PORT["name"])
    if port is False or port is None:
        raise RuntimeError("Stackup3D Patch.create_lumped_port did not return a port object.")
    return {
        "frequency_hz": float(frequency_hz),
        "layers": {
            "ground": _object_name(ground),
            "dielectric": _object_name(dielectric),
            "signal": _object_name(signal),
        },
        "patch": _object_name(patch),
        "port": _object_name(port),
        "resize_result": generated_smoke._json_safe(resize_result),
    }


def _create_and_solve_setup(*, hfss: Any, setup_name: str, frequency_hz: float, max_passes: int) -> Dict[str, Any]:
    create_setup = getattr(hfss, "create_setup", None)
    if not callable(create_setup):
        raise RuntimeError("HFSS object does not expose create_setup.")
    setup = create_setup(name=setup_name, setup_type="HFSSDriven")
    setup_actual_name = str(getattr(setup, "name", setup_name))
    props = getattr(setup, "props", None)
    if props is not None:
        props["Frequency"] = _frequency_ghz_string(frequency_hz)
        props["MaximumPasses"] = int(max(1, max_passes))
        props["MinimumPasses"] = 1
        props["MinimumConvergedPasses"] = 1
        props["SaveFields"] = False
    update = getattr(setup, "update", None)
    update_result = update() if callable(update) else None
    analyze_setup = getattr(hfss, "analyze_setup", None)
    if not callable(analyze_setup):
        raise RuntimeError("HFSS object does not expose analyze_setup.")
    solved = analyze_setup(setup_actual_name)
    if solved is False:
        raise RuntimeError(f"HFSS Stackup3D Terminal analysis failed for setup {setup_actual_name!r}.")
    return {
        "name": setup_actual_name,
        "frequency": _frequency_ghz_string(frequency_hz),
        "max_passes": int(max(1, max_passes)),
        "update_result": generated_smoke._json_safe(update_result),
        "analyze_result": generated_smoke._json_safe(solved),
    }


def _export_hfss_results(hfss: Any, export_dir: Path) -> Dict[str, Any]:
    export_results = getattr(hfss, "export_results", None)
    if not callable(export_results):
        raise RuntimeError("HFSS object does not expose export_results.")
    generic_exports = export_results(export_folder=str(export_dir))
    returned_existing = _existing_export_paths(_as_iterable(generic_exports))
    scanned_existing = [str(path) for path in sorted(export_dir.rglob("*")) if path.is_file()]
    exported_files = sorted(set(returned_existing + scanned_existing))
    return {
        "attempted": True,
        "success": bool(exported_files),
        "generic_exports": generated_smoke._json_safe(generic_exports),
        "exported_files": exported_files,
        "message": "HFSS exported result files." if exported_files else "HFSS export_results returned no existing files.",
    }


def _existing_export_paths(paths: Iterable[Any]) -> List[str]:
    existing: List[str] = []
    for path in paths:
        try:
            candidate = Path(str(path))
        except Exception:
            continue
        if candidate.is_file():
            existing.append(str(candidate))
    return existing


def _as_iterable(value: Any) -> Iterable[Any]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (str, Path)):
        return [value]
    if isinstance(value, Mapping):
        return value.values()
    try:
        return list(value)
    except TypeError:
        return [value]


def _call_required(obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    method = getattr(obj, method_name, None)
    if not callable(method):
        raise RuntimeError(f"{type(obj).__name__} does not expose {method_name}.")
    return method(*args, **kwargs)


def _object_name(value: Any) -> str:
    return str(getattr(value, "name", value))


def _frequency_ghz_string(frequency_hz: float) -> str:
    return f"{float(frequency_hz) / 1.0e9:g}GHz"


def _add_check(preflight: Dict[str, Any], name: str, success: bool, message: str, *, severity: str = "error", **details: Any) -> None:
    check = {"name": name, "success": bool(success), "severity": severity, "message": message}
    check.update({key: generated_smoke._json_safe(value) for key, value in details.items()})
    preflight["checks"].append(check)
    if success:
        return
    if severity == "warning":
        preflight["warnings"].append(check)
    else:
        preflight["errors"].append(check)


def _module_summary(module: Any) -> Dict[str, Any]:
    return {
        "repr": str(module),
        "file": str(getattr(module, "__file__", "")),
        "version": str(getattr(module, "__version__", "")),
    }


def _load_history(path: Path) -> Dict[str, Any]:
    try:
        payload = read_report(path)
    except FileNotFoundError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _backfill_history_from_existing_report(report_path: Optional[Path], history_path: Optional[Path]) -> Dict[str, Any]:
    if report_path is None or history_path is None:
        return {}
    report_path = preferred_report_path(report_path)
    if not report_path.is_file():
        return {}
    try:
        payload = read_report(report_path)
    except Exception:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    return _update_history(payload, history_path, report_path)


def _update_history(
    report: Mapping[str, Any],
    history_path: Optional[Path],
    source_report_path: Optional[Path],
    *,
    history_limit: int = 100,
) -> Dict[str, Any]:
    if history_path is None:
        return {}

    record = _history_record(report, source_report_path)
    history_path = canonical_report_path(history_path)
    existing = _load_history(history_path)
    existing_records = existing.get("records") if isinstance(existing.get("records"), list) else []
    records = [dict(item) for item in existing_records if isinstance(item, Mapping)]
    identity = _history_identity(record)
    identities = {_history_identity(item) for item in records}
    if identity not in identities:
        records.append(record)
    records = records[-max(1, int(history_limit)) :]
    live_success_records = [item for item in records if _history_record_live_succeeded(item)]
    blocked_records = [item for item in records if item.get("status") == "live_preflight_blocked"]
    preflight_records = [item for item in records if item.get("status") == "preflight_passed"]
    license_checked_records = [item for item in records if item.get("license_probe_checked")]
    latest_license_record = license_checked_records[-1] if license_checked_records else {}
    history = {
        "schema_version": 1,
        "updated_at": _now_iso(),
        "source_report_path": str(source_report_path) if source_report_path is not None else "",
        "record_count": len(records),
        "preflight_passed_count": len(preflight_records),
        "live_blocked_count": len(blocked_records),
        "live_success_count": len(live_success_records),
        "license_probe_checked_count": len(license_checked_records),
        "latest_license_available_count": latest_license_record.get("license_available_count"),
        "latest_license_probe_completed": latest_license_record.get("license_probe_completed", False),
        "latest_record": record,
        "latest_live_block": blocked_records[-1] if blocked_records else {},
        "latest_live_success": live_success_records[-1] if live_success_records else {},
        "records": records,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(history_path, generated_smoke._json_safe(history))
    return history


def _history_record(report: Mapping[str, Any], source_report_path: Optional[Path]) -> Dict[str, Any]:
    cleanup = report.get("cleanup") if isinstance(report.get("cleanup"), Mapping) else {}
    execution = report.get("execution") if isinstance(report.get("execution"), Mapping) else {}
    export_check = report.get("export_check") if isinstance(report.get("export_check"), Mapping) else {}
    build_plan = report.get("stackup_build_plan") if isinstance(report.get("stackup_build_plan"), Mapping) else {}
    patch = build_plan.get("patch") if isinstance(build_plan.get("patch"), Mapping) else {}
    port = build_plan.get("port") if isinstance(build_plan.get("port"), Mapping) else {}
    license_gate = (
        report.get("live_license_feature_gate")
        if isinstance(report.get("live_license_feature_gate"), Mapping)
        else {}
    )
    license_probe = _license_feature_probe_from_report(report)
    license_available_count = _coerce_int(license_gate.get("available_count"))
    if license_available_count is None:
        license_available_count = _coerce_int(license_probe.get("available_count"))
    return {
        "started_at": str(report.get("started_at", "")),
        "finished_at": str(report.get("finished_at", "")),
        "status": str(report.get("status", "")),
        "success": bool(report.get("success")),
        "mode": str(report.get("mode", "")),
        "allow_launch": bool(report.get("allow_launch")),
        "preflight_requested": bool(report.get("preflight_requested")),
        "reason": str(report.get("reason", "")),
        "message": str(report.get("message", "")),
        "source_report_path": str(source_report_path) if source_report_path is not None else "",
        "build_plan_available": bool(build_plan),
        "stackup_layer_count": len(build_plan.get("layers", []) if isinstance(build_plan.get("layers"), list) else []),
        "stackup_patch_name": str(patch.get("name") or ""),
        "stackup_port_name": str(port.get("name") or ""),
        "stackup_frequency_expr": str(build_plan.get("frequency_expr") or ""),
        "execution_attempted": bool(execution.get("attempted")),
        "license_gate_checked": bool(license_gate.get("checked")),
        "license_gate_blocked": bool(license_gate.get("blocked")),
        "license_probe_checked": bool(license_probe),
        "license_probe_completed": bool(license_probe.get("completed")),
        "license_probe_source": str(license_probe.get("source", "")),
        "license_available_count": license_available_count,
        "cleanup_error_count": len(cleanup.get("cleanup_errors", []) if isinstance(cleanup.get("cleanup_errors"), list) else []),
        "processes_remaining_after_cleanup_count": len(
            cleanup.get("processes_remaining_after_cleanup", [])
            if isinstance(cleanup.get("processes_remaining_after_cleanup"), list)
            else []
        ),
        "project_stem_leftover_count": len(
            cleanup.get("project_stem_leftovers", []) if isinstance(cleanup.get("project_stem_leftovers"), list) else []
        ),
        "remaining_project_artifact_count": len(
            cleanup.get("remaining_project_artifacts", [])
            if isinstance(cleanup.get("remaining_project_artifacts"), list)
            else []
        ),
        "exported_file_count": len(
            export_check.get("exported_files", []) if isinstance(export_check.get("exported_files"), list) else []
        ),
    }


def _license_feature_probe_from_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    stackup_preflight = report.get("stackup_preflight") if isinstance(report.get("stackup_preflight"), Mapping) else {}
    diagnostics = (
        stackup_preflight.get("diagnostics") if isinstance(stackup_preflight.get("diagnostics"), Mapping) else {}
    )
    environment = diagnostics.get("aedt_environment") if isinstance(diagnostics.get("aedt_environment"), Mapping) else {}
    environment_diagnostics = environment.get("diagnostics") if isinstance(environment.get("diagnostics"), Mapping) else {}
    probe = (
        environment_diagnostics.get("license_feature_probe")
        if isinstance(environment_diagnostics.get("license_feature_probe"), Mapping)
        else {}
    )
    if not probe:
        return {}
    result = dict(probe)
    result["source"] = "stackup_preflight.aedt_environment.license_feature_probe"
    return result


def _history_identity(record: Mapping[str, Any]) -> str:
    return "|".join(
        str(record.get(key, ""))
        for key in ("started_at", "finished_at", "status", "reason", "execution_attempted")
    )


def _history_record_live_succeeded(record: Mapping[str, Any]) -> bool:
    return (
        bool(record.get("success"))
        and record.get("status") == "completed"
        and bool(record.get("allow_launch"))
        and bool(record.get("execution_attempted"))
        and int(record.get("exported_file_count") or 0) > 0
        and int(record.get("cleanup_error_count") or 0) == 0
        and int(record.get("processes_remaining_after_cleanup_count") or 0) == 0
        and int(record.get("project_stem_leftover_count") or 0) == 0
        and int(record.get("remaining_project_artifact_count") or 0) == 0
    )


def _finalize_report(report: Dict[str, Any], report_path: Optional[Path]) -> Dict[str, Any]:
    report["finished_at"] = report.get("finished_at") or _now_iso()
    raw_history_path = report.get("history_path")
    history_path = canonical_report_path(raw_history_path) if raw_history_path else None
    if history_path is not None:
        report["history_path"] = str(history_path)
    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(report_path, generated_smoke._json_safe(report))
    history = _update_history(report, history_path, report_path)
    if history:
        report["history_record_count"] = history.get("record_count", 0)
        report["history_live_success_count"] = history.get("live_success_count", 0)
        if report_path is not None:
            write_report(report_path, generated_smoke._json_safe(report))
    return report


def _retry_license_gate_from_stackup_report(stackup_report: Mapping[str, Any]) -> Dict[str, Any]:
    license_gate = (
        stackup_report.get("live_license_feature_gate")
        if isinstance(stackup_report.get("live_license_feature_gate"), Mapping)
        else {}
    )
    license_probe = _license_feature_probe_from_report(stackup_report)
    available_count = _coerce_int(license_gate.get("available_count"))
    if available_count is None:
        available_count = _coerce_int(license_probe.get("available_count"))

    gate: Dict[str, Any] = {
        "checked": bool(license_gate.get("checked")) or bool(license_probe),
        "ready": False,
        "feature": "electronics_desktop",
        "available_count": available_count,
        "source": str(license_probe.get("source") or ("live_license_feature_gate" if license_gate else "")),
        "probe_completed": bool(license_probe.get("completed")) if license_probe else bool(license_gate.get("completed")),
        "message": "Stackup3D Terminal retry license readiness was not conclusively checked.",
    }
    if license_gate:
        gate["live_license_feature_gate"] = generated_smoke._json_safe(license_gate)
    if license_probe:
        gate["probe"] = generated_smoke._json_safe(license_probe)

    if available_count is None:
        gate["reason"] = str(stackup_report.get("reason") or "license_feature_count_unknown")
        gate["message"] = "License probe did not return a numeric electronics_desktop availability count."
        return gate
    if available_count <= 0:
        gate["reason"] = "license_feature_unavailable"
        gate["message"] = "No electronics_desktop license features are reported as available."
        return gate

    gate["ready"] = True
    gate["message"] = f"PyAEDT reported {available_count} available electronics_desktop license feature(s)."
    return gate


def _stackup_terminal_retry_decision(
    report: Mapping[str, Any],
    *,
    stackup_report: Mapping[str, Any],
    retry_gate: Mapping[str, Any],
) -> Dict[str, Any]:
    live_requested = bool(report.get("allow_launch")) and not bool(report.get("preflight_only"))
    live_attempted = bool(report.get("live_attempted"))
    license_ready = bool(retry_gate.get("ready"))
    available_count = _coerce_int(retry_gate.get("available_count"))
    decision: Dict[str, Any] = {
        "schema_version": 1,
        "decided_at": _now_iso(),
        "live_requested": live_requested,
        "live_attempted": live_attempted,
        "live_success": bool(report.get("live_success")),
        "preflight_only": bool(report.get("preflight_only")),
        "license_checked": bool(retry_gate.get("checked")),
        "license_ready": license_ready,
        "license_available_count": available_count,
        "license_reason": str(retry_gate.get("reason") or ""),
        "license_message": str(retry_gate.get("message") or ""),
        "stackup_status": str(stackup_report.get("status") or ""),
        "stackup_reason": str(stackup_report.get("reason") or ""),
        "stackup_execution_attempted": bool(
            stackup_report.get("execution", {}).get("attempted")
            if isinstance(stackup_report.get("execution"), Mapping)
            else False
        ),
    }
    if bool(report.get("live_success")):
        decision.update(
            {
                "decision": "live_completed",
                "reason": "live_retry_completed",
                "message": "Stackup3D Terminal live retry completed successfully.",
            }
        )
    elif live_attempted:
        decision.update(
            {
                "decision": "live_attempted_not_successful",
                "reason": str(stackup_report.get("reason") or "live_retry_failed"),
                "message": str(stackup_report.get("message") or "Stackup3D Terminal live retry was attempted but did not complete successfully."),
            }
        )
    elif live_requested and not license_ready:
        decision.update(
            {
                "decision": "defer_before_launch",
                "reason": str(retry_gate.get("reason") or "license_not_ready"),
                "message": "Stackup3D Terminal live retry was not launched because license readiness was not green.",
            }
        )
    elif live_requested:
        decision.update(
            {
                "decision": "ready_to_launch",
                "reason": "license_ready",
                "message": "Stackup3D Terminal retry is ready to launch; allow-launch was requested.",
            }
        )
    elif license_ready:
        decision.update(
            {
                "decision": "ready_for_supervised_launch",
                "reason": "license_ready",
                "message": "Stackup3D Terminal retry is ready for a supervised live launch.",
            }
        )
    else:
        decision.update(
            {
                "decision": "not_ready_for_supervised_launch",
                "reason": str(retry_gate.get("reason") or "license_not_ready"),
                "message": "Stackup3D Terminal retry is not ready for live launch.",
            }
        )
    return decision


def _write_retry_report(report: Dict[str, Any], report_path: Optional[Path]) -> Dict[str, Any]:
    report["finished_at"] = report.get("finished_at") or _now_iso()
    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(report_path, generated_smoke._json_safe(report))
    return report


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "HFSS Stackup3D Terminal smoke validator")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--retry-report", type=Path, default=DEFAULT_RETRY_REPORT_PATH)
    parser.add_argument("--history-report", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--no-history-report", action="store_true", help="Do not update the cumulative Stackup3D smoke history.")
    parser.add_argument("--project-name", default=DEFAULT_PROJECT_NAME)
    parser.add_argument("--design-name", default=DEFAULT_DESIGN_NAME)
    parser.add_argument("--preflight", action="store_true", help="Run no-launch import/environment checks.")
    parser.add_argument(
        "--license-gated-retry",
        action="store_true",
        help="Write a retry-readiness report and only delegate to live solve when license readiness is green.",
    )
    parser.add_argument("--allow-launch", action="store_true", help="Launch AEDT/HFSS and run the live solve/export proof.")
    parser.add_argument("--graphical", action="store_true", help="Launch AEDT graphically instead of non-graphical mode.")
    parser.add_argument("--version", default=None, help="Optional AEDT version passed to PyAEDT Hfss.")
    parser.add_argument("--keep-project", action="store_true", help="Keep the throwaway HFSS project artifacts after the run.")
    parser.add_argument("--no-process-check", action="store_true", help="Disable HFSS/AEDT process ownership checks.")
    parser.add_argument("--allow-existing-hfss", action="store_true", help="Allow launch when preexisting HFSS/AEDT processes exist.")
    parser.add_argument(
        "--allow-unavailable-license-feature",
        action="store_true",
        help="Allow live launch even when the no-launch PyAEDT license probe reports zero available features.",
    )
    parser.add_argument("--fail-on-skip", action="store_true", help="Return failure when neither --preflight nor --allow-launch is used.")
    parser.add_argument(
        "--no-aedt-environment-preflight",
        action="store_true",
        help="Skip the slower AEDT installation/license preflight and only check imports and writable paths.",
    )
    parser.add_argument("--frequency-hz", type=float, default=5.8e9)
    parser.add_argument("--max-passes", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    if args.license_gated_retry:
        report = run_hfss_stackup_terminal_license_gated_retry(
            output_dir=args.output_dir,
            report_path=args.retry_report,
            stackup_report_path=args.report,
            history_path=None if args.no_history_report else args.history_report,
            allow_launch=args.allow_launch,
            preflight_only=args.preflight,
            graphical=args.graphical,
            version=args.version,
            project_name=args.project_name,
            design_name=args.design_name,
            keep_project=args.keep_project,
            check_processes=not args.no_process_check,
            allow_existing_hfss=args.allow_existing_hfss,
            include_aedt_environment_preflight=not args.no_aedt_environment_preflight,
            frequency_hz=args.frequency_hz,
            max_passes=max(1, int(args.max_passes)),
        )
        print(dump_yaml(generated_smoke._json_safe(report)), end="")
        return 0 if report.get("success") else 1

    report = run_hfss_stackup_terminal_smoke(
        output_dir=args.output_dir,
        report_path=args.report,
        history_path=None if args.no_history_report else args.history_report,
        allow_launch=args.allow_launch,
        preflight=args.preflight,
        graphical=args.graphical,
        version=args.version,
        project_name=args.project_name,
        design_name=args.design_name,
        keep_project=args.keep_project,
        check_processes=not args.no_process_check,
        allow_existing_hfss=args.allow_existing_hfss,
        allow_unavailable_license_feature=args.allow_unavailable_license_feature,
        fail_on_skip=args.fail_on_skip,
        include_aedt_environment_preflight=not args.no_aedt_environment_preflight,
        frequency_hz=args.frequency_hz,
        max_passes=args.max_passes,
    )
    print(dump_yaml(generated_smoke._json_safe(report)), end="")
    return 0 if report.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
