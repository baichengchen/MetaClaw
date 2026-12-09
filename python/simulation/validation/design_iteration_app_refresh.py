from __future__ import annotations

import argparse
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from metaclaw_core.yaml_io import read_yaml, dumps as dump_yaml
from simulation.validation.report_storage import canonical_report_path, preferred_report_path, is_report_path, read_report, write_report
from typing import Any, Dict, Iterable, List, Mapping, Optional


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "design_iteration_app_refresh_latest.yaml"
DEFAULT_OBJECTIVE = (
    "Run the app-backed MetaClaw design loop and refresh HFSS compact-summary validation before UI consumption."
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _read_json(path: Path) -> Any:
    try:
        return read_report(path) if is_report_path(path) else read_yaml(path)
    except Exception:
        return {}


@contextmanager
def _temporary_project_root(app_module: Any, project_root: Path) -> Iterable[None]:
    previous = getattr(app_module, "PROJECT_ROOT", None)
    app_module.PROJECT_ROOT = Path(project_root)
    try:
        yield
    finally:
        if previous is not None:
            app_module.PROJECT_ROOT = previous


def _add_check(
    checks: List[Dict[str, Any]],
    name: str,
    success: bool,
    *,
    message: str = "",
    value: Any = None,
) -> None:
    check: Dict[str, Any] = {"name": name, "success": bool(success)}
    if message:
        check["message"] = message
    if value is not None:
        check["value"] = _json_safe(value)
    checks.append(check)


def _write_report(payload: Mapping[str, Any], report_path: Path) -> Path:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    return write_report(report_path, _json_safe(payload))


def run_design_iteration_app_refresh(
    *,
    project_root: Path = REPO_ROOT,
    report_path: Optional[Path] = None,
    objective: str = DEFAULT_OBJECTIVE,
    max_iterations: int = 1,
) -> Dict[str, Any]:
    """Run the real app-backed design-loop action and validate HFSS summary refresh evidence."""

    project_root = Path(project_root)
    report_path = canonical_report_path(report_path) if report_path is not None else project_root / ".metaclaw" / "validation" / DEFAULT_REPORT_PATH.name
    objective = str(objective or DEFAULT_OBJECTIVE).strip() or DEFAULT_OBJECTIVE
    max_iterations = max(1, int(max_iterations or 1))
    logs: List[str] = []
    phases: List[Dict[str, Any]] = []
    result: Dict[str, Any] = {}
    exception_payload: Dict[str, Any] = {}

    def phase_cb(phase: str, detail: str, progress: float) -> None:
        phases.append({"phase": str(phase), "detail": str(detail), "progress": float(progress)})

    params: Dict[str, Any] = {
        "objective": objective,
        "max_iterations": str(max_iterations),
        "verify_hfss_summary": "true",
    }

    try:
        import app as app_module

        with _temporary_project_root(app_module, project_root):
            result = app_module._run_design_iteration_loop_job(params, logs.append, phase_cb)
    except Exception as exc:
        exception_payload = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

    state_path = project_root / ".metaclaw" / "runtime" / "design_iteration_state.yaml"
    validation_artifact_path = (
        project_root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_validation_latest.yaml"
    )
    validation_artifact_path = preferred_report_path(validation_artifact_path)
    state = _read_json(state_path)
    validation_artifact = _read_json(validation_artifact_path)
    verification = result.get("hfss_compact_summary_verification") if isinstance(result, Mapping) else {}
    if not isinstance(verification, Mapping):
        verification = {}
    state_verification = state.get("hfss_compact_summary_verification") if isinstance(state, Mapping) else {}
    if not isinstance(state_verification, Mapping):
        state_verification = {}

    checks: List[Dict[str, Any]] = []
    _add_check(checks, "app_job_completed_without_exception", not exception_payload, value=exception_payload or None)
    _add_check(checks, "app_job_success", bool(result.get("success")) if isinstance(result, Mapping) else False)
    _add_check(checks, "verification_attempted", bool(verification.get("attempted")))
    _add_check(checks, "verification_success", bool(verification.get("success")), value=verification.get("errors"))
    _add_check(checks, "state_file_exists", state_path.is_file(), message=str(state_path))
    _add_check(checks, "state_verification_success", bool(state_verification.get("success")))
    _add_check(checks, "validation_artifact_exists", validation_artifact_path.is_file(), message=str(validation_artifact_path))
    _add_check(
        checks,
        "validation_artifact_success",
        isinstance(validation_artifact, Mapping) and bool(validation_artifact.get("success")),
        value=validation_artifact.get("errors") if isinstance(validation_artifact, Mapping) else None,
    )
    _add_check(
        checks,
        "validation_artifact_errors_empty",
        isinstance(validation_artifact, Mapping)
        and isinstance(validation_artifact.get("errors"), list)
        and not validation_artifact.get("errors"),
    )

    errors = [str(check["name"]) for check in checks if not check.get("success")]
    success = not errors
    report: Dict[str, Any] = {
        "tool": "design_iteration_app_refresh",
        "success": success,
        "status": "completed" if success else "failed",
        "created_at": _now_iso(),
        "project_root": str(project_root),
        "report_path": str(report_path),
        "objective": objective,
        "max_iterations": max_iterations,
        "app_params": params,
        "state_file": str(state_path),
        "validation_artifact_path": str(validation_artifact_path),
        "design_iteration_handoff_file": str(result.get("handoff_file", "")) if isinstance(result, Mapping) else "",
        "design_iteration_research_handoff_file": str(result.get("research_handoff_file", "")) if isinstance(result, Mapping) else "",
        "design_iteration_result_file": str(result.get("result_file", "")) if isinstance(result, Mapping) else "",
        "hfss_compact_summary_verification": dict(verification),
        "hfss_compact_summary_validation": (
            state.get("hfss_compact_summary_validation", {}) if isinstance(state, Mapping) else {}
        ),
        "validation_artifact": {
            "success": validation_artifact.get("success") if isinstance(validation_artifact, Mapping) else False,
            "check_count": validation_artifact.get("check_count") if isinstance(validation_artifact, Mapping) else 0,
            "errors": validation_artifact.get("errors") if isinstance(validation_artifact, Mapping) else ["missing"],
        },
        "checks": checks,
        "errors": errors,
        "logs": logs,
        "phases": phases,
        "exception": exception_payload,
        "message": (
            "App-backed design loop refreshed HFSS compact-summary validation."
            if success
            else "App-backed design-loop refresh did not prove a valid HFSS compact-summary validation artifact."
        ),
    }
    _write_report(report, report_path)
    return report


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "Validate app-backed design-loop HFSS summary refresh.")
    parser.add_argument("--project-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--objective", default=DEFAULT_OBJECTIVE)
    parser.add_argument("--iterations", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_design_iteration_app_refresh(
        project_root=args.project_root,
        report_path=args.report,
        objective=args.objective,
        max_iterations=args.iterations,
    )
    print(dump_yaml(_json_safe(report)), end="")
    return 0 if report.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
