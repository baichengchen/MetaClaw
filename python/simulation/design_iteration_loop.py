from __future__ import annotations

from metaclaw_core import yaml_io
from datetime import datetime, timezone
from pathlib import Path
from simulation.validation.report_storage import is_report_path, preferred_report_path, read_report
from typing import Any, Callable, Dict, List, Mapping, Optional


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
METACLAW_DIR = REPO_ROOT / ".metaclaw"
RUNTIME_DIR = METACLAW_DIR / "runtime"
HANDOFF_DIR = METACLAW_DIR / "handoffs"
LATEST_STATE_FILE = RUNTIME_DIR / "design_iteration_state.yaml"
DEFAULT_MAX_ITERATIONS = 3
DEFAULT_OBJECTIVE = (
    "Turn MetaClaw into a production conversational simulation planner with "
    "transparent design iteration, material grounding, solver adapters, and "
    "student-friendly workflows."
)
STACKUP_OFFLINE_FIXTURE_ACTION = (
    "Expand offline packaged-object, body/tissue, and material-grid regression fixtures while Stackup3D "
    "license is unavailable."
)
STACKUP_ADDITIONAL_OFFLINE_FIXTURE_ACTION = (
    "Add the next offline regression fixture for dynamic body/packaging scenarios while Stackup3D license "
    "remains unavailable."
)
STACKUP_MOTION_ROUTING_ACTION = (
    "Implement motion-aware snapshot expansion or route dynamic scenes to a time-domain/ray-tracing workflow "
    "while Stackup3D license remains unavailable."
)
STACKUP_MOTION_BATCH_VALIDATION_ACTION = (
    "Add batch validation and UI traceability for motion-expanded static snapshots before any dynamic-scene live solve."
)
STACKUP_MOTION_UI_TRACE_ACTION = (
    "Surface motion-expanded snapshot batch reports in the design iteration UI before any dynamic-scene live solve."
)
STACKUP_MOTION_RELATION_POLICY_ACTION = (
    "Add relation-inheritance and interpolation policy validation for motion-expanded snapshot batches before live "
    "dynamic-scene solves."
)
STACKUP_MOTION_LIVE_GATE_ACTION = (
    "Add a live dynamic-scene solve gate that requires green motion snapshot policy validation and an available HFSS "
    "license before launch."
)
STACKUP_MOTION_GATE_INTEGRATION_ACTION = (
    "Wire the dynamic-scene live gate into the chatbot/UI launch path and require its ready report before any "
    "--allow-launch solve."
)
STACKUP_MOTION_GATE_TRANSCRIPT_ACTION = (
    "Add chatbot transcript and browser coverage for dynamic-scene gate blocker explanations before live solve rollout."
)
STACKUP_LICENSE_RETRY_ACTION = (
    "Retry Stackup3D Terminal --allow-launch only after the license probe reports an available "
    "electronics_desktop feature."
)
STACKUP_LICENSE_DEFERRED_ACTION = (
    "Continue offline HFSS adapter and fixture hardening while Stackup3D Terminal live retry is deferred by "
    "electronics_desktop license availability."
)
STACKUP_RETRY_UI_TRACE_ACTION = "Surface Stackup3D Terminal retry decisions in the design iteration state and UI."
STACKUP_RETRY_FRESHNESS_ACTION = "Add freshness/age metadata to the Stackup3D Terminal retry dashboard row."
STACKUP_RETRY_REFRESH_ACTION = "Add a no-launch Stackup3D Terminal retry-readiness refresh action."
STACKUP_LIVE_ACTION = "Run Stackup3D Terminal smoke with --allow-launch on a licensed host."
STACKUP_REMAINING_MATRIX_ACTION = "Run remaining generated-runner matrix cases with --allow-launch as scheduled validation windows."

LogFn = Callable[[str], None]
PhaseFn = Callable[[str, str, float], None]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3] + "Z"


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def _exists(root: Path, rel_path: str) -> bool:
    path = root / rel_path
    if is_report_path(path):
        path = preferred_report_path(path)
    return path.is_file() or path.is_dir()


def _read_data(path: Path) -> Dict[str, Any]:
    try:
        payload = read_report(path) if is_report_path(path) else yaml_io.read_yaml(path)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _int_or_zero(value: Any) -> int:
    try:
        return max(0, int(value))
    except Exception:
        return 0


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    texts: List[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            texts.append(text)
    return texts


def _bounded_text(value: Any, max_chars: int = 240) -> str:
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def _unique_strings(values: List[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def _hfss_compact_summary_translation_blocks(summary_report: Any, *, max_blocks: int = 12) -> List[Dict[str, Any]]:
    if not isinstance(summary_report, Mapping):
        return []
    raw_blocks = summary_report.get("translation_blocks")
    if not isinstance(raw_blocks, list):
        return []
    blocks: List[Dict[str, Any]] = []
    for index, block in enumerate(raw_blocks[:max_blocks]):
        if not isinstance(block, Mapping):
            continue
        compact_block = {
            "case_id": _bounded_text(block.get("case_id") or f"translation_block_{index}", 120),
            "message": _bounded_text(block.get("message"), 240),
            "expected_error_codes": _unique_strings(_string_list(block.get("expected_error_codes")))[:12],
            "failed_expected_error_codes": _unique_strings(
                _string_list(block.get("failed_expected_error_codes"))
            )[:12],
            "error_codes": _unique_strings(_string_list(block.get("error_codes")))[:12],
            "loss_codes": _unique_strings(_string_list(block.get("loss_codes")))[:24],
        }
        repair_summaries = _hfss_compact_summary_repair_summaries(block)
        if repair_summaries:
            compact_block["repair_summaries"] = repair_summaries
        blocks.append(compact_block)
    return blocks


def _hfss_compact_summary_repair_summaries(block: Mapping[str, Any], *, max_repairs: int = 4) -> List[Dict[str, Any]]:
    raw_repairs = block.get("repair_summaries")
    if not isinstance(raw_repairs, list):
        return []
    repairs: List[Dict[str, Any]] = []
    for repair in raw_repairs[:max_repairs]:
        if not isinstance(repair, Mapping):
            continue
        repairs.append(
            {
                "code": _bounded_text(repair.get("code"), 160),
                "kind": _bounded_text(repair.get("kind"), 160),
                "status": _bounded_text(repair.get("status"), 160),
                "validation_status": _bounded_text(repair.get("validation_status"), 160),
                "supported_fixture": _bounded_text(repair.get("supported_fixture"), 160),
                "expected_absent_loss_code": _bounded_text(repair.get("expected_absent_loss_code"), 160),
                "solver_execution": bool(repair.get("solver_execution")),
                "artifact_translation": bool(repair.get("artifact_translation")),
                "requires_user_acceptance": bool(repair.get("requires_user_acceptance")),
                "operation_names": _unique_strings(_string_list(repair.get("operation_names")))[:8],
                "blocked_conductor_count": _int_or_zero(repair.get("blocked_conductor_count")),
                "candidate_sheet_nodes": _unique_strings(_string_list(repair.get("candidate_sheet_nodes")))[:8],
            }
        )
    return repairs


def _translation_block_codes(blocks: List[Dict[str, Any]], key: str) -> List[str]:
    codes: List[str] = []
    for block in blocks:
        codes.extend(_string_list(block.get(key)))
    return _unique_strings(codes)


def _hfss_compact_summary_mesh_policy_review(summary_report: Any) -> Dict[str, Any]:
    empty = {
        "checked_case_count": 0,
        "ready_case_ids": [],
        "blocked_case_ids": [],
        "blocked_case_count": 0,
        "blocker_reasons": [],
        "total_recommendation_count": 0,
        "cases": [],
    }
    if not isinstance(summary_report, Mapping):
        return empty
    review = summary_report.get("mesh_policy_review")
    if not isinstance(review, Mapping):
        return empty

    cases: List[Dict[str, Any]] = []
    raw_cases = review.get("cases") if isinstance(review.get("cases"), list) else []
    for index, case in enumerate(raw_cases[:24]):
        if not isinstance(case, Mapping):
            continue
        recommendations: List[Dict[str, Any]] = []
        raw_recommendations = (
            case.get("recommendations") if isinstance(case.get("recommendations"), list) else []
        )
        for recommendation in raw_recommendations[:6]:
            if not isinstance(recommendation, Mapping):
                continue
            recommendations.append(
                {
                    "target_node": _bounded_text(recommendation.get("target_node"), 120),
                    "status": _bounded_text(recommendation.get("status"), 120),
                    "reason_codes": _unique_strings(_string_list(recommendation.get("reason_codes")))[:12],
                    "recommended_max_cell_size_expr": _bounded_text(
                        recommendation.get("recommended_max_cell_size_expr"),
                        80,
                    ),
                    "existing_max_cell_size_expr": _bounded_text(
                        recommendation.get("existing_max_cell_size_expr"),
                        80,
                    ),
                }
            )
        cases.append(
            {
                "case_id": _bounded_text(case.get("case_id") or f"mesh_policy_case_{index}", 120),
                "ready": bool(case.get("ready")),
                "blocker_reasons": _unique_strings(_string_list(case.get("blocker_reasons")))[:12],
                "recommendation_count": _int_or_zero(case.get("recommendation_count")),
                "recommendations": recommendations,
            }
        )

    return {
        "checked_case_count": _int_or_zero(review.get("checked_case_count")),
        "ready_case_ids": _unique_strings(_string_list(review.get("ready_case_ids")))[:24],
        "blocked_case_ids": _unique_strings(_string_list(review.get("blocked_case_ids")))[:24],
        "blocked_case_count": _int_or_zero(review.get("blocked_case_count")),
        "blocker_reasons": _unique_strings(_string_list(review.get("blocker_reasons")))[:12],
        "total_recommendation_count": _int_or_zero(review.get("total_recommendation_count")),
        "cases": cases,
    }


def _hfss_compact_summary_contract_preflight(summary_report: Any) -> Dict[str, Any]:
    empty_totals = {
        "setup_contract_count": 0,
        "frequency_sweep_contract_count": 0,
        "setup_call_kwargs_contract_count": 0,
        "source_boundary_contract_count": 0,
        "source_boundary_call_kwargs_contract_count": 0,
        "output_contract_count": 0,
        "output_call_kwargs_contract_count": 0,
    }
    empty = {
        "checked_case_count": 0,
        "success_case_count": 0,
        "failed_case_ids": [],
        "totals": dict(empty_totals),
        "cases": [],
    }
    if not isinstance(summary_report, Mapping):
        return empty
    raw = summary_report.get("contract_preflight")
    if not isinstance(raw, Mapping):
        return empty

    totals_raw = raw.get("totals") if isinstance(raw.get("totals"), Mapping) else {}
    totals = {key: _int_or_zero(totals_raw.get(key)) for key in empty_totals}
    cases: List[Dict[str, Any]] = []
    raw_cases = raw.get("cases") if isinstance(raw.get("cases"), list) else []
    for index, case in enumerate(raw_cases[:24]):
        if not isinstance(case, Mapping):
            continue
        setup = case.get("setup") if isinstance(case.get("setup"), Mapping) else {}
        source_boundary = (
            case.get("source_boundary") if isinstance(case.get("source_boundary"), Mapping) else {}
        )
        outputs = case.get("outputs") if isinstance(case.get("outputs"), Mapping) else {}
        cases.append(
            {
                "case_id": _bounded_text(case.get("case_id") or f"contract_case_{index}", 120),
                "preflight_success": bool(case.get("preflight_success")),
                "setup": {
                    "checked": bool(setup.get("checked")),
                    "success": bool(setup.get("success")),
                    "checked_count": _int_or_zero(setup.get("checked_count")),
                    "invalid_count": _int_or_zero(setup.get("invalid_count")),
                    "setup_contract_count": _int_or_zero(setup.get("setup_contract_count")),
                    "frequency_sweep_contract_count": _int_or_zero(setup.get("frequency_sweep_contract_count")),
                    "call_kwargs_contract_count": _int_or_zero(setup.get("call_kwargs_contract_count")),
                },
                "source_boundary": {
                    "checked": bool(source_boundary.get("checked")),
                    "success": bool(source_boundary.get("success")),
                    "source_contract_count": _int_or_zero(source_boundary.get("source_contract_count")),
                    "boundary_contract_count": _int_or_zero(source_boundary.get("boundary_contract_count")),
                    "lowering_contract_count": _int_or_zero(source_boundary.get("lowering_contract_count")),
                    "call_kwargs_contract_count": _int_or_zero(source_boundary.get("call_kwargs_contract_count")),
                },
                "outputs": {
                    "checked": bool(outputs.get("checked")),
                    "success": bool(outputs.get("success")),
                    "output_contract_count": _int_or_zero(outputs.get("output_contract_count")),
                    "call_kwargs_contract_count": _int_or_zero(outputs.get("call_kwargs_contract_count")),
                    "checked_count": _int_or_zero(outputs.get("checked_count")),
                    "invalid_count": _int_or_zero(outputs.get("invalid_count")),
                },
            }
        )

    return {
        "checked_case_count": _int_or_zero(raw.get("checked_case_count")),
        "success_case_count": _int_or_zero(raw.get("success_case_count")),
        "failed_case_ids": _unique_strings(_string_list(raw.get("failed_case_ids")))[:24],
        "totals": totals,
        "cases": cases,
    }


def _auto_loss_contract_failures(value: Any) -> List[Dict[str, str]]:
    if not isinstance(value, list):
        return []
    failures: List[Dict[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        failure: Dict[str, str] = {}
        for key in ("case_id", "code", "message"):
            text = str(item.get(key, "") or "").strip()
            if text:
                failure[key] = text
        if failure:
            failures.append(failure)
    return failures


def hfss_generated_runner_matrix_auto_contract_summary(root: Path) -> Dict[str, Any]:
    """Return a dashboard-safe summary of the latest generated-runner auto-loss contract."""

    report_path = preferred_report_path(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.yaml")
    report = _read_data(report_path)
    base: Dict[str, Any] = {
        "available": False,
        "report_path": str(report_path),
        "report_status": "missing",
        "report_created_at": "",
        "checked": False,
        "success": False,
        "case_count": 0,
        "checked_case_count": 0,
        "total_code_checks": 0,
        "mapped_codes": [],
        "unmapped_codes": [],
        "failures": [],
        "message": "Latest HFSS generated-runner matrix report is missing.",
    }
    if not report:
        return base

    base.update(
        {
            "available": True,
            "report_status": str(report.get("status", "unknown") or "unknown"),
            "report_created_at": str(report.get("created_at", "") or ""),
            "message": str(report.get("message", "") or ""),
        }
    )
    summary = report.get("auto_loss_script_contract_summary")
    if not isinstance(summary, Mapping):
        base["report_status"] = "summary_missing"
        base["message"] = "Latest HFSS generated-runner matrix report has no auto-loss script contract summary."
        return base

    checked = bool(summary.get("checked"))
    success = bool(summary.get("success")) if checked else False
    failures = _auto_loss_contract_failures(summary.get("failures"))
    unmapped_codes = _string_list(summary.get("unmapped_codes"))
    if checked and success:
        message = "HFSS generated-runner auto-loss script contract is mapped for all observed auto-lowering codes."
    elif checked:
        message = "HFSS generated-runner auto-loss script contract has unmapped observed auto-lowering codes."
    else:
        message = "HFSS generated-runner auto-loss script contract summary is present but no cases were checked."

    return {
        **base,
        "checked": checked,
        "success": success,
        "case_count": _int_or_zero(summary.get("case_count")),
        "checked_case_count": _int_or_zero(summary.get("checked_case_count")),
        "total_code_checks": _int_or_zero(summary.get("total_code_checks")),
        "mapped_codes": _string_list(summary.get("mapped_codes")),
        "unmapped_codes": unmapped_codes,
        "failures": failures,
        "message": message,
    }


def _hfss_auto_loss_contract_evidence(summary: Mapping[str, Any]) -> str:
    if not summary.get("available"):
        return "Latest HFSS generated-runner auto-loss script contract summary missing."
    if not summary.get("checked"):
        return "Latest HFSS generated-runner auto-loss script contract summary present but unchecked."
    if summary.get("success"):
        return (
            "Latest HFSS generated-runner auto-loss script contract summary succeeded "
            f"({summary.get('checked_case_count', 0)} checked case(s), "
            f"{summary.get('total_code_checks', 0)} code check(s), "
            f"{len(summary.get('mapped_codes', []))} mapped code(s))."
        )
    unmapped = summary.get("unmapped_codes") if isinstance(summary.get("unmapped_codes"), list) else []
    return (
        "Latest HFSS generated-runner auto-loss script contract summary failed "
        f"({len(unmapped)} unmapped code(s): {', '.join(str(item) for item in unmapped[:6])})."
    )


def hfss_generated_runner_matrix_summary_validation_status(root: Path) -> Dict[str, Any]:
    """Return a dashboard-safe status for the latest compact matrix summary validation."""

    report_path = preferred_report_path(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.yaml")
    summary_report_path = preferred_report_path(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_latest.yaml")
    validation_report_path = (
        root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_validation_latest.yaml"
    )
    report = _read_data(report_path)
    summary_report = _read_data(summary_report_path)
    report_path = preferred_report_path(report_path)
    summary_report_path = preferred_report_path(summary_report_path)
    validation_report_path = preferred_report_path(validation_report_path)
    summary_report_exists = summary_report_path.is_file()
    validation_report_exists = validation_report_path.is_file()
    summary_has_cases_payload = isinstance(summary_report, Mapping) and "cases" in summary_report
    translation_blocks = _hfss_compact_summary_translation_blocks(summary_report)
    mesh_policy_review = _hfss_compact_summary_mesh_policy_review(summary_report)
    contract_preflight = _hfss_compact_summary_contract_preflight(summary_report)
    base: Dict[str, Any] = {
        "available": False,
        "report_path": str(report_path),
        "summary_report_path": str(summary_report_path),
        "validation_report_path": str(validation_report_path),
        "report_status": "missing",
        "report_created_at": "",
        "summary_report_exists": summary_report_exists,
        "validation_report_exists": validation_report_exists,
        "summary_has_cases_payload": summary_has_cases_payload,
        "checked": False,
        "success": False,
        "check_count": 0,
        "errors": [],
        "translation_blocks": translation_blocks,
        "translation_block_count": len(translation_blocks),
        "translation_block_error_codes": _translation_block_codes(translation_blocks, "error_codes"),
        "translation_block_failed_expected_error_codes": _translation_block_codes(
            translation_blocks,
            "failed_expected_error_codes",
        ),
        "mesh_policy_review": mesh_policy_review,
        "mesh_policy_blocked_case_count": mesh_policy_review["blocked_case_count"],
        "mesh_policy_blocker_reasons": mesh_policy_review["blocker_reasons"],
        "contract_preflight": contract_preflight,
        "contract_preflight_checked_case_count": contract_preflight["checked_case_count"],
        "contract_preflight_totals": contract_preflight["totals"],
        "message": "Latest HFSS generated-runner matrix report is missing.",
    }
    if not report:
        return base

    base.update(
        {
            "available": True,
            "report_status": str(report.get("status", "unknown") or "unknown"),
            "report_created_at": str(report.get("created_at", "") or ""),
            "message": str(report.get("message", "") or ""),
        }
    )
    validation = report.get("summary_report_validation")
    if not isinstance(validation, Mapping):
        base["report_status"] = "validation_missing"
        base["message"] = "Latest HFSS generated-runner matrix report has no compact-summary validation payload."
        return base

    checked = bool(validation.get("checked"))
    errors = _string_list(validation.get("errors"))
    check_count = _int_or_zero(validation.get("check_count"))
    success = (
        checked
        and bool(validation.get("success"))
        and summary_report_exists
        and not summary_has_cases_payload
    )
    if checked and success:
        message = "HFSS generated-runner compact summary artifact is validated against the full report."
    elif summary_has_cases_payload:
        message = "HFSS generated-runner compact summary artifact contains a forbidden full cases payload."
    elif not summary_report_exists:
        message = "HFSS generated-runner compact summary artifact is missing."
    elif checked:
        message = "HFSS generated-runner compact summary artifact validation has errors."
    else:
        message = "HFSS generated-runner compact summary validation payload is present but unchecked."

    return {
        **base,
        "checked": checked,
        "success": success,
        "check_count": check_count,
        "errors": errors,
        "message": message,
    }


def _hfss_compact_summary_validation_evidence(summary: Mapping[str, Any]) -> str:
    if not summary.get("available"):
        return "Latest HFSS compact summary validation missing."
    if not summary.get("checked"):
        return "Latest HFSS compact summary validation present but unchecked."
    if summary.get("success"):
        return (
            "Latest HFSS compact summary validation succeeded "
            f"({summary.get('check_count', 0)} check(s), compact artifact present, no cases payload)."
        )
    errors = summary.get("errors") if isinstance(summary.get("errors"), list) else []
    if summary.get("summary_has_cases_payload"):
        return "Latest HFSS compact summary validation failed because the compact artifact contains a cases payload."
    return (
        "Latest HFSS compact summary validation failed "
        f"({len(errors)} error(s): {', '.join(str(item) for item in errors[:6])})."
    )


def refresh_hfss_compact_summary_validation(root: Path) -> Dict[str, Any]:
    """Refresh the no-rerun HFSS compact summary validation artifact."""

    root = Path(root)
    report_path = preferred_report_path(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.yaml")
    summary_report_path = preferred_report_path(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_latest.yaml")
    validation_report_path = (
        root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_validation_latest.yaml"
    )
    try:
        from validation.hfss_generated_runner_matrix import (
            validate_compact_matrix_summary_artifacts,
            write_compact_matrix_summary_validation_report,
        )
    except Exception as exc:
        return {
            "attempted": True,
            "success": False,
            "report_path": str(report_path),
            "summary_report_path": str(summary_report_path),
            "validation_report_path": str(validation_report_path),
            "errors": ["import_failed"],
            "message": f"Could not import HFSS compact summary validation helpers: {exc}",
        }

    validation = validate_compact_matrix_summary_artifacts(report_path, summary_report_path)
    write_compact_matrix_summary_validation_report(validation, validation_report_path)
    return {
        **validation,
        "attempted": True,
        "validation_report_path": str(validation_report_path),
    }


def hfss_generated_runner_live_succeeded(root: Path) -> bool:
    """Return whether the latest generated-runner report proves a solved live HFSS run."""

    report = _read_data(root / ".metaclaw" / "validation" / "hfss_generated_runner_smoke_latest.json")
    if not report:
        return False
    execution = report.get("execution") if isinstance(report.get("execution"), Mapping) else {}
    export_check = report.get("export_check") if isinstance(report.get("export_check"), Mapping) else {}
    cleanup = report.get("cleanup") if isinstance(report.get("cleanup"), Mapping) else {}
    return (
        bool(report.get("success"))
        and report.get("status") == "completed"
        and report.get("allow_launch") is True
        and execution.get("status") == "completed"
        and execution.get("returncode") == 0
        and bool(export_check.get("success"))
        and not cleanup.get("processes_remaining_after_cleanup")
        and not cleanup.get("project_stem_leftovers")
        and not cleanup.get("remaining_project_artifacts")
    )


def hfss_generated_runner_matrix_live_succeeded(root: Path, case_id: Optional[str] = None) -> bool:
    """Return whether the matrix report proves a selected generated-runner live solve."""

    history = _read_data(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_live_history.yaml")
    history_case_results = history.get("case_results") if isinstance(history.get("case_results"), Mapping) else {}
    if history_case_results:
        if case_id:
            case = history_case_results.get(case_id)
            if isinstance(case, Mapping) and _hfss_matrix_case_live_succeeded(case, require_live_attempted=False):
                return True
        else:
            for case in history_case_results.values():
                if isinstance(case, Mapping) and _hfss_matrix_case_live_succeeded(case, require_live_attempted=False):
                    return True

    report = _read_data(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.yaml")
    if not report:
        return False
    if not (bool(report.get("success")) and report.get("status") == "completed" and report.get("allow_launch") is True):
        return False

    cases_payload = report.get("cases")
    if not isinstance(cases_payload, list):
        return False

    live_cases = []
    for case in cases_payload:
        if not isinstance(case, Mapping) or not case.get("live_attempted"):
            continue
        if case_id and case.get("id") != case_id:
            continue
        live_cases.append(case)
    if not live_cases:
        return False

    for case in live_cases:
        if not _hfss_matrix_case_live_succeeded(case, require_live_attempted=True):
            return False
    return True


def hfss_stackup_terminal_live_succeeded(root: Path) -> bool:
    """Return whether Stackup3D Terminal history or latest report proves a solved live HFSS run."""

    history = _read_data(root / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_history.yaml")
    latest_live_success = (
        history.get("latest_live_success") if isinstance(history.get("latest_live_success"), Mapping) else {}
    )
    if latest_live_success and _hfss_stackup_terminal_history_record_live_succeeded(latest_live_success):
        return True
    report = _read_data(root / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_latest.yaml")
    if not report:
        return False
    export_check = report.get("export_check") if isinstance(report.get("export_check"), Mapping) else {}
    cleanup = report.get("cleanup") if isinstance(report.get("cleanup"), Mapping) else {}
    return (
        bool(report.get("success"))
        and report.get("status") == "completed"
        and report.get("allow_launch") is True
        and bool(export_check.get("success"))
        and not cleanup.get("cleanup_errors")
        and not cleanup.get("processes_remaining_after_cleanup")
        and not cleanup.get("project_stem_leftovers")
        and not cleanup.get("remaining_project_artifacts")
    )


def hfss_stackup_terminal_license_feature_unavailable(root: Path) -> bool:
    """Return whether latest Stackup3D telemetry shows the HFSS license gate is unavailable."""

    history = _read_data(root / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_history.yaml")
    latest_record = history.get("latest_record") if isinstance(history.get("latest_record"), Mapping) else {}
    if _hfss_stackup_terminal_license_record_unavailable(latest_record):
        return True
    latest_live_block = history.get("latest_live_block") if isinstance(history.get("latest_live_block"), Mapping) else {}
    if _hfss_stackup_terminal_license_record_unavailable(latest_live_block):
        return True

    report = _read_data(root / ".metaclaw" / "validation" / "hfss_stackup_terminal_smoke_latest.yaml")
    if not report:
        return False
    if report.get("reason") != "license_feature_unavailable":
        return False
    license_gate = report.get("live_license_feature_gate") if isinstance(report.get("live_license_feature_gate"), Mapping) else {}
    if license_gate and license_gate.get("reason") != "license_feature_unavailable":
        return False
    return _license_available_count_is_zero(license_gate) or _license_available_count_is_zero(report)


def hfss_stackup_terminal_retry_deferred(root: Path) -> bool:
    """Return whether the latest licensed retry report honestly deferred before launch."""

    def truthy(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        return str(value or "").strip().lower() in {"1", "true", "yes", "on"}

    report = _read_data(root / ".metaclaw" / "validation" / "hfss_stackup_terminal_retry_latest.yaml")
    if not report:
        return False
    execution = report.get("execution") if isinstance(report.get("execution"), Mapping) else {}
    license_gate = report.get("license_gate") if isinstance(report.get("license_gate"), Mapping) else {}
    retry_decision = report.get("retry_decision") if isinstance(report.get("retry_decision"), Mapping) else {}
    if not (
        truthy(report.get("success"))
        and report.get("status") == "deferred_license_unavailable"
        and report.get("reason") == "license_feature_unavailable"
        and not truthy(report.get("ready"))
        and not truthy(report.get("live_attempted"))
        and not truthy(report.get("live_success"))
        and not truthy(execution.get("attempted"))
        and license_gate.get("reason") == "license_feature_unavailable"
        and _license_available_count_is_zero(license_gate)
        and retry_decision.get("reason") == "license_feature_unavailable"
        and not truthy(retry_decision.get("live_attempted"))
    ):
        return False
    if retry_decision.get("decision") == "defer_before_launch":
        return True
    return (
        retry_decision.get("decision") == "not_ready_for_supervised_launch"
        and not truthy(report.get("allow_launch"))
        and truthy(report.get("preflight_only"))
    )


def hfss_generated_runner_matrix_retry_status(root: Path) -> Dict[str, Any]:
    """Return a compact, dashboard-safe summary of the matrix live retry artifact."""

    report_path = preferred_report_path(root / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_retry_latest.yaml")
    report = _read_data(report_path)
    base: Dict[str, Any] = {
        "available": False,
        "report_path": str(report_path),
        "report_status": "missing",
        "report_created_at": "",
        "case_id": "",
        "checked": False,
        "success": False,
        "ready": False,
        "deferred": False,
        "live_attempted": False,
        "live_success": False,
        "execution_attempted": False,
        "allow_launch": False,
        "preflight_only": False,
        "decision": "",
        "reason": "",
        "license_checked": False,
        "license_ready": False,
        "license_available_count": None,
        "license_reason": "",
        "license_message": "",
        "matrix_status": "",
        "case_status": "",
        "message": "Latest HFSS generated-runner matrix retry report is missing.",
    }
    if not report:
        return base

    execution = report.get("execution") if isinstance(report.get("execution"), Mapping) else {}
    license_gate = report.get("license_gate") if isinstance(report.get("license_gate"), Mapping) else {}
    retry_decision = report.get("retry_decision") if isinstance(report.get("retry_decision"), Mapping) else {}
    matrix_preflight = report.get("matrix_preflight") if isinstance(report.get("matrix_preflight"), Mapping) else {}
    case_preflight = report.get("case_preflight") if isinstance(report.get("case_preflight"), Mapping) else {}
    license_available_count = _license_available_count(license_gate)
    if license_available_count is None:
        license_available_count = _license_available_count(retry_decision)
    if license_available_count is None:
        license_available_count = _license_available_count(report)

    live_attempted = (
        _truthy(report.get("live_attempted"))
        or _truthy(retry_decision.get("live_attempted"))
        or _truthy(execution.get("attempted"))
    )
    live_success = _truthy(report.get("live_success")) or _truthy(retry_decision.get("live_success"))
    execution_attempted = _truthy(execution.get("attempted")) or _truthy(retry_decision.get("execution_attempted"))
    ready = _truthy(report.get("ready")) or _truthy(retry_decision.get("license_ready"))
    license_reason = str(
        retry_decision.get("license_reason")
        or license_gate.get("reason")
        or report.get("reason")
        or ""
    )
    reason = str(retry_decision.get("reason") or report.get("reason") or license_reason)
    deferred = (
        report.get("status") == "deferred_license_unavailable"
        and reason == "license_feature_unavailable"
        and license_reason == "license_feature_unavailable"
        and license_available_count == 0
        and not ready
        and not live_attempted
        and not live_success
        and not execution_attempted
    )
    ready_for_live_retry = (
        report.get("status") == "ready_for_live_retry"
        and ready
        and not live_attempted
        and not execution_attempted
    )
    completed_live_retry = report.get("status") == "live_retry_completed" and live_success
    success = _truthy(report.get("success")) and (deferred or ready_for_live_retry or completed_live_retry)

    if deferred:
        message = "Generated-runner matrix retry is deferred before launch because no electronics_desktop licenses are available."
    elif ready_for_live_retry:
        message = "Generated-runner matrix retry is ready for a supervised --allow-launch run."
    elif completed_live_retry:
        message = "Generated-runner matrix live retry completed with solve/export and cleanup evidence."
    elif _truthy(report.get("success")):
        message = str(report.get("message") or "Generated-runner matrix retry report succeeded but did not match a known terminal state.")
    else:
        message = str(report.get("message") or "Generated-runner matrix retry report needs attention.")

    return {
        **base,
        "available": True,
        "report_status": str(report.get("status") or "unknown"),
        "report_created_at": str(report.get("created_at") or ""),
        "case_id": str(report.get("case_id") or retry_decision.get("case_id") or case_preflight.get("id") or ""),
        "checked": True,
        "success": success,
        "ready": ready,
        "deferred": deferred,
        "live_attempted": live_attempted,
        "live_success": live_success,
        "execution_attempted": execution_attempted,
        "allow_launch": _truthy(report.get("allow_launch")),
        "preflight_only": _truthy(report.get("preflight_only")),
        "decision": str(retry_decision.get("decision") or ""),
        "reason": reason,
        "license_checked": _truthy(retry_decision.get("license_checked")) or _truthy(license_gate.get("checked")),
        "license_ready": _truthy(retry_decision.get("license_ready")) or _truthy(license_gate.get("ready")),
        "license_available_count": license_available_count,
        "license_reason": license_reason,
        "license_message": str(retry_decision.get("license_message") or license_gate.get("message") or ""),
        "matrix_status": str(retry_decision.get("matrix_status") or matrix_preflight.get("status") or ""),
        "case_status": str(retry_decision.get("case_status") or case_preflight.get("status") or ""),
        "message": message,
    }


def hfss_generated_runner_matrix_retry_deferred(root: Path) -> bool:
    """Return whether the latest generated-runner matrix retry honestly deferred before launch."""

    status = hfss_generated_runner_matrix_retry_status(root)
    return bool(status.get("success") and status.get("deferred"))


def _hfss_generated_runner_matrix_retry_evidence(summary: Mapping[str, Any]) -> str:
    if not summary.get("available"):
        return "Latest HFSS generated-runner matrix retry report missing."
    if summary.get("deferred"):
        return (
            "Latest HFSS generated-runner matrix retry deferred before launch by license availability "
            f"(case={summary.get('case_id', '')}, available_count={summary.get('license_available_count')})."
        )
    if summary.get("ready"):
        return (
            "Latest HFSS generated-runner matrix retry is ready for supervised launch "
            f"(case={summary.get('case_id', '')})."
        )
    if summary.get("live_success"):
        return (
            "Latest HFSS generated-runner matrix retry completed live solve/export "
            f"(case={summary.get('case_id', '')})."
        )
    return (
        "Latest HFSS generated-runner matrix retry report needs attention "
        f"(status={summary.get('report_status', 'unknown')}, reason={summary.get('reason', '')})."
    )


def _hfss_stackup_terminal_license_record_unavailable(record: Mapping[str, Any]) -> bool:
    return (
        record.get("reason") == "license_feature_unavailable"
        and bool(record.get("license_gate_blocked", True))
        and _license_available_count_is_zero(record)
    )


def _license_available_count(payload: Mapping[str, Any]) -> Optional[int]:
    def optional_int(value: Any) -> Optional[int]:
        try:
            if value is not None and str(value).strip() != "":
                return int(value)
        except (TypeError, ValueError):
            return None
        return None

    if "license_available_count" in payload:
        return optional_int(payload.get("license_available_count"))
    if "available_count" in payload:
        return optional_int(payload.get("available_count"))
    probe = payload.get("probe") if isinstance(payload.get("probe"), Mapping) else {}
    if "available_count" in probe:
        return optional_int(probe.get("available_count"))
    return None


def _license_available_count_is_zero(payload: Mapping[str, Any]) -> bool:
    return _license_available_count(payload) == 0


def _stackup_terminal_live_recommendation(
    *,
    live_success: bool,
    license_unavailable: bool,
    offline_fixture_expanded: bool = False,
    dynamic_fixture_expanded: bool = False,
    motion_snapshot_expanded: bool = False,
    motion_batch_validated: bool = False,
    motion_ui_traceable: bool = False,
    motion_relation_policy_validated: bool = False,
    motion_live_gate_present: bool = False,
    motion_gate_integrated: bool = False,
    motion_gate_transcript_covered: bool = False,
    stackup_license_retry_deferred: bool = False,
) -> str:
    if live_success:
        return STACKUP_REMAINING_MATRIX_ACTION
    if license_unavailable:
        if motion_batch_validated:
            if not motion_ui_traceable:
                return STACKUP_MOTION_UI_TRACE_ACTION
            if not motion_relation_policy_validated:
                return STACKUP_MOTION_RELATION_POLICY_ACTION
            if not motion_live_gate_present:
                return STACKUP_MOTION_LIVE_GATE_ACTION
            if not motion_gate_integrated:
                return STACKUP_MOTION_GATE_INTEGRATION_ACTION
            if not motion_gate_transcript_covered:
                return STACKUP_MOTION_GATE_TRANSCRIPT_ACTION
            return STACKUP_LICENSE_DEFERRED_ACTION if stackup_license_retry_deferred else STACKUP_LICENSE_RETRY_ACTION
        if motion_snapshot_expanded:
            return STACKUP_MOTION_BATCH_VALIDATION_ACTION
        if dynamic_fixture_expanded:
            return STACKUP_MOTION_ROUTING_ACTION
        return STACKUP_ADDITIONAL_OFFLINE_FIXTURE_ACTION if offline_fixture_expanded else STACKUP_OFFLINE_FIXTURE_ACTION
    return STACKUP_LIVE_ACTION


def _stackup_terminal_followup_recommendation(*, live_success: bool, license_unavailable: bool) -> str:
    if not live_success and license_unavailable:
        return STACKUP_LICENSE_RETRY_ACTION
    return "Expand regression fixtures for more packaged objects, body/tissue scenes, and material grids."


def _hfss_stackup_terminal_history_record_live_succeeded(record: Mapping[str, Any]) -> bool:
    return (
        bool(record.get("success"))
        and record.get("status") == "completed"
        and bool(record.get("allow_launch"))
        and bool(record.get("execution_attempted"))
        and _safe_int(record.get("exported_file_count")) > 0
        and _safe_int(record.get("cleanup_error_count")) == 0
        and _safe_int(record.get("processes_remaining_after_cleanup_count")) == 0
        and _safe_int(record.get("project_stem_leftover_count")) == 0
        and _safe_int(record.get("remaining_project_artifact_count")) == 0
    )


def _safe_int(value: Any) -> int:
    try:
        if value is not None and str(value).strip() != "":
            return int(value)
    except (TypeError, ValueError):
        return 0
    return 0


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _hfss_matrix_case_live_succeeded(case: Mapping[str, Any], *, require_live_attempted: bool) -> bool:
    execution = case.get("execution") if isinstance(case.get("execution"), Mapping) else {}
    export_check = case.get("export_check") if isinstance(case.get("export_check"), Mapping) else {}
    cleanup = case.get("cleanup") if isinstance(case.get("cleanup"), Mapping) else {}
    return (
        (not require_live_attempted or bool(case.get("live_attempted")))
        and bool(case.get("success"))
        and case.get("status") == "completed"
        and execution.get("status") == "completed"
        and execution.get("returncode") == 0
        and bool(export_check.get("success"))
        and not cleanup.get("cleanup_errors")
        and not cleanup.get("processes_remaining_after_cleanup")
        and not cleanup.get("project_stem_leftovers")
        and not cleanup.get("remaining_project_artifacts")
    )


def _safe_count_pdf(root: Path) -> int:
    pdf_dir = root / "research" / "corpus" / "pdfs"
    if not pdf_dir.is_dir():
        return 0
    return sum(1 for item in pdf_dir.iterdir() if item.is_file() and item.suffix.lower() == ".pdf")


def _artifact(root: Path, rel_path: str, label: str) -> Dict[str, Any]:
    path = root / rel_path
    if is_report_path(path):
        path = preferred_report_path(path)
    exists = path.exists()
    return {
        "id": rel_path.replace("/", "_").replace("\\", "_").replace(".", "_"),
        "label": label,
        "path": _rel(path, root),
        "exists": exists,
        "size_bytes": path.stat().st_size if exists and path.is_file() else 0,
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds") if exists else "",
    }


def _status(done: bool, partial: bool = False, blocked: bool = False) -> str:
    if blocked:
        return "blocked"
    if done:
        return "complete"
    if partial:
        return "partial"
    return "planned"


def _phase(
    phase_id: str,
    title: str,
    status: str,
    detail: str,
    evidence: List[str],
    next_actions: List[str],
) -> Dict[str, Any]:
    return {
        "id": phase_id,
        "title": title,
        "status": status,
        "detail": detail,
        "evidence": evidence,
        "next_actions": next_actions,
    }


def assess_project(output_root: Path = REPO_ROOT) -> Dict[str, Any]:
    root = Path(output_root)
    hfss_auto_loss_script_contract_summary = hfss_generated_runner_matrix_auto_contract_summary(root)
    hfss_compact_summary_validation = hfss_generated_runner_matrix_summary_validation_status(root)
    hfss_generated_runner_matrix_retry = hfss_generated_runner_matrix_retry_status(root)
    artifacts = [
        _artifact(root, "memory.md", "Project memory"),
        _artifact(root, "research/metaclaw_production_architecture_redesign.md", "Production architecture redesign"),
        _artifact(root, "python/simulation/materials/material_library.schema.yaml", "Material library schema"),
        _artifact(root, "research/local_simulator_inventory.md", "Local simulator inventory"),
        _artifact(root, "research/corpus/rf_mobile_paper_corpus.json", "RF/mobile paper corpus"),
        _artifact(root, "python/simulation/design_iteration_loop.py", "Design iteration loop"),
        _artifact(root, "python/simulation/validation/design_iteration_app_refresh.py", "App-backed design iteration refresh validator"),
        _artifact(root, "python/simulation/test_design_iteration_app_refresh.py", "App-backed design iteration refresh tests"),
        _artifact(root, ".metaclaw/validation/design_iteration_app_refresh_latest.yaml", "Latest app-backed design iteration refresh report"),
        _artifact(root, "scripts/validate-design-loop-refresh.mjs", "CI wrapper for app-backed design iteration refresh"),
        _artifact(root, "src/__tests__/design-loop-refresh-script.test.ts", "CI wrapper test for app-backed design iteration refresh"),
        _artifact(root, "vitest.config.ts", "Root Vitest discovery boundary"),
        _artifact(root, "src/__tests__/vitest-config.test.ts", "Root Vitest discovery boundary tests"),
        _artifact(root, "src/__tests__/mobile-rules-script.test.ts", "Root mobile Firestore rules command tests"),
        _artifact(root, "mobileapp/scripts/run-firestore-rules-test.mjs", "Mobile Firestore rules runner"),
        _artifact(root, "src/agents/ir/simir.schema.yaml", "SimIR JSON schema"),
        _artifact(root, "src/agents/ir/fixtures", "SimIR golden fixtures"),
        _artifact(root, "python/simulation/simir", "Python SimIR package"),
        _artifact(root, "python/simulation/materials", "Material library package"),
        _artifact(root, "python/simulation/materials/store.py", "Material store and alias lookup"),
        _artifact(root, "python/simulation/materials/vendor_import.py", "Vendor material import commands"),
        _artifact(root, "python/simulation/materials/common_seed.py", "Common source-backed material seed and merge command"),
        _artifact(root, "python/simulation/test_material_store.py", "Material store tests"),
        _artifact(root, "python/simulation/test_common_material_seed.py", "Common material seed tests"),
        _artifact(root, ".metaclaw/materials/remcom_wireless_insite_material_library.json", "Local Remcom material library import"),
        _artifact(root, ".metaclaw/materials/material_library.json", "Merged default material library"),
        _artifact(root, "python/simulation/adapters", "Production adapter package"),
        _artifact(root, "python/simulation/adapters/base.py", "Adapter base contract"),
        _artifact(root, "python/simulation/adapters/hfss_adapter.py", "HFSS/PyAEDT adapter"),
        _artifact(root, "python/simulation/adapters/sionna_adapter.py", "Sionna RT adapter"),
        _artifact(root, "python/simulation/test_adapter_base.py", "Adapter base tests"),
        _artifact(root, "python/simulation/test_hfss_adapter.py", "HFSS/PyAEDT adapter tests"),
        _artifact(root, "python/simulation/test_sionna_adapter.py", "Sionna RT adapter tests"),
        _artifact(root, "python/simulation/validation/cross_solver.py", "Cross-solver fixture validation harness"),
        _artifact(root, "python/simulation/test_cross_solver_validation.py", "Cross-solver validation tests"),
        _artifact(root, ".metaclaw/validation/cross_solver_latest.json", "Latest cross-solver validation report"),
        _artifact(root, "python/simulation/validation/motion_snapshot_batch.py", "Motion snapshot batch validation harness"),
        _artifact(root, "python/simulation/test_motion_snapshot_batch.py", "Motion snapshot batch validation tests"),
        _artifact(root, ".metaclaw/validation/motion_snapshot_batch_latest.yaml", "Latest motion snapshot batch validation report"),
        _artifact(root, "python/simulation/validation/hfss_dynamic_scene_gate.py", "HFSS dynamic-scene live launch gate"),
        _artifact(root, "python/simulation/test_hfss_dynamic_scene_gate.py", "HFSS dynamic-scene gate tests"),
        _artifact(root, "python/simulation/test_dynamic_scene_gate_app.py", "HFSS dynamic-scene app integration tests"),
        _artifact(root, ".metaclaw/validation/hfss_dynamic_scene_live_gate_latest.yaml", "Latest HFSS dynamic-scene gate report"),
        _artifact(root, "python/simulation/validation/hfss_live_smoke.py", "HFSS source-group/Edit Sources live smoke validator"),
        _artifact(root, "python/simulation/test_hfss_live_smoke.py", "HFSS live smoke validator tests"),
        _artifact(root, ".metaclaw/validation/hfss_live_smoke_latest.json", "Latest HFSS live smoke report"),
        _artifact(root, "python/simulation/validation/hfss_generated_runner_smoke.py", "HFSS generated-runner solve/export smoke validator"),
        _artifact(root, "python/simulation/test_hfss_generated_runner_smoke.py", "HFSS generated-runner smoke tests"),
        _artifact(root, ".metaclaw/validation/hfss_generated_runner_smoke_latest.json", "Latest HFSS generated-runner smoke report"),
        _artifact(root, "python/simulation/validation/hfss_generated_runner_matrix.py", "HFSS generated-runner fixture matrix validator"),
        _artifact(root, "python/simulation/test_hfss_generated_runner_matrix.py", "HFSS generated-runner fixture matrix tests"),
        _artifact(root, ".metaclaw/validation/hfss_generated_runner_matrix_latest.yaml", "Latest HFSS generated-runner fixture matrix report"),
        _artifact(root, ".metaclaw/validation/hfss_generated_runner_matrix_retry_latest.yaml", "HFSS generated-runner matrix license-gated retry report"),
        _artifact(root, "python/simulation/validation/hfss_stackup_terminal_smoke.py", "HFSS Stackup3D Terminal live-gated smoke validator"),
        _artifact(root, "python/simulation/test_hfss_stackup_terminal_smoke.py", "HFSS Stackup3D Terminal smoke tests"),
        _artifact(root, ".metaclaw/validation/hfss_stackup_terminal_smoke_latest.yaml", "Latest HFSS Stackup3D Terminal smoke report"),
        _artifact(root, ".metaclaw/validation/hfss_stackup_terminal_smoke_history.yaml", "HFSS Stackup3D Terminal smoke history"),
        _artifact(root, ".metaclaw/validation/hfss_stackup_terminal_retry_latest.yaml", "HFSS Stackup3D Terminal licensed retry report"),
        _artifact(root, "python/simulation/validation/hfss_manual_review_regression.py", "HFSS manual-review regression validator"),
        _artifact(root, "python/simulation/test_hfss_manual_review_regression.py", "HFSS manual-review regression tests"),
        _artifact(root, ".metaclaw/validation/hfss_manual_review_regression_latest.json", "Latest HFSS manual-review regression report"),
        _artifact(root, "python/simulation/simir/adapter_selection.py", "SimIR adapter selection helper"),
        _artifact(root, "python/simulation/simir/material_grounding.py", "SimIR material grounding helper"),
        _artifact(root, "python/simulation/test_simir_api_compatibility.py", "SimIR API compatibility tests"),
        _artifact(root, "python/simulation/templates/3d.html", "3D UI template"),
        _artifact(root, "python/simulation/templates/scene.html", "Scene UI template"),
    ]

    corpus_path = root / "research" / "corpus" / "rf_mobile_paper_corpus.json"
    try:
        corpus_payload = yaml_io.read_yaml(corpus_path.with_suffix(".yaml") if corpus_path.with_suffix(".yaml").exists() else corpus_path)
    except Exception:
        corpus_payload = []
    if isinstance(corpus_payload, list):
        paper_count = len(corpus_payload)
    elif isinstance(corpus_payload, dict) and isinstance(corpus_payload.get("papers"), list):
        paper_count = len(corpus_payload["papers"])
    else:
        paper_count = 0
    pdf_count = _safe_count_pdf(root)

    has_architecture = _exists(root, "research/metaclaw_production_architecture_redesign.md")
    has_material_schema = _exists(root, "python/simulation/materials/material_library.schema.yaml")
    has_inventory = _exists(root, "research/local_simulator_inventory.md")
    has_design_loop = _exists(root, "python/simulation/design_iteration_loop.py")
    design_iteration_app_refresh_path = root / "python" / "simulation" / "validation" / "design_iteration_app_refresh.py"
    design_iteration_app_refresh_test_path = root / "python" / "simulation" / "test_design_iteration_app_refresh.py"
    has_design_iteration_app_refresh_validator = (
        _file_contains(design_iteration_app_refresh_path, "run_design_iteration_app_refresh")
        and _file_contains(design_iteration_app_refresh_path, "DEFAULT_REPORT_PATH")
        and _file_contains(design_iteration_app_refresh_path, "verify_hfss_summary")
        and _file_contains(design_iteration_app_refresh_path, "hfss_compact_summary_verification")
        and _file_contains(
            design_iteration_app_refresh_test_path,
            "test_app_refresh_command_runs_design_loop_and_validates_hfss_summary",
        )
        and _file_contains(
            design_iteration_app_refresh_test_path,
            "test_app_refresh_command_reports_missing_summary_artifacts_as_failure",
        )
    )
    has_design_iteration_app_refresh_report = _exists(
        root,
        ".metaclaw/validation/design_iteration_app_refresh_latest.yaml",
    )
    design_iteration_refresh_wrapper_path = root / "scripts" / "validate-design-loop-refresh.mjs"
    design_iteration_refresh_wrapper_test_path = root / "src" / "__tests__" / "design-loop-refresh-script.test.ts"
    package_json_path = root / "package.json"
    vitest_config_path = root / "vitest.config.ts"
    vitest_config_test_path = root / "src" / "__tests__" / "vitest-config.test.ts"
    mobile_package_json_path = root / "mobileapp" / "package.json"
    mobile_rules_runner_path = root / "mobileapp" / "scripts" / "run-firestore-rules-test.mjs"
    mobile_rules_script_test_path = root / "src" / "__tests__" / "mobile-rules-script.test.ts"
    has_design_iteration_app_refresh_ci_wrapper = (
        _file_contains(package_json_path, "validate:design-loop-refresh")
        and _file_contains(package_json_path, "scripts/validate-design-loop-refresh.mjs")
        and _file_contains(design_iteration_refresh_wrapper_path, "design_iteration_app_refresh.py")
        and _file_contains(design_iteration_refresh_wrapper_path, "METACLAW_PYTHON")
        and _file_contains(design_iteration_refresh_wrapper_path, "spawnSync")
        and _file_contains(design_iteration_refresh_wrapper_test_path, "validate:design-loop-refresh")
        and _file_contains(design_iteration_refresh_wrapper_test_path, "design_iteration_app_refresh.py")
    )
    has_root_vitest_mobile_boundary = (
        _file_contains(vitest_config_path, "src/__tests__/**/*.test.ts")
        and _file_contains(vitest_config_path, "mobileapp/**")
        and _file_contains(vitest_config_path, "python/**")
        and _file_contains(vitest_config_test_path, "keeps mobile Firebase emulator tests out of root Vitest discovery")
    )
    has_root_mobile_rules_command = (
        _file_contains(package_json_path, "test:mobile-rules")
        and _file_contains(package_json_path, "npm --prefix mobileapp run test:rules")
        and _file_contains(mobile_package_json_path, "scripts/run-firestore-rules-test.mjs")
        and _file_contains(mobile_package_json_path, "firebase-tools")
        and _file_contains(mobile_rules_runner_path, "process.execPath")
        and _file_contains(mobile_rules_runner_path, "firebase-tools")
        and _file_contains(mobile_rules_runner_path, "emulators:exec")
        and _file_contains(mobile_rules_runner_path, "node --test test/firestore_rules.test.mjs")
        and _file_contains(mobile_rules_runner_path, "tmp")
        and _file_contains(mobile_rules_runner_path, "firestore-debug.log")
        and _file_contains(mobile_rules_script_test_path, "delegates to the mobile Firebase emulator suite")
    )
    has_simir_schema = _exists(root, "src/agents/ir/simir.schema.yaml")
    simir_fixture_dir = root / "src" / "agents" / "ir" / "fixtures"
    simir_fixture_count = (
        sum(1 for item in simir_fixture_dir.glob("*.simir.json") if item.is_file()) if simir_fixture_dir.is_dir() else 0
    )
    has_simir_fixtures = simir_fixture_count >= 3
    has_body_material_grid_fixture = _exists(root, "src/agents/ir/fixtures/body_material_grid.simir.json")
    has_dynamic_body_package_fixture = _exists(root, "src/agents/ir/fixtures/dynamic_body_packaged_fruit.simir.json")
    simir_fixture_test_path = root / "python" / "simulation" / "test_simir_fixtures.py"
    has_body_material_grid_fixture_tests = _file_contains(simir_fixture_test_path, "body_material_grid.simir.json")
    has_dynamic_body_package_fixture_tests = _file_contains(
        simir_fixture_test_path,
        "dynamic_body_packaged_fruit.simir.json",
    )
    has_python_simir = _exists(root, "python/simulation/simir")
    simir_motion_path = root / "python" / "simulation" / "simir" / "motion.py"
    simir_motion_test_path = root / "python" / "simulation" / "test_simir_motion.py"
    has_simir_motion_snapshot_helper = _file_contains(simir_motion_path, "expand_motion_snapshots") and _file_contains(
        root / "python" / "simulation" / "simir" / "__init__.py",
        "expand_motion_snapshots",
    )
    has_simir_motion_snapshot_tests = _file_contains(
        simir_motion_test_path,
        "test_expands_dynamic_fixture_into_valid_static_snapshots",
    ) and _file_contains(
        simir_motion_test_path,
        "test_expanded_snapshots_translate_to_hfss_without_motion_warning",
    )
    simir_schema_path = root / "src" / "agents" / "ir" / "simir.schema.yaml"
    simir_validate_path = root / "python" / "simulation" / "simir" / "validate.py"
    simir_schema_test_path = root / "python" / "simulation" / "test_simir_schema.py"
    has_simir_frequency_sweep_contract = (
        _file_contains(simir_schema_path, "FrequencySweepSpec")
        and _file_contains(simir_schema_path, "frequency_sweeps")
        and _file_contains(simir_schema_path, "sweeps")
        and _file_contains(simir_validate_path, "_validate_study_frequency_sweeps")
        and _file_contains(simir_validate_path, "_output_setup_sweep")
        and _file_contains(simir_schema_test_path, "test_study_frequency_sweeps_are_schema_backed")
        and _file_contains(simir_fixture_test_path, "test_frequency_sweep_contract_accepts_declared_output_reference")
        and _file_contains(
            simir_fixture_test_path,
            "test_frequency_sweep_contract_rejects_bad_range_duplicate_and_missing_reference",
        )
    )
    has_simir_material_frequency_range_validation = (
        _file_contains(simir_validate_path, "_validate_material_frequency_coverage")
        and _file_contains(simir_validate_path, "_study_requested_frequency_ranges_hz")
        and _file_contains(simir_validate_path, "_property_frequency_valid_ranges_hz")
        and _file_contains(simir_validate_path, "valid_range")
        and _file_contains(simir_validate_path, "valid_ranges")
        and _file_contains(simir_fixture_test_path, "test_material_frequency_range_accepts_covered_study_and_sweep")
        and _file_contains(simir_fixture_test_path, "test_material_frequency_range_rejects_out_of_range_named_sweep")
    )
    has_material_pkg = _exists(root, "python/simulation/materials")
    has_material_store = _exists(root, "python/simulation/materials/store.py")
    has_material_store_tests = _exists(root, "python/simulation/test_material_store.py")
    has_material_vendor_import = _exists(root, "python/simulation/materials/vendor_import.py")
    vendor_import_path = root / "python" / "simulation" / "materials" / "vendor_import.py"
    common_seed_path = root / "python" / "simulation" / "materials" / "common_seed.py"
    has_aedt_import_command = _file_contains(vendor_import_path, "export-aedt")
    has_remcom_import_command = _file_contains(vendor_import_path, "import-remcom-wireless-insite")
    has_imported_remcom_library = _exists(root, ".metaclaw/materials/remcom_wireless_insite_material_library.json")
    has_common_material_seed = _exists(root, "python/simulation/materials/common_seed.py")
    has_common_material_seed_tests = _exists(root, "python/simulation/test_common_material_seed.py")
    has_default_material_library = _exists(root, ".metaclaw/materials/material_library.json")
    has_common_seed_merge_command = _file_contains(common_seed_path, "seed_common_materials_to_library") and _file_contains(
        common_seed_path,
        "merge_material_library_payloads",
    )
    has_adapter_pkg = _exists(root, "python/simulation/adapters")
    has_adapter_base = _exists(root, "python/simulation/adapters/base.py")
    adapter_base_path = root / "python" / "simulation" / "adapters" / "base.py"
    has_adapter_base_tests = _exists(root, "python/simulation/test_adapter_base.py")
    has_adapter_motion_loss = _file_contains(adapter_base_path, "unsupported_node_motion") and _file_contains(
        root / "python" / "simulation" / "test_adapter_base.py",
        "test_reports_node_motion_without_execution",
    )
    has_hfss_adapter = _exists(root, "python/simulation/adapters/hfss_adapter.py")
    has_hfss_adapter_tests = _exists(root, "python/simulation/test_hfss_adapter.py")
    hfss_adapter_path = root / "python" / "simulation" / "adapters" / "hfss_adapter.py"
    hfss_adapter_test_path = root / "python" / "simulation" / "test_hfss_adapter.py"
    app_path = root / "python" / "simulation" / "app.py"
    api_compat_test_path = root / "python" / "simulation" / "test_simir_api_compatibility.py"
    has_hfss_sphere_capability = _file_contains(hfss_adapter_path, "geometry_kinds=") and _file_contains(hfss_adapter_path, '"sphere"')
    has_hfss_sphere_lowering = _file_contains(hfss_adapter_path, "def create_sphere") and _file_contains(
        hfss_adapter_path,
        "hfss.modeler.create_sphere",
    )
    has_hfss_sphere_validation = _file_contains(hfss_adapter_path, "hfss_sphere_radius_missing")
    has_hfss_sphere_tests = _file_contains(hfss_adapter_test_path, "test_translates_packaged_fruit_fixture_with_sphere_geometry")
    has_hfss_cylinder_capability = _file_contains(hfss_adapter_path, "geometry_kinds=") and _file_contains(hfss_adapter_path, '"cylinder"')
    has_hfss_cylinder_lowering = _file_contains(hfss_adapter_path, "hfss.modeler.create_cylinder")
    has_hfss_cylinder_validation = _file_contains(hfss_adapter_path, "hfss_cylinder_dimensions_missing") and _file_contains(
        hfss_adapter_path,
        "hfss_cylinder_axis_invalid",
    )
    has_hfss_cylinder_tests = _file_contains(hfss_adapter_test_path, "test_translates_cylinder_geometry_with_axis_radius_and_height")
    has_hfss_plane_capability = _file_contains(hfss_adapter_path, "geometry_kinds=") and _file_contains(hfss_adapter_path, '"plane"')
    has_hfss_plane_lowering = _file_contains(hfss_adapter_path, "hfss.modeler.create_rectangle") or _file_contains(
        hfss_adapter_path,
        "hfss.modeler.create_sheet",
    )
    has_hfss_plane_validation = _file_contains(hfss_adapter_path, "hfss_plane_dimensions_missing") and _file_contains(
        hfss_adapter_path,
        "hfss_plane_orientation_invalid",
    )
    has_hfss_plane_tests = _file_contains(hfss_adapter_test_path, "test_translates_plane_geometry_with_explicit_size")
    has_hfss_open_region_lowering = _file_contains(hfss_adapter_path, "create_open_region_boundaries") and _file_contains(
        hfss_adapter_path,
        "hfss.create_open_region",
    )
    has_hfss_open_region_validation = _file_contains(hfss_adapter_path, "hfss_open_region_frequency_missing")
    has_hfss_open_region_auto_evidence = _file_contains(hfss_adapter_path, "hfss_open_region_auto_boundary")
    has_hfss_open_region_tests = _file_contains(
        hfss_adapter_test_path,
        "test_rejects_open_region_radiation_boundary_without_study_frequency",
    ) and _file_contains(
        hfss_adapter_test_path,
        "hfss_open_region_auto_boundary",
    )
    has_hfss_plane_wave_lowering = _file_contains(hfss_adapter_path, "hfss.plane_wave")
    has_hfss_plane_wave_auto_evidence = _file_contains(hfss_adapter_path, "hfss_plane_wave_auto_excitation")
    has_hfss_plane_wave_tests = _file_contains(
        hfss_adapter_test_path,
        "test_preserves_unsupported_plane_wave_excitation_as_manual_review",
    ) and _file_contains(hfss_adapter_test_path, "plane_wave_propagation_vector") and _file_contains(
        hfss_adapter_test_path,
        "hfss_plane_wave_auto_excitation",
    )
    has_hfss_floquet_lowering = (
        _file_contains(hfss_adapter_path, "create_floquet_port")
        and _file_contains(hfss_adapter_path, "create_solver_domain")
        and _file_contains(hfss_adapter_path, "domain_face")
    )
    has_hfss_floquet_tests = _file_contains(
        hfss_adapter_test_path,
        "test_preserves_unsupported_floquet_excitation_as_manual_review",
    ) and _file_contains(hfss_adapter_test_path, "floquet_sheet_spec") and _file_contains(
        hfss_adapter_test_path,
        "domain_z_max",
    )
    has_hfss_periodic_boundary_lowering = (
        _file_contains(hfss_adapter_path, "assign_lattice_pair")
        or _file_contains(hfss_adapter_path, "assign_primary")
        or _file_contains(hfss_adapter_path, "assign_master")
    )
    has_hfss_periodic_boundary_tests = _file_contains(
        hfss_adapter_test_path,
        "test_preserves_unsupported_periodic_boundary_as_manual_review",
    ) and _file_contains(hfss_adapter_test_path, "periodic_boundary_sheet_specs") and _file_contains(
        hfss_adapter_test_path,
        "_FakeHfssForPeriodicBoundary",
    )
    has_hfss_targeted_radiation_lowering = (
        _file_contains(hfss_adapter_path, "hfss_radiation_auto_boundary_sheet")
        and _file_contains(hfss_adapter_path, "create_targeted_radiation_boundaries")
        and _file_contains(hfss_adapter_path, "radiation_sheet_spec")
        and (
            _file_contains(hfss_adapter_path, "assign_radiation_boundary_to_objects")
            or _file_contains(hfss_adapter_path, "assign_radiation_boundary_to_faces")
        )
    )
    has_hfss_targeted_radiation_tests = _file_contains(
        hfss_adapter_test_path,
        "test_preserves_unsupported_targeted_radiation_boundary_as_manual_review",
    ) and _file_contains(
        hfss_adapter_test_path,
        "hfss_radiation_auto_boundary_sheet",
    )
    has_hfss_near_field_volume_lowering = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_auto_export")
        and _file_contains(hfss_adapter_path, "export_near_field_volume_outputs")
        and _file_contains(hfss_adapter_path, "post.export_field_file_on_grid")
        and _file_contains(hfss_adapter_path, "output_exports")
    )
    has_hfss_near_field_volume_tests = _file_contains(
        hfss_adapter_test_path,
        "test_preserves_unsupported_volume_output_as_manual_review",
    ) and _file_contains(
        hfss_adapter_test_path,
        "hfss_near_field_volume_auto_export",
    )
    has_hfss_near_field_grid_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_grid_invalid")
        and _file_contains(hfss_adapter_path, "near_field_volume_grid_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_near_field_grid_without_launch",
        )
    )
    has_hfss_near_field_target_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_target_unsupported")
        and _file_contains(hfss_adapter_path, "near_field_volume_target_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_near_field_target_without_launch",
        )
    )
    has_hfss_near_field_padding_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_padding_invalid")
        and _file_contains(hfss_adapter_path, "near_field_volume_padding_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_near_field_padding_without_launch",
        )
    )
    has_hfss_near_field_output_text_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_output_text_invalid")
        and _file_contains(hfss_adapter_path, "near_field_volume_output_text_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_near_field_output_text_without_launch",
        )
    )
    has_hfss_near_field_grid_type_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_grid_type_unsupported")
        and _file_contains(hfss_adapter_path, "near_field_volume_grid_type_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_near_field_grid_type_without_launch",
        )
    )
    has_hfss_near_field_export_option_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_export_option_unsupported")
        and _file_contains(hfss_adapter_path, "near_field_volume_export_option_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_near_field_export_option_without_launch",
        )
    )
    has_hfss_near_field_bounds_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_near_field_volume_bounds_invalid")
        and _file_contains(hfss_adapter_path, "near_field_volume_bounds_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_near_field_bounds_without_launch",
        )
    )
    has_hfss_sparameter_touchstone_lowering = (
        _file_contains(hfss_adapter_path, "hfss_sparameter_touchstone_auto_export")
        and _file_contains(hfss_adapter_path, "export_sparameter_touchstone_outputs")
        and _file_contains(hfss_adapter_path, "export_touchstone")
        and _file_contains(hfss_adapter_path, "sparameter_touchstone")
    )
    has_hfss_sparameter_touchstone_tests = _file_contains(
        hfss_adapter_test_path,
        "test_preserves_touchstone_without_lowerable_port_as_manual_review",
    ) and _file_contains(
        hfss_adapter_test_path,
        "hfss_sparameter_touchstone_auto_export",
    )
    has_hfss_sparameter_csv_lowering = (
        _file_contains(hfss_adapter_path, "hfss_sparameter_csv_auto_export")
        and _file_contains(hfss_adapter_path, "export_sparameter_csv_outputs")
        and _file_contains(hfss_adapter_path, "reports_by_category.modal_solution")
        and _file_contains(hfss_adapter_path, "sparameter_csv")
        and _file_contains(hfss_adapter_path, "export_report_to_csv")
    )
    has_hfss_sparameter_csv_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_sparameter_csv_report_to_hfss_export",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_preserves_invalid_sparameter_csv_report_as_manual_review",
    )
    has_hfss_far_field_csv_lowering = (
        _file_contains(hfss_adapter_path, "hfss_far_field_csv_auto_export")
        and _file_contains(hfss_adapter_path, "create_far_field_setups")
        and _file_contains(hfss_adapter_path, "export_far_field_csv_outputs")
        and _file_contains(hfss_adapter_path, "insert_infinite_sphere")
        and _file_contains(hfss_adapter_path, "reports_by_category.far_field")
        and _file_contains(hfss_adapter_path, "export_report_to_csv")
    )
    has_hfss_far_field_csv_tests = _file_contains(
        hfss_adapter_test_path,
        "test_reports_far_field_csv_without_radiation_context_as_actionable_hfss_diagnostic",
    ) and _file_contains(
        hfss_adapter_test_path,
        "hfss_far_field_csv_auto_export",
    )
    has_hfss_far_field_sweep_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_sweep_unsupported")
        and _file_contains(hfss_adapter_path, "far_field_sweep_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_far_field_sweep_without_launch",
        )
    )
    has_hfss_far_field_setup_sweep_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_setup_sweep_unsupported")
        and _file_contains(hfss_adapter_path, "far_field_setup_sweep_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_far_field_setup_sweep_without_launch",
        )
    )
    has_hfss_far_field_setup_sweep_acceptance = (
        _file_contains(hfss_adapter_path, "valid_frequency_sweep_names_for_study")
        and _file_contains(
            hfss_adapter_test_path,
            "test_translates_far_field_csv_with_declared_setup_sweep_to_hfss_export",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_accepts_explicit_far_field_setup_sweep_without_launch",
        )
    )
    has_hfss_far_field_frequency_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_frequency_invalid")
        and _file_contains(hfss_adapter_path, "far_field_frequency_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_far_field_frequency_without_launch",
        )
    )
    has_hfss_far_field_report_name_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_report_name_invalid")
        and _file_contains(hfss_adapter_path, "far_field_report_name_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_far_field_report_name_without_launch",
        )
    )
    has_hfss_far_field_expression_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_expression_unsupported")
        and _file_contains(hfss_adapter_path, "far_field_expression_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_far_field_expression_without_launch",
        )
    )
    has_hfss_far_field_sphere_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_sphere_invalid")
        and _file_contains(hfss_adapter_path, "far_field_sphere_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_far_field_sphere_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_far_field_angle_range_without_launch",
        )
    )
    has_hfss_far_field_radiation_context_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_radiation_context_missing")
        and _file_contains(hfss_adapter_path, "far_field_radiation_context_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_missing_far_field_radiation_context_without_launch",
        )
    )
    has_hfss_far_field_source_context_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_context_unsupported")
        and _file_contains(hfss_adapter_path, "far_field_source_context_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_unsupported_far_field_source_context_without_launch",
        )
    )
    has_hfss_far_field_source_selector_conflict_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_selector_conflict")
        and _file_contains(hfss_adapter_path, "far_field_source_selector_conflict_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_ambiguous_far_field_source_selector_without_launch",
        )
    )
    has_hfss_far_field_source_group_diagnostics = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_group_invalid")
        and _file_contains(hfss_adapter_path, "far_field_source_group_validation_issue")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_far_field_source_group_source_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_invalid_far_field_source_group_weight_without_launch",
        )
    )
    has_hfss_output_name_sanitization = (
        _file_contains(hfss_adapter_path, '"report_name": _safe_name(report_name)')
        and _file_contains(hfss_adapter_path, '"sphere_name": _safe_name(sphere_name)')
        and _file_contains(
            hfss_adapter_test_path,
            "test_sanitizes_hfss_report_and_sphere_names_in_manifest_and_script_specs",
        )
    )
    has_hfss_output_name_length_cap = (
        _file_contains(hfss_adapter_path, "HFSS_SAFE_NAME_MAX_LENGTH")
        and _file_contains(hfss_adapter_path, "HFSS_SAFE_NAME_HASH_CHARS")
        and _file_contains(hfss_adapter_path, 'hashlib.sha256(text.encode("utf-8"))')
        and _file_contains(
            hfss_adapter_test_path,
            "test_caps_long_hfss_report_and_sphere_names_with_stable_hash_suffix",
        )
    )
    has_hfss_output_name_collision_gate = (
        _file_contains(hfss_adapter_path, "hfss_output_name_conflicts")
        and _file_contains(hfss_adapter_path, "hfss_output_report_name_collision")
        and _file_contains(hfss_adapter_path, "hfss_far_field_sphere_name_collision")
        and _file_contains(hfss_adapter_path, "output_name_conflicts")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rejects_duplicate_sanitized_hfss_report_names_before_manifest",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_duplicate_hfss_report_names_without_launch",
        )
    )
    has_hfss_output_name_diagnostic_logs = (
        _file_contains(hfss_adapter_path, "hfss_output_report_name_normalized")
        and _file_contains(hfss_adapter_path, "hfss_far_field_sphere_name_normalized")
        and _file_contains(app_path, "HFSS name normalized")
        and _file_contains(app_path, "recommended_action")
        and _file_contains(app_path, "_compact_simir_log_value")
        and _file_contains(app_path, "_hfss_name_collision_detail_line")
        and _file_contains(app_path, "_bounded_simir_diagnostic_lines")
        and _file_contains(app_path, "_simir_diagnostic_truncation_line")
        and _file_contains(app_path, "Diagnostic log truncated")
        and _file_contains(app_path, "warning(s)")
        and _file_contains(app_path, "action item(s)")
        and _file_contains(app_path, "SIMIR_DIAGNOSTIC_COLLISION_DETAIL_MAX_OUTPUTS")
        and _file_contains(app_path, "SIMIR_DIAGNOSTIC_VALUE_DISPLAY_PREFIX_CHARS")
        and _file_contains(api_compat_test_path, "test_hfss_name_diagnostics_surface_in_compatibility_logs")
        and _file_contains(api_compat_test_path, "test_hfss_name_diagnostics_compact_long_original_values")
        and _file_contains(api_compat_test_path, "test_hfss_far_field_sphere_collision_logs_affected_outputs")
        and _file_contains(api_compat_test_path, "test_hfss_collision_details_cap_affected_output_list")
        and _file_contains(api_compat_test_path, "test_simir_diagnostic_logs_report_truncation")
        and _file_contains(api_compat_test_path, "including 1 error(s), 2 warning(s), 3 action item(s)")
        and _file_contains(api_compat_test_path, "HFSS name collision details")
    )
    has_hfss_far_field_source_context_lowering = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_context_auto_export")
        and _file_contains(hfss_adapter_path, "normalize_hfss_source_context")
        and _file_contains(hfss_adapter_path, "hfss_source_context_candidates")
        and _file_contains(hfss_adapter_path, "far_field_report_contexts")
        and _file_contains(hfss_adapter_path, '"source_context_dict"')
        and _file_contains(hfss_adapter_path, '"report_context_variants"')
        and (
            _file_contains(hfss_adapter_path, "source_context=source_context")
            or _file_contains(hfss_adapter_path, "SourceContext:=")
        )
    )
    has_hfss_far_field_source_context_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_far_field_csv_with_source_context_to_hfss_export",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_reports_unsupported_far_field_source_context_as_actionable_hfss_diagnostic",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_rendered_script_preflight_reports_unsupported_far_field_source_context_without_launch",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_rendered_script_preflight_reports_source_context_output_contract_without_launch",
    )
    has_hfss_far_field_source_group_lowering = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_group_auto_export")
        and _file_contains(hfss_adapter_path, "report.source_group")
        and _file_contains(hfss_adapter_path, "available_hfss_source_contexts")
        and _file_contains(hfss_adapter_path, "get_all_source_modes")
    )
    has_hfss_far_field_source_group_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_far_field_csv_with_source_group_to_hfss_export",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_reports_ambiguous_far_field_source_selector_as_actionable_hfss_diagnostic",
    )
    has_hfss_far_field_source_group_creation_lowering = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_group_create_auto_export")
        and _file_contains(hfss_adapter_path, "create_far_field_source_groups")
        and _file_contains(hfss_adapter_path, "AddRadFieldSourceGroup")
        and _file_contains(hfss_adapter_path, "[\"NAME:Sources\", *resolved_sources]")
        and _file_contains(hfss_adapter_path, "resolve_hfss_source_context")
    )
    has_hfss_far_field_source_group_creation_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_far_field_csv_with_explicit_source_group_to_hfss_creation",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_reports_invalid_far_field_source_group_source_as_actionable_hfss_diagnostic",
    )
    has_hfss_far_field_source_group_weighting_lowering = (
        _file_contains(hfss_adapter_path, "hfss_far_field_source_group_weighted_auto_export")
        and _file_contains(hfss_adapter_path, "apply_hfss_source_group_weights")
        and _file_contains(hfss_adapter_path, "hfss.edit_sources")
        and _file_contains(hfss_adapter_path, "source_group_weights")
    )
    has_hfss_far_field_source_group_weighting_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_far_field_csv_with_weighted_source_group_to_hfss_edit_sources",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_reports_invalid_far_field_source_group_weight_as_actionable_hfss_diagnostic",
    )
    has_hfss_terminal_source_weighting_lowering = (
        _file_contains(hfss_adapter_path, "hfss_far_field_terminal_source_weighted_auto_export")
        and _file_contains(hfss_adapter_path, "terminal_source_settings")
        and _file_contains(hfss_adapter_path, "use_incident_voltage")
        and _file_contains(hfss_adapter_path, "hfss_project_solution_type")
    )
    has_hfss_terminal_source_weighting_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_terminal_source_group_impedance_to_hfss_edit_sources",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_preserves_terminal_source_settings_under_modal_solution_as_manual_review",
    )
    has_hfss_lumped_port_lowering = (
        _file_contains(hfss_adapter_path, "hfss_lumped_port_auto_sheet")
        and _file_contains(hfss_adapter_path, "create_lumped_port_excitations")
        and _file_contains(hfss_adapter_path, "hfss.lumped_port")
        and _file_contains(hfss_adapter_path, "objects_by_node_id")
    )
    has_hfss_lumped_port_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_explicit_planar_lumped_port_to_hfss_source",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_preserves_lumped_port_without_signal_reference_nodes_as_manual_review",
    )
    has_hfss_wave_port_lowering = (
        _file_contains(hfss_adapter_path, "hfss_wave_port_auto_sheet")
        and _file_contains(hfss_adapter_path, "create_wave_port_excitations")
        and _file_contains(hfss_adapter_path, "hfss.wave_port")
    )
    has_hfss_wave_port_tests = _file_contains(
        hfss_adapter_test_path,
        "test_translates_explicit_planar_wave_port_to_hfss_source",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_preserves_wave_port_with_invalid_characteristic_impedance_as_manual_review",
    )
    has_hfss_mesh_refinement_lowering = (
        _file_contains(hfss_adapter_path, "hfss_mesh_length_auto_refinement")
        and _file_contains(hfss_adapter_path, "apply_length_mesh_refinements")
        and _file_contains(hfss_adapter_path, "assign_length_mesh")
        and _file_contains(hfss_adapter_path, "mesh_refinements")
    )
    has_hfss_mesh_refinement_tests = _file_contains(
        hfss_adapter_test_path,
        "test_lowers_body_material_grid_mesh_refinements_to_hfss_length_mesh",
    ) and _file_contains(
        hfss_adapter_test_path,
        "test_generated_mesh_refinement_reports_missing_pyaedt_mesh_api",
    )
    hfss_generated_runner_smoke_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_smoke.py"
    hfss_generated_runner_smoke_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_smoke.py"
    hfss_generated_runner_matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
    hfss_generated_runner_matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
    design_loop_path = root / "python" / "simulation" / "design_iteration_loop.py"
    index_template_path = root / "python" / "simulation" / "templates" / "index.html"
    dynamic_app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
    has_hfss_material_mesh_policy = (
        _file_contains(hfss_adapter_path, "_hfss_mesh_policy_recommendations")
        and _file_contains(hfss_adapter_path, "mesh_policy_recommendations")
        and _file_contains(hfss_adapter_path, "material_slot_thickness")
        and _file_contains(hfss_adapter_path, "thin_geometry")
        and _file_contains(
            hfss_adapter_test_path,
            "test_reports_material_aware_mesh_policy_recommendations",
        )
    )
    has_hfss_material_mesh_policy_warnings = (
        has_hfss_material_mesh_policy
        and _file_contains(hfss_adapter_path, '"hfss_mesh_policy_recommendations"')
        and _file_contains(hfss_adapter_path, "_hfss_mesh_policy_loss_summary")
        and _file_contains(hfss_adapter_path, "recommendation_count")
    )
    has_hfss_mesh_policy_live_gate = (
        has_hfss_material_mesh_policy_warnings
        and _file_contains(hfss_generated_runner_smoke_path, "_mesh_policy_launch_gate")
        and _file_contains(hfss_generated_runner_smoke_path, "allow_mesh_policy_warnings")
        and _file_contains(hfss_generated_runner_smoke_path, "mesh_policy_review_note")
        and _file_contains(
            hfss_generated_runner_smoke_test_path,
            "test_generated_runner_smoke_blocks_live_launch_with_unreviewed_mesh_policy",
        )
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "test_matrix_allows_ready_dynamic_case_through_mesh_policy_gate",
        )
    )
    has_hfss_generated_runner_failure_reporting = (
        _file_contains(hfss_adapter_path, "hfss_run_report.json")
        and _file_contains(hfss_adapter_path, "hfss_output_manifest.json")
        and _file_contains(hfss_adapter_path, "release_hfss_desktop")
        and _file_contains(hfss_adapter_path, "load_hfss_class")
        and _file_contains(hfss_adapter_path, "exception_payload")
        and _file_contains(hfss_adapter_path, '"setups"')
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_writes_success_run_report_and_releases_desktop")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_writes_failure_report_when_hfss_constructor_fails")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_releases_desktop_and_reports_midrun_failure")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_writes_output_manifest_for_successful_solve_without_exports")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_overwrites_stale_output_manifest_on_solve_failure")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_output_manifest_records_release_failure")
    )
    has_hfss_generated_runner_preflight_cli = (
        _file_contains(hfss_adapter_path, '"--preflight"')
        and _file_contains(hfss_adapter_path, "generated_runner_preflight")
        and _file_contains(hfss_adapter_path, "pyaedt_hfss_importable")
        and _file_contains(hfss_adapter_path, "license_environment_hint_present")
        and _file_contains(hfss_adapter_path, "preflight_no_desktop_created")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_preflight_writes_report_without_constructing_hfss")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_preflight_fails_for_invalid_solution_type_without_launch")
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_preflight_reports_pyaedt_import_failure")
    )
    has_hfss_generated_runner_preflight_geometry_validation = (
        _file_contains(hfss_adapter_path, "geometry_lowering_valid")
        and _file_contains(hfss_adapter_path, "geometry_lowering_validation_payload")
        and _file_contains(hfss_adapter_path, "geometry_lowering_errors")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_geometry_lowering_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_unsupported_geometry_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_malformed_geometry_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_preflight_frequency_validation = (
        _file_contains(hfss_adapter_path, "setup_frequency_valid")
        and _file_contains(hfss_adapter_path, "setup_frequency_validation_payload")
        and _file_contains(hfss_adapter_path, "setup_frequency_errors")
        and _file_contains(hfss_adapter_path, "study_setup_frequency_expr")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_missing_study_frequency_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_missing_setup_frequency_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_preflight_setup_sweep_validation = (
        _file_contains(hfss_adapter_path, "setup_sweep_references_valid")
        and _file_contains(hfss_adapter_path, "setup_sweep_reference_validation_payload")
        and _file_contains(hfss_adapter_path, "setup_sweep_reference_errors")
        and _file_contains(hfss_adapter_path, "output_setup_sweep_value")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_unsupported_output_setup_sweep_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_unsupported_setup_sweep_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_setup_contract_trace = (
        has_hfss_generated_runner_preflight_frequency_validation
        and has_hfss_generated_runner_preflight_setup_sweep_validation
        and _file_contains(hfss_adapter_path, "setup_lowering_contracts_valid")
        and _file_contains(hfss_adapter_path, "setup_lowering_contracts_payload")
        and _file_contains(hfss_adapter_path, "frequency_sweep_contracts")
        and _file_contains(hfss_adapter_path, '"command": "hfss.create_setup"')
        and _file_contains(hfss_adapter_path, '"command": "hfss.create_linear_count_sweep"')
        and _file_contains(hfss_adapter_test_path, "setup_lowering_contracts_valid")
    )
    has_hfss_generated_runner_preflight_port_validation = (
        _file_contains(hfss_adapter_path, "port_excitations_valid")
        and _file_contains(hfss_adapter_path, "port_excitation_validation_payload")
        and _file_contains(hfss_adapter_path, "port_excitation_errors")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_lowerable_port_excitations_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_malformed_port_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_malformed_port_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_preflight_material_validation = (
        _file_contains(hfss_adapter_path, "material_references_valid")
        and _file_contains(hfss_adapter_path, "material_reference_validation_payload")
        and _file_contains(hfss_adapter_path, "material_reference_errors")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_material_references_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_missing_material_reference_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_missing_material_reference_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_preflight_source_boundary_validation = (
        _file_contains(hfss_adapter_path, "source_boundary_lowering_valid")
        and _file_contains(hfss_adapter_path, "source_boundary_lowering_validation_payload")
        and _file_contains(hfss_adapter_path, "source_boundary_lowering_errors")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_source_boundary_lowering_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_unsupported_source_boundary_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_unsupported_boundary_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_source_boundary_contract_trace = (
        has_hfss_generated_runner_preflight_source_boundary_validation
        and _file_contains(hfss_adapter_path, "source_lowering_contracts")
        and _file_contains(hfss_adapter_path, "boundary_lowering_contracts")
        and _file_contains(hfss_adapter_path, "lowering_contract_count")
        and _file_contains(hfss_adapter_path, '"command": "hfss.create_floquet_port"')
        and _file_contains(hfss_adapter_path, '"command": "hfss.plane_wave"')
        and _file_contains(hfss_adapter_path, '"command": "hfss.create_open_region"')
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_plane_wave_open_region_contract_without_launch",
        )
    )
    has_hfss_generated_runner_source_boundary_call_kwargs_trace = (
        has_hfss_generated_runner_source_boundary_contract_trace
        and _file_contains(hfss_adapter_path, '"call_kwargs"')
        and _file_contains(hfss_adapter_path, '"sheet_call_kwargs"')
        and _file_contains(hfss_adapter_path, "planned_object_assignment_name")
        and _file_contains(hfss_adapter_path, "planned_axis_direction_from_line")
        and _file_contains(hfss_adapter_test_path, '"call_kwargs"')
    )
    has_hfss_generated_runner_preflight_mesh_validation = (
        _file_contains(hfss_adapter_path, "mesh_refinements_valid")
        and _file_contains(hfss_adapter_path, "mesh_refinement_validation_payload")
        and _file_contains(hfss_adapter_path, "mesh_refinement_errors")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_mesh_refinements_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_invalid_mesh_refinement_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_invalid_mesh_refinement_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_preflight_output_validation = (
        _file_contains(hfss_adapter_path, "outputs_lowering_valid")
        and _file_contains(hfss_adapter_path, "output_lowering_validation_payload")
        and _file_contains(hfss_adapter_path, "output_lowering_errors")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_lowerable_outputs_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_unsupported_output_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_unsupported_output_before_constructing_hfss",
        )
    )
    has_hfss_generated_runner_output_contract_trace = (
        has_hfss_generated_runner_preflight_output_validation
        and _file_contains(hfss_adapter_path, "output_lowering_contracts")
        and _file_contains(hfss_adapter_path, "output_lowering_contract_count")
        and _file_contains(hfss_adapter_path, '"command": "hfss.export_touchstone"')
        and _file_contains(hfss_adapter_path, '"command": "hfss.post.export_report_to_csv"')
        and _file_contains(hfss_adapter_path, '"command": "hfss.post.export_field_file_on_grid"')
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_near_field_output_contract_without_launch",
        )
    )
    has_hfss_generated_runner_output_call_kwargs_trace = (
        has_hfss_generated_runner_output_contract_trace
        and _file_contains(hfss_adapter_path, '"setup_call_kwargs"')
        and _file_contains(hfss_adapter_path, '"report_call_kwargs"')
        and _file_contains(hfss_adapter_path, '"edit_sources_call_kwargs"')
        and _file_contains(hfss_adapter_path, '"export_call_args"')
        and _file_contains(hfss_adapter_path, "planned_edit_sources_assignment")
        and _file_contains(hfss_adapter_path, "planned_far_field_report_source_context")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_reports_weighted_source_group_output_contract_without_launch",
        )
    )
    has_hfss_generated_runner_mesh_policy_solve_gate = (
        _file_contains(hfss_adapter_path, "mesh_policy_recommendations_reviewed")
        and _file_contains(hfss_adapter_path, "mesh_policy_solve_errors")
        and _file_contains(hfss_adapter_path, "--allow-mesh-policy-warnings")
        and _file_contains(hfss_adapter_path, "--mesh-policy-review-note")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_warns_for_mesh_policy_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_rejects_unreviewed_mesh_policy_before_solve_hfss_construction",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_requires_mesh_policy_review_note_before_solve_hfss_construction",
        )
    )
    has_hfss_generated_runner_mesh_policy_review_audit = (
        _file_contains(hfss_adapter_path, "mesh_policy_review_audit_payload")
        and _file_contains(hfss_adapter_path, "review_note_sha256")
        and _file_contains(hfss_adapter_path, "input_sha256")
        and _file_contains(hfss_adapter_path, "recommendations_sha256")
        and _file_contains(hfss_adapter_path, "audit_integrity_sha256")
        and _file_contains(hfss_adapter_path, "review_override")
        and _file_contains(hfss_adapter_path, "review_override_integrity")
        and _file_contains(hfss_adapter_path, "verify_mesh_policy_review_audit_payload")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_records_mesh_policy_review_audit_metadata",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_detects_tampered_mesh_policy_review_audit_metadata",
        )
    )
    has_hfss_generated_runner_frequency_sweep_lowering = (
        _file_contains(hfss_adapter_path, "frequency_sweeps_valid")
        and _file_contains(hfss_adapter_path, "frequency_sweep_validation_payload")
        and _file_contains(hfss_adapter_path, "apply_frequency_sweeps")
        and _file_contains(hfss_adapter_path, "create_linear_count_sweep")
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_accepts_explicit_frequency_sweep_reference_without_launch",
        )
        and _file_contains(
            hfss_adapter_test_path,
            "test_rendered_script_preflight_fails_for_invalid_frequency_sweep_without_launch",
        )
        and _file_contains(hfss_adapter_test_path, "test_rendered_script_lowers_explicit_frequency_sweep")
    )
    hfss_live_smoke_path = root / "python" / "simulation" / "validation" / "hfss_live_smoke.py"
    hfss_live_smoke_test_path = root / "python" / "simulation" / "test_hfss_live_smoke.py"
    has_hfss_live_smoke_validator = (
        _exists(root, "python/simulation/validation/hfss_live_smoke.py")
        and _file_contains(hfss_live_smoke_path, "run_hfss_live_smoke")
        and _file_contains(hfss_live_smoke_path, "allow_launch")
        and _file_contains(hfss_live_smoke_path, "AddRadFieldSourceGroup")
        and _file_contains(hfss_live_smoke_path, "hfss.edit_sources")
        and _file_contains(hfss_live_smoke_path, "close_project(save=False)")
        and _file_contains(hfss_live_smoke_path, "release_desktop(close_projects=True, close_desktop=True)")
    )
    has_hfss_live_smoke_tests = _file_contains(
        hfss_live_smoke_test_path,
        "test_live_smoke_skip_without_allow_launch",
    ) and _file_contains(
        hfss_live_smoke_test_path,
        "test_live_smoke_releases_desktop_after_fake_run",
    )
    has_hfss_live_smoke_report = _exists(root, ".metaclaw/validation/hfss_live_smoke_latest.json")
    hfss_generated_runner_smoke_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_smoke.py"
    hfss_generated_runner_smoke_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_smoke.py"
    has_hfss_generated_runner_smoke_validator = (
        _exists(root, "python/simulation/validation/hfss_generated_runner_smoke.py")
        and _file_contains(hfss_generated_runner_smoke_path, "run_hfss_generated_runner_smoke")
        and _file_contains(hfss_generated_runner_smoke_path, "HfssPyaedtAdapter")
        and _file_contains(hfss_generated_runner_smoke_path, "validate_adapter_artifacts")
        and _file_contains(hfss_generated_runner_smoke_path, "source_group_weights")
        and _file_contains(hfss_generated_runner_smoke_path, '"--solve"')
        and _file_contains(hfss_generated_runner_smoke_path, "subprocess.run")
        and _file_contains(hfss_generated_runner_smoke_path, "close_hfss.py")
        and _file_contains(hfss_generated_runner_smoke_path, "allow_existing_hfss")
        and _file_contains(hfss_generated_runner_smoke_path, "existing_hfss_processes")
        and _file_contains(hfss_generated_runner_smoke_path, "live_preflight_failed")
        and _file_contains(hfss_generated_runner_smoke_path, "_live_run_preflight")
        and _file_contains(hfss_generated_runner_smoke_path, "_pyaedt_import_probe")
        and _file_contains(hfss_generated_runner_smoke_path, "_aedt_installation_diagnostics")
        and _file_contains(hfss_generated_runner_smoke_path, "ansysedt.exe")
        and _file_contains(hfss_generated_runner_smoke_path, "output_write_probe")
        and _file_contains(hfss_generated_runner_smoke_path, "license_environment_hint_present")
        and _file_contains(hfss_generated_runner_smoke_path, "_license_feature_probe")
        and _file_contains(hfss_generated_runner_smoke_path, "subprocess.Popen")
        and _file_contains(hfss_generated_runner_smoke_path, "runner_pid")
        and _file_contains(hfss_generated_runner_smoke_path, "runner_started_at")
        and _file_contains(hfss_generated_runner_smoke_path, "_new_hfss_processes")
        and _file_contains(hfss_generated_runner_smoke_path, "processes_started_during_runner")
        and _file_contains(hfss_generated_runner_smoke_path, "processes_remaining_after_cleanup")
        and _file_contains(hfss_generated_runner_smoke_path, "_project_stem_leftovers")
        and _file_contains(hfss_generated_runner_smoke_path, "project_stem_leftovers")
    )
    has_hfss_generated_runner_smoke_preflight_gate = (
        _file_contains(hfss_generated_runner_smoke_path, "_execute_generated_runner_preflight")
        and _file_contains(hfss_generated_runner_smoke_path, "_runner_preflight_command")
        and _file_contains(hfss_generated_runner_smoke_path, "generated_runner_preflight_failed")
        and _file_contains(hfss_generated_runner_smoke_path, "run_generated_preflight")
        and _file_contains(hfss_generated_runner_smoke_path, '"--run-generated-preflight"')
        and _file_contains(hfss_generated_runner_smoke_path, "preflight_passed")
        and _file_contains(hfss_generated_runner_smoke_path, "preflight_ready")
        and _file_contains(hfss_generated_runner_smoke_path, "live_hfss_not_enabled_after_generated_preflight")
        and _file_contains(hfss_generated_runner_smoke_path, "live_launch_readiness")
        and _file_contains(hfss_generated_runner_smoke_path, "_live_launch_readiness_report")
        and _file_contains(hfss_generated_runner_smoke_path, "process_check_disabled")
        and _file_contains(
            hfss_generated_runner_smoke_test_path,
            "test_generated_runner_smoke_blocks_launch_when_generated_preflight_fails",
        )
        and _file_contains(
            hfss_generated_runner_smoke_test_path,
            "test_generated_runner_smoke_can_run_generated_preflight_without_launch",
        )
        and _file_contains(
            hfss_generated_runner_smoke_test_path,
            "test_execute_generated_runner_preflight_runs_real_script_and_reads_report",
        )
        and _file_contains(
            hfss_generated_runner_smoke_test_path,
            "test_generated_runner_smoke_fail_on_skip_treats_preflight_ready_as_no_live_solve",
        )
        and _file_contains(
            hfss_generated_runner_smoke_test_path,
            "test_generated_runner_smoke_preflight_ready_reports_existing_process_blocker",
        )
    )
    has_hfss_generated_runner_smoke_tests = _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_skip_generates_weighted_artifacts",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_live_command_uses_solve_and_cleans_artifacts",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_blocks_live_launch_with_existing_hfss_processes_by_default",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_fails_live_launch_when_process_probe_fails",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_live_preflight_validates_import_install_executable_and_output_dir",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_resolves_relative_output_dir_for_runner_command",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_execute_generated_runner_records_real_runner_pid",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_new_hfss_processes_treats_same_pid_different_creation_as_new",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_project_stem_leftovers_reports_unlisted_same_stem_artifacts",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_records_process_delta_and_close_result",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_fails_cleanup_when_project_stem_leftover_remains",
    ) and _file_contains(
        hfss_generated_runner_smoke_test_path,
        "test_generated_runner_smoke_does_not_close_global_hfss_when_existing_processes_are_allowed",
    )
    has_hfss_generated_runner_smoke_report = _exists(root, ".metaclaw/validation/hfss_generated_runner_smoke_latest.json")
    has_hfss_generated_runner_live_success = hfss_generated_runner_live_succeeded(root)
    hfss_generated_runner_matrix_path = root / "python" / "simulation" / "validation" / "hfss_generated_runner_matrix.py"
    hfss_generated_runner_matrix_test_path = root / "python" / "simulation" / "test_hfss_generated_runner_matrix.py"
    has_hfss_generated_runner_review_note_report_redaction = (
        _file_contains(hfss_generated_runner_smoke_path, "_review_note_report_metadata")
        and _file_contains(hfss_generated_runner_smoke_path, "_redacted_runner_command")
        and _file_contains(hfss_generated_runner_smoke_path, "_sanitize_report_for_persistence")
        and _file_contains(hfss_generated_runner_smoke_path, "mesh_policy_review_note_audit")
        and _file_contains(hfss_generated_runner_smoke_path, "<redacted:mesh_policy_review_note>")
        and _file_contains(hfss_generated_runner_matrix_path, "mesh_policy_review_note_audit")
        and _file_contains(hfss_generated_runner_matrix_path, "_redacted_runner_command")
        and _file_contains(hfss_generated_runner_matrix_path, "_sanitize_report_for_persistence")
        and _file_contains(hfss_generated_runner_smoke_test_path, "test_generated_runner_smoke_live_command_uses_solve_and_cleans_artifacts")
        and _file_contains(hfss_generated_runner_smoke_test_path, "test_execute_generated_runner_preflight_runs_real_script_and_reads_report")
        and _file_contains(hfss_generated_runner_smoke_test_path, "test_finalize_report_sanitizes_legacy_mesh_policy_review_note_leaks")
        and _file_contains(hfss_generated_runner_smoke_test_path, "<redacted:mesh_policy_review_note>")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_matrix_redacts_mesh_policy_review_note_in_saved_report")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_matrix_finalize_sanitizes_legacy_mesh_policy_review_note_leaks")
    )
    has_hfss_generated_runner_matrix = (
        _exists(root, "python/simulation/validation/hfss_generated_runner_matrix.py")
        and _file_contains(hfss_generated_runner_matrix_path, "run_hfss_generated_runner_matrix")
        and _file_contains(hfss_generated_runner_matrix_path, "weighted_floquet_source_group")
        and _file_contains(hfss_generated_runner_matrix_path, "mixed_source_group_reports")
        and _file_contains(hfss_generated_runner_matrix_path, "terminal_sheet_source_group")
        and _file_contains(hfss_generated_runner_matrix_path, "terminal_lumped_source_group")
        and _file_contains(hfss_generated_runner_matrix_path, "lumped_port_touchstone")
        and _file_contains(hfss_generated_runner_matrix_path, "wave_port_touchstone")
        and _file_contains(hfss_generated_runner_matrix_path, "near_field_explicit_grid")
        and _file_contains(hfss_generated_runner_matrix_path, "layered_packaging_material_grid")
        and _file_contains(hfss_generated_runner_matrix_path, "body_material_grid_mesh_refinement")
        and _file_contains(hfss_generated_runner_matrix_path, "dynamic_body_packaging_mesh_refinement")
        and _file_contains(hfss_generated_runner_matrix_path, "_execute_generated_runner_preflight")
        and _file_contains(hfss_generated_runner_matrix_path, "_finish_live_cleanup")
    )
    has_hfss_generated_runner_matrix_tests = _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_translates_expected_fixture_variants_without_launch",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_lumped_port_case",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_blocks_known_bad_terminal_case_before_generated_preflight",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_terminal_sheet_source_group_case",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_terminal_matrix_fixture_port_sheet_touches_patch_and_ground",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "mixed_source_group_reports",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "terminal_sheet_source_group",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "terminal_lumped_source_group",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "near_field_explicit_grid",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "body_material_grid_mesh_refinement",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_body_mesh_case",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "dynamic_body_packaging_mesh_refinement",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_dynamic_mesh_case",
    )
    has_hfss_generated_runner_matrix_mesh_case = _file_contains(
        hfss_generated_runner_matrix_path,
        "body_material_grid_mesh_refinement",
    ) and _file_contains(
        hfss_generated_runner_matrix_path,
        "expected_mesh_refinements",
    )
    has_hfss_generated_runner_matrix_mesh_tests = _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_body_mesh_case",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "mesh_refinements",
    )
    has_hfss_generated_runner_matrix_dynamic_mesh_case = _file_contains(
        hfss_generated_runner_matrix_path,
        "dynamic_body_packaging_mesh_refinement",
    ) and _file_contains(
        hfss_generated_runner_matrix_path,
        "unsupported_node_motion",
    ) and _file_contains(
        hfss_generated_runner_matrix_path,
        "node_bag_front",
    )
    has_hfss_generated_runner_matrix_dynamic_mesh_tests = _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_dynamic_mesh_case",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "expected_loss:unsupported_node_motion",
    )
    has_hfss_generated_runner_matrix_layered_packaging_case = _file_contains(
        hfss_generated_runner_matrix_path,
        "layered_packaging_material_grid",
    ) and _file_contains(
        hfss_generated_runner_matrix_test_path,
        "test_matrix_runs_real_generated_preflight_for_layered_packaging_case",
    )
    has_hfss_generated_runner_matrix_setup_script_contract = (
        _file_contains(hfss_generated_runner_matrix_path, "hfss_plane_wave_auto_excitation")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_open_region_auto_boundary")
        and _file_contains(hfss_generated_runner_matrix_path, "script_needles")
        and _file_contains(hfss_generated_runner_matrix_path, "create_plane_wave_excitations")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.plane_wave")
        and _file_contains(hfss_generated_runner_matrix_path, "create_open_region_boundaries")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.create_open_region")
    )
    has_hfss_generated_runner_matrix_export_script_contract = (
        _file_contains(hfss_generated_runner_matrix_path, "hfss_sparameter_touchstone_auto_export")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_far_field_source_group_weighted_auto_export")
        and _file_contains(hfss_generated_runner_matrix_path, "script_needles")
        and _file_contains(hfss_generated_runner_matrix_path, "export_sparameter_touchstone_outputs")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.export_touchstone")
        and _file_contains(hfss_generated_runner_matrix_path, "export_far_field_csv_outputs")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.insert_infinite_sphere")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.post.reports_by_category.far_field")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.post.export_report_to_csv")
    )
    has_hfss_generated_runner_matrix_auto_loss_script_contract = (
        _file_contains(hfss_generated_runner_matrix_path, "AUTO_LOWERING_SCRIPT_NEEDLES")
        and _file_contains(hfss_generated_runner_matrix_path, "_script_needles_for_case")
        and _file_contains(hfss_generated_runner_matrix_path, "_auto_lowering_loss_codes")
        and _file_contains(hfss_generated_runner_matrix_path, "auto_loss_script_contract")
        and _file_contains(hfss_generated_runner_matrix_path, "_matrix_auto_loss_script_contract_summary")
        and _file_contains(hfss_generated_runner_matrix_path, "auto_loss_script_contract_summary")
        and _file_contains(hfss_generated_runner_matrix_path, "observed_loss_codes")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_floquet_auto_port_sheet")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.assign_lattice_pair")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_far_field_terminal_source_weighted_auto_export")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_near_field_volume_auto_export")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss.post.export_field_file_on_grid")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_expected_loss_codes_imply_generated_script_needles")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_observed_auto_loss_codes_imply_generated_script_needles")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_unmapped_observed_auto_loss_code_fails_script_contract")
        and _file_contains(hfss_generated_runner_matrix_test_path, "synthetic_unmapped")
    )
    has_hfss_generated_runner_matrix_compact_summary_cli = (
        _file_contains(hfss_generated_runner_matrix_path, "_compact_matrix_summary")
        and _file_contains(hfss_generated_runner_matrix_path, "--summary")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_compact_summary_surfaces_contract_preflight_and_cleanup_status")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_main_summary_prints_compact_payload_without_full_cases")
    )
    has_hfss_generated_runner_matrix_compact_summary_artifact = (
        _file_contains(hfss_generated_runner_matrix_path, "DEFAULT_SUMMARY_REPORT_PATH")
        and _file_contains(hfss_generated_runner_matrix_path, "summary_report_path")
        and _file_contains(hfss_generated_runner_matrix_path, "--summary-report")
        and _file_contains(hfss_generated_runner_matrix_path, "--no-summary-report")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_matrix_writes_compact_summary_report_from_real_translation")
    )
    has_hfss_generated_runner_matrix_compact_summary_validation = (
        _file_contains(hfss_generated_runner_matrix_path, "validate_compact_matrix_summary")
        and _file_contains(hfss_generated_runner_matrix_path, "summary_report_validation")
        and _file_contains(hfss_generated_runner_matrix_path, "summary_no_cases_payload")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_compact_summary_validator_rejects_cases_payload")
        and _file_contains(hfss_generated_runner_matrix_test_path, "validate_compact_matrix_summary(full_report, summary)")
    )
    has_hfss_generated_runner_matrix_compact_summary_validation_cli = (
        _file_contains(hfss_generated_runner_matrix_path, "validate_compact_matrix_summary_artifacts")
        and _file_contains(hfss_generated_runner_matrix_path, "--validate-summary-report")
        and _file_contains(hfss_generated_runner_matrix_path, "return 0 if validation.get(\"success\") else 4")
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "test_validate_summary_report_cli_checks_existing_artifacts_without_rerun",
        )
        and _file_contains(hfss_generated_runner_matrix_test_path, "matrix should not rerun for artifact validation")
    )
    has_hfss_generated_runner_matrix_compact_summary_validation_artifact = (
        _file_contains(hfss_generated_runner_matrix_path, "DEFAULT_SUMMARY_VALIDATION_REPORT_PATH")
        and _file_contains(hfss_generated_runner_matrix_path, "write_compact_matrix_summary_validation_report")
        and _file_contains(hfss_generated_runner_matrix_path, "--summary-validation-report")
        and _file_contains(hfss_generated_runner_matrix_path, "--no-summary-validation-report")
        and _file_contains(hfss_generated_runner_matrix_test_path, "matrix_summary_validation.json")
        and _file_contains(hfss_generated_runner_matrix_test_path, "validation_report_path")
    )
    has_hfss_generated_runner_matrix_compact_summary_design_loop_refresh = (
        _file_contains(design_loop_path, "refresh_hfss_compact_summary_validation")
        and _file_contains(design_loop_path, "verify_hfss_summary")
        and _file_contains(design_loop_path, "--verify-hfss-summary")
        and _file_contains(design_loop_path, "hfss_compact_summary_verification")
        and _file_contains(
            root / "python" / "simulation" / "test_design_iteration_loop.py",
            "test_loop_refreshes_hfss_compact_summary_validation_artifact",
        )
    )
    has_hfss_generated_runner_matrix_compact_summary_app_refresh = (
        _file_contains(app_path, "verify_hfss_summary=verify_hfss_summary")
        and _file_contains(app_path, "no_hfss_summary_verification")
        and _file_contains(index_template_path, "verify_hfss_summary")
        and _file_contains(
            dynamic_app_test_path,
            "test_design_iteration_job_refreshes_hfss_summary_by_default",
        )
    )
    has_hfss_generated_runner_matrix_compact_summary_validation_state = (
        _file_contains(design_loop_path, "hfss_generated_runner_matrix_summary_validation_status")
        and _file_contains(design_loop_path, "hfss_compact_summary_validation")
        and _file_contains(design_loop_path, "_hfss_compact_summary_validation_evidence")
        and _file_contains(dynamic_app_test_path, "hfss_compact_summary_validation")
        and _file_contains(index_template_path, "renderHfssCompactSummaryValidation")
    )
    has_hfss_generated_runner_matrix_contract_count_summary = (
        _file_contains(hfss_generated_runner_matrix_path, "_contract_preflight_summary")
        and _file_contains(hfss_generated_runner_matrix_path, "source_boundary_call_kwargs_contract_count")
        and _file_contains(hfss_generated_runner_matrix_path, "output_call_kwargs_contract_count")
        and _file_contains(hfss_generated_runner_matrix_test_path, "contract_preflight")
        and _file_contains(design_loop_path, "_hfss_compact_summary_contract_preflight")
    )
    has_hfss_generated_runner_matrix_translation_block_summary = (
        _file_contains(hfss_generated_runner_matrix_path, "_translation_block_summary")
        and _file_contains(hfss_generated_runner_matrix_path, "translation_blocks")
        and _file_contains(hfss_generated_runner_matrix_path, "expected_translation_error:")
        and _file_contains(hfss_generated_runner_matrix_test_path, "translation_blocks")
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "hfss_terminal_lumped_port_solid_conductors_unsupported",
        )
    )
    has_hfss_generated_runner_matrix_translation_block_repair_summary = (
        has_hfss_generated_runner_matrix_translation_block_summary
        and _file_contains(hfss_generated_runner_matrix_path, "_translation_block_repair_summaries")
        and _file_contains(hfss_generated_runner_matrix_path, "repair_summaries")
        and _file_contains(hfss_generated_runner_matrix_test_path, "repair_summaries")
        and _file_contains(design_loop_path, "repair_summaries")
    )
    has_hfss_generated_runner_matrix_translation_block_repair_policy_validation = (
        has_hfss_generated_runner_matrix_translation_block_repair_summary
        and _file_contains(hfss_generated_runner_matrix_path, "_compact_summary_repair_policy_issues")
        and _file_contains(hfss_generated_runner_matrix_path, "summary_translation_block_repair_policy")
        and _file_contains(hfss_generated_runner_matrix_path, "requires_user_acceptance_not_true")
        and _file_contains(hfss_generated_runner_matrix_path, "solver_execution_not_false")
        and _file_contains(hfss_generated_runner_matrix_test_path, "summary_translation_block_repair_policy")
        and _file_contains(hfss_generated_runner_matrix_test_path, "solver_execution_not_false")
    )
    has_hfss_generated_runner_matrix_terminal_fixture_validation = (
        _file_contains(hfss_generated_runner_matrix_path, "_terminal_lumped_source_group_fixture_validation")
        and _file_contains(hfss_generated_runner_matrix_path, "fixture_validation")
        and _file_contains(hfss_generated_runner_matrix_path, "terminal_fixture_line_start_contacts_signal")
        and _file_contains(hfss_generated_runner_matrix_path, "terminal_fixture_line_end_contacts_reference")
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "test_terminal_matrix_fixture_validation_rejects_detached_integration_line",
        )
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "fixture_validation:terminal_fixture_line_start_contacts_signal",
        )
    )
    has_hfss_generated_runner_matrix_terminal_sheet_source_case = (
        _file_contains(hfss_generated_runner_matrix_path, "terminal_sheet_source_group")
        and _file_contains(hfss_generated_runner_matrix_path, "node_terminal_signal_sheet")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_far_field_terminal_source_weighted_auto_export")
        and _file_contains(hfss_generated_runner_matrix_test_path, "test_matrix_runs_real_generated_preflight_for_terminal_sheet_source_group_case")
        and _file_contains(hfss_generated_runner_matrix_test_path, "generated_runner_preflight")
    )
    has_hfss_generated_runner_matrix_license_retry = (
        _file_contains(hfss_generated_runner_matrix_path, "run_hfss_generated_runner_matrix_license_gated_retry")
        and _file_contains(hfss_generated_runner_matrix_path, "hfss_generated_runner_matrix_retry_latest.yaml")
        and _file_contains(hfss_generated_runner_matrix_path, '"--license-gated-retry"')
        and _file_contains(hfss_generated_runner_matrix_path, "live_license_feature_gate")
        and _file_contains(hfss_generated_runner_matrix_path, "license_feature_unavailable")
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "test_matrix_license_gated_retry_defers_zero_license_without_launch",
        )
        and _file_contains(
            hfss_generated_runner_matrix_test_path,
            "test_matrix_blocks_zero_license_feature_before_live_launch",
        )
    )
    has_hfss_terminal_solid_conductor_repair_recipe = (
        _file_contains(hfss_adapter_path, "_lumped_port_terminal_conductor_repair")
        and _file_contains(hfss_adapter_path, "terminal_sheet_conductor_conversion")
        and _file_contains(hfss_adapter_path, "preflight_supported_live_unproven")
        and _file_contains(hfss_adapter_test_path, "test_blocks_terminal_lumped_port_with_solid_conductor_nodes")
        and _file_contains(hfss_adapter_test_path, "node_patch_terminal_sheet")
        and _file_contains(hfss_generated_runner_matrix_test_path, "terminal_sheet_conductor_conversion")
    )
    has_hfss_generated_runner_matrix_report = _exists(root, ".metaclaw/validation/hfss_generated_runner_matrix_latest.yaml")
    has_hfss_generated_runner_matrix_live_success = hfss_generated_runner_matrix_live_succeeded(root)
    has_hfss_generated_runner_matrix_weighted_live_success = hfss_generated_runner_matrix_live_succeeded(
        root,
        "weighted_floquet_source_group",
    )
    has_hfss_generated_runner_matrix_terminal_live_success = hfss_generated_runner_matrix_live_succeeded(
        root,
        "terminal_lumped_source_group",
    )
    hfss_stackup_terminal_smoke_path = root / "python" / "simulation" / "validation" / "hfss_stackup_terminal_smoke.py"
    hfss_stackup_terminal_smoke_test_path = root / "python" / "simulation" / "test_hfss_stackup_terminal_smoke.py"
    has_hfss_stackup_terminal_smoke_validator = (
        _exists(root, "python/simulation/validation/hfss_stackup_terminal_smoke.py")
        and _file_contains(hfss_stackup_terminal_smoke_path, "run_hfss_stackup_terminal_smoke")
        and _file_contains(hfss_stackup_terminal_smoke_path, "Stackup3D")
        and _file_contains(hfss_stackup_terminal_smoke_path, "create_lumped_port")
        and _file_contains(hfss_stackup_terminal_smoke_path, '"solution_type": "Terminal"')
        and _file_contains(hfss_stackup_terminal_smoke_path, "analyze_setup")
        and _file_contains(hfss_stackup_terminal_smoke_path, "export_results")
        and _file_contains(hfss_stackup_terminal_smoke_path, "_finish_live_cleanup")
        and _file_contains(hfss_stackup_terminal_smoke_path, "allow_existing_hfss")
        and _file_contains(hfss_stackup_terminal_smoke_path, "live_license_feature_gate")
        and _file_contains(hfss_stackup_terminal_smoke_path, "license_feature_unavailable")
        and _file_contains(hfss_stackup_terminal_smoke_path, '"--allow-unavailable-license-feature"')
        and _file_contains(hfss_stackup_terminal_smoke_path, "hfss_stackup_terminal_smoke_history.yaml")
        and _file_contains(hfss_stackup_terminal_smoke_path, "_update_history")
        and _file_contains(hfss_stackup_terminal_smoke_path, '"--history-report"')
    )
    has_hfss_stackup_terminal_license_retry = (
        _file_contains(hfss_stackup_terminal_smoke_path, "run_hfss_stackup_terminal_license_gated_retry")
        and _file_contains(hfss_stackup_terminal_smoke_path, "hfss_stackup_terminal_retry_latest.yaml")
        and _file_contains(hfss_stackup_terminal_smoke_path, '"--license-gated-retry"')
        and _file_contains(
            hfss_stackup_terminal_smoke_test_path,
            "test_stackup_terminal_license_gated_retry_defers_zero_license_without_launch",
        )
        and _file_contains(
            hfss_stackup_terminal_smoke_test_path,
            "test_stackup_terminal_license_gated_retry_delegates_when_ready_and_allowed",
        )
    )
    has_hfss_stackup_terminal_retry_decision = (
        has_hfss_stackup_terminal_license_retry
        and _file_contains(hfss_stackup_terminal_smoke_path, "_stackup_terminal_retry_decision")
        and _file_contains(hfss_stackup_terminal_smoke_path, '"defer_before_launch"')
        and _file_contains(hfss_stackup_terminal_smoke_path, '"ready_for_supervised_launch"')
        and _file_contains(hfss_stackup_terminal_smoke_path, '"not_ready_for_supervised_launch"')
        and _file_contains(hfss_stackup_terminal_smoke_test_path, 'report["retry_decision"]["decision"]')
    )
    has_hfss_stackup_terminal_smoke_tests = _file_contains(
        hfss_stackup_terminal_smoke_test_path,
        "test_stackup_terminal_smoke_skip_without_import_or_launch",
    ) and _file_contains(
        hfss_stackup_terminal_smoke_test_path,
        "test_stackup_terminal_live_path_solves_exports_and_cleans_project",
    ) and _file_contains(
        hfss_stackup_terminal_smoke_test_path,
        "test_stackup_terminal_live_blocks_existing_hfss_before_import",
    ) and _file_contains(
        hfss_stackup_terminal_smoke_test_path,
        "test_stackup_terminal_live_blocks_zero_license_feature_before_launch",
    ) and _file_contains(
        hfss_stackup_terminal_smoke_test_path,
        "test_stackup_terminal_history_preserves_blocked_and_preflight_runs",
    )
    has_hfss_stackup_terminal_smoke_report = _exists(root, ".metaclaw/validation/hfss_stackup_terminal_smoke_latest.yaml")
    has_hfss_stackup_terminal_smoke_history = _exists(
        root,
        ".metaclaw/validation/hfss_stackup_terminal_smoke_history.yaml",
    )
    has_hfss_stackup_terminal_license_retry_report = _exists(
        root,
        ".metaclaw/validation/hfss_stackup_terminal_retry_latest.yaml",
    )
    has_hfss_stackup_terminal_live_success = hfss_stackup_terminal_live_succeeded(root)
    has_hfss_stackup_terminal_license_unavailable = hfss_stackup_terminal_license_feature_unavailable(root)
    has_hfss_stackup_terminal_license_retry_deferred = hfss_stackup_terminal_retry_deferred(root)
    hfss_manual_review_regression_path = root / "python" / "simulation" / "validation" / "hfss_manual_review_regression.py"
    hfss_manual_review_regression_test_path = root / "python" / "simulation" / "test_hfss_manual_review_regression.py"
    has_hfss_manual_review_regression = (
        _exists(root, "python/simulation/validation/hfss_manual_review_regression.py")
        and _file_contains(hfss_manual_review_regression_path, "run_hfss_manual_review_regression")
        and _file_contains(hfss_manual_review_regression_path, "LOWERABLE_REGRESSION_CASES")
        and _file_contains(hfss_manual_review_regression_path, "MANUAL_REVIEW_REGRESSION_CASES")
        and _file_contains(hfss_manual_review_regression_path, "HFSS_MANUAL_REVIEW_CODES")
        and _file_contains(hfss_manual_review_regression_path, "forbidden_manual_review_codes")
        and _file_contains(hfss_manual_review_regression_path, "expected_auto_codes")
        and _file_contains(hfss_manual_review_regression_path, "hfss_far_field_source_group_weighted_auto_export")
        and _file_contains(hfss_manual_review_regression_path, "hfss_lumped_port_auto_sheet")
        and _file_contains(hfss_manual_review_regression_path, "hfss_wave_port_auto_sheet")
        and _file_contains(hfss_manual_review_regression_path, "hfss_sparameter_csv_auto_export")
        and _file_contains(hfss_manual_review_regression_path, "hfss_near_field_volume_auto_export")
        and _file_contains(hfss_manual_review_regression_path, "validate_adapter_artifacts")
    )
    has_hfss_manual_review_regression_tests = _file_contains(
        hfss_manual_review_regression_test_path,
        "test_manual_review_regression_covers_lowerable_cases",
    ) and _file_contains(
        hfss_manual_review_regression_test_path,
        "test_manual_review_regression_covers_expected_manual_review_cases",
    )
    has_body_material_grid_hfss_regression = _file_contains(
        hfss_manual_review_regression_path,
        "body_material_grid_near_field_explicit_grid",
    ) and _file_contains(
        hfss_manual_review_regression_test_path,
        "body_material_grid_near_field_explicit_grid",
    )
    has_dynamic_body_package_hfss_regression = _file_contains(
        hfss_manual_review_regression_path,
        "dynamic_body_packaging_static_snapshot_with_motion_warning",
    ) and _file_contains(
        hfss_manual_review_regression_test_path,
        "dynamic_body_packaging_static_snapshot_with_motion_warning",
    )
    has_hfss_expanded_motion_snapshot_regression = _file_contains(
        hfss_manual_review_regression_path,
        "dynamic_body_packaging_expanded_snapshot_without_motion_warning",
    ) and _file_contains(
        hfss_manual_review_regression_test_path,
        "dynamic_body_packaging_expanded_snapshot_without_motion_warning",
    )
    has_hfss_manual_review_regression_report = _exists(root, ".metaclaw/validation/hfss_manual_review_regression_latest.json")
    has_sionna_adapter = _exists(root, "python/simulation/adapters/sionna_adapter.py")
    has_sionna_adapter_tests = _exists(root, "python/simulation/test_sionna_adapter.py")
    has_cross_solver_validation = _exists(root, "python/simulation/validation/cross_solver.py")
    cross_solver_test_path = root / "python" / "simulation" / "test_cross_solver_validation.py"
    has_cross_solver_tests = _exists(root, "python/simulation/test_cross_solver_validation.py")
    has_cross_solver_report = _exists(root, ".metaclaw/validation/cross_solver_latest.json")
    motion_snapshot_batch_path = root / "python" / "simulation" / "validation" / "motion_snapshot_batch.py"
    motion_snapshot_batch_test_path = root / "python" / "simulation" / "test_motion_snapshot_batch.py"
    simir_motion_path = root / "python" / "simulation" / "simir" / "motion.py"
    simir_motion_test_path = root / "python" / "simulation" / "test_simir_motion.py"
    has_motion_snapshot_batch_validation = (
        _file_contains(motion_snapshot_batch_path, "run_motion_snapshot_batch_validation")
        and _file_contains(motion_snapshot_batch_path, "expand_motion_snapshots")
        and _file_contains(motion_snapshot_batch_path, "validate_adapter_artifacts")
    )
    has_motion_snapshot_batch_tests = (
        _file_contains(motion_snapshot_batch_test_path, "test_batch_expands_moving_fixture_and_validates_hfss_artifacts")
        and _file_contains(motion_snapshot_batch_test_path, "unsupported_node_motion")
    )
    has_motion_snapshot_batch_report = _exists(root, ".metaclaw/validation/motion_snapshot_batch_latest.yaml")
    has_motion_relation_policy_validation = (
        _file_contains(simir_motion_path, "_snapshot_relation_policy_errors")
        and _file_contains(simir_motion_path, "SUPPORTED_INTERPOLATION_POLICIES")
        and _file_contains(simir_motion_test_path, "test_rejects_containment_relation_drift_for_moving_container")
        and _file_contains(simir_motion_test_path, "test_rejects_linear_interpolation_policy")
        and _file_contains(motion_snapshot_batch_path, "motion_policy")
        and _file_contains(motion_snapshot_batch_test_path, "preserve_strict_relation_offsets")
    )
    dynamic_scene_gate_path = root / "python" / "simulation" / "validation" / "hfss_dynamic_scene_gate.py"
    dynamic_scene_gate_test_path = root / "python" / "simulation" / "test_hfss_dynamic_scene_gate.py"
    has_dynamic_scene_live_gate = (
        _file_contains(dynamic_scene_gate_path, "run_hfss_dynamic_scene_live_gate")
        and _file_contains(dynamic_scene_gate_path, "motion_snapshot_batch_report_stale")
        and _file_contains(dynamic_scene_gate_path, "license_feature_unavailable")
        and _file_contains(dynamic_scene_gate_path, "existing_hfss_processes")
        and _file_contains(dynamic_scene_gate_test_path, "test_gate_blocks_zero_electronics_desktop_license")
        and _exists(root, ".metaclaw/validation/hfss_dynamic_scene_live_gate_latest.yaml")
    )
    has_dynamic_scene_gate_integration = (
        has_dynamic_scene_live_gate
        and _file_contains(root / "python" / "simulation" / "app.py", "_enforce_dynamic_scene_live_gate")
        and _file_contains(root / "python" / "simulation" / "app.py", "hfss_dynamic_scene_gate")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "renderDynamicSceneLiveGate")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_enforces_gate_for_explicit_dynamic_live_launch",
        )
    )
    has_dynamic_scene_gate_transcript_coverage = (
        has_dynamic_scene_gate_integration
        and _file_contains(root / "python" / "simulation" / "app.py", "_dynamic_scene_live_command_params")
        and _file_contains(root / "python" / "simulation" / "app.py", "router\": \"native\"")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "latestJobLog")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_web_command_dynamic_scene_gate_blocker_reaches_job_transcript",
        )
    )
    has_dynamic_scene_mesh_policy_gate_integration = (
        has_dynamic_scene_gate_integration
        and _file_contains(dynamic_scene_gate_path, "_mesh_policy_gate")
        and _file_contains(dynamic_scene_gate_path, "mesh_manifest_path")
        and _file_contains(root / "python" / "simulation" / "app.py", "requires_mesh_policy_gate")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "dynamic-gate-manifest")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_command_parses_mesh_policy_review_controls",
        )
    )
    has_dynamic_scene_mesh_manifest_auto_discovery = (
        has_dynamic_scene_mesh_policy_gate_integration
        and _file_contains(root / "python" / "simulation" / "app.py", "_resolve_dynamic_scene_mesh_manifest")
        and _file_contains(root / "python" / "simulation" / "app.py", "HFSS_MANIFEST_DISCOVERY_REPORT_FILES")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_report_auto_discovers_manifest_from_output_dir",
        )
    )
    has_dynamic_scene_hfss_artifact_state = (
        has_dynamic_scene_mesh_manifest_auto_discovery
        and _file_contains(root / "python" / "simulation" / "app.py", "_record_hfss_artifact_state")
        and _file_contains(root / "python" / "simulation" / "app.py", "last_hfss_manifest_path")
        and _file_contains(root / "python" / "simulation" / "app.py", "_hfss_artifact_state_payload")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_resolver_prefers_recorded_state_before_output_dir_discovery",
        )
    )
    has_dynamic_scene_persisted_hfss_artifact_state = (
        has_dynamic_scene_hfss_artifact_state
        and _file_contains(root / "python" / "simulation" / "app.py", "HFSS_ARTIFACT_STATE_FILE")
        and _file_contains(root / "python" / "simulation" / "app.py", "_persist_hfss_artifact_state")
        and _file_contains(root / "python" / "simulation" / "app.py", "_restore_hfss_artifact_state")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "renderHfssArtifacts")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_records_hfss_artifact_state_persists_and_restores",
        )
    )
    has_dynamic_scene_hfss_artifact_controls = (
        has_dynamic_scene_persisted_hfss_artifact_state
        and _file_contains(root / "python" / "simulation" / "app.py", "api_hfss_artifacts_clear")
        and _file_contains(root / "python" / "simulation" / "app.py", "_clear_hfss_artifact_state")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "useLatestHfssArtifact")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "clearHfssArtifactState")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_hfss_artifact_state_api_exposes_and_clears_state",
        )
    )
    has_dynamic_scene_hfss_artifact_mesh_review_summary = (
        has_dynamic_scene_hfss_artifact_controls
        and _file_contains(root / "python" / "simulation" / "app.py", "_hfss_manifest_mesh_policy_payload")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "Mesh review targets")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_hfss_artifact_state_includes_mesh_policy_recommendations_from_manifest",
        )
    )
    has_dynamic_scene_hfss_review_note_scaffold = (
        has_dynamic_scene_hfss_artifact_mesh_review_summary
        and _file_contains(root / "python" / "simulation" / "app.py", "_hfss_mesh_policy_review_note_scaffold")
        and _file_contains(root / "python" / "simulation" / "app.py", "api_hfss_artifacts_review_note_scaffold")
        and _file_contains(root / "python" / "simulation" / "app.py", "hfss_mesh_policy_review_note_unedited")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "draftMeshPolicyReviewNote")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "reviewNoteMatchesScaffold")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "reviewNoteHasPlaceholder")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_blocks_unedited_review_note_scaffold",
        )
    )
    has_dynamic_scene_hfss_review_note_audit = (
        has_dynamic_scene_hfss_review_note_scaffold
        and _file_contains(root / "python" / "simulation" / "app.py", "HFSS_MESH_POLICY_REVIEW_DIR")
        and _file_contains(root / "python" / "simulation" / "app.py", "_persist_hfss_mesh_policy_review_audit")
        and _file_contains(root / "python" / "simulation" / "app.py", "latest_mesh_policy_review_audit")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "Latest mesh review audit")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_persists_edited_review_note_audit",
        )
    )
    has_dynamic_scene_hfss_review_note_report_redaction = (
        _file_contains(dynamic_scene_gate_path, "mesh_policy_review_note_audit")
        and _file_contains(dynamic_scene_gate_path, "_sanitize_report_for_persistence")
        and _file_contains(dynamic_scene_gate_test_path, "test_finalize_report_sanitizes_legacy_review_note_fields")
        and _file_contains(dynamic_scene_gate_test_path, "test_gate_accepts_reviewed_mesh_policy_manifest_recommendations")
    )
    has_dynamic_scene_hfss_review_audit_reference_gate = (
        has_dynamic_scene_hfss_review_note_audit
        and _file_contains(root / "python" / "simulation" / "app.py", "_verify_hfss_mesh_policy_review_audit_reference")
        and _file_contains(root / "python" / "simulation" / "app.py", "hfss_mesh_policy_review_audit_reference_required")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "mesh_policy_review_audit_id")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_allows_reviewed_mesh_with_matching_latest_audit",
        )
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_blocks_reviewed_mesh_when_latest_audit_manifest_hash_mismatches",
        )
    )
    has_dynamic_scene_hfss_review_audit_integrity_gate = (
        has_dynamic_scene_hfss_review_audit_reference_gate
        and _file_contains(root / "python" / "simulation" / "app.py", "_load_verified_hfss_mesh_policy_review_audit_record")
        and _file_contains(root / "python" / "simulation" / "app.py", "audit_file_sha256")
        and _file_contains(root / "python" / "simulation" / "app.py", "record_integrity_sha256")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_blocks_reviewed_mesh_when_audit_record_is_tampered",
        )
    )
    has_dynamic_scene_hfss_review_audit_hmac_attestation = (
        has_dynamic_scene_hfss_review_audit_integrity_gate
        and _file_contains(root / "python" / "simulation" / "app.py", "HFSS_MESH_POLICY_REVIEW_HMAC_KEY_ENV")
        and _file_contains(root / "python" / "simulation" / "app.py", "_sign_hfss_mesh_policy_review_audit_record")
        and _file_contains(root / "python" / "simulation" / "app.py", "_verify_hfss_mesh_policy_review_audit_attestation")
        and _file_contains(root / "python" / "simulation" / "app.py", "hfss_mesh_policy_review_attestation_mismatch")
        and _file_contains(root / "python" / "simulation" / "templates" / "index.html", "Review attestation")
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_allows_reviewed_mesh_with_hmac_attestation",
        )
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_dynamic_scene_live_gate_blocks_reviewed_mesh_when_hmac_attestation_is_tampered",
        )
    )
    has_dynamic_scene_dynamic_body_gate_fixture = (
        _file_contains(
            dynamic_scene_gate_test_path,
            "test_gate_accepts_dynamic_body_manifest_after_mesh_policy_refinement",
        )
        and _file_contains(
            root / "python" / "simulation" / "test_dynamic_scene_gate_app.py",
            "test_design_iteration_status_surfaces_generated_dynamic_body_gate_readiness",
        )
        and _file_contains(hfss_generated_runner_matrix_test_path, "dynamic_body_packaging_mesh_refinement")
    )
    has_body_material_grid_cross_solver_tests = _file_contains(
        cross_solver_test_path,
        "fixture_body_material_grid",
    ) and _file_contains(
        cross_solver_test_path,
        "grid_samples",
    )
    has_dynamic_body_package_cross_solver_tests = _file_contains(
        cross_solver_test_path,
        "fixture_dynamic_body_packaged_fruit",
    ) and _file_contains(
        cross_solver_test_path,
        "unsupported_node_motion",
    )
    has_offline_body_material_grid_regression = (
        has_body_material_grid_fixture
        and has_body_material_grid_fixture_tests
        and has_body_material_grid_hfss_regression
        and has_body_material_grid_cross_solver_tests
    )
    has_offline_dynamic_body_package_regression = (
        has_dynamic_body_package_fixture
        and has_dynamic_body_package_fixture_tests
        and has_dynamic_body_package_hfss_regression
        and has_dynamic_body_package_cross_solver_tests
        and has_adapter_motion_loss
    )
    has_motion_snapshot_expansion_regression = (
        has_offline_dynamic_body_package_regression
        and has_simir_motion_snapshot_helper
        and has_simir_motion_snapshot_tests
        and has_hfss_expanded_motion_snapshot_regression
    )
    has_motion_snapshot_batch_regression = (
        has_motion_snapshot_expansion_regression
        and has_motion_snapshot_batch_validation
        and has_motion_snapshot_batch_tests
        and has_motion_snapshot_batch_report
    )
    has_api_adapter_selection = _exists(root, "python/simulation/simir/adapter_selection.py")
    has_material_grounding = _exists(root, "python/simulation/simir/material_grounding.py")
    api_compat_test_path = root / "python" / "simulation" / "test_simir_api_compatibility.py"
    has_api_compat_tests = _exists(root, "python/simulation/test_simir_api_compatibility.py")
    app_path = root / "python" / "simulation" / "app.py"
    design_loop_path = root / "python" / "simulation" / "design_iteration_loop.py"
    index_template_path = root / "python" / "simulation" / "templates" / "index.html"
    geometry_template_path = root / "python" / "simulation" / "templates" / "3d.html"
    scene_template_path = root / "python" / "simulation" / "templates" / "scene.html"
    dynamic_app_test_path = root / "python" / "simulation" / "test_dynamic_scene_gate_app.py"
    material_store_path = root / "python" / "simulation" / "materials" / "store.py"
    material_grounding_path = root / "python" / "simulation" / "simir" / "material_grounding.py"
    material_repair_path = root / "python" / "simulation" / "simir" / "material_repair.py"
    terminal_repair_path = root / "python" / "simulation" / "simir" / "terminal_repair.py"
    has_api_geometry_compat = _file_contains(app_path, '_legacy_ir_simir_payload("geometry"')
    has_api_scene_compat = _file_contains(app_path, '_legacy_ir_simir_payload("scene"')
    has_api_simir_log_formatter = _file_contains(app_path, "_simir_diagnostic_log_lines") and _file_contains(app_path, "_append_simir_diagnostics")
    adapter_selection_path = root / "python" / "simulation" / "simir" / "adapter_selection.py"
    has_material_frequency_schema_diagnostics = (
        _file_contains(adapter_selection_path, "schema_diagnostics")
        and _file_contains(adapter_selection_path, "material_frequency_range")
        and _file_contains(adapter_selection_path, "recommended_action")
        and _file_contains(app_path, "Material-frequency mismatch")
        and _file_contains(app_path, "Action: {action}")
        and _file_contains(api_compat_test_path, "test_geometry_payload_reports_material_frequency_diagnostics")
        and _file_contains(api_compat_test_path, "test_material_frequency_diagnostic_logs_include_action_marker")
    )
    has_motion_snapshot_batch_status_api = _file_contains(app_path, "_motion_snapshot_batch_status_payload")
    has_stackup_terminal_retry_status_api = (
        _file_contains(app_path, "STACKUP_TERMINAL_RETRY_REPORT_FILE")
        and _file_contains(app_path, "_stackup_terminal_retry_status_payload")
        and _file_contains(app_path, "stackup_terminal_retry")
    )
    has_generated_runner_matrix_retry_status_api = (
        _file_contains(app_path, "GENERATED_RUNNER_MATRIX_RETRY_REPORT_FILE")
        and _file_contains(app_path, "_generated_runner_matrix_retry_status_payload")
        and _file_contains(app_path, "generated_runner_matrix_retry")
    )
    has_geometry_ui_simir_logs = _file_contains(geometry_template_path, "renderApiLogs(data.logs)")
    has_scene_ui_simir_logs = _file_contains(scene_template_path, "renderApiLogs(data.logs)")
    has_geometry_ui_schema_diagnostics = (
        _file_contains(geometry_template_path, "renderCompatibilityDiagnostics(data)")
        and _file_contains(geometry_template_path, "schema_diagnostics")
        and _file_contains(geometry_template_path, "recommended_action")
        and _file_contains(geometry_template_path, "Material frequency mismatch")
        and _file_contains(geometry_template_path, "requested_start_hz")
    )
    has_scene_ui_schema_diagnostics = (
        _file_contains(scene_template_path, "renderCompatibilityDiagnostics(data)")
        and _file_contains(scene_template_path, "schema_diagnostics")
        and _file_contains(scene_template_path, "recommended_action")
        and _file_contains(scene_template_path, "Material frequency mismatch")
        and _file_contains(scene_template_path, "requested_start_hz")
    )
    has_structured_schema_diagnostic_ui = has_geometry_ui_schema_diagnostics and has_scene_ui_schema_diagnostics
    has_material_frequency_repair_candidates = (
        _file_contains(material_store_path, "search_frequency_compatible")
        and _file_contains(material_grounding_path, "material_frequency_repair_payload")
        and _file_contains(adapter_selection_path, '"repair"')
        and _file_contains(api_compat_test_path, "test_geometry_payload_reports_material_frequency_repair_candidates")
    )
    has_material_frequency_repair_candidate_ui = (
        _file_contains(geometry_template_path, "Candidate materials")
        and _file_contains(scene_template_path, "Candidate materials")
        and _file_contains(dynamic_app_test_path, "repair.candidates")
    )
    has_material_frequency_repair_application = (
        _file_contains(material_repair_path, "apply_material_frequency_repair")
        and _file_contains(material_repair_path, "validate_simir")
        and _file_contains(app_path, "/api/simir/apply-material-repair")
        and _file_contains(app_path, "build_adapter_compatibility_report")
        and _file_contains(api_compat_test_path, "test_material_repair_route_returns_validated_compatibility_payload_without_solver_launch")
    )
    has_material_frequency_repair_ui_apply = (
        _file_contains(geometry_template_path, "/api/simir/apply-material-repair")
        and _file_contains(scene_template_path, "/api/simir/apply-material-repair")
        and _file_contains(geometry_template_path, "material-repair-btn")
        and _file_contains(scene_template_path, "material-repair-btn")
        and _file_contains(geometry_template_path, "data-repair-token")
        and _file_contains(scene_template_path, "data-repair-token")
        and _file_contains(dynamic_app_test_path, "data-repair-token")
    )
    has_material_frequency_repair_audit_visibility = (
        _file_contains(material_repair_path, "repair_audit")
        and _file_contains(material_repair_path, "material_slot_path")
        and _file_contains(api_compat_test_path, "repair_audit")
        and _file_contains(geometry_template_path, "renderRepairAudit")
        and _file_contains(scene_template_path, "renderRepairAudit")
        and _file_contains(geometry_template_path, "Repair Audit")
        and _file_contains(scene_template_path, "Repair Audit")
        and _file_contains(dynamic_app_test_path, "renderRepairAudit")
    )
    has_material_frequency_repair_decision_controls = (
        _file_contains(geometry_template_path, "renderRepairDecisionControls")
        and _file_contains(scene_template_path, "renderRepairDecisionControls")
        and _file_contains(geometry_template_path, "applyRepairDecision")
        and _file_contains(scene_template_path, "applyRepairDecision")
        and _file_contains(geometry_template_path, "hasPendingRepairDecision")
        and _file_contains(scene_template_path, "hasPendingRepairDecision")
        and _file_contains(geometry_template_path, "activeRepairedSimirDocument")
        and _file_contains(scene_template_path, "activeRepairedSimirDocument")
        and _file_contains(geometry_template_path, "data-repair-action")
        and _file_contains(scene_template_path, "data-repair-action")
        and _file_contains(dynamic_app_test_path, "data-repair-action")
    )
    has_material_frequency_repair_accept_artifacts = (
        _file_contains(app_path, "/api/simir/accept-material-repair")
        and _file_contains(app_path, "/api/simir/accept-repair")
        and _file_contains(app_path, "ACCEPTED_SIMIR_REPAIR_DIR")
        and _file_contains(app_path, "_persist_accepted_simir_repair_artifact")
        and _file_contains(api_compat_test_path, "test_accept_material_repair_route_persists_validated_artifact_without_solver_launch")
        and _file_contains(api_compat_test_path, "test_accept_repair_route_persists_terminal_repair_artifact_without_solver_launch")
        and _file_contains(geometry_template_path, "/api/simir/accept-repair")
        and _file_contains(scene_template_path, "/api/simir/accept-repair")
        and _file_contains(geometry_template_path, "accepted_repair")
        and _file_contains(scene_template_path, "accepted_repair")
        and _file_contains(dynamic_app_test_path, "accepted_repair")
    )
    has_accepted_repair_audit_policy_validation = (
        has_material_frequency_repair_accept_artifacts
        and _file_contains(app_path, "_accepted_repair_audit_policy")
        and _file_contains(app_path, "repair_audit_policy_failed")
        and _file_contains(app_path, "Accepted repair audit policy violation")
        and _file_contains(api_compat_test_path, "test_accept_repair_route_rejects_terminal_audit_policy_violation_without_persisting")
        and _file_contains(api_compat_test_path, "repair_audit_policy")
    )
    has_accepted_repair_audit_policy_integrity = (
        has_accepted_repair_audit_policy_validation
        and _file_contains(app_path, "repair_audit_policy_sha256")
        and _file_contains(app_path, "Accepted repair audit policy mismatch")
        and _file_contains(api_compat_test_path, "test_accepted_repair_reference_verifier_rejects_stale_policy_metadata_without_solver_launch")
    )
    has_material_frequency_repair_execution_gate = (
        has_material_frequency_repair_accept_artifacts
        and _file_contains(app_path, "_verify_accepted_simir_repair_reference")
        and _file_contains(app_path, "_enforce_accepted_repair_reference_for_solver_request")
        and _file_contains(app_path, "requires_accepted_repair")
        and _file_contains(api_compat_test_path, "test_action_route_rejects_solver_job_when_accepted_repair_required_without_reference")
        and _file_contains(api_compat_test_path, "test_accepted_repair_reference_verifier_rejects_tampered_artifact_without_solver_launch")
        and _file_contains(geometry_template_path, "activeAcceptedRepairArtifact")
        and _file_contains(geometry_template_path, "requires_accepted_repair")
    )
    has_solver_repair_diagnostic_logs = (
        _file_contains(app_path, "_solver_repair_detail_line")
        and _file_contains(app_path, "Solver repair candidate")
        and _file_contains(app_path, "requires_user_acceptance")
        and _file_contains(api_compat_test_path, "test_hfss_terminal_repair_payload_surfaces_in_compatibility_logs")
        and _file_contains(api_compat_test_path, "terminal_sheet_conductor_conversion")
    )
    has_solver_repair_candidates = (
        _file_contains(adapter_selection_path, "_solver_repair_candidates")
        and _file_contains(adapter_selection_path, '"repair_candidates"')
        and _file_contains(api_compat_test_path, 'report["repair_candidates"]')
        and _file_contains(api_compat_test_path, "node_patch_terminal_sheet")
    )
    has_solver_repair_candidate_ui = (
        _file_contains(geometry_template_path, "renderSolverRepairCandidates")
        and _file_contains(scene_template_path, "renderSolverRepairCandidates")
        and _file_contains(geometry_template_path, "repair_candidates")
        and _file_contains(scene_template_path, "repair_candidates")
        and _file_contains(geometry_template_path, "solver-repair-preview")
        and _file_contains(scene_template_path, "solver-repair-preview")
        and _file_contains(dynamic_app_test_path, "Solver repair candidate")
        and _file_contains(dynamic_app_test_path, "Validated apply:")
        and _file_contains(dynamic_app_test_path, "Unsupported preview:")
        and _file_contains(dynamic_app_test_path, "no solver execution or artifact translation")
    )
    has_terminal_sheet_repair_application = (
        _file_contains(terminal_repair_path, "apply_terminal_sheet_conductor_repair")
        and _file_contains(terminal_repair_path, "validate_simir")
        and _file_contains(terminal_repair_path, "simir_terminal_repair_only")
        and _file_contains(app_path, "/api/simir/apply-terminal-repair")
        and _file_contains(api_compat_test_path, "test_apply_terminal_sheet_repair_validates_patched_simir_without_solver_launch")
        and _file_contains(api_compat_test_path, "test_terminal_repair_route_returns_validated_compatibility_payload_without_solver_launch")
    )
    has_solver_repair_ui_apply = (
        has_terminal_sheet_repair_application
        and _file_contains(geometry_template_path, "applySolverRepair")
        and _file_contains(scene_template_path, "applySolverRepair")
        and _file_contains(geometry_template_path, "/api/simir/apply-terminal-repair")
        and _file_contains(scene_template_path, "/api/simir/apply-terminal-repair")
        and _file_contains(geometry_template_path, "solverRepairCandidatesByToken")
        and _file_contains(scene_template_path, "solverRepairCandidatesByToken")
        and _file_contains(geometry_template_path, "data-solver-repair-token")
        and _file_contains(scene_template_path, "data-solver-repair-token")
        and _file_contains(dynamic_app_test_path, "function applySolverRepair")
        and _file_contains(dynamic_app_test_path, "Apply validated repair")
    )
    has_scene_accepted_repair_reference_propagation = (
        has_material_frequency_repair_execution_gate
        and _file_contains(app_path, "_verify_requested_accepted_repair_reference_for_request")
        and _file_contains(app_path, "context=\"scene analysis\"")
        and _file_contains(app_path, "context=\"scene sweep\"")
        and _file_contains(app_path, "context=\"scene RIS optimization\"")
        and _file_contains(scene_template_path, "acceptedRepairRequestPayload")
        and _file_contains(scene_template_path, "requires_accepted_repair")
        and _file_contains(api_compat_test_path, "test_scene_routes_verify_accepted_repair_reference_without_solver_launch")
        and _file_contains(api_compat_test_path, "test_scene_sweep_rejects_tampered_accepted_repair_reference_without_solver_launch")
    )
    converters_path = root / "python" / "simulation" / "simir" / "converters.py"
    has_converter_material_grounding = _file_contains(converters_path, "load_material_grounding_context") and _file_contains(
        converters_path,
        "material_record_to_simir",
    )
    has_ui_panel = _file_contains(index_template_path, "Design Iteration Loop")
    has_hfss_generated_runner_matrix_auto_loss_contract_status_trace = (
        _file_contains(design_loop_path, "hfss_generated_runner_matrix_auto_contract_summary")
        and _file_contains(design_loop_path, "hfss_auto_loss_script_contract")
        and _file_contains(index_template_path, "renderHfssAutoLossScriptContract")
        and _file_contains(index_template_path, "design-iteration-hfss-auto-loss-contract")
        and _file_contains(dynamic_app_test_path, "hfss_auto_loss_script_contract")
    )
    has_motion_snapshot_batch_ui_trace = (
        has_motion_snapshot_batch_status_api
        and _file_contains(index_template_path, "renderMotionSnapshotBatch")
        and _file_contains(index_template_path, "design-iteration-motion-snapshots")
    )
    has_stackup_terminal_retry_ui_trace = (
        has_stackup_terminal_retry_status_api
        and _file_contains(index_template_path, "renderStackupTerminalRetry")
        and _file_contains(index_template_path, "design-iteration-stackup-retry-details")
        and _file_contains(dynamic_app_test_path, "stackup_terminal_retry")
    )
    has_stackup_terminal_retry_freshness_trace = (
        has_stackup_terminal_retry_ui_trace
        and _file_contains(app_path, "report_age_seconds")
        and _file_contains(app_path, "report_is_stale")
        and _file_contains(index_template_path, "report_freshness_status")
        and _file_contains(dynamic_app_test_path, "report_freshness_status")
    )
    has_stackup_terminal_retry_refresh_action = (
        has_stackup_terminal_retry_freshness_trace
        and _file_contains(app_path, "_run_stackup_terminal_retry_refresh_job")
        and _file_contains(app_path, "hfss_stackup_retry_refresh")
        and _file_contains(index_template_path, "queueStackupRetryRefresh")
        and _file_contains(dynamic_app_test_path, "test_stackup_terminal_retry_refresh_job_runs_no_launch")
    )
    has_generated_runner_matrix_retry_ui_trace = (
        has_generated_runner_matrix_retry_status_api
        and _file_contains(index_template_path, "renderGeneratedRunnerMatrixRetry")
        and _file_contains(index_template_path, "design-iteration-matrix-retry-details")
        and _file_contains(dynamic_app_test_path, "generated_runner_matrix_retry")
    )
    has_generated_runner_matrix_retry_freshness_trace = (
        has_generated_runner_matrix_retry_ui_trace
        and _file_contains(app_path, "report_age_seconds")
        and _file_contains(app_path, "report_is_stale")
        and _file_contains(index_template_path, "report_freshness_status")
        and _file_contains(dynamic_app_test_path, "report_freshness_status")
    )
    has_generated_runner_matrix_retry_refresh_action = (
        has_generated_runner_matrix_retry_freshness_trace
        and _file_contains(app_path, "_run_generated_runner_matrix_retry_refresh_job")
        and _file_contains(app_path, "hfss_matrix_retry_refresh")
        and _file_contains(index_template_path, "queueGeneratedRunnerMatrixRetryRefresh")
        and _file_contains(dynamic_app_test_path, "test_generated_runner_matrix_retry_refresh_job_runs_no_launch")
    )
    has_stackup_terminal_build_plan_trace = (
        _file_contains(hfss_stackup_terminal_smoke_path, "_stackup_terminal_build_plan")
        and _file_contains(hfss_stackup_terminal_smoke_path, "stackup_build_plan")
        and _file_contains(hfss_stackup_terminal_smoke_test_path, "stackup_build_plan")
        and _file_contains(app_path, "stackup_build_plan_available")
        and _file_contains(index_template_path, "build plan ready")
        and _file_contains(dynamic_app_test_path, "test_stackup_terminal_retry_payload_surfaces_build_plan")
    )
    has_stackup_terminal_build_plan_validation_trace = (
        has_stackup_terminal_build_plan_trace
        and _file_contains(hfss_stackup_terminal_smoke_path, "_validate_stackup_terminal_build_plan")
        and _file_contains(hfss_stackup_terminal_smoke_path, "stackup_build_plan_validation")
        and _file_contains(hfss_stackup_terminal_smoke_test_path, "test_stackup_terminal_build_plan_validation_rejects_bad_port_reference")
        and _file_contains(app_path, "stackup_build_plan_validation_success")
        and _file_contains(index_template_path, "build plan validation passed")
        and _file_contains(dynamic_app_test_path, "stackup_build_plan_validation_success")
    )
    has_stackup_terminal_setup_contract_validation = (
        has_stackup_terminal_build_plan_validation_trace
        and _file_contains(hfss_stackup_terminal_smoke_path, "stackup_build_plan_frequency_expression_matches_hz")
        and _file_contains(hfss_stackup_terminal_smoke_path, "stackup_build_plan_port_type_lumped")
        and _file_contains(hfss_stackup_terminal_smoke_path, "stackup_build_plan_port_reference_layer_is_ground")
        and _file_contains(hfss_stackup_terminal_smoke_path, "stackup_build_plan_setup_pass_contract")
        and _file_contains(
            hfss_stackup_terminal_smoke_test_path,
            "test_stackup_terminal_build_plan_validation_rejects_port_on_non_ground_layer",
        )
        and _file_contains(
            hfss_stackup_terminal_smoke_test_path,
            "test_stackup_terminal_build_plan_validation_rejects_bad_setup_contract",
        )
    )
    has_gpu_3d = _file_contains(root / "python" / "simulation" / "templates" / "3d.html", "powerPreference: 'high-performance'")
    has_gpu_scene = _file_contains(root / "python" / "simulation" / "templates" / "scene.html", "powerPreference: 'high-performance'")

    phases = [
        _phase(
            "research_foundation",
            "Research and architecture foundation",
            _status(has_architecture and has_material_schema and has_inventory and paper_count >= 100, partial=paper_count > 0),
            f"Corpus records: {paper_count}; open PDFs: {pdf_count}.",
            [
                "Architecture report, material schema, local simulator inventory, and corpus are present."
                if has_architecture and has_material_schema and has_inventory
                else "Research artifacts are incomplete."
            ],
            ["Index legal PDFs for retrieval.", "Add venue/source quality labels to corpus records."],
        ),
        _phase(
            "transparent_iteration",
            "Transparent automated design iteration",
            _status(has_design_loop and has_ui_panel, partial=has_design_loop or has_ui_panel),
            "Provides state YAML, timestamped handoffs, dashboard status, and queued job execution.",
            [
                "Loop module exists." if has_design_loop else "Loop module missing.",
                "Dashboard panel exists." if has_ui_panel else "Dashboard panel missing.",
                "App-backed design-loop HFSS summary refresh validator detected."
                if has_design_iteration_app_refresh_validator
                else "App-backed design-loop HFSS summary refresh validator missing.",
                "Latest app-backed design-loop refresh report detected."
                if has_design_iteration_app_refresh_report
                else "Latest app-backed design-loop refresh report missing.",
                "CI/npm wrapper for app-backed design-loop refresh validation detected."
                if has_design_iteration_app_refresh_ci_wrapper
                else "CI/npm wrapper for app-backed design-loop refresh validation missing.",
                "Root Vitest discovery is scoped away from mobile Firebase emulator tests."
                if has_root_vitest_mobile_boundary
                else "Root Vitest discovery can still pick up mobile Firebase emulator tests.",
                "Root mobile Firestore rules command delegates to the Firebase emulator suite."
                if has_root_mobile_rules_command
                else "Root mobile Firestore rules command is missing.",
            ],
            [
                "Add app-backed design-loop refresh validation command."
                if not has_design_iteration_app_refresh_validator
                else "Add npm/CI wrapper for app-backed design-loop refresh validation."
                if not has_design_iteration_app_refresh_ci_wrapper
                else "Scope root Vitest discovery away from mobile Firebase emulator tests."
                if not has_root_vitest_mobile_boundary
                else "Expose mobile Firestore rules as an explicit root validation command."
                if not has_root_mobile_rules_command
                else "Schedule app-backed design-loop refresh validation in CI or automation.",
                "Create a one-click continue-next-action command.",
            ],
        ),
        _phase(
            "gpu_ui",
            "Smooth GPU-aware 3D UI",
            _status(has_gpu_3d and has_gpu_scene, partial=has_gpu_3d or has_gpu_scene),
            "Requests high-performance WebGL and displays renderer diagnostics for the 3D and scene canvases.",
            [
                "3D modeler high-performance renderer enabled." if has_gpu_3d else "3D modeler renderer not upgraded.",
                "Scene view high-performance renderer enabled." if has_gpu_scene else "Scene view renderer not upgraded.",
            ],
            ["Add WebGPU path when the Three.js/WebGPU dependency is upgraded.", "Add frame-time telemetry and adaptive quality."],
        ),
        _phase(
            "simir",
            "Unified SimIR schema",
            _status(
                has_simir_schema and has_python_simir and has_simir_fixtures,
                partial=has_simir_schema or has_python_simir or has_simir_fixtures,
            ),
            "A solver-aware IR package should replace the current split geometry/scene/canonical IRs.",
            [
                "SimIR JSON schema detected." if has_simir_schema else "No versioned SimIR schema detected.",
                "Python SimIR package detected." if has_python_simir else "Python SimIR models/converters missing.",
                f"{simir_fixture_count} SimIR golden fixtures detected."
                if has_simir_fixtures
                else "Object/multi-object/scene SimIR fixtures missing.",
                "Body/material-grid SimIR golden fixture detected."
                if has_body_material_grid_fixture
                else "Body/material-grid SimIR golden fixture missing.",
                "Dynamic body/packaging SimIR golden fixture detected."
                if has_dynamic_body_package_fixture
                else "Dynamic body/packaging SimIR golden fixture missing.",
                "SimIR motion snapshot expansion helper detected."
                if has_simir_motion_snapshot_helper
                else "SimIR motion snapshot expansion helper missing.",
                "SimIR motion snapshot tests detected."
                if has_simir_motion_snapshot_tests
                else "SimIR motion snapshot tests missing.",
                "SimIR named frequency-sweep contract and semantic validation detected."
                if has_simir_frequency_sweep_contract
                else "SimIR named frequency-sweep contract and semantic validation missing.",
                "SimIR material-frequency range compatibility validation detected."
                if has_simir_material_frequency_range_validation
                else "SimIR material-frequency range compatibility validation missing.",
            ],
            [
                "Create `src/agents/ir/simir.schema.yaml`."
                if not has_simir_schema
                else "Create Python SimIR models and converters."
                if not has_python_simir
                else "Add cross-language golden fixtures for object, multi-object, and scene examples."
                if not has_simir_fixtures
                else "Wire SimIR validation into `/api/geometry` and `/api/scene` compatibility paths.",
                "Start material store and alias lookup.",
            ],
        ),
        _phase(
            "materials",
            "Provenance-tracked material library",
            _status(
                has_material_store
                and has_material_store_tests
                and has_material_vendor_import
                and has_aedt_import_command
                and has_remcom_import_command
                and has_imported_remcom_library,
                partial=has_material_schema or has_material_pkg or has_material_store,
            ),
            "Schema-backed material storage, deterministic lookup, and explicit vendor import commands.",
            [
                "Material package detected." if has_material_pkg else "No material package detected.",
                "Material store and alias lookup detected." if has_material_store else "Material store and alias lookup missing.",
                "Material store tests detected." if has_material_store_tests else "Material store tests missing.",
                "AEDT/PyAEDT import command detected." if has_aedt_import_command else "AEDT/PyAEDT import command missing.",
                "Remcom Wireless InSite import command detected." if has_remcom_import_command else "Remcom Wireless InSite import command missing.",
                "Local Remcom material library import detected." if has_imported_remcom_library else "Local Remcom material library import missing.",
            ],
            [
                "Implement material store and alias lookup."
                if not has_material_store
                else "Add material store tests."
                if not has_material_store_tests
                else "Implement explicit AEDT and Remcom import commands."
                if not (has_aedt_import_command and has_remcom_import_command)
                else "Run local Remcom material import."
                if not has_imported_remcom_library
                else "Wire material lookup into SimIR conversion.",
                "Wire material lookup into SimIR conversion.",
            ],
        ),
        _phase(
            "adapters",
            "Solver adapters and loss reports",
            _status(
                has_adapter_base
                and has_adapter_base_tests
                and has_adapter_motion_loss
                and has_hfss_adapter
                and has_hfss_adapter_tests
                and has_sionna_adapter
                and has_sionna_adapter_tests,
                partial=has_adapter_pkg or has_adapter_base,
            ),
            "Adapters need a shared capability/loss contract before COMSOL/Remcom expansion.",
            [
                "Adapter package detected." if has_adapter_pkg else "No production adapter package detected.",
                "Adapter base contract detected." if has_adapter_base else "Adapter base contract missing.",
                "Adapter base tests detected." if has_adapter_base_tests else "Adapter base tests missing.",
                "Adapter node-motion loss reporting detected."
                if has_adapter_motion_loss
                else "Adapter node-motion loss reporting missing.",
                "HFSS adapter detected." if has_hfss_adapter else "HFSS adapter missing.",
                "HFSS adapter tests detected." if has_hfss_adapter_tests else "HFSS adapter tests missing.",
                "Sionna adapter detected." if has_sionna_adapter else "Sionna adapter missing.",
                "Sionna adapter tests detected." if has_sionna_adapter_tests else "Sionna adapter tests missing.",
            ],
            [
                "Define adapter base contract."
                if not has_adapter_base
                else "Add adapter contract tests."
                if not has_adapter_base_tests
                else "Add explicit adapter loss reporting for node motion."
                if not has_adapter_motion_loss
                else "Implement HFSS/PyAEDT adapter."
                if not has_hfss_adapter
                else "Add HFSS/PyAEDT adapter tests."
                if not has_hfss_adapter_tests
                else "Implement Sionna adapter."
                if not has_sionna_adapter
                else "Add Sionna adapter tests."
                if not has_sionna_adapter_tests
                else "Wire adapter selection into SimIR API paths.",
                "Add solver-adapter integration tests for API routing.",
            ],
        ),
        _phase(
            "hfss_primitive_lowering",
            "HFSS primitive geometry lowering",
            _status(
                has_hfss_sphere_capability
                and has_hfss_sphere_lowering
                and has_hfss_sphere_validation
                and has_hfss_sphere_tests
                and has_hfss_cylinder_capability
                and has_hfss_cylinder_lowering
                and has_hfss_cylinder_validation
                and has_hfss_cylinder_tests
                and has_hfss_plane_capability
                and has_hfss_plane_lowering
                and has_hfss_plane_validation
                and has_hfss_plane_tests
                and has_hfss_generated_runner_preflight_geometry_validation,
                partial=has_hfss_sphere_capability
                and has_hfss_sphere_lowering
                and has_hfss_sphere_validation
                and has_hfss_sphere_tests,
            ),
            "HFSS/PyAEDT should lower common SimIR primitives directly instead of forcing manual remodeling.",
            [
                "HFSS sphere capability advertised." if has_hfss_sphere_capability else "HFSS sphere capability missing.",
                "HFSS sphere PyAEDT lowering detected." if has_hfss_sphere_lowering else "HFSS sphere lowering missing.",
                "HFSS malformed-sphere validation detected." if has_hfss_sphere_validation else "HFSS malformed-sphere validation missing.",
                "HFSS sphere tests detected." if has_hfss_sphere_tests else "HFSS sphere tests missing.",
                "HFSS cylinder capability advertised." if has_hfss_cylinder_capability else "HFSS cylinder capability missing.",
                "HFSS cylinder lowering detected." if has_hfss_cylinder_lowering else "HFSS cylinder lowering missing.",
                "HFSS cylinder validation detected." if has_hfss_cylinder_validation else "HFSS cylinder validation missing.",
                "HFSS cylinder tests detected." if has_hfss_cylinder_tests else "HFSS cylinder tests missing.",
                "HFSS plane/sheet capability advertised." if has_hfss_plane_capability else "HFSS plane/sheet capability missing.",
                "HFSS plane/sheet lowering detected." if has_hfss_plane_lowering else "HFSS plane/sheet lowering missing.",
                "HFSS plane/sheet validation detected." if has_hfss_plane_validation else "HFSS plane/sheet validation missing.",
                "HFSS plane/sheet tests detected." if has_hfss_plane_tests else "HFSS plane/sheet tests missing.",
                "HFSS generated-runner geometry-lowering preflight validation detected."
                if has_hfss_generated_runner_preflight_geometry_validation
                else "HFSS generated-runner geometry-lowering preflight validation missing.",
            ],
            [
                "Add HFSS sphere lowering and malformed-radius validation."
                if not (has_hfss_sphere_capability and has_hfss_sphere_lowering and has_hfss_sphere_validation)
                else "Add HFSS cylinder lowering with orientation/height validation."
                if not (
                    has_hfss_cylinder_capability
                    and has_hfss_cylinder_lowering
                    and has_hfss_cylinder_validation
                    and has_hfss_cylinder_tests
                )
                else "Add HFSS plane/sheet lowering for thin surfaces and boundaries."
                if not (has_hfss_plane_capability and has_hfss_plane_lowering and has_hfss_plane_validation and has_hfss_plane_tests)
                else "Add generated-runner no-launch geometry-lowering preflight validation."
                if not has_hfss_generated_runner_preflight_geometry_validation
                else "Add richer HFSS setup and output variants.",
                "Add fixture coverage for cylinder and plane primitives.",
            ],
        ),
        _phase(
            "hfss_setup_lowering",
            "HFSS source and boundary lowering",
            _status(
                has_hfss_open_region_lowering
                and has_hfss_open_region_validation
                and has_hfss_open_region_tests
                and has_hfss_plane_wave_lowering
                and has_hfss_plane_wave_auto_evidence
                and has_hfss_plane_wave_tests
                and has_hfss_floquet_lowering
                and has_hfss_floquet_tests
                and has_hfss_periodic_boundary_lowering
                and has_hfss_periodic_boundary_tests
                and has_hfss_targeted_radiation_lowering
                and has_hfss_targeted_radiation_tests
                and has_hfss_near_field_volume_lowering
                and has_hfss_near_field_volume_tests
                and has_hfss_near_field_grid_diagnostics
                and has_hfss_near_field_target_diagnostics
                and has_hfss_near_field_padding_diagnostics
                and has_hfss_near_field_output_text_diagnostics
                and has_hfss_near_field_grid_type_diagnostics
                and has_hfss_near_field_export_option_diagnostics
                and has_hfss_near_field_bounds_diagnostics
                and has_hfss_sparameter_touchstone_lowering
                and has_hfss_sparameter_touchstone_tests
                and has_hfss_sparameter_csv_lowering
                and has_hfss_sparameter_csv_tests
                and has_hfss_far_field_csv_lowering
                and has_hfss_far_field_csv_tests
                and has_hfss_far_field_sweep_diagnostics
                and has_hfss_far_field_setup_sweep_diagnostics
                and has_hfss_far_field_setup_sweep_acceptance
                and has_hfss_far_field_frequency_diagnostics
                and has_hfss_far_field_report_name_diagnostics
                and has_hfss_far_field_expression_diagnostics
                and has_hfss_far_field_sphere_diagnostics
                and has_hfss_far_field_radiation_context_diagnostics
                and has_hfss_far_field_source_context_diagnostics
                and has_hfss_far_field_source_selector_conflict_diagnostics
                and has_hfss_far_field_source_group_diagnostics
                and has_hfss_output_name_sanitization
                and has_hfss_output_name_length_cap
                and has_hfss_output_name_collision_gate
                and has_hfss_output_name_diagnostic_logs
                and has_hfss_far_field_source_context_lowering
                and has_hfss_far_field_source_context_tests
                and has_hfss_far_field_source_group_lowering
                and has_hfss_far_field_source_group_tests
                and has_hfss_far_field_source_group_creation_lowering
                and has_hfss_far_field_source_group_creation_tests
                and has_hfss_far_field_source_group_weighting_lowering
                and has_hfss_far_field_source_group_weighting_tests
                and has_hfss_terminal_source_weighting_lowering
                and has_hfss_terminal_source_weighting_tests
                and has_hfss_lumped_port_lowering
                and has_hfss_lumped_port_tests
                and has_hfss_wave_port_lowering
                and has_hfss_wave_port_tests
                and has_hfss_mesh_refinement_lowering
                and has_hfss_mesh_refinement_tests
                and has_hfss_material_mesh_policy
                and has_hfss_material_mesh_policy_warnings
                and has_hfss_mesh_policy_live_gate
                and has_hfss_generated_runner_failure_reporting
                and has_hfss_generated_runner_preflight_cli
                and has_hfss_generated_runner_preflight_frequency_validation
                and has_hfss_generated_runner_preflight_setup_sweep_validation
                and has_hfss_generated_runner_preflight_port_validation
                and has_hfss_generated_runner_preflight_material_validation
                and has_hfss_generated_runner_preflight_source_boundary_validation
                and has_hfss_generated_runner_preflight_mesh_validation
                and has_hfss_generated_runner_preflight_output_validation
                and has_hfss_generated_runner_mesh_policy_solve_gate
                and has_hfss_generated_runner_mesh_policy_review_audit
                and has_hfss_generated_runner_review_note_report_redaction
                and has_hfss_generated_runner_frequency_sweep_lowering
                and has_hfss_live_smoke_validator
                and has_hfss_live_smoke_tests
                and has_hfss_live_smoke_report
                and has_hfss_generated_runner_smoke_validator
                and has_hfss_generated_runner_smoke_preflight_gate
                and has_hfss_generated_runner_smoke_tests
                and has_hfss_generated_runner_live_success
                and has_hfss_generated_runner_matrix
                and has_hfss_generated_runner_matrix_tests
                and has_hfss_generated_runner_matrix_layered_packaging_case
                and has_hfss_generated_runner_matrix_setup_script_contract
                and has_hfss_generated_runner_matrix_export_script_contract
                and has_hfss_generated_runner_matrix_auto_loss_script_contract
                and has_hfss_generated_runner_matrix_translation_block_repair_summary
                and has_hfss_generated_runner_matrix_translation_block_repair_policy_validation
                and has_hfss_generated_runner_matrix_terminal_fixture_validation
                and has_hfss_generated_runner_matrix_auto_loss_contract_status_trace
                and has_generated_runner_matrix_retry_ui_trace
                and has_generated_runner_matrix_retry_freshness_trace
                and has_generated_runner_matrix_retry_refresh_action
                and has_hfss_generated_runner_matrix_report
                and has_hfss_generated_runner_matrix_live_success
                and has_hfss_stackup_terminal_smoke_validator
                and has_hfss_stackup_terminal_smoke_tests
                and has_hfss_stackup_terminal_smoke_report
                and has_hfss_stackup_terminal_smoke_history
                and has_hfss_stackup_terminal_retry_decision
                and has_stackup_terminal_retry_ui_trace
                and has_stackup_terminal_retry_freshness_trace
                and has_stackup_terminal_retry_refresh_action
                and has_hfss_stackup_terminal_live_success
                and has_hfss_manual_review_regression
                and has_hfss_manual_review_regression_tests
                and has_hfss_manual_review_regression_report,
                partial=has_hfss_open_region_lowering
                and has_hfss_open_region_validation
                and has_hfss_open_region_auto_evidence
                and has_hfss_open_region_tests,
            ),
            "HFSS/PyAEDT setup semantics should lower common SimIR sources, ports, and boundaries instead of only emitting manual-review warnings.",
            [
                "HFSS radiation open-region lowering detected." if has_hfss_open_region_lowering else "HFSS radiation open-region lowering missing.",
                "HFSS open-region frequency validation detected." if has_hfss_open_region_validation else "HFSS open-region frequency validation missing.",
                "HFSS open-region auto-evidence code detected."
                if has_hfss_open_region_auto_evidence
                else "HFSS open-region auto-evidence code missing.",
                "HFSS open-region tests detected." if has_hfss_open_region_tests else "HFSS open-region tests missing.",
                "HFSS plane-wave excitation lowering detected." if has_hfss_plane_wave_lowering else "HFSS plane-wave excitation lowering missing.",
                "HFSS plane-wave auto-evidence code detected."
                if has_hfss_plane_wave_auto_evidence
                else "HFSS plane-wave auto-evidence code missing.",
                "HFSS plane-wave tests detected." if has_hfss_plane_wave_tests else "HFSS plane-wave tests missing.",
                "HFSS Floquet port lowering detected." if has_hfss_floquet_lowering else "HFSS Floquet port lowering missing.",
                "HFSS Floquet port tests detected." if has_hfss_floquet_tests else "HFSS Floquet port tests missing.",
                "HFSS periodic boundary lowering detected." if has_hfss_periodic_boundary_lowering else "HFSS periodic boundary lowering missing.",
                "HFSS periodic boundary tests detected." if has_hfss_periodic_boundary_tests else "HFSS periodic boundary tests missing.",
                "HFSS targeted radiation boundary lowering detected."
                if has_hfss_targeted_radiation_lowering
                else "HFSS targeted radiation boundary lowering missing.",
                "HFSS targeted radiation boundary tests detected."
                if has_hfss_targeted_radiation_tests
                else "HFSS targeted radiation boundary tests missing.",
                "HFSS near-field volume output lowering detected."
                if has_hfss_near_field_volume_lowering
                else "HFSS near-field volume output lowering missing.",
                "HFSS near-field volume output tests detected."
                if has_hfss_near_field_volume_tests
                else "HFSS near-field volume output tests missing.",
                "HFSS near-field volume invalid-grid diagnostics detected."
                if has_hfss_near_field_grid_diagnostics
                else "HFSS near-field volume invalid-grid diagnostics missing.",
                "HFSS near-field volume unsupported-target diagnostics detected."
                if has_hfss_near_field_target_diagnostics
                else "HFSS near-field volume unsupported-target diagnostics missing.",
                "HFSS near-field volume invalid-padding diagnostics detected."
                if has_hfss_near_field_padding_diagnostics
                else "HFSS near-field volume invalid-padding diagnostics missing.",
                "HFSS near-field volume invalid output text diagnostics detected."
                if has_hfss_near_field_output_text_diagnostics
                else "HFSS near-field volume invalid output text diagnostics missing.",
                "HFSS near-field volume unsupported grid-type diagnostics detected."
                if has_hfss_near_field_grid_type_diagnostics
                else "HFSS near-field volume unsupported grid-type diagnostics missing.",
                "HFSS near-field volume unsupported export-option diagnostics detected."
                if has_hfss_near_field_export_option_diagnostics
                else "HFSS near-field volume unsupported export-option diagnostics missing.",
                "HFSS near-field volume invalid bounds diagnostics detected."
                if has_hfss_near_field_bounds_diagnostics
                else "HFSS near-field volume invalid bounds diagnostics missing.",
                "HFSS S-parameter Touchstone output lowering detected."
                if has_hfss_sparameter_touchstone_lowering
                else "HFSS S-parameter Touchstone output lowering missing.",
                "HFSS S-parameter Touchstone output tests detected."
                if has_hfss_sparameter_touchstone_tests
                else "HFSS S-parameter Touchstone output tests missing.",
                "HFSS S-parameter CSV report lowering detected."
                if has_hfss_sparameter_csv_lowering
                else "HFSS S-parameter CSV report lowering missing.",
                "HFSS S-parameter CSV report tests detected."
                if has_hfss_sparameter_csv_tests
                else "HFSS S-parameter CSV report tests missing.",
                "HFSS far-field CSV output lowering detected."
                if has_hfss_far_field_csv_lowering
                else "HFSS far-field CSV output lowering missing.",
                "HFSS far-field CSV output tests detected."
                if has_hfss_far_field_csv_tests
                else "HFSS far-field CSV output tests missing.",
                "HFSS far-field unsupported sweep diagnostics detected."
                if has_hfss_far_field_sweep_diagnostics
                else "HFSS far-field unsupported sweep diagnostics missing.",
                "HFSS far-field unsupported setup-sweep diagnostics detected."
                if has_hfss_far_field_setup_sweep_diagnostics
                else "HFSS far-field unsupported setup-sweep diagnostics missing.",
                "HFSS far-field explicit setup-sweep acceptance coverage detected."
                if has_hfss_far_field_setup_sweep_acceptance
                else "HFSS far-field explicit setup-sweep acceptance coverage missing.",
                "HFSS far-field invalid frequency diagnostics detected."
                if has_hfss_far_field_frequency_diagnostics
                else "HFSS far-field invalid frequency diagnostics missing.",
                "HFSS far-field invalid report-name diagnostics detected."
                if has_hfss_far_field_report_name_diagnostics
                else "HFSS far-field invalid report-name diagnostics missing.",
                "HFSS far-field unsupported expression diagnostics detected."
                if has_hfss_far_field_expression_diagnostics
                else "HFSS far-field unsupported expression diagnostics missing.",
                "HFSS far-field invalid sphere/angle diagnostics detected."
                if has_hfss_far_field_sphere_diagnostics
                else "HFSS far-field invalid sphere/angle diagnostics missing.",
                "HFSS far-field missing radiation-context diagnostics detected."
                if has_hfss_far_field_radiation_context_diagnostics
                else "HFSS far-field missing radiation-context diagnostics missing.",
                "HFSS far-field unsupported source-context diagnostics detected."
                if has_hfss_far_field_source_context_diagnostics
                else "HFSS far-field unsupported source-context diagnostics missing.",
                "HFSS far-field source-selector conflict diagnostics detected."
                if has_hfss_far_field_source_selector_conflict_diagnostics
                else "HFSS far-field source-selector conflict diagnostics missing.",
                "HFSS far-field source-group invalid-structure diagnostics detected."
                if has_hfss_far_field_source_group_diagnostics
                else "HFSS far-field source-group invalid-structure diagnostics missing.",
                "HFSS generated output report/sphere name sanitization detected."
                if has_hfss_output_name_sanitization
                else "HFSS generated output report/sphere name sanitization missing.",
                "HFSS generated output report/sphere name length cap detected."
                if has_hfss_output_name_length_cap
                else "HFSS generated output report/sphere name length cap missing.",
                "HFSS generated output report/sphere name collision gate detected."
                if has_hfss_output_name_collision_gate
                else "HFSS generated output report/sphere name collision gate missing.",
                "HFSS generated output name diagnostics visible, bounded, and actionable in SimIR logs detected."
                if has_hfss_output_name_diagnostic_logs
                else "HFSS generated output name diagnostics visible, bounded, and actionable in SimIR logs missing.",
                "HFSS source-context far-field report variants detected."
                if has_hfss_far_field_source_context_lowering
                else "HFSS source-context far-field report variants missing.",
                "HFSS source-context far-field report tests detected."
                if has_hfss_far_field_source_context_tests
                else "HFSS source-context far-field report tests missing.",
                "HFSS source-group far-field report variants and source introspection detected."
                if has_hfss_far_field_source_group_lowering
                else "HFSS source-group far-field report variants and source introspection missing.",
                "HFSS source-group far-field report tests detected."
                if has_hfss_far_field_source_group_tests
                else "HFSS source-group far-field report tests missing.",
                "HFSS explicit source-group creation detected."
                if has_hfss_far_field_source_group_creation_lowering
                else "HFSS explicit source-group creation missing.",
                "HFSS explicit source-group creation tests detected."
                if has_hfss_far_field_source_group_creation_tests
                else "HFSS explicit source-group creation tests missing.",
                "HFSS source magnitude/phase weighting detected."
                if has_hfss_far_field_source_group_weighting_lowering
                else "HFSS source magnitude/phase weighting missing.",
                "HFSS source magnitude/phase weighting tests detected."
                if has_hfss_far_field_source_group_weighting_tests
                else "HFSS source magnitude/phase weighting tests missing.",
                "HFSS terminal source termination/impedance weighting detected."
                if has_hfss_terminal_source_weighting_lowering
                else "HFSS terminal source termination/impedance weighting missing.",
                "HFSS terminal source termination/impedance weighting tests detected."
                if has_hfss_terminal_source_weighting_tests
                else "HFSS terminal source termination/impedance weighting tests missing.",
                "HFSS lumped-port lowering detected."
                if has_hfss_lumped_port_lowering
                else "HFSS lumped-port lowering missing.",
                "HFSS lumped-port tests detected." if has_hfss_lumped_port_tests else "HFSS lumped-port tests missing.",
                "HFSS wave-port lowering detected." if has_hfss_wave_port_lowering else "HFSS wave-port lowering missing.",
                "HFSS wave-port tests detected." if has_hfss_wave_port_tests else "HFSS wave-port tests missing.",
                "HFSS local length-mesh refinement lowering detected."
                if has_hfss_mesh_refinement_lowering
                else "HFSS local length-mesh refinement lowering missing.",
                "HFSS local length-mesh refinement tests detected."
                if has_hfss_mesh_refinement_tests
                else "HFSS local length-mesh refinement tests missing.",
                "HFSS material-aware mesh policy recommendations detected."
                if has_hfss_material_mesh_policy
                else "HFSS material-aware mesh policy recommendations missing.",
                "HFSS material-aware mesh policy warning surfacing detected."
                if has_hfss_material_mesh_policy_warnings
                else "HFSS material-aware mesh policy warning surfacing missing.",
                "HFSS mesh-policy live-launch gate detected."
                if has_hfss_mesh_policy_live_gate
                else "HFSS mesh-policy live-launch gate missing.",
                "HFSS generated-runner structured failure report detected."
                if has_hfss_generated_runner_failure_reporting
                else "HFSS generated-runner structured failure report missing.",
                "HFSS generated-runner no-launch preflight CLI detected."
                if has_hfss_generated_runner_preflight_cli
                else "HFSS generated-runner no-launch preflight CLI missing.",
                "HFSS generated-runner setup-frequency preflight validation detected."
                if has_hfss_generated_runner_preflight_frequency_validation
                else "HFSS generated-runner setup-frequency preflight validation missing.",
                "HFSS generated-runner setup-sweep reference preflight validation detected."
                if has_hfss_generated_runner_preflight_setup_sweep_validation
                else "HFSS generated-runner setup-sweep reference preflight validation missing.",
                "HFSS generated-runner setup/sweep command contract preflight trace detected."
                if has_hfss_generated_runner_setup_contract_trace
                else "HFSS generated-runner setup/sweep command contract preflight trace missing.",
                "HFSS generated-runner port-excitation preflight validation detected."
                if has_hfss_generated_runner_preflight_port_validation
                else "HFSS generated-runner port-excitation preflight validation missing.",
                "HFSS generated-runner material-reference preflight validation detected."
                if has_hfss_generated_runner_preflight_material_validation
                else "HFSS generated-runner material-reference preflight validation missing.",
                "HFSS generated-runner source/boundary lowering preflight validation detected."
                if has_hfss_generated_runner_preflight_source_boundary_validation
                else "HFSS generated-runner source/boundary lowering preflight validation missing.",
                "HFSS generated-runner source/boundary command contract preflight trace detected."
                if has_hfss_generated_runner_source_boundary_contract_trace
                else "HFSS generated-runner source/boundary command contract preflight trace missing.",
                "HFSS generated-runner source/boundary PyAEDT call-kwargs contract trace detected."
                if has_hfss_generated_runner_source_boundary_call_kwargs_trace
                else "HFSS generated-runner source/boundary PyAEDT call-kwargs contract trace missing.",
                "HFSS generated-runner mesh-refinement preflight validation detected."
                if has_hfss_generated_runner_preflight_mesh_validation
                else "HFSS generated-runner mesh-refinement preflight validation missing.",
                "HFSS generated-runner output-lowering preflight validation detected."
                if has_hfss_generated_runner_preflight_output_validation
                else "HFSS generated-runner output-lowering preflight validation missing.",
                "HFSS generated-runner output command contract preflight trace detected."
                if has_hfss_generated_runner_output_contract_trace
                else "HFSS generated-runner output command contract preflight trace missing.",
                "HFSS generated-runner output/export PyAEDT call-kwargs contract trace detected."
                if has_hfss_generated_runner_output_call_kwargs_trace
                else "HFSS generated-runner output/export PyAEDT call-kwargs contract trace missing.",
                "HFSS generated-runner direct solve mesh-policy gate detected."
                if has_hfss_generated_runner_mesh_policy_solve_gate
                else "HFSS generated-runner direct solve mesh-policy gate missing.",
                "HFSS generated-runner mesh-policy review audit metadata detected."
                if has_hfss_generated_runner_mesh_policy_review_audit
                else "HFSS generated-runner mesh-policy review audit metadata missing.",
                "HFSS generated-runner validation report review-note redaction detected."
                if has_hfss_generated_runner_review_note_report_redaction
                else "HFSS generated-runner validation report review-note redaction missing.",
                "HFSS generated-runner explicit frequency sweep lowering detected."
                if has_hfss_generated_runner_frequency_sweep_lowering
                else "HFSS generated-runner explicit frequency sweep lowering missing.",
                "HFSS live source-group/Edit Sources smoke validator detected."
                if has_hfss_live_smoke_validator
                else "HFSS live source-group/Edit Sources smoke validator missing.",
                "HFSS live smoke cleanup/skip tests detected."
                if has_hfss_live_smoke_tests
                else "HFSS live smoke cleanup/skip tests missing.",
                "Latest HFSS live smoke report detected."
                if has_hfss_live_smoke_report
                else "Latest HFSS live smoke report missing.",
                "HFSS generated-runner solve/export smoke validator detected."
                if has_hfss_generated_runner_smoke_validator
                else "HFSS generated-runner solve/export smoke validator missing.",
                "HFSS generated-runner smoke preflight gate detected."
                if has_hfss_generated_runner_smoke_preflight_gate
                else "HFSS generated-runner smoke preflight gate missing.",
                "HFSS generated-runner smoke tests detected."
                if has_hfss_generated_runner_smoke_tests
                else "HFSS generated-runner smoke tests missing.",
                "Latest HFSS generated-runner smoke report detected."
                if has_hfss_generated_runner_smoke_report
                else "Latest HFSS generated-runner smoke report missing.",
                "Latest HFSS generated-runner live solve/export report completed."
                if has_hfss_generated_runner_live_success
                else "Latest HFSS generated-runner live solve/export report not completed.",
                "HFSS generated-runner fixture matrix detected."
                if has_hfss_generated_runner_matrix
                else "HFSS generated-runner fixture matrix missing.",
                "HFSS generated-runner fixture matrix tests detected."
                if has_hfss_generated_runner_matrix_tests
                else "HFSS generated-runner fixture matrix tests missing.",
                "HFSS generated-runner matrix mesh-refinement case detected."
                if has_hfss_generated_runner_matrix_mesh_case
                else "HFSS generated-runner matrix mesh-refinement case missing.",
                "HFSS generated-runner matrix mesh-refinement preflight tests detected."
                if has_hfss_generated_runner_matrix_mesh_tests
                else "HFSS generated-runner matrix mesh-refinement preflight tests missing.",
                "HFSS generated-runner matrix dynamic mesh-refinement case detected."
                if has_hfss_generated_runner_matrix_dynamic_mesh_case
                else "HFSS generated-runner matrix dynamic mesh-refinement case missing.",
                "HFSS generated-runner matrix dynamic mesh-refinement preflight tests detected."
                if has_hfss_generated_runner_matrix_dynamic_mesh_tests
                else "HFSS generated-runner matrix dynamic mesh-refinement preflight tests missing.",
                "HFSS generated-runner layered packaging/material-grid preflight case detected."
                if has_hfss_generated_runner_matrix_layered_packaging_case
                else "HFSS generated-runner layered packaging/material-grid preflight case missing.",
                "HFSS generated-runner matrix setup script evidence contract detected."
                if has_hfss_generated_runner_matrix_setup_script_contract
                else "HFSS generated-runner matrix setup script evidence contract missing.",
                "HFSS generated-runner matrix export script evidence contract detected."
                if has_hfss_generated_runner_matrix_export_script_contract
                else "HFSS generated-runner matrix export script evidence contract missing.",
                "HFSS generated-runner matrix auto-loss script evidence contract detected."
                if has_hfss_generated_runner_matrix_auto_loss_script_contract
                else "HFSS generated-runner matrix auto-loss script evidence contract missing.",
                "HFSS generated-runner matrix compact summary CLI detected."
                if has_hfss_generated_runner_matrix_compact_summary_cli
                else "HFSS generated-runner matrix compact summary CLI missing.",
                "HFSS generated-runner matrix compact summary artifact detected."
                if has_hfss_generated_runner_matrix_compact_summary_artifact
                else "HFSS generated-runner matrix compact summary artifact missing.",
                "HFSS generated-runner matrix compact summary consistency validation detected."
                if has_hfss_generated_runner_matrix_compact_summary_validation
                else "HFSS generated-runner matrix compact summary consistency validation missing.",
                "HFSS generated-runner matrix compact summary validation CLI detected."
                if has_hfss_generated_runner_matrix_compact_summary_validation_cli
                else "HFSS generated-runner matrix compact summary validation CLI missing.",
                "HFSS generated-runner matrix compact summary validation artifact detected."
                if has_hfss_generated_runner_matrix_compact_summary_validation_artifact
                else "HFSS generated-runner matrix compact summary validation artifact missing.",
                "HFSS generated-runner matrix compact summary design-loop refresh command detected."
                if has_hfss_generated_runner_matrix_compact_summary_design_loop_refresh
                else "HFSS generated-runner matrix compact summary design-loop refresh command missing.",
                "HFSS generated-runner matrix compact summary refresh is wired into the UI/backend design-loop action."
                if has_hfss_generated_runner_matrix_compact_summary_app_refresh
                else "HFSS generated-runner matrix compact summary refresh is not yet wired into the UI/backend design-loop action.",
                "HFSS generated-runner matrix compact summary validation is surfaced in design iteration state/UI."
                if has_hfss_generated_runner_matrix_compact_summary_validation_state
                else "HFSS generated-runner matrix compact summary validation is not surfaced in design iteration state/UI.",
                "HFSS generated-runner matrix compact contract-count summary detected."
                if has_hfss_generated_runner_matrix_contract_count_summary
                else "HFSS generated-runner matrix compact contract-count summary missing.",
                _hfss_compact_summary_validation_evidence(hfss_compact_summary_validation),
                "HFSS generated-runner matrix compact translation-block detail detected."
                if has_hfss_generated_runner_matrix_translation_block_summary
                else "HFSS generated-runner matrix compact translation-block detail missing.",
                "HFSS generated-runner matrix compact translation-block repair summary detected."
                if has_hfss_generated_runner_matrix_translation_block_repair_summary
                else "HFSS generated-runner matrix compact translation-block repair summary missing.",
                "HFSS generated-runner matrix compact translation-block repair policy validation detected."
                if has_hfss_generated_runner_matrix_translation_block_repair_policy_validation
                else "HFSS generated-runner matrix compact translation-block repair policy validation missing.",
                "HFSS generated-runner terminal fixture geometry validation detected."
                if has_hfss_generated_runner_matrix_terminal_fixture_validation
                else "HFSS generated-runner terminal fixture geometry validation missing.",
                "HFSS generated-runner Terminal sheet source-group preflight case detected."
                if has_hfss_generated_runner_matrix_terminal_sheet_source_case
                else "HFSS generated-runner Terminal sheet source-group preflight case missing.",
                "HFSS generated-runner matrix license-gated retry wrapper detected."
                if has_hfss_generated_runner_matrix_license_retry
                else "HFSS generated-runner matrix license-gated retry wrapper missing.",
                _hfss_generated_runner_matrix_retry_evidence(hfss_generated_runner_matrix_retry),
                "HFSS generated-runner matrix retry decision is surfaced in design iteration state/UI."
                if has_generated_runner_matrix_retry_ui_trace
                else "HFSS generated-runner matrix retry decision is not surfaced in design iteration state/UI.",
                "HFSS generated-runner matrix retry report freshness is surfaced in design iteration state/UI."
                if has_generated_runner_matrix_retry_freshness_trace
                else "HFSS generated-runner matrix retry report freshness is not surfaced in design iteration state/UI.",
                "HFSS generated-runner matrix retry readiness can be refreshed without launching AEDT/HFSS."
                if has_generated_runner_matrix_retry_refresh_action
                else "HFSS generated-runner matrix retry readiness cannot yet be refreshed from the app without a live-launch path.",
                "HFSS Terminal solid-conductor block exposes a sheet-conductor repair recipe."
                if has_hfss_terminal_solid_conductor_repair_recipe
                else "HFSS Terminal solid-conductor block does not yet expose a sheet-conductor repair recipe.",
                "HFSS generated-runner matrix auto-loss script contract summary is surfaced in design iteration state/UI."
                if has_hfss_generated_runner_matrix_auto_loss_contract_status_trace
                else "HFSS generated-runner matrix auto-loss script contract summary is not surfaced in design iteration state/UI.",
                _hfss_auto_loss_contract_evidence(hfss_auto_loss_script_contract_summary)
                if has_hfss_generated_runner_matrix_auto_loss_contract_status_trace
                else "Latest HFSS generated-runner auto-loss script contract summary is hidden from design iteration status.",
                "Latest HFSS generated-runner fixture matrix report detected."
                if has_hfss_generated_runner_matrix_report
                else "Latest HFSS generated-runner fixture matrix report missing.",
                "Latest HFSS generated-runner matrix live solve/export report completed."
                if has_hfss_generated_runner_matrix_live_success
                else "Latest HFSS generated-runner matrix live solve/export report not completed.",
                "Latest HFSS generated-runner weighted matrix live case completed."
                if has_hfss_generated_runner_matrix_weighted_live_success
                else "Latest HFSS generated-runner weighted matrix live case not completed.",
                "Latest HFSS generated-runner terminal matrix live case completed."
                if has_hfss_generated_runner_matrix_terminal_live_success
                else "Latest HFSS generated-runner terminal matrix live case not completed.",
                "HFSS Stackup3D Terminal live-gated smoke validator detected."
                if has_hfss_stackup_terminal_smoke_validator
                else "HFSS Stackup3D Terminal live-gated smoke validator missing.",
                "HFSS Stackup3D Terminal smoke tests detected."
                if has_hfss_stackup_terminal_smoke_tests
                else "HFSS Stackup3D Terminal smoke tests missing.",
                "Latest HFSS Stackup3D Terminal smoke report detected."
                if has_hfss_stackup_terminal_smoke_report
                else "Latest HFSS Stackup3D Terminal smoke report missing.",
                "HFSS Stackup3D Terminal cumulative smoke history detected."
                if has_hfss_stackup_terminal_smoke_history
                else "HFSS Stackup3D Terminal cumulative smoke history missing.",
                "HFSS Stackup3D Terminal licensed retry readiness wrapper detected."
                if has_hfss_stackup_terminal_license_retry
                else "HFSS Stackup3D Terminal licensed retry readiness wrapper missing.",
                "HFSS Stackup3D Terminal retry decision trace detected."
                if has_hfss_stackup_terminal_retry_decision
                else "HFSS Stackup3D Terminal retry decision trace missing.",
                "HFSS Stackup3D Terminal retry decision is surfaced in design iteration state/UI."
                if has_stackup_terminal_retry_ui_trace
                else "HFSS Stackup3D Terminal retry decision is not surfaced in design iteration state/UI.",
                "HFSS Stackup3D Terminal retry report freshness is surfaced in design iteration state/UI."
                if has_stackup_terminal_retry_freshness_trace
                else "HFSS Stackup3D Terminal retry report freshness is not surfaced in design iteration state/UI.",
                "HFSS Stackup3D Terminal retry readiness can be refreshed without launching AEDT/HFSS."
                if has_stackup_terminal_retry_refresh_action
                else "HFSS Stackup3D Terminal retry readiness cannot yet be refreshed from the app without a live-launch path.",
                "HFSS Stackup3D Terminal no-launch build plan is surfaced in retry reports and UI."
                if has_stackup_terminal_build_plan_trace
                else "HFSS Stackup3D Terminal no-launch build plan is not yet surfaced in retry reports and UI.",
                "HFSS Stackup3D Terminal no-launch build plan validation gate detected."
                if has_stackup_terminal_build_plan_validation_trace
                else "HFSS Stackup3D Terminal no-launch build plan validation gate missing.",
                "HFSS Stackup3D Terminal setup/pass and lumped-port reference contract validation detected."
                if has_stackup_terminal_setup_contract_validation
                else "HFSS Stackup3D Terminal setup/pass and lumped-port reference contract validation missing.",
                "Latest HFSS Stackup3D Terminal licensed retry report detected."
                if has_hfss_stackup_terminal_license_retry_report
                else "Latest HFSS Stackup3D Terminal licensed retry report missing.",
                "Latest HFSS Stackup3D Terminal live solve/export report completed."
                if has_hfss_stackup_terminal_live_success
                else "Latest HFSS Stackup3D Terminal live solve/export report not completed.",
                "HFSS Stackup3D Terminal launch is currently license-gated with zero available electronics_desktop features."
                if has_hfss_stackup_terminal_license_unavailable
                else "HFSS Stackup3D Terminal license gate is not currently reporting zero available features.",
                "HFSS Stackup3D Terminal licensed retry was deferred before launch by the license gate."
                if has_hfss_stackup_terminal_license_retry_deferred
                else "HFSS Stackup3D Terminal licensed retry has not yet been deferred by a readiness report.",
                "HFSS generated-runner existing-process launch guard detected."
                if has_hfss_generated_runner_smoke_validator
                else "HFSS generated-runner existing-process launch guard missing.",
                "HFSS generated-runner non-launch AEDT preflight detected."
                if has_hfss_generated_runner_smoke_validator
                else "HFSS generated-runner non-launch AEDT preflight missing.",
                "HFSS generated-runner live process ownership audit detected."
                if has_hfss_generated_runner_smoke_validator
                else "HFSS generated-runner live process ownership audit missing.",
                "HFSS generated-runner project-stem cleanup verification detected."
                if has_hfss_generated_runner_smoke_validator
                else "HFSS generated-runner project-stem cleanup verification missing.",
                "HFSS manual-review regression validator detected."
                if has_hfss_manual_review_regression
                else "HFSS manual-review regression validator missing.",
                "HFSS manual-review regression tests detected."
                if has_hfss_manual_review_regression_tests
                else "HFSS manual-review regression tests missing.",
                "Latest HFSS manual-review regression report detected."
                if has_hfss_manual_review_regression_report
                else "Latest HFSS manual-review regression report missing.",
                "HFSS body/material-grid explicit near-field regression detected."
                if has_body_material_grid_hfss_regression
                else "HFSS body/material-grid explicit near-field regression missing.",
                "HFSS dynamic body/packaging motion-warning regression detected."
                if has_dynamic_body_package_hfss_regression
                else "HFSS dynamic body/packaging motion-warning regression missing.",
                "HFSS expanded motion snapshot regression detected."
                if has_hfss_expanded_motion_snapshot_regression
                else "HFSS expanded motion snapshot regression missing.",
                "Motion snapshot batch validation harness detected."
                if has_motion_snapshot_batch_validation
                else "Motion snapshot batch validation harness missing.",
                "Motion snapshot batch validation tests detected."
                if has_motion_snapshot_batch_tests
                else "Motion snapshot batch validation tests missing.",
                "Latest motion snapshot batch validation report detected."
                if has_motion_snapshot_batch_report
                else "Latest motion snapshot batch validation report missing.",
                "Motion snapshot batch report is surfaced in the design iteration UI."
                if has_motion_snapshot_batch_ui_trace
                else "Motion snapshot batch report is not yet surfaced in the design iteration UI.",
                "Motion snapshot relation-inheritance and interpolation policy validation detected."
                if has_motion_relation_policy_validation
                else "Motion snapshot relation-inheritance and interpolation policy validation missing.",
                "HFSS dynamic-scene live gate detected."
                if has_dynamic_scene_live_gate
                else "HFSS dynamic-scene live gate missing.",
                "HFSS dynamic-scene live gate is wired into chatbot/UI launch paths."
                if has_dynamic_scene_gate_integration
                else "HFSS dynamic-scene live gate is not yet wired into chatbot/UI launch paths.",
                "HFSS dynamic-scene gate blocker transcript coverage detected."
                if has_dynamic_scene_gate_transcript_coverage
                else "HFSS dynamic-scene gate blocker transcript coverage missing.",
                "HFSS dynamic-scene mesh-policy review controls detected."
                if has_dynamic_scene_mesh_policy_gate_integration
                else "HFSS dynamic-scene mesh-policy review controls missing.",
                "HFSS dynamic-scene mesh manifest auto-discovery detected."
                if has_dynamic_scene_mesh_manifest_auto_discovery
                else "HFSS dynamic-scene mesh manifest auto-discovery missing.",
                "HFSS dynamic-scene first-class artifact state detected."
                if has_dynamic_scene_hfss_artifact_state
                else "HFSS dynamic-scene first-class artifact state missing.",
                "HFSS dynamic-scene persisted artifact state and UI summary detected."
                if has_dynamic_scene_persisted_hfss_artifact_state
                else "HFSS dynamic-scene persisted artifact state and UI summary missing.",
                "HFSS dynamic-scene artifact use/clear controls detected."
                if has_dynamic_scene_hfss_artifact_controls
                else "HFSS dynamic-scene artifact use/clear controls missing.",
                "HFSS dynamic-scene artifact mesh-review summary detected."
                if has_dynamic_scene_hfss_artifact_mesh_review_summary
                else "HFSS dynamic-scene artifact mesh-review summary missing.",
                "HFSS dynamic-scene guided review-note scaffold detected."
                if has_dynamic_scene_hfss_review_note_scaffold
                else "HFSS dynamic-scene guided review-note scaffold missing.",
                "HFSS dynamic-scene mesh review-note audit persistence detected."
                if has_dynamic_scene_hfss_review_note_audit
                else "HFSS dynamic-scene mesh review-note audit persistence missing.",
                "HFSS dynamic-scene gate review-note report redaction detected."
                if has_dynamic_scene_hfss_review_note_report_redaction
                else "HFSS dynamic-scene gate review-note report redaction missing.",
                "HFSS dynamic-scene reviewed-mesh audit reference gate detected."
                if has_dynamic_scene_hfss_review_audit_reference_gate
                else "HFSS dynamic-scene reviewed-mesh audit reference gate missing.",
                "HFSS dynamic-scene mesh review audit artifact integrity gate detected."
                if has_dynamic_scene_hfss_review_audit_integrity_gate
                else "HFSS dynamic-scene mesh review audit artifact integrity gate missing.",
                "HFSS dynamic-scene mesh review HMAC attestation gate detected."
                if has_dynamic_scene_hfss_review_audit_hmac_attestation
                else "HFSS dynamic-scene mesh review HMAC attestation gate missing.",
                "HFSS dynamic-scene dynamic body/packaging mesh-policy readiness fixture detected."
                if has_dynamic_scene_dynamic_body_gate_fixture
                else "HFSS dynamic-scene dynamic body/packaging mesh-policy readiness fixture missing.",
            ],
            [
                "Add HFSS radiation open-region lowering."
                if not (has_hfss_open_region_lowering and has_hfss_open_region_validation and has_hfss_open_region_tests)
                else "Add HFSS plane-wave excitation lowering."
                if not (has_hfss_plane_wave_lowering and has_hfss_plane_wave_tests)
                else "Add HFSS Floquet port lowering."
                if not (has_hfss_floquet_lowering and has_hfss_floquet_tests)
                else "Add HFSS periodic boundary lowering."
                if not (has_hfss_periodic_boundary_lowering and has_hfss_periodic_boundary_tests)
                else "Add HFSS targeted radiation boundary lowering."
                if not (has_hfss_targeted_radiation_lowering and has_hfss_targeted_radiation_tests)
                else "Add HFSS near-field volume output lowering."
                if not (has_hfss_near_field_volume_lowering and has_hfss_near_field_volume_tests)
                else "Add explicit HFSS near-field invalid-grid diagnostics."
                if not has_hfss_near_field_grid_diagnostics
                else "Add explicit HFSS near-field unsupported-target diagnostics."
                if not has_hfss_near_field_target_diagnostics
                else "Add explicit HFSS near-field invalid-padding diagnostics."
                if not has_hfss_near_field_padding_diagnostics
                else "Add explicit HFSS near-field invalid output text diagnostics."
                if not has_hfss_near_field_output_text_diagnostics
                else "Add explicit HFSS near-field unsupported grid-type diagnostics."
                if not has_hfss_near_field_grid_type_diagnostics
                else "Add explicit HFSS near-field unsupported export-option diagnostics."
                if not has_hfss_near_field_export_option_diagnostics
                else "Add explicit HFSS near-field invalid bounds diagnostics."
                if not has_hfss_near_field_bounds_diagnostics
                else "Add HFSS S-parameter Touchstone output lowering."
                if not (has_hfss_sparameter_touchstone_lowering and has_hfss_sparameter_touchstone_tests)
                else "Add HFSS S-parameter CSV report exports."
                if not (has_hfss_sparameter_csv_lowering and has_hfss_sparameter_csv_tests)
                else "Add HFSS far-field CSV report exports."
                if not (has_hfss_far_field_csv_lowering and has_hfss_far_field_csv_tests)
                else "Add explicit HFSS far-field unsupported sweep diagnostics."
                if not has_hfss_far_field_sweep_diagnostics
                else "Add explicit HFSS far-field unsupported setup-sweep diagnostics."
                if not has_hfss_far_field_setup_sweep_diagnostics
                else "Add HFSS far-field explicit setup-sweep acceptance coverage."
                if not has_hfss_far_field_setup_sweep_acceptance
                else "Add explicit HFSS far-field invalid frequency diagnostics."
                if not has_hfss_far_field_frequency_diagnostics
                else "Add explicit HFSS far-field invalid report-name diagnostics."
                if not has_hfss_far_field_report_name_diagnostics
                else "Add explicit HFSS far-field unsupported expression diagnostics."
                if not has_hfss_far_field_expression_diagnostics
                else "Add explicit HFSS far-field invalid sphere and angle-range diagnostics."
                if not has_hfss_far_field_sphere_diagnostics
                else "Add explicit HFSS far-field missing radiation-context diagnostics."
                if not has_hfss_far_field_radiation_context_diagnostics
                else "Add explicit HFSS far-field unsupported source-context diagnostics."
                if not has_hfss_far_field_source_context_diagnostics
                else "Add explicit HFSS far-field source-selector conflict diagnostics."
                if not has_hfss_far_field_source_selector_conflict_diagnostics
                else "Add explicit HFSS far-field source-group invalid-structure diagnostics."
                if not has_hfss_far_field_source_group_diagnostics
                else "Sanitize HFSS generated report and sphere names consistently in adapter manifests and runner specs."
                if not has_hfss_output_name_sanitization
                else "Add deterministic max-length handling for sanitized HFSS object and export names."
                if not has_hfss_output_name_length_cap
                else "Gate duplicate sanitized HFSS output report and conflicting sphere names before manifest generation or AEDT launch."
                if not has_hfss_output_name_collision_gate
                else "Surface HFSS generated-name normalization and collision diagnostics in chat/planning logs."
                if not has_hfss_output_name_diagnostic_logs
                else "Add HFSS source-context far-field report variants."
                if not (has_hfss_far_field_source_context_lowering and has_hfss_far_field_source_context_tests)
                else "Add HFSS source-group far-field report variants and solved-source introspection."
                if not (has_hfss_far_field_source_group_lowering and has_hfss_far_field_source_group_tests)
                else "Add HFSS explicit source-group creation from source sets."
                if not (
                    has_hfss_far_field_source_group_creation_lowering
                    and has_hfss_far_field_source_group_creation_tests
                )
                else "Add HFSS source magnitude/phase weighting for generated source groups."
                if not (
                    has_hfss_far_field_source_group_weighting_lowering
                    and has_hfss_far_field_source_group_weighting_tests
                )
                else "Add HFSS terminal source termination and impedance weighting."
                if not (
                    has_hfss_terminal_source_weighting_lowering
                    and has_hfss_terminal_source_weighting_tests
                )
                else "Add HFSS lumped-port lowering."
                if not (has_hfss_lumped_port_lowering and has_hfss_lumped_port_tests)
                else "Add HFSS wave-port lowering."
                if not (has_hfss_wave_port_lowering and has_hfss_wave_port_tests)
                else "Add HFSS local mesh refinement lowering."
                if not (has_hfss_mesh_refinement_lowering and has_hfss_mesh_refinement_tests)
                else "Add material-aware HFSS mesh policy recommendations."
                if not has_hfss_material_mesh_policy
                else "Surface material-aware HFSS mesh policy recommendations in adapter compatibility logs."
                if not has_hfss_material_mesh_policy_warnings
                else "Gate generated-runner live launch on unresolved HFSS mesh-policy recommendations."
                if not has_hfss_mesh_policy_live_gate
                else "Add generated-runner structured failure reports and cleanup release tests."
                if not has_hfss_generated_runner_failure_reporting
                else "Add generated-runner no-launch preflight CLI."
                if not has_hfss_generated_runner_preflight_cli
                else "Add generated-runner no-launch port-excitation preflight validation."
                if not has_hfss_generated_runner_preflight_port_validation
                else "Add generated-runner no-launch material-reference preflight validation."
                if not has_hfss_generated_runner_preflight_material_validation
                else "Add generated-runner no-launch source/boundary lowering preflight validation."
                if not has_hfss_generated_runner_preflight_source_boundary_validation
                else "Add generated-runner no-launch mesh-refinement preflight validation."
                if not has_hfss_generated_runner_preflight_mesh_validation
                else "Add generated-runner no-launch output-lowering preflight validation."
                if not has_hfss_generated_runner_preflight_output_validation
                else "Gate generated-runner direct --solve on unresolved HFSS mesh-policy recommendations."
                if not has_hfss_generated_runner_mesh_policy_solve_gate
                else "Record generated-runner mesh-policy review audit metadata in run reports and output manifests."
                if not has_hfss_generated_runner_mesh_policy_review_audit
                else "Redact mesh-policy review notes from generated-runner validation reports."
                if not has_hfss_generated_runner_review_note_report_redaction
                else "Add a live AEDT smoke validator for HFSS source groups and Edit Sources."
                if not (has_hfss_live_smoke_validator and has_hfss_live_smoke_tests)
                else "Run the HFSS live-smoke validator default report."
                if not has_hfss_live_smoke_report
                else "Add generated-runner live AEDT solve/export smoke for weighted far-field reports."
                if not (has_hfss_generated_runner_smoke_validator and has_hfss_generated_runner_smoke_tests)
                else "Require generated-runner --preflight before generated-runner live solve."
                if not has_hfss_generated_runner_smoke_preflight_gate
                else "Run the HFSS generated-runner smoke default report."
                if not has_hfss_generated_runner_smoke_report
                else "Add regression tests that assert lowered setup commands remove the corresponding manual-review warnings."
                if not (has_hfss_manual_review_regression and has_hfss_manual_review_regression_tests)
                else "Run the HFSS manual-review regression report."
                if not has_hfss_manual_review_regression_report
                else "Run the generated-runner smoke with --allow-launch on a licensed host when a solve window is available."
                if not has_hfss_generated_runner_live_success
                else "Add generated-runner fixture matrix for mixed source groups, terminal studies, ports, and near-field grids."
                if not (has_hfss_generated_runner_matrix and has_hfss_generated_runner_matrix_tests)
                else "Add layered packaging/material-grid generated-runner fixture coverage."
                if not has_hfss_generated_runner_matrix_layered_packaging_case
                else "Run the HFSS generated-runner fixture matrix default report."
                if not has_hfss_generated_runner_matrix_report
                else "Surface HFSS generated-runner auto-loss script contract summary in design iteration state/UI."
                if not has_hfss_generated_runner_matrix_auto_loss_contract_status_trace
                else "Surface repair metadata for expected generated-runner matrix translation blocks."
                if not has_hfss_generated_runner_matrix_translation_block_repair_summary
                else "Validate no-launch and user-acceptance policy for generated-runner matrix repair metadata."
                if not has_hfss_generated_runner_matrix_translation_block_repair_policy_validation
                else "Surface HFSS generated-runner matrix retry readiness in design iteration state/UI."
                if not has_generated_runner_matrix_retry_ui_trace
                else "Surface HFSS generated-runner matrix retry freshness in design iteration state/UI."
                if not has_generated_runner_matrix_retry_freshness_trace
                else "Add a no-launch app refresh action for HFSS generated-runner matrix retry readiness."
                if not has_generated_runner_matrix_retry_refresh_action
                else "Run weighted generated-runner matrix case with --allow-launch on a licensed host."
                if not has_hfss_generated_runner_matrix_weighted_live_success
                else "Add Stackup3D Terminal live proof for sheet-conductor signal/reference layers."
                if not (has_hfss_stackup_terminal_smoke_validator and has_hfss_stackup_terminal_smoke_tests)
                else "Run the HFSS Stackup3D Terminal smoke default report."
                if not has_hfss_stackup_terminal_smoke_report
                else "Run the HFSS Stackup3D Terminal smoke history-enabled preflight."
                if not has_hfss_stackup_terminal_smoke_history
                else "Persist HFSS dynamic-scene artifact state and surface it in the planning UI."
                if not has_dynamic_scene_persisted_hfss_artifact_state
                else "Add explicit use-latest and clear controls for persisted HFSS dynamic-scene artifact state."
                if not has_dynamic_scene_hfss_artifact_controls
                else "Surface unresolved mesh-policy recommendation details next to persisted HFSS artifact controls."
                if not has_dynamic_scene_hfss_artifact_mesh_review_summary
                else "Add a real review-note scaffold and block unedited generated notes before allowing mesh-policy warnings."
                if not has_dynamic_scene_hfss_review_note_scaffold
                else "Persist edited mesh-policy review notes as timestamped audit artifacts linked to the manifest and gate report."
                if not has_dynamic_scene_hfss_review_note_audit
                else "Redact dynamic-scene gate mesh review notes from persisted reports."
                if not has_dynamic_scene_hfss_review_note_report_redaction
                else "Require reviewed-mesh overrides to reference the latest matching mesh-policy review audit before warnings can pass."
                if not has_dynamic_scene_hfss_review_audit_reference_gate
                else "Verify the durable mesh-policy review audit artifact before accepting reviewed-mesh override references."
                if not has_dynamic_scene_hfss_review_audit_integrity_gate
                else "Add HMAC-backed review attestations for mesh-policy review audits in strict deployments."
                if not has_dynamic_scene_hfss_review_audit_hmac_attestation
                else "Add no-launch dynamic-scene dynamic body/packaging gate/status coverage for generated mesh-policy blockers."
                if not has_dynamic_scene_dynamic_body_gate_fixture
                else STACKUP_RETRY_UI_TRACE_ACTION
                if not has_stackup_terminal_retry_ui_trace
                else STACKUP_RETRY_FRESHNESS_ACTION
                if not has_stackup_terminal_retry_freshness_trace
                else STACKUP_RETRY_REFRESH_ACTION
                if not has_stackup_terminal_retry_refresh_action
                else "Surface Stackup3D Terminal no-launch build plan in retry reports, state, and UI."
                if not has_stackup_terminal_build_plan_trace
                else "Add Stackup3D Terminal no-launch build-plan validation before supervised live launch."
                if not has_stackup_terminal_build_plan_validation_trace
                else "Harden Stackup3D Terminal setup/pass and lumped-port reference contract validation before supervised live launch."
                if not has_stackup_terminal_setup_contract_validation
                else _stackup_terminal_live_recommendation(
                    live_success=has_hfss_stackup_terminal_live_success,
                    license_unavailable=has_hfss_stackup_terminal_license_unavailable,
                    offline_fixture_expanded=has_offline_body_material_grid_regression,
                    dynamic_fixture_expanded=has_offline_dynamic_body_package_regression,
                    motion_snapshot_expanded=has_motion_snapshot_expansion_regression,
                    motion_batch_validated=has_motion_snapshot_batch_regression,
                    motion_ui_traceable=has_motion_snapshot_batch_ui_trace,
                    motion_relation_policy_validated=has_motion_relation_policy_validation,
                    motion_live_gate_present=has_dynamic_scene_live_gate,
                    motion_gate_integrated=has_dynamic_scene_gate_integration,
                    motion_gate_transcript_covered=has_dynamic_scene_gate_transcript_coverage,
                    stackup_license_retry_deferred=has_hfss_stackup_terminal_license_retry_deferred,
                ),
                _stackup_terminal_followup_recommendation(
                    live_success=has_hfss_stackup_terminal_live_success,
                    license_unavailable=has_hfss_stackup_terminal_license_unavailable,
                ),
            ],
        ),
        _phase(
            "cross_solver_validation",
            "Cross-solver fixture validation",
            _status(
                has_cross_solver_validation and has_cross_solver_tests and has_cross_solver_report,
                partial=has_cross_solver_validation or has_cross_solver_tests or has_cross_solver_report,
            ),
            "Runs SimIR golden fixtures through real adapter translation paths and validates emitted artifacts.",
            [
                "Cross-solver validation harness detected."
                if has_cross_solver_validation
                else "Cross-solver validation harness missing.",
                "Cross-solver validation tests detected."
                if has_cross_solver_tests
                else "Cross-solver validation tests missing.",
                "Latest cross-solver validation report detected."
                if has_cross_solver_report
                else "Latest cross-solver validation report missing.",
                "Cross-solver body/material-grid fixture assertions detected."
                if has_body_material_grid_cross_solver_tests
                else "Cross-solver body/material-grid fixture assertions missing.",
                "Cross-solver dynamic body/packaging fixture assertions detected."
                if has_dynamic_body_package_cross_solver_tests
                else "Cross-solver dynamic body/packaging fixture assertions missing.",
            ],
            [
                "Implement cross-solver fixture validation harness."
                if not has_cross_solver_validation
                else "Add cross-solver validation tests."
                if not has_cross_solver_tests
                else "Run cross-solver fixture validation report."
                if not has_cross_solver_report
                else "Wire adapter selection into `/api/geometry` and `/api/scene` compatibility paths.",
                "Expand corpus-backed fixtures for human/body, packaging, and material-sensing scenes.",
            ],
        ),
        _phase(
            "api_integration",
            "SimIR API compatibility routing",
            _status(
                has_api_adapter_selection and has_api_geometry_compat and has_api_scene_compat and has_api_compat_tests,
                partial=has_api_adapter_selection or has_api_geometry_compat or has_api_scene_compat or has_api_compat_tests,
            ),
            "Routes legacy geometry and scene requests through SimIR adapter assessment before solver execution.",
            [
                "Adapter selection helper detected." if has_api_adapter_selection else "Adapter selection helper missing.",
                "Geometry API compatibility payload detected." if has_api_geometry_compat else "Geometry API compatibility payload missing.",
                "Scene API compatibility payload detected." if has_api_scene_compat else "Scene API compatibility payload missing.",
                "API compatibility tests detected." if has_api_compat_tests else "API compatibility tests missing.",
            ],
            [
                "Implement SimIR adapter selection helper."
                if not has_api_adapter_selection
                else "Wire `/api/geometry` into SimIR compatibility reports."
                if not has_api_geometry_compat
                else "Wire `/api/scene` into SimIR compatibility reports."
                if not has_api_scene_compat
                else "Add API compatibility route tests."
                if not has_api_compat_tests
                else "Wire material lookup into SimIR conversion.",
                "Expose compatibility reports in the planning UI logs.",
            ],
        ),
        _phase(
            "material_grounding",
            "Material-grounded SimIR conversion",
            _status(
                has_material_grounding and has_converter_material_grounding,
                partial=has_material_grounding or has_converter_material_grounding,
            ),
            "Legacy geometry and scene conversion resolves materials through the provenance-tracked material store when available.",
            [
                "Material grounding helper detected." if has_material_grounding else "Material grounding helper missing.",
                "SimIR converters use material grounding." if has_converter_material_grounding else "SimIR converters still use only local material assumptions.",
            ],
            [
                "Implement material grounding helper."
                if not has_material_grounding
                else "Wire material grounding into SimIR converters."
                if not has_converter_material_grounding
                else "Expose compatibility reports in the planning UI logs.",
                "Expand material coverage for FR4, copper, air, human tissue, fruit, plastics, glass, paper, and bags.",
            ],
        ),
        _phase(
            "common_material_coverage",
            "Common material coverage",
            _status(
                has_common_material_seed
                and has_common_seed_merge_command
                and has_common_material_seed_tests
                and has_default_material_library,
                partial=has_common_material_seed or has_default_material_library,
            ),
            "Source-backed seed and merge path covers common conversational materials while preserving vendor/library aliases.",
            [
                "Common material seed helper detected." if has_common_material_seed else "Common material seed helper missing.",
                "Seed merge command detected." if has_common_seed_merge_command else "Seed merge command missing.",
                "Common material seed tests detected." if has_common_material_seed_tests else "Common material seed tests missing.",
                "Merged default material library detected." if has_default_material_library else "Merged default material library missing.",
            ],
            [
                "Implement common source-backed material seed and merge helper."
                if not has_common_material_seed
                else "Add common material seed tests."
                if not has_common_material_seed_tests
                else "Generate merged default material library."
                if not has_default_material_library
                else "Add HFSS lowering for common unsupported geometry primitives.",
                "Add material-specific frequency/model selection instead of only representative constants.",
            ],
        ),
        _phase(
            "compatibility_log_visibility",
            "Compatibility report visibility",
            _status(
                has_api_simir_log_formatter
                and has_geometry_ui_simir_logs
                and has_scene_ui_simir_logs
                and has_structured_schema_diagnostic_ui
                and has_material_frequency_repair_candidates
                and has_material_frequency_repair_candidate_ui
                and has_material_frequency_repair_application
                and has_material_frequency_repair_ui_apply
                and has_material_frequency_repair_audit_visibility
                and has_material_frequency_repair_decision_controls
                and has_material_frequency_repair_accept_artifacts
                and has_accepted_repair_audit_policy_validation
                and has_accepted_repair_audit_policy_integrity
                and has_material_frequency_repair_execution_gate
                and has_solver_repair_candidates
                and has_solver_repair_diagnostic_logs
                and has_solver_repair_candidate_ui
                and has_terminal_sheet_repair_application
                and has_solver_repair_ui_apply
                and has_scene_accepted_repair_reference_propagation,
                partial=has_api_simir_log_formatter
                or has_geometry_ui_simir_logs
                or has_scene_ui_simir_logs
                or has_structured_schema_diagnostic_ui
                or has_material_frequency_repair_candidates
                or has_material_frequency_repair_candidate_ui
                or has_material_frequency_repair_application
                or has_material_frequency_repair_ui_apply
                or has_material_frequency_repair_audit_visibility
                or has_material_frequency_repair_decision_controls
                or has_material_frequency_repair_accept_artifacts
                or has_accepted_repair_audit_policy_validation
                or has_accepted_repair_audit_policy_integrity
                or has_material_frequency_repair_execution_gate
                or has_solver_repair_candidates
                or has_solver_repair_diagnostic_logs
                or has_solver_repair_candidate_ui
                or has_terminal_sheet_repair_application
                or has_solver_repair_ui_apply
                or has_scene_accepted_repair_reference_propagation,
            ),
            "SimIR conversion and adapter compatibility findings are visible in API logs, dashboard console output, and chat surfaces.",
            [
                "Backend SimIR diagnostic log formatter detected." if has_api_simir_log_formatter else "Backend SimIR diagnostic log formatter missing.",
                "Material-frequency compatibility diagnostics surface recommended actions."
                if has_material_frequency_schema_diagnostics
                else "Material-frequency compatibility diagnostics are not yet surfaced as structured recommended actions.",
                "3D UI renders SimIR API logs." if has_geometry_ui_simir_logs else "3D UI does not render SimIR API logs.",
                "Scene UI renders SimIR API logs." if has_scene_ui_simir_logs else "Scene UI does not render SimIR API logs.",
                "3D and scene UI render structured SimIR schema diagnostics."
                if has_structured_schema_diagnostic_ui
                else "3D and scene UI do not yet render structured SimIR schema diagnostics.",
                "Material-frequency repair candidates are queried from the material library."
                if has_material_frequency_repair_candidates
                else "Material-frequency repair candidates are not yet queried from the material library.",
                "3D and scene UI render material-frequency repair candidates."
                if has_material_frequency_repair_candidate_ui
                else "3D and scene UI do not yet render material-frequency repair candidates.",
                "Material-frequency repair application validates patched SimIR before adapter compatibility."
                if has_material_frequency_repair_application
                else "Material-frequency repair application does not yet validate patched SimIR before adapter compatibility.",
                "3D and scene UI can apply material-frequency repair candidates through the validated repair API."
                if has_material_frequency_repair_ui_apply
                else "3D and scene UI cannot yet apply material-frequency repair candidates through the repair API.",
                "Material-frequency repair audit/diff details are returned by the repair API and rendered in chat."
                if has_material_frequency_repair_audit_visibility
                else "Material-frequency repair audit/diff details are not yet visible after repair application.",
                "3D and scene UI expose repair accept/undo controls and gate follow-up simulation actions while a repair is pending."
                if has_material_frequency_repair_decision_controls
                else "3D and scene UI do not yet expose explicit repair accept/undo controls.",
                "Accepted repairs persist validated SimIR artifacts with audit IDs before becoming active."
                if has_material_frequency_repair_accept_artifacts
                else "Accepted repairs are not yet persisted through the generic validated SimIR artifact endpoint.",
                "Accepted repair artifacts validate no-launch repair audit policy before persistence and replay."
                if has_accepted_repair_audit_policy_validation
                else "Accepted repair artifacts do not yet validate repair audit policy before persistence and replay.",
                "Accepted repair artifacts verify stored repair audit policy metadata against recomputed policy digests."
                if has_accepted_repair_audit_policy_integrity
                else "Accepted repair artifacts do not yet detect stale stored repair audit policy metadata.",
                "Solver-bound repaired SimIR requests verify accepted artifact references before enqueue/execution."
                if has_material_frequency_repair_execution_gate
                else "Solver-bound repaired SimIR requests do not yet verify accepted artifact references.",
                "Solver repair candidates are normalized in SimIR compatibility payloads."
                if has_solver_repair_candidates
                else "Solver repair candidates are not yet normalized in SimIR compatibility payloads.",
                "Solver repair candidates are surfaced in backend SimIR diagnostic logs."
                if has_solver_repair_diagnostic_logs
                else "Solver repair candidates are not yet surfaced in backend SimIR diagnostic logs.",
                "3D and scene UI render solver repair candidates with validated-apply and unsupported-preview states."
                if has_solver_repair_candidate_ui
                else "3D and scene UI do not yet distinguish validated solver repairs from unsupported preview-only candidates.",
                "Terminal sheet-conductor repair application validates patched SimIR before adapter compatibility."
                if has_terminal_sheet_repair_application
                else "Terminal sheet-conductor repair application is not yet available.",
                "3D and scene UI can apply Terminal sheet-conductor repairs through the validated no-launch repair API."
                if has_solver_repair_ui_apply
                else "3D and scene UI cannot yet apply Terminal sheet-conductor repairs through the repair API.",
                "Scene analysis, sweep, and RIS optimization requests propagate and verify accepted repair artifacts."
                if has_scene_accepted_repair_reference_propagation
                else "Scene analysis tools do not yet propagate accepted repair artifact verification.",
            ],
            [
                "Implement backend SimIR diagnostic log formatter."
                if not has_api_simir_log_formatter
                else "Render SimIR diagnostics in the 3D UI."
                if not has_geometry_ui_simir_logs
                else "Render SimIR diagnostics in the scene UI."
                if not has_scene_ui_simir_logs
                else "Render structured SimIR schema diagnostics in the 3D and scene UI."
                if not has_structured_schema_diagnostic_ui
                else "Query material-frequency repair candidates from the material library."
                if not has_material_frequency_repair_candidates
                else "Render material-frequency repair candidates in the 3D and scene UI."
                if not has_material_frequency_repair_candidate_ui
                else "Apply selected material-frequency repairs to SimIR and re-run validation."
                if not has_material_frequency_repair_application
                else "Wire repair candidate buttons to the validated material-repair API."
                if not has_material_frequency_repair_ui_apply
                else "Expose material repair audit/diff details after repair application."
                if not has_material_frequency_repair_audit_visibility
                else "Add repair accept/undo controls and gate follow-up simulation actions while a repair is pending."
                if not has_material_frequency_repair_decision_controls
                else "Persist accepted repaired SimIR snapshots as first-class artifacts with audit IDs."
                if not has_material_frequency_repair_accept_artifacts
                else "Validate accepted repair audit policy before persisting repaired SimIR artifacts."
                if not has_accepted_repair_audit_policy_validation
                else "Verify stored accepted repair audit policy metadata against recomputed policy digests."
                if not has_accepted_repair_audit_policy_integrity
                else "Require solver-bound repaired SimIR requests to reference verified accepted artifacts."
                if not has_material_frequency_repair_execution_gate
                else "Normalize solver repair candidates in SimIR compatibility payloads."
                if not has_solver_repair_candidates
                else "Surface solver repair candidates in backend SimIR diagnostic logs."
                if not has_solver_repair_diagnostic_logs
                else "Render solver repair candidates in the 3D and scene UI with validated-apply and unsupported-preview states."
                if not has_solver_repair_candidate_ui
                else "Apply HFSS Terminal sheet-conductor repairs as validated no-launch SimIR patches."
                if not has_terminal_sheet_repair_application
                else "Wire Terminal repair preview cards to the validated no-launch repair API."
                if not has_solver_repair_ui_apply
                else "Propagate accepted repair artifact verification through scene analysis tools."
                if not has_scene_accepted_repair_reference_propagation
                else "Expand material coverage for FR4, copper, air, human tissue, fruit, plastics, glass, paper, and bags.",
                "Add HFSS lowering for common unsupported geometry primitives.",
            ],
        ),
    ]

    next_actions: List[Dict[str, Any]] = []
    for phase in phases:
        if phase["status"] != "complete":
            for action in phase["next_actions"][:2]:
                next_actions.append(
                    {
                        "phase": phase["id"],
                        "title": action,
                        "why": phase["detail"],
                        "status": "recommended",
                    }
                )
            if len(next_actions) >= 6:
                break

    if not next_actions:
        followup_phase_ids = [
            "hfss_setup_lowering",
            "cross_solver_validation",
            "common_material_coverage",
            "compatibility_log_visibility",
            "gpu_ui",
        ]
        phases_by_id = {phase["id"]: phase for phase in phases}
        for phase_id in followup_phase_ids:
            phase = phases_by_id.get(phase_id)
            if not phase:
                continue
            for action in phase["next_actions"][:1]:
                next_actions.append(
                    {
                        "phase": phase["id"],
                        "title": action,
                        "why": phase["detail"],
                        "status": "recommended",
                    }
                )
            if len(next_actions) >= 3:
                break

    return {
        "assessed_at": _now_iso(),
        "root": str(root),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "paper_count": paper_count,
        "open_pdf_count": pdf_count,
        "hfss_auto_loss_script_contract": hfss_auto_loss_script_contract_summary,
        "hfss_compact_summary_validation": hfss_compact_summary_validation,
        "hfss_generated_runner_matrix_retry": hfss_generated_runner_matrix_retry,
        "phases": phases,
        "next_actions": next_actions,
    }


def _file_contains(path: Path, needle: str) -> bool:
    try:
        return needle in path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False


def run_design_iteration_loop(
    objective: str = DEFAULT_OBJECTIVE,
    *,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    output_root: Path = REPO_ROOT,
    verify_hfss_summary: bool = False,
    log: Optional[LogFn] = None,
    phase: Optional[PhaseFn] = None,
) -> Dict[str, Any]:
    root = Path(output_root)
    logger = log or (lambda _message: None)
    phase_cb = phase or (lambda _phase, _detail, _progress: None)
    max_iterations = max(1, int(max_iterations or DEFAULT_MAX_ITERATIONS))

    phase_cb("Assessing", "Scanning MetaClaw artifacts and implementation gaps.", 0.08)
    logger("[design-loop] Scanning project artifacts and previous state.")
    hfss_compact_summary_verification: Dict[str, Any] = {}
    if verify_hfss_summary:
        phase_cb("Validating HFSS Summary", "Refreshing no-rerun HFSS compact summary validation.", 0.1)
        logger("[design-loop] Refreshing HFSS compact summary validation artifact.")
        hfss_compact_summary_verification = refresh_hfss_compact_summary_validation(root)
        status_text = "passed" if hfss_compact_summary_verification.get("success") else "failed"
        logger(f"[design-loop] HFSS compact summary validation {status_text}.")
    previous = load_latest_design_iteration_state(root)
    iterations: List[Dict[str, Any]] = []
    assessment: Dict[str, Any] = {}

    for index in range(max_iterations):
        progress = 0.12 + (0.72 * ((index + 1) / max_iterations))
        phase_cb("Planning", f"Revision pass {index + 1}/{max_iterations}.", progress)
        assessment = assess_project(root)
        complete = sum(1 for item in assessment["phases"] if item["status"] == "complete")
        partial = sum(1 for item in assessment["phases"] if item["status"] == "partial")
        planned = sum(1 for item in assessment["phases"] if item["status"] == "planned")
        next_action = assessment["next_actions"][0] if assessment["next_actions"] else {}
        iterations.append(
            {
                "iteration": index + 1,
                "timestamp": _now_iso(),
                "complete_phases": complete,
                "partial_phases": partial,
                "planned_phases": planned,
                "recommended_next": next_action,
                "status": "planned_next_increment",
            }
        )
        logger(
            "[design-loop] Pass "
            f"{index + 1}: {complete} complete, {partial} partial, {planned} planned; "
            f"next: {next_action.get('title', 'none')}"
        )

    result: Dict[str, Any] = {
        "success": True,
        "status": "ready_for_next_increment",
        "created_at": _now_iso(),
        "objective": str(objective or DEFAULT_OBJECTIVE).strip() or DEFAULT_OBJECTIVE,
        "previous_handoff_file": previous.get("handoff_file", ""),
        "assessment": assessment or assess_project(root),
        "hfss_compact_summary_verification": hfss_compact_summary_verification,
        "iterations": iterations,
        "message": "Design iteration loop updated the roadmap, state YAML, and timestamped handoff.",
    }
    phase_cb("Writing Handoff", "Persisting timestamped continuation summary.", 0.92)
    _write_artifacts(result, output_root=root)
    logger(f"[design-loop] Handoff summary: {result.get('handoff_file')}")
    logger(f"[design-loop] State YAML: {result.get('state_file')}")
    phase_cb("Completed", "Design iteration handoff is ready.", 1.0)
    return result


def _write_artifacts(result: Dict[str, Any], *, output_root: Path = REPO_ROOT) -> None:
    handoff_dir = output_root / ".metaclaw" / "handoffs"
    research_handoff_dir = output_root / "research" / "handoffs"
    runtime_dir = output_root / ".metaclaw" / "runtime"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    research_handoff_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    stamp = _stamp()
    state_file = runtime_dir / "design_iteration_state.yaml"
    handoff_file = handoff_dir / f"design_iteration_handoff_{stamp}.md"
    research_handoff_file = research_handoff_dir / f"design_iteration_handoff_{stamp}.md"
    result_file = handoff_dir / f"design_iteration_result_{stamp}.yaml"

    result["handoff_file"] = str(handoff_file)
    result["research_handoff_file"] = str(research_handoff_file)
    result["state_file"] = str(state_file)
    result["result_file"] = str(result_file)
    state_payload = _compact_state(result)
    result["schema"] = "metaclaw.design-iteration-result/2"
    result["encoding"] = "metaclaw.design-iteration-yaml/2"
    yaml_io.write_yaml(result_file, result)
    yaml_io.write_yaml(state_file, state_payload, overwrite=True)
    rendered = render_handoff_summary(result)
    with handoff_file.open("x", encoding="utf-8") as stream: stream.write(rendered)
    with research_handoff_file.open("x", encoding="utf-8") as stream: stream.write(rendered)


def _compact_state(result: Mapping[str, Any]) -> Dict[str, Any]:
    assessment = result.get("assessment") if isinstance(result.get("assessment"), Mapping) else {}
    phases = assessment.get("phases") if isinstance(assessment.get("phases"), list) else []
    next_actions = assessment.get("next_actions") if isinstance(assessment.get("next_actions"), list) else []
    return {
        "schema": "metaclaw.design-iteration-state/2",
        "encoding": "metaclaw.design-iteration-yaml/2",
        "updated_at": _now_iso(),
        "status": result.get("status", "unknown"),
        "objective": result.get("objective", DEFAULT_OBJECTIVE),
        "phase_count": len(phases),
        "complete_phase_count": sum(1 for item in phases if isinstance(item, Mapping) and item.get("status") == "complete"),
        "partial_phase_count": sum(1 for item in phases if isinstance(item, Mapping) and item.get("status") == "partial"),
        "planned_phase_count": sum(1 for item in phases if isinstance(item, Mapping) and item.get("status") == "planned"),
        "hfss_auto_loss_script_contract": (
            assessment.get("hfss_auto_loss_script_contract")
            if isinstance(assessment.get("hfss_auto_loss_script_contract"), Mapping)
            else {}
        ),
        "hfss_compact_summary_validation": (
            assessment.get("hfss_compact_summary_validation")
            if isinstance(assessment.get("hfss_compact_summary_validation"), Mapping)
            else {}
        ),
        "hfss_generated_runner_matrix_retry": (
            assessment.get("hfss_generated_runner_matrix_retry")
            if isinstance(assessment.get("hfss_generated_runner_matrix_retry"), Mapping)
            else {}
        ),
        "hfss_compact_summary_verification": (
            result.get("hfss_compact_summary_verification")
            if isinstance(result.get("hfss_compact_summary_verification"), Mapping)
            else {}
        ),
        "phases": phases,
        "next_actions": next_actions,
        "latest_iteration": (result.get("iterations") or [{}])[-1] if isinstance(result.get("iterations"), list) else {},
        "iteration_count": len(result.get("iterations", [])) if isinstance(result.get("iterations"), list) else 0,
        "handoff_file": result.get("handoff_file", ""),
        "research_handoff_file": result.get("research_handoff_file", ""),
        "result_file": result.get("result_file", ""),
        "message": result.get("message", ""),
    }


def load_latest_design_iteration_state(output_root: Path = REPO_ROOT) -> Dict[str, Any]:
    state_file = output_root / ".metaclaw" / "runtime" / "design_iteration_state.yaml"
    if not state_file.exists() and state_file.with_suffix(".json").exists():
        state_file = state_file.with_suffix(".json")  # Original inspection only.
    if not state_file.is_file():
        assessment = assess_project(output_root)
        return {
            "updated_at": "",
            "status": "not_started",
            "objective": DEFAULT_OBJECTIVE,
            "phase_count": len(assessment["phases"]),
            "complete_phase_count": sum(1 for item in assessment["phases"] if item["status"] == "complete"),
            "partial_phase_count": sum(1 for item in assessment["phases"] if item["status"] == "partial"),
            "planned_phase_count": sum(1 for item in assessment["phases"] if item["status"] == "planned"),
            "hfss_auto_loss_script_contract": assessment.get("hfss_auto_loss_script_contract", {}),
            "hfss_compact_summary_validation": assessment.get("hfss_compact_summary_validation", {}),
            "hfss_generated_runner_matrix_retry": assessment.get("hfss_generated_runner_matrix_retry", {}),
            "phases": assessment["phases"],
            "next_actions": assessment["next_actions"],
            "latest_iteration": {},
            "iteration_count": 0,
            "handoff_file": "",
            "research_handoff_file": "",
            "result_file": "",
            "message": "No design iteration loop has run yet.",
        }
    payload = _read_data(state_file)
    if state_file.suffix == ".yaml" and (payload.get("schema") != "metaclaw.design-iteration-state/2"
            or payload.get("encoding") != "metaclaw.design-iteration-yaml/2"):
        payload = {}  # Invalid current state never selects the original sibling.
    if not payload:
        return {
            "updated_at": "",
            "status": "error",
            "objective": DEFAULT_OBJECTIVE,
            "phase_count": 0,
            "complete_phase_count": 0,
            "partial_phase_count": 0,
            "planned_phase_count": 0,
            "hfss_auto_loss_script_contract": {},
            "hfss_compact_summary_validation": {},
            "hfss_generated_runner_matrix_retry": {},
            "phases": [],
            "next_actions": [],
            "latest_iteration": {},
            "iteration_count": 0,
            "handoff_file": "",
            "research_handoff_file": "",
            "result_file": "",
            "message": "Could not read design iteration state.",
        }
    enriched = dict(payload)
    enriched["hfss_auto_loss_script_contract"] = hfss_generated_runner_matrix_auto_contract_summary(output_root)
    enriched["hfss_compact_summary_validation"] = hfss_generated_runner_matrix_summary_validation_status(output_root)
    enriched["hfss_generated_runner_matrix_retry"] = hfss_generated_runner_matrix_retry_status(output_root)
    return enriched


def render_handoff_summary(result: Mapping[str, Any]) -> str:
    assessment = result.get("assessment") if isinstance(result.get("assessment"), Mapping) else {}
    phases = assessment.get("phases") if isinstance(assessment.get("phases"), list) else []
    next_actions = assessment.get("next_actions") if isinstance(assessment.get("next_actions"), list) else []
    iterations = result.get("iterations") if isinstance(result.get("iterations"), list) else []

    lines = [
        "# MetaClaw Design Iteration Handoff",
        "",
        f"- Timestamp: {_now_iso()}",
        f"- Status: {result.get('status', 'unknown')}",
        f"- Objective: {result.get('objective', DEFAULT_OBJECTIVE)}",
        f"- Previous handoff: {result.get('previous_handoff_file', '') or 'none'}",
        f"- Handoff file: {result.get('handoff_file', '')}",
        f"- Research handoff copy: {result.get('research_handoff_file', '')}",
        f"- Result JSON: {result.get('result_file', '')}",
        f"- State YAML: {result.get('state_file', '')}",
        "",
        "## Completed This Cycle",
    ]

    complete_phases = [item for item in phases if isinstance(item, Mapping) and item.get("status") == "complete"]
    if complete_phases:
        for item in complete_phases:
            lines.append(f"- {item.get('title')}: {item.get('detail')}")
    else:
        lines.append("- No phase is fully complete yet.")

    lines.extend(["", "## Current Phase Status"])
    for item in phases:
        if not isinstance(item, Mapping):
            continue
        lines.append(f"- [{item.get('status')}] {item.get('title')}: {item.get('detail')}")
        evidence = item.get("evidence") if isinstance(item.get("evidence"), list) else []
        for entry in evidence:
            lines.append(f"  - Evidence: {entry}")

    hfss_contract = assessment.get("hfss_auto_loss_script_contract")
    if isinstance(hfss_contract, Mapping):
        lines.extend(["", "## HFSS Auto-Loss Script Contract"])
        contract_status = "passed" if hfss_contract.get("success") else "needs_attention"
        if not hfss_contract.get("available"):
            contract_status = "missing_report"
        lines.append(f"- Status: {contract_status}")
        lines.append(f"- Report: {hfss_contract.get('report_path', '')}")
        lines.append(
            "- Coverage: "
            f"{hfss_contract.get('checked_case_count', 0)} checked case(s), "
            f"{hfss_contract.get('total_code_checks', 0)} code check(s), "
            f"{len(hfss_contract.get('mapped_codes', []))} mapped code(s), "
            f"{len(hfss_contract.get('unmapped_codes', []))} unmapped code(s)."
        )
        unmapped_codes = hfss_contract.get("unmapped_codes") if isinstance(hfss_contract.get("unmapped_codes"), list) else []
        if unmapped_codes:
            lines.append("- Unmapped codes: " + ", ".join(str(item) for item in unmapped_codes[:12]))

    hfss_summary_validation = assessment.get("hfss_compact_summary_validation")
    if isinstance(hfss_summary_validation, Mapping):
        lines.extend(["", "## HFSS Compact Summary Validation"])
        validation_status = "passed" if hfss_summary_validation.get("success") else "needs_attention"
        if not hfss_summary_validation.get("available"):
            validation_status = "missing_report"
        lines.append(f"- Status: {validation_status}")
        lines.append(f"- Report: {hfss_summary_validation.get('report_path', '')}")
        lines.append(f"- Compact summary: {hfss_summary_validation.get('summary_report_path', '')}")
        lines.append(
            "- Coverage: "
            f"{hfss_summary_validation.get('check_count', 0)} check(s), "
            f"summary exists={bool(hfss_summary_validation.get('summary_report_exists'))}, "
            f"cases payload present={bool(hfss_summary_validation.get('summary_has_cases_payload'))}."
        )
        translation_blocks = (
            hfss_summary_validation.get("translation_blocks")
            if isinstance(hfss_summary_validation.get("translation_blocks"), list)
            else []
        )
        if translation_blocks:
            lines.append(f"- Translation blocks: {len(translation_blocks)} expected block(s).")
            for block in translation_blocks[:6]:
                if not isinstance(block, Mapping):
                    continue
                error_codes = _string_list(block.get("error_codes"))
                failed_expected = _string_list(block.get("failed_expected_error_codes"))
                detail = f"  - {block.get('case_id', '')}: error codes={', '.join(error_codes[:8]) or 'none'}"
                if failed_expected:
                    detail += f"; failed expected={', '.join(failed_expected[:8])}"
                repair_summaries = (
                    block.get("repair_summaries")
                    if isinstance(block.get("repair_summaries"), list)
                    else []
                )
                repair_labels = [
                    str(repair.get("kind") or "")
                    for repair in repair_summaries
                    if isinstance(repair, Mapping) and str(repair.get("kind") or "").strip()
                ]
                if repair_labels:
                    detail += f"; repair={', '.join(repair_labels[:4])}"
                lines.append(detail)
        mesh_policy_review = (
            hfss_summary_validation.get("mesh_policy_review")
            if isinstance(hfss_summary_validation.get("mesh_policy_review"), Mapping)
            else {}
        )
        if mesh_policy_review and mesh_policy_review.get("checked_case_count"):
            lines.append(
                "- Mesh-policy review: "
                f"{mesh_policy_review.get('checked_case_count', 0)} checked case(s), "
                f"{mesh_policy_review.get('blocked_case_count', 0)} blocked for live launch, "
                f"{mesh_policy_review.get('total_recommendation_count', 0)} recommendation(s)."
            )
            blocked_cases = (
                mesh_policy_review.get("cases")
                if isinstance(mesh_policy_review.get("cases"), list)
                else []
            )
            for case in blocked_cases[:6]:
                if not isinstance(case, Mapping) or bool(case.get("ready")):
                    continue
                reasons = _string_list(case.get("blocker_reasons"))
                recommendations = (
                    case.get("recommendations")
                    if isinstance(case.get("recommendations"), list)
                    else []
                )
                targets = [
                    str(item.get("target_node", ""))
                    for item in recommendations
                    if isinstance(item, Mapping) and str(item.get("target_node", ""))
                ]
                detail = (
                    f"  - {case.get('case_id', '')}: "
                    f"{', '.join(reasons[:4]) or 'mesh_policy_review_required'}, "
                    f"recommendations={case.get('recommendation_count', 0)}"
                )
                if targets:
                    detail += f", first targets={', '.join(targets[:4])}"
                lines.append(detail)
        contract_preflight = (
            hfss_summary_validation.get("contract_preflight")
            if isinstance(hfss_summary_validation.get("contract_preflight"), Mapping)
            else {}
        )
        contract_totals = (
            contract_preflight.get("totals")
            if isinstance(contract_preflight.get("totals"), Mapping)
            else {}
        )
        if contract_preflight and contract_preflight.get("checked_case_count"):
            lines.append(
                "- Contract preflight counts: "
                f"{contract_preflight.get('checked_case_count', 0)} checked case(s), "
                f"setup={contract_totals.get('setup_contract_count', 0)}, "
                f"sweeps={contract_totals.get('frequency_sweep_contract_count', 0)}, "
                f"source/boundary={contract_totals.get('source_boundary_contract_count', 0)} "
                f"(call kwargs={contract_totals.get('source_boundary_call_kwargs_contract_count', 0)}), "
                f"outputs={contract_totals.get('output_contract_count', 0)} "
                f"(call kwargs={contract_totals.get('output_call_kwargs_contract_count', 0)})."
            )
        validation_errors = (
            hfss_summary_validation.get("errors")
            if isinstance(hfss_summary_validation.get("errors"), list)
            else []
        )
        if validation_errors:
            lines.append("- Errors: " + ", ".join(str(item) for item in validation_errors[:12]))

    hfss_matrix_retry = assessment.get("hfss_generated_runner_matrix_retry")
    if isinstance(hfss_matrix_retry, Mapping):
        lines.extend(["", "## HFSS Generated-Runner Matrix Retry Status"])
        if not hfss_matrix_retry.get("available"):
            retry_status = "missing_report"
        elif hfss_matrix_retry.get("deferred"):
            retry_status = "deferred_by_license"
        elif hfss_matrix_retry.get("ready"):
            retry_status = "ready_for_supervised_launch"
        elif hfss_matrix_retry.get("live_success"):
            retry_status = "live_retry_completed"
        elif hfss_matrix_retry.get("success"):
            retry_status = "passed"
        else:
            retry_status = "needs_attention"
        lines.append(f"- Status: {retry_status}")
        lines.append(f"- Report: {hfss_matrix_retry.get('report_path', '')}")
        lines.append(f"- Case: {hfss_matrix_retry.get('case_id', '') or 'none'}")
        lines.append(
            "- Retry decision: "
            f"{hfss_matrix_retry.get('decision', '') or 'none'}; "
            f"reason={hfss_matrix_retry.get('reason', '') or 'none'}."
        )
        lines.append(
            "- License: "
            f"checked={bool(hfss_matrix_retry.get('license_checked'))}, "
            f"ready={bool(hfss_matrix_retry.get('license_ready'))}, "
            f"available_count={hfss_matrix_retry.get('license_available_count')}, "
            f"reason={hfss_matrix_retry.get('license_reason', '') or 'none'}."
        )
        lines.append(
            "- Live execution: "
            f"requested={bool(hfss_matrix_retry.get('allow_launch')) and not bool(hfss_matrix_retry.get('preflight_only'))}, "
            f"attempted={bool(hfss_matrix_retry.get('live_attempted'))}, "
            f"success={bool(hfss_matrix_retry.get('live_success'))}."
        )
        message = str(hfss_matrix_retry.get("message") or "").strip()
        if message:
            lines.append(f"- Message: {message}")

    hfss_summary_verification = result.get("hfss_compact_summary_verification")
    if isinstance(hfss_summary_verification, Mapping) and hfss_summary_verification.get("attempted"):
        lines.extend(["", "## HFSS Compact Summary Verification Refresh"])
        refresh_status = "passed" if hfss_summary_verification.get("success") else "failed"
        lines.append(f"- Status: {refresh_status}")
        lines.append(f"- Validation report: {hfss_summary_verification.get('validation_report_path', '')}")
        lines.append(
            "- Coverage: "
            f"{hfss_summary_verification.get('check_count', 0)} check(s), "
            f"{len(hfss_summary_verification.get('errors', []) if isinstance(hfss_summary_verification.get('errors'), list) else [])} error(s)."
        )

    lines.extend(["", "## Recommended Next Implementation Steps"])
    for index, action in enumerate(next_actions[:8], start=1):
        if isinstance(action, Mapping):
            lines.append(f"{index}. {action.get('title')} ({action.get('phase')})")
            lines.append(f"   - Why: {action.get('why')}")
    if not next_actions:
        lines.append("1. Run validation fixtures and expand production examples.")

    lines.extend(["", "## Iteration Log"])
    for item in iterations:
        if isinstance(item, Mapping):
            recommended = item.get("recommended_next") if isinstance(item.get("recommended_next"), Mapping) else {}
            lines.append(
                f"- {item.get('timestamp')} pass {item.get('iteration')}: "
                f"{item.get('complete_phases')} complete, {item.get('partial_phases')} partial, "
                f"{item.get('planned_phases')} planned. Next: {recommended.get('title', 'none')}"
            )

    lines.extend(
        [
            "",
            "## Transparency Notes",
            "- This loop scans repository artifacts and writes explicit state; it does not silently rewrite unrelated files.",
            "- Every future session should read the latest `research/handoffs/design_iteration_handoff_*.md` file first.",
            "- Solver/material claims must stay backed by source files, local probes, or legal/open references.",
            "",
            "## Risks",
            "- SimIR, material store, and adapter contracts are still the main production blockers.",
            "- GPU acceleration in the browser depends on OS, browser, driver, and whether Windows assigns the app to NVIDIA/AMD high-performance graphics.",
            "- Vendor material imports must preserve license/provenance and should use supported APIs where possible.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the MetaClaw software design iteration loop.")
    parser.add_argument("--objective", default=DEFAULT_OBJECTIVE)
    parser.add_argument("--iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument(
        "--verify-hfss-summary",
        action="store_true",
        help="Refresh the no-rerun HFSS compact summary validation artifact before assessment.",
    )
    args = parser.parse_args()
    payload = run_design_iteration_loop(
        args.objective,
        max_iterations=args.iterations,
        verify_hfss_summary=args.verify_hfss_summary,
        log=print,
    )
    print(yaml_io.dumps(_compact_state(payload)), end="")
