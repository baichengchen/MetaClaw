from __future__ import annotations

import argparse
import copy
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from metaclaw_core.yaml_io import dumps as dump_yaml, read_yaml
from simulation.validation.report_storage import canonical_report_path, preferred_report_path, read_report, write_report
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters.base import AdapterLossSeverity
from adapters.hfss_adapter import HfssPyaedtAdapter
from validation import hfss_generated_runner_smoke as smoke
from validation.cross_solver import validate_adapter_artifacts
from validation.hfss_output_evidence import evidence_bundle_is_current, validate_generated_runner_outputs


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "src" / "agents" / "ir" / "fixtures"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "hfss_generated_runner_matrix"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_latest.yaml"
DEFAULT_SUMMARY_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_latest.yaml"
DEFAULT_SUMMARY_VALIDATION_REPORT_PATH = (
    REPO_ROOT / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_summary_validation_latest.yaml"
)
DEFAULT_LIVE_HISTORY_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_live_history.yaml"
DEFAULT_RETRY_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_generated_runner_matrix_retry_latest.yaml"
DEFAULT_RETRY_CASE_ID = "lumped_port_touchstone"
DEFAULT_TIMEOUT_SECONDS = 900
AUTO_LOSS_SCRIPT_CONTRACT_PREFIX = "auto_loss_script_contract:"
MATRIX_PORT_Y_MM = -4.0
MATRIX_PORT_X_WIDTH_MM = 0.8
MATRIX_GROUND_Z_MM = -0.02
MATRIX_PATCH_BOTTOM_Z_MM = 1.6025
MATRIX_PATCH_THICKNESS_MM = 0.035
MATRIX_PATCH_TOP_Z_MM = MATRIX_PATCH_BOTTOM_Z_MM + MATRIX_PATCH_THICKNESS_MM
MATRIX_PORT_HEIGHT_MM = MATRIX_PATCH_TOP_Z_MM - MATRIX_GROUND_Z_MM
MATRIX_PORT_CENTER_Z_MM = MATRIX_GROUND_Z_MM + MATRIX_PORT_HEIGHT_MM / 2.0
PATCH_MESH_POLICY_LOCAL_REFINEMENTS: List[Dict[str, Any]] = [
    {"target": "node_substrate", "max_cell_size": {"value": 0.8, "unit": "mm"}},
    {"target": "node_patch", "max_cell_size": {"value": 0.0175, "unit": "mm"}},
]
PATCH_MESH_POLICY_EXPECTED_REFINEMENTS: List[Dict[str, Any]] = [
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_substrate",
        "assignment_name": "substrate",
        "maximum_length_expr": "0.8mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_patch",
        "assignment_name": "patch",
        "maximum_length_expr": "0.0175mm",
    },
]
NEAR_FIELD_MESH_POLICY_LOCAL_REFINEMENTS: List[Dict[str, Any]] = [
    {"target": "node_box", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_bag", "max_cell_size": {"value": 0.025, "unit": "mm"}},
]
NEAR_FIELD_MESH_POLICY_EXPECTED_REFINEMENTS: List[Dict[str, Any]] = [
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box",
        "assignment_name": "cardboard_box",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag",
        "assignment_name": "plastic_bag",
        "maximum_length_expr": "0.025mm",
    },
]
LAYERED_PACKAGING_MESH_POLICY_LOCAL_REFINEMENTS: List[Dict[str, Any]] = [
    *copy.deepcopy(NEAR_FIELD_MESH_POLICY_LOCAL_REFINEMENTS),
    {"target": "node_apple", "max_cell_size": {"value": 15, "unit": "mm"}},
]
LAYERED_PACKAGING_MESH_POLICY_EXPECTED_REFINEMENTS: List[Dict[str, Any]] = [
    *copy.deepcopy(NEAR_FIELD_MESH_POLICY_EXPECTED_REFINEMENTS),
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_apple",
        "assignment_name": "apple",
        "maximum_length_expr": "15mm",
    },
]
BODY_MATERIAL_MESH_POLICY_LOCAL_REFINEMENTS: List[Dict[str, Any]] = [
    {"target": "node_body_torso", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_grid_glass", "max_cell_size": {"value": 8, "unit": "mm"}},
]
BODY_MATERIAL_MESH_POLICY_EXPECTED_REFINEMENTS: List[Dict[str, Any]] = [
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_body_torso",
        "assignment_name": "body_torso_phantom",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_grid_glass",
        "assignment_name": "glass_material_coupon",
        "maximum_length_expr": "8mm",
    },
]
DYNAMIC_BODY_PACKAGING_MESH_POLICY_LOCAL_REFINEMENTS: List[Dict[str, Any]] = [
    {"target": "node_body_arm", "max_cell_size": {"value": 18, "unit": "mm"}},
    {"target": "node_body_torso", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_box_front", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_box_back", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_box_left", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_box_right", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_box_bottom", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_box_top", "max_cell_size": {"value": 1, "unit": "mm"}},
    {"target": "node_bag_front", "max_cell_size": {"value": 0.1, "unit": "mm"}},
    {"target": "node_bag_back", "max_cell_size": {"value": 0.1, "unit": "mm"}},
    {"target": "node_bag_left", "max_cell_size": {"value": 0.1, "unit": "mm"}},
    {"target": "node_bag_right", "max_cell_size": {"value": 0.1, "unit": "mm"}},
    {"target": "node_bag_bottom", "max_cell_size": {"value": 0.1, "unit": "mm"}},
    {"target": "node_bag_top", "max_cell_size": {"value": 0.1, "unit": "mm"}},
]
DYNAMIC_BODY_PACKAGING_MESH_POLICY_EXPECTED_REFINEMENTS: List[Dict[str, Any]] = [
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_body_arm",
        "assignment_name": "arm_phantom_carrying_package",
        "maximum_length_expr": "18mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_body_torso",
        "assignment_name": "moving_torso_phantom",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box_front",
        "assignment_name": "cardboard_box_front_panel",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box_back",
        "assignment_name": "cardboard_box_back_panel",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box_left",
        "assignment_name": "cardboard_box_left_panel",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box_right",
        "assignment_name": "cardboard_box_right_panel",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box_bottom",
        "assignment_name": "cardboard_box_bottom_panel",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_box_top",
        "assignment_name": "cardboard_box_top_panel",
        "maximum_length_expr": "1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag_front",
        "assignment_name": "plastic_bag_front_film",
        "maximum_length_expr": "0.1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag_back",
        "assignment_name": "plastic_bag_back_film",
        "maximum_length_expr": "0.1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag_left",
        "assignment_name": "plastic_bag_left_film",
        "maximum_length_expr": "0.1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag_right",
        "assignment_name": "plastic_bag_right_film",
        "maximum_length_expr": "0.1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag_bottom",
        "assignment_name": "plastic_bag_bottom_film",
        "maximum_length_expr": "0.1mm",
    },
    {
        "kind": "mesh_length_refinement",
        "target_node": "node_bag_top",
        "assignment_name": "plastic_bag_top_film",
        "maximum_length_expr": "0.1mm",
    },
]
AUTO_LOWERING_SCRIPT_NEEDLES: Dict[str, List[str]] = {
    "hfss_floquet_auto_port_sheet": ["create_floquet_port_excitations", "hfss.create_floquet_port"],
    "hfss_periodic_auto_boundary_sheets": ["create_periodic_boundaries", "hfss.assign_lattice_pair"],
    "hfss_radiation_auto_boundary_sheet": [
        "create_targeted_radiation_boundaries",
        "hfss.assign_radiation_boundary_to_objects",
    ],
    "hfss_plane_wave_auto_excitation": ["create_plane_wave_excitations", "hfss.plane_wave"],
    "hfss_open_region_auto_boundary": ["create_open_region_boundaries", "hfss.create_open_region"],
    "hfss_lumped_port_auto_sheet": ["create_lumped_port_excitations", "hfss.lumped_port"],
    "hfss_wave_port_auto_sheet": ["create_wave_port_excitations", "hfss.wave_port"],
    "hfss_sparameter_touchstone_auto_export": [
        "export_sparameter_touchstone_outputs",
        "hfss.export_touchstone",
    ],
    "hfss_sparameter_csv_auto_export": [
        "export_sparameter_csv_outputs",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_far_field_csv_auto_export": [
        "export_far_field_csv_outputs",
        "hfss.insert_infinite_sphere",
        "hfss.post.reports_by_category.far_field",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_far_field_source_context_auto_export": [
        "export_far_field_csv_outputs",
        "source_context=source_context",
        "hfss.post.reports_by_category.far_field",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_far_field_source_group_auto_export": [
        "export_far_field_csv_outputs",
        "hfss.post.reports_by_category.far_field",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_far_field_source_group_create_auto_export": [
        "create_far_field_source_groups",
        "export_far_field_csv_outputs",
        "hfss.post.reports_by_category.far_field",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_far_field_source_group_weighted_auto_export": [
        "create_far_field_source_groups",
        "apply_hfss_source_group_weights",
        "hfss.edit_sources",
        "export_far_field_csv_outputs",
        "hfss.post.reports_by_category.far_field",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_far_field_terminal_source_weighted_auto_export": [
        "create_far_field_source_groups",
        "apply_hfss_source_group_weights",
        "hfss.edit_sources",
        "terminal_source_settings",
        "far_field_csv_report_type",
        "use_incident_voltage=spec",
        "export_far_field_csv_outputs",
        "hfss.post.reports_by_category.far_field",
        "hfss.post.export_report_to_csv",
    ],
    "hfss_near_field_volume_auto_export": [
        "export_near_field_volume_outputs",
        "hfss.post.export_field_file_on_grid",
    ],
    "hfss_mesh_length_auto_refinement": [
        "apply_length_mesh_refinements",
        "mesh_refinement_specs",
        "assign_length_mesh",
    ],
    "hfss_ordered_transform_auto_lowering": [
        "frame_transform_operations",
        "apply_transform_operations",
        "hfss.modeler.scale",
        "hfss.modeler.rotate",
        "hfss.modeler.move",
    ],
    "hfss_boolean_relation_auto_lowering": [
        "apply_boolean_relations",
        "hfss.modeler.unite",
        "hfss.modeler.subtract",
        "hfss.modeler.intersect",
    ],
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def run_hfss_generated_runner_matrix(
    *,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    live_history_path: Optional[Path] = None,
    case_ids: Optional[Sequence[str]] = None,
    allow_launch: bool = False,
    live_case_ids: Optional[Sequence[str]] = None,
    run_generated_preflight: bool = True,
    graphical: bool = False,
    version: Optional[str] = None,
    keep_project: bool = False,
    clean_output: bool = True,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    check_processes: bool = True,
    allow_existing_hfss: bool = False,
    allow_unavailable_license_feature: bool = False,
    allow_mesh_policy_warnings: bool = False,
    mesh_policy_review_note: str = "",
    summary_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run a no-launch/live-gated matrix over generated HFSS runner fixtures."""

    report_path = canonical_report_path(report_path) if report_path is not None else None
    summary_report_path = canonical_report_path(summary_report_path) if summary_report_path is not None else None
    live_history_path = canonical_report_path(live_history_path) if live_history_path is not None else None
    fixtures_dir = Path(fixtures_dir)
    output_dir = Path(output_dir).resolve()
    selected_case_ids = {str(item) for item in case_ids or []}
    cases = _matrix_cases(fixtures_dir)
    if selected_case_ids:
        cases = [case for case in cases if case["id"] in selected_case_ids]
    live_selection = {str(item) for item in live_case_ids or []}
    if allow_launch and not live_selection:
        live_selection = {case["id"] for case in cases}

    report: Dict[str, Any] = {
        "success": True,
        "status": "pending",
        "created_at": _now_iso(),
        "fixtures_dir": str(fixtures_dir),
        "output_dir": str(output_dir),
        "allow_launch": bool(allow_launch),
        "live_case_ids": sorted(live_selection),
        "run_generated_preflight": bool(run_generated_preflight),
        "graphical": bool(graphical),
        "version": version or "",
        "keep_project": bool(keep_project),
        "clean_output": bool(clean_output),
        "timeout_seconds": int(timeout_seconds),
        "check_processes": bool(check_processes),
        "allow_existing_hfss": bool(allow_existing_hfss),
        "allow_unavailable_license_feature": bool(allow_unavailable_license_feature),
        "allow_mesh_policy_warnings": bool(allow_mesh_policy_warnings),
        "mesh_policy_review_note_audit": smoke._review_note_report_metadata(mesh_policy_review_note),
        "case_count": 0,
        "live_case_count": 0,
        "failed_cases": [],
        "cases": [],
    }

    try:
        _backfill_live_history_from_existing_report(report_path, live_history_path)
        if clean_output and output_dir.exists():
            _safe_clean_output_dir(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        unknown_cases = selected_case_ids - {case["id"] for case in _matrix_cases(fixtures_dir)}
        if unknown_cases:
            report.update(
                {
                    "success": False,
                    "status": "invalid_case_selection",
                    "message": f"Unknown HFSS generated-runner matrix cases: {sorted(unknown_cases)}",
                }
            )
            return _finalize_report(report, report_path, live_history_path, summary_report_path)
        if not cases:
            report.update(
                {
                    "success": False,
                    "status": "no_cases_selected",
                    "message": "No HFSS generated-runner matrix cases were selected.",
                }
            )
            return _finalize_report(report, report_path, live_history_path, summary_report_path)

        for case in cases:
            case_output = output_dir / _safe_name(case["id"])
            case_report = _run_case(
                case,
                case_output,
                allow_launch=allow_launch and case["id"] in live_selection,
                run_generated_preflight=run_generated_preflight,
                graphical=graphical,
                version=version,
                keep_project=keep_project,
                timeout_seconds=timeout_seconds,
                check_processes=check_processes,
                allow_existing_hfss=allow_existing_hfss,
                allow_unavailable_license_feature=allow_unavailable_license_feature,
                allow_mesh_policy_warnings=allow_mesh_policy_warnings,
                mesh_policy_review_note=mesh_policy_review_note,
            )
            report["cases"].append(case_report)
            if not case_report.get("success"):
                report["failed_cases"].append(case_report["id"])

        report["case_count"] = len(report["cases"])
        report["live_case_count"] = sum(1 for case in report["cases"] if case.get("live_attempted"))
        if report["failed_cases"]:
            report.update(
                {
                    "success": False,
                    "status": "failed",
                    "message": "One or more HFSS generated-runner matrix cases failed.",
                }
            )
        else:
            skipped_status = "preflight_ready" if run_generated_preflight else "translated"
            report.update(
                {
                    "success": True,
                    "status": "completed" if report["live_case_count"] else skipped_status,
                    "message": (
                        "HFSS generated-runner matrix completed with selected live solves."
                        if report["live_case_count"]
                        else "HFSS generated-runner matrix translated and preflighted without launching AEDT."
                        if run_generated_preflight
                        else "HFSS generated-runner matrix translated without launching AEDT."
                    ),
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
    return _finalize_report(report, report_path, live_history_path, summary_report_path)


def run_hfss_generated_runner_matrix_license_gated_retry(
    *,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_RETRY_REPORT_PATH,
    live_history_path: Optional[Path] = None,
    case_id: str = DEFAULT_RETRY_CASE_ID,
    allow_launch: bool = False,
    preflight_only: bool = False,
    run_generated_preflight: bool = True,
    graphical: bool = False,
    version: Optional[str] = None,
    keep_project: bool = False,
    clean_output: bool = True,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    check_processes: bool = True,
    allow_existing_hfss: bool = False,
    allow_unavailable_license_feature: bool = False,
    allow_mesh_policy_warnings: bool = False,
    mesh_policy_review_note: str = "",
) -> Dict[str, Any]:
    """Retry one generated-runner matrix live case only when license readiness is green.

    With ``allow_launch=False`` this writes an honest readiness/deferred report
    after real translation, generated-runner ``--preflight``, process/mesh
    readiness, and no-launch AEDT license probing. With ``allow_launch=True`` it
    delegates to the normal live matrix execution only after the same gate is
    ready.
    """

    report_path = canonical_report_path(report_path)
    live_history_path = canonical_report_path(live_history_path) if live_history_path is not None else None
    output_dir = Path(output_dir).resolve()
    case_id = str(case_id or DEFAULT_RETRY_CASE_ID)
    report: Dict[str, Any] = {
        "success": True,
        "status": "started",
        "created_at": _now_iso(),
        "tool": "hfss_generated_runner_matrix_license_gated_retry",
        "case_id": case_id,
        "allow_launch": bool(allow_launch),
        "preflight_only": bool(preflight_only),
        "ready": False,
        "live_attempted": False,
        "live_success": False,
        "execution": {"attempted": False},
        "output_dir": str(output_dir),
        "live_history_path": str(live_history_path) if live_history_path is not None else "",
        "license_gate": {"checked": False},
        "retry_decision": {},
    }

    try:
        preflight_matrix = run_hfss_generated_runner_matrix(
            fixtures_dir=fixtures_dir,
            output_dir=output_dir,
            report_path=None,
            live_history_path=None,
            case_ids=[case_id],
            allow_launch=False,
            live_case_ids=[],
            run_generated_preflight=run_generated_preflight,
            graphical=graphical,
            version=version,
            keep_project=keep_project,
            clean_output=clean_output,
            timeout_seconds=timeout_seconds,
            check_processes=check_processes,
            allow_existing_hfss=allow_existing_hfss,
            allow_unavailable_license_feature=allow_unavailable_license_feature,
            allow_mesh_policy_warnings=allow_mesh_policy_warnings,
            mesh_policy_review_note=mesh_policy_review_note,
            summary_report_path=None,
        )
        report["matrix_preflight"] = smoke._json_safe(preflight_matrix)
        case_report = _first_matrix_case(preflight_matrix)
        report["case_preflight"] = smoke._json_safe(case_report)
        readiness = (
            case_report.get("live_launch_readiness")
            if isinstance(case_report.get("live_launch_readiness"), Mapping)
            else {}
        )
        ready_for_probe = (
            bool(preflight_matrix.get("success"))
            and case_report.get("status") == "preflight_ready"
            and bool(readiness.get("ready"))
        )

        if ready_for_probe:
            live_preflight = smoke._live_run_preflight(
                version=version,
                output_dir=Path(str(case_report.get("output_dir") or output_dir)),
                project_path=Path(str(case_report.get("project_path") or (output_dir / f"{case_id}.aedt"))),
                report_path=None,
            )
        else:
            live_preflight = {
                "success": False,
                "checks": [],
                "warnings": [],
                "errors": [
                    {
                        "reason": _matrix_preflight_block_reason(preflight_matrix, case_report, readiness),
                        "message": "Generated-runner matrix case is not ready for license probing.",
                    }
                ],
                "diagnostics": {},
            }
        report["live_preflight"] = smoke._json_safe(live_preflight)
        retry_gate = _matrix_retry_license_gate(
            live_preflight,
            allow_unavailable_license_feature=allow_unavailable_license_feature,
        )
        report["license_gate"] = retry_gate
        report["ready"] = bool(ready_for_probe and retry_gate.get("ready"))
        report["retry_decision"] = _matrix_retry_decision(
            report,
            matrix_report=preflight_matrix,
            case_report=case_report,
            retry_gate=retry_gate,
        )

        if retry_gate.get("reason") == "license_feature_unavailable":
            report.update(
                {
                    "success": True,
                    "status": "deferred_license_unavailable",
                    "reason": "license_feature_unavailable",
                    "message": (
                        "Generated-runner matrix live retry was deferred because the real no-launch "
                        "PyAEDT probe reported zero available electronics_desktop features."
                    ),
                }
            )
            return _write_retry_report(report, report_path)
        if not report["ready"]:
            report.update(
                {
                    "success": False,
                    "status": "retry_preflight_not_ready",
                    "reason": str(retry_gate.get("reason") or _matrix_preflight_block_reason(preflight_matrix, case_report, readiness)),
                    "message": str(retry_gate.get("message") or case_report.get("message") or "Generated-runner matrix retry is not ready."),
                }
            )
            return _write_retry_report(report, report_path)
        if not allow_launch or preflight_only:
            report.update(
                {
                    "success": True,
                    "status": "ready_for_live_retry",
                    "message": "Generated-runner matrix no-launch checks are ready for a supervised --allow-launch retry.",
                }
            )
            return _write_retry_report(report, report_path)

        live_matrix = run_hfss_generated_runner_matrix(
            fixtures_dir=fixtures_dir,
            output_dir=output_dir,
            report_path=None,
            live_history_path=live_history_path,
            case_ids=[case_id],
            allow_launch=True,
            live_case_ids=[case_id],
            run_generated_preflight=run_generated_preflight,
            graphical=graphical,
            version=version,
            keep_project=keep_project,
            clean_output=clean_output,
            timeout_seconds=timeout_seconds,
            check_processes=check_processes,
            allow_existing_hfss=allow_existing_hfss,
            allow_unavailable_license_feature=allow_unavailable_license_feature,
            allow_mesh_policy_warnings=allow_mesh_policy_warnings,
            mesh_policy_review_note=mesh_policy_review_note,
            summary_report_path=None,
        )
        report["live_matrix"] = smoke._json_safe(live_matrix)
        live_case = _first_matrix_case(live_matrix)
        execution = live_case.get("execution") if isinstance(live_case.get("execution"), Mapping) else {}
        report["execution"] = {"attempted": bool(execution.get("attempted"))}
        report["live_attempted"] = bool(execution.get("attempted"))
        report["live_success"] = _matrix_case_live_succeeded(live_case)
        report["retry_decision"] = _matrix_retry_decision(
            report,
            matrix_report=live_matrix,
            case_report=live_case,
            retry_gate=retry_gate,
        )
        if report["live_success"]:
            report.update(
                {
                    "success": True,
                    "status": "live_retry_completed",
                    "message": "Generated-runner matrix live retry solved, exported results, and completed cleanup.",
                }
            )
        else:
            report.update(
                {
                    "success": False,
                    "status": "live_retry_failed",
                    "reason": str(live_case.get("reason") or live_matrix.get("status") or "live_retry_failed"),
                    "message": str(live_case.get("message") or live_matrix.get("message") or "Generated-runner matrix live retry did not complete successfully."),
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
    return _write_retry_report(report, report_path)


def _write_retry_report(report: Dict[str, Any], report_path: Optional[Path]) -> Dict[str, Any]:
    report["finished_at"] = _now_iso()
    sanitized = smoke._sanitize_report_for_persistence(smoke._json_safe(report))
    report.clear()
    report.update(sanitized)
    if report_path is not None:
        path = canonical_report_path(report_path)
        report["report_path"] = str(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_report(path, report)
    return report


def _first_matrix_case(report: Mapping[str, Any]) -> Dict[str, Any]:
    cases = report.get("cases") if isinstance(report.get("cases"), list) else []
    for case in cases:
        if isinstance(case, Mapping):
            return dict(case)
    return {}


def _matrix_preflight_block_reason(
    matrix_report: Mapping[str, Any],
    case_report: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> str:
    blockers = readiness.get("blockers") if isinstance(readiness.get("blockers"), list) else []
    for blocker in blockers:
        if isinstance(blocker, Mapping) and blocker.get("reason"):
            return str(blocker.get("reason"))
    return str(case_report.get("reason") or matrix_report.get("status") or "retry_preflight_not_ready")


def _matrix_retry_license_gate(
    live_preflight: Mapping[str, Any],
    *,
    allow_unavailable_license_feature: bool,
) -> Dict[str, Any]:
    gate = _matrix_live_license_feature_gate(
        live_preflight,
        allow_unavailable_license_feature=allow_unavailable_license_feature,
    )
    gate["ready"] = bool(gate.get("ready"))
    return gate


def _matrix_live_license_feature_gate(
    live_preflight: Mapping[str, Any],
    *,
    allow_unavailable_license_feature: bool,
) -> Dict[str, Any]:
    gate: Dict[str, Any] = {
        "checked": False,
        "ready": False,
        "blocked": False,
        "allow_unavailable_license_feature": bool(allow_unavailable_license_feature),
        "feature": "electronics_desktop",
        "message": "License feature availability was not conclusively checked.",
    }
    diagnostics = live_preflight.get("diagnostics") if isinstance(live_preflight.get("diagnostics"), Mapping) else {}
    probe = diagnostics.get("license_feature_probe") if isinstance(diagnostics.get("license_feature_probe"), Mapping) else {}
    if not probe:
        gate.update(
            {
                "blocked": not allow_unavailable_license_feature,
                "reason": "license_feature_not_checked",
                "message": "No electronics_desktop license feature probe was found in live preflight diagnostics.",
            }
        )
        return gate

    gate["checked"] = True
    gate["probe"] = smoke._json_safe(probe)
    gate["completed"] = bool(probe.get("completed"))
    available_count = _optional_int(probe.get("available_count"))
    if available_count is not None:
        gate["available_count"] = available_count
    if not probe.get("completed"):
        gate.update(
            {
                "blocked": not allow_unavailable_license_feature,
                "reason": str(probe.get("reason") or "license_feature_probe_inconclusive"),
                "message": "License feature probe did not complete; live launch is blocked by default.",
            }
        )
        return gate
    if available_count is None:
        gate.update(
            {
                "blocked": not allow_unavailable_license_feature,
                "reason": "license_feature_count_unknown",
                "message": "License feature probe completed but did not return a numeric availability count.",
            }
        )
        return gate
    if available_count <= 0:
        gate.update(
            {
                "blocked": not allow_unavailable_license_feature,
                "reason": "license_feature_unavailable",
                "message": (
                    "No electronics_desktop license features are reported as available."
                    if not allow_unavailable_license_feature
                    else "No electronics_desktop license features are reported, but the explicit override allows live launch."
                ),
            }
        )
        return gate
    gate.update(
        {
            "ready": True,
            "message": f"PyAEDT reported {available_count} available electronics_desktop license feature(s).",
        }
    )
    return gate


def _matrix_retry_decision(
    report: Mapping[str, Any],
    *,
    matrix_report: Mapping[str, Any],
    case_report: Mapping[str, Any],
    retry_gate: Mapping[str, Any],
) -> Dict[str, Any]:
    live_requested = bool(report.get("allow_launch")) and not bool(report.get("preflight_only"))
    live_attempted = bool(report.get("live_attempted"))
    license_ready = bool(retry_gate.get("ready"))
    available_count = _optional_int(retry_gate.get("available_count"))
    decision: Dict[str, Any] = {
        "schema_version": 1,
        "decided_at": _now_iso(),
        "case_id": str(report.get("case_id") or case_report.get("id") or ""),
        "live_requested": live_requested,
        "live_attempted": live_attempted,
        "live_success": bool(report.get("live_success")),
        "preflight_only": bool(report.get("preflight_only")),
        "matrix_status": str(matrix_report.get("status") or ""),
        "case_status": str(case_report.get("status") or ""),
        "license_checked": bool(retry_gate.get("checked")),
        "license_ready": license_ready,
        "license_available_count": available_count,
        "license_reason": str(retry_gate.get("reason") or ""),
        "license_message": str(retry_gate.get("message") or ""),
        "execution_attempted": bool(
            case_report.get("execution", {}).get("attempted")
            if isinstance(case_report.get("execution"), Mapping)
            else False
        ),
    }
    if bool(report.get("live_success")):
        decision["decision"] = "live_completed"
    elif live_requested and not live_attempted and retry_gate.get("reason") == "license_feature_unavailable":
        decision["decision"] = "defer_before_launch"
        decision["reason"] = "license_feature_unavailable"
    elif live_requested and live_attempted:
        decision["decision"] = "live_attempted"
        decision["reason"] = str(case_report.get("reason") or matrix_report.get("status") or "")
    elif license_ready:
        decision["decision"] = "ready_for_supervised_launch"
    else:
        decision["decision"] = "not_ready_for_supervised_launch"
        decision["reason"] = str(retry_gate.get("reason") or matrix_report.get("status") or "retry_preflight_not_ready")
    return decision


def _matrix_case_live_succeeded(case: Mapping[str, Any]) -> bool:
    execution = case.get("execution") if isinstance(case.get("execution"), Mapping) else {}
    export_check = case.get("export_check") if isinstance(case.get("export_check"), Mapping) else {}
    cleanup = case.get("cleanup") if isinstance(case.get("cleanup"), Mapping) else {}
    return (
        case.get("status") == "completed"
        and bool(case.get("success"))
        and bool(execution.get("attempted"))
        and execution.get("returncode") == 0
        and bool(export_check.get("success"))
        and not cleanup.get("cleanup_errors")
        and not cleanup.get("processes_remaining_after_cleanup")
        and not cleanup.get("project_stem_leftovers")
        and not cleanup.get("remaining_project_artifacts")
    )


def _run_case(
    case: Mapping[str, Any],
    output_dir: Path,
    *,
    allow_launch: bool,
    run_generated_preflight: bool,
    graphical: bool,
    version: Optional[str],
    keep_project: bool,
    timeout_seconds: int,
    check_processes: bool,
    allow_existing_hfss: bool,
    allow_unavailable_license_feature: bool,
    allow_mesh_policy_warnings: bool,
    mesh_policy_review_note: str,
) -> Dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    project_path = smoke._project_path(output_dir, f"{case['id']}.aedt")
    case_report: Dict[str, Any] = {
        "id": case["id"],
        "description": case.get("description", ""),
        "output_dir": str(output_dir),
        "project_path": str(project_path),
        "success": True,
        "status": "pending",
        "translation": {},
        "artifact_checks": [],
        "checks": [],
        "generated_runner_preflight": {"attempted": False},
        "live_launch_readiness": {"checked": False},
        "mesh_policy_launch_gate": {"checked": False},
        "fixture_validation": {"checked": False},
        "live_preflight": {},
        "live_license_feature_gate": {"checked": False},
        "execution": {"attempted": False},
        "export_check": {"attempted": False},
        "cleanup": smoke._empty_cleanup_report(),
        "live_attempted": False,
    }

    adapter = HfssPyaedtAdapter()
    simir = copy.deepcopy(case["simir"])
    fixture_case = dict(case)
    fixture_case["simir"] = simir
    case_report["fixture_validation"] = _fixture_validation_for_case(fixture_case)
    fixture_checks = _fixture_validation_checks(case_report["fixture_validation"])
    translation = adapter.translate(simir, output_dir)
    manifest_path = output_dir / "hfss_manifest.yaml"
    script_path = output_dir / "run_hfss.py"
    simir_path = output_dir / "simir_input.yaml"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    case_report["translation"] = {
        "adapter_id": translation.adapter_id,
        "success": bool(translation.success),
        "losses": [loss.to_dict() for loss in translation.losses],
        "artifacts": [artifact.to_dict() for artifact in translation.artifacts],
    }
    case_report["artifact_checks"] = validate_adapter_artifacts(
        translation.artifacts,
        adapter_id="hfss_pyaedt",
        load_sionna_scene=False,
    )
    case_report["manifest_path"] = str(manifest_path)
    case_report["checks"] = _generation_checks(case, translation, manifest, script_path, case_report["artifact_checks"])
    case_report["checks"].extend(fixture_checks)
    case_report["auto_loss_script_contract_summary"] = _auto_loss_script_contract_summary(case_report["checks"])
    runner_command = smoke._runner_command(
        script_path,
        simir_path,
        project_path,
        graphical=graphical,
        version=version,
        allow_mesh_policy_warnings=allow_mesh_policy_warnings,
        mesh_policy_review_note=mesh_policy_review_note,
    )
    case_report["runner_command"] = smoke._redacted_runner_command(runner_command)

    expected_translation_error_codes = [str(code) for code in case.get("expected_translation_error_codes", [])]
    if expected_translation_error_codes:
        case_report["checks"] = _translation_block_checks(case, translation)
        case_report["checks"].extend(fixture_checks)
        case_report["auto_loss_script_contract_summary"] = _auto_loss_script_contract_summary(case_report["checks"])
        case_report["manifest_path"] = ""
        case_report["runner_command"] = []
        if not translation.success and _checks_pass(case_report["checks"]):
            case_report.update(
                {
                    "success": True,
                    "status": "translation_blocked_expected",
                    "message": "HFSS adapter blocked a known unsupported case before generating or launching AEDT artifacts.",
                }
            )
        else:
            case_report.update(
                {
                    "success": False,
                    "status": "translation_block_expectation_failed",
                    "message": "HFSS adapter did not report the expected pre-generation translation block.",
                }
            )
        return case_report

    if not translation.success or not _checks_pass(case_report["checks"]):
        case_report.update(
            {
                "success": False,
                "status": "generation_failed",
                "message": "Generated HFSS runner matrix case failed translation or artifact checks.",
            }
        )
        return case_report

    if run_generated_preflight or allow_launch:
        preflight = smoke._execute_generated_runner_preflight(
            smoke._runner_preflight_command(runner_command),
            output_dir,
            timeout_seconds=min(max(1, int(timeout_seconds)), 300),
        )
        case_report["generated_runner_preflight"] = preflight
        if not preflight.get("success"):
            case_report.update(
                {
                    "success": False,
                    "status": "generated_runner_preflight_failed",
                    "message": "Generated HFSS runner --preflight failed before any AEDT launch.",
                }
            )
            return case_report
        expected_solution_type = case.get("expected_preflight_solution_type")
        if expected_solution_type:
            runner_solution_type = (
                preflight.get("runner_report", {}).get("solution_type")
                if isinstance(preflight.get("runner_report"), Mapping)
                else None
            )
            check = {
                "name": "generated_preflight_solution_type",
                "success": runner_solution_type == expected_solution_type,
                "expected": expected_solution_type,
                "actual": runner_solution_type,
                "message": f"Generated preflight should resolve HFSS solution type {expected_solution_type}.",
            }
            case_report["checks"].append(check)
            if not check["success"]:
                case_report.update(
                    {
                        "success": False,
                        "status": "generated_runner_preflight_failed",
                        "message": "Generated HFSS runner --preflight resolved an unexpected solution type.",
                    }
                )
                return case_report

    readiness = smoke._live_launch_readiness_report(
        check_processes=check_processes,
        allow_existing_hfss=allow_existing_hfss,
        manifest=manifest,
        allow_mesh_policy_warnings=allow_mesh_policy_warnings,
        mesh_policy_review_note=mesh_policy_review_note,
    )
    case_report["live_launch_readiness"] = readiness
    case_report["mesh_policy_launch_gate"] = readiness.get("mesh_policy_gate", {"checked": False})
    if readiness.get("checked"):
        case_report["cleanup"]["processes_before"] = readiness.get("processes", [])

    if not allow_launch:
        case_report.update(
            {
                "success": True,
                "status": "preflight_ready" if run_generated_preflight else "translated",
                "message": "Generated runner case is ready for opt-in live launch.",
            }
        )
        return case_report

    case_report["live_attempted"] = True
    mesh_policy_gate = smoke._mesh_policy_launch_gate(
        manifest,
        allow_mesh_policy_warnings=allow_mesh_policy_warnings,
        mesh_policy_review_note=mesh_policy_review_note,
    )
    case_report["mesh_policy_launch_gate"] = mesh_policy_gate
    if not mesh_policy_gate.get("ready", True):
        blockers = list(mesh_policy_gate.get("blockers", []))
        case_report.update(
            {
                "success": False,
                "status": "live_preflight_blocked",
                "reason": blockers[0]["reason"] if blockers else "hfss_mesh_policy_recommendations",
                "message": "Generated runner matrix live case was not started because mesh-policy recommendations require review.",
                "preflight_errors": blockers,
            }
        )
        return case_report
    try:
        before_processes = smoke._hfss_processes() if check_processes else []
        case_report["cleanup"]["processes_before"] = before_processes
        process_probe_errors = smoke._process_probe_errors(before_processes)
        if check_processes and process_probe_errors:
            case_report.update(
                {
                    "success": False,
                    "status": "live_preflight_failed",
                    "message": "HFSS/AEDT process inspection failed before live launch.",
                    "preflight_errors": process_probe_errors,
                }
            )
            return case_report
        if check_processes and before_processes and not allow_existing_hfss:
            case_report.update(
                {
                    "success": False,
                    "status": "live_preflight_blocked",
                    "reason": "existing_hfss_processes",
                    "message": "Existing HFSS/AEDT processes were detected before live launch.",
                }
            )
            return case_report

        live_preflight = smoke._live_run_preflight(
            version=version,
            output_dir=output_dir,
            project_path=project_path,
            report_path=None,
        )
        case_report["live_preflight"] = live_preflight
        if not live_preflight.get("success"):
            case_report.update(
                {
                    "success": False,
                    "status": "live_preflight_failed",
                    "message": "Generated HFSS runner live preflight failed before AEDT launch.",
                    "preflight_errors": live_preflight.get("errors", []),
                }
            )
            return case_report
        license_gate = _matrix_live_license_feature_gate(
            live_preflight,
            allow_unavailable_license_feature=allow_unavailable_license_feature,
        )
        case_report["live_license_feature_gate"] = license_gate
        if license_gate.get("blocked"):
            case_report["live_attempted"] = False
            case_report.update(
                {
                    "success": False,
                    "status": "live_preflight_blocked",
                    "reason": str(license_gate.get("reason") or "license_feature_unavailable"),
                    "message": str(license_gate.get("message") or "Generated runner matrix live case was not started by the license gate."),
                    "preflight_errors": [license_gate],
                }
            )
            return case_report

        case_report["cleanup"]["prelaunch_removed_artifacts"] = (
            [] if keep_project else smoke._safe_remove_project_artifacts(project_path, output_dir)
        )
        case_report["execution"]["attempted"] = True
        execution = smoke._execute_generated_runner(runner_command, output_dir, timeout_seconds)
        execution["attempted"] = True
        case_report["execution"] = execution
        if execution.get("status") == "timeout":
            case_report.update({"success": False, "status": "runner_timeout", "message": execution.get("message", "")})
            return case_report
        if execution.get("returncode") != 0:
            case_report.update({"success": False, "status": "runner_failed", "message": execution.get("message", "")})
            return case_report

        export_check = _validate_live_output_manifest(
            case,
            output_dir / "hfss_results" / "hfss_output_manifest.yaml",
            simir=simir,
            execution=execution,
            runner_command=runner_command,
            output_dir=output_dir,
        )
        case_report["export_check"] = export_check
        if not export_check.get("success"):
            case_report.update(
                {
                    "success": False,
                    "status": "export_validation_failed",
                    "message": export_check.get("message", "HFSS runner did not produce expected exports."),
                }
            )
            return case_report
        case_report.update(
            {
                "success": True,
                "status": "completed",
                "message": "Generated HFSS runner case solved, exported, and passed live validation.",
            }
        )
        return case_report
    finally:
        smoke._finish_live_cleanup(
            case_report,
            project_path,
            output_dir,
            keep_project=keep_project,
            check_processes=check_processes,
        )


def _matrix_cases(fixtures_dir: Path) -> List[Dict[str, Any]]:
    patch = _read_json(Path(fixtures_dir) / "object_patch.simir.json")
    fruit = _read_json(Path(fixtures_dir) / "multi_object_packaged_fruit.simir.json")
    body_grid = _read_json(Path(fixtures_dir) / "body_material_grid.simir.json")
    dynamic_package = _read_json(Path(fixtures_dir) / "dynamic_body_packaged_fruit.simir.json")
    return [
        _weighted_source_group_case(patch),
        _mixed_source_group_case(patch),
        _terminal_sheet_source_group_case(patch),
        _terminal_lumped_source_group_case(patch),
        _lumped_port_touchstone_case(patch),
        _wave_port_touchstone_case(patch),
        _near_field_explicit_grid_case(fruit),
        _layered_packaging_material_grid_case(fruit),
        _body_material_grid_mesh_refinement_case(body_grid),
        _dynamic_body_packaging_mesh_refinement_case(dynamic_package),
    ]


def _apply_patch_mesh_policy_refinements(study: Dict[str, Any]) -> None:
    mesh = study.get("mesh") if isinstance(study.get("mesh"), Mapping) else {}
    updated_mesh = dict(mesh)
    existing_refinements = (
        updated_mesh.get("local_refinements") if isinstance(updated_mesh.get("local_refinements"), list) else []
    )
    replacement_targets = {item["target"] for item in PATCH_MESH_POLICY_LOCAL_REFINEMENTS}
    preserved_refinements = [
        copy.deepcopy(item)
        for item in existing_refinements
        if isinstance(item, Mapping) and item.get("target") not in replacement_targets
    ]
    updated_mesh["local_refinements"] = [
        *preserved_refinements,
        *copy.deepcopy(PATCH_MESH_POLICY_LOCAL_REFINEMENTS),
    ]
    study["mesh"] = updated_mesh


def _weighted_source_group_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_matrix_weighted_source_group"
    study = simir["studies"][0]
    _apply_patch_mesh_policy_refinements(study)
    far_field = simir["studies"][0]["outputs"][1]
    _set_weighted_source_group(far_field, "MetaClaw_Matrix_Weighted_Group", "MetaClaw_Matrix_Weighted_Gain")
    return {
        "id": "weighted_floquet_source_group",
        "description": "Floquet source group with generated source-group creation and Edit Sources weighting.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_far_field_source_group_weighted_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_far_field_output_manual_review",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [
            {"kind": "sparameter_touchstone"},
            {
                "kind": "far_field_csv",
                "report_name": "MetaClaw_Matrix_Weighted_Gain",
                "source_group": "MetaClaw_Matrix_Weighted_Group",
                "create_source_group": True,
            },
        ],
        "expected_mesh_refinements": copy.deepcopy(PATCH_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_far_field_source_groups",
            "apply_hfss_source_group_weights",
            "hfss.edit_sources",
            "export_sparameter_touchstone_outputs",
            "hfss.export_touchstone",
            "export_far_field_csv_outputs",
            "hfss.insert_infinite_sphere",
            "hfss.post.reports_by_category.far_field",
            "hfss.post.export_report_to_csv",
            "apply_length_mesh_refinements",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": ["MetaClaw_Matrix_Weighted_Gain.csv"],
    }


def _mixed_source_group_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_matrix_mixed_source_groups"
    study = simir["studies"][0]
    _apply_patch_mesh_policy_refinements(study)
    outputs = study["outputs"]
    mode_output = outputs[1]
    mode_output["target"] = "gain_mode_1"
    mode_output["properties"]["report_name"] = "MetaClaw_Matrix_Mode1_Gain"
    mode_output["properties"]["source_context"] = "excitation_floquet_top:1"
    group_output = copy.deepcopy(mode_output)
    group_output["target"] = "gain_weighted_group"
    group_output["properties"].pop("source_context", None)
    _set_weighted_source_group(group_output, "MetaClaw_Matrix_Mixed_Group", "MetaClaw_Matrix_Mixed_Group_Gain")
    outputs.append(group_output)
    return {
        "id": "mixed_source_group_reports",
        "description": "One study emits both source-context and generated weighted source-group far-field reports.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_far_field_source_context_auto_export",
            "hfss_far_field_source_group_weighted_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_far_field_output_manual_review",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [
            {"kind": "far_field_csv", "report_name": "MetaClaw_Matrix_Mode1_Gain", "source_context": "excitation_floquet_top:1"},
            {
                "kind": "far_field_csv",
                "report_name": "MetaClaw_Matrix_Mixed_Group_Gain",
                "source_group": "MetaClaw_Matrix_Mixed_Group",
                "create_source_group": True,
            },
        ],
        "expected_mesh_refinements": copy.deepcopy(PATCH_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "source_context=source_context",
            "create_far_field_source_groups",
            "apply_hfss_source_group_weights",
            "export_far_field_csv_outputs",
            "hfss.insert_infinite_sphere",
            "hfss.post.reports_by_category.far_field",
            "hfss.post.export_report_to_csv",
            "apply_length_mesh_refinements",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": ["MetaClaw_Matrix_Mode1_Gain.csv", "MetaClaw_Matrix_Mixed_Group_Gain.csv"],
    }


def _terminal_lumped_source_group_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _lumped_port_simir(base)
    simir["metadata"]["id"] = "fixture_matrix_terminal_lumped_source_group"
    simir["boundaries"] = [
        {
            "id": "boundary_terminal_open_region",
            "kind": "radiation",
            "target": "domain",
            "properties": {"all_sides": True},
        }
    ]
    simir["studies"][0]["solver_hints"] = {"hfss_solution_type": "terminal"}
    far_field = simir["studies"][0]["outputs"][1]
    far_field["properties"]["report_name"] = "MetaClaw_Matrix_Terminal_Lumped_Gain"
    far_field["properties"]["source_group"] = {
        "name": "MetaClaw_Matrix_Terminal_Lumped_Group",
        "sources": [
            {
                "source": "excitation_lumped_feed",
                "mode": 1,
                "magnitude": "1W",
                "phase": "0deg",
                "terminated": False,
            }
        ],
    }
    return {
        "id": "terminal_lumped_source_group",
        "description": "Terminal HFSS study with a solid-conductor lumped port that must be blocked before live launch.",
        "simir": simir,
        "expected_translation_error_codes": ["hfss_terminal_lumped_port_solid_conductors_unsupported"],
        "forbidden_loss_codes": ["hfss_lumped_port_auto_sheet"],
    }


def _terminal_sheet_source_group_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _terminal_sheet_lumped_port_simir(base)
    simir["metadata"]["id"] = "fixture_matrix_terminal_sheet_source_group"
    simir["boundaries"] = [
        {
            "id": "boundary_terminal_sheet_open_region",
            "kind": "radiation",
            "target": "domain",
            "properties": {"all_sides": True},
        }
    ]
    study = simir["studies"][0]
    study["solver_hints"] = {"hfss_solution_type": "terminal"}
    _apply_patch_mesh_policy_refinements(study)
    far_field = study["outputs"][1]
    far_field["properties"]["report_name"] = "MetaClaw_Matrix_Terminal_Sheet_Gain"
    far_field["properties"]["source_group"] = {
        "name": "MetaClaw_Matrix_Terminal_Sheet_Group",
        "sources": [
            {
                "source": "excitation_lumped_feed",
                "mode": 1,
                "magnitude": "1W",
                "phase": "0deg",
                "terminated": False,
            }
        ],
    }
    return {
        "id": "terminal_sheet_source_group",
        "description": "Terminal HFSS study with sheet signal/reference conductors and terminal Edit Sources weighting.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_lumped_port_auto_sheet",
            "hfss_far_field_terminal_source_weighted_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_terminal_lumped_port_solid_conductors_unsupported",
            "hfss_excitation_manual_review",
            "hfss_far_field_output_manual_review",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [
            {"kind": "sparameter_touchstone"},
            {
                "kind": "far_field_csv",
                "report_name": "MetaClaw_Matrix_Terminal_Sheet_Gain",
                "source_group": "MetaClaw_Matrix_Terminal_Sheet_Group",
                "terminal_source_settings": True,
                "hfss_solution_type": "Terminal",
            },
        ],
        "expected_mesh_refinements": copy.deepcopy(PATCH_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "solution_type=solution_type",
            "apply_hfss_source_group_weights",
            "hfss.edit_sources",
            "terminal_source_settings",
            "far_field_csv_report_type",
            "use_incident_voltage=spec",
            "export_sparameter_touchstone_outputs",
            "export_far_field_csv_outputs",
            "apply_length_mesh_refinements",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Terminal",
        "live_export_patterns": ["MetaClaw_Matrix_Terminal_Sheet_Gain.csv"],
    }


def _lumped_port_touchstone_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _lumped_port_simir(base)
    simir["metadata"]["id"] = "fixture_matrix_lumped_port_touchstone"
    _apply_patch_mesh_policy_refinements(simir["studies"][0])
    return {
        "id": "lumped_port_touchstone",
        "description": "Explicit planar lumped port with Touchstone and far-field exports.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_lumped_port_auto_sheet",
            "hfss_sparameter_touchstone_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_excitation_manual_review",
            "hfss_touchstone_output_manual_review",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [{"kind": "sparameter_touchstone"}, {"kind": "far_field_csv"}],
        "expected_mesh_refinements": copy.deepcopy(PATCH_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_lumped_port_excitations",
            "hfss.lumped_port",
            "export_sparameter_touchstone_outputs",
            "hfss.export_touchstone",
            "export_far_field_csv_outputs",
            "hfss.insert_infinite_sphere",
            "hfss.post.reports_by_category.far_field",
            "hfss.post.export_report_to_csv",
            "apply_length_mesh_refinements",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": ["study_patch_frequency_S11"],
    }


def _wave_port_touchstone_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _wave_port_simir(base)
    simir["metadata"]["id"] = "fixture_matrix_wave_port_touchstone"
    _apply_patch_mesh_policy_refinements(simir["studies"][0])
    return {
        "id": "wave_port_touchstone",
        "description": "Explicit planar wave port with Touchstone and far-field exports.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_wave_port_auto_sheet",
            "hfss_sparameter_touchstone_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_excitation_manual_review",
            "hfss_touchstone_output_manual_review",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [{"kind": "sparameter_touchstone"}, {"kind": "far_field_csv"}],
        "expected_mesh_refinements": copy.deepcopy(PATCH_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_wave_port_excitations",
            "hfss.wave_port",
            "export_sparameter_touchstone_outputs",
            "hfss.export_touchstone",
            "export_far_field_csv_outputs",
            "hfss.insert_infinite_sphere",
            "hfss.post.reports_by_category.far_field",
            "hfss.post.export_report_to_csv",
            "apply_length_mesh_refinements",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": ["study_patch_frequency_S11"],
    }


def _near_field_explicit_grid_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_matrix_near_field_explicit_grid"
    study = simir["studies"][0]
    study["mesh"] = {
        "resolution": "adaptive",
        "local_refinements": copy.deepcopy(NEAR_FIELD_MESH_POLICY_LOCAL_REFINEMENTS),
    }
    near_field = copy.deepcopy(study["outputs"][1])
    near_field["properties"] = {
        "quantity": "Mag_E",
        "grid_samples": [7, 5, 3],
        "padding": {"value": 0, "unit": "mm"},
    }
    study["outputs"] = [near_field]
    return {
        "id": "near_field_explicit_grid",
        "description": "Packaged-object near-field volume export with explicit Cartesian grid samples.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_plane_wave_auto_excitation",
            "hfss_open_region_auto_boundary",
            "hfss_near_field_volume_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_volume_output_manual_review",
            "hfss_near_field_volume_grid_inferred",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [{"kind": "near_field_volume", "grid_samples": [7, 5, 3]}],
        "expected_mesh_refinements": copy.deepcopy(NEAR_FIELD_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_open_region_boundaries",
            "hfss.create_open_region",
            "create_plane_wave_excitations",
            "hfss.plane_wave",
            "apply_length_mesh_refinements",
            "mesh_refinement_specs",
            "assign_length_mesh",
            "export_near_field_volume_outputs",
            "post.export_field_file_on_grid",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": [".fld"],
    }


def _layered_packaging_material_grid_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_matrix_layered_packaging_material_grid"
    study = simir["studies"][0]
    study["mesh"] = {
        "resolution": "adaptive",
        "local_refinements": copy.deepcopy(LAYERED_PACKAGING_MESH_POLICY_LOCAL_REFINEMENTS),
    }
    study["solver_hints"] = {
        **(study.get("solver_hints") if isinstance(study.get("solver_hints"), Mapping) else {}),
        "license_safe_mode": "translate_only",
        "objective": "layered_packaging_material_grid_rf_sensing",
    }
    near_field = copy.deepcopy(study["outputs"][1])
    near_field["properties"] = {
        "quantity": "Mag_E",
        "grid_samples": [13, 7, 5],
        "padding": {"value": 20, "unit": "mm"},
        "coordinate_system": "Global",
    }
    study["outputs"] = [near_field]
    return {
        "id": "layered_packaging_material_grid",
        "description": "Layered cardboard box, plastic bag, and fruit fixture with explicit HFSS mesh refinements.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_plane_wave_auto_excitation",
            "hfss_open_region_auto_boundary",
            "hfss_near_field_volume_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_volume_output_manual_review",
            "hfss_near_field_volume_grid_inferred",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [{"kind": "near_field_volume", "grid_samples": [13, 7, 5], "inferred_grid": False}],
        "expected_mesh_refinements": copy.deepcopy(LAYERED_PACKAGING_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_open_region_boundaries",
            "hfss.create_open_region",
            "create_plane_wave_excitations",
            "hfss.plane_wave",
            "apply_length_mesh_refinements",
            "mesh_refinement_specs",
            "assign_length_mesh",
            "export_near_field_volume_outputs",
            "post.export_field_file_on_grid",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": [".fld"],
    }


def _body_material_grid_mesh_refinement_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_matrix_body_material_grid_mesh_refinement"
    simir["studies"][0]["mesh"] = {
        "resolution": "adaptive",
        "local_refinements": copy.deepcopy(BODY_MATERIAL_MESH_POLICY_LOCAL_REFINEMENTS),
    }
    return {
        "id": "body_material_grid_mesh_refinement",
        "description": "Body/material-grid near-field fixture with local HFSS length-mesh refinements.",
        "simir": simir,
        "expected_loss_codes": [
            "hfss_plane_wave_auto_excitation",
            "hfss_open_region_auto_boundary",
            "hfss_near_field_volume_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_volume_output_manual_review",
            "hfss_near_field_volume_grid_inferred",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [{"kind": "near_field_volume", "grid_samples": [9, 7, 5], "inferred_grid": False}],
        "expected_mesh_refinements": copy.deepcopy(BODY_MATERIAL_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_open_region_boundaries",
            "hfss.create_open_region",
            "create_plane_wave_excitations",
            "hfss.plane_wave",
            "apply_length_mesh_refinements",
            "mesh_refinement_specs",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": [".fld"],
    }


def _dynamic_body_packaging_mesh_refinement_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_matrix_dynamic_body_packaging_mesh_refinement"
    simir["studies"][0]["mesh"] = {
        "resolution": "adaptive",
        "local_refinements": copy.deepcopy(DYNAMIC_BODY_PACKAGING_MESH_POLICY_LOCAL_REFINEMENTS),
    }
    return {
        "id": "dynamic_body_packaging_mesh_refinement",
        "description": "Dynamic body/packaging fixture with local HFSS length-mesh refinements and static-snapshot motion warnings.",
        "simir": simir,
        "expected_loss_codes": [
            "unsupported_node_motion",
            "hfss_plane_wave_auto_excitation",
            "hfss_open_region_auto_boundary",
            "hfss_near_field_volume_auto_export",
            "hfss_mesh_length_auto_refinement",
        ],
        "forbidden_loss_codes": [
            "hfss_volume_output_manual_review",
            "hfss_near_field_volume_grid_inferred",
            "hfss_mesh_refinement_manual_review",
            "hfss_mesh_policy_recommendations",
        ],
        "expected_exports": [{"kind": "near_field_volume", "grid_samples": [11, 9, 5], "inferred_grid": False}],
        "expected_mesh_refinements": copy.deepcopy(DYNAMIC_BODY_PACKAGING_MESH_POLICY_EXPECTED_REFINEMENTS),
        "script_needles": [
            "create_open_region_boundaries",
            "hfss.create_open_region",
            "create_plane_wave_excitations",
            "hfss.plane_wave",
            "apply_length_mesh_refinements",
            "mesh_refinement_specs",
            "assign_length_mesh",
        ],
        "expected_preflight_solution_type": "Modal",
        "live_export_patterns": [".fld"],
    }


def _set_weighted_source_group(far_field: Dict[str, Any], group_name: str, report_name: str) -> None:
    far_field["report_name"] = report_name
    properties = far_field.setdefault("properties", {})
    properties["report_name"] = report_name
    properties["source_group"] = {
        "name": group_name,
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


def _lumped_port_simir(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    _add_ground_and_port_sheet(simir, port_node_id="node_lumped_port_sheet", semantic_tag="port_sheet")
    simir["excitations"] = [
        {
            "id": "excitation_lumped_feed",
            "kind": "lumped_port",
            "frame": "world",
            "target_node": "node_lumped_port_sheet",
            "frequency": {"value": 5.8, "unit": "GHz"},
            "waveform": {
                "integration_line": {
                    "start": [0.0, MATRIX_PORT_Y_MM, MATRIX_PATCH_TOP_Z_MM],
                    "end": [0.0, MATRIX_PORT_Y_MM, MATRIX_GROUND_Z_MM],
                },
                "signal_node": "node_patch",
                "reference_node": "node_ground",
                "impedance": {"value": 50.0, "unit": "ohm"},
                "renormalize": True,
                "deembed": False,
            },
        }
    ]
    return simir


def _terminal_sheet_lumped_port_simir(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _lumped_port_simir(base)
    _add_terminal_signal_sheet(simir)
    waveform = simir["excitations"][0]["waveform"]
    waveform["signal_node"] = "node_terminal_signal_sheet"
    waveform["reference_node"] = "node_ground"
    return simir


def _wave_port_simir(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _lumped_port_simir(base)
    port_node = next(node for node in simir["nodes"] if node["id"] == "node_lumped_port_sheet")
    port_node["id"] = "node_wave_port_sheet"
    port_node["label"] = "wave port sheet"
    port_node["semantic_tags"] = ["feed", "wave_port_sheet"]
    excitation = simir["excitations"][0]
    excitation["id"] = "excitation_wave_feed"
    excitation["kind"] = "wave_port"
    excitation["target_node"] = "node_wave_port_sheet"
    excitation["waveform"] = {
        "integration_line": {
            "start": [0.0, MATRIX_PORT_Y_MM, MATRIX_PATCH_TOP_Z_MM],
            "end": [0.0, MATRIX_PORT_Y_MM, MATRIX_GROUND_Z_MM],
        },
        "signal_node": "node_patch",
        "reference_node": "node_ground",
        "impedance_ohm": 50.0,
        "modes": 2,
        "characteristic_impedance": ["Zpi", "Zwave"],
        "renormalize": True,
        "deembed_distance": {"value": 0.0, "unit": "mm"},
        "create_pec_cap": False,
    }
    return simir


def _add_ground_and_port_sheet(simir: Dict[str, Any], *, port_node_id: str, semantic_tag: str) -> None:
    simir["frames"].extend(
        [
            {
                "id": "frame_ground",
                "parent": "world",
                "transform": {
                    "translation": [0.0, 0.0, -0.02],
                    "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]},
                    "scale": [1, 1, 1],
                },
            },
            {
                "id": "frame_feed_port",
                "parent": "world",
                "transform": {
                    "translation": [0.0, MATRIX_PORT_Y_MM, MATRIX_PORT_CENTER_Z_MM],
                    "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]},
                    "scale": [1, 1, 1],
                },
            },
        ]
    )
    simir["nodes"].extend(
        [
            {
                "id": "node_ground",
                "kind": "fixture",
                "label": "ground",
                "semantic_tags": ["ground", "reference_conductor"],
                "frame": "frame_ground",
                "geometry": {"kind": "plane", "parameters": {"orientation": "XY", "size": [24.0, 24.0]}},
                "material_slots": [{"slot": "surface", "material_id": "mat_copper"}],
            },
            {
                "id": port_node_id,
                "kind": "fixture",
                "label": "feed port sheet",
                "semantic_tags": ["feed", semantic_tag],
                "frame": "frame_feed_port",
                "geometry": {"kind": "plane", "parameters": {"orientation": "ZX", "size": [MATRIX_PORT_HEIGHT_MM, MATRIX_PORT_X_WIDTH_MM]}},
                "material_slots": [],
            },
        ]
    )


def _add_terminal_signal_sheet(simir: Dict[str, Any]) -> None:
    simir["frames"].append(
        {
            "id": "frame_terminal_signal_sheet",
            "parent": "world",
            "transform": {
                "translation": [0.0, MATRIX_PORT_Y_MM, MATRIX_PATCH_TOP_Z_MM],
                "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]},
                "scale": [1, 1, 1],
            },
        }
    )
    simir["nodes"].append(
        {
            "id": "node_terminal_signal_sheet",
            "kind": "fixture",
            "label": "terminal signal sheet",
            "semantic_tags": ["feed", "signal_conductor", "terminal_sheet"],
            "frame": "frame_terminal_signal_sheet",
            "geometry": {
                "kind": "plane",
                "parameters": {"orientation": "XY", "size": [MATRIX_PORT_X_WIDTH_MM, MATRIX_PORT_X_WIDTH_MM]},
            },
            "material_slots": [{"slot": "surface", "material_id": "mat_copper"}],
        }
    )


def _generation_checks(
    case: Mapping[str, Any],
    translation: Any,
    manifest: Mapping[str, Any],
    script_path: Path,
    artifact_checks: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    loss_codes = [loss.code for loss in translation.losses]
    for code in case.get("expected_loss_codes", []):
        checks.append(
            {
                "name": f"expected_loss:{code}",
                "success": code in loss_codes,
                "message": f"Expected HFSS loss/auto-lowering code {code!r} to be present.",
            }
        )
    for code in case.get("forbidden_loss_codes", []):
        checks.append(
            {
                "name": f"forbidden_loss:{code}",
                "success": code not in loss_codes,
                "message": f"HFSS loss/manual-review code {code!r} must not be present.",
            }
        )
    for code in _auto_lowering_loss_codes([*case.get("expected_loss_codes", []), *loss_codes]):
        checks.append(
            {
                "name": f"{AUTO_LOSS_SCRIPT_CONTRACT_PREFIX}{code}",
                "success": code in AUTO_LOWERING_SCRIPT_NEEDLES,
                "message": f"HFSS auto-lowering loss code {code!r} must define generated-runner script needles.",
            }
        )
    exports = manifest.get("output_exports") if isinstance(manifest.get("output_exports"), list) else []
    for expected in case.get("expected_exports", []):
        checks.append(_expected_export_check(exports, expected))
    mesh_refinements = manifest.get("mesh_refinements") if isinstance(manifest.get("mesh_refinements"), list) else []
    for expected in case.get("expected_mesh_refinements", []):
        checks.append(_expected_manifest_collection_item_check("mesh_refinement", mesh_refinements, expected))
    mesh_policy_recommendations = (
        manifest.get("mesh_policy_recommendations")
        if isinstance(manifest.get("mesh_policy_recommendations"), list)
        else []
    )
    for expected in case.get("expected_mesh_policy_recommendations", []):
        checks.append(
            _expected_manifest_collection_item_check("mesh_policy_recommendation", mesh_policy_recommendations, expected)
        )
    script = script_path.read_text(encoding="utf-8") if script_path.is_file() else ""
    for needle in _script_needles_for_case(case, loss_codes):
        checks.append(
            {
                "name": f"script_contains:{needle}",
                "success": needle in script,
                "message": f"Generated runner should contain {needle!r}.",
            }
        )
    for check in artifact_checks:
        checks.append(
            {
                "name": f"artifact:{check.get('kind')}",
                "success": bool(check.get("success")),
                "message": check.get("message", ""),
            }
        )
    return checks


def _auto_lowering_loss_codes(codes: Iterable[Any]) -> List[str]:
    auto_codes: List[str] = []
    for code in codes:
        text = str(code or "")
        if text.startswith("hfss_") and "_auto_" in text and text not in auto_codes:
            auto_codes.append(text)
    return auto_codes


def _auto_loss_script_contract_summary(checks: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    mapped_codes: List[str] = []
    failures: List[Dict[str, str]] = []
    for check in checks:
        name = str(check.get("name", ""))
        if not name.startswith(AUTO_LOSS_SCRIPT_CONTRACT_PREFIX):
            continue
        code = name[len(AUTO_LOSS_SCRIPT_CONTRACT_PREFIX) :]
        if bool(check.get("success")):
            if code not in mapped_codes:
                mapped_codes.append(code)
            continue
        failures.append(
            {
                "code": code,
                "message": str(check.get("message", "")),
            }
        )

    unmapped_codes = _unique_sorted(item["code"] for item in failures)
    return {
        "checked": bool(mapped_codes or failures),
        "success": not failures,
        "total_code_checks": len(mapped_codes) + len(failures),
        "mapped_codes": sorted(mapped_codes),
        "unmapped_codes": unmapped_codes,
        "failures": failures,
    }


def _matrix_auto_loss_script_contract_summary(cases: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    checked_case_count = 0
    mapped_codes: List[str] = []
    failures: List[Dict[str, str]] = []
    total_code_checks = 0
    case_count = 0
    for case in cases:
        case_count += 1
        summary = case.get("auto_loss_script_contract_summary")
        if not isinstance(summary, Mapping):
            summary = _auto_loss_script_contract_summary(
                case.get("checks", []) if isinstance(case.get("checks"), list) else []
            )
        if not summary.get("checked"):
            continue
        checked_case_count += 1
        total_code_checks += int(summary.get("total_code_checks") or 0)
        for code in summary.get("mapped_codes", []):
            text = str(code or "")
            if text and text not in mapped_codes:
                mapped_codes.append(text)
        for failure in summary.get("failures", []):
            if not isinstance(failure, Mapping):
                continue
            code = str(failure.get("code", ""))
            if not code:
                continue
            failures.append(
                {
                    "case_id": str(case.get("id", "")),
                    "code": code,
                    "message": str(failure.get("message", "")),
                }
            )

    return {
        "checked": checked_case_count > 0,
        "success": not failures,
        "case_count": case_count,
        "checked_case_count": checked_case_count,
        "total_code_checks": total_code_checks,
        "mapped_codes": sorted(mapped_codes),
        "unmapped_codes": _unique_sorted(item["code"] for item in failures),
        "failures": failures,
    }


def _unique_sorted(values: Iterable[Any]) -> List[str]:
    unique: List[str] = []
    for value in values:
        text = str(value or "")
        if text and text not in unique:
            unique.append(text)
    return sorted(unique)


def _script_needles_for_case(case: Mapping[str, Any], observed_loss_codes: Sequence[str] = ()) -> List[str]:
    needles: List[str] = []
    for needle in case.get("script_needles", []):
        _append_unique_script_needle(needles, needle)
    for code in case.get("expected_loss_codes", []):
        for needle in AUTO_LOWERING_SCRIPT_NEEDLES.get(str(code), []):
            _append_unique_script_needle(needles, needle)
    for code in observed_loss_codes:
        for needle in AUTO_LOWERING_SCRIPT_NEEDLES.get(str(code), []):
            _append_unique_script_needle(needles, needle)
    return needles


def _append_unique_script_needle(needles: List[str], value: Any) -> None:
    needle = str(value or "")
    if needle and needle not in needles:
        needles.append(needle)


def _translation_block_checks(case: Mapping[str, Any], translation: Any) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    losses = list(getattr(translation, "losses", []) or [])
    loss_codes = [loss.code for loss in losses]
    error_codes = [loss.code for loss in losses if getattr(loss, "severity", None) == AdapterLossSeverity.ERROR]
    for code in case.get("expected_translation_error_codes", []):
        checks.append(
            {
                "name": f"expected_translation_error:{code}",
                "success": code in error_codes,
                "message": f"Expected HFSS adapter error loss {code!r} to block artifact generation.",
            }
        )
    for code in case.get("forbidden_loss_codes", []):
        checks.append(
            {
                "name": f"forbidden_loss:{code}",
                "success": code not in loss_codes,
                "message": f"HFSS loss/manual-review code {code!r} must not be present.",
            }
        )
    checks.append(
        {
            "name": "translation_success_false",
            "success": not bool(getattr(translation, "success", False)),
            "message": "Expected HFSS adapter translation to stop before writing live-run artifacts.",
        }
    )
    return checks


def _fixture_validation_for_case(case: Mapping[str, Any]) -> Dict[str, Any]:
    if case.get("id") in {"terminal_lumped_source_group", "terminal_sheet_source_group"}:
        return _terminal_lumped_source_group_fixture_validation(case.get("simir", {}))
    return {"checked": False, "success": True, "checks": [], "errors": [], "warnings": []}


def _fixture_validation_checks(validation: Mapping[str, Any]) -> List[Dict[str, Any]]:
    if not validation.get("checked"):
        return []
    checks: List[Dict[str, Any]] = []
    for check in validation.get("checks", []):
        if not isinstance(check, Mapping):
            continue
        checks.append(
            {
                "name": f"fixture_validation:{check.get('name', '')}",
                "success": bool(check.get("success")),
                "message": str(check.get("message", "")),
            }
        )
    return checks


def _terminal_lumped_source_group_fixture_validation(simir: Any) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add_check(name: str, success: bool, message: str, **extra: Any) -> None:
        check: Dict[str, Any] = {"name": name, "success": bool(success), "message": message}
        check.update(extra)
        checks.append(check)

    if not isinstance(simir, Mapping):
        add_check("terminal_fixture_simir_mapping", False, "Fixture SimIR must be a mapping.")
        return _fixture_validation_result(checks)

    studies = [study for study in simir.get("studies", []) if isinstance(study, Mapping)]
    solution_type = str(((studies[0].get("solver_hints", {}) if studies else {}) or {}).get("hfss_solution_type", ""))
    add_check(
        "terminal_fixture_solution_type",
        solution_type.lower() == "terminal",
        "Terminal fixture must request HFSS Terminal solution type.",
        actual=solution_type,
    )

    excitations = [item for item in simir.get("excitations", []) if isinstance(item, Mapping)]
    lumped_ports = [item for item in excitations if str(item.get("kind", "")).lower() == "lumped_port"]
    add_check(
        "terminal_fixture_single_lumped_port",
        len(lumped_ports) == 1,
        "Terminal fixture must contain exactly one lumped-port excitation.",
        actual_count=len(lumped_ports),
    )
    excitation = lumped_ports[0] if lumped_ports else {}
    waveform = excitation.get("waveform", {}) if isinstance(excitation.get("waveform"), Mapping) else {}
    integration_line = waveform.get("integration_line", {}) if isinstance(waveform.get("integration_line"), Mapping) else {}

    nodes = _items_by_id(simir.get("nodes", []))
    target_node_id = str(excitation.get("target_node", ""))
    signal_node_id = str(waveform.get("signal_node", ""))
    reference_node_id = str(waveform.get("reference_node", ""))
    port_node = nodes.get(target_node_id)
    signal_node = nodes.get(signal_node_id)
    reference_node = nodes.get(reference_node_id)
    add_check(
        "terminal_fixture_port_sheet_node_exists",
        isinstance(port_node, Mapping),
        "Lumped-port target node must resolve to a dedicated port-sheet node.",
        target_node=target_node_id,
    )
    add_check(
        "terminal_fixture_signal_node_exists",
        isinstance(signal_node, Mapping),
        "Lumped-port signal node must resolve to a conductor node.",
        signal_node=signal_node_id,
    )
    add_check(
        "terminal_fixture_reference_node_exists",
        isinstance(reference_node, Mapping),
        "Lumped-port reference node must resolve to a conductor node.",
        reference_node=reference_node_id,
    )

    port_geometry = port_node.get("geometry", {}) if isinstance(port_node, Mapping) and isinstance(port_node.get("geometry"), Mapping) else {}
    port_parameters = port_geometry.get("parameters", {}) if isinstance(port_geometry.get("parameters"), Mapping) else {}
    add_check(
        "terminal_fixture_port_sheet_vertical_zx",
        port_geometry.get("kind") == "plane" and str(port_parameters.get("orientation", "")).upper() == "ZX",
        "Port sheet must be a vertical ZX plane spanning signal and reference conductors.",
        geometry_kind=port_geometry.get("kind"),
        orientation=port_parameters.get("orientation"),
    )

    start = _point3(integration_line.get("start"))
    end = _point3(integration_line.get("end"))
    add_check(
        "terminal_fixture_integration_line_points",
        start is not None and end is not None and not _points_close(start, end),
        "Integration line must have distinct numeric start/end points.",
        start=start,
        end=end,
    )

    if start is not None and end is not None:
        add_check(
            "terminal_fixture_line_in_port_sheet",
            isinstance(port_node, Mapping)
            and _point_lies_on_node_geometry(start, port_node, simir)
            and _point_lies_on_node_geometry(end, port_node, simir),
            "Integration line endpoints must lie on the explicit port sheet.",
            target_node=target_node_id,
        )
        add_check(
            "terminal_fixture_line_start_contacts_signal",
            isinstance(signal_node, Mapping) and _point_lies_on_node_geometry(start, signal_node, simir),
            "Integration line start must touch the signal conductor geometry.",
            signal_node=signal_node_id,
        )
        add_check(
            "terminal_fixture_line_end_contacts_reference",
            isinstance(reference_node, Mapping) and _point_lies_on_node_geometry(end, reference_node, simir),
            "Integration line end must touch the reference conductor geometry.",
            reference_node=reference_node_id,
        )

    return _fixture_validation_result(checks)


def _fixture_validation_result(checks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    errors = [str(check.get("name", "")) for check in checks if not bool(check.get("success"))]
    return {
        "checked": True,
        "success": not errors,
        "checks": [dict(check) for check in checks],
        "errors": errors,
        "warnings": [],
        "message": (
            "Terminal lumped-port fixture geometry validation passed."
            if not errors
            else "Terminal lumped-port fixture geometry validation failed."
        ),
    }


def _items_by_id(items: Any) -> Dict[str, Mapping[str, Any]]:
    by_id: Dict[str, Mapping[str, Any]] = {}
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return by_id
    for item in items:
        if not isinstance(item, Mapping):
            continue
        item_id = str(item.get("id", ""))
        if item_id:
            by_id[item_id] = item
    return by_id


def _point3(value: Any) -> Optional[List[float]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        return None
    point: List[float] = []
    for item in value:
        try:
            point.append(float(item))
        except (TypeError, ValueError):
            return None
    return point


def _points_close(left: Sequence[float], right: Sequence[float], *, tolerance: float = 1e-6) -> bool:
    return all(abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right))


def _point_lies_on_node_geometry(point: Sequence[float], node: Mapping[str, Any], simir: Mapping[str, Any]) -> bool:
    center = _node_translation(node, simir)
    if center is None:
        return False
    geometry = node.get("geometry", {}) if isinstance(node.get("geometry"), Mapping) else {}
    kind = str(geometry.get("kind", "")).lower()
    parameters = geometry.get("parameters", {}) if isinstance(geometry.get("parameters"), Mapping) else {}
    if kind == "box":
        size = _geometry_size3(geometry)
        if size is None:
            return False
        inside = all(abs(float(point[index]) - center[index]) <= size[index] / 2.0 + 1e-6 for index in range(3))
        on_surface = any(abs(abs(float(point[index]) - center[index]) - size[index] / 2.0) <= 1e-6 for index in range(3))
        return inside and on_surface
    if kind == "plane":
        size = _geometry_size2(geometry)
        orientation = str(parameters.get("orientation", "")).upper()
        axes_by_orientation = {
            "XY": ((0, 1), 2),
            "YZ": ((1, 2), 0),
            "ZX": ((2, 0), 1),
            "XZ": ((0, 2), 1),
        }
        axes_fixed = axes_by_orientation.get(orientation)
        if size is None or axes_fixed is None:
            return False
        extent_axes, fixed_axis = axes_fixed
        fixed_on_plane = abs(float(point[fixed_axis]) - center[fixed_axis]) <= 1e-6
        within_extents = all(
            abs(float(point[axis]) - center[axis]) <= float(size[dim]) / 2.0 + 1e-6
            for dim, axis in enumerate(extent_axes)
        )
        return fixed_on_plane and within_extents
    return False


def _node_translation(node: Mapping[str, Any], simir: Mapping[str, Any]) -> Optional[List[float]]:
    frames = _items_by_id(simir.get("frames", []))
    frame_id = str(node.get("frame", ""))
    frame = frames.get(frame_id)
    if not isinstance(frame, Mapping):
        return None
    transform = frame.get("transform", {}) if isinstance(frame.get("transform"), Mapping) else {}
    return _point3(transform.get("translation"))


def _geometry_size3(geometry: Mapping[str, Any]) -> Optional[List[float]]:
    parameters = geometry.get("parameters", {}) if isinstance(geometry.get("parameters"), Mapping) else {}
    size = _point3(parameters.get("size"))
    if size is not None:
        return size
    return _point3(geometry.get("bounds"))


def _geometry_size2(geometry: Mapping[str, Any]) -> Optional[List[float]]:
    parameters = geometry.get("parameters", {}) if isinstance(geometry.get("parameters"), Mapping) else {}
    value = parameters.get("size")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        return None
    size: List[float] = []
    for item in value:
        try:
            size.append(float(item))
        except (TypeError, ValueError):
            return None
    return size


def _expected_export_check(exports: Sequence[Any], expected: Mapping[str, Any]) -> Dict[str, Any]:
    return _expected_manifest_collection_item_check("export", exports, expected)


def _expected_manifest_collection_item_check(label: str, items: Sequence[Any], expected: Mapping[str, Any]) -> Dict[str, Any]:
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if all(item.get(key) == value for key, value in expected.items()):
            return {
                "name": f"expected_{label}:{expected}",
                "success": True,
                "expected": dict(expected),
                "message": f"Expected HFSS {label} is present in hfss_manifest.yaml.",
            }
    return {
        "name": f"expected_{label}:{expected}",
        "success": False,
        "expected": dict(expected),
        "available": [dict(item) for item in items if isinstance(item, Mapping)],
        "message": f"Expected HFSS {label} is missing from hfss_manifest.yaml.",
    }


def _validate_live_output_manifest(
    case: Mapping[str, Any],
    output_manifest_path: Path,
    *,
    simir: Optional[Mapping[str, Any]] = None,
    execution: Optional[Mapping[str, Any]] = None,
    runner_command: Sequence[str] = (),
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    return validate_generated_runner_outputs(
        output_manifest_path,
        expected_patterns=[str(item) for item in case.get("live_export_patterns", []) if str(item)],
        simir=simir,
        execution=execution,
        runner_command=runner_command,
        output_dir=output_dir or Path(output_manifest_path).resolve().parents[1],
    )


def _checks_pass(checks: Iterable[Mapping[str, Any]]) -> bool:
    return all(bool(check.get("success")) for check in checks)


def _read_json(path: Path) -> Dict[str, Any]:
    payload = read_yaml(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in {path}")
    return payload


def _safe_clean_output_dir(output_dir: Path) -> None:
    resolved = Path(output_dir).resolve()
    tmp_root = (REPO_ROOT / "tmp").resolve()
    if not _is_relative_to(resolved, tmp_root):
        raise ValueError(f"Refusing to clean HFSS generated-runner matrix output outside repo tmp/: {output_dir}")
    shutil.rmtree(output_dir)


def _safe_name(value: str) -> str:
    text = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value)).strip("_")
    return text or "case"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _matrix_case_live_evidence(case: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    execution = case.get("execution") if isinstance(case.get("execution"), Mapping) else {}
    export_check = case.get("export_check") if isinstance(case.get("export_check"), Mapping) else {}
    cleanup = case.get("cleanup") if isinstance(case.get("cleanup"), Mapping) else {}
    if not (
        case.get("live_attempted")
        and bool(case.get("success"))
        and case.get("status") == "completed"
        and execution.get("status") == "completed"
        and execution.get("returncode") == 0
        and execution.get("evidence_mode") == "real_subprocess"
        and bool(export_check.get("success"))
        and bool(export_check.get("evidence_eligible"))
        and evidence_bundle_is_current(export_check)
        and not cleanup.get("cleanup_errors")
        and not cleanup.get("processes_remaining_after_cleanup")
        and not cleanup.get("project_stem_leftovers")
        and not cleanup.get("remaining_project_artifacts")
    ):
        return None

    return {
        "id": case.get("id"),
        "description": case.get("description", ""),
        "status": case.get("status"),
        "success": True,
        "evidence_mode": "real_subprocess",
        "validated_at": _now_iso(),
        "project_path": case.get("project_path", ""),
        "output_dir": case.get("output_dir", ""),
        "execution": {
            "status": execution.get("status"),
            "returncode": execution.get("returncode"),
            "runner_pid": execution.get("runner_pid"),
            "runner_started_at": execution.get("runner_started_at"),
            "runner_finished_at": execution.get("runner_finished_at"),
            "runner_started_epoch_ns": execution.get("runner_started_epoch_ns"),
            "runner_finished_epoch_ns": execution.get("runner_finished_epoch_ns"),
            "message": execution.get("message", ""),
        },
        "export_check": {
            "success": True,
            "evidence_eligible": True,
            "evidence_mode": "real_subprocess",
            "path": export_check.get("path", ""),
            "exported_files": export_check.get("exported_files", []),
            "existing_files": export_check.get("existing_files", []),
            "missing_patterns": export_check.get("missing_patterns", []),
            "file_checks": export_check.get("file_checks", []),
            "attestation": export_check.get("attestation", {}),
            "message": export_check.get("message", ""),
        },
        "cleanup": {
            "removed_artifacts": cleanup.get("removed_artifacts", []),
            "cleanup_errors": cleanup.get("cleanup_errors", []),
            "processes_remaining_after_cleanup": cleanup.get("processes_remaining_after_cleanup", []),
            "project_stem_leftovers": cleanup.get("project_stem_leftovers", []),
            "remaining_project_artifacts": cleanup.get("remaining_project_artifacts", []),
        },
        "message": case.get("message", ""),
    }


def _load_live_history(path: Path) -> Dict[str, Any]:
    try:
        payload = read_report(path)
    except FileNotFoundError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _retained_target_accepts_evidence(
    evidence: Mapping[str, Any],
    *,
    live_history_path: Path,
    source_report_path: Optional[Path],
) -> bool:
    """Keep repository evidence ledgers free of temp-tree and test-double records."""

    retained_root = (REPO_ROOT / ".metaclaw" / "validation").resolve()
    if not _is_relative_to(Path(live_history_path).resolve(), retained_root):
        return True
    output_dir = Path(str(evidence.get("output_dir") or "")).resolve()
    if not _is_relative_to(output_dir, (REPO_ROOT / "tmp").resolve()):
        return False
    if source_report_path is not None and not _is_relative_to(Path(source_report_path).resolve(), REPO_ROOT.resolve()):
        return False
    return True


def _stored_live_evidence_complete(value: Mapping[str, Any]) -> bool:
    if value.get("evidence_mode") != "real_subprocess":
        return False
    export_check = value.get("export_check") if isinstance(value.get("export_check"), Mapping) else {}
    if not (
        export_check.get("success")
        and export_check.get("evidence_eligible")
        and export_check.get("evidence_mode") == "real_subprocess"
    ):
        return False
    attestation = export_check.get("attestation") if isinstance(export_check.get("attestation"), Mapping) else {}
    if not attestation.get("success"):
        return False
    for key in ("runner_source", "simir_source", "runner_report", "output_manifest"):
        record = attestation.get(key) if isinstance(attestation.get(key), Mapping) else {}
        if not _stored_attestation_record_complete(record):
            return False
    file_checks = export_check.get("file_checks") if isinstance(export_check.get("file_checks"), list) else []
    return bool(file_checks) and all(
        isinstance(record, Mapping)
        and _stored_attestation_record_complete(record)
        and isinstance(record.get("semantic"), Mapping)
        and record.get("semantic", {}).get("success")
        for record in file_checks
    )


def _stored_attestation_record_complete(record: Mapping[str, Any]) -> bool:
    try:
        size_bytes = int(record.get("size_bytes") or 0)
        mtime_ns = int(record.get("mtime_ns") or 0)
    except (TypeError, ValueError):
        return False
    return bool(
        record.get("success")
        and isinstance(record.get("sha256"), str)
        and len(record.get("sha256")) == 64
        and size_bytes > 0
        and mtime_ns > 0
    )


def _update_live_history(
    report: Mapping[str, Any],
    live_history_path: Optional[Path],
    source_report_path: Optional[Path],
) -> Dict[str, Any]:
    if live_history_path is None:
        return {}

    cases = report.get("cases") if isinstance(report.get("cases"), list) else []
    successful_live_cases = []
    for case in cases:
        if isinstance(case, Mapping):
            evidence = _matrix_case_live_evidence(case)
            if evidence and _retained_target_accepts_evidence(
                evidence,
                live_history_path=Path(live_history_path),
                source_report_path=source_report_path,
            ):
                successful_live_cases.append(evidence)
    if not successful_live_cases:
        return {}

    live_history_path = canonical_report_path(live_history_path)
    existing = _load_live_history(live_history_path)
    case_results = existing.get("case_results") if isinstance(existing.get("case_results"), Mapping) else {}
    merged_case_results: Dict[str, Any] = {
        str(case_id): dict(value)
        for case_id, value in case_results.items()
        if isinstance(value, Mapping) and _stored_live_evidence_complete(value)
    }
    for evidence in successful_live_cases:
        case_id = str(evidence.get("id", "")).strip()
        if not case_id:
            continue
        evidence["source_report_path"] = str(source_report_path) if source_report_path is not None else ""
        evidence["source_report_created_at"] = report.get("created_at", "")
        merged_case_results[case_id] = evidence

    history = smoke._sanitize_report_for_persistence(
        {
            "schema_version": 2,
            "updated_at": _now_iso(),
            "source_report_path": str(source_report_path) if source_report_path is not None else "",
            "source_report_created_at": report.get("created_at", ""),
            "completed_case_ids": sorted(merged_case_results),
            "case_results": merged_case_results,
        }
    )
    live_history_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(live_history_path, history)
    return history


def _backfill_live_history_from_existing_report(
    report_path: Optional[Path],
    live_history_path: Optional[Path],
) -> Dict[str, Any]:
    if report_path is None or live_history_path is None:
        return {}
    report_path = preferred_report_path(report_path)
    if not report_path.is_file():
        return {}
    try:
        existing_report = read_report(report_path)
    except Exception:
        return {}
    return _update_live_history(existing_report, live_history_path, report_path)


def _finalize_report(
    report: Dict[str, Any],
    report_path: Optional[Path],
    live_history_path: Optional[Path],
    summary_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    report["auto_loss_script_contract_summary"] = _matrix_auto_loss_script_contract_summary(
        report.get("cases", []) if isinstance(report.get("cases"), list) else []
    )
    sanitized_report = smoke._sanitize_report_for_persistence(report)
    report.clear()
    report.update(sanitized_report)
    if summary_report_path is not None:
        summary_report_path = canonical_report_path(summary_report_path)
        report["summary_report_path"] = str(summary_report_path)
    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
    live_history_path = canonical_report_path(live_history_path) if live_history_path is not None else None
    history = _update_live_history(report, live_history_path, report_path)
    if live_history_path is not None:
        report["live_history_path"] = str(live_history_path)
    if history:
        report["live_history_completed_case_ids"] = history.get("completed_case_ids", [])
    if summary_report_path is not None:
        summary_report = _compact_matrix_summary(report)
        report["summary_report_validation"] = validate_compact_matrix_summary(report, summary_report)
        summary_report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(summary_report_path, summary_report)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(report_path, report)
    return report


def validate_compact_matrix_summary(report: Mapping[str, Any], summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate that a compact matrix summary matches its full report and stays compact."""

    expected = _compact_matrix_summary(report)
    checks: List[Dict[str, Any]] = []

    def add_check(name: str, success: bool, *, expected_value: Any = None, actual_value: Any = None) -> None:
        check: Dict[str, Any] = {
            "name": name,
            "success": bool(success),
        }
        if expected_value is not None:
            check["expected"] = expected_value
        if actual_value is not None:
            check["actual"] = actual_value
        checks.append(check)

    add_check("summary_no_cases_payload", "cases" not in summary, actual_value="cases" if "cases" in summary else "")

    unexpected_fields = sorted(str(key) for key in summary.keys() if key not in expected)
    add_check("summary_no_unexpected_fields", not unexpected_fields, actual_value=unexpected_fields)

    for key, expected_value in expected.items():
        actual_value = summary.get(key)
        add_check(f"summary_field:{key}", actual_value == expected_value, expected_value=expected_value, actual_value=actual_value)

    repair_policy_issues = _compact_summary_repair_policy_issues(summary)
    add_check(
        "summary_translation_block_repair_policy",
        not repair_policy_issues,
        expected_value=[],
        actual_value=repair_policy_issues,
    )

    errors = [str(check["name"]) for check in checks if not check.get("success")]
    return {
        "checked": True,
        "success": not errors,
        "check_count": len(checks),
        "errors": errors,
        "checks": checks,
    }


def _compact_summary_repair_policy_issues(summary: Mapping[str, Any]) -> List[str]:
    """Return compact-summary repair policy issues without inspecting full case payloads."""

    blocks = summary.get("translation_blocks")
    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
        return []

    issues: List[str] = []
    for block_index, block in enumerate(blocks):
        if not isinstance(block, Mapping):
            continue
        case_id = str(block.get("case_id") or f"translation_block_{block_index}")
        repairs = block.get("repair_summaries")
        if repairs is None:
            continue
        if not isinstance(repairs, Sequence) or isinstance(repairs, (str, bytes)):
            issues.append(f"{case_id}:repair_summaries_not_list")
            continue

        for repair_index, repair in enumerate(repairs):
            label = f"{case_id}:repair_{repair_index}"
            if not isinstance(repair, Mapping):
                issues.append(f"{label}:not_object")
                continue

            code = str(repair.get("code") or "").strip()
            kind = str(repair.get("kind") or "").strip()
            status = str(repair.get("status") or "").strip()
            validation_status = str(repair.get("validation_status") or "").strip()
            expected_absent_loss_code = str(repair.get("expected_absent_loss_code") or "").strip()
            operation_names = _string_list(repair.get("operation_names"))

            if not code:
                issues.append(f"{label}:missing_code")
            if not kind:
                issues.append(f"{label}:missing_kind")
            if not status:
                issues.append(f"{label}:missing_status")
            if not validation_status:
                issues.append(f"{label}:missing_validation_status")
            if not expected_absent_loss_code:
                issues.append(f"{label}:missing_expected_absent_loss_code")
            if repair.get("solver_execution") is not False:
                issues.append(f"{label}:solver_execution_not_false")
            if repair.get("artifact_translation") is not False:
                issues.append(f"{label}:artifact_translation_not_false")
            if repair.get("requires_user_acceptance") is not True:
                issues.append(f"{label}:requires_user_acceptance_not_true")
            if not operation_names:
                issues.append(f"{label}:missing_operation_names")

            if code == "hfss_terminal_lumped_port_solid_conductors_unsupported":
                candidate_sheet_nodes = _string_list(repair.get("candidate_sheet_nodes"))
                if kind != "terminal_sheet_conductor_conversion":
                    issues.append(f"{label}:terminal_repair_kind_unexpected")
                if status != "manual_user_action_required":
                    issues.append(f"{label}:terminal_repair_status_unexpected")
                if validation_status != "preflight_supported_live_unproven":
                    issues.append(f"{label}:terminal_repair_validation_status_unexpected")
                if expected_absent_loss_code != code:
                    issues.append(f"{label}:terminal_expected_absent_loss_code_unexpected")
                if str(repair.get("supported_fixture") or "").strip() != "terminal_sheet_source_group":
                    issues.append(f"{label}:terminal_supported_fixture_unexpected")
                if _int_or_zero(repair.get("blocked_conductor_count")) <= 0:
                    issues.append(f"{label}:terminal_blocked_conductor_count_missing")
                if not candidate_sheet_nodes:
                    issues.append(f"{label}:terminal_candidate_sheet_nodes_missing")

    return issues


def validate_compact_matrix_summary_artifacts(report_path: Path, summary_report_path: Path) -> Dict[str, Any]:
    """Validate persisted full and compact matrix reports without rerunning the matrix."""

    report_path = preferred_report_path(report_path)
    summary_report_path = preferred_report_path(summary_report_path)
    checks: List[Dict[str, Any]] = []
    errors: List[str] = []

    def add_check(name: str, success: bool, *, message: str = "") -> None:
        check: Dict[str, Any] = {"name": name, "success": bool(success)}
        if message:
            check["message"] = message
        checks.append(check)
        if not success:
            errors.append(name)

    add_check("full_report_exists", report_path.is_file(), message=str(report_path))
    add_check("summary_report_exists", summary_report_path.is_file(), message=str(summary_report_path))
    if errors:
        return {
            "checked": True,
            "success": False,
            "report_path": str(report_path),
            "summary_report_path": str(summary_report_path),
            "errors": errors,
            "checks": checks,
        }

    try:
        report = read_report(report_path)
        add_check("full_report_data_parse", True)
    except Exception as exc:
        add_check("full_report_data_parse", False, message=str(exc))
        report = {}
    try:
        summary = read_report(summary_report_path)
        add_check("summary_report_data_parse", True)
    except Exception as exc:
        add_check("summary_report_data_parse", False, message=str(exc))
        summary = {}
    if errors:
        return {
            "checked": True,
            "success": False,
            "report_path": str(report_path),
            "summary_report_path": str(summary_report_path),
            "errors": errors,
            "checks": checks,
        }

    if not isinstance(report, Mapping):
        add_check("full_report_is_object", False)
    if not isinstance(summary, Mapping):
        add_check("summary_report_is_object", False)
    if errors:
        return {
            "checked": True,
            "success": False,
            "report_path": str(report_path),
            "summary_report_path": str(summary_report_path),
            "errors": errors,
            "checks": checks,
        }

    validation = validate_compact_matrix_summary(report, summary)
    return {
        **validation,
        "report_path": str(report_path),
        "summary_report_path": str(summary_report_path),
        "checks": checks + list(validation.get("checks") if isinstance(validation.get("checks"), list) else []),
    }


def write_compact_matrix_summary_validation_report(validation: Mapping[str, Any], report_path: Path) -> Path:
    """Persist a no-rerun compact summary validation result for automation consumers."""

    report_path = canonical_report_path(report_path)
    payload = dict(validation)
    payload["validation_report_path"] = str(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(report_path, payload)
    return report_path


def _compact_matrix_summary(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a CLI-friendly summary while preserving the full persisted report."""

    cases = [case for case in report.get("cases", []) if isinstance(case, Mapping)]
    auto_loss = report.get("auto_loss_script_contract_summary")
    auto_loss_summary = auto_loss if isinstance(auto_loss, Mapping) else {}
    case_statuses = {
        str(case.get("id") or f"case_{index}"): str(case.get("status") or "")
        for index, case in enumerate(cases)
    }
    preflight_attempted = [
        case
        for case in cases
        if isinstance(case.get("generated_runner_preflight"), Mapping)
        and bool(case["generated_runner_preflight"].get("attempted"))
    ]
    preflight_success = [
        case
        for case in preflight_attempted
        if bool(case["generated_runner_preflight"].get("success"))
    ]

    cases_with_cleanup_errors: List[str] = []
    cases_with_remaining_processes: List[str] = []
    cases_with_project_leftovers: List[str] = []
    for index, case in enumerate(cases):
        case_id = str(case.get("id") or f"case_{index}")
        cleanup = case.get("cleanup") if isinstance(case.get("cleanup"), Mapping) else {}
        if cleanup.get("cleanup_errors"):
            cases_with_cleanup_errors.append(case_id)
        if cleanup.get("processes_remaining_after_cleanup"):
            cases_with_remaining_processes.append(case_id)
        if cleanup.get("project_stem_leftovers") or cleanup.get("remaining_project_artifacts"):
            cases_with_project_leftovers.append(case_id)

    mapped_codes = _string_list(auto_loss_summary.get("mapped_codes"))
    unmapped_codes = _string_list(auto_loss_summary.get("unmapped_codes"))
    return {
        "success": bool(report.get("success")),
        "status": str(report.get("status") or ""),
        "message": str(report.get("message") or ""),
        "created_at": str(report.get("created_at") or ""),
        "report_path": str(report.get("report_path") or ""),
        "summary_report_path": str(report.get("summary_report_path") or ""),
        "live_history_path": str(report.get("live_history_path") or ""),
        "output_dir": str(report.get("output_dir") or ""),
        "allow_launch": bool(report.get("allow_launch")),
        "run_generated_preflight": bool(report.get("run_generated_preflight")),
        "case_count": _int_or_zero(report.get("case_count") if report.get("case_count") is not None else len(cases)),
        "live_case_count": _int_or_zero(report.get("live_case_count")),
        "failed_cases": _string_list(report.get("failed_cases")),
        "case_statuses": case_statuses,
        "translation_blocked_expected_case_ids": [
            case_id for case_id, status in case_statuses.items() if status == "translation_blocked_expected"
        ],
        "translation_blocks": _translation_block_summary(cases),
        "mesh_policy_review": _mesh_policy_review_summary(cases),
        "contract_preflight": _contract_preflight_summary(cases),
        "generated_preflight": {
            "attempted_count": len(preflight_attempted),
            "success_count": len(preflight_success),
            "failed_case_ids": [
                str(case.get("id") or f"case_{index}")
                for index, case in enumerate(preflight_attempted)
                if not bool(case["generated_runner_preflight"].get("success"))
            ],
        },
        "auto_loss_script_contract": {
            "checked": bool(auto_loss_summary.get("checked")),
            "success": bool(auto_loss_summary.get("success")),
            "case_count": _int_or_zero(auto_loss_summary.get("case_count")),
            "checked_case_count": _int_or_zero(auto_loss_summary.get("checked_case_count")),
            "total_code_checks": _int_or_zero(auto_loss_summary.get("total_code_checks")),
            "mapped_code_count": len(mapped_codes),
            "mapped_codes": mapped_codes,
            "unmapped_codes": unmapped_codes,
            "failure_count": len(auto_loss_summary.get("failures") if isinstance(auto_loss_summary.get("failures"), list) else []),
        },
        "process_hygiene": {
            "check_processes": bool(report.get("check_processes")),
            "cases_with_cleanup_errors": cases_with_cleanup_errors,
            "cases_with_remaining_processes": cases_with_remaining_processes,
            "cases_with_project_leftovers": cases_with_project_leftovers,
        },
    }


def _translation_block_summary(cases: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for index, case in enumerate(cases):
        if str(case.get("status") or "") != "translation_blocked_expected":
            continue
        translation = case.get("translation") if isinstance(case.get("translation"), Mapping) else {}
        losses = translation.get("losses") if isinstance(translation.get("losses"), Sequence) else []
        loss_codes: List[str] = []
        error_codes: List[str] = []
        for loss in losses:
            if not isinstance(loss, Mapping):
                continue
            code = str(loss.get("code") or "")
            if not code:
                continue
            loss_codes.append(code)
            if str(loss.get("severity") or "").lower() == "error":
                error_codes.append(code)

        expected_error_codes: List[str] = []
        failed_expected_error_codes: List[str] = []
        checks = case.get("checks") if isinstance(case.get("checks"), Sequence) else []
        for check in checks:
            if not isinstance(check, Mapping):
                continue
            name = str(check.get("name") or "")
            if not name.startswith("expected_translation_error:"):
                continue
            code = name.split(":", 1)[1]
            expected_error_codes.append(code)
            if not bool(check.get("success")):
                failed_expected_error_codes.append(code)

        block = {
            "case_id": str(case.get("id") or f"case_{index}"),
            "message": str(case.get("message") or ""),
            "expected_error_codes": _unique_strings(expected_error_codes),
            "failed_expected_error_codes": _unique_strings(failed_expected_error_codes),
            "error_codes": _unique_strings(error_codes),
            "loss_codes": _unique_strings(loss_codes),
        }
        repair_summaries = _translation_block_repair_summaries(losses)
        if repair_summaries:
            block["repair_summaries"] = repair_summaries
        blocks.append(block)
    return blocks


def _translation_block_repair_summaries(losses: Sequence[Any]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for loss in losses:
        if not isinstance(loss, Mapping):
            continue
        unsupported_value = loss.get("unsupported_value") if isinstance(loss.get("unsupported_value"), Mapping) else {}
        repair = unsupported_value.get("repair") if isinstance(unsupported_value.get("repair"), Mapping) else {}
        if not repair:
            continue
        execution_policy = (
            repair.get("execution_policy")
            if isinstance(repair.get("execution_policy"), Mapping)
            else {}
        )
        operations = [
            item
            for item in repair.get("operations", [])
            if isinstance(item, Mapping)
        ] if isinstance(repair.get("operations"), Sequence) and not isinstance(repair.get("operations"), (str, bytes)) else []
        blocked_conductors = [
            item
            for item in repair.get("blocked_conductors", [])
            if isinstance(item, Mapping)
        ] if isinstance(repair.get("blocked_conductors"), Sequence) and not isinstance(repair.get("blocked_conductors"), (str, bytes)) else []
        expected_absent_loss_code = str(repair.get("expected_absent_loss_code") or "").strip()
        if not expected_absent_loss_code:
            for operation in operations:
                expected_absent_loss_code = str(operation.get("expected_absent_loss_code") or "").strip()
                if expected_absent_loss_code:
                    break
        summaries.append(
            {
                "code": str(loss.get("code") or ""),
                "kind": str(repair.get("kind") or ""),
                "status": str(repair.get("status") or ""),
                "validation_status": str(repair.get("validation_status") or ""),
                "supported_fixture": str(repair.get("supported_fixture") or ""),
                "expected_absent_loss_code": expected_absent_loss_code,
                "solver_execution": bool(execution_policy.get("solver_execution")),
                "artifact_translation": bool(execution_policy.get("artifact_translation")),
                "requires_user_acceptance": bool(execution_policy.get("requires_user_acceptance")),
                "operation_names": _unique_strings(
                    str(item.get("operation") or "")
                    for item in operations
                    if str(item.get("operation") or "").strip()
                ),
                "blocked_conductor_count": len(blocked_conductors),
                "candidate_sheet_nodes": _unique_strings(
                    str(item.get("candidate_sheet_node") or "")
                    for item in blocked_conductors
                    if str(item.get("candidate_sheet_node") or "").strip()
                ),
            }
        )
    return summaries


def _contract_preflight_summary(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    case_summaries: List[Dict[str, Any]] = []
    failed_case_ids: List[str] = []
    totals = {
        "setup_contract_count": 0,
        "frequency_sweep_contract_count": 0,
        "setup_call_kwargs_contract_count": 0,
        "source_boundary_contract_count": 0,
        "source_boundary_call_kwargs_contract_count": 0,
        "output_contract_count": 0,
        "output_call_kwargs_contract_count": 0,
    }

    for index, case in enumerate(cases):
        case_id = str(case.get("id") or f"case_{index}")
        preflight = case.get("generated_runner_preflight")
        if not isinstance(preflight, Mapping) or not bool(preflight.get("attempted")):
            continue
        runner_report = preflight.get("runner_report")
        if not isinstance(runner_report, Mapping):
            continue
        checks = runner_report.get("checks")
        if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
            checks = []
        checks_by_name = {
            str(check.get("name") or ""): check
            for check in checks
            if isinstance(check, Mapping)
        }
        setup = _setup_contract_summary(checks_by_name.get("setup_lowering_contracts_valid"))
        source_boundary = _source_boundary_contract_summary(checks_by_name.get("source_boundary_lowering_valid"))
        outputs = _output_contract_summary(checks_by_name.get("outputs_lowering_valid"))
        if not bool(preflight.get("success")) or not (setup["success"] and source_boundary["success"] and outputs["success"]):
            failed_case_ids.append(case_id)

        totals["setup_contract_count"] += setup["setup_contract_count"]
        totals["frequency_sweep_contract_count"] += setup["frequency_sweep_contract_count"]
        totals["setup_call_kwargs_contract_count"] += setup["call_kwargs_contract_count"]
        totals["source_boundary_contract_count"] += source_boundary["lowering_contract_count"]
        totals["source_boundary_call_kwargs_contract_count"] += source_boundary["call_kwargs_contract_count"]
        totals["output_contract_count"] += outputs["output_contract_count"]
        totals["output_call_kwargs_contract_count"] += outputs["call_kwargs_contract_count"]
        case_summaries.append(
            {
                "case_id": case_id,
                "preflight_success": bool(preflight.get("success")),
                "setup": setup,
                "source_boundary": source_boundary,
                "outputs": outputs,
            }
        )

    return {
        "checked_case_count": len(case_summaries),
        "success_case_count": len(case_summaries) - len(failed_case_ids),
        "failed_case_ids": failed_case_ids,
        "totals": totals,
        "cases": case_summaries,
    }


def _setup_contract_summary(check: Any) -> Dict[str, Any]:
    check_map = check if isinstance(check, Mapping) else {}
    setup_contracts = _mapping_list(check_map.get("setup_contracts"))
    frequency_sweep_contracts = _mapping_list(check_map.get("frequency_sweep_contracts"))
    setup_contract_count = _int_or_zero(
        check_map.get("setup_contract_count")
        if check_map.get("setup_contract_count") is not None
        else len(setup_contracts)
    )
    frequency_sweep_contract_count = _int_or_zero(
        check_map.get("frequency_sweep_contract_count")
        if check_map.get("frequency_sweep_contract_count") is not None
        else len(frequency_sweep_contracts)
    )
    call_kwargs_contract_count = _count_call_kwargs_contracts(setup_contracts)
    call_kwargs_contract_count += _count_call_kwargs_contracts(frequency_sweep_contracts)
    return {
        "checked": bool(check_map),
        "success": bool(check_map.get("success")),
        "checked_count": _int_or_zero(check_map.get("checked_count")),
        "invalid_count": _int_or_zero(check_map.get("invalid_count")),
        "setup_contract_count": setup_contract_count,
        "frequency_sweep_contract_count": frequency_sweep_contract_count,
        "call_kwargs_contract_count": call_kwargs_contract_count,
    }


def _source_boundary_contract_summary(check: Any) -> Dict[str, Any]:
    check_map = check if isinstance(check, Mapping) else {}
    source_contracts = _mapping_list(check_map.get("source_lowering_contracts"))
    boundary_contracts = _mapping_list(check_map.get("boundary_lowering_contracts"))
    source_contract_count = len(source_contracts) if source_contracts else _int_or_zero(check_map.get("lowered_source_count"))
    boundary_contract_count = len(boundary_contracts)
    lowering_contract_count = _int_or_zero(check_map.get("lowering_contract_count"))
    if boundary_contract_count == 0 and lowering_contract_count:
        boundary_contract_count = max(0, lowering_contract_count - source_contract_count)
    if lowering_contract_count == 0:
        lowering_contract_count = source_contract_count + boundary_contract_count
    source_call_kwargs_count = _count_call_kwargs_contracts(source_contracts)
    boundary_call_kwargs_count = _count_call_kwargs_contracts(boundary_contracts)
    return {
        "checked": bool(check_map),
        "success": bool(check_map.get("success")),
        "checked_excitation_count": _int_or_zero(check_map.get("checked_excitation_count")),
        "invalid_excitation_count": _int_or_zero(check_map.get("invalid_excitation_count")),
        "checked_boundary_count": _int_or_zero(check_map.get("checked_boundary_count")),
        "invalid_boundary_count": _int_or_zero(check_map.get("invalid_boundary_count")),
        "source_contract_count": source_contract_count,
        "boundary_contract_count": boundary_contract_count,
        "lowering_contract_count": lowering_contract_count,
        "call_kwargs_contract_count": source_call_kwargs_count + boundary_call_kwargs_count,
    }


def _output_contract_summary(check: Any) -> Dict[str, Any]:
    check_map = check if isinstance(check, Mapping) else {}
    contracts = _mapping_list(check_map.get("output_lowering_contracts"))
    if not contracts:
        contracts = [
            output.get("lowering_contract")
            for output in _mapping_list(check_map.get("outputs"))
            if isinstance(output.get("lowering_contract"), Mapping)
        ]
    output_contract_count = _int_or_zero(
        check_map.get("output_lowering_contract_count")
        if check_map.get("output_lowering_contract_count") is not None
        else len(contracts)
    )
    return {
        "checked": bool(check_map),
        "success": bool(check_map.get("success")),
        "checked_count": _int_or_zero(check_map.get("checked_count")),
        "invalid_count": _int_or_zero(check_map.get("invalid_count")),
        "lowerable_output_count": _int_or_zero(check_map.get("lowerable_output_count")),
        "output_contract_count": output_contract_count,
        "call_kwargs_contract_count": _count_call_kwargs_contracts(contracts),
    }


def _mapping_list(value: Any) -> List[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _count_call_kwargs_contracts(contracts: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for contract in contracts if _has_call_kwargs_contract(contract))


def _has_call_kwargs_contract(contract: Mapping[str, Any]) -> bool:
    return any(str(key) == "call_kwargs" or str(key).endswith("_call_kwargs") for key in contract.keys())


def _mesh_policy_review_summary(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    checked_case_count = 0
    ready_case_ids: List[str] = []
    blocked_case_ids: List[str] = []
    blocker_reasons: List[str] = []
    case_summaries: List[Dict[str, Any]] = []
    total_recommendation_count = 0

    for index, case in enumerate(cases):
        gate = case.get("mesh_policy_launch_gate") if isinstance(case.get("mesh_policy_launch_gate"), Mapping) else {}
        if not bool(gate.get("checked")):
            continue
        checked_case_count += 1
        case_id = str(case.get("id") or f"case_{index}")
        blockers = [blocker for blocker in gate.get("blockers", []) if isinstance(blocker, Mapping)]
        ready = bool(gate.get("ready"))
        if ready and not blockers:
            ready_case_ids.append(case_id)
        else:
            blocked_case_ids.append(case_id)

        recommendations: List[Dict[str, Any]] = []
        recommendation_count = 0
        case_reasons: List[str] = []
        for blocker in blockers:
            reason = str(blocker.get("reason") or "")
            if reason:
                case_reasons.append(reason)
                blocker_reasons.append(reason)
            raw_recommendations = blocker.get("recommendations")
            if not isinstance(raw_recommendations, Sequence) or isinstance(raw_recommendations, (str, bytes)):
                continue
            recommendation_count += len([item for item in raw_recommendations if isinstance(item, Mapping)])
            for recommendation in raw_recommendations:
                if not isinstance(recommendation, Mapping):
                    continue
                if len(recommendations) >= 6:
                    continue
                recommendations.append(_mesh_policy_recommendation_summary(recommendation))

        total_recommendation_count += recommendation_count
        case_summaries.append(
            {
                "case_id": case_id,
                "ready": ready and not blockers,
                "blocker_reasons": _unique_strings(case_reasons),
                "recommendation_count": recommendation_count,
                "recommendations": recommendations,
            }
        )

    return {
        "checked_case_count": checked_case_count,
        "ready_case_ids": ready_case_ids,
        "blocked_case_ids": blocked_case_ids,
        "blocked_case_count": len(blocked_case_ids),
        "blocker_reasons": _unique_strings(blocker_reasons),
        "total_recommendation_count": total_recommendation_count,
        "cases": case_summaries,
    }


def _mesh_policy_recommendation_summary(recommendation: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "target_node": str(recommendation.get("target_node") or ""),
        "status": str(recommendation.get("status") or ""),
        "reason_codes": _unique_strings(_string_list(recommendation.get("reason_codes"))),
        "recommended_max_cell_size_expr": str(recommendation.get("recommended_max_cell_size_expr") or ""),
        "existing_max_cell_size_expr": str(recommendation.get("existing_max_cell_size_expr") or ""),
    }


def _unique_strings(values: Iterable[Any]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for value in values:
        item = str(value)
        if not item or item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [str(item) for item in value if str(item)]


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _optional_int(value: Any) -> Optional[int]:
    try:
        if isinstance(value, bool):
            return int(value)
        if value is not None and str(value).strip() != "":
            return int(value)
    except (TypeError, ValueError):
        return None
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the HFSS generated-runner fixture matrix.")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--summary-report", type=Path, default=DEFAULT_SUMMARY_REPORT_PATH)
    parser.add_argument("--no-summary-report", action="store_true", help="Do not write the compact matrix summary report.")
    parser.add_argument("--live-history-report", type=Path, default=DEFAULT_LIVE_HISTORY_PATH)
    parser.add_argument("--no-live-history-report", action="store_true", help="Do not update the cumulative live-success ledger.")
    parser.add_argument("--case", action="append", dest="case_ids", help="Run only this matrix case id. Repeatable.")
    parser.add_argument("--live-case", action="append", dest="live_case_ids", help="Live-run only this case when --allow-launch is set.")
    parser.add_argument("--allow-launch", action="store_true", help="Actually launch generated HFSS runners with --solve.")
    parser.add_argument("--no-generated-preflight", action="store_true", help="Skip generated run_hfss.py --preflight.")
    parser.add_argument("--graphical", action="store_true", help="Launch graphical AEDT for live cases.")
    parser.add_argument("--version", default=None, help="AEDT version, for example 2026.1 or 261.")
    parser.add_argument("--keep-project", action="store_true", help="Keep generated HFSS project artifacts after live runs.")
    parser.add_argument("--no-clean-output", action="store_true", help="Do not clean the matrix output directory first.")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--no-process-check", action="store_true", help="Skip HFSS/AEDT process checks for live cases.")
    parser.add_argument("--allow-existing-hfss", action="store_true", help="Allow live launch even when HFSS/AEDT processes already exist.")
    parser.add_argument(
        "--allow-unavailable-license-feature",
        action="store_true",
        help="Allow live launch even when the no-launch license probe does not report an available electronics_desktop feature.",
    )
    parser.add_argument(
        "--allow-mesh-policy-warnings",
        action="store_true",
        help="Allow live launch with unresolved HFSS mesh-policy recommendations only when --mesh-policy-review-note is also set.",
    )
    parser.add_argument(
        "--mesh-policy-review-note",
        default="",
        help="Required audit note when --allow-mesh-policy-warnings is used for a live matrix case.",
    )
    parser.add_argument("--fail-on-skip", action="store_true", help="Return non-zero when no live cases were executed.")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a compact YAML summary to stdout while still writing the full report.",
    )
    parser.add_argument(
        "--validate-summary-report",
        action="store_true",
        help="Validate existing full and compact matrix report artifacts without rerunning the matrix.",
    )
    parser.add_argument(
        "--summary-validation-report",
        type=Path,
        default=DEFAULT_SUMMARY_VALIDATION_REPORT_PATH,
        help="Write the no-rerun compact summary validation result to this YAML report.",
    )
    parser.add_argument(
        "--no-summary-validation-report",
        action="store_true",
        help="Do not write a compact summary validation result report when using --validate-summary-report.",
    )
    parser.add_argument(
        "--license-gated-retry",
        action="store_true",
        help="Write a readiness/deferred report for one generated-runner matrix live retry.",
    )
    parser.add_argument("--retry-case", default=DEFAULT_RETRY_CASE_ID, help="Matrix case id to use with --license-gated-retry.")
    parser.add_argument("--retry-report", type=Path, default=DEFAULT_RETRY_REPORT_PATH)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="With --license-gated-retry, report readiness without delegating to a live launch.",
    )
    args = parser.parse_args(argv)

    if args.validate_summary_report:
        validation = validate_compact_matrix_summary_artifacts(args.report, args.summary_report)
        if not args.no_summary_validation_report:
            saved_path = write_compact_matrix_summary_validation_report(validation, args.summary_validation_report)
            validation = {**validation, "validation_report_path": str(saved_path)}
        print(dump_yaml(validation), end="")
        return 0 if validation.get("success") else 4

    if args.license_gated_retry:
        retry = run_hfss_generated_runner_matrix_license_gated_retry(
            fixtures_dir=args.fixtures_dir,
            output_dir=args.output_dir,
            report_path=args.retry_report,
            live_history_path=None if args.no_live_history_report else args.live_history_report,
            case_id=args.retry_case,
            allow_launch=args.allow_launch,
            preflight_only=args.preflight_only,
            run_generated_preflight=not args.no_generated_preflight,
            graphical=args.graphical,
            version=args.version,
            keep_project=args.keep_project,
            clean_output=not args.no_clean_output,
            timeout_seconds=args.timeout_seconds,
            check_processes=not args.no_process_check,
            allow_existing_hfss=args.allow_existing_hfss,
            allow_unavailable_license_feature=args.allow_unavailable_license_feature,
            allow_mesh_policy_warnings=args.allow_mesh_policy_warnings,
            mesh_policy_review_note=args.mesh_policy_review_note,
        )
        print(dump_yaml(retry), end="")
        return 0 if retry.get("success") else 5

    report = run_hfss_generated_runner_matrix(
        fixtures_dir=args.fixtures_dir,
        output_dir=args.output_dir,
        report_path=args.report,
        live_history_path=None if args.no_live_history_report else args.live_history_report,
        case_ids=args.case_ids,
        live_case_ids=args.live_case_ids,
        allow_launch=args.allow_launch,
        run_generated_preflight=not args.no_generated_preflight,
        graphical=args.graphical,
        version=args.version,
        keep_project=args.keep_project,
        clean_output=not args.no_clean_output,
        timeout_seconds=args.timeout_seconds,
        check_processes=not args.no_process_check,
        allow_existing_hfss=args.allow_existing_hfss,
        allow_unavailable_license_feature=args.allow_unavailable_license_feature,
        allow_mesh_policy_warnings=args.allow_mesh_policy_warnings,
        mesh_policy_review_note=args.mesh_policy_review_note,
        summary_report_path=None if args.no_summary_report else args.summary_report,
    )
    output_payload = _compact_matrix_summary(report) if args.summary else report
    print(dump_yaml(output_payload), end="")
    if not report.get("success"):
        return 2
    if args.fail_on_skip and not report.get("live_case_count"):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
