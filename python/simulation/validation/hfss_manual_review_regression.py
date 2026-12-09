from __future__ import annotations

import argparse
import copy
from metaclaw_core import yaml_io
from simulation.validation.report_storage import canonical_report_path, write_report
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters.hfss_adapter import HfssPyaedtAdapter
from simir.motion import expand_motion_snapshots
from validation.cross_solver import validate_adapter_artifacts


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "src" / "agents" / "ir" / "fixtures"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "hfss_manual_review_regression"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_manual_review_regression_latest.yaml"

HFSS_MANUAL_REVIEW_CODES = {
    "hfss_boundary_manual_review",
    "hfss_excitation_manual_review",
    "hfss_far_field_output_manual_review",
    "hfss_mesh_refinement_manual_review",
    "hfss_sparameter_csv_output_manual_review",
    "hfss_touchstone_output_manual_review",
    "hfss_volume_output_manual_review",
}

LOWERABLE_REGRESSION_CASES = (
    "patch_baseline_sources_boundaries_far_field",
    "weighted_source_group_far_field",
    "sparameter_csv_report",
    "lumped_port_touchstone",
    "wave_port_touchstone",
    "near_field_volume",
    "body_material_grid_near_field_explicit_grid",
    "dynamic_body_packaging_static_snapshot_with_motion_warning",
    "dynamic_body_packaging_expanded_snapshot_without_motion_warning",
)

MANUAL_REVIEW_REGRESSION_CASES = (
    "invalid_far_field_source_context",
    "touchstone_without_lowerable_ports",
    "invalid_sparameter_csv_report",
    "incomplete_lumped_port",
    "unsupported_periodic_boundary",
    "unsupported_volume_output",
)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def run_hfss_manual_review_regression(
    *,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    clean_output: bool = True,
) -> Dict[str, Any]:
    """Run translate-only regressions for lowerable HFSS setup/output paths."""

    fixtures_dir = Path(fixtures_dir)
    output_dir = Path(output_dir)
    report: Dict[str, Any] = {
        "success": True,
        "status": "completed",
        "created_at": _now_iso(),
        "fixtures_dir": str(fixtures_dir),
        "output_dir": str(output_dir),
        "cases": [],
        "case_count": 0,
        "lowerable_case_count": 0,
        "manual_review_case_count": 0,
        "failed_cases": [],
        "manual_review_codes": sorted(HFSS_MANUAL_REVIEW_CODES),
    }

    if clean_output and output_dir.exists():
        _safe_clean_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fixture_loader = lambda name: _read_json(fixtures_dir / name)
    cases = _regression_cases(fixture_loader)
    for case in cases:
        case_result = _run_case(case, output_dir / _safe_name(case["name"]))
        report["cases"].append(case_result)
        if not case_result.get("success"):
            report["failed_cases"].append(case_result["name"])

    report["case_count"] = len(report["cases"])
    report["lowerable_case_count"] = sum(1 for case in report["cases"] if case.get("kind") == "lowerable")
    report["manual_review_case_count"] = sum(1 for case in report["cases"] if case.get("kind") == "manual_review")
    if report["failed_cases"]:
        report["success"] = False
        report["status"] = "failed"
        report["message"] = "One or more HFSS manual-review regression cases failed."
    else:
        report["message"] = "All HFSS lowerable/manual-review regression cases matched the adapter loss contract."

    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(canonical_report_path(report_path), report)
    return report


def _regression_cases(load_fixture: Callable[[str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    patch = load_fixture("object_patch.simir.json")
    fruit = load_fixture("multi_object_packaged_fruit.simir.json")
    body_grid = load_fixture("body_material_grid.simir.json")
    dynamic_package = load_fixture("dynamic_body_packaged_fruit.simir.json")
    return _lowerable_regression_cases(patch, fruit, body_grid, dynamic_package) + _manual_review_regression_cases(patch, fruit)


def _lowerable_regression_cases(
    patch: Mapping[str, Any],
    fruit: Mapping[str, Any],
    body_grid: Mapping[str, Any],
    dynamic_package: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    return [
        {
            "name": "patch_baseline_sources_boundaries_far_field",
            "kind": "lowerable",
            "description": "Baseline patch fixture lowers Floquet source, periodic boundaries, same-side radiation coverage, Touchstone, and far-field CSV.",
            "simir": patch,
            "expected_auto_codes": [
                "hfss_floquet_auto_port_sheet",
                "hfss_periodic_auto_boundary_sheets",
                "hfss_radiation_covered_by_floquet_port",
                "hfss_sparameter_touchstone_auto_export",
                "hfss_far_field_csv_auto_export",
            ],
            "forbidden_manual_review_codes": sorted(HFSS_MANUAL_REVIEW_CODES),
            "expected_exports": ["sparameter_touchstone", "far_field_csv"],
        },
        {
            "name": "weighted_source_group_far_field",
            "kind": "lowerable",
            "description": "Weighted source group lowers to source-group creation, Edit Sources, and far-field CSV export.",
            "simir": _weighted_source_group_case(patch),
            "expected_auto_codes": ["hfss_far_field_source_group_weighted_auto_export"],
            "forbidden_manual_review_codes": ["hfss_far_field_output_manual_review"],
            "expected_exports": ["far_field_csv"],
            "manifest_checks": {
                "far_field_csv.source_group_weights.excitation_floquet_top:1.magnitude": "1W",
                "far_field_csv.source_group_weights.excitation_floquet_top:2.phase": "90deg",
                "far_field_csv.max_available_power": "2W",
            },
        },
        {
            "name": "sparameter_csv_report",
            "kind": "lowerable",
            "description": "Valid S-parameter CSV request lowers to an HFSS modal-solution CSV report.",
            "simir": _sparameter_csv_case(patch),
            "expected_auto_codes": ["hfss_sparameter_csv_auto_export"],
            "forbidden_manual_review_codes": ["hfss_sparameter_csv_output_manual_review"],
            "expected_exports": ["sparameter_csv"],
            "manifest_checks": {
                "sparameter_csv.report_name": "MetaClaw_S11_DB",
                "sparameter_csv.expression": "dB(S(1,1))",
            },
        },
        {
            "name": "lumped_port_touchstone",
            "kind": "lowerable",
            "description": "Explicit planar lumped port lowers to an HFSS lumped port and Touchstone export.",
            "simir": _lumped_port_case(patch),
            "expected_auto_codes": ["hfss_lumped_port_auto_sheet", "hfss_sparameter_touchstone_auto_export"],
            "forbidden_manual_review_codes": ["hfss_excitation_manual_review", "hfss_touchstone_output_manual_review"],
            "expected_exports": ["sparameter_touchstone", "far_field_csv"],
        },
        {
            "name": "wave_port_touchstone",
            "kind": "lowerable",
            "description": "Explicit planar wave port lowers to an HFSS wave port and Touchstone export.",
            "simir": _wave_port_case(patch),
            "expected_auto_codes": ["hfss_wave_port_auto_sheet", "hfss_sparameter_touchstone_auto_export"],
            "forbidden_manual_review_codes": ["hfss_excitation_manual_review", "hfss_touchstone_output_manual_review"],
            "expected_exports": ["sparameter_touchstone", "far_field_csv"],
        },
        {
            "name": "near_field_volume",
            "kind": "lowerable",
            "description": "Packaged-fruit fixture lowers near-field volume output instead of preserving it for manual review.",
            "simir": fruit,
            "expected_auto_codes": [
                "hfss_plane_wave_auto_excitation",
                "hfss_open_region_auto_boundary",
                "hfss_near_field_volume_auto_export",
                "hfss_near_field_volume_grid_inferred",
            ],
            "forbidden_manual_review_codes": [
                "hfss_excitation_manual_review",
                "hfss_boundary_manual_review",
                "hfss_volume_output_manual_review",
            ],
            "expected_exports": ["near_field_volume"],
        },
        {
            "name": "body_material_grid_near_field_explicit_grid",
            "kind": "lowerable",
            "description": "Body phantom and material-grid fixture lowers explicit near-field volume sampling without inferred-grid fallback.",
            "simir": body_grid,
            "expected_auto_codes": [
                "hfss_plane_wave_auto_excitation",
                "hfss_open_region_auto_boundary",
                "hfss_near_field_volume_auto_export",
                "hfss_mesh_length_auto_refinement",
            ],
            "forbidden_auto_codes": ["hfss_near_field_volume_grid_inferred"],
            "forbidden_manual_review_codes": [
                "hfss_excitation_manual_review",
                "hfss_boundary_manual_review",
                "hfss_mesh_refinement_manual_review",
                "hfss_volume_output_manual_review",
            ],
            "expected_exports": ["near_field_volume"],
            "manifest_checks": {
                "near_field_volume.grid_samples": [9, 7, 5],
                "near_field_volume.inferred_grid": False,
                "near_field_volume.quantity": "Mag_E",
            },
        },
        {
            "name": "dynamic_body_packaging_static_snapshot_with_motion_warning",
            "kind": "lowerable",
            "description": "Dynamic body/package fixture lowers static-snapshot RF setup and export while explicitly warning that node motion is not solved.",
            "simir": dynamic_package,
            "expected_auto_codes": [
                "hfss_plane_wave_auto_excitation",
                "hfss_open_region_auto_boundary",
                "hfss_near_field_volume_auto_export",
                "hfss_mesh_length_auto_refinement",
            ],
            "expected_loss_codes": ["unsupported_node_motion"],
            "forbidden_auto_codes": ["hfss_near_field_volume_grid_inferred"],
            "forbidden_manual_review_codes": [
                "hfss_excitation_manual_review",
                "hfss_boundary_manual_review",
                "hfss_mesh_refinement_manual_review",
                "hfss_volume_output_manual_review",
            ],
            "expected_exports": ["near_field_volume"],
            "manifest_checks": {
                "near_field_volume.grid_samples": [11, 9, 5],
                "near_field_volume.inferred_grid": False,
                "near_field_volume.quantity": "Mag_E",
            },
        },
        {
            "name": "dynamic_body_packaging_expanded_snapshot_without_motion_warning",
            "kind": "lowerable",
            "description": "Motion-expanded dynamic body/package snapshot lowers to HFSS RF setup and export without static-adapter motion warnings.",
            "simir": _dynamic_motion_snapshot_case(dynamic_package, value=20, unit="ns"),
            "expected_auto_codes": [
                "hfss_plane_wave_auto_excitation",
                "hfss_open_region_auto_boundary",
                "hfss_near_field_volume_auto_export",
                "hfss_mesh_length_auto_refinement",
            ],
            "forbidden_auto_codes": ["unsupported_node_motion", "hfss_near_field_volume_grid_inferred"],
            "forbidden_manual_review_codes": [
                "hfss_excitation_manual_review",
                "hfss_boundary_manual_review",
                "hfss_mesh_refinement_manual_review",
                "hfss_volume_output_manual_review",
            ],
            "expected_exports": ["near_field_volume"],
            "manifest_checks": {
                "near_field_volume.grid_samples": [11, 9, 5],
                "near_field_volume.inferred_grid": False,
                "near_field_volume.quantity": "Mag_E",
            },
        },
    ]


def _manual_review_regression_cases(patch: Mapping[str, Any], fruit: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "name": "invalid_far_field_source_context",
            "kind": "manual_review",
            "description": "Invalid far-field source context reports a precise diagnostic instead of being auto-lowered.",
            "simir": _invalid_far_field_source_context_case(patch),
            "expected_loss_codes": ["hfss_far_field_source_context_unsupported"],
            "forbidden_auto_codes": ["hfss_far_field_source_context_auto_export", "hfss_far_field_csv_auto_export"],
        },
        {
            "name": "touchstone_without_lowerable_ports",
            "kind": "manual_review",
            "description": "Touchstone output without lowerable ports stays in manual review.",
            "simir": _touchstone_without_ports_case(patch),
            "expected_manual_review_codes": ["hfss_touchstone_output_manual_review"],
            "forbidden_auto_codes": ["hfss_sparameter_touchstone_auto_export"],
        },
        {
            "name": "invalid_sparameter_csv_report",
            "kind": "manual_review",
            "description": "Invalid S-parameter CSV expression stays in manual review.",
            "simir": _invalid_sparameter_csv_case(patch),
            "expected_manual_review_codes": ["hfss_sparameter_csv_output_manual_review"],
            "forbidden_auto_codes": ["hfss_sparameter_csv_auto_export"],
        },
        {
            "name": "incomplete_lumped_port",
            "kind": "manual_review",
            "description": "Incomplete lumped-port source stays in excitation and Touchstone manual review.",
            "simir": _incomplete_lumped_port_case(patch),
            "expected_manual_review_codes": ["hfss_excitation_manual_review", "hfss_touchstone_output_manual_review"],
            "forbidden_auto_codes": ["hfss_lumped_port_auto_sheet", "hfss_sparameter_touchstone_auto_export"],
        },
        {
            "name": "unsupported_periodic_boundary",
            "kind": "manual_review",
            "description": "Unsupported periodic boundary stays in boundary manual review.",
            "simir": _unsupported_periodic_boundary_case(patch),
            "expected_manual_review_codes": ["hfss_boundary_manual_review"],
            "forbidden_auto_codes": ["hfss_periodic_auto_boundary_sheets"],
        },
        {
            "name": "unsupported_volume_output",
            "kind": "manual_review",
            "description": "Unsupported volume output stays in volume manual review.",
            "simir": _unsupported_volume_output_case(fruit),
            "expected_manual_review_codes": ["hfss_volume_output_manual_review"],
            "forbidden_auto_codes": ["hfss_near_field_volume_auto_export"],
        },
    ]


def _run_case(case: Mapping[str, Any], output_dir: Path) -> Dict[str, Any]:
    adapter = HfssPyaedtAdapter()
    simir = copy.deepcopy(case["simir"])
    result = adapter.translate(simir, output_dir)
    manifest_path = output_dir / "hfss_manifest.yaml"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    loss_codes = [loss.code for loss in result.losses]
    export_kinds = [item.get("kind") for item in manifest.get("output_exports", []) if isinstance(item, Mapping)]
    artifact_checks = validate_adapter_artifacts(result.artifacts, adapter_id="hfss_pyaedt", load_sionna_scene=False)

    checks = []
    for code in case.get("expected_auto_codes", []):
        checks.append(
            {
                "name": f"expected_auto_codes:{code}",
                "success": code in loss_codes,
                "message": f"Expected auto-lowering adapter loss code {code!r} to be present.",
            }
        )
    for code in case.get("expected_loss_codes", []):
        checks.append(
            {
                "name": f"expected_loss_codes:{code}",
                "success": code in loss_codes,
                "message": f"Expected adapter loss code {code!r} to be present.",
            }
        )
    for code in case.get("forbidden_manual_review_codes", []):
        checks.append(
            {
                "name": f"forbidden_manual_review_codes:{code}",
                "success": code not in loss_codes,
                "message": f"Manual-review loss code {code!r} must not appear for this lowerable case.",
            }
        )
    for code in case.get("expected_manual_review_codes", []):
        checks.append(
            {
                "name": f"expected_manual_review_codes:{code}",
                "success": code in loss_codes,
                "message": f"Expected manual-review adapter loss code {code!r} to be present.",
            }
        )
    for code in case.get("forbidden_auto_codes", []):
        checks.append(
            {
                "name": f"forbidden_auto_codes:{code}",
                "success": code not in loss_codes,
                "message": f"Auto-lowering loss code {code!r} must not appear for this manual-review case.",
            }
        )
    for kind in case.get("expected_exports", []):
        checks.append(
            {
                "name": f"expected_export:{kind}",
                "success": kind in export_kinds,
                "message": f"Expected output export kind {kind!r} to be present in the HFSS manifest.",
            }
        )
    checks.extend(_manifest_checks(case.get("manifest_checks", {}), manifest))
    for check in artifact_checks:
        checks.append(
            {
                "name": f"artifact:{check.get('kind')}",
                "success": bool(check.get("success")),
                "message": check.get("message", ""),
            }
        )

    case_success = bool(result.success) and all(check.get("success") for check in checks)
    return {
        "name": case["name"],
        "kind": case.get("kind", "lowerable"),
        "description": case.get("description", ""),
        "success": case_success,
        "translation_success": bool(result.success),
        "output_dir": str(output_dir),
        "loss_codes": loss_codes,
        "manual_review_codes_present": sorted(code for code in loss_codes if code in HFSS_MANUAL_REVIEW_CODES),
        "expected_auto_codes": list(case.get("expected_auto_codes", [])),
        "expected_loss_codes": list(case.get("expected_loss_codes", [])),
        "forbidden_manual_review_codes": list(case.get("forbidden_manual_review_codes", [])),
        "expected_manual_review_codes": list(case.get("expected_manual_review_codes", [])),
        "forbidden_auto_codes": list(case.get("forbidden_auto_codes", [])),
        "export_kinds": export_kinds,
        "artifact_checks": artifact_checks,
        "checks": checks,
    }


def _manifest_checks(expected: Mapping[str, Any], manifest: Mapping[str, Any]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    exports = {
        str(item.get("kind")): item
        for item in manifest.get("output_exports", [])
        if isinstance(item, Mapping) and item.get("kind")
    }
    for path, expected_value in expected.items():
        parts = str(path).split(".")
        if not parts:
            continue
        export = exports.get(parts[0])
        actual = _nested_value(export, parts[1:]) if export is not None else None
        checks.append(
            {
                "name": f"manifest:{path}",
                "success": actual == expected_value,
                "expected": expected_value,
                "actual": actual,
                "message": f"Expected manifest value {path!r} to equal {expected_value!r}.",
            }
        )
    return checks


def _nested_value(value: Any, parts: Sequence[str]) -> Any:
    current = value
    for part in parts:
        if isinstance(current, Mapping):
            current = current.get(part)
        else:
            return None
    return current


def _weighted_source_group_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_weighted_source_group"
    far_field = simir["studies"][0]["outputs"][1]
    far_field["report_name"] = "MetaClaw_Weighted_Gain"
    properties = far_field.setdefault("properties", {})
    properties["report_name"] = "MetaClaw_Weighted_Gain"
    properties["source_group"] = {
        "name": "MetaClaw_Weighted_Group",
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


def _sparameter_csv_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_sparameter_csv"
    simir["studies"][0]["outputs"].insert(
        1,
        {
            "kind": "s_parameters",
            "target": "S11_db",
            "format": "csv",
            "properties": {
                "expression": "dB(S(1,1))",
                "report_name": "MetaClaw_S11_DB",
                "setup_sweep": "LastAdaptive",
                "report_category": "modal_solution",
                "primary_sweep": "Freq",
            },
        },
    )
    return simir


def _invalid_far_field_source_context_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_invalid_far_field_source_context"
    simir["studies"][0]["outputs"][1].setdefault("properties", {})["source_context"] = "unknown_source:1"
    return simir


def _touchstone_without_ports_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_touchstone_without_ports"
    simir["excitations"] = []
    return simir


def _invalid_sparameter_csv_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_invalid_sparameter_csv"
    simir["studies"][0]["outputs"].insert(
        1,
        {
            "kind": "s_parameters",
            "target": "S31_db",
            "format": "csv",
            "properties": {
                "expression": "dB(S(3,1))",
                "report_name": "MetaClaw_S31_DB",
            },
        },
    )
    return simir


def _incomplete_lumped_port_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = _lumped_port_case(base)
    simir["metadata"]["id"] = "fixture_manual_review_incomplete_lumped_port"
    simir["excitations"][0]["waveform"].pop("integration_line", None)
    return simir


def _unsupported_periodic_boundary_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_unsupported_periodic_boundary"
    simir["boundaries"][0]["properties"] = {"axes": ["x"]}
    return simir


def _unsupported_volume_output_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_unsupported_volume_output"
    simir["studies"][0]["outputs"][1] = {"kind": "thermal_field", "target": "object_interfaces", "format": "volume"}
    return simir


def _dynamic_motion_snapshot_case(base: Mapping[str, Any], *, value: float, unit: str) -> Dict[str, Any]:
    result = expand_motion_snapshots(base, requested_times=[{"value": value, "unit": unit}])
    if not result.success or not result.snapshots:
        raise ValueError(f"Dynamic motion snapshot expansion failed: {result.errors}")
    simir = copy.deepcopy(result.snapshots[0].simir)
    simir["metadata"]["id"] = "fixture_manual_review_dynamic_motion_snapshot"
    return simir


def _lumped_port_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_lumped_port"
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
                    "start": [0.0, -4.25, 1.6],
                    "end": [0.0, -4.25, 0.0],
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


def _wave_port_case(base: Mapping[str, Any]) -> Dict[str, Any]:
    simir = copy.deepcopy(base)
    simir["metadata"]["id"] = "fixture_manual_review_wave_port"
    _add_ground_and_port_sheet(simir, port_node_id="node_wave_port_sheet", semantic_tag="wave_port_sheet")
    simir["excitations"] = [
        {
            "id": "excitation_wave_feed",
            "kind": "wave_port",
            "frame": "world",
            "target_node": "node_wave_port_sheet",
            "frequency": {"value": 5.8, "unit": "GHz"},
            "waveform": {
                "integration_line": {
                    "start": [0.0, -4.25, 1.6],
                    "end": [0.0, -4.25, 0.0],
                },
                "signal_node": "node_patch",
                "reference_node": "node_ground",
                "impedance_ohm": 50.0,
                "modes": 2,
                "characteristic_impedance": ["Zpi", "Zwave"],
                "renormalize": True,
                "deembed_distance": {"value": 0.0, "unit": "mm"},
                "create_pec_cap": False,
            },
        }
    ]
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
                    "translation": [0.0, -4.25, 0.8],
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
                "geometry": {"kind": "plane", "parameters": {"orientation": "YZ", "size": [1.2, 1.6]}},
                "material_slots": [],
            },
        ]
    )


def _read_json(path: Path) -> Dict[str, Any]:
    payload = yaml_io.read_yaml(Path(path), max_bytes=64 * 1024 * 1024)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _safe_clean_output_dir(output_dir: Path) -> None:
    resolved = Path(output_dir).resolve()
    tmp_root = (REPO_ROOT / "tmp").resolve()
    if not _is_relative_to(resolved, tmp_root):
        raise ValueError(f"Refusing to clean HFSS manual-review regression output outside repo tmp/: {output_dir}")
    shutil.rmtree(output_dir)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _safe_name(value: str) -> str:
    text = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value)).strip("_")
    return text or "case"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run HFSS adapter manual-review regression checks.")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--no-clean-output", action="store_true", help="Do not clean the regression output directory first.")
    args = parser.parse_args(argv)
    report = run_hfss_manual_review_regression(
        fixtures_dir=args.fixtures_dir,
        output_dir=args.output_dir,
        report_path=args.report,
        clean_output=not args.no_clean_output,
    )
    print(yaml_io.dumps(report), end="")
    return 0 if report.get("success") else 2


if __name__ == "__main__":
    raise SystemExit(main())
