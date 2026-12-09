from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from metaclaw_core.yaml_io import dumps as dump_yaml, read_yaml, write_yaml
from simulation.validation.report_storage import canonical_report_path, preferred_report_path, read_report, write_report
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters.hfss_adapter import HfssPyaedtAdapter
from simir.motion import expand_motion_snapshots
from validation.cross_solver import validate_adapter_artifacts


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "src" / "agents" / "ir" / "fixtures"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "motion_snapshot_batch"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "motion_snapshot_batch_latest.yaml"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def run_motion_snapshot_batch_validation(
    *,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    clean_output: bool = True,
) -> Dict[str, Any]:
    """Expand moving SimIR fixtures into static snapshots and validate HFSS artifacts.

    This is translate-only validation. It does not launch AEDT/HFSS or execute
    any solver. The report is a persistent trace of the exact snapshot SimIR
    documents and adapter artifacts that would feed a later live solve gate.
    """

    fixtures_dir = Path(fixtures_dir)
    output_dir = Path(output_dir)
    if clean_output and output_dir.exists():
        _safe_clean_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "success": True,
        "status": "completed",
        "created_at": _now_iso(),
        "fixtures_dir": str(fixtures_dir),
        "output_dir": str(output_dir),
        "fixtures": [],
        "fixture_count": 0,
        "moving_fixture_count": 0,
        "snapshot_count": 0,
        "translated_snapshot_count": 0,
        "failed_snapshots": [],
        "artifact_failures": [],
        "expansion_errors": [],
    }

    fixture_paths = {path.name.rsplit(".", 1)[0]: path for path in sorted(fixtures_dir.glob("*.simir.json"))}
    for suffix in ("*.simir.yml", "*.simir.yaml"):
        fixture_paths.update({path.name.rsplit(".", 1)[0]: path for path in sorted(fixtures_dir.glob(suffix))})
    for fixture_path in sorted(fixture_paths.values()):
        fixture_report = _validate_fixture_motion_snapshots(fixture_path, output_dir)
        if fixture_report.get("has_motion"):
            report["fixtures"].append(fixture_report)
        for error in fixture_report.get("expansion_errors", []):
            report["expansion_errors"].append({"fixture": fixture_path.name, "error": error})
        for snapshot in fixture_report.get("snapshots", []):
            if not snapshot.get("success"):
                report["failed_snapshots"].append(
                    {
                        "fixture_id": fixture_report.get("fixture_id"),
                        "snapshot_id": snapshot.get("snapshot_id"),
                        "errors": snapshot.get("errors", []),
                    }
                )
            report["artifact_failures"].extend(snapshot.get("artifact_failures", []))

    report["fixture_count"] = len(report["fixtures"])
    report["moving_fixture_count"] = sum(1 for fixture in report["fixtures"] if fixture.get("has_motion"))
    report["snapshot_count"] = sum(len(fixture.get("snapshots", [])) for fixture in report["fixtures"])
    report["translated_snapshot_count"] = sum(
        1
        for fixture in report["fixtures"]
        for snapshot in fixture.get("snapshots", [])
        if snapshot.get("translation_status") == "translated"
    )
    if report["expansion_errors"] or report["failed_snapshots"] or report["artifact_failures"]:
        report["success"] = False
        report["status"] = "failed"
        report["message"] = "One or more motion-expanded snapshots failed expansion, translation, or artifact validation."
    else:
        report["message"] = "All moving fixtures expanded into validated HFSS translate-only static snapshots."

    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(report_path, report)
    return report


def _validate_fixture_motion_snapshots(fixture_path: Path, output_dir: Path) -> Dict[str, Any]:
    fixture_report: Dict[str, Any] = {
        "fixture": str(fixture_path),
        "fixture_id": fixture_path.stem,
        "has_motion": False,
        "snapshots": [],
        "expansion_errors": [],
    }
    try:
        simir = _read_json(fixture_path)
    except Exception as exc:
        fixture_report["expansion_errors"].append(str(exc))
        return fixture_report

    fixture_id = _fixture_id(simir, fixture_path)
    fixture_report["fixture_id"] = fixture_id
    fixture_report["has_motion"] = _has_node_motion(simir)
    if not fixture_report["has_motion"]:
        return fixture_report

    expansion = expand_motion_snapshots(simir)
    fixture_report["expansion"] = expansion.to_dict()
    fixture_report["expansion_errors"] = list(expansion.errors)
    if not expansion.success:
        return fixture_report

    adapter = HfssPyaedtAdapter()
    for snapshot in expansion.snapshots:
        fixture_report["snapshots"].append(_validate_snapshot(fixture_id, snapshot, adapter, output_dir))
    return fixture_report


def _validate_snapshot(fixture_id: str, snapshot: Any, adapter: HfssPyaedtAdapter, output_dir: Path) -> Dict[str, Any]:
    metadata = snapshot.simir.get("metadata") if isinstance(snapshot.simir.get("metadata"), Mapping) else {}
    snapshot_id = str(metadata.get("id") or "snapshot")
    snapshot_dir = output_dir / _safe_name(fixture_id) / _safe_name(snapshot_id)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_input_path = snapshot_dir / "snapshot.simir.yaml"
    write_yaml(snapshot_input_path, snapshot.simir, overwrite=True)

    result: Dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "time": dict(snapshot.time),
        "moved_nodes": list(snapshot.moved_nodes),
        "policy_checks": dict(getattr(snapshot, "policy_checks", {}) or {}),
        "simir_path": str(snapshot_input_path),
        "success": True,
        "errors": list(snapshot.validation_errors),
        "translation_status": "not_attempted",
        "loss_codes": [],
        "artifacts": [],
        "artifact_checks": [],
        "artifact_failures": [],
    }
    motion_snapshot_metadata = metadata.get("motion_snapshot") if isinstance(metadata.get("motion_snapshot"), Mapping) else {}
    if motion_snapshot_metadata:
        result["motion_policy"] = {
            "interpolation_policy": motion_snapshot_metadata.get("interpolation_policy"),
            "relation_policy": motion_snapshot_metadata.get("relation_policy"),
            "relation_check_count": motion_snapshot_metadata.get("relation_check_count"),
            "motion_sensitive_relation_count": motion_snapshot_metadata.get("motion_sensitive_relation_count"),
            "strict_relation_kinds": motion_snapshot_metadata.get("strict_relation_kinds", []),
        }
    if snapshot.validation_errors:
        result["success"] = False
        return result

    try:
        translation = adapter.translate(snapshot.simir, snapshot_dir / "hfss_pyaedt")
    except Exception as exc:
        result["success"] = False
        result["translation_status"] = "translation_exception"
        result["errors"].append(str(exc))
        result["exception"] = traceback.format_exc()
        return result

    result["translation_status"] = "translated" if translation.success else "translation_failed"
    result["translation_success"] = bool(translation.success)
    result["losses"] = [loss.to_dict() for loss in translation.losses]
    result["loss_codes"] = [loss.code for loss in translation.losses]
    result["artifacts"] = [artifact.to_dict() for artifact in translation.artifacts]

    if "unsupported_node_motion" in result["loss_codes"]:
        result["errors"].append("Expanded static snapshot still produced unsupported_node_motion.")

    artifact_checks = validate_adapter_artifacts(translation.artifacts, adapter_id=adapter.capability.adapter_id, load_sionna_scene=False)
    result["artifact_checks"] = artifact_checks
    result["artifact_failures"] = [
        {
            "fixture_id": fixture_id,
            "snapshot_id": snapshot_id,
            "adapter_id": adapter.capability.adapter_id,
            "artifact": check.get("path"),
            "error": check.get("message"),
        }
        for check in artifact_checks
        if not check.get("success")
    ]
    result["success"] = bool(translation.success) and not result["errors"] and not result["artifact_failures"]
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = read_yaml(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping in {path}")
    return payload


def _fixture_id(simir: Mapping[str, Any], path: Path) -> str:
    metadata = simir.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("id"):
        return str(metadata["id"])
    return path.stem


def _has_node_motion(simir: Mapping[str, Any]) -> bool:
    for node in simir.get("nodes", []) or []:
        if isinstance(node, Mapping) and isinstance(node.get("motion"), Mapping) and node.get("motion"):
            return True
    return False


def _safe_clean_output_dir(output_dir: Path) -> None:
    resolved = Path(output_dir).resolve()
    tmp_root = (REPO_ROOT / "tmp").resolve()
    if not _is_relative_to(resolved, tmp_root):
        raise ValueError(f"Refusing to clean motion snapshot batch output outside repo tmp/: {output_dir}")
    shutil.rmtree(output_dir)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _safe_name(value: str) -> str:
    name = "".join(char if char.isalnum() or char in "._-" else "_" for char in str(value)).strip("._")
    return name or "snapshot"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate motion-expanded SimIR snapshots through translate-only HFSS artifacts.")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    report = run_motion_snapshot_batch_validation(
        fixtures_dir=args.fixtures_dir,
        output_dir=args.output_dir,
        report_path=args.report,
    )
    print(dump_yaml(report), end="")
    return 0 if report.get("success") else 2


if __name__ == "__main__":
    raise SystemExit(main())
