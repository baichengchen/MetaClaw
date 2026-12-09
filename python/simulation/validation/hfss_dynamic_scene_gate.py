from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from metaclaw_core.yaml_io import dumps as dump_yaml, read_yaml
from simulation.validation.report_storage import canonical_report_path, preferred_report_path, read_report, write_report
from typing import Any, Dict, List, Mapping, Optional, Sequence


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from validation import hfss_generated_runner_smoke as generated_smoke


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MOTION_BATCH_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "motion_snapshot_batch_latest.yaml"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_dynamic_scene_live_gate_latest.yaml"
DEFAULT_MAX_REPORT_AGE_SECONDS = 24 * 60 * 60
EXPECTED_INTERPOLATION_POLICY = "explicit_samples_only"
EXPECTED_RELATION_POLICY = "preserve_strict_relation_offsets"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def run_hfss_dynamic_scene_live_gate(
    *,
    motion_report_path: Path = DEFAULT_MOTION_BATCH_REPORT_PATH,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    max_report_age_seconds: int = DEFAULT_MAX_REPORT_AGE_SECONDS,
    version: Optional[str] = None,
    check_processes: bool = True,
    allow_existing_hfss: bool = False,
    mesh_manifest_path: Optional[Path] = None,
    require_mesh_policy_manifest: bool = False,
    allow_mesh_policy_warnings: bool = False,
    mesh_policy_review_note: str = "",
) -> Dict[str, Any]:
    """Verify that a dynamic-scene HFSS live solve is allowed to launch.

    This gate is intentionally no-launch. It validates the persisted motion
    snapshot batch report, checks for existing HFSS/AEDT processes, and runs the
    PyAEDT ``available_license_feature`` probe for ``electronics_desktop``. A
    live runner can call this function immediately before launch and refuse if
    ``ready`` is false.
    """

    motion_report_path = preferred_report_path(motion_report_path)
    report: Dict[str, Any] = {
        "success": False,
        "ready": False,
        "status": "started",
        "created_at": _now_iso(),
        "tool": "hfss_dynamic_scene_live_gate",
        "mode": "no_launch_gate",
        "motion_report_path": str(motion_report_path),
        "max_report_age_seconds": int(max_report_age_seconds),
        "version": str(version or ""),
        "check_processes": bool(check_processes),
        "allow_existing_hfss": bool(allow_existing_hfss),
        "mesh_manifest_path": str(mesh_manifest_path or ""),
        "require_mesh_policy_manifest": bool(require_mesh_policy_manifest),
        "allow_mesh_policy_warnings": bool(allow_mesh_policy_warnings),
        "mesh_policy_review_note_audit": generated_smoke._review_note_report_metadata(mesh_policy_review_note),
        "execution": {"attempted": False, "reason": "gate_only_no_launch"},
        "motion_snapshot_gate": {},
        "process_gate": {},
        "license_gate": {},
        "mesh_policy_gate": {},
        "blockers": [],
        "warnings": [],
    }

    motion_gate = _motion_snapshot_gate(motion_report_path, max_report_age_seconds=max_report_age_seconds)
    process_gate = _process_gate(check_processes=check_processes, allow_existing_hfss=allow_existing_hfss)
    license_gate = _license_gate(version=version)
    mesh_policy_gate = _mesh_policy_gate(
        mesh_manifest_path,
        require_manifest=require_mesh_policy_manifest,
        allow_mesh_policy_warnings=allow_mesh_policy_warnings,
        mesh_policy_review_note=mesh_policy_review_note,
    )
    report["motion_snapshot_gate"] = motion_gate
    report["process_gate"] = process_gate
    report["license_gate"] = license_gate
    report["mesh_policy_gate"] = mesh_policy_gate
    report["warnings"] = [
        *motion_gate.get("warnings", []),
        *process_gate.get("warnings", []),
        *license_gate.get("warnings", []),
        *mesh_policy_gate.get("warnings", []),
    ]
    report["blockers"] = [
        *motion_gate.get("blockers", []),
        *process_gate.get("blockers", []),
        *license_gate.get("blockers", []),
        *mesh_policy_gate.get("blockers", []),
    ]
    report["ready"] = not report["blockers"]
    report["success"] = bool(report["ready"])
    report["status"] = "live_preflight_ready" if report["ready"] else "live_preflight_blocked"
    report["message"] = (
        "Dynamic-scene HFSS live solve gate passed; no AEDT process was launched by the gate."
        if report["ready"]
        else "Dynamic-scene HFSS live solve gate blocked launch before AEDT was started."
    )
    return _finalize_report(report, report_path)


def _mesh_policy_gate(
    manifest_path: Optional[Path],
    *,
    require_manifest: bool,
    allow_mesh_policy_warnings: bool,
    mesh_policy_review_note: str,
) -> Dict[str, Any]:
    manifest_text = str(manifest_path or "").strip()
    gate: Dict[str, Any] = {
        "checked": False,
        "ready": True,
        "required": bool(require_manifest),
        "manifest_path": manifest_text,
        "allow_mesh_policy_warnings": bool(allow_mesh_policy_warnings),
        "review_note_present": bool(str(mesh_policy_review_note or "").strip()),
        "recommendation_count": 0,
        "recommendations": [],
        "blockers": [],
        "warnings": [],
        "message": "",
    }
    if not manifest_text:
        if require_manifest:
            gate["ready"] = False
            gate["blockers"].append(
                _blocker(
                    "hfss_mesh_policy_manifest_required",
                    "A generated HFSS manifest is required before automatic dynamic-scene live launch.",
                )
            )
            gate["message"] = "HFSS mesh-policy manifest is required but no manifest path was supplied."
        else:
            gate["message"] = "No HFSS manifest path was supplied; mesh-policy recommendations were not checked."
        return gate

    path = Path(manifest_text)
    gate["manifest_path"] = str(path)
    if not path.is_file():
        gate["ready"] = False
        gate["blockers"].append(
            _blocker(
                "hfss_mesh_policy_manifest_missing",
                "The supplied HFSS manifest path does not exist.",
                path=str(path),
            )
        )
        gate["message"] = "HFSS mesh-policy manifest could not be found."
        return gate

    manifest = _read_json_report(path, native=True)
    if manifest.get("read_error"):
        gate["ready"] = False
        gate["blockers"].append(
            _blocker(
                "hfss_mesh_policy_manifest_unreadable",
                "The supplied HFSS manifest could not be read.",
                path=str(path),
                error=manifest.get("read_error"),
            )
        )
        gate["message"] = "HFSS mesh-policy manifest could not be parsed."
        return gate

    manifest_gate = generated_smoke._mesh_policy_launch_gate(
        manifest,
        allow_mesh_policy_warnings=allow_mesh_policy_warnings,
        mesh_policy_review_note=mesh_policy_review_note,
    )
    manifest_gate["required"] = bool(require_manifest)
    manifest_gate["manifest_path"] = str(path)
    manifest_gate["warnings"] = list(manifest_gate.get("warnings", []))
    return manifest_gate


def _motion_snapshot_gate(path: Path, *, max_report_age_seconds: int) -> Dict[str, Any]:
    path = preferred_report_path(path)
    gate: Dict[str, Any] = {
        "ready": False,
        "report_path": str(path),
        "max_report_age_seconds": int(max_report_age_seconds),
        "blockers": [],
        "warnings": [],
        "snapshot_count": 0,
        "translated_snapshot_count": 0,
        "policy_checked_snapshot_count": 0,
        "strict_relation_check_count": 0,
        "motion_sensitive_relation_count": 0,
    }
    report = _read_json_report(path)
    if report.get("read_error"):
        gate["blockers"].append(
            _blocker(
                "motion_snapshot_batch_report_unreadable",
                "The motion snapshot batch report could not be read.",
                error=report.get("read_error"),
                path=str(path),
            )
        )
        return gate
    if not report:
        gate["blockers"].append(
            _blocker(
                "motion_snapshot_batch_report_missing",
                "No motion snapshot batch report exists for the dynamic scene.",
                path=str(path),
            )
        )
        return gate

    gate["created_at"] = str(report.get("created_at") or "")
    gate["status"] = str(report.get("status") or "")
    gate["report_success"] = bool(report.get("success"))
    age = _report_age_seconds(str(report.get("created_at") or ""))
    gate["report_age_seconds"] = age
    if age is None:
        gate["blockers"].append(
            _blocker(
                "motion_snapshot_batch_report_timestamp_invalid",
                "Motion snapshot batch report is missing a parseable created_at timestamp.",
                created_at=gate["created_at"],
            )
        )
    elif age > max_report_age_seconds:
        gate["blockers"].append(
            _blocker(
                "motion_snapshot_batch_report_stale",
                "Motion snapshot batch report is older than the live-launch freshness window.",
                report_age_seconds=age,
                max_report_age_seconds=int(max_report_age_seconds),
            )
        )

    snapshot_count = _safe_int(report.get("snapshot_count"))
    translated_count = _safe_int(report.get("translated_snapshot_count"))
    gate["snapshot_count"] = snapshot_count
    gate["translated_snapshot_count"] = translated_count
    if not report.get("success") or report.get("status") != "completed":
        gate["blockers"].append(
            _blocker(
                "motion_snapshot_batch_report_not_green",
                "Motion snapshot batch report is not a completed green report.",
                status=report.get("status"),
                success=bool(report.get("success")),
            )
        )
    if snapshot_count <= 0:
        gate["blockers"].append(
            _blocker("motion_snapshot_batch_empty", "Motion snapshot batch report contains no snapshots.")
        )
    if snapshot_count != translated_count:
        gate["blockers"].append(
            _blocker(
                "motion_snapshot_batch_not_fully_translated",
                "Not every motion-expanded snapshot translated successfully.",
                snapshot_count=snapshot_count,
                translated_snapshot_count=translated_count,
            )
        )

    for key, reason in (
        ("failed_snapshots", "motion_snapshot_batch_failed_snapshots"),
        ("artifact_failures", "motion_snapshot_batch_artifact_failures"),
        ("expansion_errors", "motion_snapshot_batch_expansion_errors"),
    ):
        items = _as_list(report.get(key))
        if items:
            gate["blockers"].append(
                _blocker(
                    reason,
                    f"Motion snapshot batch report contains {key.replace('_', ' ')}.",
                    count=len(items),
                )
            )

    policy_blockers = _motion_policy_blockers(report)
    gate["blockers"].extend(policy_blockers["blockers"])
    gate.update({key: value for key, value in policy_blockers.items() if key != "blockers"})
    gate["ready"] = not gate["blockers"]
    gate["message"] = (
        "Motion snapshot batch report is green and policy-checked for dynamic-scene launch."
        if gate["ready"]
        else "Motion snapshot batch report blocks dynamic-scene launch."
    )
    return gate


def _motion_policy_blockers(report: Mapping[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "blockers": [],
        "policy_checked_snapshot_count": 0,
        "strict_relation_check_count": 0,
        "motion_sensitive_relation_count": 0,
    }
    for fixture_index, fixture in enumerate(_as_list(report.get("fixtures"))):
        if not isinstance(fixture, Mapping):
            continue
        for snapshot_index, snapshot in enumerate(_as_list(fixture.get("snapshots"))):
            if not isinstance(snapshot, Mapping):
                continue
            snapshot_label = f"fixtures[{fixture_index}].snapshots[{snapshot_index}]"
            if not snapshot.get("success") or snapshot.get("translation_status") != "translated":
                result["blockers"].append(
                    _blocker(
                        "motion_snapshot_not_green",
                        "A motion snapshot is not green and translated.",
                        path=snapshot_label,
                        snapshot_id=snapshot.get("snapshot_id"),
                    )
                )
                continue
            policy = _policy_payload(snapshot)
            if not policy:
                result["blockers"].append(
                    _blocker(
                        "motion_snapshot_policy_missing",
                        "A motion snapshot lacks persisted relation/interpolation policy evidence.",
                        path=snapshot_label,
                        snapshot_id=snapshot.get("snapshot_id"),
                    )
                )
                continue
            interpolation_policy = str(policy.get("interpolation_policy") or "")
            relation_policy = str(policy.get("relation_policy") or "")
            relation_count = _safe_int(policy.get("relation_check_count"))
            motion_sensitive_count = _safe_int(policy.get("motion_sensitive_relation_count"))
            if interpolation_policy != EXPECTED_INTERPOLATION_POLICY:
                result["blockers"].append(
                    _blocker(
                        "motion_snapshot_interpolation_policy_not_explicit",
                        "A motion snapshot was not validated with explicit sampled-time interpolation policy.",
                        path=snapshot_label,
                        snapshot_id=snapshot.get("snapshot_id"),
                        interpolation_policy=interpolation_policy,
                    )
                )
            if relation_policy != EXPECTED_RELATION_POLICY:
                result["blockers"].append(
                    _blocker(
                        "motion_snapshot_relation_policy_not_strict",
                        "A motion snapshot was not validated with strict relative relation preservation.",
                        path=snapshot_label,
                        snapshot_id=snapshot.get("snapshot_id"),
                        relation_policy=relation_policy,
                    )
                )
            if relation_count <= 0:
                result["blockers"].append(
                    _blocker(
                        "motion_snapshot_relation_checks_missing",
                        "A dynamic motion snapshot has no strict relation checks.",
                        path=snapshot_label,
                        snapshot_id=snapshot.get("snapshot_id"),
                    )
                )
            result["policy_checked_snapshot_count"] += 1
            result["strict_relation_check_count"] += relation_count
            result["motion_sensitive_relation_count"] += motion_sensitive_count
    return result


def _process_gate(*, check_processes: bool, allow_existing_hfss: bool) -> Dict[str, Any]:
    gate: Dict[str, Any] = {
        "ready": False,
        "checked": bool(check_processes),
        "allow_existing_hfss": bool(allow_existing_hfss),
        "processes": [],
        "process_count": 0,
        "blockers": [],
        "warnings": [],
    }
    if not check_processes:
        gate["blockers"].append(
            _blocker(
                "hfss_process_check_disabled",
                "HFSS/AEDT process checks must run before automatic dynamic-scene live launch.",
            )
        )
        gate["message"] = "Process gate was disabled and blocks automatic launch."
        return gate

    processes = generated_smoke._hfss_processes()
    errors = generated_smoke._process_probe_errors(processes)
    gate["processes"] = processes
    gate["process_count"] = len([process for process in processes if not generated_smoke._process_probe_errors([process])])
    if errors:
        gate["blockers"].append(
            _blocker(
                "hfss_process_probe_failed",
                "HFSS/AEDT process inspection failed before launch.",
                errors=errors,
            )
        )
    elif processes and not allow_existing_hfss:
        gate["blockers"].append(
            _blocker(
                "existing_hfss_processes",
                "Existing HFSS/AEDT processes were detected before dynamic-scene launch.",
                process_count=gate["process_count"],
            )
        )
    gate["ready"] = not gate["blockers"]
    gate["message"] = (
        "No HFSS/AEDT process blockers were detected."
        if gate["ready"]
        else "HFSS/AEDT process gate blocks dynamic-scene launch."
    )
    return gate


def _license_gate(*, version: Optional[str]) -> Dict[str, Any]:
    gate: Dict[str, Any] = {
        "ready": False,
        "feature": "electronics_desktop",
        "version": str(version or ""),
        "blockers": [],
        "warnings": [],
    }
    diagnostics = generated_smoke._aedt_installation_diagnostics()
    installed_versions = diagnostics.get("installed_versions") if isinstance(diagnostics.get("installed_versions"), Mapping) else {}
    selected = generated_smoke._select_aedt_installation(str(version or ""), installed_versions, diagnostics)
    probe = generated_smoke._license_feature_probe(selected)
    gate["aedt_installation_diagnostics"] = diagnostics
    gate["selected_aedt"] = selected
    gate["probe"] = probe
    available_count = _coerce_int(probe.get("available_count"))
    gate["available_count"] = available_count

    if not selected.get("install_path"):
        gate["blockers"].append(
            _blocker(
                "aedt_installation_not_selected",
                "No local AEDT installation was selected for the dynamic-scene live gate.",
                selected_aedt=selected,
            )
        )
    if selected.get("install_path") and not selected.get("ansysedt_executable"):
        gate["blockers"].append(
            _blocker(
                "ansysedt_executable_missing",
                "Selected AEDT installation does not expose ansysedt.exe.",
                selected_aedt=selected,
            )
        )
    if not probe.get("completed"):
        gate["blockers"].append(
            _blocker(
                "license_feature_probe_failed",
                "PyAEDT electronics_desktop license feature probe did not complete.",
                probe=probe,
            )
        )
    elif available_count is None:
        gate["blockers"].append(
            _blocker(
                "license_feature_availability_unknown",
                "PyAEDT electronics_desktop license feature probe did not return a numeric available count.",
                probe=probe,
            )
        )
    elif available_count <= 0:
        gate["blockers"].append(
            _blocker(
                "license_feature_unavailable",
                "PyAEDT reported zero available electronics_desktop license features.",
                available_count=available_count,
            )
        )

    gate["ready"] = not gate["blockers"]
    gate["message"] = (
        f"PyAEDT reported {available_count} available electronics_desktop license feature(s)."
        if gate["ready"]
        else "HFSS/AEDT license gate blocks dynamic-scene launch."
    )
    return gate


def _policy_payload(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    policy = snapshot.get("policy_checks")
    if isinstance(policy, Mapping):
        return dict(policy)
    policy = snapshot.get("motion_policy")
    if isinstance(policy, Mapping):
        return dict(policy)
    return {}


def _report_age_seconds(value: str) -> Optional[float]:
    try:
        created = datetime.fromisoformat(value)
    except Exception:
        return None
    now = datetime.now(tz=created.tzinfo) if created.tzinfo is not None else datetime.now()
    return max(0.0, (now - created).total_seconds())


def _read_json_report(path: Path, *, native: bool = False) -> Dict[str, Any]:
    try:
        path = Path(path) if native else preferred_report_path(path)
        if not Path(path).is_file():
            return {}
        payload = read_yaml(path) if native else read_report(path)
        if not isinstance(payload, dict):
            return {"read_error": f"Expected report mapping in {path}"}
        return payload
    except Exception as exc:
        return {"read_error": str(exc)}


def _finalize_report(report: Dict[str, Any], report_path: Optional[Path]) -> Dict[str, Any]:
    sanitized_report = generated_smoke._sanitize_report_for_persistence(report)
    report.clear()
    report.update(sanitized_report)
    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(report_path, report)
    return report


def _blocker(reason: str, message: str, **details: Any) -> Dict[str, Any]:
    result = {"reason": reason, "message": message}
    result.update(details)
    return result


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _coerce_int(value: Any) -> Optional[int]:
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gate dynamic-scene HFSS live solves before AEDT launch.")
    parser.add_argument("--motion-report", type=Path, default=DEFAULT_MOTION_BATCH_REPORT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--max-report-age-seconds", type=int, default=DEFAULT_MAX_REPORT_AGE_SECONDS)
    parser.add_argument("--version", default=None, help="AEDT version, for example 2026.1 or 261.")
    parser.add_argument("--no-process-check", action="store_true")
    parser.add_argument("--allow-existing-hfss", action="store_true")
    parser.add_argument("--mesh-manifest", type=Path, default=None)
    parser.add_argument("--require-mesh-policy-manifest", action="store_true")
    parser.add_argument("--allow-mesh-policy-warnings", action="store_true")
    parser.add_argument("--mesh-policy-review-note", default="")
    args = parser.parse_args(argv)

    report = run_hfss_dynamic_scene_live_gate(
        motion_report_path=args.motion_report,
        report_path=args.report,
        max_report_age_seconds=args.max_report_age_seconds,
        version=args.version,
        check_processes=not args.no_process_check,
        allow_existing_hfss=args.allow_existing_hfss,
        mesh_manifest_path=args.mesh_manifest,
        require_mesh_policy_manifest=args.require_mesh_policy_manifest,
        allow_mesh_policy_warnings=args.allow_mesh_policy_warnings,
        mesh_policy_review_note=args.mesh_policy_review_note,
    )
    print(dump_yaml(report), end="")
    return 0 if report.get("ready") else 2


if __name__ == "__main__":
    raise SystemExit(main())
