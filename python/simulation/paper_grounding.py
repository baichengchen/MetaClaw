"""Ground paper-derived records into deployment- and measurement-aware records."""

from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from canonical_validator import validate_canonical
from touchstone_utils import parse_touchstone, touchstone_summary
from twin_ir import (
    ControlProfile,
    DeploymentConstraints,
    SurfaceInstance,
    attach_surface_instance_to_canonical,
    surface_instance_from_canonical,
)


ARTIFACT_EXTENSIONS: Dict[str, Tuple[str, str]] = {
    ".s1p": ("touchstone", "VNA"),
    ".s2p": ("touchstone", "VNA"),
    ".s3p": ("touchstone", "VNA"),
    ".s4p": ("touchstone", "VNA"),
    ".snp": ("touchstone", "VNA"),
    ".sigmf-meta": ("sigmf", "SDR"),
    ".sigmf-data": ("sigmf", "SDR"),
    ".csv": ("csv_measurement", "logger"),
    ".npy": ("radar_cube", "radar"),
    ".npz": ("radar_cube", "radar"),
    ".mat": ("measurement_tensor", "matlab"),
    ".png": ("measurement_image", "camera"),
    ".jpg": ("measurement_image", "camera"),
    ".jpeg": ("measurement_image", "camera"),
}
PATH_ANCHORS = {"mobilePapers", "papers", "measurements"}


def _extract_canonical(record_or_canonical: Mapping[str, Any]) -> Dict[str, Any]:
    if "canonical" in record_or_canonical and isinstance(record_or_canonical["canonical"], dict):
        return copy.deepcopy(record_or_canonical["canonical"])
    if "canonical_ir" in record_or_canonical and isinstance(record_or_canonical["canonical_ir"], dict):
        return copy.deepcopy(record_or_canonical["canonical_ir"])
    return copy.deepcopy(dict(record_or_canonical))


def _record_value(record: Mapping[str, Any], *keys: str) -> Optional[Any]:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def _portable_ref(path: Union[str, Path]) -> str:
    path_obj = Path(path)
    try:
        resolved = path_obj.resolve()
    except Exception:
        resolved = path_obj
    parts = list(resolved.parts)
    for idx, part in enumerate(parts):
        if part in PATH_ANCHORS:
            return "/".join(parts[idx:])
    if path_obj.name:
        return path_obj.name
    return str(path)


def _infer_mount_surface(canonical: Mapping[str, Any]) -> str:
    deployment = canonical.get("deployment") if isinstance(canonical.get("deployment"), dict) else {}
    mount_surface = str(deployment.get("mounting_surface") or "").strip().lower()
    if mount_surface:
        return mount_surface
    env = str(deployment.get("environment_type") or "").lower()
    if "body" in env or "wearable" in env:
        return "body"
    if "vehicle" in env:
        return "vehicle"
    return "wall"


def _infer_scene_kind(canonical: Mapping[str, Any], mount_surface: str) -> str:
    digital_twin = canonical.get("digital_twin") if isinstance(canonical.get("digital_twin"), dict) else {}
    if digital_twin.get("scene_kind"):
        return str(digital_twin["scene_kind"])
    deployment = canonical.get("deployment") if isinstance(canonical.get("deployment"), dict) else {}
    env = str(deployment.get("environment_type") or "").lower()
    if mount_surface == "body" or "wearable" in env:
        return "body"
    if mount_surface == "vehicle" or "vehicle" in env:
        return "vehicle"
    return "room"


def _infer_rows_cols(canonical: Mapping[str, Any], mount_surface: str) -> Tuple[Optional[int], Optional[int]]:
    digital_twin = canonical.get("digital_twin") if isinstance(canonical.get("digital_twin"), dict) else {}
    surface = digital_twin.get("surface_instance") if isinstance(digital_twin.get("surface_instance"), dict) else {}
    rows = surface.get("rows")
    cols = surface.get("cols")
    if isinstance(rows, int) and rows > 0 and isinstance(cols, int) and cols > 0:
        return rows, cols

    if mount_surface == "body":
        return None, None

    deployment = canonical.get("deployment") if isinstance(canonical.get("deployment"), dict) else {}
    env = str(deployment.get("environment_type") or "").lower()
    freq = canonical.get("frequency") if isinstance(canonical.get("frequency"), dict) else {}
    center_ghz = freq.get("center_ghz")
    if "warehouse" in env or "outdoor" in env:
        return 32, 32
    if isinstance(center_ghz, (int, float)):
        if center_ghz >= 24:
            return 16, 16
        if center_ghz >= 10:
            return 12, 12
    return 8, 8


def _infer_mount_pos(mount_surface: str, scene_kind: str) -> List[float]:
    if scene_kind == "body" or mount_surface == "body":
        return [0.0, 0.0, 0.0]
    if mount_surface == "ceiling":
        return [5.0, 4.0, 2.95]
    if mount_surface == "floor":
        return [5.0, 4.0, 0.05]
    if mount_surface == "vehicle":
        return [1.0, 0.0, 1.5]
    return [5.0, 0.05, 2.0]


def _infer_mount_orientation(mount_surface: str) -> List[float]:
    if mount_surface == "ceiling":
        return [90.0, 0.0, 0.0]
    if mount_surface == "floor":
        return [-90.0, 0.0, 0.0]
    return [0.0, 0.0, 0.0]


def _default_scene_ref(scene_kind: str) -> str:
    return f"{scene_kind}_paper_scene"


def _source_ref(record: Mapping[str, Any], canonical: Mapping[str, Any], override: Optional[str]) -> str:
    if override:
        return override
    provenance = canonical.get("provenance") if isinstance(canonical.get("provenance"), dict) else {}
    candidate = _record_value(record, "key", "paper_file", "paper_title", "label") or provenance.get("paper_source")
    return str(candidate or "paper_record")


def _deployment_constraints(payload: Optional[Mapping[str, Any]], twin_constraints: Mapping[str, Any]) -> Optional[DeploymentConstraints]:
    source = payload or twin_constraints
    if not source:
        return None
    return DeploymentConstraints(
        max_power_w=source.get("max_power_w"),
        max_mass_g=source.get("max_mass_g"),
        max_latency_ms=source.get("max_latency_ms"),
    )


def sim_to_real_delta_report(
    simulation_summary: Mapping[str, Any],
    measurement_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build a compact sim-to-real delta object from comparable summary metrics."""
    delta: Dict[str, Any] = {}

    sim_res = simulation_summary.get("resonance_freq_ghz")
    meas_res = measurement_summary.get("resonance_freq_ghz")
    if isinstance(sim_res, (int, float)) and isinstance(meas_res, (int, float)):
        delta["resonance_freq_error_ghz"] = round(meas_res - sim_res, 6)

    sim_s11 = simulation_summary.get("min_S11_db")
    meas_s11 = measurement_summary.get("min_S11_db")
    if isinstance(sim_s11, (int, float)) and isinstance(meas_s11, (int, float)):
        delta["min_S11_error_db"] = round(meas_s11 - sim_s11, 4)

    sim_s21 = simulation_summary.get("S21_max_db")
    meas_s21 = measurement_summary.get("S21_max_db")
    if isinstance(sim_s21, (int, float)) and isinstance(meas_s21, (int, float)):
        delta["S21_max_error_db"] = round(meas_s21 - sim_s21, 4)

    if delta:
        summary_parts = []
        if "resonance_freq_error_ghz" in delta:
            summary_parts.append(f"resonance {delta['resonance_freq_error_ghz']:+.6f} GHz")
        if "min_S11_error_db" in delta:
            summary_parts.append(f"min S11 {delta['min_S11_error_db']:+.4f} dB")
        if "S21_max_error_db" in delta:
            summary_parts.append(f"S21 max {delta['S21_max_error_db']:+.4f} dB")
        delta["summary"] = ", ".join(summary_parts)
    return delta


def paper_to_twin_record(
    record_or_canonical: Mapping[str, Any],
    *,
    source_ref: Optional[str] = None,
    scene_ref: Optional[str] = None,
    scene_kind: Optional[str] = None,
    mount_surface: Optional[str] = None,
    mount_pos: Optional[Sequence[float]] = None,
    mount_orientation_deg: Optional[Sequence[float]] = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    control_mode: Optional[str] = None,
    controller_ref: Optional[str] = None,
    update_policy: Optional[str] = None,
    retune_interval_ms: Optional[float] = None,
    deployment_constraints: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert a paper-derived record into a deployment-aware twin record."""
    canonical = _extract_canonical(record_or_canonical)
    digital_twin = canonical.get("digital_twin") if isinstance(canonical.get("digital_twin"), dict) else {}
    twin_surface = digital_twin.get("surface_instance") if isinstance(digital_twin.get("surface_instance"), dict) else {}
    twin_control = digital_twin.get("control_profile") if isinstance(digital_twin.get("control_profile"), dict) else {}
    twin_constraints = digital_twin.get("deployment_constraints") if isinstance(digital_twin.get("deployment_constraints"), dict) else {}
    control_loop = canonical.get("control_loop") if isinstance(canonical.get("control_loop"), dict) else {}

    inferred_mount_surface = mount_surface or _infer_mount_surface(canonical)
    inferred_scene_kind = scene_kind or _infer_scene_kind(canonical, inferred_mount_surface)
    inferred_rows, inferred_cols = _infer_rows_cols(canonical, inferred_mount_surface)
    effective_rows = rows if rows is not None else inferred_rows
    effective_cols = cols if cols is not None else inferred_cols

    effective_surface = surface_instance_from_canonical(
        canonical,
        source_ref=_source_ref(record_or_canonical, canonical, source_ref),
        scene_ref=scene_ref or str(digital_twin.get("scene_ref") or _default_scene_ref(inferred_scene_kind)),
        mount_surface=inferred_mount_surface,
        mount_pos=list(mount_pos) if mount_pos is not None else _infer_mount_pos(inferred_mount_surface, inferred_scene_kind),
        mount_orientation_deg=list(mount_orientation_deg) if mount_orientation_deg is not None else _infer_mount_orientation(inferred_mount_surface),
        rows=effective_rows,
        cols=effective_cols,
    )
    if not twin_surface.get("instance_id"):
        effective_surface.instance_id = f"surface_{uuid.uuid4().hex[:6]}"
    if control_mode:
        effective_surface.control_profile.mode = control_mode
    if controller_ref:
        effective_surface.control_profile.controller_ref = controller_ref
    if update_policy:
        effective_surface.control_profile.update_policy = update_policy
    elif not effective_surface.control_profile.update_policy:
        effective_surface.control_profile.update_policy = twin_control.get("update_policy") or control_loop.get("update_policy")
    if retune_interval_ms is not None:
        effective_surface.control_profile.retune_interval_ms = retune_interval_ms
    if deployment_constraints or twin_constraints:
        effective_surface.deployment_constraints = _deployment_constraints(deployment_constraints, twin_constraints)

    enriched = attach_surface_instance_to_canonical(canonical, effective_surface, scene_kind=inferred_scene_kind)
    dt = dict(enriched.get("digital_twin") or {})
    dt.setdefault("twin_format", "metaclaw_twin_v1")
    dt.setdefault("twin_fidelity", "room_scale" if inferred_scene_kind == "room" else inferred_scene_kind)
    dt.setdefault("sync_mode", "static_snapshot")
    enriched["digital_twin"] = dt

    provenance = dict(enriched.get("provenance") or {})
    if not provenance.get("reviewer_notes"):
        provenance["reviewer_notes"] = "Auto-grounded into deployment-aware twin metadata."
    enriched["provenance"] = provenance

    return {
        "canonical": enriched,
        "surface_instance": effective_surface.to_dict(),
        "validation_errors": validate_canonical(enriched),
    }


def _artifact_list(artifacts: Union[str, Path, Mapping[str, Any], Sequence[Union[str, Path, Mapping[str, Any]]]]) -> List[Union[str, Path, Mapping[str, Any]]]:
    if isinstance(artifacts, (str, Path, dict)):
        return [artifacts]
    return list(artifacts)


def _artifact_metadata(artifact: Union[str, Path, Mapping[str, Any]], base_dir: Optional[Union[str, Path]]) -> Dict[str, Any]:
    if isinstance(artifact, Mapping):
        payload = dict(artifact)
        raw_path = payload.get("path") or payload.get("file") or payload.get("ref")
    else:
        payload = {}
        raw_path = artifact

    if raw_path is None:
        raise ValueError("artifact must include a path/ref")

    path = Path(str(raw_path))
    if not path.is_absolute() and base_dir:
        path = Path(base_dir) / path
    ref = _portable_ref(path)
    suffix = path.suffix.lower()
    artifact_type, instrument_type = ARTIFACT_EXTENSIONS.get(suffix, ("file_artifact", "unknown"))

    if str(path).lower().endswith(".sigmf-meta"):
        artifact_type, instrument_type = ("sigmf", "SDR")
    elif str(path).lower().endswith(".sigmf-data"):
        artifact_type, instrument_type = ("sigmf", "SDR")

    if payload.get("artifact_type"):
        artifact_type = str(payload["artifact_type"])
    if payload.get("instrument_type"):
        instrument_type = str(payload["instrument_type"])

    return {
        "path": path,
        "ref": ref,
        "artifact_type": artifact_type,
        "instrument_type": instrument_type,
        "label": payload.get("label"),
        "exists": path.exists(),
    }


def attach_measurement_artifacts(
    record_or_canonical: Mapping[str, Any],
    artifacts: Union[str, Path, Mapping[str, Any], Sequence[Union[str, Path, Mapping[str, Any]]]],
    *,
    base_dir: Optional[Union[str, Path]] = None,
    simulation_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach measurement artifacts to a canonical record and infer simple summaries."""
    canonical = _extract_canonical(record_or_canonical)
    measurement = dict(canonical.get("measurement") or {})
    provenance = dict(canonical.get("provenance") or {})

    artifact_types = set(str(item) for item in measurement.get("artifact_types", []) if item)
    instrument_types = set(str(item) for item in measurement.get("instrument_types", []) if item)
    file_refs = list(str(item) for item in measurement.get("file_refs", []) if item)
    measurement_files = list(str(item) for item in measurement.get("measurement_files", []) if item)
    artifact_summaries = dict(measurement.get("artifact_summaries") or {})
    sim_to_real = provenance.get("sim_to_real_delta")
    sim_to_real_dict = dict(sim_to_real) if isinstance(sim_to_real, dict) else {}

    attached: List[Dict[str, Any]] = []
    for artifact in _artifact_list(artifacts):
        meta = _artifact_metadata(artifact, base_dir)
        ref = meta["ref"]
        artifact_types.add(meta["artifact_type"])
        instrument_types.add(meta["instrument_type"])
        if ref not in file_refs:
            file_refs.append(ref)
        if ref not in measurement_files:
            measurement_files.append(ref)

        summary = None
        if meta["exists"] and meta["artifact_type"] == "touchstone":
            parsed = parse_touchstone(str(meta["path"]))
            summary = touchstone_summary(parsed)
            artifact_summaries[ref] = summary
            if simulation_summary:
                delta = sim_to_real_delta_report(simulation_summary, summary)
                if delta:
                    sim_to_real_dict[ref] = delta

        attached.append(
            {
                "ref": ref,
                "artifact_type": meta["artifact_type"],
                "instrument_type": meta["instrument_type"],
                "exists": meta["exists"],
                "summary": summary,
            }
        )

    measurement["artifact_types"] = sorted(artifact_types)
    measurement["instrument_types"] = sorted(instrument_types)
    measurement["file_refs"] = file_refs
    measurement["measurement_files"] = measurement_files
    measurement["measured"] = bool(measurement_files) or bool(measurement.get("measured"))
    if artifact_summaries:
        measurement["artifact_summaries"] = artifact_summaries
    canonical["measurement"] = measurement

    provenance["measurement_files"] = measurement_files
    provenance["measured"] = measurement["measured"]
    if sim_to_real_dict:
        provenance["sim_to_real_delta"] = sim_to_real_dict
    canonical["provenance"] = provenance

    return {
        "canonical": canonical,
        "attached_artifacts": attached,
        "validation_errors": validate_canonical(canonical),
    }
