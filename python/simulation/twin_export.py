"""Digital Twin Export Layer — INT-1 from the MetaClaw research plan.

Bridges unit-cell canonical IR and scene IR into a unified deployment-ready
YAML record that can later export to OpenUSD or other twin formats.

A digital twin record captures:
  - Room geometry and materials
  - Mounted surface instances (RIS, metasurface panels)
  - TX/RX devices with their configurations
  - Coverage and propagation snapshots
  - Links back to canonical IR and provenance

Usage::

    from twin_export import build_twin_record, export_twin_yaml

    twin = build_twin_record(scene_ir_ops, skill_records=[skill_json])
    export_twin_yaml(twin, "output/office_twin.yaml")
"""

from __future__ import annotations

import copy
from metaclaw_core.yaml_io import dumps, read_yaml, write_yaml
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from scene_ir import (
    WALL_MATERIALS,
    compute_analytical_path_gain,
    compute_coverage_map,
    extract_scene_params,
    validate_scene_ir,
)

# ---------------------------------------------------------------------------
# Schema version for twin records
# ---------------------------------------------------------------------------
TWIN_SCHEMA_VERSION = "0.2.0"


# ---------------------------------------------------------------------------
# Surface Instance — a mounted metasurface in a scene
# ---------------------------------------------------------------------------

def _build_surface_instance(
    ris_op: Dict[str, Any],
    skill: Optional[Dict[str, Any]] = None,
    *,
    instance_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a surface_instance record from a scene IR RIS op and optional skill.

    A surface_instance bridges the unit-cell design (canonical IR) with
    the room-scale deployment (scene IR).
    """
    inst_id = instance_id or f"si_{uuid.uuid4().hex[:8]}"
    pos = ris_op.get("pos", [0, 0, 0])
    normal = ris_op.get("normal", [0, 1, 0])
    rows = ris_op.get("rows", 8)
    cols = ris_op.get("cols", 8)

    inst: Dict[str, Any] = {
        "instance_id": inst_id,
        "type": "ris",
        "position_m": list(pos),
        "normal": list(normal),
        "rows": rows,
        "cols": cols,
        "n_elements": rows * cols,
    }

    # Infer mounting surface from position
    inst["mounting_surface"] = _infer_mounting_surface(pos, normal)

    # Phase profile if present
    if "phase_profile_deg" in ris_op:
        inst["phase_profile_deg"] = ris_op["phase_profile_deg"]

    # Link to canonical IR skill
    if skill:
        canonical = skill.get("canonical") or skill.get("canonical_ir") or {}
        inst["skill_ref"] = skill.get("key") or skill.get("skill_key") or "unknown"
        uc = canonical.get("unit_cell", {})
        if uc:
            inst["unit_cell"] = {
                "width_mm": uc.get("width_mm"),
                "height_mm": uc.get("height_mm"),
                "pattern": canonical.get("pattern", "patch"),
            }
        freq = canonical.get("frequency", {})
        if freq:
            inst["frequency"] = {
                "center_ghz": freq.get("center_ghz"),
                "bandwidth_ghz": freq.get("bandwidth_ghz"),
            }
        fab = canonical.get("fabrication", {})
        if fab:
            inst["fabrication"] = {
                "process": fab.get("process"),
                "substrate": fab.get("substrate"),
                "tolerance_mm": fab.get("tolerance_mm"),
            }

    return inst


def _infer_mounting_surface(pos: List[float], normal: List[float]) -> str:
    """Infer wall/ceiling/floor from position and normal vector."""
    nx, ny, nz = (normal + [0, 0, 0])[:3]
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if az > ax and az > ay:
        return "ceiling" if nz < 0 else "floor"
    if ay > ax:
        return "south" if ny > 0 else "north"
    return "west" if nx > 0 else "east"


# ---------------------------------------------------------------------------
# Device records — TX and RX in the scene
# ---------------------------------------------------------------------------

def _build_device(op: Dict[str, Any], *, device_id: Optional[str] = None) -> Dict[str, Any]:
    """Build a device record from a scene IR TX or RX op."""
    dev_id = device_id or f"dev_{uuid.uuid4().hex[:8]}"
    return {
        "device_id": dev_id,
        "role": op.get("op", "tx"),
        "position_m": list(op.get("pos", [0, 0, 0])),
        "power_dbm": op.get("power_dbm"),
        "gain_dbi": op.get("gain_dbi"),
        "antenna_type": op.get("antenna_type", "omni"),
        "label": op.get("label", ""),
    }


# ---------------------------------------------------------------------------
# Room / environment record
# ---------------------------------------------------------------------------

def _build_environment(ops: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract environment record from scene IR ops."""
    room_op = next((o for o in ops if o.get("op") == "room"), None)
    freq_op = next((o for o in ops if o.get("op") == "frequency"), None)
    obstacles = [o for o in ops if o.get("op") == "obstacle"]

    env: Dict[str, Any] = {
        "type": "indoor",
    }

    if room_op:
        env["room"] = {
            "width_m": room_op.get("width_m", 10),
            "length_m": room_op.get("length_m", 8),
            "height_m": room_op.get("height_m", 3),
            "wall_material": room_op.get("wall_material", "concrete"),
            "floor_material": room_op.get("floor_material", "concrete"),
            "ceiling_material": room_op.get("ceiling_material", "ceiling_tile"),
        }
        # Volume and floor area
        w, l, h = env["room"]["width_m"], env["room"]["length_m"], env["room"]["height_m"]
        env["room"]["floor_area_m2"] = round(w * l, 2)
        env["room"]["volume_m3"] = round(w * l * h, 2)

    if freq_op:
        env["frequency"] = {
            "center_ghz": freq_op.get("center_ghz"),
            "bandwidth_ghz": freq_op.get("bandwidth_ghz"),
        }

    if obstacles:
        env["obstacles"] = [
            {
                "type": o.get("otype", "desk"),
                "position_m": list(o.get("pos", [0, 0, 0])),
                "size_m": list(o.get("size", [1, 1, 1])),
                "material": o.get("material", "wood"),
            }
            for o in obstacles
        ]

    return env


# ---------------------------------------------------------------------------
# Propagation snapshot — frozen coverage + path gain data
# ---------------------------------------------------------------------------

def _build_propagation_snapshot(
    params: Dict[str, Any],
    *,
    grid_step_m: float = 0.5,
) -> Dict[str, Any]:
    """Compute and freeze propagation data at the current configuration."""
    snapshot: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "grid_step_m": grid_step_m,
    }

    try:
        path_gain = compute_analytical_path_gain(params)
        snapshot["path_gain"] = path_gain
    except Exception as e:
        snapshot["path_gain_error"] = str(e)

    try:
        coverage = compute_coverage_map(params, grid_step_m=grid_step_m)
        snapshot["coverage"] = {
            "grid_shape": [coverage.get("n_x", 0), coverage.get("n_y", 0)],
            "bounds_m": coverage.get("bounds_m"),
            "coverage_above_minus70_pct": coverage.get("coverage_above_minus70_pct", 0),
            "mean_power_dbm": coverage.get("mean_power_dbm"),
            "min_power_dbm": coverage.get("min_power_dbm"),
            "max_power_dbm": coverage.get("max_power_dbm"),
            # Grid data can be large; include summary stats only
        }
    except Exception as e:
        snapshot["coverage_error"] = str(e)

    return snapshot


# ---------------------------------------------------------------------------
# Build the full twin record
# ---------------------------------------------------------------------------

def build_twin_record(
    scene_ir_ops: List[Dict[str, Any]],
    *,
    skill_records: Optional[List[Dict[str, Any]]] = None,
    twin_id: Optional[str] = None,
    label: str = "",
    include_propagation: bool = True,
    grid_step_m: float = 0.5,
) -> Dict[str, Any]:
    """Build a complete digital twin record from scene IR and optional skills.

    Args:
        scene_ir_ops: Scene IR operations list
        skill_records: Optional skill mappings to link RIS instances to designs
        twin_id: Optional explicit twin ID
        label: Human-readable label
        include_propagation: Whether to compute and attach propagation snapshot
        grid_step_m: Grid resolution for coverage map

    Returns:
        A digital twin YAML record with environment, devices, surfaces,
        and optional propagation snapshot.
    """
    tid = twin_id or f"twin_{uuid.uuid4().hex[:12]}"
    skills = skill_records or []

    # Validate scene IR first
    errors = validate_scene_ir(scene_ir_ops)
    if errors:
        return {
            "twin_id": tid,
            "schema_version": TWIN_SCHEMA_VERSION,
            "valid": False,
            "errors": errors,
        }

    # Extract params for computations
    params = extract_scene_params(scene_ir_ops)

    # Build sub-records
    environment = _build_environment(scene_ir_ops)

    # Devices
    tx_ops = [o for o in scene_ir_ops if o.get("op") == "tx"]
    rx_ops = [o for o in scene_ir_ops if o.get("op") == "rx"]
    devices = [_build_device(o) for o in tx_ops + rx_ops]

    # Surface instances (RIS panels)
    ris_ops = [o for o in scene_ir_ops if o.get("op") == "ris"]
    surface_instances = []
    for i, ris_op in enumerate(ris_ops):
        # Try to match with a skill record
        matching_skill = skills[i] if i < len(skills) else None
        si = _build_surface_instance(ris_op, matching_skill)
        surface_instances.append(si)

    # Propagation snapshot
    propagation = None
    if include_propagation:
        propagation = _build_propagation_snapshot(params, grid_step_m=grid_step_m)

    twin: Dict[str, Any] = {
        "twin_id": tid,
        "schema_version": TWIN_SCHEMA_VERSION,
        "label": label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "valid": True,
        "environment": environment,
        "devices": devices,
        "surface_instances": surface_instances,
        "deployment": {
            "n_surfaces": len(surface_instances),
            "n_devices": len(devices),
            "total_ris_elements": sum(si.get("n_elements", 0) for si in surface_instances),
        },
    }

    if propagation:
        twin["propagation_snapshot"] = propagation

    # Provenance links
    twin["provenance"] = {
        "scene_ir_ops_count": len(scene_ir_ops),
        "skill_refs": [s.get("key") or s.get("skill_key") for s in skills if s],
        "generator": "metaclaw.twin_export",
        "generator_version": TWIN_SCHEMA_VERSION,
    }

    return twin


# ---------------------------------------------------------------------------
# Export functions
# ---------------------------------------------------------------------------

def export_twin_yaml(
    twin: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write a twin record to a readable YAML file.

    Returns:
        Path to the written file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(out, twin, overwrite=True)
    return out


# Compatibility import only; destinations must use .yaml/.yml.
export_twin_json = export_twin_yaml


def export_twin_summary(twin: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a compact summary of a twin record for UI display."""
    env = twin.get("environment", {})
    room = env.get("room", {})
    deploy = twin.get("deployment", {})
    prop = twin.get("propagation_snapshot", {})
    cov = prop.get("coverage", {})

    return {
        "twin_id": twin.get("twin_id"),
        "label": twin.get("label", ""),
        "valid": twin.get("valid", False),
        "room_area_m2": room.get("floor_area_m2"),
        "n_devices": deploy.get("n_devices", 0),
        "n_surfaces": deploy.get("n_surfaces", 0),
        "total_ris_elements": deploy.get("total_ris_elements", 0),
        "coverage_pct": cov.get("coverage_above_minus70_pct"),
        "mean_power_dbm": cov.get("mean_power_dbm"),
        "created_at": twin.get("created_at"),
    }


def merge_twin_snapshots(
    base_twin: Dict[str, Any],
    new_snapshot: Dict[str, Any],
    *,
    label: str = "",
) -> Dict[str, Any]:
    """Add a new propagation snapshot to a twin's history.

    Keeps the latest snapshot as `propagation_snapshot` and archives
    the previous one in `propagation_history`.
    """
    merged = copy.deepcopy(base_twin)

    # Archive current snapshot
    if "propagation_snapshot" in merged:
        history = merged.setdefault("propagation_history", [])
        old = merged.pop("propagation_snapshot")
        old["archived_label"] = label or f"snapshot_{len(history)}"
        history.append(old)

    merged["propagation_snapshot"] = new_snapshot
    merged["last_updated"] = datetime.now(timezone.utc).isoformat()
    return merged


# ---------------------------------------------------------------------------
# Diff / comparison between twin states
# ---------------------------------------------------------------------------

def compare_twin_states(
    twin_a: Dict[str, Any],
    twin_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare two twin records or snapshots and highlight differences."""
    diff: Dict[str, Any] = {
        "twin_a_id": twin_a.get("twin_id"),
        "twin_b_id": twin_b.get("twin_id"),
    }

    # Compare deployment
    da = twin_a.get("deployment", {})
    db = twin_b.get("deployment", {})
    diff["deployment_delta"] = {
        k: {"a": da.get(k), "b": db.get(k), "delta": (db.get(k, 0) or 0) - (da.get(k, 0) or 0)}
        for k in set(list(da.keys()) + list(db.keys()))
    }

    # Compare coverage
    pa = twin_a.get("propagation_snapshot", {}).get("coverage", {})
    pb = twin_b.get("propagation_snapshot", {}).get("coverage", {})
    cov_a = pa.get("coverage_above_minus70_pct", 0) or 0
    cov_b = pb.get("coverage_above_minus70_pct", 0) or 0
    mean_a = pa.get("mean_power_dbm", -100) or -100
    mean_b = pb.get("mean_power_dbm", -100) or -100

    diff["coverage_delta"] = {
        "coverage_pct": {"a": cov_a, "b": cov_b, "delta": round(cov_b - cov_a, 2)},
        "mean_power_dbm": {"a": mean_a, "b": mean_b, "delta": round(mean_b - mean_a, 2)},
    }

    # Compare surface instances
    si_a = twin_a.get("surface_instances", [])
    si_b = twin_b.get("surface_instances", [])
    diff["surface_count"] = {"a": len(si_a), "b": len(si_b)}

    return diff


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="MetaClaw Digital Twin Export")
    parser.add_argument("scene_yaml", help="Scene IR YAML file (legacy flow mappings are readable)")
    parser.add_argument("--skills", nargs="*", help="Skill YAML files to link")
    parser.add_argument("--output", "-o", default="twin_output.yaml", help="Output path")
    parser.add_argument("--label", default="", help="Twin label")
    parser.add_argument("--no-propagation", action="store_true", help="Skip propagation computation")
    parser.add_argument("--grid-step", type=float, default=0.5, help="Coverage grid step (m)")
    args = parser.parse_args()

    # Load scene IR
    scene_data = read_yaml(args.scene_yaml)
    ops = scene_data if isinstance(scene_data, list) else scene_data.get("ops", scene_data.get("scene_ir", []))

    # Load skills
    skills = []
    if args.skills:
        for sp in args.skills:
            skills.append(read_yaml(sp))

    twin = build_twin_record(
        ops,
        skill_records=skills,
        label=args.label,
        include_propagation=not args.no_propagation,
        grid_step_m=args.grid_step,
    )

    out = export_twin_yaml(twin, args.output)
    summary = export_twin_summary(twin)
    print(f"Twin exported to {out}", file=__import__("sys").stderr)
    print(dumps(summary))


if __name__ == "__main__":
    main()
