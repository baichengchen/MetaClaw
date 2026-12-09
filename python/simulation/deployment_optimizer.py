"""Scene-level deployment optimizer for RIS placement."""

from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from scene_ir import compute_analytical_path_gain, compute_coverage_map, extract_scene_params, validate_scene_ir


DEFAULT_SURFACES = ("south", "north", "west", "east", "ceiling")


def _scene_metrics(params: Mapping[str, Any], *, grid_step_m: float) -> Dict[str, Any]:
    coverage = compute_coverage_map(dict(params), grid_step_m=grid_step_m)
    path_gain = compute_analytical_path_gain(dict(params))
    totals = [entry.get("pg_total_db", -300.0) for entry in path_gain.get("paths", [])]
    los = [entry.get("pg_los_db", -300.0) for entry in path_gain.get("paths", [])]

    mean_total = sum(totals) / len(totals) if totals else -300.0
    mean_los = sum(los) / len(los) if los else -300.0
    return {
        "coverage_pct": coverage.get("coverage_above_minus70_pct", 0.0),
        "mean_pg_total_db": round(mean_total, 4),
        "mean_pg_los_db": round(mean_los, 4),
        "coverage_map": coverage,
        "path_gain": path_gain,
    }


def _candidate_positions(
    room: Mapping[str, Any],
    *,
    surface: str,
    spacing_m: float,
    panel_height_m: float,
    margin_m: float = 0.5,
) -> List[Tuple[List[float], List[float]]]:
    width = float(room.get("width_m", 10.0))
    length = float(room.get("length_m", 8.0))
    height = float(room.get("height_m", 3.0))
    z = min(max(panel_height_m, 0.2), max(height - 0.05, 0.2))

    def _axis_points(limit: float) -> List[float]:
        points: List[float] = []
        value = margin_m
        while value <= max(limit - margin_m, margin_m):
            points.append(round(value, 4))
            value += spacing_m
        if not points:
            points = [round(limit / 2.0, 4)]
        elif points[-1] < limit - margin_m:
            points.append(round(limit - margin_m, 4))
        return points

    if surface == "south":
        return [([x, 0.05, z], [0.0, 0.0, 0.0]) for x in _axis_points(width)]
    if surface == "north":
        return [([x, max(length - 0.05, 0.05), z], [0.0, 180.0, 0.0]) for x in _axis_points(width)]
    if surface == "west":
        return [([0.05, y, z], [0.0, 90.0, 0.0]) for y in _axis_points(length)]
    if surface == "east":
        return [([max(width - 0.05, 0.05), y, z], [0.0, -90.0, 0.0]) for y in _axis_points(length)]
    if surface == "ceiling":
        candidates: List[Tuple[List[float], List[float]]] = []
        for x in _axis_points(width):
            for y in _axis_points(length):
                candidates.append(([x, y, max(height - 0.05, 0.05)], [90.0, 0.0, 0.0]))
        return candidates
    return []


def _candidate_scene(
    params: Mapping[str, Any],
    *,
    pos: Sequence[float],
    orientation: Sequence[float],
    rows: int,
    cols: int,
) -> Dict[str, Any]:
    candidate = copy.deepcopy(dict(params))
    candidate.setdefault("ris_panels", [])
    candidate["ris_panels"].append(
        {
            "pos": list(pos),
            "orientation": list(orientation),
            "rows": rows,
            "cols": cols,
            "element_spacing_wl": 0.5,
        }
    )
    return candidate


def optimize_ris_placement(
    scene_or_params: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    rows: int = 16,
    cols: int = 16,
    candidate_surfaces: Optional[Sequence[str]] = None,
    candidate_spacing_m: float = 2.0,
    grid_step_m: float = 1.0,
    panel_height_m: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate simple RIS placements and rank them by coverage/path-gain improvement."""
    if isinstance(scene_or_params, Mapping):
        params = dict(scene_or_params)
        scene_errors: List[str] = []
    else:
        ops = [dict(op) for op in scene_or_params]
        scene_errors = validate_scene_ir(ops)
        if scene_errors:
            return {"validation_errors": scene_errors, "evaluated_count": 0, "candidates": []}
        params = extract_scene_params(ops)

    room = params.get("room") or {}
    baseline = _scene_metrics(params, grid_step_m=grid_step_m)
    surfaces = list(candidate_surfaces or DEFAULT_SURFACES)

    candidates: List[Dict[str, Any]] = []
    for surface in surfaces:
        for pos, orientation in _candidate_positions(
            room,
            surface=surface,
            spacing_m=candidate_spacing_m,
            panel_height_m=panel_height_m,
        ):
            candidate_params = _candidate_scene(params, pos=pos, orientation=orientation, rows=rows, cols=cols)
            metrics = _scene_metrics(candidate_params, grid_step_m=grid_step_m)
            coverage_improvement = round(metrics["coverage_pct"] - baseline["coverage_pct"], 4)
            pg_improvement = round(metrics["mean_pg_total_db"] - baseline["mean_pg_total_db"], 4)
            score = round(coverage_improvement * 5.0 + pg_improvement, 4)
            candidates.append(
                {
                    "surface": surface,
                    "ris_op": {
                        "op": "ris",
                        "pos": list(pos),
                        "orientation": list(orientation),
                        "rows": rows,
                        "cols": cols,
                    },
                    "coverage_pct": metrics["coverage_pct"],
                    "coverage_improvement_pct": coverage_improvement,
                    "mean_pg_total_db": metrics["mean_pg_total_db"],
                    "mean_pg_improvement_db": pg_improvement,
                    "score": score,
                }
            )

    candidates.sort(
        key=lambda item: (
            item["score"],
            item["coverage_improvement_pct"],
            item["mean_pg_improvement_db"],
        ),
        reverse=True,
    )

    return {
        "validation_errors": scene_errors,
        "baseline": {
            "coverage_pct": baseline["coverage_pct"],
            "mean_pg_total_db": baseline["mean_pg_total_db"],
            "mean_pg_los_db": baseline["mean_pg_los_db"],
        },
        "evaluated_count": len(candidates),
        "best_candidate": candidates[0] if candidates else None,
        "candidates": candidates,
    }
