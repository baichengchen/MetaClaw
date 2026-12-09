"""Research-only visualization of analytical FlowForm estimates.

Renders a top-down (XY) view of the deployment with:
  - AP and AP beam sectors
  - Candidate metasurface positions (grey)
  - Selected MTS coloured by role (major / interface / minor)
  - User locations + a coverage heatmap (interpolated rate over a grid)
  - Beam-arm steering arrows for each selected MTS
Optionally writes an element-height heatmap per selected MTS.

Usage:
    python -m python.simulation.modules.flowform_visualize \\
        --config python/simulation/modules/flowform_example.yaml \\
        --result result.yaml \\
        --out tmp/flowform/flowform_view.png

The plotted coverage surface is a reduced-order analytical estimate.  It is
not full-wave, ray-tracing, convergence, or solver-result evidence.
"""
from __future__ import annotations

import argparse
from metaclaw_core import yaml_io
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge
except ImportError as exc:  # pragma: no cover - depends on optional research profile
    plt = None  # type: ignore[assignment]
    Circle = None  # type: ignore[assignment]
    Wedge = None  # type: ignore[assignment]
    _MATPLOTLIB_IMPORT_ERROR: ImportError | None = exc
else:
    _MATPLOTLIB_IMPORT_ERROR = None

from .flowform import (
    BeamArm,
    ChannelModel,
    MTSPattern,
    SceneInputs,
    load_inputs,
)


ROLE_COLOR = {'major': '#d62728', 'interface': '#ff7f0e', 'minor': '#2ca02c'}
RESULT_ROLES = frozenset(ROLE_COLOR)
MAX_YAML_BYTES = 32 * 1024 * 1024
MIN_GRID_SIZE = 8
MAX_GRID_SIZE = 256
MAX_SELECTED = 4096
MAX_PATTERN_ARMS = 128
MAX_HEIGHT_VALUES = 1_000_000
_INDEX_RE = re.compile(r"(?:0|[1-9][0-9]*)\Z")


class FlowFormVisualizationError(ValueError):
    """Raised when research visualization input or output is unsafe."""


def _require_matplotlib() -> None:
    if _MATPLOTLIB_IMPORT_ERROR is not None:
        raise FlowFormVisualizationError(
            "matplotlib is required for the research visualizer; install the "
            "documented FlowForm research environment"
        ) from _MATPLOTLIB_IMPORT_ERROR


def _finite_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FlowFormVisualizationError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise FlowFormVisualizationError(f"{label} must be finite")
    if minimum is not None and number < minimum:
        raise FlowFormVisualizationError(f"{label} must be at least {minimum:g}")
    if maximum is not None and number > maximum:
        raise FlowFormVisualizationError(f"{label} must be at most {maximum:g}")
    return number


def _result_index(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise FlowFormVisualizationError(f"{label} must be a non-negative integer")
    if isinstance(value, int):
        index = value
    elif isinstance(value, str) and _INDEX_RE.fullmatch(value):
        index = int(value)
    else:
        raise FlowFormVisualizationError(f"{label} must be a non-negative integer")
    if index < 0:
        raise FlowFormVisualizationError(f"{label} must be a non-negative integer")
    return index


def _reject_json_constant(token: str) -> None:
    raise FlowFormVisualizationError(f"non-standard YAML constant is forbidden: {token}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise FlowFormVisualizationError(f"duplicate YAML key is forbidden: {key}")
        document[key] = value
    return document


def _read_json_object(path: str | Path, label: str) -> tuple[Path, dict[str, Any]]:
    candidate = Path(path).expanduser()
    try:
        metadata = candidate.lstat()
    except FileNotFoundError as exc:
        raise FlowFormVisualizationError(f"{label} does not exist: {candidate}") from exc
    if candidate.is_symlink() or not candidate.is_file():
        raise FlowFormVisualizationError(f"{label} must be a regular non-link file: {candidate}")
    if metadata.st_size > MAX_YAML_BYTES:
        raise FlowFormVisualizationError(f"{label} exceeds {MAX_YAML_BYTES} bytes: {candidate}")
    resolved = candidate.resolve(strict=True)
    try:
        parsed = yaml_io.loads(resolved.read_text(encoding="utf-8"), max_bytes=MAX_YAML_BYTES)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise FlowFormVisualizationError(f"{label} is not valid UTF-8 YAML: {resolved}") from exc
    if not isinstance(parsed, dict):
        raise FlowFormVisualizationError(f"{label} root must be a YAML object: {resolved}")
    return resolved, parsed


def _prepare_output_path(
    path: str | Path,
    *,
    suffix: str,
    overwrite: bool,
    forbidden_paths: Sequence[Path] = (),
) -> Path:
    requested_output = Path(path).expanduser()
    if requested_output.is_symlink():
        raise FlowFormVisualizationError(f"output must be a regular non-link file: {requested_output}")
    for parent in requested_output.parents:
        if parent.exists() and parent.is_symlink():
            raise FlowFormVisualizationError(
                f"output parent must be a regular non-link directory: {parent}"
            )
    output = requested_output.resolve(strict=False)
    if output.suffix.lower() != suffix:
        raise FlowFormVisualizationError(f"output must use the {suffix} extension: {output}")
    if any(output == forbidden.resolve(strict=False) for forbidden in forbidden_paths):
        raise FlowFormVisualizationError(f"output must not replace an input file: {output}")
    if output.exists():
        if output.is_symlink() or not output.is_file():
            raise FlowFormVisualizationError(f"output must be a regular non-link file: {output}")
        if not overwrite:
            raise FlowFormVisualizationError(f"output already exists (use --overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.parent.is_symlink() or not output.parent.is_dir():
        raise FlowFormVisualizationError(
            f"output parent must be a regular non-link directory: {output.parent}"
        )
    return output


def _publish_temporary(temporary: Path, output: Path, *, overwrite: bool) -> None:
    try:
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
            temporary.unlink()
    except FileExistsError as exc:
        raise FlowFormVisualizationError(f"output appeared during write: {output}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_save_figure(figure: Any, output: Path, *, dpi: int, overwrite: bool) -> None:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=output.suffix, dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        figure.savefig(temporary, dpi=dpi, format=output.suffix.lstrip("."))
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        _publish_temporary(temporary, output, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)


def _load_result(path: str | Path) -> dict[str, Any]:
    """Load a bounded result object; semantic checks happen before rendering."""

    return _read_json_object(path, "result file")[1]


def _validate_result(result: Mapping[str, Any], candidate_count: int) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise FlowFormVisualizationError("result root must be a YAML object")
    if candidate_count < 0:
        raise FlowFormVisualizationError("candidate count cannot be negative")

    selected_raw = result.get("selected_idx")
    if not isinstance(selected_raw, list):
        raise FlowFormVisualizationError("result.selected_idx must be an array")
    if len(selected_raw) > MAX_SELECTED:
        raise FlowFormVisualizationError(
            f"result.selected_idx exceeds the limit of {MAX_SELECTED}"
        )
    selected = [
        _result_index(value, f"result.selected_idx[{index}]")
        for index, value in enumerate(selected_raw)
    ]
    if len(set(selected)) != len(selected):
        raise FlowFormVisualizationError("result.selected_idx must not contain duplicates")
    if any(index >= candidate_count for index in selected):
        raise FlowFormVisualizationError("result.selected_idx references a missing candidate")
    selected_set = set(selected)

    role_raw = result.get("role")
    if not isinstance(role_raw, Mapping):
        raise FlowFormVisualizationError("result.role must be an object")
    roles: dict[int, str] = {}
    for raw_key, raw_role in role_raw.items():
        key = _result_index(raw_key, "result.role key")
        if key in roles:
            raise FlowFormVisualizationError(f"result.role contains duplicate index {key}")
        if key not in selected_set:
            raise FlowFormVisualizationError(f"result.role index {key} is not selected")
        if raw_role not in RESULT_ROLES:
            raise FlowFormVisualizationError(
                f"result.role[{key}] must be one of {sorted(RESULT_ROLES)}"
            )
        roles[key] = str(raw_role)
    missing_roles = sorted(selected_set - roles.keys())
    if missing_roles:
        raise FlowFormVisualizationError(
            f"result.role is missing selected index {missing_roles[0]}"
        )

    patterns_raw = result.get("patterns", {})
    if not isinstance(patterns_raw, Mapping):
        raise FlowFormVisualizationError("result.patterns must be an object")
    patterns: dict[str, dict[str, Any]] = {}
    seen_pattern_indices: set[int] = set()
    for raw_key, raw_pattern in patterns_raw.items():
        key = _result_index(raw_key, "result.patterns key")
        if key in seen_pattern_indices:
            raise FlowFormVisualizationError(f"result.patterns contains duplicate index {key}")
        seen_pattern_indices.add(key)
        if key not in selected_set:
            raise FlowFormVisualizationError(f"result.patterns index {key} is not selected")
        if not isinstance(raw_pattern, Mapping):
            raise FlowFormVisualizationError(f"result.patterns[{key}] must be an object")

        arms_raw = raw_pattern.get("arms", [])
        if not isinstance(arms_raw, list) or len(arms_raw) > MAX_PATTERN_ARMS:
            raise FlowFormVisualizationError(
                f"result.patterns[{key}].arms must be an array of at most {MAX_PATTERN_ARMS} items"
            )
        arms: list[dict[str, float]] = []
        expected_arm_keys = {
            "steer_azimuth_rad",
            "beamwidth_coef",
            "amplitude",
            "phase",
        }
        for arm_index, raw_arm in enumerate(arms_raw):
            if not isinstance(raw_arm, Mapping) or set(raw_arm) != expected_arm_keys:
                raise FlowFormVisualizationError(
                    f"result.patterns[{key}].arms[{arm_index}] has an invalid schema"
                )
            arms.append(
                {
                    "steer_azimuth_rad": _finite_number(
                        raw_arm["steer_azimuth_rad"],
                        f"result.patterns[{key}].arms[{arm_index}].steer_azimuth_rad",
                    ),
                    "beamwidth_coef": _finite_number(
                        raw_arm["beamwidth_coef"],
                        f"result.patterns[{key}].arms[{arm_index}].beamwidth_coef",
                    ),
                    "amplitude": _finite_number(
                        raw_arm["amplitude"],
                        f"result.patterns[{key}].arms[{arm_index}].amplitude",
                        minimum=0.0,
                        maximum=1.0,
                    ),
                    "phase": _finite_number(
                        raw_arm["phase"],
                        f"result.patterns[{key}].arms[{arm_index}].phase",
                    ),
                }
            )

        focal_raw = raw_pattern.get("focal_distance_m")
        focal = (
            None
            if focal_raw is None
            else _finite_number(
                focal_raw,
                f"result.patterns[{key}].focal_distance_m",
                minimum=0.0,
            )
        )
        heights_raw = raw_pattern.get("element_heights_m")
        heights: list[float] | None
        if heights_raw is None:
            heights = None
        else:
            if not isinstance(heights_raw, list) or len(heights_raw) > MAX_HEIGHT_VALUES:
                raise FlowFormVisualizationError(
                    f"result.patterns[{key}].element_heights_m must be an array of at most "
                    f"{MAX_HEIGHT_VALUES} values"
                )
            heights = [
                _finite_number(
                    value,
                    f"result.patterns[{key}].element_heights_m[{index}]",
                    minimum=0.0,
                )
                for index, value in enumerate(heights_raw)
            ]
        patterns[str(key)] = {
            "arms": arms,
            "focal_distance_m": focal,
            "element_heights_m": heights,
        }

    average_rate = _finite_number(
        result.get("average_rate_bps_hz"), "result.average_rate_bps_hz", minimum=0.0
    )
    coverage = _finite_number(
        result.get("coverage_ratio"),
        "result.coverage_ratio",
        minimum=0.0,
        maximum=1.0,
    )

    budget_raw = result.get("budget", {})
    if budget_raw is None:
        budget_raw = {}
    if not isinstance(budget_raw, Mapping):
        raise FlowFormVisualizationError("result.budget must be an object")
    allowed_budget_keys = {
        "requested_total",
        "requested_major",
        "used_total",
        "used_major",
        "used_interface",
        "used_minor",
    }
    if set(budget_raw) - allowed_budget_keys:
        raise FlowFormVisualizationError("result.budget contains unsupported fields")
    budget: dict[str, int | None] = {}
    for key in allowed_budget_keys:
        value = budget_raw.get(key)
        if value is None and key.startswith("requested_"):
            budget[key] = None
            continue
        if value is None:
            default = len(selected) if key == "used_total" else 0
            budget[key] = default
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise FlowFormVisualizationError(f"result.budget.{key} must be a non-negative integer")
        budget[key] = value
    if budget["used_total"] != len(selected):
        raise FlowFormVisualizationError("result.budget.used_total must match selected_idx")
    role_counts = {role: sum(value == role for value in roles.values()) for role in RESULT_ROLES}
    if budget["used_major"] != role_counts["major"]:
        raise FlowFormVisualizationError("result.budget.used_major must match result.role")
    if budget["used_interface"] != role_counts["interface"]:
        raise FlowFormVisualizationError("result.budget.used_interface must match result.role")
    if budget["used_minor"] != role_counts["minor"]:
        raise FlowFormVisualizationError("result.budget.used_minor must match result.role")

    normalized = dict(result)
    normalized["selected_idx"] = selected
    normalized["role"] = {str(key): value for key, value in roles.items()}
    normalized["patterns"] = patterns
    normalized["average_rate_bps_hz"] = average_rate
    normalized["coverage_ratio"] = coverage
    normalized["budget"] = budget
    return normalized


def _coverage_grid(inp: SceneInputs, selected: list[int],
                   patterns: dict[int, MTSPattern], n: int = 80):
    if isinstance(n, bool) or not isinstance(n, int) or not MIN_GRID_SIZE <= n <= MAX_GRID_SIZE:
        raise FlowFormVisualizationError(
            f"coverage grid size must be an integer from {MIN_GRID_SIZE} to {MAX_GRID_SIZE}"
        )
    if not inp.user_locations:
        raise FlowFormVisualizationError("at least one user location is required")
    if not inp.candidate_mts and selected:
        raise FlowFormVisualizationError("selected MTS indices require candidate geometry")
    if len(selected) > MAX_SELECTED:
        raise FlowFormVisualizationError(f"at most {MAX_SELECTED} selected MTS are supported")
    if len(set(selected)) != len(selected):
        raise FlowFormVisualizationError("selected MTS indices must be unique")
    if any(
        isinstance(index, bool)
        or not isinstance(index, int)
        or index < 0
        or index >= len(inp.candidate_mts)
        for index in selected
    ):
        raise FlowFormVisualizationError("selected MTS index is out of range")
    pts = np.array([m.position for m in inp.candidate_mts] +
                   list(inp.user_locations) + [inp.ap_position])
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise FlowFormVisualizationError("scene positions must be finite three-dimensional vectors")
    xmin, ymin = pts[:, 0].min() - 1, pts[:, 1].min() - 1
    xmax, ymax = pts[:, 0].max() + 1, pts[:, 1].max() + 1
    xs = np.linspace(xmin, xmax, n)
    ys = np.linspace(ymin, ymax, n)
    z_user = float(np.mean([u[2] for u in inp.user_locations]))
    ch = ChannelModel(inp.frequency_hz)
    grid = np.zeros((n, n))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            rx = (float(x), float(y), z_user)
            direct = (ch.fspl_linear(ch._dist(inp.ap_position, rx))
                      * ch._blockage_factor(inp.ap_position, rx))
            best = direct * 1e10
            for m_idx in selected:
                pat = patterns.get(m_idx, MTSPattern())
                g = ch.path_gain_via(inp.ap_position,
                                     inp.candidate_mts[m_idx], rx,
                                     pat.focal_distance_m) * 1e10
                if g > best:
                    best = g
            estimate = math.log2(1.0 + best)
            if not math.isfinite(estimate):
                raise FlowFormVisualizationError("analytical coverage estimate is not finite")
            grid[j, i] = estimate
    return xs, ys, grid


def _patterns_from_result(result: dict) -> dict[int, MTSPattern]:
    out: dict[int, MTSPattern] = {}
    for k, v in result.get('patterns', {}).items():
        index = _result_index(k, "result.patterns key")
        if index in out:
            raise FlowFormVisualizationError(f"duplicate pattern index {index}")
        if not isinstance(v, Mapping):
            raise FlowFormVisualizationError(f"result.patterns[{index}] must be an object")
        arms = [BeamArm(**a) for a in v.get('arms', [])]
        heights = v.get('element_heights_m')
        out[index] = MTSPattern(
            arms=arms,
            focal_distance_m=v.get('focal_distance_m'),
            element_heights_m=np.asarray(heights) if heights is not None else None,
        )
    return out


def _render_budget_bars(ax, result: dict) -> None:
    """Side panel: requested vs used MTS counts.

    Reads the ``budget`` block written by ``flowform.result_to_dict``:
        budget = {
          requested_total, requested_major,
          used_total, used_major, used_interface, used_minor,
        }
    Draws a grouped bar chart (Requested vs Used) across the four MTS
    categories. Interface and Minor have no explicit budget — those
    "Requested" bars are drawn at zero with a hatched marker so the
    contrast against "Used" is clear.
    """
    budget = result.get('budget') or {}
    req_total = budget.get('requested_total')
    req_major = budget.get('requested_major')
    used_total = int(budget.get('used_total', len(result.get('selected_idx', []))))
    used_major = int(budget.get('used_major', 0))
    used_iface = int(budget.get('used_interface', 0))
    used_minor = int(budget.get('used_minor', 0))

    cats = ['Total', 'Major', 'Interface', 'Minor']
    # ``None`` means "no explicit budget" — render as 0-height hatched bar.
    requested_vals = [req_total or 0, req_major or 0, 0, 0]
    requested_set = [req_total is not None, req_major is not None, False, False]
    used_vals = [used_total, used_major, used_iface, used_minor]

    x = np.arange(len(cats))
    width = 0.38
    bars_req = ax.bar(x - width / 2, requested_vals, width,
                      label='Requested', color='#bdbdbd',
                      edgecolor='#555', linewidth=0.8)
    bars_use = ax.bar(x + width / 2, used_vals, width,
                      label='Used', color='#d62728',
                      edgecolor='black', linewidth=0.8)
    # Mark the "no explicit budget" categories with hatching so the user
    # doesn't think a 0-bar means "0 requested".
    for i, has_req in enumerate(requested_set):
        if not has_req:
            bars_req[i].set_facecolor('white')
            bars_req[i].set_hatch('//')
            bars_req[i].set_edgecolor('#999')
    # Numeric labels above each bar.
    for xi, v, has_req in zip(x - width / 2, requested_vals, requested_set):
        label = str(v) if has_req else '—'
        ax.text(xi, max(v, 0) + 0.15, label, ha='center', va='bottom',
                fontsize=8, color='#555')
    for xi, v in zip(x + width / 2, used_vals):
        ax.text(xi, v + 0.15, str(v), ha='center', va='bottom',
                fontsize=8, color='black', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9, rotation=10)
    ax.set_ylabel('# MTS', fontsize=9)
    ax.set_title('Budget vs Used', fontsize=10)
    ax.grid(axis='y', alpha=0.25)
    ymax = max(used_vals + requested_vals + [1]) * 1.25
    ax.set_ylim(0, ymax)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.85)
    # Footer: show "no budget" key.
    ax.text(0.5, -0.16, '"—" = no explicit budget',
            transform=ax.transAxes, ha='center', va='top',
            fontsize=7, color='#777', style='italic')


def render(
    inp: SceneInputs,
    result: Mapping[str, Any],
    out_path: str | Path,
    *,
    overwrite: bool = False,
    forbidden_paths: Sequence[Path] = (),
) -> Path:
    """Atomically render a PNG that is explicitly labeled as analytical."""

    _require_matplotlib()
    result = _validate_result(result, len(inp.candidate_mts))
    output = _prepare_output_path(
        out_path,
        suffix=".png",
        overwrite=overwrite,
        forbidden_paths=forbidden_paths,
    )
    selected = result['selected_idx']
    selected_set = set(selected)
    role = {int(k): v for k, v in result['role'].items()}
    patterns = _patterns_from_result(result)

    # Two-panel layout: scene map (left, large) + budget bar chart (right).
    fig = plt.figure(figsize=(12.5, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.5, 1.0], wspace=0.18)
    ax = fig.add_subplot(gs[0, 0])
    ax_budget = fig.add_subplot(gs[0, 1])
    _render_budget_bars(ax_budget, result)

    # Coverage heatmap.
    xs, ys, grid = _coverage_grid(inp, selected, patterns)
    im = ax.imshow(grid, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
                   cmap='viridis', alpha=0.55, aspect='equal')
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label('Analytical relative-rate proxy (not solver evidence)')

    # Map overlays (walls drawn on top of the heatmap).
    if inp.map2d is not None:
        m = inp.map2d
        h, w = m.occupancy.shape
        ext = (m.origin[0], m.origin[0] + w * m.scale_m_per_px,
               m.origin[1], m.origin[1] + h * m.scale_m_per_px)
        wall = np.where(m.occupancy > m.threshold, 1.0, np.nan)
        ax.imshow(wall, origin='lower', extent=ext, cmap='gray_r',
                  alpha=0.85, aspect='equal', zorder=2)
    if inp.map3d is not None:
        from matplotlib.patches import Rectangle
        for b in inp.map3d.boxes:
            lo, hi = b['min'], b['max']
            ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                                   facecolor='dimgrey', edgecolor='black',
                                   alpha=0.55, zorder=2))

    # AP and beam sectors.
    ap = inp.ap_position
    ax.add_patch(Circle((ap[0], ap[1]), 0.18, color='black', zorder=4))
    ax.text(ap[0] + 0.2, ap[1] + 0.2, 'AP', fontsize=11, fontweight='bold', zorder=5)
    beam_radius = max(xs[-1] - xs[0], ys[-1] - ys[0]) * 0.18
    for az, _el in inp.ap_beams:
        deg = math.degrees(az)
        wedge = Wedge((ap[0], ap[1]), beam_radius, deg - 12, deg + 12,
                      color='#1f77b4', alpha=0.10, zorder=2)
        ax.add_patch(wedge)

    # Candidate MTS (unselected = light grey).
    for i, m in enumerate(inp.candidate_mts):
        if i in selected_set:
            continue
        ax.scatter(m.position[0], m.position[1], s=70, marker='s',
                   facecolor='lightgrey', edgecolor='grey', zorder=3)

    # Selected MTS coloured by role + beam arrows.
    for i in selected:
        m = inp.candidate_mts[i]
        c = ROLE_COLOR.get(role.get(i, 'minor'), 'grey')
        ax.scatter(m.position[0], m.position[1], s=160, marker='s',
                   facecolor=c, edgecolor='black', linewidths=1.2, zorder=5)
        ax.text(m.position[0] + 0.15, m.position[1] + 0.15, f'M{i}',
                fontsize=9, zorder=6)
        pat = patterns.get(i)
        if pat and pat.arms:
            for arm in pat.arms:
                length = 1.5 if role.get(i) == 'major' else 0.9
                dx = length * math.cos(arm.steer_azimuth_rad)
                dy = length * math.sin(arm.steer_azimuth_rad)
                ax.arrow(m.position[0], m.position[1], dx, dy,
                         head_width=0.15, head_length=0.2,
                         length_includes_head=True, color=c, alpha=0.9, zorder=5)

    # Users.
    for u in inp.user_locations:
        ax.scatter(u[0], u[1], s=100, marker='*', color='gold',
                   edgecolor='black', linewidths=0.7, zorder=6)

    # Legend.
    handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='black',
                   markersize=10, label='AP'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                   markeredgecolor='black', markersize=14, label='User'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='lightgrey',
                   markeredgecolor='grey', markersize=10, label='Candidate MTS'),
    ]
    for lbl, col in ROLE_COLOR.items():
        handles.append(plt.Line2D([0], [0], marker='s', color='w',
                                  markerfacecolor=col, markeredgecolor='black',
                                  markersize=11, label=f'MTS ({lbl})'))
    ax.legend(handles=handles, loc='upper left', fontsize=9, framealpha=0.85)

    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.set_title(
        f"FlowForm research output (not solver evidence): "
        f"rate={result['average_rate_bps_hz']:.2f} bps/Hz, "
        f"coverage={result['coverage_ratio']:.0%}"
    )
    ax.set_aspect('equal'); ax.grid(alpha=0.2)
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.08, top=0.91, wspace=0.18)
    try:
        _atomic_save_figure(fig, output, dpi=150, overwrite=overwrite)
    finally:
        plt.close(fig)
    return output


def render_height_maps(
    result: Mapping[str, Any],
    out_dir: str | Path,
    *,
    overwrite: bool = False,
    forbidden_paths: Sequence[Path] = (),
) -> list[Path]:
    """Atomically render validated per-MTS analytical fabrication previews."""

    _require_matplotlib()
    selected_raw = result.get("selected_idx") if isinstance(result, Mapping) else None
    if not isinstance(selected_raw, list):
        raise FlowFormVisualizationError("result.selected_idx must be an array")
    candidate_count = max((_result_index(value, "result.selected_idx") for value in selected_raw), default=-1) + 1
    result = _validate_result(result, candidate_count)
    requested_output_root = Path(out_dir).expanduser()
    if requested_output_root.is_symlink():
        raise FlowFormVisualizationError(
            f"height-map output must be a regular non-link directory: {requested_output_root}"
        )
    for parent in requested_output_root.parents:
        if parent.exists() and parent.is_symlink():
            raise FlowFormVisualizationError(
                f"height-map parent must be a regular non-link directory: {parent}"
            )
    output_root = requested_output_root.resolve(strict=False)
    if any(output_root == forbidden.resolve(strict=False) for forbidden in forbidden_paths):
        raise FlowFormVisualizationError("height-map directory must not replace an input file")
    if output_root.exists() and (output_root.is_symlink() or not output_root.is_dir()):
        raise FlowFormVisualizationError(
            f"height-map output must be a regular non-link directory: {output_root}"
        )

    prepared: list[tuple[int, np.ndarray, Path]] = []
    for index, pattern in _patterns_from_result(result).items():
        heights = pattern.element_heights_m
        if heights is None or heights.size == 0:
            continue
        array = np.asarray(heights, dtype=float)
        side = int(round(math.sqrt(array.size)))
        if side * side != array.size:
            raise FlowFormVisualizationError(
                f"result.patterns[{index}].element_heights_m must form a square grid"
            )
        path = output_root / f"mts_{index}_heights.png"
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise FlowFormVisualizationError(f"output must be a regular non-link file: {path}")
        if path.exists() and not overwrite:
            raise FlowFormVisualizationError(f"output already exists (use --overwrite): {path}")
        prepared.append((index, array, path))

    output_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, array, path in prepared:
        side = int(round(math.sqrt(array.size)))
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(array.reshape(side, side) * 1e3, cmap='magma')
        ax.set_title(f'MTS {index}: analytical unit-cell preview (mm)')
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.045)
        fig.tight_layout()
        try:
            _atomic_save_figure(fig, path, dpi=140, overwrite=overwrite)
        finally:
            plt.close(fig)
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Render a research-only analytical FlowForm estimate."
    )
    ap.add_argument('--config', required=True)
    ap.add_argument('--result', required=True)
    ap.add_argument('--out', required=True, help='Explicit .png output path.')
    ap.add_argument('--heights-dir', default=None,
                    help='Optional directory for per-MTS height maps.')
    ap.add_argument(
        '--overwrite',
        action='store_true',
        help='Replace existing output artifacts; input files are never replaced.',
    )
    args = ap.parse_args(argv)

    try:
        config_path, _ = _read_json_object(args.config, 'configuration file')
        result_path, res = _read_json_object(args.result, 'result file')
        inp = load_inputs(config_path)
        res = _validate_result(res, len(inp.candidate_mts))
        output = render(
            inp,
            res,
            args.out,
            overwrite=args.overwrite,
            forbidden_paths=(config_path, result_path),
        )
        paths = (
            render_height_maps(
                res,
                args.heights_dir,
                overwrite=args.overwrite,
                forbidden_paths=(config_path, result_path),
            )
            if args.heights_dir
            else []
        )
    except (FlowFormVisualizationError, OSError, TypeError, KeyError, ValueError) as exc:
        ap.error(str(exc))

    print(f'wrote research visualization (not solver evidence): {output}')
    if args.heights_dir:
        print(f'wrote {len(paths)} analytical height previews in {args.heights_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
