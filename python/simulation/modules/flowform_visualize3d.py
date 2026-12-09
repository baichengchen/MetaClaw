"""Research-only interactive 3D view of analytical FlowForm estimates.

Writes a self-contained HTML file (Plotly + WebGL) so the scene can be
rotated, panned, and zoomed in any browser — no server required.

The scene includes:
  - AP as a black sphere
  - Users as gold star markers
  - Map3D walls / Map2D walls (extruded) as semi-transparent boxes
  - Candidate MTS as small grey panels, selected MTS coloured by role
  - Beam arrows using each selected MTS's current steering estimate
  - A floor-plane coverage rate heatmap

Usage:
    python -m python.simulation.modules.flowform_visualize3d \\
        --config python/simulation/modules/flowform_example_map3d.yaml \\
        --result result_map3d.yaml \\
        --out tmp/flowform/flowform_view3d.html

The coverage surface is a reduced-order analytical estimate and is not solver,
ray-tracing, convergence, or full-wave evidence.  The HTML embeds Plotly so it
does not execute script from a CDN when opened offline.
"""
from __future__ import annotations

import argparse
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
try:
    import plotly.graph_objects as go
except ImportError as exc:  # pragma: no cover - optional research dependency
    go = None  # type: ignore[assignment]
    _PLOTLY_IMPORT_ERROR: ImportError | None = exc
else:
    _PLOTLY_IMPORT_ERROR = None

from .flowform import (
    Map2D,
    SceneInputs,
    load_inputs,
)
from .flowform_visualize import (
    FlowFormVisualizationError,
    _coverage_grid,
    _prepare_output_path,
    _publish_temporary,
    _read_json_object,
    _patterns_from_result,
    _validate_result,
)


ROLE_COLOR = {'major': '#d62728', 'interface': '#ff7f0e', 'minor': '#2ca02c'}
MAX_MAP_PIXELS = 4_000_000
MAX_MAP_BOXES = 4000


def _require_plotly() -> None:
    if _PLOTLY_IMPORT_ERROR is not None:
        raise FlowFormVisualizationError(
            "plotly is required for the 3D research visualizer; install the "
            "documented FlowForm research environment"
        ) from _PLOTLY_IMPORT_ERROR


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _finite_vector(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise FlowFormVisualizationError(f"{label} must be a finite 3D vector")
    return array


def _box_mesh(lo, hi, color: str, opacity: float = 0.35, name: str = ''):
    minimum = _finite_vector(lo, "box minimum")
    maximum = _finite_vector(hi, "box maximum")
    if np.any(maximum <= minimum):
        raise FlowFormVisualizationError("box maximum must exceed minimum on every axis")
    x0, y0, z0 = minimum
    x1, y1, z1 = maximum
    xs = [x0, x1, x1, x0, x0, x1, x1, x0]
    ys = [y0, y0, y1, y1, y0, y0, y1, y1]
    zs = [z0, z0, z0, z0, z1, z1, z1, z1]
    # 12 triangles covering the cuboid faces.
    i = [0, 0, 0, 0, 4, 4, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 4, 3, 5, 6, 5, 2, 6, 3, 7, 0]
    k = [2, 3, 7, 7, 6, 7, 6, 6, 7, 7, 4, 4]
    return go.Mesh3d(
        x=xs, y=ys, z=zs, i=i, j=j, k=k,
        color=color, opacity=opacity, flatshading=True,
        name=name, showlegend=bool(name), hoverinfo='name',
    )


def _panel_mesh(center, normal, width: float, height: float, color: str,
                opacity: float = 0.85, name: str = ''):
    """A flat rectangular panel facing ``normal`` (unit vector)."""
    n = _finite_vector(normal, "panel normal")
    c = _finite_vector(center, "panel center")
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        raise FlowFormVisualizationError("panel width and height must be finite and positive")
    if np.linalg.norm(n) < 1e-6:
        raise FlowFormVisualizationError("panel normal must be non-zero")
    n = n / np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(n, up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, n); right /= (np.linalg.norm(right) + 1e-9)
    up = np.cross(n, right); up /= (np.linalg.norm(up) + 1e-9)
    corners = np.array([
        c - 0.5 * width * right - 0.5 * height * up,
        c + 0.5 * width * right - 0.5 * height * up,
        c + 0.5 * width * right + 0.5 * height * up,
        c - 0.5 * width * right + 0.5 * height * up,
    ])
    return go.Mesh3d(
        x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color=color, opacity=opacity, flatshading=True,
        name=name, hoverinfo='name', showlegend=False,
    )


def _arrow(start, end, color: str, name: str = ''):
    s = _finite_vector(start, "arrow start")
    e = _finite_vector(end, "arrow end")
    line = go.Scatter3d(
        x=[s[0], e[0]], y=[s[1], e[1]], z=[s[2], e[2]],
        mode='lines', line=dict(color=color, width=5),
        name=name, hoverinfo='name', showlegend=False,
    )
    cone = go.Cone(
        x=[e[0]], y=[e[1]], z=[e[2]],
        u=[(e[0] - s[0])], v=[(e[1] - s[1])], w=[(e[2] - s[2])],
        sizemode='absolute', sizeref=0.25, anchor='tip',
        colorscale=[[0, color], [1, color]], showscale=False,
        showlegend=False, hoverinfo='skip',
    )
    return [line, cone]


def _map2d_to_boxes(m: Map2D, height: float,
                    max_boxes: int = MAX_MAP_BOXES) -> list[tuple]:
    """Run-length encode wall pixels without silently truncating geometry."""
    h, w = m.occupancy.shape
    if h <= 0 or w <= 0 or h * w > MAX_MAP_PIXELS:
        raise FlowFormVisualizationError(
            f"Map2D occupancy must contain 1..{MAX_MAP_PIXELS} pixels"
        )
    if isinstance(max_boxes, bool) or not isinstance(max_boxes, int) or max_boxes <= 0:
        raise FlowFormVisualizationError("max_boxes must be a positive integer")
    if not math.isfinite(height) or height <= 0:
        raise FlowFormVisualizationError("Map2D extrusion height must be finite and positive")
    walls = m.occupancy > m.threshold
    boxes = []
    s = m.scale_m_per_px
    ox, oy = m.origin
    for j in range(h):
        i = 0
        while i < w:
            if not walls[j, i]:
                i += 1; continue
            k = i
            while k < w and walls[j, k]:
                k += 1
            x0 = ox + i * s; x1 = ox + k * s
            y0 = oy + j * s; y1 = oy + (j + 1) * s
            boxes.append(((x0, y0, 0.0), (x1, y1, height)))
            i = k
            if len(boxes) > max_boxes:
                raise FlowFormVisualizationError(
                    f"Map2D requires more than {max_boxes} wall boxes; simplify the map"
                )
    return boxes


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(
    inp: SceneInputs,
    result: Mapping[str, Any],
    out_path: str | Path,
    heatmap_z: float | None = None,
    *,
    overwrite: bool = False,
    forbidden_paths: Sequence[Path] = (),
) -> Path:
    """Atomically render self-contained research HTML."""

    _require_plotly()
    result = _validate_result(result, len(inp.candidate_mts))
    output = _prepare_output_path(
        out_path,
        suffix=".html",
        overwrite=overwrite,
        forbidden_paths=forbidden_paths,
    )
    selected = result['selected_idx']
    selected_set = set(selected)
    role = {int(k): v for k, v in result['role'].items()}
    patterns = _patterns_from_result(result)

    # For 2D-only inputs the scene is conceptually planar — snap users to the
    # AP/MTS plane so they don't float at a separate Z.
    user_locs = list(inp.user_locations)
    if inp.map2d is not None and inp.map3d is None:
        plane_zs = [inp.ap_position[2]] + [m.position[2] for m in inp.candidate_mts]
        plane_z = float(np.median(plane_zs)) if plane_zs else inp.ap_position[2]
        user_locs = [(u[0], u[1], plane_z) for u in user_locs]

    fig = go.Figure()

    # -- Walls --------------------------------------------------------------
    wall_color = '#5b6770'
    if inp.map3d is not None:
        for b in inp.map3d.boxes:
            fig.add_trace(_box_mesh(b['min'], b['max'], wall_color, opacity=0.30))
    if inp.map2d is not None:
        scene_z = [inp.ap_position[2], *(u[2] for u in user_locs),
                   *(m.position[2] for m in inp.candidate_mts)]
        wall_height = max(2.5, max(float(value) for value in scene_z) + 0.5)
        for lo, hi in _map2d_to_boxes(inp.map2d, height=wall_height):
            fig.add_trace(_box_mesh(lo, hi, wall_color, opacity=0.30))

    # -- Coverage heatmap on the floor -------------------------------------
    xs, ys, grid = _coverage_grid(inp, selected, patterns, n=60)
    if heatmap_z is not None and not math.isfinite(heatmap_z):
        raise FlowFormVisualizationError("heatmap_z must be finite")
    z_floor = heatmap_z if heatmap_z is not None else float(min(
        inp.ap_position[2], min(u[2] for u in user_locs)) - 0.05)
    X, Y = np.meshgrid(xs, ys)
    Z = np.full_like(X, z_floor)
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z, surfacecolor=grid, colorscale='Viridis',
        opacity=0.55, showscale=True,
        colorbar=dict(title='Analytical proxy', len=0.7, thickness=14),
        name='coverage', hoverinfo='skip',
    ))

    # -- AP ----------------------------------------------------------------
    ap = inp.ap_position
    fig.add_trace(go.Scatter3d(
        x=[ap[0]], y=[ap[1]], z=[ap[2]],
        mode='markers+text', marker=dict(size=10, color='black'),
        text=['AP'], textposition='top center', name='AP',
    ))

    # -- Users --------------------------------------------------------------
    ux = [u[0] for u in user_locs]
    uy = [u[1] for u in user_locs]
    uz = [u[2] for u in user_locs]
    fig.add_trace(go.Scatter3d(
        x=ux, y=uy, z=uz, mode='markers',
        marker=dict(size=6, color='gold', symbol='diamond',
                    line=dict(color='black', width=1)),
        name='Users',
    ))

    # -- Candidate MTS (unselected) ----------------------------------------
    cx, cy, cz = [], [], []
    for i, m in enumerate(inp.candidate_mts):
        if i in selected_set:
            continue
        cx.append(m.position[0]); cy.append(m.position[1]); cz.append(m.position[2])
    if cx:
        fig.add_trace(go.Scatter3d(
            x=cx, y=cy, z=cz, mode='markers',
            marker=dict(size=3, color='lightgrey', symbol='square',
                        line=dict(color='grey', width=0.5)),
            name='Candidate MTS',
        ))

    # -- Stable role legend (always shows major / interface / minor) -------
    for label, color in ROLE_COLOR.items():
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=10, color=color, symbol='square',
                        line=dict(color='black', width=1)),
            name=f'MTS ({label})', showlegend=True, hoverinfo='skip',
        ))

    # -- Selected MTS as panels + beam arrows ------------------------------
    panel_size = 0.4
    for i in selected:
        m = inp.candidate_mts[i]
        c = ROLE_COLOR.get(role.get(i, 'minor'), 'grey')
        fig.add_trace(_panel_mesh(m.position, m.normal, panel_size, panel_size,
                                  c, opacity=0.95, name=f'MTS {i} ({role.get(i, "?")})'))
        # AP → MTS (relay leg)
        fig.add_traces(_arrow(ap, m.position, color='#1f77b4',
                              name=f'AP→M{i}'))
        # MTS → user centroid (or each user) using current beam steering.
        pat = patterns.get(i)
        if pat and pat.arms:
            arm = pat.arms[0]
            length = 2.0 if role.get(i) == 'major' else 1.2
            end = (m.position[0] + length * math.cos(arm.steer_azimuth_rad),
                   m.position[1] + length * math.sin(arm.steer_azimuth_rad),
                   m.position[2] - 0.4)
            fig.add_traces(_arrow(m.position, end, color=c, name=f'M{i} beam'))

    # -- Layout / camera ---------------------------------------------------
    pts = np.array([m.position for m in inp.candidate_mts] +
                   list(user_locs) + [inp.ap_position])
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise FlowFormVisualizationError("scene positions must be finite 3D vectors")
    span = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1.0)
    # Budget vs Used summary line for the title.
    b = result.get('budget') or {}
    req_t = b.get('requested_total')
    req_m = b.get('requested_major')
    used_t = b.get('used_total', len(selected))
    used_m = b.get('used_major', 0)
    used_i = b.get('used_interface', 0)
    used_n = b.get('used_minor', 0)
    req_t_s = '—' if req_t is None else str(req_t)
    req_m_s = '—' if req_m is None else str(req_m)
    budget_line = (
        f'  |  budget total/major requested {req_t_s}/{req_m_s}, '
        f'used {used_t}/{used_m} '
        f'(major={used_m}, interface={used_i}, minor={used_n})'
    )

    fig.update_layout(
        title=dict(text=(
            f"FlowForm research output (not solver evidence) — "
            f"rate {result['average_rate_bps_hz']:.2f} bps/Hz, "
            f"coverage {result['coverage_ratio']:.0%}"
            + budget_line
        )),
        scene=dict(
            xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)',
            aspectmode='manual',
            aspectratio=dict(x=float(span[0]), y=float(span[1]),
                             z=max(float(span[2]), 1.0)),
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
            domain=dict(x=[0.0, 0.78], y=[0.0, 1.0]),
        ),
        legend=dict(orientation='h', y=-0.05),
        margin=dict(l=0, r=0, t=60, b=0),
    )

    # Inset budget bar chart (right side, ~22% of the canvas).
    cats = ['Total', 'Major', 'Iface', 'Minor']
    requested_vals = [req_t or 0, req_m or 0, 0, 0]
    used_vals = [used_t, used_m, used_i, used_n]
    fig.add_trace(go.Bar(
        x=cats, y=requested_vals, name='Requested',
        marker=dict(color='#bdbdbd', line=dict(color='#555', width=0.8)),
        text=[req_t_s, req_m_s, '—', '—'], textposition='outside',
        xaxis='x2', yaxis='y2',
    ))
    fig.add_trace(go.Bar(
        x=cats, y=used_vals, name='Used',
        marker=dict(color='#d62728', line=dict(color='black', width=0.8)),
        text=[str(v) for v in used_vals], textposition='outside',
        xaxis='x2', yaxis='y2',
    ))
    fig.update_layout(
        xaxis2=dict(domain=[0.80, 0.99], anchor='y2',
                    title=dict(text='', font=dict(size=10))),
        yaxis2=dict(domain=[0.10, 0.80], anchor='x2',
                    title=dict(text='# MTS', font=dict(size=10))),
        barmode='group',
        annotations=list(fig.layout.annotations or []) + [
            dict(text='Budget vs Used', x=0.895, y=0.83, xref='paper',
                 yref='paper', showarrow=False,
                 font=dict(size=11, color='black')),
        ],
    )

    html = fig.to_html(include_plotlyjs=True, full_html=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=output.suffix, dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(html)
            handle.flush()
            os.fsync(handle.fileno())
        _publish_temporary(temporary, output, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='Render research-only analytical FlowForm HTML.'
    )
    ap.add_argument('--config', required=True)
    ap.add_argument('--result', required=True)
    ap.add_argument('--out', required=True, help='Explicit .html output path.')
    ap.add_argument(
        '--overwrite',
        action='store_true',
        help='Replace an existing output artifact; input files are never replaced.',
    )
    args = ap.parse_args(argv)

    try:
        config_path, _ = _read_json_object(args.config, 'configuration file')
        result_path, result = _read_json_object(args.result, 'result file')
        inputs = load_inputs(config_path)
        result = _validate_result(result, len(inputs.candidate_mts))
        output = render(
            inputs,
            result,
            args.out,
            overwrite=args.overwrite,
            forbidden_paths=(config_path, result_path),
        )
    except (FlowFormVisualizationError, OSError, TypeError, KeyError, ValueError) as exc:
        ap.error(str(exc))

    print(f'wrote research visualization (not solver evidence): {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
