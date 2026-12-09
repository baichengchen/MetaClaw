"""Physical first-pass realization for the four-pole extended-box topology.

This module intentionally keeps two claims separate:

* the coupling matrix can be ``circuit-exact`` (proved in
  :mod:`filterlib.branched` on a dense normalized-frequency grid);
* this microstrip layout is an ``empirical_geometry_first_pass`` until its
  signed couplings, resonances, and ports are read back from a full-wave
  model.  Gap magnitudes use the uncalibrated curves in
  :mod:`filterlib.realization`; no HFSS fidelity is implied here.

The resonators occupy a sheared 2 x 2 box.  Resonator 1 is upper-left,
resonator 2 lower-left, resonator 3 upper-right, and resonator 4 lower-right,
so the intended branches are 1-2-4 and 1-3-4.  Resonators 2 and 3 are the
uncoupled diagonal pair.  A horizontal shear increases their conservative
axis-aligned outer-bounding-box clearance to at least 2.5 times the largest
intended edge gap while retaining each of the four intended adjacent gaps.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Tuple

import numpy as np

from .branched import TOPOLOGY_TEMPLATES
from . import realization as base


__all__ = [
    "EXTENDED_BOX_EDGES",
    "MIN_DIAGONAL_GAP_RATIO",
    "design_extended_box_filter",
]


EXTENDED_BOX_EDGES = TOPOLOGY_TEMPLATES["extended_box_4"]
MIN_DIAGONAL_GAP_RATIO = 2.5
_MATRIX_TOL = 1e-8


def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _round_point(point: Iterable[float]) -> list:
    x, y = point
    return [round(float(x), 6), round(float(y), 6)]


def _bbox_xy(xy: Tuple[float, float], side: float) -> Tuple[float, float, float, float]:
    x, y = xy
    return x, y, x + side, y + side


def _bbox_clearance(a: Tuple[float, float, float, float],
                    b: Tuple[float, float, float, float]) -> float:
    """Euclidean separation between two closed axis-aligned boxes."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _validate_matrix(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    if M.shape != (6, 6):
        raise ValueError("extended_box_4 realization requires a 6x6 matrix (N=4)")
    if not np.all(np.isfinite(M)):
        raise ValueError("M must contain only finite values")
    if not np.allclose(M, M.T, rtol=0.0, atol=_MATRIX_TOL):
        raise ValueError("M must be symmetric")
    allowed = set(EXTENDED_BOX_EDGES)
    for i in range(6):
        for j in range(i + 1, 6):
            if (i, j) not in allowed and abs(M[i, j]) > _MATRIX_TOL:
                raise ValueError(
                    f"M[{i},{j}]={M[i, j]:+.6g} lies outside extended_box_4"
                )
    missing = [(i, j) for i, j in sorted(allowed) if abs(M[i, j]) <= _MATRIX_TOL]
    if missing:
        raise ValueError(f"extended_box_4 matrix has zero required coupling(s): {missing}")
    if abs(M[0, 0]) > _MATRIX_TOL or abs(M[5, 5]) > _MATRIX_TOL:
        raise ValueError("source/load diagonal entries M_SS and M_LL must be zero")
    return M


def design_extended_box_filter(
    spec: Any,
    M: np.ndarray,
    *,
    diagonal_gap_ratio: float = MIN_DIAGONAL_GAP_RATIO,
) -> dict:
    """Map an exact ``extended_box_4`` matrix to a 2 x 2 open-loop layout.

    ``diagonal_gap_ratio`` is a layout rule on the conservative res2/res3
    axis-aligned outer-bounding-box clearance divided by the largest placed
    intended-coupling gap.  Values below 2.5 are rejected so a caller cannot
    silently weaken the pinned isolation rule.  The returned geometry
    conforms to ``metaclaw.filter-geometry/1.0``.
    """
    M = _validate_matrix(M)
    diagonal_gap_ratio = float(diagonal_gap_ratio)
    if not math.isfinite(diagonal_gap_ratio) or diagonal_gap_ratio < MIN_DIAGONAL_GAP_RATIO:
        raise ValueError(
            f"diagonal_gap_ratio must be finite and >= {MIN_DIAGONAL_GAP_RATIO:g}"
        )

    f0 = float(_spec_get(spec, "f0_hz"))
    bw = float(_spec_get(spec, "bw_hz"))
    z0 = float(_spec_get(spec, "z0", 50.0) or 50.0)
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError("spec.f0_hz must be finite and > 0")
    if not math.isfinite(bw) or not (0.0 < bw < f0):
        raise ValueError("spec.bw_hz must be finite and satisfy 0 < bw_hz < f0_hz")
    if not math.isfinite(z0) or z0 <= 0.0:
        raise ValueError("spec.z0 must be finite and > 0")

    substrate = dict(_spec_get(spec, "substrate") or base.DEFAULT_SUBSTRATE)
    er = float(substrate["er"])
    h_mm = float(substrate["h_mm"])
    t_um = float(substrate.get("metal_thickness_um", 35.0))
    fbw = bw / f0

    trace_w = base.microstrip_synth_width(z0, er, h_mm)
    if trace_w < base.MIN_TRACE_WIDTH_MM:
        raise ValueError(
            f"synthesized trace width {trace_w:.6g} mm is below the "
            f"{base.MIN_TRACE_WIDTH_MM:g} mm manufacturing floor"
        )
    line = base.microstrip_analysis(trace_w, er, h_mm, t_um)
    lambda_g = base.guided_wavelength_mm(f0, trace_w, er, h_mm)
    strip_length = lambda_g / 2.0
    opening_gap = max(0.5, base.MIN_GAP_MM)
    side = trace_w + (strip_length + opening_gap) / 4.0

    # A fixed orientation assignment makes the geometry deterministic.  It
    # controls the magnitude curve selected for each physical adjacency; the
    # signed coupling remains a full-wave verification obligation.
    orientations = {
        (1, 2): "magnetic",
        (1, 3): "electric",
        (2, 4): "electric",
        (3, 4): "magnetic",
    }
    gaps: Dict[Tuple[int, int], float] = {}
    target_couplings = []
    design_log = [
        f"Topology extended_box_4: source-1, two parallel paths 1-2-4 and "
        f"1-3-4, then 4-load ({len(EXTENDED_BOX_EDGES)} graph edges).",
        f"Band f0={f0 / 1e9:.6g} GHz, BW={bw / 1e6:.6g} MHz, "
        f"FBW={100.0 * fbw:.4f}% on {substrate.get('name', 'custom')}.",
        f"Hammerstad-Jensen line: width={trace_w:.4f} mm, "
        f"effective permittivity={line['eeff']:.5f}, lambda_g/2={strip_length:.4f} mm; "
        f"open-loop outer side={side:.4f} mm.",
    ]
    for i, j in ((1, 2), (1, 3), (2, 4), (3, 4)):
        target_k = fbw * float(M[i, j])
        orientation = orientations[(i, j)]
        raw_gap = base.gap_for_coupling(abs(target_k), orientation, substrate)
        placed_gap = max(raw_gap, base.MIN_GAP_MM)
        gaps[(i, j)] = placed_gap
        target_couplings.append([i, j, round(target_k, 9)])
        clamp_note = " (manufacturing-floor clamp)" if placed_gap > raw_gap else ""
        design_log.append(
            f"Edge {i}-{j}: M={M[i, j]:+.7f}, target k={target_k:+.7f}, "
            f"{orientation} magnitude curve -> placed gap={placed_gap:.6f} mm"
            f"{clamp_note}."
        )

    # Sheared 2 x 2 placement.  Each of the four intended adjacent pairs gets
    # its own exact bounding-box gap, avoiding the false implication that two
    # unequal target gaps can share one rigid grid pitch.  Res2 is moved left
    # just enough that the non-edge res2/res3 bounding boxes pass the pinned
    # diagonal-clearance rule.  The other non-edge diagonal (res1/res4)
    # remains vertically separated by g34.
    g12, g13 = gaps[(1, 2)], gaps[(1, 3)]
    g24, g34 = gaps[(2, 4)], gaps[(3, 4)]
    largest_gap = max(gaps.values())
    required_diagonal = diagonal_gap_ratio * largest_gap
    # Five nanometres in model units is ample guard against the 1 nm
    # coordinate quantization used by the geometry schema writer.
    required_horizontal_component = (
        math.sqrt(max(required_diagonal ** 2 - g12 ** 2, 0.0)) + 5e-6
    )
    shear = max(0.0, required_horizontal_component - g13)
    if shear >= side:
        raise ValueError(
            f"required diagonal isolation needs {shear:.6g} mm shear, which "
            f"would remove res1-res2 overlap for side={side:.6g} mm"
        )
    xy = {
        1: (0.0, side + g12),       # upper-left
        2: (-shear, 0.0),           # lower-left, isolation shear
        3: (side + g13, side + g12),# upper-right
        4: (-shear + side + g24, g12 - g34), # lower-right
    }

    c2 = np.asarray(xy[2], dtype=float) + side / 2.0
    c3 = np.asarray(xy[3], dtype=float) + side / 2.0
    diagonal_center = float(np.linalg.norm(c3 - c2))
    diagonal_copper_clearance = _bbox_clearance(
        _bbox_xy(xy[2], side), _bbox_xy(xy[3], side)
    )
    isolation_ok = diagonal_copper_clearance + 1e-12 >= required_diagonal
    if not isolation_ok:
        raise ValueError(
            f"res2-res3 diagonal bounding-box clearance {diagonal_copper_clearance:.6g} mm "
            f"is below required {required_diagonal:.6g} mm"
        )
    design_log.append(
        f"Pinned isolation rule: res2-res3 outer-bounding-box clearance="
        f"{diagonal_copper_clearance:.6f} mm "
        f">= {diagonal_gap_ratio:.3f} x largest intended gap {largest_gap:.6f} mm "
        f"(required {required_diagonal:.6f} mm): PASS.  Horizontal layout shear="
        f"{shear:.6f} mm; center distance={diagonal_center:.6f} mm."
    )

    feed_length = max(3.0 * h_mm, 2.0)
    margin_y = max(3.0 * h_mm, 2.0)
    min_x = min(p[0] for p in xy.values())
    min_y = min(p[1] for p in xy.values())
    dx = feed_length - min_x
    dy = margin_y - min_y
    xy = {idx: (p[0] + dx, p[1] + dy) for idx, p in xy.items()}
    max_x = max(p[0] + side for p in xy.values())
    max_y = max(p[1] + side for p in xy.values())
    board_w = max_x + feed_length
    board_l = max_y + margin_y

    resonator = {
        "side_mm": side,
        "strip_length_mm": strip_length,
        "z0_res_ohm": z0,
        "feed_z0_ohm": z0,
    }
    qe_in = 1.0 / (fbw * float(M[0, 1]) ** 2)
    qe_out = 1.0 / (fbw * float(M[4, 5]) ** 2)
    tap_in = base.external_q_tap(qe_in, resonator, substrate)
    tap_out = base.external_q_tap(qe_out, resonator, substrate)
    y_in = xy[1][1] + tap_in
    y_out = xy[4][1] + tap_out

    # Horizontal neighbours use facing openings (electric curve); vertical
    # neighbours have like-facing openings (magnetic curve).  Feeds attach to
    # the solid west side of res1 and solid east side of res4.
    openings = {1: "east", 2: "east", 3: "west", 4: "west"}
    shapes = [{
        "id": "feed_in",
        "type": "polygon",
        "layer": "top",
        "points_mm": base._rect_polygon(
            0.0, y_in - trace_w / 2.0, xy[1][0], y_in + trace_w / 2.0
        ),
    }]
    for index in range(1, 5):
        x, y = xy[index]
        shapes.append({
            "id": f"res{index}",
            "type": "polygon",
            "layer": "top",
            "points_mm": base._open_loop_polygon(
                x, y, side, trace_w, opening_gap, openings[index]
            ),
        })
    shapes.append({
        "id": "feed_out",
        "type": "polygon",
        "layer": "top",
        "points_mm": base._rect_polygon(
            xy[4][0] + side, y_out - trace_w / 2.0,
            board_w, y_out + trace_w / 2.0,
        ),
    })

    centers = {
        f"res{idx}": _round_point((p[0] + side / 2.0, p[1] + side / 2.0))
        for idx, p in xy.items()
    }
    placed_gaps = {f"{i}-{j}": round(float(gap), 9) for (i, j), gap in gaps.items()}
    orientation_json = {f"{i}-{j}": value for (i, j), value in orientations.items()}
    design_log.extend([
        f"External-Q estimates: Qe_in={qe_in:.5f}, Qe_out={qe_out:.5f}; "
        f"tap distances={tap_in:.5f}/{tap_out:.5f} mm from the selected corners.",
        "Geometry fidelity remains empirical_geometry_first_pass: gap curves are "
        "magnitude-only and uncalibrated; signed coupling, parasitics, loss, and "
        "port loading require HFSS readback.",
    ])

    return {
        "schema": "metaclaw.filter-geometry/1.0",
        "units": "mm",
        "substrate": substrate,
        "board": {
            "w_mm": round(float(board_w), 6),
            "l_mm": round(float(board_l), 6),
        },
        "shapes": shapes,
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0,
             "y_mm": round(float(y_in), 6), "width_mm": round(float(trace_w), 6)},
            {"id": "P2", "edge": "east", "x_mm": round(float(board_w), 6),
             "y_mm": round(float(y_out), 6), "width_mm": round(float(trace_w), 6)},
        ],
        "meta": {
            "f0_hz": f0,
            "bw_hz": bw,
            "order": 4,
            "topology": "extended_box_4",
            "topology_edges": [[i, j] for i, j in sorted(EXTENDED_BOX_EDGES)],
            "notes": (
                "True two-branch 2x2 extended-box layout; empirical uncalibrated "
                "coupling gaps; full-wave fidelity is not claimed until an HFSS run."
            ),
        },
        "layout_diagnostics": {
            "layout": "sheared_2x2_box",
            "nominal_cells": {
                "res1": "upper_left", "res2": "lower_left",
                "res3": "upper_right", "res4": "lower_right",
            },
            "resonator_centers_mm": centers,
            "uncoupled_diagonal_pair": [2, 3],
            "diagonal_separation_definition": "axis_aligned_outer_bbox_clearance_lower_bound",
            "res2_res3_diagonal_separation_mm": round(diagonal_copper_clearance, 9),
            "res2_res3_bbox_clearance_mm": round(diagonal_copper_clearance, 9),
            "res2_res3_center_distance_mm": round(diagonal_center, 9),
            "horizontal_isolation_shear_mm": round(shear, 9),
            "largest_intended_gap_mm": round(largest_gap, 9),
            "required_diagonal_separation_mm": round(required_diagonal, 9),
            "required_diagonal_gap_ratio": diagonal_gap_ratio,
            "actual_diagonal_gap_ratio": round(diagonal_copper_clearance / largest_gap, 9),
            "diagonal_isolation_gate_passed": isolation_ok,
        },
        "couplings": {
            "k": target_couplings,
            "qe_in": round(qe_in, 9),
            "qe_out": round(qe_out, 9),
            "gaps_mm": placed_gaps,
            "orientations": orientation_json,
            "taps_mm_from_corner": {
                "input": round(tap_in, 9),
                "output": round(tap_out, 9),
            },
            "signed_coupling_fullwave_verified": False,
        },
        "fidelity": {
            "circuit": {
                "label": "not_evaluated_by_geometry_mapper",
                "claim": "Use filterlib.branched dense-grid diagnostics.",
            },
            "geometry": {
                "label": "empirical_geometry_first_pass",
                "fullwave_verified": False,
                "limitations": [
                    "uncalibrated_gap_magnitude_curves",
                    "signed_coupling_not_read_back",
                    "parasitics_and_loss_not_predicted",
                ],
            },
            "hfss": {"label": "not_run", "verified": False},
        },
        "design_log": design_log,
    }
