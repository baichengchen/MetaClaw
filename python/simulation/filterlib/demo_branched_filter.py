"""Flagship demo runner: agent-designed branched (cross-coupled) microstrip filter.

Pipeline (pinned interface contract, "Flagship demo runner" section):

    spec -> Cameron synthesis -> transversal N+2 matrix (branched form)
         -> folded N+2 matrix -> circuit S-parameters -> microstrip
         open-loop geometry -> SVG / DXF / JSON / .s2p artifacts
         -> design_report.md

Default spec: N=4 generalized Chebyshev bandpass, f0 = 2.44 GHz,
BW = 200 MHz, RL = 20 dB, transmission zeros at +/-j1.8 (lowpass
prototype), folded quadruplet topology, microstrip square open-loop
resonators on RO4350B.

All artifacts land in ``<repo>/output/filter_demo/<run-id>/``:

    geometry.yaml               pinned geometry schema + design_log + couplings
    layout.svg / layout.dxf     top-metal layout
    ideal_response.s2p          circuit-model S-parameters (Touchstone RI)
    ideal_metrics.yaml          band metrics measured from the ideal curve
    response.svg                S11/S21 in dB with the spec mask drawn
    coupling_transversal.yaml/.svg   branched (transversal) matrix + graph
    coupling_folded.yaml/.svg        folded matrix + graph
    topology_comparison.svg     (--show-branched) side-by-side topology graphs
                                with the two matrices' identical S-curves
    design_report.md            spec table, both matrices, metrics, design log

Flags:
    --show-branched   emit the side-by-side transversal-vs-folded comparison
    --hfss            full-wave validate geometry.yaml via filterlib.hfss_validate
                      (AEDT 2024.2 through PyAEDT; slow) and save an overlay SVG
                      plus hfss_metrics.yaml (f0 shift, BW, worst in-band RL,
                      zero frequencies)
    --correct         with --hfss: one correction iteration - scale all
                      resonator perimeters by f0_hfss/f0_target, re-run HFSS once

CLI (env metaclawsim)::

    conda run --no-capture-output -n metaclawsim python \
        python/simulation/filterlib/demo_branched_filter.py --show-branched

Honesty notes baked into the artifacts: the ideal response is the lossless
circuit model (coupling matrix), not full-wave; the geometry uses the
uncalibrated empirical CALIB coupling curves from filterlib.realization, so
a first HFSS pass is expected to detune by a few percent (that is what the
--correct iteration is for); the coupling-matrix S-parameters differ from
the monic-polynomial model by an exact global factor of -1 (reference-plane
rotation) - magnitudes are identical (see filterlib.synthesis docstring).
"""

from __future__ import annotations

import argparse
from metaclaw_core import yaml_io
from filterlib.artifact_io import write_artifact, plain_data
import math
import re
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from filterlib import export as fexport              # noqa: E402
from filterlib import realization                    # noqa: E402
from filterlib import response as fresponse          # noqa: E402
from filterlib import synthesis as fsynth            # noqa: E402
from filterlib.spec import FilterSpec                # noqa: E402
from touchstone_utils import parse_touchstone        # noqa: E402

REPO_ROOT = SIM_ROOT.parents[1]
DEFAULT_OUT_ROOT = REPO_ROOT / "output" / "filter_demo"

#: Demo spec mask: required stopband rejection outside the transmission
#: zeros (dB, negative).  HONESTY NOTE: for the default characteristic
#: (N=4, RL=20 dB, zeros +/-j1.8) the equiripple stopband lobes rebound to
#: -27.5 dB (measured from the exact circuit curve), NOT the ~35 dB the
#: build-spec notes estimated - so the demo mask is set at -25 dB, which
#: the design genuinely meets with margin.
S21_STOPBAND_MASK_DB = -25.0
#: Demo spec mask: worst allowed in-band insertion loss for the ideal
#: (lossless) circuit curve.
S21_PASSBAND_MASK_DB = -3.0

_EDGE_TOL = 1e-6


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] [demo] {message}", flush=True)


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.abs(np.asarray(x)) + 1e-300)


def bandpass_freq(w: float, f0_hz: float, bw_hz: float) -> float:
    """Bandpass frequency (Hz) mapping the lowpass-prototype frequency w
    through omega = (f0/bw)*(f/f0 - f0/f):  f = w*bw/2 + sqrt(f0^2 + (w*bw/2)^2)."""
    half = w * bw_hz / 2.0
    return half + math.sqrt(f0_hz * f0_hz + half * half)


def default_spec() -> FilterSpec:
    """The pinned flagship demo spec (folded quadruplet on RO4350B)."""
    return FilterSpec(
        f0_hz=2.44e9,
        bw_hz=200e6,
        order=4,
        return_loss_db=20.0,
        tx_zeros=[1.8, -1.8],
        topology="folded",
        technology="microstrip_open_loop",
        substrate=dict(realization.DEFAULT_SUBSTRATE),
    )


def _node_labels(N: int) -> List[str]:
    return ["S"] + [str(i) for i in range(1, N + 1)] + ["L"]


# ---------------------------------------------------------------------------
# Hand-drawn SVG: line chart
# ---------------------------------------------------------------------------

def _svg_open(width: float, height: float, embed_at: Optional[Tuple[float, float]] = None) -> str:
    pos = ""
    if embed_at is not None:
        pos = f'x="{embed_at[0]:.1f}" y="{embed_at[1]:.1f}" '
    return (f'<svg xmlns="http://www.w3.org/2000/svg" {pos}width="{width:.0f}" '
            f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" '
            f'font-family="Segoe UI, Helvetica, sans-serif">')


def _line_chart_svg(series: List[dict], *, title: str, x_label: str, y_label: str,
                    x_range: Tuple[float, float], y_range: Tuple[float, float],
                    masks: Sequence[dict] = (), vlines: Sequence[dict] = (),
                    width: float = 880.0, height: float = 460.0,
                    x_tick: float = 0.2, y_tick: float = 10.0,
                    caption: Optional[str] = None,
                    embed_at: Optional[Tuple[float, float]] = None) -> str:
    """Hand-drawn SVG line chart (no external libs).

    series: [{"name", "x", "y", "color", "dash"(opt)}], x in plot units,
    y clamped into y_range.  masks: [{"x0","x1","y0","y1","color","label"}]
    drawn as translucent forbidden regions.  vlines: [{"x","label","color"}].
    """
    ml, mr, mt, mb = 64.0, 20.0, 46.0, 58.0
    pw, ph = width - ml - mr, height - mt - mb
    x0, x1 = x_range
    y0, y1 = y_range  # y0 = bottom (most negative), y1 = top

    def X(v: float) -> float:
        return ml + (v - x0) / (x1 - x0) * pw

    def Y(v: float) -> float:
        v = min(max(v, y0), y1)
        return mt + (y1 - v) / (y1 - y0) * ph

    p: List[str] = [_svg_open(width, height, embed_at)]
    p.append(f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>')
    p.append(f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="15" '
             f'font-weight="bold" fill="#1e293b">{escape(title)}</text>')

    # gridlines + ticks
    nx = int(round((x1 - x0) / x_tick))
    for i in range(nx + 1):
        xv = x0 + i * x_tick
        px = X(xv)
        p.append(f'<line x1="{px:.1f}" y1="{mt:.1f}" x2="{px:.1f}" y2="{mt + ph:.1f}" '
                 f'stroke="#e2e8f0" stroke-width="1"/>')
        p.append(f'<text x="{px:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" '
                 f'font-size="11" fill="#475569">{xv:g}</text>')
    ny = int(round((y1 - y0) / y_tick))
    for i in range(ny + 1):
        yv = y0 + i * y_tick
        py = Y(yv)
        p.append(f'<line x1="{ml:.1f}" y1="{py:.1f}" x2="{ml + pw:.1f}" y2="{py:.1f}" '
                 f'stroke="#e2e8f0" stroke-width="1"/>')
        p.append(f'<text x="{ml - 8:.1f}" y="{py + 4:.1f}" text-anchor="end" '
                 f'font-size="11" fill="#475569">{yv:g}</text>')

    # spec-mask forbidden regions
    for m in masks:
        rx0, rx1 = X(max(m["x0"], x0)), X(min(m["x1"], x1))
        ry1, ry0 = Y(m["y1"]), Y(m["y0"])
        if rx1 <= rx0:
            continue
        color = m.get("color", "#dc2626")
        p.append(f'<rect x="{rx0:.1f}" y="{ry1:.1f}" width="{rx1 - rx0:.1f}" '
                 f'height="{ry0 - ry1:.1f}" fill="{color}" fill-opacity="0.08" '
                 f'stroke="{color}" stroke-opacity="0.55" stroke-width="1" '
                 f'stroke-dasharray="5 4"/>')
        if m.get("label"):
            p.append(f'<text x="{rx0 + 5:.1f}" y="{ry1 + 13:.1f}" font-size="10" '
                     f'fill="{color}">{escape(m["label"])}</text>')

    # vertical markers
    for v in vlines:
        px = X(v["x"])
        color = v.get("color", "#64748b")
        p.append(f'<line x1="{px:.1f}" y1="{mt:.1f}" x2="{px:.1f}" y2="{mt + ph:.1f}" '
                 f'stroke="{color}" stroke-width="1" stroke-dasharray="3 3"/>')
        if v.get("label"):
            p.append(f'<text x="{px + 3:.1f}" y="{mt + 12:.1f}" font-size="10" '
                     f'fill="{color}">{escape(v["label"])}</text>')

    # series
    for s in series:
        xs = np.asarray(s["x"], dtype=float)
        ys = np.asarray(s["y"], dtype=float)
        pts = " ".join(f"{X(float(xv)):.2f},{Y(float(yv)):.2f}" for xv, yv in zip(xs, ys))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        p.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" '
                 f'stroke-width="1.8"{dash}/>')

    # plot border
    p.append(f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
             f'fill="none" stroke="#94a3b8" stroke-width="1"/>')

    # legend (bottom-right inside the plot, on a translucent card)
    lx = ml + pw - 200.0
    ly = mt + ph - 18.0 * len(series) - 10.0
    p.append(f'<rect x="{lx - 8:.1f}" y="{ly - 14:.1f}" width="200" '
             f'height="{18 * len(series) + 12:.1f}" fill="#ffffff" fill-opacity="0.85" '
             f'stroke="#cbd5e1" stroke-width="0.8"/>')
    for i, s in enumerate(series):
        yy = ly + 18.0 * i
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        p.append(f'<line x1="{lx:.1f}" y1="{yy - 4:.1f}" x2="{lx + 26:.1f}" y2="{yy - 4:.1f}" '
                 f'stroke="{s["color"]}" stroke-width="2.2"{dash}/>')
        p.append(f'<text x="{lx + 32:.1f}" y="{yy:.1f}" font-size="11" '
                 f'fill="#334155">{escape(s["name"])}</text>')

    # axis titles
    p.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 22:.1f}" text-anchor="middle" '
             f'font-size="12" fill="#334155">{escape(x_label)}</text>')
    p.append(f'<text x="16" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="12" '
             f'fill="#334155" transform="rotate(-90 16 {mt + ph / 2:.1f})">'
             f'{escape(y_label)}</text>')
    if caption:
        p.append(f'<text x="{ml:.1f}" y="{height - 6:.1f}" font-size="10" '
                 f'fill="#64748b">{escape(caption)}</text>')
    p.append("</svg>")
    return "".join(p)


# ---------------------------------------------------------------------------
# Hand-drawn SVG: topology node-edge graphs
# ---------------------------------------------------------------------------

def _classify_coupling(i: int, j: int, kind: str) -> str:
    if i == j:
        return "self"
    if kind == "transversal":
        return "branch"
    return "mainline" if j - i == 1 else "cross"


def _topology_svg(M: np.ndarray, kind: str, title: str,
                  embed_at: Optional[Tuple[float, float]] = None
                  ) -> Tuple[str, float, float]:
    """Hand-drawn node-edge diagram of an N+2 coupling matrix.

    kind = "transversal": S and L at the sides, the N resonators stacked
    in the middle - N parallel branches S -> k -> L (the branched form).
    kind = "folded": S-1-...-N-L on a line, cross-couplings as dashed arcs.
    Edge stroke width scales with |M_ij|; cross/branch couplings are drawn
    visually distinct from mainline couplings (color + dash), negative
    (electric-type) couplings in red.  Returns (svg, width, height).
    """
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    N = n - 2
    labels = _node_labels(N)
    tol = 1e-6

    if kind == "transversal":
        width = 660.0
        row_h = 64.0
        top = 84.0
        height = top + N * row_h + 66.0
        pos = {0: (86.0, top + (N - 1) * row_h / 2.0),
               n - 1: (width - 86.0, top + (N - 1) * row_h / 2.0)}
        for k in range(1, N + 1):
            pos[k] = (width / 2.0, top + (k - 1) * row_h)
    elif kind == "folded":
        spacing = 104.0
        width = 150.0 + spacing * (n - 1)
        arc_max = 34.0 + 24.0 * max(N - 1, 1)
        line_y = 52.0 + arc_max + 26.0
        height = line_y + 96.0
        pos = {i: (75.0 + spacing * i, line_y) for i in range(n)}
    else:
        raise ValueError(f"unknown topology kind {kind!r}")

    off = np.abs(M - np.diag(np.diag(M)))
    max_off = float(off.max()) if off.max() > 0 else 1.0

    p: List[str] = [_svg_open(width, height, embed_at)]
    p.append(f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>')
    p.append(f'<text x="{width / 2:.1f}" y="26" text-anchor="middle" font-size="15" '
             f'font-weight="bold" fill="#1e293b">{escape(title)}</text>')

    # --- edges ---------------------------------------------------------
    for i in range(n):
        for j in range(i + 1, n):
            v = float(M[i, j])
            if abs(v) < tol:
                continue
            cls = _classify_coupling(i, j, kind)
            sw = 1.0 + 2.6 * abs(v) / max_off
            if cls == "mainline":
                color, dash = "#334155", ""
            else:  # branch / cross
                color = "#1d4ed8" if v > 0 else "#dc2626"
                dash = ' stroke-dasharray="7 4"' if cls == "cross" else ""
                if v < 0:
                    dash = ' stroke-dasharray="7 4"'
            x1, y1 = pos[i]
            x2, y2 = pos[j]
            if kind == "folded" and (j - i) > 1:
                h = 34.0 + 24.0 * (j - i - 1)
                mx = (x1 + x2) / 2.0
                p.append(f'<path d="M {x1:.1f} {y1 - 17:.1f} Q {mx:.1f} '
                         f'{y1 - 17 - 2 * h:.1f} {x2:.1f} {y2 - 17:.1f}" fill="none" '
                         f'stroke="{color}" stroke-width="{sw:.2f}"{dash}/>')
                p.append(f'<text x="{mx:.1f}" y="{y1 - 17 - h - 6:.1f}" '
                         f'text-anchor="middle" font-size="10.5" fill="{color}">'
                         f'M{labels[i]}{labels[j]}={v:+.4f}</text>')
            else:
                p.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                         f'stroke="{color}" stroke-width="{sw:.2f}"{dash}/>')
                if kind == "transversal":
                    frac = 0.30 if i == 0 else 0.70
                    lx = x1 + frac * (x2 - x1)
                    ly = y1 + frac * (y2 - y1) - 6.0
                    anchor = "end" if i == 0 else "start"
                else:
                    lx, ly = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - 8.0
                    anchor = "middle"
                p.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                         f'font-size="10.5" fill="{color}">'
                         f'M{labels[i]}{labels[j]}={v:+.4f}</text>')

    # --- nodes ---------------------------------------------------------
    for idx in range(n):
        x, y = pos[idx]
        if idx in (0, n - 1):  # ports as rounded squares
            p.append(f'<rect x="{x - 18:.1f}" y="{y - 18:.1f}" width="36" height="36" '
                     f'rx="7" fill="#eef2ff" stroke="#3730a3" stroke-width="1.6"/>')
        else:
            p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="17" fill="#f8fafc" '
                     f'stroke="#334155" stroke-width="1.5"/>')
        p.append(f'<text x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle" '
                 f'font-size="13" font-weight="bold" fill="#1e293b">'
                 f'{escape(labels[idx])}</text>')
        if 1 <= idx <= N and abs(M[idx, idx]) > tol:
            if kind == "transversal":
                lx, ly, anchor = x, y + 30.0, "middle"
            else:
                lx, ly, anchor = x, y + 33.0, "middle"
            p.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                     f'font-size="9.5" fill="#64748b">'
                     f'M{labels[idx]}{labels[idx]}={M[idx, idx]:+.4f}</text>')

    # --- legend ----------------------------------------------------------
    if kind == "transversal":
        legend = ("N parallel branches S-k-L (branched network); line width ~ |M|; "
                  "blue = positive, red dashed = negative coupling; "
                  "node sublabels = self-couplings (branch detuning)")
    else:
        legend = ("mainline S-1-...-N-L solid gray; cross-couplings as arcs "
                  "(dashed red = negative/electric); line width ~ |M|")
    p.append(f'<text x="{width / 2:.1f}" y="{height - 12:.1f}" text-anchor="middle" '
             f'font-size="10" fill="#64748b">{escape(legend)}</text>')
    p.append("</svg>")
    return "".join(p), width, height


def _topology_json(M: np.ndarray, kind: str) -> dict:
    """Serializable topology description of an N+2 coupling matrix."""
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    N = n - 2
    labels = _node_labels(N)
    couplings = []
    for i in range(n):
        for j in range(i, n):
            v = float(M[i, j])
            if abs(v) < 1e-9:
                continue
            couplings.append({
                "i": labels[i],
                "j": labels[j],
                "m": round(v, 6),
                "kind": _classify_coupling(i, j, kind),
            })
    return {
        "schema": "metaclaw.filter-topology/1.0",
        "topology": kind,
        "N": N,
        "labels": labels,
        "matrix": [[round(float(v), 9) for v in row] for row in M],
        "couplings": couplings,
    }


def _comparison_svg(M_t: np.ndarray, M_f: np.ndarray, f_ghz: np.ndarray,
                    resp_t: dict, resp_f: dict, closure_note: str) -> str:
    """Side-by-side transversal vs folded topology graphs over one chart of
    both matrices' (identical) S-curves - the topology-freedom demo."""
    svg_t, wt, ht = _topology_svg(M_t, "transversal",
                                  "Transversal (branched) topology",
                                  embed_at=(20.0, 46.0))
    svg_f, wf, hf = _topology_svg(M_f, "folded", "Folded (cross-coupled) topology",
                                  embed_at=(20.0 + wt + 30.0, 46.0))
    chart_w, chart_h = 900.0, 430.0
    total_w = max(20.0 + wt + 30.0 + wf + 20.0, chart_w + 40.0)
    chart_x = (total_w - chart_w) / 2.0
    chart_y = 46.0 + max(ht, hf) + 24.0
    total_h = chart_y + chart_h + 30.0

    chart = _line_chart_svg(
        [
            {"name": "|S21| transversal", "x": f_ghz, "y": _db(resp_t["S21"]),
             "color": "#1d4ed8"},
            {"name": "|S21| folded", "x": f_ghz, "y": _db(resp_f["S21"]),
             "color": "#06b6d4", "dash": "8 5"},
            {"name": "|S11| transversal", "x": f_ghz, "y": _db(resp_t["S11"]),
             "color": "#b45309"},
            {"name": "|S11| folded", "x": f_ghz, "y": _db(resp_f["S11"]),
             "color": "#f59e0b", "dash": "8 5"},
        ],
        title="Identical S-parameters from two different topologies",
        x_label="Frequency (GHz)", y_label="|S| (dB)",
        x_range=(float(f_ghz[0]), float(f_ghz[-1])), y_range=(-80.0, 0.0),
        width=chart_w, height=chart_h, caption=closure_note,
        embed_at=(chart_x, chart_y),
    )

    p = [_svg_open(total_w, total_h)]
    p.append(f'<rect x="0" y="0" width="{total_w:.0f}" height="{total_h:.0f}" fill="#ffffff"/>')
    p.append(f'<text x="{total_w / 2:.1f}" y="30" text-anchor="middle" font-size="17" '
             f'font-weight="bold" fill="#0f172a">Topology freedom: one filtering '
             f'characteristic, two coupling topologies</text>')
    p.append(svg_t)
    p.append(svg_f)
    p.append(chart)
    p.append("</svg>")
    return "".join(p)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _ideal_metrics(spec: FilterSpec, synth, M_t: np.ndarray, M_f: np.ndarray,
                   f_grid: np.ndarray, resp_t: dict, resp_f: dict) -> dict:
    """Band metrics measured from the ideal (lossless) circuit curves."""
    f0, bw = float(spec.f0_hz), float(spec.bw_hz)
    f_lo = bandpass_freq(-1.0, f0, bw)
    f_hi = bandpass_freq(+1.0, f0, bw)

    fine = np.linspace(f_lo, f_hi, 2001)
    rin = fresponse.cm_sparams_bandpass(M_f, fine, f0, bw)
    inband_max_s11_db = float(np.max(_db(rin["S11"])))
    inband_min_s21_db = float(np.min(_db(rin["S21"])))

    zero_freqs = sorted(bandpass_freq(float(w), f0, bw) for w in spec.tx_zeros)
    if zero_freqs:
        rz = fresponse.cm_sparams_bandpass(M_f, np.asarray(zero_freqs), f0, bw)
        s21_at_zeros_db = [float(v) for v in _db(rz["S21"])]
    else:
        s21_at_zeros_db = []

    s21_db_grid = _db(resp_f["S21"])
    stop_lo = stop_hi = None
    if zero_freqs:
        below = f_grid <= min(zero_freqs)
        above = f_grid >= max(zero_freqs)
        if np.any(below):
            stop_lo = float(np.max(s21_db_grid[below]))
        if np.any(above):
            stop_hi = float(np.max(s21_db_grid[above]))

    closure = float(np.max(np.abs(np.asarray(resp_t["S21"]) - np.asarray(resp_f["S21"]))))

    rl_mask_ok = inband_max_s11_db <= -float(spec.return_loss_db) + 0.05
    stopband_mask_ok = None
    if zero_freqs:
        stopband_mask_ok = all(
            v is None or v <= S21_STOPBAND_MASK_DB for v in (stop_lo, stop_hi))

    return {
        "band_edges_hz": [f_lo, f_hi],
        "tx_zeros_prototype": [float(w) for w in spec.tx_zeros],
        "tx_zero_freqs_hz": zero_freqs,
        "inband_max_s11_db": inband_max_s11_db,
        "achieved_return_loss_db": -inband_max_s11_db,
        "rl_mask_ok": rl_mask_ok,
        "inband_min_s21_db": inband_min_s21_db,
        "s21_at_zeros_db": s21_at_zeros_db,
        "stopband_max_s21_below_zeros_db": stop_lo,
        "stopband_max_s21_above_zeros_db": stop_hi,
        "stopband_mask_db": S21_STOPBAND_MASK_DB if zero_freqs else None,
        "stopband_mask_ok": stopband_mask_ok,
        "topology_closure_max_dS21": closure,
        "eps": float(synth.eps),
        "eps_r": float(synth.eps_r),
    }


def _extract_band_metrics(f_hz: np.ndarray, s11_db: np.ndarray, s21_db: np.ndarray,
                          f0_target: float, f_lo_spec: float, f_hi_spec: float) -> dict:
    """Band metrics from a measured/simulated |S| curve: -3 dB band around
    the S21 peak, f0 estimate (geometric mean of the edges), worst in-band
    return loss over the SPEC passband, and transmission-zero (notch)
    frequencies as local S21 minima below -30 dB."""
    f_hz = np.asarray(f_hz, dtype=float)
    s11_db = np.asarray(s11_db, dtype=float)
    s21_db = np.asarray(s21_db, dtype=float)
    i_pk = int(np.argmax(s21_db))
    peak = float(s21_db[i_pk])
    target = peak - 3.0

    def _cross(step: int) -> Optional[float]:
        i = i_pk
        while 0 <= i + step < f_hz.size:
            j = i + step
            if s21_db[j] < target:
                # linear interpolation between i and j
                x0, x1 = f_hz[i], f_hz[j]
                y0, y1 = s21_db[i], s21_db[j]
                if y1 == y0:
                    return float(x1)
                return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))
            i = j
        return None

    f3_lo, f3_hi = _cross(-1), _cross(+1)
    f0_est = bw_est = None
    if f3_lo is not None and f3_hi is not None:
        f0_est = math.sqrt(f3_lo * f3_hi)
        bw_est = f3_hi - f3_lo

    inband = (f_hz >= f_lo_spec) & (f_hz <= f_hi_spec)
    worst_rl_db = float(np.max(s11_db[inband])) if np.any(inband) else None

    zeros: List[float] = []
    for i in range(1, f_hz.size - 1):
        if s21_db[i] < -30.0 and s21_db[i] <= s21_db[i - 1] and s21_db[i] <= s21_db[i + 1]:
            if not zeros or f_hz[i] - zeros[-1] > (f_hz[-1] - f_hz[0]) / 200.0:
                zeros.append(float(f_hz[i]))

    return {
        "s21_peak_db": peak,
        "f0_est_hz": f0_est,
        "f0_target_hz": float(f0_target),
        "f0_shift_pct": (100.0 * (f0_est - f0_target) / f0_target) if f0_est else None,
        "bw_3db_hz": bw_est,
        "worst_inband_rl_db": worst_rl_db,
        "zero_freqs_hz": zeros,
    }


# ---------------------------------------------------------------------------
# Geometry correction (one --correct iteration)
# ---------------------------------------------------------------------------

def _rect_points(x0: float, y0: float, x1: float, y1: float) -> List[List[float]]:
    return [[round(x0, 6), round(y0, 6)], [round(x1, 6), round(y0, 6)],
            [round(x1, 6), round(y1, 6)], [round(x0, 6), round(y1, 6)]]


def _scale_resonators(geom: dict, factor: float, log: List[str]) -> dict:
    """One correction iteration: scale every resonator polygon about its own
    centroid by ``factor`` (= f0_hfss / f0_target; perimeter ~ 1/f), then
    re-attach the feed rectangles to the moved resonator edges.  Feeds and
    board stay unchanged otherwise."""
    g = deepcopy(geom)
    shapes = {s["id"]: s for s in g["shapes"]}
    res_ids = sorted((sid for sid in shapes if re.fullmatch(r"res\d+", sid)),
                     key=lambda s: int(s[3:]))
    if not res_ids:
        raise ValueError("geometry has no resonator shapes (ids res1..resN)")
    for sid in res_ids:
        pts = np.asarray(shapes[sid]["points_mm"], dtype=float)
        c = pts.mean(axis=0)
        pts = c + factor * (pts - c)
        shapes[sid]["points_mm"] = [[round(float(x), 6), round(float(y), 6)]
                                    for x, y in pts]
    board_w = float(g["board"]["w_mm"])
    board_l = float(g["board"]["l_mm"])
    if "feed_in" in shapes:
        ys = [p[1] for p in shapes["feed_in"]["points_mm"]]
        x_new = min(p[0] for p in shapes[res_ids[0]]["points_mm"])
        shapes["feed_in"]["points_mm"] = _rect_points(0.0, min(ys), x_new, max(ys))
    if "feed_out" in shapes:
        ys = [p[1] for p in shapes["feed_out"]["points_mm"]]
        x_new = max(p[0] for p in shapes[res_ids[-1]]["points_mm"])
        shapes["feed_out"]["points_mm"] = _rect_points(x_new, min(ys), board_w, max(ys))
    outside = [
        sid for sid, s in shapes.items()
        if any(p[0] < -_EDGE_TOL or p[0] > board_w + _EDGE_TOL
               or p[1] < -_EDGE_TOL or p[1] > board_l + _EDGE_TOL
               for p in s["points_mm"])
    ]
    if outside:
        log.append(f"WARNING: correction scaling pushed shapes {outside} outside "
                   f"the board - HFSS validation will reject this geometry.")
    note = (f"correction iteration: resonator perimeters scaled by "
            f"{factor:.5f} (f0_hfss/f0_target), feeds re-attached")
    g["meta"]["notes"] = f"{g['meta'].get('notes', '')} | {note}"
    log.append(f"Correction: scaled res1..res{len(res_ids)} polygons about their "
               f"centroids by {factor:.5f}; feed rectangles re-attached to the "
               f"moved resonator edges.")
    return g


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _matrix_markdown(M: np.ndarray) -> str:
    M = np.asarray(M, dtype=float)
    N = M.shape[0] - 2
    labels = _node_labels(N)

    def fmt(v: float) -> str:
        return "0" if abs(v) < 5e-7 else f"{v:+.4f}"

    lines = ["| | " + " | ".join(labels) + " |",
             "|---|" + "---|" * len(labels)]
    for i, row in enumerate(M):
        lines.append("| **" + labels[i] + "** | " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def _fmt_db(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.2f} dB"


def _fmt_ghz(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v / 1e9:.4f} GHz"


def _fmt_mhz(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v / 1e6:.1f} MHz"


def _fmt_pct(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:+.2f}%"


def _geometry_summary(geom: dict) -> List[Tuple[str, str]]:
    shapes = {s["id"]: s for s in geom["shapes"]}
    res_ids = sorted((sid for sid in shapes if re.fullmatch(r"res\d+", sid)),
                     key=lambda s: int(s[3:]))
    rows: List[Tuple[str, str]] = [
        ("Board (w x l)", f"{geom['board']['w_mm']:g} x {geom['board']['l_mm']:g} mm"),
        ("Substrate", f"{geom['substrate'].get('name', 'custom')} "
                      f"(er={geom['substrate']['er']:g}, h={geom['substrate']['h_mm']:g} mm, "
                      f"tand={geom['substrate'].get('tand', 0):g})"),
        ("Shapes", f"{len(geom['shapes'])} polygons ({len(res_ids)} resonators + 2 feeds)"),
    ]
    if res_ids:
        pts = np.asarray(shapes[res_ids[0]]["points_mm"], dtype=float)
        side = float(pts[:, 0].max() - pts[:, 0].min())
        rows.append(("Resonator outer side", f"{side:.3f} mm"))
    if geom.get("ports"):
        rows.append(("Feed trace width", f"{geom['ports'][0]['width_mm']:g} mm"))
    cpl = geom.get("couplings", {})
    if cpl:
        gaps = ", ".join(f"{k}: {v:.3f}" for k, v in sorted(cpl.get("gaps_mm", {}).items()))
        rows.append(("Coupling gaps (mm)", gaps or "n/a"))
        rows.append(("External Q (in/out)", f"{cpl.get('qe_in', 'n/a')} / {cpl.get('qe_out', 'n/a')}"))
        taps = cpl.get("taps_mm_from_corner", {})
        rows.append(("Tap points (mm from corner)",
                     f"in {taps.get('input', 'n/a')}, out {taps.get('output', 'n/a')}"))
    return rows


def _build_report(run_id: str, spec: FilterSpec, synth, M_t: np.ndarray,
                  M_f: np.ndarray, geom: dict, metrics: dict,
                  artifacts: Dict[str, str], pipeline_log: List[str],
                  hfss_section: Optional[str] = None) -> str:
    f0, bw = float(spec.f0_hz), float(spec.bw_hz)
    sub = spec.substrate or realization.DEFAULT_SUBSTRATE
    zeros_txt = ", ".join(f"{w:+g}j" for w in spec.tx_zeros) if spec.tx_zeros else "none (all-pole)"
    zero_rows = ""
    for wproto, fz, s21z in zip(sorted(spec.tx_zeros),
                                metrics["tx_zero_freqs_hz"],
                                metrics["s21_at_zeros_db"]):
        zero_rows += (f"| omega = {wproto:+g} | {fz / 1e9:.4f} GHz | "
                      f"{s21z:.1f} dB |\n")

    stop_lo = metrics["stopband_max_s21_below_zeros_db"]
    stop_hi = metrics["stopband_max_s21_above_zeros_db"]

    md = f"""# MetaClaw filter design report - run `{run_id}`

Generated {datetime.now():%Y-%m-%d %H:%M:%S} by
`python/simulation/filterlib/demo_branched_filter.py` (agent-driven pipeline:
Cameron synthesis -> branched transversal matrix -> folded matrix -> circuit
S-parameters -> microstrip open-loop geometry -> exports).

## Specification

| Parameter | Value |
|---|---|
| Center frequency f0 | {f0 / 1e9:.4f} GHz |
| Equal-ripple bandwidth | {bw / 1e6:.1f} MHz (FBW {100 * bw / f0:.2f}%) |
| Order N | {spec.order} |
| Return loss | {spec.return_loss_db:g} dB |
| Transmission zeros (prototype) | {zeros_txt} |
| Topology | {spec.topology} |
| Technology | {spec.technology} |
| Substrate | {sub.get('name', 'custom')} (er={sub['er']:g}, h={sub['h_mm']:g} mm, tand={sub.get('tand', 0):g}) |
| Port impedance | {spec.z0:g} ohm |

## Synthesis

Cameron generalized Chebyshev synthesis (recursive polynomial technique):
eps = {synth.eps:.6f}, eps_r = {synth.eps_r:g}, {len(synth.tx_zeros)} finite
transmission zero(s).  The transversal N+2 matrix realizes the characteristic
as **{spec.order} parallel source->resonator->load branches** (a branched
network no cascaded-ladder methodology produces); an orthogonal Givens-type
rotation sequence then folds it into the cross-coupled form actually laid out.

## Coupling matrix - transversal (branched) form

{_matrix_markdown(M_t)}

## Coupling matrix - folded (cross-coupled) form

{_matrix_markdown(M_f)}

Both matrices produce the **same** S-parameters: max |dS21| =
{metrics['topology_closure_max_dS21']:.3e} (complex, over the analysis grid).

## Ideal response metrics (lossless circuit model, folded matrix)

| Metric | Value |
|---|---|
| Equal-ripple band edges | {metrics['band_edges_hz'][0] / 1e9:.4f} - {metrics['band_edges_hz'][1] / 1e9:.4f} GHz |
| In-band max \\|S11\\| | {metrics['inband_max_s11_db']:.2f} dB |
| Achieved equiripple return loss | {metrics['achieved_return_loss_db']:.2f} dB (spec {spec.return_loss_db:g} dB) - {'PASS' if metrics['rl_mask_ok'] else 'FAIL'} |
| In-band min \\|S21\\| | {metrics['inband_min_s21_db']:.4f} dB |
| Stopband max \\|S21\\| below zeros | {_fmt_db(stop_lo)} (mask {S21_STOPBAND_MASK_DB:g} dB) |
| Stopband max \\|S21\\| above zeros | {_fmt_db(stop_hi)} (mask {S21_STOPBAND_MASK_DB:g} dB) |
| Stopband mask ({-S21_STOPBAND_MASK_DB:g} dB rejection beyond zeros) | {'PASS' if metrics['stopband_mask_ok'] else ('n/a' if metrics['stopband_mask_ok'] is None else 'FAIL')} |

### Transmission zeros

| Prototype zero | Bandpass frequency | \\|S21\\| at zero |
|---|---|---|
{zero_rows if zero_rows else '| - | - | - |'}

## Geometry summary

| Item | Value |
|---|---|
"""
    for k, v in _geometry_summary(geom):
        md += f"| {k} | {v} |\n"

    md += "\n## Design log (realization engine)\n\n"
    for i, line in enumerate(geom.get("design_log", []), start=1):
        md += f"{i}. {line}\n"

    md += "\n## Pipeline log (demo runner)\n\n"
    for i, line in enumerate(pipeline_log, start=1):
        md += f"{i}. {line}\n"

    md += "\n## Artifacts\n\n| File | Description |\n|---|---|\n"
    descriptions = {
        "geometry.yaml": "pinned geometry schema + design_log + couplings",
        "layout.svg": "annotated top-metal layout",
        "layout.dxf": "minimal ASCII DXF (LWPOLYLINE per shape)",
        "ideal_response.s2p": "circuit-model S-parameters (Touchstone, RI, Hz)",
        "ideal_metrics.yaml": "band metrics measured from the ideal curve",
        "response.svg": "S11/S21 in dB with spec mask",
        "coupling_transversal.yaml": "branched transversal matrix (YAML)",
        "coupling_transversal.svg": "branched topology node-edge graph",
        "coupling_folded.yaml": "folded matrix (YAML)",
        "coupling_folded.svg": "folded topology node-edge graph",
        "topology_comparison.svg": "side-by-side topologies + identical S-curves",
        "design_report.md": "this report",
        "hfss_response.s2p": "HFSS full-wave S-parameters",
        "hfss_overlay.svg": "circuit vs HFSS overlay",
        "hfss_metrics.yaml": "HFSS band metrics (f0 shift, BW, worst in-band RL, zeros)",
        "geometry_corrected.yaml": "geometry after the one correction iteration",
        "hfss_response_corrected.s2p": "HFSS S-parameters after correction",
        "hfss_overlay_corrected.svg": "circuit vs corrected-HFSS overlay",
    }
    for name in artifacts:
        md += f"| `{name}` | {descriptions.get(name, '-')} |\n"

    if hfss_section:
        md += hfss_section

    md += """
## Honest limitations

- The "ideal" curves are the **lossless coupling-matrix circuit model**, not
  full-wave results.  Conductor/dielectric loss and layout parasitics are not
  in them.
- Gap dimensions come from the **uncalibrated** empirical coupling curves in
  `filterlib.realization.CALIB` (engineering estimates in the Hong & Lancaster
  exponential form, not regression fits).  A first HFSS pass is expected to
  detune by a few percent; the `--hfss --correct` path performs one
  resonator-perimeter correction iteration.
- Coupling-matrix S-parameters differ from the monic-polynomial model by an
  exact global factor of -1 (180-degree reference-plane rotation at both
  ports); magnitudes are identical (see `filterlib.synthesis` docstring).
"""
    return md


# ---------------------------------------------------------------------------
# HFSS validation branch
# ---------------------------------------------------------------------------

def _hfss_overlay_svg(f_grid: np.ndarray, resp_circuit: dict,
                      hfss_res: dict, title: str) -> str:
    fh = np.asarray(hfss_res["f_hz"], dtype=float)
    return _line_chart_svg(
        [
            {"name": "|S21| circuit", "x": f_grid / 1e9, "y": _db(resp_circuit["S21"]),
             "color": "#1d4ed8"},
            {"name": "|S21| HFSS", "x": fh / 1e9,
             "y": np.asarray(hfss_res["s21_db"], dtype=float),
             "color": "#06b6d4", "dash": "8 5"},
            {"name": "|S11| circuit", "x": f_grid / 1e9, "y": _db(resp_circuit["S11"]),
             "color": "#b45309"},
            {"name": "|S11| HFSS", "x": fh / 1e9,
             "y": np.asarray(hfss_res["s11_db"], dtype=float),
             "color": "#f59e0b", "dash": "8 5"},
        ],
        title=title, x_label="Frequency (GHz)", y_label="|S| (dB)",
        x_range=(float(f_grid[0]) / 1e9, float(f_grid[-1]) / 1e9),
        y_range=(-80.0, 0.0),
        caption="Circuit = lossless coupling-matrix model; HFSS = full-wave driven modal.",
    )


def _run_hfss(spec: FilterSpec, geom: dict, geom_path: Path, out_dir: Path,
              f_grid: np.ndarray, resp_f: dict, metrics: dict,
              pipeline_log: List[str], artifacts: Dict[str, str],
              correct: bool, hfss_npts: int, version: str) -> Tuple[dict, str]:
    """--hfss branch: validate, save overlay + metrics; optional --correct
    iteration.  Returns (hfss_info, report_section_markdown)."""
    from filterlib import hfss_validate  # heavy import, only when requested

    f0 = float(spec.f0_hz)
    f_lo, f_hi = metrics["band_edges_hz"]
    fstart, fstop = float(f_grid[0]), float(f_grid[-1])
    info: Dict[str, Any] = {"iterations": []}
    section = "\n## HFSS full-wave validation\n\n"

    _log("HFSS validation, iteration 1 (this launches AEDT and can take minutes)")
    pipeline_log.append("HFSS iteration 1: validating geometry.yaml in AEDT "
                        f"{version} (driven modal, {fstart / 1e9:g}-{fstop / 1e9:g} GHz).")
    res1 = hfss_validate.validate_geometry(
        geom_path, fstart, fstop, npts=hfss_npts,
        out_s2p=out_dir / "hfss_response.s2p",
        project_dir=out_dir / "hfss", version=version,
    )
    met1 = _extract_band_metrics(np.asarray(res1["f_hz"]),
                                 np.asarray(res1["s11_db"]),
                                 np.asarray(res1["s21_db"]), f0, f_lo, f_hi)
    met1["iteration"] = 1
    info["iterations"].append(met1)
    (out_dir / "hfss_overlay.svg").write_text(
        _hfss_overlay_svg(f_grid, resp_f, res1, "Circuit model vs HFSS (iteration 1)"),
        encoding="utf-8")
    artifacts["hfss_response.s2p"] = str(out_dir / "hfss_response.s2p")
    artifacts["hfss_overlay.svg"] = str(out_dir / "hfss_overlay.svg")
    pipeline_log.append(
        f"HFSS iteration 1 metrics: f0={_fmt_ghz(met1['f0_est_hz'])} "
        f"(shift {_fmt_pct(met1['f0_shift_pct'])}), "
        f"BW={_fmt_mhz(met1['bw_3db_hz'])}, "
        f"worst in-band RL={_fmt_db(met1['worst_inband_rl_db'])}, "
        f"zeros at {[round(z / 1e9, 4) for z in met1['zero_freqs_hz']]} GHz.")
    section += (f"Iteration 1: f0 = {_fmt_ghz(met1['f0_est_hz'])} "
                f"(target {f0 / 1e9:.4f} GHz, shift "
                f"{_fmt_pct(met1['f0_shift_pct'])}), "
                f"-3 dB BW = {_fmt_mhz(met1['bw_3db_hz'])}, "
                f"worst in-band RL = {_fmt_db(met1['worst_inband_rl_db'])}, "
                f"zeros near {[round(z / 1e9, 4) for z in met1['zero_freqs_hz']]} GHz.\n\n")

    if correct:
        if not met1["f0_est_hz"]:
            pipeline_log.append("Correction SKIPPED: could not estimate f0 from the "
                                "HFSS curve (no -3 dB band found).")
            section += "Correction skipped: no -3 dB band found in iteration 1.\n"
        else:
            factor = met1["f0_est_hz"] / f0
            geom2 = _scale_resonators(geom, factor, pipeline_log)
            geom2_path = out_dir / "geometry_corrected.yaml"
            fexport.write_geometry_yaml(str(geom2_path), geom2)
            artifacts["geometry_corrected.yaml"] = str(geom2_path)
            _log(f"HFSS validation, iteration 2 (perimeters scaled by {factor:.5f})")
            res2 = hfss_validate.validate_geometry(
                geom2_path, fstart, fstop, npts=hfss_npts,
                out_s2p=out_dir / "hfss_response_corrected.s2p",
                project_dir=out_dir / "hfss_corrected", version=version,
            )
            met2 = _extract_band_metrics(np.asarray(res2["f_hz"]),
                                         np.asarray(res2["s11_db"]),
                                         np.asarray(res2["s21_db"]), f0, f_lo, f_hi)
            met2["iteration"] = 2
            met2["perimeter_scale_factor"] = factor
            info["iterations"].append(met2)
            (out_dir / "hfss_overlay_corrected.svg").write_text(
                _hfss_overlay_svg(f_grid, resp_f, res2,
                                  "Circuit model vs HFSS (after correction)"),
                encoding="utf-8")
            artifacts["hfss_response_corrected.s2p"] = str(
                out_dir / "hfss_response_corrected.s2p")
            artifacts["hfss_overlay_corrected.svg"] = str(
                out_dir / "hfss_overlay_corrected.svg")
            pipeline_log.append(
                f"HFSS iteration 2 metrics: f0={_fmt_ghz(met2['f0_est_hz'])} "
                f"(shift {_fmt_pct(met2['f0_shift_pct'])}), "
                f"worst in-band RL={_fmt_db(met2['worst_inband_rl_db'])}.")
            section += (f"Iteration 2 (perimeters x {factor:.5f}): f0 = "
                        f"{_fmt_ghz(met2['f0_est_hz'])} "
                        f"(shift {_fmt_pct(met2['f0_shift_pct'])}), "
                        f"worst in-band RL = {_fmt_db(met2['worst_inband_rl_db'])}.\n")

    write_artifact(out_dir / "hfss_metrics.yaml", info)
    artifacts["hfss_metrics.yaml"] = str(out_dir / "hfss_metrics.yaml")
    return info, section


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_demo(spec: Optional[FilterSpec] = None, out_dir: Optional[Path] = None,
             fstart_hz: float = 1.8e9, fstop_hz: float = 3.2e9, npts: int = 801,
             show_branched: bool = False, hfss: bool = False, correct: bool = False,
             hfss_npts: int = 401, version: str = "2024.2") -> dict:
    """Run the full demo pipeline; returns {"out_dir", "artifacts", "metrics",
    "hfss"}.  All artifact files are written under ``out_dir``."""
    t0 = time.monotonic()
    if spec is None:
        spec = default_spec()
    if spec.substrate is None:
        spec.substrate = dict(realization.DEFAULT_SUBSTRATE)
    if correct and not hfss:
        raise ValueError("--correct requires --hfss")

    if out_dir is None:
        out_dir = DEFAULT_OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = out_dir.name
    _log(f"run {run_id} -> {out_dir}")

    pipeline_log: List[str] = []
    artifacts: Dict[str, str] = {}
    f0, bw = float(spec.f0_hz), float(spec.bw_hz)

    # 1. synthesis --------------------------------------------------------
    synth = fsynth.generalized_chebyshev(spec.order, spec.return_loss_db, spec.tx_zeros)
    pipeline_log.append(
        f"Synthesized generalized Chebyshev polynomials: N={spec.order}, "
        f"RL={spec.return_loss_db:g} dB, prototype zeros {spec.tx_zeros or 'none'} "
        f"-> eps={synth.eps:.6f}, eps_r={synth.eps_r:g}.")
    _log(pipeline_log[-1])

    # 2. transversal (branched) matrix -------------------------------------
    M_t = fsynth.transversal_matrix(synth)
    pipeline_log.append(
        f"Built N+2 transversal coupling matrix: {spec.order} parallel "
        f"source->resonator->load branches (branched network).")
    _log(pipeline_log[-1])

    # 3. folded matrix ------------------------------------------------------
    M_f = fsynth.rotate_to_folded(M_t)
    cross = [(i, j) for i in range(1, spec.order + 1)
             for j in range(i + 2, spec.order + 1) if abs(M_f[i, j]) > 1e-6]
    pipeline_log.append(
        f"Rotated to folded canonical form; cross-coupling(s) "
        f"{cross if cross else 'none'} realize the transmission zeros.")
    _log(pipeline_log[-1])

    # 4. circuit S-parameters ----------------------------------------------
    f_grid = np.linspace(fstart_hz, fstop_hz, int(npts))
    resp_f = fresponse.cm_sparams_bandpass(M_f, f_grid, f0, bw)
    resp_t = fresponse.cm_sparams_bandpass(M_t, f_grid, f0, bw)
    metrics = _ideal_metrics(spec, synth, M_t, M_f, f_grid, resp_t, resp_f)
    pipeline_log.append(
        f"Evaluated circuit S-parameters on {int(npts)} points "
        f"{fstart_hz / 1e9:g}-{fstop_hz / 1e9:g} GHz; achieved equiripple RL "
        f"{metrics['achieved_return_loss_db']:.2f} dB; transversal-vs-folded "
        f"closure max|dS21|={metrics['topology_closure_max_dS21']:.2e}.")
    _log(pipeline_log[-1])

    # 5. geometry -----------------------------------------------------------
    geom = realization.design_open_loop_filter(spec, M_f)
    pipeline_log.append(
        f"Mapped folded matrix to microstrip open-loop geometry: board "
        f"{geom['board']['w_mm']:g} x {geom['board']['l_mm']:g} mm, "
        f"{len(geom['shapes'])} polygons ({len(geom['design_log'])} design-log steps).")
    _log(pipeline_log[-1])

    # 6. artifacts -----------------------------------------------------------
    geom_path = out_dir / "geometry.yaml"
    fexport.write_geometry_yaml(str(geom_path), geom)
    artifacts["geometry.yaml"] = str(geom_path)

    (out_dir / "layout.svg").write_text(fexport.geometry_svg(geom, annotate=True),
                                        encoding="utf-8")
    artifacts["layout.svg"] = str(out_dir / "layout.svg")

    fexport.write_dxf(str(out_dir / "layout.dxf"), geom)
    artifacts["layout.dxf"] = str(out_dir / "layout.dxf")

    s2p_path = out_dir / "ideal_response.s2p"
    fexport.write_touchstone(str(s2p_path), f_grid, resp_f, z0=float(spec.z0))
    parsed = parse_touchstone(str(s2p_path))
    if parsed.get("n_ports") != 2 or parsed.get("parse_errors"):
        raise RuntimeError(
            f"ideal_response.s2p failed the touchstone_utils round-trip: "
            f"{parsed.get('parse_errors')}")
    artifacts["ideal_response.s2p"] = str(s2p_path)
    pipeline_log.append(
        f"Wrote ideal_response.s2p ({parsed['n_points']} points) and verified it "
        f"parses cleanly with touchstone_utils.parse_touchstone.")
    _log(pipeline_log[-1])

    write_artifact(out_dir / "ideal_metrics.yaml", metrics)
    artifacts["ideal_metrics.yaml"] = str(out_dir / "ideal_metrics.yaml")

    # response chart with spec mask
    f_lo, f_hi = metrics["band_edges_hz"]
    masks = [{
        "x0": f_lo / 1e9, "x1": f_hi / 1e9, "y0": -float(spec.return_loss_db),
        "y1": 0.0, "color": "#dc2626",
        "label": f"S11 forbidden (RL >= {spec.return_loss_db:g} dB)",
    }, {
        "x0": f_lo / 1e9, "x1": f_hi / 1e9, "y0": -80.0,
        "y1": S21_PASSBAND_MASK_DB, "color": "#7c3aed",
        "label": f"S21 forbidden (IL <= {-S21_PASSBAND_MASK_DB:g} dB)",
    }]
    vlines = []
    zf = metrics["tx_zero_freqs_hz"]
    if zf:
        masks.append({"x0": fstart_hz / 1e9, "x1": min(zf) / 1e9,
                      "y0": S21_STOPBAND_MASK_DB, "y1": 0.0, "color": "#ea580c",
                      "label": f"S21 forbidden (rej >= {-S21_STOPBAND_MASK_DB:g} dB)"})
        masks.append({"x0": max(zf) / 1e9, "x1": fstop_hz / 1e9,
                      "y0": S21_STOPBAND_MASK_DB, "y1": 0.0, "color": "#ea580c",
                      "label": f"S21 forbidden (rej >= {-S21_STOPBAND_MASK_DB:g} dB)"})
        for wproto, fz in zip(sorted(spec.tx_zeros), zf):
            vlines.append({"x": fz / 1e9, "label": f"fz({wproto:+g})"})
    response_svg = _line_chart_svg(
        [
            {"name": "|S21| ideal", "x": f_grid / 1e9, "y": _db(resp_f["S21"]),
             "color": "#1d4ed8"},
            {"name": "|S11| ideal", "x": f_grid / 1e9, "y": _db(resp_f["S11"]),
             "color": "#b45309"},
        ],
        title=(f"Ideal response - N={spec.order} generalized Chebyshev, "
               f"f0={f0 / 1e9:g} GHz, BW={bw / 1e6:g} MHz, RL={spec.return_loss_db:g} dB"),
        x_label="Frequency (GHz)", y_label="|S| (dB)",
        x_range=(fstart_hz / 1e9, fstop_hz / 1e9), y_range=(-80.0, 0.0),
        masks=masks, vlines=vlines,
        caption=("Lossless coupling-matrix circuit model (folded topology); "
                 "shaded regions are spec-mask forbidden zones."),
    )
    (out_dir / "response.svg").write_text(response_svg, encoding="utf-8")
    artifacts["response.svg"] = str(out_dir / "response.svg")

    # coupling matrices: JSON + topology graphs
    for name, M, kind, title in (
        ("coupling_transversal", M_t, "transversal",
         "Transversal (branched) topology"),
        ("coupling_folded", M_f, "folded", "Folded (cross-coupled) topology"),
    ):
        write_artifact(out_dir / f"{name}.yaml", _topology_json(M, kind))
        artifacts[f"{name}.yaml"] = str(out_dir / f"{name}.yaml")
        svg, _, _ = _topology_svg(M, kind, title)
        (out_dir / f"{name}.svg").write_text(svg, encoding="utf-8")
        artifacts[f"{name}.svg"] = str(out_dir / f"{name}.svg")
    pipeline_log.append("Wrote coupling matrices (YAML) and hand-drawn topology "
                        "graphs (SVG) for both the branched and folded forms.")
    _log(pipeline_log[-1])

    if show_branched:
        note = (f"max |S21_transversal - S21_folded| = "
                f"{metrics['topology_closure_max_dS21']:.2e} (complex, linear) - "
                f"the two topologies are exactly equivalent.")
        (out_dir / "topology_comparison.svg").write_text(
            _comparison_svg(M_t, M_f, f_grid / 1e9, resp_t, resp_f, note),
            encoding="utf-8")
        artifacts["topology_comparison.svg"] = str(out_dir / "topology_comparison.svg")
        pipeline_log.append("Wrote topology_comparison.svg: side-by-side branched "
                            "vs folded graphs over their identical S-curves.")
        _log(pipeline_log[-1])

    # 7. optional HFSS validation -------------------------------------------
    hfss_info: Optional[dict] = None
    hfss_section: Optional[str] = None
    if hfss:
        hfss_info, hfss_section = _run_hfss(
            spec, geom, geom_path, out_dir, f_grid, resp_f, metrics,
            pipeline_log, artifacts, correct, hfss_npts, version)

    # 8. report ---------------------------------------------------------------
    artifacts["design_report.md"] = str(out_dir / "design_report.md")
    report = _build_report(run_id, spec, synth, M_t, M_f, geom, metrics,
                           artifacts, pipeline_log, hfss_section)
    (out_dir / "design_report.md").write_text(report, encoding="utf-8")

    _log(f"done in {time.monotonic() - t0:.1f} s; {len(artifacts)} artifacts in {out_dir}")
    _log(f"achieved in-band max |S11| = {metrics['inband_max_s11_db']:.2f} dB "
         f"(equiripple RL {metrics['achieved_return_loss_db']:.2f} dB)")
    for wproto, fz, s21z in zip(sorted(spec.tx_zeros), metrics["tx_zero_freqs_hz"],
                                metrics["s21_at_zeros_db"]):
        _log(f"|S21| at zero omega={wproto:+g} (f={fz / 1e9:.4f} GHz): {s21z:.1f} dB")

    return {"out_dir": str(out_dir), "artifacts": artifacts, "metrics": metrics,
            "hfss": hfss_info}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_zeros(text: str) -> List[float]:
    return [float(tok) for tok in re.split(r"[,;\s]+", text.strip()) if tok]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="demo_branched_filter",
        description=("Flagship demo: agent-designed branched (cross-coupled) "
                     "microstrip filter - spec in, geometry and S-parameters out."))
    parser.add_argument("--f0", type=float, default=2.44e9,
                        help="Center frequency in Hz (default 2.44e9).")
    parser.add_argument("--bw", type=float, default=200e6,
                        help="Equal-ripple bandwidth in Hz (default 200e6).")
    parser.add_argument("--order", type=int, default=4,
                        help="Filter order N (default 4).")
    parser.add_argument("--rl", type=float, default=20.0,
                        help="Return loss in dB (default 20).")
    parser.add_argument("--zeros", default="1.8,-1.8",
                        help="Prototype transmission zeros, comma-separated "
                             "(default '1.8,-1.8'; empty string = all-pole).")
    parser.add_argument("--fstart", type=float, default=1.8e9,
                        help="Analysis sweep start in Hz (default 1.8e9).")
    parser.add_argument("--fstop", type=float, default=3.2e9,
                        help="Analysis sweep stop in Hz (default 3.2e9).")
    parser.add_argument("--npts", type=int, default=801,
                        help="Analysis points (default 801).")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT),
                        help=f"Output root directory (default {DEFAULT_OUT_ROOT}).")
    parser.add_argument("--run-id", default=None,
                        help="Run folder name (default: timestamp).")
    parser.add_argument("--show-branched", action="store_true",
                        help="Emit side-by-side transversal vs folded topology "
                             "graphs with their identical S-curves.")
    parser.add_argument("--hfss", action="store_true",
                        help="Full-wave validate the geometry in HFSS (slow; "
                             "launches AEDT via PyAEDT).")
    parser.add_argument("--correct", action="store_true",
                        help="With --hfss: one correction iteration (scale "
                             "resonator perimeters by f0_hfss/f0_target, re-run).")
    parser.add_argument("--hfss-npts", type=int, default=401,
                        help="HFSS sweep points (default 401).")
    parser.add_argument("--version", default="2024.2",
                        help="AEDT version for --hfss (default 2024.2).")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    spec = FilterSpec(
        f0_hz=args.f0, bw_hz=args.bw, order=args.order, return_loss_db=args.rl,
        tx_zeros=_parse_zeros(args.zeros), topology="folded",
        technology="microstrip_open_loop",
        substrate=dict(realization.DEFAULT_SUBSTRATE),
    )
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_root) / run_id
    try:
        result = run_demo(
            spec=spec, out_dir=out_dir, fstart_hz=args.fstart,
            fstop_hz=args.fstop, npts=args.npts,
            show_branched=args.show_branched, hfss=args.hfss,
            correct=args.correct, hfss_npts=args.hfss_npts, version=args.version)
    except ValueError as exc:
        _log(f"ERROR (input): {exc}")
        return 2
    _log("artifacts:")
    for name, path in result["artifacts"].items():
        _log(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
