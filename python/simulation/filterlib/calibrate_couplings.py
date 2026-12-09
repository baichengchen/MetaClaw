"""filterlib.calibrate_couplings — HFSS extraction of the CALIB coupling curves.

Why this module exists
----------------------
``filterlib.realization`` sizes inter-resonator gaps from the empirical
exponential model  k(s) = k0 * exp(-alpha * s / h)  whose per-orientation
constants (module dict ``realization.CALIB``) are documented there as
engineering estimates, NOT fitted to full-wave data.  The flagship HFSS run
(output/filter_demo/flagship-hfss) showed the consequence: f0 lands within
-0.43% but the couplings are badly overshot (3 dB BW 286 MHz vs ~200 MHz
target, worst in-band RL -4.9 dB vs 20 dB).  This module runs the standard
two-resonator eigenmode-splitting extraction in HFSS and fits calibrated
{k0, alpha} per orientation, plus a tapped-feed external-Q extraction.

Method (Hong & Lancaster, "Microstrip Filters for RF/Microwave
Applications", 2nd ed., Ch. 8):

* Coupling coefficient — two identical, synchronously tuned square
  open-loop resonators (identical sizing math to
  ``realization.design_open_loop_filter``: same ``microstrip_synth_width``,
  ``guided_wavelength_mm``, half-wave strip, 0.5 mm opening slit, side
  a = w + (L + g_open)/4), separated edge-to-edge by ``gap_mm`` in the SAME
  relative orientation the flagship layout uses for that coupling class:

    - "magnetic": vertical stack, openings facing away from the coupled
      edge (bottom res opening "south", top res opening "north") — the
      flagship mainline 1-2 / 3-4 vertical pairs;
    - "mixed": side-by-side, both openings "south" — the flagship mainline
      2-3 horizontal pair;
    - "electric": side-by-side, opening slits facing each other (left res
      opening "east", right res opening "west") — the flagship 1-4 cross
      pair that realizes the transmission zeros.

  Each resonator is probed by a WEAKLY gap-coupled 50-ohm end feed: a
  straight feed line from the board edge stops ``probe_gap_mm`` short of
  the resonator outer edge.  The feed gap is fixed at 0.30 mm throughout the
  resonator-gap sweep so the intended coupling gap is the only swept geometry
  variable.  A live fail-closed pilot showed that scaling the feed gap with
  the resonator gap suppressed the weakly split endpoint modes and confounded
  the fitted trend.  This remains a non-contact excitation, but its loading is
  not de-embedded and is retained as a calibration uncertainty rather than
  described as negligible.  Ports are west/east.

  The split |S21| resonance peaks give  k = (f2^2 - f1^2)/(f2^2 + f1^2)
  (Hong & Lancaster Eq. 8.31; sign/type of the coupling is NOT observable
  from the magnitude split — the orientation determines it).

* External Q — single resonator with the flagship's actual direct-tapped
  feed (opening "east", fed from the west, tap on the upper half at
  ``tap_mm`` from the corner, exactly the flagship res1 construction) and
  a far-detached (3 mm gap) monitor line on the east edge purely to
  satisfy the pinned 2-port geometry contract.  Qe comes from the S11
  group-delay convention for a singly loaded resonator (Hong & Lancaster
  Sec. 8.2 / Eq. 8.36):

      tau_S11(f) = -d(angle S11)/d(omega),   Qe = 2*pi*f_res*tau_max / 4

  where f_res is the frequency of the group-delay maximum (the phase of
  S11 swings 360 deg through resonance; tau peaks at 4*Qe/omega0).

* Fit — per orientation, log-linear least squares of ln(k) on gap/h:
  ln k = ln k0 - alpha*(gap/h); reported with R^2 and per-point residuals.

Artifacts land in ``output/filter_demo/calib/``:

    probes/<tag>.yaml         probe geometry (pinned schema)
    probes/<tag>.s2p          HFSS S-parameters
    probes/<tag>_peaks.yaml   extracted peaks / k (or group delay / Qe)
    calib_hfss.yaml           fitted {k0, alpha, points, r2} per orientation
                              + qe + provenance

``apply_calibration(calib)`` overwrites ``realization.CALIB`` in place
(the documented mutable-dict hook) and returns the previous values.

CLI (env metaclawsim; AEDT 2024.2 must be licensed)::

    conda run --no-capture-output -n metaclawsim python \
        python/simulation/filterlib/calibrate_couplings.py --run

HONESTY NOTES
-------------
* The backward-compatible campaign default probes the "magnetic"
  arrangement for the mainline gap list and "electric" for the cross list
  (~9 HFSS runs).  A complete flagship calibration must also pass
  ``--mainline-orientations magnetic mixed`` so the horizontal 2-3 pair is
  measured rather than left on its engineering-estimate curve.
* k from magnitude peak splitting is unsigned; orientations are assigned
  by construction, not measured.
* Probe loading is reduced by a fixed non-contact 0.30 mm feed gap but is not
  formally de-embedded; the fitted residuals must be retained.
"""

from __future__ import annotations

import argparse
from filterlib.artifact_io import write_artifact
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from filterlib import realization  # noqa: E402
from touchstone_utils import parse_touchstone  # noqa: E402

REPO_ROOT = SIM_ROOT.parents[1]
DEFAULT_OUT_ROOT = REPO_ROOT / "output" / "filter_demo" / "calib"

#: Default campaign gap lists (mm). The mainline list brackets the flagship
#: mainline gaps (0.186 mixed / 0.201 magnetic, and the corrected-iteration
#: values); the electric list brackets the flagship 1-4 cross gap (0.373 /
#: ~0.43 corrected).
MAINLINE_GAPS_MM: Tuple[float, ...] = (0.15, 0.181, 0.25, 0.35, 0.50)
ELECTRIC_GAPS_MM: Tuple[float, ...] = (0.30, 0.428, 0.60)

#: Flagship tapped-feed position (mm from the corner of the fed side) and
#: its design target Qe = 1/(FBW*Ms1^2) from geometry.yaml couplings.
FLAGSHIP_TAP_MM = 0.8058
FLAGSHIP_QE_TARGET = 11.7088

#: Fixed non-contact excitation gap.  Keeping this independent of the swept
#: resonator-resonator gap makes the latter the campaign's only geometry
#: variable and preserves observability at the weak-coupling endpoints.
PROBE_FEED_GAP_MM = 0.30
#: Monitor-line gap for the Qe probe (only satisfies the 2-port contract).
QE_MONITOR_GAP_MM = 3.0

FEED_RUN_MM = 2.5     # feed line length from the board edge (two-res probes)
QE_FEED_RUN_MM = 2.0  # flagship feed run (max(3h, 2.0) = 2.0 on RO4350B)
MARGIN_MM = 3.0       # board margin around resonators (>= 3h contract-ish)

DEFAULT_F0_HZ = 2.44e9
SWEEP_SPAN = 0.25     # sweep [0.75*f0, 1.25*f0]
SWEEP_NPTS = 801

# Promotion gates for using a fitted curve to generate production geometry.
# A fit may still be retained as a rejected candidate for diagnostics.
MIN_CALIBRATION_R2 = 0.98
MAX_CALIBRATION_RELATIVE_RESIDUAL = 0.08

ORIENTATIONS = ("magnetic", "mixed", "electric")


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] [calibrate] {message}", flush=True)


# ---------------------------------------------------------------------------
# Resonator sizing (identical math to realization.design_open_loop_filter)
# ---------------------------------------------------------------------------

def resonator_dims(f0_hz: float, substrate: Optional[dict] = None,
                   z0: float = 50.0) -> Dict[str, float]:
    """Square open-loop resonator dimensions, byte-for-byte the same sizing
    chain ``realization.design_open_loop_filter`` uses: 50-ohm width from
    Hammerstad-Jensen synthesis, half-wave strip at f0, 0.5 mm opening slit,
    outer side a = w + (L + g_open)/4."""
    sub = substrate or dict(realization.DEFAULT_SUBSTRATE)
    er = float(sub["er"])
    h = float(sub["h_mm"])
    w = realization.microstrip_synth_width(z0, er, h)
    lam_g = realization.guided_wavelength_mm(f0_hz, w, er, h)
    strip_len = lam_g / 2.0
    g_open = 0.5
    side = w + (strip_len + g_open) / 4.0
    return {
        "w_mm": w,
        "strip_length_mm": strip_len,
        "g_open_mm": g_open,
        "side_mm": side,
        "lambda_g_mm": lam_g,
    }


def _shape(shape_id: str, points: List[List[float]]) -> Dict[str, Any]:
    return {"id": shape_id, "type": "polygon", "layer": "top",
            "points_mm": points}


def _resonator_shape(shape_id: str, x0: float, y0: float, dims: Dict[str, float],
                     opening: str) -> Dict[str, Any]:
    return _shape(shape_id, realization._open_loop_polygon(
        x0, y0, dims["side_mm"], dims["w_mm"], dims["g_open_mm"], opening))


def _feed_rect(shape_id: str, x0: float, x1: float, y_center: float,
               w: float) -> Dict[str, Any]:
    return _shape(shape_id, realization._rect_polygon(
        x0, y_center - w / 2.0, x1, y_center + w / 2.0))


def probe_feed_gap_mm(gap_mm: float) -> float:
    """Return the fixed feed gap used for every resonator-gap sample.

    ``gap_mm`` is validated here even though :func:`two_resonator_probe`
    validates it too, because this helper is public and used by tests and
    campaign tooling.
    """
    gap = float(gap_mm)
    if not math.isfinite(gap) or gap <= 0:
        raise ValueError("gap_mm must be a finite positive number")
    return PROBE_FEED_GAP_MM


def two_resonator_probe(gap_mm: float, orientation: str,
                        f0_hz: float = DEFAULT_F0_HZ,
                        substrate: Optional[dict] = None) -> Dict[str, Any]:
    """Geometry YAML (pinned schema) for a two-resonator coupling probe.

    Two identical square open-loop resonators (flagship sizing math),
    separated edge-to-edge by ``gap_mm`` in the flagship relative
    orientation for the given coupling class (see module docstring), each
    weakly excited by a non-contact, gap-coupled 50-ohm end feed (gap from
    :func:`probe_feed_gap_mm`; loading is explicitly not de-embedded).
    Ports west/east.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {ORIENTATIONS}, got {orientation!r}")
    if gap_mm <= 0:
        raise ValueError("gap_mm must be > 0")
    sub = substrate or dict(realization.DEFAULT_SUBSTRATE)
    dims = resonator_dims(f0_hz, sub)
    side = dims["side_mm"]
    w = dims["w_mm"]
    pg = probe_feed_gap_mm(gap_mm)
    fl = FEED_RUN_MM
    mg = MARGIN_MM

    shapes: List[Dict[str, Any]] = []
    if orientation == "magnetic":
        # Vertical stack: coupled edges are the max-current sides opposite
        # the openings (bottom opens south, top opens north).
        x0 = fl + pg
        y_a = mg
        y_b = mg + side + gap_mm
        board_w = fl + pg + side + pg + fl
        board_l = 2.0 * mg + 2.0 * side + gap_mm
        y_in = y_a + side / 2.0
        y_out = y_b + side / 2.0
        shapes.append(_feed_rect("feed_in", 0.0, x0 - pg, y_in, w))
        shapes.append(_resonator_shape("res_a", x0, y_a, dims, "south"))
        shapes.append(_resonator_shape("res_b", x0, y_b, dims, "north"))
        shapes.append(_feed_rect("feed_out", x0 + side + pg, board_w, y_out, w))
    else:
        # Side-by-side: "mixed" -> both openings south (flagship mainline
        # 2-3 pair); "electric" -> opening slits facing each other across
        # the gap (flagship 1-4 cross pair).
        open_a, open_b = ("east", "west") if orientation == "electric" else ("south", "south")
        x_a = fl + pg
        x_b = x_a + side + gap_mm
        board_w = x_b + side + pg + fl
        board_l = 2.0 * mg + side
        y_c = mg + side / 2.0
        shapes.append(_feed_rect("feed_in", 0.0, x_a - pg, y_c, w))
        shapes.append(_resonator_shape("res_a", x_a, mg, dims, open_a))
        shapes.append(_resonator_shape("res_b", x_b, mg, dims, open_b))
        shapes.append(_feed_rect("feed_out", x_b + side + pg, board_w, y_c, w))
        y_in = y_out = y_c

    board_w = round(board_w, 6)
    board_l = round(board_l, 6)
    return {
        "schema": "metaclaw.filter-geometry/1.0",
        "units": "mm",
        "substrate": dict(sub),
        "board": {"w_mm": board_w, "l_mm": board_l},
        "shapes": shapes,
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0,
             "y_mm": round(y_in, 6), "width_mm": round(w, 6)},
            {"id": "P2", "edge": "east", "x_mm": board_w,
             "y_mm": round(y_out, 6), "width_mm": round(w, 6)},
        ],
        "meta": {
            "f0_hz": float(f0_hz),
            "bw_hz": 0.0,
            "notes": (
                f"two-resonator coupling probe: orientation={orientation}, "
                f"gap={gap_mm:g} mm, fixed probe feed gap={pg:g} mm "
                "(constant throughout the resonator-gap sweep), "
                f"resonator side={side:.4f} mm (flagship sizing math)"
            ),
            "probe": {
                "kind": "two_resonator_k",
                "orientation": orientation,
                "gap_mm": float(gap_mm),
                "probe_gap_mm": float(pg),
                "resonator_dims": {k: float(v) for k, v in dims.items()},
            },
        },
    }


def qe_probe(tap_mm: float = FLAGSHIP_TAP_MM, f0_hz: float = DEFAULT_F0_HZ,
             substrate: Optional[dict] = None) -> Dict[str, Any]:
    """Geometry YAML for the external-Q probe: one resonator with the
    flagship's actual tapped feed (opening "east", fed from the west, tap on
    the upper half at ``tap_mm`` from the corner — flagship res1
    construction), plus a far-detached monitor line (gap
    ``QE_MONITOR_GAP_MM``) on the east edge only to satisfy the pinned
    2-port contract.  Qe is read from S11 group delay at port 1."""
    if tap_mm <= 0:
        raise ValueError("tap_mm must be > 0")
    sub = substrate or dict(realization.DEFAULT_SUBSTRATE)
    dims = resonator_dims(f0_hz, sub)
    side = dims["side_mm"]
    w = dims["w_mm"]
    if not (w / 2.0 < tap_mm < side - w / 2.0):
        raise ValueError(f"tap_mm={tap_mm:g} puts the feed off the tapped side "
                         f"(side={side:.3f} mm, w={w:.3f} mm)")
    fl = QE_FEED_RUN_MM
    mg = MARGIN_MM
    x_res = fl
    y_res = mg
    # Flagship res1 is a top-row resonator: tap measured from the corner on
    # the UPPER half of the west side.
    y_tap = y_res + side - tap_mm
    y_mon = y_res + side / 2.0
    board_w = round(fl + side + QE_MONITOR_GAP_MM + fl, 6)
    board_l = round(2.0 * mg + side, 6)
    shapes = [
        _feed_rect("feed_in", 0.0, x_res, y_tap, w),  # direct tap: touches the resonator
        _resonator_shape("res1", x_res, y_res, dims, "east"),
        _feed_rect("feed_out", x_res + side + QE_MONITOR_GAP_MM, board_w, y_mon, w),
    ]
    return {
        "schema": "metaclaw.filter-geometry/1.0",
        "units": "mm",
        "substrate": dict(sub),
        "board": {"w_mm": board_w, "l_mm": board_l},
        "shapes": shapes,
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0,
             "y_mm": round(y_tap, 6), "width_mm": round(w, 6)},
            {"id": "P2", "edge": "east", "x_mm": board_w,
             "y_mm": round(y_mon, 6), "width_mm": round(w, 6)},
        ],
        "meta": {
            "f0_hz": float(f0_hz),
            "bw_hz": 0.0,
            "notes": (
                f"external-Q probe: flagship tapped feed at {tap_mm:g} mm from "
                f"the corner (upper half, west side, opening east); east "
                f"monitor line detached by {QE_MONITOR_GAP_MM:g} mm exists only "
                "to satisfy the 2-port contract"
            ),
            "probe": {
                "kind": "tapped_qe",
                "tap_mm": float(tap_mm),
                "monitor_gap_mm": float(QE_MONITOR_GAP_MM),
                "resonator_dims": {k: float(v) for k, v in dims.items()},
            },
        },
    }


# ---------------------------------------------------------------------------
# Pure extraction math (no AEDT)
# ---------------------------------------------------------------------------

def _quad_refine(f: np.ndarray, y: np.ndarray, i: int) -> float:
    """Sub-sample peak frequency by 3-point parabolic interpolation."""
    if i <= 0 or i >= f.size - 1:
        return float(f[i])
    y0, y1, y2 = float(y[i - 1]), float(y[i]), float(y[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-15:
        return float(f[i])
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    return float(f[i] + delta * (f[i + 1] - f[i]))


def find_peak_pair(f_hz: Sequence[float], s21_db: Sequence[float],
                   prominence_db: float = 3.0) -> Dict[str, Any]:
    """Locate the two split-resonance |S21| peaks f1 < f2.

    Robust to ripple/spurs: scipy ``find_peaks`` with prominence, relaxing
    the prominence threshold (prominence_db -> 1 -> 0.5 -> 0.2 dB) until at
    least two peaks appear, then keeping the two MOST prominent.  Peak
    frequencies are parabolic-refined.  Raises ValueError when two peaks
    cannot be resolved (probe undercoupled or modes merged).
    """
    from scipy.signal import find_peaks

    f = np.asarray(f_hz, dtype=float)
    s = np.asarray(s21_db, dtype=float)
    if f.size != s.size or f.size < 5:
        raise ValueError("f_hz and s21_db must be equal-length arrays (>= 5 points)")
    thresholds = sorted({float(prominence_db), 1.0, 0.5, 0.2}, reverse=True)
    idx = np.array([], dtype=int)
    props: Dict[str, np.ndarray] = {}
    used = thresholds[-1]
    for prom in thresholds:
        idx, props = find_peaks(s, prominence=prom)
        if idx.size >= 2:
            used = prom
            break
    if idx.size < 2:
        raise ValueError(
            f"could not resolve two |S21| peaks (found {idx.size} at "
            f"prominence >= {thresholds[-1]} dB) — modes merged or probe issue")
    top2 = np.argsort(props["prominences"])[::-1][:2]
    picks = np.sort(idx[top2])
    f1 = _quad_refine(f, s, int(picks[0]))
    f2 = _quad_refine(f, s, int(picks[1]))
    return {
        "f1_hz": min(f1, f2),
        "f2_hz": max(f1, f2),
        "peak_db": [float(s[picks[0]]), float(s[picks[1]])],
        "prominence_db": [float(props["prominences"][j]) for j in top2],
        "prominence_used_db": float(used),
        "n_peaks_found": int(idx.size),
    }


def k_from_peak_pair(f1_hz: float, f2_hz: float) -> float:
    """Coupling coefficient from the split eigenmode frequencies:
    k = (f2^2 - f1^2) / (f2^2 + f1^2)  (Hong & Lancaster Eq. 8.31)."""
    f1, f2 = float(f1_hz), float(f2_hz)
    if f1 <= 0 or f2 <= 0:
        raise ValueError("peak frequencies must be > 0")
    if f2 < f1:
        f1, f2 = f2, f1
    return (f2 * f2 - f1 * f1) / (f2 * f2 + f1 * f1)


def _moving_average(y: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window) | 1)  # odd
    if window == 1 or y.size < window:
        return y
    kernel = np.ones(window) / window
    pad = window // 2
    ypad = np.concatenate([np.full(pad, y[0]), y, np.full(pad, y[-1])])
    return np.convolve(ypad, kernel, mode="valid")


def qe_from_s11_group_delay(f_hz: Sequence[float], s11_real: Sequence[float],
                            s11_imag: Sequence[float],
                            smooth_window: int = 9) -> Dict[str, float]:
    """External Q from the S11 group delay of a singly loaded resonator.

    Convention (documented): tau(f) = -d(angle S11)/d(omega) computed
    numerically on the unwrapped phase, smoothed with a ``smooth_window``-
    point moving average; the group delay peaks at resonance with
    tau_max = 4*Qe/omega0, hence  Qe = 2*pi*f_res*tau_max/4  evaluated at
    the frequency of the (smoothed) delay maximum."""
    f = np.asarray(f_hz, dtype=float)
    s11 = np.asarray(s11_real, dtype=float) + 1j * np.asarray(s11_imag, dtype=float)
    if f.size != s11.size or f.size < 8:
        raise ValueError("need equal-length arrays with >= 8 points")
    phase = np.unwrap(np.angle(s11))
    omega = 2.0 * math.pi * f
    tau = -np.gradient(phase, omega)
    tau_s = _moving_average(tau, smooth_window)
    i = int(np.argmax(tau_s))
    f_res = float(f[i])
    tau_max = float(tau_s[i])
    if tau_max <= 0:
        raise ValueError("group delay has no positive maximum — no resonance in sweep")
    qe = 2.0 * math.pi * f_res * tau_max / 4.0
    return {"qe": qe, "f_res_hz": f_res, "tau_max_s": tau_max}


def fit_k_exponential(gaps_mm: Sequence[float], ks: Sequence[float],
                      h_mm: float) -> Dict[str, Any]:
    """Log-linear least-squares fit of k = k0 * exp(-alpha * gap / h).

    Returns {k0, alpha, r2, points_used, residuals: [{gap_mm, k, k_fit,
    ln_residual, ratio}]}.  Requires >= 3 points (campaign rule) and all
    k > 0.
    """
    g = np.asarray(gaps_mm, dtype=float)
    k = np.asarray(ks, dtype=float)
    if g.size != k.size:
        raise ValueError("gaps_mm and ks must have equal length")
    if g.size < 3:
        raise ValueError(f"need >= 3 points for a fit, got {g.size}")
    if np.any(k <= 0) or np.any(g <= 0):
        raise ValueError("all gaps and k values must be > 0")
    h_mm = float(h_mm)
    if not math.isfinite(h_mm) or h_mm <= 0:
        raise ValueError("h_mm must be a finite positive number")
    x = g / h_mm
    y = np.log(k)
    slope, intercept = np.polyfit(x, y, 1)
    alpha = -float(slope)
    k0 = float(math.exp(intercept))
    if not math.isfinite(k0) or not math.isfinite(alpha) or k0 <= 0 or alpha <= 0:
        raise ValueError(
            "coupling data does not define a finite, monotonically decaying "
            "exponential fit"
        )
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    residuals = [
        {
            "gap_mm": float(gv),
            "k": float(kv),
            "k_fit": float(math.exp(yh)),
            "ln_residual": float(yv - yh),
            "ratio": float(kv / math.exp(yh)),
        }
        for gv, kv, yv, yh in zip(g, k, y, y_hat)
    ]
    return {"k0": k0, "alpha": alpha, "r2": float(r2),
            "points_used": int(g.size), "residuals": residuals}


def assess_k_fit(gaps_mm: Sequence[float], ks: Sequence[float],
                 h_mm: float) -> Dict[str, Any]:
    """Recompute a candidate exponential fit and apply promotion gates.

    The measured coupling magnitude must strictly decrease with increasing
    resonator gap, the log-linear fit must reach ``R^2 >= 0.98``, and no
    measured point may differ from its fitted value by more than eight
    percent relative to the measurement.  The returned candidate is retained
    even when rejected so an expensive campaign remains diagnosable.
    """
    g = np.asarray(gaps_mm, dtype=float)
    k = np.asarray(ks, dtype=float)
    if g.size != k.size:
        raise ValueError("gaps_mm and ks must have equal length")
    if g.size < 3:
        raise ValueError(f"need >= 3 points for a fit, got {g.size}")
    order = np.argsort(g)
    g_sorted = g[order]
    k_sorted = k[order]
    if np.any(np.diff(g_sorted) <= 0):
        raise ValueError("calibration gaps must be distinct and strictly increasing")

    fit = fit_k_exponential(g_sorted, k_sorted, h_mm)
    strictly_decreasing = bool(np.all(np.diff(k_sorted) < 0))
    relative_residuals = [
        abs(float(item["k_fit"]) - float(item["k"])) / float(item["k"])
        for item in fit["residuals"]
    ]
    max_relative_residual = max(relative_residuals)
    reasons: List[str] = []
    if not strictly_decreasing:
        reasons.append("measured k is not strictly decreasing with gap")
    if float(fit["r2"]) < MIN_CALIBRATION_R2:
        reasons.append(
            f"R^2 {fit['r2']:.6f} is below {MIN_CALIBRATION_R2:.2f}"
        )
    if max_relative_residual > MAX_CALIBRATION_RELATIVE_RESIDUAL:
        reasons.append(
            "maximum relative residual "
            f"{max_relative_residual:.6f} exceeds "
            f"{MAX_CALIBRATION_RELATIVE_RESIDUAL:.2f}"
        )
    return {
        **fit,
        "accepted": not reasons,
        "strictly_decreasing": strictly_decreasing,
        "max_relative_residual": float(max_relative_residual),
        "quality_thresholds": {
            "min_r2": MIN_CALIBRATION_R2,
            "max_relative_residual": MAX_CALIBRATION_RELATIVE_RESIDUAL,
            "strictly_decreasing_required": True,
        },
        "rejection_reasons": reasons,
    }


def apply_calibration(calib: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Overwrite ``realization.CALIB`` {k0, alpha} entries from a calib dict
    (the documented mutable-dict calibration hook).  Non-orientation keys
    ("qe", "provenance", ...) are ignored.  Returns the PREVIOUS values so
    callers can restore them."""
    old = {name: dict(vals) for name, vals in realization.CALIB.items()}
    for orient, fit in calib.items():
        if orient not in realization.CALIB or not isinstance(fit, dict):
            continue
        if "k0" not in fit or "alpha" not in fit:
            continue
        k0 = float(fit["k0"])
        alpha = float(fit["alpha"])
        if (
            k0 <= 0
            or alpha <= 0
            or not math.isfinite(k0)
            or not math.isfinite(alpha)
        ):
            raise ValueError(f"calibration for {orient!r} has invalid k0/alpha: {fit}")
        realization.CALIB[orient]["k0"] = k0
        realization.CALIB[orient]["alpha"] = alpha
    return old


# ---------------------------------------------------------------------------
# HFSS-backed extraction (imports hfss_validate lazily)
# ---------------------------------------------------------------------------

def _run_hfss_probe(geom: Dict[str, Any], tag: str, f0_hz: float,
                    out_root: Path, npts: int = SWEEP_NPTS,
                    version: str = "2024.2") -> Dict[str, Any]:
    """Write the probe geometry, run hfss_validate over [0.85, 1.15]*f0, and
    return the parsed touchstone dict (plus paths)."""
    from filterlib import hfss_validate

    probes_dir = Path(out_root) / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    geom_path = probes_dir / f"{tag}.yaml"
    write_artifact(geom_path, geom, overwrite=True)
    s2p_path = probes_dir / f"{tag}.s2p"
    result = hfss_validate.validate_geometry(
        geom_path,
        fstart_hz=(1.0 - SWEEP_SPAN) * f0_hz,
        fstop_hz=(1.0 + SWEEP_SPAN) * f0_hz,
        npts=npts,
        out_s2p=s2p_path,
        project_dir=Path(out_root) / "hfss" / tag,
        version=version,
    )
    parsed = parse_touchstone(result["s2p_path"])
    parsed["_s2p_path"] = result["s2p_path"]
    parsed["_geom_path"] = str(geom_path)
    return parsed


def extract_k(geometry: Dict[str, Any], f0_hz: float,
              tag: Optional[str] = None,
              out_root: Path | str = DEFAULT_OUT_ROOT,
              npts: int = SWEEP_NPTS, version: str = "2024.2") -> Dict[str, Any]:
    """Run a two-resonator probe geometry in HFSS and extract the coupling
    coefficient from the split |S21| peaks.  Saves the .s2p and a
    ``<tag>_peaks.yaml`` next to it.  Returns {k, f1_hz, f2_hz, ...}."""
    probe_meta = geometry.get("meta", {}).get("probe", {})
    if tag is None:
        orient = probe_meta.get("orientation", "probe")
        gap = probe_meta.get("gap_mm", 0.0)
        tag = f"{orient}_gap{gap:.3f}mm".replace(".", "p")
    parsed = _run_hfss_probe(geometry, tag, f0_hz, Path(out_root), npts, version)
    peaks = find_peak_pair(parsed["freq_hz"], parsed["S21_mag_db"])
    k = k_from_peak_pair(peaks["f1_hz"], peaks["f2_hz"])
    out = {
        "tag": tag,
        "orientation": probe_meta.get("orientation"),
        "gap_mm": probe_meta.get("gap_mm"),
        "probe_gap_mm": probe_meta.get("probe_gap_mm"),
        "k": float(k),
        "f0_mean_hz": float(math.sqrt(peaks["f1_hz"] * peaks["f2_hz"])),
        "s2p_path": parsed["_s2p_path"],
        "geom_path": parsed["_geom_path"],
        **peaks,
    }
    peaks_path = Path(out_root) / "probes" / f"{tag}_peaks.yaml"
    write_artifact(peaks_path, out, overwrite=True)
    _log(f"probe {tag}: f1={peaks['f1_hz'] / 1e9:.5f} GHz, "
         f"f2={peaks['f2_hz'] / 1e9:.5f} GHz -> k={k:.5f}")
    return out


def extract_qe(tap_mm: float, f0_hz: float = DEFAULT_F0_HZ,
               substrate: Optional[dict] = None,
               out_root: Path | str = DEFAULT_OUT_ROOT,
               npts: int = SWEEP_NPTS, version: str = "2024.2") -> Dict[str, Any]:
    """Run the tapped-feed Qe probe in HFSS and extract Qe from the S11
    group delay (Qe = 2*pi*f_res*tau_max/4 — see module docstring)."""
    geom = qe_probe(tap_mm, f0_hz, substrate)
    tag = f"qe_tap{tap_mm:.3f}mm".replace(".", "p")
    parsed = _run_hfss_probe(geom, tag, f0_hz, Path(out_root), npts, version)
    qe = qe_from_s11_group_delay(parsed["freq_hz"], parsed["S11_real"],
                                 parsed["S11_imag"])
    out = {
        "tag": tag,
        "tap_mm": float(tap_mm),
        "qe_extracted": float(qe["qe"]),
        "f_res_hz": float(qe["f_res_hz"]),
        "tau_max_s": float(qe["tau_max_s"]),
        "s2p_path": parsed["_s2p_path"],
        "geom_path": parsed["_geom_path"],
    }
    peaks_path = Path(out_root) / "probes" / f"{tag}_peaks.yaml"
    write_artifact(peaks_path, out, overwrite=True)
    _log(f"Qe probe: f_res={qe['f_res_hz'] / 1e9:.5f} GHz, "
         f"tau_max={qe['tau_max_s'] * 1e9:.3f} ns -> Qe={qe['qe']:.3f}")
    return out


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------

def _with_retries(label: str, fn, max_attempts: int = 3,
                  licensing_wait_s: float = 120.0,
                  other_wait_s: float = 20.0) -> Optional[Dict[str, Any]]:
    """Run ``fn`` with retries: wait 120 s on licensing failures (other
    agents may hold AEDT sessions), 20 s otherwise; after ``max_attempts``
    total attempts the point is dropped (returns None)."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — campaign must continue
            msg = str(exc)
            _log(f"{label}: attempt {attempt}/{max_attempts} FAILED: {msg}")
            if attempt >= max_attempts:
                break
            wait = licensing_wait_s if "licens" in msg.lower() else other_wait_s
            _log(f"{label}: waiting {wait:.0f} s before retry")
            time.sleep(wait)
    _log(f"{label}: DROPPED after {max_attempts} attempts")
    return None


def run_campaign(out_root: Path | str = DEFAULT_OUT_ROOT,
                  f0_hz: float = DEFAULT_F0_HZ,
                  substrate: Optional[dict] = None,
                  mainline_orientation: str = "magnetic",
                  mainline_orientations: Optional[Sequence[str]] = None,
                  mainline_gaps: Sequence[float] = MAINLINE_GAPS_MM,
                 electric_gaps: Sequence[float] = ELECTRIC_GAPS_MM,
                 qe_tap_mm: float = FLAGSHIP_TAP_MM,
                 qe_target: float = FLAGSHIP_QE_TARGET,
                 npts: int = SWEEP_NPTS, version: str = "2024.2",
                 skip_qe: bool = False) -> Dict[str, Any]:
    """Run the full HFSS calibration campaign sequentially and write
    ``calib_hfss.yaml``.  hfss_validate launches a fresh AEDT desktop per
    run (its API pins new_desktop=True and releases in finally), so probes
    run as sequential separate sessions.  Returns the calib dict."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    sub = substrate or dict(realization.DEFAULT_SUBSTRATE)
    h = float(sub["h_mm"])
    dims = resonator_dims(f0_hz, sub)
    t0 = time.monotonic()

    resolved_mainline_orientations = tuple(
        mainline_orientations or (mainline_orientation,)
    )
    if not resolved_mainline_orientations:
        raise ValueError("mainline_orientations must not be empty")
    invalid_orientations = sorted(
        {str(o) for o in resolved_mainline_orientations if o not in ORIENTATIONS}
    )
    if invalid_orientations:
        raise ValueError(
            "mainline_orientations contains unsupported values: "
            + ", ".join(invalid_orientations)
        )

    plan = [
        (orient, float(g))
        for orient in resolved_mainline_orientations
        for g in mainline_gaps
    ]
    plan += [("electric", float(g)) for g in electric_gaps]
    total = len(plan) + (0 if skip_qe else 1)
    mainline_plan_text = ", ".join(
        f"{orient}: {list(mainline_gaps)}"
        for orient in resolved_mainline_orientations
    )
    _log(f"campaign: {len(plan)} coupling probes ({mainline_plan_text}; "
         f"electric: {list(electric_gaps)}) "
         f"+ {'no' if skip_qe else '1'} Qe probe = {total} sequential HFSS runs")
    _log(f"resonator: side={dims['side_mm']:.4f} mm, w={dims['w_mm']:.4f} mm, "
         f"L={dims['strip_length_mm']:.4f} mm (flagship sizing math)")

    # snapshot the OLD model predictions before anything gets patched
    old_calib = {name: dict(vals) for name, vals in realization.CALIB.items()}

    points: Dict[str, List[Dict[str, Any]]] = {}
    dropped: List[Dict[str, Any]] = []
    for i, (orient, gap) in enumerate(plan, start=1):
        label = f"[{i}/{total}] {orient} gap={gap:g} mm"
        _log(f"{label}: starting ({time.monotonic() - t0:.0f} s elapsed)")
        geom = two_resonator_probe(gap, orient, f0_hz, sub)
        result = _with_retries(
            label,
            lambda g=geom: extract_k(g, f0_hz, out_root=out_root,
                                     npts=npts, version=version),
        )
        if result is None:
            dropped.append({"orientation": orient, "gap_mm": gap})
            continue
        k_old = realization.coupling_vs_gap(gap, orient, sub)
        result["k_old_model"] = float(k_old)
        result["miss_factor"] = float(result["k"] / k_old)
        points.setdefault(orient, []).append(result)
        _log(f"{label}: k_hfss={result['k']:.5f} vs old model {k_old:.5f} "
             f"(miss factor x{result['miss_factor']:.3f})")

    calib: Dict[str, Any] = {}
    for orient, pts in points.items():
        pts_sorted = sorted(pts, key=lambda p: p["gap_mm"])
        entry: Dict[str, Any] = {
            "points": [
                {
                    "gap_mm": p["gap_mm"],
                    "k_extracted": p["k"],
                    "f1": p["f1_hz"],
                    "f2": p["f2_hz"],
                    "k_old_model": p["k_old_model"],
                    "miss_factor": p["miss_factor"],
                    "probe_gap_mm": p["probe_gap_mm"],
                    "s2p": p["s2p_path"],
                }
                for p in pts_sorted
            ],
        }
        if len(pts_sorted) >= 3:
            try:
                assessment = assess_k_fit(
                    [p["gap_mm"] for p in pts_sorted],
                    [p["k"] for p in pts_sorted],
                    h,
                )
            except ValueError as exc:
                entry["fit_rejected"] = str(exc)
                _log(f"fit {orient}: REJECTED - {exc}")
            else:
                entry["fit_quality"] = {
                    key: assessment[key]
                    for key in (
                        "accepted",
                        "strictly_decreasing",
                        "max_relative_residual",
                        "quality_thresholds",
                        "rejection_reasons",
                    )
                }
                entry["candidate_fit"] = {
                    "k0": assessment["k0"],
                    "alpha": assessment["alpha"],
                    "r2": assessment["r2"],
                    "residuals": assessment["residuals"],
                }
                if assessment["accepted"]:
                    entry.update({
                        "k0": assessment["k0"],
                        "alpha": assessment["alpha"],
                        "r2": assessment["r2"],
                        "residuals": assessment["residuals"],
                    })
                    _log(
                        f"fit {orient}: ACCEPTED k0={assessment['k0']:.5f}, "
                        f"alpha={assessment['alpha']:.4f}, "
                        f"R^2={assessment['r2']:.5f}, max relative residual="
                        f"{assessment['max_relative_residual']:.4f} "
                        f"(old: k0={old_calib[orient]['k0']:g}, "
                        f"alpha={old_calib[orient]['alpha']:g})"
                    )
                else:
                    entry["fit_rejected"] = "; ".join(
                        assessment["rejection_reasons"]
                    )
                    _log(
                        f"fit {orient}: REJECTED - {entry['fit_rejected']}"
                    )
        else:
            _log(f"fit {orient}: SKIPPED — only {len(pts_sorted)} good point(s), "
                 "need >= 3")
            entry["fit_skipped"] = f"only {len(pts_sorted)} good points (need >= 3)"
        calib[orient] = entry

    if not skip_qe:
        _log(f"[{total}/{total}] Qe probe tap={qe_tap_mm:g} mm: starting "
             f"({time.monotonic() - t0:.0f} s elapsed)")
        qe_result = _with_retries(
            "Qe probe",
            lambda: extract_qe(qe_tap_mm, f0_hz, sub, out_root=out_root,
                               npts=npts, version=version),
        )
        if qe_result is not None:
            calib["qe"] = {
                "tap_mm": float(qe_tap_mm),
                "qe_extracted": qe_result["qe_extracted"],
                "qe_target": float(qe_target),
                "f_res_hz": qe_result["f_res_hz"],
                "tau_max_s": qe_result["tau_max_s"],
                "convention": "Qe = 2*pi*f_res*tau_max/4 from S11 group delay",
            }
            _log(f"Qe extracted {qe_result['qe_extracted']:.3f} vs design "
                 f"target {qe_target:.3f} "
                 f"(x{qe_result['qe_extracted'] / qe_target:.3f})")
        else:
            dropped.append({"probe": "qe", "tap_mm": qe_tap_mm})

    calib["provenance"] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "hfss_version": version,
        "substrate": dict(sub),
        "resonator_dims": {k: float(v) for k, v in dims.items()},
        "f0_hz": float(f0_hz),
        "sweep": {"fstart_hz": (1.0 - SWEEP_SPAN) * f0_hz,
                  "fstop_hz": (1.0 + SWEEP_SPAN) * f0_hz, "npts": int(npts)},
        "mainline_orientations_probed": list(resolved_mainline_orientations),
        "probe_feed_gap_policy": {
            "schema": "metaclaw.filter-calibration-feed-gap-policy/1.0",
            "mode": "fixed",
            "gap_mm": PROBE_FEED_GAP_MM,
            "swept_with_resonator_gap": False,
        },
        "old_calib": old_calib,
        "method": ("two-resonator eigenmode splitting, non-contact "
                   "gap-coupled end probes (fixed 0.30 mm feed gap so the "
                   "resonator gap is the only swept geometry variable; "
                   "loading not de-embedded); "
                   "k=(f2^2-f1^2)/(f2^2+f1^2); Qe from S11 group delay"),
    }
    if dropped:
        calib["dropped"] = dropped

    required_orientations = sorted(
        set(resolved_mainline_orientations) | {"electric"}
    )
    accepted_orientations = [
        orientation
        for orientation in required_orientations
        if "k0" in calib.get(orientation, {})
        and "alpha" in calib.get(orientation, {})
    ]
    missing_or_rejected = [
        orientation
        for orientation in required_orientations
        if orientation not in accepted_orientations
    ]
    qe_accepted = skip_qe or "qe" in calib
    calib["campaign_acceptance"] = {
        "passed": not missing_or_rejected and qe_accepted,
        "required_orientations": required_orientations,
        "accepted_orientations": accepted_orientations,
        "missing_or_rejected_orientations": missing_or_rejected,
        "qe_required": not skip_qe,
        "qe_accepted": qe_accepted,
        "fit_quality_thresholds": {
            "min_r2": MIN_CALIBRATION_R2,
            "max_relative_residual": MAX_CALIBRATION_RELATIVE_RESIDUAL,
            "strictly_decreasing_required": True,
        },
    }

    calib_path = out_root / "calib_hfss.yaml"
    write_artifact(calib_path, calib, overwrite=True)
    _log(f"campaign complete in {time.monotonic() - t0:.0f} s -> {calib_path}")

    # summary table
    _log("=" * 76)
    _log(f"{'orientation':<11} {'gap mm':>7} {'k_HFSS':>9} {'k_old':>9} "
         f"{'miss x':>7}   f1/f2 (GHz)")
    for orient in ORIENTATIONS:
        for p in calib.get(orient, {}).get("points", []):
            _log(f"{orient:<11} {p['gap_mm']:>7.3f} {p['k_extracted']:>9.5f} "
                 f"{p['k_old_model']:>9.5f} {p['miss_factor']:>7.3f}   "
                 f"{p['f1'] / 1e9:.4f}/{p['f2'] / 1e9:.4f}")
    for orient in ORIENTATIONS:
        entry = calib.get(orient, {})
        if "k0" in entry:
            _log(f"{orient}: k0={entry['k0']:.5f}, alpha={entry['alpha']:.4f}, "
                 f"R^2={entry['r2']:.5f}")
    if "qe" in calib:
        q = calib["qe"]
        _log(f"Qe: extracted {q['qe_extracted']:.3f} vs target "
             f"{q['qe_target']:.3f} at tap {q['tap_mm']:g} mm")
    _log("=" * 76)
    return calib


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="calibrate_couplings",
        description="HFSS two-resonator coupling / tapped-Qe calibration campaign.",
    )
    parser.add_argument("--run", action="store_true",
                        help="Run the HFSS campaign (launches AEDT repeatedly; ~1 h).")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT),
                        help="Output root (default output/filter_demo/calib).")
    parser.add_argument("--f0", type=float, default=DEFAULT_F0_HZ,
                        help="Resonator design frequency in Hz (default 2.44e9).")
    parser.add_argument("--mainline-orientation", default="magnetic",
                        choices=list(ORIENTATIONS),
                        help="Orientation probed with the mainline gap list.")
    parser.add_argument(
        "--mainline-orientations",
        nargs="+",
        choices=list(ORIENTATIONS),
        default=None,
        help=(
            "One or more orientations probed with the mainline gap list; "
            "use 'magnetic mixed' for the complete flagship calibration."
        ),
    )
    parser.add_argument("--mainline-gaps", type=float, nargs="+",
                        default=list(MAINLINE_GAPS_MM))
    parser.add_argument("--electric-gaps", type=float, nargs="+",
                        default=list(ELECTRIC_GAPS_MM))
    parser.add_argument("--qe-tap", type=float, default=FLAGSHIP_TAP_MM)
    parser.add_argument("--skip-qe", action="store_true")
    parser.add_argument("--npts", type=int, default=SWEEP_NPTS)
    parser.add_argument("--version", default="2024.2")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.run:
        print("Pass --run to launch the HFSS calibration campaign "
              "(see --help for options).")
        return 2
    try:
        calib = run_campaign(
            out_root=args.out_root,
            f0_hz=args.f0,
            mainline_orientation=args.mainline_orientation,
            mainline_orientations=args.mainline_orientations,
            mainline_gaps=args.mainline_gaps,
            electric_gaps=args.electric_gaps,
            qe_tap_mm=args.qe_tap,
            npts=args.npts,
            version=args.version,
            skip_qe=args.skip_qe,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"ERROR: campaign aborted: {exc}")
        return 1
    acceptance = calib.get("campaign_acceptance", {})
    if acceptance.get("passed") is not True:
        _log(
            "ERROR: campaign completed diagnostically but failed promotion: "
            f"{acceptance}"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
