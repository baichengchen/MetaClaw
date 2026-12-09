"""filterlib.realization — microstrip open-loop filter realization.

Turns a normalized (N+2)x(N+2) coupling matrix plus a band spec into a
manufacturable microstrip layout built from square open-loop resonators
(Hong & Lancaster, "Microstrip Filters for RF/Microwave Applications",
2nd ed., Ch. 8 and Ch. 10).

Models implemented here, with provenance:

1. Microstrip analysis/synthesis — Hammerstad-Jensen closed forms
   (E. Hammerstad and O. Jensen, "Accurate models for microstrip
   computer-aided design", IEEE MTT-S Digest 1980), including the
   Jensen effective-width correction for finite metal thickness t.
   Accuracy of the underlying fits is ~0.2% for Z0 in the usual
   0.1 <= w/h <= 20 range; adequate for first-pass layout, HFSS is the
   final authority.

2. Inter-resonator coupling vs gap — empirical exponential-decay model
       k(s) = k0 * exp(-alpha * s / h)
   in the form of the coupling-coefficient curves published by Hong &
   Lancaster for square open-loop resonator pairs in the three canonical
   orientations (electric / magnetic / mixed).  IMPORTANT HONESTY NOTE:
   the constants in ``CALIB`` below are engineering estimates chosen to
   reproduce the qualitative behaviour and plausible magnitudes of those
   published curves (k of a few percent at s ~ 0.2-0.5 mm on thin soft
   substrates, electric coupling decaying fastest); they were NOT
   regression-fitted to the published (er=10.8) data nor yet extracted
   from full-wave simulation.  ``CALIB`` is module-level and mutable on
   purpose: it is the calibration hook where HFSS two-resonator
   eigenmode extractions (k = (f2^2 - f1^2)/(f2^2 + f1^2)) should
   overwrite {k0, alpha} per orientation for production-quality designs.

3. External Q of a tapped-line feed — standard tapped half-wavelength
   resonator relation (J. S. Wong, "Microstrip tapped-line filter
   design", IEEE T-MTT 1979; also Hong & Lancaster Sec. 8.4):
       Qe = (pi/2) * (Z_feed / Z_res) / sin^2(pi * d / L)
   where L is the total resonator strip length (lambda_g/2), and d is
   the tap distance from the strip midpoint (the current maximum),
   measured along the strip.  Tapping at the midpoint gives no coupling
   (Qe -> inf); tapping toward the open ends strengthens it.

Coordinate conventions match the pinned geometry schema: origin at the
board lower-left corner, units mm, simple CCW polygons, full bottom
ground plane implicit.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ETA0_OHM = 376.730313668          # free-space wave impedance
C0_MM_PER_S = 2.99792458e11       # speed of light in mm/s

DEFAULT_SUBSTRATE: Dict[str, Any] = {
    "name": "RO4350B",
    "er": 3.66,
    "h_mm": 0.508,
    "tand": 0.0037,
    "metal_thickness_um": 35,
}

#: Manufacturing floor used by the layout generator (typical low-cost PCB fab).
MIN_GAP_MM = 0.10
MIN_TRACE_WIDTH_MM = 0.15

#: Empirical coupling-curve calibration, k(s) = k0 * exp(-alpha * s / h).
#: Engineering estimates in the spirit of Hong & Lancaster Ch. 8 coupling
#: curves for square open-loop resonators — NOT fitted to measured or
#: full-wave data yet.  Overwrite entries with HFSS eigenmode-extracted
#: values (k = (f2^2-f1^2)/(f2^2+f1^2) from a two-resonator model) to
#: calibrate.  Electric coupling decays fastest with gap, magnetic slowest.
CALIB: Dict[str, Dict[str, float]] = {
    "electric": {"k0": 0.235, "alpha": 3.50},
    "magnetic": {"k0": 0.132, "alpha": 1.60},
    "mixed": {"k0": 0.155, "alpha": 2.40},
}


# ---------------------------------------------------------------------------
# Hammerstad-Jensen microstrip model
# ---------------------------------------------------------------------------

def _coth(x: float) -> float:
    return math.cosh(x) / math.sinh(x)


def _z01(u: float) -> float:
    """Characteristic impedance of a microstrip in a homogeneous er=1
    medium (Hammerstad-Jensen), u = w/h."""
    fu = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    return (ETA0_OHM / (2.0 * math.pi)) * math.log(
        fu / u + math.sqrt(1.0 + (2.0 / u) ** 2)
    )


def _eeff0(u: float, er: float) -> float:
    """Quasi-static effective permittivity (Hammerstad-Jensen), zero
    thickness."""
    a = (
        1.0
        + (1.0 / 49.0)
        * math.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    )
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    return (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)


def microstrip_analysis(w_mm: float, er: float, h_mm: float, t_um: float = 35.0) -> dict:
    """Analyze a microstrip line: return {"z0": ohms, "eeff": -}.

    Hammerstad-Jensen closed forms with the Jensen effective-width
    correction for finite strip thickness ``t_um`` (set t_um=0 to
    disable).  Quasi-static (no dispersion) — fine below ~10 GHz on
    0.5 mm soft substrates.
    """
    if w_mm <= 0 or h_mm <= 0 or er < 1.0:
        raise ValueError("w_mm and h_mm must be > 0 and er >= 1")
    u = w_mm / h_mm
    if t_um and t_um > 0.0:
        th = (t_um * 1e-3) / h_mm  # t/h
        # Jensen thickness correction (effective width increase)
        du1 = (th / math.pi) * math.log(
            1.0 + 4.0 * math.e / (th * _coth(math.sqrt(6.517 * u)) ** 2)
        )
        dur = 0.5 * (1.0 + 1.0 / math.cosh(math.sqrt(er - 1.0))) * du1
        u1 = u + du1   # homogeneous-medium corrected width
        ur = u + dur   # mixed-dielectric corrected width
    else:
        u1 = ur = u
    z01_ur = _z01(ur)
    z01_u1 = _z01(u1)
    ee_ur = _eeff0(ur, er)
    z0 = z01_ur / math.sqrt(ee_ur)
    eeff = ee_ur * (z01_u1 / z01_ur) ** 2
    return {"z0": z0, "eeff": eeff}


def microstrip_synth_width(z0_target: float, er: float, h_mm: float) -> float:
    """Synthesize the microstrip width (mm) for a target Z0 by bisection
    on :func:`microstrip_analysis` (35 um copper assumed).

    Z0 is strictly decreasing in width, so plain bisection converges.
    """
    if z0_target <= 0:
        raise ValueError("z0_target must be > 0")
    lo, hi = 0.01 * h_mm, 20.0 * h_mm
    z_lo = microstrip_analysis(lo, er, h_mm)["z0"]
    z_hi = microstrip_analysis(hi, er, h_mm)["z0"]
    if not (z_hi < z0_target < z_lo):
        raise ValueError(
            f"z0_target={z0_target} outside synthesizable range "
            f"[{z_hi:.1f}, {z_lo:.1f}] ohm for er={er}, h={h_mm} mm"
        )
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        z_mid = microstrip_analysis(mid, er, h_mm)["z0"]
        if z_mid > z0_target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return 0.5 * (lo + hi)


def guided_wavelength_mm(f_hz: float, w_mm: float, er: float, h_mm: float) -> float:
    """Guided wavelength (mm) of the microstrip at f_hz using the
    thickness-corrected quasi-static eeff."""
    if f_hz <= 0:
        raise ValueError("f_hz must be > 0")
    eeff = microstrip_analysis(w_mm, er, h_mm)["eeff"]
    return C0_MM_PER_S / (f_hz * math.sqrt(eeff))


# ---------------------------------------------------------------------------
# Coupling and external-Q empirical models
# ---------------------------------------------------------------------------

def _substrate_h(substrate: Optional[dict]) -> float:
    sub = substrate if substrate else DEFAULT_SUBSTRATE
    return float(sub["h_mm"])


def coupling_vs_gap(gap_mm: float, orientation: str, substrate: Optional[dict]) -> float:
    """Coupling coefficient k for a pair of square open-loop resonators
    separated edge-to-edge by ``gap_mm``.

    Empirical model k = k0 * exp(-alpha * gap / h) with per-orientation
    constants from the module-level ``CALIB`` dict (see module docstring
    for provenance and calibration instructions).  ``orientation`` must
    be one of "electric", "magnetic", "mixed".
    """
    if orientation not in CALIB:
        raise ValueError(
            f"orientation {orientation!r} not in {sorted(CALIB)}"
        )
    if gap_mm <= 0:
        raise ValueError("gap_mm must be > 0")
    h = _substrate_h(substrate)
    c = CALIB[orientation]
    return float(c["k0"]) * math.exp(-float(c["alpha"]) * gap_mm / h)


def gap_for_coupling(k_target: float, orientation: str, substrate: Optional[dict]) -> float:
    """Invert :func:`coupling_vs_gap` by bisection: gap (mm) giving
    |k| = k_target for the given orientation.  Raises ValueError when the
    requested coupling exceeds what the model provides at the minimum
    modeled gap (0.02 mm)."""
    if k_target <= 0:
        raise ValueError("k_target must be > 0 (pass |k|)")
    h = _substrate_h(substrate)
    lo = 0.02
    hi = 20.0 * h
    k_lo = coupling_vs_gap(lo, orientation, substrate)
    if k_target > k_lo:
        raise ValueError(
            f"k_target={k_target:.4f} exceeds model maximum "
            f"{k_lo:.4f} at gap={lo} mm for orientation={orientation!r}"
        )
    while coupling_vs_gap(hi, orientation, substrate) > k_target:
        hi *= 2.0
        if hi > 1e4:
            raise ValueError("could not bracket gap for k_target")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if coupling_vs_gap(mid, orientation, substrate) > k_target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return 0.5 * (lo + hi)


def external_q_tap(qe_target: float, resonator: dict, substrate: Optional[dict]) -> float:
    """Tap position (mm from the corner of the tapped side) realizing an
    external quality factor ``qe_target`` with a direct-tapped feed line.

    Model (Wong 1979 / Hong & Lancaster Sec. 8.4, tapped half-wave
    resonator):  Qe = (pi/2) * (Z_feed / Z_res) / sin^2(pi*d/L)  where L
    is the resonator strip length (lambda_g/2) and d is the tap distance
    from the strip MIDPOINT (current maximum) measured along the strip.
    Solving for d:  d = (L/pi) * asin( sqrt( pi*Zf / (2*Zr*Qe) ) ).

    ``resonator`` dict keys:
      side_mm          outer side of the square open loop (required)
      strip_length_mm  total strip length L (required)
      z0_res_ohm       resonator line impedance (default 50)
      feed_z0_ohm      feed line impedance (default 50)

    The open-loop strip midpoint sits at the center of the side opposite
    the gap opening; the returned value is the distance from the nearest
    corner of that side to the tap point, i.e. side/2 - d.  The result
    is clamped to [MIN_TRACE_WIDTH_MM, side/2] and the tap is assumed to
    stay on the tapped side (true for practical Qe; the clamp keeps the
    geometry legal otherwise — a real design past the clamp should use a
    coupled-line feed instead).
    """
    if qe_target <= 0:
        raise ValueError("qe_target must be > 0")
    side = float(resonator["side_mm"])
    length = float(resonator["strip_length_mm"])
    z_res = float(resonator.get("z0_res_ohm", 50.0))
    z_feed = float(resonator.get("feed_z0_ohm", 50.0))
    s2 = (math.pi * z_feed) / (2.0 * z_res * qe_target)
    if s2 >= 1.0:
        # Requested Qe below the tapped-line minimum (pi/2 * Zf/Zr):
        # strongest tap is at the open end; clamp to the side edge.
        d = 0.5 * length
    else:
        d = (length / math.pi) * math.asin(math.sqrt(s2))
    t_corner = side / 2.0 - d
    return float(min(max(t_corner, MIN_TRACE_WIDTH_MM), side / 2.0))


# ---------------------------------------------------------------------------
# Open-loop resonator polygon
# ---------------------------------------------------------------------------

def _rotate_pts(pts: List[Tuple[float, float]], cx: float, cy: float,
                quarter_turns: int) -> List[Tuple[float, float]]:
    out = pts
    for _ in range(quarter_turns % 4):
        out = [(cx - (y - cy), cy + (x - cx)) for (x, y) in out]
    return out


def _open_loop_polygon(x0: float, y0: float, side: float, w: float,
                       g_open: float, opening: str) -> List[List[float]]:
    """CCW simple polygon (C-shape) for a square open-loop resonator with
    lower-left outer corner at (x0, y0), outer side ``side``, trace width
    ``w`` and an opening slit of width ``g_open`` centered on the given
    side ("east"/"north"/"west"/"south")."""
    a = side
    yc = a / 2.0
    # Base shape: opening centered on the EAST side. Outer boundary CCW,
    # inner boundary CW, connected through the slit — a simple polygon.
    pts = [
        (a, yc + g_open / 2.0),
        (a, a),
        (0.0, a),
        (0.0, 0.0),
        (a, 0.0),
        (a, yc - g_open / 2.0),
        (a - w, yc - g_open / 2.0),
        (a - w, w),
        (w, w),
        (w, a - w),
        (a - w, a - w),
        (a - w, yc + g_open / 2.0),
    ]
    turns = {"east": 0, "north": 1, "west": 2, "south": 3}
    if opening not in turns:
        raise ValueError(f"opening must be one of {sorted(turns)}")
    pts = _rotate_pts(pts, a / 2.0, a / 2.0, turns[opening])
    return [[round(x0 + x, 6), round(y0 + y, 6)] for (x, y) in pts]


def _rect_polygon(x0: float, y0: float, x1: float, y1: float) -> List[List[float]]:
    """CCW rectangle polygon."""
    return [
        [round(x0, 6), round(y0, 6)],
        [round(x1, 6), round(y0, 6)],
        [round(x1, 6), round(y1, 6)],
        [round(x0, 6), round(y1, 6)],
    ]


# ---------------------------------------------------------------------------
# Layout generator
# ---------------------------------------------------------------------------

def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _grid_positions(n_res: int) -> Dict[int, Tuple[int, str]]:
    """Vertical-serpentine folded arrangement on a 2-row grid with
    ceil(N/2) columns.  Column j holds resonators 2j+1 and 2j+2; the
    entry row alternates per column so the mainline path snakes
    down/across/up.  For N=4 this is the classic folded quadruplet:
    res1 top-left, res2 bottom-left, res3 bottom-right, res4 top-right,
    with the 1-4 cross coupling across the top row and ports naturally
    on the west (res1) and east (resN, always in the last column) edges.
    """
    pos: Dict[int, Tuple[int, str]] = {}
    for i in range(1, n_res + 1):
        col = (i - 1) // 2
        first = (i - 1) % 2 == 0
        if col % 2 == 0:
            row = "top" if first else "bottom"
        else:
            row = "bottom" if first else "top"
        pos[i] = (col, row)
    return pos


def design_open_loop_filter(spec: Any, M: np.ndarray) -> dict:
    """Generate a microstrip square open-loop filter layout from a
    normalized (N+2)x(N+2) coupling matrix ``M`` (index 0 = source,
    1..N = resonators, N+1 = load) and a band spec.

    ``spec`` may be a filterlib.spec.FilterSpec instance or a plain dict
    with keys f0_hz, bw_hz, substrate (optional), z0 (optional).

    Returns the pinned geometry JSON dict (schema
    "metaclaw.filter-geometry/1.0") extended with:
      "design_log": list[str] — one human-readable line per decision;
      "couplings":  {"k": [[i, j, k], ...], "qe_in", "qe_out",
                     "gaps_mm": {"i-j": gap}, "orientations": {...},
                     "taps_mm_from_corner": {...}}.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 4:
        raise ValueError("M must be a square (N+2)x(N+2) matrix with N >= 2")
    n_res = M.shape[0] - 2

    f0 = float(_spec_get(spec, "f0_hz"))
    bw = float(_spec_get(spec, "bw_hz"))
    sub = _spec_get(spec, "substrate") or dict(DEFAULT_SUBSTRATE)
    z0 = float(_spec_get(spec, "z0", 50.0) or 50.0)
    er = float(sub["er"])
    h = float(sub["h_mm"])
    t_um = float(sub.get("metal_thickness_um", 35.0))
    fbw = bw / f0

    log: List[str] = []
    log.append(
        f"Substrate {sub.get('name', 'custom')}: er={er:g}, h={h:g} mm, "
        f"t={t_um:g} um, tan_d={sub.get('tand', 0.0):g}."
    )
    log.append(
        f"Band: f0={f0 / 1e9:.4f} GHz, BW={bw / 1e6:.1f} MHz "
        f"-> fractional bandwidth FBW={fbw * 100:.2f}%."
    )

    # --- resonator sizing -------------------------------------------------
    w_line = microstrip_synth_width(z0, er, h)
    if w_line < MIN_TRACE_WIDTH_MM:
        raise ValueError(
            f"synthesized trace width {w_line:.3f} mm below manufacturable "
            f"minimum {MIN_TRACE_WIDTH_MM} mm"
        )
    ana = microstrip_analysis(w_line, er, h, t_um)
    lam_g = guided_wavelength_mm(f0, w_line, er, h)
    strip_len = lam_g / 2.0
    g_open = 0.5  # opening slit width, mm (>= MIN_GAP_MM)
    side = w_line + (strip_len + g_open) / 4.0
    log.append(
        f"Hammerstad-Jensen: {z0:g}-ohm line width w={w_line:.3f} mm "
        f"(eeff={ana['eeff']:.3f})."
    )
    log.append(
        f"Guided wavelength at f0: {lam_g:.2f} mm -> half-wave strip length "
        f"L={strip_len:.2f} mm; square open-loop outer side a={side:.2f} mm "
        f"(centerline 4*(a-w) - {g_open:g} mm opening = L)."
    )

    # --- arrangement -------------------------------------------------------
    n_cols = (n_res + 1) // 2
    pos = _grid_positions(n_res)
    cell = {v: k for k, v in pos.items()}  # (col,row) -> res index
    log.append(
        f"Folded arrangement: {n_res} resonators on 2 rows x {n_cols} "
        f"columns (vertical serpentine; res1 west/top, res{n_res} in the "
        f"last column for west/east feeds)."
    )

    # adjacency pairs
    vpairs: List[Tuple[int, int]] = []
    for col in range(n_cols):
        if (col, "top") in cell and (col, "bottom") in cell:
            i, j = sorted((cell[(col, "top")], cell[(col, "bottom")]))
            vpairs.append((i, j))
    hpairs: List[Tuple[int, int, str, int]] = []  # (i, j, row, left_col)
    for row in ("top", "bottom"):
        for col in range(n_cols - 1):
            if (col, row) in cell and (col + 1, row) in cell:
                i, j = cell[(col, row)], cell[(col + 1, row)]
                hpairs.append((min(i, j), max(i, j), row, col))

    def _orientation(i: int, j: int, vertical: bool) -> str:
        if abs(i - j) == 1:
            return "magnetic" if vertical else "mixed"
        return "electric"  # cross coupling -> transmission zeros

    # --- gaps from couplings ----------------------------------------------
    gaps: Dict[Tuple[int, int], float] = {}
    orientations: Dict[Tuple[int, int], str] = {}
    k_list: List[List[float]] = []
    realized: set = set()
    default_gap = round(3.0 * h, 4)

    def _pair_gap(i: int, j: int, vertical: bool) -> float:
        orient = _orientation(i, j, vertical)
        k_signed = fbw * M[i, j]
        orientations[(i, j)] = orient
        realized.add((i, j))
        if abs(k_signed) < 1e-9:
            log.append(
                f"Coupling {i}-{j}: M={M[i, j]:+.4f} ~ 0 -> spacer gap "
                f"{default_gap:g} mm (no intended coupling)."
            )
            gaps[(i, j)] = default_gap
            return default_gap
        gap = gap_for_coupling(abs(k_signed), orient, sub)
        note = ""
        if gap < MIN_GAP_MM:
            note = (
                f" [CLAMPED to {MIN_GAP_MM} mm fab minimum; realized k will "
                f"undershoot the target — recalibrate CALIB or widen BW]"
            )
            gap = MIN_GAP_MM
        gap = round(gap, 4)
        gaps[(i, j)] = gap
        k_list.append([int(i), int(j), round(float(k_signed), 6)])
        log.append(
            f"Coupling {i}-{j}: M={M[i, j]:+.4f} -> k={k_signed:+.4f} "
            f"({orient}) -> gap {gap:.3f} mm{note}."
        )
        return gap

    for (i, j) in vpairs:
        _pair_gap(i, j, vertical=True)
    for (i, j, _row, _col) in hpairs:
        _pair_gap(i, j, vertical=False)

    # report couplings the arrangement cannot realize
    for i in range(1, n_res + 1):
        for j in range(i + 1, n_res + 1):
            if abs(M[i, j]) > 1e-6 and (i, j) not in realized:
                k_val = fbw * M[i, j]
                k_list.append([int(i), int(j), round(float(k_val), 6)])
                log.append(
                    f"WARNING: coupling {i}-{j} (M={M[i, j]:+.4f}) is not "
                    f"between adjacent resonators in this arrangement and is "
                    f"NOT physically realized."
                )

    # --- x positions -------------------------------------------------------
    # column spacing set by the mainline horizontal pair crossing each
    # column boundary; remaining (cross) horizontal pairs met by sliding
    # their resonators along x.
    spacing_setters: set = set()
    spacing_pairs: set = set()
    col_x: List[float] = [0.0]
    for col in range(n_cols - 1):
        spanning = [p for p in hpairs if p[3] == col]
        mainline = [p for p in spanning if abs(p[0] - p[1]) == 1]
        chosen = mainline[0] if mainline else (spanning[0] if spanning else None)
        if chosen is not None:
            hgap = gaps[(chosen[0], chosen[1])]
            spacing_setters.update((chosen[0], chosen[1]))
            spacing_pairs.add((chosen[0], chosen[1]))
        else:
            hgap = default_gap
        col_x.append(col_x[col] + side + hgap)

    # y positions
    vgap_by_col: Dict[int, float] = {}
    for (i, j) in vpairs:
        vgap_by_col[pos[i][0]] = gaps[(i, j)]
    vgap_default = (
        round(sum(vgap_by_col.values()) / len(vgap_by_col), 4)
        if vgap_by_col
        else default_gap
    )

    res_xy: Dict[int, List[float]] = {}
    for i in range(1, n_res + 1):
        col, row = pos[i]
        x = col_x[col]
        vg = vgap_by_col.get(col, vgap_default)
        y = 0.0 if row == "bottom" else side + vg
        res_xy[i] = [x, y]

    # slide resonators to hit cross-coupling gaps
    for (i, j, row, col) in hpairs:
        if (i, j) in spacing_pairs:
            continue  # this pair set the column spacing
        current = res_xy[j][0] - res_xy[i][0] - side
        need = gaps[(i, j)]
        delta = current - need
        if abs(delta) < 1e-9:
            continue
        movable = [r for r in (i, j) if r not in spacing_setters]
        if not movable:
            log.append(
                f"WARNING: cannot slide resonators {i}/{j} to realize their "
                f"gap ({need:.3f} mm wanted, {current:.3f} mm placed) — both "
                f"pinned by mainline spacing."
            )
            continue
        share = delta / len(movable)
        if i in movable:
            res_xy[i][0] += share
        if j in movable:
            res_xy[j][0] -= share
        log.append(
            f"Cross-coupling {i}-{j}: slid resonator(s) "
            f"{'/'.join(str(r) for r in movable)} by {abs(share):.3f} mm to "
            f"set gap {need:.3f} mm (grid spacing was {current:.3f} mm)."
        )

    # --- normalize into the board with margins/feed runs -------------------
    feed_len = max(3.0 * h, 2.0)
    margin_y = max(3.0 * h, 2.0)
    xmin = min(v[0] for v in res_xy.values())
    ymin = min(v[1] for v in res_xy.values())
    dx, dy = feed_len - xmin, margin_y - ymin
    for v in res_xy.values():
        v[0] += dx
        v[1] += dy
    xmax = max(v[0] for v in res_xy.values()) + side
    ymax = max(v[1] for v in res_xy.values()) + side
    board_w = round(xmax + feed_len, 4)
    board_l = round(ymax + margin_y, 4)
    log.append(
        f"Board sized {board_w:g} x {board_l:g} mm ({feed_len:g} mm feed "
        f"runs west/east, >= {max(3.0 * h, 2.0):g} mm (>=3h) margins)."
    )

    # --- opening (slit) sides ----------------------------------------------
    opening: Dict[int, str] = {}
    for i in range(1, n_res + 1):
        opening[i] = "south" if pos[i][1] == "bottom" else "north"
    for (i, j, row, col) in hpairs:
        if abs(i - j) > 1:  # electric cross pair: slits face each other
            left, right = (i, j) if res_xy[i][0] < res_xy[j][0] else (j, i)
            opening[left] = "east"
            opening[right] = "west"
    # feed requirements: strip midpoint must sit on the fed side
    opening[1] = "east"          # fed from the west
    opening[n_res] = "west"      # fed from the east
    log.append(
        "Slit orientations: cross-coupled pair slits face each other "
        "(electric coupling -> transmission zeros); mainline neighbours "
        "keep slits away from coupled edges (magnetic/mixed)."
    )

    # --- tapped feeds -------------------------------------------------------
    qe_in = 1.0 / (fbw * M[0, 1] ** 2)
    qe_out = 1.0 / (fbw * M[n_res, n_res + 1] ** 2)
    res_desc = {
        "side_mm": side,
        "strip_length_mm": strip_len,
        "z0_res_ohm": z0,
        "feed_z0_ohm": z0,
    }
    tap_in = external_q_tap(qe_in, res_desc, sub)
    tap_out = external_q_tap(qe_out, res_desc, sub)
    log.append(
        f"External Q: Qe_in={qe_in:.2f}, Qe_out={qe_out:.2f} "
        f"(Qe = 1/(FBW*Ms1^2)) -> tap points {tap_in:.2f} / {tap_out:.2f} mm "
        f"from the corner of the fed side (sin^2 tapped-line relation)."
    )

    def _tap_y(res_idx: int, tap_from_corner: float) -> float:
        x, y = res_xy[res_idx]
        row = pos[res_idx][1]
        if row == "top":     # neighbour below -> tap on the upper half
            return y + side - tap_from_corner
        return y + tap_from_corner  # neighbour above -> lower half

    y_tap_in = _tap_y(1, tap_in)
    y_tap_out = _tap_y(n_res, tap_out)

    shapes: List[dict] = []
    shapes.append({
        "id": "feed_in",
        "type": "polygon",
        "layer": "top",
        "points_mm": _rect_polygon(
            0.0, y_tap_in - w_line / 2.0, res_xy[1][0], y_tap_in + w_line / 2.0
        ),
    })
    for i in range(1, n_res + 1):
        x, y = res_xy[i]
        shapes.append({
            "id": f"res{i}",
            "type": "polygon",
            "layer": "top",
            "points_mm": _open_loop_polygon(x, y, side, w_line, g_open, opening[i]),
        })
    shapes.append({
        "id": "feed_out",
        "type": "polygon",
        "layer": "top",
        "points_mm": _rect_polygon(
            res_xy[n_res][0] + side, y_tap_out - w_line / 2.0,
            board_w, y_tap_out + w_line / 2.0
        ),
    })
    log.append(
        f"Emitted {len(shapes)} polygons: feed_in + res1..res{n_res} + "
        f"feed_out; 50-ohm feeds touch the west/east board edges."
    )

    ports = [
        {"id": "P1", "edge": "west", "x_mm": 0.0,
         "y_mm": round(y_tap_in, 6), "width_mm": round(w_line, 6)},
        {"id": "P2", "edge": "east", "x_mm": board_w,
         "y_mm": round(y_tap_out, 6), "width_mm": round(w_line, 6)},
    ]

    couplings = {
        "k": k_list,
        "qe_in": round(float(qe_in), 4),
        "qe_out": round(float(qe_out), 4),
        "gaps_mm": {f"{i}-{j}": float(g) for (i, j), g in gaps.items()},
        "orientations": {f"{i}-{j}": o for (i, j), o in orientations.items()},
        "taps_mm_from_corner": {
            "input": round(float(tap_in), 4),
            "output": round(float(tap_out), 4),
        },
    }

    return {
        "schema": "metaclaw.filter-geometry/1.0",
        "units": "mm",
        "substrate": dict(sub),
        "board": {"w_mm": float(board_w), "l_mm": float(board_l)},
        "shapes": shapes,
        "ports": ports,
        "meta": {
            "f0_hz": f0,
            "bw_hz": bw,
            "notes": (
                f"{n_res}-pole square open-loop filter, folded arrangement; "
                "gaps from empirical CALIB coupling curves (uncalibrated "
                "first pass — validate in HFSS)."
            ),
        },
        "design_log": log,
        "couplings": couplings,
    }
