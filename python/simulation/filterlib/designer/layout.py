"""Release-A, integer-nanometre copper generators, with first-order physics.

Widths/propagation and open ends call L1 (Hammerstad/Jensen, Kirschning/
Jansen); no inverse-EM claim is made. Coupled sections are quarter waves,
forming composite half-wave resonators (Pozar ch. 8). Hairpin taps follow
Hong & Lancaster (2001), sec. 5.2; gap maps are quasi-TEM seed curves only.
See LAYOUT.md for the explicit shoulder and mitre approximations/domains.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from numbers import Integral
from typing import Mapping

import numpy as np
from scipy.optimize import brentq

from . import microstrip as ms
from .contracts import (ContractError, FilterPhysicalDesign, FilterRequirement,
                        Layer, Polygon, Port, SynthesisResult, canonical_json,
                        revision_id)

GRID_M = 1e-9
META_PREFIX = "layout_meta:"
_OPTION_DEFAULTS = {"corner_style": "mitred", "orientation": "uniform"}


def _snap(value: float) -> float:
    return round(float(value) * 1e9) / 1e9


def _polygon(name: str, net: str, role: str, points) -> Polygon:
    return Polygon(name, net, tuple((_snap(x), _snap(y)) for x, y in points), role)


def _rect(name: str, net: str, role: str, x0, y0, x1, y1) -> Polygon:
    if x1 <= x0 or y1 <= y0:
        raise ContractError(f"{name}: nonpositive copper rectangle")
    return _polygon(name, net, role, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _metadata(design: FilterPhysicalDesign) -> dict:
    records = [s[len(META_PREFIX):] for s in design.annotations if s.startswith(META_PREFIX)]
    if len(records) != 1:
        raise ContractError("design needs exactly one layout_meta regeneration record")
    try:
        data = json.loads(records[0])
        if data["version"] != 1:
            raise ContractError("unsupported layout regeneration version")
        return data
    except (ValueError, KeyError, TypeError) as exc:
        raise ContractError("invalid layout_meta regeneration record") from exc


def _layout_options(topology: str, options: Mapping | None = None) -> dict[str, str]:
    """Validate categorical choices outside physical/1's numeric parameters."""
    if options is not None and (not isinstance(options, Mapping) or set(options)-set(_OPTION_DEFAULTS)):
        raise ContractError("layout options must contain only corner_style and orientation")
    values = {**_OPTION_DEFAULTS, **(options or {})}
    for key, choices in (("corner_style", ("mitred", "square")), ("orientation", ("uniform", "alternating"))):
        if not isinstance(values[key], str) or values[key] not in choices:
            raise ContractError(f"{key} must be one of {', '.join(choices)}")
    if topology != "hairpin_bandpass" and values != _OPTION_DEFAULTS:
        raise ContractError("corner_style and orientation options apply only to hairpin_bandpass")
    if values["orientation"] == "alternating":
        raise ContractError("alternating hairpin orientation is not implemented: anti-parallel terminal reversal, pair-coupling characterization and edited-overlap mapping are not verified; no uniform-orientation fallback")
    return values


def _hairpin_corner_shortening(width_m: float, corner_style: str) -> float:
    """Signed length removed at each U corner, with metres as the unit.

    Mitred preserves the original geometric shortening (1-1/sqrt(2))*w.
    Square restores the half-width mitre triangle, area w^2/8 per corner;
    the engineering area-equivalent excess length is (w^2/8)/w=w/8.
    Represent that excess as a short isolated-line phase/loss section, NOT
    as a fitted shunt capacitance or a K-J-K bend model. The negative return
    adds this length in the circuit. In both cases require arm >=2*w; square
    additionally admits only beta*w <=pi/4 and 2*(w/8)<=0.1*effective_length.
    These are small-discontinuity guards, not calibrated accuracy bounds.
    """
    if corner_style == "mitred":
        return (1-1/math.sqrt(2))*width_m
    if corner_style == "square":
        return -width_m/8
    raise ContractError("corner_style must be one of mitred, square")


def _check_square_corner(width_m: float, effective_length_m: float, sub, frequencies_hz) -> None:
    """Fail outside the documented small phase-equivalent square-bend rule."""
    if width_m/4 > .1*effective_length_m:
        raise ContractError("square corner excess length exceeds 10% of resonator effective length")
    _, ee = ms.microstrip_z0_eeff(width_m, sub, frequencies_hz)
    phase = 2*math.pi*np.asarray(frequencies_hz)/ms.C0*np.sqrt(ee)*width_m
    if np.any(phase > math.pi/4):
        raise ContractError("square corner first-order model requires beta*width <= pi/4")


def is_axis_aligned(design: FilterPhysicalDesign) -> bool:
    """Whether every copper/board edge is exactly horizontal or vertical.

    This geometric predicate does not perform DRC, snap/staircase a sloping
    edge, or imply HARP admission. Empty, nonfinite, degenerate rings return
    False. Other validity questions (shorts, connectivity) belong to DRC.
    """
    if not isinstance(design, FilterPhysicalDesign):
        raise ContractError("is_axis_aligned requires a FilterPhysicalDesign")
    if not design.conductors:
        return False
    for points in (design.board_outline, *(p.points for p in design.conductors)):
        try:
            if len(points) < 3 or not all(len(p) == 2 and all(math.isfinite(float(c)) for c in p) for p in points):
                return False
            for a, b in zip(points, (*points[1:], points[0])):
                if a == b or a[0] != b[0] and a[1] != b[1]:
                    return False
            area2 = sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(points, (*points[1:], points[0])))
            if not math.isfinite(area2) or area2 == 0:
                return False
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _ranges(requirement: FilterRequirement) -> tuple[tuple[float, float], tuple[float, float]]:
    sub, rules = requirement.substrate, requirement.manufacturing
    wlo = math.ceil(max(rules.min_trace_m, .1 * sub.height_m,
                        2 * sub.copper_thickness_m + GRID_M) / (2 * GRID_M)) * 2 * GRID_M
    whi = math.floor(10 * sub.height_m / (2 * GRID_M)) * 2 * GRID_M
    glo = math.ceil(max(rules.min_gap_m, .1 * sub.height_m) / GRID_M) * GRID_M
    ghi = math.floor(10 * sub.height_m / GRID_M) * GRID_M
    if wlo >= whi or glo >= ghi:
        raise ContractError("manufacturing rules have no intersection with microstrip model domain")
    return (wlo, whi), (glo, ghi)


def _bracket_root(function, lo: float, hi: float, name: str) -> float:
    a, b = function(lo), function(hi)
    if a == 0:
        return lo
    if b == 0:
        return hi
    if a * b > 0:
        raise ContractError(f"{name}: target is outside the manufacturing/model bracket")
    return float(brentq(function, lo, hi, xtol=1e-15, rtol=1e-12))


def _coupled_inverse(ze: float, zo: float, requirement: FilterRequirement, frequency: float) -> tuple[float, float]:
    """Nested bracketed inversion, never a clipped least-squares solution.

    At each gap invert sqrt(Ze*Zo) monotonically in width; bracket the
    residual Ze/Zo in gap. The Jansen thickness branch is discontinuous at
    gap=20t: search each continuous branch independently and verify both
    target impedances to relative 1e-7. No bridge across that jump is allowed.
    """
    sub = requirement.substrate
    (wlo, whi), (glo, ghi) = _ranges(requirement)
    if not ze > zo > 0:
        raise ContractError("coupled inversion requires Ze > Zo > 0")
    target = math.sqrt(ze * zo)

    def width(gap):
        def residual(w):
            m = ms.coupled_even_odd(w, gap, sub, frequency)
            return math.sqrt(m["z0e"] * m["z0o"]) - target
        return _bracket_root(residual, wlo, whi, "coupled width")

    def residual(gap):
        m = ms.coupled_even_odd(width(gap), gap, sub, frequency)
        return math.log(m["z0e"] / m["z0o"]) - math.log(ze / zo)

    boundary = 20 * sub.copper_thickness_m
    branches = [(glo, min(ghi, boundary))] if glo <= boundary else []
    if ghi > boundary:
        branches.append((max(glo, math.nextafter(boundary, math.inf)), ghi))
    for left, right in branches:
        if left > right:
            continue
        # Scanning finds admissible brackets when the width inversion is
        # unavailable at a branch endpoint. The actual inversion is Brent.
        previous = None
        for gap in np.geomspace(left, right, 65):
            try:
                value = residual(float(gap))
            except ContractError:
                previous = None
                continue
            if value == 0 or previous is not None and value * previous[1] < 0:
                root = float(gap) if value == 0 else _bracket_root(residual, previous[0], float(gap), "coupled gap")
                w = width(root)
                m = ms.coupled_even_odd(w, root, sub, frequency)
                if max(abs(m["z0e"] / ze - 1), abs(m["z0o"] / zo - 1)) < 1e-7:
                    return w, root
            previous = float(gap), value
    raise ContractError("even/odd impedance targets have no bracketed manufacturable solution")


def _shoulder_extension(width1: float, width2: float, sub) -> float:
    """First-order open-shoulder estimate, not a calibrated step formula.

    Delta=.5*(Delta_open(wide)-Delta_open(narrow))*(1-narrow/wide).
    A positive shunt C=C'_wide*Delta is placed at the step and Delta is
    removed from the wide line. Hammerstad fringing plus quasi-TEM energy
    equivalence supplies the seed; require each line's summed Delta <=20%
    of its uncorrected length. This extends no published step-fit domain.
    """
    narrow, wide = sorted((width1, width2))
    return .5 * max(0., ms.open_end_extension_m(wide, sub) -
                    ms.open_end_extension_m(narrow, sub)) * (1 - narrow / wide)


def _tap_qe(tap_m: float, length_m: float, zfeed: float, zres: float) -> float:
    """Tapped open-open half-wave TEM Qe; tap from its voltage-node midpoint.

    Qe=pi*Zfeed/(2*Zres*sin(pi*t/L)^2), 0<t<=L/2. Hong & Lancaster,
    sec. 5.2 eq. 5.26; NTU Microwave Filter Design ch.5 pp.11--12.
    Galvanic tap, lossless synchronous seed only, without tee/feed loading.
    """
    if not 0 < tap_m <= length_m / 2:
        raise ContractError("hairpin tap must lie between midpoint and open end")
    return math.pi * zfeed / (2 * zres * math.sin(math.pi * tap_m / length_m)**2)


def _hairpin_pair_k(width, gap, length, span, sub, frequency, *, corner_style="mitred"):
    """First-order distributed pair eigenfrequency design curve, not EM.

    Hong & Lancaster, IEEE MTT 46(1), 1998, pp.118--122, sec.III:
    k=abs(fe^2-fo^2)/(fe^2+fo^2). Same-orientation arms have mixed electric/
    magnetic coupling, which can cancel. Each symmetry mode terminates a
    coupled open arm against the remaining isolated U line. Solve the
    lossless junction susceptance numerator without tan poles. Isolated
    end stubs retain their own impedance. Only the adjacent arm is coupled;
    finite ground/bend capacitance/intra-U coupling are omitted. Require a
    unique modal resonance in 0.85..1.15*fref. Global gap monotonicity is NOT
    assumed; the caller isolates continuous branches and brackets roots.
    """
    corner = 2*_hairpin_corner_shortening(width, corner_style)
    arm = (length-span+corner)/2
    end = ms.open_end_extension_m(width, sub)
    other = length-arm+end
    modal = ms.coupled_even_odd(width, gap, sub, frequency)

    def residual(f, mode):
        z, ee = ms.microstrip_z0_eeff(width, sub, f)
        beta = 2*math.pi*np.asarray(f)/ms.C0*np.sqrt(ee)
        zm, em = modal["z0"+mode], modal["eeff_"+mode]
        theta = 2*math.pi*np.asarray(f)/ms.C0*math.sqrt(em)*arm
        b = np.tan(beta*end)/z
        co, so = np.cos(beta*other), np.sin(beta*other)
        return (b*np.cos(theta)+np.sin(theta)/zm)*co + so/z*(np.cos(theta)-zm*b*np.sin(theta))

    roots = []
    samples = np.linspace(.85*frequency, 1.15*frequency, 33)
    if corner_style == "square":
        _check_square_corner(width, length, sub, samples)
    for mode in ("e", "o"):
        values = residual(samples, mode)
        brackets = [(a, b) for a, b, va, vb in zip(samples, samples[1:], values, values[1:]) if va*vb <= 0]
        if len(brackets) != 1:
            raise ContractError("hairpin pair curve needs one modal resonance in 0.85..1.15*fref")
        roots.append(_bracket_root(lambda f: float(residual(f, mode)), *brackets[0], "hairpin modal resonance"))
    fe, fo = roots
    return abs(fe*fe-fo*fo)/(fe*fe+fo*fo)


def _initial(requirement, synthesis, options=None):
    sub, e = requirement.substrate, synthesis.electrical
    opts = _layout_options(synthesis.topology, options)
    f = float(e["reference_frequency_hz"])
    wrange, grange = _ranges(requirement)
    # Even-nm widths keep both edges on the grid around a grid-snapped centre.
    def width(z):
        return round(ms.width_for_z0(z, sub, f) / (2 * GRID_M)) * 2 * GRID_M
    p = {"w_feed_m": width(requirement.port_z0_ohm),
         "l_feed_m": _snap(max(3 * sub.height_m, .002)),
         "edge_clearance_m": _snap(max(requirement.manufacturing.copper_edge_clearance_m, sub.height_m))}
    bounds = {"w_feed_m": wrange,
              "l_feed_m": (max(sub.height_m, requirement.manufacturing.min_trace_m), .1),
              "edge_clearance_m": (max(GRID_M, requirement.manufacturing.copper_edge_clearance_m), .05)}

    def add(key, value, domain):
        p[key], bounds[key] = _snap(value), domain

    topology = synthesis.topology
    if topology == "stepped_impedance_lowpass":
        widths = [p["w_feed_m"], *(width(s["z0_ohm"]) for s in e["sections"]), p["w_feed_m"]]
        for i, section in enumerate(e["sections"], 1):
            w = widths[i]
            beta = 2 * math.pi * f / ms.C0 * math.sqrt(ms.microstrip_z0_eeff(w, sub, f)[1])
            raw = section["theta_rad"] / beta
            correction = sum(_shoulder_extension(w, other, sub) for other in (widths[i-1], widths[i+1]) if w > other)
            if correction > .2 * raw:
                raise ContractError("step shoulder correction exceeds 20% of line length")
            add(f"w_section_{i}_m", w, wrange)
            add(f"l_section_{i}_m", raw - correction, (max(wrange[0], .25 * raw), 2 * raw))
    elif topology == "parallel_coupled_bandpass":
        for i, section in enumerate(e["sections"]):
            w, gap = _coupled_inverse(section["z0e_ohm"], section["z0o_ohm"], requirement, f)
            w = round(w / (2 * GRID_M)) * 2 * GRID_M
            m = ms.coupled_even_odd(w, gap, sub, f)
            beta = math.pi * f / ms.C0 * (math.sqrt(m["eeff_e"]) + math.sqrt(m["eeff_o"]))
            raw = section["theta_rad"] / beta
            add(f"w_coupled_{i}_m", w, wrange)
            add(f"gap_coupled_{i}_m", gap, grange)
            add(f"l_coupled_{i}_m", raw - ms.open_end_extension_m(w, sub),
                (.5 * raw, 1.5 * raw))
    elif topology == "hairpin_bandpass":
        w = width(e["resonator_z0_ohm"])
        _, ee = ms.microstrip_z0_eeff(w, sub, f)
        raw = ms.C0 / (2 * f * math.sqrt(ee))
        # Centre-line spacing; ensures a nonnegative inner gap.
        span = max(2 * w + 2 * sub.height_m, 4 * w)
        length = raw - 2 * ms.open_end_extension_m(w, sub)
        corner = 2*_hairpin_corner_shortening(w, opts["corner_style"])
        if opts["corner_style"] == "square":
            _check_square_corner(w, length, sub, f)
        arm = (length - span + corner) / 2
        if arm < 2 * w:
            raise ContractError("hairpin half-wave is too short for two arms and the selected corner model")
        add("w_res_m", w, wrange)
        add("span_m", span, (w + grange[0], min(.65 * length, 10 * sub.height_m)))
        for i in range(1, synthesis.order + 1):
            add(f"l_res_{i}_m", length, (.75 * length, 1.25 * length))
        for i, target in enumerate(synthesis.couplings, 1):
            def residual(gap):
                return _hairpin_pair_k(w, gap, length, span, sub, f, corner_style=opts["corner_style"]) - target
            # Split at the thickness branch, as for the 2D inversion.
            intervals = [(grange[0], min(grange[1], 20 * sub.copper_thickness_m)),
                         (max(grange[0], math.nextafter(20 * sub.copper_thickness_m, math.inf)), grange[1])]
            gap = None
            for lo, hi in intervals:
                if lo > hi:
                    continue
                samples = np.geomspace(lo, hi, 33)
                previous = None
                for candidate in samples:
                    try:
                        value = residual(candidate)
                    except ContractError:
                        previous = None
                        continue
                    if value == 0 or previous is not None and value*previous[1] < 0:
                        gap = float(candidate) if value == 0 else _bracket_root(residual, previous[0], candidate, "hairpin gap/k curve")
                        break
                    previous = candidate, value
                if gap is not None:
                    break
            if gap is None:
                raise ContractError("hairpin target k is outside the first-order gap curve domain")
            add(f"gap_{i}_{i+1}_m", gap, grange)
        for key, qe in (("tap_in_m", synthesis.qe_in), ("tap_out_m", synthesis.qe_out)):
            ratio = math.pi * requirement.port_z0_ohm / (2 * e["resonator_z0_ohm"] * qe)
            if not 0 < ratio <= 1:
                raise ContractError("Qe outside tapped-line monotonic design curve")
            tap = raw / math.pi * math.asin(math.sqrt(ratio))
            add(key, tap, (GRID_M, (span - w - p["w_feed_m"]) / 2))
    elif topology == "stub_bandstop":
        for i, stub in enumerate(e["stubs"], 1):
            w = width(stub["z0_ohm"])
            beta = 2 * math.pi * f / ms.C0 * math.sqrt(ms.microstrip_z0_eeff(w, sub, f)[1])
            raw = stub["theta_rad"] / beta
            add(f"w_stub_{i}_m", w, wrange)
            # Length from through-line centre to open tip, not shoulder.
            add(f"l_stub_{i}_m", raw - ms.open_end_extension_m(w, sub), (.5 * raw, 1.5 * raw))
        beta = 2 * math.pi * f / ms.C0 * math.sqrt(ms.microstrip_z0_eeff(p["w_feed_m"], sub, f)[1])
        for i in range(1, synthesis.order):
            raw = math.pi / (2 * beta)
            add(f"spacing_{i}_m", raw, (.5 * raw, 1.5 * raw))
    else:
        raise ContractError(f"unsupported layout topology {topology!r}")
    return p, bounds


def _validate_parameters(parameters: Mapping[str, float], bounds) -> dict:
    if set(parameters) != set(bounds):
        raise ContractError("parameters and bounds must have identical names")
    result = {}
    for key, value in parameters.items():
        if isinstance(value, (bool, np.bool_)):
            raise ContractError(f"{key} must be a finite real number")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ContractError(f"{key} must be a finite real number") from exc
        lo, hi = bounds[key]
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ContractError(f"{key} outside parameter bounds [{lo:g}, {hi:g}]")
        if key.startswith("w_"):
            value = round(value * 5e8) / 5e8
        else:
            value = _snap(value)
        if not lo <= value <= hi:
            raise ContractError(f"{key}: grid snapping would leave its parameter bounds")
        result[key] = value
    return result


def _build(requirement, synthesis, parameters, bounds, options=None):
    p = _validate_parameters(parameters, bounds)
    sub, topology = requirement.substrate, synthesis.topology
    opts = _layout_options(topology, options)
    wfeed, feed, margin = p["w_feed_m"], p["l_feed_m"], p["edge_clearance_m"]
    copper, warnings = [], []
    n = synthesis.order
    if topology == "stepped_impedance_lowpass":
        widths = [p[f"w_section_{i}_m"] for i in range(1, n+1)]
        y = _snap(margin + max([wfeed, *widths]) / 2)
        x = feed
        copper.append(_rect("feed_p1", "signal", "feed", 0, y-wfeed/2, x, y+wfeed/2))
        for i, w in enumerate(widths, 1):
            adjacent = [p["w_feed_m"] if i == 1 else widths[i-2],
                        p["w_feed_m"] if i == n else widths[i]]
            delta = sum(_shoulder_extension(w, other, sub) for other in adjacent if w > other)
            if delta > .2 * (p[f"l_section_{i}_m"] + delta):
                raise ContractError("step shoulder correction exceeds 20% of line length")
            end = _snap(x + p[f"l_section_{i}_m"])
            copper.append(_rect(f"section_{i}", "signal", f"section_{i}", x, y-w/2, end, y+w/2))
            x = end
        bx = _snap(x+feed)
        copper.append(_rect("feed_p2", "signal", "feed", x, y-wfeed/2, bx, y+wfeed/2))
        by, py1, py2 = _snap(2*y), y, y
        warnings.append("First-order open-shoulder step capacitance; wide-line length shortened by the equivalent extension. Not geometry calibrated.")
    elif topology == "parallel_coupled_bandpass":
        x, y = feed, _snap(margin + max(wfeed, p["w_coupled_0_m"]) / 2)
        py1 = y
        copper.append(_rect("feed_p1", "signal", "feed", 0, y-wfeed/2, x, y+wfeed/2))
        for i in range(n+1):
            w, gap, length = (p[f"{key}_coupled_{i}_m"] for key in ("w", "gap", "l"))
            upper, end = _snap(y + w + gap), _snap(x + length)
            copper.append(_rect(f"coupled_{i}_lower", "signal" if i == 0 else f"resonator_{i}",
                                "feed" if i == 0 else f"resonator_{i}", x, y-w/2, end, y+w/2))
            copper.append(_rect(f"coupled_{i}_upper", "signal" if i == n else f"resonator_{i+1}",
                                "feed" if i == n else f"resonator_{i+1}", x, upper-w/2, end, upper+w/2))
            m = ms.coupled_even_odd(w, gap, sub, synthesis.center_hz)
            if not m["thickness_correction_applied"]:
                warnings.append(f"coupled_{i}: thickness_correction_applied=False; zero-thickness modal impedance approximation.")
            x, y = end, upper
        bx = _snap(x + feed)
        copper.append(_rect("feed_p2", "signal", "feed", x, y-wfeed/2, bx, y+wfeed/2))
        by, py2 = _snap(y + margin + max(wfeed, w)/2), y
        warnings.append("N+1 quarter-wave coupled sections form N half-wave resonators; each arm shortened by one isolated open-end extension, giving two end extensions per composite resonator. Unequal modal velocities retained by circuit model.")
    elif topology == "hairpin_bandpass":
        w, span = p["w_res_m"], p["span_m"]
        if span - w < requirement.manufacturing.min_gap_m:
            raise ContractError("hairpin inner-arm gap is below manufacturing minimum")
        corner = 2*_hairpin_corner_shortening(w, opts["corner_style"])
        base = _snap(margin + wfeed + 2 * sub.height_m + w / 2)
        yfeed = _snap(margin + wfeed / 2)
        centres, tops = [], []
        xleft = _snap(feed + w / 2)
        for i in range(1, n+1):
            arm = (p[f"l_res_{i}_m"] - span + corner) / 2
            if arm < 2*w:
                raise ContractError("hairpin arm length must be at least twice its width")
            if opts["corner_style"] == "square":
                _check_square_corner(w, p[f"l_res_{i}_m"], sub, synthesis.center_hz)
            xright, top = _snap(xleft + span), _snap(base + arm)
            centres.append(_snap((xleft+xright)/2))
            tops.append(top)
            net = "signal" if i in (1, n) else f"resonator_{i}"
            role = f"resonator_{i}"
            if opts["corner_style"] == "square":
                copper += [_rect(f"{role}_base", net, role, xleft-w/2, base-w/2, xright+w/2, base+w/2),
                           _rect(f"{role}_left_arm", net, role, xleft-w/2, base+w/2, xleft+w/2, top),
                           _rect(f"{role}_right_arm", net, role, xright-w/2, base+w/2, xright+w/2, top)]
            else:
                # One simple CCW polygon, half-width outer-corner mitres.
                points = ((xleft-w/2, top), (xleft-w/2, base), (xleft, base-w/2),
                          (xright, base-w/2), (xright+w/2, base), (xright+w/2, top),
                          (xright-w/2, top), (xright-w/2, base+w/2),
                          (xleft+w/2, base+w/2), (xleft+w/2, top))
                copper.append(_polygon(role, net, role, points))
            if i < n:
                gap = p[f"gap_{i}_{i+1}_m"]
                m = ms.coupled_even_odd(w, gap, sub, synthesis.center_hz)
                if not m["thickness_correction_applied"]:
                    warnings.append(f"gap_{i}_{i+1}: thickness_correction_applied=False; zero-thickness modal approximation.")
                xleft = _snap(xright + w + gap)
        xin, xout = _snap(centres[0]-p["tap_in_m"]), _snap(centres[-1]+p["tap_out_m"])
        if any(p[key] + wfeed/2 > span/2-w/2 for key in ("tap_in_m", "tap_out_m")):
            raise ContractError("hairpin tap feed must fit on the straight base away from mitres")
        if n == 1 and xout-xin-wfeed < requirement.manufacturing.min_gap_m:
            raise ContractError("single-hairpin taps would short the two feed routes")
        bx = _snap(xright + w/2 + feed)
        for name, x0, x1, tap in (("p1", 0, xin+wfeed/2, xin), ("p2", xout-wfeed/2, bx, xout)):
            copper.append(_rect(f"feed_{name}_horizontal", "signal", "feed", x0, yfeed-wfeed/2, x1, yfeed+wfeed/2))
            copper.append(_rect(f"feed_{name}_vertical", "signal", "feed", tap-wfeed/2, yfeed+wfeed/2,
                                tap+wfeed/2, base-w/2))
        by, py1, py2 = _snap(max(tops) + margin), yfeed, yfeed
        warnings += ["Hairpin gap/k curve: first-order distributed pair modal resonances, k=abs(fe^2-fo^2)/(fe^2+fo^2), isolated continuous gap branches; mixed electric/magnetic cancellation retained, requires EM characterization.",
                     "Hairpin tap/Qe curve: pi*Zfeed/(2*Zres*sin(pi*t/L)^2), tap measured from base voltage-node midpoint; first-order, requires EM characterization. GEOMETRY_CALIBRATED is not earned."]
        if opts["corner_style"] == "square":
            warnings.append("Square corners: three exactly abutting rectangles per U; first-order area-equivalent excess line length w/8 per bend (restored triangle w^2/8 divided by w). l_res includes w/4 excess per U; geometric path is shorter by w/4. Phase/loss line approximation, not a calibrated bend capacitance model.")
        else:
            warnings.append("Half-width 45-degree outer mitres; centre-line shortening 2*(1-1/sqrt(2))*w included. Bend capacitance and feed tee loading are uncalibrated.")
    elif topology == "stub_bandstop":
        y = _snap(margin + wfeed / 2)
        xs = [feed]
        for i in range(1, n):
            xs.append(_snap(xs[-1] + p[f"spacing_{i}_m"]))
        bx = _snap(xs[-1] + feed)
        copper.append(_rect("through", "signal", "through", 0, y-wfeed/2, bx, y+wfeed/2))
        tops = []
        for i, x in enumerate(xs, 1):
            w, length = p[f"w_stub_{i}_m"], p[f"l_stub_{i}_m"]
            if length <= wfeed/2:
                raise ContractError("stub length must extend beyond the through-line shoulder")
            tops.append(_snap(y+length))
            copper.append(_rect(f"stub_{i}", "signal", f"stub_{i}", x-w/2, y+wfeed/2, x+w/2, tops[-1]))
        by, py1, py2 = _snap(max(tops)+margin), y, y
        warnings.append("Open stubs shortened by Hammerstad extension; length measured from through centreline. Tee excess capacitance and inter-stub coupling neglected.")
    else:
        raise ContractError(f"unsupported layout topology {topology!r}")
    meta = {"version": 1, "requirement": requirement.to_dict(), "synthesis": synthesis.to_dict()}
    if options is not None and topology == "hairpin_bandpass":
        meta["options"] = opts
    annotations = ("Ground is finite board outline at z=0; top copper at h..h+t. Vertices snapped to 1 nm. Same-net primitives exactly abut along shared edges, without area overlap.",
                   *warnings, META_PREFIX + canonical_json(meta))
    design = FilterPhysicalDesign(
        topology, p, dict(bounds), ((0., 0.), (bx, 0.), (bx, by), (0., by)),
        (Layer("substrate", 0., sub.height_m, sub.eps_r, sub.tan_delta),
         Layer("air", sub.height_m, sub.height_m+max(5*sub.height_m, .005), kind="air")),
        tuple(copper), (Port("P1", requirement.port_z0_ohm, (0., py1), (1., 0.), wfeed),
                        Port("P2", requirement.port_z0_ohm, (bx, py2), (-1., 0.), wfeed)),
        sub.copper_thickness_m, sub.conductivity_s_per_m, sub.id, requirement.manufacturing,
        annotations=annotations, synthesis_ref=revision_id(synthesis.to_dict()))
    return design.finalize()


def generate(requirement: FilterRequirement, synthesis: SynthesisResult, *,
             corner_style: str = "mitred", orientation: str = "uniform") -> FilterPhysicalDesign:
    """Draw a bounded Release-A seed on the explicit requirement substrate.

    Missing substrate, incompatible requirement/seed, impossible widths/gaps,
    unimplemented ideal end transformers, and invalid geometry reject.
    Footprint compliance is reported by DRC, not silently imposed by scaling.
    Hairpin categorical options are retained in layout metadata; the original
    two-argument call keeps mitred/uniform geometry. Alternating orientation
    rejects pending anti-parallel coupling/overlap characterization.
    """
    if not isinstance(requirement, FilterRequirement) or not isinstance(synthesis, SynthesisResult):
        raise ContractError("generate requires FilterRequirement and SynthesisResult")
    (replace(requirement, ripple_db=.1) if synthesis.prototype == "butterworth" else requirement).validate()
    if requirement.substrate is None:
        raise ContractError("physical layout requires an explicit substrate")
    classes = {"stepped_impedance_lowpass": "lowpass", "parallel_coupled_bandpass": "bandpass",
               "hairpin_bandpass": "bandpass", "stub_bandstop": "bandstop"}
    if synthesis.topology not in classes:
        raise ContractError(f"unsupported layout topology {synthesis.topology!r}")
    opts = _layout_options(synthesis.topology, {"corner_style": corner_style, "orientation": orientation})
    options = opts if synthesis.topology == "hairpin_bandpass" else None
    if synthesis.filter_class != requirement.filter_class or classes[synthesis.topology] != requirement.filter_class:
        raise ContractError("requirement and synthesis filter class/topology mismatch")
    if isinstance(synthesis.order, bool) or not isinstance(synthesis.order, Integral) or not 1 <= synthesis.order <= 15:
        raise ContractError("layout synthesis order must be an integer in 1..15")
    for key in ("order", "prototype", "topology"):
        pinned = getattr(requirement, key)
        if pinned is not None and pinned != getattr(synthesis, key):
            raise ContractError(f"synthesis {key} differs from pinned requirement")
    e = synthesis.electrical
    if e.get("port_z0_ohm") != requirement.port_z0_ohm:
        raise ContractError("synthesis reference impedance differs from requirement.port_z0_ohm")
    fref = e.get("reference_frequency_hz")
    target = requirement.passband_high_hz if requirement.filter_class == "lowpass" else math.sqrt(requirement.passband_low_hz * requirement.passband_high_hz)
    if not isinstance(fref, (int, float)) or not math.isclose(fref, target, rel_tol=1e-12):
        raise ContractError("synthesis reference frequency differs from requirement")
    if requirement.filter_class != "lowpass":
        edges = e.get("band_edges_hz", ())
        if len(edges) != 2 or not all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(edges, (requirement.passband_low_hz, requirement.passband_high_hz))):
            raise ContractError("synthesis band edges differ from requirement")
    if synthesis.topology in ("stepped_impedance_lowpass", "stub_bandstop") and not math.isclose(e.get("load_transformer_turns_ratio", 0), 1., abs_tol=1e-12):
        raise ContractError("ideal output transformer is not physically implemented; use a unity-termination seed")
    try:
        p, bounds = _initial(requirement, synthesis, options)
        return _build(requirement, synthesis, p, bounds, options)
    except (KeyError, TypeError, IndexError) as exc:
        raise ContractError(f"incomplete {synthesis.topology} synthesis: {exc}") from exc


def regenerate(design: FilterPhysicalDesign, parameter_updates: dict) -> FilterPhysicalDesign:
    """Rebuild the same topology, rejecting unknown/out-of-bounds edits.

    The source requirement/seed is retained as a versioned annotation because
    physical/1 has no structured provenance slot. Requested edits snap to the
    documented 1 nm grid (widths 2 nm); geometric constraint failures reject.
    Material, ports and net identities are preserved; no synthesis is rerun.
    corner_style/orientation may be supplied in the update mapping; they are
    categorical metadata options, not numeric physical parameters. Changing
    corner style preserves l_res's effective path, changing the drawn arm
    lengths. Gaps/taps are retained, not silently resynthesized. Legacy scenes
    without options preserve their original metadata and mitred/uniform style.
    """
    if not isinstance(design, FilterPhysicalDesign) or not isinstance(parameter_updates, Mapping):
        raise ContractError("regenerate requires a physical design and parameter mapping")
    option_updates = {k: v for k, v in parameter_updates.items() if k in _OPTION_DEFAULTS}
    updates = {k: v for k, v in parameter_updates.items() if k not in _OPTION_DEFAULTS}
    if option_updates and design.topology != "hairpin_bandpass":
        raise ContractError("corner_style and orientation options apply only to hairpin_bandpass")
    unknown = set(updates) - set(design.parameters)
    if unknown:
        raise ContractError(f"unknown layout parameters: {', '.join(sorted(unknown))}")
    meta = _metadata(design)
    old_options = meta.get("options")
    opts = _layout_options(design.topology, old_options)
    options = _layout_options(design.topology, {**opts, **option_updates}) if option_updates else old_options
    synthesis = SynthesisResult.from_dict(meta["synthesis"])
    raw = meta["requirement"]
    # Match L1's meaningful Butterworth zero-ripple convention without
    # mutating the retained requirement or the shared contract validator.
    if synthesis.prototype == "butterworth" and raw.get("ripple_db", .1) == 0:
        requirement = replace(FilterRequirement.from_dict({**raw, "ripple_db": .1}), ripple_db=0.)
    else:
        requirement = FilterRequirement.from_dict(raw)
    if synthesis.topology != design.topology:
        raise ContractError("stored topology differs from physical design")
    baseline = _build(requirement, synthesis, design.parameters, design.parameter_bounds, old_options)
    extra_annotations = tuple(a for a in design.annotations if a not in baseline.annotations)
    if any(a.startswith(META_PREFIX) for a in extra_annotations):
        raise ContractError("unexpected regeneration metadata")
    built = _build(requirement, synthesis, {**design.parameters, **updates}, design.parameter_bounds, options)
    # physical/1 supports PEC even though Substrate/1 still requires sigma>0.
    return replace(built, conductivity_s_per_m=design.conductivity_s_per_m,
                   copper_thickness_m=design.copper_thickness_m, stackup=design.stackup,
                   manufacturing=design.manufacturing, substrate_id=design.substrate_id,
                   annotations=(*built.annotations, *extra_annotations), vias=design.vias).finalize()
