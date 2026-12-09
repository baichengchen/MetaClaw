"""Quasi-static grounded coplanar waveguide analysis and bounded synthesis.

Equations: Wadell (1991), p.79, as displayed by Chemandy's grounded CPW
calculator. No conductor-thickness, via, dispersion, or loss model is implied.
"""
from __future__ import annotations

import math
import re
from typing import Any

SOURCE_URL = "https://chemandy.com/calculators/coplanar-waveguide-with-ground-calculator.htm"
_LIMITS = (1e-6, 1000.0)  # millimetres; also bounds inverse synthesis


def _positive(name: str, value: Any, low: float, high: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be finite and between {low:g} and {high:g}")
    return number


def _agm(a: float, b: float) -> float:
    for _ in range(64):
        a, b = (a + b) / 2, math.sqrt(a * b)
        if abs(a - b) <= 2e-15 * a:
            return a
    raise ValueError("Elliptic integral did not converge")


def _log_sinh(x: float) -> float:
    return x + math.log(-math.expm1(-2*x)) - math.log(2)


def _log_cosh(x: float) -> float:
    return x + math.log1p(math.exp(-2*x)) - math.log(2)


def _elliptic_ratio(k: float, log_complement: float) -> float:
    # K(k)/K(k'). Keep the complement in log space for thin substrates,
    # where direct 1-tanh(x)^2 rounds to zero although the result is finite.
    if log_complement < -350:
        return (math.log(4) - log_complement) / (math.pi / 2)
    kp = math.exp(log_complement)
    return _agm(1, k) / _agm(1, kp)


def grounded_coplanar_waveguide(width_mm: float, gap_mm: float,
                               height_mm: float, eps_r: float) -> dict[str, Any]:
    """Analyze a zero-thickness strip, two equal gaps, and a bottom ground."""
    w = _positive("width_mm", width_mm, *_LIMITS)
    s = _positive("gap_mm", gap_mm, *_LIMITS)
    h = _positive("height_mm", height_mm, *_LIMITS)
    er = _positive("eps_r", eps_r, 1, 1000)
    b = w + 2*s
    k = w / b
    # Algebraic complementary modulus avoids subtracting two nearly equal squares.
    log_kp = .5 * (math.log(2*s) + math.log(2*w+2*s)) - math.log(b)
    a1, b1 = math.pi*w/(4*h), math.pi*b/(4*h)
    k1 = math.tanh(a1) / math.tanh(b1)
    log_k1p = .5*(_log_sinh(math.pi*s/(2*h)) + _log_sinh(a1+b1)
                    - 2*_log_cosh(a1) - 2*_log_sinh(b1))
    r0 = _elliptic_ratio(k, log_kp)
    r1 = _elliptic_ratio(k1, min(0.0, log_k1p))
    effective = (r0 + er*r1)/(r0+r1)
    z0 = 60*math.pi/(math.sqrt(effective)*(r0+r1))
    if not math.isfinite(z0) or z0 <= 0 or not 1 <= effective <= er:
        raise ValueError("Geometry is outside the numerically supported model range")
    return {
        "calculator": "grounded_coplanar_waveguide", "status": "calculated",
        "Z0_ohm": z0, "eps_eff": effective,
        "inputs": {"width_mm": w, "gap_mm": s, "height_mm": h, "eps_r": er},
        "model": "quasi-static grounded coplanar waveguide; zero conductor thickness",
        "source": SOURCE_URL,
        "limitations": ["Infinite side grounds and continuous bottom ground are assumed.",
                        "No conductor thickness, via placement, material loss, or frequency dispersion correction.",
                        "Check the manufactured stackup and discontinuities with a field solver."],
    }


def synthesize_grounded_coplanar_waveguide(target_ohm: float, height_mm: float,
                                         eps_r: float, solve_for: str = "width",
                                         width_mm: float | None = None,
                                         gap_mm: float | None = None,
                                         minimum_mm: float = .001,
                                         maximum_mm: float = 100.0) -> dict[str, Any]:
    """Bisection for width at fixed gap or gap at fixed width; never clips targets."""
    target = _positive("target_ohm", target_ohm, .001, 10000)
    lo = _positive("minimum_mm", minimum_mm, *_LIMITS)
    hi = _positive("maximum_mm", maximum_mm, *_LIMITS)
    if lo >= hi:
        raise ValueError("minimum_mm must be smaller than maximum_mm")
    if solve_for not in {"width", "gap"}:
        raise ValueError("solve_for must be width or gap")

    def evaluate(value: float) -> dict[str, Any]:
        return grounded_coplanar_waveguide(value if solve_for == "width" else width_mm,
                                          value if solve_for == "gap" else gap_mm,
                                          height_mm, eps_r)

    lower, upper = evaluate(lo), evaluate(hi)
    zlo, zhi = lower["Z0_ohm"], upper["Z0_ohm"]
    if not min(zlo,zhi) <= target <= max(zlo,zhi):
        raise ValueError(f"Target {target:g} ohm is not reachable in the {lo:g}–{hi:g} mm "
                         f"{solve_for} range; attainable endpoints are {zlo:.6g} and {zhi:.6g} ohm")
    answer = lower
    for iteration in range(1,81):
        mid = (lo+hi)/2
        answer = evaluate(mid)
        zm = answer["Z0_ohm"]
        if abs(zm-target) <= 1e-10*max(1,target):
            break
        if (zm < target) == (zhi > zlo):
            lo = mid
        else:
            hi = mid
    answer["synthesis"] = {"solve_for": solve_for, "target_ohm": target,
                           "residual_ohm": answer["Z0_ohm"]-target,
                           "iterations": iteration, "bounds_mm": [minimum_mm, maximum_mm]}
    return answer


_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)"


def parse_grounded_cpw_query(query: str) -> dict[str, Any] | None:
    """Small explicit grammar: unknown/missing dimensions never become defaults."""
    q = query.lower().replace("ε", "eps").replace("ω", "ohm")
    if not re.search(r"\bgcpw\b|\bcpwg\b|coplanar|\bcpw\b", q):
        return None
    values: dict[str, float] = {}
    aliases = {"width_mm": r"width|trace|strip|w", "gap_mm": r"gap|spacing|s",
               "height_mm": r"height|thickness|substrate|h"}
    for key, alias in aliases.items():
        found = re.search(r"\b(?:"+alias+r")\s*[=:]?\s*"+_NUMBER+r"\s*(mm|mil|um|µm|m)\b", q)
        if found:
            scale = {"mm":1,"mil":.0254,"um":.001,"µm":.001,"m":1000}[found[2]]
            values[key] = float(found[1])*scale
    er = re.search(r"\b(?:er|epsr|eps_r|epsilon_r|permittivity)\s*[=:]?\s*"+_NUMBER, q)
    if er:
        values["eps_r"] = float(er[1])
    target = re.search(_NUMBER+r"\s*(?:ohms?|Ω)\b", q)
    solve = re.search(r"(?:solve|synthesize|find)\s+(?:for\s+)?(width|gap)", q)
    needed = ["height_mm", "eps_r", "gap_mm" if solve and solve[1] == "width" else "width_mm"]
    if not solve:
        needed.append("gap_mm")
    missing = [key for key in needed if key not in values]
    if solve and not target:
        missing.append("target_ohm")
    if missing:
        return {"calculator":"grounded_coplanar_waveguide", "status":"needs_input",
                "message":"Please provide " + ", ".join(missing) + ". Dimensions need explicit units.",
                "missing_inputs":missing,"provided_inputs":values,
                "example":"GCPW width=1.5mm gap=0.3mm height=1.6mm er=4.4"}
    if solve:
        return synthesize_grounded_coplanar_waveguide(float(target[1]), solve_for=solve[1], **values)
    return grounded_coplanar_waveguide(**values)
