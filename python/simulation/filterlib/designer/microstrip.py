"""Bounded quasi-TEM microstrip models, SI units and amplitude loss in Np/m.

Static fields reuse ``realization.microstrip_analysis``: Hammerstad/Jensen,
IEEE MTT-S Digest (1980), including their normalized finite-thickness width
correction. Isolated-line dispersion uses Kirschning/Jansen, Electronics
Letters 18 (1982), 272--273 (effective permittivity), and Jansen/Kirschning,
AEU 37 (1983), 108--112 (power-current characteristic impedance). Equations
and frequency normalization follow Qucs technical manual node75, 11.26--50;
the physical width, rather than thickness-expanded width, enters dispersion.

Admission deliberately intersects the impedance and permittivity fit domains:
0.1 <= w/h <= 10, 1 <= eps_r <= 18, f*h/c <= 0.1, t/h <= 0.1 and w > 2*t.
This does not qualify radiation, substrate modes, bends, launches, or material
dispersion. The substrate's eps_r and tan_delta are held frequency invariant.
Coupled lines reuse a separately bounded *quasi-static* modal model.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from ..planar_coupled import coupled_line_modal, open_end_extension
from ..realization import microstrip_analysis
from .contracts import ContractError, Substrate

C0 = 299792458.0
MU0 = 4e-7 * math.pi
ETA0 = 376.730313668


def _real(name: str, value: Any, *, zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ContractError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ContractError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result) or (result < 0 if zero else result <= 0):
        raise ContractError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return result


def _substrate(substrate: Substrate) -> Substrate:
    if not isinstance(substrate, Substrate):
        raise ContractError("substrate must be a contracts.Substrate")
    substrate.validate()
    for name in ("eps_r", "height_m", "conductivity_s_per_m"):
        _real(name, getattr(substrate, name))
    for name in ("tan_delta", "copper_thickness_m", "roughness_rms_m"):
        _real(name, getattr(substrate, name), zero=True)
    if not 1 <= substrate.eps_r <= 18:
        raise ContractError("microstrip model requires 1 <= eps_r <= 18")
    if substrate.copper_thickness_m / substrate.height_m > .1:
        raise ContractError("microstrip model requires copper thickness/h <= 0.1")
    return substrate


def _width(width_m: float, substrate: Substrate) -> float:
    width = _real("width_m", width_m)
    if not .1 - 1e-12 <= width / substrate.height_m <= 10 + 1e-12:
        raise ContractError("microstrip model requires 0.1 <= width/h <= 10")
    if width <= 2 * substrate.copper_thickness_m:
        raise ContractError("microstrip model requires width > 2*copper thickness")
    return width


def _frequencies(f_hz: Any, substrate: Substrate, *, dc: bool = True) -> np.ndarray:
    try:
        raw = np.asarray(f_hz)
        if np.iscomplexobj(raw) or raw.dtype.kind == "b":
            raise ContractError("f_hz must be real frequencies")
        f = np.asarray(f_hz, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ContractError("f_hz must be real frequencies") from exc
    if f.ndim > 1 or f.size == 0 or not np.all(np.isfinite(f)) or np.any(f < 0 if dc else f <= 0):
        raise ContractError(f"f_hz must be finite {'nonnegative' if dc else 'positive'} scalar or 1D frequencies")
    if np.any(f * substrate.height_m / C0 > .1):
        raise ContractError("isolated-line dispersion requires f*h/c <= 0.1")
    return f


def _static(width: float, substrate: Substrate) -> tuple[float, float]:
    values = microstrip_analysis(width * 1e3, substrate.eps_r,
                                 substrate.height_m * 1e3,
                                 substrate.copper_thickness_m * 1e6)
    z, e = float(values["z0"]), float(values["eeff"])
    if not math.isfinite(z) or not math.isfinite(e) or z <= 0 or not 1 <= e <= substrate.eps_r:
        raise ContractError("static microstrip fit returned nonphysical Z0 or effective permittivity")
    return z, e


def _dispersion(u: float, er: float, e0: float, z0: float,
                fn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # fn is GHz*mm = f_Hz*h_m*1e-6, not GHz*cm from the original paper.
    if er == 1:
        return np.full(fn.shape, z0), np.ones(fn.shape)
    p1 = .27488 + (.6315 + .525 / (1 + .0157 * fn)**20) * u - .065683 * np.exp(-8.7513 * u)
    p2 = .33622 * (1 - np.exp(-.03442 * er))
    p3 = .0363 * np.exp(-4.6 * u) * (1 - np.exp(-(fn / 38.7)**4.97))
    p4 = 1 + 2.751 * (1 - np.exp(-(er / 15.916)**8))
    pf = p1 * p2 * ((.1844 + p3 * p4) * fn)**1.5763
    eeff = er - (er - e0) / (1 + pf)
    r1, r2 = min(.03891 * er**1.4, 20.), min(.2671 * u**7, 20.)
    r3 = 4.766 * np.exp(-3.228 * u**.641)
    r4, r5, r6 = .016 + (.0514 * er)**4.524, (fn / 28.843)**12, min(22.2 * u**1.92, 20.)
    r7 = 1.206 - .3144 * np.exp(-r1) * (1 - np.exp(-r2))
    r8 = 1 + 1.275 * (1 - np.exp(-.004625 * r3 * er**1.674 * (fn / 18.365)**2.745))
    r9 = 5.086 * r4 * r5 / (.3838 + .386 * r4) * np.exp(-r6) / (1 + 1.2992 * r5) * (er - 1)**6 / (1 + 10 * (er - 1)**6)
    r10 = .00044 * er**2.136 + .0184
    r11 = (fn / 19.47)**6 / (1 + .0962 * (fn / 19.47)**6)
    r12 = 1 / (1 + .00245 * u**2)
    r13, r14 = .9408 * eeff**r8 - .9603, (.9408 - r9) * e0**r8 - .9603
    r15 = .707 * r10 * (fn / 12.3)**1.097
    r16 = 1 + .0503 * er**2 * r11 * (1 - np.exp(-(u / 15)**6))
    r17 = r7 * (1 - 1.1241 * r12 / r16 * np.exp(-.026 * fn**1.15656 - r15))
    ratio = r13 / r14
    if not np.all(np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ContractError("Kirschning-Jansen impedance correction is inadmissible for these inputs")
    return z0 * ratio**r17, eeff


def _scalar_or_array(values: np.ndarray) -> float | np.ndarray:
    return float(values) if values.ndim == 0 else values


def microstrip_z0_eeff(width_m: float, substrate: Substrate,
                       f_hz: Any) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return isolated-line real Z0 (ohms), effective epsilon; scalar or 1D.

    H-J static fields and finite thickness plus K-J 1982/1983 dispersion;
    domains and the physical-width convention are stated in the module docs.
    DC requests return the static fit exactly, not a conductor-loss model.
    """
    sub = _substrate(substrate)
    width = _width(width_m, sub)
    f = _frequencies(f_hz, sub)
    z_static, e_static = _static(width, sub)
    z, e = _dispersion(width / sub.height_m, sub.eps_r, e_static, z_static,
                       f * sub.height_m * 1e-6)
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(e)) or np.any(z <= 0) or np.any(e < 1) or np.any(e > sub.eps_r):
        raise ContractError("microstrip model returned nonphysical Z0 or effective permittivity")
    return _scalar_or_array(z), _scalar_or_array(e)


def width_for_z0(z0_ohm: float, substrate: Substrate, f_hz: float) -> float:
    """Bracketed Brent inversion over 0.1 <= w/h <= 10 and w > 2*t.

    Scalar nonnegative frequency and the same fit domain as microstrip_z0_eeff.
    Targets outside this bracket reject; no clipped width is returned.
    """
    target, sub = _real("z0_ohm", z0_ohm), _substrate(substrate)
    frequency = _real("f_hz", f_hz, zero=True)
    _frequencies(frequency, sub)
    lo = max(.1 * sub.height_m, math.nextafter(2 * sub.copper_thickness_m, math.inf))
    hi = 10 * sub.height_m

    def residual(width: float) -> float:
        return float(microstrip_z0_eeff(width, sub, frequency)[0]) - target

    zlo, zhi = residual(lo), residual(hi)
    if zlo == 0:
        return lo
    if zhi == 0:
        return hi
    if zlo * zhi > 0:
        raise ContractError(f"z0_ohm outside admissible width bracket: {zhi + target:.6g}..{zlo + target:.6g} ohm")
    return float(brentq(residual, lo, hi, xtol=sub.height_m * 1e-12, rtol=1e-12))


def coupled_even_odd(width_m: float, gap_m: float, substrate: Substrate,
                     f_hz: Any) -> dict[str, Any]:
    """K-J quasi-static even/odd impedances and epsilons; no modal dispersion.

    Reuses planar_coupled.coupled_line_modal (Qucs node77 11.91--129).
    Requires 1 < eps_r <= 18, 0.1 <= w/h,gap/h <= 10, f_GHz*h_mm <= 20,
    t/h <= 0.1, w > 2*t. As in the upstream model, the Jansen modal
    thickness correction applies only for gap > 20*t; narrower gaps use the
    zero-thickness fit. ``thickness_correction_applied`` reports which case
    was used so callers can carry the approximation into their warnings.
    """
    sub = _substrate(substrate)
    width, gap = _width(width_m, sub), _real("gap_m", gap_m)
    f = _frequencies(f_hz, sub, dc=False)
    try:
        modal = coupled_line_modal(width, gap, np.atleast_1d(f), h_m=sub.height_m,
                                   er=sub.eps_r, t_m=sub.copper_thickness_m)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    result = {out: modal[key] for out, key in (("z0e", "ze"), ("z0o", "zo"),
                                               ("eeff_e", "eps_even"), ("eeff_o", "eps_odd"))}
    if f.ndim == 0:
        result = {key: float(value[0]) for key, value in result.items()}
    result["thickness_correction_applied"] = bool(modal["thickness_correction_applied"])
    return result


def open_end_extension_m(width_m: float, substrate: Substrate) -> float:
    """Hammerstad open-end extension in metres, Qucs node78 eq. 11.191.

    Reuses planar_coupled.open_end_extension; zero-thickness fringing fit,
    deliberately bounded to the module's 0.1 <= w/h <= 10 substrate domain.
    It is not a junction/bend correction or a frequency-dispersive end model.
    """
    sub = _substrate(substrate)
    width = _width(width_m, sub)
    return open_end_extension(width, sub.height_m, sub.eps_r)


def line_attenuation(width_m: float, substrate: Substrate,
                     f_hz: Any) -> dict[str, float | np.ndarray]:
    """Return conductor/dielectric amplitude attenuation, Np/m.

    Hammerstad-Jensen/Wheeler skin model with current factor Ki and
    Kr=1+(2/pi)*atan(1.4*(roughness_rms/skin_depth)^2); dielectric filling
    factor follows Qucs node75 11.79--83. Fields use the quasi-static Z0 and
    epsilon (Qucs convention), while Rs, skin depth and losses vary with f.
    Requires positive f, t > 3 skin depths, tan_delta <= 0.1 and RMS <= t.
    Thin-metal/DC/PEC loss is rejected rather than silently set to zero.
    Radiation, dielectric material dispersion and thermal changes are omitted.
    """
    sub = _substrate(substrate)
    width = _width(width_m, sub)
    f = _frequencies(f_hz, sub, dc=False)
    if sub.tan_delta > .1:
        raise ContractError("small-loss attenuation model requires tan_delta <= 0.1")
    if sub.roughness_rms_m > sub.copper_thickness_m:
        raise ContractError("roughness RMS must not exceed copper thickness")
    skin = np.sqrt(1 / (math.pi * f * MU0 * sub.conductivity_s_per_m))
    if np.any(sub.copper_thickness_m <= 3 * skin):
        raise ContractError("conductor attenuation requires copper thickness > three skin depths at every frequency")
    z, ee = _static(width, sub)
    rs = np.sqrt(math.pi * f * MU0 / sub.conductivity_s_per_m)
    ki = math.exp(-1.2 * (z / ETA0)**.7)
    kr = 1 + 2 / math.pi * np.arctan(1.4 * (sub.roughness_rms_m / skin)**2)
    ac = rs / (z * width) * ki * kr
    if sub.eps_r == 1:
        if sub.tan_delta:
            raise ContractError("dielectric attenuation at eps_r=1 requires zero tan_delta")
        ad = np.zeros(f.shape)
    else:
        ad = math.pi * f / C0 * sub.eps_r / (sub.eps_r - 1) * (ee - 1) / math.sqrt(ee) * sub.tan_delta
    return {"alpha_c": _scalar_or_array(ac), "alpha_d": _scalar_or_array(ad)}
