"""Nodal-admittance multiport microstrip network engine for branched filters.

Every element is converted to a terminal admittance stamp computed from its
drawn physical dimensions and the substrate; the stamps are added into one
nodal admittance matrix over named nodes, two ports are terminated in the
reference impedance, and the terminated system is solved for all node
voltages.  S-parameters, node voltages and every element's terminal currents
therefore come from one Kirchhoff solution, which is what makes the exact
branch-current decomposition in :meth:`NodalNetwork.cut_contributions`
possible.

Element models (all quasi-static, vectorized over frequency and an optional
leading population axis):

* microstrip line: Hammerstad-Jensen impedance / effective permittivity and
  the mode attenuation used by :mod:`filterlib.planar_coupled` (dielectric
  plus smooth-copper conductor loss), as a lossy telegrapher two-port;
* coupled microstrip four-port: Kirschning-Jansen even/odd impedances and
  permittivities (same equations as ``planar_coupled.coupled_line_modal``)
  with separate even/odd propagation, transformed to physical terminals;
* open end: Hammerstad open-end extension as a short lossy open stub;
* reduced coupled section: the four-port with its two physically open ends
  closed by the open-end stubs, eliminated in closed form (the circuit used
  by ``planar_coupled.coupled_section_s``);
* chains: cascaded ABCD blocks between two kept nodes.

The scalar formulas are the ones validated for ``planar_coupled``; this module
re-expresses them for arrays and the test suite asserts bit-level agreement.
Frequency dispersion, junction/bend/step discontinuities, radiation, surface
roughness and unmodelled parasitic coupling are not represented.  This is a
component-level circuit model, not a full-wave solver.

The dense solve uses a batched partial-pivoting LU written in NumPy instead of
``numpy.linalg.solve``: for thousands of small systems the per-call threading
overhead of the bundled multithreaded BLAS made LAPACK roughly fifty times
slower on the development machine, while this loop has no global side effects.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from . import planar_coupled as _pc

C0 = _pc.C0
ETA0 = _pc.ETA0
MU0 = _pc.MU0
ENGINE_VERSION = "branched-network-1"

__all__ = [
    "ENGINE_VERSION",
    "NetworkModelError",
    "Substrate",
    "NodalNetwork",
    "NetworkSolution",
    "microstrip_static",
    "microstrip_width_for_impedance",
    "microstrip_attenuation",
    "coupled_microstrip_modal",
    "open_end_extension_m",
    "line_abcd",
    "line_y",
    "coupled_lines_y4",
    "coupled_section_y2",
    "open_end_admittance",
    "abcd_to_y",
    "y_to_abcd",
    "cascade_abcd",
    "y_to_s",
    "abcd_to_s",
    "solve_batched",
]


class NetworkModelError(ValueError):
    """Raised for inputs outside the admitted component-model domain."""


def _finite(name: str, value: Any, *, positive: bool = True, zero_ok: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise NetworkModelError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NetworkModelError(f"{name} must be a finite real number") from exc
    if not math.isfinite(number):
        raise NetworkModelError(f"{name} must be a finite real number")
    if positive and (number < 0 if zero_ok else number <= 0):
        raise NetworkModelError(f"{name} must be {'nonnegative' if zero_ok else 'positive'}")
    return number


@dataclass(frozen=True)
class Substrate:
    """Nominal single-layer microstrip stackup (SI conversions provided)."""

    er: float
    h_mm: float
    tan_d: float
    t_um: float
    sigma_s_per_m: float = 5.8e7

    def __post_init__(self) -> None:
        er = _finite("er", self.er)
        h = _finite("h_mm", self.h_mm)
        tand = _finite("tan_d", self.tan_d, zero_ok=True)
        t = _finite("t_um", self.t_um, zero_ok=True)
        sigma = _finite("sigma_s_per_m", self.sigma_s_per_m)
        if not 1.0 < er <= 18.0:
            raise NetworkModelError("substrate er must satisfy 1 < er <= 18")
        if tand > 0.2:
            raise NetworkModelError("substrate tan_d must not exceed 0.2")
        if t * 1e-3 / h > 0.1:
            raise NetworkModelError("copper thickness must not exceed h/10")
        if sigma < 1e5:
            raise NetworkModelError("conductivity must be at least 1e5 S/m")

    @property
    def h_m(self) -> float:
        return float(self.h_mm) * 1e-3

    @property
    def t_m(self) -> float:
        return float(self.t_um) * 1e-6

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Substrate":
        return cls(er=float(value["er"]), h_mm=float(value["h_mm"]),
                   tan_d=float(value["tan_d"]), t_um=float(value["t_um"]),
                   sigma_s_per_m=float(value.get("sigma_s_per_m", 5.8e7)))


# ---------------------------------------------------------------------------
# Quasi-static microstrip formulas (array versions of planar_coupled's)
# ---------------------------------------------------------------------------

def microstrip_static(width_m: Any, h_m: float, er: float) -> tuple[np.ndarray, np.ndarray]:
    """Hammerstad-Jensen zero-thickness impedance and effective permittivity.

    Identical equations to ``planar_coupled._single_static`` evaluated
    elementwise; returns ``(z0_ohm, eps_eff)`` arrays shaped like ``width_m``.
    """
    u = np.asarray(width_m, dtype=float) / h_m
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + .432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = .564 * ((er - .9) / (er + 3)) ** .053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    fu = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u) ** .7528)
    z_air = ETA0 / (2 * np.pi) * np.log(fu / u + np.sqrt(1 + (2 / u) ** 2))
    return z_air / np.sqrt(ee), ee


def microstrip_width_for_impedance(z_ohm: Any, h_m: float, er: float, *,
                                   min_ratio: float = 0.05, max_ratio: float = 20.0) -> np.ndarray:
    """Invert :func:`microstrip_static` by bisection (impedance decreases with width)."""
    z = np.asarray(z_ohm, dtype=float)
    lo = np.full(z.shape, min_ratio * h_m)
    hi = np.full(z.shape, max_ratio * h_m)
    z_lo, _ = microstrip_static(lo, h_m, er)
    z_hi, _ = microstrip_static(hi, h_m, er)
    if np.any(z > z_lo) or np.any(z < z_hi):
        raise NetworkModelError("requested line impedance is outside the admitted width range")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        zm, _ = microstrip_static(mid, h_m, er)
        wider = zm > z
        lo = np.where(wider, mid, lo)
        hi = np.where(wider, hi, mid)
    return 0.5 * (lo + hi)


def microstrip_attenuation(f_hz: Any, width_m: Any, er: float, eps_eff: Any, z_ohm: Any,
                           z_average_ohm: Any, tan_d: float, sigma_s_per_m: float,
                           include_conductor_loss: bool = True) -> np.ndarray:
    """Dielectric plus smooth-conductor attenuation (Np/m), planar_coupled form."""
    f = np.asarray(f_hz, dtype=float)
    ee = np.asarray(eps_eff, dtype=float)
    alpha = np.pi * f / C0 * er / np.sqrt(ee) * (ee - 1) / (er - 1) * tan_d
    if include_conductor_loss:
        rs = np.sqrt(np.pi * f * MU0 / sigma_s_per_m)
        ki = np.exp(-1.2 * (np.asarray(z_average_ohm, dtype=float) / ETA0) ** .7)
        alpha = alpha + rs * ki / (np.asarray(z_ohm, dtype=float) * np.asarray(width_m, dtype=float))
    return alpha


def coupled_microstrip_modal(width_m: Any, gap_m: Any, h_m: float, er: float, t_m: float = 0.0, *,
                             thickness_model: str = "zero") -> dict[str, np.ndarray]:
    """Kirschning-Jansen even/odd modal impedances and permittivities (arrays).

    ``thickness_model="planar_coupled"`` reproduces
    ``planar_coupled.coupled_line_modal`` exactly, including its conservative
    rule of applying the Jansen thickness correction only where gap > 20 t.
    ``thickness_model="zero"`` evaluates the zero-thickness equations for every
    gap, which keeps the modal values continuous in the gap (the conditional
    correction jumps at gap = 20 t); copper thickness then enters only through
    the loss admission checks.

    ``h_m`` and ``er`` may also be arrays that broadcast against the widths
    (for example one substrate tolerance corner per population member); a
    scalar height is evaluated exactly as before.
    """
    if thickness_model not in {"zero", "planar_coupled"}:
        raise NetworkModelError("thickness_model must be 'zero' or 'planar_coupled'")
    w, gap = np.broadcast_arrays(np.asarray(width_m, dtype=float), np.asarray(gap_m, dtype=float))
    h = float(h_m) if np.ndim(h_m) == 0 else np.asarray(h_m, dtype=float)
    t = float(t_m) if thickness_model == "planar_coupled" else 0.0
    u, g = w / h, gap / h
    ue = u.copy()
    uo = u.copy()
    if t > 0:
        thick = gap > 20 * t
        branch = (u >= 1 / (2 * np.pi)) & (1 / (2 * np.pi) > 2 * t / h)
        with np.errstate(divide="ignore", invalid="ignore"):
            dw = np.where(branch, t * (1 + np.log(2 * h / t)) / np.pi,
                          t * (1 + np.log(4 * np.pi * w / t)) / np.pi)
            dt = 2 * t * h / (gap * er)
            we = w + dw * (1 - .5 * np.exp(-.69 * dw / dt))
        ue = np.where(thick, we / h, u)
        uo = np.where(thick, (we + dt) / h, u)
    v = ue * (20 + g * g) / (10 + g * g) + g * np.exp(-g)
    _, ee = microstrip_static(v * h, h, er)
    _, e_single = microstrip_static(uo * h, h, er)
    d = .593 + .694 * np.exp(-.562 * uo)
    bo = .747 * er / (.15 + er)
    co = bo - (bo - .207) * np.exp(-.414 * uo)
    ao = .7287 * (e_single - (er + 1) / 2) * (1 - np.exp(-.179 * uo))
    eo = ((er + 1) / 2 + ao - e_single) * np.exp(-co * g**d) + e_single
    z_air, _ = microstrip_static(w, h, 1.)
    z_single = z_air / np.sqrt(e_single)
    q1 = .8695 * ue**.194
    q2 = 1 + .7519 * g + .189 * g**2.31
    q3 = .1975 + (16.6 + (8.4 / g) ** 6) ** (-.387) + np.log(g**10 / (1 + (g / 3.4) ** 10)) / 241
    q4 = 2 * q1 / q2 / (np.exp(-g) * ue**q3 + (2 - np.exp(-g)) * ue ** (-q3))
    q5 = 1.794 + 1.14 * np.log(1 + .638 / (g + .517 * g**2.43))
    q6 = .2305 + np.log(g**10 / (1 + (g / 5.8) ** 10)) / 281.3 + np.log(1 + .598 * g**1.154) / 5.1
    q7 = (10 + 190 * g * g) / (1 + 82.3 * g**3)
    q8 = np.exp(-6.5 - .95 * np.log(g) - (g / .15) ** 5)
    q9 = np.log(q7) * (q8 + 1 / 16.5)
    q10 = (q2 * q4 - q5 * np.exp(np.log(uo) * q6 * uo ** (-q9))) / q2
    ze = np.sqrt(e_single / ee) * z_single / (1 - z_single * np.sqrt(e_single) * q4 / ETA0)
    zo = np.sqrt(e_single / eo) * z_single / (1 - z_single * np.sqrt(e_single) * q10 / ETA0)
    return dict(ze=ze, zo=zo, eps_even=ee, eps_odd=eo)


def open_end_extension_m(width_m: Any, h_m: float, er: float) -> np.ndarray:
    """Hammerstad open-end extension in metres (``planar_coupled.open_end_extension``)."""
    u = np.asarray(width_m, dtype=float) / h_m
    return .102 * h_m * (u + .106) / (u + .264) * (1.166 + (er + 1) / er * (.9 + np.log(u + 2.475)))


# ---------------------------------------------------------------------------
# Domain checks
# ---------------------------------------------------------------------------

def _check_line_domain(width_m: np.ndarray, sub: Substrate, f: np.ndarray, conductor: bool) -> None:
    ratio = np.asarray(width_m, dtype=float) / sub.h_m
    if not np.all(np.isfinite(ratio)) or np.any(ratio < 0.1 - 1e-12) or np.any(ratio > 10 + 1e-12):
        raise NetworkModelError("microstrip model requires 0.1 <= width/h <= 10")
    if conductor:
        if sub.t_m <= 0:
            raise NetworkModelError("positive copper thickness is required for conductor loss")
        if np.any(np.asarray(width_m) <= 2 * sub.t_m):
            raise NetworkModelError("microstrip model requires width > 2 t")
        skin = 1 / np.sqrt(np.pi * float(np.min(f)) * MU0 * sub.sigma_s_per_m)
        if sub.t_m <= 3 * skin:
            raise NetworkModelError("conductor attenuation requires thickness greater than three skin depths")


def _check_gap_domain(gap_m: np.ndarray, sub: Substrate, f: np.ndarray) -> None:
    ratio = np.asarray(gap_m, dtype=float) / sub.h_m
    if not np.all(np.isfinite(ratio)) or np.any(ratio < 0.1 - 1e-12) or np.any(ratio > 10 + 1e-12):
        raise NetworkModelError("coupled-line model requires 0.1 <= gap/h <= 10")
    if float(np.max(f)) * sub.h_mm * 1e-9 > 20:
        raise NetworkModelError("frequency_GHz * height_mm must not exceed 20")


def _check_length(length_m: np.ndarray, *, zero_ok: bool = False) -> None:
    arr = np.asarray(length_m, dtype=float)
    if not np.all(np.isfinite(arr)) or (np.any(arr < 0) if zero_ok else np.any(arr <= 0)):
        raise NetworkModelError("element lengths must be finite and positive")


# ---------------------------------------------------------------------------
# Element stamps (arrays shaped batch + (F, k, k))
# ---------------------------------------------------------------------------

def _sin_cos(phase: np.ndarray, attenuation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sin and cos of theta = phase - j*attenuation from real trigonometric parts.

    Exact identities; evaluating real sin/cos and sinh/cosh is several times
    faster than NumPy's complex sin/cos for the large population arrays.
    """
    phase, attenuation = np.broadcast_arrays(phase, attenuation)
    sa, ca = np.sin(phase), np.cos(phase)
    cb, sb = np.cosh(attenuation), np.sinh(attenuation)
    sin = np.empty(phase.shape, dtype=complex)
    cos = np.empty(phase.shape, dtype=complex)
    sin.real = sa * cb
    sin.imag = -ca * sb
    cos.real = ca * cb
    cos.imag = sa * sb
    return sin, cos


def _line_terms(f: np.ndarray, width_m: np.ndarray, length_m: np.ndarray, sub: Substrate, *,
                dielectric_loss: bool = True, conductor_loss: bool = True
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(width_m, dtype=float)[..., None]
    length = np.asarray(length_m, dtype=float)[..., None]
    z, ee = microstrip_static(w, sub.h_m, sub.er)
    tand = sub.tan_d if dielectric_loss else 0.0
    alpha = microstrip_attenuation(f, w, sub.er, ee, z, z, tand, sub.sigma_s_per_m, conductor_loss)
    beta = 2 * np.pi * f / C0 * np.sqrt(ee)
    sin, cos = _sin_cos(beta * length, alpha * length)
    return np.broadcast_to(z, sin.shape), sin, cos


def line_abcd(f_hz: Any, width_m: Any, length_m: Any, sub: Substrate, *,
              dielectric_loss: bool = True, conductor_loss: bool = True) -> np.ndarray:
    """Lossy microstrip line ABCD, shape batch + (F, 2, 2)."""
    f = np.asarray(f_hz, dtype=float)
    z, sin, cos = _line_terms(f, width_m, length_m, sub, dielectric_loss=dielectric_loss,
                              conductor_loss=conductor_loss)
    out = np.empty(sin.shape + (2, 2), dtype=complex)
    out[..., 0, 0] = cos
    out[..., 0, 1] = 1j * z * sin
    out[..., 1, 0] = 1j * sin / z
    out[..., 1, 1] = cos
    return out


def line_y(f_hz: Any, width_m: Any, length_m: Any, sub: Substrate, *,
           dielectric_loss: bool = True, conductor_loss: bool = True) -> np.ndarray:
    """Lossy microstrip line admittance matrix (currents into both terminals)."""
    f = np.asarray(f_hz, dtype=float)
    z, sin, cos = _line_terms(f, width_m, length_m, sub, dielectric_loss=dielectric_loss,
                              conductor_loss=conductor_loss)
    trans = 1j / (z * sin)
    out = np.empty(sin.shape + (2, 2), dtype=complex)
    out[..., 0, 0] = out[..., 1, 1] = -cos * trans
    out[..., 0, 1] = out[..., 1, 0] = trans
    return out


def _coupled_modal_blocks(f: np.ndarray, width_m: Any, gap_m: Any, length_m: Any, sub: Substrate, *,
                          thickness_model: str, dielectric_loss: bool, conductor_loss: bool
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(width_m, dtype=float)[..., None]
    gap = np.asarray(gap_m, dtype=float)[..., None]
    length = np.asarray(length_m, dtype=float)[..., None]
    modal = coupled_microstrip_modal(w, gap, sub.h_m, sub.er, sub.t_m, thickness_model=thickness_model)
    ze, zo, ee, eo = modal["ze"], modal["zo"], modal["eps_even"], modal["eps_odd"]
    if not (np.all(np.isfinite(ze)) and np.all(np.isfinite(zo)) and np.all(ze > zo) and np.all(zo > 0)
            and np.all(ee > 1) and np.all(eo > 1) and np.all(ee < sub.er) and np.all(eo < sub.er)):
        raise NetworkModelError("coupled-line model returned inadmissible modal values")
    z_avg = (ze + zo) / 2
    tand = sub.tan_d if dielectric_loss else 0.0
    ae = microstrip_attenuation(f, w, sub.er, ee, ze, z_avg, tand, sub.sigma_s_per_m, conductor_loss)
    ao = microstrip_attenuation(f, w, sub.er, eo, zo, z_avg, tand, sub.sigma_s_per_m, conductor_loss)
    sin_e, cos_e = _sin_cos(2 * np.pi * f / C0 * np.sqrt(ee) * length, ae * length)
    sin_o, cos_o = _sin_cos(2 * np.pi * f / C0 * np.sqrt(eo) * length, ao * length)
    yt_e = 1j / (ze * sin_e)
    yt_o = 1j / (zo * sin_o)
    return -cos_e * yt_e, yt_e, -cos_o * yt_o, yt_o


def coupled_lines_y4(f_hz: Any, width_m: Any, gap_m: Any, length_m: Any, sub: Substrate, *,
                     thickness_model: str = "zero", dielectric_loss: bool = True,
                     conductor_loss: bool = True) -> np.ndarray:
    """Symmetric coupled-line four-port Y, ports ordered 1,2 lower (left,right), 3,4 upper."""
    f = np.asarray(f_hz, dtype=float)
    yd_e, yt_e, yd_o, yt_o = _coupled_modal_blocks(
        f, width_m, gap_m, length_m, sub, thickness_model=thickness_model,
        dielectric_loss=dielectric_loss, conductor_loss=conductor_loss)
    s = (yd_e + yd_o) / 2
    p = (yt_e + yt_o) / 2
    q = (yd_e - yd_o) / 2
    r = (yt_e - yt_o) / 2
    out = np.empty(s.shape + (4, 4), dtype=complex)
    rows = ((s, p, q, r), (p, s, r, q), (q, r, s, p), (r, q, p, s))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            out[..., i, j] = value
    return out


def open_end_admittance(f_hz: Any, width_m: Any, sub: Substrate, *, dielectric_loss: bool = True,
                        conductor_loss: bool = True) -> np.ndarray:
    """Shunt admittance of the open-end fringing as a short open stub, batch + (F,)."""
    f = np.asarray(f_hz, dtype=float)
    w = np.asarray(width_m, dtype=float)[..., None]
    zs, ee = microstrip_static(w, sub.h_m, sub.er)
    tand = sub.tan_d if dielectric_loss else 0.0
    alpha = microstrip_attenuation(f, w, sub.er, ee, zs, zs, tand, sub.sigma_s_per_m, conductor_loss)
    extension = open_end_extension_m(w, sub.h_m, sub.er)
    x, y = np.broadcast_arrays(2 * alpha * extension, 2 * (2 * np.pi * f / C0 * np.sqrt(ee)) * extension)
    # tanh(a + jb) = (sinh 2a + j sin 2b) / (cosh 2a + cos 2b), evaluated with real functions.
    den = np.cosh(x) + np.cos(y)
    out = np.empty(x.shape, dtype=complex)
    out.real = np.sinh(x) / den
    out.imag = np.sin(y) / den
    return out / zs


def coupled_section_y2(f_hz: Any, width_m: Any, gap_m: Any, length_m: Any, sub: Substrate, *,
                       open_ends: bool = True, thickness_model: str = "zero",
                       dielectric_loss: bool = True, conductor_loss: bool = True) -> np.ndarray:
    """Two-port Y between diagonal terminals of a coupled section with open far ends.

    Terminals are the input of one strip and the opposite-end output of the
    other strip; the remaining two ends are open, optionally loaded by the
    open-end fringing stub.  The 2x2 open-terminal block is eliminated in its
    even/odd eigenbasis, which is exact because the symmetric section makes
    every block of the form [[a, b], [b, a]].
    """
    f = np.asarray(f_hz, dtype=float)
    yd_e, yt_e, yd_o, yt_o = _coupled_modal_blocks(
        f, width_m, gap_m, length_m, sub, thickness_model=thickness_model,
        dielectric_loss=dielectric_loss, conductor_loss=conductor_loss)
    s = (yd_e + yd_o) / 2
    p = (yt_e + yt_o) / 2
    q = (yd_e - yd_o) / 2
    r = (yt_e - yt_o) / 2
    if open_ends:
        yo = np.broadcast_to(open_end_admittance(f, width_m, sub, dielectric_loss=dielectric_loss,
                                                 conductor_loss=conductor_loss), s.shape)
    else:
        yo = 0.0
    lam_plus = (s + r) - (p + q) ** 2 / (s + yo + r)
    lam_minus = (s - r) - (p - q) ** 2 / (s + yo - r)
    out = np.empty(s.shape + (2, 2), dtype=complex)
    out[..., 0, 0] = out[..., 1, 1] = (lam_plus + lam_minus) / 2
    out[..., 0, 1] = out[..., 1, 0] = (lam_plus - lam_minus) / 2
    return out


# ---------------------------------------------------------------------------
# Two-port conversions
# ---------------------------------------------------------------------------

def y_to_abcd(y: np.ndarray) -> np.ndarray:
    y11, y12, y21, y22 = y[..., 0, 0], y[..., 0, 1], y[..., 1, 0], y[..., 1, 1]
    out = np.empty(y.shape, dtype=complex)
    out[..., 0, 0] = -y22 / y21
    out[..., 0, 1] = -1 / y21
    out[..., 1, 0] = -(y11 * y22 - y12 * y21) / y21
    out[..., 1, 1] = -y11 / y21
    return out


def abcd_to_y(m: np.ndarray) -> np.ndarray:
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    out = np.empty(m.shape, dtype=complex)
    out[..., 0, 0] = d / b
    out[..., 0, 1] = (b * c - a * d) / b
    out[..., 1, 0] = -1 / b
    out[..., 1, 1] = a / b
    return out


def cascade_abcd(blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Left-to-right product of 2x2 ABCD blocks with broadcasting."""
    if not blocks:
        raise NetworkModelError("a chain needs at least one block")
    out = np.asarray(blocks[0], dtype=complex)
    for block in blocks[1:]:
        b = np.asarray(block, dtype=complex)
        a00, a01, a10, a11 = out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1]
        b00, b01, b10, b11 = b[..., 0, 0], b[..., 0, 1], b[..., 1, 0], b[..., 1, 1]
        shape = np.broadcast_shapes(out.shape, b.shape)
        nxt = np.empty(shape, dtype=complex)
        nxt[..., 0, 0] = a00 * b00 + a01 * b10
        nxt[..., 0, 1] = a00 * b01 + a01 * b11
        nxt[..., 1, 0] = a10 * b00 + a11 * b10
        nxt[..., 1, 1] = a10 * b01 + a11 * b11
        out = nxt
    return out


def y_to_s(y: np.ndarray, z0_ohm: float) -> np.ndarray:
    n = y.shape[-1]
    eye = np.broadcast_to(np.eye(n), y.shape)
    zy = z0_ohm * y
    return np.swapaxes(solve_batched(np.swapaxes(eye + zy, -1, -2), np.swapaxes(eye - zy, -1, -2)), -1, -2)


def abcd_to_s(m: np.ndarray, z0_ohm: float) -> np.ndarray:
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    den = a + b / z0_ohm + c * z0_ohm + d
    out = np.empty(m.shape, dtype=complex)
    out[..., 0, 0] = (a + b / z0_ohm - c * z0_ohm - d) / den
    out[..., 0, 1] = 2 * (a * d - b * c) / den
    out[..., 1, 0] = 2 / den
    out[..., 1, 1] = (-a + b / z0_ohm - c * z0_ohm + d) / den
    return out


def solve_batched(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``a @ x = b`` for stacked matrices with partial pivoting.

    ``a`` has shape batch + (n, n) and ``b`` batch + (n, r).  Singular pivots
    produce non-finite results for that batch member instead of raising, so
    population searches can reject individual candidates.
    """
    a = np.array(a, dtype=complex, copy=True)
    b = np.array(b, dtype=complex, copy=True)
    if a.shape[-1] != a.shape[-2] or b.shape[-2] != a.shape[-1] or a.shape[:-2] != b.shape[:-2]:
        raise NetworkModelError("solve_batched requires matching square systems")
    batch = a.shape[:-2]
    n, r = a.shape[-1], b.shape[-1]
    a = a.reshape(-1, n, n)
    b = b.reshape(-1, n, r)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for k in range(n):
            col = a[:, k:, k]
            piv = k + np.argmax(np.abs(col.real) + np.abs(col.imag), axis=1)
            swap = np.nonzero(piv != k)[0]
            if swap.size:
                pk = piv[swap]
                tmp = a[swap, k].copy()
                a[swap, k] = a[swap, pk]
                a[swap, pk] = tmp
                tmp = b[swap, k].copy()
                b[swap, k] = b[swap, pk]
                b[swap, pk] = tmp
            if k + 1 < n:
                factor = a[:, k + 1:, k] / a[:, k, k][:, None]
                a[:, k + 1:, k + 1:] -= factor[:, :, None] * a[:, None, k, k + 1:]
                b[:, k + 1:] -= factor[:, :, None] * b[:, None, k]
        x = np.empty_like(b)
        for k in range(n - 1, -1, -1):
            acc = b[:, k]
            if k + 1 < n:
                acc = acc - np.matmul(a[:, None, k, k + 1:], x[:, k + 1:])[:, 0]
            x[:, k] = acc / a[:, k, k][:, None]
    return x.reshape(batch + (n, r))


# ---------------------------------------------------------------------------
# Nodal network
# ---------------------------------------------------------------------------

@dataclass
class _Element:
    name: str
    kind: str
    nodes: tuple[str, ...]
    y: np.ndarray            # batch + (F, k, k) or (F, k, k)
    meta: dict[str, Any]


@dataclass
class NetworkSolution:
    """Terminated Kirchhoff solution of a :class:`NodalNetwork`."""

    network: "NodalNetwork"
    frequencies_hz: np.ndarray
    s: np.ndarray            # batch + (F, 2, 2); columns not excited are NaN
    voltages: np.ndarray     # batch + (F, n, excitations); unit source voltage at the excited port
    excited_ports: tuple[int, ...]

    def _column(self, port_index: int) -> int:
        try:
            return self.excited_ports.index(port_index)
        except ValueError as exc:
            raise NetworkModelError(f"port {port_index + 1} was not excited in this solution") from exc

    def node_voltage(self, node: str, port_index: int = 0) -> np.ndarray:
        idx = self.network.node_index(node)
        return self.voltages[..., idx, self._column(port_index)]

    def element_terminal_currents(self, element: str, port_index: int = 0) -> np.ndarray:
        """Currents flowing into the element at each terminal, batch + (F, k)."""
        el = self.network.element(element)
        col = self._column(port_index)
        idx = [self.network.node_index(n) for n in el.nodes]
        v = self.voltages[..., idx, col]
        return np.einsum("...ij,...j->...i", el.y, v)

    def current_into_node(self, element: str, node: str, port_index: int = 0) -> np.ndarray:
        """Current delivered by ``element`` into ``node`` (minus its terminal current)."""
        el = self.network.element(element)
        if node not in el.nodes:
            return np.zeros(self.voltages.shape[:-2], dtype=complex)
        terminal = el.nodes.index(node)
        return -self.element_terminal_currents(element, port_index)[..., terminal]


class NodalNetwork:
    """Named-node admittance network with two resistive reference ports."""

    def __init__(self, frequencies_hz: Any, *, z0_ohm: float = 50.0, batch_size: int | None = None):
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        if f.ndim != 1 or f.size == 0 or not np.all(np.isfinite(f)) or np.any(f <= 0):
            raise NetworkModelError("frequencies must be a nonempty positive finite 1-D array")
        self.frequencies_hz = f
        self.z0_ohm = _finite("z0_ohm", z0_ohm)
        if batch_size is not None and (isinstance(batch_size, bool) or int(batch_size) < 1):
            raise NetworkModelError("batch_size must be a positive integer")
        self.batch_shape: tuple[int, ...] = () if batch_size is None else (int(batch_size),)
        self._nodes: dict[str, int] = {}
        self._elements: dict[str, _Element] = {}
        self._ports: tuple[str, str] | None = None

    # -- bookkeeping ------------------------------------------------------
    def node(self, name: str) -> int:
        if not isinstance(name, str) or not name:
            raise NetworkModelError("node names must be nonempty strings")
        if name not in self._nodes:
            self._nodes[name] = len(self._nodes)
        return self._nodes[name]

    def node_index(self, name: str) -> int:
        try:
            return self._nodes[name]
        except KeyError as exc:
            raise NetworkModelError(f"unknown node {name!r}") from exc

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(self._nodes)

    def element(self, name: str) -> _Element:
        try:
            return self._elements[name]
        except KeyError as exc:
            raise NetworkModelError(f"unknown element {name!r}") from exc

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(self._elements)

    def _batch(self, value: Any, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            return np.broadcast_to(arr, self.batch_shape).astype(float) if self.batch_shape else arr
        if arr.shape != self.batch_shape:
            raise NetworkModelError(f"{name} must be a scalar or have the network batch shape {self.batch_shape}")
        return arr

    def add_y(self, name: str, nodes: Sequence[str], y: Any, *, kind: str = "admittance",
              meta: Mapping[str, Any] | None = None) -> str:
        if name in self._elements:
            raise NetworkModelError(f"duplicate element name {name!r}")
        nodes = tuple(nodes)
        if len(set(nodes)) != len(nodes) or not nodes:
            raise NetworkModelError("an element must connect distinct nodes")
        k = len(nodes)
        arr = np.asarray(y, dtype=complex)
        expected = self.batch_shape + (self.frequencies_hz.size, k, k)
        if arr.shape != expected:
            try:
                arr = np.broadcast_to(arr, expected)
            except ValueError as exc:
                raise NetworkModelError(f"element {name!r} stamp must broadcast to {expected}") from exc
        for n in nodes:
            self.node(n)
        self._elements[name] = _Element(name, kind, nodes, arr, dict(meta or {}))
        return name

    # -- physical elements --------------------------------------------------
    def add_line(self, name: str, a: str, b: str, *, width_mm: Any, length_mm: Any, substrate: Substrate,
                 dielectric_loss: bool = True, conductor_loss: bool = True) -> str:
        w = self._batch(width_mm, "width_mm") * 1e-3
        length = self._batch(length_mm, "length_mm") * 1e-3
        _check_line_domain(w, substrate, self.frequencies_hz, conductor_loss)
        _check_length(length)
        y = line_y(self.frequencies_hz, w, length, substrate, dielectric_loss=dielectric_loss,
                   conductor_loss=conductor_loss)
        return self.add_y(name, (a, b), y, kind="microstrip_line",
                          meta=dict(width_mm=width_mm, length_mm=length_mm))

    def add_coupled_lines(self, name: str, nodes: Sequence[str], *, width_mm: Any, gap_mm: Any,
                          length_mm: Any, substrate: Substrate, thickness_model: str = "zero",
                          dielectric_loss: bool = True, conductor_loss: bool = True) -> str:
        """Explicit four-port; ``nodes`` are (lower-left, lower-right, upper-left, upper-right)."""
        if len(tuple(nodes)) != 4:
            raise NetworkModelError("coupled lines need four nodes")
        w = self._batch(width_mm, "width_mm") * 1e-3
        gap = self._batch(gap_mm, "gap_mm") * 1e-3
        length = self._batch(length_mm, "length_mm") * 1e-3
        _check_line_domain(w, substrate, self.frequencies_hz, conductor_loss)
        _check_gap_domain(gap, substrate, self.frequencies_hz)
        _check_length(length)
        y = coupled_lines_y4(self.frequencies_hz, w, gap, length, substrate, thickness_model=thickness_model,
                             dielectric_loss=dielectric_loss, conductor_loss=conductor_loss)
        return self.add_y(name, nodes, y, kind="coupled_lines",
                          meta=dict(width_mm=width_mm, gap_mm=gap_mm, length_mm=length_mm))

    def add_open_end(self, name: str, node: str, *, width_mm: Any, substrate: Substrate,
                     dielectric_loss: bool = True, conductor_loss: bool = True) -> str:
        w = self._batch(width_mm, "width_mm") * 1e-3
        _check_line_domain(w, substrate, self.frequencies_hz, conductor_loss)
        y = open_end_admittance(self.frequencies_hz, w, substrate, dielectric_loss=dielectric_loss,
                                conductor_loss=conductor_loss)[..., None, None]
        return self.add_y(name, (node,), y, kind="open_end", meta=dict(width_mm=width_mm))

    def add_coupled_section(self, name: str, a: str, b: str, *, width_mm: Any, gap_mm: Any, length_mm: Any,
                            substrate: Substrate, open_ends: bool = True, thickness_model: str = "zero",
                            dielectric_loss: bool = True, conductor_loss: bool = True) -> str:
        w = self._batch(width_mm, "width_mm") * 1e-3
        gap = self._batch(gap_mm, "gap_mm") * 1e-3
        length = self._batch(length_mm, "length_mm") * 1e-3
        _check_line_domain(w, substrate, self.frequencies_hz, conductor_loss)
        _check_gap_domain(gap, substrate, self.frequencies_hz)
        _check_length(length)
        y = coupled_section_y2(self.frequencies_hz, w, gap, length, substrate, open_ends=open_ends,
                               thickness_model=thickness_model, dielectric_loss=dielectric_loss,
                               conductor_loss=conductor_loss)
        return self.add_y(name, (a, b), y, kind="coupled_section",
                          meta=dict(width_mm=width_mm, gap_mm=gap_mm, length_mm=length_mm))

    def add_abcd(self, name: str, a: str, b: str, abcd: Any, *, kind: str = "chain",
                 meta: Mapping[str, Any] | None = None) -> str:
        return self.add_y(name, (a, b), abcd_to_y(np.asarray(abcd, dtype=complex)), kind=kind, meta=meta)

    def set_ports(self, port1: str, port2: str) -> None:
        if port1 == port2:
            raise NetworkModelError("the two ports must be distinct nodes")
        self.node_index(port1)
        self.node_index(port2)
        self._ports = (port1, port2)

    # -- solution -----------------------------------------------------------
    def assemble(self, elements: Sequence[str] | None = None,
                 nodes: Sequence[str] | None = None) -> tuple[np.ndarray, dict[str, int]]:
        names = list(self._elements) if elements is None else list(elements)
        if nodes is None:
            used: list[str] = []
            for name in names:
                for n in self.element(name).nodes:
                    if n not in used:
                        used.append(n)
            order = sorted(used, key=self.node_index)
        else:
            order = list(nodes)
        index = {n: i for i, n in enumerate(order)}
        size = len(order)
        y = np.zeros(self.batch_shape + (self.frequencies_hz.size, size, size), dtype=complex)
        for name in names:
            el = self.element(name)
            idx = np.array([index[n] for n in el.nodes])
            y[..., idx[:, None], idx[None, :]] += el.y
        return y, index

    def solve(self, *, excite: Sequence[int] = (0, 1)) -> NetworkSolution:
        if self._ports is None:
            raise NetworkModelError("set_ports must be called before solve")
        excite = tuple(int(p) for p in excite)
        if not excite or any(p not in (0, 1) for p in excite) or len(set(excite)) != len(excite):
            raise NetworkModelError("excite must list port indices 0 and/or 1")
        y, index = self.assemble(nodes=self.nodes)
        z0 = self.z0_ohm
        system = z0 * y
        port_idx = [index[p] for p in self._ports]
        for p in port_idx:
            system[..., p, p] += 1.0
        rhs = np.zeros(self.batch_shape + (self.frequencies_hz.size, len(index), len(excite)), dtype=complex)
        for col, port in enumerate(excite):
            rhs[..., port_idx[port], col] = 1.0
        volts = solve_batched(system, rhs)
        s = np.full(self.batch_shape + (self.frequencies_hz.size, 2, 2), np.nan + 0j, dtype=complex)
        for col, port in enumerate(excite):
            for row in (0, 1):
                s[..., row, port] = 2.0 * volts[..., port_idx[row], col] - (1.0 if row == port else 0.0)
        return NetworkSolution(self, self.frequencies_hz, s, volts, excite)

    def cut_contributions(self, solution: NetworkSolution, *, cut_node: str,
                          groups: Mapping[str, Sequence[str]], downstream: Sequence[str],
                          output_port: int = 1, excitation: int = 0) -> dict[str, Any]:
        """Exact decomposition of the output wave into currents entering a cut node.

        ``downstream`` lists every element on the output side of ``cut_node``;
        it must connect to the rest of the network only through ``cut_node``
        and contain the output port.  Each group's current into ``cut_node``
        is multiplied by the downstream transfer impedance (from a separate
        solve of the downstream subnetwork with its port termination), so the
        complex contributions sum to S(output, excitation) up to the global
        solve's rounding without dividing by the possibly vanishing total.
        """
        if self._ports is None:
            raise NetworkModelError("ports are not set")
        port_node = self._ports[output_port]
        downstream = list(downstream)
        down_nodes = {n for name in downstream for n in self.element(name).nodes}
        if cut_node not in down_nodes or port_node not in down_nodes:
            raise NetworkModelError("downstream elements must contain the cut node and the output port")
        grouped = [name for members in groups.values() for name in members]
        if len(set(grouped + downstream)) != len(grouped) + len(downstream):
            raise NetworkModelError("an element may appear in only one group")
        for name in self._elements:
            el = self._elements[name]
            if name in downstream:
                continue
            touched = set(el.nodes) & (down_nodes - {cut_node})
            if touched:
                raise NetworkModelError(f"element {name!r} touches the downstream subnetwork at {sorted(touched)}")
            if cut_node in el.nodes and name not in grouped:
                raise NetworkModelError(f"element {name!r} feeds the cut node but is not in any group")
        order = [cut_node] + sorted(down_nodes - {cut_node}, key=self.node_index)
        yd, index = self.assemble(downstream, order)
        system = self.z0_ohm * yd
        system[..., index[port_node], index[port_node]] += 1.0
        rhs = np.zeros(self.batch_shape + (self.frequencies_hz.size, len(order), 1), dtype=complex)
        rhs[..., index[cut_node], 0] = 1.0
        transfer = solve_batched(system, rhs)[..., index[port_node], 0]
        out: dict[str, Any] = {}
        total = np.zeros(self.batch_shape + (self.frequencies_hz.size,), dtype=complex)
        for label, members in groups.items():
            current = np.zeros_like(total)
            for name in members:
                current = current + solution.current_into_node(name, cut_node, excitation)
            contribution = 2.0 * transfer * self.z0_ohm * current
            out[label] = contribution
            total = total + contribution
        target = solution.s[..., output_port, excitation]
        return dict(contributions=out, total=total, target=target,
                    max_abs_residual=float(np.nanmax(np.abs(total - target))))
