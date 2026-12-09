"""Normalized all-pole RF prototypes (Matthaei/Young/Jones; Pozar, ch. 8).

The ladder starts with a series inductor, g0=1, and alternates series L and
shunt C. Chebyshev cutoff is the ripple edge, Butterworth cutoff is -3.0103 dB.
Even-order Chebyshev ladders have a nonunit resistive load g[N+1]; it must not
be discarded when evaluating the prototype. These are ideal positive-element
models, without a physical-frequency or substrate validity claim.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np

from .contracts import ContractError


def _order(order: int) -> int:
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral) or order < 1:
        raise ContractError("order must be a positive integer")
    return int(order)


def _positive(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ContractError(f"{name} must be a positive finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"{name} must be a positive finite real number") from exc
    if not math.isfinite(result) or result <= 0:
        raise ContractError(f"{name} must be a positive finite real number")
    return result


def butterworth_g(order: int) -> tuple[float, ...]:
    """Return g0..g(N+1), unity terminations and unit -3 dB angular cutoff."""
    n = _order(order)
    return (1.0, *(2 * math.sin((2*k-1)*math.pi/(2*n)) for k in range(1, n+1)), 1.0)


def chebyshev_g(order: int, ripple_db: float) -> tuple[float, ...]:
    """Type-I ripple-edge-normalized ladder; even-order load is coth²(beta/4).

    beta=2*asinh(1/epsilon), epsilon²=10**(ripple_db/10)-1. This is the
    Matthaei/Pozar recurrence, evaluated without rounded 17.37 constants.
    Positive ripple is required; zero ripple has no finite Chebyshev ladder
    with this edge normalization. Numerically unrepresentable ripple rejects.
    """
    n = _order(order)
    ripple = _positive("ripple_db", ripple_db)
    try:
        epsilon = math.sqrt(math.expm1(ripple*math.log(10)/10))
        beta = 2*math.asinh(1/epsilon)
        gamma = math.sinh(beta/(2*n))
        a = [math.sin((2*k-1)*math.pi/(2*n)) for k in range(1, n+1)]
        g = [1.0, 2*a[0]/gamma]
        for k in range(2, n+1):
            b = gamma*gamma + math.sin((k-1)*math.pi/n)**2
            g.append(4*a[k-2]*a[k-1]/(b*g[-1]))
        g.append(1.0 if n % 2 else 1/math.tanh(beta/4)**2)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ContractError("ripple_db is outside the numerically representable Chebyshev range") from exc
    if not all(math.isfinite(value) and value > 0 for value in g):
        raise ContractError("Chebyshev prototype has nonfinite or nonpositive elements")
    return tuple(g)


def _log_expm1(x: float) -> float:
    return x + math.log1p(-math.exp(-x)) if x > 1 else math.log(math.expm1(x))


def minimum_order(prototype, *, passband_ripple_db, stop_attenuation_db, omega_ratio) -> int:
    """Smallest positive LP order meeting Ap, As at Ωs/Ωp>1.

    Ap is a positive passband attenuation for Butterworth and ripple for
    Chebyshev I. This returns order only: Butterworth's natural cutoff may
    differ from Ωp, as in scipy.signal.buttord(analog=True).
    """
    ap = _positive("passband_ripple_db", passband_ripple_db)
    attenuation = _positive("stop_attenuation_db", stop_attenuation_db)
    ratio = _positive("omega_ratio", omega_ratio)
    if attenuation <= ap or ratio <= 1:
        raise ContractError("minimum_order requires stop_attenuation_db > passband_ripple_db and omega_ratio > 1")
    try:
        log_ratio = _log_expm1(attenuation*math.log(10)/10)-_log_expm1(ap*math.log(10)/10)
    except (ValueError, OverflowError) as exc:
        raise ContractError("attenuation/ripple is outside the numerical range") from exc
    if prototype == "butterworth":
        n = log_ratio/(2*math.log(ratio))
    elif prototype == "chebyshev":
        # acosh(exp(x))=x+log(1+sqrt(1-exp(-2x))), avoiding exp overflow.
        x = log_ratio/2
        n = (x+math.log1p(math.sqrt(-math.expm1(-2*x))))/math.acosh(ratio)
    else:
        raise ContractError(f"unsupported prototype {prototype!r}; expected butterworth or chebyshev")
    if not math.isfinite(n):
        raise ContractError("minimum order is outside the numerical range")
    return max(1, math.ceil(n))


def lowpass_prototype_omega(filter_class, f_hz, *, f1_hz=None, f2_hz=None, fc_hz=None) -> np.ndarray:
    """Map nonnegative real Hz to signed normalized lowpass angular frequency.

    BP uses geometric center sqrt(f1*f2), FBW=(f2-f1)/f0; BS is its
    reciprocal. Transform poles return signed infinity: DC for HP/BP and
    the geometric center for BS. No absolute value is applied to BP or BS.
    """
    try:
        if np.iscomplexobj(f_hz):
            raise ContractError("f_hz must be real")
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    except (TypeError, ValueError) as exc:
        raise ContractError("f_hz must be a nonempty nonnegative finite frequency axis") from exc
    if f.ndim != 1 or not f.size or not np.all(np.isfinite(f)) or np.any(f < 0):
        raise ContractError("f_hz must be a nonempty nonnegative finite frequency axis")
    if filter_class in ("lowpass", "highpass"):
        fc = _positive("fc_hz", fc_hz)
        with np.errstate(divide="ignore"):
            return f/fc if filter_class == "lowpass" else fc/f
    if filter_class not in ("bandpass", "bandstop"):
        raise ContractError(f"unsupported filter_class {filter_class!r}")
    f1, f2 = _positive("f1_hz", f1_hz), _positive("f2_hz", f2_hz)
    if f2 <= f1:
        raise ContractError("band transformation requires f1_hz < f2_hz")
    f0 = math.sqrt(f1)*math.sqrt(f2)
    with np.errstate(divide="ignore"):
        bp = (f/f0-f0/f)/((f2-f1)/f0)
        return bp if filter_class == "bandpass" else 1/bp
