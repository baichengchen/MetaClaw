"""Independent small-circuit references and real-reference two-port extraction.

These closed forms check native results; they are not a circuit solver or a
compact-device replacement. Currents enter the network at each external port.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.optimize import least_squares

from metaclaw_core.rfdesign.waves import power_waves


def _positive(value, name):
    if isinstance(value, (bool, complex)) or not np.isscalar(value):
        raise ValueError(f'{name} must be finite, real and positive')
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite, real and positive')
    return value


def _frequency(f):
    f = np.asarray(f, dtype=np.float64)
    if not np.isfinite(f).all() or np.any(f < 0):
        raise ValueError('Frequency must be finite and nonnegative')
    return f


def rc_transfer(f, R=1e3, C=1e-9):
    """Capacitor voltage / source voltage, exp(+j omega t)."""
    tau = _positive(R, 'R') * _positive(C, 'C')
    return 1 / (1 + 2j*np.pi*_frequency(f)*tau)


def rlc_transfer(f, R=10., L=1e-6, C=1e-9):
    """Capacitor output of a series R-L-C driven by an ideal voltage source."""
    R, L, C = (_positive(v, n) for v, n in ((R, 'R'), (L, 'L'), (C, 'C')))
    w = 2*np.pi*_frequency(f)
    return 1 / (1 - w*w*L*C + 1j*w*R*C)


def _fit_data(f, transfer):
    f, transfer = _frequency(f), np.asarray(transfer, dtype=np.complex128)
    if f.ndim != 1 or transfer.shape != f.shape or f.size < 3 or np.any(f <= 0):
        raise ValueError('At least three paired positive-frequency transfer samples required')
    if np.unique(f).size != f.size or not np.isfinite(transfer).all():
        raise ValueError('Distinct frequencies and finite complex transfer required')
    return f, transfer


def _complex_residual(value):
    return np.concatenate((value.real, value.imag))


def fit_rc_pole(f, complex_transfer):
    """Fit a positive RC time constant to the full complex transfer, return Hz."""
    f, transfer = _fit_data(f, complex_transfer)
    usable = abs(transfer) > np.finfo(np.float64).eps
    estimates = np.imag(1 / transfer[usable]) / (2*np.pi*f[usable])
    estimates = estimates[np.isfinite(estimates) & (estimates > 0)]
    if not estimates.size:
        raise ValueError('Transfer does not identify a positive RC time constant')
    fit = least_squares(lambda p: _complex_residual(
        1 / (1 + 2j*np.pi*f*np.exp(p[0])) - transfer), [np.log(np.median(estimates))],
        bounds=(-100., 100.), xtol=1e-13, ftol=1e-13, gtol=1e-13)
    if not fit.success:
        raise ValueError('Complex RC pole fit did not converge')
    return float(1 / (2*np.pi*np.exp(fit.x[0])))


def fit_rlc_resonance(f, complex_transfer, R=10., L=1e-6, C=1e-9):
    """Fit complex RLC denominator; return its undamped natural frequency Hz.

    The amplitude peak moves with damping. It is deliberately not used as the
    natural-frequency estimator for the R1 series-RLC fixture.
    """
    f, transfer = _fit_data(f, complex_transfer)
    R, L, C = (_positive(v, n) for v, n in ((R, 'R'), (L, 'L'), (C, 'C')))
    tau, damping = np.sqrt(L*C), R/2*np.sqrt(C/L)
    def residual(p):
        u = 2*np.pi*f*np.exp(p[0])
        return _complex_residual(1 / (1 - u*u + 2j*np.exp(p[1])*u) - transfer)
    fit = least_squares(residual, np.log([tau, damping]), bounds=(-100., 100.),
                        xtol=1e-13, ftol=1e-13, gtol=1e-13)
    if not fit.success:
        raise ValueError('Complex RLC resonance fit did not converge')
    return float(1 / (2*np.pi*np.exp(fit.x[0])))


def kcl_scaled_residual(nodes, branches, floor_a=1e-30):
    """Maximum non-ground |sum I_out| / max(sum |I_branch|, floor_a).

    Branch currents must be independently computed from solved voltages and
    element laws. Every branch has ordered (positive_node, negative_node, A).
    """
    floor_a = _positive(floor_a, 'floor_a')
    if not nodes or any(not np.isfinite(float(v)) for v in nodes.values()):
        raise ValueError('Finite solved node voltages required')
    sums = {n: 0. for n in nodes if n != '0'}
    scales = dict.fromkeys(sums, 0.)
    count = 0
    for p, n, current in branches:
        current = float(current)
        if not np.isfinite(current) or any(node != '0' and node not in nodes for node in (p, n)):
            raise ValueError('Finite branch current and complete node inventory required')
        for node, sign in ((p, 1.), (n, -1.)):
            if node != '0':
                sums[node] += sign*current
                scales[node] += abs(current)
        count += 1
    if not count or not sums:
        raise ValueError('Non-ground nodes and independent branch currents required')
    return float(max(abs(sums[n])/max(scales[n], floor_a) for n in sums))


def rc_pulse_response(t, R=1e3, C=1e-9, pulse=(0., 1., 0., 1e-9, 1e-9, 5e-6, 10e-6)):
    """Exact steady-before-delay RC response to a finite-slope periodic pulse.

    Pulse is (low, high, delay, rise, fall, width, period), in V and seconds.
    This uses analytic ramp superposition, including falling and later edges.
    """
    tau = _positive(R, 'R') * _positive(C, 'C')
    def ramp(dt):
        u = np.maximum(dt, 0.)
        return u + tau*np.expm1(-u/tau)
    return _pulse_superposition(t, pulse, ramp)


def rlc_pulse_response(t, R=10., L=1e-6, C=1e-9,
                       pulse=(0., 1., 0., 1e-9, 1e-9, 5e-6, 10e-6)):
    """Exact zero-current, steady-before-delay series-RLC capacitor response."""
    R, L, C = (_positive(v, n) for v, n in ((R, 'R'), (L, 'L'), (C, 'C')))
    alpha, omega2, rc = R/(2*L), 1/(L*C), R*C
    discriminant = alpha*alpha-omega2
    if abs(discriminant) <= 1e-14*omega2:
        def ramp(dt):
            u = np.maximum(dt, 0.)
            return u + rc*np.expm1(-alpha*u) + (alpha*rc-1)*u*np.exp(-alpha*u)
    else:
        root = np.sqrt(complex(discriminant))
        p2 = -alpha-root
        p1 = -omega2/(alpha+root)
        a, b = (-1-rc*p2)/(p1-p2), (1+rc*p1)/(p1-p2)
        def ramp(dt):
            u = np.maximum(dt, 0.)
            return u + (a*np.expm1(p1*u)+b*np.expm1(p2*u)).real
    return _pulse_superposition(t, pulse, ramp)


def _pulse_superposition(t, pulse, ramp):
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(pulse, dtype=np.float64)
    if p.shape != (7,) or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Finite times and seven finite pulse parameters required')
    low, high, delay, rise, fall, width, period = p
    if delay < 0 or rise <= 0 or fall <= 0 or width < 0 or period < rise+width+fall:
        raise ValueError('Pulse needs nonnegative delay/width, positive slopes and nonoverlapping periods')
    count = max(0, int(np.floor((np.max(t, initial=-np.inf)-delay)/period))+1) if t.size else 0
    if count > 10000:
        raise ValueError('Pulse reference is bounded to 10000 periods')
    result = np.full_like(t, low, dtype=np.float64)
    for cycle in range(count):
        start = delay+cycle*period
        result += (high-low)/rise*(ramp(t-start)-ramp(t-start-rise))
        result -= (high-low)/fall*(ramp(t-start-rise-width)-ramp(t-start-rise-width-fall))
    return result


def refinement_metrics(steps, errors):
    """Report strict error decrease and minimum consecutive observed order."""
    steps, errors = np.asarray(steps, dtype=np.float64), np.asarray(errors, dtype=np.float64)
    if steps.ndim != 1 or errors.shape != steps.shape or steps.size < 3:
        raise ValueError('At least three paired maximum-step/error levels required')
    if not np.isfinite(steps).all() or not np.isfinite(errors).all() or np.any(steps <= 0) or np.any(errors <= 0):
        raise ValueError('Refinement steps and errors must be finite and positive')
    if not np.all(np.diff(steps) < 0):
        raise ValueError('Maximum steps must strictly decrease')
    orders = np.log(errors[:-1]/errors[1:])/np.log(steps[:-1]/steps[1:])
    return {'monotone': bool(np.all(np.diff(errors) < 0)),
            'observed_order': float(np.min(orders)), 'orders': orders.tolist()}


def diode_conductance(current, n, temperature_k):
    """Requested forward-bias reference I/(n Vt), without series resistance."""
    current = _positive(current, 'forward current')
    return current*elementary_charge / (_positive(n, 'n')*Boltzmann*_positive(temperature_k, 'temperature_k'))


def two_port_scattering(voltage, current, zref=(50., 50.), amplitude='rms'):
    """Recover S from complete independent excitation columns (..., 2, 2).

    Real positive heterogeneous port references use rfdesign's power waves.
    Missing, singular or ill-conditioned excitation bases are refused.
    """
    voltage, current = np.asarray(voltage, dtype=np.complex128), np.asarray(current, dtype=np.complex128)
    refs = np.asarray(zref)
    if np.iscomplexobj(refs) or refs.dtype.kind == 'b':
        raise ValueError('Reference impedances must be real positive')
    try:
        refs = np.broadcast_to(np.asarray(refs, dtype=np.float64), (2,))
    except (TypeError, ValueError) as exc:
        raise ValueError('Two real positive port references required') from exc
    if not np.isfinite(refs).all() or np.any(refs <= 0):
        raise ValueError('Reference impedances must be real positive')
    if voltage.shape != current.shape or voltage.ndim < 2 or voltage.shape[-2:] != (2, 2):
        raise ValueError('Complete two-port voltage/current excitation columns required')
    if not np.isfinite(voltage).all() or not np.isfinite(current).all():
        raise ValueError('Finite complex port samples required')
    a, b = np.empty_like(voltage), np.empty_like(voltage)
    for index in np.ndindex(voltage.shape):
        a[index], b[index] = power_waves(voltage[index], current[index], float(refs[index[-2]]), amplitude)
    if np.any(np.linalg.cond(a) > 1e12):
        raise ValueError('Incident excitation basis is singular or ill-conditioned')
    return np.linalg.solve(np.swapaxes(a, -1, -2), np.swapaxes(b, -1, -2)).swapaxes(-1, -2)
