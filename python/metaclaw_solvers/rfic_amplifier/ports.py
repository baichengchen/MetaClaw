"""RMS multiport power waves, with current entering the passive EM network."""
from __future__ import annotations
import math
import numpy as np

PHASOR_CONVENTION = "RMS exp(+j omega t)"


def complex_array(value, name):
    result = np.asarray(value, dtype=np.complex128)
    if not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite complex values")
    return result


def _references(resistance, n):
    values = np.asarray(resistance, dtype=float)
    if values.ndim == 0:
        values = np.full(n, values)
    if values.shape != (n,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Each port requires a positive real reference resistance")
    return values


def vi_to_waves(voltage_rms, current_entering_rms, resistance_ohm=50.0):
    v, i = complex_array(voltage_rms, "voltage"), complex_array(current_entering_rms, "current")
    if v.ndim != 1 or i.shape != v.shape:
        raise ValueError("Voltage and current must have one matching entry per ordered port")
    r = _references(resistance_ohm, len(v))
    return (v + r*i)/(2*np.sqrt(r)), (v - r*i)/(2*np.sqrt(r))


def waves_to_vi(incident, reflected, resistance_ohm=50.0):
    a, b = complex_array(incident, "incident wave"), complex_array(reflected, "reflected wave")
    if a.ndim != 1 or b.shape != a.shape:
        raise ValueError("Waves must have one matching entry per ordered port")
    r = _references(resistance_ohm, len(a))
    return np.sqrt(r)*(a+b), (a-b)/np.sqrt(r)


def available_power_source(power_dbm, resistance_ohm=50.0, phase_rad=0.0):
    """Thevenin open-circuit RMS voltage; series resistance equals reference."""
    if not all(math.isfinite(float(v)) for v in (power_dbm, resistance_ohm, phase_rad)) or resistance_ohm <= 0:
        raise ValueError("Finite source power/phase and positive resistance required")
    power_w = 1e-3 * 10**(power_dbm/10)
    return 2*np.sqrt(power_w*resistance_ohm)*np.exp(1j*phase_rad)


def basis_system(raw_incident, raw_reflected, *, max_condition=1e8):
    """Columns are actual independent native excitations, not assumed unit waves."""
    a, b = complex_array(raw_incident, "raw incident matrix"), complex_array(raw_reflected, "raw reflected matrix")
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape != b.shape:
        raise ValueError("Complete square incident and reflected matrices are required")
    if not math.isfinite(max_condition) or max_condition <= 1:
        raise ValueError("Invalid conditioning threshold")
    condition = float(np.linalg.cond(a))
    if not math.isfinite(condition) or condition > max_condition:
        raise ValueError("Native incident-wave basis is rank deficient or ill-conditioned")
    # S A = B. Solve the transpose system without forming an inverse.
    s = np.linalg.solve(a.T, b.T).T
    return {"S": s, "A": a, "B": b, "condition_number": condition}


def basis_coefficients(raw_incident, circuit_incident, *, max_condition=1e8):
    a = complex_array(raw_incident, "raw incident matrix")
    target = complex_array(circuit_incident, "circuit incident waves")
    basis_system(a, np.zeros_like(a), max_condition=max_condition)
    if target.shape != (a.shape[0],):
        raise ValueError("Circuit incident waves must preserve the native port order")
    return np.linalg.solve(a, target)
