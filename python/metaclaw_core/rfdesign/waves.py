"""RMS real-reference power waves, source mapping and radiation intensity.

a = (V + Z0*I)/(2*sqrt(Z0)), b = (V - Z0*I)/(2*sqrt(Z0)), current into the
component, RMS phasors, real positive Z0. Net power into the component is
|a|^2 - |b|^2 watts. Complex reference impedances are refused here: they need
an adapter-owned conversion.
"""
from __future__ import annotations

import math

from .records import RfDesignError, finite_number
from .units import FREE_SPACE_IMPEDANCE_OHM

WAVE_DEFINITION = 'rms_real_reference_power'
AMPLITUDE_CONVENTIONS = ('rms', 'peak')


def _reference(z0):
    if isinstance(z0, complex):
        raise RfDesignError('PORT_REFERENCE_MISMATCH', 'complex reference impedance needs an '
                            'explicit power-wave conversion owned by the import adapter', 'z0')
    z0 = finite_number(z0, 'z0')
    if z0 <= 0:
        raise RfDesignError('PORT_REFERENCE_MISMATCH', 'reference impedance must be real positive', 'z0')
    return z0


def _phasor(value, name):
    value = complex(value)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise RfDesignError('NON_FINITE_NUMBER', 'phasor must be finite', name)
    return value


def power_waves(voltage, current, z0, amplitude='rms'):
    """Return (a, b) in sqrt(W). Peak phasors are converted to RMS first."""
    if amplitude not in AMPLITUDE_CONVENTIONS:
        raise RfDesignError('UNKNOWN_CONVENTION', 'amplitude convention must be rms or peak', 'amplitude')
    z0 = _reference(z0)
    scale = 1.0 if amplitude == 'rms' else 1.0/math.sqrt(2.0)
    v, i = _phasor(voltage, 'voltage')*scale, _phasor(current, 'current')*scale
    wave_scale = 2.0*math.sqrt(z0)
    return (v + z0*i)/wave_scale, (v - z0*i)/wave_scale


def voltage_current(a, b, z0):
    """Inverse of ``power_waves`` (RMS)."""
    z0 = _reference(z0)
    a, b = _phasor(a, 'a'), _phasor(b, 'b')
    return (a + b)*math.sqrt(z0), (a - b)/math.sqrt(z0)


def net_power(a, b):
    return abs(_phasor(a, 'a'))**2 - abs(_phasor(b, 'b'))**2


def reflection_from_impedance(z, z0):
    z0 = _reference(z0)
    z = _phasor(z, 'z')
    if z + z0 == 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'reflection coefficient is singular', 'z')
    return (z - z0)/(z + z0)


def source_wave_from_available_power(available_power_w, gamma_source, phase_rad=0.0):
    """Source term e of a = Gamma_s*b + e with |e|^2 = P_av*(1 - |Gamma_s|^2).

    e = sqrt(P_av) holds only for a matched source.
    """
    available_power_w = finite_number(available_power_w, 'available_power_w')
    gamma_source = _phasor(gamma_source, 'gamma_source')
    phase_rad = finite_number(phase_rad, 'phase_rad')
    if available_power_w < 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'available power cannot be negative', 'available_power_w')
    if abs(gamma_source) >= 1.0:
        raise RfDesignError('OUT_OF_DOMAIN', 'a passive source needs |Gamma_s| < 1', 'gamma_source')
    magnitude = math.sqrt(available_power_w*(1.0 - abs(gamma_source)**2))
    return magnitude*complex(math.cos(phase_rad), math.sin(phase_rad))


def thevenin_source(open_circuit_voltage_rms, source_impedance, z0):
    """Map a Thevenin generator to (Gamma_s, e, available power)."""
    z0 = _reference(z0)
    vs, zs = _phasor(open_circuit_voltage_rms, 'voltage'), _phasor(source_impedance, 'source_impedance')
    if zs.real <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'available power needs Re(Zs) > 0', 'source_impedance')
    gamma = reflection_from_impedance(zs, z0)
    # b_source = Gamma_s*a_source + e viewed from the load: a = Gamma_s*b + e.
    e = vs*math.sqrt(z0)/(zs + z0)
    return gamma, e, abs(vs)**2/(4.0*zs.real)


def solve_source_load(e, gamma_source, gamma_load):
    """Solve a = Gamma_s*b + e, b = Gamma_l*a. Returns the power ledger."""
    e, gs, gl = _phasor(e, 'e'), _phasor(gamma_source, 'gamma_source'), _phasor(gamma_load, 'gamma_load')
    if abs(gs) >= 1:
        raise RfDesignError('OUT_OF_DOMAIN', 'available power requires a passive source |Gamma_s| < 1')
    denominator = 1.0 - gs*gl
    if abs(denominator) < 1e-15:
        raise RfDesignError('OUT_OF_DOMAIN', 'source/load loop is singular', 'gamma_load')
    a = e/denominator
    b = gl*a
    return {'a': a, 'b': b, 'incident_power_w': abs(a)**2, 'reflected_power_w': abs(b)**2,
            'net_delivered_power_w': abs(a)**2 - abs(b)**2,
            'available_power_w': abs(e)**2/(1.0 - abs(gs)**2)}


def accepted_power(incident, reflected):
    """sum(|a_i|^2 - |b_i|^2) at canonical real-reference ports."""
    if len(incident) != len(reflected):
        raise RfDesignError('PORT_REFERENCE_MISMATCH', 'incident/reflected vectors differ in length')
    return sum(net_power(a, b) for a, b in zip(incident, reflected))


def radiation_intensity(f_theta, f_phi, amplitude='rms', eta=FREE_SPACE_IMPEDANCE_OHM):
    """U = (|F_theta|^2 + |F_phi|^2)/eta for RMS radius-stripped F in volts.

    Peak phasors use 2*eta; the convention is a required argument of every
    import adapter so the factor of two cannot be guessed.
    """
    if amplitude not in AMPLITUDE_CONVENTIONS:
        raise RfDesignError('UNKNOWN_CONVENTION', 'amplitude convention must be rms or peak', 'amplitude')
    eta = finite_number(eta, 'eta')
    if eta <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'exterior wave impedance must be positive', 'eta')
    total = abs(_phasor(f_theta, 'f_theta'))**2 + abs(_phasor(f_phi, 'f_phi'))**2
    return total/(eta if amplitude == 'rms' else 2.0*eta)


def efficiency(radiated_power_w, accepted_power_w, floor_w=0.0):
    """Radiation efficiency as a MetricResult-style (value, validity, reason)."""
    if not (math.isfinite(radiated_power_w) and math.isfinite(accepted_power_w)):
        return None, 'invalid', 'NON_FINITE_INPUT'
    if accepted_power_w <= floor_w:
        return None, 'invalid', 'NONPOSITIVE_ACCEPTED_POWER'
    if radiated_power_w < 0:
        return None, 'invalid', 'NEGATIVE_RADIATED_POWER'
    return radiated_power_w/accepted_power_w, 'valid', None


def active_reflection(a, b, floor=0.0):
    """b_i/a_i; undefined (unavailable) for a dark channel."""
    a, b = _phasor(a, 'a'), _phasor(b, 'b')
    if abs(a) <= floor:
        return None, 'unavailable', 'ZERO_INCIDENT_WAVE'
    return b/a, 'valid', None
