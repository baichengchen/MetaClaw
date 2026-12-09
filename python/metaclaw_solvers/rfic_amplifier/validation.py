"""RF power-wave conventions and explicit compact-model validity checks."""
from __future__ import annotations

import math
import numpy as np


def complex_transport(value):
    z = complex(value)
    if not math.isfinite(z.real) or not math.isfinite(z.imag):
        raise ValueError('Nonfinite native complex result')
    return {'re':float(z.real),'im':float(z.imag)}


def waves(voltage_rms, current_into_rms, reference_ohm=50.0):
    r = np.asarray(reference_ohm, dtype=float)
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError('Port reference resistance must be finite and positive')
    v, i = np.asarray(voltage_rms, dtype=complex), np.asarray(current_into_rms, dtype=complex)
    if v.shape != i.shape or not np.all(np.isfinite(v)) or not np.all(np.isfinite(i)):
        raise ValueError('Invalid native port vectors')
    return (v+r*i)/(2*np.sqrt(r)), (v-r*i)/(2*np.sqrt(r))


def available_source_peak_V(power_dBm, reference_ohm=50.0):
    if not math.isfinite(power_dBm) or not math.isfinite(reference_ohm) or reference_ohm <= 0:
        raise ValueError('Invalid source power or reference resistance')
    return math.sqrt(8*reference_ohm*1e-3*10**(power_dBm/10))


def two_port_s(voltage_by_excitation, current_by_excitation, reference_ohm=50.0):
    """Arrays [frequency, port, excitation]; preserve all independent waves."""
    v, i = np.asarray(voltage_by_excitation), np.asarray(current_by_excitation)
    if v.shape != i.shape or v.ndim != 3 or v.shape[1:] != (2,2):
        raise ValueError('A complete two-port basis requires shape [frequency,2,2]')
    a, b = waves(v, i, reference_ohm)
    if np.any(np.linalg.cond(a) > 1e10):
        raise ValueError('Singular or ill-conditioned incident-wave basis')
    return np.swapaxes(np.linalg.solve(np.swapaxes(a,-1,-2),np.swapaxes(b,-1,-2)),-1,-2)


def stability(s):
    s = np.asarray(s, dtype=complex)
    delta = s[:,0,0]*s[:,1,1]-s[:,0,1]*s[:,1,0]
    denominator = 2*np.abs(s[:,0,1]*s[:,1,0])
    numerator = 1-abs(s[:,0,0])**2-abs(s[:,1,1])**2+abs(delta)**2
    k = [float(a/b) if b > 1e-15 else None for a,b in zip(numerator,denominator)]
    return dict(k_factor=k,delta_magnitude=abs(delta).tolist(),
                unconditionally_stable=[bool(x is not None and x > 1 and abs(d) < 1) for x,d in zip(k,delta)],
                stability_scope='Frequency-local linearized two-port condition K>1 and |Delta|<1; not large-signal stability.')


def model_limits(vbe, vce, collector_current, fingers=10):
    values = [vbe,vce,collector_current]
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError('Nonfinite transistor operating point')
    violations = []
    if not .65 <= vbe <= .96:
        violations.append('VBE outside stated model-valid interval 0.65–0.96 V')
    if not .4 <= vce <= 1.6:
        violations.append('VCE outside admitted 0.4–1.6 V interval (1.6 V stated maximum)')
    if not 0 <= collector_current < .003*fingers:
        violations.append('Collector current outside stated model limit 0–3 mA/finger')
    return violations
