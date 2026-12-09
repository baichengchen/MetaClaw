"""Deterministic coupled-amplifier metrics; models cannot assign their scores."""
from __future__ import annotations

import numpy as np

from metaclaw_core.rfic_inverse_contract import validate_specification


def amplifier_metrics(frequencies_Hz, scattering, dc_power_W, specification, *, metal_area_um2=0.0):
    spec = validate_specification(specification)
    f = np.asarray(frequencies_Hz, dtype=float)
    s = np.asarray(scattering, dtype=np.complex128)
    if f.ndim != 1 or s.shape != (len(f), 2, 2) or not len(f) or not np.isfinite(s).all():
        raise ValueError('Complete finite coupled external two-port required at every frequency')
    if not np.isfinite(f).all() or np.any(np.diff(f) <= 0):
        raise ValueError('Ordered unique finite frequencies required')
    if not np.isfinite(dc_power_W) or dc_power_W < 0 or not np.isfinite(metal_area_um2) or metal_area_um2 < 0:
        raise ValueError('Actual total DC consumption and nonnegative metal area required')
    norms = spec['normalization']
    rows, violations = [], []
    for freq, a in zip(f, s):
        s11, s12, s21, s22 = a[0,0], a[0,1], a[1,0], a[1,1]
        delta = s11*s22 - s12*s21
        product = abs(s12*s21)
        denominators = [abs(s22 - delta*s11.conjugate())+product,
                        abs(s11 - delta*s22.conjugate())+product, 2*product]
        numerators = [1-abs(s11)**2, 1-abs(s22)**2, 1-abs(s11)**2-abs(s22)**2+abs(delta)**2]
        ratios = [None if d <= 1e-15 else float(n/d) for n,d in zip(numerators,denominators)]
        mu, mu_prime, k = ratios
        # The specified external source/load are matched. Then G_T = |S21|².
        # A display floor never participates in reflection constraint decisions.
        gain = float(20*np.log10(max(abs(s21), 1e-15)))
        reflection = [float(20*np.log10(max(abs(x),1e-15))) for x in (s11,s22)]
        v = {'gain': max(0.0,spec['gain_min_dB']-gain)/norms['gain_dB'],
             's11': max(0.0,reflection[0]-spec['s11_max_dB'])/norms['reflection_dB'],
             's22': max(0.0,reflection[1]-spec['s22_max_dB'])/norms['reflection_dB'],
             'mu': None if mu is None else max(0.0,spec['mu_min']-mu)/norms['mu'],
             'mu_prime': None if mu_prime is None else max(0.0,spec['mu_prime_min']-mu_prime)/norms['mu'],
             'dc': max(0.0,float(dc_power_W)-spec['dc_power_max_W'])/norms['DC_power_W']}
        row = dict(frequency_Hz=int(freq),transducer_gain_dB=gain,s11_dB=reflection[0],s22_dB=reflection[1],
            s11_magnitude=float(abs(s11)),s22_magnitude=float(abs(s22)),mu=mu,mu_prime=mu_prime,K=k,
            delta_magnitude=float(abs(delta)),stability_defined=all(x is not None for x in ratios),violations=v)
        rows.append(row)
        violations.extend(x for x in v.values() if x is not None)
    defined = all(row['mu'] is not None and row['mu_prime'] is not None for row in rows)
    worst = max(violations)
    return dict(schema='metahz.rfic-inverse-metrics/1',frequencies=rows,dc_power_W=float(dc_power_W),
        metal_area_um2=float(metal_area_um2),stability_defined=defined,feasible=defined and worst == 0.0,
        worst_normalized_violation=worst,mean_squared_normalized_violation=float(np.mean(np.square(violations))),
        minimum_gain_dB=min(r['transducer_gain_dB'] for r in rows),
        worst_s11_dB=max(r['s11_dB'] for r in rows),worst_s22_dB=max(r['s22_dB'] for r in rows),
        minimum_mu=min(r['mu'] for r in rows) if defined else None,
        minimum_mu_prime=min(r['mu_prime'] for r in rows) if defined else None,
        coverage='Sampled small-signal 50-ohm source/load; no all-frequency or nonlinear stability claim')


def rank_key(evaluation):
    if evaluation.get('eligible') is not True:
        raise ValueError('Unqualified evaluations cannot enter RFIC ranking')
    m = evaluation['metrics']
    if not m['stability_defined']:
        raise ValueError('Undefined stability constraints cannot be ranked as feasible')
    if m['feasible']:
        return (0, 0.0, 0.0, -m['minimum_gain_dB'], m['dc_power_W'], m['metal_area_um2'])
    return (1, m['worst_normalized_violation'], m['mean_squared_normalized_violation'],
            -m['minimum_gain_dB'], m['dc_power_W'], m['metal_area_um2'])
