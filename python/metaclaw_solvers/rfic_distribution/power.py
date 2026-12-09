"""Resistive rail and declared compact thermal calculations with explicit returns."""
import math
import numpy as np
from metaclaw_solvers.rfic_inverse.coupling import checked_solve


def solve_rails(*, fixed_voltages, segments, loads):
    if not fixed_voltages or any(not isinstance(k, str) or not math.isfinite(v)
                                 for k, v in fixed_voltages.items()):
        raise ValueError('Explicit finite supply/reference voltages required')
    ids = [r['id'] for r in segments] + [r['id'] for r in loads]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate power graph identity')
    all_nodes = set(fixed_voltages)
    for row in segments + loads:
        if row['p'] == row['n'] or not all(isinstance(row[k], str) for k in ('p', 'n')):
            raise ValueError('Distinct supply and return nodes required')
        all_nodes.update((row['p'], row['n']))
    unknown = sorted(all_nodes - set(fixed_voltages))
    index = {node: i for i, node in enumerate(unknown)}
    g = np.zeros((len(unknown), len(unknown)))
    rhs = np.zeros((len(unknown), 1))
    for segment in segments:
        resistance = segment['resistance_ohm']
        if not math.isfinite(resistance) or resistance <= 0:
            raise ValueError('Segment resistance must be finite positive')
        conductance = 1/resistance
        for a, b in ((segment['p'], segment['n']), (segment['n'], segment['p'])):
            if a in index:
                i = index[a]
                g[i, i] += conductance
                if b in index:
                    g[i, index[b]] -= conductance
                else:
                    rhs[i, 0] += conductance * fixed_voltages[b]
    for load in loads:
        current = load['current_a']
        if not math.isfinite(current) or current < 0:
            raise ValueError('Declared nonnegative load current required')
        for node, sign in ((load['p'], -1), (load['n'], 1)):
            if node in index:
                rhs[index[node], 0] += sign * current
    if unknown:
        solution, condition, residual = checked_solve(g, rhs)
        voltages = dict(fixed_voltages, **{n: float(solution[i, 0].real) for n, i in index.items()})
    else:
        voltages, condition, residual = dict(fixed_voltages), 1.0, 0.0
    currents = []
    injections = {n: 0.0 for n in all_nodes}
    for r in segments:
        current = (voltages[r['p']] - voltages[r['n']])/r['resistance_ohm']
        injections[r['p']] += current; injections[r['n']] -= current
        area = r.get('cross_section_m2')
        if area is not None and (not math.isfinite(area) or area <= 0):
            raise ValueError('Cross section must be finite positive')
        density = None if area is None else abs(current)/area
        limit = r.get('current_density_limit_a_per_m2')
        if limit is not None and (not math.isfinite(limit) or limit <= 0):
            raise ValueError('Current density limit must be finite positive')
        currents.append({'id': r['id'], 'current_a': current,
                         'dissipation_w': current**2*r['resistance_ohm'],
                         'current_density_a_per_m2': density,
                         'current_density_outcome': ('not_evaluated' if limit is None or density is None
                                                    else 'pass' if density <= limit else 'fail')})
    load_results = []
    for r in loads:
        injections[r['p']] += r['current_a']; injections[r['n']] -= r['current_a']
        voltage = voltages[r['p']] - voltages[r['n']]
        load_results.append({'id': r['id'], 'supply_v': voltages[r['p']],
            'return_v': voltages[r['n']], 'voltage_v': voltage,
            'power_w': voltage*r['current_a'], 'operating_point_valid': voltage >= 0})
    supply_power = sum(voltages[n]*injections[n] for n in fixed_voltages)
    accounted = sum(r['power_w'] for r in load_results) + sum(r['dissipation_w'] for r in currents)
    return {'evidence_domain': 'analytical', 'node_voltages_v': voltages, 'segments': currents,
        'loads': load_results, 'condition': condition, 'normalized_residual': residual,
        'source_power_w': supply_power, 'power_balance_error_w': supply_power - accounted,
        'physical_qualified': False, 'model': 'declared linear resistances and fixed current loads'}


def solve_thermal(*, instance_ids, power_w, resistance_k_per_w, ambient_k, source):
    if source not in ('model', 'fixture'):
        raise ValueError('Thermal resistance provenance must be model or fixture')
    count = len(instance_ids)
    if not count or len(set(instance_ids)) != count:
        raise ValueError('Unique heat source identities required')
    r, power = np.asarray(resistance_k_per_w, float), np.asarray(power_w, float)
    if (r.shape != (count, count) or power.shape != (count,) or not np.isfinite(r).all()
        or not np.isfinite(power).all() or np.any(r < 0) or np.any(power < 0)
        or not math.isfinite(ambient_k) or ambient_k <= 0):
        raise ValueError('Finite nonnegative thermal resistance and dissipation required')
    if not np.allclose(r, r.T, rtol=1e-9, atol=1e-12) or np.linalg.eigvalsh(r).min() < -1e-12:
        raise ValueError('Declared reciprocal thermal resistance matrix must be positive semidefinite')
    temperature = ambient_k + r @ power
    hottest = int(np.argmax(temperature))
    return {'evidence_domain': 'analytical', 'physical_qualified': False, 'source': source,
        'ambient_k': ambient_k, 'temperature_k': dict(zip(instance_ids, map(float, temperature))),
        'hottest_instance_id': instance_ids[hottest], 'maximum_k': float(temperature[hottest]),
        'temperature_spread_k': float(np.ptp(temperature)),
        'limitations': ['Steady state only; prescribed dissipation, no electrothermal feedback.',
                        'Physical applicability depends on the declared thermal model boundaries.']}
