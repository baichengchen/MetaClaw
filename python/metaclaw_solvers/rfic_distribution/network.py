"""Declared-line Wilkinson tree: circuit analysis, not extracted physical layout."""
import math
import numpy as np
from metaclaw_solvers.rfic_inverse.coupling import (NetworkBlock, compose_networks,
    checked_solve, finite_array, frequencies)


def tree_topology():
    cells = []
    for level in range(4):
        for index in range(1 << level):
            cells.append({'id': f'div_l{level}_n{index}', 'level': level,
                'input': f'n{level}_{index}',
                'outputs': [f'n{level+1}_{2*index}', f'n{level+1}_{2*index+1}']})
    return {'cells': cells, 'input': 'n0_0',
            'outputs': [{'channel_id': f'ch_{i:02d}', 'node': f'n4_{i}'} for i in range(16)]}


def line_admittance(propagation_per_m, length_m, impedance_ohm):
    gamma = finite_array(propagation_per_m, ndim=1)
    if (not math.isfinite(length_m) or length_m <= 0 or
        not math.isfinite(impedance_ohm) or impedance_ohm <= 0 or np.any(gamma.real < 0)):
        raise ValueError('Passive finite positive line parameters required')
    gl = gamma * length_m
    if np.any(abs(np.sinh(gl)) < 1e-12):
        raise ValueError('Line Y is singular; use a wave-domain extraction at this length')
    diagonal = np.cosh(gl) / np.sinh(gl) / impedance_ohm
    mutual = -1 / np.sinh(gl) / impedance_ohm
    result = np.empty((len(gamma), 2, 2), dtype=complex)
    result[:, 0, 0] = result[:, 1, 1] = diagonal
    result[:, 0, 1] = result[:, 1, 0] = mutual
    return result


def solve_tree(frequency_hz, *, beta_per_m, alpha_per_m, arm_length_m,
               reference_ohm=50.0, arm_impedance_ohm=None, isolation_ohm=None):
    f = frequencies(frequency_hz)
    beta, alpha = np.asarray(beta_per_m, float), np.asarray(alpha_per_m, float)
    if (beta.shape != f.shape or alpha.shape != f.shape or not np.isfinite(beta).all()
        or not np.isfinite(alpha).all() or np.any(beta <= 0) or np.any(alpha < 0)):
        raise ValueError('Propagation data must cover every frequency without extrapolation')
    if not math.isfinite(reference_ohm) or reference_ohm <= 0:
        raise ValueError('Real positive port reference required')
    zarm = math.sqrt(2) * reference_ohm if arm_impedance_ohm is None else arm_impedance_ohm
    resistance = 2 * reference_ohm if isolation_ohm is None else isolation_ohm
    y = line_admittance(alpha + 1j * beta, arm_length_m, zarm)
    topology, blocks, elements = tree_topology(), [], []
    for cell in topology['cells']:
        for branch, out in enumerate(cell['outputs']):
            blocks.append(NetworkBlock(f'{cell["id"]}_arm{branch}',
                [(cell['input'], '0'), (out, '0')], 'Y', y, reference_ohm))
        elements.append({'id': f'{cell["id"]}_resistor', 'kind': 'R',
            'p': cell['outputs'][0], 'n': cell['outputs'][1], 'value': resistance})
    ports = [(topology['input'], '0')] + [(r['node'], '0') for r in topology['outputs']]
    network = compose_networks(f, blocks, elements, ports, reference_ohm=reference_ohm)
    network.update(topology=topology, isolation_elements=elements, reference_ohm=reference_ohm,
        evidence_domain='analytical', physical_qualified=False,
        approximations=['Declared uniform transmission lines; no bends, vias or inter-arm coupling.',
                        'Ideal lumped isolation resistors and a common ideal return.',
                        'No physical route or resistor extraction is included.'])
    return network


def loaded_tree(network, source_wave, source_reflection, load_reflections):
    s = finite_array(network['S'], ndim=3)
    count = len(s)
    loads = finite_array(load_reflections, ndim=2)
    source = finite_array(source_wave, ndim=1)
    gs = finite_array(source_reflection, ndim=1)
    if loads.shape != (count, 16) or source.shape != (count,) or gs.shape != (count,):
        raise ValueError('Source and sixteen loads must cover the full frequency basis')
    if np.any(abs(gs) >= 1):
        raise ValueError('Available power requires a passive source')
    incident, reflected, dissipation, conditions, residuals = [], [], [], [], []
    for k in range(count):
        reflection = np.r_[gs[k], loads[k]]
        excitation = np.zeros((17, 1), complex)
        excitation[0, 0] = source[k]
        a, condition, residual = checked_solve(np.eye(17) - reflection[:, None]*s[k], excitation)
        a = a[:, 0]
        b = s[k] @ a
        voltage = network['node_voltage_basis_rms_V'][k] @ a
        nodes = dict(zip(network['node_order'], voltage))
        dissipation.append({r['id']: float(abs(nodes[r['p']] - nodes[r['n']])**2/r['value'])
                            for r in network['isolation_elements']})
        incident.append(a); reflected.append(b); conditions.append(condition); residuals.append(residual)
    a, b = np.asarray(incident), np.asarray(reflected)
    return {'incident_sqrt_w': a, 'outgoing_sqrt_w': b,
            'net_into_tree_w': np.sum(abs(a)**2 - abs(b)**2, axis=1),
            'delivered_load_w': abs(b[:, 1:])**2 - abs(a[:, 1:])**2,
            'source_available_w': abs(source)**2/(1-abs(gs)**2),
            'isolation_dissipation_w': dissipation,
            'condition': conditions, 'normalized_residual': residuals}
