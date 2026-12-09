"""Physical60 metal/via DC reduction and unchanged native PDK bias.

The shared semiconductor BN fixture remains explicitly conditional. These DC
resistors describe only the actual EM-owned metal and vias; they never replace
the microwave Maxwell network. No RF readiness is granted by this module.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier.native_boundary import execute_native
from .contract60 import validate_scene
from .dc_spreading import _box, compare_refinement
from .design60 import compile_candidate60
from .technology60 import validate_operating_point


def physical_electrodes(scene):
    """Use actual compact pin volumes and actual external conductor end faces."""
    validate_scene(scene)
    layers = {row['id']: row for row in scene['layout']['layers']}
    pins = {row['node']: row for row in scene['layout']['physical_pins']}
    bodies = {row['object_id']: row for row in scene['numerical_geometry']['conductors']}
    result = []
    for name in scene['partition']['contacts']:
        pin = pins[name]
        layer = layers[f"gds:{pin['layer']}:0"]
        x0, y0, x1, y1 = pin['bounds_um']
        box = [x0, y0, layer['z_min_um'], x1, y1,
               layer['z_min_um'] + layer['thickness_um']]
        result.append(dict(id=name, boxes_um=[box],
            evidence='Source compact pin volume, equipotential only at this DC interface'))
    for name, object_id, axis, position in (
        ('RF_IN', 'INPUT_PAD_STACK/2', None, None),
        ('RF_OUT', 'OUTPUT_PAD_0', 0, 230.),
        ('VBIAS', 'BASE_BIAS_FEED_4', 0, 15.),
        ('VCC', 'COLLECTOR_BIAS_FEED_4', 0, 225.),
        ('RETURN_PAD', 'RETURN_PAD_0', 1, 10.),
    ):
        box = _box(bodies[object_id]).tolist()
        if axis is not None:
            if position not in (box[axis], box[axis+3]):
                raise ValueError('External DC electrode is not a conductor end face')
            box[axis] = box[axis+3] = position
        result.append(dict(id=name, boxes_um=[box],
            evidence=('Actual external TopMetal2 landing, equipotential fixture' if axis is None
                      else 'Actual full external conductor end face')))
    return result


def access_regions(scene, step_um):
    """Refine current crowding at both ends of each actual compact access."""
    if type(step_um) not in (int, float) or not math.isfinite(step_um) or step_um <= 0:
        raise ValueError('Positive finite local refinement step required')
    result = []
    for body in scene['numerical_geometry']['conductors']:
        if body['object_id'] not in ('BASE_CONTACT_0', 'COLLECTOR_CONTACT_0'):
            continue
        b = _box(body)
        for x in (b[0], b[3]):
            result.append(dict(bounds_um=[float(x-.5), float(b[1]-.3), float(b[2]),
                float(x+.5), float(b[4]+.3), float(b[5])], max_step_um=float(step_um)))
    if len(result) != 4:
        raise ValueError('Actual base and collector access geometry required')
    return result


def validate_reduction(scene, reduction):
    """Bind the refined terminal matrix to the exact branches sent to SPICE."""
    electrodes = physical_electrodes(scene)
    names = [row['id'] for row in electrodes]
    expected = dict(conductors=scene['numerical_geometry']['conductors'], electrodes=electrodes)
    if reduction.get('geometry_input') != expected:
        raise ValueError('Candidate DC conductors or electrodes differ')
    if reduction.get('terminals') != names:
        raise ValueError('DC terminal basis differs')
    value = reduction.get('G_S')
    if np.iscomplexobj(value):
        raise ValueError('DC conductance must be real')
    g = np.asarray(value, float)
    if g.shape != (len(names), len(names)) or not np.isfinite(g).all():
        raise ValueError('Complete finite DC conductance matrix required')
    stamped = np.zeros_like(g); seen = set(); index = {n: k for k, n in enumerate(names)}
    branches = reduction.get('dc_branches')
    if not isinstance(branches, list) or not branches:
        raise ValueError('Complete geometry-derived DC branches required')
    for branch in branches:
        p, n, resistance = branch.get('p'), branch.get('n'), branch.get('value')
        if (branch.get('kind') != 'R' or p not in index or n not in index or p == n
                or type(resistance) not in (int, float) or not math.isfinite(resistance) or resistance <= 0
                or branch.get('method') != 'qualified_static_conduction'):
            raise ValueError('Invalid geometry-derived DC branch')
        pair = tuple(sorted((p, n)))
        if pair in seen: raise ValueError('Duplicate DC terminal edge')
        seen.add(pair)
        t = np.zeros(len(names)); t[index[p]] = 1; t[index[n]] = -1
        stamped += np.outer(t, t)/resistance
    scale = max(float(np.linalg.norm(g, np.inf)), np.finfo(float).tiny)
    if np.linalg.norm(stamped-g, np.inf)/scale > 1e-12:
        raise ValueError('Stamped DC branches differ from the refined conductance matrix')
    return reduction


def admit_metal_reduction(scene, coarse, fine):
    expected = dict(conductors=scene['numerical_geometry']['conductors'],
                    electrodes=physical_electrodes(scene))
    for item in (coarse, fine):
        validate_reduction(scene, item)
        if item.get('geometry_input') != expected:
            raise ValueError('DC reduction is not bound to this exact geometry and electrodes')
        if item.get('terminals') != [r['id'] for r in expected['electrodes']]:
            raise ValueError('DC terminal basis differs')
    old, new = coarse['mesh'], fine['mesh']
    before = {tuple(r['bounds_um']): r['max_step_um'] for r in old['refinement_regions_um']}
    after = {tuple(r['bounds_um']): r['max_step_um'] for r in new['refinement_regions_um']}
    if (new['max_step_um'] > old['max_step_um'] or set(before) != set(after)
            or any(after[b] > before[b] for b in before)
            or not (new['max_step_um'] < old['max_step_um'] or any(after[b] < before[b] for b in before))):
        raise ValueError('A strictly finer DC mesh without coarsening is required')
    check = compare_refinement(coarse, fine, terminal_relative_tolerance=.01)
    if not check['passed']:
        raise ValueError('Actual DC metal refinement exceeds the fixed one-percent bounds')
    return check


def tap_resistance_ohm(width_m, length_m):
    """Pinned PDK CbTapCalc: parallel area/perimeter conductance, no fitting.

    sg13g2_tech.json: ptap1_raspec=0.980n ohm*m^2 and
    ptap1_rpspec=0.980m ohm*m. Native ptap1 ignores w/l for R.
    """
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
           for x in (width_m, length_m)):
        raise ValueError('Positive actual tap dimensions required')
    return 1. / (width_m*length_m/.980e-9 + 2*(width_m+length_m)/.980e-3)


def native_operating_point(scene, devices):
    """Apply limits to actual terminal data and the candidate's emitter count."""
    device=next(d for d in scene['partition']['devices'] if d['id']=='Q1')
    q=devices['Q1'];volts=q['terminal_voltages_V']
    op=dict(vbe_V=volts['B']-volts['E'],vce_V=volts['C']-volts['E'],
            collector_current_A=q['terminal_currents_into_A']['C'],temperature_C=q['temperature_C'])
    try:
        validate_operating_point(op,nx=device['parameters']['Nx']);violations=[]
    except ValueError as exc:violations=[str(exc)]
    return op,violations


def compile_dc_deck(scene, reduction):
    """Closed physical60 topology only; zero-volt sensors retain every current."""
    validate_scene(scene)
    expected_devices = compile_candidate60(scene['parameters'])['partition']['devices']
    if scene['partition']['devices'] != expected_devices:
        raise ValueError('Physical60 native device partition differs from the reviewed compiler')
    validate_reduction(scene, reduction)
    expected = dict(conductors=scene['numerical_geometry']['conductors'], electrodes=physical_electrodes(scene))
    if reduction.get('geometry_input') != expected:
        raise ValueError('Candidate DC conductors or electrodes differ')
    lines = ['Physical60 actual metal/via DC plus unchanged native compact devices',
        '.lib "models/cornerHBT.lib" hbt_typ', '.lib "models/cornerRES.lib" res_typ',
        '.lib "models/cornerCAP.lib" cap_typ', '.temp 27',
        '.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200']
    branch_nodes = {r['id'] for r in expected['electrodes']}
    for index, branch in enumerate(reduction['dc_branches']):
        if (branch['kind'] != 'R' or branch['p'] not in branch_nodes or branch['n'] not in branch_nodes
                or branch['p'] == branch['n'] or not math.isfinite(branch['value']) or branch['value'] <= 0
                or branch['method'] != 'qualified_static_conduction'):
            raise ValueError('Invalid geometry-derived DC branch')
        lines.append(f'RDC{index} {branch["p"]} {branch["n"]} {branch["value"]:.17g}')
    orders = {'npn13G2': ['C', 'B', 'E', 'BN'], 'cap_rfcmim': ['PLUS', 'MINUS', 'TIE'],
              'rhigh': ['PLUS0', 'MINUS0', 'BN'], 'ptap1': ['TIE', 'SUB']}
    for device in scene['partition']['devices']:
        model, identifier, p = device['model'], device['id'], device['parameters']
        local = []
        for terminal in orders[model]:
            node = device['terminals'][terminal]
            inner = 'I_' + identifier + '_' + terminal
            lines.append(f'VS_{identifier}_{terminal} {node} {inner} 0')
            local.append(inner)
        if model == 'npn13G2':
            args = f'Nx={p["Nx"]} Ny={p["Ny"]} selft={p["selft"]} dtemp=0'
        else:
            args = f'w={p["w_m"]:.17g} l={p["l_m"]:.17g}'
            if model == 'cap_rfcmim': args += f' wfeed={p["wfeed_m"]:.17g}'
            elif model == 'rhigh': args += f' b={p["b"]}'
            else: args += f' R={tap_resistance_ohm(p["w_m"], p["l_m"]):.17g}'
        lines.append(f'X{identifier} {" ".join(local)} {model} {args}')
    lines += ['VRETURN RETURN_PAD 0 0',
        f'VVCC VCC RETURN_PAD {scene["bias"]["collector_supply_V"]:.17g}',
        f'VVBIAS VBIAS RETURN_PAD {scene["bias"]["base_bias_supply_V"]:.17g}',
        'RPORT1 RF_IN RETURN_PAD 50', 'RPORT2 RF_OUT RETURN_PAD 50',
        '.control', 'pre_osdi models/r3_cmc.osdi', 'set filetype=ascii', 'set numdgt=17',
        'op', 'write op.raw all', 'quit', '.endc', '.end', '']
    return '\n'.join(lines)


def run_native_bias(scene, reduction, run_dir, *, ledger, timeout_seconds=60):
    root = Path(run_dir)
    solver = execute_native(compile_dc_deck(scene, reduction), root, ledger=ledger,
        case='physical60_candidate_DC', resources=dict(dc_points=1, source_rhs=0, frequencies_Hz=[]),
        timeout_seconds=timeout_seconds, family='native_bias', compact_models=True)
    raw = parse_raw(root/'op.raw')
    scalar = lambda key: float(raw[key.lower()][0].real)
    nodes = {r['id'] for r in physical_electrodes(scene)} | {'BN'}
    potentials = {node: scalar(f'v({node})') for node in nodes}
    devices = {}
    for device in scene['partition']['devices']:
        identifier, terminals = device['id'], device['terminals']
        point = dict(terminal_voltages_V={t: potentials[n] for t, n in terminals.items()},
            terminal_currents_into_A={t: scalar(f'i(vs_{identifier}_{t})') for t in terminals},
            temperature_C=27.+scalar('v(xq1.t)') if identifier == 'Q1' else 27.)
        point['terminal_KCL_residual_A'] = abs(sum(point['terminal_currents_into_A'].values()))
        devices[identifier] = point
    op,violations=native_operating_point(scene,devices)
    supplies = {name: dict(voltage_V=potentials[name]-potentials['RETURN_PAD'],
        current_into_source_A=scalar('i(v'+name+')')) for name in ('VCC', 'VBIAS')}
    total = sum(-v['voltage_V']*v['current_into_source_A'] for v in supplies.values())
    result = dict(schema='metahz.rfic60-conditional-physical-dc/1', solver=solver,
        candidate_id=scene['candidate_id'], geometry_input=deepcopy(reduction['geometry_input']),
        parameters=deepcopy(scene['parameters']), bias=deepcopy(scene['bias']),
        node_voltages_V=potentials, devices=devices, operating_point=op,
        operating_point_violations=violations, supplies=supplies, total_supply_power_W=total,
        dc_power_target_pass=total <= .04, metal_dc_refinement_pass=False,
        status='diagnostic_bias_only_separate_refinement_and_substrate_admission_required',
        semiconductor_bulk_qualified=False,
        source_contact_deembedding_qualified=False, RF_evidence=False,
        substrate_fixture='Shared native BN between Q1, RSTAB and TAP, not grounded; external substrate spreading absent',
        tap_resistance_ohm=tap_resistance_ohm(2e-6, 2e-6),
        tap_resistance_source='Pinned utility_functions.py CbTapCalc and sg13g2_tech.json area/perimeter constants')
    yaml_io.write_yaml(root/'result.yaml', result, overwrite=False)
    return result
