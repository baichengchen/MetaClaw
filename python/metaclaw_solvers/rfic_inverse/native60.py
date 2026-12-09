"""Unchanged native compact responses at the physical60 DC terminal voltages.

This is characterization, not admission of the external semiconductor boundary.
Every compact device remains separate, including its full substrate terminal.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.native_boundary import execute_native
from .coupling import CONVENTION
from .dc60 import compile_dc_deck, physical_electrodes
from .technology60 import model_limits, validate_operating_point, PDK_REVISION

ORDERS = {'npn13G2': ['C', 'B', 'E', 'BN'], 'cap_rfcmim': ['PLUS', 'MINUS', 'TIE'],
          'rhigh': ['PLUS0', 'MINUS0', 'BN'], 'ptap1': ['TIE', 'SUB']}


def _frequencies(values):
    f = np.asarray(values, float)
    lo, hi = model_limits()['measured_frequency_coverage_Hz']
    if (f.ndim != 1 or not len(f) or not np.isfinite(f).all() or not (np.diff(f) > 0).all()
            or f[0] < lo or f[-1] > hi):
        raise ValueError('Ordered native frequencies within reviewed 0.1–65 GHz coverage required')
    return f


def _binding(scene, reduction, dc, *, pdk_root=None):
    if dc.get('schema') == 'metahz.rfic60-conditional-finite-cap-bias-native/1':
        from .conditional_native_bias60 import validate_native_point
        # Numerical admission reopens the original26-contact native point.
        # Runtime/model provenance remains an independent execution obligation;
        # this branch alone never grants physical search eligibility.
        return validate_native_point(scene, reduction, dc, pdk_root=pdk_root)
    if dc.get('schema')=='metahz.rfic60-separated-bulk-dc/1':
        from .dc_interface60 import validate_native_point
        return validate_native_point(scene,reduction,dc)
    deck = compile_dc_deck(scene, reduction)
    expected = dict(conductors=scene['numerical_geometry']['conductors'], electrodes=physical_electrodes(scene))
    if (dc.get('schema') != 'metahz.rfic60-conditional-physical-dc/1'
            or dc.get('geometry_input') != expected or dc.get('candidate_id') != scene['candidate_id']
            or dc.get('parameters') != scene['parameters'] or dc.get('bias') != scene['bias']
            or dc.get('operating_point_violations') != []
            or dc.get('solver', {}).get('native_executed') is not True
            or set(dc.get('devices', {})) != {d['id'] for d in scene['partition']['devices']}):
        raise ValueError('Matching actual native physical DC characterization required')
    node_names = set(reduction['terminals']) | {
        node for device in scene['partition']['devices'] for node in device['terminals'].values()}
    potentials = dc.get('node_voltages_V', {})
    if (not isinstance(potentials, dict) or set(potentials) != node_names
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
                       for v in potentials.values())):
        raise ValueError('Every finite canonical DC node voltage is required')
    for node, field in (('VCC', 'collector_supply_V'), ('VBIAS', 'base_bias_supply_V')):
        if abs(potentials[node] - potentials['RETURN_PAD'] - scene['bias'][field]) > 1e-10:
            raise ValueError('Actual DC supply difference does not match frozen bias')
    for d in scene['partition']['devices']:
        p = dc['devices'][d['id']]
        for key in ('terminal_voltages_V', 'terminal_currents_into_A'):
            if (not isinstance(p.get(key), dict) or set(p[key]) != set(d['terminals'])
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
                               for v in p[key].values())):
                raise ValueError('Every finite native DC terminal is required')
        if (not isinstance(p.get('temperature_C'), (int, float))
                or isinstance(p['temperature_C'], bool) or not np.isfinite(p['temperature_C'])):
            raise ValueError('Native device temperature required')
        if abs(sum(p['terminal_currents_into_A'].values())) > 1e-10:
            raise ValueError('Native DC compact terminal KCL failed')
        for terminal, node in d['terminals'].items():
            if abs(p['terminal_voltages_V'][terminal] - potentials[node]) > 1e-10:
                raise ValueError('Native DC compact voltage differs from its canonical node')
        if d['model'] == 'npn13G2':
            voltage = p['terminal_voltages_V']
            actual = validate_operating_point(dict(
                vbe_V=float(voltage['B'] - voltage['E']),
                vce_V=float(voltage['C'] - voltage['E']),
                collector_current_A=float(p['terminal_currents_into_A']['C']),
                temperature_C=float(p['temperature_C'])), nx=d['parameters']['Nx'])
            reported = dc.get('operating_point')
            if (not isinstance(reported, dict) or set(reported) != set(actual)
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
                               for v in reported.values())
                    or any(abs(reported[key] - value) > 1e-10 for key, value in actual.items())):
                raise ValueError('Declared operating point differs from actual native terminal data')
    return deck


def compile_deck(scene, reduction, dc, frequencies_hz, *, pdk_root=None):
    """Reuse the reviewed exact native model statements; replace external DC by clamps."""
    dc_deck = _binding(scene, reduction, dc, pdk_root=pdk_root)
    f = _frequencies(frequencies_hz)
    lines = ['Physical60 separate unchanged compact devices at retained physical DC']
    lines += [line for line in dc_deck.splitlines() if line.startswith(('.lib ', '.temp ', '.options ', 'X'))]
    sources = []
    for d in scene['partition']['devices']:
        for t in ORDERS[d['model']]:
            name = f'VC_{d["id"]}_{t}'
            sources.append(name)
            value = dc['devices'][d['id']]['terminal_voltages_V'][t]
            lines.append(f'{name} I_{d["id"]}_{t} 0 DC {value:.17g} AC 0')
    lines += ['.control', 'pre_osdi models/r3_cmc.osdi', 'set filetype=ascii', 'set numdgt=17',
              'op', 'write op.raw all']
    regular = len(f) > 1 and np.allclose(f, np.linspace(f[0], f[-1], len(f)), rtol=1e-13, atol=1e-5)
    for d in scene['partition']['devices']:
        order = ORDERS[d['model']]
        vectors = ' '.join(f'v(I_{d["id"]}_{t}) i(VC_{d["id"]}_{t})' for t in order)
        for col, t in enumerate(order):
            active = f'VC_{d["id"]}_{t}'
            lines += [f'alter @{s}[acmag] = {int(s == active)}' for s in sources]
            if regular:
                lines += [f'ac lin {len(f)} {f[0]:.17g} {f[-1]:.17g}',
                          f'write ac_{d["id"]}_{col}.raw {vectors}', 'destroy $curplot']
            else:
                for fi, freq in enumerate(f):
                    lines += [f'ac lin 1 {freq:.17g} {freq:.17g}',
                              f'write ac_{d["id"]}_{col}_{fi}.raw {vectors}', 'destroy $curplot']
    return '\n'.join(lines + ['quit', '.endc', '.end', '']), regular


def verify_basis(voltage, current, *, relative_tolerance=1e-7):
    """Original independent terminal measurements, before any local reference reduction."""
    v, y = np.asarray(voltage, complex), np.asarray(current, complex)
    if (v.ndim != 3 or v.shape != y.shape or v.shape[1] != v.shape[2] or not len(v)
            or not np.isfinite(v).all() or not np.isfinite(y).all()
            or not np.allclose(v, np.eye(v.shape[1])[None], rtol=0, atol=1e-12)):
        raise ValueError('Complete independent native voltage/current basis required')
    scale = np.maximum(np.linalg.norm(y, axis=(1, 2)), np.finfo(float).tiny)
    kcl = np.linalg.norm(y.sum(axis=1), axis=1) / scale
    gauge = np.linalg.norm(y.sum(axis=2), axis=1) / scale
    if (not np.isfinite(scale).all() or not np.isfinite(kcl).all()
            or not np.isfinite(gauge).all() or np.max(kcl) > relative_tolerance
            or np.max(gauge) > relative_tolerance):
        raise ValueError('Native full-terminal KCL or voltage gauge failed')
    return dict(maximum_relative_KCL=float(max(kcl)), maximum_relative_gauge=float(max(gauge)))


def read_ac_raw(path, *, expected_vectors, points, max_raw_bytes=32*2**20):
    """Bounded original complex AC plot, preserving every vector and index.

    The generic amplifier reader predates this full-terminal contract. In
    particular a repeated vector must not overwrite another observation, and
    a wrong plot or discarded complex component cannot prove characterization.
    """
    if type(points) is not int or not 1 <= points <= 65536:
        raise ValueError('Bounded exact AC point count required')
    expected = tuple(name.lower() for name in expected_vectors)
    if (not 1 <= len(expected) <= 64 or len(expected) != len(set(expected))
            or 'frequency' not in expected):
        raise ValueError('Complete distinct expected AC vector roster required')
    if type(max_raw_bytes) is not int or not 0 < max_raw_bytes <= 32*2**20:
        raise ValueError('Bounded native AC byte allocation required')
    with Path(path).open('rb') as stream:
        raw = stream.read(max_raw_bytes + 1)
    if len(raw) > max_raw_bytes:
        raise MemoryError('Native AC raw byte admission')
    lines = raw.decode('ascii').splitlines()
    if lines.count('Variables:') != 1 or lines.count('Values:') != 1:
        raise ValueError('Unique native AC sections required')
    vi, xi = lines.index('Variables:'), lines.index('Values:')
    header = {}
    for line in lines[:vi]:
        if ':' not in line:
            raise ValueError('Native AC header field required')
        key, value = (part.strip() for part in line.split(':', 1))
        if key in header:
            raise ValueError('Repeated native AC header key')
        header[key] = value
    nv = len(expected)
    if (header.get('Plotname') != 'AC Analysis' or header.get('Flags') != 'complex'
            or header.get('No. Variables') != str(nv) or header.get('No. Points') != str(points)
            or xi != vi + nv + 1):
        raise ValueError('Exact complete complex native AC plot required')
    names = []
    for index, line in enumerate(lines[vi+1:xi]):
        parts = line.split()
        if len(parts) != 3 or parts[0] != str(index):
            raise ValueError('Sequential native AC variable table required')
        names.append(parts[1].lower())
    if len(set(names)) != nv or set(names) != set(expected):
        raise ValueError('Original distinct native AC vector roster differs')
    values = [line.split() for line in lines[xi+1:] if line.strip()]
    if len(values) != points * nv:
        raise ValueError('Complete native AC values required')
    data = np.empty((points, nv), dtype=complex)
    for p in range(points):
        for n in range(nv):
            parts = values[p*nv+n]
            if n == 0:
                if len(parts) != 2 or parts[0] != str(p):
                    raise ValueError('Sequential native AC point index required')
                parts = parts[1:]
            if len(parts) != 1 or len(parts[0].split(',')) != 2:
                raise ValueError('One complete complex native AC scalar required')
            real, imaginary = map(float, parts[0].split(','))
            data[p, n] = complex(real, imaginary)
    if not np.isfinite(data).all():
        raise ValueError('Finite native AC values required')
    return {name: data[:, n] for n, name in enumerate(names)}


def readback(scene, reduction, dc, frequencies_hz, run_dir, *, regular, pdk_root=None):
    from .conditional_native_bias60 import read_op_raw
    _binding(scene, reduction, dc, pdk_root=pdk_root)
    f, root = _frequencies(frequencies_hz), Path(run_dir)
    expected_deck, expected_regular = compile_deck(scene, reduction, dc, f, pdk_root=pdk_root)
    if (regular is not expected_regular or not (root/'circuit.cir').is_file()
            or (root/'circuit.cir').read_text(encoding='ascii') != expected_deck):
        raise ValueError('Retained native deck differs from the exact device/DC/frequency request')
    # Characterization has one real operating point. Do not discard duplicate
    # vectors, additional points or imaginary components through a loose parser.
    op = read_op_raw(root/'op.raw')
    results = []
    for d in scene['partition']['devices']:
        identifier, order = d['id'], ORDERS[d['model']]
        point = dc['devices'][identifier]
        volts = {t: op[f'v(i_{identifier}_{t})'.lower()] for t in order}
        currents = {t: -op[f'i(vc_{identifier}_{t})'.lower()] for t in order}
        temperature = 27. + op['v(xq1.t)'] if identifier == 'Q1' else 27.
        verr = max(abs(volts[t] - point['terminal_voltages_V'][t]) for t in order)
        ierr = max(abs(currents[t] - point['terminal_currents_into_A'][t]) for t in order)
        terr = abs(temperature - point['temperature_C'])
        if verr > 1e-10 or ierr > 1e-10 or terr > 1e-5:
            raise ValueError(f'{identifier}: clamped native operating point differs from retained physical DC')
        v = np.zeros((len(f), len(order), len(order)), complex)
        i = np.zeros_like(v)
        vectors = ['frequency', *(name for t in order for name in
                   (f'v(i_{identifier}_{t})', f'i(vc_{identifier}_{t})'))]
        for col in range(len(order)):
            raws = [read_ac_raw(root/f'ac_{identifier}_{col}.raw', expected_vectors=vectors, points=len(f))] if regular else [
                read_ac_raw(root/f'ac_{identifier}_{col}_{fi}.raw', expected_vectors=vectors, points=1) for fi in range(len(f))]
            if any(r['frequency'].ndim != 1 or not np.isfinite(r['frequency']).all()
                   or np.any(r['frequency'].imag != 0) for r in raws):
                raise ValueError('Native frequency values must be finite and real')
            observed_f = np.concatenate([r['frequency'].real for r in raws])
            if observed_f.shape != f.shape or not np.allclose(observed_f, f, rtol=1e-12, atol=1e-5):
                raise ValueError('Native exact frequency roster differs; interpolation is not allowed')
            for row, t in enumerate(order):
                v[:, row, col] = np.concatenate([r[f'v(i_{identifier}_{t})'.lower()] for r in raws])
                i[:, row, col] = -np.concatenate([r[f'i(vc_{identifier}_{t})'.lower()] for r in raws])
        checks = verify_basis(v, i)
        results.append(dict(device_id=identifier, model=d['model'], parameters=deepcopy(d['parameters']),
            terminal_order=[t.lower() for t in order], frequencies_hz=f, Y_S=i.copy(), voltage_basis_rms_V=v,
            current_basis_into_rms_A=i, operating_point=deepcopy(point),
            DC_reproduction_errors=dict(voltage_V=verr, current_A=ierr, temperature_K=terr),
            convention=CONVENTION, current_direction='into_block', native_model_statements_unchanged=True,
            pdk_revision=PDK_REVISION, checks=checks, eligible_for_physical_RF_search=False))
    return results


def characterize(scene, reduction, dc, frequencies_hz, run_dir, *, ledger, timeout_seconds=60, pdk_root=None):
    deck, regular = compile_deck(scene, reduction, dc, frequencies_hz, pdk_root=pdk_root)
    root, f = Path(run_dir), _frequencies(frequencies_hz)
    count = sum(len(ORDERS[d['model']]) for d in scene['partition']['devices'])
    solver = execute_native(deck, root, ledger=ledger, case='physical60_all_native_compacts_at_actual_DC',
        resources=dict(dc_points=1, source_columns=count, frequencies_Hz=f.tolist()),
        timeout_seconds=timeout_seconds, family='native_linearization', compact_models=True)
    results = readback(scene, reduction, dc, f, root, regular=regular, pdk_root=pdk_root)
    arrays = {'frequencies_hz': f}
    summaries = []
    for r in results:
        # This execution path copied the admitted source libraries before launch.
        # A free-standing raw-file readback cannot establish their provenance.
        r['model_unchanged'] = True
        r['solver'] = deepcopy(solver)
        arrays.update({r['device_id']+'_'+key: r[key] for key in
                       ('Y_S', 'voltage_basis_rms_V', 'current_basis_into_rms_A')})
        summaries.append({k: v for k, v in r.items() if not isinstance(v, np.ndarray)})
    np.savez(root/'native-networks.npz', **arrays)
    summary = dict(schema='metahz.rfic60-native-device-characterization/1', solver=solver,
        candidate_id=scene['candidate_id'], frequency_count=len(f), frequencies_hz=f.tolist(),
        source_columns=count, source_dc=deepcopy(dc), devices=summaries,
        status='native_characterization_only_external_EM_and_contact_boundary_unqualified',
        physical_amplifier_result=False, physical_search_eligible=False)
    yaml_io.write_yaml(root/'summary.yaml', summary, overwrite=False)
    return summary, results
