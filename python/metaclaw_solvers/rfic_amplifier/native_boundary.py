"""Native four-terminal VBIC linearization for frequency-by-frequency coupling.

The active model is unchanged. A candidate DC network establishes terminal
voltages first; four independent native AC excitations recover every terminal
current, including emitter and substrate. Native launches use the campaign's
new shared ledger, never the historical amplifier demonstration allocation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import math
import os
import shutil
import subprocess
import time

import numpy as np
import psutil

from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_solvers.rfic_inverse.coupling import frequencies, measured_network, CONVENTION
from .circuit import parse_raw, native_version, _check_cancel, _kill_owned
from .source_model import admitted_models, native_executable, MODEL_ROOT, MODEL_REVISION
from .validation import model_limits

TERMINALS = ('c', 'b', 'e', 'bn')
REVISION = 'ihp-vbic-terminal-boundary-20260921-v1'


def snapshot_model_inputs(model_snapshot):
    """Captured model inputs in the dependency-root layout, never the live root.

    ``model_snapshot`` contains ``ngspice/*.lib``, ``LICENSE`` and
    ``academy/{input_matching.sch,LICENSE}`` copied at campaign creation. The
    same reviewed four-terminal VBIC interface check applies to the copy.
    """
    root = Path(model_snapshot)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError('Captured model snapshot directory is unavailable')
    libraries = sorted(p for p in (root/'ngspice').glob('*.lib') if p.is_file() and not p.is_symlink())
    names = {p.name for p in libraries}
    if 'cornerHBT.lib' not in names or 'sg13g2_hbt_mod.lib' not in names:
        raise FileNotFoundError('Captured model snapshot lacks the admitted HBT libraries')
    model = (root/'ngspice'/'sg13g2_hbt_mod.lib').read_text(encoding='latin1')
    if '.subckt npn13G2 c b e bn' not in model or 'level = 9' not in model:
        raise ValueError('Captured model no longer exposes the reviewed four-terminal VBIC interface')
    extras = [root/'LICENSE', root/'academy'/'input_matching.sch', root/'academy'/'LICENSE']
    if any(not p.is_file() or p.is_symlink() for p in extras):
        raise FileNotFoundError('Captured model snapshot lacks its license or Academy source')
    return tuple(libraries), root/'LICENSE', root/'academy'


def execute_native(deck, run_dir, *, ledger, case, resources, cancel_check=None, timeout_seconds=180,
                   family='qualification', compact_models=False, model_snapshot=None, execution_context=None):
    """Execute only internally compiled decks with source snapshots and limits.

    With ``model_snapshot`` the run-local ``models/`` copies come from that
    captured directory instead of the live dependency root; deck includes stay
    run-relative, so the consumed files are exactly those copies.
    """
    _check_cancel(cancel_check)
    if model_snapshot is not None and compact_models:
        raise ValueError('Captured VBIC snapshots do not cover the PDK passive bundle')
    exe = native_executable()
    if exe is None:
        raise FileNotFoundError('Admitted ngspice executable is unavailable')
    version = native_version() if execution_context is None else None
    if execution_context is None and not version.startswith('ngspice-'):
        raise RuntimeError('Executable did not identify itself as ngspice')
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root/'circuit.cir').exists():
        raise FileExistsError('Native boundary snapshots cannot be overwritten')
    if model_snapshot is None:
        libraries, license_path, academy = admitted_models(), MODEL_ROOT/'LICENSE', MODEL_ROOT/'academy'
    else:
        libraries, license_path, academy = snapshot_model_inputs(model_snapshot)
    model_dir = root/'models'
    model_dir.mkdir(exist_ok=False)
    for source in libraries:
        shutil.copyfile(source, model_dir/source.name)
    shutil.copyfile(license_path, model_dir/'LICENSE')
    if compact_models:
        bundle = Path(os.environ.get('METACLAW_RFIC_INVERSE_DEPENDENCIES', 'D:/MetaClaw/Dependencies/rfic-inverse'))/'ihp-20260921'
        needed = ('cornerCAP.lib', 'capacitors_mod.lib', 'cornerRES.lib', 'resistors_mod.lib', 'r3_cmc.osdi')
        if not all((bundle/'ngspice'/name).is_file() for name in needed):
            raise FileNotFoundError('Source-admitted PDK passive model bundle or native R3 OSDI unavailable')
        for source in (bundle/'ngspice').iterdir():
            if source.is_file() and (source.suffix in ('.lib', '.osdi') or source.name == 'ngspice-COPYING'):
                shutil.copyfile(source, model_dir/source.name)
    source_dir = root/'source'
    source_dir.mkdir()
    for name in ('input_matching.sch', 'LICENSE'):
        shutil.copyfile(academy/name, source_dir/name)
    (root/'circuit.cir').write_text(deck, encoding='ascii')
    env = dict(os.environ)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '2'
    args = [str(exe), '-n', '-b', '-o', 'native.log', 'circuit.cir']
    if execution_context is not None:
        from metaclaw_solvers.rfic_array.component_execution import NativeCompletionExecution
        if not isinstance(execution_context,NativeCompletionExecution) or execution_context.ledger is not ledger:
            raise ValueError('Typed original campaign execution context required')
        solver=execution_context.execute(args,root,env)
        log=(root/'native.log').read_text(encoding='utf-8',errors='replace')
        failures=('fatal error','unknown parameter','unrecognized parameter','unknown device','unknown model',
            'could not find a valid model','timestep too small','doanalyses:','error on line',
            'syntax error','no such vector','simulation interrupted')
        if any(term in log.lower() for term in failures):raise RuntimeError('Native boundary analysis failed')
        return solver
    allocation = ledger.allocation
    memory_limit = min(int(allocation['ram_bytes']), 4*1024**3)
    artifact_limit = min(int(allocation['bank_storage_bytes']), 256*1024**2)
    with ledger.run(family=family, case=case, engine='ngspice', timeout_seconds=timeout_seconds,
                    resources=dict(resources, native_launches=1, threads=2), heavy=False) as receipt:
        start = time.monotonic()
        receipt.update(engine_version=version, peak_rss_bytes=0, run_directory=str(root))
        with (root/'stdout.log').open('wb') as out, (root/'stderr.log').open('wb') as err:
            process = subprocess.Popen(args, cwd=root, env=env, stdout=out, stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            receipt['native_pid'] = process.pid
            try:
                while process.poll() is None:
                    _check_cancel(cancel_check)
                    if time.monotonic()-start > timeout_seconds:
                        raise TimeoutError('Native boundary timeout')
                    try:
                        owner = psutil.Process(process.pid)
                        memory = sum(p.memory_info().rss for p in [owner, *owner.children(recursive=True)] if p.is_running())
                    except psutil.NoSuchProcess:
                        memory = 0
                    receipt['peak_rss_bytes'] = max(receipt['peak_rss_bytes'], memory)
                    if memory > memory_limit:
                        raise MemoryError('Native boundary memory ceiling exceeded')
                    if sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) > artifact_limit:
                        raise RuntimeError('Native boundary artifact ceiling exceeded')
                    time.sleep(.02)
                receipt['exit_code'] = process.returncode
                _check_cancel(cancel_check)
            except BaseException:
                _kill_owned(process)
                receipt['exit_code'] = process.poll()
                raise
        log = (root/'native.log').read_text(encoding='utf-8', errors='replace') if (root/'native.log').exists() else ''
        failures = ('fatal error', 'unknown parameter', 'unrecognized parameter', 'unknown device', 'unknown model',
                    'could not find a valid model', 'timestep too small', 'doanalyses:', 'error on line',
                    'syntax error', 'no such vector', 'simulation interrupted')
        receipt['artifact_bytes'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        if process.returncode or any(x in log.lower() for x in failures):
            raise RuntimeError(f'Native boundary failed; inspect {root / "native.log"}')
        if receipt['artifact_bytes'] > artifact_limit:
            raise RuntimeError('Native boundary artifact ceiling exceeded')
    yaml_io.write_yaml(root/'native-receipt.yaml', receipt, overwrite=False)
    return {'engine': 'ngspice', 'version': version, 'receipt_id': receipt['id'], 'native_executed': True}


def _candidate_lines(spec, *, include_fixtures=True):
    from metaclaw_solvers.rfic_inverse.partition import compact_devices, external_fixtures, COMPACT_PORT_NODES, REVISION
    if spec.get('partition_revision') != REVISION or spec.get('devices') != compact_devices() or spec.get('fixtures') != external_fixtures():
        raise ValueError('Native compact topology or source geometry parameters differ from the frozen partition')
    if spec.get('compact_port_nodes') != list(COMPACT_PORT_NODES) or spec.get('temperature_C') != 27:
        raise ValueError('Native compact port order or temperature mismatch')
    lines = [_common(), '.lib "models/cornerRES.lib" res_typ', '.lib "models/cornerCAP.lib" cap_typ']
    for device in spec['devices']:
        p = device['parameters']
        args = ' '.join(device['terminals'])
        if device['model'] == 'npn13G2':
            lines.append(f'XQ {args} npn13G2 Nx=10')
        elif device['model'] == 'cap_rfcmim':
            lines.append(f'X{device["id"]} {args} cap_rfcmim w={p["w_m"]:.17g} l={p["l_m"]:.17g} wfeed={p["wfeed_m"]:.17g}')
        elif device['model'] == 'rhigh':
            lines.append(f'X{device["id"]} {args} rhigh w={p["w_m"]:.17g} l={p["l_m"]:.17g} b={p["b"]}')
        elif device['model'] == 'ptap1':
            lines.append(f'X{device["id"]} {args} ptap1 w={p["w_m"]:.17g} l={p["l_m"]:.17g} R={p["R_ohm"]:.17g}')
    if include_fixtures:
        for part in spec['fixtures']:
            lines.append(f'{part["id"]} {part["p"]} {part["n"]} {part["value"]:.17g}')
        for node, value in spec['supplies'].items():
            lines.append(f'V{node}_SOURCE {node} 0 {value:.17g}')
    return lines


def compile_candidate_dc_deck(spec, frequencies_Hz=()):
    """Candidate DC paths are used once; optional AC is a DC-R reference only."""
    from metaclaw_solvers.rfic_inverse.partition import native_spec
    checked = native_spec(spec['dc_branches'], collector_supply_V=spec['supplies']['VCC'], base_bias_supply_V=spec['supplies']['VBIAS'])
    if checked != spec:
        raise ValueError('Candidate native partition has unvalidated fields')
    lines = _candidate_lines(spec)
    for part in spec['dc_branches']:
        lines.append(f'R_{part["id"]} {part["p"]} {part["n"]} {part["value"]:.17g}')
    lines += ['RPORT1 EXC1 RF_IN 50', 'RPORT2 EXC2 RF_OUT 50',
              'VP0 EXC1 0 DC 0 AC 0', 'VP1 EXC2 0 DC 0 AC 0',
              '.control', 'pre_osdi models/r3_cmc.osdi', 'set filetype=ascii', 'set numdgt=17', 'op', 'write op.raw all']
    if len(frequencies_Hz):
        lines += _ac_commands(frequencies(frequencies_Hz), 2, source_prefix='VP', file_prefix='reference')
    return '\n'.join(lines+['quit', '.endc', '.end', ''])


def solve_candidate_dc(spec, run_dir, *, ledger, cancel_check=None, family='qualification', reference_frequencies_Hz=()):
    root = Path(run_dir)
    solver = execute_native(compile_candidate_dc_deck(spec, reference_frequencies_Hz), root, ledger=ledger,
        case='physical_candidate_PDK_DC', resources={'dc_points': 1, 'source_rhs': 2*len(reference_frequencies_Hz),
        'frequencies_Hz': list(reference_frequencies_Hz)}, cancel_check=cancel_check, family=family, compact_models=True)
    yaml_io.write_yaml(root/'partition.yaml', spec, overwrite=False)
    raw = parse_raw(root/'op.raw')
    v = {name: float(raw[f'v({name.lower()})'][0].real) for name in (*spec['compact_port_nodes'], 'BN')}
    supply_currents = {name: float(raw[f'i(v{name.lower()}_source)'][0].real) for name in spec['supplies']}
    supply_powers = {name: -spec['supplies'][name]*value for name, value in supply_currents.items()}
    # DC collector KCL: the only path into the device is its actual conductive access.
    ic = sum((v.get(part['p'], float(raw.get(f'v({part["p"].lower()})', [0])[0].real))-
              v.get(part['n'], float(raw.get(f'v({part["n"].lower()})', [0])[0].real)))/part['value']
             *(1 if part['n'] == 'C' else -1) for part in spec['dc_branches'] if 'C' in (part['p'], part['n']))
    temperature = 27+float(raw['v(xq.t)'][0].real)
    violations = model_limits(v['B']-v['E'], v['C']-v['E'], ic)
    if not -40 <= temperature <= 125:
        violations.append('Junction temperature outside model-valid -40..125 C')
    result = {'solver': solver, 'partition_revision': spec['partition_revision'], 'native_spec': deepcopy(spec), 'node_voltages_V': v,
        'terminal_voltages_V': {'c': v['C'], 'b': v['B'], 'e': v['E'], 'bn': v['BN']},
        'collector_current_A': ic, 'VBE_V': v['B']-v['E'], 'VCE_V': v['C']-v['E'], 'temperature_C': temperature,
        'supply_currents_A': supply_currents, 'supply_powers_delivered_W': supply_powers,
        'Pdc_total_W': sum(supply_powers.values()), 'violations': violations}
    yaml_io.write_yaml(root/'dc.yaml', result, overwrite=False)
    return result


def characterize_candidate_compact(spec, dc, frequencies_Hz, run_dir, *, ledger, cancel_check=None, family='qualification'):
    """Extract the native compact block, excluding EM paths and external fixtures.

    Clamps maintain all actual DC cut voltages. The unchanged compact substrate
    node and thermal dynamics remain internal; the emitter/TAP cuts are separate.
    This numerical extraction does not qualify the physical bulk partition.
    """
    if dc.get('partition_revision') != spec['partition_revision'] or dc.get('native_spec') != spec or dc.get('violations'):
        raise ValueError('Compatible valid candidate DC operating point required')
    f, root = frequencies(frequencies_Hz), Path(run_dir)
    ports = spec['compact_port_nodes']
    # External bias tees contain ideal DC-short inductors. Including those
    # alongside terminal voltage clamps makes a redundant ideal-source loop.
    # Their exact RLC equations remain outside this block in global MNA.
    lines = _candidate_lines(spec, include_fixtures=False)
    for index, node in enumerate(ports):
        value = float(dc['node_voltages_V'][node])
        if not math.isfinite(value):
            raise ValueError('Nonfinite candidate DC cut voltage')
        lines.append(f'VK{index} {node} 0 DC {value:.17g} AC 0')
    lines += ['.control', 'pre_osdi models/r3_cmc.osdi', 'set filetype=ascii', 'set numdgt=17', 'op', 'write op.raw all']
    lines += _ac_commands(f, len(ports), source_prefix='VK', file_prefix='compact')
    lines += ['quit', '.endc', '.end', '']
    solver = execute_native('\n'.join(lines), root, ledger=ledger, case='candidate_native_compact_network',
        resources={'frequencies_Hz': f.tolist(), 'source_rhs': len(f)*len(ports), 'dc_points': 1},
        cancel_check=cancel_check, family=family, compact_models=True)
    raw = parse_raw(root/'op.raw')
    # Same terminal voltages must reproduce the internal BN and self-heating state.
    bn_error = abs(float(raw['v(bn)'][0].real)-dc['node_voltages_V']['BN'])
    thermal_error = abs(27+float(raw['v(xq.t)'][0].real)-dc['temperature_C'])
    if bn_error > 1e-7 or thermal_error > 1e-5:
        raise ValueError('Clamped compact block does not reproduce its candidate operating point')
    y = np.zeros((len(f), len(ports), len(ports)), complex)
    voltage = np.zeros_like(y)
    for fi, target in enumerate(f):
        for col in range(len(ports)):
            sample = parse_raw(root/f'compact_{fi}_{col}.raw')
            if not np.isclose(sample['frequency'][0].real, target, rtol=1e-12, atol=0):
                raise ValueError('Compact block frequency binding failed')
            for row, node in enumerate(ports):
                y[fi, row, col] = -sample[f'i(vk{row})'][0]
                voltage[fi, row, col] = sample[f'v({node.lower()})'][0]
    if not np.allclose(voltage, np.eye(len(ports))[None], rtol=0, atol=1e-12):
        raise ValueError('Native compact terminal excitation basis is incomplete')
    np.savez(root/'compact-network.npz', frequencies_Hz=f, Y_S=y, voltage_basis_rms_V=voltage)
    yaml_io.write_yaml(root/'partition.yaml', spec, overwrite=False)
    result = {'schema': 'metahz.rfic-native-compact-network/1', 'solver': solver, 'partition_revision': spec['partition_revision'],
              'frequencies_Hz': f, 'port_nodes': ports, 'Y_S': y, 'convention': CONVENTION,
              'current_direction': 'into_block', 'dc': dc, 'BN_reproduction_error_V': bn_error,
              'thermal_reproduction_error_K': thermal_error}
    yaml_io.write_yaml(root/'summary.yaml', {key: value for key, value in result.items() if not isinstance(value, np.ndarray)}, overwrite=False)
    return result


def _common():
    return '''IHP unchanged VBIC native terminal-network characterization
.lib "models/cornerHBT.lib" hbt_typ
.temp 27
.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200
'''


def _ac_commands(freq, count, *, source_prefix='VT', file_prefix='terminal'):
    commands = []
    for col in range(count):
        for source in range(count):
            commands.append(f'alter @{source_prefix}{source}[acmag] = {int(source == col)}')
        for fi, f in enumerate(freq):
            commands += [f'ac lin 1 {f:.17g} {f:.17g}', f'write {file_prefix}_{fi}_{col}.raw all', 'destroy $curplot']
    return commands


def compile_terminal_deck(terminal_voltages_V, frequencies_Hz):
    freq = frequencies(frequencies_Hz)
    if set(terminal_voltages_V) != set(TERMINALS):
        raise ValueError('All four independent electrical terminal voltages required')
    v = {key: float(value) for key, value in terminal_voltages_V.items()}
    if not all(math.isfinite(x) for x in v.values()):
        raise ValueError('Nonfinite operating-point voltage')
    # The actual collector-current limit is checked after native DC execution.
    if not .65 <= v['b']-v['e'] <= .96 or not .4 <= v['c']-v['e'] <= 1.6:
        raise ValueError('Native boundary bias lies outside the admitted VBIC voltage range')
    lines = [_common(), 'XQ c b e bn npn13G2 Nx=10']
    lines += [f'VT{index} {name} 0 DC {v[name]:.17g} AC 0' for index, name in enumerate(TERMINALS)]
    lines += ['.control', 'set filetype=ascii', 'set numdgt=17', 'op', 'write op.raw all']
    lines += _ac_commands(freq, 4)
    lines += ['quit', '.endc', '.end', '']
    return '\n'.join(lines)


def _dc_values(raw, *, names=TERMINALS, source_prefix='vt', thermal='xq.t'):
    v = {name: float(raw[f'v({node})'][0].real) for name, node in zip(TERMINALS, names)}
    i = {name: -float(raw[f'i({source_prefix}{index})'][0].real) for index, name in enumerate(TERMINALS)}
    temperature = 27+float(raw[f'v({thermal})'][0].real)
    violations = model_limits(v['b']-v['e'], v['c']-v['e'], i['c'])
    if not -40 <= temperature <= 125:
        violations.append('Junction temperature outside model-valid -40..125 C')
    return {'terminal_voltages_V': v, 'terminal_currents_into_A': i, 'temperature_C': temperature,
            'VBE_V': v['b']-v['e'], 'VCE_V': v['c']-v['e'], 'violations': violations,
            'terminal_KCL_residual_A': float(abs(sum(i.values())))}


def characterize_terminal_network(terminal_voltages_V, frequencies_Hz, run_dir, *, ledger, cancel_check=None,
                                  model_snapshot=None):
    f = frequencies(frequencies_Hz)
    root = Path(run_dir)
    deck = compile_terminal_deck(terminal_voltages_V, f)
    # Optional captured model inputs; the default keeps the historical live-root binding.
    extra = {} if model_snapshot is None else {'model_snapshot': model_snapshot}
    solver = execute_native(deck, root, ledger=ledger, case='four_terminal_vbic_linearization',
        resources={'frequencies_Hz': f.tolist(), 'source_rhs': 4*len(f), 'dc_points': 1}, cancel_check=cancel_check,
        **extra)
    dc = _dc_values(parse_raw(root/'op.raw'))
    if dc['violations']:
        raise ValueError('Native active block violates its compact-model limits: '+str(dc['violations']))
    voltage = np.zeros((len(f), 4, 4), dtype=complex)
    current = np.zeros_like(voltage)
    for fi, target in enumerate(f):
        for col in range(4):
            raw = parse_raw(root/f'terminal_{fi}_{col}.raw')
            if not np.isclose(raw['frequency'][0].real, target, rtol=1e-12, atol=0):
                raise ValueError('Native active frequency differs from requested frequency')
            for row, name in enumerate(TERMINALS):
                voltage[fi, row, col] = raw[f'v({name})'][0]
                current[fi, row, col] = -raw[f'i(vt{row})'][0]
    if not np.allclose(voltage, np.eye(4)[None], rtol=0, atol=1e-12):
        raise ValueError('Native independent terminal-voltage basis is incomplete')
    # Do not force gauge/charge conservation by rewriting measured entries.
    gauge = np.linalg.norm(current.sum(axis=2), axis=1)/np.maximum(np.linalg.norm(current, axis=(1, 2)), 1e-30)
    kcl = np.linalg.norm(current.sum(axis=1), axis=1)/np.maximum(np.linalg.norm(current, axis=(1, 2)), 1e-30)
    if np.max(gauge) > 1e-7 or np.max(kcl) > 1e-7:
        raise ValueError('Native terminal response violates gauge or electrical KCL')
    result = {'schema': 'metahz.rfic-native-terminal-network/1', 'revision': REVISION,
        'model_revision': MODEL_REVISION, 'solver': solver, 'dc': dc, 'frequencies_Hz': f,
        'terminal_order': list(TERMINALS), 'Y_S': current, 'voltage_basis_rms_V': voltage,
        'current_basis_into_rms_A': current, 'gauge_residual': gauge, 'KCL_residual': kcl,
        'convention': CONVENTION, 'current_direction': 'into_block',
        'coverage': 'Unchanged four-terminal npn13G2 Nx=10, including native self-heating and internal substrate parasitics; external access excluded'}
    np.savez(root/'terminal-network.npz', frequencies_Hz=f, Y_S=current, voltage_basis_rms_V=voltage)
    yaml_io.write_yaml(root/'summary.yaml', {key: value for key, value in result.items() if not isinstance(value, np.ndarray)}, overwrite=False)
    return result


def reference_fixture(collector_supply_V=1.5, base_bias_supply_V=1.10):
    """Known realizable RLC qualification fixture; never a physical EM result."""
    if not 1.2 <= collector_supply_V <= 1.5 or not 1.05 <= base_bias_supply_V <= 1.15:
        raise ValueError('Reference bias outside admitted bounds')
    rc = 1/(2*math.pi*50e9*45e-15*13)
    rl = 2*math.pi*50e9*96e-12/13
    entries = [('RCQ', 'R', 'RF_IN', 'CIN', rc), ('CQ', 'C', 'CIN', 'MATCH', 45e-15),
               ('RLQ', 'R', 'MATCH', 'LIN', rl), ('LQ', 'L', 'LIN', 'VBIAS', 96e-12),
               ('R1', 'R', 'MATCH', 'BASE_FEED', 5000), ('C13', 'C', 'MATCH', 'BASE_FEED', 100e-15),
               ('L8', 'L', 'VCC', 'COLLECTOR_FEED', 1e-6), ('C12', 'C', 'COLLECTOR_FEED', 'RF_OUT', 1e-6),
               # Nonzero shared return and substrate paths make an accidental
               # two-terminal/ground reduction fail this independent comparison.
               ('RE', 'R', 'EMITTER', 'RETURN', .2), ('LE', 'L', 'RETURN', '0', 2e-12),
               ('RSUB', 'R', 'SUBSTRATE', '0', 10)]
    return {'elements': [dict(id=i, kind=k, p=p, n=n, value=float(v)) for i, k, p, n, v in entries],
            'supplies': {'VCC': float(collector_supply_V), 'VBIAS': float(base_bias_supply_V)},
            'terminal_nodes': {'c': 'COLLECTOR', 'b': 'BASE', 'e': 'EMITTER', 'bn': 'SUBSTRATE'},
            'external_ports': [('RF_IN', '0'), ('RF_OUT', '0')]}


def compile_reference_deck(fixture, frequencies_Hz):
    f = frequencies(frequencies_Hz)
    lines = [_common()]
    for part in fixture['elements']:
        lines.append(f'{part["id"]} {part["p"]} {part["n"]} {part["value"]:.17g}')
    lines += [f'VCC_SOURCE VCC 0 {fixture["supplies"]["VCC"]:.17g}',
              f'VBIAS_SOURCE VBIAS 0 {fixture["supplies"]["VBIAS"]:.17g}',
              'VT0 COLLECTOR_FEED COLLECTOR 0', 'VT1 BASE_FEED BASE 0',
              'XQ COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10',
              'RPORT1 EXC1 RF_IN 50', 'RPORT2 EXC2 RF_OUT 50',
              'VP0 EXC1 0 DC 0 AC 0', 'VP1 EXC2 0 DC 0 AC 0',
              '.control', 'set filetype=ascii', 'set numdgt=17', 'op', 'write op.raw all']
    lines += _ac_commands(f, 2, source_prefix='VP', file_prefix='reference')
    lines += ['quit', '.endc', '.end', '']
    return '\n'.join(lines)


def run_reference_fixture(fixture, frequencies_Hz, run_dir, *, ledger, cancel_check=None,
                          family='qualification', timeout_seconds=180,
                          case='direct_native_vbic_RLC_fixture', model_snapshot=None, execution_context=None):
    """One native DC + two-excitation AC launch; defaults keep the legacy study binding."""
    f, root = frequencies(frequencies_Hz), Path(run_dir)
    solver = execute_native(compile_reference_deck(fixture, f), root, ledger=ledger, case=case,
        resources={'frequencies_Hz': f.tolist(), 'source_rhs': 2*len(f), 'dc_points': 1},
        cancel_check=cancel_check, timeout_seconds=timeout_seconds, family=family,
        model_snapshot=model_snapshot,execution_context=execution_context)
    # Keep the historical key order so retained YAML captures are byte-stable.
    return {'solver': solver, **read_reference_response(fixture, f, root)}


def read_reference_response(fixture, frequencies_Hz, run_dir):
    """Parse retained direct-fixture raw output without discovering or launching ngspice."""
    f, root = frequencies(frequencies_Hz), Path(run_dir)
    raw = parse_raw(root/'op.raw')
    nodes = fixture['terminal_nodes']
    dc = {name: float(raw[f'v({node.lower()})'][0].real) for name, node in nodes.items()}
    voltage, current = np.zeros((len(f), 2, 2), complex), np.zeros((len(f), 2, 2), complex)
    for fi, target in enumerate(f):
        for col in range(2):
            data = parse_raw(root/f'reference_{fi}_{col}.raw')
            if not np.isclose(data['frequency'][0].real, target, rtol=1e-12, atol=0):
                raise ValueError('Direct-native frequency binding failed')
            for row, node in enumerate(('rf_in', 'rf_out')):
                voltage[fi, row, col] = data[f'v({node})'][0]
                current[fi, row, col] = -data[f'i(vp{row})'][0]
    supplies = {name: -float(raw[f'v({name.lower()})'][0].real)*float(raw[f'i({name.lower()}_source)'][0].real) for name in fixture['supplies']}
    return {'terminal_voltages_V': dc, 'S': measured_network(voltage, current)['S'],
            'supply_powers_delivered_W': supplies, 'Pdc_total_W': sum(supplies.values()),
            'voltage_basis_rms_V': voltage, 'current_basis_into_rms_A': current}


def qualify_composition(run_dir, *, ledger, biases=((1.5, 1.10), (1.3, 1.08)), cancel_check=None):
    """Four actual launches: full native and isolated active block at two biases."""
    from metaclaw_solvers.rfic_inverse.coupling import NetworkBlock, compose_networks
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    f = np.array([48e9, 49e9, 50e9, 51e9, 52e9])
    results = []
    for index, (vcc, bias) in enumerate(biases):
        fixture = reference_fixture(vcc, bias)
        direct = run_reference_fixture(fixture, f, root/f'bias{index}-full-native', ledger=ledger, cancel_check=cancel_check)
        active = characterize_terminal_network(direct['terminal_voltages_V'], f, root/f'bias{index}-active', ledger=ledger, cancel_check=cancel_check)
        parts = deepcopy(fixture['elements'])
        for name in ('VCC', 'VBIAS'):
            parts.append(dict(id=name+'_SOURCE', kind='V', p=name, n='0', value=0))
        parts += [dict(id='VC', kind='V', p='COLLECTOR_FEED', n='COLLECTOR', value=0),
                  dict(id='VB', kind='V', p='BASE_FEED', n='BASE', value=0)]
        ports = [(fixture['terminal_nodes'][t], '0') for t in TERMINALS]
        coupled = compose_networks(f, [NetworkBlock('npn13G3', ports, 'Y', active['Y_S'])], parts, fixture['external_ports'])
        error = float(np.linalg.norm(coupled['S']-direct['S'])/max(np.linalg.norm(direct['S']), 1e-15))
        item = {'collector_supply_V': vcc, 'base_bias_supply_V': bias, 'complete_S_relative_error': error,
                'max_absolute_complex_S_error': float(np.max(abs(coupled['S']-direct['S']))),
                'maximum_MNA_residual': float(np.max(coupled['normalized_residual'])),
                'maximum_scaled_condition': float(np.max(coupled['equilibrated_condition'])),
                'dc': active['dc'], 'Pdc_total_W': direct['Pdc_total_W'], 'passed': error <= 1e-6}
        np.savez(root/f'bias{index}-comparison.npz', frequencies_Hz=f, direct_S=direct['S'], coupled_S=coupled['S'], active_Y_S=active['Y_S'])
        results.append(item)
        yaml_io.write_yaml(root/'qualification.yaml', {'schema': 'metahz.rfic-native-composition-qualification/1',
            'tolerance_relative': 1e-6, 'frequencies_Hz': f.tolist(), 'phase_convention': CONVENTION,
            'biases': results, 'passed': len(results) == len(biases) and all(r['passed'] for r in results),
            'scope': 'Independent directly executed native RLC+unchanged VBIC versus native four-terminal block in augmented MNA; not physical EM qualification'}, overwrite=True)
        if not item['passed']:
            raise ValueError('Native composition reference failed the frozen 1e-6 tolerance')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = qualify_composition(Path(args.out), ledger=CampaignLedger(args.campaign_root))
    print('Native full-terminal composition: '+str(len(result))+' bias comparisons passed')


if __name__ == '__main__':
    main()
