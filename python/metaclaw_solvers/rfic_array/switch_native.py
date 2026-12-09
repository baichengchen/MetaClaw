"""IHP PSP switch characterization with an immutable, finite native boundary.

Only ``evaluate`` launches ngspice. Device geometry enters the unchanged PDK
subcircuit; RF mode uses its non-quasi-static PSP model. Lines and gate bias
resistors in the phase-cell bench remain declared circuit fixtures, not EM.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import psutil

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw, _check_cancel, _kill_owned, native_version
from metaclaw_solvers.rfic_amplifier.source_model import native_executable
from . import phase_cell, records

FAMILY = 'array_switch'
REVISION = 'ihp-psp-switch-20261002-v1'
MODEL_FILES = ('cornerMOSlv.lib', 'sg13g2_moslv_mod.lib', 'sg13g2_moslv_parm.lib')
OSDI_FILES = ('psp103.osdi', 'psp103_nqs.osdi')
TIMEOUT_SECONDS = 120


def validate(request):
    value = deepcopy(request)
    if not isinstance(value, dict) or set(value) != {'architecture', 'design_revision_id', 'component_id',
                                                     'kind', 'parameters', 'frequencies_hz', 'state'}:
        raise ValueError('Closed switch request fields required')
    if value['architecture'] not in records.ARCHITECTURES:
        raise ValueError('Unknown architecture')
    for name in ('design_revision_id', 'component_id'):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f'{name} required')
    if value['kind'] not in ('device', 'phase_cell'):
        raise ValueError('kind must be device or phase_cell')
    if type(value['state']) is not int or value['state'] not in (0, 1):
        raise ValueError('state must be 0 or 1')
    value['frequencies_hz'] = records.frequencies(value['frequencies_hz'], maximum=32)
    if any(not 59e9 <= f <= 61e9 for f in value['frequencies_hz']):
        raise ValueError('Exploratory coverage is limited to 59-61 GHz, not a model validation domain')
    p = value['parameters']
    common = {'gate_high_v', 'gate_resistance_ohm'}
    if value['kind'] == 'device':
        if set(p) != common | {'width_um', 'gate_length_um', 'fingers'}:
            raise ValueError('Closed native device parameters required')
        if type(p['fingers']) is not int or not 1 <= p['fingers'] <= 40:
            raise ValueError('fingers outside admitted 1-40 range')
        p['width_um'] = records.number(p['width_um'], 'width_um', low=.15, high=400)
        if not .15 <= p['width_um'] / p['fingers'] <= 10:
            raise ValueError('PDK finger width outside 0.15-10 um')
        p['gate_length_um'] = records.number(p['gate_length_um'], 'gate_length_um', low=.13, high=10)
    else:
        required = common | set(phase_cell.GEOMETRY) | set(phase_cell.LENGTHS) | {'line_impedance_ohm', 'line_eps_eff'}
        if set(p) != required:
            raise ValueError('Closed phase-cell native fixture parameters required')
        p.update(phase_cell._parameters({'parameters': {k:p[k] for k in set(phase_cell.GEOMETRY)|set(phase_cell.LENGTHS)}}))
        p['line_impedance_ohm'] = records.number(p['line_impedance_ohm'], 'line_impedance_ohm', low=1, high=500)
        p['line_eps_eff'] = records.number(p['line_eps_eff'], 'line_eps_eff', low=1, high=20)
    # 1.2 V is a conservative exploratory rail, not a reliability qualification.
    p['gate_high_v'] = records.number(p['gate_high_v'], 'gate_high_v', low=.1, high=1.2)
    p['gate_resistance_ohm'] = records.number(p['gate_resistance_ohm'], 'gate_resistance_ohm', low=1, high=1e6)
    return value


def compile_deck(request):
    r = validate(request); p = r['parameters']
    lines = ['IHP SG13G2 native RF switch exploratory fixture', '.lib models/cornerMOSlv.lib mos_tt',
             '.options reltol=1e-9 abstol=1e-15 vntol=1e-12', '.temp 27',
             'VPORT0 RF_IN 0 dc 0 ac 0', 'VPORT1 RF_OUT 0 dc 0 ac 0']
    if r['kind'] == 'device':
        lines += [f'VG drive 0 {p["gate_high_v"] * r["state"]:.17g}',
                  f'RG drive gate {p["gate_resistance_ohm"]:.17g}',
                  f'XSW RF_IN gate RF_OUT 0 sg13_lv_nmos w={p["width_um"]*1e-6:.17g} '
                  f'l={p["gate_length_um"]*1e-6:.17g} ng={p["fingers"]} rfmode=1 pre_layout=1']
    else:
        for control, level in [('SEL', r['state']), ('SEL_N', 1-r['state'])]:
            lines.append(f'V{control} {control} 0 {level*p["gate_high_v"]:.17g}')
        for name, role, _, drain, source, gate in phase_cell.DEVICES:
            lines += [f'R_{name}_gate {gate} g_{name} {p["gate_resistance_ohm"]:.17g}',
                      f'X_{name} {drain} g_{name} {source} 0 sg13_lv_nmos '
                      f'w={p[role+"_width_um"]*1e-6:.17g} l={p["gate_length_um"]*1e-6:.17g} '
                      f'ng={p[role+"_fingers"]} rfmode=1 pre_layout=1']
        for name, branch, a, b in phase_cell.LINES:
            length = p['reference_length_um'] + (p['delay_extra_length_um'] if branch == 'delay' else 0)
            delay = length*1e-6*math.sqrt(p['line_eps_eff']) / phase_cell.SPEED_OF_LIGHT_M_S
            lines.append(f'T_{name} {a} 0 {b} 0 Z0={p["line_impedance_ohm"]:.17g} TD={delay:.17g}')
    lines += ['.control', 'pre_osdi models/psp103.osdi', 'pre_osdi models/psp103_nqs.osdi',
              'set filetype=ascii', 'set numdgt=17', 'op', 'write op.raw all']
    for fi, frequency in enumerate(r['frequencies_hz']):
        for source in range(2):
            lines += [f'alter VPORT0 ac={int(source == 0)}', f'alter VPORT1 ac={int(source == 1)}',
                      f'ac lin 1 {frequency:.17g} {frequency:.17g}', f'write ac_{fi}_{source}.raw all']
    return '\n'.join(lines + ['quit', '.endc', '.end', ''])


def _snapshot_models(destination):
    dependency = Path(os.environ.get('METACLAW_RFIC_INVERSE_DEPENDENCIES', 'D:/MetaClaw/Dependencies/rfic-inverse'))
    source = dependency/'ihp-20260921'/'ngspice'
    executable = native_executable()
    if executable is None:
        raise FileNotFoundError('Admitted ngspice executable is unavailable')
    modules = executable.parent.parent/'lib'/'ngspice'
    # ngspice resolves include references in unselected corner sections too.
    # Preserve the complete small model library closure unchanged.
    inputs = [*sorted(source.glob('*.lib')), *(modules/name for name in OSDI_FILES)]
    if not all((source/name).is_file() for name in MODEL_FILES):
        raise FileNotFoundError('Required MOS model library is missing')
    if any(not p.is_file() or p.is_symlink() for p in inputs):
        raise FileNotFoundError('Native MOS model or prebuilt PSP OSDI file missing')
    if '.subckt sg13_lv_nmos d g s b' not in (source/'sg13g2_moslv_mod.lib').read_text(encoding='latin1'):
        raise ValueError('PDK no longer exposes the reviewed terminal order')
    destination.mkdir()
    for src in inputs:
        shutil.copyfile(src, destination/src.name)
    license_file = dependency/'ihp-20260921'/'LICENSE'
    if license_file.is_file():
        shutil.copyfile(license_file, destination/'LICENSE')
    return executable


def _read_network(request, root):
    f = request['frequencies_hz']; y = np.zeros((len(f), 2, 2), complex)
    for fi, frequency in enumerate(f):
        for source in range(2):
            raw = parse_raw(root/f'ac_{fi}_{source}.raw')
            if len(raw['frequency']) != 1 or not math.isclose(raw['frequency'][0].real, frequency, rel_tol=1e-12):
                raise ValueError('Native frequency mismatch')
            for terminal in range(2):
                # Current through voltage source is out of the DUT terminal.
                y[fi, terminal, source] = -raw[f'i(vport{terminal})'][0]
    eye = np.eye(2)
    s = np.array([np.linalg.solve(eye+50*matrix, eye-50*matrix) for matrix in y])
    return y, s


def replay(request, run_dir):
    r = validate(request); root = Path(run_dir)
    if yaml_io.read_yaml(root/'request.yaml') != r or (root/'circuit.cir').read_text() != compile_deck(r):
        raise ValueError('Retained native input differs from requested device/state/geometry')
    receipt = yaml_io.read_yaml(root/'native-receipt.yaml')
    if receipt['status'] != 'process_completed':
        raise ValueError('Cannot replay a failed native execution')
    y, s = _read_network(r, root)
    op = parse_raw(root/'op.raw')
    currents = {key:float(value[0].real) for key,value in op.items() if key.startswith('i(')}
    return records.transport({'schema': records.RESULT_SCHEMA, 'job_state':'succeeded',
        'component_kind':r['kind'], 'architecture':r['architecture'], 'design_revision_id':r['design_revision_id'],
        'component_id':r['component_id'], 'state':r['state'], 'parameters':r['parameters'],
        'network': records.network_record(r['frequencies_hz'], s, ['rf_in','rf_out'], 50),
        'terminal_admittance':{'port_order':['rf_in','rf_out'], 'y_siemens':y}, 'dc_source_currents_a':currents,
        'execution':{'receipt':receipt, 'native_launches':0, 'replayed':True},
        'evidence':{'domain':'device_circuit', 'physical_qualified':False,
                    'device_model':'sg13_lv_nmos', 'rfmode':1, 'corner':'mos_tt', 'temperature_C':27,
                    'model_binding':'unchanged PDK subcircuit with bundled psp103_nqs.osdi',
                    'observed_fixture_coverage_hz':r['frequencies_hz'], 'declared_rf_accuracy_hz':None,
                    'limitations':['No foundry RF measurement comparison or RF stress qualification',
                        'Gate bias and return are ideal circuit fixtures', 'Small signal only; no power or switching transient',
                        'Phase-cell lines are explicit lossless analytical T elements, not extracted conductors']}})


def evaluate(request, run_dir, *, ledger, cancel_check=None, execution_context=None):
    r = validate(request)
    if execution_context is not None:
        from .component_execution import NativeCompletionExecution,policy
        if not isinstance(execution_context,NativeCompletionExecution) or execution_context.ledger is not ledger:
            raise ValueError('Typed original campaign execution context required')
        policy(ledger,execution_context.authority_ref)
    if execution_context is None and (ledger is None or FAMILY not in ledger.allocation.get('families', {})):
        raise records.Blocked([records.blocker('FRESH_BUDGET_REQUIRED','Native switch family is not allocated',
            repair_action='Supply a fresh bounded array_switch campaign', affected_scope='native launch', owner='root')])
    _check_cancel(cancel_check)
    root = Path(run_dir).resolve(); root.mkdir(parents=True, exist_ok=False)
    exe = _snapshot_models(root/'models')
    yaml_io.write_yaml(root/'request.yaml', r)
    (root/'circuit.cir').write_text(compile_deck(r), encoding='ascii')
    if execution_context is not None:
        execution_context.execute([str(exe),'-n','-b','-o','native.log','circuit.cir'],root,
            dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
        log=(root/'native.log').read_text(errors='replace')
        errors=('fatal error','unknown parameter','unrecognized parameter','unknown device','unknown model',
            'could not find a valid model','doanalyses:','error on line','syntax error','no such vector',
            'simulation interrupted','not found','failed to load')
        if any(term in log.lower() for term in errors):raise RuntimeError('Native MOS binding/analysis failed')
        result=replay(r,root)
        execution_context.validated(root,r)
        result['execution'].update(native_launches=1,replayed=False)
        yaml_io.write_yaml(root/'result.yaml',result,max_bytes=16*1024**2)
        return result
    version = native_version()
    if version.split(' :',1)[0] != 'ngspice-47':
        raise ValueError(f'Unadmitted simulator identity: {version}')
    allocation = ledger.allocation
    timeout = min(TIMEOUT_SECONDS, allocation['per_job_seconds'])
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    receipt = None
    try:
        with ledger.run(family=FAMILY, case=f'{r["kind"]}_state{r["state"]}', engine='ngspice',
                        timeout_seconds=timeout, resources={'native_launches':1,'gpu_bytes':0,'threads':2}, heavy=False) as receipt:
            start = time.monotonic(); receipt.update(engine_version=version, peak_rss_bytes=0)
            with (root/'stdout.log').open('wb') as stdout, (root/'stderr.log').open('wb') as stderr:
                process = subprocess.Popen([str(exe),'-n','-b','-o','native.log','circuit.cir'], cwd=root,
                    env=env, stdout=stdout, stderr=stderr,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                receipt['native_pid'] = process.pid
                try:
                    while process.poll() is None:
                        _check_cancel(cancel_check)
                        if time.monotonic()-start > timeout:
                            raise TimeoutError('Native switch exceeded admitted timeout')
                        try:
                            owner = psutil.Process(process.pid)
                            memory = sum(p.memory_info().rss for p in [owner,*owner.children(recursive=True)] if p.is_running())
                            receipt['peak_rss_bytes'] = max(memory,receipt['peak_rss_bytes'])
                            if memory > min(allocation['ram_bytes'],4*1024**3):
                                raise MemoryError('Native switch memory ceiling exceeded')
                        except psutil.NoSuchProcess:
                            pass
                        if sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) > min(allocation['bank_storage_bytes'],256*1024**2):
                            raise RuntimeError('Native switch artifact ceiling exceeded')
                        time.sleep(.01)
                    _check_cancel(cancel_check)
                except BaseException:
                    _kill_owned(process)
                    raise
            receipt['exit_code'] = process.returncode
            log = (root/'native.log').read_text(errors='replace')
            errors = ('fatal error','unknown parameter','unrecognized parameter','unknown device','unknown model',
                      'could not find a valid model','doanalyses:','error on line','syntax error','no such vector',
                      'simulation interrupted','not found','failed to load')
            if process.returncode or any(term in log.lower() for term in errors):
                raise RuntimeError(f'Native MOS binding/analysis failed; retained log: {root / "native.log"}')
            _read_network(r,root)  # Incomplete results are charged failures, even with exit code zero.
            parse_raw(root/'op.raw')
            receipt['artifact_bytes'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    finally:
        if receipt is not None:
            yaml_io.write_yaml(root/'native-receipt.yaml', records.transport(receipt))
    result = replay(r,root)
    result['execution'].update(native_launches=1,replayed=False)
    yaml_io.write_yaml(root/'result.yaml',result,max_bytes=16*1024**2)
    return result


def phase_bundle(requests_and_directories):
    """Reload both actual state networks without spending another attempt.

    The immutable input comparison prevents mixing component revisions or
    geometries. Both raw matrices and exact inputs remain available to ADO.
    """
    if len(requests_and_directories)!=2:
        raise ValueError('Exactly two phase-state runs are required')
    values=[]; canonical=None
    for request,directory in requests_and_directories:
        request=validate(request)
        if request['kind']!='phase_cell': raise ValueError('Phase-cell runs required')
        key={k:v for k,v in request.items() if k!='state'}
        if canonical is not None and key!=canonical:
            raise ValueError('State runs belong to different component inputs')
        canonical=key
        values.append(replay(request,directory))
    values.sort(key=lambda r:r['state'])
    if [v['state'] for v in values]!=[0,1]: raise ValueError('Both distinct states required')
    s=np.array([[[[complex(v['re'],v['im']) for v in row] for row in matrix]
                  for matrix in result['network']['s']] for result in values])
    conditions={'analysis':'native_small_signal_with_analytical_lines','temperature_C':27,'corner':'mos_tt',
                'reference_impedance_ohm':50.,'source_load':'matched 50 ohm'}
    metrics=phase_cell.metrics_from_states(canonical['frequencies_hz'],s,conditions,evidence_domain='device_circuit')
    return records.transport({'schema':records.RESULT_SCHEMA,'job_state':'succeeded','component_kind':'phase_cell',
        'component_id':canonical['component_id'],'design_revision_id':canonical['design_revision_id'],
        'architecture':canonical['architecture'],'parameters':canonical['parameters'], 'metrics':metrics,
        'state_networks':{str(value['state']):value['network'] for value in values},'state_order':[0,1],
        'execution':{'native_launches':0,'replayed':True,'receipt_ids':[v['execution']['receipt']['id'] for v in values]},
        'evidence':deepcopy(values[0]['evidence'])})
