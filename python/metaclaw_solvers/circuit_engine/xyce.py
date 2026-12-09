"""Bounded Xyce 7.10 circuit execution, including single-tone driven HB.

HB vectors are Fourier coefficients, not peak AC phasors.  NUMTPTS changes
only reconstructed output density; independent AFT oversampling is unadmitted.
The installed NF build contains separately licensed optional compact models;
this adapter neither loads nor redistributes those model sources.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import psutil

from .contracts import (ACAnalysis, DCAnalysis, HBAnalysis, OPAnalysis,
                        TransientAnalysis, CircuitRunResult, CircuitRunSpec)
from .netlist import Device, Model, Netlist, parse, serialize
from .ngspice import BAD_LOG, _kill_owned, _number, _token, environment, model_closure
from .pss import SineDrive


XYCE = Path('C:/Program Files/XyceNF_7.10/bin/Xyce.exe')
CAPABILITIES = {
    'engine': 'xyce', 'version': 'XyceNF Release 7.10.0',
    'analyses': {
        name: {'status': 'supported', 'detail': 'Native R/C/level-1 generic diode fixture probe; no foundry-device qualification'}
        for name in ('op', 'dc', 'ac', 'tran', 'hb')},
    'limitations': {
        'hb': 'Driven single-tone only; Fourier coefficients through an explicit finite harmonic order',
        'aft_oversampling': 'Unsupported: no independent internal AFT-grid control in this build; NUMTPTS is output only',
        'autonomous_hb': 'Unsupported: not probed; no phase-condition admission',
        'multitone_hb': 'Unsupported: not probed',
        'noise': 'Unsupported: not probed',
        'nf_models': 'Additional bundled compact models have separate licences; model contents are not copied'},
}
_OPTIONS = {'reltol', 'abstol', 'hb_reltol', 'hb_abstol', 'hb_rhs_tol', 'hb_rhstol',
            'hb_frequency_hz', 'hb_harmonics', 'hb_oversample', 'hb_num_time_points',
            'hb_startup_periods'}
_SOA_WARNING = re.compile(
    r'(?m)^Netlist warning in file[ \t]*\r?\n'
    r'[ \t]+[^\r\n]+\r?\n'
    r'[ \t]+at or near line \d+[ \t]*\r?\n'
    r'[ \t]+No model parameter (VBE_MAX|VBC_MAX|VCE_MAX) found for model '
    r'NPN13G2_NX_VBIC of type NPN,[ \t]*\r?\n'
    r'[ \t]+parameter ignored\.[ \t]*(?:\r?\n|$)')


def _npn13g2_soa_warnings(logs):
    """Recognize only the complete, unchanged three-warning L33 set."""
    matches = list(_SOA_WARNING.finditer(logs))
    if sorted(match[1] for match in matches) != ['VBC_MAX', 'VBE_MAX', 'VCE_MAX']:
        return logs, []
    return _SOA_WARNING.sub('', logs), [match[0] for match in matches]


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in {low}..{high}')
    return value


def parse_prn(path):
    """Read one complete standard Xyce table, retaining complex Re/Im pairs."""
    lines = Path(path).read_text(encoding='ascii').splitlines()
    if len(lines) < 3 or lines[-1].strip() != 'End of Xyce(TM) Simulation':
        raise ValueError('Incomplete Xyce table: completion footer absent')
    names = lines[0].split()
    if not names or names[0] != 'Index' or len(names) != len(set(names)):
        raise ValueError('Unique Xyce table columns and Index required')
    try:
        data = np.asarray([[float(value) for value in line.split()] for line in lines[1:-1]], dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError('Malformed Xyce numeric table') from exc
    if data.ndim != 2 or data.shape[1] != len(names) or not len(data) or not np.isfinite(data).all():
        raise ValueError('Finite rectangular nonempty Xyce table required')
    if not np.array_equal(data[:, 0], np.arange(len(data))):
        raise ValueError('Contiguous native row indices required')
    result = {}
    columns = {name: data[:, i] for i, name in enumerate(names[1:], 1)}
    for name, values in columns.items():
        match = re.fullmatch(r'Re\((.+)\)', name)
        if match:
            imaginary = 'Im('+match[1]+')'
            if imaginary not in columns:
                raise ValueError('Unpaired native complex column')
            key = match[1].lower()
            result[key] = np.asarray(values+1j*columns[imaginary], dtype=np.complex128)
        elif name.startswith('Im('):
            if 'Re('+name[3:] not in columns:
                raise ValueError('Unpaired native complex column')
        else:
            key = {'FREQ': 'frequency', 'TIME': 'time'}.get(name, name.lower())
            result[key] = values.copy()
    return result


def compile_deck(spec, *, drives=()):
    """Compile typed topology and adapter-owned commands; never accept raw SPICE."""
    netlist = parse(Path(spec.netlist_path).read_text(encoding='ascii'))
    _number(spec.temperature_k, positive=True)
    if spec.osdi_files:
        raise ValueError('OSDI loading is not admitted for Xyce')
    manifest = model_closure(spec.model_manifest)
    recorded = {row['path'] for row in manifest}
    referenced = [*netlist.includes, *(path for path, _ in netlist.libraries)]
    if any(str(Path(path).resolve()) not in recorded for path in referenced):
        raise ValueError('Every external model/library must be bound in model_manifest')
    if any(name not in _OPTIONS for name in spec.options):
        raise ValueError('Unadmitted Xyce option')
    drives = tuple(drives)
    if not all(isinstance(drive, SineDrive) for drive in drives):
        raise ValueError('Typed SineDrive values required')
    if len({drive.source.casefold() for drive in drives}) != len(drives):
        raise ValueError('Duplicate sinusoidal drive')
    sources = {device.name.casefold(): device for device in netlist.devices if device.name[0].upper() in 'VI'}
    if any(drive.source.casefold() not in sources for drive in drives):
        raise ValueError('Drive references absent top-level source')
    if drives and not isinstance(spec.analysis, (TransientAnalysis, HBAnalysis)):
        raise ValueError('Sinusoidal drives require transient or HB analysis')
    if any(device.pulse is not None for scope in (netlist, *netlist.subcircuits) for device in scope.devices) and drives:
        raise ValueError('PULSE and sinusoidal drives cannot be combined')
    lines = serialize(netlist).rstrip().splitlines()[:-1]
    drive_map = {drive.source.casefold(): drive for drive in drives}
    in_subcircuit = False
    for i, line in enumerate(lines):
        words = line.split()
        if not words:
            continue
        if words[0].lower() == '.subckt': in_subcircuit = True
        if words[0].lower() == '.ends': in_subcircuit = False
        drive = drive_map.get(words[0].casefold())
        if drive is not None and not in_subcircuit:
            lines[i] = ' '.join(words[:3])+f' SIN({_number(drive.offset)} {_number(drive.amplitude)} {_number(drive.frequency_hz)} 0 0 0)'
    lines += [f'.options device temp={_number(spec.temperature_k-273.15)}']
    lines += [f'.param {_token(key)}={_number(value)}' for key, value in sorted(spec.params.items())]
    tolerances = []
    for name in ('reltol', 'abstol'):
        if name in spec.options:
            tolerances.append(f'{name}={_number(spec.options[name], positive=True)}')
    if tolerances:
        lines += ['.options nonlin '+' '.join(tolerances), '.options timeint '+' '.join(tolerances)]
    analysis = spec.analysis
    if isinstance(analysis, OPAnalysis):
        lines += ['.op']; mode = 'dc'
    elif isinstance(analysis, DCAnalysis):
        _number(analysis.start); _number(analysis.stop); _number(analysis.step)
        if analysis.source.casefold() not in sources or analysis.step == 0 or (analysis.stop-analysis.start)*analysis.step < 0:
            raise ValueError('Invalid DC source or sweep direction')
        if abs((analysis.stop-analysis.start)/analysis.step) > 100000:
            raise ValueError('DC sweep exceeds point limit')
        lines += [f'.dc {_token(analysis.source)} {_number(analysis.start)} {_number(analysis.stop)} {_number(analysis.step)}']; mode = 'dc'
    elif isinstance(analysis, ACAnalysis):
        _integer(analysis.points, 1, 10000, 'AC points')
        if analysis.sweep not in ('lin', 'dec', 'oct') or analysis.stop_hz < analysis.start_hz:
            raise ValueError('Invalid AC sweep')
        lines += [f'.ac {analysis.sweep} {analysis.points} {_number(analysis.start_hz, positive=True)} {_number(analysis.stop_hz, positive=True)}']; mode = 'ac'
    elif isinstance(analysis, TransientAnalysis):
        for value in (analysis.step_s, analysis.stop_s, analysis.max_step_s): _number(value, positive=True)
        if not 0 <= analysis.start_s < analysis.stop_s or analysis.stop_s/analysis.max_step_s > 1000000:
            raise ValueError('Invalid or excessive transient interval')
        lines += [f'.tran {_number(analysis.step_s)} {_number(analysis.stop_s)} {_number(analysis.start_s)} {_number(analysis.max_step_s)}']; mode = 'tran'
    elif isinstance(analysis, HBAnalysis):
        if len(drives) != 1:
            raise ValueError('Single-tone driven HB requires exactly one sinusoidal drive')
        frequency = spec.options.get('hb_frequency_hz', drives[0].frequency_hz)
        _number(frequency, positive=True)
        if frequency != drives[0].frequency_hz:
            raise ValueError('Drive frequency must equal HB fundamental; multitone is unadmitted')
        order = _integer(spec.options.get('hb_harmonics', 15), 1, 255, 'HB harmonics')
        if _integer(spec.options.get('hb_oversample', 1), 1, 1, 'HB AFT oversampling') != 1:
            raise ValueError('Independent AFT oversampling is not implemented by this build')
        hb_options = [f'numfreq={order}']
        if 'hb_startup_periods' in spec.options:
            hb_options += [f'startupperiods={_integer(spec.options["hb_startup_periods"], 0, 128, "HB startup periods")}']
        if 'hb_num_time_points' in spec.options:
            hb_options += [f'numtpts={_integer(spec.options["hb_num_time_points"], 2*order+1, 1000000, "HB output points")}']
        lines += [f'.hb {_number(frequency)}', '.options hbint '+' '.join(hb_options)]
        newton = []
        if 'hb_rhs_tol' in spec.options and 'hb_rhstol' in spec.options:
            raise ValueError('Choose only one HB RHS tolerance spelling')
        for name, native in (('hb_reltol', 'reltol'), ('hb_abstol', 'abstol'), ('hb_rhs_tol', 'rhstol'), ('hb_rhstol', 'rhstol')):
            if name in spec.options:
                newton.append(f'{native}={_number(spec.options[name], positive=True)}')
        if newton:
            lines += ['.options nonlin-hb '+' '.join(newton)]
        mode = 'hb'
    else:
        raise ValueError('Unsupported analysis cannot compile a native command')
    if not isinstance(analysis, HBAnalysis) and any(name.startswith('hb_') for name in spec.options):
        raise ValueError('HB options require an HB analysis')
    outputs = [f'v({_token(node)})' for node in netlist.nodes if node != '0']
    outputs += [f'i({_token(device.name)})' for device in netlist.devices if device.name[0].upper() in 'VL']
    if not outputs:
        raise ValueError('At least one top-level observed output required')
    lines += [f'.print {mode} format=std precision=17 '+' '.join(outputs), '.end', '']
    return '\n'.join(lines), manifest


def _unsupported(spec, reason, executable, missing=()):
    return CircuitRunResult('unsupported', diagnostics={'code': 'unsupported_analysis',
        'analysis': spec.analysis.kind, 'message': reason, 'missing_requirements': list(missing)},
        provenance={'engine_path': str(executable)})


class XyceAdapter:
    def __init__(self, artifact_root, *, executable=XYCE, allow_npn13g2_soa_warnings=False):
        """Opt-in permits only ignored npn13G2 voltage ratings, never other warnings.

        This policy loses native SOA monitoring; it does not admit device physics
        or validate a bias point. Callers must explicitly qualify those separately.
        """
        if type(allow_npn13g2_soa_warnings) is not bool:
            raise ValueError('allow_npn13g2_soa_warnings must be an explicit bool')
        self.artifact_root = Path(artifact_root).resolve()
        self.executable = Path(executable).resolve()
        self.allow_npn13g2_soa_warnings = allow_npn13g2_soa_warnings

    def run(self, spec: CircuitRunSpec, *, drives=(), cancel_check=None):
        name = 'tran' if spec.analysis.kind == 'transient' else spec.analysis.kind
        missing = [key for key in spec.capability_requirements
                   if CAPABILITIES['analyses'].get(key, {}).get('status') != 'supported']
        if spec.engine != 'xyce' or name not in CAPABILITIES['analyses'] or missing:
            return _unsupported(spec, 'Engine or analysis not admitted by the package-local probe record', self.executable, missing)
        drives = tuple(drives)
        if isinstance(spec.analysis, HBAnalysis):
            if len(drives) != 1 or spec.options.get('hb_oversample', 1) != 1:
                return _unsupported(spec, 'Only single-tone driven HB is probed; independent AFT oversampling is unavailable', self.executable)
            if isinstance(drives[0], SineDrive) and spec.options.get('hb_frequency_hz', drives[0].frequency_hz) != drives[0].frequency_hz:
                return _unsupported(spec, 'Multiple fundamental frequencies are not probed', self.executable)
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix='run-', dir=self.artifact_root)); work = root/'work'; work.mkdir()
        args = [str(self.executable), '-l', 'native.log', 'circuit.cir']
        started, process = time.monotonic(), None
        result = CircuitRunResult('failed', provenance={
            'engine_path': str(self.executable), 'version_text': '', 'command': args, 'cwd': str(work),
            'created_at': datetime.now().astimezone().isoformat(timespec='milliseconds'),
            'temperature_k': spec.temperature_k if isinstance(spec.temperature_k, (int, float)) and math.isfinite(spec.temperature_k) else None,
            'corner': str(spec.corner), 'model_files': [], 'capability': CAPABILITIES,
            'warning_policy': 'npn13g2_soa_monitoring_loss' if self.allow_npn13g2_soa_warnings else 'reject_all',
            'soa_monitoring_lost': False, 'soa_warning_texts': [],
            'hb_coefficient_convention': 'x(t)=sum_k c_k exp(+j*2*pi*k*f*t); AC power=2*abs(c_k)^2/R for k>0'})
        try:
            limits = {key: float(spec.limits[key]) for key in ('wall_seconds', 'memory_bytes', 'artifact_bytes')}
            if any(not math.isfinite(value) or value <= 0 for value in limits.values()):
                raise ValueError('Explicit positive wall/memory/artifact limits required')
            def remaining():
                if cancel_check and cancel_check(): raise InterruptedError('Owned Xyce run cancelled')
                left = limits['wall_seconds']-(time.monotonic()-started)
                if left <= 0: raise TimeoutError('Owned circuit wall-time limit exceeded')
                return left
            def artifact_size():
                return sum(path.stat().st_size for path in work.iterdir() if path.is_file())
            remaining()
            deck, manifest = compile_deck(spec, drives=drives)
            result.provenance['model_files'] = manifest
            (work/'circuit.cir').write_text(deck, encoding='ascii'); shutil.copyfile(spec.netlist_path, work/'source.cir')
            result.provenance['source_bytes'] = Path(spec.netlist_path).stat().st_size
            result.provenance['library_selections'] = [dict(path=path, corner=corner) for path, corner in parse(Path(spec.netlist_path).read_text(encoding='ascii')).libraries]
            env = environment(self.executable); flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            version = subprocess.run([str(self.executable), '-v'], cwd=work, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=min(5., remaining()), creationflags=flags)
            text = version.stdout+version.stderr; (work/'version.log').write_text(text, encoding='utf-8')
            result.provenance['version_text'] = text
            if version.returncode or not re.search(r'\bXyceNF Release 7\.10\.0\b', text):
                raise RuntimeError('Engine must identify as admitted XyceNF Release 7.10.0')
            result.provenance['engine_bytes'] = self.executable.stat().st_size
            remaining()
            peak = 0
            with (work/'stdout.log').open('wb') as out, (work/'stderr.log').open('wb') as err:
                process = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=err, creationflags=flags)
                while process.poll() is None:
                    remaining()
                    try:
                        owner = psutil.Process(process.pid)
                        rss = sum(p.memory_info().rss for p in (owner, *owner.children(recursive=True)) if p.is_running())
                    except psutil.NoSuchProcess: rss = 0
                    peak = max(peak, rss)
                    if rss > limits['memory_bytes']: raise MemoryError('Owned circuit memory limit exceeded')
                    if artifact_size() > limits['artifact_bytes']: raise RuntimeError('Owned circuit artifact limit exceeded')
                    time.sleep(.01)
            result.provenance.update(exit_code=process.returncode, peak_rss_bytes=peak)
            remaining()
            logs = '\n'.join(path.read_text(encoding='utf-8', errors='replace') for path in
                             (work/'native.log', work/'stdout.log', work/'stderr.log') if path.exists())
            reviewed_logs = logs
            if self.allow_npn13g2_soa_warnings:
                reviewed_logs, warnings = _npn13g2_soa_warnings(logs)
                result.provenance.update(soa_monitoring_lost=bool(warnings), soa_warning_texts=warnings)
            diagnostic = BAD_LOG.search(reviewed_logs)
            if self.allow_npn13g2_soa_warnings and diagnostic is None:
                diagnostic = re.search(r'\bwarning\b', reviewed_logs, re.I)
            if process.returncode or diagnostic:
                raise RuntimeError('Native diagnostic rejected: '+(reviewed_logs[max(0, diagnostic.start()-50):diagnostic.end()+300]
                    if diagnostic else f'exit {process.returncode}'))
            if artifact_size() > limits['artifact_bytes']: raise RuntimeError('Owned circuit artifact limit exceeded')
            if isinstance(spec.analysis, HBAnalysis):
                data = parse_prn(work/'circuit.cir.HB.FD.prn'); td = parse_prn(work/'circuit.cir.HB.TD.prn')
                order = spec.options.get('hb_harmonics', 15); frequency = drives[0].frequency_hz
                expected = np.arange(-order, order+1, dtype=np.float64)*frequency
                if data.get('frequency', np.empty(0)).shape != expected.shape or not np.allclose(data['frequency'], expected, rtol=1e-13, atol=1e-13*frequency):
                    raise ValueError('Complete ordered HB harmonic grid required')
                for key, values in data.items():
                    if key == 'frequency': continue
                    if not np.allclose(values, values[::-1].conj(), rtol=1e-9, atol=1e-12):
                        raise ValueError('Real-waveform conjugate symmetry absent from HB coefficients')
                axis = td.get('time', np.empty(0))
                output_points = spec.options.get('hb_num_time_points', 2*order+1)
                if len(axis) != output_points or axis[0] != 0 or np.any(np.diff(axis) <= 0) or axis[-1] >= 1/frequency:
                    raise ValueError('Complete reconstructed HB period required')
                data.update({'hb_td:'+key: values for key, values in td.items()})
            else:
                suffix = 'circuit.cir.FD.prn' if isinstance(spec.analysis, ACAnalysis) else 'circuit.cir.prn'
                data = parse_prn(work/suffix)
                count = len(next(iter(data.values())))
                if isinstance(spec.analysis, OPAnalysis) and count != 1:
                    raise ValueError('One operating point required')
                if isinstance(spec.analysis, DCAnalysis):
                    expected = int(math.floor((spec.analysis.stop-spec.analysis.start)/spec.analysis.step+1e-10))+1
                    if count != expected: raise ValueError('Complete DC sweep required')
                    data['sweep'] = spec.analysis.start+np.arange(count, dtype=np.float64)*spec.analysis.step
                if isinstance(spec.analysis, ACAnalysis):
                    axis = data.get('frequency', np.empty(0))
                    if not len(axis) or np.any(np.diff(axis) <= 0) or not np.isclose(axis[0], spec.analysis.start_hz, rtol=1e-12):
                        raise ValueError('Complete increasing AC frequency grid required')
                    if spec.analysis.sweep == 'lin':
                        expected_axis = np.linspace(spec.analysis.start_hz, spec.analysis.stop_hz, spec.analysis.points)
                    else:
                        base = 10. if spec.analysis.sweep == 'dec' else 2.
                        count = int(math.floor(spec.analysis.points*math.log(spec.analysis.stop_hz/spec.analysis.start_hz, base)+1e-10))+1
                        expected_axis = spec.analysis.start_hz*base**(np.arange(count, dtype=np.float64)/spec.analysis.points)
                    if len(axis) != len(expected_axis) or not np.allclose(axis, expected_axis, rtol=1e-12, atol=0):
                        raise ValueError('Complete AC sweep required')
                if isinstance(spec.analysis, TransientAnalysis):
                    axis = data.get('time', np.empty(0))
                    if len(axis) < 2 or np.any(np.diff(axis) <= 0) or not np.isclose(axis[-1], spec.analysis.stop_s, rtol=1e-12, atol=0):
                        raise ValueError('Complete transient time interval required')
            missing_outputs = [key for key in spec.required_outputs if key.lower() not in data]
            if missing_outputs: raise ValueError('Missing required native outputs: '+', '.join(missing_outputs))
            result.nodes = {key: values for key, values in data.items() if key.startswith(('v(', 'i('))}
            result.spectra = {key: values for key, values in data.items() if key not in result.nodes}
            result.state = 'accepted'; result.diagnostics = dict(code='native_complete', capability=CAPABILITIES['analyses'][name],
                evidence_layer='solver-native execution; numerical convergence and device qualification remain separate')
        except Exception as exc:
            if process is not None and process.poll() is None: _kill_owned(process)
            result.state = 'timeout' if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else 'failed'
            result.nodes, result.ports, result.spectra = {}, {}, {}
            result.diagnostics = dict(code='timeout' if result.state == 'timeout' else 'native_failed', message=str(exc), exception=type(exc).__name__)
        finally:
            result.provenance['wall_seconds'] = time.monotonic()-started
            for path in work.iterdir():
                if path.is_file():
                    shutil.copyfile(path, root/path.name); result.raw_artifacts[path.name] = str(root/path.name)
            if result.state == 'accepted': shutil.rmtree(work)
            (root/'result.json').write_text(json.dumps(dict(state=result.state, diagnostics=result.diagnostics,
                provenance=result.provenance, raw_artifacts=result.raw_artifacts), indent=2, allow_nan=False)+'\n', encoding='utf-8')
            result.raw_artifacts['result.json'] = str(root/'result.json')
        return result


def probe_capabilities(artifact_root, *, executable=XYCE):
    """Run each admitted mode and retain path/size/version/native receipts."""
    root = Path(artifact_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    source = root/'probe.cir'
    source.write_text(serialize(Netlist('Xyce capability probe', ('in', 'out'), (
        Device('V1', ('in', '0'), dc=.5, ac=(1., 0.)), Device('R1', ('in', 'out'), value=1000.),
        Device('C1', ('out', '0'), value=1e-9), Device('D1', ('out', '0'), model='DMOD'),
        Device('RL', ('out', '0'), value=10000.)), models=(Model('DMOD', 'D', (
            ('IS', 1e-14), ('N', 1.2), ('RS', 0.), ('CJO', 0.), ('TT', 0.))),))), encoding='ascii')
    adapter = XyceAdapter(root/'runs', executable=executable)
    records = {}
    for analysis in (OPAnalysis(), DCAnalysis('V1', 0., 1., .25), ACAnalysis(1e3, 1e5, 3, 'lin'),
                     TransientAnalysis(1e-6, .002, 1e-6), HBAnalysis()):
        name = 'tran' if analysis.kind == 'transient' else analysis.kind
        drives = (SineDrive('V1', .5, .2, 1000.),) if name in ('tran', 'hb') else ()
        options = {'hb_harmonics': 5, 'hb_reltol': 1e-8, 'hb_abstol': 1e-11} if name == 'hb' else {}
        result = adapter.run(CircuitRunSpec(analysis, source, engine='xyce', options=options), drives=drives)
        records[name] = dict(status='supported' if result.state == 'accepted' else 'failed', state=result.state,
            diagnostics=result.diagnostics, provenance=result.provenance, raw_artifacts=result.raw_artifacts)
    for name in ('autonomous_hb', 'multitone_hb', 'noise', 'pac', 'pnoise', 'pss_hb', 'pss_shooting', 'aft_oversampling'):
        records[name] = dict(status='unsupported', detail='Not probed or no admitted independent numerical control')
    (root/'capability_probe.json').write_text(json.dumps(records, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return records
