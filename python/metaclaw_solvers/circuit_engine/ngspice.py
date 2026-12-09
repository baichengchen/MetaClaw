"""Isolated ngspice adapter; native warnings and incomplete data fail closed.

Only the owned process tree is killed. Success retains its input/log/raw files
and removes the working tree; failure retains the working tree as well.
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

from metaclaw_solvers.rfic_amplifier.circuit import parse_raw, _kill_owned
from .contracts import (ACAnalysis, DCAnalysis, NoiseAnalysis, OPAnalysis, TransientAnalysis,
                        CircuitRunResult, CircuitRunSpec, NGSPICE, CAPABILITIES, capability)
from .netlist import parse, serialize

TOKEN = re.compile(r'[A-Za-z_][A-Za-z0-9_.]*\Z|0\Z')
BAD_LOG = re.compile(r'warning\s*:|fatal|\berror\b|singular matrix|timestep too small|'
                     r'no convergence|failed to converge|doanalyses:|no such vector|'
                     r'unknown (?:parameter|device|model)|unrecognized parameter|'
                     r'ignored|simulation interrupted|\bhas exceeded\b', re.I)
OPTIONS = {'reltol', 'abstol', 'vntol', 'chgtol', 'trtol', 'method', 'maxord', 'itl1',
           'itl2', 'itl4', 'gmin', 'gminsteps', 'srcsteps'}


def _number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Finite numeric analysis parameter required')
    if positive and value <= 0:
        raise ValueError('Positive analysis parameter required')
    return format(value, '.17g')


def _token(value):
    if not isinstance(value, str) or not TOKEN.fullmatch(value):
        raise ValueError('Unsafe circuit token')
    return value


def _analysis_commands(analysis):
    if isinstance(analysis, OPAnalysis):
        return ['op', 'write output.raw all']
    if isinstance(analysis, DCAnalysis):
        if analysis.step == 0 or (analysis.stop-analysis.start)*analysis.step < 0:
            raise ValueError('Invalid DC sweep direction')
        if abs((analysis.stop-analysis.start)/analysis.step) > 100000:
            raise ValueError('DC sweep exceeds point limit')
        return [f'dc {_token(analysis.source)} {_number(analysis.start)} {_number(analysis.stop)} '
                f'{_number(analysis.step)}', 'write output.raw all']
    if isinstance(analysis, (ACAnalysis, NoiseAnalysis)):
        if type(analysis.points) is not int or not 1 <= analysis.points <= 10000:
            raise ValueError('Bounded integer AC/noise point count required')
        start, stop = _number(analysis.start_hz, positive=True), _number(analysis.stop_hz, positive=True)
        if analysis.stop_hz < analysis.start_hz:
            raise ValueError('Reversed frequency interval')
        if isinstance(analysis, ACAnalysis):
            if analysis.sweep not in ('dec', 'oct', 'lin'):
                raise ValueError('Unknown AC sweep')
            return [f'ac {analysis.sweep} {analysis.points} {start} {stop}', 'write output.raw all']
        return [f'noise v({_token(analysis.output)}) {_token(analysis.input_source)} dec '
                f'{analysis.points} {start} {stop}', 'setplot noise1', 'write output.raw all',
                'setplot noise2', 'write integrated.raw all']
    if isinstance(analysis, TransientAnalysis):
        step, stop, maximum = (_number(x, positive=True) for x in
                               (analysis.step_s, analysis.stop_s, analysis.max_step_s))
        if not 0 <= analysis.start_s < analysis.stop_s or analysis.stop_s/analysis.max_step_s > 1000000:
            raise ValueError('Invalid or excessive transient interval')
        return [f'tran {step} {stop} {_number(analysis.start_s)} {maximum}', 'write output.raw all']
    raise ValueError('Unsupported analysis cannot compile a native command')


def environment(executable):
    """No inherited SPICE startup, user HOME, arbitrary PATH or secret variables."""
    env = {key: os.environ[key] for key in ('SystemRoot', 'WINDIR', 'COMSPEC', 'TEMP', 'TMP')
           if key in os.environ}
    paths = [str(Path(executable).parent)]
    if 'SystemRoot' in env:
        paths.append(str(Path(env['SystemRoot'])/'System32'))
    env['PATH'] = os.pathsep.join(paths)
    env.update(OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    return env


def model_closure(paths):
    """Conservative include/library closure by path and size, without model copies."""
    seen = {}
    pending = list(map(Path, paths))
    include = re.compile(r'^\s*\.(?:include|inc|lib)\s+(?:"([^"]+)"|\x27([^\x27]+)\x27|(\S+))', re.I)
    while pending:
        path = pending.pop().resolve(strict=True)
        if str(path) in seen:
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError('Regular model input required')
        seen[str(path)] = path.stat().st_size
        if len(seen) > 512:
            raise ValueError('Model closure exceeds file limit')
        if path.suffix.lower() in ('.osdi', '.dll'):
            continue
        if path.stat().st_size > 16*1024**2:
            raise ValueError('Model text exceeds inspection limit')
        for line in path.read_text(encoding='latin1').splitlines():
            match = include.match(line)
            if not match:
                continue
            name = next(v for v in match.groups() if v is not None)
            # One-word .lib sections are labels, not external dependencies.
            if line.lstrip().lower().startswith('.lib') and not line[match.end():].strip():
                continue
            target = Path(name)
            pending.append(target if target.is_absolute() else path.parent/target)
    return [{'path': path, 'bytes': size} for path, size in sorted(seen.items())]


def compile_deck(spec, *, soa_monitor=False):
    if type(soa_monitor) is not bool:
        raise ValueError('soa_monitor requires an explicit boolean')
    netlist = parse(Path(spec.netlist_path).read_text(encoding='ascii'))
    topology = serialize(netlist)
    _number(spec.temperature_k, positive=True)
    manifest = model_closure((*spec.model_manifest, *spec.osdi_files))
    recorded = {row['path'] for row in manifest}
    referenced = [*netlist.includes, *(p for p, _ in netlist.libraries), *spec.osdi_files]
    if any(str(Path(p).resolve()) not in recorded for p in referenced):
        raise ValueError('Every external model/library must be bound in model_manifest')
    options = []
    for name, value in sorted(spec.options.items()):
        if name not in OPTIONS:
            raise ValueError('Unadmitted ngspice option '+name)
        if name == 'method':
            if value not in ('trap', 'gear'):
                raise ValueError('Unknown transient method')
            options.append(f'{name}={value}')
        else:
            options.append(f'{name}={_number(value)}')
    params = [f'.param {_token(k)}={_number(v)}' for k, v in sorted(spec.params.items())]
    # ngspice-47 pre_osdi passes quotes literally to the loader, unlike .lib.
    # Refuse whitespace instead of silently changing the selected module.
    module_paths = [Path(path).resolve().as_posix() for path in spec.osdi_files]
    if any(any(c.isspace() or c in '\"\x00' for c in path) for path in module_paths):
        raise ValueError('This build requires an OSDI path without whitespace or quotes')
    control = ['pre_osdi '+path for path in module_paths]
    control += ['set noaskquit', 'set filetype=ascii', 'set numdgt=17', *_analysis_commands(spec.analysis), 'quit']
    lines = topology.rstrip().splitlines()
    if lines[-1].lower() != '.end':
        raise ValueError('Topology must end in .end')
    deck = '\n'.join([*lines[:-1], f'.temp {_number(spec.temperature_k-273.15)}',
                      *params, '.options '+' '.join(options or ['reltol=1e-8']),
                      *(['.options warn=1'] if soa_monitor else []),
                      '.control', *control, '.endc', '.end', ''])
    return deck, manifest


class NgspiceAdapter:
    def __init__(self, artifact_root, *, executable=NGSPICE, capabilities_path=CAPABILITIES,
                 soa_monitor=False):
        if type(soa_monitor) is not bool:
            raise ValueError('soa_monitor requires an explicit boolean')
        self.artifact_root = Path(artifact_root).resolve()
        self.executable = Path(executable).resolve()
        self.capabilities_path = Path(capabilities_path)
        self.soa_monitor = soa_monitor

    def run(self, spec: CircuitRunSpec, *, cancel_check=None):
        try:
            record = capability(spec.analysis, self.capabilities_path, spec.engine)
            requirements = json.loads(self.capabilities_path.read_text(encoding='utf-8'))
            engine = next((row for row in requirements if row['engine'] == spec.engine), {})
            missing = [key for key in spec.capability_requirements
                       if engine.get('analyses', {}).get(key, {}).get('status') != 'supported']
        except Exception as exc:
            return CircuitRunResult('failed', diagnostics={'code': 'capability_record_unavailable',
                'message': str(exc)}, provenance={'engine_path': str(self.executable),
                                                  'soa_monitor': self.soa_monitor})
        if spec.engine != 'ngspice' or record['status'] != 'supported' or missing:
            return CircuitRunResult('unsupported', diagnostics={'code': 'unsupported_analysis',
                'analysis': spec.analysis.kind, 'capability': record, 'missing_requirements': missing},
                provenance={'engine_path': str(self.executable), 'soa_monitor': self.soa_monitor})
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix='run-', dir=self.artifact_root))
        work = root/'work'
        work.mkdir()
        args = [str(self.executable), '-n', '-b', '-o', 'native.log', 'circuit.cir']
        result = CircuitRunResult('failed', provenance={
            'engine_path': str(self.executable), 'version_text': '', 'model_files': [],
            'soa_monitor': self.soa_monitor,
            'temperature_k': (spec.temperature_k if isinstance(spec.temperature_k, (int, float))
                              and math.isfinite(spec.temperature_k) else None),
            'corner': str(spec.corner), 'command': args,
            'cwd': str(work), 'created_at': datetime.now().astimezone().isoformat(timespec='milliseconds')})
        started = time.monotonic()
        process = None
        try:
            limits = {k: float(spec.limits[k]) for k in ('wall_seconds', 'memory_bytes', 'artifact_bytes')}
            if any(not math.isfinite(v) or v <= 0 for v in limits.values()):
                raise ValueError('Explicit positive wall/memory/artifact limits required')
            def remaining():
                if cancel_check and cancel_check():
                    raise InterruptedError('Owned circuit run cancelled')
                left = limits['wall_seconds']-(time.monotonic()-started)
                if left <= 0:
                    raise TimeoutError('Owned circuit wall-time limit exceeded')
                return left
            remaining()
            deck, manifest = compile_deck(spec, soa_monitor=self.soa_monitor)
            result.provenance['model_files'] = manifest
            (work/'circuit.cir').write_text(deck, encoding='ascii')
            shutil.copyfile(spec.netlist_path, work/'source.cir')
            env = environment(self.executable)
            version = subprocess.run([str(self.executable), '--version'], env=env, cwd=work,
                capture_output=True, text=True, timeout=min(5, remaining()),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            version_text = version.stdout+version.stderr
            (work/'version.log').write_text(version_text, encoding='utf-8')
            result.provenance['version_text'] = version_text
            if version.returncode or not re.search(r'\bngspice-47\b', version_text):
                raise RuntimeError('Engine version does not match the admitted ngspice-47 record')
            result.provenance['engine_bytes'] = self.executable.stat().st_size
            result.provenance['library_selections'] = [
                {'path': path, 'corner': corner} for path, corner in parse(
                    Path(spec.netlist_path).read_text(encoding='ascii')).libraries]
            remaining()
            with (work/'stdout.log').open('wb') as out, (work/'stderr.log').open('wb') as err:
                process = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                peak = 0
                while process.poll() is None:
                    if cancel_check and cancel_check():
                        raise InterruptedError('Owned circuit run cancelled')
                    if time.monotonic()-started > limits['wall_seconds']:
                        raise TimeoutError('Owned circuit wall-time limit exceeded')
                    try:
                        owner = psutil.Process(process.pid)
                        rss = sum(p.memory_info().rss for p in [owner, *owner.children(recursive=True)]
                                  if p.is_running())
                    except psutil.NoSuchProcess:
                        rss = 0
                    peak = max(peak, rss)
                    if rss > limits['memory_bytes']:
                        raise MemoryError('Owned circuit memory limit exceeded')
                    if sum(p.stat().st_size for p in work.iterdir() if p.is_file()) > limits['artifact_bytes']:
                        raise RuntimeError('Owned circuit artifact limit exceeded')
                    time.sleep(.01)
            result.provenance.update(exit_code=process.returncode, peak_rss_bytes=peak)
            if time.monotonic()-started > limits['wall_seconds']:
                raise TimeoutError('Owned circuit wall-time limit exceeded')
            logs = '\n'.join(p.read_text(encoding='utf-8', errors='replace') for p in
                             (work/'native.log', work/'stdout.log', work/'stderr.log') if p.exists())
            diagnostic = BAD_LOG.search(logs)
            soa_diagnostics = [line for line in logs.splitlines() if re.search(r'\bhas exceeded\b', line, re.I)]
            if soa_diagnostics:
                result.provenance['soa_diagnostics'] = soa_diagnostics
            if process.returncode or diagnostic:
                raise RuntimeError('Native diagnostic rejected: '+
                                   ('\n'.join(soa_diagnostics) if soa_diagnostics else
                                    logs[max(0, diagnostic.start()-50):diagnostic.end()+300]
                                    if diagnostic else f'exit {process.returncode}'))
            if sum(p.stat().st_size for p in work.iterdir() if p.is_file()) > limits['artifact_bytes']:
                raise RuntimeError('Owned circuit artifact limit exceeded')
            data = parse_raw(work/'output.raw')
            if any(len(v) == 0 for v in data.values()) or not data:
                raise ValueError('Empty native analysis')
            missing = [name for name in spec.required_outputs if name.lower() not in data]
            if missing:
                raise ValueError('Missing required native outputs: '+', '.join(missing))
            if isinstance(spec.analysis, NoiseAnalysis):
                data.update({'integrated:'+k: v for k, v in parse_raw(work/'integrated.raw').items()})
            result.nodes = {k: v for k, v in data.items() if k.startswith('v(') or k.startswith('i(')}
            result.spectra = {k: v for k, v in data.items() if k not in result.nodes}
            result.state = 'accepted'
            result.diagnostics = {'code': 'native_complete', 'capability': record,
                                  'evidence_layer': 'solver-native execution; fixture qualification is separate'}
        except Exception as exc:
            if process is not None and process.poll() is None:
                _kill_owned(process)
            result.state = 'timeout' if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else 'failed'
            result.nodes, result.ports, result.spectra = {}, {}, {}
            result.diagnostics = {'code': 'timeout' if result.state == 'timeout' else 'native_failed',
                                  'message': str(exc), 'exception': type(exc).__name__}
        finally:
            # The result is empty on any failure even if ngspice wrote partial data.
            result.provenance['wall_seconds'] = time.monotonic()-started
            for path in work.iterdir():
                if path.is_file():
                    shutil.copyfile(path, root/path.name)
                    result.raw_artifacts[path.name] = str(root/path.name)
            if result.state == 'accepted':
                shutil.rmtree(work)
            (root/'result.json').write_text(json.dumps({
                'state': result.state, 'diagnostics': result.diagnostics,
                'provenance': result.provenance, 'raw_artifacts': result.raw_artifacts},
                indent=2, allow_nan=False)+'\n', encoding='utf-8')
            result.raw_artifacts['result.json'] = str(root/'result.json')
        return result
