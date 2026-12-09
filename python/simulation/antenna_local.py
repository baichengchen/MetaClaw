"""Trusted deployment bridge from the runtime to owned antenna evaluators.

The server imports only core contracts; request data cannot select code or paths.
HARP-033: Rust is the only HARP solver. HARP evaluation belongs to the Rust MetaClaw
runtime (``metaclaw-studio-runtime``), which the antenna proxy forwards to when
``METACLAW_RUST_RUNTIME_URL`` is set. The retired Python antenna evaluation worker
(``metaclaw_solvers.antenna_evaluation``) is never launched here: an unconfigured or
local HARP route fails closed naming the Rust runtime, and the generic file bridge
below has no default program.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid

from metaclaw_core import yaml_io
from metaclaw_core.owned_process import popen

SCHEMA = 'metaclaw.antenna-runtime/1'
SOLVERS = ('harp_v1', 'witwin_maxwell', 'pngf')
MODES = ('direct', 'hybrid', 'reduced', 'hybrid_response', 'adaptive', 'whole_device_rom')
BUILDER = 'metaclaw_solvers.pngf_reference.antenna_bank:build'
RUST_RUNTIME_ENV = 'METACLAW_RUST_RUNTIME_URL'
RUST_RUNTIME_REQUIRED = ('HARP antenna evaluation runs only in the Rust MetaClaw runtime (metaclaw-studio-runtime). '
                         'Start it and set METACLAW_RUST_RUNTIME_URL=http://127.0.0.1:<port> so this runtime forwards '
                         '/api/antenna/live/workspace there; the retired Python HARP solver is not used.')
RETIRED_WORKER = ('Local antenna sessions ran in the retired Python antenna evaluation worker '
                  '(metaclaw_solvers.antenna_evaluation), which is no longer launched')
MAX_RECORD_BYTES = 128*1024**2
MASK_SCHEMA = 'metaclaw.antenna-native-mask/1'
STATIC_SECONDS = 60
FINITE_MODE_DIRECTORY = {'direct': 'd', 'hybrid': 'h', 'reduced': 'r', 'adaptive': 'a'}
FINITE_IMPLEMENTATION_DIRECTORY = {'auto': 'a', 'whole_device_window': 'w', 'local_response': 'l'}


def _admission(result):
    """Structural check of the bridge's static candidate admission response."""
    if (not isinstance(result, dict) or type(result.get('ready')) is not bool
            or set(result)-{'ready', 'requirements', 'native_mask', 'protected_conductor_ids'}
            or not isinstance(result.get('requirements'), list)
            or any(not isinstance(item, dict) or set(item) != {'code', 'message'}
                   or not isinstance(item['code'], str) or not isinstance(item['message'], str)
                   for item in result['requirements'])
            or ('protected_conductor_ids' in result and (not isinstance(result['protected_conductor_ids'], list)
                or not all(isinstance(ident, str) for ident in result['protected_conductor_ids'])))):
        raise ValueError('Local candidate admission returned an invalid contract')
    mask = result.get('native_mask')
    if result['ready']:
        if (result['requirements'] or not isinstance(result.get('protected_conductor_ids'), list)
                or not isinstance(mask, dict) or mask.get('schema') != MASK_SCHEMA
                or not all(isinstance(mask.get(key), list) for key in ('design_edges', 'fixed_pec_edges', 'selected'))
                or len(mask['selected']) != len(mask['design_edges'])):
            raise ValueError('A ready local candidate lacks its complete compiled native mask')
    elif mask is not None or not result['requirements']:
        raise ValueError('A rejected local candidate requires a reason and carries no admitted mask')
    return result


def _absolute(value, field):
    if not isinstance(value, str) or not value or '\0' in value or not Path(value).is_absolute():
        raise ValueError(field+': an absolute deployment path is required')
    return str(Path(value).resolve())


def _configuration(solver, value, root):
    allowed = {'python_executable', 'mode', 'device', 'precision', 'threads', 'cache_root',
               'bank_directories', 'bank_builder', 'builder_configuration', 'builder_devices',
               'sample_interval_s', 'whole_device_models', 'finite_window_models', 'reduction_implementation'}
    if not isinstance(value, dict) or set(value)-allowed or 'python_executable' not in value:
        raise ValueError('Explicit python_executable and only documented Session deployment fields are accepted')
    config = dict(mode='direct', device='cpu', precision='float32', threads=8,
                  sample_interval_s=.015, bank_directories=[], builder_devices=[])
    config.update(deepcopy(value))
    config['python_executable'] = _absolute(config['python_executable'], 'python_executable')
    if not Path(config['python_executable']).is_file():
        raise ValueError('Configured Python executable is unavailable')
    config['cache_root'] = _absolute(config.get('cache_root', str(Path(root).resolve()/'preparation')), 'cache_root')
    if config['mode'] not in (MODES if solver == 'harp_v1' else ('direct',)):
        raise ValueError('Unsupported mode for configured solver')
    if not isinstance(config['device'], str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', config['device']) is None:
        raise ValueError('device must be cpu or cuda:index')
    if config['device'] == 'cuda':
        config['device'] = 'cuda:0'
    if config['precision'] not in ('float32', 'float64'):
        raise ValueError('precision must be float32 or float64')
    if config['mode'] in ('whole_device_rom','reduced') and config['precision']!='float64':
        raise ValueError('Whole-device response requires float64/complex128')
    models=config.get('whole_device_models',{})
    if not isinstance(models,dict) or (models and solver!='harp_v1'):
        raise ValueError('Only HARP accepts a whole_device_models mapping')
    config['whole_device_models']={family:_absolute(path,'whole_device_models') for family,path in models.items()
        if isinstance(family,str) and family}
    if len(config['whole_device_models'])!=len(models):raise ValueError('Prepared family IDs must be nonempty strings')
    windows=config.get('finite_window_models',{})
    if not isinstance(windows,dict) or (windows and solver!='harp_v1'):
        raise ValueError('Only HARP accepts finite_window_models')
    config['finite_window_models']={}
    for family,record in windows.items():
        if not isinstance(family,str) or not family or not isinstance(record,dict) or set(record)!={'model_path','bundle_path'}:
            raise ValueError('Finite-window family requires model_path and bundle_path deployment values')
        config['finite_window_models'][family]={key:_absolute(path,'finite_window_models.'+key) for key,path in record.items()}
    from metaclaw_core.finite_window_contract import REDUCTION_IMPLEMENTATIONS
    config.setdefault('reduction_implementation','auto')
    if config['reduction_implementation'] not in REDUCTION_IMPLEMENTATIONS:
        raise ValueError('Unsupported finite-window reduction implementation policy')
    if solver == 'witwin_maxwell' and (config['device'] == 'cpu' or config['precision'] != 'float32'):
        raise ValueError('WiTwin production antenna evaluation requires CUDA float32')
    if type(config['threads']) is not int or not 1 <= config['threads'] <= (os.cpu_count() or 1):
        raise ValueError('threads must fit available logical processors')
    interval = config['sample_interval_s']
    if type(interval) not in (int, float) or not math.isfinite(interval) or not .01 <= interval <= 1:
        raise ValueError('sample_interval_s must be between 0.01 and 1')
    if not isinstance(config['bank_directories'], list):
        raise ValueError('bank_directories must be a list of absolute paths')
    config['bank_directories'] = [_absolute(path, 'bank_directories') for path in config['bank_directories']]
    if (not isinstance(config['builder_devices'], list)
            or any(type(index) is not int or index < 0 for index in config['builder_devices'])):
        raise ValueError('builder_devices must be a list of physical CUDA ordinals')
    if config.get('bank_builder') not in (None, BUILDER):
        raise ValueError('The runtime admits only the built-in complete PNGF bank builder')
    if config.get('bank_builder'):
        if solver != 'pngf' or not isinstance(config.get('builder_configuration'), dict):
            raise ValueError('PNGF bank building requires explicit builder_configuration')
        fields = {'execution', 'template_directory', 'source_fixture_path', 'toolchain_path',
                  'threading_library', 'threads', 'assembly_threads', 'device',
                  'wsl_executable', 'wsl_distribution', 'python_executable', 'python_paths'}
        if set(config['builder_configuration'])-fields:
            raise ValueError('Unknown complete-bank builder configuration field')
    elif config.get('builder_configuration') or config['builder_devices']:
        raise ValueError('Builder configuration/devices require the built-in PNGF builder')
    if solver != 'pngf' and config['bank_directories']:
        raise ValueError('Only PNGF accepts complete-bank directories')
    yaml_io.dumps(config)  # Reject nonfinite and non-data values recursively.
    return config


class UnavailableAdapter:
    """An explicitly configured failure must shadow legacy remote dispatch."""
    def __init__(self, solver, message):
        self.solver, self.message = solver, str(message)

    def capabilities(self, scene, settings):
        return {'solver': self.solver, 'ready': False, 'execution': 'local_configured',
                'requirements': [{'code': 'LOCAL_CONFIGURATION', 'message': self.message}],
                'convergence_qualified': False}

    def prepare(self, *args, **kwargs):
        raise ValueError(self.message)

    evaluate = candidate_admission = prepare

    def close(self):
        pass


class RustRuntimeRequired(UnavailableAdapter):
    """HARP evaluation belongs to the Rust runtime; there is no Python fallback."""
    rust_runtime_required = True

    def __init__(self, message=RUST_RUNTIME_REQUIRED):
        super().__init__('harp_v1', message)

    def capabilities(self, scene, settings):
        result = super().capabilities(scene, settings)
        result['requirements'] = [{'code': 'RUST_RUNTIME_REQUIRED', 'message': self.message}]
        return result


def load_local_adapters(config_path, root):
    """HARP fails closed toward the Rust runtime; explicit policy still wins for its shape."""
    path, root = Path(config_path), Path(root).resolve()
    if not path.exists() and not path.is_symlink():
        # HARP-033: no owned CPU Python HARP session is started any more.
        return {'harp_v1': RustRuntimeRequired()}
    try:
        document = yaml_io.read_yaml(path, max_bytes=1024**2)
        if (not isinstance(document, dict) or not {'schema', 'solvers'} <= set(document) or set(document)-{'schema','solvers','private_preview'}
                or document['schema'] != SCHEMA or not isinstance(document['solvers'], dict)
                or set(document['solvers'])-set(SOLVERS)):
            raise ValueError('Expected '+SCHEMA+' with only a known solvers mapping')
    except (ValueError, OSError) as exc:
        return {solver: UnavailableAdapter(solver, 'Local antenna configuration rejected: '+str(exc)) for solver in SOLVERS}
    result = {}
    for solver, config in document['solvers'].items():
        if solver == 'harp_v1':
            result[solver] = RustRuntimeRequired()
            continue
        try:
            _configuration(solver, config, root/solver)
            # An explicitly configured local route still shadows remote dispatch.
            result[solver] = UnavailableAdapter(solver, RETIRED_WORKER+'; remove solvers.'+solver
                                                +' from the local configuration to use its remote service')
        except (ValueError, OSError, TypeError) as exc:
            result[solver] = UnavailableAdapter(solver, 'Local '+solver+' configuration rejected: '+str(exc))
    if 'private_preview' in document:
        result['harp_v1']=RustRuntimeRequired('The optional Python HARP preview is retired. '+RUST_RUNTIME_REQUIRED)
    return result


class LocalAdapter:
    """File-backed, bounded bridge preserving one Session for an active job.

    HARP-033: there is no default bridge program; the retired Python antenna
    evaluation worker is never launched. An owner must supply ``_command``.
    """
    def __init__(self, solver, configuration, root):
        self.solver, self.config, self.root = solver, deepcopy(configuration), Path(root).resolve()
        self.process = self.directory = self.log = None
        self.lock = threading.RLock()
        self._reduced_adapter = None
        self._finite_window_adapters = {}

    def reduced_adapter(self):
        if self.solver!='harp_v1' or not self.config.get('whole_device_models'):
            raise ValueError('No trusted whole-device HARP family is configured')
        if self.config['mode']=='whole_device_rom':return self
        if self._reduced_adapter is None:
            config=deepcopy(self.config);config.update(mode='whole_device_rom',precision='float64',
                cache_root=str(self.root/'reduced'/'preparation'))
            self._reduced_adapter=LocalAdapter(self.solver,config,self.root/'reduced')
        return self._reduced_adapter

    def reduced_families(self):
        if self.config.get('finite_window_models'):
            return self.finite_window_adapter('adaptive')._request('reduced_families',None,None,{})
        return self.reduced_adapter()._request('reduced_families',None,None,{})

    def reduced_evaluate(self,query,settings,output_dir,emit,cancellation):
        from metaclaw_core.finite_window_contract import QUERY_SCHEMA
        if isinstance(query,dict) and query.get('schema')==QUERY_SCHEMA:
            mode=settings.get('harp_mode','reduced')
            implementation=settings.get('reduction_implementation',self.config.get('reduction_implementation','auto'))
            return self.finite_window_adapter(mode,implementation)._request('evaluate',query,None,settings,output_dir,emit,cancellation)
        return self.reduced_adapter()._request('evaluate',query,None,settings,output_dir,emit,cancellation)

    def finite_window_adapter(self,mode,implementation=None):
        from metaclaw_core.finite_window_contract import MODES as FINITE_MODES,REDUCTION_IMPLEMENTATIONS
        if self.solver!='harp_v1' or not self.config.get('finite_window_models') or mode not in FINITE_MODES:
            raise ValueError('No trusted finite-window family or supported logical mode is configured')
        implementation=self.config.get('reduction_implementation','auto') if implementation is None else implementation
        if implementation not in REDUCTION_IMPLEMENTATIONS:raise ValueError('Unsupported reduction implementation')
        key=(mode,implementation)
        if key not in self._finite_window_adapters:
            config=deepcopy(self.config)
            # Keep request/event atomic temporary names below Windows MAX_PATH
            # in the normal installed workspace. Route labels remain in the
            # configuration and receipts; fixed codes preserve all12 scopes.
            code=FINITE_MODE_DIRECTORY[mode]+FINITE_IMPLEMENTATION_DIRECTORY[implementation]
            directory=self.root/'fw'/code
            config.update(mode=mode,precision='float64',reduction_implementation=implementation,cache_root=str(directory/'p'))
            if mode=='reduced' and implementation!='local_response':
                config['device']='cpu'
            self._finite_window_adapters[key]=LocalAdapter(self.solver,config,directory)
        return self._finite_window_adapters[key]

    def close_reduced_adapters(self):
        if self._reduced_adapter is not None:self._reduced_adapter.close()
        for adapter in self._finite_window_adapters.values():adapter.close()

    def _command(self):
        raise RuntimeError(RETIRED_WORKER+'. '+RUST_RUNTIME_REQUIRED)

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        self.directory = self.root/'bridges'/uuid.uuid4().hex
        (self.directory/'requests').mkdir(parents=True)
        yaml_io.write_yaml(self.directory/'configuration.yaml', {'schema': SCHEMA, 'solver': self.solver,
            'session': self.config, 'session_root': str(self.root/'sessions')})
        env = os.environ.copy()
        env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID')
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[name] = str(self.config['threads'])
        self.log = (self.directory/'bridge.log').open('xb')
        try:
            command = self._command()
            yaml_io.write_yaml(self.directory/'launch.yaml', {'command': command, 'solver': self.solver})
            self.process = popen(command, env=env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT)
        except BaseException:
            self.close()
            raise

    def _route(self):
        return {key: deepcopy(self.config[key]) for key in ('device', 'precision', 'mode', 'threads')}

    def capabilities(self, scene, settings):
        with self.lock:
            already_resident = self.process is not None and self.process.poll() is None
            try:
                return self._request('capabilities', scene, None, settings)
            except (ValueError, OSError, RuntimeError, TimeoutError) as exc:
                return {'solver': self.solver, 'ready': False, 'execution': 'local_configured',
                        'configured_route': self._route(), 'convergence_qualified': False,
                        'requirements': [{'code': 'LOCAL_RUNTIME_UNAVAILABLE', 'message': str(exc)}]}
            finally:
                if not already_resident:
                    self.close()

    def candidate_admission(self, scene, candidate, settings, cancellation=None):
        """Exact compiled admission in the configured runtime; no solve.

        Returns the solver's coded rejection for an inadmissible candidate.
        Runtime, transport, timeout or cancellation failures raise instead of
        posing as rejections.
        """
        with self.lock:
            already_resident = self.process is not None and self.process.poll() is None
            try:
                return _admission(self._request('candidate_admission', scene, candidate, settings,
                                                cancellation=cancellation))
            finally:
                if not already_resident:
                    self.close()

    def prepare(self, scene, settings, output_dir, emit, cancellation):
        candidate = {'id': 'initial', 'conductor_ids': list(scene['initial_conductor_ids'])}
        return self._request('prepare', scene, candidate, settings, output_dir, emit, cancellation)

    def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
        return self._request('evaluate', scene, candidate, settings, output_dir, emit, cancellation)

    def _request(self, operation, scene, candidate, settings, output_dir=None, emit=None, cancellation=None):
        from simulation.antenna_workspace import _settings
        from metaclaw_core.finite_window_contract import QUERY_SCHEMA,MODES as FINITE_MODES,REDUCTION_IMPLEMENTATIONS
        with self.lock:
            if isinstance(scene,dict) and scene.get('schema')==QUERY_SCHEMA:
                allowed={'seconds','host_memory_bytes','device_memory_bytes','storage_bytes','harp_mode','reduction_implementation'}
                if not isinstance(settings,dict) or set(settings)-allowed:
                    raise ValueError('Finite-window queries accept bounded resources and mode/implementation only')
                mode=settings.get('harp_mode',self.config['mode'])
                implementation=settings.get('reduction_implementation',self.config.get('reduction_implementation','auto'))
                if mode not in FINITE_MODES or implementation not in REDUCTION_IMPLEMENTATIONS:
                    raise ValueError('Unsupported finite-window mode or reduction implementation')
                checked=_settings({k:v for k,v in settings.items() if k not in ('harp_mode','reduction_implementation')},self.solver)
                settings={k:v for k,v in checked.items() if k in allowed}
                settings.update(harp_mode=mode,reduction_implementation=implementation)
            elif self.config['mode']=='whole_device_rom':
                allowed={'seconds','host_memory_bytes','device_memory_bytes','storage_bytes','harp_mode'}
                if not isinstance(settings,dict) or set(settings)-allowed:
                    raise ValueError('Reduced queries accept bounded resource settings only')
                checked=_settings(settings,self.solver)
                settings={k:v for k,v in checked.items() if k in allowed}
            else:settings = _settings(settings, self.solver)
            if cancellation is not None and cancellation.is_set():
                raise InterruptedError('Local antenna request cancelled before startup')
            began, ident = time.monotonic(), uuid.uuid4().hex
            static = operation in ('capabilities', 'candidate_admission','reduced_families')
            deadline = began+(min(STATIC_SECONDS, settings['seconds']) if static else settings['seconds'])
            self._start()
            folder = self.directory/'requests'/ident
            folder.mkdir()
            request = {'id': ident, 'operation': operation, 'scene': scene, 'candidate': candidate,
                       'settings': settings, 'output_dir': None if output_dir is None else str(Path(output_dir).resolve())}
            yaml_io.write_yaml(folder/'request.yaml', request, max_bytes=MAX_RECORD_BYTES)
            seen = set()
            try:
                while True:
                    if cancellation is not None and cancellation.is_set():
                        raise InterruptedError('Local antenna request cancelled; owned evaluator closed')
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Local antenna request exceeded its declared deadline; owned evaluator closed')
                    for path in sorted((folder/'events').glob('*.yaml')):
                        if path.name not in seen:
                            event = yaml_io.read_yaml(path)
                            if event.get('id') != ident:
                                raise ValueError('Local event identity mismatch')
                            if emit:
                                emit(event['event'])
                            seen.add(path.name)
                    response_path = folder/'response.yaml'
                    if response_path.exists():
                        response = yaml_io.read_yaml(response_path, max_bytes=MAX_RECORD_BYTES)
                        if response.get('id') != ident:
                            raise ValueError('Local result identity mismatch')
                        if response.get('status') != 'completed':
                            raise ValueError(str(response.get('error') or 'Local evaluator failed'))
                        return response['result']
                    if self.process.poll() is not None:
                        raise RuntimeError('Local evaluator bridge exited; retained bridge.log contains details')
                    time.sleep(.025)
            except BaseException as exc:
                yaml_io.write_yaml(folder/'owner-failure.yaml', {'id': ident, 'error': str(exc), 'type': type(exc).__name__})
                yaml_io.write_yaml(folder/'cancel.yaml', {'id': ident})
                self.close()
                raise

    def close(self):
        with self.lock:
            process = self.process
            try:
                if process is not None:
                    descendants = []
                    if os.name != 'nt' and process.poll() is None:
                        import psutil
                        try:
                            descendants = [(child, child.create_time()) for child in psutil.Process(process.pid).children(recursive=True)]
                        except psutil.Error:
                            pass
                    stop = self.directory/'stop.yaml'
                    if not stop.exists():
                        yaml_io.write_yaml(stop, {'stop': True})
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    # On Windows, nested numerical workers remain in this Job.
                    # On POSIX their owned sessions have distinct process groups;
                    # retain identities before terminating the bridge as well.
                    process.close()
                    for child, created in reversed(descendants):
                        try:
                            if child.create_time() == created and child.is_running():
                                child.kill()
                        except (OSError, psutil.Error):
                            pass
            finally:
                self.process = None
                if self.log is not None:
                    self.log.close()
                    self.log = None
        self.close_reduced_adapters()
