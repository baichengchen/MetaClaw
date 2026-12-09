"""Shared Antenna Studio job owner, independent of preset and native solver.

The paired antenna proxy is the only browser transport. GPU evaluations remain
owned by their configured worker; managed HFSS owns its local native lifecycle.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from metaclaw_core import yaml_io
import math
from pathlib import Path
import random
import re
import threading
import time
import uuid

from metaclaw_core.antenna_scene import (
    SOLVERS, validate_scene, validate_candidate, validate_result, score_result, validate_hfss_setup,
)
from metaclaw_core.antenna_experiment import (
    FIELD_OBJECTIVE, OBSERVER_SCHEMA, STATE_SCHEMA, protocol_bounds, record_size, run_experiment, validate_experiment,
    validate_field_observer, variant_settings,
)

ID = re.compile(r'[a-f0-9]{32}\Z')
# ado_field admits at most one token per request byte, plus the geometry
# role's 4096 output tokens and the system prompt; nothing is truncated.
EXPERIMENT_CONTEXT_TOKENS = 6144
# Largest context this workspace implementation requests for an ado_field job.
# A ceiling of this implementation, not a statement about any model: the
# configured model must itself provide the requested context.
EXPERIMENT_CONTEXT_CEILING = 131072
TERMINAL = frozenset({'succeeded', 'failed', 'cancelled', 'interrupted'})
DEFAULT_SETTINGS = {'seconds': 600, 'host_memory_bytes': 32*1024**3,
                    'device_memory_bytes': 16*1024**3, 'storage_bytes': 64*1024**3,
                    'time_steps': 500000, 'duration_ns': 20}
CATALOG = [
    {'id': 'pngf', 'label': 'PNGF', 'description': 'Prepared Maxwell Green operator with candidate PEC updates and CPU result checks.'},
    {'id': 'witwin_maxwell', 'label': 'WiTwin Maxwell', 'description': 'Native FDTD of the same physical scene and lumped port.'},
    {'id': 'harp_v1', 'label': 'HARP', 'description': 'Direct, hybrid, local reduced-response, adaptive, or prepared Whole-device reduced response; each route retains its actual mode and accuracy scope.',
     'modes':['direct','hybrid','hybrid_response','adaptive','whole_device_rom']},
    {'id': 'ansys_pyaedt', 'label': 'Ansys PyAEDT', 'description': 'Managed HFSS Driven Modal antenna solve with adaptive convergence.'},
]
METRIC_LIMITS = ['Objective uses only the requested S11 samples.',
                 'S11 does not establish radiation efficiency, realized gain or fabrication performance.',
                 'PEC conductors and the declared dielectric law are numerical assumptions.']


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def allowed_path(parts, method):
    if parts and parts[0]=='reduced':
        from simulation.antenna_reduced import allowed_path as reduced_path
        return reduced_path(parts[1:],method)
    if parts == ['catalog']:
        return method == 'GET'
    if len(parts)==3 and parts[0]=='profiles' and parts[1]=='harp-direct-surface-copper-60ghz-private-v1' and parts[2]=='close':
        return method=='POST'
    if len(parts)==4 and parts[0]=='jobs' and ID.fullmatch(parts[1]) and parts[2]=='artifacts' and parts[3] in ('payload','receipt','case','native_readback','fields'):
        return method=='GET'
    if parts in (['readiness'], ['preparations'], ['evaluations']):
        return method == 'POST'
    if parts == ['jobs']:
        return method in ('POST', 'GET')
    return (len(parts) in (2, 3) and parts[0] == 'jobs' and bool(ID.fullmatch(parts[1]))
            and (len(parts) == 2 and method == 'GET' or len(parts) == 3 and parts[2] == 'cancel' and method == 'POST'))


def _settings(value, solver, *, scene=None):
    optional = {'native_timeout_seconds', 'hfss_setup'} if solver == 'ansys_pyaedt' else set()
    if solver == 'harp_v1':
        optional.update(('harp_mode', 'dt_scale', 'field_observer','numerical_profile_id','profile_session_id','fresh_solve','source_contract_id','sampling_contract_id','output_roles'))
    if not isinstance(value, dict) or set(value)-set(DEFAULT_SETTINGS)-optional:
        raise ValueError('Unknown execution settings; client paths, commands and devices are not accepted')
    result = {**DEFAULT_SETTINGS, **({'seconds': 3600} if solver == 'ansys_pyaedt' else {}), **value}
    profile_fields={'profile_session_id','fresh_solve','source_contract_id','sampling_contract_id','output_roles'}
    if profile_fields.intersection(value) and 'numerical_profile_id' not in value:
        raise ValueError('Private profile settings require an explicit numerical_profile_id')
    if 'numerical_profile_id' in value:
        from simulation.antenna_preview import PROFILE,ROLES
        if value['numerical_profile_id']!=PROFILE:raise ValueError('Unknown numerical profile')
        if 'profile_session_id' in value and (not isinstance(value['profile_session_id'],str) or not ID.fullmatch(value['profile_session_id'])):raise ValueError('Invalid profile session')
        if value.get('fresh_solve') is not True:raise ValueError('Explicit fresh_solve required')
        if 'output_roles' in value and value['output_roles']!=list(ROLES):raise ValueError('Complete fixed output roster required')
        for name in ('source_contract_id','sampling_contract_id'):
            if name in value and (not isinstance(value[name],str) or not 1<=len(value[name])<=200):raise ValueError('Invalid profile contract identifier')
    if 'hfss_setup' in result:
        result['hfss_setup'] = validate_hfss_setup(result['hfss_setup'],
            frequencies_hz=scene['frequencies_hz'] if scene is not None else None)
    if solver == 'harp_v1' and 'harp_mode' in result:
        if result['harp_mode'] not in ('direct', 'hybrid', 'hybrid_response', 'adaptive', 'whole_device_rom'):
            raise ValueError('Unknown HARP mode')
    if 'dt_scale' in result:
        item = result['dt_scale']
        try:
            valid = type(item) in (int, float) and math.isfinite(item) and 0 < item <= 1
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError('dt_scale: expected finite value greater than 0 and at most 1')
    if 'field_observer' in result:
        # Opt-in grammar only; the adapter admits route, scene roster and probe support.
        result['field_observer'] = validate_field_observer(result['field_observer'])
    bounds = {'seconds': (1, 7200), 'host_memory_bytes': (64*1024**2, 256*1024**3),
              'device_memory_bytes': (64*1024**2, 128*1024**3), 'storage_bytes': (64*1024**2, 256*1024**3),
              'time_steps': (100, 500000), 'duration_ns': (.001, 100)}
    if solver == 'ansys_pyaedt':
        result.setdefault('native_timeout_seconds', 1800)
        bounds['native_timeout_seconds'] = (60, 7200)
    for key, (low, high) in bounds.items():
        item = result[key]
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or not low <= item <= high:
            raise ValueError(f'{key}: expected finite value between {low} and {high}')
        if key != 'duration_ns' and type(item) is not int:
            raise ValueError(f'{key}: expected integer')
    return result


def experiment_context_tokens(experiment):
    """Model context requested for every decision of one ado_field job, or a rejection before launch.

    One token per declared evidence byte plus the fixed output and prompt
    allowance. Above the implementation ceiling the request is rejected; the
    evidence bound is never lowered and nothing is truncated. A context within
    the ceiling is still only a request: the configured model's supported
    capacity is not queried or verified here and must be at least this large.
    """
    declared = experiment['limits']['max_evidence_bytes']
    tokens = declared+EXPERIMENT_CONTEXT_TOKENS
    if tokens > EXPERIMENT_CONTEXT_CEILING:
        raise ValueError(f'experiment.limits.max_evidence_bytes: {declared} bytes require a {tokens}-token model context, above '
                         f'the {EXPERIMENT_CONTEXT_CEILING}-token ceiling of this workspace implementation (at most '
                         f'{EXPERIMENT_CONTEXT_CEILING-EXPERIMENT_CONTEXT_TOKENS} bytes); nothing is truncated and ado_field '
                         'was not started. The configured model must still support the requested context')
    return tokens


def _write(path, value):
    if path.suffix != '.yaml':
        raise ValueError('New workspace records require YAML')
    if path.name == 'job.yaml':
        value = {'storage_schema': 'metaclaw.antenna-workspace-job/2', 'payload': value}
    yaml_io.write_yaml(path, value, overwrite=True, max_bytes=128*1024**2)


class RemoteAdapter:
    """Only explicit worker endpoints and owner-created evaluation IDs are used."""
    def __init__(self, solver, transport, poll_seconds=.5):
        self.solver, self.transport, self.poll_seconds = solver, transport, poll_seconds

    def capabilities(self, scene, settings):
        return self.transport(self.solver, 'workspace/readiness', {'scene': scene, 'solver': self.solver, 'settings': settings})

    def _run(self, operation, scene, candidate, settings, output_dir, emit, cancellation):
        started = time.monotonic()
        body = {'scene': scene, 'candidate': candidate, 'solver': self.solver,
                'settings': settings, 'operation': operation}
        row = self.transport(self.solver, 'workspace/evaluations', body)
        ident = row.get('id') if isinstance(row, dict) else None
        if not isinstance(ident, str) or not ID.fullmatch(ident):
            raise ValueError('Worker did not return an owned evaluation identity')
        _write(Path(output_dir)/'worker-request.yaml', {'solver': self.solver, 'id': ident, 'request': body, 'started': stamp()})
        cancel_sent = False
        try:
            while True:
                if row.get('id') != ident:
                    raise ValueError('Worker changed evaluation identity')
                emit({'stage': operation, 'worker_id': ident, 'worker_status': row.get('status'), 'details': row.get('progress')})
                if row.get('status') in TERMINAL:
                    _write(Path(output_dir)/'worker-terminal.yaml', row)
                    if row['status'] != 'succeeded':
                        raise ValueError(str(row.get('error') or 'Native worker '+row['status']))
                    if cancellation.is_set() or cancel_sent:
                        raise InterruptedError('Evaluation stopped; late native result was not published')
                    return row.get('result')
                elapsed = time.monotonic()-started
                if (cancellation.is_set() or elapsed >= settings['seconds']) and not cancel_sent:
                    self.transport(self.solver, 'workspace/evaluations/'+ident+'/cancel', {})
                    cancel_sent = True
                # The worker also has the immutable native deadline. This bound
                # covers a lost connection without claiming remote cleanup.
                if elapsed > settings['seconds']+60:
                    raise TimeoutError('Worker deadline exceeded; cleanup is unconfirmed, see retained worker identity')
                time.sleep(self.poll_seconds)
                row = self.transport(self.solver, 'workspace/evaluations/'+ident, None)
        except BaseException:
            if not cancel_sent:
                try:
                    self.transport(self.solver, 'workspace/evaluations/'+ident+'/cancel', {})
                except Exception as exc:
                    _write(Path(output_dir)/'cleanup-unconfirmed.yaml', {'id': ident, 'error': str(exc), 'at': stamp()})
            raise

    def prepare(self, scene, settings, output_dir, emit, cancellation):
        return self._run('prepare', scene, {'id': 'initial', 'conductor_ids': scene['initial_conductor_ids']}, settings, output_dir, emit, cancellation)

    def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
        return self._run('evaluate', scene, candidate, settings, output_dir, emit, cancellation)


class AntennaWorkspace:
    """One bounded optimization per runtime, durable candidate/result pairs."""
    def __init__(self, root, *, transport=None, adapters=None, proposer=None, default_model=None, experiment_proposer=None):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.rows, self.stops, self.threads = {}, {}, {}
        self.adapters = {} if adapters is None else dict(adapters)
        if transport is not None:
            for solver in ('pngf', 'witwin_maxwell'):
                self.adapters.setdefault(solver, RemoteAdapter(solver, transport))
        self.proposer = proposer or configured_proposal
        self.experiment_proposer = experiment_proposer or configured_experiment_proposal
        self.default_model = default_model or configured_model
        self._loaded = False
        self.closed = False

    def begin_shutdown_if_idle(self):
        """Atomically stop admission only after all candidate owners release."""
        with self.lock:
            self._load()
            reduced=getattr(self,'_reduced_workspace',None)
            if reduced is not None and reduced.active():return False
            if any(row['status'] not in TERMINAL for row in self.rows.values()) or any(thread.is_alive() for thread in self.threads.values()):
                return False
            self.closed = True
            return True

    def close(self):
        if not self.begin_shutdown_if_idle():
            raise RuntimeError('Antenna evaluations are active; finish or cancel them before runtime shutdown')
        reduced=getattr(self,'_reduced_workspace',None)
        if reduced is not None:reduced.close()
        for adapter in self.adapters.values():
            close = getattr(adapter, 'close', None)
            if callable(close):
                close()

    def _load(self):
        if self._loaded:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        paths = {path.parent: path for path in self.root.glob('*/job.json')}
        paths.update({path.parent: path for path in self.root.glob('*/job.yaml')})
        for path in sorted(paths.values()):
            if not ID.fullmatch(path.parent.name) or path.is_symlink() or path.parent.is_symlink() or path.stat().st_size > 128*1024**2:
                continue
            try:
                row = yaml_io.read_yaml(path, max_bytes=128*1024**2)
                if path.suffix == '.yaml':
                    if not isinstance(row, dict) or set(row) != {'storage_schema', 'payload'} or row['storage_schema'] != 'metaclaw.antenna-workspace-job/2':
                        raise ValueError('Unknown workspace job storage version')
                    row = row['payload']
                if not isinstance(row, dict):
                    raise ValueError('Workspace job must be a mapping')
                if row.get('id') != path.parent.name:
                    continue
                if isinstance(row.get('settings'), dict) and 'hfss_setup' in row['settings']:
                    # Saved settings remain a typed input after reopening; do
                    # not display invalid or wrong-engine native controls.
                    stored_scene = validate_scene(row.get('scene'))
                    _settings(row['settings'], row.get('solver'), scene=stored_scene)
                for record in row.get('candidates', []):
                    result = record['result']
                    if 'scene_ref' in result:
                        reference = result.pop('scene_ref')
                        if reference != {'id': row['scene']['id'], 'revision': row['scene']['revision']}:
                            raise ValueError('Stored candidate scene reference differs')
                        result['scene'] = row['scene']
                if row.get('status') not in TERMINAL:
                    row.update(status='interrupted', error='Runtime restarted. This run was not resumed; its worker retains its bounded deadline.', finished_at=stamp())
                    # No numerical resume: an attempt left open stays accounted as interrupted.
                    for attempt in row.get('experiment_ledger') or []:
                        if isinstance(attempt, dict) and attempt.get('status') in ('queued', 'running'):
                            attempt.update(status='interrupted', finished_at=row['finished_at'],
                                           message='Runtime restarted before this attempt finished; it was not resumed.')
                    _write(path.with_suffix('.yaml'), self.public(row))
                elif path.suffix == '.json':
                    # Preserve original evidence; import only after reconstruction.
                    _write(path.with_suffix('.yaml'), self.public(row))
                self.rows[row['id']] = row
            except (OSError, ValueError):
                continue
        self._loaded = True

    def _adapter(self, solver):
        if solver == 'ansys_pyaedt' and solver not in self.adapters:
            from simulation.antenna_hfss import HfssAntennaAdapter
            self.adapters[solver] = HfssAntennaAdapter()
        if solver not in self.adapters:
            raise ValueError('Selected solver has no configured execution adapter')
        return self.adapters[solver]

    def catalog(self):
        result = {'schema': 'metaclaw.antenna-solvers/1', 'solvers': deepcopy(CATALOG),
                'defaults': {'ga': {'seed': 42, 'max_evaluations': 16, 'max_seconds': 1800},
                             'ado': {'seed': 42, 'max_evaluations': 8, 'max_seconds': 1800}},
                'execution_defaults': deepcopy(DEFAULT_SETTINGS), 'default_model': self.default_model(),
                'metric_limits': METRIC_LIMITS}
        profile=getattr(self.adapters.get('harp_v1'),'profiles',None)
        if callable(profile):result['preview_profiles']=profile()
        return result

    def readiness(self, body):
        if not isinstance(body, dict) or set(body) != {'scene', 'solver', 'settings'} or body['solver'] not in SOLVERS:
            raise ValueError('Supply only scene, solver and settings')
        scene, solver = validate_scene(body['scene']), body['solver']
        settings = _settings(body['settings'], solver, scene=scene)
        try:
            response = self._adapter(solver).capabilities(scene, settings)
            if not isinstance(response, dict) or response.get('solver') != solver or type(response.get('ready')) is not bool:
                raise ValueError('Solver readiness returned an invalid identity or state')
        except (OSError, ValueError, ImportError) as exc:
            response = {'solver': solver, 'ready': False, 'requirements': [{'code': 'EXECUTION_UNAVAILABLE', 'message': str(exc)}], 'limits': {}, 'resource': {}}
        response['requirements'] = [item if isinstance(item, dict) and isinstance(item.get('code'), str) and isinstance(item.get('message'), str)
                                    else {'code': 'NATIVE_PREREQUISITE', 'message': str(item)} for item in response.get('requirements', [])]
        if isinstance(response.get('limits'), list):
            response['limits'] = {'notes': response['limits']}
        return {**response, 'settings': settings, 'scene_id': scene['id'], 'scene_revision': scene['revision'], 'metric_limits': METRIC_LIMITS}

    def _update(self, ident, **changes):
        with self.lock:
            self.rows[ident].update(changes, updated_at=stamp())
            _write(self.root/ident/'job.yaml', self.public(self.rows[ident]))

    def start(self, body, *, prepare=False, evaluate=False):
        if prepare and evaluate:
            raise ValueError('Choose one operation')
        field = not (prepare or evaluate) and isinstance(body, dict) and body.get('algorithm') == 'ado_field'
        expected = ({'scene', 'candidate', 'solver', 'settings'} if evaluate else
                    {'scene', 'solver', 'settings'} if prepare else
                    {'scene', 'solver', 'algorithm', 'seed', 'max_evaluations', 'max_seconds', 'settings'})
        if not isinstance(body, dict) or not expected <= set(body) or set(body)-expected-({'model', 'goal'} if not (prepare or evaluate) else set())-({'experiment'} if field else set()):
            raise ValueError('Supply the scene, solver and resolved bounded run controls')
        solver = body['solver']
        if solver not in SOLVERS:
            raise ValueError('Unknown solver')
        scene = validate_scene(body['scene'])
        settings = _settings(body['settings'], solver, scene=scene)
        exact_candidate = validate_candidate(scene, body['candidate']) if evaluate else None
        algorithm = 'evaluate' if evaluate else 'prepare' if prepare else body['algorithm']
        if not (prepare or evaluate) and algorithm not in ('ga', 'ado', 'ado_field'):
            raise ValueError('Choose ga, ado or ado_field')
        seed, count, seconds = ((42, 1, settings['seconds']) if evaluate else
                               (42, 0, settings['seconds']) if prepare else
                               (body['seed'], body['max_evaluations'], body['max_seconds']))
        if type(seed) is not int or not 0 <= seed <= 2**31-1 or type(count) is not int or not 0 <= count <= 128 or (not prepare and count < 1) or type(seconds) is not int or not 1 <= seconds <= 14400:
            raise ValueError('Invalid seed/evaluation/time budget; limits are 128 evaluations and 14400 seconds')
        model = (body.get('model') or self.default_model()) if algorithm in ('ado', 'ado_field') else None
        goal = body.get('goal', 'Improve the declared sampled S11 matching objective while preserving fixed physics.')
        if not isinstance(goal, str) or len(goal) > 4000:
            raise ValueError('Goal must be text of at most 4000 characters')
        if algorithm in ('ado', 'ado_field') and (not isinstance(model, str) or not 1 <= len(model) <= 256):
            raise ValueError('Choose an installed model in LLM backend for Antenna Studio')
        experiment = self._experiment_request(body, scene, solver, settings) if field else None
        if field and 'goal' not in body and experiment['objective']['kind'] == FIELD_OBJECTIVE:
            # Untrusted context text only; it never changes the frozen objective.
            goal = 'Reduce the declared field-target objective while preserving fixed physics.'
        with self.lock:
            self._load()
            if self.closed:
                raise ValueError('Antenna workspace is shutting down; no new operation was accepted')
            reduced=getattr(self,'_reduced_workspace',None)
            if reduced is not None and reduced.active():
                raise ValueError('A whole-device response run is active; stop it before starting another')
            if any(row['status'] not in TERMINAL for row in self.rows.values()) or any(thread.is_alive() for thread in self.threads.values()):
                raise ValueError('An Antenna Studio run is active; stop it before starting another')
            if field and not callable(getattr(self._adapter(solver), 'candidate_admission', None)):
                raise ValueError('The selected solver adapter has no exact candidate admission; ado_field was not started and legacy candidate validation was not substituted')
            ready = self.readiness({'scene': scene, 'solver': solver, 'settings': settings})
            if not ready['ready']:
                raise ValueError('; '.join(str(item.get('message', item)) if isinstance(item, dict) else str(item) for item in ready.get('requirements', [])) or 'Selected solver is not ready')
            ident, now = uuid.uuid4().hex, stamp()
            row = {'schema': 'metaclaw.antenna-workspace-job/1', 'id': ident, 'status': 'queued', 'scene': scene,
                   'solver': solver, 'algorithm': algorithm, 'seed': seed, 'max_evaluations': count, 'max_seconds': seconds,
                   'settings': settings, 'model': model if algorithm in ('ado', 'ado_field') else None, 'goal': goal,
                   'created_at': now, 'updated_at': now, 'candidates': [], 'decisions': [], 'best_candidate_id': None,
                   'progress': {'stage': 'queued', 'evaluations': 0}, 'error': None, 'resources': {}, 'readiness': ready}
            if exact_candidate is not None:
                row['requested_candidate'] = exact_candidate
            if field:
                self._experiment_admission(row, experiment)
            self.rows[ident], self.stops[ident] = row, threading.Event()
            _write(self.root/ident/'job.yaml', self.public(row))
            thread = threading.Thread(target=self._run, args=(ident,), name='antenna-workspace-'+ident[:8], daemon=True)
            self.threads[ident] = thread
            thread.start()
            return deepcopy(row)

    @staticmethod
    def _experiment_request(body, scene, solver, settings):
        """Frozen ado_field inputs; nothing is defaulted and no other route is substituted."""
        if 'experiment' not in body:
            raise ValueError('ado_field requires its frozen experiment configuration')
        if solver != 'harp_v1' or settings.get('harp_mode') != 'direct' or 'field_observer' not in settings:
            raise ValueError('ado_field requires harp_v1 with explicit harp_mode direct and settings.field_observer')
        experiment = validate_experiment(body['experiment'], scene, settings)
        experiment_context_tokens(experiment)
        for variant in experiment['verification']['variants']:
            _settings(variant_settings(settings, variant), solver)
        return experiment

    def _experiment_admission(self, row, experiment):
        """Pin the negotiated route and bound the whole protocol before the job exists."""
        ready, solver = row['readiness'], row['solver']
        route = ready.get('route')
        if (not isinstance(route, dict) or set(route) != {'solver', 'mode', 'device', 'precision'}
                or any(not isinstance(item, str) or not item for item in route.values())
                or route['solver'] != solver or route['mode'] != 'direct'):
            raise ValueError('Readiness did not report an exact harp_v1 direct execution route; ado_field cannot bind its results')
        negotiated = ready.get('field_observer')
        if not isinstance(negotiated, dict) or negotiated.get('schema') != OBSERVER_SCHEMA:
            raise ValueError('Readiness did not negotiate the field observer; an S11-only runtime cannot start ado_field')
        resolved = ready.get('limits')
        for variant in experiment['verification']['variants']:
            if isinstance(resolved, dict) and all(key in resolved and resolved[key] == item for key, item in variant['settings'].items()):
                raise ValueError(f'Verification variant {variant["id"]} equals the resolved base numerical settings; same-setting repeats are not refinement variants')
        row.update(experiment=experiment, experiment_ledger=[], acceptance_scope=experiment['acceptance']['scope'])
        bounds = protocol_bounds(row['scene'], row['settings'], experiment, row['max_evaluations'], solver=solver,
                                 goal=row['goal'], overhead=record_size(self.public(row)))
        row['experiment_state'] = {'schema': STATE_SCHEMA, 'stage': 'queued', 'bounds': bounds}

    def get(self, ident):
        with self.lock:
            self._load()
            if not isinstance(ident, str) or not ID.fullmatch(ident) or ident not in self.rows:
                raise KeyError('Unknown Antenna Studio job')
            return deepcopy(self.rows[ident])

    def cancel(self, ident):
        row = self.get(ident)
        if row['status'] not in TERMINAL:
            self.stops[ident].set()
            self._update(ident, progress={**row['progress'], 'stage': 'stopping'})
        return self.get(ident)

    def _run(self, ident):
        row, stop = self.get(ident), self.stops[ident]
        scene, solver = row['scene'], row['solver']
        adapter = self._adapter(solver)
        start = time.monotonic()
        deadline = start+row['max_seconds']
        timer = threading.Timer(row['max_seconds'], stop.set)
        timer.daemon = True
        timer.start()
        records, decisions, best = [], [], None
        seen, usage = set(), {}
        rng = random.Random(row['seed'])
        protected = set(row['readiness'].get('resource', {}).get('protected_conductor_ids', []))
        elements = sorted(item['id'] for item in scene['conductors'] if item['role'] == 'design' and item['id'] not in protected)
        def emit(value):
            self._update(ident, progress={**value, 'evaluations': len(records), 'elapsed_seconds': time.monotonic()-start})
        def remaining_settings():
            remaining = math.floor(deadline-time.monotonic())
            if remaining < 1 or stop.is_set():
                raise InterruptedError('Run time budget exhausted' if remaining < 1 else 'Run stopped')
            return {**row['settings'], 'seconds': min(remaining, row['settings']['seconds'])}
        try:
            self._update(ident, status='running', started_at=stamp())
            if row['algorithm'] == 'prepare':
                output = self.root/ident/'preparation'
                output.mkdir()
                result = adapter.prepare(scene, remaining_settings(), output, emit, stop)
                if stop.is_set():
                    raise InterruptedError('Preparation stopped')
                self._update(ident, preparation=result, status='succeeded')
                return
            if row['algorithm'] == 'ado_field':
                self._run_experiment(ident, row, adapter, stop, start, deadline, usage)
                return
            for index in range(row['max_evaluations']):
                settings = remaining_settings()
                if row['algorithm'] == 'evaluate':
                    selected = list(row['requested_candidate']['conductor_ids'])
                elif index == 0:
                    selected = list(scene['initial_conductor_ids'])
                elif row['algorithm'] == 'ado':
                    if not elements:
                        self._update(ident, completion_reason='The declared scene has no mutable elements outside the protected feed')
                        break
                    proposal, receipt = self.proposer(scene=scene, incumbent=best, history=records[-8:], model=row['model'],
                        goal=row['goal'], seed=row['seed'], index=index, seconds=min(120, settings['seconds']), eligible_ids=elements)
                    decisions.append({'index': index, 'proposal': proposal, 'receipt': receipt, 'at': stamp()})
                    self._update(ident, decisions=deepcopy(decisions))
                    if not isinstance(proposal, dict) or set(proposal) != {'conductor_ids', 'reason'} or not isinstance(proposal['reason'], str) or not 1 <= len(proposal['reason']) <= 1000:
                        raise ValueError('ADO returned an invalid candidate contract; no repair or GA fallback was performed')
                    selected = proposal['conductor_ids']
                else:
                    selected = self._genetic_candidate(scene, elements, records, seen, rng)
                    if selected is None:
                        self._update(ident, completion_reason='No new valid candidate was found within 128 bounded genetic proposals')
                        break
                candidate = validate_candidate(scene, {'id': row['requested_candidate']['id'] if row['algorithm'] == 'evaluate' else f'c{index:06d}', 'conductor_ids': selected})
                if protected.intersection(candidate['conductor_ids']):
                    raise ValueError('Candidate selects a conductor that intersects the protected finite feed aperture')
                key = tuple(sorted(candidate['conductor_ids']))
                if key in seen:
                    raise ValueError('ADO repeated an evaluated candidate; no additional solver job or fallback was started')
                seen.add(key)
                output = self.root/ident/candidate['id']
                output.mkdir()
                _write(output/'input.yaml', {'scene': scene, 'candidate': candidate, 'solver': solver, 'settings': settings})
                emit({'stage': 'evaluating', 'candidate': candidate})
                result = adapter.evaluate(scene, candidate, remaining_settings(), output, emit, stop)
                if stop.is_set() or time.monotonic() >= deadline:
                    raise InterruptedError('Run stopped; late candidate result was retained only by the native worker')
                result = validate_result(scene, candidate, solver, result)
                # Reuse the already immutable scene object in memory and the
                # job manifest; per-candidate result files retain it in full.
                result['scene'] = scene
                score = score_result(scene, result)
                record = {'candidate': candidate, 'result': result, 'score': score, 'completed_at': stamp()}
                _write(output/'result.yaml', record)
                records.append(record)
                if best is None or score['value'] < best['score']['value']:
                    best = record
                self._update(ident, candidates=deepcopy(records), best_candidate_id=best['candidate']['id'],
                    progress={'stage': 'candidate_completed', 'evaluations': len(records), 'elapsed_seconds': time.monotonic()-start})
            self._update(ident, status='succeeded', completion_reason=self.get(ident).get('completion_reason', 'Requested evaluation budget completed'))
        except InterruptedError as exc:
            self._update(ident, status='cancelled', error=str(exc), incomplete=True)
        except Exception as exc:
            self._update(ident, status='cancelled' if stop.is_set() else 'failed', error=str(exc), incomplete=True)
        finally:
            timer.cancel()
            released = None
            close = getattr(adapter, 'close', None)
            if callable(close):
                try:
                    release=getattr(adapter,'release_job',None)
                    if callable(release):
                        released=release(row['settings'],self.get(ident)['status']=='succeeded')
                    else:close();released = True
                except Exception as exc:
                    released = False
                    final = self.get(ident)
                    prior = final.get('error')
                    message = f'Adapter resource cleanup failed: {type(exc).__name__}: {exc}'
                    self._update(ident, status='failed', incomplete=True,
                        error=f'{prior}; {message}' if prior else message)
            final = self.get(ident)
            self._update(ident, finished_at=stamp(), resources={'elapsed_seconds': time.monotonic()-start,
                'native_evaluations_completed': len(records), 'model_calls': len(decisions),
                'adapter_resources_released': released, **usage},
                progress={**final['progress'], 'stage': final['status'],
                          'evaluations': usage.get('native_evaluations_attempted', len(records))})

    def _run_experiment(self, ident, row, adapter, stop, start, deadline, usage):
        """Compose the solver-neutral experiment controller with this job's adapter, model port and record.

        The controller owns every decision; this method only dispatches its
        operations and retains their exact inputs and outputs per attempt.
        """
        solver, experiment, folder = row['solver'], row['experiment'], self.root/ident
        context_tokens = experiment_context_tokens(experiment)

        def emit(value):
            # Native phase events are live progress only; the durable record changes at ledger transitions.
            with self.lock:
                self.rows[ident].update(updated_at=stamp(), progress={
                    **value, 'evaluations': usage.get('native_evaluations_attempted', 0), 'elapsed_seconds': time.monotonic()-start})

        def retain(path, value, otherwise=None):
            """Best-effort attempt record; the ledger already states the outcome."""
            try:
                _write(path, value)
            except (OSError, ValueError, TypeError, RecursionError) as exc:
                if otherwise is not None:
                    retain(path, {**otherwise, 'unretained': f'{type(exc).__name__}: {exc}'})

        def evaluate(scene, candidate, settings, attempt, kind):
            output = folder/attempt
            output.mkdir()
            _write(output/'input.yaml', {'scene': scene, 'candidate': candidate, 'solver': solver, 'settings': settings,
                                         'attempt_id': attempt, 'kind': kind})
            emit({'stage': 'evaluating', 'candidate': candidate, 'attempt_id': attempt, 'kind': kind})
            try:
                result = adapter.evaluate(scene, candidate, settings, output, emit, stop)
            except BaseException as exc:
                retain(output/'failure.yaml', {'attempt_id': attempt, 'error_type': type(exc).__name__, 'error': str(exc), 'at': stamp()})
                raise
            if stop.is_set() or time.monotonic() >= deadline:
                raise InterruptedError('Run stopped; late native result was retained only by the native worker')
            # The complete native result as returned; the job ledger states whether it was admitted.
            _write(output/'result.yaml', {'attempt_id': attempt, 'kind': kind, 'candidate': candidate, 'result': result,
                                          'returned_at': stamp()})
            return result

        def propose(evidence, schema, index, seconds):
            output, seconds = folder/f'm{index:06d}', min(120, seconds)
            output.mkdir()
            _write(output/'request.yaml', {'decision_index': index, 'role': 'geometry', 'model': row['model'], 'seed': row['seed'],
                                           'timeout_seconds': seconds, 'context_tokens': context_tokens,
                                           'evidence': evidence, 'response_schema': schema})
            try:
                reply, receipt = self.experiment_proposer(evidence=evidence, schema=schema, model=row['model'], seed=row['seed'],
                                                          index=index, seconds=seconds, context_tokens=context_tokens)
            except BaseException as exc:
                retain(output/'response.yaml', {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc), 'at': stamp()})
                raise
            retain(output/'response.yaml', {'status': 'returned', 'reply': reply, 'receipt': receipt, 'at': stamp()},
                   otherwise={'status': 'returned', 'reply_type': type(reply).__name__, 'at': stamp()})
            return reply, receipt

        def publish(snapshot):
            budget = snapshot['experiment_state']['budget']
            usage.update(native_evaluations_attempted=budget['solve_attempts'],
                         native_evaluations_completed=budget['solves_completed'],
                         native_evaluations_failed=budget['solves_failed'], model_calls=budget['model_attempts'],
                         model_rejections=budget['model_rejections'], candidate_admissions=budget['admissions'],
                         operation_seconds=dict(budget['seconds']))
            self._update(ident, **snapshot, progress={
                'stage': snapshot['experiment_state']['stage'], 'evaluations': budget['solve_attempts'],
                'candidates': len(snapshot['candidates']), 'model_attempts': budget['model_attempts'],
                'elapsed_seconds': time.monotonic()-start})

        outcome = run_experiment(row['scene'], row['settings'], experiment, solver=solver, route=row['readiness']['route'],
                                 max_evaluations=row['max_evaluations'], deadline=deadline, goal=row['goal'],
                                 overhead=tuple(row['experiment_state']['bounds']['record_capacity']['overhead']),
                                 admit=adapter.candidate_admission, evaluate=evaluate, propose=propose, publish=publish,
                                 cancellation=stop)
        changes = {'status': outcome['status']}
        if outcome['status'] != 'succeeded':
            changes.update(error=outcome['completion_reason'], incomplete=True)
        self._update(ident, **changes)

    @staticmethod
    def _genetic_candidate(scene, elements, records, seen, rng):
        """Small elitist population, uniform crossover and bounded bit mutation."""
        if not elements:
            return None
        parents = sorted(records, key=lambda row: row['score']['value'])[:8]
        for _ in range(128):
            first, second = rng.choice(parents), rng.choice(parents)
            a, b = set(first['candidate']['conductor_ids']), set(second['candidate']['conductor_ids'])
            child = {item for item in elements if item in (a if rng.random() < .5 else b)}
            for item in rng.sample(elements, min(len(elements), 1+rng.randrange(min(4, len(elements))))):
                child.symmetric_difference_update({item})
            selected = sorted(child)
            if tuple(selected) in seen:
                continue
            try:
                validate_candidate(scene, {'id': 'proposal', 'conductor_ids': selected})
                return selected
            except ValueError:
                continue
        return None

    def dispatch(self, parts, method, body=None):
        if not allowed_path(parts, method):
            raise KeyError('Unknown workspace route')
        if parts[0]=='reduced':
            from simulation.antenna_reduced import ReducedWorkspace
            with self.lock:
                if self.closed:raise ValueError('Antenna workspace is shutting down')
                self._load()
                if parts[1:]==['evaluations'] and (any(row['status'] not in TERMINAL for row in self.rows.values()) or any(thread.is_alive() for thread in self.threads.values())):
                    raise ValueError('An Antenna Studio run is active; stop it before starting another')
                if not hasattr(self,'_reduced_workspace'):
                    self._reduced_workspace=ReducedWorkspace(self.root/'whole-device',self._adapter('harp_v1'))
                owner=self._reduced_workspace
                if parts[1:]==['evaluations']:return owner.dispatch(parts[1:],method,body)
            return owner.dispatch(parts[1:],method,body)
        if parts == ['catalog']:
            return self.catalog()
        if parts[0]=='profiles':
            if body!={}:raise ValueError('Profile close accepts an empty object')
            with self.lock:
                self._load()
                if any(r['status'] not in TERMINAL for r in self.rows.values()) or any(t.is_alive() for t in self.threads.values()):raise ValueError('Cancel or finish active evaluation before closing its session')
                owner=self._adapter('harp_v1')
                close=getattr(owner,'close_preview',None)
                if not callable(close):raise ValueError('Private preview is not configured')
                return close()
        if len(parts)==4 and parts[2]=='artifacts':
            from simulation.antenna_preview import artifact
            owner=self._adapter('harp_v1')
            return artifact(self.get(parts[1]),parts[3],self.root/parts[1],owner.root)
        if parts == ['readiness']:
            return self.readiness(body)
        if parts == ['preparations']:
            return self.public(self.start(body, prepare=True))
        if parts == ['evaluations']:
            return self.public(self.start(body, evaluate=True))
        if parts == ['jobs']:
            if method == 'POST':
                return self.public(self.start(body))
            with self.lock:
                self._load()
                return {'jobs': [{key: row.get(key) for key in ('id', 'solver', 'algorithm', 'status', 'created_at', 'best_candidate_id')}
                                 for row in sorted(self.rows.values(), key=lambda row: row['created_at'], reverse=True)[:50]]}
        if len(parts) == 3:
            if body != {}:
                raise ValueError('Cancel accepts an empty object only')
            return self.public(self.cancel(parts[1]))
        return self.public(self.get(parts[1]))

    @staticmethod
    def public(row):
        """The HTTP job carries its immutable scene once, not per evaluation."""
        result = deepcopy(row)
        for record in result['candidates']:
            bound_scene = record['result'].pop('scene')
            if bound_scene != result['scene']:
                raise ValueError('Stored result scene differs from its owning job')
            record['result']['scene_ref'] = {'id': bound_scene['id'], 'revision': bound_scene['revision']}
            preview=record['result'].get('evidence',{}).get('runtime_preview')
            if isinstance(preview,dict):
                preview['artifacts']={role:{'url':f"/api/antenna/live/workspace/jobs/{row['id']}/artifacts/{role}",'bytes':entry['bytes']}
                    for role,entry in preview.get('artifacts',{}).items() if role in ('payload','receipt','case','native_readback')}
                preview['field_view_url']=f"/api/antenna/live/workspace/jobs/{row['id']}/artifacts/fields"
        return result


def configured_model():
    from simulation.ado_api import configured_local_model
    return configured_local_model()


def configured_proposal(*, scene, incumbent, history, model, goal, seed, index, seconds, eligible_ids):
    from simulation.ado_api import ConfiguredOllamaClient
    ids = eligible_ids
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['conductor_ids', 'reason'],
              'properties': {'conductor_ids': {'type': 'array', 'uniqueItems': True, 'maxItems': len(ids), 'items': {'enum': ids}},
                             'reason': {'type': 'string', 'minLength': 1, 'maxLength': 1000}}}
    evidence = {'task': 'Choose the complete next set of design conductor IDs. Fixed PEC, materials, feed, mesh and frequencies cannot change. Use only actual solver feedback. Do not repeat a prior candidate.',
                'goal': goal, 'scene': scene,
                'incumbent': {'candidate': incumbent['candidate'], 'score': incumbent['score']},
                'history': [{'candidate': row['candidate'], 'score': row['score']} for row in history],
                'metric_limits': METRIC_LIMITS}
    return ConfiguredOllamaClient().propose(role='geometry', model=model, evidence=evidence, schema=schema,
        master_seed=seed, decision_index=index, timeout_seconds=seconds, context_tokens=32768)


def configured_experiment_proposal(*, evidence, schema, model, seed, index, seconds, context_tokens):
    """One actual configured model call choosing a controller-enumerated experiment.

    The evidence carries the explicit task, measured data and legal experiment
    IDs; the reply is validated by the experiment controller. One complete
    YAML fence is accepted and recorded in the receipt; nothing is retried.
    ``context_tokens`` is requested as given, within the workspace ceiling;
    the model must actually support it, which the receipt cannot verify.
    """
    from simulation.ado_api import ConfiguredOllamaClient
    return ConfiguredOllamaClient().propose(role='geometry', model=model, evidence=evidence, schema=schema,
        master_seed=seed, decision_index=index, timeout_seconds=seconds, context_tokens=context_tokens,
        response_envelope='optional_yaml_fence')
