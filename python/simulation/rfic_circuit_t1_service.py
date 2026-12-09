"""RFIC circuit T1 (compact-circuit ADO) studies on the existing runtime.

This application service imports no solver namespace. A known owned worker
module describes readiness, freezes paired campaigns, and runs native circuit
trials, model rounds, search, reconciliation and comparison. The runtime owns
identity, owner scoping, one bounded job at a time, cancellation delivery,
restart recovery and admission of each job's own bound record.

Reads never launch work: readiness runs only the worker's read-only
description, and every other worker invocation is an explicit, owned job.
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from metaclaw_core import owned_process, yaml_io
try:
    from .rfic_service import RficService, RficNotFoundError, RUN_ID, TERMINAL, utc_now
except ImportError:
    from rfic_service import RficService, RficNotFoundError, RUN_ID, TERMINAL, utc_now

READINESS_SCHEMA = 'metahz.rfic-circuit-t1-runtime-readiness/1'
CREATE_SCHEMA = 'metahz.rfic-circuit-t1-create/1'
SUBMIT_SCHEMA = 'metahz.rfic-circuit-t1-submit/1'
PAIR_SCHEMA = 'metahz.rfic-circuit-t1-pair/1'
JOB_SCHEMA = 'metahz.rfic-circuit-t1-job/1'
REQUEST_SCHEMA = 'metahz.rfic-circuit-t1-job-request/1'
RESULT_SCHEMA = 'metahz.rfic-circuit-t1-job-result/1'
PROGRESS_SCHEMA = 'metahz.rfic-circuit-t1-job-progress/1'
SNAPSHOT_SCHEMA = 'metahz.rfic-circuit-t1-job-snapshot/1'
RECORD_SCHEMA = 'metahz.rfic-circuit-t1-job-record/1'
COMPARISON_RECORD_SCHEMA = 'metahz.rfic-circuit-t1-comparison-record/1'
CATALOG_SCHEMA = 'metahz.rfic-circuit-t1-catalog/1'
CONFIG_SCHEMA = 'metaclaw.rfic-circuit-t1-worker/1'
SHARED_CONFIG_SCHEMA = 'metaclaw.rfic-native-worker/1'

PAIR_ID = re.compile(r't1pair_[0-9]{8}t[0-9]{9}_[0-9a-f]{6}\Z')
CAMPAIGN_ID = re.compile(r't1(?:ado|ctl)_[0-9]{8}t[0-9]{9}_[0-9a-f]{6}\Z')
MODEL_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z')
ARMS = ('control', 'ado')
ARM_PREFIX = {'control': 't1ctl_', 'ado': 't1ado_'}
# Each operation's report schema and hard worker ceiling. Arm runs are bounded
# inside the worker by the campaign deadline (10800 s) and commit margin; the
# runtime ceiling below only guards a worker that stopped honoring it.
OPERATIONS = {
    'init': dict(arm=False, seconds=300, report='metahz.rfic-circuit-t1-pair-init/1',
                 outcomes=frozenset({'completed', 'failed'})),
    'smoke': dict(arm=False, seconds=1500, report='metahz.rfic-circuit-t1-smoke-report/1',
                  outcomes=frozenset({'completed', 'partial', 'paused', 'blocked', 'failed'})),
    'status': dict(arm=True, seconds=180, report='metahz.rfic-circuit-t1-arm-report/1',
                   outcomes=frozenset({'completed', 'failed'})),
    'run': dict(arm=True, seconds=11700, report='metahz.rfic-circuit-t1-arm-report/1',
                outcomes=frozenset({'completed', 'partial', 'paused', 'blocked', 'deadline_reached', 'failed'})),
    'reconcile': dict(arm=True, seconds=300, report='metahz.rfic-circuit-t1-reconcile-report/1',
                      outcomes=frozenset({'completed', 'blocked', 'failed'})),
    'compare': dict(arm=False, seconds=3600, report='metahz.rfic-circuit-t1-comparison-report/1',
                    outcomes=frozenset({'completed', 'partial', 'paused', 'blocked', 'failed'})),
}
# Fixed charged-attempt limits of the reviewed program (native, model); never taken from a worker.
ARM_LIMITS = {'control': (38, 0), 'ado': (38, 18)}
STAGE_LIMITS = {'smoke': (3, 0), 'compare': (10, 0)}
# After an admitted completed comparison the searches are frozen; read-only inspection stays allowed.
FROZEN_AFTER_COMPARISON = frozenset({'run', 'reconcile'})
USER_OPERATIONS = frozenset(OPERATIONS) - {'init'}
USAGE_KEYS = ('charged_native_attempts', 'native_attempt_limit', 'live_model_rounds',
              'model_requests', 'model_request_limit')
PUBLIC_STATUSES = frozenset({'queued', 'running', 'cancelling', 'completed', 'partial', 'paused',
                             'blocked', 'deadline_reached', 'failed', 'cancelled', 'interrupted', 'unverifiable'})
UNVERIFIABLE = ('This job record can no longer be verified against its own run directory or paired study. '
                'It is not displayed as a result.')
INTERRUPTED = ('The runtime stopped before this job finished. Nothing was rerun. The study may hold an '
               'uncertain native or model operation: inspect it with a status job. Reconcile resolves only closed '
               'receipts; a receipt still recorded as running keeps that arm or stage blocked.')


def _now_stamp() -> str:
    moment = datetime.now(timezone.utc)
    return moment.strftime('%Y%m%dt%H%M%S') + f'{moment.microsecond // 1000:03d}'


def _closed(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f'{label} requires exactly {sorted(keys)}')
    return value


def _count(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f'{label} must be a nonnegative integer')
    return value


def _text(value, label, *, limit=4000, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or len(value) > limit or '\0' in value:
        raise ValueError(f'{label} must be bounded text')
    return value


def _instant(value, label):
    try:
        moment = datetime.fromisoformat(_text(value, label, limit=64))
    except ValueError:
        raise ValueError(f'{label} must be an ISO 8601 timestamp') from None
    if moment.utcoffset() is None:
        raise ValueError(f'{label} must carry an explicit timezone')
    return moment


def _pair_id(value):
    if not isinstance(value, str) or not PAIR_ID.fullmatch(value):
        raise RficNotFoundError('Unknown circuit study')
    return value


class RficCircuitT1Service(RficService):
    """Owned T1 jobs; the worker computes, this runtime admits bound records."""
    WORKER_MODULE = 'metaclaw_solvers.rfic_amplifier.circuit_t1_worker'
    DESCRIBE_TIMEOUT = 60
    READINESS_CACHE_SECONDS = 10.0
    HEARTBEAT_SECONDS = 5
    POLL_SECONDS = 0.1
    # A synchronous model request may take its full 90 s bound; the worker then
    # needs its 120 s commit margin to record cleanup before it exits.
    CANCEL_GRACE_SECONDS = 240
    WORKER_UNAVAILABLE_MESSAGE = ('This runtime does not include the circuit design (ADO) worker. '
        'Use a MetaClaw runtime that ships the RFIC circuit T1 modules.')

    def __init__(self, root, *, admission_guard=nullcontext, shared_native_config=None):
        self.shared_native_config = Path(shared_native_config).resolve() if shared_native_config else None
        self._readiness_cache = None
        self._describe_lock = threading.Lock()
        self._verified = {}
        super().__init__(root, admission_guard=admission_guard)
        self.catalog = self.root / 'catalog'
        # Short study directories keep the core's deep verification layout inside
        # Windows path limits under an installed runtime; identity stays in the catalog.
        self.pairs_root = self.root / 'p'
        for directory in (self.catalog, self.pairs_root):
            if directory.is_symlink():
                raise ValueError('Circuit study storage cannot be a symbolic link')
            directory.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ worker
    def _worker_environment(self):
        """Explicit, non-secret native dependency paths only.

        A T1-specific configuration takes precedence. Otherwise only the
        dependency locations of the shared RFIC native configuration are used;
        its amplifier run plan, ledger and qualification pointers are never
        forwarded. No configuration is created by a read.
        """
        env = RficService._worker_environment(self)
        names = {'dependencies_root': 'METACLAW_RFIC_DEPENDENCIES', 'ngspice_executable': 'METACLAW_RFIC_NGSPICE'}
        own = self.root / 'native-worker.yaml'
        if own.is_symlink() or own.exists() and not own.is_file():
            raise ValueError('Circuit T1 worker configuration must be a regular file')
        if own.exists():
            config = yaml_io.read_yaml(own, max_bytes=16 * 1024)
            if not isinstance(config, dict) or config.get('schema') != CONFIG_SCHEMA or set(config) - {'schema', *names}:
                raise ValueError('Invalid circuit T1 worker configuration')
        elif self.shared_native_config is not None and (self.shared_native_config.exists() or self.shared_native_config.is_symlink()):
            if self.shared_native_config.is_symlink() or not self.shared_native_config.is_file():
                raise ValueError('Shared RFIC native configuration must be a regular file')
            shared = yaml_io.read_yaml(self.shared_native_config, max_bytes=16 * 1024)
            allowed = {'schema', 'dependencies_root', 'ngspice_executable', 'qualification_root', 'run_plan', 'run_ledger'}
            if not isinstance(shared, dict) or shared.get('schema') != SHARED_CONFIG_SCHEMA or set(shared) - allowed:
                raise ValueError('Invalid shared RFIC native configuration')
            config = {key: shared[key] for key in names if key in shared}
        else:
            return env
        for key, variable in names.items():
            if key not in config:
                continue
            value = config[key]
            if not isinstance(value, str) or not value or not Path(value).is_absolute():
                raise ValueError(f'Circuit T1 {key} must be an absolute local path')
            env[variable] = value
        return env

    def _worker_available(self):
        try:
            return importlib.util.find_spec(self.WORKER_MODULE) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def _unavailable(self, detail):
        detail = str(detail)[-2000:]
        return dict(schema=READINESS_SCHEMA, ready=False, checked_at=utc_now(),
                    worker=dict(available=False, detail=detail),
                    native=dict(ready=False, engine='ngspice', version=None, detail=detail),
                    model=dict(ready=False, service='ollama', default=None, installed=[], detail=detail),
                    study=None, blockers=[detail])

    def _describe(self):
        """Read-only worker description: no campaign, ledger or model request."""
        if not self._worker_available():
            raise RuntimeError(self.WORKER_UNAVAILABLE_MESSAGE)
        python_root = Path(__file__).resolve().parents[1]
        env = self._worker_environment()
        with tempfile.TemporaryDirectory(prefix='describe-', dir=self.root) as temporary:
            directory = Path(temporary)
            output = directory / 'readiness.yaml'
            with (directory / 'describe.log').open('wb') as log:
                with owned_process.popen([sys.executable, '-B', '-m', self.WORKER_MODULE, '--describe', '--output', str(output)],
                        cwd=str(python_root.parent), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as process:
                    try:
                        code = process.wait(timeout=self.DESCRIBE_TIMEOUT)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        raise RuntimeError(f'Circuit T1 readiness description exceeded {self.DESCRIBE_TIMEOUT} seconds')
            if code or not output.is_file() or output.is_symlink():
                detail = (directory / 'describe.log').read_text(encoding='utf-8', errors='replace')
                last = [line.strip() for line in detail.splitlines() if line.strip()][-1:] or ['no diagnostic output']
                raise RuntimeError('Circuit T1 readiness is unavailable: ' + last[0][:1000])
            value = yaml_io.read_yaml(output, max_bytes=4 * 1024 * 1024)
        return self._validate_readiness(value)

    @staticmethod
    def _validate_readiness(value):
        _closed(value, ('schema', 'ready', 'checked_at', 'worker', 'native', 'model', 'study', 'blockers'), 'Readiness')
        if value['schema'] != READINESS_SCHEMA or type(value['ready']) is not bool:
            raise ValueError('Unsupported circuit T1 readiness')
        _text(value['checked_at'], 'checked_at', limit=64)
        for key in ('worker', 'native', 'model'):
            if not isinstance(value[key], dict) or type(value[key].get('ready' if key != 'worker' else 'available')) is not bool:
                raise ValueError(f'Invalid readiness {key}')
        if not isinstance(value['blockers'], list) or len(value['blockers']) > 64:
            raise ValueError('Invalid readiness blockers')
        for item in value['blockers']:
            _text(item, 'blocker')
        if value['ready'] and value['blockers']:
            raise ValueError('Ready readiness cannot carry blockers')
        if value['study'] is not None and not isinstance(value['study'], dict):
            raise ValueError('Invalid study description')
        return value

    def readiness(self):
        with self._describe_lock:
            cached = self._readiness_cache
            if cached and time.monotonic() - cached[0] < self.READINESS_CACHE_SECONDS:
                return cached[1]
            try:
                value = self._describe()
            except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
                value = self._unavailable(exc)
            self._readiness_cache = (time.monotonic(), value)
            return value

    # ----------------------------------------------------------------- catalog
    def _catalog_path(self, pair_id):
        return self.catalog / (_pair_id(pair_id) + '.yaml')

    def _pair_directory(self, pair_id):
        directory = self.pairs_root / _pair_id(pair_id)[-6:]
        if directory.is_symlink() or (directory.exists() and directory.resolve().parent != self.pairs_root.resolve()):
            raise ValueError('Invalid circuit study directory')
        return directory

    def _load_pair(self, pair_id):
        path = self._catalog_path(pair_id)
        if path.is_symlink() or not path.is_file():
            raise RficNotFoundError('Unknown circuit study')
        record = yaml_io.read_yaml(path, max_bytes=2 * 1024 * 1024)
        if (not isinstance(record, dict) or record.get('schema') != CATALOG_SCHEMA or record.get('pair_id') != pair_id
                or record.get('state') not in {'initializing', 'ready', 'init_failed'}):
            raise ValueError('Invalid circuit study catalog record')
        arms = record.get('arms')
        if (not isinstance(arms, dict) or set(arms) != set(ARMS)
                or any(not isinstance(arms[arm], str) or not arms[arm].startswith(ARM_PREFIX[arm]) or not CAMPAIGN_ID.fullmatch(arms[arm]) for arm in ARMS)):
            raise ValueError('Invalid circuit study arm identities')
        return record

    def _owned_pair(self, pair_id, owner):
        record = self._load_pair(_pair_id(pair_id))
        if record.get('owner_id') != owner:
            raise RficNotFoundError('Unknown circuit study')
        return record

    def _save_pair(self, record):
        record = {**record, 'updated_at': utc_now()}
        path = self._catalog_path(record['pair_id'])
        yaml_io.write_yaml(path, record, overwrite=path.exists(), max_bytes=2 * 1024 * 1024)
        return record

    def _pair_state(self, record):
        if record['state'] != 'initializing':
            return record['state']
        stored = self.store.get(record['init_run_id']) if RUN_ID.fullmatch(str(record.get('init_run_id'))) else None
        if stored is None or stored.job['status'] in TERMINAL:
            # An admitted completed init moves the catalog to ready under the
            # same lock; any other terminal init leaves the study unusable.
            return 'init_failed'
        return 'initializing'

    def _public_pair(self, record, *, jobs=True):
        value = dict(schema=PAIR_SCHEMA, pair_id=record['pair_id'], created_at=record['created_at'],
                     updated_at=record['updated_at'], state=self._pair_state(record), model=record['model'],
                     arms={arm: dict(campaign_id=record['arms'][arm]) for arm in ARMS},
                     campaigns=record.get('campaigns') or {arm: None for arm in ARMS},
                     init_run_id=record['init_run_id'], comparison_run_id=record.get('comparison_run_id'),
                     latest_comparison_run_id=record.get('latest_comparison_run_id', record.get('comparison_run_id')),
                     searches_frozen=record.get('comparison_run_id') is not None, error=record.get('error'))
        if jobs:
            value['jobs'] = [self._reported(stored.job) for stored in reversed(self.store.recover())
                             if stored.owner_id == record['owner_id'] and stored.job.get('pair_id') == record['pair_id']][:100]
        return value

    def pairs(self, owner):
        records = []
        for path in self.catalog.glob('*.yaml'):
            if path.is_symlink() or not PAIR_ID.fullmatch(path.stem):
                continue
            try:
                record = self._load_pair(path.stem)
            except (ValueError, OSError, KeyError):
                continue
            if record.get('owner_id') == owner:
                records.append(record)
        records.sort(key=lambda item: item['created_at'], reverse=True)
        return {'pairs': [self._public_pair(record, jobs=False) for record in records[:100]]}

    def pair(self, pair_id, owner):
        with self.lock:
            return self._public_pair(self._owned_pair(pair_id, owner))

    def create_pair(self, value, owner):
        """Explicitly freeze a new paired study through a bounded init job."""
        _closed(value, ('schema', 'model'), 'Circuit study creation')
        if value['schema'] != CREATE_SCHEMA:
            raise ValueError('Unsupported circuit study creation schema')
        if not isinstance(value['model'], str) or not MODEL_NAME.fullmatch(value['model']):
            raise ValueError('Model name must be an installed local model identifier')
        with self.admission_guard(), self.lock:
            self._require_idle()
            suffix = _now_stamp() + '_' + uuid.uuid4().hex[:6]
            pair_id = 't1pair_' + suffix
            run_id = uuid.uuid4().hex[:12]
            directory = self._pair_directory(pair_id)
            directory.mkdir(parents=False, exist_ok=False)
            stamp = utc_now()
            record = dict(schema=CATALOG_SCHEMA, pair_id=pair_id, owner_id=owner, created_at=stamp, updated_at=stamp,
                          state='initializing', model=value['model'], arms={arm: ARM_PREFIX[arm] + suffix for arm in ARMS},
                          campaigns=None, init_run_id=run_id, comparison_run_id=None, latest_comparison_run_id=None,
                          error=None)
            self._save_pair(record)
            job = self._admit_job(owner, record, 'init', None, None, run_id=run_id)
            self._start(job['id'], owner)
            return dict(pair=self._public_pair(self._load_pair(pair_id), jobs=False), job=self._reported(job))

    # -------------------------------------------------------------------- jobs
    def _require_idle(self):
        if self.active:
            raise RuntimeError('A circuit design job is already active; wait for it or cancel it.')

    def _admit_job(self, owner, record, operation, arm, reason, *, run_id=None):
        run_id = run_id or uuid.uuid4().hex[:12]
        input_id = uuid.uuid4().hex[:12]
        directory = self.root / run_id
        directory.mkdir()
        stamp = utc_now()
        spec = OPERATIONS[operation]
        request = dict(schema=REQUEST_SCHEMA, run_id=run_id, input_id=input_id, operation=operation,
                       pair_id=record['pair_id'], arm=arm, campaign_id=record['arms'][arm] if arm else None,
                       arms=dict(record['arms']), pair_root=str(self._pair_directory(record['pair_id']).resolve()),
                       model=record['model'], reason=reason, created_at=stamp,
                       limits=dict(worker_seconds=spec['seconds'], cancel_grace_seconds=self.CANCEL_GRACE_SECONDS))
        yaml_io.write_yaml(directory / 'request.yaml', request, max_bytes=64 * 1024)
        job = dict(id=run_id, input_id=input_id, pair_id=record['pair_id'], operation=operation, arm=arm,
                   campaign_id=request['campaign_id'], status='queued', phase='queued', created_at=stamp,
                   updated_at=stamp, cancel_requested=False, outcome=None, usage=None, error=None)
        self.store.create(job, owner)
        self.store.allocate_queue_sequence(run_id, owner, max_pending=1)
        return job

    def _start(self, run_id, owner):
        self.active.add(run_id)
        threading.Thread(target=self._run, args=(run_id, owner), name=f'rfic-circuit-t1-{run_id}', daemon=True).start()

    def submit(self, value, owner):
        if not isinstance(value, dict):
            raise ValueError('Circuit design submission must be a mapping')
        operation = value.get('operation')
        if operation not in USER_OPERATIONS:
            raise ValueError('Unsupported circuit design operation')
        keys = ['schema', 'pair_id', 'operation']
        if OPERATIONS[operation]['arm']:
            keys.append('arm')
        if operation == 'reconcile':
            keys.append('reason')
        _closed(value, keys, 'Circuit design submission')
        if value['schema'] != SUBMIT_SCHEMA:
            raise ValueError('Unsupported circuit design submission schema')
        arm = value.get('arm')
        if OPERATIONS[operation]['arm'] and arm not in ARMS:
            raise ValueError('Circuit design arm must be control or ado')
        reason = _text(value['reason'], 'Reconcile reason', limit=500) if operation == 'reconcile' else None
        with self.admission_guard(), self.lock:
            record = self._owned_pair(value['pair_id'], owner)
            state = self._pair_state(record)
            if state != 'ready':
                raise RuntimeError('This paired study is not ready: ' + state.replace('_', ' '))
            if operation in FROZEN_AFTER_COMPARISON and record.get('comparison_run_id') is not None:
                raise RuntimeError('This paired study has a completed final comparison, so its arm searches are frozen '
                                   'and cannot resume against that verification. Inspect an arm with a status job, or '
                                   'create a new paired study.')
            self._require_idle()
            job = self._admit_job(owner, record, operation, arm, reason)
            self._start(job['id'], owner)
            return self._reported(job)

    def _public(self, job):
        status = job['status']
        if status == 'queued':
            public = 'queued'
        elif status == 'running':
            public = 'cancelling' if job.get('cancel_requested') else 'running'
        elif status == 'success':
            public = job.get('outcome') if job.get('outcome') in PUBLIC_STATUSES else 'unverifiable'
        elif status == 'cancelled':
            public = 'cancelled'
        else:
            public = 'interrupted' if job.get('phase') == 'Interrupted' else 'failed'
        error = INTERRUPTED if public == 'interrupted' else job.get('error')
        return dict(schema=JOB_SCHEMA, run_id=job['id'], pair_id=job['pair_id'], operation=job['operation'],
                    arm=job.get('arm'), campaign_id=job.get('campaign_id'), status=public, phase=job.get('phase') or status,
                    created_at=job['created_at'], updated_at=job['updated_at'], cancel_requested=bool(job.get('cancel_requested')),
                    usage=job.get('usage'), error=error)

    def _reported(self, job):
        """Terminal success is re-verified on every read; running jobs add bound progress."""
        public = self._public(job)
        if job['status'] == 'success':
            try:
                self._verified_final(job['id'], job)
            except (OSError, ValueError, KeyError):
                public.update(status='unverifiable', error=UNVERIFIABLE, usage=None)
        elif job['status'] == 'running':
            progress = self._read_progress(job['id'], job)
            if progress is not None:
                public.update(phase=progress['phase'], usage=progress['usage'])
        return public

    def list(self, owner):
        return {'jobs': [self._reported(stored.job) for stored in reversed(self.store.recover()) if stored.owner_id == owner][:100]}

    def status(self, run_id, owner):
        return self._reported(self._owned(run_id, owner).job)

    def cancel(self, run_id, owner):
        with self.lock:
            stored = self._owned(run_id, owner)
            job = dict(stored.job)
            if job['status'] in TERMINAL:
                return self._reported(job)
            directory = self._run_directory(run_id)
            (directory / 'cancel.requested').write_text(utc_now(), encoding='utf-8')
            if job['status'] == 'queued':
                job.update(status='cancelled', phase='cancelled_before_start', cancel_requested=True, updated_at=utc_now(),
                           error='Cancelled before the worker started; no native or model operation ran.')
            else:
                job.update(cancel_requested=True, phase='cancel_requested', updated_at=utc_now())
            self.store.save(job, owner, lease_owner=stored.lease_owner)
            self._finalize_manifest(job)
            return self._reported(job)

    def _run_directory(self, run_id):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise RficNotFoundError('Unknown circuit design job')
        directory = self.root / run_id
        if directory.is_symlink() or not directory.is_dir() or directory.resolve().parent != self.root:
            raise ValueError('Invalid circuit design job directory')
        return directory

    def _bounded(self, run_id, name, limit):
        directory = self._run_directory(run_id)
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != directory.resolve() or path.stat().st_size > limit:
            raise ValueError(f'Circuit design artifact {name} is missing or outside its bound')
        return path

    def _run(self, run_id, owner):
        directory = self.root / run_id
        forced = None
        cancel_seen = None
        return_code = None
        try:
            with self.lock:
                claimed = self.store.claim(run_id, self.worker_id, os.getpid())
                if claimed is None:
                    return
                job = dict(claimed.job)
                job.update(phase='worker_started', updated_at=utc_now())
                self.store.save(job, owner, lease_owner=self.worker_id)
            limit = OPERATIONS[job['operation']]['seconds']
            python_root = Path(__file__).resolve().parents[1]
            env = self._worker_environment()
            with (directory / 'worker.log').open('wb') as log:
                with owned_process.popen([sys.executable, '-B', '-m', self.WORKER_MODULE, '--run-dir', str(directory)],
                        cwd=str(python_root.parent), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as process:
                    started = time.monotonic()
                    next_heartbeat = started
                    while process.poll() is None:
                        now = time.monotonic()
                        if now >= next_heartbeat:
                            if not self.store.heartbeat(run_id, self.worker_id):
                                process.terminate()
                                forced = 'lease_lost'
                                break
                            next_heartbeat = now + self.HEARTBEAT_SECONDS
                        requested = (directory / 'cancel.requested').exists()
                        if not requested and now - started > limit:
                            # Ask the worker to stop cleanly first; it checks this
                            # before every model/native operation and in the watchdog.
                            (directory / 'cancel.requested').write_text(utc_now() + ' runtime ceiling', encoding='utf-8')
                            requested = True
                        if requested:
                            cancel_seen = cancel_seen or now
                            if now - cancel_seen > self.CANCEL_GRACE_SECONDS:
                                process.terminate()
                                forced = 'cancel_grace_exceeded'
                                break
                        time.sleep(self.POLL_SECONDS)
                    return_code = process.wait(timeout=15)
            with self.lock:
                stored = self._owned(run_id, owner)
                if stored.job['status'] != 'running' or stored.lease_owner != self.worker_id:
                    return
                job = dict(stored.job)
                cancelled = bool(job.get('cancel_requested')) or (directory / 'cancel.requested').exists()
                if forced:
                    raise RuntimeError('The worker did not stop within its cancellation grace period and was terminated. '
                                       'An in-flight native or model operation may remain recorded as running, which keeps '
                                       'that arm or stage blocked; reconcile cannot close such a receipt. Nothing will be '
                                       'rerun automatically.'
                                       if forced == 'cancel_grace_exceeded' else
                                       'The runtime lost this worker lease; late output is not admitted.')
                if return_code != 0:
                    raise RuntimeError('The circuit design worker failed without a complete record; inspect worker.log.')
                result = self._read_final(run_id, job)
                job.update(status='success', outcome=result['outcome'], usage=result['usage'],
                           phase='recorded', error=result['error'], updated_at=utc_now(), cancel_requested=cancelled)
                self._apply_catalog(job, result)
                self._finalize_manifest(job)
                self.store.save(job, owner, lease_owner=self.worker_id)
        except Exception as exc:
            with self.lock:
                try:
                    stored = self._owned(run_id, owner)
                except (KeyError, ValueError):
                    stored = None
                if stored is not None and stored.job['status'] not in TERMINAL:
                    job = dict(stored.job)
                    cancelled = bool(job.get('cancel_requested')) or (directory / 'cancel.requested').exists()
                    job.update(status='cancelled' if cancelled else 'error', phase='terminated' if forced else 'no_record',
                               error=str(exc)[:4000], updated_at=utc_now())
                    progress = self._read_progress(run_id, job)
                    if progress is not None:
                        job['usage'] = progress['usage']
                    self.store.save(job, owner, lease_owner=self.worker_id)
        finally:
            with self.lock:
                try:
                    self._finalize_manifest(self._owned(run_id, owner).job)
                except (KeyError, ValueError, OSError):
                    pass
                finally:
                    self.active.discard(run_id)

    def _finalize_manifest(self, job):
        if job['status'] not in TERMINAL:
            return
        directory = self.root / job['id']
        if directory.is_symlink() or directory.resolve().parent != self.root:
            raise ValueError('Invalid circuit design job directory')
        directory.mkdir(exist_ok=True)
        path = directory / 'run.yaml'
        public = self._public(job)
        yaml_io.write_yaml(path, dict(schema='metahz.rfic-circuit-t1-run/1', run_id=job['id'], input_id=job.get('input_id'),
            pair_id=job['pair_id'], operation=job['operation'], arm=job.get('arm'), campaign_id=job.get('campaign_id'),
            status=public['status'], created_at=job['created_at'], updated_at=job.get('updated_at') or utc_now(),
            admission='Worker record bound to this job was admitted.' if job['status'] == 'success'
                else 'No worker record was admitted for this job.'),
            overwrite=path.exists(), max_bytes=64 * 1024)

    # --------------------------------------------------------------- admission
    def _request(self, run_id, job):
        request = yaml_io.read_yaml(self._bounded(run_id, 'request.yaml', 64 * 1024), max_bytes=64 * 1024)
        if (not isinstance(request, dict) or request.get('schema') != REQUEST_SCHEMA or request.get('run_id') != run_id
                or request.get('input_id') != job.get('input_id') or request.get('operation') != job['operation']
                or request.get('pair_id') != job['pair_id'] or request.get('arm') != job.get('arm')
                or request.get('campaign_id') != job.get('campaign_id')):
            raise ValueError('Circuit design job request binding mismatch')
        return request

    def _identity(self, value, run_id, job, schema):
        if (not isinstance(value, dict) or value.get('schema') != schema or value.get('run_id') != run_id
                or value.get('input_id') != job.get('input_id')):
            raise ValueError('Record belongs to another job')

    @staticmethod
    def _limits(job, *, arm=None):
        """(native, model) limits fixed by the reviewed program; None where nothing may be charged."""
        if arm is not None:
            return ARM_LIMITS[arm]
        if OPERATIONS[job['operation']]['arm']:
            # Status and reconcile report the arm's existing usage, never new launches.
            return ARM_LIMITS[job['arm']]
        return STAGE_LIMITS.get(job['operation'])

    @staticmethod
    def _usage(value, required, limits):
        if value is None and not required:
            return None
        if limits is None:
            raise ValueError('This operation charges no native or model attempt and records no usage')
        _closed(value, USAGE_KEYS, 'Usage')
        for key in USAGE_KEYS:
            _count(value[key], key)
        if (value['native_attempt_limit'], value['model_request_limit']) != limits:
            raise ValueError(f'Recorded limits differ from the fixed {limits[0]} native / {limits[1]} model allowance')
        if value['charged_native_attempts'] > value['native_attempt_limit'] or value['model_requests'] > value['model_request_limit']:
            raise ValueError('Recorded usage exceeds its fixed limit')
        if value['live_model_rounds'] > value['model_requests']:
            raise ValueError('Live model rounds exceed recorded model requests')
        return value

    def _check_budget(self, inputs, arm):
        budget = inputs.get('budget') if isinstance(inputs, dict) else None
        if (not isinstance(budget, dict) or inputs.get('arm') != arm
                or (budget.get('native_attempts'), budget.get('model_requests')) != ARM_LIMITS[arm]):
            raise ValueError('Recorded campaign budget differs from the fixed arm allowance')

    def _check_report_usage(self, report, job):
        """Nested arm usage and budgets inside reports obey the same fixed limits."""
        schema = report.get('schema')
        if schema == OPERATIONS['run']['report']:
            self._usage(report.get('usage'), True, self._limits(job))
            self._check_budget(report.get('inputs'), job['arm'])
            if job['arm'] == 'control' and report['usage']['live_model_rounds'] != 0:
                raise ValueError('The deterministic control arm records no model rounds')
        elif schema == OPERATIONS['compare']['report']:
            if report.get('budget_attempts') != ARM_LIMITS['ado'][0]:
                raise ValueError('Comparison budget differs from the fixed per-arm allowance')
            for arm in ARMS:
                self._usage(report['arms'][arm].get('usage'), True, self._limits(job, arm=arm))
        elif schema == OPERATIONS['smoke']['report']:
            trials = report.get('trials')
            limit = STAGE_LIMITS['smoke'][0]
            if (not isinstance(trials, list) or len(trials) > limit
                    or any(not isinstance(t, dict) or t.get('charged_index') not in (None, *range(1, limit + 1)) for t in trials)):
                raise ValueError('Pilot report exceeds its fixed three-attempt allowance')
        elif schema == OPERATIONS['init']['report']:
            for arm in ARMS:
                self._check_budget(report['arms'][arm].get('campaign'), arm)

    def _check_report(self, report, job, request):
        operation = job['operation']
        if not isinstance(report, dict) or report.get('schema') != OPERATIONS[operation]['report']:
            raise ValueError('Record does not carry this operation\'s report')
        if report.get('pair_id') != job['pair_id']:
            raise ValueError('Record belongs to another paired study')
        if OPERATIONS[operation]['arm']:
            if report.get('arm') != job['arm'] or report.get('campaign_id') != job['campaign_id']:
                raise ValueError('Record belongs to another campaign or arm')
        elif operation in {'init', 'compare'}:
            arms = report.get('arms')
            if (not isinstance(arms, dict) or set(arms) != set(ARMS)
                    or any(not isinstance(arms[arm], dict) or arms[arm].get('campaign_id') != request['arms'][arm] for arm in ARMS)):
                raise ValueError('Record arm identities differ from the paired study')
        self._check_report_usage(report, job)
        return report

    def _read_final(self, run_id, job):
        request = self._request(run_id, job)
        result = yaml_io.read_yaml(self._bounded(run_id, 'result.yaml', 16 * 1024 * 1024), max_bytes=16 * 1024 * 1024)
        self._identity(result, run_id, job, RESULT_SCHEMA)
        _closed(result, ('schema', 'run_id', 'input_id', 'operation', 'pair_id', 'arm', 'campaign_id',
                         'started_at', 'completed_at', 'outcome', 'error', 'usage', 'report'), 'Job result')
        if (result['operation'] != job['operation'] or result['pair_id'] != job['pair_id']
                or result['arm'] != job.get('arm') or result['campaign_id'] != job.get('campaign_id')):
            raise ValueError('Job result identity differs from its request')
        if result['outcome'] not in OPERATIONS[job['operation']]['outcomes']:
            raise ValueError('Unsupported outcome for this operation')
        if result['error'] is not None:
            _text(result['error'], 'Job error')
        if result['outcome'] != 'completed' and result['error'] is None and result['outcome'] != 'paused':
            raise ValueError('A non-completed record must state its reason')
        created, started, completed = (_instant(value, key) for key, value in
            (('created_at', job['created_at']), ('started_at', result['started_at']), ('completed_at', result['completed_at'])))
        if not created <= started <= completed:
            raise ValueError('Record timestamps do not fall within this job')
        failed = result['outcome'] == 'failed'
        self._usage(result['usage'], job['operation'] in {'run', 'compare', 'smoke'} and not failed, self._limits(job))
        if result['report'] is None:
            # A failed job, or a pilot/verification stopped before its report, records only its reason.
            if not (failed or result['outcome'] == 'paused' and job['operation'] in {'smoke', 'compare'}):
                raise ValueError('Only a failed or stopped stage record may omit its report')
        else:
            self._check_report(result['report'], job, request)
        if OPERATIONS[job['operation']]['arm'] and self._pair_campaign(job) != job['campaign_id']:
            raise ValueError('Paired study arm identity changed after this job')
        return result

    def _verified_final(self, run_id, job):
        """Re-verify unless this job's request, record and study catalog are byte-for-byte unchanged in size/time."""
        paths = [self.root / run_id / 'request.yaml', self.root / run_id / 'result.yaml', self._catalog_path(job['pair_id'])]
        key = tuple((path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() and not path.is_symlink() else None for path in paths)
        cached = self._verified.get(run_id)
        if cached and cached[0] == key and None not in key:
            return cached[1]
        result = self._read_final(run_id, job)
        if len(self._verified) > 256:
            self._verified.clear()
        self._verified[run_id] = (key, result)
        return result

    def _pair_campaign(self, job):
        return self._load_pair(job['pair_id'])['arms'][job['arm']]

    def _read_progress(self, run_id, job):
        """Latest bound progress written by this job's own worker, or None."""
        try:
            value = yaml_io.read_yaml(self._bounded(run_id, 'progress.yaml', 64 * 1024), max_bytes=64 * 1024)
            self._identity(value, run_id, job, PROGRESS_SCHEMA)
            _closed(value, ('schema', 'run_id', 'input_id', 'reported_at', 'phase', 'usage'), 'Job progress')
            _text(value['reported_at'], 'reported_at', limit=64)
            _text(value['phase'], 'phase', limit=200)
            self._usage(value['usage'], False, self._limits(job))
            return value
        except (OSError, ValueError, KeyError):
            return None

    def _read_snapshot(self, run_id, job):
        value = yaml_io.read_yaml(self._bounded(run_id, 'snapshot.yaml', 16 * 1024 * 1024), max_bytes=16 * 1024 * 1024)
        self._identity(value, run_id, job, SNAPSHOT_SCHEMA)
        _closed(value, ('schema', 'run_id', 'input_id', 'reported_at', 'report'), 'Job snapshot')
        _text(value['reported_at'], 'reported_at', limit=64)
        return self._check_report(value['report'], job, self._request(run_id, job)), value['reported_at']

    def _apply_catalog(self, job, result):
        """Admitted init/compare records update only their own paired study."""
        if job['operation'] not in {'init', 'compare'}:
            return
        record = self._load_pair(job['pair_id'])
        if job['operation'] == 'init':
            if record['init_run_id'] != job['id'] or record['state'] != 'initializing':
                raise ValueError('Initialization record does not belong to this study state')
            if result['outcome'] == 'completed':
                campaigns = {arm: result['report']['arms'][arm].get('campaign') for arm in ARMS}
                if any(not isinstance(campaigns[arm], dict) or campaigns[arm].get('id') != record['arms'][arm] for arm in ARMS):
                    raise ValueError('Initialized campaign documents differ from the study identities')
                record.update(state='ready', campaigns=campaigns, error=None)
            else:
                record.update(state='init_failed', error=result['error'])
        elif result['outcome'] in {'completed', 'partial'} and result['report'] is not None:
            # The latest admitted comparison is always visible; only a completed one becomes the
            # study's comparison, and a later partial one never replaces it. Failed or stopped
            # verification changes neither pointer.
            record['latest_comparison_run_id'] = job['id']
            if result['outcome'] == 'completed':
                record['comparison_run_id'] = job['id']
        else:
            return
        self._save_pair(record)

    def result(self, run_id, owner):
        """This job's own admitted record, or its own latest progress snapshot."""
        with self.lock:
            stored = self._owned(run_id, owner)
            job = dict(stored.job)
        public = self._reported(job)
        if job['status'] == 'success':
            if public['status'] == 'unverifiable':
                raise RuntimeError(UNVERIFIABLE)
            final = self._read_final(run_id, job)
            return dict(schema=RECORD_SCHEMA, job=public, final=True, reported_at=final['completed_at'],
                        outcome=final['outcome'], error=final['error'], report=final['report'])
        try:
            report, reported_at = self._read_snapshot(run_id, job)
        except (OSError, ValueError, KeyError):
            if job['status'] in TERMINAL:
                raise RuntimeError('This job recorded no admissible study record. Inspect the study with an explicit '
                                   'status job; no other job\'s files are substituted.') from None
            raise RuntimeError('This job has not recorded progress yet.') from None
        return dict(schema=RECORD_SCHEMA, job=public, final=False, reported_at=reported_at,
                    outcome=None, error=public['error'], report=report)

    def comparison(self, pair_id, owner):
        with self.lock:
            record = self._owned_pair(pair_id, owner)
            run_id = record.get('comparison_run_id')
            if run_id is None:
                latest = record.get('latest_comparison_run_id')
                raise RuntimeError('No completed comparison has been admitted for this paired study yet.'
                                   + (f' The latest partial comparison is job {latest}; open it as that job\'s record.'
                                      if latest else ''))
            stored = self._owned(run_id, owner)
            job = dict(stored.job)
        if job['operation'] != 'compare' or job['pair_id'] != pair_id or job['status'] != 'success':
            raise RuntimeError(UNVERIFIABLE)
        try:
            final = self._read_final(run_id, job)
        except (OSError, ValueError, KeyError):
            raise RuntimeError(UNVERIFIABLE) from None
        if final['report'] is None or final['outcome'] != 'completed':
            raise RuntimeError(UNVERIFIABLE)
        return dict(schema=COMPARISON_RECORD_SCHEMA, pair_id=pair_id, run_id=run_id, job=self._public(job),
                    reported_at=final['completed_at'], outcome=final['outcome'], error=final['error'],
                    usage=final['usage'], report=final['report'])

    def artifact(self, run_id, name, owner):
        raise RficNotFoundError('Circuit design jobs expose records, not raw artifacts')
