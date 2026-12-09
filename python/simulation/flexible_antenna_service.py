"""Durable flexible-antenna jobs through the existing paired runtime.

Numerical code executes in an owned subprocess; no solver imports enter the
Flask process. Complete frames survive cancellation and can be resumed.
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

from metaclaw_core import owned_process, yaml_io
from metaclaw_core.owned_scratch import checked_root, cleanup_orphans, validate_owner
from metaclaw_core.flexible_antenna_contract import (
    RUN_ID, SCHEMA, MODEL_BACKENDS, PLAYBACK, validate_request, validate_frame, validate_solver_progress,
)
from metaclaw_core import flexible_antenna_sweep as sweep_contract
from simulation.job_store import SQLiteJobStore


class _DispatchLease:
    """OS-released exclusive dispatcher ownership across runtime instances."""
    def __init__(self, path):
        self.file = None
        if path.is_symlink():
            raise ValueError('Invalid dispatcher lock location')
        stream = path.open('a+b')
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()
            raise ValueError('A flexible-antenna worker is owned by another runtime') from None
        self.file = stream

    def close(self):
        if self.file is not None:
            stream, self.file = self.file, None
            stream.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            finally:
                stream.close()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def allowed_path(parts, method):
    if parts == ['catalog']:
        return method == 'GET'
    if parts in (['jobs'], ['sweeps']):
        return method in ('GET', 'POST')
    if len(parts) < 2 or parts[0] not in ('jobs', 'sweeps') or not RUN_ID.fullmatch(parts[1]):
        return False
    return (len(parts) == 2 and method == 'GET'
            or len(parts) == 3 and parts[2] in ('cancel', 'resume') and method == 'POST'
            or parts[0] == 'jobs' and len(parts) == 4 and parts[2] == 'frames' and 0 < len(parts[3]) <= 2
            and all('0' <= character <= '9' for character in parts[3])
            and 0 <= int(parts[3]) <= 30 and method == 'GET')


class FlexibleAntennaService:
    def __init__(self, root, *, admission_guard=nullcontext):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = SQLiteJobStore(self.root / 'jobs.sqlite3', lease_seconds=60)
        self.lock = threading.RLock()
        self.active = set()
        self.worker_id = 'flexible-' + uuid.uuid4().hex
        self.admission_guard = admission_guard
        self._leases = {}
        try:
            lease = _DispatchLease(self.root / 'dispatch.lock')
        except ValueError:
            # A second reader must never steal a healthy worker's job lease.
            return
        try:
            self._recover_interrupted()
        finally:
            lease.close()

    def _recover_interrupted(self):
        """Only called while holding exclusive process dispatcher ownership."""
        for stored in self.store.recover():
            if stored.job['status'] in ('queued', 'running'):
                job = dict(stored.job)
                job.update(status='error', error='Runtime interrupted. Completed states retained; resume explicitly.', updated_at=stamp())
                self.store.save(job, stored.owner_id, lease_owner=stored.lease_owner, expected_version=stored.version)
            self._cleanup_spool(stored.job['id'])

    @staticmethod
    def _spool_owner_alive(pid, created_s):
        import psutil
        try:
            return psutil.Process(pid).create_time() == created_s
        except psutil.NoSuchProcess:
            return False
        except (psutil.AccessDenied, OSError):
            return True  # Failure to inspect a process cannot authorize deletion.

    def _cleanup_spool(self, run_id):
        """Use only this service's recorded child identity and exact job root."""
        receipt = self.artifact(run_id, 'worker-process.yaml')
        root = self.root/run_id/'operator-spool'
        if not receipt.is_file() or not root.exists():
            return
        report_path = self.artifact(run_id, 'spool-cleanup.yaml')
        try:
            root = checked_root(root)
            if report_path.is_file() and not any(root.iterdir()):
                return
            record = yaml_io.read_yaml(receipt, max_bytes=8192)
            if (not isinstance(record, dict) or record.get('schema') != 'metaclaw.flexible-worker-process/1' or record.get('run_id') != run_id
                    or record.get('spool_root') != str(root)):
                raise ValueError('Worker process receipt does not bind this scratch root')
            owner = validate_owner(record.get('spool_owner'))
            report = cleanup_orphans(root, run_id, owner, self._spool_owner_alive)
        except (OSError, ValueError, TypeError) as error:
            report = {'removed': 0, 'refused': 1, 'error_type': type(error).__name__}
        yaml_io.write_yaml(report_path, {'schema': 'metaclaw.flexible-spool-cleanup/1',
            'run_id': run_id, 'recorded_at': stamp(), **report}, overwrite=True)

    def shutdown_activity(self):
        with self.lock:
            return bool(self.active)

    def owned(self, run_id, owner):
        if not RUN_ID.fullmatch(str(run_id)):
            raise KeyError('Unknown flexible-antenna run')
        stored = self.store.get(run_id)
        if stored is None or stored.owner_id != owner:
            raise KeyError('Unknown flexible-antenna run')
        return stored

    def artifact(self, run_id, name):
        if not RUN_ID.fullmatch(str(run_id)) or Path(name).name != name:
            raise ValueError('Invalid result location')
        directory = self.root / run_id
        path = directory / name
        if directory.is_symlink() or path.is_symlink() or path.resolve().parent != directory:
            raise ValueError('Invalid result location')
        return path

    def sequence(self, job):
        if job['operation'] == 'sweep':
            request = sweep_contract.request_from_job(job)
            manifest = self.artifact(job['id'], 'sequence.yaml')
            return sweep_contract.validate_sequence(
                yaml_io.read_yaml(manifest, max_bytes=sweep_contract.MAX_BYTES), request, job['id']) if manifest.is_file() else sweep_contract.initial_sequence(request, job['id'])
        manifest = self.artifact(job['id'], 'sequence.yaml')
        sequence = yaml_io.read_yaml(manifest) if manifest.is_file() else {}
        if sequence:
            if (sequence.get('schema') != SCHEMA or sequence.get('run_id') != job['id']
                    or sequence.get('project') != job['project']):
                raise ValueError('Retained sequence does not match the owned run and project')
            indices = sequence.get('completed_states')
            if (not isinstance(indices, list) or any(type(i) is not int or not 0 <= i <= 30 for i in indices)
                    or len(indices) != len(set(indices))):
                raise ValueError('Retained sequence has invalid completed-state coverage')
        return sequence

    def public(self, job):
        sequence = self.sequence(job)
        if job['operation'] == 'sweep':
            return {**sequence, 'status': job['status'], 'error': job.get('error'),
                    'operation': 'sweep', 'created_at': job['created_at'], 'updated_at': job['updated_at'],
                    'worker_active': job['id'] in self.active, 'resumed_from_run_id': job.get('resumed_from_run_id')}
        progress = validate_solver_progress(sequence.get('solver_progress'), sequence.get('current_state'))
        return {'run_id': job['id'], 'status': job['status'], 'error': job.get('error'),
                'project': job['project'], 'operation': job['operation'],
                'created_at': job['created_at'], 'updated_at': job['updated_at'],
                'completed_states': sequence.get('completed_states', []),
                'current_state': sequence.get('current_state'), 'phase': sequence.get('phase', 'queued'),
                'solver_progress': progress,
                'playback': PLAYBACK, 'field_scale_v_per_m': sequence.get('field_scale_v_per_m'),
                'field_scale_a_per_m': sequence.get('field_scale_a_per_m'),
                'worker_active': job['id'] in self.active,
                'resumed_from_run_id': job.get('resumed_from_run_id'),
                'qualified': sequence.get('qualified', False)}

    def _claim_dispatch(self):
        if self.active:
            raise ValueError('A flexible-antenna solve is active; wait or cancel it first')
        lease = _DispatchLease(self.root / 'dispatch.lock')
        try:
            self._recover_interrupted()
        except Exception:
            lease.close()
            raise
        return lease

    def frame(self, stored, index):
        path = self.artifact(stored.job['id'], f'frame-{index:02}.yaml')
        if not path.is_file():
            raise KeyError('This bend has no completed field bundle yet')
        frame = validate_frame(yaml_io.read_yaml(path, max_bytes=8*1024**2), stored.job['project'], index)
        if frame.get('run_id') != stored.job['id']:
            raise ValueError('Retained frame belongs to a different run')
        return frame

    def _create(self, request, owner, lease, *, previous=None):
        run_id = uuid.uuid4().hex[:12]
        directory = self.root / run_id
        job = {'id': run_id, **request, 'status': 'queued', 'created_at': stamp(), 'updated_at': stamp()}
        if previous is not None:
            job['resumed_from_run_id'] = previous.job['id']
        created = False
        launched = False
        try:
            directory.mkdir()
            yaml_io.write_yaml(directory / 'request.yaml', {'run_id': run_id, **request})
            self.store.create(job, owner)
            created = True
            if previous is not None:
                if request['operation'] == 'sweep':
                    yaml_io.write_yaml(directory / 'sequence.yaml', sweep_contract.initial_sequence(
                        sweep_contract.request_from_job(request), run_id))
                else:
                    yaml_io.write_yaml(directory / 'sequence.yaml', {
                    'schema': SCHEMA, 'run_id': run_id, 'project': request['project'],
                    'completed_states': [], 'phase': 'queued', 'playback': PLAYBACK,
                    'field_scale_v_per_m': 0., 'field_scale_a_per_m': 0.,
                    'qualified': False, 'resumed_from_run_id': previous.job['id']})
            self.store.allocate_queue_sequence(run_id, owner, max_pending=1)
            self.launch(run_id, owner, lease)
            launched = True
            return self.public(self.owned(run_id, owner).job)
        except Exception as exc:
            if created:
                stored = self.owned(run_id, owner)
                if stored.job['status'] == 'queued':
                    failed = dict(stored.job, status='error', error=str(exc), updated_at=stamp())
                    self.store.save(failed, owner, expected_version=stored.version)
            if not launched:
                lease.close()
            raise

    def _reattach(self, run_id, owner):
        """Retain source attempts and validate reusable frames off the HTTP path."""
        job = self.owned(run_id, owner).job
        previous_id = job.get('resumed_from_run_id')
        if previous_id is None:
            return True
        previous = self.owned(previous_id, owner)
        if job['operation'] == 'sweep':
            return self._reattach_sweep(job, previous)
        if previous.job['project'] != job['project'] or previous.job['status'] not in ('success', 'error', 'cancelled'):
            raise ValueError('Resume source is no longer an immutable compatible attempt')
        copied, scale_e, scale_h = [], 0., 0.
        indices = range(31) if job['operation'] == 'bends' else [15]
        for index in indices:
            if self.artifact(run_id, 'cancel.requested').exists():
                return False
            if not self.store.heartbeat(run_id, self.worker_id):
                raise RuntimeError('Resume worker ownership ended')
            if not self.artifact(previous_id, f'frame-{index:02}.yaml').is_file():
                continue
            retained = dict(self.frame(previous, index))
            if job['project']['model'] == 'printed':
                from metaclaw_core.flexible_antenna_policy import compatible_surface_frame
                if not compatible_surface_frame(retained):
                    raise ValueError('Retained printed frame uses an incompatible numerical policy; start a new run')
            retained['numerical_source_run_id'] = retained.get('numerical_source_run_id', previous_id)
            retained['reattached_from_run_id'] = previous_id
            retained['run_id'] = run_id
            if 'far_field' in retained:
                # This is a new execution attempt around the same numerical
                # solution; keep all source/current/field IDs and arrays intact.
                retained['far_field'] = dict(retained['far_field'], identity=dict(
                    retained['far_field']['identity'],run_id=run_id))
            validate_frame(retained, job['project'], index)
            yaml_io.write_yaml(self.artifact(run_id, f'frame-{index:02}.yaml'), retained, max_bytes=8*1024**2)
            copied.append(index)
            scale_e = max(scale_e, retained['field_scale_v_per_m'])
            scale_h = max(scale_h, retained.get('field_scale_a_per_m', 0.))
            yaml_io.write_yaml(self.artifact(run_id, 'sequence.yaml'), {
                'schema': SCHEMA, 'run_id': run_id, 'project': job['project'],
                'completed_states': copied, 'phase': 'reattaching', 'current_state': index,
                'playback': PLAYBACK, 'field_scale_v_per_m': scale_e, 'field_scale_a_per_m': scale_h,
                'qualified': False, 'resumed_from_run_id': previous_id}, overwrite=True)
        return True

    def _reattach_sweep(self, job, previous):
        request = sweep_contract.request_from_job(job)
        if (previous.job['operation'] != 'sweep' or previous.job['status'] not in ('success', 'error', 'cancelled')
                or sweep_contract.request_from_job(previous.job) != request):
            raise ValueError('Resume source is not an immutable compatible sweep')
        run_id, previous_id = job['id'], previous.job['id']
        sequence = sweep_contract.initial_sequence(request, run_id)
        seen_gap = False
        for index in range(len(request['frequencies_hz'])):
            if self.artifact(run_id, 'cancel.requested').exists():
                return False
            if not self.store.heartbeat(run_id, self.worker_id):
                raise RuntimeError('Resume worker ownership ended')
            source = self.artifact(previous_id, f'point-{index:02}.yaml')
            if not source.is_file():
                seen_gap = True
                continue
            if seen_gap:
                raise ValueError('Retained sweep points are not a completed prefix')
            point = sweep_contract.validate_point(yaml_io.read_yaml(source, max_bytes=sweep_contract.MAX_BYTES), request, previous_id, index)
            point['run_id'] = run_id
            sweep_contract.validate_point(point, request, run_id, index)
            yaml_io.write_yaml(self.artifact(run_id, f'point-{index:02}.yaml'), point, max_bytes=sweep_contract.MAX_BYTES)
            sequence['samples'].append(point['sample'])
            sequence['point_source_run_ids'].append(point['numerical_source_run_id'])
            sequence.update(phase='reattaching', summary=sweep_contract.summarize(sequence['samples'], len(request['frequencies_hz'])))
            yaml_io.write_yaml(self.artifact(run_id, 'sequence.yaml'), sequence, max_bytes=sweep_contract.MAX_BYTES, overwrite=True)
        return True

    def submit(self, value, owner):
        request = validate_request(value)
        with self.admission_guard(), self.lock:
            return self._create(request, owner, self._claim_dispatch())

    def submit_sweep(self, value, owner):
        request = dict(sweep_contract.validate_request(value), operation='sweep')
        with self.admission_guard(), self.lock:
            return self._create(request, owner, self._claim_dispatch())

    def launch(self, run_id, owner, lease):
        self.active.add(run_id)
        self._leases[run_id] = lease
        try:
            threading.Thread(target=self.run, args=(run_id, owner), name='flexible-' + run_id, daemon=True).start()
        except Exception:
            self.active.discard(run_id)
            self._leases.pop(run_id).close()
            raise

    def resume(self, run_id, value, owner):
        with self.admission_guard(), self.lock:
            stored = self.owned(run_id, owner)
            if stored.job['operation'] == 'sweep':
                if value != {}:
                    raise ValueError('Sweep resume takes an empty mapping; changed model, bend or frequencies require a new sweep')
                request = dict(sweep_contract.request_from_job(stored.job), operation='sweep')
            else:
                request = validate_request(value)
            if self.active or stored.job['status'] in ('queued', 'running'):
                raise ValueError('Wait for the active worker to finish stopping')
            if request['project'] != stored.job['project']:
                raise ValueError('A changed physical project requires a new run')
            return self._create(request, owner, self._claim_dispatch(), previous=stored)

    def run(self, run_id, owner):
        directory = self.root / run_id
        process = None
        try:
            claimed = self.store.claim(run_id, self.worker_id, os.getpid())
            if claimed is None:
                return
            if not self._reattach(run_id, owner):
                return
            env = dict(os.environ)
            env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]), OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', METACLAW_SURFACE_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1')
            printed = claimed.job['project']['model'] == 'printed'
            if printed:
                spool_root = checked_root(directory/'operator-spool', create=True)
                spool_token = uuid.uuid4().hex
                env.update(METACLAW_SURFACE_SPOOL_ROOT=str(spool_root), METACLAW_SURFACE_SPOOL_JOB_ID=run_id,
                           METACLAW_SURFACE_SPOOL_OWNER_TOKEN=spool_token)
            with (directory / 'worker.log').open('ab') as log:
                worker_module = ('metaclaw_solvers.flexible_antenna.frequency_worker' if claimed.job['operation'] == 'sweep'
                                 else 'metaclaw_solvers.flexible_antenna.worker')
                with owned_process.popen([sys.executable, '-B', '-m', worker_module,
                        '--run-dir', str(directory)], cwd=str(Path(__file__).resolve().parents[2]),
                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        max_memory_bytes=8 * 1024**3) as process:
                    if printed:
                        import psutil
                        born = process.creation_time() if os.name == 'nt' else psutil.Process(process.pid).create_time()
                        yaml_io.write_yaml(self.artifact(run_id, 'worker-process.yaml'), {
                            'schema': 'metaclaw.flexible-worker-process/1', 'run_id': run_id,
                            'spool_root': str(spool_root), 'spool_owner': {
                                'pid': process.pid, 'created_s': born, 'token': spool_token}})
                    heartbeat = time.monotonic()
                    cancel_start = None
                    while process.poll() is None:
                        cancellation_requested = (directory / 'cancel.requested').exists()
                        if not cancellation_requested and time.monotonic() >= heartbeat:
                            if not self.store.heartbeat(run_id, self.worker_id):
                                process.terminate()
                                raise RuntimeError('Worker ownership ended')
                            heartbeat = time.monotonic() + 5
                        if cancellation_requested:
                            cancel_start = cancel_start or time.monotonic()
                            if time.monotonic() - cancel_start > 3:
                                process.terminate()
                        time.sleep(.1)
                    code = process.wait(timeout=5)
            with self.lock:
                stored = self.owned(run_id, owner)
                job = dict(stored.job)
                if job['status'] != 'cancelled':
                    if code != 0:
                        raise RuntimeError('Electromagnetic calculation failed; worker.log retains the numerical diagnosis')
                    summary = self.sequence(job)
                    if job['operation'] == 'sweep':
                        if summary['phase'] != 'complete' or len(summary['samples']) != len(job['frequencies_hz']):
                            raise RuntimeError('Worker ended without every requested sweep point')
                        request = sweep_contract.request_from_job(job)
                        for index, sample in enumerate(summary['samples']):
                            point = sweep_contract.validate_point(yaml_io.read_yaml(self.artifact(run_id, f'point-{index:02}.yaml'),
                                max_bytes=sweep_contract.MAX_BYTES), request, run_id, index)
                            if point['sample'] != sample or point['numerical_source_run_id'] != summary['point_source_run_ids'][index]:
                                raise ValueError('Sweep summary differs from its durable numerical points')
                    else:
                        required = list(range(31)) if job['operation'] == 'bends' else [15]
                        if summary.get('phase') != 'complete' or not all(i in summary.get('completed_states', []) for i in required):
                            raise RuntimeError('Worker ended without every requested state')
                        for index in required:
                            frame = self.frame(stored, index)
                            if job['project']['model'] == 'printed':
                                from metaclaw_core.flexible_antenna_policy import compatible_surface_frame
                                if not compatible_surface_frame(frame):
                                    raise ValueError('Completed printed frame differs from the current numerical policy')
                    job.update(status='success', error=None, updated_at=stamp())
                    self.store.save(job, owner, lease_owner=self.worker_id, expected_version=stored.version)
        except Exception as exc:
            with self.lock:
                stored = self.owned(run_id, owner)
                if (stored.job['status'] in ('queued', 'running')
                        and stored.lease_owner in (None, self.worker_id)):
                    job = dict(stored.job)
                    job.update(status='error', error=str(exc), updated_at=stamp())
                    self.store.save(job, owner, lease_owner=self.worker_id, expected_version=stored.version)
        finally:
            try:
                self._cleanup_spool(run_id)
            except (OSError, ValueError, TypeError):
                # Reporting failure cannot retain the dispatcher lease. The
                # exact process receipt permits a later explicit cleanup retry.
                pass
            with self.lock:
                self.active.discard(run_id)
                lease = self._leases.pop(run_id, None)
                if lease is not None:
                    lease.close()

    def dispatch(self, parts, method, value=None, owner=None):
        if not owner:
            raise ValueError('An authenticated runtime principal is required')
        if not allowed_path(parts, method):
            raise KeyError('Unknown flexible-antenna operation')
        if parts == ['catalog']:
            try:
                ready = all(importlib.util.find_spec(name) is not None for name in
                            ('numpy', 'scipy', 'metaclaw_solvers.flexible_antenna.worker'))
            except (ModuleNotFoundError, ValueError):
                ready = False
            try:
                sweep_ready = ready and importlib.util.find_spec('metaclaw_solvers.flexible_antenna.frequency_worker') is not None
            except (ModuleNotFoundError, ValueError):
                sweep_ready = False
            return {'schema': SCHEMA, 'ready': ready, 'models': MODEL_BACKENDS, 'qualification': 'reported_per_state',
                    'frequency_sweep': {'ready': sweep_ready, 'schema': sweep_contract.SCHEMA, 'min_hz': sweep_contract.MIN_HZ,
                        'max_hz': sweep_contract.MAX_HZ, 'max_points': sweep_contract.MAX_POINTS,
                        'default_frequencies_hz': sweep_contract.DEFAULT_FREQUENCIES_HZ, 'scope': sweep_contract.SCOPE}}
        if parts in (['jobs'], ['sweeps']):
            sweep = parts == ['sweeps']
            if method == 'POST':
                return self.submit_sweep(value, owner) if sweep else self.submit(value, owner)
            records = [s for s in reversed(self.store.recover())
                       if s.owner_id == owner and (s.job.get('operation') == 'sweep') == sweep][:100]
            if sweep:
                # Listing is metadata-only. Per-point data is read only from the
                # explicitly selected /sweeps/{id}, capped at 2 MiB / 41 points.
                return {'sweeps': [{'run_id': s.job['id'], 'status': s.job['status'],
                    **sweep_contract.request_from_job(s.job), 'created_at': s.job['created_at'],
                    'updated_at': s.job['updated_at'], 'error': s.job.get('error'),
                    'worker_active': s.job['id'] in self.active, 'resumed_from_run_id': s.job.get('resumed_from_run_id')}
                    for s in records]}
            return {'jobs': [self.public(s.job) for s in records]}
        run_id = parts[1]
        stored = self.owned(run_id, owner)
        if (stored.job['operation'] == 'sweep') != (parts[0] == 'sweeps'):
            raise KeyError('This run belongs to a different flexible calculation kind')
        if len(parts) == 2:
            return self.public(stored.job)
        if parts[2] == 'resume':
            return self.resume(run_id, value, owner)
        if parts[2] == 'cancel':
            with self.lock:
                stored = self.owned(run_id, owner)
                if stored.job['status'] in ('queued', 'running'):
                    self.artifact(run_id, 'cancel.requested').write_text(stamp(), encoding='utf-8')
                    job = dict(stored.job)
                    job.update(status='cancelled', updated_at=stamp())
                    self.store.save(job, owner, lease_owner=stored.lease_owner, expected_version=stored.version)
            return self.public(self.owned(run_id, owner).job)
        return self.frame(stored, int(parts[3]))
