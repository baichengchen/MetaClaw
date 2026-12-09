"""Durable ownership, cancellation/resume, and real Windows worker execution."""
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import time

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import SCHEMA, default_project
from simulation.flexible_antenna_service import FlexibleAntennaService, allowed_path


def request(operation='flat', model='wire'):
    return {'project': default_project(model), 'operation': operation}


def wait_stopped(service, run_id, owner='owner-a', timeout=120):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        job = service.owned(run_id, owner).job
        if job['status'] in ('success', 'error', 'cancelled') and not service.shutdown_activity():
            return job
        time.sleep(.05)
    service.dispatch(['jobs', run_id, 'cancel'], 'POST', owner=owner)
    raise AssertionError('owned worker did not reach a stopped terminal state')


@pytest.fixture(scope='module')
def native_flat(tmp_path_factory):
    if os.name != 'nt':
        pytest.skip('Windows owned-memory worker is the active delivery platform')
    service = FlexibleAntennaService(tmp_path_factory.mktemp('flexible-native-worker'))
    submitted = service.submit(request(), 'owner-a')
    run_id = submitted['run_id']
    job = wait_stopped(service, run_id)
    assert job['status'] == 'success', job.get('error')
    frame = service.dispatch(['jobs', run_id, 'frames', '15'], 'GET', owner='owner-a')
    return service, run_id, frame


def inert_launch(service, monkeypatch):
    def launch(run_id, owner, lease):
        service.active.add(run_id)
        service._leases[run_id] = lease
    monkeypatch.setattr(service, 'launch', launch)


def stop_inert(service):
    for lease in service._leases.values():
        lease.close()
    service._leases.clear()
    service.active.clear()


def seeded(service, frame, status='cancelled', run_id='a'*12, owner='owner-a'):
    directory = service.root/run_id
    directory.mkdir()
    job = {'id': run_id, **request(), 'status': status, 'created_at': '2026-10-05T00:00:00.000+00:00',
           'updated_at': '2026-10-05T00:00:00.000+00:00'}
    service.store.create(dict(job, status='queued'), owner)
    service.store.save(job, owner)
    retained = deepcopy(frame)
    retained['run_id'] = run_id
    if 'far_field' in retained:
        retained['far_field']['identity']['run_id'] = run_id
    yaml_io.write_yaml(directory/'frame-15.yaml', retained, max_bytes=8*1024**2)
    yaml_io.write_yaml(directory/'request.yaml', {'run_id': run_id, **request()})
    yaml_io.write_yaml(directory/'sequence.yaml', {'schema': SCHEMA, 'run_id': run_id,
        'project': job['project'], 'completed_states': [15], 'phase': 'cancelled', 'qualified': False,
        'field_scale_v_per_m': frame['field_scale_v_per_m'],
        'field_scale_a_per_m': frame['field_scale_a_per_m']})
    return run_id


def test_owned_native_worker_saves_actual_fields_and_scoped_qualification(native_flat):
    service, run_id, frame = native_flat
    assert frame['evidence_kind'] == 'native_wire_em'
    assert frame['e_v_per_m']['shape'] == [129**2, 3, 2]
    assert frame['current_basis']['coefficient_count'] == 115
    result = service.dispatch(['jobs', run_id], 'GET', owner='owner-a')
    assert result['completed_states'] == [15]
    assert result['field_scale_v_per_m'] > 0
    assert result['field_scale_a_per_m'] > 0
    assert not result['worker_active']


@pytest.mark.parametrize('phase', ['assembly', 'true_residual'])
def test_public_progress_preserves_state_counts_and_rejects_malformed_snapshot(tmp_path, monkeypatch, phase):
    service = FlexibleAntennaService(tmp_path)
    inert_launch(service, monkeypatch)
    try:
        job = service.submit(request(model='printed'), 'owner-a')
        run_id = job['run_id']
        progress = {'phase':phase, 'state_index':15, 'region':'interior', 'elapsed_s':42.,
                    'completed_test_triangles':30, 'total_test_triangles':120, 'region_elapsed_s':9.}
        sequence = {'schema':SCHEMA, 'run_id':run_id, 'project':job['project'], 'phase':'solving',
                    'current_state':15, 'completed_states':[], 'solver_progress':progress}
        yaml_io.write_yaml(service.root/run_id/'sequence.yaml', sequence, overwrite=True)
        public = service.public(service.owned(run_id, 'owner-a').job)
        assert public['solver_progress'] == progress
        progress['completed_test_triangles'] = 121
        yaml_io.write_yaml(service.root/run_id/'sequence.yaml', sequence, overwrite=True)
        with pytest.raises(ValueError, match='completed/total'):
            service.public(service.owned(run_id, 'owner-a').job)
    finally:
        stop_inert(service)


def test_runtime_restart_keeps_completed_native_frame(native_flat):
    service, run_id, frame = native_flat
    restarted = FlexibleAntennaService(service.root)
    reread = restarted.dispatch(['jobs', run_id, 'frames', '15'], 'GET', owner='owner-a')
    assert reread['solution_id'] == frame['solution_id']
    assert reread['e_v_per_m'] == frame['e_v_per_m']


def test_resume_creates_attempt_preserving_terminal_job_and_numerical_identity(tmp_path, monkeypatch, native_flat):
    service = FlexibleAntennaService(tmp_path)
    old = seeded(service, native_flat[2])
    marker = service.artifact(old, 'cancel.requested')
    marker.write_text('original cancellation')
    inert_launch(service, monkeypatch)
    try:
        resumed = service.resume(old, request('bends'), 'owner-a')
        assert resumed['run_id'] != old
        assert resumed['resumed_from_run_id'] == old
        assert service.owned(old, 'owner-a').job['status'] == 'cancelled'
        assert marker.read_text() == 'original cancellation'
        # HTTP admission returns before large saved frames are read or copied.
        assert resumed['completed_states'] == []
        service.store.claim(resumed['run_id'], service.worker_id, os.getpid())
        assert service._reattach(resumed['run_id'], 'owner-a')
        copied = service.frame(service.owned(resumed['run_id'], 'owner-a'), 15)
        assert copied['solution_id'] == native_flat[2]['solution_id']
        assert copied['numerical_source_run_id'] == old
        assert copied['e_v_per_m'] == native_flat[2]['e_v_per_m']
        assert not service.artifact(resumed['run_id'], 'cancel.requested').exists()
    finally:
        stop_inert(service)


def test_real_resume_reuses_valid_flat_frame_in_new_owned_worker(native_flat):
    service, original, frame = native_flat
    resumed = service.resume(original, request(), 'owner-a')
    job = wait_stopped(service, resumed['run_id'])
    assert job['status'] == 'success', job.get('error')
    rebound = service.frame(service.owned(resumed['run_id'], 'owner-a'), 15)
    assert rebound['solution_id'] == frame['solution_id']
    assert rebound['numerical_source_run_id'] == original
    assert service.owned(original, 'owner-a').job['status'] == 'success'


def test_actual_resume_reattaches_retained_far_field_lineage_without_new_solve(tmp_path):
    if os.name != 'nt': pytest.skip('Actual owned worker uses the Windows runtime')
    from metaclaw_solvers.flexible_antenna.far_field import augment_frame
    root=Path(__file__).resolve().parents[2]
    path=root/'research/flexible-antenna/wire-w08-cold-warm-20261005/run-01/cold/frame-15.yaml'
    if not path.exists(): pytest.skip('Retained actual wire result is unavailable')
    frame=augment_frame(yaml_io.read_yaml(path,max_bytes=8*1024**2))
    service=FlexibleAntennaService(tmp_path)
    original=seeded(service,frame,run_id=frame['run_id'])
    before=service.artifact(original,'frame-15.yaml').read_bytes()
    resumed=service.resume(original,request(),'owner-a')
    job=wait_stopped(service,resumed['run_id'])
    assert job['status']=='success',job.get('error')
    actual=service.frame(service.owned(resumed['run_id'],'owner-a'),15)
    assert actual['run_id']==resumed['run_id']
    assert actual['numerical_source_run_id']==original
    assert actual['far_field']['identity']['run_id']==resumed['run_id']
    for key in ('solution_id','geometry_solution_id','field_solution_id','created_at','timings_s',
                'currents','e_v_per_m','h_a_per_m','valid','port'):
        assert actual[key]==frame[key]
    expected_far=deepcopy(frame['far_field']); expected_far['identity']['run_id']=resumed['run_id']
    assert actual['far_field']==expected_far
    assert service.artifact(original,'frame-15.yaml').read_bytes()==before


def test_foreign_owner_cannot_read_cancel_or_resume(native_flat):
    service, run_id, _ = native_flat
    for suffix, method, value in [([], 'GET', None), (['frames', '15'], 'GET', None),
                                  (['cancel'], 'POST', None), (['resume'], 'POST', request())]:
        with pytest.raises(KeyError):
            service.dispatch(['jobs', run_id, *suffix], method, value=value, owner='owner-b')
    assert service.dispatch(['jobs'], 'GET', owner='owner-b') == {'jobs': []}


def test_second_runtime_does_not_steal_live_worker_or_admit_another(tmp_path, monkeypatch):
    first = FlexibleAntennaService(tmp_path)
    inert_launch(first, monkeypatch)
    try:
        run_id = first.submit(request(), 'owner-a')['run_id']
        first.store.claim(run_id, first.worker_id, os.getpid())
        second = FlexibleAntennaService(tmp_path)
        assert second.owned(run_id, 'owner-a').job['status'] == 'running'
        with pytest.raises(ValueError, match='another runtime'):
            second.submit(request(), 'owner-b')
        assert len(second.store.recover()) == 1
    finally:
        stop_inert(first)


def test_orphaned_run_becomes_explicitly_resumable_without_relaunch(tmp_path, monkeypatch):
    first = FlexibleAntennaService(tmp_path)
    inert_launch(first, monkeypatch)
    run_id = first.submit(request(), 'owner-a')['run_id']
    first.store.claim(run_id, first.worker_id, os.getpid())
    stop_inert(first)
    restarted = FlexibleAntennaService(tmp_path)
    stored = restarted.owned(run_id, 'owner-a')
    assert stored.job['status'] == 'error'
    assert 'resume explicitly' in stored.job['error']
    assert not restarted.shutdown_activity()


def test_shutdown_admission_rejection_has_no_job_side_effects(tmp_path):
    @contextmanager
    def deny():
        raise RuntimeError('runtime is shutting down')
        yield
    service = FlexibleAntennaService(tmp_path, admission_guard=deny)
    with pytest.raises(RuntimeError, match='shutting down'):
        service.submit(request(), 'owner-a')
    assert not service.store.recover()
    assert not service.shutdown_activity()
    assert not list(tmp_path.glob('*/request.yaml'))


def test_thread_start_failure_releases_dispatch_ownership(tmp_path, monkeypatch):
    service = FlexibleAntennaService(tmp_path)
    def fail(_):
        raise RuntimeError('test thread start failure')
    monkeypatch.setattr('simulation.flexible_antenna_service.threading.Thread.start', fail)
    with pytest.raises(RuntimeError, match='thread start'):
        service.submit(request(), 'owner-a')
    assert not service.shutdown_activity()
    assert len(service.store.recover()) == 1
    assert service.store.recover()[0].job['status'] == 'error'
    second = FlexibleAntennaService(tmp_path)
    lease = second._claim_dispatch()
    lease.close()


def test_frame_run_lineage_and_sequence_project_cannot_be_swapped(tmp_path, native_flat):
    service = FlexibleAntennaService(tmp_path)
    run_id = seeded(service, native_flat[2])
    path = service.artifact(run_id, 'frame-15.yaml')
    frame = yaml_io.read_yaml(path, max_bytes=8*1024**2)
    frame['run_id'] = 'b'*12
    if 'far_field' in frame:
        frame['far_field']['identity']['run_id'] = frame['run_id']
    yaml_io.write_yaml(path, frame, overwrite=True, max_bytes=8*1024**2)
    with pytest.raises(ValueError, match='different run'):
        service.frame(service.owned(run_id, 'owner-a'), 15)
    sequence_path = service.artifact(run_id, 'sequence.yaml')
    sequence = yaml_io.read_yaml(sequence_path)
    sequence['project'] = default_project('printed')
    yaml_io.write_yaml(sequence_path, sequence, overwrite=True)
    with pytest.raises(ValueError, match='owned run and project'):
        service.public(service.owned(run_id, 'owner-a').job)


def test_late_cancel_does_not_rewrite_a_successful_job(native_flat):
    service, run_id, _ = native_flat
    result = service.dispatch(['jobs', run_id, 'cancel'], 'POST', owner='owner-a')
    assert result['status'] == 'success'
    assert not service.artifact(run_id, 'cancel.requested').exists()


def test_path_allowlist_rejects_traversal_and_unbounded_indices():
    assert allowed_path(['jobs', 'a'*12, 'frames', '30'], 'GET')
    for parts, method in [(['jobs', '../secrets'], 'GET'), (['jobs', 'a'*12, 'frames', '31'], 'GET'),
                           (['jobs', 'a'*12, 'frames', '-1'], 'GET'),
                           (['jobs', 'a'*12, 'frames', '9'*5000], 'GET'),
                           (['jobs', 'a'*12, 'frames', '²'], 'GET'), (['catalog'], 'POST')]:
        assert not allowed_path(parts, method)


def test_actual_cancel_retains_completed_frame_and_resume_reattaches_it(tmp_path):
    if os.name != 'nt':
        pytest.skip('Windows is the active owned-worker delivery platform')
    service = FlexibleAntennaService(tmp_path)
    run_id = service.submit(request('bends'), 'owner-a')['run_id']
    deadline = time.monotonic()+120
    while time.monotonic() < deadline:
        state = service.dispatch(['jobs', run_id], 'GET', owner='owner-a')
        if (15 in state['completed_states'] and state['status'] == 'running'
                and state['phase'] == 'solving' and state['current_state'] != 15):
            break
        if state['status'] == 'error':
            pytest.fail(state['error'])
        time.sleep(.05)
    else:
        service.dispatch(['jobs', run_id, 'cancel'], 'POST', owner='owner-a')
        pytest.fail('worker did not retain the first solved frame')
    original = service.frame(service.owned(run_id, 'owner-a'), 15)
    service.dispatch(['jobs', run_id, 'cancel'], 'POST', owner='owner-a')
    assert wait_stopped(service, run_id)['status'] == 'cancelled'
    restarted = FlexibleAntennaService(service.root)
    reopened = restarted.frame(restarted.owned(run_id, 'owner-a'), 15)
    resumed = restarted.resume(run_id, request(), 'owner-a')
    assert wait_stopped(restarted, resumed['run_id'])['status'] == 'success'
    rebound = restarted.frame(restarted.owned(resumed['run_id'], 'owner-a'), 15)
    for key in ('solution_id', 'geometry', 'current_basis', 'currents', 'e_v_per_m', 'h_a_per_m', 'port'):
        assert reopened[key] == rebound[key] == original[key], key
    assert restarted.owned(run_id, 'owner-a').job['status'] == 'cancelled'


def test_zero_exit_without_actual_frame_cannot_be_admitted(tmp_path, monkeypatch):
    service = FlexibleAntennaService(tmp_path)
    class EmptyWorker:
        def __init__(self, args, **kwargs):
            directory = __import__('pathlib').Path(args[-1])
            payload = yaml_io.read_yaml(directory/'request.yaml')
            yaml_io.write_yaml(directory/'sequence.yaml', {'schema': SCHEMA, 'run_id': payload['run_id'],
                'project': payload['project'], 'completed_states': [15], 'phase': 'complete'})
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def poll(self):
            return 0
        def wait(self, timeout=None):
            return 0
    monkeypatch.setattr('simulation.flexible_antenna_service.owned_process.popen', EmptyWorker)
    run_id = service.submit(request(), 'owner-a')['run_id']
    job = wait_stopped(service, run_id)
    assert job['status'] == 'error'
    assert 'no completed field bundle' in job['error']


def test_owned_surface_dispatch_caps_native_threads_despite_inherited_override(tmp_path, monkeypatch):
    monkeypatch.setenv('METACLAW_SURFACE_THREADS', '8')
    captured = {}
    def inspect_launch(args, **kwargs):
        captured.update(args=args, **kwargs)
        raise OSError('test stopped before launching a numerical worker')
    monkeypatch.setattr('simulation.flexible_antenna_service.owned_process.popen', inspect_launch)
    service = FlexibleAntennaService(tmp_path)
    run_id = service.submit(request(model='printed'), 'owner-a')['run_id']
    assert wait_stopped(service, run_id)['status'] == 'error'
    assert captured['env']['METACLAW_SURFACE_THREADS'] == '1'
    assert captured['env']['OPENBLAS_NUM_THREADS'] == captured['env']['OMP_NUM_THREADS'] == '1'
    assert captured['env']['METACLAW_SURFACE_SPOOL_ROOT'] == str(service.root/run_id/'operator-spool')
    assert captured['env']['METACLAW_SURFACE_SPOOL_JOB_ID'] == run_id
    assert len(captured['env']['METACLAW_SURFACE_SPOOL_OWNER_TOKEN']) == 32
    assert captured['max_memory_bytes'] == 8*1024**3
    assert captured['args'][3] == 'metaclaw_solvers.flexible_antenna.worker'


@pytest.mark.parametrize('defect', ['missing_id', 'old_id', 'wrong_settings', 'operator_kernel_revision', 'field_kernel_revision'])
def test_resume_cannot_reattach_stale_surface_policy(tmp_path, monkeypatch, defect):
    """Control-plane seam: old numerical policy never reaches the new attempt."""
    from metaclaw_core.flexible_antenna_policy import SURFACE_NUMERICAL_POLICY_ID, surface_diagnostic_policy
    service = FlexibleAntennaService(tmp_path)
    old = 'a'*12
    directory = service.root/old
    directory.mkdir()
    project = default_project('printed')
    job = {'id': old, **request(model='printed'), 'status': 'cancelled',
           'created_at': '2026-10-05T00:00:00.000+00:00', 'updated_at': '2026-10-05T00:00:00.000+00:00'}
    service.store.create(dict(job, status='queued'), 'owner-a')
    service.store.save(job, 'owner-a')
    diagnostics = surface_diagnostic_policy()
    diagnostics['numerical_policy_id'] = SURFACE_NUMERICAL_POLICY_ID
    if defect == 'missing_id':
        diagnostics.pop('numerical_policy_id')
    elif defect == 'old_id':
        diagnostics['numerical_policy_id'] = 'previous_policy'
    elif defect in ('operator_kernel_revision', 'field_kernel_revision'):
        diagnostics[defect] = 'historical_kernel'
    else:
        diagnostics['quadrature_order'] += 2
    retained = {'project': project, 'run_id': old, 'diagnostics': diagnostics}
    (directory/'frame-15.yaml').write_text('Control-plane existence seam; never numerical evidence.', encoding='utf-8')
    monkeypatch.setattr(service, 'frame', lambda *_: deepcopy(retained))
    inert_launch(service, monkeypatch)
    try:
        resumed = service.resume(old, request(model='printed'), 'owner-a')
        service.store.claim(resumed['run_id'], service.worker_id, os.getpid())
        with pytest.raises(ValueError, match='incompatible numerical policy'):
            service._reattach(resumed['run_id'], 'owner-a')
        assert not service.artifact(resumed['run_id'], 'frame-15.yaml').exists()
        assert service.sequence(service.owned(resumed['run_id'], 'owner-a').job)['completed_states'] == []
        assert service.owned(old, 'owner-a').job['status'] == 'cancelled'
        assert retained['run_id'] == old
    finally:
        stop_inert(service)


def test_worker_exit_cannot_complete_with_a_stale_surface_policy(tmp_path, monkeypatch):
    """Completion control seam complements the actual native-worker tests above."""
    service = FlexibleAntennaService(tmp_path)
    class HistoricalWorker:
        pid = os.getpid()
        def creation_time(self):
            import psutil
            return psutil.Process(self.pid).create_time()
        def __init__(self, args, **kwargs):
            directory = __import__('pathlib').Path(args[-1])
            payload = yaml_io.read_yaml(directory/'request.yaml')
            yaml_io.write_yaml(directory/'sequence.yaml', {'schema': SCHEMA, 'run_id': payload['run_id'],
                'project': payload['project'], 'completed_states': [15], 'phase': 'complete'})
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def poll(self):
            return 0
        def wait(self, timeout=None):
            return 0
    monkeypatch.setattr('simulation.flexible_antenna_service.owned_process.popen', HistoricalWorker)
    monkeypatch.setattr(service, 'frame', lambda *_: {'diagnostics': {'numerical_policy_id': 'previous_policy'}})
    run_id = service.submit(request(model='printed'), 'owner-a')['run_id']
    job = wait_stopped(service, run_id)
    assert job['status'] == 'error'
    assert 'current numerical policy' in job['error']
