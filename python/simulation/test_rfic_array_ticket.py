"""Runtime authorization tests launch no physical workers."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
import time
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.native_ticket import TicketBlocked
from simulation.rfic_array_service import RficArrayService

OWNER = 'ticket-test-owner'
DESIGN = 'design_monolithic_on_die'


def request():
    # This lifecycle fixture allocates no native work. Keep its complete input
    # in source so archiving a historical experiment cannot disable ticket tests.
    campaign = {
        'schema': 'metahz.rfic-component-campaign/1',
        'campaign_id': 'ticket_lifecycle_fixture',
        'component_id': 'pa_ch_05',
        'frequencies_hz': [59e9, 60e9, 61e9],
        'variable_steps': {'cq_ff': 1.0, 'lq_ph': 2.0},
        'initial_step': 1,
        'objective': {'metric_id': 'amplifier.transducer_gain_db', 'unit': 'dB',
                      'direction': 'maximize'},
        'constraints': [
            {'metric_id': 'amplifier.s11_db', 'unit': 'dB', 'comparator': 'le',
             'target': -10.0, 'scale': 10.0},
            {'metric_id': 'amplifier.s22_db', 'unit': 'dB', 'comparator': 'le',
             'target': -10.0, 'scale': 10.0},
            {'metric_id': 'amplifier.mu', 'unit': '1', 'comparator': 'ge',
             'target': 1.05, 'scale': 1.0},
            {'metric_id': 'amplifier.mu_prime', 'unit': '1', 'comparator': 'ge',
             'target': 1.05, 'scale': 1.0},
        ],
        'budget': {'max_candidates': 4, 'max_native_attempts': 4, 'wall_seconds': 600},
    }
    return {'revision_id':'rev_0001', 'idempotency_key':'new-native', 'campaign':campaign}


def queued_fixture(tmp_path, monkeypatch):
    """Synthetic authorization only; thread dispatch disabled, no solver executed."""
    monkeypatch.setattr('threading.Thread.start', lambda self: None)
    now = datetime.now(timezone.utc)
    ticket = {'schema':'metahz.rfic-native-ticket/1', 'ticket_id':'lifecycle-regression-fixture',
        'state':'active', 'allocation_reference':'software boundary regression only',
        'issued_by':'test fixture', 'starts_at':(now-timedelta(seconds=1)).isoformat(),
        'deadline':(now+timedelta(hours=1)).isoformat(), 'total_seconds':1000,
        'reserve_seconds':100, 'max_native_attempts':16, 'design_ids':[DESIGN]}
    yaml_io.write_yaml(tmp_path/'native-ticket.yaml', ticket)
    service = RficArrayService(tmp_path)
    job = service.submit_component_campaign(DESIGN, request(), OWNER)
    return service, job['job_id'], ticket


class CompletedFixtureProcess:
    """Controlled lifecycle fixture, never represents a native solver result."""
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def poll(self): return 0
    def wait(self, timeout): return 0


def test_cancel_before_dispatch_never_launches_child(tmp_path, monkeypatch):
    service, run_id, _ = queued_fixture(tmp_path, monkeypatch)
    launched = []
    monkeypatch.setattr('metaclaw_core.owned_process.popen', lambda *a, **k: launched.append(a) or CompletedFixtureProcess())
    service.cancel(run_id, OWNER)
    service._run(run_id, OWNER)
    assert launched == [], 'A queued cancellation must stop before child dispatch'
    assert service.status(run_id, OWNER)['state'] == 'cancelled'
    assert not service.active


def test_late_collection_preserves_restart_reconciliation(tmp_path, monkeypatch):
    service, run_id, _ = queued_fixture(tmp_path, monkeypatch)
    reconciled = []
    reads = []
    def restarted_during_worker(*args, **kwargs):
        restarted = RficArrayService(tmp_path)
        reconciled.append(restarted._owned(run_id, OWNER).job)
        return CompletedFixtureProcess()
    monkeypatch.setattr('metaclaw_core.owned_process.popen', restarted_during_worker)
    monkeypatch.setattr(service, '_read_result', lambda *args: reads.append(args) or {})
    service._run(run_id, OWNER)
    assert reads == [], 'Reconciled work cannot collect a late result'
    assert service._owned(run_id, OWNER).job == reconciled[0]
    assert not service.active


@pytest.mark.parametrize('close_at', ['worker_exit', 'collection'])
def test_ticket_closed_at_exit_or_collection_cannot_commit_success(tmp_path, monkeypatch, close_at):
    service, run_id, ticket = queued_fixture(tmp_path, monkeypatch)
    def close():
        yaml_io.write_yaml(tmp_path/'native-ticket.yaml', dict(ticket,state='exhausted'), overwrite=True)
    def completed(*args, **kwargs):
        if close_at == 'worker_exit': close()
        return CompletedFixtureProcess()
    def collected(*args):
        if close_at == 'collection': close()
        return {'fixture':'software lifecycle only'}
    monkeypatch.setattr('metaclaw_core.owned_process.popen', completed)
    monkeypatch.setattr(service, '_read_result', collected)
    service._run(run_id, OWNER)
    status = service.status(run_id, OWNER)
    assert status['state'] == 'failed', status
    assert 'ticket' in status['error'].lower() or 'authorization' in status['error'].lower()
    with pytest.raises(RuntimeError): service.result(run_id, OWNER)


@pytest.mark.parametrize('duplicate_key', [False, True])
def test_concurrent_service_admission_cannot_double_reserve(tmp_path, monkeypatch, duplicate_key):
    """Overlapping service instances share one durable allowance; no child runs."""
    original_start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, 'start', lambda thread:
        None if thread.name.startswith('rfic-array-') else original_start(thread))
    first, second = RficArrayService(tmp_path), RficArrayService(tmp_path)
    first.design(DESIGN, OWNER)
    now = datetime.now(timezone.utc)
    budget = request()['campaign']['budget']
    yaml_io.write_yaml(tmp_path/'native-ticket.yaml', {
        'schema':'metahz.rfic-native-ticket/1', 'ticket_id':'concurrent-test-fixture',
        'state':'active', 'allocation_reference':'test only, physical dispatch disabled',
        'issued_by':'test fixture', 'starts_at':(now-timedelta(seconds=1)).isoformat(),
        'deadline':(now+timedelta(hours=1)).isoformat(),
        'total_seconds':budget['wall_seconds']+15, 'reserve_seconds':0,
        'max_native_attempts':budget['max_native_attempts'], 'design_ids':[DESIGN]})
    from simulation import rfic_array_service as module
    reserve = module.native_ticket.reserve
    def delayed_reserve(*args, **kwargs):
        time.sleep(.15)  # Widen the production read-prior/write-reservation race.
        return reserve(*args, **kwargs)
    monkeypatch.setattr(module.native_ticket, 'reserve', delayed_reserve)
    barrier = threading.Barrier(2)
    def submit(pair):
        service, key = pair
        barrier.wait(timeout=5)
        try: return service.submit_component_campaign(DESIGN, dict(request(),idempotency_key=key), OWNER)
        except RuntimeError as error: return error
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, [(first,'concurrent-a'),(second,'concurrent-a' if duplicate_key else 'concurrent-b')]))
    rows = first.store.recover()
    assert len(rows) == 1, 'Two services must not spend the same ticket remainder'
    assert sum(isinstance(result,dict) for result in outcomes) == 1
    assert sum(row.job['native_reservation']['reserved_seconds'] for row in rows) <= budget['wall_seconds']+15
    if duplicate_key:
        replay = second.submit_component_campaign(DESIGN, dict(request(),idempotency_key='concurrent-a'), OWNER)
        assert replay['job_id'] == rows[0].job['id']
        assert len(first.store.recover()) == 1


def test_runlock_contention_is_immediate_controlled_http_error(tmp_path):
    from flask import Flask
    from simulation.rfic_routes import register_rfic_routes
    from metaclaw_core.file_lock import RunLock
    from simulation.test_rfic_array_service import request as beam_request
    app = Flask(__name__)
    register_rfic_routes(app, runtime_dir=tmp_path, principal_getter=lambda: OWNER)
    client = app.test_client()
    assert client.get('/api/rfic/array4x4/readiness').status_code == 200
    with RunLock(tmp_path/'rfic-array4x4'):
        started = time.monotonic()
        response = client.post(f'/api/rfic/array4x4/designs/{DESIGN}/beam-evaluations',
            data=yaml_io.dumps(beam_request()), content_type='application/yaml')
        assert time.monotonic()-started < 1
    assert response.status_code == 409
    assert 'Another runner owns' in response.text


def test_collection_cannot_run_past_original_monotonic_deadline(tmp_path, monkeypatch):
    service, run_id, _ = queued_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr('metaclaw_core.owned_process.popen', lambda *a, **k: CompletedFixtureProcess())
    monkeypatch.setattr('simulation.rfic_array_service.native_ticket.remaining_dispatch_seconds', lambda reservation: .08)
    def delayed_collection(*args):
        time.sleep(.1)
        return {'fixture':'software only'}
    monkeypatch.setattr(service, '_read_result', delayed_collection)
    service._run(run_id, OWNER)
    status = service.status(run_id, OWNER)
    assert status['state'] == 'failed' and 'deadline' in status['error']
    assert status['execution']['result_admitted'] is False
    assert status['execution']['elapsed_seconds'] >= .08
    assert status['execution']['reservation_refund_seconds'] == 0


def test_missing_and_closed_ticket_refuse_before_job_or_thread(tmp_path, monkeypatch):
    monkeypatch.setattr('threading.Thread.start', lambda self: pytest.fail('No worker may start'))
    service = RficArrayService(tmp_path)
    assert service.readiness(OWNER)['capabilities']['component_campaign']['ready'] is False
    with pytest.raises(TicketBlocked):
        service.submit_component_campaign(DESIGN, request(), OWNER)
    assert service.list(OWNER)['jobs'] == []
    yaml_io.write_yaml(tmp_path/'native-ticket.yaml', {'state':'exhausted'})
    assert service.readiness(OWNER)['capabilities']['component_campaign']['ready'] is False
    with pytest.raises(TicketBlocked):
        service.submit_component_campaign(DESIGN, request(), OWNER)
    assert service.list(OWNER)['jobs'] == []


def test_retained_submission_idempotent_but_new_key_cannot_reset_exhaustion(tmp_path, monkeypatch):
    monkeypatch.setattr('threading.Thread.start', lambda self: None)
    service = RficArrayService(tmp_path)
    now = datetime.now(timezone.utc)
    req = request()
    budget = req['campaign']['budget']
    ticket = {'schema':'metahz.rfic-native-ticket/1', 'ticket_id':'synthetic-runtime-test',
        'state':'active', 'allocation_reference':'test only; no launched worker',
        'issued_by':'test fixture', 'starts_at':(now-timedelta(seconds=1)).isoformat(),
        'deadline':(now+timedelta(hours=1)).isoformat(),
        'total_seconds':budget['wall_seconds']+15, 'reserve_seconds':0,
        'max_native_attempts':budget['max_native_attempts'], 'design_ids':[DESIGN]}
    yaml_io.write_yaml(tmp_path/'native-ticket.yaml', ticket)
    first = service.submit_component_campaign(DESIGN, req, OWNER)
    service.active.clear()
    restarted = RficArrayService(tmp_path)
    assert restarted.readiness(OWNER)['capabilities']['component_campaign']['ready'] is False
    assert restarted.submit_component_campaign(DESIGN, req, OWNER)['job_id'] == first['job_id']
    with pytest.raises(TicketBlocked, match='aggregate'):
        restarted.submit_component_campaign(DESIGN, dict(req,idempotency_key='new-key'), OWNER)
    assert len(restarted.list(OWNER)['jobs']) == 1


def test_direct_worker_without_ticket_does_not_create_allocation(tmp_path):
    yaml_io.write_yaml(tmp_path/'request.yaml', {'job_id':'test-only',
        'project':{'design_id':DESIGN}, 'campaign':request()['campaign']})
    # Exercise the same subprocess boundary as production. Runtime modules
    # never import solver implementation packages into the service process.
    result = subprocess.run([sys.executable, '-m',
        'metaclaw_solvers.rfic_array.component_campaign_worker', '--run-dir', str(tmp_path)],
        capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'requires the server-owned reservation' in result.stderr
    assert not (tmp_path/'allocation.yaml').exists()
    assert not (tmp_path/'campaign').exists()


def test_watchdog_terminates_real_owned_child_before_accepting_partial_output(tmp_path, monkeypatch):
    """Exercise parent process cleanup with a sleeping Python child, never a solver."""
    from metaclaw_core import owned_process
    import simulation.rfic_array_service as service_module
    now = datetime.now(timezone.utc)
    yaml_io.write_yaml(tmp_path/'native-ticket.yaml', {
        'schema':'metahz.rfic-native-ticket/1', 'ticket_id':'synthetic-watchdog-test',
        'state':'active', 'allocation_reference':'test only, native worker replaced with sleep',
        'issued_by':'test fixture', 'starts_at':(now-timedelta(seconds=1)).isoformat(),
        'deadline':(now+timedelta(hours=1)).isoformat(), 'total_seconds':1000,
        'reserve_seconds':100, 'max_native_attempts':16, 'design_ids':[DESIGN]})
    original = owned_process.popen
    children = []
    grandchild_path = tmp_path/'owned-grandchild.pid'
    def fake_worker(args, **kwargs):
        script = ('import subprocess,sys,time; from pathlib import Path; '
            'child=subprocess.Popen([sys.executable,"-B","-c","import time; time.sleep(20)"]); '
            f'Path({str(grandchild_path)!r}).write_text(str(child.pid)); time.sleep(20)')
        child = original([sys.executable, '-B', '-c', script], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(owned_process, 'popen', fake_worker)
    monkeypatch.setattr(service_module.native_ticket, 'remaining_dispatch_seconds', lambda reservation: .5)
    service = RficArrayService(tmp_path)
    submitted = service.submit_component_campaign(DESIGN, request(), OWNER)
    deadline = time.monotonic()+15
    while service.active and time.monotonic()<deadline:
        time.sleep(.025)
    assert not service.active
    status = service.status(submitted['job_id'], OWNER)
    assert status['state'] == 'failed' and 'deadline' in status['error']
    assert children and all(child.poll() is not None for child in children)
    import psutil
    assert grandchild_path.is_file(), 'The owned child must exercise an actual descendant'
    assert not psutil.pid_exists(int(grandchild_path.read_text()))
    assert status['execution']['elapsed_seconds'] > 0
    assert status['execution']['result_admitted'] is False
    with pytest.raises(RuntimeError):
        service.result(submitted['job_id'], OWNER)
