"""Inert-worker lifecycle, ownership and admission tests for circuit T1 jobs.

No native circuit, model, search or comparison code runs here. A fake worker
module written to a temporary directory implements only the runtime/worker
file protocol, so these tests exercise real owned subprocesses, cancellation
delivery, restart recovery and record binding without solver claims.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import time

from flask import Flask
import pytest

from metaclaw_core import yaml_io
from simulation import rfic_circuit_t1_service as t1
from simulation import rfic_service as service_module
from simulation.rfic_circuit_t1_service import RficCircuitT1Service
from simulation.rfic_routes import register_rfic_routes

OWNER = 'owner-a'
FOREIGN = 'owner-b'
FAKE_WORKER = r'''
"""Inert protocol-only worker for runtime tests."""
import argparse, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from metaclaw_core import yaml_io

def now(offset=0.0):
    return (datetime.now(timezone.utc) + timedelta(seconds=offset)).isoformat(timespec='milliseconds')

def log(entry):
    target = os.environ.get('T1_FAKE_LOG')
    if target:
        with open(target, 'a', encoding='utf-8') as stream:
            stream.write(entry + '\n')

# The reviewed program's fixed allowances; a worker never chooses its own limits.
LIMITS = {'control': (38, 0), 'ado': (38, 18), 'smoke': (3, 0), 'compare': (10, 0)}

def usage(request, charged=0, requests=0, rounds=0, limits=None):
    native, model = limits or LIMITS[request['arm'] or request['operation']]
    requests, rounds = min(requests, model), min(rounds, model)
    return dict(charged_native_attempts=charged, native_attempt_limit=native, live_model_rounds=rounds,
                model_requests=requests, model_request_limit=model)

def inputs(arm):
    return dict(arm=arm, budget=dict(native_attempts=LIMITS[arm][0], model_requests=LIMITS[arm][1]))

def report(request, status='completed'):
    operation = request['operation']
    if operation == 'init':
        return dict(schema='metahz.rfic-circuit-t1-pair-init/1', pair_id=request['pair_id'],
                    arms={arm: dict(campaign_id=cid, campaign=dict(id=cid, model=request['model'], **inputs(arm)))
                          for arm, cid in request['arms'].items()})
    if operation in ('run', 'status'):
        return dict(schema='metahz.rfic-circuit-t1-arm-report/1', pair_id=request['pair_id'], arm=request['arm'],
                    campaign_id=request['campaign_id'], status=status, inputs=inputs(request['arm']),
                    usage=usage(request, charged=3, requests=1, rounds=1))
    if operation == 'reconcile':
        return dict(schema='metahz.rfic-circuit-t1-reconcile-report/1', pair_id=request['pair_id'],
                    arm=request['arm'], campaign_id=request['campaign_id'], reason=request['reason'])
    if operation == 'compare':
        return dict(schema='metahz.rfic-circuit-t1-comparison-report/1', pair_id=request['pair_id'], budget_attempts=38,
                    arms={arm: dict(campaign_id=cid, usage=usage(dict(request, arm=arm), charged=38, requests=6, rounds=6))
                          for arm, cid in request['arms'].items()})
    return dict(schema='metahz.rfic-circuit-t1-smoke-report/1', pair_id=request['pair_id'],
                trials=[dict(charged_index=k) for k in (1, 2, 3)])

def envelope(request, started, outcome, error=None, **changes):
    value = dict(schema='metahz.rfic-circuit-t1-job-result/1', run_id=request['run_id'], input_id=request['input_id'],
                 operation=request['operation'], pair_id=request['pair_id'], arm=request['arm'],
                 campaign_id=request['campaign_id'], started_at=started, completed_at=now(), outcome=outcome,
                 error=error, usage=usage(request, charged=3, requests=1, rounds=1) if request['operation'] in ('run', 'compare', 'smoke') else None,
                 report=report(request))
    value.update(changes)
    return value

def progress(directory, request, phase, charged, limits=None):
    yaml_io.write_yaml(directory / 'progress.yaml', dict(schema='metahz.rfic-circuit-t1-job-progress/1',
        run_id=request['run_id'], input_id=request['input_id'], reported_at=now(), phase=phase,
        usage=usage(request, charged=charged, limits=limits) if limits or (request['arm'] or request['operation']) in LIMITS else None),
        overwrite=True)
    yaml_io.write_yaml(directory / 'snapshot.yaml', dict(schema='metahz.rfic-circuit-t1-job-snapshot/1',
        run_id=request['run_id'], input_id=request['input_id'], reported_at=now(), report=report(request, 'running')), overwrite=True)

def execute(directory):
    directory = Path(directory)
    request = yaml_io.read_yaml(directory / 'request.yaml')
    behavior = os.environ.get('T1_FAKE_BEHAVIOR', 'complete')
    log(f"run {request['operation']} {request['run_id']} {behavior}")
    started = now()
    if behavior == 'real_protocol':
        # The shipped worker's request validation and record writer, with inert content.
        from metaclaw_solvers.rfic_amplifier.circuit_t1_worker import JobFiles, load_request, now as worker_now
        directory, checked = load_request(directory)
        files = JobFiles(directory, checked)
        begun = worker_now()
        files.progress('recording', usage(checked, charged=1) if checked['operation'] != 'init' else None, report(checked))
        files.result(begun, 'completed', None, usage(checked, charged=1) if checked['operation'] in ('run', 'compare', 'smoke') else None, report(checked))
        return
    if behavior == 'crash':
        raise RuntimeError('fake worker crash before any record')
    if behavior in ('wait_for_cancel', 'ignore_cancel', 'progress_bad_limit'):
        progress(directory, request, 'native_trial', 2, limits=(99, 0) if behavior == 'progress_bad_limit' else None)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if (directory / 'cancel.requested').exists() and behavior in ('wait_for_cancel', 'progress_bad_limit'):
                yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'paused',
                    usage=usage(request, charged=2) if request['operation'] in ('run', 'compare', 'smoke') else None))
                return
            time.sleep(0.05)
        raise RuntimeError('fake worker waited without cancellation')
    changes = {}
    if behavior == 'foreign_input':
        changes['input_id'] = 'ffffffffffff'
    elif behavior == 'wrong_campaign':
        changes['report'] = {**report(request), 'campaign_id': 't1ado_20260101t000000000_abcdef'}
    elif behavior == 'bad_usage':
        changes['usage'] = usage(request, charged=39)
    elif behavior == 'inflated_limits':
        changes['usage'] = usage(request, charged=40, limits=(99, 18))
    elif behavior == 'control_model_requests':
        changes['usage'] = usage(request, charged=3, requests=4, rounds=4, limits=(38, 18))
    elif behavior == 'nested_control_model':
        changed = report(request)
        changed['arms']['control']['usage'] = usage(dict(request, arm='control'), charged=38, requests=4, limits=(38, 18))
        changes['report'] = changed
    elif behavior == 'report_usage_differs':
        changed = report(request)
        changed['usage'] = usage(request, charged=3, limits=(38, 99))
        changes['report'] = changed
    elif behavior == 'budget_differs':
        changed = report(request)
        changed['inputs'] = dict(arm=request['arm'], budget=dict(native_attempts=40, model_requests=18))
        changes['report'] = changed
    elif behavior == 'init_usage':
        changes['usage'] = usage(dict(request, arm='ado'), charged=0)
    elif behavior == 'smoke_extra_trials':
        changed = report(request)
        changed['trials'] = [dict(charged_index=k) for k in (1, 2, 3, 4)]
        changes['report'] = changed
    elif behavior == 'stale_time':
        started = '2020-01-01T00:00:00.000+00:00'
    elif behavior == 'extra_key':
        changes['native_path'] = 'C:/elsewhere'
    elif behavior == 'failed_init':
        yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'failed', error='fake init refused'))
        return
    elif behavior == 'paused_no_report':
        yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'paused', error='Stopped on request.', report=None))
        return
    elif behavior == 'crash_record':
        yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'failed', error='RuntimeError: fake refusal',
                                                               usage=None, report=None))
        return
    elif behavior == 'partial':
        yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'partial', error='fake infrastructure stop'))
        return
    elif behavior == 'blocked':
        yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'blocked',
                                                               error='A charged attempt was interrupted; the stage never relaunches.'))
        return
    progress(directory, request, 'recording', 3)
    yaml_io.write_yaml(directory / 'result.yaml', envelope(request, started, 'completed', **changes))

def describe(output):
    behavior = os.environ.get('T1_FAKE_DESCRIBE', 'ready')
    log('describe ' + behavior)
    if behavior == 'crash':
        raise RuntimeError('fake description failure')
    value = dict(schema='metahz.rfic-circuit-t1-runtime-readiness/1', ready=behavior == 'ready', checked_at=now(),
                 worker=dict(available=True, detail='fake'), native=dict(ready=True, engine='ngspice', version='ngspice-47', detail='fake'),
                 model=dict(ready=True, service='ollama', default='gemma4:e4b', installed=['gemma4:e4b'], detail='fake'),
                 study=dict(topology_id='fake'), blockers=[] if behavior == 'ready' else ['Fake native dependency missing'])
    if behavior == 'extra_key':
        value['unexpected'] = True
    yaml_io.write_yaml(output, value)

parser = argparse.ArgumentParser()
parser.add_argument('--run-dir'); parser.add_argument('--describe', action='store_true'); parser.add_argument('--output')
args = parser.parse_args()
try:
    if args.describe:
        describe(args.output)
    else:
        execute(args.run_dir)
except Exception as exc:
    print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
    sys.exit(1)
'''


class FakeWorkerService(RficCircuitT1Service):
    """The real service with only its worker module/environment substituted."""
    WORKER_MODULE = 'fake_t1_worker'
    behavior = 'complete'
    describe_behavior = 'ready'
    module_root: Path
    log_path: Path

    def _worker_available(self):
        return True

    def _worker_environment(self):
        env = super()._worker_environment()
        env['PYTHONPATH'] = str(self.module_root) + os.pathsep + env['PYTHONPATH']
        env.update(T1_FAKE_BEHAVIOR=self.behavior, T1_FAKE_DESCRIBE=self.describe_behavior, T1_FAKE_LOG=str(self.log_path))
        return env


@pytest.fixture
def service(tmp_path):
    module_root = tmp_path / 'fake-modules'
    module_root.mkdir()
    (module_root / 'fake_t1_worker.py').write_text(FAKE_WORKER, encoding='utf-8')
    FakeWorkerService.module_root = module_root
    FakeWorkerService.log_path = tmp_path / 'invocations.log'
    instance = FakeWorkerService(tmp_path / 'runtime')
    instance.behavior = 'complete'
    instance.describe_behavior = 'ready'
    yield instance
    deadline = time.monotonic() + 30
    while instance.active and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not instance.active


def invocations(service):
    return service.log_path.read_text(encoding='utf-8').splitlines() if service.log_path.exists() else []


def settle(service, run_id, owner=OWNER, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = service.status(run_id, owner)
        if run_id not in service.active and status['status'] not in {'queued', 'running', 'cancelling'}:
            return status
        time.sleep(0.05)
    raise AssertionError(f'Fake worker did not settle: {service.status(run_id, owner)}')


def ready_pair(service, owner=OWNER):
    created = service.create_pair(dict(schema=t1.CREATE_SCHEMA, model='gemma4:e4b'), owner)
    assert created['pair']['state'] == 'initializing'
    assert created['job']['operation'] == 'init' and created['job']['pair_id'] == created['pair']['pair_id']
    assert settle(service, created['job']['run_id'], owner)['status'] == 'completed'
    pair = service.pair(created['pair']['pair_id'], owner)
    assert pair['state'] == 'ready'
    return pair


def submit(service, pair, operation='run', arm='control', owner=OWNER, **extra):
    value = dict(schema=t1.SUBMIT_SCHEMA, pair_id=pair['pair_id'], operation=operation, **extra)
    if t1.OPERATIONS[operation]['arm']:
        value['arm'] = arm
    return service.submit(value, owner)


def wait_for(path, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError(f'{path} was not written')


def test_missing_worker_readiness_spawns_and_provisions_nothing(tmp_path, monkeypatch):
    service = RficCircuitT1Service(tmp_path / 'runtime')
    monkeypatch.setattr(t1.importlib.util, 'find_spec', lambda name: None)
    monkeypatch.setattr(t1.owned_process, 'popen', lambda *a, **k: pytest.fail('No process may start for readiness'))
    value = service.readiness()
    assert value['ready'] is False and value['study'] is None
    assert 'does not include the circuit design (ADO) worker' in value['blockers'][0]
    assert 'Traceback' not in value['blockers'][0]
    assert list(service.catalog.iterdir()) == [] and list(service.pairs_root.iterdir()) == []
    assert service.pairs(OWNER) == {'pairs': []} and service.list(OWNER) == {'jobs': []}


def test_readiness_is_a_cached_read_only_description(service):
    first = service.readiness()
    assert first['ready'] is True and first['model']['default'] == 'gemma4:e4b'
    assert service.readiness() is first
    assert invocations(service) == ['describe ready']
    assert list(service.catalog.iterdir()) == [] and list(service.pairs_root.iterdir()) == []
    assert service.list(OWNER) == {'jobs': []}


@pytest.mark.parametrize('behavior', ['crash', 'extra_key'])
def test_readiness_fails_closed_on_malformed_or_failed_description(service, behavior):
    service.describe_behavior = behavior
    value = service.readiness()
    assert value['ready'] is False and value['worker']['available'] is False
    assert value['blockers'] and 'Traceback' not in value['blockers'][0]


def test_readiness_not_ready_description_keeps_its_blockers(service):
    service.describe_behavior = 'not_ready'
    value = service.readiness()
    assert value['ready'] is False and value['blockers'] == ['Fake native dependency missing']


def test_explicit_creation_freezes_bound_campaign_identities(service):
    pair = ready_pair(service)
    assert t1.PAIR_ID.fullmatch(pair['pair_id'])
    suffix = pair['pair_id'].removeprefix('t1pair_')
    assert pair['arms'] == {'control': {'campaign_id': 't1ctl_' + suffix}, 'ado': {'campaign_id': 't1ado_' + suffix}}
    assert pair['campaigns']['ado'] == {'id': 't1ado_' + suffix, 'arm': 'ado', 'model': 'gemma4:e4b',
                                        'budget': {'native_attempts': 38, 'model_requests': 18}}
    assert [job['operation'] for job in pair['jobs']] == ['init']
    assert service._pair_directory(pair['pair_id']).is_dir() and service._pair_directory(pair['pair_id']).name == pair['pair_id'][-6:]
    assert service.pairs(OWNER)['pairs'][0]['pair_id'] == pair['pair_id']
    assert 'owner_id' not in pair and 'jobs' not in service.pairs(OWNER)['pairs'][0]
    assert service.pairs(FOREIGN) == {'pairs': []}
    with pytest.raises(KeyError):
        service.pair(pair['pair_id'], FOREIGN)


def test_failed_initialization_leaves_an_unusable_study(service):
    service.behavior = 'failed_init'
    created = service.create_pair(dict(schema=t1.CREATE_SCHEMA, model='gemma4:e4b'), OWNER)
    assert settle(service, created['job']['run_id'])['status'] == 'failed'
    pair = service.pair(created['pair']['pair_id'], OWNER)
    assert pair['state'] == 'init_failed' and pair['error'] == 'fake init refused'
    with pytest.raises(RuntimeError, match='not ready'):
        submit(service, pair)


@pytest.mark.parametrize('payload', [
    dict(schema=t1.CREATE_SCHEMA),
    dict(schema=t1.CREATE_SCHEMA, model='gemma4:e4b', root='C:/elsewhere'),
    dict(schema='metahz.other/1', model='gemma4:e4b'),
    dict(schema=t1.CREATE_SCHEMA, model='../../etc'),
    dict(schema=t1.CREATE_SCHEMA, model=7),
    [],
])
def test_creation_rejects_open_or_unsafe_payloads(service, payload):
    with pytest.raises(ValueError):
        service.create_pair(payload, OWNER)
    assert list(service.pairs_root.iterdir()) == [] and invocations(service) == []


def test_submission_is_closed_and_owner_scoped(service):
    pair = ready_pair(service)
    base = dict(schema=t1.SUBMIT_SCHEMA, pair_id=pair['pair_id'])
    for payload in (dict(base, operation='init'), dict(base, operation='run'), dict(base, operation='run', arm='both'),
                    dict(base, operation='run', arm='control', model='other'), dict(base, operation='reconcile', arm='ado'),
                    dict(base, operation='reconcile', arm='ado', reason=''), dict(base, operation='compare', arm='ado'),
                    dict(base, schema='metahz.other/1', operation='compare'), dict(base, operation='delete')):
        with pytest.raises(ValueError):
            service.submit(payload, OWNER)
    for pair_id in ('../' + pair['pair_id'], pair['pair_id'] + '/..', 't1pair_x'):
        with pytest.raises(KeyError):
            service.submit(dict(base, pair_id=pair_id, operation='compare'), OWNER)
    with pytest.raises(KeyError):
        service.submit(dict(base, operation='compare'), FOREIGN)
    assert [job['operation'] for job in service.list(OWNER)['jobs']] == ['init']


def test_completed_run_admits_only_its_own_bound_record(service):
    pair = ready_pair(service)
    job = submit(service, pair, arm='ado')
    assert job['status'] in {'queued', 'running'} and job['campaign_id'] == pair['arms']['ado']['campaign_id']
    status = settle(service, job['run_id'])
    assert status['status'] == 'completed' and status['usage']['charged_native_attempts'] == 3
    record = service.result(job['run_id'], OWNER)
    assert record['final'] is True and record['outcome'] == 'completed'
    assert record['report']['campaign_id'] == pair['arms']['ado']['campaign_id'] and record['report']['arm'] == 'ado'
    assert record['job']['run_id'] == job['run_id']
    manifest = yaml_io.read_yaml(service.root / job['run_id'] / 'run.yaml')
    assert manifest['status'] == 'completed' and manifest['admission'].startswith('Worker record bound')
    for action in (service.status, service.result, service.cancel):
        with pytest.raises(KeyError):
            action(job['run_id'], FOREIGN)
    assert service.list(FOREIGN) == {'jobs': []}


def test_leftover_record_from_another_job_is_never_admitted(service):
    pair = ready_pair(service)
    first = submit(service, pair)
    assert settle(service, first['run_id'])['status'] == 'completed'
    service.behavior = 'crash'
    second = submit(service, pair)
    assert settle(service, second['run_id'])['status'] == 'failed'
    shutil.copyfile(service.root / first['run_id'] / 'result.yaml', service.root / second['run_id'] / 'result.yaml')
    with pytest.raises(RuntimeError, match='no admissible study record'):
        service.result(second['run_id'], OWNER)
    assert service.status(second['run_id'], OWNER)['status'] == 'failed'
    # The copied bytes also cannot make the original admitted record ambiguous.
    assert service.result(first['run_id'], OWNER)['job']['run_id'] == first['run_id']


@pytest.mark.parametrize('behavior', ['foreign_input', 'wrong_campaign', 'bad_usage', 'stale_time', 'extra_key'])
def test_mismatched_or_unbounded_worker_records_fail_closed(service, behavior):
    pair = ready_pair(service)
    service.behavior = behavior
    job = submit(service, pair)
    status = settle(service, job['run_id'])
    assert status['status'] == 'failed' and status['error']
    # Only this job's own earlier progress remains visible, never as a final record.
    record = service.result(job['run_id'], OWNER)
    assert record['final'] is False and record['outcome'] is None and record['report']['status'] == 'running'
    assert record['job']['status'] == 'failed'
    assert yaml_io.read_yaml(service.root / job['run_id'] / 'run.yaml')['admission'] == 'No worker record was admitted for this job.'


def test_shipped_worker_protocol_writer_is_admitted_end_to_end(service):
    service.behavior = 'real_protocol'
    pair = ready_pair(service)
    job = submit(service, pair, arm='ado')
    status = settle(service, job['run_id'])
    assert status['status'] == 'completed' and status['usage']['charged_native_attempts'] == 1
    record = service.result(job['run_id'], OWNER)
    assert record['final'] is True and record['report']['campaign_id'] == pair['arms']['ado']['campaign_id']


def test_failed_record_without_report_is_admitted_as_failure_only(service):
    pair = ready_pair(service)
    service.behavior = 'crash_record'
    job = submit(service, pair, operation='compare')
    status = settle(service, job['run_id'])
    assert status['status'] == 'failed' and status['error'] == 'RuntimeError: fake refusal'
    record = service.result(job['run_id'], OWNER)
    assert record['final'] is True and record['outcome'] == 'failed' and record['report'] is None
    # A failed verification is visible as its own job but never becomes the study's comparison.
    assert service.pair(pair['pair_id'], OWNER)['comparison_run_id'] is None
    with pytest.raises(RuntimeError, match='No completed comparison'):
        service.comparison(pair['pair_id'], OWNER)
    service.behavior = 'complete'
    admitted = submit(service, pair, operation='compare')
    assert settle(service, admitted['run_id'])['status'] == 'completed'
    service.behavior = 'crash_record'
    later = submit(service, pair, operation='compare')
    assert settle(service, later['run_id'])['status'] == 'failed'
    assert service.comparison(pair['pair_id'], OWNER)['run_id'] == admitted['run_id']


def test_partial_record_is_distinct_from_completion(service):
    pair = ready_pair(service)
    service.behavior = 'partial'
    job = submit(service, pair, operation='compare')
    status = settle(service, job['run_id'])
    assert status['status'] == 'partial' and status['error'] == 'fake infrastructure stop'
    study = service.pair(pair['pair_id'], OWNER)
    assert study['comparison_run_id'] is None and study['latest_comparison_run_id'] == job['run_id']
    assert study['searches_frozen'] is False
    with pytest.raises(RuntimeError, match=f"No completed comparison.*latest partial comparison is job {job['run_id']}"):
        service.comparison(pair['pair_id'], OWNER)
    record = service.result(job['run_id'], OWNER)
    assert record['final'] is True and record['outcome'] == 'partial' and record['report']['pair_id'] == pair['pair_id']


def test_changed_record_or_study_identity_becomes_unverifiable(service):
    pair = ready_pair(service)
    job = submit(service, pair)
    assert settle(service, job['run_id'])['status'] == 'completed'
    path = service.root / job['run_id'] / 'result.yaml'
    original = path.read_bytes()
    value = yaml_io.read_yaml(path)
    value['report']['campaign_id'] = pair['arms']['ado']['campaign_id']
    yaml_io.write_yaml(path, value, overwrite=True)
    assert service.status(job['run_id'], OWNER)['status'] == 'unverifiable'
    with pytest.raises(RuntimeError, match='no longer be verified'):
        service.result(job['run_id'], OWNER)
    path.write_bytes(original)
    assert service.status(job['run_id'], OWNER)['status'] == 'completed'
    catalog = service.catalog / (pair['pair_id'] + '.yaml')
    record = yaml_io.read_yaml(catalog)
    record['arms']['control'] = 't1ctl_20260101t000000000_abcdef'
    yaml_io.write_yaml(catalog, record, overwrite=True)
    assert service.status(job['run_id'], OWNER)['status'] == 'unverifiable'


def test_cancel_is_delivered_to_the_worker_and_recorded_as_paused(service):
    pair = ready_pair(service)
    service.behavior = 'wait_for_cancel'
    job = submit(service, pair, arm='ado')
    wait_for(service.root / job['run_id'] / 'progress.yaml')
    running = service.status(job['run_id'], OWNER)
    assert running['status'] == 'running' and running['phase'] == 'native_trial' and running['usage']['charged_native_attempts'] == 2
    snapshot = service.result(job['run_id'], OWNER)
    assert snapshot['final'] is False and snapshot['report']['status'] == 'running'
    cancelling = service.cancel(job['run_id'], OWNER)
    assert cancelling['status'] in {'cancelling', 'paused'} and cancelling['cancel_requested'] is True
    status = settle(service, job['run_id'])
    assert status['status'] == 'paused' and status['cancel_requested'] is True
    assert status['usage']['charged_native_attempts'] == 2
    assert service.result(job['run_id'], OWNER)['final'] is True


def test_worker_ignoring_cancel_is_terminated_and_left_for_reconcile(service, monkeypatch):
    monkeypatch.setattr(FakeWorkerService, 'CANCEL_GRACE_SECONDS', 1)
    pair = ready_pair(service)
    service.behavior = 'ignore_cancel'
    job = submit(service, pair)
    wait_for(service.root / job['run_id'] / 'progress.yaml')
    service.cancel(job['run_id'], OWNER)
    status = settle(service, job['run_id'])
    assert status['status'] == 'cancelled' and 'reconcile' in status['error'] and 'Nothing will be rerun' in status['error']
    assert status['usage']['charged_native_attempts'] == 2
    record = service.result(job['run_id'], OWNER)
    assert record['final'] is False and record['outcome'] is None


def test_runtime_ceiling_asks_for_cancellation_before_termination(service, monkeypatch):
    monkeypatch.setattr(FakeWorkerService, 'CANCEL_GRACE_SECONDS', 1)
    monkeypatch.setitem(t1.OPERATIONS, 'status', {**t1.OPERATIONS['status'], 'seconds': 1})
    pair = ready_pair(service)
    service.behavior = 'ignore_cancel'
    job = submit(service, pair, operation='status')
    status = settle(service, job['run_id'])
    assert status['status'] == 'cancelled'
    assert 'runtime ceiling' in (service.root / job['run_id'] / 'cancel.requested').read_text(encoding='utf-8')


def test_one_bounded_job_at_a_time(service):
    pair = ready_pair(service)
    service.behavior = 'wait_for_cancel'
    job = submit(service, pair)
    with pytest.raises(RuntimeError, match='already active'):
        submit(service, pair, arm='ado')
    with pytest.raises(RuntimeError, match='already active'):
        service.create_pair(dict(schema=t1.CREATE_SCHEMA, model='gemma4:e4b'), OWNER)
    wait_for(service.root / job['run_id'] / 'progress.yaml')
    service.cancel(job['run_id'], OWNER)
    assert settle(service, job['run_id'])['status'] == 'paused'


def queued_job(service, pair, status='queued'):
    record = service._load_pair(pair['pair_id'])
    job = service._admit_job(OWNER, record, 'run', 'control', None)
    if status == 'running':
        service.store.claim(job['id'], 'previous-process-worker', 1)
    return job


def test_cancel_before_start_never_launches_a_worker(service):
    pair = ready_pair(service)
    before = invocations(service)
    job = queued_job(service, pair)
    cancelled = service.cancel(job['id'], OWNER)
    assert cancelled['status'] == 'cancelled' and 'no native or model operation ran' in cancelled['error']
    assert (service.root / job['id'] / 'cancel.requested').exists()
    service._start(job['id'], OWNER)
    deadline = time.monotonic() + 10
    while service.active and time.monotonic() < deadline:
        time.sleep(0.05)
    assert invocations(service) == before


def test_restart_interrupts_without_rerun_or_reconcile(service, monkeypatch):
    pair = ready_pair(service)
    running = queued_job(service, pair, 'running')
    # A second study whose init worker was running when the runtime stopped.
    pending = dict(service._load_pair(pair['pair_id']), pair_id='t1pair_20260101t000000000_abcdef', state='initializing',
                   arms={'control': 't1ctl_20260101t000000000_abcdef', 'ado': 't1ado_20260101t000000000_abcdef'}, campaigns=None)
    service._pair_directory(pending['pair_id']).mkdir()
    init = service._admit_job(OWNER, pending, 'init', None, None)
    service.store.claim(init['id'], 'previous-process-worker', 1)
    service._save_pair(dict(pending, init_run_id=init['id']))
    queued = queued_job(service, pair)
    assert service.pair(pending['pair_id'], OWNER)['state'] == 'initializing'
    monkeypatch.setattr(service_module.owned_process, 'popen', lambda *a, **k: pytest.fail('Restart must not rerun work'))
    monkeypatch.setattr(t1.owned_process, 'popen', lambda *a, **k: pytest.fail('Restart must not rerun work'))
    reopened = FakeWorkerService(service.root)
    for job in (running, queued, init):
        status = reopened.status(job['id'], OWNER)
        assert status['status'] == 'interrupted' and 'Nothing was rerun' in status['error']
        assert 'receipt still recorded as running keeps that arm or stage blocked' in status['error']
        with pytest.raises(RuntimeError):
            reopened.result(job['id'], OWNER)
    assert reopened.pair(pending['pair_id'], OWNER)['state'] == 'init_failed'
    assert reopened.pair(pair['pair_id'], OWNER)['state'] == 'ready'
    with pytest.raises(RuntimeError, match='not ready'):
        reopened.submit(dict(schema=t1.SUBMIT_SCHEMA, pair_id=pending['pair_id'], operation='compare'), OWNER)
    assert not reopened.active


def test_comparison_is_bound_to_its_admitted_compare_job(service):
    pair = ready_pair(service)
    with pytest.raises(RuntimeError, match='No completed comparison'):
        service.comparison(pair['pair_id'], OWNER)
    job = submit(service, pair, operation='compare')
    assert settle(service, job['run_id'])['status'] == 'completed'
    comparison = service.comparison(pair['pair_id'], OWNER)
    assert comparison['run_id'] == job['run_id'] and comparison['pair_id'] == pair['pair_id']
    assert comparison['report']['arms']['ado']['campaign_id'] == pair['arms']['ado']['campaign_id']
    other = ready_pair(service)
    with pytest.raises(RuntimeError, match='No completed comparison'):
        service.comparison(other['pair_id'], OWNER)
    with pytest.raises(KeyError):
        service.comparison(pair['pair_id'], FOREIGN)
    (service.root / job['run_id'] / 'result.yaml').write_text('schema: stale\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='no longer be verified'):
        service.comparison(pair['pair_id'], OWNER)


def test_reconcile_requires_explicit_reason_and_binds_it(service):
    pair = ready_pair(service)
    job = submit(service, pair, operation='reconcile', arm='ado', reason='Operator inspected the interrupted trial.')
    assert settle(service, job['run_id'])['status'] == 'completed'
    record = service.result(job['run_id'], OWNER)
    assert record['report']['reason'] == 'Operator inspected the interrupted trial.'
    request = yaml_io.read_yaml(service.root / job['run_id'] / 'request.yaml')
    assert request['reason'] == record['report']['reason'] and request['arm'] == 'ado'


def test_worker_environment_forwards_only_declared_dependency_paths(tmp_path):
    shared = tmp_path / 'rfic-amplifier' / 'native-worker.yaml'
    shared.parent.mkdir()
    dependencies = str((tmp_path / 'deps').resolve())
    yaml_io.write_yaml(shared, dict(schema='metaclaw.rfic-native-worker/1', dependencies_root=dependencies,
        qualification_root=str(tmp_path), run_plan=str(tmp_path / 'plan.yaml'), run_ledger=str(tmp_path / 'ledger')))
    service = RficCircuitT1Service(tmp_path / 'rfic-circuit-t1', shared_native_config=shared)
    env = service._worker_environment()
    assert env['METACLAW_RFIC_DEPENDENCIES'] == dependencies
    for variable in ('METACLAW_RFIC_RUN_PLAN', 'METACLAW_RFIC_RUN_LEDGER', 'METACLAW_RFIC_QUALIFICATION_ROOT'):
        assert env.get(variable) == os.environ.get(variable)
    own = service.root / 'native-worker.yaml'
    executable = str((tmp_path / 'ngspice.exe').resolve())
    yaml_io.write_yaml(own, dict(schema=t1.CONFIG_SCHEMA, ngspice_executable=executable))
    env = service._worker_environment()
    assert env['METACLAW_RFIC_NGSPICE'] == executable
    assert env.get('METACLAW_RFIC_DEPENDENCIES') == os.environ.get('METACLAW_RFIC_DEPENDENCIES')
    for bad in (dict(schema=t1.CONFIG_SCHEMA, ngspice_executable='relative/ngspice'),
                dict(schema=t1.CONFIG_SCHEMA, run_plan=str(tmp_path)), dict(schema='metaclaw.other/1')):
        yaml_io.write_yaml(own, bad, overwrite=True)
        with pytest.raises(ValueError):
            service._worker_environment()
    own.unlink()
    yaml_io.write_yaml(shared, dict(schema='metaclaw.rfic-native-worker/1', PYTHONPATH='untrusted'), overwrite=True)
    with pytest.raises(ValueError):
        service._worker_environment()


def test_symbolic_link_records_are_rejected(service):
    pair = ready_pair(service)
    job = submit(service, pair)
    assert settle(service, job['run_id'])['status'] == 'completed'
    path = service.root / job['run_id'] / 'result.yaml'
    moved = service.root / 'outside-result.yaml'
    shutil.move(path, moved)
    try:
        path.symlink_to(moved)
    except OSError:
        pytest.skip('This Windows account cannot create symbolic links')
    assert service.status(job['run_id'], OWNER)['status'] == 'unverifiable'
    with pytest.raises(RuntimeError):
        service.result(job['run_id'], OWNER)


def test_routes_are_closed_owner_scoped_yaml_contracts(tmp_path, monkeypatch):
    app = Flask(__name__)
    principal = {'id': OWNER}
    register_rfic_routes(app, runtime_dir=tmp_path, principal_getter=lambda: principal['id'])
    service = app.extensions.get('metaclaw_rfic_circuit_t1_service')
    assert service is None, 'The circuit T1 service must be created lazily'
    monkeypatch.setattr(RficCircuitT1Service, 'readiness', lambda self: dict(schema=t1.READINESS_SCHEMA, ready=False, blockers=['Fake missing ngspice']))
    client = app.test_client()
    yaml_headers = {'Accept': 'application/yaml'}
    post_headers = {'Accept': 'application/yaml', 'Content-Type': 'application/yaml'}
    response = client.get('/api/rfic/circuit-t1/readiness', headers=yaml_headers)
    assert response.status_code == 200 and yaml_io.loads(response.data)['ready'] is False
    assert isinstance(app.extensions['metaclaw_rfic_circuit_t1_service'], RficCircuitT1Service)
    assert client.get('/api/rfic/circuit-t1/readiness?refresh=1', headers=yaml_headers).status_code == 400
    assert yaml_io.loads(client.get('/api/rfic/circuit-t1/campaigns', headers=yaml_headers).data) == {'pairs': []}
    assert client.get('/api/rfic/circuit-t1/campaigns/t1pair_20260101t000000000_abcdef', headers=yaml_headers).status_code == 404
    assert client.get('/api/rfic/circuit-t1/campaigns/..%2Fcatalog', headers=yaml_headers).status_code == 404
    assert client.get('/api/rfic/circuit-t1/jobs/001122334455', headers=yaml_headers).status_code == 404
    assert client.get('/api/rfic/circuit-t1/comparisons/t1pair_20260101t000000000_abcdef', headers=yaml_headers).status_code == 404
    response = client.post('/api/rfic/circuit-t1/campaigns', data='schema: metahz.rfic-circuit-t1-create/1\nmodel: gemma4:e4b\nextra: 1\n', headers=post_headers)
    assert response.status_code == 400
    response = client.post('/api/rfic/circuit-t1/jobs', data='schema: metahz.rfic-circuit-t1-submit/1\n', headers=post_headers)
    assert response.status_code == 400
    response = client.post('/api/rfic/circuit-t1/jobs', data='{"schema": "x"}', headers={'Accept': 'application/yaml', 'Content-Type': 'application/json'})
    assert response.status_code == 415
    live = app.extensions['metaclaw_rfic_circuit_t1_service']
    record = dict(schema=t1.CATALOG_SCHEMA, pair_id='t1pair_20260101t000000000_abcdef', owner_id=OWNER,
                  created_at='2026-01-01T00:00:00.000+00:00', updated_at='2026-01-01T00:00:00.000+00:00', state='ready',
                  model='gemma4:e4b', arms={'control': 't1ctl_20260101t000000000_abcdef', 'ado': 't1ado_20260101t000000000_abcdef'},
                  campaigns={'control': {'id': 't1ctl_20260101t000000000_abcdef'}, 'ado': {'id': 't1ado_20260101t000000000_abcdef'}},
                  init_run_id='00000000000a', comparison_run_id=None, error=None)
    live._save_pair(record)
    live._pair_directory(record['pair_id']).mkdir()
    response = client.get(f"/api/rfic/circuit-t1/campaigns/{record['pair_id']}", headers=yaml_headers)
    assert response.status_code == 200 and yaml_io.loads(response.data)['state'] == 'ready'
    assert 'owner_id' not in yaml_io.loads(response.data)
    response = client.get(f"/api/rfic/circuit-t1/comparisons/{record['pair_id']}", headers=yaml_headers)
    assert response.status_code == 409 and 'No completed comparison' in yaml_io.loads(response.data)['error']
    principal['id'] = FOREIGN
    assert client.get(f"/api/rfic/circuit-t1/campaigns/{record['pair_id']}", headers=yaml_headers).status_code == 404
    assert yaml_io.loads(client.get('/api/rfic/circuit-t1/campaigns', headers=yaml_headers).data) == {'pairs': []}
    response = client.post('/api/rfic/circuit-t1/jobs', data=f"schema: metahz.rfic-circuit-t1-submit/1\npair_id: {record['pair_id']}\noperation: compare\n", headers=post_headers)
    assert response.status_code == 404
    response = client.post('/api/rfic/circuit-t1/jobs/001122334455/cancel', data='unexpected: true\n', headers=post_headers)
    assert response.status_code == 400


def test_stopped_stage_without_report_is_paused_only_for_pilot_and_verification(service):
    pair = ready_pair(service)
    service.behavior = 'paused_no_report'
    stage = submit(service, pair, operation='smoke')
    assert settle(service, stage['run_id'])['status'] == 'paused'
    assert service.result(stage['run_id'], OWNER)['report'] is None
    arm = submit(service, pair, arm='ado')
    assert settle(service, arm['run_id'])['status'] == 'failed'



def test_later_partial_comparison_never_replaces_the_completed_one(service):
    pair = ready_pair(service)
    first = submit(service, pair, operation='compare')
    assert settle(service, first['run_id'])['status'] == 'completed'
    service.behavior = 'partial'
    second = submit(service, pair, operation='compare')
    assert settle(service, second['run_id'])['status'] == 'partial'
    study = service.pair(pair['pair_id'], OWNER)
    assert study['comparison_run_id'] == first['run_id'] and study['latest_comparison_run_id'] == second['run_id']
    comparison = service.comparison(pair['pair_id'], OWNER)
    assert comparison['run_id'] == first['run_id'] and comparison['outcome'] == 'completed'
    assert service.result(second['run_id'], OWNER)['outcome'] == 'partial'
    service.behavior = 'blocked'
    third = submit(service, pair, operation='compare')
    status = settle(service, third['run_id'])
    assert status['status'] == 'blocked' and 'never relaunches' in status['error']
    study = service.pair(pair['pair_id'], OWNER)
    assert study['comparison_run_id'] == first['run_id'] and study['latest_comparison_run_id'] == second['run_id']


def test_completed_comparison_freezes_searches_but_not_inspection(service):
    pair = ready_pair(service)
    before = submit(service, pair, arm='control')
    assert settle(service, before['run_id'])['status'] == 'completed'
    compare = submit(service, pair, operation='compare')
    assert settle(service, compare['run_id'])['status'] == 'completed'
    assert service.pair(pair['pair_id'], OWNER)['searches_frozen'] is True
    launched = len(invocations(service))
    for operation, extra in (('run', {'arm': 'ado'}), ('run', {'arm': 'control'}),
                             ('reconcile', {'arm': 'ado', 'reason': 'Try to continue after the comparison.'})):
        with pytest.raises(RuntimeError, match='searches are frozen'):
            service.submit(dict(schema=t1.SUBMIT_SCHEMA, pair_id=pair['pair_id'], operation=operation, **extra), OWNER)
    assert len(invocations(service)) == launched
    status = submit(service, pair, operation='status', arm='ado')
    assert settle(service, status['run_id'])['status'] == 'completed'
    assert service.comparison(pair['pair_id'], OWNER)['run_id'] == compare['run_id']


@pytest.mark.parametrize('behavior,operation,arm', [
    ('inflated_limits', 'run', 'ado'),
    ('inflated_limits', 'smoke', None),
    ('inflated_limits', 'compare', None),
    ('control_model_requests', 'run', 'control'),
    ('nested_control_model', 'compare', None),
    ('report_usage_differs', 'run', 'ado'),
    ('budget_differs', 'run', 'ado'),
    ('budget_differs', 'status', 'control'),
    ('smoke_extra_trials', 'smoke', None),
])
def test_worker_declared_limits_are_never_trusted(service, behavior, operation, arm):
    pair = ready_pair(service)
    service.behavior = behavior
    job = submit(service, pair, operation=operation, arm=arm) if arm else submit(service, pair, operation=operation)
    status = settle(service, job['run_id'])
    assert status['status'] == 'failed' and ('limit' in status['error'] or 'allowance' in status['error'] or 'budget' in status['error']
                                             or 'model rounds' in status['error'])
    assert service.pair(pair['pair_id'], OWNER)['latest_comparison_run_id'] is None


def test_initialization_records_no_usage(service):
    service.behavior = 'init_usage'
    created = service.create_pair(dict(schema=t1.CREATE_SCHEMA, model='gemma4:e4b'), OWNER)
    status = settle(service, created['job']['run_id'])
    assert status['status'] == 'failed' and 'charges no native or model attempt' in status['error']
    assert service.pair(created['pair']['pair_id'], OWNER)['state'] == 'init_failed'


def test_progress_with_wrong_limits_is_not_shown(service):
    pair = ready_pair(service)
    service.behavior = 'progress_bad_limit'
    job = submit(service, pair, arm='control')
    wait_for(service.root / job['run_id'] / 'progress.yaml')
    running = service.status(job['run_id'], OWNER)
    assert running['status'] == 'running' and running['usage'] is None and running['phase'] == 'worker_started'
    service.cancel(job['run_id'], OWNER)
    assert settle(service, job['run_id'])['status'] == 'paused'
