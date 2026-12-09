"""New sweep routes retain existing service owner, lease and cancellation."""
from copy import deepcopy
import os
import time

import pytest

from metaclaw_core import yaml_io, flexible_antenna_sweep as c
from metaclaw_core.flexible_antenna_contract import default_project
from metaclaw_core.tests.test_flexible_antenna_sweep import request, sample
from simulation.flexible_antenna_service import FlexibleAntennaService, allowed_path


@pytest.fixture
def service(tmp_path, monkeypatch):
    value = FlexibleAntennaService(tmp_path)
    def inert(run_id, owner, lease):
        value.active.add(run_id)
        value._leases[run_id] = lease
    monkeypatch.setattr(value, 'launch', inert)
    yield value
    release(value)


def release(service):
    for lease in service._leases.values(): lease.close()
    service._leases.clear()
    service.active.clear()


def persist_point(service, run_id, index=0):
    point = {'schema': c.POINT_SCHEMA, 'run_id': run_id, 'request': request(), 'numerical_source_run_id': run_id, 'sample': sample(index)}
    yaml_io.write_yaml(service.artifact(run_id, f'point-{index:02}.yaml'), point)
    return point


def test_paths_cannot_access_frames_through_sweeps():
    assert allowed_path(['sweeps'], 'POST')
    assert allowed_path(['sweeps', 'a'*12, 'resume'], 'POST')
    assert not allowed_path(['sweeps', 'a'*12, 'frames', '15'], 'GET')
    assert not allowed_path(['sweeps', '../unsafe'], 'GET')


def test_owner_route_kind_and_shared_admission(service):
    job = service.dispatch(['sweeps'], 'POST', request(), 'a')
    run_id = job['run_id']
    assert job['samples'] == [] and not job['qualified'] and job['worker_active']
    with pytest.raises(KeyError): service.dispatch(['sweeps', run_id], 'GET', owner='b')
    with pytest.raises(KeyError): service.dispatch(['jobs', run_id], 'GET', owner='a')
    with pytest.raises(ValueError): service.submit({'project': default_project('wire'), 'operation': 'flat'}, 'a')
    assert service.dispatch(['jobs'], 'GET', owner='a')['jobs'] == []
    assert len(service.dispatch(['sweeps'], 'GET', owner='a')['sweeps']) == 1


def test_cancel_remains_active_until_owner_drains_and_resume_preserves_old_bytes(service):
    job = service.submit_sweep(request(), 'a')
    run_id = job['run_id']
    original = persist_point(service, run_id)
    path = service.artifact(run_id, 'point-00.yaml')
    original_bytes = path.read_bytes()
    cancelled = service.dispatch(['sweeps', run_id, 'cancel'], 'POST', {}, 'a')
    assert cancelled['status'] == 'cancelled' and cancelled['worker_active']
    with pytest.raises(ValueError): service.resume(run_id, {}, 'a')
    release(service)
    with pytest.raises(ValueError): service.resume(run_id, request(), 'a')
    resumed = service.resume(run_id, {}, 'a')
    assert resumed['run_id'] != run_id and resumed['resumed_from_run_id'] == run_id
    service.store.claim(resumed['run_id'], service.worker_id, os.getpid())
    assert service._reattach(resumed['run_id'], 'a')
    retained = yaml_io.read_yaml(service.artifact(resumed['run_id'], 'point-00.yaml'))
    assert retained['sample'] == original['sample'] and retained['numerical_source_run_id'] == run_id
    assert path.read_bytes() == original_bytes
    assert service.owned(run_id, 'a').job['status'] == 'cancelled'


def test_resume_refuses_point_holes(service):
    job = service.submit_sweep(request(), 'a')
    persist_point(service, job['run_id'], 1)
    service.dispatch(['sweeps', job['run_id'], 'cancel'], 'POST', {}, 'a')
    release(service)
    resumed = service.resume(job['run_id'], {}, 'a')
    service.store.claim(resumed['run_id'], service.worker_id, os.getpid())
    with pytest.raises(ValueError, match='prefix'): service._reattach(resumed['run_id'], 'a')


def test_restart_keeps_terminal_sweep_and_completed_point(service):
    job = service.submit_sweep(request(), 'a')
    point = persist_point(service, job['run_id'])
    service.dispatch(['sweeps', job['run_id'], 'cancel'], 'POST', {}, 'a')
    release(service)
    reopened = FlexibleAntennaService(service.root)
    assert reopened.owned(job['run_id'], 'a').job['status'] == 'cancelled'
    assert yaml_io.read_yaml(reopened.artifact(job['run_id'], 'point-00.yaml')) == point


def test_malformed_live_status_cannot_show_another_bend(service):
    job = service.submit_sweep(request(), 'a')
    seq = c.initial_sequence(request(), job['run_id'])
    seq['state_index'] = 16
    yaml_io.write_yaml(service.artifact(job['run_id'], 'sequence.yaml'), seq)
    with pytest.raises(ValueError): service.dispatch(['sweeps', job['run_id']], 'GET', owner='a')


@pytest.mark.skipif(os.name != 'nt', reason='Active owned worker delivery is Windows')
def test_actual_owned_wire_sweep_is_port_only_and_reopens(tmp_path):
    service = FlexibleAntennaService(tmp_path)
    value = {**request(), 'frequencies_hz': [2e9, 3e9]}
    job = service.submit_sweep(value, 'native-owner')
    deadline = time.monotonic()+120
    try:
        while service.shutdown_activity() and time.monotonic() < deadline:
            time.sleep(.05)
        assert not service.shutdown_activity(), 'actual owned sweep failed to drain'
        result = service.dispatch(['sweeps', job['run_id']], 'GET', owner='native-owner')
        assert result['status'] == 'success', result.get('error')
        assert len(result['samples']) == 2 and result['summary']['complete']
        assert all(p['converged'] and p['status'] == 'computed_unqualified' for p in result['samples'])
        assert all(p['diagnostics']['fields_computed'] is False for p in result['samples'])
        assert not list((service.root / job['run_id']).glob('frame-*.yaml'))
        reopened = FlexibleAntennaService(tmp_path)
        assert reopened.dispatch(['sweeps', job['run_id']], 'GET', owner='native-owner')['samples'] == result['samples']
    finally:
        if service.shutdown_activity():
            service.dispatch(['sweeps', job['run_id'], 'cancel'], 'POST', {}, 'native-owner')
            stop = time.monotonic()+15
            while service.shutdown_activity() and time.monotonic() < stop: time.sleep(.05)
