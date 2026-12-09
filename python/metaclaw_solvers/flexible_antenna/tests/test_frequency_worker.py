"""Durable point publication/reuse using explicit control-only solver seams."""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io, flexible_antenna_sweep as c
from metaclaw_core.tests.test_flexible_antenna_sweep import request, sample
from metaclaw_solvers.flexible_antenna import frequency_worker as worker


@pytest.fixture
def directory(tmp_path, monkeypatch):
    path = tmp_path / ('a'*12)
    path.mkdir()
    yaml_io.write_yaml(path / 'request.yaml', {'run_id': path.name, 'operation': 'sweep', **request()})
    monkeypatch.setattr(worker, 'validate_reusable_sample', lambda _, value: value)
    return path


def fake_solver(request, *, emit, cancel, completed_samples):
    samples = deepcopy(list(completed_samples))
    emit({'type': 'started'})
    for index in range(len(samples), len(request.frequencies_hz)):
        if cancel():
            emit({'type': 'cancelled'})
            return {'samples': samples}
        emit({'type': 'sample_started', 'point_index': index, 'frequency_hz': request.frequencies_hz[index]})
        emit({'type': 'solver_progress', 'point_index': index, 'frequency_hz': request.frequencies_hz[index],
              'progress': {'phase': 'assembly', 'elapsed_s': .1}})
        value = sample(index)
        samples.append(value)
        emit({'type': 'sample_completed', 'sample': value})
    emit({'type': 'completed'})
    return {'samples': samples}


def test_atomic_point_precedes_manifest_and_full_prefix_reuse(directory, monkeypatch):
    monkeypatch.setattr(worker, 'run_frequency_sweep', fake_solver)
    original_write = worker.write
    seen = []
    def inspect(path, value, **kwargs):
        if path.name == 'sequence.yaml' and value['samples']:
            assert all((directory / f'point-{i:02}.yaml').is_file() for i in range(len(value['samples'])))
        seen.append(path.name)
        return original_write(path, value, **kwargs)
    monkeypatch.setattr(worker, 'write', inspect)
    result = worker.run(directory)
    assert result['phase'] == 'complete' and len(result['samples']) == 3
    originals = [(directory / f'point-{i:02}.yaml').read_bytes() for i in range(3)]
    assert worker.run(directory)['samples'] == result['samples']
    assert originals == [(directory / f'point-{i:02}.yaml').read_bytes() for i in range(3)]


def test_cancellation_retains_one_complete_point(directory, monkeypatch):
    def cancellation_solver(request, **kwargs):
        actual_emit = kwargs['emit']
        def emit(event):
            actual_emit(event)
            if event['type'] == 'sample_completed': (directory / 'cancel.requested').touch()
        return fake_solver(request, **{**kwargs, 'emit': emit})
    monkeypatch.setattr(worker, 'run_frequency_sweep', cancellation_solver)
    result = worker.run(directory)
    assert result['phase'] == 'cancelled' and len(result['samples']) == 1
    assert (directory / 'point-00.yaml').exists() and not (directory / 'point-01.yaml').exists()


def test_failed_solver_keeps_completed_point_and_explicit_error(directory, monkeypatch):
    def failure(request, *, emit, cancel, completed_samples):
        emit({'type': 'started'})
        emit({'type': 'sample_started', 'point_index': 0, 'frequency_hz': 2e9})
        emit({'type': 'sample_completed', 'sample': sample()})
        raise RuntimeError('intentional control seam failure')
    monkeypatch.setattr(worker, 'run_frequency_sweep', failure)
    with pytest.raises(RuntimeError): worker.run(directory)
    saved = yaml_io.read_yaml(directory / 'sequence.yaml')
    assert saved['phase'] == 'error' and len(saved['samples']) == 1


def test_changed_solver_policy_refuses_resume_before_any_solve(directory, monkeypatch):
    point = {'schema': c.POINT_SCHEMA, 'run_id': directory.name, 'request': request(),
             'numerical_source_run_id': directory.name, 'sample': sample()}
    yaml_io.write_yaml(directory / 'point-00.yaml', point)
    monkeypatch.setattr(worker, 'validate_reusable_sample', lambda *_: (_ for _ in ()).throw(ValueError('policy changed')))
    monkeypatch.setattr(worker, 'run_frequency_sweep', lambda *_a, **_k: pytest.fail('must not solve'))
    with pytest.raises(ValueError, match='policy changed'): worker.run(directory)
