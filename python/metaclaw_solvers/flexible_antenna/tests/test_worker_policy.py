"""Numerical-policy dispatch and resume boundaries, without fabricated EM claims.

Payloads are explicit control-plane seams; native frame admission and numerical
qualification have separate tests and retained solver evidence.
"""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import default_project
from metaclaw_solvers.flexible_antenna import surface_policy, worker


def policy_diagnostics():
    result = surface_policy.surface_diagnostic_policy()
    result['numerical_policy_id'] = surface_policy.SURFACE_NUMERICAL_POLICY_ID
    return result


def test_worker_scratch_scope_overrides_inherited_root_and_restores_environment(tmp_path, monkeypatch):
    import os
    request = {'run_id':'a'*12, 'project':default_project('printed'), 'operation':'flat'}
    yaml_io.write_yaml(tmp_path/'request.yaml', request)
    monkeypatch.setenv('METACLAW_SURFACE_SPOOL_ROOT', 'foreign-root')
    monkeypatch.setenv('METACLAW_SURFACE_SPOOL_JOB_ID', 'other-job')
    monkeypatch.setenv('METACLAW_SURFACE_SPOOL_OWNER_TOKEN', 'b'*32)
    observed = []
    def capture(_):
        observed.append(dict(os.environ))
        raise InterruptedError('explicit no-solve seam')
    monkeypatch.setattr(worker, '_run', capture)
    with pytest.raises(InterruptedError): worker.run(tmp_path)
    assert observed[0]['METACLAW_SURFACE_SPOOL_ROOT'] == str(tmp_path/'operator-spool')
    assert observed[0]['METACLAW_SURFACE_SPOOL_JOB_ID'] == 'a'*12
    assert observed[0]['METACLAW_SURFACE_SPOOL_OWNER_TOKEN'] != 'b'*32
    assert os.environ['METACLAW_SURFACE_SPOOL_ROOT'] == 'foreign-root'
    assert os.environ['METACLAW_SURFACE_SPOOL_JOB_ID'] == 'other-job'


def test_worker_preserves_matching_service_owner_token(tmp_path, monkeypatch):
    import os
    yaml_io.write_yaml(tmp_path/'request.yaml', {'run_id':'a'*12, 'project':default_project('printed'), 'operation':'flat'})
    monkeypatch.setenv('METACLAW_SURFACE_SPOOL_JOB_ID', 'a'*12)
    monkeypatch.setenv('METACLAW_SURFACE_SPOOL_OWNER_TOKEN', 'b'*32)
    monkeypatch.setattr(worker, '_run', lambda _: os.environ['METACLAW_SURFACE_SPOOL_OWNER_TOKEN'])
    assert worker.run(tmp_path) == 'b'*32


def state_frame(index=15):
    return {'run_id': 'a'*12, 'project': default_project('printed'), 'state_index': index,
            'status': 'computed', 'diagnostics': policy_diagnostics(),
            'field_scale_v_per_m': 3., 'field_scale_a_per_m': .1}


@pytest.mark.parametrize('frame', [None, [], {'diagnostics':[]}, {'diagnostics':None}, {'diagnostics':True}])
def test_surface_policy_malformed_metadata_fails_closed(frame):
    assert surface_policy.compatible_surface_frame(frame) is False


def test_surface_policy_rejects_boolean_instead_of_numerical_setting():
    frame = state_frame()
    frame['diagnostics']['assembly_workers'] = True
    assert surface_policy.compatible_surface_frame(frame) is False


@pytest.mark.parametrize('changed', [None, 'historical-id', 'quadrature', 'mesh', 'operator_kernel_revision', 'field_kernel_revision'])
def test_worker_rejects_retained_incompatible_surface_policy_before_publishing(tmp_path, monkeypatch, changed):
    frame = state_frame()
    if changed is None:
        frame['diagnostics'].pop('numerical_policy_id')
    elif changed == 'historical-id':
        frame['diagnostics']['numerical_policy_id'] = 'prior_policy'
    elif changed == 'quadrature':
        frame['diagnostics']['quadrature_order'] += 2
    elif changed in ('operator_kernel_revision', 'field_kernel_revision'):
        frame['diagnostics'][changed] = 'historical_kernel'
    else:
        frame['diagnostics']['mesh_policy'] = 'other_mesh'
    yaml_io.write_yaml(tmp_path/'request.yaml', {'run_id': frame['run_id'], 'project': frame['project'], 'operation': 'flat'})
    yaml_io.write_yaml(tmp_path/'frame-15.yaml', frame)
    monkeypatch.setattr(worker, 'validate_frame', lambda value, *_: value)
    monkeypatch.setattr(worker, 'solve_frame', lambda *_: pytest.fail('Incompatible resume must not launch a replacement calculation'))
    with pytest.raises(ValueError, match='incompatible numerical policy'):
        worker.run(tmp_path)
    assert not (tmp_path/'sequence.yaml').exists()
    assert yaml_io.read_yaml(tmp_path/'frame-15.yaml') == frame


def test_worker_reuses_current_policy_without_promoting_qualification(tmp_path, monkeypatch):
    frame = state_frame()
    yaml_io.write_yaml(tmp_path/'request.yaml', {'run_id': frame['run_id'], 'project': frame['project'], 'operation': 'flat'})
    yaml_io.write_yaml(tmp_path/'frame-15.yaml', frame)
    monkeypatch.setattr(worker, 'validate_frame', lambda value, *_: value)
    monkeypatch.setattr(worker, 'solve_frame', lambda *_: pytest.fail('Compatible completed state must be reused'))
    worker.run(tmp_path)
    sequence = yaml_io.read_yaml(tmp_path/'sequence.yaml')
    assert sequence['completed_states'] == [15] and sequence['phase'] == 'complete'
    assert not sequence['qualified']


def test_worker_does_not_write_a_new_frame_with_incompatible_policy(tmp_path, monkeypatch):
    frame = state_frame()
    frame['diagnostics']['numerical_policy_id'] = 'prior_policy'
    yaml_io.write_yaml(tmp_path/'request.yaml', {'run_id': frame['run_id'], 'project': frame['project'], 'operation': 'flat'})
    monkeypatch.setattr(worker, 'solve_frame', lambda *_: deepcopy(frame))
    with pytest.raises(ValueError, match='differs from the current numerical policy'):
        worker.run(tmp_path)
    assert not (tmp_path/'frame-15.yaml').exists()
    assert yaml_io.read_yaml(tmp_path/'sequence.yaml')['completed_states'] == []


def test_surface_dispatch_passes_versioned_policy_to_actual_solver_entrypoint(monkeypatch):
    from metaclaw_solvers.flexible_antenna import surface
    class DispatchCaptured(Exception):
        pass
    def capture(curvature, points, **kwargs):
        assert curvature == 0 and points.shape[0] >= 129**2
        assert callable(kwargs.pop('cancel'))
        assert kwargs.pop('progress') is None
        assert kwargs == surface_policy.surface_default_kwargs()
        raise DispatchCaptured
    monkeypatch.setattr(surface, 'solve_surface', capture)
    with pytest.raises(DispatchCaptured):
        worker.solve_frame(default_project('printed'), 15, 'a'*12, lambda: False)
