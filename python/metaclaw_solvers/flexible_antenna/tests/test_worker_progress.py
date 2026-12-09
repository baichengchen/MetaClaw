"""Actual solver callbacks remain bounded stage counts through atomic publishing."""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import default_project, validate_solver_progress
from metaclaw_solvers.flexible_antenna import worker


@pytest.mark.parametrize('phase', ['assembly', 'true_residual'])
def test_progress_throttles_repeated_stage_but_keeps_region_and_completion(tmp_path, phase):
    clock = [0.]
    sequence, writes = {}, []
    def publish(phase, index):
        sequence.update(phase=phase, current_state=index)
        yaml_io.write_yaml(tmp_path/'sequence.yaml', sequence, overwrite=True)
        writes.append(yaml_io.read_yaml(tmp_path/'sequence.yaml')['solver_progress'])
    send = worker.progress_publisher(sequence, 15, publish, clock=lambda: clock[0])
    send({'phase':'geometry', 'elapsed_s':0.})
    base = {'phase':phase, 'region':'exterior', 'total_test_triangles':100}
    send(dict(base, completed_test_triangles=0, elapsed_s=1.))
    for elapsed, count in [(2.,10), (3.,20), (6.,30), (7.,100)]:
        clock[0] = elapsed
        send(dict(base, elapsed_s=elapsed, completed_test_triangles=count))
    send(dict(base, region='interior', elapsed_s=8., completed_test_triangles=0))
    assert [event.get('completed_test_triangles') for event in writes] == [None,0,30,100,0]
    assert all(event['state_index'] == 15 for event in writes)
    assert writes[-1]['region'] == 'interior'
    with pytest.raises(ValueError, match='backwards'):
        send(dict(base, elapsed_s=2., completed_test_triangles=50))


@pytest.mark.parametrize('change', [dict(state_index=14), dict(state_index=True), dict(elapsed_s=float('nan')),
    dict(completed_test_triangles=101), dict(total_test_triangles=0), dict(region='vacuum'),
    dict(completed_test_triangles=1.5), dict(total_test_triangles=None), dict(percent=99), dict(phase='assembly_done'),
    dict(region_elapsed_s=float('inf')), dict(region_elapsed_s=-1.), dict(completed_row_groups=1, total_row_groups=2)])
@pytest.mark.parametrize('phase', ['assembly', 'true_residual'])
def test_progress_rejects_ambiguous_or_malformed_counts(change, phase):
    event = dict(state_index=15, phase=phase, elapsed_s=3., region='exterior',
                 completed_test_triangles=50, total_test_triangles=100)
    event.update(change)
    with pytest.raises(ValueError):
        validate_solver_progress(event, 15)


def test_phase_only_true_residual_is_preserved_at_stage_transition():
    sequence, writes = {}, []
    send = worker.progress_publisher(sequence, 15,
        lambda *_: writes.append(deepcopy(sequence['solver_progress'])), clock=lambda: 0.)
    send({'phase':'linear_solve', 'elapsed_s':10.})
    send({'phase':'true_residual', 'elapsed_s':11.})
    assert [value['phase'] for value in writes] == ['linear_solve', 'true_residual']
    assert writes[-1] == {'phase':'true_residual', 'state_index':15, 'elapsed_s':11.}


def test_preconditioner_transition_replaces_completed_assembly_without_fake_counts():
    sequence,writes={},[]
    send=worker.progress_publisher(sequence,15,
        lambda *_:writes.append(deepcopy(sequence['solver_progress'])),clock=lambda:0.)
    send({'phase':'compressed_assembly','elapsed_s':10.,'completed_row_groups':144,'total_row_groups':144})
    send({'phase':'preconditioner','elapsed_s':11.,'unknowns':13754})
    assert writes[-1]=={'phase':'preconditioner','elapsed_s':11.,'unknowns':13754,'state_index':15}
    with pytest.raises(ValueError):
        validate_solver_progress({'phase':'preconditioner','elapsed_s':11.,'state_index':15},15)


@pytest.mark.parametrize('detail', [dict(unknowns=True),dict(unknowns=-1),dict(unknowns=0),dict(region='exterior'),
    dict(completed_row_groups=1,total_row_groups=2),dict(completed_test_triangles=1,total_test_triangles=2),
    dict(completed_iterations=0,maximum_iterations=600),dict(preconditioned_relative_residual=1.)])
def test_preconditioner_rejects_other_stages_counts_and_malformed_unknowns(detail):
    with pytest.raises(ValueError):
        validate_solver_progress({'phase':'preconditioner','state_index':15,'elapsed_s':11.,**detail},15)


def test_preconditioned_gmres_progress_keeps_final_true_residual_distinct():
    sequence, writes = {}, []
    send = worker.progress_publisher(sequence,15,
        lambda *_: writes.append(deepcopy(sequence['solver_progress'])),clock=lambda:0.)
    base = {'phase':'linear_solve','elapsed_s':1.,'completed_iterations':0,'maximum_iterations':24000,
            'preconditioned_relative_residual':1.}
    send(base)
    send(dict(base,elapsed_s=2.,completed_iterations=24000,preconditioned_relative_residual=1e-8))
    send({'phase':'true_residual','elapsed_s':3.})
    assert [row['phase'] for row in writes] == ['linear_solve','linear_solve','true_residual']
    assert writes[1]['completed_iterations'] == 24000
    assert 'true_scaled_relative_residual' not in writes[1]
    assert validate_solver_progress({'state_index':15,'phase':'linear_solve','elapsed_s':1.,
        'preconditioned_relative_residual':0.},15)['preconditioned_relative_residual'] == 0.


@pytest.mark.parametrize('change', [dict(completed_iterations=True),dict(maximum_iterations=True),
    dict(completed_iterations=24001),dict(maximum_iterations=0),dict(maximum_iterations=100001),
    dict(completed_iterations=-1),dict(completed_iterations=None),dict(maximum_iterations=None),
    dict(preconditioned_relative_residual=float('nan')),dict(preconditioned_relative_residual=-1.),
    dict(phase='true_residual'),dict(phase='assembly')])
def test_gmres_counts_and_preconditioned_norm_cannot_masquerade_as_true_residual(change):
    progress = {'state_index':15,'phase':'linear_solve','elapsed_s':1.,'completed_iterations':0,
                'maximum_iterations':24000,'preconditioned_relative_residual':1.}
    progress.update(change)
    with pytest.raises(ValueError): validate_solver_progress(progress,15)


@pytest.mark.parametrize('phase', ['assembly', 'true_residual'])
def test_worker_forwards_callback_and_clears_progress_after_frame_save(tmp_path, monkeypatch, phase):
    from metaclaw_solvers.flexible_antenna import surface_policy
    diag = surface_policy.surface_diagnostic_policy()
    diag['numerical_policy_id'] = surface_policy.SURFACE_NUMERICAL_POLICY_ID
    frame = {'run_id':'a'*12, 'project':default_project('printed'), 'state_index':15,
             'status':'computed', 'diagnostics':diag, 'field_scale_v_per_m':3., 'field_scale_a_per_m':.1}
    yaml_io.write_yaml(tmp_path/'request.yaml', {'run_id':frame['run_id'], 'project':frame['project'], 'operation':'flat'})
    observed = []
    def solve(project, index, run_id, cancelled, progress):
        progress({'phase':phase, 'elapsed_s':3., 'region':'exterior',
                  'completed_test_triangles':2, 'total_test_triangles':10})
        observed.append(yaml_io.read_yaml(tmp_path/'sequence.yaml'))
        return deepcopy(frame)
    monkeypatch.setattr(worker, 'solve_frame', solve)
    worker.run(tmp_path)
    assert observed[0]['solver_progress']['completed_test_triangles'] == 2
    assert observed[0]['solver_progress']['phase'] == phase
    final = yaml_io.read_yaml(tmp_path/'sequence.yaml')
    assert final['phase'] == 'complete' and 'solver_progress' not in final


def test_surface_dispatch_preserves_real_callback_identity(monkeypatch):
    from metaclaw_solvers.flexible_antenna import surface
    events = []
    class Captured(Exception):
        pass
    def solve(q, points, **kwargs):
        assert kwargs['progress'] == events.append
        kwargs['progress']({'phase':'geometry', 'elapsed_s':0.})
        raise Captured
    monkeypatch.setattr(surface, 'solve_surface', solve)
    with pytest.raises(Captured):
        worker.solve_frame(default_project('printed'), 15, 'a'*12, lambda:False, events.append)
    assert events == [{'phase':'geometry', 'elapsed_s':0.}]
