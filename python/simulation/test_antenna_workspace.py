"""Focused shared lifecycle tests; fake adapters never establish native support."""
from copy import deepcopy
import threading
import time

import pytest

from metaclaw_core.tests.test_antenna_scene import scene_fixture, rf_fixture
from simulation.antenna_workspace import AntennaWorkspace, RemoteAdapter, TERMINAL, allowed_path


class Adapter:
    def __init__(self, solver='pngf', mismatch=False):
        self.solver, self.calls, self.mismatch = solver, [], mismatch

    def capabilities(self, scene, settings):
        return {'solver': self.solver, 'ready': True, 'requirements': [], 'resource': {}, 'limits': {}}

    def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
        self.calls.append(deepcopy(candidate))
        result = rf_fixture(scene, candidate, self.solver, reflection=.5 if len(self.calls) == 1 else .2)
        if self.mismatch:
            result['scene']['revision'] += 1
        return result

    def prepare(self, scene, settings, output_dir, emit, cancellation):
        return {'prepared': True, 'scene_id': scene['id']}


def body(solver='pngf', algorithm='ga'):
    return {'scene': scene_fixture(), 'solver': solver, 'algorithm': algorithm, 'seed': 42,
            'max_evaluations': 2, 'max_seconds': 30, 'settings': {}, 'model': 'test-model'}


def finish(owner, job):
    owner.threads[job['id']].join(5)
    assert not owner.threads[job['id']].is_alive()
    row = owner.get(job['id'])
    assert row['status'] in TERMINAL
    return row


@pytest.mark.parametrize('solver', ['pngf', 'witwin_maxwell', 'harp_v1', 'ansys_pyaedt'])
def test_same_ga_pipeline_and_immutable_pairs_for_every_solver(tmp_path, solver):
    adapter = Adapter(solver)
    owner = AntennaWorkspace(tmp_path, adapters={solver: adapter}, default_model=lambda: None)
    row = finish(owner, owner.start(body(solver)))
    assert row['status'] == 'succeeded' and len(adapter.calls) == 2
    assert adapter.calls[0]['conductor_ids'] != adapter.calls[1]['conductor_ids']
    assert row['best_candidate_id'] == 'c000001'
    assert row['candidates'][1]['result']['scene'] == row['scene']
    public = owner.dispatch(['jobs', row['id']], 'GET')
    assert 'scene' not in public['candidates'][0]['result']
    assert public['candidates'][0]['result']['scene_ref'] == {'id': row['scene']['id'], 'revision': 1}
    assert (tmp_path/row['id']/'c000001'/'result.yaml').exists()


def test_ado_uses_actual_model_selection_and_retains_decision_without_ga_fallback(tmp_path):
    calls = []
    def proposer(**kwargs):
        calls.append(kwargs)
        return {'conductor_ids': ['right'], 'reason': 'Test proposed edit'}, {'test_only': True}
    adapter = Adapter()
    owner = AntennaWorkspace(tmp_path, adapters={'pngf': adapter}, proposer=proposer, default_model=lambda: None)
    row = finish(owner, owner.start(body(algorithm='ado')))
    assert row['status'] == 'succeeded' and adapter.calls[1]['conductor_ids'] == ['right']
    assert len(calls) == 1 and calls[0]['incumbent']['result']['evidence']['execution'] == 'completed'
    assert row['decisions'][0]['proposal']['conductor_ids'] == ['right']


def test_invalid_model_proposal_and_stale_native_pair_do_not_become_results(tmp_path):
    adapter = Adapter()
    owner = AntennaWorkspace(tmp_path/'model', adapters={'pngf': adapter},
        proposer=lambda **kwargs: ({'conductor_ids': ['positive'], 'reason': 'Invalid fixed edit'}, {}), default_model=lambda: None)
    row = finish(owner, owner.start(body(algorithm='ado')))
    assert row['status'] == 'failed' and len(adapter.calls) == 1 and len(row['decisions']) == 1
    bad = Adapter(mismatch=True)
    owner = AntennaWorkspace(tmp_path/'native', adapters={'pngf': bad}, default_model=lambda: None)
    row = finish(owner, owner.start(body()))
    assert row['status'] == 'failed' and row['candidates'] == [] and 'binding differs' in row['error']


def test_cancel_is_observed_and_late_native_result_not_published(tmp_path):
    entered = threading.Event()
    class Waiting(Adapter):
        def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
            entered.set()
            assert cancellation.wait(5)
            return super().evaluate(scene, candidate, settings, output_dir, emit, cancellation)
    owner = AntennaWorkspace(tmp_path, adapters={'pngf': Waiting()}, default_model=lambda: None)
    job = owner.start(body())
    assert entered.wait(5)
    with pytest.raises(ValueError, match='active'):
        owner.start(body())
    owner.cancel(job['id'])
    row = finish(owner, job)
    assert row['status'] == 'cancelled' and row['candidates'] == [] and row['incomplete']


def test_restart_retains_interrupted_receipt_without_resuming(tmp_path):
    import json
    ident = 'a'*32
    path = tmp_path/ident/'job.json'
    path.parent.mkdir()
    path.write_text(json.dumps({'id': ident, 'status': 'running', 'created_at': 'test', 'candidates': []}))
    owner = AntennaWorkspace(tmp_path, adapters={}, default_model=lambda: None)
    assert owner.get(ident)['status'] == 'interrupted'
    assert owner.threads == {}


def test_transport_binds_worker_identity_and_cancels_only_owned_job(tmp_path):
    calls = []
    ident = 'b'*32
    def transport(solver, path, request):
        calls.append((solver, path, request))
        if path.endswith('/cancel'):
            return {'id': ident, 'status': 'cancelled'}
        return {'id': ident if request is not None else 'c'*32, 'status': 'running'}
    adapter = RemoteAdapter('pngf', transport, poll_seconds=0)
    with pytest.raises(ValueError, match='identity'):
        adapter.evaluate(scene_fixture(), {'id': 'c0', 'conductor_ids': ['left']}, {'seconds': 5}, tmp_path, lambda value: None, threading.Event())
    assert calls[-1][1] == 'workspace/evaluations/'+ident+'/cancel'


def test_route_vocabulary_is_closed():
    assert allowed_path(['evaluations'], 'POST')
    assert not allowed_path(['evaluations'], 'GET')
    assert allowed_path(['jobs', 'a'*32, 'cancel'], 'POST')
    assert not allowed_path(['jobs', '..', 'cancel'], 'POST')
    assert not allowed_path(['jobs', 'a'*32, 'files'], 'GET')
    assert not allowed_path(['readiness'], 'GET')


@pytest.mark.parametrize('solver', ['harp_v1', 'witwin_maxwell', 'pngf'])
def test_single_evaluation_preserves_exact_candidate_without_proposing(tmp_path, solver):
    adapter = Adapter(solver)
    def no_model(*args, **kwargs):
        raise AssertionError('Single evaluation must not consult a model')
    owner = AntennaWorkspace(tmp_path, adapters={solver: adapter}, proposer=no_model, default_model=no_model)
    request = {'scene': scene_fixture(), 'candidate': {'id': 'selected-design', 'conductor_ids': ['right']},
               'solver': solver, 'settings': {'seconds': 30}}
    job = owner.dispatch(['evaluations'], 'POST', request)
    row = finish(owner, job)
    assert row['status'] == 'succeeded'
    assert row['algorithm'] == 'evaluate' and row['model'] is None
    assert adapter.calls == [request['candidate']]
    assert row['candidates'][0]['candidate'] == request['candidate']
    assert row['decisions'] == []
    assert (tmp_path / row['id'] / 'selected-design' / 'result.yaml').is_file()


def test_http_workspace_retains_independent_drive_and_boundary_faces(tmp_path):
    adapter = Adapter('witwin_maxwell')
    owner = AntennaWorkspace(tmp_path, adapters={'witwin_maxwell': adapter})
    request = {'scene': scene_fixture(), 'candidate': {'id': 'chosen', 'conductor_ids': ['left']},
               'solver': 'witwin_maxwell', 'settings': {'seconds': 30}}
    request['scene']['excitations'] = [{'id': 'I1', 'kind': 'lumped_current', 'port_id': 'P1',
                                        'amplitude_a': .02, 'phase_rad': .25}]
    request['scene']['boundary'] = {'type': 'faces', 'padding_m': .004, 'faces': {
        'x_low': 'pml', 'x_high': 'mur', 'y_low': 'periodic', 'y_high': 'periodic',
        'z_low': 'pmc', 'z_high': 'pml'}}
    row = finish(owner, owner.dispatch(['evaluations'], 'POST', request))
    assert row['status'] == 'succeeded'
    assert row['scene']['excitations'] == request['scene']['excitations']
    assert row['scene']['boundary'] == request['scene']['boundary']
    assert row['candidates'][0]['result']['scene'] == request['scene']


@pytest.mark.parametrize('extra', [{'device': 'cuda:1'}, {'max_evaluations': 9}, {'model': 'anything'}])
def test_single_evaluation_request_is_closed(tmp_path, extra):
    owner = AntennaWorkspace(tmp_path, adapters={'pngf': Adapter()})
    request = {'scene': scene_fixture(), 'candidate': {'id': 'case', 'conductor_ids': ['left']},
               'solver': 'pngf', 'settings': {}, **extra}
    with pytest.raises(ValueError):
        owner.dispatch(['evaluations'], 'POST', request)
    assert owner.threads == {}


def test_shutdown_waits_for_native_owner_and_prevents_new_admission(tmp_path):
    entered, release = threading.Event(), threading.Event()
    class Waiting(Adapter):
        def evaluate(self, *args):
            entered.set()
            assert release.wait(5)
            return super().evaluate(*args)
    owner = AntennaWorkspace(tmp_path, adapters={'pngf': Waiting()})
    request = {'scene': scene_fixture(), 'candidate': {'id': 'one', 'conductor_ids': ['left']},
               'solver': 'pngf', 'settings': {'seconds': 30}}
    job = owner.dispatch(['evaluations'], 'POST', request)
    assert entered.wait(5)
    assert not owner.begin_shutdown_if_idle()
    release.set()
    assert finish(owner, job)['status'] == 'succeeded'
    assert owner.begin_shutdown_if_idle()
    with pytest.raises(ValueError, match='shutting down'):
        owner.dispatch(['evaluations'], 'POST', request)
    owner.close()


@pytest.mark.parametrize('mode', ['direct', 'hybrid', 'hybrid_response', 'adaptive'])
def test_ado_dispatches_requested_harp_mode_and_retains_actual_execution(tmp_path, mode):
    class Resident(Adapter):
        def __init__(self):
            super().__init__('harp_v1')
            self.closed = 0
            self.settings = []

        def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
            self.settings.append(deepcopy(settings))
            result = super().evaluate(scene, candidate, settings, output_dir, emit, cancellation)
            result['evidence'].update(requested_mode=settings['harp_mode'],
                executed_mode='hybrid' if mode == 'hybrid_response' else mode,
                physically_qualified=False, test_double=True)
            return result

        def close(self):
            self.closed += 1

    adapter = Resident()
    owner = AntennaWorkspace(tmp_path, adapters={'harp_v1': adapter}, default_model=lambda: None,
        proposer=lambda **kwargs: ({'conductor_ids': ['right'], 'reason': 'Inert test proposal'}, {'test_only': True}))
    request = body('harp_v1', 'ado')
    request['settings'] = {'harp_mode': mode}
    row = finish(owner, owner.start(request))
    assert row['status'] == 'succeeded' and adapter.closed == 1
    assert row['resources']['adapter_resources_released'] is True
    assert [item['harp_mode'] for item in adapter.settings] == [mode, mode]
    assert row['scene']['frequencies_hz'] == [2.4e9, 2.45e9, 2.5e9]
    assert row['candidates'][0]['result']['evidence']['physically_qualified'] is False
    assert row['candidates'][0]['result']['evidence']['requested_mode'] == mode
    if mode == 'hybrid_response':
        assert row['candidates'][0]['result']['evidence']['executed_mode'] == 'hybrid'


@pytest.mark.parametrize('solver,settings', [
    ('pngf', {'harp_mode': 'direct'}), ('witwin_maxwell', {'harp_mode': 'direct'}),
    ('harp_v1', {'harp_mode': 'unknown'}), ('harp_v1', {'device': 'cuda:1'}),
    ('harp_v1', {'cache_root': 'untrusted-path'}),
])
def test_solver_modes_are_closed_and_device_paths_remain_server_owned(tmp_path, solver, settings):
    owner = AntennaWorkspace(tmp_path, adapters={solver: Adapter(solver)}, default_model=lambda: None)
    request = body(solver)
    request['settings'] = settings
    with pytest.raises(ValueError):
        owner.start(request)
    assert owner.threads == {}


def test_resident_resources_close_after_cancellation(tmp_path):
    entered = threading.Event()
    class Resident(Adapter):
        closed = False

        def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
            entered.set()
            assert cancellation.wait(5)
            raise InterruptedError('Test cancellation before solver completion')

        def close(self):
            self.closed = True

    adapter = Resident('harp_v1')
    owner = AntennaWorkspace(tmp_path, adapters={'harp_v1': adapter}, default_model=lambda: None)
    job = owner.start(body('harp_v1'))
    assert entered.wait(5)
    owner.cancel(job['id'])
    row = finish(owner, job)
    assert row['status'] == 'cancelled' and adapter.closed
    assert row['candidates'] == [] and row['resources']['adapter_resources_released'] is True


def test_cleanup_failure_cannot_be_published_as_success(tmp_path):
    class Unreleased(Adapter):
        def close(self):
            raise RuntimeError('Test owner did not release its allocation')

    owner = AntennaWorkspace(tmp_path, adapters={'harp_v1': Unreleased('harp_v1')}, default_model=lambda: None)
    row = finish(owner, owner.start(body('harp_v1')))
    assert row['status'] == 'failed' and row['incomplete']
    assert row['resources']['adapter_resources_released'] is False
    assert 'cleanup failed' in row['error']


def test_another_job_cannot_start_while_previous_adapter_is_closing(tmp_path):
    closing, release = threading.Event(), threading.Event()
    class Closing(Adapter):
        def close(self):
            closing.set()
            assert release.wait(5)

    owner = AntennaWorkspace(tmp_path, adapters={'harp_v1': Closing('harp_v1')}, default_model=lambda: None)
    job = owner.start(body('harp_v1'))
    try:
        assert closing.wait(5)
        with pytest.raises(ValueError, match='active'):
            owner.start(body('harp_v1'))
    finally:
        release.set()
    assert finish(owner, job)['status'] == 'succeeded'
