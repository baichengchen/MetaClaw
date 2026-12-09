"""Coordinator-only evidence: scripted worker metadata, no solver or RF samples."""
from copy import deepcopy
from metaclaw_core import yaml_io

from flask import Flask
import pytest

from metaclaw_core.ado.ollama import ModelIntervention
from simulation import surface3d_ado_runtime as coordinator
from simulation.ado_api import AdoRuntime
from simulation.antenna_proxy import CLIENT_VERSION_HEADER, allowed_path as proxy_path, install_antenna_proxy
from simulation.configurator_bridge import install_configurator_bridge
from simulation.control_auth import CONTROL_TOKEN_HEADER, ControlAuthenticator, install_control_authentication
from simulation.web_security import install_local_web_security


RUN = 'a' * 32
ENDPOINT = 'http://127.0.0.1:8794'
TARGET = {'provider': 'ollama', 'preset_id': None, 'label': 'Local Ollama'}


def request():
    # Small coordinator-domain metadata only; the native worker owns contract
    # validation. These tiles are instructions, never solved copper or RF.
    return {'model': 'explicit-selected-model', 'goal': 'Review neighboring physical tile edits.',
            'contract': {'tiles': [{'id': 'front:0:0', 'face': 'front', 'u': 0, 'v': 0},
                                    {'id': 'front:1:0', 'face': 'front', 'u': 1, 'v': 0},
                                    {'id': 'front:2:0', 'face': 'front', 'u': 2, 'v': 0},
                                    {'id': 'front:3:0', 'face': 'front', 'u': 3, 'v': 0},
                                    {'id': 'top:0:0', 'face': 'top', 'u': 0, 'v': 0}],
                         'blocked_tiles': ['front:0:0'], 'fixed_signal_tiles': ['front:1:0'],
                         'feed_geometry': {'reserved_surface_tiles': ['front:2:0']}},
            'tile_ids': ['front:1:0'], 'allowed_faces': ['front'], 'seconds': 30,
            'candidates_per_review': 2, 'maximum_changed_tiles': 4}


def native_request(value=None):
    value = request() if value is None else value
    return {key: deepcopy(value[key]) for key in coordinator.NATIVE_FIELDS}


def worker(status='awaiting_proposal', *, remaining=12, sequence=1, **changes):
    return {'jobId': RUN, 'request': native_request(), 'status': status,
            'result_available': False, 'review_sequence': sequence,
            'progress': {'remaining_seconds': remaining},
            'incumbent': {'candidate_id': 'native-incumbent', 'tile_ids': ['front:1:0']},
            'metric_limits': ['Sampled matching only; no physical qualification.'], **changes}


class DeferredThread:
    """Tests explicitly drive the coordinator; no background process is started."""
    def __init__(self, *, target, args, daemon):
        self.target, self.args, self.started = target, args, False

    def start(self):
        self.started = True


class Model:
    def __init__(self):
        self.available = [{'name': 'explicit-selected-model'}, {'name': 'other-installed-model'}]
        self.calls = []
        self.effect = None
        self.proposal = {'candidates': {'candidate_1': {'first_tile': 'front:3:0', 'add_tiles': [], 'remove_tiles': []}},
                         'reason': 'Extend from the supplied incumbent along an allowed neighboring tile.'}

    def models(self):
        return deepcopy(self.available)

    def propose(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        if self.effect:
            self.effect()
        return deepcopy(self.proposal), {'model': kwargs['model']}


class WorkerTransport:
    def __init__(self, polls=()):
        self.calls = []
        self.polls = list(polls)
        self.ack = worker('queued')

    def __call__(self, endpoint, path, body=None):
        self.calls.append((endpoint, path, deepcopy(body)))
        if path == 'jobs':
            return deepcopy(self.ack)
        if path == 'jobs/' + RUN:
            assert self.polls, 'The coordinator must stop after terminal metadata.'
            return deepcopy(self.polls.pop(0))
        if path.endswith('/proposals'):
            return worker('running')
        if path.endswith(('/cancel', '/finish')):
            return worker('cancelling')
        raise AssertionError('Unexpected native operation: ' + path)


@pytest.fixture(autouse=True)
def no_background_threads(monkeypatch):
    monkeypatch.setattr(coordinator.threading, 'Thread', DeferredThread)
    monkeypatch.setattr(coordinator.time, 'sleep', lambda _: None)


def runtime(tmp_path, transport=None, model=None, **kwargs):
    model = model or Model()
    transport = transport or WorkerTransport()
    result = coordinator.MetamaterialAdoRuntime(tmp_path, model_factory=lambda: (model, TARGET),
                                               transport=transport, endpoint=lambda: ENDPOINT, poll_seconds=0, **kwargs)
    return result, model, transport


def test_selected_model_is_required_and_missing_installation_never_falls_back(tmp_path):
    owner, model, transport = runtime(tmp_path)
    for selected in ['', 'not-installed']:
        with pytest.raises(ValueError, match='model'):
            owner.start({**request(), 'model': selected})
    assert not model.calls and not transport.calls and not owner.runs


def test_unavailable_model_target_never_contacts_an_alternative_or_worker(tmp_path):
    transport = WorkerTransport()
    def unavailable():
        raise ModelIntervention('REMOTE_UNAVAILABLE', 'Selected remote target is unavailable.')
    owner = coordinator.MetamaterialAdoRuntime(tmp_path, model_factory=unavailable, transport=transport)
    with pytest.raises(ModelIntervention, match='Selected remote target'):
        owner.start(request())
    assert not transport.calls


def test_native_submission_is_exact_and_saved_endpoint_stays_bound(tmp_path):
    transport = WorkerTransport([worker('complete')])
    owner, model, _ = runtime(tmp_path, transport)
    source = request()
    started = owner.start(source)
    source['tile_ids'].append('front:3:0')
    owner.endpoint = lambda: 'http://127.0.0.1:9999'
    owner._drive(RUN, model)
    assert transport.calls[0] == (ENDPOINT, 'jobs', native_request())
    assert all(endpoint == ENDPOINT for endpoint, _, _ in transport.calls)
    assert started['request'] == request() and started['execution_target'] == TARGET
    assert '_worker_endpoint' not in started
    assert owner.snapshot(RUN)['status'] == 'complete'


def test_mismatched_native_acknowledgement_cancels_created_job_before_rejection(tmp_path):
    transport = WorkerTransport()
    transport.ack['request']['seconds'] += 1
    owner, model, _ = runtime(tmp_path, transport)
    with pytest.raises(ValueError, match='exact submitted'):
        owner.start(request())
    assert transport.calls[-1] == (ENDPOINT, 'jobs/' + RUN + '/cancel', {})
    assert not model.calls and not owner.threads


def test_model_gets_protected_domain_and_submits_only_explicit_physical_instructions(tmp_path):
    transport = WorkerTransport([worker(), worker('complete')])
    owner, model, _ = runtime(tmp_path, transport)
    owner.start(request()); owner._drive(RUN, model)
    assert len(model.calls) == 1
    call = model.calls[0]
    assert call['model'] == 'explicit-selected-model' and call['role'] == 'geometry'
    assert call['evidence']['allowed_tile_domains'] == {'front': {'u': [0, 1, 2, 3], 'v': [0]}}
    assert call['evidence']['tile_id_format'] == 'face:u:v'
    assert call['evidence']['protected_tiles'] == ['front:0:0', 'front:1:0', 'front:2:0']
    assert call['evidence']['incumbent'] == {**worker()['incumbent'], 'targets': []}
    assert call['evidence']['last_review'] is None
    assert 'No random GA fallback' in call['evidence']['task']
    assert call['timeout_seconds'] == 12 and call['decision_index'] == 1
    assert call['context_tokens'] == 16384 and call['prompt_profile'] == 'metamaterial_tiles_json_v2'
    # One mutable tile exists, so one distinct design is the most this reply can hold.
    assert call['evidence']['maximum_candidates'] == 1
    assert list(call['schema']['properties']['candidates']['properties']) == ['candidate_1']
    assert call['format_schema']['properties']['candidates']['properties']['candidate_1'] == {'oneOf': [
        {'type': 'object', 'additionalProperties': False, 'required': ['first_tile', 'add_tiles', 'remove_tiles'],
         'properties': {'first_tile': {'enum': ['front:3:0']}, 'add_tiles': {'$ref': '#/$defs/more_added'},
                        'remove_tiles': {'$ref': '#/$defs/unused'}}}]}
    submitted = [body for _, path, body in transport.calls if path.endswith('/proposals')]
    assert submitted == [{'review_sequence': 1, 'candidates': [{'add_tiles': ['front:3:0'], 'remove_tiles': []}],
                          'reason': 'Extend from the supplied incumbent along an allowed neighboring tile.'}]
    final = owner.snapshot(RUN)
    assert final['status'] == 'complete' and len(final['decisions']) == 1 and final['result'] is None


@pytest.mark.parametrize('remaining', [0, 1])
def test_expired_review_finishes_native_work_without_starting_model(tmp_path, remaining):
    transport = WorkerTransport([worker(remaining=remaining), worker('complete')])
    owner, model, _ = runtime(tmp_path, transport)
    owner.start(request()); owner._drive(RUN, model)
    assert not model.calls
    assert (ENDPOINT, 'jobs/' + RUN + '/finish', {}) in transport.calls
    assert owner.snapshot(RUN)['status'] == 'complete'


def test_model_failure_finishes_recorded_work_without_fallback_or_second_proposal(tmp_path):
    transport = WorkerTransport([worker(remaining=300), worker('complete')])
    owner, model, _ = runtime(tmp_path, transport)
    def unavailable():
        raise ModelIntervention('MODEL_TIMEOUT', 'Selected model timed out.')
    model.effect = unavailable
    owner.start(request()); owner._drive(RUN, model)
    assert len(model.calls) == 1 and model.calls[0]['timeout_seconds'] == 120
    assert (ENDPOINT, 'jobs/' + RUN + '/finish', {}) in transport.calls
    assert not any(path.endswith('/proposals') for _, path, _ in transport.calls)
    assert owner.snapshot(RUN)['status'] == 'failed_model'
    assert owner.snapshot(RUN)['error'] == 'Selected model timed out.'


def member(first, *, add=(), remove=()):
    return {'first_tile': first, 'add_tiles': list(add), 'remove_tiles': list(remove)}


def reply(*members, reason='Extend copper'):
    return {'reason': reason, 'candidates': {f'candidate_{n}': row for n, row in enumerate(members, 1)}}


@pytest.mark.parametrize('proposal,message', [
    ({'candidates': {'candidate_1': member('front:3:0')}}, 'candidates and reason'),
    (reply(member('front:3:0'), reason=''), 'reason must contain'),
    (reply(member('front:3:0', remove=['front:1:0'])), 'exactly one direction'),
    (reply(member('front:3:0', add=['front:3:0'], remove=['front:1:0'])), 'exactly one direction'),
    (reply(member('front:3:0', add=['front:%d:0' % n for n in range(9)])), 'oversized or unauthorized'),
    (reply(member('front:3:0', add=['front:9:0'] * 2)), 'repeated copper edit'),
    (reply(member('front:0:0')), 'oversized or unauthorized'),
    (reply(member(7)), 'oversized or unauthorized'),
    (reply(), 'candidate count'),
    (reply(member('front:3:0'), member('front:3:0')), 'candidate count'),
    (reply({'add_tiles': ['front:3:0'], 'remove_tiles': []}), 'first_tile, add_tiles and remove_tiles'),
    ({'reason': 'v3 list', 'candidates': [{'add_tiles': ['front:3:0'], 'remove_tiles': []}]}, 'candidate count'),
])
def test_invalid_tile_output_stays_out_of_native_worker_and_is_bounded(tmp_path, proposal, message):
    transport = WorkerTransport([worker(remaining=300)] * 3 + [worker('complete')])
    owner, model, _ = runtime(tmp_path, transport)
    model.proposal = proposal
    owner.start(request()); owner._drive(RUN, model)
    # Same bound as a native refusal: three answers per review, then no more.
    assert len(model.calls) == 3
    assert (ENDPOINT, 'jobs/' + RUN + '/finish', {}) in transport.calls
    assert not any(path.endswith('/proposals') for _, path, _ in transport.calls)
    row = owner.snapshot(RUN)
    assert row['status'] == 'failed_model' and message in row['error']
    assert [decision['status'] for decision in row['decisions']] == ['rejected'] * 3
    assert message in model.calls[1]['evidence']['previous_proposal_rejection']['reason']


@pytest.mark.parametrize('proposal,message', [
    ({'candidates': [{'add_tiles': ['front:3:0'], 'remove_tiles': []}]}, 'candidates and reason'),
    ({'reason': '', 'candidates': [{'add_tiles': ['front:3:0'], 'remove_tiles': []}]}, 'reason must contain'),
    ({'reason': 'x', 'candidates': []}, 'candidate count'),
    ({'reason': 'x', 'candidates': [{'add_tiles': ['front:3:0'], 'remove_tiles': ['front:1:0']}]}, 'exactly one direction'),
    ({'reason': 'x', 'candidates': [{'add_tiles': ['front:3:0'] * 9, 'remove_tiles': []}]}, 'oversized or unauthorized'),
    ({'reason': 'x', 'candidates': [{'add_tiles': ['front:3:0'] * 2, 'remove_tiles': []}]}, 'repeated copper edit'),
    ({'reason': 'x', 'candidates': [{'add_tiles': ['front:0:0'], 'remove_tiles': []}]}, 'oversized or unauthorized'),
])
def test_list_form_edit_rules_are_unchanged(proposal, message):
    with pytest.raises(ValueError, match=message):
        coordinator.validate_model_proposal(proposal, batch=2, changed=4, addable={'front:3:0'}, removable={'front:1:0'})


def sheet_contract(*, shift=0.):
    """A 4 x 2 tile sheet on a mirror-symmetric grid. Geometry only, no solved RF."""
    edges, index, tiles = [], {}, []

    def edge(*value):
        if value not in index:
            index[value] = len(edges)
            edges.append(list(value))
        return index[value]

    for v in range(2):
        for u in range(4):
            tiles.append({'id': f'front:{u}:{v}', 'face': 'front', 'u': u, 'v': v,
                          'edges': [edge(0, u, 0, v), edge(0, u, 0, v + 1), edge(2, u, 0, v), edge(2, u + 1, 0, v)]})
    source = edge(2, 2, 1, 0)
    return {'tiles': tiles, 'blocked_tiles': [], 'fixed_signal_tiles': [], 'feed_geometry': {},
            'axes_m': [[-2., -1., 0., 1., 2. + shift], [0., 1.], [0., 1., 2.]],
            'design_edges': edges, 'fixed_pec_edges': [[0, 1, 1, 0], [0, 2, 1, 0]],
            'material_boxes': [[-2., 2., 0., 1., 0., 2., 2.65, .02]],
            'port': {'source_design_edges': [source], 'current_density_a_per_m2': [1.], 'source_current_fractions': [1.],
                     'source_dual_areas_m2': [1.], 'voltage_weights_m': [-1.]}}


def sheet_request(tile_ids=('front:1:0', 'front:2:0'), batch=4, changed=2, contract=None):
    return {'model': 'explicit-selected-model', 'goal': 'Try distinct tile edits.', 'contract': contract or sheet_contract(),
            'tile_ids': list(tile_ids), 'allowed_faces': ['front'], 'seconds': 30,
            'candidates_per_review': batch, 'maximum_changed_tiles': changed}


def drive_sheet(tmp_path, replies, polls=None, accepted=None, value=None):
    value = value or sheet_request()
    native = native_request(value)

    def state(status='awaiting_proposal', *, sequence=1, **changes):
        return worker(status, remaining=300, sequence=sequence, request=native,
                      incumbent={'candidate_id': 'e0000001', 'tile_ids': native['tile_ids']}, **changes)

    transport = WorkerTransport([state(sequence=n) for n in polls or range(1, len(replies) + 1)] + [state('complete')])
    transport.ack = state('queued')

    def call(endpoint, path, body=None):
        if path.endswith('/proposals') and accepted is not None:
            transport.calls.append((endpoint, path, deepcopy(body)))
            return accepted(body, state)
        return transport(endpoint, path, body)

    queue = list(replies)

    class Scripted(Model):
        def propose(self, **kwargs):
            self.calls.append(deepcopy(kwargs))
            return deepcopy(queue.pop(0)), {'model': kwargs['model']}

    owner, model, _ = runtime(tmp_path, call, Scripted())
    owner.start(value); owner._drive(RUN, model)
    submitted = [body for _, path, body in transport.calls if path.endswith('/proposals')]
    return owner.snapshot(RUN), model, submitted


def added(*tiles):
    return {'add_tiles': list(tiles), 'remove_tiles': []}


def test_distinct_batch_reaches_the_worker_complete(tmp_path):
    row, _, submitted = drive_sheet(tmp_path, [reply(
        member('front:0:1', add=['front:1:1']), member('front:0:0'), member('front:2:0', remove=['front:1:0']))])
    assert submitted[0]['candidates'] == [added('front:0:1', 'front:1:1'), added('front:0:0'),
                                          {'add_tiles': [], 'remove_tiles': ['front:2:0', 'front:1:0']}]
    decision = row['decisions'][0]
    assert [judged['disposition'] for judged in decision['candidate_dispositions']] == ['fresh'] * 3
    assert row['proposal_totals'] == {'returned': 3, 'submitted': 3, 'repeated': 0, 'refused': 0}
    assert decision['status'] == 'accepted' and row['status'] == 'complete'


def test_first_tile_named_again_is_one_edit_and_never_widens_the_budget(tmp_path):
    row, _, submitted = drive_sheet(tmp_path, [reply(member('front:0:1', add=['front:1:1', 'front:0:1'])),
                                               reply(member('front:0:1', add=['front:1:1', 'front:2:1']))], polls=[1, 2])
    assert submitted[0]['candidates'] == [added('front:0:1', 'front:1:1')] and len(submitted) == 1
    assert 'oversized' in row['decisions'][1]['reason']


def test_repeats_inside_one_reply_are_submitted_once_and_reported(tmp_path):
    row, model, submitted = drive_sheet(tmp_path, [
        reply(member('front:0:1', add=['front:1:1']), member('front:1:1', add=['front:0:1']), member('front:0:0')),
        reply(member('front:2:1'))])
    # The same set in another order is the same copper.
    assert submitted[0]['candidates'] == [added('front:0:1', 'front:1:1'), added('front:0:0')]
    decision = row['decisions'][0]
    assert decision['candidate_dispositions'][1] == {'candidate': 2, 'disposition': 'repeats_batch_candidate', 'matches': 'candidate 1'}
    assert decision['candidate_counts'] == {'returned': 3, 'submitted': 2, 'repeated': 1, 'refused': 0}
    assert len(decision['proposal']['candidates']) == 3  # The model's whole answer stays on record.
    assert row['proposal_totals'] == {'returned': 4, 'submitted': 3, 'repeated': 1, 'refused': 0}
    told = model.calls[1]['evidence']['previous_batch']
    assert told['repeated'] == 1 and told['repeats'] == [decision['candidate_dispositions'][1]]


def test_already_evaluated_layouts_are_never_submitted_again(tmp_path):
    first = reply(member('front:0:1', add=['front:1:1']), member('front:0:0'))
    mixed = reply(member('front:1:1', add=['front:0:1']), member('front:2:1'))
    row, model, submitted = drive_sheet(tmp_path, [first, first, mixed], polls=[1, 2, 2])
    assert [body['candidates'] for body in submitted] == [
        [added('front:0:1', 'front:1:1'), added('front:0:0')], [added('front:2:1')]]
    assert [decision['status'] for decision in row['decisions']] == ['accepted', 'rejected', 'accepted']
    assert row['decisions'][1]['reason'].startswith('Repeated physical edge masks: no fresh candidate remains in this batch')
    assert row['decisions'][1]['candidate_counts'] == {'returned': 2, 'submitted': 0, 'repeated': 2, 'refused': 0}
    assert row['decisions'][2]['candidate_dispositions'][0]['matches'] == 'review 1 candidate 1'
    assert row['proposal_totals'] == {'returned': 6, 'submitted': 3, 'repeated': 3, 'refused': 0}
    listed = model.calls[1]['evidence']['already_evaluated_edits']
    assert [edit['add_tiles'] for edit in listed] == [['front:0:0'], ['front:0:1', 'front:1:1']]
    assert 'Repeated physical' in model.calls[2]['evidence']['previous_proposal_rejection']['reason']


def test_three_repeated_replies_end_the_run_without_a_native_request(tmp_path):
    row, model, submitted = drive_sheet(tmp_path, [reply(member('front:1:0'))] * 4, polls=[1, 2, 2, 2])
    assert len(submitted) == 1 and len(model.calls) == 4
    assert row['status'] == 'failed_model' and 'Repeated physical edge masks' in row['error']
    assert row['proposal_totals'] == {'returned': 4, 'submitted': 1, 'repeated': 3, 'refused': 0}


def test_mirror_image_is_the_same_design_only_when_the_contract_proves_it(tmp_path):
    batch = reply(member('front:0:1'), member('front:3:1'), member('front:0:0', add=['front:3:0']))
    row, model, submitted = drive_sheet(tmp_path / 'symmetric', [batch])
    assert model.calls[0]['evidence']['mirror_axes'] == ['x']
    assert submitted[0]['candidates'] == [added('front:0:1'), added('front:0:0', 'front:3:0')]
    assert row['decisions'][0]['candidate_dispositions'] == [
        {'candidate': 1, 'disposition': 'fresh', 'matches': None},
        {'candidate': 2, 'disposition': 'mirror_image', 'matches': 'candidate 1', 'axis': 'x'},
        {'candidate': 3, 'disposition': 'fresh', 'matches': None}]  # its own mirror image is not a repeat
    uneven = sheet_request(contract=sheet_contract(shift=.1))
    row, model, submitted = drive_sheet(tmp_path / 'uneven', [batch], value=uneven)
    assert model.calls[0]['evidence']['mirror_axes'] == []
    assert len(submitted[0]['candidates']) == 3 and row['proposal_totals']['repeated'] == 0


def test_mirror_image_of_an_evaluated_layout_is_not_solved_again(tmp_path):
    row, _, submitted = drive_sheet(tmp_path, [reply(member('front:0:1')), reply(member('front:3:1'), member('front:1:1'))])
    assert [body['candidates'] for body in submitted] == [[added('front:0:1')], [added('front:1:1')]]
    assert row['decisions'][1]['candidate_dispositions'][0]['matches'] == 'review 1 candidate 1'


def test_mirror_of_an_asymmetric_parent_edit_is_a_different_design(tmp_path):
    # The incumbent is one-sided, so mirroring only the edit changes the layout.
    row, _, submitted = drive_sheet(tmp_path, [reply(member('front:0:1'), member('front:3:1'))],
                                    value=sheet_request(tile_ids=['front:1:0']))
    assert len(submitted[0]['candidates']) == 2 and row['proposal_totals']['repeated'] == 0


@pytest.mark.parametrize('change', [
    lambda c: c['fixed_pec_edges'].pop(),
    lambda c: c['material_boxes'].append([-2., 0., 0., 1., 2., 3., 4.3, .02]),
    lambda c: c['material_boxes'].append([-2., 2., 0., 1., 1., 2., 4.3, .02]),
    lambda c: c['port'].update(source_design_edges=[0]),
    lambda c: c['port'].update(source_design_edges=[2]),
    lambda c: c['design_edges'].pop(2),
    lambda c: c.pop('axes_m'),
])
def test_incomplete_symmetry_evidence_claims_no_equivalence(change):
    contract = sheet_contract()
    assert list(coordinator.CopperLayouts(contract).mirrors) == ['x']
    change(contract)
    assert coordinator.CopperLayouts(contract).mirrors == {}


def test_copper_that_adds_no_conductor_edge_is_not_a_new_design():
    contract = sheet_contract()
    # Every edge of this tile already belongs to the incumbent.
    contract['tiles'].append({'id': 'front:9:9', 'face': 'front', 'u': 9, 'v': 9, 'edges': contract['tiles'][1]['edges']})
    layouts = coordinator.CopperLayouts(contract)
    parent = {'front:1:0', 'front:2:0'}
    layouts.record(parent, 'submitted baseline')
    assert [row['disposition'] for row in layouts.classify([
        added('front:9:9'), added('front:0:0'), added('front:0:0', 'front:9:9')], parent)] == [
            'unchanged_copper', 'fresh', 'repeats_batch_candidate']


def test_worker_skip_count_is_reported_even_if_the_coordinator_saw_no_repeat(tmp_path):
    row, _, _ = drive_sheet(tmp_path, [reply(member('front:0:1'), member('front:0:0'))],
                            accepted=lambda body, state: state('running', skipped_duplicate_count=1))
    assert row['decisions'][0]['skipped_by_worker'] == 1
    assert row['proposal_totals'] == {'returned': 2, 'submitted': 1, 'repeated': 1, 'refused': 0}


def test_native_refusal_is_not_counted_as_submitted_work(tmp_path):
    def refuse(body, state):
        raise ValueError('signal is galvanically shorted to PCB ground')
    row, _, _ = drive_sheet(tmp_path, [reply(member('front:0:1'), member('front:0:0'))] * 3, polls=[1, 1, 1], accepted=refuse)
    assert row['proposal_totals'] == {'returned': 6, 'submitted': 0, 'repeated': 0, 'refused': 6}
    assert row['status'] == 'failed_model'


ADD, REMOVE = {f'front:{n}:0' for n in range(10)}, {f'back:{n}:0' for n in range(5)}


def first_tiles(contract):
    return [{tile for variant in row['oneOf'] for tile in variant['properties']['first_tile']['enum']}
            for row in contract['format']['properties']['candidates']['properties'].values()]


def test_grammar_positions_open_with_disjoint_tiles_and_keep_the_whole_edit_domain():
    contract = coordinator.distinct_batch_contract(4, 8, addable=ADD, removable=REMOVE)
    openings = first_tiles(contract)
    assert contract['slots'] == 4 and contract['history_enforced'] is True
    assert sum(map(len, openings)) == len(ADD | REMOVE) and set().union(*openings) == ADD | REMOVE
    defs = contract['format']['$defs']
    assert set(defs['more_added']['items']['enum']) == ADD and set(defs['more_removed']['items']['enum']) == REMOVE
    # first_tile plus these never exceeds the authorized edit count.
    assert defs['more_added']['maxItems'] == defs['more_removed']['maxItems'] == 7
    assert contract['format']['properties']['candidates']['required'] == ['candidate_1']
    assert 'enum' not in str(contract['message'])


def test_grammar_openings_exclude_every_tile_of_an_evaluated_edit_until_they_run_out():
    edits = [added('front:0:0', 'front:1:0'), {'add_tiles': [], 'remove_tiles': ['back:0:0']}]
    contract = coordinator.distinct_batch_contract(4, 8, addable=ADD, removable=REMOVE, evaluated_edits=edits)
    assert set().union(*first_tiles(contract)) == (ADD | REMOVE) - {'front:0:0', 'front:1:0', 'back:0:0'}
    exhausted = [added(*sorted(ADD)), {'add_tiles': [], 'remove_tiles': sorted(REMOVE)[:4]}]
    contract = coordinator.distinct_batch_contract(4, 8, addable=ADD, removable=REMOVE, evaluated_edits=exhausted)
    assert contract['history_enforced'] is False and contract['slots'] == 4
    assert set().union(*first_tiles(contract)) == ADD | REMOVE


def test_single_tile_budget_and_empty_domain_grammar():
    contract = coordinator.distinct_batch_contract(4, 1, addable={'front:0:0'}, removable=set())
    assert contract['slots'] == 1 and contract['format']['$defs']['more_added']['maxItems'] == 0
    with pytest.raises(ValueError, match='no mutable'):
        coordinator.distinct_batch_contract(4, 8, addable=set(), removable=set())


def test_evaluated_edit_listing_is_bounded_and_counts_the_rest():
    edits = [{'layout': str(n), 'add_tiles': [f'front:{n}:{v}' for v in range(100)], 'remove_tiles': []} for n in range(4)]
    listed, missing = coordinator.bounded_edit_list(edits, omit=[(edits[3]['add_tiles'], [])])
    assert [edit['layout'] for edit in listed] == ['2', '1'] and missing == 1


def test_cancel_during_pending_model_suppresses_returned_proposal(tmp_path):
    transport = WorkerTransport([worker(), worker('cancelled')])
    owner, model, _ = runtime(tmp_path, transport)
    model.effect = lambda: owner.cancel(RUN)
    owner.start(request()); owner._drive(RUN, model)
    assert len(model.calls) == 1
    assert (ENDPOINT, 'jobs/' + RUN + '/cancel', {}) in transport.calls
    assert not any(path.endswith('/proposals') for _, path, _ in transport.calls)
    assert owner.snapshot(RUN)['status'] == 'cancelled'
    assert owner.snapshot(RUN)['decisions'] == []


def test_changed_polled_contract_fails_and_cancels_original_job(tmp_path):
    changed = worker(); changed['request']['allowed_faces'] = ['top']
    transport = WorkerTransport([changed])
    owner, model, _ = runtime(tmp_path, transport)
    owner.start(request()); owner._drive(RUN, model)
    assert not model.calls
    assert owner.snapshot(RUN)['status'] == 'failed'
    assert 'identity changed' in owner.snapshot(RUN)['error']
    assert transport.calls[-1] == (ENDPOINT, 'jobs/' + RUN + '/cancel', {})


def test_reload_marks_interrupted_and_never_resumes_or_contacts_worker(tmp_path):
    owner, model, transport = runtime(tmp_path)
    owner.start(request())
    transport.calls.clear()
    restored, _, _ = runtime(tmp_path, transport, model)
    assert restored.snapshot(RUN)['status'] == 'interrupted'
    assert 'No model work was resumed' in restored.snapshot(RUN)['error']
    assert not restored.threads and not model.calls and not transport.calls
    assert yaml_io.read_yaml(tmp_path / (RUN + '.yaml'))['run']['status'] == 'interrupted'


@pytest.mark.parametrize(('parts', 'method'), [(['runs', RUN, 'proposals'], 'POST'),
    (['runs', RUN, 'finish'], 'POST'), (['runs', RUN, 'result'], 'GET'),
    (['status'], 'POST'), (['runs', '../files'], 'GET'), (['models', 'pull'], 'POST'), (['shell'], 'POST')])
def test_route_vocabulary_rejects_direct_proposal_finish_file_and_model_actions(parts, method):
    assert not coordinator.allowed_path(parts, method)
    assert not proxy_path(['ado', 'metamaterial', *parts], method)
    assert not proxy_path(['surface3d', 'ado', *parts], method)


def test_hosted_metamaterial_route_requires_pairing_and_keeps_closed_operations_closed(tmp_path):
    app = Flask(__name__)
    app.config.update(TESTING=True, METACLAW_ALLOW_TEST_AUTH_BYPASS=False)
    install_local_web_security(app)
    auth = install_control_authentication(app, ControlAuthenticator(()), require=False)
    origin = 'https://metahz.ai'
    bridge = install_configurator_bridge(app, auth, contract='metaclaw.webui-runtime/1', fingerprint='test', origins=[origin])
    calls = []
    class Dispatcher:
        def dispatch(self, parts, method, body):
            calls.append((parts, method, body))
            return {'received': True}
    owner = AdoRuntime(root=tmp_path)
    owner.metamaterial = Dispatcher()
    def forbidden(*_args, **_kwargs):
        raise AssertionError('The protected coordinator route must not use the generic solver proxy.')
    install_antenna_proxy(app, connection_factory=forbidden, ado_handler=owner.handle)
    client = app.test_client()
    headers = {'Host': 'localhost:8505', CLIENT_VERSION_HEADER: '2', 'Origin': origin}
    url = '/api/antenna/live/ado/metamaterial/runs'
    assert client.post(url, data=yaml_io.dumps(request()), content_type='application/yaml', headers=headers).status_code == 403
    assert not calls
    paired = client.post('/api/configurator/pair', data=yaml_io.dumps({'code': bridge.pairing.current_code()[0]}),
                         content_type='application/yaml', headers=headers)
    assert paired.status_code == 200 and paired.mimetype == 'application/yaml'
    headers[CONTROL_TOKEN_HEADER] = yaml_io.loads(paired.data)['token']
    started = client.post(url, data=yaml_io.dumps(request()), content_type='application/yaml', headers=headers)
    assert started.status_code == 200 and started.mimetype == 'application/yaml'
    assert yaml_io.loads(started.data) == {'received': True}
    assert calls == [(['runs'], 'POST', request())]
    assert client.post(url, data=yaml_io.dumps(request()), content_type='application/yaml',
                       headers={**headers, 'Origin': 'https://untrusted.example'}).status_code == 403
    assert client.post(url + '/' + RUN + '/proposals', data=yaml_io.dumps({}), content_type='application/yaml', headers=headers).status_code == 404
    assert client.post(url + '?host=http://127.0.0.1:9999', data=yaml_io.dumps({}), content_type='application/yaml', headers=headers).status_code == 400
    assert len(calls) == 1


def test_saved_run_catalog_is_offline_paged_and_excludes_private_worker_metadata(tmp_path):
    def forbidden(*_args, **_kwargs):
        pytest.fail('Browsing saved runs must not contact a model or worker')
    owner = coordinator.MetamaterialAdoRuntime(tmp_path, model_factory=forbidden, transport=forbidden, endpoint=forbidden)
    for index, run_id in enumerate(['a' * 32, 'b' * 32, 'c' * 32]):
        owner.runs[run_id] = {'id': run_id, 'status': 'complete', 'request': request(),
            'created_at': f'2026-09-17T12:00:0{index}.000+00:00', 'updated_at': None,
            '_worker_endpoint': 'private-worker-address', 'error': 'private-path',
            'worker_job': {'preview': {'fixture': 'metadata only'}},
            'result': {'fixture': 'metadata only'} if index else None}
    owner.runs['a' * 32].pop('created_at')
    assert coordinator.allowed_path(['runs'], 'GET') and proxy_path(['ado', 'metamaterial', 'runs'], 'GET')
    page = owner.dispatch(['runs'], 'GET', {'limit': '1'})
    assert page['schema'] == 'metaclaw.surface3d-run-catalog/1' and page['mode'] == 'ado'
    assert page['runs'][0]['id'] == 'c' * 32 and page['next_cursor'] == 'c' * 32
    assert page['runs'][0]['preview_available'] and page['runs'][0]['result_available']
    assert page['runs'][0]['request'] == request() and 'private-' not in yaml_io.dumps(page)
    page['runs'][0]['request']['tile_ids'].clear()
    assert owner.runs['c' * 32]['request']['tile_ids']
    owner.runs['b' * 32]['updated_at'] = '2026-09-18T00:00:00.000+00:00'
    following = owner.catalog({'before': page['next_cursor']})
    assert [row['id'] for row in following['runs']] == ['b' * 32, 'a' * 32]
    assert following['runs'][1]['created_at'] is None and not following['runs'][1]['result_available']
    assert following['latestJobId'] == 'c' * 32 and following['activeJobId'] is None and following['next_cursor'] is None
    for query in [{'limit': 0}, {'limit': 51}, {'limit': True}, {'before': '../file'}, {'host': 'other'}, {'before': 'f' * 32}]:
        with pytest.raises(ValueError):
            owner.catalog(query)
