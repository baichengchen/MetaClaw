from copy import deepcopy
import os

import pytest

from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign import reprocess

REQUEST = {'target': {'theta_rad': .3, 'phi_rad': .2},
           'grid': {'theta_count': 5, 'phi_count': 8}}


def commit(project, operations, key):
    result = rfdesign.apply_transaction(project, {
        'expected_revision_id': project['revision']['design_revision_id'],
        'expected_state_revision': project['operating_state']['state_revision'],
        'idempotency_key': key, 'operations': operations})
    assert result['status'] == 'applied', result
    return result['project']


def test_exact_historical_design_and_operating_state_replay_without_mutation():
    original = rfdesign.create_project()
    first = rfdesign.evaluate_beam_analytical(original, REQUEST)
    operated = commit(original, [{'op': 'set_phase_word', 'word': 0x8001}], 'word')
    second = rfdesign.evaluate_beam_analytical(operated, REQUEST)
    current = commit(operated, [{'op': 'set_parameter', 'scope': 'master',
        'entity_id': 'master_array', 'parameter': 'dx', 'value': {'value': .0027, 'unit': 'm'}}], 'pitch')
    third = rfdesign.evaluate_beam_analytical(current, REQUEST)
    bundle = rfdesign.export_bundle(current, [first, second, third])
    frozen = deepcopy(bundle)
    report = reprocess.reprocess_bundle(bundle)
    assert report['status'] == 'completed', report
    assert [row['source_state_revision'] for row in report['results']] == [0, 1, 1]
    assert [row['stale_design_revision'] for row in report['results']] == [True, True, False]
    assert [row['recomputed']['register_word'] for row in report['results']] == [0, 0x8001, 0x8001]
    assert report['results'][0]['recomputed']['spacing_m'] != report['results'][2]['recomputed']['spacing_m']
    assert bundle == frozen
    assert report['native_solver_executed'] is False


def test_replays_selected_search_word_without_rerunning_search(monkeypatch):
    project = rfdesign.create_project()
    result = rfdesign.search_binary_word_analytical(project, dict(REQUEST, method='quantized_seed'))
    bundle = rfdesign.export_bundle(project, [result])
    monkeypatch.setattr('metaclaw_core.rfdesign.beam.quantize_seed', lambda *args: pytest.fail('search must not execute'))
    report = reprocess.reprocess_bundle(bundle)
    assert report['status'] == 'completed', report
    assert report['search_rerun'] is False
    assert report['results'][0]['recomputed']['register_word'] == result['selected']['register_word']


def test_detects_changed_metric_cut_and_provenance():
    project = rfdesign.create_project()
    result = rfdesign.evaluate_beam_analytical(project, REQUEST)
    bundle = rfdesign.export_bundle(project, [result])
    bundle['evaluations'][0]['cuts'][0]['response'][0] += .1
    bundle['evaluations'][0]['isotropic_power_integral'] += 1
    row = reprocess.reprocess_bundle(bundle)['results'][0]
    assert row['outcome'] == 'fail'
    assert row['comparison']['difference_count'] == 2
    bundle['evaluations'][0]['provenance']['product_inputs']['analytical_beam_preview']['made_up'] = 1
    row = reprocess.reprocess_bundle(bundle)['results'][0]
    assert row['outcome'] == 'not_evaluated'
    assert row['issues'][0]['code'] == 'PROVENANCE_MISMATCH'


def test_missing_request_unsupported_schema_and_missing_revision_stay_unavailable():
    project = rfdesign.create_project()
    result = rfdesign.evaluate_beam_analytical(project, REQUEST)
    bundle = rfdesign.export_bundle(project, [deepcopy(result) for _ in range(4)])
    del bundle['evaluations'][0]['domain']
    bundle['evaluations'][1]['schema'] = 'not-supported'
    bundle['evaluations'][2]['provenance']['revision']['design_revision_id'] = 'rev_9999'
    report = reprocess.reprocess_bundle(bundle)
    assert [row['outcome'] for row in report['results']] == ['not_evaluated']*3+['pass']
    assert report['status'] == 'partial'


def test_aggregate_budget_prescan_starts_no_evaluation(monkeypatch):
    project = rfdesign.create_project()
    result = rfdesign.evaluate_beam_analytical(project, REQUEST)
    bundle = rfdesign.export_bundle(project, [result, deepcopy(result)])
    monkeypatch.setattr(reprocess, 'evaluate_beam_analytical', lambda *args: pytest.fail('budget exceeded before numerical work'))
    report = reprocess.reprocess_bundle(bundle, max_sample_evaluations=1000)
    assert report['status'] == 'blocked'
    assert report['budget']['executed_sample_evaluations'] == 0
    assert report['issues'][-1]['code'] == 'REPROCESS_BUDGET_EXCEEDED'


def test_invalid_effective_request_is_rejected_before_numerical_work(monkeypatch):
    project = rfdesign.create_project()
    bundle = rfdesign.export_bundle(project, [rfdesign.evaluate_beam_analytical(project, REQUEST)])
    bundle['evaluations'][0]['frequency_hz'] = float('nan')
    monkeypatch.setattr(reprocess, 'evaluate_beam_analytical', lambda *args: pytest.fail('invalid saved request must not execute'))
    report = reprocess.reprocess_bundle(bundle)
    assert report['results'][0]['outcome'] == 'not_evaluated'
    assert report['budget']['executed_sample_evaluations'] == 0


@pytest.mark.parametrize('kwargs', [{'absolute_tolerance': 0}, {'relative_tolerance': float('inf')},
    {'absolute_tolerance': True}, {'max_sample_evaluations': 0}, {'max_sample_evaluations': 1.5}])
def test_invalid_tolerance_or_budget_rejected(kwargs):
    with pytest.raises(rfdesign.RfDesignError):
        reprocess.reprocess_bundle({}, **kwargs)


@pytest.mark.skipif(not os.environ.get('METAHZ_RFIC_ARRAY_RETAINED_BUNDLE'), reason='opt-in existing result only')
def test_retained_runtime_bundle():
    source = yaml_io.read_yaml(os.environ['METAHZ_RFIC_ARRAY_RETAINED_BUNDLE'], max_bytes=16*1024**2)
    report = reprocess.reprocess_bundle(source.get('bundle', source))
    assert report['status'] == 'completed', report
    assert report['results'] and report['native_solver_executed'] is False
