"""Refinement protocol and measurement comparison on retained fixtures; software only.

No native solver runs here. The retained closed-form fixture stands in for an
admitted result; synthetic copies exercise the comparison arithmetic. Nothing in
this file is convergence evidence or measured correlation.
"""
import copy
import json
import math
from pathlib import Path

import pytest

from metaclaw_core.yaml_io import read_yaml
from metaclaw_solvers.sionna_ris import house_scene, measurement, refinement
from metaclaw_solvers.sionna_ris.house_configuration import effective_definition
from metaclaw_solvers.sionna_ris.house_worker import power_summary

FIXTURE = Path(__file__).with_name('fixtures') / 'native-house-closed-form-60ghz.json'


def fixture():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_protocol_declares_pairs_controls_and_metrics_before_any_run(tmp_path):
    base = fixture()['request']
    declared = refinement.protocol(base)
    assert declared['schema'] == refinement.PROTOCOL_SCHEMA and declared['scenePreset'] == 'house_reference'
    assert [p['id'] for p in declared['pairs']] == ['gridStepM-1.0-to-0.5', 'maxReflectionDepth-2-to-1', 'maxReflectionDepth-2-to-3']
    for pair in declared['pairs']:
        assert pair['reference'] == base
        changed = {k for k in set(pair['reference']) | set(pair['refined']) if pair['reference'].get(k) != pair['refined'].get(k)}
        assert changed == {pair['parameter']}
    assert set(declared['metrics']) == set(refinement.METRICS)
    assert declared['controls']['risPlacement'] == base['risPlacement'] and declared['controls']['angleLimitDeg'] == 60
    path = refinement.write_protocol(tmp_path / 'protocol.yaml', declared)
    assert read_yaml(path) == declared
    with pytest.raises(ValueError):
        refinement.protocol(base, parameters=('frequencyHz',))
    with pytest.raises(ValueError):
        refinement.protocol(base, refined_values={'maxReflectionDepth': [2]})
    with pytest.raises(ValueError):
        refinement.write_protocol(tmp_path / 'other.yaml', {'schema': 'other'})


def test_compare_same_result_is_within_and_tampered_target_is_outside():
    result = fixture()
    declared = refinement.protocol(result['request'])
    pair = declared['pairs'][1]
    refined = copy.deepcopy(result)
    refined['request'] = pair['refined']
    report = refinement.compare(result, refined, declared, pair)
    assert report['verdict'] == 'within' and report['metrics']['commonReceiverCount']['reference'] == len(result['scene']['receiversM'])
    assert report['metrics']['targetBestDbm']['differenceDb'] == 0 and report['metrics']['commonReceiverMaxAbsDifferenceDb']['differenceDb'] == 0
    target = result['scene']['targetReceiverIndex']
    worse = copy.deepcopy(refined)
    worse['best']['receivedPowerDbm'][target] -= 3.
    report = refinement.compare(result, worse, declared, pair)
    assert report['verdict'] == 'outside' and report['withinTolerance']['targetDb'] is False
    # An unresolved metric never becomes a pass.
    missing = copy.deepcopy(refined)
    for zone in ('targetZone', 'bathroom'):
        if zone in missing['best']['zoneStatistics']:
            missing['best']['zoneStatistics'][zone]['meanReachablePowerDbm'] = None
    assert refinement.compare(result, missing, declared, pair)['verdict'] == 'unavailable'
    with pytest.raises(ValueError, match='differ only'):
        refinement.compare(result, result, declared, pair)


def synthetic_result(request, powers_by_position):
    source = effective_definition(request, house_scene.load_source())
    model = house_scene.description(request, source)
    receivers = model['receiversM']
    powers = [powers_by_position(tuple(p)) for p in receivers]
    record = lambda label: {'id': label, 'receivedPowerDbm': powers, 'zoneStatistics': {'bathroom': power_summary(powers, model['bathroomReceiverIndices']), 'fullGrid': power_summary(powers, list(range(len(powers))))}}
    return {'status': 'completed', 'request': request, 'scene': model, 'baseline': record('baseline'), 'best': record('candidate-001'), 'improvementDb': 0.}


def test_grid_refinement_matches_common_positions_only():
    base = {'scenePreset': 'house_reference', 'gridStepM': 1., 'maxCandidates': 1, 'frequencyHz': 60e9,
            'risPlacement': {'positionM': [8.5, .12, 1.2], 'yawDeg': 90.}, 'phaseDesign': 'closed_form_focus_v1', 'angleLimitDeg': 60}
    declared = refinement.protocol(base, parameters=('gridStepM',))
    pair = declared['pairs'][0]
    coarse = synthetic_result(pair['reference'], lambda p: -60 - p[0])
    coarse_positions = {tuple(p) for p in coarse['scene']['receiversM']}
    # Only samples absent from the coarse grid (including the explicit UE) carry the offset.
    fine = synthetic_result(pair['refined'], lambda p: -60 - p[0] - (0. if p in coarse_positions else .2))
    assert len(fine['scene']['receiversM']) > len(coarse['scene']['receiversM'])
    report = refinement.compare(coarse, fine, declared, pair)
    assert report['metrics']['commonReceiverCount']['reference'] == len(coarse['scene']['receiversM'])
    assert report['metrics']['commonReceiverMaxAbsDifferenceDb']['differenceDb'] == 0
    assert report['metrics']['fullGridReachableCount']['refined'] > report['metrics']['fullGridReachableCount']['reference']


class InertClient:
    def __init__(self, results):
        self.results = results
        self.submitted = []

    def submit(self, request):
        identifier = f'{len(self.submitted):032x}'
        self.submitted.append((identifier, request))
        return {'id': identifier, 'status': 'queued'}

    def poll(self, identifier):
        return {'id': identifier, 'status': 'completed'}

    def result(self, identifier):
        request = next(r for i, r in self.submitted if i == identifier)
        return self.results(request)

    def cancel(self, identifier):
        return {'id': identifier, 'status': 'cancelled'}


def test_run_records_jobs_and_respects_the_declared_budget(tmp_path):
    result = fixture()
    declared = refinement.protocol(result['request'], budget={'maxJobs': 2, 'maxSecondsPerJob': 360, 'maxTotalSeconds': 1800})
    refinement.write_protocol(tmp_path / 'protocol.yaml', declared)
    client = InertClient(lambda request: dict(copy.deepcopy(result), request=request))
    report = refinement.run(declared, client, sleep=lambda _: None)
    assert [j['request'] for j in report['jobs']] == [declared['pairs'][0]['reference'], declared['pairs'][0]['refined']]
    assert report['comparisons'][0]['verdict'] == 'within' and report['comparisons'][0]['referenceJobId'] == report['jobs'][0]['jobId']
    assert report['status'] == 'incomplete' and 'budget exhausted' in report['errors'][0]['error']
    assert report['verdicts'] == {'gridStepM-1.0-to-0.5': 'within'}


def synthetic_record(result, noise=lambda i: 0., kind='synthetic'):
    scene = result['scene']
    receivers = [{'positionM': p, 'measuredDbm': (result['best']['receivedPowerDbm'][i] if result['best']['receivedPowerDbm'][i] is not None else -120.) + noise(i),
                  'measuredAt': '2026-09-22T10:00:00+00:00'} for i, p in enumerate(scene['receiversM'])]
    return {'schema': measurement.SCHEMA, 'provenance': {'kind': kind, 'description': 'synthetic record derived from the retained native fixture with declared noise; not a measurement'},
            'frequencyHz': scene['frequencyHz'], 'transmitter': {'positionM': scene['transmitter']['positionM'], 'powerDbm': 20., 'calibrationId': 'cal-synthetic-1'},
            'calibration': {'id': 'cal-synthetic-1', 'method': 'synthetic', 'uncertaintyDb': 1., 'performedAt': '2026-09-22T09:00:00+00:00'},
            'sceneIdentity': {'preset': scene['scenePreset'], 'sourceSha256': result['binding']['geometrySourceSha256']},
            'risState': {'model': 'ideal_phase_only', 'identity': 'synthetic-ideal', 'phaseDesign': 'closed_form_focus_v1'},
            'receivers': receivers, 'timestamps': {'startedAt': '2026-09-22T10:00:00+00:00', 'endedAt': '2026-09-22T10:30:00+00:00'}}


def test_measurement_comparison_reports_residuals_and_stays_labelled_synthetic():
    result = fixture()
    record = synthetic_record(result, noise=lambda i: 1.5 if i % 2 else -1.5)
    report = measurement.compare(record, result, position_tolerance_m=.05)
    reachable = sum(v is not None for v in result['best']['receivedPowerDbm'])
    assert report['matchedCount'] == reachable and report['nativeNoPathCount'] == len(record['receivers']) - reachable and report['unmatchedCount'] == 0
    assert report['residualStatistics']['maxAbsDb'] == pytest.approx(1.5) and abs(report['residualStatistics']['meanDb']) < 1.5
    assert report['provenanceKind'] == 'synthetic' and report['measuredCorrelation'].startswith('missing')
    shifted = copy.deepcopy(record)
    for entry in shifted['receivers']:
        entry['positionM'] = [entry['positionM'][0] + .4, entry['positionM'][1], entry['positionM'][2]]
    assert measurement.compare(shifted, result, position_tolerance_m=.05)['matchedCount'] == 0
    assert measurement.compare(shifted, result, position_tolerance_m=.5)['matchedCount'] == reachable


def test_measurement_refuses_mismatched_identity_and_invalid_records():
    result = fixture()
    record = synthetic_record(result)
    for mutate, message in [
        (lambda r: r.update(frequencyHz=5.8e9), 'frequency'),
        (lambda r: r['sceneIdentity'].update(preset='city_reference'), 'preset'),
        (lambda r: r['sceneIdentity'].update(sourceSha256='0' * 64), 'source identity'),
    ]:
        bad = copy.deepcopy(record)
        mutate(bad)
        with pytest.raises(ValueError, match=message):
            measurement.compare(bad, result)
    for mutate in [lambda r: r['provenance'].update(kind='guessed'), lambda r: r.update(receivers=[]),
                   lambda r: r['calibration'].update(id='other'), lambda r: r['receivers'][0].update(measuredAt='yesterday'),
                   lambda r: r['timestamps'].update(endedAt='2026-09-22T09:59:00+00:00'), lambda r: r.update(schema='other'),
                   lambda r: r['receivers'][0].update(measuredDbm=float('nan'))]:
        bad = copy.deepcopy(record)
        mutate(bad)
        with pytest.raises(ValueError):
            measurement.validate_record(bad)
    with pytest.raises(ValueError):
        measurement.compare(record, result, position_tolerance_m=0)


def test_explicit_refinement_pair_cannot_substitute_undeclared_requests():
    result = fixture()
    declared = refinement.protocol(result['request'])
    pair = declared['pairs'][1]
    reference, refined = copy.deepcopy(result), copy.deepcopy(result)
    reference['request'] = dict(pair['reference'], maxCandidates=2)
    refined['request'] = dict(pair['refined'], maxCandidates=2)
    with pytest.raises(ValueError, match='declared pair'):
        refinement.compare(reference, refined, declared, pair)
    undeclared = copy.deepcopy(pair)
    undeclared['reference'] = reference['request']
    undeclared['refined'] = refined['request']
    with pytest.raises(ValueError, match='declared pair'):
        refinement.compare(reference, refined, declared, undeclared)


def test_refinement_wall_budget_cancels_only_the_submitted_job():
    elapsed = [0.]
    cancelled = []

    class SlowClient(InertClient):
        def poll(self, identifier):
            return {'id': identifier, 'status': 'running' if elapsed[0] < 10 else 'completed'}

        def cancel(self, identifier):
            cancelled.append(identifier)
            return {'id': identifier, 'status': 'cancelled'}

    result = fixture()
    declared = refinement.protocol(result['request'], budget={'maxJobs': 8, 'maxSecondsPerJob': 360, 'maxTotalSeconds': 3})
    client = SlowClient(lambda request: dict(copy.deepcopy(result), request=request))
    report = refinement.run(declared, client, clock=lambda: elapsed[0], sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds))
    assert report['status'] == 'incomplete'
    assert elapsed[0] == 3 and len(client.submitted) == 1
    assert cancelled == [client.submitted[0][0]]
    assert report['jobs'][0]['status'] == 'cancelled'


@pytest.mark.parametrize('mutation', ['position', 'power', 'phase'])
def test_measurement_refuses_different_excitation_or_phase_design(mutation):
    result = fixture()
    record = synthetic_record(result)
    if mutation == 'position':
        record['transmitter']['positionM'] = [0., 0., 0.]
    elif mutation == 'power':
        record['transmitter']['powerDbm'] += 10
    else:
        record['risState']['phaseDesign'] = 'different_phase_design'
    with pytest.raises(ValueError, match='transmitter|phase design'):
        measurement.compare(record, result)


@pytest.mark.parametrize('field,value', [('maxJobs', True), ('maxJobs', 0), ('maxSecondsPerJob', float('nan')), ('maxTotalSeconds', float('inf'))])
def test_refinement_rejects_unbounded_or_invalid_budgets(field, value):
    budget = dict(refinement.DEFAULT_BUDGET, **{field: value})
    with pytest.raises(ValueError):
        refinement.protocol(fixture()['request'], budget=budget)


def test_refinement_refuses_client_without_cancel_before_submission():
    client = InertClient(lambda _: None)
    client.cancel = None
    with pytest.raises(ValueError, match='cancelling'):
        refinement.run(refinement.protocol(fixture()['request']), client)
    assert client.submitted == []


@pytest.mark.parametrize('stage', ['submit', 'poll', 'poll_running', 'result'])
def test_refinement_rejects_late_synchronous_client_returns(stage):
    elapsed, cancelled = [0.], []
    result = fixture()

    class LateClient(InertClient):
        result_calls = 0

        def submit(self, request):
            job = super().submit(request)
            if stage == 'submit':
                elapsed[0] += 10
                job['status'] = 'completed'
            return job

        def poll(self, identifier):
            if stage in ('poll', 'poll_running'):
                elapsed[0] += 10
            return {'id': identifier, 'status': 'running' if stage == 'poll_running' else 'completed'}

        def result(self, identifier):
            self.result_calls += 1
            if stage == 'result' and self.result_calls == 2:
                elapsed[0] += 10
            return super().result(identifier)

        def cancel(self, identifier):
            cancelled.append(identifier)
            return {'id': identifier, 'status': 'cancelled'}

    declared = refinement.protocol(result['request'], parameters=('gridStepM',),
                                   budget={'maxJobs': 8, 'maxSecondsPerJob': 30, 'maxTotalSeconds': 3})
    client = LateClient(lambda request: dict(copy.deepcopy(result), request=request))
    report = refinement.run(declared, client, clock=lambda: elapsed[0],
                            sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds), poll_interval=.1)
    assert report['status'] == 'incomplete' and report['comparisons'] == []
    assert client.result_calls == (2 if stage == 'result' else 0)
    assert cancelled == ([client.submitted[0][0]] if stage == 'poll_running' else [])
