"""Record semantics and consistency of the technology data actually retained."""
import math

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import records, technology


def _metric(value, validity='valid', reason=None, frequency=60e9):
    return records.metric('gain', value, 'dB', 'log_power_ratio', evidence_domain='surrogate',
                          conditions={'frequency_hz': frequency}, validity=validity, reason_code=reason)


TARGET = {'value': 10.0, 'unit': 'dB', 'quantity_kind': 'log_power_ratio'}


def test_nonfinite_values_cannot_be_serialized_or_called_valid():
    with pytest.raises(ValueError):
        records.transport({'x': float('nan')})
    with pytest.raises(ValueError):
        records.transport([complex(1.0, float('inf'))])
    with pytest.raises(ValueError):
        _metric(float('nan'))
    with pytest.raises(ValueError):
        _metric(1.0, 'invalid', 'TRANSMISSION_NULL')  # an undefined metric cannot carry a number
    assert _metric(None, 'invalid', 'TRANSMISSION_NULL')['value'] is None


def test_requirement_outcomes_keep_missing_undefined_and_failed_apart(requirement):
    def evaluate(rule,metrics):
        return records.requirement_evaluation(rule,metrics,
            expected_cases=[{'frequency_hz':f} for f in (60e9,61e9)])
    rule = requirement('gain', 'ge', TARGET)
    assert evaluate(rule, [_metric(11.0), _metric(12.0, frequency=61e9)])['outcome'] == 'pass'
    assert evaluate(rule, [])['outcome'] == 'not_evaluated'
    assert evaluate(rule, [_metric(None, 'unavailable', 'X')])['outcome'] == 'not_evaluated'
    undefined = evaluate(rule, [_metric(11.0), _metric(None, 'invalid', 'TRANSMISSION_NULL', 61e9)])
    assert undefined['outcome'] == 'inconclusive' and undefined['coverage_complete'] is False
    # One demonstrated violation fails a universal constraint even with other coverage undefined.
    assert evaluate(rule, [_metric(9.0), _metric(None, 'invalid', 'X', 61e9)])['outcome'] == 'fail'
    # A frequency the requirement declares but the result never sampled leaves coverage incomplete.
    scoped = requirement('gain', 'ge', TARGET, frequencies_hz=[60e9, 62e9])
    partial = evaluate(scoped, [_metric(11.0), _metric(5.0, frequency=61e9)])
    assert partial['outcome'] == 'inconclusive' and partial['coverage_complete'] is False
    with pytest.raises(ValueError):
        evaluate(requirement('gain', 'ge', {'value': 10.0, 'unit': 'W', 'quantity_kind': 'power'}), [_metric(11.0)])
    with pytest.raises(ValueError):
        evaluate({'id': 'r', 'metric': 'gain', 'comparator': 'ge', 'target': TARGET}, [_metric(11.0)])


def test_request_admission_rejects_unknown_architecture_and_channel(amplifier_request):
    for change in ({'architecture': 'four_die_module'}, {'channel_id': 'ch_16'}, {'schema': 'other/1'},
                   {'unexpected': 1}):
        with pytest.raises(ValueError):
            records.validate_request(dict(amplifier_request, **change), 'amplifier')
    assert records.validate_request(dict(amplifier_request, channel_id='ch_05'), 'amplifier')
    with pytest.raises(ValueError):
        records.frequencies([60e9, 59e9])
    with pytest.raises(ValueError):
        records.frequencies([True])


def test_stack_layers_are_physically_ordered_and_vias_join_their_metals():
    stack = technology.technology_manifest()['stackup']
    layers = {row['name']: row for row in stack['layers']}
    order = ['Metal1', 'Metal2', 'Metal3', 'Metal4', 'Metal5', 'TopMetal1', 'TopMetal2']
    for lower, upper in zip(order, order[1:]):
        assert layers[lower]['top_z_m'] < layers[upper]['bottom_z_m']
    joins = [('Via1', 'Metal1', 'Metal2'), ('Via2', 'Metal2', 'Metal3'), ('Via3', 'Metal3', 'Metal4'),
             ('Via4', 'Metal4', 'Metal5'), ('TopVia1', 'Metal5', 'TopMetal1'), ('TopVia2', 'TopMetal1', 'TopMetal2')]
    for via, lower, upper in joins:
        assert layers[via]['bottom_z_m'] == pytest.approx(layers[lower]['top_z_m'], abs=1e-12)
        assert layers[via]['top_z_m'] == pytest.approx(layers[upper]['bottom_z_m'], abs=1e-12)
    for row in stack['layers']:
        assert row['thickness_m'] == pytest.approx(row['top_z_m'] - row['bottom_z_m']) and row['thickness_m'] > 0
    # Thick top metals as retained: 2 um and 3 um.
    assert layers['TopMetal1']['thickness_m'] == pytest.approx(2.0e-6)
    assert layers['TopMetal2']['thickness_m'] == pytest.approx(3.0e-6)
    dielectrics = stack['dielectrics']
    for lower, upper in zip(dielectrics, dielectrics[1:]):
        assert lower['top_z_m'] == pytest.approx(upper['bottom_z_m'], abs=1e-12)


def test_missing_loss_and_unqualified_models_are_not_presented_as_resolved():
    manifest = technology.technology_manifest()
    materials = {row['id']: row for row in manifest['stackup']['materials']}
    oxide = materials['material.SiO2']
    assert oxide['loss_tangent'] == 0.0 and oxide['loss_qualified_for_final_metrics'] is False
    assert materials['material.Metal1']['composition'] is None
    models = {row['model_id']: row for row in manifest['models']}
    assert models['rf_gain_device']['status'] == 'fixture_qualified'
    assert models['rf_gain_device']['terminals'] == ['c', 'b', 'e', 'bn']
    switch = models['rf_switch_device']
    assert switch['status'] == 'native_fixture_exercised_accuracy_unqualified' and switch['observed_fixture_coverage']['rfmode'] == 1
    assert switch['simulator_bindings'][0]['status'] == 'executed_exploratory'
    assert switch['declared_validity']['frequency_hz'] is None
    assert manifest['status']['fabrication_qualified'] is False
    codes = {row['code'] for row in manifest['unresolved']}
    assert {'DEVICE_RF_ACCURACY_UNQUALIFIED', 'DIELECTRIC_LOSS_MODEL_MISSING', 'PACKAGE_STACK_MISSING'} <= codes
    unresolved = [row['item'] for row in manifest['model_ownership'] if row['status'] == 'unresolved']
    assert 'matching_network' in unresolved and 'switch_devices' in unresolved


def test_manifest_is_portable_and_architectures_stay_distinct():
    manifest = technology.technology_manifest()
    text = yaml_io.dumps(records.transport(manifest))
    assert 'D:/' not in text and 'Dependencies' not in text and 'sha256' not in text.lower()
    screen = manifest['integration']
    assert screen['element_pitch_m'] == pytest.approx(2.49827e-3, rel=1e-5)
    assert screen['centre_span_m'] == pytest.approx(7.49481e-3, rel=1e-5)
    by_name = {row['architecture']: row for row in screen['candidates']}
    assert set(by_name) == {'monolithic_on_die', 'single_die_aip'}
    # Unknown die limit is unknown, not a pass and not a failure.
    assert by_name['monolithic_on_die']['geometry_status'] == 'unknown'
    assert any('PACKAGE_STACK_MISSING' in reason for reason in by_name['single_die_aip']['reasons'])
    assert all(math.isfinite(row['thickness_m']) for row in manifest['stackup']['layers'])


def test_local_resolver_reports_presence_without_exporting_paths(monkeypatch, tmp_path):
    monkeypatch.setenv('METACLAW_RFIC_DEPENDENCIES', str(tmp_path))
    resolved = technology.resolve_local()
    gain = resolved['project.technology.rf_gain_device']
    assert gain['resolved'] is False and 'ihp-20260921/ngspice/sg13g2_hbt_mod.lib' in gain['missing']
    assert tmp_path.name not in yaml_io.dumps(resolved)
