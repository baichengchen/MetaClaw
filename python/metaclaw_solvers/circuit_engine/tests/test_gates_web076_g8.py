"""Deterministic retained-evidence fixtures for WEB-076 G8."""
from dataclasses import replace

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import gates_web076_g8 as gate


@pytest.fixture
def evidence():
    ports = tuple(gate.PortBinding(f'p{idx}', f'node{idx}', 'return', f'plane{idx}', 50.) for idx in range(4))
    setup = gate.WalkthroughSetup('reference-amp', 'geom1', 'geom2', 'matching_width_um', 8., 9.,
                                  50e9, ports, 'openems-setup')
    base = gate.LayoutRun('geom1', 8., 'gds1', 'drc1', 'lvs1', True, 0, True)
    edited = gate.LayoutRun('geom2', 9., 'gds2', 'drc2', 'lvs2', True, 0, True)
    frequencies = np.array([49e9, 50e9, 51e9])
    matrix = np.repeat((0.1j * np.eye(4))[None, ...], len(frequencies), axis=0)
    first = gate.ExtractionRun('em1', 'geom1', 'gds1', ports, True, frequencies, matrix, 'openems-setup')
    changed = gate.ExtractionRun('em2', 'geom2', 'gds2', ports, True, frequencies, matrix * 1.1, 'openems-setup')
    g5 = gate.Qualification('g5', 'em2', 'geom2', 50e9, 'pass')
    g6 = gate.Qualification('g6', 'em2', 'geom2', 50e9, 'pass')
    observations = {
        name: gate.Observation('reference-amp', subject, f'receipt-{name}', True)
        for names, subject in ((gate.BASELINE_OBSERVATIONS, 'geom1'), (gate.CHANGED_OBSERVATIONS, 'geom2'),
                               (gate.FIELD_OBSERVATIONS, 'g6')) for name in names
    }
    observations['geometry_edit_invalidation'] = replace(observations['geometry_edit_invalidation'], subject_id='em2')
    return setup, base, edited, first, changed, g5, g6, observations


def _evaluate(evidence, index, **updates):
    inputs = list(evidence)
    inputs[index] = replace(inputs[index], **updates)
    return gate.evaluate(*inputs)


def _by_id(result, check_id):
    return next(row for row in result['checks'] if row['id'] == check_id)


def test_complete_layout_parasitic_and_desktop_evidence(evidence):
    result = gate.evaluate(*evidence)
    assert result['status'] == 'pass'
    assert result['layout_ids'] == ('gds1', 'gds2')
    assert result['run_ids'] == ('drc1', 'lvs1', 'drc2', 'lvs2', 'em1', 'em2', 'g5', 'g6')
    assert set(result['observation_artifacts']) == set(evidence[-1])
    assert len(result['checks']) == 9 + len(evidence[-1])
    assert _by_id(result, 'g8.changed_sampled_passivity')['value'] == pytest.approx(0.11)


@pytest.mark.parametrize('index,name', list(enumerate(
    ('baseline_layout', 'changed_layout', 'baseline_extraction', 'changed_extraction', 'g5_coupling', 'g6_fields'), 1)))
def test_missing_physical_evidence_blocks(evidence, index, name):
    inputs = list(evidence)
    inputs[index] = None
    assert gate.evaluate(*inputs) == {'status': 'blocked', 'missing_evidence': (name,)}


@pytest.mark.parametrize('name', [
    'native_browser_download', 'geometry_edit_invalidation', 'field_alignment_fixed_scale_phase_and_exploded_view',
    'bias_edit_staleness_and_native_causality', 'runtime_reconnect',
])
def test_missing_desktop_observations_block(evidence, name):
    *inputs, observations = evidence
    del observations[name]
    assert gate.evaluate(*inputs, observations) == {'status': 'blocked', 'missing_evidence': (name,)}


@pytest.mark.parametrize('index,updates,check_id', [
    (1, {'drc_violation_count': 1}, 'baseline_drc'),
    (2, {'strict_lvs_match': False}, 'changed_lvs'),
    (2, {'native_complete': False}, 'changed_drc'),
    (3, {'native_complete': False}, 'baseline_extraction'),
    (4, {'native_complete': False}, 'changed_extraction'),
    (5, {'status': 'fail'}, 'g5_coupling'),
    (6, {'status': 'fail'}, 'g6_fields'),
])
def test_individual_failures_fail_gate(evidence, index, updates, check_id):
    result = _evaluate(evidence, index, **updates)
    assert result['status'] == 'fail'
    assert _by_id(result, f'g8.{check_id}')['status'] == 'fail'


@pytest.mark.parametrize('index,name', [(5, 'g5_coupling'), (6, 'g6_fields')])
def test_upstream_block_remains_blocked(evidence, index, name):
    result = _evaluate(evidence, index, status='blocked')
    assert result['status'] == 'blocked'
    assert _by_id(result, f'g8.{name}')['status'] == 'blocked'


def test_observed_desktop_failure_fails_gate(evidence):
    *inputs, observations = evidence
    name = 'native_browser_download'
    observations[name] = replace(observations[name], passed=False)
    result = gate.evaluate(*inputs, observations)
    assert result['status'] == 'fail'
    assert _by_id(result, f'g8.{name}')['status'] == 'fail'


@pytest.mark.parametrize('index,updates,message', [
    (0, {'changed_geometry_revision': 'geom1'}, 'distinct geometry revisions'),
    (0, {'changed_parameter_value': 8.}, 'distinct geometry revisions'),
    (0, {'frequency_hz': float('inf')}, 'distinct geometry revisions'),
    (2, {'parameter_value': 8.}, 'declared geometry edit'),
    (2, {'drc_violation_count': -1}, 'violation count'),
    (2, {'drc_violation_count': False}, 'violation count'),
    (2, {'artifact_id': 'gds1'}, 'distinct layout artifacts'),
    (4, {'run_id': 'em1'}, 'distinct layout artifacts'),
    (4, {'layout_artifact_id': 'gds1'}, 'declared ordered port'),
    (4, {'geometry_revision': 'geom1'}, 'declared ordered port'),
    (4, {'extraction_setup_id': 'other-mesh-policy'}, 'frozen solver and extraction settings'),
    (5, {'geometry_revision': 'geom1'}, 'changed extraction or geometry'),
    (6, {'extraction_run_id': 'em1'}, 'changed extraction or geometry'),
    (6, {'frequency_hz': 49e9}, 'walkthrough frequency'),
    (6, {'receipt_id': 'g5'}, 'distinct layout artifacts'),
    (6, {'status': 'waived'}, 'Unknown g6_fields'),
])
def test_rejects_malformed_or_stale_physical_bindings(evidence, index, updates, message):
    with pytest.raises(ValueError, match=message):
        _evaluate(evidence, index, **updates)


def test_ports_require_order_and_qualified_terminal_identifiers(evidence):
    setup = evidence[0]
    with pytest.raises(ValueError, match='ordered port'):
        _evaluate(evidence, 4, ports=setup.ports[::-1])
    with pytest.raises(ValueError, match='distinct circuit terminal pairs'):
        _evaluate(evidence, 0, ports=(*setup.ports[:-1], replace(setup.ports[-1], return_terminal='node3')))
    with pytest.raises(ValueError, match='explicit reference planes'):
        _evaluate(evidence, 0, ports=(*setup.ports[:-1], replace(setup.ports[-1], reference_plane='')))


@pytest.mark.parametrize('updates,message', [
    ({'frequencies_hz': np.array([50e9, 49e9, 51e9])}, 'ascending frequency grid'),
    ({'frequencies_hz': np.array([49e9, 50e9, 52e9])}, 'same extracted frequency grid'),
    ({'frequencies_hz': np.array([49e9, 50e9, np.nan])}, 'ascending frequency grid'),
    ({'scattering': np.zeros((3, 4, 3))}, 'full complex four-port'),
    ({'scattering': np.full((3, 4, 4), complex(0, np.inf))}, 'finite complex'),
])
def test_refuses_malformed_or_mismatched_networks(evidence, updates, message):
    with pytest.raises(ValueError, match=message):
        _evaluate(evidence, 4, **updates)


def test_identical_network_cannot_evidence_parasitic_change(evidence):
    result = _evaluate(evidence, 4, scattering=evidence[3].scattering.copy())
    assert result['status'] == 'fail'
    assert _by_id(result, 'g8.changed_parasitics')['status'] == 'fail'


def test_full_matrix_passivity_catches_active_combination(evidence):
    # Each column has power 0.36, but all four coherent columns give sigma = 1.2.
    result = _evaluate(evidence, 4, scattering=np.full((3, 4, 4), 0.3j))
    assert result['status'] == 'fail'
    assert _by_id(result, 'g8.changed_sampled_passivity')['value'] == pytest.approx(1.2)


def test_walkthrough_requires_exact_frequency_support(evidence):
    setup, base, changed, first, second, g5, g6, observations = evidence
    result = gate.evaluate(replace(setup, frequency_hz=50.5e9), base, changed, first, second,
                           replace(g5, frequency_hz=50.5e9), replace(g6, frequency_hz=50.5e9), observations)
    assert result['status'] == 'fail'
    for case in ('baseline', 'changed'):
        assert _by_id(result, f'g8.{case}_sampled_passivity')['status'] == 'fail'


@pytest.mark.parametrize('name,updates', [
    ('geometry_edit_invalidation', {'subject_id': 'em1'}),
    ('field_alignment_fixed_scale_phase_and_exploded_view', {'subject_id': 'geom2'}),
    ('native_browser_download', {'artifact_id': ''}),
    ('import_reload_associations', {'project_id': 'other'}),
])
def test_stale_or_unreferenced_observations_are_refused(evidence, name, updates):
    *inputs, observations = evidence
    observations[name] = replace(observations[name], **updates)
    with pytest.raises(ValueError, match=name):
        gate.evaluate(*inputs, observations)


def test_unknown_desktop_observation_is_refused(evidence):
    *inputs, observations = evidence
    observations['extra-observation'] = observations['amp1_internals']
    with pytest.raises(ValueError, match='Unexpected'):
        gate.evaluate(*inputs, observations)
