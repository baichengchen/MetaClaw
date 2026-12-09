"""Diagnostic fidelity at the actual assessment boundary; synthetic native inputs."""
from copy import deepcopy

import pytest
from metaclaw_solvers.rfic_array import amplifier_bias_access as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_bias_access as fixtures


@pytest.mark.parametrize('case', ['missing_topvia2', 'wire_gap'])
def test_unintended_join_is_reported_while_negative_stays_rejected(case):
    baseline, current, record = fixtures.native_pair(case)
    valid = subject.assess_native(baseline, current, record)
    assert valid['expected_topology_observed'], valid
    assert valid['bias_face_same_saved_net'] is False

    source_net = current['pin_observations'][subject.SOURCE]['full_pin_net_ids'][0]
    assert current['bias_observation']['full_pin_net_ids'] != [source_net]
    current['bias_observation']['full_pin_net_ids'] = [source_net]
    for row in current['route_observations']:
        if row['query']['expected_endpoint'] == subject.LANDING:
            row['support']['net_ids'] = [source_net]
    before = deepcopy((baseline, current, record))

    value = subject.assess_native(baseline, current, record)
    assert value['expected_topology_observed'] is False, value
    assert value['device_count'] == 11
    assert len(value['diagnostics']) == 1
    assert value['diagnostics'][0]['code'] == 'BIAS_ACCESS_UNESTABLISHED'
    assert value['diagnostics'][0]['detail'].startswith('Branch partition differs outside declared unions:')
    assert subject.LANDING in value['diagnostics'][0]['detail']
    # A failed causal control must report its observed join, not the initializer.
    assert value['bias_face_same_saved_net'] is True
    assert (baseline, current, record) == before
    for key, expected in subject._claims().items():
        assert value[key] == expected
