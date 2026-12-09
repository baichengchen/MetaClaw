"""Diagnostic tri-state at actual production assessors; synthetic observations."""
from copy import deepcopy
import json
import pytest
from metaclaw_solvers.rfic_array import amplifier_bias_access as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_bias_remote as fixtures

@pytest.fixture
def boundary():
    pair=lambda case:fixtures.native_pair(subject,case)
    return subject,pair,subject.assess_remote_native,subject.SOURCE,'remote'

@pytest.mark.parametrize('case',['positive','missing_topvia2','wire_gap'])
@pytest.mark.parametrize('defect',['missing_face','unavailable_face','empty_face','missing_pin','empty_pin','foreign_face'])
def test_missing_or_unavailable_association_is_null_after_valid_baseline(boundary,case,defect):
    subject,pair,assess,pin,kind=boundary
    a,b,r=pair(case)
    valid=assess(a,b,r)
    assert valid['expected_topology_observed'],valid
    assert valid['bias_face_same_saved_net'] is (case=='positive')
    if defect=='missing_face':del b['bias_observation']
    elif defect=='unavailable_face':b['bias_observation']['support_status']='UNKNOWN'
    elif defect=='empty_face':b['bias_observation']['full_pin_net_ids']=[]
    elif defect=='missing_pin':del b['pin_observations'][pin]
    elif defect=='empty_pin':b['pin_observations'][pin]['full_pin_net_ids']=[]
    else:b['bias_observation']['source_terminal']['id']='foreign_face'
    snapshot=deepcopy((a,b,r));value=assess(a,b,r)
    assert value['expected_topology_observed'] is False
    assert value['bias_face_same_saved_net'] is None,value
    assert value['diagnostics'] and value['diagnostics'][0]['code']=='BIAS_ACCESS_UNESTABLISHED'
    assert json.loads(json.dumps(value))['bias_face_same_saved_net'] is None
    assert (a,b,r)==snapshot
    assert all(value[k]==v for k,v in subject._claims().items())

@pytest.mark.parametrize('case',['positive','missing_topvia2','wire_gap'])
def test_measured_association_survives_later_missing_route_rejection(boundary,case):
    subject,pair,assess,pin,kind=boundary
    a,b,r=pair(case);valid=assess(a,b,r)
    assert valid['expected_topology_observed'],valid
    # This check is after the finite association assignment in all three readers.
    b['unavailable_conductor_symbols']=['metal5_con']
    value=assess(a,b,r)
    assert value['expected_topology_observed'] is False
    assert value['bias_face_same_saved_net'] is (case=='positive'),value

@pytest.mark.parametrize('case',['missing_topvia2','wire_gap'])
def test_observed_semantic_join_remains_true_and_control_rejected(boundary,case):
    subject,pair,assess,pin,kind=boundary
    a,b,r=pair(case);valid=assess(a,b,r)
    assert valid['expected_topology_observed'],valid
    assert valid['bias_face_same_saved_net'] is False
    net=b['pin_observations'][pin]['full_pin_net_ids'][0]
    b['bias_observation']['full_pin_net_ids']=[net]
    value=assess(a,b,r)
    assert value['expected_topology_observed'] is False
    assert value['bias_face_same_saved_net'] is True,value
    assert value['diagnostics'][0]['detail'].startswith('Branch partition differs outside declared unions:')

def test_remote_frame_failure_cannot_claim_a_split(boundary):
    subject,pair,assess,pin,kind=boundary
    a,b,r=pair('wire_gap');assert assess(a,b,r)['expected_topology_observed']
    r['version']='unknown_version'
    value=assess(a,b,r)
    assert value['expected_topology_observed'] is False
    assert value['bias_face_same_saved_net'] is None,value
