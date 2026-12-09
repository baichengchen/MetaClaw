"""Synthetic portable complement records; no raw files or native execution."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import process_evidence as subject
from metaclaw_core.rfdesign.tests.test_process_evidence_buses import sample as bus_sample


def sample():
    old,request=bus_sample('metahz.phase-sel-output-pair-observation/1')
    support={'status':'FULL_POLYGON_SINGLE_NATIVE_NET','net_ids':['synthetic.sel_n']}
    value=dict(schema='metahz.phase-sel-complement-observation/1',request_binding=old['request_binding'],
        baseline_request_binding=old['baseline_request_binding'],control=None,diagnostic_open=False,
        expected_endpoint_groups=[[0,1,2,3]],device_count=48,**{k:True for k in subject.COMPLEMENT_PREDICATES},
        source_rail_support=[deepcopy(support) for _ in range(4)],new_landing_support=[deepcopy(support) for _ in range(4)],
        new_wire_support=[deepcopy(support)],diagnostics=[],physical_qualified=False,body_access_verified=False,
        external_ground_connected=False,rf_node_merge=False,scope=subject.COMPLEMENT_SCOPE)
    return value,request


def test_recorded_positive_and_failed_observations_remain_unqualified():
    record,request=sample();before=deepcopy(record)
    subject.validate_local_observation(record,request);assert record==before
    record.update(expected_topology_observed=False,source_accesses_supported=False,diagnostics=[{'code':'PARTIAL'}])
    subject.validate_local_observation(record,request)
    assert record['physical_qualified'] is False


@pytest.mark.parametrize('mutation',[
    lambda r:r.update(control={'kind':'via1','index':0}),lambda r:r.update(diagnostic_open=True),
    lambda r:r.update(expected_endpoint_groups=[[0],[1,2,3]]),lambda r:r.update(expected_endpoint_groups=[[False,1,2,3]]),
    lambda r:r['request_binding'].update(attempt_id='wrong'),lambda r:r['baseline_request_binding'].update(profile_id='wrong'),
    lambda r:r['baseline_request_binding'].update(geometry_artifact_id='new_geometry'),
    lambda r:r['source_rail_support'].pop(),lambda r:r['new_landing_support'].pop(),lambda r:r.update(new_wire_support=[]),
    lambda r:r['new_landing_support'][0].update(status='PARTIAL'),lambda r:r['new_landing_support'][0].update(net_ids=['split']),
    lambda r:r['new_wire_support'][0].update(net_ids=['']),lambda r:r.update(prior_sel_bus_preserved_and_separate=False),
    lambda r:r.update(gate_outputs_separate_from_selector=False),lambda r:r.update(device_count=47),
    lambda r:r.update(physical_qualified=True),lambda r:r.update(rf_node_merge=True),lambda r:r.update(scope='RF qualified'),
    lambda r:r.update(extra='unrecognized'),
])
def test_control_relabeling_stale_sources_partial_support_and_promotions_rejected(mutation):
    record,request=sample();mutation(record)
    with pytest.raises((ValueError,TypeError)):subject.validate_local_observation(record,request)


@pytest.mark.parametrize('key',subject.COMPLEMENT_PREDICATES)
def test_each_predicate_is_mandatory_boolean_and_success_requires_true(key):
    record,request=sample()
    for value in (None,1,False):
        changed=deepcopy(record);changed[key]=value
        if key=='expected_topology_observed' and value is False:continue
        with pytest.raises(ValueError):subject.validate_local_observation(changed,request)
    del record[key]
    with pytest.raises(ValueError):subject.validate_local_observation(record,request)


def layered_sample():
    record,request=sample()
    record.update(edge_layers=['metal3','metal3','metal2'],new_via2_faces_and_controls_supported=True,
        new_via2_face_support=[{'endpoint_index':i,'lower_metal2':deepcopy(record['new_landing_support'][i]),
            'upper_metal3':deepcopy(record['new_landing_support'][i]),'cut_omitted':False,
            'expected_face_relation_observed':True} for i in range(4)])
    return record,request


def test_layered_complement_preserves_all_faces_and_legacy_absence():
    record,request=layered_sample();before=deepcopy(record)
    subject.validate_local_observation(record,request);assert record==before
    for key in ('edge_layers','new_via2_face_support','new_via2_faces_and_controls_supported'):del record[key]
    subject.validate_local_observation(record,request)


@pytest.mark.parametrize('mutate',[
    lambda r:r.pop('edge_layers'), lambda r:r.update(edge_layers=['metal3','metal2']),
    lambda r:r.update(edge_layers=['metal4','metal3','metal2']),
    lambda r:r.update(edge_layers=['metal2','metal2','metal2']),
    lambda r:r['new_via2_face_support'].pop(),
    lambda r:r['new_via2_face_support'][1].update(endpoint_index=0),
    lambda r:r['new_via2_face_support'][0].update(endpoint_index=False),
    lambda r:r['new_via2_face_support'][0].update(cut_omitted=True),
    lambda r:r['new_via2_face_support'][0].update(expected_face_relation_observed=False),
    lambda r:r['new_via2_face_support'][0]['lower_metal2'].update(status='PARTIAL'),
    lambda r:r['new_via2_face_support'][0]['upper_metal3'].update(status='PARTIAL'),
    lambda r:r['new_via2_face_support'][0]['upper_metal3'].update(net_ids=['other']),
    lambda r:r.update(new_via2_faces_and_controls_supported=1),
])
def test_layered_faces_cannot_be_dropped_reassigned_or_promoted(mutate):
    record,request=layered_sample();mutate(record)
    with pytest.raises(ValueError):subject.validate_local_observation(record,request)
