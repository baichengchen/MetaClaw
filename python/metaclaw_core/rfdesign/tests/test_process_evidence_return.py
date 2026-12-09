"""Portable recorded local return predicates; these tests do not execute native tools."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import process_evidence as subject


def sample():
    request=dict(request_id='new_r',attempt_id='new_a',nonce='new_n',profile_id='profile',
        geometry_artifact_id='return12',component_id='pc_ch_00',top_cell='TOP',dbu_um=.001,
        source_binding={'design_revision_id':'rev_0008'})
    binding={k:v for k,v in request.items() if k!='source_binding'};binding['source_revision_id']='rev_0008'
    branch=dict(request_binding=binding,baseline_request_binding=dict(binding,request_id='old_r',
        attempt_id='old_a',nonce='old_n',geometry_artifact_id='branch11'),device_count=48,diagnostics=[],
        rf_node_merge=False,physical_qualified=False,body_access_verified=False,external_ground_connected=False)
    support={'status':'FULL_POLYGON_SINGLE_NATIVE_NET','net_ids':['saved.c0.n14']}
    record={k:deepcopy(branch[k]) for k in ('request_binding','baseline_request_binding','device_count',
        'diagnostics','rf_node_merge','physical_qualified','body_access_verified','external_ground_connected')}
    record.update(schema='metahz.phase-local-return-join-observation/1',diagnostic_open=False,
        scope=subject.RETURN_SCOPE,sheet_and_wire_support=[{'after':deepcopy(support)},{'after':deepcopy(support)}],
        new_wire_support=[support],**{k:True for k in subject.RETURN_PREDICATES})
    return record,request


def test_recorded_local_union_does_not_promote_physical_return():
    record,request=sample();before=deepcopy(record)
    subject.validate_local_observation(record,request)
    assert record==before and not record['external_ground_connected']


@pytest.mark.parametrize('change',[
    lambda r:r.update(diagnostic_open=True),lambda r:r.update(diagnostic_open=0),
    lambda r:r['request_binding'].update(attempt_id='other'),
    lambda r:r['baseline_request_binding'].update(source_revision_id='rev_0009'),
    lambda r:r['baseline_request_binding'].update(geometry_artifact_id='return12'),
    lambda r:r.update(expected_partition_observed=False),
    lambda r:r.update(separate_native_body_net_preserved=1),
    lambda r:r.update(full_original_native_polygons_preserved=False),
    lambda r:r.update(diagnostics=[{'code':'PARTITION_CHANGED'}]),
    lambda r:r.update(new_wire_support=[]),
    lambda r:r['new_wire_support'][0].update(net_ids=['saved.c0.other']),
    lambda r:r['sheet_and_wire_support'][0]['after'].update(status='PARTIAL'),
    lambda r:r['sheet_and_wire_support'][0]['after'].update(net_ids=[7]),
    lambda r:r.update(device_count=47),lambda r:r.update(physical_qualified=True),
    lambda r:r.update(external_ground_connected=True),lambda r:r.update(body_access_verified=True),
    lambda r:r.update(scope='Physical ground qualified'),lambda r:r.update(unexpected='field'),
])
def test_stale_contradictory_or_promoted_return_observation_is_rejected(change):
    record,request=sample();change(record)
    with pytest.raises((ValueError,TypeError)):subject.validate_local_observation(record,request)


def test_failed_return_record_stays_failed():
    record,request=sample();record.update(expected_topology_observed=False,
        separate_native_body_net_preserved=False,diagnostics=[{'code':'BODY_PARTITION_CHANGED'}])
    subject.validate_local_observation(record,request)
    assert record['expected_topology_observed'] is False


def test_optional_actual_return12_native_observation():
    path=Path(__file__).resolve().parents[4]/'research/artifacts/rfic_channel00_20261003T205137965874Z/codesign-08-20261004T054933138824Z/phase-return-join-readback-12/positive-summary.yaml'
    if not path.is_file():pytest.skip('Retained actual return12 unavailable in source-only checkout')
    record=yaml_io.read_yaml(path);binding=record['request_binding']
    request={k:v for k,v in binding.items() if k!='source_revision_id'}
    request['source_binding']={'design_revision_id':binding['source_revision_id']}
    subject.validate_local_observation(record,request)
