"""Portable branch observations: synthetic contract checks, no native launch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import process_evidence as subject


def sample():
    request=dict(request_id='new_r',attempt_id='new_a',nonce='new_n',profile_id='profile',
        geometry_artifact_id='branch11',component_id='pc_ch_00',top_cell='TOP',dbu_um=.001,
        source_binding={'design_revision_id':'rev_0008'})
    binding={k:v for k,v in request.items() if k!='source_binding'};binding['source_revision_id']='rev_0008'
    baseline=dict(binding,request_id='old_r',attempt_id='old_a',nonce='old_n',geometry_artifact_id='branch10')
    record=dict(schema='metahz.phase-delay-branch-observation/1',request_binding=binding,
        baseline_request_binding=baseline,control=None,device_count=48,
        supports=[{'operation':'synthetic_stack','source_same_native_net':True,'expected':True}],diagnostics=[],
        rf_node_merge=False,physical_qualified=False,body_access_verified=False,external_ground_connected=False,
        scope=subject.BRANCH_SCOPE,**{k:True for k in subject.BRANCH_PREDICATES})
    return record,request


def test_bound_recorded_branch_assertion_is_not_raw_execution_authentication():
    record,request=sample();before=deepcopy(record)
    subject.validate_local_observation(record,request)
    assert record==before and not subject.VERIFICATION['execution_authenticated']
    assert not record['physical_qualified'] and not record['rf_node_merge']


@pytest.mark.parametrize('change',[
    lambda r:r['request_binding'].update(attempt_id='wrong'),
    lambda r:r['baseline_request_binding'].update(source_revision_id='rev_0009'),
    lambda r:r['baseline_request_binding'].update(component_id='pc_ch_01'),
    lambda r:r['baseline_request_binding'].update(geometry_artifact_id='branch11'),
    lambda r:r.update(control='input_pair_open'),
    lambda r:r.update(primitive_inventory_preserved=1),
    lambda r:r.pop('terminal_statuses_preserved'),
    lambda r:r.update(expected_partition_observed=False),
    lambda r:r.update(diagnostics=[{'reason':'MISSING_SUPPORT'}]),
    lambda r:r['supports'][0].update(expected='true'),
    lambda r:r.update(rf_node_merge=True),
    lambda r:r.update(body_access_verified=True),
    lambda r:r.update(external_ground_connected=True),
    lambda r:r.update(physical_qualified=True),
    lambda r:r.update(scope='Full physically qualified RF circuit'),
    lambda r:r.update(schema='metahz.phase-delay-branch-observation/2'),
])
def test_mismatched_binding_control_boolean_or_scope_fails_closed(change):
    record,request=sample();change(record)
    with pytest.raises((ValueError,TypeError)):subject.validate_local_observation(record,request)


def test_recorded_failure_remains_a_failure_without_changing_scope():
    record,request=sample();record.update(expected_topology_observed=False,expected_partition_observed=False,
                                        diagnostics=[{'reason':'PARTITION_MISMATCH'}])
    subject.validate_local_observation(record,request)
    assert not record['expected_topology_observed']


def test_optional_actual_branch11_record_admits_exact_retained_binding():
    repo=Path(__file__).resolve().parents[4]
    path=repo/'research/artifacts/rfic_channel00_20261003T205137965874Z/codesign-08-20261004T054933138824Z/phase-delay-branch-readback-11/positive-summary.yaml'
    if not path.is_file():pytest.skip('Retained branch11 native readback unavailable in source-only checkout')
    record=yaml_io.read_yaml(path);binding=record['request_binding']
    request={k:v for k,v in binding.items() if k!='source_revision_id'}
    request['source_binding']={'design_revision_id':binding['source_revision_id']}
    subject.validate_local_observation(record,request)
    assert record['device_count']==48 and record['expected_topology_observed'] is True
