"""Portable bus assertions only; synthetic transport cases never execute a solver."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import process_evidence as subject


def sample(schema):
    request=dict(request_id='new_r',attempt_id='new_a',nonce='new_n',profile_id='profile',
        geometry_artifact_id='new_geometry',component_id='pc_ch_00',top_cell='TOP',dbu_um=.001,
        source_binding={'design_revision_id':'rev_0008'})
    binding={k:v for k,v in request.items() if k!='source_binding'};binding['source_revision_id']='rev_0008'
    extra,scope=subject.BUS_SCOPES[schema]
    support={'status':'FULL_POLYGON_SINGLE_NATIVE_NET','net_ids':['synthetic.n1']}
    record=dict(schema=schema,request_binding=binding,baseline_request_binding=dict(binding,
        request_id='old_r',attempt_id='old_a',nonce='old_n',geometry_artifact_id='old_geometry'),
        diagnostic_open=False,device_count=48,source_rail_support=[deepcopy(support),deepcopy(support)],
        new_wire_support=[deepcopy(support)],diagnostics=[],scope=scope,rf_node_merge=False,
        physical_qualified=False,body_access_verified=False,external_ground_connected=False,
        **{key:True for key in subject.BUS_COMMON_PREDICATES+extra})
    if schema=='metahz.phase-sel-stem-observation/1':
        record['selector_terminal_support']=[deepcopy(support) for _ in range(4)]
    return record,request


@pytest.mark.parametrize('schema',subject.BUS_SCOPES)
def test_scoped_positive_and_failed_observations_never_promote(schema):
    record,request=sample(schema);before=deepcopy(record)
    subject.validate_local_observation(record,request)
    assert record==before and record['physical_qualified'] is False
    record.update(expected_topology_observed=False,expected_partition_observed=False,
        diagnostics=[{'code':'PARTITION_CHANGED'}])
    subject.validate_local_observation(record,request)
    assert record['expected_topology_observed'] is False


@pytest.mark.parametrize('schema',subject.BUS_SCOPES)
@pytest.mark.parametrize('mutation',[
    lambda r:r.update(diagnostic_open=True),lambda r:r.update(diagnostic_open=0),
    lambda r:r['request_binding'].update(attempt_id='different'),
    lambda r:r['baseline_request_binding'].update(source_revision_id='rev_9999'),
    lambda r:r['baseline_request_binding'].update(geometry_artifact_id='new_geometry'),
    lambda r:r.update(expected_partition_observed=False),lambda r:r.update(separate_native_body_net_preserved=1),
    lambda r:r.update(source_rail_support=[]),lambda r:r.update(new_wire_support=[]),
    lambda r:r['source_rail_support'][0].update(status='PARTIAL'),
    lambda r:r['new_wire_support'][0].update(net_ids=['other']),
    lambda r:r['new_wire_support'][0].update(net_ids=['']),
    lambda r:r['new_wire_support'][0].update(net_ids=[5]),
    lambda r:r.update(device_count=47),lambda r:r.update(diagnostics=[{'code':'UNRESOLVED'}]),
    lambda r:r.update(physical_qualified=True),lambda r:r.update(body_access_verified=True),
    lambda r:r.update(external_ground_connected=True),lambda r:r.update(rf_node_merge=True),
    lambda r:r.update(scope='RF qualified'),lambda r:r.update(extra='unrecognized'),
])
def test_contradictory_stale_control_or_promoted_bus_is_rejected(schema,mutation):
    record,request=sample(schema);mutation(record)
    with pytest.raises((ValueError,TypeError)):subject.validate_local_observation(record,request)


@pytest.mark.parametrize('schema',subject.BUS_SCOPES)
def test_each_stage_specific_predicate_is_required_and_typed(schema):
    original,request=sample(schema)
    for key in subject.BUS_SCOPES[schema][0]:
        for value in (None,1,False):
            record=deepcopy(original);record[key]=value
            with pytest.raises(ValueError):subject.validate_local_observation(record,request)
        record=deepcopy(original);del record[key]
        with pytest.raises(ValueError):subject.validate_local_observation(record,request)


def test_output_pair_keeps_inherited_input_pair_explicit_without_promoting_controls():
    record,request=sample('metahz.phase-sel-output-pair-observation/1')
    assert record['prior_selector_input_pair_preserved'] is True
    subject.validate_local_observation(record,request)
    # A recorded failed positive remains inspectable; a gap-control verdict must
    # not be relabeled as the portable positive observation.
    record.update(prior_selector_input_pair_preserved=False,expected_topology_observed=False,
        diagnostics=[{'code':'PRIOR_SELECTOR_INPUT_PAIR_CHANGED'}])
    subject.validate_local_observation(record,request)
    record.update(diagnostic_open=True,selector_pair_same_saved_net=False,expected_topology_observed=True)
    with pytest.raises(ValueError,match='controls'):
        subject.validate_local_observation(record,request)


@pytest.mark.parametrize('mutation',[
    lambda r:r.pop('selector_terminal_support'),
    lambda r:r['selector_terminal_support'].pop(),
    lambda r:r['selector_terminal_support'].append(deepcopy(r['selector_terminal_support'][0])),
    lambda r:r['selector_terminal_support'][3].update(status='PARTIAL'),
    lambda r:r['selector_terminal_support'][3].update(net_ids=['split_pair']),
    lambda r:r['selector_terminal_support'][3].update(net_ids=[]),
    lambda r:r['new_wire_support'].append(deepcopy(r['new_wire_support'][0])),
    lambda r:r.update(selector_pair_same_saved_net=True),
    lambda r:r.update(source_selector_pairs_preserved=False),
    lambda r:r.update(gate_outputs_separate_from_selector=False),
    lambda r:r.update(selector_all_four_same_saved_net=False),
])
def test_stem_requires_all_four_finite_terminals_and_exact_positive_wire(mutation):
    record,request=sample('metahz.phase-sel-stem-observation/1');mutation(record)
    with pytest.raises((ValueError,TypeError)):
        subject.validate_local_observation(record,request)


def test_stem_split_control_cannot_be_promoted_to_positive_union():
    record,request=sample('metahz.phase-sel-stem-observation/1')
    record.update(diagnostic_open=True,selector_all_four_same_saved_net=False)
    for row in record['selector_terminal_support'][2:]:row['net_ids']=['split_pair']
    record['source_rail_support'][1]['net_ids']=['split_pair']
    record['new_wire_support'].append({'status':'FULL_POLYGON_SINGLE_NATIVE_NET','net_ids':['split_pair']})
    with pytest.raises(ValueError,match='controls'):
        subject.validate_local_observation(record,request)


def test_optional_actual_retained_bus_observations():
    repo=Path(__file__).resolve().parents[4];pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual local evidence not present in source-only checkout')
    root=Path(pointer.read_text().strip());found=0
    for path in root.glob('phase-*-readback-*/positive-summary.yaml'):
        record=yaml_io.read_yaml(path)
        if record.get('schema') not in subject.BUS_SCOPES:continue
        binding=record['request_binding'];request={k:v for k,v in binding.items() if k!='source_revision_id'}
        request['source_binding']={'design_revision_id':binding['source_revision_id']}
        subject.validate_local_observation(record,request);found+=1
    if not found:pytest.skip('Actual bus observations unavailable')
