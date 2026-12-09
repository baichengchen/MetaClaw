"""Synthetic import records only: no extractor/native engine dispatch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core.rfdesign import extraction_evidence as evidence
from metaclaw_core import yaml_io


def record(root):
    (root/'raw').mkdir(exist_ok=True)
    (root/'raw/netlist.txt').write_text('SYNTHETIC_ADAPTER_TEST: fixed raw output\n',encoding='utf-8')
    request={'request_id':'request_fixture','attempt_id':'attempt_fixture','nonce':'nonce_fixture',
        'profile_id':'profile_fixture','source_binding':{'project_id':'project_fixture','design_id':'design_fixture',
            'design_revision_id':'rev_0008','architecture':'monolithic_on_die'},
        'geometry_artifact_id':'process_fixture','component_id':'pa_ch_00','top_cell':'PA_FIXTURE','dbu_um':.001}
    result={'schema':evidence.SCHEMA,**deepcopy(request),
        'execution':{'status':'completed','exit_code':0,'producer':'SYNTHETIC_ADAPTER_TEST'},
        'recognition':{'status':'incomplete'},'comparison':{'status':'mismatch'},
        'process_rules':{'status':'not_requested'},
        'raw_artifacts':[{'path':'raw/netlist.txt','role':'extracted_netlist','media_type':'text/plain'},
                         {'path':'execution.yaml','role':'execution_receipt','media_type':'application/yaml'}],
        'devices':[],'nets':[],'regions':[],'reduction_map':[],
        'diagnostics':[{'code':'SYNTHETIC_INCOMPLETE','message':'Fixture only; no geometry recognition.'}],
        'physical_qualified':False,'rf_qualified':False}
    yaml_io.write_yaml(root/'execution.yaml',{**deepcopy(request),'producer':'SYNTHETIC_ADAPTER_TEST','status':'COLLECTED','exit_code':0})
    return request,result


def test_completed_mismatch_is_inspectable_without_physical_promotion(tmp_path):
    request,result=record(tmp_path)
    checked=evidence.inspect_result(result,request=request,artifact_root=tmp_path)
    assert checked['record']['execution']['status']=='completed'
    assert checked['record']['comparison']['status']=='mismatch'
    assert checked['evidence_class']=='synthetic_adapter_test'
    assert checked['execution_attestation']=='not_established_by_file_inspection'
    assert checked['physical_qualified'] is checked['rf_qualified'] is False
    assert checked['raw_members'][0]['size_bytes']>0
    assert 'size_bytes' not in result['raw_artifacts'][0]


@pytest.mark.parametrize('key,value', [('request_id','other'),('attempt_id','other'),('nonce','other'),
    ('profile_id','other'),('geometry_artifact_id','other'),('component_id','pc_ch_00'),('top_cell','OTHER'),('dbu_um',.01)])
def test_every_frozen_binding_mismatch_rejects(tmp_path,key,value):
    request,result=record(tmp_path);result[key]=value
    with pytest.raises(ValueError,match='binding'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


@pytest.mark.parametrize('path',['../outside.txt','/outside.txt','C:/outside.txt','raw\\netlist.txt','raw/../netlist.txt','raw/missing.txt'])
def test_actual_contained_raw_members_required(tmp_path,path):
    request,result=record(tmp_path);result['raw_artifacts'][0]['path']=path
    with pytest.raises(ValueError):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


def test_false_success_empty_output_duplicates_and_nonfinite_reject(tmp_path):
    request,result=record(tmp_path)
    mutations=[lambda r:r.update(physical_qualified=True),
        lambda r:r['recognition'].update(status='complete'),
        lambda r:r.update(raw_artifacts=[]),
        lambda r:r['execution'].update(status='cancelled'),
        lambda r:r['raw_artifacts'][0].update(size_bytes=0),
        lambda r:r.update(nets=[{'id':'n1'},{'id':'n1'}]),
        lambda r:r.update(devices=[{'id':'d1','parameter':float('nan')}])]
    for mutate in mutations:
        invalid=deepcopy(result);mutate(invalid)
        with pytest.raises(ValueError):evidence.inspect_result(invalid,request=request,artifact_root=tmp_path)


def test_missing_output_never_becomes_zero_devices_success(tmp_path):
    request,result=record(tmp_path)
    (tmp_path/'raw/netlist.txt').unlink()
    with pytest.raises(ValueError,match='Missing'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


def test_actual_receipt_nonce_and_terminal_references_are_checked(tmp_path):
    request,result=record(tmp_path)
    receipt=yaml_io.read_yaml(tmp_path/'execution.yaml');receipt['nonce']='other_attempt'
    yaml_io.write_yaml(tmp_path/'execution.yaml',receipt,overwrite=True)
    with pytest.raises(ValueError,match='receipt'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)
    result['devices']=[{'id':'c0.d1','family':'npn13G2','name':'Q1','parameters':[],
        'terminals':[{'role':'B','net_id':'missing'}],'raw_locator':{'geometry_support':'unavailable_in_this_exporter'}}]
    with pytest.raises(ValueError,match='unknown net'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


def test_unknown_units_are_retained_only_as_explicit_incomplete_observations(tmp_path):
    request,result=record(tmp_path)
    result['devices']=[{'id':'c0.d1','family':'unmapped','name':'D1',
        'terminals':[{'role':'A','net_id':'c0.n1'}],
        'parameters':[{'name':'X','value':1.,'unit':'unknown','unit_authority':None}],
        'raw_locator':{'geometry_support':'unavailable_in_this_exporter'}}]
    result['nets']=[{'id':'c0.n1','name':'N1','circuit_id':'c0'}]
    result['diagnostics']=[{'code':'UNMAPPED_PARAMETER_UNIT','device_id':'c0.d1','parameter':'X'},
                           {'code':'UNMAPPED_DEVICE_FAMILY','device_id':'c0.d1','family':'unmapped'}]
    assert evidence.inspect_result(result,request=request,artifact_root=tmp_path)['record']['devices']==result['devices']
    result['recognition']['status']='complete'
    with pytest.raises(ValueError,match='units'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)
    result['recognition']['status']='incomplete';result['diagnostics']=[]
    with pytest.raises(ValueError,match='units'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


def test_receipt_alone_is_not_raw_extractor_output(tmp_path):
    request,result=record(tmp_path);result['raw_artifacts']=result['raw_artifacts'][1:]
    with pytest.raises(ValueError,match='raw output'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


def test_null_terminal_requires_its_own_diagnostic_and_region_must_exist(tmp_path):
    request,result=record(tmp_path)
    result['devices']=[{'id':'c0.d1','family':'npn13G2','name':'Q1','parameters':[],
        'terminals':[{'role':'B','net_id':None}], 'raw_locator':{}}]
    with pytest.raises(ValueError,match='explicit diagnostic'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)
    result['diagnostics'].append({'code':'UNCONNECTED_RECOGNIZED_TERMINAL','device_id':'c0.d1','role':'B'})
    assert evidence.inspect_result(result,request=request,artifact_root=tmp_path)['record']['recognition']['status']=='incomplete'
    result['devices'][0]['terminals'][0]['region_id']='absent'
    with pytest.raises(ValueError,match='unknown region'):evidence.inspect_result(result,request=request,artifact_root=tmp_path)


def test_actual_prepared_process_fixture_binding_retains_distinct_architecture(tmp_path):
    # Actual prepared request only; output/receipt remain explicitly synthetic.
    root=Path(__file__).resolve().parents[4]
    prepared=yaml_io.read_yaml(root/'research/artifacts/rfic-engineering-v4-20261002/engine/attempts-03/ihp_cmim_c0_complete_v1/request.yaml')
    _,result=record(tmp_path)
    result.update({key:deepcopy(prepared[key]) for key in evidence.BINDING_FIELDS})
    yaml_io.write_yaml(tmp_path/'execution.yaml',{**{key:prepared[key] for key in evidence.BINDING_FIELDS},
        'producer':'SYNTHETIC_ADAPTER_TEST','status':'COLLECTED','exit_code':0},overwrite=True)
    checked=evidence.inspect_result(result,request=prepared,artifact_root=tmp_path)
    assert checked['record']['source_binding']['architecture']=='process_fixture'
    assert not checked['physical_qualified']
    prepared['context']['mode']='channel'
    with pytest.raises(ValueError,match='fixture context'):
        evidence.inspect_result(result,request=prepared,artifact_root=tmp_path)
