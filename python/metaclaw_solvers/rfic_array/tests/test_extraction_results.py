"""Synthetic parser negatives; these do not qualify the process extractor."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import extraction_results as importer, extraction_profile


@pytest.fixture
def case():
    request={'request_id':'req_fixture','attempt_id':'attempt_fixture','nonce':'fixture_nonce',
        'profile_id':'profile_fixture','source_revision_id':'fixture_v1',
        'source_binding':{'project_id':'fixture_project','design_id':'fixture_design',
                          'design_revision_id':'fixture_v1','architecture':'monolithic_on_die'},
        'geometry_artifact_id':'fixture_geometry','component_id':'fixture_cap',
        'top_cell':'fixture_top','dbu_um':.001,'required_families':['cap_cmim'],
        'context':{'mode':'process_fixture','parent_obligations':[]}}
    raw={key:deepcopy(request[key]) for key in importer.extraction_backend.IDENTITY_FIELDS}
    raw.update(schema='metahz.rfic-native-device-extraction/1',
        producer={'engine':'KLayout','version':'0.30.5','scope':'actual_geometry_derived_native_graph'},
        recognition_status='completed',comparison_status='not_run',process_rule_status='not_run',
        nets=[{'id':'n1','name':'PLUS','circuit_id':'c0'},{'id':'n2','name':'MINUS','circuit_id':'c0'}],
        regions=[],reduction_map=[],diagnostics=[{'code':'REGION_LOCATORS_UNAVAILABLE'}],
        devices=[{'id':'d1','family':'cap_cmim','name':'native_cap',
            'terminals':[{'role':'mim_top','net_id':'n1'},{'role':'mim_btm','net_id':'n2'}],
            'parameters':[{'name':name,'value':value,'unit':unit,'unit_authority':'synthetic_parser_fixture'}
                for name,value,unit in [('w',6.99,'um'),('l',6.99,'um'),('A',48.8601,'um^2'),('P',27.96,'um'),('m',1,'1')]],
            'raw_locator':{'circuit_id':'c0','device_id':1}}])
    return request,raw,{'families':deepcopy(extraction_profile.FAMILIES)}


def normalize(case):
    request,raw,profile=case
    return importer.normalize(request,raw,profile=profile,
        execution={'status':'completed','exit_code':0,'producer':'SYNTHETIC_ADAPTER_TEST'},raw_artifacts=[])


def test_native_parser_keeps_observation_and_comparison_separate(case):
    result=normalize(case)
    assert result['recognition']['status']=='complete'
    assert result['comparison']['status']=='not_requested'
    assert result['process_rules']['status']=='not_requested'
    assert result['devices']==case[1]['devices']
    assert not result['physical_qualified'] and not result['rf_qualified']


def test_negative_empty_observation_is_incomplete_not_missing(case):
    case[1]['devices']=[]
    result=normalize(case)
    assert result['recognition']['status']=='incomplete'
    assert result['devices']==[]
    assert result['diagnostics'][-1]['code']=='MANDATORY_FAMILY_NOT_RECOGNIZED'


@pytest.mark.parametrize('mutation,message',[
    (lambda r:r.update(nonce='another_attempt'),'identity differs'),
    (lambda r:r.update(devices=None),'absent native device'),
    (lambda r:r['devices'].append(deepcopy(r['devices'][0])),'duplicate native device'),
    (lambda r:r['devices'][0]['terminals'].pop(),'terminal order'),
    (lambda r:r['devices'][0]['terminals'].reverse(),'terminal order'),
    (lambda r:r['devices'][0]['terminals'][0].update(net_id='absent'),'absent observed net'),
    (lambda r:r['devices'][0]['parameters'][0].update(unit='m'),'unit differs'),
    (lambda r:r['devices'][0]['parameters'][0].update(value=True),'finite scalar'),
    (lambda r:r['devices'][0]['parameters'].append(deepcopy(r['devices'][0]['parameters'][0])),'parameter name'),
    (lambda r:r.update(comparison_status='match'),'cannot provide LVS'),
    (lambda r:r.update(reduction_map=[{'id':'hidden_merge'}]),'cannot admit device reductions')])
def test_importer_rejects_malformed_or_false_native_claim(case,mutation,message):
    mutation(case[1])
    with pytest.raises(ValueError,match=message):normalize(case)


def test_unknown_extra_device_preserved_without_qualified_recognition(case):
    device=deepcopy(case[1]['devices'][0]);device.update(id='d2',family='unmapped_device')
    case[1]['devices'].append(device)
    result=normalize(case)
    assert len(result['devices'])==2 and result['recognition']['status']=='incomplete'
    assert any(d['code']=='UNMAPPED_DEVICE_FAMILY' for d in result['diagnostics'])


def test_null_body_net_remains_observation_with_diagnostic(case):
    case[1]['devices'][0]['terminals'][0]['net_id']=None
    result=normalize(case)
    assert result['recognition']['status']=='incomplete'
    assert any(d['code']=='UNCONNECTED_RECOGNIZED_TERMINAL' for d in result['diagnostics'])


def test_failed_receipt_cannot_be_imported_as_empty_success(tmp_path):
    # Production consumer refuses before any raw record could stand in for a run.
    with pytest.raises(ValueError,match='missing'):
        importer.import_result(tmp_path,profile={})
