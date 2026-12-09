"""Real importer/consumer/fixture bridge with explicitly synthetic observations."""
from copy import deepcopy
from decimal import Decimal
import pytest
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_solvers.rfic_array import extraction_fixtures as cmim, extraction_device_fixtures as device
from metaclaw_solvers.rfic_array.tests.test_extraction_native_integration import supplied_case,retained_result


def bound_case(family='cap_cmim',null_body=False):
    case=supplied_case(); request,raw,profile=case
    o=cmim.frozen_oracle(cmim.POSITIVE) if family=='cap_cmim' else device.frozen_oracle(device.fixture_id(family))
    revision=cmim.REVISION if family=='cap_cmim' else device.REVISION
    top='ihp_cmim_c0_fixture' if family=='cap_cmim' else o['top_cell']
    request.update(component_id=o['fixture_id'],geometry_artifact_id=o['fixture_id'],top_cell=top,required_families=[family])
    request['source_binding'].update(design_id=o['fixture_id'],design_revision_id=revision)
    for k in ('component_id','geometry_artifact_id','top_cell'):raw[k]=request[k]
    raw['circuits'][0]['name']=top
    if family!='cap_cmim':
        roles=profile['families'][family]['raw_terminals']
        raw['nets']=[{'id':'n'+str(i),'name':'test'+str(i),'circuit_id':'c0'} for i in range(len(roles))]
        raw['devices'][0].update(family=family,
            terminals=[{'role':r,'net_id':None if null_body and r==o['body_terminal'] else 'n'+str(i)} for i,r in enumerate(roles)],parameters=[])
        for name,unit in profile['families'][family]['parameter_units'].items():
            scale={'1':Decimal(1),'um':Decimal('1e-6'),'um^2':Decimal('1e-12')}[unit]
            val=Decimal(o['expected_parameters_si'].get(name,'0'))/scale
            raw['devices'][0]['parameters'].append({'name':name,'unit':unit,'value':float(val),'unit_authority':'SYNTHETIC_ADAPTER_TEST'})
        raw['regions']=[]; raw['terminal_observations']=[]
        for i,t in enumerate(raw['devices'][0]['terminals']):
            raw['terminal_observations'].append({'id':'q'+str(i),'device_id':'d1','terminal_role':t['role'],
                'net_id':t['net_id'],'circuit_id':'c0','occurrence_path':top,
                'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','dbu_um':.001,'query_status':'EMPTY_NATIVE_QUERY',
                'region_ids':[],'physical_open_inferred':False,'retrieval_method':'LayoutToNetlist.shapes_of_terminal','additional_transform':'IDENTITY'})
    else:
        for q in raw['terminal_observations']:q['occurrence_path']=top
        for r in raw['regions']:r['occurrence_path']=top
    return o,case


@pytest.mark.parametrize('family',['cap_cmim','npn13G2','rfnmos','rhigh'])
def test_current_importer_consumer_and_fixture_bridge(family,tmp_path):
    o,case=bound_case(family); result=retained_result(tmp_path,case)
    assert result['schema']==extraction_evidence.SCHEMA_V2
    evidence=extraction_evidence.inspect_result(result,request=case[0],artifact_root=tmp_path)
    assert evidence['evidence_class']=='synthetic_adapter_test'
    checked=cmim.evaluate_imported_result(o,result,request=case[0])
    assert checked['assertion']=='PASS' and not checked['physical_qualified']
    result['schema']=extraction_evidence.SCHEMA
    with pytest.raises(ValueError):cmim.evaluate_imported_result(o,result,request=case[0])


@pytest.mark.parametrize('family',['npn13G2','rfnmos','rhigh'])
def test_only_frozen_body_null_is_allowed_without_access_claim(family,tmp_path):
    o,case=bound_case(family,True); result=retained_result(tmp_path,case)
    extraction_evidence.inspect_result(result,request=case[0],artifact_root=tmp_path)
    checked=cmim.evaluate_imported_result(o,result,request=case[0])
    assert checked['assertion']=='PASS' and checked['body_access_qualified'] is False
    for alteration in ({'role':o['hard_terminal_distinct'][0]},{'device_id':'foreign_device'}):
        changed=deepcopy(result); diag=next(d for d in changed['diagnostics'] if d['code']=='UNCONNECTED_RECOGNIZED_TERMINAL');diag.update(alteration)
        assert cmim.evaluate_imported_result(o,changed,request=case[0])['assertion']=='FAIL'


def test_modern_mode_mutation_is_not_hidden_by_fixture_pass(tmp_path):
    o,case=bound_case(); result=retained_result(tmp_path,case)
    result['mode_observation']['observed']['options']['disable_tap_extraction']=True
    with pytest.raises(ValueError):cmim.evaluate_imported_result(o,result,request=case[0])


def test_cmim_native_body_limitation_does_not_fail_plate_inventory(tmp_path):
    # Actual native-05 emits this limitation for every exported family. The
    # two-terminal MIM oracle does not claim semiconductor/body qualification.
    o,case=bound_case(); result=retained_result(tmp_path,case)
    result['diagnostics'].append({'code':'NATIVE_DOMAIN_IDENTITY_UNAVAILABLE',
        'detail':'Terminal support queries do not establish semiconductor domain identity or body access'})
    checked=cmim.evaluate_imported_result(o,result,request=case[0])
    assert checked['assertion']=='PASS'
    assert checked['physical_qualified'] is False
    assert 'NATIVE_DOMAIN_IDENTITY_UNAVAILABLE' in checked['retained_scope_limitations']
    result['diagnostics'].append({'code':'UNCLASSIFIED_NATIVE_ERROR'})
    assert cmim.evaluate_imported_result(o,result,request=case[0])['assertion']=='FAIL'
