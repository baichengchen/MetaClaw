"""Synthetic portable records: no PDK, raw-file authentication or native launch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import process_geometry, process_evidence as evidence
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_whitebox import fixture, projection


def supplied():
    source=rfdesign.create_project()
    for i in range(7):
        result=rfdesign.apply_transaction(source,{'expected_revision_id':source['revision']['design_revision_id'],
            'idempotency_key':'fixture_edit_'+str(i),'operations':[{'op':'set_parameter','scope':'instance',
            'entity_id':'pa_ch_00','parameter':'footprint_width','value':{'value':(301+i)*1e-6,'unit':'m'}}]})
        assert result['status']=='applied';source=result['project']
    _,s=fixture(source);geometry=projection(source,s)
    binding=process_geometry.make_binding(source,geometry['artifact_id'],['pa_ch_00'])
    bound=rfdesign.apply_transaction(source,{'expected_revision_id':'rev_0008','idempotency_key':'fixture_inspection',
        'operations':[{'op':'bind_process_geometry','binding':binding}]})['project']
    rules={'schema':'metahz.ihp-process-rule-result/1','plan_id':'synthetic_rules',
        'source_binding':dict(evidence._source(source),artifact_id=geometry['artifact_id'],component_id='pa_ch_00'),
        'rule_set':'main_core','tables':['main'],'physical_qualified':False,'fabrication_ready':False,
        'full_signoff':False,'excluded':deepcopy(evidence.RULE_EXCLUSIONS),
        'execution_status':'PROCESS_COMPLETED','rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE',
        'violation_count':0,'category_counts':{'TEST.a':0},'category_descriptions':{'TEST.a':'Synthetic example'},
        'raw_refs':{'report':'unavailable/report','log':'unavailable/log','execution':'unavailable/execution'}}
    entry=evidence.make_entry(source,geometry,components=[{'component_id':'pa_ch_00','extractions':[],
        'process_rules':[rules]}],controls=[{'geometry_artifact_id':'synthetic_control','component_id':'pa_ch_00',
        'relationship':'negative_control','reference':'separate-control/result.yaml','included':False}])
    bundle=rfdesign.export_bundle(bound,process_geometry_artifacts={geometry['artifact_id']:geometry},
        process_geometry_evidence={geometry['artifact_id']:entry})
    return bundle


def test_historical8_private9_offline_without_raw_access_or_launch(monkeypatch):
    bundle=supplied()
    def forbidden(*args,**kwargs):raise AssertionError('Offline import must not read raw paths')
    monkeypatch.setattr(Path,'open',forbidden)
    reopened=rfdesign.reopen_bundle(bundle)
    assert not has_errors(reopened['issues'])
    assert reopened['project']['revision']['design_revision_id']=='rev_0009'
    item=reopened['process_geometry_evidence']['test_geometry']
    assert item['source_binding']['design_revision_id']=='rev_0008'
    assert item['verification']==evidence.VERIFICATION
    assert not reopened['verification']['solver_executed']
    assert reopened['evaluations']==[] and item['physical_qualified'] is False


@pytest.mark.parametrize('mutation',[
    lambda b:b['process_geometry_evidence']['test_geometry']['source_binding'].update(design_revision_id='rev_0009'),
    lambda b:b['process_geometry_evidence']['test_geometry'].update(geometry_artifact_id='synthetic_control'),
    lambda b:b['process_geometry_evidence']['test_geometry']['verification'].update(execution_authenticated=True),
    lambda b:b['process_geometry_evidence']['test_geometry'].update(physical_qualified=True),
    lambda b:b['process_geometry_evidence']['test_geometry']['controls'][0].update(included=True),
    lambda b:b['process_geometry_evidence']['test_geometry']['controls'][0].update(geometry_artifact_id='test_geometry'),
    lambda b:b['process_geometry_evidence']['test_geometry']['components'][0]['process_rules'][0]['source_binding'].update(artifact_id='synthetic_control'),
    lambda b:b['process_geometry_evidence']['test_geometry']['components'][0]['process_rules'][0].update(full_signoff=True),
    lambda b:b['process_geometry_evidence']['test_geometry']['components'][0]['process_rules'][0].update(violation_count=True),
    lambda b:b['process_geometry_evidence']['test_geometry']['components'][0]['process_rules'][0]['category_counts'].update({'TEST.a':1}),
    lambda b:b['process_geometry_evidence']['test_geometry']['source_input']['overrides'].clear(),
    lambda b:b['process_geometry_artifacts']['test_geometry']['masters']['test_master']['polygons'][0]['outer_m'][0].__setitem__(0,2e-6),
])
def test_modified_binding_masks_controls_or_claims_fail_closed(mutation):
    bundle=supplied();mutation(bundle)
    reopened=rfdesign.reopen_bundle(bundle)
    assert has_errors(reopened['issues']) and reopened['process_geometry_evidence']=={}


def test_physical_edit_cannot_reuse_historical_evidence():
    bundle=supplied();project=bundle['project']
    edited=rfdesign.apply_transaction(project,{'expected_revision_id':'rev_0009','idempotency_key':'later_physical',
        'operations':[{'op':'set_parameter','scope':'instance','entity_id':'pa_ch_00','parameter':'footprint_width',
        'value':{'value':310e-6,'unit':'m'}}]})['project']
    with pytest.raises(ValueError,match='stale'):
        rfdesign.export_bundle(edited,process_geometry_artifacts=bundle['process_geometry_artifacts'],
            process_geometry_evidence=bundle['process_geometry_evidence'])


def test_old_bundles_still_reopen_and_empty_map_is_optional():
    bundle=rfdesign.export_bundle(rfdesign.create_project())
    assert 'process_geometry_evidence' not in bundle
    assert rfdesign.reopen_bundle(bundle)['process_geometry_evidence']=={}


def test_local_scope_does_not_admit_other_attempt_or_body_claim():
    request={'request_id':'r','attempt_id':'a','nonce':'n','profile_id':'p','geometry_artifact_id':'g',
        'component_id':'pc_ch_00','top_cell':'TOP','dbu_um':.001,'source_binding':{'design_revision_id':'rev_0008'}}
    binding={k:v for k,v in request.items() if k!='source_binding'};binding['source_revision_id']='rev_0008'
    observation={'schema':evidence.LOCAL_SCHEMAS[0],'request_binding':binding,'device_count':48,
        'expected_topology_observed':True,'physical_qualified':False,'external_ground_connected':False}
    evidence.validate_local_observation(observation,request)
    for change in ({'external_ground_connected':True},{'device_count':True}):
        with pytest.raises(ValueError):evidence.validate_local_observation(dict(observation,**change),request)
    observation['request_binding']['attempt_id']='other'
    with pytest.raises(ValueError,match='attempt'):evidence.validate_local_observation(observation,request)
