"""Actual owned geometry/Flask consumer, with labeled synthetic extraction only.

Reuses retained PCell polygons; neither geometry generation nor native extraction
is dispatched. The synthetic request/receipt files test transport, not physics.
"""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from flask import Flask
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.tests.test_extraction_evidence import record
from simulation.rfic_array_service import RficArrayService
from simulation.rfic_routes import register_rfic_routes

OWNER='extraction-consumer-test'
DESIGN='design_monolithic_on_die'


@pytest.fixture
def retained_job(tmp_path,monkeypatch):
    # Owner decision A8: bounded stand-in of the archived worker inputs.
    retained=Path(__file__).resolve().parent/'fixtures/rfic_process_geometry_standin/worker-03-routing'
    captured=yaml_io.read_yaml(retained/'request.yaml',max_bytes=16*1024**2)
    project=captured['project'];root=tmp_path/'rfic-array4x4'
    service=RficArrayService(root);service.readiness(OWNER)
    for key,entry in sorted(project['idempotency'].items(),key=lambda pair:pair[1]['result_revision_id']):
        revision=service.design(DESIGN,OWNER)['project']['revision']['design_revision_id']
        assert service.transact(DESIGN,{'expected_revision_id':revision,'idempotency_key':key,
            'operations':entry['operations']},OWNER)['status']=='applied'
    assert service.design(DESIGN,OWNER)['project']==project
    yaml_io.write_yaml(root/'geometry-worker.yaml',captured['geometry_engine'])
    monkeypatch.setattr('threading.Thread.start',lambda self:None)
    request={'revision_id':project['revision']['design_revision_id'],'idempotency_key':'geometry-fixture',
        'component_ids':[i['id'] for i in project['design']['instances'] if i['id'].startswith(('pa_','pc_'))],
        'z_translation_m':captured['geometry']['z_translation_m']}
    run_id=service.submit_process_geometry(DESIGN,request,OWNER)['job_id']
    target=root/run_id/'geometry';target.mkdir()
    (target/'project.json').write_text(json.dumps(project),encoding='utf-8')
    for filename in ('geometry-projection.json','routing-audit.json'):
        value=json.loads((retained/'geometry'/filename).read_text())
        value['artifact_id']='process_'+run_id
        (target/filename).write_text(json.dumps(value),encoding='utf-8')
    output=yaml_io.read_yaml(retained/'result.yaml');output['job_id']=run_id
    output['result']['artifact_id']='process_'+run_id
    yaml_io.write_yaml(root/run_id/'result.yaml',output)
    row=service._owned(run_id,OWNER);service.store.save(dict(row.job,status='success'),OWNER);service.active.clear()
    principal={'id':OWNER};app=Flask(__name__)
    register_rfic_routes(app,runtime_dir=tmp_path,principal_getter=lambda:principal['id'])
    return service,run_id,target,project,app.test_client(),principal


def attach(target,project,run_id):
    directory=target/'extractions/attempt_fixture';directory.mkdir(parents=True)
    request,result=record(directory)
    request.update(source_binding={'project_id':project['project_id'],'design_id':project['design_id'],
        'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture']},
        geometry_artifact_id='process_'+run_id)
    result.update(deepcopy(request))
    yaml_io.write_yaml(directory/'request.yaml',request)
    yaml_io.write_yaml(directory/'result.yaml',result)
    yaml_io.write_yaml(directory/'execution.yaml',{**request,'producer':'SYNTHETIC_ADAPTER_TEST',
        'status':'COLLECTED','exit_code':0},overwrite=True)
    return directory


def test_existing_route_observes_sidecar_without_overwriting_routing_or_promoting(retained_job):
    service,run_id,target,project,client,principal=retained_job
    url=f'/api/rfic/array4x4/process-geometries/{run_id}/routing-audit'
    response=client.get(url,headers={'Accept':'application/yaml'})
    assert response.status_code==200,response.text
    original=yaml_io.loads(response.text)
    assert original['device_extraction_evidence']['availability']=='unavailable'
    directory=attach(target,project,run_id)
    response=client.get(url,headers={'Accept':'application/yaml'})
    assert response.status_code==200,response.text
    admitted=yaml_io.loads(response.text)
    assert {k:v for k,v in admitted.items() if k!='device_extraction_evidence'}=={
        k:v for k,v in original.items() if k!='device_extraction_evidence'}
    evidence=admitted['device_extraction_evidence'];attempt=evidence['attempts'][0]
    assert evidence['current'] and evidence['availability']=='recorded'
    assert attempt['record']['comparison']['status']=='mismatch'
    assert attempt['evidence_class']=='synthetic_adapter_test'
    assert not attempt['physical_qualified'] and not attempt['rf_qualified']
    assert attempt['execution_attestation']=='not_established_by_file_inspection'
    principal['id']='another-owner'
    assert client.get(url,headers={'Accept':'application/yaml'}).status_code==404
    principal['id']=OWNER
    receipt=yaml_io.read_yaml(directory/'execution.yaml');receipt['nonce']='wrong_attempt'
    yaml_io.write_yaml(directory/'execution.yaml',receipt,overwrite=True)
    bad=yaml_io.loads(client.get(url,headers={'Accept':'application/yaml'}).text)
    assert bad['summary']==original['summary']
    assert bad['device_extraction_evidence']['availability']=='invalid'
    assert 'receipt' in bad['device_extraction_evidence']['attempts'][0]['message']


def test_binding_only_revision_current_but_actual_component_edit_stales(retained_job):
    service,run_id,target,project,client,principal=retained_job
    attach(target,project,run_id)
    revision=project['revision']['design_revision_id']
    bound=service.bind_process_geometry(run_id,{'expected_revision_id':revision,'idempotency_key':'bind-fixture'},OWNER)
    assert bound['status']=='applied'
    evidence=service.process_extraction_evidence(run_id,OWNER)
    assert evidence['current'] and evidence['current_design_revision_id']!=revision
    assert evidence['source_binding']['design_revision_id']==revision
    changed=service.transact(DESIGN,{'expected_revision_id':bound['new_revision_id'],'idempotency_key':'edit-fixture',
        'operations':[{'op':'set_parameter','scope':'master','entity_id':'master_amplifier_placeholder',
            'parameter':'footprint_width','value':{'value':.0009,'unit':'m'}}]},OWNER)
    assert changed['status']=='applied',changed
    evidence=service.process_extraction_evidence(run_id,OWNER)
    assert not evidence['current'] and evidence['attempts'][0]['availability']=='recorded'
    assert not evidence['attempts'][0]['current']


def test_current_native_observation_consumer_preserves_unavailable_body_scope(retained_job):
    from metaclaw_solvers.rfic_array.tests.test_extraction_native_integration import supplied_case,retained_result
    service,run_id,target,project,client,principal=retained_job
    case=supplied_case();request=case[0]
    request.update(source_binding={'project_id':project['project_id'],'design_id':project['design_id'],
        'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture']},
        geometry_artifact_id='process_'+run_id,component_id='pa_ch_00')
    for key in ('source_binding','geometry_artifact_id','component_id'):case[1][key]=deepcopy(request[key])
    directory=target/'extractions/attempt_fixture'
    result=retained_result(directory,case)
    yaml_io.write_yaml(directory/'request.yaml',request)
    yaml_io.write_yaml(directory/'result.yaml',result)
    url=f'/api/rfic/array4x4/process-geometries/{run_id}/routing-audit'
    response=client.get(url,headers={'Accept':'application/yaml'})
    assert response.status_code==200
    admitted=yaml_io.loads(response.text);attempt=admitted['device_extraction_evidence']['attempts'][0]
    assert attempt['availability']=='recorded',attempt
    assert attempt['native_observation_scope']['unavailable_query_ids']==['q1']
    assert all(e['status']=='UNAVAILABLE' for e in attempt['record']['geometry_interpretation']['associations'])
    assert attempt['record']['regions']==case[1]['regions']
    result['geometry_interpretation']['associations'][0]['status']='MAPPED'
    yaml_io.write_yaml(directory/'result.yaml',result,overwrite=True)
    invalid=yaml_io.loads(client.get(url,headers={'Accept':'application/yaml'}).text)
    assert invalid['summary']==admitted['summary']
    assert invalid['device_extraction_evidence']['availability']=='invalid'
