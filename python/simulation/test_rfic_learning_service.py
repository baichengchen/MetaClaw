"""Learning production job boundaries; synthetic fixtures never qualify a device."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from simulation.rfic_array_service import RficArrayService
from simulation.rfic_service import RficNotFoundError
from simulation import rfic_learning_worker as worker

OWNER = 'learning-test'
DESIGN = 'design_monolithic_on_die'


def request():
    return {'revision_id': 'rev_0001', 'idempotency_key': 'learning-1', 'component_id': 'C1',
        'seed': {'schema': 'metahz.learning-physical-seed/1', 'method_id': 'fixture',
                 'method_version': 'fixture', 'physical_qualified': False}}


def service(tmp_path, monkeypatch):
    instance = RficArrayService(tmp_path)
    monkeypatch.setattr('simulation.rfic_array_service.threading.Thread.start', lambda self: None)
    monkeypatch.setattr(instance, '_learning_engine', lambda: {'node_executable': 'server-node',
        'canonical_cli': 'server-cli', 'geometry_engine': {'python_executable': 'server-python',
        'python_paths': ['server-deps'], 'pdk_source': 'server-pdk'}})
    return instance


def publish_synthetic(instance, job, owner=OWNER):
    run_id = job['job_id'];row=instance._owned(run_id, owner)
    project=yaml_io.read_yaml(instance.root/run_id/'request.yaml')['project']
    binding={'project_id':project['project_id'],'design_id':DESIGN,'design_revision_id':'rev_0001',
        'architecture':project['architecture'],'job_id':run_id,'artifact_id':'learning_'+run_id,'component_id':'C1'}
    result={'schema':'metahz.learning-process-component/1','design_binding':binding,
        'seed':request()['seed'],'component_id':'C1','physical_qualified':False,
        'artifact_id':'learning_'+run_id,'native_status':'NOT_EXECUTED','scene':{'synthetic_test_only':True}}
    yaml_io.write_yaml(instance.root/run_id/'result.yaml',{'job_id':run_id,'design_id':DESIGN,
        'design_revision_id':'rev_0001','result':result})
    instance.store.save(dict(row.job,status='success'),owner,lease_owner=row.lease_owner)
    instance.active.discard(run_id)
    return result


def test_learning_uses_existing_owner_revision_idempotency_and_result_path(tmp_path, monkeypatch):
    instance=service(tmp_path,monkeypatch)
    job=instance.submit_learning_physical(DESIGN,request(),OWNER)
    assert job['job_kind']=='learning_physical' and job['component_id']=='C1'
    captured=yaml_io.read_yaml(tmp_path/job['job_id']/'request.yaml')
    assert captured['learning']=={'seed':request()['seed'],'component_id':'C1'}
    assert captured['learning_engine']['node_executable']=='server-node'
    assert instance.submit_learning_physical(DESIGN,request(),OWNER)['job_id']==job['job_id']
    with pytest.raises(ValueError,match='Idempotency'):
        instance.submit_learning_physical(DESIGN,dict(request(),component_id='C2'),OWNER)
    expected=publish_synthetic(instance,job)
    result=instance.result(job['job_id'],OWNER)
    assert result['design_binding']==expected['design_binding']
    assert result['physical_qualified'] is False
    assert instance.learning_physical_jobs(DESIGN,OWNER)['jobs'][0]['report']==result
    assert instance.learning_physical_jobs(DESIGN,'other-owner')['jobs']==[]
    with pytest.raises(RficNotFoundError):instance.result(job['job_id'],'other-owner')
    reopened=RficArrayService(tmp_path)
    assert reopened.result(job['job_id'],OWNER)==result


def test_learning_rejects_paths_qualification_and_stale_revision_before_admission(tmp_path, monkeypatch):
    instance=service(tmp_path,monkeypatch)
    bad=request();bad['node_executable']='caller-controlled'
    with pytest.raises(ValueError):instance.submit_learning_physical(DESIGN,bad,OWNER)
    bad=request();bad['seed']['physical_qualified']=True
    with pytest.raises(ValueError):instance.submit_learning_physical(DESIGN,bad,OWNER)
    with pytest.raises((ValueError,RuntimeError,RficNotFoundError)):
        instance.submit_learning_physical(DESIGN,dict(request(),revision_id='rev_9999'),OWNER)
    assert instance.list(OWNER)['jobs']==[]


@pytest.mark.parametrize('mutation',['revision','target','seed','qualified','native'])
def test_learning_result_rejects_wrong_source_or_promoted_claim(tmp_path,monkeypatch,mutation):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_physical(DESIGN,request(),OWNER)
    publish_synthetic(instance,job);path=tmp_path/job['job_id']/'result.yaml'
    record=yaml_io.read_yaml(path);result=record['result']
    if mutation=='revision':result['design_binding']['design_revision_id']='rev_0002'
    elif mutation=='target':result['component_id']='C2'
    elif mutation=='seed':result['seed']['method_version']='changed'
    elif mutation=='qualified':result['physical_qualified']=True
    else:result['native_status']='PASSED'
    yaml_io.write_yaml(path,record,overwrite=True)
    with pytest.raises(ValueError,match='captured seed'):instance.result(job['job_id'],OWNER)


def test_learning_queue_cancel_is_existing_durable_cancellation(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_physical(DESIGN,request(),OWNER)
    assert instance.cancel(job['job_id'],OWNER)['state']=='cancelling'
    # A queued cancelled job must stop before even choosing/importing a worker.
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:pytest.fail('Unexpected launch'))
    instance._run(job['job_id'],OWNER)
    assert instance.status(job['job_id'],OWNER)['state']=='cancelled'
    assert not instance.active


def test_canonical_transport_uses_only_server_paths_and_exact_output(tmp_path,monkeypatch):
    seed=request()['seed'];engine={'node_executable':'server-node','canonical_cli':'server-cli'}
    seen=[]
    def fake_run(command,**kwargs):
        seen.append(command)
        Path(command[-1]).write_text(json.dumps(seed),encoding='utf-8')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(worker.subprocess,'run',fake_run)
    assert worker.canonical_seed(tmp_path,seed,engine)==seed
    assert seen[0][:3]==['server-node','server-cli','validate-seed']
    assert yaml_io.read_yaml(tmp_path/'canonical-validation.yaml')['physical_qualified'] is False
    with pytest.raises(FileExistsError):worker.canonical_seed(tmp_path,seed,engine)


@pytest.mark.parametrize('failure',['exit','changed','missing'])
def test_canonical_failure_does_not_reach_geometry(tmp_path,monkeypatch,failure):
    def fake_run(command,**kwargs):
        if failure=='changed':Path(command[-1]).write_text('{}',encoding='utf-8')
        return SimpleNamespace(returncode=1 if failure=='exit' else 0)
    monkeypatch.setattr(worker.subprocess,'run',fake_run)
    with pytest.raises(ValueError):worker.canonical_seed(tmp_path,request()['seed'],
        {'node_executable':'server-node','canonical_cli':'server-cli'})
    assert not (tmp_path/'canonical-validation.yaml').exists()


def test_learning_collection_has_no_elapsed_deadline_but_existing_bounded_jobs_do(tmp_path):
    instance=RficArrayService(tmp_path)
    instance._check_collection_authority(False,None,None)
    with pytest.raises(TimeoutError):instance._check_collection_authority(False,None,0)


def test_learning_routes_use_existing_guarded_transport(tmp_path,monkeypatch):
    from flask import Flask
    from simulation.rfic_routes import register_rfic_routes
    monkeypatch.setattr(RficArrayService,'submit_learning_physical',
        lambda self,design,body,owner: {'job_id':'fixture','design_id':design,'owner':owner,'received':body})
    app=Flask(__name__)
    register_rfic_routes(app,runtime_dir=tmp_path,principal_getter=lambda:OWNER)
    client=app.test_client()
    response=client.post('/api/rfic/array4x4/designs/'+DESIGN+'/learning-physical',
        data=yaml_io.dumps(request()),headers={'Content-Type':'application/yaml','Accept':'application/yaml'})
    assert response.status_code==202
    assert yaml_io.loads(response.data.decode())['owner']==OWNER
    assert client.post('/api/rfic/array4x4/designs/'+DESIGN+'/learning-physical?path=x',
        data='{}',headers={'Content-Type':'application/yaml','Accept':'application/yaml'}).status_code==400


def evaluation_fixture(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch)
    monkeypatch.setattr(instance,'_learning_evaluation_engine',lambda:{'campaign_ledger':'server-ledger',
        'authority_ref':'server-authority','extraction_profile_job':'server-profile',
        'circuit_model_root':'server-models','ngspice_executable':'server-ngspice',
        'geometry_engine':{'python_executable':'server-python','python_paths':[],'pdk_source':'server-pdk'}})
    geometry=instance.submit_learning_physical(DESIGN,request(),OWNER)
    publish_synthetic(instance,geometry)
    body={'evaluation_kind':'device_circuit','idempotency_key':'evaluation-1'}
    return instance,geometry,body


def test_evaluation_captures_owned_source_and_server_paths(tmp_path,monkeypatch):
    instance,geometry,body=evaluation_fixture(tmp_path,monkeypatch)
    job=instance.submit_learning_evaluation(DESIGN,geometry['job_id'],body,OWNER)
    captured=yaml_io.read_yaml(tmp_path/job['job_id']/'request.yaml')
    assert captured['evaluation']['source_component_root']==str(tmp_path/geometry['job_id']/'physical')
    assert captured['evaluation']['source_artifact_id']=='learning_'+geometry['job_id']
    assert instance.submit_learning_evaluation(DESIGN,geometry['job_id'],body,OWNER)['job_id']==job['job_id']
    with pytest.raises(RficNotFoundError):instance.submit_learning_evaluation(DESIGN,geometry['job_id'],body,'foreign')
    with pytest.raises(ValueError):instance.submit_learning_evaluation(DESIGN,geometry['job_id'],dict(body,source_component_root='caller'),OWNER)
    assert instance.result(geometry['job_id'],OWNER)['native_status']=='NOT_EXECUTED'


def test_evaluation_cancelled_queue_never_launches(tmp_path,monkeypatch):
    instance,geometry,body=evaluation_fixture(tmp_path,monkeypatch)
    job=instance.submit_learning_evaluation(DESIGN,geometry['job_id'],body,OWNER)
    instance.cancel(job['job_id'],OWNER)
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:pytest.fail('Unexpected launch'))
    instance._run(job['job_id'],OWNER)
    assert instance.status(job['job_id'],OWNER)['state']=='cancelled'


@pytest.mark.parametrize('mutation',[None,'payload_source','outer_source','qualified'])
def test_evaluation_readback_binds_payload_and_preserves_geometry(tmp_path,monkeypatch,mutation):
    instance,geometry,body=evaluation_fixture(tmp_path,monkeypatch)
    job=instance.submit_learning_evaluation(DESIGN,geometry['job_id'],body,OWNER)
    captured=yaml_io.read_yaml(tmp_path/job['job_id']/'request.yaml');source=captured['evaluation']['source_result']
    # Synthetic transport fixture only, not native execution evidence.
    source['seed']['invocation']={}
    yaml_io.write_yaml(tmp_path/job['job_id']/'request.yaml',captured,overwrite=True)
    binding=source['design_binding']
    result={'schema':'metahz.learning-component-evaluation/1','job_id':job['job_id'],
        'evaluation_id':'evaluation_'+job['job_id'],'source_geometry_job_id':geometry['job_id'],
        'source_artifact_id':source['artifact_id'],'source_binding':{k:binding[k] for k in
        ('project_id','design_id','design_revision_id','architecture','component_id')},
        'source_method':{k:source['seed'][k] for k in ('method_id','method_version','invocation')},
        'evaluation_kind':'device_circuit','physical_qualified':False,'rf_qualified':False,
        'rawrefs':[{'path':'synthetic-receipt','role':'test_only'}],
        'payload':{'schema':'metahz.learning-cmim-circuit-result/1','design_binding':deepcopy(binding),
                   'artifact_id':source['artifact_id'],'physical_qualified':False}}
    if mutation=='payload_source':result['payload']['design_binding']['component_id']='C2'
    if mutation=='outer_source':result['source_geometry_job_id']='foreign'
    if mutation=='qualified':result['physical_qualified']=True
    yaml_io.write_yaml(tmp_path/job['job_id']/'result.yaml',{'job_id':job['job_id'],'design_id':DESIGN,
        'design_revision_id':'rev_0001','result':result})
    row=instance._owned(job['job_id'],OWNER)
    instance.store.save(dict(row.job,status='success'),OWNER,lease_owner=row.lease_owner)
    if mutation:
        with pytest.raises(ValueError):instance.result(job['job_id'],OWNER)
    else:
        actual=instance.result(job['job_id'],OWNER)
        assert actual['source_currency']['current'] is True
        assert instance.learning_evaluations(DESIGN,geometry['job_id'],OWNER)['evaluations'][0]['report']==actual
        original_design=instance.design
        def newer_design(*args,**kwargs):
            value=deepcopy(original_design(*args,**kwargs))
            value['project']['revision']['design_revision_id']='rev_0002'
            return value
        monkeypatch.setattr(instance,'design',newer_design)
        assert instance.result(job['job_id'],OWNER)['source_currency']=={
            'current':False,'source_revision_id':'rev_0001','current_revision_id':'rev_0002'}
    assert instance.result(geometry['job_id'],OWNER)['native_status']=='NOT_EXECUTED'


def test_evaluation_worker_cancel_after_child_exit_does_not_publish(tmp_path,monkeypatch):
    project={'design_id':DESIGN,'revision':{'design_revision_id':'rev_0001'}}
    yaml_io.write_yaml(tmp_path/'request.yaml',{'job_id':'123456abcdef','project':project,
        'evaluation':{},'evaluation_engine':{}})
    def stopped_child(command,**kwargs):
        Path(command[-1]).write_text('{}',encoding='utf-8')
        (tmp_path/'cancel.requested').touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(worker.subprocess,'run',stopped_child)
    assert worker.run(tmp_path) is None
    assert not (tmp_path/'result.yaml').exists()


def test_geometry_campaign_mode_preserves_canonical_request(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch)
    monkeypatch.setattr(instance,'_geometry_engine',lambda **k:{'python_executable':'python',
        'python_paths':[],'pdk_source':'pdk'})
    monkeypatch.setattr(instance,'_learning_evaluation_engine',lambda:{'campaign_ledger':'original-ledger',
        'authority_ref':'recorded-authority'})
    (tmp_path/'learning-evaluation-worker.yaml').write_text('server-config',encoding='utf-8')
    body={'revision_id':'rev_0001','component_ids':['pc_ch_00'],'z_translation_m':0,'idempotency_key':'geometry-1'}
    job=instance.submit_process_geometry(DESIGN,body,OWNER)
    root=tmp_path/job['job_id']
    assert set(yaml_io.read_yaml(root/'request.yaml'))=={'job_id','project','geometry','geometry_engine'}
    assert yaml_io.read_yaml(root/'geometry-execution.yaml')=={
        'campaign_ledger':'original-ledger','authority_ref':'recorded-authority'}


def test_geometry_without_campaign_config_keeps_legacy_submission(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch)
    monkeypatch.setattr(instance,'_geometry_engine',lambda **k:{'python_executable':'python',
        'python_paths':[],'pdk_source':'pdk'})
    body={'revision_id':'rev_0001','component_ids':['pc_ch_00'],'z_translation_m':0,'idempotency_key':'geometry-1'}
    job=instance.submit_process_geometry(DESIGN,body,OWNER)
    assert not (tmp_path/job['job_id']/'geometry-execution.yaml').exists()


def test_component_completion_captures_existing_ledger_and_does_not_reserve_old_ticket(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch)
    monkeypatch.setattr(instance,'_learning_evaluation_engine',lambda:{'campaign_ledger':str(tmp_path/'original-ledger'),
        'authority_ref':'recorded-authority'})
    monkeypatch.setattr(instance,'_native_ticket',lambda:pytest.fail('Old ticket must not reserve completion jobs'))
    (tmp_path/'learning-evaluation-worker.yaml').write_text('server-config',encoding='utf-8')
    campaign={'schema':'metahz.rfic-component-campaign/1','campaign_id':'synthetic',
        'component_id':'pa_ch_00','frequencies_hz':[60e9],'variable_steps':{'cq_ff':1},
        'initial_step':1,'objective':{},'constraints':[],
        'budget':{'max_candidates':1,'max_native_attempts':1,'wall_seconds':1}}
    body={'revision_id':'rev_0001','idempotency_key':'component-1','campaign':campaign}
    job=instance.submit_component_campaign(DESIGN,body,OWNER)
    captured=yaml_io.read_yaml(tmp_path/job['job_id']/'request.yaml')
    assert captured['native_reservation'] is None
    assert captured['completion_engine']=={'campaign_ledger':str(tmp_path/'original-ledger'),'authority_ref':'recorded-authority'}
    assert captured['campaign']['budget']==campaign['budget']
    instance.cancel(job['job_id'],OWNER)
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:pytest.fail('Cancelled'))
    instance._run(job['job_id'],OWNER)
    assert instance.status(job['job_id'],OWNER)['state']=='cancelled'
