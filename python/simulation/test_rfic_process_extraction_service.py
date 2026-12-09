"""Owned extraction queue and retained association boundaries; synthetic IO only.

No worker, engine, PDK, device generation or native authority is exercised.
Native parsing itself remains covered by the canonical importer suites.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import os
import pytest
from flask import Flask
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import process_evidence
from metaclaw_core.rfdesign.tests.test_process_evidence_buses import sample
from simulation.rfic_array_service import RficArrayService
from simulation.rfic_service import RficNotFoundError
from simulation.rfic_routes import register_rfic_routes
from simulation.test_rfic_worker_cleanup import FakeProcess

OWNER='synthetic-extraction-owner';DESIGN='design_monolithic_on_die';SOURCE='123456abcdef'


def submission(key='extract-1'):
    return dict(source_geometry_job_id=SOURCE,revision_id='rev_0001',idempotency_key=key)


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    service=RficArrayService(tmp_path/'runtime')
    monkeypatch.setattr('simulation.rfic_array_service.threading.Thread.start',lambda self:None)
    project=service.design(DESIGN,OWNER)['project'];source=service.root/SOURCE;source.mkdir()
    geometry=tmp_path/'campaign/runtime-geometry'/SOURCE/'repair/geometry';geometry.mkdir(parents=True)
    for folder,member in [('native-prepared','extraction-plan.yaml'),('rules-prepared','process-rule-plan.yaml')]:
        (geometry.parent/folder).mkdir();yaml_io.write_yaml(geometry.parent/folder/member,{'synthetic':True})
    report=dict(schema='metahz.rfic-process-job-result/1',artifact_id='process_'+SOURCE,component_ids=['pc_ch_00'],
        physical_qualified=False,fabrication_ready=False,repair=dict(source_id='synthetic_source12',operation='input_bus',
        status='prepared_unverified',native_execution='not_dispatched',adopted=False))
    source_request={'job_id':SOURCE,'project':project,'geometry':{'repair':dict(source_id='synthetic_source12',operation='input_bus')}}
    yaml_io.write_yaml(source/'request.yaml',source_request)
    yaml_io.write_yaml(source/'result.yaml',{'job_id':SOURCE,'design_id':DESIGN,'design_revision_id':'rev_0001','result':report})
    preparation=dict(schema='metahz.phase-repair-preparation/1',status='prepared_unverified',native_execution='not_dispatched',
        candidate_artifact_id=report['artifact_id'],source_id='synthetic_source12',operation='input_bus',conductor_open=False,
        geometry_root=str(geometry),prepared_extraction=str(geometry.parent/'native-prepared'),
        prepared_process_rules=str(geometry.parent/'rules-prepared'))
    yaml_io.write_yaml(source/'repair-preparation.yaml',preparation)
    tree=dict(scope='windows_job_including_descendants',active_processes=0,root_exit_code=0,terminated_by_limit=0)
    source_job=dict(id=SOURCE,status='success',design_id=DESIGN,design_revision_id='rev_0001',job_kind='process_geometry',
        execution={'worker_completion_status':'stopped','process_tree':tree},submission={},created_at='SYNTHETIC',updated_at='SYNTHETIC')
    service.store.create(dict(source_job,status='queued',execution={}),OWNER)
    claimed=service.store.claim(SOURCE,service.worker_id,os.getpid())
    assert claimed is not None
    service.store.save(dict(claimed.job,status='success',execution=source_job['execution']),OWNER,
        lease_owner=service.worker_id,expected_version=claimed.version)
    engine=dict(campaign_ledger=str(tmp_path/'ledger'),authority_ref='synthetic_authority',
        extraction_profile_job=str(tmp_path/'profile'),geometry_engine=dict(python_executable='synthetic-python',python_paths=[],pdk_source='synthetic'))
    monkeypatch.setattr(service,'_process_extraction_engine',lambda:deepcopy(engine))
    monkeypatch.setattr(service,'_process_extraction_policy',lambda e:{'deadline':{'mode':'unbounded'}})
    monkeypatch.setattr(service,'_process_geometry_root',lambda run:geometry if run==SOURCE else pytest.fail('Unexpected source'))
    original=service._read_result
    monkeypatch.setattr(service,'_read_result',lambda run,job:deepcopy(report) if run==SOURCE else original(run,job))
    return service,project,source,geometry,report,preparation,engine


def test_closed_producer_captures_server_source_and_replays_single_job(prepared):
    service,project,source,geometry,report,preparation,engine=prepared
    job=service.submit_process_extraction(DESIGN,submission(),OWNER)
    request=yaml_io.read_yaml(service.root/job['job_id']/'request.yaml')
    assert request['project']==project and request['extraction_engine']==engine
    assert request['extraction']['source_geometry_root']==str(geometry)
    assert request['extraction']['source_result']==yaml_io.read_yaml(source/'result.yaml')
    assert request['extraction']['source_preparation']==preparation
    assert job['component_id']=='pc_ch_00' and job['job_kind']=='process_extraction'
    assert service.submit_process_extraction(DESIGN,submission(),OWNER)['job_id']==job['job_id']
    assert service.process_extractions(DESIGN,'another-owner')['extractions']==[]
    assert len(service.process_extractions(DESIGN,OWNER)['extractions'])==1
    with pytest.raises(RficNotFoundError):service.status(job['job_id'],'another-owner')
    service.cancel(job['job_id'],OWNER);service._run(job['job_id'],OWNER)
    assert service.status(job['job_id'],OWNER)['state']=='cancelled'
    with pytest.raises(ValueError,match='already has an extraction'):
        service.submit_process_extraction(DESIGN,submission('different-key'),OWNER)
    reopened=RficArrayService(service.root)
    monkey_engine=engine
    reopened._process_extraction_engine=lambda:monkey_engine
    reopened._process_extraction_policy=lambda e:{'deadline':{'mode':'unbounded'}}
    assert reopened.submit_process_extraction(DESIGN,submission(),OWNER)['job_id']==job['job_id']
    assert service.design(DESIGN,OWNER)['project']==project


@pytest.mark.parametrize('mutation',['client_path','client_verdict','unowned','wrong_revision','ordinary',
    'source_failed','source_unknown','child_alive','stale_project','changed_preparation','missing_plan','changed_witness'])
def test_invalid_sources_never_create_an_extraction(prepared,monkeypatch,mutation):
    service,project,source,geometry,report,prep,_=prepared;request=submission();owner=OWNER
    if mutation=='client_path':request['native_job']='C:/client-selected'
    elif mutation=='client_verdict':request['physical_qualified']=True
    elif mutation=='unowned':owner='unowned'
    elif mutation=='wrong_revision':request['revision_id']='rev_9999'
    elif mutation=='ordinary':report.pop('repair')
    elif mutation in ('source_failed','source_unknown','child_alive'):
        row=service._owned(SOURCE,OWNER);job=deepcopy(row.job)
        if mutation=='source_failed':
            # A failed source is a distinct immutable attempt, not a rewrite of
            # the completed positive source's terminal state.
            failed_id='fedcba654321';job.update(id=failed_id,status='queued')
            service.store.create(job,OWNER)
            claimed=service.store.claim(failed_id,service.worker_id,os.getpid())
            assert claimed is not None
            service.store.save(dict(claimed.job,status='error'),OWNER,
                lease_owner=service.worker_id,expected_version=claimed.version)
            request['source_geometry_job_id']=failed_id
        elif mutation=='source_unknown':job['execution']['worker_completion_status']='unknown'
        else:job['execution']['process_tree']['active_processes']=1
        if mutation!='source_failed':service.store.save(job,OWNER,expected_version=row.version)
    elif mutation=='stale_project':
        data=service._data();data['owners'][OWNER]['designs'][DESIGN]['current']['operating_state']['phase_bits'][0]=1;service._save(data)
    elif mutation=='changed_preparation':
        prep['candidate_artifact_id']='another';yaml_io.write_yaml(source/'repair-preparation.yaml',prep,overwrite=True)
    elif mutation=='missing_plan':(geometry.parent/'native-prepared/extraction-plan.yaml').unlink()
    else:monkeypatch.setattr(service,'_process_geometry_root',lambda run:(_ for _ in ()).throw(ValueError('Source witness changed')))
    with pytest.raises((ValueError,RuntimeError,RficNotFoundError,KeyError)):
        service.submit_process_extraction(DESIGN,request,owner)
    assert not any(row.job.get('job_kind')=='process_extraction' for row in service.store.recover())


def test_native_config_is_independent_of_missing_circuit_paths(tmp_path,monkeypatch):
    service=RficArrayService(tmp_path/'runtime');ledger=tmp_path/'ledger';profile=tmp_path/'profile'
    ledger.mkdir();profile.mkdir();(ledger/'ado.sqlite3').write_bytes(b'SYNTHETIC_NOT_OPENED')
    yaml_io.write_yaml(profile/'extraction-plan.yaml',{'synthetic':True})
    config=dict(campaign_ledger=str(ledger),authority_ref='synthetic',extraction_profile_job=str(profile),
        circuit_model_root='C:/absent-models',ngspice_executable='C:/absent-ngspice.exe')
    yaml_io.write_yaml(service.root/'learning-evaluation-worker.yaml',config)
    monkeypatch.setattr(service,'_geometry_engine',lambda **k:{'synthetic':True})
    assert set(service._process_extraction_engine())=={'campaign_ledger','authority_ref','extraction_profile_job','geometry_engine'}
    monkeypatch.setattr(service,'_process_extraction_policy',lambda e:{'deadline':{'mode':'unbounded'}})
    assert service.readiness(OWNER)['capabilities']['process_extraction']['ready'] is True


@pytest.mark.parametrize('mode,cancel',[('normal',False),('normal',True),('unknown',False)])
def test_actual_dispatch_module_policy_and_owned_cleanup(prepared,monkeypatch,mode,cancel):
    service,_,_,_,_,_,_=prepared;job=service.submit_process_extraction(DESIGN,submission(),OWNER)
    process=FakeProcess(mode,(lambda:service.cancel(job['job_id'],OWNER)) if cancel else None);commands=[]
    monkeypatch.setattr(service,'_worker_environment',lambda:{'PYTHONPATH':'synthetic'})
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda command,**kwargs:(commands.append((command,kwargs)),process)[1])
    prior=service._read_result
    monkeypatch.setattr(service,'_read_result',lambda run,row:{} if run==job['job_id'] else prior(run,row))
    service._run(job['job_id'],OWNER);state=service.status(job['job_id'],OWNER)
    assert commands[0][0][3]=='metaclaw_solvers.rfic_array.process_extraction_execution'
    assert commands[0][1]['max_memory_bytes']==2*1024**3
    assert state['execution']['execution_policy']['deadline']=={'mode':'unbounded'}
    assert state['execution']['execution_policy']['native_rf_dispatch'] is False
    assert state['state']==('cancelled' if cancel else 'failed' if mode=='unknown' else 'succeeded')
    if mode=='unknown':
        assert state['execution']['worker_completion_status']=='unknown'
        reopened=RficArrayService(service.root)
        assert reopened.status(job['job_id'],OWNER)['execution']['worker_completion_status']=='unknown'


def test_routes_use_same_owned_producer_and_closed_yaml(prepared,monkeypatch,tmp_path):
    service,*_=prepared
    monkeypatch.setattr('simulation.rfic_routes.RficArrayService',lambda *a,**k:service)
    app=Flask(__name__);register_rfic_routes(app,runtime_dir=tmp_path,principal_getter=lambda:OWNER)
    client=app.test_client();url='/api/rfic/array4x4/designs/'+DESIGN+'/process-extractions'
    headers={'Accept':'application/yaml','Content-Type':'application/yaml'}
    assert client.get(url,headers=headers).status_code==200
    response=client.post(url,data=yaml_io.dumps(submission()),headers=headers)
    assert response.status_code==202,response.text
    assert yaml_io.loads(response.text)['job_kind']=='process_extraction'
    assert client.post(url,data=yaml_io.dumps(dict(submission(),path='unowned')),headers=headers).status_code==400


@pytest.fixture
def collected(prepared,monkeypatch):
    service,project,source,geometry,source_report,_,engine=prepared
    job=service.submit_process_extraction(DESIGN,submission(),OWNER);run=job['job_id'];runtime=service.root/run
    campaign=geometry.parents[3];attempt=campaign/'runtime-extractions'/run;native=attempt/'native';native.mkdir(parents=True)
    pointer=dict(schema='metahz.runtime-process-extraction-pointer/1',job_id=run,source_geometry_job_id=SOURCE,
        source_artifact_id=source_report['artifact_id'],source_id='synthetic_source12',operation='input_bus',
        campaign_attempt=str(attempt),native_job=str(native),campaign_ledger=engine['campaign_ledger'],authority_ref=engine['authority_ref'])
    yaml_io.write_yaml(runtime/'extraction-pointer.yaml',pointer)
    tree=dict(scope='windows_job_including_descendants',active_processes=0,root_exit_code=0,terminated_by_limit=0)
    row=dict(id='synthetic_native_execution',family='static_device_extraction',status='process_completed',worker_completion_status='stopped',
        resources={'job_dir':str(native),'command':['SYNTHETIC_NOT_EXECUTED']})
    receipt={'ledger_receipt':row};yaml_io.write_yaml(native/'execution.yaml',receipt)
    stop=dict(execution_id=row['id'],job_dir=str(native),command=row['resources']['command'],
        root_pid=123,root_exit_code=0,process_tree=tree)
    yaml_io.write_yaml(native/'owned-process-stop.yaml',stop)
    local,q=sample('metahz.phase-common-rf-input-observation/1')
    binding={k:project[k] for k in ('project_id','design_id','architecture')};binding['design_revision_id']='rev_0001'
    q.update(source_binding=binding,geometry_artifact_id=source_report['artifact_id'],native_policy={},
        native_layer_declarations=[],context={},required_claims=[])
    local['request_binding']['geometry_artifact_id']=q['geometry_artifact_id']
    local['request_binding']['source_revision_id']='rev_0001';local['baseline_request_binding']['source_revision_id']='rev_0001'
    # Adapter parsing is mocked below; this is an explicitly synthetic shape
    # exercising production association checks, never a native execution claim.
    record=dict(schema='metahz.rfic-device-extraction-result/2',devices=[{'id':f'synthetic_{i}'} for i in range(48)],raw_artifacts=[],
        execution={'status':'completed','exit_code':0,'producer':'klayout_official_ihp'})
    yaml_io.write_yaml(native/'request.yaml',q);yaml_io.write_yaml(native/'result.yaml',record)
    yaml_io.write_yaml(attempt/'local-observation.yaml',local)
    result=dict(schema='metahz.rfic-process-extraction-job-result/1',job_id=run,source_geometry_job_id=SOURCE,
        source_artifact_id=source_report['artifact_id'],source_binding=dict(binding,component_id='pc_ch_00'),
        request=process_evidence.request_projection(q),record=record,local_observation=local,
        raw_members=[],rawrefs=[{'path':'request.yaml','role':'SYNTHETIC_CONTRACT_ONLY'}],
        physical_qualified=False,rf_qualified=False,adopted=False,execution_pointer=pointer,execution_receipt=receipt)
    yaml_io.write_yaml(runtime/'result.yaml',dict(job_id=run,design_id=DESIGN,design_revision_id='rev_0001',result=result))
    fake=SimpleNamespace(store=SimpleNamespace(get=lambda key:{'execution_root':str(campaign)}),snapshot=lambda:{'executions':[row]})
    monkeypatch.setattr('metaclaw_core.ado.campaign.CampaignLedger',lambda *a:fake)
    inspected=[]
    monkeypatch.setattr('simulation.rfic_array_service.extraction_evidence.inspect_result',
        lambda rec,**kw:(inspected.append((deepcopy(rec),kw)),{'record':rec,'physical_qualified':False})[1])
    claimed=service.store.claim(run,service.worker_id,os.getpid())
    assert claimed is not None
    service.store.save(dict(claimed.job,status='success'),OWNER,
        lease_owner=service.worker_id,expected_version=claimed.version)
    service.active.discard(run)
    return prepared,run,result,native,inspected


def test_result_reopens_actual_associated_files_and_preserves_stale_source(collected):
    prepared,run,result,native,inspected=collected;service,project,*_=prepared
    received=service.result(run,OWNER)
    assert received['record']==result['record'] and received['physical_qualified'] is False
    assert received['source_currency']['current'] is True and inspected[-1][1]['artifact_root']==native
    assert service.process_extractions(DESIGN,OWNER)['extractions'][0]['report']==received
    evidence=service.process_extraction_evidence(SOURCE,OWNER)
    assert evidence['availability']=='recorded' and evidence['attempts'][0]['job_id']==run
    assert evidence['attempts'][0]['local_observation']==result['local_observation']
    data=service._data();data['owners'][OWNER]['designs'][DESIGN]['current']['operating_state']['state_revision']+=1;service._save(data)
    assert service.result(run,OWNER)['source_currency']['current'] is False
    assert service.result(SOURCE,OWNER)['repair']['native_execution']=='not_dispatched'


@pytest.mark.parametrize('mutation',['source_artifact','promoted','raw_record','local_predicate','pointer',
    'missing_native','child_alive','wrong_stop_command','unmatched_receipt','changed_capture'])
def test_result_tampering_cannot_promote_or_swap_native_attempt(collected,mutation):
    prepared,run,result,native,_=collected;service,*_=prepared;runtime=service.root/run
    output=yaml_io.read_yaml(runtime/'result.yaml')
    if mutation=='source_artifact':output['result']['source_artifact_id']='different'
    elif mutation=='promoted':output['result']['physical_qualified']=True
    elif mutation=='raw_record':output['result']['record']['devices']=[]
    elif mutation=='local_predicate':output['result']['local_observation']['expected_topology_observed']=False
    elif mutation=='pointer':
        pointer=yaml_io.read_yaml(runtime/'extraction-pointer.yaml');pointer['native_job']='C:/unowned'
        yaml_io.write_yaml(runtime/'extraction-pointer.yaml',pointer,overwrite=True)
    elif mutation=='missing_native':(native/'result.yaml').unlink()
    elif mutation in ('child_alive','wrong_stop_command'):
        stop=yaml_io.read_yaml(native/'owned-process-stop.yaml')
        if mutation=='child_alive':stop['process_tree']['active_processes']=1
        else:stop['command']=['another']
        yaml_io.write_yaml(native/'owned-process-stop.yaml',stop,overwrite=True)
    elif mutation=='unmatched_receipt':
        receipt=yaml_io.read_yaml(native/'execution.yaml');receipt['ledger_receipt']['id']='another'
        yaml_io.write_yaml(native/'execution.yaml',receipt,overwrite=True)
    else:
        captured=yaml_io.read_yaml(runtime/'request.yaml');captured['extraction']['source_artifact_id']='another'
        yaml_io.write_yaml(runtime/'request.yaml',captured,overwrite=True)
    yaml_io.write_yaml(runtime/'result.yaml',output,overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError)):service.result(run,OWNER)

# Diagnosed retries are synthetic queue tests: no native process is launched.
def stop_extraction(service, job_id, *, status='error', completion='stopped', children=0):
    claimed=service.store.claim(job_id,service.worker_id,os.getpid())
    assert claimed is not None
    execution={'worker_completion_status':completion,'process_tree':{
        'scope':'windows_job_including_descendants','active_processes':children,
        'root_exit_code':1,'terminated_by_limit':0}}
    service.store.save(dict(claimed.job,status=status,execution=execution,error='SYNTHETIC diagnosed failure'),
        OWNER,lease_owner=service.worker_id,expected_version=claimed.version)
    service.active.discard(job_id)


def retry_submission(job_id,key='diagnosed-retry'):
    return dict(submission(key),retry={'job_id':job_id,'diagnosis':'SYNTHETIC keyword-only caller defect',
        'change_description':'SYNTHETIC corrected caller; no native execution in this test'})


def test_failed_source_explicit_retry_preserves_attempt_and_replays_key(prepared):
    service,*_=prepared
    first=service.submit_process_extraction(DESIGN,submission(),OWNER)['job_id']
    stop_extraction(service,first)
    original=deepcopy(service.store.get(first).job)
    entry=service.process_extractions(DESIGN,OWNER)['extractions'][0]
    assert entry['source_geometry_job_id']==SOURCE
    assert entry['retry_eligibility']=={'ready':True,'reason':None}
    with pytest.raises(ValueError,match='diagnosed retry'):
        service.submit_process_extraction(DESIGN,submission('no-diagnosis'),OWNER)
    request=retry_submission(first)
    retry=service.submit_process_extraction(DESIGN,request,OWNER)['job_id']
    assert retry!=first
    assert service.store.get(first).job==original
    assert service.store.get(retry).job['submission']==request
    assert service.submit_process_extraction(DESIGN,request,OWNER)['job_id']==retry
    assert all(not item['retry_eligibility']['ready'] for item in service.process_extractions(DESIGN,OWNER)['extractions'])
    stop_extraction(service,retry)
    with pytest.raises(ValueError,match='latest'):
        service.submit_process_extraction(DESIGN,retry_submission(first,'old-predecessor'),OWNER)
    third=service.submit_process_extraction(DESIGN,retry_submission(retry,'third-diagnosed-attempt'),OWNER)
    assert third['job_id'] not in {first,retry}
    assert service.store.get(first).job==original


@pytest.mark.parametrize('mutation',['empty','whitespace','leading','too_long','non_string','extra','job_format',
    'unknown_predecessor','success','cancelled','unknown_cleanup','live_child','missing_tree','boolean_count',
    'stale_source','changed_witness','same_key'])
def test_diagnosed_retry_fail_closed(prepared,monkeypatch,mutation):
    service,*_=prepared
    first=service.submit_process_extraction(DESIGN,submission(),OWNER)['job_id']
    status='success' if mutation=='success' else 'cancelled' if mutation=='cancelled' else 'error'
    stop_extraction(service,first,status=status,completion='unknown' if mutation=='unknown_cleanup' else 'stopped',
        children=1 if mutation=='live_child' else 0)
    request=retry_submission(first)
    if mutation=='empty':request['retry']['diagnosis']=''
    elif mutation=='whitespace':request['retry']['change_description']='  '
    elif mutation=='leading':request['retry']['diagnosis']=' leading'
    elif mutation=='too_long':request['retry']['diagnosis']='x'*2001
    elif mutation=='non_string':request['retry']['change_description']=True
    elif mutation=='extra':request['retry']['native_command']='never'
    elif mutation=='job_format':request['retry']['job_id']='../outside'
    elif mutation=='unknown_predecessor':request['retry']['job_id']='abcdefabcdef'
    elif mutation in {'missing_tree','boolean_count'}:
        row=service.store.get(first);job=deepcopy(row.job)
        if mutation=='missing_tree':job['execution'].pop('process_tree')
        else:job['execution']['process_tree']['active_processes']=False
        service.store.save(job,OWNER,expected_version=row.version)
    elif mutation=='stale_source':
        data=service._data();data['owners'][OWNER]['designs'][DESIGN]['current']['operating_state']['state_revision']+=1;service._save(data)
    elif mutation=='changed_witness':
        monkeypatch.setattr(service,'_process_geometry_root',lambda run:(_ for _ in ()).throw(ValueError('Source witness changed')))
    elif mutation=='same_key':request['idempotency_key']='extract-1'
    before=[deepcopy(row.job) for row in service.store.recover()]
    with pytest.raises((ValueError,RuntimeError,RficNotFoundError)):
        service.submit_process_extraction(DESIGN,request,OWNER)
    assert [row.job for row in service.store.recover()]==before
    if mutation in {'cancelled','unknown_cleanup','live_child','missing_tree','boolean_count','stale_source','changed_witness'}:
        assert service.process_extractions(DESIGN,OWNER)['extractions'][0]['retry_eligibility']['ready'] is False


def test_retry_without_owned_predecessor_and_cross_owner_rejected(prepared):
    service,*_=prepared
    with pytest.raises(ValueError,match='not an owned'):
        service.submit_process_extraction(DESIGN,retry_submission('abcdefabcdef'),OWNER)
    first=service.submit_process_extraction(DESIGN,submission(),OWNER)['job_id'];stop_extraction(service,first)
    with pytest.raises(ValueError,match='not an owned'):
        service.submit_process_extraction(DESIGN,retry_submission(first),'another-owner')
    assert service.process_extractions(DESIGN,'another-owner')['extractions']==[]
