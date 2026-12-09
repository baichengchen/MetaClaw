"""Whole-filter queue transport tests; no process geometry or native execution."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from simulation.rfic_array_service import RficArrayService
from simulation.rfic_service import RficNotFoundError
from simulation import rfic_learning_worker as worker

OWNER='filter-test'
DESIGN='design_monolithic_on_die'


def request():
    return {'revision_id':'rev_0001','idempotency_key':'whole-filter-1',
        'seed':{'schema':'metahz.learning-physical-seed/1','method_id':'transport_fixture',
            'method_version':'fixture','physical_qualified':False,'process_binding':None}}


def service(tmp_path,monkeypatch):
    instance=RficArrayService(tmp_path)
    monkeypatch.setattr('simulation.rfic_array_service.threading.Thread.start',lambda self:None)
    monkeypatch.setattr(instance,'_learning_engine',lambda:{'node_executable':'server-node',
        'canonical_cli':'server-cli','geometry_engine':{'python_executable':'server-python',
            'python_paths':['server-deps'],'pdk_source':'server-pdk'}})
    return instance


def publish(instance,job):
    run_id=job['job_id'];row=instance._owned(run_id,OWNER)
    project=yaml_io.read_yaml(instance.root/run_id/'request.yaml')['project']
    binding={'project_id':project['project_id'],'design_id':DESIGN,'design_revision_id':'rev_0001',
        'architecture':project['architecture'],'job_id':run_id,
        'artifact_id':'learning_filter_'+run_id,'component_id':'filter_lp3'}
    result={'schema':'metahz.learning-process-filter/1','design_binding':binding,'seed':request()['seed'],
        'pdk_source':'server-pdk',
        'physical_qualified':False,'fabrication_ready':False,'electrical_netlist_executable':False,
        'native_status':'NOT_EXECUTED','rf_status':'BLOCKED_NO_ADMITTED_INDUCTOR_AND_COUPLED_MODEL',
        'scene':{'synthetic_transport_fixture_only':True}}
    root=instance.root/run_id;physical=root/'physical';physical.mkdir()
    for name,value in [('filter.json',result),('scene.json',result['scene']),('seed.json',result['seed'])]:
        (physical/name).write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    (root/'seed-canonical.json').write_text(json.dumps(result['seed'],allow_nan=False),encoding='utf-8')
    yaml_io.write_yaml(root/'geometry-generation.yaml',{'schema':'metahz.learning-geometry-generation/1',
        'exit_code':0,'result':'physical/filter.json','physical_qualified':False,
        'command':['server-python','-B','-m','metaclaw_solvers.rfic_array.learning_filter',
            '--request',str(root/'request.yaml'),'--seed',str(root/'seed-canonical.json'),'--out',str(physical)]})
    yaml_io.write_yaml(instance.root/run_id/'result.yaml',{'job_id':run_id,'design_id':DESIGN,
        'design_revision_id':'rev_0001','result':result})
    instance.store.save(dict(row.job,status='success'),OWNER,lease_owner=row.lease_owner)
    instance.active.discard(run_id)
    return result


def test_whole_filter_has_fixed_source_existing_queue_and_exact_report_envelope(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch)
    job=instance.submit_learning_filter(DESIGN,request(),OWNER)
    assert job['job_kind']=='learning_filter' and job['component_id']=='filter_lp3'
    captured=yaml_io.read_yaml(tmp_path/job['job_id']/'request.yaml')
    assert captured['learning_filter']=={'seed':request()['seed'],'component_id':'filter_lp3'}
    assert set(captured)=={'project','job_id','learning_filter','learning_engine'}
    assert instance.submit_learning_filter(DESIGN,request(),OWNER)['job_id']==job['job_id']
    changed=deepcopy(request());changed['seed']['method_version']='changed'
    with pytest.raises(ValueError,match='Idempotency'):instance.submit_learning_filter(DESIGN,changed,OWNER)
    source=publish(instance,job);report=instance.result(job['job_id'],OWNER)
    assert set(report)-set(source)=={'job_id','result_id','design_id','design_revision_id','source_currency'}
    assert {k:report[k] for k in source}==source
    assert report['source_currency']['current'] is True
    assert instance.status(job['job_id'],OWNER)['result_ids']==['result_'+job['job_id']]
    assert instance.learning_filter_jobs(DESIGN,OWNER)['jobs'][0]['report']==report
    assert instance.learning_physical_jobs(DESIGN,OWNER)['jobs']==[]
    assert instance.learning_filter_jobs(DESIGN,'foreign')['jobs']==[]
    assert RficArrayService(tmp_path).result(job['job_id'],OWNER)==report
    with pytest.raises(RficNotFoundError):instance.result(job['job_id'],'foreign')


@pytest.mark.parametrize('field',['component_id','pdk_source','node_executable'])
def test_whole_filter_rejects_caller_source_and_engine_overrides(tmp_path,monkeypatch,field):
    instance=service(tmp_path,monkeypatch)
    with pytest.raises(ValueError):instance.submit_learning_filter(DESIGN,dict(request(),**{field:'caller'}),OWNER)
    assert instance.list(OWNER)['jobs']==[]


@pytest.mark.parametrize('mutation',['seed','revision','artifact','component','native','physical','rf','executable'])
def test_whole_filter_rejects_wrong_binding_and_promoted_claims(tmp_path,monkeypatch,mutation):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_filter(DESIGN,request(),OWNER)
    publish(instance,job);path=tmp_path/job['job_id']/'result.yaml';record=yaml_io.read_yaml(path);result=record['result']
    if mutation=='seed':result['seed']['method_version']='changed'
    elif mutation=='revision':result['design_binding']['design_revision_id']='rev_0002'
    elif mutation=='artifact':result['design_binding']['artifact_id']='another'
    elif mutation=='component':result['design_binding']['component_id']='C1'
    elif mutation=='native':result['native_status']='PASS'
    elif mutation=='physical':result['physical_qualified']=True
    elif mutation=='rf':result['rf_status']='PASS'
    else:result['electrical_netlist_executable']=True
    yaml_io.write_yaml(path,record,overwrite=True)
    with pytest.raises(ValueError,match='captured seed'):instance.result(job['job_id'],OWNER)


def test_filter_cancellation_never_launches_and_cannot_enter_capacitor_evaluation(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_filter(DESIGN,request(),OWNER)
    instance.cancel(job['job_id'],OWNER)
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:pytest.fail('Unexpected launch'))
    instance._run(job['job_id'],OWNER)
    assert instance.status(job['job_id'],OWNER)['state']=='cancelled'
    with pytest.raises(RficNotFoundError):instance.submit_learning_evaluation(DESIGN,job['job_id'],
        {'evaluation_kind':'device_circuit','idempotency_key':'unsupported'},OWNER)


def test_filter_source_currency_is_live_without_rewriting_raw_result(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_filter(DESIGN,request(),OWNER);publish(instance,job)
    path=tmp_path/job['job_id']/'result.yaml';original=path.read_bytes();design=instance.design
    def newer(*args,**kwargs):
        value=deepcopy(design(*args,**kwargs));value['project']['revision']['design_revision_id']='rev_0002';return value
    monkeypatch.setattr(instance,'design',newer)
    assert instance.result(job['job_id'],OWNER)['source_currency']=={
        'current':False,'source_revision_id':'rev_0001','current_revision_id':'rev_0002'}
    assert path.read_bytes()==original


@pytest.mark.parametrize('cancel_after',[False,True])
def test_filter_worker_recomputes_seed_before_real_generator_command(tmp_path,monkeypatch,cancel_after):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_filter(DESIGN,request(),OWNER)
    root=tmp_path/job['job_id'];commands=[]
    def child(command,**kwargs):
        commands.append(command)
        if 'validate-seed' in command:Path(command[-1]).write_text(json.dumps(request()['seed']),encoding='utf-8')
        else:
            assert command[3]=='metaclaw_solvers.rfic_array.learning_filter'
            assert '--request' in command and '--pdk-source' not in command
            target=Path(command[command.index('--out')+1]);target.mkdir()
            (target/'filter.json').write_text('{"synthetic_transport_fixture_only":true}',encoding='utf-8')
            if cancel_after:(root/'cancel.requested').touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(worker.subprocess,'run',child)
    result=worker.run(root)
    assert len(commands)==2 and commands[0][2]=='validate-seed'
    assert yaml_io.read_yaml(root/'geometry-generation.yaml')['result']=='physical/filter.json'
    if cancel_after:
        assert result is None and not (root/'result.yaml').exists()
    else:assert yaml_io.read_yaml(root/'result.yaml')['result']==result


def test_filter_routes_use_existing_guarded_yaml_transport(tmp_path,monkeypatch):
    from flask import Flask
    from simulation.rfic_routes import register_rfic_routes
    monkeypatch.setattr(RficArrayService,'submit_learning_filter',lambda self,design,body,owner:
        {'design_id':design,'owner':owner,'request':body})
    monkeypatch.setattr(RficArrayService,'learning_filter_jobs',lambda *a:{'jobs':[]})
    app=Flask(__name__);register_rfic_routes(app,runtime_dir=tmp_path,principal_getter=lambda:OWNER)
    client=app.test_client();path='/api/rfic/array4x4/designs/'+DESIGN+'/learning-filters'
    headers={'Content-Type':'application/yaml','Accept':'application/yaml'}
    response=client.post(path,data=yaml_io.dumps(request()),headers=headers)
    assert response.status_code==202 and yaml_io.loads(response.data.decode())['request']==request()
    assert client.get(path,headers=headers).status_code==200
    assert client.post(path+'?path=caller',data='{}',headers=headers).status_code==400


def test_filter_missing_process_configuration_and_unknown_revision_fail_before_queue(tmp_path,monkeypatch):
    instance=RficArrayService(tmp_path)
    assert instance.readiness(OWNER)['capabilities']['learning_filter']['ready'] is False
    with pytest.raises(RuntimeError):instance.submit_learning_filter(DESIGN,request(),OWNER)
    assert instance.list(OWNER)['jobs']==[]
    instance=service(tmp_path,monkeypatch)
    with pytest.raises(RficNotFoundError):
        instance.submit_learning_filter(DESIGN,dict(request(),revision_id='rev_9999'),OWNER)
    assert instance.list(OWNER)['jobs']==[]


@pytest.mark.parametrize('mismatch',[False,True])
def test_filter_cli_uses_inspected_server_engine_and_captured_binding(tmp_path,monkeypatch,mismatch):
    from metaclaw_solvers.rfic_array import learning_filter,process_geometry_worker
    captured={'job_id':'123456abcdef','project':{'project_id':'project_fixture','design_id':DESIGN,
        'revision':{'design_revision_id':'rev_0001'},'architecture':'monolithic_on_die'},
        'learning_filter':{'seed':request()['seed'],'component_id':'filter_lp3'},
        'learning_engine':{'geometry_engine':{'declared':'server'}}}
    yaml_io.write_yaml(tmp_path/'request.yaml',captured)
    seed=deepcopy(request()['seed'])
    if mismatch:seed['method_version']='changed'
    yaml_io.write_yaml(tmp_path/'seed.yaml',seed)
    observed=[]
    def inspected(engine):
        assert engine=={'declared':'server'};observed.append('engine');return {'pdk_source':'inspected-source'}
    def generated(seed,out,*,pdk_source,design_binding):
        observed.append('build');assert pdk_source=='inspected-source'
        assert design_binding=={'project_id':'project_fixture','design_id':DESIGN,
            'design_revision_id':'rev_0001','architecture':'monolithic_on_die','job_id':'123456abcdef',
            'artifact_id':'learning_filter_123456abcdef','component_id':'filter_lp3'}
        return {'schema':learning_filter.SCHEMA,'design_binding':design_binding,
            'native_status':'NOT_EXECUTED','rf_status':'BLOCKED_NO_ADMITTED_INDUCTOR_AND_COUPLED_MODEL'}
    monkeypatch.setattr(process_geometry_worker,'inspect_engine',inspected)
    monkeypatch.setattr(learning_filter,'build',generated)
    args=['--request',str(tmp_path/'request.yaml'),'--seed',str(tmp_path/'seed.yaml'),'--out',str(tmp_path/'physical')]
    if mismatch:
        with pytest.raises(ValueError,match='Validated filter seed'):learning_filter.main(args)
        assert observed==[]
    else:
        learning_filter.main(args);assert observed==['engine','build']
        with pytest.raises(ValueError,match='cannot override'):learning_filter.main(args+['--pdk-source','caller'])


@pytest.mark.parametrize('member',['result_scene','source_scene','source_seed','source_filter','canonical_seed','receipt'])
def test_filter_reopen_rejects_changed_source_bundle(tmp_path,monkeypatch,member):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_filter(DESIGN,request(),OWNER);publish(instance,job)
    root=tmp_path/job['job_id']
    paths={'result_scene':'result.yaml','source_scene':'physical/scene.json','source_seed':'physical/seed.json',
        'source_filter':'physical/filter.json','canonical_seed':'seed-canonical.json','receipt':'geometry-generation.yaml'}
    path=root/paths[member];value=yaml_io.read_yaml(path)
    if member=='result_scene':value['result']['scene']['changed_polygon']=[[0,0],[1,0],[1,1]]
    elif member=='source_filter':value['scene']['changed_polygon']=[[0,0],[1,0],[1,1]]
    elif member=='receipt':value['command'][0]='different-engine'
    else:value['changed']=True
    if path.suffix=='.json':path.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    else:yaml_io.write_yaml(path,value,overwrite=True)
    with pytest.raises(ValueError,match='source bundle|generation receipt'):instance.result(job['job_id'],OWNER)


def test_filter_rejects_coordinated_captured_project_and_result_metadata_edit(tmp_path,monkeypatch):
    instance=service(tmp_path,monkeypatch);job=instance.submit_learning_filter(DESIGN,request(),OWNER);publish(instance,job)
    root=tmp_path/job['job_id'];captured=yaml_io.read_yaml(root/'request.yaml')
    captured['project']['project_id']='foreign_project'
    yaml_io.write_yaml(root/'request.yaml',captured,overwrite=True)
    for name in ('result.yaml','physical/filter.json'):
        value=yaml_io.read_yaml(root/name);result=value['result'] if name=='result.yaml' else value
        result['design_binding']['project_id']='foreign_project'
        if Path(name).suffix=='.json':(root/name).write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
        else:yaml_io.write_yaml(root/name,value,overwrite=True)
    with pytest.raises(ValueError,match='canonical stored revision'):instance.result(job['job_id'],OWNER)


def test_learning_readiness_requires_actual_layout_asset_even_with_configured_engine(tmp_path,monkeypatch):
    instance=RficArrayService(tmp_path)
    monkeypatch.setattr(instance,'_geometry_engine',lambda **k:{'pdk_source':'existing-process'})
    monkeypatch.setattr('simulation.rfic_array_service.LEARNING_LAYOUT_ASSET',tmp_path/'absent-SG13G2.xml')
    capabilities=instance.readiness(OWNER)['capabilities']
    assert capabilities['learning_filter']['ready'] is False
    assert 'SG13G2.xml' in capabilities['learning_filter']['reason']
    assert capabilities['learning_physical']['ready'] is False
