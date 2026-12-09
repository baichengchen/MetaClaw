"""Runtime/native boundary regressions. No native tools are dispatched here."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec
import zipfile

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import process_extraction_execution as worker


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.json':
        path.write_text(json.dumps(value), encoding='utf-8')
    else:
        yaml_io.write_yaml(path, value, overwrite=path.exists(), max_bytes=worker.LIMIT)


def archive(root, geometry):
    with zipfile.ZipFile(root/'geometry-witness.zip', 'w', compression=zipfile.ZIP_STORED) as target:
        for path in geometry.rglob('*'):
            if path.is_file():
                target.writestr(path.relative_to(geometry).as_posix(), path.read_bytes())


def test_witness_rejects_same_length_changes_and_extra_members(tmp_path):
    geometry = tmp_path/'geometry'; geometry.mkdir()
    (geometry/'mask.gds').write_bytes(b'abcd'); archive(tmp_path, geometry)
    worker.validate_witness(tmp_path, geometry)
    (geometry/'mask.gds').write_bytes(b'abce')
    with pytest.raises(ValueError, match='bytes changed'):
        worker.validate_witness(tmp_path, geometry)
    (geometry/'mask.gds').write_bytes(b'abcd'); (geometry/'extra').write_bytes(b'x')
    with pytest.raises(ValueError, match='inventory changed'):
        worker.validate_witness(tmp_path, geometry)


@pytest.fixture
def source_case(tmp_path, monkeypatch):
    root = tmp_path/'campaign'; root.mkdir()
    runtime = tmp_path/'runtime'/'012345abcdef'; runtime.mkdir(parents=True)
    attempt = root/'runtime-geometry'/runtime.name; geometry = attempt/'repair/geometry'; geometry.mkdir(parents=True)
    project = {'project_id':'project', 'design_id':'design', 'architecture':'literal_single_die',
               'revision':{'design_revision_id':'rev8'}}
    pdk = tmp_path/'pdk/libs.tech/klayout/python/sg13g2_pycell_lib'; pdk.mkdir(parents=True)
    deck = tmp_path/'pdk/libs.tech/klayout/tech/lvs'; deck.mkdir(parents=True)
    profile_job = tmp_path/'profile'; profile_job.mkdir()
    profile = {'source_root':str(deck), 'profile_id':'profile'}
    write(profile_job/'extraction-plan.yaml', {'profile':profile})
    engine = {'python_executable':'configured-python', 'python_paths':['declared-path'], 'pdk_source':str(pdk)}
    config = dict(campaign_ledger=str(tmp_path/'ledger'), authority_ref='authority',
        extraction_profile_job=str(profile_job), geometry_engine=engine)
    repair = {'source_id':'registered', 'operation':'input_bus'}
    original = dict(job_id=runtime.name, project=project, geometry={'component_ids':['pc_ch_00'], 'repair':repair}, geometry_engine=engine)
    artifact = 'process_'+runtime.name
    envelope = dict(job_id=runtime.name, design_id='design', design_revision_id='rev8',
        result={'artifact_id':artifact, 'physical_qualified':False})
    prepared = attempt/'repair/native-prepared'; prepared.mkdir()
    preparation = dict(schema='metahz.phase-repair-preparation/1', status='prepared_unverified',
        conductor_open=False, native_execution='not_dispatched', candidate_artifact_id=artifact,
        geometry_root=str(geometry), operation='input_bus', source_id='registered', prepared_extraction=str(prepared))
    request = dict(job_id='fedcba654321', project=project, extraction_engine=config,
        extraction=dict(source_geometry_job_id=runtime.name, source_artifact_id=artifact, component_id='pc_ch_00',
            source_runtime_root=str(runtime), source_geometry_root=str(geometry), source_result=envelope, source_preparation=preparation))
    row = dict(id='execution', status='process_completed', worker_completion_status='stopped', resources={'job_dir':str(attempt)})
    tree = dict(scope='windows_job_including_descendants', active_processes=0, root_exit_code=0, terminated_by_limit=0)
    stop = dict(process_tree=tree)
    receipt = dict(ledger_receipt=row, process_tree=tree, stop_observation=stop, exit_code=0)
    authority = {'execution_root':str(root)}; amendment = {'id':'scope'}
    ledger = SimpleNamespace(snapshot=lambda:{'executions':[row]}, store=SimpleNamespace(events=lambda key:[]))
    monkeypatch.setattr(worker, 'validate_geometry_request', lambda value:value)
    monkeypatch.setattr(worker.campaign, 'authority_record', lambda *_:authority)
    monkeypatch.setattr(worker.campaign, 'effective_authority', lambda *_:dict(scope=worker.campaign.CO_DESIGN_SCOPE, scope_amendment=amendment))
    monkeypatch.setattr(worker.campaign, '_validate_stop_record', lambda *args:None)
    monkeypatch.setattr(worker.process_geometry, 'source_input', lambda _: {'exact':'source'})
    monkeypatch.setattr(worker.physical_design, 'geometry_projection', lambda candidate,**kw:projection)
    monkeypatch.setattr(worker.extraction_request, 'verify_master_geometry', lambda *args:None)
    monkeypatch.setattr(worker.extraction_request, 'validate_staged', lambda *args:None)
    monkeypatch.setattr(worker.extraction_backend, '_validate_staging', lambda *args:None)
    monkeypatch.setattr(worker.extraction_profile, 'validate_profile', lambda value:value)
    master = {'id':'master', 'gds_path':'master/phase.gds', 'scene':{}, 'manifest':{}}
    candidate = dict(source_input={'exact':'source'}, components=[{'component_id':'pc_ch_00','master_id':'master'}], masters={'master':master})
    projection = dict(artifact_id=artifact, z_translation_m=0)
    for path, value in [(runtime/'request.yaml',original), (attempt/'source-request.yaml',original),
        (runtime/'geometry-execution.yaml',{k:config[k] for k in ('campaign_ledger','authority_ref')}),
        (runtime/'geometry-authority.yaml',dict(authority=authority,scope_amendment=amendment,authority_events=[],scope_events=[])),
        (runtime/'geometry-pointer.yaml',dict(schema='metahz.runtime-campaign-geometry-pointer/1',geometry_root=str(geometry),
            campaign_attempt=str(attempt),job_id=runtime.name,artifact_id=artifact,source_id='registered')),
        (runtime/'geometry-campaign-execution.yaml',receipt),(attempt/'owned-process-stop.yaml',stop),
        (runtime/'result.yaml',envelope),(runtime/'repair-preparation.yaml',preparation),
        (attempt/'repair/preparation.yaml',preparation),(geometry/'project.json',project),
        (geometry/'process-geometry.json',candidate),(geometry/'geometry-projection.json',projection)]:write(path,value)
    (geometry/'master').mkdir(); (geometry/'master/phase.gds').write_bytes(b'original'); (geometry/'pc_ch_00.sp').write_bytes(b'original circuit')
    template = dict(geometry_artifact_id=artifact,component_id='pc_ch_00',source_binding=worker.process_evidence._source(project),
        inputs={key:{'source_path':str(path)} for key,path in [('layout',geometry/'master/phase.gds'),('intended',geometry/'pc_ch_00.sp')]})
    write(prepared/'request.yaml',template); write(prepared/'extraction-plan.yaml', {'profile':profile})
    archive(runtime,geometry)
    return SimpleNamespace(request=request,ledger=ledger,runtime=runtime,geometry=geometry,attempt=attempt,
        profile_job=profile_job,receipt=receipt)


def test_exact_source_is_read_only(source_case):
    c=source_case; before={p:str(p.stat().st_size) for p in c.geometry.rglob('*') if p.is_file()}
    result=worker.validate_source(c.request,c.ledger)
    assert result['repair']=={'source_id':'registered','operation':'input_bus'}
    assert before=={p:str(p.stat().st_size) for p in c.geometry.rglob('*') if p.is_file()}


def test_worker_request_is_closed_native_only(source_case,monkeypatch):
    from metaclaw_core.rfdesign import delivery
    monkeypatch.setattr(delivery,'source_at_revision',lambda *args:None)
    request=source_case.request
    assert worker.validate_request(request)==request
    changed=deepcopy(request);changed['extraction_engine']['ngspice_executable']='not-a-dependency'
    with pytest.raises(ValueError,match='server extraction engine'):worker.validate_request(changed)
    changed=deepcopy(request);changed['extraction']['local_observation']={'claimed':True}
    with pytest.raises(ValueError,match='source extraction binding'):worker.validate_request(changed)
    changed=deepcopy(request);changed['extraction']['component_id']='pc_ch_01'
    with pytest.raises(ValueError,match='phase component'):worker.validate_request(changed)


@pytest.mark.parametrize('mutation', ['project','result','control','pointer','receipt','profile','witness'])
def test_changed_source_cannot_dispatch(source_case,mutation):
    c=source_case
    if mutation=='project':c.request['project']=dict(c.request['project'],design_id='other')
    elif mutation=='result':c.request['extraction']['source_result']=dict(c.request['extraction']['source_result'],job_id='aaaaaaaaaaaa')
    elif mutation=='control':
        prep=c.request['extraction']['source_preparation'];prep['conductor_open']=True
        write(c.runtime/'repair-preparation.yaml',prep);write(c.attempt/'repair/preparation.yaml',prep)
    elif mutation=='pointer':
        value=worker._read(c.runtime/'geometry-pointer.yaml');value['source_id']='other';write(c.runtime/'geometry-pointer.yaml',value)
    elif mutation=='receipt':
        c.receipt['process_tree']['active_processes']=1;write(c.runtime/'geometry-campaign-execution.yaml',c.receipt)
    elif mutation=='profile':write(c.profile_job/'extraction-plan.yaml',{'profile':{'source_root':'other','profile_id':'profile'}})
    else:(c.geometry/'master/phase.gds').write_bytes(b'changed!')
    with pytest.raises(ValueError):worker.validate_source(c.request,c.ledger)


@pytest.mark.parametrize('operation',['return_join','input_bus','output_bus','selector_input_pair','selector_output_pair','selector_stem','selector_complement'])
def test_assessment_uses_exact_stage_and_baseline(monkeypatch,operation):
    module={'return_join':worker.phase_repair.returns,'input_bus':worker.phase_repair.inputs,
        'output_bus':worker.phase_repair.outputs,'selector_input_pair':worker.phase_repair.selectors,
        'selector_output_pair':worker.phase_repair.selectors,'selector_stem':worker.phase_repair.stem,'selector_complement':worker.phase_repair.complement}[operation]
    seen=[]
    function='assess_output' if operation=='selector_output_pair' else 'assess'
    monkeypatch.setattr(module,function,lambda *args,**kw:seen.append((args,kw)) or {'observed':True})
    if operation=='selector_output_pair':
        monkeypatch.setattr(module,'assess',lambda *a,**k:pytest.fail('Output pair must not use input-pair assessor'))
    assert worker._assess(operation,{'actual':'database'},{'scene':{'source':1},'manifest':{'intent':2}},
        {'actual':'baseline'},'pdk')=={'observed':True}
    assert seen==[(({'actual':'database'},{'intent':2},{'source':1}),
                  {'baseline_observation':{'actual':'baseline'},'pdk_source':'pdk'})]


def test_future_or_unknown_stage_cannot_reuse_an_assessor():
    with pytest.raises(ValueError,match='Unsupported'):
        worker._assess('unknown_future_operation',{}, {'manifest':{},'scene':{}},{},'SYNTHETIC')


@pytest.fixture
def execution_case(tmp_path,monkeypatch):
    root=tmp_path/'fedcba654321';root.mkdir();campaign_root=tmp_path/'campaign';campaign_root.mkdir()
    ledger_root=tmp_path/'ledger';ledger_root.mkdir();(ledger_root/'ado.sqlite3').write_bytes(b'fixture')
    geometry=tmp_path/'geometry';geometry.mkdir();write(geometry.parent/'source-registration.yaml',{'id':'registered'})
    request=dict(job_id=root.name,project={'design_id':'design','revision':{'design_revision_id':'rev8'}},
        extraction={'source_geometry_job_id':'012345abcdef','source_artifact_id':'process_012345abcdef'},
        extraction_engine={'campaign_ledger':str(ledger_root),'authority_ref':'authority','geometry_engine':{}})
    write(root/'request.yaml',request)
    loaded=dict(root=geometry,campaign_root=campaign_root,repair={'source_id':'registered','operation':'input_bus'},pdk_source='pdk',
        profile={'id':'profile'},master={'gds_path':'mask.gds','manifest':{},'scene':{}},
        template={'top_cell':'phase','context':{},'source_binding':{'design_id':'design'},'geometry_artifact_id':'process_012345abcdef',
                  'component_id':'pc_ch_00','required_families':['rfnmos','rhigh']})
    calls=[];validations=[]
    monkeypatch.setattr(worker,'validate_request',lambda value:value)
    monkeypatch.setattr(worker,'CampaignLedger',lambda _:object())
    monkeypatch.setattr(worker,'inspect_engine',lambda _:None)
    monkeypatch.setattr(worker,'validate_source',lambda *args:validations.append('source') or loaded)
    monkeypatch.setattr(worker.campaign,'resolve_execution',lambda *args:{'deadline':{'mode':'unbounded'}})
    monkeypatch.setattr(worker.phase_repair,'_registered',lambda *args:({'id':'registered'},
        {'profile':loaded['profile'],'project':request['project'],'observed':{'baseline':True}}))
    monkeypatch.setattr(worker.phase_repair,'_owned',lambda *args:'native-execution')
    def prepare(*args,**kw):
        target=kw['destination'];target.mkdir();write(target/'request.yaml',{'actual':'request'})
        return dict(loaded['template'],request_id='actual_native_request')
    monkeypatch.setattr(worker.extraction_request,'prepare',create_autospec(worker.extraction_request.prepare,side_effect=prepare))
    monkeypatch.setattr(worker.extraction_request,'validate_staged',lambda *args:None)
    monkeypatch.setattr(worker.extraction_backend,'prepare',create_autospec(worker.extraction_backend.prepare,
        side_effect=lambda request,path,**kw:{'request':request,'job_dir':str(path)}))
    def run(plan,*,authorization,cancelled):
        calls.append(authorization);assert not cancelled()
        path=Path(plan['job_dir']);write(path/'execution.yaml',{'status':'COLLECTED'})
        (path/'raw.txt').write_bytes(b'observed')
    # Use the real production signature, not a permissive substitute. The old
    # positional authorization call failed before dispatch in actual runtime.
    native_runner=create_autospec(worker.extraction_backend.run_prepared,side_effect=run)
    monkeypatch.setattr(worker.extraction_backend,'run_prepared',native_runner)
    record={'raw_artifacts':[{'path':'raw.txt','role':'raw','media_type':'text/plain'}]}
    monkeypatch.setattr(worker.extraction_results,'import_result',create_autospec(worker.extraction_results.import_result,
        side_effect=lambda path,*,profile:record))
    monkeypatch.setattr(worker.physical_rf_access,'inspect',create_autospec(worker.physical_rf_access.inspect,
        side_effect=lambda *args,**kw:{'actual':'saved-database'}))
    monkeypatch.setattr(worker,'_assess',lambda op,observed,master,before,pdk:{'expected_topology_observed':False,'physical_qualified':False})
    monkeypatch.setattr(worker.process_evidence,'validate_local_observation',lambda *args:None)
    monkeypatch.setattr(worker.process_evidence,'request_projection',lambda request:request)
    return SimpleNamespace(root=root,request=request,calls=calls,validations=validations,loaded=loaded,native_runner=native_runner)


def test_execute_obeys_actual_keyword_only_native_signature(execution_case):
    c=execution_case
    with pytest.raises(TypeError):
        c.native_runner({'plan':'fixture'},{'authority':'positional'},cancelled=lambda:False)
    assert not c.calls
    result=worker.execute(c.root)
    assert result['result']['schema']==worker.SCHEMA
    args,kwargs=c.native_runner.call_args
    assert len(args)==1 and set(kwargs)=={'authorization','cancelled'}
    assert kwargs['authorization']['family']=='static_device_extraction'
    assert kwargs['authorization']['timeout_seconds'] is None
    assert len(c.calls)==1


def test_one_native_charge_separate_namespace_and_no_promotion(execution_case):
    c=execution_case;result=worker.execute(c.root)
    assert len(c.calls)==1
    assert c.calls[0]['family']=='static_device_extraction' and c.calls[0]['timeout_seconds'] is None
    assert c.calls[0]['memory_bytes']==2*1024**3
    assert len(c.validations)==2
    report=result['result'];assert report['local_observation']['expected_topology_observed'] is False
    assert all(report[key] is False for key in ('physical_qualified','rf_qualified','adopted'))
    assert report['raw_members'][0]['size_bytes']==8
    attempt=Path(report['execution_pointer']['campaign_attempt'])
    assert attempt==c.loaded['campaign_root']/'runtime-extractions'/c.root.name
    assert worker._read(attempt/'local-observation.yaml')==report['local_observation']
    with pytest.raises(ValueError,match='already retained'):worker.execute(c.root)
    assert len(c.calls)==1


def test_cancelled_before_native_has_no_attempt(execution_case):
    c=execution_case;(c.root/'cancel.requested').write_bytes(b'')
    with pytest.raises(InterruptedError):worker.execute(c.root)
    assert not c.calls and not (c.root/'extraction-pointer.yaml').exists()


def test_cancelled_after_native_retains_raw_without_result(execution_case,monkeypatch):
    c=execution_case;original=worker.extraction_backend.run_prepared
    def run(*args,**kw):
        original(*args,**kw);(c.root/'cancel.requested').write_bytes(b'')
    monkeypatch.setattr(worker.extraction_backend,'run_prepared',run)
    with pytest.raises(InterruptedError):worker.execute(c.root)
    pointer=worker._read(c.root/'extraction-pointer.yaml')
    assert (Path(pointer['native_job'])/'raw.txt').is_file() and not (c.root/'result.yaml').exists()


def test_postwork_source_change_fails_closed(execution_case,monkeypatch):
    c=execution_case;count=[]
    def source(*args):
        count.append(1)
        if len(count)>1:raise ValueError('Geometry witness bytes changed')
        return c.loaded
    monkeypatch.setattr(worker,'validate_source',source)
    with pytest.raises(ValueError,match='bytes changed'):worker.execute(c.root)
    assert len(c.calls)==1 and not (c.root/'result.yaml').exists()


def test_bounded_policy_cannot_erase_saved_timeout(execution_case,monkeypatch):
    c=execution_case
    monkeypatch.setattr(worker.campaign,'resolve_execution',lambda *args:{'deadline':{'mode':'finite','seconds':120}})
    with pytest.raises(ValueError,match='completion policy'):worker.execute(c.root)
    assert not c.calls and not (c.root/'extraction-pointer.yaml').exists()


def test_backend_cleanup_unknown_propagates_without_result_or_retry(execution_case,monkeypatch):
    c=execution_case;calls=[]
    def fail(*args,**kwargs):
        calls.append(1)
        raise RuntimeError('Native worker completion unknown')
    monkeypatch.setattr(worker.extraction_backend,'run_prepared',fail)
    with pytest.raises(RuntimeError,match='completion unknown'):worker.execute(c.root)
    assert (c.root/'extraction-pointer.yaml').is_file() and not (c.root/'result.yaml').exists()
    with pytest.raises(ValueError,match='already retained'):worker.execute(c.root)
    assert len(calls)==1
