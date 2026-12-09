"""SYNTHETIC_ADAPTER_TEST: staging/lifecycle only, no native extractor launch."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_solvers.rfic_array import extraction_profile as profile_api,extraction_backend as backend,extraction_request

ROOT=Path(__file__).resolve().parents[4]
PROFILE=ROOT/'research/artifacts/rfic-engineering-v4-20261002/engine/profile-02/profile.yaml'
FIXTURE=ROOT/'research/artifacts/rfic-engineering-v4-20261002/fixtures/cmim-pair-02/ihp_cmim_c0_complete_v1'

@pytest.fixture
def profile(tmp_path):
    value=yaml_io.read_yaml(PROFILE)
    # All mutation tests operate on isolated copies, never actual PDK or engine.
    source=tmp_path/'source';snapshot=tmp_path/'profile'
    shutil.copytree(value['source_root'],source,ignore=shutil.ignore_patterns('testing'))
    shutil.copytree(value['profile_root'],snapshot)
    value.update(source_root=str(source),profile_root=str(snapshot))
    return value

@pytest.fixture
def plan(tmp_path,profile):
    pytest.importorskip('pya')
    source=tmp_path/'input';shutil.copytree(FIXTURE,source)
    request=extraction_request.prepare('layout.gds','reference.cdl',input_root=source,top_cell='ihp_cmim_c0_fixture',
        profile=profile,destination=tmp_path/'job',context={'mode':'process_fixture','parent_obligations':[]},
        source_binding={'project_id':'synthetic_transport','design_id':'fixture','design_revision_id':'rev_1','architecture':'process_fixture'},
        geometry_artifact_id='synthetic_transport',component_id='synthetic_transport',required_families=['cap_cmim'])
    return backend.prepare(request,tmp_path/'job',profile=profile)

def test_nested_include_mutation_and_missing_block(profile):
    source=Path(profile['source_root']);child=source/'rule_decks/custom_mim_extractor.lvs'
    child.write_bytes(child.read_bytes()+b'\n# changed\n')
    with pytest.raises(ValueError,match='changed'):profile_api.validate_profile(profile)
    child.unlink()
    with pytest.raises(FileNotFoundError,match='transitive'):profile_api.validate_profile(profile)

def test_include_cycle_and_escape(tmp_path):
    (tmp_path/'sg13g2.lvs').write_text('# %include child.lvs\n')
    (tmp_path/'child.lvs').write_text('# %include sg13g2.lvs\n')
    with pytest.raises(ValueError,match='cycle'):profile_api.include_closure(tmp_path)
    (tmp_path/'child.lvs').write_text('# %include ../outside.lvs\n')
    with pytest.raises(ValueError,match='escapes'):profile_api.include_closure(tmp_path)

def test_strict_profile_cannot_enable_simplification(profile):
    profile['strict_options']['no_simplify']='false'
    with pytest.raises(ValueError,match='weakened'):profile_api.validate_profile(profile)

def test_actual_prepare_has_no_intent_as_layout_shortcut(plan):
    assert plan['execution_permitted'] is False
    assert all('schematic=' not in x for x in plan['command'])
    assert 'layout_netlist=' in plan['command']
    wrapper=Path(plan['job_dir'])/'native/deck/metaclaw_observed.lvs'
    text=wrapper.read_text()
    assert text.index('# %include metaclaw_raw_export.lvs')<text.index('# RF MOS model mapping')
    assert backend._validate_staging(plan)==Path(plan['job_dir'])


def test_source_layer_names_precede_native_registration():
    # Actual native-07 rejected naming after extract_devices registered l171.
    # Naming must occur before connectivity/extraction, with no new connections.
    from metaclaw_solvers.rfic_array.extraction_instrumentation import name_source_layers
    profile={'schema':profile_api.SCHEMA,'layer_declarations':[
        {'symbol':'pwell','original_gds':None},
        {'symbol':'cont_drw','original_gds':{'layer':6,'datatype':0}}]}
    original='derivations\n# %include rule_decks/devices_connections.lvs\nextract_devices\n# RF MOS model mapping\n'
    wrapped=backend._instrument_deck(original,profile)
    assert wrapped.index("name(pwell, 'pwell')")<wrapped.index('devices_connections.lvs')
    assert "name(cont_drw, 'cont_drw', 6, 0)" in wrapped
    assert 'connect(' not in name_source_layers(profile)
    profile['layer_declarations'].append({'symbol':'pwell','original_gds':None})
    assert 'name(pwell' not in name_source_layers(profile)
    profile['layer_declarations'].append({'symbol':'x);system(1)','original_gds':None})
    with pytest.raises(ValueError):name_source_layers(profile)

def test_ruby_observation_names_cannot_interpolate_code(plan):
    request=deepcopy(plan['request']);request['top_cell']="#{system('bad')}"
    hook=backend._export_hook(request,plan['profile'])
    assert "raw_identity = JSON.parse('" in hook
    assert "#{system(\\'bad\\')}" in hook

def test_real_native_unnamed_device_and_mos_order_are_supported():
    db=pytest.importorskip('klayout.db')
    netlist=db.Netlist();circuit=db.Circuit();circuit.name='api_only';netlist.add(circuit)
    klass=db.DeviceClassMOS4Transistor();klass.name='rfnmos';netlist.add(klass)
    device=circuit.create_device(klass,'')
    assert device.name=='' and device.expanded_name()=='$1'
    roles=[t.name for t in klass.terminal_definitions()]
    assert roles==['S','G','D','B']
    assert profile_api.FAMILIES['rfnmos']['raw_terminals']==roles
    assert profile_api.FAMILIES['sg13_lv_nmos']['raw_terminals']==roles

def test_changed_source_same_length_rejected(plan):
    path=Path(plan['request']['inputs']['intended']['source_path'])
    raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
    with pytest.raises(ValueError,match='Source bytes changed'):backend._validate_staging(plan)

def test_forged_command_even_with_rewritten_plan_rejected(plan):
    plan['command'][-1]='spice_comments=false'
    yaml_io.write_yaml(Path(plan['job_dir'])/'extraction-plan.yaml',plan,overwrite=True)
    with pytest.raises(ValueError,match='policy weakened'):backend._validate_staging(plan)

def test_zero_exit_missing_native_output_is_incomplete(plan):
    with pytest.raises(ValueError,match='Missing, empty'):backend.collect(plan,exit_code=0)
    with pytest.raises(RuntimeError):backend.collect(plan,exit_code=1)
    with pytest.raises(ValueError,match='Cancelled'):backend.collect(plan,exit_code=0,cancelled=True)

def test_wrong_nonce_output_rejected(plan):
    root=Path(plan['job_dir'])
    for path in plan['outputs']:(root/path).write_text('synthetic transport output')
    value={key:plan['request'][key] for key in backend.IDENTITY_FIELDS}
    value.update(schema=backend.RAW_SCHEMA,nonce='wrong')
    (root/'native/raw-extraction.json').write_text(json.dumps(value))
    with pytest.raises(ValueError,match='identity differs'):backend.collect(plan,exit_code=0)

def test_missing_authority_or_existing_ledger_never_launches(plan,tmp_path,monkeypatch):
    monkeypatch.setattr(backend.owned_process,'popen',lambda *a,**k:pytest.fail('Unauthorized launch'))
    with pytest.raises(ValueError,match='authority'):backend.run_prepared(plan,authorization={})
    absent=tmp_path/'absent_ledger'
    authority={'ledger_root':str(absent),'family':'static_device_extraction','timeout_seconds':1,
               'memory_bytes':1024**3,'authority_ref':'synthetic_adapter_test_only'}
    with pytest.raises(FileNotFoundError,match='allocation absent'):backend.run_prepared(plan,authorization=authority)
    assert not absent.exists()

@pytest.mark.parametrize('reason',['nonzero','cancel','timeout'])
def test_owned_lifecycle_failure_retains_receipt_and_charges(plan,tmp_path,monkeypatch,reason):
    from metaclaw_solvers.rfic_array import extraction_admission
    monkeypatch.setattr(extraction_admission,'validate_authority',lambda *args:{'subject':'process_fixture'})
    ledger_root=tmp_path/'synthetic_ledger'
    ledger=CampaignLedger(ledger_root,{'schema':'metahz.ado-campaign-allocation/1','campaign_id':'synthetic_adapter_test',
        'created_at':'2026-10-02T00:00:00.000+00:00','total_seconds':5,'per_job_seconds':1,
        'ram_bytes':1024**3,'vram_bytes':1,'bank_storage_bytes':1024,'families':{'static_device_extraction':1}})
    class FakeOwned:
        pid=123;returncode=2;terminated=False
        def __enter__(self):return self
        def __exit__(self,*args):self.closed=True
        def terminate(self):self.terminated=True
        def poll(self):return 2 if reason=='nonzero' or self.terminated else None
        def tree_status(self):return {'active_processes':0 if reason=='nonzero' or self.terminated else 1,'terminated_by_limit':False}
        def resource_usage(self):return {'scope':'SYNTHETIC_ADAPTER_TEST','peak_job_committed_bytes':0}
    process=FakeOwned();process.closed=False
    monkeypatch.setattr(backend.owned_process,'popen',lambda *a,**k:process)
    if reason=='timeout':
        counter=iter([0,0,0,2,2,2,2,2,2,2]);monkeypatch.setattr(backend.time,'monotonic',lambda:next(counter,2))
    calls=[0]
    def cancelled():calls[0]+=1;return reason=='cancel' and calls[0]>1
    authority={'ledger_root':str(ledger_root),'family':'static_device_extraction','timeout_seconds':1,
               'memory_bytes':1024**3,'authority_ref':'SYNTHETIC_ADAPTER_TEST'}
    with pytest.raises((RuntimeError,InterruptedError,TimeoutError)):
        backend.run_prepared(plan,authorization=authority,cancelled=cancelled)
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert receipt['status']=={'nonzero':'FAILED','cancel':'CANCELLED','timeout':'TIMED_OUT'}[reason]
    assert process.closed
    assert receipt['ledger_receipt']['worker_completion_status']=='stopped'
    if reason!='nonzero':assert receipt['cleanup_observation']['state']=='stopped'
    assert len(ledger.snapshot()['executions'])==1
    with pytest.raises(FileExistsError):backend.run_prepared(plan,authorization=authority)


def test_parent_exit_with_live_child_times_out_before_collection(plan,tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import extraction_admission
    monkeypatch.setattr(extraction_admission,'validate_authority',lambda *args:None)
    root=tmp_path/'synthetic_tree_ledger'
    CampaignLedger(root,{'schema':'metahz.ado-campaign-allocation/1','campaign_id':'synthetic_tree',
        'created_at':'2026-10-03T00:00:00.000+00:00','total_seconds':5,'per_job_seconds':1,
        'ram_bytes':1024**3,'vram_bytes':1,'bank_storage_bytes':1024,'families':{'static_device_extraction':1}})
    class Tree:
        pid=123;returncode=0;terminated=False
        def __enter__(self):return self
        def __exit__(self,*args):self.closed=True
        def poll(self):return 0
        def terminate(self):self.terminated=True
        def tree_status(self):return {'active_processes':0 if self.terminated else 1,'terminated_by_limit':False,'scope':'windows_job_including_descendants'}
        def resource_usage(self):return {'metric':'windows_job_committed_memory_including_descendants','peak_job_committed_bytes':16}
    process=Tree();monkeypatch.setattr(backend.owned_process,'popen',lambda *a,**k:process)
    monkeypatch.setattr(backend,'collect',lambda *a,**k:pytest.fail('Cannot collect with live child'))
    counter=iter([0,0,0,2,2]);monkeypatch.setattr(backend.time,'monotonic',lambda:next(counter,2))
    with pytest.raises(TimeoutError):backend.run_prepared(plan,authorization={'ledger_root':str(root),'family':'static_device_extraction',
        'timeout_seconds':1,'memory_bytes':1024**3,'authority_ref':'SYNTHETIC_TEST'})
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert receipt['status']=='TIMED_OUT' and receipt['process_tree']['active_processes']==1
    assert receipt['memory']['metric']=='windows_job_committed_memory_including_descendants'
    assert process.closed
    assert receipt['cleanup_observation']['state']=='stopped'


def _successor_supervisor(plan,tmp_path,monkeypatch,*,mode='unbounded',failure=None,requested_seconds=120):
    """Fake process/clock, actual run_prepared boundary; no native or policy creation."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from metaclaw_solvers.rfic_array import extraction_admission,engineering_campaign
    root=tmp_path/'synthetic_existing_ledger';root.mkdir();(root/'ado.sqlite3').write_bytes(b'synthetic boundary only')
    authority={'ledger_root':str(root),'authority_ref':'synthetic_original_authority',
        'family':'static_device_extraction','timeout_seconds':requested_seconds,'memory_bytes':2*1024**3}
    policy={'policy_id':'synthetic_persisted_successor' if mode=='unbounded' else None,
        'deadline':{'mode':'unbounded'} if mode=='unbounded' else {'mode':'finite','seconds':120},
        'timeout_seconds':None if mode=='unbounded' else 120,'requested_timeout_seconds':requested_seconds}
    monkeypatch.setattr(backend,'CampaignLedger',lambda path:SimpleNamespace(allocation={'ram_bytes':2*1024**3}))
    monkeypatch.setattr(extraction_admission,'validate_authority',lambda *args:{'subject':'process_fixture'})
    monkeypatch.setattr(engineering_campaign,'is_engineering_authority',lambda *args:True)
    monkeypatch.setattr(engineering_campaign,'resolve_execution',lambda *a,**k:deepcopy(policy),raising=False)
    charges=[]
    @contextmanager
    def reserve(*args,**kwargs):
        assert kwargs['timeout_seconds']==requested_seconds  # preserved historical input or explicit absence
        charge={'id':'synthetic_execution','campaign_id':'synthetic_campaign','family':'static_device_extraction',
            'case':plan['request']['attempt_id'],'engine':backend.profiles.ENGINE_VERSION,
            'started_at':backend._timestamp(),'timeout_seconds':policy['timeout_seconds'],
            'execution_policy':deepcopy(policy),'resources':{**kwargs['resources'],'memory_bytes':2*1024**3,
                'subject':kwargs['subject']}}
        if failure=='policy_mismatch':charge['timeout_seconds']=120
        charges.append(charge)
        yield charge
    monkeypatch.setattr(engineering_campaign,'run',reserve)
    clock=[0.];observed=[];spawn=[]
    class Tree:
        pid=123;returncode=0;closed=False;polls=0;terminated=False
        def __enter__(self):return self
        def __exit__(self,*args):self.closed=True
        def terminate(self):self.terminated=True
        def poll(self):
            values=[121.,301.,601.,901.,14401.,50000.]
            clock[0]=values[min(self.polls,len(values)-1)];observed.append(clock[0]);self.polls+=1
            return 0  # root exited; child still alive until final observation
        def tree_status(self):
            if failure=='tree_query':raise RuntimeError('synthetic tree query unavailable')
            return {'scope':'windows_job_including_descendants','active_processes':0 if self.terminated or self.polls>=6 else 1,
                'total_processes':2,'root_exit_code':0,'terminated_by_limit':int(failure=='memory')}
        def resource_usage(self):return {'scope':'windows_job_committed_memory_including_descendants','peak_job_committed_bytes':100}
    process=Tree()
    def popen(*args,**kwargs):
        spawn.append(kwargs)
        assert kwargs['max_memory_bytes']==2*1024**3
        assert not any('time' in key or 'deadline' in key for key in kwargs)
        return process
    monkeypatch.setattr(backend.owned_process,'popen',popen)
    monkeypatch.setattr(backend.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(backend.time,'sleep',lambda seconds:None)
    def collect(*args,**kwargs):
        assert process.closed and process.polls>=6
        return {'schema':'SYNTHETIC_PROCESS_COMPLETION_ONLY','physical_qualified':False}
    monkeypatch.setattr(backend,'collect',collect)
    cancel_calls=[0]
    def cancelled():
        cancel_calls[0]+=1
        return failure=='cancel' and cancel_calls[0]>1
    return authority,policy,process,observed,spawn,charges,cancelled


def test_actual_run_prepared_successor_does_not_kill_at_any_old_deadline(plan,tmp_path,monkeypatch):
    auth,policy,process,observed,spawn,charges,cancelled=_successor_supervisor(plan,tmp_path,monkeypatch)
    backend.run_prepared(plan,authorization=auth,cancelled=cancelled)
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert observed[:6]==[121.,301.,601.,901.,14401.,50000.]
    assert all(value==50000. for value in observed[6:])  # fresh stop observation after completion
    assert receipt['status']=='COLLECTED' and receipt['process_tree']['active_processes']==0
    assert receipt['execution_policy']==policy and receipt['authority']==auth
    assert receipt['ledger_receipt']['timeout_seconds'] is None
    assert receipt['ledger_receipt']['worker_completion_status']=='stopped'
    assert receipt['owned_stop']['process_tree']['active_processes']==0
    assert (Path(plan['job_dir'])/'owned-process-stop.yaml').is_file()
    assert process.closed and len(charges)==len(spawn)==1
    with pytest.raises(FileExistsError):backend.run_prepared(plan,authorization=auth)
    assert len(charges)==len(spawn)==1


def test_native_worker_uses_admitted_expanded_subject_instead_of_channel00(plan,tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import extraction_admission
    auth,_,_,_,_,charges,cancelled=_successor_supervisor(plan,tmp_path,monkeypatch)
    monkeypatch.setattr(extraction_admission,'validate_authority',lambda *args:{'subject':'array_4x4'})
    backend.run_prepared(plan,authorization=auth,cancelled=cancelled)
    assert charges[0]['resources']['subject']=='array_4x4'


@pytest.mark.parametrize('failure,expected',[
    ('cancel','CANCELLED'),('memory','FAILED'),('tree_query','FAILED'),('policy_mismatch','FAILED')])
def test_successor_preserves_cancel_memory_unknown_children_and_policy_binding(plan,tmp_path,monkeypatch,failure,expected):
    auth,_,process,_,spawn,_,cancelled=_successor_supervisor(plan,tmp_path,monkeypatch,failure=failure)
    with pytest.raises((InterruptedError,RuntimeError,ValueError)):
        backend.run_prepared(plan,authorization=auth,cancelled=cancelled)
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert receipt['status']==expected
    if failure=='policy_mismatch':assert not spawn
    else:
        assert process.closed and process.terminated
        expected_completion='unknown' if failure=='tree_query' else 'stopped'
        assert receipt['cleanup_observation']['state']==expected_completion
        assert receipt['ledger_receipt']['worker_completion_status']==expected_completion
    assert not (Path(plan['job_dir'])/'collected.yaml').exists()


def test_actual_run_prepared_finite_policy_still_kills_live_descendant(plan,tmp_path,monkeypatch):
    auth,_,process,observed,_,_,cancelled=_successor_supervisor(plan,tmp_path,monkeypatch,mode='finite')
    with pytest.raises(TimeoutError):backend.run_prepared(plan,authorization=auth,cancelled=cancelled)
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert receipt['status']=='TIMED_OUT' and observed[0]==121. and process.closed
    assert receipt['cleanup_observation']['state']=='stopped'
    assert receipt['execution_policy']['deadline']=={'mode':'finite','seconds':120}


@pytest.mark.parametrize('policy',[
    {'timeout_seconds':None},
    {'deadline':{'mode':'unbounded'},'timeout_seconds':None,'policy_id':None,'requested_timeout_seconds':120},
    {'deadline':{'mode':'unbounded','seconds':120},'timeout_seconds':None,'policy_id':'p','requested_timeout_seconds':120},
    {'deadline':{'mode':'finite','seconds':True},'timeout_seconds':True,'requested_timeout_seconds':120},
])
def test_untyped_null_or_weakened_deadline_never_admits(policy):
    with pytest.raises(ValueError):backend._execution_seconds(policy,requested_seconds=120)


def test_native_absent_legacy_timeout_only_with_resolved_unbounded_policy(plan,tmp_path,monkeypatch):
    auth,policy,_,_,_,_,cancelled=_successor_supervisor(plan,tmp_path,monkeypatch,requested_seconds=None)
    backend.run_prepared(plan,authorization=auth,cancelled=cancelled)
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert receipt['authority']['timeout_seconds'] is None
    assert receipt['execution_policy']==policy and policy['deadline']=={'mode':'unbounded'}
    assert receipt['status']=='COLLECTED'


def test_native_absent_timeout_cannot_become_finite_authority(plan,tmp_path,monkeypatch):
    auth,_,_,_,spawn,charges,_=_successor_supervisor(plan,tmp_path,monkeypatch,mode='finite',requested_seconds=None)
    with pytest.raises(ValueError,match='finite execution deadline'):
        backend.run_prepared(plan,authorization=auth)
    assert not spawn and not charges and not (Path(plan['job_dir'])/'execution-started.yaml').exists()


@pytest.mark.parametrize('violation',['INSUFFICIENT_OUTPUT_VOLUME_FREE_SPACE','STDOUT_STDERR_SIZE_LIMIT','OUTPUT_SIZE_LIMIT:result.l2n'])
def test_live_storage_failure_stops_owned_tree_and_retains_raw_files(plan,tmp_path,monkeypatch,violation):
    auth,_,process,_,_,_,_=_successor_supervisor(plan,tmp_path,monkeypatch)
    job=Path(plan['job_dir']);raw=job/'native/native.log';raw.write_text('retained partial native progress')
    calls=[0]
    def observe(root):
        calls[0]+=1
        return {'violations':[] if calls[0]==1 else [violation],'free_disk_bytes':17,'required_free_bytes':32}
    monkeypatch.setattr(backend,'_storage_observation',observe)
    with pytest.raises(RuntimeError,match='storage protection'):backend.run_prepared(plan,authorization=auth)
    receipt=yaml_io.read_yaml(job/'execution.yaml')
    assert process.closed and process.terminated
    assert receipt['status']=='FAILED' and receipt['cleanup_observation']['state']=='stopped'
    assert receipt['storage_observation']['violations']==[violation]
    assert raw.read_text()=='retained partial native progress'
    assert not (job/'collected.yaml').exists()


def test_storage_admission_uses_remaining_existing_output_envelopes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    native=tmp_path/'native';native.mkdir()
    monkeypatch.setattr(backend,'OUTPUT_LIMIT_BYTES',10)
    monkeypatch.setattr(backend,'STREAM_LIMIT_BYTES',10)
    monkeypatch.setattr(backend,'RECEIPT_RESERVE_BYTES',5)
    monkeypatch.setattr(backend.shutil,'disk_usage',lambda root:SimpleNamespace(free=54))
    (native/'raw-extraction.json').write_bytes(b'1234')
    (native/'stdout.log').write_bytes(b'12')
    observation=backend._storage_observation(tmp_path)
    assert observation['required_free_bytes']==59 and observation['free_disk_bytes']==54
    assert observation['violations']==['INSUFFICIENT_OUTPUT_VOLUME_FREE_SPACE']
    (native/'result.l2n').write_bytes(b'12345678901')
    assert 'OUTPUT_SIZE_LIMIT:result.l2n' in backend._storage_observation(tmp_path)['violations']


@pytest.mark.parametrize('stage',['constructor','context_entry'])
def test_native_creation_exception_retains_unknown_tree_not_assumed_stopped(plan,tmp_path,monkeypatch,stage):
    auth,_,_,_,_,charges,_=_successor_supervisor(plan,tmp_path,monkeypatch)
    class EntryFailure:
        def __enter__(self):raise RuntimeError('synthetic uncertain native creation')
        def __exit__(self,*args):pytest.fail('No live handle observation returned')
    def popen(*args,**kwargs):
        assert charges[-1]['worker_completion_status']=='unknown'
        if stage=='constructor':raise RuntimeError('synthetic uncertain native creation')
        return EntryFailure()
    monkeypatch.setattr(backend.owned_process,'popen',popen)
    with pytest.raises(RuntimeError,match='uncertain native creation'):
        backend.run_prepared(plan,authorization=auth)
    receipt=yaml_io.read_yaml(Path(plan['job_dir'])/'execution.yaml')
    assert receipt['status']=='FAILED' and receipt['ledger_receipt']['worker_completion_status']=='unknown'
    assert not (Path(plan['job_dir'])/'owned-process-stop.yaml').exists()
    assert not (Path(plan['job_dir'])/'collected.yaml').exists()


def test_native_policy_validation_before_creation_has_no_unknown_process_marker(plan,tmp_path,monkeypatch):
    auth,_,_,_,spawn,charges,_=_successor_supervisor(plan,tmp_path,monkeypatch,failure='policy_mismatch')
    with pytest.raises(ValueError,match='Reserved native timeout'):
        backend.run_prepared(plan,authorization=auth)
    assert not spawn and 'worker_completion_status' not in charges[-1]
