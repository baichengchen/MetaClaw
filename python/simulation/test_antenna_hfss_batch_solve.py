"""Source-bound resource controls and contained native lifecycle regressions."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from simulation.adapters.hfss_construction import antenna_batch_solve as batch
from simulation.adapters.hfss_construction import antenna_isolation as isolation
from simulation.simir.antenna_scene import validate_hfss_numerics
from simulation.test_antenna_hfss_copper import compiled


def spec():return {'cores':8,'gpus':0,'ram_percent':60,'timeout_seconds':7200}


def document():
    doc=compiled()['simir']
    doc['metadata']['canonical_design']['request']['hfss_numerics'].update(
        execution_policy=isolation.POLICY,batch_resources=spec())
    return doc


@pytest.mark.parametrize('change',[{'cores':True},{'cores':0},{'gpus':1},{'ram_percent':100},
    {'timeout_seconds':float('nan')},{'timeout_seconds':86401},{'host':'remote'}, {'cores':3.5}])
def test_closed_resource_contract(change):
    with pytest.raises(ValueError):batch.controls(dict(spec(),**change))


@pytest.mark.parametrize('key',['retained_export','resident_fresh_repeats','iteration_channel','trace_rank_diagnostic'])
def test_no_cached_or_prepared_task_can_hide_in_batch(key):
    value={'execution_policy':isolation.POLICY,'batch_resources':spec(),key:{}}
    with pytest.raises(ValueError):validate_hfss_numerics(value)
    doc=document();doc['metadata']['canonical_design']['request']['hfss_numerics'][key]={}
    with pytest.raises(ValueError):batch.selected(doc)


def test_exact_single_host_argv_with_no_shell_or_global_hpc_options(tmp_path):
    path=tmp_path/'Space Project.aedt';path.write_text('native')
    args=batch.arguments('C:/Program Files/Ansys/ansysedt.exe',path,spec(),'OwnedHost',tmp_path/'native.log')
    assert args[1:3]==('-ng','-monitor') and '-grpcsrv' not in args
    assert args[args.index('-MachineList')+1]=='list=OwnedHost:1:8:60%:0'
    assert args[-3:]==('-BatchSolve','HFSSDesign1:Nominal:study_design',str(path.resolve()))
    assert '-auto' not in args and '-batchoptions' not in args and '-WaitForLicense' not in args
    with pytest.raises(ValueError):batch.arguments(args[0],path,spec(),'host,remote',tmp_path/'native.log')


def proof():
    return dict.fromkeys(('private_job_unnamed','job_name_absent','created_suspended','assigned_before_resume',
        'assignment_token_matches','resumed_after_query','process_close_verified','job_close_verified',
        'job_empty_query_confirmed'),True)|dict.fromkeys(('job_termination_performed','timed_out',
        'output_cap_exceeded','shell_used','global_process_action_used'),False)|{
        'final_active_pids':[],'post_exit_active_pids':[],
        'policy_before_resume':{'kill_on_job_close':True,'breakaway_allowed':False,'silent_breakaway_allowed':False},
        'policy_after_exit':{'kill_on_job_close':True,'breakaway_allowed':False,'silent_breakaway_allowed':False}}


@pytest.mark.parametrize('key',['private_job_unnamed','created_suspended','assigned_before_resume',
    'assignment_token_matches','process_close_verified','job_close_verified','job_empty_query_confirmed'])
def test_missing_ownership_proof_rejected(key):
    row=proof();row[key]=False
    with pytest.raises(ValueError):batch.job_verified(row)


def test_terminated_or_nonempty_job_is_not_normal_completion():
    batch.job_verified(proof())
    for change in ({'job_termination_performed':True},{'final_active_pids':[12]},{'timed_out':True}):
        with pytest.raises(ValueError):batch.job_verified(proof()|change)


@pytest.mark.parametrize('text',['Cores: 8\nMatrix Solve 00:00:01 Cores: 4',
    'Matrix Solve 00:00:01 Cores: 8\nMatrix Solve 00:00:02 Cores: 4',
    'Matrix Solve 00:00:01 unknown', 'Matrix Solve 00:00:01 Cores: 8 Cores: 4'])
def test_matrix_phase_must_use_exact_requested_allocation(text):
    with pytest.raises(ValueError):batch.matrix_allocations(text,8)


def test_serial_meshing_does_not_change_reported_matrix_allocation():
    value=batch.matrix_allocations('Adaptive Refine Cores: 1\nMatrix Solve 00:00:01 Cores: 8\n',8)
    assert value['matrix_solve_core_counts']==[8]


def captured_sources():
    root=Path(__file__).resolve().parents[2]
    return {'license/runtime/metamaxwell/spec.py':root/'python/metaclaw_hfss/runtime/native_protocol.py',
        'license/runtime/metamaxwell/hfss_filter_pair/job.py':root/'python/metaclaw_hfss/filter_pair/job.py',
        'license/runtime/metamaxwell/hfss_runtime/license_job_runner.py':root/'python/metaclaw_hfss/runtime/license_job_runner.py'}


def runner_namespace():
    return sorted(name for name in sys.modules if name.startswith(batch.RUNNER_NAMESPACE))


def clear_runner_namespace():
    for name in runner_namespace():del sys.modules[name]


@pytest.mark.parametrize("original_import", [False, True], ids=["canonical-worker", "retained-worker"])
def test_existing_captured_private_job_sources_import_without_live_packages(original_import, monkeypatch):
    originals=captured_sources();seen=[]
    def read(bound,name):
        seen.append(name);path=originals[name];raw=path.read_bytes()
        if original_import and name.endswith('license_job_runner.py'):
            raw=raw.replace(b'from metaclaw_hfss.filter_pair.job import', b'from ..hfss_filter_pair.job import')
        return path,raw
    monkeypatch.setitem(sys.modules,'metaclaw_hfss.filter_pair.job',None)
    binding={'manifest_sha256':'existing-product-binding'}
    backend=SimpleNamespace(retained_bound_member=read)
    clear_runner_namespace()
    try:
        runner,primitives=batch.load_runner(binding,backend)
        assert runner.PrivateJobSupervisorProcessRunner.process_factory is primitives.SuspendedWindowsProcess
        assert seen==list(originals) and runner_namespace()==sorted(batch.RUNNER_MODULES)
        # The same owned session (primary plus declared transitions) reuses the
        # identical binding: same manifest identity, member paths and bytes.
        again=batch.load_runner(dict(binding),backend)
        assert again[0] is runner and again[1] is primitives
        assert seen==list(originals)*2 and runner_namespace()==sorted(batch.RUNNER_MODULES)
        with pytest.raises(ValueError,match='identity required'):batch.load_runner({},backend)
        with pytest.raises(ValueError,match='different or incomplete'):
            batch.load_runner({'manifest_sha256':'foreign-binding'},backend)
        def altered(bound,name):
            path,raw=read(bound,name);return path,raw+b'\n# altered capture\n'
        with pytest.raises(ValueError,match='different or incomplete'):
            batch.load_runner(binding,SimpleNamespace(retained_bound_member=altered))
        def moved(bound,name):
            path,raw=read(bound,name);return path.with_name('moved-'+path.name),raw
        with pytest.raises(ValueError,match='different or incomplete'):
            batch.load_runner(binding,SimpleNamespace(retained_bound_member=moved))
        # Rejections never touch the bound namespace.
        assert sys.modules[batch.RUNNER_NAMESPACE+'.hfss_runtime.license_job_runner'] is runner
        assert runner_namespace()==sorted(batch.RUNNER_MODULES)
        # A stale, partial or replaced roster is foreign too.
        del sys.modules[batch.RUNNER_NAMESPACE+'.spec']
        with pytest.raises(ValueError,match='different or incomplete'):batch.load_runner(binding,backend)
    finally:
        clear_runner_namespace()


def test_partial_runner_load_leaves_no_namespace_and_never_deletes_foreign_entries():
    import types
    originals=captured_sources()
    def read(bound,name):
        path=originals[name];return path,path.read_bytes()
    binding={'manifest_sha256':'existing-product-binding'}
    clear_runner_namespace()
    stale=types.ModuleType(batch.RUNNER_NAMESPACE)
    sys.modules[batch.RUNNER_NAMESPACE]=stale
    try:
        with pytest.raises(ValueError,match='different or incomplete'):
            batch.load_runner(binding,SimpleNamespace(retained_bound_member=read))
        assert sys.modules[batch.RUNNER_NAMESPACE] is stale and runner_namespace()==[batch.RUNNER_NAMESPACE]
        clear_runner_namespace()
        def unreadable(bound,name):
            if name.endswith('license_job_runner.py'):raise OSError('retained member unreadable')
            return read(bound,name)
        with pytest.raises(OSError):batch.load_runner(binding,SimpleNamespace(retained_bound_member=unreadable))
        assert runner_namespace()==[]
        def broken(bound,name):
            path,raw=read(bound,name)
            return path,(b'def broken(:\n' if name.endswith('license_job_runner.py') else raw)
        with pytest.raises(SyntaxError):batch.load_runner(binding,SimpleNamespace(retained_bound_member=broken))
        assert runner_namespace()==[]
        runner,primitives=batch.load_runner(binding,SimpleNamespace(retained_bound_member=read))
        assert runner.PrivateJobSupervisorProcessRunner.process_factory is primitives.SuspendedWindowsProcess
    finally:
        clear_runner_namespace()


def test_batch_admits_only_declared_patch_transition_family():
    doc=document();request=doc['metadata']['canonical_design']['request']
    assert batch.selected(doc)==spec()
    request['hfss_transitions']=[{'id':'C01','scene':request['scene'],'candidate':request['candidate']}]
    with pytest.raises(ValueError,match='patch copper-roster family'):batch.selected(doc)
    request['hfss_numerics']['geometry_transition_policy']='patch_eng_v2_copper_tiles_v1'
    with pytest.raises(ValueError,match='patch copper-roster family'):batch.selected(doc)
    request['hfss_numerics']['copper_union']='face_connected_v1'
    assert batch.selected(doc)==spec()
    for key in ('iteration_channel','retained_export','resident_fresh_repeats','trace_rank_diagnostic'):
        mixed=deepcopy(doc);mixed['metadata']['canonical_design']['request']['hfss_numerics'][key]={}
        with pytest.raises(ValueError,match='one fresh evaluation only'):batch.selected(mixed)
    case=deepcopy(doc);del case['metadata']['canonical_design']['request']['hfss_transitions']
    assert batch.selected(case)==spec()


@pytest.mark.parametrize('exit_code',[0,7])
@pytest.mark.parametrize('mutate_config',[False,True])
def test_batch_closes_only_owned_project_and_reopens_after_empty_job(tmp_path,monkeypatch,exit_code,mutate_config):
    import psutil
    from simulation.adapters.hfss_construction import antenna_trace_rank
    calls=[];saved=[];open_projects=['CanonicalDesign']
    project=tmp_path/'CanonicalDesign.aedt';project.write_text('saved project')
    config=tmp_path/'user.xml';config.write_text('untouched')
    monkeypatch.setattr(isolation,'user_config_path',lambda:config)
    monkeypatch.setattr(psutil,'cpu_count',lambda logical:56)
    monkeypatch.setattr(psutil,'virtual_memory',lambda:SimpleNamespace(total=1000,available=900))
    monkeypatch.setattr(batch,'native_inventory',lambda *a:[])
    monkeypatch.setattr(batch,'profile_compute_ownership',lambda *a:{'verified':True})
    monkeypatch.setattr(isolation,'protected_unchanged',lambda *a,**k:calls.append('protected') or {'verified':True})
    monkeypatch.setattr(isolation,'fresh_profile_evidence',lambda raw,b,e: calls.append('fresh_profile') or {'verified':True})
    monkeypatch.setattr(antenna_trace_rank,'physical_snapshot',lambda *a:{'objects':['copper','PLA','vacuum']})
    class DesktopApi:
        def GetRegistryString(self,key):calls.append('read_registry');return 'original'
        def CloseProject(self,name):calls.append(('close',name));open_projects.remove(name)
        def GetProjectList(self):return open_projects
        def OpenProject(self,path):calls.append(('open',path));open_projects.append('CanonicalDesign');return SimpleNamespace(GetName=lambda:'CanonicalDesign')
        def __getattr__(self,key):raise AssertionError('Unexpected global/native call '+key)
    desktop=SimpleNamespace(odesktop=DesktopApi(),port=55211,aedt_process_id=100)
    class Hfss:
        oproject=SimpleNamespace(GetName=lambda:'CanonicalDesign')
        odesign=SimpleNamespace(GetName=lambda:'HFSSDesign1')
        osolution=SimpleNamespace(ListVariations=lambda _:[])
        desktop_class=SimpleNamespace(aedt_process_id=100)
        def save_project(self):calls.append('save');return True
        def get_setup(self,name):return SimpleNamespace(name=name)
        def export_profile(self,name,variation,output_file):
            Path(output_file).write_text('Matrix Solve 00:00:01 Cores: 8\nSolution Process  Elapsed Time: 00:00:05\nStop Time: native, Status: Normal Completion\n')
            return output_file
    class Process:
        pid=222
        def wait(self,timeout):return None
    class Runner:
        def __init__(self,binding,process_factory,job_factory):self.factory=process_factory;self.job_factory=job_factory
        def run(self,argv,**kw):
            calls.append('batch');assert open_projects==[]
            self.job_factory();self.factory().wait(.05)
            if mutate_config:config.write_text('external change')
            return SimpleNamespace(returncode=exit_code,stdout=b'actual native log',stderr=b'',containment_evidence=proof())
    monkeypatch.setattr(batch,'load_runner',lambda *a:(SimpleNamespace(PrivateJobSupervisorProcessRunner=Runner),
                                                    SimpleNamespace(SuspendedWindowsProcess=Process,
                                                        OwnedWindowsJob=lambda *a,**k:SimpleNamespace(active_pids=lambda:[222]))))
    backend=SimpleNamespace(process_identity=lambda pid:{'identity_readable':True,'process_id':pid,'windows_session_id':1},
        write_json_create_once=lambda path,value:(saved.append(deepcopy(value)),path.write_text('receipt')))
    options=dict(bound_runtime={'manifest_sha256':'existing-product-binding'},backend=backend,
        ownership={'process':{'process_id':100},'owned_processes':[]},protected=[],hfss_factory=lambda **kw:Hfss())
    if exit_code or mutate_config:
        with pytest.raises(ValueError,match='returned failure' if exit_code else 'configuration changed'):
            batch.run(Hfss(),desktop,SimpleNamespace(name='study_design'),document(),project,tmp_path,**options)
        assert not any(isinstance(c,tuple) and c[0]=='open' for c in calls)
        assert saved[-1]['exit_code']==exit_code and saved[-1]['status']=='failed'
        if exit_code:assert 'returned failure' in saved[-1]['error']['message']
    else:
        _,_,result=batch.run(Hfss(),desktop,SimpleNamespace(name='study_design'),document(),project,tmp_path,**options)
        assert calls.index(('close','CanonicalDesign'))<calls.index('batch')<calls.index(('open',str(project)))
        assert result['requested_cores']==8 and result['observed_core_counts']==[8]
        assert result['native_batch_completed'] is True and 'fresh_profile' in calls
        assert result['native_solution_process_seconds']==5
        assert result['solve_wall_scope'].startswith('batch process startup')
        assert saved[-1]['status']=='completed'
    assert config.read_text()==('external change' if mutate_config else 'untouched')
    assert (tmp_path/'owned-batch/stdout.log').read_bytes()==b'actual native log'
    assert saved[-1]['post_batch_invariants']['configuration']['verified'] is not mutate_config


def test_installation_inventory_and_containment_reject_service_escape_and_pid_reuse(tmp_path):
    install=tmp_path/'Ansys';install.mkdir()
    exe=install/'solver.exe';exe.touch()
    external=tmp_path/'unrelated.exe';external.touch()
    processes=[SimpleNamespace(info={'pid':1,'name':'solver.exe','exe':str(exe),'create_time':10.,'ppid':0}),
        SimpleNamespace(info={'pid':2,'name':'unrelated.exe','exe':str(external),'create_time':10.,'ppid':0})]
    baseline=batch.native_inventory(install,process_iter=lambda _:processes)
    assert [row['process_id'] for row in baseline]==[1]
    new=dict(baseline[0],process_id=3,creation_time_unix=20.)
    assert batch.containment_observation(baseline,baseline+[new],[3])['verified']
    escaped=batch.containment_observation(baseline,baseline+[new],[])
    assert not escaped['verified'] and escaped['outside_job']==[new]
    reused=dict(baseline[0],creation_time_unix=30.)
    assert not batch.containment_observation(baseline,[reused],[])['verified']


def test_native_family_unreadable_executable_fails_closed(tmp_path):
    row=SimpleNamespace(info={'pid':5,'name':'hfss.exe','exe':None,'create_time':1.,'ppid':1})
    with pytest.raises(ValueError,match='unreadable'):
        batch.native_inventory(tmp_path,process_iter=lambda _:[row])


def test_mesher_exit_between_inventory_and_job_snapshot_is_not_escape():
    import psutil
    old=dict(process_id=89268,creation_time_unix=1791701377.727652,executable='G3dMesher.exe')
    replacement=dict(old,process_id=94248,creation_time_unix=1791701496.0544355)
    observed=batch.containment_observation([], [old,replacement], [94248])
    calls=[]
    def process(pid):
        calls.append(pid);raise psutil.NoSuchProcess(pid)
    checked=batch.recheck_exited_processes(observed,process_factory=process)
    assert checked['verified'] and checked['outside_job']==[]
    assert checked['outside_job_at_snapshot']==[old] and calls==[89268]
    assert checked['outside_job_rechecks'][0]['state']=='observed_identity_exited'
    assert checked['new_native_processes']==[old,replacement]


@pytest.mark.parametrize('state',['live','reused','unreadable'])
def test_still_live_reused_or_unreadable_outside_identity_fails_closed(state):
    import psutil
    row=dict(process_id=7,creation_time_unix=123.,executable='HFSSCOMENGINE.exe')
    observed=batch.containment_observation([], [row], [])
    def process(pid):
        if state=='unreadable':raise psutil.AccessDenied(pid)
        return SimpleNamespace(create_time=lambda:124. if state=='reused' else 123.,
                               is_running=lambda:True,status=lambda:psutil.STATUS_RUNNING)
    checked=batch.recheck_exited_processes(observed,process_factory=process)
    assert not checked['verified'] and checked['outside_job']==[row]


def test_birth_matched_process_exited_during_liveness_query():
    row=dict(process_id=7,creation_time_unix=123.,executable='G3dMesher.exe')
    observed=batch.containment_observation([], [row], [])
    process=lambda _:SimpleNamespace(create_time=lambda:123.,is_running=lambda:False)
    assert batch.recheck_exited_processes(observed,process_factory=process)['verified']


def test_profile_compute_engine_must_be_an_observed_new_job_member(tmp_path):
    engine=str(tmp_path/'HFSSCOMENGINE.exe')
    row={'process_id':7,'creation_time_unix':1.,'executable':engine}
    observation={'new_native_processes':[row],'job_active_pids':[7]}
    raw='  Executing From: '+engine+'\n'
    assert batch.profile_compute_ownership(raw,[observation])['verified']
    for observations in ([],[dict(observation,job_active_pids=[])],
                         [dict(observation,new_native_processes=[])]):
        with pytest.raises(ValueError,match='not observed'):
            batch.profile_compute_ownership(raw,observations)
    with pytest.raises(ValueError,match='no executing'):
        batch.profile_compute_ownership('Matrix Solve Cores: 8',[observation])


def test_scoped_invocation_profile_is_closed():
    good={'schema':batch.INVOCATION_SCHEMA,'resources':spec(),'retained_solution_continuation':True,
          'prior_profile_text':'retained history'}
    assert batch.invocation_controls(good)['resources']==spec()
    for change in ({'schema':'other'},{'retained_solution_continuation':False},{'prior_profile_text':''},
                   {'prior_profile_text':None},{'extra':1},{'resources':dict(spec(),gpus=1)}):
        with pytest.raises(ValueError):batch.invocation_controls(dict(good,**change))
    with pytest.raises(ValueError):batch.invocation_controls({k:v for k,v in good.items() if k!='resources'})


def test_invocation_profile_counts_only_the_current_native_process():
    from datetime import datetime,timedelta
    from simulation.test_antenna_hfss_adaptive_continuation import HEADER,profile_process
    began=datetime(2026,10,11,9,0,0);ended=began+timedelta(minutes=30)
    old=profile_process(began-timedelta(days=1),began-timedelta(hours=23),cores=8,matrix_size=2381801,
                        tetrahedra=357189,passes=[1,2,3,4])
    new=profile_process(began+timedelta(seconds=5),ended-timedelta(seconds=5),cores=32,matrix_size=3100000,
                        tetrahedra=464000,passes=[5])
    window=batch.invocation_profile(HEADER+old+new,began,ended)
    assert window['history_retained'] and window['process_count']==2 and len(window['historical_processes'])==1
    assert window['current_process']['classification']=='current' and window['historical_rows_counted_as_new_work'] is False
    assert window['current_raw']==new and window['historical_processes'][0]['status']=='Normal Completion'
    assert batch.matrix_allocations(window['current_raw'],32)['matrix_solve_core_counts']==[32]
    with pytest.raises(ValueError):batch.matrix_allocations(HEADER+old+new,32)
    assert isolation.fresh_profile_evidence(window['current_raw'],began,ended)['verified']
    with pytest.raises(ValueError):isolation.fresh_profile_evidence(HEADER+old+new,began,ended)
    assert batch.invocation_profile(HEADER+new,began,ended)['history_retained'] is False
    with pytest.raises(ValueError,match='Exactly one'):batch.invocation_profile(HEADER+old,began,ended)
    with pytest.raises(ValueError,match='Exactly one'):batch.invocation_profile(HEADER+old+new+new,began,ended)
    straddle=profile_process(began-timedelta(minutes=5),began+timedelta(minutes=5),cores=32,matrix_size=3100000,
                             tetrahedra=464000,passes=[5])
    with pytest.raises(ValueError,match='cannot be separated'):batch.invocation_profile(HEADER+straddle,began,ended)
    with pytest.raises(ValueError,match='cannot be separated'):
        batch.invocation_profile(HEADER+old+new.split('Stop Time')[0],began,ended)
    with pytest.raises(ValueError,match='precede'):batch.invocation_profile(HEADER+new+old,began,ended)
    with pytest.raises(ValueError,match='no solution-process'):batch.invocation_profile(HEADER,began,ended)
    interrupted=old.split('Stop Time')[0]+'  Solution Process                                     Terminated abnormally\n'
    window=batch.invocation_profile(HEADER+interrupted+new,began,ended)
    assert window['historical_processes'][0]['terminated_abnormally'] is True and window['current_raw']==new


def test_continuation_invocation_requires_retained_variation_and_counts_only_new_work(tmp_path,monkeypatch):
    import psutil
    from datetime import datetime,timedelta
    from simulation.adapters.hfss_construction import antenna_trace_rank
    from simulation.test_antenna_hfss_adaptive_continuation import HEADER,profile_process
    calls=[];saved=[];open_projects=['CanonicalDesign'];stamp=[];mode=['continue']
    project=tmp_path/'CanonicalDesign.aedt';project.write_text('saved project')
    config=tmp_path/'user.xml';config.write_text('untouched')
    monkeypatch.setattr(isolation,'user_config_path',lambda:config)
    monkeypatch.setattr(psutil,'cpu_count',lambda logical:56)
    monkeypatch.setattr(psutil,'virtual_memory',lambda:SimpleNamespace(total=1000,available=900))
    monkeypatch.setattr(batch,'native_inventory',lambda *a:[])
    monkeypatch.setattr(batch,'profile_compute_ownership',lambda *a:{'verified':True})
    monkeypatch.setattr(isolation,'protected_unchanged',lambda *a,**k:{'verified':True})
    monkeypatch.setattr(antenna_trace_rank,'physical_snapshot',lambda *a:{'objects':['copper','PLA','vacuum']})
    now=datetime.now()
    old=profile_process(now-timedelta(days=1),now-timedelta(hours=23),cores=8,matrix_size=2381801,
                        tetrahedra=357189,passes=[1,2,3,4])
    class DesktopApi:
        def GetRegistryString(self,key):return 'original'
        def CloseProject(self,name):calls.append(('close',name));open_projects.remove(name)
        def GetProjectList(self):return open_projects
        def OpenProject(self,path):calls.append(('open',path));open_projects.append('CanonicalDesign');return SimpleNamespace(GetName=lambda:'CanonicalDesign')
        def __getattr__(self,key):raise AssertionError('Unexpected global/native call '+key)
    desktop=SimpleNamespace(odesktop=DesktopApi(),port=55211,aedt_process_id=100)
    class Hfss:
        oproject=SimpleNamespace(GetName=lambda:'CanonicalDesign')
        odesign=SimpleNamespace(GetName=lambda:'HFSSDesign1')
        osolution=SimpleNamespace(ListVariations=lambda _:[''])
        desktop_class=SimpleNamespace(aedt_process_id=100)
        def save_project(self):return True
        def get_setup(self,name):return SimpleNamespace(name=name)
        def export_profile(self,name,variation,output_file):
            text=HEADER+old
            if mode[0]=='continue':
                text+=profile_process(stamp[0],stamp[0],cores=32,matrix_size=3100000,tetrahedra=464000,passes=[5])
            Path(output_file).write_bytes(text.encode('latin-1'));return output_file
    class Process:
        pid=222
        def wait(self,timeout):return None
    class Runner:
        def __init__(self,binding,process_factory,job_factory):self.factory=process_factory;self.job_factory=job_factory
        def run(self,argv,**kw):
            stamp.append(datetime.now());calls.append('batch');assert open_projects==[]
            self.job_factory();self.factory().wait(.05)
            return SimpleNamespace(returncode=0,stdout=b'actual native log',stderr=b'',containment_evidence=proof())
    monkeypatch.setattr(batch,'load_runner',lambda *a:(SimpleNamespace(PrivateJobSupervisorProcessRunner=Runner),
                                                    SimpleNamespace(SuspendedWindowsProcess=Process,
                                                        OwnedWindowsJob=lambda *a,**k:SimpleNamespace(active_pids=lambda:[222]))))
    backend=SimpleNamespace(process_identity=lambda pid:{'identity_readable':True,'process_id':pid,'windows_session_id':1},
        write_json_create_once=lambda path,value:(saved.append(deepcopy(value)),path.write_text('receipt')))
    options=dict(bound_runtime={'manifest_sha256':'existing-product-binding'},backend=backend,
        ownership={'process':{'process_id':100},'owned_processes':[]},protected=[],hfss_factory=lambda **kw:Hfss())
    invocation={'schema':batch.INVOCATION_SCHEMA,'resources':{'cores':32,'gpus':0,'ram_percent':15,'timeout_seconds':7200},
        'retained_solution_continuation':True,'prior_profile_text':HEADER+old}
    _,_,result=batch.run(Hfss(),desktop,SimpleNamespace(name='study_design'),document(),project,tmp_path,
                         invocation=invocation,**options)
    assert result['invocation_scope']=='retained_solution_continuation' and result['retained_variations_before_batch']==['']
    assert result['requested_cores']==32 and result['matrix_solve_core_counts']==[32] and result['observed_core_counts']==[1,32]
    assert result['native_tetrahedra_counts']==[464000] and result['native_matrix_sizes']==[3100000]
    assert result['invocation_profile']['history_retained'] is True and result['invocation_profile']['process_count']==2
    assert result['invocation_profile']['historical_rows_counted_as_new_work'] is False
    current=Path(result['invocation_profile']['current_invocation_path']).read_text(encoding='latin-1')
    assert 'Cores: 8' not in current and 'Adaptive Pass 5' in current and 'Adaptive Pass 4' not in current
    assert Path(result['profile_path']).read_text(encoding='latin-1').count('Start Time:')==2
    assert result['fresh_profile']['verified'] and result['argv'][result['argv'].index('-MachineList')+1].endswith(':1:32:15%:0')
    assert result['native_solution_process_seconds']==21 and saved[-1]['status']=='completed'
    assert calls.index(('close','CanonicalDesign'))<calls.index('batch')<calls.index(('open',str(project)))
    assert result['fresh_solve_performed'] is True and result['convergence_qualified'] is False
    # The native process skipped the new solve: the profile equals the retained history.
    mode[0]='skip';(tmp_path/'skipped').mkdir()
    with pytest.raises(ValueError,match='unchanged from the retained history'):
        batch.run(Hfss(),desktop,SimpleNamespace(name='study_design'),document(),project,tmp_path/'skipped',
                  invocation=invocation,**options)
    assert saved[-1]['status']=='failed'
    # The default initial route still refuses a project that already holds a solved variation.
    (tmp_path/'initial').mkdir()
    with pytest.raises(ValueError,match='already contains solved variations'):
        batch.run(Hfss(),desktop,SimpleNamespace(name='study_design'),document(),project,tmp_path/'initial',**options)
    assert saved[-1]['invocation_scope']=='initial_fresh_solve'
