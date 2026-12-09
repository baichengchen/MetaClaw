"""Owned single-host batch solve with session-only resource overrides.

The source-bound fresh project is closed in its owned Desktop, solved by an
exact native child in an unnamed Job, and reopened in the original Desktop.
No global DSO setter or saved-answer path is available here.
"""
from __future__ import annotations

import builtins
from datetime import datetime
import importlib.machinery
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
import types

from . import antenna_isolation as isolation


def require(ok, message):
    if not ok:
        raise ValueError('HFSS owned batch: '+message)


def controls(value):
    require(isinstance(value,dict) and set(value)=={'cores','gpus','ram_percent','timeout_seconds'},
            'Exact resource controls required')
    require(type(value['cores']) is int and 1 < value['cores'] <= 256,
            'Explicit CPU count outside native request range')
    require(type(value['gpus']) is int and value['gpus']==0,'This branch requires zero GPUs')
    require(type(value['ram_percent']) is int and 1 <= value['ram_percent'] <= 90,
            'RAM percentage must preserve host capacity')
    timeout=value['timeout_seconds']
    require(type(timeout) in (int,float) and math.isfinite(timeout) and 1<=timeout<=86400,
            'Operational timeout outside contained-runner bounds')
    return dict(value)


INVOCATION_SCHEMA='metaclaw.hfss-owned-batch-invocation/1'
TIMESTAMP='%m/%d/%Y %H:%M:%S'
_START_ROW=re.compile(r'\s*Solution Process\s+Start Time:\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}),')
_STOP_ROW=re.compile(r'\s*Stop Time:\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}),\s*Status:\s*(.*?)\s*$')


def invocation_controls(value):
    """Opt-in scoped invocation: explicit resources for one continuation of a retained solution.

    Absent from the default route; the caller declares the retained profile
    text exported before the invocation so an unchanged profile cannot pass.
    """
    require(isinstance(value,dict) and set(value)=={'schema','resources','retained_solution_continuation','prior_profile_text'},
            'Exact scoped invocation profile required')
    require(value['schema']==INVOCATION_SCHEMA,'Unknown scoped invocation schema')
    require(value['retained_solution_continuation'] is True,'Scoped invocation admits only retained-solution continuation')
    prior=value['prior_profile_text']
    require(isinstance(prior,str) and bool(prior.strip()),
            'Scoped invocation requires the retained profile text exported before this invocation')
    return {'schema':INVOCATION_SCHEMA,'resources':controls(value['resources']),
            'retained_solution_continuation':True,'prior_profile_text':prior}


def invocation_profile(raw, began_local, ended_local):
    """Isolate the one native solution process this invocation ran from retained history.

    Each process runs from its ``Start Time`` row to the next start row. A
    process that stopped (or terminated abnormally) before this invocation
    began is history and is never counted as new work. A process straddling
    the window, lacking a classifiable end, or following the current one
    cannot be separated faithfully and fails closed.
    """
    from datetime import timedelta
    lines=raw.splitlines(keepends=True)
    starts=[index for index,line in enumerate(lines) if _START_ROW.match(line)]
    require(starts,'Native profile has no solution-process start row')
    low=began_local-timedelta(seconds=1);high=ended_local+timedelta(seconds=1)
    blocks=[]
    for position,begin in enumerate(starts):
        end=starts[position+1] if position+1<len(starts) else len(lines)
        section=lines[begin:end]
        start=datetime.strptime(_START_ROW.match(section[0])[1],TIMESTAMP)
        stops=[match for match in (_STOP_ROW.match(line) for line in section) if match]
        require(len(stops)<=1,'Native solution process reports more than one stop row')
        stop=datetime.strptime(stops[0][1],TIMESTAMP) if stops else None
        abnormal=any('Terminated abnormally' in line for line in section)
        require(stop is None or start<=stop,'Native solution process stops before it starts')
        if start<low and ((stop is not None and stop<low) or (stop is None and abnormal)):
            kind='historical'
        elif low<=start and stop is not None and stop<=high:
            kind='current'
        else:
            kind='ambiguous'
        blocks.append({'index':position,'native_start_local':start.isoformat(),
            'native_stop_local':None if stop is None else stop.isoformat(),
            'status':stops[0][2] if stops else None,'terminated_abnormally':abnormal,
            'classification':kind,'rows':len(section),'section':section})
    require(all(block['classification']!='ambiguous' for block in blocks),
            'Native profile contains a solution process that cannot be separated from the current invocation window')
    current=[block for block in blocks if block['classification']=='current']
    require(len(current)==1,'Exactly one native solution process must belong to the current invocation')
    require(all(block['index']<current[0]['index'] for block in blocks if block is not current[0]),
            'Retained profile history must precede the current invocation')
    def public(block):return {key:value for key,value in block.items() if key!='section'}
    return {'schema':'metaclaw.hfss-owned-batch-invocation-profile/1','process_count':len(blocks),
        'history_retained':len(blocks)>1,
        'historical_processes':[public(block) for block in blocks if block['classification']=='historical'],
        'current_process':public(current[0]),'historical_rows_counted_as_new_work':False,
        'window':{'began_local':began_local.isoformat(),'ended_local':ended_local.isoformat(),'tolerance_seconds':1},
        'current_raw':''.join(current[0]['section'])}


TRANSITION_FAMILY={'geometry_transition_policy':'patch_eng_v2_copper_tiles_v1','copper_union':'face_connected_v1'}


def transition_family(numerics):
    """Only the explicit validated patch copper-roster edit family may batch."""
    return all(numerics.get(key)==value for key,value in TRANSITION_FAMILY.items())


def selected(simir):
    request=simir.get('metadata',{}).get('canonical_design',{}).get('request',{})
    numerics=request.get('hfss_numerics',{})
    spec=numerics.get('batch_resources')
    if spec is None:return None
    require(isolation.selected(simir),'Batch resources require owned read-only isolation')
    require(not {'retained_export','resident_fresh_repeats','iteration_channel','trace_rank_diagnostic'}
            .intersection(numerics),'Initial batch resources support one fresh evaluation only')
    # A declared transition roster is admitted only for the explicit patch
    # copper-roster family; arbitrary bounds topology edits still reject. Each
    # compiled transition case carries the same numerics without its own roster.
    require(not request.get('hfss_transitions') or transition_family(numerics),
            'Batch transitions admit only the declared patch copper-roster family')
    return controls(spec)


def arguments(executable, project_path, spec, hostname, log_path):
    spec=controls(spec)
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',hostname) is not None,
            'Invalid exact local hostname')
    project=Path(project_path).resolve(strict=True)
    require(project.suffix.lower()=='.aedt','Batch source must be an AEDT project')
    # A single task is parallelized over the declared CPU count. No automatic
    # variation/frequency distribution or license preference change is requested.
    return (str(executable),'-ng','-monitor',
        '-LogFile',str(log_path),'-Distributed','-MachineList',
        f'list={hostname}:1:{spec["cores"]}:{spec["ram_percent"]}%:0',
        '-BatchSolve','HFSSDesign1:Nominal:study_design',str(project))


def native_inventory(installation_root, *, process_iter=None):
    """Read installation process identities, never terminate by name or path."""
    import psutil
    process_iter=process_iter or psutil.process_iter
    root=os.path.normcase(str(Path(installation_root).resolve()))+os.sep
    rows=[]
    for process in process_iter(['pid','name','exe','create_time','ppid']):
        try:info=process.info
        except (psutil.NoSuchProcess,psutil.ZombieProcess):continue
        exe=info.get('exe')
        name=str(info.get('name') or '').lower()
        require(bool(exe) or not name.startswith(('ansys','hfss','mpiexec','mpid','mpexe')),
                'Native-family process executable is unreadable; containment cannot be observed')
        if exe and os.path.normcase(str(Path(exe).resolve())).startswith(root):
            require(type(info.get('pid')) is int and type(info.get('create_time')) in (int,float),
                    'Native installation process identity incomplete')
            rows.append({'process_id':info['pid'],'parent_process_id':info.get('ppid'),
                'creation_time_unix':info['create_time'],'executable':str(Path(exe).resolve()),
                'name':name})
    return sorted(rows,key=lambda row:(row['process_id'],row['creation_time_unix']))


def containment_observation(baseline, current, job_pids):
    """A new native identity must belong to the exact suspended-launch Job."""
    def identity(row):return row['process_id'],row['creation_time_unix'],row['executable']
    prior={identity(row) for row in baseline}
    created=[row for row in current if identity(row) not in prior]
    escaped=[row for row in created if row['process_id'] not in job_pids]
    return {'observed_at':datetime.now().astimezone().isoformat(timespec='milliseconds'),
        'native_processes':current,'job_active_pids':sorted(job_pids),
        'new_native_processes':created,'outside_job':escaped,'verified':not escaped}


def recheck_exited_processes(observation, *, process_factory=None):
    """Resolve only identities that exited between inventory and Job queries.

    The two OS snapshots are not atomic. A mesher can finish while its next
    stage starts, leaving the old identity in the inventory but absent from
    the later Job list. Recheck that exact PID and birth before classifying it
    as escaped. Live, reused or unreadable identities still fail closed.
    """
    import psutil
    process_factory=process_factory or psutil.Process
    checks=[];outside=[]
    for row in observation['outside_job']:
        check={'process_id':row['process_id'],'expected_creation_time_unix':row['creation_time_unix']}
        try:
            process=process_factory(row['process_id'])
            birth=process.create_time();check['observed_creation_time_unix']=birth
            if birth!=row['creation_time_unix']:
                check['state']='pid_reused_identity_unresolved'
            elif not process.is_running() or process.status()==psutil.STATUS_ZOMBIE:
                check['state']='observed_identity_exited'
            else:
                check['state']='same_identity_live'
        except (psutil.NoSuchProcess,psutil.ZombieProcess):
            check['state']='observed_identity_exited'
        except psutil.AccessDenied:
            check['state']='identity_unreadable'
        if check['state']!='observed_identity_exited':outside.append(row)
        checks.append(check)
    return dict(observation,outside_job_at_snapshot=observation['outside_job'],
                outside_job_rechecks=checks,outside_job=outside,verified=not outside)


RUNNER_NAMESPACE='_metaclaw_hfss_owned_batch'
RUNNER_MEMBERS=(('spec','license/runtime/metamaxwell/spec.py'),
    ('hfss_filter_pair.job','license/runtime/metamaxwell/hfss_filter_pair/job.py'),
    ('hfss_runtime.license_job_runner','license/runtime/metamaxwell/hfss_runtime/license_job_runner.py'))
RUNNER_MODULES=tuple(RUNNER_NAMESPACE+suffix for suffix in ('','.hfss_runtime','.hfss_filter_pair','.spec',
    '.hfss_runtime.native_protocol','.hfss_filter_pair.job','.hfss_runtime.license_job_runner'))
BINDING_ATTRIBUTE='__metaclaw_owned_batch_binding__'


def load_runner(bound_runtime, backend):
    """Reuse the already captured process primitives; no live package imports.

    One owned session may run several contained batch solves (the primary
    evaluation plus declared transitions). The first call loads the retained
    sources into the private namespace and records the exact binding: the bound
    manifest identity and each retained member's path and bytes. A later call
    with the identical binding reuses that namespace. Any other existing
    namespace (foreign binding, changed member, stale or partial roster) fails
    closed and is never deleted here. A failed first load removes only the
    entries this call created.
    """
    name=RUNNER_NAMESPACE
    require(isinstance(bound_runtime,dict) and isinstance(bound_runtime.get('manifest_sha256'),str)
            and bound_runtime['manifest_sha256'],'Bound runtime identity required')
    members=[]
    for suffix,member in RUNNER_MEMBERS:
        path,raw=backend.retained_bound_member(bound_runtime,member)
        members.append({'suffix':suffix,'member':member,'path':str(path),'raw':raw})
    binding={'manifest_sha256':bound_runtime['manifest_sha256'],
        'members':[(row['member'],row['path'],row['raw']) for row in members]}
    existing=sorted(key for key in sys.modules if key==name or key.startswith(name+'.'))
    if existing:
        record=getattr(sys.modules.get(name),BINDING_ATTRIBUTE,None)
        require(existing==sorted(RUNNER_MODULES) and isinstance(record,dict) and record.get('binding')==binding
                and all(sys.modules.get(key) is module for key,module in record['modules'].items())
                and set(record['modules'])==set(RUNNER_MODULES),
                'Batch support namespace is bound to a different or incomplete runtime')
        return record['runner'],record['primitives']
    created=[]
    def install(full, module):
        sys.modules[full]=module;created.append((full,module))
    try:
        for suffix in ('','hfss_runtime','hfss_filter_pair'):
            full=name+('.'+suffix if suffix else '')
            package=types.ModuleType(full);package.__path__=[];package.__package__=full
            package.__spec__=importlib.machinery.ModuleSpec(full,loader=None,is_package=True)
            install(full,package)
            if suffix:setattr(sys.modules[name],suffix,package)
        def load(row, *, bound_job=None):
            full=name+'.'+row['suffix']
            module=types.ModuleType(full);module.__file__=row['path'];module.__package__=full.rpartition('.')[0]
            install(full,module)
            setattr(sys.modules[module.__package__],full.rpartition('.')[2],module)
            if bound_job is not None:
                # Keep the worker's canonical import session-local. Original
                # captured workers resolve their relative import in this namespace.
                def import_bound(name, globals=None, locals=None, fromlist=(), level=0):
                    if level == 0 and name == 'metaclaw_hfss.filter_pair.job' and fromlist:
                        return bound_job
                    return __import__(name, globals, locals, fromlist, level)
                module.__dict__['__builtins__'] = dict(vars(builtins), __import__=import_bound)
            exec(compile(row['raw'],row['path'],'exec'),module.__dict__)
            return module
        protocol=load(members[0])
        install(name+'.hfss_runtime.native_protocol',protocol)
        sys.modules[name+'.hfss_runtime'].native_protocol=protocol
        primitives=load(members[1])
        runner=load(members[2], bound_job=primitives)
        setattr(sys.modules[name],BINDING_ATTRIBUTE,{'binding':binding,'runner':runner,'primitives':primitives,
            'modules':{key:sys.modules[key] for key in RUNNER_MODULES}})
        return runner,primitives
    except BaseException:
        for full,module in created:
            if sys.modules.get(full) is module:del sys.modules[full]
        raise


def job_verified(row):
    require(isinstance(row,dict) and all(row.get(key) is True for key in
        ('private_job_unnamed','job_name_absent','created_suspended','assigned_before_resume',
         'assignment_token_matches','resumed_after_query','process_close_verified',
         'job_close_verified','job_empty_query_confirmed'))
        and row.get('final_active_pids')==[] and row.get('post_exit_active_pids')==[]
        and all(row.get(key) is False for key in ('job_termination_performed','timed_out',
            'output_cap_exceeded','shell_used','global_process_action_used')),
        'Batch child ownership/normal closure is incomplete')
    for key in ('policy_before_resume','policy_after_exit'):
        policy=row.get(key,{})
        require(policy.get('kill_on_job_close') is True and policy.get('breakaway_allowed') is False
            and policy.get('silent_breakaway_allowed') is False,'Batch Job containment differs')


def matrix_allocations(raw, requested):
    rows=[line.strip() for line in raw.splitlines() if re.match(r'^\s*Matrix Solve\s+',line)]
    require(rows,'Native profile has no matrix-solve allocation rows')
    counts=[]
    for line in rows:
        found=re.findall(r'\bCores\s*:\s*(\d+)\b',line)
        require(len(found)==1 and int(found[0])==requested,
                'Matrix-solve CPU allocation differs from the declared count or is ambiguous')
        counts.append(int(found[0]))
    return {'matrix_solve_core_counts':counts,'matrix_solve_allocation_rows':rows,
            'requested_matrix_allocation_observed':True,
            'gpu_allocation_independently_observed':False}


def profile_compute_ownership(raw, observations):
    """Bind the profile's compute executable to an observed new Job member."""
    paths=sorted(set(value.strip() for value in re.findall(r'^\s*Executing From:\s*(.+)$',raw,re.M)))
    require(paths,'Native profile has no executing compute path')
    matches=[]
    for value in paths:
        target=os.path.normcase(str(Path(value).resolve()))
        candidates=[]
        for observation in observations:
            for row in observation['new_native_processes']:
                if (os.path.normcase(str(Path(row['executable']).resolve()))==target
                    and row['process_id'] in observation['job_active_pids']):
                    if row not in candidates:candidates.append(row)
        require(candidates,'Native profile compute executable was not observed inside the private Job')
        matches.append({'native_profile_executable':value,'observed_job_processes':candidates})
    return {'verified':True,'profile_compute_processes':matches,
        'scope':'Profile-reported compute engines; periodic snapshots do not enumerate every transient helper'}


def run(hfss, desktop, setup, simir, project_path, output_dir, *, bound_runtime,
        backend, ownership, protected, hfss_factory, invocation=None):
    """``invocation`` is None for the default initial fresh evaluation. The
    opt-in scoped profile (:func:`invocation_controls`) continues a retained
    solved copy at its own explicit cores and parses only the current native
    solution process; every default check is unchanged without it."""
    if invocation is None:
        spec=selected(simir);require(spec is not None,'Batch request absent')
    else:
        invocation=invocation_controls(invocation);spec=invocation['resources']
    continuing=invocation is not None
    root=Path(output_dir)/'owned-batch';root.mkdir(exist_ok=False)
    record={'schema':'metaclaw.hfss-owned-batch-solve/1','status':'failed',
        'requested_resources':spec,'global_configuration_mutation':False,
        'license_policy':'unchanged native HPC license preference; actual native checkout required',
        'fresh_solve_performed':False,'convergence_qualified':False,'files':[],
        'invocation_scope':'retained_solution_continuation' if continuing else 'initial_fresh_solve'}
    path=root/'batch-solve.yaml'
    began=time.monotonic_ns();config=isolation.configuration_snapshot()
    batch_baseline=None;observations=[];job_holder=[]
    from ... import hfss_license_gate as gate
    import psutil
    cores=psutil.cpu_count(logical=False);memory=psutil.virtual_memory()
    record['host_admission']={'physical_cores':cores,'requested_cores':spec['cores'],
        'total_memory_bytes':memory.total,'available_memory_bytes':memory.available,
        'requested_memory_limit_bytes':memory.total*spec['ram_percent']//100}
    try:
        require(type(cores) is int and spec['cores']<=cores,'Requested cores exceed observed physical CPUs')
        require(record['host_admission']['requested_memory_limit_bytes']<=memory.available,
                'Requested memory ceiling exceeds currently available host memory')
        require(setup.name=='study_design' and str(hfss.odesign.GetName())=='HFSSDesign1',
                'Batch setup/design scope differs')
        project=Path(project_path).resolve(strict=True);project_name=str(hfss.oproject.GetName())
        require(hfss.save_project() is True,'Pre-batch project save failed')
        record['pre_solve_project_size']=project.stat().st_size
        from .antenna_trace_rank import physical_snapshot
        physical_before=physical_snapshot(hfss,project,'HFSSDesign1')
        active=desktop.odesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS')
        variations=list(hfss.osolution.ListVariations('study_design : LastAdaptive'))
        if continuing:
            require(variations!=[],'Continuation batch requires the retained solved variation')
            record['retained_variations_before_batch']=variations
        else:
            require(variations==[],'Initial batch project already contains solved variations')
        desktop.odesktop.CloseProject(project_name)
        require(project_name not in list(desktop.odesktop.GetProjectList()),'Owned project remains open')
        record['project_closed_before_batch']=True
        isolation.protected_unchanged(backend,protected,owned=ownership['owned_processes'])
        argv=arguments(gate.CANONICAL_AEDT_EXECUTABLE,project,spec,socket.gethostname(),root/'native.log')
        record['argv']=list(argv)
        installation_root=Path(gate.CANONICAL_AEDT_EXECUTABLE).parent.parent
        batch_baseline=native_inventory(installation_root)
        record['native_installation_processes_before']=batch_baseline
        record['process_observation_limitations']='Periodic process snapshots supplement kernel Job containment; short-lived service-launched processes between snapshots are not exhaustively observed'
        runner_module,primitives=load_runner(bound_runtime,backend)
        last=[0.];observation_count=[0];last_signature=[None];max_gap=[0.]
        def job_factory(*args,**kwargs):
            job=primitives.OwnedWindowsJob(*args,**kwargs);job_holder.append(job);return job
        def observe():
            require(len(job_holder)==1,'Exactly one private batch Job required')
            observation=containment_observation(batch_baseline,native_inventory(installation_root),
                                                job_holder[0].active_pids())
            observation=recheck_exited_processes(observation)
            observation_count[0]+=1
            signature=(observation['native_processes'],observation['job_active_pids'])
            if signature!=last_signature[0]:
                observations.append(observation);last_signature[0]=signature
            require(observation['verified'],'New native installation process escaped the private Job; no unrelated process action is permitted')
        class ObservedProcess(primitives.SuspendedWindowsProcess):
            def wait(self,timeout_seconds):
                returned=super().wait(timeout_seconds)
                if returned is not None or time.monotonic()-last[0]>=.2:
                    now=time.monotonic()
                    if last[0]:max_gap[0]=max(max_gap[0],now-last[0])
                    last[0]=now
                    observe()
                return returned
        runner=runner_module.PrivateJobSupervisorProcessRunner(bound_runtime['manifest_sha256'],
            process_factory=ObservedProcess,job_factory=job_factory)
        start_local=datetime.now();native_start=time.monotonic_ns()
        try:
            execution=runner.run(argv,cwd=root,timeout_seconds=spec['timeout_seconds'],
                environment=dict(os.environ),max_log_bytes_per_stream=1024*1024,
                expected_executable_sha256=gate.EXACT_BASE_AEDT_SHA256)
        except BaseException as exc:
            for name in ('stdout','stderr'):
                raw=getattr(exc,name,b'');target=root/(name+'.log');target.write_bytes(raw)
                record['files'].append(str(target))
            record['containment']=getattr(exc,'containment_evidence',None)
            raise
        finally:
            record['native_elapsed_seconds']=(time.monotonic_ns()-native_start)/1e9
            record['process_containment_observations']=observations
            record['process_snapshot_count']=observation_count[0]
            record['maximum_observed_snapshot_gap_seconds']=max_gap[0]
        stop_local=datetime.now()
        for name in ('stdout','stderr'):
            target=root/(name+'.log');target.write_bytes(getattr(execution,name));record['files'].append(str(target))
        record['exit_code']=execution.returncode;record['containment']=dict(execution.containment_evidence)
        job_verified(record['containment'])
        require(execution.returncode==0,'Native batch solve returned failure; retained logs contain actual cause')
        require(observations and all(row['verified'] for row in observations),
                'Successful batch has no verified installation-process observations')
        isolation.protected_unchanged(backend,protected,owned=ownership['owned_processes'])
        require(desktop.odesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS')==active,
                'Global DSO selection changed')
        record['configuration']=isolation.configuration_unchanged(config)
        reopened=desktop.odesktop.OpenProject(str(project))
        require(reopened is not None and str(reopened.GetName())==project_name,'Solved batch project reopen failed')
        record['project_reopened']=True
        hfss=hfss_factory(version='2024.2',project=project_name,design='HFSSDesign1',new_desktop=False,
            non_graphical=True,close_on_exit=False,machine='127.0.0.1',port=desktop.port,
            aedt_process_id=desktop.aedt_process_id)
        require(hfss.desktop_class.aedt_process_id==ownership['process']['process_id'],
                'Batch result reopened outside original owned Desktop')
        physical_after=physical_snapshot(hfss,project,'HFSSDesign1')
        require(physical_after==physical_before,'Physical assignments changed during batch solve')
        # The canonical dispatcher independently reruns the production material,
        # conductor, exterior and source readbacks using its construction record.
        profile=root/'native.prof'
        returned=hfss.export_profile('study_design',variation='',output_file=str(profile))
        require(Path(str(returned)).resolve()==profile.resolve() and profile.is_file(),'Batch native profile missing')
        raw=profile.read_text(encoding='latin-1')
        if continuing:
            # Retained history stays verbatim in native.prof; only the current
            # native solution process is parsed as this invocation's work.
            require(invocation['prior_profile_text']!=raw,'Native profile is unchanged from the retained history')
            window=invocation_profile(raw,start_local,stop_local)
            current=window.pop('current_raw')
            current_path=root/'native-current-invocation.prof'
            require(not current_path.exists(),'Current invocation profile target already exists')
            current_path.write_bytes(current.encode('latin-1'))
            record['files'].append(str(current_path))
            record['invocation_profile']=dict(window,current_invocation_path=str(current_path),
                full_profile_path=str(profile),compute_ownership_scope='every executable path in the exported profile; the same pinned installation wrote any retained history')
        else:
            current=raw
        observed=isolation.profile_observations(current)
        allocation=matrix_allocations(current,spec['cores'])
        record['profile_compute_ownership']=profile_compute_ownership(raw,observations)
        freshness=isolation.fresh_profile_evidence(current,start_local,stop_local)
        record.update(status='completed',fresh_solve_performed=True,physical_readback=physical_after,
            fresh_profile=freshness,**observed,**allocation)
        solution_times=[row for row in observed['native_phase_times'] if row['phase']=='Solution Process']
        require(len(solution_times)==1,'Native profile requires one Solution Process duration')
        record['native_solution_process_seconds']=solution_times[0]['seconds']
        record['native_elapsed_scope']='batch process startup, project load, license wait, native solve and process exit'
        record['files'].append(str(profile))
        record['files']=sorted(set(record['files']+[str(p) for p in root.rglob('*') if p.is_file()]+[str(path)]))
        solve=dict(record,accepted=True,native_analyze_completed=True,native_batch_completed=True,
            analyze_setup_returned_true=False,profile_path=str(profile),
            solve_wall_seconds=record['native_elapsed_seconds'],solve_wall_scope=record['native_elapsed_scope'],
            requested_cores=spec['cores'],requested_gpus=0)
        return hfss,hfss.get_setup('study_design'),solve
    except BaseException as exc:
        record['error']={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        invariant_error=None
        record['post_batch_invariants']={}
        if batch_baseline is not None:
            try:
                final=recheck_exited_processes(containment_observation(batch_baseline,native_inventory(installation_root),[]))
                record['native_installation_processes_after']=final
                require(final['verified'],'New native installation processes remain after batch closure')
            except Exception as exc:
                record['post_batch_invariants']['native_installation']={'verified':False,'error':str(exc)}
                invariant_error=exc
        if record.get('project_closed_before_batch'):
            try:
                record['project_open_at_return']=project_name in list(desktop.odesktop.GetProjectList())
                record['project_state_policy']='Only the owned fresh project may remain closed after failure; ordinary owned Desktop cleanup follows'
            except Exception as exc:
                record['project_state_readback_error']=str(exc)
        for name,check in (
            ('configuration',lambda:isolation.configuration_unchanged(config)),
            ('protected_processes',lambda:isolation.protected_unchanged(backend,protected,owned=ownership['owned_processes']))):
            try:record['post_batch_invariants'][name]=check()
            except Exception as exc:
                record['post_batch_invariants'][name]={'verified':False,'error':str(exc)}
                invariant_error=exc
        if invariant_error is not None and 'error' not in record:
            record['status']='failed'
            record['error']={'type':type(invariant_error).__name__,'message':str(invariant_error)}
        else:
            invariant_error=None  # Preserve the original failure and its traceback.
        record['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        record['files']=sorted(set(record['files']+[str(p) for p in root.rglob('*') if p.is_file()]+[str(path)]))
        backend.write_json_create_once(path,record)
        if invariant_error is not None:raise invariant_error
