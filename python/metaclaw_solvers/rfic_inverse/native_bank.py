"""Campaign-accounted isolated builds using the existing owned PNGF worker.

Credentials stay in the established private credential/preset machinery. This
adapter preserves unrelated processes and never reuses an antenna matrix.
"""
from pathlib import Path
import io
import math
from pathlib import PurePosixPath
import shlex
import stat
import time
import uuid
import zipfile
from metaclaw_core import yaml_io
from .native_bank_worker import worker_deadlines


PROFILE_SCHEMA='metahz.rfic-native-execution-profile/1'


def execution_profile(ledger, requested=None):
    """Load the campaign owner's measured operational policy without resetting it.

    A comparison can turn hybrid storage off or use smaller limits. It cannot
    silently select another host, GPU, executable, or larger allocation.
    """
    path=ledger.store.root/'recovery/execution-profile-001.yaml'
    selected=path.parent/'execution-profile-current.yaml'
    if requested is None and selected.is_file():
        pointer=yaml_io.read_yaml(selected)
        if (not isinstance(pointer,dict) or pointer.get('schema')!='metahz.rfic-native-execution-profile-selection/1'
                or pointer.get('campaign_id')!=ledger.allocation['campaign_id']):
            raise ValueError('Current native execution profile selection is not bound to this campaign')
        name=pointer.get('profile_file')
        if (not isinstance(name,str) or PurePosixPath(name).name!=name
                or not name.startswith('execution-profile-') or not name.endswith('.yaml')
                or name=='execution-profile-current.yaml'):
            raise ValueError('Current native execution profile must name a retained sibling profile')
        path=path.parent/name
        if not path.is_file():raise ValueError('Selected native execution profile does not exist')
    if path.is_file():
        admitted=yaml_io.read_yaml(path)
        if requested is not None:
            identity=('host_index','device','transport','wsl_distro','remote_base','python_executable','retained_toolchain','use_cuda_register_memory')
            for saved in sorted(path.parent.glob('execution-profile-*.yaml')):
                if saved.name=='execution-profile-current.yaml':continue
                candidate=yaml_io.read_yaml(saved)
                if all(candidate.get(k)==requested.get(k) for k in identity):
                    admitted=candidate;break
    else:
        admitted=dict(schema=PROFILE_SCHEMA,campaign_id=ledger.allocation['campaign_id'],host_index=0,device=0,
            device_budget_gib=12,host_budget_gib=32,memory_mode='device',
            remote_base='/home/baicheng/metaclaw_runs/rfic-inverse-20260921',
            python_executable='/home/baicheng/metaclaw_runs/pngf-cudss-benchmark-20260906/venv/bin/python',
            retained_toolchain='/home/baicheng/metaclaw_runs/pngf-pipeline-20260912-v1')
    value=dict(admitted if requested is None else requested)
    required={'schema','campaign_id','host_index','device','device_budget_gib','host_budget_gib',
              'memory_mode','remote_base','python_executable','retained_toolchain'}
    for profile in (admitted,value):
        if not isinstance(profile,dict) or not required<=profile.keys() or profile['schema']!=PROFILE_SCHEMA:
            raise ValueError('Explicit admitted native execution profile required')
        if profile['campaign_id']!=ledger.allocation['campaign_id']:
            raise ValueError('Native execution profile belongs to another campaign')
        if any(type(profile[k]) is not int or profile[k]<0 for k in ('host_index','device')):
            raise ValueError('Nonnegative owned host/GPU ordinals required')
        if profile['memory_mode'] not in ('device','hybrid'):
            raise ValueError('Native memory mode must be device or hybrid')
        if profile.get('transport','ssh') not in ('ssh','wsl'):
            raise ValueError('Unknown native worker transport')
        if type(profile.get('use_cuda_register_memory',True)) is not bool:
            raise ValueError('Explicit native registration policy required')
        if profile.get('transport')=='wsl':
            distro=profile.get('wsl_distro')
            if not isinstance(distro,str) or not distro or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in distro):
                raise ValueError('Explicit admitted WSL distribution required')
        for k in ('device_budget_gib','host_budget_gib'):
            if type(profile[k]) not in (int,float) or not math.isfinite(profile[k]) or profile[k]<=0:
                raise ValueError('Finite positive native memory limits required')
        for k in ('remote_base','python_executable','retained_toolchain'):
            v=profile[k]
            if not isinstance(v,str) or not PurePosixPath(v).is_absolute() or '..' in PurePosixPath(v).parts or any(c in v for c in '\n\r\0'):
                raise ValueError('Concrete absolute native worker/toolchain paths required')
    for k in required-{'memory_mode','device_budget_gib','host_budget_gib'}:
        if value[k]!=admitted[k]:raise ValueError('Native profile differs from the campaign owner admission')
    for k in ('transport','wsl_distro','worker_environment','use_cuda_register_memory'):
        if value.get(k)!=admitted.get(k):raise ValueError('Native transport/environment differs from the campaign owner admission')
    for k in ('device_budget_gib','host_budget_gib'):
        if value[k]>admitted[k]:raise ValueError('Native profile exceeds the admitted memory limit')
    if value['memory_mode']=='hybrid' and admitted['memory_mode']!='hybrid':
        raise ValueError('Hybrid memory requires explicit campaign owner admission')
    return value


class OwnedNativeBank:
    def __init__(self,ledger,execution_profile=None):
        self.ledger=ledger
        self.repository=Path(__file__).resolve().parents[3]
        self.execution_profile=globals()['execution_profile'](ledger,execution_profile)

    @staticmethod
    def terminate_owned(client,remote):
        """Terminate only the verified session created for this exact directory."""
        code='''import os,signal,time
from pathlib import Path
root=Path(REMOTE)
for _ in range(20):
    if (root/'owned-timeout.pid').is_file():break
    time.sleep(.1)
pid=int((root/'owned-timeout.pid').read_text())
try:
    command=Path('/proc/'+str(pid)+'/cmdline').read_bytes()
    if os.getpgid(pid)!=pid or os.readlink('/proc/'+str(pid)+'/cwd')!=str(root) or b'timeout' not in command or str(root/'run.py').encode() not in command:
        raise RuntimeError('Owned process-group identity mismatch; no signal sent')
    os.killpg(pid,signal.SIGTERM)
except ProcessLookupError:
    print('already_exited');raise SystemExit(0)
except FileNotFoundError:
    print('already_exited');raise SystemExit(0)
for _ in range(20):
    try:os.killpg(pid,0)
    except ProcessLookupError:print('terminated');raise SystemExit(0)
    time.sleep(.25)
try:os.killpg(pid,signal.SIGKILL)
except ProcessLookupError:pass
print('terminated_after_kill')
'''.replace('REMOTE',repr(remote))
        _,stdout,stderr=client.exec_command('python3 -c '+shlex.quote(code),timeout=12)
        if stdout.channel.recv_exit_status()!=0:raise RuntimeError('Owned native cancellation could not be confirmed')
        return stdout.read().decode().strip()

    def prepare(self,scene,frequencies_Hz,destination,*,family='qualification',cancel_check=None,projections=None,recover_coherent=False,small_failure_state=False,retain_evidence=False,timeout_seconds=None):
        remaining=self.ledger.snapshot()['remaining_seconds']
        admitted=min(1200,self.ledger.allocation['per_job_seconds'],math.floor(remaining))
        if timeout_seconds is None:timeout_seconds=admitted
        if type(timeout_seconds) is not int or timeout_seconds>admitted:
            raise ValueError('Native timeout exceeds the finite remaining allocation')
        worker_deadlines(timeout_seconds)
        with self.ledger.run(family=family,case='RFIC finite-material native PNGF bank',engine='existing-PNGF-native-cuDSS',
                timeout_seconds=timeout_seconds,heavy=True,resources={}) as receipt:
            destination=self._prepare(scene,frequencies_Hz,destination,cancel_check=cancel_check,projections=projections,
                recover_coherent=recover_coherent,small_failure_state=small_failure_state,retain_evidence=retain_evidence,
                receipt=receipt,timeout_seconds=timeout_seconds,operation_started=time.monotonic())
        yaml_io.write_yaml(Path(destination)/'execution.yaml',receipt)
        return destination

    def _prepare(self,scene,frequencies_Hz,destination,*,cancel_check,projections,recover_coherent,small_failure_state,
                 retain_evidence,receipt,timeout_seconds,operation_started):
        root=self.repository;dest=Path(destination)
        if cancel_check and cancel_check():raise InterruptedError('Cancelled before native staging')
        source_count=len(scene['selected_edges']) if projections is None else projections['count']
        streamed_count=0 if projections is None else len(projections.get('stream_update_indices',[]))
        dimension=streamed_count+source_count+len(scene['field_observations'])
        predicted_bytes=dimension*dimension*16*len(frequencies_Hz)
        if type(retain_evidence) is not bool:raise ValueError('Explicit retained native evidence flag required')
        state_budget=0
        if retain_evidence:
            if projections is None or streamed_count:raise ValueError('Full native evidence requires independent projected ports without update RHS')
            counts=[len(axis)-1 for axis in scene['axes_m']]
            unknowns=sum(counts[q]*(counts[(q+1)%3]-1)*(counts[(q+2)%3]-1) for q in range(3))
            # Conservative original curl-curl CSR/EH/material/vector storage;
            # native per-artifact caps and actual transfer limits also apply.
            predicted_bytes+=(unknowns*(1024+48*source_count))*len(frequencies_Hz)
            state_budget=self.ledger.allocation['bank_storage_bytes']//4
            if (unknowns+dimension)*source_count*48*len(frequencies_Hz)>state_budget:
                raise ValueError('Full high/low/source state exceeds the explicit evidence storage allocation')
        if predicted_bytes+128*2**20>self.ledger.allocation['bank_storage_bytes']:
            raise ValueError('Requested native frequency banks exceed finite storage before launch; streaming admission is required')
        if dest.exists():raise FileExistsError('Fresh native bank output already exists')
        dest.mkdir(parents=True)
        profile=self.execution_profile
        remote=profile['remote_base']+'/native_'+uuid.uuid4().hex[:12]
        payload=io.BytesIO()
        with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED) as archive:
            for base in ('python/metaclaw_core','python/metaclaw_solvers/pngf_reference'):
                for path in (root/base).rglob('*'):
                    if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py','.hpp','.h','.cpp','.yaml'):
                        archive.write(path,path.relative_to(root).as_posix())
            for relative in ('python/metaclaw_solvers/__init__.py','python/metaclaw_solvers/workspace_geometry.py'):
                archive.write(root/relative,relative)
        request=dict(scene=scene,frequencies_Hz=list(frequencies_Hz),execution_profile=profile,operation_timeout_seconds=timeout_seconds)
        if type(recover_coherent) is not bool:raise ValueError('Explicit coherent recovery flag required')
        request['recover_coherent']=recover_coherent
        if type(small_failure_state) is not bool:raise ValueError('Explicit small failure-state diagnostic flag required')
        request['small_failure_state']=small_failure_state
        request['retain_state_budget_bytes']=state_budget
        if projections is not None:request['projections']=projections
        yaml_io.write_yaml(dest/'request.yaml',request,max_bytes=32*2**20)
        if retain_evidence:
            (dest/'staged-source.zip').write_bytes(payload.getvalue())
            with zipfile.ZipFile(payload) as archive:
                yaml_io.write_yaml(dest/'staged-source-manifest.yaml',dict(schema='metahz.native-staged-source-list/1',
                    identity_method='Retained original files and byte counts; no derived digest',
                    files=[dict(path=i.filename,bytes=i.file_size) for i in archive.infolist()]),overwrite=False,max_bytes=32*2**20)
        if profile.get('transport')=='wsl':
            from .native_wsl import WslClient
            client=WslClient(profile['wsl_distro'])
        else:
            from promptTraining.gemma4.specialists.campaign_owned_servers import _credential_records
            from simulation.remote_llm import RemotePresetStore,connect_ssh
            record=_credential_records(root/'sshInfo.txt')[profile['host_index']]
            for preset in RemotePresetStore(root/'.metaclaw/runtime/remote-llm-presets.yaml').read()['presets'].values():
                if preset['host']==record['host'] and preset['port']==record['port']:
                    record['host_key']=preset.get('host_key');break
            client=connect_ssh(record)
        sftp=client.open_sftp()
        try:
            sftp.mkdir(remote)
            with sftp.open(remote+'/source.zip','wb') as output:output.write(payload.getvalue())
            sftp.put(str(dest/'request.yaml'),remote+'/request.yaml')
            sftp.put(str(Path(__file__).with_name('native_bank_worker.py')),remote+'/run.py')
            unpack='import zipfile;zipfile.ZipFile('+repr(remote+'/source.zip')+').extractall('+repr(remote)+')'
            _,stdout,stderr=client.exec_command('python3 -c '+shlex.quote(unpack),timeout=30)
            if stdout.channel.recv_exit_status()!=0:raise RuntimeError('Native source staging failed')
            resources=dict(host_index=profile['host_index'],device=profile['device'],memory_mode=profile['memory_mode'],
                execution_profile=profile,gpu_memory_bytes=int(profile['device_budget_gib']*2**30),
                host_memory_bytes=int(profile['host_budget_gib']*2**30),
                frequencies_Hz=list(frequencies_Hz),bank_rhs=source_count,selected_edge_count=len(scene['selected_edges']),
                streamed_update_rhs=streamed_count,streamed_total_rhs=(streamed_count+source_count if streamed_count else 0),
                factor_schur_dimension=source_count+len(scene['field_observations']),maximum_resident_rhs=1,
                independent_port_rhs=len(scene['ports']),
                coherent_state_rhs=len(frequencies_Hz) if recover_coherent else 0,
                native_banks=len(frequencies_Hz),remote_directory=remote,geometry_revision=scene['revision'])
            receipt['resources'].update(resources)
            elapsed=time.monotonic()-operation_started
            limits=worker_deadlines(timeout_seconds,elapsed)
            request['prelaunch_elapsed_seconds']=elapsed
            yaml_io.write_yaml(dest/'request.yaml',request,max_bytes=32*2**20,overwrite=True)
            sftp.put(str(dest/'request.yaml'),remote+'/request.yaml')
            receipt['resources']['prelaunch_elapsed_seconds']=elapsed
            receipt['resources']['nested_deadlines']=limits
            if cancel_check and cancel_check():raise InterruptedError('Cancelled before native launch')
            command='cd '+shlex.quote(remote)+' && (env PYTHONPATH='+shlex.quote(remote+'/python')+' PYTHONDONTWRITEBYTECODE=1 setsid timeout --signal=TERM --kill-after=10s '+str(limits['watchdog_seconds'])+'s '+shlex.quote(profile['python_executable'])+' '+shlex.quote(remote+'/run.py')+' > launch.log 2>&1 & owned_pid=$!; printf "%s\\n" "$owned_pid" > owned-timeout.pid; wait "$owned_pid")'
            receipt['resources']['command']=command
            _,stdout,stderr=client.exec_command(command,timeout=limits['transport_seconds'])
            start=time.monotonic()
            while not stdout.channel.exit_status_ready():
                if cancel_check and cancel_check():
                    receipt['resources']['cancellation']=self.terminate_owned(client,remote)
                    raise InterruptedError('Cancelled verified owned native process group')
                if time.monotonic()-start>limits['transport_seconds']:
                    receipt['resources']['timeout_cleanup']=self.terminate_owned(client,remote)
                    raise TimeoutError('Isolated native worker outer deadline exceeded')
                time.sleep(.5)
            code=stdout.channel.recv_exit_status();receipt['resources']['exit_code']=code
            copied=0
            def download(folder,target):
                nonlocal copied
                target.mkdir(parents=True,exist_ok=True)
                for row in sftp.listdir_attr(folder):
                    source=folder+'/'+row.filename
                    if stat.S_ISDIR(row.st_mode):
                        if row.filename!='python' and (row.filename!='source' or retain_evidence):download(source,target/row.filename)
                    elif row.filename!='source.zip':
                        if copied+row.st_size>self.ledger.allocation['bank_storage_bytes']:
                            raise ValueError('Native artifacts exceed the finite campaign storage allowance')
                        copied+=row.st_size
                        def progress(transferred,total):
                            if time.monotonic()-operation_started>timeout_seconds:raise TimeoutError('Native artifact transfer exhausted operation deadline')
                            if cancel_check and cancel_check():raise InterruptedError('Cancelled during completed-bank artifact transfer')
                        sftp.get(source,str(target/row.filename),callback=progress)
            download(remote,dest)
            receipt['resources']['downloaded_bytes']=copied
            if code:raise RuntimeError('Native PNGF bank failed; inspect retained '+str(dest/'launch.log'))
            result=yaml_io.read_yaml(dest/'native-result.yaml',max_bytes=32*2**20)
            if result.get('solver_completed') is not True:raise RuntimeError('Native completion receipt missing')
            return dest
        finally:
            sftp.close();client.close()
