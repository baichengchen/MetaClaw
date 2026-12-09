"""No SSH/GPU/native: immutable package and owned lifecycle failure controls."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import json
import os
import subprocess
import sys
import time
import io

import pytest

from metaclaw_solvers.rfic_inverse import candidate_gpu_stage60 as stage
from metaclaw_solvers.rfic_inverse import candidate_gpu_prepare60 as prepare
from metaclaw_solvers.rfic_inverse import candidate_gpu_remote60 as remote
from metaclaw_solvers.rfic_inverse import candidate_gpu_transport60 as transport
from metaclaw_solvers.rfic_inverse.tests.test_candidate_gpu_contract60 import binding,files


def test_default_entrypoints_do_not_connect_or_dispatch(capsys):
    assert stage.main([])==0 and prepare.main([])==0
    text=capsys.readouterr().out
    assert 'prepare_only' in text and 'proposal_only' in text


def test_explicit_wait_and_canonical_remote_entrypoint():
    command=stage.dispatch_command('/home/baicheng/metaclaw_runs/rfic60-pro6000-candidate-control')
    assert command.startswith('exec setsid --wait env PYTHONPATH=')
    assert ' -m metaclaw_solvers.rfic_inverse.candidate_gpu_remote60 ' in command
    assert 'pro6000_remote.py' not in command


def test_complete_remote_capture_imports_without_repository(tmp_path):
    source=Path(__file__).resolve().parents[3];capture=tmp_path/'python'
    rows=stage.capture_remote(source,capture,lambda:None)
    assert len(rows)==9
    env=os.environ.copy();env.update(PYTHONPATH=str(capture),PYTHONDONTWRITEBYTECODE='1')
    code="import importlib; names="+repr(stage.REMOTE_MODULES)+"; [importlib.import_module('metaclaw_solvers.rfic_inverse.'+n) for n in names]; print('closed imports')"
    result=subprocess.run([sys.executable,'-B','-c',code],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert result.stdout.strip()=='closed imports'
    with pytest.raises(FileExistsError):stage.capture_remote(source,capture,lambda:None)


def test_remote_leader_exit_still_closes_owned_descendants(monkeypatch):
    who=dict(group_id=10);child=mock.Mock();child.returncode=0
    samples=iter([[dict(pid=11)]])
    members=mock.Mock(side_effect=lambda who:next(samples,[]))
    monkeypatch.setattr(remote,'owned_members',members)
    signal=mock.Mock();monkeypatch.setattr(remote.os,'killpg',signal,raising=False)
    result=remote.kill_owned(child,who,1)
    signal.assert_called_once();assert signal.call_args.args[0]==10
    child.wait.assert_called_once();assert result==dict(reaped=True,returncode=0)


def test_live_child_without_identity_refuses_group_signal(monkeypatch):
    child=mock.Mock();child.poll.return_value=None
    signal=mock.Mock();monkeypatch.setattr(remote.os,'killpg',signal,raising=False)
    with pytest.raises(RuntimeError,match='No captured'):remote.kill_owned(child,None,1)
    signal.assert_not_called()


def test_transport_inventory_rejects_traversal_and_finite_deadline():
    sftp=mock.Mock();sftp.listdir_attr.return_value=[SimpleNamespace(filename='../foreign')]
    with pytest.raises(ValueError,match='Unsafe'):transport.remote_tree(sftp,'/owned',deadline=time.monotonic()+1)
    with pytest.raises(TimeoutError):transport.remote_tree(sftp,'/owned',deadline=0)


def test_failed_preparation_never_becomes_dispatchable(tmp_path):
    (tmp_path/'completion.json').write_text(json.dumps(dict(schema=prepare.SCHEMA,status='gpu_preparation_failed')))
    (tmp_path/'prepared-inputs.json').write_text('{}')
    with pytest.raises(ValueError):prepare.read_prepared(tmp_path)


@pytest.mark.parametrize('change',[None,'producer','downloaded_allocation','cleanup_error'])
def test_symbolic_factor_admission_keeps_exact_original_operation(tmp_path,monkeypatch,change):
    """Manufactured closure tests binding only; native replay has separate controls."""
    b=binding();symbolic=stage.contract.resource_plan(b,analysis_only=True)
    factor=stage.contract.resource_plan(b,analysis_only=False)
    ac=str(tmp_path/'ac');producer=str(tmp_path/'assembly');root=tmp_path/'symbolic';(root/'remote').mkdir(parents=True)
    allocation=dict(inputs=b,plan=symbolic,native_ac_operation=ac,assembly_operation=producer)
    proof={'manufactured_symbolic_control':True}
    rows={'completion.json':dict(status='native_process_completed_download_complete',failure=None,
            analysis_only=True,native_process_completed=True,download_complete=True,all_owned_processes_gone=True),
        'allocation.json':allocation,'remote/allocation.json':allocation,
        'remote/envelope-result.json':dict(failure=None,native_process_completed=True,native_process_returncode=0,
            analysis_only=True,cleanup=dict(reaped=True,returncode=0)),
        'download.json':dict(complete=True),'transport-result.json':dict(returncode=0),
        'cleanup.json':dict(all_owned_processes_gone=True,remote_returncode=0,
            after=dict(all_owned_processes_gone=True,supervisor_alive=False,live_children=[])),
        'analysis-readback.json':proof}
    for name,value in rows.items():(root/name).write_text(json.dumps(value))
    calls=[]
    monkeypatch.setattr(stage,'replay_candidate',lambda *a:(calls.append('symbolic replay') or proof))
    monkeypatch.setattr(stage,'admit_factor_record',lambda *a:None)
    if change=='producer':producer=str(tmp_path/'other-assembly')
    elif change=='downloaded_allocation':
        altered=dict(allocation,assembly_operation=str(tmp_path/'other-assembly'))
        (root/'remote/allocation.json').write_text(json.dumps(altered))
    elif change=='cleanup_error':
        altered=dict(rows['cleanup.json'],error='late cleanup transport error')
        (root/'cleanup.json').write_text(json.dumps(altered))
    if change:
        with pytest.raises(ValueError):stage.symbolic_admission(root,b,factor,ac,producer)
        assert calls==[]
    else:
        result=stage.symbolic_admission(root,b,factor,ac,producer)
        assert result['readback']==proof and calls==['symbolic replay']


def test_staging_connection_failure_keeps_no_dispatch_receipt(tmp_path,monkeypatch):
    b=binding();apf,sidecar,exe=files(tmp_path,b)
    ready=dict(binding=b,apf=str(apf),sidecar=str(sidecar),executable=str(exe),
        assembly_operation=str(tmp_path/'assembly'),native_lineage={'AC_operation':str(tmp_path/'ac')})
    monkeypatch.setattr(stage,'read_prepared',lambda _:ready)
    prepared=tmp_path/'prepared';prepared.mkdir()
    for name in ('allocation.json','completion.json','prepared-inputs.json'):(prepared/name).write_text('{}')
    compiled=tmp_path/'compiled';compiled.mkdir()
    for name in stage.COMPILED_FILES:(compiled/name).write_text('controlled source extent')
    attempts=[]
    def refuse():attempts.append(1);raise ConnectionError('controlled unavailable transport')
    out=tmp_path/'new'
    result=stage.run_stage(prepared_directory=prepared,out=out,source_root=Path(__file__).resolve().parents[3],
        compiled_source=compiled,connect=refuse,analysis_only=True)
    assert attempts==[1] and result['status']=='staging_failed_no_dispatch'
    assert not result['dispatch_attempted'] and result['all_owned_processes_gone']
    assert json.loads((out/'completion.json').read_text())==result
    assert (out/'allocation.json').is_file()
    with pytest.raises(FileExistsError):stage.run_stage(prepared_directory=prepared,out=out,
        source_root=Path(__file__).resolve().parents[3],compiled_source=compiled,connect=refuse,analysis_only=True)


def test_factor_without_original_symbolic_refuses_before_transport(tmp_path,monkeypatch):
    monkeypatch.setattr(stage,'read_prepared',lambda _:dict(binding=binding(),native_lineage={'AC_operation':'original'}))
    connect=mock.Mock()
    with pytest.raises(ValueError,match='symbolic'):stage.run_stage(prepared_directory=tmp_path,out=tmp_path/'fresh',
        source_root=tmp_path,compiled_source=tmp_path,connect=connect,analysis_only=False)
    connect.assert_not_called();assert not (tmp_path/'fresh').exists()


def test_readonly_remote_disk_is_admitted_before_upload():
    p={'fresh_remote_disk_bytes':100}
    client=mock.Mock();stdout=io.BytesIO(b'Filesystem 1B-blocks Used Available Use% Mounted\n/dev/data 1000 100 900 10% /home\n')
    stdout.channel=mock.Mock();stdout.channel.recv_exit_status.return_value=0
    client.exec_command.return_value=(None,stdout,io.BytesIO())
    r=stage.remote_disk_precheck(client,p,time.monotonic()+10)
    assert r['available_bytes']==900 and r['before_input_upload']
    assert client.exec_command.call_args.args[0].startswith('df -PB1 -- ')
    client.open_sftp.assert_not_called()


@pytest.mark.parametrize('fault',['interruption','download','cleanup','deadline',
    'cleanup_return','cleanup_after','cleanup_supervisor','cleanup_children','cleanup_error','cleanup_unverified'])
def test_dispatched_failures_and_deadline_never_receive_success_status(tmp_path,monkeypatch,fault):
    b=binding();apf,sidecar,exe=files(tmp_path,b)
    ready=dict(binding=b,apf=str(apf),sidecar=str(sidecar),executable=str(exe),
        assembly_operation=str(tmp_path/'assembly'),native_lineage={'AC_operation':str(tmp_path/'ac')})
    monkeypatch.setattr(stage,'read_prepared',lambda _:ready)
    prepared=tmp_path/'prepared';prepared.mkdir()
    for name in ('allocation.json','completion.json','prepared-inputs.json'):(prepared/name).write_text('{}')
    compiled=tmp_path/'compiled';compiled.mkdir()
    for name in stage.COMPILED_FILES:(compiled/name).write_text('controlled source extent')
    stats={};client=mock.Mock();sftp=mock.Mock();client.open_sftp.return_value=sftp
    sftp.put.side_effect=lambda local,remote,**kw:stats.update({remote:Path(local).stat().st_size})
    sftp.stat.side_effect=lambda path:SimpleNamespace(st_size=stats[path])
    context=mock.Mock();context.__enter__=mock.Mock(return_value=client);context.__exit__=mock.Mock(return_value=False)
    channel=mock.Mock();channel.exit_status_ready.return_value=True;channel.recv_ready.return_value=False
    channel.recv_stderr_ready.return_value=False;channel.recv_exit_status.return_value=0
    if fault=='interruption':client.exec_command.side_effect=ConnectionError('controlled interruption at dispatch')
    else:client.exec_command.return_value=(None,SimpleNamespace(channel=channel),None)
    monkeypatch.setattr(stage,'remote_disk_precheck',lambda *args:dict(before_input_upload=True))
    def download(client,remote,out,deadline,**kw):
        if fault=='download':raise FileNotFoundError('controlled incomplete download')
        d=out/'remote';d.mkdir()
        (d/'envelope-result.json').write_text(json.dumps(dict(failure=None,native_process_completed=True,
            native_process_returncode=0,analysis_only=True,cleanup=dict(reaped=True,returncode=0))))
        return dict(complete=True)
    monkeypatch.setattr(stage,'download_evidence',download)
    monkeypatch.setattr(stage,'replay_candidate',lambda *args:dict(symbolic_readback_passed=True))
    actual=time.monotonic;offset=[0.]
    monkeypatch.setattr(stage.time,'monotonic',lambda:actual()+offset[0])
    def cleanup(*args):
        if fault=='deadline':offset[0]=2000.
        result=dict(all_owned_processes_gone=fault!='cleanup',remote_returncode=0,
            after=dict(all_owned_processes_gone=True,supervisor_alive=False,live_children=[]))
        if fault=='cleanup_return':result['remote_returncode']=1
        elif fault=='cleanup_after':result['after']['all_owned_processes_gone']=False
        elif fault=='cleanup_supervisor':result['after']['supervisor_alive']=True
        elif fault=='cleanup_children':result['after']['live_children']=[dict(pid=123)]
        elif fault=='cleanup_error':result['error']='late transport close error'
        elif fault=='cleanup_unverified':result['status']='cleanup-unverified'
        return result
    monkeypatch.setattr(stage,'cleanup_owned',cleanup)
    out=tmp_path/'operation'
    r=stage.run_stage(prepared_directory=prepared,out=out,source_root=Path(__file__).resolve().parents[3],
        compiled_source=compiled,connect=lambda:context,analysis_only=True)
    assert r['dispatch_attempted'] and r['failure'] is not None
    assert r['status']!='native_process_completed_download_complete'
    if fault.startswith('cleanup'):
        assert r['status']=='dispatched_cleanup_unknown' and not r['all_owned_processes_gone']
    elif fault=='deadline':assert r['status']=='native_process_completed_wrapper_failed'
    else:assert r['status']=='dispatched_unknown'
    assert json.loads((out/'completion.json').read_text())==r


@pytest.mark.parametrize('fault',[None,'context_exit','remote_return','stderr','nonobject'])
def test_cleanup_transport_retains_late_failure_even_after_true_owned_roster(tmp_path,fault):
    original=dict(mode='cancel',all_owned_processes_gone=True,
        after=dict(all_owned_processes_gone=True,supervisor_alive=False,live_children=[]))
    raw=json.dumps([] if fault=='nonobject' else original).encode()
    stdout=io.BytesIO(raw);stdout.channel=mock.Mock()
    stdout.channel.recv_exit_status.return_value=1 if fault=='remote_return' else 0
    client=mock.Mock();client.exec_command.return_value=(None,stdout,io.BytesIO(b'controlled stderr' if fault=='stderr' else b''))
    context=mock.Mock();context.__enter__=mock.Mock(return_value=client)
    context.__exit__=mock.Mock(side_effect=ConnectionError('controlled close failure') if fault=='context_exit' else None,return_value=False)
    result=transport.cleanup_owned(lambda:context,'/owned',tmp_path,5)
    assert json.loads((tmp_path/'cleanup.json').read_text())==result
    if fault is None:assert stage.contract.validate_cleanup(result) is result
    else:
        assert result['status']=='cleanup-unverified' and result['error']
        with pytest.raises(ValueError):stage.contract.validate_cleanup(result)
        if fault!='nonobject':assert result['all_owned_processes_gone'] is True
