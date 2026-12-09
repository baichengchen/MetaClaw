import ctypes
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from metaclaw_solvers.rfic_inverse import candidate_stage_process60 as process


def test_default_and_status_never_dispatch(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(process,'run_stage',lambda **kw:pytest.fail('Default dispatched'))
    assert process.main([])==0
    assert json.loads(capsys.readouterr().out)['native_execution'] is False
    assert process.main(['--status',str(tmp_path)])==0
    assert json.loads(capsys.readouterr().out)=={'status':'not_closed'}


def test_complete_captured_python_closure_imports_without_repository(tmp_path):
    source_root=Path(process.__file__).resolve().parents[2]
    target=tmp_path/'python'
    roster=process._capture_source(source_root,target)
    assert any(row['path']=='metaclaw_core/ado/campaign.py' for row in roster)
    env=os.environ.copy();env.update(PYTHONPATH=str(target),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([sys.executable,'-B','-m',
        'metaclaw_solvers.rfic_inverse.candidate_stage_process60'],cwd=tmp_path,env=env,
        capture_output=True,text=True,timeout=20,check=True)
    assert json.loads(result.stdout)['status']=='prepared_only'
    assert not (tmp_path/'allocation.json').exists()


def test_input_expansion_is_bounded_before_json(tmp_path):
    path=tmp_path/'large.json.gz'
    with gzip.open(path,'wb') as stream:stream.write(b'['+b' '*4096+b']')
    with pytest.raises(MemoryError,match='Expanded'):
        process._read(path,1024)


@pytest.mark.parametrize('ids',[[],[100,102,103]])
def test_kernel_owned_roster_includes_descendants_after_leader_exit(ids):
    def query(handle,kind,buffer,length,returned):
        assert handle==123 and kind==3
        header=(ctypes.c_uint32*2)(len(ids),len(ids))
        ctypes.memmove(buffer,header,8)
        bank=(ctypes.c_size_t*len(ids))(*ids)
        ctypes.memmove(ctypes.addressof(buffer)+8,bank,ctypes.sizeof(bank))
        return 1
    fake=SimpleNamespace(_job=123,_api=SimpleNamespace(QueryInformationJobObject=query))
    assert process._job_ids(fake)==ids


def test_incomplete_kernel_roster_cannot_claim_cleanup():
    def query(handle,kind,buffer,length,returned):
        ctypes.memmove(buffer,(ctypes.c_uint32*2)(2,1),8)
        return 1
    with pytest.raises(RuntimeError,match='Complete bounded'):
        process._job_ids(SimpleNamespace(_job=123,_api=SimpleNamespace(QueryInformationJobObject=query)))


@pytest.mark.parametrize('event',['subprocess.Popen','os.system','os.posix_spawn','os.spawnv',
    'socket.__new__','socket.connect','socket.getaddrinfo'])
def test_worker_no_child_no_network_guard(event):
    with pytest.raises(RuntimeError,match='forbids'):
        process._execution_audit(event,())
    assert process._execution_audit('ctypes.dlopen',('pinned.dll',)) is None
    assert process._execution_audit('open',('owned.json','x')) is None


@pytest.mark.skipif(os.name!='nt',reason='Windows owned coordinator contract')
@pytest.mark.parametrize('defect',['close_failure','cleanup_overrun'])
def test_cleanup_failure_always_retains_completed_failure_receipt(tmp_path,monkeypatch,defect):
    from metaclaw_core import owned_process
    candidate=tmp_path/'candidate';candidate.mkdir()
    for name in ('scene.json.gz','parent.json.gz','protocol.json','interface.json.gz'):
        (candidate/name).write_bytes(b'{}')
    clock=[0.]
    monkeypatch.setattr(process.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(process,'_capture_source',lambda *a,**k:[])
    monkeypatch.setattr(process,'_job_ids',lambda child:[])
    class Child:
        pid=os.getpid();returncode=0
        def poll(self):return 0
        def resource_usage(self):return {'control':True}
        def close(self):
            if defect=='close_failure':raise OSError('retained close failure')
            clock[0]=331.
    def popen(args,**kwargs):
        process._save(Path(kwargs['cwd'])/'stage-result.json',dict(status='prepared_only'))
        return Child()
    monkeypatch.setattr(owned_process,'popen',popen)
    result=process.run_stage(mode='prepare',out=tmp_path/'new',python_executable=sys.executable,
        source_root=tmp_path,candidate_dir=candidate,interface_path=candidate/'interface.json.gz',
        pdk_root=tmp_path/'pdk',engine_root=tmp_path/'engine')
    assert result['failure'] is not None
    assert result==json.loads((tmp_path/'new/completion.json').read_text())
    if defect=='close_failure':
        assert result['status']=='cleanup_unknown' and not result['cleanup']['all_owned_processes_gone']
    else:
        assert result['failure']['type']=='AggregateDeadlineExceeded'
        assert result['status']=='stage_failed_clean'
