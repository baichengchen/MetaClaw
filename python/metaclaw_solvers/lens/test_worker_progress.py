"""Windows API readers must not intermittently interrupt numerical searches."""
import pytest
from metaclaw_solvers.lens import worker


class Clock:
    now=0.
    def monotonic(self):return self.now
    def sleep(self,seconds):self.now+=seconds


def sharing_error(code):
    error=PermissionError('transient progress sharing contention')
    error.winerror=code
    return error


@pytest.mark.parametrize('count,code',[(1,5),(2,32),(2,33)])
def test_progress_retries_only_brief_transient_windows_sharing(tmp_path,monkeypatch,count,code):
    clock=Clock();calls=[]
    monkeypatch.setattr(worker.time,'monotonic',clock.monotonic)
    monkeypatch.setattr(worker.time,'sleep',clock.sleep)
    def write(path,record,**options):
        calls.append((path,record,options))
        if len(calls)<=count:raise sharing_error(code)
    monkeypatch.setattr(worker.yaml_io,'write_yaml',write)
    worker._write_progress(tmp_path,{'phase':'inverse_design','evaluations':4})
    assert len(calls)==count+1 and 0<clock.now<.2
    assert all(p==tmp_path/'progress.yaml' and r['evaluations']==4 for p,r,_ in calls)
    assert calls[-1][2]['max_bytes']==65536


def test_progress_exhaustion_is_explicit_and_bounded(tmp_path,monkeypatch):
    clock=Clock();calls=[]
    monkeypatch.setattr(worker.time,'monotonic',clock.monotonic)
    monkeypatch.setattr(worker.time,'sleep',clock.sleep)
    def write(*args,**kwargs):calls.append(1);raise sharing_error(5)
    monkeypatch.setattr(worker.yaml_io,'write_yaml',write)
    with pytest.raises(PermissionError):worker._write_progress(tmp_path,{})
    assert len(calls)>2 and clock.now==pytest.approx(.2)


@pytest.mark.parametrize('error',[PermissionError('ordinary permissions'),sharing_error(123),OSError('storage failed'),ValueError('invalid YAML data')])
def test_progress_unrelated_errors_fail_without_retry(tmp_path,monkeypatch,error):
    calls=[]
    def write(*args,**kwargs):calls.append(1);raise error
    monkeypatch.setattr(worker.yaml_io,'write_yaml',write)
    monkeypatch.setattr(worker.time,'sleep',lambda _:pytest.fail('Unrelated errors must not retry'))
    with pytest.raises(type(error)):worker._write_progress(tmp_path,{})
    assert len(calls)==1


def test_checkpoint_publication_retries_windows_sharing_and_preserves_previous_pointer(tmp_path, monkeypatch):
    pointer = tmp_path/'radome-checkpoint.yaml'
    pointer.write_text('old checkpoint', encoding='utf-8')
    clock = Clock(); calls = []
    monkeypatch.setattr(worker.time, 'monotonic', clock.monotonic)
    monkeypatch.setattr(worker.time, 'sleep', clock.sleep)
    def locked(*args, **kwargs):
        calls.append(1)
        raise sharing_error(32)
    monkeypatch.setattr(worker.yaml_io, 'write_yaml', locked)
    assert worker._publish_checkpoint(pointer, {'new': True}) is False
    assert pointer.read_text(encoding='utf-8') == 'old checkpoint'
    assert clock.now == pytest.approx(.2)
    assert len(calls) > 2


def test_checkpoint_publication_does_not_hide_unrelated_write_error(tmp_path, monkeypatch):
    def failed(*args, **kwargs):
        raise OSError('disk error')
    monkeypatch.setattr(worker.yaml_io, 'write_yaml', failed)
    with pytest.raises(OSError, match='disk error'):
        worker._publish_checkpoint(tmp_path/'radome-checkpoint.yaml', {'new': True})
