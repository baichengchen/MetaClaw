"""Progress publication must survive transient Windows reader handles."""
import ctypes
import json
import os
from pathlib import Path
import threading
import pytest

from metaclaw_solvers.flexible_antenna.surface_validation import publish_json


@pytest.mark.skipif(os.name!='nt',reason='Windows sharing semantics')
def test_actual_no_delete_sharing_reader_releases_before_bounded_retry(tmp_path):
    path=tmp_path/'progress.json';path.write_text('{"old":true}')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p,
        ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p]
    kernel.CreateFileW.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle.restype=ctypes.c_int
    handle=kernel.CreateFileW(str(path),0x80000000,3,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    closed=threading.Event()
    def release():kernel.CloseHandle(handle);closed.set()
    timer=threading.Timer(.08,release);timer.start()
    try:publish_json(path,{'new':True})
    finally:
        timer.join()
        if not closed.is_set():kernel.CloseHandle(handle)
    assert json.loads(path.read_text())=={'new':True}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.skipif(os.name!='nt',reason='Windows bounded retry policy')
def test_persistent_denial_keeps_old_complete_record_and_removes_temporary(tmp_path,monkeypatch):
    path=tmp_path/'progress.json';path.write_text('{"old":true}')
    now=[0.]
    error=PermissionError('held');error.winerror=5
    monkeypatch.setattr(Path,'replace',lambda *args:(_ for _ in ()).throw(error))
    with pytest.raises(PermissionError):
        publish_json(path,{'new':True},clock=lambda:now[0],sleep=lambda delay:now.__setitem__(0,now[0]+delay))
    assert now[0]==pytest.approx(1.)
    assert json.loads(path.read_text())=={'old':True}
    assert not list(tmp_path.glob('*.tmp'))


def test_other_publication_errors_are_not_retried(tmp_path,monkeypatch):
    error=OSError('disk full')
    monkeypatch.setattr(Path,'replace',lambda *args:(_ for _ in ()).throw(error))
    with pytest.raises(OSError,match='disk full'):
        publish_json(tmp_path/'progress.json',{},sleep=lambda _:pytest.fail('unexpected retry'))
    assert not list(tmp_path.glob('*.tmp'))
