"""Fake-only serialization and failure evidence; no Windows/AEDT calls."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import threading

import pytest

from simulation.adapters.hfss_construction import model_preparation_clipboard as clipboard


class FakeApi:
    def __init__(self, *, outcome=clipboard.WAIT_OBJECT_0, create=101, release=True, close=True):
        self.outcome=outcome;self.handle=create;self.release_result=release;self.close_result=close;self.calls=[]

    def create(self):self.calls.append(("create",clipboard.MUTEX_NAME));return self.handle
    def wait(self,handle,milliseconds):self.calls.append(("wait",handle,milliseconds));return self.outcome
    def release(self,handle):self.calls.append(("release",handle));return self.release_result
    def close(self,handle):self.calls.append(("close",handle));return self.close_result
    def last_error(self):return 5


def test_module_import_does_not_load_ctypes_or_call_aedt(monkeypatch):
    import ctypes
    monkeypatch.setattr(ctypes,"WinDLL",lambda *args,**kwargs:pytest.fail("Import must not load a native library"))
    importlib.reload(clipboard)
    assert clipboard.MUTEX_NAME=="Local\\MetaClaw.HFSS.NativeClipboard.v242"


def test_success_holds_one_fixed_named_transaction_through_copy_and_paste(monkeypatch):
    api=FakeApi();monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    with clipboard.native_clipboard_transaction(.0001):
        api.calls.extend([("Copy",),("Paste",)])
    assert api.calls==[("create",clipboard.MUTEX_NAME),("wait",101,1),("Copy",),("Paste",),("release",101),("close",101)]


@pytest.mark.parametrize("value",[True,False,None,"1",0,-1,float("nan"),float("inf"),3600.001])
def test_invalid_timeouts_refuse_before_loading_any_native_api(monkeypatch,value):
    monkeypatch.setattr(clipboard,"_load_api",lambda:pytest.fail("Invalid input reached native API"))
    with pytest.raises(ValueError):
        with clipboard.native_clipboard_transaction(value):pytest.fail("Invalid transaction entered")


def test_create_failure_does_not_wait_release_or_close_invalid_handle(monkeypatch):
    api=FakeApi(create=None);monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    with pytest.raises(clipboard.NativeClipboardError,match="CreateMutexW.*5"):
        with clipboard.native_clipboard_transaction():pytest.fail("Failed transaction entered")
    assert api.calls==[("create",clipboard.MUTEX_NAME)]


@pytest.mark.parametrize("outcome,message,owned",[(clipboard.WAIT_TIMEOUT,"Timed out",False),
    (clipboard.WAIT_FAILED,"WaitForSingleObject.*5",False),(clipboard.WAIT_ABANDONED,"abandoned",True),
    (77,"Unexpected",False)])
def test_wait_failure_refuses_copy_paste_and_closes_with_exact_ownership_cleanup(monkeypatch,outcome,message,owned):
    api=FakeApi(outcome=outcome);monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    with pytest.raises(clipboard.NativeClipboardError,match=message):
        with clipboard.native_clipboard_transaction():pytest.fail("Refused transaction entered")
    assert api.calls==[("create",clipboard.MUTEX_NAME),("wait",101,3600000)]+([("release",101)] if owned else [])+[("close",101)]


def test_body_exception_preserves_original_failure_and_releases_ownership(monkeypatch):
    api=FakeApi();monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    original=ValueError("native Paste failed")
    with pytest.raises(ValueError) as failure:
        with clipboard.native_clipboard_transaction():raise original
    assert failure.value is original and api.calls[-2:]==[("release",101),("close",101)]


@pytest.mark.parametrize("release,close,message",[(False,True,"ReleaseMutex"),(True,False,"CloseHandle")])
def test_cleanup_failure_never_reports_a_successful_transaction(monkeypatch,release,close,message):
    api=FakeApi(release=release,close=close);monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    with pytest.raises(clipboard.NativeClipboardError,match=message):
        with clipboard.native_clipboard_transaction():pass
    assert api.calls[-2:]==[("release",101),("close",101)]


def test_body_and_cleanup_errors_are_both_retained_and_handle_close_is_attempted(monkeypatch):
    api=FakeApi(release=False,close=False);monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    original=ValueError("native Copy failed")
    with pytest.raises(ExceptionGroup) as failure:
        with clipboard.native_clipboard_transaction():raise original
    assert failure.value.exceptions[0] is original
    assert [str(error).split(" failed")[0] for error in failure.value.exceptions[1:]]==["ReleaseMutex","CloseHandle"]
    assert api.calls[-1]==("close",101)


def test_wait_exception_closes_handle_without_releasing_unowned_mutex(monkeypatch):
    api=FakeApi()
    def wait(*args):raise RuntimeError("wait wrapper failed")
    api.wait=wait;monkeypatch.setattr(clipboard,"_load_api",lambda:api)
    with pytest.raises(RuntimeError,match="wrapper"):
        with clipboard.native_clipboard_transaction():pytest.fail("Failed wait entered")
    assert api.calls==[("create",clipboard.MUTEX_NAME),("close",101)]


def test_separate_clients_share_the_named_mutex_and_cannot_interleave_copy_paste(monkeypatch):
    mutex=threading.Lock();a_entered=threading.Event();b_waiting=threading.Event();operations=[]
    class SharedApi(FakeApi):
        def wait(self,handle,milliseconds):
            if threading.current_thread().name.endswith("_1"):b_waiting.set()
            return clipboard.WAIT_OBJECT_0 if mutex.acquire(timeout=milliseconds/1000) else clipboard.WAIT_TIMEOUT
        def release(self,handle):mutex.release();return True
    monkeypatch.setattr(clipboard,"_load_api",SharedApi)
    def first():
        with clipboard.native_clipboard_transaction(2):
            operations.append("A.Copy");a_entered.set();assert b_waiting.wait(1)
            operations.append("A.Paste")
    def second():
        assert a_entered.wait(1)
        with clipboard.native_clipboard_transaction(2):operations.extend(["B.Copy","B.Paste"])
    with ThreadPoolExecutor(max_workers=2,thread_name_prefix="clipboard") as executor:
        a=executor.submit(first);b=executor.submit(second);a.result(timeout=3);b.result(timeout=3)
    assert operations==["A.Copy","A.Paste","B.Copy","B.Paste"] and not mutex.locked()
