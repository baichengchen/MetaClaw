"""Read-only native Job-list protocol tests; no process or Job is launched."""
import ctypes
from ctypes import wintypes
import threading
from types import SimpleNamespace

import pytest

from metaclaw_core.owned_process import WindowsOwnedProcess


def owner(query):
    value=WindowsOwnedProcess.__new__(WindowsOwnedProcess)
    value._lock=threading.RLock();value._job=7
    value.close=lambda:None  # This fake owns no real native handle.
    value._api=SimpleNamespace(QueryInformationJobObject=query)
    return value


def answer(output,size,returned,*,assigned,ids,reported_bytes=None,count=None):
    header=ctypes.cast(output,ctypes.POINTER(wintypes.DWORD))
    header[0]=assigned;header[1]=len(ids) if count is None else count
    start=ctypes.addressof(output._obj)+2*ctypes.sizeof(wintypes.DWORD)
    data=ctypes.cast(start,ctypes.POINTER(ctypes.c_size_t))
    for index,pid in enumerate(ids):data[index]=pid
    ctypes.cast(returned,ctypes.POINTER(wintypes.DWORD))[0]=(2*ctypes.sizeof(wintypes.DWORD)+len(ids)*ctypes.sizeof(ctypes.c_size_t)
                                                           if reported_bytes is None else reported_bytes)


def test_exact_members_empty_and_pointer_sized_identifiers():
    for ids in ([],[12,99,2**33]):
        def query(job,kind,output,size,returned):
            assert job==7 and kind==3
            answer(output,size,returned,assigned=len(ids),ids=ids);return True
        assert owner(query).process_ids()==ids


@pytest.mark.parametrize('more_data',[False,True])
def test_buffer_growth_retains_all_members(more_data):
    calls=[];ids=list(range(1,81))
    def query(job,kind,output,size,returned):
        calls.append(size)
        if len(calls)==1:
            answer(output,size,returned,assigned=80,ids=ids[:32])
            if more_data:ctypes.set_last_error(234);return False
            return True
        answer(output,size,returned,assigned=80,ids=ids);return True
    assert owner(query).process_ids()==ids
    assert len(calls)==2 and calls[1]>calls[0]


@pytest.mark.parametrize('change',['duplicate','zero','negative_count_relation','capacity','short','oversized','bound','error'])
def test_invalid_or_unavailable_membership_refuses(change):
    def query(job,kind,output,size,returned):
        ids=[1,1] if change=='duplicate' else [0] if change=='zero' else [1]
        answer(output,size,returned,assigned=5000 if change=='bound' else 1 if change=='negative_count_relation' else len(ids),ids=ids,
               count=2 if change=='negative_count_relation' else 33 if change=='capacity' else None,
               reported_bytes=1 if change=='short' else size+1 if change=='oversized' else None)
        if change=='error':ctypes.set_last_error(5);return False
        return True
    with pytest.raises(OSError):owner(query).process_ids()


def test_closed_job_never_queries_a_reused_handle():
    process=owner(lambda *args:pytest.fail('closed native handle queried'));process._job=None
    with pytest.raises(ValueError,match='closed'):process.process_ids()
