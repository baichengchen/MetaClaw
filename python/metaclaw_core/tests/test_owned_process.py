"""Real Windows containment checks; the temporary children never launch solvers."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import venv

import pytest

from metaclaw_core.owned_process import popen
from metaclaw_core import owned_process


pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows Job Object qualification')


def test_creation_identity_survives_instant_exit_without_pid_lookup():
    with popen([sys.executable,'-c','pass']) as child:
        assert child.wait(timeout=10) == 0
        born = child.creation_time()
        assert 0 < time.time()-born < 30
        assert child.creation_time() == born
    with pytest.raises(ValueError,match='closed'): child.creation_time()


@pytest.mark.parametrize('attempt', range(8))
def test_creation_identity_matches_live_process_marker_precision(attempt):
    import psutil
    with popen([sys.executable,'-c','import time;time.sleep(120)']) as child:
        assert child.creation_time() == psutil.Process(child.pid).create_time()
        child.terminate()
        child.wait(timeout=10)


def test_creation_identity_uses_same_double_rounding_as_windows_marker(monkeypatch):
    delta = 17_912_000_000_000_003
    ticks = 116_444_736_000_000_000+delta
    def times(handle, creation, exited, kernel, user):
        value = ctypes.cast(creation,ctypes.POINTER(wintypes.FILETIME)).contents
        value.dwHighDateTime, value.dwLowDateTime = ticks>>32,ticks&0xffffffff
        return True
    with popen([sys.executable,'-c','pass']) as child:
        monkeypatch.setattr(child._api,'GetProcessTimes',times)
        assert child.creation_time() == float(delta)/10_000_000


def alive(pid):
    library = ctypes.WinDLL('kernel32', use_last_error=True)
    library.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    library.OpenProcess.restype = wintypes.HANDLE
    library.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    library.WaitForSingleObject.restype = wintypes.DWORD
    library.CloseHandle.argtypes = [wintypes.HANDLE]
    library.CloseHandle.restype = wintypes.BOOL
    handle = library.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    try:
        return library.WaitForSingleObject(handle, 0) == 258
    finally:
        library.CloseHandle(handle)


def await_file(path, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return json.loads(path.read_text(encoding='utf8'))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(.02)
    raise AssertionError('Owned worker did not produce its ready record')


def await_gone(pid):
    deadline = time.monotonic() + 5
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(.02)
    assert not alive(pid), f'Owned descendant {pid} remained alive'


def parent_program(path, *, leave_parent=False):
    return ('import subprocess,sys,time,json,os; from pathlib import Path; '
            'child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(120)"],'
            'stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,'
            'creationflags=subprocess.CREATE_NO_WINDOW); '
            f'Path({str(path)!r}).write_text(json.dumps({{"parent":os.getpid(),"child":child.pid}}),encoding="utf8"); '
            + ('sys.exit(0)' if leave_parent else 'time.sleep(120)'))


def test_normal_exit_stdin_eof_stdout_log_and_return_code(tmp_path):
    log_path = tmp_path / 'worker.log'
    with log_path.open('wb') as log:
        process = popen([sys.executable, '-c', 'import sys;print("stdin="+repr(sys.stdin.read()));print("stderr",file=sys.stderr);sys.exit(7)'],
                        cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            assert process.created_suspended and process.assigned_before_resume and process.resumed
            assert process.wait(timeout=10) == 7
            assert process.poll() == 7
        finally:
            process.close()
        assert process.returncode == 7
        assert not log.closed  # Caller retains ownership of its log file.
    assert 'stdin=\'\'' in log_path.read_text()
    assert 'stderr' in log_path.read_text()


@pytest.mark.parametrize('operation', ['terminate', 'kill', 'close'])
def test_cancellation_kills_actual_child_tree_and_preserves_unrelated_process(tmp_path, operation):
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(120)'],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW)
    ready = tmp_path / 'family.json'
    owned = None
    try:
        with (tmp_path / 'owned.log').open('wb') as log:
            owned = popen([sys.executable, '-c', parent_program(ready)], cwd=tmp_path,
                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            family = await_file(ready)
            assert family['parent'] == owned.pid
            assert alive(family['child']) and unrelated.poll() is None
            with pytest.raises(subprocess.TimeoutExpired):
                owned.wait(timeout=.01)
            getattr(owned, operation)()
            if operation != 'close':
                assert owned.wait(timeout=5) is not None
            await_gone(family['parent'])
            await_gone(family['child'])
            assert unrelated.poll() is None
    finally:
        if owned is not None:
            owned.close()
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_close_kills_descendants_even_after_root_has_already_exited(tmp_path):
    ready = tmp_path / 'left-child.json'
    with (tmp_path / 'owned.log').open('wb') as log:
        owned = popen([sys.executable, '-c', parent_program(ready, leave_parent=True)],
                      cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            family = await_file(ready)
            assert owned.wait(timeout=10) == 0
            assert alive(family['child'])
            owned.close()
            await_gone(family['child'])
            assert owned.poll() == 0
        finally:
            owned.close()


def test_tree_status_does_not_confuse_root_exit_with_complete_job(tmp_path):
    ready = tmp_path / 'live-child.json'
    with popen([sys.executable, '-c', parent_program(ready, leave_parent=True)],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
               max_memory_bytes=128*1024**2) as owned:
        family = await_file(ready)
        assert owned.wait(timeout=10) == 0
        state = owned.tree_status()
        assert state['root_exit_code'] == 0
        assert state['active_processes'] >= 1 and state['total_processes'] >= 2
        assert state['scope'] == 'windows_job_including_descendants'
        owned.terminate()
        deadline = time.monotonic()+5
        while owned.tree_status()['active_processes'] and time.monotonic()<deadline:
            time.sleep(.01)
        assert owned.tree_status()['active_processes'] == 0
        await_gone(family['child'])
    with pytest.raises(ValueError, match='closed'):
        owned.tree_status()


def test_tree_status_query_failure_is_not_completed(tmp_path, monkeypatch):
    api = owned_process._kernel32()
    class FailedAccounting:
        def __getattr__(self,name):return getattr(api,name)
        def QueryInformationJobObject(self,handle,kind,output,size,returned):
            if kind==1:
                ctypes.set_last_error(5);return False
            return api.QueryInformationJobObject(handle,kind,output,size,returned)
    monkeypatch.setattr(owned_process,'_kernel32',FailedAccounting)
    with popen([sys.executable,'-c','pass'],stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL) as process:
        assert process.wait(timeout=10)==0
        with pytest.raises(OSError,match='active-process accounting'):process.tree_status()


def test_fail_closed_before_spawn_on_unsupported_launch_controls(tmp_path):
    marker = tmp_path / 'should-not-run'
    command = [sys.executable, '-c', f'from pathlib import Path;Path({str(marker)!r}).touch()']
    for kwargs in ({'shell': True}, {'close_fds': False}, {'stdout': subprocess.PIPE}, {'creationflags': 0x01000000}):
        with pytest.raises(ValueError):
            popen(command, **kwargs)
    assert not marker.exists()


def test_invalid_executable_leaves_no_open_job_or_child(tmp_path):
    with pytest.raises(OSError):
        popen([str(tmp_path / 'absent-python.exe'), '-c', 'pass'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_windows_venv_redirector_and_real_interpreter_descendants_are_all_owned(tmp_path):
    environment = tmp_path / 'worker-venv'
    venv.EnvBuilder(with_pip=False).create(environment)
    executable = environment / 'Scripts' / 'python.exe'
    ready, leaf_ready = tmp_path / 'redirected.json', tmp_path / 'leaf.json'
    leaf_code = f'import os,json,time;from pathlib import Path;Path({str(leaf_ready)!r}).write_text(json.dumps({{"pid":os.getpid()}}));time.sleep(120)'
    program = ('import subprocess,sys,time,json,os;from pathlib import Path;'
               f'child=subprocess.Popen([sys.executable,"-c",{leaf_code!r}],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW);'
               f'Path({str(ready)!r}).write_text(json.dumps({{"parent":os.getpid(),"child":child.pid}}));time.sleep(120)')
    with (tmp_path / 'redirector.log').open('wb') as log:
        process = popen([str(executable), '-c', program], cwd=tmp_path,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            family, leaf = await_file(ready), await_file(leaf_ready)
            assert family['parent'] != process.pid  # The actual bug-triggering redirector layout.
            assert leaf['pid'] != family['child']
            process.terminate()
            process.wait(timeout=5)
            for pid in (process.pid, family['parent'], family['child'], leaf['pid']):
                await_gone(pid)
        finally:
            process.close()


def test_assignment_failure_never_runs_the_suspended_child(tmp_path, monkeypatch):
    marker = tmp_path / 'must-not-run'
    api = owned_process._kernel32()

    class RejectedAssignment:
        def __getattr__(self, name):
            return getattr(api, name)

        def AssignProcessToJobObject(self, *args):
            ctypes.set_last_error(5)
            return False

    monkeypatch.setattr(owned_process, '_kernel32', RejectedAssignment)
    with pytest.raises(OSError, match='suspended job assignment'):
        popen([sys.executable, '-c', f'from pathlib import Path;Path({str(marker)!r}).touch()'],
              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert not marker.exists()


def allocation_program(size, marker, *, hold=False):
    """Real committed virtual memory, without relying on Python allocator policy."""
    return ('import ctypes,json,os,time;from pathlib import Path;'
            'api=ctypes.WinDLL("kernel32",use_last_error=True);'
            'api.VirtualAlloc.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_ulong,ctypes.c_ulong];'
            'api.VirtualAlloc.restype=ctypes.c_void_p;'
            f'block=api.VirtualAlloc(None,{size},0x3000,0x04);'
            f'Path({str(marker)!r}).write_text(json.dumps({{"allocated":bool(block),"pid":os.getpid(),"winerror":ctypes.get_last_error()}}));'
            + ('time.sleep(120)' if hold else 'raise SystemExit(0 if block else 37)'))


def test_memory_limit_allows_small_real_commit_and_reports_job_peak(tmp_path):
    limit, allocation = 128 * 1024**2, 16 * 1024**2
    marker = tmp_path / 'small-commit.json'
    with popen([sys.executable, '-c', allocation_program(allocation, marker, hold=True)],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, max_memory_bytes=limit) as process:
        assert await_file(marker)['allocated']
        assert process.created_suspended and process.assigned_before_resume and process.resumed
        usage = process.resource_usage()
        assert allocation <= usage['peak_job_committed_bytes'] <= limit
        assert usage['enforced_limit_bytes'] == limit
        assert usage['scope'] == 'windows_job_committed_memory_including_descendants'
        usage['enforced_limit_bytes'] = 1
        assert process.resource_usage()['enforced_limit_bytes'] == limit
    assert process.resource_usage()['peak_job_committed_bytes'] >= allocation
    assert process.resource_usage()['enforced_limit_bytes'] == limit


def test_memory_limit_denies_real_allocation_above_ceiling(tmp_path):
    limit = 96 * 1024**2
    marker = tmp_path / 'denied-commit.json'
    with popen([sys.executable, '-c', allocation_program(2 * limit, marker)],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, max_memory_bytes=limit) as process:
        record = await_file(marker)
        assert record['allocated'] is False and record['winerror'] != 0
        assert process.wait(timeout=10) == 37
        usage = process.resource_usage()
        assert usage['peak_job_committed_bytes'] > 0
        assert usage['enforced_limit_bytes'] == limit
        assert usage['measurement_source'] == 'Windows PeakJobMemoryUsed'
        assert 'denied commit attempts' in usage['peak_counter_note']


def test_job_memory_ceiling_aggregates_simultaneous_descendant_commits(tmp_path):
    limit, allocation = 192 * 1024**2, 112 * 1024**2
    first, second, family_path = (tmp_path / name for name in ('first.json', 'second.json', 'memory-family.json'))
    parent = tmp_path / 'aggregate.py'
    parent.write_text('\n'.join([
        'import subprocess,sys,time,json', 'from pathlib import Path',
        f'first=subprocess.Popen([sys.executable,"-c",{allocation_program(allocation, first, hold=True)!r}],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)',
        f'while not Path({str(first)!r}).exists(): time.sleep(.01)',
        f'second=subprocess.Popen([sys.executable,"-c",{allocation_program(allocation, second, hold=True)!r}],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)',
        f'Path({str(family_path)!r}).write_text(json.dumps({{"first":first.pid,"second":second.pid}}))',
        'time.sleep(120)',
    ]), encoding='utf8')
    with popen([sys.executable, str(parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
               max_memory_bytes=limit) as process:
        family = await_file(family_path)
        assert await_file(first)['allocated'] is True
        assert await_file(second)['allocated'] is False
        assert alive(family['first']) and alive(family['second'])
        usage = process.resource_usage()
        # Windows' native high-water counter can include the denied second
        # commitment; the real allocation outcomes establish enforcement.
        assert allocation <= usage['peak_job_committed_bytes']
        assert usage['enforced_limit_bytes'] == limit
        process.terminate()
        assert process.wait(timeout=5) is not None
        await_gone(family['first'])
        await_gone(family['second'])


@pytest.mark.parametrize('value', [0, -1, True, 1.5, '1024', 2**(ctypes.sizeof(ctypes.c_size_t) * 8)])
def test_invalid_memory_limit_fails_before_spawn(tmp_path, value):
    marker = tmp_path / 'invalid-limit-must-not-run'
    with pytest.raises(ValueError, match='positive integer'):
        popen([sys.executable, '-c', f'from pathlib import Path;Path({str(marker)!r}).touch()'],
              max_memory_bytes=value, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert not marker.exists()


def test_default_memory_limit_does_not_add_an_owner_memory_ceiling():
    with popen([sys.executable, '-c', 'pass'], stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL) as process:
        assert process.wait(timeout=10) == 0
        assert process.resource_usage()['enforced_limit_bytes'] is None


@pytest.mark.parametrize('failure', ['query_failed', 'limit_mismatch'])
def test_unverified_memory_limit_never_resumes_child(tmp_path, monkeypatch, failure):
    marker = tmp_path / 'unverified-limit-must-not-run'
    api = owned_process._kernel32()

    class RejectedLimit:
        queries = 0

        def __getattr__(self, name):
            return getattr(api, name)

        def QueryInformationJobObject(self, handle, kind, output, size, returned):
            self.queries += 1
            if self.queries == 1:
                return api.QueryInformationJobObject(handle, kind, output, size, returned)
            if failure == 'query_failed':
                ctypes.set_last_error(5)
                return False
            success = api.QueryInformationJobObject(handle, kind, output, size, returned)
            limits = ctypes.cast(output, ctypes.POINTER(owned_process._ExtendedLimit)).contents
            limits.JobMemoryLimit += 4096
            return success

    monkeypatch.setattr(owned_process, '_kernel32', RejectedLimit)
    with pytest.raises(OSError, match='job limit query|committed-memory limit'):
        popen([sys.executable, '-c', f'from pathlib import Path;Path({str(marker)!r}).touch()'],
              max_memory_bytes=128 * 1024**2, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert not marker.exists()


def test_non_windows_memory_request_rejects_before_any_process_creation(monkeypatch):
    called = []
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: called.append(args))
    with pytest.raises(NotImplementedError, match='require Windows Job Objects'):
        owned_process.PosixOwnedProcess([sys.executable, '-c', 'pass'], max_memory_bytes=1024)
    assert called == []


def test_cpu_affinity_is_set_on_the_suspended_child_and_never_on_the_caller(tmp_path):
    # TEST-011: a caller spread over several processor groups cannot set its own
    # process mask (WinError 87), so the bound belongs to the suspended child.
    import psutil
    caller_before = psutil.Process().cpu_affinity()
    log_path = tmp_path / 'affinity.log'
    with log_path.open('wb') as log:
        process = owned_process.WindowsOwnedProcess(
            [sys.executable, '-c', 'import psutil;print(psutil.Process().cpu_affinity())'],
            cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT, cpu_affinity=[1, 0])
        try:
            assert process.assigned_before_resume and process.resumed
            assert process.cpu_affinity == [0, 1]
            assert process.wait(timeout=30) == 0
        finally:
            process.close()
    assert log_path.read_text().strip() == '[0, 1]'
    assert psutil.Process().cpu_affinity() == caller_before


@pytest.mark.parametrize('value', [[], [0, 0], [-1], [8 * ctypes.sizeof(ctypes.c_size_t)], ['0'], [True]])
def test_cpu_affinity_refuses_malformed_processor_lists_before_launch(tmp_path, value):
    with pytest.raises(ValueError, match='cpu_affinity'):
        owned_process.WindowsOwnedProcess([sys.executable, '-c', 'pass'], cwd=tmp_path, cpu_affinity=value)
