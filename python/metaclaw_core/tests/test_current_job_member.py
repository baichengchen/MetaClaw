"""Read-only same-Job and creation-identity proof; no native solver is launched."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

from metaclaw_core import owned_process as owner


pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows Job membership proof')


@pytest.mark.parametrize('failure', [None, 'initial_limits', 'open', 'exited', 'creation_query',
    'wrong_creation', 'list_query', 'not_member', 'final_limits', 'changed_limits', 'exit_race'])
def test_read_only_member_proof_closes_process_handle_on_every_path(monkeypatch, failure):
    import _winapi
    calls = []
    state = {'proofs': 0, 'waits': 0}
    created = 1794000000.125
    def limits(**options):
        state['proofs'] += 1
        if failure == 'initial_limits' or (failure == 'final_limits' and state['proofs'] == 2):
            raise OSError('Unproved current Job limits')
        return {'memory_limit_bytes': 128*1024**3,
                'rate': 358 if failure == 'changed_limits' and state['proofs'] == 2 else 357}
    def opened(access, inherit, pid):
        calls.append(('open', access, inherit, pid))
        assert access == 0x101000 and inherit is False and pid == 123
        if failure == 'open':raise OSError('Open process denied')
        return 77
    def wait(handle, timeout):
        assert handle == 77 and timeout == 0
        state['waits'] += 1
        return 0 if failure == 'exited' or failure == 'exit_race' and state['waits'] == 2 else 258
    def times(handle, creation, *unused):
        assert handle == 77
        if failure == 'creation_query':return False
        ticks = 116_444_736_000_000_000 + int(created*10_000_000)
        value = ctypes.cast(creation, ctypes.POINTER(wintypes.FILETIME)).contents
        value.dwHighDateTime, value.dwLowDateTime = ticks >> 32, ticks & 0xffffffff
        return True
    def ids(api, job):
        assert job is None  # Never substitute the candidate's arbitrary Job.
        calls.append(('current_job_pid_list',))
        if failure == 'list_query':raise OSError('Current Job PID list unavailable')
        return [] if failure == 'not_member' else [123]
    monkeypatch.setattr(owner, 'verify_current_windows_job_limits', limits)
    monkeypatch.setattr(owner, '_kernel32', lambda: SimpleNamespace(GetProcessTimes=times))
    monkeypatch.setattr(owner, '_query_job_process_ids', ids)
    monkeypatch.setattr(_winapi, 'OpenProcess', opened)
    monkeypatch.setattr(_winapi, 'WaitForSingleObject', wait)
    monkeypatch.setattr(_winapi, 'CloseHandle', lambda handle:calls.append(('closed', handle)))
    options = dict(expected_pid=123, expected_creation_time=created+(1 if failure == 'wrong_creation' else 0),
                   max_memory_bytes=128*1024**3, max_cpu_equivalents=4)
    if failure:
        with pytest.raises(OSError):owner.verify_current_windows_job_member(**options)
    else:
        proof = owner.verify_current_windows_job_member(**options)
        assert proof['member_pid'] == 123 and proof['member_creation_time'] == created
        assert proof['live_member'] is True and proof['control_authority'] is False
        assert proof['job_query_scope'] == 'current_process_immediate_job'
        assert state['proofs'] == 2 and state['waits'] == 2
    closed = [call for call in calls if call[0] == 'closed']
    assert closed == ([] if failure in ('initial_limits', 'open') else [('closed', 77)])


@pytest.mark.parametrize('pid,created', [(True,1),(0,1),(-1,1),(2**32,1),('123',1),
                                       (123,True),(123,0),(123,-1),(123,float('inf')),(123,float('nan'))])
def test_invalid_member_identity_refuses_before_any_native_query(monkeypatch,pid,created):
    monkeypatch.setattr(owner,'verify_current_windows_job_limits',lambda **options:pytest.fail('Native query attempted'))
    with pytest.raises(ValueError):
        owner.verify_current_windows_job_member(expected_pid=pid,expected_creation_time=created,
            max_memory_bytes=128*1024**3,max_cpu_equivalents=4)


def test_native_member_proof_rejects_peer_job_wrong_identity_and_exited_child(tmp_path):
    """Only task-owned sleepers,128MiB per Job,15s watchdog; all close naturally or by owner."""
    with tempfile.TemporaryDirectory(prefix='member-proof-',dir=tmp_path) as scratch:
        root=Path(scratch)
        program=root/'verify.py'
        program.write_text('''import json,subprocess,sys
from pathlib import Path
import psutil
from metaclaw_core import owned_process as owner
root=Path(sys.argv[1]);outside_pid=int(sys.argv[2]);outside_created=float(sys.argv[3])
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
try:
 created=psutil.Process(child.pid).create_time()
 options={'max_memory_bytes':128*1024**2,'max_cpu_equivalents':4}
 positive=owner.verify_current_windows_job_member(expected_pid=child.pid,expected_creation_time=created,**options)
 refusals={}
 for label,pid,born in [('wrong_identity',child.pid,created+1),('separate_job',outside_pid,outside_created)]:
  try:owner.verify_current_windows_job_member(expected_pid=pid,expected_creation_time=born,**options)
  except OSError as error:refusals[label]=str(error)
  else:raise AssertionError('Unproved process admitted: '+label)
 child.terminate();child.wait(timeout=3)
 try:owner.verify_current_windows_job_member(expected_pid=child.pid,expected_creation_time=created,**options)
 except OSError as error:refusals['exited']=str(error)
 else:raise AssertionError('Exited process admitted')
 (root/'result.json').write_text(json.dumps({'positive':positive,'refusals':refusals,'native_solver_launched':False}))
finally:
 if child.poll() is None:child.terminate();child.wait(timeout=3)
''')
        environment=dict(os.environ,PYTHONPATH=str(Path(owner.__file__).resolve().parent.parent),PYTHONDONTWRITEBYTECODE='1')
        with owner.popen([sys.executable,'-c','import time;time.sleep(20)'],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                max_memory_bytes=128*1024**2,max_cpu_equivalents=4) as peer:
            with owner.popen([sys.executable,str(program),str(root),str(peer.pid),str(peer.creation_time())],
                    env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    max_memory_bytes=128*1024**2,max_cpu_equivalents=4) as verifier:
                assert verifier.wait(timeout=15)==0
                result=json.loads((root/'result.json').read_text())
                assert result['positive']['live_member'] is True
                assert set(result['refusals'])=={'wrong_identity','separate_job','exited'}
                deadline=time.monotonic()+5
                while verifier.tree_status()['active_processes'] and time.monotonic()<deadline:time.sleep(.02)
                assert verifier.tree_status()['active_processes']==0
                assert peer.poll() is None  # The unrelated-to-verifier task-owned Job is preserved.
                print('CURRENT_JOB_MEMBER_RECEIPT='+json.dumps(result))
