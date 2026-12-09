"""Opt-in CPU budget tests. Native children are bounded Python only, never solvers."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pytest

from metaclaw_core import owned_process as owner


class Function:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


def topology_api(active=(56, 56), maximum=(56, 56)):
    class Api:
        pass
    api = Api()
    api.GetActiveProcessorGroupCount = Function(lambda: len(active))
    api.GetMaximumProcessorGroupCount = Function(lambda: len(maximum))
    api.GetActiveProcessorCount = Function(lambda group: sum(active) if group == 0xffff else active[group])
    api.GetMaximumProcessorCount = Function(lambda group: sum(maximum) if group == 0xffff else maximum[group])
    return api


@pytest.mark.parametrize('active,maximum,rate', [((56, 56), (56, 56), 357), ((32,), (64, 64), 312), ((8,), (8,), 5000)])
def test_group_aware_denominator_and_downward_rounding(active, maximum, rate):
    topology = owner._processor_topology(topology_api(active, maximum))
    assert topology['active_logical_processors'] == sum(active)
    assert topology['maximum_logical_processors'] == sum(maximum)
    assert owner._cpu_hard_cap_rate(4, sum(maximum)) == rate
    assert rate * sum(maximum) / 10000 <= 4


@pytest.mark.parametrize('active,maximum', [((), (8,)), ((9,), (8,)), ((65,), (65,)), ((8,), (0,)), ((8, 8), (8,))])
def test_unsupported_topology_refuses(active, maximum):
    with pytest.raises(OSError, match='processor group|CPU topology'):
        owner._processor_topology(topology_api(active, maximum))


def test_all_group_count_must_match_per_group_counts():
    api = topology_api()
    api.GetActiveProcessorCount = Function(lambda group: 56)
    with pytest.raises(OSError, match='inconsistent'):
        owner._processor_topology(api)
    with pytest.raises(OSError, match='unavailable'):
        owner._processor_topology(object())


@pytest.mark.parametrize('value', [True, False, 0, -1, 1.5, '4'])
def test_invalid_budget(value):
    with pytest.raises(ValueError, match='positive integer'):
        owner._cpu_hard_cap_rate(value, 112)


def test_unrepresentable_or_oversized_budget_refuses():
    with pytest.raises(ValueError, match='exceeds'):
        owner._cpu_hard_cap_rate(9, 8)
    with pytest.raises(OSError, match='cannot represent'):
        owner._cpu_hard_cap_rate(1, 10001)


def test_non_windows_cpu_request_never_spawns(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: calls.append(args))
    with pytest.raises(NotImplementedError, match='require Windows Job Objects'):
        owner.PosixOwnedProcess(['python', '-c', 'pass'], max_cpu_equivalents=4)
    assert not calls


windows_only = pytest.mark.skipif(os.name != 'nt', reason='Native Windows Job CPU control')


@windows_only
@pytest.mark.parametrize('failure', [None, 'no_job', 'memory_query', 'memory_short', 'memory_mismatch',
    'no_kill', 'breakaway', 'silent_breakaway', 'cpu_query', 'cpu_short', 'cpu_rate', 'cpu_flags', 'topology'])
def test_current_job_admission_proof_is_native_read_only_and_fail_closed(monkeypatch, failure):
    calls = []
    class Api:
        def IsProcessInJob(self, process, job, output):
            assert job is None
            ctypes.cast(output, ctypes.POINTER(wintypes.BOOL)).contents.value = failure != 'no_job'
            return True
        def QueryInformationJobObject(self, job, kind, output, size, returned):
            assert job is None
            calls.append(kind)
            ctypes.cast(returned, ctypes.POINTER(wintypes.DWORD)).contents.value = size
            if kind == 9:
                if failure == 'memory_query':return False
                limits = ctypes.cast(output, ctypes.POINTER(owner._ExtendedLimit)).contents
                limits.BasicLimitInformation.LimitFlags = 0x2200
                limits.JobMemoryLimit = 128*1024**3
                if failure == 'memory_mismatch':limits.JobMemoryLimit *= 2
                if failure == 'no_kill':limits.BasicLimitInformation.LimitFlags = 0x200
                if failure == 'breakaway':limits.BasicLimitInformation.LimitFlags |= 0x800
                if failure == 'silent_breakaway':limits.BasicLimitInformation.LimitFlags |= 0x1000
                if failure == 'memory_short':ctypes.cast(returned, ctypes.POINTER(wintypes.DWORD)).contents.value -= 1
            elif kind == 15:
                if failure == 'cpu_query':return False
                cpu = ctypes.cast(output, ctypes.POINTER(owner._CpuRateControl)).contents
                cpu.ControlFlags, cpu.CpuRate = 5, 357
                if failure == 'cpu_rate':cpu.CpuRate += 1
                if failure == 'cpu_flags':cpu.ControlFlags = 0
                if failure == 'cpu_short':ctypes.cast(returned, ctypes.POINTER(wintypes.DWORD)).contents.value -= 1
            else:raise AssertionError('Unexpected Job query')
            return True
    native_topology = owner._processor_topology
    def topology(api):
        result = native_topology(topology_api())
        if failure == 'topology' and calls:result['active_logical_processors'] -= 1
        return result
    monkeypatch.setattr(owner, '_kernel32', Api)
    monkeypatch.setattr(owner, '_processor_topology', topology)
    if failure:
        with pytest.raises(OSError, match='Job|CPU'):
            owner.verify_current_windows_job_limits(max_memory_bytes=128*1024**3, max_cpu_equivalents=4)
    else:
        proof = owner.verify_current_windows_job_limits(max_memory_bytes=128*1024**3, max_cpu_equivalents=4)
        assert proof['cpu_limit']['cpu_rate_per_10000'] == 357
        assert proof['memory_limit_bytes'] == 128*1024**3
        assert proof['job_query_scope'] == 'current_process_immediate_job'
        assert calls == [9, 15]


@windows_only
def test_default_never_calls_cpu_topology_or_cpu_configuration(monkeypatch):
    api = owner._kernel32()
    class NoCpuApi:
        def __getattr__(self, name):
            return getattr(api, name)
        def SetInformationJobObject(self, job, kind, *args):
            assert kind != 15
            return api.SetInformationJobObject(job, kind, *args)
        def QueryInformationJobObject(self, job, kind, *args):
            assert kind != 15
            return api.QueryInformationJobObject(job, kind, *args)
    monkeypatch.setattr(owner, '_kernel32', NoCpuApi)
    monkeypatch.setattr(owner, '_processor_topology', lambda *args: pytest.fail('default touched CPU topology'))
    with owner.popen([sys.executable, '-c', 'pass'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
        assert child.wait(timeout=10) == 0
        assert 'cpu_limit' not in child.resource_usage()


@windows_only
@pytest.mark.parametrize('failure', ['set_failed', 'query_failed', 'short_read', 'wrong_rate', 'wrong_flags', 'topology_changed', 'breakaway'])
def test_cpu_failure_never_resumes_marker_process(tmp_path, monkeypatch, failure):
    api = owner._kernel32()
    with tempfile.TemporaryDirectory(prefix='cpu-refusal-', dir=tmp_path) as scratch:
        marker = Path(scratch) / 'must-not-run'
        calls = {'cpu_queries': 0, 'resumes': 0, 'topologies': 0}
        class FailedCpu:
            def __getattr__(self, name):
                return getattr(api, name)
            def SetInformationJobObject(self, job, kind, *args):
                if failure == 'set_failed' and kind == 15:
                    ctypes.set_last_error(50)
                    return False
                return api.SetInformationJobObject(job, kind, *args)
            def QueryInformationJobObject(self, job, kind, output, size, returned):
                result = api.QueryInformationJobObject(job, kind, output, size, returned)
                if kind == 9 and failure == 'breakaway':
                    ctypes.cast(output, ctypes.POINTER(owner._ExtendedLimit)).contents.BasicLimitInformation.LimitFlags |= 0x800
                if kind == 15:
                    calls['cpu_queries'] += 1
                    # First readback before creation passes. Fail the final suspended readback.
                    if calls['cpu_queries'] >= 2:
                        if failure == 'query_failed':
                            ctypes.set_last_error(50)
                            return False
                        if failure == 'short_read':
                            ctypes.cast(returned, ctypes.POINTER(wintypes.DWORD)).contents.value -= 1
                        cpu = ctypes.cast(output, ctypes.POINTER(owner._CpuRateControl)).contents
                        if failure == 'wrong_rate':
                            cpu.CpuRate += 1
                        if failure == 'wrong_flags':
                            cpu.ControlFlags = 1
                return result
            def ResumeThread(self, thread):
                calls['resumes'] += 1
                return api.ResumeThread(thread)
        real_topology = owner._processor_topology
        def topology(api):
            result = real_topology(api)
            calls['topologies'] += 1
            if failure == 'topology_changed' and calls['topologies'] >= 3:
                result['active_logical_processors'] -= 1
            return result
        monkeypatch.setattr(owner, '_kernel32', FailedCpu)
        monkeypatch.setattr(owner, '_processor_topology', topology)
        with pytest.raises(OSError, match='CPU|breakaway'):
            owner.popen([sys.executable, '-c', f'from pathlib import Path;Path({str(marker)!r}).touch()'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                max_memory_bytes=128*1024**2, max_cpu_equivalents=4)
        assert calls['resumes'] == 0
        assert not marker.exists()


def await_json(path, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(.02)
    raise AssertionError(f'Bounded CPU fixture failed to report {path.name}')


@windows_only
def test_native_multiprocess_and_nested_job_inherit_outer_cpu_budget(tmp_path):
    """Eight owned processes spin for 4 s each, with a 20 s watchdog and 256 MiB.

    One leaf has an inner Job with its own 100% CPU cap. That cannot loosen the
    outer cap. All members are checked through the original retained Job handle.
    This is scheduler/containment evidence, not solver or throughput qualification.
    """
    with tempfile.TemporaryDirectory(prefix='cpu-native-', dir=tmp_path) as scratch:
        root = Path(scratch)
        leaf = root / 'leaf.py'
        leaf.write_text('''import ctypes,json,os,sys,time
from ctypes import wintypes
from pathlib import Path
from metaclaw_core import owned_process as owner
root,index=Path(sys.argv[1]),int(sys.argv[2])
api=owner._kernel32()
cpu,returned=owner._CpuRateControl(),wintypes.DWORD()
assert api.QueryInformationJobObject(None,15,ctypes.byref(cpu),ctypes.sizeof(cpu),ctypes.byref(returned))
try:
 proof=owner.verify_current_windows_job_limits(max_memory_bytes=256*1024**2,max_cpu_equivalents=4)
except OSError:proof=None
(root/f'leaf{index}.json').write_text(json.dumps({'pid':os.getpid(),'flags':cpu.ControlFlags,'rate':cpu.CpuRate,'current_job_proved':proof is not None}))
deadline=time.monotonic()+15
while not (root/'go').exists():
 if time.monotonic()>deadline: raise SystemExit(71)
 time.sleep(.01)
deadline=time.monotonic()+4
value=0
while time.monotonic()<deadline:value=(value+1)%1000003
(root/f'done{index}.json').write_text(json.dumps({'pid':os.getpid(),'process_cpu_seconds':time.process_time()}))
''')
        parent = root / 'parent.py'
        parent.write_text('''import json,subprocess,sys
from pathlib import Path
from metaclaw_core import owned_process as owner
root=Path(sys.argv[1]); children=[]
try:
 for index in range(8):
  command=[sys.executable,str(root/'leaf.py'),str(root),str(index)]
  if index==0:
   capacity=owner._processor_topology(owner._kernel32())['maximum_logical_processors']
   child=owner.popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,max_cpu_equivalents=capacity)
  else:child=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
  children.append(child)
 (root/'ready.json').write_text(json.dumps({'pid':__import__('os').getpid(),'children':[child.pid for child in children]}))
 for child in children:assert child.wait(timeout=18)==0
finally:
 for child in children:
  if child.poll() is None:child.terminate();child.wait(timeout=3)
  if hasattr(child,'close'):child.close()
''')
        environment = dict(os.environ, PYTHONPATH=str(Path(owner.__file__).resolve().parent.parent), PYTHONDONTWRITEBYTECODE='1')
        started = time.monotonic()
        with owner.popen([sys.executable, str(parent), str(root)], env=environment,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                max_memory_bytes=256*1024**2, max_cpu_equivalents=4) as process:
            family = await_json(root/'ready.json')
            leaves = [await_json(root/f'leaf{index}.json') for index in range(8)]
            assert family['pid'] == process.pid
            assert set(family['children']) <= set(process.process_ids())
            assert {row['pid'] for row in leaves} <= set(process.process_ids())
            usage = process.resource_usage()
            cpu = usage['cpu_limit']
            assert process.created_suspended and process.assigned_before_resume and process.resumed
            assert cpu['control_flags'] == 5
            assert cpu['maximum_logical_processor_equivalents'] <= 4
            assert leaves[0]['flags'] == 5 and leaves[0]['rate'] == 10000
            assert leaves[0]['current_job_proved'] is False  # Do not guess at an ancestor's policy.
            assert all(row['flags'] == 5 and row['rate'] == cpu['cpu_rate_per_10000'] for row in leaves[1:])
            assert all(row['current_job_proved'] is True for row in leaves[1:])
            # Changing a returned receipt must not mutate the retained policy.
            usage['cpu_limit']['topology']['maximum_processors_by_group'][0] = 0
            assert process.resource_usage()['cpu_limit']['topology']['maximum_processors_by_group'][0] > 0
            (root/'go').touch()
            assert process.wait(timeout=20) == 0
            accounting = owner._BasicAccounting()
            root_exit_elapsed = time.monotonic() - started
            drain_deadline = time.monotonic() + 5
            while True:
                assert process._api.QueryInformationJobObject(process._job, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None)
                if accounting.ActiveProcesses == 0 or time.monotonic() >= drain_deadline:
                    break
                time.sleep(.02)
            elapsed = time.monotonic() - started
            cpu_seconds = (accounting.TotalUserTime + accounting.TotalKernelTime) / 10_000_000
            leaf_cpu_seconds = sum(await_json(root/f'done{index}.json')['process_cpu_seconds'] for index in range(8))
            assert accounting.ActiveProcesses == 0
            assert accounting.TotalProcesses >= 9
            assert cpu_seconds > 0 and leaf_cpu_seconds > 0
            # Child self-accounting is independent of aggregate nested-Job counters.
            assert leaf_cpu_seconds <= 4 * elapsed + 2  # Interval slack, not a performance gate.
            print('CPU_NATIVE_RECEIPT=' + json.dumps({'cpu_limit': process.resource_usage()['cpu_limit'],
                'leaf_readbacks': leaves, 'total_processes': accounting.TotalProcesses,
                'active_processes': accounting.ActiveProcesses, 'cpu_seconds': cpu_seconds,
                'leaf_cpu_seconds': leaf_cpu_seconds, 'root_exit_elapsed_seconds': root_exit_elapsed,
                'elapsed_seconds': elapsed, 'memory_limit_bytes': 256*1024**2,
                'native_solver_launched': False, 'nested_job_leaf_confirmed_in_outer_membership': True}))
        assert process.resource_usage()['cpu_limit']['cpu_rate_per_10000'] == cpu['cpu_rate_per_10000']
