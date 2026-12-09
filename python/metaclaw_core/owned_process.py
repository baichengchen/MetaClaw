"""Launch a worker only after its entire process tree has an owner.

Windows starts the primary thread suspended, assigns an unnamed kill-on-close
Job Object, confirms membership, then resumes. This includes interpreter
redirectors and their descendants. No process is selected by executable name.
The supported Popen surface is intentionally limited to file-backed output and
DEVNULL/file-backed stdin; PIPE and shell commands are not supported.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import signal
import subprocess
import threading
import time


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
        'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]


class _BasicLimit(ctypes.Structure):
    _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong),
                ('PerJobUserTimeLimit', ctypes.c_longlong), ('LimitFlags', wintypes.DWORD),
                ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t),
                ('ActiveProcessLimit', wintypes.DWORD), ('Affinity', ctypes.c_size_t),
                ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [('BasicLimitInformation', _BasicLimit), ('IoInfo', _IoCounters),
                ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]


class _BasicAccounting(ctypes.Structure):
    # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, QueryInformationJobObject class1.
    _fields_ = [(name, ctypes.c_longlong) for name in (
        'TotalUserTime', 'TotalKernelTime', 'ThisPeriodTotalUserTime', 'ThisPeriodTotalKernelTime')]
    _fields_ += [(name, wintypes.DWORD) for name in (
        'TotalPageFaultCount', 'TotalProcesses', 'ActiveProcesses', 'TotalTerminatedProcesses')]


class _CpuRateControl(ctypes.Structure):
    # JOBOBJECT_CPU_RATE_CONTROL_INFORMATION, hard-cap arm of the DWORD union.
    _fields_ = [('ControlFlags', wintypes.DWORD), ('CpuRate', wintypes.DWORD)]


def _processor_topology(api):
    """Count every processor group; never normalize a cap using os.cpu_count.

    Maximum counts include potential hot-add processors. Using that denominator
    is deliberately conservative even when fewer processors are currently active.
    Unsupported APIs, inconsistent or unrepresentable topology refuse.
    """
    signatures = {
        'GetActiveProcessorGroupCount': ([], wintypes.WORD),
        'GetMaximumProcessorGroupCount': ([], wintypes.WORD),
        'GetActiveProcessorCount': ([wintypes.WORD], wintypes.DWORD),
        'GetMaximumProcessorCount': ([wintypes.WORD], wintypes.DWORD),
    }
    try:
        for name, (arguments, result) in signatures.items():
            function = getattr(api, name)
            function.argtypes, function.restype = arguments, result
    except AttributeError as error:
        raise OSError('Owned worker group-aware CPU topology API is unavailable') from error
    active_groups = int(api.GetActiveProcessorGroupCount())
    maximum_groups = int(api.GetMaximumProcessorGroupCount())
    if not 1 <= active_groups <= maximum_groups <= 64:
        raise OSError('Owned worker processor group counts are unsupported')
    active = [int(api.GetActiveProcessorCount(group)) for group in range(active_groups)]
    maximum = [int(api.GetMaximumProcessorCount(group)) for group in range(maximum_groups)]
    if (any(not 1 <= value <= 64 for value in active + maximum)
            or any(value > maximum[group] for group, value in enumerate(active))
            or sum(active) != int(api.GetActiveProcessorCount(0xffff))
            or sum(maximum) != int(api.GetMaximumProcessorCount(0xffff))):
        raise OSError('Owned worker all-group CPU topology is inconsistent')
    return {'active_processors_by_group': active, 'maximum_processors_by_group': maximum,
            'active_logical_processors': sum(active), 'maximum_logical_processors': sum(maximum)}


def _cpu_hard_cap_rate(equivalents, maximum_processors):
    if type(equivalents) is not int or equivalents <= 0:
        raise ValueError('max_cpu_equivalents must be a positive integer')
    if not 1 <= equivalents <= maximum_processors:
        raise ValueError('max_cpu_equivalents exceeds the system logical-processor capacity')
    rate = 10000 * equivalents // maximum_processors
    if not 1 <= rate <= 10000:
        raise OSError('Owned worker CPU hard cap cannot represent the requested budget')
    return rate


def _kernel32():
    library = ctypes.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'CreateJobObjectW': ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
        'SetInformationJobObject': ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        'QueryInformationJobObject': ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
        'AssignProcessToJobObject': ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        'IsProcessInJob': ([wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)], wintypes.BOOL),
        'TerminateJobObject': ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        'ResumeThread': ([wintypes.HANDLE], wintypes.DWORD),
        'GetProcessTimes': ([wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4, wintypes.BOOL),
        'GetProcessAffinityMask': ([wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)], wintypes.BOOL),
        'SetProcessAffinityMask': ([wintypes.HANDLE, ctypes.c_size_t], wintypes.BOOL),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, result
    return library


def _require(success, action):
    if not success:
        raise OSError(ctypes.get_last_error(), f'Owned worker {action} failed')


def _query_job_process_ids(api, job):
    """Bounded native list shared by retained owners and current-Job proofs."""
    capacity = 32
    while capacity <= 4096:
        class ProcessList(ctypes.Structure):
            _fields_ = [('NumberOfAssignedProcesses', wintypes.DWORD),
                        ('NumberOfProcessIdsInList', wintypes.DWORD),
                        ('ProcessIdList', ctypes.c_size_t * capacity)]
        values, returned = ProcessList(), wintypes.DWORD()
        success = api.QueryInformationJobObject(job, 3, ctypes.byref(values),
            ctypes.sizeof(values), ctypes.byref(returned))
        error = 0 if success else ctypes.get_last_error()
        if not success and error != 234:  # ERROR_MORE_DATA
            raise OSError(error, 'Owned worker job process-ID query failed')
        assigned, count = int(values.NumberOfAssignedProcesses), int(values.NumberOfProcessIdsInList)
        if count > capacity or count > assigned:
            raise OSError('Owned worker job process-ID query returned invalid counts')
        if not success or count < assigned:
            capacity = max(capacity * 2, assigned)
            continue
        minimum = ProcessList.ProcessIdList.offset + count * ctypes.sizeof(ctypes.c_size_t)
        if not minimum <= returned.value <= ctypes.sizeof(values):
            raise OSError('Owned worker job process-ID query returned incomplete data')
        pids = [int(values.ProcessIdList[index]) for index in range(count)]
        if any(pid <= 0 for pid in pids) or len(set(pids)) != len(pids):
            raise OSError('Owned worker job process-ID query returned invalid identifiers')
        return pids
    raise OSError('Owned worker job process-ID query exceeds its4096-member observation bound')


def _cpu_limit_record(equivalents, rate, topology):
    return {
        'scope': 'windows_job_cpu_scheduling_budget_including_descendants_and_nested_jobs',
        'requested_logical_processor_equivalents': equivalents,
        'control_flags': 5, 'cpu_rate_per_10000': rate,
        'maximum_logical_processor_equivalents': rate * topology['maximum_logical_processors'] / 10000,
        'topology': {key: list(value) if isinstance(value, list) else value for key, value in topology.items()},
        'measurement_source': 'QueryInformationJobObject JobObjectCpuRateControlInformation',
        'note': 'Scheduling-interval hard cap, not affinity, instantaneous concurrency, native solver threads or license allocation; ancestor jobs may reduce it further.'}


def verify_current_windows_job_limits(*, max_memory_bytes, max_cpu_equivalents):
    """Read-only native admission proof for the current process's immediate Job.

    This closes direct worker/entrypoint bypasses of an outer launch wrapper.
    Files or caller declarations are not evidence. NULL Job queries refer to the
    immediate Job of this process. We conservatively refuse if that Job cannot
    itself prove the exact limits, even if an unobserved ancestor might enforce
    them. Ancestor limits may make a proved budget stricter. No Job is created,
    changed, opened by name, or adopted; this grants no native launch authority.
    """
    if os.name != 'nt':
        raise OSError('Current Job resource proof requires Windows')
    if (type(max_memory_bytes) is not int or max_memory_bytes <= 0
            or max_memory_bytes > ctypes.c_size_t(-1).value):
        raise ValueError('max_memory_bytes must be a positive integer that fits Windows SIZE_T')
    if type(max_cpu_equivalents) is not int or max_cpu_equivalents <= 0:
        raise ValueError('max_cpu_equivalents must be a positive integer')
    import _winapi
    api = _kernel32()
    member = wintypes.BOOL()
    _require(api.IsProcessInJob(_winapi.GetCurrentProcess(), None, ctypes.byref(member)) and member.value,
             'current process Job membership proof')
    topology = _processor_topology(api)
    expected_rate = _cpu_hard_cap_rate(max_cpu_equivalents, topology['maximum_logical_processors'])
    limits, returned = _ExtendedLimit(), wintypes.DWORD()
    _require(api.QueryInformationJobObject(None, 9, ctypes.byref(limits), ctypes.sizeof(limits), ctypes.byref(returned)),
             'current Job memory-limit query')
    if returned.value != ctypes.sizeof(limits):
        raise OSError('Current Job limit proof returned an incomplete structure')
    flags = limits.BasicLimitInformation.LimitFlags
    if (flags & (0x2000 | 0x200) != (0x2000 | 0x200)
            or flags & (0x800 | 0x1000) or limits.JobMemoryLimit != max_memory_bytes):
        raise OSError('Current Job cannot prove exact memory, kill-on-close and no-breakaway limits')
    cpu, returned = _CpuRateControl(), wintypes.DWORD()
    _require(api.QueryInformationJobObject(None, 15, ctypes.byref(cpu), ctypes.sizeof(cpu), ctypes.byref(returned)),
             'current Job CPU hard-cap query')
    if returned.value != ctypes.sizeof(cpu) or cpu.ControlFlags != 5 or cpu.CpuRate != expected_rate:
        raise OSError('Current Job cannot prove the exact CPU hard cap')
    if _processor_topology(api) != topology:
        raise OSError('Current Job CPU topology changed during resource proof')
    return {'schema': 'metaclaw.current-windows-job-resource-proof/1', 'pid': os.getpid(),
            'job_query_scope': 'current_process_immediate_job',
            'memory_limit_bytes': int(limits.JobMemoryLimit), 'limit_flags': int(flags),
            'kill_on_close': True, 'breakaway_permitted': False,
            'cpu_limit': _cpu_limit_record(max_cpu_equivalents, int(cpu.CpuRate), topology)}


def verify_current_windows_job_member(*, expected_pid, expected_creation_time,
                                      max_memory_bytes, max_cpu_equivalents):
    """Prove a live, creation-bound process belongs to the currently capped Job.

    A NULL Job PID-list query observes this caller's immediate Job, not merely
    whether the candidate belongs to any Job. Reprove exact limits on both sides
    of that observation. An unidentified/unrestricted inner Job refuses.

    The only acquired handle is a temporary QUERY_LIMITED_INFORMATION|SYNCHRONIZE
    process handle, always closed here; no Job handle is acquired or kept alive.
    This does not adopt/control the process, verify its executable/freshness, or
    promise future liveness. The caller owns the fresh native lease and repeats
    this proof immediately before consequential native work.
    """
    if os.name != 'nt':
        raise OSError('Current Job membership proof requires Windows')
    if type(expected_pid) is not int or not 0 < expected_pid <= 0xffffffff:
        raise ValueError('expected_pid must be a positive Windows DWORD process ID')
    if (type(expected_creation_time) not in (int, float)
            or not math.isfinite(expected_creation_time) or expected_creation_time <= 0):
        raise ValueError('expected_creation_time must be finite positive Unix seconds')
    proof = verify_current_windows_job_limits(max_memory_bytes=max_memory_bytes,
                                             max_cpu_equivalents=max_cpu_equivalents)
    import _winapi
    api = _kernel32()
    process = _winapi.OpenProcess(0x00100000 | 0x00001000, False, expected_pid)
    _require(process, 'candidate process query handle')
    try:
        if _winapi.WaitForSingleObject(process, 0) != 258:  # WAIT_TIMEOUT means still running.
            raise OSError('Current Job candidate process has exited or is unobservable')
        creation, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        _require(api.GetProcessTimes(process, ctypes.byref(creation), ctypes.byref(exited),
                                    ctypes.byref(kernel), ctypes.byref(user)), 'candidate creation-time query')
        ticks = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        created = float(ticks - 116_444_736_000_000_000) / 10_000_000
        if created != expected_creation_time:
            raise OSError('Current Job candidate creation identity differs from its lease')
        if expected_pid not in _query_job_process_ids(api, None):
            raise OSError('Candidate process is not a member of the verified current Job')
        final = verify_current_windows_job_limits(max_memory_bytes=max_memory_bytes,
                                                 max_cpu_equivalents=max_cpu_equivalents)
        if final != proof:
            raise OSError('Current Job resource proof changed during membership observation')
        if _winapi.WaitForSingleObject(process, 0) != 258:
            raise OSError('Current Job candidate exited during membership observation')
        return {'schema': 'metaclaw.current-windows-job-member-proof/1',
                'job_query_scope': 'current_process_immediate_job', 'observer_pid': os.getpid(),
                'member_pid': expected_pid, 'member_creation_time': created,
                'live_member': True, 'control_authority': False, 'job_resource_proof': final}
    finally:
        _winapi.CloseHandle(process)


class WindowsOwnedProcess:
    """Owned Windows tree with optional aggregate memory and CPU ceilings.

    ``max_memory_bytes`` limits virtual memory committed by this local Job Object,
    including descendants. It is not a resident-set, GPU, or remote-service limit.
    Allocation above the ceiling is denied by Windows; the child can handle that
    failure. The memory limit itself does not promise automatic process exit.

    ``max_cpu_equivalents`` is a conservative job-wide CPU scheduling budget,
    NOT an affinity mask, thread/core count, or solver license setting. The hard
    cap is floor(10000 * budget / maximum all-group logical processors). Windows
    applies it over each scheduling interval, including descendants/nested jobs;
    simultaneous execution on more processors within an interval is possible.
    Parent-job restrictions can make it stricter. No shared defaults are changed.

    ``cpu_affinity`` lists logical processors of the child's primary processor
    group. It is set on the suspended child, read back, and only then is the
    child resumed; descendants inherit it. The caller's own affinity is never
    changed, so a caller whose threads span several processor groups (where
    Windows refuses a process affinity mask) can still bound its child.
    """

    def __init__(self, args, *, cwd=None, env=None, stdin=subprocess.DEVNULL,
                 stdout=None, stderr=None, creationflags=0, close_fds=True,
                 shell=False, start_new_session=False, max_memory_bytes=None,
                 max_cpu_equivalents=None, cpu_affinity=None):
        if os.name != 'nt':
            raise OSError('WindowsOwnedProcess requires Windows')
        if max_memory_bytes is not None and (type(max_memory_bytes) is not int
                or max_memory_bytes <= 0 or max_memory_bytes > ctypes.c_size_t(-1).value):
            raise ValueError('max_memory_bytes must be a positive integer that fits Windows SIZE_T')
        if max_cpu_equivalents is not None and (type(max_cpu_equivalents) is not int or max_cpu_equivalents <= 0):
            raise ValueError('max_cpu_equivalents must be a positive integer')
        affinity_mask = None
        if cpu_affinity is not None:
            processors = list(cpu_affinity)
            width = 8 * ctypes.sizeof(ctypes.c_size_t)
            if (not processors or any(type(item) is not int or not 0 <= item < width for item in processors)
                    or len(set(processors)) != len(processors)):
                raise ValueError('cpu_affinity must list distinct logical processors of one processor group')
            affinity_mask = sum(1 << item for item in processors)
        if shell or start_new_session or not close_fds:
            raise ValueError('Owned workers require shell=False, close_fds=True and no external session setup')
        if isinstance(args, (str, bytes)) or not args:
            raise ValueError('Owned workers require an argument sequence')
        self.args = [os.fspath(item) for item in args]
        if any(not isinstance(item, str) or '\0' in item for item in self.args):
            raise ValueError('Worker arguments must be strings without NUL characters')
        if creationflags & (0x01000000 | 0x00000008):
            raise ValueError('Owned workers cannot request breakaway or detached-process flags')
        if stdin == subprocess.PIPE or stdout == subprocess.PIPE or stderr == subprocess.PIPE:
            raise ValueError('Use file-backed logs and DEVNULL stdin; PIPE is unsupported')
        if stdin == subprocess.STDOUT or stdout == subprocess.STDOUT:
            raise ValueError('STDOUT redirection is supported only for stderr')
        import _winapi
        import msvcrt
        self._winapi = _winapi
        self._api = _kernel32()
        self._lock = threading.RLock()
        self._process = self._job = None
        self.pid = 0
        self.returncode = None
        self.stdin = self.stdout = self.stderr = None
        self.created_suspended = self.assigned_before_resume = self.resumed = False
        self.cpu_affinity = None
        self._memory_limit = max_memory_bytes
        self._cpu_limit = max_cpu_equivalents
        self._cpu_topology = self._cpu_rate = None
        self._usage = {'peak_job_committed_bytes': 0, 'enforced_limit_bytes': max_memory_bytes,
                       'scope': 'windows_job_committed_memory_including_descendants',
                       'measurement_source': 'Windows PeakJobMemoryUsed',
                       'peak_counter_note': 'Native high-water counter may include denied commit attempts and exceed the enforced limit; not RSS.'}
        thread = None
        handles, files = [], []
        try:
            self._job = self._api.CreateJobObjectW(None, None)
            _require(self._job, 'job creation')
            limits = _ExtendedLimit()
            limits.BasicLimitInformation.LimitFlags = 0x00002000  # KILL_ON_JOB_CLOSE, no breakaway
            if max_memory_bytes is not None:
                limits.BasicLimitInformation.LimitFlags |= 0x00000200  # JOB_OBJECT_LIMIT_JOB_MEMORY
                limits.JobMemoryLimit = max_memory_bytes
            _require(self._api.SetInformationJobObject(self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits)), 'job limits')
            if self._cpu_limit is not None:
                self._cpu_topology = _processor_topology(self._api)
                self._cpu_rate = _cpu_hard_cap_rate(self._cpu_limit, self._cpu_topology['maximum_logical_processors'])
                cpu = _CpuRateControl(0x1 | 0x4, self._cpu_rate)  # ENABLE | HARD_CAP
                _require(self._api.SetInformationJobObject(self._job, 15, ctypes.byref(cpu), ctypes.sizeof(cpu)), 'CPU hard-cap configuration')
            self._verify_limits()
            current = _winapi.GetCurrentProcess()

            def duplicate(stream, standard, mode):
                if stream == subprocess.DEVNULL:
                    file = open(os.devnull, mode)
                    files.append(file)
                    handle = msvcrt.get_osfhandle(file.fileno())
                elif stream is None:
                    handle = _winapi.GetStdHandle(standard)
                    if handle in (None, 0, -1):
                        return duplicate(subprocess.DEVNULL, standard, mode)
                else:
                    descriptor = stream if isinstance(stream, int) else stream.fileno()
                    handle = msvcrt.get_osfhandle(descriptor)
                owned = _winapi.DuplicateHandle(current, handle, current, 0, True, _winapi.DUPLICATE_SAME_ACCESS)
                handles.append(owned)
                return owned

            startup = subprocess.STARTUPINFO()
            startup.dwFlags = subprocess.STARTF_USESTDHANDLES | subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
            startup.hStdInput = duplicate(stdin, _winapi.STD_INPUT_HANDLE, 'rb')
            startup.hStdOutput = duplicate(stdout, _winapi.STD_OUTPUT_HANDLE, 'ab')
            startup.hStdError = startup.hStdOutput if stderr == subprocess.STDOUT else duplicate(stderr, _winapi.STD_ERROR_HANDLE, 'ab')
            startup.lpAttributeList = {'handle_list': list(dict.fromkeys(handles))}
            flags = creationflags | 0x00000004 | subprocess.CREATE_NO_WINDOW
            self._process, thread, self.pid, _ = _winapi.CreateProcess(
                self.args[0], subprocess.list2cmdline(self.args), None, None, True,
                flags, env, None if cwd is None else os.fspath(cwd), startup)
            self.created_suspended = True
            _require(self._api.AssignProcessToJobObject(self._job, self._process), 'suspended job assignment')
            member = wintypes.BOOL()
            _require(self._api.IsProcessInJob(self._process, self._job, ctypes.byref(member)) and member.value, 'job membership confirmation')
            self._verify_limits()  # Do not execute even one instruction with unconfirmed limits.
            if affinity_mask is not None:
                self.cpu_affinity = self._set_suspended_affinity(affinity_mask)
            self.assigned_before_resume = True
            previous = self._api.ResumeThread(thread)
            _require(previous == 1, 'primary thread resume')
            self.resumed = True
        except BaseException:
            if self._process is not None:
                try:
                    _winapi.TerminateProcess(self._process, 1)
                    _winapi.WaitForSingleObject(self._process, 5000)
                except OSError:
                    pass
            self.close()
            raise
        finally:
            if thread is not None:
                _winapi.CloseHandle(thread)
            for handle in handles:
                _winapi.CloseHandle(handle)
            for file in files:
                file.close()

    def _set_suspended_affinity(self, mask):
        def read():
            process, system = ctypes.c_size_t(), ctypes.c_size_t()
            _require(self._api.GetProcessAffinityMask(self._process, ctypes.byref(process), ctypes.byref(system)), 'child affinity query')
            return process.value, system.value
        _, system = read()
        if mask & ~system:
            raise ValueError('cpu_affinity names processors outside the child primary processor group')
        _require(self._api.SetProcessAffinityMask(self._process, mask), 'suspended child affinity')
        if read()[0] != mask:
            raise OSError('Owned worker affinity read-back differs from the requested processors')
        return [bit for bit in range(8 * ctypes.sizeof(ctypes.c_size_t)) if mask >> bit & 1]

    def _query_limits(self):
        limits, returned = _ExtendedLimit(), wintypes.DWORD()
        _require(self._api.QueryInformationJobObject(self._job, 9, ctypes.byref(limits),
                 ctypes.sizeof(limits), ctypes.byref(returned)), 'job limit query')
        if returned.value != ctypes.sizeof(limits):
            raise OSError('Owned worker job limit query returned an incomplete structure')
        return limits

    def creation_time(self):
        """Unix creation seconds from the retained handle, including after exit.

        Unlike a PID lookup this still identifies an already-exited owned child.
        https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes
        """
        with self._lock:
            if self._process is None:
                raise ValueError('Owned process handle is closed')
            creation, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
            _require(self._api.GetProcessTimes(self._process, ctypes.byref(creation),
                ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)), 'creation time query')
            ticks = (int(creation.dwHighDateTime)<<32) | int(creation.dwLowDateTime)
            # Match psutil's Windows identity conversion exactly: integer epoch
            # subtraction, then a double cast before division. Python int/int
            # division can otherwise differ by one ULP from the marker owner.
            return float(ticks-116_444_736_000_000_000)/10_000_000

    def _verify_limits(self):
        limits = self._query_limits()
        flags = limits.BasicLimitInformation.LimitFlags
        if not flags & 0x00002000:
            raise OSError('Owned worker kill-on-close limit was not retained')
        if self._memory_limit is not None and (not flags & 0x00000200
                or limits.JobMemoryLimit != self._memory_limit):
            raise OSError('Owned worker aggregate committed-memory limit was not retained')
        if self._cpu_limit is not None:
            if flags & (0x00000800 | 0x00001000):
                raise OSError('Owned worker CPU-limited job must not permit child breakaway')
            if _processor_topology(self._api) != self._cpu_topology:
                raise OSError('Owned worker CPU topology changed before resume')
            self._verify_cpu_limit()

    def _verify_cpu_limit(self):
        cpu, returned = _CpuRateControl(), wintypes.DWORD()
        _require(self._api.QueryInformationJobObject(self._job, 15, ctypes.byref(cpu),
            ctypes.sizeof(cpu), ctypes.byref(returned)), 'CPU hard-cap query')
        if (returned.value != ctypes.sizeof(cpu) or cpu.ControlFlags != 0x5
                or cpu.CpuRate != self._cpu_rate):
            raise OSError('Owned worker CPU hard cap was not retained exactly')
        self._usage['cpu_limit'] = _cpu_limit_record(self._cpu_limit, int(cpu.CpuRate), self._cpu_topology)

    def resource_usage(self):
        """Query peak local job commitment; retain the last snapshot after close.

        Microsoft JobMemoryLimit/PeakJobMemoryUsed share the job commitment scope:
        https://learn.microsoft.com/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information
        A default-None owner does not impose a memory limit; an ancestor job or OS
        may independently constrain it. The peak is not a physical-RAM measurement.
        In actual allocation-denial tests the native high-water counter includes
        the failed request. Preserve it, without clamping or treating it alone as
        evidence that an above-limit allocation succeeded.
        """
        with self._lock:
            if self._job is not None:
                limits = self._query_limits()
                self._usage = {**self._usage, 'peak_job_committed_bytes': int(limits.PeakJobMemoryUsed),
                               'enforced_limit_bytes': (int(limits.JobMemoryLimit)
                                   if limits.BasicLimitInformation.LimitFlags & 0x00000200 else None),
                               'scope': 'windows_job_committed_memory_including_descendants'}
                if self._cpu_limit is not None:
                    self._verify_cpu_limit()
            # CPU topology contains lists; callers cannot change the retained evidence.
            import copy
            return copy.deepcopy(self._usage)

    def poll(self):
        with self._lock:
            if self.returncode is None and self._process is not None:
                if self._winapi.WaitForSingleObject(self._process, 0) == self._winapi.WAIT_OBJECT_0:
                    self.returncode = self._winapi.GetExitCodeProcess(self._process)
            return self.returncode

    def tree_status(self):
        """Observe the owned job, independently of the primary process exit.

        ActiveProcesses is job-wide; closing the job first would lose this
        observation. Callers must not label killed surviving children completed.
        https://learn.microsoft.com/windows/win32/api/winnt/ns-winnt-jobobject_basic_accounting_information
        """
        with self._lock:
            if self._job is None:
                raise ValueError('Owned job is closed; tree completion cannot be observed')
            accounting = _BasicAccounting()
            _require(self._api.QueryInformationJobObject(self._job, 1, ctypes.byref(accounting),
                ctypes.sizeof(accounting), None), 'job active-process accounting')
            return {'scope': 'windows_job_including_descendants',
                    'active_processes': int(accounting.ActiveProcesses),
                    'total_processes': int(accounting.TotalProcesses),
                    'terminated_by_limit': int(accounting.TotalTerminatedProcesses),
                    'root_exit_code': self.poll()}

    def process_ids(self):
        """Read current Job members, including nested jobs; no control authority.

        Membership and later PID metadata are separate observations. Processes
        may exit or PIDs may be reused between them. The retained Job owns the
        tree; this returned list does not grant ownership of a later PID lookup.
        https://learn.microsoft.com/windows/win32/api/winnt/ns-winnt-jobobject_basic_process_id_list
        """
        with self._lock:
            if self._job is None:
                raise ValueError('Owned job is closed; process membership cannot be observed')
            return _query_job_process_ids(self._api, self._job)

    def wait(self, timeout=None):
        if timeout is not None and (not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0):
            raise ValueError('timeout must be a finite nonnegative number')
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self.poll() is not None:
                    return self.returncode
                if self._process is None:
                    raise ValueError('Worker process handle is closed')
                remaining = None if deadline is None else max(0., deadline - time.monotonic())
                milliseconds = 100 if remaining is None else min(100, math.ceil(remaining * 1000))
                outcome = self._winapi.WaitForSingleObject(self._process, milliseconds)
                if outcome == self._winapi.WAIT_OBJECT_0:
                    self.returncode = self._winapi.GetExitCodeProcess(self._process)
                    return self.returncode
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.args, timeout)

    def terminate(self):
        with self._lock:
            if self._job is not None:
                _require(self._api.TerminateJobObject(self._job, 1), 'tree termination')

    kill = terminate

    def close(self):
        """Release ownership; kill any surviving descendants even after root exit."""
        with self._lock:
            if self._job is not None:
                try:
                    self.resource_usage()
                except OSError:
                    pass  # Measurement failure must never prevent tree cleanup.
                self._winapi.CloseHandle(self._job)
                self._job = None
            if self._process is not None:
                if self._winapi.WaitForSingleObject(self._process, 5000) == self._winapi.WAIT_OBJECT_0:
                    self.returncode = self._winapi.GetExitCodeProcess(self._process)
                self._winapi.CloseHandle(self._process)
                self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RetainedWindowsJobView(WindowsOwnedProcess):
    """Non-owning view of the SAME original retained Windows handles.

    Construct before the existing controller resumes its suspended child.
    This never creates/opens a Job, adopts a PID, or closes caller handles.
    """
    def __init__(self, *, process_handle, job_handle, expected_pid,
                 created_suspended, assigned_before_resume, max_memory_bytes):
        if os.name != 'nt' or created_suspended is not True or assigned_before_resume is not True:
            raise ValueError('Retained view requires original suspended assignment')
        import _winapi
        self._winapi, self._api = _winapi, _kernel32()
        self._lock = threading.RLock()
        self._process, self._job = process_handle, job_handle
        self._api.GetProcessId.argtypes=[wintypes.HANDLE];self._api.GetProcessId.restype=wintypes.DWORD
        actual=int(self._api.GetProcessId(process_handle))
        if type(expected_pid) is not int or actual != expected_pid or actual <= 0:
            raise ValueError('Retained process handle identity differs')
        member=wintypes.BOOL()
        _require(self._api.IsProcessInJob(process_handle,job_handle,ctypes.byref(member)) and member.value,
                 'original retained Job membership')
        self.pid,self.args,self.returncode=actual,('retained-original-process',),None
        self.created_suspended=self.assigned_before_resume=True
        self._memory_limit=max_memory_bytes
        self._cpu_limit=None  # Retained views do not create or configure a CPU policy.
        self._usage={}
        self._verify_limits();self.creation_time()
    def close(self):
        # Ownership stays with the original production controller.
        with self._lock:
            self._process=self._job=None


class PosixOwnedProcess:
    """Existing non-Windows runtime support through a fresh process group."""

    def __init__(self, args, *, creationflags=0, start_new_session=False, max_memory_bytes=None,
                 max_cpu_equivalents=None, **kwargs):
        if max_cpu_equivalents is not None:
            raise NotImplementedError('Owned CPU hard caps require Windows Job Objects; this platform cannot enforce max_cpu_equivalents')
        if max_memory_bytes is not None:
            raise NotImplementedError('Owned committed-memory ceilings require Windows Job Objects; this platform cannot enforce max_memory_bytes')
        if creationflags:
            raise ValueError('Windows creation flags are not valid on this platform')
        if kwargs.get('shell'):
            raise ValueError('Owned workers do not execute shell commands')
        self._process = subprocess.Popen(args, start_new_session=True, **kwargs)
        self.args, self.pid = self._process.args, self._process.pid
        self.stdin, self.stdout, self.stderr = self._process.stdin, self._process.stdout, self._process.stderr
        self._closed = False

    @property
    def returncode(self):
        return self._process.returncode

    def poll(self):
        return self._process.poll()

    def wait(self, timeout=None):
        return self._process.wait(timeout=timeout)

    def terminate(self):
        if not self._closed:
            try:
                os.killpg(self.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def kill(self):
        if not self._closed:
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self):
        if not self._closed:
            self.kill()
            self._process.wait(timeout=5)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def popen(args, **kwargs):
    """Owned worker factory supporting the Popen arguments documented above."""
    return (WindowsOwnedProcess if os.name == 'nt' else PosixOwnedProcess)(args, **kwargs)


OwnedProcess = WindowsOwnedProcess if os.name == 'nt' else PosixOwnedProcess
