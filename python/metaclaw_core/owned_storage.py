"""Creation-bound Job storage monitoring, including blocking native children.

This is a polling monitor, NOT a filesystem hard quota. A writer can overshoot
between scans; every scan has a time window and violations preserve observations.
All control files/journal are inside the measured case. Only the bounded final
controller receipt is outside it, allowing a final inclusive quiescent sample.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager, nullcontext
import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import stat
import threading
import time
import uuid

from .owned_process import WindowsOwnedProcess
from .owned_scratch import checked_root

ENVIRONMENT = 'METACLAW_PCB3D_STORAGE_WATCHDOG'
SCHEMA = 'metaclaw.owned-storage-watchdog/1'
SCHEMA_V2 = 'metaclaw.owned-storage-watchdog/2'
SCHEMA_V3 = 'metaclaw.owned-storage-watchdog/3'
SCHEMA_V4 = 'metaclaw.owned-storage-watchdog/4'
PUBLICATION_V2='metaclaw.owned-storage-final-file-ready/2'
PHASES_V2 = ('host-before-license','worker-before-native-admission','worker-before-analyze','worker-after-analyze')
PHASES_RETAINED = ('host-before-license','worker-before-native-admission','worker-before-reopen','worker-before-export','worker-after-export')

@dataclass(frozen=True)
class RetainedPortExportPhases:
    """Code-only closed phase selection; no arbitrary request phase arrays."""

def retained_port_export_phases():
    return RetainedPortExportPhases()

LONG_PORT_LIMITS={
    'a2_e8_ports_refine_16k32k':(64<<30,4800,6000),
    'a2_e8_ports_refine_32k64k':(256<<30,19000,21000)}

@dataclass(frozen=True)
class LongPortRefinementPhases:
    case:str
    def __post_init__(self):
        require(type(self.case)is str and self.case in LONG_PORT_LIMITS,'closed long-port case required')

def long_port_refinement_phases(case):
    return LongPortRefinementPhases(case)

def phase_profile_record(profile):
    if type(profile)is LongPortRefinementPhases:
        memory,api,whole=LONG_PORT_LIMITS[profile.case]
        return dict(schema='metaclaw.owned-storage-phase-profile/4',profile='pcb-long-port-refinement-v1',
            case=profile.case,phases=list(PHASES_V2),memory_bytes=memory,actual_Analyze_API_wall_seconds=api,
            whole_seconds=whole,sample_journal_bytes=512<<20)
    require(type(profile)is RetainedPortExportPhases,'closed retained-port phase profile required')
    return dict(schema='metaclaw.owned-storage-phase-profile/3',profile='pcb-retained-port-export-v1',phases=list(PHASES_RETAINED))



def require(value, message):
    if not value:
        raise ValueError('Owned storage: '+message)


@dataclass(frozen=True)
class StorageLimits:
    case_bytes: int = 8 << 30
    case_files: int = 4096
    export_bytes: int = 4 << 30
    poll_seconds: float = .25

    def __post_init__(self):
        require(all(type(v) is int and v > 0 for v in
                    (self.case_bytes, self.case_files, self.export_bytes)), 'positive integer budgets required')
        require(self.export_bytes <= self.case_bytes and self.case_files <= 1_000_000,
                'export/file budget invalid')
        require(type(self.poll_seconds) in (int, float) and math.isfinite(self.poll_seconds)
                and .01 <= self.poll_seconds <= 2, 'poll interval must be0.01..2seconds')


class StorageViolation(ValueError):
    def __init__(self, reason, sample):
        super().__init__(reason)
        self.sample = sample


def canonical_path(value, *, directory=False, may_be_absent=False):
    path = Path(value).absolute()
    require(path == path.resolve(), 'raw path is not canonical/contained')
    for item in [*reversed(path.parents), path]:
        try:
            info = item.lstat()
        except FileNotFoundError:
            require(may_be_absent, 'path is absent')
            continue
        require(not stat.S_ISLNK(info.st_mode)
                and not getattr(info, 'st_file_attributes', 0) & 0x400, 'reparse path/ancestor refused')
    if directory and not may_be_absent:
        require(path.is_dir(), 'directory required')
    return path


def _roots(case_root, export_root):
    root = checked_root(case_root)
    export = canonical_path(export_root, may_be_absent=True)
    require(export != root and export.is_relative_to(root), 'export must be a strict case descendant')
    return root, export


def _identity(info):
    return (info.st_dev, info.st_ino)


def _missing(directory,root,sample):
    if directory==root:
        raise FileNotFoundError('Exact case root disappeared: '+str(root))
    require(directory.is_relative_to(root),'Internal directory escaped root')
    sample.setdefault('vanished_directories',[]).append(str(directory))

def _directory_valid(directory,root,sample):
    try:
        canonical_path(directory,directory=True)
        return True
    except ValueError as error:
        # Only the exact existing missing-path condition can be classified.
        # Reparse/alias/special/depth/unknown errors are never retried.
        if str(error)!='Owned storage: path is absent':
            raise
        try:directory.lstat()
        except FileNotFoundError:
            _missing(directory,root,sample)
            return False
        raise

@contextmanager
def _entries(directory,root,sample):
    try:
        entries=os.scandir(directory)
    except FileNotFoundError:
        _missing(directory,root,sample)
        yield ()
        return
    try:
        with entries:
            yield entries
    except FileNotFoundError:
        _missing(directory,root,sample)

@dataclass(frozen=True)
class CompleteScanPolicy:
    max_attempts:int=3
    max_seconds:float=.5
    def __post_init__(self):
        require(type(self.max_attempts)is int and self.max_attempts==3,'exact3 complete-scan attempts required')
        require(type(self.max_seconds)in(int,float)and math.isfinite(self.max_seconds)and self.max_seconds==.5,'exact0.5s complete-scan acceptance window required')

@dataclass(frozen=True)
class NativeIOCompleteScanPolicy:
    """Closed native-I/O profile; independent of the unchanged /1 default."""
    max_attempts:int=3
    max_seconds:float=2.0
    def __post_init__(self):
        require(type(self.max_attempts)is int and self.max_attempts==3,'exact3 native-I/O complete-scan attempts required')
        require(type(self.max_seconds)in(int,float)and math.isfinite(self.max_seconds)and self.max_seconds==2.0,'exact2.0s native-I/O complete-scan acceptance window required')

def native_io_complete_scan_policy():
    return NativeIOCompleteScanPolicy()

def complete_scan_policy_record(policy):
    if type(policy)is NativeIOCompleteScanPolicy:
        require(asdict(policy)=={'max_attempts':3,'max_seconds':2.0},'exact typed native-I/O complete-scan policy required')
        return dict(schema='metaclaw.owned-storage-complete-scan/2',profile='native-io-v2',**asdict(policy))
    require(type(policy)is CompleteScanPolicy and asdict(policy)=={'max_attempts':3,'max_seconds':.5},'exact typed complete-scan policy required')
    return dict(schema='metaclaw.owned-storage-complete-scan/1',**asdict(policy))


def scan_owned_storage_complete(case_root,export_root,limits,*,policy,record_attempt,active_check=None):
    complete_scan_policy_record(policy)
    require(callable(record_attempt)and(active_check is None or callable(active_check)),'attempt recorder and optional active check required')
    start=time.monotonic();history=[];pinned=None
    def active():
        if active_check is not None:active_check()
    active()
    def refusal_sample(reason):
        # Preserve the last OBSERVED failure counters for diagnostics only.
        # This result is always incomplete and never becomes an admission.
        sample=copy.deepcopy(history[-1]['sample'])if history else {}
        sample.update(complete=False,error=reason,attempts=copy.deepcopy(history),
            diagnostic_counts_from_attempt=history[-1]['attempt']if history else None,
            diagnostic_counts_are_admission=False,acceptance_window_seconds=policy.max_seconds,
            elapsed_seconds=time.monotonic()-start)
        return sample
    def retain(sample,kind):
        row=dict(attempt=len(history)+1,kind=kind,sample=copy.deepcopy(sample),elapsed_seconds=time.monotonic()-start)
        history.append(row)
        try:
            active()
            record_attempt(copy.deepcopy(row))
        except Exception as error:
            failed=refusal_sample('Attempt recording refused: '+str(error))
            failed.update(recording_failed=True,error_type=type(error).__name__)
            raise StorageViolation(failed['error'],failed)from error
    def refuse(reason):
        raise StorageViolation(reason,refusal_sample(reason))
    for attempt in range(policy.max_attempts):
        active()
        if time.monotonic()-start>policy.max_seconds:refuse('Fresh complete scan deadline exceeded')
        try:
            root,export=_roots(case_root,export_root)
            identity=(_identity(root.lstat()),_identity(export.lstat())if export.exists()else None)
            if pinned is None:pinned=identity
            require(identity==pinned,'exact case root changed between attempts')
            sample=_scan_owned_storage_attempt(root,export,limits,capture_internal_disappearance=True)
            require((_identity(root.lstat()),_identity(export.lstat())if export.exists()else None)==pinned,'exact case/export root changed after attempt')
        except (OSError,ValueError)as error:
            retain(getattr(error,'sample',dict(complete=False,error=str(error),error_type=type(error).__name__)),'fatal')
            refuse('Fatal complete-scan refusal: '+str(error))
        complete=sample.get('complete')is True
        retain(sample,'fresh_complete'if complete else'incomplete_internal_window')
        elapsed=time.monotonic()-start
        if not math.isfinite(elapsed)or elapsed>policy.max_seconds:refuse('Fresh complete scan deadline exceeded')
        # Revalidate the pinned whole root after recording as well.
        try:
            actual,scope=_roots(case_root,export_root)
            require((_identity(actual.lstat()),_identity(scope.lstat())if scope.exists()else None)==pinned,'exact case/export root changed after record')
        except (OSError,ValueError)as error:refuse('Root binding refused after record: '+str(error))
        active()
        final_elapsed=time.monotonic()-start
        if not math.isfinite(final_elapsed)or final_elapsed>policy.max_seconds:refuse('Fresh complete scan deadline exceeded')
        if complete:
            return dict(complete=True,sample=sample,attempts=history,elapsed_seconds=final_elapsed,
                        max_attempts=policy.max_attempts,max_seconds=policy.max_seconds,cached_counters_used=False)
    refuse('No fresh whole complete scan within fixed attempt bound')


def scan_owned_storage(case_root, export_root, limits):
    """Original strict raw observation; no retry or changed default semantics."""
    return _scan_owned_storage_attempt(case_root,export_root,limits)


def _scan_owned_storage_attempt(case_root, export_root, limits, *, capture_internal_disappearance=False):
    """lstat only, never traverse reparse/special files or follow hardlink aliases."""
    require(isinstance(limits, StorageLimits), 'typed limits required')
    root, export = _roots(case_root, export_root)
    initial = _identity(root.lstat())
    sample = dict(started_ns=time.time_ns(), files=0, bytes=0, export_bytes=0,
                  directories=0, entries=0, complete=False, case_root=str(root), export_root=str(export))
    stack = [(root, 0)]
    try:
        while stack:
            directory, depth = stack.pop()
            require(depth <= 64, 'scan depth limit')
            if capture_internal_disappearance:
                sample["current_directory"]=str(directory)
                if not _directory_valid(directory,root,sample):continue
            else:
                canonical_path(directory, directory=True)
            with (_entries(directory,root,sample) if capture_internal_disappearance else os.scandir(directory)) as entries:
                for entry in entries:
                    sample['entries'] += 1
                    require(sample['entries'] <= limits.case_files*16, 'scan entry bound')
                    path = directory/entry.name
                    require(path.is_relative_to(root), 'member outside exact case')
                    try:
                        # Windows DirEntry's cached find-data can report nlink0
                        # without querying the file identity. Fresh lstat is
                        # required for actual hardlink/special-file admission.
                        info = path.lstat()
                    except FileNotFoundError:
                        # Atomic native/IPC rename is not a quota exemption.
                        # Retain an incomplete window; it cannot satisfy a
                        # fresh client challenge or the final terminal gate.
                        sample['vanished_entries'] = sample.get('vanished_entries', 0)+1
                        continue
                    require(not stat.S_ISLNK(info.st_mode)
                            and not getattr(info, 'st_file_attributes', 0) & 0x400,
                            'member reparse refused: '+str(path))
                    if stat.S_ISDIR(info.st_mode):
                        sample['directories'] += 1
                        stack.append((path, depth+1))
                    else:
                        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                                'special/hardlinked member refused: '+str(path))
                        sample['files'] += 1
                        sample['bytes'] += info.st_size
                        if path.is_relative_to(export):
                            sample['export_bytes'] += info.st_size
                        require(sample['files'] <= limits.case_files, 'case file budget exceeded')
                        require(sample['bytes'] <= limits.case_bytes, 'case byte budget exceeded')
                        require(sample['export_bytes'] <= limits.export_bytes, 'export byte budget exceeded')
        require(_identity(root.lstat()) == initial, 'case root identity changed during scan')
        canonical_path(root, directory=True)
        sample['complete'] = sample.get('vanished_entries', 0) == 0 and not sample.get('vanished_directories')
        return sample
    except (OSError, ValueError) as error:
        sample['error'] = str(error)
        raise StorageViolation(str(error), sample) from error
    finally:
        sample['finished_ns'] = time.time_ns()
        sample['non_atomic_observation'] = True
        sample['observed_excess'] = dict(bytes=max(0, sample['bytes']-limits.case_bytes),
            files=max(0, sample['files']-limits.case_files),
            export_bytes=max(0, sample['export_bytes']-limits.export_bytes))


def process_identity(pid):
    """Query identity/liveness only. This function supplies NO process control."""
    require(os.name == 'nt' and type(pid) is int and pid > 0, 'Windows PID identity required')
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)]*4)]
    api.GetProcessTimes.restype = wintypes.BOOL
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    handle = api.OpenProcess(0x1000 | 0x100000, False, pid)
    require(handle, 'PID identity unavailable')
    try:
        require(api.WaitForSingleObject(handle, 0) == 258, 'process identity is no longer live')
        times = [wintypes.FILETIME() for _ in range(4)]
        require(api.GetProcessTimes(handle, *[ctypes.byref(v) for v in times]), 'creation query refused')
        ticks = (int(times[0].dwHighDateTime) << 32) | times[0].dwLowDateTime
        return dict(pid=pid, created_s=float(ticks-116_444_736_000_000_000)/10_000_000)
    finally:
        require(api.CloseHandle(handle), 'identity handle close failed')


def _binding(value):
    require(type(value) is dict and set(value) == {'run_id', 'source_request', 'policy'}
            and type(value['run_id']) is str and 0 < len(value['run_id']) <= 256
            and type(value['source_request']) is dict and type(value['policy']) is dict,
            'complete run/source/policy binding required')
    raw = json.dumps(value, allow_nan=False, sort_keys=True)
    require(len(raw.encode()) <= 1 << 20, 'binding size bound')
    return json.loads(raw)


@contextmanager
def _v1_name_lock(session, timeout_seconds):
    """Serialize legacy request renames with scans of the same owned case."""
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    api.CreateMutexW.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.ReleaseMutex.argtypes = api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.ReleaseMutex.restype = api.CloseHandle.restype = wintypes.BOOL
    handle = api.CreateMutexW(None, False, 'Local\\MetaClawStorageNames-' + session)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = api.WaitForSingleObject(handle, max(0, math.ceil(timeout_seconds * 1000)))
        if result == 0xffffffff:
            raise ctypes.WinError(ctypes.get_last_error())
        require(result in (0, 0x80), 'watchdog request/scan lock timed out')
        try:
            require(result == 0, 'watchdog request/scan lock abandoned')
            yield
        finally:
            require(api.ReleaseMutex(handle), 'watchdog request/scan lock release failed')
    finally:
        require(api.CloseHandle(handle), 'watchdog request/scan lock close failed')


def _write_new(path, value, cap=2 << 20, *, rename_guard=None):
    raw = json.dumps(value, allow_nan=False, sort_keys=True).encode()
    require(len(raw) <= cap, 'control record size bound')
    canonical_path(path.parent, directory=True)
    temporary = path.with_name(path.name+'.preparing-'+uuid.uuid4().hex)
    with temporary.open('xb') as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    # Windows rename refuses an existing target. Never replace a prior proof.
    with rename_guard if rename_guard is not None else nullcontext():
        require(not path.exists(), 'control record already exists')
        temporary.rename(path)


def _read(path, cap=2 << 20):
    canonical_path(path)
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= cap,
            'bounded regular control file required')
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, 'duplicate control key')
            out[key] = value
        return out
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite control value')))

def _committed_present(path):
    path=Path(path)
    return path.is_file()and path.with_name(path.name+'.ready').exists()

def _write_committed(path,value,cap=2<<20):
    """V2 only: stable final file, closed/fsynced before zero-byte commit."""
    path=canonical_path(path,may_be_absent=True)
    marker=canonical_path(path.with_name(path.name+'.ready'),may_be_absent=True)
    require(not marker.exists(),'committed marker already exists')
    raw=json.dumps(value,allow_nan=False,sort_keys=True).encode()
    require(len(raw)<=cap,'committed control record size bound')
    with path.open('xb')as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    with marker.open('xb')as stream:stream.flush();os.fsync(stream.fileno())

def _read_committed(path,cap=2<<20):
    path=Path(path);marker=canonical_path(path.with_name(path.name+'.ready'))
    info=marker.lstat()
    require(stat.S_ISREG(info.st_mode)and info.st_nlink==1 and info.st_size==0,'zero-byte regular commit marker required')
    body=canonical_path(path);before=body.stat();result=_read(body,cap);after=body.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
        (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'committed record changed during read')
    return result

def _wait_committed(path,deadline,cap=2<<20):
    while not _committed_present(path)and time.monotonic()<deadline:time.sleep(.01)
    require(_committed_present(path),'committed control record absent at bounded deadline')
    return _read_committed(path,cap)


def validate_storage_watchdog(descriptor_path, *, case_root, export_root, binding,
                              limits, timeout_seconds=2., phase=None, complete_scan_policy=None, phase_profile=None):
    """Fresh post-scan challenge, NEVER a heartbeat/metadata readiness flag."""
    require(isinstance(limits, StorageLimits) and type(timeout_seconds) in (int, float)
            and math.isfinite(timeout_seconds) and 0 < timeout_seconds <= 10, 'client bounds required')
    root, export = _roots(case_root, export_root)
    profile=None if phase_profile is None else phase_profile_record(phase_profile)
    allowed=tuple(profile['phases']) if profile is not None else ('before-license','before-analyze','after-analyze')+PHASES_V2
    require(phase in allowed,'explicit watchdog phase required')
    expected = _binding(binding)
    path = canonical_path(descriptor_path, may_be_absent=True)
    require(path.is_relative_to(root), 'descriptor must be inside exact owned case')
    deadline = time.monotonic()+timeout_seconds
    v2=profile is not None or phase in PHASES_V2
    while not v2 and not path.is_file() and time.monotonic() < deadline:
        time.sleep(.01)
    descriptor = _wait_committed(path,deadline)if v2 else _read(path)
    protocol=descriptor.get('schema')
    expected_protocol=SCHEMA_V4 if type(phase_profile)is LongPortRefinementPhases else SCHEMA_V3 if profile is not None else SCHEMA_V2 if phase in PHASES_V2 else SCHEMA
    require(protocol==expected_protocol,'watchdog phase/protocol differs')
    if profile is not None:
        require(descriptor.get('phase_profile')==profile and complete_scan_policy==native_io_complete_scan_policy(),
                'retained phase/complete-scan profile differs')
        require(set(descriptor)=={'schema','session','case_root','export_root','binding','limits','controller','original_job_root','publication_format','complete_scan_policy','phase_profile'},
                'closed retained guardian descriptor differs')
    if v2:require(descriptor.get('publication_format')==PUBLICATION_V2,'descriptor publication version differs')
    scan_policy=None if complete_scan_policy is None else complete_scan_policy_record(complete_scan_policy)
    require(descriptor.get('complete_scan_policy')==scan_policy,'complete-scan descriptor policy differs')
    require(descriptor.get('case_root') == str(root)
            and descriptor.get('export_root') == str(export) and descriptor.get('binding') == expected
            and descriptor.get('limits') == asdict(limits), 'watcher root/source/policy/limits binding differs')
    session = descriptor.get('session')
    require(type(session) is str and len(session) == 32
            and all(c in '0123456789abcdef' for c in session), 'watcher session invalid')
    controller = descriptor['controller']
    require(process_identity(controller['pid']) == controller, 'watcher controller creation changed')
    owner = descriptor['original_job_root']
    require(process_identity(owner['pid']) == owner, 'original Job root no longer live')
    identity = process_identity(os.getpid())
    nonce = uuid.uuid4().hex
    request = dict(schema=protocol, session=session, nonce=nonce, worker=identity, phase=phase)
    if profile is not None:request['phase_profile']=profile
    request_path = path.parent/('request-'+nonce+'.json')
    if v2:
        _write_committed(request_path, request, 8192)
    else:
        _write_new(request_path, request, 8192,
                   rename_guard=_v1_name_lock(session, max(0, deadline-time.monotonic())))
    response = path.parent/('response-'+nonce+'.json')
    while not v2 and not response.is_file() and time.monotonic() < deadline:
        time.sleep(.01)
    if not v2:require(response.is_file(), 'watcher dead/missing/unbound: no fresh challenge response')
    proof = _wait_committed(response,deadline,65536)if v2 else _read(response, 65536)
    require(proof.get('schema') == protocol and proof.get('session') == session
            and proof.get('nonce') == nonce and proof.get('worker') == identity
            and proof.get('phase') == phase
            and proof.get('controller') == controller and proof.get('original_job_root') == owner
            and proof.get('accepted') is True and proof.get('sample', {}).get('complete') is True
            and proof['sample']['started_ns'] >= proof.get('request_observed_ns', math.inf),
            'fresh watcher proof is not bound/complete')
    require(proof.get('complete_scan_policy')==scan_policy,'complete-scan challenge policy differs')
    if profile is not None:require(proof.get('phase_profile')==profile,'retained challenge phase profile differs')
    if scan_policy is not None:
        summary=proof['sample'].get('complete_scan',{})
        require(summary.get('policy')==scan_policy and type(summary.get('attempts'))is int and 1<=summary['attempts']<=3,'fresh complete-scan challenge evidence differs')
    require(process_identity(controller['pid']) == controller, 'watcher died during challenge')
    return proof


class OwnedStorageWatchdog:
    def __init__(self, owner, *, case_root, export_root, binding, limits, control_root,
                 receipt_path, worker_verifier=None, sibling_sampler=None, complete_scan_policy=None, sibling_final_sampler=None, phase_profile=None):
        require(isinstance(owner, WindowsOwnedProcess) and owner.assigned_before_resume,
                'original suspended-assigned WindowsOwnedProcess required')
        require(isinstance(limits, StorageLimits), 'typed owner limits required')
        self.root, self.export = _roots(case_root, export_root)
        self.control = canonical_path(control_root, directory=True)
        require(self.control.is_relative_to(self.root), 'control artifacts must count inside case')
        self.receipt_path = canonical_path(receipt_path, may_be_absent=True)
        require(not self.receipt_path.is_relative_to(self.root) and not self.receipt_path.exists(),
                'fresh final controller receipt must be outside measured tree')
        canonical_path(self.receipt_path.parent, directory=True)
        self.owner, self.limits, self.binding = owner, limits, _binding(binding)
        require(worker_verifier is None or callable(worker_verifier),'closed worker verifier required')
        self.worker_verifier=worker_verifier
        self.phase_profile=None if phase_profile is None else phase_profile_record(phase_profile)
        require(self.phase_profile is None or(worker_verifier is not None and complete_scan_policy==native_io_complete_scan_policy()),
                'retained phases require actual worker witness and fixed native-IO scan profile')
        self.protocol=SCHEMA_V4 if type(phase_profile)is LongPortRefinementPhases else SCHEMA_V3 if self.phase_profile is not None else SCHEMA_V2 if worker_verifier is not None else SCHEMA
        self.journal_cap_bytes=self.phase_profile['sample_journal_bytes']if self.protocol==SCHEMA_V4 else 16<<20
        self.expected_phases=tuple(self.phase_profile['phases']) if self.phase_profile is not None else PHASES_V2 if worker_verifier is not None else ('before-license','before-analyze','after-analyze')
        self.role_witnesses=[]
        require(sibling_sampler is None or(worker_verifier is not None and callable(sibling_sampler)),
                'sibling observation requires the explicit version2 owner')
        require(sibling_final_sampler is None or(sibling_sampler is not None and callable(sibling_final_sampler)),'explicit sibling final sampler required')
        self.sibling_final_sampler=sibling_final_sampler
        self.sibling_sampler=sibling_sampler
        self.sibling_samples=[]
        self.complete_scan_policy=complete_scan_policy
        if complete_scan_policy is not None:complete_scan_policy_record(complete_scan_policy)
        self.scan_attempts=[]
        self.journalled_scan_attempts=0
        self.controller = process_identity(os.getpid())
        self.job_root = dict(pid=owner.pid, created_s=owner.creation_time())
        self.session = uuid.uuid4().hex
        self.descriptor = self.control/'descriptor.json'
        self.samples = []
        self.challenges = []
        self.phases = []
        self.worker_identity = None
        self.error = None
        self.terminated_original_job = False
        self._thread = None
        self._journal = None
        self._journal_bytes = 0
        self._terminal_record = None
        self._cancel=threading.Event()
        self._publication_lock=threading.RLock()

    def _log(self, row):
        with self._publication_lock:
            require(not self._cancel.is_set(),'cancelled guardian cannot publish')
            raw = (json.dumps(row, allow_nan=False, sort_keys=True)+'\n').encode()
            require(self._journal_bytes+len(raw) <= self.journal_cap_bytes, 'watchdog journal cap exceeded')
            self._journal.write(raw)
            self._journal.flush()
            self._journal_bytes += len(raw)

    def _active(self):
        require(not self._cancel.is_set(),'guardian complete scan cancelled')

    def _record_scan_attempt(self,row):
        self._active()
        row['sequence']=len(self.scan_attempts)
        self.scan_attempts.append(row)
        self._log(dict(kind='scan_attempt',attempt=row))
        self.journalled_scan_attempts+=1

    def _scan_guard(self):
        # Only /1 publishes client requests by renaming an entry during polling.
        return _v1_name_lock(self.session, 2.) if self.protocol == SCHEMA else nullcontext()

    def _sample(self):
        require(not self._cancel.is_set(),'guardian observation cancelled')
        if self.sibling_sampler is not None:
            sibling=self.sibling_sampler();self.sibling_samples.append(sibling)
            require(not self._cancel.is_set(),'guardian observation cancelled after sibling scan')
            self._log(dict(kind='host_sample',sample=sibling))
            require(sibling.get('complete')is True and sibling.get('within_envelope')is True,
                    'PCB host sibling envelope refused')
        with self._scan_guard():
            if self.complete_scan_policy is None:
                sample = scan_owned_storage(self.root, self.export, self.limits)
            else:
                observed=scan_owned_storage_complete(self.root,self.export,self.limits,
                    policy=self.complete_scan_policy,record_attempt=self._record_scan_attempt,active_check=self._active)
                sample=observed['sample']
                sample['complete_scan']=dict(policy=complete_scan_policy_record(self.complete_scan_policy),
                    attempts=len(observed['attempts']),all_raw_attempts_complete=all(v['sample'].get('complete')is True for v in observed['attempts']),
                    elapsed_seconds=observed['elapsed_seconds'])
        require(not self._cancel.is_set(),'guardian observation cancelled after native scan')
        sample['sequence'] = len(self.samples)
        self.samples.append(sample)
        self._log(dict(kind='sample', sample=sample))
        if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4):require(sample.get('complete')is True,'version2 incomplete periodic storage window')
        return sample

    def _serve(self):
        require(not self._cancel.is_set(),'cancelled guardian cannot serve')
        for path in sorted(self.control.glob('request-*.json')):
            if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4) and not _committed_present(path):continue
            nonce = path.name[8:-5]
            if nonce in self.challenges:
                continue
            require(len(nonce) == 32 and all(c in '0123456789abcdef' for c in nonce), 'bad challenge filename')
            request = _read_committed(path,8192)if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4) else _read(path, 8192)
            if self.protocol in(SCHEMA_V3,SCHEMA_V4):
                require(set(request)=={'schema','session','nonce','worker','phase','phase_profile'}and request.get('phase_profile')==self.phase_profile,'closed retained challenge profile differs')
            require(request.get('schema') == self.protocol and request.get('session') == self.session
                    and request.get('nonce') == nonce, 'challenge session differs')
            worker = request['worker']
            # PID is queried only AFTER actual retained-Job membership. It is
            # never used to attach to or control any process.
            require(worker.get('pid') in self.owner.process_ids(), 'requesting worker is foreign to original Job')
            require(process_identity(worker['pid']) == worker, 'request worker creation differs')
            require(len(self.phases)<len(self.expected_phases) and request.get('phase')==self.expected_phases[len(self.phases)],
                    'watcher phase missing/reordered/repeated')
            if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4) and request['phase']=='host-before-license':
                require(worker==self.job_root,'host role differs from actual original retained root')
                witness=dict(role='managed-host',identity=worker,actual_original_job_member=True)
            else:
                require(self.worker_identity in (None,worker), 'watcher worker identity changed between phases')
                if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4):
                    witness=self.worker_verifier(worker)
                    require(isinstance(witness,dict)and witness.get('accepted')is True and witness.get('identity')==worker,
                            'actual worker lease/identity refused')
                else:witness=None
                self.worker_identity=worker
            observed = time.time_ns()
            sample = self._sample()
            proof = dict(schema=self.protocol, session=self.session, nonce=nonce, worker=worker,
                controller=self.controller, original_job_root=self.job_root,
                phase=request['phase'], request_observed_ns=observed, sample=sample, accepted=True)
            if self.complete_scan_policy is not None:proof['complete_scan_policy']=complete_scan_policy_record(self.complete_scan_policy)
            if self.phase_profile is not None:proof['phase_profile']=self.phase_profile
            with self._publication_lock:
                require(not self._cancel.is_set(),'cancelled guardian cannot publish a challenge')
                (_write_committed if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4) else _write_new)(self.control/('response-'+nonce+'.json'), proof, 65536)
            self.challenges.append(nonce)
            self.phases.append(request['phase'])
            if witness is not None:self.role_witnesses.append(witness)

    def _monitor(self):
        try:
            while self.owner.poll() is None:
                self._sample()
                self._serve()
                time.sleep(self.limits.poll_seconds)
            deadline = time.monotonic()+5
            while self.owner.tree_status()['active_processes'] and time.monotonic() < deadline:
                self._sample()
                time.sleep(min(self.limits.poll_seconds, .05))
            require(self.owner.tree_status()['active_processes'] == 0, 'original Job descendants did not drain')
        except BaseException as error:
            self.error = dict(type=type(error).__name__, message=str(error), observed_ns=time.time_ns())
            if isinstance(error, StorageViolation):
                self.samples.append(error.sample)
                self.error['violation_sample'] = error.sample
            # Authority is this original object/retained Job only, never a PID.
            if not self._cancel.is_set():
                self.owner.terminate()
                self.terminated_original_job = True
                self.owner.wait(timeout=10)
        finally:
            if self._cancel.is_set():
                # The caller has severed borrowed handle authority. No late
                # scan, process query, terminal write or success is permitted.
                if self._journal:self._journal.close()
                return
            if self._journal:
                try:
                    self._log(dict(kind='terminal', error=self.error,
                                   root_exit_code=self.owner.poll()))
                except BaseException as error:
                    if self.error is None:
                        self.error = dict(type=type(error).__name__, message=str(error))
                finally:
                    self._journal.close()
            # This scan includes the now CLOSED complete journal and all IPC.
            if self._cancel.is_set():return
            try:
                with self._scan_guard():
                    final = scan_owned_storage(self.root, self.export, self.limits)
                self.samples.append(final)
            except (OSError, ValueError) as error:
                final = getattr(error, 'sample', dict(complete=False, error=str(error)))
                if self.error is None:
                    self.error = dict(type=type(error).__name__, message=str(error))
            if self._cancel.is_set():return
            if self.sibling_sampler is not None:
                try:
                    final_sampler=self.sibling_final_sampler or self.sibling_sampler
                    host=final_sampler();self.sibling_samples.append(host)
                    require(host.get('complete')is True and host.get('within_envelope')is True,
                            'final PCB host sibling envelope refused')
                except (OSError,ValueError)as error:
                    if self.error is None:self.error=dict(type=type(error).__name__,message=str(error))
            if self._cancel.is_set():return
            tree = self.owner.tree_status()
            if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4):
                try:
                    expected={'descriptor.json','descriptor.json.ready','samples.jsonl'}
                    for nonce in self.challenges:
                        for role in ('request','response'):
                            expected|={role+'-'+nonce+'.json',role+'-'+nonce+'.json.ready'}
                    require({p.name for p in self.control.iterdir()}==expected,
                            'version2 uncommitted/extra control member remains at terminal')
                    for name in expected:
                        if name.endswith('.json'):_read_committed(self.control/name,65536 if name!='descriptor.json'else 2<<20)
                except (OSError,ValueError)as error:
                    if self.error is None:self.error=dict(type=type(error).__name__,message=str(error))
            record = dict(schema=self.protocol, session=self.session, case_root=str(self.root),
                export_root=str(self.export), binding=self.binding, limits=asdict(self.limits),
                controller=self.controller, original_job_root=self.job_root,
                samples=len(self.samples), challenge_count=len(self.challenges),
                phases=self.phases, worker_identity=self.worker_identity,
                all_samples_complete=all(s.get('complete') is True for s in self.samples),
                sample_journal=str(self.control/'samples.jsonl'), final_sample=final,
                error=self.error, original_job_terminated=self.terminated_original_job,
                original_root_exit_code=self.owner.poll(), terminal_tree=tree,
                accepted=not self._cancel.is_set() and self.error is None and self.owner.poll() == 0
                    and tree['active_processes'] == 0 and final.get('complete') is True
                    and self.phases==list(self.expected_phases)
                    and all(s.get('complete') is True for s in self.samples),
                filesystem_hard_quota=False, overshoot_bound_bytes=None,
                monitor_semantics='poll interval plus scan/scheduling/cancellation latency; unbounded writer-rate overshoot')
            if self.complete_scan_policy is not None:
                record.update(complete_scan_policy=complete_scan_policy_record(self.complete_scan_policy),
                    raw_scan_attempts=len(self.scan_attempts),journalled_raw_scan_attempts=self.journalled_scan_attempts,
                    all_raw_attempts_complete=all(v['sample'].get('complete')is True for v in self.scan_attempts),
                    sample_semantics='admitted fresh-complete polling samples plus one strict raw final sample')
                record['accepted']=record['accepted'] and self.journalled_scan_attempts==len(self.scan_attempts)
            if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4):record['role_witnesses']=self.role_witnesses
            if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4):record['publication_format']=PUBLICATION_V2
            if self.phase_profile is not None:record['phase_profile']=self.phase_profile
            if self.sibling_sampler is not None:
                record['host_sibling_samples']=len(self.sibling_samples)
                record['host_sibling_final']=self.sibling_samples[-1]if self.sibling_samples else None
            with self._publication_lock:
                require(not self._cancel.is_set(),'cancelled guardian cannot publish terminal success')
                _write_new(self.receipt_path, record, 65536)
            self._terminal_record = record

    def _begin(self):
        with self._publication_lock:
            require(not self._cancel.is_set(),'cancelled guardian cannot begin')
            require(self._thread is None and self.owner.poll() is None, 'watcher already started/owner exited')
            self._journal = (self.control/'samples.jsonl').open('xb')
            descriptor = dict(schema=self.protocol, session=self.session, case_root=str(self.root),
                export_root=str(self.export), binding=self.binding, limits=asdict(self.limits),
                controller=self.controller, original_job_root=self.job_root)
            if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4):descriptor['publication_format']=PUBLICATION_V2
            if self.phase_profile is not None:descriptor['phase_profile']=self.phase_profile
            if self.complete_scan_policy is not None:descriptor['complete_scan_policy']=complete_scan_policy_record(self.complete_scan_policy)
            (_write_committed if self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4) else _write_new)(self.descriptor, descriptor)

    def start(self):
        self._begin()
        self._thread = threading.Thread(target=self._monitor, name='owned-storage-'+self.session, daemon=True)
        self._thread.start()
        return self

    def monitor_inline(self):
        """Explicit /2 upgrade on the ALREADY live original C guardian thread."""
        require(self.protocol in (SCHEMA_V2,SCHEMA_V3,SCHEMA_V4),'inline monitoring is version2-only')
        self._begin()
        self._thread=threading.current_thread()
        self._monitor()
        return self

    def cancel_observation(self):
        with self._publication_lock:self._cancel.set()

    def finish(self, timeout_seconds=10):
        require(not self._cancel.is_set(),'cancelled guardian has no terminal admission')
        require(self._thread is not None, 'watcher not started')
        self._thread.join(timeout_seconds)
        require(not self._thread.is_alive(), 'watcher is still live; no terminal admission')
        require(self.receipt_path.is_file(), 'watcher terminal proof missing')
        result=_read(self.receipt_path, 65536)
        require(result==self._terminal_record, 'terminal file differs from original live guardian record')
        require(self.owner.tree_status()==result['terminal_tree'], 'original retained Job terminal evidence changed')
        journal=self.control/'samples.jsonl'
        canonical_path(journal)
        require(journal.stat().st_size<=self.journal_cap_bytes, 'full sample journal unavailable/oversize')
        rows=[json.loads(line)for line in journal.read_text(encoding='utf-8').splitlines()]
        if result['accepted']:
            require([r['sample']for r in rows if r.get('kind')=='sample']==self.samples[:-1]
                    and rows[-1].get('kind')=='terminal', 'full actual sample history differs')
            if self.complete_scan_policy is not None:
                require([r['attempt']for r in rows if r.get('kind')=='scan_attempt']==self.scan_attempts,'full actual raw scan-attempt history differs')
            if self.sibling_sampler is not None:
                require([r['sample']for r in rows if r.get('kind')=='host_sample']==self.sibling_samples[:-1],
                        'full actual sibling sample history differs')
        return result


def run_guarded(command, *, case_root, export_root, binding, limits, receipt_path,
                timeout_seconds, env=None, max_memory_bytes=None, complete_scan_policy=None):
    """Reusable actual outer launch/wait; caller supplies exact frozen command.

    No solver executable is selected here. A real HFSS controller must explicitly
    use this wrapper; source tests do not integrate any campaign automatically.
    """
    require(type(timeout_seconds) in (int, float) and math.isfinite(timeout_seconds)
            and timeout_seconds > 0, 'finite whole-owner timeout required')
    root, export = _roots(case_root, export_root)
    _binding(binding)
    control = root/('.owned-storage-'+uuid.uuid4().hex)
    control.mkdir()
    environment = os.environ.copy() if env is None else dict(env)
    require(ENVIRONMENT not in environment, 'caller cannot override watcher descriptor')
    environment[ENVIRONMENT] = str(control/'descriptor.json')
    with (control/'stdout.log').open('wb') as out, (control/'stderr.log').open('wb') as err:
        owner = WindowsOwnedProcess(command, env=environment, stdout=out, stderr=err,
                                    max_memory_bytes=max_memory_bytes)
        watcher = None
        try:
            watcher = OwnedStorageWatchdog(owner, case_root=root, export_root=export,
                binding=binding, limits=limits, control_root=control, receipt_path=receipt_path,complete_scan_policy=complete_scan_policy).start()
            deadline=time.monotonic()+timeout_seconds
            while owner.poll() is None:
                if time.monotonic()>=deadline:
                    watcher.error=dict(type='TimeoutError',message='whole owned storage command deadline')
                    owner.terminate()
                    break
                # Do not monopolize OwnedProcess.wait's retained-handle lock;
                # the independent guardian must poll/query/terminate this Job.
                time.sleep(.01)
            owner.wait(timeout=10)
            return watcher.finish(15)
        finally:
            if owner.poll() is None or owner.tree_status()['active_processes']:
                owner.terminate()
                owner.wait(timeout=10)
            if watcher and watcher._thread.is_alive():
                watcher._thread.join(15)
            owner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, help='explicit operator-owned JSON command, roots, binding and limits')
    args = parser.parse_args()
    request = _read(Path(args.request))
    require(set(request) == {'command','case_root','export_root','binding','limits','receipt_path',
                            'timeout_seconds','max_memory_bytes'}, 'closed outer request required')
    request['limits'] = StorageLimits(**request['limits'])
    result = run_guarded(**request)
    raise SystemExit(0 if result['accepted'] else 1)


if __name__ == '__main__':
    main()
