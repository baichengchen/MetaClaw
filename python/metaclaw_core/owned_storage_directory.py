"""Explicit Windows directory-reconciled storage observation.

This private-build opt-in leaves owned_storage's defaults and wire protocols
unchanged. Three GLOBAL enumeration generations share one two-second window.
A raced directory is enumerated and stated in full again; its partial counters
are never admitted. Observations remain non-atomic polling, not a hard quota.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import copy
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import time

from . import owned_storage as storage

SCHEMA = 'metaclaw.owned-storage-directory-reconciliation/1'


class _FileIdInfo(ctypes.Structure):
    _fields_ = [('volume', ctypes.c_ulonglong), ('file_id', ctypes.c_ubyte * 16)]


class _FileInfo(ctypes.Structure):
    _fields_ = [('attributes', wintypes.DWORD), ('created', wintypes.FILETIME),
               ('accessed', wintypes.FILETIME), ('written', wintypes.FILETIME),
               ('volume', wintypes.DWORD), ('size_high', wintypes.DWORD),
               ('size_low', wintypes.DWORD), ('links', wintypes.DWORD),
               ('index_high', wintypes.DWORD), ('index_low', wintypes.DWORD)]


def _api():
    if os.name != 'nt':
        raise OSError('Directory-reconciled storage requires Windows file identities')
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'CreateFileW': ([wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                         ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                         wintypes.HANDLE], wintypes.HANDLE),
        'GetFileInformationByHandleEx': ([wintypes.HANDLE, ctypes.c_int,
                                          ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        'GetFileInformationByHandle': ([wintypes.HANDLE, ctypes.POINTER(_FileInfo)], wintypes.BOOL),
        'GetFileType': ([wintypes.HANDLE], wintypes.DWORD),
        'GetVolumeInformationByHandleW': ([wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                                           ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD],
                                          wintypes.BOOL),
        'CloseHandle': ([wintypes.HANDLE], wintypes.BOOL),
    }
    for name, (args, result) in signatures.items():
        method = getattr(api, name)
        method.argtypes, method.restype = args, result
    _bind_nt_queries(api)
    return api


def _metadata(path, api):
    # Zero desired access queries metadata even while another owner writes.
    # OPEN_REPARSE_POINT prevents following a newly introduced junction/link.
    handle = api.CreateFileW(str(path), 0, 7, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return _handle_metadata(path, handle, api)
    finally:
        # Pinning files until scan end interferes with repeated replacement on
        # Windows. This is a metadata observation, not a retained-file lease.
        if not api.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def _handle_metadata(path, handle, api):
    identity, info = _FileIdInfo(), _FileInfo()
    if not api.GetFileInformationByHandleEx(handle, 18, ctypes.byref(identity), ctypes.sizeof(identity)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not api.GetFileInformationByHandle(handle, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    storage.require(api.GetFileType(handle) == 1, 'non-disk/special member refused')
    storage.require(not info.attributes & 0x400, 'member reparse refused: '+str(path))
    file_id = int.from_bytes(bytes(identity.file_id), 'little')
    storage.require(identity.volume != 0 and file_id != 0, 'Windows file identity unavailable')
    created = (int(info.created.dwHighDateTime) << 32) | int(info.created.dwLowDateTime)
    storage.require(created > 0, 'Windows creation identity unavailable')
    return {'identity': (int(identity.volume), file_id, created),
            'directory': bool(info.attributes & 0x10),
            'links': int(info.links),
            'bytes': (int(info.size_high) << 32) | int(info.size_low)}


class _UnicodeString(ctypes.Structure):
    _fields_ = [('length', wintypes.USHORT), ('capacity', wintypes.USHORT), ('data', wintypes.LPWSTR)]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [('length', wintypes.ULONG), ('directory', wintypes.HANDLE),
                ('name', ctypes.POINTER(_UnicodeString)), ('attributes', wintypes.ULONG),
                ('descriptor', ctypes.c_void_p), ('quality', ctypes.c_void_p)]


class _IoStatus(ctypes.Structure):
    _fields_ = [('status', ctypes.c_void_p), ('information', ctypes.c_size_t)]


class _DirectoryEntry(ctypes.Structure):
    # FILE_ID_EXTD_DIR_INFORMATION, followed by exactly file_name_length bytes of UTF-16.
    _fields_ = [('next_offset', wintypes.ULONG), ('index', wintypes.ULONG),
                ('created', ctypes.c_longlong), ('accessed', ctypes.c_longlong),
                ('written', ctypes.c_longlong), ('changed', ctypes.c_longlong),
                ('size', ctypes.c_longlong), ('allocation', ctypes.c_longlong),
                ('attributes', wintypes.ULONG), ('file_name_length', wintypes.ULONG),
                ('ea_size', wintypes.ULONG), ('reparse_tag', wintypes.ULONG),
                ('file_id', ctypes.c_ubyte * 16)]


class _FileStat(ctypes.Structure):
    # FILE_STAT_INFORMATION, read by name relative to the same pinned parent directory.
    _fields_ = [('id_64', ctypes.c_ulonglong), ('created', ctypes.c_longlong),
                ('accessed', ctypes.c_longlong), ('written', ctypes.c_longlong),
                ('changed', ctypes.c_longlong), ('allocation', ctypes.c_longlong),
                ('size', ctypes.c_longlong), ('attributes', wintypes.ULONG),
                ('reparse_tag', wintypes.ULONG), ('links', wintypes.ULONG), ('access', wintypes.ULONG)]


class _FileStatBasic(ctypes.Structure):
    # Windows 11 24H2 FileStatBasicInformation also returns the complete volume/file ID.
    _fields_ = _FileStat._fields_[:-1] + [
        ('device_type', wintypes.ULONG), ('device_characteristics', wintypes.ULONG),
        ('reserved', wintypes.ULONG), ('volume', ctypes.c_ulonglong), ('file_id', ctypes.c_ubyte * 16)]


def _bind_nt_queries(api):
    native = ctypes.WinDLL('ntdll', use_last_error=True)
    routines = {
        'NtQueryInformationByName': ([ctypes.POINTER(_ObjectAttributes), ctypes.POINTER(_IoStatus),
                                      ctypes.c_void_p, wintypes.ULONG, ctypes.c_int], wintypes.LONG),
        'RtlNtStatusToDosError': ([wintypes.LONG], wintypes.ULONG),
    }
    for name, (arguments, result) in routines.items():
        function = getattr(native, name, None)
        if function is not None:
            function.argtypes, function.restype = arguments, result
        setattr(api, name, function)


@contextmanager
def _open_directory(path, expected_id, api):
    # FILE_LIST_DIRECTORY; share read, write and delete. Never open an enumerated leaf.
    handle = api.CreateFileW(str(path), 1, 7, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        parent = _handle_metadata(path, handle, api)
        storage.require(parent['directory'] and parent['identity'] == expected_id, 'parent directory identity changed')
        yield handle
    finally:
        if not api.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def _names(path, api, directory, bound, check_clock):
    # FileIdExtdDirectoryInfo. The parent yields full IDs without opening its children.
    entries = {}
    buffer = ctypes.create_string_buffer(64 * 1024)
    header_size = ctypes.sizeof(_DirectoryEntry)
    query = 20  # FileIdExtdDirectoryRestartInfo
    while True:
        check_clock()
        if not api.GetFileInformationByHandleEx(directory, query, buffer, len(buffer)):
            error = ctypes.get_last_error()
            if error == 18:  # ERROR_NO_MORE_FILES
                return entries
            if query == 20 and error in (1, 50):  # INVALID_FUNCTION or NOT_SUPPORTED
                # A filesystem may expose per-handle FileIdInfo but not the extended
                # directory class. Preserve its original per-member native identity.
                with os.scandir(path) as legacy:
                    for entry in legacy:
                        check_clock()
                        storage.require(entry.name not in entries, 'duplicate namespace name')
                        storage.require(len(entries) < bound, 'directory entry bound')
                        entries[entry.name] = None
                return entries
            raise ctypes.WinError(error)
        query = 19  # FileIdExtdDirectoryInfo continues this enumeration.
        offset = 0
        while True:
            storage.require(offset + header_size <= len(buffer), 'invalid directory entry header')
            header = _DirectoryEntry.from_buffer(buffer, offset)
            start = offset + header_size
            end = start + header.file_name_length
            limit = offset + header.next_offset if header.next_offset else len(buffer)
            storage.require(header.file_name_length and header.file_name_length % 2 == 0
                            and end <= limit <= len(buffer), 'invalid directory entry length')
            name = ctypes.wstring_at(ctypes.addressof(buffer) + start, header.file_name_length // 2)
            if name not in ('.', '..'):
                storage.require(name not in entries, 'duplicate namespace name')
                storage.require(len(entries) < bound, 'directory entry bound')
                entries[name] = (int.from_bytes(bytes(header.file_id), 'little'), header.created)
            if not header.next_offset:
                break
            offset = limit


class _DirectoryObservation:
    def __init__(self, path, volume, api, handle, bound, check_clock):
        self.path, self.volume, self.api, self.handle = path, volume, api, handle
        self.bound, self.check_clock = bound, check_clock
        fs_name = ctypes.create_unicode_buffer(64)
        self.ntfs_ids = bool(api.GetVolumeInformationByHandleW(
            handle, None, 0, None, None, None, fs_name, len(fs_name))) and fs_name.value.upper() == 'NTFS'
        self.name = _UnicodeString()
        self.attributes = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), handle,
                                            ctypes.pointer(self.name), 0x1000, None, None)
        self.status = _IoStatus()
        self.stat, self.wide_stat = _FileStat(), _FileStatBasic()
        self.attributes_ref, self.status_ref = ctypes.byref(self.attributes), ctypes.byref(self.status)
        self.stat_ref, self.wide_ref = ctypes.byref(self.stat), ctypes.byref(self.wide_stat)

    def names(self):
        return _names(self.path, self.api, self.handle, self.bound, self.check_clock)

    def member(self, name, listed):
        # NtQueryInformationByName obtains the fresh link count and length without a
        # handle on the replacement destination. Bind that stat to a native 128-bit ID.
        if listed is None or self.api.NtQueryInformationByName is None:
            return _metadata(self.path/name, self.api)
        identity, created = listed
        storage.require(identity and created > 0, 'Windows file/creation identity unavailable')
        name_bytes = len(name) * 2 if name.isascii() else len(name.encode('utf-16-le', errors='surrogatepass'))
        self.name.length, self.name.capacity, self.name.data = name_bytes, name_bytes + 2, name
        # NTFS file references occupy 64 bits. On other or unidentified filesystems
        # even an initially small-looking ID must use the full-width by-name result.
        wide = not self.ntfs_ids or identity.bit_length() > 64
        info, reference = (self.wide_stat, self.wide_ref) if wide else (self.stat, self.stat_ref)
        self.status.information = 0
        result = self.api.NtQueryInformationByName(self.attributes_ref, self.status_ref, reference,
                                                    ctypes.sizeof(info), 77 if wide else 68)
        if result != 0:
            if result & 0xffffffff in (0xc0000002, 0xc0000003):  # NOT_IMPLEMENTED, INVALID_INFO_CLASS
                # Older systems retain their complete native handle read. Never
                # manufacture a 128-bit identity from the addressable 64-bit field.
                return _metadata(self.path/name, self.api)
            if result & 0xffffffff == 0xc000050b:  # STATUS_REPARSE_POINT_ENCOUNTERED
                raise ValueError('member reparse refused: '+str(self.path/name))
            raise ctypes.WinError(self.api.RtlNtStatusToDosError(result))
        storage.require(self.status.information >= ctypes.sizeof(info), 'Windows file stat unavailable')
        if info.attributes & 0x400 or info.reparse_tag:
            raise ValueError('member reparse refused: '+str(self.path/name))
        storage.require(info.size >= 0 and info.created > 0, 'invalid Windows size/creation time')
        if wide:
            identity = int.from_bytes(bytes(info.file_id), 'little')
            storage.require(identity and info.volume == self.volume, 'Windows volume/file identity unavailable')
        elif (info.id_64, info.created) != listed:
            # A name is allowed to be replaced before its stat. Obtain a current
            # full ID for that stat; another change during readback must reconcile.
            current = self.names().get(name)
            if current != (info.id_64, info.created):
                raise _NamespaceChanged('Windows member changed during identity readback')
            identity = current[0]
        return {'identity': (self.volume, identity, info.created), 'directory': bool(info.attributes & 0x10),
                'links': info.links, 'bytes': info.size}

    def holders(self, identity):
        # Every name a fresh native listing of this pinned parent binds to the file ID.
        return sorted(name for name, listed in self.names().items()
                      if listed is not None and listed[0] == identity[1])



class _NamespaceChanged(Exception):
    pass


def scan_owned_storage_directory_reconciled(case_root, export_root, limits, *,
                                            policy, record_attempt, active_check=None):
    """Return only a complete fresh bounded observation, never cached counters.

    Namespace changes share the GLOBAL three-generation budget. Stable directory
    inventories already completed within this same window remain observations;
    there is no cross-call cache. Every reconciled directory is enumerated/stat-ed
    from scratch, replacing its entire partial inventory. A file renamed within one
    directory between member reads is such a change only when a fresh native listing
    binds its ID to the new name alone. Every other duplicate identity, directory/root
    moves, links, unknown IO and unresolved races refuse.
    """
    storage.require(type(policy) is storage.NativeIOCompleteScanPolicy,
                    'exact explicit native-I/O policy required')
    storage.complete_scan_policy_record(policy)
    storage.require(callable(record_attempt) and (active_check is None or callable(active_check)),
                    'attempt recorder and optional active check required')
    started = time.monotonic()
    windows, completed = [], []
    generation = 1
    sample = dict(complete=False, files=0, bytes=0, export_bytes=0,
                  directories=0, entries=0, non_atomic_observation=True)

    def active():
        if active_check is not None:
            active_check()

    def elapsed():
        return time.monotonic()-started

    def attempts():
        return [dict(attempt=i, directory_windows=[j for j, row in enumerate(windows)
                                                   if row['global_generation'] == i])
                for i in range(1, generation+1)]

    def refuse(reason):
        result = copy.deepcopy(sample)
        result.update(complete=False, error=reason, attempts=attempts(),
                      directory_windows=copy.deepcopy(windows),
                      complete_directories=copy.deepcopy(completed),
                      observed_excess=dict(bytes=max(0,sample['bytes']-limits.case_bytes),
                                           files=max(0,sample['files']-limits.case_files),
                                           export_bytes=max(0,sample['export_bytes']-limits.export_bytes)),
                      global_generation=generation, max_attempts=3, max_seconds=2.0,
                      elapsed_seconds=elapsed(), diagnostic_counts_are_admission=False)
        raise storage.StorageViolation(reason, result)

    def check_clock():
        active()
        if elapsed() > 2.0:
            refuse('Fresh directory-reconciled scan deadline exceeded')

    def retain(row):
        windows.append(copy.deepcopy(row))
        try:
            check_clock()
            record_attempt(copy.deepcopy(row))
        except storage.StorageViolation:
            raise
        except Exception as error:
            refuse('Attempt recording refused: '+str(error))
        check_clock()

    try:
        check_clock()
        root, export = storage._roots(case_root, export_root)
        api = _api()
        root_info = _metadata(root, api)
        storage.require(root_info['directory'], 'case directory required')
        root_id = root_info['identity']
        pending = deque([(root, root_id, 0)])
        identities = set()
        seen_directories = set()
        while pending:
            directory, expected_id, depth = pending.popleft()
            check_clock()
            storage.require(depth <= 64, 'directory depth bound')
            storage.require(directory.is_relative_to(root), 'directory outside exact root')
            storage.canonical_path(directory, directory=True)
            within_export = directory.is_relative_to(export)
            contains_export = directory == export.parent
            now = _metadata(directory, api)
            storage.require(now['directory'] and now['identity'] == expected_id,
                            'directory identity/move refused')
            storage.require(expected_id not in seen_directories, 'duplicate/moved directory identity')
            while True:
                check_clock()
                local = dict(files=0, bytes=0, export_bytes=0, entries=0)
                children, local_ids, observed = [], set(), []
                row = dict(schema=SCHEMA, global_generation=generation,
                           directory=str(directory), directory_identity=list(expected_id),
                           started_ns=time.time_ns(), complete=False)
                try:
                    with _open_directory(directory, expected_id, api) as handle:
                        members = _DirectoryObservation(directory, expected_id[0], api, handle,
                                                        limits.case_files * 16, check_clock)
                        for name, listed in members.names().items():
                            check_clock()
                            storage.require(type(name) is str and name not in ('', '.', '..')
                                            and not any(c in name for c in '/\\:\x00'),
                                            'invalid namespace member')
                            # The validated single name is resolved relative to this pinned,
                            # root-contained directory by the native query below.
                            try:
                                info = members.member(name, listed)
                            except FileNotFoundError as error:
                                row['namespace_error'] = dict(type=type(error).__name__,
                                                              message=str(error), path=str(directory/name),
                                                              winerror=getattr(error, 'winerror', None))
                                raise _NamespaceChanged('listed member vanished') from error
                            identity = info['identity']
                            if identity in local_ids and identity not in identities:
                                # Names are read one after another. A single-link file renamed in
                                # this directory after its old name was read appears again under the
                                # new one: the same race as a vanished member. Only a fresh native
                                # listing binding the file ID to this name alone establishes that.
                                # It costs one global generation and discards the partial directory.
                                earlier = next(seen for seen in observed if seen['identity'] == list(identity))
                                holders = members.holders(identity)
                                row['identity_conflict'] = dict(earlier=earlier['name'], name=name,
                                                                links=info['links'], listed_names=holders)
                                if not info['directory'] and info['links'] == 1 and holders == [name]:
                                    raise _NamespaceChanged('listed member renamed within its directory')
                            storage.require(identity not in local_ids and identity not in identities,
                                            'duplicate/moved Windows file identity')
                            local_ids.add(identity)
                            observed.append(dict(name=name, identity=list(identity),
                                                 directory=info['directory'], bytes=info['bytes']))
                            local['entries'] += 1
                            if info['directory']:
                                children.append((directory/name, identity, depth+1))
                            else:
                                storage.require(info['links'] == 1, 'hardlinked member refused')
                                local['files'] += 1
                                local['bytes'] += info['bytes']
                                if within_export or (contains_export and directory/name == export):
                                    local['export_bytes'] += info['bytes']
                    # New members created after this listing belong to a later
                    # poll, as in the existing observational scanner. We do
                    # not require an atomic namespace or stable last-write time.
                    again = _metadata(directory, api)
                    storage.require(again['directory'] and again['identity'] == expected_id,
                                    'directory replacement/move refused')
                    row.update(complete=True, counters=local, finished_ns=time.time_ns())
                except _NamespaceChanged as error:
                    row.update(error=str(error), counters=local, observed_partial=observed,
                               finished_ns=time.time_ns())
                    retain(row)
                    # Even a local retry revalidates all ancestors and the exact directory.
                    storage.canonical_path(directory, directory=True)
                    check = _metadata(directory, api)
                    storage.require(check['directory'] and check['identity'] == expected_id,
                                    'raced directory replacement refused')
                    if generation >= 3:
                        refuse('Global three-generation reconciliation budget exhausted')
                    generation += 1
                    continue
                except (OSError, ValueError) as error:
                    row.update(error_type=type(error).__name__, error=str(error),
                               counters=local, observed_partial=observed,
                               finished_ns=time.time_ns(), fatal=True)
                    retain(row)
                    raise
                retain(row)
                # Only the entire fresh successful directory contributes quota values.
                for key in ('files', 'bytes', 'export_bytes', 'entries'):
                    sample[key] += local[key]
                sample['directories'] += len(children)
                storage.require(sample['files'] <= limits.case_files, 'case file budget exceeded')
                storage.require(sample['bytes'] <= limits.case_bytes, 'case byte budget exceeded')
                storage.require(sample['export_bytes'] <= limits.export_bytes, 'export byte budget exceeded')
                storage.require(sample['entries'] <= limits.case_files*16, 'whole entry bound')
                identities.update(local_ids)
                seen_directories.add(expected_id)
                completed.append(dict(directory=str(directory), identity=list(expected_id), counters=local))
                pending.extend(children)
                break
        storage.canonical_path(root, directory=True)
        final_root = _metadata(root, api)
        storage.require(final_root['identity'] == root_id, 'case root replacement refused')
        check_clock()
        sample.update(complete=True, case_root=str(root), export_root=str(export),
                      root_identity=list(root_id), elapsed_seconds=elapsed(),
                      observed_excess=dict(bytes=0, files=0, export_bytes=0))
        result = dict(schema=SCHEMA, profile='private-build-directory-reconcile-v1',
                      complete=True, sample=sample, attempts=attempts(), directory_windows=windows,
                      complete_directories=completed, global_generation=generation,
                      max_attempts=3, max_seconds=2.0, elapsed_seconds=elapsed(),
                      cached_counters_used=False, filesystem_hard_quota=False)
        check_clock()
        result['elapsed_seconds'] = sample['elapsed_seconds'] = elapsed()
        return result
    except storage.StorageViolation:
        raise
    except (OSError, ValueError) as error:
        refuse(type(error).__name__+': '+str(error))
