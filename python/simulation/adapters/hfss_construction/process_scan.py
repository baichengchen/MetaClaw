"""Bulk process-name enumeration for native Desktop ownership checks; never launches.

psutil.process_iter(["name"]) resolves per-process details and took 31-50 s per
launch on the 2026-12-02 workstation (about 500 processes). One Toolhelp32
snapshot returns the same names in well under a second. psutil remains the
fallback off Windows or when the snapshot fails, and callers query psutil only
for the matching PIDs.
"""
from __future__ import annotations

import os

NATIVE_DESKTOP_NAME = "ansysedt.exe"
_ERROR_NO_MORE_FILES = 18


def _toolhelp_snapshot():
    """Return [(pid, exe_name)] from one CreateToolhelp32Snapshot pass (Windows)."""
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    for name in ("Process32FirstW", "Process32NextW"):
        function = getattr(kernel32, name)
        function.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
        function.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot failed")
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        rows = []
        found = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while found:
            rows.append((int(entry.th32ProcessID), entry.szExeFile))
            found = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        error = ctypes.get_last_error()
        if error != _ERROR_NO_MORE_FILES or not rows:
            raise OSError(error, "Process32 enumeration ended early")
        return rows
    finally:
        kernel32.CloseHandle(snapshot)


def _psutil_rows(psutil_module=None):
    if psutil_module is None:
        import psutil as psutil_module
    return [(process.pid, process.info["name"]) for process in psutil_module.process_iter(["name"])]


def process_names(*, enumerator=None, psutil_module=None):
    """Every (pid, name) pair: Toolhelp32 on Windows, psutil otherwise or on failure."""
    if enumerator is not None:
        return list(enumerator())
    if os.name == "nt":
        try:
            return _toolhelp_snapshot()
        except (OSError, AttributeError, ValueError):
            pass
    return _psutil_rows(psutil_module)


def pids_named(name, *, enumerator=None, psutil_module=None):
    """Sorted PIDs whose executable name equals ``name`` (case-insensitive)."""
    target = name.casefold()
    return sorted({pid for pid, found in process_names(enumerator=enumerator, psutil_module=psutil_module)
                   if (found or "").casefold() == target})


def native_desktop_pids(*, enumerator=None, psutil_module=None):
    """Sorted PIDs of every running ansysedt.exe."""
    return pids_named(NATIVE_DESKTOP_NAME, enumerator=enumerator, psutil_module=psutil_module)
