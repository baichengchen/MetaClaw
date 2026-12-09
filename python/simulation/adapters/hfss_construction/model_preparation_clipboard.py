"""Process-shared serialization for preparation-only native CAD Copy/Paste.

The caller owns every AEDT call and its preparation fence. This module only
holds a Windows named mutex around the caller's complete Copy-to-Paste pair.
It imports no Ansys package, changes no geometry, and grants no native access.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
from typing import Iterator


MUTEX_NAME = "Local\\MetaClaw.HFSS.NativeClipboard.v242"
MAX_TIMEOUT_SECONDS = 3600
WAIT_OBJECT_0 = 0
WAIT_ABANDONED = 0x80
WAIT_TIMEOUT = 0x102
WAIT_FAILED = 0xFFFFFFFF


class NativeClipboardError(RuntimeError):
    """The Copy/Paste transaction could not be safely acquired or released."""


class _WindowsMutexApi:
    def __init__(self):
        if os.name != "nt":
            raise NativeClipboardError("Native HFSS clipboard transactions require Windows")
        # Lazy loading keeps module import and fake tests free of native calls.
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        self.kernel.ReleaseMutex.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL

    def create(self):
        return self.kernel.CreateMutexW(None, False, MUTEX_NAME)

    def wait(self, handle, milliseconds):
        return self.kernel.WaitForSingleObject(handle, milliseconds)

    def release(self, handle):
        return self.kernel.ReleaseMutex(handle)

    def close(self, handle):
        return self.kernel.CloseHandle(handle)

    def last_error(self):
        return self.ctypes.get_last_error()


def _load_api():
    return _WindowsMutexApi()


def _api_error(api, operation):
    return NativeClipboardError(operation + " failed; Win32 error " + str(api.last_error()))


@contextmanager
def native_clipboard_transaction(timeout_seconds: float = 3600) -> Iterator[None]:
    """Serialize one complete caller-owned native Copy/Paste pair.

    Every participating process must use the same fixed name, including clone
    probes. An abandoned mutex grants ownership, which we release, but cannot
    establish the previous clipboard transaction's completion; refuse the body.
    Cleanup failures remain failures even when the caller body already failed.
    """
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError("Clipboard timeout must be a finite number in (0, 3600] seconds")
    milliseconds = math.ceil(timeout_seconds * 1000)
    api = _load_api()
    handle = api.create()
    if not handle:
        raise _api_error(api, "CreateMutexW")
    acquired = False
    failure = None
    cleanup = []
    try:
        outcome = api.wait(handle, milliseconds)
        if outcome == WAIT_OBJECT_0:
            acquired = True
        elif outcome == WAIT_ABANDONED:
            acquired = True
            raise NativeClipboardError("Native clipboard mutex was abandoned; previous transaction is incomplete; refusing Copy/Paste")
        elif outcome == WAIT_TIMEOUT:
            raise NativeClipboardError("Timed out waiting for the native clipboard transaction")
        elif outcome == WAIT_FAILED:
            raise _api_error(api, "WaitForSingleObject")
        else:
            raise NativeClipboardError("Unexpected native clipboard wait result: " + repr(outcome))
        yield
    except BaseException as error:
        failure = error
    finally:
        if acquired:
            try:
                if not api.release(handle):
                    cleanup.append(_api_error(api, "ReleaseMutex"))
            except BaseException as error:
                cleanup.append(error)
        try:
            if not api.close(handle):
                cleanup.append(_api_error(api, "CloseHandle"))
        except BaseException as error:
            cleanup.append(error)
    errors = ([failure] if failure is not None else []) + cleanup
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("Native clipboard transaction and cleanup failed", errors)
