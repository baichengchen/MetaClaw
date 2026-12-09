"""Windows read leases that deny writes/deletes for complete solver inputs.

No digests, copying, dispatch or mutation. The caller holds the context until
its owned worker and cleanup complete. A worker should open the same receipt
independently so its lease lasts until its own kernel process closes.
"""
from pathlib import Path
import ctypes
from ctypes import wintypes
import os


class _Info(ctypes.Structure):
    _fields_=[('attributes',wintypes.DWORD),('created',wintypes.FILETIME),
        ('accessed',wintypes.FILETIME),('written',wintypes.FILETIME),
        ('volume',wintypes.DWORD),('size_high',wintypes.DWORD),('size_low',wintypes.DWORD),
        ('links',wintypes.DWORD),('index_high',wintypes.DWORD),('index_low',wintypes.DWORD)]


class _Windows:
    def __init__(self):
        if os.name!='nt':raise RuntimeError('Windows immutable file lease required')
        self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.api.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,
            wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        self.api.CreateFileW.restype=wintypes.HANDLE
        self.api.GetFileInformationByHandle.argtypes=[wintypes.HANDLE,ctypes.POINTER(_Info)]
        self.api.GetFileInformationByHandle.restype=wintypes.BOOL
        self.api.CloseHandle.argtypes=[wintypes.HANDLE];self.api.CloseHandle.restype=wintypes.BOOL
    def open(self,path):
        # GENERIC_READ; FILE_SHARE_READ only; OPEN_EXISTING. No inheritable
        # handle and no FILE_SHARE_WRITE/DELETE permission.
        handle=self.api.CreateFileW(str(path),0x80000000,1,None,3,0x80,None)
        if handle in (None,ctypes.c_void_p(-1).value):raise ctypes.WinError(ctypes.get_last_error())
        return handle
    def info(self,handle):
        value=_Info()
        if not self.api.GetFileInformationByHandle(handle,ctypes.byref(value)):raise ctypes.WinError(ctypes.get_last_error())
        if value.attributes&(0x10|0x400):raise ValueError('Original regular non-reparse input required')
        return dict(volume_serial=int(value.volume),file_index=(int(value.index_high)<<32)|value.index_low,
            bytes=(int(value.size_high)<<32)|value.size_low,
            write_time_100ns=(int(value.written.dwHighDateTime)<<32)|value.written.dwLowDateTime)
    def close(self,handle):
        if not self.api.CloseHandle(handle):raise ctypes.WinError(ctypes.get_last_error())


class ReadOnlyInputs:
    """Acquire every input or close all acquired handles and refuse."""
    def __init__(self,paths,*,maximum_bytes,checkpoint,expected=None,maximum_files=4096,_api=None):
        if (not callable(checkpoint) or type(maximum_bytes) is not int or maximum_bytes<=0
                or type(maximum_files) is not int or not 1<=maximum_files<=4096):
            raise ValueError('Finite original input extent and checkpoint required')
        self.paths=[Path(p) for p in paths];self.maximum=maximum_bytes;self.check=checkpoint
        if not 1<=len(self.paths)<=maximum_files or len(set(map(str,self.paths)))!=len(self.paths):
            raise ValueError('Distinct bounded complete original input paths required')
        self.expected=expected;self.api=_api;self.handles=[];self.rows=[]
    def __enter__(self):
        self.api=self.api or _Windows();total=0
        try:
            for path in self.paths:
                self.check()
                if not path.is_absolute() or path.is_symlink():raise ValueError('Absolute original regular input required')
                path=path.resolve(strict=True);handle=self.api.open(path);self.handles.append((path,handle))
                record=self.api.info(handle);total+=record['bytes']
                if record['bytes']<=0 or total>self.maximum:raise MemoryError('Complete original input extent exceeds lease allocation')
                self.rows.append(dict(path=str(path),**record))
            if self.expected is not None and self.rows!=self.expected:raise ValueError('Original input file identity, extent or write time changed')
            return self
        except BaseException:
            self.close();raise
    def verify(self):
        for (path,handle),expected in zip(self.handles,self.rows):
            self.check()
            if dict(path=str(path),**self.api.info(handle))!=expected:raise ValueError('Held original input identity changed')
            # Also require the current path still identifies the held file.
            second=self.api.open(path)
            try:
                if dict(path=str(path),**self.api.info(second))!=expected:raise ValueError('Original input path no longer identifies the held file')
            finally:self.api.close(second)
        return dict(files=self.rows,total_bytes=sum(r['bytes'] for r in self.rows),
            share_read_only=True,write_and_delete_denied=True,physical_qualification=False)
    def close(self):
        errors=[]
        while self.handles:
            _,handle=self.handles.pop()
            try:self.api.close(handle)
            except BaseException as exc:errors.append(exc)
        if errors:raise RuntimeError('One or more original input handles failed to close') from errors[0]
    def __exit__(self,*exc):self.close()
