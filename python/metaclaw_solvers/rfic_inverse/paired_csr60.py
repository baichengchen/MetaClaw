"""Explicit compiled complete-expansion CSR candidate, never auto-selected.

The original Python paired_product remains independent evidence authority.
The caller supplies the separately built library and finite resource budget.
"""
from __future__ import annotations
import ctypes as ct
from pathlib import Path
import time
import numpy as np
from .maxwell_solve import _csr
from .charge_correction60 import _pair


class CompiledPairedCSR:
    def __init__(self, library_path):
        path = Path(library_path)
        if not path.is_file():
            raise ValueError('An explicitly built paired-CSR library is required')
        self.library = ct.CDLL(str(path.resolve()))
        ip, dp = ct.POINTER(ct.c_int64), ct.POINTER(ct.c_double)
        self.callback_type = ct.CFUNCTYPE(ct.c_int)
        self.library.mc_paired_abi.argtypes = [ip]
        self.library.mc_paired_error.restype = ct.c_char_p
        self.library.mc_paired_csr.argtypes = [ct.c_int64]*4+[ip, ip]+[dp]*5+[ct.c_int64, self.callback_type]
        self.library.mc_paired_csr.restype = ct.c_int
        abi = np.zeros(5, np.int64)
        self.library.mc_paired_abi(abi.ctypes.data_as(ip))
        if not np.array_equal(abi, [1, 8, 8, 53, 2]):
            raise ValueError('Compiled paired-CSR ABI differs')
        self.last_receipt = None

    def difference(self, matrix, high, low, source, *, memory_budget_bytes,
                   chunk_rows=2048, checkpoint=None):
        """Explicit original ordered-twofold b-A(high+low), with no summation change.

        Older captured libraries keep working for product(); this method refuses
        them unless the separately built difference export actually exists.
        """
        function = getattr(self.library, 'mc_compensated_difference', None)
        if function is None:
            raise ValueError('Explicitly built original-difference export required')
        a = _csr(matrix, name='Compiled original difference operator')
        high, low = _pair(high, low, a.shape[1])
        if (not isinstance(source, np.ndarray) or source.dtype != np.complex128
                or source.shape != (a.shape[0], high.shape[1])
                or not a.shape[0] or type(chunk_rows) is not int or not 1 <= chunk_rows <= 65536
                or type(memory_budget_bytes) is not int):
            raise ValueError('Complete original difference source/chunk/byte policy required')
        estimate = (2*(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)
                    + 2*(high.nbytes+low.nbytes) + 4*source.nbytes + 2**20)
        if estimate > memory_budget_bytes:
            raise MemoryError('Compiled difference exceeds prospective memory budget')
        if not np.isfinite(source).all():
            raise ValueError('Finite original difference source required')
        arrays = [np.ascontiguousarray(a.indptr, dtype=np.int64),
                  np.ascontiguousarray(a.indices, dtype=np.int64),
                  np.ascontiguousarray(a.data, dtype=np.complex128),
                  np.ascontiguousarray(high), np.ascontiguousarray(low), np.ascontiguousarray(source)]
        out = np.empty_like(source)
        caught = []
        def poll():
            try:
                if checkpoint: checkpoint()
                return 0
            except BaseException as exc:
                caught.append(exc)
                return 1
        callback = self.callback_type(poll)
        ip, dp = ct.POINTER(ct.c_int64), ct.POINTER(ct.c_double)
        function.argtypes = [ct.c_int64]*4+[ip, ip]+[dp]*5+[ct.c_int64, self.callback_type]
        function.restype = ct.c_int
        begin = time.monotonic()
        status = function(*a.shape, a.nnz, high.shape[1],
            arrays[0].ctypes.data_as(ip), arrays[1].ctypes.data_as(ip),
            *[x.ctypes.data_as(dp) for x in [*arrays[2:], out]], chunk_rows, callback)
        if caught: raise caught[0]
        if status:
            raise ValueError(self.library.mc_paired_error().decode() or 'Original difference interrupted')
        if not np.isfinite(out).all():
            raise ValueError('Compiled original difference returned nonfinite values')
        # Match the Python checker's final real + 1j*imag expression, including
        # its signed-zero convention; retain the unrounded pair in the caller.
        result = out.real + 1j*out.imag
        self.last_receipt = dict(rows=a.shape[0], columns=a.shape[1], nnz=a.nnz,
            sources=high.shape[1], seconds=time.monotonic()-begin,
            estimated_workspace_bytes=estimate, arithmetic='original_ordered_twofold_difference',
            original_Python_parity_verified=False, physical_qualification=False)
        return result

    def product(self, matrix, high, low, *, memory_budget_bytes, chunk_rows=2048, checkpoint=None):
        a = _csr(matrix, name='Compiled paired original operator')
        high, low = _pair(high, low, a.shape[1])
        if (not a.shape[0] or type(chunk_rows) is not int or not 1 <= chunk_rows <= 65536
                or type(memory_budget_bytes) is not int):
            raise ValueError('Finite nonempty CSR/chunk/memory policy required')
        maximum = int(np.diff(a.indptr).max(initial=0))
        estimate = (2*(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)+2*(high.nbytes+low.nbytes)
                    +32*a.shape[0]*high.shape[1]+512*maximum+1024**2)
        if estimate > memory_budget_bytes:
            raise MemoryError('Compiled paired product exceeds prospective memory budget')
        arrays = [np.ascontiguousarray(a.indptr, dtype=np.int64),
                  np.ascontiguousarray(a.indices, dtype=np.int64),
                  np.ascontiguousarray(a.data, dtype=np.complex128),
                  np.ascontiguousarray(high), np.ascontiguousarray(low)]
        oh = np.empty((a.shape[0], high.shape[1]), complex); ol = np.empty_like(oh)
        caught = []
        def poll():
            try:
                if checkpoint: checkpoint()
                return 0
            except BaseException as exc:
                caught.append(exc)
                return 1
        callback = self.callback_type(poll)
        ip, dp = ct.POINTER(ct.c_int64), ct.POINTER(ct.c_double)
        begin = time.monotonic()
        status = self.library.mc_paired_csr(*a.shape, a.nnz, high.shape[1],
            arrays[0].ctypes.data_as(ip), arrays[1].ctypes.data_as(ip),
            *[x.ctypes.data_as(dp) for x in [*arrays[2:], oh, ol]], chunk_rows, callback)
        if caught: raise caught[0]
        if status:
            raise ValueError(self.library.mc_paired_error().decode() or 'Compiled paired product interrupted')
        if not np.isfinite(oh).all() or not np.isfinite(ol).all():
            raise ValueError('Compiled paired product returned nonfinite values')
        self.last_receipt = dict(rows=a.shape[0], columns=a.shape[1], nnz=a.nnz,
            sources=high.shape[1], seconds=time.monotonic()-begin,
            estimated_workspace_bytes=estimate, arithmetic='full_row_expansion_twice',
            original_Python_parity_verified=False, physical_qualification=False)
        return oh, ol
