"""Explicit bounded complete-row parallelism for a supplied paired-CSR library.

Each row retains the serial DLL's arithmetic order and every stored term. No
library is built or selected automatically, and this module performs no solve.
The byte estimate is prospective workspace admission, not an OS memory limit;
callers retain responsibility for process supervision and aggregate CPU limits.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time

import numpy as np

from .charge_correction60 import _pair
from .maxwell_solve import _csr
from .paired_csr60 import CompiledPairedCSR


class _OwnedTaskStopped(RuntimeError):
    """Internal cancellation of another row task in the same call."""


class ParallelPairedCSR(CompiledPairedCSR):
    """Opt-in 1..8 threads, with unchanged serial arithmetic within each row.

    An instance admits one call at a time. Input arrays and CSR storage must not
    be mutated by the caller until it returns. Checkpoints are serialized but
    may run on worker threads; they must not require the caller's thread.
    ``progress``, when supplied, receives start/completion dictionaries on the
    calling thread. A failure clears ``last_receipt`` and joins all owned tasks.
    """

    def __init__(self, library_path, *, workers=8, minimum_rows=4096, progress=None):
        if (type(workers) is not int or not 1 <= workers <= 8
                or type(minimum_rows) is not int or minimum_rows < 1
                or progress is not None and not callable(progress)):
            raise ValueError('Explicit 1..8 workers, positive row threshold and optional callback required')
        super().__init__(library_path)
        self.workers = workers
        self.minimum_rows = minimum_rows
        self.progress = progress
        self._call_lock = threading.Lock()
        # Each worker owns its ctypes function wrappers and Python receipt.
        # DLL accumulators are local; its error buffer is thread_local.
        self._backends = [CompiledPairedCSR(library_path) for _ in range(workers)]

    def product(self, matrix, high, low, *, memory_budget_bytes, chunk_rows=2048,
                checkpoint=None):
        return self._execute('product', matrix, high, low, None,
                             memory_budget_bytes, chunk_rows, checkpoint)

    def difference(self, matrix, high, low, source, *, memory_budget_bytes,
                   chunk_rows=2048, checkpoint=None):
        return self._execute('difference', matrix, high, low, source,
                             memory_budget_bytes, chunk_rows, checkpoint)

    def _execute(self, kind, matrix, high, low, source, budget, chunk_rows, checkpoint):
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('A paired-CSR instance admits only one active call')
        try:
            self.last_receipt = None
            if (type(budget) is not int or budget <= 0
                    or type(chunk_rows) is not int or not 1 <= chunk_rows <= 65536
                    or checkpoint is not None and not callable(checkpoint)):
                raise ValueError('Positive byte budget, bounded row chunk and optional checkpoint required')
            matrix = _csr(matrix, name='Complete original parallel row operator')
            high, low = _pair(high, low, matrix.shape[1])
            if not matrix.shape[0]:
                raise ValueError('Nonempty original row operator required')
            if kind == 'difference' and (
                    not isinstance(source, np.ndarray) or source.dtype != np.complex128
                    or source.shape != (matrix.shape[0], high.shape[1])
                    or not np.isfinite(source).all()):
                raise ValueError('Complete finite parallel difference source required')
            if self.workers == 1 or matrix.shape[0] < self.minimum_rows:
                kwargs = dict(memory_budget_bytes=budget, chunk_rows=chunk_rows, checkpoint=checkpoint)
                if kind == 'product':
                    return super().product(matrix, high, low, **kwargs)
                return super().difference(matrix, high, low, source, **kwargs)
            return self._parallel(kind, matrix, high, low, source, budget, chunk_rows, checkpoint)
        except BaseException:
            self.last_receipt = None
            raise
        finally:
            self._call_lock.release()

    def _parallel(self, kind, matrix, high, low, source, budget, chunk_rows, checkpoint):
        rows, columns = matrix.shape
        if matrix.nnz:
            targets = np.array([matrix.nnz * k // self.workers for k in range(1, self.workers)], np.int64)
            inside = np.searchsorted(matrix.indptr, targets, side='left')
        else:
            inside = np.array([rows * k // self.workers for k in range(1, self.workers)], np.int64)
        cuts = np.unique(np.clip(np.r_[0, inside, rows], 0, rows))
        ranges = [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        stored = sum(x.nbytes for x in (matrix.data, matrix.indices, matrix.indptr))
        pair_bytes = high.nbytes + low.nbytes
        output_count = 2 if kind == 'product' else 1
        output_bytes = 16 * rows * high.shape[1] * output_count
        rhs_bytes = 0 if source is None else source.nbytes
        maximum = int(np.diff(matrix.indptr).max(initial=0))
        # Count full states/RHS per worker despite shared immutable views, plus
        # converted CSR copies, output copies and all native expansion buffers.
        estimate = (6 * stored + 4 * pair_bytes + 4 * output_bytes
                    + self.workers * (2 * pair_bytes + 4 * rhs_bytes + 1024 * maximum + 2**20))
        if estimate > budget:
            raise MemoryError('Aggregate parallel paired-CSR workspace exceeds budget')
        high = np.ascontiguousarray(high).view()
        low = np.ascontiguousarray(low).view()
        high.flags.writeable = low.flags.writeable = False
        if source is not None:
            source = np.ascontiguousarray(source).view()
            source.flags.writeable = False
        stop = threading.Event()
        checkpoint_lock = threading.Lock()
        failure_lock = threading.Lock()
        first_failure = []

        def checked():
            with checkpoint_lock:
                if stop.is_set():
                    raise _OwnedTaskStopped('Another owned row task stopped this call')
                if checkpoint is not None:
                    checkpoint()

        checked()
        started = time.monotonic()
        outputs = [np.empty((rows, high.shape[1]), complex) for _ in range(output_count)]
        receipts = [None] * len(ranges)
        if self.progress is not None:
            self.progress(dict(stage='started', kind=kind, rows=rows, nnz=matrix.nnz,
                               sources=high.shape[1], workers=len(ranges),
                               estimated_workspace_bytes=estimate))

        def task(index, begin, end):
            try:
                checked()
                local = matrix[begin:end]
                backend = self._backends[index]
                backend.last_receipt = None
                kwargs = dict(memory_budget_bytes=budget, chunk_rows=chunk_rows, checkpoint=checked)
                if kind == 'product':
                    hi, lo = backend.product(local, high, low, **kwargs)
                    outputs[0][begin:end] = hi
                    outputs[1][begin:end] = lo
                else:
                    outputs[0][begin:end] = backend.difference(local, high, low, source[begin:end], **kwargs)
                receipts[index] = dict(first_row=begin, last_row_exclusive=end,
                                       native_receipt=backend.last_receipt)
            except BaseException as exc:
                with failure_lock:
                    if not isinstance(exc, _OwnedTaskStopped) and not first_failure:
                        first_failure.append(exc)
                stop.set()
                raise

        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='paired-csr-row')
        futures = []
        try:
            for index, (begin, end) in enumerate(ranges):
                futures.append(pool.submit(task, index, begin, end))
            for future in as_completed(futures):
                future.result()
        except BaseException as exc:
            stop.set()
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            if isinstance(exc, _OwnedTaskStopped) and first_failure:
                raise first_failure[0] from None
            raise
        else:
            pool.shutdown(wait=True)
        checked()
        if any(value is None for value in receipts) or any(not np.isfinite(value).all() for value in outputs):
            raise ValueError('Every complete finite row output required')
        receipt = dict(rows=rows, columns=columns, nnz=matrix.nnz, sources=high.shape[1],
                       workers=len(ranges), seconds=time.monotonic()-started,
                       estimated_workspace_bytes=estimate, complete_row_coverage=receipts,
                       arithmetic='unchanged_serial_DLL_per_row_order',
                       original_Python_parity_verified=False, physical_qualification=False)
        if self.progress is not None:
            self.progress(dict(stage='completed', kind=kind, rows=rows,
                               sources=high.shape[1], seconds=receipt['seconds']))
        self.last_receipt = receipt
        return tuple(outputs) if kind == 'product' else outputs[0]
