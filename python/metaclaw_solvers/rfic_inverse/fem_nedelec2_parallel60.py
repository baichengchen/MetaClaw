"""Bounded process parallelism for unchanged paired field arithmetic.

The parent owns global equation binding, local extraction, retained output and
ordered reductions. Only small local blocks cross private owned-process pipes.
This module neither solves Maxwell nor qualifies a manufactured field state.
Use the pool as a context manager so consumer failures also reap every worker.
An outer owned-process watchdog remains required around blocking OS operations.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import pickle
import time

import numpy as np
import psutil

from . import fem_nedelec2_polynomial60 as poly

MESSAGE_BYTES = 16 * 2**20
WORKER_BYTES = 512 * 2**20


def validate_block(block):
    if type(block) is not dict or set(block) != {'cell_ids', 'locals', 'high', 'low'}:
        raise ValueError('Closed local field block required')
    ids, local, high, low = (block[k] for k in ('cell_ids', 'locals', 'high', 'low'))
    if (not isinstance(ids, np.ndarray) or ids.dtype != np.int64 or ids.ndim != 1
            or not 1 <= len(ids) <= 64 or np.any(ids < 0) or len(np.unique(ids)) != len(ids)
            or not isinstance(local, (list, tuple)) or len(local) != len(ids)
            or not isinstance(high, np.ndarray) or high.dtype != np.complex128
            or high.ndim != 3 or high.shape[:2] != (len(ids), 32)
            or not 1 <= high.shape[2] <= 17 or not isinstance(low, np.ndarray)
            or low.dtype != np.complex128 or low.shape != high.shape):
        raise ValueError('Distinct1..64cells and all1..17original paired columns required')
    size = ids.nbytes + high.nbytes + low.nbytes
    for row in local:
        if type(row) is not dict or len(row) > 40:
            raise ValueError('Bounded original local matrix record required')
        for key, value in row.items():
            if not isinstance(key, str) or len(key) > 80:
                raise ValueError('Bounded original local coefficient name required')
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise ValueError('Numeric original local arrays required')
                size += value.nbytes
            elif isinstance(value, np.generic):
                # Indexing a retained numeric array preserves its NumPy scalar
                # type. Admit it unchanged; do not round it through float().
                if value.dtype.kind not in 'biufc' or not np.isfinite(value):
                    raise ValueError('Finite numeric original local scalar required')
                size += value.dtype.itemsize
            elif type(value) not in (int, float, complex, bool, str) or isinstance(value, str) and len(value) > 256:
                raise ValueError('Original local scalar or numeric array required')
    if size > MESSAGE_BYTES // 2:
        raise MemoryError('Local block exceeds IPC byte reservation')
    return high.shape[2]


def recover_block(block, *, memory_budget_bytes, checkpoint=None, paired_backend=None):
    """The same serial kernel used by every worker; all high/low parts retained."""
    validate_block(block)
    start = time.monotonic()
    record = poly.build(block['locals'], block['high'], block['low'],
        memory_budget_bytes=memory_budget_bytes, checkpoint=checkpoint, paired_backend=paired_backend)
    determinants = np.asarray([abs(row['det_J']) for row in block['locals']], dtype=np.float64)
    integrals = poly.squared_integrals(record, determinants,
        memory_budget_bytes=memory_budget_bytes, checkpoint=checkpoint, paired_backend=paired_backend)
    return dict(cell_ids=block['cell_ids'].copy(), polynomial=record, squared_integrals=integrals,
        kernel_seconds=time.monotonic()-start, native_execution=False, physical_qualification=False)


def _send(pipe, value):
    payload = pickle.dumps(value, protocol=5)
    if len(payload) > MESSAGE_BYTES:
        raise MemoryError('Owned field message exceeds16MiB')
    pipe.send_bytes(payload)


def _receive(pipe):
    # Only this process's private child pipe is accepted; no file/network loader.
    return pickle.loads(pipe.recv_bytes(MESSAGE_BYTES))


def _worker(pipe, cpu, deadline, library):
    try:
        psutil.Process().cpu_affinity([cpu])
        def check():
            if time.monotonic() >= deadline:
                raise TimeoutError('Original field-worker deadline')
        backend = None
        if library is not None:
            from .paired_csr60 import CompiledPairedCSR
            backend = CompiledPairedCSR(library)
        _send(pipe, ('ready', None))
        while True:
            check()
            item = _receive(pipe)
            if item is None:
                break
            sequence, block = item
            result = recover_block(block, memory_budget_bytes=WORKER_BYTES,
                checkpoint=check, paired_backend=backend)
            check()
            _send(pipe, ('result', sequence, result))
    except BaseException as exc:
        try:
            _send(pipe, ('error', type(exc).__name__, str(exc)[:2000]))
        except (OSError, EOFError):
            pass
    finally:
        pipe.close()


class PairedFieldPool(AbstractContextManager):
    """Explicit1..16one-CPU workers, ≤32unconsumed blocks, deterministic output.

    ``deadline_monotonic`` includes cleanup; five seconds are reserved for it.
    The memory ceiling covers the parent plus these exact worker processes.
    Returned coefficient and integral arrays remain in original block order.
    Global cell coverage and physical source binding belong to the caller.
    """
    _worker_entry = staticmethod(_worker)
    _validate = staticmethod(validate_block)
    _identity_key = 'cell_ids'

    def __init__(self, *, worker_cpus, deadline_monotonic, memory_budget_bytes,
                 max_inflight=32, paired_library=None, checkpoint=None):
        cpus = tuple(worker_cpus)
        if (not 1 <= len(cpus) <= 16 or any(type(c) is not int or c < 0 for c in cpus)
                or len(set(cpus)) != len(cpus)
                or not set(cpus) <= set(psutil.Process().cpu_affinity())):
            raise ValueError('Distinct available1..16worker CPUs required')
        if (type(max_inflight) is not int or not len(cpus) <= max_inflight <= 32
                or type(deadline_monotonic) not in (int, float)
                or not math.isfinite(deadline_monotonic) or deadline_monotonic <= time.monotonic()+5):
            raise ValueError('Finite original deadline and bounded queue required')
        reserve = len(cpus)*WORKER_BYTES + max_inflight*MESSAGE_BYTES + 256*2**20
        if type(memory_budget_bytes) is not int or memory_budget_bytes < reserve:
            raise MemoryError('Complete field-pool workspace reservation')
        self.cpus, self.deadline, self.budget = cpus, deadline_monotonic, memory_budget_bytes
        self.limit, self.library, self.checkpoint = max_inflight, paired_library, checkpoint
        self.children = {}; self.peak_bytes = 0; self.closed = False; self.started = False
        self.used = False; self.receipt = None

    def _check(self):
        if self.checkpoint:
            self.checkpoint()
        if time.monotonic() >= self.deadline-5:
            raise TimeoutError('Original field-pool work deadline')
        rss = psutil.Process().memory_info().rss
        for process in self.children.values():
            try:
                rss += psutil.Process(process.pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        self.peak_bytes = max(self.peak_bytes, rss)
        if rss > self.budget:
            raise MemoryError('Complete sampled field-pool RSS ceiling')

    def _events(self, pipes):
        self._check()
        ready = wait(pipes, timeout=.05)
        for pipe in ready:
            try:
                event = _receive(pipe)
            except (OSError, EOFError) as exc:
                raise RuntimeError('Owned field worker exited without a complete result') from exc
            if event[0] == 'error':
                raise RuntimeError('Field worker '+event[1]+': '+event[2])
            yield pipe, event
        for pipe in pipes:
            if not self.children[pipe].is_alive() and pipe not in ready:
                raise RuntimeError('Owned field worker exited unexpectedly')

    def __enter__(self):
        if self.started or self.closed:
            raise RuntimeError('Field pool is single-use')
        self.started = True
        context = mp.get_context('spawn')
        try:
            for cpu in self.cpus:
                self._check()
                parent, child = context.Pipe()
                process = context.Process(target=self._worker_entry, args=(child, cpu, self.deadline-5, self.library))
                process.start(); child.close(); self.children[parent] = process
            pending = set(self.children)
            while pending:
                for pipe, event in self._events(list(pending)):
                    if event != ('ready', None):
                        raise ValueError('Exact field-worker startup required')
                    pending.remove(pipe)
            return self
        except BaseException:
            self.close()
            raise

    def map(self, blocks):
        if not self.started or self.closed or self.used:
            raise RuntimeError('One map per active owned field pool required')
        self.used = True
        source = iter(blocks); idle = list(self.children); busy = {}; done = {}
        issued = emitted = 0; exhausted = False
        while not exhausted or busy or done:
            self._check()
            while idle and not exhausted and issued-emitted < self.limit:
                try:
                    block = next(source)
                except StopIteration:
                    exhausted = True; break
                self._validate(block); self._check()
                pipe = idle.pop(); busy[pipe] = (issued, block[self._identity_key].copy())
                _send(pipe, (issued, block)); issued += 1
            while emitted in done:
                yield done.pop(emitted)
                emitted += 1
                self._check()
            if not busy:
                continue
            for pipe, event in self._events(list(busy)):
                sequence, ids = busy.pop(pipe)
                if (len(event) != 3 or event[:2] != ('result', sequence)
                        or not np.array_equal(event[2][self._identity_key], ids)):
                    raise ValueError('Original field block identity changed')
                done[sequence] = event[2]; idle.append(pipe)

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        for pipe, process in self.children.items():
            try:
                if process.is_alive():
                    process.terminate()
            except OSError as exc:
                errors.append(str(exc))
            pipe.close()
        for process in self.children.values():
            process.join(timeout=max(0., min(1., self.deadline-time.monotonic())))
            if process.is_alive():
                process.kill()
                process.join(timeout=max(0., self.deadline-time.monotonic()))
        remaining = [p.pid for p in self.children.values() if p.is_alive()]
        self.receipt = dict(worker_pids=[p.pid for p in self.children.values()],
            remaining_owned_pids=remaining, cleanup_errors=errors, reaped=not remaining and not errors,
            sampled_peak_tree_bytes=self.peak_bytes, native_execution=False, physical_qualification=False)
        if remaining or errors:
            raise RuntimeError('Owned field pool cleanup incomplete')

    def __exit__(self, *exc):
        self.close()
        return False
