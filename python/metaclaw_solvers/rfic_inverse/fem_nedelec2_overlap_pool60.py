"""Small overlap pairs on the existing bounded owned-process field pool.

The parent binds the full original meshes, coefficient banks, source order,
material labels and complete overlap graph. Workers receive only bounded
original pair blocks and return integrals in the original graph order.
"""
import time
import numpy as np
import psutil
from . import fem_nedelec2_parallel60 as workers
from . import fem_nedelec2_polynomial60 as polynomial
from .fem_nedelec2_overlap60 import integrate_pairs


def validate_block(block):
    if type(block) is not dict or set(block)!={'pair_ids','left_vertices','right_vertices','left_fields','right_fields'}:
        raise ValueError('Closed original overlap pair block required')
    ids=block['pair_ids']
    if (not isinstance(ids,np.ndarray) or ids.dtype!=np.int64 or ids.ndim!=1 or not 1<=len(ids)<=64
            or np.any(ids<0) or len(np.unique(ids))!=len(ids)):
        raise ValueError('Distinct one to64original pair ids required')
    total=ids.nbytes;sources=[]
    for side in ('left','right'):
        v=block[side+'_vertices'];record=block[side+'_fields']
        if not isinstance(v,np.ndarray) or v.dtype!=np.float64 or v.shape!=(len(ids),4,3):
            raise ValueError('Complete explicit pair vertices required')
        expected={'method_revision','monomials','magnetic_basis'}|{name+'_'+suffix for name in polynomial.FIELDS for suffix in ('high','low')}
        if type(record) is not dict or set(record)!=expected:raise ValueError('Closed original polynomial pair bank required')
        count,ns,size=polynomial._admit(record,0,workers.WORKER_BYTES)
        if count!=len(ids):raise ValueError('Pair/field count differs')
        sources.append(ns);total+=v.nbytes+size
    if sources[0]!=sources[1]:raise ValueError('Original pair source counts differ')
    if total>workers.MESSAGE_BYTES//2:raise MemoryError('Original overlap IPC reservation exceeded')


def recover_block(block,*,memory_budget_bytes,checkpoint=None,paired_backend=None):
    validate_block(block);start=time.monotonic()
    result=integrate_pairs(block['left_vertices'],block['right_vertices'],block['left_fields'],block['right_fields'],
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,paired_backend=paired_backend)
    result.update(pair_ids=block['pair_ids'].copy(),kernel_seconds=time.monotonic()-start)
    return result


def _worker(pipe,cpu,deadline,library):
    try:
        psutil.Process().cpu_affinity([cpu])
        def check():
            if time.monotonic()>=deadline:raise TimeoutError('Original overlap-worker deadline')
        backend=None
        if library is not None:
            from .paired_csr60 import CompiledPairedCSR
            backend=CompiledPairedCSR(library)
        workers._send(pipe,('ready',None))
        while True:
            check();item=workers._receive(pipe)
            if item is None:break
            sequence,block=item
            result=recover_block(block,memory_budget_bytes=workers.WORKER_BYTES,checkpoint=check,paired_backend=backend)
            check();workers._send(pipe,('result',sequence,result))
    except BaseException as exc:
        try:workers._send(pipe,('error',type(exc).__name__,str(exc)[:2000]))
        except (OSError,EOFError):pass
    finally:pipe.close()


class PairedOverlapPool(workers.PairedFieldPool):
    """Same finite deadline, RSS, queue, one-CPU workers and owned cleanup."""
    _worker_entry=staticmethod(_worker)
    _validate=staticmethod(validate_block)
    _identity_key='pair_ids'
