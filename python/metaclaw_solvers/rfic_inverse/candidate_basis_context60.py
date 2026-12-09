"""One freshly replayed static basis, reused only inside its owning process.

The opaque handle has no serialized admission form. Its numeric storage is
backed by immutable bytes; consumers receive fresh containers and CSR objects.
Canonical trial reconstruction and every native/current-field check remain in
candidate_native60. Original on-disk input binding remains the owned caller's
obligation before each trial and at operation closure.
"""
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from weakref import WeakKeyDictionary
import json
import os
import time

import numpy as np
from scipy import sparse

from . import candidate_static_basis60 as basis
from . import conditional_dc60 as dc


class BasisContext:
    __slots__=('__weakref__',)
    def __new__(cls):raise TypeError('Use the complete fresh basis replay factory')
    def __reduce__(self):raise TypeError('Basis context is process-local and cannot be serialized')


@dataclass(frozen=True)
class _CSR:
    shape: tuple
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray


@dataclass(frozen=True)
class _System:
    values: tuple


class _List(tuple):pass


_contexts=WeakKeyDictionary()


def _json(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')


def _size(value):
    if isinstance(value,np.ndarray):return value.nbytes
    if sparse.isspmatrix_csr(value):return sum(a.nbytes for a in (value.data,value.indices,value.indptr))
    if isinstance(value,dc.StaticSystem):return sum(_size(getattr(value,f.name)) for f in fields(value))
    if isinstance(value,dict):return sum(_size(v)+len(str(k))*4+64 for k,v in value.items())
    if isinstance(value,(list,tuple)):return sum(_size(v)+32 for v in value)
    if isinstance(value,str):return len(value.encode('utf8'))+64
    return 64


def _freeze(value,checkpoint,memo):
    checkpoint()
    if isinstance(value,np.ndarray):
        if value.dtype.hasobject:raise ValueError('Numeric original basis storage required')
        if id(value) not in memo:
            a=np.ascontiguousarray(value)
            memo[id(value)]=np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
        return memo[id(value)]
    if sparse.isspmatrix_csr(value):
        return _CSR(value.shape,*(_freeze(v,checkpoint,memo) for v in (value.data,value.indices,value.indptr)))
    if isinstance(value,dc.StaticSystem):
        return _System(tuple(_freeze(getattr(value,f.name),checkpoint,memo) for f in fields(value)))
    if isinstance(value,dict):return MappingProxyType({k:_freeze(v,checkpoint,memo) for k,v in value.items()})
    if isinstance(value,list):return _List(_freeze(v,checkpoint,memo) for v in value)
    if isinstance(value,tuple):return tuple(_freeze(v,checkpoint,memo) for v in value)
    if isinstance(value,np.generic):return value.item()
    if value is None or type(value) in (str,int,float,bool):return value
    raise ValueError('Unsupported mutable basis context member: '+type(value).__name__)


def _view(value):
    # CSR attribute replacement or container edits affect this view only. The
    # byte-backed arrays cannot be made writeable with setflags(write=True).
    if isinstance(value,np.ndarray):return value.view()
    if isinstance(value,_CSR):return sparse.csr_matrix((value.data.view(),value.indices.view(),value.indptr.view()),shape=value.shape,copy=False)
    if isinstance(value,_System):return dc.StaticSystem(*(_view(v) for v in value.values))
    if isinstance(value,MappingProxyType):return {k:_view(v) for k,v in value.items()}
    if isinstance(value,_List):return [_view(v) for v in value]
    if isinstance(value,tuple):return tuple(_view(v) for v in value)
    return value


def prepare_context(raw_arrays,cad,contract,descriptor,scene,basis_directory,*,
                    completion_path,memory_budget_bytes,checkpoint,pdk_root):
    """Run the full current-process original geometry/equation/cell/Gram replay."""
    if not callable(checkpoint):raise ValueError('Owned complete replay checkpoint required')
    start=time.monotonic()
    replay=basis.read_candidate_basis(raw_arrays,cad,contract,descriptor,scene,basis_directory,
        completion_path=completion_path,memory_budget_bytes=memory_budget_bytes,
        checkpoint=checkpoint,pdk_root=pdk_root)
    source_bytes=_json(dict(cad=cad,contract=contract,descriptor=descriptor,scene=scene))
    numeric_bytes=_size(replay)+_size(raw_arrays)
    # Charge a full immutable copy while the just-replayed originals coexist,
    # plus another potential contiguous-array transient and JSON containers.
    reserve=3*numeric_bytes+4*len(source_bytes)+64*2**20
    if replay['bound']['estimated_combined_workspace_bytes']+reserve>memory_budget_bytes:
        raise MemoryError('Complete immutable basis context copy/metadata reservation')
    checkpoint();memo={};frozen=_freeze(replay,checkpoint,memo);raw=_freeze(raw_arrays,checkpoint,memo)
    handle=object.__new__(BasisContext)
    _contexts[handle]=dict(pid=os.getpid(),replay=frozen,raw=raw,source=source_bytes,
        basis_directory=str(Path(basis_directory).resolve()),completion_path=str(Path(completion_path).resolve()),
        pdk_root=str(Path(pdk_root).resolve()),memory_budget_bytes=memory_budget_bytes,
        immutable_payload_bytes_upper=numeric_bytes+len(source_bytes),copy_reservation_bytes=reserve,
        full_replay_seconds=time.monotonic()-start)
    return handle


def replay_context(context,raw_arrays,cad,contract,descriptor,scene,basis_directory,*,
                   completion_path,memory_budget_bytes,checkpoint,pdk_root):
    """Return an isolated immutable numeric view for this exact geometry root."""
    if type(context) is not BasisContext or context not in _contexts:
        raise ValueError('Original in-process freshly replayed basis context required')
    record=_contexts[context]
    if (record['pid']!=os.getpid() or not callable(checkpoint)
            or record['basis_directory']!=str(Path(basis_directory).resolve())
            or record['completion_path']!=str(Path(completion_path).resolve())
            or record['pdk_root']!=str(Path(pdk_root).resolve())
            or type(memory_budget_bytes) is not int or memory_budget_bytes!=record['memory_budget_bytes']):
        raise ValueError('Exact owning operation and complete context reservation required')
    checkpoint()
    if _json(dict(cad=cad,contract=contract,descriptor=descriptor,scene=scene))!=record['source']:
        raise ValueError('Candidate, material, cap or source changed after fresh basis replay')
    if raw_arrays.keys()!=record['raw'].keys():raise ValueError('Original raw mesh roster changed')
    for name,original in record['raw'].items():
        checkpoint();a=raw_arrays[name]
        if not isinstance(a,np.ndarray) or a.shape!=original.shape or a.dtype!=original.dtype or not np.array_equal(a,original):
            raise ValueError('Original raw mesh changed after fresh basis replay: '+name)
    return _view(record['replay'])


def context_observation(context):
    if type(context) is not BasisContext or context not in _contexts or _contexts[context]['pid']!=os.getpid():
        raise ValueError('Original live process-local basis context required')
    r=_contexts[context]
    return dict(full_original_basis_replays=1,full_replay_seconds=r['full_replay_seconds'],
        immutable_payload_bytes_upper=r['immutable_payload_bytes_upper'],copy_reservation_bytes=r['copy_reservation_bytes'],
        process_local_only=True,serialized_admission_supported=False,physical_qualification=False)
