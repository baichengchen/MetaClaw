"""Bounded restoration of retained static arrays; no assembly, factor or solve.

This restores the original numerical object and verifies its internal transport
relations. It does not authenticate a producer or independently reassemble its
physical coefficients. A campaign reader must separately bind original mesh,
materials, contacts, source roster, frozen source and closed producer receipts.
"""
from pathlib import Path
import math
import zipfile
import numpy as np
from scipy import sparse
from .conditional_dc60 import StaticSystem, admission_for_profile, ROUTING_PROFILE

SCHEMA='metahz.rfic60-full-s1-static-assembly-result/1'
_DENSE=('nodes_m','tetrahedra','sigma_S_m','cell_volumes_m3','gradients_per_m',
        'active_node_ids','node_to_reduced','terminal_rhs')


def _integer(value,lower,upper,label):
    if type(value) is not int or not lower<=value<=upper:raise ValueError('Bounded original '+label+' required')
    return value


def _names(value,label,maximum):
    if type(value) is not list or not 1<=len(value)<=maximum or any(type(s) is not str or not s or len(s)>128 for s in value):
        raise ValueError('Bounded complete '+label+' roster required')
    if len(set(value))!=len(value):raise ValueError('Unique '+label+' roster required')
    return tuple(value)


def _layout(metadata,profile):
    if type(metadata) is not dict or metadata.get('schema')!=SCHEMA or metadata.get('resource_profile')!=profile:
        raise ValueError('Exact static schema/resource profile required')
    admission=admission_for_profile(profile)
    contacts=_names(metadata.get('contact_ids'),'contact',32)
    if len(contacts)<2:raise ValueError('At least two finite contacts')
    sources=_names(metadata.get('source_ids'),'source',16)
    counts=metadata.get('original_mesh_counts')
    if type(counts) is not dict:raise ValueError('Original mesh counts required')
    n=_integer(counts.get('nodes'),4,admission.max_nodes,'node count')
    nt=_integer(counts.get('tetrahedra'),1,admission.max_tetrahedra,'tetrahedron count')
    na=_integer(metadata.get('active_conducting_nodes'),1,n,'active node count')
    ni=_integer(metadata.get('interior_count'),1,na,'interior count');nc=len(contacts)
    roster=metadata.get('cap_triangle_counts')
    if type(roster) is not list or len(roster)!=nc:raise ValueError('Complete cap counts required')
    expected={
        'nodes_m':((n,3),'float64'),'tetrahedra':((nt,4),'int64'),'sigma_S_m':((nt,),'float64'),
        'cell_volumes_m3':((nt,),'float64'),'gradients_per_m':((nt,4,3),'float64'),
        'active_node_ids':((na,),'int64'),'node_to_reduced':((n,),'int64'),
        'terminal_rhs':((ni,nc),'float64'),'source_incidence':((nc,len(sources)),'int64')}
    for i,count in enumerate(roster):expected[f'contact_{i:03d}_triangles']=((_integer(count,1,admission.max_cap_triangles,'cap count'),3),'int64')
    if sum(roster)>admission.max_total_cap_triangles:
        raise ValueError('Bounded complete original aggregate cap count required')
    graph=metadata.get('graph')
    if type(graph) is not dict:raise ValueError('Original graph dimensions required')
    array_roster=metadata.get('array_roster')
    if type(array_roster) is not dict or len(array_roster)>64:raise ValueError('Bounded exact original array roster required')
    for name,rows,stem in (('operator',ni+nc,'full'),('interior_operator',ni,'interior')):
        if graph.get(stem+'_shape')!=[rows,rows]:raise ValueError('Original CSR shape changed')
        nnz=_integer(graph.get(stem+'_nnz'),1,min(rows*rows,16*nt),'CSR nnz')
        expected[name+'_data']=((nnz,),'float64');expected[name+'_shape']=((2,),'int64')
        for part,shape in (('indices',(nnz,)),('indptr',(rows+1,))):
            entry=array_roster.get(name+'_'+part)
            if type(entry) is not dict or entry.get('dtype') not in ('int32','int64'):raise ValueError('Signed original CSR integer ABI required')
            expected[name+'_'+part]=(shape,entry['dtype'])
    if set(array_roster)!=set(expected):raise ValueError('Exact complete StaticSystem array roster required')
    for name,(shape,dtype) in expected.items():
        if array_roster[name]!={'shape':list(shape),'dtype':dtype}:raise ValueError('Original declared array shape/dtype changed: '+name)
    return expected,contacts,sources,n,nt,ni,na


def _finite(a,checkpoint):
    flat=a.reshape(-1)
    for start in range(0,len(flat),8192):
        if checkpoint:checkpoint()
        if not np.isfinite(flat[start:start+8192]).all():raise ValueError('Finite original static arrays required')


def _csr(arrays,name,size,checkpoint):
    data=arrays[name+'_data'];indices=arrays[name+'_indices'];ptr=arrays[name+'_indptr']
    if not np.array_equal(arrays[name+'_shape'],[size,size]) or ptr[0]!=0 or ptr[-1]!=len(data) or np.any(np.diff(ptr)<0):
        raise ValueError('Original CSR offsets/shape invalid')
    if np.any(indices<0) or np.any(indices>=size):raise ValueError('Original CSR column outside matrix')
    _finite(data,checkpoint)
    for start in range(0,size,8192):
        if checkpoint:checkpoint()
        for row in range(start,min(size,start+8192)):
            if np.any(np.diff(indices[ptr[row]:ptr[row+1]])<=0):raise ValueError('Sorted unique original CSR columns required')
    # Preserve explicit zeros, every value and the admitted signed integer ABI.
    out=sparse.csr_matrix((data,indices,ptr),shape=(size,size),copy=False)
    out.data=data;out.indices=indices;out.indptr=ptr
    return out


def load_static_system(path,metadata,*,profile,memory_budget_bytes,checkpoint=None):
    """Restore all arrays and exact interior/RHS relations without a solve."""
    expected,contacts,sources,n,nt,ni,na=_layout(metadata,profile)
    array_bytes=sum(math.prod(shape)*np.dtype(dtype).itemsize for shape,dtype in expected.values())
    estimate=2*array_bytes+64*2**20
    admission=admission_for_profile(profile)
    if type(memory_budget_bytes) is not int or not estimate<=memory_budget_bytes<=admission.max_combined_memory_bytes:
        raise MemoryError('Original retained-array aggregate byte admission')
    if checkpoint:checkpoint()
    path=Path(path)
    if not path.is_file() or not 0<path.stat().st_size<=admission.max_retained_file_bytes:raise MemoryError('Bounded original static NPZ required')
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist()
        if len(infos)!=len(expected) or {r.filename for r in infos}!={name+'.npy' for name in expected}:
            raise ValueError('Exact NPZ member roster required')
        for info in infos:
            if checkpoint:checkpoint()
            name=info.filename[:-4];shape,dtype=expected[name]
            if info.file_size>math.prod(shape)*np.dtype(dtype).itemsize+65536:raise MemoryError('NPZ member exceeds declared bytes')
            with archive.open(info) as stream:
                version=np.lib.format.read_magic(stream)
                if version not in ((1,0),(2,0)):raise ValueError('Explicit NPY1/2 encoding required')
                actual,fortran,kind=(np.lib.format.read_array_header_1_0(stream) if version==(1,0) else np.lib.format.read_array_header_2_0(stream))
                if actual!=shape or fortran or kind!=np.dtype(dtype) or kind.hasobject:raise ValueError('Original NPZ header changed: '+name)
                if stream.tell()+math.prod(shape)*kind.itemsize!=info.file_size:raise ValueError('Exact NPY payload length required')
    with np.load(path,allow_pickle=False) as bank:arrays={name:bank[name] for name in expected}
    for name in _DENSE:_finite(arrays[name],checkpoint)
    if np.any(arrays['tetrahedra']<0) or np.any(arrays['tetrahedra']>=n) or np.any(arrays['sigma_S_m']<0) or np.any(arrays['cell_volumes_m3']<=0):
        raise ValueError('Original mesh/material bounds invalid')
    active=arrays['active_node_ids'];mapping=arrays['node_to_reduced']
    if np.any(active<0) or np.any(active>=n) or np.any(np.diff(active)<=0) or np.any(mapping < -1) or np.any(mapping>=ni+len(contacts)):
        raise ValueError('Original active/reduced node map invalid')
    if not np.array_equal(np.flatnonzero(mapping>=0),active):raise ValueError('Active and reduced maps disagree')
    if not np.array_equal(np.sort(mapping[(mapping>=0)&(mapping<ni)]),np.arange(ni)):raise ValueError('Interior node mapping must be one-to-one and complete')
    caps=tuple(arrays[f'contact_{i:03d}_triangles'] for i in range(len(contacts)))
    for i,tri in enumerate(caps):
        if np.any(tri<0) or np.any(tri>=n) or np.any(np.diff(np.sort(tri,axis=1),axis=1)==0) or not np.all(mapping[tri]==ni+i):
            raise ValueError('Exact disjoint finite-contact node mapping required')
        if not np.array_equal(np.flatnonzero(mapping==ni+i),np.unique(tri)):
            raise ValueError('Only the actual finite-cap nodes may share its potential')
    incidence=arrays['source_incidence']
    if np.any((incidence < -1)|(incidence > 1)) or np.any(np.sum(incidence==1,axis=0)!=1) or np.any(np.sum(incidence==-1,axis=0)!=1):
        raise ValueError('Complete signed source-pair incidence required')
    K=_csr(arrays,'operator',ni+len(contacts),checkpoint);A=_csr(arrays,'interior_operator',ni,checkpoint)
    direct=K[:ni,:ni]
    if any(not np.array_equal(getattr(A,k),getattr(direct,k)) for k in ('data','indices','indptr')):
        raise ValueError('Interior CSR differs from original full subblock')
    if not np.array_equal(arrays['terminal_rhs'],-K[:ni,ni:].toarray()):raise ValueError('Complete terminal RHS differs from original coupling')
    cap_bytes=sum(v.nbytes for v in caps)
    if profile==ROUTING_PROFILE:cap_bytes+=1024*sum(len(v) for v in caps)
    workspace=256*2**20+arrays['nodes_m'].nbytes+arrays['tetrahedra'].nbytes+arrays['sigma_S_m'].nbytes+cap_bytes+nt*1600+n*(96+len(contacts)*32)
    if metadata.get('estimated_static_workspace_bytes')!=workspace:raise ValueError('Original source workspace formula changed')
    system=StaticSystem(*(arrays[name] for name in _DENSE[:7]),contacts,caps,ni,K,A,arrays['terminal_rhs'],workspace)
    return dict(system=system,source_incidence=incidence,source_ids=sources,restored_array_bytes=array_bytes,
        estimated_restore_workspace_bytes=estimate,transport_relations_verified=True,
        original_assembly_independently_recomputed=False,physical_qualification=False)
