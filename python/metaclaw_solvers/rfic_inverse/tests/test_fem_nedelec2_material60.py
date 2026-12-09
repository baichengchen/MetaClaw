import itertools
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse import fem_nedelec2_60 as element
from metaclaw_solvers.rfic_inverse import fem_nedelec2_material60 as material
from metaclaw_solvers.rfic_inverse import fem_nedelec2_topology60 as topology


def extraction(row,edge_index,face_index,global_edges,columns):
    rr=[];cc=[];vv=[]
    for i,(a,b) in enumerate(element.EDGES):
        actual=(int(row[a]),int(row[b]));owner=edge_index[tuple(sorted(actual))];forward=actual[0]<actual[1]
        for k in range(2):rr.append(2*i+k);cc.append(2*owner+(k if forward else 1-k));vv.append(1 if forward else -1)
    coordinates=((0,0),(1,0),(0,1))
    for i,indices in enumerate(element.FACES):
        actual=tuple(int(row[j]) for j in indices);canonical=tuple(sorted(actual));owner=face_index[canonical]
        uv=[coordinates[canonical.index(v)] for v in actual]
        for k in range(2):
            for axis in range(2):
                value=uv[k+1][axis]-uv[0][axis]
                if value:rr.append(12+2*i+k);cc.append(2*global_edges+2*owner+axis);vv.append(value)
    p=sparse.coo_matrix((np.array(vv,np.int64),(rr,cc)),shape=(20,columns)).tocsr();p.sort_indices()
    return p


def compare(p,m):
    old=material.material_triplets(p,m,method='original_global',memory_budget_bytes=2**30)
    new=material.material_triplets(p,m,method='compact_used_columns',memory_budget_bytes=2**30)
    for name in ('row','col'):
        assert old[name].dtype==new[name].dtype and np.array_equal(old[name],new[name])
    assert np.array_equal(old['data'].view(np.uint64),new['data'].view(np.uint64))
    return old,new


@pytest.mark.parametrize('order',list(itertools.permutations(range(4))))
def test_all24_signed_orientations_full_global_padding_and_legal_scales(order):
    row=np.asarray(order);edges={x:i*2+17 for i,x in enumerate(element.EDGES)}
    faces={x:i*3+7 for i,x in enumerate(element.FACES)}
    p=extraction(row,edges,faces,135000,271446)
    vertices=np.array([[.13,-.2,.17],[1.1,.1,.2],[.31,1.3,.27],[.07,.41,1.9]])
    for size,eps,sigma in ((1e-7,8.8541878188e-12,0.),(1e-6,8.8541878188e-12,5.8e7),(1e-4,3.9*8.8541878188e-12,2.)):
        local=element.local_matrices(vertices[row]*size,frequency_hz=60e9,epsilon_F_m=eps,mu_H_m=1.25663706127e-6,conductivity_S_m=sigma)
        compare(p,local['permittivity_mass']);compare(p,local['conductivity_mass'])


def test_no_full_global_column_map_or_product_in_compact_path(monkeypatch):
    p=sparse.csr_matrix((np.ones(20,np.int64),np.arange(20,dtype=np.int32)*13000,np.arange(21,dtype=np.int32)),shape=(20,271446))
    original_getitem=sparse.csr_matrix.__getitem__
    def no_column_slice(self,key):
        if self is p:raise AssertionError('Full-column slicing is forbidden')
        return original_getitem(self,key)
    monkeypatch.setattr(sparse.csr_matrix,'__getitem__',no_column_slice)
    observed=[];original=sparse.csc_matrix._matmul_sparse
    def multiplication(self,other):
        observed.append((self.shape,other.shape));return original(self,other)
    monkeypatch.setattr(sparse.csc_matrix,'_matmul_sparse',multiplication)
    result=material.material_triplets(p,np.eye(20),method='compact_used_columns',memory_budget_bytes=2**30)
    assert observed and all(a==(20,20) and b==(20,20) for a,b in observed)
    assert result['estimated_workspace_bytes']<9*2**20


@pytest.mark.parametrize('corruption',['unsorted','duplicate','wrong_sign','wrong_dtype','missing_column','bad_mass'])
def test_invalid_extraction_or_material_refused(corruption):
    p=sparse.eye(20,dtype=np.int64,format='csr');m=np.eye(20)
    if corruption in ('unsorted','duplicate'):
        p=sparse.csr_matrix((np.ones(21,np.int64),np.r_[([2,1] if corruption=='unsorted' else [1,1]),np.arange(1,20)],np.r_[0,np.arange(2,22)]),shape=(20,20))
    elif corruption=='wrong_sign':p.data[0]=2
    elif corruption=='wrong_dtype':p=p.astype(float)
    elif corruption=='missing_column':p.indices[0]=1
    else:m[0,0]=np.nan
    with pytest.raises(ValueError):material.material_triplets(p,m,method='compact_used_columns',memory_budget_bytes=2**30)


def test_byte_admission_before_finite_scan(monkeypatch):
    p=sparse.eye(20,dtype=np.int64,format='csr');m=np.eye(20)
    monkeypatch.setattr(np,'isfinite',lambda *_:(_ for _ in ()).throw(AssertionError('scan before byte admission')))
    with pytest.raises(MemoryError):material.material_triplets(p,m,method='compact_used_columns',memory_budget_bytes=1)


def test_original_small_api_still_uses_unmodified_global_product(monkeypatch):
    monkeypatch.setattr(material,'material_triplets',lambda *_args,**_kwargs:(_ for _ in ()).throw(AssertionError('legacy route selected new helper')))
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    system=topology.assemble_tiny(vertices,np.array([[0,1,2,3]],np.int64),frequency_hz=1.,epsilon_F_m=np.ones(1),mu_H_m=np.ones(1),conductivity_S_m=np.ones(1),memory_budget_bytes=2**30)
    assert system.operator.shape==(32,32)


def test_source_refined_global_extent_does_not_change_local_material_product():
    # The actual 90,363-cell mesh has 575,958 electric columns. Only these
    # twenty moments participate in this cell; no global matrix is needed.
    columns=575958
    used=np.arange(columns-20,columns,dtype=np.int32)
    p=sparse.csr_matrix((np.ones(20,np.int64),used,np.arange(21,dtype=np.int32)),shape=(20,columns))
    mass=np.arange(400,dtype=np.float64).reshape(20,20)/512
    old,new=compare(p,mass)
    assert new['shape']==(columns,columns)
    assert new['estimated_workspace_bytes']<9*2**20
    assert set(new['row'])==set(used) and set(new['col'])==set(used)


def test_compact_int64_global_index_space_needs_only_local_workspace(monkeypatch):
    columns=2**33+101
    used=np.arange(columns-20,columns,dtype=np.int64)
    p=sparse.csr_matrix((np.ones(20,np.int64),used,np.arange(21,dtype=np.int64)),shape=(20,columns))
    result=material.material_triplets(p,np.eye(20),method='compact_used_columns',memory_budget_bytes=9*2**20)
    assert np.array_equal(result['row'],used) and np.array_equal(result['col'],used)
    assert np.array_equal(result['data'],np.ones(20))
    monkeypatch.setattr(np,'isfinite',lambda *_:(_ for _ in ()).throw(AssertionError('scan before global workspace admission')))
    with pytest.raises(MemoryError):
        material.material_triplets(p,np.eye(20),method='original_global',memory_budget_bytes=2**30)


@pytest.mark.parametrize('corruption',['missing_pointer','noninteger_pointer','mismatched_indices','negative_pointer','out_of_range_pointer','out_of_range_column','too_narrow_index_dtype'])
def test_malformed_raw_csr_storage_refused_before_sparse_product(corruption,monkeypatch):
    p=sparse.eye(20,dtype=np.int64,format='csr')
    if corruption=='missing_pointer':p.indptr=np.array([],np.int32)
    elif corruption=='noninteger_pointer':p.indptr=p.indptr.astype(float)
    elif corruption=='mismatched_indices':p.indices=p.indices[:-1]
    elif corruption=='negative_pointer':p.indptr[1]=-1
    elif corruption=='out_of_range_pointer':p.indptr[1]=21
    elif corruption=='out_of_range_column':p.indices[0]=20
    else:p._shape=(20,2**33)
    monkeypatch.setattr(sparse.csr_matrix,'transpose',lambda *_args,**_kw:(_ for _ in ()).throw(AssertionError('product before validation')))
    with pytest.raises(ValueError):
        material.material_triplets(p,np.eye(20),method='compact_used_columns',memory_budget_bytes=2**30)


@pytest.mark.parametrize('order',list(itertools.permutations(range(4))))
def test_compact_integer_curl_exact_original_sparse_map_all24_orientations(order):
    row=np.asarray(order);edges={x:i*2+17 for i,x in enumerate(element.EDGES)}
    faces={x:i*3+7 for i,x in enumerate(element.FACES)}
    p=extraction(row,edges,faces,285000,575958)
    local=element.local_matrices(np.eye(4,3)[row]*1e-6,frequency_hz=60e9,
        epsilon_F_m=8.8541878188e-12,mu_H_m=1.25663706127e-6,conductivity_S_m=5.8e7)
    old=topology._csr(sparse.csr_matrix(local['integer_curl'])@p)
    new=topology._csr(topology._compact_integer_curl(local['integer_curl'],p))
    assert old.shape==new.shape
    for name in ('data','indices','indptr'):
        assert np.array_equal(getattr(old,name),getattr(new,name))


def test_compact_integer_curl_int64_extent_has_no_global_width_product(monkeypatch):
    columns=2**33+101;used=np.arange(columns-20,columns,dtype=np.int64)
    p=sparse.csr_matrix((np.ones(20,np.int64),used,np.arange(21,dtype=np.int64)),shape=(20,columns))
    original=sparse.csr_matrix._matmul_sparse;seen=[]
    def product(a,b):
        seen.append((a.shape,b.shape));assert b.shape[1]==20
        return original(a,b)
    monkeypatch.setattr(sparse.csr_matrix,'_matmul_sparse',product)
    curl=np.arange(240,dtype=np.int64).reshape(12,20)-120
    result=topology._csr(topology._compact_integer_curl(curl,p))
    assert seen==[((12,20),(20,20))]
    assert np.array_equal(result.indices,used[np.nonzero(curl)[1]])
    assert np.array_equal(result.data,curl[np.nonzero(curl)])
