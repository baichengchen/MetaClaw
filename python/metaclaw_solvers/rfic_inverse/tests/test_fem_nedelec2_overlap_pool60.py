import os,time
import numpy as np
import psutil
import pytest
from metaclaw_solvers.rfic_inverse import fem_nedelec2_overlap_pool60 as pool
from metaclaw_solvers.rfic_inverse import fem_nedelec2_polynomial60 as poly
from metaclaw_solvers.rfic_inverse.fem_nedelec2_60 import MONOMIALS
from metaclaw_solvers.rfic_inverse.paired_csr60 import CompiledPairedCSR

def block(i):
    tet=np.array([[[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]]]);fields={}
    for side in ('left','right'):
        r=dict(method_revision=poly.REVISION,monomials=MONOMIALS,magnetic_basis='barycentric_vertex_order_0_1_2_3')
        for name in poly.FIELDS:
            shape=(1,10 if name=='E' else 4,3,3)
            r[name+'_high']=np.zeros(shape,complex);r[name+'_low']=np.zeros(shape,complex)
            r[name+'_high'][:,:1 if name=='E' else 4]=1+1j
            r[name+'_low'][:,:1 if name=='E' else 4]=(.1 if side=='left' else .2)*2**-54
        fields[side+'_fields']=r
    return dict(pair_ids=np.array([i],np.int64),left_vertices=tet,right_vertices=tet,**fields)

@pytest.mark.parametrize('count',[1,2])
def test_owned_workers_preserve_original_integral_bits_and_order(count):
    library=os.environ.get('METACLAW_PAIRED_CSR_LIBRARY');backend=CompiledPairedCSR(library) if library else None
    expected=[pool.recover_block(block(i),memory_budget_bytes=512*2**20,paired_backend=backend) for i in range(4)]
    cpus=psutil.Process().cpu_affinity()[:count]
    with pool.PairedOverlapPool(worker_cpus=cpus,deadline_monotonic=time.monotonic()+25,memory_budget_bytes=2*2**30,
        paired_library=library,max_inflight=count) as owned:
        actual=list(owned.map(block(i) for i in range(4)))
    assert owned.receipt['reaped'] and not owned.receipt['remaining_owned_pids']
    for a,b in zip(actual,expected):
        assert np.array_equal(a['pair_ids'],b['pair_ids']) and np.array_equal(a['volume_m3'],b['volume_m3'])
        for name in poly.FIELDS:assert np.array_equal(a['field_integrals'][name].view(np.uint64),b['field_integrals'][name].view(np.uint64))

@pytest.mark.parametrize('kind',['ids','vertex','source','bank','foreign'])
def test_closed_pair_block_refuses_corruption(kind):
    b=block(1)
    if kind=='ids':b['pair_ids']=np.array([-1],np.int64)
    if kind=='vertex':b['left_vertices']=b['left_vertices'].astype(np.float32)
    if kind=='source':b['right_fields']['E_high']=b['right_fields']['E_high'][:,:,:,:2]
    if kind=='bank':del b['right_fields']['H_auxiliary_low']
    if kind=='foreign':b['native']=True
    with pytest.raises(ValueError):pool.validate_block(b)
