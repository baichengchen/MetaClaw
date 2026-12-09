"""Actual owned-process arithmetic/cleanup controls; no native RF claim."""
from copy import deepcopy
import time

import numpy as np
import psutil
import pytest

from metaclaw_solvers.rfic_inverse import fem_nedelec2_60 as element
from metaclaw_solvers.rfic_inverse import fem_nedelec2_parallel60 as parallel


def block(ids=(4,), sources=17):
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])*1e-6
    local=element.local_matrices(x,frequency_hz=60e9,epsilon_F_m=8.854e-12,
        mu_H_m=1.256637e-6,conductivity_S_m=5.8e7)
    rng=np.random.default_rng(73)
    high=(rng.normal(size=(len(ids),32,sources))+1j*rng.normal(size=(len(ids),32,sources))).astype(complex)
    return dict(cell_ids=np.array(ids,np.int64),locals=[local]*len(ids),high=high,low=high*2**-54)


def pool(count=1,**kwargs):
    return parallel.PairedFieldPool(worker_cpus=psutil.Process().cpu_affinity()[:count],
        deadline_monotonic=time.monotonic()+30,memory_budget_bytes=4*2**30,max_inflight=count,**kwargs)


@pytest.mark.parametrize('count',[1,2])
def test_actual_parallel_complete_pairs_integrals_match_serial_exactly_and_reap(count):
    inputs=[block((8,9)),block((3,)),block((22,23)),block((0,))]
    expected=[parallel.recover_block(v,memory_budget_bytes=parallel.WORKER_BYTES) for v in inputs]
    with pool(count) as p:
        actual=list(p.map(iter(inputs)))
    assert p.receipt['reaped'] and not p.receipt['remaining_owned_pids']
    for a,b in zip(actual,expected):
        assert np.array_equal(a['cell_ids'],b['cell_ids'])
        for name,v in b['polynomial'].items():
            if isinstance(v,np.ndarray):assert np.array_equal(a['polynomial'][name],v)
            else:assert a['polynomial'][name]==v
        for name,v in b['squared_integrals'].items():assert np.array_equal(a['squared_integrals'][name],v)
        assert not a['native_execution'] and not a['physical_qualification']


def test_worker_material_mutation_refuses_and_all_workers_reaped():
    bad=block();bad['locals']=deepcopy(bad['locals']);bad['locals'][0]['mass'][0,0]*=2
    p=pool(2)
    with pytest.raises(RuntimeError,match='binding changed'):
        with p:list(p.map([bad,block((2,))]))
    assert p.receipt['reaped']


def test_retained_numpy_material_scalars_match_serial_and_owned_pool_exactly():
    original=block((8,9),sources=3)
    retained=deepcopy(original)
    for row in retained['locals']:
        for key in ('det_J','volume_m3','epsilon_F_m','mu_H_m','conductivity_S_m'):
            row[key]=np.asarray([row[key]],dtype=np.float64)[0]
    expected=parallel.recover_block(original,memory_budget_bytes=parallel.WORKER_BYTES)
    with pool() as p:
        actual=list(p.map([retained]))[0]
    assert p.receipt['reaped'] and not p.receipt['remaining_owned_pids']
    for name,value in expected['polynomial'].items():
        if isinstance(value,np.ndarray):assert np.array_equal(actual['polynomial'][name],value)
        else:assert actual['polynomial'][name]==value
    for name,value in expected['squared_integrals'].items():
        assert np.array_equal(actual['squared_integrals'][name],value)


@pytest.mark.parametrize('value',[np.str_('unexpected'),np.void(b'x'),np.float64(np.inf),np.complex128(np.nan)])
def test_non_numeric_or_nonfinite_numpy_scalar_rejected_before_dispatch(value):
    item=block();item['locals'][0]['unadmitted']=value
    with pytest.raises(ValueError,match='scalar'):
        parallel.validate_block(item)


def test_consumer_failure_closes_actual_workers():
    p=pool(2)
    with pytest.raises(ValueError,match='consumer'):
        with p:
            for result in p.map([block(),block((5,)),block((6,))]):
                assert result['cell_ids'][0]==4
                raise ValueError('consumer')
    assert p.receipt['reaped']


def test_expired_and_overbudget_policies_never_start():
    cpus=psutil.Process().cpu_affinity()[:1]
    with pytest.raises(ValueError,match='deadline'):
        parallel.PairedFieldPool(worker_cpus=cpus,deadline_monotonic=time.monotonic(),memory_budget_bytes=4*2**30)
    with pytest.raises(MemoryError):
        parallel.PairedFieldPool(worker_cpus=cpus,deadline_monotonic=time.monotonic()+30,memory_budget_bytes=1)


@pytest.mark.parametrize('bad',['shape','ids','large','object','unknown'])
def test_bad_local_blocks_rejected_before_dispatch(bad):
    item=block()
    if bad=='shape':item['high']=item['high'][:,:31]
    elif bad=='ids':item['cell_ids']=np.array([-1],np.int64)
    elif bad=='large':item['locals'][0]['unadmitted']=np.zeros(2**21)
    elif bad=='object':item['locals'][0]['unadmitted']=np.array([{}],object)
    else:item['foreign']='extra'
    with pytest.raises((ValueError,MemoryError)):parallel.validate_block(item)
