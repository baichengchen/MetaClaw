import itertools
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.fem_overlap60 import candidate_rows


def cells(origins, sizes):
    base=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    return np.asarray(origins,dtype=float)[:,None,:]+np.asarray(sizes,dtype=float)[:,None,None]*base


def rows(a,b,**kwargs):
    return list(candidate_rows(a,b,max_pairs=kwargs.get('max_pairs',100000),
        memory_budget_bytes=kwargs.get('memory_budget_bytes',32*2**20),checkpoint=kwargs.get('checkpoint')))


@pytest.mark.parametrize('translation',[0.,1e3,-1e3])
def test_all_rows_match_independent_cartesian_bounds_at_mixed_scales(translation):
    rng=np.random.default_rng(87043)
    a=cells(rng.uniform(-1,1,(51,3)),np.geomspace(1e-8,8.,51))+translation
    b=cells(rng.uniform(-1,1,(127,3)),np.geomspace(1e-9,16.,127))+translation
    b=b[rng.permutation(len(b))]
    result=rows(a,b)
    for i,row in result:
        expected=[j for j in range(len(b)) if all(a[i,:,d].max()>b[j,:,d].min()
            and b[j,:,d].max()>a[i,:,d].min() for d in range(3))]
        assert np.array_equal(row,np.asarray(expected,np.int64))


def test_touching_faces_are_not_positive_volume_and_permutations_do_not_matter():
    a=cells([[0,0,0]],[1]);b=cells([[1,0,0],[0,1,0],[0,0,1],[.5,.5,.5]],[1]*4)
    for order in itertools.permutations(range(4)):
        assert np.array_equal(rows(a[:,order],b[:,order])[0][1],[3])


def test_one_large_cell_does_not_hide_tiny_overlaps():
    a=cells([[0,0,0],[1e5,0,0]],[1e-12,1]);b=cells([[0,0,0],[1e5,0,0]],[1e-12,1e6])
    assert [v.tolist() for _,v in rows(a,b)]==[[0],[1]]


def test_cumulative_pairs_are_refused_before_overbudget_row():
    a=cells([[0,0,0]]*2,[1]*2);b=a.copy()
    it=candidate_rows(a,b,max_pairs=3,memory_budget_bytes=32*2**20)
    assert len(next(it)[1])==2
    with pytest.raises(MemoryError,match='pair ceiling'):next(it)


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_original_vertex_refused(bad):
    a=cells([[0,0,0]],[1]);b=a.copy();b[0,0,0]=bad
    with pytest.raises(ValueError,match='finite'):rows(a,b)


@pytest.mark.parametrize('change',['dtype','shape','empty','memory','callback'])
def test_admission_is_closed(change):
    a=cells([[0,0,0]],[1]);b=a.copy();kwargs={}
    if change=='dtype':b=b.astype(np.float32)
    if change=='shape':b=b[:,:3]
    if change=='empty':b=b[:0]
    if change=='memory':kwargs['memory_budget_bytes']=1
    if change=='callback':kwargs['checkpoint']=True
    with pytest.raises((ValueError,MemoryError)):rows(a,b,**kwargs)


def test_checkpoint_interrupts_before_query():
    a=cells([[0,0,0]],[1])
    def stop():raise TimeoutError('fixed deadline')
    with pytest.raises(TimeoutError,match='fixed deadline'):rows(a,a,checkpoint=stop)
