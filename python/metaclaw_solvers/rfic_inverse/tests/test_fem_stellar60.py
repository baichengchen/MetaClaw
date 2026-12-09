import itertools
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import fem_stellar60 as s

X=np.asarray([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])

@pytest.mark.parametrize('perm',list(itertools.permutations(range(4))))
def test_signed_permuted_stellar(perm):
    x=X[:4].copy()+[100.,-20,7];t=np.asarray([perm],np.int64)
    a,p=s.subdivide(x,t,np.asarray([7],np.int64),{'select:source':np.asarray([[0,1,2]],np.int64)},memory_budget_bytes=2**30)
    assert np.array_equal(a['nodes_m'][:4],x)
    assert p['new_tetrahedra']==4 and p['new_edges']==10 and p['new_faces']==10
    assert p['uniform_P2_added_electric']==20 and p['uniform_P2_added_auxiliary']==36
    assert p['strict_center_interiority_before_orientation_checked'] is True
    assert p['strict_parent_face_halfspaces_checked']==4
    assert np.all(a['material_ids']==7) and not a['nodes_m'].flags.writeable
    determinants=s.determinants(a['nodes_m'][a['tetrahedra']])[0]
    assert np.allclose(abs(determinants),.25)

def test_shared_face_all_owners_and_unselected_neighbor():
    t=np.asarray([[0,1,2,3],[0,2,1,4]],np.int64)
    a,p=s.subdivide(X.copy(),t,np.asarray([1,2],np.int64),{'select:source':np.asarray([[0,1,2]],np.int64)},memory_budget_bytes=2**30)
    assert p['selected_parents']==2 and p['new_tetrahedra']==8
    b,q=s.subdivide(X.copy(),t,np.asarray([1,2],np.int64),{'select:cap':np.asarray([[0,1,3]],np.int64),'preserve:source':np.asarray([[0,1,2]],np.int64)},memory_budget_bytes=2**30)
    assert q['selected_parents']==1 and q['new_tetrahedra']==5
    assert np.array_equal(b['tetrahedra'][-1],t[-1])

def test_refuse_degenerate_outside_face_and_before_scan(monkeypatch):
    t=np.asarray([[0,1,2,3]],np.int64);m=np.asarray([1],np.int64);r={'select:s':np.asarray([[0,1,2]],np.int64)}
    def fail(*a,**k):raise AssertionError('unadmitted finite scan')
    with monkeypatch.context() as context:
        context.setattr(np,'isfinite',fail)
        with pytest.raises(MemoryError):s.subdivide(X.copy(),t,m,r,memory_budget_bytes=1)
    bad=X.copy();bad[3]=bad[0]
    with pytest.raises(ValueError):s.subdivide(bad,t,m,r,memory_budget_bytes=2**30)
    with pytest.raises(ValueError):s.subdivide(X.copy(),t,m,{'select:s':np.asarray([[1,2,4]],np.int64)},memory_budget_bytes=2**30)

def test_skewed_material_and_centroid_altitude():
    x=X[:4]@np.asarray([[1.,.3,.2],[0,.1,.03],[0,0,2.]])+[-3,4,1]
    t=np.asarray([[0,1,2,3]],np.int64)
    a,p=s.subdivide(x,t,np.asarray([0],np.int64),{'select:s':np.asarray([[0,1,2]],np.int64)},memory_budget_bytes=2**30)
    normal=np.cross(x[1]-x[0],x[2]-x[0]);normal/=np.linalg.norm(normal)
    h=abs(np.dot(x[3]-x[0],normal));child=abs(np.dot(a['nodes_m'][-1]-x[0],normal))
    assert abs(child/h-.25)<1e-14

def test_reject_overlapping_same_side_face_owners():
    x=X.copy();x[4]=[0,0,2]
    t=np.asarray([[0,1,2,3],[0,1,2,4]],np.int64)
    with pytest.raises(ValueError,match='opposite physical sides'):
        s.subdivide(x,t,np.asarray([0,1],np.int64),{'select:s':np.asarray([[0,1,2]],np.int64)},memory_budget_bytes=2**30)


@pytest.mark.parametrize('center',[[.25,.25,-.25],[.5,.5,.5],[.25,.25,0.]])
def test_strict_center_refuses_outside_or_boundary_before_child_flip(center):
    # All face-child volumes can be made positive by swapping child vertices.
    # That alone must never admit an outside or boundary center.
    with pytest.raises(ValueError,match='strictly inside'):
        s._require_strict_interior(X[None,:4],np.asarray([center],np.float64))


def test_strict_center_refuses_arithmetically_unresolved_halfspace():
    with pytest.raises(ValueError,match='strictly inside'):
        s._require_strict_interior(X[None,:4],np.asarray([[.25,.25,np.nextafter(0.,1.)]]))


def test_explicit_material_side_selection_preserves_shared_face_and_other_owner():
    t=np.asarray([[0,1,2,3],[0,2,1,4]],np.int64);materials=np.asarray([11,22],np.int64)
    roster={'preserve:material_interface':np.asarray([[0,1,2]],np.int64)}
    selected=np.asarray([0],np.int64);before=selected.copy()
    a,p=s.subdivide(X.copy(),t,materials,roster,selected_cells=selected,memory_budget_bytes=2**30)
    assert np.array_equal(selected,before) and p['selection_mode']=='explicit_cells'
    assert np.array_equal(a['selected_parents'],[0])
    assert np.array_equal(a['parent_map'],[0,0,0,0,1])
    assert np.array_equal(a['material_ids'],[11,11,11,11,22])
    assert np.array_equal(a['tetrahedra'][-1],t[-1])
    assert p['unchanged_original_faces'] and p['unchanged_outer_faces'] and p['material_inheritance_exact']
    assert p['strict_center_interiority_before_orientation_checked'] and p['independent_interval_volume_check']
    assert p['rosters']['preserve:material_interface']['original_owner_counts']==[0,0,1]
    b,q=s.subdivide(X.copy(),t,materials,{'select:outside':np.asarray([[0,1,3]],np.int64)},memory_budget_bytes=2**30)
    for key in a:assert np.array_equal(a[key],b[key])
    assert q['selection_mode']=='face_owners'


@pytest.mark.parametrize('selected',[
    np.asarray([],np.int64),np.asarray([0,0],np.int64),np.asarray([-1],np.int64),np.asarray([2],np.int64),
    np.asarray([0],np.int32),np.asarray([True],bool),np.asarray([[0]],np.int64),[0],
])
def test_invalid_explicit_cell_selection_refuses_before_topology(selected,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Invalid selector reached topology scan')
    monkeypatch.setattr(s,'_face_topology',forbidden)
    t=np.asarray([[0,1,2,3],[0,2,1,4]],np.int64)
    with pytest.raises(ValueError):
        s.subdivide(X.copy(),t,np.asarray([1,2],np.int64),{'preserve:source':np.asarray([[0,1,2]],np.int64)},
                    selected_cells=selected,memory_budget_bytes=2**30)


def test_explicit_selection_cannot_silently_add_face_owners_or_escape_memory_admission(monkeypatch):
    t=np.asarray([[0,1,2,3],[0,2,1,4]],np.int64);m=np.asarray([1,2],np.int64);ids=np.asarray([0],np.int64)
    with pytest.raises(ValueError,match='cannot mix'):
        s.subdivide(X.copy(),t,m,{'select:source':np.asarray([[0,1,2]],np.int64)},selected_cells=ids,memory_budget_bytes=2**30)
    def forbidden(*args,**kwargs):raise AssertionError('Unadmitted geometry scan')
    monkeypatch.setattr(np,'isfinite',forbidden)
    with pytest.raises(MemoryError):
        s.subdivide(X.copy(),t,m,{'preserve:source':np.asarray([[0,1,2]],np.int64)},selected_cells=ids,memory_budget_bytes=1)
