from types import SimpleNamespace
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.contact_fixture60 import fixture_scene
from metaclaw_solvers.rfic_inverse.fem_source_current60 import plan_source_faces,observe_source_current


def fixture(port_id='P1'):
    scene=fixture_scene();p=next(p for p in scene['ports'] if p['id']==port_id)
    face=np.array(p['corners_um'],float)*1e-6;center=face.mean(axis=0)
    nodes=np.vstack((face,center+[-.05e-6,0,0],center+[.05e-6,0,0]))
    mesh=SimpleNamespace(nodes_m=nodes,tetrahedra=np.array([[0,1,2,4],[0,2,3,4],[0,1,2,5],[0,2,3,5]],np.int64))
    triangles=np.array([[0,1,2],[0,2,3]],np.int64);materials=np.zeros(4,np.int64)
    return scene,mesh,triangles,materials


@pytest.mark.parametrize('port_id',['P1','P2'])
@pytest.mark.parametrize('reverse',[False,True])
def test_exact_unit_complex_and_negative_currents_independent_of_triangle_winding(port_id,reverse):
    scene,mesh,triangles,materials=fixture(port_id)
    if reverse:triangles=triangles[:,::-1].copy()
    plan=plan_source_faces(mesh,materials,triangles,port_id,scene,memory_budget_bytes=2**20+10000)
    currents=np.array([1,1j,np.exp(1j*np.pi/3)/np.sqrt(2)])
    h=np.zeros((4,3,3),complex);h[:2,1]=-currents/(2*.5e-6);h[2:,1]=currents/(2*.5e-6)
    got=observe_source_current(plan,np.arange(4),h)
    assert np.allclose(got['current_RMS_A'],currents,rtol=3e-16,atol=0)
    negative=observe_source_current(plan,np.arange(4),-h)
    assert np.allclose(negative['current_RMS_A'],-currents,rtol=3e-16,atol=0)
    assert not got['physical_qualification'] and got['no_renormalization_or_fit']


@pytest.mark.parametrize('bad',['missing_side','material','area','duplicate','wrong_plane','overlap','budget','cancel'])
def test_invalid_source_boundary_cannot_be_promoted(bad):
    scene,mesh,triangles,materials=fixture();budget=2**20+10000;callback=None
    if bad=='missing_side':mesh.tetrahedra=mesh.tetrahedra[:2];materials=materials[:2]
    if bad=='material':materials[0]=1
    if bad=='area':triangles=triangles[:1]
    if bad=='duplicate':triangles=np.vstack((triangles,triangles[:1]))
    if bad=='wrong_plane':mesh.nodes_m[:,0]+=.001e-6
    if bad=='overlap':mesh.tetrahedra=np.vstack((mesh.tetrahedra,mesh.tetrahedra[:1]));materials=np.zeros(5,np.int64)
    if bad=='budget':budget=1
    if bad=='cancel':
        def callback():raise InterruptedError('cancel')
    with pytest.raises((ValueError,MemoryError,InterruptedError)):
        plan_source_faces(mesh,materials,triangles,'P1',scene,memory_budget_bytes=budget,checkpoint=callback)


def test_budget_admission_precedes_node_scan(monkeypatch):
    import metaclaw_solvers.rfic_inverse.fem_source_current60 as module
    scene,mesh,triangles,materials=fixture()
    def fail(*args,**kwargs):raise AssertionError('Scan before admission')
    monkeypatch.setattr(module.np,'isfinite',fail)
    with pytest.raises(MemoryError):plan_source_faces(mesh,materials,triangles,'P1',scene,memory_budget_bytes=1)


@pytest.mark.parametrize('bad',['reordered','float','nan','missing'])
def test_observation_requires_exact_named_adjacent_fields(bad):
    scene,mesh,triangles,materials=fixture()
    plan=plan_source_faces(mesh,materials,triangles,'P1',scene,memory_budget_bytes=2**20+10000)
    ids=np.arange(4);h=np.ones((4,3,3),complex)
    if bad=='reordered':ids=ids[::-1]
    if bad=='float':h=h.real.copy()
    if bad=='nan':h[0,0,0]=np.nan
    if bad=='missing':h=h[:3]
    with pytest.raises(ValueError):observe_source_current(plan,ids,h)
