import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_maxwell60 as candidate
from metaclaw_solvers.rfic_inverse import fem_nedelec2_60 as element
from metaclaw_solvers.rfic_inverse import fem_nedelec2_hybrid60 as hybrid
from metaclaw_solvers.rfic_inverse import fem_nedelec2_topology60 as topology


def patch():
    v=np.asarray(element.VERTICES,float)*1e-6
    nodes=np.vstack((v,v+[3e-6,0,0]));tets=np.arange(8,dtype=np.int64).reshape(2,4)
    caps={'left':np.array([[0,1,2]],np.int64),'right':np.array([[4,5,6]],np.int64)}
    return nodes,tets,caps


@pytest.mark.parametrize('flags',[(False,False),(True,False),(True,True)])
def test_cap_pilot_equals_independent_full_nedelec_trace_restriction(flags):
    nodes,tets,caps=patch()
    plan=hybrid.plan_space(tets,node_count=8,enriched_cells=np.asarray(flags,bool),memory_budget_bytes=2**30)
    free=hybrid.cap_free_electric(plan,caps,memory_budget_bytes=2**30)
    original=topology.assemble_tiny(nodes,tets,frequency_hz=60e9,
        epsilon_F_m=np.full(2,8.85e-12),mu_H_m=np.full(2,1.25e-6),
        conductivity_S_m=np.full(2,2.),cap_faces=caps,memory_budget_bytes=2**30)
    independently_constrained=set()
    for ids in original.cap_global_dofs.values():
        independently_constrained.update(plan.embedding_times6[ids].indices.tolist())
    assert free.tolist()==[i for i in range(plan.electric_size) if i not in independently_constrained]
    assert not free.flags.writeable
    assembled=hybrid.assemble_hybrid(nodes,tets,plan,frequency_hz=60e9,
        epsilon_F_m=np.full(2,8.85e-12),mu_H_m=np.full(2,1.25e-6),conductivity_S_m=np.full(2,2.),
        cap_faces=caps,policy=hybrid.HybridAssemblyPolicy(2,100,200,2**30,10))
    np.testing.assert_array_equal(assembled.free_electric,free)


@pytest.mark.parametrize('change',['duplicate','missing','touching','overlap','budget'])
def test_cap_preflight_cannot_merge_missing_or_dependent_contacts(change):
    _,tets,caps=patch()
    plan=hybrid.plan_space(tets,node_count=8,enriched_cells=np.ones(2,bool),memory_budget_bytes=2**30)
    budget=2**30
    if change=='duplicate':caps['left']=np.vstack((caps['left'],caps['left']))
    if change=='missing':caps['left']=np.array([[0,1,4]],np.int64)
    if change=='touching':caps['third']=np.array([[0,1,3]],np.int64)
    if change=='overlap':caps['third']=caps['left'].copy()
    if change=='budget':budget=1
    with pytest.raises((ValueError,MemoryError)):
        hybrid.cap_free_electric(plan,caps,memory_budget_bytes=budget)


@pytest.mark.parametrize('sign',[-1.,1.])
def test_signed_width_current_chart_survives_geometry_transport(sign):
    origin=np.array([143.,85.,4.])*1e-6
    u=np.array([0.,16.5e-6,0.]);v=np.array([sign*2.3e-6,0.,0.])
    corners=np.array([origin,origin+u,origin+u+v,origin+v])
    faces=np.array([[0,1,2],[0,2,3]],np.int64)
    definitions=candidate.source_definitions([dict(id='C__E',corners_m=corners)],['C__E'],
        {'source:C__E':dict(triangles=faces)})
    d=definitions['C__E']
    assert d['width_m']==np.linalg.norm(corners[1]-corners[0])
    np.testing.assert_array_equal(d['unit_tangent'],v/np.linalg.norm(v))
    total=np.zeros(3)
    for tri in faces:
        points=corners[tri]
        observed=element.chart_triangle_current(points,unit_tangent=d['unit_tangent'],
            width_m=d['width_m'],canonical_corners_m=d['canonical_corners_m'])
        # Push the density integral independently into physical coordinates.
        total+=(points[1:]-points[0]).T@observed['reference_current_density']/2
    np.testing.assert_allclose(total,v,rtol=1e-13,atol=1e-20)


@pytest.mark.parametrize('change',['duplicate','not_rectangle','missing'])
def test_source_chart_rejects_incomplete_or_changed_geometry(change):
    c=np.array([[0.,0,0],[2.,0,0],[2.,3.,0],[0,3.,0]])*1e-6
    records=[dict(id='P',corners_m=c)];faces={'source:P':dict(triangles=np.array([[0,1,2]],np.int64))}
    if change=='duplicate':records*=2
    if change=='not_rectangle':c[2,2]=1e-7
    if change=='missing':records=[]
    with pytest.raises(ValueError):candidate.source_definitions(records,['P'],faces)


def test_enrichment_keeps_sheet_owners_and_distinguishes_conductor_from_lossy_bulk():
    tets=np.arange(16,dtype=np.int64).reshape(4,4)
    finite={'source:P':dict(triangles=np.array([[0,1,2]],np.int64),owner_cells=np.array([[0,1]],np.int64))}
    sigma=np.array([0.,0.,5.8e7,100.]);metal=np.array([False,False,True,False])
    required,marked,_=candidate._selection(tets,finite,sigma,candidate.SOURCE_CAPS,conductor_cells=metal)
    assert required.tolist()==[0,1] and marked.tolist()==[True,True,False,False]
    required,marked,_=candidate._selection(tets,finite,sigma,candidate.SOURCE_CAPS_CONDUCTORS,conductor_cells=metal)
    assert required.tolist()==[0,1,2] and marked.tolist()==[True,True,True,False]
    finite['source:P']['owner_cells'][0,1]=0
    with pytest.raises(ValueError,match='distinct two-owner'):
        candidate._selection(tets,finite,sigma,candidate.SOURCE_CAPS,conductor_cells=metal)


def test_retained_bound_covers_actual_full_material_arrays_without_old_dimensions():
    nodes,tets,caps=patch();flags=np.array([True,False])
    plan=hybrid.plan_space(tets,node_count=8,enriched_cells=flags,memory_budget_bytes=2**30)
    free=hybrid.cap_free_electric(plan,caps,memory_budget_bytes=2**30)
    policy=hybrid.HybridAssemblyPolicy(2,100,200,2**30,10)
    forecast=hybrid.assembly_workspace(plan,policy,cap_bytes=sum(v.nbytes for v in caps.values()))
    coefficients=dict(epsilon_F_m=np.full(2,8.85e-12),mu_H_m=np.full(2,1.25e-6),sigma_S_m=np.full(2,2.))
    system=hybrid.assemble_hybrid(nodes,tets,plan,frequency_hz=60e9,
        epsilon_F_m=coefficients['epsilon_F_m'],mu_H_m=coefficients['mu_H_m'],
        conductivity_S_m=coefficients['sigma_S_m'],cap_faces=caps,policy=policy)
    exterior=np.array([tuple(sorted(row[list(ids)])) for row in tets for ids in element.FACES],np.int64)
    bound=dict(arrays=dict(nodes_m=nodes,tetrahedra=tets,outer_radiation_triangles=exterior),
        coefficients=coefficients,finite_face_arrays={'cap:'+k:dict(triangles=v) for k,v in caps.items()})
    actual=candidate.retained_output_bound(plan,free,forecast,bound,{'P':dict(faces=exterior[:1])})
    parts=actual['parts_bytes']
    for name,m in [('volume_A',system.operator),('volume_L',system.L),('epsilon_mass',system.permittivity_mass),
        ('sigma_mass',system.conductivity_mass),('integer_curl',system.integer_curl),('inverse_curl_metric',system.inverse_curl_metric)]:
        assert sum(a.nbytes for a in (m.data,m.indices,m.indptr))<parts[name]
    assert actual['total_upper_bytes']==sum(parts.values())
    assert actual['paired_native_states_bytes']==32*system.operator.shape[0]*17+32*17*17
    assert not actual['native_factor_fill_predicted']


def test_candidate_entry_refuses_historical_descriptor_before_geometry_binding(monkeypatch):
    def forbidden(*args,**kw):raise AssertionError('Historical candidate reached mesh binding')
    monkeypatch.setattr(candidate.binding,'bind_candidate_mesh',forbidden)
    with pytest.raises(ValueError,match='new routing family'):
        candidate.prepare_candidate({}, {}, {}, {'member':'old-S1'}, {},enrichment=candidate.SOURCE_CAPS,
            binding_memory_bytes=2**30,memory_budget_bytes=2**30,assembly_timeout_seconds=10,
            checkpoint=lambda:None,pdk_root='irrelevant')
