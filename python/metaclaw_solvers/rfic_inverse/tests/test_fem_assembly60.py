"""Independent reference equivalence for source-only chunked assembly."""
import itertools
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.fem_assembly60 import AssemblyPolicy, assemble_mesh_chunked, workspace_plan
from metaclaw_solvers.rfic_inverse.fem_maxwell60 import assemble_mesh, sheet_port_load, fields, local_material_delta


def mesh():
    nodes=np.array(list(itertools.product([0.,.5,1.],repeat=3)))
    lookup={tuple(point):index for index,point in enumerate(nodes)}
    cells=[]
    for start in itertools.product([0.,.5],repeat=3):
        for order in itertools.permutations(range(3)):
            point=np.array(start);row=[lookup[tuple(point)]]
            for axis in order:
                point[axis]+=.5;row.append(lookup[tuple(point)])
            cells.append(row)
    return nodes,np.array(cells)


def parameters(n):
    return dict(frequency_hz=.31,epsilon_F_m=np.linspace(.7,1.1,n),
                mu_H_m=np.linspace(1.3,1.5,n),conductivity_S_m=np.linspace(1,4,n),loss_tangent=.02)


@pytest.mark.parametrize('chunk',[1,7,64])
def test_chunked_K_full_mass_and_operator_match_independent_reference(chunk):
    nodes,cells=mesh();args=parameters(len(cells))
    reference=assemble_mesh(nodes,cells,**args)
    actual,report=assemble_mesh_chunked(nodes,cells,**args,
        policy=AssemblyPolicy(100,100,500,128*1024**2,10,chunk))
    assert np.array_equal(actual.edges,reference.edges)
    assert np.array_equal(actual.element_signs,reference.element_signs)
    for name in ('operator','electric_mass','conduction_mass','curl_matrix'):
        a=getattr(actual,name).toarray();b=getattr(reference,name).toarray()
        assert np.linalg.norm(a-b)/np.linalg.norm(b)<1e-15
    assert all(actual.face_owners[key]==reference.face_owners[key] for key in reference.face_owners)
    assert dict(actual.face_owners.items())==reference.face_owners
    assert report['retained_array_bytes']<report['workspace_plan']['estimated_workspace_bytes']
    assert report['native_Maxwell_executed'] is False
    assert report['phases'][-1]['phase']=='completed'


def test_compact_lazy_elements_preserve_exact_sheet_fields_and_material_updates():
    nodes,cells=mesh();args=parameters(len(cells))
    a=assemble_mesh(nodes,cells,**args)
    b,_=assemble_mesh_chunked(nodes,cells,**args,policy=AssemblyPolicy(100,100,500,128*1024**2,10,7))
    faces=[list(face) for face in a.face_owners if np.all(a.nodes_m[list(face),0]==0)]
    corners=[[0,0,0],[0,1,0],[0,1,1],[0,0,1]]
    assert np.allclose(sheet_port_load(a,face_nodes=faces,corners_m=corners),sheet_port_load(b,face_nodes=faces,corners_m=corners))
    rng=np.random.default_rng(451);u=rng.normal(size=(len(a.free_edges),2))+1j*rng.normal(size=(len(a.free_edges),2))
    ids=np.array([0,10,20]);points=np.full((3,4),.25)
    for key in ('E_V_m','H_A_m'):
        assert np.array_equal(fields(a,u,ids,points)[key],fields(b,u,ids,points)[key])
    for key in ('indices','delta'):
        assert np.array_equal(local_material_delta(a,12,epsilon_F_m=.8,mu_H_m=1.2,conductivity_S_m=3)[key],
                              local_material_delta(b,12,epsilon_F_m=.8,mu_H_m=1.2,conductivity_S_m=3)[key])


def test_explicit_PEC_reduction_matches_reference_and_does_not_delete_copper():
    nodes,cells=mesh();args=parameters(len(cells));pec=[[0,1],[0,3]]
    a=assemble_mesh(nodes,cells,**args,pec_edges=pec)
    b,_=assemble_mesh_chunked(nodes,cells,**args,pec_edges=pec,policy=AssemblyPolicy(100,100,500,128*1024**2,10))
    assert np.array_equal(a.free_edges,b.free_edges)
    assert np.allclose(a.operator.toarray(),b.operator.toarray(),rtol=3e-15,atol=1e-15)


@pytest.mark.parametrize('failure',['count','workspace','edges','cancellation','same_side'])
def test_chunked_source_admission_and_cancellation_fail_closed(failure):
    nodes,cells=mesh();args=parameters(len(cells));check=None
    policy=AssemblyPolicy(100,100,500,128*1024**2,10)
    if failure=='count':policy=AssemblyPolicy(1,100,500,128*1024**2,10)
    if failure=='workspace':policy=AssemblyPolicy(100,100,500,1024,10)
    if failure=='edges':policy=AssemblyPolicy(100,100,1,128*1024**2,10)
    if failure=='cancellation':
        def check():raise InterruptedError('stop')
    if failure=='same_side':
        nodes=np.array([[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1],[.1,.1,.5]])
        cells=np.array([[0,1,2,3],[0,1,2,4]]);args=parameters(2)
    with pytest.raises((ValueError,MemoryError,InterruptedError)):
        assemble_mesh_chunked(nodes,cells,**args,policy=policy,checkpoint=check)


def test_policy_keeps_mesh_cap_and_reports_factor_storage_exclusion():
    with pytest.raises(ValueError):AssemblyPolicy(200001,100,500,128*1024**2,10)
    report=workspace_plan(42458,7196,AssemblyPolicy(42458,7196,50215,2*1024**3,60))
    assert report['admitted'] and report['factorization_included'] is False
    assert report['python_element_object_lists_used'] is False
