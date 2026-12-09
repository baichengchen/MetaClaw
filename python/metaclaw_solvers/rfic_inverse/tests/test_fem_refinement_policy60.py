"""Explicit count extension only; no mesher, native solver or large allocation."""
import itertools
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.fem_assembly60 import (
    AssemblyPolicy,RefinedAssemblyPolicy,assemble_mesh_chunked,workspace_plan)
from metaclaw_solvers.rfic_inverse.fem_maxwell60 import sheet_port_load
from metaclaw_solvers.rfic_inverse.fem_mixed60 import (
    MixedAssemblyPolicy,RefinedMixedAssemblyPolicy,assemble_mixed_bounded,
    port_system,project_fields_twofold)


def tiny_mesh(policy):
    nodes=np.array(list(itertools.product([0.,1.],repeat=3)))
    lookup={tuple(point):index for index,point in enumerate(nodes)}
    cells=[]
    for order in itertools.permutations(range(3)):
        point=np.zeros(3);row=[lookup[tuple(point)]]
        for axis in order:
            point[axis]=1;row.append(lookup[tuple(point)])
        cells.append(row)
    return assemble_mesh_chunked(nodes,np.array(cells),frequency_hz=.31,
        epsilon_F_m=np.linspace(.7,1.1,6),mu_H_m=np.linspace(.8,1.2,6),
        conductivity_S_m=np.arange(1.,7.),policy=policy)[0]


def exact_csr(a,b):
    assert a.shape==b.shape
    for field in ['data','indices','indptr']:
        assert np.array_equal(getattr(a,field),getattr(b,field))


@pytest.mark.parametrize('old',[AssemblyPolicy,MixedAssemblyPolicy])
@pytest.mark.parametrize('field,value',[(0,200001),(1,300001),(2,300001)])
def test_original_policy_count_refusals_are_unchanged(old,field,value):
    args=[6,8,19,128*2**20,5.]
    args[field]=value
    with pytest.raises(ValueError):old(*args)


@pytest.mark.parametrize('policy',[RefinedAssemblyPolicy,RefinedMixedAssemblyPolicy])
@pytest.mark.parametrize('field,value',[(0,300001),(1,500001),(2,500001),(0,True),
    (3,0),(3,True),(4,float('nan')),(4,float('inf')),(4,np.complex64(1+1j)),(4,np.bool_(True)),(5,4097)])
def test_refined_policy_never_waives_count_memory_or_time_validation(policy,field,value):
    args=[6,8,19,128*2**20,5.,256]
    args[field]=value
    with pytest.raises(ValueError):policy(*args)


def test_actual_fine_counts_need_explicit_memory_without_allocating_mesh():
    policy=RefinedAssemblyPolicy(259105,42058,301861,2*2**30,240)
    refused=workspace_plan(259105,42058,policy)
    assert refused['estimated_workspace_bytes']==2293982240
    assert refused['admitted'] is False
    admitted=workspace_plan(259105,42058,RefinedAssemblyPolicy(259105,42058,301861,4*2**30,240))
    assert admitted['estimated_workspace_bytes']==refused['estimated_workspace_bytes']
    assert admitted['admitted'] and not admitted['factorization_included']


def test_refined_algorithms_preserve_every_material_mixed_port_and_paired_field_value():
    old=tiny_mesh(AssemblyPolicy(6,8,19,128*2**20,5))
    new=tiny_mesh(RefinedAssemblyPolicy(300000,500000,500000,128*2**20,5))
    for key in ['operator','electric_mass','conduction_mass','curl_matrix']:
        exact_csr(getattr(old,key),getattr(new,key))
    assert dict(old.face_owners.items())==dict(new.face_owners.items())
    prior=assemble_mixed_bounded(old,MixedAssemblyPolicy(6,8,19,128*2**20,5))
    actual=assemble_mixed_bounded(new,RefinedMixedAssemblyPolicy(300000,500000,500000,128*2**20,5))
    for key in ['operator','incidence','inverse_curl_metric','material_block']:
        exact_csr(getattr(prior,key),getattr(actual,key))
    columns=[]
    for x in [0.,1.]:
        faces=[face for face in new.face_owners if np.all(new.nodes_m[list(face),0]==x)]
        columns.append(sheet_port_load(new,face_nodes=faces,corners_m=[[x,0,0],[x,1,0],[x,1,1],[x,0,1]]))
    loads=np.column_stack(columns)
    for key in ['sources','observations']:
        exact_csr(port_system(prior,loads)[key],port_system(actual,loads)[key])
    rng=np.random.default_rng(9981)
    high=rng.normal(size=(prior.operator.shape[0],3))+1j*rng.normal(size=(prior.operator.shape[0],3))
    low=high*2**-56;ids=np.array([0,2,5]);points=np.full((3,4),.25)
    left=project_fields_twofold(prior,high,low,ids,points,memory_budget_bytes=128*2**20)
    right=project_fields_twofold(actual,high,low,ids,points,memory_budget_bytes=128*2**20)
    for key in ['E_V_m','H_A_m']:assert np.array_equal(left[key],right[key])


def test_refined_workspace_and_cancellation_remain_binding():
    with pytest.raises(MemoryError):tiny_mesh(RefinedAssemblyPolicy(300000,500000,500000,1,5))
    mesh=tiny_mesh(RefinedAssemblyPolicy(6,8,19,128*2**20,5))
    with pytest.raises(MemoryError):
        assemble_mixed_bounded(mesh,RefinedMixedAssemblyPolicy(300000,500000,500000,1,5))
    def stop():raise InterruptedError('owned cancellation')
    with pytest.raises(InterruptedError):
        assemble_mixed_bounded(mesh,RefinedMixedAssemblyPolicy(300000,500000,500000,128*2**20,5),checkpoint=stop)
