"""Finite first-order count/workspace profile; no full-layout assembly or solve."""
import itertools
from dataclasses import replace
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.fem_assembly60 import (
    AssemblyPolicy, RefinedAssemblyPolicy, FullS1AssemblyPolicy,
    assemble_mesh_chunked, workspace_plan)
from metaclaw_solvers.rfic_inverse.fem_mixed60 import (
    MixedAssemblyPolicy, RefinedMixedAssemblyPolicy, FullS1MixedAssemblyPolicy,
    assemble_mixed_bounded)


@pytest.mark.parametrize('factory', [FullS1AssemblyPolicy, FullS1MixedAssemblyPolicy])
@pytest.mark.parametrize('index,value', [(0,1300001),(1,230001),(2,2000001),
    (3,32*2**30+1),(3,0),(3,True),(4,1800.1),(4,True),(4,float('nan')),
    (4,np.complex64(1+1j)),(5,4097)])
def test_closed_full_counts_memory_and_time(factory,index,value):
    args=[6,8,19,128*2**20,5,256];args[index]=value
    with pytest.raises(ValueError):factory(*args)


@pytest.mark.parametrize('factory', [AssemblyPolicy,RefinedAssemblyPolicy,
    MixedAssemblyPolicy,RefinedMixedAssemblyPolicy])
def test_prior_policy_does_not_admit_full_candidate(factory):
    with pytest.raises(ValueError):factory(1104872,182903,1288738,32*2**30,900)


def test_actual_count_forecast_includes_original_full_coefficients_and_excludes_factor():
    low=FullS1AssemblyPolicy(1104872,182903,1288738,8*2**30,900)
    high=FullS1AssemblyPolicy(1104872,182903,1288738,16*2**30,900)
    a,b=workspace_plan(1104872,182903,low),workspace_plan(1104872,182903,high)
    assert a['estimated_workspace_bytes']==b['estimated_workspace_bytes']
    assert not a['admitted'] and b['admitted']
    assert not b['factorization_included'] and not b['python_element_object_lists_used']
    assert b['items']['coo_row_column_and_three_values_bytes']==36*1104872*40


def test_full_workspace_refusal_precedes_large_input_conversion():
    class Header:
        def __init__(self,count):self.count=count
        def __len__(self):return self.count
        def __array__(self,*a,**kw):raise AssertionError('Premature input conversion')
    with pytest.raises(MemoryError,match='workspace'):
        assemble_mesh_chunked(Header(182903),Header(1104872),frequency_hz=60e9,
            epsilon_F_m=1.,mu_H_m=1.,conductivity_S_m=1.,
            policy=FullS1AssemblyPolicy(1104872,182903,1288738,8*2**30,900))


def mesh(factory):
    nodes=np.array(list(itertools.product((0.,1.),repeat=3)))
    index={tuple(p):i for i,p in enumerate(nodes)};cells=[]
    for order in itertools.permutations(range(3)):
        p=np.zeros(3);row=[index[tuple(p)]]
        for axis in order:p[axis]=1;row.append(index[tuple(p)])
        cells.append(row)
    return assemble_mesh_chunked(nodes,np.array(cells),frequency_hz=.31,
        epsilon_F_m=np.linspace(.7,1.1,6),mu_H_m=np.linspace(.8,1.2,6),
        conductivity_S_m=np.arange(1.,7.),policy=factory(6,8,19,128*2**20,5))[0]


def test_same_volume_and_mixed_coefficients_under_explicit_full_profile():
    old,new=mesh(AssemblyPolicy),mesh(FullS1AssemblyPolicy)
    def exact(a,b):
        assert a.shape==b.shape
        for key in ('data','indices','indptr'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    for name in ('operator','electric_mass','conduction_mass','curl_matrix'):
        exact(getattr(old,name),getattr(new,name))
    first=assemble_mixed_bounded(old,MixedAssemblyPolicy(6,8,19,128*2**20,5))
    second=assemble_mixed_bounded(new,FullS1MixedAssemblyPolicy(6,8,19,128*2**20,5))
    for name in ('operator','incidence','inverse_curl_metric','material_block'):
        exact(getattr(first,name),getattr(second,name))
    new=replace(new,tetrahedra=np.broadcast_to(new.tetrahedra[0],(1104872,4)))
    with pytest.raises(MemoryError,match='workspace'):
        assemble_mixed_bounded(new,FullS1MixedAssemblyPolicy(1104872,182903,1288738,1,5))
