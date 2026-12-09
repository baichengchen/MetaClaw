from copy import deepcopy
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.conductor_subgrid60 import plan_conductor_partition

AXES=[np.arange(6.)*1e-6 for _ in range(3)]
def box(name='solid',x0=1.,x1=4.):
    return dict(object_id=name,outer_um=[[x0,1.],[x1,1.],[x1,4.],[x0,4.]],holes_um=[],
                z_min_um=1.,thickness_um=3.,conductivity_S_m=5.8e7,relative_permittivity=1.)

def test_independent_three_cell_cube_counts():
    result=plan_conductor_partition(AXES,[box()])
    # Per component: 3 axial intervals * 2*2 fully surrounded nodes.
    assert result['potential_interior_edges']==3*3*2*2
    # Including interface dual supports:3 axial intervals *4*4 nodes/component.
    assert result['mixed_interface_edges']==3*3*4*4-36
    assert result['occupied_conductor_cells']==27
    assert result['electric_unknowns']==3*5*4*4
    assert result['retained_global_edges']==240-36
    assert result['interior_edges_by_volume_component']==[36]
    assert result['physical_geometry_qualified'] is False

def test_adjacent_prisms_remove_no_physical_seam():
    split=plan_conductor_partition(AXES,[box('left',1,2),box('right',2,4)])
    complete=plan_conductor_partition(AXES,[box()])
    np.testing.assert_array_equal(split['classifications'],complete['classifications'])
    assert split['volume_connected_conductor_components']==1

def test_protected_source_or_observation_stays_in_global_system():
    result=plan_conductor_partition(AXES,[box()])
    interior=int(np.flatnonzero(result['classifications']==2)[0])
    kept=plan_conductor_partition(AXES,[box()],protected_edges=[interior])
    assert kept['potential_interior_edges']==35
    assert kept['protected_interior_edges']==1
    assert kept['retained_global_edges']==205
    assert kept['classifications'][interior]==3

def test_one_cell_normal_thickness_has_no_tangential_interior_unknowns():
    body=box();body['thickness_um']=1.
    result=plan_conductor_partition(AXES,[body])
    ex,ey,ez=np.split(result['classifications'],[80,160])
    assert np.count_nonzero(ex==2)==0 and np.count_nonzero(ey==2)==0
    assert np.count_nonzero(ez==2)==4

@pytest.mark.parametrize('kind',['slant','hole','off_grid','duplicate','invalid_protection','memory','cap'])
def test_invalid_partition_refuses(kind):
    body=box();args={};roster=[body]
    if kind=='slant':body['outer_um'][1][1]=1.1
    elif kind=='hole':body['holes_um']=[[[2,2],[3,2],[3,3]]]
    elif kind=='off_grid':body['thickness_um']=2.1
    elif kind=='duplicate':roster.append(deepcopy(body))
    elif kind=='invalid_protection':args['protected_edges']=[241]
    elif kind=='memory':args['memory_budget_bytes']=1
    elif kind=='cap':args['maximum_planning_cells']=124
    with pytest.raises((ValueError,MemoryError)):
        plan_conductor_partition(AXES,roster,**args)
