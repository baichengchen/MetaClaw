"""Geometry/plan controls; tests do not execute or qualify a native solver."""
from copy import deepcopy
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.fixture60 import SCHEMA,rectilinear,simple_ring,material_preflight

def fixture():
    return dict(schema=SCHEMA,fixture_id='control',flattened_shapes=[
        dict(object_id='diagonal',layer_id='gds:10:0',outer_um=[[0,0],[2,0],[1,1]],
             holes_um=[],ownership='fixture_access'),
        dict(object_id='compact',layer_id='gds:10:0',outer_um=[[10,10],[11,10],[11,11],[10,11]],
             holes_um=[],ownership='compact_device'),
        dict(object_id='marker',layer_id='gds:10:23',outer_um=[[20,20],[21,20],[21,21],[20,21]],
             holes_um=[],ownership='fixture_access')])

def tech():
    return dict(layers=[dict(gds_layer=10,role='conductor',z_min_um=1.,thickness_um=.5,
        conductivity_S_m=1e7,relative_permittivity=1.)],
        dielectrics=[dict(z_min_um=-2.,thickness_um=3.)])

def test_exact_slanted_polygon_retained_and_not_native_admitted():
    f=fixture();old=deepcopy(f);r=material_preflight(f,tech())
    assert r['prospective_EM_objects'][0]['outer_um']==f['flattened_shapes'][0]['outer_um']
    assert r['nonrectilinear_conductor_counts']=={'gds:10:0':1}
    assert not r['native_supported'] and not r['native_execution_allowed'] and not r['physical_eligibility']
    assert f==old

def test_compact_and_marker_are_not_silently_added_to_passive_material():
    r=material_preflight(fixture(),tech())
    assert len(r['prospective_EM_objects'])==1 and r['compact_owned_shapes']==1
    assert r['unmapped_layer_counts']=={'gds:10:23':1}
    assert r['substrate_extent_um'] is None and r['radiation_domain_um'] is None

def test_source_column_memory_bound_retains_both_complex_state_parts():
    r=material_preflight(fixture(),tech(),source_columns=3)
    x,y,z=r['coordinate_cells_lower_bound']
    n=x*max(0,y-1)*max(0,z-1)+y*max(0,z-1)*max(0,x-1)+z*max(0,x-1)*max(0,y-1)
    assert r['maxwell_unknowns_coordinate_lower_bound']==n
    assert r['complex_high_low_state_bytes_lower_bound']==32*n*3

@pytest.mark.parametrize('value',[0,17,True,1.5])
def test_unbounded_source_roster_rejected(value):
    with pytest.raises(ValueError):material_preflight(fixture(),tech(),source_columns=value)

@pytest.mark.parametrize('points',[[[0,0],[1,0],[1,1],[0,1]],[[0,0],[2,0],[2,1],[1,1],[1,2],[0,2]]])
def test_rectilinear_classification(points):assert rectilinear(points)

def test_invalid_or_slanted_polygon_not_replaced_by_box():
    assert not rectilinear([[0,0],[2,0],[1,1]])
    with pytest.raises(ValueError):rectilinear([[0,0],[1,np.nan],[1,1]])

def test_bad_physical_stack_refused():
    t=tech();t['layers'][0]['conductivity_S_m']=0
    with pytest.raises(ValueError):material_preflight(fixture(),t)

def test_source_ring_intersections_and_keyhole_bridges_not_silently_filled():
    assert simple_ring([[0,0],[2,0],[1,1]])
    assert not simple_ring([[0,0],[2,2],[0,2],[2,0]])
    assert not simple_ring([[0,0],[2,0],[2,2],[0,2],[0,0],[.5,.5],[1,.5],[.5,1],[.5,.5]])
    record=fixture();record['flattened_shapes'][0]['outer_um']=[[0,0],[2,2],[0,2],[2,0]]
    result=material_preflight(record,tech())
    assert result['non_simple_or_hole_bearing_objects']==['diagonal']
    assert result['simple_ring_holes'] is None
