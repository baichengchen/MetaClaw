from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse import conditional_cad60 as cad
from metaclaw_solvers.rfic_inverse.conditional_material_contacts60 import ROUTING_MEMBER


def test_input_arrangement_and_global_entity_bounds_are_both_finite():
    entries=[dict(dimension=3,bounds_um=[0.,0.,0.,1.,1.,1.]),
        dict(dimension=3,bounds_um=[2.,0.,0.,3.,1.,1.]),
        dict(dimension=2,corners_um=[[0.,0.,.5],[1.,0.,.5],[1.,1.,.5],[0.,1.,.5]])]
    limits=cad.limits_for_member(ROUTING_MEMBER);limits['max_vertices_per_surface']=32
    bound=cad.routing_arrangement_admission(entries,limits)
    assert bound['axis_coordinate_counts']==[4,2,2]
    assert bound['total_support_planes_upper_bound']==13
    assert bound['single_plane_arrangement_vertices_upper_bound']==66
    assert bound['polygon_edge_vertex_ceiling']==66
    limits['max_vertices_per_surface']=67
    with pytest.raises(MemoryError,match='arrangement/global'):
        cad.routing_arrangement_admission(entries,limits)
    assert cad.DEFAULT_LIMITS['max_vertices_per_surface']==256
    assert cad.limits_for_member(ROUTING_MEMBER)['max_vertices_per_surface']==60000


def native_fixture(count=320):
    entities=[(0,tag) for tag in range(1,count+1)]+[(1,tag) for tag in range(1,count+1)]+[(2,1),(3,1)]
    class Model:
        def getBoundary(self,rows,**kw):
            assert rows==[(2,1)] and kw==dict(combined=False,oriented=False,recursive=False)
            return [(1,tag) for tag in range(1,count+1)]
    return Model(),entities,[[[3,1]]]


def test_full_counts_are_retained_before_polygon_or_aggregate_resource_failure():
    model,entities,maps=native_fixture();events=[]
    limit=cad.limits_for_member(ROUTING_MEMBER)
    result=cad._routing_boundary_census(model,entities,maps,limit,event=lambda k,v:events.append((k,v)))
    assert result['maximum_surface_boundary_edges']==320
    assert result['maximum_distinct_edges_per_surface']==320
    assert result['surface_boundary_edge_incidences']==320
    assert result['dimension_counts']=={'0':320,'1':320,'2':1,'3':1}
    assert result['estimated_detailed_readback_workspace_bytes']<2**30
    for name,value in [('max_vertices_per_surface',256),('memory_budget_bytes',1)]:
        failure_limit=dict(limit,**{name:value});events=[]
        with pytest.raises(MemoryError):
            cad._routing_boundary_census(model,entities,maps,failure_limit,event=lambda k,v:events.append((k,v)))
        assert len(events)==1 and events[0][1]['maximum_distinct_edges_per_surface']==320


@pytest.mark.parametrize('defect',['duplicate','negative','wrong_dimension','absent_entity'])
def test_repeated_or_oriented_boundary_cannot_bypass_census(defect):
    model,entities,maps=native_fixture(4);original=model.getBoundary
    def changed(*args,**kwargs):
        rows=original(*args,**kwargs)
        if defect=='duplicate':rows[-1]=rows[0]
        elif defect=='negative':rows[-1]=(1,-4)
        elif defect=='wrong_dimension':rows[-1]=(2,4)
        else:rows[-1]=(1,99)
        return rows
    model.getBoundary=changed;events=[]
    with pytest.raises(ValueError,match='distinct positive'):
        cad._routing_boundary_census(model,entities,maps,cad.limits_for_member(ROUTING_MEMBER),
            event=lambda k,v:events.append(v))
    assert events[0]['invalid_repeated_or_oriented_boundary_rosters']==1
    assert events[0]['surface_boundary_edge_incidences']==4
