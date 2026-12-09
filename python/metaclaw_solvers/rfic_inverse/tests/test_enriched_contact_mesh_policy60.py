from copy import deepcopy
import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.contact_fixture60 import fixture_scene
from metaclaw_solvers.rfic_inverse import contact_mesh_policy60 as old
from metaclaw_solvers.rfic_inverse import enriched_contact_mesh_policy60 as new


def test_exact_gap_center_refinement_and_original_geometry():
    scene=fixture_scene();before=deepcopy(scene)
    result=new.evaluate(scene,new.policy(),[[-2,0,-.25],[2,0,.125]])
    assert np.array_equal(result['distance_copper_um'],[.25,.625])
    assert np.array_equal(result['copper_only_h_um'],[.125,.3125])
    assert np.all(result['h_um']==1/24)
    assert scene==before and result['physical_qualification'] is False


def test_complete_sources_ribbons_cap_edges_and_both_normal_sides():
    scene=fixture_scene();points=[]
    for body in old.targets(scene)['source']:
        b=np.array(body['bounds_um']);points.extend([b[:3],b[3:],(b[:3]+b[3:])/2])
    assert np.all(new.evaluate(scene,new.policy(),np.asarray(points))['h_um']==1/24)
    for port in scene['ports']:
        center=np.array(port['corners_um']).mean(axis=0)
        for dx in [-.0625,0,.0625]:
            point=center.copy();point[0]+=dx
            assert new.evaluate(scene,new.policy(),[point.tolist()])['h_um'][0]==1/24


def test_independent_rectangle_distance_and_fixed_growth():
    # P2 sheet at x=2; outside its positive-normal halo, no nearby Cu wins.
    scene=fixture_scene();points=[[2+d,0,.125] for d in [0,.0625,.125,.25]]
    got=new.evaluate(scene,new.policy(),points)
    assert np.allclose(got['distance_source_um'],[0,.0625,.125,.25],rtol=0,atol=0)
    assert np.allclose(got['h_um'],[1/24,1/24,1/24+.03125,1/24+.09375],rtol=0,atol=1e-16)


def test_far_vacuum_and_untouched_copper_target():
    scene=fixture_scene();points=[[-3,-1.5,-1.5],[3,1.5,2],[0,0,.5]]
    result=new.evaluate(scene,new.policy(),points)
    assert np.array_equal(result['h_um'],[.375,.375,.125])
    assert new.gmsh_options(new.policy())['Mesh.MeshSizeMin']==1/24
    assert new.policy()['maximum_tetrahedra']==150000 and new.policy()['maximum_edges']==250000


def test_emitted_expression_agrees_at_fixed_roster_without_gmsh():
    scene=fixture_scene();expr=new.gmsh_expression(scene,new.policy()).replace('^','**')
    points=[[-3,-1.5,-1.5],[3,1.5,2],[-2,0,-.25],[2,0,.125],[2.125,0,.125],[0,0,.5],[-1.6,.7,.3]]
    got=new.evaluate(scene,new.policy(),points)['h_um']
    for point,expected in zip(points,got):
        value=eval(expr,{'__builtins__':{},'Min':min,'Max':max,'Sqrt':math.sqrt},dict(zip('xyz',point)))
        assert abs(value-expected)<2e-16


def test_growth_lipschitz_and_caller_immutability():
    rng=np.random.default_rng(2512);points=rng.uniform([-2.8,-1.3,-1.3],[2.8,1.3,1.8],(100,3));copy=points.copy()
    scene=fixture_scene();before=deepcopy(scene);p=new.policy();before_p=deepcopy(p)
    a=new.evaluate(scene,p,points)['h_um'];b=new.evaluate(scene,p,points+[.003,-.004,.012])['h_um']
    assert np.all(abs(a-b)<=.5*.013+2e-15)
    assert np.array_equal(copy,points) and before==scene and before_p==p
    assert np.all(a>=1/24) and np.all(a<=.375)


@pytest.mark.parametrize('key,value',[('source_h_um',.05),('copper_h_um',.0625),('maximum_h_um',.25),('maximum_tetrahedra',150001),('physical_qualification',1)])
def test_policy_mutation_refused(key,value):
    p=new.policy();p[key]=value
    with pytest.raises(ValueError):new.evaluate(fixture_scene(),p,[[0,0,0]])


@pytest.mark.parametrize('bad',[np.zeros((131073,3)),np.zeros((3,2)),np.zeros((2,3),complex),[[float('inf'),0,0]],[[4,0,0]],[[True,False,True]]])
def test_invalid_coordinates_refused(bad):
    with pytest.raises(ValueError):new.evaluate(fixture_scene(),new.policy(),bad)


def test_geometry_source_and_material_mutations_refused():
    for change in ['geometry','material','source']:
        scene=fixture_scene()
        if change=='geometry':scene['conductors'][0]['bounds_um'][0]+=.001
        elif change=='material':scene['copper']['conductivity_S_m']+=1
        else:scene['sources']['currents_real_A'][0][0]+=.001
        with pytest.raises(ValueError):new.evaluate(scene,new.policy(),[[0,0,0]])


def test_old_policies_unchanged_and_new_has_no_native_admission():
    assert old.policy(1)['copper_h_um']==.0625 and old.policy(1)['maximum_h_um']==.5
    assert old.policy(1,2)['maximum_h_um']==.25
    assert new.policy()['native_execution_allowed'] is False
    for k in ['geometry_changed','material_changed','current_source_changed','physical_qualification']:
        assert new.policy()[k] is False


def test_fourth_level_changes_only_declared_mesh_target_and_caps():
    original=new.policy();updated=new.refinement_policy()
    assert {k for k in original if original[k]!=updated[k]}=={'name','source_h_um','maximum_tetrahedra','maximum_edges'}
    assert updated['source_h_um']==1/36 and updated['maximum_tetrahedra']==260000 and updated['maximum_edges']==420000
    assert new.gmsh_options(updated)['Mesh.MeshSizeMin']==1/36
    scene=fixture_scene();before=deepcopy(scene);points=[]
    for item in old.targets(scene)['source']:
        b=np.asarray(item['bounds_um']);points.extend([b[:3],b[3:],(b[:3]+b[3:])/2])
    assert np.all(new.evaluate(scene,updated,np.asarray(points))['h_um']==1/36)
    assert scene==before and new.policy()==original
    expr=new.gmsh_expression(scene,updated).replace('^','**')
    for point in ([2.125,0,.125],[-2,0,-.25],[3,1.5,2],[0,0,.5]):
        value=eval(expr,{'__builtins__':{},'Min':min,'Max':max,'Sqrt':math.sqrt},dict(zip('xyz',point)))
        assert abs(value-new.evaluate(scene,updated,[point])['h_um'][0])<2e-16


def test_fourth_level_mutations_and_cross_policy_alias_are_refused():
    scene=fixture_scene()
    for key,value in [('source_h_um',1/35),('name',new.policy()['name']),('source_halo_um',.125),('maximum_edges',420001)]:
        p=new.refinement_policy();p[key]=value
        with pytest.raises(ValueError):new.evaluate(scene,p,[[0,0,0]])
