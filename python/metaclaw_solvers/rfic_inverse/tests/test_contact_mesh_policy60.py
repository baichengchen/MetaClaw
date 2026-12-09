from copy import deepcopy
import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.contact_fixture60 import fixture_scene
from metaclaw_solvers.rfic_inverse.contact_mesh_policy60 import evaluate,gmsh_expression,policy,targets


@pytest.mark.parametrize('level',[1,2,3])
def test_complete_sheets_ribbons_and_cap_edges_receive_declared_target(level):
    scene=fixture_scene();p=policy(level);points=[]
    for item in targets(scene)['source']:
        b=np.array(item['bounds_um']);points.extend([b[:3],b[3:],(b[:3]+b[3:])/2])
    value=evaluate(scene,p,np.array(points))
    assert np.all(value['h_um']==p['source_h_um'])
    for port in scene['ports']:
        c=np.array(port['corners_um']);mid=c.mean(axis=0)
        for delta in [-p['source_halo_um'],0,p['source_halo_um']]:
            point=mid.copy();point[0]+=delta
            assert evaluate(scene,p,[point.tolist()])['h_um'][0]==p['source_h_um']


def test_original_P2_center_underresolution_is_explicit_and_geometry_unchanged():
    scene=fixture_scene();before=deepcopy(scene);value=evaluate(scene,policy(1),[[2,0,.125]])
    assert value['distance_copper_um'][0]==.625
    assert value['previous_fine_h_um'][0]==.25
    assert value['h_um'][0]==.0625
    assert scene==before and not policy(1)['geometry_changed']
    assert not policy(1)['current_source_changed'] and not value['physical_qualification']


def test_far_vacuum_remains_capped_and_copper_is_never_coarsened():
    scene=fixture_scene();points=np.array([[-3,-1.5,-1.5],[3,1.5,2],[0,0,.5]])
    for level in [1,2,3]:
        value=evaluate(scene,policy(level),points)
        assert np.all(value['h_um']<=value['previous_fine_h_um'])
        assert value['h_um'][0]==value['h_um'][1]==.5
        assert value['h_um'][2]<=.0625


def test_policy_refinement_and_fixed_growth_are_monotone_and_lipschitz():
    rng=np.random.default_rng(37);points=rng.uniform([-3,-1.5,-1.5],[3,1.5,2],(100,3))
    h=[evaluate(fixture_scene(),policy(level),points)['h_um'] for level in [1,2,3]]
    assert np.all(h[2]<=h[1]) and np.all(h[1]<=h[0])
    shifted=points+np.array([.003,-.004,.012])
    other=evaluate(fixture_scene(),policy(2),shifted)['h_um']
    assert np.all(abs(other-h[1])<=.5*.013+2e-15)


@pytest.mark.parametrize('level',[1,2,3])
def test_emitted_math_expression_matches_independent_point_arithmetic(level):
    scene=fixture_scene();expression=gmsh_expression(scene,policy(level)).replace('^','**')
    points=[[-3,-1.5,-1.5],[2,0,.125],[-1.9,0,-.2],[1.9,.3,.5],[0,0,.5],[2.125,.6,.125]]
    actual=evaluate(scene,policy(level),points)['h_um']
    for point,expected in zip(points,actual):
        observed=eval(expression,{'__builtins__':{},'Min':min,'Max':max,'Sqrt':math.sqrt},dict(zip('xyz',point)))
        assert abs(observed-expected)<2e-16


@pytest.mark.parametrize('bad',[0,4,True,1.0])
def test_undeclared_level_refused(bad):
    with pytest.raises(ValueError):policy(bad)


def test_geometry_or_policy_mutation_cannot_widen_sizing_contract():
    scene=fixture_scene();scene['ports'][0]['corners_um'][0][0]+=.001
    with pytest.raises(ValueError):evaluate(scene,policy(1),[[0,0,0]])
    p=policy(1);p['maximum_tetrahedra']=300001
    with pytest.raises(ValueError):gmsh_expression(fixture_scene(),p)


@pytest.mark.parametrize('vacuum_level,expected',[(0,.5),(1,.375),(2,.25)])
def test_independent_far_vacuum_arm_is_uniform_without_hotspot_selection(vacuum_level,expected):
    scene=fixture_scene();before=deepcopy(scene)
    points=[[-3,-1.5,-1.5],[3,1.5,2],[-3,1.5,2],[3,-1.5,-1.5]]
    p=policy(1,vacuum_level);observed=evaluate(scene,p,points)
    assert np.all(observed['h_um']==expected)
    assert np.all(observed['previous_fine_h_um']==.5)
    expression=gmsh_expression(scene,p).replace('^','**')
    for point in points:
        assert eval(expression,{'__builtins__':{},'Min':min,'Max':max,'Sqrt':math.sqrt},dict(zip('xyz',point)))==expected
    assert scene==before and p['maximum_tetrahedra']==300000 and p['maximum_edges']==500000


@pytest.mark.parametrize('bad',[-1,3,True,.5])
def test_undeclared_far_vacuum_arm_refused(bad):
    with pytest.raises(ValueError):policy(1,bad)
