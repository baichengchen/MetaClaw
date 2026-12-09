"""No-launch controls for exact tilted port lowering and native API readback."""
from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.hfss60 import planar_rectangle
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.tests.test_hfss60 import scene, build


def tilted_scene():
    value=scene()
    negative=np.array([0.,-1.,.25]); positive=np.array([10.,1.,.75])
    side=np.array([-.04,.2,0.])
    vertices=np.array([negative-side/2,positive-side/2,positive+side/2,negative+side/2])
    normal=np.cross(positive-negative,side);normal/=np.linalg.norm(normal)
    value['ports'][0].update(aperture_um=vertices.tolist(),integration_line_um=[negative.tolist(),positive.tolist()],
        reference_plane={'origin_um':negative.tolist(),'normal':normal.tolist()})
    return value


def apply_frame(point, frame):
    result=np.array(point,float)
    for axis,angle in enumerate(frame['transform']['rotation']['value']):
        c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle));x,y,z=result
        result=np.array(([x,c*y-s*z,s*y+c*z],[c*x+s*z,y,-s*x+c*z],[c*x-s*y,s*x+c*y,z])[axis])
    return result+frame['transform']['translation']


def test_tilted_aperture_is_exact_rigid_rectangle_not_bounding_plane():
    physical=tilted_scene();lowered=build(physical)
    simir=lowered['simir'];node=next(n for n in simir['nodes'] if n['id']=='port_aperture_0')
    frame=next(f for f in simir['frames'] if f['id']==node['frame'])
    w,h=node['geometry']['parameters']['size']
    actual=np.array([apply_frame([x,y,0],frame) for x,y in [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]])
    np.testing.assert_allclose(actual,physical['ports'][0]['aperture_um'],rtol=0,atol=1e-12)
    assert simir['excitations'][0]['waveform']['integration_line']=={'start':[0.,-1.,.25],'end':[10.,1.,.75]}


def test_axis_reference_plane_does_not_enlarge_in_plane_rotated_rectangle():
    port=tilted_scene()['ports'][0]
    for point in port['aperture_um']+port['integration_line_um']:point[2]=.5
    port['reference_plane']={'axis':'z','position_um':.5}
    r=planar_rectangle(port['aperture_um'],port['reference_plane'],port['integration_line_um'])
    assert r['legacy_axis'] is None
    assert np.prod(r['size_um'])==pytest.approx(2.08)


def test_full_aperture_must_fit_domain_even_when_signed_contacts_fit():
    value=scene();port=value['ports'][0]
    port['aperture_um']=[[0,-1,-10],[0,1,-10],[0,1,10],[0,-1,10]]
    with pytest.raises(ValueError,match='aperture escapes'):build(value)


@pytest.mark.parametrize('edge', [[0.,0.,2.],[0.,0.,-2.]])
def test_vertical_first_edge_euler_singularity_keeps_vertices(edge):
    a=np.array(edge);b=np.array([0.,3.,0.]);vertices=np.array([np.zeros(3),a,a+b,b])
    normal=np.cross(a,b);normal/=np.linalg.norm(normal)
    r=planar_rectangle(vertices.tolist(),{'origin_um':[0.,0.,0.],'normal':normal.tolist()},[a.tolist(),b.tolist()])
    frame={'transform':{'rotation':{'value':r['rotation_xyz_deg']},'translation':r['center_um']}}
    w,h=r['size_um'];actual=[apply_frame(p,frame) for p in [(-w/2,-h/2,0),(w/2,-h/2,0),(w/2,h/2,0),(-w/2,h/2,0)]]
    np.testing.assert_allclose(actual,vertices,rtol=0,atol=1e-12)


@pytest.mark.parametrize('defect',['off_plane_line','outside_line','wrong_normal','nonrectangular','crossed'])
def test_tilted_invalid_geometry_refused(defect):
    port=tilted_scene()['ports'][0]
    if defect=='off_plane_line':port['integration_line_um'][0][2]+=.01
    elif defect=='outside_line':port['integration_line_um'][0]=[-5.,-2.,0.]
    elif defect=='wrong_normal':port['reference_plane']['normal']=[0,0,1]
    elif defect=='nonrectangular':port['aperture_um'][2][0]+=.01
    else:port['aperture_um'][1],port['aperture_um'][2]=port['aperture_um'][2],port['aperture_um'][1]
    with pytest.raises(ValueError):planar_rectangle(port['aperture_um'],port['reference_plane'],port['integration_line_um'])


class Editor:
    def __init__(self,vertices,defect=None):self.vertices=np.array(vertices);self.defect=defect
    def GetModelUnits(self):return 'um'
    def GetObjectsInGroup(self,group):assert group=='Sheets';return ['port_aperture_0']
    def GetFaceIDs(self,name):return [10]
    def GetEdgeIDsFromFace(self,face):return [0,1,2,3]
    def GetVertexIDsFromEdge(self,edge):return [edge,(edge+2 if self.defect=='diagonal' else edge+1)%4]
    def GetVertexPosition(self,identity):
        p=self.vertices[identity].copy()
        if self.defect=='vertex' and identity==0:p[2]+=.01
        return p.tolist()
    def GetEdgeLength(self,edge):return float(np.linalg.norm(self.vertices[(edge+1)%4]-self.vertices[edge]))*(1.01 if self.defect=='curved' else 1.)
    def GetFaceArea(self,face):return float(np.linalg.norm(np.cross(self.vertices[1]-self.vertices[0],self.vertices[3]-self.vertices[0])))*(1.01 if self.defect=='area' else 1.)


@pytest.mark.parametrize('defect',[None,'vertex','diagonal','curved','area'])
def test_uncached_reopened_native_readback_checks_full_sheet(defect):
    physical=tilted_scene();simir=build(physical)['simir']
    hfss=SimpleNamespace(modeler=SimpleNamespace(oeditor=Editor(physical['ports'][0]['aperture_um'],defect)))
    if defect:
        with pytest.raises(ValueError):native.verify_geometry(hfss,simir,node_object_map={'port_aperture_0':['port_aperture_0']})
    else:
        result=native.verify_geometry(hfss,simir,node_object_map={'port_aperture_0':['port_aperture_0']})
        assert result['passed'] and not result['electromagnetic_port_calibration_verified']
        assert not result['ports'][0]['native_oriented_normal_verified']
