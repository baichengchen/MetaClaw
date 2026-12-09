from copy import deepcopy
from types import SimpleNamespace as NS
import pytest
from simulation.adapters.hfss_construction import original_cad as c


def rational_circle():
    return dict(poles=[[650.,0.,0.],[650.,650.,0.],[0.,650.,0.],[-650.,650.,0.],
        [-650.,0.,0.],[-650.,-650.,0.],[0.,-650.,0.],[650.,-650.,0.]],
        weights=[1.,.707106781]*4, knots=[0.,90.,180.,270.,360.],
        multiplicities=[2]*5, degree=2, periodic=True, parameters=[0.,360.])


def test_complete_positive_rational_circle_certificate():
    geometry, proof = c.rational_circle_certificate(**rational_circle())
    assert geometry['radius'] == 650. and geometry['axis'] == [0.,0.,1.]
    assert proof['whole_curve_deviation_bound_mm'] < proof['budget_mm'] == .000001
    assert proof['point_sampling_used'] is False


@pytest.mark.parametrize('alter', [
    lambda x:x['poles'][1].__setitem__(0,650.01),
    lambda x:x['weights'].__setitem__(1,.71),
    lambda x:x['weights'].__setitem__(1,-.7),
    lambda x:x['knots'].__setitem__(1,89.),
    lambda x:x.update(degree=3), lambda x:x.update(periodic=False),
    lambda x:x.update(parameters=[0.,180.]), lambda x:x['multiplicities'].__setitem__(1,1),
])
def test_rational_certificate_rejects_bulges_weights_partial_curves_and_unknown_basis(alter):
    value=rational_circle();alter(value)
    with pytest.raises(ValueError):c.rational_circle_certificate(**value)


def test_plane_equation_is_geometric_and_integrated_centroid_remains_diagnostic():
    source={'kind':'PLANE','plane_offset_mm':4100.,'normal':[1.,0.,0.],
        'orientation':0,'integrated_centroid_mm':[4100.,0.,35000.],'wires':[]}
    changed=deepcopy(source);changed['integrated_centroid_mm']=[4100.,.1,35001.]
    assert c.equivalent(source,changed)
    changed['plane_offset_mm']+=.01
    assert not c.equivalent(source,changed)


def geometry():
    edge={'kind':'CIRCLE','radius':650.,'circle_center':[4100.,50.,58560.],
          'axis':[1.,0.,0.],'parameters':[0.,6.283185307179586], 'orientation':0,
          'length':4084.070449666731,'vertices':[[4100.,50.,59210.]]}
    return {'counts':deepcopy(c.COUNTS),'bounds_mm':deepcopy(c.BOUNDS),
            'faces':[{'orientation':0,'normal':[1.,0.,0.],'center':[4100.,50.,58560.],
                      'wires':[{'orientation':0,'edges':[edge]}]}]}


@pytest.mark.parametrize('change',[
    lambda x:x['faces'][0]['wires'][0]['edges'][0].update(radius=651),
    lambda x:x['faces'][0]['wires'].clear(),
    lambda x:x['faces'][0].update(orientation=1),
    lambda x:x['faces'][0].update(normal=[0.,1.,0.]),
    lambda x:x['faces'][0].update(center=[50.,4100.,58560.]),
    lambda x:x['counts'].update(Faces=47),
    lambda x:x['bounds_mm'].__setitem__(5,60.06),
    lambda x:x['faces'][0]['wires'][0]['edges'][0].update(axis=[1.,0.00001,0.]),
    lambda x:x['faces'][0]['wires'][0]['edges'][0].update(parameters=[0.,3.141592653589793]),
])
def test_holes_curves_scale_topology_directions_and_coordinate_order_cannot_change(change):
    source=geometry();observed=deepcopy(source);change(observed)
    assert not c.equivalent(source,observed)


def test_only_entity_order_and_original_coordinate_uncertainty_are_permitted():
    source=geometry();source['faces'].append(deepcopy(source['faces'][0]));source['faces'][1]['center'][0]=4200.
    observed=deepcopy(source);observed['faces'].reverse();observed['faces'][0]['center'][0]+=.0005
    assert c.equivalent(source,observed)
    observed['faces'][0]['center'][0]+=.002
    assert not c.equivalent(source,observed)


@pytest.mark.parametrize('source_unit,native_unit',[('mm','mm'),('m','meter')])
def test_native_export_reads_only_the_selected_body_and_requires_complete_comparison(tmp_path,monkeypatch,source_unit,native_unit):
    folder=tmp_path/'original-cad';folder.mkdir();(folder/'original.stp').write_text('source')
    calls=[]
    def export(name,path,kind,**kwargs):
        calls.append((name,path,kind,kwargs));(folder/(name+kind)).write_text('native');return True
    def compare(reference,candidate,output):
        assert reference==folder/'original.stp' and candidate==folder/'after-reopen.step'
        return {'observed':{'counts':c.COUNTS,'bounds_mm':c.BOUNDS},'verified':True}
    monkeypatch.setattr(c,'compare_isolated',compare)
    result=c.verify_native(NS(modeler=NS(oeditor=NS(GetModelUnits=lambda:native_unit),export_3d_model=export)),{'model_unit':source_unit},['original-body'],tmp_path,'after-reopen')
    assert calls[0][3]=={'assignment_to_export':['original-body']}
    assert result['full_oriented_analytic_boundary_verified'] and result['solve_performed'] is False
    with pytest.raises(ValueError):c.verify_native(NS(modeler=NS(oeditor=NS(GetModelUnits=lambda:native_unit))),{'model_unit':source_unit},['a','b'],tmp_path,'again')


def test_default_does_not_open_cad_or_launch_any_process():
    assert c.prepare_nodes({},None,None,backend=None)=={}
    assert c.verify_reopened(None,[],None)['selected_count']==0
    with pytest.raises(ValueError):c.prepare_nodes({},None,{'source_id':'other'},backend=None)


def unit_scene():
    return {'units':{'length':'mm'},'frames':[{'id':'world','parent':None,'transform':{
        'rotation':{'kind':'euler_xyz','value':[0,0,0]},'scale':[1,1,1],'translation':[0,0,0]}}],
        'nodes':[{'id':c.NODE,'frame':'world','geometry':{'kind':'imported_asset',
            'asset':{'path':'original.stl','format':'stl','import_options':{'heal':False,'length_unit':'mm'}},
            'audited_world_bounds':{'lower':c.BOUNDS[:3],'upper':c.BOUNDS[3:]},
            'bounds':[10000.,2200.,60060.],'audited_world_bounds_tolerance':.06006,
            'expected_imported_object_types':['solid','sheet']}}],
        'studies':[{'frequency':{'unit':'GHz','value':.0024957747086247085},
            'mesh_length':{'unit':'mm','value':6006.},'grid':{'unit':'mm','origin':[-35030.,-31130.,-30030.]}}],
        'relations':[],'sensors':[]}


def test_metre_lowering_changes_only_implicit_units_and_preserves_all_physical_inputs():
    scene=unit_scene();before=deepcopy(scene)
    native,proof=c.lower_model_units(scene,{'source_id':c.IDENTITY,'model_unit':'m'})
    assert scene==before and native['units']['length']=='m'
    assert native['nodes'][0]['geometry']['bounds']==[10.,2.2,60.06]
    assert native['nodes'][0]['geometry']['audited_world_bounds']=={'lower':[-5.,-1.1,0.],'upper':[5.,1.1,60.06]}
    assert native['studies']==scene['studies'] and native['frames']==scene['frames']
    assert native['nodes'][0]['geometry']['asset']==scene['nodes'][0]['geometry']['asset']
    assert proof['physical_scale_changed'] is False and proof['coordinate_factor']=={'numerator':1,'denominator':1000}
    assert c.lower_model_units(scene,None)==(scene,None)


@pytest.mark.parametrize('change',[
    lambda s:s['frames'][0]['transform'].update(translation=[1,0,0]),
    lambda s:s['nodes'][0]['geometry']['audited_world_bounds']['upper'].__setitem__(2,50000.),
    lambda s:s.update(parameters=[{'unknown_length':1}]),
    lambda s:s['nodes'][0]['geometry'].update(offset=1),
    lambda s:s['nodes'][0]['geometry']['asset']['import_options'].update(length_unit='m'),
])
def test_unit_lowering_rejects_unreviewed_implicit_dimensions(change):
    scene=unit_scene();change(scene)
    with pytest.raises(ValueError):c.lower_model_units(scene,{'source_id':c.IDENTITY,'model_unit':'m'})
