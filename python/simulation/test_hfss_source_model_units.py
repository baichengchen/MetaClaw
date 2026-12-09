from copy import deepcopy
from decimal import Decimal
import pytest
from simulation.adapters.hfss_construction import source_model_units as units


def scene(sid='ecc31eb94e18'):
    return {'schema':{'name':'metaclaw.simir','version':'0.1'},'units':{'length':'mm'},
        'adapter_policy':{},'metadata':{'catalog_binding':{'source_path':'Code/3dsimwebui/assets/so101/'+units.CASES[sid],
            'source_version_ids':[587]}},'relations':[],'sensors':[],
        'nodes':[{'id':units.NODE,'frame':'world','geometry':{'kind':'imported_asset',
            'asset':{'format':'stl','path':'original.stl','import_options':{'heal':False,'length_unit':'mm'}},
            'expected_imported_object_types':['solid','sheet'],'bounds':[.13,.02,.06],
            'audited_world_bounds':{'lower':[-.06,0,-.03],'upper':[.07,.02,.03]},
            'audited_world_bounds_tolerance':9.199466649442911e-8}}],
        'frames':[{'id':'world','parent':None,'transform':{'rotation':{'kind':'euler_xyz','value':[0,0,0]},
            'scale':[1,1,1],'translation':[0,0,0]}}],
        'materials':[{'backend_names':{'ansys_aedt':'pec','hfss':'pec'}}],
        'boundaries':[{'id':'boundary_open_space','kind':'radiation','properties':{'all_sides':True},'target':'domain'}],
        'excitations':[{'frame':'world','frequency':{'unit':'GHz','value':100.0},'id':'excitation_plane_wave',
            'kind':'plane_wave','polarization':'linear_x','waveform':{'incidence':'front'}}],
        'studies':[{'frequency':{'unit':'GHz','value':100.0},'id':'Setup1','kind':'fem_frequency_domain',
            'target_nodes':[units.NODE],'solver_hints':{},'mesh':{'resolution':'adaptive','local_refinements':[
                {'id':'mesh_imported_scatterer','target':units.NODE,'inside_selection':True,'maximum_elements':None,
                 'max_cell_size':{'unit':'mm','value':.0092}}]},
            'outputs':[{'kind':'near_field','properties':{'canonical_grid':{'unit':'mm','origin':[1,2,3],'spacing':[.1,.1,.1]}}}]}]}


@pytest.mark.parametrize('sid',list(units.CASES))
def test_only_four_coordinate_fields_change_with_same_physics(sid):
    original=scene(sid);before=deepcopy(original)
    effective,proof=units.lower(original,{'source_id':sid,'native_length_unit':'um'})
    assert original==before and effective['units']['length']=='um'
    old=original['nodes'][0]['geometry'];new=effective['nodes'][0]['geometry']
    for side in ('lower','upper'):
        for a,b in zip(old['audited_world_bounds'][side],new['audited_world_bounds'][side]):
            assert Decimal(str(b))/1000==Decimal(str(a))
    assert Decimal(str(new['audited_world_bounds_tolerance']))/1000<=Decimal(str(old['audited_world_bounds_tolerance']))
    restored=deepcopy(effective);restored['units']['length']='mm'
    for key in ('audited_world_bounds','audited_world_bounds_tolerance','bounds'):restored['nodes'][0]['geometry'][key]=deepcopy(old[key])
    assert restored==original
    assert proof['RF_assumptions_modified'] is False and proof['native_geometry_verified'] is False
    assert proof['physical_tolerance_increased'] is False and proof['converted_paths']==units.PATHS


@pytest.mark.parametrize('bad',['source','version','unit','frame','extra_node','relation','sensor','parameters',
    'asset_unit','heal','frequency','mesh_unit','grid_unit','nan','zero_tolerance','huge','hidden_geometry'])
def test_uncovered_dimension_consumers_or_source_changes_reject(bad):
    value=scene();g=value['nodes'][0]['geometry']
    if bad=='source':value['metadata']['catalog_binding']['source_path']='another.stl'
    elif bad=='version':value['metadata']['catalog_binding']['source_version_ids']=[588]
    elif bad=='unit':value['units']['length']='m'
    elif bad=='frame':value['frames'][0]['transform']['translation'][0]=1
    elif bad=='extra_node':value['nodes'].append(deepcopy(value['nodes'][0]))
    elif bad=='relation':value['relations']=[{'kind':'boolean_subtract'}]
    elif bad=='sensor':value['sensors']=[{'position':[1,2,3]}]
    elif bad=='parameters':value['parameters']=[{'id':'length','value':1}]
    elif bad=='asset_unit':g['asset']['import_options']['length_unit']='um'
    elif bad=='heal':g['asset']['import_options']['heal']=True
    elif bad=='frequency':value['excitations'][0]['frequency']['value']=90
    elif bad=='mesh_unit':value['studies'][0]['mesh']['local_refinements'][0]['max_cell_size'].pop('unit')
    elif bad=='grid_unit':value['studies'][0]['outputs'][0]['properties']['canonical_grid']['unit']='um'
    elif bad=='nan':g['audited_world_bounds']['lower'][0]=float('nan')
    elif bad=='zero_tolerance':g['audited_world_bounds_tolerance']=0
    elif bad=='huge':g['audited_world_bounds']['upper'][0]=10000
    elif bad=='hidden_geometry':g['extra_offset']=[1,2,3]
    with pytest.raises((ValueError,KeyError)):
        units.lower(value,{'source_id':'ecc31eb94e18','native_length_unit':'um'})


def test_ordinary_sources_are_not_transformed():
    original={'arbitrary':'original'};working,proof=units.lower(original,None)
    assert working==original and working is not original and proof is None


@pytest.mark.parametrize('selected',[{'source_id':'unknown','native_length_unit':'um'},
    {'source_id':'ecc31eb94e18','native_length_unit':'nm'},
    {'source_id':'ecc31eb94e18','native_length_unit':'um','relax_tolerance':True}])
def test_closed_selection(selected):
    with pytest.raises(ValueError):units.lower(scene(),selected)
