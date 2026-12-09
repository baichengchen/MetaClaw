"""Physically equivalent model units for three retained tiny STL descriptions.

Only the coordinate representation changes. Original assets and independently
dimensioned mesh/output/RF inputs remain in their declared source units. Native
import fidelity is still measured; this conversion is not an acceptance proof.
"""
from copy import deepcopy
from decimal import Decimal
import math

SCHEMA = 'metaclaw.source-model-unit-conversion/1'
CASES = {'aadcce92f94b':'upper_arm_so101_v1.stl',
         'ecc31eb94e18':'moving_jaw_so101_v1.stl',
         '9874f531b99a':'wrist_roll_follower_so101_v1.stl'}
NODE = 'node_imported_mesh'
PATHS = ['units.length', 'nodes[0].geometry.bounds', 'nodes[0].geometry.audited_world_bounds',
         'nodes[0].geometry.audited_world_bounds_tolerance']


def require(ok, message):
    if not ok:
        raise ValueError('Source model units: ' + message)


def _number(value):
    require(type(value) in (float,int) and math.isfinite(value), 'finite scalar coordinates required')
    return Decimal(str(value))


def lower(simir, selected):
    if selected is None:
        return deepcopy(simir), None
    require(isinstance(selected,dict) and set(selected)=={'source_id','native_length_unit'}
        and selected['source_id'] in CASES and selected['native_length_unit']=='um', 'closed three-source unit selection required')
    require(set(simir)=={'adapter_policy','boundaries','excitations','frames','materials','metadata','nodes',
        'relations','schema','sensors','studies','units'} and simir['units']['length']=='mm'
        and len(simir['nodes'])==1 and not simir['relations'] and not simir['sensors'],
        'one original millimetre mesh with no hidden geometry consumers required')
    binding=simir['metadata']['catalog_binding']
    require(binding['source_path']=='Code/3dsimwebui/assets/so101/'+CASES[selected['source_id']]
        and binding['source_version_ids']==[587], 'retained source identity/version differs')
    require(simir['frames']==[{'id':'world','parent':None,'transform':{'rotation':{'kind':'euler_xyz',
        'value':[0,0,0]},'scale':[1,1,1],'translation':[0,0,0]}}], 'only the original zero identity frame is covered')
    node=simir['nodes'][0];g=node['geometry'];asset=g['asset']
    require(node['id']==NODE and node['frame']=='world' and g['kind']=='imported_asset'
        and set(g)=={'asset','audited_world_bounds','audited_world_bounds_tolerance','bounds','expected_imported_object_types','kind'}
        and set(asset)=={'format','import_options','path'} and asset['format']=='stl'
        and asset['import_options']=={'heal':False,'length_unit':'mm'}
        and g['expected_imported_object_types']==['solid','sheet'], 'original source STL import contract differs')
    require(simir['boundaries']==[{'id':'boundary_open_space','kind':'radiation','properties':{'all_sides':True},'target':'domain'}]
        and len(simir['excitations'])==1, 'original radiation and plane-wave scope required')
    excitation=simir['excitations'][0]
    require(excitation=={'frame':'world','frequency':{'unit':'GHz','value':100.0},'id':'excitation_plane_wave',
        'kind':'plane_wave','polarization':'linear_x','waveform':{'incidence':'front'}}, 'source RF assumptions differ')
    require(len(simir['studies'])==1 and len(simir['materials'])==1
        and simir['materials'][0]['backend_names']=={'ansys_aedt':'pec','hfss':'pec'}, 'single source PEC study required')
    study=simir['studies'][0]
    require(set(study)=={'frequency','id','kind','mesh','outputs','solver_hints','target_nodes'}
        and study['frequency']==excitation['frequency'] and study['id']=='Setup1'
        and study['kind']=='fem_frequency_domain' and study['target_nodes']==[NODE]
        and set(study['mesh'])=={'local_refinements','resolution'}
        and study['mesh']['resolution']=='adaptive' and len(study['mesh']['local_refinements'])==1,
        'closed original study and explicitly dimensioned mesh required')
    mesh=study['mesh']['local_refinements'][0]
    require(set(mesh)=={'id','inside_selection','max_cell_size','maximum_elements','target'}
        and mesh['id']=='mesh_imported_scatterer' and mesh['target']==NODE and mesh['inside_selection'] is True
        and mesh['maximum_elements'] is None and set(mesh['max_cell_size'])=={'unit','value'}
        and mesh['max_cell_size']['unit']=='mm' and _number(mesh['max_cell_size']['value'])>0,
        'source mesh length must retain an explicit millimetre unit')
    require(len(study['outputs'])==1 and study['outputs'][0]['kind']=='near_field'
        and study['outputs'][0]['properties']['canonical_grid']['unit']=='mm',
        'source output grid must retain its explicit millimetre unit')
    bounds=g['audited_world_bounds'];require(set(bounds)=={'lower','upper'}, 'closed source bounds required')
    require(all(isinstance(bounds[k],list) and len(bounds[k])==3 for k in bounds)
        and isinstance(g['bounds'],list) and len(g['bounds'])==3, 'three source axes required')
    coordinates=[_number(v) for side in ('lower','upper') for v in bounds[side]]
    tolerance=_number(g['audited_world_bounds_tolerance'])
    require(0<tolerance<Decimal('0.000001') and max(abs(v) for v in coordinates)<1
        and all(coordinates[i]<coordinates[i+3] for i in range(3)), 'only the original small positive-volume source is covered')
    errors=[]
    def convert(value):
        original=_number(value);result=float(original*1000)
        error=abs(Decimal(str(result))/1000-original)
        require(math.isfinite(result) and error<=tolerance/1000000, 'coordinate representation exceeds the original physical budget')
        errors.append(error);return result
    result=deepcopy(simir);target=result['nodes'][0]['geometry']
    target['audited_world_bounds']={side:[convert(v) for v in bounds[side]] for side in ('lower','upper')}
    target['bounds']=[convert(v) for v in g['bounds']]
    # Round the tolerance toward zero if float serialization would enlarge it.
    converted=convert(g['audited_world_bounds_tolerance'])
    while Decimal(str(converted))/1000>tolerance:
        converted=math.nextafter(converted,0.0)
    require(converted>0, 'positive non-increased physical tolerance required')
    target['audited_world_bounds_tolerance']=converted;result['units']['length']='um'
    proof={'schema':SCHEMA,'source_id':selected['source_id'],'source_model_unit':'mm','native_model_unit':'um',
        'coordinate_factor':{'numerator':1000,'denominator':1},'converted_paths':PATHS,
        'maximum_physical_rounding_error_mm':str(max(errors)),
        'source_bounds_mm':deepcopy(bounds),'native_bounds_um':deepcopy(target['audited_world_bounds']),
        'source_tolerance_mm':str(tolerance),'native_tolerance_um':str(converted),
        'physical_tolerance_increased':False,'source_asset_bytes_modified':False,'source_import_units_modified':False,
        'explicit_mesh_and_grid_units_modified':False,'RF_assumptions_modified':False,
        'source_description_modified':False,'native_geometry_verified':False,'solve_requested':False}
    return result,proof
