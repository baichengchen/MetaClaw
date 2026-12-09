"""Synthetic controls only; these are not native qualification artifacts."""
from copy import deepcopy
import pytest
from simulation.test_antenna_hfss_copper import compiled
from simulation.adapters.hfss_construction.antenna_evidence import (
    material_scalars, validate_equal_accuracy_native_readback)


def fixture(monkeypatch):
    from metaclaw_core.aedt_edit import modal_sources
    def source_check(value, *args):
        if value != {'fixture_incident_w': 1.}: raise ValueError('fixture source mismatch')
        return {'saved_state': {'values': {'P1:1': [1.,0.]}}}
    monkeypatch.setattr(modal_sources, 'validate_observation', source_check)
    doc = compiled()['simir']; req = doc['metadata']['canonical_design']['request']; scene=req['scene']
    objects = {f'dielectric_{i}': row for i,row in enumerate(scene['dielectrics'])}
    objects.update({f'conductor_{i}':row for i,row in enumerate(scene['conductors'])})
    mats = {m['id']:m for m in scene['materials']}
    def raw(name, er, mu, sigma, loss):
        return ['NAME:'+name,'permittivity:=',str(er),'permeability:=',str(mu),
                'conductivity:=',str(sigma),'dielectric_loss_tangent:=',str(loss)]
    def bounds(b):return [[b[0]*1000,b[2]*1000,b[4]*1000],[b[1]*1000,b[3]*1000,b[5]*1000]]
    geometry = [{'object_names':[name],'model_units':'mm','actual_bounds':bounds(row['bounds_m'])} for name,row in objects.items()]
    geometry.append({'object_names':['port_aperture'],'model_units':'mm','actual_bounds':bounds(scene['ports'][0]['sheet_bounds_m'])})
    assignments=[]
    for name,obj in objects.items():
        m=mats[obj['material_id']]; native='native_'+name
        assignments.append({'assignment':name,'raw_material_readback':'"'+native+'"','native_name':native,
            'raw_solve_inside_readback':'true', 'native_definition_raw':raw(native,m['epsilon_r'],m['mu_r'],
                m['loss'].get('sigma_s_m',0),m['loss'].get('tan_delta',0))})
    pid={'process_id':456,'creation_time':1234.,'executable':r'C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe',
         'parent_process_id':123,'windows_session_id':1,'identity_readable':True}
    padding=scene['boundary']['padding_m']; bs=[o['bounds_m'] for o in objects.values()]
    bbox=[(min(b[2*i] for b in bs)-padding)*1000 for i in range(3)]+[(max(b[2*i+1] for b in bs)+padding)*1000 for i in range(3)]
    name='mat_antenna_exterior_vacuum'
    report={'construction':{'model_units':'mm','perfect_boundaries':[],
        'node_object_map':{n['id']:[n['id']] for n in doc['nodes']},
        'open_region_boundaries':[{'native_boundary_type':'Radiation','region_object_name':'Region','region_bounding_box':bbox}]},
        'native_reopen':{'geometry':geometry,'materials':{'assignments':assignments},
            'antenna_power':{'source':{'observation':{'fixture_incident_w':1.}},'exterior':{
                'raw_material':name,'raw_solve_inside':True,'region':'Region','native_definition_raw':raw(name,1,1,0,0)}},
            'antenna_ports':{'model_unit':'mm','native_registry':['P1:1','Lumped Port'],
                'native_flags':{'values':{'Type':'Lumped Port','Num Modes':'1','Impedance':'50ohm','Renorm Imped':'50ohm','Renorm All Modes':True,'Deembed':False}},
                'ordered_endpoints':[{'contact_role':role,'edge_id':i+1,'native_midpoint':[v*1000 for v in p],
                    'saved_coordinates':[v*1000 for v in p]} for i,(role,p) in enumerate(zip(('signal','reference'),scene['ports'][0]['integration_line_m']))]}},
        'process_ownership':{'process':pid,'runner_process_id':123,'baseline_aedt_processes':[]},
        'release_desktop':{'post_grpc_listeners':[],'post_aedt_processes':[],
            'owned_process_states':[{'process_id':456,'creation_time':1234.,'state':'exited'}]}}
    result={'scene':scene,'candidate':req['candidate'],'frequencies_hz':[60e9]}
    return scene,report,result,doc


def test_actual_readback_values_drive_sections_not_verified_booleans(monkeypatch):
    scene,report,result,doc=fixture(monkeypatch)
    output=validate_equal_accuracy_native_readback(scene,report,result,source_capture=doc)
    assert output['verified_sections']==['geometry','materials','conductors','port','source_normalization']
    assert output['limitations']


@pytest.mark.parametrize('mutation',['geometry','dielectric','copper','vacuum','port','source','capture','release'])
def test_claimed_success_cannot_mask_native_discrepancy(monkeypatch,mutation):
    scene,report,result,doc=fixture(monkeypatch); report['verified']=True
    native=report['native_reopen']
    if mutation=='geometry':native['geometry'][0]['actual_bounds'][0][0]+=.01
    elif mutation=='dielectric':native['materials']['assignments'][0]['native_definition_raw'][2]='4.4'
    elif mutation=='copper':native['materials']['assignments'][1]['raw_solve_inside_readback']='false'
    elif mutation=='vacuum':native['antenna_power']['exterior']['native_definition_raw'][2]='1.0006'
    elif mutation=='port':native['antenna_ports']['native_flags']['values']['Deembed']=True
    elif mutation=='source':native['antenna_power']['source']['observation']['fixture_incident_w']=2.
    elif mutation=='capture':doc=deepcopy(doc);doc['metadata']['canonical_design']['request']['candidate']['id']='other'
    else:report['release_desktop']['owned_process_states'][0]['state']='running'
    with pytest.raises(ValueError):validate_equal_accuracy_native_readback(scene,report,result,source_capture=doc)


def test_material_modifiers_are_not_constant_scalar_evidence():
    with pytest.raises(ValueError):material_scalars(['NAME:Cu',['NAME:ModifierData']], 'Cu')
