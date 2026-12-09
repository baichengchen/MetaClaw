"""Synthetic complete source continuation; no native or RF claim."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_stage2_c13_development import supplied_stage2_c13_development


def continuation(parent):
    old=parent['stage2_c13'];stages=[];ancestor=old['artifact_id']
    for i,(kind,cell,terminals) in enumerate(c.CURRENT_ROUTE_STAGES):
        native=deepcopy(old['parent_native_binding']);native.update(geometry_artifact_id=ancestor,
            request_id=f'current_request_{i}',attempt_id=f'current_attempt_{i}',nonce=f'current_nonce_{i}')
        p=deepcopy(old['route']['polygons'][0]);p['id']=cell+'/mask/0'
        if kind=='input_access':p.update(layer=126,datatype=0,hull_dbu=[[100,100],[300,100],[300,200],[100,200]],holes_dbu=[])
        stage=dict(kind=kind,artifact_id='synthetic_'+kind,parent_artifact_id=ancestor,parent_native_binding=native,
            terminal_ids=list(terminals),route=dict(id=cell,source_kind=kind,polygons=[p],texts=[]))
        stages.append(stage);ancestor=stage['artifact_id']
    pin=dict(id='pa_ch_00.input_access.RF_IN',layer='TopMetal1',gds_layer=126,datatype=0,
        polygon_dbu=[[250,110],[290,110],[290,150],[250,150]],net='RF_IN',is_wave_port=False)
    points=[[old['bounds_dbu'][0],old['bounds_dbu'][1]],[old['bounds_dbu'][2],old['bounds_dbu'][3]],*pin['polygon_dbu']]
    for stage in stages:
        for p in stage['route']['polygons']:points.extend(q for r in [p['hull_dbu'],*p['holes_dbu']] for q in r)
    return dict(version=c.CURRENT_ROUTES_VERSION,artifact_id=ancestor,parent_artifact_id=old['artifact_id'],source_binding=deepcopy(parent['source_binding']),
        stages=stages,access_terminals=[pin],source_layers=deepcopy(parent['source_layers']),
        bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        coordinate_frame=parent['coordinate_frame'],parent_transform=None,verification=deepcopy(parent['verification']),
        physical_qualified=False,rf_qualified=False,adopted=False,native_connectivity_established=False,complete_pa_connected=False)


def supplied_current_routes():
    project,entry=supplied_stage2_c13_development();d=entry['cmim_candidates'][0]['physical_development']
    d['current_routes']=continuation(d);return project,entry


def test_current_route_roundtrip_retains_whole08_and_separates_native_grid():
    project,entry=supplied_current_routes();before=deepcopy(entry);c.validate_entries({entry['id']:entry},project=project)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    opened=rfdesign.reopen_bundle(json.dumps(bundle));assert not has_errors(opened['issues'])
    assert opened['circuit_diagnostics'][entry['id']]==before and bundle['evaluations']==[]
    d=entry['cmim_candidates'][0]['physical_development'];v=d.pop('current_routes')
    assert entry==supplied_stage2_c13_development()[1] and len(d['occurrences'])==11 and d['dbu_um']==.005
    assert all(s['parent_native_binding']['dbu_um']==.001 for s in v['stages'])
    assert not v['native_connectivity_established'] and not v['complete_pa_connected']


@pytest.mark.parametrize('change',['missing_prior','missing_stage','order','parent','final','alias','revision','native_parent','native_grid',
    'native_reuse','profile','endpoints','plate_union','owner','duplicate_polygon','old_polygon','hole','nonfinite','layer','text',
    'bounds','face_outside','face_wrong_net','face_wave','face_layer','face_datatype','scope','native_success','complete','unknown'])
def test_current_route_closed_boundary_after_positive(change):
    project,entry=supplied_current_routes();c.validate_entries({entry['id']:entry},project=project)
    d=entry['cmim_candidates'][0]['physical_development'];v=d['current_routes'];s=v['stages'][0];p=s['route']['polygons'][0];pin=v['access_terminals'][0]
    if change=='missing_prior':d.pop('stage2_c13')
    elif change=='missing_stage':v['stages'].pop()
    elif change=='order':v['stages'].reverse()
    elif change=='parent':s['parent_artifact_id']=d['artifact_id']
    elif change=='final':v['artifact_id']=s['artifact_id']
    elif change=='alias':s['artifact_id']=d['first_interstage']['artifact_id']
    elif change=='revision':v['source_binding']['design_revision_id']='foreign'
    elif change=='native_parent':s['parent_native_binding']['geometry_artifact_id']='foreign'
    elif change=='native_grid':s['parent_native_binding']['dbu_um']=.005
    elif change=='native_reuse':v['stages'][2]['parent_native_binding']['attempt_id']=s['parent_native_binding']['attempt_id']
    elif change=='profile':s['parent_native_binding']['profile_id']='foreign'
    elif change=='endpoints':s['terminal_ids'].reverse()
    elif change=='plate_union':v['stages'][2]['terminal_ids'][1]=v['stages'][2]['terminal_ids'][2]
    elif change=='owner':s['route']['source_kind']='stage1_c13'
    elif change=='duplicate_polygon':s['route']['polygons'].append(deepcopy(p))
    elif change=='old_polygon':p['id']=d['stage2_c13']['route']['polygons'][0]['id']
    elif change=='hole':p['holes_dbu']=[[[1,1],[2,2],[3,3]]]
    elif change=='nonfinite':p['hull_dbu'][0][0]=float('nan')
    elif change=='layer':p['layer']=999
    elif change=='text':s['route']['texts']=[dict(text='undeclared')]
    elif change=='bounds':v['bounds_dbu'][2]+=1
    elif change=='face_outside':pin['polygon_dbu'][0][0]=99
    elif change=='face_wrong_net':pin['net']='S1_BASE'
    elif change=='face_wave':pin['is_wave_port']=True
    elif change=='face_layer':pin['layer']='Metal5'
    elif change=='face_datatype':pin['datatype']=2
    elif change=='scope':v['verification']['offline_native_authentication']=True
    elif change=='native_success':v['native_connectivity_established']=True
    elif change=='complete':v['complete_pa_connected']=True
    else:v['native_readback']={}
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)
