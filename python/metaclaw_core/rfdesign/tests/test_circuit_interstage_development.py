"""Synthetic portable source continuation; no native/PDK or RF assertion."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_matching_development import supplied_matching_development


def supplied_interstage_development():
    project,entry=supplied_matching_development();d=entry['cmim_candidates'][0]['physical_development']
    route=dict(id='pa_first_interstage_access',source_kind='first_interstage',polygons=[dict(id='interstage/synthetic/0',layer=8,datatype=0,
        hull_dbu=[[110,110],[210,110],[210,210],[110,210]],holes_dbu=[[[130,130],[130,150],[150,150],[150,130]]])],texts=[])
    points=[*route['polygons'][0]['hull_dbu'],[d['bounds_dbu'][0],d['bounds_dbu'][1]],[d['bounds_dbu'][2],d['bounds_dbu'][3]]]
    d['first_interstage']=dict(version='selected-first-interstage-source-20261005-v1',artifact_id='synthetic_first_interstage',
        parent_artifact_id=d['artifact_id'],source_binding=deepcopy(d['source_binding']),
        parent_native_binding=dict(request_id='synthetic_matching_request',attempt_id='synthetic_matching_attempt',nonce='synthetic_matching_nonce',
            profile_id='synthetic_profile',source_revision_id=d['source_binding']['design_revision_id'],geometry_artifact_id=d['artifact_id'],
            component_id='pa_ch_00',top_cell='TWO_CE_UNROUTED',dbu_um=.001),
        terminal_ids=['pa_ch_00.XS1_npn13G3.C','pa_ch_00.XC_INT.PLUS'],route=route,source_layers=deepcopy(d['source_layers']),
        bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        coordinate_frame='TWO_CE_BLOCK_LOCAL_DBU',parent_transform=None,verification=deepcopy(c.DEVELOPMENT_VERIFICATION),
        physical_qualified=False,rf_qualified=False,adopted=False,native_connectivity_established=False,second_interstage_leg_connected=False)
    return project,entry


def test_optional_first_interstage_preserves_matching_and_baseline_roundtrip():
    project,entry=supplied_matching_development();c.validate_entries({entry['id']:entry},project=project)
    _,continued=supplied_interstage_development();before=deepcopy(continued)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={continued['id']:continued})
    reopened=rfdesign.reopen_bundle(json.dumps(bundle));assert not has_errors(reopened['issues'])
    assert reopened['circuit_diagnostics'][entry['id']]==before and bundle['evaluations']==[]
    added=continued['cmim_candidates'][0]['physical_development'].pop('first_interstage')
    assert continued==entry and added['route']['polygons'][0]['holes_dbu']


def test_inherited_native_one_nm_grid_is_distinct_from_five_nm_source_display():
    # Actual matching02 extraction request: source_dbu_um=.005, target_dbu_um=.001.
    # Geometry remains in the original source DBU; the native ancestor is a binding only.
    project,entry=supplied_interstage_development();d=entry['cmim_candidates'][0]['physical_development']
    assert d['dbu_um']==.005
    before=deepcopy(d);d['first_interstage']['parent_native_binding']['dbu_um']=.001
    c.validate_entries({entry['id']:entry},project=project)
    before['first_interstage']['parent_native_binding']['dbu_um']=.001
    assert d==before


@pytest.mark.parametrize('wrong_grid',[.005,.002,0,True,float('nan')])
def test_first_interstage_rejects_unreviewed_native_grid_without_rescaling_source(wrong_grid):
    project,entry=supplied_interstage_development();c.validate_entries({entry['id']:entry},project=project)
    d=entry['cmim_candidates'][0]['physical_development'];before=deepcopy(d['first_interstage']['route'])
    d['first_interstage']['parent_native_binding']['dbu_um']=wrong_grid
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)
    assert d['dbu_um']==.005 and d['first_interstage']['route']==before


@pytest.mark.parametrize('defect',['parent','artifact','revision','native_parent','native_revision','native_component','native_grid',
    'native_field','endpoint','route_owner','route_id','duplicate','empty','fractional','nonfinite','hole','layer','texts',
    'bounds','layers','placement','qualified','native_success','second_leg','unknown'])
def test_first_interstage_rejects_independent_mutation_after_positive_admission(defect):
    project,entry=supplied_interstage_development();c.validate_entries({entry['id']:entry},project=project)
    d=entry['cmim_candidates'][0]['physical_development'];v=d['first_interstage'];p=v['route']['polygons'][0]
    if defect=='parent':v['parent_artifact_id']='foreign'
    elif defect=='artifact':v['artifact_id']=d['artifact_id']
    elif defect=='revision':v['source_binding']['design_revision_id']='rev_9999'
    elif defect=='native_parent':v['parent_native_binding']['geometry_artifact_id']='foreign'
    elif defect=='native_revision':v['parent_native_binding']['source_revision_id']='rev_9999'
    elif defect=='native_component':v['parent_native_binding']['component_id']='ch_00'
    elif defect=='native_grid':v['parent_native_binding']['dbu_um']=True
    elif defect=='native_field':v['parent_native_binding']['authenticated']=True
    elif defect=='endpoint':v['terminal_ids'][1]='pa_ch_00.XC_INT.MINUS'
    elif defect=='route_owner':v['route']['source_kind']='output'
    elif defect=='route_id':v['route']['id']='pa_output_cmim_access'
    elif defect=='duplicate':v['route']['polygons'].append(deepcopy(p))
    elif defect=='empty':v['route']['polygons']=[]
    elif defect=='fractional':p['hull_dbu'][0][0]=1.5
    elif defect=='nonfinite':p['hull_dbu'][0][0]=float('inf')
    elif defect=='hole':p['holes_dbu'][0]=[[1,1],[2,2],[3,3]]
    elif defect=='layer':p['layer']=999
    elif defect=='texts':v['route']['texts']=[{'text':'undeclared'}]
    elif defect=='bounds':v['bounds_dbu'][2]+=1
    elif defect=='layers':v['source_layers'].pop()
    elif defect=='placement':v['parent_transform']=[0,0]
    elif defect=='qualified':v['physical_qualified']=True
    elif defect=='native_success':v['native_connectivity_established']=True
    elif defect=='second_leg':v['second_interstage_leg_connected']=True
    else:v['native_readback']={}
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)
