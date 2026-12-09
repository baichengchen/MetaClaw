"""Source-only second continuation; synthetic geometry, no native assertion."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_interstage_development import supplied_interstage_development


def supplied_second_interstage_development():
    project,entry=supplied_interstage_development();d=entry['cmim_candidates'][0]['physical_development']
    first=d['first_interstage'];v=deepcopy(first)
    v.update(version=c.SECOND_INTERSTAGE_VERSION,artifact_id='synthetic_second_interstage',parent_artifact_id=first['artifact_id'],
        terminal_ids=list(c.SECOND_INTERSTAGE_TERMINALS))
    v['parent_native_binding'].update(geometry_artifact_id=first['artifact_id'],request_id='first_native_request',
        attempt_id='first_native_attempt',nonce='first_native_nonce')
    v['route'].update(id='pa_second_interstage_access',source_kind='second_interstage')
    for p in v['route']['polygons']:
        p['id']='second/'+p['id']
        for ring in [p['hull_dbu'],*p['holes_dbu']]:
            for point in ring:point[0]+=300
    points=[[first['bounds_dbu'][0],first['bounds_dbu'][1]],[first['bounds_dbu'][2],first['bounds_dbu'][3]]]
    for p in v['route']['polygons']:points.extend(q for ring in [p['hull_dbu'],*p['holes_dbu']] for q in ring)
    v['bounds_dbu']=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    d['second_interstage']=v;return project,entry


def test_second_source_roundtrip_preserves_all_prior_views_and_five_nm_geometry():
    project,entry=supplied_second_interstage_development();before=deepcopy(entry)
    c.validate_entries({entry['id']:entry},project=project)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    reopened=rfdesign.reopen_bundle(json.dumps(bundle));assert not has_errors(reopened['issues'])
    assert reopened['circuit_diagnostics'][entry['id']]==before and bundle['evaluations']==[]
    d=entry['cmim_candidates'][0]['physical_development'];second=d.pop('second_interstage')
    assert entry==supplied_interstage_development()[1]
    assert d['dbu_um']==.005 and second['parent_native_binding']['dbu_um']==.001
    assert second['native_connectivity_established'] is False and second['second_interstage_leg_connected'] is False


@pytest.mark.parametrize('defect',['missing_first','parent','artifact','matching_alias','source_revision','native_parent','native_revision',
    'native_grid','native_id','profile','endpoint','owner','route_id','duplicate','old_polygon_id','empty','fraction','layer','hole',
    'bounds','layers','transform','native_success','second_connected','qualified','unknown'])
def test_second_source_rejects_independent_mutations_after_valid_admission(defect):
    project,entry=supplied_second_interstage_development();c.validate_entries({entry['id']:entry},project=project)
    d=entry['cmim_candidates'][0]['physical_development'];v=d['second_interstage'];p=v['route']['polygons'][0]
    if defect=='missing_first':d.pop('first_interstage')
    elif defect=='parent':v['parent_artifact_id']=d['artifact_id']
    elif defect=='artifact':v['artifact_id']=d['first_interstage']['artifact_id']
    elif defect=='matching_alias':v['artifact_id']=d['artifact_id']
    elif defect=='source_revision':v['source_binding']['design_revision_id']='rev_other'
    elif defect=='native_parent':v['parent_native_binding']['geometry_artifact_id']=d['artifact_id']
    elif defect=='native_revision':v['parent_native_binding']['source_revision_id']='rev_other'
    elif defect=='native_grid':v['parent_native_binding']['dbu_um']=.005
    elif defect=='native_id':v['parent_native_binding']['attempt_id']=d['first_interstage']['parent_native_binding']['attempt_id']
    elif defect=='profile':v['parent_native_binding']['profile_id']='foreign'
    elif defect=='endpoint':v['terminal_ids'][1]='pa_ch_00.LS2_LQ.LA'
    elif defect=='owner':v['route']['source_kind']='first_interstage'
    elif defect=='route_id':v['route']['id']='pa_first_interstage_access'
    elif defect=='duplicate':v['route']['polygons'].append(deepcopy(p))
    elif defect=='old_polygon_id':p['id']=d['first_interstage']['route']['polygons'][0]['id']
    elif defect=='empty':v['route']['polygons']=[]
    elif defect=='fraction':p['hull_dbu'][0][0]+=.1
    elif defect=='layer':p['layer']=999
    elif defect=='hole':p['holes_dbu'][0]=[[1,1],[2,2],[3,3]]
    elif defect=='bounds':v['bounds_dbu'][2]+=1
    elif defect=='layers':v['source_layers'].pop()
    elif defect=='transform':v['parent_transform']=[0,0]
    elif defect=='native_success':v['native_connectivity_established']=True
    elif defect=='second_connected':v['second_interstage_leg_connected']=True
    elif defect=='qualified':v['physical_qualified']=True
    else:v['native_readback']={}
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)
