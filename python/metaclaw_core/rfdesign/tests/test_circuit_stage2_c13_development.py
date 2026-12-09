"""Two source branches, synthetic contours; no native execution/authentication."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_second_interstage_development import supplied_second_interstage_development


def supplied_stage2_c13_development():
    project,entry=supplied_second_interstage_development();d=entry['cmim_candidates'][0]['physical_development']
    second=d['second_interstage'];v=deepcopy(second)
    v.update(version=c.STAGE2_C13_VERSION,artifact_id='synthetic_stage2_c13',parent_artifact_id=second['artifact_id'],
        terminal_ids=list(c.STAGE2_C13_TERMINALS),c13_branches_connected=False)
    v.pop('second_interstage_leg_connected')
    v['parent_native_binding'].update(geometry_artifact_id=second['artifact_id'],request_id='second_native_request',
        attempt_id='second_native_attempt',nonce='second_native_nonce')
    v['route'].update(id='pa_stage2_c13_branches',source_kind='stage2_c13',polygons=[])
    for branch,dx in [('plus',300),('minus',600)]:
        for source in second['route']['polygons']:
            p=deepcopy(source);p['id']='c13/'+branch+'/'+p['id']
            for ring in [p['hull_dbu'],*p['holes_dbu']]:
                for point in ring:point[0]+=dx
            v['route']['polygons'].append(p)
    points=[[second['bounds_dbu'][0],second['bounds_dbu'][1]],[second['bounds_dbu'][2],second['bounds_dbu'][3]]]
    for p in v['route']['polygons']:points.extend(q for ring in [p['hull_dbu'],*p['holes_dbu']] for q in ring)
    v['bounds_dbu']=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    d['stage2_c13']=v;return project,entry


def test_c13_source_roundtrip_preserves_exact_second_first_matching_and_reports():
    project,entry=supplied_stage2_c13_development();before=deepcopy(entry)
    c.validate_entries({entry['id']:entry},project=project)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    reopened=rfdesign.reopen_bundle(json.dumps(bundle));assert not has_errors(reopened['issues'])
    assert reopened['circuit_diagnostics'][entry['id']]==before and bundle['evaluations']==[]
    d=entry['cmim_candidates'][0]['physical_development'];v=d.pop('stage2_c13')
    assert entry==supplied_second_interstage_development()[1]
    assert d['dbu_um']==.005 and v['parent_native_binding']['dbu_um']==.001
    assert len(v['route']['polygons'])==2 and all(len(p['holes_dbu'])==1 for p in v['route']['polygons'])
    assert not v['native_connectivity_established'] and not v['c13_branches_connected']


@pytest.mark.parametrize('defect',['missing_first','missing_second','parent','artifact','first_alias','source_revision','native_parent',
    'native_revision','native_grid','native_id','profile','endpoint','plate_union','owner','route_id','duplicate','old_polygon_id',
    'empty','fraction','nonfinite','layer','hole','bounds','layers','transform','native_success','connected','qualified','unknown'])
def test_c13_source_rejects_mutations_after_valid_admission(defect):
    project,entry=supplied_stage2_c13_development();c.validate_entries({entry['id']:entry},project=project)
    d=entry['cmim_candidates'][0]['physical_development'];v=d['stage2_c13'];p=v['route']['polygons'][0]
    if defect=='missing_first':d.pop('first_interstage')
    elif defect=='missing_second':d.pop('second_interstage')
    elif defect=='parent':v['parent_artifact_id']=d['artifact_id']
    elif defect=='artifact':v['artifact_id']=d['second_interstage']['artifact_id']
    elif defect=='first_alias':v['artifact_id']=d['first_interstage']['artifact_id']
    elif defect=='source_revision':v['source_binding']['design_revision_id']='rev_other'
    elif defect=='native_parent':v['parent_native_binding']['geometry_artifact_id']=d['artifact_id']
    elif defect=='native_revision':v['parent_native_binding']['source_revision_id']='rev_other'
    elif defect=='native_grid':v['parent_native_binding']['dbu_um']=.005
    elif defect=='native_id':v['parent_native_binding']['attempt_id']=d['second_interstage']['parent_native_binding']['attempt_id']
    elif defect=='profile':v['parent_native_binding']['profile_id']='foreign'
    elif defect=='endpoint':v['terminal_ids'][1]='pa_ch_00.XS1_R1.PLUS0'
    elif defect=='plate_union':v['terminal_ids'][1]=v['terminal_ids'][2]
    elif defect=='owner':v['route']['source_kind']='second_interstage'
    elif defect=='route_id':v['route']['id']='pa_second_interstage_access'
    elif defect=='duplicate':v['route']['polygons'].append(deepcopy(p))
    elif defect=='old_polygon_id':p['id']=d['second_interstage']['route']['polygons'][0]['id']
    elif defect=='empty':v['route']['polygons']=[]
    elif defect=='fraction':p['hull_dbu'][0][0]+=.1
    elif defect=='nonfinite':p['hull_dbu'][0][0]=float('nan')
    elif defect=='layer':p['layer']=999
    elif defect=='hole':p['holes_dbu'][0]=[[1,1],[2,2],[3,3]]
    elif defect=='bounds':v['bounds_dbu'][2]+=1
    elif defect=='layers':v['source_layers'].pop()
    elif defect=='transform':v['parent_transform']=[0,0]
    elif defect=='native_success':v['native_connectivity_established']=True
    elif defect=='connected':v['c13_branches_connected']=True
    elif defect=='qualified':v['physical_qualified']=True
    else:v['native_readback']={}
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)
