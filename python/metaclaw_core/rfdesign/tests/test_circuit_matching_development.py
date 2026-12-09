"""Synthetic portable matching source, not native/PDK or RF evidence."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_cmim_candidates import supplied_cmim
from metaclaw_core.rfdesign.tests.test_circuit_development import development


def supplied_matching_development():
    project,entry=supplied_cmim();baseline=entry['reports'][0];old=development(baseline)
    entry['physical_development']=old;candidate=entry['cmim_candidates'][0];d=deepcopy(old)
    d.update(version=c.MATCHING_DEVELOPMENT_VERSION,artifact_id='synthetic_selected_layout',status='screened_selected_matching',
        ancestor_development_artifact_id=old['artifact_id'],selected_candidate_id=candidate['id'],
        selected_execution_id=candidate['execution_receipt']['ledger_receipt']['id'],source_leaves=deepcopy(candidate['source_leaves']))
    leaves={l['id']:l for l in candidate['source_leaves']}
    for cell in candidate['cmims']:
        name='CQ1' if cell['id']=='XS1_CQ' else 'C12';g=cell['geometry']
        d['masters'][name]=dict(id=name,source_parameters=dict(model='cap_cmim',**cell['model_parameters']),
            polygons=[dict(id=name+'/'+str(i)+'/'+str(j),layer=l['layer'],datatype=l['datatype'],hull_dbu=deepcopy(p['outer_dbu']),holes_dbu=deepcopy(p['holes_dbu']))
                for i,l in enumerate(g['layers']) for j,p in enumerate(l['polygons'])],
            texts=[dict(layer=t['layer'],datatype=t['datatype'],text=t['text'],point_dbu=deepcopy(t['position_dbu'])) for t in g['labels'] for _ in range(t['count'])],
            pins=[dict(terminal=p['name'],layer='TopMetal1' if p['name']=='PLUS' else 'Metal5',gds_layer=p['gds_layer'],datatype=2,
                polygon_dbu=[[round(v/.005) for v in point] for point in p['polygon_um']]) for p in g['terminals']])
        if cell['id']=='XS1_CQ':
            occurrence=next(o for o in d['occurrences'] if o['id']==cell['id']);occurrence['source_leaf']=deepcopy(leaves[cell['id']])
        else:d['occurrences'].append(dict(id=cell['id'],master_id=name,translation_dbu=[3000,0],source_leaf=deepcopy(leaves[cell['id']]),
            ownership='compact_model',connections={'PLUS':'S2_COLLECTOR','MINUS':'RF_OUT'}))
    d['interconnect']=[dict(id=identity,source_kind=kind,polygons=[dict(id=identity+'/mask/0',layer=layer,datatype=0,
        hull_dbu=[[50,100],[100,100],[100,150],[50,150]],holes_dbu=[[[60,110],[60,120],[70,120],[70,110]]])],texts=[])
        for (identity,kind),layer in zip(c.MATCHING_ROUTES.items(),(8,10,67))]
    d['access_terminals']=[dict(id=identity,layer=layer,gds_layer=gds,datatype=2,polygon_dbu=[[50,100],[60,100],[60,110],[50,110]],net=net,is_wave_port=False)
        for identity,(layer,gds,net) in c.MATCHING_ACCESS.items()]
    d['unimplemented_fixture_leaves']=[deepcopy(l) for l in candidate['source_leaves'] if l['id'] not in {o['id'] for o in d['occurrences']}]
    points=[];used=set()
    for o in d['occurrences']:
        master=d['masters'][o['master_id']];offset=o['translation_dbu']
        for p in master['polygons']:
            used.add((p['layer'],p['datatype']));points.extend([[v[i]+offset[i] for i in (0,1)] for ring in [p['hull_dbu'],*p['holes_dbu']] for v in ring])
        for t in master['texts']:used.add((t['layer'],t['datatype']));points.append([t['point_dbu'][i]+offset[i] for i in (0,1)])
        for p in master['pins']:used.add((p['gds_layer'],p['datatype']));points.extend([[v[i]+offset[i] for i in (0,1)] for v in p['polygon_dbu']])
    for route in d['interconnect']:
        for p in route['polygons']:used.add((p['layer'],p['datatype']));points.extend(v for ring in [p['hull_dbu'],*p['holes_dbu']] for v in ring)
    for p in d['access_terminals']:used.add((p['gds_layer'],p['datatype']));points+=p['polygon_dbu']
    d['source_layers']=[dict(layer=l,datatype=t,name=f'GDS {l}/{t}',role='source_mask_unmapped') for l,t in sorted(used)]
    d['bounds_dbu']=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    candidate['physical_development']=d;return project,entry


def test_matching_source_roundtrip_preserves_baseline_and_all_reports():
    project,entry=supplied_matching_development();before=deepcopy(entry)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    reopened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not has_errors(reopened['issues']) and reopened['circuit_diagnostics'][entry['id']]==before
    d=entry['cmim_candidates'][0]['physical_development']
    assert len(d['occurrences'])==11 and len(d['interconnect'])==len(d['access_terminals'])==3
    assert sum(len(d['masters'][o['master_id']]['pins']) for o in d['occurrences'])==24
    assert entry['physical_development']['status']=='placed_unrouted' and bundle['evaluations']==[]


@pytest.mark.parametrize('defect',['execution','candidate','ancestor','revision','baseline_version','native_alias','RF','adopted',
    'old_cq','cq_hole','cq_label','cq_pin','missing_c12','duplicate','moved_original','changed_original_hole','missing_route','route_owner',
    'route_nonfinite','route_foreign','route_empty','route_unknown','missing_face','waveport','face_net','face_layer','face_grid',
    'body','fixture','bounds','layer_roster','parent'])
def test_matching_optional_contract_rejects_independent_mutations(defect):
    project,entry=supplied_matching_development()
    c.validate_entries({entry['id']:entry},project=project)
    d=entry['cmim_candidates'][0]['physical_development']
    if defect=='execution':d['selected_execution_id']='other'
    elif defect=='candidate':d['selected_candidate_id']='other'
    elif defect=='ancestor':d['ancestor_development_artifact_id']='other'
    elif defect=='revision':d['source_binding']['design_revision_id']='rev_9999'
    elif defect=='baseline_version':d['version']=entry['physical_development']['version']
    elif defect=='native_alias':d['native_readback']={}
    elif defect=='RF':d['rf_qualified']=True
    elif defect=='adopted':d['adopted']=True
    elif defect=='old_cq':d['masters']['CQ1']['source_parameters']['w']=5e-6
    elif defect=='cq_hole':d['masters']['CQ1']['polygons'][0]['holes_dbu']=[[[2,2],[2,3],[3,3],[3,2]]]
    elif defect=='cq_label':d['masters']['CQ1']['texts'][0]['text']='other'
    elif defect=='cq_pin':d['masters']['CQ1']['pins'][0]['polygon_dbu'][0][0]+=1
    elif defect=='missing_c12':d['occurrences'].pop()
    elif defect=='duplicate':d['occurrences'][-1]=deepcopy(d['occurrences'][0])
    elif defect=='moved_original':d['occurrences'][0]['translation_dbu'][0]+=1
    elif defect=='changed_original_hole':d['masters']['R1']['polygons'][0]['holes_dbu']=[]
    elif defect=='missing_route':d['interconnect'].pop()
    elif defect=='route_owner':d['interconnect'][0]['source_kind']='output'
    elif defect=='route_nonfinite':d['interconnect'][0]['polygons'][0]['hull_dbu'][0][0]=float('nan')
    elif defect=='route_foreign':d['interconnect'][0]['polygons'][0]['layer']=999
    elif defect=='route_empty':d['interconnect'][0]['polygons']=[]
    elif defect=='route_unknown':d['interconnect'][0]['verified']=True
    elif defect=='missing_face':d['access_terminals'].pop()
    elif defect=='waveport':d['access_terminals'][0]['is_wave_port']=True
    elif defect=='face_net':d['access_terminals'][0]['net']='0'
    elif defect=='face_layer':d['access_terminals'][0]['layer']='Metal1'
    elif defect=='face_grid':d['access_terminals'][0]['polygon_dbu'][0][0]=.5
    elif defect=='body':d['unresolved_body_terminals'].pop()
    elif defect=='fixture':d['unimplemented_fixture_leaves'].pop()
    elif defect=='bounds':d['bounds_dbu'][2]+=1
    elif defect=='layer_roster':d['source_layers'].pop()
    else:d['parent_transform']=[0,0,0]
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)


def test_source_contour_representation_may_change_without_losing_holes_or_text():
    project,entry=supplied_matching_development();d=entry['cmim_candidates'][0]['physical_development']
    for name in ('R1','CQ1','C12'):
        for p in d['masters'][name]['polygons']:
            p['hull_dbu']=list(reversed(p['hull_dbu'][1:]+p['hull_dbu'][:1]))
            p['holes_dbu']=[list(reversed(h)) for h in p['holes_dbu']]
        d['masters'][name]['polygons'].reverse()
    c.validate_entries({entry['id']:entry},project=project)


@pytest.mark.parametrize('master',['CQ1','C12'])
@pytest.mark.parametrize('field,value',[('datatype',0),('layer','Metal1')])
def test_current_cmim_pin_semantic_layer_and_annotation_datatype_are_exact(master,field,value):
    project,entry=supplied_matching_development();c.validate_entries({entry['id']:entry},project=project)
    entry['cmim_candidates'][0]['physical_development']['masters'][master]['pins'][0][field]=value
    with pytest.raises(ValueError,match='finite CMIM pin'):c.validate_entries({entry['id']:entry},project=project)
