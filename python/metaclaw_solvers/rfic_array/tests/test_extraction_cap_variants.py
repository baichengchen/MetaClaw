"""Actual GDS transforms plus synthetic importer bridge, no native run."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_solvers.rfic_array import extraction_cap_variants as cap, extraction_fixtures, extraction_request,extraction_profile
from metaclaw_solvers.rfic_array.tests.test_fixture_modern_bridge import bound_case
from metaclaw_solvers.rfic_array.tests.test_extraction_native_integration import retained_result
from metaclaw_solvers.rfic_array.tests.test_extraction_device_fixtures import PDK,EXE


def test_actual_unchanged_masks_r90_anchor_equation_and_request(tmp_path):
    pytest.importorskip('pya')
    if not PDK.exists() or not EXE.exists():pytest.skip('Retained local process unavailable')
    records=cap.prepare_variants(PDK,tmp_path/'pair')
    profile=extraction_profile.build_profile(PDK,EXE,tmp_path/'profile')
    for i,r in enumerate(records):
        checked,o=cap.validate_prepared(Path(r['oracle']).parent/'fixture.json')
        assert checked==r and r['source_mask_changes']==[]
        request=extraction_request.from_fixture(Path(r['oracle']).parent/'fixture.json',profile=profile,destination=tmp_path/f'job{i}')
        assert request['authorization_ref'] is None and request['top_cell']==cap.TOP
    rotated=cap.frozen_oracle(cap.ROTATED)
    assert rotated['anchors']['mim_top']['world_point_dbu']==[19000,-9000]
    assert rotated['anchors']['mim_btm']['world_point_dbu']==[16505,-10300]
    assert (tmp_path/'pair/CAP02-local-rule-gap.json').exists()


@pytest.mark.parametrize('mutation',['double_transform','net_label','conductor'])
def test_source_mask_transform_and_anchors_tamper_fail(mutation,tmp_path):
    pya=pytest.importorskip('pya')
    if not PDK.exists():pytest.skip('Retained local process unavailable')
    r=cap.prepare_variants(PDK,tmp_path/'pair')[1];l=pya.Layout();l.read(r['layout']);top=l.top_cell();child=l.cell('source_cmim_c0')
    if mutation=='double_transform':
        inst=next(top.each_inst());inst.trans=inst.trans*inst.trans
    if mutation=='net_label':child.shapes(l.find_layer(126,25)).clear()
    if mutation=='conductor':child.shapes(l.find_layer(126,0)).insert(pya.Box(9000,9000,9500,9500))
    l.write(r['layout'])
    with pytest.raises(ValueError):cap.validate_prepared(Path(r['oracle']).parent/'fixture.json')


def occurrence_case(identity):
    _,case=bound_case();req,raw,profile=case;o=cap.frozen_oracle(identity)
    req.update(component_id=identity,geometry_artifact_id=identity,top_cell=cap.TOP)
    req['source_binding'].update(design_id=identity,design_revision_id=cap.REVISION)
    for k in ('component_id','geometry_artifact_id','top_cell'):raw[k]=req[k]
    raw['circuits'][0]['name']=cap.TOP
    raw['nets'][0]['name']='PLUS1';raw['nets'][1]['name']='MINUS1'
    x0,y0,x1,y1=o['expected_terminal_bbox_dbu'];poly={'outer_dbu':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'holes_dbu':[]}
    raw['regions'][0].update(occurrence_path=cap.TOP,polygons=[poly])
    other=deepcopy(raw['regions'][0]);other['id']='r2';other['provenance']['terminal_role']='mim_btm';raw['regions'].append(other)
    for i,q in enumerate(raw['terminal_observations']):q.update(occurrence_path=cap.TOP,query_status='OBSERVED',region_ids=['r'+str(i+1)])
    return o,case


@pytest.mark.parametrize('identity',cap.IDS)
def test_actual_modern_consumer_occurrence_assertion_stays_partial(identity,tmp_path):
    o,case=occurrence_case(identity);result=retained_result(tmp_path,case)
    checked=extraction_evidence.inspect_result(result,request=case[0],artifact_root=tmp_path)
    assert checked['evidence_class']=='synthetic_adapter_test'
    evaluated=extraction_fixtures.evaluate_imported_result(o,result,request=case[0])
    assert evaluated['assertion']=='PASS' and not evaluated['full_CAP04_acceptance'] and not evaluated['physical_qualified']


@pytest.mark.parametrize('mutation',['role_swap','untransformed_query','empty_query','hole_same_bbox','oracle'])
def test_wrong_role_or_transform_cannot_hide_behind_device_count(mutation,tmp_path):
    o,case=occurrence_case(cap.ROTATED)
    if mutation=='role_swap':case[1]['nets'][0]['name']='MINUS1';case[1]['nets'][1]['name']='PLUS1'
    if mutation=='untransformed_query':
        for r in case[1]['regions']:r['polygons']=[{'outer_dbu':[[0,0],[6990,0],[6990,6990],[0,6990]],'holes_dbu':[]}]
    if mutation=='empty_query':
        case[1]['terminal_observations'][0].update(query_status='EMPTY_NATIVE_QUERY',region_ids=[])
        case[1]['regions']=case[1]['regions'][1:]
    if mutation=='hole_same_bbox':case[1]['regions'][0]['polygons'][0]['holes_dbu']=[[[15000,-8000],[15000,-7000],[16000,-7000],[16000,-8000]]]
    result=retained_result(tmp_path,case)
    if mutation=='oracle':
        o['anchors']['mim_top']['net']='MINUS1'
        with pytest.raises(ValueError,match='Frozen'):extraction_fixtures.evaluate_imported_result(o,result,request=case[0])
    else:assert extraction_fixtures.evaluate_imported_result(o,result,request=case[0])['assertion']=='FAIL'
