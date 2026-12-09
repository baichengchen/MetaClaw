"""Real rule closure and independent positive/missing-cut local return oracle."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,process_routing,process_stack,process_repair

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def fixture():
    pya=pytest.importorskip('pya');rule=subject.local_return_rules(PDK);value=subject.local_return_stack([0.,0.],rule)
    def region(p,holes=()):return pya.Region(process_routing._polygon(p,list(holes),.005))
    sheet={'id':'sheet','layer_id':rule['masks']['metal1_drw'],'outer_um':[[-1,-1],[1,-1],[1,1],[-1,1]],'holes_um':[]}
    return rule,value,sheet,region


def test_actual_local_connections_and_finite_dimensions_are_source_bound():
    rule=subject.local_return_rules(PDK);value=subject.local_return_stack([0.,0.],rule)
    assert rule['masks']['via1_drw']=='gds:19:0' and rule['masks']['via2_drw']=='gds:29:0'
    assert len(rule['connection_expressions'])==4
    for name,width in [('via1_drw',.19),('metal2_drw',.38),('via2_drw',.19),('metal3_drw',.29)]:
        expected=[[-width/2,-width/2],[width/2,-width/2],[width/2,width/2],[-width/2,width/2]]
        assert value['polygons_um'][name]==expected


def test_real_finite_sheet_and_both_faces_pass_subset_screen_only():
    rule,value,sheet,region=fixture()
    assert subject.screen_local_return_stack(value,return_shape_id='sheet',shape_regions=[(sheet,region(sheet['outer_um']))],
        rule=rule,dbu=.005,bounds=[-2,-2,2,2])==[]


def test_return_sheet_hole_cannot_be_accepted_from_bbox_or_ground_name():
    rule,value,sheet,region=fixture();sheet['intended_net']='0'
    r=region(sheet['outer_um'],[[[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]]])
    errors=subject.screen_local_return_stack(value,return_shape_id='sheet',shape_regions=[(sheet,r)],rule=rule,dbu=.005,bounds=[-2,-2,2,2])
    assert 'RETURN_VIA_LOWER_ENCLOSURE' in {e['code'] for e in errors}


@pytest.mark.parametrize('mask',['metal1_drw','metal2_drw','metal2_filler','metal3_drw','metal3_filler','via1_drw','via2_drw','via3_drw'])
def test_foreign_polygons_or_cuts_block_even_with_ground_annotation(mask):
    rule,value,sheet,region=fixture()
    foreign={'id':'foreign','layer_id':rule['masks'][mask],'intended_net':'0'}
    errors=subject.screen_local_return_stack(value,return_shape_id='sheet',shape_regions=[(sheet,region(sheet['outer_um'])),
        (foreign,region([[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]]))],rule=rule,dbu=.005,bounds=[-2,-2,2,2])
    assert errors


def test_positive_stack_connects_and_only_removed_via1_breaks_local_return():
    rule,value,sheet,_=fixture();stack=process_stack.manifest(PDK)
    added=[{'id':name,'layer_id':rule['masks'][name],'outer_um':p,'holes_um':[]} for name,p in value['polygons_um'].items()]
    pins=[{'id':'actual_return','physical_layer_id':'process:Metal1','polygon_um':[[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],
           'circuit_binding':{'net':'0'}},
          {'id':'shunt.S','physical_layer_id':'process:Metal3','polygon_um':value['polygons_um']['metal3_drw'],
           'circuit_binding':{'net':'0'}}]
    positive=process_routing.audit_geometry(stack,[sheet]+added,pins,geometry_precision_m=5e-9)
    negative=process_routing.audit_geometry(stack,[sheet]+[s for s in added if s['id']!='via1_drw'],pins,geometry_precision_m=5e-9)
    def joined(record):
        rows=record['terminal_contacts'];return rows[0]['conductive_group_id']==rows[1]['conductive_group_id']
    assert joined(positive) and not joined(negative)
    assert all(v['conductive_union_admitted'] for v in positive['via_continuity']) and len(positive['via_continuity'])==2
    assert negative['nets'][0]['status']=='open' and len(negative['via_continuity'])==1


def test_landing_comes_from_actual_rectangle_and_remains_grid_aligned():
    rule,_,_,_=fixture()
    points=subject.return_landing_centres([[-12,-12],[212,-12],[212,12],[-12,12]],[-32.585,41.92],rule=rule,dbu=.005)
    assert points[0]==[-11.21,11.21]
    assert all(abs(v/.005-round(v/.005))<1e-6 for p in points for v in p)
    with pytest.raises(ValueError,match='rectangular'):
        subject.return_landing_centres([[0,0],[10,0],[10,2],[2,2],[2,10],[0,10]],[-1,3],rule=rule,dbu=.005)


def test_fixed_existing_metal3_route_validates_geometry_without_reoptimizing():
    pya=pytest.importorskip('pya');rule=process_repair.gate_metal3_rules(PDK)
    def row(name,box):
        x0,y0,x1,y1=box
        return ({'id':name,'layer_id':rule['source_masks']['metal3_drw']},
            pya.Region(process_routing._polygon([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],[],.005)))
    shapes=[row('a',[-.2,-.2,.2,.2]),row('b',[9.8,-.2,10.2,.2])]
    # A deliberately longer but legal retained path must remain valid after
    # another independent geometry edit changes graph-search tie ordering.
    fixed={'centerline_um':[[0.,0.],[0.,3.],[10.,3.],[10.,0.]],'width_um':.2,'length_um':16.}
    result=subject.plan_reference_shunt(shapes,endpoint_ids=['a','b'],rule=rule,dbu=.005,bounds=[-2,-2,12,5],fixed_plan=fixed)
    assert result['status']=='proposed' and result['length_um']==16.
    shapes.append(row('foreign',[4.9,2.9,5.1,3.1]))
    result=subject.plan_reference_shunt(shapes,endpoint_ids=['a','b'],rule=rule,dbu=.005,bounds=[-2,-2,12,5],fixed_plan=fixed)
    assert result['status']=='blocked'


def test_actual_shunt03_remains_geometrically_classified_under_fixed_path_validation():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Local source fixture unavailable')
    path=Path(pointer.read_text().strip())/'phase-reference-shunt-candidate-03/process-geometry.json'
    if not path.is_file():pytest.skip('Local actual shunt03 source fixture unavailable')
    source=json.loads(path.read_text());audit=process_routing.audit_candidate(source,artifact_id='test_actual_shunt03')
    assert audit['summary']['unexpected_join_count']==0
    assert audit['summary']['raw_multinet_group_count']==1 and audit['summary']['classified_distributed_access_count']==1
    assert audit['summary']['physical_qualified'] is False
