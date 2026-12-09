"""Independent source-rule/mask controls; no PCell, native process or RF run."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def fixture():
    pya=pytest.importorskip('pya');rule=subject.rules(PDK);value=subject.proposal([0.,0.],rule)
    def region(points):return pya.Region(process_routing._polygon(points,[],.005))
    rail=region([[-.145,-2.225],[.145,-2.225],[.145,2.225],[-.145,2.225]])
    return rule,value,rail,region


def test_actual_local_rules_produce_independently_expected_four_cut_stack():
    rule=subject.rules(PDK);value=subject.proposal([0.,0.],rule)
    expected={'Via3':.19,'Via4':.19,'TopVia1':.42,'TopVia2':.9,
              'Metal4':.38,'Metal5':.62,'TopMetal1':1.9,'TopMetal2':2.0}
    assert set(value['polygons_um'])==set(expected)
    for name,width in expected.items():
        p=value['polygons_um'][name]
        assert p==[[-width/2,-width/2],[width/2,-width/2],[width/2,width/2],[-width/2,width/2]]
    assert {name:rule['masks'][name] for name in ('Via3','Via4','TopVia1','TopVia2')}=={
        'Via3':'gds:49:0','Via4':'gds:66:0','TopVia1':'gds:125:0','TopVia2':'gds:133:0'}
    assert len(rule['authority']['endcap_rules'])==4 and len(rule['authority']['area_rules'])==2


def test_full_source_support_and_all_faces_pass_local_subset_only():
    rule,value,rail,_=fixture()
    assert subject.screen(value,source_metal3=rail,allowed_source_ids={'source'},shape_regions=[],
        rule=rule,dbu=.005,bounds=[-4.,-4.,4.,4.])==[]


@pytest.mark.parametrize('layer',['Metal3','Metal4','Metal4_filler','Metal5','Metal5_filler','TopMetal1',
    'TopMetal1_filler','TopMetal2','TopMetal2_filler','Via3','Via4','TopVia1','TopVia2','Vmim'])
def test_foreign_polygons_and_adjacent_cuts_cannot_be_named_into_source_net(layer):
    rule,value,rail,region=fixture()
    foreign={'id':'foreign','layer_id':rule['masks'][layer],'intended_net':'REF_A'}
    errors=subject.screen(value,source_metal3=rail,allowed_source_ids={'source'},
        shape_regions=[(foreign,region([[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]]))],
        rule=rule,dbu=.005,bounds=[-4.,-4.,4.,4.])
    assert errors


def test_source_rail_hole_or_insufficient_face_enclosure_is_not_bbox_support():
    rule,value,rail,region=fixture()
    hole=region([[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]])
    errors=subject.screen(value,source_metal3=rail-hole,allowed_source_ids=set(),shape_regions=[],
        rule=rule,dbu=.005,bounds=[-4.,-4.,4.,4.])
    assert 'STACK_VIA_LOWER_ENCLOSURE' in {r['code'] for r in errors}


def test_edited_proposal_and_offgrid_centers_fail_closed():
    rule,value,rail,_=fixture();value['polygons_um']['Via4'][0][0]=-.09
    with pytest.raises(ValueError,match='proposal'):
        subject.screen(value,source_metal3=rail,allowed_source_ids=set(),shape_regions=[],rule=rule,dbu=.005,bounds=[-4.,-4.,4.,4.])
    with pytest.raises(ValueError,match='grid'):subject.proposal([.0001,0.],rule)


def test_four_cut_native_geometry_oracle_and_single_cut_deletion_keep_old_partition():
    rule,value,rail,_=fixture()
    names=['Metal3','Via3','Metal4','Via4','Metal5','TopVia1','TopMetal1','TopVia2','TopMetal2']
    layers=[{'id':'process:'+name,'name':name,'gds_layer':int(rule['masks'][name].split(':')[1]),
             'role':'via' if 'Via' in name else 'conductor','z_min_m':i*1e-6,'thickness_m':1e-6} for i,name in enumerate(names)]
    stack={'stack_id':'independent_stack_geometry','fabrication_grid_m':5e-9,'layers':layers}
    base={'id':'source','layer_id':'gds:30:0','outer_um':[[-.145,-2.225],[.145,-2.225],[.145,2.225],[-.145,2.225]],
          'holes_um':[],'ownership':'external_access_partition_pending'}
    original=[base,{'id':'ground','layer_id':'gds:30:0','outer_um':[[3.,0.],[3.5,0.],[3.5,.5],[3.,.5]],'holes_um':[]}]
    lower={'id':'source.S','physical_layer_id':'process:Metal3','polygon_um':deepcopy(base['outer_um']),'circuit_binding':{'net':'REF_A'}}
    ground={'id':'hard_ground','physical_layer_id':'process:Metal3','polygon_um':deepcopy(original[1]['outer_um']),'circuit_binding':{'net':'0'}}
    upper={'id':'query_top','physical_layer_id':'process:TopMetal2','polygon_um':deepcopy(value['polygons_um']['TopMetal2']),'circuit_binding':{'net':'REF_A'}}
    added=[{'id':name,'layer_id':rule['masks'][name],'outer_um':p,'holes_um':[]} for name,p in value['polygons_um'].items()]
    def audit(shapes,pins):return process_routing.audit_geometry(stack,shapes,pins,geometry_precision_m=5e-9)
    before=audit(original,[lower,ground]);positive=audit(original+added,[lower,ground,upper])
    negative=audit(original+[p for p in added if p['id']!='Via4'],[lower,ground,upper])
    subject._same_partition(before,positive);subject._same_partition(before,negative)
    def joined(record):
        p={r['id']:r for r in record['terminal_contacts']}
        return p['source.S']['conductive_group_id']==p['query_top']['conductive_group_id']
    assert joined(positive) and not joined(negative)
    assert len(positive['via_continuity'])==4 and len(negative['via_continuity'])==3
    assert all(v['conductive_union_admitted'] for v in positive['via_continuity'])


def test_full_native_support_rejects_holes_partial_area_and_ambiguous_nets():
    pytest.importorskip('pya')
    query={'outer_dbu':[[0,0],[100,0],[100,100],[0,100]],'holes_dbu':[]}
    row={'net_id':'actual1','native_layer_symbol':'topmetal2_con','polygons':[query]}
    assert subject.full_polygon_support(query,[row],symbol='topmetal2_con')['net_ids']==['actual1']
    partial=deepcopy(row);partial['polygons'][0]['holes_dbu']=[[[20,20],[80,20],[80,80],[20,80]]]
    assert subject.full_polygon_support(query,[partial],symbol='topmetal2_con')['net_ids']==[]
    second={**row,'net_id':'actual2'}
    assert subject.full_polygon_support(query,[row,second],symbol='topmetal2_con')['status'].endswith('AMBIGUOUS')
    assert subject.full_polygon_support(query,[],symbol='topmetal2_con')['status'].endswith('AMBIGUOUS')
