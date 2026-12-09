"""Independent finite access, all-source-mask and eleven-device controls."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import amplifier_output_assembly as subject


def process():
    repo=Path(__file__).resolve().parents[4]
    return repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def test_source_stack_has_exact_five_cut_widths_and_full_faces():
    rule=subject.rules(process());dbu=rule['grid_um'];regions=subject.stack_proposal([20.,20.],rule,dbu)
    assert set(regions)=={'Metal1','Metal2','Metal3','Metal4','Metal5','TopMetal1','Via1','Via2','Via3','Via4','TopVia1'}
    assert not subject.screen_stack(regions,[],rule=rule,dbu=dbu,bounds=[20000,20000])
    for via,lower,upper in subject.CHAIN:
        cut=regions[via];box=cut.bbox()
        assert box.width()*dbu==pytest.approx(rule['vias'][via]['width'],abs=1e-12,rel=0)
        assert cut.area()==box.area()
        for metal in (lower,upper):assert (cut-regions[metal]).is_empty()
    incomplete={k:v.dup() for k,v in regions.items()};incomplete['Metal2'].clear()
    assert any(v.startswith('STACK_ENCLOSURE:Via1') for v in subject.screen_stack(incomplete,[],rule=rule,dbu=dbu,bounds=[20000,20000]))


@pytest.mark.parametrize('layer',['Metal1','Metal2','Metal3','Metal4','Metal5','TopMetal1','Via1','Via2','Via3','Via4','TopVia1','Cont','Vmim'])
def test_stack_rejects_foreign_metal_and_cuts_without_net_label_waiver(layer):
    rule=subject.rules(process());dbu=rule['grid_um'];regions=subject.stack_proposal([20.,20.],rule,dbu)
    rows=subject._shape('foreign',rule['masks'][layer],regions.get(layer,regions['Via1']),dbu)
    assert subject.screen_stack(regions,rows,rule=rule,dbu=dbu,bounds=[20000,20000])


def test_cut_contact_on_other_side_is_not_permitted_by_stack_ownership():
    import pya
    rule=subject.rules(process());dbu=rule['grid_um'];metal='Metal1'
    left=subject._shape('a',rule['masks'][metal],pya.Region(pya.Box(1000,1000,1200,1200)),dbu)
    right=subject._shape('b',rule['masks'][metal],pya.Region(pya.Box(2000,1000,2200,1200)),dbu)
    barrier=subject._shape('foreign-cut',rule['masks']['Via1'],pya.Region(pya.Box(1450,0,1550,2400)),dbu)
    route,why=subject._wire([5.5,5.5],[10.5,5.5],left+right+barrier,metal=metal,allowed={r['id'] for r in left+right},rule=rule,dbu=dbu,bounds=[2400,2400])
    assert route is None and why


def collector_fixture():
    """Actual retained collector/finger dimensions, translated; synthetic stack."""
    import pya
    rule=subject.rules(process());dbu=.005
    def rect(name,mask,bounds):return subject._shape(name,rule['masks'][mask],pya.Region(pya.Box(*[round(v/dbu) for v in bounds])),dbu)
    source=rect('collector','Metal1',[4.705,9.075,23.205,9.515])
    fingers=[]
    for index in range(10):fingers+=rect('finger'+str(index),'Metal1',[5.28+1.85*index,7.27,5.98+1.85*index,8.825])
    generated=[]
    for name,region in subject.stack_proposal([13.955,29.375],rule,dbu).items():generated+=subject._shape('stack.'+name,rule['masks'][name],region,dbu)
    return rule,source+fingers+generated,{s['id'] for s in source},{s['id'] for s in generated}


def test_explicit_finite_collector_policy_reuses_source_rules_and_preserves_legacy_anchor_failure():
    rule,shapes,source,target=collector_fixture();before=deepcopy(shapes)
    old,why=subject._wire([13.955,9.295],[13.955,29.375],shapes,metal='Metal1',allowed=source|target,rule=rule,dbu=.005,bounds=[8000,8000])
    assert old is None and why['path']['reason']=='ANCHOR_CLEARANCE_BLOCKED'
    wire,detail=subject._collector_wire([13.955,9.295],[13.955,29.375],shapes,source_ids=source,target_ids=target,rule=rule,dbu=.005,bounds=[8000,8000])
    assert wire is not None,detail
    assert detail['source_anchors_um']==[[13.955,9.295],[13.955,29.375]]
    assert detail['source_rule']['spacing_policy']['id']==subject.base.SPACING_POLICY
    assert shapes==before


@pytest.mark.parametrize('change',['cut_barrier','metal_barrier','split_source','edge_touch','changed_rule','nonboolean'])
def test_finite_collector_cannot_waive_foreign_objects_or_rule_authority(change,tmp_path):
    import pya
    rule,shapes,source,target=collector_fixture();dbu=.005
    if change=='nonboolean':
        with pytest.raises(ValueError):subject.plan({}, {}, {}, {},rule=rule,source_rule_spacing=1)
        return
    if change=='changed_rule':
        authority=rule['authorities']['metal1']['authority'];path=tmp_path/'metal1.drc'
        path.write_text(Path(authority['metal1_rules']).read_text(encoding='utf-8')+'\nmetal1_drw = empty\n',encoding='utf-8');authority['metal1_rules']=str(path)
        with pytest.raises(ValueError):subject._collector_wire([13.955,9.295],[13.955,29.375],shapes,source_ids=source,target_ids=target,rule=rule,dbu=dbu,bounds=[8000,8000])
        return
    if change in ('split_source','edge_touch'):
        region=pya.Region(pya.Box(0,0,40,40))
        if change=='edge_touch':region=pya.Region(pya.Box(4641,1903,4681,1943))  # point contact only
        extra=subject._shape('extra-source',rule['masks']['Metal1'],region,dbu);shapes+=extra;source|={r['id'] for r in extra}
        try:wire,detail=subject._collector_wire([13.955,9.295],[13.955,29.375],shapes,source_ids=source,target_ids=target,rule=rule,dbu=dbu,bounds=[8000,8000])
        except ValueError:return
        assert wire is None,detail
        return
    mask='Via1' if change=='cut_barrier' else 'Metal1'
    shapes+=subject._shape('barrier',rule['masks'][mask],pya.Region(pya.Box(0,3500,8000,3700)),dbu)
    wire,detail=subject._collector_wire([13.955,9.295],[13.955,29.375],shapes,source_ids=source,target_ids=target,rule=rule,dbu=dbu,bounds=[8000,8000])
    assert wire is None and detail


def test_collector_full_prospective_failure_backtracks_instead_of_accepting_first_path(monkeypatch):
    rule,shapes,source,target=collector_fixture();actual=subject.base._base_wire_screen;seen=[]
    def screen(*args,**kwargs):
        seen.append(True)
        if len(seen)==1:return [{'code':'SYNTHETIC_PROSPECTIVE_REJECTION'}]
        return actual(*args,**kwargs)
    monkeypatch.setattr(subject.base,'_base_wire_screen',screen)
    wire,detail=subject._collector_wire([13.955,9.295],[13.955,29.375],shapes,source_ids=source,target_ids=target,rule=rule,dbu=.005,bounds=[8000,8000])
    assert len(seen)>1 and wire is not None,detail
    assert detail['path']['access_attempts'][0]['status']=='rejected_prospective_metal'


def finite_output_fixture():
    """Synthetic exact source face with a legitimate half-DBU centre."""
    import pya
    rule=subject.rules(process());dbu=.005
    region=pya.Region(pya.Box(2000,2000,2601,2601))
    face=dict(id=subject.MINUS,layer='Metal5',polygon_um=subject.base._polygons(region,dbu)[0]['outer_um'],anchor_um=[11.5025,11.5025])
    rows=subject._shape('minus',rule['masks']['Metal5'],region,dbu)+subject._shape('pad',rule['masks']['Metal5'],pya.Region(pya.Box(3500,2200,3700,2400)),dbu)
    return face,rows,rule,{s['id'] for s in rows}


def test_finite_output_access_preserves_half_grid_source_pin_and_all_masks():
    import pya
    face,rows,rule,allowed=finite_output_fixture();before=deepcopy((face,rows))
    with pytest.raises(ValueError,match='Exact on-grid routing anchors'):
        subject._wire(face['anchor_um'],[18.,11.5],rows,metal='Metal5',allowed=allowed,rule=rule,dbu=.005,bounds=[8000,8000])
    wire,detail=subject._finite_face_wire(face,[18.,11.5],rows,allowed=allowed,rule=rule,dbu=.005,bounds=[8000,8000])
    assert wire is not None,detail
    assert (face,rows)==before and detail['source_terminal']==face
    assert detail['access_center_um']!=face['anchor_um']
    x,y=[round(v/.005) for v in detail['access_center_um']];half=round(detail['attempts'][-1]['detail']['width_um']/.01)
    poly=subject.base._region(dict(outer_um=face['polygon_um'],holes_um=[]),.005)
    assert (pya.Region(pya.Box(x-half,y-half,x+half,y+half))-poly).is_empty()
    assert all(abs(v/.005-round(v/.005))<1e-6 for v in detail['access_center_um'])


@pytest.mark.parametrize('mutation',['thin_face','missing_face_support','foreign_metal','foreign_cut'])
def test_finite_output_access_does_not_round_outside_face_or_ignore_foreign_geometry(mutation):
    import pya
    face,rows,rule,allowed=finite_output_fixture()
    if mutation=='missing_face_support':
        with pytest.raises(ValueError,match='Full source face'):
            subject._finite_face_wire(face,[18.,11.5],rows,allowed={'pad.0'},rule=rule,dbu=.005,bounds=[8000,8000])
        return
    if mutation=='thin_face':
        face['polygon_um']=[[10.,10.],[10.005,10.],[10.005,13.005],[10.,13.005]];face['anchor_um']=[10.0025,11.5025]
    else:
        layer='Metal5' if mutation=='foreign_metal' else 'Via4'
        rows+=subject._shape('barrier',rule['masks'][layer],pya.Region(pya.Box(3000,0,3200,8000)),.005)
    wire,detail=subject._finite_face_wire(face,[18.,11.5],rows,allowed=allowed,rule=rule,dbu=.005,bounds=[8000,8000])
    assert wire is None,detail


def test_finite_output_access_checks_holes_and_backtracks_after_complete_route_screen(monkeypatch):
    import pya
    face,rows,rule,allowed=finite_output_fixture()
    face['holes_um']=[[[11.,11.],[12.,11.],[12.,12.],[11.,12.]]]
    rows[0]['holes_um']=deepcopy(face['holes_um'])
    actual=subject._wire;seen=[]
    def screen(*args,**kwargs):
        seen.append(args[0])
        if len(seen)==1:return None,{'code':'SYNTHETIC_FULL_ROUTE_NOTCH_REJECTION'}
        return actual(*args,**kwargs)
    monkeypatch.setattr(subject,'_wire',screen)
    wire,detail=subject._finite_face_wire(face,[18.,11.5],rows,allowed=allowed,rule=rule,dbu=.005,bounds=[8000,8000])
    assert wire is not None and len(seen)>1,detail
    x,y=[round(v/.005) for v in detail['access_center_um']];half=round(detail['attempts'][-1]['detail']['width_um']/.01)
    face_region=subject.base._region(dict(outer_um=face['polygon_um'],holes_um=face['holes_um']),.005)
    assert (pya.Region(pya.Box(x-half,y-half,x+half,y+half))-face_region).is_empty()
    assert detail['attempts'][0]['accepted'] is False


def native_fixture(control=False):
    from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage_routes import native_fixture as original_ten
    before,_,_=original_ten();before['assessment']['occurrence_matches'][1]['source_occurrence_id']='XS2_npn13G3'
    before['pin_observations'][subject.COLLECTOR]={'full_pin_net_ids':['n1_C']}
    current=deepcopy(before);current['request_binding']={'request_id':'eleven'}
    positive_net='cap_plus' if control else 'n1_C'
    current['saved_inventory']['devices'].append(dict(id='new_cap',family='cap_cmim',
        parameters=[dict(name=k,value=v,unit=u) for k,v,u in [('w',8.1,'um'),('l',8.1,'um'),('m',1.,'1')]],
        terminals=[dict(role='mim_top',net_id=positive_net),dict(role='mim_btm',net_id='cap_minus')]))
    current['assessment']['occurrence_matches'].append(dict(source_occurrence_id='XS2_C12',native_device_ids=['new_cap']))
    current['pin_observations'][subject.PLUS]={'full_pin_net_ids':[positive_net]}
    current['pin_observations'][subject.MINUS]={'full_pin_net_ids':['cap_minus']}
    face={'id':subject.EXTERNAL,'explicit':'independent synthetic finite output'}
    current['output_observation']=dict(source_terminal=deepcopy(face),full_pin_net_ids=['cap_minus'],support_status='OBSERVED')
    record=dict(omit_via1=control,plan={'external_face':face},capacitor={'actual_source':{'recipe':{'model_parameters':{'w':8.1e-6,'l':8.1e-6}}}})
    return before,current,record


@pytest.mark.parametrize('control',[False,True])
def test_eleven_native_devices_positive_and_missing_via_are_independently_discriminating(control):
    before,current,record=native_fixture(control);result=subject.assess_native(before,current,record)
    assert result['device_count']==11 and result['expected_topology_observed']
    assert result['collector_plus_same_saved_net'] is not control and result['minus_output_same_saved_net']
    assert all(result[k] is False for k in ('body_access_qualified','external_return_connected','full_lvs','physical_qualified','rf_qualified','adopted'))
    record['omit_via1']=not control
    assert not subject.assess_native(before,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['lost_device','reused_device','old_dimension','cap_dimension','cap_polarity','old_role','body_join',
    'lost_collector','lost_pin','ambiguous_pin','new_extra_pin','output_unknown','output_foreign','source_face','assessment','gap_to_foreign','old_split'])
def test_native_unknown_or_changed_full_partitions_never_pass(mutation):
    before,current,record=native_fixture(control=mutation=='gap_to_foreign')
    if mutation=='lost_device':current['saved_inventory']['devices'].pop(3)
    elif mutation=='reused_device':current['assessment']['occurrence_matches'][-1]['native_device_ids']=['d0']
    elif mutation=='old_dimension':current['saved_inventory']['devices'][2]['parameters'][0]['value']=2.
    elif mutation=='cap_dimension':current['saved_inventory']['devices'][-1]['parameters'][0]['value']=8.2
    elif mutation=='cap_polarity':current['saved_inventory']['devices'][-1]['terminals'].reverse();current['saved_inventory']['devices'][-1]['terminals'][0]['role']='mim_top'
    elif mutation=='old_role':current['saved_inventory']['devices'][2]['terminals'][0]['role']='wrong'
    elif mutation=='body_join':current['saved_inventory']['devices'][1]['terminals'][-1]['net_id']='n0_rhigh_sub'
    elif mutation=='lost_collector':current['pin_observations'][subject.COLLECTOR]['full_pin_net_ids']=[]
    elif mutation=='lost_pin':current['pin_observations'].pop('original_other')
    elif mutation=='ambiguous_pin':current['pin_observations']['original_other']['full_pin_net_ids']=['one','two']
    elif mutation=='new_extra_pin':current['pin_observations']['invented']={'full_pin_net_ids':['n9_a']}
    elif mutation=='output_unknown':current['output_observation']['support_status']='UNKNOWN'
    elif mutation=='output_foreign':current['output_observation']['full_pin_net_ids']=['n9_a']
    elif mutation=='source_face':current['output_observation']['source_terminal']['explicit']='tampered'
    elif mutation=='assessment':current['assessment']['status']='NOT_ESTABLISHED'
    elif mutation=='gap_to_foreign':
        current['saved_inventory']['devices'][-1]['terminals'][0]['net_id']='n9_a';current['pin_observations'][subject.PLUS]['full_pin_net_ids']=['n9_a']
    elif mutation=='old_split':
        before['pin_observations']['old_shared']={'full_pin_net_ids':['n9_a']};current['pin_observations']['old_shared']={'full_pin_net_ids':['split']}
    result=subject.assess_native(before,current,record)
    assert not result['expected_topology_observed'] and result['diagnostics']


def test_full_output_polygon_not_a_nearest_or_centroid_net():
    import pya
    face=dict(id=subject.EXTERNAL,layer='Metal5',gds_layer=67,is_wave_port=False,evidence={'kind':'generated_finite_output_face'},
        polygon_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    def row(poly):return dict(id='r',net_id='n',native_layer_symbol='metal5_con',coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,
        polygons=[dict(outer_dbu=poly,holes_dbu=[])])
    full=row([[0,0],[1000,0],[1000,1000],[0,1000]])
    assert subject.observe_output(face,[full],source_dbu_um=.005,native_dbu_um=.001)['full_pin_net_ids']==['n']
    partial=row([[1,0],[1000,0],[1000,1000],[1,1000]])
    assert subject.observe_output(face,[partial],source_dbu_um=.005,native_dbu_um=.001)['support_status']=='UNKNOWN'


def test_actual_prepared_cap_dimensions_mask_preservation_and_planner(tmp_path):
    """Actual source entry boundary; bounded blocking is retained, never waived."""
    import pya
    from metaclaw_core import yaml_io
    repo=Path(__file__).resolve().parents[4];root=Path((repo/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    source=root/'pa-two-stage-layout-01';cap_root=root/'pa-output-cmim-100ff-01'
    original=json.loads((source/'physical.json').read_text());scene=json.loads((source/'scene.json').read_text())
    physical=yaml_io.read_yaml(cap_root/'output-block.yaml');assert physical['recipe']['model_parameters']=={'w':8.1e-6,'l':8.1e-6}
    old=pya.Layout();old.read(str(source/'two-stage.gds'));top=old.cell(subject.base.source.TOP)
    cap=pya.Layout();cap.read(str(cap_root/'output-block.gds'))
    fitted=subject.placement.place_fixed(subject.placement._region(old,top),{'XS2_C12':subject.placement._region(cap,cap.cell('XS2_C12'))},
        width=original['reservation_size_dbu'][0],height=original['reservation_size_dbu'][1],gap=4000,allow_rotate=False)
    assert fitted['status']!='blocked_no_fit',fitted
    placed,shapes=subject._placed_cap(old,top,cap_root,physical,fitted['placements']['XS2_C12']);scene['flattened_shapes']+=shapes
    rule=subject.rules(process());stack=subject.base.process_stack.manifest(process());source_snapshot=deepcopy(scene)
    positive=subject.plan(scene,original,placed,stack,rule=rule);negative=subject.plan(scene,original,placed,stack,rule=rule,omit_via1=True)
    assert scene==source_snapshot and positive['status']==negative['status']
    if positive['status']=='blocked':
        assert positive['rejected_candidates'] and not positive['new_polygons'];return
    layers={row['layer_id'] for row in positive['new_polygons']+negative['new_polygons']}
    for layer in layers:
        p=subject._union([r for r in positive['new_polygons'] if r['layer_id']==layer],old.dbu)
        n=subject._union([r for r in negative['new_polygons'] if r['layer_id']==layer],old.dbu)
        if layer==rule['masks']['Via1']:assert p.count()==1 and n.is_empty()
        else:assert (p^n).is_empty()
    subject._install(old,top,positive);path=tmp_path/'positive.gds';old.write(str(path));subject._compare_gds(old,path,{})
    corrupt=pya.Layout();corrupt.read(str(path));corrupt.cell('XS2_npn13G3').shapes(corrupt.layer(8,0)).insert(pya.Box(1,1,2,2));corrupt.write(str(path))
    with pytest.raises(ValueError):subject._compare_gds(old,path,{})
