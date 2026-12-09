"""Local geometry kernel only: no PCell, extractor, DRC or RF dispatch."""
from copy import deepcopy
import json
import pytest
from metaclaw_solvers.rfic_array import process_repair


def rules():
    # Independent expectations from local SG13G2 rule table and maximal M2.c1.
    return {'grid_um':.005,'cut_width_um':.19,'pad_width_um':.29,'metal2_length_um':.50,
        'metal1_clearance_um':.22,'metal2_clearance_um':.24,'via1_clearance_um':.29,
        'raw_values_um':{'M1_a':.16,'M1_d':.09,'Mn_d':.144,'V1_c1':.05,'M2_c1':.05}}


def rectangle(x0,y0,x1,y1):return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]


def pin():
    return {'polygon_um':rectangle(-.10,-2.14,.10,2.14),'position_m':[0.,0.,0.]}


def proposal(offset=-.06,value=None):
    return next(p for p in process_repair.gate_escape_candidates(value or pin(),rules()) if p['offset_um']==offset)


def test_rule_derivation_preserves_metal2_minimum_area(tmp_path):
    # Recreate the PDK directory relationship, not a production model download.
    pdk=tmp_path/'pdk';source=pdk/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    source.mkdir(parents=True)
    directory=pdk/process_repair.process_routing_egress.RULE_PATH.parent
    directory.mkdir(parents=True)
    values={'grid':.005,'M1_a':.16,'M1_b':.18,'M1_d':.09,'M1_e':.22,'M1_e_cr':1.,'M1_f':.6,'M1_f_cr':10.,
        'V1_a':.19,'V1_b':.22,'V1_b1':.29,'V1_c':.01,'V1_c1':.05,
        'Mn_a':.2,'Mn_b':.21,'Mn_c':.005,'Mn_d':.144,'Mn_e':.24,'Mn_e_cr':1.,'Mn_f':.6,'Mn_f_cr':10.}
    (directory/'sg13g2_tech_default.json').write_text(json.dumps({'drc_rules':values}))
    deck=directory/'sg13g2_maximal.drc'
    deck.write_text('end.().output("M2.c1", "Min. Metal2 endcap enclosure of Via1 = 0.05")\n')
    result=process_repair.gate_escape_rules(source)
    assert result['pad_width_um']==pytest.approx(.29)
    assert result['metal2_length_um']==pytest.approx(.50)
    assert result['pad_width_um']**2<.144
    assert result['pad_width_um']*result['metal2_length_um']>=.144
    assert result['endcap_source']['line']==1
    deck.write_text(deck.read_text()*2)
    with pytest.raises(ValueError,match='Unique'):process_repair.gate_escape_rules(source)


def test_gate_offsets_grid_and_exact_source_overlap_not_global_shift():
    candidates=process_repair.gate_escape_candidates(pin(),rules())
    assert len(candidates)==35
    assert candidates[0]['offset_um']==0
    assert {p['offset_um'] for p in candidates}=={round(n*.005,9) for n in range(-17,18)}
    for p in candidates:
        assert p['center_um'][1]==0
        assert all(abs(v/.005-round(v/.005))<1e-8 for key in ('metal1','metal2','via1') for xy in p[key] for v in xy)
        x0,x1=p['metal1'][0][0],p['metal1'][1][0]
        assert min(.10,x1)-max(-.10,x0)>=.16-1e-8
    horizontal={'polygon_um':rectangle(-2.14,-.1,2.14,.1),'position_m':[0.,0.,0.]}
    assert all(p['transverse_axis']==1 and p['center_um'][0]==0 for p in process_repair.gate_escape_candidates(horizontal,rules()))


def test_body_access_on_guard_reuses_real_via_rules_without_new_contact():
    pya=pytest.importorskip('pya')
    body={'polygon_um':rectangle(-3.,-.08,3.,.08),'position_m':[0.,0.,0.]}
    proposal=process_repair.gate_escape_candidates(body,rules())[0]
    def region(points):return pya.Region(process_repair.process_routing._polygon(points,[],.005))
    guard=region(rectangle(-3.,-.16,3.,.16))
    kwargs=dict(source_m1=guard,allowed={'body_guard'},dbu=.005,bounds=[-10.,-10.,10.,10.],
        layer_ids={'metal1':'gds:8:0','metal2':'gds:10:0','via1':'gds:19:0'},
        via2_id='gds:29:0',cont_id='gds:6:0',rules=rules())
    contacts=[({'id':'real_guard_contact','layer_id':'gds:6:0'},region(rectangle(-.08,-.08,.08,.08)))]
    assert process_repair.screen_gate_escape(proposal,shape_regions=contacts,**kwargs)==[]
    assert (region(proposal['metal1'])-guard).is_empty()
    # A gate/other M2 conductor above the landing must block even though the
    # lower guard and original semiconductor contact are legitimate.
    contacts.append(({'id':'foreign_gate_route','layer_id':'gds:10:0'},region(rectangle(-.1,-.1,.1,.1))))
    errors=process_repair.screen_gate_escape(proposal,shape_regions=contacts,**kwargs)
    assert any(row['code']=='FOREIGN_METAL_CONTACT' for row in errors)


def test_body_access_requires_explicit_body_intent_and_all_eight_gates(monkeypatch,tmp_path):
    from metaclaw_solvers.rfic_array import physical_components
    monkeypatch.setattr(physical_components,'common_body_contract',lambda _: {'exact':'body'})
    with pytest.raises(ValueError,match='body contract'):
        process_repair.route_phase_body_escapes({}, {}, tmp_path/'none.gds',pdk_source=tmp_path)
    with pytest.raises(ValueError,match='eight-gate'):
        process_repair.route_phase_body_escapes({}, {'body_contract':{'exact':'body'}},tmp_path/'none.gds',pdk_source=tmp_path)


@pytest.mark.parametrize('body',[False,True])
def test_successful_three_mask_insertion_preserves_escape_kind(body,monkeypatch,tmp_path):
    """Exercise successful generator control flow; physical screens are separately tested.

    This isolates record provenance from the three-mask insertion loop. It is
    not evidence for the mocked contact partition or a native extraction.
    """
    pya=pytest.importorskip('pya')
    from metaclaw_solvers.rfic_array import process_stack,process_terminals,physical_design
    from metaclaw_solvers.rfic_amplifier import layout
    cid='pc_ch_00';role='TIE' if body else 'G';kind='body' if body else 'gate'
    tid=cid+'.m.'+role;name='escape_m_'+role;net='SUBSTRATE' if body else 'gate_m'
    source_pin={'id':tid,'layer':'Metal1','circuit_binding':{'pin':'b','net':net}}
    stack={'layers':[{'name':n,'gds_layer':g,'id':'process:'+n} for n,g in
        [('Metal1',8),('Metal2',10),('Via1',19),('Cont',6),('Via2',29)]]}
    monkeypatch.setattr(process_stack,'manifest',lambda _:stack)
    monkeypatch.setattr(process_repair,'gate_escape_rules',lambda _:rules())
    monkeypatch.setattr(process_terminals,'phase_terminals',lambda *args:[source_pin])
    monkeypatch.setattr(process_terminals,'line_characterization_ports',lambda *args,**kwargs:[])
    monkeypatch.setattr(process_repair,'gate_pairs',lambda _:[{'device':'m','net':net,'terminal_ids':['unused',tid]}])
    frozen_proposal=proposal()
    monkeypatch.setattr(process_repair,'gate_escape_candidates',lambda *args:[frozen_proposal])
    monkeypatch.setattr(process_repair,'screen_gate_escape',lambda *args,**kwargs:[])
    polygon=rectangle(-.1,-.1,.1,.1)
    shape={'id':'source','layer_id':'gds:8:0','outer_um':polygon,'holes_um':[]}
    monkeypatch.setattr(physical_design,'component_shapes',lambda *args:[shape])
    contact={'id':tid,'contact_status':'resolved','conductive_group_id':'one'}
    count=[0]
    def audit(*args):
        count[0]+=1
        return {'unexpected_multinet_groups':[],'terminal_contacts':[contact],
            'conductive_islands':[{'conductive_group_id':'one','source_shape_ids':
                ['source'] if count[0]==1 else [cid+'.process.pad']}],
            'via_continuity':[] if count[0]==1 else [{'id':cid+'.process.cut','conductive_union_admitted':True}]}
    monkeypatch.setattr(process_repair.process_routing,'audit_component',audit)
    monkeypatch.setattr(process_repair,'preserve_route_ownership',lambda *args,**kwargs:None)
    scene={'source':{'precision_m':5e-9,'top_cell':'TOP'},'bounds_um':[-10,-10,10,10],
        'flattened_shapes':[]}
    def imported(*args,**kwargs):
        result=deepcopy(scene)
        result['flattened_shapes']=[{'id':identity,'cell_path':'TOP:'+name,'layer_id':layer}
            for identity,layer in [('cut','gds:19:0'),('pad','gds:10:0')]]
        return result
    monkeypatch.setattr(layout,'import_gds',imported)
    source=tmp_path/'phase.gds';kl=pya.Layout();kl.dbu=.005;kl.create_cell('TOP');kl.write(str(source))
    updated,manifest=process_repair._route_phase_terminal_escapes(scene,
        {'component_id':cid,'design_revision_id':'rev8','architecture':'monolithic_on_die'},
        source,pdk_source=tmp_path,body=body)
    assert 'metal2_escapes' not in manifest
    assert manifest[kind+'_escapes']['generated_count']==1
    assert manifest[kind+'_escapes']['records'][0]['status']=='generated_'+kind+'_to_metal2_escape'
    assert all(s['mapping']=='source_'+kind+'_via1_escape_pending_extraction' for s in updated['flattened_shapes'])


@pytest.mark.parametrize('change',['nonrectangular','off_grid','not_center'])
def test_unsupported_source_anchor_is_not_snapped(change):
    value=pin()
    if change=='nonrectangular':value['polygon_um'][0][0]=-.11
    if change=='off_grid':value['position_m'][0]=.001e-6
    if change=='not_center':value['position_m'][0]=.005e-6
    with pytest.raises(ValueError):process_repair.gate_escape_candidates(value,rules())


def screen(value,obstacles=(),transform=None):
    pya=pytest.importorskip('pya')
    transform=transform or (lambda points:points)
    def region(points):return pya.Region(process_repair.process_routing._polygon(transform(points),[],.005))
    source=region(pin()['polygon_um'])
    shape_regions=[({'id':name,'layer_id':layer},region(points)) for name,layer,points in obstacles]
    actual={key:transform(value[key]) for key in ('metal1','metal2','via1')}
    return process_repair.screen_gate_escape(actual,shape_regions=shape_regions,source_m1=source,
        allowed={'gate'},dbu=.005,bounds=[-10.,-10.,10.,10.],
        layer_ids={'metal1':'gds:8:0','metal2':'gds:10:0','via1':'gds:19:0'},
        via2_id='gds:29:0',cont_id='gds:6:0',rules=rules())


def local_obstacles():
    # A narrow source gate, drain/source conductors on the right, guard on left.
    return [('drain_m1','gds:8:0',rectangle(.33,-2.,.60,2.)),
            ('drain_m2','gds:10:0',rectangle(.33,-2.,.60,2.)),
            ('guard','gds:8:0',rectangle(-.83,-2.,-.51,2.))]


def test_centered_escape_blocked_but_exact_left_escape_is_clear():
    value=proposal();before=deepcopy(value)
    assert screen(proposal(0),local_obstacles())
    assert screen(value,local_obstacles())==[]
    assert value==before


def test_mirrored_and_rotated_source_needs_its_own_side():
    mirror=lambda pts:[[-x,y] for x,y in pts]
    rotate=lambda pts:[[-y,x] for x,y in pts]
    assert screen(proposal(),local_obstacles(),mirror)==[]
    assert screen(proposal(.06),local_obstacles(),mirror)
    assert screen(proposal(),local_obstacles(),rotate)==[]


@pytest.mark.parametrize('layer,expected',[
    ('gds:8:0','FOREIGN_METAL_CONTACT'),('gds:10:0','FOREIGN_METAL_CONTACT'),
    ('gds:19:0','EXISTING_VIA1_CLEARANCE'),('gds:29:0','EXISTING_VIA2_CONTACT'),
    ('gds:6:0','NEW_FOREIGN_OR_UNASSIGNED_CONT_CONTACT')])
def test_each_actual_adjacent_conductor_or_cut_blocks_escape(layer,expected):
    codes={d['code'] for d in screen(proposal(),[('foreign',layer,rectangle(-.20,-.05,-.15,.05))])}
    assert expected in codes


def test_metal2_pad_cannot_skip_area_or_via_enclosure():
    small=proposal();small['metal2']=small['metal1']
    assert 'METAL2_MINIMUM_AREA' in {d['code'] for d in screen(small)}
    short=proposal();short['metal1']=rectangle(-.15,-.10,.03,.10)
    assert 'VIA1_ENCLOSURE_MISSING' in {d['code'] for d in screen(short)}


def test_escape_keeps_existing_mixed_access_and_new_metal_unqualified():
    source={'flattened_shapes':[{'id':'old','cell_path':'phase:mos0','layer_id':'gds:10:0',
        'outer_um':rectangle(0,0,1,1),'holes_um':[],
        'ownership':'compact_intrinsic_plus_external_access_partition_pending',
        'mapping':'exact_source_pcell','external_em_included':False}]}
    reopened=deepcopy(source);reopened['flattened_shapes'][0]['ownership']='compact_model'
    for i,layer in enumerate(('gds:8:0','gds:19:0','gds:10:0')):
        reopened['flattened_shapes'].append({'id':'new'+str(i),'cell_path':'phase:escape_mos0_G',
            'layer_id':layer,'outer_um':rectangle(3,3,4,4),'holes_um':[]})
    process_repair.preserve_route_ownership(source,reopened,new_route_cell='escape_mos0_G',component_id='pc_ch_00')
    assert reopened['flattened_shapes'][0]['ownership']==source['flattened_shapes'][0]['ownership']
    assert all(s['ownership']=='passive_em_pending' and s['external_em_included'] is False for s in reopened['flattened_shapes'][1:])


def route_rules():
    return {'width_um':.2,'clearance_um':.24,'wide_clearance_um':.6,'wide_threshold_um':10.,
        'source_masks':{'metal2_drw':'gds:10:0','metal2_filler':'gds:10:22',
            'via1_drw':'gds:19:0','via2_drw':'gds:29:0'}}


def test_long_metal2_policy_uses_local_conditional_values_and_filler_declaration(tmp_path,monkeypatch):
    path=tmp_path/'sg13g2_tech_default.json'
    values={'Mn_a':.2,'Mn_b':.21,'Mn_d':.144,'Mn_e':.24,'Mn_e_w':.39,'Mn_e_cr':1.,
        'Mn_f':.6,'Mn_f_w':10.,'Mn_f_cr':10.}
    path.write_text(json.dumps({'drc_rules':values}))
    declarations=tmp_path/'layers_def.drc'
    declarations.write_text('metal2_drw = get_polygons(10, 0)\nmetal2_filler = get_polygons(10, 22)\nvia1_drw = get_polygons(19, 0)\nvia2_drw = get_polygons(29, 0)\n')
    monkeypatch.setattr(process_repair,'gate_escape_rules',lambda _:dict(source_path=str(path),grid_um=.005))
    actual=process_repair.gate_metal2_rules(tmp_path)
    assert actual['width_um']==.2 and actual['clearance_um']==.24 and actual['wide_clearance_um']==.6
    assert actual['source_masks']['metal2_filler']=='gds:10:22'
    declarations.write_text(declarations.read_text().replace('metal2_filler','missing_filler'))
    with pytest.raises(ValueError,match='declaration'):process_repair.gate_metal2_rules(tmp_path)


def test_metal2_search_detours_full_foreign_polygon_and_preserves_anchors():
    pya=pytest.importorskip('pya')
    obstacle=pya.Region(pya.Box(400,0,600,800))
    before=obstacle.to_s()
    result=process_repair.plan_metal2_path([1.,5.],[9.,5.],forbidden=obstacle,
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    assert result['status']=='proposed' and result['length_um']>8.
    assert result['centerline_um'][0]==[1.,5.] and result['centerline_um'][-1]==[9.,5.]
    assert max(p[1] for p in result['centerline_um'])>8.
    assert obstacle.to_s()==before
    for a,b in zip(result['centerline_um'],result['centerline_um'][1:]):
        assert (a[0]==b[0]) != (a[1]==b[1])
        wire=pya.Region(pya.Box(round((min(a[0],b[0])-.1)/.01),round((min(a[1],b[1])-.1)/.01),
            round((max(a[0],b[0])+.1)/.01),round((max(a[1],b[1])+.1)/.01)))
        assert (wire&obstacle).is_empty()


def test_complete_foreign_wall_has_no_route_and_is_not_modified():
    pya=pytest.importorskip('pya');obstacle=pya.Region(pya.Box(400,-100,600,1100));before=obstacle.to_s()
    result=process_repair.plan_metal2_path([1.,5.],[9.,5.],forbidden=obstacle,
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    assert result['status']=='blocked' and result['reason']=='NO_CLEAR_METAL2_PATH'
    assert obstacle.to_s()==before


def test_concave_merged_wire_corridor_keeps_internal_vertices():
    pya=pytest.importorskip('pya')
    # Same causal shape as retained candidate01: merged L wires surround the
    # source, with an exit between inner vertical arms. A bbox-only graph
    # has no x coordinate in that exit and falsely declares NO_CLEAR_PATH.
    obstacle=(pya.Region(pya.Box(0,400,1200,420))+pya.Region(pya.Box(1180,0,1200,420))
        +pya.Region(pya.Box(1600,0,1620,1600))+pya.Region(pya.Box(0,1580,1620,1600))
        +pya.Region(pya.Box(0,400,20,1600))).merged()
    result=process_repair.plan_metal2_path([5.,10.],[19.,10.],forbidden=obstacle,
        bounds=[-2.,-2.,22.,18.],width_um=.2,dbu=.01)
    assert result['status']=='proposed'
    assert any(12.<p[0]<16. for p in result['centerline_um'])
    assert min(p[1] for p in result['centerline_um'])<0.


def test_resistor_can_land_along_actual_m1_without_moving_terminal_anchor():
    value={'polygon_um':rectangle(125.22,64.09,127.18,64.35),
        'position_m':[126.2e-6,64.22e-6]};before=deepcopy(value)
    foreign=rectangle(126.1,34.12,126.3,126.15)
    candidates=process_repair.resistor_escape_candidates(value,rules(),metal2_obstacles=[foreign],clearance_um=.6)
    clear=[p for p in candidates if max(xy[0] for xy in p['metal2'])<126.1-.6]
    assert clear and value==before
    for p in clear:
        m1=p['metal1'];xs=[v[0] for v in m1];ys=[v[1] for v in m1]
        assert min(127.18,max(xs))-max(125.22,min(xs))>=.16-1e-8
        assert min(64.35,max(ys))-max(64.09,min(ys))>=.16-1e-8
    assert all(p['center_um'][0]==126.2 for p in process_repair.gate_escape_candidates(value,rules()))


def test_rotated_resistor_longitudinal_search_uses_its_actual_axis():
    value={'polygon_um':rectangle(64.09,125.22,64.35,127.18),
        'position_m':[64.22e-6,126.2e-6]}
    candidates=process_repair.resistor_escape_candidates(value,rules(),
        metal2_obstacles=[rectangle(34.12,126.1,126.15,126.3)],clearance_um=.6)
    assert any(max(p[1] for p in c['metal2'])<125.5 for c in candidates)


def test_visibility_node_bound_remains_explicit():
    pya=pytest.importorskip('pya')
    result=process_repair.plan_metal2_path([1.,1.],[9.,9.],forbidden=pya.Region(pya.Box(400,400,600,600)),
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01,maximum_nodes=4)
    assert result['reason']=='ROUTE_GRAPH_BOUND' and result['visited_nodes']==0


def test_future_resistor_landing_is_reserved_before_horizontal_route():
    pya=pytest.importorskip('pya')
    reservations={'first':{'proposal':{'metal2':rectangle(.75,4.85,1.25,5.15)}},
        'later':{'proposal':{'metal2':rectangle(4.75,4.85,5.25,5.15)}}}
    before=deepcopy(reservations)
    forbidden=process_repair.reserved_landing_obstacles(reservations,current_terminal_id='first',rules=route_rules(),dbu=.01)
    assert reservations==before
    assert (forbidden&pya.Region(pya.Box(75,485,125,515))).is_empty()
    assert not (forbidden&pya.Region(pya.Box(475,485,525,515))).is_empty()
    direct=process_repair.plan_metal2_path([1.,5.],[9.,5.],forbidden=pya.Region(),
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    routed=process_repair.plan_metal2_path([1.,5.],[9.,5.],forbidden=forbidden,
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    assert direct['length_um']==8. and routed['status']=='proposed' and routed['length_um']>8.


def test_reservation_never_waives_actual_installation_collision():
    selected=proposal()
    assert screen(selected)==[]  # source-time reservation qualification
    # A later actual foreign wire invalidates installation, even if this
    # previously selected proposal carries a successful reservation record.
    errors=screen(selected,[('later_real_wire','gds:10:0',rectangle(-1.,-.1,1.,.1))])
    assert 'FOREIGN_METAL_CONTACT' in {row['code'] for row in errors}


def test_unavailable_reservation_adds_no_fake_metal_and_exact_identity_exclusion():
    pya=pytest.importorskip('pya')
    reservations={'mine':{'proposal':{'metal2':rectangle(0,0,1,1)},'intended_net':'same'},
        'other':{'proposal':{'metal2':rectangle(3,0,4,1)},'intended_net':'same'},
        'blocked':{'proposal':None}}
    forbidden=process_repair.reserved_landing_obstacles(reservations,current_terminal_id='mine',rules=route_rules(),dbu=.01)
    assert (forbidden&pya.Region(pya.Box(0,0,100,100))).is_empty()
    assert not (forbidden&pya.Region(pya.Box(300,0,400,100))).is_empty()


def bridge_fixture():
    pya=pytest.importorskip('pya');dbu=.005
    def region(points):return pya.Region(process_repair.process_routing._polygon(points,[],dbu))
    metal=[rectangle(-.145,-.145,.145,.145),rectangle(1.855,.855,2.145,1.145),
        rectangle(-.1,-.1,2.1,.1),rectangle(1.9,-.1,2.1,1.1)]
    vias=[rectangle(-.095,-.095,.095,.095),rectangle(1.905,.905,2.095,1.095)]
    rules={'source_masks':{'metal3_drw':'gds:30:0','metal3_filler':'gds:30:22',
        'via2_drw':'gds:29:0','via3_drw':'gds:49:0'},
        'via_width_um':.19,'via_clearance_um':.29,'enclosure_um':.05,
        'wire_width_um':.2,'metal_clearance_um':.6,'metal_minimum_area_um2':.144}
    return dict(metal_polygons=metal,via_polygons=vias,lower_regions=[region(metal[0]),region(metal[1])],
        shape_regions=[],rules=rules,dbu=dbu,bounds=[-1.,-1.,3.,2.]),region


def test_source_supported_two_via_m3_bridge_preserves_layer_separation():
    data,region=bridge_fixture()
    # Crossing an unrelated M2 wire is allowed only as an insulated crossing;
    # no Via2 exists there and no net connectivity is inferred by this screen.
    data['shape_regions']=[({'id':'lower_crossing','layer_id':'gds:10:0'},region(rectangle(.9,-.5,1.1,.5)))]
    assert process_repair.screen_metal3_bridge(**data)==[]


@pytest.mark.parametrize('layer,code',[
    ('gds:30:0','FOREIGN_METAL3_CONTACT_OR_CLEARANCE'),
    ('gds:30:22','FOREIGN_METAL3_CONTACT_OR_CLEARANCE'),
    ('gds:29:0','FOREIGN_VIA2_UPPER_CONTACT'),('gds:49:0','FOREIGN_VIA3_LOWER_CONTACT')])
def test_bridge_rejects_exact_foreign_drawing_filler_and_both_cut_faces(layer,code):
    data,region=bridge_fixture()
    data['shape_regions']=[({'id':'foreign','layer_id':layer},region(rectangle(.9,-.05,1.1,.05)))]
    assert code in {e['code'] for e in process_repair.screen_metal3_bridge(**data)}


def test_bridge_requires_full_enclosure_on_both_via_faces():
    data,region=bridge_fixture();data['lower_regions'][0]=region(rectangle(-.145,-.145,0.,.145))
    assert 'VIA2_LOWER_ENCLOSURE_MISSING' in {e['code'] for e in process_repair.screen_metal3_bridge(**data)}
    data,region=bridge_fixture();data['metal_polygons'][0]=rectangle(-.1,-.1,.1,.1)
    assert 'VIA2_UPPER_ENCLOSURE_MISSING' in {e['code'] for e in process_repair.screen_metal3_bridge(**data)}


def test_disconnected_metal3_pads_cannot_establish_bridge():
    data,region=bridge_fixture();data['metal_polygons']=data['metal_polygons'][:2]
    assert 'METAL3_BRIDGE_NOT_CONTINUOUS' in {e['code'] for e in process_repair.screen_metal3_bridge(**data)}


def test_bridge_via_size_and_grid_fail_closed():
    data,region=bridge_fixture();data['via_polygons'][0]=rectangle(-.09,-.095,.095,.095)
    assert 'VIA2_EXACT_SIZE_REQUIRED' in {e['code'] for e in process_repair.screen_metal3_bridge(**data)}
    data,region=bridge_fixture();data['via_polygons'][0][0][0]=-.094
    with pytest.raises(ValueError,match='grid'):process_repair.screen_metal3_bridge(**data)


def test_metal3_policy_requires_actual_via3_and_endcap_declarations(tmp_path,monkeypatch):
    from decimal import Decimal
    from metaclaw_solvers.rfic_array import physical_parallel_access
    path=tmp_path/'sg13g2_tech_default.json';path.write_text(json.dumps({'drc_rules':{'Vn_b':.22,'Vn_b1':.29}}))
    shared={k:Decimal(str(v)) for k,v in {'Vn_a':.19,'Vn_c':.005,'Vn_c1':.05,'Mn_c':.005}.items()}
    monkeypatch.setattr(physical_parallel_access,'_rules',lambda _: (shared,{'scope':'source_fixture'}))
    monkeypatch.setattr(process_repair,'gate_metal2_rules',lambda _: dict(source_path=str(path),grid_um=.005,
        width_um=.2,wide_clearance_um=.6,minimum_area_um2=.144))
    declarations=tmp_path/'layers_def.drc'
    declarations.write_text('metal2_drw = get_polygons(10, 0)\nmetal2_filler = get_polygons(10, 22)\nmetal3_drw = get_polygons(30, 0)\nmetal3_filler = get_polygons(30, 22)\nvia2_drw = get_polygons(29, 0)\nvia3_drw = get_polygons(49, 0)\n')
    (tmp_path/'sg13g2_maximal.drc').write_text('end.().output("M3.c1", "Min. Metal3 endcap enclosure of Via2 = 0.05")\n')
    actual=process_repair.gate_metal3_rules(tmp_path)
    assert actual['pad_width_um']==pytest.approx(.29) and actual['source_masks']['via3_drw']=='gds:49:0'
    declarations.write_text(declarations.read_text().replace('via3_drw','unbound_via3'))
    with pytest.raises(ValueError,match='mask'):process_repair.gate_metal3_rules(tmp_path)


def test_route_uses_exact_polygon_hole_not_filled_bbox_for_admission():
    pya=pytest.importorskip('pya')
    donut=pya.Region(pya.Box(0,0,1000,1000))-pya.Region(pya.Box(100,100,900,900))
    result=process_repair.plan_metal2_path([2.,5.],[8.,5.],forbidden=donut,
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    assert result['status']=='proposed' and result['length_um']==6.


@pytest.mark.parametrize('layer',['gds:10:0','gds:10:22','gds:19:0','gds:29:0'])
def test_foreign_drawing_filler_and_cuts_are_never_inferred_same_net(layer):
    pya=pytest.importorskip('pya');shape={'id':'other','layer_id':layer,'net':'same_intended_label'}
    obstacles=process_repair.metal2_route_obstacles([(shape,pya.Region(pya.Box(0,0,20,20)))],
        allowed_shape_ids=set(),allowed_via_ids=set(),rules=route_rules(),dbu=.01)
    assert not obstacles.is_empty()
    assert not (obstacles&pya.Region(pya.Box(0,0,20,20))).is_empty()


def test_previously_accepted_route_remains_a_foreign_obstacle_for_next_net():
    pya=pytest.importorskip('pya')
    prior={'id':'accepted_previous_wire','layer_id':'gds:10:0'}
    shape=pya.Region(pya.Box(495,-100,505,1100))
    forbidden=process_repair.metal2_route_obstacles([(prior,shape)],allowed_shape_ids={'current_endpoint'},
        allowed_via_ids=set(),rules=route_rules(),dbu=.01)
    # >10µm bbox selects conservative Mn.f spacing, even for this thin wire.
    assert forbidden.bbox().left==435 and forbidden.bbox().right==565
    result=process_repair.plan_metal2_path([1.,5.],[9.,5.],forbidden=forbidden,
        bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    assert result['status']=='blocked'


def partition(groups):
    return {'terminal_contacts':[{'id':name,'conductive_group_id':group} for name,group in groups.items()],
        'unexpected_multinet_groups':[]}


def test_reopened_partition_permits_only_selected_two_group_join():
    before=partition({'r':'a','gate':'b','gate_alias':'b','previous_r':'c','previous_gate':'c'})
    after=partition({'r':'x','gate':'x','gate_alias':'x','previous_r':'y','previous_gate':'y'})
    assert process_repair.validate_gate_route_partition(before,after,['r','gate'])


@pytest.mark.parametrize('mutation',['other_join','old_split','still_open','inventory','lost_contact'])
def test_reopened_partition_rejects_unrelated_merges_even_with_no_netname_conflict(mutation):
    before=partition({'r':'a','gate':'b','previous_r':'c','previous_gate':'c'})
    after=partition({'r':'x','gate':'x','previous_r':'y','previous_gate':'y'})
    if mutation=='other_join':after['terminal_contacts'][2]['conductive_group_id']='x'
    if mutation=='old_split':after['terminal_contacts'][2]['conductive_group_id']='z'
    if mutation=='still_open':after['terminal_contacts'][0]['conductive_group_id']='z'
    if mutation=='inventory':after['terminal_contacts'].pop()
    if mutation=='lost_contact':after['terminal_contacts'][2]['conductive_group_id']=None
    with pytest.raises(ValueError):process_repair.validate_gate_route_partition(before,after,['r','gate'])
