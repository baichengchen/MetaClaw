"""Independent finite selector-tree/control geometry and fail-closed admission."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_control_complement as subject
from metaclaw_solvers.rfic_array import phase_delay_branch as branch, physical_design

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


@pytest.fixture
def geometry():
    pytest.importorskip('pya')
    if not PDK.is_dir():pytest.skip('Local authoritative process source unavailable')
    rule=subject.rules(PDK);selected=[];pins=[]
    for i,(x,y) in enumerate(((0.,0.),(10.,0.),(0.,10.),(10.,10.))):
        polygon=[[x-.98,y-.13],[x+.98,y-.13],[x+.98,y+.13],[x-.98,y+.13]]
        selected.append({'id':f'pin{i}','layer_id':rule['lower']['masks']['metal1_drw'],'outer_um':polygon,'holes_um':[],
            'instance_id':f'r{i}','cell_path':f'top:r{i}','ownership':'passive_em_pending'})
        pins.append({'polygon_um':deepcopy(polygon),'position_m':[x*1e-6,y*1e-6,0.]})
    return selected,pins,deepcopy(selected),rule


def plan(case,control=None):
    selected,pins,shapes,rule=case
    return subject.plan_tree(selected,pins,shapes,rule=rule,dbu=.005,bounds=[-3.,-3.,13.,13.],control=control)


def test_expected_tree_partitions_have_independent_answers():
    assert subject.expected_groups()==[[0,1,2,3]]
    assert subject.expected_groups({'kind':'edge','index':0})==[[0,1,3],[2]]
    assert subject.expected_groups({'kind':'edge','index':1})==[[0,1,2],[3]]
    assert subject.expected_groups({'kind':'edge','index':2})==[[0,2],[1,3]]
    for i in range(4):assert subject.expected_groups({'kind':'via1','index':i})==sorted([[i],[j for j in range(4) if j!=i]])


@pytest.mark.parametrize('control,groups,edges',[
    (None,[[0,1,2,3]],[(0,2),(1,3),(0,1)]),
    ({'kind':'edge','index':0},[[0,1,3],[2]],[(1,3),(0,1)]),
    ({'kind':'edge','index':1},[[0,1,2],[3]],[(0,2),(0,1)]),
    ({'kind':'edge','index':2},[[0,2],[1,3]],[(0,2),(1,3)]),
    ({'kind':'via1','index':0},[[0],[1,2,3]],[(1,3),(2,1)]),
    ({'kind':'via1','index':1},[[0,2,3],[1]],[(0,2),(0,3)]),
    ({'kind':'via1','index':2},[[0,1,3],[2]],[(1,3),(0,1)]),
    ({'kind':'via1','index':3},[[0,1,2],[3]],[(0,2),(0,1)]),
])
def test_actual_pair_edge_api_preserves_each_tree_control_and_other_groups(control,groups,edges):
    tids=['r0.PLUS0','r1.PLUS0','r2.PLUS0','r3.PLUS0']
    before={t:f'n{i}' for i,t in enumerate(tids)}
    before.update({'gate':'gate_net','body':'body_net','SEL':'selector_net','floating':None})
    # Include old native metal and primitive terminals attached to each source.
    before.update({f'old_region_{i}':f'n{i}' for i in range(4)})
    after=deepcopy(before)
    for gi,group in enumerate(groups):
        for i in group:after[tids[i]]=after[f'old_region_{i}']=f'expected_group_{gi}'
    actual=subject.partition_edges(tids,control)
    assert actual==[(tids[a],tids[b]) for a,b in edges]
    branch.check_partition(before,after,actual)
    wrong=deepcopy(after);wrong['body']=wrong[tids[0]]
    with pytest.raises(ValueError,match='outside declared unions'):branch.check_partition(before,wrong,actual)
    wrong=deepcopy(after);wrong['old_region_0']='lost_original_region_partition'
    with pytest.raises(ValueError,match='outside declared unions'):branch.check_partition(before,wrong,actual)
    if control:
        wrong=deepcopy(after)
        for i in range(4):wrong[tids[i]]=wrong[f'old_region_{i}']='illegally_bypassed_control'
        with pytest.raises(ValueError,match='outside declared unions'):branch.check_partition(before,wrong,actual)


@pytest.mark.parametrize('value',[False,{}, {'kind':'via1','index':True},{'kind':'via1','index':4},
    {'kind':'edge','index':3},{'kind':'via2','index':4},{'kind':'via2','index':True},
    {'kind':'contact','index':0},{'kind':'via1','index':0,'extra':1}])
def test_unknown_control_rejected(value):
    with pytest.raises(ValueError):subject.control_spec(value)


def layer_region(result,layer):
    import pya
    out=pya.Region()
    for s in result['installed']:
        if s['layer_id']==layer:out+=branch._region(s,.005)
    return out.merged()


def test_pure_actual_rules_positive_tree_and_every_discriminating_control(geometry):
    positive=plan(geometry);assert positive['status']=='proposed',positive
    assert positive['new_via_count']==4
    masks=geometry[3]['wire']['source_masks'];m2=masks['metal2_drw'];v1=masks['via1_drw'];m1=geometry[3]['lower']['masks']['metal1_drw']
    landings=[subject._r(p['metal2'],.005) for p in positive['landings']]
    upper=layer_region(positive,m2)
    assert subject._membership(upper,landings)==[[0,1,2,3]]
    for i in range(4):
        control=plan(geometry,{'kind':'via1','index':i});assert control['status']=='proposed'
        assert control['landings']==positive['landings'] and control['edges']==positive['edges']
        assert (layer_region(control,m1)^layer_region(positive,m1)).is_empty()
        assert (layer_region(control,m2)^upper).is_empty()
        delta=layer_region(positive,v1)-layer_region(control,v1)
        assert (delta^subject._r(positive['landings'][i]['via1'],.005)).is_empty()
        assert control['new_via_count']==3
    answers=[[[0,1,3],[2]],[[0,1,2],[3]],[[0,2],[1,3]]]
    for i,answer in enumerate(answers):
        control=plan(geometry,{'kind':'edge','index':i});assert control['status']=='proposed'
        assert (layer_region(control,m1)^layer_region(positive,m1)).is_empty()
        assert (layer_region(control,v1)^layer_region(positive,v1)).is_empty()
        assert subject._membership(layer_region(control,m2),landings)==answer
        assert (layer_region(control,m2)-upper).is_empty()
        assert (upper-layer_region(control,m2)).area()>0
        assert all((subject._r(p['metal2'],.005)&(upper-layer_region(control,m2))).is_empty() for p in positive['landings'])


@pytest.mark.parametrize('kind',['metal2_drw','metal2_filler','via2_drw','via1_drw'])
def test_full_foreign_polygon_blocks_landing_without_writing(geometry,kind):
    selected,pins,shapes,rule=geometry
    shapes.append({'id':'foreign','layer_id':rule['wire']['source_masks'][kind],'outer_um':[[-2,-2],[2,-2],[2,2],[-2,2]],'holes_um':[]})
    result=plan(geometry)
    assert result['status']=='blocked' and result['reason']=='NO_CLEAR_SEL_N_VIA1_LANDING'
    assert result['endpoint_index']==0 and any(a['diagnostics'] for a in result['landing_attempts'])
    assert 'installed' not in result


def test_lower_filler_blocks_even_if_short_helper_only_knows_drawing(geometry):
    selected,pins,shapes,rule=geometry
    shapes.append({'id':'filler','layer_id':rule['lower']['masks']['metal1_filler'],'outer_um':[[-2,-2],[2,-2],[2,2],[-2,2]],'holes_um':[]})
    result=plan(geometry)
    assert result['status']=='blocked'
    assert any(d['code']=='LOWER_FOREIGN_DRAWING_OR_FILLER' for a in result['landing_attempts'] for d in a['diagnostics'])


def test_no_free_corridor_is_assumed(geometry):
    selected,pins,shapes,rule=geometry
    shapes.append({'id':'wall','layer_id':rule['wire']['source_masks']['metal2_drw'],
        'outer_um':[[4.,-3.],[6.,-3.],[6.,13.],[4.,13.]],'holes_um':[]})
    shapes.append({'id':'upper_wall','layer_id':rule['bridge']['source_masks']['metal3_drw'],
        'outer_um':[[4.,-3.],[6.,-3.],[6.,13.],[4.,13.]],'holes_um':[]})
    result=plan(geometry)
    assert result['status']=='blocked' and result['reason']=='NO_CLEAR_METAL3_BRIDGE'
    assert result['edge_index']==2 and 'installed' not in result


def test_long_thin_trace_is_not_a_ten_micron_wide_obstacle(geometry):
    from metaclaw_solvers.rfic_array import process_repair
    wire=geometry[3]['wire'];dbu=.005
    shape={'id':'long_thin','layer_id':wire['source_masks']['metal2_drw'],
        'outer_um':[[4.9,-3.],[5.1,-3.],[5.1,12.5],[4.9,12.5]],'holes_um':[]}
    regions=[(shape,branch._region(shape,dbu))]
    old=process_repair.metal2_route_obstacles(regions,allowed_shape_ids=set(),allowed_via_ids=set(),rules=wire,dbu=dbu)
    new=subject._metal2_obstacles(regions,wire_rule=wire,dbu=dbu)
    args={'bounds':[-3.,-3.,13.,13.],'width_um':.2,'dbu':dbu}
    assert process_repair.plan_metal2_path([0.,0.],[10.,0.],forbidden=old,**args)['status']=='blocked'
    detour=process_repair.plan_metal2_path([0.,0.],[10.,0.],forbidden=new,**args)
    assert detour['status']=='proposed'
    assert max(p[1] for p in detour['centerline_um'])>12.5+.24
    assert (subject._path_region(detour['centerline_um'],.2,dbu)&new).is_empty()
    assert subject._wide_material(regions[0][1],wire_rule=wire,dbu=dbu).is_empty()


@pytest.mark.parametrize('kind',['metal2_drw','metal2_filler'])
def test_actual_wide_material_keeps_full_wide_clearance(geometry,kind):
    wire=geometry[3]['wire'];dbu=.005
    shape={'id':'wide','layer_id':wire['source_masks'][kind],
        'outer_um':[[-6.,-6.],[6.,-6.],[6.,6.],[-6.,6.]],'holes_um':[]}
    region=branch._region(shape,dbu)
    assert not subject._wide_material(region,wire_rule=wire,dbu=dbu).is_empty()
    forbidden=subject._metal2_obstacles([(shape,region)],wire_rule=wire,dbu=dbu)
    probe=subject._r([[6.39,-.01],[6.41,-.01],[6.41,.01],[6.39,.01]],dbu)
    assert not (forbidden&probe).is_empty() # .40 clearance is insufficient here.


def test_retained18_disconnected_metal2_requires_screened_layer_crossing():
    from metaclaw_solvers.rfic_array import process_repair,process_stack
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained blocked18 unavailable')
    root=Path(pointer.read_text().strip());path=root/'phase-sel-complement-positive-18/process-geometry.json'
    if not path.is_file():pytest.skip('Retained blocked18 unavailable')
    if not (root/'phase-sel-complement-source-diagnosis-01/summary.json').is_file():pytest.skip('Independent retained diagnosis265 unavailable')
    data=json.loads(path.read_text());master=next(iter(data['masters'].values()));record=master['manifest'][subject.KEY]
    frozen=record['plan'];assert frozen['reason']=='NO_CLEAR_METAL2_PATH' and frozen['edge_index']==0
    rule=subject.rules(PDK);wire=rule['wire'];dbu=master['scene']['source']['precision_m']*1e6
    shapes=list(physical_design.component_shapes(branch._candidate(master['scene'],master['manifest'],process_stack.manifest(PDK)),master['manifest']['component_id']))
    regions=[(s,branch._region(s,dbu)) for s in shapes]
    old=process_repair.metal2_route_obstacles(regions,allowed_shape_ids=set(),allowed_via_ids=set(),rules=wire,dbu=dbu)
    new=subject._metal2_obstacles(regions,wire_rule=wire,dbu=dbu)
    for i in (1,3):
        keepout=subject._r(frozen['landings'][i]['metal2'],dbu).sized(round(wire['wide_clearance_um']/dbu))
        old+=keepout;new+=keepout
    start=frozen['landings'][0]['center_um'];end=frozen['landings'][2]['center_um']
    args={'bounds':master['scene']['bounds_um'],'width_um':wire['width_um'],'dbu':dbu}
    assert process_repair.plan_metal2_path(start,end,forbidden=old.merged(),**args)['status']=='blocked'
    result=process_repair.plan_metal2_path(start,end,forbidden=new.merged(),**args)
    # Actual source diagnosis265 independently found different free components.
    assert result['status']=='blocked' and result['reason']=='NO_CLEAR_METAL2_PATH'
    diagnosis=json.loads((root/'phase-sel-complement-source-diagnosis-01/summary.json').read_text())
    assert diagnosis['same_free_component'] is False and diagnosis['endpoint_components']==[[12],[9]]
    upper=[subject._r(p['metal2'],dbu) for p in frozen['landings']]
    bridge=subject._bridge_path(0,2,frozen['landings'],upper,regions,[],rule=rule,dbu=dbu,bounds=master['scene']['bounds_um'])
    assert bridge['status']=='proposed',bridge
    assert bridge['layer']=='metal3' and bridge['screen_diagnostics']==[]
    # Exercise every later edge, not only the diagnosed first bridge.
    selected=record['source_shapes'];tids=record['terminal_ids']
    pins=[next(t for t in master['manifest']['terminals'] if t['id']==tid) for tid in tids]
    tree=subject.plan_tree(selected,pins,shapes,rule=rule,dbu=dbu,bounds=master['scene']['bounds_um'])
    assert tree['status']=='proposed',tree
    assert tree['edge_layers'][0]=='metal3' and len(tree['edges'])==3


def test_actual_pin_polygon_binding_not_centroid_only(geometry):
    geometry[1][0]['polygon_um'][0][0]-=.005
    with pytest.raises(ValueError,match='Complete pin'):plan(geometry)


def test_off_grid_terminal_rejected(geometry):
    geometry[1][0]['position_m'][0]=.001e-6
    with pytest.raises(ValueError,match='off fabrication grid'):plan(geometry)


def test_bent_edge_gap_partition_alone_does_not_admit_narrow_tip(geometry):
    import pya
    dbu=.005;wire=geometry[3]['wire']
    def box(x0,y0,x1,y1):return subject._r([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],dbu)
    left=box(-2.,0.,0.,2.);right=box(8.,2.5,10.,3.5)
    whole=(left+box(0.,0.,4.,.2)+box(3.8,0.,4.,3.)+box(3.8,2.8,8.,3.)+right).merged()
    assert not subject._opened_geometry_errors(whole,wire_rule=wire,dbu=dbu)
    # Cutting across the inside of the bend creates the intended graph split,
    # but leaves a 0.10um-wide tip above y2.795 on the original 0.20um rail.
    opened=(whole-box(3.9,2.795,4.5,3.005)).merged()
    assert subject._membership(opened,[left,right])==[[0],[1]]
    assert all(p.area()*dbu**2>=wire['minimum_area_um2'] for p in opened.each())
    errors=subject._opened_geometry_errors(opened,wire_rule=wire,dbu=dbu)
    assert any(d['code']=='CONTROL_METAL_WIDTH' for d in errors)
    # The same source-rule gap farther along the straight span is admissible.
    good=(whole-box(5.,2.795,5.6,3.005)).merged()
    assert subject._membership(good,[left,right])==[[0],[1]]
    assert not subject._opened_geometry_errors(good,wire_rule=wire,dbu=dbu)


def test_control_geometry_rejects_close_components_and_same_piece_notch(geometry):
    wire=geometry[3]['wire'];dbu=.005
    def box(x0,y0,x1,y1):return subject._r([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],dbu)
    separated=(box(0.,0.,2.,2.)+box(2.3,0.,4.3,2.)).merged()
    assert any(d['code']=='CONTROL_INTER_PIECE_SPACING' for d in subject._opened_geometry_errors(separated,wire_rule=wire,dbu=dbu))
    # A wide U has ample area/width but its 0.10um interior opening violates Mn.b.
    notched=(box(0.,0.,2.,2.)-box(.95,.5,1.05,2.)).merged()
    assert any(d['code']=='CONTROL_METAL_NOTCH' for d in subject._opened_geometry_errors(notched,wire_rule=wire,dbu=dbu))


def _bridge_fixture(geometry):
    geometry=deepcopy(geometry);rule=geometry[3]
    geometry[2].append({'id':'M2_wall','layer_id':rule['wire']['source_masks']['metal2_drw'],
        'outer_um':[[4.,-3.],[6.,-3.],[6.,13.],[4.,13.]],'holes_um':[]})
    return geometry


def test_real_layer_bridge_and_independent_via2_and_wire_controls(geometry):
    case=_bridge_fixture(geometry);positive=plan(case)
    assert positive['status']=='proposed',positive
    assert positive['edge_layers']==['metal2','metal2','metal3']
    assert positive['via2_endpoint_indices']==[0,1] and positive['new_via_count']==6
    masks=case[3]['bridge']['source_masks'];m2=masks['metal2_drw'];m3=masks['metal3_drw'];v2=masks['via2_drw']
    upper=[subject._r(p['metal2'],.005) for p in positive['landings']]
    for index in (0,1):
        control={'kind':'via2','index':index};negative=plan(case,control)
        assert negative['status']=='proposed',negative
        assert negative['expected_endpoint_groups']==[[0,2],[1,3]]
        assert negative['new_via_count']==5
        for layer in (m2,m3):assert (layer_region(positive,layer)^layer_region(negative,layer)).is_empty()
        expected=subject._r(subject._square(positive['landings'][index]['center_um'],case[3]['bridge']['via_width_um'],.005),.005)
        assert ((layer_region(positive,v2)-layer_region(negative,v2))^expected).is_empty()
        cuts=[branch._region(s,.005) for s in negative['installed'] if s['role']=='via2']
        assert subject._layer_membership(layer_region(negative,m2),layer_region(negative,m3),cuts,upper)==[[0,2],[1,3]]
        # Saved native observations use nonempty scoped identities (e.g.
        # saved.c0.n9), not integer group indices; zero is not observed support.
        tids=['a','b','c','d'];old={t:f'saved.c0.n{i}' for i,t in enumerate(tids)}
        new={'a':'saved.c0.n10','c':'saved.c0.n10','b':'saved.c0.n11','d':'saved.c0.n11'}
        branch.check_partition(old,new,subject.partition_edges(tids,control,positive['edge_layers']))
        with pytest.raises(ValueError):branch.check_partition(old,{t:'saved.c0.n10' for t in tids},subject.partition_edges(tids,control,positive['edge_layers']))
    with pytest.raises(ValueError,match='installed Via2'):plan(case,{'kind':'via2','index':2})
    for index in range(3):
        negative=plan(case,{'kind':'edge','index':index});assert negative['status']=='proposed',negative
        assert (layer_region(positive,v2)^layer_region(negative,v2)).is_empty()
        cuts=[branch._region(s,.005) for s in negative['installed'] if s['role']=='via2']
        assert subject._layer_membership(layer_region(negative,m2),layer_region(negative,m3),cuts,upper)==subject.expected_groups({'kind':'edge','index':index})


@pytest.mark.parametrize('kind',['metal3_drw','metal3_filler','via2_drw','via3_drw'])
def test_upper_bridge_rejects_foreign_endpoint_material(geometry,kind):
    case=_bridge_fixture(geometry);rule=case[3]
    # Direct bridge test keeps the Via1 source unchanged: this is an upper-layer blocker.
    positive=plan(case);assert positive['status']=='proposed'
    landings=positive['landings'];upper=[subject._r(p['metal2'],.005) for p in landings]
    foreign={'id':'foreign_upper','layer_id':rule['bridge']['source_masks'][kind],
        'outer_um':[[-.3,-.3],[.3,-.3],[.3,.3],[-.3,.3]],'holes_um':[]}
    rows=[(s,branch._region(s,.005)) for s in [*case[2],foreign]]
    result=subject._bridge_path(0,1,landings,upper,rows,[],rule=rule,dbu=.005,bounds=[-3.,-3.,13.,13.])
    assert result['status']=='blocked'


def test_via2_requires_entire_finite_lower_face(geometry):
    case=_bridge_fixture(geometry);positive=plan(case);assert positive['status']=='proposed'
    rule=case[3];landings=positive['landings'];upper=[subject._r(p['metal2'],.005) for p in landings]
    # Preserve center containment but remove a full enclosure edge.
    upper[0]=subject._r([[-.25,-.1],[.25,-.1],[.25,.145],[-.25,.145]],.005)
    result=subject._bridge_path(0,1,landings,upper,[(s,branch._region(s,.005)) for s in case[2]],[],
        rule=rule,dbu=.005,bounds=[-3.,-3.,13.,13.])
    assert result['status']=='blocked' and any(d['code']=='VIA2_LOWER_ENCLOSURE_MISSING' for d in result['screen_diagnostics'])


def test_layer_crossing_without_cut_is_never_a_conductive_join(geometry):
    import pya
    left=subject._r([[-1.,-.2],[1.,-.2],[1.,.2],[-1.,.2]],.005)
    right=subject._r([[9.,-.2],[11.,-.2],[11.,.2],[9.,.2]],.005)
    upper=subject._r([[-1.,-.2],[11.,-.2],[11.,.2],[-1.,.2]],.005)
    # Upper metal overlaps both lower faces but no cut means no connection.
    assert subject._layer_membership(left+right,upper,[],[left,right]) is None
    cuts=[subject._r(subject._square([x,0.],.19,.005),.005) for x in (0.,10.)]
    assert subject._layer_membership(left+right,upper,cuts,[left,right])==[[0,1]]


@pytest.fixture(scope='module')
def retained17():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual stem17 unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-sel-stem-positive-17';read=root/'phase-sel-stem-readback-17'
    if not (read/'positive-summary.yaml').is_file():pytest.skip('Actual admitted stem17 has not completed; cannot generate18')
    candidate=json.loads((base/'process-geometry.json').read_text());master=next(iter(candidate['masters'].values()))
    ob=json.loads((read/'positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(read/'positive-summary.yaml',max_bytes=64*1024**2)
    negative=yaml_io.read_yaml(read/'conductor-open-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-sel-stem-main_core-17/process-rule-result.yaml',max_bytes=64*1024**2)
    return base,master,ob,summary,drc,negative


@pytest.mark.parametrize('change',['source','missing_control','no_main_core','wrong_pin'])
def test_actual17_prerequisite_and_endpoint_identity_fail_closed(retained17,tmp_path,change):
    base,master,ob,summary,drc,negative=deepcopy(retained17)
    copied=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copied['gds_path'];before=gds.read_bytes()
    if change=='source':summary['expected_topology_observed']=False
    if change=='missing_control':negative['expected_topology_observed']=False
    if change=='no_main_core':drc['violation_count']=1
    if change=='wrong_pin':next(t for t in copied['manifest']['terminals'] if t['id'].endswith(subject.ROLES[0]))['circuit_binding']['pin']='2'
    with pytest.raises(ValueError):subject.join_sel_complement(copied['scene'],copied['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=negative)
    assert gds.read_bytes()==before


def test_actual17_production_entrypoint_retains_exact_blocker_or_screened_masks(retained17,tmp_path):
    base,master,ob,summary,drc,negative=retained17;copied=physical_design.copy_master(master,base,tmp_path)
    gds=tmp_path/copied['gds_path'];before=gds.read_bytes()
    scene,manifest=subject.join_sel_complement(copied['scene'],copied['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=negative)
    record=manifest[subject.KEY]
    assert all(manifest[k]==v for k,v in master['manifest'].items())
    if record['status']=='blocked':
        assert gds.read_bytes()==before and scene==copied['scene'] and record['source_geometry_modified'] is False
        assert record['plan']['status']=='blocked' or record['reason']=='REOPENED_COMPLEMENT_REJECTED'
    else:
        assert record['status']=='generated_sel_complement_tree' and record['source_geometry_modified'] is True
        assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['complete_original_masks_preserved']
        assert Path(record['baseline_gds']).read_bytes()==before
    assert record['physical_qualified'] is False and record['body_access_verified'] is False
