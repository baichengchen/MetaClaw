"""Independent BEOL conductor controls; no semiconductor or RF qualification."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import process_repair as subject,process_routing


def partition(groups):
    return {'terminal_contacts':[{'id':key,'conductive_group_id':value} for key,value in groups.items()],
        'unexpected_multinet_groups':[]}


def fixture():
    ids=[f'body{i}' for i in range(8)]
    before=partition({**{name:name for name in ids},'gate':'gate','resistor':'gate','hard_ground':'gnd'})
    after=partition({**{name:'trunk' if i<3 else name for i,name in enumerate(ids)},
        'gate':'unchanged_gate','resistor':'unchanged_gate','hard_ground':'unchanged_gnd'})
    return before,after,ids


def test_only_admitted_body_groups_may_merge_including_an_intermediate_landing():
    before,after,ids=fixture()
    assert subject.validate_body_trunk_partition(before,after,ids,joined_endpoints=ids[:2])


@pytest.mark.parametrize('change',['ground_short','gate_short','gate_split','body_contact_lost','inventory',
    'different_intent','unjoined','duplicate_endpoint','duplicate_body'])
def test_shared_native_substrate_cannot_hide_unrelated_beol_partition_damage(change):
    before,after,ids=fixture();joined=ids[:2]
    lookup={r['id']:r for r in after['terminal_contacts']}
    if change=='ground_short':lookup['hard_ground']['conductive_group_id']='trunk'
    if change=='gate_short':lookup['gate']['conductive_group_id']=lookup['resistor']['conductive_group_id']='trunk'
    if change=='gate_split':lookup['gate']['conductive_group_id']='separate'
    if change=='body_contact_lost':lookup['body7']['conductive_group_id']=None
    if change=='inventory':after['terminal_contacts'].pop()
    if change=='different_intent':after['unexpected_multinet_groups']=[{'net_labels':['0','SUBSTRATE']}]
    if change=='unjoined':lookup['body1']['conductive_group_id']='separate'
    if change=='duplicate_endpoint':joined=[ids[0],ids[0]]
    if change=='duplicate_body':ids[-1]=ids[0]
    with pytest.raises(ValueError):subject.validate_body_trunk_partition(before,after,ids,joined_endpoints=joined)


def geometry_case():
    pytest.importorskip('pya')
    stack={'stack_id':'independent_beol_fixture','fabrication_grid_m':5e-9,
        'layers':[{'id':'process:Metal2','name':'Metal2','gds_layer':10,'datatype':0,
            'role':'conductor','z_min_m':0.,'thickness_m':.5e-6}]}
    def shape(name,x0,y0,x1,y1):return {'id':name,'layer_id':'gds:10:0','holes_um':[],
        'outer_um':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'ownership':'passive_em_pending'}
    shapes=[shape('pad'+str(i),i*2.,0.,i*2.+.5,.5) for i in range(8)]
    pins=[{'id':'body'+str(i),'physical_layer_id':'process:Metal2',
        'polygon_um':deepcopy(s['outer_um']),'circuit_binding':{'net':'SUBSTRATE'}} for i,s in enumerate(shapes)]
    shapes.append(shape('ground',0.,2.,14.5,2.5))
    pins.append({'id':'ground','physical_layer_id':'process:Metal2',
        'polygon_um':deepcopy(shapes[-1]['outer_um']),'circuit_binding':{'net':'0'}})
    wires=[shape('wire'+str(i),i*2.+.25,.15,(i+1)*2.+.25,.35) for i in range(7)]
    def audit(values):return process_routing.audit_geometry(stack,values,pins,geometry_precision_m=5e-9)
    return shapes,wires,pins,audit


def test_actual_metal_tree_and_missing_segment_have_distinct_beol_outcomes():
    shapes,wires,pins,audit=geometry_case();before=audit(shapes);after=audit(shapes+wires)
    ids=[p['id'] for p in pins[:-1]]
    assert subject.validate_body_trunk_partition(before,after,ids,joined_endpoints=[ids[0],ids[-1]])
    assert len({p['conductive_group_id'] for p in after['terminal_contacts'][:-1]})==1
    missing=audit(shapes+wires[:3]+wires[4:])
    assert len({p['conductive_group_id'] for p in missing['terminal_contacts'][:-1]})==2
    with pytest.raises(ValueError,match='disconnected'):
        subject.validate_body_trunk_partition(before,missing,ids,joined_endpoints=[ids[0],ids[-1]])
    assert not after['unexpected_multinet_groups']
    assert next(p for p in after['terminal_contacts'] if p['id']=='ground')['conductive_group_id']!=after['terminal_contacts'][0]['conductive_group_id']


@pytest.mark.parametrize('mask',['gds:10:0','gds:10:22','gds:19:0','gds:29:0'])
def test_body_intent_does_not_bypass_foreign_metal_filler_or_cut(mask):
    pya=pytest.importorskip('pya')
    rules={'source_masks':{'metal2_drw':'gds:10:0','metal2_filler':'gds:10:22',
        'via1_drw':'gds:19:0','via2_drw':'gds:29:0'},
        'wide_threshold_um':10.,'wide_clearance_um':.6,'clearance_um':.24}
    actual=pya.Region(pya.Box(400,-100,600,1100))
    obstacle=subject.metal2_route_obstacles([({'id':'foreign','layer_id':mask,'net':'SUBSTRATE'},actual)],
        allowed_shape_ids=set(),allowed_via_ids=set(),rules=rules,dbu=.01)
    route=subject.plan_metal2_path([1.,5.],[9.,5.],forbidden=obstacle,bounds=[0.,0.,10.,10.],width_um=.2,dbu=.01)
    assert route['status']=='blocked'


def residual_fixture():
    ids=[f'body{i}' for i in range(8)]
    before=partition({**{name:'isolated' if i==0 else 'seven' for i,name in enumerate(ids)},'gate':'gate'})
    for row in before['terminal_contacts']:row['contact_status']='resolved'
    landings={name:{'anchor_um':[i*2.,0.],'intended_net':'SUBSTRATE'} for i,name in enumerate(ids)}
    return before,ids,landings


def test_residual_bridge_pairs_come_only_from_actual_two_group_partition():
    before,ids,landings=residual_fixture();original=deepcopy(before)
    pairs=subject.body_bridge_pairs(before,ids,landings)
    assert pairs==[('body0',f'body{i}') for i in range(1,8)]
    assert before==original
    # Native shared-pwell equality is not an argument to this selector.
    for row in before['terminal_contacts']:row['native_net_id']='same_pwell'
    assert subject.body_bridge_pairs(before,ids,landings)==pairs


@pytest.mark.parametrize('fault',['ground','missing','one_group','three_groups','duplicate','multinet'])
def test_residual_bridge_refuses_unverified_or_wrong_partition(fault):
    before,ids,landings=residual_fixture()
    if fault=='ground':landings['body0']['intended_net']='0'
    if fault=='missing':before['terminal_contacts'][0]['contact_status']='missing_or_ambiguous'
    if fault=='one_group':before['terminal_contacts'][0]['conductive_group_id']='seven'
    if fault=='three_groups':before['terminal_contacts'][1]['conductive_group_id']='third'
    if fault=='duplicate':ids[-1]=ids[0]
    if fault=='multinet':before['unexpected_multinet_groups']=[{'net_labels':['0','SUBSTRATE']}]
    with pytest.raises(ValueError):subject.body_bridge_pairs(before,ids,landings)


def test_actual_two_via_body_bridge_and_deleted_cut_distinguish_metal_from_pwell():
    pytest.importorskip('pya')
    shapes,wires,pins,_=geometry_case()
    stack={'stack_id':'independent_m2_via2_m3','fabrication_grid_m':5e-9,'layers':[
        {'id':'process:Metal2','name':'Metal2','gds_layer':10,'role':'conductor','z_min_m':0.,'thickness_m':.5e-6},
        {'id':'process:Via2','name':'Via2','gds_layer':29,'role':'via','z_min_m':.5e-6,'thickness_m':.2e-6},
        {'id':'process:Metal3','name':'Metal3','gds_layer':30,'role':'conductor','z_min_m':.7e-6,'thickness_m':.5e-6}]}
    def shape(name,layer,x0,y0,x1,y1):return {'id':name,'layer_id':layer,'holes_um':[],
        'outer_um':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'ownership':'passive_em_pending'}
    # All seven accesses on the right are already hard-metal-connected.
    original=shapes+wires[1:]
    bridge=[shape('body_bridge','gds:30:0',.105,.105,2.395,.395),
        shape('body_cut0','gds:29:0',.155,.155,.345,.345),
        shape('body_cut1','gds:29:0',2.155,.155,2.345,.345)]
    def audit(values):return process_routing.audit_geometry(stack,values,pins,geometry_precision_m=5e-9)
    before=audit(original);after=audit(original+bridge);ids=[p['id'] for p in pins[:-1]]
    assert len({p['conductive_group_id'] for p in before['terminal_contacts'][:-1]})==2
    assert subject.validate_body_trunk_partition(before,after,ids,joined_endpoints=ids[:2])
    assert len(after['via_continuity'])==2 and all(v['conductive_union_admitted'] for v in after['via_continuity'])
    assert len({p['conductive_group_id'] for p in after['terminal_contacts'][:-1]})==1
    missing=audit(original+bridge[:-1])
    assert len({p['conductive_group_id'] for p in missing['terminal_contacts'][:-1]})==2
    with pytest.raises(ValueError,match='disconnected'):
        subject.validate_body_trunk_partition(before,missing,ids,joined_endpoints=ids[:2])
    assert not after['unexpected_multinet_groups']


@pytest.mark.parametrize('options',[
    {'body_escapes':1},{'body_metal2_trunk':'true'},{'body_metal3_bridge':True},
    {'body_escapes':True},{'body_metal2_trunk':True},{'body_variant':'ground_is_substrate'},
    {'body_variant':'common_substrate_finite_return_v1','body_escapes':True,'gate_metal3_bridge':True}])
def test_build_body_options_fail_before_directory_or_process_mutation(tmp_path,options):
    from metaclaw_solvers.rfic_array import physical_components,physical_design
    destination=tmp_path/'unchanged'
    with pytest.raises(ValueError):physical_components.build_phase_cell({},destination,pdk_source=tmp_path,**options)
    with pytest.raises(ValueError):physical_design.build({},destination,pdk_source=tmp_path,
        **{'phase_'+key:value for key,value in options.items()})
    assert not destination.exists()


def test_default_body_options_preserve_legacy_and_complete_explicit_recipe_is_admitted():
    from metaclaw_solvers.rfic_array.physical_components import validate_body_repair_options
    validate_body_repair_options()
    validate_body_repair_options(body_variant='common_substrate_finite_return_v1',
        access_variant='parallel_fingers_v1',gate_metal3_bridge=True,
        body_escapes=True,body_metal2_trunk=True,body_metal3_bridge=True)
