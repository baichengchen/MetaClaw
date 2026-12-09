"""Actual geometry-kernel file-consistency boundary; all inputs synthetic."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign.tests.test_process_common_bias_evidence import supplied_common_bias
from metaclaw_core.rfdesign import process_evidence
from metaclaw_solvers.rfic_array import process_evidence_export as export,driver_common_bias_return as bias,driver_output_access as output


def sample(gap=False):
    q,o=supplied_common_bias();a=o['assessment'];m=a['original_conductor_support'];oldnets=['old.n0','old.endpoint_b']
    if gap:
        o['saved_inventory']['nets'].append(dict(id='saved.c0.n3',name='SYNTHETIC_GND',circuit_id='saved.c0'))
        m['net_map'][oldnets[1]]='saved.c0.n3';m['diagnostics']=[];m['full_polygons_and_partition_preserved']=True
        m['polygon_support'][-1]['support']['net_ids']=['saved.c0.n3'];a['accepted_declared_union']=[]
    current=[m['net_map'][n] for n in oldnets];a['wire_gap']=gap;a['native_endpoint_relation']='DISTINCT_SAVED_NATIVE_NETS' if gap else 'SAME_SAVED_NATIVE_NET'
    q['context']['wire_gap']=gap
    original=dict(request_binding=deepcopy(q['context']['baseline_request_binding']),saved_inventory={'devices':[]},native_regions=[])
    for g in a['primitive_correspondence']['groups']:
        for ref in g['source_devices']:
            d=deepcopy(next(d for d in o['saved_inventory']['devices'] if d['id']==g['parent_devices'][0]['device_id']));d['id']=ref['device_id']
            for t in d['terminals']:t['net_id']=t['net_id'].replace('saved.c0.n','old.n')
            original['saved_inventory']['devices'].append(d)
    for row in m['polygon_support']:
        original['native_regions'].append(dict(net_id=row['source_native_net'],native_layer_symbol=row['symbol'],polygons=[deepcopy(row['parent_polygon'])]))
    def shape(id,left,right):return dict(id=id,layer_id='gds:8:0',outer_um=[[left*.001,0],[left*.001,.01],[right*.001,.01],[right*.001,0]],holes_um=[])
    endpoints=[dict(id=bias.ENDPOINTS[0],native_net_id=oldnets[0],faces=[shape('vss',0,10)]),dict(id=bias.ENDPOINTS[1],native_net_id=oldnets[1],faces=[shape('gnd',20,30)])]
    installed=[shape('finite_return_wire_0',8,14),shape('finite_return_wire_1',16,22)] if gap else [shape('finite_return_wire_0',8,22)]
    regions=[]
    for index,(left,right) in enumerate([(0,14),(16,30)] if gap else [(0,30)]):
        region=deepcopy(o['native_regions'][0]);region.update(native_layer_symbol='metal1_con',net_id=current[index],polygons=[output._poly(shape('region',left,right),.001)])
        regions.append(region)
    o['native_regions']=regions
    faces=[e['faces'][0] for e in endpoints]+installed
    a['semantic_metal1_support']=[dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=[current[1] if gap and i in (1,3) else current[0]],
        polygon_dbu=output._poly(s,.001),native_layer_symbol='metal1_con',native_domain_id=None,physical_qualified=False) for i,s in enumerate(faces)]
    a['hard_metal_path']=bias._metal_support(endpoints,installed,regions)
    source=dict(schema=bias.SCHEMA,version=bias.VERSION,status='generated_finite_return_unlowered',scope=bias.SCOPE,baseline_request_binding=original['request_binding'],
        endpoints=endpoints,plan=dict(status='proposed',expected_old_net_union=[] if gap else oldnets,installed=installed),rules={'masks':{'metal1_drw':'gds:8:0'}},**bias._claims())
    source['wire_gap']=gap
    return q,o,source,export._SELECTOR_EXPORTS[bias.SCHEMA],original


@pytest.mark.parametrize('gap',[False,True])
def test_source_faces_and_independent_hard_metal_control_are_recomputed(gap):
    _,o,s,stage,original=sample(gap);before=deepcopy((o,s,original))
    export._selector_case(o['assessment'],o,s,stage,gap,original)
    assert (o,s,original)==before
    assert o['assessment']['hard_metal_path']['endpoints_same_island'] is (not gap)


@pytest.mark.parametrize('gap',[False,True])
@pytest.mark.parametrize('bad',['hole','one_dbu','wrong_layer','missing_wire','island_claim','alias','body','prior_body','missing_old','unexpected_merge'])
def test_retained_success_cannot_hide_finite_metal_or_source_mutation(gap,bad):
    _,o,s,stage,original=sample(gap);a=o['assessment']
    if bad=='hole':o['native_regions'][0]['polygons'][0]['holes_dbu']=[[[2,2],[2,8],[8,8],[8,2]]]
    elif bad=='one_dbu':s['endpoints'][0]['faces'][0]['outer_um'][0][0]+=.001
    elif bad=='wrong_layer':s['plan']['installed'][0]['layer_id']='gds:10:0'
    elif bad=='missing_wire':s['plan']['installed'].pop()
    elif bad=='island_claim':a['hard_metal_path']['full_polygon_support'][0]['full_connected_island_indices']=[999]
    elif bad=='alias':s['port_mapping']['VSS_DRIVER']='GND'
    elif bad=='body':o['body_domain_qualified']=True
    elif bad=='prior_body':original['saved_inventory']['devices'][0]['terminals'][-1]['net_id']='old.n2'
    elif bad=='missing_old':original['native_regions'].pop()
    else:a['original_conductor_support']['net_map']['old.n2']=a['original_conductor_support']['net_map']['old.n0']
    with pytest.raises(ValueError):export._selector_case(a,o,s,stage,gap,original)


def test_unknown_producer_not_registered_as_common_bias():
    assert export._SELECTOR_EXPORTS[bias.SCHEMA]['names']==('positive','wire_gap')
    assert process_evidence.PARENT_OBSERVATIONS['metahz.rfic-driver-common-bias-finite-return-observation/1']==bias.SCHEMA


def metal3_sample(control=None):
    """Synthetic two-pad M1/M2 plus M3 bridge, with physical cut/gap controls."""
    q,o,s,_,original=sample(control is not None);a=o['assessment']
    stage=export._selector_stage(bias.SCHEMA,bias.METAL3_VERSION)
    o['schema']=stage['observation'];a.update(schema=process_evidence.ROUTED_OBSERVATIONS[stage['observation']]['assessment'],
        source_route_version=bias.METAL3_VERSION,scope=bias.METAL3_SCOPE,control=control)
    del a['wire_gap'];a.pop('semantic_metal1_support')
    s.update(version=bias.METAL3_VERSION,scope=bias.METAL3_SCOPE,control=control);del s['wire_gap']
    def face(id,layer,x0,y0,x1,y1):return dict(id=id,layer_id=layer,outer_um=[[x0,y0],[x0,y1],[x1,y1],[x1,y0]],holes_um=[])
    m1a=face('vss','gds:8:0',0,0,1,1);m1b=face('gnd','gds:8:0',2,0,3,1)
    m2a=dict(deepcopy(m1a),id='common_bias_driver_metal2',layer_id='gds:10:0')
    m2b=dict(deepcopy(m1b),id='phase_m2',layer_id='gds:10:0')
    m3b=dict(deepcopy(m1b),id='phase_m3',layer_id='gds:30:0')
    v1a=face('common_bias_driver_via1','gds:19:0',.4,.4,.6,.6)
    v2a=dict(deepcopy(v1a),id='common_bias_driver_via2',layer_id='gds:29:0')
    v1b=face('phase_v1','gds:19:0',2.4,.4,2.6,.6);v2b=dict(deepcopy(v1b),id='phase_v2',layer_id='gds:29:0')
    ends=s['endpoints'];ends[0]['faces']=[m1a];ends[1]['faces']=[m1b]
    chain=dict(status='supported',endpoint_id=ends[1]['id'],native_net_id=ends[1]['native_net_id'],upper={'shape':m3b},source_via2=[{'shape':v2b}],
        metal2_access=dict(status='supported',endpoint_id=ends[1]['id'],native_net_id=ends[1]['native_net_id'],upper={'shape':m2b},source_cuts=[{'shape':v1b}]))
    wires=[face('common_bias_metal3_wire_0','gds:30:0',0,0,3,1)] if control!='wire_gap' else [face('common_bias_metal3_wire_0','gds:30:0',0,0,1.4,1),face('common_bias_metal3_wire_1','gds:30:0',1.6,0,3,1)]
    installed=[dict(deepcopy(m1a),id='common_bias_driver_metal1'),m2a,*wires]
    if control!='driver_via1':installed.append(v1a)
    if control!='driver_via2':installed.append(v2a)
    rule=dict(lower={'masks':{'metal1_drw':'gds:8:0','via1_drw':'gds:19:0'}},wire={'source_masks':{'metal2_drw':'gds:10:0'}},
        bridge={'source_masks':{'metal3_drw':'gds:30:0','via2_drw':'gds:29:0'},'enclosure_um':.05},
        escape={'raw_values_um':{'V1_c':.05,'V1_c1':.05,'Mn_c':.05,'M2_c1':.05}})
    s['rules']=rule;s['plan'].update(installed=installed,existing_phase_chain=chain,control=control)
    current=[a['original_conductor_support']['net_map'][e['native_net_id']] for e in ends]
    masks={'gds:8:0':'metal1_con','gds:10:0':'metal2_con','gds:30:0':'metal3_con'}
    all_faces=[m1a,m1b,m2a,m2b,m3b,*wires];regions=[]
    def net(shape):
        if control is None:return current[0]
        if shape['id'] in ('gnd','phase_m2','phase_m3'):return current[1]
        if control=='driver_via1':return current[0] if shape['id']=='vss' else current[1]
        if control=='driver_via2':return current[0] if shape['id'] in ('vss','common_bias_driver_metal2') else current[1]
        return current[1] if shape['id'].endswith('wire_1') else current[0]
    for shape in all_faces:
        regions.append(dict(native_layer_symbol=masks[shape['layer_id']],net_id=net(shape),polygons=[output._poly(shape,.001)]))
    o['native_regions']=regions
    a['semantic_conductor_support']=[]
    for shape in [m1a,m1b,*installed,m2b,m3b]:
        if shape['layer_id'] not in masks:continue
        # The installed M1 pad is exactly the existing VSS face.
        found=net(m1a if shape['id']=='common_bias_driver_metal1' else shape)
        a['semantic_conductor_support'].append(dict(id=shape['id'],symbol=masks[shape['layer_id']],support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=[found],
            polygon_dbu=output._poly(shape,.001),native_layer_symbol=masks[shape['layer_id']],native_domain_id=None,physical_qualified=False)))
    a['hard_metal_path']=bias.metal3_hard_path(ends,installed,regions,rule=rule,chain=chain)
    return q,o,s,stage,original


@pytest.mark.parametrize('control',bias.METAL3_CONTROLS)
def test_metal3_author_checks_each_independent_physical_partition(control):
    _,o,s,stage,original=metal3_sample(control)
    export._selector_case(o['assessment'],o,s,stage,control,original)
    assert o['assessment']['hard_metal_path']['endpoints_same_island'] is (control is None)


@pytest.mark.parametrize('bad',['hole','missing_cut','source_version','wrong_face','claimed_graph','unknown_policy'])
def test_metal3_author_rejects_retained_geometry_and_policy_changes(bad):
    _,o,s,stage,original=metal3_sample();export._selector_case(o['assessment'],o,s,stage,None,original)
    if bad=='hole':o['native_regions'][2]['polygons'][0]['holes_dbu']=[[[450,450],[550,450],[550,550],[450,550]]]
    elif bad=='missing_cut':s['plan']['installed']=[r for r in s['plan']['installed'] if r['id']!='common_bias_driver_via2']
    elif bad=='source_version':s['version']=bias.VERSION
    elif bad=='wrong_face':s['endpoints'][0]['faces'][0]['outer_um'][0][0]+=.001
    elif bad=='claimed_graph':o['assessment']['hard_metal_path']['cut_faces'][0]['lower'][0][1]=999
    else:
        with pytest.raises(ValueError):export._selector_stage(bias.SCHEMA,bias.EXISTING_VERSION)
        return
    with pytest.raises(ValueError):export._selector_case(o['assessment'],o,s,stage,None,original)
