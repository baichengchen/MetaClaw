"""Synthetic independent metal/domain regressions; no native evidence created."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_solvers.rfic_array import driver_common_bias_return as subject
from metaclaw_solvers.rfic_array.tests.test_driver_common_return import fixture,original_circuit,native_case,rect,shape,region


@pytest.mark.parametrize('newline',[b'\n',b'\r\n'])
def test_original_circuit_ports_and_intrinsic_body_bytes_are_retained(newline):
    original=original_circuit(newline)
    assert subject._intent(original)==original
    assert b'GND SUBSTRATE pc_ch_00' in original
    assert subject.PORT_MAPPING=={'VSS_DRIVER':'VSS_DRIVER','GND':'GND','SUBSTRATE':'SUBSTRATE'}
    assert subject._claims()['circuit_lowering_status']=='blocked_missing_finite_substrate_network'
    assert subject._claims()['intended_circuit_changed'] is False
    with pytest.raises(ValueError):subject._intent(subject.legacy.common_return_circuit(original))


def _case(fixture,gap=False):
    record,original,saved,regions=native_case(fixture,gap)
    # Mirror real baseline's shared semiconductor domain while retaining an
    # additional disconnected Metal1 island with the same native identity.
    for inventory,target in [(original['saved_inventory'],'vss'),(saved,'vss' if gap else 'joined')]:
        for device in inventory['devices']:
            for terminal in device['terminals']:
                if terminal['net_id']=='phase_body':terminal['net_id']=target
    for row in original['native_regions']:
        if row['net_id']=='phase_body':row['net_id']='vss'
    for row in regions:
        if row['net_id']=='phase_body':row['net_id']='vss' if gap else 'joined'
    record.update(status='generated_finite_return_unlowered',**subject._claims())
    return record,original,saved,regions


@pytest.mark.parametrize('gap',[False,True])
def test_shared_body_domain_never_substitutes_for_finite_return_path(fixture,gap):
    args=_case(fixture,gap);before=deepcopy(args);report=subject.assess(*args)
    assert args==before and report['expected_topology_observed'] and not report['diagnostics']
    assert report['hard_metal_path']['endpoints_same_island'] is (not gap)
    assert report['native_endpoint_relation']==('DISTINCT_SAVED_NATIVE_NETS' if gap else 'SAME_SAVED_NATIVE_NET')
    assert all(report[k] is False for k in ('intended_circuit_changed','body_access_verified','body_domain_qualified','external_ground_connected','physical_qualified','rf_qualified','parent_adopted'))


def test_disconnected_same_native_id_is_never_expanded_to_allowed_source(fixture):
    ends,shapes,regions,rule=deepcopy(fixture)
    remote=shape('body_contact','gds:8:0',rect(4.8,2.5,5.2,3.5));shapes.append(remote);regions.append(region(remote,'vss'))
    result=subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])
    assert result['status']=='proposed' and result['selected_source_shape_ids']==['gnd','vss']
    import pya
    wire=pya.Region()
    for s in result['installed']:wire+=subject.output._region(s,.001)
    assert (wire&subject.output._region(remote,.001)).is_empty()
    ends[0]['anchor_um']=[5.,3.]
    with pytest.raises(ValueError,match='selected source island'):
        subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:6:0','gds:19:0'])
def test_same_domain_foreign_metal_or_cut_wall_still_blocks(fixture,layer):
    ends,shapes,regions,rule=deepcopy(fixture)
    wall=shape('foreign_body_wall',layer,rect(4.8,0.,5.2,4.));shapes.append(wall)
    if layer=='gds:8:0':regions.append(region(wall,'vss'))
    assert subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])['status']=='blocked'


@pytest.mark.parametrize('gap',[False,True])
def test_positive_and_causal_gap_preserve_original_selected_metal(fixture,gap):
    import pya
    ends,shapes,regions,rule=fixture
    result=subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],wire_gap=gap)
    assert result['status']=='proposed' and result['added_cuts']==0
    original=pya.Region();added=pya.Region()
    for s in shapes:original+=subject.output._region(s,.001)
    for s in result['installed']:added+=subject.output._region(s,.001)
    assert (original-(original+added)).is_empty()
    assert (subject.output._region(result['gap'],.001)&original).is_empty()
    assert (original+added).merged().count()==(2 if gap else 1)


def test_gap_same_native_names_does_not_fake_finite_metal_and_still_fails_partition(fixture):
    record,original,saved,regions=_case(fixture,True)
    for row in regions:
        if row['net_id']=='gnd':row['net_id']='vss'
    for device in saved['devices']:
        for terminal in device['terminals']:
            if terminal['net_id']=='gnd':terminal['net_id']='vss'
    hard=subject._metal_support(record['endpoints'],record['plan']['installed'],regions)
    assert hard['complete'] and hard['wire_faces_attached'] and not hard['endpoints_same_island']
    report=subject.assess(record,original,saved,regions)
    assert not report['expected_topology_observed']
    assert 'FROZEN_NATIVE_ENDPOINT_RELATION_FAILED' in {d['code'] for d in report['diagnostics']}


def test_positive_same_native_names_but_disconnected_wire_is_not_accepted(fixture):
    record,original,saved,regions=_case(fixture,False)
    # Missing center metal has unchanged native names and unchanged primitives.
    regions.pop()
    report=subject.assess(record,original,saved,regions)
    assert not report['expected_topology_observed']
    assert 'FINITE_RETURN_HARD_METAL_PARTITION_FAILED' in {d['code'] for d in report['diagnostics']}


@pytest.mark.parametrize('mutation',['phase_body','driver_source','missing_mode','unknown_mode','wrong_count','unrelated_merge','positive_claim','integer_claim','alias','lowering','partial_pin','unknown_symbol'])
def test_unrelated_body_partition_inventory_source_scope_remain_strict(fixture,mutation):
    args=list(_case(fixture));record,original,saved,regions=args
    raises=mutation in ('missing_mode','unknown_mode','wrong_count','positive_claim','integer_claim','alias','lowering','driver_source')
    if mutation=='phase_body':saved['devices'][0]['terminals'][-1]['net_id']='driver_vdd'
    elif mutation=='driver_source':original['saved_inventory']['devices'][48]['terminals'][2]['net_id']='foreign'
    elif mutation=='missing_mode':saved['devices'][0]['parameters'].pop()
    elif mutation=='unknown_mode':saved['devices'][0]['parameters'][-1]['value']=2
    elif mutation=='wrong_count':saved['devices'].pop()
    elif mutation=='unrelated_merge':
        for row in regions:
            if row['net_id']=='sel':row['net_id']='joined'
    elif mutation=='positive_claim':record['body_domain_qualified']=True
    elif mutation=='integer_claim':record['body_domain_qualified']=0
    elif mutation=='alias':record['port_mapping']['SUBSTRATE']='GND'
    elif mutation=='lowering':record['circuit_lowering_status']='ready'
    elif mutation=='partial_pin':record['endpoints'][0]['faces'][0]['outer_um'][0][0]-=1
    else:regions[-1]['native_layer_symbol']='unadmitted_metal'
    if raises:
        with pytest.raises(ValueError):subject.assess(*args)
    else:assert not subject.assess(*args)['expected_topology_observed']


def test_full_faces_not_labels_and_actual_source_membership_required(fixture):
    ends,shapes,regions,rule=deepcopy(fixture)
    ends[0]['faces'].append(shape('remote_vss_face','gds:8:0',rect(3.,3.,3.3,3.3)))
    shapes.append(ends[0]['faces'][-1]);regions.append(region(shapes[-1],'vss'))
    with pytest.raises(ValueError,match='One connected'):
        subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])


def test_pair_preparation_cannot_skip_original_full_admission(tmp_path,monkeypatch):
    calls=[]
    def reject(*a,**k):calls.append(k);raise ValueError('Synthetic original complete source admission rejected')
    monkeypatch.setattr(subject.legacy,'_Context',reject)
    monkeypatch.setattr(subject,'_generate',lambda *a,**k:pytest.fail('Source generated before admission'))
    rows=[dict(name=name,wire_gap=gap,source=str(tmp_path/(name+'source')),native=str(tmp_path/(name+'native')),artifact_id=name) for name,gap in [('positive',False),('wire_gap',True)]]
    with pytest.raises(ValueError,match='complete source admission'):
        subject.prepare_pair(tmp_path/'original',cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rule',pdk_source=tmp_path/'pdk',profile={},route_cases=rows,receipt_path=tmp_path/'receipt')
    assert len(calls)==1 and not (tmp_path/'receipt').exists()


def test_cancelled_original_admission_never_generates(tmp_path,monkeypatch):
    def cancelled(*a,**k):
        assert k['cancelled']();raise InterruptedError('Synthetic cancelled source admission')
    monkeypatch.setattr(subject.legacy,'_Context',cancelled)
    monkeypatch.setattr(subject,'_generate',lambda *a,**k:pytest.fail('Cancelled source generated'))
    rows=[dict(name=name,wire_gap=gap,source=str(tmp_path/(name+'source')),native=str(tmp_path/(name+'native')),artifact_id=name) for name,gap in [('positive',False),('wire_gap',True)]]
    with pytest.raises(InterruptedError):
        subject.prepare_pair(tmp_path/'original',cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rule',pdk_source=tmp_path/'pdk',profile={},route_cases=rows,receipt_path=tmp_path/'receipt',cancelled=lambda:True)


@pytest.fixture
def generated(tmp_path,fixture,monkeypatch):
    """Real pya source mutation boundary with synthetic admitted-context data."""
    import pya
    source=tmp_path/'original';source.mkdir();kl=pya.Layout();kl.dbu=.001
    top=kl.create_cell(subject.parent.TOP)
    for face in fixture[1]:top.shapes(kl.layer(8,0)).insert(subject.output._region(face,.001))
    kl.write(str(source/'parent.gds'));(source/'intended-parent.cir').write_bytes(original_circuit())
    (source/'project.json').write_text('{}')
    readback=tmp_path/'prior-readback';readback.mkdir();rules=tmp_path/'prior-rules.yaml';rules.write_text('synthetic: true\n')
    inputs=subject.output._Inputs();inputs.tree(source);inputs.tree(readback);inputs.add(rules)
    ctx=SimpleNamespace(source=source,record=dict(top_cell=subject.parent.TOP,source_binding={'synthetic':'source'}),
        rows=[],readback=readback,rules_path=rules,original=dict(native_regions=fixture[2],request_binding={'synthetic':'request'}),
        batch=SimpleNamespace(inputs=inputs),check=inputs.current)
    def geometry(*args):
        current=pya.Layout();current.read(str(source/'parent.gds'))
        return current,current.cell(subject.parent.TOP),deepcopy(fixture[1]),deepcopy(fixture[0]),deepcopy(fixture[3]),[0.,0.,10.,4.]
    monkeypatch.setattr(subject,'_geometry',geometry)
    out=tmp_path/'development';record=subject._generate(ctx,out,tmp_path/'pdk','synthetic_finite_return',False)
    assert record['status']=='generated_finite_return_unlowered'
    return ctx,out,record


def test_generation_reopen_retains_original_complete_circuit_and_no_lowering(generated):
    ctx,out,record=generated
    assert subject._verify(out,ctx,'synthetic_pdk')==record
    original=(ctx.source/'intended-parent.cir').read_bytes()
    assert (out/'source-intended-parent.cir').read_bytes()==(out/'intended-parent.cir').read_bytes()==original
    assert record['port_mapping']==subject.PORT_MAPPING and record['circuit_lowering_status']==subject.LOWERING


@pytest.mark.parametrize('mutation',['original_same_size','circuit_alias','source_copy','mask','body_claim','port_map'])
def test_generated_candidate_and_original_witness_mutations_are_refused(generated,mutation):
    ctx,out,_=generated
    if mutation=='original_same_size':
        path=ctx.source/'intended-parent.cir';path.write_bytes(path.read_bytes().replace(b'RF_IN',b'RF_XX'))
    elif mutation in ('circuit_alias','source_copy'):
        path=out/('intended-parent.cir' if mutation=='circuit_alias' else 'source-intended-parent.cir')
        path.write_bytes(path.read_bytes().replace(b'SUBSTRATE',b'GND_ALIAS'))
    elif mutation=='mask':
        import pya
        kl=pya.Layout();kl.read(str(out/'parent.gds'));kl.cell(subject.CELL).shapes(kl.layer(8,0)).clear();kl.write(str(out/'parent.gds'))
    else:
        path=out/'common-bias-return.yaml';record=subject.parent._yaml(path)
        if mutation=='body_claim':record['body_access_verified']=True
        else:record['port_mapping']['SUBSTRATE']='GND'
        subject.yaml_io.write_yaml(path,record,overwrite=True)
    with pytest.raises(ValueError):subject._verify(out,ctx,'synthetic_pdk')


def _finite_case(fixture):
    ends,shapes,regions,rule=deepcopy(fixture);rule['values']['M1_a']=.16
    # A legal source island extends beyond a nearby foreign shape's
    # conservative .6um keepout. The retained pin center is blocked; the
    # source island's far side provides finite full-width access.
    shapes[0]=shape('vss','gds:8:0',rect(.5,.78,3.,1.22))
    regions[0]=region(shapes[0],'vss')
    obstacle=shape('foreign','gds:8:0',rect(.9,1.4,1.1,1.8))
    shapes.append(obstacle);regions.append(region(obstacle,'foreign'))
    return ends,shapes,regions,rule


@pytest.mark.parametrize('gap',[False,True])
def test_finite_source_access_preserves_original_pins_and_independent_gap(fixture,gap):
    import pya
    ends,shapes,regions,rule=_finite_case(fixture);before=deepcopy((ends,shapes,regions,rule))
    old=subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],wire_gap=gap)
    assert old['status']=='blocked' and old['reason']=='ANCHOR_CLEARANCE_BLOCKED'
    value=subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],wire_gap=gap,finite_access=True)
    assert value['status']=='proposed',value
    assert (ends,shapes,regions,rule)==before and rule['clearance_um']==.6
    assert value['route']['source_anchors_um']==[e['anchor_um'] for e in ends]
    assert value['route']['access_centers_um'][0]!=ends[0]['anchor_um']
    wire=pya.Region()
    for row in value['installed']:wire+=subject.output._region(row,.001)
    groups,allowed,_=subject._selected(ends,shapes,regions,rule)
    original=(groups[0]+groups[1]).merged()
    assert allowed=={'vss','gnd'} and (original-(original+wire)).is_empty()
    assert ([0,1] in subject.selector._members(original+wire,groups)) is (not gap)
    assert (wire&subject.output._region(shapes[-1],.001).sized(600)).is_empty()
    assert subject.legacy._screen(original+wire,rule,.001)
    assert (subject.output._region(value['gap'],.001)&original).is_empty()


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:6:0','gds:19:0'])
def test_finite_access_cannot_cross_foreign_wall_or_remote_same_domain(fixture,layer):
    ends,shapes,regions,rule=_finite_case(fixture)
    wall=shape('foreign_wall',layer,rect(4.,0.,4.2,4.));shapes.append(wall)
    if layer=='gds:8:0':regions.append(region(wall,'vss'))
    value=subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],finite_access=True)
    assert value['status']=='blocked' and 'foreign_wall' not in value['selected_source_shape_ids']


def test_finite_option_cannot_weaken_clearance_or_default_history(fixture):
    ends,shapes,regions,rule=_finite_case(fixture)
    assert subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])==subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],finite_access=False)
    rule['clearance_um']=.18
    with pytest.raises(ValueError,match='conservative clearance'):
        subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],finite_access=True)


def test_actual_generator_reopens_versioned_access_with_unchanged_circuit(generated,fixture,tmp_path):
    ctx,old_root,old_record=generated;fixture[3]['values']['M1_a']=.16
    out=tmp_path/'finite-v2';record=subject._generate(ctx,out,'synthetic_pdk','finite_access_v2',False,finite_access=True)
    assert record['status']=='generated_finite_return_unlowered' and record['version']==subject.ACCESS_VERSION
    assert subject._verify(out,ctx,'synthetic_pdk')==record
    assert (out/'intended-parent.cir').read_bytes()==(old_root/'intended-parent.cir').read_bytes()
    assert subject._native_context(record)['source_route_version']==subject.ACCESS_VERSION
    assert 'source_route_version' not in subject._native_context(old_record)
    record['version']=subject.VERSION
    subject.yaml_io.write_yaml(out/'common-bias-return.yaml',record,overwrite=True)
    with pytest.raises(ValueError):subject._verify(out,ctx,'synthetic_pdk')


def test_finite_pair_still_requires_full_current_ancestry_before_any_geometry(tmp_path,monkeypatch):
    def reject(*args,**kwargs):raise ValueError('Full actual source admission missing')
    monkeypatch.setattr(subject.legacy,'_Context',reject)
    monkeypatch.setattr(subject,'_generate',lambda *args,**kwargs:pytest.fail('No geometry before full admission'))
    rows=[dict(name=name,wire_gap=gap,source=str(tmp_path/(name+'-source')),native=str(tmp_path/(name+'-native')),artifact_id=name)
          for name,gap in [('positive',False),('wire_gap',True)]]
    with pytest.raises(ValueError,match='Full actual source admission'):
        subject.prepare_pair(tmp_path/'source',cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rules',pdk_source='synthetic',
            profile={},route_cases=rows,receipt_path=tmp_path/'receipt.yaml',finite_access=True)
    assert not any((tmp_path/(name+'-source')).exists() for name in ('positive','wire_gap'))


@pytest.fixture(scope='module')
def escape_rule():
    from pathlib import Path
    pdk=Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not pdk.is_dir():pytest.fail('Existing admitted local process source required for v3 geometry tests')
    return subject.escape_rules(pdk)


@pytest.mark.parametrize('control',subject.ESCAPE_CONTROLS)
def test_escape_controls_are_exact_new_cut_or_gap_only(fixture,escape_rule,control):
    import pya
    ends,shapes,regions,_=fixture;original=deepcopy((ends,shapes,regions,escape_rule))
    positive=subject.plan_escape(ends,shapes,regions,rule=escape_rule,bounds=[0.,0.,10.,4.])
    current=subject.plan_escape(ends,shapes,regions,rule=escape_rule,bounds=[0.,0.,10.,4.],control=control)
    assert positive['status']==current['status']=='proposed',(positive,current)
    assert (ends,shapes,regions,escape_rule)==original
    def masks(rows):
        result={}
        for s in rows:result.setdefault(s['layer_id'],pya.Region());result[s['layer_id']]+=subject.output._region(s,.001)
        return result
    a=masks(positive['installed']);b=masks(current['installed']);via=escape_rule['lower']['masks']['via1_drw'];m2=escape_rule['wire']['source_masks']['metal2_drw']
    for layer in set(a)|set(b):
        old=a.get(layer,pya.Region());new=b.get(layer,pya.Region());assert (new-old).is_empty()
        if control in ('driver_via1','phase_via1') and layer==via:
            index=0 if control=='driver_via1' else 1
            assert ((old-new)^subject.polygons._r(positive['landings'][index]['via1'],.001)).is_empty()
        elif control=='wire_gap' and layer==m2:
            assert ((old-new)^(old&subject.output._region(current['gap'],.001))).is_empty()
            assert not (old-new).is_empty()
        else:assert (old^new).is_empty()
    assert current['added_cuts']==(1 if control in ('driver_via1','phase_via1') else 2)


def test_retained_phase_bar_closed_ring_needs_layer_crossing(fixture,escape_rule):
    # Exact relative polygon dimensions from diagnosis01, translated rigidly
    # to a compact independent fixture. No bounding-box replacement of hole.
    ends,shapes,regions,_=deepcopy(fixture)
    shapes[0]=shape('vss','gds:8:0',rect(.5,2.78,1.5,3.22));ends[0].update(faces=[shapes[0]],anchor_um=[1.,3.])
    shapes[1]=shape('gnd','gds:8:0',rect(6.55,2.86,11.45,3.14));ends[1].update(faces=[shapes[1]],anchor_um=[9.,3.])
    bar=shape('retained_1474','gds:8:0',rect(6.55,3.38,11.45,3.66))
    ring=shape('retained_1478','gds:8:0',[[6.07,2.31],[6.07,3.375],[6.02,3.375],[6.02,3.665],[6.07,3.665],[6.07,4.73],[11.93,4.73],[11.93,2.31]])
    ring['holes_um']=[rect(6.37,2.61,11.63,4.43)]
    shapes += [bar,ring];regions=[region(s,n) for s,n in zip(shapes,('vss','gnd','foreign_bar','foreign_ring'))]
    old=subject.plan(ends,shapes,regions,rule=escape_rule['lower'],bounds=[0.,0.,13.,6.],finite_access=True)
    assert old['status']=='blocked'
    new=subject.plan_escape(ends,shapes,regions,rule=escape_rule,bounds=[0.,0.,13.,6.])
    assert new['status']=='proposed',new
    assert 'retained_1478' not in new['selected_source_shape_ids']
    import pya
    m1=pya.Region();m2=pya.Region()
    for s in new['installed']:
        if s['layer_id']=='gds:8:0':m1+=subject.output._region(s,.001)
        elif s['layer_id']=='gds:10:0':m2+=subject.output._region(s,.001)
    assert (m1&subject.output._region(ring,.001)).is_empty()
    assert not (m2&subject.output._region(ring,.001)).is_empty() # actual layer crossing, not a renamed M1 route


@pytest.mark.parametrize('layer',['gds:10:0','gds:10:22','gds:19:0','gds:29:0'])
def test_escape_keeps_foreign_metal_filler_and_both_via_faces(fixture,escape_rule,layer):
    ends,shapes,regions,_=deepcopy(fixture)
    wall=shape('actual_foreign_wall',layer,rect(4.8,0.,5.2,4.));shapes.append(wall)
    if layer=='gds:10:0':regions.append(dict(region(wall,'vss'),native_layer_symbol='metal2_con'))
    value=subject.plan_escape(ends,shapes,regions,rule=escape_rule,bounds=[0.,0.,10.,4.])
    assert value['status']=='blocked' and 'actual_foreign_wall' not in value['selected_source_shape_ids']


@pytest.mark.parametrize('change',['long','wide','wrong_pad','missing_endcap'])
def test_escape_short_pad_domain_and_exact_source_endcap_cannot_expand(fixture,escape_rule,change):
    rule=deepcopy(escape_rule)
    if change=='long':rule['escape']['metal2_length_um']=1.
    elif change=='wide':rule['escape']['pad_width_um']=1.
    elif change=='wrong_pad':rule['escape']['pad_width_um']+=.01
    else:rule['escape']['raw_values_um'].pop('M2_c1')
    with pytest.raises((ValueError,KeyError)):
        subject.plan_escape(*fixture[:3],rule=rule,bounds=[0.,0.,10.,4.])


def _escape_native_case(fixture,rule,control):
    record,original,saved,_=_case(fixture,control is not None)
    plan=subject.plan_escape(*fixture[:3],rule=rule,bounds=[0.,0.,10.,4.],control=control)
    assert plan['status']=='proposed',plan
    record.update(version=subject.ESCAPE_VERSION,scope=subject.ESCAPE_SCOPE,control=control,rules=rule,plan=plan)
    observed=deepcopy(original['native_regions'])
    if control is None:
        for r in observed:
            if r['net_id'] in ('vss','gnd'):r['net_id']='joined'
    for s in plan['installed']:
        if s['layer_id']=='gds:19:0':continue
        if s['layer_id']=='gds:8:0':net='vss' if s['id'].startswith('common_bias_access_0_') else 'gnd'
        elif control=='driver_via1':net='gnd'
        elif control=='phase_via1':net='vss'
        elif control=='wire_gap':
            part=subject.output._region(s,.001)
            hits=[i for i,p in enumerate(plan['landings']) if not (part&subject.polygons._r(p['metal2'],.001)).is_empty()]
            assert len(hits)==1;net=('vss','gnd')[hits[0]]
        else:net='joined'
        if control is None:net='joined'
        observed.append(dict(region(s,net),native_layer_symbol='metal1_con' if s['layer_id']=='gds:8:0' else 'metal2_con'))
    return record,original,saved,observed


@pytest.mark.parametrize('control',subject.ESCAPE_CONTROLS)
def test_escape_full_saved_geometry_and_original_56_primitive_partition(fixture,escape_rule,control):
    args=_escape_native_case(fixture,escape_rule,control);old=deepcopy(args);report=subject.assess_escape(*args)
    assert args==old and report['expected_topology_observed'],report
    assert report['device_count']==56 and report['hard_metal_path']['endpoints_same_island'] is (control is None)
    assert report['hard_metal_path']['wire_faces_attached']
    assert all(report[key] is False for key in ('body_access_verified','body_domain_qualified','physical_qualified','rf_qualified','parent_adopted'))


@pytest.mark.parametrize('mutation',['no_m2','incomplete_upper','foreign_net','all_names_same','body','primitive'])
def test_escape_reader_cannot_replace_finite_faces_by_net_names(fixture,escape_rule,mutation):
    control='phase_via1' if mutation=='all_names_same' else None
    record,old,saved,regions=_escape_native_case(fixture,escape_rule,control)
    if mutation=='no_m2':regions[:]=[r for r in regions if r['native_layer_symbol']!='metal2_con']
    elif mutation=='incomplete_upper':
        row=next(r for r in regions if r['native_layer_symbol']=='metal2_con')
        x,y=[subject.layout._units(v,.001) for v in record['plan']['landings'][0]['center_um']]
        row['polygons'][0]['holes_dbu'].append([[x-10,y-10],[x+10,y-10],[x+10,y+10],[x-10,y+10]])
    elif mutation in ('foreign_net','all_names_same'):
        for row in regions:
            if row['native_layer_symbol']=='metal2_con':row['net_id']='foreign' if mutation=='foreign_net' else 'vss'
        if mutation=='all_names_same':
            for row in regions:
                if row['net_id']=='gnd':row['net_id']='vss'
            for device in saved['devices']:
                for terminal in device['terminals']:
                    if terminal['net_id']=='gnd':terminal['net_id']='vss'
    elif mutation=='body':saved['devices'][0]['terminals'][-1]['net_id']='driver_vdd'
    else:saved['devices'][0]['parameters'][0]['value']+=.01
    assert not subject.assess_escape(record,old,saved,regions)['expected_topology_observed']


def test_v3_native_context_is_distinct_and_keeps_eight_ports():
    context=subject._native_context(dict(version=subject.ESCAPE_VERSION,control='phase_via1',baseline_request_binding={'synthetic':'only'}))
    assert context['source_route_version']==subject.ESCAPE_VERSION and context['control']=='phase_via1' and 'wire_gap' not in context
    assert context['port_mapping']==subject.PORT_MAPPING and context['intended_circuit_changed'] is False


def test_escape_full_admission_precedes_generation_and_rejects_bad_output_ownership(tmp_path,monkeypatch):
    rows=[dict(name=name,control=control,source=str(tmp_path/(name+'-source')),native=str(tmp_path/(name+'-native')),artifact_id=name)
        for name,control in zip(('positive','driver_via1','phase_via1','wire_gap'),subject.ESCAPE_CONTROLS)]
    def reject(*args,**kwargs):raise ValueError('Full current original admission required')
    monkeypatch.setattr(subject.legacy,'_Context',reject)
    monkeypatch.setattr(subject,'_escape_generate',lambda *args,**kwargs:pytest.fail('Generated before original admission'))
    options=dict(cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rules',pdk_source='synthetic',profile={},route_cases=rows)
    with pytest.raises(ValueError,match='Full current'):
        subject.prepare_escape_cases(tmp_path/'source',receipt_path=tmp_path/'receipt.yaml',**options)
    with pytest.raises(ValueError,match='Receipt must'):
        subject.prepare_escape_cases(tmp_path/'source',receipt_path=tmp_path/'positive-source/receipt.yaml',**options)
    assert not (tmp_path/'positive-source').exists()


@pytest.mark.parametrize('control',subject.ESCAPE_CONTROLS)
def test_escape_real_gds_write_reopen_and_distinct_case_identity(generated,escape_rule,tmp_path,monkeypatch,control):
    # Only source admission is synthetic. Actual pya writer/reopen, exact mask
    # preservation, independently replayed planner and byte gate all execute.
    ctx,_,_=generated;monkeypatch.setattr(subject,'escape_rules',lambda unused:deepcopy(escape_rule))
    out=tmp_path/'v3';record=subject._escape_generate(ctx,out,'synthetic_pdk','synthetic_escape_v3',control)
    assert record['status']=='generated_finite_return_unlowered',record
    assert subject._escape_verify(out,ctx,'synthetic_pdk')==record
    assert (out/'intended-parent.cir').read_bytes()==original_circuit()
    assert subject._native_context(record)['control']==control
    import pya
    kl=pya.Layout();kl.read(str(out/'parent.gds'));kl.cell(subject.ESCAPE_CELL).shapes(kl.layer(10,0)).clear();kl.write(str(out/'parent.gds'))
    with pytest.raises(ValueError):subject._escape_verify(out,ctx,'synthetic_pdk')


@pytest.mark.parametrize('mutation',['duplicate_artifact','duplicate_control','nested_source','boolean_control','omit_control'])
def test_escape_complete_matrix_refuses_identity_and_control_mutations(tmp_path,mutation):
    rows=[dict(name=name,control=control,source=str(tmp_path/(name+'-source')),native=str(tmp_path/(name+'-native')),artifact_id=name)
        for name,control in zip(('positive','driver_via1','phase_via1','wire_gap'),subject.ESCAPE_CONTROLS)]
    if mutation=='duplicate_artifact':rows[1]['artifact_id']=rows[0]['artifact_id']
    elif mutation=='duplicate_control':rows[1]['control']=rows[2]['control']
    elif mutation=='nested_source':rows[1]['source']=str(Path(rows[0]['source'])/'child')
    elif mutation=='boolean_control':rows[0]['control']=False
    else:rows.pop()
    with pytest.raises(ValueError):subject._escape_rows(rows,new=True)


@pytest.fixture(scope='module')
def existing_rule():
    pdk=Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    return subject.existing_access_rules(pdk)


def _existing_fixture(fixture):
    ends,shapes,regions,_=deepcopy(fixture)
    upper=shape('original_phase_m2','gds:10:0',rect(8.5,.9,9.5,1.1))
    cut=shape('original_phase_via1','gds:19:0',rect(8.905,.905,9.095,1.095))
    shapes.extend([upper,cut]);regions.append(dict(region(upper,'gnd'),native_layer_symbol='metal2_con'))
    return ends,shapes,regions


def test_existing_access_is_finite_directional_source_proof_not_square_pad_or_net_name(fixture,existing_rule):
    args=_existing_fixture(fixture);groups,_,_=subject._selected(*args,existing_rule['lower'])
    value=subject.existing_phase_access(args[0][1],groups[1],args[1],args[2],rule=existing_rule)
    assert value['status']=='supported' and value['upper']['shape']['id']=='original_phase_m2'
    assert [c['shape']['id'] for c in value['source_cuts']]==['original_phase_via1']
    cut=value['source_cuts'][0]
    assert cut['lower_enclosure']=={'base_complete':True,'opposite_x_complete':True,'opposite_y_complete':False}
    assert cut['upper_enclosure']=={'base_complete':True,'opposite_x_complete':True,'opposite_y_complete':False}
    assert existing_rule['existing_via_policy']['source']


@pytest.mark.parametrize('mutation',['missing_cut','partial_lower','partial_upper','wrong_upper_net','unknown_upper','ambiguous_upper','bad_cut_size','no_endcap','remote_same_net'])
def test_existing_access_rejects_incomplete_or_name_only_source_path(fixture,existing_rule,mutation):
    ends,shapes,regions=_existing_fixture(fixture)
    if mutation=='missing_cut':shapes.pop()
    elif mutation=='partial_lower':shapes[-1]['outer_um']=rect(8.905,1.10,9.095,1.29)
    elif mutation=='partial_upper':shapes[-2]['outer_um']=rect(8.5,.93,9.5,1.1)
    elif mutation=='wrong_upper_net':regions[-1]['net_id']='vss'
    elif mutation=='unknown_upper':regions.pop()
    elif mutation=='ambiguous_upper':shapes.append(dict(deepcopy(shapes[-2]),id='second_upper'))
    elif mutation=='bad_cut_size':shapes[-1]['outer_um']=rect(8.91,.905,9.095,1.095)
    elif mutation=='no_endcap':
        shapes[-2]['outer_um']=rect(8.9,.9,9.1,1.1);regions[-1]=dict(region(shapes[-2],'gnd'),native_layer_symbol='metal2_con')
    else:
        shapes[-2]['outer_um']=rect(8.5,2.,9.5,2.2);regions[-1]=dict(region(shapes[-2],'gnd'),native_layer_symbol='metal2_con')
    groups,_,_=subject._selected(ends,shapes,regions,existing_rule['lower'])
    result=subject.existing_phase_access(ends[1],groups[1],shapes,regions,rule=existing_rule)
    assert result['status']=='blocked',result


@pytest.mark.parametrize('control',subject.EXISTING_CONTROLS)
def test_existing_access_plan_preserves_every_original_cut_with_only_new_controls(fixture,existing_rule,control):
    import pya
    args=_existing_fixture(fixture);before=deepcopy(args)
    value=subject.plan_existing_access(*args,rule=existing_rule,bounds=[0.,0.,10.,4.],control=control)
    assert value['status']=='proposed',value
    assert args==before and value['preserved_existing_cut_ids']==['original_phase_via1']
    added_cuts=[s for s in value['installed'] if s['layer_id']=='gds:19:0']
    assert len(added_cuts)==(0 if control=='driver_via1' else 1)
    assert all(s['id'] not in {'original_phase_m2','original_phase_via1'} for s in value['installed'])
    gap=subject.output._region(value['gap'],.001);old=pya.Region()
    for s in args[1]:old+=subject.output._region(s,.001)
    assert (gap&old).is_empty()
    if control=='wire_gap':
        upper=subject.output._region(value['existing_phase_access']['upper']['shape'],.001);current=upper.dup()
        for s in value['installed']:
            if s['layer_id']=='gds:10:0':current+=subject.output._region(s,.001)
        assert current.merged().count()==2


@pytest.mark.parametrize('layer',['gds:10:0','gds:10:22','gds:29:0'])
def test_existing_access_does_not_exempt_remote_same_net_islands_or_via2(fixture,existing_rule,layer):
    ends,shapes,regions=_existing_fixture(fixture)
    wall=shape('remote_same_net',layer,rect(4.8,0.,5.2,4.));shapes.append(wall)
    if layer=='gds:10:0':regions.append(dict(region(wall,'gnd'),native_layer_symbol='metal2_con'))
    value=subject.plan_existing_access(ends,shapes,regions,rule=existing_rule,bounds=[0.,0.,10.,4.])
    assert value['status']=='blocked' and value['existing_phase_access']['upper']['shape']['id']=='original_phase_m2'


def _existing_native_case(fixture,rule,control):
    record,old,saved,_=_case(fixture,control is not None)
    args=_existing_fixture(fixture);old['native_regions'].append(deepcopy(args[2][-1]))
    plan=subject.plan_existing_access(*args,rule=rule,bounds=[0.,0.,10.,4.],control=control);assert plan['status']=='proposed',plan
    record.update(version=subject.EXISTING_VERSION,scope=subject.EXISTING_SCOPE,control=control,rules=rule,plan=plan)
    observed=deepcopy(old['native_regions'])
    if control is None:
        for row in observed:
            if row['net_id'] in ('vss','gnd'):row['net_id']='joined'
    for s in plan['installed']:
        if s['layer_id']=='gds:19:0':continue
        if s['layer_id']=='gds:8:0':net='vss'
        elif control=='driver_via1':net='gnd'
        elif control=='wire_gap':
            part=subject.output._region(s,.001);driver=subject.polygons._r(plan['driver_landing']['metal2'],.001)
            net='vss' if not (part&driver).is_empty() else 'gnd'
        else:net='joined'
        if control is None:net='joined'
        observed.append(dict(region(s,net),native_layer_symbol='metal1_con' if s['layer_id']=='gds:8:0' else 'metal2_con'))
    return record,old,saved,observed


@pytest.mark.parametrize('control',subject.EXISTING_CONTROLS)
def test_existing_access_native_oracle_preserves_all_primitives_and_finite_original_cuts(fixture,existing_rule,control):
    args=_existing_native_case(fixture,existing_rule,control);report=subject.assess_existing_access(*args)
    assert report['expected_topology_observed'],report
    assert report['device_count']==56 and report['hard_metal_path']['endpoints_same_island'] is (control is None)
    assert any(c.get('source')=='preserved_original_via1' for c in report['hard_metal_path']['cut_faces'])
    assert report['source_route_version']==subject.EXISTING_VERSION and not report['physical_qualified']
    with pytest.raises(ValueError):subject.assess_escape(*args)


@pytest.mark.parametrize('mutation',['upper_missing','upper_hole','native_name_merge','body','parameter'])
def test_existing_access_reader_rejects_lost_finite_faces_and_unrelated_partition_changes(fixture,existing_rule,mutation):
    control='driver_via1' if mutation=='native_name_merge' else None
    record,old,saved,observed=_existing_native_case(fixture,existing_rule,control)
    if mutation=='upper_missing':observed[:]=[r for r in observed if r['native_layer_symbol']!='metal2_con']
    elif mutation=='upper_hole':
        import pya
        hole=pya.Region(pya.Box(8990,890,9010,1110))
        for row in observed:
            if row['native_layer_symbol']=='metal2_con':
                current=pya.Region()
                for p in row['polygons']:
                    polygon=pya.Polygon([pya.Point(*q) for q in p['outer_dbu']])
                    for h in p['holes_dbu']:polygon.insert_hole([pya.Point(*q) for q in h])
                    current+=pya.Region(polygon)
                row['polygons']=[subject.output._poly(s,.001) for s in subject.polygons._polygons(current-hole,.001)]
    elif mutation=='native_name_merge':
        for row in observed:
            if row['net_id']=='gnd':row['net_id']='vss'
        for device in saved['devices']:
            for t in device['terminals']:
                if t['net_id']=='gnd':t['net_id']='vss'
    elif mutation=='body':saved['devices'][0]['terminals'][-1]['net_id']='driver_vdd'
    else:saved['devices'][0]['parameters'][0]['value']+=.01
    assert not subject.assess_existing_access(record,old,saved,observed)['expected_topology_observed']


def test_existing_access_forbids_fictitious_original_via_control(fixture,existing_rule):
    with pytest.raises(ValueError,match='only'):
        subject.plan_existing_access(*_existing_fixture(fixture),rule=existing_rule,bounds=[0.,0.,10.,4.],control='phase_via1')


@pytest.mark.parametrize('control',subject.EXISTING_CONTROLS)
def test_existing_access_real_gds_roundtrip_keeps_old_via_masks(fixture,existing_rule,tmp_path,monkeypatch,control):
    import pya
    args=_existing_fixture(fixture);source=tmp_path/'original';source.mkdir();kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(subject.parent.TOP)
    for s in args[1]:
        _,layer,datatype=s['layer_id'].split(':');top.shapes(kl.layer(int(layer),int(datatype))).insert(subject.output._region(s,.001))
    kl.write(str(source/'parent.gds'));(source/'intended-parent.cir').write_bytes(original_circuit());(source/'project.json').write_text('{}')
    rb=tmp_path/'prior';rb.mkdir();rules=tmp_path/'prior-rules.yaml';rules.write_text('synthetic: true\n')
    inputs=subject.output._Inputs();inputs.tree(source);inputs.tree(rb);inputs.add(rules)
    ctx=SimpleNamespace(source=source,record=dict(top_cell=subject.parent.TOP,source_binding={'synthetic':'only'}),rows=[],readback=rb,rules_path=rules,
        original=dict(native_regions=args[2],request_binding={'synthetic':'only'}),batch=SimpleNamespace(inputs=inputs),check=inputs.current)
    def geometry(*unused):
        owner=pya.Layout();owner.read(str(source/'parent.gds'))
        return owner,owner.cell(subject.parent.TOP),deepcopy(args[1]),deepcopy(args[0]),deepcopy(existing_rule['lower']),[0.,0.,10.,4.]
    monkeypatch.setattr(subject,'_geometry',geometry);monkeypatch.setattr(subject,'existing_access_rules',lambda unused:deepcopy(existing_rule))
    out=tmp_path/'candidate';record=subject._escape_generate(ctx,out,'synthetic_pdk','synthetic_existing_access',control,existing_phase=True)
    assert record['status']=='generated_finite_return_unlowered',record
    assert subject._escape_verify(out,ctx,'synthetic_pdk',existing_phase=True)==record
    before=pya.Layout();before.read(str(source/'parent.gds'));after=pya.Layout();after.read(str(out/'parent.gds'))
    old=subject.layout._observed(before,before.cell(subject.parent.TOP),pya.Trans())[0]
    new=subject.layout._observed(after,after.cell(subject.parent.TOP),pya.Trans())[0]
    for layer,r in old.items():assert (r-new[layer]).is_empty()
    added=new[19,0]-old[19,0]
    assert added.count()==(0 if control=='driver_via1' else 1)
    assert (out/'intended-parent.cir').read_bytes()==original_circuit()
    assert subject._native_context(record)['source_route_version']==subject.EXISTING_VERSION
    with pytest.raises(ValueError):subject._escape_record(out) # v3 reader cannot silently promote it
    # Delete an original Via1, not the new owned driver cut. Exact preservation
    # or the complete operation witness must reject before native preparation.
    after.cell(subject.parent.TOP).shapes(after.layer(19,0)).clear();after.write(str(out/'parent.gds'))
    with pytest.raises(ValueError):subject._escape_verify(out,ctx,'synthetic_pdk',existing_phase=True)


def test_existing_access_three_case_preparation_cannot_skip_full_admission(tmp_path,monkeypatch):
    rows=[dict(name=name,control=control,source=str(tmp_path/(name+'-source')),native=str(tmp_path/(name+'-native')),artifact_id=name)
        for name,control in zip(('positive','driver_via1','wire_gap'),subject.EXISTING_CONTROLS)]
    def reject(*args,**kwargs):raise ValueError('Full current22 admission still required')
    monkeypatch.setattr(subject.legacy,'_Context',reject)
    monkeypatch.setattr(subject,'_escape_generate',lambda *args,**kwargs:pytest.fail('No v4 generation before actual22 admission'))
    with pytest.raises(ValueError,match='Full current22'):
        subject.prepare_existing_access_cases(tmp_path/'source',cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rules',
            pdk_source='synthetic',profile={},route_cases=rows,receipt_path=tmp_path/'receipt.yaml')
    assert not (tmp_path/'positive-source').exists()
