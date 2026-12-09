"""Finite source/native controls only; no native dispatch or parent generation."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import driver_input_access as subject
from metaclaw_solvers.rfic_array.tests.test_driver_output_access import source_rules, rect, native


@pytest.fixture
def fixture():
    pytest.importorskip('pya')
    # Actual LEF A rectangle dimensions. Its .4825um centroid is half-grid.
    pins=[rect(.285,1.930,.680,2.260),rect(2.685,1.930,3.080,2.260)]
    shapes=[subject.access._plain('A'+str(i),'gds:8:0',p) for i,p in enumerate(pins)]
    shapes.append(subject.access._plain('VDD','gds:8:0',rect(0,5,4,5.4)))
    terminals=[dict(key=key,pin_ids=list(ids),terminal='VDD' if i==2 else 'A',native_net_id='n'+str(i),
        polygons=[dict(layer='Metal1',outer_um=p,holes_um=[]) for p in
                  ([rect(.2,5,1,5.4),rect(2.6,5,3.4,5.4)] if i==2 else [pins[i]])])
        for i,(key,ids) in enumerate(zip(subject.KEYS,subject.PIN_IDS))]
    return terminals,shapes,[native(s,'n'+str(i)) for i,s in enumerate(shapes)],source_rules()


def proposal(fixture):
    terminals,shapes,regions,rule=fixture
    result=subject.plan(terminals,shapes,regions,rule=rule,dbu=.001,bounds=[-1,-1,6,7])
    assert result['status']=='proposed',result
    return result


def test_actual_half_grid_source_pin_is_unchanged_and_finite(fixture):
    before=deepcopy(fixture);result=proposal(fixture)
    assert fixture==before
    pin=fixture[0][0]['polygons'][0]
    with pytest.raises(ValueError,match='off fabrication grid'):
        subject.access.repair.gate_escape_candidates(dict(polygon_um=pin['outer_um'],position_m=[.4825e-6,2.095e-6]),fixture[3]['escape'])
    import pya
    for row in result['landings']:
        site=row['proposal'];assert all(abs(v/.005-round(v/.005))<1e-8 for v in site['center_um'])
        r=lambda k:subject.access._region(subject.access._plain(k,'unused',site[k]),.001)
        for face in ('metal1','metal2'):
            assert (r('via1').sized(50)-r(face)).is_empty()
        overlap=r('metal1') & subject.access._region(row['source_island'],.001)
        assert not overlap.is_empty() and overlap.width_check(160).is_empty()
    assert result['landings'][0]['proposal']['source_center_um'][0]==pytest.approx(.4825,rel=0,abs=1e-12)


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_only_named_new_via_is_removed(fixture,control):
    plan=proposal(fixture);positive=subject.installed(plan,fixture[3]);actual=subject.installed(plan,fixture[3],control)
    omit=None if control is None else subject.CONTROLS.index(control)-1
    assert actual==[s for s in positive if s['id']!=f'input_access_{omit}_via1']
    assert len(actual)==(9 if control is None else 8)


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:10:0','gds:10:22','gds:19:0','gds:29:0','gds:6:0'])
def test_all_foreign_drawing_filler_and_cut_masks_block(fixture,layer):
    terminals,shapes,regions,rule=deepcopy(fixture)
    site=deepcopy(proposal(fixture)['landings'][0]['proposal'])
    for kind in ('metal1','metal2','via1'):
        for point in site[kind]:point[0]-=.2
    # Cross genuinely new metal outside the original source island; an old
    # contact contained in unchanged M1 is not spuriously treated as new wiring.
    foreign=subject.access._plain('foreign',layer,rect(.22,2.06,.26,2.13))
    errors=subject.access._screen(site,shapes[0],shapes+[foreign],rule=rule,dbu=.001,bounds=[-1,-1,6,7])
    assert any('foreign' in str(row) for row in errors)


@pytest.mark.parametrize('change',['partial','ambiguous','net','pin','unjoined_vdd'])
def test_whole_original_pins_and_native_island_required(fixture,change):
    terminals,shapes,regions,rule=deepcopy(fixture)
    if change=='partial':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    if change=='ambiguous':regions.append(dict(deepcopy(regions[0]),net_id='foreign'))
    if change=='net':terminals[0]['native_net_id']='foreign'
    if change=='pin':terminals[0]['pin_ids']=['control_driver_ch_00.SEL.X']
    if change=='unjoined_vdd':shapes[-1]['outer_um']=rect(0,5,1.5,5.4)
    with pytest.raises(ValueError):subject.plan(terminals,shapes,regions,rule=rule,dbu=.001,bounds=[-1,-1,6,7])


def native_case(fixture,control=None):
    plan=proposal(fixture);_,shapes,regions,rule=deepcopy(fixture)
    body=subject.access._plain('body','gds:8:0',rect(5,5,6,6));regions.append(native(body,'body'))
    devices=[dict(id=f'old{i}',family='sg13_lv_nmos',parameters=[dict(name='W',value=1.,unit='um')],
        terminals=[dict(role=role,net_id=net) for role,net in [('D','n0'),('G','n1'),('S','n2'),('B','body')]]) for i in range(56)]
    original=dict(native_regions=regions,saved_inventory=dict(devices=devices,dbu_um=.001))
    record=dict(plan=plan,rules=rule,control=control,dbu_um=.001,installed=subject.installed(plan,rule,control),**subject._claims())
    current=deepcopy(regions)
    omit=subject._control(control)
    for i,landing in enumerate(plan['landings']):
        for kind,symbol in [('metal1','metal1_con'),('metal2','metal2_con')]:
            shape=subject.access._plain('added',kind,landing['proposal'][kind])
            current.append(native(shape,'isolated' if kind=='metal2' and omit==i else 'n'+str(i),symbol))
    saved=dict(devices=deepcopy(devices),dbu_um=.001)
    for d in saved['devices']:d['id']='new'+d['id']
    return record,original,saved,current


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_full_56_partition_and_independent_three_omissions(fixture,control):
    result=subject.assess(*native_case(fixture,control))
    assert result['expected_topology_observed'] and result['all_original_native_partitions_preserved']
    assert [r['relation'] for r in result['landings']]==[
        'DISTINCT_SAVED_NATIVE_NETS' if i==subject._control(control) else 'SAME_SAVED_NATIVE_NET' for i in range(3)]
    for key in ('body_access_verified','physical_qualified','rf_qualified','external_supply_connected','controller_connected'):
        assert result[key] is False


@pytest.mark.parametrize('change',['body','gate','parameter','count','partial','merge','missing_upper','negative_old_net','unknown_layer','unavailable'])
def test_changed_native_graph_never_passes(fixture,change):
    args=native_case(fixture,'sel_a_via1' if change=='negative_old_net' else None)
    assert subject.assess(*args)['expected_topology_observed']
    record,original,saved,regions=args
    if change=='body':saved['devices'][0]['terminals'][-1]['net_id']='n0'
    if change=='gate':saved['devices'][0]['terminals'][1]['net_id']='n2'
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='count':saved['devices'].pop()
    if change=='partial':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    if change=='merge':regions[1]['net_id']='n0'
    if change=='missing_upper':regions.pop()
    if change=='negative_old_net':regions[5]['net_id']='body'
    if change=='unknown_layer':
        regions[-1]['native_layer_symbol']='invented'
        with pytest.raises(ValueError,match='Unknown finite'):subject.assess(*args)
        return
    result=subject.assess(*args,unavailable=['metal2_con'] if change=='unavailable' else ())
    assert not result['expected_topology_observed'] and result['diagnostics']


def test_v4_three_case_lineage_refused_before_any_generation(tmp_path):
    cases=[dict(name=n,control=c,source=str(tmp_path/n),native=str(tmp_path/(n+'native')),artifact_id='case_'+n)
        for n,c in zip(('positive','driver_via1','wire_gap'),(None,'driver_via1','wire_gap'))]
    with pytest.raises(ValueError,match='Complete positive'):
        subject._Context(tmp_path,cases=cases,readback=tmp_path/'readback',selected_rule_result=tmp_path/'rule',
            pdk_source=tmp_path/'pdk',outputs=[tmp_path/'new'],cancelled=None)
    assert not (tmp_path/'new').exists()
    assert subject.SOURCE_VERSION==subject.common.METAL3_VERSION


@pytest.mark.parametrize('control',[True,False,0,'driver_via1','wire_gap'])
def test_only_exact_input_supply_omissions_admitted(control):
    with pytest.raises(ValueError):subject._control(control)


def test_v5_missing_actual_receipt_refuses_before_output(tmp_path):
    cases=[dict(name=n,control=c,source=str(tmp_path/n),native=str(tmp_path/(n+'native')),artifact_id='case_'+n)
        for n,c in zip(('positive','driver_via1','driver_via2','wire_gap'),subject.common.METAL3_CONTROLS)]
    (tmp_path/'positive').mkdir()
    with pytest.raises(FileNotFoundError):
        subject._Context(tmp_path/'positive',cases=cases,readback=tmp_path/'readback',selected_rule_result=tmp_path/'rule',
            pdk_source=tmp_path/'pdk',outputs=[tmp_path/'new'],cancelled=None)
    assert not (tmp_path/'new').exists()
