"""Independent finite v5 chain/control regressions; no native execution."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import driver_common_bias_return as subject
from metaclaw_solvers.rfic_array.tests.test_driver_common_return import fixture, rect, shape, region


@pytest.fixture(scope='module')
def rule():
    pdk=Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    return subject.metal3_access_rules(pdk)


def source(fixture):
    ends,shapes,regions,_=deepcopy(fixture)
    m2=shape('source_phase_m2','gds:10:0',rect(8.5,.85,9.5,1.15))
    m3=shape('source_phase_m3','gds:30:0',rect(8.5,.85,9.5,1.15))
    v1=shape('source_phase_v1','gds:19:0',rect(8.905,.905,9.095,1.095))
    v2=shape('source_phase_v2','gds:29:0',rect(8.905,.905,9.095,1.095))
    shapes.extend([m2,m3,v1,v2]);regions.extend([dict(region(m2,'gnd'),native_layer_symbol='metal2_con'),dict(region(m3,'gnd'),native_layer_symbol='metal3_con')])
    return ends,shapes,regions


def plan(fixture,rule,control=None):
    result=subject.plan_metal3_access(*source(fixture),rule=rule,bounds=[0.,0.,10.,4.],control=control)
    assert result['status']=='proposed',result
    return result


def test_source_rules_and_exact_existing_chain_are_distinct_from_v4(fixture,rule):
    args=source(fixture);before=deepcopy(args);groups,_,_=subject._selected(*args,rule['lower'])
    proof=subject.existing_phase_metal3_access(args[0][1],groups[1],args[1],args[2],rule=rule)
    assert proof['status']=='supported' and args==before
    assert proof['metal2_access']['upper']['shape']['id']=='source_phase_m2'
    assert proof['upper']['shape']['id']=='source_phase_m3'
    assert [c['shape']['id'] for c in proof['source_via2']]==['source_phase_v2']
    assert proof['source_via2'][0]['complete_lower_enclosure'] and proof['source_via2'][0]['complete_upper_enclosure']
    assert rule['bridge']['via_width_um']==.19 and rule['bridge']['enclosure_um']==.05
    assert rule['bridge']['metal_clearance_um']==.6
    assert subject.METAL3_VERSION!=subject.EXISTING_VERSION


@pytest.mark.parametrize('mutation',['missing_v2','wrong_size','partial_m2','partial_m3','hole','wrong_net','remote_same_net','ambiguous','missing_query'])
def test_no_incomplete_or_net_named_existing_chain(fixture,rule,mutation):
    ends,shapes,regions=source(fixture)
    if mutation=='missing_v2':shapes.pop()
    elif mutation=='wrong_size':shapes[-1]['outer_um']=rect(8.91,.905,9.095,1.095)
    elif mutation=='partial_m2':shapes[-1]['outer_um']=rect(9.35,.905,9.54,1.095)
    elif mutation=='partial_m3':shapes[-3]['outer_um']=rect(8.5,.93,9.5,1.15)
    elif mutation=='hole':regions[-1]['polygons'][0]['holes_dbu']=[[[8990,990],[9010,990],[9010,1010],[8990,1010]]]
    elif mutation=='wrong_net':regions[-1]['net_id']='vss'
    elif mutation=='remote_same_net':shapes[-3]['outer_um']=rect(8.5,2.,9.5,2.3)
    elif mutation=='ambiguous':shapes.append(dict(deepcopy(shapes[-3]),id='second_m3'))
    else:regions.pop()
    groups,_,_=subject._selected(ends,shapes,regions,rule['lower'])
    result=subject.existing_phase_metal3_access(ends[1],groups[1],shapes,regions,rule=rule)
    assert result['status']=='blocked'


@pytest.mark.parametrize('control',subject.METAL3_CONTROLS)
def test_independent_controls_preserve_original_masks_and_finite_source_path(fixture,rule,control):
    import pya
    args=source(fixture);before=deepcopy(args)
    result=subject.plan_metal3_access(*args,rule=rule,bounds=[0.,0.,10.,4.],control=control)
    assert result['status']=='proposed',result
    assert args==before and result['preserved_existing_cut_ids']==['source_phase_v1','source_phase_v2']
    ids={s['id'] for s in result['installed']}
    assert ('common_bias_driver_via1' in ids) is (control!='driver_via1')
    assert ('common_bias_driver_via2' in ids) is (control!='driver_via2')
    assert not ids.intersection(s['id'] for s in args[1])
    assert result['source_geometry_graph']['complete'] and result['source_geometry_graph']['wire_faces_attached']
    assert result['source_geometry_graph']['endpoints_same_island'] is (control is None)
    old=pya.Region()
    for s in args[1]:old+=subject.output._region(s,.001)
    assert (subject.output._region(result['gap'],.001)&old).is_empty()
    assert all(result[k] is False for k in ('body_access_verified','external_ground_connected','physical_qualified','rf_qualified','parent_adopted','intended_circuit_changed'))


@pytest.mark.parametrize('control',['driver_via1','driver_via2'])
def test_cut_control_diff_is_exactly_one_new_cut_not_an_existing_cut(fixture,rule,control):
    positive=plan(fixture,rule);negative=plan(fixture,rule,control)
    assert negative['driver_landing']==positive['driver_landing'] and negative['route']==positive['route']
    assert negative['installed']==[s for s in positive['installed'] if s['id']!='common_bias_'+control]


@pytest.mark.parametrize('layer',['gds:30:0','gds:30:22','gds:29:0','gds:49:0'])
def test_remote_same_native_metal_and_foreign_cuts_remain_obstacles(fixture,rule,layer):
    ends,shapes,regions=source(fixture);wall=shape('foreign_wall',layer,rect(4.8,0.,5.2,4.));shapes.append(wall)
    if layer=='gds:30:0':regions.append(dict(region(wall,'gnd'),native_layer_symbol='metal3_con'))
    result=subject.plan_metal3_access(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])
    assert result['status']=='blocked' and result['existing_phase_chain']['upper']['shape']['id']=='source_phase_m3'


def test_metal2_wall_does_not_bar_legitimate_other_layer_or_get_deleted(fixture,rule):
    ends,shapes,regions=source(fixture);wall=shape('foreign_m2_wall','gds:10:0',rect(4.8,0.,5.2,4.))
    shapes.append(wall);regions.append(dict(region(wall,'other'),native_layer_symbol='metal2_con'));before=deepcopy(shapes)
    value=subject.plan_metal3_access(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])
    assert value['status']=='proposed',value
    assert shapes==before and all(s['id']!='foreign_m2_wall' for s in value['installed'])


@pytest.mark.parametrize('mutation',['missing_m3','missing_m2','partial_v2_face','labels_only'])
def test_finite_three_layer_graph_never_follows_native_names(fixture,rule,mutation):
    args=source(fixture);value=plan(fixture,rule,'wire_gap' if mutation=='labels_only' else None)
    regions=[];symbols={'gds:8:0':'metal1_con','gds:10:0':'metal2_con','gds:30:0':'metal3_con'}
    for s in args[1]+value['installed']:
        if s['layer_id'] in symbols:regions.append(dict(region(s,'identical_name'),native_layer_symbol=symbols[s['layer_id']]))
    if mutation=='missing_m3':regions=[r for r in regions if r['native_layer_symbol']!='metal3_con']
    elif mutation=='missing_m2':regions=[r for r in regions if r['native_layer_symbol']!='metal2_con']
    elif mutation=='partial_v2_face':
        import pya
        # A hole appended to every individual polygon is not a union-level
        # removal: it may lie outside a wire polygon's hull. Subtract from the
        # complete finite layer instead, then serialize legal Boolean polygons.
        baseline=subject.metal3_hard_path(args[0],value['installed'],regions,rule=rule,chain=value['existing_phase_chain'])
        assert baseline['complete'] and baseline['endpoints_same_island']
        before=pya.Region()
        for s in args[1]+value['installed']:
            if s['layer_id']=='gds:30:0':before+=subject.output._region(s,.001)
        before.merge();before.flatten()
        cut=subject.output._region(value['existing_phase_chain']['source_via2'][0]['shape'],.001)
        hole=pya.Region(pya.Box(8990,990,9010,1010))
        assert (cut-before).is_empty() and (hole-cut).is_empty()
        changed=(before-hole).merged();changed.flatten()
        assert (before^changed).area()==400
        assert ((before-changed)^hole).is_empty()
        assert (cut-changed).area()==400
        polygons=[]
        for p in changed.each():
            polygons.append({'outer_dbu':[[v.x,v.y] for v in p.each_point_hull()],
                'holes_dbu':[[[v.x,v.y] for v in p.each_point_hole(i)] for i in range(p.holes())]})
        regions=[r for r in regions if r['native_layer_symbol']!='metal3_con']
        regions.append({'net_id':'identical_name','native_layer_symbol':'metal3_con','polygons':polygons})
    report=subject.metal3_hard_path(args[0],value['installed'],regions,rule=rule,chain=value['existing_phase_chain'])
    assert not report['endpoints_same_island']
    if mutation!='labels_only':assert not report['complete']
    if mutation=='partial_v2_face':
        face=next(r for r in report['cut_faces'] if r['id']=='source_phase_v2')
        assert face['lower'] and not face['upper'] and not face['finite_faces_complete']


@pytest.mark.parametrize('control',['phase_via1','phase_via2',True,False,1,'unknown'])
def test_original_cut_omission_or_untyped_control_refused(fixture,rule,control):
    with pytest.raises(ValueError):subject.plan_metal3_access(*source(fixture),rule=rule,bounds=[0.,0.,10.,4.],control=control)


@pytest.mark.parametrize('control',subject.METAL3_CONTROLS)
def test_actual_gds_reopen_keeps_every_original_shape_and_cut(fixture,rule,tmp_path,control):
    import pya
    args=source(fixture);value=plan(fixture,rule,control)
    old=pya.Layout();old.dbu=.001;top=old.create_cell(subject.parent.TOP)
    for s in args[1]:
        _,layer,datatype=s['layer_id'].split(':');top.shapes(old.layer(int(layer),int(datatype))).insert(subject.output._region(s,.001))
    old.write(str(tmp_path/'original.gds'))
    candidate=pya.Layout();candidate.read(str(tmp_path/'original.gds'));owner=candidate.create_cell(subject.METAL3_CELL)
    for s in value['installed']:
        _,layer,datatype=s['layer_id'].split(':');owner.shapes(candidate.layer(int(layer),int(datatype))).insert(subject.output._region(s,.001))
    candidate.cell(subject.parent.TOP).insert(pya.CellInstArray(owner.cell_index(),pya.Trans()));candidate.write(str(tmp_path/'candidate.gds'))
    reopened=pya.Layout();reopened.read(str(tmp_path/'candidate.gds'))
    subject.selector._preserved(old,reopened,subject.parent.TOP,value['installed'],owned_cell=subject.METAL3_CELL)
    # Independent old cut removal is a real delta, not a permissive net-name
    # fixture. Keep all Layout owners alive throughout lazy Region comparison.
    reopened.cell(subject.parent.TOP).shapes(reopened.layer(29,0)).clear()
    with pytest.raises(ValueError):subject.selector._preserved(old,reopened,subject.parent.TOP,value['installed'],owned_cell=subject.METAL3_CELL)


def test_new_via_screen_rejects_small_lower_face_and_remote_same_net_cut(fixture,rule):
    import pya
    args=source(fixture);value=plan(fixture,rule);chain=value['existing_phase_chain']
    added=pya.Region()
    for s in value['installed']:
        if s['layer_id']=='gds:30:0':added+=subject.output._region(s,.001)
    added.merge();whole=(added+subject.output._region(chain['upper']['shape'],.001)).merged()
    cut=next(s for s in value['installed'] if s['id']=='common_bias_driver_via2')
    cr=subject.output._region(cut,.001);lower=subject.polygons._r(value['driver_landing']['metal2'],.001)
    rows=[(s,subject.output._region(s,.001)) for s in args[1]]
    errors=subject._screen_new_metal3(added,whole,cr,cr,rows,chain,rule=rule,bounds=[0.,0.,10.,4.])
    assert 'NEW_VIA2_LOWER_ENCLOSURE' in {e['code'] for e in errors}
    rows.append((dict(cut,id='foreign_cut_same_net'),cr))
    errors=subject._screen_new_metal3(added,whole,cr,lower,rows,chain,rule=rule,bounds=[0.,0.,10.,4.])
    assert any(e['code']=='FOREIGN_VIA2_SPACING' and e['object_id']=='foreign_cut_same_net' for e in errors)


def test_retained372_chain_is_exact_but_not_an_admission_record(rule):
    import json
    repo=Path(__file__).resolve().parents[4];pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual372 campaign not available')
    root=Path(pointer.read_text().strip());path=root/'driver-common-bias-metal2-diagnosis-01/summary.json'
    if not path.is_file():pytest.skip('Actual372 diagnosis not available')
    value=json.loads(path.read_text());geometry=json.loads((path.parent/'geometry.json').read_text())
    proposal=json.loads((root/'driver-common-bias-existing-access-proposal-01/proposal.json').read_text())
    native=json.loads(Path(proposal['saved_observation']).read_text())
    assert not value['some_landing_pair_shares_free_component']
    assert value['first_attempt_replay']['reason']=='NO_CLEAR_METAL2_PATH' and value['first_attempt_replay']['visited_nodes']>0
    groups,_,_=subject._selected(proposal['endpoints'],geometry['shapes'],native['native_regions'],rule['lower'])
    chain=subject.existing_phase_metal3_access(proposal['endpoints'][1],groups[1],geometry['shapes'],native['native_regions'],rule=rule)
    assert chain['status']=='supported' and chain['upper']['shape']['id']=='old_30_0_2252'
    assert [c['shape']['id'] for c in chain['source_via2']]==['old_29_0_2211']
    assert value['current_ancestry_admitted'] is False and value['native_prepared'] is False


def native_case(fixture,rule,control):
    from metaclaw_solvers.rfic_array.tests.test_driver_common_bias_return import _case
    record,original,saved,_=_case(fixture,control is not None)
    args=source(fixture);value=plan(fixture,rule,control)
    original['native_regions'].extend(deepcopy(args[2][-2:]))
    record.update(version=subject.METAL3_VERSION,scope=subject.METAL3_SCOPE,control=control,rules=rule,plan=value)
    observed=deepcopy(original['native_regions'])
    if control is None:
        for row in observed:
            if row['net_id'] in ('vss','gnd'):row['net_id']='joined'
    symbols={'gds:8:0':'metal1_con','gds:10:0':'metal2_con','gds:30:0':'metal3_con'}
    for s in value['installed']:
        if s['layer_id'] not in symbols:continue
        if control is None:net='joined'
        elif s['layer_id']=='gds:8:0':net='vss'
        elif s['layer_id']=='gds:10:0':net='gnd' if control=='driver_via1' else 'vss'
        elif control in ('driver_via1','driver_via2'):net='gnd'
        else:
            driver=subject.polygons._r(value['driver_landing']['metal2'],.001)
            net='vss' if not (subject.output._region(s,.001)&driver).is_empty() else 'gnd'
        observed.append(dict(region(s,net),native_layer_symbol=symbols[s['layer_id']]))
    return record,original,saved,observed


@pytest.mark.parametrize('control',subject.METAL3_CONTROLS)
def test_saved_three_layer_oracle_preserves_56_devices_body_and_every_old_region(fixture,rule,control,tmp_path):
    from metaclaw_core import yaml_io
    args=native_case(fixture,rule,control);before=deepcopy(args)
    report=subject.assess_metal3_access(*args)
    assert args==before and report['expected_topology_observed'],report
    assert report['device_count']==56 and report['hard_metal_path']['endpoints_same_island'] is (control is None)
    assert report['hard_metal_path']['wire_faces_attached']
    assert report['source_route_version']==subject.METAL3_VERSION
    assert all(report[k] is False for k in ('physical_qualified','rf_qualified','body_access_verified','body_domain_qualified','external_ground_connected','parent_adopted'))
    yaml_io.write_yaml(tmp_path/'assessment.yaml',report)
    assert yaml_io.read_yaml(tmp_path/'assessment.yaml')==report
    with pytest.raises(ValueError):subject.assess_existing_access(*args)


@pytest.mark.parametrize('mutation',['missing_m3','old_m2_removed','foreign_name','body','parameter','device','query'])
def test_saved_metal3_oracle_fails_closed_on_incomplete_or_changed_native_source(fixture,rule,mutation):
    record,old,saved,observed=native_case(fixture,rule,None)
    assert subject.assess_metal3_access(record,old,saved,observed)['expected_topology_observed']
    if mutation=='missing_m3':observed[:]=[r for r in observed if r['native_layer_symbol']!='metal3_con']
    elif mutation=='old_m2_removed':observed[:]=[r for r in observed if r['native_layer_symbol']!='metal2_con']
    elif mutation=='foreign_name':
        for r in observed:
            if r['native_layer_symbol']=='metal3_con':r['net_id']='foreign'
    elif mutation=='body':saved['devices'][0]['terminals'][-1]['net_id']='driver_vdd'
    elif mutation=='parameter':saved['devices'][0]['parameters'][0]['value']+=.01
    elif mutation=='device':saved['devices'].pop()
    if mutation=='device':
        with pytest.raises(ValueError,match='Exact56-device saved parent inventory required'):
            subject.assess_metal3_access(record,old,saved,observed)
        return
    report=subject.assess_metal3_access(record,old,saved,observed,unavailable=['metal3_con'] if mutation=='query' else [])
    assert not report['expected_topology_observed'] and report['diagnostics']


@pytest.mark.parametrize('control',subject.METAL3_CONTROLS)
def test_v5_production_generation_reopens_exact_masks_and_serializes_record(fixture,rule,tmp_path,monkeypatch,control):
    import pya
    from types import SimpleNamespace
    from metaclaw_solvers.rfic_array.tests.test_driver_common_return import original_circuit
    args=source(fixture);baseline=tmp_path/'original';baseline.mkdir()
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(subject.parent.TOP)
    for s in args[1]:
        _,layer,datatype=s['layer_id'].split(':');top.shapes(kl.layer(int(layer),int(datatype))).insert(subject.output._region(s,.001))
    kl.write(str(baseline/'parent.gds'));(baseline/'intended-parent.cir').write_bytes(original_circuit());(baseline/'project.json').write_text('{}')
    rb=tmp_path/'prior';rb.mkdir();rules=tmp_path/'prior-rules.yaml';rules.write_text('synthetic: true\n')
    inputs=subject.output._Inputs();inputs.tree(baseline);inputs.tree(rb);inputs.add(rules)
    ctx=SimpleNamespace(source=baseline,record=dict(top_cell=subject.parent.TOP,source_binding={'synthetic':'only'}),rows=[],readback=rb,rules_path=rules,
        original=dict(native_regions=args[2],request_binding={'synthetic':'only'}),batch=SimpleNamespace(inputs=inputs),check=inputs.current)
    def geometry(*unused):
        owner=pya.Layout();owner.read(str(baseline/'parent.gds'))
        return owner,owner.cell(subject.parent.TOP),deepcopy(args[1]),deepcopy(args[0]),deepcopy(rule['lower']),[0.,0.,10.,4.]
    # Synthetic admission only; actual planner, writer, re-open, exact-mask,
    # record serialization and independently repeated plan remain real.
    monkeypatch.setattr(subject,'_geometry',geometry);monkeypatch.setattr(subject,'metal3_access_rules',lambda unused:deepcopy(rule))
    out=tmp_path/'candidate';record=subject._escape_generate(ctx,out,'synthetic_pdk','synthetic_metal3',control,existing_phase=True,metal3=True)
    assert record['status']=='generated_finite_return_unlowered',record
    assert subject._escape_verify(out,ctx,'synthetic_pdk',existing_phase=True,metal3=True)==record
    assert (out/'intended-parent.cir').read_bytes()==original_circuit()
    assert subject._native_context(record)['source_route_version']==subject.METAL3_VERSION
    assert subject._native_context(record)['port_mapping']==subject.PORT_MAPPING
    with pytest.raises(ValueError):subject._escape_record(out,existing_phase=True)
    before=pya.Layout();before.read(str(baseline/'parent.gds'));after=pya.Layout();after.read(str(out/'parent.gds'))
    old=subject.layout._observed(before,before.cell(subject.parent.TOP),pya.Trans())[0]
    new=subject.layout._observed(after,after.cell(subject.parent.TOP),pya.Trans())[0]
    for layer,r in old.items():assert (r-new[layer]).is_empty()
    for layer,omission in [((19,0),'driver_via1'),((29,0),'driver_via2')]:
        assert (new[layer]-old[layer]).count()==(0 if control==omission else 1)
    after.cell(subject.parent.TOP).shapes(after.layer(29,0)).clear();after.write(str(out/'parent.gds'))
    with pytest.raises(ValueError):subject._escape_verify(out,ctx,'synthetic_pdk',existing_phase=True,metal3=True)


def test_v5_full_admission_and_closed_four_case_matrix_precede_any_generation(tmp_path,monkeypatch):
    rows=[dict(name=name,control=control,source=str(tmp_path/(name+'-source')),native=str(tmp_path/(name+'-native')),artifact_id=name)
        for name,control in zip(('positive','driver_via1','driver_via2','wire_gap'),subject.METAL3_CONTROLS)]
    def reject(*args,**kwargs):raise ValueError('Full current22 admission required')
    monkeypatch.setattr(subject.legacy,'_Context',reject)
    monkeypatch.setattr(subject,'_escape_generate',lambda *args,**kwargs:pytest.fail('Generation before admission'))
    with pytest.raises(ValueError,match='Full current22'):
        subject.prepare_metal3_access_cases(tmp_path/'source',cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rules',pdk_source='synthetic',profile={},route_cases=rows,receipt_path=tmp_path/'receipt.yaml')
    for bad in (rows[:3],list(reversed(rows)),[dict(r,control='phase_via2') if i==2 else r for i,r in enumerate(rows)]):
        with pytest.raises(ValueError):subject._escape_rows(bad,new=True,existing_phase=True,metal3=True)
    with pytest.raises(ValueError):subject._escape_rows(rows,new=True,existing_phase=True)
    assert not (tmp_path/'positive-source').exists()
