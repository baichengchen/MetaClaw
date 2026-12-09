"""Independent ownership/mask fixtures for the opt-in input/SEL reroute.

These are synthetic geometry regressions, never retained native evidence.
The legacy25 contracts and all original source masks remain independent.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_solvers.rfic_array import driver_input_access as subject
from metaclaw_solvers.rfic_array import driver_selector_route as selector
from metaclaw_solvers.rfic_array.tests.test_driver_output_access import rect,native,source_rules
from metaclaw_solvers.rfic_array.tests.test_driver_input_access import fixture,native_case


def owned_record():
    wire=dict(subject.access._plain('sel_n_wire_0','gds:10:0',rect(0,0,5,.2)),
              ownership='external_selector_route_partition_pending')
    landing=[subject.access._plain('sel_access_'+kind,layer,rect(4.8,-.05,5.2,.25))
             for kind,layer in [('metal1','gds:8:0'),('via1','gds:19:0'),('metal2','gds:10:0')]]
    return dict(schema=selector.SEL_SCHEMA,version=selector.SEL_VERSION,
        operation_kind='sel_pin1_access',status='generated_selector_access_route',control=None,
        top_cell='TOP',dbu_um=.001,artifact_id='synthetic_sel22',
        source_binding=dict(project_id='synthetic_project',design_id='synthetic_design',
                            architecture='monolithic_on_die',design_revision_id='rev_0008'),
        plan=dict(status='proposed',control=None,wire=dict(status='proposed',wire_gap=False,installed=[wire]),
                  installed=landing+[dict(deepcopy(wire),id='sel_wire_0')]))


def test_version_bound_wrapped_wire_identity_keeps_every_other_field():
    record=owned_record();before=deepcopy(record)
    result=subject.reroute_wire_objects(record)
    assert record==before
    assert result['removed']==record['plan']['installed'][3:]
    assert result['retained']==record['plan']['installed'][:3]
    assert result['identity_map']==[dict(nested_wire_id='sel_n_wire_0',installed_wire_id='sel_wire_0')]
    assert subject.VERSION=='ihp-common-bias-v5-driver-input-supply-via1-v1'
    assert subject.REROUTE_VERSION!=subject.VERSION


@pytest.mark.parametrize('change',['version','gap','duplicate','geometry','layer','ownership',
                                  'unknown_id','hole','missing_cut','extra_shape','nested_duplicate'])
def test_wrapped_identity_does_not_admit_changed_or_unknown_objects(change):
    record=owned_record()
    if change=='version':record['version']='future_unreviewed'
    if change=='gap':record['plan']['wire']['wire_gap']=True
    if change=='duplicate':record['plan']['installed'].append(deepcopy(record['plan']['installed'][-1]))
    if change=='geometry':
        original_nested=deepcopy(record['plan']['wire']['installed'])
        record['plan']['installed'][-1]['outer_um'][0][0]+=.001
        assert record['plan']['wire']['installed']==original_nested
    if change=='layer':record['plan']['installed'][-1]['layer_id']='gds:8:0'
    if change=='ownership':record['plan']['installed'][-1]['ownership']='original_source'
    if change=='unknown_id':record['plan']['wire']['installed'][0]['id']='borrowed_wire_0'
    if change=='hole':record['plan']['installed'][-1]['holes_um']=[rect(1,.05,2,.15)]
    if change=='missing_cut':record['plan']['installed'].pop(1)
    if change=='extra_shape':record['plan']['installed'].append(subject.access._plain('foreign','gds:10:0',rect(8,8,9,9)))
    if change=='nested_duplicate':record['plan']['wire']['installed'].append(deepcopy(record['plan']['wire']['installed'][0]))
    with pytest.raises(ValueError):subject.reroute_wire_objects(record)


@pytest.mark.parametrize('side',['nested','installed'])
def test_persisted_wire_geometry_change_cannot_match_unchanged_other_copy(side):
    # A wire wrapper is not an independent geometric oracle. Persisted source
    # contains two values: alter exactly one, never a shared Python list.
    record=json.loads(json.dumps(owned_record()))
    nested=record['plan']['wire']['installed'][0]
    installed=record['plan']['installed'][-1]
    changed,untouched=(nested,installed) if side=='nested' else (installed,nested)
    before=deepcopy(untouched)
    changed['outer_um'][0][0]+=.001
    assert untouched==before
    with pytest.raises(ValueError,match='Exact unique wrapped wire membership required'):
        subject.reroute_wire_objects(record)


def hierarchy():
    pya=pytest.importorskip('pya');record=owned_record()
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell('TOP');owned=kl.create_cell(selector.SEL_CELL)
    for shape in record['plan']['installed']:
        _,layer,datatype=shape['layer_id'].split(':')
        owned.shapes(kl.layer(int(layer),int(datatype))).insert(subject.access._region(shape,.001))
    top.insert(pya.CellInstArray(owned.cell_index(),pya.Trans()))
    old=kl.create_cell('UNCHANGED_ORIGINAL')
    # Deliberate overlap at both endpoints: clearing a flattened merged M2
    # island or subtracting the old wire from it would destroy these old faces.
    for box in (pya.Box(-200,-100,300,300),pya.Box(4700,-100,5200,300)):
        old.shapes(kl.layer(10,0)).insert(box)
    old.shapes(kl.layer(19,0)).insert(pya.Box(-90,-90,90,90))
    old.shapes(kl.layer(6,0)).insert(pya.Box(-70,-70,70,70))
    old.shapes(kl.layer(8,0)).insert(pya.Box(-250,-150,350,350))
    old.shapes(kl.layer(8,1)).insert(pya.Text('ORIGINAL_A',pya.Trans(20,20)))
    top.insert(pya.CellInstArray(old.cell_index(),pya.Trans()))
    return kl,top,record,old


def test_owned_cell_removal_keeps_overlapping_original_faces_cuts_and_text():
    import pya
    kl,top,record,old=hierarchy()
    before=subject.layout._observed(kl,old,pya.Trans());binding=deepcopy(record)
    result=subject.remove_owned_sel_wire(kl,top,record)
    assert record==binding and result['removed']==record['plan']['installed'][3:]
    subject.layout._equal(subject.layout._observed(kl,old,pya.Trans()),before)
    actual=subject.layout._observed(kl,top,pya.Trans())
    assert (pya.Region(pya.Box(-200,-100,300,300))-actual[0][(10,0)]).is_empty()
    owned=subject.layout._observed(kl,kl.cell(selector.SEL_CELL),pya.Trans())
    assert set(owned[0])=={(8,0),(19,0),(10,0)}
    assert (owned[0][(10,0)] ^ subject.access._region(record['plan']['installed'][2],.001)).is_empty()
    assert actual[1]==before[1]


@pytest.mark.parametrize('change',['extra_mask','extra_text','shift','duplicate_instance','child_instance','missing_mask'])
def test_unproved_hierarchy_is_rejected_before_any_source_mutation(change):
    import pya
    kl,top,record,old=hierarchy();owned=kl.cell(selector.SEL_CELL)
    if change=='extra_mask':owned.shapes(kl.layer(10,0)).insert(pya.Box(9000,9000,9200,9200))
    if change=='extra_text':owned.shapes(kl.layer(8,1)).insert(pya.Text('UNOWNED',pya.Trans()))
    if change=='shift':
        next(i for i in top.each_inst() if i.cell_index==owned.cell_index()).transform(pya.Trans(5,0))
    if change=='duplicate_instance':top.insert(pya.CellInstArray(owned.cell_index(),pya.Trans(10000,0)))
    if change=='child_instance':owned.insert(pya.CellInstArray(old.cell_index(),pya.Trans()))
    if change=='missing_mask':owned.shapes(kl.layer(19,0)).clear()
    before=subject.layout._observed(kl,top,pya.Trans())
    with pytest.raises(ValueError):subject.remove_owned_sel_wire(kl,top,record)
    subject.layout._equal(subject.layout._observed(kl,top,pya.Trans()),before)


def test_non_owned_mask_on_removed_wire_cannot_disappear():
    import pya
    kl,top,record,old=hierarchy()
    foreign=pya.Region(pya.Box(1900,-30,2100,230));old.shapes(kl.layer(10,0)).insert(foreign)
    subject.remove_owned_sel_wire(kl,top,record)
    actual=subject.layout._observed(kl,top,pya.Trans())[0][(10,0)]
    assert (foreign-actual).is_empty()
    # Only the separately owned wire disappears, not the coincident foreign mask.
    assert (pya.Region(pya.Box(1000,0,1500,200)) & actual).is_empty()


def routing_fixture(fixture):
    terminals,shapes,regions,rule=deepcopy(fixture)
    rule['upper'].update(clearance_um=.24,minimum_area_um2=.144)
    rule['upper']['raw_values']['Mn_f_w']=10.
    endpoints=[]
    for identity,x in ((selector.SEL_DRIVER,-1.5),('pc_ch_00.SEL',5.5)):
        face=subject.access._plain(identity,'gds:10:0',rect(x-.25,1.75,x+.25,2.25))
        shapes.append(face);regions.append(native(face,'old_sel','metal2_con'))
        endpoints.append(dict(id=identity,shape=deepcopy(face),anchor_um=[x,2.],native_net_id='old_sel'))
    return terminals,shapes,regions,endpoints,rule


def test_reserved_full_input_pads_are_avoided_by_complete_replacement_wire(fixture):
    import pya
    terminals,shapes,regions,endpoints,rule=routing_fixture(fixture);before=deepcopy((terminals,shapes,regions,endpoints,rule))
    result=subject.plan_rerouted(terminals,shapes,regions,endpoints,rule=rule,dbu=.001,bounds=[-3,-1,7,7])
    assert result['status']=='proposed',result
    assert (terminals,shapes,regions,endpoints,rule)==before
    wire=pya.Region()
    for shape in result['replacement_wire']['installed']:wire+=subject.access._region(shape,.001)
    assert result['replacement_wire']['expected_old_net_union']==[]
    for landing in result['landings']:
        pad=subject.access._region(subject.access._plain('pad','gds:10:0',landing['proposal']['metal2']),.001)
        assert (wire & pad.sized(600)).is_empty()
        pin=pya.Region()
        terminal=next(t for t in terminals if t['key']==landing['key'])
        for polygon in terminal['polygons']:pin+=subject.access._region(polygon,.001)
        lower=subject.access._region(subject.access._plain('pad','gds:8:0',landing['proposal']['metal1']),.001)
        assert (lower-pin).is_empty()
    assert subject._claims()['long_route_added'] is False
    assert result['long_route_added'] is True and result['physical_qualified'] is False


@pytest.mark.parametrize('change',['wrong_net','wrong_id','partial_face','source_grid','clearance'])
def test_reroute_endpoints_and_process_policy_cannot_be_changed(fixture,change):
    terminals,shapes,regions,endpoints,rule=routing_fixture(fixture)
    if change=='wrong_net':endpoints[0]['native_net_id']='foreign'
    if change=='wrong_id':endpoints[0]['id']=selector.DRIVER
    if change=='partial_face':endpoints[0]['shape']['outer_um'][0][0]-=.005
    if change=='source_grid':endpoints[0]['anchor_um'][0]+=.0005
    if change=='clearance':rule['upper']['wide_clearance_um']=.24
    with pytest.raises(ValueError):subject.plan_rerouted(terminals,shapes,regions,endpoints,rule=rule,dbu=.001,bounds=[-3,-1,7,7])


def test_reroute_cancellation_checked_without_changing_source(fixture):
    args=routing_fixture(fixture);before=deepcopy(args)
    with pytest.raises(InterruptedError):
        subject.plan_rerouted(*args[:4],rule=args[4],dbu=.001,bounds=[-3,-1,7,7],cancelled=lambda:True)
    assert args==before


def replacement_native_case(fixture,control=None):
    """Old/new wires differ; same endpoints and exact56-device graph remain."""
    record,original,saved,regions=native_case(fixture,control)
    old=subject.access._plain('old_wire','gds:10:0',rect(10,0,14,.2))
    endpoints=[subject.access._plain('face0','gds:10:0',rect(9.8,-.1,10.3,.3)),
               subject.access._plain('face1','gds:10:0',rect(13.7,-.1,14.2,.3))]
    original['native_regions'] += [native(s,'sel','metal2_con') for s in [old,*endpoints]]
    regions += [native(s,'sel','metal2_con') for s in endpoints]
    new=[subject.access._plain('wire0','gds:10:0',rect(10,0,10.2,2.2)),
         subject.access._plain('wire1','gds:10:0',rect(10,2,14.2,2.2)),
         subject.access._plain('wire2','gds:10:0',rect(14,0,14.2,2.2))]
    regions += [native(s,'sel','metal2_con') for s in new]
    record.update(version=subject.REROUTE_VERSION,**subject._claims(subject.REROUTE_VERSION))
    record['plan'].update(source_selector_net='sel',replacement_wire=dict(installed=new))
    record['installed']=subject._reroute_installed(record['plan'],record['rules'],control)
    record['sel_reroute']=dict(removed_exclusive_metal2=[dict(outer_um=rect(10.3,0,13.7,.2),holes_um=[])],
                             endpoints=[dict(native_net_id='sel'),dict(native_net_id='sel')])
    return record,original,saved,regions


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_substitution_queries_only_retained_material_and_preserves_56_partitions(fixture,control):
    args=replacement_native_case(fixture,control);before=deepcopy(args)
    result=subject.assess(*args)
    assert args==before
    assert result['expected_topology_observed'],result['diagnostics']
    assert result['all_original_native_partitions_preserved']
    assert result['substituted_material']==args[0]['sel_reroute']['removed_exclusive_metal2']
    assert len(result['replacement_wire_support'])==3
    assert result['body_access_verified'] is False and result['physical_qualified'] is False


@pytest.mark.parametrize('change',['foreign_exclusion','uncovered_exclusion','erase_net','old_face_missing',
                                  'replacement_missing','replacement_wrong_net','body','gate','parameter','count','unknown_layer'])
def test_relocation_does_not_hide_original_or_new_native_failures(fixture,change):
    args=replacement_native_case(fixture);record,original,saved,regions=args
    assert subject.assess(*args)['expected_topology_observed']
    raises=False
    if change=='foreign_exclusion':original['native_regions'].append(native(subject.access._plain('foreign','gds:10:0',rect(11,0,12,.2)),'other','metal2_con'));raises=True
    if change=='uncovered_exclusion':record['sel_reroute']['removed_exclusive_metal2'][0]['outer_um']=rect(10.3,0,13.7,.3);raises=True
    if change=='erase_net':
        only=subject.access._plain('sole','gds:10:0',rect(10,0,14,.2))
        original['native_regions']=[r for r in original['native_regions'] if r['net_id']!='sel']+[native(only,'sel','metal2_con')]
        record['sel_reroute']['removed_exclusive_metal2']=[dict(outer_um=rect(10,0,14,.2),holes_um=[])]
        raises=True
    if change=='old_face_missing':regions[-5]['polygons'][0]['outer_dbu'][0][0]+=1
    if change=='replacement_missing':regions.pop()
    if change=='replacement_wrong_net':regions[-1]['net_id']='n0'
    if change=='body':saved['devices'][0]['terminals'][-1]['net_id']='n0'
    if change=='gate':saved['devices'][0]['terminals'][1]['net_id']='n2'
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='count':saved['devices'].pop()
    if change=='unknown_layer':regions[-1]['native_layer_symbol']='unreviewed';raises=True
    if raises:
        with pytest.raises(ValueError):subject.assess(*args)
    else:assert not subject.assess(*args)['expected_topology_observed']


def _writer_context(tmp_path,monkeypatch,fixture):
    source=tmp_path/'source';source.mkdir()
    (source/'project.json').write_bytes(b'{"synthetic":true}\n')
    (source/'intended-parent.cir').write_bytes(b'* synthetic preserved circuit bytes\n')
    inputs=subject.parent._InspectionInputs();inputs.tree(source)
    ctx=SimpleNamespace(source=source,rows=[],readback=source,rules_path=source/'rule',
        record=dict(artifact_id='source24',source_binding=owned_record()['source_binding']),
        base=SimpleNamespace(record=dict(artifact_id='source22')),
        batch=SimpleNamespace(inputs=inputs),
        original=dict(request_binding=dict(geometry_artifact_id='source24')),check=inputs.current)
    def geometry(context,pdk):
        kl,top,record,_=hierarchy();subject.remove_owned_sel_wire(kl,top,record)
        native_record,_,_,_=replacement_native_case(fixture)
        return kl,top,deepcopy(fixture[0]),deepcopy(fixture[3]),[-3,-1,16,8],native_record['plan'],native_record['sel_reroute']
    monkeypatch.setattr(subject,'_reroute_geometry',geometry)
    monkeypatch.setattr(subject.common,'_intent',lambda data:data)
    return ctx


@pytest.mark.parametrize('change',[None,'original_mask','original_text','original_transform','replacement',
                                  'cut','circuit','project','source_binding','removed_material','version'])
def test_generated_reroute_reopens_and_rejects_owned_or_original_mutations(tmp_path,monkeypatch,fixture,change):
    """Actual writer/GDS comparison with synthetic admission, not native proof."""
    import pya
    ctx=_writer_context(tmp_path,monkeypatch,fixture)
    out=tmp_path/'new'
    record=subject._generate_reroute(ctx,out,Path('synthetic_pdk'),'fresh_input_v2',None)
    ctx.batch.inputs.tree(out)
    assert subject._record(out)==record
    assert subject._verify_reroute(out,record,ctx,Path('synthetic_pdk'))==record
    if change is None:return
    if change in ('original_mask','original_text','original_transform','replacement','cut'):
        kl=pya.Layout();kl.read(str(out/'parent.gds'));top=kl.cell('TOP');old=kl.cell('UNCHANGED_ORIGINAL')
        if change=='original_mask':old.shapes(kl.layer(8,0)).insert(pya.Box(7000,7000,7100,7100))
        if change=='original_text':old.shapes(kl.layer(8,1)).insert(pya.Text('MUTATION',pya.Trans()))
        if change=='original_transform':next(i for i in top.each_inst() if i.cell_index==old.cell_index()).transform(pya.Trans(5,0))
        if change=='replacement':kl.cell(subject.CELL).shapes(kl.layer(10,0)).insert(pya.Box(8000,7000,8200,7200))
        if change=='cut':kl.cell(selector.SEL_CELL).shapes(kl.layer(19,0)).clear()
        kl.write(str(out/'parent.gds'))
    elif change in ('circuit','project'):
        path=out/('intended-parent.cir' if change=='circuit' else 'project.json');path.write_bytes(path.read_bytes()+b'changed')
    elif change=='source_binding':record['source_binding']['design_revision_id']='rev_0009'
    elif change=='removed_material':record['sel_reroute']['removed_exclusive_metal2'][0]['outer_um'][0][0]+=.001
    elif change=='version':
        record['version']=subject.VERSION
        subject.yaml_io.write_yaml(out/'input-access.yaml',record,overwrite=True,max_bytes=subject.layout.LIMIT)
        with pytest.raises(ValueError):subject._record(out)
        return
    with pytest.raises(ValueError):subject._verify_reroute(out,record,ctx,Path('synthetic_pdk'))


@pytest.mark.parametrize('name',['project.json','intended-parent.cir'])
def test_reroute_publication_uses_captured_bytes_despite_transient_live_read(tmp_path,monkeypatch,fixture,name):
    """A second source read can lie and restore; admitted bytes must be copied."""
    ctx=_writer_context(tmp_path,monkeypatch,fixture);out=tmp_path/'new'
    original=Path.read_bytes;target=ctx.source/name;calls=[]
    expected={n:ctx.batch.inputs.files[ctx.source/n] for n in ('project.json','intended-parent.cir')}
    def transient(path):
        if path==target:
            calls.append(path)
            retained=original(path);path.write_bytes(b'x'*len(retained))
            try:return original(path)
            finally:path.write_bytes(retained)
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',transient)
    subject._generate_reroute(ctx,out,Path('synthetic_pdk'),'fresh_input_v2',None)
    assert calls==[]
    assert {n:original(out/n) for n in expected}==expected
    ctx.check()


@pytest.mark.parametrize('name',['project.json','intended-parent.cir'])
def test_reroute_reopen_compares_captured_states_not_transient_equal_live_states(tmp_path,monkeypatch,fixture,name):
    ctx=_writer_context(tmp_path,monkeypatch,fixture);out=tmp_path/'new'
    record=subject._generate_reroute(ctx,out,Path('synthetic_pdk'),'fresh_input_v2',None)
    # A newly opened operation captures this changed output. Both second live
    # reads below impersonate one identical transient value, then restore.
    (out/name).write_bytes(b'* different captured output\n')
    ctx.batch.inputs.tree(out)
    original=Path.read_bytes;targets={ctx.source/name,out/name};calls=[]
    def transient(path):
        if path in targets:
            calls.append(path);retained=original(path);path.write_bytes(b'* same transient state\n')
            try:return original(path)
            finally:path.write_bytes(retained)
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',transient)
    with pytest.raises(ValueError,match='Original project/circuit/eight ports changed'):
        subject._verify_reroute(out,record,ctx,Path('synthetic_pdk'))
    assert calls==[]
    ctx.check()


@pytest.mark.parametrize('name',['project.json','intended-parent.cir'])
def test_reroute_missing_captured_source_refused_before_publication(tmp_path,monkeypatch,fixture,name):
    ctx=_writer_context(tmp_path,monkeypatch,fixture);out=tmp_path/'new'
    del ctx.batch.inputs.files[ctx.source/name]
    with pytest.raises(ValueError,match='must already be captured'):
        subject._generate_reroute(ctx,out,Path('synthetic_pdk'),'fresh_input_v2',None)
    assert not out.exists()
