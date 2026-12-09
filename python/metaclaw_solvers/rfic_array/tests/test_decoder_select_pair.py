"""Synthetic integration boundaries; never a physical70 source or native run."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import driver_output_access as access
from metaclaw_solvers.rfic_array import phase_driver_parent as existing
from metaclaw_solvers.rfic_array import control_decoder


@pytest.fixture
def subject():return existing


def rect(a,b,c,d):return [[a,b],[c,b],[c,d],[a,d]]


def rules():
    # Explicit independent software specimen, not an admitted process recipe.
    return {'lower':{'grid_um':.005,'width_um':.16,'clearance_um':.6,'values':{'M1_b':.18},
        'masks':{'metal1_drw':'gds:8:0','metal1_filler':'gds:8:22','via1_drw':'gds:19:0','cont_drw':'gds:6:0'}},
        'upper':{'grid_um':.005,'width_um':.2,'minimum_area_um2':.144,'clearance_um':.4,
        'wide_clearance_um':.6,'wide_threshold_um':2.,'raw_values':{'Mn_b':.21,'Mn_f_w':2.},
        'source_masks':{'metal2_drw':'gds:10:0','metal2_filler':'gds:10:22','via1_drw':'gds:19:0','via2_drw':'gds:29:0'}},
        'escape':{'grid_um':.005,'cut_width_um':.19,'pad_width_um':.29,'metal2_length_um':.50,
        'metal1_clearance_um':.22,'metal2_clearance_um':.24,'via1_clearance_um':.29,
        'raw_values_um':{'M1_a':.16,'M1_d':.09,'Mn_d':.144,'V1_c1':.05,'M2_c1':.05}}}


def geometry():
    pytest.importorskip('pya')
    source=access._plain('decoder','gds:8:0',rect(1.3,2.02,1.6,3.18))
    target=access._plain('driver','gds:10:0',rect(8.8,2.35,9.2,2.85))
    endpoints=dict(decoder_pin=dict(id='AND_SEL.X',terminal='X',layer=[8,0],polygons_um=[source['outer_um']]),
        decoder_island=source,driver_island=target,driver_face=deepcopy(target),driver_anchor_um=[9.,2.6],
        native_net_ids=['decoder','driver'],native_support=[{'independent':'test source'},{'independent':'test target'}])
    return [source,target],endpoints,rules(),[0.,0.,11.,5.]


def plan(subject,case='positive'):
    shapes,endpoints,rule,bounds=geometry()
    result=subject.plan_decoder_select_link(shapes,endpoints,rule=rule,bounds=bounds,case=case)
    assert result['status']=='proposed',result
    return result,shapes,endpoints,rule,bounds


def circuit(subject):
    phase='* Generated synthetic phase fixture; no native evidence\n.subckt pc_ch_00 RF_IN RF_OUT SEL SEL_N GND SUBSTRATE\n.ends\n'
    driver='.subckt METACLAW_DRIVER_CH00 SEL SEL_N VDD VSS OUT_SEL OUT_SEL_N\n.ends\n'
    return subject.decoder_wrapper(subject.wrapper(phase,driver).encode('ascii'),control_decoder.circuit_text().encode('ascii'))


def test_circuit_keeps_every_original_byte_and_only_declares_one_edge(subject):
    original=circuit(subject);linked=subject.decoder_select_wrapper(original)
    assert linked.startswith(original)
    header,instance,end=linked.decode().split('.subckt '+subject.DECODER_SELECT_TOP+' ')[1].splitlines()
    assert header.split()==subject.DECODER_SELECT_PORTS and len(header.split())==12
    pins=instance.split()[1:-1]
    assert pins==[{'CTRL_SEL':'DECODED_SEL','CTRL_SEL_N':'DECODED_SEL_N'}.get(p,p) for p in subject.DECODER_PORTS]
    assert all(p in pins for p in ('DECODED_SEL_N','VDD_DRIVER','VSS_DRIVER','VDD_DECODER','VSS_DECODER','GND','SUBSTRATE'))
    assert end=='.ends '+subject.DECODER_SELECT_TOP
    with pytest.raises(ValueError):subject.decoder_select_wrapper(linked)


@pytest.mark.parametrize('case',['positive','missing_via1'])
def test_real_planner_has_one_fixed_route_and_exact_via_cause(subject,case):
    import pya
    positive,shapes,endpoints,rule,bounds=plan(subject)
    actual=subject.plan_decoder_select_link(shapes,endpoints,rule=rule,bounds=bounds,case=case)
    assert actual['positive_polygons']==positive['positive_polygons']
    assert actual['installed']==[s for s in positive['installed'] if case=='positive' or s['id']!='decoder_sel_via1']
    cut=next(s for s in positive['installed'] if s['id']=='decoder_sel_via1')
    assert actual['omitted']==([] if case=='positive' else [cut])
    for lid in ('gds:8:0','gds:10:0'):
        material=pya.Region()
        for s in shapes+positive['installed']:
            if s['layer_id']==lid:material+=access._region(s,.001)
        assert (access._region(cut,.001).sized(50)-material).is_empty()
    assert not any(actual[k] for k in ('physical_qualified','rf_qualified','controller_connected','external_supply_connected'))


@pytest.mark.parametrize('lid',['gds:10:0','gds:10:22','gds:19:0','gds:29:0'])
def test_all_foreign_upper_drawing_filler_and_cut_material_blocks_path(subject,lid):
    positive,shapes,endpoints,rule,bounds=plan(subject)
    shapes.append(access._plain('complete_wall',lid,rect(4.,0.,5.,5.)))
    blocked=subject.plan_decoder_select_link(shapes,endpoints,rule=rule,bounds=bounds)
    assert blocked['status']=='blocked' and blocked['installed']==[]


@pytest.mark.parametrize('case',[None,False,0,1,'missing_via2'])
def test_unknown_controls_are_not_truthy_aliases(subject,case):
    shapes,endpoints,rule,bounds=geometry()
    with pytest.raises(ValueError):subject.plan_decoder_select_link(shapes,endpoints,rule=rule,bounds=bounds,case=case)


def test_cancellation_is_checked_during_finite_search(subject):
    shapes,endpoints,rule,bounds=geometry()
    with pytest.raises(InterruptedError):
        subject.plan_decoder_select_link(shapes,endpoints,rule=rule,bounds=bounds,cancelled=lambda:True)


def native_row(shape,net,symbol):
    return dict(net_id=net,native_layer_symbol=symbol,polygons=[access._poly(shape,.001)])


def paired_geometry():
    shapes,endpoint,rule,bounds=geometry();endpoint['signal']='SEL'
    second=deepcopy(endpoint);second['signal']='SEL_N';second['native_net_ids']=['decoder_n','driver_n']
    second['decoder_pin']['id']='AND_SEL_N.X'
    for ring in second['decoder_pin']['polygons_um']:
        for point in ring:point[1]+=8.
    # These are independently copied objects: the source, target and displayed
    # finite target face all receive the same explicit translation once.
    for key in ('decoder_island','driver_island','driver_face'):
        second[key]=deepcopy(endpoint[key]);second[key]['id']+='_n'
        for point in second[key]['outer_um']:point[1]+=8.
    second['driver_anchor_um'][1]+=8.
    shapes.extend([second['decoder_island'],second['driver_island']])
    return shapes,[endpoint,second],rule,[0.,0.,11.,15.]


@pytest.mark.parametrize('case',['positive','missing_sel_via1','missing_sel_n_via1'])
def test_two_routes_have_one_fixed_positive_geometry_and_independent_cuts(subject,case):
    shapes,endpoints,rule,bounds=paired_geometry();before=deepcopy((shapes,endpoints))
    positive=subject.plan_decoder_select_pair(shapes,endpoints,rule=rule,bounds=bounds)
    assert positive['status']=='proposed',positive
    current=subject.plan_decoder_select_pair(shapes,endpoints,rule=rule,bounds=bounds,case=case)
    assert current['status']=='proposed' and current['parts']==positive['parts']
    assert current['positive_polygons']==positive['positive_polygons']
    removed=None if case=='positive' else 'decoder_'+('sel_n' if case=='missing_sel_n_via1' else 'sel')+'_via1'
    assert current['installed']==[s for s in positive['installed'] if s['id']!=removed]
    assert current['omitted']==[s for s in positive['installed'] if s['id']==removed]
    assert len(current['omitted'])==(0 if case=='positive' else 1)
    assert (shapes,endpoints)==before


def test_second_route_screens_first_positive_material_even_when_first_cut_is_omitted(subject,monkeypatch):
    shapes,endpoints,rule,bounds=paired_geometry();original=subject.plan_decoder_select_link;seen=[]
    def observe(active,endpoint,**kwargs):
        seen.append((endpoint['signal'],deepcopy(active)))
        return original(active,endpoint,**kwargs)
    monkeypatch.setattr(subject,'plan_decoder_select_link',observe)
    result=subject.plan_decoder_select_pair(shapes,endpoints,rule=rule,bounds=bounds,case='missing_sel_via1')
    assert result['status']=='proposed'
    assert [r[0] for r in seen]==['SEL','SEL_N']
    assert seen[1][1]==shapes+result['parts'][0]['plan']['positive_polygons']
    assert any(s['id']=='decoder_sel_via1' for s in seen[1][1])


def observation(subject,case):
    shapes,endpoints,rule,bounds=paired_geometry()
    route=subject.plan_decoder_select_pair(shapes,endpoints,rule=rule,bounds=bounds,case=case)
    assert route['status']=='proposed',route
    names=('decoder','driver','decoder_n','driver_n')
    originals=[native_row(s,n,'metal1_con' if i%2==0 else 'metal2_con') for i,(s,n) in enumerate(zip(shapes,names))]
    for i,net in enumerate(('drain','source','body')):
        s=access._plain(net,'gds:8:0',rect(1.+i*2,18.,1.5+i*2,18.5))
        originals.append(native_row(s,net,'metal1_con'))
    old=[];new=[];mapping={n:'new_'+n for n in (*names,'drain','source','body')}
    if case!='missing_sel_via1':mapping['driver']=mapping['decoder']
    if case!='missing_sel_n_via1':mapping['driver_n']=mapping['decoder_n']
    for i in range(70):
        gate=names[i%4]
        device=dict(id='old_'+str(i),family='sg13_lv_nmos',parameters=[dict(name='W',value=1.,unit='um')],
            terminals=[dict(role=r,net_id=n) for r,n in [('D','drain'),('G',gate),('S','source'),('B','body')]])
        old.append(device);current=deepcopy(device);current['id']='new_'+str(i)
        for t in current['terminals']:t['net_id']=mapping[t['net_id']]
        new.append(current)
    regions=[dict(deepcopy(r),net_id=mapping[r['net_id']]) for r in originals]
    for shape in route['installed']:
        if shape['layer_id']=='gds:19:0':continue
        is_lower=shape['layer_id']=='gds:8:0'
        suffix='_n' if shape['id'].startswith('decoder_sel_n_') else ''
        regions.append(native_row(shape,mapping[('decoder' if is_lower else 'driver')+suffix],'metal1_con' if is_lower else 'metal2_con'))
    request={'request_id':'original70'}
    record=dict(schema=subject.DECODER_SELECT_SCHEMA,version=subject.DECODER_SELECT_VERSION,
        case=case,plan=route,rules=rule,endpoints=endpoints,baseline_request_binding=request,
        ports=list(subject.DECODER_SELECT_PORTS),expected_device_count=70,**subject._decoder_select_claims())
    original=dict(request_binding=request,saved_inventory=dict(dbu_um=.001,devices=old),native_regions=originals)
    return record,original,dict(dbu_um=.001,devices=new),regions


@pytest.mark.parametrize('case',['positive','missing_sel_via1','missing_sel_n_via1'])
def test_saved_partition_requires_exact_seventy_and_declared_union_only(subject,case):
    args=observation(subject,case);before=deepcopy(args)
    report=subject.assess_decoder_select_pair(*args)
    assert report['expected_topology_observed'] and report['device_count']==70
    assert report['endpoint_relations']=={signal:('DISTINCT_SAVED_NATIVE_NETS' if case=='missing_'+signal.lower()+'_via1' else 'SAME_SAVED_NATIVE_NET') for signal in ('SEL','SEL_N')}
    assert args==before and report['body_domain_qualified'] is False


@pytest.mark.parametrize('case',['positive','missing_sel_via1','missing_sel_n_via1'])
@pytest.mark.parametrize('change',['count','body_merge','body_split','parameter','role','hole','extra_union','unexpected_relation','unavailable','unknown_layer'])
def test_native_count_alone_never_hides_route_primitive_or_body_damage(subject,case,change):
    args=list(observation(subject,case));assert subject.assess_decoder_select_pair(*args)['expected_topology_observed']
    record,original,saved,regions=args
    if change=='count':saved['devices'].pop()
    if change=='body_merge':saved['devices'][0]['terminals'][-1]['net_id']='new_decoder'
    if change=='body_split':saved['devices'][0]['terminals'][-1]['net_id']='isolated_body'
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='role':saved['devices'][0]['terminals'][0]['role']='UNKNOWN'
    if change=='hole':regions[4]['polygons'][0]['holes_dbu']=[[[1100,18100],[1200,18100],[1200,18200],[1100,18200]]]
    if change=='extra_union':regions[4]['net_id']='new_decoder'
    if change=='unexpected_relation':regions[1]['net_id']='new_decoder' if case=='missing_sel_via1' else 'new_driver'
    if change=='unknown_layer':regions[0]['native_layer_symbol']='unreviewed'
    if change=='unknown_layer':
        with pytest.raises(ValueError):subject.assess_decoder_select_pair(*args)
    else:
        report=subject.assess_decoder_select_pair(*args,unavailable=['actual query absent'] if change=='unavailable' else [])
        assert report['expected_topology_observed'] is False and report['diagnostics']


def rendered(subject,tmp_path,monkeypatch):
    pya=pytest.importorskip('pya');source=tmp_path/'source';source.mkdir()
    (source/'intended-parent.cir').write_bytes(circuit(subject));(source/'project.json').write_bytes(b'{"fixture":true}')
    witness=subject._InspectionInputs();witness.tree(source)
    contexts=[]
    class Context:
        def __init__(self,*args,outputs=(),cancelled=None):
            self.source=source;self.inputs=witness;self.publications={};self.closed=False;self.cancelled=cancelled
            self.ctx=SimpleNamespace(check=lambda:witness.current());contexts.append(self)
        check=subject._DecoderSelectContext.check
    monkeypatch.setattr(subject,'_DecoderSelectContext',Context)
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(subject.DECODER_SELECT_TOP)
    child=kl.create_cell('all_original_masks');child.shapes(kl.layer(8,0)).insert(pya.Box(0,0,1000,1000))
    child.shapes(kl.layer(31,0)).insert(pya.Box(-100,-100,1100,1100))
    child.shapes(kl.layer(8,25)).insert(pya.Text('old_pin',pya.Trans(500,500)))
    top.insert(pya.CellInstArray(child.cell_index(),pya.Trans()))
    def render(ctx,identity,case):
        return dict(artifact_id=identity,case=case,plan={'status':'proposed'}),kl,top,subject.decoder_select_wrapper(witness.files[source/'intended-parent.cir'])
    monkeypatch.setattr(subject,'_decoder_select_render',render)
    return source,witness,contexts


@pytest.mark.parametrize('change',[None,'circuit','gds','unknown','ignored','directory'])
def test_source_first_capture_never_adopts_changed_outputs(subject,tmp_path,monkeypatch,change):
    source,witness,contexts=rendered(subject,tmp_path,monkeypatch)
    first=tmp_path/'baseline';subject.assemble_decoder_select_pair(source,source,source,source,first,artifact_id='good')
    assert contexts[-1].closed and (first/'parent.gds').is_file()
    if change is None:return
    out=tmp_path/'new';original=witness.add;injected=[]
    def add(path):
        path=Path(path)
        if path.parent==out and not injected:
            injected.append(True)
            if change=='circuit':(out/'intended-parent.cir').write_bytes(b'changed')
            if change=='gds':
                import pya
                layout=pya.Layout();layout.read(str(path));layout.top_cell().shapes(layout.layer(8,0)).insert(pya.Box(2000,0,3000,1000));layout.write(str(path))
            if change in ('unknown','ignored'):(out/('extra.pyc' if change=='ignored' else 'extra.txt')).write_bytes(b'x')
            if change=='directory':(out/'__pycache__').mkdir()
        return original(path)
    monkeypatch.setattr(witness,'add',add)
    with pytest.raises(ValueError):subject.assemble_decoder_select_pair(source,source,source,source,out,artifact_id='new')
    assert injected and contexts[-1].closed


@pytest.mark.parametrize('change',['original','published','ignored'])
def test_final_currentness_protects_ancestry_and_closed_output_roster(subject,tmp_path,monkeypatch,change):
    source,witness,contexts=rendered(subject,tmp_path,monkeypatch)
    baseline=tmp_path/'baseline';subject.assemble_decoder_select_pair(source,source,source,source,baseline,artifact_id='baseline')
    out=tmp_path/'candidate';real_current=witness.current;injected=[]
    def current():
        if contexts[-1].publications and out in contexts[-1].publications and not injected:
            injected.append(True)
            if change=='original':(source/'project.json').write_bytes(b'changed')
            if change=='published':(out/'intended-parent.cir').write_bytes(b'changed')
            if change=='ignored':(out/'extra.pyc').write_bytes(b'x')
        real_current()
    monkeypatch.setattr(witness,'current',current)
    with pytest.raises(ValueError):subject.assemble_decoder_select_pair(source,source,source,source,out,artifact_id='candidate')
    assert injected and contexts[-1].closed


def test_missing_actual_parent_fails_before_any_publication(subject,tmp_path):
    out=tmp_path/'new'
    with pytest.raises((ValueError,FileNotFoundError)):
        subject.assemble_decoder_select_pair(tmp_path/'absent',tmp_path/'native',tmp_path/'readback',tmp_path/'rules',out,artifact_id='no_parent')
    assert not out.exists()


def exact_geometry_context(subject,tmp_path,monkeypatch):
    pya=pytest.importorskip('pya');source=tmp_path/'parent70';source.mkdir()
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(subject.DECODER_TOP)
    src=access._plain('dec','gds:8:0',rect(2.3,3.02,2.6,4.18))
    dst=access._plain('drv','gds:10:0',rect(8.8,3.35,9.2,3.85))
    src_n=access._plain('dec_n','gds:8:0',rect(2.3,11.02,2.6,12.18))
    dst_n=access._plain('drv_n','gds:10:0',rect(8.8,11.35,9.2,11.85))
    for shape in (src,dst,src_n,dst_n):
        lid=int(shape['layer_id'].split(':')[1])
        for poly in access._region(shape,.001).each():top.shapes(kl.layer(lid,0)).insert(poly)
    top.shapes(kl.layer(31,0)).insert(pya.Box(0,0,12000,16000))
    top.shapes(kl.layer(8,25)).insert(pya.Text('unchanged',pya.Trans()))
    kl.write(str(source/'parent.gds'));(source/'project.json').write_bytes(b'{"fixture":"canonical bounds"}')
    w=subject._InspectionInputs();w.tree(source)
    inner=SimpleNamespace(decoder_record={'terminals':[dict(id='AND_SEL.X',terminal='X',layer=[8,0],
        polygons_um=[rect(1.3,2.02,1.6,3.18)]),dict(id='AND_SEL_N.X',terminal='X',layer=[8,0],
        polygons_um=[rect(1.3,10.02,1.6,11.18)])]},input_record={'rules':rules(),'bounds_um':[0.,0.,1.,1.],
        'plan':{'landings':[dict(key='sel_a',pin_ids=['control_driver_ch_00.SEL.A'],
            proposal=dict(metal2=deepcopy(dst['outer_um']),center_um=[9.,3.6])),dict(key='sel_n_a',pin_ids=['control_driver_ch_00.SEL_N.A'],
            proposal=dict(metal2=deepcopy(dst_n['outer_um']),center_um=[9.,11.6]))]}})
    original=dict(native_regions=[native_row(src,'observed_dec','metal1_con'),native_row(dst,'observed_drv','metal2_con'),
        native_row(src_n,'observed_dec_n','metal1_con'),native_row(dst_n,'observed_drv_n','metal2_con')],
        saved_inventory={'devices':[]},assessment={'unrouted_decoder_driver_relations':[dict(signal='SEL',
            decoder_source_terminal='AND_SEL.X',driver_access='sel_a',finite_route_present=False,
            relation='DISTINCT_SAVED_NATIVE_NETS',decoder_native_net='observed_dec',driver_native_net='observed_drv'),dict(signal='SEL_N',
            decoder_source_terminal='AND_SEL_N.X',driver_access='sel_n_a',finite_route_present=False,
            relation='DISTINCT_SAVED_NATIVE_NETS',decoder_native_net='observed_dec_n',driver_native_net='observed_drv_n')]})
    ancestor=dict(occurrences=[dict(component_id='pc_ch_00',translation_um=[-1.,-2.])],
        private_placement={'phase_reservation_local_um':[1.,2.,13.,18.]})
    inner.base=SimpleNamespace(batch=SimpleNamespace(admission=[ancestor]))
    from metaclaw_core import rfdesign
    physical=dict(shapes=[dict(id='phase',kind='device_placeholder_footprint',component_id='pc_ch_00',bbox_m=[0.,0.,0.,12e-6,16e-6,1e-6]),
        dict(id='pa',kind='device_placeholder_footprint',component_id='pa_ch_00',bbox_m=[0.,20e-6,0.,12e-6,25e-6,1e-6])],
        derived={'die_outline_m':[-1e-6,-1e-6,30e-6,30e-6]})
    monkeypatch.setattr(rfdesign,'validate_project',lambda project:None)
    monkeypatch.setattr(rfdesign,'generate_physical',lambda project:deepcopy(physical))
    return SimpleNamespace(source=source,inputs=w,ctx=inner,physical_fixture=physical,original=original,record={'occurrences':[
        dict(component_id='current_parent',translation_dbu=[0,0]),
        dict(component_id='control_decoder_ch_00',translation_dbu=[1000,1000])],'placement':{'reservation_bounds_um':[0.,0.,12.,16.]}})


@pytest.mark.parametrize('change',[None,'terminal','layer','landing_pin','unrouted','body','hole','translated'])
def test_real_geometry_adapter_uses_actual_translated_pin_and_full_native_face(subject,tmp_path,monkeypatch,change):
    ctx=exact_geometry_context(subject,tmp_path,monkeypatch)
    layout,top,shapes,endpoints,rule,bounds=subject._decoder_select_geometry(ctx)
    assert endpoints[0]['decoder_pin']['polygons_um']==[rect(2.3,3.02,2.6,4.18)]
    assert endpoints[0]['native_net_ids']==['observed_dec','observed_drv']
    assert endpoints[1]['decoder_pin']['polygons_um']==[rect(2.3,11.02,2.6,12.18)]
    assert bounds==[0.,0.,12.,16.] and any(s['layer_id']=='gds:31:0' for s in shapes)
    if change is None:return
    if change=='terminal':ctx.ctx.decoder_record['terminals'][0]['terminal']='A'
    if change=='layer':ctx.ctx.decoder_record['terminals'][0]['layer']=[10,0]
    if change=='landing_pin':ctx.ctx.input_record['plan']['landings'][0]['pin_ids']=['control_driver_ch_00.SEL_N.A']
    if change=='unrouted':ctx.original['assessment']['unrouted_decoder_driver_relations'][0]['finite_route_present']=True
    if change=='body':ctx.original['saved_inventory']['devices']=[dict(terminals=[dict(role='B',net_id='observed_dec')])]
    if change=='hole':ctx.original['native_regions'][0]['polygons'][0]['holes_dbu']=[[[2350,3100],[2400,3100],[2400,3200],[2350,3200]]]
    if change=='translated':ctx.record['occurrences'][0]['translation_dbu']=[1,0]
    with pytest.raises(ValueError):subject._decoder_select_geometry(ctx)


@pytest.mark.parametrize('change',['ancestor','placement','canonical','die','foreign','duplicate'])
def test_parent_route_bounds_are_canonical_exclusive_and_not_old_child_bounds(subject,tmp_path,monkeypatch,change):
    ctx=exact_geometry_context(subject,tmp_path,monkeypatch)
    assert subject._decoder_select_route_bounds(ctx)==[0.,0.,12.,16.]
    assert ctx.ctx.input_record['bounds_um']==[0.,0.,1.,1.]  # deliberately irrelevant
    if change=='ancestor':ctx.ctx.base.batch.admission[0]['private_placement']['phase_reservation_local_um'][2]+=.001
    if change=='placement':ctx.record['placement']['reservation_bounds_um'][2]+=.001
    if change=='canonical':ctx.physical_fixture['shapes'][0]['bbox_m'][3]+=.001e-6
    if change=='die':ctx.physical_fixture['derived']['die_outline_m'][2]=10e-6
    if change=='foreign':ctx.physical_fixture['shapes'][1]['bbox_m'][1]=10e-6
    if change=='duplicate':ctx.physical_fixture['shapes'].append(deepcopy(ctx.physical_fixture['shapes'][0]))
    with pytest.raises(ValueError):subject._decoder_select_route_bounds(ctx)


@pytest.mark.parametrize('change',[None,'saved_report','count','failed','saved_rules','cancelled'])
def test_fresh_path_admission_recollects_actual_seventy_and_rules(subject,tmp_path,monkeypatch,change):
    root=tmp_path/'inputs';root.mkdir();source=root/'source';native=root/'native';readback=root/'readback';rules_root=root/'rules'
    for p in (source,native,readback,rules_root):p.mkdir()
    rule_path=rules_root/'process-rule-result.yaml'
    record=dict(artifact_id='original70',source_binding={'design_revision_id':8})
    report=dict(assessment=dict(expected_unrouted_baseline_observed=True,device_count=70,diagnostics=[]))
    selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    (readback/'native-observation.json').write_text(subject.json.dumps(report),encoding='utf-8')
    yaml_io.write_yaml(readback/'summary.yaml',dict(report['assessment'],selected_process_result=selected))
    yaml_io.write_yaml(rule_path,selected)
    calls=[];contexts=[]
    def source_verify(path,**kwargs):
        assert path==source
        w=subject._InspectionInputs()
        # Isolate fixture native admission only; the real byte witness, saved
        # readback comparison and final currentness remain exercised.
        w.native=lambda p:w.tree(p);w.rules=lambda p:w.tree(p.parent)
        inner=SimpleNamespace(inputs=w,profile={'fixture':'native profile'},check=w.current)
        contexts.append(inner);calls.append('source');return deepcopy(record),inner
    monkeypatch.setattr(subject,'_verify_decoder_parent',source_verify)
    monkeypatch.setattr(subject,'inspect_decoder_parent',lambda *a,**k:(calls.append('saved native') or deepcopy(report)))
    def selected_rules(path,**kwargs):
        assert path==rule_path and kwargs['top_cell']==subject.DECODER_TOP
        assert kwargs['source_layout']==source/'parent.gds'
        calls.append('selected rules');return deepcopy(selected)
    monkeypatch.setattr(subject,'_collect_rule_result',selected_rules)
    owner=subject._DecoderSelectContext(source,native,readback,rule_path)
    assert calls==['source','saved native','selected rules'];owner.check();owner.closed=True
    with pytest.raises(ValueError):owner.check()
    if change is None:return
    if change=='saved_report':(readback/'native-observation.json').write_text(subject.json.dumps(dict(report,forged=True)),encoding='utf-8')
    if change=='count':report['assessment']['device_count']=69
    if change=='failed':report['assessment']['expected_unrouted_baseline_observed']=False
    if change=='saved_rules':yaml_io.write_yaml(readback/'summary.yaml',dict(report['assessment'],selected_process_result={'forged':True}),overwrite=True)
    with pytest.raises((ValueError,InterruptedError)):
        subject._DecoderSelectContext(source,native,readback,rule_path,cancelled=lambda:change=='cancelled')
