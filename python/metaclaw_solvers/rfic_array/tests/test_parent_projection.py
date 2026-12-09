"""Independent frame/mask fixtures for the existing parent display producer."""
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import process_geometry
from metaclaw_solvers.rfic_array import parent_projection as subject


def fixture():
    project=rfdesign.create_project()
    device='pc_ch_00.example'
    source=dict(id='p1',layer_id='gds:8:0',outer_um=[[0.,0.],[10.,0.],[10.,10.],[0.,10.]],
        holes_um=[[[3.,3.],[3.,4.],[4.,4.],[4.,3.]]],cell_path='PHASE/example',instance_id=device)
    scene=dict(layers=[dict(id='gds:8:0',gds_layer=8,datatype=0,name='Metal1',color='#778899')],
        flattened_shapes=[source],source={'top_cell':'PHASE'})
    phase=dict(scene=scene,manifest=dict(devices=[dict(id=device,model='rhigh',cell_name='example',parameters={'w':'2u','l':'3u'})],
        terminals=[dict(id=device+'.PLUS0',device_id=device,terminal='PLUS0',layer='Metal1',
            polygon_um=[[1.,1.],[2.,1.],[2.,2.],[1.,2.]],position_m=[1.5e-6,1.5e-6],
            circuit_binding={'device':'example','pin':'pin1','net':'SEL_N'},evidence='finite source pin',external_routing='unresolved')]))
    driver_scene=deepcopy(scene);driver_scene['source']['top_cell']='DRIVER'
    driver_scene['flattened_shapes'][0].update(id='driver-shape',cell_path='DRIVER/SEL',instance_id='control_driver_ch_00.SEL',holes_um=[])
    driver=dict(terminals=[dict(id='control_driver_ch_00.SEL.X',instance_id='control_driver_ch_00.SEL',terminal='X',
        intended_net='OUT_SEL',source='source LEF',external_routing='unresolved',polygons=[dict(layer='Metal1',
        outer_um=[[2.,2.],[4.,2.],[4.,4.],[2.,4.]],holes_um=[])])])
    base=dict(schema=subject.parent.SCHEMA,generator_version=subject.parent.VERSION,artifact_id='synthetic_parent',
        source_binding={'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture']},
        top_cell='METACLAW_PHASE_DRIVER_CH00',dbu_um=.001,
        occurrences=[dict(component_id='pc_ch_00',translation_dbu=[100000,200000],source_ports=[{'source_id':'RF_IN','qualification':'blocked'}]),
            dict(component_id='control_driver_ch_00',translation_dbu=[80000,190000],source_ports=[])],
        private_placement={'phase_reservation_local_um':[-30.,-20.,50.,50.]})
    return base,phase,driver_scene,driver,project


def test_full_masks_holes_device_ids_and_pins_keep_one_block_frame():
    args=fixture();before=deepcopy(args)
    result=subject._project(args[0],*args)
    projection=result['projection'];phase,driver=projection['instances']
    assert phase['translation_m']==[0.,0.,0.]
    assert driver['translation_m']==pytest.approx([-20e-6,-10e-6,0.])
    assert driver['terminals'][0]['position_m']==pytest.approx([-17e-6,-7e-6])
    for actual,expected in zip(driver['terminals'][0]['polygon_um'],[[-18.,-8.],[-16.,-8.],[-16.,-6.],[-18.,-6.]],strict=True):
        assert actual==pytest.approx(expected,rel=0,abs=1e-12)
    mask=projection['masters']['pc_ch_00']['mask_polygons_2d'][0]
    assert mask['holes_m']==[[[3e-6,3e-6],[3e-6,4e-6],[4e-6,4e-6],[4e-6,3e-6]]]
    assert mask['source_instance_id']=='pc_ch_00.example' and mask['source_shape_id']=='p1'
    assert projection['masters']['pc_ch_00']['source_devices'][0]['id']=='pc_ch_00.example'
    assert all(m['polygons']==[] for m in projection['masters'].values())
    assert all(l['z_min_m'] is None and l['thickness_m'] is None and l['material'] is None for l in projection['source_layers'])
    assert all(i['body_id'] is None and i['replaces_shape_id'] is None for i in projection['instances'])
    assert result['binding']['component_ids']==['ch_00'] and result['binding']['status']=='block_local_candidate_geometry_only'
    assert args==before


def test_parent_added_mask_is_not_attributed_to_unchanged_child():
    base,phase,scene,driver,project=fixture()
    record=dict(base,schema=subject.outputs.SCHEMA,version=subject.outputs.VERSION,artifact_id='synthetic_access')
    additions=[dict(id='new_via',layer_id='gds:19:0',outer_um=[[95.,195.],[95.2,195.],[95.2,195.2],[95.,195.2]],holes_um=[])]
    result=subject._project(record,base,phase,scene,driver,project,additions=additions)
    projection=result['projection'];route=projection['instances'][2]
    assert route['component_id']=='ch_00.interconnect' and route['translation_m']==pytest.approx([-100e-6,-200e-6,0.])
    assert route['terminals']==[] and route['source_ports']==[]
    mask=projection['masters']['ch_00.interconnect']['mask_polygons_2d'][0]
    assert mask['source_instance_id']=='ch_00.interconnect'
    assert [mask['outer_m'][0][i]+route['translation_m'][i] for i in range(2)]==pytest.approx([-5e-6,-5e-6])
    assert projection['masters']['pc_ch_00']['mask_polygons_2d'][0]['source_shape_id']=='p1'


@pytest.mark.parametrize('mutation',['outside_mask','outside_pin','wrong_frame','duplicate_member','missing_added_masks'])
def test_unfitted_or_misbound_compound_source_is_rejected(mutation):
    base,phase,scene,driver,project=fixture()
    record=base
    if mutation=='outside_mask':phase['scene']['flattened_shapes'][0]['outer_um'][0]=[100.,100.]
    if mutation=='outside_pin':phase['manifest']['terminals'][0]['position_m']=[100e-6,100e-6]
    if mutation=='wrong_frame':base['dbu_um']=.005
    if mutation=='duplicate_member':base['occurrences'][1]['component_id']='pc_ch_00'
    if mutation=='missing_added_masks':record=dict(base,schema=subject.outputs.SCHEMA,version=subject.outputs.VERSION)
    with pytest.raises(ValueError):subject._project(record,base,phase,scene,driver,project)


def test_private_display_binding_stales_after_source_edit_without_die_adoption():
    args=fixture();project=args[-1];result=subject._project(args[0],*args)
    applied=rfdesign.apply_transaction(project,dict(expected_revision_id='rev_0001',idempotency_key='inspect-parent',
        operations=[dict(op='bind_process_geometry',binding=result['binding'])]))
    assert applied['status']=='applied'
    changed=rfdesign.apply_transaction(applied['project'],dict(expected_revision_id='rev_0002',idempotency_key='edit-phase',
        operations=[dict(op='set_parameter',scope='instance',entity_id='pc_ch_00',parameter='footprint_width',value={'value':310e-6,'unit':'m'})]))
    assert changed['status']=='applied'
    assert not process_geometry.current(changed['project'],result['binding'])
    assert result['binding']['compound']['parent_transform'] is None


@pytest.mark.parametrize('stage',[21,22])
def test_selector_display_retains_every_prior_wire_and_its_real_owned_cell(monkeypatch,stage):
    from types import SimpleNamespace
    from metaclaw_solvers.rfic_array import driver_selector_route as selector
    base,phase,scene,driver,project=fixture()
    def wire(name):return dict(id=name,layer_id='gds:10:0',outer_um=[[95.,195.],[110.,195.],[110.,195.2],[95.,195.2]],holes_um=[])
    access=dict(schema=subject.outputs.SCHEMA,version=subject.outputs.VERSION,top_cell=base['top_cell'],omit_via1=None,installed=[wire('escape')])
    negative=dict(schema=selector.SCHEMA,version=selector.VERSION,top_cell=base['top_cell'],wire_gap=False,
        source_root='/source20',artifact_id='synthetic_sel_n',plan={'installed':[wire('sel_n')]})
    current=negative if stage==21 else dict(schema=selector.SEL_SCHEMA,version=selector.SEL_VERSION,top_cell=base['top_cell'],control=None,
        source_root='/source21',artifact_id='synthetic_sel',plan={'installed':[wire('sel')]})
    records={'output-access.yaml':access,'selector-route.yaml':negative};checks=[]
    context=SimpleNamespace(batch=SimpleNamespace(admission=(base,None),paths=('/parent19',),
        inputs=SimpleNamespace(read=lambda p:deepcopy(records[p.name]))),check=lambda:checks.append('current'))
    monkeypatch.setattr(subject,'_source_projection',lambda record,source,root,**kwargs:subject._project(record,source,phase,scene,driver,project,**kwargs))
    result=subject._routed_projection(current,context)
    masks=result['projection']['masters']['ch_00.interconnect']['mask_polygons_2d']
    assert [s['source_shape_id'] for s in masks]==['escape','sel_n']+(['sel'] if stage==22 else [])
    assert [s['source_cell_path'] for s in masks]==[base['top_cell']+'/'+c for c in
        [subject.outputs.CELL,selector.CELL]+([selector.SEL_CELL] if stage==22 else [])]
    assert len(checks)==2 and result['binding']['artifact_id']==current['artifact_id']
    access['omit_via1']=0
    with pytest.raises(ValueError,match='Negative controls'):subject._routed_projection(current,context)


@pytest.mark.parametrize('name',['inspect_pair','inspect_sel_cases'])
@pytest.mark.parametrize('flag',[None,0,1,'true'])
def test_projection_request_must_be_boolean_before_any_native_admission(name,flag):
    from metaclaw_solvers.rfic_array import driver_selector_route
    with pytest.raises(ValueError,match='projection boolean'):
        getattr(driver_selector_route,name)([],pdk_source=None,destination=None,selected_rule_result=None,include_projection=flag)


def common_return_fixture(tmp_path,monkeypatch,mutate=None):
    """Synthetic source bytes with the real operation-local file witness."""
    from types import SimpleNamespace
    import json
    from metaclaw_solvers.rfic_array import driver_selector_route as selector,driver_common_return as common
    base,phase,scene,driver,project=fixture()
    phase['manifest']['terminals'][0]['circuit_binding']['net']='SUBSTRATE'
    driver['terminals'][0]['intended_net']='VSS'
    roots=[tmp_path/str(i) for i in (20,21,22,23)]
    for root in roots:root.mkdir()
    def wire(name):return dict(id=name,layer_id='gds:8:0',outer_um=[[95.,195.],[110.,195.],[110.,195.2],[95.,195.2]],holes_um=[])
    records=[dict(schema=subject.outputs.SCHEMA,version=subject.outputs.VERSION,top_cell=base['top_cell'],omit_via1=None,installed=[wire('escape')]),
        dict(schema=selector.SCHEMA,version=selector.VERSION,top_cell=base['top_cell'],wire_gap=False,source_root=str(roots[0]),plan={'installed':[wire('sel_n')]}),
        dict(schema=selector.SEL_SCHEMA,version=selector.SEL_VERSION,top_cell=base['top_cell'],control=None,source_root=str(roots[1]),plan={'installed':[wire('sel')]}),
        dict(schema=common.SCHEMA,version=common.VERSION,top_cell=base['top_cell'],wire_gap=False,source_root=str(roots[2]),
             artifact_id='synthetic_common_return',status='generated_common_return',port_mapping=deepcopy(common.PORT_MAPPING),
             intended_circuit_changed=True,source_circuit_retained='source-intended-parent.cir',plan={'installed':[wire('return')]})]
    original=(f'* Intended future signal routes only; this parent has NO added interconnect.\n'
        f'.subckt {common.parent.TOP} RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER GND SUBSTRATE\n'
        f'XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER SEL SEL_N {common.parent.driver.TOP}\n'
        'XPHASE RF_IN RF_OUT SEL SEL_N GND SUBSTRATE pc_ch_00\n.ends\n').encode()
    (roots[2]/'intended-parent.cir').write_bytes(original)
    (roots[3]/'source-intended-parent.cir').write_bytes(original)
    (roots[3]/'intended-parent.cir').write_bytes(common.common_return_circuit(original))
    if mutate:mutate(records,roots)
    for root,record,name in zip(roots,records,('output-access.yaml','selector-route.yaml','selector-access.yaml','common-return.yaml'),strict=True):
        (root/name).write_text(json.dumps(record),encoding='utf-8')
    inputs=subject.parent._InspectionInputs()
    for root in roots:inputs.tree(root)
    context=SimpleNamespace(batch=SimpleNamespace(inputs=inputs,admission=(base,None),paths=(tmp_path,)),check=inputs.current)
    monkeypatch.setattr(subject,'_source_projection',lambda record,source,root,**kwargs:subject._project(record,source,phase,scene,driver,project,**kwargs))
    return records[-1],context,roots


def test_common_return_projection_preserves_all_masks_and_original_child_pin_intent(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import driver_common_return as common,driver_selector_route as selector
    record,context,roots=common_return_fixture(tmp_path,monkeypatch)
    before=dict(context.batch.inputs.files)
    result=subject._routed_projection(record,context,source_root=roots[-1]);p=result['projection']
    masks=p['masters']['ch_00.interconnect']['mask_polygons_2d']
    assert [s['id'] for s in masks]==['escape','sel_n','sel','return']
    assert [s['source_cell_path'] for s in masks]==[record['top_cell']+'/'+c for c in (subject.outputs.CELL,selector.CELL,selector.SEL_CELL,common.CELL)]
    assert [i['terminals'][0]['circuit_binding']['net'] for i in p['instances'][:2]]==['SUBSTRATE','VSS']
    assert p['compound']['circuit_change']==process_geometry.COMMON_RETURN_INTENT
    assert result['binding']['compound']==p['compound'] and p['physical_qualified'] is False
    assert context.batch.inputs.files==before
    out=tmp_path/'readback';out.mkdir()
    subject._write_routed_projection(record,context,out,source_root=roots[-1])
    assert (out/'geometry-projection.json').resolve() in context.batch.inputs.files
    (out/'geometry-projection.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError):context.check()


@pytest.mark.parametrize('mutation',['original','current','mapping','substrate','control','missing_capture','after_capture'])
def test_common_return_projection_rejects_unbound_or_changed_source(tmp_path,monkeypatch,mutation):
    def alter(records,roots):
        if mutation=='original':(roots[-1]/'source-intended-parent.cir').write_bytes(b'changed')
        if mutation=='current':(roots[-1]/'intended-parent.cir').write_bytes(b'changed')
        if mutation=='mapping':records[-1]['port_mapping']['VSS_DRIVER']='VSS_DRIVER'
        if mutation=='substrate':records[-1]['port_mapping']['SUBSTRATE']='GND'
        if mutation=='control':records[-1]['wire_gap']=True
    record,context,roots=common_return_fixture(tmp_path,monkeypatch,alter)
    path=(roots[-1]/'intended-parent.cir').resolve()
    if mutation=='missing_capture':del context.batch.inputs.files[path]
    if mutation=='after_capture':path.write_bytes(path.read_bytes().replace(b'GND',b'VSS',1))
    with pytest.raises(ValueError):subject._routed_projection(record,context,source_root=roots[-1])


@pytest.mark.parametrize('flag',[None,0,1,'true'])
def test_common_return_projection_flag_is_exact_bool_before_admission(flag):
    from metaclaw_solvers.rfic_array import driver_common_return as common
    with pytest.raises(ValueError,match='projection boolean'):
        common.inspect_pair([],pdk_source=None,destination=None,selected_rule_result=None,include_projection=flag)


def common_bias_fixture(tmp_path,monkeypatch,mutation=None):
    from metaclaw_solvers.rfic_array import driver_common_bias_return as bias
    import json
    def change(records,roots):
        record=records[-1];record.update(schema=bias.SCHEMA,version=bias.VERSION,status='generated_finite_return_unlowered',**bias._claims())
        (roots[-1]/'intended-parent.cir').write_bytes((roots[-1]/'source-intended-parent.cir').read_bytes())
        if mutation:mutation(record,roots)
        # Create the exact24 source member before the shared fixture captures
        # directory membership. add(file) alone cannot amend a captured tree.
        (roots[-1]/'common-bias-return.yaml').write_text(json.dumps(record),encoding='utf-8')
    record,context,roots=common_return_fixture(tmp_path,monkeypatch,change)
    return record,context,roots


def test_common_bias_projection_keeps_all_masks_and_exact_unchanged_ports(tmp_path,monkeypatch):
    record,context,roots=common_bias_fixture(tmp_path,monkeypatch)
    result=subject._routed_projection(record,context,source_root=roots[-1]);p=result['projection']
    assert [s['id'] for s in p['masters']['ch_00.interconnect']['mask_polygons_2d']]==['escape','sel_n','sel','return']
    assert p['compound']['circuit_intent']==process_geometry.COMMON_BIAS_INTENT
    assert 'circuit_change' not in p['compound']
    assert [i['terminals'][0]['circuit_binding']['net'] for i in p['instances'][:2]]==['SUBSTRATE','VSS']


@pytest.mark.parametrize('control',[None,'driver_via1','driver_via2','wire_gap'])
def test_metal3_common_bias_projection_is_explicit_positive_only(tmp_path,monkeypatch,control):
    from metaclaw_solvers.rfic_array import driver_common_bias_return as bias
    def change(record,roots):
        record.update(version=bias.METAL3_VERSION,control=control)
        del record['wire_gap']
        record['plan']['installed'][0]['layer_id']='gds:30:0'
    record,context,roots=common_bias_fixture(tmp_path,monkeypatch,change)
    if control is not None:
        with pytest.raises(ValueError,match='Negative controls'):subject._routed_projection(record,context,source_root=roots[-1])
        return
    p=subject._routed_projection(record,context,source_root=roots[-1])['projection']
    process_geometry.validate_projection(p)
    assert p['compound']['source_parent']['version']==bias.METAL3_VERSION
    assert p['compound']['circuit_intent']==process_geometry.COMMON_BIAS_INTENT
    shapes=p['masters']['ch_00.interconnect']['mask_polygons_2d']
    assert [s['id'] for s in shapes]==['escape','sel_n','sel','return']
    assert shapes[-1]['layer_id']=='mask:30:0' and bias.METAL3_CELL in shapes[-1]['source_cell_path']


@pytest.mark.parametrize('bad',['original','current','alias','lowering','body','gap','missing_capture','after_capture'])
def test_common_bias_projection_rejects_changed_or_unowned_source(tmp_path,monkeypatch,bad):
    def change(record,roots):
        if bad in ('original','current'):(roots[-1]/('source-intended-parent.cir' if bad=='original' else 'intended-parent.cir')).write_bytes(b'changed')
        if bad=='alias':record['port_mapping']['VSS_DRIVER']='GND'
        if bad=='lowering':record['circuit_lowering_status']='ready'
        if bad=='body':record['body_domain_qualified']=True
        if bad=='gap':record['wire_gap']=True
    record,context,roots=common_bias_fixture(tmp_path,monkeypatch,change);path=(roots[-1]/'intended-parent.cir').resolve()
    if bad=='missing_capture':del context.batch.inputs.files[path]
    if bad=='after_capture':path.write_bytes(path.read_bytes().replace(b'GND',b'VSS',1))
    with pytest.raises(ValueError):subject._routed_projection(record,context,source_root=roots[-1])


@pytest.mark.parametrize('flag',[None,0,1,'true'])
def test_common_bias_projection_flag_is_exact_bool(flag):
    from metaclaw_solvers.rfic_array import driver_common_bias_return as bias
    with pytest.raises(ValueError,match='boolean'):
        bias.inspect_pair([],pdk_source=None,destination=None,selected_rule_result=None,include_projection=flag)


def publication_scope_fixture(tmp_path,monkeypatch):
    """Real byte/membership guard; only expensive ancestry replay is replaced."""
    source=tmp_path/'earlier-phase';source.mkdir()
    member=source/'source.json';member.write_bytes(b'{"value":1}')
    admissions=[];cancelled=[False]
    def admit(*args,**kwargs):
        inputs=subject.parent._InspectionInputs();inputs.tree(source)
        admissions.append(inputs)
        def check():
            subject.outputs._cancel(kwargs['cancelled']);inputs.current()
        check()
        return {'projection':{'artifact_id':'synthetic_v5','physical_qualified':False}},check
    monkeypatch.setattr(subject,'_admit_common_bias_metal3_projection',admit)
    def scope():return subject._common_bias_metal3_projection([],readback=None,selected_rule_result=None,
        pdk_source=None,cancelled=lambda:cancelled[0])
    return source,member,admissions,cancelled,scope


@pytest.mark.parametrize('mutation',['same_size_bytes','new_member'])
def test_v5_publication_retains_exact_earlier_ancestry_until_publish(tmp_path,monkeypatch,mutation):
    source,member,admissions,_,scope=publication_scope_fixture(tmp_path,monkeypatch)
    # Admit and publish an unchanged baseline before applying either mutation.
    with scope() as (projection,current):
        assert projection['projection']['artifact_id']=='synthetic_v5'
        current();(tmp_path/'baseline.json').write_bytes(b'baseline')
    assert len(admissions)==1
    destination=tmp_path/'mutated.json'
    with pytest.raises(ValueError,match='changed'):
        with scope() as (_,current):
            if mutation=='same_size_bytes':member.write_bytes(b'{"value":2}')
            else:(source/'extra.json').write_bytes(b'{}')
            # Same production-private callback used immediately before the
            # helper writes its create-only bundle and publication receipt.
            current();destination.write_bytes(b'must not publish')
    assert not destination.exists() and len(admissions)==2


def test_v5_scope_checks_exit_and_refuses_reuse_or_cross_operation_cache(tmp_path,monkeypatch):
    _,member,admissions,_,scope=publication_scope_fixture(tmp_path,monkeypatch)
    with scope() as (_,current):current()
    with pytest.raises(ValueError,match='scope is closed'):current()
    with pytest.raises(ValueError,match='changed'):
        with scope() as (_,last):member.write_bytes(b'{"value":2}')
    with pytest.raises(ValueError,match='scope is closed'):last()
    # A later operation captures its own current inputs, never a cached verdict.
    with scope() as (_,fresh):fresh()
    assert len(admissions)==3 and len({id(v) for v in admissions})==3


def test_v5_publication_cancellation_closes_private_scope(tmp_path,monkeypatch):
    _,_,admissions,cancelled,scope=publication_scope_fixture(tmp_path,monkeypatch)
    with scope() as (_,current):current()
    destination=tmp_path/'cancelled.json'
    with pytest.raises(InterruptedError,match='cancelled'):
        with scope() as (_,pending):
            cancelled[0]=True
            pending();destination.write_bytes(b'must not publish')
    assert not destination.exists() and len(admissions)==2
    with pytest.raises(ValueError,match='scope is closed'):pending()
