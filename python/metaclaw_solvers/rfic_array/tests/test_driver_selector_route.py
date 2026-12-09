"""Synthetic independent geometric/native-record boundaries; no native dispatch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import driver_selector_route as subject


def rect(a,b,c,d):return [[a,b],[c,b],[c,d],[a,d]]


def shape(identity,layer,points):return subject.output._plain(identity,layer,points)


def region(shape,net,symbol='metal2_con'):
    return {'net_id':net,'native_layer_symbol':symbol,'polygons':[subject.output._poly(shape,.001)]}


@pytest.fixture
def fixture():
    pytest.importorskip('pya')
    # Source rules are independent retained SG13G2 values, not inferred from a
    # proposed path. This fixture is not an authoritative process specimen.
    rule={'grid_um':.005,'width_um':.2,'minimum_area_um2':.144,'clearance_um':.4,'wide_clearance_um':.6,
        'wide_threshold_um':2.,'raw_values':{'Mn_b':.21,'Mn_f_w':2.},
        'source_masks':{'metal2_drw':'gds:10:0','metal2_filler':'gds:10:22','via1_drw':'gds:19:0','via2_drw':'gds:29:0'}}
    faces=[shape('driver_face','gds:10:0',rect(.75,.75,1.25,1.25)),
        shape('phase_face','gds:10:0',rect(8.75,.75,9.25,1.25))]
    endpoints=[{'id':subject.DRIVER,'native_net_id':'driver','shape':faces[0],'anchor_um':[1.,1.]},
        {'id':'pc_ch_00.SEL_N','native_net_id':'phase','shape':faces[1],'anchor_um':[9.,1.]}]
    return endpoints,faces,[region(f,n) for f,n in zip(faces,('driver','phase'))],rule


def proposed(fixture,gap=False):
    endpoints,shapes,regions,rule=fixture
    result=subject.plan(endpoints,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,10.,4.],wire_gap=gap)
    assert result['status']=='proposed',result
    return result


@pytest.mark.parametrize('gap',[False,True])
def test_actual_wire_only_delta_and_independent_connected_components(fixture,gap):
    import pya
    plan=proposed(fixture,gap)
    old=pya.Region()
    for face in fixture[1]:old+=subject.output._region(face,.001)
    added=pya.Region()
    for s in plan['installed']:
        assert s['layer_id']=='gds:10:0'
        added+=subject.output._region(s,.001)
    whole=(old+added).merged()
    assert whole.count()==(2 if gap else 1)
    assert (old-whole).is_empty() and plan['added_vias']==0
    assert not added.width_check(200).count()
    assert plan['route']['centerline_um']==[[1.,1.],[9.,1.]]
    cut=subject.output._region(plan['gap'],.001)
    assert (cut&old).is_empty()
    assert plan['expected_old_net_union']==([] if gap else ['driver','phase'])


def test_new_selector_opts_into_source_grid_before_planning(fixture,monkeypatch):
    original=subject.repair.plan_metal2_path;calls=[]
    def observed(*args,**kwargs):
        calls.append(kwargs.get('grid_um'))
        return original(*args,**kwargs)
    monkeypatch.setattr(subject.repair,'plan_metal2_path',observed)
    proposed(fixture)
    assert calls==[.005]
    assert subject.VERSION=='ihp-driver-sel-n-metal2-20261005-v2'


def test_native_grid_anchor_is_not_silently_snapped_to_source_grid(fixture):
    endpoints,shapes,regions,rule=deepcopy(fixture)
    endpoints[0]['anchor_um'][0]+=.001
    with pytest.raises(ValueError,match='source-grid'):
        subject.plan(endpoints,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,10.,4.])


@pytest.mark.parametrize('mutation',['wrong_id','gate_pin','same_net','wrong_face_net','partial_face','ambiguous_face','off_grid','anchor_outside','wrong_layer','missing_source'])
def test_plan_requires_exact_finite_owned_endpoint_support(fixture,mutation):
    endpoints,shapes,regions,rule=deepcopy(fixture)
    if mutation=='wrong_id':endpoints[0]['id']='control_driver_ch_00.SEL.X'
    elif mutation=='gate_pin':endpoints[1]['id']='pc_ch_00.m_in_ref_ser_gate.MINUS0'
    elif mutation=='same_net':endpoints[1]['native_net_id']='driver'
    elif mutation=='wrong_face_net':regions[0]['net_id']='body'
    elif mutation=='partial_face':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    elif mutation=='ambiguous_face':regions.append(dict(deepcopy(regions[0]),net_id='other'))
    elif mutation=='off_grid':endpoints[0]['anchor_um'][0]+=.0001
    elif mutation=='anchor_outside':endpoints[0]['anchor_um']=[2.,2.]
    elif mutation=='wrong_layer':endpoints[0]['shape']['layer_id']='gds:8:0'
    else:shapes.pop(0)
    with pytest.raises(ValueError):subject.plan(endpoints,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,10.,4.])


@pytest.mark.parametrize('layer',['gds:10:0','gds:10:22','gds:19:0','gds:29:0'])
def test_complete_foreign_obstacle_blocks_even_without_named_terminal(fixture,layer):
    endpoints,shapes,regions,rule=deepcopy(fixture)
    foreign=shape('foreign',layer,rect(4.8,0.,5.2,4.));shapes.append(foreign)
    if layer=='gds:10:0':regions.append(region(foreign,'foreign'))
    result=subject.plan(endpoints,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,10.,4.])
    assert result['status']=='blocked'


@pytest.mark.parametrize('invalid',[None,0,1,'gap',{}])
def test_control_is_typed_not_truthy(fixture,invalid):
    with pytest.raises(ValueError):subject.plan(*fixture[:3],rule=fixture[3],dbu=.001,bounds=[0.,0.,10.,4.],wire_gap=invalid)


def native_case(fixture,gap):
    endpoints,faces,regions,rule=deepcopy(fixture);plan=proposed(fixture,gap)
    old=deepcopy(regions)
    for i,net in enumerate(('gate','source','body')):
        old.append(region(shape(net,'gds:8:0',rect(2.+i,3.,2.3+i,3.3)),net,'metal1_con'))
    devices=[]
    for i in range(54):
        devices.append({'id':f'm{i}','family':'rfnmos','parameters':[{'name':'L','value':.13,'unit':'um'}],
            'terminals':[{'role':role,'net_id':net} for role,net in [('D','driver'),('G','gate'),('S','source'),('B','body')]]})
    for i in range(2):
        devices.append({'id':f'r{i}','family':'rhigh','parameters':[{'name':'W','value':2.,'unit':'um'}],
            'terminals':[{'role':role,'net_id':net} for role,net in [('1','phase'),('2','gate'),('rhigh_sub','body')]]})
    original={'saved_inventory':{'dbu_um':.001,'devices':devices},'native_regions':old}
    saved=deepcopy(original['saved_inventory']);new=deepcopy(old)
    if not gap:
        for row in new:
            if row['net_id'] in ('driver','phase'):row['net_id']='joined'
        for d in saved['devices']:
            for t in d['terminals']:
                if t['net_id'] in ('driver','phase'):t['net_id']='joined'
    for s in plan['installed']:
        xs=[p[0] for p in s['outer_um']]
        net=('driver' if max(xs)<5 else 'phase') if gap else 'joined'
        new.append(region(s,net))
    record={'status':'generated_selector_route','wire_gap':gap,'endpoints':endpoints,'plan':plan}
    return record,original,saved,new


@pytest.mark.parametrize('gap',[False,True])
def test_independent_native_partition_expected_union_or_causal_gap(fixture,gap):
    report=subject.assess(*native_case(fixture,gap))
    assert report['expected_topology_observed'] and not report['diagnostics']
    assert report['device_count']==56 and not report['physical_qualified'] and not report['body_access_verified']
    assert len(report['accepted_declared_union'])==(0 if gap else 1)
    assert report['endpoint_relation']==('DISTINCT_SAVED_NATIVE_NETS' if gap else 'SAME_SAVED_NATIVE_NET')


@pytest.mark.parametrize('mutation',['old_split','extra_merge','body','gate','parameter','count','lost_wire','foreign_wire','unknown_query','false_gap'])
def test_native_assertion_rejects_unrelated_damage_not_just_expected_net_names(fixture,mutation):
    args=list(native_case(fixture,False));record,old,saved,regions=args
    if mutation=='old_split':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    elif mutation=='extra_merge':
        for row in regions:
            if row['net_id']=='source':row['net_id']='joined'
    elif mutation=='body':saved['devices'][0]['terminals'][-1]['net_id']='joined'
    elif mutation=='gate':saved['devices'][0]['terminals'][1]['net_id']='joined'
    elif mutation=='parameter':saved['devices'][0]['parameters'][0]['value']=.14
    elif mutation=='count':saved['devices'].pop()
    elif mutation=='lost_wire':regions.pop()
    elif mutation=='foreign_wire':regions[-1]['net_id']='body'
    elif mutation=='false_gap':record['wire_gap']=True
    report=subject.assess(*args,unavailable=[{'symbol':'metal2_con'}] if mutation=='unknown_query' else [])
    assert not report['expected_topology_observed'] and report['diagnostics']


def test_missing_actual_positive20_does_not_create_a_route(tmp_path):
    pytest.importorskip('pya')
    with pytest.raises(FileNotFoundError):
        subject.generate(tmp_path/'missing',tmp_path/'never',cases=[],readback=tmp_path/'read',selected_rule_result=tmp_path/'rules',
            pdk_source=tmp_path/'pdk',artifact_id='selector_candidate')
    assert not (tmp_path/'never').exists()


def test_public_route_apis_do_not_accept_admission_tokens():
    import inspect
    for method in (subject.generate,subject.verify,subject.prepare_native,subject.inspect_native):
        assert not {'admission','verified','cache','context'}&set(inspect.signature(method).parameters)


def test_public_verify_returns_only_independent_record(monkeypatch,tmp_path):
    record={'artifact_id':'synthetic_selector','plan':{'installed':[]}}
    witness=object()
    monkeypatch.setattr(subject,'_verify_operation',lambda *args,**kw:(record,witness))
    result=subject.verify(tmp_path,pdk_source=tmp_path)
    assert result==record and result is not record
    result['plan']['installed'].append('caller mutation')
    assert record['plan']['installed']==[]


@pytest.mark.parametrize('mutation',[None,'transform','mask','text','owned_extra','rename'])
def test_exact_owned_gds_delta_preserves_original_hierarchy(tmp_path,mutation):
    pya=pytest.importorskip('pya');old=pya.Layout();old.dbu=.001
    top=old.create_cell('TOP');child=old.create_cell('OLD')
    child.shapes(old.layer(8,0)).insert(pya.Box(0,0,200,200))
    child.shapes(old.layer(8,2)).insert(pya.Text('pin',pya.Trans(0,False,100,100)))
    top.shapes(old.layer(10,0)).insert(pya.Box(500,500,700,700))
    top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(0,False,1000,1000)))
    path=tmp_path/'old.gds';old.write(str(path));new=pya.Layout();new.read(str(path))
    additions=[shape('wire','gds:10:0',rect(.6,.5,2.,.7))]
    cell=new.create_cell(subject.CELL);cell.shapes(new.layer(10,0)).insert(subject.output._region(additions[0],.001))
    new.cell('TOP').insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    if mutation=='transform':next(new.cell('TOP').each_inst()).trans=pya.Trans(0,False,1001,1000)
    elif mutation=='mask':new.cell('TOP').shapes(new.layer(10,0)).clear()
    elif mutation=='text':new.cell('OLD').shapes(new.layer(8,2)).clear()
    elif mutation=='owned_extra':cell.shapes(new.layer(8,0)).insert(pya.Box(0,0,200,200))
    elif mutation=='rename':new.cell('OLD').name='UNKNOWN'
    if mutation is None:subject._preserved(old,new,'TOP',additions)
    else:
        with pytest.raises(ValueError):subject._preserved(old,new,'TOP',additions)


@pytest.fixture
def pair_boundary(tmp_path,monkeypatch):
    """Only geometry/native kernels are synthetic; pair lifecycle is real."""
    from types import SimpleNamespace
    old=tmp_path/'original';old.mkdir();input_path=old/'captured-source';input_path.write_bytes(b'original')
    profile={'profile_id':'synthetic_profile'};state={'captures':0,'generated':[],'verified':[],'prepared':[],'hook':None}
    class Inputs(subject.output._Inputs):
        def native(self,root):self.tree(root)
    class Context:
        def __init__(self,source,**kw):
            state['captures']+=1;inputs=Inputs();inputs.tree(old)
            subject.output._safe_outputs(inputs,kw['outputs']);self.profile=deepcopy(profile)
            self.batch=SimpleNamespace(inputs=inputs);self.cancelled=kw['cancelled']
        def check(self):
            subject.output._cancel(self.cancelled);self.batch.inputs.current()
    def generate(ctx,out,pdk,artifact,gap):
        out.mkdir();record={'artifact_id':artifact,'wire_gap':gap,'status':'generated_selector_route'}
        yaml_io.write_yaml(out/'selector-route.yaml',record)
        for name in ('parent.gds','project.json','intended-parent.cir'):(out/name).write_text('synthetic retained input')
        state['generated'].append(out)
        if state['hook']:state['hook'](len(state['generated']),out)
        return record
    def verify(root,ctx,pdk):
        state['verified'].append(root);ctx.check()
        return yaml_io.read_yaml(root/'selector-route.yaml'),ctx
    def prepare(root,record,actual_profile,destination):
        out=Path(destination);out.mkdir();index=len(state['prepared'])
        result={'profile':deepcopy(actual_profile),'request':{k:k+str(index) for k in ('request_id','attempt_id','nonce')}}
        yaml_io.write_yaml(out/'extraction-plan.yaml',result);state['prepared'].append(out);return result
    monkeypatch.setattr(subject,'_Context',Context);monkeypatch.setattr(subject,'_generate',generate)
    monkeypatch.setattr(subject,'_verify',verify);monkeypatch.setattr(subject,'_prepare_native',prepare)
    rows=[{'name':name,'wire_gap':gap,'source':str(tmp_path/(name+'-source')),
        'native':str(tmp_path/(name+'-native')),'artifact_id':'synthetic_'+name} for name,gap in [('positive',False),('wire_gap',True)]]
    kwargs=dict(cases=[],readback=tmp_path/'readback',selected_rule_result=tmp_path/'rules',pdk_source=tmp_path/'pdk',
        profile=profile,route_cases=rows,receipt_path=tmp_path/'pair-receipt.yaml')
    return old,input_path,state,kwargs


def test_pair_has_one_admission_and_two_independent_geometry_checks(pair_boundary):
    old,input_path,state,kwargs=pair_boundary
    result=subject.prepare_pair(old,**kwargs)
    assert state['captures']==1 and len(state['verified'])==len(state['generated'])==len(state['prepared'])==2
    assert [r['wire_gap'] for r in result]==[False,True]
    receipt=yaml_io.read_yaml(kwargs['receipt_path'])
    assert receipt['status']=='COMPLETED' and receipt['input_witness']['maximum_bytes']==640*1024**2


def test_pair_rejects_late_same_size_input_mutation_without_second_native_plan(pair_boundary):
    old,input_path,state,kwargs=pair_boundary
    def change(index,out):
        if index==2:input_path.write_bytes(b'changed!')
    state['hook']=change
    with pytest.raises(ValueError,match='changed'):subject.prepare_pair(old,**kwargs)
    assert len(state['generated'])==2 and len(state['prepared'])==1
    receipt=yaml_io.read_yaml(kwargs['receipt_path'])
    assert receipt['status']=='FAILED' and len(receipt['completed_cases'])==1


def test_pair_cancellation_never_prepares_next_control(pair_boundary):
    old,input_path,state,kwargs=pair_boundary;cancel=[False]
    def stop(index,out):
        if index==2:cancel[0]=True
    state['hook']=stop
    with pytest.raises(InterruptedError):subject.prepare_pair(old,**kwargs,cancelled=lambda:cancel[0])
    assert len(state['prepared'])==1
    assert yaml_io.read_yaml(kwargs['receipt_path'])['status']=='CANCELLED'


@pytest.mark.parametrize('mutation',['duplicate_artifact','overlap','control','wrong_order','profile'])
def test_pair_identity_and_output_ownership_precede_generation(pair_boundary,mutation):
    old,input_path,state,kwargs=pair_boundary;rows=kwargs['route_cases']
    if mutation=='duplicate_artifact':rows[1]['artifact_id']=rows[0]['artifact_id']
    elif mutation=='overlap':rows[1]['source']=str(Path(rows[0]['source'])/'child')
    elif mutation=='control':rows[1]['wire_gap']=1
    elif mutation=='wrong_order':rows.reverse()
    else:kwargs['profile']={'profile_id':'unadmitted'}
    with pytest.raises(ValueError):subject.prepare_pair(old,**kwargs)
    assert not state['generated'] and not state['prepared']


@pytest.fixture
def sel_fixture(fixture):
    from metaclaw_solvers.rfic_array import phase_control_stem as stem
    # Independent finite M1 rail and four actual-sized resistor pin rectangles;
    # no PCell or native authority is claimed by this synthetic specimen.
    upper=deepcopy(fixture[3]);lower={'grid_um':.005,'width_um':.16,'clearance_um':.6,'values':{'M1_b':.18},
        'masks':{'metal1_drw':'gds:8:0','metal1_filler':'gds:8:22','via1_drw':'gds:19:0','cont_drw':'gds:6:0'}}
    escape={'grid_um':.005,'cut_width_um':.19,'pad_width_um':.29,'metal2_length_um':.50,
        'metal1_clearance_um':.22,'metal2_clearance_um':.24,'via1_clearance_um':.29,
        'raw_values_um':{'M1_a':.16,'M1_d':.09,'Mn_d':.144,'V1_c1':.05,'M2_c1':.05}}
    driver=deepcopy(fixture[0][0]);driver['id']=subject.SEL_DRIVER
    source=shape('whole_sel_m1','gds:8:0',rect(8.,.87,16.,1.13));pins=[]
    for i,role in enumerate(stem.ROLES):
        x=9.+2*i
        pins.append({'id':'pc_ch_00.'+role,'terminal':'PLUS0','circuit_binding':{'pin':'1','net':'SEL'},
            'polygon_um':rect(x-.98,.87,x+.98,1.13),'position_m':[x*1e-6,1e-6],'native_net_id':'phase'})
    shapes=[driver['shape'],source];regions=[region(driver['shape'],'driver'),region(source,'phase','metal1_con')]
    return driver,pins,shapes,regions,{'lower':lower,'upper':upper,'escape':escape}


def sel_plan(fixture,control=None):
    driver,pins,shapes,regions,rule=fixture
    result=subject.plan_sel(driver,pins,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,17.,4.],control=control)
    assert result['status']=='proposed',result
    return result


@pytest.mark.parametrize('control',[None,'missing_via1','wire_gap'])
def test_sel_finite_new_access_never_fabricates_native_support(sel_fixture,control):
    import pya
    before=deepcopy(sel_fixture);result=sel_plan(sel_fixture,control)
    assert sel_fixture==before and result['upper_native_support'] is None
    assert result['wire']['source_endpoint_support'][1]=={'status':'PROPOSED_ACCESS_NOT_NATIVE_OBSERVED','net_ids':[]}
    ids={s['id']:s for s in result['installed']}
    assert ('sel_access_via1' in ids)==(control!='missing_via1')
    cut=subject.output._region(shape('cut','gds:19:0',result['landing']['via1']),.001)
    source=subject.output._region(result['source_metal1_island'],.001)
    low=subject.output._region(ids['sel_access_metal1'],.001)
    upper=subject.output._region(ids['sel_access_metal2'],.001)
    assert (cut.sized(50)-(low+source)).is_empty() and (cut.sized(50)-upper).is_empty()
    metal=upper+subject.output._region(sel_fixture[0]['shape'],.001)
    for s in result['installed']:
        if s['id'].startswith('sel_wire_'):metal+=subject.output._region(s,.001)
    assert metal.merged().count()==(2 if control=='wire_gap' else 1)
    assert result['expected_old_net_union']==(['driver','phase'] if control is None else [])


@pytest.mark.parametrize('mutation',['pin2','gate','wrong_driver','partial_pin','ambiguous','source_net','missing_mask','subgrid'])
def test_sel_requires_all_four_full_source_pin1_masks(sel_fixture,mutation):
    driver,pins,shapes,regions,rule=deepcopy(sel_fixture)
    if mutation=='pin2':pins[0]['circuit_binding']['pin']='2'
    elif mutation=='gate':pins[0]['circuit_binding']['net']='g_device'
    elif mutation=='wrong_driver':driver['id']=subject.DRIVER
    elif mutation=='partial_pin':regions[1]['polygons'][0]['outer_dbu'][0][0]+=1001
    elif mutation=='ambiguous':regions.append(dict(deepcopy(regions[1]),net_id='body'))
    elif mutation=='source_net':pins[1]['native_net_id']='other'
    elif mutation=='missing_mask':shapes.pop()
    else:pins[0]['polygon_um'][0][0]+=.0001
    with pytest.raises(ValueError):subject.plan_sel(driver,pins,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,17.,4.])


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:10:0','gds:10:22','gds:19:0','gds:29:0','gds:6:0'])
def test_sel_foreign_cut_metal_and_filler_block_all_landing_candidates(sel_fixture,layer):
    driver,pins,shapes,regions,rule=deepcopy(sel_fixture)
    obstacle=shape('foreign',layer,rect(7.5,.70,16.5,1.30));shapes.append(obstacle)
    if layer=='gds:10:0':regions.append(region(obstacle,'foreign'))
    if layer=='gds:8:0':
        with pytest.raises(ValueError,match='Unique whole'):
            subject.plan_sel(driver,pins,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,17.,4.])
        return
    result=subject.plan_sel(driver,pins,shapes,regions,rule=rule,dbu=.001,bounds=[0.,0.,17.,4.])
    assert result['status']=='blocked' and result['rejected']


def sel_native_case(sel_fixture,control):
    driver,pins,shapes,regions,rule=deepcopy(sel_fixture);plan=sel_plan(sel_fixture,control)
    old=deepcopy(regions)
    for i,net in enumerate(('gate','source','body','prior_sel_n')):
        old.append(region(shape(net,'gds:8:0',rect(1.+i,3.,1.3+i,3.3)),net,'metal1_con'))
    devices=[{'id':f'm{i}','family':'rfnmos','parameters':[{'name':'L','value':.13,'unit':'um'}],
        'terminals':[{'role':r,'net_id':n} for r,n in [('D','driver'),('G','phase'),('S','prior_sel_n'),('B','body')]]} for i in range(56)]
    original={'saved_inventory':{'dbu_um':.001,'devices':devices},'native_regions':old}
    saved=deepcopy(original['saved_inventory']);new=deepcopy(old)
    if control is None:
        for r in new:
            if r['net_id'] in ('driver','phase'):r['net_id']='joined'
        for d in saved['devices']:
            for t in d['terminals']:
                if t['net_id'] in ('driver','phase'):t['net_id']='joined'
    for s in plan['installed']:
        if s['layer_id']=='gds:19:0':continue
        net='joined' if control is None else ('phase' if s['id']=='sel_access_metal1' else 'driver')
        if control=='wire_gap':
            if s['id']=='sel_access_metal2':net='phase'
            elif s['id'].startswith('sel_wire_'):
                cut=plan['wire']['gap'];boundary=sum(p[0] for p in cut['outer_um'])/4
                net='driver' if max(p[0] for p in s['outer_um'])<boundary else 'phase'
        new.append(region(s,net,'metal1_con' if s['layer_id']=='gds:8:0' else 'metal2_con'))
    record={'status':'generated_selector_access_route','control':control,'endpoints':[driver,{'id':'pc_ch_00.SEL','native_net_id':'phase'}],'plan':plan,'rules':rule}
    return record,original,saved,new


@pytest.mark.parametrize('control',[None,'missing_via1','wire_gap'])
def test_sel_saved_full_polygon_and_exact_union_or_two_distinct_controls(sel_fixture,control):
    result=subject.assess_sel(*sel_native_case(sel_fixture,control))
    assert result['expected_topology_observed'] and not result['diagnostics']
    assert result['device_count']==56 and not result['body_access_verified'] and not result['rf_qualified']


@pytest.mark.parametrize('mutation',['prior_sel_n','body','parameter','count','upper','lower','wire','unknown','false_cut'])
def test_sel_native_reader_rejects_damage_and_false_cut(sel_fixture,mutation):
    args=list(sel_native_case(sel_fixture,None));record,old,saved,regions=args
    if mutation=='prior_sel_n':
        for r in regions:
            if r['net_id']=='prior_sel_n':r['net_id']='joined'
    elif mutation=='body':saved['devices'][0]['terminals'][-1]['net_id']='joined'
    elif mutation=='parameter':saved['devices'][0]['parameters'][0]['value']=.14
    elif mutation=='count':saved['devices'].pop()
    elif mutation in ('upper','lower','wire'):
        target={'upper':'sel_access_metal2','lower':'sel_access_metal1','wire':'sel_wire_0'}[mutation]
        s=next(s for s in record['plan']['installed'] if s['id']==target)
        poly=subject.output._poly(s,.001)
        regions[:]=[r for r in regions if r['polygons']!=[poly]]
    elif mutation=='false_cut':record['control']='missing_via1'
    result=subject.assess_sel(*args,unavailable=['synthetic missing query'] if mutation=='unknown' else [])
    assert not result['expected_topology_observed']


@pytest.fixture
def sel_admission_boundary(tmp_path,monkeypatch):
    """Synthetic I/O orchestration only; no synthetic record is native evidence."""
    import json
    from types import SimpleNamespace
    rows=[];reports={};records={};calls=[];captured=subject.output._Inputs()
    readback=tmp_path/'readback';readback.mkdir();rulefile=tmp_path/'rules.yaml';yaml_io.write_yaml(rulefile,{'synthetic':True})
    for i,(name,gap) in enumerate([('positive',False),('wire_gap',True)]):
        source=tmp_path/(name+'-source');source.mkdir();native=tmp_path/(name+'-native');native.mkdir()
        row={'name':name,'wire_gap':gap,'source':str(source),'native':str(native),'artifact_id':'synthetic_'+name};rows.append(row)
        request={k:k+str(i) for k in ('request_id','attempt_id','nonce')};yaml_io.write_yaml(native/'request.yaml',request)
        record={'source_root':str(tmp_path),'source_cases':[],'source_readback':str(tmp_path),'source_rule_result':str(rulefile),
            'artifact_id':row['artifact_id'],'wire_gap':gap,'source_binding':{'synthetic':True},'top_cell':'SYNTHETIC'}
        records[str(source)]=record;yaml_io.write_yaml(source/'selector-route.yaml',record);(source/'parent.gds').write_text('not GDS')
        report={'assessment':{'expected_topology_observed':True},'request_binding':request}
        reports[str(source)]=report;(readback/(name+'-native-observation.json')).write_text(json.dumps(report))
        summary=deepcopy(report['assessment'])
        if not gap:summary['selected_process_result']={'synthetic':True}
        yaml_io.write_yaml(readback/(name+'-summary.yaml'),summary)
    class Inputs(subject.output._Inputs):
        def native(self,path):self.tree(path)
        def rules(self,path):self.add(path)
    captured=Inputs()
    class Context:
        def __init__(self,*args,**kw):
            calls.append('admit_parent_and20');self.profile={'profile_id':'synthetic'}
            self.batch=SimpleNamespace(inputs=captured);self.batch.check=captured.current
    def verify(source,ctx,pdk):calls.append('verify_'+Path(source).name);return deepcopy(records[str(source)]),ctx
    def inspect(root,source,record,ctx):calls.append('inspect_'+Path(source).name);return deepcopy(reports[str(source)])
    monkeypatch.setattr(subject,'_Context',Context);monkeypatch.setattr(subject,'_record',lambda p:deepcopy(records[str(p)]))
    monkeypatch.setattr(subject,'_verify',verify);monkeypatch.setattr(subject,'_inspect_native',inspect)
    def collect(*args,**kw):calls.append('collect_rules');return {'synthetic':True}
    monkeypatch.setattr(subject.parent,'_collect_rule_result',collect)
    kwargs=dict(cases=rows,readback=readback,selected_rule_result=rulefile,pdk_source=tmp_path,outputs=[tmp_path/'new'])
    return rows[0]['source'],kwargs,reports,records,calls,readback


def test_sel_next_context_replays_each21_control_and_actual_rule_once(sel_admission_boundary):
    source,kwargs,reports,records,calls,_=sel_admission_boundary
    ctx=subject._SelContext(source,**kwargs)
    assert calls==['admit_parent_and20','verify_positive-source','inspect_positive-source','collect_rules','verify_wire_gap-source','inspect_wire_gap-source']
    assert ctx.original==reports[source] and ctx.record==records[source]


@pytest.mark.parametrize('mutation',['failed_control','changed_observation','changed_summary','wrong_artifact','wrong_control','changed_rules'])
def test_sel_next_context_refuses_forged_previous_success(sel_admission_boundary,monkeypatch,mutation):
    source,kwargs,reports,records,calls,readback=sel_admission_boundary;negative=kwargs['cases'][1]['source']
    if mutation=='failed_control':reports[negative]['assessment']['expected_topology_observed']=False
    elif mutation=='changed_observation':reports[negative]['extra']='not retained'
    elif mutation=='changed_summary':yaml_io.write_yaml(readback/'wire_gap-summary.yaml',{'expected_topology_observed':True,'extra':1},overwrite=True)
    elif mutation=='wrong_artifact':records[negative]['artifact_id']='other'
    elif mutation=='wrong_control':records[negative]['wire_gap']=False
    else:monkeypatch.setattr(subject.parent,'_collect_rule_result',lambda *a,**kw:{'synthetic':False})
    with pytest.raises(ValueError):subject._SelContext(source,**kwargs)
    assert calls.count('admit_parent_and20')==1 and not kwargs['outputs'][0].exists()


@pytest.mark.parametrize('bad',[False,True,0,1,'via',{},[]])
def test_sel_control_does_not_accept_truthy_or_unknown_values(bad):
    with pytest.raises(ValueError):subject._sel_control(bad)
