"""Synthetic source/native boundaries, never actual C13 or input qualification."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_input_matching_route as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_interstage_feedback as prior


@pytest.fixture(scope='module')
def geometry_template():
    import pya
    second,scene,stack,rule=prior.geometry_template.__wrapped__()
    c13=subject.feedback.plan(scene,second,stack,rule=rule)
    assert c13['status']=='screened_c13_branches',c13
    scene['flattened_shapes']+=deepcopy(c13['new_polygons'])
    parent=dict(schema=subject.feedback.SCHEMA,version=subject.feedback.VERSION,case='positive',
        parent=second,plan=c13,dbu_um=.005)
    matching=subject._matching(parent);matching['reservation_size_dbu']=[30000,20000]
    def pin(identity,layer,role,net,box):
        region=pya.Region(pya.Box(*[round(v/.005) for v in box]))
        scene['flattened_shapes']+=subject.assembly._shape(identity,rule['masks'][layer],region,.005)
        matching['current_primitives']['terminals'].append(dict(id=identity,device_id=identity.rsplit('.',1)[0],
            terminal=identity.rsplit('.',1)[1],layer=layer,gds_layer=int(rule['masks'][layer].split(':')[1]),datatype=2,
            physical_layer_id='process:'+layer,polygon_um=subject.base._polygons(region,.005)[0]['outer_um'],
            anchor_um=[(box[0]+box[2])/2,(box[1]+box[3])/2],circuit_binding=dict(pin=role,net=net)))
    # Same finite CQ 8.44 um bottom plate and R1 1.96 x .26 um pad sizes as actual selected02;
    # positions here are independent synthetic spacing, not an actual feasibility claim.
    pin(subject.MINUS,'Metal5','MINUS','S1_MATCH',[100.,60.,108.44,68.44])
    pin(subject.PLUS,'TopMetal1','PLUS','RF_IN',[101.07,61.07,107.37,67.37])
    pin(subject.RESISTOR,'Metal1','1','S1_MATCH',[90.,45.,91.96,45.26])
    pin(subject.BASE_RESISTOR,'Metal1','2','S1_BASE',[90.,40.,91.96,40.26])
    pin(subject.BASE_TRANSISTOR,'Metal1','b','S1_BASE',[91.,40.,93.,40.26])
    pin('pa_ch_00.LS1_LQ.LA','TopMetal2','p','S1_LIN',[130.,80.,133.,83.])
    leaves=[dict(id='XS1_CQ',terminals=['RF_IN','S1_MATCH']),
        dict(id='XS1_R1',terminals=['S1_MATCH','S1_BASE','S1_SUBSTRATE']),
        dict(id='RS1_RLQ',terminals=['S1_MATCH','S1_LIN']),dict(id='LS1_LQ',terminals=['S1_LIN','S1_VBIAS'])]
    matching['topology']['leaves']+=deepcopy(leaves)
    matching['selected_request']={'input_matching':{'synthetic_selected_dimensions':[7.24,7.24]}}
    matching['current_primitives']['occurrences'].append(dict(id='XS1_CQ',source_bbox_dbu=[20000,12000,21688,13688],
        translation_dbu=[0,0],source_leaf=deepcopy(leaves[0]),
        selected_cmim_source={'recipe':deepcopy(matching['selected_request']['input_matching'])}))
    return parent,scene,stack,rule


@pytest.fixture
def geometry(geometry_template):return deepcopy(geometry_template)


def test_selected_input_edge_and_exact_new_via_cut_preserve_all_prior_routes(geometry):
    parent,scene,stack,rule=geometry;before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    control=subject.plan(scene,parent,stack,rule=rule,case='missing_via1')
    assert positive['status']==control['status']=='screened_input_matching_access',(positive,control)
    assert (parent,scene)==before and positive['stack_center_um']==control['stack_center_um']
    cut=[p for p in positive['new_polygons'] if p['id'].startswith('input_matching.stack.Via1.')]
    assert len(cut)==1
    assert control['new_polygons']==[p for p in positive['new_polygons'] if p not in cut]
    assert control['omitted_polygon']==[{k:cut[0][k] for k in ('outer_um','holes_um')}]
    assert positive['minus_access']['source_terminal']['id']==subject.MINUS
    assert {q['expected_endpoint'] for q in control['native_queries']}=={subject.MINUS,subject.RESISTOR}


@pytest.mark.parametrize('mutation',['plate','owner','net','layer','subgrid','recipe','source_leaf','rlq',
    'duplicate','lost_first','lost_second','lost_c13','lost_base','hole','foreign_metal','foreign_cut','grid','case'])
def test_finite_source_and_foreign_material_gates_stay_closed(geometry,mutation):
    parent,scene,stack,rule=geometry;matching=subject._matching(parent)
    pins=matching['current_primitives']['terminals'];pin=next(p for p in pins if p['id']==subject.MINUS)
    if mutation=='plate':pin['circuit_binding']['pin']='PLUS'
    elif mutation=='owner':pin['device_id']='pa_ch_00.XC_INT'
    elif mutation=='net':pin['circuit_binding']['net']='S1_BASE'
    elif mutation=='layer':pin['gds_layer']=126
    elif mutation=='subgrid':pin['polygon_um'][0][0]+=.001
    elif mutation=='recipe':matching['selected_request']['input_matching']['synthetic_selected_dimensions'][0]=5.1
    elif mutation=='source_leaf':matching['current_primitives']['occurrences'][-1]['source_leaf']['terminals'][0]='RF_OUT'
    elif mutation=='rlq':next(p for p in matching['topology']['leaves'] if p['id']=='RS1_RLQ')['terminals'][1]='S1_MATCH'
    elif mutation=='duplicate':pins.append(deepcopy(pin))
    elif mutation.startswith('lost_'):
        if mutation=='lost_base':
            p=next(p for p in pins if p['id']==subject.BASE_TRANSISTOR)
            for xy in p['polygon_um']:xy[1]+=2.
            p['anchor_um'][1]+=2.
        else:
            prefix={'lost_first':'interstage.stack.Via1.','lost_second':'second_interstage.stack.Via1.',
                'lost_c13':'c13.plus.stack.Via1.'}[mutation]
            scene['flattened_shapes']=[p for p in scene['flattened_shapes'] if not p['id'].startswith(prefix)]
    elif mutation=='hole':
        next(s for s in scene['flattened_shapes'] if s['id'].startswith(subject.MINUS+'.'))['holes_um']=[[[103.,63.],[105.,63.],[105.,65.],[103.,65.]]]
    elif mutation=='grid':scene['source']['precision_m']*=2
    elif mutation in ('foreign_metal','foreign_cut'):
        import pya
        layer='Metal5' if mutation=='foreign_metal' else 'Via4'
        scene['flattened_shapes']+=subject.assembly._shape('foreign',rule['masks'][layer],pya.Region(pya.Box(0,0,30000,20000)),.005)
    try:result=subject.plan(scene,parent,stack,rule=rule,case='unknown' if mutation=='case' else 'positive')
    except ValueError:return
    assert result['status']=='blocked' and not result['new_polygons'] and not result['native_queries']


def native_pair(case='positive'):
    _,baseline,c13=prior.native_pair('positive')
    baseline['request_binding']['dbu_um']=.001
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in baseline['assessment']['occurrence_matches']}
    def role(report,identity,name):
        return next(t for d in report['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    base_net=role(baseline,'XS1_npn13G3','B')['net_id'];role(baseline,'XS1_R1','rhigh_2')['net_id']=base_net
    for pin,ident,name in [(subject.MINUS,'XS1_CQ','mim_btm'),(subject.PLUS,'XS1_CQ','mim_top'),
        (subject.RESISTOR,'XS1_R1','rhigh_1'),(subject.BASE_RESISTOR,'XS1_R1','rhigh_2'),
        (subject.BASE_TRANSISTOR,'XS1_npn13G3','B'),('pa_ch_00.LS1_LQ.LA','LS1_LQ','inductor_1')]:
        baseline['pin_observations'][pin]=dict(full_pin_net_ids=[role(baseline,ident,name)['net_id']])
    # One complete synthetic source polygon per old route type; actual reporter
    # derives this roster from the verified matching/base/emitter plans.
    metal=lambda name,x:dict(id=name,layer_id='gds:8:0',outer_um=[[x,0.],[x+1,0.],[x+1,1.],[x,1.]],holes_um=[])
    old_shapes=[metal('output_old',0.),metal('emitter_old',2.),metal('base_old',4.)]
    c13['parent']['parent']['parent']={'plan':{'new_polygons':[old_shapes[0]]},
        'prior_routes':{'plan':{'new_polygons':[old_shapes[1]]},'prior_base_route':{'plan':{'new_polygons':[old_shapes[2]]}}}}
    net=baseline['pin_observations'][subject.BASE_RESISTOR]['full_pin_net_ids'][0]
    baseline['native_contact_regions']=[dict(native_layer_symbol='metal1_con',net_id=net,
        polygons=[dict(outer_dbu=[[int(round(x/.001)),int(round(y/.001))] for x,y in s['outer_um']],holes_dbu=[]) for s in old_shapes])]
    current=deepcopy(baseline);current['request_binding'].update(request_id='input_request',attempt_id='input_attempt',nonce='input_nonce',geometry_artifact_id='input_geometry')
    if case=='positive':
        old=role(current,'XS1_R1','rhigh_1')['net_id'];new=role(current,'XS1_CQ','mim_btm')['net_id']
        for d in current['saved_inventory']['devices']:
            for t in d['terminals']:
                if t['net_id']==old:t['net_id']=new
        current['pin_observations'][subject.RESISTOR]['full_pin_net_ids']=[new]
    q=dict(id='input_m5',symbol='metal5_con',layer_id='gds:67:0',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint=subject.MINUS)
    current['c13_observations']=deepcopy(baseline['route_observations'])
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',
        net_ids=deepcopy(current['pin_observations'][subject.MINUS]['full_pin_net_ids'])))]
    record=dict(case=case,artifact_id='input_geometry',source_binding={'design_revision_id':'revision8'},dbu_um=.005,
        source_request_binding=deepcopy(baseline['request_binding']),plan={'native_queries':[q]},parent=c13)
    current['retained_route_observations']=subject.first.observe_route({'native_queries':subject._retained_route_queries(record)},
        current['native_contact_regions'],source_dbu_um=.005,native_dbu_um=.001)
    return baseline,current,record


@pytest.mark.parametrize('case',['positive','missing_via1'])
def test_complete_eleven_device_native_input_union_and_causal_control(case):
    baseline,current,record=native_pair(case);before=deepcopy((baseline,current,record))
    report=subject.assess_native(baseline,current,record)
    assert report['expected_topology_observed'],report
    assert report['input_minus_resistor_plus_same_saved_net'] is (case=='positive')
    assert (baseline,current,record)==before and report['device_count']==11
    assert all(report[k] is False for k in ('physical_qualified','rf_qualified','adopted','body_access_qualified','complete_matching_network_connected'))
    record['case']='missing_via1' if case=='positive' else 'positive'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['rlq','cq_short','r1_bypass','body','first','second','c13','base','parameter','missing_device',
    'duplicate_device','pin','query','query_polygon','query_net','prior_c13','prior_second','prior_first','retained_query',
    'retained_hole','retained_split','retained_wrong_net','emitter','output','layer','profile','attempt','artifact','revision','component','native_grid','source_grid','already_joined'])
def test_saved_assertion_cannot_hide_damage_behind_eleven_devices(mutation):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in current['assessment']['occurrence_matches']}
    def role(identity,name):return next(t for d in current['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    if mutation=='rlq':role('LS1_LQ','inductor_1')['net_id']=role('XS1_R1','rhigh_1')['net_id']
    elif mutation=='cq_short':role('XS1_CQ','mim_top')['net_id']=role('XS1_CQ','mim_btm')['net_id']
    elif mutation=='r1_bypass':role('XS1_R1','rhigh_2')['net_id']=role('XS1_R1','rhigh_1')['net_id']
    elif mutation=='body':role('XS1_npn13G3','S')['net_id']=role('XS1_R1','rhigh_1')['net_id']
    elif mutation=='first':role('XC_INT','mim_top')['net_id']='broken'
    elif mutation=='second':role('XC_INT','mim_btm')['net_id']='broken'
    elif mutation=='c13':role('XS2_C13','mim_btm')['net_id']='broken'
    elif mutation=='base':role('XS1_npn13G3','B')['net_id']='broken'
    elif mutation=='parameter':current['saved_inventory']['devices'][0]['parameters'][0]['value']=2.
    elif mutation=='missing_device':current['saved_inventory']['devices'].pop()
    elif mutation=='duplicate_device':current['saved_inventory']['devices'][-1]['id']=current['saved_inventory']['devices'][0]['id']
    elif mutation=='pin':current['pin_observations'][subject.MINUS]['full_pin_net_ids']=[]
    elif mutation=='query':current['route_observations']=[]
    elif mutation=='query_polygon':current['route_observations'][0]['query']['outer_um'][0][0]+=.005
    elif mutation=='query_net':current['route_observations'][0]['support']['net_ids']=['wrong']
    elif mutation.startswith('prior_'):current[{'prior_c13':'c13_observations','prior_first':'first_leg_observations','prior_second':'second_leg_observations'}[mutation]]=[]
    elif mutation=='retained_query':current['retained_route_observations']=[]
    elif mutation=='retained_hole':baseline['native_contact_regions'][0]['polygons'][0]['holes_dbu']=[[[50,50],[150,50],[150,150],[50,150]]]
    elif mutation=='retained_split':current['retained_route_observations'][0]['support']['net_ids'].append('foreign')
    elif mutation=='retained_wrong_net':current['retained_route_observations'][0]['support']['net_ids']=['foreign']
    elif mutation=='emitter':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif mutation=='output':current['output_observation']['source_terminal']['id']='changed'
    elif mutation=='layer':current['unavailable_conductor_symbols']=['metal5_con']
    elif mutation=='attempt':current['request_binding']['attempt_id']=baseline['request_binding']['attempt_id']
    elif mutation=='native_grid':current['request_binding']['dbu_um']=.005
    elif mutation=='source_grid':record['dbu_um']=.001
    elif mutation=='already_joined':
        target=baseline['pin_observations'][subject.RESISTOR]['full_pin_net_ids'][0]
        device=next(d for d in baseline['saved_inventory']['devices'] if d['id']==matches['XS1_CQ'])
        next(t for t in device['terminals'] if t['role']=='mim_btm')['net_id']=target
        baseline['pin_observations'][subject.MINUS]['full_pin_net_ids']=[target]
    else:current['request_binding'][{'profile':'profile_id','attempt':'attempt_id','artifact':'geometry_artifact_id','revision':'source_revision_id','component':'component_id'}[mutation]]='wrong'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


def admission_fixture(tmp_path,monkeypatch):
    """Low-level native/rule IO explicitly synthetic; real orchestration and witnesses."""
    source=tmp_path/'positive';readback=tmp_path/'readback';rules=tmp_path/'rules'
    for path in (source,readback,rules,rules/'deck'):path.mkdir(exist_ok=True)
    (source/subject.feedback.GDS).write_bytes(b'SYNTHETIC C13 locator only')
    for name in ('technology.json','versions.txt','execution.yaml'):(rules/name).write_text('synthetic',encoding='utf-8')
    witness=subject.base.reader._Witness();witness.tree(source)
    polygon=lambda name:dict(id=name,outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[])
    shapes=[polygon('metal'),polygon('c13.plus.stack.Via1.0'),polygon('c13.minus.stack.Via1.0')]
    actual={};done=[]
    for case in subject.feedback.CASES:
        path=source if case=='positive' else tmp_path/case;path.mkdir(exist_ok=True)
        native=tmp_path/('native_'+case);native.mkdir()
        cut=[] if case=='positive' else [shapes[1 if case=='missing_plus_via1' else 2]]
        record=dict(case=case,artifact_id=case,parent={},source_binding={'design_revision_id':'r8'},source_root=str(tmp_path),
            source_readback_root=str(tmp_path),source_artifact_id='second',source_request_binding={},pdk_source='synthetic',
            dbu_um=.005,top_cell=subject.base.source.TOP,
            plan=dict(new_polygons=deepcopy([s for s in shapes if s not in cut]),omitted_polygons=deepcopy(cut),parts=['same_positive_paths']))
        binding={key:case+'_'+key for key in ('request_id','attempt_id','nonce','geometry_artifact_id')}
        value=dict(source=record,observation=dict(native_root=str(native),source_root=str(path),request_binding=binding),
            summary=dict(case=case,expected_topology_observed=True,device_count=11))
        actual[str(native)]=value;done.append(deepcopy(value['summary']));yaml_io.write_yaml(readback/(case+'.yaml'),value)
    profile={'profile_id':'synthetic'}
    selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0,
        raw_refs={'execution':str(rules/'execution.yaml')})
    plan=dict(job_dir=str(rules),source_layout=str(source/subject.feedback.GDS),top_cell=subject.base.source.TOP,
        rule_set='main_core',scope='rfic_component',profile=profile,
        source_binding=dict(design_revision_id='r8',artifact_id='positive',component_id='pa_ch_00'),
        source_deck=str(rules/'deck'),source_technology=str(rules/'technology.json'),source_versions=str(rules/'versions.txt'))
    yaml_io.write_yaml(rules/'process-rule-plan.yaml',plan);yaml_io.write_yaml(rules/'process-rule-result.yaml',selected)
    yaml_io.write_yaml(readback/'summary.yaml',dict(cases=done,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False))
    calls=[]
    def inspect(native,path):calls.append((native,path));return deepcopy(actual[str(native)])
    owner=SimpleNamespace(_witness=witness,_profile=profile,inspect_native=inspect,check=witness.current)
    monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:deepcopy(selected))
    return owner,source,readback,rules,actual,calls


def test_requires_three_fresh_c13_cases_and_exact_selected_rule(tmp_path,monkeypatch):
    owner,source,readback,_,_,calls=admission_fixture(tmp_path,monkeypatch)
    positive,records=subject._admit_feedback(owner,source,readback)
    assert len(calls)==3 and [r['case'] for r in records]==list(subject.feedback.CASES)
    assert positive['source']['artifact_id']=='positive'


@pytest.mark.parametrize('mutation',['missing_plus','missing_minus','forged_case','false_native','same_nonce','foreign_parent',
    'cut','parts','wrong_source','wrong_profile','failed_rule','forged_summary','source_mutates'])
def test_future_c13_proof_cannot_be_inferred_or_substituted(tmp_path,monkeypatch,mutation):
    owner,source,readback,rules,actual,_=admission_fixture(tmp_path,monkeypatch)
    path=readback/'missing_minus_via1.yaml'
    if mutation.startswith('missing_'):(readback/('missing_'+mutation.split('_')[1]+'_via1.yaml')).unlink()
    elif mutation=='forged_case':
        value=yaml_io.read_yaml(path);value['summary']['extra_claim']=True;yaml_io.write_yaml(path,value,overwrite=True)
    elif mutation in ('false_native','same_nonce','foreign_parent','cut','parts'):
        value=actual[str(tmp_path/'native_missing_minus_via1')]
        if mutation=='false_native':value['summary']['expected_topology_observed']=False
        elif mutation=='same_nonce':value['observation']['request_binding']['nonce']='positive_nonce'
        elif mutation=='foreign_parent':value['source']['parent']={'different':True}
        elif mutation=='cut':value['source']['plan']['omitted_polygons'][0]['outer_um'][0][0]+=.005
        else:value['source']['plan']['parts']=['different_route']
        yaml_io.write_yaml(path,value,overwrite=True)
    elif mutation in ('wrong_source','wrong_profile'):
        value=yaml_io.read_yaml(rules/'process-rule-plan.yaml')
        if mutation=='wrong_source':value['source_layout']=str(path)
        else:value['profile']={'profile_id':'other'}
        yaml_io.write_yaml(rules/'process-rule-plan.yaml',value,overwrite=True)
    elif mutation=='failed_rule':monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:{'rule_status':'VIOLATIONS'})
    elif mutation=='forged_summary':
        value=yaml_io.read_yaml(readback/'summary.yaml');value['cases'][0]['device_count']=12
        yaml_io.write_yaml(readback/'summary.yaml',value,overwrite=True)
    else:
        inspect=owner.inspect_native
        def changed(*args):
            value=inspect(*args);(source/subject.feedback.GDS).write_bytes(b'x'*len(b'SYNTHETIC C13 locator only'));return value
        owner.inspect_native=changed
    with pytest.raises((ValueError,FileNotFoundError)):subject._admit_feedback(owner,source,readback)


def writer(tmp_path,monkeypatch):
    import pya
    source=tmp_path/'c13';source.mkdir();readback=tmp_path/'saved';readback.mkdir()
    (source/'intended.sp').write_bytes(b'* synthetic exact circuit\n')
    witness=subject.base.reader._Witness();witness.tree(source);witness.tree(readback)
    op=object.__new__(subject._Operation);op._owner=SimpleNamespace(check=witness.current)
    op._source=source;op._readback=readback;op._witness=witness;op._closed=False;op._identities={};op._profile={}
    def render(*,artifact_id,case):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP);old=kl.create_cell('old')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        old.shapes(kl.layer(8,0)).insert(polygon);old.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(old.cell_index(),pya.Trans(200,300)))
        return dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact_id,case=case,
            source_root=str(source),source_readback_root=str(readback),plan={'status':'screened_input_matching_access'}),kl,top
    monkeypatch.setattr(op,'_render',render);return op,source


@pytest.mark.parametrize('mutation',['mask','text','hierarchy','circuit','source_bytes','source_member','case'])
def test_published_source_reopen_preserves_exact_masks_texts_circuit_and_lifetime(tmp_path,monkeypatch,mutation):
    import pya
    op,source=writer(tmp_path,monkeypatch);out=tmp_path/'new';record=op.build(out,artifact_id='new')
    assert op.verify(out)==record
    if mutation in ('mask','text','hierarchy'):
        kl=pya.Layout();kl.read(str(out/subject.GDS));old=kl.cell('old')
        if mutation=='mask':old.shapes(kl.layer(8,0)).clear();old.shapes(kl.layer(8,0)).insert(pya.Box(0,0,100,100))
        elif mutation=='text':old.shapes(kl.layer(8,25)).clear()
        else:next(kl.cell(subject.base.source.TOP).each_inst()).trans=pya.Trans(201,300)
        kl.write(str(out/subject.GDS))
    elif mutation=='circuit':(out/'intended.sp').write_bytes(b'changed')
    elif mutation=='source_bytes':(source/'intended.sp').write_bytes(b'x'*len((source/'intended.sp').read_bytes()))
    elif mutation=='source_member':(source/'new_member').write_text('unadmitted',encoding='utf-8')
    else:record['case']='missing_via1';yaml_io.write_yaml(out/subject.FILE,record,overwrite=True)
    with pytest.raises(ValueError):op.verify(out)


def test_no_future_c13_means_no_publication(tmp_path):
    with pytest.raises(FileNotFoundError):subject.build(tmp_path/'absent',tmp_path/'saved',tmp_path/'out',artifact_id='new')
    assert not (tmp_path/'out').exists()


def test_foreign_profile_and_cancel_invalidate_private_operation(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch);out=tmp_path/'new';op.build(out,artifact_id='new')
    with pytest.raises(ValueError,match='exact admitted native profile'):op.prepare_native(out,tmp_path/'native',profile={'profile_id':'other'})
    assert not (tmp_path/'native').exists() and op._closed
    with pytest.raises(ValueError,match='closed'):op.verify(out)


def test_cancel_before_publication_cannot_be_reused(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch)
    def stop():raise KeyboardInterrupt('synthetic cancellation')
    op._owner.check=stop
    with pytest.raises(KeyboardInterrupt):op.build(tmp_path/'new',artifact_id='new')
    assert not (tmp_path/'new').exists() and op._closed
    op._owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):op.verify(tmp_path/'new')


def test_one_c13_operation_uses_captured_parent_and_closes(tmp_path,monkeypatch):
    source=tmp_path/'c13';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    parent=tmp_path/'second';parent.mkdir();parent_saved=tmp_path/'second_saved';parent_saved.mkdir()
    yaml_io.write_yaml(source/subject.feedback.FILE,dict(schema=subject.feedback.SCHEMA,version=subject.feedback.VERSION,
        case='positive',source_root=str(parent),source_readback_root=str(parent_saved)))
    witness=subject.base.reader._Witness();calls=[];closed=[];callback=lambda:False
    owner=SimpleNamespace(_witness=witness)
    @contextmanager
    def parent_operation(*args,**kwargs):
        calls.append((args,kwargs))
        try:yield owner
        finally:closed.append(True)
    class LocalOperation:
        def __init__(self,actual_owner,actual_source,actual_saved):
            assert actual_owner is owner and actual_source==source and actual_saved==saved
            self._closed=False;self._identities={}
        def check(self):
            if self._closed:raise ValueError('closed')
            witness.current()
    monkeypatch.setattr(subject.feedback,'_operation',parent_operation);monkeypatch.setattr(subject,'_Operation',LocalOperation)
    with subject._operation(source,saved,cancelled=callback) as op:op.check()
    assert calls==[((str(parent),str(parent_saved)),{'cancelled':callback})] and closed==[True] and op._closed
    with pytest.raises(ValueError,match='closed'):op.check()
