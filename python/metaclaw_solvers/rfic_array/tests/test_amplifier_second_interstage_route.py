"""Synthetic boundaries are independent of actual first02 native qualification."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_second_interstage_route as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_interstage_route as prior


def geometry():
    import pya
    matching,scene,stack,rule=prior.geometry();dbu=.005
    def pin(identity,layer,role,net,box):
        region=pya.Region(pya.Box(*[round(v/dbu) for v in box]))
        scene['flattened_shapes']+=subject.assembly._shape(identity,rule['masks'][layer],region,dbu)
        matching['current_primitives']['terminals'].append(dict(id=identity,device_id=identity.rsplit('.',1)[0],
            terminal=identity.rsplit('.',1)[1],layer=layer,gds_layer=int(rule['masks'][layer].split(':')[1]),datatype=2,
            physical_layer_id='process:'+layer,polygon_um=subject.base._polygons(region,dbu)[0]['outer_um'],
            anchor_um=[(box[0]+box[2])/2,(box[1]+box[3])/2],circuit_binding=dict(pin=role,net=net)))
    pin(subject.RESISTOR,'Metal1','1','S2_MATCH',[60.,35.,62.,35.4])
    pin(subject.BASE_RESISTOR,'Metal1','2','S2_BASE',[65.,39.,67.,39.4])
    pin(subject.BASE_TRANSISTOR,'Metal1','b','S2_BASE',[66.,39.,68.,39.4])
    pin('pa_ch_00.XS2_C13.PLUS','TopMetal1','PLUS','S2_MATCH',[60.,48.,63.,51.])
    pin('pa_ch_00.XS2_C13.MINUS','Metal5','MINUS','S2_BASE',[59.5,47.5,63.5,51.5])
    matching['topology']['leaves'].append(dict(id='XS2_R1',terminals=['S2_MATCH','S2_BASE','S2_SUBSTRATE']))
    proposal=subject.first.plan(scene,matching,stack,rule=rule)
    assert proposal['status']=='screened_first_interstage_access',proposal
    scene['flattened_shapes']+=deepcopy(proposal['new_polygons'])
    parent=dict(schema=subject.first.SCHEMA,version=subject.first.VERSION,case='positive',
        plan=proposal,parent=matching,dbu_um=dbu)
    return parent,scene,stack,rule


def test_second_edge_and_its_cut_preserve_first_leg_base_and_unconnected_c13():
    parent,scene,stack,rule=geometry();before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    gap=subject.plan(scene,parent,stack,rule=rule,case='missing_via1')
    assert positive['status']=='screened_second_interstage_access',positive
    assert gap['status']=='screened_second_interstage_access',gap
    assert (parent,scene)==before
    assert positive['stack_center_um']==gap['stack_center_um']
    assert gap['new_polygons']==[p for p in positive['new_polygons'] if not p['id'].startswith('second_interstage.stack.Via1.')]
    assert len([p for p in positive['new_polygons'] if p['id'].startswith('second_interstage.stack.Via1.')])==1
    assert {q['expected_endpoint'] for q in positive['native_queries']}=={subject.MINUS}
    assert {q['expected_endpoint'] for q in gap['native_queries']}=={subject.MINUS,subject.RESISTOR}
    assert positive['minus_access']['source_terminal']['id']==subject.MINUS
    assert positive['complete_matching_network_connected'] is False


@pytest.mark.parametrize('change',['wrong_role','wrong_layer','wrong_device','wrong_net','wrong_circuit',
    'duplicate_pin','source_hole','foreign_m5','foreign_cut','lost_first_leg','lost_base','changed_grid','unknown_case'])
def test_plan_never_relabels_or_waives_original_faces(change):
    parent,scene,stack,rule=geometry();pins=parent['parent']['current_primitives']['terminals']
    cap=next(p for p in pins if p['id']==subject.MINUS)
    if change=='wrong_role':cap['circuit_binding']['pin']='PLUS'
    elif change=='wrong_layer':cap['gds_layer']=126
    elif change=='wrong_device':cap['device_id']='pa_ch_00.XS2_C12'
    elif change=='wrong_net':cap['circuit_binding']['net']='S2_BASE'
    elif change=='wrong_circuit':parent['parent']['topology']['leaves'][-1]['terminals'][0]='S2_LIN'
    elif change=='duplicate_pin':pins.append(deepcopy(cap))
    elif change=='changed_grid':scene['source']['precision_m']*=2
    elif change=='source_hole':
        shape=next(p for p in scene['flattened_shapes'] if p['id'].startswith(subject.MINUS+'.'))
        shape['holes_um']=[[[41.,6.],[42.,6.],[42.,7.],[41.,7.]]]
    elif change=='lost_first_leg':scene['flattened_shapes']=[p for p in scene['flattened_shapes'] if not p['id'].startswith('interstage.stack.Via1.')]
    elif change=='lost_base':
        pin=next(p for p in pins if p['id']==subject.BASE_TRANSISTOR)
        for point in pin['polygon_um']:point[1]+=2
        pin['anchor_um'][1]+=2
    elif change in ('foreign_m5','foreign_cut'):
        import pya
        mask=rule['masks']['Metal5' if change=='foreign_m5' else 'Via4']
        scene['flattened_shapes']+=subject.assembly._shape('foreign',mask,pya.Region(pya.Box(0,0,16000,12000)),.005)
    try:value=subject.plan(scene,parent,stack,rule=rule,case='future' if change=='unknown_case' else 'positive')
    except ValueError:return
    assert value['status']=='blocked' and value['native_queries']==[],value


def native_pair(case='positive'):
    _,baseline,first_record=prior.native_pair('positive')
    matches={p['source_occurrence_id']:p['native_device_ids'][0] for p in baseline['assessment']['occurrence_matches']}
    def role(report,identity,name):
        return next(t for d in report['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    base_net=role(baseline,'XS2_npn13G3','B')['net_id']
    role(baseline,'XS2_R1','rhigh_2')['net_id']=base_net
    for pin,ident,name in ((subject.RESISTOR,'XS2_R1','rhigh_1'),(subject.BASE_RESISTOR,'XS2_R1','rhigh_2'),
        (subject.BASE_TRANSISTOR,'XS2_npn13G3','B'),('pa_ch_00.XS2_C13.PLUS','XS2_C13','mim_top'),
        ('pa_ch_00.LS2_LQ.LA','LS2_LQ','inductor_1')):
        baseline['pin_observations'][pin]=dict(full_pin_net_ids=[role(baseline,ident,name)['net_id']])
    current=deepcopy(baseline);current['request_binding'].update(request_id='second_request',attempt_id='second_attempt',nonce='second_nonce',geometry_artifact_id='second_geometry')
    if case=='positive':
        old=role(current,'XS2_R1','rhigh_1')['net_id'];new=role(current,'XC_INT','mim_btm')['net_id']
        for d in current['saved_inventory']['devices']:
            for t in d['terminals']:
                if t['net_id']==old:t['net_id']=new
        current['pin_observations'][subject.RESISTOR]['full_pin_net_ids']=[new]
    q=dict(id='second_m5',symbol='metal5_con',layer_id='gds:67:0',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint=subject.MINUS)
    current['first_leg_observations']=deepcopy(baseline['route_observations'])
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=deepcopy(current['pin_observations'][subject.MINUS]['full_pin_net_ids'])))]
    record=dict(case=case,artifact_id='second_geometry',source_binding={'design_revision_id':'revision8'},
        source_request_binding=deepcopy(baseline['request_binding']),plan={'native_queries':[q]},parent={'plan':first_record['plan']})
    return baseline,current,record


@pytest.mark.parametrize('case',['positive','missing_via1'])
def test_independent_eleven_device_second_leg_and_causal_cut(case):
    baseline,current,record=native_pair(case);before=deepcopy((baseline,current,record))
    report=subject.assess_native(baseline,current,record)
    assert report['expected_topology_observed'],report
    assert report['interstage_minus_resistor_plus_same_saved_net'] is (case=='positive')
    assert (baseline,current,record)==before
    assert report['device_count']==11
    assert all(report[k] is False for k in ('physical_qualified','rf_qualified','adopted','body_access_qualified','complete_matching_network_connected'))
    record['case']='missing_via1' if case=='positive' else 'positive'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('change',['body','c13','rlq','first_leg','base_route','parameter','count','duplicate_device',
    'pin','prior_query','prior_polygon','prior_net','new_query','new_net','unknown_layer','emitter','output',
    'old_attempt','old_artifact','wrong_profile','wrong_grid','wrong_revision','wrong_component'])
def test_saved_association_does_not_promote_count_or_hide_foreign_union(change):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    devices=current['saved_inventory']['devices'];matches={r['source_occurrence_id']:r['native_device_ids'][0] for r in current['assessment']['occurrence_matches']}
    def role(identity,name):return next(t for d in devices if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    if change=='body':role('XS2_npn13G3','S')['net_id']=role('XS1_npn13G3','S')['net_id']
    elif change=='c13':role('XS2_C13','mim_top')['net_id']=role('XC_INT','mim_btm')['net_id']
    elif change=='rlq':role('LS2_LQ','inductor_1')['net_id']=role('XC_INT','mim_btm')['net_id']
    elif change=='first_leg':role('XC_INT','mim_top')['net_id']='lost_first_leg'
    elif change=='base_route':role('XS2_R1','rhigh_2')['net_id']='lost_base'
    elif change=='parameter':devices[0]['parameters'][0]['value']=2.
    elif change=='count':devices.pop()
    elif change=='duplicate_device':devices[-1]['id']=devices[0]['id']
    elif change=='pin':current['pin_observations'][subject.RESISTOR]['full_pin_net_ids']=[]
    elif change=='prior_query':current['first_leg_observations']=[]
    elif change=='prior_polygon':current['first_leg_observations'][0]['query']['outer_um'][0][0]+=.005
    elif change=='prior_net':current['first_leg_observations'][0]['support']['net_ids']=['wrong']
    elif change=='new_query':current['route_observations']=[]
    elif change=='new_net':current['route_observations'][0]['support']['net_ids']=['wrong']
    elif change=='unknown_layer':current['unavailable_conductor_symbols']=['metal5_con']
    elif change=='emitter':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif change=='output':current['output_observation']['source_terminal']['id']='different_face'
    elif change=='old_attempt':current['request_binding']['attempt_id']=baseline['request_binding']['attempt_id']
    elif change=='old_artifact':current['request_binding']['geometry_artifact_id']=baseline['request_binding']['geometry_artifact_id']
    elif change=='wrong_profile':current['request_binding']['profile_id']='other'
    elif change=='wrong_grid':current['request_binding']['dbu_um']=.001
    elif change=='wrong_revision':current['request_binding']['source_revision_id']='revision9'
    else:current['request_binding']['component_id']='other'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['hole','one_dbu_gap','layer','net_split'])
def test_actual_full_polygon_query_rejects_partial_or_ambiguous_native_support(mutation):
    q=dict(symbol='metal5_con',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[])
    regions=[dict(native_layer_symbol='metal5_con',net_id='n',polygons=[dict(outer_dbu=[[0,0],[200,0],[200,200],[0,200]],holes_dbu=[])])]
    def query():return subject.first.observe_route({'native_queries':[q]},regions,source_dbu_um=.005,native_dbu_um=.005)[0]['support']
    assert query()['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
    if mutation=='hole':regions[0]['polygons'][0]['holes_dbu']=[[[50,50],[150,50],[150,150],[50,150]]]
    elif mutation=='one_dbu_gap':regions[0]['polygons'][0]['outer_dbu'][1:3]=[[199,0],[199,200]]
    elif mutation=='layer':regions[0]['native_layer_symbol']='topmetal1_con'
    else:regions.append(dict(regions[0],net_id='foreign'))
    assert query()['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'


def admitted_first_fixture(tmp_path,monkeypatch):
    """Isolate admission orchestration; native and rule calls are explicit mocks."""
    source=tmp_path/'positive';control=tmp_path/'control';readback=tmp_path/'readback';rules=tmp_path/'rules'
    for p in (source,control,readback,rules,rules/'deck'):p.mkdir(exist_ok=True)
    for name in ('technology.json','versions.txt'):(rules/name).write_text('synthetic',encoding='utf-8')
    (source/subject.first.GDS).write_bytes(b'synthetic GDS locator only')
    witness=subject.base.reader._Witness();witness.tree(source)
    cut=dict(id='interstage.stack.Via1.0',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[])
    metal=dict(id='retained',outer_um=[[2.,0.],[3.,0.],[3.,1.],[2.,1.]],holes_um=[])
    actual={};done=[]
    for case,path in (('positive',source),('missing_via1',control)):
        record=dict(parent={},source_binding=dict(design_revision_id='r8'),source_root=str(tmp_path),
            source_readback_root=str(tmp_path),source_artifact_id='matching',source_request_binding={},pdk_source='synthetic',dbu_um=.005,
            top_cell=subject.base.source.TOP,case=case,artifact_id=case,
            plan=dict(new_polygons=deepcopy([metal,cut] if case=='positive' else [metal]),omitted_polygon=None if case=='positive' else [{k:deepcopy(cut[k]) for k in ('outer_um','holes_um')}]))
        binding={key:case+'_'+key for key in ('request_id','attempt_id','nonce','geometry_artifact_id')}
        native=tmp_path/('native_'+case);native.mkdir()
        report=dict(source=record,observation=dict(native_root=str(native),source_root=str(path),request_binding=binding),
            summary=dict(case=case,expected_topology_observed=True,device_count=11))
        actual[str(native)]=report;yaml_io.write_yaml(readback/(case+'.yaml'),report);done.append(deepcopy(report['summary']))
    selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0,
        raw_refs={'execution':str(rules/'execution.yaml')})
    (rules/'execution.yaml').write_text('synthetic mocked execution',encoding='utf-8')
    profile={'profile_id':'synthetic'}
    plan=dict(job_dir=str(rules),source_layout=str(source/subject.first.GDS),top_cell=subject.base.source.TOP,
        rule_set='main_core',scope='rfic_component',profile=profile,source_binding=dict(design_revision_id='r8',artifact_id='positive',component_id='pa_ch_00'),
        source_deck=str(rules/'deck'),source_technology=str(rules/'technology.json'),source_versions=str(rules/'versions.txt'))
    yaml_io.write_yaml(rules/'process-rule-plan.yaml',plan);yaml_io.write_yaml(rules/'process-rule-result.yaml',selected)
    summary=dict(cases=done,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False)
    yaml_io.write_yaml(readback/'summary.yaml',summary);calls=[]
    def inspect(native,candidate):calls.append((native,candidate));return deepcopy(actual[str(native)])
    owner=SimpleNamespace(_admitted=(None,None,None,witness),inspect_native=inspect,parent=lambda:{'profile':profile},check=witness.current)
    monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:deepcopy(selected))
    return owner,source,readback,rules,actual,calls


def test_first_leg_admission_replays_both_actual_calls_and_exact_selected_result(tmp_path,monkeypatch):
    owner,source,readback,_,_,calls=admitted_first_fixture(tmp_path,monkeypatch)
    positive,records=subject._admit_first(owner,source,readback)
    assert len(calls)==2 and [r['case'] for r in records]==['positive','missing_via1']
    assert positive['source']['artifact_id']=='positive'


@pytest.mark.parametrize('change',['missing_control','forged_control','not_observed','duplicate_attempt','different_parent',
    'cut_geometry','bad_rule_source','bad_rule_profile','failed_rules','forged_summary','source_mutates_during_read'])
def test_first_leg_missing_stale_or_unmatched_evidence_refused(tmp_path,monkeypatch,change):
    owner,source,readback,rules,actual,calls=admitted_first_fixture(tmp_path,monkeypatch)
    control=readback/'missing_via1.yaml'
    if change=='missing_control':control.unlink()
    elif change=='forged_control':
        row=yaml_io.read_yaml(control);row['summary']['device_count']=12;yaml_io.write_yaml(control,row,overwrite=True)
    elif change in ('not_observed','duplicate_attempt','different_parent','cut_geometry'):
        row=actual[str(tmp_path/'native_missing_via1')]
        if change=='not_observed':row['summary']['expected_topology_observed']=False
        elif change=='duplicate_attempt':row['observation']['request_binding']['attempt_id']='positive_attempt_id'
        elif change=='different_parent':row['source']['parent']={'unrelated':True}
        else:row['source']['plan']['new_polygons'][0]['outer_um'][0][0]+=.005
        yaml_io.write_yaml(control,row,overwrite=True)
    elif change in ('bad_rule_source','bad_rule_profile'):
        row=yaml_io.read_yaml(rules/'process-rule-plan.yaml')
        if change=='bad_rule_source':row['source_layout']=str(control)
        else:row['profile']={'profile_id':'different'}
        yaml_io.write_yaml(rules/'process-rule-plan.yaml',row,overwrite=True)
    elif change=='failed_rules':monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:{'rule_status':'VIOLATIONS'})
    elif change=='forged_summary':
        row=yaml_io.read_yaml(readback/'summary.yaml');row['cases'][0]['device_count']=12;yaml_io.write_yaml(readback/'summary.yaml',row,overwrite=True)
    else:
        original=owner.inspect_native
        def mutate(*args):
            value=original(*args);(source/subject.first.GDS).write_bytes(b'x'*len(b'synthetic GDS locator only'));return value
        owner.inspect_native=mutate
    with pytest.raises((ValueError,FileNotFoundError)):subject._admit_first(owner,source,readback)


def writer_operation(tmp_path,monkeypatch):
    import pya
    source=tmp_path/'first';source.mkdir();readback=tmp_path/'readback';readback.mkdir()
    (source/'intended.sp').write_bytes(b'* synthetic exact original circuit\n')
    witness=subject.base.reader._Witness();witness.tree(source);witness.tree(readback)
    owner=SimpleNamespace(check=witness.current)
    op=object.__new__(subject._Operation);op._owner=owner;op._source=source;op._readback=readback
    op._closed=False;op._identities={};op._witness=witness;op._profile={'profile_id':'synthetic'}
    def render(*,artifact_id,case):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP);cell=kl.create_cell('original')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        cell.shapes(kl.layer(8,0)).insert(polygon);cell.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(200,300)))
        return dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact_id,case=case,
            source_root=str(source),source_readback_root=str(readback),plan={'status':'screened_second_interstage_access'}),kl,top
    monkeypatch.setattr(op,'_render',render)
    return op,source


@pytest.mark.parametrize('change',['hole','text','transform','extra_mask','circuit','record','source_bytes','source_member'])
def test_public_writer_reopen_keeps_all_masks_circuit_and_operation_lifetime(tmp_path,monkeypatch,change):
    import pya
    op,source=writer_operation(tmp_path,monkeypatch);out=tmp_path/'new'
    record=op.build(out,artifact_id='fresh',case='positive');assert op.verify(out)==record
    if change in ('hole','text','transform','extra_mask'):
        kl=pya.Layout();kl.read(str(out/subject.GDS));cell=kl.cell('original')
        if change=='hole':cell.shapes(kl.layer(8,0)).clear();cell.shapes(kl.layer(8,0)).insert(pya.Box(0,0,100,100))
        elif change=='text':cell.shapes(kl.layer(8,25)).clear();cell.shapes(kl.layer(8,25)).insert(pya.Text('CHANGED',pya.Trans()))
        elif change=='transform':next(kl.cell(subject.base.source.TOP).each_inst()).trans=pya.Trans(201,300)
        else:cell.shapes(kl.layer(10,0)).insert(pya.Box(0,0,10,10))
        kl.write(str(out/subject.GDS))
    elif change=='circuit':(out/'intended.sp').write_bytes(b'* changed circuit\n')
    elif change=='record':record['case']='missing_via1';yaml_io.write_yaml(out/subject.FILE,record,overwrite=True)
    elif change=='source_bytes':(source/'intended.sp').write_bytes(b'x'*len((source/'intended.sp').read_bytes()))
    else:(source/'new_member').write_text('new',encoding='utf-8')
    with pytest.raises(ValueError):op.verify(out)


def test_missing_first_saved_proof_cannot_publish(tmp_path):
    with pytest.raises(FileNotFoundError):subject.build(tmp_path/'absent',tmp_path/'readback',tmp_path/'out',artifact_id='new')
    assert not (tmp_path/'out').exists()


def test_prepare_rejects_other_profile_and_closes_operation(tmp_path,monkeypatch):
    op,_=writer_operation(tmp_path,monkeypatch);out=tmp_path/'new'
    op.build(out,artifact_id='fresh')
    with pytest.raises(ValueError,match='exact admitted native profile'):
        op.prepare_native(out,tmp_path/'native',profile={'profile_id':'other'})
    assert not (tmp_path/'native').exists()
    with pytest.raises(ValueError,match='closed'):op.verify(out)


@pytest.mark.parametrize('failure',['cancel','currentness'])
def test_admitted_operation_failure_prevents_publication_and_reuse(tmp_path,monkeypatch,failure):
    op,_=writer_operation(tmp_path,monkeypatch)
    def stop():
        if failure=='cancel':raise KeyboardInterrupt('synthetic user cancellation')
        raise ValueError('synthetic source changed')
    op._owner.check=stop
    with pytest.raises(KeyboardInterrupt if failure=='cancel' else ValueError):
        op.build(tmp_path/'unpublished',artifact_id='fresh')
    assert not (tmp_path/'unpublished').exists()
    assert op._closed
    op._owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):op.verify(tmp_path/'unpublished')


def test_context_opens_one_exact_parent_and_closes_all_authority(tmp_path,monkeypatch):
    source=tmp_path/'first';source.mkdir();readback=tmp_path/'saved03';readback.mkdir()
    source_parent=tmp_path/'matching';source_parent.mkdir()
    parent_readback=tmp_path/'matching_saved';parent_readback.mkdir()
    yaml_io.write_yaml(source/subject.first.FILE,dict(schema=subject.first.SCHEMA,version=subject.first.VERSION,
        case='positive',source_root=str(source_parent),source_readback_root=str(parent_readback)))
    witness=subject.base.reader._Witness();calls=[];closed=[];marker=lambda:False
    owner=SimpleNamespace(_admitted=(None,None,None,witness))
    @contextmanager
    def parent_operation(*args,**kwargs):
        calls.append((args,kwargs))
        try:yield owner
        finally:closed.append(True)
    class LocalOperation:
        def __init__(self,actual_owner,actual_source,actual_readback):
            assert actual_owner is owner and actual_source==source and actual_readback==readback
            self._closed=False;self._identities={}
        def check(self):
            if self._closed:raise ValueError('closed')
            witness.current()
    monkeypatch.setattr(subject.first,'_operation',parent_operation)
    monkeypatch.setattr(subject,'_Operation',LocalOperation)
    with subject._operation(source,readback,cancelled=marker) as op:op.check()
    assert calls==[((str(source_parent),str(parent_readback)),{'cancelled':marker})]
    assert closed==[True] and op._closed
    with pytest.raises(ValueError,match='closed'):op.check()
