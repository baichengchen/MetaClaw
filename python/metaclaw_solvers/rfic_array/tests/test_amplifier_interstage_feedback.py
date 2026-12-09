"""Independent synthetic C13 edge/control boundaries; no native qualification."""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_interstage_feedback as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_second_interstage_route as prior


@pytest.fixture(scope='module')
def geometry_template():
    parent,scene,stack,rule=prior.geometry()
    matching=parent['parent']
    matching['topology']['leaves'].append(dict(id='XS2_C13',terminals=['S2_MATCH','S2_BASE']))
    matching['current_primitives']['occurrences'].append(dict(id='XS2_C13',
        source_bbox_dbu=[11900,9500,12700,10300],translation_dbu=[0,0]))
    planned=subject.second.plan(scene,parent,stack,rule=rule)
    assert planned['status']=='screened_second_interstage_access',planned
    scene['flattened_shapes']+=deepcopy(planned['new_polygons'])
    record=dict(schema=subject.second.SCHEMA,version=subject.second.VERSION,case='positive',
        parent=parent,plan=planned,dbu_um=.005)
    return record,scene,stack,rule


@pytest.fixture
def geometry(geometry_template):return deepcopy(geometry_template)


@pytest.mark.parametrize('case',subject.CASES)
def test_both_c13_edges_and_each_cut_keep_other_branch_and_prior_routes(geometry,case):
    parent,scene,stack,rule=geometry;before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    result=subject.plan(scene,parent,stack,rule=rule,case=case)
    assert positive['status']==result['status']=='screened_c13_branches',(positive,result)
    assert result['parts']==positive['parts'] and (parent,scene)==before
    if case=='positive':assert result['omitted_polygons']==[]
    else:
        branch='plus' if case=='missing_plus_via1' else 'minus'
        prefix='c13.'+branch+'.stack.Via1.'
        cut=[p for p in positive['new_polygons'] if p['id'].startswith(prefix)]
        assert len(cut)==1 and result['omitted_polygons']==cut
        assert result['new_polygons']==[p for p in positive['new_polygons'] if not p['id'].startswith(prefix)]
    assert all(p['id'].startswith(('c13.plus.','c13.minus.')) for p in result['new_polygons'])
    assert {q['expected_endpoint'] for q in result['native_queries']}<=set((subject.PLUS,subject.MINUS,subject.MATCH,subject.BASE))
    assert result['physical_qualified'] is result['rf_qualified'] is result['complete_matching_network_connected'] is False


@pytest.mark.parametrize('mutation',['role','plate_net','layer','device','r1_bypass','circuit','duplicate','hole',
    'lost_first_leg','lost_second_leg','lost_base','foreign_metal','foreign_cut','grid','case'])
def test_source_faces_and_hard_geometry_gates_cannot_be_waived(geometry,mutation):
    parent,scene,stack,rule=geometry;matching=parent['parent']['parent'];pins=matching['current_primitives']['terminals']
    pin=next(p for p in pins if p['id']==subject.MINUS)
    if mutation=='role':pin['circuit_binding']['pin']='PLUS'
    elif mutation=='plate_net':pin['circuit_binding']['net']='S2_MATCH'
    elif mutation=='layer':pin['gds_layer']=126
    elif mutation=='device':pin['device_id']='pa_ch_00.XC_INT'
    elif mutation=='r1_bypass':next(p for p in pins if p['id']==subject.MATCH)['circuit_binding']['net']='S2_LIN'
    elif mutation=='circuit':matching['topology']['leaves'][-1]['terminals'][1]='S2_MATCH'
    elif mutation=='duplicate':pins.append(deepcopy(pin))
    elif mutation=='hole':
        shape=next(p for p in scene['flattened_shapes'] if p['id'].startswith(subject.MINUS+'.'))
        shape['holes_um']=[[[60.,48.],[61.,48.],[61.,49.],[60.,49.]]]
    elif mutation in ('lost_first_leg','lost_second_leg'):
        prefix='interstage.stack.Via1.' if mutation=='lost_first_leg' else 'second_interstage.stack.Via1.'
        scene['flattened_shapes']=[p for p in scene['flattened_shapes'] if not p['id'].startswith(prefix)]
    elif mutation=='lost_base':
        p=next(p for p in pins if p['id']==subject.second.BASE_TRANSISTOR)
        for xy in p['polygon_um']:xy[1]+=2.
        p['anchor_um'][1]+=2.
    elif mutation=='grid':scene['source']['precision_m']*=2
    elif mutation in ('foreign_metal','foreign_cut'):
        import pya
        layer='Metal5' if mutation=='foreign_metal' else 'Via4'
        scene['flattened_shapes']+=subject.assembly._shape('foreign',rule['masks'][layer],pya.Region(pya.Box(0,0,16000,12000)),.005)
    try:result=subject.plan(scene,parent,stack,rule=rule,case='unknown' if mutation=='case' else 'positive')
    except ValueError:return
    assert result['status']=='blocked' and not result['new_polygons'] and not result['native_queries']


def native_pair(case='positive'):
    _,baseline,second_record=prior.native_pair('positive')
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in baseline['assessment']['occurrence_matches']}
    def role(report,identity,name):
        return next(t for d in report['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    baseline['pin_observations'][subject.MINUS]=dict(full_pin_net_ids=[role(baseline,'XS2_C13','mim_btm')['net_id']])
    current=deepcopy(baseline);current['request_binding'].update(request_id='c13_request',attempt_id='c13_attempt',nonce='c13_nonce',geometry_artifact_id='c13_geometry')
    for branch,pin,target,caprole in (('plus',subject.PLUS,subject.MATCH,'mim_top'),('minus',subject.MINUS,subject.BASE,'mim_btm')):
        if case!='missing_'+branch+'_via1':
            target_net=current['pin_observations'][target]['full_pin_net_ids'][0]
            role(current,'XS2_C13',caprole)['net_id']=target_net
            current['pin_observations'][pin]['full_pin_net_ids']=[target_net]
    queries=[]
    for name,pin,symbol in (('plus',subject.PLUS,'topmetal1_con'),('minus',subject.MINUS,'metal5_con')):
        queries.append(dict(id='c13.'+name,symbol=symbol,layer_id='gds:126:0' if name=='plus' else 'gds:67:0',
            outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint=pin))
    current['second_leg_observations']=deepcopy(baseline['route_observations'])
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',
        net_ids=deepcopy(current['pin_observations'][q['expected_endpoint']]['full_pin_net_ids']))) for q in queries]
    record=dict(case=case,artifact_id='c13_geometry',source_binding={'design_revision_id':'revision8'},
        source_request_binding=deepcopy(baseline['request_binding']),plan={'native_queries':queries},
        parent={'plan':second_record['plan'],'parent':second_record['parent']})
    return baseline,current,record


@pytest.mark.parametrize('case',subject.CASES)
def test_four_terminal_native_oracle_requires_only_two_declared_edges(case):
    baseline,current,record=native_pair(case);before=deepcopy((baseline,current,record))
    report=subject.assess_native(baseline,current,record)
    assert report['expected_topology_observed'],report
    assert report['branch_same_saved_net']=={b:case!='missing_'+b+'_via1' for b in subject.BRANCHES}
    assert report['device_count']==11 and (baseline,current,record)==before
    assert report['physical_qualified'] is report['rf_qualified'] is report['adopted'] is False
    for other in set(subject.CASES)-{case}:
        assert not subject.assess_native(baseline,current,dict(record,case=other))['expected_topology_observed']


@pytest.mark.parametrize('mutation',['rlq','plate_short','body','first_leg','second_leg','base','parameter','missing_device',
    'duplicate_device','pin','new_query','new_polygon','new_net','first_query','second_query','missing_layer','emitter','output',
    'profile','attempt','artifact','revision','component','baseline_already_joined'])
def test_complete_native_partitions_and_queries_cannot_be_replaced_by_device_count(mutation):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in current['assessment']['occurrence_matches']}
    def role(identity,name):return next(t for d in current['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    if mutation=='rlq':role('LS2_LQ','inductor_1')['net_id']=role('XS2_R1','rhigh_1')['net_id']
    elif mutation=='plate_short':role('XS2_C13','mim_btm')['net_id']=role('XS2_C13','mim_top')['net_id']
    elif mutation=='body':role('XS2_npn13G3','S')['net_id']=role('XS2_R1','rhigh_2')['net_id']
    elif mutation=='first_leg':role('XC_INT','mim_top')['net_id']='broken'
    elif mutation=='second_leg':role('XC_INT','mim_btm')['net_id']='broken'
    elif mutation=='base':role('XS2_npn13G3','B')['net_id']='broken'
    elif mutation=='parameter':current['saved_inventory']['devices'][0]['parameters'][0]['value']=2.
    elif mutation=='missing_device':current['saved_inventory']['devices'].pop()
    elif mutation=='duplicate_device':current['saved_inventory']['devices'][-1]['id']=current['saved_inventory']['devices'][0]['id']
    elif mutation=='pin':current['pin_observations'][subject.MINUS]['full_pin_net_ids']=[]
    elif mutation=='new_query':current['route_observations'].pop()
    elif mutation=='new_polygon':current['route_observations'][0]['query']['holes_um']=[[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]]
    elif mutation=='new_net':current['route_observations'][0]['support']['net_ids']=['other']
    elif mutation=='first_query':current['first_leg_observations']=[]
    elif mutation=='second_query':current['second_leg_observations']=[]
    elif mutation=='missing_layer':current['unavailable_conductor_symbols']=['metal5_con']
    elif mutation=='emitter':current['prior_emitter_landings']['2']['full_pin_net_ids']=[]
    elif mutation=='output':current['output_observation']['source_terminal']['id']='other'
    elif mutation=='profile':current['request_binding']['profile_id']='other'
    elif mutation=='attempt':current['request_binding']['attempt_id']=baseline['request_binding']['attempt_id']
    elif mutation=='artifact':current['request_binding']['geometry_artifact_id']=baseline['request_binding']['geometry_artifact_id']
    elif mutation=='revision':current['request_binding']['source_revision_id']='other'
    elif mutation=='component':current['request_binding']['component_id']='other'
    else:baseline['pin_observations'][subject.PLUS]['full_pin_net_ids']=deepcopy(baseline['pin_observations'][subject.MATCH]['full_pin_net_ids'])
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


def admission_fixture(tmp_path,monkeypatch):
    owner,source,readback,rules,actual,calls=prior.admitted_first_fixture(tmp_path,monkeypatch)
    (source/subject.second.GDS).write_bytes(b'synthetic second leg locator')
    profile=owner.parent()['profile'];owner._profile=profile
    owner._witness=subject.base.reader._Witness();owner._witness.tree(source);owner.check=owner._witness.current
    for value in actual.values():
        for shape in value['source']['plan']['new_polygons']:
            shape['id']=shape['id'].replace('interstage.stack.Via1.','second_interstage.stack.Via1.')
        yaml_io.write_yaml(readback/(value['source']['case']+'.yaml'),value,overwrite=True)
    rule=yaml_io.read_yaml(rules/'process-rule-plan.yaml');rule['source_layout']=str(source/subject.second.GDS)
    yaml_io.write_yaml(rules/'process-rule-plan.yaml',rule,overwrite=True)
    return owner,source,readback,rules,actual,calls


def test_actual_second_leg_pair_and_rules_are_recomputed_once_each(tmp_path,monkeypatch):
    owner,source,readback,_,_,calls=admission_fixture(tmp_path,monkeypatch)
    positive,records=subject._admit_second(owner,source,readback)
    assert len(calls)==2 and [p['case'] for p in records]==['positive','missing_via1']
    assert positive['source']['artifact_id']=='positive'


@pytest.mark.parametrize('mutation',['missing_control','retained_false_pass','failed_rule','old_rule_source','changed_cut','mutated_source'])
def test_no_future_second_leg_qualification_inferred_from_summary(tmp_path,monkeypatch,mutation):
    owner,source,readback,rules,actual,calls=admission_fixture(tmp_path,monkeypatch)
    if mutation=='missing_control':(readback/'missing_via1.yaml').unlink()
    elif mutation=='retained_false_pass':
        row=yaml_io.read_yaml(readback/'positive.yaml');row['summary']['extra_claim']=True
        yaml_io.write_yaml(readback/'positive.yaml',row,overwrite=True)
    elif mutation=='failed_rule':monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:{'rule_status':'VIOLATIONS'})
    elif mutation=='old_rule_source':
        row=yaml_io.read_yaml(rules/'process-rule-plan.yaml');row['source_layout']=str(source/subject.first.GDS)
        yaml_io.write_yaml(rules/'process-rule-plan.yaml',row,overwrite=True)
    elif mutation=='changed_cut':
        row=actual[str(tmp_path/'native_missing_via1')];row['source']['plan']['omitted_polygon'][0]['outer_um'][0][0]+=.005
        yaml_io.write_yaml(readback/'missing_via1.yaml',row,overwrite=True)
    else:
        original=owner.inspect_native
        def changed(*a):
            result=original(*a);(source/subject.second.GDS).write_bytes(b'x'*len(b'synthetic second leg locator'));return result
        owner.inspect_native=changed
    with pytest.raises((ValueError,FileNotFoundError)):subject._admit_second(owner,source,readback)


def writer(tmp_path,monkeypatch):
    import pya
    source=tmp_path/'second';source.mkdir();readback=tmp_path/'saved';readback.mkdir()
    (source/'intended.sp').write_bytes(b'* synthetic unchanged eleven primitive circuit\n')
    witness=subject.base.reader._Witness();witness.tree(source);witness.tree(readback)
    op=object.__new__(subject._Operation);op._owner=SimpleNamespace(check=witness.current)
    op._source=source;op._readback=readback;op._witness=witness;op._closed=False;op._identities={};op._profile={}
    def render(*,artifact_id,case):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP);old=kl.create_cell('unchanged')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        old.shapes(kl.layer(8,0)).insert(polygon);old.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(old.cell_index(),pya.Trans(200,300)))
        return dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact_id,case=case,
            source_root=str(source),source_readback_root=str(readback),plan={'status':'screened_c13_branches'}),kl,top
    monkeypatch.setattr(op,'_render',render);return op,source


@pytest.mark.parametrize('mutation',['mask','text','hierarchy','circuit','source_bytes','source_member','case'])
def test_writer_reopen_keeps_full_original_hierarchy_and_bytes(tmp_path,monkeypatch,mutation):
    import pya
    op,source=writer(tmp_path,monkeypatch);out=tmp_path/'new';record=op.build(out,artifact_id='new')
    assert op.verify(out)==record
    if mutation in ('mask','text','hierarchy'):
        kl=pya.Layout();kl.read(str(out/subject.GDS));old=kl.cell('unchanged')
        if mutation=='mask':old.shapes(kl.layer(8,0)).clear();old.shapes(kl.layer(8,0)).insert(pya.Box(0,0,100,100))
        elif mutation=='text':old.shapes(kl.layer(8,25)).clear()
        else:next(kl.cell(subject.base.source.TOP).each_inst()).trans=pya.Trans(201,300)
        kl.write(str(out/subject.GDS))
    elif mutation=='circuit':(out/'intended.sp').write_bytes(b'changed')
    elif mutation=='source_bytes':(source/'intended.sp').write_bytes(b'x'*len((source/'intended.sp').read_bytes()))
    elif mutation=='source_member':(source/'new_member').write_text('unadmitted',encoding='utf-8')
    else:record['case']='missing_minus_via1';yaml_io.write_yaml(out/subject.FILE,record,overwrite=True)
    with pytest.raises(ValueError):op.verify(out)


def test_missing_saved_second_leg_cannot_publish(tmp_path):
    with pytest.raises(FileNotFoundError):subject.build(tmp_path/'absent',tmp_path/'readback',tmp_path/'out',artifact_id='new')
    assert not (tmp_path/'out').exists()


def test_cancellation_invalidates_operation_before_publication(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch)
    def cancelled():raise KeyboardInterrupt('synthetic cancellation')
    op._owner.check=cancelled
    with pytest.raises(KeyboardInterrupt):op.build(tmp_path/'new',artifact_id='new')
    assert not (tmp_path/'new').exists() and op._closed
    op._owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):op.verify(tmp_path/'new')


def test_foreign_profile_cannot_prepare_native(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch);out=tmp_path/'new';op.build(out,artifact_id='new')
    with pytest.raises(ValueError,match='exact admitted native profile'):
        op.prepare_native(out,tmp_path/'native',profile={'profile_id':'unrelated'})
    assert not (tmp_path/'native').exists() and op._closed


def test_one_live_second_operation_keeps_explicit_ancestry_and_cannot_escape(tmp_path,monkeypatch):
    source=tmp_path/'second';source.mkdir();readback=tmp_path/'second_saved';readback.mkdir()
    first_source=tmp_path/'first';first_source.mkdir();first_saved=tmp_path/'first_saved';first_saved.mkdir()
    yaml_io.write_yaml(source/subject.second.FILE,dict(schema=subject.second.SCHEMA,version=subject.second.VERSION,
        case='positive',source_root=str(first_source),source_readback_root=str(first_saved)))
    witness=subject.base.reader._Witness();calls=[];closed=[];callback=lambda:False
    owner=SimpleNamespace(_witness=witness)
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
    monkeypatch.setattr(subject.second,'_operation',parent_operation)
    monkeypatch.setattr(subject,'_Operation',LocalOperation)
    with subject._operation(source,readback,cancelled=callback) as operation:operation.check()
    assert calls==[((str(first_source),str(first_saved)),{'cancelled':callback})]
    assert closed==[True] and operation._closed
    with pytest.raises(ValueError,match='closed'):operation.check()
