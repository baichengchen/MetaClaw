"""Independent stage-one C13 source/native boundaries; no RF qualification."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_input_feedback as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_input_access as prior


@pytest.fixture(scope='module')
def geometry_template():
    import pya
    parent,scene,stack,rule=prior.geometry_template.__wrapped__()
    matching=subject.access._matching(parent)
    for identity,layer,role,net,box in [
        (subject.PLUS,'TopMetal1','PLUS','S1_MATCH',[90.,53.,93.,56.]),
        (subject.MINUS,'Metal5','MINUS','S1_BASE',[89.5,52.5,93.5,56.5])]:
        region=pya.Region(pya.Box(*[round(v/.005) for v in box]))
        scene['flattened_shapes']+=subject.assembly._shape(identity,rule['masks'][layer],region,.005)
        matching['current_primitives']['terminals'].append(dict(id=identity,device_id='pa_ch_00.XS1_C13',
            terminal=role,layer=layer,gds_layer=int(rule['masks'][layer].split(':')[1]),datatype=2,
            polygon_um=subject.base._polygons(region,.005)[0]['outer_um'],holes_um=[],
            physical_layer_id='process:'+layer,anchor_um=[(box[0]+box[2])/2,(box[1]+box[3])/2],
            circuit_binding=dict(pin=role,net=net)))
    matching['current_primitives']['occurrences'].append(dict(id='XS1_C13',source_bbox_dbu=[17900,10500,18700,11300],translation_dbu=[0,0]))
    matching['topology']['leaves'].append(dict(id='XS1_C13',terminals=['S1_MATCH','S1_BASE']))
    access=subject.access.plan(scene,parent,stack,rule=rule)
    assert access['status']=='screened_input_access',access
    scene['flattened_shapes']+=deepcopy(access['new_polygons'])
    record=dict(schema=subject.access.SCHEMA,version=subject.access.VERSION,case='positive',
        parent=parent,plan=access,dbu_um=.005)
    return record,scene,stack,rule


@pytest.fixture
def geometry(geometry_template):return deepcopy(geometry_template)


@pytest.mark.parametrize('case',subject.CASES)
def test_two_c13_edges_and_each_independent_cut_preserve_rf_input_and_prior_routes(geometry,case):
    parent,scene,stack,rule=geometry;before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    result=subject.plan(scene,parent,stack,rule=rule,case=case)
    assert positive['status']==result['status']=='screened_c13_branches',(positive,result)
    assert (parent,scene)==before
    assert result['parts']==positive['parts']
    if case=='positive':assert result['omitted_polygons']==[]
    else:
        name='plus' if case=='missing_plus_via1' else 'minus'
        cut=[p for p in positive['new_polygons'] if p['id'].startswith('input_c13.'+name+'.stack.Via1.')]
        assert len(cut)==1 and result['omitted_polygons']==cut
        assert result['new_polygons']==[p for p in positive['new_polygons'] if p not in cut]
    for key,value in subject._claims().items():assert result[key]==value


@pytest.mark.parametrize('mutation',['owner','layer','datatype','pin','net','subgrid','circuit','rlq','lq','duplicate',
    'hole','lost_input','lost_access','lost_first','lost_second','lost_c13','foreign_metal','foreign_filler','foreign_cut',
    'source_grid','rule_grid','case'])
def test_exact_sources_and_complete_foreign_masks_cannot_be_waived(geometry,mutation):
    parent,scene,stack,rule=geometry;matching=subject._matching(parent)
    pins=matching['current_primitives']['terminals'];pin=next(p for p in pins if p['id']==subject.MINUS)
    if mutation=='owner':pin['device_id']='pa_ch_00.XS2_C13'
    elif mutation=='layer':pin['gds_layer']=126
    elif mutation=='datatype':pin['datatype']=0
    elif mutation=='pin':pin['circuit_binding']['pin']='PLUS'
    elif mutation=='net':pin['circuit_binding']['net']='S1_MATCH'
    elif mutation=='subgrid':pin['polygon_um'][0][0]+=.001
    elif mutation in ('circuit','rlq','lq'):
        identity={'circuit':'XS1_C13','rlq':'RS1_RLQ','lq':'LS1_LQ'}[mutation]
        next(p for p in matching['topology']['leaves'] if p['id']==identity)['terminals'][1]='S1_MATCH'
    elif mutation=='duplicate':pins.append(deepcopy(pin))
    elif mutation=='hole':
        next(s for s in scene['flattened_shapes'] if s['id'].startswith(subject.MINUS+'.'))['holes_um']=[[[90.,53.],[91.,53.],[91.,54.],[90.,54.]]]
    elif mutation.startswith('lost_'):
        prefix={'lost_input':'input_matching.stack.Via1.','lost_access':'input_access.wire.',
            'lost_first':'interstage.stack.Via1.','lost_second':'second_interstage.stack.Via1.','lost_c13':'c13.plus.stack.Via1.'}[mutation]
        scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if not s['id'].startswith(prefix)]
    elif mutation.startswith('foreign_'):
        import pya
        layer={'foreign_metal':'Metal5','foreign_filler':'Metal5_filler','foreign_cut':'Via4'}[mutation]
        scene['flattened_shapes']+=subject.assembly._shape('foreign',rule['masks'][layer],pya.Region(pya.Box(0,0,30000,20000)),.005)
    elif mutation=='source_grid':scene['source']['precision_m']*=2
    elif mutation=='rule_grid':rule['grid_um']=.001
    try:result=subject.plan(scene,parent,stack,rule=rule,case='unknown' if mutation=='case' else 'positive')
    except ValueError:return
    assert result['status']=='blocked' and not result['new_polygons'] and not result['native_queries']


def native_pair(case='positive'):
    _,baseline,access=prior.native_pair('positive')
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in baseline['assessment']['occurrence_matches']}
    def role(report,identity,name):
        return next(t for d in report['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    for pin,name in ((subject.PLUS,'mim_top'),(subject.MINUS,'mim_btm')):
        baseline['pin_observations'][pin]=dict(full_pin_net_ids=[role(baseline,'XS1_C13',name)['net_id']])
    current=deepcopy(baseline)
    current['request_binding'].update(request_id='input_c13_request',attempt_id='input_c13_attempt',nonce='input_c13_nonce',geometry_artifact_id='input_c13_geometry')
    for branch,pin,target,name in (('plus',subject.PLUS,subject.MATCH,'mim_top'),('minus',subject.MINUS,subject.BASE,'mim_btm')):
        if case!='missing_'+branch+'_via1':
            net=current['pin_observations'][target]['full_pin_net_ids'][0]
            role(current,'XS1_C13',name)['net_id']=net;current['pin_observations'][pin]['full_pin_net_ids']=[net]
    current['input_access_observations']=deepcopy(baseline['route_observations'])
    queries=[dict(id='input_c13.'+branch,symbol=symbol,layer_id=mask,outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint=pin)
        for branch,pin,symbol,mask in [('plus',subject.PLUS,'topmetal1_con','gds:126:0'),('minus',subject.MINUS,'metal5_con','gds:67:0')]]
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',
        net_ids=deepcopy(current['pin_observations'][q['expected_endpoint']]['full_pin_net_ids']))) for q in queries]
    record=dict(case=case,artifact_id='input_c13_geometry',source_binding={'design_revision_id':'revision8'},dbu_um=.005,
        source_request_binding=deepcopy(baseline['request_binding']),plan={'native_queries':queries},parent=access)
    return baseline,current,record


@pytest.mark.parametrize('case',subject.CASES)
def test_saved_eleven_device_oracle_requires_each_branch_and_unchanged_input(case):
    baseline,current,record=native_pair(case);before=deepcopy((baseline,current,record))
    report=subject.assess_native(baseline,current,record)
    assert report['expected_topology_observed'],report
    assert report['device_count']==11 and report['branch_same_saved_net']=={b:case!='missing_'+b+'_via1' for b in subject.BRANCHES}
    assert (baseline,current,record)==before
    for key,value in subject._claims().items():assert report[key]==value
    for other in set(subject.CASES)-{case}:
        assert not subject.assess_native(baseline,current,dict(record,case=other))['expected_topology_observed']


@pytest.mark.parametrize('mutation',['r1_short','rlq','body_merge','plus','minus','input','landing','landing_moved',
    'first','second','stage2_c13','base','device','parameter','new_query','query_net','query_shape','old_access',
    'old_input','old_c13','old_second','old_first','retained','retained_hole','emitter','output','unavailable',
    'identity','attempt','profile','source_grid','native_grid','already_joined'])
def test_device_count_and_rule_zero_cannot_substitute_full_partitions(mutation):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in current['assessment']['occurrence_matches']}
    def role(report,identity,name):
        return next(t for d in report['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    changes={'r1_short':('XS1_R1','rhigh_2'),'rlq':('LS1_LQ','inductor_1'),'plus':('XS1_C13','mim_top'),
        'minus':('XS1_C13','mim_btm'),'input':('XS1_CQ','mim_top'),'first':('XC_INT','mim_top'),
        'second':('XC_INT','mim_btm'),'stage2_c13':('XS2_C13','mim_btm'),'base':('XS1_npn13G3','B')}
    if mutation in changes:role(current,*changes[mutation])['net_id']='foreign'
    elif mutation=='body_merge':role(current,'XS1_npn13G3','S')['net_id']=current['pin_observations'][subject.MATCH]['full_pin_net_ids'][0]
    elif mutation=='landing':current['input_observation']['full_pin_net_ids']=['foreign']
    elif mutation=='landing_moved':current['input_observation']['source_terminal']['polygon_um'][0][0]+=.005
    elif mutation=='device':current['saved_inventory']['devices'].pop()
    elif mutation=='parameter':current['saved_inventory']['devices'][0]['parameters'][0]['value']=2.
    elif mutation=='new_query':current['route_observations']=[]
    elif mutation=='query_net':current['route_observations'][0]['support']['net_ids']=['foreign']
    elif mutation=='query_shape':current['route_observations'][0]['query']['outer_um'][0][0]+=.005
    elif mutation.startswith('old_'):
        current[{'old_access':'input_access_observations','old_input':'input_matching_observations','old_c13':'c13_observations',
            'old_second':'second_leg_observations','old_first':'first_leg_observations'}[mutation]]=[]
    elif mutation=='retained':current['retained_route_observations'][0]['support']['net_ids']=['foreign']
    elif mutation=='retained_hole':baseline['native_contact_regions'][0]['polygons'][0]['holes_dbu']=[[[50,50],[150,50],[150,150],[50,150]]]
    elif mutation=='emitter':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif mutation=='output':current['output_observation']['source_terminal']['id']='foreign'
    elif mutation=='unavailable':current['unavailable_conductor_symbols']=['metal5_con']
    elif mutation=='identity':current['request_binding']['geometry_artifact_id']='foreign'
    elif mutation=='attempt':current['request_binding']['attempt_id']=baseline['request_binding']['attempt_id']
    elif mutation=='profile':current['request_binding']['profile_id']='foreign'
    elif mutation=='source_grid':record['dbu_um']=.001
    elif mutation=='native_grid':current['request_binding']['dbu_um']=.005
    else:
        net=baseline['pin_observations'][subject.MATCH]['full_pin_net_ids'][0]
        baseline['pin_observations'][subject.PLUS]['full_pin_net_ids']=[net];role(baseline,'XS1_C13','mim_top')['net_id']=net
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


def admission_fixture(tmp_path,monkeypatch):
    import pya
    source=tmp_path/'access';source.mkdir();saved=tmp_path/'saved';saved.mkdir();rules=tmp_path/'rules';rules.mkdir()
    (source/subject.access.GDS).write_bytes(b'synthetic full input access locator')
    (rules/'execution.yaml').write_text('synthetic: true\n');deck=tmp_path/'deck';deck.mkdir();(deck/'source').write_bytes(b'deck')
    technology=tmp_path/'technology';technology.write_bytes(b'tech');versions=tmp_path/'versions';versions.write_bytes(b'versions')
    profile={'synthetic':True};selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',
        violation_count=0,raw_refs={'execution':str(rules/'execution.yaml')})
    wire=pya.Region(pya.Box(0,0,2000,200));cut=pya.Region(pya.Box(900,-1,1100,201))
    positive=subject.assembly._shape('input_access.wire','gds:126:0',wire,.005)
    landing={'polygon_um':[[9.,0.],[10.,0.],[10.,1.],[9.,1.]],'holes_um':[]}
    terminal={'polygon_um':[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],'holes_um':[]}
    actual={};summaries=[]
    for case in subject.access.CASES:
        candidate=source if case=='positive' else tmp_path/'gap'
        if case!='positive':candidate.mkdir()
        native=tmp_path/('native_'+case);native.mkdir()
        record=dict(case=case,artifact_id=case,parent={'exact':'input'},source_binding={'design_revision_id':'revision8'},
            source_root='same_input',source_readback_root='same_input_saved',source_artifact_id='same',source_request_binding={'same':True},
            pdk_source='same_pdk',dbu_um=.005,top_cell=subject.base.source.TOP,
            plan=dict(landing=deepcopy(landing),source_terminal=deepcopy(terminal),original_anchor_unchanged=[.5,.5],
                direction='right',start_dbu=[100,100],end_dbu=[1900,100],positive_polygons=deepcopy(positive),access={'same':True},extension_um=12.,
                control_polygon=None if case=='positive' else subject.base._polygons(cut,.005),
                new_polygons=deepcopy(positive) if case=='positive' else subject.assembly._shape('input_access.wire','gds:126:0',(wire-cut).merged(),.005)))
        report=dict(case=case,expected_topology_observed=True,device_count=11,input_face_same_saved_net=case=='positive',**subject.access._claims())
        value=dict(source=record,summary=report,observation=dict(native_root=str(native),source_root=str(candidate),
            request_binding={k:case+'_'+k for k in ('request_id','attempt_id','nonce','geometry_artifact_id')}))
        actual[str(native)]=value;yaml_io.write_yaml(saved/(case+'.yaml'),value);summaries.append(deepcopy(report))
    rule=dict(job_dir=str(rules),source_layout=str(source/subject.access.GDS),top_cell=subject.base.source.TOP,
        rule_set='main_core',scope='rfic_component',profile=profile,source_deck=str(deck),source_technology=str(technology),source_versions=str(versions),
        source_binding=dict(design_revision_id='revision8',artifact_id='positive',component_id='pa_ch_00'))
    yaml_io.write_yaml(rules/'process-rule-plan.yaml',rule);yaml_io.write_yaml(rules/'process-rule-result.yaml',selected)
    yaml_io.write_yaml(saved/'summary.yaml',dict(cases=summaries,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False))
    witness=subject.base.reader._Witness();witness.tree(source);calls=[]
    def inspect(native,candidate):calls.append((native,candidate));return deepcopy(actual[str(native)])
    owner=SimpleNamespace(_witness=witness,_profile=profile,inspect_native=inspect,check=witness.current)
    monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:deepcopy(selected))
    return owner,source,saved,rules,actual,calls


def test_both_rf_in_native_cases_and_selected_rules_reimport_before_publication(tmp_path,monkeypatch):
    owner,source,saved,_,_,calls=admission_fixture(tmp_path,monkeypatch)
    positive,records=subject._admit_access(owner,source,saved)
    assert len(calls)==2 and [r['case'] for r in records]==['positive','wire_gap']
    assert positive['source']['artifact_id']=='positive'


@pytest.mark.parametrize('mutation',['missing_control','false_causal','same_nonce','foreign_parent','cut','landing',
    'same_wire','claim','wrong_source','wrong_profile','failed_rule','summary','source_mutates'])
def test_no_source_is_admitted_from_a_count_summary_or_unchanged_wire(tmp_path,monkeypatch,mutation):
    owner,source,saved,rules,actual,_=admission_fixture(tmp_path,monkeypatch);path=saved/'wire_gap.yaml'
    if mutation=='missing_control':path.unlink()
    elif mutation in ('false_causal','same_nonce','foreign_parent','cut','landing','same_wire','claim'):
        row=actual[str(tmp_path/'native_wire_gap')]
        if mutation=='false_causal':row['summary']['input_face_same_saved_net']=True
        elif mutation=='same_nonce':row['observation']['request_binding']['nonce']='positive_nonce'
        elif mutation=='foreign_parent':row['source']['parent']={'wrong':True}
        elif mutation=='cut':row['source']['plan']['control_polygon'][0]['outer_um'][0][0]+=.005
        elif mutation=='landing':row['source']['plan']['landing']['polygon_um'][0][0]+=.005
        elif mutation=='same_wire':row['source']['plan']['new_polygons']=deepcopy(row['source']['plan']['positive_polygons'])
        else:row['summary']['is_wave_port']=True
        yaml_io.write_yaml(path,row,overwrite=True)
    elif mutation in ('wrong_source','wrong_profile'):
        rule=yaml_io.read_yaml(rules/'process-rule-plan.yaml')
        if mutation=='wrong_source':rule['source_layout']=str(path)
        else:rule['profile']={'foreign':True}
        yaml_io.write_yaml(rules/'process-rule-plan.yaml',rule,overwrite=True)
    elif mutation=='failed_rule':monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:{'rule_status':'VIOLATIONS'})
    elif mutation=='summary':
        value=yaml_io.read_yaml(saved/'summary.yaml');value['cases'][0]['device_count']=12;yaml_io.write_yaml(saved/'summary.yaml',value,overwrite=True)
    else:
        original=owner.inspect_native
        def mutate(*args):
            value=original(*args);(source/subject.access.GDS).write_bytes(b'changed');return value
        owner.inspect_native=mutate
    with pytest.raises((ValueError,FileNotFoundError)):subject._admit_access(owner,source,saved)


def writer(tmp_path,monkeypatch):
    import pya
    source=tmp_path/'access';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    (source/'intended.sp').write_bytes(b'* unchanged eleven primitive circuit with support leaves\n')
    witness=subject.base.reader._Witness();witness.tree(source);witness.tree(saved)
    op=object.__new__(subject._Operation);op._owner=SimpleNamespace(check=witness.current)
    op._source=source;op._readback=saved;op._witness=witness;op._closed=False;op._identities={};op._profile={}
    def render(*,artifact_id,case):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP);old=kl.create_cell('unchanged')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        old.shapes(kl.layer(8,0)).insert(polygon);old.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(old.cell_index(),pya.Trans(200,300)))
        return dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact_id,case=case,
            source_root=str(source),source_readback_root=str(saved),plan={'status':'screened_c13_branches'}),kl,top
    monkeypatch.setattr(op,'_render',render);return op,source


@pytest.mark.parametrize('mutation',['mask','text','hierarchy','circuit','source_bytes','source_member','case'])
def test_reopen_preserves_every_prior_mask_hole_text_transform_and_circuit(tmp_path,monkeypatch,mutation):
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
    elif mutation=='source_bytes':(source/'intended.sp').write_bytes(b'changed')
    elif mutation=='source_member':(source/'new').write_bytes(b'unadmitted')
    else:record['case']='missing_plus_via1';yaml_io.write_yaml(out/subject.FILE,record,overwrite=True)
    with pytest.raises(ValueError):op.verify(out)


def test_absent_future_rf_in_evidence_cannot_publish_geometry(tmp_path):
    with pytest.raises(FileNotFoundError):subject.build(tmp_path/'missing',tmp_path/'saved',tmp_path/'out',artifact_id='new')
    assert not (tmp_path/'out').exists()


def test_wrong_profile_stops_before_native_preparation_and_closes(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch);out=tmp_path/'new';op.build(out,artifact_id='new')
    with pytest.raises(ValueError,match='exact admitted native profile'):op.prepare_native(out,tmp_path/'native',profile={'foreign':True})
    assert op._closed and not (tmp_path/'native').exists()
    with pytest.raises(ValueError,match='closed'):op.verify(out)


def test_cancellation_retains_original_and_forbids_operation_reuse(tmp_path,monkeypatch):
    op,source=writer(tmp_path,monkeypatch);original=(source/'intended.sp').read_bytes()
    def stop():raise InterruptedError('cancelled')
    op._owner.check=stop
    with pytest.raises(InterruptedError):op.build(tmp_path/'new',artifact_id='new')
    assert op._closed and not (tmp_path/'new').exists() and (source/'intended.sp').read_bytes()==original
    op._owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):op.verify(tmp_path/'new')


def test_one_fresh_access_owner_and_closed_lifetime(tmp_path,monkeypatch):
    source=tmp_path/'access';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    parent=tmp_path/'input';parent.mkdir();parent_saved=tmp_path/'input_saved';parent_saved.mkdir()
    yaml_io.write_yaml(source/subject.access.FILE,dict(schema=subject.access.SCHEMA,version=subject.access.VERSION,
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
    monkeypatch.setattr(subject.access,'_operation',parent_operation);monkeypatch.setattr(subject,'_Operation',LocalOperation)
    with subject._operation(source,saved,cancelled=callback) as op:op.check()
    assert calls==[((str(parent),str(parent_saved)),{'cancelled':callback})] and closed==[True] and op._closed
    with pytest.raises(ValueError,match='closed'):op.check()
