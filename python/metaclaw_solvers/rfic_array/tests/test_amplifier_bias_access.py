"""Synthetic source/native boundaries, not actual PA bias qualification."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_bias_access as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_input_feedback as prior
from metaclaw_solvers.rfic_array.tests.test_amplifier_interstage_route import process


@pytest.fixture(scope='module')
def geometry_template():
    import pya
    parent,scene,stack,old_rule=prior.geometry_template.__wrapped__()
    result=subject.feedback.plan(scene,parent,stack,rule=old_rule)
    assert result['status']=='screened_c13_branches',result
    scene['flattened_shapes']+=deepcopy(result['new_polygons'])
    record=dict(schema=subject.feedback.SCHEMA,version=subject.feedback.VERSION,case='positive',parent=parent,plan=result,dbu_um=.005)
    rule=subject.rules(process());matching=subject._matching(record)
    pin=dict(id=subject.SOURCE,device_id='pa_ch_00.LS2_LQ',terminal='LB',layer='TopMetal2',gds_layer=134,datatype=2,
        physical_layer_id='process:TopMetal2',polygon_um=[[130.,0.],[132.,0.],[132.,2.],[130.,2.]],holes_um=[],anchor_um=[131.,1.],
        conductor_z_min_m=1.123e-5,conductor_thickness_m=3e-6,circuit_binding=dict(pin='n',net='S2_VBIAS'))
    matching['current_primitives']['terminals'].append(pin)
    for identity,terminals in [('LS2_LQ',['S2_LIN','S2_VBIAS']),('RS2_RLQ',['S2_MATCH','S2_LIN'])]:
        leaves=matching['topology']['leaves']
        if not any(p['id']==identity for p in leaves):leaves.append(dict(id=identity,terminals=terminals))
    # Independent synthetic core/lead: actual rule sizes and actual boundary
    # relationship, not a generated PA coil or a claim that its routes fit.
    for name,mask,box in [('coil','TopMetal2',[130.,0.,132.,20.]),('marker','IND',[120.,1.,149.,25.])]:
        scene['flattened_shapes']+=subject.assembly._shape(name,rule['masks'][mask],pya.Region(pya.Box(*[round(v/.005) for v in box])),.005)
    return record,scene,stack,rule


@pytest.fixture
def geometry(geometry_template):return deepcopy(geometry_template)


@pytest.mark.parametrize('case',subject.CASES)
def test_exact_unchanged_core_stack_and_two_causal_controls(geometry,case):
    import pya
    parent,scene,stack,rule=geometry;before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    result=subject.plan(scene,parent,stack,rule=rule,case=case)
    assert positive['status']==result['status']=='screened_bias_access',(positive,result)
    assert (parent,scene)==before
    for key in ('source_terminal','original_anchor_unchanged','positive_polygons','landing','direction','stack_center_dbu','end_dbu','unchanged_ind_core'):
        assert result[key]==positive[key]
    regions=subject._source_regions(scene['flattened_shapes'],rule,.005);ind=regions[rule['masks']['IND']]
    old=(regions.get(rule['masks']['TopMetal1'],pya.Region())+regions[rule['masks']['TopMetal2']])&ind
    newtm1=subject.assembly._union([p for p in result['new_polygons'] if p['layer_id']==rule['masks']['TopMetal1']],.005)
    assert (old^((old+newtm1)&ind)).is_empty()
    assert not any(p['layer_id']==rule['masks']['TopMetal2'] for p in result['new_polygons'])
    if case=='missing_topvia2':
        cut=[p for p in positive['new_polygons'] if p['id'].startswith('bias_access.stack.TopVia2.')]
        assert len(cut)==1 and result['omitted_polygons']==cut
        assert result['new_polygons']==[p for p in positive['new_polygons'] if p not in cut]
    elif case=='wire_gap':
        oldmetal=subject.assembly._union([p for p in positive['new_polygons'] if p['layer_id']=='gds:67:0'],.005)
        metal=subject.assembly._union([p for p in result['new_polygons'] if p['layer_id']=='gds:67:0'],.005)
        cut=subject.assembly._union(result['control_polygon'],.005)
        assert (metal^(oldmetal-cut)).is_empty() and metal.count()==2
    else:assert result['control_polygon'] is None and result['omitted_polygons']==[]
    assert 'conductor_z_min_m' not in result['landing'] and result['landing']['layer']=='Metal5'
    for key,value in subject._claims().items():assert result[key]==value


@pytest.mark.parametrize('mutation',['owner','net','role','terminal','layer','datatype','subgrid','duplicate','lq','rlq',
    'source_grid','rule_grid','short','extent','missing_marker','missing_pin_metal','hole','foreign_m5','foreign_m5_filler',
    'foreign_tm1','foreign_cut','foreign_tv2','case'])
def test_source_ownership_and_complete_foreign_geometry_fail_closed(geometry,mutation):
    import pya
    parent,scene,stack,rule=geometry;matching=subject._matching(parent)
    pin=next(p for p in matching['current_primitives']['terminals'] if p['id']==subject.SOURCE);extension=12.
    if mutation=='owner':pin['device_id']='pa_ch_00.LS1_LQ'
    elif mutation=='net':pin['circuit_binding']['net']='S2_MATCH'
    elif mutation=='role':pin['circuit_binding']['pin']='p'
    elif mutation=='terminal':pin['terminal']='LA'
    elif mutation=='layer':pin['gds_layer']=126
    elif mutation=='datatype':pin['datatype']=0
    elif mutation=='subgrid':pin['polygon_um'][0][0]+=.001
    elif mutation=='duplicate':matching['current_primitives']['terminals'].append(deepcopy(pin))
    elif mutation in ('lq','rlq'):
        name='LS2_LQ' if mutation=='lq' else 'RS2_RLQ';next(p for p in matching['topology']['leaves'] if p['id']==name)['terminals'][1]='S2_MATCH'
    elif mutation=='source_grid':scene['source']['precision_m']*=2
    elif mutation=='rule_grid':rule['grid_um']=.001
    elif mutation=='short':extension=.1
    elif mutation=='extent':matching['reservation_size_dbu']=[1,1]
    elif mutation in ('missing_marker','missing_pin_metal'):
        prefix='marker.' if mutation=='missing_marker' else 'coil.'
        scene['flattened_shapes']=[p for p in scene['flattened_shapes'] if not p['id'].startswith(prefix)]
    elif mutation=='hole':next(p for p in scene['flattened_shapes'] if p['id'].startswith('coil.'))['holes_um']=[[[130.2,.2],[130.4,.2],[130.4,.4],[130.2,.4]]]
    elif mutation.startswith('foreign_'):
        layer={'foreign_m5':'Metal5','foreign_m5_filler':'Metal5_filler','foreign_tm1':'TopMetal1','foreign_cut':'Via4','foreign_tv2':'TopVia2'}[mutation]
        scene['flattened_shapes']+=subject.assembly._shape('foreign',rule['masks'][layer],pya.Region(pya.Box(0,0,30000,20000)),.005)
    try:result=subject.plan(scene,parent,stack,rule=rule,case='bad' if mutation=='case' else 'positive',extension_um=extension)
    except ValueError:return
    assert result['status']=='blocked' and not result['new_polygons'] and not result['native_queries']


def test_ind_core_guard_rejects_additive_topmetal1_extension_inside_marker(geometry):
    import pya
    parent,scene,_,rule=geometry;pin=subject.endpoint(parent)
    face=subject.base._region(dict(outer_um=pin['polygon_um'],holes_um=[]),.005)
    _,pads=subject._stack(face,rule,.005);source=subject._source_regions(scene['flattened_shapes'],rule,.005)
    pads['TopMetal1']+=pya.Region(pya.Box(26400,300,26500,400))
    errors=subject._screen(pads,pya.Region(),face,source,rule,.005,[30000,20000])
    assert 'IND_CORE_CHANGED' in errors and 'UPPER_PAD_OUTSIDE_OLD_FINITE_PIN' in errors


def native_pair(case='positive'):
    _,baseline,parent=prior.native_pair('positive')
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in baseline['assessment']['occurrence_matches']}
    def role(identity,name):return next(t['net_id'] for d in baseline['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    for identity in ('LS1_LQ','LS2_LQ'):
        for pin,name in [('LA','inductor_1'),('LB','inductor_2')]:
            baseline['pin_observations']['pa_ch_00.'+identity+'.'+pin]=dict(full_pin_net_ids=[role(identity,name)])
    current=deepcopy(baseline);current['request_binding'].update(request_id='bias_request',attempt_id='bias_attempt',nonce='bias_nonce',geometry_artifact_id='bias_geometry')
    current['input_feedback_observations']=deepcopy(baseline['route_observations'])
    landing=dict(id=subject.LANDING,layer='Metal5',gds_layer=67,datatype=0,terminal='external_bias_face',
        polygon_um=[[0.,3.],[1.,3.],[1.,4.],[0.,4.]],holes_um=[],
        circuit_binding=dict(device='bias_access',pin='external',net='S2_VBIAS',physical_net_verified=False),
        evidence=dict(kind='generated_external_metal_face',generator_version=subject.VERSION,source_terminal_id=subject.SOURCE,compact_device_terminal=False),**subject._claims())
    net=role('LS2_LQ','inductor_2');landing_net=net if case=='positive' else 'bias_isolated'
    current['bias_observation']=dict(source_terminal=deepcopy(landing),support_status='OBSERVED',full_pin_net_ids=[landing_net])
    queries=[]
    for index,(symbol,target) in enumerate([('topmetal2_con',subject.SOURCE),('topmetal1_con',subject.LANDING if case=='missing_topvia2' else subject.SOURCE),
                                         ('metal5_con',subject.SOURCE if case=='positive' else subject.LANDING)]):
        queries.append(dict(id='bias.'+str(index),symbol=symbol,outer_um=deepcopy(landing['polygon_um']),holes_um=[],expected_endpoint=target))
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',
        net_ids=[landing_net if q['expected_endpoint']==subject.LANDING else net])) for q in queries]
    record=dict(case=case,artifact_id='bias_geometry',source_binding={'design_revision_id':'revision8'},dbu_um=.005,
        source_request_binding=deepcopy(baseline['request_binding']),plan=dict(native_queries=queries,landing=landing),parent=parent)
    return baseline,current,record


@pytest.mark.parametrize('case',subject.CASES)
def test_all_eleven_devices_and_causal_external_bias_association(case):
    baseline,current,record=native_pair(case);before=deepcopy((baseline,current,record))
    value=subject.assess_native(baseline,current,record)
    assert value['expected_topology_observed'],value
    assert value['bias_face_same_saved_net'] is (case=='positive') and value['device_count']==11
    assert (baseline,current,record)==before
    for key,expected in subject._claims().items():assert value[key]==expected
    record['case']='wire_gap' if case=='positive' else 'positive'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['coil','other_coil','rlq','body','unknown_body','input','stage1','stage2','old_input',
    'old_access','first','second','emitter','output','retained','retained_hole','landing','landing_missing','landing_move',
    'route','route_net','route_shape','parameter','device','symbol','profile','nonce','revision','artifact','component','source_grid','native_grid'])
def test_count_and_zero_rules_cannot_replace_complete_material_and_body_partitions(mutation):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in current['assessment']['occurrence_matches']}
    def role(identity,name):return next(t for d in current['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    if mutation in ('coil','other_coil','rlq'):role({'coil':'LS2_LQ','other_coil':'LS1_LQ','rlq':'LS2_LQ'}[mutation],'inductor_2' if mutation!='rlq' else 'inductor_1')['net_id']='wrong'
    elif mutation=='body':role('XS1_npn13G3','S')['net_id']=role('LS2_LQ','inductor_2')['net_id']
    elif mutation=='unknown_body':role('XS1_npn13G3','S')['net_id']=None
    elif mutation=='input':current['input_observation']['full_pin_net_ids']=['wrong']
    elif mutation in ('stage1','stage2','old_input','old_access','first','second'):
        key={'stage1':'input_feedback_observations','stage2':'c13_observations','old_input':'input_matching_observations','old_access':'input_access_observations','first':'first_leg_observations','second':'second_leg_observations'}[mutation];current[key]=[]
    elif mutation=='emitter':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif mutation=='output':current['output_observation']['source_terminal']['id']='wrong'
    elif mutation=='retained':current['retained_route_observations']=[]
    elif mutation=='retained_hole':baseline['native_contact_regions'][0]['polygons'][0]['holes_dbu']=[[[50,50],[150,50],[150,150],[50,150]]]
    elif mutation=='landing':current['bias_observation']['full_pin_net_ids']=['wrong']
    elif mutation=='landing_missing':current['bias_observation']['full_pin_net_ids']=[]
    elif mutation=='landing_move':current['bias_observation']['source_terminal']['polygon_um'][0][0]+=.005
    elif mutation=='route':current['route_observations']=[]
    elif mutation=='route_net':current['route_observations'][0]['support']['net_ids']=['wrong']
    elif mutation=='route_shape':current['route_observations'][0]['query']['outer_um'][0][0]+=.005
    elif mutation=='parameter':current['saved_inventory']['devices'][0]['parameters'][0]['value']=2.
    elif mutation=='device':current['saved_inventory']['devices'].pop()
    elif mutation=='symbol':current['unavailable_conductor_symbols']=['topmetal2_con']
    elif mutation=='source_grid':record['dbu_um']=.001
    elif mutation=='native_grid':current['request_binding']['dbu_um']=.005
    elif mutation=='nonce':current['request_binding']['nonce']=baseline['request_binding']['nonce']
    else:current['request_binding'][{'profile':'profile_id','revision':'source_revision_id','artifact':'geometry_artifact_id','component':'component_id'}[mutation]]='wrong'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['none','hole','split','layer','frame','duplicate','wave','reference','source','subgrid'])
def test_external_face_requires_whole_metal5_support(mutation):
    _,_,record=native_pair();face=record['plan']['landing']
    row=dict(id='r',coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,native_layer_symbol='metal5_con',net_id='n',
        polygons=[dict(outer_dbu=[[0,3000],[1000,3000],[1000,4000],[0,4000]],holes_dbu=[])])
    regions=[row];assert subject.observe_landing(face,regions,source_dbu_um=.005,native_dbu_um=.001)['support_status']=='OBSERVED'
    if mutation=='hole':row['polygons'][0]['holes_dbu']=[[[100,3100],[200,3100],[200,3200],[100,3200]]]
    elif mutation=='split':
        row['polygons'][0]['outer_dbu']=[[0,3000],[500,3000],[500,4000],[0,4000]]
        other=deepcopy(row);other.update(id='other',net_id='other');other['polygons'][0]['outer_dbu']=[[500,3000],[1000,3000],[1000,4000],[500,4000]];regions.append(other)
    elif mutation=='layer':row['native_layer_symbol']='topmetal2_con'
    elif mutation=='frame':row['coordinate_frame']='other'
    elif mutation=='duplicate':regions.append(deepcopy(row))
    elif mutation=='wave':face['is_wave_port']=True
    elif mutation=='reference':face['reference_terminal_id']='made_up'
    elif mutation=='source':face['evidence']['source_terminal_id']='pa_ch_00.LS2_LQ.LA'
    elif mutation=='subgrid':face['polygon_um'][0][0]+=.001
    if mutation in ('frame','duplicate','wave','reference','source','subgrid'):
        with pytest.raises(ValueError):subject.observe_landing(face,regions,source_dbu_um=.005,native_dbu_um=.001)
    else:assert subject.observe_landing(face,regions,source_dbu_um=.005,native_dbu_um=.001)['support_status']==('OBSERVED' if mutation=='none' else 'UNKNOWN')


def admission_fixture(tmp_path,monkeypatch):
    """Low-level native/rule IO explicitly synthetic; real orchestration and witnesses."""
    source=tmp_path/'positive';readback=tmp_path/'readback';rules=tmp_path/'rules'
    for path in (source,readback,rules,rules/'deck'):path.mkdir(exist_ok=True)
    (source/subject.feedback.GDS).write_bytes(b'SYNTHETIC C13 locator only')
    for name in ('technology.json','versions.txt','execution.yaml'):(rules/name).write_text('synthetic',encoding='utf-8')
    witness=subject.base.reader._Witness();witness.tree(source)
    polygon=lambda name:dict(id=name,outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[])
    shapes=[polygon('metal'),polygon('input_c13.plus.stack.Via1.0'),polygon('input_c13.minus.stack.Via1.0')]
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
            summary=dict(case=case,expected_topology_observed=True,device_count=11,branch_same_saved_net={b:case!='missing_'+b+'_via1' for b in subject.feedback.BRANCHES},**subject.feedback._claims()))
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
    source=tmp_path/'access';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    (source/'intended.sp').write_bytes(b'* unchanged eleven primitive circuit with support leaves\n')
    witness=subject.base.reader._Witness();witness.tree(source);witness.tree(saved)
    op=object.__new__(subject._Operation);op._owner=SimpleNamespace(check=witness.current)
    op._source=source;op._readback=saved;op._witness=witness;op._closed=False;op._identities={};op._profile={}
    def render(*,artifact_id,case,extension_um):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP);old=kl.create_cell('unchanged')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        old.shapes(kl.layer(8,0)).insert(polygon);old.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(old.cell_index(),pya.Trans(200,300)))
        return dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact_id,case=case,
            source_root=str(source),source_readback_root=str(saved),plan={'status':'screened_bias_access','extension_um':extension_um}),kl,top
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
    else:record['case']='missing_topvia2';yaml_io.write_yaml(out/subject.FILE,record,overwrite=True)
    with pytest.raises(ValueError):op.verify(out)


def test_absent_future_stage1_c13_evidence_cannot_publish_geometry(tmp_path):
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


def test_one_fresh_feedback_owner_and_closed_lifetime(tmp_path,monkeypatch):
    source=tmp_path/'access';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    parent=tmp_path/'input';parent.mkdir();parent_saved=tmp_path/'input_saved';parent_saved.mkdir()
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

