"""Independent synthetic access boundaries; no real input/PA qualification."""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_input_access as subject
from metaclaw_solvers.rfic_array.tests import test_amplifier_input_matching_route as prior


@pytest.fixture(scope='module')
def geometry_template():
    parent,scene,stack,rule=prior.geometry_template.__wrapped__()
    matched=subject.input_route.plan(scene,parent,stack,rule=rule)
    assert matched['status']=='screened_input_matching_access',matched
    scene['flattened_shapes']+=deepcopy(matched['new_polygons'])
    record=dict(schema=subject.input_route.SCHEMA,version=subject.input_route.VERSION,
        case='positive',parent=parent,plan=matched,dbu_um=.005)
    return record,scene,stack,rule


@pytest.fixture
def geometry(geometry_template):return deepcopy(geometry_template)


def test_real_geometry_boundary_keeps_exact_positive_route_and_interior_gap(geometry):
    parent,scene,stack,rule=geometry;before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    gap=subject.plan(scene,parent,stack,rule=rule,case='wire_gap')
    assert positive['status']==gap['status']=='screened_input_access',(positive,gap)
    assert (parent,scene)==before
    for key in ('landing','source_terminal','original_anchor_unchanged','direction','start_dbu','end_dbu','positive_polygons','access'):
        assert positive[key]==gap[key]
    assert positive['control_polygon'] is None and gap['control_polygon']
    union=subject.assembly._union
    old=union(positive['new_polygons'],.005);cut=union(gap['control_polygon'],.005);new=union(gap['new_polygons'],.005)
    assert (new^(old-cut)).is_empty() and not (old-new).is_empty()
    face=subject.base._region(dict(outer_um=gap['landing']['polygon_um'],holes_um=[]),.005)
    assert (face&cut).is_empty() and new.count()==2
    assert {q['expected_endpoint'] for q in positive['native_queries']}=={subject.SOURCE}
    assert {q['expected_endpoint'] for q in gap['native_queries']}=={subject.SOURCE,subject.LANDING}
    assert all(p['layer_id']=='gds:126:0' for p in positive['new_polygons'])
    assert gap['landing']['reference_terminal_id'] is None
    assert all(gap[k] is False for k in ('is_wave_port','external_source_connected','external_return_connected','physical_qualified','rf_qualified'))


@pytest.mark.parametrize('mutation',['plate','owner','layer','datatype','net','subgrid','recipe','rlq','duplicate',
    'hole','lost_input','lost_first','lost_second','lost_c13','foreign_metal','foreign_filler','foreign_cut',
    'grid','rule_grid','extension_short','extension_subgrid','case','no_room'])
def test_source_and_complete_foreign_geometry_cannot_be_waived(geometry,mutation):
    parent,scene,stack,rule=geometry;matching=subject._matching(parent);pins=matching['current_primitives']['terminals']
    pin=next(p for p in pins if p['id']==subject.SOURCE);extension=12.
    if mutation=='plate':pin['circuit_binding']['pin']='MINUS'
    elif mutation=='owner':pin['device_id']='pa_ch_00.XS2_C12'
    elif mutation=='layer':pin['gds_layer']=67
    elif mutation=='datatype':pin['datatype']=0
    elif mutation=='net':pin['circuit_binding']['net']='S1_MATCH'
    elif mutation=='subgrid':pin['polygon_um'][0][0]+=.001
    elif mutation=='recipe':matching['selected_request']['input_matching']['synthetic_selected_dimensions'][0]+=1
    elif mutation=='rlq':next(p for p in matching['topology']['leaves'] if p['id']=='RS1_RLQ')['terminals'][1]='S1_MATCH'
    elif mutation=='duplicate':pins.append(deepcopy(pin))
    elif mutation=='hole':
        next(s for s in scene['flattened_shapes'] if s['id'].startswith(subject.SOURCE+'.'))['holes_um']=[[[103.,63.],[105.,63.],[105.,65.],[103.,65.]]]
    elif mutation.startswith('lost_'):
        prefix={'lost_input':'input_matching.stack.Via1.','lost_first':'interstage.stack.Via1.',
            'lost_second':'second_interstage.stack.Via1.','lost_c13':'c13.plus.stack.Via1.'}[mutation]
        scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if not s['id'].startswith(prefix)]
    elif mutation.startswith('foreign_'):
        import pya
        key={'foreign_metal':'TopMetal1','foreign_filler':'TopMetal1_filler','foreign_cut':'TopVia2'}[mutation]
        scene['flattened_shapes']+=subject.assembly._shape('foreign',rule['masks'][key],pya.Region(pya.Box(0,0,30000,20000)),.005)
    elif mutation=='grid':scene['source']['precision_m']*=2
    elif mutation=='rule_grid':rule['grid_um']=.001
    elif mutation=='extension_short':extension=.1
    elif mutation=='extension_subgrid':extension=12.001
    elif mutation=='no_room':matching['reservation_size_dbu']=[1,1]
    try:result=subject.plan(scene,parent,stack,rule=rule,case='unknown' if mutation=='case' else 'positive',extension_um=extension)
    except ValueError:return
    assert result['status']=='blocked' and not result['new_polygons'] and not result['native_queries']


def native_pair(case='positive'):
    _,baseline,matched=prior.native_pair('positive')
    current=deepcopy(baseline)
    current['request_binding'].update(request_id='access_request',attempt_id='access_attempt',nonce='access_nonce',geometry_artifact_id='access_geometry')
    current['input_matching_observations']=deepcopy(baseline['route_observations'])
    landing=dict(id=subject.LANDING,polygon_um=[[0.,3.],[1.,3.],[1.,4.],[0.,4.]],holes_um=[],
        layer='TopMetal1',gds_layer=126,datatype=0,terminal='external_input_face',
        evidence=dict(kind='generated_external_metal_face',generator_version=subject.VERSION,
            source_terminal_id=subject.SOURCE,compact_device_terminal=False),
        circuit_binding=dict(device='input_access',pin='external',net='RF_IN',physical_net_verified=False),**subject._claims())
    source_net=baseline['pin_observations'][subject.SOURCE]['full_pin_net_ids'][0]
    landing_net=source_net if case=='positive' else 'separate_external_face'
    current['input_observation']=dict(support_status='OBSERVED',full_pin_net_ids=[landing_net],source_terminal=deepcopy(landing))
    q=dict(id='access_wire',symbol='topmetal1_con',layer_id='gds:126:0',outer_um=deepcopy(landing['polygon_um']),holes_um=[],
        expected_endpoint=subject.SOURCE if case=='positive' else subject.LANDING)
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=[landing_net]))]
    record=dict(case=case,artifact_id='access_geometry',source_binding={'design_revision_id':'revision8'},dbu_um=.005,
        source_request_binding=deepcopy(baseline['request_binding']),plan=dict(native_queries=[q],landing=landing),parent=matched)
    return baseline,current,record


@pytest.mark.parametrize('case',subject.CASES)
def test_full_eleven_device_partition_and_separate_landing_control(case):
    baseline,current,record=native_pair(case);before=deepcopy((baseline,current,record))
    report=subject.assess_native(baseline,current,record)
    assert report['expected_topology_observed'],report
    assert report['input_face_same_saved_net'] is (case=='positive') and report['device_count']==11
    assert (baseline,current,record)==before
    assert all(report[k] is False for k in ('physical_qualified','rf_qualified','adopted','is_wave_port','external_source_connected','external_return_connected'))
    record['case']='wire_gap' if case=='positive' else 'positive'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['cq_short','r1_short','rlq','body','input','first','second','c13','emitter','output',
    'parameter','missing_device','duplicate_device','pin','landing_missing','landing_move','landing_split','landing_wrong_net',
    'route_missing','route_polygon','route_net','old_input','old_c13','old_first','old_second','retained_missing','retained_net',
    'old_hole','symbol','profile','attempt','artifact','revision','component','native_grid','source_grid'])
def test_device_count_alone_cannot_admit_damage_or_forged_access(mutation):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in current['assessment']['occurrence_matches']}
    def role(identity,name):return next(t for d in current['saved_inventory']['devices'] if d['id']==matches[identity] for t in d['terminals'] if t['role']==name)
    changes={'cq_short':('XS1_CQ','mim_top'),'r1_short':('XS1_R1','rhigh_2'),'rlq':('LS1_LQ','inductor_1'),
        'input':('XS1_R1','rhigh_1'),'first':('XC_INT','mim_top'),
        'second':('XC_INT','mim_btm'),'c13':('XS2_C13','mim_btm')}
    if mutation=='body':
        # S is a singleton in this fixture. Renaming its saved cluster alone
        # changes no connectivity; this negative creates an actual RF short.
        role('XS1_npn13G3','S')['net_id']=current['pin_observations'][subject.SOURCE]['full_pin_net_ids'][0]
    elif mutation in changes:role(*changes[mutation])['net_id']='foreign_changed_net'
    elif mutation=='parameter':current['saved_inventory']['devices'][0]['parameters'][0]['value']=2.
    elif mutation=='missing_device':current['saved_inventory']['devices'].pop()
    elif mutation=='duplicate_device':current['saved_inventory']['devices'][-1]['id']=current['saved_inventory']['devices'][0]['id']
    elif mutation=='pin':current['pin_observations'][subject.SOURCE]['full_pin_net_ids']=[]
    elif mutation=='landing_missing':current['input_observation']['full_pin_net_ids']=[]
    elif mutation=='landing_move':current['input_observation']['source_terminal']['polygon_um'][0][0]+=.005
    elif mutation=='landing_split':current['input_observation']['full_pin_net_ids'].append('other')
    elif mutation=='landing_wrong_net':current['input_observation']['full_pin_net_ids']=['other']
    elif mutation=='route_missing':current['route_observations']=[]
    elif mutation=='route_polygon':current['route_observations'][0]['query']['outer_um'][0][0]+=.005
    elif mutation=='route_net':current['route_observations'][0]['support']['net_ids']=['other']
    elif mutation in ('old_input','old_c13','old_first','old_second'):
        current[{'old_input':'input_matching_observations','old_c13':'c13_observations','old_first':'first_leg_observations','old_second':'second_leg_observations'}[mutation]]=[]
    elif mutation=='retained_missing':current['retained_route_observations']=[]
    elif mutation=='retained_net':current['retained_route_observations'][0]['support']['net_ids']=['other']
    elif mutation=='old_hole':baseline['native_contact_regions'][0]['polygons'][0]['holes_dbu']=[[[50,50],[150,50],[150,150],[50,150]]]
    elif mutation=='emitter':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif mutation=='output':current['output_observation']['source_terminal']['id']='other'
    elif mutation=='symbol':current['unavailable_conductor_symbols']=['topmetal1_con']
    elif mutation=='attempt':current['request_binding']['attempt_id']=baseline['request_binding']['attempt_id']
    elif mutation=='native_grid':current['request_binding']['dbu_um']=.005
    elif mutation=='source_grid':record['dbu_um']=.001
    else:current['request_binding'][{'profile':'profile_id','artifact':'geometry_artifact_id','revision':'source_revision_id','component':'component_id'}[mutation]]='wrong'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('case',subject.CASES)
@pytest.mark.parametrize('change',['rename_only','body_to_body','shared_body_split','missing_body','unknown_body','landing_to_body'])
def test_body_partition_preserves_isolation_and_shared_domains_not_cluster_spelling(case,change):
    baseline,current,record=native_pair(case)
    def body(report,identity):
        matches={m['source_occurrence_id']:m['native_device_ids'][0] for m in report['assessment']['occurrence_matches']}
        return next(d for d in report['saved_inventory']['devices'] if d['id']==matches[identity])
    def role(report,identity):return next(t for t in body(report,identity)['terminals'] if t['role']=='S')
    if change=='shared_body_split':
        for report in (baseline,current):role(report,'XS2_npn13G3')['net_id']=role(report,'XS1_npn13G3')['net_id']
    assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    if change=='rename_only':role(current,'XS1_npn13G3')['net_id']='independent_saved_cluster_name'
    elif change=='body_to_body':role(current,'XS2_npn13G3')['net_id']=role(current,'XS1_npn13G3')['net_id']
    elif change=='shared_body_split':role(current,'XS2_npn13G3')['net_id']='severed_body_domain'
    elif change=='missing_body':
        device=body(current,'XS1_npn13G3');device['terminals']=[t for t in device['terminals'] if t['role']!='S']
    elif change=='unknown_body':role(current,'XS1_npn13G3')['net_id']=None
    else:
        net=role(current,'XS1_npn13G3')['net_id'];current['input_observation']['full_pin_net_ids']=[net]
        current['route_observations'][0]['support']['net_ids']=[net]
    report=subject.assess_native(baseline,current,record)
    assert report['expected_topology_observed'] is (change=='rename_only'),report
    assert report['body_access_qualified'] is report['external_return_connected'] is report['physical_qualified'] is False


@pytest.mark.parametrize('mutation',['none','hole','split','layer','frame','duplicate','wave_port','reference','source','subgrid'])
def test_native_landing_uses_whole_finite_metal_and_source_grid(mutation):
    _,_,record=native_pair();face=record['plan']['landing']
    row=dict(id='actual_region',coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,
        native_layer_symbol=subject.base.reader.METALS['TopMetal1'],net_id='actual_net',
        polygons=[dict(outer_dbu=[[0,3000],[1000,3000],[1000,4000],[0,4000]],holes_dbu=[])])
    regions=[row]
    assert subject.observe_landing(face,regions,source_dbu_um=.005,native_dbu_um=.001)['full_pin_net_ids']==['actual_net']
    if mutation=='hole':row['polygons'][0]['holes_dbu']=[[[100,3100],[200,3100],[200,3200],[100,3200]]]
    elif mutation=='split':
        row['polygons'][0]['outer_dbu']=[[0,3000],[500,3000],[500,4000],[0,4000]]
        other=deepcopy(row);other.update(id='other',net_id='other_net');other['polygons'][0]['outer_dbu']=[[500,3000],[1000,3000],[1000,4000],[500,4000]];regions.append(other)
    elif mutation=='layer':row['native_layer_symbol']='metal5_con'
    elif mutation=='frame':row['coordinate_frame']='OTHER'
    elif mutation=='duplicate':regions.append(deepcopy(row))
    elif mutation=='wave_port':face['is_wave_port']=True
    elif mutation=='reference':face['reference_terminal_id']='made_up'
    elif mutation=='source':face['evidence']['source_terminal_id']=subject.input_route.MINUS
    elif mutation=='subgrid':face['polygon_um'][0][0]=.001
    if mutation in ('frame','duplicate','wave_port','reference','source','subgrid'):
        with pytest.raises(ValueError):subject.observe_landing(face,regions,source_dbu_um=.005,native_dbu_um=.001)
    else:
        result=subject.observe_landing(face,regions,source_dbu_um=.005,native_dbu_um=.001)
        assert result['support_status']==('OBSERVED' if mutation=='none' else 'UNKNOWN')


def admission_fixture(tmp_path,monkeypatch):
    """Actual IO orchestration with explicitly synthetic lower native readers."""
    source=tmp_path/'positive';saved=tmp_path/'saved';rules=tmp_path/'rules'
    for p in (source,saved,rules,rules/'deck'):p.mkdir(exist_ok=True)
    (source/subject.input_route.GDS).write_bytes(b'SYNTHETIC INPUT locator only')
    for name in ('execution.yaml','technology.json','versions.txt'):(rules/name).write_text('synthetic',encoding='utf-8')
    witness=subject.base.reader._Witness();witness.tree(source)
    polygon=lambda name:dict(id=name,outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[])
    shapes=[polygon('metal'),polygon('input_matching.stack.Via1.0')];actual={};done=[]
    for case in ('positive','missing_via1'):
        path=source if case=='positive' else tmp_path/case;path.mkdir(exist_ok=True)
        native=tmp_path/('native_'+case);native.mkdir()
        plan=dict(new_polygons=deepcopy(shapes if case=='positive' else shapes[:1]),
            omitted_polygon=None if case=='positive' else [{k:deepcopy(shapes[1][k]) for k in ('outer_um','holes_um')}],
            source_terminals=['same'],terminal_ids=['same'],stack_center_um=[1.,1.],resistor_access={},minus_access={})
        record=dict(case=case,artifact_id=case,parent={},source_binding={'design_revision_id':'r8'},source_root=str(tmp_path),
            source_readback_root=str(tmp_path),source_artifact_id='c13',source_request_binding={},pdk_source='synthetic',
            dbu_um=.005,top_cell=subject.base.source.TOP,plan=plan)
        binding={k:case+'_'+k for k in ('request_id','attempt_id','nonce','geometry_artifact_id')}
        value=dict(source=record,observation=dict(native_root=str(native),source_root=str(path),request_binding=binding),
            summary=dict(case=case,expected_topology_observed=True,device_count=11,input_minus_resistor_plus_same_saved_net=case=='positive'))
        actual[str(native)]=value;done.append(deepcopy(value['summary']));yaml_io.write_yaml(saved/(case+'.yaml'),value)
    profile={'profile_id':'synthetic'}
    selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0,
        raw_refs={'execution':str(rules/'execution.yaml')})
    rule=dict(job_dir=str(rules),source_layout=str(source/subject.input_route.GDS),top_cell=subject.base.source.TOP,
        rule_set='main_core',scope='rfic_component',profile=profile,
        source_binding=dict(design_revision_id='r8',artifact_id='positive',component_id='pa_ch_00'),
        source_deck=str(rules/'deck'),source_technology=str(rules/'technology.json'),source_versions=str(rules/'versions.txt'))
    yaml_io.write_yaml(rules/'process-rule-plan.yaml',rule);yaml_io.write_yaml(rules/'process-rule-result.yaml',selected)
    yaml_io.write_yaml(saved/'summary.yaml',dict(cases=done,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False))
    calls=[]
    def inspect(native,path):calls.append((native,path));return deepcopy(actual[str(native)])
    owner=SimpleNamespace(_witness=witness,_profile=profile,inspect_native=inspect,check=witness.current)
    monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:deepcopy(selected))
    return owner,source,saved,rules,actual,calls


def test_both_actual_parent_readers_and_rule_recollection_are_required(tmp_path,monkeypatch):
    owner,source,saved,_,_,calls=admission_fixture(tmp_path,monkeypatch)
    positive,records=subject._admit_input(owner,source,saved)
    assert len(calls)==2 and [r['case'] for r in records]==['positive','missing_via1']
    assert positive['source']['artifact_id']=='positive'


@pytest.mark.parametrize('mutation',['missing_control','forged_native','false_causal','same_nonce','foreign_parent','cut','route',
    'wrong_source','wrong_profile','failed_rule','forged_summary','source_mutates'])
def test_input_evidence_and_source_currentness_cannot_be_substituted(tmp_path,monkeypatch,mutation):
    owner,source,saved,rules,actual,_=admission_fixture(tmp_path,monkeypatch);path=saved/'missing_via1.yaml'
    if mutation=='missing_control':path.unlink()
    elif mutation in ('forged_native','false_causal','same_nonce','foreign_parent','cut','route'):
        row=actual[str(tmp_path/'native_missing_via1')]
        if mutation=='forged_native':row['summary']['expected_topology_observed']=False
        elif mutation=='false_causal':row['summary']['input_minus_resistor_plus_same_saved_net']=True
        elif mutation=='same_nonce':row['observation']['request_binding']['nonce']='positive_nonce'
        elif mutation=='foreign_parent':row['source']['parent']={'other':True}
        elif mutation=='cut':row['source']['plan']['omitted_polygon'][0]['outer_um'][0][0]+=.005
        else:row['source']['plan']['stack_center_um']=[2.,2.]
        yaml_io.write_yaml(path,row,overwrite=True)
    elif mutation in ('wrong_source','wrong_profile'):
        row=yaml_io.read_yaml(rules/'process-rule-plan.yaml')
        if mutation=='wrong_source':row['source_layout']=str(path)
        else:row['profile']={'profile_id':'other'}
        yaml_io.write_yaml(rules/'process-rule-plan.yaml',row,overwrite=True)
    elif mutation=='failed_rule':monkeypatch.setattr(subject.process_rule_check,'collect',lambda p:{'rule_status':'VIOLATIONS'})
    elif mutation=='forged_summary':
        row=yaml_io.read_yaml(saved/'summary.yaml');row['cases'][0]['device_count']=12;yaml_io.write_yaml(saved/'summary.yaml',row,overwrite=True)
    else:
        inspect=owner.inspect_native
        def change(*args):
            value=inspect(*args);(source/subject.input_route.GDS).write_bytes(b'x'*len(b'SYNTHETIC INPUT locator only'));return value
        owner.inspect_native=change
    with pytest.raises((ValueError,FileNotFoundError)):subject._admit_input(owner,source,saved)


def writer(tmp_path,monkeypatch):
    import pya
    source=tmp_path/'input';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    (source/'intended.sp').write_bytes(b'* synthetic exact eleven-device circuit\n')
    witness=subject.base.reader._Witness();witness.tree(source);witness.tree(saved)
    op=object.__new__(subject._Operation);op._owner=SimpleNamespace(check=witness.current)
    op._source=source;op._readback=saved;op._witness=witness;op._closed=False;op._identities={};op._profile={}
    def render(*,artifact_id,case,extension_um):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP);old=kl.create_cell('old')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        old.shapes(kl.layer(8,0)).insert(polygon);old.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(old.cell_index(),pya.Trans(200,300)))
        return dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact_id,case=case,
            source_root=str(source),source_readback_root=str(saved),plan=dict(status='screened_input_access',extension_um=extension_um)),kl,top
    monkeypatch.setattr(op,'_render',render);return op,source


@pytest.mark.parametrize('mutation',['mask','text','hierarchy','circuit','source_bytes','source_member','case','extension'])
def test_publication_reopen_preserves_complete_geometry_circuit_and_lifetime(tmp_path,monkeypatch,mutation):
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
    else:
        if mutation=='case':record['case']='wire_gap'
        else:record['plan']['extension_um']=13.
        yaml_io.write_yaml(out/subject.FILE,record,overwrite=True)
    with pytest.raises(ValueError):op.verify(out)


def test_missing_future_input_evidence_cannot_publish_source(tmp_path):
    with pytest.raises(FileNotFoundError):subject.build(tmp_path/'missing',tmp_path/'saved',tmp_path/'out',artifact_id='new')
    assert not (tmp_path/'out').exists()


def test_foreign_profile_cancels_private_operation_before_native_output(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch);out=tmp_path/'new';op.build(out,artifact_id='new')
    with pytest.raises(ValueError,match='exact admitted native profile'):op.prepare_native(out,tmp_path/'native',profile={'other':True})
    assert op._closed and not (tmp_path/'native').exists()
    with pytest.raises(ValueError,match='closed'):op.verify(out)


def test_cancellation_is_terminal_and_preserves_original_source(tmp_path,monkeypatch):
    op,source=writer(tmp_path,monkeypatch);original=(source/'intended.sp').read_bytes()
    def stop():raise InterruptedError('synthetic cancellation')
    op._owner.check=stop
    with pytest.raises(InterruptedError):op.build(tmp_path/'new',artifact_id='new')
    assert op._closed and not (tmp_path/'new').exists() and (source/'intended.sp').read_bytes()==original
    op._owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):op.verify(tmp_path/'new')


def test_one_fresh_input_owner_exact_paths_and_no_closed_escape(tmp_path,monkeypatch):
    source=tmp_path/'input';source.mkdir();saved=tmp_path/'saved';saved.mkdir()
    parent=tmp_path/'feedback';parent.mkdir();parent_saved=tmp_path/'feedback_saved';parent_saved.mkdir()
    yaml_io.write_yaml(source/subject.input_route.FILE,dict(schema=subject.input_route.SCHEMA,version=subject.input_route.VERSION,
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
    monkeypatch.setattr(subject.input_route,'_operation',parent_operation);monkeypatch.setattr(subject,'_Operation',LocalOperation)
    with subject._operation(source,saved,cancelled=callback) as op:op.check()
    assert calls==[((str(parent),str(parent_saved)),{'cancelled':callback})] and closed==[True] and op._closed
    with pytest.raises(ValueError,match='closed'):op.check()
