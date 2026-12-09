"""Independent finite interstage geometry and source-bound native partitions.

Synthetic inventories are not native evidence. Actual retained-GDS planning is
an explicit opt-in and performs no native extraction or saved-database query.
"""
from copy import deepcopy
import os
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_interstage_route as subject


def process():
    path = Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not path.is_dir(): pytest.skip('Explicit local IHP process source unavailable')
    return path


def geometry():
    """Two finite intended endpoints, isolated capacitor MINUS and prior faces."""
    import pya
    rule = subject.assembly.rules(process()); dbu = .005
    shapes = []; pins = []
    def pin(identity, layer, role, net, box):
        region = pya.Region(pya.Box(*[round(v/dbu) for v in box]))
        shapes.extend(subject.assembly._shape(identity, rule['masks'][layer], region, dbu))
        p = dict(id=identity, device_id=identity.rsplit('.',1)[0], terminal=identity.rsplit('.',1)[1],
            layer=layer, physical_layer_id='process:'+layer, gds_layer=int(rule['masks'][layer].split(':')[1]), datatype=2,
            polygon_um=subject.base._polygons(region,dbu)[0]['outer_um'],
            anchor_um=[(box[0]+box[2])/2,(box[1]+box[3])/2],
            circuit_binding=dict(pin=role,net=net))
        pins.append(p); return p
    pin(subject.COLLECTOR,'Metal1','c','S1_COLLECTOR',[10.,30.,28.5,30.44])
    pin(subject.PLUS,'TopMetal1','PLUS','S1_COLLECTOR',[40.,5.,48.,13.])
    pin(subject.MINUS,'Metal5','MINUS','S2_MATCH',[39.5,4.5,48.5,13.5])
    output = pin(subject.assembly.EXTERNAL,'Metal5','RF_OUT','RF_OUT',[70.,30.,73.,33.])
    parts=[]
    for stage in (1,2):
        landing=pin(f'pa_ch_00.emitter{stage}.landing','Metal2','E',f'S{stage}_EMITTER',[5.+stage*5,45.,7.+stage*5,47.])
        parts.append(dict(stage=stage,conductor_open=False,status='screened_local_emitter_access',landing=landing))
    prior=dict(schema=subject.emitter.PAIR_SCHEMA,version=subject.emitter.PAIR_VERSION,
        plan=dict(schema=subject.emitter.PAIR_SCHEMA,version=subject.emitter.PAIR_VERSION,open_stage=None,conductor_open=False,parts=parts))
    parent=dict(dbu_um=dbu,reservation_size_dbu=[16000,12000],
        current_primitives=dict(terminals=deepcopy(pins[:3]),occurrences=[dict(id='XC_INT',source_bbox_dbu=[7900,900,9700,2700],translation_dbu=[0,0])]),
        capacitor=dict(terminals=[]),plan=dict(external_face=output),prior_routes=prior,
        topology=dict(leaves=[dict(id='XC_INT',terminals=['S1_COLLECTOR','S2_MATCH'])]))
    scene=dict(source=dict(precision_m=dbu*1e-6),flattened_shapes=shapes)
    return parent,scene,subject.base.process_stack.manifest(process()),rule


def test_positive_and_control_are_same_path_with_one_exact_missing_cut():
    parent,scene,stack,rule=geometry(); before=deepcopy((parent,scene))
    positive=subject.plan(scene,parent,stack,rule=rule)
    control=subject.plan(scene,parent,stack,rule=rule,case='missing_via1')
    assert positive['status']=='screened_first_interstage_access',positive
    assert control['status']=='screened_first_interstage_access',control
    assert (parent,scene)==before
    assert control['stack_center_um']==positive['stack_center_um']
    assert control['new_polygons']==[p for p in positive['new_polygons'] if not p['id'].startswith('interstage.stack.Via1.')]
    assert len([p for p in positive['new_polygons'] if p['id'].startswith('interstage.stack.Via1.')])==1
    assert {q['expected_endpoint'] for q in positive['native_queries']}=={subject.COLLECTOR}
    assert {q['expected_endpoint'] for q in control['native_queries']}=={subject.COLLECTOR,subject.PLUS}
    assert positive['source_terminals']==control['source_terminals']==list(subject._endpoints(parent))
    assert positive['physical_qualified'] is positive['rf_qualified'] is False


@pytest.mark.parametrize('change',['pin_layer','pin_owner','pin_net','second_leg','duplicate_pin','missing_pin','hole','foreign_metal','foreign_cut','grid','case'])
def test_actual_geometry_cannot_be_waived_or_relabelled(change):
    parent,scene,stack,rule=geometry()
    if change=='case':
        with pytest.raises(ValueError): subject.plan(scene,parent,stack,rule=rule,case=True)
        return
    if change=='grid':scene['source']['precision_m']*=2
    elif change=='pin_layer':parent['current_primitives']['terminals'][0]['gds_layer']=10
    elif change=='pin_owner':parent['current_primitives']['terminals'][0]['device_id']='pa_ch_00.XS2_npn13G3'
    elif change=='pin_net':parent['current_primitives']['terminals'][1]['circuit_binding']['net']='RF_OUT'
    elif change=='second_leg':parent['topology']['leaves'][0]['terminals'][1]='S2_BASE'
    elif change=='duplicate_pin':parent['current_primitives']['terminals'].append(deepcopy(parent['current_primitives']['terminals'][0]))
    elif change=='missing_pin':parent['current_primitives']['terminals'].pop(0)
    elif change=='hole':
        row=next(r for r in scene['flattened_shapes'] if r['id'].startswith(subject.PLUS+'.'))
        row['holes_um']=[[[43.,8.],[45.,8.],[45.,10.],[43.,10.]]]
    else:
        import pya
        mask=rule['masks']['TopMetal1' if change=='foreign_metal' else 'TopVia1']
        scene['flattened_shapes']+=subject.assembly._shape('foreign',mask,pya.Region(pya.Box(0,0,16000,12000)),.005)
    try:value=subject.plan(scene,parent,stack,rule=rule)
    except ValueError:return
    assert value['status']=='blocked' and not value['new_polygons'],value


def native_pair(case='positive'):
    ids=['XS1_npn13G3','XS2_npn13G3','XS1_CQ','XS1_C13','XS2_C13','XC_INT','XS2_C12','XS1_R1','XS2_R1','LS1_LQ','LS2_LQ']
    devices=[];matches=[];pins={}
    for index,identity in enumerate(ids):
        family='npn13G2' if 'npn13G3' in identity else 'rhigh' if '_R1' in identity else 'inductor' if identity.startswith('LS') else 'cap_cmim'
        roles=subject.base.reader.ALL_ROLES[family]
        terminals=[dict(role=role,net_id=f'n{index}.{role}') for role in roles]
        devices.append(dict(id=f'd{index}',family=family,parameters=[dict(name='synthetic',value=1.,unit='1')],terminals=terminals))
        matches.append(dict(source_occurrence_id=identity,native_device_ids=[f'd{index}']))
    def net(identity,role):return next(t['net_id'] for d,m in zip(devices,matches) if m['source_occurrence_id']==identity for t in d['terminals'] if t['role']==role)
    for pin,ident,role in [(subject.COLLECTOR,'XS1_npn13G3','C'),(subject.PLUS,'XC_INT','mim_top'),(subject.MINUS,'XC_INT','mim_btm')]:
        pins[pin]=dict(full_pin_net_ids=[net(ident,role)])
    binding=dict(request_id='old_request',attempt_id='old_attempt',nonce='old_nonce',geometry_artifact_id='old_geometry',source_revision_id='revision8',component_id='pa_ch_00',profile_id='synthetic_profile',top_cell='synthetic_top',dbu_um=.005)
    def face(identity,n):return dict(source_terminal={'id':identity},support_status='OBSERVED',full_pin_net_ids=[n])
    baseline=dict(request_binding=binding,saved_inventory={'devices':devices},assessment=dict(status='PASS',occurrence_matches=matches),pin_observations=pins,
        prior_emitter_landings={str(s):face('emitter'+str(s),net(f'XS{s}_npn13G3','E')) for s in (1,2)},
        output_observation=face('output',net('XS2_C12','mim_btm')),unavailable_conductor_symbols=[])
    current=deepcopy(baseline);current['request_binding'].update(request_id='new_request',attempt_id='new_attempt',nonce='new_nonce',geometry_artifact_id='new_geometry')
    if case=='positive':
        previous=net('XC_INT','mim_top');target=net('XS1_npn13G3','C')
        for d in current['saved_inventory']['devices']:
            for t in d['terminals']:
                if t['net_id']==previous:t['net_id']=target
        current['pin_observations'][subject.PLUS]['full_pin_net_ids']=[target]
    queries=[dict(id='new.metal',layer_id='gds:8:0',symbol='metal1_con',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint=subject.COLLECTOR)]
    record=dict(case=case,source_request_binding=deepcopy(binding),source_binding={'design_revision_id':binding['source_revision_id']},artifact_id='new_geometry',plan=dict(native_queries=queries))
    current['route_observations']=[dict(query=deepcopy(queries[0]),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=[net('XS1_npn13G3','C')]))]
    return baseline,current,record


@pytest.mark.parametrize('case',['positive','missing_via1'])
def test_full_eleven_device_partition_and_control_are_independent(case):
    baseline,current,record=native_pair(case)
    result=subject.assess_native(baseline,current,record)
    assert result['expected_topology_observed'],result
    assert result['collector_interstage_plus_same_saved_net'] is (case=='positive')
    assert result['device_count']==11
    assert all(result[k] is False for k in ('physical_qualified','rf_qualified','adopted','body_access_qualified','second_interstage_leg_connected'))
    record['case']='missing_via1' if case=='positive' else 'positive'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


@pytest.mark.parametrize('change',['body_short','second_leg_short','dimension','duplicate_device','missing_device','lost_pin','lost_face','face_relabel','missing_query','query_hole','unsupported','old_attempt','old_artifact','wrong_revision'])
def test_native_mutations_do_not_hide_behind_passed_recognition(change):
    baseline,current,record=native_pair();assert subject.assess_native(baseline,current,record)['expected_topology_observed']
    if change=='body_short':current['saved_inventory']['devices'][1]['terminals'][-1]['net_id']=current['saved_inventory']['devices'][0]['terminals'][-1]['net_id']
    elif change=='second_leg_short':current['saved_inventory']['devices'][5]['terminals'][1]['net_id']=current['saved_inventory']['devices'][0]['terminals'][0]['net_id']
    elif change=='dimension':current['saved_inventory']['devices'][2]['parameters'][0]['value']=2.
    elif change=='duplicate_device':current['saved_inventory']['devices'][2]['id']=current['saved_inventory']['devices'][1]['id']
    elif change=='missing_device':current['saved_inventory']['devices'].pop()
    elif change=='lost_pin':current['pin_observations'][subject.PLUS]['full_pin_net_ids']=[]
    elif change=='lost_face':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif change=='face_relabel':current['output_observation']['source_terminal']['id']='other'
    elif change=='missing_query':current['route_observations']=[]
    elif change=='query_hole':current['route_observations'][0]['query']['holes_um']=[[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]]
    elif change=='unsupported':current['unavailable_conductor_symbols']=['metal1_con']
    elif change=='old_attempt':current['request_binding']['attempt_id']=baseline['request_binding']['attempt_id']
    elif change=='old_artifact':current['request_binding']['geometry_artifact_id']=baseline['request_binding']['geometry_artifact_id']
    else:current['request_binding']['source_revision_id']='revision9'
    assert not subject.assess_native(baseline,current,record)['expected_topology_observed']


def test_full_polygon_support_rejects_hole_one_dbu_gap_and_wrong_layer():
    query=dict(id='q',symbol='metal1_con',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint=subject.COLLECTOR)
    polygon=dict(outer_dbu=[[0,0],[200,0],[200,200],[0,200]],holes_dbu=[])
    regions=[dict(native_layer_symbol='metal1_con',net_id='n',polygons=[polygon])]
    good=subject.observe_route({'native_queries':[query]},regions,source_dbu_um=.005,native_dbu_um=.005)
    assert good[0]['support']['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
    for mutation in ('hole','gap','layer'):
        altered=deepcopy(regions)
        if mutation=='hole':altered[0]['polygons'][0]['holes_dbu']=[[[50,50],[150,50],[150,150],[50,150]]]
        elif mutation=='gap':altered[0]['polygons'][0]['outer_dbu']=[[0,0],[199,0],[199,200],[0,200]]
        else:altered[0]['native_layer_symbol']='metal2_con'
        assert subject.observe_route({'native_queries':[query]},altered,source_dbu_um=.005,native_dbu_um=.005)[0]['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'


def test_source_admission_failure_precedes_publication(tmp_path,monkeypatch):
    called=[]
    def refused(*args):called.append(True);raise ValueError('Current independent control required')
    monkeypatch.setattr(subject,'_admit',refused)
    with pytest.raises(ValueError,match='independent control'):
        subject.build(tmp_path,tmp_path,tmp_path/'out',artifact_id='new')
    assert called==[True] and not (tmp_path/'out').exists()


@pytest.mark.parametrize('mutation',['bytes','membership','cancel'])
def test_publication_retains_operation_private_currentness(tmp_path,monkeypatch,mutation):
    source=tmp_path/'source';source.mkdir();(source/'intended.sp').write_bytes(b'* Generated synthetic\n')
    ancestor=source/'ancestor';ancestor.write_bytes(b'original')
    def inputs(*args,**kwargs):
        witness=subject.base.reader._Witness();witness.tree(source)
        row=dict(schema=subject.SCHEMA,version=subject.VERSION,plan={'status':'blocked'},physical_qualified=False)
        return row,{}, {},witness,{}, {},None,None
    monkeypatch.setattr(subject,'_inputs',inputs)
    # Baseline first: the boundary really publishes a retained blocked record.
    subject.build(source,source,tmp_path/'baseline',artifact_id='baseline')
    assert (tmp_path/'baseline'/'intended.sp').read_bytes()==(source/'intended.sp').read_bytes()
    write=subject.yaml_io.write_yaml
    def changing(path,*args,**kwargs):
        write(path,*args,**kwargs)
        if mutation=='bytes':ancestor.write_bytes(b'mutation')  # Same byte count.
        elif mutation=='membership':(source/'late').write_bytes(b'new member')
        else:raise KeyboardInterrupt('owned operation cancelled')
    monkeypatch.setattr(subject.yaml_io,'write_yaml',changing)
    with pytest.raises(KeyboardInterrupt if mutation=='cancel' else ValueError):
        subject.build(source,source,tmp_path/'rejected',artifact_id='rejected')
    assert not (tmp_path/'rejected'/subject.GDS).exists()


def test_output_cannot_alias_any_captured_ancestor(tmp_path,monkeypatch):
    source=tmp_path/'source';source.mkdir();(source/'intended.sp').write_bytes(b'* Generated synthetic\n')
    witness=subject.base.reader._Witness();witness.tree(source)
    monkeypatch.setattr(subject,'_inputs',lambda *args,**kwargs: ({'plan':{'status':'blocked'}},{},{},witness,{},{},None,None))
    with pytest.raises(ValueError,match='overlaps'):
        subject.build(source,source,source/'new',artifact_id='new')
    assert not (source/'new').exists()


@pytest.mark.parametrize('change',['hole','text','transform','extra_mask'])
def test_whole_gds_comparison_keeps_source_holes_text_and_occurrences(tmp_path,change):
    import pya
    layout=pya.Layout();layout.dbu=.005;top=layout.create_cell(subject.base.source.TOP);cell=layout.create_cell('source_device')
    polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
    cell.shapes(layout.layer(8,0)).insert(polygon);cell.shapes(layout.layer(8,25)).insert(pya.Text('SOURCE',pya.Trans(10,10)))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(200,300)))
    output=tmp_path/'source.gds';top.write(str(output))
    subject.bias._compare_top(layout,top,output)
    altered=pya.Layout();altered.read(str(output));part=altered.cell('source_device')
    if change=='hole':part.shapes(altered.layer(8,0)).clear();part.shapes(altered.layer(8,0)).insert(pya.Box(0,0,100,100))
    elif change=='text':part.shapes(altered.layer(8,25)).clear();part.shapes(altered.layer(8,25)).insert(pya.Text('OTHER',pya.Trans(10,10)))
    elif change=='transform':next(altered.cell(subject.base.source.TOP).each_inst()).trans=pya.Trans(201,300)
    else:part.shapes(altered.layer(10,0)).insert(pya.Box(0,0,10,10))
    altered.write(str(output))
    with pytest.raises(ValueError):subject.bias._compare_top(layout,top,output)


def test_prepare_rejects_profile_or_blocked_source_before_request(tmp_path,monkeypatch):
    witness=subject.base.reader._Witness()
    record={'plan':{'status':'screened_first_interstage_access'}}
    monkeypatch.setattr(subject,'_verify',lambda *args:(record,{},{},witness,{},{'profile_id':'admitted'},None,None))
    def forbidden(*args,**kwargs):raise AssertionError('Invalid source reached extraction preparation')
    monkeypatch.setattr(subject.base.extraction_request,'prepare',forbidden)
    with pytest.raises(ValueError):subject.prepare_native(tmp_path,tmp_path/'job',profile={'profile_id':'other'})
    record['plan']['status']='blocked'
    with pytest.raises(ValueError):subject.prepare_native(tmp_path,tmp_path/'job',profile={'profile_id':'admitted'})
    assert not (tmp_path/'job').exists()


def test_new_artifact_cannot_reuse_already_admitted_matching_control(tmp_path,monkeypatch):
    """Public build must reject the old control identity before route planning."""
    source=tmp_path/'source';source.mkdir();readback=tmp_path/'readback';readback.mkdir()
    for case,identity in [('positive','matching_positive'),('missing_via1','matching_control')]:
        yaml_io.write_yaml(readback/(case+'.yaml'),dict(source={'artifact_id':identity},observation={'request_binding':{'geometry_artifact_id':identity}}))
    witness=subject.base.reader._Witness();witness.tree(readback);witness.tree(source)
    parent=dict(artifact_id='matching_positive',pdk_source=str(tmp_path))
    original=dict(artifact_id='original_ten')
    baseline=dict(request_binding={'geometry_artifact_id':'matching_positive'})
    monkeypatch.setattr(subject,'_admit',lambda *args:(parent,original,{},witness,baseline,{}))
    def no_planning(*args):raise AssertionError('Old control artifact reached new route planning')
    monkeypatch.setattr(subject.base,'_process_inputs',no_planning)
    with pytest.raises(ValueError,match='independently identified'):
        subject.build(source,readback,tmp_path/'rejected',artifact_id='matching_control')
    assert not (tmp_path/'rejected').exists()


def test_matching_profile_is_parsed_from_captured_bytes_not_a_transient_reread(tmp_path,monkeypatch):
    """Real YAML parser + real private witness, only expensive admission mocked."""
    native=tmp_path/'native';native.mkdir();profile_path=native/'extraction-plan.yaml'
    expected={'profile_id':'captured_profile','families':['npn13G2']}
    yaml_io.write_yaml(profile_path,{'profile':expected});captured=profile_path.read_bytes()
    witness=subject.base.reader._Witness();witness.tree(native)
    parent={};baseline={'native_root':str(native)}
    monkeypatch.setattr(subject.bias,'_admit_matching_pair',lambda *args,**kwargs:(parent,{},{},witness,baseline))
    monkeypatch.setattr(subject,'_endpoints',lambda *args:None)
    ordinary=yaml_io.read_yaml
    def transient(path,*args,**kwargs):
        if Path(path)==profile_path:
            profile_path.write_text('profile:\n  profile_id: transient_replacement\n',encoding='utf-8')
            try:return ordinary(path,*args,**kwargs)
            finally:profile_path.write_bytes(captured)
        return ordinary(path,*args,**kwargs)
    monkeypatch.setattr(subject.yaml_io,'read_yaml',transient)
    admitted=subject._admit(tmp_path,tmp_path)
    assert profile_path.read_bytes()==captured
    assert admitted[-1]==expected


@pytest.mark.parametrize('suffix,raw,expected',[
    ('.yaml', b'\xef\xbb\xbfflag: true\ncount: 3\nquoted: "03"\nnothing: null\nitems: [1, false]\n',
     {'flag':True,'count':3,'quoted':'03','nothing':None,'items':[1,False]}),
    ('.json', b'{"flag":true,"count":3,"quoted":"03","nothing":null,"items":[1,false]}',
     {'flag':True,'count':3,'quoted':'03','nothing':None,'items':[1,False]}),
])
def test_captured_parsers_keep_types_fresh_objects_and_exact_byte_limit(tmp_path,monkeypatch,suffix,raw,expected):
    path=tmp_path/('record'+suffix);path.write_bytes(raw)
    witness=subject.base.reader._Witness();witness.file(path)
    reader=subject._captured_yaml if suffix=='.yaml' else subject._captured_json
    def forbidden(*args,**kwargs):raise AssertionError('Captured parser performed a second disk read')
    monkeypatch.setattr(Path,'read_bytes',forbidden)
    first=reader(witness,path,max_bytes=len(raw))
    assert first==expected and type(first['flag']) is bool and type(first['count']) is int
    first['items'].append('changed')
    assert reader(witness,path,max_bytes=len(raw))==expected
    with pytest.raises(ValueError,match='byte limit'):reader(witness,path,max_bytes=len(raw)-1)


@pytest.mark.parametrize('raw',[b'not: json\n',b'\xef\xbb\xbf{"value":1}',b'{"value":\xff}'])
def test_captured_raw_json_never_falls_back_to_yaml_or_accepts_new_encoding(tmp_path,raw):
    path=tmp_path/'raw.json';path.write_bytes(raw);witness=subject.base.reader._Witness();witness.file(path)
    with pytest.raises((ValueError,UnicodeError)):subject._captured_json(witness,path,max_bytes=len(raw))


def test_captured_yaml_keeps_depth_gate_and_missing_capture_fails_closed(tmp_path):
    path=tmp_path/'record.yaml';path.write_bytes(b'items: '+b'['*70+b'0'+b']'*70+b'\n')
    witness=subject.base.reader._Witness()
    with pytest.raises(ValueError,match='not captured'):subject._captured_yaml(witness,path)
    assert not witness.files
    witness.file(path)
    with pytest.raises(ValueError):subject._captured_yaml(witness,path)


def test_reserved_identity_uses_only_admitted_captured_reports_and_prior_rows(tmp_path):
    readback=tmp_path/'readback';readback.mkdir()
    for case,identity in [('positive','matching_positive'),('missing_via1','matching_control')]:
        yaml_io.write_yaml(readback/(case+'.yaml'),dict(source={'artifact_id':identity},observation={'request_binding':{'geometry_artifact_id':identity}},
            opaque_diagnostic={'artifact_id':'unrelated_diagnostic_locator'}))
    witness=subject.base.reader._Witness();witness.tree(readback)
    parent={'artifact_id':'matching_positive'};original={'artifact_id':'old_source'}
    baseline={'request_binding':{'geometry_artifact_id':'matching_positive'}}
    rows={'omitted_c_int':{'request_binding':{'geometry_artifact_id':'old_omission'}}}
    expected={'matching_positive','matching_control','old_source','old_omission'}
    assert subject._reserved_artifacts(parent,original,rows,baseline,readback,witness)==expected
    # A transient current-path replacement cannot add or erase identity authority.
    yaml_io.write_yaml(readback/'missing_via1.yaml',{'source':{'artifact_id':'transient'}},overwrite=True)
    assert subject._reserved_artifacts(parent,original,rows,baseline,readback,witness)==expected
    assert 'unrelated_diagnostic_locator' not in expected
    with pytest.raises(ValueError):witness.current()


def test_conflicting_captured_matching_identity_is_rejected(tmp_path):
    readback=tmp_path/'readback';readback.mkdir()
    for case in ('positive','missing_via1'):
        yaml_io.write_yaml(readback/(case+'.yaml'),dict(source={'artifact_id':'source'},observation={'request_binding':{'geometry_artifact_id':'different'}}))
    witness=subject.base.reader._Witness();witness.tree(readback)
    with pytest.raises(ValueError,match='identity differs'):
        subject._reserved_artifacts({'artifact_id':'p'},{'artifact_id':'o'},{},{'request_binding':{'geometry_artifact_id':'p'}},readback,witness)


def test_actual_retained_matching_scene_plan_only(tmp_path):
    value=os.environ.get('METACLAW_INTERSTAGE_MATCHING_SOURCE')
    if not value:pytest.skip('Explicit actual matching source planning opt-in required')
    import pya
    root=Path(value);parent=yaml_io.read_yaml(root/subject.matching.FILE,max_bytes=64*1024**2)
    layout=pya.Layout();layout.read(str(root/subject.matching.GDS));top=layout.cell(subject.base.source.TOP)
    assert parent['version']==subject.matching.FINITE_COLLECTOR_VERSION and parent['omit_via1'] is False
    scene=subject._scene(layout,top);rule=subject.assembly.rules(parent['pdk_source']);stack=subject.base.process_stack.manifest(parent['pdk_source'])
    before=deepcopy(scene)
    value=subject.plan(scene,parent,stack,rule=rule)
    yaml_io.write_yaml(tmp_path/'actual-interstage-plan.yaml',value,max_bytes=64*1024**2)
    assert scene==before
    assert value['status']=='screened_first_interstage_access',value
    control=subject.plan(scene,parent,stack,rule=rule,case='missing_via1')
    assert control['status']=='screened_first_interstage_access',control
    assert control['new_polygons']==[p for p in value['new_polygons'] if not p['id'].startswith('interstage.stack.Via1.')]


def operation_fixture(tmp_path, monkeypatch):
    """Real routing/GDS/currentness; only the expensive ancestor replay is stubbed.

    This deliberately synthetic ancestor is not a native eleven-device result.
    The fixture exercises the production publication and persisted comparison.
    """
    import pya
    parent, scene, stack, _ = geometry()
    source=tmp_path/'parent';source.mkdir();readback=tmp_path/'readback';readback.mkdir()
    parent.update(artifact_id='matching_parent', pdk_source=str(process()),
                  source_binding={'workspace_id':'synthetic_operation','revision':8})
    original={'artifact_id':'old_parent','source_binding':deepcopy(parent['source_binding'])}
    baseline={'request_binding':{'geometry_artifact_id':'matching_parent','request_id':'matching_native'}}
    profile={'profile_id':'synthetic_independent_admission'}
    layout=pya.Layout();layout.dbu=parent['dbu_um'];top=layout.create_cell(subject.base.source.TOP)
    for shape in scene['flattened_shapes']:
        _,layer,datatype=shape['layer_id'].split(':')
        for polygon in subject.base._region(shape,layout.dbu).each():
            top.shapes(layout.layer(int(layer),int(datatype))).insert(polygon)
    top.write(str(source/subject.matching.GDS))
    (source/'intended.sp').write_bytes(b'* Synthetic finite-geometry software fixture only\n')
    (source/'ancestor.txt').write_bytes(b'original')
    for case,identity in [('positive','matching_parent'),('missing_via1','matching_control')]:
        yaml_io.write_yaml(readback/(case+'.yaml'),dict(source={'artifact_id':identity},
            observation={'request_binding':{'geometry_artifact_id':identity}}))
    admissions=[]
    def admit(source_path,readback_path,*,cancelled=None):
        assert cancelled is None or callable(cancelled)
        admissions.append((Path(source_path).resolve(),Path(readback_path).resolve()))
        witness=subject.base.reader._Witness();witness.tree(source_path);witness.tree(readback_path)
        return deepcopy(parent),deepcopy(original),{},witness,deepcopy(baseline),deepcopy(profile)
    monkeypatch.setattr(subject,'_admit',admit)
    monkeypatch.setattr(subject.base,'_process_inputs',lambda *args:(None,deepcopy(stack)))
    return source,readback,admissions,profile


def test_operation_admits_once_but_reconstructs_and_compares_both_saved_cases(tmp_path,monkeypatch):
    source,readback,admissions,_=operation_fixture(tmp_path,monkeypatch)
    planning=[];comparisons=[];plan=subject.plan;compare=subject.bias._compare_top
    def planning_spy(*args,**kwargs):
        planning.append(kwargs['case']);return plan(*args,**kwargs)
    def comparison_spy(*args):
        comparisons.append(Path(args[-1]));return compare(*args)
    monkeypatch.setattr(subject,'plan',planning_spy);monkeypatch.setattr(subject.bias,'_compare_top',comparison_spy)
    with subject._operation(source,readback) as operation:
        parent=operation.parent();parent['source']['artifact_id']='caller_mutation'
        records=[]
        for case in ('positive','missing_via1'):
            destination=tmp_path/case
            record=operation.build(destination,artifact_id='new_'+case,case=case)
            records.append(deepcopy(record));assert record['plan']['status']=='screened_first_interstage_access'
            current=operation.verify(destination)
            assert current['source']==record and current['baseline']['request_binding']['geometry_artifact_id']=='matching_parent'
            current['source']['parent']['artifact_id']='caller_mutation'
            record['parent']['artifact_id']='another_caller_mutation'
        assert operation.parent()['source']['artifact_id']=='matching_parent'
        assert records[1]['plan']['new_polygons']==[r for r in records[0]['plan']['new_polygons']
            if not r['id'].startswith('interstage.stack.Via1.')]
    assert admissions==[(source,readback)]
    assert planning==['positive','positive','missing_via1','missing_via1']
    assert comparisons==[tmp_path/'positive'/subject.GDS]*2+[tmp_path/'missing_via1'/subject.GDS]*2
    with pytest.raises(ValueError,match='closed'):operation.parent()


def test_operation_prepares_independent_case_requests_and_oracles(tmp_path,monkeypatch):
    source,readback,admissions,profile=operation_fixture(tmp_path,monkeypatch)
    requests=[]
    monkeypatch.setattr(subject,'_context',lambda record,original:{'case':record['case'],'artifact_id':record['artifact_id']})
    monkeypatch.setattr(subject,'_oracle',lambda record,original:{'artifact_id':record['artifact_id'],
        'source_terminals':deepcopy(record['plan']['source_terminals'])})
    def staged(*args,**kwargs):
        destination=Path(kwargs['destination']);destination.mkdir()
        request=dict(request_id='request_'+str(len(requests)),attempt_id='attempt_'+str(len(requests)),
            geometry_artifact_id=kwargs['geometry_artifact_id'],context=deepcopy(kwargs['context']))
        yaml_io.write_yaml(destination/'request.yaml',request);requests.append(deepcopy(request));return request
    monkeypatch.setattr(subject.base.extraction_request,'prepare',staged)
    with subject._operation(source,readback) as operation:
        for case in ('positive','missing_via1'):
            destination=tmp_path/case;job=tmp_path/(case+'_native')
            record=operation.build(destination,artifact_id='new_'+case,case=case)
            request=operation.prepare_native(destination,job,profile=profile)
            expected=yaml_io.read_yaml(job/'source-expectation.yaml')
            assert expected==dict(primitives=subject._oracle(record,{}),queries=record['plan']['native_queries'])
            assert request['geometry_artifact_id']==record['artifact_id']
        # Mutable execution outputs are intentionally outside this preparation
        # witness; their immutable source still is captured and checked.
        (tmp_path/'positive_native'/'execution-progress').write_text('new output')
        operation.check()
    assert len(admissions)==1
    assert len({r['request_id'] for r in requests})==len({r['attempt_id'] for r in requests})==2
    assert {r['context']['case'] for r in requests}=={'positive','missing_via1'}


@pytest.mark.parametrize('target',['ancestor','readback','source_bytes','source_membership'])
def test_operation_detects_mutation_and_cannot_recapture_it(tmp_path,monkeypatch,target):
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'positive'
    with pytest.raises(ValueError,match='changed'):
        with subject._operation(source,readback) as operation:
            operation.build(destination,artifact_id='new_positive');operation.verify(destination)
            if target=='ancestor':(source/'ancestor.txt').write_bytes(b'mutation')
            elif target=='readback':(readback/'new_assertion').write_bytes(b'not admitted')
            elif target=='source_bytes':(destination/'intended.sp').write_bytes(b'different circuit')
            else:(destination/'unadmitted_member').write_bytes(b'new member')
            operation.verify(destination)
    with pytest.raises(ValueError,match='closed'):operation.check()


def test_operation_rechecking_source_never_refreshes_its_membership_baseline(tmp_path,monkeypatch):
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'positive'
    with subject._operation(source,readback) as operation:
        operation.build(destination,artifact_id='new_positive')
        tree=subject.base.reader._Witness.tree
        def no_recapture(witness,path):
            if Path(path).absolute()==destination:pytest.fail('Existing source membership was recaptured')
            return tree(witness,path)
        monkeypatch.setattr(subject.base.reader._Witness,'tree',no_recapture)
        operation.verify(destination);operation.verify(destination)


def test_operation_inherited_process_reader_cannot_recapture_changed_ancestry(tmp_path,monkeypatch):
    actual_process_inputs=subject.base._process_inputs
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'positive'
    # Exercise the real inherited tree() call against an isolated temporary
    # process tree. Never alter the installed/local process source.
    pdk=tmp_path/'isolated_pdk'/'klayout'/'python'/'sg13g2_pycell_lib';pdk.mkdir(parents=True)
    tech=pdk.parent.parent/'tech';decks=tech/'drc'/'rule_decks';decks.mkdir(parents=True)
    (decks/'original.drc').write_text('# Synthetic admission boundary\n')
    for path in (pdk/'sg13g2_tech.json',tech/'xsect'/'sg13g2_for_EM.xs',tech/'sg13g2.lyp'):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
    admit=subject._admit
    def captured_process(*args):
        admitted=admit(*args);admitted[3].tree(decks);return admitted
    monkeypatch.setattr(subject,'_admit',captured_process)
    changed=[False]
    with pytest.raises(ValueError,match='tree changed'):
        with subject._operation(source,readback) as operation:
            operation.build(destination,artifact_id='new_positive')
            process_inputs=subject.base._process_inputs
            def changed_process_inputs(source_pdk,witness):
                if changed[0]:(decks/'late.drc').write_text('# Changed during the operation\n')
                with monkeypatch.context() as local:
                    local.setattr(subject.base.phase_return_join,'rules',lambda *args:{})
                    local.setattr(subject.base.process_stack,'manifest',lambda *args:{})
                    actual_process_inputs(pdk,witness)
                return process_inputs(source_pdk,witness)
            monkeypatch.setattr(subject.base,'_process_inputs',changed_process_inputs)
            operation.verify(destination)  # The unchanged inherited call succeeds.
            changed[0]=True
            operation.verify(destination)
    with pytest.raises(ValueError,match='closed'):operation.check()


@pytest.mark.parametrize('field',['source_root','source_readback_root'])
def test_operation_rejects_case_from_another_parent_before_reconstruction(tmp_path,monkeypatch,field):
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'foreign'
    record=subject.build(source,readback,destination,artifact_id='foreign')
    other=tmp_path/'other';other.mkdir();record[field]=str(other)
    yaml_io.write_yaml(destination/subject.FILE,record,max_bytes=64*1024**2,overwrite=True)
    with pytest.raises(ValueError,match='exact parent paths'):
        with subject._operation(source,readback) as operation:operation.verify(destination)
    with pytest.raises(ValueError,match='closed'):operation.check()


@pytest.mark.parametrize('change',['record','geometry'])
def test_operation_verifier_keeps_exact_persisted_record_and_gds_comparison(tmp_path,monkeypatch,change):
    import pya
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'positive'
    record=subject.build(source,readback,destination,artifact_id='new_positive')
    if change=='record':
        record['physical_qualified']=True
        yaml_io.write_yaml(destination/subject.FILE,record,max_bytes=64*1024**2,overwrite=True)
    else:
        layout=pya.Layout();layout.read(str(destination/subject.GDS))
        layout.cell(subject.base.source.TOP).shapes(layout.layer(8,0)).insert(pya.Box(1,1,4,4))
        layout.write(str(destination/subject.GDS))
    with pytest.raises(ValueError):
        with subject._operation(source,readback) as operation:operation.verify(destination)


def test_operation_discovery_yaml_cannot_consume_transient_uncaptured_record(tmp_path,monkeypatch):
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'positive'
    with pytest.raises(ValueError,match='source differs'):
        with subject._operation(source,readback) as operation:
            record=operation.build(destination,artifact_id='new_positive');operation.verify(destination)
            path=destination/subject.FILE;original=path.read_bytes();read=subject.yaml_io.read_yaml
            record['physical_qualified']=True
            def transient(candidate,*args,**kwargs):
                if Path(candidate)!=path:return read(candidate,*args,**kwargs)
                try:
                    yaml_io.write_yaml(path,record,max_bytes=64*1024**2,overwrite=True)
                    return read(candidate,*args,**kwargs)
                finally:path.write_bytes(original)
            monkeypatch.setattr(subject.yaml_io,'read_yaml',transient)
            operation.verify(destination)
    assert path.read_bytes()==original


@pytest.mark.parametrize('stage',['build','prepare'])
def test_operation_output_failure_closes_it_and_retains_partial_artifacts(tmp_path,monkeypatch,stage):
    source,readback,_,profile=operation_fixture(tmp_path,monkeypatch);destination=tmp_path/'positive'
    with pytest.raises(OSError,match='publication failure'):
        with subject._operation(source,readback) as operation:
            if stage=='prepare':operation.build(destination,artifact_id='new_positive')
            write=subject.yaml_io.write_yaml
            def failed(path,*args,**kwargs):
                write(path,*args,**kwargs)
                raise OSError('publication failure')
            if stage=='build':
                monkeypatch.setattr(subject.yaml_io,'write_yaml',failed)
                operation.build(destination,artifact_id='new_positive')
            else:
                monkeypatch.setattr(subject,'_context',lambda *args:{})
                def failed_stage(*args,**kwargs):
                    job=Path(kwargs['destination']);job.mkdir();(job/'partial').write_bytes(b'preserved')
                    raise OSError('publication failure')
                monkeypatch.setattr(subject.base.extraction_request,'prepare',failed_stage)
                operation.prepare_native(destination,tmp_path/'job',profile=profile)
    assert (destination/subject.FILE).is_file()
    if stage=='prepare':assert (tmp_path/'job'/'partial').read_bytes()==b'preserved'
    with pytest.raises(ValueError,match='closed'):operation.check()


def test_operation_cancellation_closes_before_next_case_and_new_operation_is_fresh(tmp_path,monkeypatch):
    source,readback,admissions,_=operation_fixture(tmp_path,monkeypatch);cancelled=[False]
    with pytest.raises(KeyboardInterrupt,match='cancelled'):
        with subject._operation(source,readback,cancelled=lambda:cancelled[0]) as operation:
            operation.build(tmp_path/'positive',artifact_id='new_positive');cancelled[0]=True
            operation.build(tmp_path/'missing_via1',artifact_id='new_control',case='missing_via1')
    assert not (tmp_path/'missing_via1').exists()
    with pytest.raises(ValueError,match='closed'):operation.check()
    with subject._operation(source,readback) as next_operation:
        next_operation.verify(tmp_path/'positive')
    assert len(admissions)==2


def test_operation_rejects_stale_parent_path_even_with_unchanged_cached_record(tmp_path,monkeypatch):
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='parent path changed'):
        with subject._operation(source,readback) as operation:
            operation.parent();resolve=Path.resolve
            def changed(path,*args,**kwargs):
                return tmp_path/'different_parent' if path==source else resolve(path,*args,**kwargs)
            monkeypatch.setattr(Path,'resolve',changed)
            operation.parent()
    with pytest.raises(ValueError,match='closed'):operation.check()


def test_operation_saved_import_remains_per_case_and_tracks_completed_outputs(tmp_path,monkeypatch):
    source,readback,admissions,_=operation_fixture(tmp_path,monkeypatch);calls=[]
    # The existing native semantic tests qualify assess_native/finite queries.
    # This boundary spy establishes that reuse does not cache either import.
    def imported(job_dir,source_dir,verified):
        subject._capture_current_tree(verified[3],job_dir)
        record=verified[0];calls.append(record['case'])
        return dict(source=deepcopy(record),observation={'case':record['case']})
    monkeypatch.setattr(subject,'_inspect_verified',imported)
    for case in ('positive','missing_via1'):
        subject.build(source,readback,tmp_path/case,artifact_id='new_'+case,case=case)
        job=tmp_path/(case+'_native');job.mkdir();(job/'raw').write_bytes(b'original')
    admissions.clear()
    with pytest.raises(ValueError,match='changed'):
        with subject._operation(source,readback) as operation:
            for case in ('positive','missing_via1'):
                report=operation.inspect_native(tmp_path/(case+'_native'),tmp_path/case)
                assert report['source']['case']==case
            (tmp_path/'positive_native'/'raw').write_bytes(b'mutation')
            operation.check()
    assert calls==['positive','missing_via1'] and len(admissions)==1


def test_standalone_build_and_verify_keep_separate_fresh_admissions(tmp_path,monkeypatch):
    source,readback,admissions,_=operation_fixture(tmp_path,monkeypatch)
    record=subject.build(source,readback,tmp_path/'positive',artifact_id='new_positive')
    assert subject.verify(tmp_path/'positive')==record
    assert len(admissions)==2


def test_operation_rejects_duplicate_case_artifact_before_second_publication(tmp_path,monkeypatch):
    source,readback,_,_=operation_fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='Independent interstage case artifact'):
        with subject._operation(source,readback) as operation:
            operation.build(tmp_path/'positive',artifact_id='new_positive')
            operation.build(tmp_path/'control',artifact_id='new_positive',case='missing_via1')
    assert (tmp_path/'positive'/subject.GDS).exists() and not (tmp_path/'control').exists()


def test_operation_close_invalidates_every_method_and_cannot_accept_supplied_admission(tmp_path,monkeypatch):
    source,readback,_,profile=operation_fixture(tmp_path,monkeypatch)
    with subject._operation(source,readback) as operation:operation.parent()
    actions=[operation.check,operation.parent,
        lambda:operation.build(tmp_path/'new',artifact_id='new'),
        lambda:operation.verify(tmp_path/'not_a_source'),
        lambda:operation.prepare_native(tmp_path/'not_a_source',tmp_path/'job',profile=profile),
        lambda:operation.inspect_native(tmp_path/'job',tmp_path/'not_a_source')]
    for action in actions:
        with pytest.raises(ValueError,match='closed'):action()
    with pytest.raises(TypeError):
        with subject._operation(source,readback,admitted={'accepted':True}):pass
