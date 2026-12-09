"""SEL stem source geometry and full-partition software boundaries; no dispatch."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_control_stem as subject
from metaclaw_solvers.rfic_array import phase_control_bus as pairs,phase_delay_branch as branch,phase_return_join as returns
from metaclaw_solvers.rfic_array import physical_design,process_stack,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'


@pytest.mark.parametrize('opened',[False,True])
def test_four_terminal_stem_uses_real_pair_edge_partition_contract(opened):
    tids=[CID+'.'+r for r in subject.ROLES]
    before={tids[0]:'input',tids[1]:'input',tids[2]:'output',tids[3]:'output',
        'gate':'gate_net','body':'body_net','floating':None}
    after={t:(('joined' if not opened else value) if t in tids else value) for t,value in before.items()}
    edges=subject._union_edges(tids,opened)
    assert edges==([] if opened else [(tids[0],tids[2])])
    # Exercise the actual shared implementation, not a permissive fake.
    branch.check_partition(before,after,edges)
    bad=deepcopy(after);bad['gate']=bad[tids[0]]
    with pytest.raises(ValueError,match='outside declared unions'):branch.check_partition(before,bad,edges)
    bad=deepcopy(after);bad[tids[1]]='unintended_split'
    with pytest.raises(ValueError,match='outside declared unions'):branch.check_partition(before,bad,edges)
    if opened:
        bad=deepcopy(after);bad[tids[2]]=bad[tids[3]]=bad[tids[0]]
        with pytest.raises(ValueError,match='outside declared unions'):branch.check_partition(before,bad,edges)


def shape(name,box,layer='gds:8:0'):
    return {'id':name,'layer_id':layer,'outer_um':returns._rect(*box),'holes_um':[],
        'cell_path':'synthetic/'+name,'instance_id':None,'ownership':'passive_em_pending','external_em_included':False}


@pytest.fixture
def corridor():
    pytest.importorskip('pya')
    # Explicit synthetic geometry isolates routing semantics; these tests do not
    # qualify an extractor, a fabricated device or a process rule deck.
    rule={'grid_um':.005,'width_um':.16,'minimum_area_um2':.09,'clearance_um':.6,'control_gap_um':.6,
        'masks':{'metal1_drw':'gds:8:0','metal1_filler':'gds:8:22','cont_drw':'gds:6:0','via1_drw':'gds:19:0'},
        'values':{'M1_b':.18}}
    rails=[shape('input',(0.,0.,10.,.16)),shape('output',(0.,10.,10.,10.16))]
    return rails,deepcopy(rails),deepcopy(rails),rule


def plan(value,**kw):
    rails,allowed,shapes,rule=value
    return subject.plan_stem(rails,allowed,shapes,rule=rule,dbu=.005,bounds=[-1.,-1.,11.,11.],**kw)


@pytest.mark.parametrize('opened,location',[(False,'center'),(True,'center'),(True,'input_attachment')])
def test_independent_stem_and_gap_partition(corridor,opened,location):
    import pya
    result=plan(corridor,conductor_open=opened,gap_location=location)
    assert result['status']=='proposed' and result['new_via_count']==0
    installed=pya.Region()
    for s in result['installed']:installed+=branch._region(s,.005)
    rails=[branch._region(s,.005) for s in corridor[0]]
    assert (installed+rails[0]+rails[1]).merged().count()==(2 if opened else 1)
    assert all((installed&r).area()>0 for r in rails)
    assert len(result['installed'])==(2 if opened else 1)
    if opened:assert result['gap']['scope'].endswith('expected two-plus-two partition')


def test_middle_obstacle_uses_source_derived_alternative(corridor):
    corridor[2].append(shape('gate_minus0',(4.5,3.,5.5,7.)))
    result=plan(corridor)
    assert result['status']=='proposed'
    x=result['centerline_um'][0][0]
    assert x<3.82 or x>6.18
    assert abs(x/.005-round(x/.005))<1e-7


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:6:0','gds:19:0'])
def test_foreign_metal_or_cut_blocks_full_corridor(corridor,layer):
    corridor[2].append(shape('foreign_block',(-1.,3.,11.,7.),layer))
    result=plan(corridor)
    assert result['status']=='blocked'
    assert any(d.get('object_id')=='foreign_block' for d in result['screen_diagnostics'])


@pytest.mark.parametrize('mutation',['wrong_layer','shifted_source','duplicate','bad_grid','negative_gap'])
def test_plan_rejects_forged_source_or_grid(corridor,mutation):
    rails,allowed,shapes,rule=corridor
    if mutation=='wrong_layer':rails[0]['layer_id']='gds:10:0'
    elif mutation=='shifted_source':rails[0]['outer_um'][0][0]+=.005
    elif mutation=='duplicate':shapes.append(deepcopy(shapes[0]))
    elif mutation=='bad_grid':rule['grid_um']=.003
    else:rule['control_gap_um']=-.6
    with pytest.raises(ValueError):plan(corridor,conductor_open=mutation=='negative_gap')


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Admitted positive16 source unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-sel-output-positive-16';readback=root/'phase-sel-output-readback-16'
    if not (readback/'positive-summary.yaml').is_file():pytest.skip('Actual positive16/control/main_core required; no substitute source')
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    ob=json.loads((readback/'positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(readback/'positive-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-sel-output-main_core-16/process-rule-result.yaml',max_bytes=64*1024**2)
    control=yaml_io.read_yaml(readback/'conductor-open-summary.yaml',max_bytes=64*1024**2)
    return base,data,master,ob,summary,drc,control


@pytest.fixture(scope='module')
def generated(retained,tmp_path_factory):
    base,data,master,ob,summary,drc,control=retained;original=(base/master['gds_path']).read_bytes();cases=[]
    for opened in (False,True):
        directory=tmp_path_factory.mktemp('stem_open' if opened else 'stem_positive')
        copied=physical_design.copy_master(master,base,directory);gds=directory/copied['gds_path']
        scene,manifest=subject.join_sel_stem(copied['scene'],copied['manifest'],gds,pdk_source=PDK,
            source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=control,conductor_open=opened)
        record=manifest[subject.KEY]
        assert record['status']=='generated_sel_pair_stem',str({k:record.get(k) for k in ('status','reason','detail','plan')})
        assert all(manifest[k]==v for k,v in master['manifest'].items())
        assert Path(record['baseline_gds']).read_bytes()==original and gds.read_bytes()!=original
        copied.update(scene=scene,manifest=manifest);candidate=deepcopy(data);candidate['masters'][copied['id']]=copied
        candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((candidate,manifest,scene,gds))
    assert (base/master['gds_path']).read_bytes()==original
    return cases


@pytest.mark.parametrize('opened',[False,True])
def test_actual_reopened_four_terminal_union_and_original_masks(generated,opened):
    data,manifest,scene,_=generated[int(opened)]
    assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['complete_original_masks_preserved']
    audit=process_routing.audit_component(data,CID);pins={p['id']:p for p in audit['terminal_contacts']}
    groups=[pins[CID+'.'+r]['conductive_group_id'] for r in subject.ROLES]
    assert groups[0]==groups[1] and groups[2]==groups[3] and (groups[0]==groups[2]) is (not opened)
    assert not audit['unexpected_multinet_groups']
    assert len([v for v in audit['distributed_access_validation'] if v['status']=='geometrically_classified'])==2
    for t in manifest['terminals']:
        if t.get('terminal')=='MINUS0':assert pins[t['id']]['conductive_group_id'] not in groups


@pytest.mark.parametrize('mutation',['failed_process','wrong_process_source','missing_control','wrong_control_profile','negative_source','wrong_plus_pin','wrong_plus_net','extra_native_pin'])
def test_actual_source_admission_refuses_mutation_before_write(retained,tmp_path,mutation):
    base,_,master,ob,summary,drc,control=retained
    ob,summary,drc,control=map(deepcopy,(ob,summary,drc,control))
    copied=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copied['gds_path'];old=gds.read_bytes()
    if mutation=='failed_process':drc['violation_count']=1
    elif mutation=='wrong_process_source':drc['source_binding']['artifact_id']='foreign'
    elif mutation=='missing_control':control['expected_topology_observed']=False
    elif mutation=='wrong_control_profile':control['request_binding']['profile_id']='foreign'
    elif mutation=='negative_source':summary['diagnostic_open']=True
    elif mutation in ('wrong_plus_pin','wrong_plus_net'):
        t=next(t for t in copied['manifest']['terminals'] if t['id']==CID+'.'+subject.ROLES[0])
        t['circuit_binding']['pin' if mutation=='wrong_plus_pin' else 'net']='2' if mutation=='wrong_plus_pin' else 'g_foreign'
    else:
        pin=deepcopy(next(p for p in ob['phase']['observation']['terminal_observations'] if p['terminal_id']==CID+'.'+subject.ROLES[0]))
        pin['terminal_id']=CID+'.foreign.G';ob['phase']['observation']['terminal_observations'].append(pin)
    with pytest.raises(ValueError):subject.join_sel_stem(copied['scene'],copied['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=control)
    assert gds.read_bytes()==old


@pytest.mark.parametrize('mutation',['old_mask','new_mask','ownership','gap','port'])
def test_complete_mask_replay_rejects_tampering(generated,mutation):
    _,mf,sc,_=generated[0];manifest=deepcopy(mf);scene=deepcopy(sc)
    if mutation=='gap':manifest[subject.KEY]['diagnostic_open']=True
    elif mutation=='port':manifest['ports'][0]['reference_plane']['origin_m'][0]+=1e-6
    else:
        shape=next(s for s in scene['flattened_shapes'] if (s['cell_path'].rsplit(':',1)[-1]==subject.CELL)==(mutation!='old_mask'))
        if mutation=='ownership':shape['ownership']='compact_model'
        else:shape['outer_um'][0][0]+=.005
    with pytest.raises(ValueError):subject.validate_geometry(scene,manifest,pdk_source=PDK)


def synthetic_native(generated,retained,opened):
    from metaclaw_solvers.rfic_array import extraction_database as database
    _,manifest,scene,_=generated[int(opened)];baseline=retained[3];ob=deepcopy(baseline);record=manifest[subject.KEY]
    nets=[returns._support(s,baseline,.005,symbol='metal1_con')['net_ids'][0] for s in record['source_shapes']]
    ob['request_binding']['geometry_artifact_id']='synthetic_stem_open' if opened else 'synthetic_stem_joined'
    def merge(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k=='net_id' and v==nets[1]:value[k]=nets[0]
                elif k=='net_ids' and isinstance(v,list):value[k]=[nets[0] if n==nets[1] else n for n in v]
                else:merge(v)
        elif isinstance(value,list):
            for v in value:merge(v)
    if not opened:merge(ob)
    for s in record['installed']['polygons']:
        net=nets[0]
        if opened:
            r=branch._region(s,.005);ends=[(r&branch._region(e,.005)).area()>0 for e in record['source_shapes']]
            assert sum(ends)==1;net=nets[ends.index(True)]
        ob['phase']['observation']['contact_regions'].append({'native_layer_symbol':'metal1_con','net_id':net,
            'polygons':[database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=.005,native_dbu_um=.001)]})
    return ob,manifest,scene,baseline


@pytest.mark.parametrize('opened',[False,True])
def test_synthetic_full_native_partition_contract(generated,retained,opened):
    ob,mf,sc,base=synthetic_native(generated,retained,opened)
    result=subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)
    assert result['expected_topology_observed'] is True
    assert result['selector_all_four_same_saved_net'] is (not opened)
    assert result['source_selector_pairs_preserved'] and result['gate_outputs_separate_from_selector']
    assert len(result['source_rail_support'])==2 and len(result['selector_terminal_support'])==4
    assert result['physical_qualified'] is result['body_access_verified'] is result['external_ground_connected'] is False


@pytest.mark.parametrize('mutation',['lost_m2','changed_m2_partition','unknown_symbol','changed_device','hidden_gate_merge','lost_wire'])
def test_native_relation_rejects_unrelated_changes(generated,retained,mutation):
    ob,mf,sc,base=synthetic_native(generated,retained,False)
    if mutation=='lost_m2':ob['phase']['observation']['contact_regions']=[r for r in ob['phase']['observation']['contact_regions'] if r['native_layer_symbol']!='metal2_con']
    elif mutation=='changed_m2_partition':next(r for r in ob['phase']['observation']['contact_regions'] if r['native_layer_symbol']=='metal2_con')['net_id']='foreign'
    elif mutation=='unknown_symbol':ob['native_regions'][0]['native_layer_symbol']='unadmitted_conductor'
    elif mutation=='changed_device':ob['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=1
    elif mutation=='hidden_gate_merge':
        pins=ob['phase']['observation']['terminal_observations'];sel=next(p for p in pins if p['terminal_id']==CID+'.'+subject.ROLES[0])
        next(p for p in pins if p['terminal_id']==CID+'.m_in_ref_sh_gate.MINUS0')['net_ids']=deepcopy(sel['net_ids'])
    else:ob['phase']['observation']['contact_regions'].pop()
    if mutation=='unknown_symbol':
        with pytest.raises(ValueError,match='Unsupported old-region'):subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)
    else:assert subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)['expected_topology_observed'] is False


def test_portable_projection_omits_only_duplicate_baseline_inventory(generated):
    data,manifest,scene,_=generated[0]
    original=deepcopy(manifest[subject.KEY])
    projection=physical_design.geometry_projection(data,artifact_id='synthetic_stem_projection',z_translation_m=0.)
    projected=next(iter(projection['masters'].values()))[subject.KEY]
    assert projected=={k:v for k,v in original.items() if k!='original_shape_inventory'}
    assert manifest[subject.KEY]==original and original['original_shape_inventory']
    projected['terminal_ids'][0]='synthetic_mutation'
    assert manifest[subject.KEY]==original
    # This is portable repair metadata, not a substitute for local source replay.
    assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['complete_original_masks_preserved']
