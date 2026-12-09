"""Synthetic assessment regressions; these tests do not execute or qualify extraction."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import extraction_reconciliation as subject


def case():
    manifest={'component_id':'pc_ch_00','design_revision_id':'rev8','devices':[],'gate_resistors':[]}
    obs={'component_id':'pc_ch_00','request_binding':{'component_id':'pc_ch_00','source_revision_id':'rev8'},
         'terminal_observations':[],'saved_inventory':{'devices':[],'nets':[]},
         'replay_comparison':{'status':'DIFFERENT_STAGES'}}
    def pin(sid,role,net):
        obs['terminal_observations'].append({'terminal_id':sid+'.'+role,'source_device_id':sid,
            'net_ids':[net],'status':'STRICT_INTERIOR_ONE_NATIVE_NET'})
    for i in range(8):
        name=f'm{i}';sid='pc_ch_00.'+name;ng=8 if i%2==0 else 2
        device={'id':sid,'name':name,'parameters':{'ng':ng,'ws':'5u','w':f'{ng*5}u',
            'l':'0.13u','model':'sg13_lv_nmos','rfmode':1},'terminal_nets':{'G':'g_'+name}}
        manifest['devices'].append(device)
        manifest['gate_resistors'].append({'id':sid+'_gate','terminal_nets':{'MINUS0':'g_'+name}})
        nets={role:f'n{i}_{role}' for role in ('G','D','S','B')}
        obs['saved_inventory']['nets'].extend({'id':net} for net in nets.values())
        for role in ('G','D','S'):pin(sid,role,nets[role])
        pin(sid+'_gate','MINUS0',nets['G'])
        for j in range(ng):
            terms=deepcopy(nets)
            if j%2:terms['D'],terms['S']=terms['S'],terms['D']
            obs['saved_inventory']['devices'].append({'id':f'f{i}_{j}','family':'sg13_lv_nmos',
                'terminals':[{'role':r,'net_id':n} for r,n in terms.items()],
                'parameters':[{'name':'W','value':5.,'unit':'um'},{'name':'L','value':.13,'unit':'um'},
                              {'name':'rfmode','value':1.,'unit':'unknown'}]})
    return obs,manifest


def test_complete_parallel_groups_do_not_qualify_body_or_historical_closure():
    obs,manifest=case();result=subject.assess_phase_component(obs,manifest)
    assert result['parallel_finger_grouping_verified'] is True
    assert result['gate_resistor_anchor_connections_verified'] is True
    assert sum(len(r['saved_device_ids']) for r in result['finger_groups'])==40
    assert result['raw_saved_replay']==obs['replay_comparison']
    assert result['body_access_verified'] is False and result['physical_qualified'] is False
    assert result['historical_findings']['closed_finding_count']==0


def test_gate_open_has_exact_occurrence_and_net_evidence_without_breaking_finger_result():
    obs,manifest=case();obs['terminal_observations'][3]['net_ids']=['n0_B']
    result=subject.assess_phase_component(obs,manifest)
    assert result['parallel_finger_grouping_verified'] is True
    row=result['gate_resistor_connections'][0]
    assert row['status']=='DISTINCT_SAVED_NATIVE_NETS'
    assert row['resistor_terminal_id']=='pc_ch_00.m0_gate.MINUS0'
    assert result['gate_resistor_anchor_connections_verified'] is False


def test_one_isolated_finger_not_hidden_by_total_inventory_count():
    obs,manifest=case();obs['saved_inventory']['devices'][0]['terminals'][1]['net_id']='n0_B'
    result=subject.assess_phase_component(obs,manifest)
    assert result['parallel_finger_grouping_verified'] is False
    assert result['unmatched_native_fingers']==['f0_0']


@pytest.mark.parametrize('change',['width','unit','rfmode','family','duplicate','foreign_contact','revision','intent'])
def test_fail_closed_identity_parameter_and_intent(change):
    obs,manifest=case();raises=False
    if change=='width':obs['saved_inventory']['devices'][0]['parameters'][0]['value']=40
    if change=='unit':obs['saved_inventory']['devices'][0]['parameters'][0]['unit']='m'
    if change=='rfmode':obs['saved_inventory']['devices'][0]['parameters'][2]['value']=True
    if change=='family':obs['saved_inventory']['devices'][0]['family']='rfnmos'
    if change=='duplicate':obs['saved_inventory']['devices'].append(deepcopy(obs['saved_inventory']['devices'][0]));raises=True
    if change=='foreign_contact':obs['terminal_observations'][0]['source_device_id']='wrong';raises=True
    if change=='revision':manifest['design_revision_id']='rev9';raises=True
    if change=='intent':manifest['gate_resistors'][0]['terminal_nets']['MINUS0']='wrong';raises=True
    if raises:
        with pytest.raises(ValueError):subject.assess_phase_component(obs,manifest)
    else:assert subject.assess_phase_component(obs,manifest)['parallel_finger_grouping_verified'] is False


def test_ambiguous_anchor_cannot_select_first_net():
    obs,manifest=case();obs['terminal_observations'][0].update(
        status='AMBIGUOUS_MULTIPLE_NATIVE_NETS',net_ids=['n0_G','n1_G'])
    result=subject.assess_phase_component(obs,manifest)
    assert result['finger_groups'][0]['status']=='INCOMPLETE_ANCHOR_SUPPORT'
    assert result['gate_resistor_connections'][0]['status']=='INCOMPLETE_ANCHOR_SUPPORT'


def test_reused_native_fingers_cannot_qualify_two_source_occurrences():
    obs,manifest=case()
    for row in obs['terminal_observations']:
        if row['source_device_id']=='pc_ch_00.m2':row['net_ids']=[row['net_ids'][0].replace('n2_','n0_')]
    result=subject.assess_phase_component(obs,manifest)
    assert result['reused_native_fingers'] and not result['parallel_finger_grouping_verified']


def escape_case():
    obs,manifest=case();name='escape_m0_G';polygon=[[0,0],[1,0],[1,1],[0,1]]
    manifest['terminals']=[{'id':'pc_ch_00.m0.G','device_id':'pc_ch_00.m0'}]
    manifest['gate_escapes']={'records':[{'status':'generated_gate_to_metal2_escape',
        'terminal_id':'pc_ch_00.m0.G','intended_net':'g_m0','candidate_gds':name+'.gds',
        'landing':{'id':'pc_ch_00.'+name+'.M2','physical_layer_id':'process:Metal2',
            'polygon_um':deepcopy(polygon),'anchor_um':[.5,.5],'intended_net':'g_m0',
            'ownership':'external_access_partition_pending'}}]}
    scene={'source':{'precision_m':1e-9},'layers':[{'id':'gds:10:0','name':'Metal2','gds_layer':10,'datatype':0}],
        'flattened_shapes':[{'id':'actual_pad','instance_id':'pc_ch_00.'+name,
            'cell_path':'top:'+name,'layer_id':'gds:10:0','outer_um':deepcopy(polygon),'holes_um':[],
            'ownership':'passive_em_pending','mapping':'source_gate_via1_escape_pending_extraction'}]}
    return obs,manifest,scene


def test_escape_requires_actual_integer_dbu_polygon_then_compares_saved_net():
    obs,manifest,scene=escape_case()
    terminal=subject.escape_landing_terminals(manifest,scene,dbu_um=.001)[0]
    assert terminal['source_geometry_binding']['shape_id']=='actual_pad'
    assert terminal['source_geometry_binding']['comparison']=='exact_integer_dbu_polygon'
    obs['terminal_observations'].append({'terminal_id':terminal['id'],'source_device_id':terminal['device_id'],
        'source_geometry_binding':terminal['source_geometry_binding'],
        'original_gate_terminal_id':terminal['original_gate_terminal_id'],'intended_net':terminal['intended_net'],
        'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['n0_G']})
    result=subject.assess_phase_component(obs,manifest)
    assert result['gate_escape_anchor_connections_verified']
    assert result['gate_escape_connections'][0]['status']=='SAME_SAVED_NATIVE_NET'
    assert not result['gate_escape_connections'][0]['full_gate_route_verified']
    assert not result['body_access_verified'] and not result['physical_qualified']


@pytest.mark.parametrize('defect',['polygon','hole','layer','instance','cell','duplicate_shape','grid',
    'landing_id','anchor','ownership','gate','intent','duplicate_record','too_many','candidate'])
def test_escape_annotations_cannot_substitute_actual_source_geometry(defect):
    _,manifest,scene=escape_case();record=manifest['gate_escapes']['records'][0];landing=record['landing']
    if defect=='polygon':scene['flattened_shapes'][0]['outer_um'][0]=[.001,0]
    if defect=='hole':scene['flattened_shapes'][0]['holes_um']=[[[.1,.1],[.2,.1],[.2,.2]]]
    if defect=='layer':scene['flattened_shapes'][0]['layer_id']='gds:8:0'
    if defect=='instance':scene['flattened_shapes'][0]['instance_id']='pc_ch_01.escape_m0_G'
    if defect=='cell':scene['flattened_shapes'][0]['cell_path']='top:unrelated'
    if defect=='duplicate_shape':scene['flattened_shapes'].append(deepcopy(scene['flattened_shapes'][0]))
    if defect=='grid':landing['polygon_um'][0]=[.0001,0]
    if defect=='landing_id':landing['id']='pc_ch_00.m0.M2'
    if defect=='anchor':landing['anchor_um']=[0,.5]
    if defect=='ownership':landing['ownership']='compact_model'
    if defect=='gate':record['terminal_id']='pc_ch_00.m0.S'
    if defect=='intent':landing['intended_net']='different'
    if defect=='duplicate_record':manifest['gate_escapes']['records'].append(deepcopy(record))
    if defect=='too_many':manifest['gate_escapes']['records']=[deepcopy(record) for _ in range(9)]
    if defect=='candidate':record['candidate_gds']='other.gds'
    with pytest.raises(ValueError):subject.escape_landing_terminals(manifest,scene,dbu_um=.001)


@pytest.mark.parametrize('defect',['missing','no_geometry_admission','unavailable','different_net','ambiguous'])
def test_escape_missing_or_mismatched_saved_support_never_verifies(defect):
    obs,manifest,scene=escape_case();terminal=subject.escape_landing_terminals(manifest,scene,dbu_um=.001)[0]
    row={'terminal_id':terminal['id'],'source_device_id':terminal['device_id'],
        'source_geometry_binding':terminal['source_geometry_binding'],
        'original_gate_terminal_id':terminal['original_gate_terminal_id'],'intended_net':terminal['intended_net'],
        'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['n0_G']}
    if defect=='no_geometry_admission':row.pop('source_geometry_binding')
    if defect=='unavailable':row.update(status='ESCAPE_LANDING_QUERY_UNAVAILABLE',net_ids=[])
    if defect=='different_net':row['net_ids']=['n0_D']
    if defect=='ambiguous':row.update(status='AMBIGUOUS_MULTIPLE_NATIVE_NETS',net_ids=['n0_G','n0_D'])
    if defect!='missing':obs['terminal_observations'].append(row)
    result=subject.assess_phase_component(obs,manifest)
    assert not result['gate_escape_anchor_connections_verified']
    assert result['gate_escape_connections'][0]['status']==(
        'DISTINCT_SAVED_NATIVE_NETS' if defect=='different_net' else 'INCOMPLETE_ANCHOR_SUPPORT')


def test_legacy_phase_has_no_escape_claim_or_extra_queries():
    obs,manifest=case()
    assert subject.escape_landing_terminals(manifest,{},dbu_um=.001)==[]
    result=subject.assess_phase_component(obs,manifest)
    assert result['gate_escape_connections']==[]
    assert not result['gate_escape_anchor_connections_verified']
    assert result['body_escape_connections']==[]
    assert not result['body_escape_guard_connections_verified']


def body_escape_case():
    obs,manifest,scene=escape_case()
    record=manifest.pop('gate_escapes')['records'][0]
    manifest['body_escapes']={'records':[record]}
    record.update(status='generated_body_to_metal2_escape',terminal_id='pc_ch_00.m0.TIE',
        intended_net='SUBSTRATE',candidate_gds='escape_m0_TIE.gds')
    record['landing'].update(id='pc_ch_00.escape_m0_TIE.M2',intended_net='SUBSTRATE')
    manifest['devices'][0]['terminal_nets']['TIE']='SUBSTRATE'
    manifest['terminals'][0].update(id='pc_ch_00.m0.TIE',circuit_binding={'pin':'b','net':'SUBSTRATE'})
    scene['flattened_shapes'][0].update(instance_id='pc_ch_00.escape_m0_TIE',
        cell_path='top:escape_m0_TIE',mapping='source_body_via1_escape_pending_extraction')
    terminal=subject.escape_landing_terminals(manifest,scene,dbu_um=.001,kind='body')[0]
    obs['terminal_observations'].append({'terminal_id':terminal['id'],'source_device_id':terminal['device_id'],
        'source_geometry_binding':terminal['source_geometry_binding'],
        'original_body_terminal_id':terminal['original_body_terminal_id'],'intended_net':'SUBSTRATE',
        'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['n0_B']})
    obs['mos_tie_region_observations']=[{'terminal_id':'pc_ch_00.m0.TIE','source_device_id':'pc_ch_00.m0',
        'status':'SOURCE_GUARD_ON_ONE_SAVED_NET','net_ids':['n0_B'],
        'net_region_observations':[{'net_id':'n0_B','source_guard_support_covered':True},
            {'net_id':'n0_D','source_guard_support_covered':False}]}]
    return obs,manifest,scene


def test_body_landing_uses_full_guard_support_without_body_domain_claim():
    obs,manifest,scene=body_escape_case()
    result=subject.assess_phase_component(obs,manifest)
    assert result['body_escape_guard_connections_verified']
    row=result['body_escape_connections'][0]
    assert row['status']=='SAME_SAVED_NATIVE_NET' and row['native_domain_id'] is None
    assert not row['parent_return_verified'] and not row['body_access_verified']
    assert not result['body_access_verified'] and not result['physical_qualified']
    assert subject.escape_landing_terminals(manifest,scene,dbu_um=.001)==[]


@pytest.mark.parametrize('defect',['missing_guard','partial_guard','ambiguous_guard','guard_query_error',
    'different_net','missing_polygon_admission','landing_query_error'])
def test_body_guard_annotations_or_partial_native_support_cannot_verify(defect):
    obs,manifest,_=body_escape_case();guard=obs['mos_tie_region_observations'][0]
    landing=obs['terminal_observations'][-1]
    if defect=='missing_guard':obs['mos_tie_region_observations']=[]
    if defect=='partial_guard':guard['net_region_observations'][0]['source_guard_support_covered']=False
    if defect=='ambiguous_guard':guard.update(status='AMBIGUOUS_MULTIPLE_NATIVE_NETS',net_ids=['n0_B','n0_D'])
    if defect=='guard_query_error':guard['status']='NATIVE_QUERY_PARTIALLY_UNAVAILABLE'
    if defect=='different_net':landing['net_ids']=['n0_D']
    if defect=='missing_polygon_admission':landing.pop('source_geometry_binding')
    if defect=='landing_query_error':landing['status']='ESCAPE_LANDING_QUERY_UNAVAILABLE'
    result=subject.assess_phase_component(obs,manifest)
    assert not result['body_escape_guard_connections_verified']
    assert not result['body_access_verified']


@pytest.mark.parametrize('defect',['body_intent','model_pin','mapping','source_occurrence','pad_polygon'])
def test_body_landing_rejects_wrong_exact_source_binding(defect):
    _,manifest,scene=body_escape_case()
    if defect=='body_intent':manifest['terminals'][0]['circuit_binding']['net']='0'
    if defect=='model_pin':manifest['terminals'][0]['circuit_binding']['pin']='s'
    if defect=='mapping':scene['flattened_shapes'][0]['mapping']='source_gate_via1_escape_pending_extraction'
    if defect=='source_occurrence':scene['flattened_shapes'][0]['instance_id']='pc_ch_00.other'
    if defect=='pad_polygon':scene['flattened_shapes'][0]['outer_um'][0]=[.001,0]
    with pytest.raises(ValueError):subject.escape_landing_terminals(manifest,scene,dbu_um=.001,kind='body')
