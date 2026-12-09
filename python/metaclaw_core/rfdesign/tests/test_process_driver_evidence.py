"""Explicit synthetic graph transport, not native geometry or device evidence."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import process_evidence as e


def supplied_driver():
    request=dict(request_id='synthetic_driver',attempt_id='synthetic_driver_attempt',nonce='synthetic_nonce',profile_id='synthetic_profile',
        geometry_artifact_id='synthetic_parent_with_routes',component_id='ch_00',top_cell='SYNTHETIC_PARENT',dbu_um=.001,
        source_binding=dict(project_id='synthetic_project',design_id='synthetic_design',design_revision_id='rev_0001',architecture='monolithic_on_die'))
    identity={k:v for k,v in request.items() if k!='source_binding'};identity['source_revision_id']='rev_0001'
    baseline=dict(identity,request_id='synthetic_baseline',attempt_id='synthetic_baseline_attempt',nonce='synthetic_baseline_nonce',geometry_artifact_id='synthetic_parent_unrouted')
    request['context']=dict(mode='component_local_with_parent_obligations',parent_obligations=deepcopy(e.DRIVER_PARENT_OBLIGATIONS),scope='Two finite driver X Via1/M2 escapes only',baseline_request_binding=baseline,omit_via1=None,expected_device_count=56)
    declaration=dict(symbol='metal2_con',source_locator={'path':'synthetic/source','line':1},derived_expression='SYNTHETIC',semantic_role='hard_conductor',original_gds=None)
    request['native_layer_declarations']=[declaration]
    nets=[dict(id=f'saved.c0.n{i}',name=f'SYNTHETIC_NET_{i}',circuit_id='saved.c0') for i in range(3)]
    devices=[];groups=[]
    for family,n,mode in [('sg13_lv_nmos',40,1),('rhigh',8,None),('sg13_lv_nmos',4,0),('sg13_lv_pmos',4,0)]:
        for _ in range(n):
            i=len(devices);body='rhigh_sub' if family=='rhigh' else 'B'
            terms=[dict(role=role,net_id=nets[2 if role==body else j%2]['id']) for j,role in enumerate(e.DRIVER_ROLES[family])]
            values={'w':(2.,'um'),'l':(1.33,'um'),'ps':(0.,'um'),'b':(0.,'1'),'m':(1.,'1')} if mode is None else {
                'L':(.13,'um'),'W':(5. if mode else .55,'um'),'AS':(1.,'um^2'),'AD':(1.,'um^2'),
                'PS':(2.,'um'),'PD':(2.,'um'),'rfmode':(float(mode),'unknown')}
            params=[dict(name=k,value=v,unit=u) for k,(v,u) in sorted(values.items())]
            devices.append(dict(id=f'saved.c0.d{i}',family=family,name=f'SYNTHETIC_{i}',terminals=terms,parameters=params,raw_locator={'scope':'SYNTHETIC'}))
            groups.append(dict(family=family,parameters=params,parent_nonbody_terminals=sorted([t for t in terms if t['role']!=body],key=lambda t:t['role']),
                source_devices=[dict(component_id='parent',device_id=f'old.d{i}',body_native_net='old.n2')],
                parent_devices=[dict(device_id=devices[-1]['id'],body_native_net=nets[2]['id'])],multiplicity_preserved=True,individual_finger_identity_assigned=False))
    # Match the retained saved-stage grouping cardinality: 28 NMOS groups hold
    # all 44 devices. Group members remain explicit, not invented finger IDs.
    paired=[]
    for i in range(0,32,2):
        g=deepcopy(groups[i]);g['source_devices']+=groups[i+1]['source_devices'];g['parent_devices']+=groups[i+1]['parent_devices'];paired.append(g)
    groups=paired+groups[32:]
    saved=dict(database_id='synthetic_driver_attempt.saved_readback',top_cell='SYNTHETIC_PARENT',dbu_um=.001,
        circuits=[dict(id='saved.c0',name='SYNTHETIC_PARENT',cell_index=0)],devices=devices,nets=nets,layers=[],terminal_observations=[],
        native_domain_identity='UNAVAILABLE',body_path_query_plan=[],body_terminal_net_observations=[],body_net_regions=[],physical_qualified=False)
    def poly(i):return dict(outer_dbu=[[i*20,0],[i*20+10,0],[i*20+10,10],[i*20,10]],holes_dbu=[])
    def support(i):return dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=[nets[i]['id']],polygon_dbu=poly(i),native_layer_symbol='metal2_con',native_domain_id=None,physical_qualified=False)
    finite=[dict(source_region_index=i,source_polygon_index=0,symbol='metal2_con',source_native_net=f'old.n{i}',parent_polygon=poly(i),support=support(i)) for i in range(3)]
    regions=[dict(id=f'synthetic_region_{i}',database_id=saved['database_id'],net_id=nets[i]['id'],native_layer_symbol='metal2_con',
        source_binding=dict(declaration,native_layer_name='metal2_con'),circuit_name=saved['top_cell'],coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,polygons=[poly(i)],native_domain_id=None) for i in range(3)]
    assessment=dict(schema='metahz.rfic-driver-output-access-assessment/1',omit_via1=None,device_count=56,
        original_conductor_support=dict(net_map={f'old.n{i}':nets[i]['id'] for i in range(3)},polygon_support=finite,diagnostics=[],full_polygons_and_partition_preserved=True),
        primitive_correspondence=dict(groups=groups,diagnostics=[],nonbody_graph_and_parameters_preserved=True,body_terminals_in_graph_comparison=False,body_relation='explicit_per_group_observation_only'),
        landings=[dict(terminal_id='control_driver_ch_00.'+name+'.X',original_lower_net=f'old.n{i}',current_lower_net=nets[i]['id'],upper_support=support(i),relation='SAME_SAVED_NATIVE_NET',missing_via1=False,expected_relation_observed=True) for i,name in enumerate(('SEL','SEL_N'))],
        diagnostics=[],expected_topology_observed=True,all_original_native_partitions_preserved=True,body_access_verified=False,external_ground_connected=False,physical_qualified=False,rf_qualified=False,scope=e.DRIVER_SCOPE)
    observation=dict(schema=e.DRIVER_OBSERVATION_SCHEMA,request_binding=identity,source_root='SYNTHETIC_NO_FILE',source_database='SYNTHETIC_NO_DATABASE',saved_inventory=saved,native_regions=regions,unavailable_queries=[],assessment=assessment,
        raw_saved_replay=dict(inventory_relation='NOT_ESTABLISHED',terminal_support_relation='NOT_ESTABLISHED',issues=['SYNTHETIC_REPLAY_UNAVAILABLE'],native_locator_identity_established=False,native_domain_identity_established=False,physical_qualified=False,alias_policy='No implicit alias normalization',scope='Synthetic consistency fixture only'),
        raw_diagnostics=[dict(code='SYNTHETIC_ONLY')],normalized_diagnostics=[dict(code='SYNTHETIC_ONLY')],physical_qualified=False,rf_qualified=False,parent_adopted=False)
    return request,observation


def supplied_raw_driver_devices(saved):
    """Synthetic pre-alias inventory, deliberately distinct from saved stage."""
    devices=deepcopy(saved['devices'])
    for d in devices:
        mode=next((p['value'] for p in d['parameters'] if p['name']=='rfmode'),None)
        if mode==1:d['family']='rfnmos'
        d['parameters']=[p for p in d['parameters'] if p['name']!='rfmode']
    return devices


def test_nested_record_preserves_separate_strict_replay_and_reference_only_scope():
    request,observation=supplied_driver();before=deepcopy(observation)
    e.validate_local_observation(observation,request)
    assert observation==before and observation['raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED'


def test_actual_saved_stage_vocabulary_and_multiplicity_are_not_raw_aliases():
    from collections import Counter
    request,value=supplied_driver();saved=value['saved_inventory'];raw=supplied_raw_driver_devices(saved)
    assert Counter(d['family'] for d in saved['devices'])==Counter(sg13_lv_nmos=44,sg13_lv_pmos=4,rhigh=8)
    assert Counter(d['family'] for d in raw)==Counter(rfnmos=40,sg13_lv_nmos=4,sg13_lv_pmos=4,rhigh=8)
    assert sum(g['family']=='sg13_lv_nmos' for g in value['assessment']['primitive_correspondence']['groups'])==28
    e.validate_local_observation(value,request)


@pytest.mark.parametrize('defect',['raw_family','base_to_rf','rf_to_base','pmos_rf','missing','duplicate','wrong_unit','boolean','unknown_mode','unknown_parameter'])
def test_saved_stage_rf_mode_split_is_explicit_and_closed(defect):
    request,value=supplied_driver();devices=value['saved_inventory']['devices'];d=devices[0]
    if defect=='raw_family':d['family']='rfnmos'
    elif defect=='base_to_rf':d=devices[48]
    elif defect=='pmos_rf':d=devices[52]
    mode=next(p for p in d['parameters'] if p['name']=='rfmode')
    if defect in ('base_to_rf','pmos_rf'):mode['value']=1.
    elif defect=='rf_to_base':mode['value']=0.
    elif defect=='missing':d['parameters'].remove(mode)
    elif defect=='duplicate':d['parameters'].append(deepcopy(mode))
    elif defect=='wrong_unit':mode['unit']='1'
    elif defect=='boolean':mode['value']=True
    elif defect=='unknown_mode':mode['value']=2.
    elif defect=='unknown_parameter':d['parameters'].append(dict(name='trusted',value=1.,unit='1'))
    with pytest.raises(ValueError):e.validate_local_observation(value,request)


def test_opt_in_actual_driver20_saved_observation():
    """Explicit local integration only; no native query, solver or PDK access."""
    import json
    import os
    from pathlib import Path
    from metaclaw_core import yaml_io
    location=os.environ.get('METACLAW_DRIVER20_READBACK')
    if not location:pytest.skip('Set METACLAW_DRIVER20_READBACK inside the root worker for retained actual20 integration')
    path=Path(location)/'positive-native-observation.json'
    assert path.stat().st_size<=16*1024**2
    value=json.loads(path.read_text(encoding='utf-8'))
    request=yaml_io.read_yaml(Path(value['source_database']).parent.parent/'request.yaml',max_bytes=32*1024**2)
    before=deepcopy(value);e.validate_local_observation(value,request);assert value==before
    device=next(d for d in value['saved_inventory']['devices'] if d['family']=='sg13_lv_nmos' and any(p['name']=='rfmode' and p['value']==1 for p in d['parameters']))
    next(p for p in device['parameters'] if p['name']=='rfmode')['value']=0.
    with pytest.raises(ValueError):e.validate_local_observation(value,request)


@pytest.mark.parametrize('mutation',[
    lambda v:v['request_binding'].update(attempt_id='foreign'),
    lambda v:v.update(parent_adopted=True),
    lambda v:v['saved_inventory']['devices'][0].update(id='saved.c0.d1'),
    lambda v:v['saved_inventory']['devices'][0]['parameters'][0].update(value=float('inf')),
    lambda v:v['assessment'].update(omit_via1=0),
    lambda v:v['assessment']['landings'][0].update(relation='DISTINCT_SAVED_NATIVE_NETS'),
    lambda v:v['assessment']['landings'][1]['upper_support'].update(net_ids=['saved.c0.n0']),
    lambda v:v['assessment']['original_conductor_support']['net_map'].update({'old.n1':'saved.c0.n0'}),
    lambda v:v['assessment']['primitive_correspondence']['groups'][0]['parent_devices'][0].update(device_id='saved.c0.d1'),
    lambda v:v['assessment']['primitive_correspondence']['groups'][0].update(individual_finger_identity_assigned=True),
    lambda v:v['native_regions'][0]['source_binding'].update(derived_expression='forged'),
    lambda v:v['native_regions'][0].update(database_id='other'),
    lambda v:v['raw_saved_replay'].update(native_domain_identity_established=True),
])
def test_driver_mutations_fail_closed(mutation):
    request,observation=supplied_driver();mutation(observation)
    with pytest.raises(ValueError):e.validate_local_observation(observation,request)


def test_failed_support_stays_explicit_and_cannot_keep_success():
    request,value=supplied_driver();a=value['assessment'];a['landings'][0]['upper_support'].update(status='FULL_POLYGON_NATIVE_SUPPORT_UNAVAILABLE_OR_AMBIGUOUS',net_ids=[])
    a['landings'][0].update(relation='NOT_ESTABLISHED',expected_relation_observed=False)
    with pytest.raises(ValueError):e.validate_local_observation(value,request)
    a.update(expected_topology_observed=False,diagnostics=[dict(code='OUTPUT_VIA_CONTROL_RELATION_FAILED')])
    e.validate_local_observation(value,request)


@pytest.mark.parametrize('obligations',[
    [], ['PARENT_DRC_LVS_PEX_RF_QUALIFIED'],
    e.DRIVER_PARENT_OBLIGATIONS[:-1],
    e.DRIVER_PARENT_OBLIGATIONS+['UNDECLARED_OBLIGATION'],
    list(reversed(e.DRIVER_PARENT_OBLIGATIONS)),
])
def test_exact_parent_obligations_cannot_be_removed_changed_or_reordered(obligations):
    request,value=supplied_driver();request['context']['parent_obligations']=obligations
    with pytest.raises(ValueError,match='parent obligations'):e.validate_local_observation(value,request)


@pytest.mark.parametrize('branch,key',[
    ('original_conductor_support','full_polygons_and_partition_preserved'),
    ('primitive_correspondence','nonbody_graph_and_parameters_preserved'),
])
@pytest.mark.parametrize('invalid',[0,1,'false',None])
def test_failed_observation_still_requires_typed_preservation_predicates(branch,key,invalid):
    request,value=supplied_driver();value['assessment']['expected_topology_observed']=False
    value['assessment'][branch][key]=invalid
    with pytest.raises(ValueError,match='predicate must be boolean'):e.validate_local_observation(value,request)
    value['assessment'][branch][key]=False
    e.validate_local_observation(value,request)
