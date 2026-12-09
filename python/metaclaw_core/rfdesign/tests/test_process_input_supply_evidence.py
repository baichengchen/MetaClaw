"""Synthetic portable four-case records; no source/native execution claim."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import process_evidence as e
from metaclaw_core.rfdesign.tests.test_process_driver_evidence import supplied_driver


def supplied_input_projection():
    from metaclaw_core.rfdesign.tests.test_process_common_bias_evidence import supplied_common_bias_projection
    project,p=supplied_common_bias_projection()
    p['artifact_id']='synthetic_input25b'
    p['compound']['source_parent'].update(schema=e.process_geometry.INPUT_SUPPLY_SCHEMA,
        version=e.process_geometry.INPUT_SUPPLY_VERSION,artifact_id=p['artifact_id'])
    return project,p


def test_exact25b_compound_roundtrip_retains_old_geometry_and_no_adoption():
    from metaclaw_core import rfdesign
    from metaclaw_core.rfdesign import delivery
    from metaclaw_core.rfdesign.records import has_errors
    from metaclaw_core.rfdesign.tests.test_process_compound import supplied_compound
    project,old=supplied_compound(routes=True);_,p=supplied_input_projection()
    binding=e.process_geometry.make_binding(delivery.source_at_revision(project,p['source_revision_id']),p['artifact_id'],['ch_00'],compound=p['compound'])
    result=rfdesign.apply_transaction(project,dict(expected_revision_id=project['revision']['design_revision_id'],idempotency_key='synthetic-input25b',operations=[dict(op='bind_process_geometry',binding=binding)]))
    assert result['status']=='applied'
    bundle=delivery.export_bundle(result['project'],process_geometry_artifacts={old['artifact_id']:old,p['artifact_id']:p})
    opened=delivery.reopen_bundle(delivery.export_bundle(delivery.reopen_bundle(bundle)['project'],process_geometry_artifacts=bundle['process_geometry_artifacts']))
    assert not has_errors(opened['issues']) and bundle['process_geometry_artifacts'][old['artifact_id']]==old
    assert p['compound']['parent_transform'] is None and p['compound']['canonical_project_adopted'] is False
    p['compound']['source_parent']['version']='ihp-common-bias-v5-input-reservation-v1'
    with pytest.raises(ValueError):e.process_geometry.validate_projection(p)


def supplied_input_supply():
    q,v=supplied_driver();q.update(native_policy={},required_claims=[])
    q['context'].pop('omit_via1');q['context'].update(control=None,scope=e.INPUT_SUPPLY_SCOPE,
        source_route_version=e.process_geometry.INPUT_SUPPLY_VERSION,
        **{k:deepcopy(e.INPUT_SUPPLY_CLAIMS[k]) for k in ('circuit_lowering_status','intended_circuit_changed','port_mapping')})
    q['native_layer_declarations'].append(dict(deepcopy(q['native_layer_declarations'][0]),symbol='metal1_con'))
    v.update(schema=e.INPUT_SUPPLY_OBSERVATION,**deepcopy(e.INPUT_SUPPLY_CLAIMS))
    a=v['assessment'];a.pop('omit_via1');a.update(schema='metahz.rfic-driver-input-supply-access-assessment/1',
        version=e.process_geometry.INPUT_SUPPLY_VERSION,control=None,scope=e.INPUT_SUPPLY_SCOPE,**deepcopy(e.INPUT_SUPPLY_CLAIMS))
    # VDD is a separate synthetic fourth original net; no body-domain inference.
    saved=v['saved_inventory'];saved['nets'].append(dict(id='saved.c0.n3',name='SYNTHETIC_VDD',circuit_id='saved.c0'))
    a['original_conductor_support']['net_map']['old.n3']='saved.c0.n3'
    a['landings']=[];queries=[]
    pins=[['control_driver_ch_00.SEL.A'],['control_driver_ch_00.SEL_N.A'],['control_driver_ch_00.SEL.VDD','control_driver_ch_00.SEL_N.VDD']]
    for i,(key,n) in enumerate(zip(('sel_a','sel_n_a','vdd'),(0,1,3),strict=True)):
        poly=dict(outer_dbu=[[1000+i*100,0],[1010+i*100,0],[1010+i*100,10],[1000+i*100,10]],holes_dbu=[])
        def support(symbol):return dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=[f'saved.c0.n{n}'],polygon_dbu=deepcopy(poly),native_layer_symbol=symbol,native_domain_id=None,physical_qualified=False)
        a['landings'].append(dict(key=key,pin_ids=pins[i],old_net=f'old.n{n}',current_lower_net=f'saved.c0.n{n}',
            lower_support=support('metal1_con'),upper_support=support('metal2_con'),missing_via1=False,relation='SAME_SAVED_NATIVE_NET',expected_relation_observed=True))
        queries.append(dict(key=key,pin_ids=deepcopy(pins[i]),lower=deepcopy(poly),upper=deepcopy(poly),cut=deepcopy(poly)))
        for symbol in ('metal1_con','metal2_con'):
            dec=next(d for d in q['native_layer_declarations'] if d['symbol']==symbol)
            v['native_regions'].append(dict(id=f'SYNTHETIC_{key}_{symbol}',database_id=saved['database_id'],net_id=f'saved.c0.n{n}',native_layer_symbol=symbol,
                source_binding=dict(deepcopy(dec),native_layer_name=symbol),circuit_name=saved['top_cell'],coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,polygons=[deepcopy(poly)],native_domain_id=None))
        a['original_conductor_support']['polygon_support'].append(dict(source_region_index=3+i,source_polygon_index=0,symbol='metal1_con',source_native_net=f'old.n{n}',parent_polygon=deepcopy(poly),support=support('metal1_con')))
    substituted=[dict(outer_um=[[5.,5.],[6.,5.],[6.,6.],[5.,6.]],holes_um=[[[5.2,5.2],[5.2,5.4],[5.4,5.4],[5.4,5.2]]])]
    wire=deepcopy(a['original_conductor_support']['polygon_support'][0]['support'])
    a.update(substituted_material=substituted,replacement_wire_support=[dict(shape_id='input_rerouted_sel_wire_0',support=wire)],
        source_geometry_scope='Retained full original conductors plus explicit old SEL wire substitution; old wire coordinates not claimed preserved')
    v['source_queries']=dict(artifact_id=q['geometry_artifact_id'],version=e.process_geometry.INPUT_SUPPLY_VERSION,selector_original_net='old.n0',landings=queries,
        replacement_wire=[dict(id='input_rerouted_sel_wire_0',polygon=deepcopy(wire['polygon_dbu']))],substituted_material=deepcopy(substituted))
    controls=[]
    for i,name in enumerate(e.INPUT_SUPPLY_CONTROLS[1:]):
        cq,cv=deepcopy(q),deepcopy(v)
        for k in ('request_id','attempt_id','nonce','geometry_artifact_id'):cq[k]+='_'+name;cv['request_binding'][k]=cq[k]
        cq['context']['control']=name;cv['assessment']['control']=name;cv['source_queries']['artifact_id']=cq['geometry_artifact_id']
        cv['saved_inventory']['database_id']=cq['attempt_id']+'.saved_readback'
        split='saved.c0.cut';cv['saved_inventory']['nets'].append(dict(id=split,name='SYNTHETIC_ISOLATED_PAD',circuit_id='saved.c0'))
        for r in cv['native_regions']:
            r['database_id']=cv['saved_inventory']['database_id']
            if r['id']==f'SYNTHETIC_{queries[i]["key"]}_metal2_con':r['net_id']=split
        cv['assessment']['landings'][i].update(missing_via1=True,relation='DISTINCT_SAVED_NATIVE_NETS')
        cv['assessment']['landings'][i]['upper_support']['net_ids']=[split]
        compact=dict(schema='metahz.rfic-driver-input-supply-control-assertion/1',request_binding=deepcopy(cv['request_binding']),
            record_reference='synthetic/'+name+'-observation.json',source_reference='synthetic/'+name+'/input-access.yaml',database_reference='synthetic/'+name+'/native/result.l2n',
            source_queries=deepcopy(cv['source_queries']),saved_net_ids=[r['id'] for r in cv['saved_inventory']['nets']],original_net_map=deepcopy(cv['assessment']['original_conductor_support']['net_map']),
            assessment={k:deepcopy(cv['assessment'][k]) for k in ('version','control','landings','replacement_wire_support','expected_topology_observed','all_original_native_partitions_preserved')},
            raw_saved_replay=deepcopy(cv['raw_saved_replay']),verification=deepcopy(e.INPUT_CONTROL_VERIFICATION),**deepcopy(e.INPUT_SUPPLY_CLAIMS))
        controls.append(dict(request=cq,observation=compact))
    v['control_observations']=controls
    return q,v


def test_four_independent_finite_contact_records_preserve_strict_raw_saved_scope():
    q,v=supplied_input_supply();before=deepcopy(v);e.validate_local_observation(v,q)
    assert v==before and v['raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED'
    assert [[r['relation'] for r in c['observation']['assessment']['landings']] for c in v['control_observations']]==[
        ['DISTINCT_SAVED_NATIVE_NETS','SAME_SAVED_NATIVE_NET','SAME_SAVED_NATIVE_NET'],
        ['SAME_SAVED_NATIVE_NET','DISTINCT_SAVED_NATIVE_NETS','SAME_SAVED_NATIVE_NET'],
        ['SAME_SAVED_NATIVE_NET','SAME_SAVED_NATIVE_NET','DISTINCT_SAVED_NATIVE_NETS']]


def test_saved_contacts_retain_observed_strict_raw_saved_mismatch_without_aliasing():
    q,v=supplied_input_supply();e.validate_local_observation(v,q)
    replay=dict(inventory_relation='NOT_ESTABLISHED',terminal_support_relation='NOT_ESTABLISHED',
        issues=['DEVICE_PARAMETER_OR_ROLE_MISMATCH','NET_PARTITION_MISMATCH','TERMINAL_SUPPORT_REPLAY_NOT_ESTABLISHED'],
        native_locator_identity_established=False,native_domain_identity_established=False,physical_qualified=False,
        alias_policy='No implicit alias normalization; official rfmos_model_mapping.lvs is a separate typed transformation requiring verified correspondence',
        scope='Observed layout graph/parameters and terminal-support polygons only; no extracted-to-intended LVS or body-access qualification')
    v['raw_saved_replay']=deepcopy(replay)
    for c in v['control_observations']:c['observation']['raw_saved_replay']=deepcopy(replay)
    before=deepcopy(v);e.validate_local_observation(v,q)
    assert v==before and v['assessment']['expected_topology_observed'] is True


@pytest.mark.parametrize('bad',['missing_control','duplicate_identity','bool_identity','wrong_revision','wrong_profile','wrong_case','wrong_schema','nested_control',
    'joined_negative','split_positive','missing_landing','missing_wire','changed_query','hole_removed','body_promoted','supply_promoted','rf_mode','nonfinite','partition','foreign_control_geometry','offline_graph_promotion','reference_escape','unknown_net'])
def test_contact_mutations_fail_after_independent_positive_admission(bad):
    q,v=supplied_input_supply();e.validate_local_observation(v,q)
    c=v['control_observations'][0];a=v['assessment']
    if bad=='missing_control':v['control_observations'].pop()
    elif bad=='duplicate_identity':c['request']['nonce']=q['nonce'];c['observation']['request_binding']['nonce']=q['nonce']
    elif bad=='bool_identity':c['request']['nonce']=True;c['observation']['request_binding']['nonce']=True
    elif bad=='wrong_revision':c['request']['source_binding']['design_revision_id']='rev_9999'
    elif bad=='wrong_profile':c['request']['profile_id']='foreign'
    elif bad=='wrong_case':c['request']['context']['control']='vdd_via1'
    elif bad=='wrong_schema':c['observation']['schema']=e.DRIVER_OBSERVATION_SCHEMA
    elif bad=='nested_control':c['observation']['control_observations']=[]
    elif bad=='joined_negative':c['observation']['assessment']['landings'][0]['upper_support']['net_ids']=['saved.c0.n0']
    elif bad=='split_positive':a['landings'][0]['relation']='DISTINCT_SAVED_NATIVE_NETS'
    elif bad=='missing_landing':a['landings'].pop()
    elif bad=='missing_wire':a['replacement_wire_support']=[]
    elif bad=='changed_query':a['landings'][0]['lower_support']['polygon_dbu']['outer_dbu'][0][0]+=1
    elif bad=='hole_removed':a['substituted_material'][0]['holes_um']=[]
    elif bad=='body_promoted':c['observation']['body_domain_qualified']=True
    elif bad=='supply_promoted':v['external_supply_connected']=True
    elif bad=='rf_mode':next(p for p in v['saved_inventory']['devices'][0]['parameters'] if p['name']=='rfmode')['value']=0
    elif bad=='nonfinite':v['source_queries']['substituted_material'][0]['outer_um'][0][0]=float('nan')
    elif bad=='partition':a['original_conductor_support']['net_map']['old.n1']='saved.c0.n0'
    elif bad=='foreign_control_geometry':c['observation']['source_queries']['replacement_wire'][0]['polygon']['outer_dbu'][0][0]+=1
    elif bad=='offline_graph_promotion':c['observation']['verification']['full_graph_included']=True
    elif bad=='reference_escape':c['observation']['record_reference']='../foreign.json'
    elif bad=='unknown_net':c['observation']['saved_net_ids'].remove('saved.c0.cut')
    with pytest.raises(ValueError):e.validate_local_observation(v,q)
