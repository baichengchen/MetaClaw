"""Production /2 importer and neutral consumer with SYNTHETIC_ADAPTER_TEST data.

No native database is opened or extraction performed. Polygon records are
deliberately supplied evidence, never a substitute for process qualification.
"""
from copy import deepcopy
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.extraction_modes import build_requested
from metaclaw_solvers.rfic_array import extraction_results as importer, extraction_profile
from metaclaw_solvers.rfic_array.tests.test_extraction_results import case as legacy_case


def supplied_case():
    request,raw,profile=legacy_case.__wrapped__()
    profile['strict_options']=deepcopy(extraction_profile.STRICT_OPTIONS)
    declaration={'symbol':'mim_top','original_gds':None,'derived_expression':'cap_marker & topmetal1',
        'semantic_role':'recognition_region','source_locator':{'path':'SYNTHETIC_PROCESS.lvs','line':7}}
    profile['layer_declarations']=[declaration]
    request.update(native_policy=build_requested(profile),native_layer_declarations=deepcopy(profile['layer_declarations']),
        required_claims=['geometry_recognition','net_inventory'])
    raw.update(schema='metahz.rfic-native-device-extraction/2',circuits=[{'id':'c0','name':request['top_cell'],'cell_index':0}],
        mode_observation={'requested':deepcopy(request['native_policy']),'observed':deepcopy(request['native_policy']),
            'provenance':{'entry':'SYNTHETIC_PROCESS.lvs','source_locators':['SYNTHETIC_PROCESS.lvs:7']},'capture':'native_deck_constants'},
        observation_scope={'netlist_side':'LAYOUT_EXTRACTED','run_mode':'flat','occurrence_expansion':'FLAT_ROOT','parent_obligations':[],
            'database_stage':'in_memory_pre_rfmos_alias','saved_database_relation':'post_alias_identity_not_established'})
    scope={'database_id':request['attempt_id']+'.native','coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','dbu_um':.001}
    raw['layer_registry']=[{**deepcopy(declaration),**scope,'id':'l1','native_layer_index':17,'native_layer_name':'mim_top','persistence':'PERSISTED'}]
    raw['regions']=[{**scope,'id':'r1','layer_id':'l1','circuit_id':'c0','occurrence_path':request['top_cell'],
        'native_domain_id':None,'provenance':{'device_id':'d1','terminal_role':'mim_top','method':'LayoutToNetlist.shapes_of_terminal'},
        'polygons':[{'outer_dbu':[[0,0],[10,0],[10,10],[0,10]],'holes_dbu':[[[3,3],[3,5],[5,5],[5,3]]]}]}]
    raw['terminal_observations']=[]
    for i,term in enumerate(raw['devices'][0]['terminals']):
        raw['terminal_observations'].append({'id':'q'+str(i),'device_id':'d1','terminal_role':term['role'],
            'net_id':term['net_id'],'circuit_id':'c0','occurrence_path':request['top_cell'],
            'coordinate_frame':scope['coordinate_frame'],'dbu_um':scope['dbu_um'],
            'query_status':'OBSERVED' if i==0 else 'EMPTY_NATIVE_QUERY','region_ids':['r1'] if i==0 else [],
            'physical_open_inferred':False,'retrieval_method':'LayoutToNetlist.shapes_of_terminal','additional_transform':'IDENTITY'})
    return request,raw,profile


def normalized(case):
    request,raw,profile=case
    return importer.normalize(request,raw,profile=profile,
        execution={'status':'completed','exit_code':0,'producer':'SYNTHETIC_ADAPTER_TEST'},raw_artifacts=[])


def retained_result(root,case):
    request,raw,profile=case
    root.mkdir(parents=True,exist_ok=True)
    (root/'synthetic-observations.json').write_text(json.dumps(raw))
    yaml_io.write_yaml(root/'execution.yaml',{**{k:deepcopy(request[k]) for k in extraction_evidence.BINDING_FIELDS},
        'producer':'SYNTHETIC_ADAPTER_TEST','status':'COLLECTED','exit_code':0})
    result=normalized(case)
    result['raw_artifacts']=[{'path':'synthetic-observations.json','role':'native_raw_output','media_type':'application/json'},
        {'path':'execution.yaml','role':'execution_receipt','media_type':'application/yaml'}]
    return result


def test_real_importer_preserves_regions_and_separates_unavailable_body_and_empty_query(tmp_path):
    case=supplied_case();result=retained_result(tmp_path,case)
    observed=extraction_evidence.inspect_result(result,request=case[0],artifact_root=tmp_path)
    assert observed['evidence_class']=='synthetic_adapter_test'
    assert observed['native_observation_scope']['unavailable_query_ids']==['q1']
    assert result['regions']==case[1]['regions']
    assert result['regions'][0]['polygons'][0]['holes_dbu']
    entries=result['geometry_interpretation']['associations']
    assert entries[0]['reasons']==['NO_ADMITTED_BODY_ASSOCIATION_POLICY']
    assert entries[1]['reasons']==['EMPTY_NATIVE_QUERY']
    assert all(e['status']=='UNAVAILABLE' and not e['physical_open_inferred'] for e in entries)
    assert not result['physical_qualified'] and not observed['rf_qualified']


@pytest.mark.parametrize('mutate',[
    lambda r:r['mode_observation']['observed']['options'].update(disable_tap_extraction=True),
    lambda r:r['mode_observation'].update(provenance={}),
    lambda r:r['layer_registry'][0].update(semantic_role='body_region'),
    lambda r:r['layer_registry'][0]['source_locator'].update(line=99),
    lambda r:r['terminal_observations'].pop(),
    lambda r:r['terminal_observations'][0].update(additional_transform='MIRROR_AGAIN'),
    lambda r:r['terminal_observations'][1].update(physical_open_inferred=True),
    lambda r:r['terminal_observations'][0].update(occurrence_path='another_instance'),
    lambda r:r['regions'][0].update(database_id='foreign_database'),
    lambda r:r['regions'][0].update(dbu_um=.01),
    lambda r:r['regions'][0]['provenance'].update(device_id='foreign_device'),
    lambda r:r['regions'][0]['provenance'].update(method='annotation_name_guess'),
    lambda r:r['observation_scope'].update(saved_database_relation='same_database_identity'),
    lambda r:r['regions'][0]['polygons'][0].update(holes_dbu=[[[.5,1],[2,1],[2,2]]]),
    lambda r:r['regions'][0].update(polygons=[]),
    lambda r:r['observation_scope'].update(netlist_side='REFERENCE'),
    lambda r:r['circuits'][0].update(name='wrong_top'),
    lambda r:r.update(schema='metahz.rfic-native-device-extraction/1'),
])
def test_production_importer_rejects_semantic_scope_mutations(mutate):
    case=supplied_case();mutate(case[1])
    with pytest.raises(ValueError):normalized(case)


def test_observation_cannot_satisfy_a_comparison_required_request():
    case=supplied_case();case[0]['required_claims'].append('comparison')
    with pytest.raises(ValueError,match='MODE_CHANGED_TO_EXTRACTION_ONLY'):normalized(case)


def test_parent_obligations_cannot_disappear():
    case=supplied_case();case[0]['context']['parent_obligations']=['actual_parent_tap_unresolved']
    with pytest.raises(ValueError,match='parent obligations'):normalized(case)


@pytest.mark.parametrize('mutate',[
    lambda r:r['geometry_interpretation']['associations'][0].update(status='MAPPED'),
    lambda r:r['geometry_interpretation']['body_witnesses'].append({'status':'WITNESS'}),
    lambda r:r['geometry_interpretation'].update(physical_qualified=True),
    lambda r:r['layer_registry'][0].update(semantic_role='body_region'),
    lambda r:r.update(schema=extraction_evidence.SCHEMA),
])
def test_runtime_consumer_rechecks_current_observations_and_unadmitted_claims(tmp_path,mutate):
    case=supplied_case();result=retained_result(tmp_path,case);mutate(result)
    with pytest.raises(ValueError):extraction_evidence.inspect_result(result,request=case[0],artifact_root=tmp_path)


def test_complete_admitted_declaration_swap_cannot_change_native_layer_identity():
    case=supplied_case();request,raw,profile=case
    other={'symbol':'pwell_sub','original_gds':None,'derived_expression':'pwell - isolated',
        'semantic_role':'body_region','source_locator':{'path':'SYNTHETIC_PROCESS.lvs','line':8}}
    profile['layer_declarations'].append(other);request['native_layer_declarations'].append(deepcopy(other))
    raw['layer_registry'][0].update(deepcopy(other))
    with pytest.raises(ValueError,match='native layer'):normalized(case)


def test_duplicate_persisted_native_index_cannot_claim_distinct_layers():
    case=supplied_case();second=deepcopy(case[1]['layer_registry'][0]);second['id']='l2'
    case[1]['layer_registry'].append(second)
    with pytest.raises(ValueError,match='native layer'):normalized(case)


def test_no_native_net_cannot_supply_observed_terminal_geometry():
    case=supplied_case();case[1]['devices'][0]['terminals'][0]['net_id']=None
    case[1]['terminal_observations'][0]['net_id']=None
    with pytest.raises(ValueError,match='net-terminal'):normalized(case)


def test_empty_query_cannot_hide_its_retained_region():
    case=supplied_case();case[1]['terminal_observations'][0].update(query_status='EMPTY_NATIVE_QUERY',region_ids=[])
    with pytest.raises(ValueError,match='orphan'):normalized(case)
