"""Supplied synthetic observations and real integer pya polygon operations only.

No database read, native extraction, PCell generation or physical qualification.
"""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import extraction_regions as policy


def polygon(points,holes=()):return {'outer_dbu':points,'holes_dbu':list(holes)}
def box(x0,y0,x1,y1):return polygon([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
def scope():return {'database_id':'synthetic_db','circuit_id':'c0','occurrence_path':['TOP'],
    'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','dbu_um':.003}
def layer(identity,role,index):return {'id':identity,**{k:v for k,v in scope().items() if k not in ('circuit_id','occurrence_path')},
    'native_layer_index':index,'semantic_role':role,'persistence':'PERSISTED',
    'source_locator':{'path':'SYNTHETIC_TEST_POLICY','line':1}}
def region(identity,polygons,domain='well0',layer_id='body'):
    return {'id':identity,**scope(),'layer_id':layer_id,'polygons':polygons,'native_domain_id':domain,
        'provenance':{'method':'SYNTHETIC_ADAPTER_TEST'}}
def observation():return {'id':'terminal0',**{k:v for k,v in scope().items() if k!='database_id'},
    'device_id':'d0','terminal_role':'B','query_status':'OBSERVED','region_ids':['annotation'],
    'additional_transform':'IDENTITY','physical_open_inferred':False}


@pytest.fixture
def case():
    pytest.importorskip('pya')
    return {'terminal':observation(),'database_id':'synthetic_db',
        'regions':[region('annotation',[box(1,1,5,5)],None,'annotation'),region('well',[box(0,0,10,10)])],
        'layer_registry':[layer('annotation','terminal_annotation',4),layer('body','body_region',5)],
        'domain_region_ids':['well'],'expected_role':'body_region'}


def associate(case):
    return policy.associate_terminal(**case)


def test_complete_mapping_has_exact_scope_and_does_not_qualify(case):
    result=associate(case)
    assert result['status']=='MAPPED' and result['candidates']==['well0']
    assert result['witnesses'][0]['scope']==scope()
    assert not result['physical_qualified'] and not result['physical_open_inferred']


def test_holes_and_nonrectangular_bounds_never_admit(case):
    case['regions'][1]['polygons']=[polygon([[0,0],[10,0],[10,10],[0,10]],
        [[[1,1],[6,1],[6,6],[1,6]]])]
    assert associate(case)['status']=='UNMAPPED'
    case['regions'][1]['polygons']=[polygon([[0,0],[10,0],[0,10]])]
    case['regions'][0]['polygons']=[box(7,7,9,9)]
    assert associate(case)['status']=='UNMAPPED'


def test_same_domain_union_coverage_but_distinct_domains_are_ambiguous(case):
    case['regions'][1]['polygons']=[box(0,0,3,10)]
    case['regions'].append(region('well_right',[box(3,0,10,10)]))
    case['domain_region_ids'].append('well_right')
    assert associate(case)['status']=='MAPPED'
    case['regions'][-1]['native_domain_id']='isolated_well'
    result=associate(case)
    assert result['status']=='AMBIGUOUS' and 'COVERAGE_REQUIRES_DISTINCT_DOMAINS' in result['reasons']
    assert result['witnesses']==[]


def test_several_containing_domains_stay_ambiguous_and_order_independent(case):
    case['regions'].append(region('other_well',[box(0,0,10,10)],'other'))
    case['domain_region_ids'].append('other_well')
    original=associate(case)
    assert original['status']=='AMBIGUOUS'
    case['regions'].reverse();case['layer_registry'].reverse();case['domain_region_ids'].reverse()
    assert associate(case)==original


@pytest.mark.parametrize('status',['EMPTY_NATIVE_QUERY','UNSUPPORTED_API','NO_NET_TERMINAL_REFERENCE','QUERY_ERROR','LAYER_NOT_PERSISTED'])
def test_unavailable_query_is_not_physical_open(case,status):
    case['terminal']['query_status']=status
    result=associate(case)
    assert result['status']=='UNAVAILABLE' and not result['physical_open_inferred']
    assert result['reasons']==[status]


@pytest.mark.parametrize('field,value,reason',[
    ('database_id','other_db','LAYER_SCOPE_MISMATCH'),('dbu_um',.001,'LAYER_SCOPE_MISMATCH'),
    ('persistence','LAYER_NOT_PERSISTED','LAYER_NOT_PERSISTED'),('semantic_role','UNBOUND','SEMANTIC_ROLE_UNAVAILABLE')])
def test_matching_native_integer_index_is_not_semantic_identity(case,field,value,reason):
    case['layer_registry'][0][field]=value
    assert associate(case)['reasons']==[reason]


def test_null_native_domain_never_derived_from_labels_and_parent_missing_deferred(case):
    case['regions'][1]['native_domain_id']=None
    assert associate(case)['status']=='UNAVAILABLE'
    case['terminal']['occurrence_path']=[]
    assert associate(case)['status']=='PARENT_CONTEXT_REQUIRED'


def test_other_occurrence_cannot_supply_geometry_but_does_not_poison_correct_candidate(case):
    other=region('other',[box(0,0,10,10)])
    other['occurrence_path']=['TOP','second']
    case['regions'].append(other);case['domain_region_ids'].append('other')
    assert associate(case)['status']=='MAPPED'
    case['domain_region_ids']=['other']
    assert associate(case)['status']=='UNAVAILABLE'


def test_mirrored_nested_occurrence_coordinates_used_once(case):
    for row in [case['terminal'],*case['regions']]:row['occurrence_path']=['TOP','channel','mirror']
    case['regions'][0]['polygons']=[polygon([[-15,2],[-11,2],[-11,4],[-13,4],[-13,6],[-15,6]])]
    case['regions'][1]['polygons']=[box(-16,0,-10,7)]
    assert associate(case)['status']=='MAPPED'
    case['terminal']['additional_transform']='APPLY_DEVICE_PLACEMENT'
    assert associate(case)['reasons']==['FRAME_TRANSFORM_NOT_ADMITTED']


def test_integer_dbu_and_hole_integrity_required(case):
    case['regions'][0]['polygons'][0]['outer_dbu'][0][0]=1.5
    with pytest.raises(ValueError,match='integer DBU'):associate(case)
    case['regions'][0]['polygons']=[polygon([[0,0],[3,0],[3,3],[0,3]],[[[8,8],[9,8],[9,9],[8,9]]])]
    with pytest.raises(ValueError,match='Hole outside'):associate(case)


def graph():
    kinds=['BODY_ANNOTATION','BODY_REGION','TAP','CONTACT','HARD_METAL','BIAS_ENDPOINT']
    nodes=[{'id':str(i),'kind':kind,'domain_id':'VSS','native_domain_id':'well0',
        **scope(),'native_locator':'synthetic:'+str(i)} for i,kind in enumerate(kinds)]
    relations=['ANNOTATION_IN_BODY_REGION','REGION_TO_TAP','TAP_TO_CONTACT','CONTACT_TO_METAL','BIAS_ENDPOINT']
    edges=[{'id':'e'+str(i),'source':str(i),'target':str(i+1),'relation':relation,'admitted':True,
        'evidence_ref':'SYNTHETIC_TEST_EDGE','source_rule':'SYNTHETIC_TEST_RULE',
        'evidence_class':'SYNTHETIC_ADAPTER_TEST'} for i,relation in enumerate(relations)]
    return nodes,edges


def witness(nodes,edges,**kwargs):return policy.body_witness(nodes,edges,start='0',endpoint='5',domain_id='VSS',**kwargs)


def test_body_witness_requires_region_tap_contact_and_bias_sequence():
    nodes,edges=graph()
    assert witness(nodes,edges)['status']=='WITNESS_ON_SUPPLIED_GRAPH'
    for omitted in ('e1','e2','e3'):
        result=witness(nodes,[e for e in edges if e['id']!=omitted])
        assert result['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH' and not result['physical_open_inferred']
    edges[1]['target']='3';edges[1]['relation']='TAP_TO_CONTACT'
    assert witness(nodes,edges)['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'


def test_bulk_annotation_wrong_domain_and_unadmitted_edge_cannot_close():
    nodes,edges=graph();nodes[2]['kind']='BODY_ANNOTATION'
    assert witness(nodes,edges)['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'
    nodes,edges=graph();nodes[5]['domain_id']='VDD'
    assert witness(nodes,edges)['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'
    nodes,edges=graph();edges[2]['source_rule']=''
    assert witness(nodes,edges)['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'
    nodes,edges=graph();nodes[2]['native_domain_id']='isolated_well'
    assert witness(nodes,edges)['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'


def test_shared_body_success_does_not_repair_missing_source_hard_route():
    nodes,edges=graph()
    nodes.append({**nodes[0],'id':'other_body'})
    edges.append({**edges[0],'id':'other_body_edge','source':'other_body'})
    assert witness(nodes,edges)['status']=='WITNESS_ON_SUPPLIED_GRAPH'
    assert policy.body_witness(nodes,edges,start='other_body',endpoint='5',domain_id='VSS')['status']=='WITNESS_ON_SUPPLIED_GRAPH'
    nodes.append({**nodes[4],'id':'source_island'})
    edges.append({**edges[1],'id':'wrong_soft_bridge','source':'source_island','target':'1','relation':'HARD_METAL_CONTINUITY'})
    result=policy.source_hard_route(nodes,edges,start='source_island',endpoint='5',domain_id='VSS')
    assert result['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'


def test_hard_continuity_can_be_traversed_backwards_but_no_domain_crossing():
    nodes,edges=graph();nodes.append({**nodes[4],'id':'source_island'})
    edges.append({**edges[3],'id':'reverse','source':'4','target':'source_island','relation':'HARD_METAL_CONTINUITY'})
    assert policy.source_hard_route(nodes,edges,start='source_island',endpoint='5',domain_id='VSS')['status']=='WITNESS_ON_SUPPLIED_GRAPH'
    nodes[-1]['database_id']='other_database'
    assert policy.source_hard_route(nodes,edges,start='source_island',endpoint='5',domain_id='VSS')['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'


def test_unresolved_parent_never_disappears_even_with_local_witness():
    nodes,edges=graph()
    result=witness(nodes,edges,parent_obligations=[{'id':'shared_tap','status':'UNAVAILABLE'}])
    assert result['status']=='PARENT_CONTEXT_REQUIRED'
    assert result['parent_obligations']==['shared_tap']


def test_importer_bridge_uses_same_policy_and_keeps_missing_native_domains_unknown(case):
    raw={'schema':'metahz.rfic-native-device-extraction/2','layer_registry':case['layer_registry'],
        'regions':case['regions'],'terminal_observations':[case['terminal']]}
    assert policy.interpret_observations(raw)['associations'][0]['status']=='UNAVAILABLE'
    admitted={'terminal_annotation':'body_region'}
    result=policy.interpret_observations(raw,role_policy=admitted)
    assert result['associations'][0]['status']=='MAPPED' and result['body_witnesses']==[]
    raw['regions'][1]['native_domain_id']=None
    assert policy.interpret_observations(raw,role_policy=admitted)['associations'][0]['status']=='UNAVAILABLE'
    assert not result['physical_qualified']


def test_exact_shape_role_provenance_and_scope_are_required(case):
    case['layer_registry'][1]['semantic_role']='tap_region'
    assert associate(case)['status']=='UNAVAILABLE'
    case['layer_registry'][1]['semantic_role']='body_region'
    case['regions'][1]['provenance']={}
    assert associate(case)['reasons']==['NATIVE_DOMAIN_PROVENANCE_UNAVAILABLE']
    case['regions'][0]['coordinate_frame']='DEVICE_LOCAL'
    assert associate(case)['reasons']==['REGION_SCOPE_MISMATCH']


def test_parent_edge_requires_matching_verified_obligation_and_retains_witness():
    nodes,edges=graph();nodes.append({**nodes[4],'id':'parent_metal','occurrence_path':['TOP','parent']})
    nodes[5]['occurrence_path']=['TOP','parent']
    edges[-1]['source']='parent_metal'
    edges.append({**edges[-1],'id':'parent_edge','source':'4','target':'parent_metal',
        'relation':'VERIFIED_PARENT_INTERFACE','parent_obligation_id':'parent'})
    assert witness(nodes,edges)['status']=='NO_WITNESS_ON_SUPPLIED_GRAPH'
    result=witness(nodes,edges,parent_obligations=[{'id':'parent','status':'VERIFIED',
        'source_rule':'SYNTHETIC_PARENT_RULE','evidence_ref':'SYNTHETIC_PARENT_LINK'}])
    assert result['status']=='WITNESS_ON_SUPPLIED_GRAPH'
    assert result['start']=='0' and result['endpoint']=='5'
    assert len(result['evidence_edges'])==6 and len(result['evidence_nodes'])==7


def test_unknown_queries_need_no_optional_geometry_kernel(case,monkeypatch):
    import builtins
    original=builtins.__import__
    def guard(name,*args,**kwargs):
        if name=='pya':raise AssertionError('Unavailable observation imported native kernel')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guard)
    raw={'schema':'metahz.rfic-native-device-extraction/2','layer_registry':case['layer_registry'],
        'regions':case['regions'],'terminal_observations':[case['terminal']]}
    assert policy.interpret_observations(raw)['associations'][0]['status']=='UNAVAILABLE'
    case['terminal']['query_status']='EMPTY_NATIVE_QUERY'
    assert policy.interpret_observations(raw,role_policy={'terminal_annotation':'body_region'})['associations'][0]['status']=='UNAVAILABLE'


def test_aggregate_geometry_and_interpretation_work_are_bounded(case,monkeypatch):
    monkeypatch.setattr(policy,'MAX_VERTICES',4)
    with pytest.raises(ValueError,match='Aggregate polygon'):associate(case)
    monkeypatch.setattr(policy,'MAX_VERTICES',200000)
    monkeypatch.setattr(policy,'MAX_INTERPRETATION_WORK',1)
    raw={'schema':'metahz.rfic-native-device-extraction/2','layer_registry':case['layer_registry'],
        'regions':case['regions'],'terminal_observations':[case['terminal']]}
    with pytest.raises(ValueError,match='work ceiling'):
        policy.interpret_observations(raw,role_policy={'terminal_annotation':'body_region'})
