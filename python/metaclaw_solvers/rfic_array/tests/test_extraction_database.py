"""Independent supplied-record readback contracts; no native file is opened."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import extraction_database as ed


def records():
    polygon={'outer_dbu':[[0,0],[0,10],[10,10],[10,0]],'holes_dbu':[]}
    raw={'top_cell':'top','dbu_um':.001,
        'circuits':[{'id':'c0','name':'top','cell_index':0}],
        'nets':[{'id':'n1','name':'PLUS','circuit_id':'c0'},{'id':'n2','name':'MINUS','circuit_id':'c0'}],
        'devices':[{'id':'d1','name':'$1','family':'cap_cmim',
            'raw_locator':{'circuit_name':'top'},
            'parameters':[{'name':'w','value':6.99,'unit':'um'}],
            'terminals':[{'role':'mim_top','net_id':'n1'},{'role':'mim_btm','net_id':'n2'}]}],
        'layer_registry':[{'id':'l0','native_layer_name':'mim_top'},{'id':'l1','native_layer_name':'mim_btm'}],
        'regions':[{'id':'r0','layer_id':'l0','polygons':[deepcopy(polygon)]},
                   {'id':'r1','layer_id':'l1','polygons':[deepcopy(polygon)]}],
        'terminal_observations':[{'device_id':'d1','terminal_role':role,'query_status':'OBSERVED','region_ids':[f'r{i}']}
            for i,role in enumerate(('mim_top','mim_btm'))]}
    saved=deepcopy(raw)
    saved['circuits'][0]['id']='saved.c12'
    for n in saved['nets']:
        n['circuit_id']='saved.c12';n['id']='saved.'+n['id']
    saved['devices'][0]['id']='saved.d8'
    for t in saved['devices'][0]['terminals']:t['net_id']='saved.'+t['net_id']
    for i,q in enumerate(saved['terminal_observations']):
        q.pop('region_ids');q['device_id']='saved.d8'
        q['regions']=[{'native_layer_index':400+i,'native_layer_name':('mim_top','mim_btm')[i],
                       'polygons':[deepcopy(polygon)]}]
    return raw,saved


def test_independent_ids_and_layer_indexes_are_not_assumed_stable():
    raw,saved=records();result=ed.compare(raw,saved)
    assert result['inventory_relation']=='EXACT_OBSERVED_INVENTORY_MATCH'
    assert result['terminal_support_relation']=='EXACT_NAMED_LAYER_DBU_POLYGONS'
    assert not result['native_locator_identity_established']
    assert not result['native_domain_identity_established']
    assert not result['physical_qualified']


@pytest.mark.parametrize('defect',['parameter','units','role','partition','body_omission','alias'])
def test_inventory_defects_are_not_normalized_away(defect):
    raw,saved=records();d=saved['devices'][0]
    if defect=='parameter':d['parameters'][0]['value']=7.
    elif defect=='units':d['parameters'][0]['unit']='m'
    elif defect=='role':d['terminals'][0]['role']='wrong'
    elif defect=='partition':d['terminals'][0]['net_id']=d['terminals'][1]['net_id']
    elif defect=='body_omission':raw['devices'][0]['terminals'].append({'role':'SUB','net_id':None})
    else:d['family']='sg13_lv_nmos'
    assert ed.compare(raw,saved)['inventory_relation']=='NOT_ESTABLISHED'


@pytest.mark.parametrize('defect',['layer','polygon','hole','missing','empty','transform'])
def test_geometry_and_availability_mismatch_does_not_become_access(defect):
    raw,saved=records();q=saved['terminal_observations'][0];p=q['regions'][0]['polygons'][0]
    if defect=='layer':q['regions'][0]['native_layer_name']='mim_btm'
    elif defect=='polygon':p['outer_dbu'][0]=[1,0]
    elif defect=='hole':p['holes_dbu']=[[[2,2],[2,3],[3,3],[3,2]]]
    elif defect=='missing':saved['terminal_observations'].pop()
    elif defect=='empty':q.update(query_status='EMPTY_NATIVE_QUERY',regions=[])
    else:p['outer_dbu']=[[x+100,y] for x,y in p['outer_dbu']]
    result=ed.compare(raw,saved)
    assert result['terminal_support_relation']=='NOT_ESTABLISHED'
    assert not result['native_domain_identity_established']


def test_polygon_start_and_winding_are_not_second_placement_transforms():
    raw,saved=records();p=saved['terminal_observations'][0]['regions'][0]['polygons'][0]
    p['outer_dbu']=[[10,10],[0,10],[0,0],[10,0]]
    assert ed.compare(raw,saved)['terminal_support_relation']=='EXACT_NAMED_LAYER_DBU_POLYGONS'


def test_body_layers_are_not_inferred_from_auto_names_or_annotations():
    device={'id':'Q1','family':'npn13G2','terminals':[{'role':'S','net_id':'SUBSTRATE'}]}
    result=ed.body_query_plan([device],[{'name':'l1'},{'name':'SUBSTRATE'}])[0]
    assert result['status']=='SEMANTIC_LAYERS_NOT_PERSISTED'
    assert result['native_domain_id'] is None and not result['body_access_verified']
    named=[{'name':n} for n in ed.BODY_PLANS['npn13G2']['layers']]
    result=ed.body_query_plan([device],named)[0]
    assert result['status']=='SOURCE_SEMANTIC_BINDING_AND_SPATIAL_PATH_STILL_REQUIRED'
    assert not result['body_access_verified']


def test_native_inventory_reads_actual_supplied_objects(monkeypatch):
    class Obj:
        def __init__(self,**kw):self.__dict__.update(kw)
    top=Obj(name='top',cell_index=4,each_subcircuit=lambda:iter([]))
    klass=Obj(name='cap_cmim',parameter_definitions=lambda:[Obj(id=0,name='w')],
        terminal_definitions=lambda:[Obj(id=0,name='mim_top'),Obj(id=1,name='mim_btm')])
    device=Obj(id=lambda:9,name='',expanded_name=lambda:'$9',device_class=lambda:klass,
        parameter=lambda i:6.99,trans='r0 *1 0,0')
    nets=[Obj(cluster_id=i+1,name='',each_terminal=lambda:[]) for i in range(2)]
    device.net_for_terminal=lambda i:nets[i]
    for i,net in enumerate(nets):
        ref=Obj(device=lambda:device,terminal_id=lambda i=i:i)
        net.each_terminal=lambda ref=ref:iter([ref])
    top.each_net=lambda:iter(nets);top.each_device=lambda:iter([device])
    native=Obj(internal_layout=lambda:Obj(dbu=.001),
        netlist=lambda:Obj(top_circuits=lambda:[top],each_circuit=lambda:iter([top])),
        layer_indexes=lambda:[],layer_name=lambda i:'unused')
    monkeypatch.setattr(ed,'terminal_support',lambda *a,**k:dict(query_status='EMPTY_NATIVE_QUERY',regions=[]))
    result=ed.inventory(native,database_id='attempt.saved',top_cell='top',dbu_um=.001)
    assert result['devices'][0]['parameters']==[{'name':'w','value':6.99,'unit':'um'}]
    assert [t['net_id'] for t in result['devices'][0]['terminals']]==['saved.c0.n1','saved.c0.n2']
    assert result['native_domain_identity']=='UNAVAILABLE'
    with pytest.raises(ValueError,match='DBU'):ed.inventory(native,database_id='x',top_cell='top',dbu_um=.005)
    # Same supplied object with a newly admitted family retains historical
    # unknown units by default, and uses the reviewed opt-in table explicitly.
    from metaclaw_solvers.rfic_array.extraction_profile import families_for_policy, INDUCTOR_FAMILY_POLICY
    klass.name='inductor'
    legacy=ed.inventory(native,database_id='old',top_cell='top',dbu_um=.001)
    assert legacy['devices'][0]['parameters'][0]['unit']=='unknown'
    families=families_for_policy(INDUCTOR_FAMILY_POLICY)
    current=ed.inventory(native,database_id='new',top_cell='top',dbu_um=.001,families=families)
    assert current['devices'][0]['parameters'][0]['unit']=='um'
    families['inductor']['parameter_units']['w']='m'
    with pytest.raises(ValueError,match='family table'):
        ed.inventory(native,database_id='bad',top_cell='top',dbu_um=.001,families=families)


def test_duplicate_device_names_are_not_an_invented_stage_crosswalk():
    raw,saved=records();saved['devices'].append(deepcopy(saved['devices'][0]))
    with pytest.raises(ValueError,match='Ambiguous'):ed.compare(raw,saved)


def _body_source():
    declarations=[];registry=[]
    for i,name in enumerate(ed.BODY_PLANS['npn13G2']['layers']):
        row={'symbol':name,'source_locator':{'path':'rule_decks/example.lvs','line':i+1},
             'derived_expression':'retained_source_expression_'+name,
             'semantic_role':'body_region' if name in ('pwell','npn_sub') else
                'tap_region' if name=='ptap' else 'cut_contact' if name=='cont_drw' else 'hard_conductor',
             'original_gds':{'layer':6,'datatype':0} if name=='cont_drw' else None}
        declarations.append(row)
        registry.append(dict(deepcopy(row),persistence='PERSISTED',native_layer_name=name,
            database_id='attempt.native',dbu_um=.001,coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL'))
    return {'attempt_id':'attempt','dbu_um':.001,'native_layer_declarations':declarations},{'layer_registry':registry}


@pytest.mark.parametrize('defect',['role','expression','locator','name','gds','database','frame','duplicate'])
def test_body_semantics_require_captured_source_identity(defect):
    request,raw=_body_source();row=raw['layer_registry'][-2]
    if defect=='role':row['semantic_role']='body_region'
    elif defect=='expression':row['derived_expression']='invented'
    elif defect=='locator':row['source_locator']['line']=999
    elif defect=='name':row['native_layer_name']='l99'
    elif defect=='gds':row['original_gds']['layer']=8
    elif defect=='database':row['database_id']='other.native'
    elif defect=='frame':row['coordinate_frame']='DEVICE_LOCAL'
    else:raw['layer_registry'].append(deepcopy(row))
    with pytest.raises(ValueError):ed.source_layer_bindings(request,raw)


def _source_mask_native_copy():
    """Retained native source-stack failure shape, with synthetic attempt ID."""
    declaration={'symbol':'topvia1_drw','original_gds':{'layer':125,'datatype':0},
        'source_locator':{'path':'rule_decks/layers_definitions.lvs','line':1109},
        'derived_expression':'get_polygons(125, 0)','semantic_role':'source_mask'}
    canonical=dict(deepcopy(declaration),id='layer.198',database_id='synthetic.native',
        native_layer_index=198,native_layer_name='topvia1_drw',persistence='PERSISTED',
        coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001)
    auto=dict(deepcopy(canonical),id='layer.286',native_layer_index=286,native_layer_name='l4')
    return {'attempt_id':'synthetic','dbu_um':.001,'native_layer_declarations':[declaration]}, {'layer_registry':[canonical,auto]}


def test_auto_named_mask_copy_remains_unadmitted_without_poisoning_canonical_binding():
    request,raw=_source_mask_native_copy();original=deepcopy(raw)
    report=ed.source_layer_binding_report(request,raw)
    assert list(report['bindings'])==['topvia1_drw']
    assert report['bindings']['topvia1_drw']['native_layer_name']=='topvia1_drw'
    excluded=report['unadmitted_native_layers']
    assert len(excluded)==1 and excluded[0]['status']=='UNADMITTED_NATIVE_NAME'
    assert excluded[0]['native_record']['native_layer_name']=='l4'
    assert excluded[0]['semantic_binding_created'] is False
    assert excluded[0]['geometry_equivalence_established'] is False
    assert not report['strict_replay_modified'] and raw==original
    assert ed.source_layer_bindings(request,raw)==report['bindings']
    # Ordering does not choose the alias over its canonical source symbol.
    raw['layer_registry'].reverse()
    assert ed.source_layer_bindings(request,raw)==report['bindings']


@pytest.mark.parametrize('defect',['canonical_missing','canonical_duplicate','canonical_db',
    'locator','expression','gds','dbu','database','frame','derived_not_mask','not_auto_name',
    'native_index_collision','native_id_collision','alias_duplicate'])
def test_auto_named_copy_cannot_supply_or_weaken_semantic_provenance(defect):
    request,raw=_source_mask_native_copy();canonical,auto=raw['layer_registry']
    if defect=='canonical_missing':raw['layer_registry'].pop(0)
    elif defect=='canonical_duplicate':raw['layer_registry'].append(deepcopy(canonical))
    elif defect=='canonical_db':canonical['database_id']='other.native'
    elif defect=='locator':auto['source_locator']['line']+=1
    elif defect=='expression':auto['derived_expression']='get_polygons(126, 0)'
    elif defect=='gds':auto['original_gds']['layer']=126
    elif defect=='dbu':auto['dbu_um']=.005
    elif defect=='database':auto['database_id']='other.native'
    elif defect=='frame':auto['coordinate_frame']='DEVICE_LOCAL'
    elif defect=='derived_not_mask':
        for row in [request['native_layer_declarations'][0],canonical,auto]:
            row['semantic_role']='hard_conductor';row['original_gds']=None
    elif defect=='not_auto_name':auto['native_layer_name']='plausible_but_unbound'
    elif defect=='native_index_collision':auto['native_layer_index']=canonical['native_layer_index']
    elif defect=='native_id_collision':auto['id']=canonical['id']
    else:raw['layer_registry'].append(deepcopy(auto))
    with pytest.raises(ValueError):ed.source_layer_binding_report(request,raw)


def test_binding_exclusion_does_not_relax_raw_saved_terminal_support_comparison():
    raw,saved=records()
    raw['layer_registry'][0]['native_layer_name']='l4'
    assert ed.compare(raw,saved)['terminal_support_relation']=='NOT_ESTABLISHED'


def _body_fixture():
    pya=pytest.importorskip('pya')
    request,raw=_body_source();bindings=ed.source_layer_bindings(request,raw)
    base=pya.Region(pya.Box(0,0,10,10))-pya.Region(pya.Box(4,4,6,6))
    data={name:base for name in bindings}
    data['cont_drw']=pya.Region(pya.Box(0,0,2,2))
    data['metal1_con']=pya.Region(pya.Box(0,0,1,1))
    calls=[]
    class Native:
        def polygons_by_name(self,name):return name
        def shapes_of_net(self,net,layer,recursive):
            calls.append((net,layer,recursive));assert recursive is False
            return data[layer]
    layers=[{'name':name,'original_gds':row['original_gds']} for name,row in bindings.items()]
    device={'id':'saved.Q1','family':'npn13G2','terminals':[{'role':'S','net_id':'saved.n1'}],
        'raw_locator':{'circuit_id':'saved.c0','circuit_name':'top'}}
    rules=[{'layers':['cont_drw','metal1_con'],'statement':'connect(cont_drw, metal1_con)',
            'source_locators':[{'path':'rule_decks/general_connections.lvs','line':35}]}]
    return Native(),[device],{'saved.n1':object()},layers,bindings,rules,data,calls


def test_actual_region_kernel_preserves_holes_and_narrow_overlap_meaning():
    native,devices,nets,layers,bindings,rules,data,calls=_body_fixture()
    result=ed.body_net_observations(native,devices,nets,layers,bindings,
        database_id='attempt.saved',dbu_um=.001,rule_locators=rules)
    assert len(calls)==5 and all(c[2] is False for c in calls)
    body=result['body_terminal_net_observations'][0]
    assert body['query_status']=='NET_REGIONS_QUERIED'
    assert body['native_domain_id'] is None and not body['body_access_verified']
    assert body['additional_transform']=='IDENTITY' and not body['physical_open_inferred']
    overlap=body['overlap_observations'][0]
    assert overlap['intersection_area_dbu2']==1 and not overlap['physical_path_verified']
    pwell=next(r for r in result['body_net_regions'] if r['symbol']=='pwell')
    assert len(pwell['polygons'][0]['holes_dbu'])==1
    assert pwell['source_binding']==bindings['pwell']


@pytest.mark.parametrize('defect,expected',[
    ('missing_binding','SOURCE_BINDING_UNAVAILABLE'),('missing_layer','SEMANTIC_LAYER_NOT_PERSISTED'),
    ('wrong_saved_gds','SAVED_LAYER_SOURCE_MISMATCH'),('empty','EMPTY_NATIVE_QUERY'),('error','QUERY_ERROR')])
def test_body_query_unavailability_does_not_imply_physical_open(defect,expected):
    native,devices,nets,layers,bindings,rules,data,calls=_body_fixture()
    if defect=='missing_binding':del bindings['cont_drw']
    elif defect=='missing_layer':layers[:]=[r for r in layers if r['name']!='cont_drw']
    elif defect=='wrong_saved_gds':next(r for r in layers if r['name']=='cont_drw')['original_gds']={'layer':8,'datatype':0}
    elif defect=='empty':data['cont_drw']=pytest.importorskip('pya').Region()
    else:del data['cont_drw']
    result=ed.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001,rule_locators=rules)
    row=next(r for r in result['body_net_regions'] if r['symbol']=='cont_drw')
    assert row['query_status']==expected and row['polygons']==[]
    assert row['native_domain_id'] is None and not row['physical_open_inferred']
    assert not result['body_terminal_net_observations'][0]['body_access_verified']


def test_same_native_net_queries_are_deduplicated_and_null_body_is_explicit():
    native,devices,nets,layers,bindings,rules,data,calls=_body_fixture()
    devices.append(deepcopy(devices[0]));devices[-1]['id']='saved.Q2'
    devices.append(deepcopy(devices[0]));devices[-1]['id']='saved.Q3';devices[-1]['terminals'][0]['net_id']=None
    result=ed.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001)
    assert len(calls)==5 and len(result['body_net_regions'])==5
    assert result['body_terminal_net_observations'][-1]['query_status']=='NO_NET_TERMINAL_REFERENCE'
    assert result['body_terminal_net_observations'][-1]['region_ids']==[]


def test_body_polygon_limit_stops_before_unbounded_output():
    native,devices,nets,layers,bindings,rules,data,calls=_body_fixture()
    with pytest.raises(OverflowError):
        ed.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001,budget=[0,100])
