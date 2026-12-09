"""Portable process observations, not execution authentication or RF evidence.

Authoring checks retained native files through their existing adapters. Reopening
checks included data only and never follows a path or starts a process.
"""
from copy import deepcopy
from collections import Counter
import json
import math
from pathlib import PurePosixPath

from .records import closed, identifier, same, RfDesignError
from . import extraction_evidence, process_geometry

SCHEMA = 'metahz.rfdesign-process-evidence/v1'
REQUEST_FIELDS = (*extraction_evidence.BINDING_FIELDS, 'native_policy',
                  'native_layer_declarations', 'context', 'required_claims')
LOCAL_SCHEMAS = (
    'metahz.rfic-output-local-reference-return-observation/1',
    'metahz.rfic-output-delay-shunt-observation/1',
    'metahz.phase-delay-branch-observation/1',
    'metahz.phase-local-return-join-observation/1',
    'metahz.phase-common-rf-input-observation/1',
    'metahz.phase-common-rf-output-observation/1',
    'metahz.phase-sel-input-pair-observation/1',
    'metahz.phase-sel-output-pair-observation/1',
    'metahz.phase-sel-stem-observation/1',
    'metahz.phase-sel-complement-observation/1',
    'metahz.rfic-driver-output-access-observation/1',
)
BUS_COMMON_PREDICATES = ('primitive_inventory_preserved','terminal_statuses_preserved',
    'expected_partition_observed','full_original_native_polygons_preserved',
    'prior_joined_local_return_preserved','separate_native_body_net_preserved',
    'prior_gate_body_finger_relations_preserved','inherited_distributed_classifications_current',
    'expected_topology_observed')
BUS_SCOPES = {
    'metahz.phase-common-rf-input-observation/1': (
        ('input_drains_same_saved_net',),
        'Finite common input drain bus only; no parent source port, RF/PEX/LVS or body-domain qualification'),
    'metahz.phase-common-rf-output-observation/1': (
        ('output_sources_same_saved_net','prior_common_input_bus_preserved'),
        'Finite common output source bus only; no parent load port, RF/PEX/LVS or body-domain qualification'),
    'metahz.phase-sel-input-pair-observation/1': (
        ('selector_pair_same_saved_net','prior_common_input_bus_preserved','prior_common_output_bus_preserved'),
        'Finite common selector resistor-side pair only; no complete selector buses, parent driver, RF/PEX/LVS or body-domain qualification'),
    'metahz.phase-sel-output-pair-observation/1': (
        ('selector_pair_same_saved_net','prior_common_input_bus_preserved','prior_common_output_bus_preserved',
         'prior_selector_input_pair_preserved'),
        'Finite output selector resistor-side pair only; prior input pair preserved and separate; no complete selector buses, parent driver, RF/PEX/LVS or body-domain qualification'),
    'metahz.phase-sel-stem-observation/1': (
        ('selector_all_four_same_saved_net','source_selector_pairs_preserved','gate_outputs_separate_from_selector',
         'prior_common_input_bus_preserved','prior_common_output_bus_preserved'),
        'Finite four-terminal SEL resistor-side bus only; SEL_N, driver, timing, RF/PEX/LVS and body-domain qualification remain unestablished'),
}
COMPLEMENT_PREDICATES=('primitive_inventory_preserved','terminal_statuses_preserved','expected_partition_observed',
    'full_original_native_polygons_preserved','selector_complement_all_four_same_saved_net','source_accesses_supported',
    'new_landings_and_control_supported','new_wires_supported','prior_sel_bus_preserved_and_separate',
    'gate_outputs_separate_from_selector','separate_native_body_net_preserved','prior_gate_body_finger_relations_preserved',
    'inherited_distributed_classifications_current','expected_topology_observed')
COMPLEMENT_SCOPE='Finite four-terminal SEL_N access tree only; driver, timing, external ground, RF/PEX/LVS and body-domain qualification remain unestablished'
BRANCH_PREDICATES = ('primitive_inventory_preserved','terminal_statuses_preserved',
    'expected_partition_observed','finite_original_and_new_polygon_support',
    'prior_gate_body_finger_relations_preserved','expected_topology_observed')
BRANCH_SCOPE = 'Finite delay branch and local Metal1 sheet only; external return, RF, PEX/LVS and body domain remain unqualified'
RETURN_PREDICATES = ('primitive_inventory_preserved','terminal_statuses_preserved',
    'expected_partition_observed','full_original_native_polygons_preserved',
    'local_sheets_same_saved_net','independent_gap_or_connection_observed',
    'separate_native_body_net_preserved','prior_gate_body_finger_relations_preserved',
    'inherited_distributed_classifications_current','expected_topology_observed')
RETURN_SCOPE = 'Local Metal1 return sheets; no external ground, substrate-domain, current-capacity or RF qualification'
VERIFICATION = {'mode':'portable_file_consistency_only', 'raw_artifacts_included':False,
    'raw_artifacts_available':False, 'execution_authenticated':False, 'solver_executed':False}
MAX_BYTES = 12 * 1024**2
RULE_EXCLUSIONS = ['Separate density deck','Separate maximal/extra rules deck','Separate antenna deck',
                   'Foundry signoff qualification','LVS','RF/model validity']


def _require(ok, message):
    if not ok:raise ValueError(message)


def _bounded(value):
    # JSON serializability also rejects nonfinite numeric values; no file reads.
    _require(len(json.dumps(value, allow_nan=False, ensure_ascii=False).encode('utf-8')) <= MAX_BYTES,
             'Portable process evidence exceeds byte ceiling')


def geometry_snapshot(projection):
    """Exact geometry witness; optional whitebox has its own bundle validator."""
    return deepcopy({k:v for k,v in projection.items() if k!='whitebox'})


def request_projection(request):
    return {key:deepcopy(request[key]) for key in REQUEST_FIELDS}


def _source(project):
    return {'project_id':project['project_id'], 'design_id':project['design_id'],
            'design_revision_id':project['revision']['design_revision_id'],
            'architecture':project['architecture']}


def _reference(text):
    _require(isinstance(text,str) and 0<len(text)<=1024 and '\\' not in text and ':' not in text
        and not PurePosixPath(text).is_absolute() and all(p not in ('','.','..') for p in text.split('/')),
        'Opaque reference must be a bounded relative locator')


def _raw_members(rows,record):
    _require(isinstance(rows,list) and len(rows)<=64,'Bounded raw reference list required')
    expected=record['raw_artifacts'];_require(isinstance(expected,list) and len(rows)==len(expected),'Raw reference inventory differs')
    seen=set();total=0
    for row,ref in zip(rows,expected):
        closed(row,'raw_member',('path','role','media_type','size_bytes'))
        closed(ref,'raw_artifact',('path','role','media_type'),('size_bytes',))
        _reference(row['path']);_require(row['path'] not in seen,'Duplicate raw reference');seen.add(row['path'])
        _require(all(isinstance(row[k],str) and 0<len(row[k])<=256 for k in ('role','media_type')),'Raw role/type required')
        _require(type(row['size_bytes']) is int and row['size_bytes']>=0,'Raw size must be a nonnegative integer')
        _require(all(same(row[k],v) for k,v in ref.items()),'Raw member differs from included record')
        total+=row['size_bytes']
    _require(total<=extraction_evidence.MAX_RAW_BYTES,'Raw reference byte ceiling exceeded')


def _no_promotion(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key in ('physical_qualified','rf_qualified','fabrication_ready','full_signoff',
                       'body_access_verified','body_access_qualified','body_domain_qualified','external_ground_connected',
                       'hard_ground_return_verified','rf_node_merge','parent_adopted'):
                _require(item is False,'Portable observation cannot promote '+key)
            _no_promotion(item)
    elif isinstance(value,list):
        for item in value:_no_promotion(item)


DRIVER_OBSERVATION_SCHEMA='metahz.rfic-driver-output-access-observation/1'
DRIVER_SCOPE='Two finite buffer output landings; original parent partitions preserved, no selector wire or domain qualification'
COMMON_BIAS_OBSERVATION='metahz.rfic-driver-common-bias-finite-return-observation/1'
COMMON_BIAS_METAL3_OBSERVATION='metahz.rfic-driver-common-bias-existing-phase-metal3-observation/1'
COMMON_BIAS_METAL3_SCOPE='DEC05 preserved finite phase M1/Via1/M2/Via2/M3 chain and new driver stack/M3 wire; unchanged eight ports, substrate RF unextracted, no body/ground/RF qualification'
COMMON_BIAS_SCOPE='DEC05 private finite Metal1 VSS-to-GND path with common DC-bias intent; unchanged circuit ports; finite contact/substrate RF network unextracted; no body, external ground, RF or parent qualification'
COMMON_BIAS_CLAIMS={k:deepcopy(process_geometry.COMMON_BIAS_INTENT[k]) for k in (
    'intended_circuit_changed','port_mapping','circuit_lowering_status','finite_substrate_network','dc_bias_intent',
    'body_access_verified','body_domain_qualified','external_ground_connected','physical_qualified','rf_qualified','parent_adopted')}
INPUT_SUPPLY_OBSERVATION='metahz.rfic-driver-input-supply-access-observation/1'
INPUT_SUPPLY_SCOPE='Three finite driver A/A/VDD accesses and explicit replacement of only the admitted SEL wire on common-bias v5; original circuits, retained masks and terminal partitions preserved, decoder/supply/timing/substrate RF unqualified'
INPUT_SUPPLY_CLAIMS={**COMMON_BIAS_CLAIMS,'external_supply_connected':False,'controller_connected':False,'timing_qualified':False,'long_route_added':True,'existing_sel_wire_relocated':True}
INPUT_CONTROL_VERIFICATION=dict(mode='author_recomputed_finite_contacts_and_prior_partitions',offline_scope='portable_record_consistency_only',full_graph_included=False,native_regions_included=False,raw_database_included=False,execution_authenticated=False,solver_executed=False)
INPUT_SUPPLY_CONTROLS=(None,'sel_a_via1','sel_n_a_via1','vdd_via1')
ROUTED_OBSERVATIONS={
 COMMON_BIAS_METAL3_OBSERVATION:{'producer':'metahz.rfic-driver-common-bias-finite-return/1',
  'assessment':'metahz.rfic-driver-common-bias-existing-phase-metal3-assessment/1','scope':COMMON_BIAS_METAL3_SCOPE,
  'control':'control','control_value':None,'supports':'semantic_conductor_support','control_count':3},
 COMMON_BIAS_OBSERVATION:{'producer':'metahz.rfic-driver-common-bias-finite-return/1',
  'assessment':'metahz.rfic-driver-common-bias-finite-return-assessment/1','scope':COMMON_BIAS_SCOPE,
  'control':'wire_gap','control_value':False,'supports':'semantic_metal1_support','control_count':1},
 'metahz.rfic-driver-selector-route-observation/1':{
  'producer':'metahz.rfic-driver-selector-route/1','assessment':'metahz.rfic-driver-selector-route-assessment/1',
  'scope':'Finite driver SEL_N.X to four resistor pin1 SEL_N accesses; other selector, supply, return, timing, body-domain and RF qualification remain unestablished',
  'control':'wire_gap','control_value':False,'supports':'wire_support','control_count':1},
 'metahz.rfic-driver-selector-access-observation/1':{
  'producer':'metahz.rfic-driver-selector-access-route/1','assessment':'metahz.rfic-driver-selector-access-assessment/1',
  'scope':'Finite driver SEL.X to original four resistor pin1 SEL island, preserving prior SEL_N connection; supply, return, timing, body-domain and RF qualification remain unestablished',
  'control':'control','control_value':None,'supports':'access_and_wire_support','control_count':2}}
LOCAL_SCHEMAS=(*LOCAL_SCHEMAS,*ROUTED_OBSERVATIONS,INPUT_SUPPLY_OBSERVATION)
PARENT_OBSERVATIONS={DRIVER_OBSERVATION_SCHEMA:'metahz.rfic-driver-output-access/1',INPUT_SUPPLY_OBSERVATION:process_geometry.INPUT_SUPPLY_SCHEMA,
                     **{key:row['producer'] for key,row in ROUTED_OBSERVATIONS.items()}}
DRIVER_ROLES={'rhigh':('rhigh_1','rhigh_2','rhigh_sub'),
              'sg13_lv_nmos':('S','G','D','B'),'sg13_lv_pmos':('S','G','D','B')}
DRIVER_SAVED_PARAMETERS={'L':'um','W':'um','AS':'um^2','AD':'um^2','PS':'um','PD':'um','rfmode':'unknown'}
# Frozen source19/source20 context vocabulary; core never imports solver code.
DRIVER_PARENT_OBLIGATIONS=['DRIVER_X_TO_PHASE_SEL_AND_SEL_N_UNROUTED','CONTROLLER_TO_DRIVER_A_UNROUTED',
    'DRIVER_EXTERNAL_VDD_VSS_UNROUTED','PHASE_GND_AND_SUBSTRATE_DISTINCT_UNQUALIFIED',
    'SHARED_PARENT_BODY_RELATIONS_UNOBSERVED','LOADED_DRIVER_TIMING_STRESS_UNQUALIFIED',
    'PARENT_DRC_LVS_PEX_RF_UNQUALIFIED']


def _validate_metal3_hard_path(hard,supports):
    """Recorded finite-island graph consistency; no native query on reopen."""
    closed(hard,'metal3_hard_path',('complete','endpoints_same_island','wire_faces_attached','endpoints','cut_faces','conductor_faces','scope'))
    _require(hard['scope']=='Finite saved M1/M2/M3 and exact declared cuts only; no semiconductor or net-name graph edges'
        and all(hard[k] is True for k in ('complete','endpoints_same_island','wire_faces_attached')),'Complete recorded Metal3 path required')
    def node(rows,symbol=None):
        _require(isinstance(rows,list) and len(rows)==1 and isinstance(rows[0],list) and len(rows[0])==2,'One complete finite island required')
        s,i=rows[0];_require(s in ('metal1_con','metal2_con','metal3_con') and type(i) is int and 0<=i<=2147483647 and (symbol is None or s==symbol),'Exact layer/island identity required')
        return (s,i)
    endpoints=hard['endpoints'];_require(isinstance(endpoints,list) and len(endpoints)==2,'Both source endpoint faces required')
    ends=[node(r,'metal1_con') for r in endpoints];parents={}
    def root(n):
        parents.setdefault(n,n)
        while parents[n]!=n:n=parents[n]
        return n
    cuts=hard['cut_faces'];faces=hard['conductor_faces']
    _require(isinstance(cuts,list) and 4<=len(cuts)<=256 and isinstance(faces,list) and 5<=len(faces)<=10000,'Bounded complete cut/conductor inventory required')
    seen=set();kinds=Counter()
    for cut in cuts:
        closed(cut,'metal3_cut',('id','kind','lower','upper','finite_faces_complete'))
        _require(isinstance(cut['id'],str) and 0<len(cut['id'])<=4096 and cut['id'] not in seen and cut['kind'] in ('via1','via2') and cut['finite_faces_complete'] is True,'Unique fully supported cut required')
        seen.add(cut['id']);kinds[cut['kind']]+=1
        low,high=('metal1_con','metal2_con') if cut['kind']=='via1' else ('metal2_con','metal3_con')
        a,b=node(cut['lower'],low),node(cut['upper'],high);parents[root(b)]=root(a)
        if cut['id'] in ('common_bias_driver_via1','common_bias_driver_via2'):
            _require(cut['kind']==cut['id'].removeprefix('common_bias_driver_'),'New driver cut kind differs')
    _require({'common_bias_driver_via1','common_bias_driver_via2'}<=seen and kinds['via1']>=2 and kinds['via2']>=2,'Preserved phase cuts and both new driver cuts required')
    _require(root(ends[0])==root(ends[1]),'Recorded finite endpoint graph is disconnected')
    semantic={r['id']:r['symbol'] for r in supports};seen=set()
    for face in faces:
        closed(face,'metal3_conductor',('id','islands'))
        _require(isinstance(face['id'],str) and face['id'] in semantic and face['id'] not in seen,'Unique source-bound conductor face required')
        seen.add(face['id']);n=node(face['islands'],semantic[face['id']])
        _require(root(n)==root(ends[0]),'Recorded conductor is detached from endpoint graph')
    _require({'common_bias_driver_metal1','common_bias_driver_metal2'}<=seen and any(i.startswith('common_bias_metal3_wire_') for i in seen),'Complete new driver stack and wire faces required')


def validate_driver_observation(value,request):
    """Check recorded source/graph consistency only; do not replay polygon queries."""
    input_supply=value.get('schema')==INPUT_SUPPLY_OBSERVATION
    route=ROUTED_OBSERVATIONS.get(value.get('schema'))
    metal3=value.get('schema')==COMMON_BIAS_METAL3_OBSERVATION
    bias=value.get('schema') in (COMMON_BIAS_OBSERVATION,COMMON_BIAS_METAL3_OBSERVATION)
    closed(value,'driver_observation',('schema','request_binding','source_root','source_database','saved_inventory',
        'native_regions','unavailable_queries','assessment','raw_saved_replay','raw_diagnostics','normalized_diagnostics',
        'physical_qualified','rf_qualified','parent_adopted'),tuple(k for k in INPUT_SUPPLY_CLAIMS if k not in ('physical_qualified','rf_qualified','parent_adopted'))+('source_queries','control_observations') if input_supply else tuple(k for k in COMMON_BIAS_CLAIMS if k not in ('physical_qualified','rf_qualified','parent_adopted')) if bias else ())
    if bias:_require(all(k in value and same(value[k],v) for k,v in COMMON_BIAS_CLAIMS.items()),'Exact unlowered common-bias claims required')
    if input_supply:_require(all(k in value and same(value[k],v) for k,v in INPUT_SUPPLY_CLAIMS.items()),'Exact unqualified input access claims required')
    expected={k:request[k] for k in ('request_id','attempt_id','nonce','profile_id','geometry_artifact_id','component_id','top_cell','dbu_um')}
    expected['source_revision_id']=request['source_binding']['design_revision_id']
    _require(value['schema'] in PARENT_OBSERVATIONS and same(value['request_binding'],expected)
        and request['component_id']=='ch_00' and request['dbu_um']==.001,'Exact parent extraction binding required')
    context=request['context'];control='control' if input_supply else route['control'] if route else 'omit_via1'
    wanted=None
    if input_supply:_require(context.get('control') is None,'Exact input control case required')
    context_keys=['mode','parent_obligations','scope','baseline_request_binding',control,'expected_device_count']
    if route and control=='control':context_keys.append('source_route_version' if metal3 else 'operation_kind')
    if input_supply:context_keys+=['source_route_version','circuit_lowering_status','intended_circuit_changed','port_mapping']
    if bias:context_keys+=['circuit_lowering_status','intended_circuit_changed','port_mapping']
    closed(context,'driver_context',context_keys)
    _require(context['mode']=='component_local_with_parent_obligations' and context['scope']==(INPUT_SUPPLY_SCOPE if input_supply else route['scope'] if route else 'Two finite driver X Via1/M2 escapes only') and same(context[control],wanted if input_supply else route['control_value'] if route else None) and context['expected_device_count']==56,'Exact primary access extraction context required')
    if route and control=='control':_require(context.get('source_route_version')==process_geometry.COMMON_BIAS_METAL3_VERSION if metal3 else context['operation_kind']=='sel_pin1_access','Exact route operation required')
    if input_supply:_require(context['source_route_version']==process_geometry.INPUT_SUPPLY_VERSION and all(same(context[k],INPUT_SUPPLY_CLAIMS[k]) for k in ('circuit_lowering_status','intended_circuit_changed','port_mapping')),'Exact25b intent/version required')
    if bias:_require(all(same(context[k],COMMON_BIAS_CLAIMS[k]) for k in ('circuit_lowering_status','intended_circuit_changed','port_mapping')),'Unchanged native intent required')
    _require(same(context['parent_obligations'],DRIVER_PARENT_OBLIGATIONS),'Exact unresolved parent obligations required')
    baseline=context['baseline_request_binding'];closed(baseline,'driver_baseline',tuple(expected))
    _require(all(isinstance(baseline[k],str) and baseline[k] for k in expected if k!='dbu_um')
        and all(same(baseline[k],expected[k]) for k in ('profile_id','source_revision_id','component_id','top_cell','dbu_um'))
        and all(baseline[k]!=expected[k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id')),'Distinct original parent attempt required')
    _no_promotion(value);_bounded(value)
    def rows(v,limit=100000):
        _require(isinstance(v,list) and len(v)<=limit and all(isinstance(r,dict) for r in v),'Bounded driver observation rows required');return v
    def text(v):return isinstance(v,str) and 0<len(v)<=4096
    def polygon(p):
        closed(p,'native_polygon',('outer_dbu','holes_dbu'))
        _require(isinstance(p['holes_dbu'],list),'Native holes required')
        for ring in [p['outer_dbu']]+p['holes_dbu']:
            _require(isinstance(ring,list) and 3<=len(ring)<=10000 and all(isinstance(x,list) and len(x)==2 and all(type(n)is int and abs(n)<=2147483647 for n in x) for x in ring),'Integer native contours required')
    _require(text(value['source_root']) and text(value['source_database']),'Opaque source locators required')
    for key in ('raw_diagnostics','normalized_diagnostics','unavailable_queries'):rows(value[key])
    saved=value['saved_inventory'];closed(saved,'driver_saved',('database_id','top_cell','dbu_um','circuits','devices','nets','layers','terminal_observations',
        'native_domain_identity','body_path_query_plan','body_terminal_net_observations','body_net_regions','physical_qualified'))
    _require(saved['database_id']==request['attempt_id']+'.saved_readback' and saved['top_cell']==request['top_cell']
        and saved['dbu_um']==.001 and saved['native_domain_identity']=='UNAVAILABLE' and saved['physical_qualified'] is False,'Saved parent scope differs')
    devices=rows(saved['devices'],56);nets=rows(saved['nets'],1024)
    netids=[n.get('id') for n in nets];deviceids=[d.get('id') for d in devices]
    _require(len(devices)==56 and all(text(i) for i in netids+deviceids) and len(set(netids))==len(netids) and len(set(deviceids))==56,'Unique 56-device saved inventory required')
    _require(Counter(d.get('family') for d in devices)==Counter(rhigh=8,sg13_lv_nmos=44,sg13_lv_pmos=4),'Exact saved-stage parent primitive population required')
    modes=Counter()
    for d in devices:
        closed(d,'driver_device',('id','family','name','terminals','parameters','raw_locator'))
        terms=rows(d['terminals'],4);parameters=rows(d['parameters'],256)
        _require(set(t.get('role') for t in terms)==set(DRIVER_ROLES[d['family']]) and len(terms)==len(DRIVER_ROLES[d['family']]),'Exact recognized roles required')
        for t in terms:
            closed(t,'driver_terminal',('role','net_id'));_require(t['net_id'] in netids,'Saved terminal net missing')
        _require(len({p.get('name') for p in parameters})==len(parameters),'Duplicate source parameter')
        for p in parameters:
            closed(p,'driver_parameter',('name','value','unit'));_require(text(p['name']) and text(p['unit']) and type(p['value']) in (int,float) and math.isfinite(p['value']),'Finite native dimensions required')
        units=DRIVER_SAVED_PARAMETERS if d['family']!='rhigh' else {'w':'um','l':'um','ps':'um','b':'1','m':'1'}
        _require({p['name']:p['unit'] for p in parameters}==units,'Exact saved-stage parameter names/units required')
        if d['family']!='rhigh':
            mode=next(p['value'] for p in parameters if p['name']=='rfmode')
            _require(mode in (0,1),'Explicit saved-stage RF mode required')
            modes[d['family'],mode]+=1
    # Official saved-stage vocabulary only. This does not change or equate the
    # separate pre-alias raw extraction record, nor qualify rfmode's units.
    _require(modes==Counter({('sg13_lv_nmos',1):40,('sg13_lv_nmos',0):4,('sg13_lv_pmos',0):4}),'Exact saved-stage 40 RF / 4 base NMOS / 4 base PMOS split required')
    symbols={f'metal{i}_con' for i in range(1,6)}|{'topmetal1_con','topmetal2_con'}
    for r in rows(value['native_regions']):
        closed(r,'driver_region',('id','database_id','net_id','native_layer_symbol','source_binding','circuit_name','coordinate_frame','dbu_um','polygons','native_domain_id'))
        _require(r['database_id']==saved['database_id'] and r['net_id'] in netids and r['circuit_name']==saved['top_cell'] and r['coordinate_frame']=='NATIVE_NET_CIRCUIT_LOCAL' and r['dbu_um']==.001 and r['native_domain_id'] is None and r['native_layer_symbol'] in symbols,'Source-bound native region required')
        binding=r['source_binding'];closed(binding,'region_source',('symbol','source_locator','derived_expression','semantic_role','original_gds','native_layer_name'))
        _require(binding['symbol']==binding['native_layer_name']==r['native_layer_symbol'] and any(all(same(binding[k],d.get(k)) for k in ('symbol','source_locator','derived_expression','semantic_role','original_gds')) for d in request['native_layer_declarations']),'Region declaration differs from request')
        for p in rows(r['polygons']):polygon(p)
    a=value['assessment'];assessment_keys=['schema',control,'device_count','original_conductor_support','primitive_correspondence','diagnostics','expected_topology_observed','body_access_verified','external_ground_connected','physical_qualified','rf_qualified','scope']
    assessment_keys+=['accepted_declared_union','native_endpoint_relation','hard_metal_path',route['supports'],'parent_adopted'] if bias else ['accepted_declared_union','endpoint_relation',route['supports'],'parent_adopted'] if route else ['landings','all_original_native_partitions_preserved']
    if input_supply:assessment_keys+=['version','substituted_material','replacement_wire_support','source_geometry_scope']+[k for k in INPUT_SUPPLY_CLAIMS if k not in assessment_keys]
    if bias:assessment_keys+= [k for k in COMMON_BIAS_CLAIMS if k not in assessment_keys]
    if metal3:assessment_keys.append('source_route_version')
    closed(a,'driver_assessment',assessment_keys)
    if input_supply:_require(all(same(a[k],v) for k,v in INPUT_SUPPLY_CLAIMS.items()) and a['version']==process_geometry.INPUT_SUPPLY_VERSION,'Exact25b assessment intent/version required')
    if bias:_require(all(same(a[k],v) for k,v in COMMON_BIAS_CLAIMS.items()),'Exact assessment common-bias claims required')
    if metal3:_require(a['source_route_version']==process_geometry.COMMON_BIAS_METAL3_VERSION,'Exact Metal3 source version required')
    _require(a['schema']==('metahz.rfic-driver-input-supply-access-assessment/1' if input_supply else route['assessment'] if route else 'metahz.rfic-driver-output-access-assessment/1') and same(a[control],wanted if input_supply else route['control_value'] if route else None) and a['device_count']==56 and a['scope']==(INPUT_SUPPLY_SCOPE if input_supply else route['scope'] if route else DRIVER_SCOPE),'Portable primary driver scope required; controls are separate')
    _require(type(a['expected_topology_observed']) is bool and (route is not None or type(a['all_original_native_partitions_preserved']) is bool),'Typed driver findings required')
    if input_supply:_require(a['expected_topology_observed'] is True,'Only completed exact input observations are portable')
    if route:_require(a['expected_topology_observed'] is True,'Only completed positive selector observations are portable')
    mapping=a['original_conductor_support'];closed(mapping,'conductor_support',('net_map','polygon_support','diagnostics','full_polygons_and_partition_preserved'))
    _require(type(mapping['full_polygons_and_partition_preserved']) is bool,'Conductor preservation predicate must be boolean')
    netmap=mapping['net_map'];_require(isinstance(netmap,dict) and all(text(k) and v in netids for k,v in netmap.items()) and (route is not None or len(set(netmap.values()))==len(netmap)),'Unique preserved native net map required')
    union_net=None;union_sources=[]
    if route:
        accepted=rows(a['accepted_declared_union'],1)
        _require(len(accepted)==1,'Exactly one declared two-net union required')
        union=accepted[0];closed(union,'declared_union',('code','parent_net','source_nets'))
        union_net=union['parent_net'];union_sources=union['source_nets']
        _require(union['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and union_net in netids and isinstance(union_sources,list) and len(union_sources)==2 and all(text(n) for n in union_sources) and len(set(union_sources))==2 and union_sources==sorted(union_sources),'Exact finite union record required')
        reverse={}
        for old,new in netmap.items():reverse.setdefault(new,[]).append(old)
        _require({new:sorted(old) for new,old in reverse.items() if len(old)>1}=={union_net:union_sources},'Only the declared two-net union is allowed')
        _require(mapping['diagnostics']==accepted and mapping['full_polygons_and_partition_preserved'] is False and a['native_endpoint_relation' if bias else 'endpoint_relation']=='SAME_SAVED_NATIVE_NET','Scoped union must preserve the original strict mapping finding')
        if not bias:_require(union_net not in {t['net_id'] for d in devices for t in d['terminals'] if t['role'] in ('B','rhigh_sub')},'Selector union must not include a saved body net')
    def support(s,allowed_netids=None):
        allowed_netids=netids if allowed_netids is None else allowed_netids
        closed(s,'full_polygon_support',('status','net_ids','polygon_dbu','native_layer_symbol','native_domain_id','physical_qualified'))
        _require(s['status'] in ('FULL_POLYGON_SINGLE_NATIVE_NET','FULL_POLYGON_NATIVE_SUPPORT_UNAVAILABLE_OR_AMBIGUOUS') and isinstance(s['net_ids'],list) and len(set(s['net_ids']))==len(s['net_ids']) and all(n in allowed_netids for n in s['net_ids']) and s['native_layer_symbol'] in symbols and s['native_domain_id'] is None and s['physical_qualified'] is False,'Finite support scope required');polygon(s['polygon_dbu'])
        _require((s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET')==(len(s['net_ids'])==1),'Support status differs from net inventory')
    finite=rows(mapping['polygon_support']);_require(bool(finite),'Original finite support inventory required')
    for s in finite:
        closed(s,'original_support',('source_region_index','source_polygon_index','symbol','source_native_net','parent_polygon','support'))
        _require(all(type(s[k]) is int and s[k]>=0 for k in ('source_region_index','source_polygon_index')) and s['symbol'] in symbols and text(s['source_native_net']),'Original support identity required');polygon(s['parent_polygon']);support(s['support'])
        _require(same(s['parent_polygon'],s['support']['polygon_dbu']) and s['symbol']==s['support']['native_layer_symbol'],'Original support query differs')
    primitives=a['primitive_correspondence'];closed(primitives,'primitive_correspondence',('groups','diagnostics','nonbody_graph_and_parameters_preserved','body_terminals_in_graph_comparison','body_relation'))
    _require(type(primitives['nonbody_graph_and_parameters_preserved']) is bool,'Primitive preservation predicate must be boolean')
    _require(primitives['body_terminals_in_graph_comparison'] is False and primitives['body_relation']=='explicit_per_group_observation_only','Body comparison is separately scoped')
    groups=rows(primitives['groups'],56);parents=[];sources=[]
    for group in groups:
        closed(group,'primitive_group',('family','parameters','parent_nonbody_terminals','source_devices','parent_devices','multiplicity_preserved','individual_finger_identity_assigned'))
        _require(group['family'] in DRIVER_ROLES and group['individual_finger_identity_assigned'] is False and type(group['multiplicity_preserved'])is bool,'Scoped primitive group required')
        old=rows(group['source_devices'],56);new=rows(group['parent_devices'],56)
        _require(group['multiplicity_preserved']==(len(old)==len(new)),'Group multiplicity differs')
        for d in old:closed(d,'source_group_device',('component_id','device_id','body_native_net'));_require(d['component_id']==('source' if route else 'parent') and text(d['device_id']),'Original parent device required');sources.append(d['device_id'])
        for d in new:
            closed(d,'parent_group_device',('device_id','body_native_net'));_require(d['device_id'] in deviceids,'Parent group device missing');parents.append(d['device_id'])
            actual=next(x for x in devices if x['id']==d['device_id']);body='rhigh_sub' if actual['family']=='rhigh' else 'B'
            _require(actual['family']==group['family'] and same(sorted(actual['parameters'],key=lambda p:p['name']),group['parameters']) and same(sorted([t for t in actual['terminals'] if t['role']!=body],key=lambda t:t['role']),group['parent_nonbody_terminals']) and d['body_native_net']==next(t['net_id'] for t in actual['terminals'] if t['role']==body),'Group graph or dimensions differ from saved devices')
        if a['expected_topology_observed']:_require(Counter(netmap.get(d['body_native_net']) for d in old)==Counter(d['body_native_net'] for d in new),'Recorded body partition differs')
    _require(len(parents)==len(set(parents))==56 and set(parents)==set(deviceids) and len(sources)==len(set(sources))==56,'Complete independent source/parent device groups required')
    if route is None and not input_supply:
        landings=rows(a['landings'],2);_require([r.get('terminal_id') for r in landings]==['control_driver_ch_00.SEL.X','control_driver_ch_00.SEL_N.X'],'Exact two source output terminals required')
        for row in landings:
            closed(row,'driver_landing',('terminal_id','original_lower_net','current_lower_net','upper_support','relation','missing_via1','expected_relation_observed'));support(row['upper_support'])
            _require(row['missing_via1'] is False and type(row['expected_relation_observed'])is bool and row['current_lower_net']==netmap.get(row['original_lower_net']),'Positive source landing binding differs')
            upper=row['upper_support']['net_ids'];lower=row['current_lower_net'];relation='NOT_ESTABLISHED' if lower is None or len(upper)!=1 else 'SAME_SAVED_NATIVE_NET' if lower==upper[0] else 'DISTINCT_SAVED_NATIVE_NETS'
            _require(row['relation']==relation and row['expected_relation_observed']==(relation=='SAME_SAVED_NATIVE_NET'),'Landing relation contradicts recorded net support')
    if input_supply:
        queries=value['source_queries'];closed(queries,'input_source_queries',('artifact_id','version','selector_original_net','landings','replacement_wire','substituted_material'))
        _require(queries['artifact_id']==request['geometry_artifact_id'] and queries['version']==process_geometry.INPUT_SUPPLY_VERSION and text(queries['selector_original_net']) and queries['selector_original_net'] in netmap,'Exact source reroute identity required')
        _require(a['source_geometry_scope']=='Retained full original conductors plus explicit old SEL wire substitution; old wire coordinates not claimed preserved' and same(a['substituted_material'],queries['substituted_material']),'Exact explicit substitution scope required')
        _require(bool(rows(a['substituted_material'],10000)),'Nonempty exact substituted material required')
        for shape in a['substituted_material']:
            closed(shape,'substituted_shape',('outer_um','holes_um'))
            _require(isinstance(shape['holes_um'],list),'Explicit substitution holes required')
            for ring in [shape['outer_um']]+shape['holes_um']:
                _require(isinstance(ring,list) and 3<=len(ring)<=10000 and all(isinstance(x,list) and len(x)==2 and all(type(n) in (int,float) and math.isfinite(n) for n in x) for x in ring),'Finite substituted contours required')
        landings=rows(a['landings'],3);qs=rows(queries['landings'],3);keys=['sel_a','sel_n_a','vdd'];pins=[['control_driver_ch_00.SEL.A'],['control_driver_ch_00.SEL_N.A'],['control_driver_ch_00.SEL.VDD','control_driver_ch_00.SEL_N.VDD']]
        _require([r.get('key') for r in landings]==keys and [r.get('key') for r in qs]==keys,'All three finite source accesses required')
        for i,(row,q) in enumerate(zip(landings,qs,strict=True)):
            closed(row,'input_landing',('key','pin_ids','old_net','current_lower_net','lower_support','upper_support','missing_via1','relation','expected_relation_observed'))
            closed(q,'input_source_landing',('key','pin_ids','lower','upper','cut'));polygon(q['lower']);polygon(q['upper']);polygon(q['cut'])
            support(row['lower_support']);support(row['upper_support']);lower=row['current_lower_net'];upper=row['upper_support']['net_ids'];omitted=wanted==keys[i]+'_via1'
            _require(same(row['pin_ids'],pins[i]) and same(q['pin_ids'],pins[i]) and row['old_net'] in netmap and lower==netmap[row['old_net']]
                and same(row['lower_support']['polygon_dbu'],q['lower']) and same(row['upper_support']['polygon_dbu'],q['upper'])
                and row['lower_support']['native_layer_symbol']=='metal1_con' and row['upper_support']['native_layer_symbol']=='metal2_con'
                and row['lower_support']['net_ids']==[lower] and len(upper)==1 and (upper[0] not in netmap.values() if omitted else upper==[lower])
                and row['missing_via1'] is omitted and row['expected_relation_observed'] is True and row['relation']==('DISTINCT_SAVED_NATIVE_NETS' if omitted else 'SAME_SAVED_NATIVE_NET'),'Exact independent finite Via1 access relation required')
        _require(len({r['upper_support']['net_ids'][0] for r in landings})==3,'Independent access faces merged')
        replacements=rows(a['replacement_wire_support'],10000);source_wire=rows(queries['replacement_wire'],10000)
        _require(bool(replacements) and len(replacements)==len(source_wire),'Full replacement wire inventory required')
        seen_wire=set()
        for row,q in zip(replacements,source_wire,strict=True):
            closed(row,'replacement_support',('shape_id','support'));closed(q,'replacement_source',('id','polygon'));polygon(q['polygon']);support(row['support'])
            _require(text(q['id']) and q['id'] not in seen_wire and row['shape_id']==q['id'] and same(row['support']['polygon_dbu'],q['polygon']) and row['support']['native_layer_symbol']=='metal2_con' and row['support']['net_ids']==[netmap[queries['selector_original_net']]],'Complete source replacement wire support required');seen_wire.add(q['id'])
        if input_supply:
            controls=rows(value['control_observations'],3);_require(len(controls)==3,'Three independent complete control observations required')
            seen={k:{request[k]} for k in ('request_id','attempt_id','nonce','geometry_artifact_id')}
            for case,row in zip(INPUT_SUPPLY_CONTROLS[1:],controls,strict=True):
                closed(row,'input_control_observation',('request','observation'));q=row['request'];closed(q,'input_control_request',REQUEST_FIELDS);closed(q['context'],'input_control_context',context_keys)
                _require(all(same(q[k],request[k]) for k in REQUEST_FIELDS if k not in ('request_id','attempt_id','nonce','geometry_artifact_id','context')) and same({k:v for k,v in q['context'].items() if k!='control'},{k:v for k,v in context.items() if k!='control'}) and q['context']['control']==case,'Same source/profile and exact negative case required')
                for k in seen:_require(text(q[k]) and q[k] not in seen[k] and q[k]!=baseline[k],'Independent control identity required');seen[k].add(q[k])
                n=row['observation'];closed(n,'input_control_assertion',('schema','request_binding','record_reference','source_reference','database_reference','source_queries','saved_net_ids','original_net_map','assessment','raw_saved_replay','verification',*INPUT_SUPPLY_CLAIMS))
                _require(n['schema']=='metahz.rfic-driver-input-supply-control-assertion/1' and all(same(n[k],v) for k,v in INPUT_SUPPLY_CLAIMS.items()),'Exact unqualified control assertion required')
                wanted_binding={k:q[k] for k in expected if k!='source_revision_id'};wanted_binding['source_revision_id']=q['source_binding']['design_revision_id']
                _require(same(n['request_binding'],wanted_binding),'Control native attempt differs')
                for key in ('record_reference','source_reference','database_reference'):_reference(n[key])
                _require(same(n['verification'],INPUT_CONTROL_VERIFICATION),'Control scope cannot become offline graph/native replay')
                cq=n['source_queries'];closed(cq,'control_queries',tuple(queries))
                _require(cq['artifact_id']==q['geometry_artifact_id'] and same({k:v for k,v in cq.items() if k!='artifact_id'},{k:v for k,v in queries.items() if k!='artifact_id'}),'Control finite source geometry differs')
                cn=n['saved_net_ids'];cm=n['original_net_map']
                _require(isinstance(cn,list) and 1<=len(cn)<=1024 and all(text(x) for x in cn) and len(set(cn))==len(cn) and isinstance(cm,dict) and set(cm)==set(netmap) and all(text(x) and x in cn for x in cm.values()) and len(set(cm.values()))==len(cm),'Complete retained control net-map identity required')
                ca=n['assessment'];closed(ca,'control_assertion',('version','control','landings','replacement_wire_support','expected_topology_observed','all_original_native_partitions_preserved'))
                _require(ca['version']==process_geometry.INPUT_SUPPLY_VERSION and ca['control']==case and ca['expected_topology_observed'] is True and ca['all_original_native_partitions_preserved'] is True,'Current author must retain all successful case/partition assertions')
                cl=rows(ca['landings'],3);_require([r.get('key') for r in cl]==keys,'Complete control contact inventory required')
                for i,(r,sq) in enumerate(zip(cl,qs,strict=True)):
                    closed(r,'control_landing',('key','pin_ids','old_net','current_lower_net','lower_support','upper_support','missing_via1','relation','expected_relation_observed'))
                    support(r['lower_support'],cn);support(r['upper_support'],cn);lower=cm.get(r['old_net']);upper=r['upper_support']['net_ids'];omitted=case==keys[i]+'_via1'
                    _require(r['old_net']==landings[i]['old_net'] and same(r['pin_ids'],pins[i]) and r['current_lower_net']==lower and lower is not None and r['lower_support']['net_ids']==[lower] and len(upper)==1
                        and r['lower_support']['native_layer_symbol']=='metal1_con' and r['upper_support']['native_layer_symbol']=='metal2_con' and same(r['lower_support']['polygon_dbu'],sq['lower']) and same(r['upper_support']['polygon_dbu'],sq['upper'])
                        and (upper[0] not in cm.values() if omitted else upper==[lower]) and r['missing_via1'] is omitted and r['expected_relation_observed'] is True and r['relation']==('DISTINCT_SAVED_NATIVE_NETS' if omitted else 'SAME_SAVED_NATIVE_NET'),'Exact independently bound negative contact relation required')
                _require(len({r['upper_support']['net_ids'][0] for r in cl})==3,'Control access faces merged')
                cw=rows(ca['replacement_wire_support'],10000);_require(len(cw)==len(source_wire),'Complete control replacement wire support required')
                for r,sq in zip(cw,source_wire,strict=True):
                    closed(r,'control_replacement',('shape_id','support'));support(r['support'],cn)
                    _require(r['shape_id']==sq['id'] and same(r['support']['polygon_dbu'],sq['polygon']) and r['support']['native_layer_symbol']=='metal2_con' and r['support']['net_ids']==[cm[queries['selector_original_net']]],'Control replacement wire differs')
                _validate_input_replay(n['raw_saved_replay'])
    diagnostics=rows(a['diagnostics']);rows(mapping['diagnostics']);rows(primitives['diagnostics'])
    if route:
        _require(not diagnostics and not value['unavailable_queries'] and primitives['nonbody_graph_and_parameters_preserved'] is True and not primitives['diagnostics'] and all(g['multiplicity_preserved'] for g in groups),'Contradictory successful selector finding')
        if not bias:_require(not any(d['body_native_net'] in union_sources for g in groups for d in g['source_devices']),'Source body net cannot be a selector endpoint')
        else:
            # Only the explicit common-DC-bias development may include body
            # observations. All source groups above still preserve their exact
            # recorded body partition under the single declared two-net map.
            phase_body={t['net_id'] for d in devices if d['family']=='rhigh' or d['family']=='sg13_lv_nmos' and any(p['name']=='rfmode' and p['value']==1 for p in d['parameters']) for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
            base=[d for d in devices if d['family']=='sg13_lv_nmos' and any(p['name']=='rfmode' and p['value']==0 for p in d['parameters'])]
            _require(phase_body=={union_net} and len(base)==4 and all(t['net_id']==union_net for d in base for t in d['terminals'] if t['role'] in ('S','B')),'Exact recorded common DC body correspondence required')
            old_phase={d['body_native_net'] for g in groups if g['family']=='rhigh' or g['family']=='sg13_lv_nmos' and any(p['name']=='rfmode' and p['value']==1 for p in g['parameters']) for d in g['source_devices']}
            _require(len(old_phase)==1 and old_phase<=set(union_sources),'Original phase common-body domain must be one declared endpoint')
        wires=rows(a[route['supports']]);_require(bool(wires),'Finite selector support required')
        seen_shapes=set();layers=set()
        for wire in wires:
            if route['supports']=='wire_support':item=wire;symbol='metal2_con'
            elif bias and not metal3:item=wire;symbol='metal1_con'
            else:
                key='id' if metal3 else 'shape_id'
                closed(wire,'selector_access_support',(key,'symbol','support'))
                _require(text(wire[key]) and wire[key] not in seen_shapes,'Unique selector access shape required')
                seen_shapes.add(wire[key]);symbol=wire['symbol'];item=wire['support']
                _require(symbol in (('metal1_con','metal2_con','metal3_con') if metal3 else ('metal1_con','metal2_con')),'Exact access metal symbols required')
            support(item);layers.add(symbol)
            _require(item['native_layer_symbol']==symbol and item['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and item['net_ids']==[union_net],'Selector support contradicts declared endpoint union')
        if route['supports']=='access_and_wire_support':
            _require(layers=={'metal1_con','metal2_con'} and {'sel_access_metal1','sel_access_metal2'}<=seen_shapes and any(s.startswith('sel_wire_') for s in seen_shapes),'Complete finite SEL access and wire required')
        if metal3:
            _require(layers=={'metal1_con','metal2_con','metal3_con'},'Complete three-layer semantic support required')
            _validate_metal3_hard_path(a['hard_metal_path'],wires)
        elif bias:
            hard=a['hard_metal_path'];closed(hard,'hard_metal_path',('full_polygon_support','complete','endpoints_same_island','wire_faces_attached','scope'))
            _require(hard['scope']=='Geometric connected components of actual saved semantic Metal1; independent of native net labels' and all(hard[k] is True for k in ('complete','endpoints_same_island','wire_faces_attached')),'Independent complete hard-metal path required')
            faces=rows(hard['full_polygon_support'],256)
            _require(len(faces)>=3 and len(wires)>=len(faces) and [r.get('id') for r in faces[:2]]==['control_driver_ch_00.VSS','pc_ch_00.GND'] and all(text(r.get('id')) and r['id'].startswith('finite_return_wire_') for r in faces[2:]),'Exact full endpoint and wire support inventory required')
            seen=set();islands=[]
            for face in faces:
                closed(face,'hard_metal_face',('id','full_connected_island_indices'))
                indices=face['full_connected_island_indices']
                _require(text(face['id']) and face['id'] not in seen and isinstance(indices,list) and len(indices)==1 and type(indices[0]) is int and indices[0]>=0,'Unique complete hard-metal face required')
                seen.add(face['id']);islands.append(indices[0])
            _require(len(set(islands))==1,'Full faces must belong to one connected hard-metal island')
    if a['expected_topology_observed']:
        if route is None:_require(not diagnostics and not value['unavailable_queries'] and a['all_original_native_partitions_preserved'] is True and mapping['full_polygons_and_partition_preserved'] is True and not mapping['diagnostics'] and primitives['nonbody_graph_and_parameters_preserved'] is True and not primitives['diagnostics'] and all(g['multiplicity_preserved'] for g in groups) and all(r['expected_relation_observed'] for r in landings) and landings[0]['current_lower_net']!=landings[1]['current_lower_net'],'Contradictory successful parent finding')
        _require(all(s['support']['net_ids']==[netmap.get(s['source_native_net'])] and s['support']['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in finite),'Original polygon partition differs')
    _validate_input_replay(value['raw_saved_replay'])


def validate_local_observation(value, request):
    if value is None:return
    _require(isinstance(value,dict) and value.get('schema') in LOCAL_SCHEMAS,'Unsupported local observation scope')
    if value['schema'] in PARENT_OBSERVATIONS:return validate_driver_observation(value,request)
    expected={k:request[k] for k in ('request_id','attempt_id','nonce','profile_id',
        'geometry_artifact_id','component_id','top_cell','dbu_um')}
    expected['source_revision_id']=request['source_binding']['design_revision_id']
    _require(same(value.get('request_binding'),expected),'Local observation differs from exact extraction attempt')
    _require(type(value.get('device_count')) is int and value['device_count']>=0,'Local device count required')
    _require(type(value.get('expected_topology_observed')) is bool,'Explicit local topology observation required')
    _require(value.get('physical_qualified') is False,'Local physical qualification must remain false')
    if value['schema']=='metahz.phase-sel-complement-observation/1':
        closed(value,'complement_observation',('schema','request_binding','baseline_request_binding','control',
            'diagnostic_open','expected_endpoint_groups','device_count',*COMPLEMENT_PREDICATES,
            'source_rail_support','new_landing_support','new_wire_support','diagnostics',
            'physical_qualified','body_access_verified','external_ground_connected','rf_node_merge','scope'),
            ('edge_layers','new_via2_face_support','new_via2_faces_and_controls_supported'))
        _require(value['control'] is None and value['diagnostic_open'] is False,
            'Complement controls must remain separate reference-only artifacts')
        _require(same(value['expected_endpoint_groups'],[[0,1,2,3]]),'Exact four-terminal complement union required')
        baseline=value['baseline_request_binding'];closed(baseline,'baseline_request_binding',tuple(expected))
        _require(all(isinstance(baseline[k],str) and 0<len(baseline[k])<=4096 for k in expected if k!='dbu_um')
            and all(same(baseline[k],expected[k]) for k in ('profile_id','source_revision_id','component_id','top_cell','dbu_um'))
            and all(baseline[k]!=expected[k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id')),
            'Complement baseline must be a distinct extraction of the same source component and profile')
        _require(all(type(value[k]) is bool for k in COMPLEMENT_PREDICATES) and value['scope']==COMPLEMENT_SCOPE,
            'Complement predicates or scope changed')
        for key,minimum,maximum in [('source_rail_support',4,4),('new_landing_support',4,4),('new_wire_support',1,256),('diagnostics',0,256)]:
            _require(isinstance(value[key],list) and minimum<=len(value[key])<=maximum and all(isinstance(row,dict) for row in value[key]),
                'Bounded complement support inventory required')
        face_support=[]
        extension=('edge_layers','new_via2_face_support','new_via2_faces_and_controls_supported')
        if any(key in value for key in extension):
            _require(all(key in value for key in extension),'Complete complement Via2 field group required')
            layers=value['edge_layers']
            _require(isinstance(layers,list) and len(layers)==3 and all(layer in ('metal2','metal3') for layer in layers),
                     'Exact complement tree edge layers required')
            indices=sorted({i for edge,layer in zip(((0,2),(1,3),(0,1)),layers) if layer=='metal3' for i in edge})
            faces=value['new_via2_face_support']
            _require(isinstance(faces,list) and len(faces)==len(indices),'Exact installed Via2 endpoint inventory required')
            for row,index in zip(faces,indices):
                closed(row,'via2_face_support',('endpoint_index','lower_metal2','upper_metal3','cut_omitted','expected_face_relation_observed'))
                _require(type(row['endpoint_index']) is int and row['endpoint_index']==index and row['cut_omitted'] is False
                    and type(row['expected_face_relation_observed']) is bool
                    and isinstance(row['lower_metal2'],dict) and isinstance(row['upper_metal3'],dict),
                    'Invalid positive Via2 endpoint or face record')
                _require(same(row['lower_metal2'],value['new_landing_support'][index]),'Via2 lower face differs from exact landing')
                face_support.extend((row['lower_metal2'],row['upper_metal3']))
            _require(type(value['new_via2_faces_and_controls_supported']) is bool
                and value['new_via2_faces_and_controls_supported']==all(r['expected_face_relation_observed'] for r in faces),
                'Via2 aggregate contradicts recorded face predicates')
        if value['expected_topology_observed']:
            _require(value['device_count']==48 and all(value[k] is True for k in COMPLEMENT_PREDICATES) and not value['diagnostics'],
                'Successful complement assertion contradicts predicates or inventory')
            if 'edge_layers' in value:
                _require(value['new_via2_faces_and_controls_supported'] is True,'Successful complement requires Via2 face support')
            supports=value['source_rail_support']+value['new_landing_support']+value['new_wire_support']+face_support
            _require(all(s.get('status')=='FULL_POLYGON_SINGLE_NATIVE_NET' and isinstance(s.get('net_ids'),list)
                and len(s['net_ids'])==1 and isinstance(s['net_ids'][0],str) and 0<len(s['net_ids'][0])<=4096 for s in supports)
                and all(s['net_ids']==supports[0]['net_ids'] for s in supports),
                'Successful complement requires common full source, landing and wire support')
    if value['schema'] in BUS_SCOPES:
        extra,scope=BUS_SCOPES[value['schema']];predicates=BUS_COMMON_PREDICATES+extra
        stem=value['schema']=='metahz.phase-sel-stem-observation/1'
        terminal_fields=('selector_terminal_support',) if stem else ()
        closed(value,'local_bus_observation',('schema','request_binding','baseline_request_binding',
            'diagnostic_open','device_count',*predicates,*terminal_fields,'source_rail_support','new_wire_support','diagnostics',
            'rf_node_merge','physical_qualified','body_access_verified','external_ground_connected','scope'))
        _require(value['diagnostic_open'] is False,'Bus gap controls must remain separate reference-only artifacts')
        baseline=value['baseline_request_binding'];closed(baseline,'baseline_request_binding',tuple(expected))
        _require(all(isinstance(baseline[k],str) and 0<len(baseline[k])<=4096 for k in expected if k!='dbu_um')
            and all(same(baseline[k],expected[k]) for k in ('profile_id','source_revision_id','component_id','top_cell','dbu_um'))
            and all(baseline[k]!=expected[k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id')),
            'Bus baseline must be a distinct extraction of the same source component and profile')
        _require(all(type(value[k]) is bool for k in predicates),'Bus predicates must be actual booleans')
        _require(value['scope']==scope,'Bus scope cannot extend to RF, body or parent qualification')
        support_limits=[('source_rail_support',2,2),('new_wire_support',1,1 if stem else 256),('diagnostics',0,256)]
        if stem:support_limits.append(('selector_terminal_support',4,4))
        for key,minimum,maximum in support_limits:
            _require(isinstance(value[key],list) and minimum<=len(value[key])<=maximum
                and all(isinstance(row,dict) for row in value[key]),'Bounded bus support/diagnostic inventory required')
        if value['expected_topology_observed']:
            _require(value['device_count']==48 and all(value[k] is True for k in predicates)
                and not value['diagnostics'],'Successful bus assertion contradicts predicates or inventory')
            supports=value['source_rail_support']+value['new_wire_support']
            if stem:supports+=value['selector_terminal_support']
            _require(all(s.get('status')=='FULL_POLYGON_SINGLE_NATIVE_NET' and isinstance(s.get('net_ids'),list)
                and len(s['net_ids'])==1 and isinstance(s['net_ids'][0],str) and 0<len(s['net_ids'][0])<=4096 for s in supports)
                and all(s['net_ids']==supports[0]['net_ids'] for s in supports),
                'Successful bus assertion requires common full finite polygon support')
    if value['schema']=='metahz.phase-local-return-join-observation/1':
        closed(value,'local_return_join_observation',('schema','request_binding','baseline_request_binding',
            'diagnostic_open','device_count',*RETURN_PREDICATES,'sheet_and_wire_support','new_wire_support',
            'diagnostics','rf_node_merge','physical_qualified','body_access_verified','external_ground_connected','scope'))
        _require(value['diagnostic_open'] is False,'Return gap controls must remain separate reference-only artifacts')
        baseline=value['baseline_request_binding'];closed(baseline,'baseline_request_binding',tuple(expected))
        _require(all(isinstance(baseline[k],str) and 0<len(baseline[k])<=4096 for k in expected if k!='dbu_um')
            and all(same(baseline[k],expected[k]) for k in ('profile_id','source_revision_id','component_id','top_cell','dbu_um'))
            and all(baseline[k]!=expected[k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id')),
            'Return baseline must be a distinct extraction of the same source component and profile')
        _require(all(type(value[k]) is bool for k in RETURN_PREDICATES),'Return predicates must be actual booleans')
        _require(value['scope']==RETURN_SCOPE,'Return scope cannot extend to RF, body or external ground qualification')
        for key,size in [('sheet_and_wire_support',2),('new_wire_support',1)]:
            _require(isinstance(value[key],list) and len(value[key])==size and all(isinstance(row,dict) for row in value[key]),
                     'Exact positive return support inventory required')
        _require(isinstance(value['diagnostics'],list) and len(value['diagnostics'])<=256
            and all(isinstance(row,dict) for row in value['diagnostics']),'Bounded return diagnostics required')
        if value['expected_topology_observed']:
            _require(value['device_count']==48 and all(value[k] is True for k in RETURN_PREDICATES)
                and not value['diagnostics'],'Successful return assertion contradicts predicates or inventory')
            supports=[row.get('after',{}) for row in value['sheet_and_wire_support']]+value['new_wire_support']
            _require(all(s.get('status')=='FULL_POLYGON_SINGLE_NATIVE_NET' and isinstance(s.get('net_ids'),list)
                and len(s['net_ids'])==1 and isinstance(s['net_ids'][0],str) for s in supports)
                and all(s['net_ids']==supports[0]['net_ids'] for s in supports),
                'Successful local return assertion requires common full finite polygon support')
    if value['schema']=='metahz.phase-delay-branch-observation/1':
        closed(value,'delay_branch_observation',('schema','request_binding','baseline_request_binding','control',
            'device_count',*BRANCH_PREDICATES,'supports','diagnostics','rf_node_merge','physical_qualified',
            'body_access_verified','external_ground_connected','scope'))
        _require(value['control'] is None,'Negative branch controls must remain separate reference-only artifacts')
        baseline=value['baseline_request_binding'];closed(baseline,'baseline_request_binding',tuple(expected))
        _require(all(isinstance(baseline[k],str) and 0<len(baseline[k])<=4096 for k in expected if k!='dbu_um'),
                 'Explicit baseline identities required')
        _require(all(same(baseline[k],expected[k]) for k in
            ('profile_id','source_revision_id','component_id','top_cell','dbu_um')) and
            all(baseline[k]!=expected[k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id')),
            'Branch baseline must be a distinct extraction of the same source component and profile')
        _require(all(type(value[k]) is bool for k in BRANCH_PREDICATES),'Branch predicates must be actual booleans')
        _require(isinstance(value['supports'],list) and 0<len(value['supports'])<=256 and
                 all(isinstance(row,dict) for row in value['supports']),'Finite branch support inventory required')
        _require(isinstance(value['diagnostics'],list) and len(value['diagnostics'])<=256 and
                 all(isinstance(row,dict) for row in value['diagnostics']),'Bounded branch diagnostics required')
        _require(value['scope']==BRANCH_SCOPE,'Branch scope cannot extend to RF, body or parent qualification')
        if value['expected_topology_observed']:
            _require(value['device_count']==48 and all(value[k] for k in BRANCH_PREDICATES) and not value['diagnostics'],
                     'Successful branch assertion contradicts predicates, inventory or diagnostics')
        for row in value['supports']:
            for key in ('source_same_native_net','sheet_same_native_net','expected'):
                if key in row:_require(type(row[key]) is bool,'Branch support predicate must be boolean: '+key)
    for key,item in value.items():
        if key.startswith('prior_') or key in ('primitive_inventory_and_terminal_partition_preserved',
                'local_shunt_return_same_saved_net','local_return_distinct_from_observed_body',
                'declared_drain_pair_same_saved_net','original_line_partitions_preserved','diagnostic_open'):
            _require(type(item) is bool,'Local predicate must be an actual boolean: '+key)
    _no_promotion(value);_bounded(value)


def validate_rule_result(value, *, binding, artifact_id, component_id):
    closed(value,'process_rule_result',('schema','plan_id','source_binding','rule_set','tables',
        'physical_qualified','fabrication_ready','full_signoff','excluded','execution_status','rule_status','violation_count'),
        ('category_counts','category_descriptions','native_top_cell','native_source_provenance','raw_refs'))
    _require(value['schema']=='metahz.ihp-process-rule-result/1','Unsupported process rule record')
    identifier(value['plan_id'],'plan_id')
    _require(same(value['source_binding'],dict(binding,artifact_id=artifact_id,component_id=component_id)),
        'Process rule source differs from geometry')
    tables={'main_core':['main'],'topmetal2_topvia2':['topmetal2','topvia2'],
        'access_beol':['metal1','metaln','via1','vian','topvia1','topmetal1','topvia2','topmetal2']}
    _require(value['rule_set'] in tables and value['tables']==tables[value['rule_set']],'Unknown selected rule scope')
    _require(value['excluded']==RULE_EXCLUSIONS,'Exact selected-rule exclusions required')
    _no_promotion(value)
    if value['rule_status']=='NOT_EVALUATED':
        _require(value['violation_count'] is None,'Unevaluated rules cannot report zero violations')
    else:
        _require(value['execution_status']=='PROCESS_COMPLETED','Rule verdict requires retained completion status')
        counts=value.get('category_counts');desc=value.get('category_descriptions')
        _require(isinstance(counts,dict) and counts and all(isinstance(k,str) and type(v) is int and v>=0 for k,v in counts.items()),
            'Rule category counts required')
        _require(isinstance(desc,dict) and set(desc)==set(counts) and all(isinstance(v,str) for v in desc.values()),'Rule descriptions differ')
        n=value['violation_count'];_require(type(n) is int and n==sum(counts.values()),'Rule violation count differs')
        _require(value['rule_status']==('VIOLATIONS' if n else 'NO_VIOLATIONS_IN_SELECTED_SCOPE'),'Rule status differs from counts')
        refs=value.get('raw_refs');_require(isinstance(refs,dict) and set(refs)=={'report','log','execution'} and
            all(isinstance(v,str) and 0<len(v)<=4096 for v in refs.values()),'Rule raw references required')
    _bounded(value)


def validate_entries(entries, *, project, artifacts):
    """Return source-consistent included observations; no external access."""
    from .delivery import source_at_revision
    _require(isinstance(entries,dict) and len(entries)<=32,'Bounded evidence artifact map required')
    _bounded(entries)
    for artifact_id,entry in entries.items():
        # The portable bundle may retain a previously bound inspection beside
        # the current compound assembly. Its own geometry/source remain the
        # authority; it must never be rebound to the assembly by association.
        bindings=[project.get('process_geometry_binding',{})]+[
            op['binding'] for row in project['idempotency'].values() for op in row['operations']
            if op.get('op')=='bind_process_geometry']
        _require(any(b.get('artifact_id')==artifact_id for b in bindings),
            'Evidence must belong to a recorded process geometry binding')
        closed(entry,'process_geometry_evidence',('schema','geometry_artifact_id','source_binding','source_input',
            'geometry_snapshot','components','controls','verification','physical_qualified','rf_qualified','fabrication_ready'))
        _require(entry['schema']==SCHEMA and entry['geometry_artifact_id']==artifact_id,'Evidence artifact identity differs')
        projection=artifacts.get(artifact_id)
        _require(isinstance(projection,dict),'Evidence requires its included geometry artifact')
        _require(same(entry['geometry_snapshot'],geometry_snapshot(projection)),'Evidence geometry content differs')
        source=source_at_revision(project,projection['source_revision_id'])
        _require(same(entry['source_binding'],_source(source)),'Evidence historical source binding differs')
        _require(same(entry['source_input'],process_geometry.source_input(source)) and
            same(entry['source_input'],projection.get('source_input')),'Evidence physical inputs differ')
        _require(same(entry['source_input'],process_geometry.source_input(project)),
            'Portable process evidence is stale for current physical inputs')
        _require(same(entry['verification'],VERIFICATION),'Portable verification scope cannot be promoted')
        _no_promotion({k:entry[k] for k in ('physical_qualified','rf_qualified','fabrication_ready')})
        components=entry['components'];_require(isinstance(components,list) and 1<=len(components)<=32,'Bounded components required')
        available={row['component_id'] for row in projection['instances']}
        parent_producer=projection.get('compound',{}).get('source_parent',{}).get('schema')
        parent_access=parent_producer in PARENT_OBSERVATIONS.values()
        if parent_access:available.add('ch_00')
        seen=set();attempts=set();plans=set()
        for row in components:
            closed(row,'component_evidence',('component_id','extractions','process_rules'))
            cid=row['component_id'];_require(cid in available and cid not in seen,'Unknown or duplicate component');seen.add(cid)
            _require(isinstance(row['extractions'],list) and len(row['extractions'])<=32,'Bounded extraction list required')
            for item in row['extractions']:
                closed(item,'portable_extraction',('request','record','local_observation','raw_members'))
                request=item['request'];closed(request,'portable_request',REQUEST_FIELDS)
                _require(same(request['source_binding'],entry['source_binding']) and request['geometry_artifact_id']==artifact_id
                    and request['component_id']==cid,'Extraction source differs from included geometry')
                _require(request['attempt_id'] not in attempts,'Duplicate extraction attempt');attempts.add(request['attempt_id'])
                record=item['record'];_require(record.get('schema')==extraction_evidence.SCHEMA_V2,'Portable native observations require result/2')
                extraction_evidence.validate_record(record,request=request)
                _raw_members(item['raw_members'],record);validate_local_observation(item['local_observation'],request)
                if item['local_observation'] is not None:
                    local=item['local_observation'];driver=local['schema'] in PARENT_OBSERVATIONS
                    _require(not driver or parent_producer==PARENT_OBSERVATIONS[local['schema']] and cid=='ch_00','Driver evidence requires exact compound producer and owner')
                    if local['schema'] in (COMMON_BIAS_OBSERVATION,COMMON_BIAS_METAL3_OBSERVATION):
                        expected_version=process_geometry.COMMON_BIAS_METAL3_VERSION if local['schema']==COMMON_BIAS_METAL3_OBSERVATION else process_geometry.COMPOUND_PRODUCERS[parent_producer]
                        _require(projection['compound']['source_parent']['version']==expected_version,'Common-bias observation differs from exact producer version')
                    _require((local['assessment']['device_count'] if driver else local['device_count'])==len(record['devices']),'Local device count differs')
                    if local['schema']==INPUT_SUPPLY_OBSERVATION:_require(projection['compound']['source_parent']['version']==process_geometry.INPUT_SUPPLY_VERSION,'Exact input source version required')
                    if local['schema'] in ROUTED_OBSERVATIONS or local['schema']==INPUT_SUPPLY_OBSERVATION:
                        _require(record['execution']['status']=='completed' and type(record['execution']['exit_code']) is int and record['execution']['exit_code']==0
                            and record['recognition']['status']=='complete' and record['comparison']=={'status':'not_requested'}
                            and record['process_rules']=={'status':'not_requested'} and record['reduction_map']==[],
                            'Completed unreduced recognition record required for positive selector finding')
            _require(isinstance(row['process_rules'],list) and len(row['process_rules'])<=32,'Bounded process rule list required')
            for result in row['process_rules']:
                validate_rule_result(result,binding=entry['source_binding'],artifact_id=artifact_id,component_id=cid)
                _require(result['plan_id'] not in plans,'Duplicate process rule plan');plans.add(result['plan_id'])
        controls=entry['controls'];_require(isinstance(controls,list) and len(controls)<=32,'Bounded control references required')
        cids=set()
        for control in controls:
            closed(control,'control_reference',('geometry_artifact_id','component_id','relationship','reference','included'))
            aid=control['geometry_artifact_id'];identifier(aid,'control artifact')
            _require(aid!=artifact_id and aid not in cids and control['component_id'] in seen,'Control cannot substitute primary artifact');cids.add(aid)
            _require(control['relationship']=='negative_control' and control['included'] is False,'Control is reference-only')
            _reference(control['reference'])
        required_controls={(3 if item['local_observation']['schema']==INPUT_SUPPLY_OBSERVATION else ROUTED_OBSERVATIONS.get(item['local_observation']['schema'],{}).get('control_count',2))
            for row in components for item in row['extractions'] if item.get('local_observation') is not None and item['local_observation']['schema'] in PARENT_OBSERVATIONS}
        if parent_producer==process_geometry.INPUT_SUPPLY_SCHEMA:
            local=[i['local_observation'] for r in components for i in r['extractions'] if i.get('local_observation') and i['local_observation']['schema']==INPUT_SUPPLY_OBSERVATION]
            _require(len(local)==1 and [c['geometry_artifact_id'] for c in controls]==[c['request']['geometry_artifact_id'] for c in local[0]['control_observations']],'Exact inline independent control references required')
        if required_controls:_require(required_controls=={len(controls)} and all(c['component_id']=='ch_00' for c in controls),'Exact independent parent control references required')
    return deepcopy(entries)


def make_entry(source_project, projection, *, components, controls=()):
    """Build transport after author-time adapter checks, without upgrading trust."""
    return {'schema':SCHEMA,'geometry_artifact_id':projection['artifact_id'],
        'source_binding':_source(source_project),'source_input':process_geometry.source_input(source_project),
        'geometry_snapshot':geometry_snapshot(projection),'components':deepcopy(components),'controls':deepcopy(list(controls)),
        'verification':deepcopy(VERIFICATION),'physical_qualified':False,'rf_qualified':False,'fabrication_ready':False}


def _validate_input_replay(replay):
    text=lambda v:isinstance(v,str) and 0<len(v)<=4096
    closed(replay,'driver_replay',('inventory_relation','terminal_support_relation','issues','native_locator_identity_established','native_domain_identity_established','physical_qualified','alias_policy','scope'))
    _require(replay['inventory_relation'] in ('EXACT_OBSERVED_INVENTORY_MATCH','NOT_ESTABLISHED') and replay['terminal_support_relation'] in ('EXACT_NAMED_LAYER_DBU_POLYGONS','NOT_ESTABLISHED') and isinstance(replay['issues'],list) and all(text(s) for s in replay['issues']) and replay['native_locator_identity_established'] is False and replay['native_domain_identity_established'] is False and replay['physical_qualified'] is False and text(replay['scope']) and text(replay['alias_policy']),'Strict raw/saved relation remains separate')
