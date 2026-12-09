"""Solver-neutral consistency checks for actual or explicitly synthetic observations.

These checks do not call a geometry kernel or open a native database. Missing
query evidence stays unavailable. Native index, occurrence and DBU identities
are checked together before any optional geometric interpretation is consumed.
"""
from .records import closed, same
from .extraction_modes import QUERY_STATUSES, SEMANTIC_ROLES, evaluate_mode

FIELDS = ('mode_observation', 'layer_registry', 'terminal_observations',
          'observation_scope', 'circuits')
MAX_VERTICES = 1_000_000
MAX_POLYGONS = 100_000


def _text(value, label, *, nullable=False):
    if nullable and value is None:return
    if not isinstance(value,str) or not value or len(value)>4096:
        raise ValueError('Observation '+label+' must be bounded nonempty text')


def _rows(value,label):
    if not isinstance(value,list) or len(value)>100_000:
        raise ValueError('Observation '+label+' inventory absent or unbounded')
    found={}
    for row in value:
        if not isinstance(row,dict):raise ValueError('Observation '+label+' requires objects')
        _text(row.get('id'),label+' identity')
        if row['id'] in found:raise ValueError('Duplicate observation '+label+' identity')
        found[row['id']]=row
    return found


def _scope(row,request,dbid,circuits):
    if row.get('database_id')!=dbid:raise ValueError('Observation database identity differs')
    if row.get('coordinate_frame')!='NATIVE_NET_CIRCUIT_LOCAL':
        raise ValueError('Observation must retain its native frame without an inferred transform')
    if type(row.get('dbu_um')) not in (int,float) or row['dbu_um']!=request['dbu_um']:
        raise ValueError('Observation DBU differs from frozen layout')
    if 'circuit_id' in row and row['circuit_id'] not in circuits:
        raise ValueError('Observation references unknown native circuit')
    if 'occurrence_path' in row:_text(row['occurrence_path'],'occurrence path')


def validate_observations(record, *, request):
    """Validate /2 transport relations, without inferring a tap or physical open."""
    for field in FIELDS:
        if field not in record:raise ValueError('Missing native observation field: '+field)
    mode=record['mode_observation']
    closed(mode,'mode_observation',('requested','observed','provenance','capture'))
    if (mode['capture']!='native_deck_constants' or not isinstance(mode['provenance'],dict)
            or not same(mode['requested'],request.get('native_policy'))):
        raise ValueError('Native mode observation differs from frozen policy or lacks provenance')
    closed(mode['provenance'],'mode provenance',('entry','source_locators'))
    _text(mode['provenance']['entry'],'mode source entry')
    locators=mode['provenance']['source_locators']
    if not isinstance(locators,list) or not 1<=len(locators)<=256:
        raise ValueError('Native mode source locators required')
    for locator in locators:_text(locator,'mode source locator')
    applicable=evaluate_mode(mode['requested'],mode['observed'],claims=request.get('required_claims',()))
    if not applicable['eligible']:raise ValueError('Native mode inapplicable: '+', '.join(applicable['reasons']))
    scope=record['observation_scope']
    closed(scope,'observation_scope',('netlist_side','run_mode','occurrence_expansion','parent_obligations',
        'database_stage','saved_database_relation'))
    if (scope['database_stage']!='in_memory_pre_rfmos_alias'
            or scope['saved_database_relation']!='post_alias_identity_not_established'):
        raise ValueError('In-memory observation IDs cannot be rebound to the post-alias saved database')
    if scope['netlist_side']!='LAYOUT_EXTRACTED':
        raise ValueError('Reference-side netlist cannot supply layout observations')
    if scope['run_mode'] not in ('flat','deep') or scope['occurrence_expansion'] not in ('FLAT_ROOT','UNAVAILABLE'):
        raise ValueError('Unsupported native observation hierarchy scope')
    if scope['run_mode']!=mode['observed']['options']['run_mode']:
        raise ValueError('Observation scope differs from native mode')
    if scope['occurrence_expansion']=='FLAT_ROOT' and scope['run_mode']!='flat':
        raise ValueError('Deep observations cannot claim flat occurrence closure')
    if not same(scope['parent_obligations'],request['context']['parent_obligations']):
        raise ValueError('Native observation lost parent obligations')
    circuits=_rows(record['circuits'],'circuit')
    devices=_rows(record['devices'],'device');nets=_rows(record['nets'],'net')
    layers=_rows(record['layer_registry'],'layer');regions=_rows(record['regions'],'region')
    observations=_rows(record['terminal_observations'],'terminal query')
    dbid=request['attempt_id']+'.native'
    declarations=request.get('native_layer_declarations')
    if not isinstance(declarations,list) or len(declarations)>100_000:
        raise ValueError('Frozen semantic layer declarations required')
    if scope['occurrence_expansion']=='FLAT_ROOT' and (len(circuits)!=1 or
            next(iter(circuits.values())).get('name')!=request['top_cell']):
        raise ValueError('Flat root scope differs from observed top circuit')
    for circuit in circuits.values():
        _text(circuit.get('name'),'circuit name')
        if type(circuit.get('cell_index')) is not int or circuit['cell_index']<0:
            raise ValueError('Native circuit cell index required')
    for net in nets.values():
        if net.get('circuit_id') not in circuits:raise ValueError('Native net references unknown circuit')
    native_indices=set()
    for layer in layers.values():
        _scope(layer,request,dbid,circuits)
        for key in ('symbol','derived_expression','semantic_role'):_text(layer.get(key),'layer '+key)
        if layer['semantic_role'] not in SEMANTIC_ROLES:raise ValueError('Unadmitted semantic layer role')
        locator=layer.get('source_locator')
        if not isinstance(locator,dict):raise ValueError('Semantic layer source locator required')
        if layer['semantic_role']=='UNBOUND_PROVENANCE':
            if locator!={'path':None,'line':None} or layer['derived_expression']!='UNBOUND_NATIVE_LAYER':
                raise ValueError('Unbound layer cannot claim semantic provenance')
        else:
            matches=[row for row in declarations if all(row.get(k)==layer.get(k)
                for k in ('symbol','source_locator','derived_expression','semantic_role'))]
            if len(matches)!=1 or (matches[0].get('original_gds') is not None and
                    matches[0]['original_gds']!=layer.get('original_gds')):
                raise ValueError('Semantic layer role/provenance differs from frozen process declaration')
        if layer.get('persistence') not in ('PERSISTED','LAYER_NOT_PERSISTED','UNSUPPORTED_API'):
            raise ValueError('Unknown semantic layer persistence')
        index=layer.get('native_layer_index')
        if index is not None and (type(index) is not int or index<0):
            raise ValueError('Native layer index must be nonnegative integer or unavailable')
        if layer['persistence']=='PERSISTED' and index is None:
            raise ValueError('Persisted semantic layer requires actual native index')
        if layer['persistence']=='PERSISTED':
            if index in native_indices:raise ValueError('Duplicate persisted native layer index')
            native_indices.add(index)
            # Reproduce the producer's resolution rule. A whole valid source
            # declaration cannot be moved onto another native name/index.
            named=[d for d in declarations if layer.get('native_layer_name') and
                d.get('symbol')==layer['native_layer_name']]
            candidates=named or [d for d in declarations if layer.get('original_gds') is not None
                and d.get('original_gds')==layer['original_gds']]
            if len(candidates)==1:
                if any(layer.get(k)!=candidates[0].get(k) for k in
                        ('symbol','derived_expression','semantic_role','source_locator')):
                    raise ValueError('Source declaration does not identify this native layer')
            elif layer['semantic_role']!='UNBOUND_PROVENANCE':
                raise ValueError('Ambiguous native layer cannot acquire a semantic role')
        elif index is not None or layer.get('native_layer_name') is not None:
            raise ValueError('Unpersisted source layer cannot invent a native layer identity')
        _text(layer.get('native_layer_name'),'native layer name',nullable=True)
        if layer.get('original_gds') is not None:
            closed(layer['original_gds'],'original_gds',('layer','datatype'))
            if any(type(v) is not int or v<0 for v in layer['original_gds'].values()):
                raise ValueError('Original GDS layer/datatype must be explicit integers')
    counts={'polygons':0,'vertices':0}
    for region in regions.values():
        _scope(region,request,dbid,circuits)
        if region.get('layer_id') not in layers:raise ValueError('Region has no semantic layer record')
        layer=layers[region['layer_id']]
        if layer['persistence']!='PERSISTED':raise ValueError('Region cannot come from an unpersisted layer')
        _text(region.get('native_domain_id'),'native domain',nullable=True)
        if not isinstance(region.get('provenance'),dict):raise ValueError('Region native provenance required')
        polygons=region.get('polygons')
        if not isinstance(polygons,list) or not polygons:
            raise ValueError('Observed region requires actual polygons, not a bounding box')
        for polygon in polygons:
            closed(polygon,'native polygon',('outer_dbu','holes_dbu'))
            counts['polygons']+=1
            if counts['polygons']>MAX_POLYGONS:raise ValueError('Native polygon limit exceeded')
            if not isinstance(polygon['holes_dbu'],list):raise ValueError('Native polygon holes required')
            for ring in [polygon['outer_dbu'],*polygon['holes_dbu']]:
                if not isinstance(ring,list) or len(ring)<3:raise ValueError('Invalid native polygon ring')
                counts['vertices']+=len(ring)
                if counts['vertices']>MAX_VERTICES:raise ValueError('Native vertex limit exceeded')
                if any(not isinstance(p,list) or len(p)!=2 or any(type(v) is not int or abs(v)>2**53 for v in p) for p in ring):
                    raise ValueError('Native vertices must preserve integer DBU coordinates')
                if len({tuple(p) for p in ring})<3:raise ValueError('Degenerate native polygon ring')
    expected=set();actual=set()
    for device in devices.values():
        locator=device.get('raw_locator',{})
        if locator.get('circuit_id') not in circuits:raise ValueError('Device has no native circuit locator')
        for term in device['terminals']:expected.add((device['id'],term['role']))
        for term in device['terminals']:
            if term['net_id'] is not None and (term['net_id'] not in nets or
                    nets[term['net_id']]['circuit_id']!=locator['circuit_id']):
                raise ValueError('Device terminal net belongs to another native circuit')
    unavailable=[];referenced_regions=set()
    for query in observations.values():
        key=(query.get('device_id'),query.get('terminal_role'))
        if key not in expected or key in actual:raise ValueError('Duplicate or unknown native terminal observation')
        actual.add(key)
        # Query records inherit the database identity from their referenced device.
        _scope({**query,'database_id':dbid},request,dbid,circuits)
        device=devices[key[0]]
        if query['circuit_id']!=device['raw_locator']['circuit_id']:
            raise ValueError('Terminal observation belongs to another native circuit')
        if scope['occurrence_expansion']=='FLAT_ROOT' and query['occurrence_path']!=request['top_cell']:
            raise ValueError('Flat native terminal occurrence differs from top cell')
        terminal=next(t for t in device['terminals'] if t['role']==key[1])
        if query.get('net_id')!=terminal['net_id']:raise ValueError('Terminal observation changed native net membership')
        if query.get('physical_open_inferred') is not False or query.get('additional_transform')!='IDENTITY':
            raise ValueError('Query availability cannot infer an open or apply another transform')
        _text(query.get('retrieval_method'),'retrieval method')
        if query['retrieval_method']!='LayoutToNetlist.shapes_of_terminal':
            raise ValueError('Unadmitted native terminal query method')
        if query.get('query_status') not in QUERY_STATUSES:raise ValueError('Unknown terminal query outcome')
        ids=query.get('region_ids')
        if not isinstance(ids,list) or len(ids)!=len(set(ids)):raise ValueError('Distinct observed region references required')
        if (query['query_status']=='OBSERVED') != bool(ids):
            raise ValueError('Observed/empty query outcome contradicts region inventory')
        if query['query_status']=='OBSERVED' and terminal['net_id'] is None:
            raise ValueError('Observed geometry requires an actual native net-terminal reference')
        for region_id in ids:
            if region_id in referenced_regions:raise ValueError('Native support region belongs to multiple queries')
            referenced_regions.add(region_id)
            if region_id not in regions:raise ValueError('Terminal query references unavailable region')
            region=regions[region_id]
            if any(region[k]!=query[k] for k in ('circuit_id','occurrence_path','coordinate_frame','dbu_um')):
                raise ValueError('Terminal and support region scope differs')
            if any(region['provenance'].get(k)!=query[k] for k in ('device_id','terminal_role')):
                raise ValueError('Terminal support belongs to another native device/terminal')
            if region['provenance'].get('method')!=query['retrieval_method']:
                raise ValueError('Region provenance differs from native query method')
        if query['query_status']!='OBSERVED':unavailable.append(query['id'])
    if actual!=expected:raise ValueError('Native query inventory omitted a class-defined terminal')
    if referenced_regions!=set(regions):raise ValueError('Native observation contains orphan terminal support regions')
    return {'terminal_queries':len(observations),'unavailable_query_ids':unavailable,
            'physical_open_inferred':False,'body_access_qualified':False,
            'scope':'transport_consistency_only'}


def validate_unadmitted_interpretation(record):
    """Current importer admits no body-role policy; reject invented closure.

    Exact polygon/domain helpers have their own supplied-evidence interface.
    Promoting that interface into the runtime requires a separately admitted
    process/domain policy and a versioned consumer, not a writable verdict flag.
    """
    value=record['geometry_interpretation']
    closed(value,'geometry_interpretation',('schema','policy_revision','scope','associations',
        'body_witnesses','source_routes','physical_qualified','rf_qualified'))
    if (value['schema']!='metahz.rfic-region-interpretation/1'
            or value['policy_revision']!='rfic-region-policy-20261003-v1'
            or value['scope']!='supplied_observations_only'
            or value['physical_qualified'] is not False or value['rf_qualified'] is not False
            or value['body_witnesses']!=[] or value['source_routes']!=[]):
        raise ValueError('Unadmitted runtime interpretation cannot claim a body/route witness')
    expected=[]
    for query in sorted(record['terminal_observations'],key=lambda q:q['id']):
        reason=query['query_status'] if query['query_status']!='OBSERVED' else 'NO_ADMITTED_BODY_ASSOCIATION_POLICY'
        expected.append({'status':'UNAVAILABLE','policy_revision':value['policy_revision'],
            'scope':'supplied_observations_only','physical_qualified':False,'rf_qualified':False,
            'physical_open_inferred':False,'terminal_id':query['id'],'candidates':[],
            'witnesses':[],'reasons':[reason]})
    if not same(value['associations'],expected):
        raise ValueError('Runtime interpretation differs from its actual unavailable observation scope')
