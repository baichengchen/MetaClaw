"""Read a saved native LayoutToNetlist database without re-extracting anything.

Call inside the parent's bounded software worker: native database parsing and
polygon queries can consume memory/time. This module never launches a process,
loads intended netlists as observations, connects nets, or simplifies devices.
Saved and in-memory database identities remain distinct even when inventories
match. In particular layer indexes are not stable across KLayout write/read.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import math
import re

from metaclaw_core import yaml_io
from .extraction_profile import FAMILIES
from .extraction_queries import terminal_support, _read

SCHEMA='metahz.rfic-native-database-replay/1'
MAX_DB_BYTES=256*1024**2
MAX_JSON_BYTES=32*1024**2
MAX_DEVICES=10000
MAX_NETS=100000
MAX_POLYGONS=100000
MAX_VERTICES=1000000
IDENTITY=('request_id','attempt_id','nonce','profile_id','source_revision_id',
          'geometry_artifact_id','component_id','top_cell','dbu_um')
BODY_PLANS={
    'npn13G2':{'role':'S','layers':['npn_sub','pwell','ptap','cont_drw','metal1_con'],
        'source':['rule_decks/bjt_extraction.lvs','rule_decks/bjt_connections.lvs','rule_decks/general_connections.lvs']},
    'rfnmos':{'role':'B','layers':['pwell','ptap','cont_drw','metal1_con'],
        'source':['rule_decks/rfmos_extraction.lvs','rule_decks/general_connections.lvs']},
    'sg13_lv_nmos':{'role':'B','layers':['pwell','ptap','cont_drw','metal1_con'],
        'source':['rule_decks/mos_extraction.lvs','rule_decks/general_connections.lvs']},
    'rhigh':{'role':'rhigh_sub','layers':['rhigh_sub','pwell','iso_pwell','nwell_drw','ptap','ntap','cont_drw','metal1_con'],
        'source':['rule_decks/res_extraction.lvs','rule_decks/res_connections.lvs','rule_decks/general_connections.lvs']},
}

BODY_OBSERVATION_LEGACY='body-net-observation/1'
BODY_OBSERVATION_PMOS='body-net-observation/2'


def _body_plans(policy):
    # Default remains exactly the historical report scope. No retained caller
    # or request is silently upgraded merely because its family table has PMOS.
    if policy not in (BODY_OBSERVATION_LEGACY,BODY_OBSERVATION_PMOS):
        raise ValueError('Explicit reviewed body observation policy required')
    plans=deepcopy(BODY_PLANS)
    if policy==BODY_OBSERVATION_PMOS:
        plans['sg13_lv_pmos']={'role':'B',
            'layers':['nwell_drw','ntap','cont_drw','metal1_con'],
            'source':['rule_decks/mos_extraction.lvs','rule_decks/general_connections.lvs']}
    return plans

CONNECTIONS={
    'rule_decks/bjt_connections.lvs':[('npn_sub','pwell')],
    'rule_decks/res_connections.lvs':[('rhigh_sub','pwell'),('rhigh_sub','iso_pwell'),('rhigh_sub','nwell_drw')],
    'rule_decks/general_connections.lvs':[('pwell','ptap'),('nwell_drw','ntap'),
        ('ntap','cont_drw'),('ptap','cont_drw'),('cont_drw','metal1_con')],
}


def source_layer_bindings(request,raw):
    """Require exact captured declaration, persisted symbol/name and raw scope."""
    return source_layer_binding_report(request,raw)['bindings']


def source_layer_binding_report(request,raw):
    """Bind canonical symbols; retain auto-named source-mask copies unadmitted.

    The native exporter also records a source-mask declaration by original GDS
    layer number when the persisted name is absent from the captured symbols.
    Such a record is provenance of an input layer, not proof that its derived
    polygons equal the named layer. It cannot supply a semantic query binding.
    Raw observations and strict raw/saved comparison remain unchanged.
    """
    declarations=request.get('native_layer_declarations',[])
    fields=('symbol','source_locator','derived_expression','semantic_role')
    result={};canonical={};unnamed=[]
    for row in raw.get('layer_registry',[]):
        if row.get('persistence')!='PERSISTED' or row.get('semantic_role')=='UNBOUND_PROVENANCE':continue
        matches=[d for d in declarations if all(d.get(k)==row.get(k) for k in fields)]
        if (len(matches)!=1
                or row.get('database_id')!=request['attempt_id']+'.native'
                or row.get('dbu_um')!=request['dbu_um']
                or row.get('coordinate_frame')!='NATIVE_NET_CIRCUIT_LOCAL'
                or (matches[0].get('original_gds') is not None and matches[0]['original_gds']!=row.get('original_gds'))):
            raise ValueError('Persisted semantic layer differs from captured source declaration')
        symbol=row['symbol']
        if row.get('native_layer_name')!=symbol:
            # Exact narrow producer case: original GDS source-mask metadata on
            # an automatically named native copy. Never infer derived semantics.
            if (row.get('semantic_role')!='source_mask' or matches[0].get('original_gds') is None
                    or not isinstance(row.get('native_layer_name'),str)
                    or re.fullmatch(r'l[0-9]+',row['native_layer_name']) is None):
                raise ValueError('Persisted semantic layer differs from captured source declaration')
            unnamed.append(row);continue
        if symbol in result:raise ValueError('Ambiguous persisted semantic layer')
        result[symbol]={k:deepcopy(row.get(k)) for k in (*fields,'original_gds','native_layer_name')}
        canonical[symbol]=row
    excluded=[];ids=set();indexes=set();names=set()
    for row in unnamed:
        selected=canonical.get(row['symbol'])
        if (selected is None or any(selected.get(k)!=row.get(k) for k in (*fields,'original_gds'))
                or not isinstance(row.get('id'),str) or not row['id']
                or type(row.get('native_layer_index')) is not int or row['native_layer_index']<0
                or row['id'] in ids or row['native_layer_index'] in indexes or row['native_layer_name'] in names
                or any(c.get('id')==row['id'] or c.get('native_layer_index')==row['native_layer_index']
                    or c.get('native_layer_name')==row['native_layer_name'] for c in canonical.values())):
            raise ValueError('Auto-named source-mask copy lacks a unique valid canonical layer')
        ids.add(row['id']);indexes.add(row['native_layer_index']);names.add(row['native_layer_name'])
        excluded.append({'status':'UNADMITTED_NATIVE_NAME','native_record':deepcopy(row),
            'canonical_symbol':row['symbol'],'canonical_native_record_id':selected.get('id'),
            'semantic_binding_created':False,'geometry_equivalence_established':False,
            'scope':'Retained source-mask provenance only; excluded from semantic net-region queries'})
    return {'policy':'canonical-named-layer-bindings/2','bindings':result,
        'unadmitted_native_layers':excluded,'raw_observation_modified':False,
        'strict_replay_modified':False,'physical_qualified':False}


def connection_rule_locators(deck_root):
    """Locate actual copied deck connect rules; no evaluation or inferred links."""
    root=Path(deck_root).resolve(strict=True);result=[]
    for relative,pairs in CONNECTIONS.items():
        path=(root/relative).resolve(strict=True)
        if not path.is_relative_to(root):raise ValueError('Connection rule escaped source root')
        lines=path.read_text(encoding='utf-8').splitlines()
        for a,b in pairs:
            statement=f'connect({a}, {b})'
            locations=[i for i,line in enumerate(lines,1) if line.strip()==statement]
            if not locations:raise ValueError('Local source connection rule changed: '+statement)
            result.append({'layers':[a,b],'statement':statement,
                'source_locators':[{'path':relative,'line':i} for i in locations]})
    return result


def _region_polygons(region,budget):
    output=[]
    for polygon in _read(region,'each'):
        budget[0]-=1
        if budget[0]<0:raise OverflowError('Aggregate body/terminal polygon bound exceeded')
        def points(iterator):
            ring=[]
            for point in iterator:
                budget[1]-=1
                if budget[1]<0:raise OverflowError('Aggregate body/terminal vertex bound exceeded')
                xy=[_read(point,'x'),_read(point,'y')]
                if any(type(v) is not int for v in xy):raise ValueError('Native integer DBU coordinates required')
                ring.append(xy)
            if len(ring)<3:raise ValueError('Incomplete native polygon ring')
            return ring
        output.append({'outer_dbu':points(_read(polygon,'each_point_hull')),
            'holes_dbu':[points(_read(polygon,'each_point_hole',i)) for i in range(_read(polygon,'holes'))]})
    return output


def body_net_observations(native,devices,net_objects,layers,bindings,*,database_id,dbu_um,
                          rule_locators=(),budget=None,body_policy=BODY_OBSERVATION_LEGACY):
    """Read actual body-net layer polygons; overlaps remain narrow observations.

    No body domain ID is assigned. Shared extracted net identity permits a
    read-only net-region query, not an inference of a legal physical access
    path. Positive overlap is neither contact enclosure nor an endpoint proof.
    """
    plans=_body_plans(body_policy)
    budget=[MAX_POLYGONS,MAX_VERTICES] if budget is None else budget
    names=Counter(row['name'] for row in layers)
    named_layers={row['name']:row for row in layers if names[row['name']]==1}
    cache={};native_regions={};regions=[];bodies=[]
    for device in devices:
        plan=plans.get(device['family'])
        if plan is None:continue
        matches=[t for t in device['terminals'] if t['role']==plan['role']]
        if len(matches)!=1:raise ValueError('Complete unique native body terminal required')
        nid=matches[0]['net_id'];circuit=device['raw_locator']['circuit_id']
        record={'device_id':device['id'],'body_terminal_role':plan['role'],'native_net_id':nid,
            'database_id':database_id,'circuit_id':circuit,
            'occurrence_path':device['raw_locator']['circuit_name'],
            'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','additional_transform':'IDENTITY',
            'dbu_um':dbu_um,'native_domain_id':None,'region_ids':[],
            'overlap_observations':[],'body_access_verified':False,'physical_open_inferred':False,
            'unresolved':['semiconductor domain identity','legal contact enclosure and coverage',
                          'hard route to intended external return endpoint','DRC and extracted-to-intended correspondence']}
        if nid is None:
            record['query_status']='NO_NET_TERMINAL_REFERENCE';bodies.append(record);continue
        if nid not in net_objects:raise ValueError('Body terminal references absent native net')
        for symbol in plan['layers']:
            key=(nid,symbol)
            if key not in cache:
                row={'id':f'saved.net_region.{len(regions)}','database_id':database_id,
                    'native_net_id':nid,'circuit_id':circuit,'occurrence_path':record['occurrence_path'],
                    'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','additional_transform':'IDENTITY',
                    'dbu_um':dbu_um,'symbol':symbol,'native_domain_id':None,
                    'polygons':[],'source_binding':deepcopy(bindings.get(symbol)),
                    'retrieval_method':'LayoutToNetlist.shapes_of_net','recursive':False,
                    'body_access_verified':False,'physical_open_inferred':False}
                if symbol not in bindings:row['query_status']='SOURCE_BINDING_UNAVAILABLE'
                elif names[symbol]!=1:row['query_status']='SEMANTIC_LAYER_NOT_PERSISTED'
                elif (bindings[symbol].get('original_gds') is not None
                        and named_layers[symbol].get('original_gds')!=bindings[symbol]['original_gds']):
                    row['query_status']='SAVED_LAYER_SOURCE_MISMATCH'
                elif not hasattr(native,'polygons_by_name') or not hasattr(native,'shapes_of_net'):
                    row['query_status']='UNSUPPORTED_API'
                else:
                    try:
                        layer=_read(native,'polygons_by_name',symbol)
                        if layer is None:row['query_status']='LAYER_NOT_PERSISTED'
                        else:
                            region=_read(native,'shapes_of_net',net_objects[nid],layer,False)
                            if region is None:raise ValueError('Native query returned no Region object')
                            row['polygons']=_region_polygons(region,budget)
                            row['query_status']='OBSERVED' if row['polygons'] else 'EMPTY_NATIVE_QUERY'
                            native_regions[key]=region
                    except OverflowError:raise
                    except Exception as error:
                        row['query_status']='QUERY_ERROR'
                        row['error']={'type':type(error).__name__,'message':str(error)}
                        row['polygons']=[]
                cache[key]=row;regions.append(row)
            record['region_ids'].append(cache[key]['id'])
        for rule in rule_locators:
            a,b=rule['layers']
            if a not in plan['layers'] or b not in plan['layers']:continue
            observed={'layers':[a,b],'source_rule':deepcopy(rule),
                'native_net_id':nid,'physical_path_verified':False}
            ra=native_regions.get((nid,a));rb=native_regions.get((nid,b))
            if ra is None or rb is None:observed['status']='QUERY_UNAVAILABLE'
            else:
                try:
                    area=_read(ra & rb,'area')
                    if type(area) is not int or area<0:raise ValueError('Nonnegative integer DBU area required')
                    observed.update(status='AREA_OVERLAP' if area>0 else 'ZERO_AREA_OVERLAP',
                        intersection_area_dbu2=area,intersection_area_m2=area*(dbu_um*1e-6)**2,
                        interpretation='Geometric overlap on one extracted net only; not contact enclosure or route completion')
                except Exception as error:
                    observed.update(status='QUERY_ERROR',error={'type':type(error).__name__,'message':str(error)})
            record['overlap_observations'].append(observed)
        statuses={cache[(nid,s)]['query_status'] for s in plan['layers']}
        record['query_status']='NET_REGIONS_QUERIED' if statuses<= {'OBSERVED','EMPTY_NATIVE_QUERY'} else 'PARTIALLY_UNAVAILABLE'
        bodies.append(record)
    result={'body_terminal_net_observations':bodies,'body_net_regions':regions}
    if body_policy!=BODY_OBSERVATION_LEGACY:result['body_observation_policy']=body_policy
    return result


def _bounded(path,limit):
    path=Path(path).resolve(strict=True)
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError('Missing, empty or oversized saved input: '+str(path))
    return path


def _ring(points):
    values=[tuple(p) for p in points]
    if len(values)>1 and values[-1]==values[0]:values.pop()
    if len(values)<3 or any(len(p)!=2 or any(type(v) is not int for v in p) for p in values):
        raise ValueError('Exact integer DBU polygon ring required')
    # Canonical start/winding only; never apply a second placement transform.
    a=min(range(len(values)),key=values.__getitem__)
    reverse=list(reversed(values));b=min(range(len(reverse)),key=reverse.__getitem__)
    return min(tuple(values[a:]+values[:a]),tuple(reverse[b:]+reverse[:b]))


def _polygon(value):
    return (_ring(value['outer_dbu']),tuple(sorted(_ring(h) for h in value['holes_dbu'])))


def source_polygon_dbu(outer_um,holes_um,*,source_dbu_um,native_dbu_um):
    """Preserve source polygons on both grids, including holes; never use a bbox."""
    from fractions import Fraction
    steps=[]
    for v in (source_dbu_um,native_dbu_um):
        if type(v) not in (float,int) or not math.isfinite(v) or v<=0:
            raise ValueError('Positive finite source and native DBU required')
        steps.append(Fraction(str(v)))
    count=0
    def convert(points):
        nonlocal count
        result=[]
        for point in points:
            count+=1
            if count>MAX_VERTICES or len(point)!=2:raise ValueError('Bounded source XY polygon required')
            output=[]
            for v in point:
                if type(v) not in (float,int) or not math.isfinite(v):raise ValueError('Finite source coordinate required')
                for step in steps:
                    scaled=Fraction(str(v))/step;rounded=round(scaled)
                    # Serialization roundoff allowance: one millionth of a DBU,
                    # not a geometry simplification or physical contact tolerance.
                    if abs(scaled-rounded)>Fraction(1,1000000):raise ValueError('Source polygon is off admitted DBU')
                output.append(rounded)
            result.append(output)
        return [list(p) for p in _ring(result)]
    return {'outer_dbu':convert(outer_um),'holes_dbu':[convert(h) for h in holes_um]}


def inventory(native,*,database_id,top_cell,dbu_um,source_bindings=None,rule_locators=(),families=None,
              body_policy=BODY_OBSERVATION_LEGACY):
    """Inventory a supplied reopened object. No file read/extraction in this API."""
    # Admission of the actual profile belongs to the file-level caller. Do not
    # let this low-level API invent a third parameter-unit interpretation.
    from .extraction_profile import families_for_policy, INDUCTOR_FAMILY_POLICY, CONTROL_FAMILY_POLICY
    family_table=FAMILIES if families is None else families
    if family_table not in (FAMILIES,families_for_policy(INDUCTOR_FAMILY_POLICY),
                            families_for_policy(CONTROL_FAMILY_POLICY)):
        raise ValueError('Reviewed admitted profile family table required')
    _body_plans(body_policy)
    if body_policy==BODY_OBSERVATION_PMOS and family_table!=families_for_policy(CONTROL_FAMILY_POLICY):
        raise ValueError('PMOS observation requires the admitted control family table')
    layout=_read(native,'internal_layout')
    if layout is None or _read(layout,'dbu')!=dbu_um:
        raise ValueError('Saved native DBU differs from frozen request')
    netlist=_read(native,'netlist')
    if netlist is None:raise ValueError('Saved database has no layout-side netlist')
    tops=list(_read(netlist,'top_circuits'))
    if len(tops)!=1 or _read(tops[0],'name')!=top_cell:
        raise ValueError('Saved layout-side top differs from frozen request')
    layers=[]
    for index in _read(native,'layer_indexes'):
        if type(index) is not int or index<0:raise ValueError('Invalid saved layer index')
        name=_read(native,'layer_name',index)
        info=_read(native,'layer_info',index)
        original=None
        if info is not None and _read(info,'layer')>=0 and _read(info,'datatype')>=0:
            original={'layer':_read(info,'layer'),'datatype':_read(info,'datatype')}
        layers.append({'index':index,'name':name,'original_gds':original,
            'semantic_role':'UNBOUND_PROVENANCE'})
    if len(layers)>4096:raise ValueError('Saved layer inventory exceeds bound')
    layer_names={r['index']:r['name'] for r in layers}
    circuits=[];devices=[];nets=[];queries=[];net_objects={}
    polygons_left=MAX_POLYGONS;vertices_left=MAX_VERTICES
    for ci,circuit in enumerate(_read(netlist,'each_circuit')):
        if ci>=256:raise ValueError('Saved circuit count exceeds bound')
        if next(iter(_read(circuit,'each_subcircuit')),None) is not None:
            raise ValueError('Hierarchical subcircuit pin mappings require a separate replay contract')
        cid=f'saved.c{ci}';name=_read(circuit,'name')
        circuits.append({'id':cid,'name':name,'cell_index':_read(circuit,'cell_index')})
        refs={}
        for net in _read(circuit,'each_net'):
            if len(nets)>=MAX_NETS:raise ValueError('Saved net count exceeds bound')
            nid=f'{cid}.n{_read(net,"cluster_id")}'
            if nid in net_objects:raise ValueError('Duplicate saved net identity')
            net_objects[nid]=net
            nets.append({'id':nid,'name':_read(net,'name'),'circuit_id':cid})
            for ref in _read(net,'each_terminal'):
                key=(_read(_read(ref,'device'),'id'),_read(ref,'terminal_id'))
                if key in refs:raise ValueError('Duplicate native terminal-net reference')
                refs[key]=ref
        for device in _read(circuit,'each_device'):
            if len(devices)>=MAX_DEVICES:raise ValueError('Saved device count exceeds bound')
            native_id=_read(device,'id');did=f'{cid}.d{native_id}'
            klass=_read(device,'device_class');family=_read(klass,'name')
            rules=family_table.get(family,{})
            params=[];terminals=[]
            for parameter in _read(klass,'parameter_definitions'):
                pname=_read(parameter,'name');value=_read(device,'parameter',_read(parameter,'id'))
                if type(value) not in (float,int) or not math.isfinite(value):raise ValueError('Nonfinite saved device parameter')
                params.append({'name':pname,'value':value,'unit':rules.get('parameter_units',{}).get(pname,'unknown')})
            for terminal in _read(klass,'terminal_definitions'):
                role=_read(terminal,'name');tid=_read(terminal,'id');net=_read(device,'net_for_terminal',tid)
                nid=None if net is None else f'{cid}.n{_read(net,"cluster_id")}'
                if nid is not None and nid not in net_objects:raise ValueError('Saved terminal references absent net')
                terminals.append({'role':role,'net_id':nid})
                support=terminal_support(native,refs.get((native_id,tid)),
                    max_polygons=max(1,polygons_left),max_vertices=max(1,vertices_left))
                for region in support['regions']:
                    index=region['native_layer_index']
                    if index not in layer_names:raise ValueError('Saved terminal support uses unknown layer')
                    region['native_layer_name']=layer_names[index]
                    polygons_left-=len(region['polygons'])
                    vertices_left-=sum(len(p['outer_dbu'])+sum(map(len,p['holes_dbu'])) for p in region['polygons'])
                if polygons_left<0 or vertices_left<0 or support['query_status']=='LIMIT_EXCEEDED':
                    raise ValueError('Aggregate saved terminal geometry limit exceeded')
                queries.append(dict(support,device_id=did,terminal_role=role,net_id=nid,
                    circuit_id=cid,occurrence_path=name,database_id=database_id,dbu_um=dbu_um,
                    native_domain_id=None))
            devices.append({'id':did,'family':family,'name':_read(device,'expanded_name'),
                'terminals':terminals,'parameters':params,
                'raw_locator':{'circuit_id':cid,'circuit_name':name,'device_id':native_id,
                    'source_name':_read(device,'name'),'transform':str(_read(device,'trans'))}})
    bodies=body_net_observations(native,devices,net_objects,layers,source_bindings or {},
        database_id=database_id,dbu_um=dbu_um,rule_locators=rule_locators,
        budget=[polygons_left,vertices_left],body_policy=body_policy)
    return {'database_id':database_id,'top_cell':top_cell,'dbu_um':dbu_um,
        'circuits':circuits,'devices':devices,'nets':nets,'layers':layers,
        'terminal_observations':queries,'native_domain_identity':'UNAVAILABLE',
        'body_path_query_plan':body_query_plan(devices,layers,body_policy=body_policy),
        **bodies,'physical_qualified':False}


def body_query_plan(devices,layers,*,body_policy=BODY_OBSERVATION_LEGACY):
    """Source-backed query prerequisites; automatic lNN names are not semantics."""
    plans=_body_plans(body_policy)
    names=Counter(r['name'] for r in layers)
    result=[]
    for device in devices:
        plan=plans.get(device['family'])
        if plan is None:continue
        missing=[name for name in plan['layers'] if names[name]!=1]
        result.append({'device_id':device['id'],'body_role':plan['role'],
            'candidate_native_net':next((r['net_id'] for r in device['terminals'] if r['role']==plan['role']),None),
            'required_source_layers':plan['layers'],'source_authority':plan['source'],
            'unavailable_layers':missing,
            'status':'SEMANTIC_LAYERS_NOT_PERSISTED' if missing else 'SOURCE_SEMANTIC_BINDING_AND_SPATIAL_PATH_STILL_REQUIRED',
            'next_api':'LayoutToNetlist.polygons_by_name then shapes_of_net on the actual terminal net, recursive=False',
            'native_domain_id':None,'body_access_verified':False,
            'restriction':'Named layers alone do not prove source binding, domain membership, contact coverage or external net access'})
    return result


def _graph(record):
    circuits={r['id']:r['name'] for r in record['circuits']}
    if len(circuits)!=len(record['circuits']) or len(set(circuits.values()))!=len(circuits):
        raise ValueError('Unique native circuits required for exact replay')
    devices={};ids={};term_to_net={};net_terms={r['id']:[] for r in record['nets']}
    if len(net_terms)!=len(record['nets']):raise ValueError('Duplicate native net identity')
    for device in record['devices']:
        key=(device['raw_locator']['circuit_name'],device['name'])
        if key in devices or device['id'] in ids:raise ValueError('Ambiguous native device identity')
        ids[device['id']]=key
        params=tuple(sorted((p['name'],p['value'],p['unit']) for p in device['parameters']))
        terminals=tuple(sorted(t['role'] for t in device['terminals']))
        if len(set(terminals))!=len(terminals):raise ValueError('Duplicate native terminal role')
        devices[key]=(device['family'],params,terminals)
        for terminal in device['terminals']:
            tkey=(*key,terminal['role']);nid=terminal['net_id'];term_to_net[tkey]=nid
            if nid is not None:
                if nid not in net_terms:raise ValueError('Unknown native net')
                net_terms[nid].append(tkey)
    partition=Counter((circuits[n['circuit_id']],n['name'],tuple(sorted(net_terms[n['id']]))) for n in record['nets'])
    disconnected=sorted(k for k,n in term_to_net.items() if n is None)
    return devices,partition,disconnected,ids


def compare(raw,saved):
    """Exact graph/parameter/role comparison without reusing native integer IDs.

    Does not normalize RF MOS aliases: official mapping creates new devices,
    so an alias difference remains an explicit unestablished relationship.
    """
    before=_graph(raw);after=_graph(saved);issues=[]
    if raw['top_cell']!=saved['top_cell'] or raw['dbu_um']!=saved['dbu_um']:issues.append('TOP_OR_DBU_MISMATCH')
    if before[0]!=after[0]:issues.append('DEVICE_PARAMETER_OR_ROLE_MISMATCH')
    if before[1]!=after[1] or before[2]!=after[2]:issues.append('NET_PARTITION_MISMATCH')
    layer_names={r['id']:r.get('native_layer_name') for r in raw.get('layer_registry',[])}
    regions={r['id']:r for r in raw.get('regions',[])}
    def supports(record,keys,raw_stage=False):
        result={}
        for query in record.get('terminal_observations',[]):
            key=(*keys[query['device_id']],query['terminal_role'])
            if key in result:raise ValueError('Duplicate terminal support query')
            geometries=[]
            if raw_stage:
                for rid in query['region_ids']:
                    region=regions[rid];name=layer_names[region['layer_id']]
                    if not name:raise ValueError('Raw support layer lacks persisted name')
                    geometries.extend((name,_polygon(p)) for p in region['polygons'])
            else:
                for region in query['regions']:
                    geometries.extend((region['native_layer_name'],_polygon(p)) for p in region['polygons'])
            result[key]=(query['query_status'],tuple(sorted(geometries)))
        return result
    expected_queries={(*key,role) for key,row in before[0].items() for role in row[2]}
    left=supports(raw,before[3],True);right=supports(saved,after[3])
    coverage=set(left)==expected_queries and set(right)==expected_queries
    if not coverage or left!=right:issues.append('TERMINAL_SUPPORT_REPLAY_NOT_ESTABLISHED')
    observed=bool(expected_queries) and coverage and all(status=='OBSERVED' for status,_ in left.values())
    if coverage and left==right and not observed:
        issues.append('TERMINAL_SUPPORT_UNAVAILABLE_OR_NO_TERMINALS')
    return {'inventory_relation':'EXACT_OBSERVED_INVENTORY_MATCH' if before[:3]==after[:3] and 'TOP_OR_DBU_MISMATCH' not in issues else 'NOT_ESTABLISHED',
        'terminal_support_relation':'EXACT_NAMED_LAYER_DBU_POLYGONS' if coverage and left==right and observed else 'NOT_ESTABLISHED',
        'issues':issues,'native_locator_identity_established':False,
        'native_domain_identity_established':False,'physical_qualified':False,
        'alias_policy':'No implicit alias normalization; official rfmos_model_mapping.lvs is a separate typed transformation requiring verified correspondence',
        'scope':'Observed layout graph/parameters and terminal-support polygons only; no extracted-to-intended LVS or body-access qualification'}


SERIALIZER_POLICY='klayout-0.30.5-l2n-integer-regions/1'


def compare_serialized(raw,saved,*,profile):
    """Opt-in supplied-record correspondence for the admitted 0.30.5 serializer.

    No database is opened. Default compare() remains unchanged. Explicit net
    names never disappear; an unnamed raw cluster may acquire only its exact
    generated $N name with identical full terminal membership. Terminal regions
    are compared as integer filled sets, retaining layer/query boundaries.
    """
    from .extraction_profile import SCHEMA as PROFILE_SCHEMA, ENGINE_VERSION
    from .extraction_regions import _polygon_region
    from metaclaw_core.rfdesign.extraction_modes import QUERY_STATUSES
    if (not isinstance(profile,dict) or profile.get('schema')!=PROFILE_SCHEMA
            or profile.get('expected_engine_version')!=ENGINE_VERSION
            or not isinstance(profile.get('profile_id'),str) or not profile['profile_id']):
        raise ValueError('Explicit admitted KLayout0.30.5 profile context required')
    for record in (raw,saved):
        if (not isinstance(record.get('devices'),list) or len(record['devices'])>MAX_DEVICES
                or not isinstance(record.get('nets'),list) or len(record['nets'])>MAX_NETS
                or not isinstance(record.get('terminal_observations'),list)
                or len(record['terminal_observations'])>32*MAX_DEVICES):raise ValueError('Bounded supplied replay inventories required')
        if type(record.get('dbu_um')) not in (int,float) or not math.isfinite(record['dbu_um']) or record['dbu_um']<=0:
            raise ValueError('Finite positive native DBU required')
    legacy=compare(raw,saved);before=_graph(raw);after=_graph(saved);issues=[];mappings=[]
    same_basis=(raw['top_cell']==saved['top_cell'] and raw['dbu_um']==saved['dbu_um']
        and before[0]==after[0] and before[2]==after[2])
    if not same_basis:issues.append('DEVICE_CIRCUIT_PARAMETER_ROLE_OR_DBU_MISMATCH')
    def net_rows(record,ids):
        circuits={row['id']:row['name'] for row in record['circuits']};members={row['id']:[] for row in record['nets']}
        for device in record['devices']:
            for terminal in device['terminals']:
                if terminal['net_id'] is not None:members[terminal['net_id']].append((*ids[device['id']],terminal['role']))
        return {row['id']:(circuits[row['circuit_id']],row['name'],tuple(sorted(members[row['id']]))) for row in record['nets']}
    raw_nets=net_rows(raw,before[3]);saved_nets=net_rows(saved,after[3]);projected=deepcopy(saved);used=set()
    if same_basis:
        for row in projected['nets']:
            key=saved_nets[row['id']];match=re.fullmatch(r'\$([1-9][0-9]*)',row['name'])
            if match is None:continue
            candidates=[(identity,value) for identity,value in raw_nets.items()
                if re.fullmatch(r'c[0-9]+\.n'+re.escape(match[1]),identity)
                and value[0]==key[0] and value[1]=='' and value[2]==key[2]]
            # A user-named $N with the same partition is not an unambiguous
            # serializer label. Preserve it and let the full comparison decide.
            explicit=[identity for identity,value in raw_nets.items() if value==key]
            if explicit or not candidates:continue
            if len(candidates)!=1 or candidates[0][0] in used:
                issues.append('AMBIGUOUS_GENERATED_NET_NAME');continue
            identity,_=candidates[0];used.add(identity)
            mappings.append(dict(circuit_name=key[0],raw_net_id=identity,saved_net_id=row['id'],raw_name='',saved_name=row['name'],
                terminal_members=[dict(device_name=t[1],terminal_role=t[2]) for t in key[2]]))
            row['name']=''
    inventory=same_basis and before[:3]==_graph(projected)[:3] and not issues
    if not inventory:issues.append('NET_NAME_OR_PARTITION_CORRESPONDENCE_NOT_ESTABLISHED')

    layers={r['id']:r for r in raw.get('layer_registry',[])}
    regions={r['id']:r for r in raw.get('regions',[])}
    if len(layers)!=len(raw.get('layer_registry',[])) or len(regions)!=len(raw.get('regions',[])):raise ValueError('Duplicate raw support identity')
    budget=[0,0]
    def queries(record,ids,raw_stage):
        found={};circuits={c['id']:c['name'] for c in record['circuits']}
        for q in record['terminal_observations']:
            key=(*ids[q['device_id']],q['terminal_role'])
            if key in found:raise ValueError('Duplicate terminal support query')
            if (q.get('coordinate_frame')!='NATIVE_NET_CIRCUIT_LOCAL' or q.get('additional_transform')!='IDENTITY'
                    or q.get('dbu_um')!=record['dbu_um'] or q.get('occurrence_path')!=key[0] or circuits.get(q.get('circuit_id'))!=key[0]
                    or q.get('query_status') not in QUERY_STATUSES):raise ValueError('Exact terminal frame, query scope and DBU required')
            grouped={}
            source=[]
            if raw_stage:
                if len(q['region_ids'])!=len(set(q['region_ids'])):raise ValueError('Duplicate raw query region')
                for rid in q['region_ids']:
                    r=regions[rid];layer=layers[r['layer_id']]
                    if (any(r.get(k)!=q.get(k) for k in ('circuit_id','occurrence_path','coordinate_frame','dbu_um'))
                            or r.get('provenance')!={'device_id':q['device_id'],'terminal_role':q['terminal_role'],'method':'LayoutToNetlist.shapes_of_terminal'}
                            or r.get('database_id')!=layer.get('database_id') or not r.get('database_id')
                            or layer.get('coordinate_frame')!=q['coordinate_frame'] or layer.get('dbu_um')!=q['dbu_um']
                            or layer.get('persistence')!='PERSISTED'):raise ValueError('Exact raw region/layer/terminal provenance required')
                    source.append((layer['native_layer_name'],r['polygons']))
            else:source=[(r['native_layer_name'],r['polygons']) for r in q['regions']]
            for name,polygons in source:
                if not isinstance(name,str) or not name or not isinstance(polygons,list):raise ValueError('Explicit named support layer required')
                for polygon in polygons:
                    _polygon(polygon)
                    budget[0]+=1;budget[1]+=len(polygon['outer_dbu'])+sum(len(h) for h in polygon['holes_dbu'])
                    if budget[0]>MAX_POLYGONS or budget[1]>MAX_VERTICES:raise ValueError('Aggregate supplied polygon replay limit exceeded')
                grouped.setdefault(name,[]).extend(polygons)
            if (q['query_status']=='OBSERVED')!=bool(grouped):raise ValueError('Query status differs from supplied support')
            found[key]=(q,grouped)
        return found
    left=queries(raw,before[3],True);right=queries(saved,after[3],False)
    expected={(*key,role) for key,value in before[0].items() for role in value[2]};support=[]
    coverage=bool(expected) and set(left)==set(right)==expected
    if not coverage:issues.append('TERMINAL_QUERY_COVERAGE_MISMATCH')
    for key in sorted(expected):
        l=left.get(key);r=right.get(key);rows=[]
        available=l is not None and r is not None and l[0]['query_status']==r[0]['query_status']=='OBSERVED'
        if available:
            for name in sorted(set(l[1])|set(r[1])):
                lp=l[1].get(name,[]);rp=r[1].get(name,[])
                equal=bool(lp) and bool(rp) and (_polygon_region(lp)^_polygon_region(rp)).is_empty()
                rows.append(dict(native_layer_name=name,raw_polygon_count=len(lp),saved_polygon_count=len(rp),symmetric_difference_empty=equal))
        support.append(dict(circuit_name=key[0],device_name=key[1],terminal_role=key[2],
            raw_device_id=None if l is None else l[0]['device_id'],saved_device_id=None if r is None else r[0]['device_id'],
            raw_query_status=None if l is None else l[0]['query_status'],saved_query_status=None if r is None else r[0]['query_status'],
            relation='EXACT_FILLED_NAMED_LAYER_DBU_REGIONS' if same_basis and available and rows and all(row['symmetric_difference_empty'] for row in rows) else 'NOT_ESTABLISHED',layers=rows))
    exact_support=same_basis and coverage and all(row['relation']=='EXACT_FILLED_NAMED_LAYER_DBU_REGIONS' for row in support)
    if not exact_support:issues.append('FILLED_TERMINAL_SUPPORT_NOT_ESTABLISHED')
    return dict(schema='metahz.rfic-native-serializer-replay/1',policy=SERIALIZER_POLICY,
        profile_id=profile['profile_id'],engine_version=ENGINE_VERSION,top_cell=raw['top_cell'],dbu_um=raw['dbu_um'],
        inventory_relation='EXACT_SERIALIZER_AWARE_INVENTORY_MATCH' if inventory else 'NOT_ESTABLISHED',
        terminal_support_relation='EXACT_FILLED_NAMED_LAYER_DBU_REGIONS' if exact_support else 'NOT_ESTABLISHED',
        net_name_mappings=mappings,terminal_support=support,strict_comparison=legacy,issues=list(dict.fromkeys(issues)),
        native_locator_identity_established=False,native_domain_identity_established=False,physical_qualified=False,rf_qualified=False,
        scope='Supplied raw/saved serializer correspondence only; no intended LVS, semantic layer alias, body access or RF qualification')


def replay(job_dir):
    """Actual read_l2n + read-only native queries; parent must bound this worker."""
    root=Path(job_dir).resolve(strict=True)
    request=yaml_io.read_yaml(_bounded(root/'request.yaml',MAX_JSON_BYTES))
    raw=json.loads(_bounded(root/'native/raw-extraction.json',MAX_JSON_BYTES).read_text(encoding='utf-8'))
    if raw.get('schema')!='metahz.rfic-native-device-extraction/2':raise ValueError('Native /2 observation required')
    if any(raw.get(key)!=request.get(key) for key in IDENTITY):raise ValueError('Raw observation differs from frozen request')
    if raw.get('observation_scope',{}).get('run_mode')!='flat':raise ValueError('Only reviewed flat root readback is admitted')
    path=_bounded(root/'native/result.l2n',MAX_DB_BYTES)
    with path.open('rb') as stream:
        if not stream.read(16).startswith((b'#%l2n-klayout\n',b'#%l2n-klayout\r\n')):
            raise ValueError('Actual layout-to-netlist database required, not LVS/circuit input')
    import pya
    native=pya.LayoutToNetlist()
    native.read_l2n(str(path))
    saved=inventory(native,database_id=request['attempt_id']+'.saved_readback',
        top_cell=request['top_cell'],dbu_um=request['dbu_um'],
        source_bindings=source_layer_bindings(request,raw),
        rule_locators=connection_rule_locators(root/'native/deck'))
    return {'schema':SCHEMA,'request_binding':{k:request[k] for k in IDENTITY},
        'source_database':str(path),'source_raw_observation':str(root/'native/raw-extraction.json'),
        'read_api':'pya.LayoutToNetlist.read_l2n','saved_database_stage':'post_official_RF_MOS_alias_mapping',
        'raw_database_stage':raw['observation_scope']['database_stage'],
        'saved_inventory':saved,'comparison':compare(raw,saved),
        'physical_qualified':False,'body_access_qualified':False,'rf_qualified':False}
