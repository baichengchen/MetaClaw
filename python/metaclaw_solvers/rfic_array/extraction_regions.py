"""Scoped interpretation of supplied native observations, never extraction.

Integer DBU polygon Boolean operations use the retained KLayout geometry kernel.
No layout/database is read, no process or native extractor is launched, and no
annotation, label or missing query is promoted to a physical contact or open.
The caller owns process-role/edge admission; consistent records do not prove it.
"""
from collections import deque
from copy import deepcopy
import math

REVISION='rfic-region-policy-20261003-v1'
MAX_RECORDS=10000
MAX_VERTICES=200000
MAX_INTERPRETATION_WORK=2_000_000
SCOPE_FIELDS=('database_id','circuit_id','occurrence_path','coordinate_frame','dbu_um')


def _text(value):
    return isinstance(value,str) and 0<len(value)<=2048


def _index(rows,label):
    if not isinstance(rows,list) or len(rows)>MAX_RECORDS:raise ValueError('Unbounded '+label)
    result={}
    for row in rows:
        if not isinstance(row,dict) or not _text(row.get('id')) or row['id'] in result:
            raise ValueError('Invalid/duplicate '+label+' identity')
        result[row['id']]=row
    return result


def _out(status,**fields):
    return {'status':status,'policy_revision':REVISION,'scope':'supplied_observations_only',
        'physical_qualified':False,'rf_qualified':False,'physical_open_inferred':False,**fields}


def _polygon_region(polygons):
    """Bounded integer-grid polygons, including explicit holes; no bounds proxy."""
    import pya
    if not isinstance(polygons,list) or not 1<=len(polygons)<=MAX_RECORDS:
        raise ValueError('Nonempty bounded polygon inventory required')
    count=0;region=pya.Region()
    def ring(points):
        nonlocal count
        if not isinstance(points,list) or len(points)<3:raise ValueError('Polygon ring required')
        count+=len(points)
        if count>MAX_VERTICES:raise ValueError('Polygon vertex ceiling exceeded')
        if any(not isinstance(p,(list,tuple)) or len(p)!=2 or
               any(type(x) is not int or abs(x)>1_000_000_000 for x in p) for p in points):
            raise ValueError('Bounded integer DBU coordinates required')
        if len({tuple(p) for p in points})<3:raise ValueError('Degenerate polygon ring')
        return pya.Polygon([pya.Point(*p) for p in points])
    for row in polygons:
        if not isinstance(row,dict) or set(row)!= {'outer_dbu','holes_dbu'}:raise ValueError('Unknown polygon shape')
        polygon=ring(row['outer_dbu']);outer=pya.Region(polygon)
        if polygon.area()<=0:raise ValueError('Zero-area polygon')
        holes=row['holes_dbu']
        if not isinstance(holes,list) or len(holes)>MAX_RECORDS:raise ValueError('Unbounded holes')
        removed=pya.Region()
        for points in holes:
            hole=ring(points);hole_region=pya.Region(hole)
            if hole.area()<=0 or not (hole_region-outer).is_empty():raise ValueError('Hole outside polygon')
            if not (removed&hole_region).is_empty():raise ValueError('Overlapping polygon holes')
            removed+=hole_region
            polygon.insert_hole([pya.Point(*p) for p in points])
        if polygon.area()<=0:raise ValueError('Empty polygon after holes')
        region.insert(polygon)
    return region.merged()


def _scope(row):
    if any(not _text(row.get(key)) for key in ('database_id','circuit_id','coordinate_frame')):
        raise ValueError('Native database/circuit/frame identity required')
    path=row.get('occurrence_path')
    if not isinstance(path,list) or not 1<=len(path)<=128 or any(not _text(p) for p in path):
        raise ValueError('Complete native occurrence scope required')
    dbu=row.get('dbu_um')
    if type(dbu) not in (int,float) or not math.isfinite(dbu) or dbu<=0:raise ValueError('Positive native DBU required')
    return tuple(tuple(row[k]) if k=='occurrence_path' else row[k] for k in SCOPE_FIELDS)


def _polygon_budget(regions):
    count=0
    for region in regions:
        polygons=region.get('polygons')
        if not isinstance(polygons,list) or len(polygons)>MAX_RECORDS:raise ValueError('Bounded region polygons required')
        for polygon in polygons:
            if not isinstance(polygon,dict) or not isinstance(polygon.get('holes_dbu'),list):raise ValueError('Polygon rings required')
            for ring in [polygon.get('outer_dbu'),*polygon['holes_dbu']]:
                if not isinstance(ring,list):raise ValueError('Polygon ring required')
                count+=len(ring)
                if count>MAX_VERTICES:raise ValueError('Aggregate polygon vertex ceiling exceeded')
    return count


def _layer_for(region,layers):
    layer=layers.get(region.get('layer_id'))
    if layer is None:return None,'SEMANTIC_LAYER_UNAVAILABLE'
    if (layer.get('database_id')!=region.get('database_id') or layer.get('coordinate_frame')!=region.get('coordinate_frame')
            or layer.get('dbu_um')!=region.get('dbu_um')):return None,'LAYER_SCOPE_MISMATCH'
    if layer.get('persistence')!='PERSISTED':return None,'LAYER_NOT_PERSISTED'
    role=layer.get('semantic_role');locator=layer.get('source_locator')
    if (not _text(role) or role.upper().startswith(('UNKNOWN','UNBOUND','UNAVAILABLE'))
            or not isinstance(locator,dict) or not _text(locator.get('path'))
            or type(locator.get('line')) is not int or locator['line']<1):return None,'SEMANTIC_ROLE_UNAVAILABLE'
    if type(layer.get('native_layer_index')) is not int or layer['native_layer_index']<0:
        return None,'NATIVE_LAYER_UNAVAILABLE'
    return layer,None


def associate_terminal(terminal, *, database_id, regions, layer_registry,
                       domain_region_ids, expected_role, expected_domain=None):
    """Cover terminal-support polygons by one scoped, recognized domain union.

    ``expected_role`` is an explicit process-policy role, not inferred from pin
    names. Domains require actual native domain identity. Different identities
    are never joined, even when their labels or polygons agree.
    """
    by_region=_index(regions,'region');layers=_index(layer_registry,'layer')
    _polygon_budget(regions)
    if not isinstance(terminal,dict) or not _text(terminal.get('id')):raise ValueError('Terminal identity required')
    base={'terminal_id':terminal['id'],'candidates':[],'witnesses':[],'reasons':[]}
    if not _text(expected_role) or not _text(database_id):raise ValueError('Explicit semantic role/database required')
    if expected_domain is not None and not _text(expected_domain):raise ValueError('Explicit native domain identity required')
    if terminal.get('query_status')!='OBSERVED':
        return _out('UNAVAILABLE',**{**base,'reasons':[terminal.get('query_status') or 'QUERY_STATUS_UNAVAILABLE']})
    if terminal.get('additional_transform')!='IDENTITY':
        return _out('UNAVAILABLE',**{**base,'reasons':['FRAME_TRANSFORM_NOT_ADMITTED']})
    if not terminal.get('occurrence_path'):
        return _out('PARENT_CONTEXT_REQUIRED',**{**base,'reasons':['OCCURRENCE_SCOPE_UNAVAILABLE']})
    scoped={**terminal,'database_id':database_id};scope=_scope(scoped)
    refs=terminal.get('region_ids')
    if not isinstance(refs,list) or len(refs)>MAX_RECORDS or any(not _text(r) for r in refs) or len(set(refs))!=len(refs):raise ValueError('Invalid terminal region references')
    if not refs:return _out('UNAVAILABLE',**{**base,'reasons':['EMPTY_NATIVE_QUERY']})
    query_polygons=[];query_layers=[]
    for ref in refs:
        region=by_region.get(ref)
        if region is None:return _out('UNAVAILABLE',**{**base,'reasons':['REGION_UNAVAILABLE']})
        if _scope(region)!=scope:return _out('UNAVAILABLE',**{**base,'reasons':['REGION_SCOPE_MISMATCH']})
        layer,reason=_layer_for(region,layers)
        if reason:return _out('UNAVAILABLE',**{**base,'reasons':[reason]})
        query_layers.append(layer['id']);query_polygons.extend(region['polygons'])
    if not query_polygons:return _out('UNAVAILABLE',**{**base,'reasons':['EMPTY_NATIVE_QUERY']})
    query=_polygon_region(query_polygons)
    if not isinstance(domain_region_ids,list) or len(domain_region_ids)>MAX_RECORDS or any(not _text(r) for r in domain_region_ids) or len(set(domain_region_ids))!=len(domain_region_ids):
        raise ValueError('Invalid domain region references')
    groups={};reasons=set();eligible=[]
    for ref in sorted(domain_region_ids):
        region=by_region.get(ref)
        if region is None:reasons.add('REGION_UNAVAILABLE');continue
        if not region.get('occurrence_path'):reasons.add('OCCURRENCE_SCOPE_UNAVAILABLE');continue
        if _scope(region)!=scope:continue  # Other occurrences/databases are not candidates.
        layer,reason=_layer_for(region,layers)
        if reason:reasons.add(reason);continue
        if layer['semantic_role']!=expected_role:continue
        domain=region.get('native_domain_id')
        if not _text(domain):reasons.add('NATIVE_DOMAIN_ID_UNAVAILABLE');continue
        provenance=region.get('provenance')
        if not isinstance(provenance,dict) or not _text(provenance.get('method')):
            reasons.add('NATIVE_DOMAIN_PROVENANCE_UNAVAILABLE');continue
        if expected_domain is not None and domain!=expected_domain:continue
        eligible.append(ref);groups.setdefault(domain,[]).append(region)
    if not groups:
        return _out('UNAVAILABLE',**{**base,'reasons':sorted(reasons or {'RECOGNIZED_DOMAIN_UNAVAILABLE'})})
    witnesses=[]
    for domain,rows in sorted(groups.items()):
        union=_polygon_region([poly for row in rows for poly in row['polygons']])
        if (query-union).is_empty():
            witnesses.append({'native_domain_id':domain,'terminal_region_ids':sorted(refs),
                'domain_region_ids':sorted(row['id'] for row in rows),'layer_ids':sorted(set(query_layers+[r['layer_id'] for r in rows])),
                'relation':'INTEGER_DBU_POLYGON_UNION_COVERS','scope':{k:deepcopy(scoped[k]) for k in SCOPE_FIELDS},
                'source_rules':[deepcopy(layers[row['layer_id']]['source_locator']) for row in rows]})
    candidates=[w['native_domain_id'] for w in witnesses]
    status='MAPPED' if len(candidates)==1 else 'AMBIGUOUS' if candidates else 'UNMAPPED'
    if not candidates and len(groups)>1:
        combined=_polygon_region([poly for rows in groups.values() for row in rows for poly in row['polygons']])
        if (query-combined).is_empty():
            status='AMBIGUOUS';candidates=sorted(groups)
            reasons.add('COVERAGE_REQUIRES_DISTINCT_DOMAINS')
    # Even a geometrically unique match cannot close an incomplete candidate set.
    if reasons and len(candidates)==1:status='UNAVAILABLE'
    return _out(status,terminal_id=terminal['id'],candidates=candidates,witnesses=witnesses,
        reasons=sorted(reasons),candidate_region_ids=eligible)


BODY_TRANSITIONS={('BODY_ANNOTATION','ANNOTATION_IN_BODY_REGION','BODY_REGION'),
    ('BODY_REGION','SAME_RECOGNIZED_REGION','BODY_REGION'),('BODY_REGION','REGION_TO_TAP','TAP'),
    ('TAP','TAP_TO_CONTACT','CONTACT'),('CONTACT','CONTACT_TO_METAL','HARD_METAL'),
    ('HARD_METAL','HARD_METAL_CONTINUITY','HARD_METAL'),('HARD_METAL','LEGAL_VIA','HARD_METAL'),
    ('HARD_METAL','VERIFIED_PARENT_INTERFACE','HARD_METAL'),('HARD_METAL','BIAS_ENDPOINT','BIAS_ENDPOINT')}
HARD_TRANSITIONS={t for t in BODY_TRANSITIONS if t[0]=='HARD_METAL'}


def _witness(nodes,edges,*,start,endpoint,domain_id,parent_obligations,hard_only):
    by_id=_index(nodes,'node');by_edge=_index(edges,'edge')
    if start not in by_id or endpoint not in by_id:raise ValueError('Witness endpoints absent')
    if not _text(domain_id):raise ValueError('Explicit expected bias domain required')
    if by_id[start].get('kind')!=('HARD_METAL' if hard_only else 'BODY_ANNOTATION') or by_id[endpoint].get('kind')!='BIAS_ENDPOINT':
        raise ValueError('Wrong witness endpoint kind')
    if not isinstance(parent_obligations,list) or len(parent_obligations)>128:raise ValueError('Bounded parent obligations required')
    obligations=_index(parent_obligations,'parent obligation');unresolved=[]
    for oid,obligation in obligations.items():
        if obligation.get('status')!='VERIFIED' or not _text(obligation.get('evidence_ref')) or not _text(obligation.get('source_rule')):
            unresolved.append(oid)
    if unresolved:return _out('PARENT_CONTEXT_REQUIRED',edge_ids=[],reasons=['UNCLOSED_PARENT_OBLIGATION'],parent_obligations=sorted(unresolved))
    scopes={nid:_scope(n) for nid,n in by_id.items()}
    adjacency={nid:[] for nid in by_id}
    for edge in edges:
        if edge.get('source') not in by_id or edge.get('target') not in by_id:raise ValueError('Dangling body graph edge')
        adjacency[edge['source']].append(edge)
        if hard_only and edge.get('relation') in ('HARD_METAL_CONTINUITY','LEGAL_VIA'):
            adjacency[edge['target']].append({**edge,'source':edge['target'],'target':edge['source']})
    allowed=HARD_TRANSITIONS if hard_only else BODY_TRANSITIONS
    queue=deque([(start,())]);visited=set();rejected=set()
    while queue:
        nid,path=queue.popleft();node=by_id[nid]
        key=(nid,node.get('kind'),domain_id,tuple(sorted(obligations)))
        if key in visited:continue
        visited.add(key)
        if node.get('domain_id')!=domain_id:rejected.add((nid,'WRONG_BIAS_DOMAIN'));continue
        if not _text(node.get('native_locator')):rejected.add((nid,'NATIVE_NODE_LOCATOR_UNAVAILABLE'));continue
        if nid==endpoint:
            return _out('WITNESS_ON_SUPPLIED_GRAPH',edge_ids=list(path),reasons=[],
                witness_kind='source_hard_route' if hard_only else 'body_access',parent_obligations=sorted(obligations),
                evidence_edges=[deepcopy(by_edge[eid]) for eid in path],
                evidence_nodes=[deepcopy(by_id[node_id]) for node_id in sorted({start,endpoint,*[
                    by_edge[eid][key] for eid in path for key in ('source','target')]})])
        for edge in sorted(adjacency[nid],key=lambda e:e['id']):
            target=by_id[edge['target']];eid=edge['id'];relation=edge.get('relation')
            if edge.get('admitted') is not True or not _text(edge.get('evidence_ref')) or not _text(edge.get('source_rule')):
                rejected.add((eid,'UNADMITTED_OR_UNSUPPORTED_EDGE'));continue
            if edge.get('evidence_class') not in ('retained_native_observation','SYNTHETIC_ADAPTER_TEST'):
                rejected.add((eid,'UNSUPPORTED_EDGE_EVIDENCE_CLASS'));continue
            if (node.get('kind'),relation,target.get('kind')) not in allowed:
                rejected.add((eid,'FORBIDDEN_TRANSITION'));continue
            if relation in ('ANNOTATION_IN_BODY_REGION','SAME_RECOGNIZED_REGION','REGION_TO_TAP') and (
                    not _text(node.get('native_domain_id')) or node.get('native_domain_id')!=target.get('native_domain_id')):
                rejected.add((eid,'RECOGNIZED_DOMAIN_ID_MISMATCH'));continue
            if target.get('domain_id')!=domain_id:rejected.add((eid,'WRONG_BIAS_DOMAIN'));continue
            if scopes[nid]!=scopes[target['id']]:
                # A parent boundary must be explicitly evidenced; different DBU,
                # native database or frame still cannot be bridged by a label.
                if (relation!='VERIFIED_PARENT_INTERFACE' or edge.get('parent_obligation_id') not in obligations
                    or any(node[k]!=target[k] for k in ('database_id','coordinate_frame','dbu_um'))):
                    rejected.add((eid,'DOMAIN_OR_SCOPE_MISMATCH'));continue
            queue.append((target['id'],path+(eid,)))
    return _out('NO_WITNESS_ON_SUPPLIED_GRAPH',edge_ids=[],
        reasons=[{'id':identity,'code':code} for identity,code in sorted(rejected)],
        witness_kind='source_hard_route' if hard_only else 'body_access')


def body_witness(nodes,edges,*,start,endpoint,domain_id,parent_obligations=()):
    return {**_witness(nodes,edges,start=start,endpoint=endpoint,domain_id=domain_id,
                    parent_obligations=list(parent_obligations),hard_only=False),
            'start':start,'endpoint':endpoint,'expected_bias_domain':domain_id}


def source_hard_route(nodes,edges,*,start,endpoint,domain_id,parent_obligations=()):
    """Separate conductor obligation; a shared well is never a hard route."""
    return {**_witness(nodes,edges,start=start,endpoint=endpoint,domain_id=domain_id,
                    parent_obligations=list(parent_obligations),hard_only=True),
            'start':start,'endpoint':endpoint,'expected_bias_domain':domain_id}


def interpret_observations(raw,*,role_policy=None,body_graph=None):
    """Importer bridge: actual /2 records stay unavailable without policy/domain.

    role_policy maps an admitted annotation semantic role to a recognized-domain
    semantic role. No process aliases are guessed from terminal names. body_graph
    contains explicit nodes/edges/body_requests/source_requests only when the
    caller has supplied evidence for those relations; native edges are not made up.
    """
    if raw.get('schema')!='metahz.rfic-native-device-extraction/2':raise ValueError('Native observation /2 required')
    layers=_index(raw.get('layer_registry',[]),'layer');regions=_index(raw.get('regions',[]),'region')
    terminals=_index(raw.get('terminal_observations',[]),'terminal observation')
    vertices=_polygon_budget(regions.values())
    role_policy={} if role_policy is None else role_policy
    if not isinstance(role_policy,dict) or any(not _text(k) or not _text(v) for k,v in role_policy.items()):
        raise ValueError('Explicit semantic role policy required')
    if role_policy and len(terminals)*(vertices+len(regions)+len(layers))>MAX_INTERPRETATION_WORK:
        raise ValueError('Region interpretation work ceiling exceeded; partition by complete occurrence scope')
    associations=[]
    for terminal in sorted(terminals.values(),key=lambda t:t['id']):
        refs=terminal.get('region_ids',[]);roles=set();databases=set()
        for ref in refs:
            region=regions.get(ref,{});layer=layers.get(region.get('layer_id'),{})
            roles.add(layer.get('semantic_role'));databases.add(region.get('database_id'))
        targets={role_policy[role] for role in roles if role in role_policy}
        if terminal.get('query_status')!='OBSERVED':
            entry=_out('UNAVAILABLE',terminal_id=terminal['id'],candidates=[],witnesses=[],reasons=[terminal.get('query_status') or 'QUERY_STATUS_UNAVAILABLE'])
        elif len(targets)!=1 or any(role not in role_policy for role in roles):
            entry=_out('UNAVAILABLE',terminal_id=terminal['id'],candidates=[],witnesses=[],reasons=['NO_ADMITTED_BODY_ASSOCIATION_POLICY'])
        elif len(databases)!=1 or None in databases:
            entry=_out('UNAVAILABLE',terminal_id=terminal['id'],candidates=[],witnesses=[],reasons=['NATIVE_DATABASE_SCOPE_UNAVAILABLE'])
        else:
            target=next(iter(targets))
            entry=associate_terminal(terminal,database_id=next(iter(databases)),regions=list(regions.values()),
                layer_registry=list(layers.values()),domain_region_ids=[r['id'] for r in regions.values()
                    if layers.get(r.get('layer_id'),{}).get('semantic_role')==target],expected_role=target)
        associations.append(entry)
    result={'schema':'metahz.rfic-region-interpretation/1','policy_revision':REVISION,
        'scope':'supplied_observations_only','associations':associations,'body_witnesses':[],'source_routes':[],
        'physical_qualified':False,'rf_qualified':False}
    if body_graph is not None:
        for key,function in (('body_requests',body_witness),('source_requests',source_hard_route)):
            requests=body_graph.get(key,[])
            if not isinstance(requests,list) or len(requests)>MAX_RECORDS:raise ValueError('Unbounded body requests')
            output='body_witnesses' if key=='body_requests' else 'source_routes'
            for request in requests:
                result[output].append(function(body_graph['nodes'],body_graph['edges'],**request))
    return result
