"""Read-only saved Line/CoverLines proof; no native curve/normal getter claim."""
from __future__ import annotations
from decimal import Decimal, localcontext
from bisect import bisect_left, bisect_right
import hashlib
import re
from metaclaw_core.aedt_edit.document import AedtDocument, AedtDocumentError, BEGIN_RE, END_RE
from . import planar_protocol

def require(condition, message):
    if not condition:
        raise ValueError(message)


def child(node, name):
    rows = [n for n in node['children'] if n['name'] == name]
    require(len(rows) == 1, 'Expected exactly one direct ' + name)
    return rows[0]


def scalar(raw, unit):
    match = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)' + re.escape(unit), str(raw))
    require(match is not None, 'Saved coordinate must be a literal in source units')
    return Decimal(match[1])


def near(a, b, tolerance):
    require(all(Decimal(str(x)).is_finite() for x in list(a) + list(b)), 'Nonfinite geometric quantity')
    return len(a) == len(b) and all(abs(Decimal(str(x)) - Decimal(str(y))) <= tolerance for x, y in zip(a, b))


def verify_line_history(part, plan, fresh):
    """Check direct saved operations and independently match fresh topology."""
    require(plan['hole_count'] == 0 and len(plan['loops']) == 1, 'Saved-history audit currently covers one loop without holes')
    attrs = child(part, 'Attributes')['assignments']
    require(attrs['Name'] == fresh['assignment'], 'Fresh and saved sheet names differ')
    require(attrs['PartCoordinateSystem'] == '1', 'Saved part uses an unreviewed coordinate system')
    operations = child(part, 'Operations')['children']
    require([o['name'] for o in operations] == ['Operation', 'Operation'], 'Unexpected saved operation container')
    require([o['assignments']['OperationType'] for o in operations] == ['Polyline', 'CoverLines'], 'Unexpected saved geometry history')
    poly, cover = operations
    pa, ca = poly['assignments'], cover['assignments']
    body = int(pa['ParentPartID'])
    require(body > 0 and body == int(ca['ParentPartID']) == fresh['object_id'], 'Saved/fresh body identity mismatch')
    require(pa['ReferenceCoordSystemID'] == '1', 'Polyline is not in the source world frame')
    require(pa['IsSuppressed'] == ca['IsSuppressed'] == 'false', 'Suppressed geometry history')
    require(int(ca['ParentOperationID']) == int(pa['ID']), 'CoverLines references a different operation')
    require(int(child(cover, 'LocalOperationParameters')['assignments']['LocalOpPart']) == body, 'CoverLines target differs')
    params = child(poly, 'PolylineParameters')
    require(params['assignments']['IsPolylineClosed'] == 'true', 'Saved polyline is open')
    require(child(params, 'PolylineXSection')['assignments']['XSectionType'] == 'None', 'Saved line has a nonzero cross-section')
    points_nodes = child(params, 'PolylinePoints')['children']
    require(all(n['name'] == 'PLPoint' for n in points_nodes), 'Unknown saved point grammar')
    points = [[scalar(n['assignments'][a], plan['model_unit']) for a in 'XYZ'] for n in points_nodes]
    source = [[Decimal(x) for x in p] for p in plan['loops'][0]['points_model_decimal']]
    tolerance = Decimal(plan['source_uncertainty_model_decimal'])
    require(len(points) == len(source) + 1 and points[0] == points[-1], 'Saved closure/point count differs')
    require(all(near(a, b, tolerance) for a, b in zip(points[:-1], source)), 'Saved polygon points differ from source')
    segments = child(params, 'PolylineSegments')['children']
    require(len(segments) == len(source), 'Saved segment count differs')
    for index, segment in enumerate(segments):
        require(segment['name'] == 'PLSegment' and segment['assignments'] == {
            'SegmentType': 'Line', 'StartIndex': str(index), 'NoOfPoints': '2'}, 'Saved segment is not the expected consecutive Line')
    pi = child(poly, 'OperationIdentity')['assignments']
    ci = child(cover, 'OperationIdentity')['assignments']
    count = len(source)
    require(int(pi['BodyID']) == body and int(pi['NumNewEdges']) == int(pi['NumNewVertices']) == count, 'Polyline topology identity differs')
    require(int(pi['NumNewFaces']) == 0 and int(ci['NumNewFaces']) == 1, 'CoverLines face count differs')
    require(int(ci['NumNewEdges']) == int(ci['NumNewVertices']) == 0, 'CoverLines modified polygon edges/vertices')
    final_topology = child(child(cover, 'OperationIdentity'), 'Topology')['assignments']
    for key, expected in {'NumFaces': 1, 'NumLoops': 1, 'NumEdges': count, 'NumVertices': count, 'NumWires': 0}.items():
        require(int(final_topology[key]) == expected, 'Final saved topology differs: ' + key)
    require(fresh['face_ids'] == [int(ci['StartFaceID'])], 'Fresh face identity differs from saved cover')
    vertices = fresh['native_vertices']
    edges = fresh['native_edges']
    require(len(vertices) == len(edges) == count, 'Fresh boundary count differs')
    require({v['vertex_id'] for v in vertices} == set(range(int(pi['StartVertexID']), int(pi['StartVertexID']) + count)), 'Fresh vertex IDs differ from saved topology')
    require({e['edge_id'] for e in edges} == set(range(int(pi['StartEdgeID']), int(pi['StartEdgeID']) + count)), 'Fresh edge IDs differ from saved topology')
    source_index = {}
    for vertex in vertices:
        matches = [i for i, p in enumerate(source) if near(vertex['coordinates'], p, tolerance)]
        require(len(matches) == 1, 'Fresh vertex is absent or ambiguous in source polygon')
        source_index[vertex['vertex_id']] = matches[0]
    require(len(set(source_index.values())) == count, 'Fresh vertices duplicate a source point')
    observed = []
    for edge in edges:
        require(len(edge['vertex_ids']) == 2 and all(v in source_index for v in edge['vertex_ids']), 'Fresh edge has dangling endpoints')
        pair = tuple(sorted(source_index[v] for v in edge['vertex_ids']))
        observed.append(pair)
        a, b = (source[i] for i in pair)
        expected = sum((x-y)**2 for x, y in zip(a, b)).sqrt()
        require(abs(Decimal(edge['native_length']) - expected) <= 2 * Decimal(3).sqrt() * tolerance, 'Fresh edge length differs from source line')
    expected_edges = sorted(tuple(sorted((i, (i + 1) % count))) for i in range(count))
    require(sorted(observed) == expected_edges, 'Fresh connectivity differs from source polygon')
    require(near(fresh['native_bounds'], plan['bounds_model_decimal'], tolerance), 'Fresh bounds differ from source')
    area_budget = Decimal(plan['loops'][0]['perimeter_source_decimal']) * Decimal(plan['source_to_model_scale_decimal']) * Decimal(3).sqrt() * tolerance + 12 * count * tolerance**2
    require(abs(Decimal(fresh['native_area']) - Decimal(plan['area_model_decimal'])) <= area_budget, 'Fresh area differs from source')
    return {'assignment': attrs['Name'], 'body_id': body, 'source_asset_sha256': plan['asset_sha256'],
            'saved_line_operation_id': int(pa['ID']), 'saved_cover_operation_id': int(ca['ID']),
            'saved_polyline_line': poly['line'], 'saved_cover_line': cover['line'], 'line_segments': count,
            'saved_line_history_verified': True, 'fresh_endpoint_connectivity_area_agreement': True,
            'continuous_line_construction_verified_from_saved_history': True,
            'native_kernel_curve_type_independently_observed': False,
            'native_face_orientation_verified': False, 'orientation_observation_gap': True,
            'scope': 'Exact saved Line construction with source coordinates and matching fresh native topology; no independent kernel curve getter'}


def _model_tree(payload, design_name):
    """Use the shared project scanner; geometry scalar duplicates fail closed."""
    require(isinstance(payload, bytes) and 0 < len(payload) <= 32 * 1024 * 1024, 'Saved project exceeds bounded 32 MiB history contract')
    require(len(payload.splitlines()) <= 250000, 'Saved project exceeds history line budget')
    try:
        document = AedtDocument(payload)
        span = document.select(('AnsoftProject', 'HFSSModel'))
    except AedtDocumentError as exc:
        raise ValueError('Saved project structure is outside the history contract: ' + str(exc)) from exc
    raw = payload[span.start:span.end]
    assignment = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _-]*)\s*=\s*(.*?)\s*$")
    stack = []; root = None; count = 0; in_cdata = False
    line_offset = len(payload[:span.start].splitlines())
    for line_number, line in enumerate(raw.splitlines(), start=1 + line_offset):
        if in_cdata:
            if b'$end_cdata$' in line: in_cdata = False
            continue
        if b'$begin_cdata$' in line:
            require(not any(n['name'] == 'GeometryPart' for n in stack), 'Embedded geometry cdata is outside the history subset')
            in_cdata = b'$end_cdata$' not in line
            continue
        begin, end = BEGIN_RE.fullmatch(line), END_RE.fullmatch(line)
        if begin:
            count += 1
            require(count <= 100000 and len(stack) < 128, 'Saved history exceeds block/depth budget')
            node = {'name': begin[1].decode('utf-8'), 'line': line_number, 'assignments': {}, 'children': [], 'calls': []}
            if stack: stack[-1]['children'].append(node)
            else: root = node
            stack.append(node)
        elif end:
            require(stack and stack[-1]['name'] == end[1].decode('utf-8'), 'Shared-scanned structure differs')
            stack.pop()
        elif stack:
            match = assignment.fullmatch(line.decode('utf-8'))
            if match:
                key, value = match.groups()
                if any(n['name'] == 'GeometryPart' for n in stack):
                    require(key not in stack[-1]['assignments'], 'Duplicate saved geometry property: ' + key)
                if value.startswith("'") and value.endswith("'"): value = value[1:-1].replace("''", "'")
                stack[-1]['assignments'][key] = value
            else:
                call = re.fullmatch(r'\s*([A-Za-z][A-Za-z0-9_]*)\(([^\r\n]*)\)\s*', line.decode('utf-8'))
                if call:
                    stack[-1]['calls'].append({'name': call[1], 'raw': call[2], 'line': line_number})
    require(root is not None and not stack and root['assignments'].get('Name') == design_name, 'Saved HFSS design differs from fresh design')
    return root


def verify_saved_line_sheet(payload, *, expected_sha256, design_name, assignment,
                           plan, fresh_readback, _original_protocol=False):
    """Verify saved bytes plus caller-bound fresh evidence without native I/O.

    The caller separately binds original CAD, finalized native report and the
    close/fresh-open sequence. External transforms and later Boolean operations
    must be excluded by the source contract. Saved operations other than the
    observed Line polyline/CoverLines sequence are rejected here.
    """
    require(re.fullmatch('[0-9a-f]{64}', str(expected_sha256)) is not None, 'Expected saved SHA-256 required')
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, 'Saved project SHA-256 differs')
    require(isinstance(design_name, str) and design_name and isinstance(assignment, str) and assignment, 'Explicit design/sheet names required')
    require(fresh_readback.get('assignment') == assignment and fresh_readback.get('object_type') == 'sheet', 'Fresh readback is not requested sheet')
    plan_hash = planar_protocol.plan_binding(plan, fresh_readback, original=_original_protocol)
    require(fresh_readback.get('plan_sha256') == plan_hash and fresh_readback.get('asset_sha256') == plan['asset_sha256'], 'Fresh readback belongs to another source plan')
    require(fresh_readback.get('source_model_unit') == plan['model_unit'] == fresh_readback.get('native_model_unit'), 'Fresh/source model units differ')
    root = _model_tree(payload, design_name)
    node = root
    for name in ('ModelSetup', 'GeometryCore', 'GeometryOperations', 'ToplevelParts'):
        node = child(node, name)
    parts = [n for n in node['children'] if n['name'] == 'GeometryPart' and child(n, 'Attributes')['assignments'].get('Name') == assignment]
    require(len(parts) == 1, 'Requested top-level saved sheet is missing/ambiguous')
    with localcontext() as context:
        context.prec = 256
        result = verify_line_history(parts[0], plan, fresh_readback)
    result.update(**planar_protocol.report_fields(original=_original_protocol), schema='metaclaw.saved-planar-line-history/2', output_sha256=expected_sha256,
                  design_name=design_name, source_plan_sha256=plan_hash,
                  native_calls=False, source_modified=False, training_admitted=False,
                  shared_parser='metaclaw_core.aedt_edit.document.AedtDocument')
    return result


def _numbers(node, name, count):
    values = [row['raw'] for row in node.get('calls', []) if row['name'] == name]
    require(len(values) == 1, 'Missing or duplicate saved call: ' + name)
    raw = values[0].split(',')
    require(len(raw) == count and all(re.fullmatch(r'\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*', v) for v in raw),
            'Saved call is not a literal numeric vector: ' + name)
    return [Decimal(v) for v in raw]


def _distance(a, b):
    return sum((Decimal(str(x)) - Decimal(str(y)))**2 for x, y in zip(a, b)).sqrt()


def _line_cover_recipe(part, ring, unit, tolerance, *, extra_subtract=False):
    """Observed CAD5 primitive history; covered input loops retain every point."""
    require(child(part, 'Attributes')['assignments']['PartCoordinateSystem'] == '1', 'Unreviewed sheet coordinate system')
    operations = child(part, 'Operations')['children']
    require(type(extra_subtract) in (bool, int) and extra_subtract in (0, 1, 2), 'Unreviewed subtraction count')
    expected = ['Polyline', 'CoverLines'] + ['Substract'] * int(extra_subtract)
    require(all(n['name'] == 'Operation' for n in operations)
            and [n['assignments']['OperationType'] for n in operations] == expected, 'Unreviewed saved sheet operation sequence')
    poly, cover = operations[:2]
    pa, ca = poly['assignments'], cover['assignments']
    body = int(pa['ParentPartID'])
    require(body > 0 and body == int(ca['ParentPartID']), 'Saved primitive body differs')
    require(pa['ReferenceCoordSystemID'] == '1' and pa['IsSuppressed'] == ca['IsSuppressed'] == 'false', 'Transformed or suppressed primitive')
    require(int(ca['ParentOperationID']) == int(pa['ID']) and int(child(cover, 'LocalOperationParameters')['assignments']['LocalOpPart']) == body,
            'CoverLines input differs from source polyline')
    params = child(poly, 'PolylineParameters')
    require(params['assignments']['IsPolylineClosed'] == 'true'
            and child(params, 'PolylineXSection')['assignments']['XSectionType'] == 'None', 'Open or thickened source line')
    nodes = child(params, 'PolylinePoints')['children']
    require(all(n['name'] == 'PLPoint' for n in nodes), 'Unknown point grammar')
    points = [[scalar(n['assignments'][axis], unit) for axis in 'XYZ'] for n in nodes]
    source = [[Decimal(v) for v in point] for point in ring['points_model_decimal']]
    # The source-bound builder requests +Z covered input loops. Reversal is
    # an explicit construction convention, not observation of the final normal.
    signed = sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(source, source[1:]+source[:1]))
    if signed < 0:
        source.reverse()
    require(len(points) == len(source)+1 and points[0] == points[-1]
            and all(_distance(a,b) <= tolerance for a,b in zip(points[:-1], source)), 'Saved source loop points/order differ')
    segments = child(params, 'PolylineSegments')['children']
    require(len(segments) == len(source), 'Saved source segment count differs')
    for index, node in enumerate(segments):
        require(node['name'] == 'PLSegment' and node['assignments'] == {
            'SegmentType':'Line', 'StartIndex':str(index), 'NoOfPoints':'2'}, 'Saved source segment is not consecutive Line')
    pi, ci = child(poly, 'OperationIdentity')['assignments'], child(cover, 'OperationIdentity')['assignments']
    count = len(source)
    require(int(pi['BodyID']) == body and int(pi['NumNewFaces']) == 0
            and int(pi['NumNewEdges']) == int(pi['NumNewVertices']) == count, 'Saved source polyline topology differs')
    require(int(ci['NumNewFaces']) == 1 and int(ci['NumNewEdges']) == int(ci['NumNewVertices']) == 0, 'CoverLines changes source vertices/edges')
    topology = child(child(cover,'OperationIdentity'),'Topology')['assignments']
    require(all(int(topology[k]) == v for k,v in {'NumFaces':1,'NumLoops':1,'NumWires':0,'NumEdges':count,'NumVertices':count}.items()),
            'Saved covered input topology differs')
    ids = [int(pa['ID']), int(ca['ID']), body, int(ci['StartFaceID'])]
    require(all(v > 0 for v in ids) and len(set(ids)) == len(ids), 'Invalid primitive identities')
    return {'body':body, 'poly':poly, 'cover':cover, 'pi':pi, 'ci':ci, 'operations':operations,
            'edges':set(range(int(pi['StartEdgeID']),int(pi['StartEdgeID'])+count)),
            'vertices':set(range(int(pi['StartVertexID']),int(pi['StartVertexID'])+count)), 'source_count':count}


def _independent_chord_check(plan, fresh):
    """Recompute source coverage and monotone pairing from raw native vertices."""
    from .planar_step import _topology
    tolerance = Decimal(plan['source_uncertainty_model_decimal'])
    rings = [[[Decimal(v) for v in p] for p in r['points_model_decimal']] for r in plan['loops']]
    source = [point for ring in rings for point in ring]
    ordered_x=sorted((point[0],index) for index,point in enumerate(source))
    coordinates_x=[row[0] for row in ordered_x]
    vertices = {row['vertex_id']:[Decimal(v) for v in row['coordinates']] for row in fresh['native_vertices']}
    require(len(vertices) == len(fresh['native_vertices']), 'Duplicate fresh vertex identity')
    mapping = {}
    for vertex, point in vertices.items():
        candidates=ordered_x[bisect_left(coordinates_x,point[0]-tolerance):bisect_right(coordinates_x,point[0]+tolerance)]
        matches = [index for _,index in candidates if _distance(point,source[index]) <= tolerance]
        require(len(matches) == 1, 'Fresh vertex cannot identify exactly one original source vertex')
        mapping[vertex] = matches[0]
    inverse = {index:vertex for vertex,index in mapping.items()}
    require(len(inverse) == len(vertices), 'Fresh vertices duplicate source identity')
    offsets=[];offset=0;expected={};native_rings=[]
    for ring in rings:
        offsets.append(offset)
        survivors=[i for i in range(offset,offset+len(ring)) if i in inverse]
        require(len(survivors)>=3, 'A source boundary loop disappeared')
        native_rings.append([tuple(vertices[inverse[i]]) for i in survivors])
        for start,end in zip(survivors,survivors[1:]+survivors[:1]):
            chain=[start];current=start
            while current != end:
                current=offset+(current-offset+1)%len(ring);chain.append(current)
            expected[frozenset((start,end))]=chain
        offset+=len(ring)
    outer,areas,_ = _topology(native_rings)
    require(outer == plan['outer_loop_index'], 'Fresh surviving polygon changes outer/hole containment')
    remaining=dict(expected);seen_edges=set();maximum=Decimal(0);chord_perimeter=Decimal(0);contractions=[]
    for edge in fresh['native_edges']:
        eid=edge['edge_id'];ends=edge['vertex_ids']
        require(eid not in seen_edges and len(ends)==2 and all(v in vertices for v in ends), 'Fresh edge identity/endpoints invalid')
        seen_edges.add(eid);key=frozenset(mapping[v] for v in ends)
        require(key in remaining, 'Fresh edge crosses loops, skips a survivor or duplicates a source chain')
        chain=remaining.pop(key)
        if chain[0]!=mapping[ends[0]]:chain.reverse()
        a,b=(vertices[v] for v in ends);vector=[y-x for x,y in zip(a,b)];square=sum(v*v for v in vector)
        require(square>0, 'Zero fresh chord')
        chord=square.sqrt();chord_perimeter+=chord;parameters=[];distances=[]
        for index,source_index in enumerate(chain):
            p=source[source_index]
            parameter=Decimal(0) if index==0 else Decimal(1) if index==len(chain)-1 else sum((p[k]-a[k])*vector[k] for k in range(3))/square
            require(0<=parameter<=1 and (not parameters or parameter>parameters[-1]), 'Original chain backtracks outside endpoint chord')
            distance=_distance(p,[a[k]+parameter*vector[k] for k in range(3)])
            require(distance<=tolerance, 'Original chain exceeds unchanged STEP uncertainty')
            maximum=max(maximum,distance);parameters.append(parameter);distances.append(distance)
        length=Decimal(edge['native_length'])
        require(length.is_finite() and abs(length-chord)<=2*Decimal(3).sqrt()*tolerance, 'Native length differs from endpoint chord')
        if len(chain)>2:contractions.append({'edge_id':eid,'source_chain_indices':chain,'maximum_paired_distance':str(max(distances))})
    require(not remaining, 'Fresh edges omit original boundary coverage')
    removed=sorted(set(range(len(source)))-set(inverse))
    require(len(removed)==sum(len(row['source_chain_indices'])-2 for row in contractions), 'Source edge coverage is not exact once')
    area=abs(areas[outer])-sum(abs(v) for i,v in enumerate(areas) if i!=outer)
    source_perimeter=sum(Decimal(r['perimeter_source_decimal']) for r in plan['loops'])*Decimal(plan['source_to_model_scale_decimal'])
    area_budget=source_perimeter*Decimal(3).sqrt()*tolerance+12*len(source)*tolerance*tolerance
    require(abs(Decimal(fresh['native_area'])-Decimal(plan['area_model_decimal']))<=area_budget
            and abs(Decimal(fresh['native_area'])-area)<=area_budget, 'Fresh area differs from source or surviving polygons')
    bounds=[min(p[k] for p in vertices.values()) for k in range(3)]+[max(p[k] for p in vertices.values()) for k in range(3)]
    require(near(bounds,plan['bounds_model_decimal'],tolerance) and near(bounds,fresh['native_bounds'],tolerance), 'Fresh bounds differ from original source')
    return {'contractions':contractions,'removed_source_indices':removed,'source_vertex_count':len(source),
            'native_vertex_count':len(vertices),'maximum_paired_distance':str(maximum),
            'source_original_geometry_preserved':not removed, 'native_kernel_curve_type_independently_observed':False}


def verify_saved_hole_sheet(payload, *, expected_sha256, design_name, assignment, plan, fresh_readback, _strict_original_vertices=False, _original_protocol=False):
    """Audit the actual CAD5 one-hole Line/CoverLines/Substract serialization.

    The receipt proves the saved construction recipe and independently bounded
    native endpoint polygons. It does not claim a native continuous-curve or
    normal getter, or exact original geometry after kernel contractions.
    """
    require(hashlib.sha256(payload).hexdigest()==expected_sha256, 'Saved project SHA differs')
    require(plan['hole_count']==1 and len(plan['loops'])==2 and plan['outer_loop_index']==0, 'Only the observed outer-plus-one-hole scope is supported')
    require(fresh_readback['assignment']==assignment and fresh_readback['object_type']=='sheet', 'Wrong fresh sheet')
    digest=planar_protocol.plan_binding(plan, fresh_readback, original=_original_protocol)
    require(fresh_readback['plan_sha256']==digest and fresh_readback['asset_sha256']==plan['asset_sha256'], 'Fresh source plan binding differs')
    require(fresh_readback['source_model_unit']==fresh_readback['native_model_unit']==plan['model_unit']=='mm', 'Unreviewed hole model units')
    require(type(_strict_original_vertices) is bool, 'Strict vertex policy must be an explicit boolean')
    if _strict_original_vertices:
        require(fresh_readback.get('allow_source_uncertainty_contractions') is False
                and fresh_readback.get('source_vertex_roster_preserved') is True
                and fresh_readback.get('native_kernel_contraction_observed') is False
                and fresh_readback.get('source_uncertainty_contractions') is None,
                'Strict saved-hole proof requires the unchanged no-contraction native receipt')
    else:
        require(fresh_readback.get('allow_source_uncertainty_contractions') is True, 'Explicit original-uncertainty contraction policy required')
    root=_model_tree(payload,design_name);geometry=root
    for name in ('ModelSetup','GeometryCore','GeometryOperations'):geometry=child(geometry,name)
    top=child(geometry,'ToplevelParts');operands=child(geometry,'OperandParts')
    def named(container,name):
        rows=[p for p in container['children'] if p['name']=='GeometryPart' and child(p,'Attributes')['assignments']['Name']==name]
        require(len(rows)==1,'Saved blank or consumed tool is missing/ambiguous');return rows[0]
    part=named(top,assignment);tool=named(operands,assignment+'_hole_0')
    require(not any(child(p,'Attributes')['assignments'].get('Name')==assignment+'_hole_0' for p in top['children'] if p['name']=='GeometryPart'), 'Subtraction tool remains top level')
    with localcontext() as context:
        context.prec=256;tolerance=Decimal(plan['source_uncertainty_model_decimal'])
        blank=_line_cover_recipe(part,plan['loops'][0],'mm',tolerance,extra_subtract=True)
        hole=_line_cover_recipe(tool,plan['loops'][1],'mm',tolerance)
        sub=blank['operations'][2];sa=sub['assignments'];params=child(sub,'SubtractParameters');sp=params['assignments']
        require(sa['IsSuppressed']=='false' and int(sa['ParentPartID'])==blank['body']==fresh_readback['object_id']
                and int(sa['BlankOperation'])==int(blank['cover']['assignments']['ID']), 'Substract blank history differs')
        require(int(sa['NumToolOperations'])==int(sp['NumToolParts'])==1
                and sp['KeepOriginals']==sp['TurnOnNBodyBoolean']=='false' and int(sp['BlankPart'])==blank['body'], 'Unreviewed Substract options')
        require(_numbers(params,'ToolParts',1)==[Decimal(hole['body'])]
                and _numbers(sub,'ToolOperations',1)==[Decimal(hole['cover']['assignments']['ID'])], 'Substract tool body/history differs')
        ids=[blank['body'],hole['body'],int(sa['ID']),int(blank['poly']['assignments']['ID']),int(hole['poly']['assignments']['ID']),
             int(blank['cover']['assignments']['ID']),int(hole['cover']['assignments']['ID'])]
        require(len(ids)==len(set(ids)) and all(v>0 for v in ids), 'Duplicate or invalid saved operation/body identity')
        identity=child(sub,'OperationIdentity');si=identity['assignments'];topology=child(identity,'Topology')['assignments']
        count=len(fresh_readback['native_vertices']);inner=count-blank['source_count']
        require(3<=inner<=hole['source_count'] and int(si['NumNewFaces'])==0
                and int(si['NumNewEdges'])==int(si['NumNewVertices'])==inner, 'Substract created unreviewed topology')
        require(all(int(topology[k])==v for k,v in {'NumFaces':1,'NumLoops':2,'NumWires':0,'NumEdges':count,'NumVertices':count}.items()), 'Final saved hole topology differs')
        face=int(blank['ci']['StartFaceID']);require(fresh_readback['face_ids']==[face], 'Fresh hole face differs')
        new_edges=set(range(int(si['StartEdgeID']),int(si['StartEdgeID'])+inner))
        new_vertices=set(range(int(si['StartVertexID']),int(si['StartVertexID'])+inner))
        require(not blank['edges'].intersection(new_edges) and not blank['vertices'].intersection(new_vertices)
                and min(new_edges|new_vertices)>0, 'Substract reuses original boundary identities')
        edges={r['edge_id']:r for r in fresh_readback['native_edges']};vertices={r['vertex_id']:r for r in fresh_readback['native_vertices']}
        require(set(edges)==blank['edges']|new_edges and set(vertices)==blank['vertices']|new_vertices, 'Saved/fresh final boundary identities differ')
        helper=child(identity,'GeomTopolBasedOperationIdentityHelper')
        ev=child(helper,'NewVertices')['children'];ee=child(helper,'NewEdges')['children']
        require(len(ev)==len(ee)==inner and {int(r['assignments']['ID']) for r in ev}==new_vertices
                and {int(r['assignments']['ID']) for r in ee}==new_edges, 'Saved Substract identity helper differs')
        for row in ev:
            require(row['name']=='Vertex' and _distance(_numbers(row,'VtPos',3),vertices[int(row['assignments']['ID'])]['coordinates'])<=tolerance, 'Saved/fresh new vertex differs')
        for row in ee:
            require(row['name']=='Edge','Unknown saved new edge grammar')
            edge=edges[int(row['assignments']['ID'])];points=[vertices[v]['coordinates'] for v in edge['vertex_ids']]
            require(_numbers(row,'EdgeFaces',1)==[Decimal(face)], 'Saved hole edge belongs to another face')
            calls=[r for r in child(row,'EdTolVts')['calls'] if r['name']=='TolVt']
            require(len(calls)==2,'Saved hole edge lacks its two tolerance-vertex positions')
            stored=[_numbers({'calls':[r]},'TolVt',4) for r in calls]
            require(all(p[3]>0 for p in stored), 'Invalid saved kernel tolerance metadata')
            # Kernel tolerance metadata is observed only. Acceptance continues
            # to use the unchanged, smaller source STEP uncertainty.
            require(any(all(_distance(p[:3],q)<=tolerance for p,q in zip(stored,order))
                        for order in (points,list(reversed(points)))), 'Saved edge endpoints differ from fresh native endpoints')
            mid=[(Decimal(a)+Decimal(b))/2 for a,b in zip(*points)]
            require(_distance(_numbers(row,'EdgeMidPoint',3),mid)<=tolerance,'Saved edge midpoint differs from fresh chord')
        chord=_independent_chord_check(plan,fresh_readback)
        require(fresh_readback.get('source_original_geometry_preserved') is chord['source_original_geometry_preserved'], 'Fresh contraction preservation label differs')
        if _strict_original_vertices:
            require(not chord['removed_source_indices'] and not chord['contractions']
                    and chord['native_vertex_count']==chord['source_vertex_count']
                    and chord['source_original_geometry_preserved'] is True,
                    'Strict saved-hole proof cannot contract or omit source vertices')
    return {**planar_protocol.report_fields(original=_original_protocol),'schema':'metaclaw.saved-planar-hole-history/2','output_sha256':expected_sha256,'source_plan_sha256':digest,
        'source_asset_sha256':plan['asset_sha256'],'assignment':assignment,'design_name':design_name,
        'saved_input_line_segments':blank['source_count']+hole['source_count'],'saved_subtract_operation_id':int(sa['ID']),
        'saved_source_line_history_verified':True,'saved_hole_subtraction_recipe_verified':True,
        'source_input_bytes_modified':False,'native_endpoint_polygon_check':chord,
        'strict_original_vertices':_strict_original_vertices,
        'source_original_geometry_preserved':chord['source_original_geometry_preserved'],
        'construction_adaptation':'native_kernel_chain_contractions_within_original_step_uncertainty' if chord['removed_source_indices'] else None,
        'native_kernel_curve_type_independently_observed':False,'native_face_orientation_verified':False,
        'continuous_native_edge_shape_verified':False,'native_calls':False,'training_admitted':False,
        'scope':'Saved original Line polygon inputs and one consumed hole Substract, plus independently bounded fresh endpoint polygons'}


def verify_saved_strict_hole_sheet(payload, *, expected_sha256, design_name, assignment, plan, fresh_readback):
    """Check the one-hole saved recipe against the original strict native receipt.

    Every source vertex and edge must survive. Source uncertainty is unchanged;
    the function never rewrites a native policy flag or claims curve/normal proof.
    """
    return verify_saved_hole_sheet(payload,expected_sha256=expected_sha256,design_name=design_name,
        assignment=assignment,plan=plan,fresh_readback=fresh_readback,_strict_original_vertices=True)


def verify_saved_strict_two_hole_sheet(payload, *, expected_sha256, design_name, assignment, plan, fresh_readback, _original_protocol=False):
    """Verify two sequential consumed holes with every original vertex preserved.

    Each subtraction must consume its own source loop and use the immediately
    preceding blank operation. Intermediate topology and saved endpoint helpers
    must agree with the final fresh native identities. No tolerance or native
    policy flag is changed; continuous native curves and normals remain unobserved.
    """
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, 'Saved project SHA differs')
    require(plan['hole_count'] == 2 and len(plan['loops']) == 3 and plan['outer_loop_index'] == 0,
            'Only the observed outer-plus-two-hole scope is supported')
    digest = planar_protocol.plan_binding(plan, fresh_readback, original=_original_protocol)
    require(fresh_readback['assignment'] == assignment and fresh_readback['object_type'] == 'sheet'
            and fresh_readback['plan_sha256'] == digest and fresh_readback['asset_sha256'] == plan['asset_sha256'],
            'Fresh two-hole source/assignment binding differs')
    require(fresh_readback['source_model_unit'] == fresh_readback['native_model_unit'] == plan['model_unit'] == 'mm',
            'Unreviewed two-hole model units')
    require(fresh_readback.get('allow_source_uncertainty_contractions') is False
            and fresh_readback.get('source_vertex_roster_preserved') is True
            and fresh_readback.get('source_original_geometry_preserved') is True
            and fresh_readback.get('native_kernel_contraction_observed') is False
            and fresh_readback.get('source_uncertainty_contractions') is None,
            'Strict two-hole proof requires unchanged no-contraction native evidence')
    geometry = _model_tree(payload, design_name)
    for name in ('ModelSetup', 'GeometryCore', 'GeometryOperations'):
        geometry = child(geometry, name)
    top, operands = child(geometry, 'ToplevelParts'), child(geometry, 'OperandParts')
    def named(container, name):
        rows = [p for p in container['children'] if p['name'] == 'GeometryPart'
                and child(p, 'Attributes')['assignments']['Name'] == name]
        require(len(rows) == 1, 'Two-hole blank/tool is missing or ambiguous')
        return rows[0]
    part = named(top, assignment)
    tools = [named(operands, assignment+'_hole_'+str(i)) for i in range(2)]
    require(not any(child(p, 'Attributes')['assignments'].get('Name') in
                    {assignment+'_hole_0', assignment+'_hole_1'} for p in top['children'] if p['name'] == 'GeometryPart'),
            'A consumed hole remains top level')
    with localcontext() as context:
        context.prec = 256
        tolerance = Decimal(plan['source_uncertainty_model_decimal'])
        blank = _line_cover_recipe(part, plan['loops'][0], 'mm', tolerance, extra_subtract=2)
        holes = [_line_cover_recipe(p, ring, 'mm', tolerance) for p, ring in zip(tools, plan['loops'][1:])]
        face = int(blank['ci']['StartFaceID'])
        require(blank['body'] == fresh_readback['object_id'] and fresh_readback['face_ids'] == [face], 'Final blank/face identity differs')
        edges = {r['edge_id']: r for r in fresh_readback['native_edges']}
        vertices = {r['vertex_id']: r for r in fresh_readback['native_vertices']}
        require(len(edges) == len(fresh_readback['native_edges']) and len(vertices) == len(fresh_readback['native_vertices']),
                'Duplicate fresh boundary identity')
        expected_edges, expected_vertices = set(blank['edges']), set(blank['vertices'])
        identities = []
        for primitive in [blank]+holes:
            identities.extend([primitive['body'], int(primitive['poly']['assignments']['ID']), int(primitive['cover']['assignments']['ID'])])
        previous = int(blank['cover']['assignments']['ID'])
        count = blank['source_count']
        stages = []
        for index, (operation, hole) in enumerate(zip(blank['operations'][2:], holes)):
            assignments = operation['assignments']
            params = child(operation, 'SubtractParameters'); options = params['assignments']
            require(assignments['IsSuppressed'] == 'false' and int(assignments['ParentPartID']) == blank['body']
                    and int(assignments['BlankOperation']) == previous, 'Sequential Substract blank history differs')
            require(int(assignments['NumToolOperations']) == int(options['NumToolParts']) == 1
                    and options['KeepOriginals'] == options['TurnOnNBodyBoolean'] == 'false'
                    and int(options['BlankPart']) == blank['body'], 'Unreviewed sequential Substract options')
            require(_numbers(params, 'ToolParts', 1) == [Decimal(hole['body'])]
                    and _numbers(operation, 'ToolOperations', 1) == [Decimal(hole['cover']['assignments']['ID'])],
                    'Sequential Substract uses the wrong source hole')
            previous = int(assignments['ID']); identities.append(previous)
            identity = child(operation, 'OperationIdentity'); si = identity['assignments']
            added = hole['source_count']; count += added
            require(int(si['NumNewFaces']) == 0 and int(si['NumNewEdges']) == int(si['NumNewVertices']) == added,
                    'Sequential Substract changed the original hole vertex count')
            topology = child(identity, 'Topology')['assignments']
            require(all(int(topology[k]) == v for k,v in {'NumFaces':1, 'NumLoops':index+2,
                    'NumWires':0, 'NumEdges':count, 'NumVertices':count}.items()), 'Intermediate saved hole topology differs')
            new_edges = set(range(int(si['StartEdgeID']), int(si['StartEdgeID'])+added))
            new_vertices = set(range(int(si['StartVertexID']), int(si['StartVertexID'])+added))
            require(min(new_edges | new_vertices) > 0 and not new_edges.intersection(expected_edges)
                    and not new_vertices.intersection(expected_vertices), 'Substract reused an existing boundary identity')
            require(new_edges <= set(edges) and new_vertices <= set(vertices), 'Substract boundary did not survive to final native state')
            # Bind each intermediate output to this particular source hole, not
            # merely to the union of all final boundary vertices.
            source = [[Decimal(v) for v in p] for p in plan['loops'][index+1]['points_model_decimal']]
            ordered = sorted((p[0], i) for i,p in enumerate(source)); xs = [row[0] for row in ordered]
            matched = set()
            for vertex in new_vertices:
                point = [Decimal(v) for v in vertices[vertex]['coordinates']]
                candidates = ordered[bisect_left(xs, point[0]-tolerance):bisect_right(xs, point[0]+tolerance)]
                matches = [i for _,i in candidates if _distance(point, source[i]) <= tolerance]
                require(len(matches) == 1 and matches[0] not in matched, 'Substract vertex belongs to the wrong source hole')
                matched.add(matches[0])
            require(len(matched) == added, 'Substract omitted a source hole vertex')
            helper = child(identity, 'GeomTopolBasedOperationIdentityHelper')
            saved_vertices = child(helper, 'NewVertices')['children']; saved_edges = child(helper, 'NewEdges')['children']
            require(len(saved_vertices) == len(saved_edges) == added
                    and {int(r['assignments']['ID']) for r in saved_vertices} == new_vertices
                    and {int(r['assignments']['ID']) for r in saved_edges} == new_edges, 'Saved intermediate identity helper differs')
            for row in saved_vertices:
                require(row['name'] == 'Vertex' and _distance(_numbers(row, 'VtPos', 3),
                        vertices[int(row['assignments']['ID'])]['coordinates']) <= tolerance, 'Saved intermediate vertex differs from native')
            for row in saved_edges:
                edge = edges[int(row['assignments']['ID'])]
                require(row['name'] == 'Edge' and len(edge['vertex_ids']) == 2 and set(edge['vertex_ids']) <= new_vertices
                        and _numbers(row, 'EdgeFaces', 1) == [Decimal(face)], 'Intermediate edge leaves its source hole or face')
                points = [vertices[v]['coordinates'] for v in edge['vertex_ids']]
                calls = child(row, 'EdTolVts')['calls']
                require(len(calls) == 2 and all(c['name'] == 'TolVt' for c in calls), 'Saved intermediate endpoint helper differs')
                stored = [_numbers({'calls':[c]}, 'TolVt', 4) for c in calls]
                require(all(p[3] > 0 for p in stored), 'Invalid observed kernel tolerance')
                require(any(all(_distance(p[:3], q) <= tolerance for p,q in zip(stored, order))
                            for order in (points, list(reversed(points)))), 'Saved intermediate endpoints differ from native')
                midpoint = [(Decimal(a)+Decimal(b))/2 for a,b in zip(*points)]
                require(_distance(_numbers(row, 'EdgeMidPoint', 3), midpoint) <= tolerance, 'Saved intermediate midpoint differs from chord')
            stages.append({'source_hole_index':index+1, 'subtract_operation_id':previous,
                           'tool_body_id':hole['body'], 'added_vertices':added, 'total_vertices':count,
                           'source_hole_vertex_roster_preserved':True})
            expected_edges.update(new_edges); expected_vertices.update(new_vertices)
        require(len(identities) == len(set(identities)) and all(i > 0 for i in identities), 'Duplicate saved body/operation identity')
        require(set(edges) == expected_edges and set(vertices) == expected_vertices, 'Final two-hole boundary identity roster differs')
        chord = _independent_chord_check(plan, fresh_readback)
        require(chord['contractions'] == [] and chord['removed_source_indices'] == []
                and chord['source_original_geometry_preserved'] is True
                and chord['source_vertex_count'] == chord['native_vertex_count'] == count, 'Strict two-hole proof lost source geometry')
    return {**planar_protocol.report_fields(original=_original_protocol),'schema':'metaclaw.saved-planar-two-hole-history/2', 'output_sha256':expected_sha256,
        'source_plan_sha256':digest, 'source_asset_sha256':plan['asset_sha256'], 'assignment':assignment,
        'design_name':design_name, 'saved_input_line_segments':count, 'sequential_subtractions':stages,
        'saved_source_line_history_verified':True, 'saved_two_hole_subtraction_recipe_verified':True,
        'strict_original_vertices':True, 'source_original_geometry_preserved':True,
        'source_input_bytes_modified':False, 'native_endpoint_polygon_check':chord,
        'construction_adaptation':None, 'native_kernel_curve_type_independently_observed':False,
        'native_face_orientation_verified':False, 'continuous_native_edge_shape_verified':False,
        'native_calls':False, 'training_admitted':False}


def inspect_original_line_sheet(payload, **bindings):
    """Read original saved proof without rewriting source bindings or native IO."""
    return verify_saved_line_sheet(payload, **bindings, _original_protocol=True)


def inspect_original_hole_sheet(payload, **bindings):
    return verify_saved_hole_sheet(payload, **bindings, _original_protocol=True)


def inspect_original_strict_hole_sheet(payload, **bindings):
    return verify_saved_hole_sheet(payload, **bindings, _strict_original_vertices=True, _original_protocol=True)


def inspect_original_strict_two_hole_sheet(payload, **bindings):
    return verify_saved_strict_two_hole_sheet(payload, **bindings, _original_protocol=True)
