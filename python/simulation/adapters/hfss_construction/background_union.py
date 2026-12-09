"""Opt-in rectilinear background union, with complete uncached boundary proof.

This module owns no Desktop, license or solve. Native geometry is accepted only
after straight planar topology, the complete boundary cell complex, every volume
cell and the native volume agree. Bounding boxes and point samples alone cannot
pass. FacePrimitive.normal is deliberately not used (it guesses cavity normals).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import math
import re

REALIZATION = "background_union_v1"
PLAN_SCHEMA = "metaclaw.rfic60-background-union-plan/1"
READBACK_SCHEMA = "metaclaw.rfic60-background-union-readback/1"
COORDINATE_TOLERANCE_UM = 1e-7
RELATIVE_TOLERANCE = 1e-6
MAX_CELLS = 100000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(values, count):
    require(isinstance(values, (list, tuple)) and len(values) == count
            and all(type(v) in (int, float) and math.isfinite(v) for v in values),
            "Union geometry requires finite real coordinates")
    return [float(v) for v in values]


def _bounds(node, frames):
    require(node['geometry']['kind'] == 'box', 'Union requires exact box primitives')
    frame = frames[node['frame']]
    transform = frame['transform']
    require(frame.get('parent') in (None, 'world')
            and transform['rotation']['value'] == [0, 0, 0]
            and transform.get('scale', [1, 1, 1]) == [1, 1, 1],
            'Union requires untranslated-parent, unrotated rectilinear boxes')
    center = finite(transform['translation'], 3)
    size = finite(node['geometry']['parameters']['size'], 3)
    require(all(v > 0 for v in size), 'Union box dimensions must be positive')
    return [center[k]-size[k]/2 for k in range(3)] + [center[k]+size[k]/2 for k in range(3)]


def _touch(a, b):
    overlap = [min(a[k+3], b[k+3])-max(a[k], b[k]) for k in range(3)]
    return sum(v == 0 for v in overlap) == 1 and sum(v > 0 for v in overlap) == 2


def derive_plan(simir):
    """Deterministic source-only grouping; no request-supplied native names."""
    meta = simir['metadata']['rfic60']
    require(simir['units']['length'] == 'um' and not simir.get('relations'),
            'RFIC union requires micrometres and no independent Boolean relations')
    nodes = {n['id']: n for n in simir['nodes']}
    frames = {f['id']: f for f in simir['frames']}
    materials = {m['id']: {k: v for k, v in m.items() if k not in {'id', 'name', 'aliases'}}
                 for m in simir['materials']}
    require(len(simir['studies']) == 1, 'Union requires one bound study')
    refinements = simir['studies'][0]['mesh']['local_refinements']
    mesh = {r['target']: {k: v for k, v in r.items() if k not in {'id', 'target'}} for r in refinements}
    require(len(mesh) == len(refinements), 'Duplicate source mesh restrictions')
    for row in refinements:
        require(set(row) == {'id','target','max_cell_size'} and row['id'] == 'mesh_'+row['target']
                and row['max_cell_size'].get('unit') == 'um'
                and type(row['max_cell_size'].get('value')) in (int,float)
                and math.isfinite(row['max_cell_size']['value']) and row['max_cell_size']['value'] > 0,
                'Union supports only the fixed explicit RFIC volume-length mesh policy')
    boxes = []
    for binding in meta['finite_volume_material_policy']['objects']:
        if binding['role'] == 'domain':
            continue
        n = nodes[binding['node_id']]
        require(len(n['material_slots']) == 1, 'Union source material slot is ambiguous')
        material = n['material_slots'][0]['material_id']
        require(n['id'] in mesh, 'Union source mesh policy is missing')
        boxes.append({**binding, 'bounds_um': _bounds(n, frames), 'source_material_id': material,
                      'material_definition': materials[material], 'mesh_policy': mesh[n['id']]})
    for i, a in enumerate(boxes):
        for b in boxes[i+1:]:
            require(not all(min(a['bounds_um'][k+3], b['bounds_um'][k+3]) > max(a['bounds_um'][k], b['bounds_um'][k]) for k in range(3)),
                    'Union physical source volumes overlap')
    pending = [r for r in boxes if r['role'] == 'background']
    groups = []
    while pending:
        component = [pending.pop(0)]
        changed = True
        while changed:
            changed = False
            for row in list(pending):
                if (row['material_definition'] == component[0]['material_definition']
                        and row['mesh_policy'] == component[0]['mesh_policy']
                        and any(_touch(row['bounds_um'], r['bounds_um']) for r in component)):
                    component.append(row); pending.remove(row); changed = True
        if len(component) > 1:
            component.sort(key=lambda r: list(nodes).index(r['node_id']))
            groups.append({'survivor_node_id': component[0]['node_id'], 'members': component})
    require(groups, 'Opt-in union has no same-material, same-mesh face-connected background group')
    return {'schema': PLAN_SCHEMA, 'realization': REALIZATION, 'candidate_id': meta['canonical_scene']['candidate_id'],
            'units': 'um', 'groups': groups, 'all_physical_boxes': boxes,
            'coordinate_tolerance_um': COORDINATE_TOLERANCE_UM, 'relative_tolerance': RELATIVE_TOLERANCE}


def plan(simir):
    meta = simir.get('metadata', {}).get('rfic60', {})
    value = meta.get('background_union')
    if value is None:
        require(meta.get('finite_volume_material_policy', {}).get('schema') != 'metaclaw.rfic60-finite-volume-material-policy/2',
                'Union v2 material policy lacks its source plan')
        return None
    require(value == derive_plan(simir), 'Union plan differs from complete source geometry/material/mesh')
    require(meta['finite_volume_material_policy']['schema'] == 'metaclaw.rfic60-finite-volume-material-policy/2',
            'Union requires explicit v2 material policy')
    return value


def member_map(value):
    return {r['node_id']: g['survivor_node_id'] for g in value['groups'] for r in g['members']}


def mesh_document(simir):
    value = plan(simir)
    if value is None:
        return simir
    result = deepcopy(simir)
    mapping = member_map(value)
    result['studies'][0]['mesh']['local_refinements'] = [r for r in result['studies'][0]['mesh']['local_refinements']
        if r['target'] not in mapping or mapping[r['target']] == r['target']]
    return result


def cell_complex(boxes, extra_points=()):
    bounds = [finite(b, 6) for b in boxes]
    require(bounds and all(all(b[k] < b[k+3] for k in range(3)) for b in bounds), 'Invalid union bounds')
    axes = [sorted({b[k] for b in bounds} | {b[k+3] for b in bounds} | {p[k] for p in extra_points}) for k in range(3)]
    require(math.prod(len(a)-1 for a in axes) <= MAX_CELLS, 'Union cell proof exceeds its finite cell limit')
    cells = set()
    for cell in product(*(range(len(a)-1) for a in axes)):
        center = [(axes[k][cell[k]]+axes[k][cell[k]+1])/2 for k in range(3)]
        if any(all(b[k] < center[k] < b[k+3] for k in range(3)) for b in bounds):
            cells.add(cell)
    boundary = set()
    for cell in cells:
        for axis in range(3):
            uv = [k for k in range(3) if k != axis]
            for side in (-1, 1):
                other = list(cell); other[axis] += side
                if tuple(other) not in cells:
                    boundary.add((axis, cell[axis]+(side == 1), cell[uv[0]], cell[uv[1]]))
    volume = sum(math.prod(axes[k][c[k]+1]-axes[k][c[k]] for k in range(3)) for c in cells)
    area = 0.
    for axis, _, i, j in boundary:
        u, v = [k for k in range(3) if k != axis]
        area += (axes[u][i+1]-axes[u][i])*(axes[v][j+1]-axes[v][j])
    return axes, cells, boundary, volume, area


def observe_native(hfss, name):
    """Only direct uncached v242 geometry getters; retain all original values."""
    ed = hfss.oeditor
    faces, edges, vertices = [], {}, {}
    for fid in ed.GetFaceIDs(name):
        edge_ids = [str(e) for e in ed.GetEdgeIDsFromFace(int(fid))]
        for eid in edge_ids:
            if eid not in edges:
                vids = [str(v) for v in ed.GetVertexIDsFromEdge(int(eid))]
                edges[eid] = {'vertex_ids': vids, 'length_um': float(ed.GetEdgeLength(int(eid)))}
                for vid in vids:
                    vertices[vid] = [float(v) for v in ed.GetVertexPosition(int(vid))]
        faces.append({'face_id': str(fid), 'edge_ids': edge_ids,
                      'planar_center_um': [float(v) for v in ed.GetFaceCenter(int(fid))],
                      'area_um2': float(ed.GetFaceArea(int(fid)))})
    return {'native_object_name': name, 'native_object_id': int(ed.GetObjectIDByName(name)),
            'faces': faces, 'edges': edges, 'vertices_um': vertices,
            'native_volume_um3': float(ed.GetObjectVolume(name)), 'wrapper_cache_used': False}


def verify_topology(boxes, observed, *, point_membership=None):
    """Prove the complete planar boundary, then every arrangement cell.

    A face's edge graph is a collection of closed loops; odd parity retains
    holes. Native edge lengths exclude arcs sharing the same end vertices.
    No inferred normals or sampled/volume-only substitutes are accepted.
    """
    require(observed.get('wrapper_cache_used') is False, 'Uncached native union topology required')
    vertices = {key: finite(v, 3) for key, v in observed['vertices_um'].items()}
    source_axes = [sorted({b[k] for b in boxes} | {b[k+3] for b in boxes}) for k in range(3)]
    for p in vertices.values():
        for k in range(3):
            closest = min(source_axes[k], key=lambda x: abs(x-p[k]))
            if abs(closest-p[k]) <= COORDINATE_TOLERANCE_UM:
                p[k] = closest
    axes, cells, expected, volume, area = cell_complex(boxes, list(vertices.values()))
    edges = observed['edges']; incidence = Counter(); covered = set(); face_ids = set(); edge_faces = defaultdict(list)
    require(edges and observed['faces'] and vertices, 'Native union topology is empty')
    endpoints = set()
    for eid, edge in edges.items():
        vids = edge['vertex_ids']
        require(len(vids) == 2 and len(set(vids)) == 2 and all(v in vertices for v in vids), 'Native union edge is not a finite straight segment')
        a, b = [vertices[v] for v in vids]
        diffs = [abs(a[k]-b[k]) for k in range(3)]
        require(sum(d > 0 for d in diffs) == 1 and math.isfinite(edge['length_um'])
                and abs(edge['length_um']-sum(diffs)) <= COORDINATE_TOLERANCE_UM, 'Native union curved or non-axis edge')
        key = tuple(sorted((tuple(a), tuple(b))))
        require(key not in endpoints, 'Duplicate native union geometric edges'); endpoints.add(key)
    require(set(vertices) == {v for e in edges.values() for v in e['vertex_ids']}, 'Unreferenced native union vertex')
    for face in observed['faces']:
        require(face['face_id'] not in face_ids, 'Duplicate native union face'); face_ids.add(face['face_id'])
        ids = face['edge_ids']
        require(ids and len(ids) == len(set(ids)) and all(e in edges for e in ids), 'Invalid native face edge roster')
        incidence.update(ids); degree = Counter(v for e in ids for v in edges[e]['vertex_ids'])
        for eid in ids:
            edge_faces[eid].append(face['face_id'])
        require(all(n == 2 for n in degree.values()), 'Native face loops are open or nonmanifold')
        points = [vertices[v] for v in degree]
        constant = [k for k in range(3) if len({p[k] for p in points}) == 1]
        require(len(constant) == 1, 'Native union face is nonplanar or degenerate')
        axis = constant[0]; plane = points[0][axis]; uv = [k for k in range(3) if k != axis]
        center = finite(face['planar_center_um'], 3)
        require(abs(center[axis]-plane) <= COORDINATE_TOLERANCE_UM, 'Native face planarity getter differs')
        face_area = 0.
        for i, j in product(range(len(axes[uv[0]])-1), range(len(axes[uv[1]])-1)):
            x = (axes[uv[0]][i]+axes[uv[0]][i+1])/2; y = (axes[uv[1]][j]+axes[uv[1]][j+1])/2
            crossings = 0
            for eid in ids:
                a, b = [vertices[v] for v in edges[eid]['vertex_ids']]
                if (a[uv[1]] > y) != (b[uv[1]] > y) and a[uv[0]] > x:
                    crossings += 1
            if crossings % 2:
                cell = (axis, axes[axis].index(plane), i, j)
                require(cell not in covered, 'Duplicate/overlapping native union face region')
                covered.add(cell)
                face_area += (axes[uv[0]][i+1]-axes[uv[0]][i])*(axes[uv[1]][j+1]-axes[uv[1]][j])
        require(face_area > 0 and math.isfinite(face['area_um2']) and abs(face_area-face['area_um2']) <= RELATIVE_TOLERANCE*face_area,
                'Native face area differs from its complete straight-edge region')
    require(set(incidence) == set(edges) and all(n == 2 for n in incidence.values()), 'Native union boundary is not a closed two-face manifold')
    for vertex in vertices:
        adjacent = defaultdict(set)
        for eid, edge in edges.items():
            if vertex in edge['vertex_ids']:
                a,b = edge_faces[eid]; adjacent[a].add(b); adjacent[b].add(a)
        visited = set(); pending = [next(iter(adjacent))]
        while pending:
            face = pending.pop()
            if face not in visited:
                visited.add(face); pending.extend(adjacent[face]-visited)
        require(visited == set(adjacent), 'Native union vertex has disconnected nonmanifold face fans')
    require(covered == expected, 'Native complete boundary differs from exact source union/exclusions/contact faces')
    require(math.isfinite(observed['native_volume_um3']) and abs(observed['native_volume_um3']-volume) <= RELATIVE_TOLERANCE*volume,
            'Native union volume differs')
    roster = []
    retained = observed.get('cell_membership')
    for index, cell in enumerate(product(*(range(len(a)-1) for a in axes))):
        center = [(axes[k][cell[k]]+axes[k][cell[k]+1])/2 for k in range(3)]
        expected_inside = cell in cells
        if point_membership is not None:
            actual = point_membership(center)
        else:
            require(isinstance(retained, list) and index < len(retained) and retained[index].get('point_um') == center,
                    'Complete native arrangement-cell membership readback required')
            actual = retained[index].get('inside')
        require(type(actual) is bool and actual == expected_inside, 'Native union arrangement-cell occupancy differs')
        roster.append({'point_um': center, 'inside': actual})
    if point_membership is None:
        require(len(retained) == len(roster), 'Extra native union cell observations')
    return {'verified': True, 'boundary_cells': len(expected), 'arrangement_cells': len(roster),
            'volume_um3': volume, 'surface_area_um2': area, 'cell_membership': roster}


def verify_native(hfss, simir, prior, *, phase):
    value = plan(simir)
    require(value is not None and prior['plan'] == value, 'Bound union construction provenance required')
    ed = hfss.oeditor; records = []
    require(ed.GetModelUnits() == 'um', 'Native union readback requires explicit micrometre units')
    solids = set(ed.GetObjectsInGroup('Solids'))
    solid_inventory = {name:int(ed.GetObjectIDByName(name)) for name in sorted(solids)}
    if 'native_solid_inventory' in prior:
        require(solid_inventory == prior['native_solid_inventory'], 'Reopened union complete solid inventory changed')
    for group, original in zip(value['groups'], prior['groups'], strict=True):
        name = original['survivor_name']
        require(name in solids and not solids.intersection(original['consumed_names']), 'Union survivor/consumed native roster differs')
        require(original['survivor_node_id'] == group['survivor_node_id'], 'Union survivor binding differs')
        observed = observe_native(hfss, name)
        require(observed['native_object_id'] == original['survivor_id'], 'Union native survivor identity changed')
        def inside(point):
            args = ['NAME:Parameters']
            for key, v in zip(('XPosition:=','YPosition:=','ZPosition:='), point):
                args.extend((key, format(v, '.17g')+'um'))
            return name in list(ed.GetBodyNamesByPosition(args))
        proof = verify_topology([r['bounds_um'] for r in group['members']], observed, point_membership=inside)
        observed['cell_membership'] = proof['cell_membership']
        records.append({**original, 'topology': observed, 'proof': proof})
    result = {'schema': READBACK_SCHEMA, 'phase': phase, 'candidate_id': value['candidate_id'],
              'plan': value, 'groups': records, 'verified': True, 'wrapper_cache_used': False,
              'native_solid_inventory':solid_inventory}
    verify_retained(simir, result)
    return result


def verify_retained(simir, record):
    """Recheck raw topology/provenance without native calls or optimistic flags."""
    value = plan(simir)
    require(isinstance(record, dict) and record.get('schema') == READBACK_SCHEMA and record.get('plan') == value and record.get('verified') is True
            and record.get('wrapper_cache_used') is False and record.get('candidate_id') == value['candidate_id'], 'Original union readback missing or unbound')
    require(len(record['groups']) == len(value['groups']), 'Incomplete union group evidence')
    inventory = record.get('native_solid_inventory',{})
    expected_count = len(simir['metadata']['rfic60']['finite_volume_material_policy']['objects']) - sum(len(g['members'])-1 for g in value['groups'])
    require(isinstance(inventory,dict) and len(inventory) == expected_count
            and all(isinstance(k,str) and k and type(v) is int and v > 0 for k,v in inventory.items())
            and len(set(inventory.values())) == len(inventory), 'Complete union native solid inventory required')
    original_ids = set(); names = set()
    for group, row in zip(value['groups'], record['groups'], strict=True):
        require(row['survivor_node_id'] == group['survivor_node_id'] and isinstance(row['survivor_name'], str)
                and row['survivor_name'] and type(row['survivor_id']) is int and row['survivor_id'] > 0, 'Union survivor identity missing')
        expected = [r['node_id'] for r in group['members']]
        origins = row['original_members']
        require([r['node_id'] for r in origins] == expected, 'Union consumed-node provenance incomplete')
        for origin in origins:
            require(type(origin['native_id']) is int and origin['native_id'] > 0 and origin['native_id'] not in original_ids
                    and origin['native_name'] not in names, 'Duplicate union original native identity')
            original_ids.add(origin['native_id']); names.add(origin['native_name'])
        require(origins[0]['native_name'] == row['survivor_name'] and origins[0]['native_id'] == row['survivor_id'], 'First source union member must survive with unchanged identity')
        require(row['consumed_names'] == [r['native_name'] for r in origins[1:]], 'Union consumed names differ')
        require(inventory.get(row['survivor_name']) == row['survivor_id'] and not set(row['consumed_names']).intersection(inventory),
                'Union surviving/consumed inventory differs')
        require(row['topology']['native_object_name'] == row['survivor_name'] and row['topology']['native_object_id'] == row['survivor_id'], 'Union topology identity differs')
        proof = verify_topology([r['bounds_um'] for r in group['members']], row['topology'])
        require(proof == row['proof'], 'Union proof summary differs from raw boundary/cell evidence')
    return value


def verify_mesh_evidence(simir, construction, reopened=None):
    """Bind unchanged restrictions to native/saved/fresh-reopened survivor IDs.

    Native MeshSetup exposes assignment IDs; literal property proof is the
    retained serialized project, whose exact bytes the canonical reopen owns.
    This does not pretend the assignment-only native getter returned settings.
    """
    plan(simir)
    refinements = mesh_document(simir)['studies'][0]['mesh']['local_refinements']
    expected = {r['id']: r for r in refinements}
    materials = {r['node_id']: r for r in construction['rfic60_finite_volume_materials']['objects']}
    def roster(rows):
        require(isinstance(rows,list) and all(isinstance(r,dict) and 'name' in r for r in rows), 'Union mesh record malformed')
        result = {r['name']:r for r in rows}
        require(len(result) == len(rows) and set(result) == set(expected), 'Union surviving mesh roster differs')
        return result
    applied = roster(construction.get('mesh_refinements'))
    native = roster(construction.get('native_mesh_readback',{}).get('operations'))
    saved_record = construction.get('saved_mesh_verification',{})
    require(saved_record.get('verified') is True, 'Union saved mesh property proof required')
    saved = roster(saved_record.get('operations'))
    fresh = roster(reopened.get('mesh',{}).get('operations')) if reopened is not None else None
    if fresh is not None:
        require(reopened['mesh'].get('verified') is True, 'Union fresh native mesh proof required')
    def length(value, expected_value):
        m = re.fullmatch(r'([0-9.eE+\-]+)\s*um', str(value))
        return bool(m and math.isfinite(float(m[1])) and math.isclose(float(m[1]), expected_value, rel_tol=1e-12, abs_tol=0))
    for name, source in expected.items():
        material = materials[source['target']]; body = material['native_object_name']; identity = str(material['native_object_id'])
        row = applied[name]; n = native[name]; s = saved[name]
        require(row.get('target_node') == source['target'] and row.get('assignment_names') == [body]
                and row.get('inside_selection') is True and row.get('maximum_elements') is None
                and row.get('requires_pre_union_named_selection') is False and row.get('named_selection') is None
                and length(row.get('maximum_length'),source['max_cell_size']['value']), 'Union applied mesh restriction differs')
        require(n.get('assignment_names') == [body] and n.get('native_assignment_id_tokens') == [identity]
                and n.get('expected_assignment_id_tokens') == [identity] and n.get('maximum_elements') is None
                and n.get('element_ceiling_disabled') is True and n.get('verified_after_boolean_union') is True
                and length(n.get('maximum_length'),source['max_cell_size']['value']), 'Union native mesh target/restriction differs')
        props = s.get('saved_props',{})
        require(s.get('verified') is True and all(props.get(k) == v for k,v in {'Type':'LengthBased','Enabled':'true',
                'RefineInside':'true','RestrictElem':'false','NumMaxElem':'1000','RestrictLength':'true'}.items())
                and props.get('Objects') == [identity] and 'Faces' not in props and 'Edges' not in props
                and length(props.get('MaxLength'),source['max_cell_size']['value']), 'Union saved mesh property/target differs')
        if fresh is not None:
            require(fresh[name].get('target_names') == [body] and fresh[name].get('native_assignment_id_tokens') == [identity]
                    and fresh[name].get('fresh_target_id_tokens') == [identity], 'Union reopened native mesh target differs')
    return {'verified':True,'surviving_mesh_targets':len(expected),'restrictions_weakened':False,
            'properties_from':'original_saved_native_project','fresh_assignment_readback':fresh is not None}


def construct(hfss, simir, objects, backend, native_assigner, native_material_registry):
    value = plan(simir)
    require(value is not None, 'Explicit union plan required')
    records = []; expected_inventory = set(hfss.oeditor.GetObjectsInGroup('Solids'))
    for group in value['groups']:
        origins = []
        for member in group['members']:
            names = backend.assignment_names(objects[member['node_id']])
            require(len(names) == 1, 'Union original is not one solid')
            origins.append({'node_id': member['node_id'], 'native_name': names[0],
                            'native_id': int(hfss.oeditor.GetObjectIDByName(names[0]))})
        names = [r['native_name'] for r in origins]
        require(hfss.modeler.unite(names, purge=False, keep_originals=False) not in (False, None), 'Native Unite failed')
        expected_inventory.difference_update(names[1:])
        require(set(hfss.oeditor.GetObjectsInGroup('Solids')) == expected_inventory, 'Native Unite consumed/created unexpected solids')
        survivor = names[0]
        material_id = group['members'][0]['source_material_id']
        require(native_assigner(hfss, hfss.modeler[survivor], native_material_registry[material_id]['native_name']) is True,
                'Explicit finite-volume survivor material assignment failed')
        for member in group['members']:
            objects[member['node_id']] = hfss.modeler[survivor]
        records.append({'survivor_node_id': group['survivor_node_id'], 'survivor_name': survivor,
                        'survivor_id': int(hfss.oeditor.GetObjectIDByName(survivor)), 'original_members': origins,
                        'consumed_names': names[1:]})
    return verify_native(hfss, simir, {'plan': value, 'groups': records}, phase='construction')
