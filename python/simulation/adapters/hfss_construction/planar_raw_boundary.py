"""Certify complete serialized native LINE boundaries against source polygons.

No CAD import, healing, sampling, or export-declared tolerance is used. This
pure geometry proof never grants readiness. Native lifecycle and source-role
acceptance belong to the caller. Endpoint contractions require explicit opt-in.
"""
from bisect import bisect_left, bisect_right
from decimal import Decimal, localcontext
from . import planar_step as s, planar_native as n

SCHEMA = 'metaclaw.raw-native-planar-boundary/1'
_ALLOWED = set('''NAMED_UNIT PLANE_ANGLE_UNIT SI_UNIT PLANE_ANGLE_MEASURE_WITH_UNIT
PLANE_ANGLE_MEASURE CONVERSION_BASED_UNIT DIMENSIONAL_EXPONENTS SOLID_ANGLE_UNIT
LENGTH_UNIT UNCERTAINTY_MEASURE_WITH_UNIT LENGTH_MEASURE GEOMETRIC_REPRESENTATION_CONTEXT
GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT GLOBAL_UNIT_ASSIGNED_CONTEXT REPRESENTATION_CONTEXT
CARTESIAN_POINT DIRECTION AXIS2_PLACEMENT_3D PLANE VERTEX_POINT VECTOR LINE EDGE_CURVE
ORIENTED_EDGE EDGE_LOOP FACE_BOUND FACE_OUTER_BOUND ADVANCED_FACE OPEN_SHELL
SHELL_BASED_SURFACE_MODEL COLOUR_RGB FILL_AREA_STYLE_COLOUR FILL_AREA_STYLE
SURFACE_STYLE_FILL_AREA SURFACE_SIDE_STYLE SURFACE_STYLE_USAGE PRESENTATION_STYLE_ASSIGNMENT
STYLED_ITEM REAL_REPRESENTATION_ITEM ID_ATTRIBUTE SHAPE_ASPECT GEOMETRIC_ITEM_SPECIFIC_USAGE
PROPERTY_DEFINITION REPRESENTATION PROPERTY_DEFINITION_REPRESENTATION GENERAL_PROPERTY
GENERAL_PROPERTY_ASSOCIATION DESCRIPTIVE_REPRESENTATION_ITEM INTEGER_REPRESENTATION_ITEM
SHAPE_REPRESENTATION MANIFOLD_SURFACE_SHAPE_REPRESENTATION SHAPE_REPRESENTATION_RELATIONSHIP
MAPPED_ITEM REPRESENTATION_MAP APPLICATION_CONTEXT APPLICATION_PROTOCOL_DEFINITION
PRODUCT_CONTEXT PRODUCT_DEFINITION_CONTEXT PRODUCT PRODUCT_RELATED_PRODUCT_CATEGORY
PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE PRODUCT_DEFINITION PRODUCT_DEFINITION_SHAPE
SHAPE_DEFINITION_REPRESENTATION DRAUGHTING_MODEL
MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION'''.split())


def certify(plan, raw, *, name, allow_contractions=False):
    with localcontext() as context:
        context.prec = 80
        return _certify(plan, raw, name, allow_contractions)


def _certify(plan, raw, name, allow_contractions):
    require = s._require
    require(type(allow_contractions) is bool, 'explicit contraction policy required')
    n._name(name)
    require(isinstance(raw, bytes) and 0 < len(raw) <= 2 * 1024 * 1024, 'bounded native STEP bytes required')
    require(plan['model_unit'] == 'mm' and plan['face_normal'] == [0, 0, 1], 'original mm/+Z planar source required')
    loops = plan.get('loops')
    require(isinstance(loops, list) and 1 <= len(loops) <= 8
            and all(isinstance(loop, dict) and isinstance(loop.get('points_model_decimal'), list) for loop in loops)
            and sum(len(loop['points_model_decimal']) for loop in loops) <= 2000,
            'bounded native polygon scope exceeded')
    # Reuse the existing source-plan validity contract. Its input binding is
    # established by construction preparation; this is not a corpus audit.
    expected = n._plan(plan)
    source = expected['points']; tolerance = expected['tolerance']
    require(len(source) <= 2000 and len(expected['rings']) <= 8, 'bounded native polygon scope exceeded')
    entities = s._entities(raw)
    require(all(ref.number in entities for value in entities.values() for ref in s._references(value)), 'dangling STEP reference')
    names = {kind for value in entities.values() for kind in s._call_names(value)}
    require(names <= _ALLOWED, 'unsupported native curve, transform, or representation')
    calls = lambda kind: [(s.Ref(k), v) for k, v in entities.items() if isinstance(v, s.Call) and v.name == kind]
    def one(kind):
        values = calls(kind); require(len(values) == 1, 'exactly one native ' + kind + ' required')
        return values[0]
    _, root = one('SHAPE_DEFINITION_REPRESENTATION')
    definition, shape_ref = s._call(root, 'SHAPE_DEFINITION_REPRESENTATION', 2)
    _, _, product_definition = s._call(s._ref(definition, entities), 'PRODUCT_DEFINITION_SHAPE', 3)
    _, _, formation_ref, _ = s._call(s._ref(product_definition, entities), 'PRODUCT_DEFINITION', 4)
    _, _, product_ref, _ = s._call(s._ref(formation_ref, entities), 'PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE', 4)
    s._call(s._ref(product_ref, entities), 'PRODUCT', 4)
    require(all(len(calls(kind)) == 1 for kind in ('PRODUCT_DEFINITION_SHAPE', 'PRODUCT_DEFINITION',
            'PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE', 'PRODUCT')), 'extra product identity')
    actual_name, items, context = s._call(s._ref(shape_ref, entities), 'SHAPE_REPRESENTATION', 3)
    require(actual_name == name and len(items) == 1 and s._axis(items[0], entities) == (0, 0, 0), 'native identity placement differs')
    require(len(calls('SHAPE_REPRESENTATION')) == 1, 'extra active native shape')
    _, relationship = one('SHAPE_REPRESENTATION_RELATIONSHIP')
    _, _, rel_source, rel_target = s._call(relationship, 'SHAPE_REPRESENTATION_RELATIONSHIP', 4)
    surface_ref, surface = one('MANIFOLD_SURFACE_SHAPE_REPRESENTATION')
    surface_name, surfaces, surface_context = s._call(surface, 'MANIFOLD_SURFACE_SHAPE_REPRESENTATION', 3)
    require(rel_source == shape_ref and rel_target == surface_ref and surface_name == name
            and surface_context == context and len(surfaces) == 1, 'surface mapping differs')
    units = s._unit_context(context, entities)
    require(units['metres_per_source_unit'] == Decimal('.001'), 'native export is not millimetres')
    map_ref, representation_map = one('REPRESENTATION_MAP'); _, mapped = one('MAPPED_ITEM')
    origin, mapped_shape = s._call(representation_map, 'REPRESENTATION_MAP', 2)
    _, mapped_ref, target = s._call(mapped, 'MAPPED_ITEM', 3)
    require(mapped_ref == map_ref and mapped_shape == shape_ref
            and s._axis(origin, entities) == s._axis(target, entities) == (0, 0, 0), 'nonidentity presentation placement')
    _, shells = s._call(s._ref(surfaces[0], entities), 'SHELL_BASED_SURFACE_MODEL', 2)
    require(len(shells) == len(calls('SHELL_BASED_SURFACE_MODEL')) == len(calls('OPEN_SHELL')) == 1, 'extra native shell')
    _, faces = s._call(s._ref(shells[0], entities), 'OPEN_SHELL', 2)
    require(len(faces) == len(calls('ADVANCED_FACE')) == 1, 'extra native face')
    _, bounds, plane_ref, face_sense = s._call(s._ref(faces[0], entities), 'ADVANCED_FACE', 4)
    require(len(bounds) == len(expected['rings']) and face_sense == s.Enum('T') and len(calls('PLANE')) == 1, 'native face orientation or loop count differs')
    plane_origin = s._axis(s._call(s._ref(plane_ref, entities), 'PLANE', 2)[1], entities)
    require(plane_origin[2] == source[0][2], 'native plane moved')
    require(len(calls('EDGE_LOOP')) == len(calls('FACE_BOUND')) + len(calls('FACE_OUTER_BOUND')) == len(bounds), 'extra native boundary')
    edges = {}; vertices = {}; lengths = {}; residuals = {}; oriented_loops = []; kinds = []
    visited_oriented = set(); visited_lines = set()
    for boundary_ref in bounds:
        bound = s._ref(boundary_ref, entities)
        require(isinstance(bound, s.Call) and bound.name in {'FACE_BOUND', 'FACE_OUTER_BOUND'}, 'unsupported native bound')
        _, loop_ref, bound_sense = s._call(bound, bound.name, 3)
        require(bound_sense in {s.Enum('T'), s.Enum('F')}, 'missing native bound sense')
        _, edge_refs = s._call(s._ref(loop_ref, entities), 'EDGE_LOOP', 2)
        require(len(edge_refs) >= 3, 'degenerate native boundary')
        ordered = []
        for ref in edge_refs:
            require(ref.number not in visited_oriented, 'reused oriented edge'); visited_oriented.add(ref.number)
            _, start, end, edge_ref, edge_sense = s._call(s._ref(ref, entities), 'ORIENTED_EDGE', 5)
            require(start == end == s.Enum('*') and edge_sense in {s.Enum('T'), s.Enum('F')}, 'missing native edge sense')
            _, a_ref, b_ref, line_ref, line_sense = s._call(s._ref(edge_ref, entities), 'EDGE_CURVE', 5)
            require(edge_ref.number not in edges and line_ref.number not in visited_lines, 'reused native segment')
            visited_lines.add(line_ref.number)
            pair = []
            for vref in (a_ref, b_ref):
                vertex = s._point(s._call(s._ref(vref, entities), 'VERTEX_POINT', 2)[1], entities)
                require(vertex[2] == source[0][2], 'native vertex leaves source plane')
                vertices[vref.number] = vertex; pair.append(vref.number)
            a, b = (vertices[v] for v in pair)
            origin, direction = s._line(line_ref, entities, 3)
            require(origin[2] == source[0][2] and direction[2] == 0, 'analytic line leaves source plane')
            signed = sum((y-x)*v for x, y, v in zip(a, b, direction))
            require((line_sense == s.Enum('T') and signed > 0) or (line_sense == s.Enum('F') and signed < 0), 'analytic line sense disagrees')
            edges[edge_ref.number] = pair
            lengths[edge_ref.number] = sum((x-y)**2 for x, y in zip(a, b)).sqrt()
            residuals[edge_ref.number] = max(s._distance_to_line(v, origin, direction) for v in (a, b))
            ordered.append(pair if edge_sense == s.Enum('T') else list(reversed(pair)))
        require(all(a[1] == b[0] for a, b in zip(ordered, ordered[1:] + ordered[:1])), 'native boundary is not topologically closed')
        loop = [p[0] for p in ordered]
        oriented_loops.append(loop if bound_sense == s.Enum('T') else list(reversed(loop))); kinds.append(bound.name)
    count = len(edges)
    require(all(len(calls(kind)) == count for kind in ('ORIENTED_EDGE', 'EDGE_CURVE', 'VERTEX_POINT', 'LINE', 'VECTOR')), 'extra or missing native geometry')
    require(len(vertices) == count and count <= len(source) and (allow_contractions or count == len(source)), 'native vertex contraction is not authorized')
    ordered_source = sorted((p[0], i) for i, p in enumerate(source)); xs = [x for x, _ in ordered_source]
    mapping = {}; used = set()
    for vertex, point in vertices.items():
        matches = [i for _, i in ordered_source[bisect_left(xs, point[0]-tolerance):bisect_right(xs, point[0]+tolerance)]
                   if sum((a-b)**2 for a, b in zip(point, source[i])).sqrt() <= tolerance]
        require(len(matches) == 1 and matches[0] not in used, 'native endpoint does not uniquely match source')
        mapping[vertex] = matches[0]; used.add(matches[0])
    records, components, chains = n._contracted_boundary(expected, edges, vertices, lengths, mapping)
    native_rings = [[vertices[v] for v in loop] for loop in oriented_loops]
    native_outer, native_areas, _ = s._topology(native_rings)
    explicit_outer = [i for i, kind in enumerate(kinds) if kind == 'FACE_OUTER_BOUND']
    require(not explicit_outer or explicit_outer == [native_outer], 'native outer label contradicts containment')
    offset = 0; source_loops = []
    for ring in expected['rings']:
        source_loops.append([i for i in range(offset, offset+len(ring)) if i in used]); offset += len(ring)
    matched_loops = set()
    for loop_index, loop in enumerate(oriented_loops):
        indices = [mapping[v] for v in loop]
        matches = [i for i, expected_loop in enumerate(source_loops) if set(expected_loop) == set(indices)]
        require(len(matches) == 1 and matches[0] not in matched_loops, 'native hole identity differs')
        source_loop = matches[0]; matched_loops.add(source_loop); expected_loop = source_loops[source_loop]
        start = expected_loop.index(indices[0])
        require(indices == expected_loop[start:] + expected_loop[:start], 'native oriented loop reverses or reorders source')
        require((loop_index == native_outer) == (source_loop == expected['outer']), 'native outer/hole role differs')
    maximum = Decimal(0)
    for record in records:
        # Linear monotone source-chain coverage + projection of the complete
        # straight segment gives both directed Hausdorff bounds, in one budget.
        deviation = Decimal(record['source_chain_to_endpoint_chord_hausdorff_bound']) + residuals[record['edge_id']]
        require(deviation <= tolerance, 'complete analytic segment exceeds original source budget')
        record['whole_analytic_segment_deviation_bound_mm'] = str(deviation)
        record['endpoint_to_analytic_line_residual_mm'] = str(residuals[record['edge_id']])
        maximum = max(maximum, deviation)
    bounds = [min(p[i] for p in vertices.values()) for i in range(3)] + [max(p[i] for p in vertices.values()) for i in range(3)]
    return {'schema': SCHEMA, 'verified': True, 'assignment': name, 'model_unit': 'mm',
        'source_position_budget_mm': str(tolerance), 'maximum_whole_boundary_deviation_bound_mm': str(maximum),
        'source_vertex_count': len(source), 'native_vertex_count': len(vertices), 'hole_count': len(native_rings)-1,
        'removed_source_indices': chains['removed_source_indices'], 'allow_contractions': allow_contractions,
        'source_vertex_roster_preserved': not chains['removed_source_indices'], 'all_source_edges_accounted_for_once': True,
        'native_curve_type_verified': True, 'continuous_edge_shape_verified': True, 'native_face_orientation_verified': True,
        'native_endpoint_bounds_mm': [str(x) for x in bounds], 'edges': records,
        'native_export_declared_uncertainty_mm': str(units['uncertainty']), 'export_uncertainty_used_for_acceptance': False,
        'positional_tolerance_increased': False, 'CAD_import_or_healing_used': False, 'sampling_used': False,
        'native_admission_granted': False, 'readiness_granted': False}
