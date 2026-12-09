"""Hash-bound planar STEP polygon extraction; no IO, native APIs or healing.

This deliberately narrow reader covers one explicit surface representation,
one constant-Z planar face, and straight continuous loops. It preserves decimal
vertices and source tolerance. A valid plan is not native geometry verification.
"""
from __future__ import annotations

from collections import namedtuple
from decimal import Decimal, DecimalException, localcontext
import hashlib
import re

from . import planar_protocol

SCHEMA = planar_protocol.PLAN_SCHEMA
MAX_INTERSECTION_PAIRS = 1000000
Call = namedtuple("Call", "name args")
Ref = namedtuple("Ref", "number")
Enum = namedtuple("Enum", "name")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_TOKEN = re.compile(r"\s+|#[0-9]+|'(?:[^']|'')*'|\.[A-Z0-9_]+\.|" + _NUMBER + r"|[A-Z_][A-Z0-9_]*|[(),*$]")
_METRES = {"m": "1", "meter": "1", "cm": ".01", "mm": ".001", "um": ".000001", "nm": ".000000001"}
_PREFIX = {None: "1", "MILLI": ".001", "CENTI": ".01", "MICRO": ".000001", "NANO": ".000000001"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _statements(text):
    """Separate statements while preserving quoted strings and removing comments."""
    result, current, index, quoted = [], [], 0, False
    while index < len(text):
        char = text[index]
        if char == "'":
            current.append(char)
            if quoted and index + 1 < len(text) and text[index + 1] == "'":
                current.append("'"); index += 2; continue
            quoted = not quoted
        elif not quoted and text.startswith("/*", index):
            end = text.find("*/", index + 2)
            _require(end >= 0, "Unclosed STEP comment")
            current.append(" "); index = end + 2; continue
        elif not quoted and char == ";":
            result.append("".join(current).strip()); current = []
        else:
            current.append(char)
        index += 1
    _require(not quoted and not "".join(current).strip(), "Unclosed STEP string or statement")
    return result


class _Parser:
    def __init__(self, raw):
        self.tokens, offset = [], 0
        for match in _TOKEN.finditer(raw):
            _require(match.start() == offset, "Unsupported STEP token")
            if not match.group().isspace(): self.tokens.append(match.group())
            offset = match.end()
        _require(offset == len(raw), "Unsupported STEP token suffix")
        self.index = 0

    def take(self):
        _require(self.index < len(self.tokens), "Truncated STEP expression")
        token = self.tokens[self.index]; self.index += 1
        return token

    def value(self, depth=0):
        _require(depth <= 64, "STEP argument nesting exceeds bounded scope")
        token = self.take()
        if token == "(":
            values = []
            while self.tokens[self.index] != ")":
                values.append(self.value(depth + 1))
                if self.tokens[self.index] == ",": self.index += 1
                elif self.tokens[self.index] != ")":
                    _require(isinstance(values[-1], Call), "Missing STEP argument separator")
            self.index += 1
            return tuple(values)
        if token.startswith("#"): return Ref(int(token[1:]))
        if token.startswith("'"): return token[1:-1].replace("''", "'")
        if token.startswith(".") and token.endswith(".") and re.fullmatch(_NUMBER, token) is None: return Enum(token[1:-1])
        if token in {"*", "$"}: return Enum(token)
        if re.fullmatch(_NUMBER, token):
            value = Decimal(token)
            _require(value.is_finite(), "Nonfinite STEP number")
            _require(len(value.as_tuple().digits) <= 40 and -40 <= value.as_tuple().exponent <= 40, "STEP number exceeds exact-decimal planning scope")
            return value
        _require(re.fullmatch("[A-Z_][A-Z0-9_]*", token) is not None and self.tokens[self.index] == "(", "Unsupported STEP value")
        args = self.value(depth + 1)
        return Call(token, args)


def _entities(data):
    _require(isinstance(data, bytes) and 0 < len(data) <= 32 * 1024 * 1024, "Bounded immutable STEP bytes required")
    statements = _statements(data.decode("ascii"))
    _require(statements[0] == "ISO-10303-21" and statements[-1] == "END-ISO-10303-21", "STEP container is incomplete")
    _require(statements.count("DATA") == 1, "Exactly one explicit STEP data section is supported")
    start = statements.index("DATA") + 1
    end = statements.index("ENDSEC", start)
    _require(end == len(statements) - 2, "Trailing STEP sections are unsupported")
    result = {}
    for statement in statements[start:end]:
        match = re.fullmatch(r"#(\d+)\s*=\s*(.*)", statement, re.S)
        _require(match is not None and int(match[1]) not in result, "Malformed or duplicate STEP entity")
        parser = _Parser(match[2].strip())
        try: value = parser.value()
        except IndexError as exc: raise ValueError("Truncated STEP arguments") from exc
        _require(parser.index == len(parser.tokens), "Trailing STEP entity tokens")
        result[int(match[1])] = value
    _require(0 < len(result) <= 200000, "STEP entity count outside supported bounds")
    return result


def _call(value, kind, count=None):
    _require(isinstance(value, Call) and value.name == kind, "Expected STEP " + kind)
    _require(count is None or len(value.args) == count, "Unexpected arguments for " + kind)
    return value.args


def _parts(value):
    _require(isinstance(value, tuple) and not isinstance(value, (Call, Ref, Enum)), "Expected complex STEP entity")
    _require(all(isinstance(part, Call) for part in value) and len({p.name for p in value}) == len(value), "Ambiguous complex STEP entity")
    return {part.name: part.args for part in value}


def _ref(value, entities):
    _require(isinstance(value, Ref) and value.number in entities, "Missing STEP entity reference")
    return entities[value.number]


def _seq(value):
    _require(isinstance(value, tuple) and not isinstance(value, (Call, Ref, Enum)), "Expected STEP aggregate")
    return value


def _call_names(value):
    if isinstance(value, Call):
        yield value.name
        for argument in value.args: yield from _call_names(argument)
    elif isinstance(value, tuple) and not isinstance(value, (Ref, Enum)):
        for argument in value: yield from _call_names(argument)


def _references(value):
    if isinstance(value, Ref): yield value
    elif isinstance(value, Call):
        for argument in value.args: yield from _references(argument)
    elif isinstance(value, tuple) and not isinstance(value, Enum):
        for argument in value: yield from _references(argument)


def _product_chain(shape_ref, entities):
    _, _, definition_ref = _call(_ref(shape_ref, entities), "PRODUCT_DEFINITION_SHAPE", 3)
    _, _, formation_ref, context_ref = _call(_ref(definition_ref, entities), "PRODUCT_DEFINITION", 4)
    _, _, product_ref = _call(_ref(formation_ref, entities), "PRODUCT_DEFINITION_FORMATION", 3)
    _, application_ref, _ = _call(_ref(context_ref, entities), "PRODUCT_DEFINITION_CONTEXT", 3)
    _call(_ref(application_ref, entities), "APPLICATION_CONTEXT", 1)
    _, _, _, contexts = _call(_ref(product_ref, entities), "PRODUCT", 4)
    _require(bool(_seq(contexts)), "Product context is absent")
    for ref in contexts:
        _, application, _ = _call(_ref(ref, entities), "PRODUCT_CONTEXT", 3)
        _require(application == application_ref, "Product/application context differs")
    return {"product_definition_shape_entity_id": shape_ref.number, "product_definition_entity_id": definition_ref.number,
            "product_formation_entity_id": formation_ref.number, "product_entity_id": product_ref.number,
            "application_context_entity_id": application_ref.number}


def _xyz(value, dimensions=3):
    values = _seq(value)
    _require(len(values) == dimensions and all(isinstance(v, Decimal) and v.is_finite() for v in values), "Invalid STEP coordinate")
    return values


def _point(reference, entities, dimensions=3):
    return _xyz(_call(_ref(reference, entities), "CARTESIAN_POINT", 2)[1], dimensions)


def _axis(reference, entities):
    _, origin, normal, direction = _call(_ref(reference, entities), "AXIS2_PLACEMENT_3D", 4)
    normal = _xyz(_call(_ref(normal, entities), "DIRECTION", 2)[1])
    direction = _xyz(_call(_ref(direction, entities), "DIRECTION", 2)[1])
    _require(normal == (0, 0, 1) and direction == (1, 0, 0), "Only an explicit canonical XY plane is supported")
    return _point(origin, entities)


def _unit_context(reference, entities):
    parts = _parts(_ref(reference, entities))
    _require(parts.get("GEOMETRIC_REPRESENTATION_CONTEXT") == (Decimal(3),), "Explicit 3D length context required")
    units = _seq(parts["GLOBAL_UNIT_ASSIGNED_CONTEXT"][0])
    length = []
    for ref in units:
        unit = _parts(_ref(ref, entities))
        if "LENGTH_UNIT" in unit: length.append((ref, unit))
    _require(len(length) == 1, "Exactly one active length unit required")
    unit_ref, unit = length[0]
    _require(unit.get("LENGTH_UNIT") == () and unit.get("NAMED_UNIT") == (Enum("*"),), "Unsupported length unit definition")
    prefix, base = unit["SI_UNIT"]
    _require(base == Enum("METRE"), "Only explicit SI metre-based STEP units are supported")
    prefix_name = None if prefix == Enum("$") else prefix.name if isinstance(prefix, Enum) else "unsupported"
    _require(prefix_name in _PREFIX, "Unsupported STEP length prefix")
    uncertainties = _seq(parts["GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT"][0])
    _require(len(uncertainties) == 1, "Exactly one source length uncertainty required")
    quantity, quantity_unit, _, _ = _call(_ref(uncertainties[0], entities), "UNCERTAINTY_MEASURE_WITH_UNIT", 4)
    amount = _call(quantity, "LENGTH_MEASURE", 1)[0]
    _require(quantity_unit == unit_ref and isinstance(amount, Decimal) and amount > 0, "Uncertainty lacks matching positive length binding")
    return {"context_entity_id": reference.number, "unit_entity_id": unit_ref.number,
            "uncertainty_entity_id": uncertainties[0].number, "si_prefix": prefix_name,
            "metres_per_source_unit": Decimal(_PREFIX[prefix_name]), "uncertainty": amount}


def _line(reference, entities, dimensions):
    _, origin, vector = _call(_ref(reference, entities), "LINE", 3)
    _, direction, magnitude = _call(_ref(vector, entities), "VECTOR", 3)
    unit = _xyz(_call(_ref(direction, entities), "DIRECTION", 2)[1], dimensions)
    _require(isinstance(magnitude, Decimal) and magnitude > 0 and any(unit), "Degenerate LINE vector")
    return _point(origin, entities, dimensions), tuple(v * magnitude for v in unit)


def _distance_to_line(point, origin, direction):
    delta = tuple(p - o for p, o in zip(point, origin))
    denom = sum(v * v for v in direction)
    projection = sum(a * b for a, b in zip(delta, direction)) / denom
    return sum((a - projection * b) ** 2 for a, b in zip(delta, direction)).sqrt()


def _orient(a, b, c): return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
def _on(a, b, p): return _orient(a,b,p) == 0 and all(min(a[i],b[i]) <= p[i] <= max(a[i],b[i]) for i in range(2))


def _intersects(a, b, c, d):
    values = (_orient(a,b,c), _orient(a,b,d), _orient(c,d,a), _orient(c,d,b))
    return (values[0]*values[1] < 0 and values[2]*values[3] < 0) or _on(a,b,c) or _on(a,b,d) or _on(c,d,a) or _on(c,d,b)


def _inside(point, ring):
    result = False
    for a, b in zip(ring, ring[1:] + ring[:1]):
        _require(not _on(a, b, point), "Loops touch")
        if (a[1] > point[1]) != (b[1] > point[1]):
            cross = (b[0]-a[0])*(point[1]-a[1])-(point[0]-a[0])*(b[1]-a[1])
            if (cross > 0) == (b[1] > a[1]): result = not result
    return result


def _topology(rings):
    segments, areas = [], []
    for ri, ring in enumerate(rings):
        _require(len(ring) >= 3 and len(set(ring)) == len(ring), "Repeated or insufficient polygon vertices")
        area = sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]+ring[:1])) / 2
        _require(area != 0, "Zero-area polygon")
        areas.append(area)
        for ei, (a,b) in enumerate(zip(ring,ring[1:]+ring[:1])):
            _require(a != b, "Zero-length polygon edge")
            segments.append((min(a[0],b[0]),max(a[0],b[0]),min(a[1],b[1]),max(a[1],b[1]),ri,ei,a,b))
    _require(len(segments) <= 20000, "Polygon edge count outside bounded scope")
    active, pairs = [], 0
    for segment in sorted(segments):
        lo, _, y0, y1, ri, ei, a, b = segment
        active = [old for old in active if old[1] >= lo]
        for _, _, oy0, oy1, rj, ej, c, d in active:
            pairs += 1
            _require(pairs <= MAX_INTERSECTION_PAIRS, "Polygon intersection work exceeds bounded planning scope")
            if oy1 < y0 or y1 < oy0: continue
            adjacent = ri == rj and (ei-ej) % len(rings[ri]) in {1, len(rings[ri])-1}
            if adjacent:
                _require(len(set((a,b)) & set((c,d))) == 1, "Adjacent edges lack one shared endpoint")
                if _orient(a,b,c) == 0 and _orient(a,b,d) == 0:
                    axis = 0 if a[0] != b[0] else 1
                    _require(min(max(a[axis],b[axis]),max(c[axis],d[axis])) <= max(min(a[axis],b[axis]),min(c[axis],d[axis])), "Adjacent edges overlap")
            else: _require(not _intersects(a,b,c,d), "Polygon loops cross, overlap or touch")
        active.append(segment)
    _require((len(rings)-1) * sum(len(ring) for ring in rings) <= MAX_INTERSECTION_PAIRS,
             "Polygon containment work exceeds bounded planning scope")
    containers = [[j for j, other in enumerate(rings) if i != j and _inside(ring[0], other)] for i,ring in enumerate(rings)]
    outer = [i for i, parents in enumerate(containers) if not parents]
    _require(len(outer) == 1 and all(parents == outer for i,parents in enumerate(containers) if i not in outer), "Ambiguous outer loop or nested/disjoint holes")
    return outer[0], areas, pairs


def _extract(data, expected_sha256, model_unit):
    _require(isinstance(expected_sha256, str) and re.fullmatch("[a-f0-9]{64}", expected_sha256) is not None, "Explicit SHA-256 required")
    _require(isinstance(data, bytes) and hashlib.sha256(data).hexdigest() == expected_sha256, "STEP bytes differ from source hash")
    _require(model_unit in _METRES, "Unsupported explicit model unit")
    entities = _entities(data)
    _require(all(ref.number in entities for value in entities.values() for ref in _references(value)), "STEP contains a dangling entity reference")
    unsupported = {"MAPPED_ITEM", "REPRESENTATION_MAP", "ITEM_DEFINED_TRANSFORMATION",
                   "REPRESENTATION_RELATIONSHIP", "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION",
                   "SHAPE_REPRESENTATION_RELATIONSHIP"}
    names = {name for value in entities.values() for name in _call_names(value)}
    _require(not names.intersection(unsupported) and not any(name.startswith("CARTESIAN_TRANSFORMATION_OPERATOR") for name in names),
             "Mapped or related/transformed STEP representations are outside the standalone sheet scope")
    roots = [(key,value) for key,value in entities.items() if isinstance(value, Call) and value.name == "SHAPE_DEFINITION_REPRESENTATION"]
    _require(len(roots) == 1, "Exactly one active shape-definition root required")
    definition, representation = _call(roots[0][1], "SHAPE_DEFINITION_REPRESENTATION", 2)
    product_chain = _product_chain(definition,entities)
    _, items, context = _call(_ref(representation,entities), "MANIFOLD_SURFACE_SHAPE_REPRESENTATION", 3)
    items = _seq(items)
    _require(len(items) == 2, "Assemblies and extra representation geometry are unsupported")
    placements = [ref for ref in items if isinstance(_ref(ref,entities),Call) and _ref(ref,entities).name == "AXIS2_PLACEMENT_3D"]
    surfaces = [ref for ref in items if isinstance(_ref(ref,entities),Call) and _ref(ref,entities).name == "SHELL_BASED_SURFACE_MODEL"]
    _require(len(placements) == len(surfaces) == 1 and _axis(placements[0],entities) == (0,0,0), "Only explicit untransformed shape placement is supported")
    unit = _unit_context(context,entities)
    shells = _seq(_call(_ref(surfaces[0],entities), "SHELL_BASED_SURFACE_MODEL", 2)[1])
    _require(len(shells) == 1, "Exactly one OPEN_SHELL required")
    faces = _seq(_call(_ref(shells[0],entities), "OPEN_SHELL", 2)[1])
    _require(len(faces) == 1, "Exactly one planar face required")
    _, face_bounds, plane_ref, sense = _call(_ref(faces[0],entities), "ADVANCED_FACE", 4)
    _require(sense in {Enum("T"),Enum("F")}, "Missing face orientation")
    plane_origin = _axis(_call(_ref(plane_ref,entities), "PLANE", 2)[1],entities)
    rings, provenance, max_residual = [], [], Decimal(0)
    for boundary_ref in _seq(face_bounds):
        boundary = _ref(boundary_ref,entities)
        _require(isinstance(boundary,Call) and boundary.name in {"FACE_BOUND","FACE_OUTER_BOUND"}, "Unsupported face boundary")
        _, loop_ref, orientation = _call(boundary,boundary.name,3)
        _require(orientation in {Enum("T"),Enum("F")}, "Missing boundary orientation")
        edge_refs = _seq(_call(_ref(loop_ref,entities), "EDGE_LOOP",2)[1]); edges=[]
        for oriented_ref in edge_refs:
            _, start_derived, end_derived, edge_ref, edge_orientation = _call(_ref(oriented_ref,entities),"ORIENTED_EDGE",5)
            _require(start_derived == end_derived == Enum("*") and edge_orientation in {Enum("T"),Enum("F")}, "Unsupported oriented edge")
            _, start_ref, end_ref, curve_ref, curve_sense = _call(_ref(edge_ref,entities),"EDGE_CURVE",5)
            a = _point(_call(_ref(start_ref,entities),"VERTEX_POINT",2)[1],entities)
            b = _point(_call(_ref(end_ref,entities),"VERTEX_POINT",2)[1],entities)
            _require(a[2] == b[2] == plane_origin[2], "Endpoint leaves the declared constant-Z plane")
            curve = _ref(curve_ref,entities)
            _, line_ref, pcurves, master = _call(curve,"SURFACE_CURVE",4)
            _require(master == Enum("PCURVE_S1") and len(_seq(pcurves)) == 1, "Unsupported surface-curve master representation")
            line_origin, direction = _line(line_ref,entities,3)
            _require(curve_sense in {Enum("T"),Enum("F")}, "Missing edge curve sense")
            signed = sum((y-x)*v for x,y,v in zip(a,b,direction))
            _require((signed > 0) if curve_sense == Enum("T") else (signed < 0), "LINE orientation contradicts edge endpoints")
            _, pcurve_plane, definition = _call(_ref(pcurves[0],entities),"PCURVE",3)
            _require(pcurve_plane == plane_ref, "PCURVE belongs to another face plane")
            _, curves2d, context2d = _call(_ref(definition,entities),"DEFINITIONAL_REPRESENTATION",3)
            parametric_context = _parts(_ref(context2d,entities))
            _require(parametric_context.get("GEOMETRIC_REPRESENTATION_CONTEXT") == (Decimal(2),)
                and parametric_context.get("PARAMETRIC_REPRESENTATION_CONTEXT") == (), "PCURVE needs its explicit 2D parametric context")
            _require(len(_seq(curves2d)) == 1, "Ambiguous PCURVE representation")
            origin2d, direction2d = _line(curves2d[0],entities,2)
            for point in (a,b):
                residual = max(_distance_to_line(point,line_origin,direction),
                    _distance_to_line(tuple(point[i]-plane_origin[i] for i in range(2)),origin2d,direction2d))
                _require(residual <= unit["uncertainty"], "LINE or PCURVE differs from endpoints beyond source uncertainty")
                max_residual = max(max_residual,residual)
            if edge_orientation == Enum("F"): a,b=b,a
            edges.append((a,b))
        _require(edges and all(a[1] == b[0] for a,b in zip(edges,edges[1:]+edges[:1])), "Source EDGE_LOOP is not continuous")
        ring=[a for a,b in edges]
        if orientation == Enum("F"): ring.reverse()
        rings.append(ring)
        provenance.append({"face_bound_entity_id":boundary_ref.number,"edge_loop_entity_id":loop_ref.number,
                           "source_bound_kind":boundary.name,"oriented_edge_entity_ids":[ref.number for ref in edge_refs]})
    outer, areas, pairs = _topology(rings)
    explicit_outer = [i for i,p in enumerate(provenance) if p["source_bound_kind"] == "FACE_OUTER_BOUND"]
    _require(not explicit_outer or explicit_outer == [outer], "Explicit outer bound contradicts containment")
    scale = unit["metres_per_source_unit"] / Decimal(_METRES[model_unit])
    loops=[]
    for index,ring in enumerate(rings):
        coordinates = [[str(value*scale) for value in point] for point in ring]
        loops.append({**provenance[index],"role":"outer" if index == outer else "hole",
            "points_source_decimal":[[str(v) for v in p] for p in ring],"points_model_decimal":coordinates,
            "signed_area_source_decimal":str(areas[index]),"vertex_count":len(ring),
            "perimeter_source_decimal":str(sum(sum((a-b)**2 for a,b in zip(p,q)).sqrt() for p,q in zip(ring,ring[1:]+ring[:1])))})
    points=[p for ring in rings for p in ring]
    bbox=[min(p[i] for p in points) for i in range(3)]+[max(p[i] for p in points) for i in range(3)]
    area = abs(areas[outer]) - sum(abs(a) for i,a in enumerate(areas) if i != outer)
    _require(area > 0, "Holes consume the entire planar face")
    return {"schema":SCHEMA,"encoding":planar_protocol.ENCODING,"asset_sha256":expected_sha256,"asset_bytes":len(data),
        "shape_definition_entity_id":roots[0][0],"representation_entity_id":representation.number,
        "product_chain":product_chain,
        "open_shell_entity_id":shells[0].number,"face_entity_id":faces[0].number,"plane_entity_id":plane_ref.number,
        "plane_origin_source_decimal":[str(v) for v in plane_origin],"face_normal":[0,0,1 if sense == Enum("T") else -1],
        "source_unit_context":{key:str(value) if isinstance(value,Decimal) else value for key,value in unit.items()},
        "model_unit":model_unit,"source_to_model_scale_decimal":str(scale),
        "source_uncertainty_model_decimal":str(unit["uncertainty"]*scale),"max_line_endpoint_residual_source_decimal":str(max_residual),
        "loops":loops,"outer_loop_index":outer,"hole_count":len(rings)-1,
        "area_source_decimal":str(area),"area_model_decimal":str(area*scale*scale),
        "bounds_source_decimal":[str(v) for v in bbox],"bounds_model_decimal":[str(v*scale) for v in bbox],
        "topology":{"simple_disjoint_loops":True,"unique_outer_with_strict_holes":True,"intersection_pairs_checked":pairs,
                    "intersection_pair_budget":MAX_INTERSECTION_PAIRS,"decimal_precision":256},
        "original_source_modified":False,"curves_approximated":False,"geometry_healed":False,"native_constructed":False,
        "native_area_topology_material_verification_required":True,"construction_recipe":"covered_outer_polyline_then_explicit_hole_subtractions"}


def extract_planar_step(asset_bytes, *, expected_sha256, model_unit):
    """Extract explicit decimal polygons only from the supported bound STEP subset.

    All returned coordinates are decimal strings. The caller owns any native
    scalar conversion, declared external transforms/materials, and independent
    saved/reopened verification. This function reads no files and starts nothing.
    """
    try:
        with localcontext() as context:
            context.prec = 256
            return _extract(asset_bytes, expected_sha256, model_unit)
    except (KeyError, IndexError, TypeError, UnicodeError, DecimalException) as exc:
        raise ValueError("Unsupported or incomplete planar STEP structure: " + str(exc)) from exc
