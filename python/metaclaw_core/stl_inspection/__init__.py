"""Bounded, exact-coordinate STL payload/topology inspection without solver or IO.

This verifies combinatorial triangle topology. It does not prove the absence of
self-intersections, native importability, source body intent or physical validity.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import math
import re
import struct

SCHEMA = "metaclaw.stl-payload-topology-inspection/1"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_UNITS = {"m": "1", "cm": "0.01", "mm": "0.001", "um": "0.000001", "nm": "0.000000001", "in": "0.0254"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _decimal(token):
    _require(len(token) <= 96 and _NUMBER.fullmatch(token), "Malformed or oversized STL number")
    value = Decimal(token)
    _require(value.is_finite() and abs(value.as_tuple().exponent) <= 350 and len(value.as_tuple().digits) <= 80, "STL number exceeds exact arithmetic budget")
    _require(math.isfinite(float(value)), "STL number exceeds binary64 interchange range")
    return value


def _ascii(payload, max_facets):
    try:
        text = payload.decode("ascii", "strict")
    except UnicodeDecodeError as exc:
        raise ValueError("STL is neither exact binary payload nor supported ASCII") from exc
    _require(not any(ord(c) < 32 and c not in "\r\n\t" for c in text), "ASCII STL contains control characters")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    vertices, faces, normals, blocks = [], [], [], []
    index = 0
    while index < len(lines):
        header = lines[index].split(maxsplit=1)
        _require(header[0] == "solid", "ASCII STL must begin each block with solid")
        name = header[1] if len(header) == 2 else ""
        block = len(blocks)
        _require(block < 10000, "Too many STL solid blocks")
        first = len(faces)
        index += 1
        while index < len(lines) and lines[index].split(maxsplit=1)[0] != "endsolid":
            _require(len(faces) < max_facets, "STL facet budget exceeded")
            _require(index + 6 < len(lines), "Truncated ASCII STL facet")
            normal = lines[index].split()
            _require(len(normal) == 5 and normal[:2] == ["facet", "normal"], "Malformed ASCII STL facet normal")
            normals.append(tuple(_decimal(x) for x in normal[2:]))
            _require(lines[index + 1] == "outer loop" and lines[index + 5] == "endloop" and lines[index + 6] == "endfacet", "Malformed ASCII STL facet grammar")
            face = []
            for line in lines[index + 2:index + 5]:
                fields = line.split()
                _require(len(fields) == 4 and fields[0] == "vertex", "Malformed ASCII STL vertex")
                face.append((block, tuple(_decimal(x) for x in fields[1:])))
            faces.append(face)
            index += 7
        _require(index < len(lines), "Missing ASCII STL endsolid")
        ending = lines[index].split(maxsplit=1)
        _require(len(ending) == 1 or ending[1] == name, "ASCII STL solid/endsolid names disagree")
        _require(len(faces) > first, "Empty ASCII STL solid block")
        blocks.append({"name": name, "first_facet": first, "facet_count": len(faces) - first})
        index += 1
    _require(faces, "Empty STL payload")
    return faces, normals, blocks, None


def _binary(payload, count):
    faces, normals = [], []
    attributes = Counter()
    for values in struct.iter_unpack("<12fH", memoryview(payload)[84:]):
        _require(all(math.isfinite(x) for x in values[:12]), "Nonfinite binary STL value")
        normals.append(values[:3])
        faces.append([(0, values[3:6]), (0, values[6:9]), (0, values[9:12])])
        attributes[values[12]] += 1
    return faces, normals, [{"name": None, "first_facet": 0, "facet_count": count}], dict(sorted(attributes.items()))


def _integers(vertices, binary):
    """Represent every coordinate on one exact integer lattice; never round/weld."""
    if binary:
        ratios = [[x.as_integer_ratio() for x in point] for point in vertices]
        exponent = max(d.bit_length() - 1 for row in ratios for _, d in row)
        return [tuple(n << (exponent - (d.bit_length() - 1)) for n, d in row) for row in ratios], {"radix": 2, "exponent": -exponent}
    exponent = min(x.as_tuple().exponent for point in vertices for x in point)
    def integer(value):
        t = value.as_tuple()
        n = 0
        for digit in t.digits:
            n = n * 10 + digit
        return (-n if t.sign else n) * 10 ** (t.exponent - exponent)
    return [tuple(integer(x) for x in point) for point in vertices], {"radix": 10, "exponent": exponent}


def _cross(a, b, c):
    u = tuple(b[i] - a[i] for i in range(3))
    v = tuple(c[i] - a[i] for i in range(3))
    return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])


def inspect_stl(payload: bytes, *, expected_sha256: str, source_length_unit: str,
                max_facets: int = 1000000, max_bytes: int = 128 * 1024 * 1024) -> dict:
    """Inspect the complete payload with exact arithmetic, retaining all facets.

    Hash, grammar and budget failures raise ValueError. Parsed but defective
    triangle topology returns explicit issues. Equal coordinates are identified
    only within an ASCII solid block. No nearest-point welding is performed.
    """
    _require(type(payload) is bytes, "STL payload must be immutable bytes")
    _require(type(max_facets) is int and 0 < max_facets <= 1000000, "Invalid facet budget")
    _require(type(max_bytes) is int and 0 < max_bytes <= 128*1024*1024, "Invalid payload budget")
    _require(len(payload) <= max_bytes, "STL byte budget exceeded")
    _require(isinstance(expected_sha256, str) and re.fullmatch("[0-9a-f]{64}", expected_sha256), "Invalid expected SHA256")
    _require(hashlib.sha256(payload).hexdigest() == expected_sha256, "STL source SHA256 mismatch")
    _require(source_length_unit in _UNITS, "Explicit supported source length unit required")
    count = struct.unpack_from("<I", payload, 80)[0] if len(payload) >= 84 else None
    binary = count is not None and len(payload) == 84 + 50*count
    if binary:
        _require(0 < count <= max_facets, "Empty binary STL or facet budget exceeded")
        raw_faces, normals, blocks, attributes = _binary(payload, count)
    else:
        raw_faces, normals, blocks, attributes = _ascii(payload, max_facets)
    lookup, vertices, faces, incident = {}, [], [], []
    for raw_face in raw_faces:
        f = []
        for key in raw_face:
            if key not in lookup:
                lookup[key] = len(vertices)
                vertices.append(key[1]); incident.append([])
            f.append(lookup[key])
        faces.append(tuple(f))
        for vertex in set(f):
            incident[vertex].append(len(faces)-1)
    del raw_faces, lookup
    exact, lattice = _integers(vertices, binary)
    parent = list(range(len(faces)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[b] = a
    edges, face_keys = {}, {}
    zero, duplicate, coincident_cross_block = [], [], []
    spatial_face_keys = {}
    for i, f in enumerate(faces):
        if _cross(*(exact[v] for v in f)) == (0, 0, 0): zero.append(i)
        key = tuple(sorted(f))
        if key in face_keys: duplicate.append(i)
        else: face_keys[key] = i
        spatial = tuple(sorted(exact[v] for v in f))
        if spatial in spatial_face_keys and key != spatial_face_keys[spatial][0]:
            coincident_cross_block.append(i)
        else: spatial_face_keys[spatial] = (key, i)
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (min(a, b), max(a, b))
            direction = 1 if a < b else -1
            if key in edges:
                e = edges[key]; e[0] += 1; e[1] += direction; union(e[2], i)
            else: edges[key] = [1, direction, i]
    boundary = sum(e[0] == 1 for e in edges.values())
    over = sum(e[0] > 2 for e in edges.values())
    winding = sum(e[0] == 2 and e[1] != 0 for e in edges.values())
    vertex_bad = []
    # A manifold triangle vertex has a connected circular link (interior) or
    # connected path link (boundary). This detects two shells pinched at a vertex.
    for v, around in enumerate(incident):
        link = defaultdict(list)
        invalid = False
        for i in around:
            others = [x for x in faces[i] if x != v]
            if len(others) != 2 or others[0] == others[1]: invalid = True; continue
            a, b = others; link[a].append(b); link[b].append(a)
        degrees = [len(x) for x in link.values()]
        if not degrees or not (all(x == 2 for x in degrees) or (degrees.count(1) == 2 and all(x in (1, 2) for x in degrees))): invalid = True
        if link:
            seen, stack = set(), [next(iter(link))]
            while stack:
                a = stack.pop()
                if a in seen: continue
                seen.add(a); stack.extend(x for x in link[a] if x not in seen)
            if len(seen) != len(link): invalid = True
        if invalid: vertex_bad.append(v)
    components = defaultdict(lambda: {"facets": 0, "boundary_edges": 0, "nonmanifold_edges": 0})
    for i in range(len(faces)): components[find(i)]["facets"] += 1
    for n, _, face in edges.values():
        c = components[find(face)]
        if n == 1: c["boundary_edges"] += 1
        if n > 2: c["nonmanifold_edges"] += 1
    counts = {"zero_area_facets": len(zero), "duplicate_facets": len(duplicate), "coincident_facets_across_blocks": len(coincident_cross_block), "nonmanifold_edges": over, "inconsistent_edge_winding": winding, "nonmanifold_vertices": len(vertex_bad)}
    issues = [name for name, value in counts.items() if value]
    boundary_components = sum(c["boundary_edges"] > 0 for c in components.values())
    shape = "mixed_open_closed_surface_mesh" if 0 < boundary_components < len(components) else "open_surface_mesh" if boundary_components else "closed_surface_mesh"
    # A shortest round-trip float string is not the exact decimal value of a
    # binary32 coordinate. Decimal.from_float retains every binary digit.
    def bound_text(value):
        return str(Decimal.from_float(value)) if binary else str(value)
    exact_bounds = {"lower": [bound_text(min(v[i] for v in vertices)) for i in range(3)], "upper": [bound_text(max(v[i] for v in vertices)) for i in range(3)]}
    return {"schema": SCHEMA, "source_sha256": expected_sha256, "source_bytes": len(payload), "source_length_unit": source_length_unit, "source_unit_metres_exact": _UNITS[source_length_unit], "encoding": "binary" if binary else "ascii", "payload_valid": True, "triangle_topology_valid": not issues, "issues": issues,
            "facet_count": len(faces), "vertex_count": len(vertices), "edge_count": len(edges), "boundary_edges": boundary, "topology_defect_counts": counts,
            "defect_samples": {"zero_area_facets": zero[:20], "duplicate_facets": duplicate[:20], "coincident_facets_across_blocks": coincident_cross_block[:20], "nonmanifold_vertices": vertex_bad[:20]},
            "edge_connected_components": len(components), "components": sorted(components.values(), key=lambda c: (-c['facets'], c['boundary_edges'], c['nonmanifold_edges'])), "solid_blocks": blocks,
            "source_surface_class": shape, "bounds_source_units_exact": exact_bounds, "arithmetic_lattice": lattice,
            "zero_stored_normals": sum(all(x == 0 for x in n) for n in normals), "binary_attribute_word_counts": attributes,
            "all_payload_consumed": True, "self_intersections_checked": False, "embedded_watertight_solid_verified": False, "native_import_verified": False,
            "source_coordinates_changed": False, "facets_removed": 0, "near_coordinate_welding": False,
            "coverage_limits": ["Combinatorial topology does not exclude self-intersections, overlap or intersecting disconnected components.", "ASCII solid blocks retain separate topology identities; native body counts cannot be inferred from component counts.", "Stored normals are retained only as metadata; winding checks use source vertex order.", "No native import, CAD kernel tolerance, material or physics verification."]}


def assess_body_contract(inspection: dict, *, expected_object_types: list[str],
                         expected_object_count: int | None, healing_requested: bool) -> dict:
    """Retain a caller's explicit body contract; never convert open meshes to solids."""
    _require(inspection.get("schema") == SCHEMA and inspection.get("payload_valid") is True, "A complete STL inspection is required")
    _require(isinstance(expected_object_types, list) and expected_object_types and len(set(expected_object_types)) == len(expected_object_types) and set(expected_object_types) <= {"solid", "sheet"}, "Explicit supported body types required")
    _require(expected_object_count is None or type(expected_object_count) is int and expected_object_count > 0, "Invalid explicit body count")
    _require(type(healing_requested) is bool, "Healing option must be explicit boolean")
    issues = list(inspection["issues"])
    if inspection["boundary_edges"] and "sheet" not in expected_object_types:
        issues.append("open_surface_in_solid_only_contract")
    return {"source_topology_eligible": not issues, "issues": issues, "expected_object_types": list(expected_object_types), "expected_object_count": expected_object_count,
            "healing_requested": healing_requested, "source_surface_class": inspection["source_surface_class"], "native_body_type_and_count_verification_required": True,
            "healing_changes_authorized_by_this_inspection": False, "source_options_changed": False, "native_import_verified": False}


__all__ = ["inspect_stl", "assess_body_contract", "SCHEMA"]
