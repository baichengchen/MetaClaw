"""Compare a complete retained native topology capture with its original STL.

This module reads files only and uses the standard library. It does not launch
or call AEDT, OCP or a solver. Native face/edge rosters carry no winding: closed
cycles are reconstructed from incidence, then oriented by the original source.
Finite edge samples prove their observed positions, not the whole analytic
curve or BRep surface. Native ownership, material and lifecycle proofs remain
the enclosing preparation controller's responsibility.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

from .model_preparation_faceted_step import read_source, _cross, _subtract, _unit, _file_state


SCHEMA = "metaclaw.hfss_native_api_full_facet_comparison/1"
IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
COORDINATE_TOLERANCE_MM = 1e-6
NORMAL_DOT_TOLERANCE = 1e-9
VOLUME_RELATIVE_TOLERANCE = 1e-4
VOLUME_ABSOLUTE_TOLERANCE_MM3 = 1e-6
MAX_CAPTURE_BYTES = 256 * 1024**2
MAX_LINE_BYTES = 16384
_SUMMARY_KEYS = {"path", "phase", "frame", "length_unit", "coordinate_system", "complete", "sampled",
                 "vertex_count", "edge_count", "face_count", "body_count", "vertex_bounds_mm",
                 "native_volume_sum_mm3", "closed_two_face_shell", "oriented_facet_equivalence_verified"}
_KEYS = {
    "header": _SUMMARY_KEYS | {"record", "native_pid", "native_port", "design_name"},
    "completion": _SUMMARY_KEYS | {"record"},
    "body": {"record", "name", "native_object_id", "vertex_count", "edge_count", "face_count", "native_volume_return"},
    "vertex": {"record", "object_name", "id", "native_return", "xyz_mm"},
    "edge": {"record", "object_name", "id", "vertex_ids", "direct_parameter_coordinates", "curve_geometry_equivalence_verified"},
    "face": {"record", "object_name", "id", "vertex_ids", "edge_ids", "native_roster_order_is_oriented_loop"},
}


def _require(condition, message):
    if not condition:
        raise ValueError("Native API comparison: " + message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _positive(value):
    return type(value) is int and value > 0


def _timed(deadline):
    _require(time.monotonic() < deadline, "comparison deadline exhausted")


def _matrix(value):
    _require(isinstance(value, (list, tuple)) and len(value) == 4 and
             all(isinstance(row, (list, tuple)) and len(row) == 4 for row in value) and
             all(_finite(item) for row in value for item in row), "finite explicit 4x4 transform required")
    value = [list(row) for row in value]
    _require(value[3] == [0, 0, 0, 1], "affine transform required")
    rotation = [row[:3] for row in value[:3]]
    _require(all(abs(sum(rotation[i][k] * rotation[j][k] for k in range(3)) - (i == j)) <= 1e-12
                 for i in range(3) for j in range(3)) and
             abs(sum(rotation[0][i] * _cross(rotation[1], rotation[2])[i] for i in range(3)) - 1) <= 1e-12,
             "transform must be rigid and orientation preserving; scale/shear/reflection forbidden")
    return value


def _transform(point, matrix):
    return tuple(sum(matrix[i][j] * point[j] for j in range(3)) + matrix[i][3] for i in range(3))


def _path_key(value):
    _require(isinstance(value, str) and value and "\x00" not in value, "invalid capture origin path")
    return os.path.normcase(os.path.abspath(value)).replace("\\", "/").casefold()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def _point(row):
    _require(isinstance(row, dict) and set(row) == {"native_return", "xyz_mm"}, "malformed native point record")
    raw, parsed = row["native_return"], row["xyz_mm"]
    _require(isinstance(raw, list) and len(raw) == 3 and all(isinstance(value, str) for value in raw) and
             isinstance(parsed, list) and len(parsed) == 3 and all(_finite(value) for value in parsed),
             "invalid/nonfinite direct native coordinate")
    try:
        values = [float(value) for value in raw]
    except (ValueError, OverflowError):
        raise ValueError("Native API comparison: invalid native coordinate return") from None
    _require(all(math.isfinite(value) for value in values) and values == parsed,
             "raw native return and parsed coordinates differ")
    return tuple(parsed)


def _ids(value, count=None):
    _require(isinstance(value, list) and all(_positive(item) for item in value) and
             len(set(value)) == len(value) and (count is None or len(value) == count),
             "nonpositive/duplicate/incomplete native topology IDs")
    return tuple(value)


def _emit(stream, value):
    stream.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


def _bounds(points):
    return [[min(point[i] for point in points) for i in range(3)],
            [max(point[i] for point in points) for i in range(3)]]


def _volume_equal(a, b):
    return a > 0 and b > 0 and math.isclose(a, b, rel_tol=VOLUME_RELATIVE_TOLERANCE,
                                          abs_tol=VOLUME_ABSOLUTE_TOLERANCE_MM3)


def _compare(source, capture, *, matrix, binding, streams, deadline):
    """Stream all records, retaining only the complete incidence graph."""
    expected_points = [_transform(point, matrix) for point in source["vertices"]]
    exact = {point: index for index, point in enumerate(expected_points)}
    _require(len(exact) == len(expected_points), "transform collapsed distinct source vertices")
    buckets = defaultdict(list)
    def cell(point):
        return tuple(math.floor(value / COORDINATE_TOLERANCE_MM) for value in point)
    for index, point in enumerate(expected_points):
        buckets[cell(point)].append(index)
    def match(point):
        key = cell(point)
        matches = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for index in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        distance = math.dist(point, expected_points[index])
                        if distance <= COORDINATE_TOLERANCE_MM:
                            matches.append((index, distance))
        _require(len(matches) == 1, "native vertex has missing/ambiguous source coordinate within frozen tolerance")
        return matches[0]
    expected_faces = {tuple(sorted(face["vertices"])): face for face in source["faces"]}
    _require(len(expected_faces) == len(source["faces"]), "duplicate source triangle")
    counts = {"vertex": 0, "edge": 0, "face": 0}
    limits = {"vertex": len(expected_points), "edge": len(source["edges"]), "face": len(source["faces"])}
    vertices, edges, faces, bodies = {}, {}, {}, {}
    matched_vertices, matched_edges, matched_faces = {}, {}, set()
    header = completion = current = None
    body_ids = set()
    stage = -1
    maximum_vertex = maximum_normal = maximum_sample = 0.
    with capture.open("rb") as stream:
        descriptor_state = os.fstat(stream.fileno())
        for line_number, raw in enumerate(stream, 1):
            if line_number % 1024 == 1:
                _timed(deadline)
            _require(len(raw) <= MAX_LINE_BYTES and raw.endswith(b"\n"), "oversized or partial capture record")
            _require(line_number <= sum(limits.values()) + len(source["components"]) + 2,
                     "extra records exceed complete source topology")
            try:
                row = json.loads(raw, object_pairs_hook=_unique_object,
                                 parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON constant")))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("Native API comparison: malformed/partial JSON record") from error
            _require(isinstance(row, dict) and row.get("record") in _KEYS, "unknown capture record")
            kind = row["record"]
            _require(set(row) == _KEYS[kind], "missing/extra capture record fields")
            _require(completion is None, "extra records after completion")
            if kind == "header":
                _require(line_number == 1 and header is None, "duplicate/out-of-order capture header")
                header = row
                _require(row["native_pid"] == binding["native_pid"] and _positive(row["native_pid"]) and
                         row["native_port"] == binding["native_port"] and _positive(row["native_port"]) and
                         row["design_name"] == binding["design_name"], "native actor/design binding differs")
                _require(row["complete"] is False and row["vertex_bounds_mm"] is None and
                         _finite(row["native_volume_sum_mm3"]) and row["native_volume_sum_mm3"] == 0 and
                         all(type(row[key + "_count"]) is int and row[key + "_count"] == 0 for key in counts),
                         "capture header is not the initial zero-count observation")
                _require(_positive(row["body_count"]) and row["body_count"] <= len(source["components"]),
                         "native body count differs from complete source components")
            else:
                _require(header is not None, "missing capture header")
            if kind in ("header", "completion"):
                _require(_positive(row["body_count"]) and _path_key(row["path"]) == binding["capture_origin_path"] and row["phase"] == binding["phase"] and
                         row["frame"] == binding["frame"] and row["length_unit"] == "mm" and
                         row["coordinate_system"] == "Global" and row["sampled"] is False and
                         row["closed_two_face_shell"] is True and row["oriented_facet_equivalence_verified"] is False,
                         "capture phase/frame/path/unit/complete-shell semantics differ")
                if kind == "completion":
                    _require(current is not None and stage == 2 and row["complete"] is True and
                             row["body_count"] == len(bodies) == header["body_count"] and
                             all(type(row[key + "_count"]) is int and row[key + "_count"] == counts[key] == limits[key] for key in counts),
                             "incomplete/mismatched completion cardinalities")
                    completion = row
                continue
            if kind == "body":
                _require(current is None or stage == 2, "body began before preceding topology completed")
                name = row["name"]
                _require(isinstance(name, str) and 0 < len(name) <= 256 and name not in bodies and
                         _positive(row["native_object_id"]) and row["native_object_id"] not in body_ids and
                         len(bodies) < header["body_count"], "duplicate/invalid native body identity")
                _require(all(_positive(row[key + "_count"]) and row[key + "_count"] <= limits[key] for key in counts),
                         "invalid native body cardinalities")
                _require(isinstance(row["native_volume_return"], str), "native volume return must retain its raw string")
                try:
                    volume = float(row["native_volume_return"])
                except (ValueError, OverflowError):
                    raise ValueError("Native API comparison: invalid native volume return") from None
                _require(math.isfinite(volume) and volume > 0, "nonpositive/nonfinite native volume")
                current = name
                bodies[name] = {"native_object_id": row["native_object_id"], "expected_counts":
                                {key: row[key + "_count"] for key in counts}, "counts": dict.fromkeys(counts, 0),
                                "native_volume_mm3": volume, "components": set()}
                body_ids.add(row["native_object_id"])
                stage = 0
                continue
            _require(current is not None and row["object_name"] == current, "topology object binding differs")
            identity = row["id"]
            graph = {"vertex": vertices, "edge": edges, "face": faces}[kind]
            _require(_positive(identity) and identity not in graph, "duplicate/nonpositive native topology identity")
            target_stage = {"vertex": 0, "edge": 1, "face": 2}[kind]
            _require(target_stage >= stage and target_stage <= stage + 1, "out-of-order/missing native topology phase")
            if target_stage > stage:
                previous = ("vertex", "edge")[stage]
                _require(bodies[current]["counts"][previous] == bodies[current]["expected_counts"][previous],
                         "body topology phase cardinality differs")
            stage = target_stage
            counts[kind] += 1
            bodies[current]["counts"][kind] += 1
            _require(counts[kind] <= limits[kind] and bodies[current]["counts"][kind] <= bodies[current]["expected_counts"][kind],
                     "extra native topology records")
            if kind == "vertex":
                point = _point({key: row[key] for key in ("native_return", "xyz_mm")})
                source_id, error = match(point)
                _require(source_id not in matched_vertices, "source vertex duplicated/split across native identities")
                vertices[identity] = {"point": point, "source": source_id, "body": current}
                matched_vertices[source_id] = identity
                maximum_vertex = max(maximum_vertex, error)
                _emit(streams["vertices"], {"native_vertex_id": identity, "object_name": current,
                    "source_vertex_index": source_id, "native_xyz_mm": point, "source_xyz_mm": expected_points[source_id],
                    "distance_mm": error, "source_bijection_verified": True})
            elif kind == "edge":
                endpoints = _ids(row["vertex_ids"], 2)
                _require(all(key in vertices and vertices[key]["body"] == current for key in endpoints),
                         "edge references missing/foreign native vertices")
                pair = tuple(sorted(vertices[key]["source"] for key in endpoints))
                _require(pair in source["edges"] and pair not in matched_edges, "native edge missing/duplicated/changed source incidence")
                samples = row["direct_parameter_coordinates"]
                _require(isinstance(samples, dict) and set(samples) == {"0.0", "0.5", "1.0"} and
                         row["curve_geometry_equivalence_verified"] is False, "missing/extra edge sample or invented curve qualification")
                observed = [_point(samples[key]) for key in ("0.0", "0.5", "1.0")]
                a, b = [vertices[key]["point"] for key in endpoints]
                direct = max(math.dist(observed[0], a), math.dist(observed[2], b))
                reverse = max(math.dist(observed[0], b), math.dist(observed[2], a))
                orientation = 1 if direct <= reverse else -1
                endpoint_error = min(direct, reverse)
                middle = tuple((a[i] + b[i]) / 2 for i in range(3))
                midpoint_error = math.dist(observed[1], middle)
                # Compare with authoritative source endpoints/midpoint as well.
                sa, sb = [expected_points[vertices[key]["source"]] for key in endpoints]
                if orientation == -1:
                    sa, sb = sb, sa
                source_sample_error = max(math.dist(observed[0], sa), math.dist(observed[2], sb),
                                          math.dist(observed[1], tuple((sa[i] + sb[i]) / 2 for i in range(3))))
                error = max(endpoint_error, midpoint_error, source_sample_error)
                _require(error <= COORDINATE_TOLERANCE_MM, "observed edge endpoint/midpoint differs from original straight source edge")
                maximum_sample = max(maximum_sample, error)
                edges[identity] = {"vertices": endpoints, "source": pair, "body": current, "uses": []}
                matched_edges[pair] = identity
                _emit(streams["edges"], {"native_edge_id": identity, "object_name": current,
                    "native_vertex_ids": endpoints, "source_vertex_indices": pair, "observed_parameters": [0., .5, 1.],
                    "native_sample_xyz_mm": observed, "maximum_sample_error_mm": error,
                    "sample_parameter_direction_relative_to_endpoint_roster": orientation,
                    "source_endpoint_bijection_verified": True, "entire_analytic_curve_verified": False})
            else:
                vids, eids = _ids(row["vertex_ids"], 3), _ids(row["edge_ids"], 3)
                _require(row["native_roster_order_is_oriented_loop"] is False,
                         "native vertex roster must not claim oriented-loop semantics")
                _require(all(key in vertices and vertices[key]["body"] == current for key in vids) and
                         all(key in edges and edges[key]["body"] == current for key in eids),
                         "face references missing/foreign native topology")
                adjacency = defaultdict(list)
                for key in eids:
                    a, b = edges[key]["vertices"]
                    _require(a in vids and b in vids, "face-edge endpoint incidence differs")
                    adjacency[a].append(b)
                    adjacency[b].append(a)
                _require(set(adjacency) == set(vids) and all(len(values) == 2 for values in adjacency.values()),
                         "native face incidence is not a closed triangular cycle")
                start = min(vids)
                second = min(adjacency[start])
                third = next(value for value in adjacency[second] if value != start)
                _require(third != start and start in adjacency[third], "native face cycle is open")
                cycle = [start, second, third]
                mapped = [vertices[key]["source"] for key in cycle]
                source_face = expected_faces.get(tuple(sorted(mapped)))
                _require(source_face is not None and source_face["index"] not in matched_faces,
                         "native triangle is missing/duplicated/merged/split/changed from source")
                original_cycle = source_face["vertices"]
                offset = original_cycle.index(mapped[0])
                desired = original_cycle[offset:] + original_cycle[:offset]
                reversed_cycle = mapped != desired
                if reversed_cycle:
                    cycle = [cycle[0], cycle[2], cycle[1]]
                    mapped = [vertices[key]["source"] for key in cycle]
                _require(mapped == desired, "failed source-compatible native cycle orientation")
                points = [vertices[key]["point"] for key in cycle]
                expected = [expected_points[key] for key in mapped]
                normal = _unit(_cross(_subtract(points[1], points[0]), _subtract(points[2], points[0])))
                expected_normal = _unit(_cross(_subtract(expected[1], expected[0]), _subtract(expected[2], expected[0])))
                normal_error = max(0., 1 - sum(a * b for a, b in zip(normal, expected_normal)))
                _require(normal_error <= NORMAL_DOT_TOLERANCE, "source-derived native facet normal differs from source")
                maximum_normal = max(maximum_normal, normal_error)
                for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                    key = matched_edges[tuple(sorted((vertices[a]["source"], vertices[b]["source"])))]
                    _require(key in eids, "native face edges do not form its source triangle")
                    edges[key]["uses"].append((identity, source_face["index"], a == edges[key]["vertices"][0]))
                faces[identity] = {"source": source_face["index"], "body": current, "vertices": cycle,
                                   "edges": eids, "component": source_face["component"]}
                bodies[current]["components"].add(source_face["component"])
                matched_faces.add(source_face["index"])
                _emit(streams["facets"], {"native_face_id": identity, "object_name": current,
                    "source_triangle_index": source_face["index"], "source_component_index": source_face["component"],
                    "native_vertex_roster": vids, "native_edge_roster": eids, "reconstructed_oriented_cycle": cycle,
                    "source_vertex_indices_in_cycle": mapped, "native_xyz_mm": points,
                    "source_xyz_mm": expected, "normal_one_minus_dot": normal_error,
                    "deterministic_incidence_cycle_reversed_to_source": reversed_cycle,
                    "orientation_authority": "original_source_winding; not native roster order",
                    "complete_triangle_and_edge_incidence_verified": True, "native_analytic_surface_verified": False})
        end_state = os.fstat(stream.fileno())
    _require((descriptor_state.st_dev, descriptor_state.st_ino, descriptor_state.st_size, descriptor_state.st_mtime_ns) ==
             (end_state.st_dev, end_state.st_ino, end_state.st_size, end_state.st_mtime_ns), "capture changed while reading")
    _require(completion is not None and header is not None, "missing complete capture terminator")
    _require(set(matched_vertices) == set(range(len(expected_points))) and set(matched_edges) == set(source["edges"]) and
             matched_faces == set(range(len(source["faces"]))), "incomplete original-source topology bijection")
    _require(binding["object_names"] is None or set(bodies) == set(binding["object_names"]), "native object-name binding differs")
    _require(all(body["counts"] == body["expected_counts"] for body in bodies.values()), "body cardinality differs")
    native_bounds = _bounds([vertex["point"] for vertex in vertices.values()])
    bounds_record = completion["vertex_bounds_mm"]
    _require(isinstance(bounds_record, list) and len(bounds_record) == 2 and
             all(isinstance(row, list) and len(row) == 3 and all(_finite(value) for value in row) for row in bounds_record) and
             bounds_record == native_bounds and
             _finite(completion["native_volume_sum_mm3"]) and
             completion["native_volume_sum_mm3"] == sum(body["native_volume_mm3"] for body in bodies.values()),
             "completion bounds/native volume differs from complete observations")
    expected_bounds = _bounds(expected_points)
    _require(all(abs(a - b) <= COORDINATE_TOLERANCE_MM for row, other in zip(native_bounds, expected_bounds) for a, b in zip(row, other)),
             "complete native bounds differ from source pose")
    neighbours = {identity: [] for identity in faces}
    for ordinal, (identity, edge) in enumerate(edges.items()):
        if ordinal % 1024 == 0:
            _timed(deadline)
        uses = edge["uses"]
        _require(len(uses) == 2 and uses[0][2] is not uses[1][2] and
                 {value[1] for value in uses} == {value[0] for value in source["edges"][edge["source"]]["uses"]},
                 "edge/face incidence is not exactly the original closed oriented shell")
        neighbours[uses[0][0]].append(uses[1][0])
        neighbours[uses[1][0]].append(uses[0][0])
        _emit(streams["incidence"], {"native_edge_id": identity, "source_vertex_indices": edge["source"],
            "native_face_ids": [value[0] for value in uses], "source_triangle_indices": [value[1] for value in uses],
            "source_derived_opposite_uses_verified": True, "native_oriented_coedge_getter_available": False})
    seen = set()
    component_rows = []
    for initial in faces:
        if initial in seen:
            continue
        _timed(deadline)
        pending, component = [initial], []
        while pending:
            identity = pending.pop()
            if identity in seen:
                continue
            seen.add(identity)
            component.append(identity)
            pending.extend(value for value in neighbours[identity] if value not in seen)
        source_components = {faces[key]["component"] for key in component}
        object_names = {faces[key]["body"] for key in component}
        _require(len(source_components) == len(object_names) == 1, "source connected component split/mixed across native bodies")
        source_component = source["components"][next(iter(source_components))]
        _require({faces[key]["source"] for key in component} == set(source_component["faces"]),
                 "native connected component differs from original source")
        native_vertex_ids = {value for key in component for value in faces[key]["vertices"]}
        native_edge_ids = {value for key in component for value in faces[key]["edges"]}
        _require(len(native_vertex_ids) == len(source_component["vertices"]) and
                 len(native_edge_ids) == len(source_component["edges"]), "connected component vertex/edge counts differ")
        # A local origin prevents a large installed translation dominating the volume sum.
        origin = vertices[min(native_vertex_ids)]["point"]
        terms = []
        for identity in component:
            a, b, c = [_subtract(vertices[key]["point"], origin) for key in faces[identity]["vertices"]]
            terms.append(sum(a[i] * _cross(b, c)[i] for i in range(3)) / 6)
        volume = math.fsum(terms)
        _require(_volume_equal(volume, source_component["volume_mm3"]), "source-oriented native component volume differs")
        component_rows.append({"source_component_index": source_component["index"], "object_name": next(iter(object_names)),
            "face_count": len(component), "edge_count": len(native_edge_ids), "vertex_count": len(native_vertex_ids),
            "source_volume_mm3": source_component["volume_mm3"], "source_oriented_native_volume_mm3": volume,
            "native_bounds_mm": _bounds([vertices[key]["point"] for key in native_vertex_ids]),
            "closed_connected_source_compatible_orientation_verified": True,
            "native_winding_independently_observed": False})
    _require(len(component_rows) == len(source["components"]), "connected component count differs")
    for name, body in bodies.items():
        expected_volume = math.fsum(source["components"][index]["volume_mm3"] for index in body["components"])
        _require(_volume_equal(body["native_volume_mm3"], expected_volume), "direct native body volume differs from source components")
    return {"complete_vertex_count": len(vertices), "complete_edge_count": len(edges), "complete_triangle_count": len(faces),
        "body_count": len(bodies), "components": component_rows, "vertex_bijection_verified": True,
        "edge_and_face_incidence_bijection_verified": True, "all_original_triangles_verified": True,
        "source_compatible_closed_orientation_derived": True, "native_winding_independently_observed": False,
        "maximum_vertex_error_mm": maximum_vertex, "maximum_normal_one_minus_dot": maximum_normal,
        "maximum_observed_edge_sample_error_mm": maximum_sample, "native_bounds_mm": native_bounds,
        "expected_installed_bounds_mm": expected_bounds, "direct_native_volume_sum_mm3": completion["native_volume_sum_mm3"],
        "finite_edge_samples_verified": True, "entire_analytic_edge_curves_verified": False,
        "native_analytic_brep_surfaces_verified": False, "header_binding": binding}


def compare_native_api(source_path, capture_path, fresh_output_dir, *, transform_matrix4x4=IDENTITY,
                       expected_native_pid, expected_native_port, expected_design_name, expected_phase,
                       expected_object_names=None, expected_frame="original_source_identity",
                       expected_capture_origin_path=None, timeout_seconds=600):
    """Write full proof JSONLs and a summary for one complete native capture.

    The caller binds this retained observation to its owned native transaction.
    A copied capture requires an explicit original header-path binding. No
    project/material/lease/lifecycle or RF qualification is inferred here.
    """
    source_path, capture, output = Path(source_path), Path(capture_path), Path(fresh_output_dir)
    _require(source_path.is_absolute() and capture.is_absolute() and capture.is_file() and not capture.is_symlink(),
             "absolute regular source and capture inputs required")
    _require(output.is_absolute() and not output.exists(), "fresh absolute output directory required")
    _require(type(timeout_seconds) is int and 1 <= timeout_seconds <= 900, "timeout must be 1..900 seconds")
    _require(_positive(expected_native_pid) and _positive(expected_native_port) and expected_native_port <= 65535 and
             isinstance(expected_design_name, str) and expected_design_name and isinstance(expected_phase, str) and expected_phase and
             isinstance(expected_frame, str) and expected_frame, "explicit native actor/design/phase/frame binding required")
    _require(expected_object_names is None or isinstance(expected_object_names, (list, tuple)) and expected_object_names and
             all(isinstance(value, str) and value for value in expected_object_names) and
             len(set(expected_object_names)) == len(expected_object_names), "invalid expected object-name roster")
    matrix = _matrix(transform_matrix4x4)
    _require(expected_frame != "original_source_identity" or matrix == [list(row) for row in IDENTITY],
             "original-source identity frame cannot carry an assembly transform")
    binding = {"native_pid": expected_native_pid, "native_port": expected_native_port, "design_name": expected_design_name,
               "phase": expected_phase, "frame": expected_frame, "object_names": list(expected_object_names) if expected_object_names else None,
               "capture_origin_path": _path_key(str(expected_capture_origin_path or capture))}
    output.mkdir(parents=True)
    began = time.monotonic()
    report = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "accepted": False,
        "source_path": str(source_path), "capture_path": str(capture), "source_remains_authority": True,
        "transform_matrix4x4": matrix, "comparison_length_unit": "mm", "binding": binding,
        "thresholds_frozen_before_read": {"coordinate_euclidean_distance_mm": COORDINATE_TOLERANCE_MM,
            "normal_one_minus_dot": NORMAL_DOT_TOLERANCE, "volume_relative": VOLUME_RELATIVE_TOLERANCE,
            "volume_absolute_mm3": VOLUME_ABSOLUTE_TOLERANCE_MM3},
        "native_hfss_called": False, "analyze_calls": 0, "shape_transfer_invoked": False, "shape_fix_invoked": False,
        "entire_analytic_curves_or_brep_surfaces_verified": False, "native_winding_independently_observed": False,
        "material_or_lifecycle_verified": False, "campaign_import_admitted": False, "solved": False, "scientifically_validated": False,
        "evidence_layer": "Complete original STL to retained native API facet/edge/vertex topology and sampled-coordinate comparison; ownership and preparation admission belong to its native controller."}
    streams = {}
    try:
        before = _file_state(capture)
        _require(0 < before[2] <= MAX_CAPTURE_BYTES, "capture exceeds bounded complete-file policy")
        source = read_source(source_path)
        for name in ("vertices", "edges", "facets", "incidence"):
            streams[name] = (output / ("native-api-" + name + ".jsonl")).open("x", encoding="utf-8", newline="\n")
        report["comparison"] = _compare(source, capture, matrix=matrix, binding=binding, streams=streams,
                                         deadline=began + timeout_seconds)
        _require(_file_state(capture) == before and source_path.read_bytes() == source["source_bytes"] and
                 _file_state(source_path) == source["source_file_state"], "source or capture changed during comparison")
        report.update(accepted=True, full_native_api_facet_correspondence_verified=True, source_unchanged=True,
                      capture_unchanged=True, proof_paths={name: str(output / ("native-api-" + name + ".jsonl")) for name in streams})
    except BaseException as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        for stream in streams.values():
            stream.close()
        report["elapsed_seconds"] = time.monotonic() - began
        (output / "native-api-comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
