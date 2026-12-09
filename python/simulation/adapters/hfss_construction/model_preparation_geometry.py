"""Complete imported-solid preparation/readback using the active HFSS backend.

The caller owns runtime, Desktop, license and lifetime admission. A separately
supplied fresh geometry checkpoint permits saved non-model attribute readback. This
module never launches Desktop or solves.  Imported originals are never united,
healed, decimated or separated.  Connected-volume readback separates disposable
native clones, reads every component, then proves exact inventory restoration.
"""
from __future__ import annotations

from copy import deepcopy
from array import array
from functools import lru_cache
from itertools import product
import math
from pathlib import Path
import re
import struct

SCHEMA = "metaclaw.hfss_preparation_geometry/1"
PENDING_TPU = "mh81_pending_tpu_geometry_only"
MAX_STL_TRIANGLES = 2_000_000
MAX_STL_BYTES = 256 * 1024 * 1024
MAX_STL_COMPONENTS = 4096
_PROPERTIES = {"eps_r_real": "permittivity", "mu_r": "permeability",
               "conductivity_s_m": "conductivity",
               "additional_dielectric_loss_tangent": "dielectric_loss_tangent"}


def _require(condition, message):
    if not condition:
        raise ValueError("HFSS model preparation geometry: " + message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _matrix(value):
    _require(isinstance(value, list) and len(value) == 4 and all(
        isinstance(row, list) and len(row) == 4 and all(_number(v) for v in row) for row in value),
        "an explicit finite 4x4 assembly transform is required")
    _require(all(abs(value[3][i] - (1 if i == 3 else 0)) <= 1e-12 for i in range(4)),
             "assembly transform must be affine")
    r = value
    _require(all(abs(sum(r[k][i] * r[k][j] for k in range(3)) - (i == j)) <= 1e-10
                 for i in range(3) for j in range(3)), "assembly rotation must be orthonormal, without scale")
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
           - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    _require(abs(det - 1) <= 1e-10, "assembly rotation must preserve handedness")
    return [[float(v) for v in row] for row in value]


def matrix_operations(matrix):
    """Lower one rigid matrix to the backend's rotate-X/Y/Z then move contract."""
    r = _matrix(matrix)
    y = math.asin(max(-1.0, min(1.0, -r[2][0])))
    if abs(math.cos(y)) > 1e-10:
        x, z = math.atan2(r[2][1], r[2][2]), math.atan2(r[1][0], r[0][0])
    else:
        x, z = math.atan2(-r[1][2], r[1][1]), 0.0
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rebuilt = [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
               [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
               [-sy, cy * sx, cy * cx]]
    _require(all(abs(rebuilt[i][j] - r[i][j]) <= 1e-10 for i in range(3) for j in range(3)),
             "Euler lowering does not reproduce the declared assembly matrix")
    result = [{"operation": "rotate", "axis": axis, "angle": math.degrees(angle)}
              for axis, angle in zip("XYZ", (x, y, z)) if abs(angle) > 1e-12]
    translation = [r[i][3] for i in range(3)]
    if any(abs(v) > 1e-12 for v in translation):
        result.append({"operation": "move", "vector": translation})
    return result


def transformed_bounds(bounds, matrix):
    _require(isinstance(bounds, list) and len(bounds) == 2 and all(
        isinstance(side, list) and len(side) == 3 and all(_number(v) for v in side) for side in bounds),
        "finite lower/upper source bounds required")
    _require(all(bounds[0][i] <= bounds[1][i] for i in range(3)), "source bounds are inverted")
    r = _matrix(matrix)
    points = [[sum(r[i][j] * p[j] for j in range(3)) + r[i][3] for i in range(3)]
              for p in product(*[(bounds[0][i], bounds[1][i]) for i in range(3)])]
    return [[min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)]]


def _bounds_equal(actual, expected, tolerance):
    return (isinstance(actual, list) and len(actual) == 2 and all(isinstance(s, list) and len(s) == 3 for s in actual)
            and all(_number(actual[s][i]) and abs(actual[s][i] - expected[s][i]) <= tolerance
                    for s in range(2) for i in range(3)))


@lru_cache(maxsize=256)
def _stl_summary_cached(path, size, mtime_ns):
    """Read closed exact-edge components without welding or changing geometry.

    Triangle connectivity uses identical source XYZ values and shared complete
    edges.  Vertex-only contact never joins components.  Open, nonmanifold or
    inconsistently oriented edge topology fails; no repair is attempted.
    Compact returned summaries are cached; vertex/edge graphs are not retained.
    """
    asset = Path(path)
    _require(0 < size <= MAX_STL_BYTES, "STL byte count exceeds the bounded source topology policy")
    data = asset.read_bytes()
    _require(len(data) == size, "STL source changed during reading")
    triangle_count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else None
    if triangle_count is not None and len(data) == 84 + 50 * triangle_count:
        _require(0 < triangle_count <= MAX_STL_TRIANGLES, "STL triangle count exceeds the bounded source topology policy")
        triangles = (struct.unpack_from("<9f", data, 84 + 50 * i + 12) for i in range(triangle_count))
    else:
        text = data.decode("ascii")
        vertices = re.findall(r"\bvertex\s+([^\r\n]+)", text, re.I)
        _require(len(vertices) > 0 and len(vertices) % 3 == 0, "STL is neither complete binary nor supported ASCII triangles")
        _require(len(vertices) // 3 <= MAX_STL_TRIANGLES, "STL triangle count exceeds the bounded source topology policy")
        parsed = [[float(v) for v in row.split()] for row in vertices]
        _require(all(len(row) == 3 for row in parsed), "ASCII STL vertex must contain three coordinates")
        triangle_count = len(parsed) // 3
        triangles = ([v for row in parsed[i:i + 3] for v in row] for i in range(0, len(parsed), 3))
    parents, sizes = array("I", range(triangle_count)), array("I", [1]) * triangle_count
    vertex_ids, points, indices, volumes, edges = {}, [], array("I"), array("d"), {}
    def find(value):
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value
    def unite(first, second):
        first, second = find(first), find(second)
        if first != second:
            if sizes[first] < sizes[second]: first, second = second, first
            parents[second] = first
            sizes[first] += sizes[second]
    for ordinal, t in enumerate(triangles):
        _require(all(_number(v) for v in t), "nonfinite STL coordinate")
        ids = []
        for offset in (0, 3, 6):
            point = tuple(t[offset:offset + 3])
            identity = vertex_ids.get(point)
            if identity is None:
                identity = len(points)
                vertex_ids[point] = identity
                points.append(point)
            ids.append(identity)
        _require(len(set(ids)) == 3, "STL contains a degenerate repeated-vertex triangle; repair is forbidden")
        indices.extend(ids)
        ax, ay, az, bx, by, bz, cx, cy, cz = t
        volumes.append((ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6)
        for start, end in ((ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])):
            key = (min(start, end) << 32) | max(start, end)
            direction = int(start < end)
            previous = edges.get(key)
            if previous is None:
                # Low bits retain edge direction and the second-occurrence flag.
                edges[key] = (ordinal << 2) | direction
            else:
                _require(not previous & 2, "STL has a nonmanifold edge shared by more than two triangles")
                _require(previous & 1 != direction, "STL shared-edge winding is inconsistent; repair is forbidden")
                unite(ordinal, previous >> 2)
                edges[key] = previous | 2
    _require(len(volumes) == triangle_count and all(value & 2 for value in edges.values()),
             "STL has open boundary edges; closing or sealing is forbidden")
    edge_count = len(edges)
    del edges, vertex_ids, sizes
    grouped = {}
    for ordinal in range(triangle_count):
        root = find(ordinal)
        if root not in grouped:
            _require(len(grouped) < MAX_STL_COMPONENTS, "STL component count exceeds bounded source topology policy")
            grouped[root] = {"triangle_count": 0, "lower": [math.inf] * 3,
                             "upper": [-math.inf] * 3, "volumes": array("d")}
        component = grouped[root]
        component["triangle_count"] += 1
        component["volumes"].append(volumes[ordinal])
        for corner in range(3):
            point = points[indices[ordinal * 3 + corner]]
            for axis in range(3):
                component["lower"][axis] = min(component["lower"][axis], point[axis])
                component["upper"][axis] = max(component["upper"][axis], point[axis])
    components = []
    for item in grouped.values():
        signed = math.fsum(item["volumes"])
        _require(math.isfinite(signed) and abs(signed) > 0, "Every closed STL component requires a positive enclosed volume")
        components.append({"triangle_count": item["triangle_count"], "bounds_mm": [item["lower"], item["upper"]],
                           "volume_mm3": abs(signed), "signed_volume_mm3": signed})
    components.sort(key=lambda item: tuple(v for side in item["bounds_mm"] for v in side) + (item["volume_mm3"], item["triangle_count"]))
    components = [{"component_index": index, **item} for index, item in enumerate(components)]
    low = [min(c["bounds_mm"][0][i] for c in components) for i in range(3)]
    high = [max(c["bounds_mm"][1][i] for c in components) for i in range(3)]
    volume = math.fsum(c["volume_mm3"] for c in components)
    after = asset.stat()
    _require(after.st_size == size and after.st_mtime_ns == mtime_ns, "STL source changed during geometry read")
    return {"triangle_count": triangle_count, "bounds_mm": [low, high], "volume_mm3": volume,
            "volume_method": "sum_absolute_closed_component_signed_tetrahedra_volumes", "length_unit": "mm",
            "connected_component_count": len(components), "components": components,
            "connectivity_method": "shared_complete_edges_of_exact_source_xyz_coordinates",
            "closed_manifold_edges": True, "consistently_oriented_edges": True, "source_edge_count": edge_count,
            "weld_repair_merge_resample_applied": False,
            "topology_limits": {"triangles": MAX_STL_TRIANGLES, "bytes": MAX_STL_BYTES, "components": MAX_STL_COMPONENTS}}


def source_stl_summary(path):
    asset = Path(path)
    state = asset.stat()
    return deepcopy(_stl_summary_cached(str(asset), state.st_size, state.st_mtime_ns))


def _source_component_failure(spec,source,native_components,error):
    """Compact measurements only; no repaired geometry or equivalence claim."""
    expected=[]
    components=source.get("components",[]) if isinstance(source,dict) else []
    for component in components[:MAX_STL_COMPONENTS]:
        row={key:deepcopy(component.get(key)) for key in ("component_index","triangle_count","bounds_mm","volume_mm3")}
        try:row["expected_installed_bounds_mm"]=transformed_bounds(component["bounds_mm"],spec["transform_matrix4x4"])
        except Exception:row["expected_installed_bounds_mm"]=None
        volume=component.get("volume_mm3")
        row["allowed_absolute_volume_error_mm3"]=max(1e-8,volume*spec.get("volume_relative_tolerance",1e-4)) if _number(volume) and volume>0 else None
        expected.append(row)
    native=[{key:deepcopy(component.get(key)) for key in ("object_name","object_id","native_original_object_name",
        "object_type","bounds_mm","volume_mm3","face_count") if key in component}
        for component in native_components[:MAX_STL_COMPONENTS]]
    return {"schema":"metaclaw.hfss-source-component-comparison-failure/1","source_evidence_only":True,
        "native_equivalence_verified":False,"geometry_repaired_or_replaced":False,"reason":str(error),
        "bounds_tolerance_mm":spec.get("bounds_tolerance_mm",1e-4),
        "volume_relative_tolerance":spec.get("volume_relative_tolerance",1e-4),
        "absolute_volume_error_floor_mm3":1e-8,"transform_matrix4x4":deepcopy(spec.get("transform_matrix4x4")),
        "expected_connected_solids":spec.get("expected_connected_solids"),"source_component_count":len(components),
        "native_component_count":len(native_components),"source_components":expected,"native_components":native,
        "measurements_complete":len(components)<=MAX_STL_COMPONENTS and len(native_components)<=MAX_STL_COMPONENTS,
        "measurement_component_limit":MAX_STL_COMPONENTS}


def _match_source_components(spec,source,native_components):
    try:
        return _match_source_components_impl(spec,source,native_components)
    except Exception as error:
        try:error.hfss_source_component_diagnostic=_source_component_failure(spec,source,native_components,error)
        except Exception as diagnostic_error:
            error.hfss_source_component_diagnostic={"schema":"metaclaw.hfss-source-component-comparison-failure/1",
                "source_evidence_only":True,"native_equivalence_verified":False,"diagnostic_error":str(diagnostic_error)}
        raise


def _match_source_components_impl(spec, source, native_components):
    """Match every retained source component to one native connected volume.

    Source and native order are independent.  A complete bipartite matching
    avoids greedy ambiguity when equal-volume pieces lie within tolerances.
    No volume can disappear behind an otherwise correct aggregate total.
    """
    _require(isinstance(source, dict) and source.get("closed_manifold_edges") is True
             and source.get("consistently_oriented_edges") is True
             and source.get("weld_repair_merge_resample_applied") is False,
             "complete unrepaired closed-edge source STL topology is required")
    components = source.get("components")
    _require(isinstance(components, list) and len(components) == source.get("connected_component_count")
             == spec["expected_connected_solids"] == len(native_components),
             "source/native connected-volume rosters differ")
    _require(len(components) ** 2 <= 1_000_000, "source/native component matching exceeds bounded policy")
    tolerance, relative = spec.get("bounds_tolerance_mm", 1e-4), spec.get("volume_relative_tolerance", 1e-4)
    expected = [{**component, "installed_bounds_mm": transformed_bounds(component["bounds_mm"], spec["transform_matrix4x4"])}
                for component in components]
    candidates = []
    for component in expected:
        volume = component.get("volume_mm3")
        _require(_number(volume) and volume > 0, "every source STL component requires a positive enclosed volume")
        candidates.append([index for index, native in enumerate(native_components)
                           if _bounds_equal(native["bounds_mm"], component["installed_bounds_mm"], tolerance)
                           and abs(native["volume_mm3"] - volume) <= max(1e-8, volume * relative)])
    target_to_source, source_to_target = {}, {}
    for start in range(len(expected)):
        queue, seen_sources, previous_targets, free = [start], {start}, {}, None
        while queue and free is None:
            current = queue.pop(0)
            for target in candidates[current]:
                if target in previous_targets:
                    continue
                previous_targets[target] = current
                matched = target_to_source.get(target)
                if matched is None:
                    free = target
                    break
                if matched not in seen_sources:
                    seen_sources.add(matched)
                    queue.append(matched)
        _require(free is not None, "native connected-volume multiset differs from exact source component bounds/volumes after placement")
        while free is not None:
            current = previous_targets[free]
            old_target = source_to_target.get(current)
            target_to_source[free], source_to_target[current] = current, free
            free = old_target
    result = []
    for source_index, component in enumerate(expected):
        target = native_components[source_to_target[source_index]]
        result.append({"source_component_index": component["component_index"],
                       "source_triangle_count": component["triangle_count"],
                       "source_volume_mm3": component["volume_mm3"],
                       "source_bounds_mm": component["bounds_mm"],
                       "expected_installed_bounds_mm": component["installed_bounds_mm"],
                       "native_component_object_name": target["object_name"],
                       "native_original_object_name": target["native_original_object_name"],
                       "native_volume_mm3": target["volume_mm3"], "native_bounds_mm": target["bounds_mm"],
                       "maximum_absolute_bounds_error_mm": max(abs(target["bounds_mm"][s][i] - component["installed_bounds_mm"][s][i])
                                                               for s in range(2) for i in range(3)),
                       "relative_volume_error": abs(target["volume_mm3"] - component["volume_mm3"]) / component["volume_mm3"],
                       "accepted": True})
    return result


def _native_inventory(hfss):
    ed = hfss.modeler.oeditor
    result = {}
    for group, kind in (("Solids", "solid"), ("Sheets", "sheet"), ("Lines", "line"), ("Unclassified", "unclassified")):
        for name in list(ed.GetObjectsInGroup(group)):
            _require(isinstance(name, str) and name and name not in result, "native inventory has duplicate/invalid objects")
            result[name] = kind
    return result


def _bool(value):
    if type(value) is bool:
        return value
    if type(value) is str and value.strip().casefold() in {"true", "false"}:
        return value.strip().casefold() == "true"
    raise ValueError("HFSS model preparation geometry: native boolean readback is unavailable")


def _observe_topology(hfss, name, inventory):
    ed = hfss.modeler.oeditor
    _require(name in inventory, f"missing native object {name!r}")
    raw = [float(v) for v in ed.GetObjectBoundingBox(name)]
    _require(len(raw) == 6 and all(_number(v) for v in raw) and all(raw[i] <= raw[i + 3] for i in range(3)),
             f"native object {name!r} has invalid bounds")
    object_id = int(ed.GetObjectIDByName(name))
    volume = float(ed.GetObjectVolume(name)) if inventory[name] == "solid" else None
    _require(object_id > 0, "positive native object identity required")
    faces = ed.GetFaceIDs(name)
    _require(len(faces) > 0 and all(int(value) > 0 for value in faces),
             f"native object {name!r} has no positive complete face-count readback")
    return {"object_name": name, "object_id": object_id, "object_type": inventory[name],
            "bounds_mm": [raw[:3], raw[3:]], "volume_mm3": volume,
            "face_count": len(faces), "face_id_roster_retained": False,
            "face_count_readback_api": "oeditor.GetFaceIDs", "wrapper_cache_used": False}


def _observe_object(hfss, name, inventory, *, saved_context=None):
    result=_observe_topology(hfss,name,inventory)
    editor=hfss.modeler.oeditor
    model=_bool(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Model"))
    if model:
        result.update(material=str(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Material")).strip('"'),
            model=True,solve_inside=_bool(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Solve Inside")))
    else:
        from .model_preparation_saved_attributes import saved_attribute_context,read_saved_object_attributes
        context=saved_context if saved_context is not None else saved_attribute_context(hfss)
        attributes=read_saved_object_attributes(hfss,name,context)
        _require(attributes["native_object_id"]==result["object_id"],"saved and topology native object IDs differ")
        result.update(material=attributes["material"],model=False,solve_inside=attributes["solve_inside"],
                      saved_attribute_readback=attributes)
    return result


def _component_probe_options(component_probe_strategy):
    _require(type(component_probe_strategy) is str and component_probe_strategy in
             {"clipboard_clone", "native_duplicate_translate"}, "unsupported native component probe strategy")
    return ({"component_probe_strategy": component_probe_strategy}
            if component_probe_strategy != "clipboard_clone" else {})


def _components(hfss, name, *, saved_context=None, component_probe_strategy="clipboard_clone"):
    _component_probe_options(component_probe_strategy)
    before = _native_inventory(hfss)
    original = _observe_object(hfss, name, before, saved_context=saved_context)
    probes, components = set(), []
    duplicate_readback = None
    try:
        if component_probe_strategy == "clipboard_clone":
            from .model_preparation_clipboard import native_clipboard_transaction
            with native_clipboard_transaction(timeout_seconds=3600):
                cloned, names = hfss.modeler.clone([name])
        else:
            _require(hfss.modeler.oeditor.GetModelUnits() == "mm", "native duplicate probe requires millimetre model units")
            cloned, names = hfss.modeler.duplicate_along_line(
                [name], [1., 0., 0.], clones=2, attach=False, duplicate_assignment=False)
        probes.update(set(_native_inventory(hfss)) - set(before))
        _require(cloned is True and isinstance(names, list) and len(names) == 1 and set(names) == probes,
                 "connected-volume probe did not clone exactly the selected native object")
        if component_probe_strategy == "native_duplicate_translate":
            probe_name = names[0]
            shifted = _observe_topology(hfss, probe_name, _native_inventory(hfss))
            translated_bounds = [[corner[0]+1., corner[1], corner[2]] for corner in original["bounds_mm"]]
            duplicate_readback = {"native_operation": "DuplicateAlongLine", "clones_parameter": 2,
                "create_new_objects": True, "duplicate_assignments": False,
                "probe_translation_mm": [1., 0., 0.], "probe_inverse_translation_mm": [-1., 0., 0.],
                "shifted_probe": shifted, "expected_shifted_bounds_mm": translated_bounds,
                "original_model": original["model"], "physical_original_transform_applied": False}
            def unchanged_shape(body, expected_bounds):
                return (body["object_type"] == original["object_type"] == "solid"
                    and body["face_count"] == original["face_count"]
                    and abs(body["volume_mm3"]-original["volume_mm3"]) <= max(1e-9, original["volume_mm3"]*1e-7)
                    and _bounds_equal(body["bounds_mm"], expected_bounds, 1e-4))
            _require(shifted["object_id"] != original["object_id"] and unchanged_shape(shifted, translated_bounds),
                     "native duplicate probe differs from the exact displaced original")
            probe_model = _bool(hfss.modeler.oeditor.GetPropertyValue("Geometry3DAttributeTab", probe_name, "Model"))
            duplicate_readback["disposable_probe_model"] = probe_model
            _require(probe_model is True, "native duplicate must create only a disposable modeled probe")
            _require(hfss.modeler.move(names, [-1., 0., 0.]) is True,
                     "native duplicate probe inverse translation failed")
            _require(_native_inventory(hfss) == {**before, probe_name: "solid"},
                     "native duplicate inverse translation changed the complete object roster")
            restored = _observe_topology(hfss, probe_name, _native_inventory(hfss))
            duplicate_readback["restored_probe"] = restored
            _require(restored["object_id"] == shifted["object_id"] and unchanged_shape(restored, original["bounds_mm"]),
                     "native duplicate probe inverse pose, volume or face count differs")
        separated = hfss.modeler.separate_bodies(names[0], create_group=False)
        inventory = _native_inventory(hfss)
        probes = set(inventory) - set(before)
        _require(isinstance(separated, list) and len(separated) > 0, "native connected-volume separation failed")
        names = [str(v.name) for v in separated]
        _require(len(names) == len(set(names)) and set(names) == probes,
                 "separated connected-volume roster differs from complete native inventory delta")
        # Disposable clones have new IDs that are absent from the saved
        # original. Probe topology only; never promote non-model TPU or
        # invent saved material attributes for an unsaved clone.
        components = [_observe_topology(hfss, n, inventory) for n in names]
        _require(all(c["object_type"] == "solid" and _number(c["volume_mm3"]) and c["volume_mm3"] > 0 for c in components),
                 "every native connected component must be a positive-volume solid")
    except Exception as error:
        error.hfss_component_probe_diagnostic = {"component_probe_strategy": component_probe_strategy,
            "original_object": deepcopy(original), "probe_names_created": sorted(probes),
            "native_duplicate_readback": deepcopy(duplicate_readback), "error": str(error), "accepted": False}
        raise
    finally:
        # Account for objects created immediately before a native/wrapper error.
        probes = set(_native_inventory(hfss)) - set(before)
        if probes:
            _require(hfss.modeler.delete(sorted(probes)) is True, "connected-volume probe cleanup failed")
        _require(_native_inventory(hfss) == before, "connected-volume probe did not restore the complete original inventory")
        _require(_observe_object(hfss, name, before, saved_context=saved_context) == original,
                 "connected-volume probe changed the original object's identity, geometry or material")
    return {"method": ("clone_then_native_separate_bodies_then_delete" if component_probe_strategy == "clipboard_clone"
                       else "native_duplicate_translate_inverse_then_separate_bodies_then_delete"),
            "component_probe_strategy": component_probe_strategy, "native_duplicate_readback": duplicate_readback,
            "components": components,
            "component_count": len(components), "cleanup_verified": True, "originals_modified": False}


def _native_material_name(role, pending=False):
    if role == "pec":
        return "pec"
    return PENDING_TPU if pending else "mh81_" + role


def _materials(canonical):
    declared = canonical["materials"]
    return {role: dict(raw) for role, raw in declared.items()}


def _assets(canonical):
    return [*canonical["geometry_assets"], *canonical.get("control_geometry", [])]


def preflight_stl_imports(assets, asset_paths):
    from .mesh_preflight import prepare_stl_placements
    paths = asset_paths or {}
    return prepare_stl_placements({asset["asset_id"]: paths.get(asset["path"], asset["path"])
                                   for asset in assets if asset.get("format") == "stl"})


def _properties(raw):
    # The compiler retains original declarations, possibly with an explicit wrapper.
    return raw.get("properties", raw.get("original_properties", raw))


def _material_spec(role, raw):
    props = _properties(raw)
    mapping = {"eps_r_real": "relative_permittivity", "mu_r": "relative_permeability",
               "conductivity_s_m": "conductivity", "additional_dielectric_loss_tangent": "loss_tangent"}
    if role == "air" and "loss_tangent" in props:
        props = {**props, "additional_dielectric_loss_tangent": props["loss_tangent"]}
    _require(all(_number(props.get(k)) for k in mapping), f"material role {role!r} has unresolved RF properties")
    return {"id": role, "backend_names": {"hfss": _native_material_name(role)},
            "domains": {"em": {target: {"kind": "constant", "value": props[source],
                                        "unit": "S/m" if target == "conductivity" else "1"}
                                for source, target in mapping.items()}}}


def _native_material_values(hfss, name):
    raw = list(hfss.materials.omaterial_manager.GetData(name))
    result = {}
    def walk(values):
        index = 0
        while index < len(values):
            value = values[index]
            if isinstance(value, (list, tuple)):
                walk(value)
            elif isinstance(value, str) and value.endswith(":=") and index + 1 < len(values):
                key = value[:-2]
                if key in _PROPERTIES.values():
                    _require(key not in result, "duplicate native material property")
                    result[key] = values[index + 1]
                index += 1
            index += 1
    walk(raw)
    return {"native_name": name, "raw_native_definition": raw, "properties": result, "wrapper_cache_used": False}


def readback_materials(hfss, canonical):
    records = {}
    for role, raw in _materials(canonical).items():
        if role == "pec":
            records[role] = {**_native_material_values(hfss, "pec"), "readiness": "idealized_pec_control",
                             "physical_values_asserted": True}
            continue
        pending = role == "tpu" and any(_properties(raw).get(k) is None for k in _PROPERTIES)
        name = _native_material_name(role, pending)
        record = _native_material_values(hfss, name)
        if pending:
            record.update({"readiness": "pending_geometry_only", "physical_values_asserted": False})
        else:
            expected = _properties(raw)
            if role == "air":
                expected = {**expected, "additional_dielectric_loss_tangent": expected.get("loss_tangent", expected.get("additional_dielectric_loss_tangent"))}
            for source, target in _PROPERTIES.items():
                value = record["properties"].get(target)
                try:
                    number = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Native material {name!r} {target!r} has no scalar readback") from error
                _require(_number(number) and abs(number - expected[source]) <= max(1e-12, abs(expected[source]) * 1e-12),
                         f"native material role {role!r} has incorrect {target}")
            record.update({"readiness": "declared_assumption", "physical_values_asserted": True})
        records[role] = record
    return records


def verify_material_readback(canonical, records):
    """Validate direct native values without assigning or updating a material."""
    _require(set(records) == set(canonical["materials"]), "required material readback roster differs from used roles")
    for role, raw in _materials(canonical).items():
        if role == "pec":
            record = records[role]
            _require(record["native_name"] == "pec" and record["wrapper_cache_used"] is False
                     and record["readiness"] == "idealized_pec_control", "exact ideal PEC control material required")
            continue
        expected = _properties(raw)
        pending = role == "tpu" and any(expected.get(k) is None for k in _PROPERTIES)
        record = records[role]
        _require(record["native_name"] == _native_material_name(role, pending)
                 and record["wrapper_cache_used"] is False, "native material identity/direct readback mismatch")
        if pending:
            _require(record["readiness"] == "pending_geometry_only" and record["physical_values_asserted"] is False,
                     "pending TPU must not assert substitute RF properties")
            continue
        if role == "air":
            expected = {**expected, "additional_dielectric_loss_tangent": expected.get("loss_tangent", expected.get("additional_dielectric_loss_tangent"))}
        _require(record["physical_values_asserted"] is True, "resolved role requires explicit native properties")
        for source, target in _PROPERTIES.items():
            try:
                value = float(record["properties"][target])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Native material {role!r} has no scalar {target!r} readback") from error
            _require(_number(value) and abs(value - expected[source]) <= max(1e-12, abs(expected[source]) * 1e-12),
                     f"incorrect native {target} for material role {role!r}")
    return True


def readback_geometry(hfss, canonical, asset_mapping, *, backend=None, project_path=None,
                      verify_connected_components=True, component_probe_strategy="clipboard_clone"):
    """Read every original; full connectivity is the default saved-file gate.

    Explicit construction deferral retains object, material and placement
    checks and records no connected-volume claim. It cannot satisfy the
    default full semantic gate used for a fresh saved-project reopen.
    """
    _require(type(verify_connected_components) is bool, "connected-component verification selection requires a boolean")
    probe_options = _component_probe_options(component_probe_strategy)
    _require(hfss.modeler.oeditor.GetModelUnits() == "mm", "native model units must be mm")
    inventory = _native_inventory(hfss)
    mapping = asset_mapping["assets"] if isinstance(asset_mapping, dict) else asset_mapping
    context=None
    if any(_bool(hfss.modeler.oeditor.GetPropertyValue("Geometry3DAttributeTab",name,"Model")) is False
           for item in mapping for name in item["object_names"]):
        from .model_preparation_saved_attributes import saved_attribute_context
        context=saved_attribute_context(hfss,project_path)
    rows = []
    for item in mapping:
        bodies = [_observe_object(hfss, name, inventory, saved_context=context) for name in item["object_names"]]
        _require(all(body["object_type"] == "solid" for body in bodies), "native sheet import cannot fulfill a material solid")
        components = ([_components(hfss, name, **({"saved_context":context} if context is not None else {}), **probe_options)
                       for name in item["object_names"]] if verify_connected_components else None)
        rows.append({"asset_id": item["asset_id"], "objects": bodies, "component_probes": components,
                     "connected_solid_count": (sum(p["component_count"] for p in components)
                                               if verify_connected_components else None),
                     "volume_mm3": math.fsum(body["volume_mm3"] for body in bodies),
                     "bounds_mm": [[min(b["bounds_mm"][s][i] for b in bodies) if s == 0
                                    else max(b["bounds_mm"][s][i] for b in bodies) for i in range(3)] for s in range(2)]})
    observed = {"schema": SCHEMA, "units": "mm", "native_inventory": inventory, "assets": rows,
                "material_readback": readback_materials(hfss, canonical), "analyze_calls": 0,
                "connected_components_verified": verify_connected_components,
                "component_probe_strategy": component_probe_strategy,
                "connected_component_verification_pending": not verify_connected_components}
    return verify_geometry_readback(canonical, asset_mapping, observed,
                                   require_connected_components=verify_connected_components)


def verify_geometry_readback(canonical, asset_mapping, observed, *, require_connected_components=True):
    """Pure semantic gate for saved/reopened or live native observations."""
    _require(type(require_connected_components) is bool, "connected-component verification selection requires a boolean")
    _require(observed.get("connected_components_verified", True) is require_connected_components,
             "full connected-volume verification is required for saved/reopened native readback")
    _require(observed.get("connected_component_verification_pending", False) is not require_connected_components,
             "native connected-component verification scope is inconsistent")
    if not require_connected_components:
        _require(observed.get("connected_component_verification_pending") is True,
                 "deferred construction connectivity must remain explicitly pending")
    specs = {a["asset_id"]: a for a in _assets(canonical)}
    mapping = asset_mapping["assets"] if isinstance(asset_mapping, dict) else asset_mapping
    _require(len(specs) == len(_assets(canonical)), "duplicate canonical asset identity")
    _require([a["asset_id"] for a in mapping] == list(specs), "complete ordered asset-to-native map required")
    _require(observed.get("schema") == SCHEMA and observed.get("units") == "mm" and observed.get("analyze_calls") == 0,
             "exact millimetre no-Analyze readback required")
    _require([a["asset_id"] for a in observed["assets"]] == list(specs), "missing, extra or reordered native asset readback")
    verify_material_readback(canonical, observed["material_readback"])
    all_names, all_ids, source_component_matches = [], [], {}
    for mapped, actual in zip(mapping, observed["assets"]):
        spec = specs[mapped["asset_id"]]
        _matrix(spec["transform_matrix4x4"])
        _require(mapped.get("applied_transform_count") == 1 and mapped.get("transform_matrix4x4") == spec["transform_matrix4x4"],
                 "declared assembly transform must be applied exactly once")
        operations = matrix_operations(spec["transform_matrix4x4"])
        trace = mapped.get("native_transform_trace")
        _require(isinstance(trace, list) and len(trace) == len(operations),
                 "native assembly transform trace is missing, truncated or duplicated")
        for planned, executed in zip(operations, trace):
            _require(all(executed.get(key) == value for key, value in planned.items())
                     and executed.get("return_value") is True,
                     "native transform trace differs from the exact one-time matrix lowering")
        bodies = actual["objects"]
        _require([b["object_name"] for b in bodies] == mapped["object_names"] and len(bodies) > 0,
                 "object readback differs from complete import mapping")
        _require(all(b["object_type"] == "solid" for b in bodies), "unsupported sheet/native non-solid import")
        _require(all(_number(body["volume_mm3"]) and body["volume_mm3"] > 0 for body in bodies),
                 "every native material object must have positive volume")
        if require_connected_components:
            _require(actual["connected_solid_count"] == spec["expected_connected_solids"], "missing or extra connected solids")
            _require(len(actual["component_probes"]) == len(bodies) and all(
                p["cleanup_verified"] is True and p["originals_modified"] is False and p["component_count"] == len(p["components"])
                for p in actual["component_probes"]), "connected-volume proof or cleanup is incomplete")
            _require(actual["connected_solid_count"] == sum(p["component_count"] for p in actual["component_probes"]),
                     "aggregate connected-solid count differs from every native component probe")
        else:
            _require(actual["connected_solid_count"] is None and actual["component_probes"] is None,
                     "deferred construction cannot claim native connected-volume observations")
        for body, probe in (zip(bodies, actual["component_probes"]) if require_connected_components else []):
            _require(all(c["object_type"] == "solid" and _number(c["volume_mm3"]) and c["volume_mm3"] > 0 for c in probe["components"]),
                     "every connected volume must be a native positive-volume solid")
            _require(abs(math.fsum(c["volume_mm3"] for c in probe["components"]) - body["volume_mm3"])
                     <= max(1e-9, body["volume_mm3"] * 1e-7), "connected-volume sum differs from native original")
            component_bounds = [[min(c["bounds_mm"][s][i] for c in probe["components"]) if s == 0
                                 else max(c["bounds_mm"][s][i] for c in probe["components"])
                                 for i in range(3)] for s in range(2)]
            _require(_bounds_equal(component_bounds, body["bounds_mm"], spec.get("bounds_tolerance_mm", 1e-4)),
                     "connected-volume envelope differs from native original")
        tolerance = spec.get("bounds_tolerance_mm", 1e-4)
        _require(spec.get("expected_bounds_mm") is not None,
                 "exact source-vertex bounds required for a general assembly rotation")
        _require(_number(tolerance) and tolerance >= 0 and _bounds_equal(actual["bounds_mm"], spec["expected_bounds_mm"], tolerance),
                 "native installed bounds differ from declared one-time placement")
        expected_volume = spec.get("expected_volume_mm3") or mapped.get("source_geometry", {}).get("volume_mm3")
        _require(_number(expected_volume) and expected_volume > 0, "source volume proof is unavailable")
        _require(abs(actual["volume_mm3"] - math.fsum(b["volume_mm3"] for b in bodies))
                 <= max(1e-9, expected_volume * 1e-7), "aggregate native volume differs from every imported object")
        native_bounds = [[min(b["bounds_mm"][s][i] for b in bodies) if s == 0
                          else max(b["bounds_mm"][s][i] for b in bodies) for i in range(3)] for s in range(2)]
        _require(_bounds_equal(native_bounds, actual["bounds_mm"], tolerance), "aggregate native bounds differ from every imported object")
        _require(abs(actual["volume_mm3"] - expected_volume) <= max(1e-8, expected_volume * spec.get("volume_relative_tolerance", 1e-4)),
                 "native volume differs from retained source geometry")
        if require_connected_components and spec.get("format") == "stl":
            native_components = [{**component, "native_original_object_name": body["object_name"]}
                                 for body, probe in zip(bodies, actual["component_probes"]) for component in probe["components"]]
            source_component_matches[spec["asset_id"]] = _match_source_components(
                spec, mapped.get("source_geometry"), native_components)
        role, modeled = spec["material_role"], spec["model"]
        native_material = _native_material_name(role, pending=not modeled)
        _require(mapped["material_role"] == role, "material-role mapping drifted")
        for body in bodies:
            _require(body["material"].casefold() == native_material.casefold(), "material role substituted by another material")
            _require(type(body["model"]) is bool and body["model"] is modeled, "pending material geometry must remain explicitly non-model")
            _require(body["solve_inside"] is spec["solve_inside"], "solve_inside differs from volumetric material role")
            if not modeled:
                proof=body.get("saved_attribute_readback",{})
                _require(proof.get("saved_geometry_identity_verified") is True and proof.get("saved_nonmodel_flag_verified") is True
                    and proof.get("native_object_id")==body["object_id"] and proof.get("material")==body["material"]
                    and proof.get("solve_inside") is body["solve_inside"] and proof.get("native_setters_used") is False,
                    "pending non-model material/SolveInside requires exact saved attributes bound to the native object ID")
            _require(type(body["object_id"]) is int and body["object_id"] > 0
                     and type(body.get("face_count")) is int and body["face_count"] > 0
                     and body.get("face_id_roster_retained") is False,
                     "native identity/complete face-count readback unavailable")
            all_names.append(body["object_name"])
            all_ids.append(body["object_id"])
    _require(len(all_names) == len(set(all_names)) and len(all_ids) == len(set(all_ids)), "native objects are duplicated across assets")
    _require(all(name in observed["native_inventory"] for name in all_names), "mapped native object missing from inventory")
    return {**deepcopy(observed), "accepted": True, "mapped_object_count": len(all_names),
            "mapped_connected_solid_count": (sum(a["connected_solid_count"] for a in observed["assets"])
                                              if require_connected_components else None),
            "unmapped_native_objects": sorted(set(observed["native_inventory"]) - set(all_names)),
            "source_connected_volume_matches": source_component_matches,
            "full_geometry_verified": require_connected_components,
            "connected_component_verification_required_at_saved_reopen": not require_connected_components,
            "qualified": False, "solved": False, "converged": False, "scientifically_validated": False}


def prepare_geometry(hfss, canonical, *, backend=None, asset_paths=None, native_importer=None, geometry_checkpoint_path=None,
                     defer_connected_component_verification=False, component_probe_strategy="clipboard_clone"):
    """Import all original bodies via the sole active adapter, then place once."""
    _require(type(defer_connected_component_verification) is bool, "construction connectivity deferral requires a boolean")
    probe_options = _component_probe_options(component_probe_strategy)
    if native_importer is not None and not callable(native_importer):
        raise TypeError("Native imported geometry override must be an explicit code callback")
    _require(canonical.get("schema") == "metaclaw.hfss_model_preparation/1", "validated canonical preparation input required")
    assets = _assets(canonical)
    checked = preflight_stl_imports(assets, asset_paths)
    if backend is None:
        from .backend import load_backend
        backend = load_backend()
    _require(hfss.modeler.oeditor.GetModelUnits() == "mm", "native model units must be mm before import")
    checkpoint=None
    needs_checkpoint=any(asset["model"] is False for asset in assets)
    if needs_checkpoint:
        from .batch_worker import no_reparse
        _require(geometry_checkpoint_path is not None,"non-model physical assets require a fresh native geometry checkpoint path")
        checkpoint=Path(geometry_checkpoint_path)
        _require(checkpoint.is_absolute() and checkpoint.suffix.casefold()==".aedt" and not checkpoint.exists(),
                 "native geometry checkpoint must be a fresh absolute .aedt file")
        checkpoint=no_reparse(checkpoint)
    roles = _materials(canonical)
    material_specs = {}
    for role, raw in roles.items():
        if role == "pec":
            _require(bool(hfss.materials.exists_material("pec")), "native perfect conductor control material is unavailable")
            material_specs[role] = {"id": role, "backend_names": {"hfss": "pec"}, "domains": {"em": {}}}
            continue
        pending = role == "tpu" and any(_properties(raw).get(k) is None for k in _PROPERTIES)
        if pending:
            name = _native_material_name(role, True)
            # Distinct named native placeholder, never admitted as a physical medium.
            created = hfss.materials.exists_material(name) or hfss.materials.add_material(name)
            _require(bool(created), "could not retain named pending TPU geometry identity")
            material_specs[role] = {"id": role, "backend_names": {"hfss": name}, "domains": {"em": {}}}
        else:
            material_specs[role] = _material_spec(role, raw)
            backend.ensure_material(hfss, material_specs[role], {"units": {"length": "mm"}})
    simir = {"units": {"length": "mm"}, "materials": list(material_specs.values()), "frames": []}
    mapping, original_inventory = [], _native_inventory(hfss)
    for asset in assets:
        _require(asset["length_unit"] == "mm", "every imported asset must explicitly declare millimetres")
        _matrix(asset["transform_matrix4x4"])
        native_path = (asset_paths or {}).get(asset.get("path"), asset.get("path"))
        mesh = checked.get(asset["asset_id"])
        source = source_stl_summary(mesh.check_source(native_path)) if mesh is not None else None
        if source is not None:
            _require(_bounds_equal(source["bounds_mm"], asset["source_bounds_mm"], asset.get("bounds_tolerance_mm", 1e-4)),
                     "STL source bounds differ from retained print/installed geometry")
            if asset.get("source_triangle_count") is not None:
                _require(source["triangle_count"] == asset["source_triangle_count"], "STL source triangle count differs")
            _require(source["connected_component_count"] == asset["expected_connected_solids"],
                     "closed-edge source STL component count differs from retained connected-solid contract")
        node = {"id": asset["asset_id"], "material_slots": [{"slot": "bulk", "material_id": asset["material_role"]}]}
        if asset.get("kind") in {"box", "sphere"}:
            kind = asset["kind"]
            parameters = {"size": asset["size_mm"]} if kind == "box" else {"radius": asset["radius_mm"]}
            node["geometry"] = {"kind": kind, "parameters": parameters}
            created = getattr(backend, "create_" + kind)(hfss, node, {}, material_specs, "mm", simir)
            names = [str(created.name)]
            center = ([asset["origin_mm"][i] + asset["size_mm"][i] / 2 for i in range(3)]
                      if kind == "box" else asset["center_mm"])
            primitive_position = ([{"operation": "move", "vector": center}] if any(abs(v) > 1e-12 for v in center) else [])
            backend.apply_transform_operations(hfss, names, primitive_position, "mm")
            registered = {"primitive": kind, "parameters": parameters, "center_mm": center,
                          "imported_names": names, "verified": True}
        else:
            node["geometry"] = {"kind": "imported_asset",
                "asset": {"format": asset["format"], "path": native_path, "import_options": {"length_unit": "mm", "heal": False}},
                "expected_imported_object_types": ["solid"]}
            import_options = {"native_importer": native_importer} if native_importer is not None else {}
            if mesh is not None:
                mesh.check_source(native_path)
            registered = backend.create_imported_cad(hfss, node, {}, material_specs, "mm", simir,
                                                       Path(native_path).parent, **import_options)
            names = registered["imported_names"]
        native_inventory = _native_inventory(hfss)
        _require(all(native_inventory.get(n) == "solid" for n in names), "STL/STEP imported sheets cannot fulfill native material solids")
        operations = matrix_operations(asset["transform_matrix4x4"])
        trace = backend.apply_transform_operations(hfss, names, operations, "mm")
        for name in names:
            obj = hfss.modeler[name]
            obj.solve_inside = asset["solve_inside"]
            # PyAEDT promotes a non-model object while setting Solve Inside.
            # Set the final canonical model flag last; direct native readback
            # below verifies pending TPU remains non-model.
            obj.is_model = asset["model"]
        mapping.append({"asset_id": asset["asset_id"], "asset_path": asset.get("path"), "imported_asset_path": native_path, "object_names": names,
                        "material_role": asset["material_role"], "transform_matrix4x4": deepcopy(asset["transform_matrix4x4"]),
                        "applied_transform_count": 1, "native_transform_trace": trace, "source_geometry": source,
                        "import_registration": registered})
    asset_mapping = {"schema": SCHEMA, "assets": mapping, "inventory_before": original_inventory,
                     "inventory_after": _native_inventory(hfss)}
    checkpoint_record=None
    if needs_checkpoint:
        from .model_preparation_saved_attributes import native_project_path
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        _require(not checkpoint.exists() and hfss.save_project(str(checkpoint)) is True
            and checkpoint.is_file() and checkpoint.stat().st_size>0,"native non-model geometry checkpoint SaveAs failed")
        actual=native_project_path(hfss,checkpoint)
        _require(_native_inventory(hfss)==asset_mapping["inventory_after"],"geometry checkpoint changed the native object inventory")
        checkpoint_record={"project_path":str(actual),"project_bytes":actual.stat().st_size,
            "native_saved":True,"native_reopened":False,"geometry_only":True,"analyze_calls":0}
    observed = readback_geometry(hfss, canonical, asset_mapping, backend=backend,
        verify_connected_components=not defer_connected_component_verification,
        **probe_options,
        **({"project_path":checkpoint} if needs_checkpoint else {}))
    return {"schema": SCHEMA, "asset_mapping": asset_mapping, "geometry_readback": observed,
            "geometry_checkpoint":checkpoint_record,
            "full_geometry_verified": observed["full_geometry_verified"],
            "connected_component_verification_pending": observed["connected_component_verification_pending"],
            "material_readback": observed["material_readback"], "analyze_calls": 0, "accepted": True}


def _envelope(records):
    return [[(min if side == 0 else max)(record["bounds_mm"][side][axis] for record in records)
             for axis in range(3)] for side in range(2)]


def expected_saved_geometry(canonical, *, asset_paths=None):
    """Source-only expectations for unreceipted original-STL saved geometry.

    This route makes no claim about historical imports or transform execution.
    Installed source component envelopes must be exact signed-axis rotations,
    as in the canonical campaign compiler. Other CAD routes remain unsupported.
    """
    _require(canonical.get("schema") == "metaclaw.hfss_model_preparation/1", "validated preparation source required")
    assets = _assets(canonical)
    _require(assets and len(assets) <= 128, "saved-pose audit requires a bounded nonempty original STL roster")
    _require(len({asset["asset_id"] for asset in assets}) == len(assets), "duplicate source asset identity")
    rows = []
    for asset in assets:
        _require(asset.get("format") == "stl" and asset["length_unit"] == "mm",
                 "saved-pose audit supports original millimetre STL assets only")
        matrix = _matrix(asset["transform_matrix4x4"])
        _require(all(sum(abs(abs(matrix[row][column]) - 1.) < 1e-10 for column in range(3)) == 1
                     and all(abs(value) < 1e-10 or abs(abs(value) - 1.) < 1e-10 for value in matrix[row][:3])
                     for row in range(3)), "saved-pose audit requires exact signed-axis source component envelopes")
        path = (asset_paths or {}).get(asset["path"], asset["path"])
        _require(Path(path).is_absolute(), "saved-pose source path must be absolute")
        source = source_stl_summary(path)
        tolerance = asset.get("bounds_tolerance_mm", 1e-4)
        relative = asset.get("volume_relative_tolerance", 1e-4)
        _require(_number(tolerance) and tolerance >= 0 and _number(relative) and relative >= 0,
                 "source geometry tolerances must be explicit nonnegative numbers")
        _require(_bounds_equal(source["bounds_mm"], asset["source_bounds_mm"], tolerance), "saved-pose source bounds differ")
        _require(source["connected_component_count"] == asset["expected_connected_solids"], "saved-pose source component count differs")
        if asset.get("source_triangle_count") is not None:
            _require(source["triangle_count"] == asset["source_triangle_count"], "saved-pose source triangle count differs")
        installed = transformed_bounds(source["bounds_mm"], matrix)
        _require(asset.get("expected_bounds_mm") is not None and
                 _bounds_equal(installed, asset["expected_bounds_mm"], tolerance), "saved-pose declared installed enclosure differs")
        volume = asset.get("expected_volume_mm3") or source["volume_mm3"]
        _require(_number(volume) and volume > 0 and
                 abs(source["volume_mm3"] - volume) <= max(1e-8, volume * relative), "saved-pose declared source volume differs")
        rows.append({"asset_id": asset["asset_id"], "asset_path": asset["path"], "source_path": str(path),
            "material_role": asset["material_role"], "native_material": _native_material_name(asset["material_role"], pending=not asset["model"]),
            "model": asset["model"], "solve_inside": asset["solve_inside"], "source_geometry": source,
            "expected_transform_matrix4x4": deepcopy(matrix), "bounds_mm": installed, "expected_volume_mm3": volume,
            "bounds_tolerance_mm": tolerance, "volume_relative_tolerance": relative,
            "installed_source_components": [{**component, "bounds_mm": transformed_bounds(component["bounds_mm"], matrix)}
                                             for component in source["components"]]})
    return {"schema": "metaclaw.hfss_saved_geometry_expectation/1", "assets": rows,
            "physical_bounds_mm": _envelope(rows), "native_executed": False,
            "historical_import_flags_recorded": False, "historical_transform_execution_recorded": False}


def _verify_saved_geometry_pose(canonical, expected, observed):
    """Bind whole current native objects uniquely to complete source components."""
    _require(expected.get("schema") == "metaclaw.hfss_saved_geometry_expectation/1" and
             observed.get("schema") == SCHEMA and observed.get("units") == "mm" and observed.get("analyze_calls") == 0,
             "exact source expectation and millimetre zero-Analyze observation required")
    specs = {asset["asset_id"]: asset for asset in _assets(canonical)}
    rows = expected["assets"]
    _require([row["asset_id"] for row in rows] == list(specs), "complete ordered source expectations required")
    for row in rows:
        spec = specs[row["asset_id"]]
        _require(row["material_role"] == spec["material_role"] and row["model"] is spec["model"]
                 and row["solve_inside"] is spec["solve_inside"]
                 and row["native_material"] == _native_material_name(spec["material_role"], pending=not spec["model"])
                 and row["expected_transform_matrix4x4"] == _matrix(spec["transform_matrix4x4"])
                 and row["bounds_tolerance_mm"] == spec.get("bounds_tolerance_mm", 1e-4)
                 and row["volume_relative_tolerance"] == spec.get("volume_relative_tolerance", 1e-4),
                 "source pose expectation differs from canonical role, transform or frozen tolerances")
    inventory, bodies, probes = observed["native_inventory"], observed["objects"], observed["component_probes"]
    extras = observed["nonphysical_object_names"]
    _require(isinstance(extras, list) and len(extras) == len(set(extras)) and all(name in inventory for name in extras),
             "explicit nonphysical inventory must exist exactly once")
    names = [body["object_name"] for body in bodies]
    _require(names and len(names) == len(set(names)) and set(names) == set(inventory) - set(extras)
             and len(probes) == len(bodies), "complete current physical object coverage required")
    _require(len({body["object_id"] for body in bodies}) == len(bodies), "current native object identity is duplicated")
    verify_material_readback(canonical, observed["material_readback"])
    source_count = sum(len(row["installed_source_components"]) for row in rows)
    native_count = sum(probe["component_count"] for probe in probes)
    _require(source_count * native_count <= 1_000_000, "saved-pose component ownership exceeds bounded policy")
    assignment = {row["asset_id"]: [] for row in rows}
    minimum_tolerance = min(row["bounds_tolerance_mm"] for row in rows)
    for body, probe in zip(bodies, probes):
        _require(inventory[body["object_name"]] == body["object_type"] == "solid"
                 and type(body["object_id"]) is int and body["object_id"] > 0
                 and type(body.get("face_count")) is int and body["face_count"] > 0
                 and body.get("face_id_roster_retained") is False
                 and _number(body["volume_mm3"]) and body["volume_mm3"] > 0,
                 "every current physical object needs complete positive-solid native observations")
        pieces = probe["components"]
        _require(probe["cleanup_verified"] is True and probe["originals_modified"] is False
                 and probe["component_count"] == len(pieces) > 0
                 and all(piece["object_type"] == "solid" and _number(piece["volume_mm3"]) and piece["volume_mm3"] > 0 for piece in pieces),
                 "every current object needs complete restored native connected-volume proof")
        _require(abs(math.fsum(piece["volume_mm3"] for piece in pieces) - body["volume_mm3"])
                 <= max(1e-9, body["volume_mm3"] * 1e-7)
                 and _bounds_equal(_envelope(pieces), body["bounds_mm"], minimum_tolerance),
                 "current native components differ from their whole original object")
        candidates = []
        for row in rows:
            if (body["material"].casefold() != row["native_material"].casefold() or
                    type(body["model"]) is not bool or body["model"] is not row["model"] or
                    type(body["solve_inside"]) is not bool or body["solve_inside"] is not row["solve_inside"]):
                continue
            if all(any(_bounds_equal(piece["bounds_mm"], source["bounds_mm"], row["bounds_tolerance_mm"])
                       and abs(piece["volume_mm3"] - source["volume_mm3"])
                       <= max(1e-8, source["volume_mm3"] * row["volume_relative_tolerance"])
                       for source in row["installed_source_components"]) for piece in pieces):
                candidates.append(row["asset_id"])
        _require(len(candidates) == 1, "current whole-object source ownership is missing or ambiguous: "
                 + repr({"object_name": body["object_name"], "candidate_asset_ids": candidates}))
        if body["model"] is False:
            proof = body.get("saved_attribute_readback", {})
            _require(proof.get("saved_geometry_identity_verified") is True and proof.get("saved_nonmodel_flag_verified") is True
                     and proof.get("native_object_id") == body["object_id"] and proof.get("material") == body["material"]
                     and proof.get("solve_inside") is body["solve_inside"] and proof.get("native_setters_used") is False,
                     "pending nonmodel role needs saved attributes bound to its fresh native ID")
        assignment[candidates[0]].append((body, probe))
    assets, mapping, records, matches = [], [], [], {}
    for row in rows:
        selected = assignment[row["asset_id"]]
        _require(selected, "source asset is missing from the complete native scene")
        objects = [body for body, _ in selected]
        components = [{**piece, "native_original_object_name": body["object_name"]}
                      for body, probe in selected for piece in probe["components"]]
        matches[row["asset_id"]] = _match_source_components(specs[row["asset_id"]], row["source_geometry"], components)
        volume = math.fsum(body["volume_mm3"] for body in objects)
        bounds = _envelope(objects)
        _require(_bounds_equal(bounds, row["bounds_mm"], row["bounds_tolerance_mm"])
                 and abs(volume - row["expected_volume_mm3"]) <= max(1e-8, row["expected_volume_mm3"] * row["volume_relative_tolerance"]),
                 "complete current asset enclosure or volume differs from canonical installed source")
        assets.append({"asset_id": row["asset_id"], "objects": deepcopy(objects),
            "component_probes": [deepcopy(probe) for _, probe in selected], "connected_solid_count": len(components),
            "bounds_mm": bounds, "volume_mm3": volume, "native_face_count": sum(body["face_count"] for body in objects),
            "source_triangle_count": row["source_geometry"]["triangle_count"], "face_count_equality_required": False})
        mapping.append({"asset_id": row["asset_id"], "asset_path": row["asset_path"], "source_path": row["source_path"],
            "object_names": [body["object_name"] for body in objects], "material_role": row["material_role"],
            "expected_transform_matrix4x4": deepcopy(row["expected_transform_matrix4x4"]),
            "current_installed_pose_verified": True, "historical_transform_execution_recorded": False})
        records.extend({"name": body["object_name"], **{key: body[key] for key in ("material", "model", "solve_inside")}}
                       for body in objects)
    return {"schema": SCHEMA, "units": "mm", "accepted": True, "native_inventory": deepcopy(inventory),
        "assets": assets, "asset_mapping": {"assets": mapping}, "material_readback": deepcopy(observed["material_readback"]),
        "geometry_records": records,
        "geometry_record_order": "canonical_asset_then_current_native_inventory_order",
        "mapped_object_count": len(bodies), "mapped_connected_solid_count": native_count,
        "unmapped_native_objects": sorted(extras), "physical_bounds_mm": _envelope(bodies),
        "expected_physical_bounds_mm": deepcopy(expected["physical_bounds_mm"]),
        "source_connected_volume_matches": matches, "full_geometry_verified": True,
        "connected_components_verified": True, "connected_component_verification_pending": False,
        "current_installed_pose_verified": True, "historical_transform_execution_recorded": False,
        "historical_import_flags_recorded": False, "qualified": False, "solved": False, "converged": False,
        "scientifically_validated": False, "analyze_calls": 0}


def verify_saved_geometry_pose(canonical, expected, observed):
    """Retain source/current measurements if exact pose admission fails."""
    try:
        return _verify_saved_geometry_pose(canonical, expected, observed)
    except Exception as error:
        error.hfss_saved_geometry_pose_diagnostic = {
            "schema": "metaclaw.hfss_saved_geometry_pose_failure/1", "accepted": False,
            "current_installed_pose_verified": False, "historical_transform_execution_recorded": False,
            "source_expectation": deepcopy(expected), "native_observation": deepcopy(observed),
            "error": str(error), "analyze_calls": 0, "qualified": False}
        raise


def audit_saved_geometry_pose(hfss, canonical, *, asset_paths=None, project_path=None, nonphysical_object_names=(),
                              component_probe_strategy="clipboard_clone"):
    """Observe fresh originals and disposable probes; never reconstruct history."""
    probe_options = _component_probe_options(component_probe_strategy)
    expected = expected_saved_geometry(canonical, asset_paths=asset_paths)
    _require(hfss.modeler.oeditor.GetModelUnits() == "mm", "native model units must be mm")
    inventory = _native_inventory(hfss)
    extras = list(nonphysical_object_names)
    _require(len(extras) == len(set(extras)) and all(isinstance(name, str) and name in inventory for name in extras),
             "declared nonphysical objects must exist exactly once")
    names = [name for name in inventory if name not in extras]
    _require(names and all(inventory[name] == "solid" for name in names), "unmapped physical scene must contain only complete solids")
    context = None
    if any(_bool(hfss.modeler.oeditor.GetPropertyValue("Geometry3DAttributeTab", name, "Model")) is False for name in names):
        from .model_preparation_saved_attributes import saved_attribute_context
        context = saved_attribute_context(hfss, project_path)
    objects = [_observe_object(hfss, name, inventory, saved_context=context) for name in names]
    probes = [_components(hfss, name, saved_context=context, **probe_options) for name in names]
    _require(_native_inventory(hfss) == inventory and
             [_observe_object(hfss, name, inventory, saved_context=context) for name in names] == objects,
             "saved-pose observation changed the original native inventory, identity, geometry or roles")
    return verify_saved_geometry_pose(canonical, expected, {"schema": SCHEMA, "units": "mm", "analyze_calls": 0,
        "native_inventory": inventory, "objects": objects, "component_probes": probes,
        "nonphysical_object_names": extras, "material_readback": readback_materials(hfss, canonical)})
