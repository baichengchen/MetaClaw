"""Bounded GDS import and source-preserving SG13G2 core-layout transport.

GDS import uses an optional gdstk reader. Normal runtime reads the admitted YAML
asset; a layout reader is not silently replaced by a hand-written GDS parser.
The imported transistor correspondence is provisional until connectivity/LVS
evidence binds it to the source circuit. Layout visibility is not EM evidence.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET

import numpy as np
from metaclaw_core import yaml_io

SCHEMA = "metahz.rfic-amplifier-layout/v1"
SOURCE_REVISION = "ihp-academy-core-20260921"
CANDIDATE_REVISION = "ihp-sg13g2-routed-candidate-20260921"
ASSETS = Path(__file__).with_name("assets")
PARAMETER_BOUNDS = {
    "access_widening_um": {"min": 0.0, "max": 1.0, "unit": "um",
        "label": "TopMetal2 access-line widening", "default": 0.0},
}
MAX_SHAPES = 30000
MAX_VERTICES = 1000000
MARKER_LAYERS = frozenset((201, 202, 203, 204))


def _source_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(__file__).resolve().parents[3]).as_posix()
    except ValueError:
        return str(path)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def validate_parameters(value=None):
    value = {} if value is None else value
    if not isinstance(value, Mapping) or set(value) - set(PARAMETER_BOUNDS):
        raise ValueError("Only access_widening_um is an admitted passive layout parameter")
    result = {}
    for key, bound in PARAMETER_BOUNDS.items():
        number = _number(value.get(key, bound["default"]), key)
        if not bound["min"] <= number <= bound["max"]:
            raise ValueError(f"{key} must be in {bound['min']}..{bound['max']} um")
        result[key] = number
    return result


def _area(points):
    p = np.asarray(points, dtype=float)
    return float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) / 2)


def _clean_ring(points):
    ring = [tuple(map(float, point)) for point in points]
    if ring and ring[-1] == ring[0]:
        ring.pop()
    changed = True
    while changed and len(ring) >= 3:
        changed = False
        for i, point in enumerate(ring):
            a, b = ring[i - 1], ring[(i + 1) % len(ring)]
            if point == a or abs((point[0] - a[0]) * (b[1] - point[1]) - (point[1] - a[1]) * (b[0] - point[0])) < 1e-14:
                ring.pop(i)
                changed = True
                break
    return [list(p) for p in ring]


def _contains(point, ring):
    x, y = point
    inside = False
    for a, b in zip(ring, ring[1:] + ring[:1]):
        if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
    return inside


def polygon_regions(points, *, expected_area=None):
    """Resolve GDS keyhole bridges into outer/inner rings, preserving area.

    GDS boundaries encode holes through repeated vertices/retraced bridges.
    Cycles are separated before transforms, and collinear bridge spurs removed.
    Unsupported self-overlap fails the area check rather than filling a hole.
    """
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3 or not np.isfinite(array).all():
        raise ValueError("Invalid GDS polygon coordinates")
    stack, cycles = [], []
    for point in list(map(tuple, array)) + [tuple(array[0])]:
        if point in stack:
            index = stack.index(point)
            ring = _clean_ring(stack[index:])
            if len(ring) >= 3 and abs(_area(ring)) > 1e-15:
                cycles.append(ring)
            stack = stack[:index + 1]
        else:
            stack.append(point)
    if not cycles:
        raise ValueError("GDS polygon has no nondegenerate closed region")
    cycles.sort(key=lambda ring: abs(_area(ring)), reverse=True)
    regions = []
    for ring in cycles:
        # A vertex away from a shared bridge gives the containment test.
        containing = [r for r in regions if any(_contains(p, r["outer_um"]) for p in ring)]
        if containing:
            parent = min(containing, key=lambda r: abs(_area(r["outer_um"])))
            parent["holes_um"].append(ring if _area(ring) < 0 else list(reversed(ring)))
        else:
            regions.append({"outer_um": ring if _area(ring) > 0 else list(reversed(ring)), "holes_um": []})
    actual = sum(abs(_area(r["outer_um"])) - sum(abs(_area(h)) for h in r["holes_um"]) for r in regions)
    expected = abs(_area(array)) if expected_area is None else expected_area
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError("GDS bridge/overlap decomposition did not preserve polygon area")
    return regions


def read_technology(xml_path):
    root = ET.parse(xml_path).getroot()
    if root.tag != "Stackup" or root.get("schemaVersion") != "2.0":
        raise ValueError("Expected the admitted SG13G2 stackup v2")
    layers = root.find("ELayers")
    if layers is None or layers.get("LengthUnit") != "um":
        raise ValueError("Technology length unit must be explicit micrometers")
    materials = {}
    for row in root.findall("./Materials/Material"):
        name = row.get("Name")
        if not name or name in materials:
            raise ValueError("Technology material names must be unique")
        materials[name] = {"name": name, "type": row.get("Type"),
            "relative_permittivity": float(row.get("Permittivity", "1")),
            "conductivity_S_m": float(row.get("Conductivity", "0")),
            "loss_tangent": float(row.get("DielectricLossTangent", "0")),
            "color": "#" + row.get("Color", "808080")}
    offset = float(layers.find("./Layers/Substrate").get("Offset"))
    records = []
    for row in layers.findall("./Layers/Layer"):
        zmin, zmax = float(row.get("Zmin")), float(row.get("Zmax"))
        material = materials[row.get("Material")]
        if zmax <= zmin or not all(math.isfinite(x) for x in (zmin, zmax)):
            raise ValueError("Invalid technology layer extent")
        records.append({"gds_layer": int(row.get("Layer")), "name": row.get("Name"),
            "role": "via" if row.get("Type", "").lower() == "via" else "conductor",
            "material": row.get("Material"), "z_min_um": zmin, "thickness_um": zmax - zmin,
            "native_z_offset_um": offset, "conductivity_S_m": material["conductivity_S_m"],
            "relative_permittivity": material["relative_permittivity"], "color": material["color"]})
    dielectric = []
    z = -offset
    for row in reversed(layers.findall("./Dielectrics/Dielectric")):
        thickness = float(row.get("Thickness"))
        dielectric.append({"name": row.get("Name"), "material": row.get("Material"),
            "z_min_um": z, "thickness_um": thickness,
            **{key: materials[row.get("Material")][key] for key in ("relative_permittivity", "conductivity_S_m", "loss_tangent")},
            "lateral_bounds_um": None, "representation": "stack_definition_only"})
        z += thickness
    return {"revision_id": "academy-sg13g2-stack-20260921", "source": _source_path(xml_path),
        "unit": "um", "z_reference": "XML conductor coordinates relative to EPI top; native solver adds 153.75 um",
        "native_z_offset_um": offset, "layers": records, "dielectrics": dielectric,
        "limitations": ["Source MIM-equivalent dielectric is not a resolved physical thin-film model",
            "No substrate/air lateral extent is inferred from the core's polygon bounding box",
            "Active semiconductor layout does not establish junction geometry or carrier fields"]}


def _layer_record(layer, datatype, technology):
    matches = [row for row in technology["layers"] if row["gds_layer"] == layer]
    base = {"id": f"gds:{layer}:{datatype}", "gds_layer": layer, "datatype": datatype,
        "name": f"GDS {layer}/{datatype}", "role": "unknown", "material": None,
        "z_min_um": None, "thickness_um": None, "conductivity_S_m": None,
        "source": technology["source"], "passive_em_eligible": False}
    if layer in MARKER_LAYERS:
        base.update(name=f"EM port {layer - 200} marker", role="port_marker")
    elif datatype != 0:
        base.update(name=f"GDS {layer}/{datatype} non-drawing purpose", role="annotation")
    elif len(matches) == 1:
        base.update(matches[0])
        base["passive_em_eligible"] = base["role"] in ("conductor", "via") and base["conductivity_S_m"] > 0
        if layer == 1:
            base.update(role="device_region", passive_em_eligible=False)
    elif len(matches) > 1:
        base.update(name=" / ".join(row["name"] for row in matches), role="unknown",
            ambiguity="Multiple physical stack entries share this GDS layer; no silent material selection")
    purposes = {(1, 20): "Activ.mask", (7, 21): "nSD.block", (8, 2): "Metal1.pin", (10, 2): "Metal2.pin"}
    device_layers = {7: "nSD", 14: "pSD", 26: "TRANS", 33: "EmWind"}
    if (layer, datatype) in purposes:
        base["name"] = purposes[(layer, datatype)]
    elif datatype == 0 and layer in device_layers:
        base.update(name=device_layers[layer] + ".drawing", role="device_region", passive_em_eligible=False)
    if (layer, datatype) in purposes or layer in device_layers:
        base["purpose_evidence"] = "IHP Open PDK ihp-sg13g2/libs.tech/klayout/tech/sg13g2.lyp"
    return base


def import_gds(gds_path, technology_path, *, top_cell="50_ghz_mpa_core", source_revision=SOURCE_REVISION):
    import gdstk
    path = Path(gds_path)
    if not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError("A bounded actual GDS source file is required")
    lib = gdstk.read_gds(path)
    scale = lib.unit / 1e-6
    if not math.isfinite(scale) or scale <= 0 or lib.precision <= 0:
        raise ValueError("Invalid GDS library units")
    by_name = {cell.name: cell for cell in lib.cells}
    if top_cell not in by_name:
        raise ValueError("The selected source top cell is absent")
    tech = read_technology(technology_path)
    layers, cells = {}, []
    vertex_count = 0
    for cell in lib.cells:
        polygons, paths, references, labels = [], [], [], []
        source_polygons = [(f"polygon:{i}", polygon, "boundary") for i, polygon in enumerate(cell.polygons)]
        for i, native_path in enumerate(cell.paths):
            paths.append({"id": f"{cell.name}/path:{i}", "spine_um": (native_path.spine() * scale).tolist(),
                "widths_um": (native_path.widths() * scale).tolist(), "offsets_um": (native_path.offsets() * scale).tolist(),
                "layers": list(native_path.layers), "datatypes": list(native_path.datatypes),
                "ends": [str(v) for v in native_path.ends], "joins": [str(v) for v in native_path.joins],
                "simple_path": bool(native_path.simple_path), "polygonized_for_rendering": True})
            path_polygons = native_path.to_polygons()
            if not path_polygons:
                raise ValueError("A source path could not be polygonized without losing its geometry")
            source_polygons.extend((f"path:{i}/polygon:{j}", polygon, "path") for j, polygon in enumerate(path_polygons))
        for suffix, polygon, kind in source_polygons:
            layer_id = f"gds:{polygon.layer}:{polygon.datatype}"
            layers.setdefault(layer_id, _layer_record(polygon.layer, polygon.datatype, tech))
            points = polygon.points * scale
            vertex_count += len(points)
            regions = polygon_regions(points, expected_area=polygon.area() * scale**2)
            for j, region in enumerate(regions):
                polygons.append({"id": f"{cell.name}/{suffix}/region:{j}", "source_object_id": f"{cell.name}/{suffix}",
                    "source_kind": kind, "layer_id": layer_id, **region})
        for i, ref in enumerate(cell.references):
            repetition = ref.repetition
            offsets = repetition.get_offsets()
            references.append({"id": f"{cell.name}/reference:{i}", "cell_id": ref.cell_name,
                "origin_um": (np.asarray(ref.origin) * scale).tolist(), "rotation_deg": math.degrees(ref.rotation),
                "magnification": ref.magnification, "x_reflection": ref.x_reflection,
                "columns": repetition.columns, "rows": repetition.rows,
                "spacing_um": None if repetition.spacing is None else (np.asarray(repetition.spacing) * scale).tolist(),
                "repetition_offsets_um": (offsets * scale).tolist() if len(offsets) else [[0.0, 0.0]]})
        for i, label in enumerate(cell.labels):
            labels.append({"id": f"{cell.name}/label:{i}", "text": label.text, "origin_um": (np.asarray(label.origin) * scale).tolist(),
                "gds_layer": label.layer, "texttype": label.texttype, "rotation_deg": math.degrees(label.rotation),
                "magnification": label.magnification, "x_reflection": label.x_reflection})
        cells.append({"id": cell.name, "name": cell.name, "polygons": polygons, "paths": paths,
            "references": references, "labels": labels})
    if vertex_count > MAX_VERTICES:
        raise ValueError("GDS vertex budget exceeded")
    flat, flat_labels, instances = [], [], []
    catalog = {cell["id"]: cell for cell in cells}

    def walk(name, matrix, translation, cell_path, ancestors, instance_id=None):
        if name in ancestors or len(ancestors) > 64:
            raise ValueError("Cyclic or excessively deep GDS hierarchy")
        cell = catalog[name]
        transform = lambda ring: (np.asarray(ring) @ matrix.T + translation).tolist()
        for polygon in cell["polygons"]:
            flat.append({**polygon, "id": cell_path + "/" + polygon["id"].split("/", 1)[1],
                "cell_path": cell_path, "outer_um": transform(polygon["outer_um"]),
                "holes_um": [transform(ring) for ring in polygon["holes_um"]],
                "instance_id": instance_id, "net_id": None, "mapping": "provisional" if instance_id else "missing",
                "physical_representation": "imported_layout", "passive_em": "not_extracted"})
        if len(flat) > MAX_SHAPES:
            raise ValueError("Flattened GDS shape budget exceeded")
        for label in cell["labels"]:
            flat_labels.append({**label, "id": cell_path + "/" + label["id"].split("/", 1)[1],
                "cell_path": cell_path, "origin_um": transform([label["origin_um"]])[0]})
        for ref in cell["references"]:
            angle = math.radians(ref["rotation_deg"])
            local = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
            local = local @ np.diag([1, -1 if ref["x_reflection"] else 1]) * ref["magnification"]
            for r, offset in enumerate(ref["repetition_offsets_um"]):
                child_path = cell_path + "/" + ref["id"].split("/", 1)[1] + f"[{r}]:" + ref["cell_id"]
                is_device = ref["cell_id"].startswith("npn13G2")
                child_instance = child_path if is_device else instance_id
                instances.append({"id": child_path, "circuit_instance_id": "npn13G3" if is_device else None,
                    "cell_path": child_path, "cell_id": ref["cell_id"], "correspondence": "provisional" if is_device else "missing",
                    "evidence": ["Actual GDS hierarchy reference", "Device cell labels are retained; no LVS or net correspondence is inferred"],
                    "coverage": {"electrical_basis": "pdk_compact" if is_device else "unmodeled",
                        "physical_representation": "imported_layout", "correspondence": "provisional" if is_device else "missing",
                        "passive_em": "compact_model_boundary" if is_device else "not_extracted", "evidence": "source_only"}})
                walk(ref["cell_id"], matrix @ local,
                    matrix @ (np.asarray(ref["origin_um"]) + offset) + translation,
                    child_path, ancestors + [name], child_instance)
    walk(top_cell, np.eye(2), np.zeros(2), top_cell, [])
    points = np.concatenate([np.asarray(shape["outer_um"]) for shape in flat])
    bounds = [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())]
    return {"schema": SCHEMA, "units": {"length": "um"}, "source": {"revision_id": source_revision,
        "path": _source_path(path), "top_cell": top_cell, "library_unit_m": lib.unit, "precision_m": lib.precision,
        "reader": "gdstk", "reader_version": gdstk.__version__, "excluded_top_cells": [c.name for c in lib.top_level() if c.name != top_cell]},
        "technology": tech, "layers": sorted(layers.values(), key=lambda layer: (layer["gds_layer"], layer["datatype"])),
        "cells": cells, "flattened_shapes": flat, "labels": flat_labels, "instances": instances, "bounds_um": bounds,
        "parameters": validate_parameters(), "parameter_bounds": deepcopy(PARAMETER_BOUNDS),
        "coverage": {"scope": "Imported transistor core and access interconnect only; not a complete matched amplifier die",
            "passive_em": "not_extracted", "evidence": "source_only", "drc": "not_run", "lvs": "not_run",
            "missing_physical_structures": ["Input/output matching networks", "Full bias routing and decoupling", "External pad/package realization"]}}


@lru_cache(maxsize=1)
def _baseline():
    path = ASSETS / "core-layout.yaml"
    if not path.is_file():
        raise ValueError("The admitted source GDS layout asset has not been imported")
    value = yaml_io.read_yaml(path)
    if value.get("schema") != SCHEMA or value.get("source", {}).get("revision_id") != SOURCE_REVISION:
        raise ValueError("The admitted core-layout source revision is incompatible")
    return value


def resolve_layout(physical_parameters=None):
    parameters = validate_parameters(physical_parameters)
    result = deepcopy(_baseline())
    delta = parameters["access_widening_um"]
    result["parameters"] = parameters
    device_instances = [item for item in result["instances"] if item["circuit_instance_id"] == "npn13G3"]
    result["instance_map"] = {"npn13G3": {
        "layout_instance_ids": [item["id"] for item in device_instances],
        "electrical_basis": "pdk_compact", "physical_representation": "imported_layout",
        "correspondence": "provisional", "passive_em": "compact_model_boundary",
        "evidence": "source_only", "evidence_notes": [
            "GDS npn13G2 cell and Ae=10*1*0.07*0.90 label agree with schematic model and Nx=10",
            "No extracted net connectivity or LVS currently confirms circuit instance npn13G3",
            "Compact-model substrate and self-heating networks remain model-owned"]}}
    result['instance_map']['npn13G3']['device_parameter_identity'] = {
        'status':'confirmed', 'model':'npn13G2', 'Nx':10, 'Ny':1, 'le_m':.9e-6, 'we_m':.07e-6,
        'evidence':'Original GDS context metadata and Ae10*1*0.07*0.90 label; net correspondence remains provisional'}
    for instance_id in ("CQ1", "LQ1", "R1", "C13", "L8", "C12", "V1", "V3", "P3", "P4"):
        result["instance_map"][instance_id] = {"layout_instance_ids": [],
            "physical_representation": "external_fixture" if instance_id in ("V1", "V3", "P3", "P4", "L8", "C12") else "unavailable",
            "correspondence": "missing", "passive_em": "excluded", "evidence": "source_only",
            "evidence_notes": ["No corresponding physical structure is admitted in the imported core GDS"]}
    for instance_id in ("L8", "C12"):
        result["instance_map"][instance_id]["evidence_notes"] = [
            "Source 1uH DC feed / 1uF DC block is an external ideal bias-tee fixture, not a required on-chip device"]
    for instance_id in ("R1", "C13"):
        result["instance_map"][instance_id]["evidence_notes"].append(
            "Source core_pl_sim.sch retains R1 and C13 as separate ideal components outside the passive core SUB1")
    result["variant"] = {"kind": "source_import" if delta == 0 else "new_pdk_layout",
        "description": "Source TopMetal2 access rectangles widened symmetrically; endpoint x coordinates and source port markers preserved",
        "target": "Geometry parameter only; no impedance, inductance, DRC or EM value is inferred", "changed_source_object_ids": []}
    if delta:
        source_ids = {"50_ghz_mpa_core/polygon:1494", "50_ghz_mpa_core/polygon:1495"}
        for collection in [result["flattened_shapes"]] + [cell["polygons"] for cell in result["cells"]]:
            for shape in collection:
                if shape["source_object_id"] not in source_ids:
                    continue
                points = np.asarray(shape["outer_um"])
                if shape["layer_id"] != "gds:134:0" or len(points) != 4 or shape["holes_um"]:
                    raise ValueError("The admitted source access rectangle no longer matches")
                ymin, ymax = points[:, 1].min(), points[:, 1].max()
                if not math.isclose(ymax - ymin, 3.0, abs_tol=1e-10):
                    raise ValueError("The admitted source access trace width changed")
                points[:, 1] += np.where(points[:, 1] < (ymin + ymax) / 2, -delta / 2, delta / 2)
                shape["outer_um"] = points.tolist()
                shape["physical_representation"] = "new_pdk_layout"
                shape["mapping"] = "missing"
                shape["net_id"] = None
                shape["passive_em"] = "not_extracted"
        result["variant"]["changed_source_object_ids"] = sorted(source_ids)
    return result


get_layout = resolve_layout


def resolve_candidate_layout():
    """Separate read-only routed candidate; it does not replace the source core."""
    path=ASSETS/'routed-candidate-layout.yaml'
    if not path.is_file():
        raise ValueError('The routed candidate has not been generated')
    result=yaml_io.read_yaml(path)
    if result.get('schema')!=SCHEMA or result.get('source',{}).get('revision_id')!=CANDIDATE_REVISION or result.get('variant',{}).get('kind')!='new_pdk_layout':
        raise ValueError('Routed candidate schema/revision is incompatible')
    # Device parameter identity and route correspondence are different claims.
    source_identity=resolve_layout()['instance_map']['npn13G3']['device_parameter_identity']
    for item in result['instances']:
        if item.get('circuit_instance_id')=='npn13G3':
            result['instance_map']['npn13G3']={**item['coverage'],'layout_instance_ids':[item['id']],
                'device_parameter_identity':source_identity}
    return result


def export_variant_gds(destination, physical_parameters=None, *, passive_only=False):
    """Write the actual source or widened GDS without flattening its hierarchy.

    The passive source is the Academy's separate no-BJT input. Its exclusion is
    explicit; a passive file never stands in for an EM-resolved transistor.
    """
    import gdstk
    parameters = validate_parameters(physical_parameters)
    target = Path(destination)
    if target.exists():
        raise FileExistsError("Variant GDS export will not overwrite an existing case input")
    source = ASSETS / "gds" / ("50_ghz_mpa_core_no_BJT.gds" if passive_only else "50_ghz_mpa_core.gds")
    lib = gdstk.read_gds(source)
    scale = lib.unit / 1e-6
    delta = parameters["access_widening_um"] / scale
    expected = [np.array([[-72.46, -44.175], [-52.09, -41.175]]),
                np.array([[-32.31, -44.08], [-11.94, -41.08]])]
    matches = []
    for cell in lib.cells:
        replacement = []
        for polygon in cell.polygons:
            bbox = np.asarray(polygon.bounding_box()) * scale
            hit = polygon.layer == 134 and polygon.datatype == 0 and any(np.allclose(bbox, box, atol=1e-8, rtol=0) for box in expected)
            if hit:
                if len(polygon.points) != 4:
                    raise ValueError("Source access rectangle is no longer rectangular")
                points = polygon.points.copy()
                mid = np.mean(points[:, 1])
                points[:, 1] += np.where(points[:, 1] < mid, -delta/2, delta/2)
                changed = gdstk.Polygon(points, layer=polygon.layer, datatype=polygon.datatype)
                changed.properties = polygon.properties
                replacement.append(changed)
                matches.append(bbox.tolist())
            else:
                replacement.append(polygon)
        cell.remove(*cell.polygons)
        cell.add(*replacement)
    if len(matches) != 2:
        raise ValueError("Expected exactly two source access rectangles in native variant")
    target.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(target)
    return {"path": str(target), "source": _source_path(source), "parameters": parameters,
        "passive_only": passive_only, "changed_rectangle_count": 2 if delta else 0,
        "hierarchy_preserved": True, "markers_preserved": True, "drc": "not_run"}


def source_estimated_inductor_parameters(pdk_package_directory, target_H=96e-12):
    """Invoke the admitted PDK Tcl estimate, then bisect one geometric dimension.

    Only the original inductor_L procedure executes. The parameter shim passes
    SI values and preserves numeric precision; it supplies no inductance model.
    This is a quasistatic sizing estimate, never a native RF extraction.
    """
    import tkinter
    source=Path(pdk_package_directory)/'callbacks/inductor_cb.tcl'
    script=source.read_text(encoding='utf-8')
    start=script.index('proc inductor_L {} {')
    end=script.index('\nproc inductor_d',start)
    parameters={'nr_r':1,'w':2e-6,'s':2.1e-6,'d':15.48e-6}
    output={}
    interpreter=tkinter.Tcl()
    interpreter.createcommand('iPDK_getCurrentInst',lambda:'LQ1')
    interpreter.createcommand('iPDK_getParamValue',lambda name,cell:format(parameters[name],'.17g'))
    interpreter.createcommand('iPDK_setParamValue',lambda name,value,cell:output.__setitem__(name,float(value)) or '')
    interpreter.createcommand('Stof',lambda value:format(float(value),'.17g'))
    interpreter.createcommand('Ftos',lambda value,precision:format(float(value),'.17g'))
    interpreter.eval(script[start:end])
    def evaluate(d):
        parameters['d']=d
        interpreter.call('inductor_L')
        value=output['lEstim']
        if not math.isfinite(value) or value<=0:
            raise ValueError('Source inductor estimator returned an invalid value')
        return value
    low,high=15.48e-6,100e-6
    samples=[{'d_um':d*1e6,'estimate_H':evaluate(d)} for d in (low,high)]
    if not samples[0]['estimate_H']<=target_H<=samples[1]['estimate_H']:
        raise ValueError('Inductor target is outside the bounded source-estimator bracket')
    for _ in range(16):
        midpoint=(low+high)/2
        if evaluate(midpoint)<target_H:low=midpoint
        else:high=midpoint
    dimension=round((low+high)/2/1e-8)*1e-8  # source generator uses 10nm diameter grid
    estimate=evaluate(dimension)
    return dict(parameters={'w':'2u','s':'2.1u','nr_r':1,'d':f'{dimension*1e6:.2f}u',
                           'lEstim':format(estimate,'.17g'),'rEstim':format(output['rEstim'],'.17g')},
                estimate_H=estimate,source=_source_path(source),source_procedure='inductor_L',
                method='16 bounded bisections of source Tcl estimator, then 10nm geometric grid',
                bracket_samples=samples,source_target_H=target_H,
                qualification='Quasistatic PDK dimension estimate; no native50GHz extraction')


def generate_pdk_component_candidates(pdk_package_directory, destination):
    """Offline headless generation from unchanged IHP PCell dimension code.

    This creates separate, unrouted candidate cells. It does not silently add a
    matching network to the imported die or claim an extracted L/C/R value.
    Source GUI callbacks require Qt and have Windows Tcl path escaping issues;
    all physical dimensions here are resolved explicitly using the PDK's own
    dimension functions before its unchanged setupParams/genLayout executes.
    """
    import importlib
    import sys
    import types
    import pya
    from cni.tech import Tech
    from cni.dlo import PCellWrapper
    source = Path(pdk_package_directory).resolve()
    target = Path(destination)
    if target.exists():
        raise FileExistsError('PDK candidate output already exists')
    for relative in ('sg13_tech.py','sg13g2_tech.json','ihp/cmim_code.py','ihp/rhigh_code.py','ihp/inductor2_code.py'):
        if not (source/relative).is_file():
            raise ValueError('The complete admitted IHP PCell source subset is required')
    name='_metaclaw_rfic_admitted_pdk'
    if name in sys.modules:
        if getattr(sys.modules[name],'__path__',None) != [str(source)]:
            raise ValueError('A different PDK package is already loaded in this process')
    else:
        package=types.ModuleType(name);package.__path__=[str(source)]
        sys.modules[name]=package
    importlib.import_module(name+'.sg13_tech')
    utility=importlib.import_module(name+'.ihp.utility_functions')
    tech=Tech.get('SG13_dev')
    library=pya.Layout();library.dbu=.001
    rows=[]
    for instance,kind,target_value in [('CQ1','cmim',45e-15),('C13','cmim',100e-15),('R1','rhigh',5000.0),('LQ1','inductor2',96e-12)]:
        module=importlib.import_module(name+'.ihp.'+kind+'_code')
        wrapper=PCellWrapper(getattr(module,kind)(),tech,origPath=str(source/'ihp'/f'{kind}_code.py'))
        declarations=wrapper.get_parameters()
        parameters={p.name:p.default for p in declarations}
        estimate=None
        estimate_evidence=None
        if kind=='cmim':
            dimension=utility.CbCapCalc('lw',target_value,0,0,'cmim')
            dimension=round(dimension/5e-9)*5e-9
            if dimension<1.14e-6:
                raise ValueError('Generated capacitor violates source minimum dimensions')
            parameters.update(w=f'{dimension*1e6:.6f}u',l=f'{dimension*1e6:.6f}u',Calculate='C')
            estimate=utility.CbCapCalc('C',0,dimension,dimension,'cmim')
            parameters['C']=str(estimate)
        elif kind=='rhigh':
            width=.5e-6
            length=utility.CbResCalc('l',target_value,0,width,0,.18e-6,'rhigh')
            length=round(length/5e-9)*5e-9
            if length<.96e-6:
                raise ValueError('Generated resistor violates source minimum dimensions')
            parameters.update(w='0.50u',l=f'{length*1e6:.6f}u',Calculate='R')
            estimate=utility.CbResCalc('R',0,length,width,0,.18e-6,'rhigh')
            parameters['R']=str(estimate)
        elif kind=='inductor2':
            estimate_evidence=source_estimated_inductor_parameters(source,target_value)
            parameters.update(estimate_evidence['parameters'])
            estimate=estimate_evidence['estimate_H']
        cell=library.create_cell(instance+'_'+kind+'_candidate')
        wrapper.produce(library,[],[parameters[p.name] for p in declarations],cell)
        count=sum(1 for layer in library.layer_indices() for _ in cell.shapes(layer).each())
        if count==0 or cell.bbox().empty():
            raise ValueError(f'The source PCell did not produce {instance} geometry')
        bbox=cell.bbox()
        rows.append(dict(circuit_instance_id=instance,cell_name=cell.name,source_generator=_source_path(source/'ihp'/f'{kind}_code.py'),
            parameters=parameters,source_nominal_target=target_value,pdk_dimension_estimate=estimate,
            target_units='ohm' if kind=='rhigh' else ('F' if kind=='cmim' else 'H'),
            shape_count=count,bounds_um=[bbox.left*.001,bbox.bottom*.001,bbox.right*.001,bbox.top*.001],
            status='generated_unrouted_candidate',physical_representation='new_pdk_layout',correspondence='provisional',
            drc='not_run',lvs='not_run',em='not_extracted',
            estimate_evidence=estimate_evidence,
            limitation='Quasistatic source Tcl dimension estimate; inductance at50GHz is not extracted' if kind=='inductor2' else 'PDK dimension estimate only; not a native RF-extracted value'))
    target.parent.mkdir(parents=True,exist_ok=True)
    library.write(str(target))
    return dict(schema='metahz.rfic-pdk-component-candidates/v1',source=_source_path(source),gds=_source_path(target),
        reader='KLayout '+pya.__version__,cells=rows,connected_amplifier=False,
        boundary='Separate unplaced/unrouted PCell candidates; no complete die or circuit-EM mapping claim')
