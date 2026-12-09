"""Prototype exact shared-topology STL to faceted planar STEP translation.

The original STL remains the geometry authority. This closed AP203 serializer
emits one planar ADVANCED_FACE for every original oriented triangle, with shared
VERTEX_POINT/EDGE_CURVE topology. It performs no sewing, healing, face merging,
vertex displacement, remeshing or decimation. OCP builds/checks explicit solids;
a separate closed STEP parser reconstructs the entire topology for a second
OCP validity and per-facet check. Generic STEPControl readers are deliberately
not used because this installed binding cannot disable their default ShapeFix.

This is a format-translation prototype, not native HFSS admission. Importing is
stdlib-only. OCP is loaded only by explicit conversion in an existing CAD env.
An explicit power8 mode uses reversible construction coordinates at256 times
the original, with complete exact inverse proofs in original millimetres.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import re
import struct
import sys
import time


SCHEMA = "metaclaw.hfss_exact_faceted_step_derivative/1"
MAX_TRIANGLES = 70000
MAX_STEP_BYTES = 128*1024**2
COORDINATE_TOLERANCE_MM = 1e-9
VOLUME_RELATIVE_TOLERANCE = 1e-9
VOLUME_ABSOLUTE_TOLERANCE_MM3 = 1e-6


def _require(condition, reason):
    if not condition:
        raise ValueError("Exact faceted STEP: "+reason)


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _subtract(a, b):
    return tuple(x-y for x,y in zip(a,b))


def _unit(vector):
    magnitude = math.sqrt(sum(value*value for value in vector))
    _require(math.isfinite(magnitude) and magnitude > 0, "zero-area triangle or zero-length source edge; repair is forbidden")
    return tuple(value/magnitude for value in vector)


def _file_state(path):
    info = Path(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _construction_scale(power):
    _require(type(power) is int and power in (0, 8), "construction scale power must be exactly0 or8")
    return math.ldexp(1., power)


def _scale_fields(power):
    _construction_scale(power)
    return ({"construction_scale_power": power, "source_to_construction_scale": 256,
             "construction_to_source_scale": 0.00390625, "required_native_model_extent": 10000} if power else {})


def _construction_graph(source, power):
    """Exact power-of-two construction coordinates; the source graph stays unchanged."""
    _construction_scale(power)
    if not power:
        return source
    points = [tuple(math.ldexp(value, power) for value in point) for point in source["vertices"]]
    _require(all(math.isfinite(value) and math.ldexp(value, -power) == original
                 for point, original_point in zip(points, source["vertices"])
                 for value, original in zip(point, original_point)), "construction scaling lost an exact original coordinate")
    components = [{**component, "volume_mm3": math.ldexp(component["volume_mm3"], 3*power),
                   "bounds_mm": [[math.ldexp(value, power) for value in corner] for corner in component["bounds_mm"]]}
                  for component in source["components"]]
    return {**source, "vertices": points, "components": components}


def _source_frame_brep_rows(rows, power):
    _construction_scale(power)
    if not power:
        return rows
    return [{**row, "construction_bounds_mm": row["bounds_mm"],
             "construction_source_volume_mm3": row["source_volume_mm3"],
             "construction_brep_volume_mm3": row["brep_volume_mm3"],
             "bounds_mm": [[math.ldexp(value, -power) for value in corner] for corner in row["bounds_mm"]],
             "source_volume_mm3": math.ldexp(row["source_volume_mm3"], -3*power),
             "brep_volume_mm3": math.ldexp(row["brep_volume_mm3"], -3*power)} for row in rows]


def read_source(path, *, max_triangles=MAX_TRIANGLES):
    """Build a closed exact-coordinate topology graph, without moving points."""
    path = Path(path)
    _require(path.is_absolute() and path.is_file() and not path.is_symlink(), "absolute regular original STL required")
    _require(type(max_triangles) is int and 0 < max_triangles <= MAX_TRIANGLES, "prototype triangle bound must be1..70000")
    before = _file_state(path)
    _require(84 <= before[2] <= 84+50*max_triangles, "STL exceeds bounded binary-input policy")
    raw = path.read_bytes()
    count = struct.unpack_from("<I",raw,80)[0]
    _require(0 < count <= max_triangles and len(raw) == 84+50*count, "exact complete binary STL required")
    vertices, vertex_ids, faces, edges = [], {}, [], {}
    parents, weights = list(range(count)), [1]*count
    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    def join(a,b):
        a,b = find(a),find(b)
        if a != b:
            if weights[a] < weights[b]: a,b = b,a
            parents[b] = a
            weights[a] += weights[b]
    for ordinal in range(count):
        coords = struct.unpack_from("<9f",raw,84+ordinal*50+12)
        ids=[]
        for offset in (0,3,6):
            point=tuple(float(value) for value in coords[offset:offset+3])
            _require(all(math.isfinite(value) for value in point), "nonfinite source vertex")
            if point not in vertex_ids:
                vertex_ids[point]=len(vertices)
                vertices.append(point)
            ids.append(vertex_ids[point])
        _require(len(set(ids)) == 3, "repeated-vertex source triangle; repair is forbidden")
        a,b,c=(vertices[index] for index in ids)
        normal=_unit(_cross(_subtract(b,a),_subtract(c,a)))
        faces.append({"index":ordinal,"vertices":ids,"normal":normal})
        for start,end in zip(ids,ids[1:]+ids[:1]):
            key=(min(start,end),max(start,end))
            direction=start == key[0]
            if key not in edges:
                edges[key]={"index":len(edges),"vertices":key,"uses":[]}
            uses=edges[key]["uses"]
            _require(len(uses)<2, "source has a nonmanifold edge; repair is forbidden")
            if uses:
                _require(uses[0][1] is not direction, "source shared-edge winding is inconsistent; repair is forbidden")
                join(ordinal,uses[0][0])
            uses.append((ordinal,direction))
    _require(all(len(edge["uses"]) == 2 for edge in edges.values()), "source has open edges; sewing/sealing is forbidden")
    grouped=defaultdict(list)
    for index in range(count): grouped[find(index)].append(index)
    components=[]
    for index, face_ids in enumerate(sorted(grouped.values(),key=lambda row:row[0])):
        points=sorted({point for face in face_ids for point in faces[face]["vertices"]})
        edge_keys=sorted({(min(a,b),max(a,b)) for face in face_ids for a,b in
                          zip(faces[face]["vertices"],faces[face]["vertices"][1:]+faces[face]["vertices"][:1])})
        signed=math.fsum(sum(vertices[a][i]*_cross(vertices[b],vertices[c])[i] for i in range(3))/6
                         for a,b,c in (faces[face]["vertices"] for face in face_ids))
        _require(signed > 0 and math.isfinite(signed), "source component has nonpositive/inward signed volume; reorientation is forbidden")
        bounds=[[min(vertices[point][axis] for point in points) for axis in range(3)],
                [max(vertices[point][axis] for point in points) for axis in range(3)]]
        components.append({"index":index,"faces":face_ids,"vertices":points,"edges":edge_keys,
                           "volume_mm3":signed,"bounds_mm":bounds,"euler_characteristic":len(points)-len(edge_keys)+len(face_ids)})
        for face in face_ids: faces[face]["component"]=index
    _require(_file_state(path)==before, "source changed while reading its complete topology")
    return {"source_path":str(path),"source_file_state":before,"source_bytes":raw,
            "vertices":vertices,"faces":faces,"edges":edges,"components":components}


def _real(value):
    _require(math.isfinite(value), "nonfinite STEP numeric value")
    text=format(float(value),".17g").upper()
    if "." not in text and "E" not in text: text+=".0"
    return text


def _vector(values):
    return "("+",".join(_real(value) for value in values)+")"


def write_step(graph,path):
    """Emit explicit analytic edge/face topology, bypassing translator healing."""
    path=Path(path)
    _require(not path.exists(), "refusing to overwrite a faceted STEP derivative")
    vertex_entities, edge_entities, face_entities, solids = {}, {}, {}, []
    ordinal=100
    with path.open("x",encoding="ascii",newline="\n") as stream:
        stream.write("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Exact oriented source triangles; no repair; model preparation only'),'2;1');\n")
        stream.write("FILE_NAME('faceted-source.step','"+datetime.now(timezone.utc).isoformat(timespec="milliseconds")+"',('MetaClaw'),(''), 'explicit-topology','MetaClaw','');\n")
        stream.write("FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\nENDSEC;\nDATA;\n")
        def emit(kind,arguments):
            nonlocal ordinal
            result=ordinal;ordinal+=1
            stream.write(f"#{result}={kind}({arguments});\n")
            return result
        for component in graph["components"]:
            ci=component["index"]
            for vertex in component["vertices"]:
                point=emit("CARTESIAN_POINT","'',"+_vector(graph["vertices"][vertex]))
                vertex_entities[ci,vertex]=(point,emit("VERTEX_POINT",f"'',#{point}"))
            for first,second in component["edges"]:
                a,b=graph["vertices"][first],graph["vertices"][second]
                direction=emit("DIRECTION","'',"+_vector(_unit(_subtract(b,a))))
                vector=emit("VECTOR",f"'',#{direction},1.0")
                line=emit("LINE",f"'',#{vertex_entities[ci,first][0]},#{vector}")
                edge=emit("EDGE_CURVE",f"'',#{vertex_entities[ci,first][1]},#{vertex_entities[ci,second][1]},#{line},.T.")
                edge_entities[ci,(first,second)]=edge
            component_faces=[]
            for index in component["faces"]:
                face=graph["faces"][index];ids=face["vertices"]
                normal=emit("DIRECTION","'',"+_vector(face["normal"]))
                reference=emit("DIRECTION","'',"+_vector(_unit(_subtract(graph["vertices"][ids[1]],graph["vertices"][ids[0]]))))
                placement=emit("AXIS2_PLACEMENT_3D",f"'',#{vertex_entities[ci,ids[0]][0]},#{normal},#{reference}")
                plane=emit("PLANE",f"'',#{placement}")
                oriented=[]
                for first,second in zip(ids,ids[1:]+ids[:1]):
                    key=(min(first,second),max(first,second))
                    oriented.append(emit("ORIENTED_EDGE",f"'',*,*,#{edge_entities[ci,key]},"+(".T." if first==key[0] else ".F.")))
                loop=emit("EDGE_LOOP","'',("+",".join("#"+str(edge) for edge in oriented)+")")
                bound=emit("FACE_OUTER_BOUND",f"'',#{loop},.T.")
                entity=emit("ADVANCED_FACE",f"'triangle_{index:08d}',(#{bound}),#{plane},.T.")
                face_entities[index]={"face_entity":entity,"plane_entity":plane,"oriented_edge_entities":oriented}
                component_faces.append(entity)
            shell=emit("CLOSED_SHELL",f"'component_{ci:04d}',("+",".join("#"+str(face) for face in component_faces)+")")
            solids.append(emit("MANIFOLD_SOLID_BREP",f"'component_{ci:04d}',#{shell}"))
        stream.write("#1=APPLICATION_CONTEXT('configuration controlled 3d designs of mechanical parts and assemblies');\n")
        stream.write("#2=APPLICATION_PROTOCOL_DEFINITION('international standard','config_control_design',1994,#1);\n")
        stream.write("#3=PRODUCT_CONTEXT('',#1,'mechanical');\n#4=PRODUCT('source_facets','source_facets','',(#3));\n")
        stream.write("#5=PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE('','',#4,.NOT_KNOWN.);\n")
        stream.write("#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n#7=PRODUCT_DEFINITION('design','',#5,#6);\n")
        stream.write("#8=PRODUCT_DEFINITION_SHAPE('','',#7);\n#10=SHAPE_DEFINITION_REPRESENTATION(#8,#11);\n")
        stream.write("#11=ADVANCED_BREP_SHAPE_REPRESENTATION('',("+",".join("#"+str(solid) for solid in solids)+"),#17);\n")
        stream.write("#14=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n")
        stream.write("#15=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n#16=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n")
        stream.write("#17=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#18))GLOBAL_UNIT_ASSIGNED_CONTEXT((#14,#15,#16))REPRESENTATION_CONTEXT('',''));\n")
        stream.write("#18=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#14,'distance_accuracy_value','coordinate representation only, not physical uncertainty');\nENDSEC;\nEND-ISO-10303-21;\n")
    return {"face_entities":face_entities,"vertex_entities":vertex_entities,"edge_entities":edge_entities,
            "entity_count":ordinal-100+15,"step_bytes":path.stat().st_size}


def read_step(path,source):
    """Independently parse this closed advanced-BRep dialect and every face."""
    _require(0<Path(path).stat().st_size<=MAX_STEP_BYTES,"STEP derivative exceeds bounded byte policy")
    entities={}
    with Path(path).open("r",encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("#"):continue
            match=re.fullmatch(r"#([0-9]+)=(.*);\s*",line)
            _require(match is not None and int(match[1]) not in entities,"malformed or duplicate STEP entity")
            entities[int(match[1])]=match[2]
            _require(len(entities)<=2000000,"STEP derivative exceeds bounded entity policy")
    _require(entities.get(14)=="(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))" and
             entities.get(17)=="(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#18))GLOBAL_UNIT_ASSIGNED_CONTEXT((#14,#15,#16))REPRESENTATION_CONTEXT('',''))",
             "STEP units or representation context differ from explicit millimetres")
    def reference(value):
        _require(re.fullmatch(r"#[0-9]+",value) is not None,"exact STEP entity reference required")
        return int(value[1:])
    def extract(index,kind,pattern):
        match=re.fullmatch(kind+r"\("+pattern+r"\)",entities.get(index,""))
        _require(match is not None,"STEP "+kind+" entity has unexpected topology/geometry")
        return match
    def point(index):
        row=extract(index,"CARTESIAN_POINT",r"'',\(([^)]+)\)")
        values=tuple(float(value) for value in row[1].split(","))
        _require(len(values)==3 and all(math.isfinite(value) for value in values),"STEP point must have three finite coordinates")
        return values
    def direction(index):
        row=extract(index,"DIRECTION",r"'',\(([^)]+)\)")
        values=tuple(float(value) for value in row[1].split(","))
        _require(len(values)==3 and all(math.isfinite(value) for value in values) and
                 abs(sum(value*value for value in values)-1)<=1e-12,"STEP direction must be an explicit unit vector")
        return values
    observed_faces={};observed_edges={};observed_vertices={};component_rows=[]
    solid_ids=[index for index,text in entities.items() if text.startswith("MANIFOLD_SOLID_BREP(")]
    _require(len(solid_ids)==len(source["components"]),"STEP solid count differs from source components")
    for ci,solid in enumerate(solid_ids):
        shell_id=int(extract(solid,"MANIFOLD_SOLID_BREP",r"'component_[0-9]+',#([0-9]+)")[1])
        shell=extract(shell_id,"CLOSED_SHELL",r"'component_[0-9]+',\(([^)]+)\)")
        face_ids=[reference(value) for value in shell[1].split(",")]
        indices=[]
        for face_id in face_ids:
            face=extract(face_id,"ADVANCED_FACE",r"'triangle_([0-9]+)',\(#([0-9]+)\),#([0-9]+),\.T\.")
            index,bound_id,plane_id=(int(face[group]) for group in (1,2,3))
            _require(index not in observed_faces and index<len(source["faces"]),"extra/duplicate STEP triangle face")
            bound=extract(bound_id,"FACE_OUTER_BOUND",r"'',#([0-9]+),\.T\.")
            loop=extract(int(bound[1]),"EDGE_LOOP",r"'',\(([^)]+)\)")
            edge_refs=[reference(value) for value in loop[1].split(",")]
            _require(len(edge_refs)==3,"every STEP triangle must have exactly three oriented edges")
            points=[];ids=[];last=None;edge_keys=[]
            for oe in edge_refs:
                oriented=extract(oe,"ORIENTED_EDGE",r"'',\*,\*,#([0-9]+),(\.T\.|\.F\.)")
                edge_id=int(oriented[1]);forward=oriented[2]==".T."
                edge=extract(edge_id,"EDGE_CURVE",r"'',#([0-9]+),#([0-9]+),#([0-9]+),\.T\.")
                va,vb,line_id=(int(edge[group]) for group in (1,2,3))
                pa,pb=(point(int(extract(vertex,"VERTEX_POINT",r"'',#([0-9]+)")[1])) for vertex in (va,vb))
                line=extract(line_id,"LINE",r"'',#([0-9]+),#([0-9]+)")
                vector=extract(int(line[2]),"VECTOR",r"'',#([0-9]+),1\.0")
                line_point,line_direction=point(int(line[1])),direction(int(vector[1]))
                _require(line_point==pa and sum(a*b for a,b in zip(line_direction,_unit(_subtract(pb,pa))))>=1-1e-12,
                         "STEP edge curve no longer follows its exact source vertex pair")
                a,b=(pa,pb) if forward else (pb,pa)
                ai,bi=(va,vb) if forward else (vb,va)
                _require(last is None or last==ai,"STEP edge loop is not connected by identical shared vertices")
                points.append(a);ids.append(ai);last=bi
                observed_vertices[va]=pa;observed_vertices[vb]=pb
                observed_edges.setdefault(edge_id,{"vertices":(va,vb),"uses":[]})["uses"].append((index,forward))
                edge_keys.append(edge_id)
            _require(last==ids[0],"STEP triangle wire is open")
            expected=source["faces"][index]
            expected_points=[source["vertices"][vertex] for vertex in expected["vertices"]]
            _require(ci==expected["component"] and points==expected_points,"STEP facet vertex coordinates, order or component differ from the source")
            placement=extract(int(extract(plane_id,"PLANE",r"'',#([0-9]+)")[1]),"AXIS2_PLACEMENT_3D",r"'',#([0-9]+),#([0-9]+),#([0-9]+)")
            origin,normal,reference_direction=point(int(placement[1])),direction(int(placement[2])),direction(int(placement[3]))
            _require(origin==points[0] and sum(a*b for a,b in zip(normal,expected["normal"]))>=1-1e-12 and
                     abs(sum(a*b for a,b in zip(normal,reference_direction)))<=1e-12,
                     "STEP triangle plane orientation/reference changed")
            distances=[abs(sum(normal[axis]*(vertex[axis]-origin[axis]) for axis in range(3))) for vertex in points]
            _require(max(distances)<=COORDINATE_TOLERANCE_MM,"STEP plane does not contain all original triangle vertices")
            observed_faces[index]={"index":index,"component":ci,"points":points,"vertex_entities":ids,
                "edge_entities":edge_keys,"normal":normal,"reference_direction":reference_direction,
                "plane_origin":origin,"face_entity":face_id,"maximum_plane_distance_mm":max(distances)}
            indices.append(index)
        _require(indices==source["components"][ci]["faces"],"STEP closed shell has missing/extra/reordered source facets")
        component_rows.append(indices)
    _require(set(observed_faces)==set(range(len(source["faces"]))) and
             len([text for text in entities.values() if text.startswith("ADVANCED_FACE(")])==len(observed_faces),
             "STEP facet inventory is incomplete or contains unreferenced extra faces")
    _require(len(observed_edges)==sum(len(component["edges"]) for component in source["components"]) and
             len(observed_vertices)==sum(len(component["vertices"]) for component in source["components"]) and
             all(len(edge["uses"])==2 and edge["uses"][0][1] is not edge["uses"][1][1] for edge in observed_edges.values()),
             "STEP shared-edge/vertex topology changed or ceased to be a consistently oriented closed manifold")
    _require(len([text for text in entities.values() if text.startswith("EDGE_CURVE(")])==len(observed_edges) and
             len([text for text in entities.values() if text.startswith("VERTEX_POINT(")])==len(observed_vertices),
             "STEP contains unreferenced/extra topology")
    root=extract(11,"ADVANCED_BREP_SHAPE_REPRESENTATION",r"'',\(([^)]+)\),#17")
    _require([reference(value) for value in root[1].split(",")]==solid_ids,"STEP representation omits or adds a material solid")
    return {"faces":observed_faces,"edges":observed_edges,"vertices":observed_vertices,"components":component_rows,"step_entity_count":len(entities),
            "solid_count":len(solid_ids),"face_count":len(observed_faces),"edge_count":len(observed_edges),"vertex_count":len(observed_vertices)}


def validate_faceted_derivative(source_path,step_path,*,conversion_receipt_path,facet_evidence_path,
                               independent_schema_receipt_path,source_authority_path=None,construction_scale_power=0):
    """Pure stdlib staged-source admission for ONE support import diagnostic.

    The caller supplies the original authority separately when staging changed
    the physical paths. File binding remains the existing snapshot manifest's
    responsibility. All source triangles, STEP geometry and full saved facet
    evidence are independently reparsed here. This does not admit a physical
    campaign case or establish what HFSS imported.
    """
    def unique_object(pairs):
        result={}
        for key,value in pairs:
            _require(key not in result,"duplicate JSON field in derivative evidence")
            result[key]=value
        return result
    def load(path,maximum):
        _require(0<Path(path).stat().st_size<=maximum,"derivative receipt exceeds bounded byte policy")
        with Path(path).open(encoding="utf-8") as stream:return json.load(stream,object_pairs_hook=unique_object)
    _construction_scale(construction_scale_power)
    graph=read_source(source_path)
    construction=_construction_graph(graph,construction_scale_power)
    parsed=read_step(step_path,construction)
    report=load(conversion_receipt_path,2*1024**2)
    schema=load(independent_schema_receipt_path,2*1024**2)
    _require(type(report.get("construction_scale_power",0)) is int and
             report.get("construction_scale_power",0)==construction_scale_power,
             "derivative construction scale differs from the explicit descriptor")
    scale_fields=_scale_fields(construction_scale_power)
    if construction_scale_power:
        _require(all(report.get(key)==value for key,value in scale_fields.items()) and
                 report.get("exact_construction_inverse_normalization_verified") is True,
                 "conditioned derivative lacks exact inverse source-frame normalization proof")
    else:
        _require(not any(key in report for key in ("source_to_construction_scale","construction_to_source_scale")),
                 "ordinary derivative cannot claim conditioned construction scales")
    authority=Path(source_authority_path or source_path)
    _require(report.get("schema")==SCHEMA and report.get("accepted") is True and report.get("length_unit")=="mm",
             "accepted exact faceted derivative receipt required")
    _require(report.get("cad_environment",{}).get("cadquery_ocp")=="7.9.3.1.1","derivative OCP evidence tuple differs from the inspected existing CAD environment")
    _require(Path(report.get("source_path",""))==authority,"derivative receipt is not bound to the explicit original STL authority")
    _require(all(report.get(key) is True for key in ("source_remains_authority","derivative_explicit",
             "strict_oriented_facet_identity_verified","source_unchanged")) and
             all(report.get(key) is False for key in ("native_hfss_admitted","external_general_step_reader_verified",
             "sewing_healing_merge_decimation_applied","qualified","scientifically_validated")) and report.get("analyze_calls")==0,
             "derivative evidence must preserve unqualified, no-repair, original-authority status")
    thresholds={"vertex_coordinate_error_mm":0.,"plane_distance_mm":COORDINATE_TOLERANCE_MM,
                "volume_relative":VOLUME_RELATIVE_TOLERANCE,"volume_absolute_mm3":VOLUME_ABSOLUTE_TOLERANCE_MM3}
    _require(report.get("numerical_verification_thresholds")==thresholds,"derivative evidence changed frozen exactness thresholds")
    _require(report.get("source_triangle_count")==len(graph["faces"]) and report.get("source_coordinate_count")==len(graph["vertices"]) and
             report.get("component_count")==len(graph["components"]) and report.get("source_bytes")==len(graph["source_bytes"]) and
             report.get("step_bytes")==Path(step_path).stat().st_size and report.get("facet_identity_rows")==len(graph["faces"]),
             "derivative receipt source/STEP/full-facet inventory differs from the actual files")
    expected_counts={key:parsed[key] for key in ("solid_count","face_count","edge_count","vertex_count")}
    _require(report.get("shared_topology_counts")==expected_counts,"derivative receipt topology inventory differs from the actual source and STEP")
    for category in ("constructed_brep_components","reconstructed_brep_components"):
        rows=report.get(category,[])
        _require(len(rows)==len(graph["components"]),"no-fix BRep component evidence is incomplete")
        for component,row in zip(graph["components"],rows):
            counts={"faces":len(component["faces"]),"edges":len(component["edges"]),"vertices":len(component["vertices"])}
            measured=row.get("brep_volume_mm3")
            _require(row.get("component_index")==component["index"] and row.get("brep_check_valid") is True and
                     row.get("all_oriented_facets_verified") is True and row.get("counts")==counts and
                     row.get("bounds_mm")==component["bounds_mm"] and row.get("source_volume_mm3")==component["volume_mm3"] and
                     row.get("source_euler_characteristic")==component["euler_characteristic"] and
                     row.get("brep_euler_characteristic")==component["euler_characteristic"] and
                     isinstance(measured,(int,float)) and measured>0 and
                     math.isclose(measured,component["volume_mm3"],rel_tol=VOLUME_RELATIVE_TOLERANCE,abs_tol=VOLUME_ABSOLUTE_TOLERANCE_MM3),
                     "no-fix BRep per-component facet/topology/bounds/volume proof differs from actual original STL")
            if construction_scale_power:
                conditioned=construction["components"][component["index"]]
                _require(row.get("construction_bounds_mm")==conditioned["bounds_mm"] and
                         row.get("construction_source_volume_mm3")==conditioned["volume_mm3"] and
                         type(row.get("construction_brep_volume_mm3")) in (int,float) and
                         math.isfinite(row["construction_brep_volume_mm3"]) and
                         math.ldexp(row["construction_brep_volume_mm3"],-3*construction_scale_power)==measured,
                         "conditioned BRep evidence does not normalize exactly to original source bounds/volume")
    _require(schema.get("occt_schema_read_succeeded") is True and schema.get("syntax_and_semantic_failures")==0 and
             schema.get("checks")==[] and schema.get("shape_transfer_invoked") is False and schema.get("shape_fix_invoked") is False and
             schema.get("imported_geometry_qualified") is False and schema.get("full_oriented_facet_identity_schema_verified") is True and
             schema.get("verified_facet_count")==len(graph["faces"]) and schema.get("step_model_entity_count")==parsed["step_entity_count"] and schema.get("topology_counts")=={
                 "faces":parsed["face_count"],"edges":parsed["edge_count"],"vertices":parsed["vertex_count"],"solids":parsed["solid_count"]},
             "independent OCCT STEP schema/all-facet evidence is missing or does not match the actual derivative")
    _require(type(schema.get("construction_scale_power",0)) is int and
             schema.get("construction_scale_power",0)==construction_scale_power and
             all(schema.get(key)==value for key,value in scale_fields.items()),
             "independent schema reader construction scale differs")
    proof=Path(facet_evidence_path)
    _require(0<proof.stat().st_size<=128*1024**2,"complete facet identity evidence exceeds bounded byte policy")
    row_count=0
    with proof.open(encoding="utf-8") as stream:
        for index,line in enumerate(stream):
            _require(index<len(graph["faces"]) and len(line)<=16384,"extra/oversized full-facet evidence row")
            row=json.loads(line,object_pairs_hook=unique_object)
            source=graph["faces"][index];observed=parsed["faces"][index]
            expected=[list(graph["vertices"][vertex]) for vertex in source["vertices"]]
            actual=row.get("reopened_brep_vertices_mm")
            plane_distance=math.ldexp(observed["maximum_plane_distance_mm"],-construction_scale_power)
            _require(row.get("source_triangle_index")==index and row.get("component_index")==source["component"] and
                     row.get("source_vertex_ids")==source["vertices"] and row.get("source_vertices_mm")==expected and
                     row.get("step_face_entity")==observed["face_entity"] and row.get("step_vertex_entities")==observed["vertex_entities"] and
                     row.get("step_edge_entities")==observed["edge_entities"] and
                     any(actual==expected[shift:]+expected[:shift] for shift in range(3)) and row.get("maximum_vertex_error_mm")==0 and
                     row.get("maximum_plane_distance_mm")==plane_distance and
                     all(row.get(key) is True for key in ("planar_face_verified","linear_edges_verified","oriented_triangle_identity_verified")),
                     f"full-facet evidence row {index} no longer identifies the exact original triangle and STEP topology")
            if construction_scale_power:
                conditioned=[list(construction["vertices"][vertex]) for vertex in source["vertices"]]
                reopened=row.get("reopened_construction_brep_vertices_mm")
                _require(row.get("construction_source_vertices_mm")==conditioned and isinstance(reopened,list)
                         and any(reopened==conditioned[shift:]+conditioned[:shift] for shift in range(3))
                         and [[math.ldexp(value,-construction_scale_power) for value in point] for point in reopened]==actual
                         and row.get("construction_maximum_plane_distance_mm")==observed["maximum_plane_distance_mm"]
                         and row.get("exact_inverse_normalization_verified") is True,
                         f"conditioned full-facet evidence row {index} does not preserve exact original coordinates")
            row_count+=1
    _require(row_count==len(graph["faces"]),"complete full-facet identity evidence is truncated")
    _require(Path(source_path).read_bytes()==graph["source_bytes"] and _file_state(source_path)==graph["source_file_state"],
             "staged original STL changed during derivative validation")
    return {"schema":"metaclaw.hfss_exact_faceted_step_support_diagnostic/1",**scale_fields,"static_derivative_validated":True,
            "support_diagnostic_only":True,"physical_condition_admitted":False,"native_hfss_admitted":False,"analyze_calls":0,
            "source_path":str(source_path),"source_authority_path":str(authority),"derivative_path":str(step_path),"length_unit":"mm",
            "full_oriented_facet_evidence_rows":row_count,"expected_native_topology_counts":expected_counts,
            "source_components":[{"component_index":row["index"],"bounds_mm":row["bounds_mm"],"volume_mm3":row["volume_mm3"],
                "face_count":len(row["faces"]),"edge_count":len(row["edges"]),"vertex_count":len(row["vertices"]),
                "euler_characteristic":row["euler_characteristic"]} for row in graph["components"]],
            "required_native_readback":["all_native_objects","solid_and_connected_component_counts","every_component_bounds_and_volume",
                "exact_planar_facet_count","material_role_and_solve_inside","save_close_reopen_and_repeat_readback"],
            "sewing_healing_merge_decimation_applied":False,"source_remains_authority":True}


def _ocp():
    import OCP
    from OCP.BRep import BRep_Builder,BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex,BRepBuilderAPI_MakeEdge,BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepAdaptor import BRepAdaptor_Surface,BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools,BRepTools_WireExplorer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Pnt,gp_Dir,gp_Ax3,gp_Pln
    from OCP.TopoDS import TopoDS,TopoDS_Wire,TopoDS_Shell,TopoDS_Solid
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopAbs import TopAbs_FACE,TopAbs_EDGE,TopAbs_VERTEX,TopAbs_FORWARD
    from OCP.GeomAbs import GeomAbs_Plane,GeomAbs_Line
    _require(importlib.metadata.version("cadquery-ocp")=="7.9.3.1.1","only the inspected existing OCP7.9.3.1.1 CAD tuple is admitted")
    return locals()


def check_step_schema(path,source=None,*,construction_scale_power=0):
    """Independent OCCT syntax/semantic parsing; never transfer/fix a shape.

    This verifies the general STEP reader accepts the schema, but deliberately
    does not invoke TransferRoots, OneShape or any ShapeProcess/Fix operation.
    It cannot establish the topology a general translator or HFSS will import.
    """
    _construction_scale(construction_scale_power)
    _require(not construction_scale_power or source is not None,"conditioned schema verification requires the original source graph")
    if source is not None:source=_construction_graph(source,construction_scale_power)
    _require(0<Path(path).stat().st_size<=MAX_STEP_BYTES,"STEP derivative exceeds bounded byte policy")
    _ocp()
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.StepShape import StepShape_AdvancedFace,StepShape_EdgeLoop,StepShape_EdgeCurve,StepShape_VertexPoint,StepShape_ManifoldSolidBrep
    from OCP.StepGeom import StepGeom_CartesianPoint,StepGeom_Plane
    reader=STEPControl_Reader()
    _require(reader.ReadFile(str(path))==IFSelect_ReturnStatus.IFSelect_RetDone,
             "independent OCCT STEP schema parser rejected the derivative")
    checks=reader.WS().ModelCheckList(True);checks.Start();rows=[]
    while checks.More():
        check=checks.Value()
        rows.append({"entity_number":checks.Number(),
                     "failures":[check.CFail(index) for index in range(1,check.NbFails()+1)],
                     "warnings":[check.CWarning(index) for index in range(1,check.NbWarnings()+1)]})
        checks.Next()
    _require(not any(row["failures"] for row in rows),"independent OCCT STEP schema has semantic failures: "+json.dumps(rows))
    model=reader.WS().Model()
    result={**_scale_fields(construction_scale_power),"occt_schema_read_succeeded":True,"syntax_and_semantic_failures":0,"checks":rows,
            "step_model_entity_count":model.NbEntities(),"shape_transfer_invoked":False,
            "shape_fix_invoked":False,"imported_geometry_qualified":False}
    if source is not None:
        counts={"faces":0,"edges":0,"vertices":0,"solids":0};seen=set()
        for entity_index in range(1,model.NbEntities()+1):
            entity=model.Value(entity_index)
            if isinstance(entity,StepShape_EdgeCurve):counts["edges"]+=1
            if isinstance(entity,StepShape_VertexPoint):counts["vertices"]+=1
            if isinstance(entity,StepShape_ManifoldSolidBrep):counts["solids"]+=1
            if not isinstance(entity,StepShape_AdvancedFace):continue
            counts["faces"]+=1
            name=entity.Name().ToCString()
            _require(re.fullmatch(r"triangle_[0-9]+",name) is not None,"independent STEP reader found an unnamed source facet")
            index=int(name.split("_")[1])
            _require(index not in seen and index<len(source["faces"]),"independent STEP reader found an extra/duplicate facet")
            seen.add(index)
            _require(entity.NbBounds()==1 and entity.SameSense() and isinstance(entity.FaceGeometry(),StepGeom_Plane),
                     "independent STEP reader face is not one forward planar triangle")
            bound=entity.BoundsValue(1);loop=bound.Bound()
            _require(bound.Orientation() and isinstance(loop,StepShape_EdgeLoop) and loop.NbEdgeList()==3,
                     "independent STEP reader did not retain three oriented edges per facet")
            observed=[]
            for local in range(1,4):
                oriented=loop.EdgeListValue(local);edge=oriented.EdgeElement()
                _require(isinstance(edge,StepShape_EdgeCurve) and edge.SameSense(),"independent STEP edge geometry/orientation changed")
                vertex=edge.EdgeStart() if oriented.Orientation() else edge.EdgeEnd()
                _require(isinstance(vertex,StepShape_VertexPoint) and isinstance(vertex.VertexGeometry(),StepGeom_CartesianPoint),
                         "independent STEP reader did not retain explicit vertex points")
                point=vertex.VertexGeometry()
                _require(point.NbCoordinates()==3,"independent STEP reader found non-Cartesian3D source coordinates")
                observed.append(tuple(point.CoordinatesValue(axis) for axis in range(1,4)))
            expected=[source["vertices"][vertex] for vertex in source["faces"][index]["vertices"]]
            _require(observed==expected,"independent STEP reader changed an oriented triangle or its exact coordinates")
        expected_counts={"faces":len(source["faces"]),"edges":sum(len(row["edges"]) for row in source["components"]),
                         "vertices":sum(len(row["vertices"]) for row in source["components"]),"solids":len(source["components"])}
        _require(counts==expected_counts and seen==set(range(len(source["faces"]))),"independent STEP reader topology inventory differs from source")
        result.update(full_oriented_facet_identity_schema_verified=True,verified_facet_count=len(seen),topology_counts=counts)
    return result


def build_and_check(graph,*,step_graph=None,proof_stream=None,deadline=None,progress=None,
                    original_source=None,construction_scale_power=0):
    """Create explicitly shared source topology, never sewing separate faces."""
    _construction_scale(construction_scale_power)
    _require(not construction_scale_power or original_source is not None,"conditioned facet proof requires the original source graph")
    api=_ocp();builder=api["BRep_Builder"]();summaries=[]
    for component in graph["components"]:
        ci=component["index"];vertices={};edges={};faces={}
        reconstructed_vertices={}
        if step_graph is not None:
            # Build this map once, rather than scanning every facet per vertex.
            # Distinct source components retain distinct native topology even if
            # they have a point at the same Cartesian coordinate.
            for face_index in component["faces"]:
                observed=step_graph["faces"][face_index]
                for local,index in enumerate(graph["faces"][face_index]["vertices"]):
                    row=(observed["vertex_entities"][local],observed["points"][local])
                    _require(index not in reconstructed_vertices or reconstructed_vertices[index]==row,
                             "STEP does not reuse one identical vertex entity for each source component vertex")
                    reconstructed_vertices[index]=row
        def timed(stage,index):
            if deadline is not None:_require(time.monotonic()<deadline,"bounded CAD conversion deadline exhausted")
            if progress and index%4096==0:progress(stage,index)
        for index in component["vertices"]:
            xyz=graph["vertices"][index]
            if step_graph is not None:
                _require(index in reconstructed_vertices and reconstructed_vertices[index][1]==xyz,
                         "STEP reconstructed vertex differs from the exact source")
                xyz=reconstructed_vertices[index][1]
            vertices[index]=api["BRepBuilderAPI_MakeVertex"](api["gp_Pnt"](*xyz)).Vertex()
        for index,(a,b) in enumerate(component["edges"]):
            timed("edges",index)
            maker=api["BRepBuilderAPI_MakeEdge"](vertices[a],vertices[b])
            _require(maker.IsDone(),f"exact source edge {a},{b} cannot be constructed without repair")
            edges[a,b]=maker.Edge()
        shell=api["TopoDS_Shell"]();builder.MakeShell(shell)
        for counter,index in enumerate(component["faces"]):
            timed("faces",counter)
            source=graph["faces"][index];ids=source["vertices"]
            a,b,c=[graph["vertices"][vertex] for vertex in ids]
            normal=source["normal"] if step_graph is None else step_graph["faces"][index]["normal"]
            reference=_unit(_subtract(b,a)) if step_graph is None else step_graph["faces"][index]["reference_direction"]
            plane=api["gp_Pln"](api["gp_Ax3"](api["gp_Pnt"](*a),api["gp_Dir"](*normal),api["gp_Dir"](*reference)))
            wire=api["TopoDS_Wire"]();builder.MakeWire(wire)
            for start,end in zip(ids,ids[1:]+ids[:1]):
                edge=edges[min(start,end),max(start,end)]
                if start>end:edge=api["TopoDS"].Edge_s(edge.Reversed())
                builder.Add(wire,edge)
            wire.Closed(True)
            maker=api["BRepBuilderAPI_MakeFace"](plane,wire,True)
            _require(maker.IsDone(),f"source facet {index} cannot form one planar face without repair")
            face=maker.Face();faces[index]=face;builder.Add(shell,face)
        shell.Closed(True)
        solid=api["TopoDS_Solid"]();builder.MakeSolid(solid);builder.Add(solid,shell)
        timed("brep_check",0)
        _require(api["BRepCheck_Analyzer"](solid,True).IsValid(),f"component {ci} fails BRepCheck; no healing is permitted")
        counts={}
        measured_bounds=None
        for name,kind,expected in (("faces",api["TopAbs_FACE"],len(component["faces"])),("edges",api["TopAbs_EDGE"],len(component["edges"])),
                                   ("vertices",api["TopAbs_VERTEX"],len(component["vertices"]))):
            mapping=api["TopTools_IndexedMapOfShape"]();api["TopExp"].MapShapes_s(solid,kind,mapping)
            _require(mapping.Extent()==expected,f"component {ci} {name} were merged, split, omitted or duplicated")
            counts[name]=mapping.Extent()
            if name=="vertices":
                points=[api["BRep_Tool"].Pnt_s(api["TopoDS"].Vertex_s(mapping.FindKey(index)))
                        for index in range(1,mapping.Extent()+1)]
                measured_bounds=[[min((point.X(),point.Y(),point.Z())[axis] for point in points) for axis in range(3)],
                                 [max((point.X(),point.Y(),point.Z())[axis] for point in points) for axis in range(3)]]
                _require(measured_bounds==component["bounds_mm"],"native BRep vertex bounds differ from exact source bounds")
        for counter,index in enumerate(component["faces"]):
            timed("facet_identity",counter)
            face=faces[index];wire=api["BRepTools"].OuterWire_s(face)
            explorer=api["BRepTools_WireExplorer"](wire,face);measured=[]
            while explorer.More():
                _require(api["BRepAdaptor_Curve"](explorer.Current()).GetType()==api["GeomAbs_Line"],"a source triangle edge became curved")
                point=api["BRep_Tool"].Pnt_s(explorer.CurrentVertex());measured.append((point.X(),point.Y(),point.Z()))
                explorer.Next()
            expected=[graph["vertices"][vertex] for vertex in graph["faces"][index]["vertices"]]
            _require(len(measured)==3 and any(measured==expected[shift:]+expected[:shift] for shift in range(3)),
                     f"source facet {index} oriented vertices changed")
            surface=api["BRepAdaptor_Surface"](face)
            _require(surface.GetType()==api["GeomAbs_Plane"] and face.Orientation()==api["TopAbs_FORWARD"],"source facet must remain one forward oriented planar triangle")
            direction=surface.Plane().Axis().Direction();normal=(direction.X(),direction.Y(),direction.Z())
            _require(sum(a*b for a,b in zip(normal,graph["faces"][index]["normal"]))>=1-1e-12,"source facet normal/winding changed")
            if proof_stream is not None:
                observed=step_graph["faces"][index]
                record={"source_triangle_index":index,"component_index":ci,
                    "source_vertex_ids":graph["faces"][index]["vertices"],"source_vertices_mm":expected,
                    "step_face_entity":observed["face_entity"],"step_vertex_entities":observed["vertex_entities"],"step_edge_entities":observed["edge_entities"],
                    "reopened_brep_vertices_mm":measured,"maximum_vertex_error_mm":0.,
                    "maximum_plane_distance_mm":observed["maximum_plane_distance_mm"],
                    "planar_face_verified":True,"linear_edges_verified":True,"oriented_triangle_identity_verified":True}
                if construction_scale_power:
                    source_points=[original_source["vertices"][vertex] for vertex in graph["faces"][index]["vertices"]]
                    normalized=[tuple(math.ldexp(value,-construction_scale_power) for value in point) for point in measured]
                    _require(any(normalized==source_points[shift:]+source_points[:shift] for shift in range(3)),
                             "conditioned BRep facet does not inverse-normalize exactly to its original source")
                    record.update(construction_source_vertices_mm=expected,reopened_construction_brep_vertices_mm=measured,
                        construction_maximum_plane_distance_mm=observed["maximum_plane_distance_mm"],
                        source_vertices_mm=source_points,reopened_brep_vertices_mm=normalized,
                        maximum_plane_distance_mm=math.ldexp(observed["maximum_plane_distance_mm"],-construction_scale_power),
                        exact_inverse_normalization_verified=True)
                proof_stream.write(json.dumps(record,separators=(",",":"))+"\n")
        volume=api["GProp_GProps"]();api["BRepGProp"].VolumeProperties_s(solid,volume)
        measured_volume=volume.Mass()
        _require(measured_volume>0 and math.isclose(measured_volume,component["volume_mm3"],rel_tol=VOLUME_RELATIVE_TOLERANCE,abs_tol=VOLUME_ABSOLUTE_TOLERANCE_MM3),
                 f"component {ci} exact source/native volume differs")
        summaries.append({"component_index":ci,"brep_check_valid":True,"source_volume_mm3":component["volume_mm3"],
            "brep_volume_mm3":measured_volume,"bounds_mm":measured_bounds,"counts":counts,
            "source_euler_characteristic":component["euler_characteristic"],
            "brep_euler_characteristic":counts["vertices"]-counts["edges"]+counts["faces"],"all_oriented_facets_verified":True})
    return summaries


def convert(source_path,output_dir,*,max_triangles=MAX_TRIANGLES,timeout_seconds=600,construction_scale_power=0):
    """One bounded source asset, direct files, no original mutation or native API."""
    _construction_scale(construction_scale_power)
    source=Path(source_path);output=Path(output_dir)
    _require(output.is_absolute() and not output.exists(),"fresh absolute derivative output directory required")
    _require(type(timeout_seconds) is int and 1<=timeout_seconds<=1800,"CAD prototype deadline must be1..1800seconds")
    output.mkdir(parents=True)
    began=time.monotonic();deadline=began+timeout_seconds
    report={"schema":SCHEMA,**_scale_fields(construction_scale_power),"created_at":datetime.now(timezone.utc).isoformat(timespec="milliseconds"),"accepted":False,
        "source_path":str(source),"length_unit":"mm","source_remains_authority":True,"derivative_explicit":True,
        "native_hfss_admitted":False,"external_general_step_reader_verified":False,"analyze_calls":0,
        "sewing_healing_merge_decimation_applied":False,"qualified":False,"scientifically_validated":False,
        "numerical_verification_thresholds":{"vertex_coordinate_error_mm":0.,"plane_distance_mm":COORDINATE_TOLERANCE_MM,
             "volume_relative":VOLUME_RELATIVE_TOLERANCE,"volume_absolute_mm3":VOLUME_ABSOLUTE_TOLERANCE_MM3}}
    def progress(stage,index):
        _require(time.monotonic()<deadline,"bounded CAD conversion deadline exhausted")
        print(json.dumps({"stage":stage,"completed":index,"elapsed_seconds":time.monotonic()-began}),flush=True)
    try:
        graph=read_source(source,max_triangles=max_triangles)
        construction=_construction_graph(graph,construction_scale_power)
        report.update(source_triangle_count=len(graph["faces"]),source_coordinate_count=len(graph["vertices"]),
                      component_count=len(graph["components"]),source_bytes=len(graph["source_bytes"]))
        progress("source_topology_verified",len(graph["faces"]))
        report["cad_environment"]={"python":sys.version,"executable":sys.executable,"cadquery_ocp":importlib.metadata.version("cadquery-ocp")}
        report["constructed_brep_components"]=_source_frame_brep_rows(build_and_check(construction,deadline=deadline,progress=progress),construction_scale_power)
        step=output/"source-facets.step";written=write_step(construction,step)
        progress("step_written",written["step_bytes"])
        parsed=read_step(step,construction)
        progress("all_step_facets_reparsed",parsed["face_count"])
        report["independent_step_schema_read"]=check_step_schema(step,graph,construction_scale_power=construction_scale_power)
        progress("independent_step_schema_read",report["independent_step_schema_read"]["step_model_entity_count"])
        proof=output/"facet-identity.jsonl"
        with proof.open("x",encoding="utf-8",newline="\n") as stream:
            report["reconstructed_brep_components"]=_source_frame_brep_rows(build_and_check(construction,step_graph=parsed,proof_stream=stream,
                deadline=deadline,progress=progress,original_source=graph,construction_scale_power=construction_scale_power),construction_scale_power)
        _require(source.read_bytes()==graph["source_bytes"] and _file_state(source)==graph["source_file_state"],"source changed during derivative creation")
        with proof.open(encoding="utf-8") as stream:
            _require(sum(1 for _ in stream)==len(graph["faces"]),"complete full-facet evidence was not retained")
        report.update(accepted=True,strict_oriented_facet_identity_verified=True,source_unchanged=True,
            step_path=str(step),step_bytes=step.stat().st_size,facet_identity_path=str(proof),facet_identity_rows=len(graph["faces"]),
            shared_topology_counts={key:parsed[key] for key in ("solid_count","face_count","edge_count","vertex_count")},
            limitation="closed STEP dialect/OCP reconstruction verified; independent general CAD reader and native HFSS facet/readback performance remain unverified")
        if construction_scale_power:report["exact_construction_inverse_normalization_verified"]=True
    except BaseException as error:
        report.update(accepted=False,error=str(error),error_type=type(error).__name__)
        raise
    finally:
        report["elapsed_seconds"]=time.monotonic()-began
        with (output/"conversion-receipt.json").open("x",encoding="utf-8") as stream:
            json.dump(report,stream,indent=2,allow_nan=False);stream.write("\n")
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-triangles",type=int,default=MAX_TRIANGLES);parser.add_argument("--timeout-seconds",type=int,default=600)
    parser.add_argument("--construction-scale-power",type=int,choices=(0,8),default=0)
    arguments=parser.parse_args(argv)
    result=convert(arguments.source,arguments.output,max_triangles=arguments.max_triangles,timeout_seconds=arguments.timeout_seconds,
                   construction_scale_power=arguments.construction_scale_power)
    print(json.dumps({key:result[key] for key in ("accepted","source_triangle_count","step_path","elapsed_seconds","native_hfss_admitted")}),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
