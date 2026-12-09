"""Covered planar polylines and strict native boundary readback in owned sessions.

No Desktop ownership, solves, source imports, material assignment or transforms
are performed here. Face orientation and continuous edge shape are explicit
observation gaps. Endpoints and length alone do not prove native curve type.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from decimal import Decimal, InvalidOperation, localcontext
import copy
import re

from . import planar_step, planar_protocol
from .units import length_units_equivalent

SCHEMA = planar_protocol.READBACK_SCHEMA
_GROUPS = ("Solids", "Sheets", "Lines", "Unclassified")
_MAX_DIAGNOSTIC_EDGES = 20000


class PlanarGeometryMismatch(ValueError):
    """A rejected native geometry readback with bounded diagnostic observations."""

    def __init__(self, message, diagnostic):
        super().__init__(message)
        self.native_geometry_diagnostic = diagnostic


def _require(value, message):
    if not value: raise ValueError(message)


def _digest(value):
    return planar_protocol.digest(value)


def _number(value):
    _require(not isinstance(value, bool) and isinstance(value, (int, float, str, Decimal)), "Native quantity is not a scalar")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Native quantity is not numeric") from exc
    _require(result.is_finite(), "Native quantity is nonfinite")
    return result


def _sequence(values, name):
    _require(values is not None and not isinstance(values, (str, bytes, bool)), name + " lacks a native sequence")
    return list(values)


def _ids(values, name):
    raw = _sequence(values, name)
    result = []
    for value in raw:
        _require(not isinstance(value, bool) and re.fullmatch(r"[1-9][0-9]*", str(value)) is not None, name + " has an invalid native ID")
        result.append(int(value))
    _require(len(result) == len(set(result)), name + " has duplicate native IDs")
    return result


def _coordinates(values, name):
    coordinates = [_number(v) for v in _sequence(values, name)]
    _require(len(coordinates) == 3, name + " lacks three coordinates")
    return tuple(coordinates)


def _inventory(editor):
    result = {}
    for group in _GROUPS:
        names = _sequence(editor.GetObjectsInGroup(group), "GetObjectsInGroup(" + group + ")")
        _require(all(isinstance(name, str) and name for name in names) and len(set(names)) == len(names), "Native object inventory is malformed")
        for name in names:
            _require(name not in result, "Native object appears in multiple type groups")
            result[name] = group
    return result


def _name(name):
    _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,119}", name) is not None, "Explicit safe native object name required")
    return name


def _plan(plan):
    planar_protocol.require_current(plan, planar_step.SCHEMA)
    _require(plan.get("curves_approximated") is False and plan.get("geometry_healed") is False
        and plan.get("original_source_modified") is False and re.fullmatch(r"[a-f0-9]{64}", str(plan.get("asset_sha256"))) is not None,
        "Plan lacks preserved source/geometry binding")
    _require(plan.get("face_normal") == [0,0,1], "Initial covered-sheet scope requires declared +Z face orientation")
    loops = plan.get("loops")
    _require(isinstance(loops,list) and loops, "Plan has no polygon loops")
    rings = [[_coordinates(p,"source polygon vertex") for p in loop["points_model_decimal"]] for loop in loops]
    outer, areas, _ = planar_step._topology(rings)
    _require(outer == plan.get("outer_loop_index") and len(rings)-1 == plan.get("hole_count"), "Plan topology metadata differs from coordinates")
    _require(all(loop.get("role") == ("outer" if i==outer else "hole") and loop.get("vertex_count") == len(rings[i]) for i,loop in enumerate(loops)), "Plan loop roles/counts differ")
    points = [point for ring in rings for point in ring]
    _require(len(set(p[2] for p in points)) == 1, "Plan is not constant-Z")
    area = abs(areas[outer]) - sum(abs(a) for i,a in enumerate(areas) if i != outer)
    _require(area > 0 and area == _number(plan["area_model_decimal"]), "Plan area differs from polygon geometry")
    bbox = [min(p[i] for p in points) for i in range(3)] + [max(p[i] for p in points) for i in range(3)]
    _require(bbox == [_number(v) for v in plan["bounds_model_decimal"]], "Plan bounds differ from polygon coordinates")
    tolerance = _number(plan["source_uncertainty_model_decimal"])
    _require(tolerance > 0, "Positive source-bound positional uncertainty required")
    edges=[];index=0
    for ring in rings:
        edges.extend((index+i,index+(i+1)%len(ring)) for i in range(len(ring)))
        index += len(ring)
    lengths = [sum((points[a][i]-points[b][i])**2 for i in range(3)).sqrt() for a,b in edges]
    _require(min(lengths) > 4*Decimal(3).sqrt()*tolerance, "Source uncertainty cannot resolve the polygon's smallest edge")
    return {"rings":rings,"outer":outer,"points":points,"edges":edges,"lengths":lengths,"area":area,
            "bbox":bbox,"tolerance":tolerance,"perimeter":sum(lengths),"plan_sha256":_digest(plan)}


def _edge_count_diagnostic(editor, plan, expected, name, faces, edge_ids):
    """Capture raw owned geometry after rejection; observations cannot grant pass."""
    errors=[]
    def capture(label, function):
        try:
            value=function()
            if isinstance(value,(str,int,float,bool)) or value is None:
                return value
            return list(value)
        except Exception as error:
            errors.append({"operation":label,"error":str(error)[:1000]})
            return None
    bounded_edges=edge_ids[:_MAX_DIAGNOSTIC_EDGES]
    edges=[];vertices={}
    for edge in bounded_edges:
        ids=capture("GetVertexIDsFromEdge:"+str(edge),lambda edge=edge:editor.GetVertexIDsFromEdge(edge))
        edges.append({"edge_id":edge,"vertex_ids_raw":ids,
            "length_raw":capture("GetEdgeLength:"+str(edge),lambda edge=edge:editor.GetEdgeLength(edge))})
        if isinstance(ids,list):
            for vertex in ids:
                key=str(vertex)
                if key not in vertices and len(vertices)<2*_MAX_DIAGNOSTIC_EDGES:
                    vertices[key]={"vertex_id_raw":vertex,"position_raw":capture(
                        "GetVertexPosition:"+key,lambda vertex=vertex:editor.GetVertexPosition(vertex))}
    return {"schema":"metaclaw.planar-native-geometry-mismatch/2","encoding":planar_protocol.ENCODING,"verified":False,
        "assignment":name,"reason":"edge_count_mismatch","asset_sha256":plan["asset_sha256"],
        "plan_sha256":expected["plan_sha256"],"model_unit":plan["model_unit"],
        "expected_edge_count":len(expected["edges"]),"actual_edge_count":len(edge_ids),
        "expected_vertex_count":len(expected["points"]),"observed_vertex_count":len(vertices),
        "source_hole_count":plan["hole_count"],"source_position_budget":str(expected["tolerance"]),
        "source_vertices":[[str(v) for v in point] for point in expected["points"]],
        "source_edges":[list(pair) for pair in expected["edges"]],"face_ids":faces,
        "edge_ids":edge_ids,"edges":edges,"vertices":list(vertices.values()),
        "native_bounds_raw":capture("GetObjectBoundingBox",lambda:editor.GetObjectBoundingBox(name)),
        "native_face_area_raw":capture("GetFaceArea",lambda:editor.GetFaceArea(faces[0])),
        "capture_errors":errors,"capture_truncated":len(bounded_edges)!=len(edge_ids),
        "geometry_contract_relaxed":False,"source_geometry_modified":False,"source_geometry_approximated":False,
        "native_curve_type_verified":False,"continuous_edge_shape_verified":False,
        "native_face_orientation_verified":False,"solve_performed":False}


def _bounds_diagnostic(plan, expected, name, units, object_id, faces, center,
                       raw_bounds, vertices, mapping, edge_records, native_area,
                       native_perimeter):
    """Retain already observed values; never make additional native API calls."""
    kept_edges=edge_records[:_MAX_DIAGNOSTIC_EDGES]
    kept_vertices=list(vertices.items())[:2*_MAX_DIAGNOSTIC_EDGES]
    return {"schema":"metaclaw.planar-native-geometry-mismatch/2","encoding":planar_protocol.ENCODING,"verified":False,
        "reason":"bounds_mismatch","assignment":name,"object_id":object_id,
        "asset_sha256":plan["asset_sha256"],"plan_sha256":expected["plan_sha256"],
        "model_unit":plan["model_unit"],"native_model_unit":units,"face_ids":faces,
        "native_face_center":[str(v) for v in center],"native_bounds_raw":raw_bounds,
        "source_bounds":[str(v) for v in expected["bbox"]],
        "source_position_budget":str(expected["tolerance"]),
        "expected_edge_count":len(expected["edges"]),"actual_edge_count":len(edge_records),
        "expected_vertex_count":len(expected["points"]),"observed_vertex_count":len(vertices),
        "source_hole_count":plan["hole_count"],"source_area":str(expected["area"]),
        "native_area":str(native_area),"native_perimeter":str(native_perimeter),
        "native_vertices_normalized":[{"vertex_id":v,"source_vertex_index":mapping[v],
            "coordinates":[str(x) for x in point]} for v,point in kept_vertices],
        "native_edges_normalized":kept_edges,"capture_errors":[],
        "capture_truncated":len(kept_edges)!=len(edge_records) or len(kept_vertices)!=len(vertices),
        "additional_native_queries":0,"geometry_contract_relaxed":False,
        "source_geometry_modified":False,"source_geometry_approximated":False,
        "allow_source_uncertainty_contractions":False,
        "native_curve_type_verified":False,"continuous_edge_shape_verified":False,
        "native_face_orientation_verified":False,"solve_performed":False}


def _contracted_boundary(expected, edges, vertices, lengths, mapping):
    """Prove source-chain equivalence to endpoint chords, never native curve type.

    Each original segment is paired linearly with a successive subinterval of
    its native endpoint chord. Monotone parameters cover [0,1]; convexity then
    bounds both directed distances by the greatest paired-vertex displacement.
    This proves a polygon-to-polygon Hausdorff bound only. Native edge lengths
    cannot establish that the kernel's continuous edges are straight.
    """
    t=expected["tolerance"];root3=Decimal(3).sqrt();source=expected["points"]
    inverse={index:vertex for vertex,index in mapping.items()}
    rings=[];chains={};offset=0;native_rings=[]
    for ring_index,ring in enumerate(expected["rings"]):
        indices=list(range(offset,offset+len(ring)));offset+=len(ring)
        survivors=[i for i in indices if i in inverse]
        _require(len(survivors)>=3,"Native contraction lost a source loop or left fewer than three vertices")
        rings.append(survivors);native_rings.append([vertices[inverse[i]] for i in survivors])
        positions={index:position for position,index in enumerate(indices)}
        for a,b in zip(survivors,survivors[1:]+survivors[:1]):
            path=[a];position=positions[a]
            while path[-1]!=b:
                position=(position+1)%len(indices);path.append(indices[position])
            key=tuple(sorted((a,b)))
            _require(key not in chains,"Ambiguous source-chain endpoint pair")
            chains[key]=(ring_index,path)
    native_outer,polygon_areas,_=planar_step._topology(native_rings)
    _require(native_outer==expected["outer"],"Native contraction changes outer/hole containment")
    _require(all((area>0)==(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]+ring[:1]))>0)
                 for area,ring in zip(polygon_areas,expected["rings"])),"Native contraction reverses a source loop")
    seen=set();covered=set();neighbors={v:set() for v in vertices};records=[];maximum=Decimal(0)
    chord_perimeter=Decimal(0);contractions=[]
    for edge,(a,b) in edges.items():
        pair=tuple(sorted((mapping[a],mapping[b])))
        _require(pair in chains and pair not in seen,"Native contraction crosses loops, skips survivors or duplicates an edge")
        seen.add(pair);ring_index,path=chains[pair]
        if path[0]!=mapping[a]:path=list(reversed(path))
        _require(path[-1]==mapping[b],"Native source-chain endpoint identity differs")
        for i,j in zip(path,path[1:]):
            source_edge=tuple(sorted((i,j)))
            _require(source_edge not in covered,"A source boundary edge is represented more than once")
            covered.add(source_edge)
        neighbors[a].add(b);neighbors[b].add(a)
        start=vertices[a];vector=tuple(y-x for x,y in zip(start,vertices[b]))
        square=sum(v*v for v in vector);_require(square>0,"Native contraction has a zero-length chord")
        chord=square.sqrt();chord_perimeter+=chord;parameters=[];distances=[]
        for position,index in enumerate(path):
            parameter=(Decimal(0) if position==0 else Decimal(1) if position==len(path)-1
                else sum((source[index][k]-start[k])*vector[k] for k in range(3))/square)
            _require(0<=parameter<=1 and (not parameters or parameter>parameters[-1]),
                     "Source chain backtracks or leaves its native endpoint chord")
            distance=sum((source[index][k]-(start[k]+parameter*vector[k]))**2 for k in range(3)).sqrt()
            _require(distance<=t,"Source chain deviates beyond its original STEP uncertainty")
            parameters.append(parameter);distances.append(distance);maximum=max(maximum,distance)
        chain_length=sum(sum((source[i][k]-source[j][k])**2 for k in range(3)).sqrt() for i,j in zip(path,path[1:]))
        chord_budget=2*root3*t;chain_budget=(len(path)-1)*chord_budget
        _require(abs(lengths[edge]-chord)<=chord_budget,"Native contracted edge length differs from its endpoint chord")
        _require(abs(lengths[edge]-chain_length)<=chain_budget,"Native contracted edge length differs from its source chain")
        record={"edge_id":edge,"vertex_ids":[a,b],"source_vertex_indices":[mapping[a],mapping[b]],
            "source_loop_index":ring_index,"source_chain_indices":path,"removed_source_indices":path[1:-1],
            "monotone_chord_parameters":[str(v) for v in parameters],
            "source_vertex_to_chord_distances":[str(v) for v in distances],
            "source_chain_to_endpoint_chord_hausdorff_bound":str(max(distances)),
            "native_length":str(lengths[edge]),"endpoint_chord_length":str(chord),
            "source_length":str(chain_length),"length_budget":str(chain_budget),"chord_length_budget":str(chord_budget)}
        records.append(record)
        if len(path)>2:contractions.append(record)
    _require(seen==set(chains) and covered=={tuple(sorted(pair)) for pair in expected["edges"]},
             "Native contractions omit source boundary edges")
    _require(all(len(n)==2 for n in neighbors.values()),"Native contracted boundary is not degree two")
    unseen=set(vertices);components=[]
    while unseen:
        pending=[next(iter(unseen))];component=set()
        while pending:
            vertex=pending.pop()
            if vertex in component:continue
            component.add(vertex);pending.extend(neighbors[vertex]-component)
        unseen-=component;components.append(sorted(mapping[v] for v in component))
    _require({tuple(c) for c in components}=={tuple(sorted(r)) for r in rings},"Native boundary loop identities differ from source survivors")
    polygon_area=abs(polygon_areas[native_outer])-sum(abs(v) for i,v in enumerate(polygon_areas) if i!=native_outer)
    return records,components,{"schema":"metaclaw.planar-source-uncertainty-contractions/1","verified":True,
        "policy":"explicit_opt_in_source_uncertainty_chain_contractions","original_step_uncertainty":str(t),
        "positional_tolerance_increased":False,"source_vertex_count":len(source),"native_vertex_count":len(vertices),
        "source_loop_count":len(rings),"native_loop_count":len(components),
        "removed_source_indices":sorted(set(range(len(source)))-set(inverse)),
        "contraction_count":len(contractions),"contractions":contractions,"all_source_edges_accounted_for_once":True,
        "monotone_chain_cover_verified":True,"endpoint_polygon_topology_verified":True,
        "maximum_source_polyline_to_endpoint_polygon_hausdorff_bound":str(maximum),
        "hausdorff_scope":"source polygon segments versus native endpoint chords only; continuous native curve type remains unverified",
        "native_endpoint_polygon_area":str(polygon_area),"native_endpoint_polygon_perimeter":str(chord_perimeter),
        "native_curve_type_verified":False,"continuous_edge_shape_verified":False}


def _verify(editor, plan, name, allow_source_uncertainty_contractions=False):
    _require(type(allow_source_uncertainty_contractions) is bool,"Contraction policy must be an explicit boolean")
    expected=_plan(plan);name=_name(name)
    units=editor.GetModelUnits()
    _require(length_units_equivalent(units,plan["model_unit"]), "Native model units differ from polygon plan")
    inventory=_inventory(editor)
    _require(inventory.get(name)=="Sheets", "Requested native object is absent or is not a sheet")
    object_id=_ids([editor.GetObjectIDByName(name)],"GetObjectIDByName")[0]
    faces=_ids(editor.GetFaceIDs(name),"GetFaceIDs")
    _require(len(faces)==1,"Native planar object must contain exactly one face")
    face=faces[0]
    center=_coordinates(editor.GetFaceCenter(face),"GetFaceCenter")
    t=expected["tolerance"];root3=Decimal(3).sqrt()
    _require(abs(center[2]-expected["points"][0][2])<=t,"Native face is not in its source plane")
    edge_ids=_ids(editor.GetEdgeIDsFromFace(face),"GetEdgeIDsFromFace")
    if len(edge_ids)!=len(expected["edges"]) and not allow_source_uncertainty_contractions:
        diagnostic=_edge_count_diagnostic(editor,plan,expected,name,faces,edge_ids)
        raise PlanarGeometryMismatch(
            "Native edge count differs from source polygon boundary: expected "
            +str(len(expected["edges"]))+", observed "+str(len(edge_ids)),diagnostic)
    _require(3*len(expected["rings"])<=len(edge_ids)<=len(expected["edges"]),"Native edge count cannot represent the source loops by contractions")
    edges={};vertices={};lengths={}
    for edge in edge_ids:
        vertex_ids=_ids(editor.GetVertexIDsFromEdge(edge),"GetVertexIDsFromEdge")
        _require(len(vertex_ids)==2,"Native edge does not have two explicit endpoints")
        edges[edge]=vertex_ids
        lengths[edge]=_number(editor.GetEdgeLength(edge))
        _require(lengths[edge]>0,"Native edge has nonpositive length")
        for vertex in vertex_ids:
            if vertex not in vertices:vertices[vertex]=_coordinates(editor.GetVertexPosition(vertex),"GetVertexPosition")
    _require(len(vertices)==len(expected["points"]) or (allow_source_uncertainty_contractions and len(vertices)<len(expected["points"])),"Native vertex count differs from source")
    ordered=sorted((point[0],i) for i,point in enumerate(expected["points"]));xs=[v for v,i in ordered]
    mapping={};claimed=set();comparisons=0
    for vertex,point in vertices.items():
        matches=[]
        for _,candidate in ordered[bisect_left(xs,point[0]-t):bisect_right(xs,point[0]+t)]:
            comparisons+=1
            _require(comparisons<=1000000,"Native/source vertex matching exceeds bounded scope")
            if all(abs(a-b)<=t for a,b in zip(point,expected["points"][candidate])):matches.append(candidate)
        _require(len(matches)==1 and matches[0] not in claimed,"Native vertex does not match exactly one unique source vertex")
        mapping[vertex]=matches[0];claimed.add(matches[0])
    contraction=None
    if allow_source_uncertainty_contractions:
        edge_records,components,contraction=_contracted_boundary(expected,edges,vertices,lengths,mapping)
    else:
        expected_edges={tuple(sorted(pair)) for pair in expected["edges"]};observed_edges=set();neighbors={v:set() for v in vertices}
        edge_records=[]
        for edge,(a,b) in edges.items():
            pair=tuple(sorted((mapping[a],mapping[b])))
            _require(pair in expected_edges and pair not in observed_edges,"Native edge connects wrong source vertices or duplicates a boundary")
            observed_edges.add(pair);neighbors[a].add(b);neighbors[b].add(a)
            chord=sum((vertices[a][i]-vertices[b][i])**2 for i in range(3)).sqrt()
            source_length=sum((expected["points"][pair[0]][i]-expected["points"][pair[1]][i])**2 for i in range(3)).sqrt()
            edge_budget=2*root3*t
            _require(abs(lengths[edge]-chord)<=edge_budget and abs(lengths[edge]-source_length)<=edge_budget,
                     "Native edge length differs from its endpoint chord or straight source length")
            edge_records.append({"edge_id":edge,"vertex_ids":[a,b],"source_vertex_indices":list(pair),
                "native_length":str(lengths[edge]),"source_length":str(source_length),"length_budget":str(edge_budget)})
        _require(observed_edges==expected_edges and all(len(n)==2 for n in neighbors.values()),"Native boundary is not the exact degree-two loop graph")
        unseen=set(vertices);components=[]
        while unseen:
            pending=[next(iter(unseen))];component=set()
            while pending:
                vertex=pending.pop()
                if vertex in component:continue
                component.add(vertex);pending.extend(neighbors[vertex]-component)
            unseen-=component;components.append(sorted(mapping[v] for v in component))
        _require(len(components)==len(expected["rings"]),"Native hole/loop count differs from source")
    native_area=_number(editor.GetFaceArea(face));native_perimeter=sum(lengths.values())
    area_budget=expected["perimeter"]*root3*t+len(expected["points"])*3*t*t
    perimeter_budget=len(expected["edges"])*2*root3*t
    _require(abs(native_area-expected["area"])<=area_budget,"Native face area differs from outer-minus-hole source area")
    _require(abs(native_perimeter-expected["perimeter"])<=perimeter_budget,"Native perimeter differs from source loops")
    if contraction is not None:
        polygon_area=_number(contraction["native_endpoint_polygon_area"])
        polygon_perimeter=_number(contraction["native_endpoint_polygon_perimeter"])
        _require(abs(polygon_area-expected["area"])<=area_budget and abs(native_area-polygon_area)<=area_budget,
                 "Contracted endpoint polygon area differs from source or native face")
        _require(abs(native_perimeter-polygon_perimeter)<=len(edge_ids)*2*root3*t,
                 "Native contracted perimeter differs from its endpoint polygon")
        contraction.update(native_area_matches_source_and_endpoint_polygon=True,
            native_perimeter_matches_source_and_endpoint_polygon=True,area_budget=str(area_budget),
            source_perimeter_budget=str(perimeter_budget),endpoint_polygon_perimeter_budget=str(len(edge_ids)*2*root3*t))
    raw_bbox=_sequence(editor.GetObjectBoundingBox(name),"GetObjectBoundingBox")
    bbox=[_number(v) for v in raw_bbox]
    if len(bbox)!=6 or any(abs(a-b)>t for a,b in zip(bbox,expected["bbox"])):
        diagnostic=_bounds_diagnostic(plan,expected,name,units,object_id,faces,center,
            raw_bbox,vertices,mapping,edge_records,native_area,native_perimeter)
        diagnostic["allow_source_uncertainty_contractions"]=allow_source_uncertainty_contractions
        raise PlanarGeometryMismatch("Native bounds differ from source",diagnostic)
    return {"schema":SCHEMA,"encoding":planar_protocol.ENCODING,"verified":True,"spatial_geometry_verified":False,"boundary_samples_verified":True,
        "scope":("source_plane_source_chains_to_endpoint_polygon_lengths_area_perimeter_bounds"
                 if allow_source_uncertainty_contractions else "source_plane_endpoints_connectivity_chord_lengths_area_perimeter_bounds"),
        "native_curve_type_verified":False,"continuous_edge_shape_verified":False,
        "edge_shape_observation_gap":True,
        "edge_shape_note":"Native endpoints, source-chain connectivity and measured lengths are checked; these do not prove continuous edge position or curve type",
        "assignment":name,"object_id":object_id,"object_type":"sheet","face_ids":faces,"plan_sha256":expected["plan_sha256"],
        "asset_sha256":plan["asset_sha256"],"source_model_unit":plan["model_unit"],"native_model_unit":units,
        "source_position_budget":str(t),"native_face_center":[str(v) for v in center],"native_bounds":[str(v) for v in bbox],
        "native_area":str(native_area),"source_area":str(expected["area"]),"area_budget":str(area_budget),
        "native_perimeter":str(native_perimeter),"source_perimeter":str(expected["perimeter"]),"perimeter_budget":str(perimeter_budget),
        "native_vertices":[{"vertex_id":v,"source_vertex_index":mapping[v],"coordinates":[str(x) for x in p]} for v,p in vertices.items()],
        "native_edges":edge_records,"boundary_cycles_source_indices":components,"hole_count":len(components)-1,
        "allow_source_uncertainty_contractions":allow_source_uncertainty_contractions,
        "source_uncertainty_contractions":contraction,
        "source_vertex_roster_preserved":len(vertices)==len(expected["points"]),
        "source_original_geometry_preserved":not (contraction and contraction["contraction_count"]),
        "native_kernel_contraction_observed":bool(contraction and contraction["contraction_count"]),
        "source_face_normal":plan["face_normal"],"native_face_orientation_verified":False,"orientation_observation_gap":True,
        "orientation_note":"No authoritative native sheet-normal getter established; source-requested winding is retained separately",
        "material_verified":False,"external_transforms_verified":False,"save_reopen_performed_by_this_function":False,"solve_performed":False}


def verify_native_sheet(editor, plan, *, name, transform_operations=None, allow_source_uncertainty_contractions=False):
    """Read actual geometry from a fresh native editor; accepts identity transforms only."""
    _require(transform_operations in (None,[]),"Planar sheet verification does not cover external transforms")
    with localcontext() as context:
        context.prec=256
        return _verify(editor,plan,name,allow_source_uncertainty_contractions)


def create_sheet(hfss, plan, *, name, allow_source_uncertainty_contractions=False):
    """Create one covered polygon with exact holes in an existing caller-owned model.

    The material is an explicit temporary vacuum assignment; the surrounding
    source adapter must assign/verify the actual material and RF boundaries.
    Partial failed constructions remain for caller-owned diagnostic cleanup.
    """
    _require(type(allow_source_uncertainty_contractions) is bool,"Contraction policy must be an explicit boolean")
    plan=copy.deepcopy(plan);name=_name(name)
    with localcontext() as context:
        context.prec=256
        expected=_plan(plan);editor=hfss.modeler.oeditor;before=_inventory(editor)
        unit=editor.GetModelUnits()
        _require(length_units_equivalent(unit,plan["model_unit"]),"Native model units differ before planar creation")
        names=[name]+[_name(name+"_hole_"+str(i)) for i in range(plan["hole_count"])]
        _require(not set(names).intersection(before),"Planar creation would overwrite an existing object")
        order=[expected["outer"]]+[i for i in range(len(expected["rings"])) if i!=expected["outer"]]
        calls=[];created=[]
        for native_name,index in zip(names,order):
            ring=expected["rings"][index]
            area=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]+ring[:1]))/2
            if area<0:ring=list(reversed(ring))
            points=[[format(v,"f")+unit for v in point] for point in ring]
            segment_types=["Line"]*(len(points)-1)
            obj=hfss.modeler.create_polyline(points=points,segment_type=segment_types,cover_surface=True,close_surface=True,
                name=native_name,material="vacuum",non_model=False)
            _require(obj is not None and obj is not False and getattr(obj,"name",None)==native_name,"Covered polyline returned an unexpected object")
            created.append(native_name);inventory=_inventory(editor)
            _require(inventory=={**before,**{n:"Sheets" for n in created}},"Polyline creation changed unrelated objects or failed to create a sheet")
            calls.append({"operation":"covered_polyline","assignment":native_name,"source_loop_index":index,
                "points":points,"segment_type":segment_types,"closing_segment_type":"Line",
                "cover_surface":True,"close_surface":True,
                "material":"vacuum","requested_normal":[0,0,1]})
        for tool in names[1:]:
            result=hfss.modeler.subtract(name,tool,keep_originals=False)
            _require(result is True,"Explicit hole subtraction did not return success")
            created.remove(tool)
            _require(_inventory(editor)=={**before,**{n:"Sheets" for n in created}},"Hole subtraction failed to consume only its tool")
            calls.append({"operation":"subtract_hole","blank":name,"tool":tool,"keep_originals":False})
        readback=_verify(editor,plan,name,allow_source_uncertainty_contractions)
        return {"schema":"metaclaw.native-planar-sheet-construction/2","encoding":planar_protocol.ENCODING,"assignment":name,"object_names":[name],
            "verified":readback["verified"],"spatial_geometry_verified":readback["spatial_geometry_verified"],
            "boundary_samples_verified":True,"native_curve_type_verified":False,"continuous_edge_shape_verified":False,
            "edge_shape_observation_gap":True,
            "verification_scope":readback["scope"],"orientation_observation_gap":True,
            "plan_sha256":expected["plan_sha256"],"asset_sha256":plan["asset_sha256"],"creation_calls":calls,
            "allow_source_uncertainty_contractions":allow_source_uncertainty_contractions,
            "source_original_geometry_preserved":readback["source_original_geometry_preserved"],
            "native_kernel_contraction_observed":readback["native_kernel_contraction_observed"],
            "geometry_readback":readback,"native_cad_import_called":False,"material_assignment_deferred_to_source_adapter":True,
            "source_input_modified":False,"source_geometry_approximated":False,"native_face_orientation_verified":False,
            "solver_launched":False,"solve_performed":False,"native_session_created":False}


verify_sheet = verify_native_sheet
