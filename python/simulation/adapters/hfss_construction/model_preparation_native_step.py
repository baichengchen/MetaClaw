"""Independent full-facet native STEP comparison, without CAD shape transfer.

Only an existing OCP schema reader is used. No TransferRoots, OneShape, sewing,
ShapeFix, mesh, solver API or native launcher is present. Only the inspected
identity-only HOOPS presentation map is admitted; geometric/unknown mappings
are rejected. The original STL and explicit installed
rigid transform remain the geometry authority; triangle names are irrelevant.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import re
import time

from .model_preparation_faceted_step import _require,_cross,_subtract,_unit,_file_state,read_source,_ocp


SCHEMA="metaclaw.hfss_native_step_full_facet_comparison/1"
COORDINATE_TOLERANCE_MM=1e-6
NORMAL_DOT_TOLERANCE=1e-9
VOLUME_RELATIVE_TOLERANCE=1e-4
VOLUME_ABSOLUTE_TOLERANCE_MM3=1e-6
MAX_NATIVE_STEP_BYTES=256*1024**2
MAX_NATIVE_ENTITIES=4000000


def _timed(deadline):
    _require(deadline is None or time.monotonic()<deadline,"native STEP comparison deadline exhausted")


def _matrix(value):
    _require(isinstance(value,list) and len(value)==4 and all(isinstance(row,list) and len(row)==4 for row in value),
             "explicit original4x4 installed transform required")
    _require(all(type(item) in (int,float) and math.isfinite(item) for row in value for item in row) and
             value[3]==[0,0,0,1],"finite affine installed transform required")
    rotation=[row[:3] for row in value[:3]]
    _require(all(abs(sum(rotation[i][k]*rotation[j][k] for k in range(3))-(1 if i==j else 0))<=1e-12
                 for i in range(3) for j in range(3)),"installed transform must be exactly rigid; scale/shear are forbidden")
    determinant=sum(rotation[0][axis]*_cross(rotation[1],rotation[2])[axis] for axis in range(3))
    _require(abs(determinant-1)<=1e-12,"installed transform must preserve orientation; reflection is not an assembly rotation")
    return value


def _transform(point,matrix):
    return tuple(sum(matrix[axis][other]*point[other] for other in range(3))+matrix[axis][3] for axis in range(3))


def _triangle(ids):
    row=tuple(ids)
    return min(row[index:]+row[:index] for index in range(3))


def _unsupported_placements(type_names):
    markers=("MappedItem","RepresentationMap","WithTransformation","TransformationOperator","ItemDefinedTransformation",
             "ContextDependentShapeRepresentation")
    _require(not any(any(marker in name for marker in markers) for name in type_names),
             "native STEP contains mapped/assembly transform semantics outside the explicit world-coordinate comparator")


def _identity_placement(location,axis,reference):
    """This presentation-only exception permits exact Global identity only."""
    _require(tuple(location)==(0.,0.,0.) and tuple(axis)==(0.,0.,1.) and tuple(reference)==(1.,0.,0.),
             "native presentation mapping is not an exact explicit Global identity placement")


def _linear_bspline(poles,degree,knots,multiplicities,closed,self_intersect):
    """Certify a finite nonrational degree-one/two-pole straight segment."""
    _require(type(degree) is int and degree==1 and len(poles)==2 and all(len(pole)==3 for pole in poles),
             "native spline is not exactly degree1 with two3D control points")
    _require(all(type(value) in (int,float) and math.isfinite(value) for pole in poles for value in pole) and
             len(knots)==2 and all(type(value) in (int,float) and math.isfinite(value) for value in knots) and
             knots[0]<knots[1] and list(multiplicities)==[2,2] and
             all(type(value) is int for value in multiplicities) and closed is False and self_intersect is False,
             "native linear spline has ambiguous/closed/self-intersecting or unclamped parameterization")
    delta=_subtract(poles[1],poles[0]);length=math.sqrt(sum(value*value for value in delta))
    _require(math.isfinite(length) and length>0,"native linear spline control points coincide")
    return {"origin_mm":tuple(poles[0]),"direction":_unit(delta),"segment_length_mm":length,
            "native_curve_encoding":"nonrational_degree1_two_pole_clamped_bspline",
            "control_points_mm":poles,"knots":knots,"knot_multiplicities":multiplicities}


def _presentation_reference_rosters(path,expected_entity_count,*,deadline=None):
    """Inventory schema references, excluding strings/comments, without transfer.

    This pinned OCP binding reports Model.Number(Value(i))=0 and empty generic
    graph parent lists. Independent lexical parent inventories therefore bind
    all unknown references; typed getters below bind the understood semantics.
    """
    text=Path(path).read_text(encoding="ascii")
    clean=re.sub(r"'(?:[^']|'')*'|/\*[\s\S]*?\*/",lambda match:"" if match[0].startswith("/*") else " ",text)
    _require("'" not in clean and "/*" not in clean and "*/" not in clean,
             "native presentation reference inventory has unterminated string/comment syntax")
    records={}
    for ordinal,match in enumerate(re.finditer(r"#([0-9]+)\s*=\s*([^;]+);",clean)):
        if ordinal%4096==0:_timed(deadline)
        key=int(match[1]);body=match[2].strip();kind=re.match(r"([A-Z][A-Z0-9_]*)\s*\(",body)
        _require(key not in records,"native STEP repeats an external entity label")
        records[key]=(kind[1] if kind else "complex",{int(value) for value in re.findall(r"#([0-9]+)",body)})
    _require(len(records)==expected_entity_count,"native schema/reference inventories have different entity counts")
    parents=defaultdict(list)
    for ordinal,(key,(kind,references)) in enumerate(records.items()):
        if ordinal%4096==0:_timed(deadline)
        _require(references<=records.keys(),"native STEP contains a reference outside the complete entity inventory")
        for reference in references:parents[reference].append((key,kind))
    mapped=[key for key,(kind,_) in records.items() if kind=="MAPPED_ITEM"]
    maps=[key for key,(kind,_) in records.items() if kind=="REPRESENTATION_MAP"]
    _require(len(mapped)==len(maps) and all([kind for _,kind in parents[key]]==["DRAUGHTING_MODEL"] for key in mapped) and
             all([kind for _,kind in parents[key]]==["MAPPED_ITEM"] for key in maps),
             "native mapping reference inventory contains unknown/geometric/shared/unbound parents")
    return {"mapped_item_count":len(mapped),"representation_map_count":len(maps),
            "complete_entity_count":len(records),"literal_and_comment_references_excluded":True,
            "unknown_or_geometric_mapping_parents_rejected":True}


def _identity_presentation_maps(entities,*,number,point,direction,path,direct_representations,deadline=None):
    """Admit only the observed isolated identity DraughtingModel indirection.

    Complete material geometry still comes from direct, explicitly unit-bound
    BRep representations. No mapped geometric representation is evaluated.
    """
    from OCP.StepRepr import (StepRepr_MappedItem,StepRepr_RepresentationMap,
        StepRepr_RepresentationRelationship,StepRepr_ShapeRepresentationRelationship)
    from OCP.StepShape import StepShape_ShapeRepresentation
    from OCP.StepVisual import StepVisual_DraughtingModel
    from OCP.StepGeom import StepGeom_Axis2Placement3d
    mapped=[entity for entity in entities if type(entity) is StepRepr_MappedItem]
    maps=[entity for entity in entities if type(entity) is StepRepr_RepresentationMap]
    allowed_types={StepRepr_MappedItem,StepRepr_RepresentationMap}
    _unsupported_placements(type(entity).__name__ for entity in entities if type(entity) not in allowed_types)
    references=_presentation_reference_rosters(path,len(entities),deadline=deadline) if mapped or maps else None
    _require(references is None or (references["mapped_item_count"]==len(mapped) and references["representation_map_count"]==len(maps)),
             "native typed/reference mapping inventories disagree")
    def parents(entity):
        if type(entity) is StepRepr_RepresentationMap:
            return [item for item in mapped if number(item.MappingSource())==number(entity)]
        from OCP.StepRepr import StepRepr_Representation
        return [representation for representation in entities if isinstance(representation,StepRepr_Representation) and
                any(number(representation.ItemsValue(i))==number(entity) for i in range(1,representation.NbItems()+1))]
    def placement(entity):
        _require(type(entity) is StepGeom_Axis2Placement3d and entity.HasAxis() and entity.HasRefDirection(),
                 "native presentation map lacks an explicit3D identity axis placement")
        _identity_placement(point(entity.Location(),1.),direction(entity.Axis()),direction(entity.RefDirection()))
    used=set();result=[]
    for item in mapped:
        mapping=item.MappingSource();origin=mapping.MappingOrigin();target=item.MappingTarget()
        _require(type(mapping) is StepRepr_RepresentationMap and number(mapping) not in used and
                 number(origin)==number(target),"native presentation mapping is chained/shared or has distinct source/target placements")
        placement(origin);placement(target)
        _require(parents(mapping)==[item],"native representation map has unknown/geometric references")
        presentation=parents(item)
        _require(len(presentation)==1 and type(presentation[0]) is StepVisual_DraughtingModel and
                 presentation[0].NbItems()==1 and number(presentation[0].ItemsValue(1))==number(item),
                 "native mapped item is not exclusively an isolated DraughtingModel presentation")
        source=mapping.MappedRepresentation()
        _require(type(source) is StepShape_ShapeRepresentation and source.NbItems()==1,
                 "native presentation map references geometric or ambiguous source items")
        placement(source.ItemsValue(1))
        links=[entity for entity in entities if isinstance(entity,StepRepr_RepresentationRelationship) and
               (number(entity.Rep1())==number(source) or number(entity.Rep2())==number(source))]
        _require(len(links)==1 and type(links[0]) is StepRepr_ShapeRepresentationRelationship and
                 number(links[0].Rep1())==number(source) and number(links[0].Rep2()) in direct_representations,
                 "native presentation source lacks one plain link to a direct unit-bound BRep")
        direct=direct_representations[number(links[0].Rep2())]
        _require(number(source.ContextOfItems())==number(direct.ContextOfItems())==number(presentation[0].ContextOfItems()),
                 "native presentation mapping contexts differ from the direct BRep context")
        used.add(number(mapping));result.append({"mapped_item_entity":number(item),"representation_map_entity":number(mapping),
            "presentation_entity":number(presentation[0]),"source_axis_representation_entity":number(source),
            "direct_brep_representation_entity":number(direct),"shared_origin_target_entity":number(origin),
            "exact_global_identity_verified":True,"geometry_read_from_direct_brep_only":True,
            "complete_schema_reference_inventory":references})
    _require(used=={number(mapping) for mapping in maps},"native STEP contains an unbound/unknown representation map")
    return result


def _read_schema(path,*,deadline=None):
    """Read generic STEP entities and explicit units, never transfer a shape."""
    _require(0<Path(path).stat().st_size<=MAX_NATIVE_STEP_BYTES,"native STEP exceeds frozen byte bound")
    _ocp()
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.StepRepr import StepRepr_Representation
    from OCP.StepShape import (StepShape_ManifoldSolidBrep,StepShape_BrepWithVoids,StepShape_ClosedShell,
        StepShape_AdvancedFace,StepShape_OrientedFace,StepShape_EdgeLoop,StepShape_EdgeCurve,StepShape_VertexPoint)
    from OCP.StepGeom import (StepGeom_CartesianPoint,StepGeom_Plane,StepGeom_Line,StepGeom_SurfaceCurve,
                             StepGeom_pscrCurve3d,StepGeom_BSplineCurveWithKnots)
    from OCP.StepData import StepData_LFalse
    from OCP.StepBasic import StepBasic_SiUnitAndLengthUnit,StepBasic_ConversionBasedUnitAndLengthUnit,StepBasic_sunMetre
    reader=STEPControl_Reader()
    _require(reader.ReadFile(str(path))==IFSelect_ReturnStatus.IFSelect_RetDone,"native STEP schema reader rejected export")
    _timed(deadline)
    checks=reader.WS().ModelCheckList(True);checks.Start();messages=[]
    while checks.More():
        row=checks.Value()
        messages.extend(row.CFail(index) for index in range(1,row.NbFails()+1))
        messages.extend(row.CWarning(index) for index in range(1,row.NbWarnings()+1))
        checks.Next()
    _require(not messages,"native STEP has syntax/semantic warnings or failures: "+json.dumps(messages[:30]))
    model=reader.WS().Model()
    _require(0<model.NbEntities()<=MAX_NATIVE_ENTITIES,"native STEP exceeds frozen entity bound")
    entities=[model.Value(index) for index in range(1,model.NbEntities()+1)]
    # This inspected OCP build returns zero from InterfaceModel.Number even
    # for Value(i). Retained Python wrappers preserve pointer identity across
    # typed getters; require that exact identity rather than coalescing zeros.
    entity_numbers={id(entity):index for index,entity in enumerate(entities,1)}
    _require(len(entity_numbers)==len(entities),"native STEP model reused one wrapper for distinct model entities")
    _require(not any(type(entity).__name__ in ("StepShape_ShellBasedSurfaceModel","StepShape_FaceBasedSurfaceModel",
        "StepShape_GeometricSet","StepShape_GeometricCurveSet") for entity in entities),
        "native STEP contains separate open/surface/curve geometry outside the explicit material solids")
    def number(entity):
        _require(id(entity) in entity_numbers,"native STEP reference escaped retained independent model entity inventory")
        return entity_numbers[id(entity)]
    def label(entity):
        return number(entity)
    def point(entity,scale):
        _require(isinstance(entity,StepGeom_CartesianPoint) and entity.NbCoordinates()==3,"native STEP vertex/plane is not Cartesian3D")
        result=tuple(entity.CoordinatesValue(axis)*scale for axis in range(1,4))
        _require(all(math.isfinite(value) for value in result),"native STEP contains nonfinite coordinates")
        return result
    def direction(entity):
        _require(entity.NbDirectionRatios()==3,"native STEP direction is not3D")
        return _unit(tuple(entity.DirectionRatiosValue(axis) for axis in range(1,4)))
    def length_unit(unit,seen=None):
        seen=set() if seen is None else seen
        _require(number(unit) not in seen,"cyclic native STEP unit definition")
        seen.add(number(unit))
        if isinstance(unit,StepBasic_SiUnitAndLengthUnit):
            _require(unit.Name()==StepBasic_sunMetre,"native STEP SI length unit is not metre-derived")
            prefix=str(unit.Prefix()).split(".")[-1] if unit.HasPrefix() else None
            prefixes={None:1.,"StepBasic_spMilli":1e-3,"StepBasic_spCenti":1e-2,"StepBasic_spMicro":1e-6,
                      "StepBasic_spKilo":1e3,"StepBasic_spDeci":1e-1,"StepBasic_spNano":1e-9}
            _require(prefix in prefixes,"native STEP SI length prefix unsupported")
            return 1000*prefixes[prefix],{"kind":"SI","metre_prefix":prefix,"scale_to_mm":1000*prefixes[prefix]}
        if isinstance(unit,StepBasic_ConversionBasedUnitAndLengthUnit):
            factor=unit.ConversionFactor();value=factor.ValueComponent().Real()
            _require(math.isfinite(value) and value>0,"native STEP length conversion factor invalid")
            base,definition=length_unit(factor.UnitComponent().NamedUnit(),seen)
            return value*base,{"kind":"conversion_based","name":unit.Name().ToCString(),"factor":value,
                               "base":definition,"scale_to_mm":value*base}
        raise ValueError("Exact faceted STEP: native representation has no supported explicit length unit")
    solids=[entity for entity in entities if isinstance(entity,StepShape_ManifoldSolidBrep)]
    _require(solids and not any(isinstance(solid,StepShape_BrepWithVoids) for solid in solids),
             "native STEP must contain explicit closed solids without unsupported void-shell hierarchy")
    solid_numbers={number(solid) for solid in solids};units={};representations=[];direct_representations={}
    for representation in entities:
        if not isinstance(representation,StepRepr_Representation):continue
        members=[representation.ItemsValue(index) for index in range(1,representation.NbItems()+1)]
        members=[member for member in members if number(member) in solid_numbers]
        if not members:continue
        context=representation.ContextOfItems()
        _require(hasattr(context,"NbUnits") and hasattr(context,"UnitsValue"),"native BRep representation lacks explicit global units")
        candidates=[context.UnitsValue(index) for index in range(1,context.NbUnits()+1)
                    if isinstance(context.UnitsValue(index),(StepBasic_SiUnitAndLengthUnit,StepBasic_ConversionBasedUnitAndLengthUnit))]
        _require(len(candidates)==1,"native BRep representation length units are missing or ambiguous")
        unit=length_unit(candidates[0])
        for solid in members:
            key=number(solid)
            _require(key not in units or units[key]==unit,"native solid has conflicting representation units")
            units[key]=unit
        representations.append(label(representation))
        direct_representations[number(representation)]=representation
    _require(set(units)==solid_numbers,"native solid is outside a direct explicitly unit-bound world representation")
    presentation_maps=_identity_presentation_maps(entities,number=number,point=point,direction=direction,
        path=path,direct_representations=direct_representations,deadline=deadline)
    components=[];used_faces=set();used_edges=set();used_vertices=set()
    for solid in solids:
        _timed(deadline)
        scale,definition=units[number(solid)];shell=solid.Outer()
        _require(isinstance(shell,StepShape_ClosedShell),"native solid outer shell is not explicitly closed")
        faces=[]
        for index in range(1,shell.NbCfsFaces()+1):
            if index%4096==0:_timed(deadline)
            face=shell.CfsFacesValue(index);face_orientation=True
            if isinstance(face,StepShape_OrientedFace):
                face_orientation=face.Orientation();face=face.FaceElement()
            _require(isinstance(face,StepShape_AdvancedFace) and number(face) not in used_faces,
                     "native shell contains unsupported, duplicated or shared material faces")
            used_faces.add(number(face))
            _require(face.NbBounds()==1 and isinstance(face.FaceGeometry(),StepGeom_Plane),
                     "native source triangle was merged/split or its surface ceased to be one plane")
            bound=face.BoundsValue(1);loop=bound.Bound()
            _require(isinstance(loop,StepShape_EdgeLoop) and loop.NbEdgeList()==3,
                     "native face is not exactly one triangle with three boundary edges")
            ids=[];points=[];edge_ids=[];edge_forward=[];curves=[];last=None
            for local in range(1,4):
                oriented=loop.EdgeListValue(local);edge=oriented.EdgeElement()
                _require(isinstance(edge,StepShape_EdgeCurve),"native edge lacks explicit geometric curve")
                start,end=edge.EdgeStart(),edge.EdgeEnd()
                _require(isinstance(start,StepShape_VertexPoint) and isinstance(end,StepShape_VertexPoint),"native edge endpoints are not explicit vertex points")
                a,b=(start,end) if oriented.Orientation() else (end,start)
                _require(last is None or last==number(a),"native triangle loop no longer connects through shared identical vertices")
                last=number(b);ids.append(number(a));points.append(point(a.VertexGeometry(),scale))
                used_vertices.update((number(start),number(end)));used_edges.add(number(edge));edge_ids.append(number(edge));edge_forward.append(oriented.Orientation())
                curve=edge.EdgeGeometry()
                if isinstance(curve,StepGeom_SurfaceCurve):
                    _require(curve.MasterRepresentation()==StepGeom_pscrCurve3d,
                             "native edge uses authoritative p-curve geometry outside the explicit3D-line comparator")
                    curve=curve.Curve3d()
                endpoints=[point(start.VertexGeometry(),scale),point(end.VertexGeometry(),scale)]
                if type(curve) is StepGeom_BSplineCurveWithKnots:
                    certified=_linear_bspline([point(curve.ControlPointsListValue(i),scale) for i in range(1,curve.NbControlPointsList()+1)],
                        curve.Degree(),[curve.KnotsValue(i) for i in range(1,curve.NbKnots()+1)],
                        [curve.KnotMultiplicitiesValue(i) for i in range(1,curve.NbKnotMultiplicities()+1)],
                        False if curve.ClosedCurve()==StepData_LFalse else None,
                        False if curve.SelfIntersect()==StepData_LFalse else None)
                    _require(all(-COORDINATE_TOLERANCE_MM<=sum((p[axis]-certified["origin_mm"][axis])*certified["direction"][axis] for axis in range(3))
                                 <=certified["segment_length_mm"]+COORDINATE_TOLERANCE_MM for p in endpoints),
                             "native edge endpoints lie beyond the certified finite linear spline span")
                else:
                    _require(type(curve) is StepGeom_Line,"native triangle edge ceased to be an explicit straight3D line or certified linear spline")
                    vector=curve.Dir()
                    _require(math.isfinite(vector.Magnitude()) and vector.Magnitude()>0,"native line vector magnitude invalid")
                    certified={"origin_mm":point(curve.Pnt(),scale),"direction":direction(vector.Orientation()),"native_curve_encoding":"line"}
                curves.append({"kind":"line",**certified,"same_sense":edge.SameSense(),"canonical_endpoints_mm":endpoints})
            _require(last==ids[0],"native triangle loop is open")
            reverse=(not bound.Orientation()) != (not face_orientation)
            if reverse:
                ids=list(reversed(ids));points=list(reversed(points))
                # Edges follow the reversed vertex loop: old edge1,edge0,edge2.
                order=[1,0,2];edge_ids=[edge_ids[i] for i in order];curves=[curves[i] for i in order]
                edge_forward=[not edge_forward[i] for i in order]
            position=face.FaceGeometry().Position()
            normal=direction(position.Axis()) if position.HasAxis() else (0.,0.,1.)
            if (not face.SameSense()) != (not face_orientation):normal=tuple(-value for value in normal)
            faces.append({"native_face_entity":label(face),"native_vertex_ids":ids,"native_edge_ids":edge_ids,
                "native_edge_forward":edge_forward,"points_mm":points,"edge_curves":curves,
                "plane_origin_mm":point(position.Location(),scale),"plane_normal":normal})
        components.append({"native_solid_entity":label(solid),"native_length_unit":definition,"faces":faces})
    inventory={"faces":sum(isinstance(entity,StepShape_AdvancedFace) for entity in entities),
               "edges":sum(isinstance(entity,StepShape_EdgeCurve) for entity in entities),
               "vertices":sum(isinstance(entity,StepShape_VertexPoint) for entity in entities)}
    _require(inventory=={"faces":len(used_faces),"edges":len(used_edges),"vertices":len(used_vertices)},
             "native STEP contains unreferenced/extra faces, edges or vertices outside complete material solids")
    _require(sum(isinstance(entity,StepShape_ClosedShell) for entity in entities)==len(solids),
             "native STEP contains extra closed shells outside the complete solid inventory")
    return {"components":components,"entity_count":model.NbEntities(),"topology_counts":{**inventory,"solids":len(solids)},
            "identity_presentation_mappings":presentation_maps,
            "direct_world_representation_entities":representations,"schema_warnings_and_failures":[],"shape_transfer_invoked":False,"shape_fix_invoked":False,
            "native_entity_identifier_kind":"one-based OCCT STEP model rank, not external STEP label or AEDT face ID"}


def _compare(source,native,transform,*,proof_stream=None,deadline=None):
    transform=_matrix(transform)
    vertices=[_transform(point,transform) for point in source["vertices"]]
    exact_coordinates={point:index for index,point in enumerate(vertices)}
    _require(len(exact_coordinates)==len(vertices),"installed transform collapsed distinct exact source vertices numerically")
    buckets=defaultdict(list)
    def cell(point):return tuple(math.floor(value/COORDINATE_TOLERANCE_MM) for value in point)
    for index,point in enumerate(vertices):buckets[cell(point)].append(index)
    def match(point):
        if tuple(point) in exact_coordinates:return exact_coordinates[tuple(point)],0.
        key=cell(point);matches=[]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    for index in buckets.get((key[0]+dx,key[1]+dy,key[2]+dz),()):
                        distance=math.dist(point,vertices[index])
                        if distance<=COORDINATE_TOLERANCE_MM:matches.append((index,distance))
        _require(len(matches)==1,"native vertex has missing/ambiguous one-to-one original source coordinate within frozen tolerance")
        return matches[0]
    expected={_triangle(face["vertices"]):face["index"] for face in source["faces"]}
    _require(len(expected)==len(source["faces"]),"source contains duplicate oriented triangles")
    _require(len(native["components"])==len(source["components"]),"native solid/component count differs from complete original source")
    seen=set();matched_components=set();summaries=[];maximum_error=0.;maximum_plane=0.;maximum_line=0.
    for component in native["components"]:
        mapped_vertices={};edge_uses=defaultdict(list);source_components=set();source_faces=[];native_points=[];volume_terms=[]
        for ordinal,face in enumerate(component["faces"]):
            if ordinal%2048==0:_timed(deadline)
            points=face["points_mm"]
            _require(len(points)==3 and len(face["native_vertex_ids"])==3 and len(set(face["native_vertex_ids"]))==3,
                     "native face was merged/split or is not exactly three distinct vertices")
            matches=[match(point) for point in points];ids=[row[0] for row in matches];errors=[row[1] for row in matches]
            key=_triangle(ids)
            if key not in expected:
                _require(_triangle(list(reversed(ids))) not in expected,"native original triangle orientation was reversed")
                raise ValueError("Exact faceted STEP: native face does not match one complete original triangle; merge/split/geometry change forbidden")
            index=expected[key]
            _require(index not in seen,"native STEP duplicated an original source triangle")
            seen.add(index);source_faces.append(index);source_components.add(source["faces"][index]["component"])
            for native_id,(source_id,_) in zip(face["native_vertex_ids"],matches):
                _require(native_id not in mapped_vertices or mapped_vertices[native_id]==source_id,"native shared vertex maps inconsistently to original source")
                mapped_vertices[native_id]=source_id
            native_normal=_unit(_cross(_subtract(points[1],points[0]),_subtract(points[2],points[0])))
            expected_normal=_unit(_cross(_subtract(vertices[ids[1]],vertices[ids[0]]),_subtract(vertices[ids[2]],vertices[ids[0]])))
            normal=_unit(face["plane_normal"])
            _require(sum(a*b for a,b in zip(normal,native_normal))>=1-NORMAL_DOT_TOLERANCE and
                     sum(a*b for a,b in zip(normal,expected_normal))>=1-NORMAL_DOT_TOLERANCE,
                     "native plane normal/sense does not preserve original oriented facet")
            plane_error=max(abs(sum(normal[axis]*(point[axis]-face["plane_origin_mm"][axis]) for axis in range(3))) for point in points)
            _require(plane_error<=COORDINATE_TOLERANCE_MM,"native plane no longer contains its complete original triangular boundary")
            line_error=0.
            _require(len(face["native_edge_ids"])==len(face["native_edge_forward"])==len(face["edge_curves"])==3,
                     "native triangle lacks exactly three line/edge identities")
            for edge_id,forward,curve in zip(face["native_edge_ids"],face["native_edge_forward"],face["edge_curves"]):
                _require(curve["kind"]=="line","native source edge became curved")
                axis=_unit(curve["direction"]);a,b=curve["canonical_endpoints_mm"]
                direction=_unit(_subtract(b,a));sense=1 if curve["same_sense"] else -1
                _require(sense*sum(x*y for x,y in zip(axis,direction))>=1-NORMAL_DOT_TOLERANCE,"native line same-sense/endpoints are inconsistent")
                error=max(math.sqrt(sum(value*value for value in _cross(_subtract(point,curve["origin_mm"]),axis))) for point in (a,b))
                _require(error<=COORDINATE_TOLERANCE_MM,"native line curve no longer contains both exact source endpoints")
                line_error=max(line_error,error);edge_uses[edge_id].append(forward)
            native_points.extend(points)
            volume_terms.append(sum(points[0][axis]*_cross(points[1],points[2])[axis] for axis in range(3))/6)
            maximum_error=max(maximum_error,*errors);maximum_plane=max(maximum_plane,plane_error);maximum_line=max(maximum_line,line_error)
            if proof_stream is not None:
                proof_stream.write(json.dumps({"source_triangle_index":index,"source_component_index":source["faces"][index]["component"],
                    "native_face_entity":face["native_face_entity"],"native_solid_entity":component["native_solid_entity"],
                    "transformed_source_vertices_mm":[vertices[source_id] for source_id in ids],"native_vertices_mm":points,
                    "maximum_vertex_error_mm":max(errors),"maximum_plane_distance_mm":plane_error,"maximum_line_distance_mm":line_error,
                    "oriented_triangle_identity_verified":True,"plane_and_three_lines_verified":True},separators=(",",":"))+"\n")
        _require(len(source_components)==1,"native solid mixed or lost original connected components")
        ci=next(iter(source_components));original=source["components"][ci]
        _require(ci not in matched_components,"one original connected component was split into multiple native solids")
        matched_components.add(ci)
        _require(set(source_faces)==set(original["faces"]) and len(mapped_vertices)==len(original["vertices"]) and
                 len(set(mapped_vertices.values()))==len(original["vertices"]) and len(edge_uses)==len(original["edges"]) and
                 all(len(uses)==2 and uses[0] is not uses[1] for uses in edge_uses.values()),
                 "native shared vertex/edge/closed component topology differs from original source")
        bounds=[[min(point[axis] for point in native_points) for axis in range(3)],
                [max(point[axis] for point in native_points) for axis in range(3)]]
        expected_bounds=[[min(vertices[index][axis] for index in original["vertices"]) for axis in range(3)],
                         [max(vertices[index][axis] for index in original["vertices"]) for axis in range(3)]]
        _require(all(abs(a-b)<=COORDINATE_TOLERANCE_MM for row_a,row_b in zip(bounds,expected_bounds) for a,b in zip(row_a,row_b)),
                 "native component bounds do not match exactly once installed source pose")
        volume=math.fsum(volume_terms)
        _require(volume>0 and math.isclose(volume,original["volume_mm3"],rel_tol=VOLUME_RELATIVE_TOLERANCE,abs_tol=VOLUME_ABSOLUTE_TOLERANCE_MM3),
                 "native oriented component volume differs from original source")
        summaries.append({"source_component_index":ci,"native_solid_entity":component["native_solid_entity"],
            "face_count":len(source_faces),"edge_count":len(edge_uses),"vertex_count":len(mapped_vertices),
            "bounds_mm":bounds,"expected_installed_bounds_mm":expected_bounds,"source_volume_mm3":original["volume_mm3"],
            "native_oriented_volume_mm3":volume,"native_length_unit":component["native_length_unit"],"closed_shared_topology_verified":True})
    _require(seen==set(range(len(source["faces"]))) and matched_components==set(range(len(source["components"]))),
             "native STEP omitted original triangles/components")
    return {"complete_oriented_triangle_count":len(seen),"components":summaries,"maximum_vertex_error_mm":maximum_error,
            "maximum_plane_distance_mm":maximum_plane,"maximum_line_distance_mm":maximum_line,
            "one_to_one_all_oriented_facets_verified":True,"exact_shared_topology_verified":True}


def compare_native_step(source_path,native_step_path,output_dir,*,transform_matrix4x4,timeout_seconds=300):
    """Create a fresh full-facet receipt and JSONL proof for one native export."""
    source_path=Path(source_path);native_step_path=Path(native_step_path);output=Path(output_dir)
    _require(output.is_absolute() and not output.exists(),"fresh absolute native STEP comparison output required")
    _require(type(timeout_seconds) is int and 1<=timeout_seconds<=900,"native STEP comparison time bound must be1..900seconds")
    transform=_matrix(transform_matrix4x4)
    output.mkdir(parents=True)
    began=time.monotonic();deadline=began+timeout_seconds
    report={"schema":SCHEMA,"created_at":datetime.now(timezone.utc).isoformat(timespec="milliseconds"),"accepted":False,
        "source_path":str(source_path),"native_step_path":str(native_step_path),"source_remains_authority":True,
        "transform_matrix4x4":transform,"expected_transform_application_count":1,"comparison_length_unit":"mm",
        "thresholds_frozen_before_read":{"vertex_euclidean_distance_mm":COORDINATE_TOLERANCE_MM,
            "plane_and_line_distance_mm":COORDINATE_TOLERANCE_MM,"normal_one_minus_dot":NORMAL_DOT_TOLERANCE,
            "volume_relative":VOLUME_RELATIVE_TOLERANCE,"volume_absolute_mm3":VOLUME_ABSOLUTE_TOLERANCE_MM3},
        "shape_transfer_invoked":False,"shape_fix_invoked":False,"analyze_calls":0,"solved":False,
        "scientifically_validated":False,"campaign_import_admitted":False,"triangle_names_used_for_matching":False,
        "evidence_layer":"CAD file structural comparison; native export origin and lifecycle acceptance belong to the native controller"}
    try:
        before=_file_state(native_step_path);source=read_source(source_path)
        native=_read_schema(native_step_path,deadline=deadline)
        proof=output/"native-full-facet-identity.jsonl"
        with proof.open("x",encoding="utf-8",newline="\n") as stream:
            report["comparison"]=_compare(source,native,transform,proof_stream=stream,deadline=deadline)
        _require(_file_state(native_step_path)==before and source_path.read_bytes()==source["source_bytes"] and
                 _file_state(source_path)==source["source_file_state"],"source or native export changed during full-facet comparison")
        report.update(accepted=True,source_unchanged=True,native_export_unchanged=True,full_facet_identity_verified=True,
                      proof_path=str(proof),proof_rows=len(source["faces"]),
                      native_schema={key:native[key] for key in native if key!="components"})
    except BaseException as error:
        report.update(error=str(error),error_type=type(error).__name__)
        raise
    finally:
        report["elapsed_seconds"]=time.monotonic()-began
        with (output/"native-step-comparison.json").open("x",encoding="utf-8") as stream:
            json.dump(report,stream,indent=2,allow_nan=False);stream.write("\n")
    return report
