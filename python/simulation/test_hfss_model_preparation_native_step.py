"""Full native-STEP facet comparator regressions; never launches AEDT."""
from copy import deepcopy
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import struct

import pytest

from simulation.adapters.hfss_construction import model_preparation_faceted_step as faceted
from simulation.adapters.hfss_construction import model_preparation_native_step as compare


IDENTITY=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
INSTALLED=[[1.,0.,0.,119.5986],[0.,1.,0.,92.3485],[0.,0.,1.,-2.700000047683716],[0.,0.,0.,1.]]


@pytest.fixture
def source(tmp_path):
    vertices=[(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)]
    faces=[(0,2,1),(0,1,3),(0,3,2),(1,2,3)]
    data=bytearray(b"Native STEP comparison fixture".ljust(80,b" "))+struct.pack("<I",len(faces))
    for face in faces:data.extend(struct.pack("<12fH",0,0,0,*(value for index in face for value in vertices[index]),0))
    path=tmp_path/"original.stl";path.write_bytes(data)
    return faceted.read_source(path)


def native_topology(source,transform=INSTALLED):
    vertices=[compare._transform(point,transform) for point in source["vertices"]]
    edges={key:index+1000 for index,key in enumerate(source["edges"])}
    components=[]
    for component in source["components"]:
        faces=[]
        for index in component["faces"]:
            ids=source["faces"][index]["vertices"];points=[vertices[vertex] for vertex in ids]
            normal=faceted._unit(faceted._cross(faceted._subtract(points[1],points[0]),faceted._subtract(points[2],points[0])))
            edge_ids=[];directions=[];curves=[]
            for a,b in zip(ids,ids[1:]+ids[:1]):
                key=(min(a,b),max(a,b));start,end=[vertices[v] for v in key]
                edge_ids.append(edges[key]);directions.append(a==key[0])
                curves.append({"kind":"line","origin_mm":start,"direction":faceted._unit(faceted._subtract(end,start)),
                               "same_sense":True,"canonical_endpoints_mm":[start,end]})
            faces.append({"native_face_entity":index+2000,"native_vertex_ids":[v+100 for v in ids],
                "native_edge_ids":edge_ids,"native_edge_forward":directions,"points_mm":points,
                "edge_curves":curves,"plane_origin_mm":points[0],"plane_normal":normal})
        components.append({"native_solid_entity":3000+component["index"],"native_length_unit":{"kind":"SI","scale_to_mm":1.},"faces":faces})
    return {"components":components}


def two_component_source(source,tmp_path):
    raw=source["source_bytes"];data=bytearray(raw[:80])+struct.pack("<I",8)+raw[84:]
    for index in range(4):
        values=list(struct.unpack_from("<12fH",raw,84+index*50))
        for offset in (3,6,9):values[offset]+=3
        data.extend(struct.pack("<12fH",*values))
    path=tmp_path/"two-solids.stl";path.write_bytes(data)
    return faceted.read_source(path)


def test_pure_comparator_matches_all_oriented_triangles_and_shared_topology(source):
    stream=io.StringIO();native=native_topology(source)
    result=compare._compare(source,native,INSTALLED,proof_stream=stream)
    assert result["complete_oriented_triangle_count"]==4
    assert result["maximum_vertex_error_mm"]==0
    assert result["one_to_one_all_oriented_facets_verified"]
    assert result["exact_shared_topology_verified"]
    assert result["components"][0]["native_oriented_volume_mm3"]==pytest.approx(1/6,abs=1e-8)
    proof=[json.loads(line) for line in stream.getvalue().splitlines()]
    assert {row["source_triangle_index"] for row in proof}==set(range(4))
    assert all(row["oriented_triangle_identity_verified"] for row in proof)


def test_each_original_connected_component_is_matched_once(source,tmp_path):
    source=two_component_source(source,tmp_path)
    result=compare._compare(source,native_topology(source),INSTALLED)
    assert result["complete_oriented_triangle_count"]==8
    assert {row["source_component_index"] for row in result["components"]}=={0,1}
    assert all(row["closed_shared_topology_verified"] for row in result["components"])


@pytest.mark.parametrize("change,reason",[
    ("pose","missing/ambiguous"),("coordinate","missing/ambiguous"),("orientation","orientation was reversed"),
    ("merged","merged/split"),("duplicate","duplicated"),("missing","topology differs"),
    ("plane_offset","plane no longer contains"),("plane_sense","plane normal/sense"),
    ("line_offset","line curve no longer contains"),("curved","became curved"),("line_sense","same-sense"),
    ("vertex_split","topology differs"),("edge_winding","topology differs"),("components","component count"),
])
def test_pure_comparison_rejects_each_incomplete_or_changed_native_graph(source,change,reason):
    native=native_topology(source);face=native["components"][0]["faces"][0]
    transform=deepcopy(INSTALLED)
    if change=="pose":transform[0][3]+=1
    if change=="coordinate":face["points_mm"][0]=tuple(v+0.001 for v in face["points_mm"][0])
    if change=="orientation":face["points_mm"].reverse();face["native_vertex_ids"].reverse()
    if change=="merged":face["points_mm"].append(face["points_mm"][0])
    if change=="duplicate":native["components"][0]["faces"].append(deepcopy(face))
    if change=="missing":native["components"][0]["faces"].pop()
    if change=="plane_offset":face["plane_origin_mm"]=tuple(value+0.001*n for value,n in zip(face["plane_origin_mm"],face["plane_normal"]))
    if change=="plane_sense":face["plane_normal"]=tuple(-v for v in face["plane_normal"])
    if change=="line_offset":
        curve=face["edge_curves"][0];curve["origin_mm"]=tuple(value+0.001*n for value,n in zip(curve["origin_mm"],face["plane_normal"]))
    if change=="curved":face["edge_curves"][0]["kind"]="bspline"
    if change=="line_sense":face["edge_curves"][0]["same_sense"]=False
    if change=="vertex_split":face["native_vertex_ids"][0]=99999
    if change=="edge_winding":face["native_edge_forward"][0]=not face["native_edge_forward"][0]
    if change=="components":native["components"].append(deepcopy(native["components"][0]))
    with pytest.raises(ValueError,match=reason):compare._compare(source,native,transform)


def test_tolerances_are_frozen_and_apply_to_measured_coordinates(source):
    native=native_topology(source)
    shift=0.5*compare.COORDINATE_TOLERANCE_MM
    def moved(point):return tuple(value+(shift if axis==0 else 0) for axis,value in enumerate(point))
    for face in native["components"][0]["faces"]:
        face["points_mm"]=[moved(point) for point in face["points_mm"]]
        face["plane_origin_mm"]=moved(face["plane_origin_mm"])
        for curve in face["edge_curves"]:
            curve["origin_mm"]=moved(curve["origin_mm"])
            curve["canonical_endpoints_mm"]=[moved(point) for point in curve["canonical_endpoints_mm"]]
    report=compare._compare(source,native,INSTALLED)
    assert report["maximum_vertex_error_mm"]==pytest.approx(shift)
    assert compare.COORDINATE_TOLERANCE_MM==1e-6
    assert compare.NORMAL_DOT_TOLERANCE==1e-9
    assert compare.VOLUME_RELATIVE_TOLERANCE==1e-4


@pytest.mark.parametrize("change",["scale","reflection","projective","nonfinite"])
def test_declared_transform_must_be_explicit_proper_rigid_matrix(change):
    matrix=deepcopy(INSTALLED)
    if change=="scale":matrix[0][0]=2
    if change=="reflection":matrix[0][0]=-1
    if change=="projective":matrix[3][0]=1
    if change=="nonfinite":matrix[0][3]=float("nan")
    with pytest.raises(ValueError):compare._matrix(matrix)


@pytest.mark.parametrize("name",["StepRepr_MappedItem","StepRepr_RepresentationMap","StepRepr_ItemDefinedTransformation",
    "StepRepr_RepresentationRelationshipWithTransformation","StepGeom_CartesianTransformationOperator3d",
    "StepShape_ContextDependentShapeRepresentation"])
def test_unknown_assembly_placement_semantics_fail_closed(name):
    with pytest.raises(ValueError,match="mapped/assembly transform"):compare._unsupported_placements(["StepGeom_Plane",name])


@pytest.mark.parametrize("location,axis,reference",[
    ((1e-15,0.,0.),(0.,0.,1.),(1.,0.,0.)),
    ((0.,0.,0.),(0.,0.,-1.),(1.,0.,0.)),
    ((0.,0.,0.),(0.,0.,1.),(0.,1.,0.)),
    ((0.,0.,0.),(0.,0.,1.),(-1.,0.,0.)),
])
def test_presentation_exception_never_tolerates_a_nonidentity_placement(location,axis,reference):
    with pytest.raises(ValueError,match="exact explicit Global identity"):compare._identity_placement(location,axis,reference)


def test_linear_bspline_certificate_preserves_its_finite_parameter_domain():
    result=compare._linear_bspline([(1.,2.,3.),(4.,6.,3.)],1,[2.5,17.],[2,2],False,False)
    assert result["origin_mm"]==(1.,2.,3.)
    assert result["direction"]==pytest.approx((0.6,0.8,0.))
    assert result["segment_length_mm"]==5.
    assert result["knots"]==[2.5,17.] and result["knot_multiplicities"]==[2,2]


@pytest.mark.parametrize("change",["degree","extra_pole","coincident_poles","nonfinite","repeated_knots",
    "reversed_knots","extra_knot","unclamped","closed","unknown_closed","self_intersect","unknown_self_intersect"])
def test_linear_bspline_certificate_refuses_ambiguous_or_curved_variants(change):
    args=[[(0.,0.,0.),(1.,0.,0.)],1,[0.,1.],[2,2],False,False]
    if change=="degree":args[1]=2
    if change=="extra_pole":args[0].append((2.,1.,0.))
    if change=="coincident_poles":args[0][1]=args[0][0]
    if change=="nonfinite":args[0][1]=(float("nan"),0.,0.)
    if change=="repeated_knots":args[2]=[0.,0.]
    if change=="reversed_knots":args[2]=[1.,0.]
    if change=="extra_knot":args[2]=[0.,.5,1.]
    if change=="unclamped":args[3]=[1,1]
    if change=="closed":args[4]=True
    if change=="unknown_closed":args[4]=None
    if change=="self_intersect":args[5]=True
    if change=="unknown_self_intersect":args[5]=None
    with pytest.raises(ValueError):compare._linear_bspline(*args)


def test_reference_inventory_excludes_quoted_and_commented_false_parents(tmp_path):
    path=tmp_path/"refs.step"
    path.write_text("#1=REPRESENTATION_MAP(#4,#5);\n#2=MAPPED_ITEM('semi; and quote '' #1',#1,#4);\n"
        "#3=DRAUGHTING_MODEL(' #1 is not a parent',(#2),#5);\n#4=AXIS2_PLACEMENT_3D('');\n"
        "#5=REPRESENTATION_CONTEXT('/* #1 */','');\n/* #6=UNKNOWN(#1); */\n")
    result=compare._presentation_reference_rosters(path,5)
    assert result["mapped_item_count"]==result["representation_map_count"]==1
    assert result["complete_entity_count"]==5


@pytest.mark.parametrize("extra",["#6=UNKNOWN(#1);","#6=SHAPE_REPRESENTATION('',(#2),#5);",
    "#6=REPRESENTATION_MAP(#4,#5);","#6=UNKNOWN(#999);","#6=UNKNOWN(#4); #6=UNKNOWN(#4);"])
def test_reference_inventory_refuses_all_unknown_mapping_parents_unbound_maps_and_bad_refs(tmp_path,extra):
    path=tmp_path/"unsafe-refs.step"
    path.write_text("#1=REPRESENTATION_MAP(#4,#5); #2=MAPPED_ITEM('',#1,#4); #3=DRAUGHTING_MODEL('',(#2),#5); "
        "#4=AXIS2_PLACEMENT_3D(''); #5=REPRESENTATION_CONTEXT('',''); "+extra)
    with pytest.raises(ValueError):compare._presentation_reference_rosters(path,6)


def test_reference_inventory_honors_the_existing_comparison_deadline(tmp_path):
    path=tmp_path/"expired.step";path.write_text("#1=REPRESENTATION_CONTEXT('','');")
    with pytest.raises(ValueError,match="deadline exhausted"):compare._presentation_reference_rosters(path,1,deadline=0.)


def ocp_available():
    try:return importlib.util.find_spec("OCP") is not None and importlib.metadata.version("cadquery-ocp")=="7.9.3.1.1"
    except (ImportError,importlib.metadata.PackageNotFoundError):return False


def write_schema_fixture(source,path,transform,scale_to_mm):
    world=deepcopy(source)
    world["vertices"]=[tuple(value/scale_to_mm for value in compare._transform(point,transform)) for point in source["vertices"]]
    for face in world["faces"]:
        a,b,c=[world["vertices"][index] for index in face["vertices"]]
        face["normal"]=faceted._unit(faceted._cross(faceted._subtract(b,a),faceted._subtract(c,a)))
    written=faceted.write_step(world,path)
    text=re.sub(r"'triangle_[0-9]+'","''",path.read_text())
    if scale_to_mm==1000:text=text.replace("SI_UNIT(.MILLI.,.METRE.)","SI_UNIT($,.METRE.)")
    path.write_text(text)
    return written


def add_hoops_identity_presentation(path,change=None):
    text=path.read_text()
    extra="""#99000=CARTESIAN_POINT('',(0.,0.,0.));
#99001=DIRECTION('',(0.,0.,1.));
#99002=DIRECTION('',(1.,0.,0.));
#99003=AXIS2_PLACEMENT_3D('',#99000,#99001,#99002);
#99004=SHAPE_REPRESENTATION('source_axes',(#99003),#17);
#99005=SHAPE_REPRESENTATION_RELATIONSHIP('','',#99004,#11);
#99006=REPRESENTATION_MAP(#99003,#99004);
#99007=MAPPED_ITEM('',#99006,#99003);
#99008=DRAUGHTING_MODEL('',(#99007),#17);
"""
    if change=="nonidentity":extra=extra.replace("#99000=CARTESIAN_POINT('',(0.,0.,0.))","#99000=CARTESIAN_POINT('',(0.001,0.,0.))")
    if change=="geometric_source":extra=extra.replace("REPRESENTATION_MAP(#99003,#99004)","REPRESENTATION_MAP(#99003,#11)")
    if change=="geometric_parent":extra=extra.replace("DRAUGHTING_MODEL","SHAPE_REPRESENTATION")
    if change=="extra_reference":extra+="#99009=SHAPE_REPRESENTATION('',(#99007),#17);\n"
    if change=="unbound_map":extra+="#99009=REPRESENTATION_MAP(#99003,#99004);\n"
    if change=="distinct_target":
        extra+="#99009=AXIS2_PLACEMENT_3D('',#99000,#99001,#99002);\n"
        extra=extra.replace("MAPPED_ITEM('',#99006,#99003)","MAPPED_ITEM('',#99006,#99009)")
    if change=="extra_source_item":extra=extra.replace("SHAPE_REPRESENTATION('source_axes',(#99003)","SHAPE_REPRESENTATION('source_axes',(#99003,#99002)")
    if change=="different_context":
        extra+="#99009=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#14,#15,#16))REPRESENTATION_CONTEXT('','other'));\n"
        extra=extra.replace("DRAUGHTING_MODEL('',(#99007),#17)","DRAUGHTING_MODEL('',(#99007),#99009)")
    path.write_text(text.replace("ENDSEC;\nEND-ISO",extra+"ENDSEC;\nEND-ISO"))


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
def test_actual_schema_identity_presentation_is_ignored_only_after_complete_binding(source,tmp_path):
    path=tmp_path/"identity-presentation.step";write_schema_fixture(source,path,INSTALLED,1.)
    add_hoops_identity_presentation(path)
    native=compare._read_schema(path)
    assert len(native["identity_presentation_mappings"])==1
    assert native["identity_presentation_mappings"][0]["exact_global_identity_verified"]
    assert native["identity_presentation_mappings"][0]["geometry_read_from_direct_brep_only"]
    assert compare._compare(source,native,INSTALLED)["complete_oriented_triangle_count"]==4


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("change",["nonidentity","geometric_source","geometric_parent","extra_reference",
    "unbound_map","distinct_target","extra_source_item","different_context"])
def test_actual_schema_refuses_geometric_nonidentity_or_unknown_presentation_maps(source,tmp_path,change):
    path=tmp_path/"unsafe-presentation.step";write_schema_fixture(source,path,INSTALLED,1.)
    add_hoops_identity_presentation(path,change)
    with pytest.raises(ValueError):compare._read_schema(path)


def replace_one_edge_with_bspline(source,path,written,change=None):
    edge_key=next(iter(written["edge_entities"]));edge=written["edge_entities"][edge_key]
    first,second=edge_key[1]
    poles=[written["vertex_entities"][edge_key[0],vi][0] for vi in (first,second)]
    text=path.read_text();degree=1;mult="(2,2)";closed=".F.";intersect=".F."
    if change=="reverse_sense":poles.reverse();text=re.sub(rf"(#{edge}=EDGE_CURVE\([^;]+,)\.T\.\);",r"\1.F.);",text)
    if change=="curved":degree=2;poles.insert(1,written["vertex_entities"][0,next(vi for vi in range(4) if vi not in (first,second))][0]);mult="(3,3)"
    if change=="closed_unknown":closed=".U."
    if change=="self_unknown":intersect=".U."
    if change=="unclamped":mult="(1,3)"
    if change=="short_span":
        a,b=[compare._transform(source["vertices"][vi],INSTALLED) for vi in (first,second)]
        middle=tuple((x+y)/2 for x,y in zip(a,b));text=text.replace("ENDSEC;\nEND-ISO",f"#99051=CARTESIAN_POINT('',{faceted._vector(middle)});\nENDSEC;\nEND-ISO")
        poles[1]=99051
    if change=="rational":
        entity=f"#99050=(BOUNDED_CURVE()B_SPLINE_CURVE(1,(#{poles[0]},#{poles[1]}),.UNSPECIFIED.,.F.,.F.)B_SPLINE_CURVE_WITH_KNOTS((2,2),(2.,3.),.UNSPECIFIED.)CURVE()GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE((1.,1.))REPRESENTATION_ITEM(''));\n"
    else:entity=f"#99050=B_SPLINE_CURVE_WITH_KNOTS('',{degree},({','.join('#'+str(v) for v in poles)}),.UNSPECIFIED.,{closed},{intersect},{mult},(2.,3.),.UNSPECIFIED.);\n"
    text=re.sub(rf"(#{edge}=EDGE_CURVE\('',#[0-9]+,#[0-9]+,)#[0-9]+,",r"\g<1>#99050,",text)
    path.write_text(text.replace("ENDSEC;\nEND-ISO",entity+"ENDSEC;\nEND-ISO"))


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("change",[None,"reverse_sense"])
def test_actual_schema_degree1_two_pole_bspline_obeys_unchanged_line_and_topology_gates(source,tmp_path,change):
    path=tmp_path/"linear-bspline.step";written=write_schema_fixture(source,path,INSTALLED,1.)
    replace_one_edge_with_bspline(source,path,written,change)
    native=compare._read_schema(path)
    curves=[curve for comp in native["components"] for face in comp["faces"] for curve in face["edge_curves"]]
    assert sum(curve["native_curve_encoding"]=="nonrational_degree1_two_pole_clamped_bspline" for curve in curves)==2
    assert compare._compare(source,native,INSTALLED)["complete_oriented_triangle_count"]==4


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("change",["curved","rational","closed_unknown","self_unknown","unclamped","short_span"])
def test_actual_schema_refuses_other_splines_or_out_of_span_edge_endpoints(source,tmp_path,change):
    path=tmp_path/"unsafe-bspline.step";written=write_schema_fixture(source,path,INSTALLED,1.)
    replace_one_edge_with_bspline(source,path,written,change)
    with pytest.raises(ValueError):compare._read_schema(path)


Q06_ROOT=Path(os.environ.get("METACLAW_Q06_NATIVE_EVIDENCE","J:/MetaClaw/Experiments/mh81-20261101/diagnostics/q06-faceted-step-native/closed-20261102T034158.773Z"))
@pytest.mark.skipif(not ocp_available() or not (Q06_ROOT/"PROOF.json").is_file(),reason="retained closed q06 Native evidence and existing OCP required")
def test_actual_closed_q06_reaches_geometry_rejection_and_never_gains_acceptance(tmp_path):
    provenance=json.loads((Q06_ROOT/"PROOF.json").read_text())
    assert provenance["actual_export_frame"]=="original_source_identity" and provenance["assembly_transform_count"]==0
    with pytest.raises(ValueError) as failure:
        compare.compare_native_step(provenance["retained_frozen_original_stl"],provenance["retained_failed_native_step"],tmp_path/"q06-comparison",
            transform_matrix4x4=IDENTITY,timeout_seconds=600)
    assert "presentation" not in str(failure.value) and "mapped/assembly" not in str(failure.value)
    assert any(reason in str(failure.value) for reason in ("finite linear spline span","exactly one triangle","merged/split","missing/ambiguous","plane no longer contains","normal/sense"))
    receipt=json.loads((tmp_path/"q06-comparison/native-step-comparison.json").read_text())
    assert receipt["accepted"] is False and receipt["campaign_import_admitted"] is False
    assert receipt["thresholds_frozen_before_read"]["vertex_euclidean_distance_mm"]==1e-6
    assert receipt["thresholds_frozen_before_read"]["normal_one_minus_dot"]==1e-9


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("scale,transform",[(1.,INSTALLED),(1000.,[[-1.,0.,0.,2.],[0.,-1.,0.,3.],[0.,0.,1.,4.],[0.,0.,0.,1.]])])
def test_real_occt_schema_read_matches_renamed_transformed_triangles_and_explicit_units(tmp_path,source,scale,transform):
    path=tmp_path/"native-like.step";write_schema_fixture(source,path,transform,scale)
    report=compare.compare_native_step(Path(source["source_path"]),path,tmp_path/"comparison",transform_matrix4x4=transform)
    assert report["accepted"] and report["full_facet_identity_verified"]
    assert report["proof_rows"]==4 and report["comparison"]["complete_oriented_triangle_count"]==4
    assert not report["shape_transfer_invoked"] and not report["shape_fix_invoked"]
    assert not report["triangle_names_used_for_matching"] and not report["campaign_import_admitted"]
    assert report["comparison"]["components"][0]["native_length_unit"]["scale_to_mm"]==scale
    assert "model rank" in report["native_schema"]["native_entity_identifier_kind"]


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
def test_schema_reader_preserves_multiple_disconnected_solids(source,tmp_path):
    source=two_component_source(source,tmp_path)
    path=tmp_path/"multiple.step";write_schema_fixture(source,path,INSTALLED,1.)
    native=compare._read_schema(path)
    report=compare._compare(source,native,INSTALLED)
    assert len(report["components"])==2
    assert native["topology_counts"]=={"faces":8,"edges":12,"vertices":8,"solids":2}


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("preferred",["CURVE_3D","PCURVE_S1"])
def test_surface_curve_requires_the_explicit3d_line_to_be_authoritative(source,tmp_path,preferred):
    path=tmp_path/"surface-curve.step";written=write_schema_fixture(source,path,INSTALLED,1.)
    text=path.read_text();edge_key=next(iter(written["edge_entities"]));edge_id=written["edge_entities"][edge_key]
    line=int(re.search(rf"#{edge_id}=EDGE_CURVE\('',#[0-9]+,#[0-9]+,#([0-9]+),",text)[1])
    uses=source["edges"][edge_key[1]]["uses"]
    planes=[written["face_entities"][face_index]["plane_entity"] for face_index,_ in uses]
    text=text.replace("ENDSEC;\nEND-ISO",f"#99998=SURFACE_CURVE('',#{line},(#{planes[0]},#{planes[1]}),.{preferred}.);\nENDSEC;\nEND-ISO")
    text=re.sub(rf"(#{edge_id}=EDGE_CURVE\('',#[0-9]+,#[0-9]+,)#{line},",r"\g<1>#99998,",text)
    path.write_text(text)
    if preferred=="CURVE_3D":
        assert compare._compare(source,compare._read_schema(path),INSTALLED)["one_to_one_all_oriented_facets_verified"]
    else:
        with pytest.raises(ValueError,match="authoritative p-curve"):compare._read_schema(path)


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("change,reason",[
    ("missing_unit","units are missing"),("ambiguous_unit","units are missing or ambiguous"),
    ("unit_scale","missing/ambiguous"),("extra_face","unreferenced/extra"),("face_sense","plane normal/sense"),
])
def test_independent_schema_rejects_unbound_units_extra_material_faces_and_wrong_face_sense(source,tmp_path,change,reason):
    path=tmp_path/"invalid-native.step";written=write_schema_fixture(source,path,INSTALLED,1.)
    text=path.read_text()
    if change=="missing_unit":text=text.replace("GLOBAL_UNIT_ASSIGNED_CONTEXT((#14,#15,#16))","GLOBAL_UNIT_ASSIGNED_CONTEXT((#15,#16))")
    if change=="ambiguous_unit":text=text.replace("GLOBAL_UNIT_ASSIGNED_CONTEXT((#14,#15,#16))","GLOBAL_UNIT_ASSIGNED_CONTEXT((#14,#14,#15,#16))")
    if change=="unit_scale":text=text.replace("SI_UNIT(.MILLI.,.METRE.)","SI_UNIT($,.METRE.)")
    if change=="extra_face":
        face=written["face_entities"][0]["face_entity"];entity=re.search(rf"#{face}=(.*);",text)[1]
        text=text.replace("ENDSEC;\nEND-ISO",f"#99995={entity};\nENDSEC;\nEND-ISO")
    if change=="face_sense":
        face=written["face_entities"][0]["face_entity"]
        text=re.sub(rf"(#{face}=ADVANCED_FACE\([^;]+,)\.T\.\);",r"\1.F.);",text)
    path.write_text(text)
    with pytest.raises(ValueError,match=reason):compare._compare(source,compare._read_schema(path),INSTALLED)


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("encoding",["face_same_sense","bound_orientation","edge_same_sense"])
def test_schema_reader_honors_equivalent_native_orientation_encodings(tmp_path,source,encoding):
    path=tmp_path/"orientations.step";written=write_schema_fixture(source,path,INSTALLED,1.)
    text=path.read_text()
    if encoding=="face_same_sense":
        face=written["face_entities"][0]
        placement=int(re.search(rf"#{face['plane_entity']}=PLANE\('',#([0-9]+)\)",text)[1])
        normal=int(re.search(rf"#{placement}=AXIS2_PLACEMENT_3D\('',#[0-9]+,#([0-9]+),",text)[1])
        expected=source["faces"][0]["normal"]
        text=re.sub(rf"#{normal}=DIRECTION\([^;]+;",f"#{normal}=DIRECTION('',{faceted._vector([-value for value in expected])});",text)
        face_id=face["face_entity"]
        text=re.sub(rf"(#{face_id}=ADVANCED_FACE\([^;]+,)\.T\.\);",r"\1.F.);",text)
    if encoding=="bound_orientation":
        face=written["face_entities"][0]
        bound=int(re.search(rf"#{face['face_entity']}=ADVANCED_FACE\('',\(#([0-9]+)\)",text)[1])
        loop=int(re.search(rf"#{bound}=FACE_OUTER_BOUND\('',#([0-9]+),",text)[1])
        oriented=face["oriented_edge_entities"]
        text=re.sub(rf"#{loop}=EDGE_LOOP\([^;]+;",f"#{loop}=EDGE_LOOP('',({','.join('#'+str(v) for v in reversed(oriented))}));",text)
        text=re.sub(rf"(#{bound}=FACE_OUTER_BOUND\('',#[0-9]+,)\.T\.\);",r"\1.F.);",text)
        for entity in oriented:
            pattern=rf"(#{entity}=ORIENTED_EDGE\('',\*,\*,#[0-9]+,)(\.T\.|\.F\.)(\);)"
            text=re.sub(pattern,lambda m:m[1]+('.F.' if m[2]=='.T.' else '.T.')+m[3],text)
    if encoding=="edge_same_sense":
        edge=next(iter(written["edge_entities"].values()))
        line=int(re.search(rf"#{edge}=EDGE_CURVE\('',#[0-9]+,#[0-9]+,#([0-9]+),",text)[1])
        vector=int(re.search(rf"#{line}=LINE\('',#[0-9]+,#([0-9]+)\)",text)[1])
        direction=int(re.search(rf"#{vector}=VECTOR\('',#([0-9]+),",text)[1])
        values=[float(value) for value in re.search(rf"#{direction}=DIRECTION\('',\(([^)]+)\)\)",text)[1].split(',')]
        text=re.sub(rf"#{direction}=DIRECTION\([^;]+;",f"#{direction}=DIRECTION('',{faceted._vector([-value for value in values])});",text)
        text=re.sub(rf"(#{edge}=EDGE_CURVE\([^;]+,)\.T\.\);",r"\1.F.);",text)
    path.write_text(text)
    native=compare._read_schema(path)
    report=compare._compare(source,native,INSTALLED)
    assert report["one_to_one_all_oriented_facets_verified"]


def test_failure_receipt_preserves_pending_native_and_scientific_status(tmp_path,source,monkeypatch):
    path=tmp_path/"native.step";path.write_text("placeholder")
    monkeypatch.setattr(compare,"_read_schema",lambda *args,**kwargs:native_topology(source,IDENTITY))
    with pytest.raises(ValueError):compare.compare_native_step(source["source_path"],path,tmp_path/"failed",transform_matrix4x4=INSTALLED)
    report=json.loads((tmp_path/"failed"/"native-step-comparison.json").read_text())
    assert not report["accepted"] and not report["campaign_import_admitted"]
    assert report["analyze_calls"]==0 and not report["scientifically_validated"]
