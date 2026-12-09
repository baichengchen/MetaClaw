"""Exact facet-translation checks. No AEDT API, launch, repair or solve."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import re
import struct

import pytest

from simulation.adapters.hfss_construction import model_preparation_faceted_step as converter


VERTICES = [(0.,0.,0.), (1.,0.,0.), (0.,1.,0.), (0.,0.,1.)]
FACES = [(0,2,1), (0,1,3), (0,3,2), (1,2,3)]


def write_stl(path, *, vertices=None, faces=None):
    vertices=VERTICES if vertices is None else vertices
    faces=FACES if faces is None else faces
    data=bytearray(b"Exact oriented facet test".ljust(80,b" "))+struct.pack("<I",len(faces))
    for face in faces:
        data.extend(struct.pack("<12fH",0,0,0,*(value for index in face for value in vertices[index]),0))
    path.write_bytes(data)
    return path


@pytest.fixture
def source(tmp_path):
    return converter.read_source(write_stl(tmp_path/"original.stl"))


def test_source_graph_preserves_all_oriented_triangles_and_shares_exact_edges(source):
    assert len(source["faces"])==4
    assert len(source["vertices"])==4
    assert len(source["edges"])==6
    assert [face["vertices"] for face in source["faces"]]==[[0,1,2],[0,2,3],[0,3,1],[2,1,3]]
    component=source["components"][0]
    assert component["bounds_mm"]==[[0.,0.,0.],[1.,1.,1.]]
    assert component["volume_mm3"]==pytest.approx(1/6)
    assert component["euler_characteristic"]==2
    assert all(len(edge["uses"])==2 and edge["uses"][0][1]!=edge["uses"][1][1]
               for edge in source["edges"].values())


@pytest.mark.parametrize("kind, reason", [
    ("open", "open edges"),
    ("winding", "winding is inconsistent"),
    ("nonmanifold", "nonmanifold edge"),
    ("repeat", "repeated-vertex"),
    ("degenerate", "zero-area"),
    ("inward", "nonpositive/inward"),
    ("nonfinite", "nonfinite"),
])
def test_invalid_source_is_rejected_without_repairs(tmp_path,kind,reason):
    vertices=list(VERTICES);faces=list(FACES)
    if kind=="open":faces.pop()
    if kind=="winding":faces[0]=tuple(reversed(faces[0]))
    if kind=="nonmanifold":faces.append(FACES[0])
    if kind=="repeat":faces[0]=(0,0,1)
    if kind=="degenerate":vertices[2]=(2.,0.,0.)
    if kind=="inward":faces=[tuple(reversed(face)) for face in faces]
    if kind=="nonfinite":vertices[0]=(float("inf"),0.,0.)
    path=write_stl(tmp_path/"invalid.stl",vertices=vertices,faces=faces)
    before=path.read_bytes()
    with pytest.raises(ValueError,match=reason):converter.read_source(path)
    assert path.read_bytes()==before


def test_binary_input_and_triangle_bound_are_strict(tmp_path):
    path=write_stl(tmp_path/"original.stl")
    with pytest.raises(ValueError,match="bounded binary-input"):converter.read_source(path,max_triangles=3)
    path.write_bytes(path.read_bytes()+b"trailer")
    with pytest.raises(ValueError,match="complete binary STL"):converter.read_source(path)
    path.write_text("solid ascii\nendsolid ascii\n")
    with pytest.raises(ValueError,match="bounded binary-input"):converter.read_source(path)


def test_disconnected_components_keep_separate_topology_even_at_shared_point(tmp_path):
    vertices=VERTICES+[(x+1,y,z) for x,y,z in VERTICES]
    faces=FACES+[tuple(index+4 for index in face) for face in FACES]
    graph=converter.read_source(write_stl(tmp_path/"touching.stl",vertices=vertices,faces=faces))
    assert len(graph["components"])==2
    assert len(graph["vertices"])==7
    assert sum(len(component["vertices"]) for component in graph["components"])==8
    step=tmp_path/"touching.step"
    converter.write_step(graph,step)
    observed=converter.read_step(step,graph)
    assert (observed["solid_count"],observed["face_count"],observed["edge_count"],observed["vertex_count"])==(2,8,12,8)


def test_manual_step_roundtrip_preserves_every_triangle_not_only_volume(tmp_path,source):
    step=tmp_path/"exact.step"
    written=converter.write_step(source,step)
    observed=converter.read_step(step,source)
    assert written["entity_count"]==len(re.findall(r"^#[0-9]+=",step.read_text(),re.MULTILINE))
    assert (observed["solid_count"],observed["face_count"],observed["edge_count"],observed["vertex_count"])==(1,4,6,4)
    for index,face in observed["faces"].items():
        assert face["points"]==[source["vertices"][vertex] for vertex in source["faces"][index]["vertices"]]
        assert face["maximum_plane_distance_mm"]<=converter.COORDINATE_TOLERANCE_MM
    assert step.read_text().count("ADVANCED_FACE(")==len(source["faces"])
    assert "FACETED_BREP" not in step.read_text()


@pytest.mark.parametrize("mutation, reason", [
    ("units", "STEP units"),
    ("coordinate", "source|curve"),
    ("winding", "connected|open|source|curve"),
    ("triangle", "extra/duplicate|incomplete"),
    ("plane", "plane orientation|unit vector"),
    ("extra_edge", "extra topology"),
    ("extra_face", "extra faces"),
    ("curve", "unexpected topology/geometry"),
    ("shell_face", "incomplete|missing/extra"),
    ("duplicate_entity", "duplicate STEP entity"),
])
def test_full_step_reparse_rejects_each_geometry_topology_change(tmp_path,source,mutation,reason):
    step=tmp_path/"exact.step";written=converter.write_step(source,step)
    text=step.read_text()
    if mutation=="units":text=text.replace("SI_UNIT(.MILLI.,.METRE.)","SI_UNIT($,.METRE.)",1)
    if mutation=="coordinate":text=text.replace("CARTESIAN_POINT('',(0.0,0.0,0.0))","CARTESIAN_POINT('',(0.125,0.0,0.0))",1)
    if mutation=="winding":
        text=re.sub(r"(ORIENTED_EDGE\('',\*,\*,#[0-9]+,)\.T\.",r"\1.F.",text,count=1)
    if mutation=="triangle":text=text.replace("triangle_00000001","triangle_00000000",1)
    if mutation=="plane":
        plane=written["face_entities"][0]["plane_entity"]
        placement=int(re.search(rf"#{plane}=PLANE\('',#([0-9]+)\)",text)[1])
        normal=int(re.search(rf"#{placement}=AXIS2_PLACEMENT_3D\('',#[0-9]+,#([0-9]+),",text)[1])
        text=re.sub(rf"#{normal}=DIRECTION\([^;]+;",f"#{normal}=DIRECTION('',(0.0,0.0,1.0));",text)
    if mutation=="extra_edge":
        edge_id=next(iter(written["edge_entities"].values()))
        row=re.search(rf"#{edge_id}=(.*);",text)[1]
        text=text.replace("ENDSEC;\nEND-ISO",f"#999999={row};\nENDSEC;\nEND-ISO")
    if mutation=="extra_face":
        face_id=written["face_entities"][0]["face_entity"]
        row=re.search(rf"#{face_id}=(.*);",text)[1]
        text=text.replace("ENDSEC;\nEND-ISO",f"#999999={row};\nENDSEC;\nEND-ISO")
    if mutation=="curve":text=text.replace("=LINE(","=CIRCLE(",1)
    if mutation=="shell_face":
        text=re.sub(r"(CLOSED_SHELL\('component_0000',\(#[0-9]+),#[0-9]+",r"\1",text,count=1)
    if mutation=="duplicate_entity":text=text.replace("ENDSEC;\nEND-ISO","#14=INVALID();\nENDSEC;\nEND-ISO")
    step.write_text(text)
    with pytest.raises(ValueError,match=reason):converter.read_step(step,source)


def test_existing_derivative_is_never_overwritten(tmp_path,source):
    path=tmp_path/"existing.step";path.write_text("retained")
    with pytest.raises(ValueError,match="overwrite"):converter.write_step(source,path)
    assert path.read_text()=="retained"


def test_power8_construction_graph_is_exactly_reversible_and_preserves_the_original_graph(source):
    from copy import deepcopy
    original=deepcopy(source)
    conditioned=converter._construction_graph(source,8)
    assert source==original and conditioned is not source
    assert conditioned["faces"]==source["faces"] and conditioned["edges"]==source["edges"]
    assert [[math.ldexp(value,-8) for value in point] for point in conditioned["vertices"]]==[list(point) for point in source["vertices"]]
    assert conditioned["components"][0]["volume_mm3"]==math.ldexp(source["components"][0]["volume_mm3"],24)
    assert converter._construction_graph(source,0) is source


@pytest.mark.parametrize("power",[True,False,1,-8,10,20,8.,"8",None])
def test_unsupported_construction_scaling_refuses_before_output_creation(tmp_path,power):
    source=write_stl(tmp_path/"original.stl");output=tmp_path/"no-output"
    with pytest.raises(ValueError,match="scale power"):
        converter.convert(source,output,construction_scale_power=power)
    assert not output.exists()


@pytest.fixture
def static_evidence(tmp_path,source):
    """Synthetic attestations isolate reparse/receipt binding; never native proof."""
    step=tmp_path/"source.step";converter.write_step(source,step)
    parsed=converter.read_step(step,source)
    component=source["components"][0]
    brep={"component_index":0,"brep_check_valid":True,"all_oriented_facets_verified":True,
          "counts":{"faces":4,"edges":6,"vertices":4},"bounds_mm":component["bounds_mm"],
          "source_volume_mm3":component["volume_mm3"],"brep_volume_mm3":component["volume_mm3"],
          "source_euler_characteristic":2,"brep_euler_characteristic":2}
    report={"schema":converter.SCHEMA,"accepted":True,"length_unit":"mm","source_path":source["source_path"],
        "cad_environment":{"cadquery_ocp":"7.9.3.1.1"},"source_remains_authority":True,"derivative_explicit":True,
        "strict_oriented_facet_identity_verified":True,"source_unchanged":True,"native_hfss_admitted":False,
        "external_general_step_reader_verified":False,"sewing_healing_merge_decimation_applied":False,
        "qualified":False,"scientifically_validated":False,"analyze_calls":0,
        "numerical_verification_thresholds":{"vertex_coordinate_error_mm":0.,"plane_distance_mm":converter.COORDINATE_TOLERANCE_MM,
            "volume_relative":converter.VOLUME_RELATIVE_TOLERANCE,"volume_absolute_mm3":converter.VOLUME_ABSOLUTE_TOLERANCE_MM3},
        "source_triangle_count":4,"source_coordinate_count":4,"component_count":1,"source_bytes":len(source["source_bytes"]),
        "step_bytes":step.stat().st_size,"facet_identity_rows":4,
        "shared_topology_counts":{key:parsed[key] for key in ("solid_count","face_count","edge_count","vertex_count")},
        "constructed_brep_components":[brep],"reconstructed_brep_components":[brep]}
    receipt=tmp_path/"conversion.json";receipt.write_text(json.dumps(report))
    schema={"occt_schema_read_succeeded":True,"syntax_and_semantic_failures":0,"checks":[],"shape_transfer_invoked":False,
        "shape_fix_invoked":False,"imported_geometry_qualified":False,"full_oriented_facet_identity_schema_verified":True,
        "verified_facet_count":4,"step_model_entity_count":parsed["step_entity_count"],
        "topology_counts":{"faces":4,"edges":6,"vertices":4,"solids":1}}
    schema_path=tmp_path/"schema.json";schema_path.write_text(json.dumps(schema))
    proof=tmp_path/"facets.jsonl"
    rows=[]
    for index,face in enumerate(source["faces"]):
        observed=parsed["faces"][index];points=[source["vertices"][vertex] for vertex in face["vertices"]]
        rows.append({"source_triangle_index":index,"component_index":0,"source_vertex_ids":face["vertices"],
            "source_vertices_mm":points,"step_face_entity":observed["face_entity"],"step_vertex_entities":observed["vertex_entities"],
            "step_edge_entities":observed["edge_entities"],"reopened_brep_vertices_mm":points,"maximum_vertex_error_mm":0.,
            "maximum_plane_distance_mm":observed["maximum_plane_distance_mm"],"planar_face_verified":True,
            "linear_edges_verified":True,"oriented_triangle_identity_verified":True})
    proof.write_text("".join(json.dumps(row)+"\n" for row in rows))
    return {"source_path":source["source_path"],"step_path":step,"conversion_receipt_path":receipt,
            "facet_evidence_path":proof,"independent_schema_receipt_path":schema_path}


@pytest.fixture
def conditioned_evidence(static_evidence):
    """Synthetic attestations test complete source/construction evidence binding."""
    paths=dict(static_evidence);source=converter.read_source(paths["source_path"])
    construction=converter._construction_graph(source,8)
    step=Path(paths["step_path"]).with_name("conditioned.step")
    converter.write_step(construction,step);parsed=converter.read_step(step,construction);paths["step_path"]=step
    report=json.loads(paths["conversion_receipt_path"].read_text())
    report.update(construction_scale_power=8,source_to_construction_scale=256,construction_to_source_scale=0.00390625,
                  required_native_model_extent=10000,exact_construction_inverse_normalization_verified=True,step_bytes=step.stat().st_size)
    for category in ("constructed_brep_components","reconstructed_brep_components"):
        row=report[category][0];raw=construction["components"][0]
        row.update(construction_bounds_mm=raw["bounds_mm"],construction_source_volume_mm3=raw["volume_mm3"],
                   construction_brep_volume_mm3=math.ldexp(row["brep_volume_mm3"],24))
    paths["conversion_receipt_path"].write_text(json.dumps(report))
    schema=json.loads(paths["independent_schema_receipt_path"].read_text())
    schema.update(construction_scale_power=8,source_to_construction_scale=256,construction_to_source_scale=0.00390625,required_native_model_extent=10000)
    paths["independent_schema_receipt_path"].write_text(json.dumps(schema))
    rows=[json.loads(line) for line in paths["facet_evidence_path"].read_text().splitlines()]
    for index,row in enumerate(rows):
        raw=parsed["faces"][index]
        points=[construction["vertices"][vertex] for vertex in source["faces"][index]["vertices"]]
        row.update(construction_source_vertices_mm=points,reopened_construction_brep_vertices_mm=points,
                   construction_maximum_plane_distance_mm=raw["maximum_plane_distance_mm"],
                   maximum_plane_distance_mm=math.ldexp(raw["maximum_plane_distance_mm"],-8),
                   exact_inverse_normalization_verified=True)
    paths["facet_evidence_path"].write_text("".join(json.dumps(row)+"\n" for row in rows))
    return paths


def test_power8_static_proof_binds_both_frames_without_native_admission(conditioned_evidence):
    result=converter.validate_faceted_derivative(**conditioned_evidence,construction_scale_power=8)
    assert result["construction_scale_power"]==8 and result["source_to_construction_scale"]==256
    assert result["construction_to_source_scale"]==0.00390625 and result["required_native_model_extent"]==10000
    assert result["source_components"][0]["bounds_mm"]==[[0.,0.,0.],[1.,1.,1.]]
    assert result["source_components"][0]["volume_mm3"]==pytest.approx(1/6)
    assert not result["physical_condition_admitted"] and not result["native_hfss_admitted"]
    with pytest.raises(ValueError):converter.validate_faceted_derivative(**conditioned_evidence)


@pytest.mark.parametrize("change",["scale","inverse","native_extent","component_bounds","component_volume","original_vertices",
                                  "construction_vertices","inverse_proof","schema_scale"])
def test_conditioned_receipt_or_facet_drift_refuses_source_admission(conditioned_evidence,change):
    paths=conditioned_evidence
    report=json.loads(paths["conversion_receipt_path"].read_text())
    if change=="scale":report["source_to_construction_scale"]=255
    elif change=="inverse":report["construction_to_source_scale"]=1/255
    elif change=="native_extent":report["required_native_model_extent"]=100
    elif change=="component_bounds":report["constructed_brep_components"][0]["construction_bounds_mm"][1][0]+=1
    elif change=="component_volume":report["constructed_brep_components"][0]["construction_brep_volume_mm3"]+=1
    paths["conversion_receipt_path"].write_text(json.dumps(report))
    if change in ("original_vertices","construction_vertices","inverse_proof"):
        rows=[json.loads(line) for line in paths["facet_evidence_path"].read_text().splitlines()]
        if change=="original_vertices":rows[0]["source_vertices_mm"][0][0]+=.125
        elif change=="construction_vertices":rows[0]["reopened_construction_brep_vertices_mm"][0][0]+=.125
        else:rows[0]["exact_inverse_normalization_verified"]=False
        paths["facet_evidence_path"].write_text("".join(json.dumps(row)+"\n" for row in rows))
    if change=="schema_scale":
        schema=json.loads(paths["independent_schema_receipt_path"].read_text());schema["construction_scale_power"]=0
        paths["independent_schema_receipt_path"].write_text(json.dumps(schema))
    with pytest.raises(ValueError):converter.validate_faceted_derivative(**paths,construction_scale_power=8)


def test_staged_derivative_validation_is_stdlib_only_and_never_native_admission(static_evidence,monkeypatch,tmp_path):
    monkeypatch.setattr(converter,"_ocp",lambda:pytest.fail("pure-stdlib validation imported CAD"))
    result=converter.validate_faceted_derivative(**static_evidence)
    assert result["static_derivative_validated"] and result["support_diagnostic_only"]
    assert not result["physical_condition_admitted"] and not result["native_hfss_admitted"]
    assert result["expected_native_topology_counts"]=={"solid_count":1,"face_count":4,"edge_count":6,"vertex_count":4}
    assert result["full_oriented_facet_evidence_rows"]==4
    source=Path(static_evidence["source_path"])
    staged=tmp_path/"staged-original.stl";staged.write_bytes(source.read_bytes())
    result=converter.validate_faceted_derivative(**{**static_evidence,"source_path":staged,"source_authority_path":source})
    assert result["source_authority_path"]==str(source)


@pytest.mark.parametrize("change,reason",[
    ("authority","original STL authority"),
    ("qualified","unqualified"),
    ("healing","no-repair"),
    ("threshold","threshold"),
    ("volume","per-component"),
    ("count","topology inventory"),
    ("schema","schema/all-facet evidence"),
    ("cad_tuple","OCP evidence tuple"),
    ("truncated","truncated"),
    ("facet_changed","full-facet evidence row"),
    ("duplicate_json","duplicate JSON field"),
])
def test_stdlib_support_admission_rejects_unbound_or_incomplete_proof(static_evidence,change,reason):
    report_path=static_evidence["conversion_receipt_path"]
    report=json.loads(report_path.read_text())
    if change=="authority":report["source_path"]="D:/another.stl"
    if change=="qualified":report["qualified"]=True
    if change=="healing":report["sewing_healing_merge_decimation_applied"]=True
    if change=="threshold":report["numerical_verification_thresholds"]["vertex_coordinate_error_mm"]=0.01
    if change=="volume":report["reconstructed_brep_components"][0]["brep_volume_mm3"]=1.
    if change=="count":report["shared_topology_counts"]["face_count"]=3
    if change=="cad_tuple":report["cad_environment"]["cadquery_ocp"]="future"
    report_path.write_text(json.dumps(report))
    if change=="schema":
        path=static_evidence["independent_schema_receipt_path"];schema=json.loads(path.read_text())
        schema["shape_fix_invoked"]=True;path.write_text(json.dumps(schema))
    if change in {"truncated","facet_changed","duplicate_json"}:
        path=static_evidence["facet_evidence_path"];lines=path.read_text().splitlines()
        if change=="truncated":lines.pop()
        if change=="facet_changed":
            row=json.loads(lines[1]);row["source_vertices_mm"][0][0]=0.123;lines[1]=json.dumps(row)
        if change=="duplicate_json":lines[0]=lines[0][:-1]+',"source_triangle_index":0}'
        path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError,match=reason):converter.validate_faceted_derivative(**static_evidence)


def ocp_available():
    try:
        return importlib.util.find_spec("OCP") is not None and importlib.metadata.version("cadquery-ocp")=="7.9.3.1.1"
    except (ImportError,importlib.metadata.PackageNotFoundError):
        return False


@pytest.mark.skipif(not ocp_available(),reason="existing OCP CAD environment is optional; no package installation")
@pytest.mark.parametrize("offsets",[[0],[0,3]])
@pytest.mark.parametrize("power",[0,8])
def test_no_fix_ocp_solids_and_full_facet_evidence(tmp_path,offsets,power):
    vertices=[(x+offset,y,z) for offset in offsets for x,y,z in VERTICES]
    faces=[tuple(index+4*component for index in face) for component in range(len(offsets)) for face in FACES]
    original=write_stl(tmp_path/"original.stl",vertices=vertices,faces=faces);before=original.read_bytes()
    report=converter.convert(original,tmp_path/"derivative",timeout_seconds=30,construction_scale_power=power)
    assert report["accepted"] and report["source_unchanged"]
    assert report["source_triangle_count"]==4*len(offsets)
    assert not report["native_hfss_admitted"] and not report["external_general_step_reader_verified"]
    assert not report["sewing_healing_merge_decimation_applied"] and report["analyze_calls"]==0
    assert report["independent_step_schema_read"]["occt_schema_read_succeeded"]
    assert report["independent_step_schema_read"]["syntax_and_semantic_failures"]==0
    assert report["independent_step_schema_read"]["full_oriented_facet_identity_schema_verified"]
    assert report["independent_step_schema_read"]["verified_facet_count"]==4*len(offsets)
    assert not report["independent_step_schema_read"]["shape_transfer_invoked"]
    proof=[json.loads(row) for row in Path(report["facet_identity_path"]).read_text().splitlines()]
    assert len(proof)==4*len(offsets)
    assert all(row["oriented_triangle_identity_verified"] and row["maximum_vertex_error_mm"]==0 for row in proof)
    assert original.read_bytes()==before
    schema=tmp_path/"independent-schema.json";schema.write_text(json.dumps(report["independent_step_schema_read"]))
    admitted=converter.validate_faceted_derivative(original,report["step_path"],
        conversion_receipt_path=tmp_path/"derivative/conversion-receipt.json",facet_evidence_path=report["facet_identity_path"],
        independent_schema_receipt_path=schema,construction_scale_power=power)
    assert admitted.get("construction_scale_power",0)==power
    if power:
        assert all(row["exact_inverse_normalization_verified"] for row in proof)
        assert report["source_to_construction_scale"]==256
        assert report["constructed_brep_components"][0]["bounds_mm"]==[[0.,0.,0.],[1.,1.,1.]]
    for key in ("constructed_brep_components","reconstructed_brep_components"):
        assert len(report[key])==len(offsets)
        assert all(row["brep_check_valid"] and row["counts"]=={"faces":4,"edges":6,"vertices":4} for row in report[key])


@pytest.mark.skipif(not ocp_available(),reason="existing optional OCP CAD environment")
@pytest.mark.parametrize("change",["coordinate","orientation"])
def test_independent_occt_schema_entities_detect_facet_mutation_without_shape_transfer(tmp_path,source,change):
    path=tmp_path/"mutated.step";converter.write_step(source,path)
    text=path.read_text()
    if change=="coordinate":text=text.replace("CARTESIAN_POINT('',(0.0,0.0,0.0))","CARTESIAN_POINT('',(0.125,0.0,0.0))",1)
    else:text=re.sub(r"(ORIENTED_EDGE\('',\*,\*,#[0-9]+,)\.T\.",r"\1.F.",text,count=1)
    path.write_text(text)
    with pytest.raises(ValueError,match="independent STEP reader changed"):converter.check_step_schema(path,source)


def test_failure_receipt_does_not_claim_success_or_repair(tmp_path):
    path=write_stl(tmp_path/"open.stl",faces=FACES[:-1])
    with pytest.raises(ValueError,match="open edges"):converter.convert(path,tmp_path/"failed")
    report=json.loads((tmp_path/"failed"/"conversion-receipt.json").read_text())
    assert not report["accepted"]
    assert report["analyze_calls"]==0 and not report["native_hfss_admitted"]
    assert not report["sewing_healing_merge_decimation_applied"]
