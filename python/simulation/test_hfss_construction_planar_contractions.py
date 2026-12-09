"""Opt-in source-bound polygon contraction proofs; no Desktop calls."""
import copy
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction.planar_native import create_sheet, verify_native_sheet, PlanarGeometryMismatch
from simulation.test_hfss_construction_planar_native import Editor, Modeler
from simulation.test_hfss_construction_planar_step import extract, source


def pair(*, delta="0.00000005", hole=False, multiple=False, backtrack=False):
    middle=[(2,delta,2)]
    end=(4,0,2)
    if multiple:middle=[(1,delta,2),(2,"-0.00000002",2),(3,delta,2)]
    if backtrack:
        middle=[(3,"0.00000002",2),(1,"0.00000004",2)]
        end=(4,"0.00000006",2)
    original=[[(0,0,2),*middle,end,(4,3,2),(0,3,2)]]
    reduced=[[(0,0,2),end,(4,3,2),(0,3,2)]]
    if hole:
        h=[(1,1,2),(1,2,2),(2,2,2),(2,1,2)]
        original.insert(0,h);reduced.insert(0,h)
    return extract(source(original,plane_z=2)),Editor(extract(source(reduced,plane_z=2)))


@pytest.mark.parametrize("hole,multiple",[(False,False),(True,False),(False,True)])
def test_original_uncertainty_bounds_complete_monotone_chain(hole,multiple):
    plan,editor=pair(hole=hole,multiple=multiple);original=copy.deepcopy(plan)
    with pytest.raises(PlanarGeometryMismatch):verify_native_sheet(editor,plan,name="sheet")
    result=verify_native_sheet(editor,plan,name="sheet",allow_source_uncertainty_contractions=True)
    proof=result["source_uncertainty_contractions"]
    assert result["verified"] and result["native_kernel_contraction_observed"]
    assert not result["source_original_geometry_preserved"] and not result["source_vertex_roster_preserved"]
    assert not result["continuous_edge_shape_verified"] and not result["spatial_geometry_verified"]
    assert not result["native_curve_type_verified"] and not result["native_face_orientation_verified"]
    assert proof["all_source_edges_accounted_for_once"] and proof["monotone_chain_cover_verified"]
    assert proof["contraction_count"]==1 and proof["native_loop_count"]==1+hole
    assert len(proof["removed_source_indices"])==(3 if multiple else 1)
    assert Decimal(proof["maximum_source_polyline_to_endpoint_polygon_hausdorff_bound"])<=Decimal("1e-7")
    assert proof["original_step_uncertainty"]=="1E-7" and not proof["positional_tolerance_increased"]
    assert plan==original


def test_opt_in_creation_still_requests_every_original_point_and_line():
    plan,editor=pair(hole=True);editor.groups["Sheets"].clear();modeler=Modeler(editor)
    result=create_sheet(SimpleNamespace(modeler=modeler),plan,name="sheet",allow_source_uncertainty_contractions=True)
    assert len(modeler.calls[0]["points"])==5 and modeler.calls[0]["segment_type"]==["Line"]*4
    assert modeler.calls[-1]=={"subtract":["sheet","sheet_hole_0"],"keep_originals":False}
    assert result["native_kernel_contraction_observed"] and not result["source_input_modified"]
    assert not result["source_geometry_approximated"]


def test_bulge_beyond_original_uncertainty_is_rejected():
    plan,editor=pair(delta="0.0000002")
    with pytest.raises(ValueError,match="deviates beyond"):
        verify_native_sheet(editor,plan,name="sheet",allow_source_uncertainty_contractions=True)


def test_backtracking_rejected_even_if_all_vertices_near_chord():
    plan,editor=pair(backtrack=True)
    with pytest.raises(ValueError,match="backtracks"):
        verify_native_sheet(editor,plan,name="sheet",allow_source_uncertainty_contractions=True)


@pytest.mark.parametrize("mutation,message",[
    (lambda e:e.edges.__setitem__(1000,[100,104]),"crosses loops"),
    (lambda e:e.edges.__setitem__(1001,e.edges[1000][:]),"duplicates an edge"),
    (lambda e:setattr(e,"edges",{k:v for k,v in e.edges.items() if min(v)>=104}),"edge count"),
    (lambda e:e.vertices[100].__setitem__(0,"1.001"),"unique source vertex"),
    (lambda e:setattr(e,"area","11.001"),"face area"),
    (lambda e:e.lengths.__setitem__(1004,"4.001"),"length differs"),
])
def test_invalid_topology_missing_hole_wrong_identity_or_measurement_rejected(mutation,message):
    plan,editor=pair(hole=True);mutation(editor)
    with pytest.raises(ValueError,match=message):
        verify_native_sheet(editor,plan,name="sheet",allow_source_uncertainty_contractions=True)


def test_surviving_vertex_euclidean_displacement_must_fit_original_scalar_budget():
    plan,editor=pair();editor.vertices[100]=["0.00000009","0.00000009","2"]
    with pytest.raises(ValueError,match="deviates beyond"):
        verify_native_sheet(editor,plan,name="sheet",allow_source_uncertainty_contractions=True)


@pytest.mark.parametrize("bad",[1,"true",None,{}])
def test_contraction_option_is_not_truthiness_based(bad):
    plan,editor=pair()
    with pytest.raises(ValueError,match="explicit boolean"):
        verify_native_sheet(editor,plan,name="sheet",allow_source_uncertainty_contractions=bad)
    editor.groups["Sheets"].clear();modeler=Modeler(editor)
    with pytest.raises(ValueError,match="explicit boolean"):
        create_sheet(SimpleNamespace(modeler=modeler),plan,name="sheet",allow_source_uncertainty_contractions=bad)
    assert not modeler.calls


def test_exact_geometry_passes_opt_in_without_claiming_contraction():
    plan,_=pair();result=verify_native_sheet(Editor(plan),plan,name="sheet",allow_source_uncertainty_contractions=True)
    assert result["source_vertex_roster_preserved"] and result["source_original_geometry_preserved"]
    assert not result["native_kernel_contraction_observed"]
    assert result["source_uncertainty_contractions"]["contraction_count"]==0


def test_hash_bound_cad4_failed_readbacks_prove_16_polygon_contractions_only():
    path=Path("C:/MetaClaw/tmp/cb0906cad4/outputs/003/job-report.json")
    if not path.exists():pytest.skip("Optional retained CAD4 native diagnostic absent")
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="e03a22abb5c206cd27bf4a3e27d383e346ee09e555afd0279865005faff9340d"
    item=json.loads(raw);d=item["build"]["native_geometry_diagnostic"]
    plan=item["build"]["planar_step_selection"][d["assignment"]]["plan"]
    assert not d["capture_errors"] and not d["capture_truncated"]
    editor=Editor(plan,name=d["assignment"])
    editor.edges={e["edge_id"]:e["vertex_ids_raw"] for e in d["edges"]}
    editor.lengths={e["edge_id"]:e["length_raw"] for e in d["edges"]}
    editor.vertices={int(v["vertex_id_raw"]):v["position_raw"] for v in d["vertices"]}
    editor.area=d["native_face_area_raw"];editor.bbox=d["native_bounds_raw"]
    # The diagnostic lacks a face-center readback. This stub is deliberately only
    # a mathematical replay test, never native completion or plane evidence.
    result=verify_native_sheet(editor,plan,name=d["assignment"],allow_source_uncertainty_contractions=True)
    proof=result["source_uncertainty_contractions"]
    assert proof["contraction_count"]==16 and len(proof["removed_source_indices"])==16
    assert proof["native_vertex_count"]==768 and proof["source_vertex_count"]==784
    assert sorted(map(len,result["boundary_cycles_source_indices"]))==[144,624]
    assert Decimal(proof["maximum_source_polyline_to_endpoint_polygon_hausdorff_bound"])<Decimal("1.053e-8")
    assert not result["continuous_edge_shape_verified"] and not result["save_reopen_performed_by_this_function"]
