"""Source-bound native polygon contracts exercised without starting a Desktop."""
import copy
from decimal import Decimal
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction.planar_native import create_sheet, verify_native_sheet
from simulation.adapters.hfss_construction.planar_native import PlanarGeometryMismatch
from simulation.test_hfss_construction_planar_step import extract, source


def plan(hole=False, **kwargs):
    loops = [[(0, 0, 2), (4, 0, 2), (4, 3, 2), (0, 3, 2)]]
    if hole:
        loops.insert(0, [(1, 1, 2), (1, 2, 2), (2, 2, 2), (2, 1, 2)])
    return extract(source(loops, plane_z=2), **kwargs)


class Editor:
    def __init__(self, expected, *, name="sheet", populated=True, unit=None):
        self.expected = expected
        self.unit = unit or expected["model_unit"]
        self.groups = {"Sheets": [name] if populated else [], "Solids": [], "Lines": [], "Unclassified": []}
        self.vertices = {}
        self.edges = {}
        self.lengths = {}
        self.faces = [51]
        self.area = expected["area_model_decimal"]
        self.bbox = expected["bounds_model_decimal"][:]
        self.center = ["2", "1.5", expected["bounds_model_decimal"][2]]
        n = 100
        e = 1000
        for ring in expected["loops"]:
            points = ring["points_model_decimal"]
            ids = list(range(n, n + len(points)))
            self.vertices.update(zip(ids, copy.deepcopy(points)))
            for a, b in zip(ids, ids[1:] + ids[:1]):
                self.edges[e] = [a, b]
                self.lengths[e] = str(sum((Decimal(x) - Decimal(y)) ** 2 for x, y in zip(self.vertices[a], self.vertices[b])).sqrt())
                e += 1
            n += len(points)

    def GetObjectsInGroup(self, name): return self.groups[name][:]
    def GetModelUnits(self): return self.unit
    def GetObjectIDByName(self, name): return 17 if name in self.groups["Sheets"] else 0
    def GetFaceIDs(self, name): return self.faces[:]
    def GetFaceCenter(self, face): return self.center[:]
    def GetEdgeIDsFromFace(self, face): return list(self.edges)
    def GetVertexIDsFromEdge(self, edge): return self.edges[edge][:]
    def GetVertexPosition(self, vertex): return self.vertices[vertex][:]
    def GetEdgeLength(self, edge): return self.lengths[edge]
    def GetFaceArea(self, face): return self.area
    def GetObjectBoundingBox(self, name): return self.bbox[:]


class Modeler:
    def __init__(self, editor):
        self.oeditor = editor
        self.calls = []
        self.corrupt_create = None
        self.consume_hole = True

    def create_polyline(self, **kwargs):
        self.calls.append(kwargs)
        self.oeditor.groups["Sheets"].append(kwargs["name"])
        if self.corrupt_create:
            self.corrupt_create(self.oeditor)
        return SimpleNamespace(name=kwargs["name"])

    def subtract(self, blank, tool, *, keep_originals):
        self.calls.append({"subtract": [blank, tool], "keep_originals": keep_originals})
        if self.consume_hole:
            self.oeditor.groups["Sheets"].remove(tool)
        return True


@pytest.mark.parametrize("hole", [False, True])
def test_fresh_native_editor_geometry_area_and_hole_verification(hole):
    expected = plan(hole)
    result = verify_native_sheet(Editor(expected), expected, name="sheet")
    assert result["verified"] is True and result["boundary_samples_verified"] is True
    assert result["spatial_geometry_verified"] is False
    assert not result["native_curve_type_verified"] and not result["continuous_edge_shape_verified"]
    assert result["hole_count"] == int(hole)
    assert Decimal(result["native_area"]) == (11 if hole else 12)
    assert len(result["native_edges"]) == (8 if hole else 4)
    assert result["native_face_orientation_verified"] is False
    assert result["orientation_observation_gap"] is True
    assert not result["solve_performed"] and not result["material_verified"]


@pytest.mark.parametrize("hole", [False, True])
def test_create_exact_coordinate_strings_holes_and_original_inventory(hole):
    expected = plan(hole)
    before = copy.deepcopy(expected)
    editor = Editor(expected, populated=False)
    editor.groups["Solids"].append("existing_solid")
    modeler = Modeler(editor)
    result = create_sheet(SimpleNamespace(modeler=modeler), expected, name="sheet")
    assert expected == before
    assert result["verified"] and result["boundary_samples_verified"]
    assert result["spatial_geometry_verified"] is False
    assert result["assignment"] == "sheet"
    assert result["orientation_observation_gap"] and not result["native_face_orientation_verified"]
    assert editor.groups["Solids"] == ["existing_solid"] and editor.groups["Sheets"] == ["sheet"]
    assert modeler.calls[0]["points"] == [["0mm", "0mm", "2mm"], ["4mm", "0mm", "2mm"], ["4mm", "3mm", "2mm"], ["0mm", "3mm", "2mm"]]
    assert modeler.calls[0]["material"] == "vacuum"
    assert modeler.calls[0]["segment_type"] == ["Line", "Line", "Line"]
    assert modeler.calls[0]["cover_surface"] and modeler.calls[0]["close_surface"]
    assert result["material_assignment_deferred_to_source_adapter"]
    if hole:
        assert modeler.calls[-1] == {"subtract": ["sheet", "sheet_hole_0"], "keep_originals": False}
        assert result["creation_calls"][1]["requested_normal"] == [0, 0, 1]


def test_meter_native_alias_uses_same_numeric_coordinates():
    expected = plan(model_unit="m")
    editor = Editor(expected, populated=False, unit="meter")
    modeler = Modeler(editor)
    create_sheet(SimpleNamespace(modeler=modeler), expected, name="sheet")
    assert modeler.calls[0]["points"][1] == ["0.004meter", "0.000meter", "0.002meter"]


@pytest.mark.parametrize("mutation", [
    lambda e: e.groups["Sheets"].clear(),
    lambda e: (e.groups["Sheets"].clear(), e.groups["Solids"].append("sheet")),
    lambda e: e.groups["Sheets"].__setitem__(0, "other"),
    lambda e: e.faces.append(52),
    lambda e: setattr(e, "area", "12.01"),
    lambda e: e.lengths.__setitem__(1000, "4.001"),
    lambda e: e.vertices[100].__setitem__(0, "0.001"),
    lambda e: e.edges.__setitem__(1000, [100, 102]),
    lambda e: e.center.__setitem__(2, "2.01"),
    lambda e: e.bbox.__setitem__(3, "4.01"),
    lambda e: setattr(e, "unit", "cm"),
    lambda e: setattr(e, "area", "nan"),
    lambda e: setattr(e, "area", "not-a-number"),
])
def test_wrong_native_geometry_or_identity_refused(mutation):
    expected = plan()
    editor = Editor(expected)
    mutation(editor)
    with pytest.raises(ValueError):
        verify_native_sheet(editor, expected, name="sheet")


def test_filled_hole_cannot_pass_with_same_outer_bounds():
    expected = plan(True)
    filled = Editor(plan())
    assert filled.bbox == expected["bounds_model_decimal"]
    with pytest.raises(ValueError, match="edge count"):
        verify_native_sheet(filled, expected, name="sheet")


def test_edge_count_failure_retains_actual_topology_without_weakening_rejection():
    expected = plan(True)
    with pytest.raises(PlanarGeometryMismatch) as caught:
        verify_native_sheet(Editor(plan()), expected, name="sheet")
    diagnostic = caught.value.native_geometry_diagnostic
    assert (diagnostic["expected_edge_count"], diagnostic["actual_edge_count"]) == (8, 4)
    assert (diagnostic["expected_vertex_count"], diagnostic["observed_vertex_count"]) == (8, 4)
    assert diagnostic["edge_ids"] == [1000, 1001, 1002, 1003]
    assert diagnostic["edges"][0]["vertex_ids_raw"] == [100, 101]
    assert diagnostic["vertices"][0]["position_raw"] == ["0", "0", "2"]
    assert Decimal(diagnostic["native_face_area_raw"]) == 12
    assert diagnostic["source_hole_count"] == 1 and len(diagnostic["source_edges"]) == 8
    assert diagnostic["capture_errors"] == []
    assert not diagnostic["verified"] and not diagnostic["geometry_contract_relaxed"]
    assert not diagnostic["capture_truncated"]


def test_failed_diagnostic_native_read_does_not_mask_original_mismatch():
    expected = plan(True)
    editor = Editor(plan())
    def broken(_): raise RuntimeError("native position read unavailable")
    editor.GetVertexPosition = broken
    with pytest.raises(PlanarGeometryMismatch, match="expected 8, observed 4") as caught:
        verify_native_sheet(editor, expected, name="sheet")
    diagnostic = caught.value.native_geometry_diagnostic
    assert len(diagnostic["capture_errors"]) == 4
    assert all(row["position_raw"] is None for row in diagnostic["vertices"])
    assert diagnostic["verified"] is False


@pytest.mark.parametrize("bounds", [
    ["0", "0", "2", "4.01", "3", "2"],
    ["0", "0", "2", "4", "3"],
    ["0", "0", "2", "4", "3", "2", "9"],
])
def test_rejected_bounds_preserve_native_values_and_topology_without_extra_queries(bounds):
    expected = plan()
    source_before = copy.deepcopy(expected)
    editor = Editor(expected)
    editor.bbox = bounds
    calls = []
    original_bbox = editor.GetObjectBoundingBox
    original_vertex = editor.GetVertexPosition
    def bbox(name):
        calls.append(("bounds", name))
        return original_bbox(name)
    def vertex(vertex_id):
        calls.append(("vertex", vertex_id))
        return original_vertex(vertex_id)
    editor.GetObjectBoundingBox = bbox
    editor.GetVertexPosition = vertex
    with pytest.raises(PlanarGeometryMismatch, match="Native bounds differ from source") as caught:
        verify_native_sheet(editor, expected, name="sheet")
    diagnostic = caught.value.native_geometry_diagnostic
    assert diagnostic["reason"] == "bounds_mismatch"
    assert diagnostic["native_bounds_raw"] == bounds
    assert diagnostic["source_bounds"] == expected["bounds_model_decimal"]
    assert Decimal(diagnostic["source_position_budget"]) == Decimal(expected["source_uncertainty_model_decimal"])
    assert diagnostic["asset_sha256"] == expected["asset_sha256"]
    assert diagnostic["assignment"] == "sheet" and diagnostic["object_id"] == 17
    assert diagnostic["face_ids"] == [51] and diagnostic["native_model_unit"] == "mm"
    assert {row["vertex_id"] for row in diagnostic["native_vertices_normalized"]} == set(editor.vertices)
    assert {row["source_vertex_index"] for row in diagnostic["native_vertices_normalized"]} == {0, 1, 2, 3}
    assert len(diagnostic["native_edges_normalized"]) == 4
    assert len(calls) == 5 and calls.count(("bounds", "sheet")) == 1
    assert diagnostic["additional_native_queries"] == 0
    assert not diagnostic["verified"] and not diagnostic["capture_truncated"]
    assert not diagnostic["geometry_contract_relaxed"] and not diagnostic["allow_source_uncertainty_contractions"]
    assert not diagnostic["source_geometry_modified"] and not diagnostic["solve_performed"]
    assert expected == source_before


def test_bounds_uncertainty_threshold_is_unchanged():
    expected = plan()
    tolerance = Decimal(expected["source_uncertainty_model_decimal"])
    for multiple in (Decimal("1"), Decimal("1.0001")):
        editor = Editor(expected)
        editor.bbox[3] = str(Decimal(editor.bbox[3]) + tolerance * multiple)
        if multiple == 1:
            assert verify_native_sheet(editor, expected, name="sheet")["verified"]
        else:
            with pytest.raises(PlanarGeometryMismatch, match="Native bounds differ"):
                verify_native_sheet(editor, expected, name="sheet")


def test_bounds_diagnostic_truncation_is_explicit_and_still_fails(monkeypatch):
    from simulation.adapters.hfss_construction import planar_native
    monkeypatch.setattr(planar_native, "_MAX_DIAGNOSTIC_EDGES", 1)
    expected = plan()
    editor = Editor(expected)
    editor.bbox[3] = "5"
    with pytest.raises(PlanarGeometryMismatch) as caught:
        verify_native_sheet(editor, expected, name="sheet")
    diagnostic = caught.value.native_geometry_diagnostic
    assert diagnostic["capture_truncated"] is True and not diagnostic["verified"]
    assert len(diagnostic["native_edges_normalized"]) == 1
    assert len(diagnostic["native_vertices_normalized"]) == 2
    assert diagnostic["actual_edge_count"] == diagnostic["observed_vertex_count"] == 4


def test_actual_workflow_preserves_rejected_bounds_and_failing_phase(tmp_path):
    from simulation.adapters.hfss_construction.workflow import BuildFailure, build_one
    expected = plan()
    editor = Editor(expected)
    editor.bbox[3] = "5"
    def progress(_):
        verify_native_sheet(editor, expected, name="sheet")
    with pytest.raises(BuildFailure) as caught:
        build_one(object(), {}, tmp_path, tmp_path / "model.aedt", progress=progress,
                  backend=SimpleNamespace(json_safe=lambda value: copy.deepcopy(value)))
    report = caught.value.report
    assert report["accepted"] is False and report["error"]["phase"] == "validate_inputs"
    assert report["native_geometry_diagnostic"]["native_bounds_raw"][3] == "5"
    assert report["native_geometry_diagnostic"]["verified"] is False


def test_actual_workflow_wrapper_preserves_rejected_geometry_diagnostic(tmp_path):
    from simulation.adapters.hfss_construction.workflow import BuildFailure, build_one
    def progress(_):
        verify_native_sheet(Editor(plan()), plan(True), name="sheet")
    with pytest.raises(BuildFailure) as caught:
        build_one(object(), {}, tmp_path, tmp_path / "model.aedt", progress=progress,
                  backend=SimpleNamespace(json_safe=lambda value: copy.deepcopy(value)))
    report = caught.value.report
    assert report["accepted"] is False
    assert report["native_geometry_diagnostic"]["actual_edge_count"] == 4
    assert report["native_geometry_diagnostic"]["expected_edge_count"] == 8
    assert report["native_geometry_diagnostic"]["verified"] is False


def test_unexpected_body_or_unconsumed_hole_refused():
    for change in ("extra", "unconsumed"):
        expected = plan(True)
        editor = Editor(expected, populated=False)
        modeler = Modeler(editor)
        if change == "extra":
            modeler.corrupt_create = lambda e: e.groups["Solids"].append("unexpected")
        else:
            modeler.consume_hole = False
        with pytest.raises(ValueError):
            create_sheet(SimpleNamespace(modeler=modeler), expected, name="sheet")


@pytest.mark.parametrize("mutation", [
    lambda p: p.__setitem__("area_model_decimal", "13"),
    lambda p: p.__setitem__("hole_count", 1),
    lambda p: p.__setitem__("asset_sha256", "wrong"),
    lambda p: p.__setitem__("face_normal", [0, 0, -1]),
    lambda p: p.__setitem__("source_uncertainty_model_decimal", "1"),
])
def test_changed_plan_is_rejected_before_native_mutation(mutation):
    expected = plan()
    editor = Editor(expected, populated=False)
    modeler = Modeler(editor)
    mutation(expected)
    with pytest.raises(ValueError):
        create_sheet(SimpleNamespace(modeler=modeler), expected, name="sheet")
    assert not modeler.calls


def test_external_transform_and_overwrite_are_refused():
    expected = plan()
    with pytest.raises(ValueError, match="transforms"):
        verify_native_sheet(Editor(expected), expected, name="sheet", transform_operations=[{"move": [0, 0, 1]}])
    modeler = Modeler(Editor(expected))
    with pytest.raises(ValueError, match="overwrite"):
        create_sheet(SimpleNamespace(modeler=modeler), expected, name="sheet")
    assert not modeler.calls


def test_installed_pyaedt_serializes_all_vertices_and_closing_line_without_native():
    """Exercise the real installed constructor through its native-call boundary."""
    polylines = pytest.importorskip("ansys.aedt.core.modeler.cad.polylines")
    expected = plan()
    modeler = Modeler(Editor(expected, populated=False))
    create_sheet(SimpleNamespace(modeler=modeler), expected, name="sheet")
    call = modeler.calls[0]
    captured = []

    class CapturedNativeCall(Exception):
        pass

    class CaptureEditor:
        def CreatePolyline(self, args, attributes):
            captured.append((args, attributes))
            raise CapturedNativeCall

    primitives = SimpleNamespace(
        _crosssection_arguments=lambda **kw: ["NAME:PolylineXSection"],
        _default_object_attributes=lambda **kw: ["NAME:Attributes", "Name:=", kw["name"]],
        _app=SimpleNamespace(value_with_units=lambda value, units: value),
        Position=type("Position", (), {}), model_units="mm", design_type="HFSS",
        oeditor=CaptureEditor(),
    )
    with pytest.raises(CapturedNativeCall):
        polylines.Polyline(primitives, position_list=copy.deepcopy(call["points"]),
            segment_type=call["segment_type"], cover_surface=True, close_surface=True,
            name="sheet", matname="vacuum")
    args = captured[0][0]
    point_block = next(v for v in args if isinstance(v, list) and v[0] == "NAME:PolylinePoints")
    segment_block = next(v for v in args if isinstance(v, list) and v[0] == "NAME:PolylineSegments")
    assert len(point_block) == 6  # four distinct points plus closing point
    actual_points = [[p[p.index(axis + ":=") + 1] for axis in ("X", "Y", "Z")] for p in point_block[1:]]
    assert actual_points == call["points"] + [call["points"][0]]
    assert len(segment_block) == 5
    for index, segment in enumerate(segment_block[1:]):
        assert segment[segment.index("SegmentType:=") + 1] == "Line"
        assert segment[segment.index("StartIndex:=") + 1] == index
        assert segment[segment.index("NoOfPoints:=") + 1] == 2
