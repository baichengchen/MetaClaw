"""Complete native API file-comparison tests; no AEDT, OCP or solver launch."""
from copy import deepcopy
import json
import math
from pathlib import Path
import struct

import pytest

from simulation.adapters.hfss_construction import model_preparation_native_api as api
from simulation.adapters.hfss_construction.model_preparation_faceted_step import read_source


def source_file(path, *, count=1, skinny=False, shift=0, tiny_edge=False):
    path = Path(path)
    points = [(0., 0., 0.), (5e-7 if tiny_edge else 1., 0., 0.), (0., .001 if skinny else 1., 0.), (0., 0., .001 if skinny else 1.)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    raw = bytearray(b"Native API fixture".ljust(80, b" ")) + struct.pack("<I", 4 * count)
    for component in range(count):
        for face in faces:
            xyz = [(points[index][0] + 3 * component + shift, *points[index][1:]) for index in face]
            raw.extend(struct.pack("<12fH", 0, 0, 0, *(value for point in xyz for value in point), 0))
    path.write_bytes(raw)
    return read_source(path)


def point(value):
    return {"native_return": [repr(float(item)) for item in value], "xyz_mm": list(value)}


def capture_rows(source, path, *, matrix=api.IDENTITY, phase="before-save", design="Model", frame="original_source_identity",
                 one_body=False, change_point=None):
    positions = [api._transform(value, matrix) for value in source["vertices"]]
    if change_point:
        change_point(positions)
    header = {"record": "header", "path": str(path), "phase": phase, "frame": frame, "length_unit": "mm",
              "coordinate_system": "Global", "complete": False, "sampled": False, "vertex_count": 0, "edge_count": 0,
              "face_count": 0, "body_count": 1 if one_body else len(source["components"]), "vertex_bounds_mm": None,
              "native_volume_sum_mm3": 0., "closed_two_face_shell": True, "oriented_facet_equivalence_verified": False,
              "native_pid": 25444, "native_port": 12111, "design_name": design}
    rows = [header]
    # Deliberately nonmonotonic IDs, reversed rosters and parameter directions.
    vids = {index: 100 + 3 * (len(positions) - index) for index in range(len(positions))}
    eids = {pair: 1000 + 5 * index for index, pair in enumerate(source["edges"])}
    groups = [source["faces"]] if one_body else [[source["faces"][index] for index in comp["faces"]] for comp in source["components"]]
    for component, faces in enumerate(groups):
        name = "native" + str(component)
        indices = sorted({value for face in faces for value in face["vertices"]})
        pairs = sorted({tuple(sorted((a, b))) for face in faces for a, b in zip(face["vertices"], face["vertices"][1:] + face["vertices"][:1])})
        volume = sum(source["components"][index]["volume_mm3"] for index in {face["component"] for face in faces})
        rows.append({"record": "body", "name": name, "native_object_id": component + 6, "vertex_count": len(indices),
                     "edge_count": len(pairs), "face_count": len(faces), "native_volume_return": repr(volume)})
        for index in reversed(indices):
            rows.append({"record": "vertex", "object_name": name, "id": vids[index], **point(positions[index])})
        for pair in pairs:
            a, b = pair
            samples = [positions[b], tuple((positions[a][i] + positions[b][i]) / 2 for i in range(3)), positions[a]]
            rows.append({"record": "edge", "object_name": name, "id": eids[pair], "vertex_ids": [vids[a], vids[b]],
                         "direct_parameter_coordinates": {key: point(value) for key, value in zip(("0.0", "0.5", "1.0"), samples)},
                         "curve_geometry_equivalence_verified": False})
        for face in faces:
            ids = face["vertices"]
            roster = [vids[ids[2]], vids[ids[1]], vids[ids[0]]]
            edge_roster = [eids[tuple(sorted((a, b)))] for a, b in zip(ids, ids[1:] + ids[:1])][::-1]
            rows.append({"record": "face", "object_name": name, "id": 2000 + face["index"], "vertex_ids": roster,
                         "edge_ids": edge_roster, "native_roster_order_is_oriented_loop": False})
    completion = {key: value for key, value in header.items() if key not in ("native_pid", "native_port", "design_name")}
    completion.update(record="completion", complete=True, vertex_count=len(positions), edge_count=len(source["edges"]),
                      face_count=len(source["faces"]), vertex_bounds_mm=api._bounds(positions),
                      native_volume_sum_mm3=sum(float(row["native_volume_return"]) for row in rows if row["record"] == "body"))
    rows.append(completion)
    return rows


def write_capture(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def fixture(tmp_path):
    source = source_file(tmp_path / "original.stl")
    capture = tmp_path / "native.jsonl"
    rows = capture_rows(source, capture)
    write_capture(capture, rows)
    return source, capture, rows


def compare(fixture, tmp_path, **kwargs):
    source, capture, _ = fixture
    arguments = dict(expected_native_pid=25444, expected_native_port=12111, expected_design_name="Model", expected_phase="before-save")
    arguments.update(kwargs)
    return api.compare_native_api(source["source_path"], capture, tmp_path / "proof", **arguments)


def first(rows, kind):
    return next(row for row in rows if row["record"] == kind)


def test_all_facets_edges_vertices_are_bound_independently_of_native_roster_order(fixture, tmp_path):
    report = compare(fixture, tmp_path, expected_object_names=["native0"])
    result = report["comparison"]
    assert report["accepted"] and report["full_native_api_facet_correspondence_verified"]
    assert (result["complete_triangle_count"], result["complete_edge_count"], result["complete_vertex_count"]) == (4, 6, 4)
    assert result["components"][0]["source_oriented_native_volume_mm3"] == pytest.approx(1 / 6)
    assert result["maximum_vertex_error_mm"] == result["maximum_observed_edge_sample_error_mm"] == 0
    assert result["source_compatible_closed_orientation_derived"]
    assert not result["native_winding_independently_observed"]
    assert not result["entire_analytic_edge_curves_verified"]
    assert not result["native_analytic_brep_surfaces_verified"]
    assert not report["material_or_lifecycle_verified"]
    assert not report["campaign_import_admitted"] and report["analyze_calls"] == 0
    proof = {name: [json.loads(line) for line in Path(path).read_text().splitlines()] for name, path in report["proof_paths"].items()}
    assert {name: len(values) for name, values in proof.items()} == {"vertices": 4, "edges": 6, "facets": 4, "incidence": 6}
    assert {row["source_triangle_index"] for row in proof["facets"]} == set(range(4))
    assert all(row["source_derived_opposite_uses_verified"] for row in proof["incidence"])
    assert all(row["sample_parameter_direction_relative_to_endpoint_roster"] == -1 for row in proof["edges"])


@pytest.mark.parametrize("phase,design", [("source-import", "SourceGeometry"), ("before-save", "Model"),
                                          ("after-reopen", "Model"), ("retained-reopen", "Model")])
def test_exact_four_observation_phases_are_caller_bound(fixture, tmp_path, phase, design):
    source, capture, _ = fixture
    rows = capture_rows(source, capture, phase=phase, design=design)
    write_capture(capture, rows)
    assert compare(fixture, tmp_path, expected_phase=phase, expected_design_name=design)["accepted"]


@pytest.mark.parametrize("one_body", [False, True])
def test_all_connected_components_and_direct_body_volumes_are_proven(tmp_path, one_body):
    source = source_file(tmp_path / "original.stl", count=2)
    capture = tmp_path / "native.jsonl"
    rows = capture_rows(source, capture, one_body=one_body)
    write_capture(capture, rows)
    result = compare((source, capture, rows), tmp_path)["comparison"]
    assert len(result["components"]) == 2 and result["body_count"] == (1 if one_body else 2)
    assert {row["source_component_index"] for row in result["components"]} == {0, 1}


def test_once_installed_rigid_pose_is_explicit_and_original_identity_cannot_be_mislabeled(fixture, tmp_path):
    source, capture, _ = fixture
    matrix = [[0, -1, 0, 21.3], [1, 0, 0, -3.7], [0, 0, 1, 5.2], [0, 0, 0, 1]]
    write_capture(capture, capture_rows(source, capture, matrix=matrix, frame="installed_assembly_pose"))
    with pytest.raises(ValueError, match="identity frame"):
        compare(fixture, tmp_path, transform_matrix4x4=matrix)
    report = compare(fixture, tmp_path, transform_matrix4x4=matrix, expected_frame="installed_assembly_pose")
    assert report["accepted"]
    assert report["comparison"]["maximum_vertex_error_mm"] == 0


@pytest.mark.parametrize("field,value", [("native_pid", 9), ("native_port", 9), ("design_name", "Other"),
    ("phase", "other"), ("frame", "other"), ("length_unit", "m"), ("coordinate_system", "Local"),
    ("sampled", True), ("closed_two_face_shell", False), ("oriented_facet_equivalence_verified", True),
    ("complete", True), ("vertex_count", 1), ("vertex_count", False), ("body_count", True),
    ("native_volume_sum_mm3", False), ("body_count", 2), ("path", "D:/wrong.jsonl"), ("extra", 1)])
def test_bad_header_binding_and_false_completeness_refuse(fixture, tmp_path, field, value):
    _, capture, rows = fixture
    rows[0][field] = value
    write_capture(capture, rows)
    with pytest.raises(ValueError):
        compare(fixture, tmp_path)
    assert not json.loads((tmp_path / "proof/native-api-comparison.json").read_text())["accepted"]


@pytest.mark.parametrize("kind", ["vertex", "edge", "face"])
@pytest.mark.parametrize("invalid", [0, -1, True, "12"])
def test_native_topology_ids_are_strict_positive_integers(fixture, tmp_path, kind, invalid):
    _, capture, rows = fixture
    first(rows, kind)["id"] = invalid
    write_capture(capture, rows)
    with pytest.raises(ValueError, match="identity"):
        compare(fixture, tmp_path)


@pytest.mark.parametrize("kind", ["vertex", "edge", "face"])
def test_duplicate_native_ids_or_missing_records_fail_even_with_completion(fixture, tmp_path, kind):
    _, capture, rows = fixture
    relevant = [row for row in rows if row["record"] == kind]
    relevant[1]["id"] = relevant[0]["id"]
    write_capture(capture, rows)
    with pytest.raises(ValueError, match="identity"):
        compare(fixture, tmp_path)


@pytest.mark.parametrize("failure", ["missing_completion", "partial_line", "extra_after_completion", "duplicate_header", "missing_vertex",
    "missing_edge", "missing_face", "extra_field", "unknown_record", "wrong_object", "raw_parse_mismatch", "nonfinite", "edge_endpoint",
    "edge_sample_missing", "edge_sample_extra", "edge_sample_offline", "edge_curve_claim", "face_incidence", "face_duplicate_edge",
    "face_orientation_claim", "body_volume", "completion_volume", "completion_bounds", "completion_count", "duplicate_body"])
def test_each_partial_or_changed_capture_refuses_with_retained_negative_receipt(fixture, tmp_path, failure):
    _, capture, rows = fixture
    if failure == "missing_completion": rows.pop()
    elif failure == "extra_after_completion": rows.append(deepcopy(rows[1]))
    elif failure == "duplicate_header": rows.insert(1, deepcopy(rows[0]))
    elif failure.startswith("missing_"): rows.remove(first(rows, failure[8:]))
    elif failure == "extra_field": first(rows, "edge")["extra"] = True
    elif failure == "unknown_record": first(rows, "face")["record"] = "unrecognized"
    elif failure == "wrong_object": first(rows, "vertex")["object_name"] = "other"
    elif failure == "raw_parse_mismatch": first(rows, "vertex")["xyz_mm"][0] += .01
    elif failure == "nonfinite": first(rows, "vertex")["native_return"][0] = "nan"
    elif failure == "edge_endpoint": first(rows, "edge")["vertex_ids"][0] = 999999
    elif failure == "edge_sample_missing": first(rows, "edge")["direct_parameter_coordinates"].pop("0.5")
    elif failure == "edge_sample_extra": first(rows, "edge")["direct_parameter_coordinates"]["0.25"] = point((0., 0., 0.))
    elif failure == "edge_sample_offline":
        samples = first(rows, "edge")["direct_parameter_coordinates"]
        samples["0.5"] = point(tuple(value + .001 for value in samples["0.5"]["xyz_mm"]))
    elif failure == "edge_curve_claim": first(rows, "edge")["curve_geometry_equivalence_verified"] = True
    elif failure == "face_incidence": first(rows, "face")["edge_ids"][0] = [row["id"] for row in rows if row["record"] == "edge"][-1]
    elif failure == "face_duplicate_edge": first(rows, "face")["edge_ids"][0] = first(rows, "face")["edge_ids"][1]
    elif failure == "face_orientation_claim": first(rows, "face")["native_roster_order_is_oriented_loop"] = True
    elif failure == "body_volume":
        first(rows, "body")["native_volume_return"] = "0.2"
        rows[-1]["native_volume_sum_mm3"] = .2
    elif failure == "completion_volume": rows[-1]["native_volume_sum_mm3"] += 1
    elif failure == "completion_bounds": rows[-1]["vertex_bounds_mm"][0][0] -= 1
    elif failure == "completion_count": rows[-1]["face_count"] -= 1
    elif failure == "duplicate_body": rows.insert(2, deepcopy(rows[1]))
    write_capture(capture, rows)
    if failure == "partial_line": capture.write_bytes(capture.read_bytes()[:-2])
    with pytest.raises(ValueError):
        compare(fixture, tmp_path)
    receipt = json.loads((tmp_path / "proof/native-api-comparison.json").read_text())
    assert receipt["accepted"] is False and receipt["error"]


def test_source_coordinates_beyond_frozen_tolerance_refuse(fixture, tmp_path):
    source, capture, _ = fixture
    def move(points): points[0] = (points[0][0] + 1.01e-6, *points[0][1:])
    write_capture(capture, capture_rows(source, capture, change_point=move))
    with pytest.raises(ValueError, match="source coordinate"):
        compare(fixture, tmp_path)


def test_normal_threshold_catches_small_coordinate_change_on_skinny_facet(tmp_path):
    source = source_file(tmp_path / "original.stl", skinny=True)
    capture = tmp_path / "native.jsonl"
    target = next(index for index, point in enumerate(source["vertices"]) if point[1] > 0)
    def move(points): points[target] = (*points[target][:2], points[target][2] + 1e-7)
    rows = capture_rows(source, capture, change_point=move)
    write_capture(capture, rows)
    with pytest.raises(ValueError, match="normal"):
        compare((source, capture, rows), tmp_path)


def test_wrong_same_shaped_source_pose_refuses(fixture, tmp_path):
    source, _, _ = fixture
    source_file(source["source_path"], shift=4)
    with pytest.raises(ValueError, match="source coordinate"):
        compare(fixture, tmp_path)


@pytest.mark.parametrize("change", ["scale", "reflection", "shear", "nonfinite"])
def test_nonrigid_transforms_never_pass_as_native_source_correspondence(fixture, tmp_path, change):
    matrix = [list(row) for row in api.IDENTITY]
    if change == "scale": matrix[0][0] = 2
    if change == "reflection": matrix[0][0] = -1
    if change == "shear": matrix[0][1] = .1
    if change == "nonfinite": matrix[0][0] = math.inf
    with pytest.raises(ValueError): compare(fixture, tmp_path, transform_matrix4x4=matrix)


@pytest.mark.parametrize("which", ["source", "capture"])
def test_input_change_during_comparison_refuses(fixture, tmp_path, monkeypatch, which):
    source, capture, _ = fixture
    original = api._compare
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        target = Path(source["source_path"]) if which == "source" else capture
        target.write_bytes(target.read_bytes() + b" ")
        return result
    monkeypatch.setattr(api, "_compare", changed)
    with pytest.raises(ValueError, match="changed during"):
        compare(fixture, tmp_path)


def test_explicit_copied_capture_origin_and_wrong_names_are_not_inferred(fixture, tmp_path):
    source, capture, rows = fixture
    copied = tmp_path / "copy.jsonl"
    copied.write_bytes(capture.read_bytes())
    with pytest.raises(ValueError, match="path"):
        compare((source, copied, rows), tmp_path)
    output = tmp_path / "copy-proof"
    assert api.compare_native_api(source["source_path"], copied, output,
        expected_capture_origin_path=capture, expected_native_pid=25444, expected_native_port=12111,
        expected_design_name="Model", expected_phase="before-save")["accepted"]


def test_object_roster_mismatch_refuses_even_when_geometry_matches(fixture, tmp_path):
    with pytest.raises(ValueError, match="object-name"):
        compare(fixture, tmp_path, expected_object_names=["wrong"])


def test_duplicate_json_fields_and_unterminated_capture_refuse(fixture, tmp_path):
    _, capture, _ = fixture
    capture.write_text(capture.read_text().replace('"record": "header"', '"record": "header", "record": "header"', 1))
    with pytest.raises(ValueError, match="duplicate JSON"):
        compare(fixture, tmp_path)


def test_output_never_overwrites_existing_proof(fixture, tmp_path):
    compare(fixture, tmp_path)
    with pytest.raises(ValueError, match="fresh absolute"):
        compare(fixture, tmp_path)


@pytest.mark.parametrize("field", ["body_count", "vertex_count", "native_volume_sum_mm3"])
def test_completion_never_accepts_boolean_numeric_summaries(fixture, tmp_path, field):
    _, capture, rows = fixture
    rows[-1][field] = True
    write_capture(capture, rows)
    with pytest.raises(ValueError):
        compare(fixture, tmp_path)


def test_completion_bounds_must_be_finite_numbers_not_boolean_coordinates(fixture, tmp_path):
    _, capture, rows = fixture
    rows[-1]["vertex_bounds_mm"][0][0] = False
    write_capture(capture, rows)
    with pytest.raises(ValueError, match="bounds"):
        compare(fixture, tmp_path)


def test_comparison_deadline_is_enforced_and_retained(fixture, tmp_path, monkeypatch):
    calls = iter([0, 2, 2, 2])
    monkeypatch.setattr(api.time, "monotonic", lambda: next(calls))
    with pytest.raises(ValueError, match="deadline"):
        compare(fixture, tmp_path, timeout_seconds=1)
    assert not json.loads((tmp_path / "proof/native-api-comparison.json").read_text())["accepted"]


def test_unknown_extra_connected_source_geometry_never_passes_on_old_capture(fixture, tmp_path):
    source, _, _ = fixture
    source_file(source["source_path"], count=2)
    with pytest.raises(ValueError):
        compare(fixture, tmp_path)


def test_source_inward_winding_is_rejected_before_any_native_correspondence(fixture, tmp_path):
    source, _, _ = fixture
    path = Path(source["source_path"])
    raw = bytearray(path.read_bytes())
    for ordinal in range(4):
        values = list(struct.unpack_from("<12fH", raw, 84 + ordinal * 50))
        values[6:9], values[9:12] = values[9:12], values[6:9]
        struct.pack_into("<12fH", raw, 84 + ordinal * 50, *values)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="inward"):
        compare(fixture, tmp_path)


def test_exact_native_coordinate_still_refuses_a_second_source_vertex_within_frozen_tolerance(tmp_path):
    source = source_file(tmp_path / "original.stl", tiny_edge=True)
    capture = tmp_path / "native.jsonl"
    rows = capture_rows(source, capture)
    write_capture(capture, rows)
    # Every native coordinate is an exact source coordinate; that must not
    # bypass the ambiguity introduced by the distinct 5e-7 mm source edge.
    assert all(tuple(row["xyz_mm"]) in source["vertices"] for row in rows if row["record"] == "vertex")
    with pytest.raises(ValueError, match="ambiguous source coordinate"):
        compare((source, capture, rows), tmp_path)
