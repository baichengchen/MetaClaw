"""Physical visibility/mesh contracts, separate from native power evidence."""
import copy
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from metaclaw_solvers.sionna_ris.house_scene import (
    SOURCE_PATH, analyze_paths, angle_deg, aperture_checks, aperture_corners, clear_segment, description,
    geometry_boxes, load_source, one_bounce_specular_paths, segment_blockers,
    source_sha256, validate_source, write_scene,
)


def test_requested_house_scale_rooms_and_explicit_unlinked_device():
    source = load_source()
    assert source["roomSizeM"] == [14, 9.2, 2.7]
    assert sum(room["id"].startswith("bedroom-") for room in source["rooms"]) == 3
    assert sum(room["id"] == "bathroom" for room in source["rooms"]) == 1
    assert all("stair" not in box["id"] for box in geometry_boxes(source))
    assert source["ris"]["sizeM"] == pytest.approx([32*299792458/5.8e9/2]*2)
    assert source["ris"]["unitCellDesign"]["status"] == "unlinked"
    assert source["ris"]["responseModel"] == "ideal_phase_only"
    assert len(source["provenance"]["sourceImageSha256"]) == 64
    assert source_sha256() == hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()


def test_direct_signal_is_blocked_and_no_ordinary_single_bounce_exists():
    source = load_source()
    assert segment_blockers(source, source["transmitter"]["positionM"], source["receiver"]["positionM"]) == ["bathroom-east-0"]
    # Includes every finite box face, including RF furniture and ceiling/floor.
    assert one_bounce_specular_paths(source) == []
    proof = analyze_paths(source)
    assert proof == source["geometricPaths"]
    assert proof["baseline"]["bounceCount"] == 2
    assert proof["baseline"]["clear"]
    assert proof["baseline"]["lengthM"] == pytest.approx(18.420271442082495)
    assert proof["metasurface"]["bounceCount"] == 1
    assert proof["metasurface"]["clear"]
    assert proof["metasurface"]["withinAngleLimit"]
    assert proof["metasurface"]["incidenceAngleDeg"] == pytest.approx(41.760299703897864)
    assert proof["metasurface"]["outgoingAngleDeg"] == pytest.approx(20.650644659511222)
    assert proof["metasurface"]["lengthM"] == pytest.approx(10.259144887727974)


def test_full_aperture_retains_45_degree_limit_and_clear_doorway():
    source = load_source()
    ris, tx, ue = source["ris"], source["transmitter"]["positionM"], source["receiver"]["positionM"]
    assert ris["positionM"] == [8.5,.12,1.2]
    assert ris["normal"] == [0,1,0]
    assert ris["orientationRad"] == [math.pi/2,0,0]
    checks = aperture_checks(source)
    assert checks["clear"] and checks["withinAngleLimit"]
    assert checks["maxIncidenceAngleDeg"] == pytest.approx(44.69680783477701)
    assert checks["maxOutgoingAngleDeg"] == pytest.approx(26.191579049757024)
    for corner in aperture_corners(source):
        assert angle_deg(corner, ris["normal"], tx) <= 45
        assert angle_deg(corner, ris["normal"], ue) <= 45
        assert clear_segment(source, tx, corner)
        assert clear_segment(source, corner, ue)
        for y in (2.94,3.06):
            t = (y-corner[1])/(ue[1]-corner[1])
            x = corner[0]+t*(ue[0]-corner[0])
            z = corner[2]+t*(ue[2]-corner[2])
            assert 6.8 < x < 7.65 and 0 < z < 2.1
    # The earlier placement passed centre-only checking but violates the
    # requested boundary at its physical aperture edge. Never widen the limit.
    former = {**ris, "positionM":[8.3,.12,1.2]}
    assert angle_deg(former["positionM"], former["normal"], tx) < 45
    assert not aperture_checks(source, former)["withinAngleLimit"]


def test_both_routes_pass_through_entire_open_door_thickness():
    source = load_source()
    door_wall = next(wall for wall in source["walls"] if wall["id"] == "bathroom-south")
    opening = door_wall["openings"][0]
    x0 = door_wall["startM"][0] + opening["offsetM"]
    x1 = x0 + opening["widthM"]
    for kind in ("baseline", "metasurface"):
        points = source["geometricPaths"][kind]["pointsM"]
        assert all(clear_segment(source, a, b) for a, b in zip(points, points[1:]))
        a, b = points[-2:]
        for y in (3-.12/2, 3+.12/2):
            t = (y-a[1])/(b[1]-a[1])
            x = a[0]+t*(b[0]-a[0])
            assert x0 < x < x1
    # The opening is not a full-height hole; its real lintel stays opaque.
    assert clear_segment(source, [7.2,2.8,1.2], [7.2,3.2,1.2])
    assert not clear_segment(source, [7.2,2.8,2.3], [7.2,3.2,2.3])


def test_closing_the_door_removes_the_claimed_routes():
    source = load_source()
    next(wall for wall in source["walls"] if wall["id"] == "bathroom-south")["openings"] = []
    proof = analyze_paths(source)
    assert proof["baseline"] is None
    assert not proof["metasurface"]["clear"]
    assert proof["ordinaryOneBounceCount"] == 0


@pytest.mark.parametrize("step", [.5, 1.])
def test_native_grid_retains_explicit_ue_and_separate_zone_statistics(step):
    request = {"scenePreset": "house_reference", "gridStepM": step, "maxCandidates": 12}
    model = description(request)
    assert model["frequencyHz"] == 5.8e9
    assert model["receiversM"][model["targetReceiverIndex"]] == [7,4.1,1.2]
    assert model["objectiveReceiverIndices"] == [model["targetReceiverIndex"]]
    assert model["targetReceiverIndex"] in model["bathroomReceiverIndices"]
    assert len(model["bathroomReceiverIndices"]) > 1
    assert len(model["bathroomReceiverIndices"]) < len(model["receiversM"])
    for point in model["receiversM"]:
        assert not any(all(low <= coordinate <= high for coordinate, (low, high) in zip(point, box["boundsM"])) for box in geometry_boxes())
    assert model["sourceSha256"] == source_sha256()


def test_candidate_admission_must_check_the_door_even_when_angle_passes():
    source = load_source()
    target, tx = source["receiver"]["positionM"], source["transmitter"]["positionM"]
    first, last = source["candidateSites"][0], source["candidateSites"][-1]
    assert clear_segment(source, first["positionM"], tx)
    assert clear_segment(source, first["positionM"], target)
    assert angle_deg(last["positionM"], last["normal"], tx) < 45
    assert angle_deg(last["positionM"], last["normal"], target) < 45
    assert not clear_segment(source, last["positionM"], target)


def test_exported_native_boxes_match_source_including_lintels(tmp_path):
    source = load_source()
    xml = write_scene(tmp_path, {"scenePreset": "house_reference"})
    expected = {box["id"]:box for box in geometry_boxes(source)}
    shapes = ET.parse(xml).getroot().findall("shape")
    assert len(shapes) == len(expected)
    for shape in shapes:
        filename = shape.find("string").attrib["value"]
        box = expected[Path(filename).stem]
        text = (tmp_path/filename).read_text()
        vertices = [[float(x) for x in line.split()[1:]] for line in text.splitlines() if line.startswith("v ")]
        assert len(vertices) == 8 and text.count("\nf ") == 12
        assert [[min(v[i] for v in vertices),max(v[i] for v in vertices)] for i in range(3)] == box["boundsM"]
        assert shape.find("ref").attrib["id"] == "mat-"+box["material"]
    assert (tmp_path/"house-source.yaml").read_bytes() == SOURCE_PATH.read_bytes()


@pytest.mark.parametrize("mutation", [
    lambda data: data["roomSizeM"].__setitem__(2, float("nan")),
    lambda data: data["walls"][0].__setitem__("endM", [14,1]),
    lambda data: data["walls"][0]["openings"][0].__setitem__("heightM", 2.8),
    lambda data: data["walls"][0]["openings"][0].__setitem__("offsetM", 13.9),
    lambda data: data["walls"][0]["openings"].append(copy.deepcopy(data["walls"][0]["openings"][0])),
    lambda data: data["ris"].__setitem__("angleLimitDeg", 90),
    lambda data: data["ris"].__setitem__("normal", [0,2,0]),
    lambda data: data["receiver"].__setitem__("positionM", [15,4.1,1.2]),
])
def test_source_rejects_unsupported_or_ambiguous_geometry(mutation):
    data = load_source()
    mutation(data)
    with pytest.raises(ValueError):
        validate_source(data)
