"""Shared house geometry and geometric path checks, without an RF fallback.

The YAML source is also served to the browser. These line-of-sight and
image-source calculations establish geometric feasibility only; they do not
predict received power, establish ray-tracer convergence, or validate a device.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from metaclaw_core.yaml_io import loads, write_yaml


SOURCE_PATH = Path(__file__).resolve().parents[2] / "simulation/static/scenes/house-reference.yaml"
SOURCE_FORMAT = "metaclaw.coverage-source/yaml/2"
LEGACY_SOURCE_FORMAT = "metaclaw.coverage-source/json/1"
EPSILON_M = 1e-6


def source_path(preset="house_reference", *, source_format=SOURCE_FORMAT) -> Path:
    names = {"house_reference": "house-reference", "city_reference": "city-reference"}
    if preset not in names:
        raise ValueError("Unsupported coverage scene preset")
    if source_format == SOURCE_FORMAT:
        return SOURCE_PATH.with_name(names[preset]+".yaml")
    if source_format == LEGACY_SOURCE_FORMAT:
        return SOURCE_PATH.parent / "retained-v1" / (names[preset]+".json")
    raise ValueError("Unknown coverage source format")


def source_sha256(preset="house_reference") -> str:
    return hashlib.sha256(source_path(preset).read_bytes()).hexdigest()


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return not isinstance(value, (int, float)) or isinstance(value, bool) or math.isfinite(value)


def _vector(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def validate_source(source):
    """Reject nonfinite, ambiguous or unsupported geometry before use."""
    if not isinstance(source, dict) or source.get("schema") not in ("metaclaw.house-scene/1", "metaclaw.coverage-scene/1") or not _finite(source):
        raise ValueError("Expected finite coverage scene geometry")
    outdoor = source.get("schema") == "metaclaw.coverage-scene/1" and source.get("environment") == "outdoor"
    if source.get("schema") == "metaclaw.coverage-scene/1" and not outdoor:
        raise ValueError("Coverage scene requires the outdoor environment")
    size = source.get("roomSizeM")
    if not _vector(size, 3) or not (4 <= size[0] <= (1000 if outdoor else 30) and 4 <= size[1] <= (1000 if outdoor else 30) and 2 <= size[2] <= (200 if outdoor else 4)):
        raise ValueError("Scene bounds must be finite supported metre dimensions")
    if source.get("coordinateSystem") != "right-handed: x east, y north, z up; metres":
        raise ValueError("House coordinate system is not supported")
    ids = set()
    for wall in source.get("walls", []):
        if not isinstance(wall, dict) or wall.get("id") in ids:
            raise ValueError("Wall IDs must be unique")
        ids.add(wall["id"])
        a, b = wall.get("startM"), wall.get("endM")
        if not _vector(a, 2) or not _vector(b, 2) or (a[0] == b[0]) == (a[1] == b[1]):
            raise ValueError("House walls must be nonzero axis-aligned segments")
        if any(not 0 <= p[i] <= size[i] for p in (a, b) for i in range(2)):
            raise ValueError("Wall lies outside the declared floor")
        if not 0 < wall.get("thicknessM", 0) <= .5 or not 0 < wall.get("heightM", 0) <= size[2]:
            raise ValueError("Invalid wall thickness or height")
        length = math.dist(a, b)
        occupied = []
        for opening in wall.get("openings", []):
            offset, width = opening.get("offsetM", -1), opening.get("widthM", 0)
            bottom, height = opening.get("bottomM", 0), opening.get("heightM", 0)
            if not 0 <= offset < offset + width <= length or not 0 <= bottom < bottom + height <= wall["heightM"]:
                raise ValueError("Opening must fit inside its wall")
            if any(max(offset, start) < min(offset + width, end) for start, end in occupied):
                raise ValueError("Wall openings overlap")
            occupied.append((offset, offset + width))
    if not ids and not (outdoor and len(source.get("volumes", [])) >= 16):
        raise ValueError("House requires explicit walls")
    for volume in source.get("volumes", []):
        bounds = volume.get("boundsM", [])
        if len(bounds) != 3 or any(not _vector(pair, 2) or not 0 <= pair[0] < pair[1] <= size[i] for i, pair in enumerate(bounds)):
            raise ValueError("Volume must fit inside the house")
    for name in ("transmitter", "receiver", "ris"):
        position = source.get(name, {}).get("positionM")
        if not _vector(position, 3) or any(not 0 < position[i] < size[i] for i in range(3)):
            raise ValueError(f"{name} position must lie inside the house")
    ris = source["ris"]
    if not _vector(ris.get("normal"), 3) or not math.isclose(sum(x*x for x in ris["normal"]), 1, abs_tol=1e-12):
        raise ValueError("RIS normal must be a unit vector")
    if type(ris.get("angleLimitDeg")) not in (int, float) or ris["angleLimitDeg"] not in (45, 60):
        raise ValueError("The requested steering boundary must be 45 or 60 degrees")
    if any(type(ris.get(key)) is not int or not 1 <= ris[key] <= 128 for key in ("rows", "columns")):
        raise ValueError("RIS requires bounded integer rows and columns")
    if not _vector(ris.get("sizeM"), 2) or any(x <= 0 for x in ris["sizeM"]):
        raise ValueError("RIS requires a positive physical aperture")
    return source


def load_source(preset="house_reference", *, source_format=SOURCE_FORMAT):
    return validate_source(loads(source_path(preset, source_format=source_format).read_bytes()))


def geometry_boxes(source=None, *, include_boundaries=True):
    """Turn wall/door spans into exact solid boxes, shared by mesh and LOS.

    Door gaps extend only to their authored door height. Lintels remain solid;
    a visual cutaway never changes the geometry used by path checks or Sionna.
    """
    source = load_source() if source is None else validate_source(source)
    boxes = []
    for wall in source["walls"]:
        start, end = wall["startM"], wall["endM"]
        axis = 0 if start[1] == end[1] else 1
        length = math.dist(start, end)
        direction = 1 if end[axis] > start[axis] else -1
        openings = sorted(wall.get("openings", []), key=lambda value: value["offsetM"])
        cuts = sorted({0., length, *(v for opening in openings for v in (opening["offsetM"], opening["offsetM"] + opening["widthM"]))})
        index = 0
        for lo, hi in zip(cuts, cuts[1:]):
            middle = (lo + hi) / 2
            opening = next((o for o in openings if o["offsetM"] < middle < o["offsetM"] + o["widthM"]), None)
            z_ranges = [(0., wall["heightM"])] if opening is None else [(0., opening.get("bottomM", 0)), (opening.get("bottomM", 0) + opening["heightM"], wall["heightM"])]
            for z0, z1 in z_ranges:
                if z1 <= z0:
                    continue
                limits = sorted((start[axis] + direction * lo, start[axis] + direction * hi))
                cross = [start[1-axis] - wall["thicknessM"]/2, start[1-axis] + wall["thicknessM"]/2]
                bounds = [limits, cross, [z0, z1]] if axis == 0 else [cross, limits, [z0, z1]]
                boxes.append({"id": f"{wall['id']}-{index}", "wallId": wall["id"], "boundsM": bounds, "material": wall["material"], "role": "wall"})
                index += 1
    boxes.extend(dict(volume) for volume in source.get("volumes", []) if volume.get("rfGeometry", True))
    if include_boundaries:
        width, depth, height = source["roomSizeM"]
        boxes.append({"id": "floor", "boundsM": [[0, width], [0, depth], [-.12, 0]], "material": "city_ground" if source.get("environment") == "outdoor" else "itu_concrete", "role": "floor"})
        if source.get("environment") != "outdoor":
            boxes.append({"id": "ceiling", "boundsM": [[0, width], [0, depth], [height, height+.12]], "material": "itu_plasterboard", "role": "ceiling"})
    return boxes


def _segment_intersects_box(start, end, bounds):
    distance = math.dist(start, end)
    if distance <= 2 * EPSILON_M:
        return False
    low, high = EPSILON_M / distance, 1 - EPSILON_M / distance
    for a, b, (minimum, maximum) in zip(start, end, bounds):
        delta = b - a
        if abs(delta) < 1e-14:
            if a < minimum or a > maximum:
                return False
        else:
            enter, leave = sorted(((minimum - a) / delta, (maximum - a) / delta))
            low, high = max(low, enter), min(high, leave)
            if high < low:
                return False
    return high >= low


def segment_blockers(source, start, end):
    if not _vector(list(start), 3) or not _vector(list(end), 3) or math.dist(start, end) <= 2*EPSILON_M:
        raise ValueError("A LOS segment requires distinct finite 3D positions")
    return [box["id"] for box in geometry_boxes(source) if _segment_intersects_box(start, end, box["boundsM"])]


def clear_segment(source, start, end):
    return not segment_blockers(source, start, end)


def angle_deg(position, normal, target):
    delta = [b-a for a, b in zip(position, target)]
    norm = math.sqrt(sum(x*x for x in delta))
    if norm == 0:
        raise ValueError("Angle requires distinct positions")
    return math.degrees(math.acos(max(-1., min(1., sum(a*b for a, b in zip(delta, normal))/norm))))


def aperture_corners(source, site=None):
    """Physical RIS corner coordinates in its normal-aligned aperture plane."""
    site = source["ris"] if site is None else site
    normal, center = site["normal"], site["positionM"]
    # The authored mounts are vertical. Derive tangents from the normal rather
    # than assuming a fixed world x axis; Sionna yaw and the viewer share this.
    if abs(normal[2]) > EPSILON_M:
        raise ValueError("House RIS mounts require a vertical aperture")
    tangent = [-normal[1], normal[0], 0.]
    width, height = source["ris"]["sizeM"]
    return [[center[k] + sign_x*width/2*tangent[k] + (sign_z*height/2 if k == 2 else 0.) for k in range(3)]
            for sign_x in (-1, 1) for sign_z in (-1, 1)]


def aperture_checks(source, site=None):
    """Gate every aperture corner against the explicitly selected boundary."""
    site = source["ris"] if site is None else site
    tx, target = source["transmitter"]["positionM"], source["receiver"]["positionM"]
    corners = aperture_corners(source, site)
    positions = [site["positionM"], *corners]
    incidence = [angle_deg(p, site["normal"], tx) for p in positions]
    outgoing = [angle_deg(p, site["normal"], target) for p in positions]
    illumination_clear = all(clear_segment(source, p, tx) for p in positions)
    focus_clear = all(clear_segment(source, p, target) for p in positions)
    return {"cornersM": corners, "sampleScope": "aperture centre and all four physical corners",
            "maxIncidenceAngleDeg": max(incidence), "maxOutgoingAngleDeg": max(outgoing),
            "withinAngleLimit": max(*incidence, *outgoing) <= source["ris"]["angleLimitDeg"],
            "illuminationClear": illumination_clear, "focusClear": focus_clear,
            "clear": illumination_clear and focus_clear}


def _faces(boxes):
    return [{"id": f"{box['id']}:{axis}:{side}", "boxId": box["id"], "axis": axis, "coordinateM": pair[side],
             "normalSign": -1 if side == 0 else 1, "boundsM": box["boundsM"]}
            for box in boxes for axis, pair in enumerate(box["boundsM"]) for side in (0, 1)]


def specular_path(source, faces):
    """Image-source solution for one declared ordered sequence of solid faces."""
    tx, ue = source["transmitter"]["positionM"], source["receiver"]["positionM"]
    images = [list(tx)]
    for face in faces:
        reflected = list(images[-1])
        reflected[face["axis"]] = 2*face["coordinateM"] - reflected[face["axis"]]
        images.append(reflected)
    point = list(ue)
    backwards = [point]
    for index in range(len(faces)-1, -1, -1):
        face = faces[index]
        axis, coordinate = face["axis"], face["coordinateM"]
        delta = images[index+1][axis] - point[axis]
        if abs(delta) < 1e-12:
            return None
        t = (coordinate - point[axis]) / delta
        if not 0 < t < 1:
            return None
        point = [a + t*(b-a) for a, b in zip(point, images[index+1])]
        if any(point[k] < pair[0] - EPSILON_M or point[k] > pair[1] + EPSILON_M for k, pair in enumerate(face["boundsM"]) if k != axis):
            return None
        backwards.append(point)
    points = [list(tx), *reversed(backwards)]
    for index, face in enumerate(faces, 1):
        axis, coordinate, sign = face["axis"], face["coordinateM"], face["normalSign"]
        if any((p[axis]-coordinate)*sign <= EPSILON_M for p in (points[index-1], points[index+1])):
            return None
    boxes = geometry_boxes(source)
    if any(_segment_intersects_box(a, b, box["boundsM"]) for a, b in zip(points, points[1:]) for box in boxes):
        return None
    return {"pointsM": points, "bounceCount": len(faces), "clear": True,
            "surfaceIds": [face["id"] for face in faces], "lengthM": sum(math.dist(a, b) for a, b in zip(points, points[1:]))}


def one_bounce_specular_paths(source=None):
    source = load_source() if source is None else source
    return [path for face in _faces(geometry_boxes(source)) if (path := specular_path(source, [face])) is not None]


def analyze_paths(source=None):
    if source is not None and source.get("environment") == "outdoor":
        from .city_scene import analyze_paths as analyze_city_paths
        return analyze_city_paths(source)
    source = load_source() if source is None else source
    tx, ue, ris = source["transmitter"]["positionM"], source["receiver"]["positionM"], source["ris"]
    blocked = segment_blockers(source, tx, ue)
    one_bounce = one_bounce_specular_paths(source)
    faces = _faces(geometry_boxes(source))
    north = next(face for face in faces if face["boxId"] == "exterior-north-0" and face["axis"] == 1 and face["normalSign"] == -1)
    south = next(face for face in faces if face["boxId"] == "exterior-south-2" and face["axis"] == 1 and face["normalSign"] == 1)
    baseline = specular_path(source, [north, south])
    incidence = angle_deg(ris["positionM"], ris["normal"], tx)
    outgoing = angle_deg(ris["positionM"], ris["normal"], ue)
    aperture = aperture_checks(source)
    legs_clear = clear_segment(source, tx, ris["positionM"]) and clear_segment(source, ris["positionM"], ue)
    return {"evidenceLevel": "geometry-only; no received-power or native-solver claim",
            "direct": {"pointsM": [tx, ue], "bounceCount": 0, "clear": not blocked, "blockerIds": blocked},
            "ordinaryOneBounceCount": len(one_bounce), "ordinaryOneBounceSearch": "All finite box faces, including floor, ceiling, wall thickness and RF furniture; exact specular image source; opaque geometry",
            "baseline": baseline,
            "metasurface": {"pointsM": [tx, ris["positionM"], ue], "bounceCount": 1, "clear": legs_clear,
                            "incidenceAngleDeg": incidence, "outgoingAngleDeg": outgoing,
                            "withinAngleLimit": aperture["withinAngleLimit"], "aperture": aperture,
                            "lengthM": math.dist(tx, ris["positionM"]) + math.dist(ris["positionM"], ue)}}


def receiver_grid(source, step):
    if source.get("environment") == "outdoor":
        from .city_scene import receiver_grid as city_receiver_grid
        return city_receiver_grid(source, step)
    if isinstance(step, bool) or step not in (.5, 1.):
        raise ValueError("House receiver spacing must be 0.5 or 1 metre")
    width, depth, _ = source["roomSizeM"]
    height = source["receiver"]["positionM"][2]
    boxes = geometry_boxes(source)
    receivers = []
    for j in range(math.floor((depth-1)/step)+1):
        for i in range(math.floor((width-1)/step)+1):
            point = [.5+i*step, .5+j*step, height]
            if not any(all(low-EPSILON_M <= coordinate <= high+EPSILON_M for coordinate, (low, high) in zip(point, box["boundsM"])) for box in boxes):
                receivers.append(point)
    target = source["receiver"]["positionM"]
    if target not in receivers:
        receivers.append(list(target))
    return receivers


def description(request, source=None):
    from .scene import COVERAGE_FIELDS
    if source is None and any(key in request for key in COVERAGE_FIELDS):
        from .house_configuration import effective_definition
        source=effective_definition(request)
    source = load_source(request.get('scenePreset', 'house_reference')) if source is None else validate_source(source)
    if source.get("environment") == "outdoor":
        from .city_scene import description as city_description
        return city_description(request, source)
    step, count = request.get("gridStepM", 1.), request.get("maxCandidates", 12)
    if type(count) is not int or not 1 <= count <= 12:
        raise ValueError("maxCandidates must be an integer from 1 to 12")
    receivers = receiver_grid(source, step)
    bathroom = next(room for room in source["rooms"] if room["id"] == "bathroom")["boundsM"]
    bathroom_indices = [index for index, p in enumerate(receivers) if all(low < coordinate < high for coordinate, (low, high) in zip(p[:2], bathroom))]
    target_index = receivers.index(source["receiver"]["positionM"])
    shadow = [index for index, point in enumerate(receivers) if not clear_segment(source, source["transmitter"]["positionM"], point)]
    sites = source["candidateSites"][:count]
    return {"schema": "metaclaw.sionna-ris-house-scene/1", "scenePreset": "house_reference", "sourceSchema": source["schema"], "source_format": SOURCE_FORMAT,
            "sourceSha256": source_sha256(), "roomSizeM": source["roomSizeM"], "frequencyHz": source["frequencyHz"],
            "transmitter": source["transmitter"], "receiver": source["receiver"], "receiverHeightM": source["receiver"]["positionM"][2],
            "receiversM": receivers, "targetReceiverIndex": target_index,
            "objectiveReceiverIndices": [target_index], "bathroomReceiverIndices": bathroom_indices, "shadowReceiverIndices": shadow,
            "ris": {**source["ris"], "apertureM": source["ris"]["sizeM"][0]}, "mountSites": sites,
            "phaseOffsetsRad": [] if request.get('phaseDesign') == 'closed_form_focus_v1' else [0., math.pi/2, math.pi, 3*math.pi/2],
            **({"phaseDesign": "closed_form_focus_v1"} if request.get('phaseDesign') == 'closed_form_focus_v1' else {}),
            "objective": "maximize the declared bathroom UE received power; retain the no-RIS baseline and report bathroom-zone and full-grid effects separately",
            "solver": source["solver"], "geometry": {"walls": source["walls"], "volumes": source["volumes"], "rooms": source["rooms"]},
            "geometricPaths": source["geometricPaths"], "assumptions": source["assumptions"]}


def write_scene(directory: Path, request=None, source=None):
    """Emit native triangle meshes directly from the same source as the viewer."""
    from .scene import COVERAGE_FIELDS
    if source is None and request and any(key in request for key in COVERAGE_FIELDS):
        from .house_configuration import effective_definition
        source=effective_definition(request)
    preset = (request or {}).get('scenePreset', 'house_reference')
    source = load_source(preset) if source is None else validate_source(source)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shapes = []
    faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    for box in geometry_boxes(source):
        (x0,x1),(y0,y1),(z0,z1) = box["boundsM"]
        vertices = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
        name = box["id"]
        (directory / (name+".obj")).write_text("".join("v "+" ".join(map(str,p))+"\n" for p in vertices)+"".join("f "+" ".join(str(i+1) for i in face)+"\n" for face in faces), encoding="utf-8")
        shapes.append(f'<shape type="obj" id="mesh-{name}"><string name="filename" value="{name}.obj"/><ref id="mat-{box["material"]}"/></shape>')
    materials = sorted({box["material"] for box in geometry_boxes(source)})
    bsdfs = "".join(f'<bsdf type="diffuse" id="mat-{name}"><rgb name="reflectance" value="0.5"/></bsdf>' for name in materials)
    path = directory / "scene.xml"
    path.write_text('<scene version="3.0.0">'+bsdfs+"".join(shapes)+"</scene>", encoding="utf-8")
    (directory / "house-source.yaml").write_bytes(source_path(preset).read_bytes())
    write_yaml(directory / "effective-house.yaml", source)
    return path
