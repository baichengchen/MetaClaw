"""Exports of evaluated physical realizations; ideal sheets remain specifications.

Stepped dielectric solids (transmissive, or reflective with a flat PEC backing
record) and uniform GRIN slabs export STL/indexed meshes. Zone plates export a
binary pixel pattern with outline polylines; GRIN lenses a per-cell infill map;
transmitarrays a per-cell state map with the embedded unit-cell table.
"""
from pathlib import Path
import csv
import struct
import numpy as np
from metaclaw_core import yaml_io
from .analytical import (transform_points, lens_grid, aperture_elements, effective_permittivity,
                         unit_cell_transmission)


MAX_GEOMETRY_BYTES = 64 * 1024 * 1024
MAX_STL_FACES = (MAX_GEOMETRY_BYTES - 84) // 50


def indexed_mesh(lens, *, max_faces=MAX_STL_FACES):
    """Shared-vertex boundary of the exact column union, in world metres.

    Vertices are shared before applying the pose, so welding cannot depend on
    a world-coordinate rounding tolerance. Adjacent vertical boundaries retain
    every height subdivision; interior cell walls are omitted.
    """
    nx, ny = lens["grid_shape"]
    width, height = lens["size_m"]
    h = np.asarray(lens["thickness_m"], float).reshape(ny, nx).copy()
    if lens["shape"] == "circle":
        for y in range(ny):
            for x in range(nx):
                if (((x+.5)/nx-.5)*2)**2+(((y+.5)/ny-.5)*2)**2 > 1:
                    h[y, x] = 0
    if (nx < 1 or ny < 1 or not np.isfinite(h).all() or (h < 0).any()
            or not np.isfinite([width, height]).all() or min(width, height) <= 0):
        raise ValueError("Physical solid needs finite positive cell extents and nonnegative heights")
    faces, vertices, vertex_ids = [], [], {}
    def triangle(a, b, c):
        if len(faces) >= max_faces:
            raise ValueError("Physical solid exceeds the 64 MiB binary STL artifact limit; geometry was not decimated")
        indices = []
        for point in (a, b, c):
            key = tuple(float(v) for v in point)
            index = vertex_ids.get(key)
            if index is None:
                index = len(vertices)
                vertex_ids[key] = index
                vertices.append(key)
            indices.append(index)
        faces.append(indices)
    corner_heights = {}
    for iy in range(ny+1):
        for ix in range(nx+1):
            corner_heights[(round(ix*width/nx-width/2, 14), round(iy*height/ny-height/2, 14))] = sorted(
                {0., *(float(h[y, x]) for y in (iy-1, iy) for x in (ix-1, ix) if 0 <= x < nx and 0 <= y < ny)})
    def quad(a, b, c, d):
        corners = [a, b, c, d]
        polygon = []
        for start, end in zip(corners, corners[1:]+corners[:1]):
            polygon.append(start)
            if start[:2] == end[:2] and start[2] != end[2]:
                levels = corner_heights[(round(start[0], 14), round(start[1], 14))]
                levels = [z for z in levels if min(start[2], end[2]) < z < max(start[2], end[2])]
                if end[2] < start[2]:
                    levels.reverse()
                polygon.extend([start[0], start[1], z] for z in levels)
        if len(polygon) == 4:
            triangle(a, b, c)
            triangle(a, c, d)
        else:
            # Match every adjacent cell's vertex along a vertical edge. A fan
            # through the face interior keeps collinear boundary subdivisions
            # without degenerate triangles or STL T-junctions.
            center = np.mean(np.asarray(corners), axis=0).tolist()
            for start, end in zip(polygon, polygon[1:]+polygon[:1]):
                triangle(center, start, end)
    for y in range(ny):
        for x in range(nx):
            z = h[y, x]
            if z <= 0:
                continue
            x0, x1 = x*width/nx-width/2, (x+1)*width/nx-width/2
            y0, y1 = y*height/ny-height/2, (y+1)*height/ny-height/2
            quad([x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z])
            quad([x0,y1,0],[x1,y1,0],[x1,y0,0],[x0,y0,0])
            z0 = h[y,x-1] if x else 0
            if z > z0:
                quad([x0,y0,z0],[x0,y0,z],[x0,y1,z],[x0,y1,z0])
            z0 = h[y,x+1] if x+1 < nx else 0
            if z > z0:
                quad([x1,y1,z0],[x1,y1,z],[x1,y0,z],[x1,y0,z0])
            z0 = h[y-1,x] if y else 0
            if z > z0:
                quad([x1,y0,z0],[x1,y0,z],[x0,y0,z],[x0,y0,z0])
            z0 = h[y+1,x] if y+1 < ny else 0
            if z > z0:
                quad([x0,y1,z0],[x0,y1,z],[x1,y1,z],[x1,y1,z0])
    local = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.uint32).reshape(-1, 3)
    if lens.get("interaction") == "reflective":
        # The dielectric extends from the flat PEC plane (local z = 0) toward the
        # source (local -z); mirroring keeps the outward winding by reversal.
        local = local*np.array([1., 1., -1.])
        faces = faces[:, ::-1].copy()
    return transform_points(local, lens["transform"]), faces


def triangles(lens):
    """Compatibility view of the indexed exact solid boundary."""
    points, faces = indexed_mesh(lens)
    return points[faces]


def mesh_topology(faces, vertex_count):
    """Distinguish open edges from exact diagonal contacts in a column union."""
    if not len(faces):
        return {"boundary_edge_count": 0, "edge_contact_count": 0, "oriented_boundary_balanced": True,
                "closed_two_manifold_edges": True}
    left = faces[:, [0, 1, 2]].reshape(-1).astype(np.uint64)
    right = faces[:, [1, 2, 0]].reshape(-1).astype(np.uint64)
    codes = np.minimum(left, right)*vertex_count+np.maximum(left, right)
    _, inverse, count = np.unique(codes, return_inverse=True, return_counts=True)
    orientation = np.bincount(inverse, weights=np.where(left < right, 1, -1))
    return {"boundary_edge_count": int(np.count_nonzero(count == 1)),
            "edge_contact_count": int(np.count_nonzero(count > 2)),
            "oriented_boundary_balanced": bool(np.all(orientation == 0)),
            "closed_two_manifold_edges": bool(np.all(count == 2))}


def _write_binary_stl(path, vertices_m, faces):
    """Write bounded blocks; STL's float32 millimetres are not the SI authority."""
    if 84 + 50*len(faces) > MAX_GEOMETRY_BYTES:
        raise ValueError("Physical solid exceeds the 64 MiB STL artifact limit")
    record = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    maximum_coordinate_error_m = 0.0
    with path.open("wb") as handle:
        handle.write(b"MetaHz physical solid; world millimetres; geometry.npz holds exact SI float64".ljust(80, b" "))
        handle.write(struct.pack("<I", len(faces)))
        for start in range(0, len(faces), 8192):
            xyz = vertices_m[faces[start:start+8192]]*1000
            normal = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
            length = np.linalg.norm(normal, axis=1)
            if not np.isfinite(xyz).all() or not np.isfinite(length).all() or (length <= 0).any():
                raise ValueError("Physical solid contains a nonfinite or degenerate triangle")
            data = np.zeros(len(xyz), dtype=record)
            data["normal"] = normal/length[:, None]
            data["vertices"] = xyz
            rounded = data["vertices"].astype(float)
            if (np.linalg.norm(np.cross(rounded[:, 1]-rounded[:, 0],
                                       rounded[:, 2]-rounded[:, 0]), axis=1) <= 0).any():
                raise ValueError("STL float32 coordinates collapse a physical face; use the exact indexed SI geometry")
            maximum_coordinate_error_m = max(maximum_coordinate_error_m,
                                              float(np.max(np.abs(rounded-xyz)))/1000)
            handle.write(data.tobytes())
    return maximum_coordinate_error_m


def pec_backing_record(lens):
    """Flat PEC plane at the lens reference plane behind the dielectric; zero thickness assumption."""
    nx, ny = lens["grid_shape"]
    width, height = lens["size_m"]
    _, cells, _, _ = lens_grid(lens)
    ix, iy = cells % nx, cells // nx
    x0, x1 = float(ix.min())*width/nx-width/2, float(ix.max()+1)*width/nx-width/2
    y0, y1 = float(iy.min())*height/ny-height/2, float(iy.max()+1)*height/ny-height/2
    local = [[x0, y0, 0.], [x1, y0, 0.], [x1, y1, 0.], [x0, y1, 0.]]
    world = transform_points(local, lens["transform"])
    return {"lens_id": lens["id"], "plane": "lens local z = 0 (flat)", "material": "PEC (lossless perfect electric conductor assumption)",
            "thickness_m": 0.0, "thickness_assumption": "zero-thickness conductor; finite conductivity and plate thickness are not modeled",
            "dielectric_side": "lens local -z (toward the source)",
            "footprint_local_m": [row[:2] for row in local], "footprint_world_m": world.tolist(),
            "footprint_note": "bounding rectangle of the active cell union; a circular footprint is the union of its active cells",
            "active_cells": int(len(np.unique(cells)))}


def pixel_outlines(opaque):
    """Closed boundary loops of an opaque pixel union in grid-corner coordinates.

    Loops keep the opaque region on their left: outer boundaries run
    counter-clockwise and holes clockwise. Diagonally touching pixels stay in
    separate loops (a left turn is preferred at shared corners).
    """
    ny, nx = opaque.shape
    edges = {}
    def add(a, b):
        edges.setdefault(a, []).append(b)
    for y in range(ny):
        for x in range(nx):
            if not opaque[y, x]:
                continue
            if y == 0 or not opaque[y-1, x]:
                add((x, y), (x+1, y))
            if x == nx-1 or not opaque[y, x+1]:
                add((x+1, y), (x+1, y+1))
            if y == ny-1 or not opaque[y+1, x]:
                add((x+1, y+1), (x, y+1))
            if x == 0 or not opaque[y, x-1]:
                add((x, y+1), (x, y))
    loops = []
    while edges:
        start = next(iter(edges))
        loop, current, incoming = [start], start, None
        while True:
            options = edges[current]
            if incoming is None or len(options) == 1:
                following = options.pop(0)
            else:
                turn_in = (current[0]-incoming[0], current[1]-incoming[1])
                def cross(option, turn_in=turn_in, current=current):
                    turn_out = (option[0]-current[0], option[1]-current[1])
                    return turn_in[0]*turn_out[1]-turn_in[1]*turn_out[0]
                following = max(options, key=cross)
                options.remove(following)
            if not options:
                del edges[current]
            incoming, current = current, following
            if current == start:
                break
            loop.append(current)
        loops.append(loop)
    return loops


def zone_plate_pattern(lens, run_id, candidate_id):
    nx, ny = lens["grid_shape"]
    width, height = lens["size_m"]
    _, cells, _, _ = lens_grid(lens)
    active = np.zeros(nx*ny, dtype=bool)
    active[cells] = True
    mask = np.asarray(lens["mask"], dtype=int).reshape(ny, nx)
    opaque = (mask == 0) & active.reshape(ny, nx)
    polylines = []
    for index, loop in enumerate(pixel_outlines(opaque)):
        local = [[ix*width/nx-width/2, iy*height/ny-height/2] for ix, iy in loop]
        area = 0.5*sum(x0*y1-x1*y0 for (x0, y0), (x1, y1) in zip(local, local[1:]+local[:1]))
        world = transform_points([[x, y, 0.] for x, y in local], lens["transform"])
        polylines.append({"id": f"{lens['id']}-outline-{index}", "closed": True,
                          "orientation": "ccw_outer_opaque_boundary" if area > 0 else "cw_hole_open_inside_opaque",
                          "vertex_count": len(local), "vertices_local_m": [[float(x), float(y)] for x, y in local],
                          "vertices_world_m": world.tolist()})
    return {"schema": "metahz.lens-zone-plate-pattern/v1", "run_id": run_id, "candidate_id": candidate_id,
            "lens_id": lens["id"], "family": "metal_zone_plate", "interaction": lens["interaction"],
            "approximation": "thin-screen binary amplitude mask (Kirchhoff): zero-thickness PEC pixels opaque, open pixels t = 1; pixelated Fresnel zones from the actual incident phase and target at the reference frequency",
            "units": "m", "local_frame": "lens local XY at z = 0; world = rotation(Rx,Ry,Rz) local + position", "world_transform": lens["transform"],
            "grid_shape": lens["grid_shape"], "size_m": lens["size_m"], "cell_pitch_m": [width/nx, height/ny],
            "mask_row_major": [int(v) for v in lens["mask"]], "mask_convention": "1 open, 0 opaque PEC; inactive cells outside a circular footprint are open (bypass)",
            "open_cells": int(np.sum((mask.reshape(-1) == 1) & active)), "opaque_cells": int(np.sum(opaque)),
            "polylines": polylines,
            "note": "Polylines outline opaque pixel unions; no solid/STL is claimed for a zero-thickness screen."}


def _cell_rows(lens):
    nx, ny = lens["grid_shape"]
    width, height = lens["size_m"]
    _, cells, _, _ = lens_grid(lens)
    for cell in np.unique(cells):
        ix, iy = int(cell % nx), int(cell // nx)
        yield int(cell), ix, iy, (ix+.5)*width/nx-width/2, (iy+.5)*height/ny-height/2


def export_geometry(directory: Path, result):
    scene = result.get("evaluated_scene", result["scene"])
    lenses = result["candidate"]["lenses"]
    reference = scene["reference_frequency_Hz"]
    run_id, candidate_id = result["run_id"], result["candidate"]["id"]
    with (directory / "geometry.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id","lens_id","family","interaction","cell","x_world_m","y_world_m","z_world_m","thickness_m","phase_spec_rad",
                         "mask","infill_fraction","epsilon_r_eff","loss_tangent_eff","state_index","state_id"])
        for lens in lenses:
            points, indices, _, _ = lens_grid(lens)
            eps = effective_permittivity(lens["material"], lens["infill_fraction"]) if lens["family"] == "dielectric_grin" else None
            for point, cell in zip(points, indices):
                extra = ["", "", "", "", "", ""]
                if lens["family"] == "metal_zone_plate":
                    extra[0] = lens["mask"][cell]
                elif lens["family"] == "dielectric_grin":
                    extra[1:4] = [lens["infill_fraction"][cell], float(eps[cell].real), float(-eps[cell].imag/eps[cell].real)]
                elif lens["family"] == "transmitarray":
                    extra[4:6] = [lens["state_index"][cell], lens["cell_table"]["states"][lens["state_index"][cell]]["id"]]
                writer.writerow([candidate_id,lens["id"],lens["family"],lens["interaction"],int(cell),*point,lens["thickness_m"][cell],lens["phase_rad"][cell],*extra])
    with (directory / "weights.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["beam_id","frequency_Hz","aperture","element","x_m","y_m","z_m","weight_real","weight_imag","convention"])
        for record in result["records"]:
            for side in ("tx", "rx"):
                points = aperture_elements(scene[side])
                weights = record["weights"][side]
                for i, point in enumerate(points):
                    writer.writerow([record["beam_id"],record["frequency_Hz"],side,i,*point,weights["real"][i],weights["imag"][i],"reciprocal transmit equivalent; receive combiner conjugated"])
    physical = [(i, lens) for i, lens in enumerate(lenses) if lens["family"] in ("dielectric_thickness", "dielectric_grin")]
    # STL has no unit field: mm are explicit in the solid label and result metadata.
    if physical:
        vertices, faces, face_lenses = [], [], []
        vertex_count = face_count = 0
        for index, lens in physical:
            points, indices = indexed_mesh(lens, max_faces=MAX_STL_FACES-face_count)
            vertices.append(points)
            faces.append(indices+vertex_count)
            face_lenses.append(np.full(len(indices), index, dtype=np.uint32))
            vertex_count += len(points)
            face_count += len(indices)
        vertices = np.concatenate(vertices)
        faces = np.concatenate(faces)
        face_lenses = np.concatenate(face_lenses)
        if vertices.nbytes+faces.nbytes+face_lenses.nbytes > MAX_GEOMETRY_BYTES:
            raise ValueError("Expanded indexed solid exceeds the 64 MiB geometry artifact limit")
        backings = [pec_backing_record(lens) for _, lens in physical if lens["interaction"] == "reflective"]
        extra = {}
        if backings:
            extra["pec_backing_lens_index"] = np.asarray([index for index, lens in physical if lens["interaction"] == "reflective"], dtype=np.uint32)
            extra["pec_backing_footprint_world_m"] = np.asarray([record["footprint_world_m"] for record in backings], dtype=np.float64)
            extra["pec_backing_thickness_m"] = np.zeros(len(backings), dtype=np.float64)
        np.savez_compressed(directory/"geometry.npz", schema="metahz.lens-indexed-solid/v1",
                            run_id=run_id, candidate_id=candidate_id,
                            vertices_m=vertices, faces=faces, lens_index=face_lenses,
                            lens_ids=np.asarray([lens["id"] for lens in lenses]), units="m", frame="world", **extra)
        binary = bool(scene.get("distant_focus")) or len(faces) > 65536
        coordinate_error = None
        if binary:
            coordinate_error = _write_binary_stl(directory/"lens.stl", vertices, faces)
        else:
            with (directory / "lens.stl").open("w", encoding="ascii") as handle:
                handle.write("solid evaluated_lens_world_millimetres\n")
                for start in range(0, len(faces), 8192):
                    for face in vertices[faces[start:start+8192]]*1000:
                        normal = np.cross(face[1]-face[0], face[2]-face[0])
                        length = np.linalg.norm(normal)
                        if length == 0:
                            continue
                        normal /= length
                        handle.write(" facet normal " + " ".join(f"{v:.12g}" for v in normal) + "\n  outer loop\n")
                        for vertex in face:
                            handle.write("   vertex " + " ".join(f"{v:.12g}" for v in vertex) + "\n")
                        handle.write("  endloop\n endfacet\n")
                handle.write("endsolid evaluated_lens_world_millimetres\n")
        scopes = []
        for _, lens in physical:
            if lens["family"] == "dielectric_grin":
                scopes.append(f"{lens['id']}: uniform slab outer solid only; per-cell infill is in infill.csv and is not encoded by the STL")
            elif lens["interaction"] == "reflective":
                scopes.append(f"{lens['id']}: stepped dielectric facing the source (lens local -z) on a flat PEC backing recorded in geometry_export.pec_backing")
            else:
                scopes.append(f"{lens['id']}: exact evaluated union of stepped dielectric columns")
        result["geometry_export"] = {"artifact": "geometry.npz", "schema": "metahz.lens-indexed-solid/v1",
                                     "run_id": run_id, "candidate_id": candidate_id,
                                     "units": "m", "frame": "world", "vertex_count": len(vertices),
                                     "triangle_count": len(faces), "indexed_shared_vertices": True,
                                     "lens_index_semantics": "Per face; original candidate lens index into lens_ids",
                                     "geometry_precision": "float64", "geometry_decimated": False,
                                     "topology": mesh_topology(faces, len(vertices)),
                                     "topology_note": "Diagonal columns can touch along an edge; such exact union contacts are reported, not filled or removed.",
                                     "pec_backing": backings}
        result["fabrication_export"] = {"artifact": "lens.stl", "units": "mm", "frame": "world",
                                        "candidate_id": candidate_id,
                                        "run_id": run_id, "format": "binary" if binary else "ascii",
                                        "triangle_count": len(faces), "indexed_geometry": "geometry.npz",
                                        "maximum_stl_coordinate_rounding_m": coordinate_error,
                                        "scope": "; ".join(scopes)+"; printer/process qualification is separate."}
    zone_plates = [lens for lens in lenses if lens["family"] == "metal_zone_plate"]
    if zone_plates:
        patterns = [zone_plate_pattern(lens, run_id, candidate_id) for lens in zone_plates]
        yaml_io.write_yaml(directory/"pattern.yaml", {"schema": "metahz.lens-zone-plate-patterns/v1", "run_id": run_id,
                                                      "candidate_id": candidate_id, "patterns": patterns}, max_bytes=16*1024*1024)
        with (directory/"pattern.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["lens_id","polyline","orientation","vertex","x_local_mm","y_local_mm","x_world_m","y_world_m","z_world_m"])
            for pattern in patterns:
                for polyline in pattern["polylines"]:
                    for index, (local, world) in enumerate(zip(polyline["vertices_local_m"], polyline["vertices_world_m"])):
                        writer.writerow([pattern["lens_id"], polyline["id"], polyline["orientation"], index, local[0]*1000, local[1]*1000, *world])
        result["pattern_export"] = {"artifacts": ["pattern.yaml", "pattern.csv"], "run_id": run_id, "candidate_id": candidate_id,
                                    "lens_ids": [lens["id"] for lens in zone_plates],
                                    "polyline_count": sum(len(pattern["polylines"]) for pattern in patterns),
                                    "scope": "binary opaque-pixel outlines in lens-local mm and world m; no solid/STL for a zero-thickness screen"}
    grin = [lens for lens in lenses if lens["family"] == "dielectric_grin"]
    if grin:
        with (directory/"infill.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["lens_id","cell","ix","iy","x_local_m","y_local_m","infill_fraction","epsilon_r_eff","loss_tangent_eff","slab_thickness_m","mixing_model","mixing_model_status"])
            for lens in grin:
                eps = effective_permittivity(lens["material"], lens["infill_fraction"])
                model = lens["material"]["effective_permittivity"]
                for cell, ix, iy, x, y in _cell_rows(lens):
                    writer.writerow([lens["id"], cell, ix, iy, x, y, lens["infill_fraction"][cell], float(eps[cell].real),
                                     float(-eps[cell].imag/eps[cell].real), lens["slab_thickness_m"], model["model"], model["status"]])
        result["infill_export"] = {"artifact": "infill.csv", "run_id": run_id, "candidate_id": candidate_id,
                                   "lens_ids": [lens["id"] for lens in grin],
                                   "model": {lens["id"]: {"mixing_model": lens["material"]["effective_permittivity"]["model"],
                                                         "status": lens["material"]["effective_permittivity"]["status"]} for lens in grin},
                                   "scope": "per-cell infill fraction and user-declared effective permittivity; not a measured infill characterization"}
    arrays = [lens for lens in lenses if lens["family"] == "transmitarray"]
    if arrays:
        with (directory/"cell-states.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["lens_id","cell","ix","iy","x_local_m","y_local_m","state_index","state_id","required_phase_rad",
                             "realized_phase_rad_at_reference","realized_amplitude_at_reference","phase_error_rad_after_piston","table_id","table_status"])
            for lens in arrays:
                table = lens["cell_table"]
                _, cells, _, _ = lens_grid(lens)
                response = unit_cell_transmission(table, lens["state_index"], reference)
                desired = np.asarray(lens["phase_rad"], dtype=float)
                errors = np.angle(response*np.exp(-1j*desired))
                piston = np.angle(np.mean(np.exp(1j*errors[np.unique(cells)])))
                errors = np.angle(np.exp(1j*(errors-piston)))
                for cell, ix, iy, x, y in _cell_rows(lens):
                    state = lens["state_index"][cell]
                    writer.writerow([lens["id"], cell, ix, iy, x, y, state, table["states"][state]["id"], desired[cell],
                                     float(np.angle(response[cell])), float(np.abs(response[cell])), float(errors[cell]), table["id"], table["status"]])
        yaml_io.write_yaml(directory/"unit-cell-table.yaml", {"schema": "metahz.lens-unit-cell-tables/v1", "run_id": run_id, "candidate_id": candidate_id,
                                                              "tables": {lens["id"]: lens["cell_table"] for lens in arrays}}, max_bytes=16*1024*1024)
        result["state_map_export"] = {"artifacts": ["cell-states.csv", "unit-cell-table.yaml"], "run_id": run_id, "candidate_id": candidate_id,
                                      "lens_ids": [lens["id"] for lens in arrays],
                                      "qualification": {lens["id"]: lens["cell_table"]["status"] for lens in arrays},
                                      "scope": "per-cell characterized state selection; the qualification label is the table's declared status and is not verified by this evaluator"}
