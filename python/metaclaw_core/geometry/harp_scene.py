"""VoxelModel -> HARP `metaclaw.antenna-scene/1` request.

Emits what `rust/metaclaw-harp/src/scene/parse.rs` admits: PEC conductors as axis-aligned
`solid` boxes and zero-thickness `sheet` rectangles, dielectrics as non-overlapping boxes
with a material, one 50 ohm lumped port, a strictly increasing node list per axis and an
open boundary.  Lengths leave here in metres.  Every bound is read from the emitted axis
arrays, so it matches a grid node exactly.

This module produces a scene description only.  It does not run HARP, and an admitted
scene is not a solved or validated result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .voxel import VoxelModel, boxes, rectangles

SCENE_SCHEMA = "metaclaw.antenna-scene/1"
MAX_BOXES = 4096  # conductors and dielectrics each, outside HARP's board-layout route


class SceneError(ValueError):
    """The voxel model cannot be expressed as a HARP scene."""


@dataclass
class LumpedPort:
    """50 ohm lumped port along one axis between two conductor parts.

    `start_mm` lies in or on `positive_part`, `end_mm` in or on `negative_part`; both are
    snapped to grid nodes and the line is trimmed to the facing conductor surfaces.
    """
    positive_part: str
    negative_part: str
    start_mm: tuple
    end_mm: tuple
    id: str = "P1"
    width_cells: int = 1


def _axes(model: VoxelModel, pad_cells: int, pml_cells: int):
    margin, out = pad_cells + pml_cells, []
    for nodes in (model.x, model.y, model.z):
        before = [nodes[0] - model.cell_mm * n for n in range(margin, 0, -1)]
        after = [nodes[-1] + model.cell_mm * n for n in range(1, margin + 1)]
        out.append([float(v) * 1e-3 for v in [*before, *nodes, *after]])
    return out, margin


def _edge_occupied(part, axis, index, node):
    """True when the grid edge starting at node `index` along `axis` touches the part."""
    nx, ny = part.mask.shape[:2]
    if part.kind == "sheet":
        if axis == 2:
            return False
        if node[2] != part.plane:
            return False
        cells = [(index, node[1] - 1), (index, node[1])] if axis == 0 else [(node[0] - 1, index), (node[0], index)]
        return any(0 <= i < nx and 0 <= j < ny and part.mask[i, j] for i, j in cells)
    nz = part.mask.shape[2]
    others = [a for a in range(3) if a != axis]
    for da in (-1, 0):
        for db in (-1, 0):
            cell = [0, 0, 0]
            cell[axis], cell[others[0]], cell[others[1]] = index, node[others[0]] + da, node[others[1]] + db
            if 0 <= cell[0] < nx and 0 <= cell[1] < ny and 0 <= cell[2] < nz and part.mask[tuple(cell)]:
                return True
    return False


def _node_on_part(part, node):
    """True when the grid node lies in or on the part."""
    nx, ny = part.mask.shape[:2]
    cells_xy = [(node[0] + a, node[1] + b) for a in (-1, 0) for b in (-1, 0)]
    if part.kind == "sheet":
        return node[2] == part.plane and any(0 <= i < nx and 0 <= j < ny and part.mask[i, j] for i, j in cells_xy)
    nz = part.mask.shape[2]
    return any(0 <= i < nx and 0 <= j < ny and 0 <= k < nz and part.mask[i, j, k]
               for i, j in cells_xy for k in (node[2] - 1, node[2]))


def _port(model: VoxelModel, port: LumpedPort, conductors: list, node_m):
    grids = (model.x, model.y, model.z)
    start = [int(np.argmin(np.abs(g - v))) for g, v in zip(grids, port.start_mm)]
    end = [int(np.argmin(np.abs(g - v))) for g, v in zip(grids, port.end_mm)]
    moving = [a for a in range(3) if start[a] != end[a]]
    if len(moving) != 1:
        raise SceneError("a lumped port must run along exactly one grid axis")
    axis = moving[0]
    positive, negative = model.part(port.positive_part), model.part(port.negative_part)
    step = 1 if end[axis] > start[axis] else -1
    a, b = start[axis], end[axis]

    def segment(first):  # edge index of the segment that leaves node `first` in the travel direction
        return first if step > 0 else first - 1

    def at(index):
        node = list(start)
        node[axis] = index
        return node

    while a != b and _edge_occupied(positive, axis, segment(a), start):
        a += step
    while b != a and _edge_occupied(negative, axis, segment(b - step), start):
        b -= step
    if a == b:
        raise SceneError("the port line has no gap between its two conductors")
    if not _node_on_part(positive, at(a)) or not _node_on_part(negative, at(b)):
        raise SceneError("a port end does not touch its conductor on the grid")
    conducting = [p for p in model.parts if p.role == "conductor"]
    for index in range(min(a, b), max(a, b)):
        if any(_edge_occupied(p, axis, index, start) for p in conducting):
            raise SceneError("a conductor crosses the port gap")

    high, low = [node_m(k, n) for k, n in enumerate(at(a))], [node_m(k, n) for k, n in enumerate(at(b))]
    spread, flat = [k for k in range(3) if k != axis]  # the aperture widens along `spread`
    bounds = [0.0] * 6
    bounds[2 * axis], bounds[2 * axis + 1] = min(high[axis], low[axis]), max(high[axis], low[axis])
    bounds[2 * spread] = node_m(spread, start[spread] - port.width_cells)
    bounds[2 * spread + 1] = node_m(spread, start[spread] + port.width_cells)
    bounds[2 * flat] = bounds[2 * flat + 1] = high[flat]

    def holders(point, part_id):
        return [c["id"] for c in conductors if c["_part"] == part_id and all(
            c["bounds_m"][2 * k] - 1e-12 <= point[k] <= c["bounds_m"][2 * k + 1] + 1e-12 for k in range(3))][:64]

    positive_ids, negative_ids = holders(high, positive.id), holders(low, negative.id)
    if not positive_ids or not negative_ids:
        raise SceneError("no conductor box contains a port terminal")
    return {"id": port.id, "type": "lumped", "reference_ohm": 50.0,
            "positive_conductor_ids": positive_ids, "negative_conductor_ids": negative_ids,
            "sheet_bounds_m": bounds, "integration_line_m": [high, low], "deembed_m": 0.0,
            "representation": "uniform_current_profile_v1"}


def harp_request(model: VoxelModel, *, scene_id: str, name: str, frequencies_hz, port: LumpedPort,
                 targets=None, pad_cells: int = 8, pml_cells: int = 8, duration_ns: float = 2.0,
                 provenance: dict | None = None) -> dict:
    """Return {"scene", "candidate", "settings"} for the HARP scene workers."""
    axes, margin = _axes(model, pad_cells, pml_cells)

    def node_m(axis, index):
        return axes[axis][index + margin]

    conductors, dielectrics, materials = [], [], {}
    for part in model.parts:
        if part.kind == "sheet":
            z = node_m(2, part.plane)
            for n, (a, b, c, d) in enumerate(rectangles(part.mask)):
                conductors.append({"id": f"{part.id}_{n}", "kind": "sheet", "role": "fixed", "_part": part.id,
                                   "bounds_m": [node_m(0, a), node_m(0, b), node_m(1, c), node_m(1, d), z, z]})
            continue
        for n, (a, b, c, d, e, f) in enumerate(boxes(part.mask)):
            bounds = [node_m(0, a), node_m(0, b), node_m(1, c), node_m(1, d), node_m(2, e), node_m(2, f)]
            if part.role == "conductor":
                conductors.append({"id": f"{part.id}_{n}", "kind": "solid", "role": "fixed", "_part": part.id,
                                   "bounds_m": bounds})
            else:
                record = model.materials.get(part.material)
                if record is None:
                    raise SceneError(f"dielectric {part.id} has no material record")
                loss = ({"kind": "conductivity", "sigma_s_m": record["conductivity_s_m"]}
                        if "conductivity_s_m" in record
                        else {"kind": "loss_tangent", "tan_delta": record.get("loss_tangent", 0.0)})
                materials[part.material] = {"id": part.material, "epsilon_r": record["epsilon_r"],
                                            "mu_r": record.get("mu_r", 1.0), "loss": loss}
                dielectrics.append({"id": f"{part.id}_{n}", "material_id": part.material, "bounds_m": bounds})
    if len(conductors) < 2:
        raise SceneError("HARP needs at least two conductor boxes")
    if len(conductors) > MAX_BOXES or len(dielectrics) > MAX_BOXES:
        raise SceneError(f"{len(conductors)} conductor and {len(dielectrics)} dielectric boxes exceed "
                         f"HARP's {MAX_BOXES} per kind; use a larger cell")
    frequencies = [float(f) for f in frequencies_hz]
    port_record = _port(model, port, conductors, node_m)
    for conductor in conductors:
        del conductor["_part"]
    scene = {
        "schema": SCENE_SCHEMA, "id": scene_id, "revision": 0, "name": name, "units": "m",
        "provenance": {"compiler": "metaclaw_core.geometry.harp_scene", "cell_mm": model.cell_mm,
                       **(provenance or {})},
        "materials": list(materials.values()), "dielectrics": dielectrics, "conductors": conductors,
        "initial_conductor_ids": [], "ports": [port_record], "frequencies_hz": frequencies,
        "targets": targets or [{"id": "band", "start_hz": frequencies[0], "stop_hz": frequencies[-1],
                                "max_s11_db": -1.0, "weight": 1.0}],
        "mesh": {"axes_m": {"x": axes[0], "y": axes[1], "z": axes[2]}, "pml_cells": pml_cells},
        "boundary": {"type": "open", "padding_m": pad_cells * model.cell_mm * 1e-3},
    }
    return {"scene": scene, "candidate": {"id": "initial", "conductor_ids": []},
            "settings": {"duration_ns": duration_ns}}
