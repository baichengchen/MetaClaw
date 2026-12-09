"""Triangle meshes -> Cartesian grid occupancy, boxes, fill fractions and edge lengths.

Kernel-independent: the input is closed triangle meshes in millimetres plus the part
records of a geometry manifest.  Needs numpy.

Grid
    x and y: uniform cells of `cell_mm`, node i at exactly i * cell_mm.
    z: graded.  The low and high z face of every part at least `sheet_threshold_mm` thick is
    a grid plane; each interval between planes is split into equal cells no larger than
    `cell_mm`.  A plane closer than `min_cell_mm` to an accepted plane is merged into it
    and the shift is reported.
Inside rule
    Cell-centre sampling.  A ray along +z is cast through the mesh in every (x, y) column;
    its sorted crossings are paired (entry, exit); a cell is inside when its centre lies in
    a pair.  Sample points are moved by (1e-6, 1.37e-6) cell so a centre never lies exactly
    on a triangle edge.  Columns with an odd crossing count are counted and left empty.
Thin parts
    A conductor thinner than `sheet_threshold_mm` along z becomes a zero-thickness sheet on
    the grid plane nearest its mid-plane; a column belongs to it when the z ray crosses it.
Conformal data (optional)
    Per conductor: the volume fraction of every cell (`fill`) and, for every grid edge, the
    fraction of its length inside the closed solid (`edge_x`, `edge_y`, `edge_z`).  For a
    sheet: the area fraction of every plane cell and the in-plane edge fractions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SHIFT = (1e-6, 1.37e-6)
_CYCLE = {0: (1, 2), 1: (2, 0), 2: (0, 1)}  # ray axis -> the two transverse axes (u, v)


def ray_crossings(points, triangles, axis, u, v):
    """Crossings of rays along `axis` at the tensor points (u[a], v[b]).

    Returns (column, t) sorted by column then t, where column = a * len(v) + b and t is the
    coordinate along `axis`.  u and v are increasing 1D arrays of the transverse coordinates
    in the cyclic order of `_CYCLE`.
    """
    ua, va = _CYCLE[axis]
    tri = points[triangles]
    columns, values = [], []
    nv = len(v)
    for a, b, c in tri:
        det = (b[ua] - a[ua]) * (c[va] - a[va]) - (c[ua] - a[ua]) * (b[va] - a[va])
        if abs(det) < 1e-14:
            continue
        lo_u, hi_u = min(a[ua], b[ua], c[ua]), max(a[ua], b[ua], c[ua])
        lo_v, hi_v = min(a[va], b[va], c[va]), max(a[va], b[va], c[va])
        i0, i1 = np.searchsorted(u, lo_u, "left"), np.searchsorted(u, hi_u, "right")
        j0, j1 = np.searchsorted(v, lo_v, "left"), np.searchsorted(v, hi_v, "right")
        if i0 >= i1 or j0 >= j1:
            continue
        pu, pv = np.meshgrid(u[i0:i1], v[j0:j1], indexing="ij")
        s = ((pu - a[ua]) * (c[va] - a[va]) - (c[ua] - a[ua]) * (pv - a[va])) / det
        r = ((b[ua] - a[ua]) * (pv - a[va]) - (pu - a[ua]) * (b[va] - a[va])) / det
        hit = (s >= 0) & (r >= 0) & (s + r <= 1)
        if hit.any():
            ii, jj = np.nonzero(hit)
            columns.append((ii + i0) * nv + (jj + j0))
            values.append(a[axis] + s[hit] * (b[axis] - a[axis]) + r[hit] * (c[axis] - a[axis]))
    if not columns:
        return np.zeros(0, np.int64), np.zeros(0)
    columns, values = np.concatenate(columns).astype(np.int64), np.concatenate(values)
    order = np.lexsort((values, columns))
    return columns[order], values[order]


def _even_columns(columns, values, count):
    """Drop columns with an odd number of crossings; return (columns, values, rank, odd count)."""
    if len(columns) == 0:
        return columns, values, np.zeros(0, np.int64), 0
    per_column = np.bincount(columns, minlength=count)
    keep = per_column[columns] % 2 == 0
    odd = int(np.count_nonzero(per_column % 2))
    columns, values = columns[keep], values[keep]
    starts = np.r_[0, np.flatnonzero(columns[1:] != columns[:-1]) + 1] if len(columns) else np.zeros(0, np.int64)
    first = np.zeros(len(columns), np.int64)
    first[starts] = starts
    rank = np.arange(len(columns)) - np.maximum.accumulate(first)
    return columns, values, rank, odd


def inside_mask(columns, values, count, centres):
    """[count, len(centres)] bool: centre inside (odd number of crossings below it)."""
    columns, values, _, odd = _even_columns(columns, values, count)
    toggle = np.zeros((count, len(centres) + 1), np.int32)
    np.add.at(toggle, (columns, np.searchsorted(centres, values, "left")), 1)
    return (np.cumsum(toggle[:, :-1], axis=1) % 2).astype(bool), odd


def inside_length(columns, values, count, nodes):
    """[count, len(nodes)] float: length of the ray inside the solid below each node."""
    columns, values, rank, _ = _even_columns(columns, values, count)
    sign = np.where(rank % 2 == 1, 1.0, -1.0)  # exits add, entries subtract
    index = np.searchsorted(nodes, values, "left")
    moment = np.zeros((count, len(nodes) + 1))
    weight = np.zeros((count, len(nodes) + 1))
    np.add.at(moment, (columns, index), sign * values)
    np.add.at(weight, (columns, index), sign)
    return np.cumsum(moment[:, :-1], axis=1) - nodes[None, :] * np.cumsum(weight[:, :-1], axis=1)


def hit_columns(columns, count):
    """[count] bool: the ray crosses the solid (an even, non-zero number of crossings)."""
    per_column = np.bincount(columns, minlength=count) if len(columns) else np.zeros(count, np.int64)
    return (per_column > 0) & (per_column % 2 == 0), int(np.count_nonzero(per_column % 2))


def rectangles(mask):
    """Greedy cover of a 2D boolean mask by disjoint rectangles (i0, i1, j0, j1), half-open."""
    mask = mask.copy()
    out = []
    nx, ny = mask.shape
    for i, j in np.argwhere(mask):
        if not mask[i, j]:
            continue
        j1 = j
        while j1 < ny and mask[i, j1]:
            j1 += 1
        i1 = i + 1
        while i1 < nx and mask[i1, j:j1].all():
            i1 += 1
        mask[i:i1, j:j1] = False
        out.append((int(i), int(i1), int(j), int(j1)))
    return out


def boxes(grid):
    """Disjoint boxes (i0, i1, j0, j1, k0, k1) covering a 3D mask; equal rectangles merge along z."""
    open_boxes, out = {}, []
    for k in range(grid.shape[2] + 1):
        current = set(rectangles(grid[:, :, k])) if k < grid.shape[2] and grid[:, :, k].any() else set()
        for rect in list(open_boxes):
            if rect not in current:
                out.append((*rect, open_boxes.pop(rect), k))
        for rect in current:
            open_boxes.setdefault(rect, k)
    return sorted(out, key=lambda b: (b[4], b[0], b[2]))


@dataclass
class VoxelPart:
    id: str
    role: str
    material: str
    kind: str                       # "solid" or "sheet"
    mask: np.ndarray                # [nx, ny, nz] for a solid, [nx, ny] for a sheet
    plane: int | None = None        # z node index of a sheet
    thickness_mm: float | None = None
    odd_columns: int = 0
    volume_mm3: float = 0.0
    reference_volume_mm3: float | None = None
    conformal: dict = field(default_factory=dict)


@dataclass
class VoxelModel:
    cell_mm: float
    x: np.ndarray                   # node coordinates of the geometry window, mm
    y: np.ndarray
    z: np.ndarray
    parts: list
    materials: dict
    plane_shifts: list

    def part(self, part_id: str) -> VoxelPart:
        return next(p for p in self.parts if p.id == part_id)

    def report(self) -> list[dict]:
        rows = []
        for p in self.parts:
            row = {"id": p.id, "role": p.role, "kind": p.kind, "cells": int(p.mask.sum()),
                   "odd_crossing_columns": p.odd_columns, "voxel_volume_mm3": p.volume_mm3,
                   "reference_volume_mm3": p.reference_volume_mm3}
            if p.reference_volume_mm3:
                row["volume_relative_error"] = (p.volume_mm3 - p.reference_volume_mm3) / p.reference_volume_mm3
            if p.kind == "sheet":
                row.update(plane_z_mm=float(self.z[p.plane]), thickness_mm=p.thickness_mm)
            if p.conformal:
                row["conformal_volume_mm3"] = p.conformal["volume_mm3"]
                if p.reference_volume_mm3:
                    row["conformal_volume_relative_error"] = (
                        (p.conformal["volume_mm3"] - p.reference_volume_mm3) / p.reference_volume_mm3)
            rows.append(row)
        return rows


def _uniform_nodes(low, high, cell):
    first, last = int(np.floor(low / cell + 1e-9)), int(np.ceil(high / cell - 1e-9))
    return np.array([n * cell for n in range(first, max(last, first + 1) + 1)])


def _graded_nodes(planes, cell, min_cell):
    accepted, shifts = [], []
    for plane in sorted(planes):
        if accepted and plane - accepted[-1] < min_cell:
            if plane - accepted[-1] > 1e-9:
                shifts.append({"plane_mm": float(plane), "merged_into_mm": float(accepted[-1])})
            continue
        accepted.append(float(plane))
    nodes = [accepted[0]]
    for low, high in zip(accepted, accepted[1:]):
        count = max(int(np.ceil((high - low) / cell - 1e-9)), 1)
        nodes.extend(low + (high - low) * (n / count) for n in range(1, count))
        nodes.append(high)
    return np.array(nodes), shifts


def voxelize(parts, meshes, *, cell_mm, materials=None, sheet_threshold_mm=None, min_cell_mm=None,
             conformal=False, subsamples=4):
    """Classify every part on one grid.

    parts: manifest part records (id, role, material, volume_mm3); meshes: matching
    (points [n,3], triangles [m,3]) pairs in mm.  Conductors claim cells first; dielectric
    cells already claimed are dropped so that dielectrics never overlap anything.
    """
    cell = float(cell_mm)
    sheet_threshold = cell if sheet_threshold_mm is None else float(sheet_threshold_mm)
    min_cell = cell / 4 if min_cell_mm is None else float(min_cell_mm)
    entries = []
    for record, (points, triangles) in zip(parts, meshes):
        points = np.asarray(points, np.float64)
        # Mesh points are single precision; extents are rounded to 1e-6 mm (and taken from the
        # kernel's double-precision bounds when the manifest has them) so that 0.8 stays 0.8.
        bounds = record.get("bounds_mm") or [points.min(0), points.max(0)]
        entries.append({"record": record, "points": points, "triangles": np.asarray(triangles, np.int64),
                        "min": np.round(np.asarray(bounds[0], np.float64), 6),
                        "max": np.round(np.asarray(bounds[1], np.float64), 6)})
    low = np.min([e["min"] for e in entries], axis=0)
    high = np.max([e["max"] for e in entries], axis=0)
    x, y = _uniform_nodes(low[0], high[0], cell), _uniform_nodes(low[1], high[1], cell)
    thick = [e for e in entries if e["max"][2] - e["min"][2] >= sheet_threshold]
    planes = [v for e in thick for v in (e["min"][2], e["max"][2])] or [low[2], high[2]]
    z, shifts = _graded_nodes(planes, cell, min_cell)
    if len(z) < 2:
        z = np.array([z[0], z[0] + cell])
    xc, yc, zc = ((a[:-1] + a[1:]) / 2 for a in (x, y, z))
    nx, ny, nz = len(xc), len(yc), len(zc)
    sx, sy = SHIFT[0] * cell, SHIFT[1] * cell

    claimed = np.zeros((nx, ny, nz), bool)
    result = []
    for entry in sorted(entries, key=lambda e: e["record"]["role"] != "conductor"):
        record, points, triangles = entry["record"], entry["points"], entry["triangles"]
        thickness = float(entry["max"][2] - entry["min"][2])
        columns, values = ray_crossings(points, triangles, 2, xc + sx, yc + sy)
        reference = record.get("volume_mm3")
        if thickness < sheet_threshold and record["role"] == "conductor":
            hit, odd = hit_columns(columns, nx * ny)
            mask = hit.reshape(nx, ny)
            plane = int(np.argmin(np.abs(z - (entry["min"][2] + entry["max"][2]) / 2)))
            area = float((mask * np.outer(np.diff(x), np.diff(y))).sum())
            part = VoxelPart(record["id"], record["role"], record["material"], "sheet", mask, plane, thickness,
                             odd, area * thickness, reference)
        else:
            inside, odd = inside_mask(columns, values, nx * ny, zc)
            mask = inside.reshape(nx, ny, nz)
            if record["role"] == "dielectric":
                mask &= ~claimed
            claimed |= mask
            volume = float((mask * np.diff(x)[:, None, None] * np.diff(y)[None, :, None] * np.diff(z)[None, None, :]).sum())
            part = VoxelPart(record["id"], record["role"], record["material"], "solid", mask, None, None,
                             odd, volume, reference)
        if conformal and record["role"] == "conductor":
            part.conformal = _conformal(part, points, triangles, x, y, z, cell, subsamples,
                                        float(entry["min"][2] + entry["max"][2]) / 2)
        result.append(part)
    order = {record["id"]: index for index, record in enumerate(parts)}
    result.sort(key=lambda p: order[p.id])
    return VoxelModel(cell, x, y, z, result, dict(materials or {}), shifts)


def _closed_edge_fraction(points, triangles, axis, u_nodes, v_nodes, t_nodes, cell):
    """Fraction of each grid edge along `axis` inside the closed solid.

    The ray through a node line is evaluated at the four positions (+-d1, +-d2) around it and
    the largest inside length is kept, so an edge lying in the surface counts as inside.
    Returns [len(u_nodes), len(v_nodes), len(t_nodes) - 1].
    """
    # Unequal offsets: equal ones would put the ray on the diagonal shared by the two
    # triangles of an axis-aligned face and count that face twice.
    d1, d2 = SHIFT[0] * cell, SHIFT[1] * cell
    best = None
    for du in (-d1, d1):
        for dv in (-d2, d2):
            columns, values = ray_crossings(points, triangles, axis, u_nodes + du, v_nodes + dv)
            length = inside_length(columns, values, len(u_nodes) * len(v_nodes), t_nodes)
            segment = np.diff(length, axis=1)
            best = segment if best is None else np.maximum(best, segment)
    fraction = np.clip(best / np.diff(t_nodes)[None, :], 0.0, 1.0)
    return fraction.reshape(len(u_nodes), len(v_nodes), len(t_nodes) - 1)


def _conformal(part, points, triangles, x, y, z, cell, subsamples, mid_z):
    """Fill fractions and edge fractions for one conductor (see the module docstring)."""
    nx, ny, nz = len(x) - 1, len(y) - 1, len(z) - 1
    dx, dy = np.diff(x), np.diff(y)
    offsets = (np.arange(subsamples) + 0.5) / subsamples
    if part.kind == "sheet":
        fill = np.zeros((nx, ny))
        for ou in offsets:
            for ov in offsets:
                columns, _ = ray_crossings(points, triangles, 2, x[:-1] + ou * dx + SHIFT[0] * cell,
                                           y[:-1] + ov * dy + SHIFT[1] * cell)
                fill += hit_columns(columns, nx * ny)[0].reshape(nx, ny)
        fill /= subsamples ** 2
        level = np.array([mid_z])
        d = SHIFT[1] * cell
        # x-directed edges: rays along x at (y node, mid plane); cyclic transverse order is (y, z).
        edge_x = np.maximum(*[
            np.diff(inside_length(*ray_crossings(points, triangles, 0, y + s, level), len(y), x), axis=1)
            for s in (-d, d)]) / dx[None, :]
        # y-directed edges: rays along y at (mid plane, x node); cyclic transverse order is (z, x).
        edge_y = np.maximum(*[
            np.diff(inside_length(*ray_crossings(points, triangles, 1, level, x + s), len(x), y), axis=1)
            for s in (-d, d)]) / dy[None, :]
        area = float((fill * np.outer(dx, dy)).sum())
        return {"kind": "sheet", "plane": part.plane, "sheet_fill": fill.astype(np.float32),
                "sheet_edge_x": np.clip(edge_x.T, 0, 1).astype(np.float32),      # [nx, ny + 1]
                "sheet_edge_y": np.clip(edge_y, 0, 1).astype(np.float32),        # [nx + 1, ny]
                "area_mm2": area, "volume_mm3": area * part.thickness_mm}
    fill = np.zeros((nx, ny, nz))
    for ou in offsets:
        for ov in offsets:
            columns, values = ray_crossings(points, triangles, 2, x[:-1] + ou * dx + SHIFT[0] * cell,
                                            y[:-1] + ov * dy + SHIFT[1] * cell)
            length = inside_length(columns, values, nx * ny, z)
            fill += (np.diff(length, axis=1) / np.diff(z)[None, :]).reshape(nx, ny, nz)
    fill = np.clip(fill / subsamples ** 2, 0.0, 1.0)
    volume = float((fill * dx[:, None, None] * dy[None, :, None] * np.diff(z)[None, None, :]).sum())
    edge_z = _closed_edge_fraction(points, triangles, 2, x, y, z, cell)                              # [nx+1, ny+1, nz]
    edge_x = _closed_edge_fraction(points, triangles, 0, y, z, x, cell).transpose(2, 0, 1)           # [nx, ny+1, nz+1]
    edge_y = _closed_edge_fraction(points, triangles, 1, z, x, y, cell).transpose(1, 2, 0)           # [nx+1, ny, nz+1]
    return {"kind": "solid", "fill": fill.astype(np.float32), "edge_x": edge_x.astype(np.float32),
            "edge_y": edge_y.astype(np.float32), "edge_z": edge_z.astype(np.float32), "volume_mm3": volume}


def save_conformal(model: VoxelModel, path) -> dict:
    """Write every conductor's conformal arrays to one .npz and return its index.

    Keys: x_nodes_mm, y_nodes_mm, z_nodes_mm and, per conductor id, `<id>__fill`,
    `<id>__edge_x`, `<id>__edge_y`, `<id>__edge_z` (solids) or `<id>__sheet_fill`,
    `<id>__sheet_edge_x`, `<id>__sheet_edge_y` (sheets; the plane index is in the index).
    """
    arrays = {"x_nodes_mm": model.x, "y_nodes_mm": model.y, "z_nodes_mm": model.z}
    index = {"schema": "metaclaw.brep-conformal-cells/1", "units": "mm", "cell_mm": model.cell_mm,
             "cells_xyz": [len(model.x) - 1, len(model.y) - 1, len(model.z) - 1], "conductors": []}
    for part in model.parts:
        if not part.conformal:
            continue
        entry = {"id": part.id, "kind": part.conformal["kind"], "arrays": []}
        for key, value in part.conformal.items():
            if isinstance(value, np.ndarray):
                arrays[f"{part.id}__{key}"] = value
                partial = int(np.count_nonzero((value > 1e-6) & (value < 1 - 1e-6)))
                entry["arrays"].append({"key": f"{part.id}__{key}", "shape": list(value.shape), "partial": partial,
                                        "full": int(np.count_nonzero(value >= 1 - 1e-6))})
        if part.kind == "sheet":
            entry["plane_index"], entry["plane_z_mm"] = part.plane, float(model.z[part.plane])
            entry["thickness_mm"] = part.thickness_mm
        entry["volume_mm3"] = part.conformal["volume_mm3"]
        index["conductors"].append(entry)
    np.savez_compressed(str(path), **arrays)
    return index
