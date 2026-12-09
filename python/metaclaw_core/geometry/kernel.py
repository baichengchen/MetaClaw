"""USD BRep kernel side: build a `BrepModel`, measure, tessellate, write USD.

Import this module only in an interpreter that has `usd_brep` (CPython 3.12).  Other
interpreters reach it through `metaclaw_core.geometry.service`, which starts
`python -m metaclaw_core.geometry.worker` in the geometry interpreter.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Mapping

import numpy as np
import usd_brep as sm

from .model import BrepModel, check_shape

MANIFEST_SCHEMA = "metaclaw.brep-manifest/1"


class KernelError(RuntimeError):
    """The kernel could not build a part or produced an invalid solid."""


def _rotate_to(target, direction):
    """Rotate a solid built along +z so that its axis points along `direction` (unit)."""
    dz = max(-1.0, min(1.0, direction[2]))
    if dz > 1.0 - 1e-12:
        return target
    if dz < -1.0 + 1e-12:
        return sm.rotate(target, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 180.0)
    axis = (-direction[1], direction[0], 0.0)  # z cross direction
    return sm.rotate(target, (0.0, 0.0, 0.0), axis, math.degrees(math.acos(dz)))


def _cylinder_between(start, end, radius):
    delta = [e - s for s, e in zip(start, end)]
    length = math.sqrt(sum(v * v for v in delta))
    if length <= 0:
        raise KernelError("wire segment of zero length")
    solid = sm.create_cylinder((0.0, 0.0, 0.0), radius, length)
    solid = _rotate_to(solid, [v / length for v in delta])
    return sm.translate(solid, tuple(start))


def _unit(vector):
    length = math.sqrt(sum(v * v for v in vector))
    if length <= 0:
        raise KernelError("zero-length direction")
    return [v / length for v in vector]


def _half_space(point, inward, size):
    """Large box whose face through `point` has the inward normal `inward`."""
    solid = sm.create_box((-size, -size, 0.0), 2 * size, 2 * size, 2 * size)
    return sm.translate(_rotate_to(solid, inward), tuple(point))


def _wire(points, radius):
    """Round wire with mitred bends.

    Each segment is a cylinder extended past its interior ends and cut by the plane that
    bisects the bend, so neighbours meet on one shared elliptical face.  (Cylinders joined
    by spheres are tangent along circles; the kernel returned a wrong union for those.)
    """
    directions = [_unit([b[i] - a[i] for i in range(3)]) for a, b in zip(points, points[1:])]
    pieces, length = [], 0.0
    for k, (a, b) in enumerate(zip(points, points[1:])):
        d, start, end, cuts = directions[k], list(a), list(b), []
        span = math.dist(a, b)
        length += span
        for joint, other, sign in ((a, directions[k - 1] if k > 0 else None, 1.0),
                                   (b, directions[k + 1] if k < len(directions) - 1 else None, -1.0)):
            if other is None:
                continue
            cosine = sum(x * y for x, y in zip(d, other))
            if cosine < -0.95:
                raise KernelError("wire bend sharper than about 160 degrees")
            extension = radius * math.sqrt(max(1.0 - cosine, 0.0) / (1.0 + cosine))
            if sign > 0:
                start = [a[i] - d[i] * extension for i in range(3)]
            else:
                end = [b[i] + d[i] * extension for i in range(3)]
            if cosine < 1.0 - 1e-12:
                cuts.append((joint, [sign * v for v in _unit([d[i] + other[i] for i in range(3)])]))
        solid = _cylinder_between(start, end, radius)
        for joint, inward in cuts:
            solid = sm.boolean_intersection(solid, _half_space(joint, inward, 2 * (span + 4 * radius)))
        pieces.append(solid)
    result = _combine(pieces, sm.boolean_union, "wire union")
    expected = math.pi * radius * radius * length
    if abs(result.volume(1e-6) - expected) > 1e-4 * expected:
        raise KernelError("wire union lost material")
    return result


_LIMITS = {
    "union": lambda a, b, r: max(a, b) * (1 - 1e-6) <= r <= (a + b) * (1 + 1e-6),
    "difference": lambda a, b, r: max(a - b, 0.0) * (1 - 1e-6) - 1e-12 <= r <= a * (1 + 1e-6),
    "intersection": lambda a, b, r: r <= min(a, b) * (1 + 1e-6),
}


def _combine(items, operation, what):
    """Fold a boolean over `items`, refusing a result whose volume is impossible.

    The kernel can return a manifold but wrong solid for tangent inputs without raising,
    so every step is checked against the set-theoretic volume bounds of its operands.
    """
    kind = what.split()[-1]
    result = items[0]
    for index, item in enumerate(items[1:], start=1):
        before, tool = result.volume(1e-6), item.volume(1e-6)
        try:
            result = operation(result, item)
        except RuntimeError as exc:
            raise KernelError(f"{what} failed at operand {index}: {exc}") from exc
        after = result.volume(1e-6)
        if not _LIMITS[kind](before, tool, after):
            raise KernelError(f"{what} at operand {index} returned an impossible volume "
                              f"({before:.6g}, {tool:.6g} -> {after:.6g}); the inputs are probably tangent")
    return result


def build_shape(shape: Mapping):
    """Return a `usd_brep.Brep` for one shape tree."""
    op = shape["op"]
    if op == "box":
        return sm.create_box(tuple(shape["min"]), *shape["size"])
    if op == "cylinder":
        solid = sm.create_cylinder((0.0, 0.0, 0.0), shape["radius"], shape["height"])
        axis = shape.get("axis", "z")
        if axis != "z":
            solid = _rotate_to(solid, (1.0, 0.0, 0.0) if axis == "x" else (0.0, 1.0, 0.0))
        return sm.translate(solid, tuple(shape["base"]))
    if op == "sphere":
        return sm.create_sphere(tuple(shape["center"]), shape["radius"])
    if op == "prism":
        points, z0 = shape["points"], shape["z0"]
        segments = [sm.create_line_segment((*points[i], z0), (*points[(i + 1) % len(points)], z0))
                    for i in range(len(points))]
        return sm.linear_sweep(segments, (0.0, 0.0, 1.0), shape["height"], cap_ends=True)
    if op == "wire":
        return _wire(shape["points"], shape["radius"])
    if op == "union":
        return _combine([build_shape(item) for item in shape["items"]], sm.boolean_union, "union")
    if op == "intersection":
        return _combine([build_shape(item) for item in shape["items"]], sm.boolean_intersection, "intersection")
    if op == "difference":
        return _combine([build_shape(shape["base"])] + [build_shape(t) for t in shape["tools"]],
                        sm.boolean_difference, "difference")
    if op == "translate":
        return sm.translate(build_shape(shape["item"]), tuple(shape["by"]))
    if op == "rotate":
        return sm.rotate(build_shape(shape["item"]), tuple(shape["about"]), tuple(shape["axis"]), shape["angle_deg"])
    raise KernelError(f"unknown op {op!r}")


def measure(brep) -> dict:
    info = brep.info()
    low, high = brep.bounding_box(True)
    return {"faces": int(info["faces"]), "edges": int(info["edges"]), "vertices": int(info["vertices"]),
            "manifold_solid": bool(info["manifold"]), "volume_mm3": float(brep.volume(1e-6)),
            "bounds_mm": [list(map(float, low)), list(map(float, high))]}


def triangles(brep, chord_mm: float, angle_deg: float = 10.0):
    """(points float64 [n,3], triangles int32 [m,3]) for one solid."""
    mesh = sm.tessellate(brep, chord_height_tolerance=chord_mm, curve_angle_tolerance_deg=angle_deg,
                         surface_angle_tolerance_deg=angle_deg)
    arrays = mesh.to_numpy_arrays()
    faces = arrays["faces"].reshape(-1, 4)
    if not (faces[:, 0] == 3).all():
        raise KernelError("tessellation returned a non-triangle face")
    if not mesh.is_manifold_solid():
        raise KernelError("tessellation is not a closed manifold mesh")
    return arrays["points"].astype(np.float64), faces[:, 1:].astype(np.int32)


def build_model(model: BrepModel) -> list:
    """Build every part; refuse a part that is not a manifold solid."""
    breps = []
    for part in model.parts:
        check_shape(part["shape"], part["id"])
        try:
            brep = build_shape(part["shape"])
        except RuntimeError as exc:
            raise KernelError(f"part {part['id']}: {exc}") from exc
        if not brep.is_manifold_solid():
            raise KernelError(f"part {part['id']} is not a manifold solid")
        breps.append(brep)
    return breps


def write_usd(breps, path: Path) -> None:
    """One `BrepArray` prim per solid, `/World/Brep<i>` in list order."""
    path = Path(path)
    if path.exists():
        path.unlink()
    sm.usd.export_brep(breps[0], str(path))
    if len(breps) > 1:
        sm.usd.append_breps(list(breps[1:]), str(path))


def write_meshes(breps, path: Path, chord_mm: float, angle_deg: float = 10.0) -> list[int]:
    arrays, counts = {}, []
    for index, brep in enumerate(breps):
        points, tris = triangles(brep, chord_mm, angle_deg)
        arrays[f"points_{index}"], arrays[f"triangles_{index}"] = points, tris
        counts.append(int(len(tris)))
    np.savez_compressed(str(path), **arrays)
    return counts


def run_build(model: BrepModel, out_dir: Path, *, chord_mm: float = 0.01, angle_deg: float = 10.0,
              breps: list | None = None) -> dict:
    """Build `model` into `out_dir`: model.usda, meshes.npz and manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if breps is None:
        breps = build_model(model)
    write_usd(breps, out_dir / "model.usda")
    counts = write_meshes(breps, out_dir / "meshes.npz", chord_mm, angle_deg)
    parts = []
    for index, (part, brep) in enumerate(zip(model.parts, breps)):
        parts.append({"index": index, "prim_path": f"/World/Brep{index}", "id": part["id"], "role": part["role"],
                      "material": part["material"], "triangles": counts[index], **measure(brep)})
    manifest = {"schema": MANIFEST_SCHEMA, "name": model.name, "units": "mm", "kernel": "usd-brep",
                "kernel_version": _kernel_version(), "usd": "model.usda", "meshes": "meshes.npz",
                "tessellation": {"chord_mm": chord_mm, "angle_deg": angle_deg},
                "materials": model.materials, "parts": parts}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def read_usd_parts(usd_path: Path):
    return sm.usd.import_breps(str(usd_path))


def _kernel_version() -> str:
    from importlib.metadata import version
    return version("usd-brep")


def clean_child_environment() -> dict:
    """Environment for child processes: importing usd_brep sets two USD plugin variables
    that break other OpenUSD builds in children, so they are removed."""
    return {k: v for k, v in os.environ.items() if k not in ("PXR_PLUGINPATH_NAME", "OMNISOLID_PLUGIN_PATH")}
