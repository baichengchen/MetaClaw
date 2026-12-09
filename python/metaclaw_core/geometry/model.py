"""Declarative solid model: the one geometry source for every adapter.

A `BrepModel` is plain data (JSON-serialisable, standard library only), in millimetres.
It names parts, gives each a role and material, and describes each part's shape as a
tree of primitives, booleans and rigid transforms.  The model itself never needs the
CAD kernel; `metaclaw_core.geometry.service` hands it to the USD BRep kernel, which
may live in another interpreter.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "metaclaw.brep-model/1"
ROLES = ("conductor", "dielectric")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_AXES = ("x", "y", "z")


class ModelError(ValueError):
    """The model description is not valid."""


def _number(value: Any, what: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ModelError(f"{what} must be a finite number")
    if positive and value <= 0:
        raise ModelError(f"{what} must be positive")
    return float(value)


def _vector(value: Any, what: str, size: int = 3) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ModelError(f"{what} must have {size} numbers")
    return [_number(v, what) for v in value]


# ---------------------------------------------------------------------------
# Shape constructors.  Each returns a plain dict; nest them freely.
# ---------------------------------------------------------------------------

def box(minimum: Sequence[float], size: Sequence[float]) -> dict:
    """Axis-aligned box from its minimum corner and its three edge lengths."""
    return {"op": "box", "min": list(minimum), "size": list(size)}


def cylinder(base: Sequence[float], radius: float, height: float, axis: str = "z") -> dict:
    """Right circular cylinder; `base` is the centre of the low end along `axis`."""
    return {"op": "cylinder", "base": list(base), "radius": radius, "height": height, "axis": axis}


def sphere(center: Sequence[float], radius: float) -> dict:
    return {"op": "sphere", "center": list(center), "radius": radius}


def prism(points_xy: Iterable[Sequence[float]], z0: float, height: float) -> dict:
    """Closed polygon in the plane z = z0, extruded along +z by `height`."""
    return {"op": "prism", "points": [list(p) for p in points_xy], "z0": z0, "height": height}


def wire(points: Iterable[Sequence[float]], radius: float) -> dict:
    """Round wire along a 3D polyline with mitred bends."""
    return {"op": "wire", "points": [list(p) for p in points], "radius": radius}


def union(*items: Mapping) -> dict:
    return {"op": "union", "items": list(items)}


def difference(base: Mapping, *tools: Mapping) -> dict:
    return {"op": "difference", "base": base, "tools": list(tools)}


def intersection(*items: Mapping) -> dict:
    return {"op": "intersection", "items": list(items)}


def translate(item: Mapping, by: Sequence[float]) -> dict:
    return {"op": "translate", "item": item, "by": list(by)}


def rotate(item: Mapping, about: Sequence[float], axis: Sequence[float], angle_deg: float) -> dict:
    return {"op": "rotate", "item": item, "about": list(about), "axis": list(axis), "angle_deg": angle_deg}


def trace(points_xy: Sequence[Sequence[float]], width: float, z0: float, thickness: float) -> dict:
    """Planar trace of constant width along a polyline, with mitred corners and square ends."""
    points = [(float(p[0]), float(p[1])) for p in points_xy]
    if len(points) < 2:
        raise ModelError("a trace needs at least two points")
    half = width / 2.0
    directions = []
    for a, b in zip(points, points[1:]):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length <= 0:
            raise ModelError("a trace has a zero-length segment")
        directions.append(((b[0] - a[0]) / length, (b[1] - a[1]) / length))
    left, right = [], []
    for index, point in enumerate(points):
        before = directions[max(index - 1, 0)]
        after = directions[min(index, len(directions) - 1)]
        n1, n2 = (-before[1], before[0]), (-after[1], after[0])
        denominator = 1.0 + n1[0] * n2[0] + n1[1] * n2[1]
        if denominator < 1e-6:
            raise ModelError("a trace folds back on itself")
        offset = ((n1[0] + n2[0]) * half / denominator, (n1[1] + n2[1]) * half / denominator)
        left.append([point[0] + offset[0], point[1] + offset[1]])
        right.append([point[0] - offset[0], point[1] - offset[1]])
    return prism(right + left[::-1], z0, thickness)


def check_shape(shape: Any, where: str = "shape") -> None:
    """Raise ModelError unless `shape` is a well-formed shape tree."""
    if not isinstance(shape, Mapping) or not isinstance(shape.get("op"), str):
        raise ModelError(f"{where}: a shape is a mapping with an 'op'")
    op = shape["op"]
    if op == "box":
        _vector(shape.get("min"), f"{where}.min")
        for value in _vector(shape.get("size"), f"{where}.size"):
            _number(value, f"{where}.size", positive=True)
    elif op == "cylinder":
        _vector(shape.get("base"), f"{where}.base")
        _number(shape.get("radius"), f"{where}.radius", positive=True)
        _number(shape.get("height"), f"{where}.height", positive=True)
        if shape.get("axis", "z") not in _AXES:
            raise ModelError(f"{where}.axis must be x, y or z")
    elif op == "sphere":
        _vector(shape.get("center"), f"{where}.center")
        _number(shape.get("radius"), f"{where}.radius", positive=True)
    elif op == "prism":
        points = shape.get("points")
        if not isinstance(points, (list, tuple)) or len(points) < 3:
            raise ModelError(f"{where}.points needs at least three points")
        for point in points:
            _vector(point, f"{where}.points", 2)
        _number(shape.get("z0"), f"{where}.z0")
        _number(shape.get("height"), f"{where}.height", positive=True)
    elif op == "wire":
        points = shape.get("points")
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            raise ModelError(f"{where}.points needs at least two points")
        for point in points:
            _vector(point, f"{where}.points")
        _number(shape.get("radius"), f"{where}.radius", positive=True)
    elif op in ("union", "intersection"):
        items = shape.get("items")
        if not isinstance(items, (list, tuple)) or not items:
            raise ModelError(f"{where}.items must not be empty")
        for index, item in enumerate(items):
            check_shape(item, f"{where}.items[{index}]")
    elif op == "difference":
        check_shape(shape.get("base"), f"{where}.base")
        tools = shape.get("tools")
        if not isinstance(tools, (list, tuple)) or not tools:
            raise ModelError(f"{where}.tools must not be empty")
        for index, item in enumerate(tools):
            check_shape(item, f"{where}.tools[{index}]")
    elif op == "translate":
        check_shape(shape.get("item"), f"{where}.item")
        _vector(shape.get("by"), f"{where}.by")
    elif op == "rotate":
        check_shape(shape.get("item"), f"{where}.item")
        _vector(shape.get("about"), f"{where}.about")
        axis = _vector(shape.get("axis"), f"{where}.axis")
        if math.sqrt(sum(v * v for v in axis)) < 1e-12:
            raise ModelError(f"{where}.axis must not be zero")
        _number(shape.get("angle_deg"), f"{where}.angle_deg")
    else:
        raise ModelError(f"{where}: unknown op {op!r}")


def _rotate_point(point, about, axis, angle_deg):
    """`point` rotated by `angle_deg` about the line through `about` along `axis` (right-hand rule)."""
    norm = math.sqrt(sum(v * v for v in axis))
    k = [v / norm for v in axis]
    p = [point[i] - about[i] for i in range(3)]
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    cross = [k[1] * p[2] - k[2] * p[1], k[2] * p[0] - k[0] * p[2], k[0] * p[1] - k[1] * p[0]]
    dot = sum(k[i] * p[i] for i in range(3))
    return [about[i] + p[i] * c + cross[i] * s + k[i] * dot * (1 - c) for i in range(3)]


def _unit3(v):
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm > 1e-300 else None


def _section_extent(normal, radius, major=None, major_radius=None):
    """Half-extents along x, y, z of a circle (or ellipse) of the given normal and radius."""
    if major is None:
        return [radius * math.sqrt(max(1.0 - n * n, 0.0)) for n in normal]
    minor = _unit3([normal[1] * major[2] - normal[2] * major[1], normal[2] * major[0] - normal[0] * major[2],
                    normal[0] * major[1] - normal[1] * major[0]])
    return [math.hypot(major_radius * major[i], radius * minor[i]) for i in range(3)]


def _wire_bounds(points, radius):
    """Exact bounds of a round wire with mitred bends: the hull of its end circles and joint ellipses."""
    points = [[float(v) for v in p] for p in points]
    directions = [_unit3([b[i] - a[i] for i in range(3)]) for a, b in zip(points, points[1:])]
    if any(d is None for d in directions):
        raise ModelError("a wire has a zero-length segment")
    low, high = [math.inf] * 3, [-math.inf] * 3
    for index, point in enumerate(points):
        before = directions[max(index - 1, 0)]
        after = directions[min(index, len(directions) - 1)]
        cosine = sum(before[i] * after[i] for i in range(3))
        bisector = _unit3([before[i] + after[i] for i in range(3)])
        bend = _unit3([before[1] * after[2] - before[2] * after[1], before[2] * after[0] - before[0] * after[2],
                       before[0] * after[1] - before[1] * after[0]])
        if bisector is None:          # folds straight back: no finite mitre; take a sphere of the radius
            extent = [radius] * 3
        elif bend is None or cosine > 1.0 - 1e-12:
            extent = _section_extent(before, radius)
        else:
            major = _unit3([bisector[1] * bend[2] - bisector[2] * bend[1], bisector[2] * bend[0] - bisector[0] * bend[2],
                            bisector[0] * bend[1] - bisector[1] * bend[0]])
            # The section in the bisecting plane is an ellipse: semi-axis r along the bend
            # normal and r / cos(half the turn angle) in the plane of the bend.
            half = math.sqrt(max((1.0 + cosine) / 2.0, 1e-300))
            extent = _section_extent(bisector, radius, major, radius / half)
        for i in range(3):
            low[i] = min(low[i], point[i] - extent[i])
            high[i] = max(high[i], point[i] + extent[i])
    return low + high


def bounds(shape: Mapping) -> list[float] | None:
    """Axis-aligned bounds `[xmin, ymin, zmin, xmax, ymax, zmax]` in mm of a shape tree.

    Exact for box, cylinder, sphere, prism, trace (a prism), wire and translate. A rotation
    gives the bounds of the rotated corner box of its child, a union the hull of its items,
    an intersection the overlap of its items' bounds and a difference the bounds of its base;
    these booleans and rotations therefore give a conservative box, never a smaller one.
    An intersection whose item bounds do not overlap returns None (no material).
    """
    check_shape(shape)
    return _bounds(shape)


def _bounds(shape):
    op = shape["op"]
    if op == "box":
        low = [float(v) for v in shape["min"]]
        return low + [low[i] + float(shape["size"][i]) for i in range(3)]
    if op == "cylinder":
        base, r, h = [float(v) for v in shape["base"]], float(shape["radius"]), float(shape["height"])
        axis = _AXES.index(shape.get("axis", "z"))
        low = [base[i] - r for i in range(3)]
        high = [base[i] + r for i in range(3)]
        low[axis], high[axis] = base[axis], base[axis] + h
        return low + high
    if op == "sphere":
        c, r = [float(v) for v in shape["center"]], float(shape["radius"])
        return [v - r for v in c] + [v + r for v in c]
    if op == "prism":
        xs = [float(p[0]) for p in shape["points"]]
        ys = [float(p[1]) for p in shape["points"]]
        z0 = float(shape["z0"])
        return [min(xs), min(ys), z0, max(xs), max(ys), z0 + float(shape["height"])]
    if op == "wire":
        return _wire_bounds(shape["points"], float(shape["radius"]))
    if op == "translate":
        child = _bounds(shape["item"])
        if child is None:
            return None
        by = [float(v) for v in shape["by"]]
        return [child[i] + by[i % 3] for i in range(6)]
    if op == "rotate":
        child = _bounds(shape["item"])
        if child is None:
            return None
        corners = [_rotate_point([child[3 * a], child[1 + 3 * b], child[2 + 3 * c]], shape["about"], shape["axis"],
                                 float(shape["angle_deg"]))
                   for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        return [min(p[i] for p in corners) for i in range(3)] + [max(p[i] for p in corners) for i in range(3)]
    if op == "union":
        boxes = [b for b in (_bounds(item) for item in shape["items"]) if b is not None]
        if not boxes:
            return None
        return [min(b[i] for b in boxes) for i in range(3)] + [max(b[i] for b in boxes) for i in range(3, 6)]
    if op == "intersection":
        boxes = [_bounds(item) for item in shape["items"]]
        if any(b is None for b in boxes):
            return None
        out = [max(b[i] for b in boxes) for i in range(3)] + [min(b[i] for b in boxes) for i in range(3, 6)]
        return out if all(out[i] < out[i + 3] for i in range(3)) else None
    if op == "difference":
        return _bounds(shape["base"])
    raise ModelError(f"unknown op {op!r}")


class BrepModel:
    """Named parts with roles and materials.  Lengths are millimetres."""

    def __init__(self, name: str = "model") -> None:
        self.name = str(name)
        self.units = "mm"
        self.materials: dict[str, dict] = {}
        self.parts: list[dict] = []

    def add_material(self, material_id: str, *, epsilon_r: float = 1.0, mu_r: float = 1.0,
                     loss_tangent: float | None = None, conductivity_s_m: float | None = None) -> "BrepModel":
        if not _ID.match(material_id):
            raise ModelError(f"bad material id {material_id!r}")
        if loss_tangent is not None and conductivity_s_m is not None:
            raise ModelError("give a loss tangent or a conductivity, not both")
        record = {"epsilon_r": _number(epsilon_r, "epsilon_r", positive=True),
                  "mu_r": _number(mu_r, "mu_r", positive=True)}
        if conductivity_s_m is not None:
            record["conductivity_s_m"] = _number(conductivity_s_m, "conductivity_s_m")
        else:
            record["loss_tangent"] = _number(loss_tangent or 0.0, "loss_tangent")
        self.materials[material_id] = record
        return self

    def use_material(self, material_id: str) -> "BrepModel":
        """Declare a material from the shared catalogue by its id (`pec` needs no record).

        Unknown ids are refused with the catalogue's own message.
        """
        from .. import materials
        try:
            if materials.record(material_id)["loss"]["kind"] == "perfect_conductor":
                return self
            return self.add_material(material_id, **materials.model_record(material_id))
        except materials.MaterialError as exc:
            raise ModelError(str(exc)) from exc

    def add_part(self, part_id: str, shape: Mapping, *, role: str, material: str = "pec") -> "BrepModel":
        if not _ID.match(part_id):
            raise ModelError(f"bad part id {part_id!r}")
        if any(part["id"] == part_id for part in self.parts):
            raise ModelError(f"duplicate part id {part_id!r}")
        if role not in ROLES:
            raise ModelError(f"role must be one of {ROLES}")
        if role == "dielectric" and material not in self.materials:
            raise ModelError(f"dielectric part {part_id!r} needs a declared material")
        check_shape(shape, part_id)
        self.parts.append({"id": part_id, "role": role, "material": material, "shape": json.loads(json.dumps(shape))})
        return self

    def _index(self, part_id: str) -> int:
        for index, part in enumerate(self.parts):
            if part["id"] == part_id:
                return index
        raise ModelError(f"no part {part_id!r}")

    def remove_part(self, part_id: str) -> "BrepModel":
        """Remove the part with this id; an unknown id is refused."""
        del self.parts[self._index(part_id)]
        return self

    def replace_shape(self, part_id: str, shape: Mapping) -> "BrepModel":
        """Give an existing part a new shape tree (checked as in `add_part`)."""
        index = self._index(part_id)
        check_shape(shape, part_id)
        self.parts[index]["shape"] = json.loads(json.dumps(shape))
        return self

    def set_part_material(self, part_id: str, material: str) -> "BrepModel":
        """Give an existing part another material; a dielectric needs a declared material."""
        part = self.parts[self._index(part_id)]
        if part["role"] == "dielectric" and material not in self.materials:
            raise ModelError(f"dielectric part {part_id!r} needs a declared material")
        part["material"] = material
        return self

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "name": self.name, "units": self.units,
                "materials": self.materials, "parts": self.parts}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1)

    @classmethod
    def from_dict(cls, data: Mapping) -> "BrepModel":
        if not isinstance(data, Mapping) or data.get("schema") != SCHEMA or data.get("units") != "mm":
            raise ModelError(f"expected a {SCHEMA} document in mm")
        model = cls(str(data.get("name", "model")))
        for material_id, record in (data.get("materials") or {}).items():
            model.add_material(material_id, epsilon_r=record.get("epsilon_r", 1.0), mu_r=record.get("mu_r", 1.0),
                               loss_tangent=record.get("loss_tangent"),
                               conductivity_s_m=record.get("conductivity_s_m"))
        for part in data.get("parts") or []:
            model.add_part(part["id"], part["shape"], role=part["role"], material=part.get("material", "pec"))
        if not model.parts:
            raise ModelError("a model needs at least one part")
        return model
