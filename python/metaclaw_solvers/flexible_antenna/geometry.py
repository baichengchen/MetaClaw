"""Deterministic geometry for the proposed 2.4 GHz flexible antenna preset.

This module implements kinematics and surface meshes.  It is NOT an EM solver,
does not tune an antenna, and does not produce simulated currents or fields.
All lengths are SI metres and curvature is in inverse metres.

The numerical demonstration uses an explicitly idealized 64 x 12 x 0.25 mm
laminate.  Its 58 mm tip-to-tip strip includes a 2 mm feed gap.  The material
properties and electromagnetic excitation belong to the solver's model binding.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


def _finite_scalar(value: float, name: str) -> float:
    if isinstance(value, (bool, complex)):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _real_array(value: np.ndarray, name: str) -> np.ndarray:
    original = np.asarray(value)
    if np.iscomplexobj(original):
        raise ValueError(f"{name} must contain real coordinates")
    result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains a nonfinite coordinate")
    return result


@dataclass(frozen=True)
class BendMap:
    """Length-preserving neutral surface with a fixed central feed island.

    theta(u) = q * sign(u) * max(abs(u) - a, 0).

    The neutral map is C1.  Curvature changes abruptly at |u| = a, so its
    offset layers have a piecewise longitudinal strain.  This is a prescribed
    kinematic model, not a prediction from loads or a mechanics material law.
    """

    curvature_m_inv: float
    rigid_half_width_m: float = 0.002

    def __post_init__(self) -> None:
        q = _finite_scalar(self.curvature_m_inv, "curvature_m_inv")
        a = _finite_scalar(self.rigid_half_width_m, "rigid_half_width_m")
        if a < 0.0:
            raise ValueError("rigid_half_width_m cannot be negative")
        object.__setattr__(self, "curvature_m_inv", q)
        object.__setattr__(self, "rigid_half_width_m", a)

    def tangent_angle(self, u_m: np.ndarray) -> np.ndarray:
        u = _real_array(u_m, "u_m")
        wing_distance = np.maximum(np.abs(u) - self.rigid_half_width_m, 0.0)
        return self.curvature_m_inv * np.sign(u) * wing_distance

    def frame(self, uv_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the neutral unit u tangent, v tangent, and +normal.

        Arrays preserve the leading dimensions of uv_m.  The last dimension
        of the input is 2; the last dimension of each returned array is 3.
        """
        uv = _real_array(uv_m, "uv_m")
        if uv.ndim < 1 or uv.shape[-1] != 2:
            raise ValueError("uv_m must have a final coordinate dimension of 2")
        theta = self.tangent_angle(uv[..., 0])
        zero = np.zeros_like(theta)
        one = np.ones_like(theta)
        tangent_u = np.stack((np.cos(theta), zero, np.sin(theta)), axis=-1)
        tangent_v = np.stack((zero, one, zero), axis=-1)
        normal = np.stack((-np.sin(theta), zero, np.cos(theta)), axis=-1)
        return tangent_u, tangent_v, normal

    def validate_offset(self, offset_m: float) -> float:
        """Reject an offset at or beyond a cylindrical focal singularity."""
        offset = _finite_scalar(offset_m, "offset_m")
        if 1.0 - self.curvature_m_inv * offset <= 0.0:
            raise ValueError("offset requires 1 - curvature_m_inv * offset_m > 0")
        return offset

    def coordinates(self, uv_m: np.ndarray, offset_m: float = 0.0) -> np.ndarray:
        """Map reference sheet coordinates to an actual deformed interface.

        Stable sinc identities avoid subtracting nearly equal cosines near
        q=0.  The output at q=0 is exactly (u, v, offset) in floating-point
        operations, including the rigid island.
        """
        uv = _real_array(uv_m, "uv_m")
        if uv.ndim < 1 or uv.shape[-1] != 2:
            raise ValueError("uv_m must have a final coordinate dimension of 2")
        offset = self.validate_offset(offset_m)
        u, v = uv[..., 0], uv[..., 1]
        q, a = self.curvature_m_inv, self.rigid_half_width_m
        if q == 0.0:
            return np.stack((u, v, np.full_like(u, offset)), axis=-1)
        length = np.maximum(np.abs(u) - a, 0.0)
        alpha = q * length
        wing_x = np.sign(u) * (a + length * np.sinc(alpha / np.pi))
        x = np.where(np.abs(u) <= a, u, wing_x)
        z = 0.5 * q * length**2 * np.sinc(alpha / (2.0 * np.pi))**2
        neutral = np.stack((x, v, z), axis=-1)
        if offset == 0.0:
            return neutral
        return neutral + offset * self.frame(uv)[2]

    def longitudinal_stretch(self, u_m: np.ndarray, offset_m: float) -> np.ndarray:
        """Return ds_offset/du away from the two curvature transitions.

        At |u|=a this function reports the rigid-side value 1 by convention;
        the two-sided material derivative there does not exist for q*offset
        nonzero.  Area integration uses piecewise cells split at the joins.
        """
        u = _real_array(u_m, "u_m")
        offset = self.validate_offset(offset_m)
        return np.where(
            np.abs(u) > self.rigid_half_width_m,
            1.0 - self.curvature_m_inv * offset,
            1.0,
        )

    def validate_monotone_domain(
        self, half_length_m: float, offsets_m: Iterable[float] = (0.0,)
    ) -> None:
        """Conservative supported domain: each wing turns less than 90 deg.

        Together with positive offset stretch this makes x(u) strictly
        increasing on each interface.  This is a geometric restriction of
        this reference implementation, not a limit on the integral solver.
        """
        half_length = _finite_scalar(half_length_m, "half_length_m")
        if half_length <= 0.0:
            raise ValueError("half_length_m must be positive")
        maximum_angle = abs(self.curvature_m_inv) * max(
            half_length - self.rigid_half_width_m, 0.0
        )
        if maximum_angle >= math.pi / 2.0:
            raise ValueError("supported domain requires every wing turn < pi/2")
        for offset in offsets_m:
            self.validate_offset(offset)


@dataclass(frozen=True)
class DemoDimensions:
    """Explicit numerical demonstration geometry; not a tuned design claim."""

    laminate_length_m: float = 0.064
    laminate_width_m: float = 0.012
    laminate_thickness_m: float = 0.00025
    conductor_tip_span_m: float = 0.058
    conductor_width_m: float = 0.002
    feed_gap_m: float = 0.002
    rigid_half_width_m: float = 0.002

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = _finite_scalar(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.conductor_tip_span_m >= self.laminate_length_m:
            raise ValueError("conductor tips must lie inside the laminate")
        if self.conductor_width_m >= self.laminate_width_m:
            raise ValueError("conductor width must lie inside the laminate")
        if self.feed_gap_m >= self.conductor_tip_span_m:
            raise ValueError("feed gap must leave two nonempty conducting arms")
        if self.feed_gap_m / 2.0 >= self.rigid_half_width_m:
            raise ValueError("both feed terminals must lie inside the rigid island")
        if self.rigid_half_width_m >= self.laminate_length_m / 2.0:
            raise ValueError("the demonstration must have two flexible wings")


def axis_knots(
    lower_m: float,
    upper_m: float,
    maximum_step_m: float,
    required_m: Iterable[float] = (),
) -> np.ndarray:
    """Deterministically subdivide intervals while retaining exact landmarks."""
    lower = _finite_scalar(lower_m, "lower_m")
    upper = _finite_scalar(upper_m, "upper_m")
    step = _finite_scalar(maximum_step_m, "maximum_step_m")
    if upper <= lower or step <= 0.0:
        raise ValueError("axis requires upper > lower and maximum_step > 0")
    landmarks = [lower, upper]
    for value in required_m:
        knot = _finite_scalar(value, "required_m")
        if knot < lower or knot > upper:
            raise ValueError("required knot lies outside the axis")
        landmarks.append(knot)
    landmarks = sorted(set(landmarks))
    result = [landmarks[0]]
    for start, stop in zip(landmarks[:-1], landmarks[1:]):
        # The small dimensionless allowance prevents a 1 ulp excess above an
        # integer ratio from doubling an otherwise exact 1-step interval.
        count = max(1, int(math.ceil((stop - start) / step - 1.0e-12)))
        result.extend(np.linspace(start, stop, count + 1)[1:].tolist())
    return np.asarray(result, dtype=np.float64)


def demo_axes(
    dimensions: DemoDimensions, maximum_step_m: float = 0.001
) -> tuple[np.ndarray, np.ndarray]:
    d = dimensions
    u = axis_knots(
        -d.laminate_length_m / 2.0,
        d.laminate_length_m / 2.0,
        maximum_step_m,
        (
            -d.conductor_tip_span_m / 2.0,
            -d.rigid_half_width_m,
            -d.feed_gap_m / 2.0,
            0.0,
            d.feed_gap_m / 2.0,
            d.rigid_half_width_m,
            d.conductor_tip_span_m / 2.0,
        ),
    )
    v = axis_knots(
        -d.laminate_width_m / 2.0,
        d.laminate_width_m / 2.0,
        maximum_step_m,
        (-d.conductor_width_m / 2.0, 0.0, d.conductor_width_m / 2.0),
    )
    return u, v


@dataclass(frozen=True)
class SurfaceMesh:
    material_uv_m: np.ndarray
    vertices_m: np.ndarray
    triangles: np.ndarray
    axis_shape: tuple[int, int]


def rectangular_surface_mesh(
    u_knots_m: np.ndarray,
    v_knots_m: np.ndarray,
    bend: BendMap,
    offset_m: float = 0.0,
) -> SurfaceMesh:
    """Conforming rectangle, with fixed SW-to-NE diagonals and +normals."""
    u = _real_array(u_knots_m, "u_knots_m")
    v = _real_array(v_knots_m, "v_knots_m")
    for name, knots in (("u", u), ("v", v)):
        if knots.ndim != 1 or len(knots) < 2 or np.any(np.diff(knots) <= 0.0):
            raise ValueError(f"{name} knots must be a strictly increasing 1D array")
    bend.validate_monotone_domain(max(abs(u[0]), abs(u[-1])), (offset_m,))
    # An interval must not straddle a curvature change.  This also ensures
    # layer-side panels join the explicitly rigid central region exactly.
    for join in (-bend.rigid_half_width_m, bend.rigid_half_width_m):
        if u[0] < join < u[-1] and not np.any(u == join):
            raise ValueError("u knots must include each internal rigid-island join")
    uu, vv = np.meshgrid(u, v, indexing="ij")
    uv = np.stack((uu.ravel(), vv.ravel()), axis=-1)
    rows = []
    nv = len(v)
    for i in range(len(u) - 1):
        for j in range(nv - 1):
            a = i * nv + j
            b = (i + 1) * nv + j
            c = b + 1
            d = a + 1
            rows.extend(((a, b, c), (a, c, d)))
    return SurfaceMesh(
        uv,
        bend.coordinates(uv, offset_m),
        np.asarray(rows, dtype=np.int64),
        (len(u), len(v)),
    )


def strip_region_ids(mesh: SurfaceMesh, dimensions: DemoDimensions) -> np.ndarray:
    """Top-interface face tags: 0 bare dielectric, 1 left arm, 2 right arm.

    All vertices must lie within a conductor rectangle.  The conforming
    demo_axes() landmarks prevent triangles from partially crossing edges.
    Tags do not create a conducting bridge across the feed gap.
    """
    uv = mesh.material_uv_m[mesh.triangles]
    u, v = uv[..., 0], uv[..., 1]
    d = dimensions
    within_width = np.all(np.abs(v) <= d.conductor_width_m / 2.0, axis=1)
    left = within_width & np.all(
        (u >= -d.conductor_tip_span_m / 2.0) & (u <= -d.feed_gap_m / 2.0), axis=1
    )
    right = within_width & np.all(
        (u >= d.feed_gap_m / 2.0) & (u <= d.conductor_tip_span_m / 2.0), axis=1
    )
    return np.where(left, 1, np.where(right, 2, 0)).astype(np.int8)


@dataclass(frozen=True)
class LaminateMesh:
    """Closed dielectric boundary; PEC-covered top faces carry metal tags.

    A coupled EM compiler must interpret coincident PEC/dielectric physics.
    It must not add an artificial air gap or blindly double independent
    boundary equations.  This class contains geometry and region identity.
    """

    material_uv_m: np.ndarray
    layer_offsets_m: np.ndarray
    vertices_m: np.ndarray
    triangles: np.ndarray
    interface_ids: np.ndarray
    metal_region_ids: np.ndarray
    protected_face_mask: np.ndarray
    left_feed_vertex_ids: np.ndarray
    right_feed_vertex_ids: np.ndarray
    top_vertex_count: int


def closed_laminate_mesh(
    dimensions: DemoDimensions = DemoDimensions(),
    curvature_m_inv: float = 0.0,
    maximum_step_m: float = 0.001,
    *, u_knots_m: np.ndarray | None = None, v_knots_m: np.ndarray | None = None,
) -> LaminateMesh:
    """Build top, bottom, and four watertight side interfaces.

    Interface IDs are stable: 0 top, 1 bottom, 2 negative-u end,
    3 positive-u end, 4 negative-v edge, 5 positive-v edge.
    """
    d = dimensions
    bend = BendMap(curvature_m_inv, d.rigid_half_width_m)
    half_t = d.laminate_thickness_m / 2.0
    bend.validate_monotone_domain(d.laminate_length_m / 2.0, (-half_t, half_t))
    if (u_knots_m is None) != (v_knots_m is None):
        raise ValueError('Supply both material-coordinate axes for a graded mesh')
    if u_knots_m is None:
        u, v = demo_axes(d, maximum_step_m)
    else:
        u, v = _real_array(u_knots_m, 'u_knots_m').copy(), _real_array(v_knots_m, 'v_knots_m').copy()
        required = demo_axes(d, max(d.laminate_length_m, d.laminate_width_m))
        for name, knots, landmarks in zip(('u', 'v'), (u, v), required):
            if (knots.ndim != 1 or len(knots) < 2 or np.any(np.diff(knots) <= 0)
                    or knots[0] != landmarks[0] or knots[-1] != landmarks[-1]
                    or any(not np.any(knots == landmark) for landmark in landmarks)):
                raise ValueError(f'{name} graded knots must retain exact bounds, conductor/feed edges and rigid-island joins')
        if len(u) * len(v) > 200_000:
            raise ValueError('Graded material mesh exceeds the bounded vertex policy')
    top = rectangular_surface_mesh(u, v, bend, half_t)
    bottom = rectangular_surface_mesh(u, v, bend, -half_t)
    vertex_count = len(top.vertices_m)
    triangles = [top.triangles, bottom.triangles[:, ::-1] + vertex_count]
    interface_parts = [
        np.zeros(len(top.triangles), dtype=np.int8),
        np.ones(len(bottom.triangles), dtype=np.int8),
    ]
    nu, nv = top.axis_shape
    perimeter_edges = []
    perimeter_edges.extend((i * nv, (i + 1) * nv, 4) for i in range(nu - 1))
    perimeter_edges.extend(
        ((nu - 1) * nv + j, (nu - 1) * nv + j + 1, 3) for j in range(nv - 1)
    )
    perimeter_edges.extend(
        (i * nv + nv - 1, (i - 1) * nv + nv - 1, 5) for i in range(nu - 1, 0, -1)
    )
    perimeter_edges.extend((j, j - 1, 2) for j in range(nv - 1, 0, -1))
    side_triangles, side_interfaces = [], []
    for a, b, interface_id in perimeter_edges:
        side_triangles.extend(
            ((a, a + vertex_count, b + vertex_count), (a, b + vertex_count, b))
        )
        side_interfaces.extend((interface_id, interface_id))
    triangles.append(np.asarray(side_triangles, dtype=np.int64))
    interface_parts.append(np.asarray(side_interfaces, dtype=np.int8))
    all_triangles = np.concatenate(triangles, axis=0)
    all_uv = np.concatenate((top.material_uv_m, bottom.material_uv_m), axis=0)
    all_vertices = np.concatenate((top.vertices_m, bottom.vertices_m), axis=0)
    all_offsets = np.concatenate(
        (np.full(vertex_count, half_t), np.full(vertex_count, -half_t))
    )
    metal_ids = np.concatenate(
        (
            strip_region_ids(top, d),
            np.zeros(len(all_triangles) - len(top.triangles), dtype=np.int8),
        )
    )
    # Every top/bottom/side triangle wholly inside the feed island is protected.
    # Boundary-crossing faces cannot occur with the required axis joins.
    protected = np.all(
        np.abs(all_uv[all_triangles, 0]) <= d.rigid_half_width_m, axis=1
    )
    feed_width = np.abs(top.material_uv_m[:, 1]) <= d.conductor_width_m / 2.0
    left_feed = np.flatnonzero(
        (top.material_uv_m[:, 0] == -d.feed_gap_m / 2.0) & feed_width
    )
    right_feed = np.flatnonzero(
        (top.material_uv_m[:, 0] == d.feed_gap_m / 2.0) & feed_width
    )
    return LaminateMesh(
        all_uv,
        all_offsets,
        all_vertices,
        all_triangles,
        np.concatenate(interface_parts),
        metal_ids,
        protected,
        left_feed,
        right_feed,
        vertex_count,
    )


@dataclass(frozen=True)
class BendSchedule:
    """Unique independently solved states and their requested playback order."""

    curvatures_m_inv: tuple[float, ...]
    playback_indices: tuple[int, ...]
    flat_index: int

    def state_id(self, index: int) -> str:
        if index < 0 or index >= len(self.curvatures_m_inv):
            raise IndexError("bend state index is outside the schedule")
        return f"bend_{index:04d}"


def bend_schedule(
    maximum_curvature_m_inv: float = 40.0, unique_states: int = 31
) -> BendSchedule:
    """Flat -> positive -> flat -> negative -> flat, with 31/61 defaults."""
    qmax = _finite_scalar(maximum_curvature_m_inv, "maximum_curvature_m_inv")
    if qmax <= 0.0:
        raise ValueError("maximum_curvature_m_inv must be positive")
    if isinstance(unique_states, bool) or not isinstance(unique_states, (int, np.integer)):
        raise ValueError("unique_states must be an odd integer >= 3")
    if unique_states < 3 or unique_states % 2 != 1:
        raise ValueError("unique_states must be an odd integer >= 3")
    middle = (unique_states - 1) // 2
    # Canonical state identity uses integer numerators.  For the 31-state
    # default, index i=0..30 has numerator i-15=-15..15, and q is evaluated
    # as float64(40) * float64(i-15) / float64(15), in that operation order.
    # linspace(), -qmax + step*i, and qmax*((i-middle)/middle) can produce
    # different final bits and therefore incompatible serialized cache keys.
    numerators = np.arange(-middle, middle + 1, dtype=np.int64)
    curvatures = (
        np.float64(qmax) * numerators.astype(np.float64)
    ) / np.float64(middle)
    curvatures[middle] = 0.0
    playback = (
        tuple(range(middle, unique_states))
        + tuple(range(unique_states - 2, -1, -1))
        + tuple(range(1, middle + 1))
    )
    return BendSchedule(tuple(float(q) for q in curvatures), playback, middle)
