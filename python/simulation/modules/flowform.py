"""FlowForm: Scalable Passive Metasurface Network for mmWave Coverage Expansion.

Reference implementation of the algorithms from the SIGCOMM'26 paper:
  - Algorithm 1: FlowForm Optimization Workflow (major + minor flow)
  - Algorithm 2: Joint Focal Distance Optimization
  - Algorithm 3: Late Acceptance Hill-Climbing (LAHC) for discrete heights

The implementation is self-contained: it uses a simple analytical channel
model (free-space path loss + element-pattern + metasurface gain) so that
it can run without HFSS / Sionna. Plug in a richer ray-tracer by replacing
``ChannelModel.path_gain``.

Usage (CLI):
    python -m simulation.modules.flowform --config flowform_inputs.yaml

Or programmatically:
    from simulation.modules.flowform import FlowFormOptimizer, SceneInputs
    result = FlowFormOptimizer(inputs).run()
"""
from __future__ import annotations

import argparse
from metaclaw_core import yaml_io
import math
from numbers import Real
import os
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


C0 = 2.99792458e8
DEFAULT_FREQ_HZ = 60e9

# Resource ceilings are part of the public input contract.  FlowForm has
# several O(candidate x user) and O(n_elements**2 x iteration) loops, so an
# otherwise syntactically valid document can consume unbounded CPU or memory.
# Keep the limits conservative enough for interactive use while leaving ample
# room for the paper examples and normal building-scale scenes.
MAX_CONFIG_BYTES = 8 * 1024 * 1024
MAX_ASSET_BYTES = 256 * 1024 * 1024
MAX_CANDIDATES = 2_048
MAX_USERS = 2_048
MAX_INTERFERENCE_SOURCES = 1_024
MAX_SCENE_LINK_PAIRS = 1_000_000
MAX_MAP_CELLS = 4_000_000
MAX_MAP_BOXES = 20_000
MAX_CAD_VOXELS = 5_000_000
MAX_DXF_SEGMENTS = 2_000_000
MAX_OBJ_VERTICES = 2_000_000
MAX_N_ELEMENTS_PER_SIDE = 256
MAX_FABRICATION_CELLS = 4_000_000
MAX_ANNEAL_STEPS = 256
MAX_LAHC_EVALS = 100_000
MAX_ANNEAL_LINK_EVALUATIONS = 100_000_000
MAX_LAHC_CELL_EVALUATIONS = 100_000_000
MAX_FOCAL_ITERATIONS = 1_000
MAX_RAY_SAMPLES = 100_000
MAX_RAYTRACER_SAMPLES = 10_000_000
MAX_RAYTRACER_DEPTH = 16
MAX_MAJOR_HOPS = 64
MAX_COORDINATE_ABS_M = 1_000_000.0


class FlowFormValidationError(ValueError):
    """Raised when a FlowForm input fails the deterministic input contract."""


def _validation_error(path: str, message: str) -> FlowFormValidationError:
    return FlowFormValidationError(f'{path}: {message}')


def _finite_number(value: Any, path: str, *, minimum: float | None = None,
                   maximum: float | None = None,
                   minimum_inclusive: bool = True,
                   maximum_inclusive: bool = True) -> float:
    """Return a finite float while rejecting bools and implicit strings."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise _validation_error(path, 'must be a YAML number')
    result = float(value)
    if not math.isfinite(result):
        raise _validation_error(path, 'must be finite')
    if minimum is not None:
        invalid = result < minimum if minimum_inclusive else result <= minimum
        if invalid:
            op = '>=' if minimum_inclusive else '>'
            raise _validation_error(path, f'must be {op} {minimum}')
    if maximum is not None:
        invalid = result > maximum if maximum_inclusive else result >= maximum
        if invalid:
            op = '<=' if maximum_inclusive else '<'
            raise _validation_error(path, f'must be {op} {maximum}')
    return result


def _bounded_int(value: Any, path: str, *, minimum: int,
                 maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise _validation_error(path, 'must be an integer')
    result = int(value)
    if not minimum <= result <= maximum:
        raise _validation_error(path, f'must be in [{minimum}, {maximum}]')
    return result


def _strict_bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise _validation_error(path, 'must be a boolean')
    return value


def _vector(value: Any, path: str, size: int, *,
            max_abs: float = MAX_COORDINATE_ABS_M) -> tuple[float, ...]:
    if (not isinstance(value, (list, tuple, np.ndarray))
            or isinstance(value, (str, bytes))):
        raise _validation_error(path, f'must be an array of {size} numbers')
    try:
        actual_size = len(value)
    except TypeError as exc:
        raise _validation_error(path, f'must be an array of {size} numbers') from exc
    if actual_size != size:
        raise _validation_error(path, f'must contain exactly {size} values')
    return tuple(
        _finite_number(item, f'{path}[{index}]', minimum=-max_abs,
                       maximum=max_abs)
        for index, item in enumerate(value)
    )


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise _validation_error(path, 'must be a YAML object')
    return value


def _check_keys(value: Mapping[str, Any], path: str, *,
                allowed: set[str], required: set[str] | None = None) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise _validation_error(path, f'unknown field(s): {", ".join(unknown)}')
    missing = sorted((required or set()) - set(value))
    if missing:
        raise _validation_error(path, f'missing required field(s): {", ".join(missing)}')


def _safe_material_name(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise _validation_error(path, 'must be a string')
    result = value.strip()
    if not result or len(result) > 128 or any(ord(ch) < 32 for ch in result):
        raise _validation_error(path, 'must be 1..128 printable characters')
    return result


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass
class MetasurfaceCandidate:
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    n_elements: int = 120                  # per side, 120x120 -> 14400 cells
    element_spacing_m: float = 2.5e-3      # half-wavelength at 60 GHz
    height_levels: int = 25                # discrete fab heights (Alg. 3)
    height_step_m: float = 0.08e-3
    efficiency: float = 0.7                # eta in the paper

    def __post_init__(self) -> None:
        self.position = _vector(self.position, 'candidate.position', 3)  # type: ignore[assignment]
        self.normal = _vector(self.normal, 'candidate.normal', 3, max_abs=1.0)  # type: ignore[assignment]
        normal_length = math.sqrt(sum(component * component for component in self.normal))
        if not math.isclose(normal_length, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise _validation_error('candidate.normal', 'must be a unit vector')
        self.n_elements = _bounded_int(
            self.n_elements, 'candidate.n_elements', minimum=1,
            maximum=MAX_N_ELEMENTS_PER_SIDE,
        )
        self.element_spacing_m = _finite_number(
            self.element_spacing_m, 'candidate.element_spacing_m',
            minimum=1e-6, maximum=10.0,
        )
        self.height_levels = _bounded_int(
            self.height_levels, 'candidate.height_levels', minimum=2,
            maximum=4_096,
        )
        self.height_step_m = _finite_number(
            self.height_step_m, 'candidate.height_step_m',
            minimum=1e-9, maximum=1.0,
        )
        self.efficiency = _finite_number(
            self.efficiency, 'candidate.efficiency', minimum=0.0, maximum=1.0,
        )


# ---------------------------------------------------------------------------
# Environment maps (2D floor plan or 3D box list)
# ---------------------------------------------------------------------------

@dataclass
class Map2D:
    """Top-down occupancy map. occupancy[j, i] > threshold → wall/obstacle.

    Coordinate convention: world (x, y) maps to pixel (i, j) where
        i = (x - origin_x) / scale_m_per_px
        j = (y - origin_y) / scale_m_per_px
    """
    occupancy: np.ndarray                                 # 2D float in [0,1]
    scale_m_per_px: float = 0.05
    origin: tuple[float, float] = (0.0, 0.0)              # world coords of pixel (0,0)
    threshold: float = 0.5
    wall_thickness_m: float = 0.15

    def __post_init__(self) -> None:
        try:
            occupancy = np.asarray(self.occupancy)
        except (TypeError, ValueError, OverflowError) as exc:
            raise _validation_error('map2d.occupancy', 'must contain only numbers') from exc
        if occupancy.ndim != 2:
            raise _validation_error('map2d.occupancy', 'must be a two-dimensional array')
        if occupancy.shape[0] == 0 or occupancy.shape[1] == 0:
            raise _validation_error('map2d.occupancy', 'must not be empty')
        if occupancy.size > MAX_MAP_CELLS:
            raise _validation_error(
                'map2d.occupancy',
                f'exceeds the {MAX_MAP_CELLS:,}-cell limit',
            )
        try:
            occupancy = occupancy.astype(np.float64, copy=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise _validation_error('map2d.occupancy', 'must contain only numbers') from exc
        if not np.isfinite(occupancy).all():
            raise _validation_error('map2d.occupancy', 'must contain only finite values')
        if np.any((occupancy < 0.0) | (occupancy > 1.0)):
            raise _validation_error('map2d.occupancy', 'values must be in [0, 1]')
        self.occupancy = np.ascontiguousarray(occupancy)
        self.scale_m_per_px = _finite_number(
            self.scale_m_per_px, 'map2d.scale_m_per_px',
            minimum=1e-6, maximum=10_000.0,
        )
        self.origin = _vector(self.origin, 'map2d.origin', 2)  # type: ignore[assignment]
        self.threshold = _finite_number(
            self.threshold, 'map2d.threshold', minimum=0.0, maximum=1.0,
        )
        self.wall_thickness_m = _finite_number(
            self.wall_thickness_m, 'map2d.wall_thickness_m',
            minimum=1e-6, maximum=10_000.0,
        )

    @classmethod
    def from_image(cls, path: str | Path, scale_m_per_px: float,
                   origin: tuple[float, float] = (0.0, 0.0),
                   threshold: float = 0.5) -> 'Map2D':
        from PIL import Image
        with Image.open(path) as source:
            if source.width * source.height > MAX_MAP_CELLS:
                raise _validation_error(
                    'map2d.image',
                    f'exceeds the {MAX_MAP_CELLS:,}-pixel limit',
                )
            img = source.convert('L')
            arr = 1.0 - np.asarray(img, dtype=np.float32) / 255.0   # dark = wall
        return cls(occupancy=arr, scale_m_per_px=scale_m_per_px,
                   origin=(float(origin[0]), float(origin[1])),
                   threshold=threshold)

    @classmethod
    def from_dxf(cls, path: str | Path, scale_m_per_px: float = 0.05,
                 wall_layers: Sequence[str] | None = None,
                 padding_m: float = 1.0,
                 line_width_m: float = 0.15,
                 unit_scale: float = 1.0) -> 'Map2D':
        """Rasterise a DXF drawing into an occupancy map.

        Reads LINE, LWPOLYLINE, POLYLINE, ARC, and CIRCLE entities and paints
        them as walls into a binary mask. Optionally restrict to specific
        layers via ``wall_layers``.

        Args:
            path: DXF file path.
            scale_m_per_px: world metres per pixel in the rasterised mask.
            wall_layers: only entities on these layers are drawn (default: all).
            padding_m: blank margin around the drawing extent.
            line_width_m: rendered wall thickness.
            unit_scale: multiply DXF coordinates (use 0.001 for mm, 0.0254 for
                inches, 1.0 for metres).
        """
        asset = _validate_asset_file(Path(path), 'map2d.dxf')
        if asset.suffix.lower() != '.dxf':
            raise _validation_error('map2d.dxf', 'must use the .dxf extension')
        scale_m_per_px = _finite_number(
            scale_m_per_px, 'map2d.scale_m_per_px',
            minimum=1e-6, maximum=10_000.0,
        )
        padding_m = _finite_number(
            padding_m, 'map2d.padding_m', minimum=0.0, maximum=10_000.0,
        )
        line_width_m = _finite_number(
            line_width_m, 'map2d.line_width_m',
            minimum=1e-6, maximum=10_000.0,
        )
        unit_scale = _finite_number(
            unit_scale, 'map2d.unit_scale',
            minimum=1e-12, maximum=1_000_000.0,
        )
        if wall_layers is not None:
            if (not isinstance(wall_layers, (list, tuple))
                    or len(wall_layers) > 1_024
                    or not all(isinstance(layer, str) and 0 < len(layer) <= 128
                               for layer in wall_layers)):
                raise _validation_error(
                    'map2d.wall_layers',
                    'must contain at most 1,024 non-empty strings',
                )
        try:
            import ezdxf                                              # type: ignore
        except ImportError as e:
            raise ImportError(
                'DXF support requires `ezdxf` — pip install ezdxf'
            ) from e
        from PIL import Image, ImageDraw

        doc = ezdxf.readfile(str(asset))
        msp = doc.modelspace()

        # Collect line segments in world coords.
        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

        def _emit(p0, p1):
            values = (
                float(p0[0]) * unit_scale, float(p0[1]) * unit_scale,
                float(p1[0]) * unit_scale, float(p1[1]) * unit_scale,
            )
            if not all(math.isfinite(value) and abs(value) <= MAX_COORDINATE_ABS_M
                       for value in values):
                raise _validation_error(
                    'map2d.dxf', 'entity coordinates must be finite and bounded',
                )
            if len(segments) >= MAX_DXF_SEGMENTS:
                raise _validation_error(
                    'map2d.dxf',
                    f'exceeds the {MAX_DXF_SEGMENTS:,}-segment limit',
                )
            segments.append(((values[0], values[1]), (values[2], values[3])))

        for e in msp:
            if wall_layers and e.dxf.layer not in wall_layers:
                continue
            t = e.dxftype()
            if t == 'LINE':
                _emit(e.dxf.start, e.dxf.end)
            elif t == 'LWPOLYLINE':
                pts = [(p[0], p[1]) for p in e.get_points('xy')]
                for i in range(len(pts) - 1):
                    _emit(pts[i], pts[i + 1])
                if e.closed and len(pts) > 1:
                    _emit(pts[-1], pts[0])
            elif t == 'POLYLINE':
                pts = [v.dxf.location[:2] for v in e.vertices]
                for i in range(len(pts) - 1):
                    _emit(pts[i], pts[i + 1])
            elif t in ('ARC', 'CIRCLE'):
                cx, cy = e.dxf.center.x, e.dxf.center.y
                r = _finite_number(
                    e.dxf.radius, 'map2d.dxf.radius', minimum=1e-12,
                    maximum=MAX_COORDINATE_ABS_M,
                )
                a0 = math.radians(_finite_number(
                    getattr(e.dxf, 'start_angle', 0.0),
                    'map2d.dxf.start_angle', minimum=-36_000.0,
                    maximum=36_000.0,
                ))
                a1 = math.radians(_finite_number(
                    getattr(e.dxf, 'end_angle', 360.0),
                    'map2d.dxf.end_angle', minimum=-36_000.0,
                    maximum=36_000.0,
                ))
                steps = max(int(abs(a1 - a0) * r / max(scale_m_per_px, 1e-3)), 8)
                if steps > MAX_DXF_SEGMENTS - len(segments):
                    raise _validation_error(
                        'map2d.dxf',
                        f'arc tessellation exceeds the {MAX_DXF_SEGMENTS:,}-segment limit',
                    )
                for i in range(steps):
                    t0 = a0 + (a1 - a0) * i / steps
                    t1 = a0 + (a1 - a0) * (i + 1) / steps
                    _emit((cx + r * math.cos(t0), cy + r * math.sin(t0)),
                          (cx + r * math.cos(t1), cy + r * math.sin(t1)))

        if not segments:
            return cls(occupancy=np.zeros((1, 1)),
                       scale_m_per_px=scale_m_per_px, origin=(0.0, 0.0))

        xs = [p[0] for s in segments for p in s]
        ys = [p[1] for s in segments for p in s]
        xmin, xmax = min(xs) - padding_m, max(xs) + padding_m
        ymin, ymax = min(ys) - padding_m, max(ys) + padding_m
        w = max(int(math.ceil((xmax - xmin) / scale_m_per_px)), 1)
        h = max(int(math.ceil((ymax - ymin) / scale_m_per_px)), 1)
        if w * h > MAX_MAP_CELLS:
            raise _validation_error(
                'map2d.dxf',
                f'rasterization requires {w * h:,} pixels; '
                f'limit is {MAX_MAP_CELLS:,}',
            )
        img = Image.new('L', (w, h), 0)
        draw = ImageDraw.Draw(img)
        line_w_px = max(int(round(line_width_m / scale_m_per_px)), 1)
        for (x0, y0), (x1, y1) in segments:
            i0 = (x0 - xmin) / scale_m_per_px
            j0 = (y0 - ymin) / scale_m_per_px
            i1 = (x1 - xmin) / scale_m_per_px
            j1 = (y1 - ymin) / scale_m_per_px
            draw.line([(i0, j0), (i1, j1)], fill=255, width=line_w_px)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return cls(occupancy=arr, scale_m_per_px=scale_m_per_px,
                   origin=(float(xmin), float(ymin)), threshold=0.5)

    def world_to_px(self, x: float, y: float) -> tuple[int, int]:
        i = int(round((x - self.origin[0]) / self.scale_m_per_px))
        j = int(round((y - self.origin[1]) / self.scale_m_per_px))
        return i, j

    def in_bounds(self, i: int, j: int) -> bool:
        h, w = self.occupancy.shape
        return 0 <= i < w and 0 <= j < h

    def is_wall(self, x: float, y: float) -> bool:
        i, j = self.world_to_px(x, y)
        if not self.in_bounds(i, j):
            return False
        return bool(self.occupancy[j, i] > self.threshold)

    def is_blocked(self, p1, p2, n_samples: int | None = None) -> bool:
        """Bresenham-like ray check. Ignores Z."""
        x1, y1 = p1[0], p1[1]
        x2, y2 = p2[0], p2[1]
        i1, j1 = self.world_to_px(x1, y1)
        i2, j2 = self.world_to_px(x2, y2)
        if n_samples is None:
            n = max(abs(i2 - i1), abs(j2 - j1), 1)
            if n > MAX_RAY_SAMPLES:
                raise _validation_error(
                    'map2d.ray', f'requires {n:,} samples; limit is {MAX_RAY_SAMPLES:,}',
                )
        else:
            n = _bounded_int(
                n_samples, 'map2d.n_samples', minimum=1,
                maximum=MAX_RAY_SAMPLES,
            )
        for t in range(n + 1):
            a = t / n
            i = int(round(i1 + a * (i2 - i1)))
            j = int(round(j1 + a * (j2 - j1)))
            if not self.in_bounds(i, j):
                continue
            if self.occupancy[j, i] > self.threshold:
                return True
        return False

    def auto_candidates(self, height_m: float = 2.4, stride_m: float = 1.5
                        ) -> list[MetasurfaceCandidate]:
        """Generate candidate MTS along walls (free cells adjacent to walls).

        Normal points from the wall into free space.
        """
        height_m = _finite_number(
            height_m, 'mts_height_m', minimum=-MAX_COORDINATE_ABS_M,
            maximum=MAX_COORDINATE_ABS_M,
        )
        stride_m = _finite_number(
            stride_m, 'mts_stride_m', minimum=1e-3, maximum=10_000.0,
        )
        h, w = self.occupancy.shape
        wall = self.occupancy > self.threshold
        free = ~wall
        out: list[MetasurfaceCandidate] = []
        stride_px = max(int(round(stride_m / self.scale_m_per_px)), 1)
        for j in range(0, h, stride_px):
            for i in range(0, w, stride_px):
                if not free[j, i]:
                    continue
                neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]
                for di, dj in neighbours:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < w and 0 <= nj < h and wall[nj, ni]:
                        x = self.origin[0] + i * self.scale_m_per_px
                        y = self.origin[1] + j * self.scale_m_per_px
                        nx, ny = -di, -dj                    # into free space
                        out.append(MetasurfaceCandidate(
                            position=(float(x), float(y), float(height_m)),
                            normal=(float(nx), float(ny), 0.0),
                        ))
                        if len(out) > MAX_CANDIDATES:
                            raise _validation_error(
                                'candidate_mts',
                                f'auto-generation exceeds the {MAX_CANDIDATES:,}-candidate limit',
                            )
                        break
        return out


@dataclass
class Map3D:
    """Simple 3D environment as a list of axis-aligned boxes (walls/columns).

    Each box: {"min": [x,y,z], "max": [x,y,z], "material"?: str}
    """
    boxes: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.boxes, list):
            raise _validation_error('map3d.boxes', 'must be an array')
        if len(self.boxes) > MAX_MAP_BOXES:
            raise _validation_error(
                'map3d.boxes', f'exceeds the {MAX_MAP_BOXES:,}-box limit',
            )
        normalized: list[dict[str, Any]] = []
        for index, raw_box in enumerate(self.boxes):
            path = f'map3d.boxes[{index}]'
            box = _mapping(raw_box, path)
            _check_keys(box, path, allowed={'min', 'max', 'material'},
                        required={'min', 'max'})
            lo = _vector(box['min'], f'{path}.min', 3)
            hi = _vector(box['max'], f'{path}.max', 3)
            if any(low >= high for low, high in zip(lo, hi)):
                raise _validation_error(path, 'each min component must be less than max')
            entry: dict[str, Any] = {'min': list(lo), 'max': list(hi)}
            if 'material' in box:
                entry['material'] = _safe_material_name(
                    box['material'], f'{path}.material',
                )
            normalized.append(entry)
        self.boxes = normalized

    @classmethod
    def from_json(cls, path: str | Path) -> 'Map3D':
        data = _load_json_document(Path(path), 'map3d.yaml')
        if isinstance(data, list):
            boxes = data
        else:
            document = _mapping(data, 'map3d.yaml')
            _check_keys(document, 'map3d.yaml', allowed={'boxes'}, required={'boxes'})
            boxes = document['boxes']
        if not isinstance(boxes, list):
            raise _validation_error('map3d.yaml.boxes', 'must be an array')
        return cls(boxes=boxes)

    def geometric_candidates(self, ap, users,
                             height_override_m: float | None = None,
                             quantise_m: float = 0.10
                             ) -> list[MetasurfaceCandidate]:
        """Compute geometrically *optimal* MTS placements per (AP, user)
        pair using the mirror-image / specular-reflection rule.

        For each AABB face and each (AP, U) pair, mirror the AP across
        the face's plane to AP'. The single-bounce path that maximises
        the law-of-reflection match is the ray from AP' to U; its
        intersection with the face plane is the optimal reflector point.
        We accept the point only if (i) AP and U are both on the panel's
        front side (front-hemisphere feasible), (ii) the intersection
        falls *within* the face's rectangle (not off the wall), and (iii)
        the parametric ``t`` is in (0, 1) so the line truly crosses the
        plane between AP' and U. Duplicates within ``quantise_m`` are
        merged.
        """
        ap = _vector(ap, 'ap_position', 3)
        if not isinstance(users, (list, tuple)) or len(users) > MAX_USERS:
            raise _validation_error(
                'user_locations', f'must be an array with at most {MAX_USERS:,} users',
            )
        normalized_users = [
            _vector(user, f'user_locations[{index}]', 3)
            for index, user in enumerate(users)
        ]
        operation_count = len(self.boxes) * len(normalized_users) * 6
        if operation_count > MAX_SCENE_LINK_PAIRS:
            raise _validation_error(
                'map3d.geometric_candidates',
                f'{operation_count:,} face/user checks exceed the '
                f'{MAX_SCENE_LINK_PAIRS:,}-operation limit',
            )
        if height_override_m is not None:
            height_override_m = _finite_number(
                height_override_m, 'mts_height_m',
                minimum=-MAX_COORDINATE_ABS_M,
                maximum=MAX_COORDINATE_ABS_M,
            )
        quantise_m = _finite_number(
            quantise_m, 'quantise_m', minimum=1e-6, maximum=10_000.0,
        )
        out: list[MetasurfaceCandidate] = []
        seen: set[tuple] = set()
        ap_arr = np.asarray(ap, dtype=float)
        for u in normalized_users:
            u_arr = np.asarray(u, dtype=float)
            for box in self.boxes:
                lo = np.asarray(box['min'], dtype=float)
                hi = np.asarray(box['max'], dtype=float)
                for axis in range(3):
                    for side in (0, 1):
                        face = lo[axis] if side == 0 else hi[axis]
                        n = np.zeros(3)
                        n[axis] = -1.0 if side == 0 else 1.0
                        # AP and U must both be on the front (outward) side.
                        ap_front = (ap_arr[axis] - face) * n[axis]
                        u_front = (u_arr[axis] - face) * n[axis]
                        if ap_front <= 1e-3 or u_front <= 1e-3:
                            continue
                        # Mirror AP across the face plane.
                        ap_m = ap_arr.copy()
                        ap_m[axis] = 2.0 * face - ap_arr[axis]
                        # Intersect line AP' → U with the plane axis = face.
                        direction = u_arr - ap_m
                        if abs(direction[axis]) < 1e-9:
                            continue
                        t = (face - ap_m[axis]) / direction[axis]
                        if not (1e-6 < t < 1.0 - 1e-6):
                            continue
                        p = ap_m + t * direction
                        others = [a for a in range(3) if a != axis]
                        if not all(lo[o] + 1e-3 <= p[o] <= hi[o] - 1e-3
                                   for o in others):
                            continue
                        if height_override_m is not None:
                            # 2.5D rooms — clip Z to user-specified mount
                            # height (panels don't actually float).
                            p[2] = float(height_override_m)
                        # Push the panel a hair off the face into open
                        # space so it doesn't self-occlude in ray tracing.
                        p[axis] += float(n[axis]) * 0.02
                        key = (axis, side,
                               int(round(float(p[0]) / quantise_m)),
                               int(round(float(p[1]) / quantise_m)),
                               int(round(float(p[2]) / quantise_m)))
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append(MetasurfaceCandidate(
                            position=(float(p[0]), float(p[1]), float(p[2])),
                            normal=(float(n[0]), float(n[1]), float(n[2])),
                        ))
                        if len(out) > MAX_CANDIDATES:
                            raise _validation_error(
                                'candidate_mts',
                                f'geometric generation exceeds the {MAX_CANDIDATES:,}-candidate limit',
                            )
        return out

    @classmethod
    def from_map2d(cls, m2: 'Map2D', wall_height_m: float = 3.0,
                   default_material: str = 'concrete',
                   max_boxes: int = 4000) -> 'Map3D':
        """Extrude a 2D occupancy grid into vertical wall AABBs.

        Run-length encode walls along the X axis row-by-row so a long
        straight wall becomes one box instead of one box per pixel; this
        keeps the Sionna RT scene small enough for fast path tracing.
        """
        if not isinstance(m2, Map2D):
            raise _validation_error('map2d', 'must be a Map2D instance')
        wall_height_m = _finite_number(
            wall_height_m, 'map3d.wall_height_m', minimum=1e-6,
            maximum=10_000.0,
        )
        default_material = _safe_material_name(
            default_material, 'map3d.default_material',
        )
        max_boxes = _bounded_int(
            max_boxes, 'map3d.max_boxes', minimum=1, maximum=MAX_MAP_BOXES,
        )
        h, w = m2.occupancy.shape
        walls = m2.occupancy > m2.threshold
        s = m2.scale_m_per_px
        ox, oy = m2.origin
        boxes: list[dict] = []
        for j in range(h):
            i = 0
            while i < w:
                if not walls[j, i]:
                    i += 1; continue
                k = i
                while k < w and walls[j, k]:
                    k += 1
                x0 = ox + i * s; x1 = ox + k * s
                y0 = oy + j * s; y1 = oy + (j + 1) * s
                boxes.append({
                    'min': [float(x0), float(y0), 0.0],
                    'max': [float(x1), float(y1), float(wall_height_m)],
                    'material': default_material,
                })
                i = k
                if len(boxes) > max_boxes:
                    raise _validation_error(
                        'map3d.boxes',
                        f'extrusion exceeds the configured {max_boxes:,}-box limit',
                    )
        return cls(boxes=boxes)

    @classmethod
    def from_obj(cls, path: str | Path, voxel_m: float = 0.25,
                 max_boxes: int = MAX_MAP_BOXES) -> 'Map3D':
        """Voxelise an OBJ mesh into AABBs (very coarse — adequate for blockage).

        Pure-Python fallback that only reads vertex bounds; for proper mesh
        voxelisation, prefer ``Map3D.from_cad`` (uses trimesh).
        """
        asset = _validate_asset_file(Path(path), 'map3d.obj')
        if asset.suffix.lower() != '.obj':
            raise _validation_error('map3d.obj', 'must use the .obj extension')
        voxel_m = _finite_number(
            voxel_m, 'map3d.voxel_m', minimum=1e-4, maximum=10_000.0,
        )
        max_boxes = _bounded_int(
            max_boxes, 'map3d.max_boxes', minimum=1, maximum=MAX_MAP_BOXES,
        )
        verts: list[list[float]] = []
        try:
            with asset.open('r', encoding='utf-8', errors='strict') as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.startswith('v '):
                        continue
                    parts = line.split()
                    if len(parts) < 4:
                        raise _validation_error(
                            f'map3d.obj:{line_number}',
                            'vertex must contain three coordinates',
                        )
                    try:
                        numeric_parts = [float(part) for part in parts[1:4]]
                    except (ValueError, OverflowError) as exc:
                        raise _validation_error(
                            f'map3d.obj:{line_number}',
                            'vertex coordinates must be numbers',
                        ) from exc
                    vertex = list(_vector(
                        numeric_parts, f'map3d.obj:{line_number}', 3,
                    ))
                    verts.append(vertex)
                    if len(verts) > MAX_OBJ_VERTICES:
                        raise _validation_error(
                            'map3d.obj',
                            f'exceeds the {MAX_OBJ_VERTICES:,}-vertex limit',
                        )
        except UnicodeDecodeError as exc:
            raise _validation_error('map3d.obj', 'must be UTF-8 text') from exc
        if not verts:
            return cls()
        v = np.asarray(verts)
        lo = v.min(axis=0); hi = v.max(axis=0)
        nx = max(int(math.ceil((hi[0] - lo[0]) / voxel_m)), 1)
        ny = max(int(math.ceil((hi[1] - lo[1]) / voxel_m)), 1)
        if nx * ny > max_boxes:
            raise _validation_error(
                'map3d.obj',
                f'voxelization requires {nx * ny:,} boxes; limit is {max_boxes:,}',
            )
        boxes = []
        x = lo[0]
        while x < hi[0]:
            y = lo[1]
            while y < hi[1]:
                boxes.append({'min': [x, y, lo[2]],
                              'max': [x + voxel_m, y + voxel_m, hi[2]]})
                y += voxel_m
            x += voxel_m
        return cls(boxes=boxes)

    @classmethod
    def from_cad(cls, path: str | Path, voxel_m: float = 0.25,
                 max_boxes: int = 20000, scale: float = 1.0) -> 'Map3D':
        """Load any mesh / CAD file via ``trimesh`` and voxelise into AABBs.

        Supported by trimesh out-of-the-box: STL, PLY, OBJ, OFF, GLB / GLTF,
        3MF, DAE, X3D. STEP / IGES are loaded if ``cadquery`` (or ``OCP``) is
        installed — they are tessellated to a triangle mesh first.

        Args:
            path: CAD / mesh file path.
            voxel_m: voxel pitch in metres (smaller = finer obstacles).
            max_boxes: hard cap on number of AABBs returned.
            scale: scale factor applied to vertices (use 0.001 for CAD authored
                in millimetres, 0.0254 for inches, etc.).
        """
        path = _validate_asset_file(Path(path), 'map3d.cad')
        voxel_m = _finite_number(
            voxel_m, 'map3d.voxel_m', minimum=1e-4, maximum=10_000.0,
        )
        max_boxes = _bounded_int(
            max_boxes, 'map3d.max_boxes', minimum=1, maximum=MAX_MAP_BOXES,
        )
        scale = _finite_number(
            scale, 'map3d.scale', minimum=1e-9, maximum=1_000_000.0,
        )
        ext = path.suffix.lower()
        if ext not in _CAD3D_EXTS:
            raise _validation_error('map3d.cad', f'unsupported extension: {ext}')

        # --- STEP through the shared USD BRep geometry layer ---------------
        # (IGES, and hosts without the geometry interpreter, use CadQuery below.)
        temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        mesh_path = None
        if ext in ('.step', '.stp'):
            from metaclaw_core.geometry import GeometryError, GeometryService, mesh_export
            geometry_service = GeometryService()
            if geometry_service.available():
                temporary_directory = tempfile.TemporaryDirectory(
                    prefix='metaclaw-flowform-cad-',
                )
                try:
                    imported = geometry_service.import_step(
                        path, Path(temporary_directory.name) / 'brep', chord_mm=0.01,
                    )
                    tmp = Path(temporary_directory.name) / 'tessellated.stl'
                    mesh_export.write_stl(tmp, imported.meshes(), path.stem)
                    mesh_path = tmp
                except GeometryError:
                    temporary_directory.cleanup()
                    temporary_directory = None

        # --- STEP / IGES via cadquery (optional) ---------------------------
        if mesh_path is not None:
            pass
        elif ext in ('.step', '.stp', '.iges', '.igs'):
            try:
                import cadquery as cq                                  # type: ignore
                shape = cq.importers.importStep(str(path)) if ext.startswith('.st') \
                    else cq.importers.importIges(str(path))            # type: ignore[attr-defined]
                temporary_directory = tempfile.TemporaryDirectory(
                    prefix='metaclaw-flowform-cad-',
                )
                tmp = Path(temporary_directory.name) / 'tessellated.stl'
                cq.exporters.export(shape, str(tmp))
                mesh_path = tmp
            except ImportError as e:
                raise ImportError(
                    'STEP/IGES support requires `cadquery` — '
                    'pip install cadquery'
                ) from e
        else:
            mesh_path = path

        # --- mesh voxelisation via trimesh --------------------------------
        try:
            import trimesh                                             # type: ignore
        except ImportError as e:
            raise ImportError(
                'CAD/mesh support requires `trimesh` — pip install trimesh'
            ) from e

        try:
            mesh = trimesh.load(str(mesh_path), force='mesh')
        finally:
            if temporary_directory is not None:
                temporary_directory.cleanup()
        if mesh.is_empty:
            return cls()
        if scale != 1.0:
            mesh.apply_scale(scale)

        extents = np.asarray(mesh.extents, dtype=float)
        if extents.shape != (3,) or not np.isfinite(extents).all():
            raise _validation_error('map3d.cad', 'mesh extents must be finite 3D values')
        if np.any(extents > 2.0 * MAX_COORDINATE_ABS_M):
            raise _validation_error('map3d.cad', 'mesh extent exceeds coordinate limits')
        voxel_dimensions = [
            max(int(math.ceil(float(extent) / voxel_m)), 1)
            for extent in extents
        ]
        estimated_voxels = math.prod(voxel_dimensions)
        if estimated_voxels > MAX_CAD_VOXELS:
            raise _validation_error(
                'map3d.cad',
                f'voxel grid estimate {estimated_voxels:,} exceeds the '
                f'{MAX_CAD_VOXELS:,}-voxel limit',
            )

        vox = mesh.voxelized(pitch=voxel_m).fill()
        # ``points`` are voxel centroids in world coords.
        centres = np.asarray(vox.points)
        if centres.size == 0:
            return cls()
        if len(centres) > max_boxes:
            raise _validation_error(
                'map3d.cad',
                f'voxelization produced {len(centres):,} boxes; '
                f'limit is {max_boxes:,}',
            )
        half = voxel_m / 2.0
        boxes = [
            {'min': (c - half).tolist(), 'max': (c + half).tolist()}
            for c in centres
        ]
        return cls(boxes=boxes)

    @staticmethod
    def _ray_aabb(p1, p2, lo, hi, eps: float = 1e-3
                  ) -> bool:
        """Slab test: True if the interior of segment p1→p2 crosses the AABB.

        Endpoints touching the AABB surface (within ``eps``) do not count as
        blocked — this keeps wall-mounted reflectors from self-occluding.
        """
        p1a = np.asarray(p1, dtype=float)
        p2a = np.asarray(p2, dtype=float)
        d = p2a - p1a
        tmin, tmax = 0.0, 1.0
        for k in range(3):
            if abs(d[k]) < 1e-9:
                if p1a[k] < lo[k] - eps or p1a[k] > hi[k] + eps:
                    return False
                continue
            t1 = (lo[k] - p1a[k]) / d[k]
            t2 = (hi[k] - p1a[k]) / d[k]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1); tmax = min(tmax, t2)
            if tmin > tmax:
                return False
        # Require an interior crossing of finite length, not just a touch.
        return (tmax - tmin) > eps and tmin < 1.0 - eps and tmax > eps

    def is_blocked(self, p1, p2) -> bool:
        for b in self.boxes:
            if self._ray_aabb(p1, p2, b['min'], b['max']):
                return True
        return False

    def auto_candidates(self, height_m: float = 2.4, stride_m: float = 1.5,
                        offset_m: float = 0.05
                        ) -> list[MetasurfaceCandidate]:
        """Generate candidate MTS on box faces, dropping panels that would sit
        on the *exterior* of perimeter walls (i.e., outside the building
        envelope) so the visualization and optimizer don't see phantom MTSs
        floating outside the room."""
        height_m = _finite_number(
            height_m, 'mts_height_m', minimum=-MAX_COORDINATE_ABS_M,
            maximum=MAX_COORDINATE_ABS_M,
        )
        stride_m = _finite_number(
            stride_m, 'mts_stride_m', minimum=1e-3, maximum=10_000.0,
        )
        offset_m = _finite_number(
            offset_m, 'mts_offset_m', minimum=0.0, maximum=10_000.0,
        )
        if not self.boxes:
            return []
        # Building envelope: AABB of the union of all wall boxes.
        env_lo = np.min([np.asarray(b['min'], dtype=float) for b in self.boxes], axis=0)
        env_hi = np.max([np.asarray(b['max'], dtype=float) for b in self.boxes], axis=0)
        eps = 1e-3

        out: list[MetasurfaceCandidate] = []
        for b in self.boxes:
            lo = np.asarray(b['min'], dtype=float)
            hi = np.asarray(b['max'], dtype=float)
            for axis in (0, 1):                            # x and y faces only
                for face in (lo[axis], hi[axis]):
                    sgn = -1.0 if face == lo[axis] else 1.0
                    other = 1 - axis
                    o0, o1 = lo[other], hi[other]
                    n = max(int(round((o1 - o0) / stride_m)), 1)
                    if n + 1 > MAX_CANDIDATES - len(out):
                        raise _validation_error(
                            'candidate_mts',
                            f'auto-generation exceeds the {MAX_CANDIDATES:,}-candidate limit',
                        )
                    for t in np.linspace(o0, o1, n + 1):
                        pos = [0.0, 0.0, float(height_m)]
                        pos[axis] = float(face) + sgn * offset_m
                        pos[other] = float(t)
                        normal = [0.0, 0.0, 0.0]; normal[axis] = sgn
                        # Drop candidates outside the building envelope.
                        if (pos[0] < env_lo[0] + eps or pos[0] > env_hi[0] - eps
                                or pos[1] < env_lo[1] + eps or pos[1] > env_hi[1] - eps):
                            continue
                        # Drop candidates inside another wall (e.g. between
                        # close objects). Test point a hair in front of the
                        # panel — it must be in free space.
                        front = (pos[0] + normal[0] * 0.02,
                                 pos[1] + normal[1] * 0.02,
                                 pos[2])
                        inside_other = False
                        for ob in self.boxes:
                            if ob is b:
                                continue
                            olo, ohi = ob['min'], ob['max']
                            if (olo[0] - eps <= front[0] <= ohi[0] + eps
                                and olo[1] - eps <= front[1] <= ohi[1] + eps
                                and olo[2] - eps <= front[2] <= ohi[2] + eps):
                                inside_other = True
                                break
                        if inside_other:
                            continue
                        out.append(MetasurfaceCandidate(
                            position=(pos[0], pos[1], pos[2]),
                            normal=(normal[0], normal[1], normal[2]),
                        ))
                        if len(out) > MAX_CANDIDATES:
                            raise _validation_error(
                                'candidate_mts',
                                f'auto-generation exceeds the {MAX_CANDIDATES:,}-candidate limit',
                            )
        return out


@dataclass
class InterferenceSource:
    """A co-existing AP (or its planned beam) that may interfere (Eq. 8)."""
    position: tuple[float, float, float]
    beam_azimuth_rad: float = 0.0
    tx_power_dbm: float = 20.0

    def __post_init__(self) -> None:
        self.position = _vector(self.position, 'interference.position', 3)  # type: ignore[assignment]
        self.beam_azimuth_rad = _finite_number(
            self.beam_azimuth_rad, 'interference.beam_azimuth_rad',
            minimum=-100.0 * math.pi, maximum=100.0 * math.pi,
        )
        self.tx_power_dbm = _finite_number(
            self.tx_power_dbm, 'interference.tx_power_dbm',
            minimum=-300.0, maximum=300.0,
        )


@dataclass
class SceneInputs:
    ap_position: tuple[float, float, float]
    ap_beams: Sequence[tuple[float, float]]                # (azimuth, elevation) rad
    candidate_mts: list[MetasurfaceCandidate]
    user_locations: list[tuple[float, float, float]]
    user_orientations_deg: Sequence[float] = (0.0, 120.0, 240.0)
    # ``budget_total`` and ``budget_major`` are SOFT caps:
    #   - if the cap suffices to reach ``coverage_target``, the optimiser
    #     stops there and prunes redundant panels (Section "least-MTS plan").
    #   - if the cap is not enough to hit the target, it is *relaxed* and
    #     the optimiser keeps adding panels by max-marginal-coverage greedy
    #     until coverage stops improving.
    # Set the cap large (or None) to let the optimiser pick the smallest
    # plan that achieves the target.
    budget_total: int | None = 16                          # K in the paper (soft)
    budget_major: int | None = 5                           # major-flow soft cap
    coverage_target: float = 1.0                           # 1.0 ⇒ aim for 100 %
    frequency_hz: float = DEFAULT_FREQ_HZ
    snr_threshold_db: float = -68.0                        # 802.11ad/ay min RSS
    rx_fov_deg: float = 120.0
    map2d: Map2D | None = None                             # optional floor plan
    map3d: Map3D | None = None                             # optional 3D boxes
    diversity_alpha_rx: float = 1.0                        # § 6.2 Eq. 7 (1.0 = neutral)
    diversity_alpha_tx: float = 1.0
    # When True and a Map3D is provided, FlowFormOptimizer wraps the
    # channel model in ``RaytraceChannelModel`` (Sionna RT). Material-aware
    # Fresnel transmission and 1- to N-bounce reflections per ITU-R P.2040-3
    # replace the simplified FSPL+binary-blockage path gain. Slower per
    # query but matches the paper's § 7 channel model.
    use_raytracer: bool = False
    raytracer_max_depth: int = 2
    # 50 k samples × max_depth 2 is the largest combination that compiles
    # reliably under Dr.Jit 1.3 + LLVM JIT on AVX-512-capable Intel CPUs
    # without hitting an LLVM symbol-materialisation bug
    # ("could not resolve symbol: __ymm@..."). 100 k still works for many
    # scenes but crashes the JIT on some; keep 50 k as the safe default.
    raytracer_num_samples: int = 50_000
    raytracer_default_material: str = 'concrete'
    # ``free_placement`` lifts the assumption that MTSs must sit on a
    # discrete pre-defined candidate list. When True the optimizer:
    #   1. Densifies the auto-generated wall grid (small ``mts_stride_m``).
    #   2. Adds geometric mirror-image candidates per (AP, user) pair —
    #      the single-bounce specular optimum on every wall face.
    #   3. Drops the ``budget_total`` / ``budget_major`` caps and keeps
    #      every panel whose marginal rate gain exceeds a small floor.
    free_placement: bool = False
    free_placement_stride_m: float = 0.5
    free_placement_min_marginal_bps_hz: float = 0.02
    # Major-flow chain planning knobs (§ 5.3).
    # Hop budget per chain (extensions after the AP-seed). Default matches
    # the paper's typical 3–4 hop chains; raise for long corridors with a
    # dense candidate set. Going too deep without enough well-placed
    # candidates pulls in panels that don't focus well and hurts rate.
    major_max_hops: int = 3
    # Half-angle (deg) of the AP-side cone used to seed each chain.
    major_seed_cone_deg: float = 60.0
    # Stop extending a chain once its tail is within this many metres of
    # the bottleneck centroid (the chain has reached the user region).
    major_chain_terminate_dist_m: float = 1.5
    interference_sources: list[InterferenceSource] = field(default_factory=list)
    sinr_threshold_db: float = 5.0                         # γ in Eq. 8
    tx_power_dbm: float = 20.0                             # AP transmit power
    noise_floor_dbm: float = -80.0                         # receiver noise (Pt − N gives SNR_SCALE)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate and normalize programmatic and YAML-created scenes.

        This is intentionally repeatable. Callers can mutate dataclass fields
        after construction, so the optimizer validates again at execution.
        """
        self.ap_position = _vector(self.ap_position, 'ap_position', 3)  # type: ignore[assignment]

        if (not isinstance(self.ap_beams, (list, tuple))
                or isinstance(self.ap_beams, (str, bytes))):
            raise _validation_error('ap_beams', 'must be an array')
        if not 1 <= len(self.ap_beams) <= 360:
            raise _validation_error('ap_beams', 'must contain 1..360 beams')
        self.ap_beams = [
            _vector(beam, f'ap_beams[{index}]', 2,
                    max_abs=100.0 * math.pi)
            for index, beam in enumerate(self.ap_beams)
        ]

        if not isinstance(self.candidate_mts, list):
            raise _validation_error('candidate_mts', 'must be an array')
        if not 1 <= len(self.candidate_mts) <= MAX_CANDIDATES:
            raise _validation_error(
                'candidate_mts',
                f'must contain 1..{MAX_CANDIDATES:,} candidates',
            )
        for index, candidate in enumerate(self.candidate_mts):
            if not isinstance(candidate, MetasurfaceCandidate):
                raise _validation_error(
                    f'candidate_mts[{index}]',
                    'must be a MetasurfaceCandidate',
                )
            candidate.__post_init__()
        fabrication_cells = sum(
            candidate.n_elements * candidate.n_elements
            for candidate in self.candidate_mts
        )
        if fabrication_cells > MAX_FABRICATION_CELLS:
            raise _validation_error(
                'candidate_mts',
                f'{fabrication_cells:,} fabrication cells exceed the '
                f'{MAX_FABRICATION_CELLS:,}-cell scene limit',
            )

        if not isinstance(self.user_locations, list):
            raise _validation_error('user_locations', 'must be an array')
        if not 1 <= len(self.user_locations) <= MAX_USERS:
            raise _validation_error(
                'user_locations', f'must contain 1..{MAX_USERS:,} users',
            )
        self.user_locations = [
            _vector(user, f'user_locations[{index}]', 3)
            for index, user in enumerate(self.user_locations)
        ]
        link_pairs = len(self.candidate_mts) * len(self.user_locations)
        if link_pairs > MAX_SCENE_LINK_PAIRS:
            raise _validation_error(
                'scene',
                f'{link_pairs:,} candidate/user pairs exceed the '
                f'{MAX_SCENE_LINK_PAIRS:,}-pair work limit',
            )

        if (not isinstance(self.user_orientations_deg, (list, tuple))
                or isinstance(self.user_orientations_deg, (str, bytes))
                or not self.user_orientations_deg):
            raise _validation_error(
                'user_orientations_deg', 'must be a non-empty array',
            )
        if len(self.user_orientations_deg) > 360:
            raise _validation_error(
                'user_orientations_deg', 'must contain at most 360 values',
            )
        self.user_orientations_deg = tuple(
            _finite_number(value, f'user_orientations_deg[{index}]',
                           minimum=-36_000.0, maximum=36_000.0)
            for index, value in enumerate(self.user_orientations_deg)
        )

        if self.budget_total is not None:
            self.budget_total = _bounded_int(
                self.budget_total, 'budget_total', minimum=0,
                maximum=MAX_CANDIDATES,
            )
        if self.budget_major is not None:
            self.budget_major = _bounded_int(
                self.budget_major, 'budget_major', minimum=0,
                maximum=MAX_CANDIDATES,
            )
        if (self.budget_total is not None and self.budget_major is not None
                and self.budget_major > self.budget_total):
            raise _validation_error(
                'budget_major', 'must not exceed budget_total',
            )

        self.coverage_target = _finite_number(
            self.coverage_target, 'coverage_target',
            minimum=0.0, maximum=1.0,
        )
        self.frequency_hz = _finite_number(
            self.frequency_hz, 'frequency_hz',
            minimum=1e6, maximum=10e12,
        )
        self.snr_threshold_db = _finite_number(
            self.snr_threshold_db, 'snr_threshold_db',
            minimum=-300.0, maximum=300.0,
        )
        self.rx_fov_deg = _finite_number(
            self.rx_fov_deg, 'rx_fov_deg',
            minimum=1e-6, maximum=180.0,
        )
        if self.map2d is not None and not isinstance(self.map2d, Map2D):
            raise _validation_error('map2d', 'must be a Map2D instance or null')
        if self.map3d is not None and not isinstance(self.map3d, Map3D):
            raise _validation_error('map3d', 'must be a Map3D instance or null')
        if self.map2d is not None:
            self.map2d.__post_init__()
        if self.map3d is not None:
            self.map3d.__post_init__()

        self.diversity_alpha_rx = _finite_number(
            self.diversity_alpha_rx, 'diversity_alpha_rx',
            minimum=1e-6, maximum=100.0,
        )
        self.diversity_alpha_tx = _finite_number(
            self.diversity_alpha_tx, 'diversity_alpha_tx',
            minimum=1e-6, maximum=100.0,
        )
        self.use_raytracer = _strict_bool(
            self.use_raytracer, 'use_raytracer',
        )
        self.raytracer_max_depth = _bounded_int(
            self.raytracer_max_depth, 'raytracer_max_depth', minimum=0,
            maximum=MAX_RAYTRACER_DEPTH,
        )
        self.raytracer_num_samples = _bounded_int(
            self.raytracer_num_samples, 'raytracer_num_samples', minimum=1,
            maximum=MAX_RAYTRACER_SAMPLES,
        )
        self.raytracer_default_material = _safe_material_name(
            self.raytracer_default_material,
            'raytracer_default_material',
        )
        self.free_placement = _strict_bool(
            self.free_placement, 'free_placement',
        )
        self.free_placement_stride_m = _finite_number(
            self.free_placement_stride_m, 'free_placement_stride_m',
            minimum=1e-3, maximum=10_000.0,
        )
        self.free_placement_min_marginal_bps_hz = _finite_number(
            self.free_placement_min_marginal_bps_hz,
            'free_placement_min_marginal_bps_hz', minimum=0.0,
            maximum=1_000_000.0,
        )
        self.major_max_hops = _bounded_int(
            self.major_max_hops, 'major_max_hops', minimum=0,
            maximum=MAX_MAJOR_HOPS,
        )
        self.major_seed_cone_deg = _finite_number(
            self.major_seed_cone_deg, 'major_seed_cone_deg',
            minimum=1e-6, maximum=180.0,
        )
        self.major_chain_terminate_dist_m = _finite_number(
            self.major_chain_terminate_dist_m,
            'major_chain_terminate_dist_m', minimum=1e-6,
            maximum=MAX_COORDINATE_ABS_M,
        )

        if not isinstance(self.interference_sources, list):
            raise _validation_error(
                'interference_sources', 'must be an array',
            )
        if len(self.interference_sources) > MAX_INTERFERENCE_SOURCES:
            raise _validation_error(
                'interference_sources',
                f'exceeds the {MAX_INTERFERENCE_SOURCES:,}-source limit',
            )
        for index, source in enumerate(self.interference_sources):
            if not isinstance(source, InterferenceSource):
                raise _validation_error(
                    f'interference_sources[{index}]',
                    'must be an InterferenceSource',
                )
            source.__post_init__()
        self.sinr_threshold_db = _finite_number(
            self.sinr_threshold_db, 'sinr_threshold_db',
            minimum=-300.0, maximum=300.0,
        )
        self.tx_power_dbm = _finite_number(
            self.tx_power_dbm, 'tx_power_dbm',
            minimum=-300.0, maximum=300.0,
        )
        self.noise_floor_dbm = _finite_number(
            self.noise_floor_dbm, 'noise_floor_dbm',
            minimum=-300.0, maximum=300.0,
        )


@dataclass
class BeamArm:
    """Sparse parametric beam representation (§ 5.2): 4 params per arm."""
    steer_azimuth_rad: float
    beamwidth_coef: float                                  # quadratic coef (focus)
    amplitude: float                                       # in [0, 1]
    phase: float                                           # rad


@dataclass
class MTSPattern:
    arms: list[BeamArm] = field(default_factory=list)
    focal_distance_m: float | None = None                  # for major flow
    element_heights_m: np.ndarray | None = None            # filled at fabrication


@dataclass
class FlowFormResult:
    selected_idx: list[int]
    role: dict[int, str]                                   # 'major' / 'interface' / 'minor'
    patterns: dict[int, MTSPattern]
    average_rate_bps_hz: float
    coverage_ratio: float
    # Budget bookkeeping — what the user asked for vs what the optimiser
    # actually used. ``budget_total`` and ``budget_major`` are the soft caps
    # that came in via SceneInputs (None ⇒ unconstrained). The "used" fields
    # are the actual MTS counts in the final plan after the
    # extend-for-coverage and redundancy-prune passes in ``run()``.
    budget_total: int | None = None
    budget_major: int | None = None
    used_total: int = 0
    used_major: int = 0
    used_interface: int = 0
    used_minor: int = 0


# ---------------------------------------------------------------------------
# Channel model (replaceable with ray tracer)
# ---------------------------------------------------------------------------

class ChannelModel:
    def __init__(self, frequency_hz: float = DEFAULT_FREQ_HZ,
                 map2d: Map2D | None = None, map3d: Map3D | None = None,
                 blockage_attenuation_db: float = 30.0,
                 mts_fov_half_deg: float = 85.0,
                 elem_pattern_q: float = 1.0):
        """Channel model with a *front-hemisphere* FoV gate and a smooth
        element-pattern attenuation ``cos^q(θ)``.

        Earlier versions used a hard ±60° 3D cone that conflated azimuth
        deviation with elevation drop — wall-mounted panels at ceiling
        height saw floor users fall *out* of the cone purely from the
        vertical Δz, even when geometrically in front of the panel. The
        physically correct behaviour is:

          1. Hard binary gate: panel can only redirect rays in its front
             hemisphere (default cutoff 85° to leave a tiny grazing margin).
          2. Smooth attenuation: `cos^q(θ_in) · cos^q(θ_out)` per the
             standard element-pattern of half-wavelength patch elements
             (q ≈ 1 ⇒ Lambertian-ish, q = 1.5 sharper).

        ``mts_fov_half_deg`` now defaults to 85° (front-hemisphere with a
        5° grazing margin); the smooth pattern carries the directional
        roll-off, not the hard cutoff.
        """
        frequency_hz = _finite_number(
            frequency_hz, 'frequency_hz', minimum=1e6, maximum=10e12,
        )
        if map2d is not None and not isinstance(map2d, Map2D):
            raise _validation_error('map2d', 'must be a Map2D instance or null')
        if map3d is not None and not isinstance(map3d, Map3D):
            raise _validation_error('map3d', 'must be a Map3D instance or null')
        blockage_attenuation_db = _finite_number(
            blockage_attenuation_db, 'blockage_attenuation_db',
            minimum=0.0, maximum=300.0,
        )
        mts_fov_half_deg = _finite_number(
            mts_fov_half_deg, 'mts_fov_half_deg',
            minimum=1e-6, maximum=90.0,
        )
        elem_pattern_q = _finite_number(
            elem_pattern_q, 'elem_pattern_q', minimum=0.0, maximum=100.0,
        )
        self.f = frequency_hz
        self.wavelength = C0 / frequency_hz
        self.k0 = 2 * math.pi / self.wavelength
        self.map2d = map2d
        self.map3d = map3d
        self.block_lin = 10 ** (-blockage_attenuation_db / 10.0)
        self.fov_cos = math.cos(math.radians(mts_fov_half_deg))
        self.elem_q = float(elem_pattern_q)

    def _cos_to_panel(self, mts: 'MetasurfaceCandidate', point) -> float:
        """Return n̂ · v̂ where v̂ is the unit vector mts → point. Returns
        +1 when ``mts.normal`` is unspecified (degenerate panel)."""
        n = np.asarray(mts.normal, dtype=float)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            return 1.0
        n = n / nn
        v = np.asarray(point, dtype=float) - np.asarray(mts.position, dtype=float)
        vn = float(np.linalg.norm(v))
        if vn < 1e-9:
            return 0.0
        return float(np.dot(n, v / vn))

    def in_fov(self, mts: 'MetasurfaceCandidate', point) -> bool:
        """Hard front-hemisphere check. Returns True iff ``point`` is in
        front of ``mts`` (with a small grazing margin)."""
        return self._cos_to_panel(mts, point) >= self.fov_cos

    def elem_factor(self, mts: 'MetasurfaceCandidate', point) -> float:
        """Smooth element-pattern attenuation cos^q(θ). Zero behind the
        panel; smoothly tapers off-broadside in the front hemisphere."""
        c = self._cos_to_panel(mts, point)
        if c <= 0.0:
            return 0.0
        return c ** self.elem_q

    @staticmethod
    def _dist(a, b) -> float:
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    def is_blocked(self, p1, p2) -> bool:
        if self.map3d is not None and self.map3d.is_blocked(p1, p2):
            return True
        if self.map2d is not None and self.map2d.is_blocked(p1, p2):
            return True
        return False

    def fspl_linear(self, d_m: float) -> float:
        if d_m <= 1e-6:
            return 1.0
        return (self.wavelength / (4 * math.pi * d_m)) ** 2

    def _mts_aperture_focus_gain(self, mts: MetasurfaceCandidate,
                                 d_in: float, d_out: float,
                                 focal: float | None) -> float:
        """Aperture × focusing component of the MTS reradiation gain.

        Computes the panel's coherent-aperture link gain *without* the
        beam-arm pattern factor (callers multiply that separately so the
        same routine can serve both ``mts_gain_linear`` and the LAHC
        inline gain — the latter substitutes a height-driven array
        factor for the arm factor).

        Far-field branch: ``η · 4π·A/λ²`` × Gaussian ``focus_factor`` —
        unchanged from the simplified model.

        Near-field branch (paper §4.1, §5.3): when *both* d_in and d_out
        lie within the Fresnel distance ``2·D²/λ`` the panel acts as a
        coherent lens that compensates the spherical wavefront. The link
        budget transitions from the multiplicative ``(d_in·d_out)²`` to
        the additive ``(d_in+d_out)²``, equivalent to a single LoS link
        of length ``d_in+d_out``. The required gain multiplier on the
        existing FSPL₍in₎·G·FSPL₍out₎ structure is
            ``(4π·f_eff/λ)²``  with  f_eff = d_in·d_out/(d_in+d_out)
        — exactly the lens-equation focal. Matched against the
        configured ``focal`` via a Gaussian quality factor so off-focus
        relays smoothly degrade back to far-field.

        A linear ramp on ``min(d_in, d_out)/Fresnel`` over (0.5, 1.0)
        smoothes the radiating-near-field → Fraunhofer transition so the
        gain is C¹ across the boundary.
        """
        a = mts.n_elements * mts.element_spacing_m
        A_mts = a * a                                   # m²
        lam = self.wavelength
        # Far-field aperture gain (unchanged baseline).
        G_ff = (4.0 * math.pi * A_mts) / (lam * lam)

        # Standard far-field focus_factor (Gaussian around lens equation).
        if focal is None or focal <= 0:
            focus_factor_ff = 1.0
            focus_quality_nf = 0.0
            focal_inv = None
        else:
            target_ff = 1.0 / max(d_in, 1e-3) + 1.0 / max(d_out, 1e-3)
            focus_match = math.exp(-((1.0 / focal - target_ff) ** 2)
                                   * A_mts * 1e3)
            focus_factor_ff = 0.5 + 0.5 * focus_match
            # Near-field focus quality: same form (it peaks at the same
            # focal length — lens equation is f_eff = 1/target_ff).
            focus_quality_nf = focus_match
            focal_inv = 1.0 / focal

        # Fresnel distance and smooth NF↔FF interpolation factor.
        # nf_weight = 1.0 deep in NF, 0.0 deep in FF, linear in between.
        fresnel = 2.0 * A_mts / lam
        if focal is not None and focal > 0 and fresnel > 0:
            def _nf_w(d: float) -> float:
                r = d / fresnel
                if r <= 0.5:
                    return 1.0
                if r >= 1.0:
                    return 0.0
                return 2.0 * (1.0 - r)                   # linear ramp on (0.5, 1)
            nf_weight = min(_nf_w(d_in), _nf_w(d_out)) * focus_quality_nf
        else:
            nf_weight = 0.0

        if nf_weight > 0.0:
            # Coherent-lens boost: (4π·f_eff/λ)² over the FF aperture gain.
            f_eff = (d_in * d_out) / max(d_in + d_out, 1e-6)
            nf_boost = (4.0 * math.pi * f_eff / lam) ** 2
            # Smooth interp between FF (boost=1) and NF (boost=nf_boost).
            boost = 1.0 + nf_weight * (nf_boost - 1.0)
            gain = G_ff * boost
        else:
            gain = G_ff * focus_factor_ff

        return mts.efficiency * gain

    def mts_gain_linear(self, mts: MetasurfaceCandidate, d_in: float, d_out: float,
                        focal: float | None,
                        pattern: 'MTSPattern | None' = None,
                        out_azimuth: float | None = None) -> float:
        """Aperture × focusing × beam-arm steering gain (paper § 5.2 + § 5.3).

        Splits into two factors:

        - ``_mts_aperture_focus_gain``: aperture + focusing. In the
          near-field of both endpoints this includes the coherent-lens
          ``(4π·f_eff/λ)²`` boost from § 4.1 / § 5.3 that converts the
          link budget from multiplicative to additive distances —
          *the* mechanism the paper relies on to beat 60 GHz path loss.
        - beam-arm pattern factor: § 5.2 quadratic-phase beam summed
          across arms. ``out_azimuth`` is the world-frame azimuth from
          the panel toward the next node.
        """
        # Beam-arm pattern factor (§ 5.2).
        arm_factor = 1.0
        if pattern is not None and pattern.arms and out_azimuth is not None:
            total_amp = sum(max(arm.amplitude, 0.0) ** 2 for arm in pattern.arms)
            if total_amp <= 0:
                arm_factor = 0.0
            else:
                acc = 0.0
                for arm in pattern.arms:
                    da = math.atan2(math.sin(out_azimuth - arm.steer_azimuth_rad),
                                    math.cos(out_azimuth - arm.steer_azimuth_rad))
                    c = max(arm.beamwidth_coef, 1e-3)
                    acc += (arm.amplitude ** 2) * math.exp(-c * da * da)
                arm_factor = acc / total_amp
        return self._mts_aperture_focus_gain(mts, d_in, d_out, focal) * arm_factor

    def _blockage_factor(self, p1, p2) -> float:
        return self.block_lin if self.is_blocked(p1, p2) else 1.0

    def _segment_gain(self, p1, p2) -> float:
        """Linear path gain of a free-space segment p1→p2 including FSPL
        and any environmental attenuation (binary blockage in this base
        class). Subclasses (e.g. ``RaytraceChannelModel``) override this
        to use a real ray tracer with material-aware Fresnel transmission
        and reflection per ITU-R P.2040-3."""
        d = self._dist(p1, p2)
        return self.fspl_linear(d) * self._blockage_factor(p1, p2)

    @staticmethod
    def _azimuth(p_from, p_to) -> float:
        v = np.asarray(p_to, dtype=float) - np.asarray(p_from, dtype=float)
        return math.atan2(float(v[1]), float(v[0]))

    def path_gain_via(self, ap, mts: MetasurfaceCandidate, rx, focal=None,
                      pattern: 'MTSPattern | None' = None) -> float:
        # Hard front-hemisphere gate: a panel cannot redirect a ray that
        # hits its back. Smooth off-broadside fall-off is in elem_factor.
        if not (self.in_fov(mts, ap) and self.in_fov(mts, rx)):
            return 0.0
        d1 = self._dist(ap, mts.position)
        d2 = self._dist(mts.position, rx)
        out_az = self._azimuth(mts.position, rx)
        elem = self.elem_factor(mts, ap) * self.elem_factor(mts, rx)
        seg_in = self._segment_gain(ap, mts.position)
        seg_out = self._segment_gain(mts.position, rx)
        return (seg_in
                * self.mts_gain_linear(mts, d1, d2, focal, pattern, out_az)
                * elem
                * seg_out)

    def path_gain_chain(self, ap, chain: list[MetasurfaceCandidate], rx,
                        focals: list[float | None],
                        patterns: 'list[MTSPattern | None] | None' = None) -> float:
        """Multi-hop AP → chain[0] → ... → chain[-1] → Rx (§ 4.1).

        Each MTS sees an incident ray from the previous node and emits toward
        the next; both directions must lie within the panel's FoV, and any
        segment that crosses obstacles attenuates by ``block_lin``. This
        mirrors the behaviour of ``path_gain_via`` so that single-hop and
        multi-hop link budgets are computed consistently.
        """
        if not chain:
            return 0.0
        nodes = [ap] + [m.position for m in chain] + [rx]
        if patterns is None:
            patterns = [None] * len(chain)
        gain = 1.0
        for i, m in enumerate(chain):
            prev_node = nodes[i]
            next_node = nodes[i + 2]
            # Hard front-hemisphere gate (back of panel can't relay).
            if not (self.in_fov(m, prev_node) and self.in_fov(m, next_node)):
                return 0.0
            d_in = self._dist(prev_node, m.position)
            d_out = self._dist(m.position, next_node)
            out_az = self._azimuth(m.position, next_node)
            elem = self.elem_factor(m, prev_node) * self.elem_factor(m, next_node)
            gain *= self.mts_gain_linear(m, d_in, d_out, focals[i],
                                         patterns[i], out_az) * elem
        for i in range(len(nodes) - 1):
            gain *= self._segment_gain(nodes[i], nodes[i + 1])
        return gain

    # --- height-driven phase pattern ----------------------------------
    def heights_to_arm_factor(self, mts: MetasurfaceCandidate,
                              heights_m: np.ndarray, target_az: float,
                              n_test: int = 5) -> float:
        """Compute beam-pattern gain at ``target_az`` from element heights.

        Uses a 1D linear-array model along the panel's tangent: each unit cell
        contributes phase shift φ_n proportional to height, plus the
        propagation phase. The relative array-factor magnitude at the target
        angle, normalised by its peak across a small azimuth sweep, gives the
        height-dependent component used by Algorithm 3 (§ 7).
        """
        n_total = mts.n_elements * mts.n_elements
        h = np.asarray(heights_m, dtype=float).reshape(-1)[:n_total]
        if h.size == 0:
            return 1.0
        # Reduce to row average (1D model).
        side = mts.n_elements
        if h.size == side * side:
            h = h.reshape(side, side).mean(axis=0)
        # Phase per element from height (paper Eq. 25 small-angle approx).
        phi = (4 * math.pi / self.wavelength) * h * 2.57 ** 0.5
        n_axis = np.arange(h.size)
        d = mts.element_spacing_m
        # Test azimuths around panel normal — pick peak.
        normal = np.asarray(mts.normal, dtype=float)
        n_az = math.atan2(float(normal[1]), float(normal[0]))
        # Relative angle from panel normal at target.
        rel_target = math.atan2(math.sin(target_az - n_az),
                                math.cos(target_az - n_az))
        sweep = np.linspace(-math.pi / 3, math.pi / 3, n_test * 4 + 1)
        af_peak = 1e-30
        for s in sweep:
            psi = self.k0 * d * math.sin(s)
            af = np.abs(np.sum(np.exp(1j * (phi - psi * n_axis)))) / max(h.size, 1)
            if af > af_peak:
                af_peak = af
        psi_t = self.k0 * d * math.sin(rel_target)
        af_t = np.abs(np.sum(np.exp(1j * (phi - psi_t * n_axis)))) / max(h.size, 1)
        return float((af_t / af_peak) ** 2)


# ---------------------------------------------------------------------------
# Algorithm 1 — FlowForm optimizer
# ---------------------------------------------------------------------------

class FlowFormOptimizer:
    def __init__(self, inputs: SceneInputs, *, seed: int = 0,
                 anneal_steps: int = 12, lahc_evals: int = 1000):
        if not isinstance(inputs, SceneInputs):
            raise _validation_error('inputs', 'must be a SceneInputs instance')
        inputs.validate()
        seed = _bounded_int(seed, 'seed', minimum=0, maximum=2**63 - 1)
        anneal_steps = _bounded_int(
            anneal_steps, 'anneal_steps', minimum=1,
            maximum=MAX_ANNEAL_STEPS,
        )
        lahc_evals = _bounded_int(
            lahc_evals, 'lahc_evals', minimum=1,
            maximum=MAX_LAHC_EVALS,
        )
        link_evaluations = (
            len(inputs.candidate_mts) * len(inputs.user_locations)
            * anneal_steps
        )
        if link_evaluations > MAX_ANNEAL_LINK_EVALUATIONS:
            raise _validation_error(
                'anneal_steps',
                f'scene requires {link_evaluations:,} annealed link evaluations; '
                f'limit is {MAX_ANNEAL_LINK_EVALUATIONS:,}',
            )
        largest_panel_cells = max(
            candidate.n_elements * candidate.n_elements
            for candidate in inputs.candidate_mts
        )
        lahc_cell_evaluations = largest_panel_cells * lahc_evals
        if lahc_cell_evaluations > MAX_LAHC_CELL_EVALUATIONS:
            raise _validation_error(
                'lahc_evals',
                f'panel requires {lahc_cell_evaluations:,} cell evaluations; '
                f'limit is {MAX_LAHC_CELL_EVALUATIONS:,}',
            )
        self.inp = inputs
        self.ch = self._build_channel(inputs)
        self.rng = np.random.default_rng(seed)
        self.anneal_steps = anneal_steps
        self.lahc_evals = lahc_evals
        # Major-flow chains in deployment order: each chain is a list of MTS
        # indices [m0, m1, ..., m_k] where m0 is the AP-facing relay and m_k
        # is the interface MTS that hands off to users via fan beam (§ 4.2).
        # Populated by _major_flow / _select_interfaces.
        self._major_chains: list[list[int]] = []
        # For each MTS index, its chain (if any) and position within the chain;
        # used to evaluate multi-hop path gain via path_gain_chain (§ 4.1).
        self._chain_of: dict[int, tuple[int, int]] = {}

    @staticmethod
    def _build_channel(inputs: SceneInputs) -> ChannelModel:
        """Build the channel model. If ``inputs.use_raytracer`` is set,
        return a Sionna RT-backed model — and if only a Map2D is available,
        auto-extrude it to a Map3D first so the ray tracer can run on every
        scene. Explicit ray-tracing requests fail closed; dependency, version,
        scene, and execution failures are never relabelled as analytical
        results."""
        if getattr(inputs, 'use_raytracer', False):
            map3d = inputs.map3d
            if map3d is None and inputs.map2d is not None:
                # Auto-extrude 2D occupancy to vertical walls (3 m default
                # ceiling height) so 2D-only configs still benefit from the
                # raytracer with material-aware Fresnel transmission.
                map3d = Map3D.from_map2d(
                    inputs.map2d, wall_height_m=3.0,
                    default_material=getattr(
                        inputs, 'raytracer_default_material', 'concrete'),
                )
            if map3d is None:
                raise _validation_error(
                    'use_raytracer', 'requires map2d or map3d geometry',
                )
            from .sionna_rt_channel import RaytraceChannelModel
            return RaytraceChannelModel(
                frequency_hz=inputs.frequency_hz,
                map3d=map3d,
                map2d=inputs.map2d,
                max_depth=getattr(inputs, 'raytracer_max_depth', 2),
                num_samples=getattr(inputs, 'raytracer_num_samples', 50_000),
                default_material=getattr(
                    inputs, 'raytracer_default_material', 'concrete'),
            )
        return ChannelModel(inputs.frequency_hz,
                            map2d=inputs.map2d, map3d=inputs.map3d)

    # -- public entry point ------------------------------------------------
    def run(self) -> FlowFormResult:
        self._build_confluence_model()                       # § 7
        self._abstract_patterns()                            # § 5.2

        major_idx, interface_idx = self._major_flow()        # § 5.3
        minor_idx, patterns = self._minor_flow_apro(         # § 5.4
            major_idx=major_idx, interface_idx=interface_idx,
        )

        selected = list(dict.fromkeys(major_idx + interface_idx + minor_idx))
        fixed_role = list(dict.fromkeys(major_idx + interface_idx))
        target_cov = float(self.inp.coverage_target)

        # 1) If the budget didn't reach coverage_target, RELAX the cap and
        #    keep adding panels by max-marginal-coverage greedy. The user
        #    asked: "if the budget can't hit 100 % coverage, ignore it."
        selected = self._extend_for_coverage(
            selected, patterns, fixed=fixed_role,
            coverage_target=target_cov,
        )

        # 2) Prune panels that don't contribute meaningful rate. In default
        #    mode (free_placement=False) any rate-neutral panel is dropped
        #    (least-MTS plan). In free_placement mode we keep panels that
        #    contribute >= min_marginal_rate so the result captures *all*
        #    useful placements — answering "where are the best places?".
        min_marg = (self.inp.free_placement_min_marginal_bps_hz
                    if getattr(self.inp, 'free_placement', False) else 0.0)
        selected = self._minimize_redundant(
            selected, patterns, fixed=fixed_role,
            coverage_target=target_cov,
            min_marginal_rate=min_marg,
        )

        role = {i: 'major' for i in major_idx if i in selected}
        role.update({i: 'interface' for i in interface_idx if i in selected})
        for i in selected:
            role.setdefault(i, 'minor')

        # Phase finetuning + fabrication mapping (Alg. 3) — only for the
        # panels that survived pruning.
        for i in selected:
            patterns[i].element_heights_m = self._lahc_fabrication(
                self.inp.candidate_mts[i], patterns[i],
            )

        avg_rate, cov = self._evaluate(selected, patterns)
        used_major = sum(1 for i in selected if role.get(i) == 'major')
        used_iface = sum(1 for i in selected if role.get(i) == 'interface')
        used_minor = sum(1 for i in selected if role.get(i) == 'minor')
        return FlowFormResult(
            selected_idx=selected, role=role, patterns=patterns,
            average_rate_bps_hz=avg_rate, coverage_ratio=cov,
            budget_total=self.inp.budget_total,
            budget_major=self.inp.budget_major,
            used_total=len(selected),
            used_major=used_major,
            used_interface=used_iface,
            used_minor=used_minor,
        )

    # -- preparation -------------------------------------------------------
    def _build_confluence_model(self) -> None:
        # In a full system this loads ray-traced multipath. Here the channel
        # model is analytical and stateless, so nothing to precompute.
        return

    def _abstract_patterns(self) -> None:
        # Beam arms are created on-demand inside the optimizers. Hook left
        # here for parity with Alg. 1 line 3.
        return

    # -- §5.3 Major flow ---------------------------------------------------
    def _major_flow(self) -> tuple[list[int], list[int]]:
        # Step 1: Identify coverage bottlenecks per § 5.3 — users for which
        # the *best achievable* RSS via any direct or single-hop relay is
        # below the link-budget threshold. Each bottleneck carries a deficit
        # (gap in dB) so the chain planner can prioritise the worst ones.
        bottlenecks: list[int] = []
        bottleneck_deficit: dict[int, float] = {}
        cands = self.inp.candidate_mts
        for r_idx, rx in enumerate(self.inp.user_locations):
            # Best direct gain (full segment gain, includes Sionna RT
            # transmission/reflection if the raytracer is enabled).
            best_gain = self.ch._segment_gain(self.inp.ap_position, rx)
            # Best single-hop AP→MTS→Rx (no pattern shaping yet).
            for m in cands:
                g = self.ch.path_gain_via(self.inp.ap_position, m, rx)
                if g > best_gain:
                    best_gain = g
            best_rss = (self.inp.tx_power_dbm
                        + 10 * math.log10(max(best_gain, 1e-30)))
            deficit = (self.inp.snr_threshold_db + 6) - best_rss
            if deficit > 0:
                bottlenecks.append(r_idx)
                bottleneck_deficit[r_idx] = deficit

        # Step 2: Beamforming-aware relay path planning per AP beam sector.
        chains: list[list[int]] = []
        for beam in self.inp.ap_beams:
            chain = self._plan_relay_path(beam, bottlenecks)
            if chain:
                chains.append(chain)

        # Trim chains so the union of all major MTSs respects the budget while
        # preserving each chain's relay order (§ 5.3 chain semantics).
        # ``budget_major`` is a SOFT cap: if it is None, no trim is applied;
        # any extra major MTSs that the post-processing pass deems redundant
        # are dropped later in ``_minimize_redundant``.
        cap = self.inp.budget_major if self.inp.budget_major is not None else float('inf')
        major_set: set[int] = set()
        ordered_chains: list[list[int]] = []
        for chain in chains:
            kept: list[int] = []
            for i in chain:
                if len(major_set) >= cap and i not in major_set:
                    break
                kept.append(i)
                major_set.add(i)
            if kept:
                ordered_chains.append(kept)

        major_idx = sorted(major_set)

        # Step 3: Greedy maximum coverage for interface MTS selection. Each
        # interface MTS terminates a chain — we extend each chain by appending
        # the best fan-out candidate that *receives* from the chain's last
        # major MTS (so the chain order [major..., interface] matches the
        # major–minor flow topology in Fig. 3).
        # Interface count: half the major budget by default, or all viable
        # candidates if budget is unset (post-processing prunes redundant ones).
        if self.inp.budget_major is None:
            iface_k = len(self.inp.candidate_mts)
        else:
            iface_k = max(1, self.inp.budget_major // 2)
        interface_idx = self._greedy_interface_selection(
            major_idx, k=iface_k, anchor_chains=ordered_chains,
        )

        # Persist chain structure so _path_gain / _evaluate can use multi-hop
        # `path_gain_chain` for users served via these flows.
        self._major_chains = ordered_chains
        self._chain_of = {}
        for ci, chain in enumerate(self._major_chains):
            for pos, m in enumerate(chain):
                self._chain_of[m] = (ci, pos)
        return major_idx, interface_idx

    def _plan_relay_path(self, beam, bottleneck_idxs) -> list[int]:
        """§ 5.3 modified shortest-path with FoV-constrained connectivity.

        Each consecutive pair (prev → next) along the chain must satisfy
        the panels' front-hemisphere FoV — the previous panel must be
        able to *emit* toward the next, and the next panel must be able
        to *receive* from the previous. This matches the paper's
        requirement that connectivity between nodes is constrained by
        the angular FoV of each metasurface.
        """
        cands = self.inp.candidate_mts
        if not cands or not bottleneck_idxs:
            return []
        ap = np.asarray(self.inp.ap_position)
        beam_dir = np.array([math.cos(beam[1]) * math.cos(beam[0]),
                             math.cos(beam[1]) * math.sin(beam[0]),
                             math.sin(beam[1])])
        # Seed: candidate within ±60° of the AP beam, with the AP visible
        # in its FoV, ranked by distance / beam-alignment cosine.
        scored = []
        seed_cos = math.cos(math.radians(self.inp.major_seed_cone_deg))
        for i, m in enumerate(cands):
            v = np.asarray(m.position) - ap
            d = float(np.linalg.norm(v) + 1e-9)
            cos_a = float(np.dot(v / d, beam_dir))
            if cos_a < seed_cos:
                continue
            if not self.ch.in_fov(m, self.inp.ap_position):
                continue
            scored.append((d / max(cos_a, 1e-3), i))
        if not scored:
            return []
        scored.sort()
        chain = [scored[0][1]]

        # Greedy hop extension toward the bottleneck centroid, FoV-checked.
        target = np.mean([self.inp.user_locations[b] for b in bottleneck_idxs], axis=0)
        for _ in range(self.inp.major_max_hops):
            last_idx = chain[-1]
            last = cands[last_idx]
            last_pos = np.asarray(last.position)
            best, best_score = None, float('inf')
            for i, m in enumerate(cands):
                if i in chain:
                    continue
                p = np.asarray(m.position)
                step = float(np.linalg.norm(p - last_pos))
                if step < 0.2:
                    continue
                # FoV-feasibility: ``last`` must be able to emit toward
                # ``m``'s position, and ``m`` must be able to receive from
                # ``last``'s position. Otherwise this hop is unphysical.
                if not self.ch.in_fov(last, m.position):
                    continue
                if not self.ch.in_fov(m, last.position):
                    continue
                rem = float(np.linalg.norm(target - p))
                score = step + rem
                if score < best_score:
                    best, best_score = i, score
            if best is None:
                break
            chain.append(best)
            if np.linalg.norm(np.asarray(cands[best].position) - target) < self.inp.major_chain_terminate_dist_m:
                break
        return chain

    def _greedy_interface_selection(self, major_idx, k: int,
                                    anchor_chains: list[list[int]] | None = None
                                    ) -> list[int]:
        """Greedy maximum coverage (§ 5.3): pick interface MTSs that maximise
        marginal user coverage. When ``anchor_chains`` is given, the score
        accounts for the *full* multi-hop link budget AP→chain→interface→Rx,
        so far-away users that single-hop AP→iface→Rx cannot reach are still
        visible to the picker (the chain has done the relay work). Each
        chosen interface is appended to the chain whose tail can geometrically
        deliver signal to it (FoV-checked).
        """
        cands = self.inp.candidate_mts
        chosen: list[int] = []
        pool = [i for i in range(len(cands)) if i not in major_idx]

        def _best_chain_for(iface_idx: int):
            """Return the chain whose tail can FoV-deliver to ``iface_idx``,
            preferring the closest tail. None if no chain can reach it."""
            if not anchor_chains:
                return None
            p_iface = np.asarray(cands[iface_idx].position)
            best_chain, best_d = None, float('inf')
            for chain in anchor_chains:
                if not chain:
                    continue
                tail = cands[chain[-1]]
                if not self.ch.in_fov(tail, p_iface):
                    continue
                if not self.ch.in_fov(cands[iface_idx], tail.position):
                    continue
                d = float(np.linalg.norm(p_iface - np.asarray(tail.position)))
                if d < best_d:
                    best_chain, best_d = chain, d
            return best_chain

        def _coverage(iface_idx: int) -> set[int]:
            """Users reachable via AP → (anchor chain) → iface → user, using
            the full multi-hop ``path_gain_chain``. Lens-equation focals
            f = d_in·d_out/(d_in+d_out) are assigned to every chain panel
            (matching what ``_init_major_pattern`` will set later) so the
            coverage estimate reflects the focused, near-field gain the
            chain is *designed* to deliver — not the unfocused far-field
            fallback. Falls back to direct AP→iface→user when no chain
            anchors this iface."""
            chain = _best_chain_for(iface_idx)
            if chain is None:
                return self._coverage_set(iface_idx, cands[iface_idx])
            full = list(chain) + [iface_idx]
            chain_objs = [cands[m] for m in full]
            nodes = [np.asarray(self.inp.ap_position)] + \
                    [np.asarray(c.position) for c in chain_objs]
            focals: list[float | None] = []
            for i in range(len(chain_objs)):
                d_in = float(np.linalg.norm(nodes[i + 1] - nodes[i]))
                # Penultimate panels focus to the next chain panel; the
                # tail (=iface itself) focuses to the user centroid below.
                if i + 1 < len(chain_objs):
                    d_out = float(np.linalg.norm(nodes[i + 2] - nodes[i + 1]))
                    f = (d_in * d_out) / (d_in + d_out) if (d_in > 1e-3 and d_out > 1e-3) else d_in
                else:
                    f = None  # iface fans out — far-field reflection
                focals.append(f)
            out: set[int] = set()
            for r, rx in enumerate(self.inp.user_locations):
                g = self.ch.path_gain_chain(self.inp.ap_position, chain_objs,
                                            rx, focals=focals, patterns=None)
                rss_dbm = self.inp.tx_power_dbm + 10 * math.log10(max(g, 1e-30))
                if rss_dbm > self.inp.snr_threshold_db:
                    out.add(r)
            return out

        # Baseline: users already reachable by the major chains alone (no
        # iface). Iface candidates only earn marginal credit for users
        # *beyond* this baseline, otherwise the picker would over-add chain
        # echo points that don't extend coverage.
        covered: set[int] = set()
        if anchor_chains:
            for chain in anchor_chains:
                if not chain:
                    continue
                chain_objs = [cands[m] for m in chain]
                nodes = [np.asarray(self.inp.ap_position)] + \
                        [np.asarray(c.position) for c in chain_objs]
                focals: list[float | None] = []
                for i in range(len(chain_objs)):
                    d_in = float(np.linalg.norm(nodes[i + 1] - nodes[i]))
                    if i + 1 < len(chain_objs):
                        d_out = float(np.linalg.norm(nodes[i + 2] - nodes[i + 1]))
                        f = (d_in * d_out) / (d_in + d_out) if (d_in > 1e-3 and d_out > 1e-3) else d_in
                    else:
                        f = None
                    focals.append(f)
                for r, rx in enumerate(self.inp.user_locations):
                    g = self.ch.path_gain_chain(self.inp.ap_position, chain_objs,
                                                rx, focals=focals, patterns=None)
                    rss_dbm = self.inp.tx_power_dbm + 10 * math.log10(max(g, 1e-30))
                    if rss_dbm > self.inp.snr_threshold_db:
                        covered.add(r)

        for _ in range(min(k, len(pool))):
            best_i, best_gain = None, -1
            for i in pool:
                if i in chosen:
                    continue
                cov_i = _coverage(i)
                marginal = len(cov_i - covered)
                if marginal > best_gain:
                    best_i, best_gain = i, marginal
            if best_i is None or best_gain <= 0:
                break
            chosen.append(best_i)
            covered |= _coverage(best_i)
            attach = _best_chain_for(best_i)
            if attach is not None:
                attach.append(best_i)
        return chosen

    def _coverage_set(self, idx: int, mts: MetasurfaceCandidate,
                      pattern: 'MTSPattern | None' = None) -> set[int]:
        # RSS_dBm = Tx_dBm + 10·log10(path_gain_linear)  -- standard link budget.
        # The paper's coverage threshold (-68 dBm, § 8.1) is an RSS threshold.
        out = set()
        for r, rx in enumerate(self.inp.user_locations):
            g = self.ch.path_gain_via(self.inp.ap_position, mts, rx,
                                      focal=(pattern.focal_distance_m
                                             if pattern is not None else None),
                                      pattern=pattern)
            rss_dbm = self.inp.tx_power_dbm + 10 * math.log10(max(g, 1e-30))
            if rss_dbm > self.inp.snr_threshold_db:
                out.add(r)
        return out

    # -- §5.4 APRO ---------------------------------------------------------
    def _minor_flow_apro(self, *, major_idx, interface_idx):
        cands = self.inp.candidate_mts
        users = self.inp.user_locations

        # Pre-pruning + warm start.
        pool = self._prune_minor_candidates(major_idx + interface_idx)
        patterns: dict[int, MTSPattern] = {}
        for i in major_idx:
            patterns[i] = self._init_major_pattern(i)
        for i in interface_idx + pool:
            patterns[i] = self._init_minor_pattern(i)

        selected = list(dict.fromkeys(major_idx + interface_idx))
        beta_schedule = np.linspace(0.2, 1.0, self.anneal_steps)

        for beta in beta_schedule:
            W = self._routing_weights(selected, patterns, beta)              # (i)
            obj = self._annealed_objective(selected, patterns, W, beta)      # (ii)
            patterns = self._gradient_pattern_update(selected, patterns, W)  # (iii)
            selected = self._update_selection(selected, pool, patterns,      # (iv)
                                              budget=self.inp.budget_total,
                                              fixed=major_idx + interface_idx)

        # Swap refinement.
        selected = self._swap_refinement(selected, pool, patterns,
                                         fixed=major_idx + interface_idx)

        # Joint phase finetune (continuous): re-optimise focal distance per major MTS.
        for i in major_idx:
            patterns[i].focal_distance_m = self._optimize_focal_distance(
                cands[i], patterns[i],
            )

        minor_only = [i for i in selected if i not in major_idx and i not in interface_idx]
        return minor_only, patterns

    def _prune_minor_candidates(self, exclude) -> list[int]:
        keep = []
        for i, m in enumerate(self.inp.candidate_mts):
            if i in exclude:
                continue
            cov = self._coverage_set(i, m)
            if cov:
                keep.append(i)
        return keep

    def _init_major_pattern(self, i: int) -> MTSPattern:
        """§ 5.3: a major-flow MTS uses near-field focusing matched to its
        relay geometry (lens equation 1/f = 1/d_in + 1/d_out, where d_in is
        the distance to the *previous* node — AP for the head of the chain
        — and d_out is the distance to the *next* node, i.e. the next major
        MTS or chain-terminal interface). Falls back to the user centroid
        when the chain has no successor."""
        m = self.inp.candidate_mts[i]
        m_pos = np.asarray(m.position)
        # Previous node along the chain (default: AP).
        prev_pos = np.asarray(self.inp.ap_position)
        next_pos: np.ndarray | None = None
        if i in self._chain_of:
            ci, pos = self._chain_of[i]
            chain = self._major_chains[ci]
            if pos > 0:
                prev_pos = np.asarray(self.inp.candidate_mts[chain[pos - 1]].position)
            if pos + 1 < len(chain):
                next_pos = np.asarray(self.inp.candidate_mts[chain[pos + 1]].position)
        if next_pos is None:
            next_pos = np.asarray(np.mean(self.inp.user_locations, axis=0))
        v = next_pos - m_pos
        az = math.atan2(v[1], v[0])
        d_in = float(np.linalg.norm(prev_pos - m_pos))
        d_out = float(np.linalg.norm(v))
        # Lens equation: 1/f = 1/d_in + 1/d_out  →  f = d_in·d_out/(d_in+d_out).
        if d_in > 1e-3 and d_out > 1e-3:
            f = (d_in * d_out) / (d_in + d_out)
        else:
            f = max(d_out, 1e-2)
        return MTSPattern(arms=[BeamArm(az, beamwidth_coef=20.0, amplitude=1.0, phase=0.0)],
                          focal_distance_m=max(f, 1e-2))

    def _init_minor_pattern(self, i: int) -> MTSPattern:
        m = self.inp.candidate_mts[i]
        v = np.mean(self.inp.user_locations, axis=0) - np.asarray(m.position)
        az = math.atan2(v[1], v[0])
        return MTSPattern(arms=[BeamArm(az, beamwidth_coef=4.0, amplitude=1.0, phase=0.0)])

    @property
    def _SNR_SCALE(self) -> float:
        """Linear ratio that maps path gain → SNR (10^((Pt - N) / 10))."""
        return 10.0 ** ((self.inp.tx_power_dbm - self.inp.noise_floor_dbm) / 10.0)

    def _path_gain(self, m: int, rx, patterns: dict[int, MTSPattern]) -> float:
        """Per-MTS contribution to the receiver's signal.

        For a stand-alone MTS this is the single-hop AP→MTS→Rx path gain. For
        an MTS that is part of a major-flow chain, only the *terminal* MTS
        (interface) emits toward users — interior MTSs relay forward. The
        terminal's contribution accumulates the multi-hop chain gain from AP
        through the chain (§ 4.1, § 5.3)."""
        pat = patterns.get(m)
        cands = self.inp.candidate_mts
        ch_info = self._chain_of.get(m)
        if ch_info is not None:
            ci, pos = ch_info
            chain = self._major_chains[ci]
            if pos < len(chain) - 1:
                # Interior major MTS: it forwards to the next MTS, not the user.
                return 0.0
            # Terminal of a chain — evaluate the full multi-hop chain.
            chain_mts = [cands[k] for k in chain]
            chain_pats = [patterns.get(k) for k in chain]
            chain_focals = [(p.focal_distance_m if p is not None else None)
                            for p in chain_pats]
            return self.ch.path_gain_chain(
                self.inp.ap_position, chain_mts, rx,
                focals=chain_focals, patterns=chain_pats,
            )
        # Plain minor-flow / standalone MTS.
        return self.ch.path_gain_via(
            self.inp.ap_position, cands[m], rx,
            focal=(pat.focal_distance_m if pat is not None else None),
            pattern=pat,
        )

    def _direct_gain(self, rx) -> float:
        d = self.ch._dist(self.inp.ap_position, rx)
        return self.ch.fspl_linear(d) * self.ch._blockage_factor(self.inp.ap_position, rx)

    def _routing_weights(self, selected, patterns, beta) -> np.ndarray:
        """Eq. 5: includes the direct path (m = 0) as the last column index N.

        Returned matrix W has shape (N_cands + 1, N_users); the extra row at
        index ``len(candidate_mts)`` is the direct-path weight for the AP.
        """
        users = self.inp.user_locations
        N = len(self.inp.candidate_mts)
        W = np.zeros((N + 1, len(users)))
        b = 1.0 / max(beta, 1e-3)
        for r, rx in enumerate(users):
            xs = {N: max(self._direct_gain(rx), 1e-30)}             # direct path
            for m in selected:
                xs[m] = max(self._path_gain(m, rx, patterns), 1e-30)
            keys = list(xs.keys())
            xs_b = np.asarray([xs[k] ** b for k in keys])
            xs_b /= xs_b.sum()
            for k, w in zip(keys, xs_b):
                W[k, r] = float(w)
        return W

    def _annealed_objective(self, selected, patterns, W, beta) -> float:
        """Eq. 6 (paper-exact): SNR_eff(r) = (Σ_m α_m · W[m,r] · SNR_m^(1/β))^β.

        ``W`` (Eq. 5) are the soft routing weights (sum to 1 across paths
        per user). The combination is *not* a power sum at β=1 — at β=1
        it is the W-weighted *average* of SNRs, which the paper calls
        "linear summation" of the weighted contributions. As β→0 the
        weights concentrate on the strongest path, recovering max-pooling.
        """
        users = self.inp.user_locations
        N = len(self.inp.candidate_mts)
        total = 0.0
        b = 1.0 / max(beta, 1e-3)
        for r, rx in enumerate(users):
            # m = N is the direct-path slot (Eq. 5 convention).
            terms = W[N, r] * (self._direct_gain(rx) * self._SNR_SCALE) ** b
            for m in selected:
                snr = self._path_gain(m, rx, patterns) * self._SNR_SCALE
                terms += W[m, r] * snr ** b
            snr_eff = terms ** beta
            sinr = snr_eff / (1.0 + self._interference_at(rx, selected, patterns))
            div = self._diversity_weight(rx, selected, patterns)
            total += div * math.log2(1.0 + sinr)
        return total / max(len(users), 1)

    def _interference_at(self, rx, selected, patterns) -> float:
        """Aggregate interference at ``rx`` from configured sources (Eq. 8).

        Each source emits with its beam direction; the metasurface network
        passes residual energy from MTS sidelobes. Returns linear interference
        normalised by noise (matching ``_SNR_SCALE``)."""
        if not self.inp.interference_sources:
            return 0.0
        total = 0.0
        for src in self.inp.interference_sources:
            d = self.ch._dist(src.position, rx)
            direct = (self.ch.fspl_linear(d)
                      * self.ch._blockage_factor(src.position, rx))
            total += direct
            for m in selected:
                pat = patterns.get(m)
                g = self.ch.path_gain_via(src.position,
                                          self.inp.candidate_mts[m], rx,
                                          focal=(pat.focal_distance_m
                                                 if pat is not None else None),
                                          pattern=pat)
                total += g
        return total * self._SNR_SCALE

    def _diversity_weight(self, rx, selected, patterns) -> float:
        """Eq. 7: rewards locations with multiple comparable strong paths.

        With α=1 the score equals 1 (neutral). With α>1 the score increases
        when multiple paths contribute comparable rate; with α<1 it decreases.
        Implementation follows paper Eq. 7 exactly: S = N^(1-1/α) · (Σ R_i^(1/α))^α
        where R_i is the per-path rate normalised to sum 1.
        """
        a = max(self.inp.diversity_alpha_rx, 1e-3)
        if abs(a - 1.0) < 1e-6:
            return 1.0
        snrs = [self._direct_gain(rx) * self._SNR_SCALE]
        for m in selected:
            snrs.append(self._path_gain(m, rx, patterns) * self._SNR_SCALE)
        rates = np.asarray([math.log2(1.0 + max(s, 0.0)) for s in snrs])
        total = rates.sum()
        if total <= 1e-9:
            return 1e-9
        rates = rates / total
        n = float(len(rates))
        score = n ** (1.0 - 1.0 / a) * (np.sum(rates ** (1.0 / a))) ** a
        return float(max(score, 1e-3))

    def _gradient_pattern_update(self, selected, patterns, W,
                                 lr: float = 0.1) -> dict[int, MTSPattern]:
        """Routing-weighted finite-difference gradient on each beam arm
        parameter (steer + beamwidth + amplitude). The objective is the same
        annealed Eq. 6 sum used downstream — so this update directly improves
        the objective evaluator."""
        beta = 1.0  # Use β=1 for the gradient step (linear summation regime).
        eps = 1e-2

        def obj(pats):
            return self._annealed_objective(selected, pats, W, beta)

        base = obj(patterns)
        for m in selected:
            pat = patterns.get(m)
            if pat is None or not pat.arms:
                continue
            for arm in pat.arms:
                # Steer-azimuth gradient.
                arm.steer_azimuth_rad += eps
                up = obj(patterns)
                arm.steer_azimuth_rad -= 2 * eps
                dn = obj(patterns)
                arm.steer_azimuth_rad += eps
                grad_az = (up - dn) / (2 * eps)
                arm.steer_azimuth_rad += lr * grad_az

                # Beamwidth gradient (clamped positive).
                arm.beamwidth_coef += eps
                up = obj(patterns)
                arm.beamwidth_coef = max(arm.beamwidth_coef - 2 * eps, 1e-3)
                dn = obj(patterns)
                arm.beamwidth_coef += eps
                arm.beamwidth_coef = max(arm.beamwidth_coef + lr * (up - dn) / (2 * eps), 1e-3)
        return patterns

    def _update_selection(self, selected, pool, patterns, *, budget, fixed) -> list[int]:
        """Rank by marginal contribution, then apply a soft *discount* for
        candidates whose coverage overlaps with already-chosen ones (paper
        §5.4(iv)).

        ``budget`` is a soft cap. If ``None``, the loop runs until coverage
        stops growing OR no candidate has positive marginal score. Post-
        processing in ``run()`` may extend further if coverage_target is
        not yet hit, then prune redundant panels.
        """
        scores = {}
        for i in sorted(set(pool) | set(selected)):
            if i in fixed:
                continue
            scores[i] = self._marginal_contribution(i, selected, patterns)
        chosen = list(dict.fromkeys(fixed))
        used_cov: set[int] = set()
        for f in chosen:
            used_cov |= self._coverage_set(f, self.inp.candidate_mts[f],
                                           patterns.get(f))
        remaining = dict(scores)
        cap = budget if budget is not None else len(self.inp.candidate_mts)
        while len(chosen) < cap and remaining:
            best_i, best_score = None, -float('inf')
            for i, raw in remaining.items():
                cov = self._coverage_set(i, self.inp.candidate_mts[i],
                                         patterns.get(i))
                overlap = len(cov & used_cov) / max(len(cov), 1)
                discounted = raw * (1.0 - 0.5 * overlap)             # soft discount
                if discounted > best_score:
                    best_i, best_score = i, discounted
            if best_i is None or best_score <= 0:
                break
            chosen.append(best_i)
            used_cov |= self._coverage_set(best_i,
                                           self.inp.candidate_mts[best_i],
                                           patterns.get(best_i))
            remaining.pop(best_i, None)
        return chosen

    def _marginal_contribution(self, i, selected, patterns) -> float:
        if i not in patterns:
            patterns[i] = self._init_minor_pattern(i)
        with_i = list(dict.fromkeys(selected + [i]))
        without_i = [s for s in selected if s != i]
        return self._evaluate(with_i, patterns)[0] - self._evaluate(without_i, patterns)[0]

    def _extend_for_coverage(self, selected, patterns, *, fixed,
                             coverage_target: float = 1.0) -> list[int]:
        """If coverage hasn't hit the target, greedily add panels (max
        marginal coverage, ties broken by rate gain) until either the
        target is reached or no candidate adds coverage."""
        cur_rate, cur_cov = self._evaluate(selected, patterns)
        if cur_cov >= coverage_target - 1e-9:
            return selected

        chosen = list(selected)
        all_cands = list(range(len(self.inp.candidate_mts)))

        # Make sure every candidate considered has a pattern initialised.
        for i in all_cands:
            if i not in patterns:
                patterns[i] = self._init_minor_pattern(i)

        used_cov: set[int] = set()
        for s in chosen:
            used_cov |= self._coverage_set(s, self.inp.candidate_mts[s],
                                           patterns.get(s))

        while cur_cov < coverage_target - 1e-9:
            best_i = None
            best_score = (0, -float('inf'))      # (cov_gain, rate_gain)
            for i in all_cands:
                if i in chosen:
                    continue
                cov_i = self._coverage_set(i, self.inp.candidate_mts[i],
                                           patterns.get(i))
                cov_gain = len(cov_i - used_cov)
                # Only evaluate rate gain when coverage gain is competitive.
                if cov_gain == 0:
                    continue
                trial = chosen + [i]
                r, _ = self._evaluate(trial, patterns)
                rate_gain = r - cur_rate
                score = (cov_gain, rate_gain)
                if score > best_score:
                    best_i, best_score = i, score
            if best_i is None or best_score[0] <= 0:
                break                            # no candidate improves coverage
            chosen.append(best_i)
            used_cov |= self._coverage_set(best_i,
                                           self.inp.candidate_mts[best_i],
                                           patterns.get(best_i))
            cur_rate, cur_cov = self._evaluate(chosen, patterns)
        return chosen

    def _minimize_redundant(self, selected, patterns, *, fixed,
                            coverage_target: float = 1.0,
                            min_marginal_rate: float = 0.0) -> list[int]:
        """Remove panels whose removal preserves coverage AND keeps rate
        within ``min_marginal_rate`` of its current value. With
        ``min_marginal_rate=0`` (default) any panel that doesn't measurably
        change rate is pruned (least-MTS plan). With a positive tolerance
        — used in free-placement mode — panels that contribute even a
        small slice of rate (e.g. 0.02 bps/Hz) are *kept*, because the
        user's intent there is "find the best place(s)" rather than the
        smallest plan.
        """
        cur_rate, cur_cov = self._evaluate(selected, patterns)
        target_cov = cur_cov
        target_rate = cur_rate
        selected = list(selected)
        changed = True
        while changed:
            changed = False
            best_drop = None
            best_after_rate = -float('inf')
            best_after_cov = -1.0
            for s in [x for x in selected if x not in fixed]:
                trial = [x for x in selected if x != s]
                r, c = self._evaluate(trial, patterns)
                if (c >= target_cov - 1e-9
                        and r >= target_rate - min_marginal_rate - 1e-9):
                    if r > best_after_rate:
                        best_drop = s
                        best_after_rate, best_after_cov = r, c
            if best_drop is not None:
                selected.remove(best_drop)
                cur_rate, cur_cov = best_after_rate, best_after_cov
                changed = True
        return selected

    def _swap_refinement(self, selected, pool, patterns, *, fixed) -> list[int]:
        improved = True
        cur_rate, _ = self._evaluate(selected, patterns)
        while improved:
            improved = False
            for s in [x for x in selected if x not in fixed]:
                for c in pool:
                    if c in selected:
                        continue
                    trial = [c if x == s else x for x in selected]
                    r, _ = self._evaluate(trial, patterns)
                    if r > cur_rate * 1.005:
                        selected, cur_rate, improved = trial, r, True
                        break
                if improved:
                    break
        return selected

    # -- Algorithm 2 — focal distance --------------------------------------
    def _optimize_focal_distance(self, mts: MetasurfaceCandidate, pat: MTSPattern,
                                 t_max: int = 25, lr: float = 0.5) -> float:
        """Joint Focal Distance Optimization (Alg. 2).

        The paper specifies gradient ascent on the focal coefficient c=1/(2f).
        With finite differences, the gradient magnitude scales like 1/eps and
        easily overshoots. We use a coarse log-space sweep (paper's "search
        for the quantized heights ℎ" stage in App. B.3) followed by a small
        number of *scale-aware* gradient refinement steps that keep the step
        bounded as a fraction of the current focal coefficient. This is also
        robust to local plateaus in the rate surface.
        """
        t_max = _bounded_int(
            t_max, 'focal_iterations', minimum=1,
            maximum=MAX_FOCAL_ITERATIONS,
        )
        lr = _finite_number(lr, 'focal_learning_rate',
                            minimum=1e-9, maximum=1_000.0)
        d_init = pat.focal_distance_m or 1.0
        d_in_ap = self.ch._dist(self.inp.ap_position, mts.position)
        # 1) Coarse sweep over plausible focal range.
        sweep = np.geomspace(max(d_in_ap * 0.05, 0.1),
                              max(d_in_ap * 4.0, 4.0 * d_init), 24)
        best_f = float(d_init)
        best_r = self._rate_with_focal(mts, best_f, pat)
        for f in sweep:
            r = self._rate_with_focal(mts, float(f), pat)
            if r > best_r:
                best_f, best_r = float(f), r
        # 2) Scale-aware gradient refinement around the best sweep point.
        c = 1.0 / (2.0 * max(best_f, 1e-3))
        eps = 1e-3
        for _ in range(t_max):
            f_now = 1.0 / (2.0 * c)
            base = self._rate_with_focal(mts, f_now, pat)
            new = self._rate_with_focal(mts, 1.0 / (2.0 * (c + eps)), pat)
            grad = (new - base) / eps
            # Keep step size at most 20% of current c — bounded, sign-preserving.
            step = max(min(lr * grad, 0.2 * c), -0.2 * c)
            c_new = max(c + step, 1e-4)
            r_new = self._rate_with_focal(mts, 1.0 / (2.0 * c_new), pat)
            if r_new >= best_r:
                best_r, c = r_new, c_new
                best_f = 1.0 / (2.0 * c)
            else:
                # Reject the step; halve lr (simple backtracking).
                lr *= 0.5
                if lr < 1e-4:
                    break
        return best_f

    def _rate_with_focal(self, mts, focal, pattern: MTSPattern | None = None) -> float:
        s = 0.0
        for rx in self.inp.user_locations:
            g = self.ch.path_gain_via(self.inp.ap_position, mts, rx,
                                      focal=focal, pattern=pattern)
            s += math.log2(1.0 + g * self._SNR_SCALE)
        return s / max(len(self.inp.user_locations), 1)

    # -- Algorithm 3 — LAHC discrete heights -------------------------------
    def _lahc_fabrication(self, mts: MetasurfaceCandidate, pat: MTSPattern,
                          k_history: int = 25, lam: float = 0.01) -> np.ndarray:
        """Late Acceptance Hill-Climbing for discrete unit-cell heights.

        Objective J(h) = rate(h) − λ · roughness(h), where the rate explicitly
        depends on the array-factor synthesised from ``h`` (Eq. 25 in App. B.1)
        evaluated at each user's pointing direction. Patch sizes escalate
        (VNS) and ±2/±3 perturbations occur every ``ils_period`` steps (ILS).
        """
        k_history = _bounded_int(
            k_history, 'lahc_history', minimum=1,
            maximum=MAX_LAHC_EVALS,
        )
        lam = _finite_number(
            lam, 'lahc_roughness_weight', minimum=0.0, maximum=1_000_000.0,
        )
        side = mts.n_elements
        n = side * side
        # Seed the height profile from the dominant arm's intended steer.
        # For a panel with normal n̂ in the world XY-plane, choose tangent
        # direction t̂ ⊥ n̂ in-plane. The phase needed at element x_n along t̂
        # to steer toward azimuth θ (relative to panel normal) is
        #   φ(x_n) = -k0 · sin(θ - θ_normal) · x_n  + arm.phase
        # The height-to-phase map (Eq. 25, App. B.1, matched in
        # heights_to_arm_factor) is φ = (4π/λ)·√εr · h, so
        #   h(x_n) = φ(x_n) · λ / (4π · √εr)
        # which we then quantise into 0..height_levels-1 and wrap mod L.
        levels = np.zeros(n, dtype=int)
        if pat.arms:
            arm = pat.arms[0]
            normal = np.asarray(mts.normal, dtype=float)
            theta_n = math.atan2(float(normal[1]), float(normal[0]))
            # Relative steer azimuth from panel normal.
            d_az = math.atan2(math.sin(arm.steer_azimuth_rad - theta_n),
                              math.cos(arm.steer_azimuth_rad - theta_n))
            d = mts.element_spacing_m
            # Element x-coordinate along the panel tangent (centred).
            xs = (np.arange(side) - (side - 1) / 2.0) * d
            row_phase = -self.ch.k0 * math.sin(d_az) * xs + arm.phase
            # Replicate across rows (1D phase profile for azimuth steering).
            phases_2d = np.broadcast_to(row_phase, (side, side)).copy()
            phi = phases_2d.reshape(-1)
            # Invert phi = (4π/λ)·√εr · h  →  h = phi · λ / (4π·√εr).
            sqrt_eps = 2.57 ** 0.5
            h_cont = phi * self.ch.wavelength / (4.0 * math.pi * sqrt_eps)
            # Map continuous heights into the discrete level grid (mod L
            # because phase wraps every 2π → every (L · height_step_m)).
            levels = np.round(h_cont / max(mts.height_step_m, 1e-12)).astype(int)
            levels = np.mod(levels, mts.height_levels)

        def heights_from(levels_arr):
            return levels_arr * mts.height_step_m

        def objective(levels_arr):
            h = heights_from(levels_arr)
            rate = 0.0
            for rx in self.inp.user_locations:
                target_az = self.ch._azimuth(mts.position, rx)
                arm_factor = self.ch.heights_to_arm_factor(mts, h, target_az)
                d1 = self.ch._dist(self.inp.ap_position, mts.position)
                d2 = self.ch._dist(mts.position, rx)
                focal = pat.focal_distance_m
                # Use the same aperture+focus helper as path_gain_via so
                # LAHC inherits the near-field coherent-lens boost (§ 5.3).
                # (LAHC substitutes a height-driven array factor for the
                # arm factor; aperture and focusing are unchanged.)
                aperture_focus = self.ch._mts_aperture_focus_gain(mts, d1, d2, focal)
                if not (self.ch.in_fov(mts, self.inp.ap_position)
                        and self.ch.in_fov(mts, rx)):
                    g = 0.0
                else:
                    b = (self.ch._blockage_factor(self.inp.ap_position, mts.position)
                         * self.ch._blockage_factor(mts.position, rx))
                    elem = (self.ch.elem_factor(mts, self.inp.ap_position)
                            * self.ch.elem_factor(mts, rx))
                    g = (self.ch.fspl_linear(d1)
                         * aperture_focus * arm_factor
                         * elem
                         * self.ch.fspl_linear(d2) * b)
                rate += math.log2(1.0 + g * self._SNR_SCALE)
            rate /= max(len(self.inp.user_locations), 1)
            roughness = float(np.mean(np.abs(np.diff(h))))
            return rate - lam * roughness

        cur = objective(levels)
        history = [cur] * k_history
        rng = random.Random(0)
        # VNS: escalate patch size when stagnating.
        stagnation = 0
        patch_pool = [1, 2, 4]
        ils_period = max(self.lahc_evals // 8, 1)

        for t in range(self.lahc_evals):
            # ILS perturbation every ils_period evaluations.
            if t > 0 and t % ils_period == 0:
                idxs = rng.sample(range(n), min(8, n))
                for i in idxs:
                    levels[i] = (levels[i] + rng.choice([-3, -2, 2, 3])) % mts.height_levels
                cur = objective(levels)
            patch_size = rng.choice(patch_pool)
            idxs = rng.sample(range(n), patch_size)
            delta = rng.choice([-1, 1])
            trial = levels.copy()
            for i in idxs:
                trial[i] = (trial[i] + delta) % mts.height_levels
            new_obj = objective(trial)
            if new_obj > history[t % k_history] or new_obj > cur:
                levels, cur = trial, new_obj
                stagnation = 0
            else:
                stagnation += 1
                if stagnation > k_history and patch_pool[-1] < 16:
                    patch_pool.append(patch_pool[-1] * 2)
                    stagnation = 0
            history[t % k_history] = cur

        return heights_from(levels)

    # -- evaluation --------------------------------------------------------
    def _evaluate(self, selected, patterns, *, beta: float = 1.0) -> tuple[float, float]:
        """Average rate (Eq. 6 β-norm) and coverage ratio.

        SNR_eff = (Σ_m SNR_m^(1/β))^β. With β=1 (default) this reduces to
        power summation Σ SNR_m; with β→0 it approaches max_m SNR_m. The
        rate is log2(1 + SINR) with SINR = SNR_eff / (1 + interference).
        """
        users = self.inp.user_locations
        if not users:
            return 0.0, 0.0
        rates, covered = [], 0
        b = 1.0 / max(beta, 1e-3)
        for rx in users:
            # β-norm over direct path + each selected MTS.
            direct = self._direct_gain(rx) * self._SNR_SCALE
            terms = max(direct, 1e-30) ** b
            for m in selected:
                snr_m = self._path_gain(m, rx, patterns) * self._SNR_SCALE
                terms += max(snr_m, 1e-30) ** b
            snr_eff = terms ** beta
            inter = self._interference_at(rx, selected, patterns)
            sinr = snr_eff / (1.0 + inter)
            div = self._diversity_weight(rx, selected, patterns)
            rate = div * math.log2(1.0 + sinr)
            rates.append(rate)
            # RSS_dBm = Tx_dBm + 10·log10(path_gain). snr_eff/SNR_SCALE
            # recovers linear path gain (SNR_SCALE = 10^((Tx-N)/10)).
            rss_dbm = (self.inp.tx_power_dbm
                       + 10 * math.log10(max(snr_eff / self._SNR_SCALE, 1e-30)))
            if rss_dbm > self.inp.snr_threshold_db:
                covered += 1
        return float(np.mean(rates)), covered / len(users)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

_CAD3D_EXTS = {'.stl', '.ply', '.obj', '.off', '.glb', '.gltf', '.3mf', '.dae',
               '.x3d', '.step', '.stp', '.iges', '.igs'}

_TOP_LEVEL_FIELDS = {
    'ap_position', 'ap_beams', 'candidate_mts', 'user_locations',
    'user_orientations_deg', 'budget_total', 'budget_major',
    'coverage_target', 'frequency_hz', 'snr_threshold_db', 'rx_fov_deg',
    'map2d', 'map3d', 'diversity_alpha_rx', 'diversity_alpha_tx',
    'use_raytracer', 'raytracer_max_depth', 'raytracer_num_samples',
    'raytracer_default_material', 'free_placement',
    'free_placement_stride_m', 'free_placement_min_marginal_bps_hz',
    'major_max_hops', 'major_seed_cone_deg',
    'major_chain_terminate_dist_m', 'interference_sources',
    'sinr_threshold_db', 'tx_power_dbm', 'noise_floor_dbm',
    'mts_stride_m', 'mts_height_m',
}
_CANDIDATE_FIELDS = {
    'position', 'normal', 'n_elements', 'element_spacing_m',
    'height_levels', 'height_step_m', 'efficiency',
}
_MAP2D_FIELDS = {
    'image', 'dxf', 'cad', 'occupancy', 'scale_m_per_px', 'origin',
    'threshold', 'wall_thickness_m', 'wall_layers', 'padding_m',
    'line_width_m', 'unit_scale',
}
_MAP3D_FIELDS = {'cad', 'obj', 'yaml', 'json', 'boxes', 'voxel_m', 'max_boxes', 'scale'}
_INTERFERENCE_FIELDS = {'position', 'beam_azimuth_rad', 'tx_power_dbm'}


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _validation_error('json', f'duplicate field: {key}')
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise _validation_error('json', f'non-finite numeric constant is forbidden: {value}')


def _validate_asset_file(path: Path, field_path: str) -> Path:
    try:
        resolved = path.resolve(strict=True)
        stat = resolved.stat()
    except (OSError, RuntimeError) as exc:
        raise _validation_error(field_path, f'file is unavailable: {path}') from exc
    if not resolved.is_file():
        raise _validation_error(field_path, 'must identify a regular file')
    if stat.st_size > MAX_ASSET_BYTES:
        raise _validation_error(
            field_path,
            f'file exceeds the {MAX_ASSET_BYTES:,}-byte asset limit',
        )
    return resolved


def _resolve_relative_asset(base_dir: Path, raw_path: Any,
                            field_path: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise _validation_error(field_path, 'must be a non-empty relative path')
    relative = Path(raw_path)
    if relative.is_absolute() or relative.drive or '..' in relative.parts:
        raise _validation_error(
            field_path, 'must stay within the configuration directory',
        )
    try:
        base = base_dir.resolve(strict=True)
        resolved = (base / relative).resolve(strict=True)
        resolved.relative_to(base)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _validation_error(
            field_path, 'must resolve to a file within the configuration directory',
        ) from exc
    return _validate_asset_file(resolved, field_path)


def _load_json_document(path: Path, field_path: str) -> Any:
    asset = _validate_asset_file(path, field_path)
    try:
        size = asset.stat().st_size
        if size > MAX_CONFIG_BYTES:
            raise _validation_error(
                field_path,
                f'YAML exceeds the {MAX_CONFIG_BYTES:,}-byte limit',
            )
        text = asset.read_text(encoding='utf-8', errors='strict')
        return yaml_io.loads(text, max_bytes=MAX_CONFIG_BYTES)
    except FlowFormValidationError:
        raise
    except (OSError, UnicodeDecodeError, ValueError,
            RecursionError) as exc:
        raise _validation_error(field_path, f'invalid UTF-8 YAML: {exc}') from exc


def _load_map2d(spec: dict | None, base_dir: Path) -> Map2D | None:
    if spec is None:
        return None
    document = _mapping(spec, 'map2d')
    _check_keys(document, 'map2d', allowed=_MAP2D_FIELDS)
    sources = [name for name in ('image', 'dxf', 'cad', 'occupancy')
               if name in document]
    if len(sources) != 1:
        raise _validation_error(
            'map2d', 'must define exactly one of image, dxf, cad, or occupancy',
        )
    source = sources[0]
    common_fields = {
        'scale_m_per_px', 'origin', 'threshold', 'wall_thickness_m',
    }
    source_fields = {
        'image': {'image'},
        'occupancy': {'occupancy'},
        'dxf': {
            'dxf', 'wall_layers', 'padding_m', 'line_width_m', 'unit_scale',
        },
        'cad': {
            'cad', 'wall_layers', 'padding_m', 'line_width_m', 'unit_scale',
        },
    }
    incompatible = sorted(set(document) - common_fields - source_fields[source])
    if incompatible:
        raise _validation_error(
            'map2d',
            f'field(s) not valid with {source}: {", ".join(incompatible)}',
        )
    origin_raw = spec.get('origin', (0.0, 0.0))
    origin = _vector(origin_raw, 'map2d.origin', 2)
    scale_m_per_px = _finite_number(
        spec.get('scale_m_per_px', 0.05), 'map2d.scale_m_per_px',
        minimum=1e-6, maximum=10_000.0,
    )
    threshold = _finite_number(
        spec.get('threshold', 0.5), 'map2d.threshold',
        minimum=0.0, maximum=1.0,
    )
    wall_thickness_m = _finite_number(
        spec.get('wall_thickness_m', 0.15), 'map2d.wall_thickness_m',
        minimum=1e-6, maximum=10_000.0,
    )
    if 'image' in spec:
        result = Map2D.from_image(
            _resolve_relative_asset(base_dir, spec['image'], 'map2d.image'),
            scale_m_per_px=scale_m_per_px,
            origin=origin,
            threshold=threshold,
        )
        result.wall_thickness_m = wall_thickness_m
        return result
    if 'dxf' in spec or 'cad' in spec:
        rel = spec.get('dxf') or spec.get('cad')
        path = _resolve_relative_asset(base_dir, rel, 'map2d.dxf')
        if path.suffix.lower() != '.dxf':
            raise _validation_error('map2d.cad', 'only .dxf is valid for map2d')
        wall_layers = spec.get('wall_layers')
        if wall_layers is not None:
            if (not isinstance(wall_layers, list)
                    or len(wall_layers) > 1_024
                    or not all(isinstance(layer, str) and 0 < len(layer) <= 128
                               for layer in wall_layers)):
                raise _validation_error(
                    'map2d.wall_layers',
                    'must be an array of at most 1,024 non-empty strings',
                )
        result = Map2D.from_dxf(
            path,
            scale_m_per_px=scale_m_per_px,
            wall_layers=wall_layers,
            padding_m=_finite_number(
                spec.get('padding_m', 1.0), 'map2d.padding_m',
                minimum=0.0, maximum=10_000.0,
            ),
            line_width_m=_finite_number(
                spec.get('line_width_m', 0.15), 'map2d.line_width_m',
                minimum=1e-6, maximum=10_000.0,
            ),
            unit_scale=_finite_number(
                spec.get('unit_scale', 1.0), 'map2d.unit_scale',
                minimum=1e-12, maximum=1_000_000.0,
            ),
        )
        result.wall_thickness_m = wall_thickness_m
        return result
    if 'occupancy' in spec:
        return Map2D(
            occupancy=spec['occupancy'],
            scale_m_per_px=scale_m_per_px,
            origin=origin,
            threshold=threshold,
            wall_thickness_m=wall_thickness_m,
        )
    raise AssertionError('validated map2d source was not handled')


def _load_map3d(spec: dict | None, base_dir: Path) -> Map3D | None:
    if spec is None:
        return None
    document = _mapping(spec, 'map3d')
    _check_keys(document, 'map3d', allowed=_MAP3D_FIELDS)
    sources = [name for name in ('cad', 'obj', 'yaml', 'json', 'boxes') if name in document]
    if len(sources) != 1:
        raise _validation_error(
            'map3d', 'must define exactly one of cad, obj, yaml, or boxes (json is an original-input alias)',
        )
    source = sources[0]
    source_fields = {
        'cad': {'cad', 'voxel_m', 'max_boxes', 'scale'},
        'obj': {'obj', 'voxel_m', 'max_boxes'},
        'yaml': {'yaml', 'max_boxes'},
        'json': {'json', 'max_boxes'},
        'boxes': {'boxes', 'max_boxes'},
    }
    incompatible = sorted(set(document) - source_fields[source])
    if incompatible:
        raise _validation_error(
            'map3d',
            f'field(s) not valid with {source}: {", ".join(incompatible)}',
        )
    voxel_m = _finite_number(
        spec.get('voxel_m', 0.25), 'map3d.voxel_m',
        minimum=1e-4, maximum=10_000.0,
    )
    max_boxes = _bounded_int(
        spec.get('max_boxes', MAX_MAP_BOXES), 'map3d.max_boxes',
        minimum=1, maximum=MAX_MAP_BOXES,
    )
    if 'cad' in spec:
        path = _resolve_relative_asset(base_dir, spec['cad'], 'map3d.cad')
        ext = path.suffix.lower()
        if ext not in _CAD3D_EXTS:
            raise _validation_error('map3d.cad', f'unsupported extension: {ext}')
        return Map3D.from_cad(path,
                              voxel_m=voxel_m,
                              max_boxes=max_boxes,
                              scale=_finite_number(
                                  spec.get('scale', 1.0), 'map3d.scale',
                                  minimum=1e-9, maximum=1_000_000.0,
                              ))
    if 'obj' in spec:
        path = _resolve_relative_asset(base_dir, spec['obj'], 'map3d.obj')
        if path.suffix.lower() != '.obj':
            raise _validation_error('map3d.obj', 'must use the .obj extension')
        return Map3D.from_obj(path, voxel_m=voxel_m, max_boxes=max_boxes)
    if 'yaml' in spec or 'json' in spec:
        field = 'yaml' if 'yaml' in spec else 'json'
        path = _resolve_relative_asset(base_dir, spec[field], 'map3d.yaml')
        if path.suffix.lower() not in ({'.yaml','.yml'} if field == 'yaml' else {'.json'}):
            raise _validation_error('map3d.yaml', 'must use the .yaml extension')
        result = Map3D.from_json(path)
        if len(result.boxes) > max_boxes:
            raise _validation_error(
                'map3d.yaml',
                f'contains {len(result.boxes):,} boxes; limit is {max_boxes:,}',
            )
        return result
    if 'boxes' in spec:
        result = Map3D(boxes=spec['boxes'])
        if len(result.boxes) > max_boxes:
            raise _validation_error(
                'map3d.boxes',
                f'contains {len(result.boxes):,} boxes; limit is {max_boxes:,}',
            )
        return result
    raise AssertionError('validated map3d source was not handled')


def load_inputs(path: str | Path) -> SceneInputs:
    p = _validate_asset_file(Path(path), 'config')
    data = _mapping(_load_json_document(p, 'config'), 'config')
    _check_keys(data, 'config', allowed=_TOP_LEVEL_FIELDS,
                required={'ap_position', 'user_locations'})
    base = p.parent

    map2d = _load_map2d(data.get('map2d'), base)
    map3d = _load_map3d(data.get('map3d'), base)

    free_placement = _strict_bool(
        data.get('free_placement', False), 'free_placement',
    )
    fp_stride = _finite_number(
        data.get('free_placement_stride_m', 0.5),
        'free_placement_stride_m', minimum=1e-3, maximum=10_000.0,
    )
    configured_stride = _finite_number(
        data.get('mts_stride_m', 1.5), 'mts_stride_m',
        minimum=1e-3, maximum=10_000.0,
    )
    stride_m = fp_stride if free_placement else configured_stride
    height_m = _finite_number(
        data.get('mts_height_m', 2.4), 'mts_height_m',
        minimum=-MAX_COORDINATE_ABS_M, maximum=MAX_COORDINATE_ABS_M,
    )

    ap_position = _vector(data['ap_position'], 'ap_position', 3)
    users_raw = data['user_locations']
    if not isinstance(users_raw, list) or not 1 <= len(users_raw) <= MAX_USERS:
        raise _validation_error(
            'user_locations', f'must contain 1..{MAX_USERS:,} users',
        )
    users = [
        _vector(user, f'user_locations[{index}]', 3)
        for index, user in enumerate(users_raw)
    ]

    # Build the candidate pool. Priority is: any explicit ``candidate_mts``
    # from the config + auto-generated grid from walls (if any) + geometric
    # mirror-image candidates per (AP, user) pair (free_placement only).
    cands: list[MetasurfaceCandidate] = []
    if 'candidate_mts' in data:
        candidate_documents = data['candidate_mts']
        if not isinstance(candidate_documents, list):
            raise _validation_error('candidate_mts', 'must be an array')
        if len(candidate_documents) > MAX_CANDIDATES:
            raise _validation_error(
                'candidate_mts', f'exceeds the {MAX_CANDIDATES:,}-candidate limit',
            )
        for index, raw_candidate in enumerate(candidate_documents):
            candidate = _mapping(raw_candidate, f'candidate_mts[{index}]')
            _check_keys(candidate, f'candidate_mts[{index}]',
                        allowed=_CANDIDATE_FIELDS,
                        required={'position', 'normal'})
            try:
                cands.append(MetasurfaceCandidate(**candidate))
            except FlowFormValidationError as exc:
                raise _validation_error(f'candidate_mts[{index}]', str(exc)) from exc

    auto: list[MetasurfaceCandidate] = []
    if map3d is not None:
        auto = map3d.auto_candidates(height_m=height_m, stride_m=stride_m)
    elif map2d is not None:
        auto = map2d.auto_candidates(height_m=height_m, stride_m=stride_m)

    # Always merge auto with explicit candidates if free_placement is on;
    # otherwise auto only fills in when there are no explicit candidates.
    if free_placement or not cands:
        cands.extend(auto)

    if len(cands) > MAX_CANDIDATES:
        raise _validation_error(
            'candidate_mts', f'exceeds the {MAX_CANDIDATES:,}-candidate limit',
        )

    if not cands:
        raise _validation_error(
            'candidate_mts',
            'config must provide candidate_mts or map2d/map3d for auto-generation')

    # Merge geometric mirror-image candidates per (AP, user) pair. These
    # are the single-bounce specular optima the auto-grid would miss
    # unless its stride were sub-decimetre (which we won't pay for).
    if free_placement:
        ap_pos = ap_position
        # If only Map2D was given, extrude it to AABBs so the geometric
        # generator can run on the same wall set the ray tracer sees.
        m3_for_geom = map3d
        if m3_for_geom is None and map2d is not None:
            m3_for_geom = Map3D.from_map2d(
                map2d, wall_height_m=3.0,
                default_material=_safe_material_name(
                    data.get('raytracer_default_material', 'concrete'),
                    'raytracer_default_material',
                ),
            )
        if m3_for_geom is not None:
            geom = m3_for_geom.geometric_candidates(
                ap_pos, users, height_override_m=height_m,
            )
            # De-duplicate against existing candidates by quantised
            # (position, normal) so we don't ray-trace the same panel twice.
            existing_keys = {
                (round(c.position[0], 1), round(c.position[1], 1),
                 round(c.position[2], 1), round(c.normal[0], 1),
                 round(c.normal[1], 1), round(c.normal[2], 1))
                for c in cands
            }
            for g in geom:
                k = (round(g.position[0], 1), round(g.position[1], 1),
                     round(g.position[2], 1), round(g.normal[0], 1),
                     round(g.normal[1], 1), round(g.normal[2], 1))
                if k not in existing_keys:
                    cands.append(g)
                    existing_keys.add(k)
                    if len(cands) > MAX_CANDIDATES:
                        raise _validation_error(
                            'candidate_mts',
                            f'exceeds the {MAX_CANDIDATES:,}-candidate limit',
                        )

    # In free-placement mode the budget caps go to None so the optimizer
    # is free to pick however many MTSs the geometry warrants.
    requested_budget_total = data.get('budget_total', 16)
    requested_budget_major = data.get('budget_major', 5)
    if requested_budget_total is not None:
        requested_budget_total = _bounded_int(
            requested_budget_total, 'budget_total', minimum=0,
            maximum=MAX_CANDIDATES,
        )
    if requested_budget_major is not None:
        requested_budget_major = _bounded_int(
            requested_budget_major, 'budget_major', minimum=0,
            maximum=MAX_CANDIDATES,
        )
    if (requested_budget_total is not None and requested_budget_major is not None
            and requested_budget_major > requested_budget_total):
        raise _validation_error('budget_major', 'must not exceed budget_total')
    budget_total = None if free_placement else requested_budget_total
    budget_major = None if free_placement else requested_budget_major

    interference_documents = data.get('interference_sources', [])
    if not isinstance(interference_documents, list):
        raise _validation_error('interference_sources', 'must be an array')
    if len(interference_documents) > MAX_INTERFERENCE_SOURCES:
        raise _validation_error(
            'interference_sources',
            f'exceeds the {MAX_INTERFERENCE_SOURCES:,}-source limit',
        )
    interference_sources: list[InterferenceSource] = []
    for index, raw_source in enumerate(interference_documents):
        source = _mapping(raw_source, f'interference_sources[{index}]')
        _check_keys(source, f'interference_sources[{index}]',
                    allowed=_INTERFERENCE_FIELDS, required={'position'})
        interference_sources.append(InterferenceSource(**source))

    return SceneInputs(
        ap_position=ap_position,
        ap_beams=data.get('ap_beams', [(0.0, 0.0)]),
        candidate_mts=cands,
        user_locations=users,
        user_orientations_deg=data.get('user_orientations_deg', (0.0, 120.0, 240.0)),
        budget_total=budget_total,
        budget_major=budget_major,
        coverage_target=data.get('coverage_target', 1.0),
        frequency_hz=data.get('frequency_hz', DEFAULT_FREQ_HZ),
        snr_threshold_db=data.get('snr_threshold_db', -68.0),
        rx_fov_deg=data.get('rx_fov_deg', 120.0),
        map2d=map2d,
        map3d=map3d,
        tx_power_dbm=data.get('tx_power_dbm', 20.0),
        noise_floor_dbm=data.get('noise_floor_dbm', -80.0),
        diversity_alpha_rx=data.get('diversity_alpha_rx', 1.0),
        diversity_alpha_tx=data.get('diversity_alpha_tx', 1.0),
        use_raytracer=data.get('use_raytracer', False),
        raytracer_max_depth=data.get('raytracer_max_depth', 2),
        raytracer_num_samples=data.get('raytracer_num_samples', 50_000),
        raytracer_default_material=data.get('raytracer_default_material', 'concrete'),
        free_placement=free_placement,
        free_placement_stride_m=fp_stride,
        free_placement_min_marginal_bps_hz=data.get(
            'free_placement_min_marginal_bps_hz', 0.02),
        major_max_hops=data.get('major_max_hops', 3),
        major_seed_cone_deg=data.get('major_seed_cone_deg', 60.0),
        major_chain_terminate_dist_m=data.get(
            'major_chain_terminate_dist_m', 1.5),
        interference_sources=interference_sources,
        sinr_threshold_db=data.get('sinr_threshold_db', 5.0),
    )


def result_to_dict(r: FlowFormResult) -> dict:
    if not isinstance(r, FlowFormResult):
        raise _validation_error('result', 'must be a FlowFormResult')
    if (not isinstance(r.selected_idx, list)
            or any(isinstance(index, bool) or not isinstance(index, int)
                   or index < 0 for index in r.selected_idx)
            or len(set(r.selected_idx)) != len(r.selected_idx)):
        raise _validation_error(
            'result.selected_idx', 'must contain unique non-negative integers',
        )
    if len(r.selected_idx) > MAX_CANDIDATES:
        raise _validation_error(
            'result.selected_idx',
            f'exceeds the {MAX_CANDIDATES:,}-candidate limit',
        )
    if not isinstance(r.role, dict):
        raise _validation_error('result.role', 'must be an object')
    if not isinstance(r.patterns, dict):
        raise _validation_error('result.patterns', 'must be an object')
    average_rate = _finite_number(
        r.average_rate_bps_hz, 'result.average_rate_bps_hz', minimum=0.0,
    )
    coverage_ratio = _finite_number(
        r.coverage_ratio, 'result.coverage_ratio', minimum=0.0, maximum=1.0,
    )
    selected = set(r.selected_idx)
    if any(isinstance(index, bool) or not isinstance(index, int)
           for index in r.role):
        raise _validation_error('result.role', 'keys must be integer indices')
    unknown_roles = sorted(set(r.role) - selected)
    if unknown_roles:
        raise _validation_error(
            'result.role', f'contains unselected indices: {unknown_roles}',
        )
    missing_roles = sorted(selected - set(r.role))
    if missing_roles:
        raise _validation_error(
            'result.role', f'missing selected indices: {missing_roles}',
        )
    for index, role in r.role.items():
        if role not in {'major', 'interface', 'minor'}:
            raise _validation_error(
                f'result.role[{index}]', 'has an unsupported role',
            )

    pattern_payload: dict[int, dict[str, Any]] = {}
    for index in sorted(selected):
        pattern = r.patterns.get(index)
        if pattern is None:
            raise _validation_error(
                f'result.patterns[{index}]', 'is required for every selected index',
            )
        arms: list[dict[str, float]] = []
        for arm_index, arm in enumerate(pattern.arms):
            if not isinstance(arm, BeamArm):
                raise _validation_error(
                    f'result.patterns[{index}].arms[{arm_index}]',
                    'must be a BeamArm',
                )
            arms.append({
                'steer_azimuth_rad': _finite_number(
                    arm.steer_azimuth_rad,
                    f'result.patterns[{index}].arms[{arm_index}].steer_azimuth_rad',
                ),
                'beamwidth_coef': _finite_number(
                    arm.beamwidth_coef,
                    f'result.patterns[{index}].arms[{arm_index}].beamwidth_coef',
                    minimum=0.0,
                ),
                'amplitude': _finite_number(
                    arm.amplitude,
                    f'result.patterns[{index}].arms[{arm_index}].amplitude',
                    minimum=0.0, maximum=1.0,
                ),
                'phase': _finite_number(
                    arm.phase,
                    f'result.patterns[{index}].arms[{arm_index}].phase',
                ),
            })
        focal = None
        if pattern.focal_distance_m is not None:
            focal = _finite_number(
                pattern.focal_distance_m,
                f'result.patterns[{index}].focal_distance_m',
                minimum=0.0,
            )
        heights = None
        if pattern.element_heights_m is not None:
            height_array = np.asarray(pattern.element_heights_m, dtype=float)
            if height_array.ndim != 1 or not np.isfinite(height_array).all():
                raise _validation_error(
                    f'result.patterns[{index}].element_heights_m',
                    'must be a finite one-dimensional array',
                )
            if height_array.size > MAX_N_ELEMENTS_PER_SIDE ** 2:
                raise _validation_error(
                    f'result.patterns[{index}].element_heights_m',
                    f'exceeds the {MAX_N_ELEMENTS_PER_SIDE ** 2:,}-cell panel limit',
                )
            heights = height_array.tolist()
        pattern_payload[index] = {
            'arms': arms,
            'focal_distance_m': focal,
            'element_heights_m': heights,
        }

    requested_total = r.budget_total
    requested_major = r.budget_major
    if requested_total is not None:
        requested_total = _bounded_int(
            requested_total, 'result.budget.requested_total', minimum=0,
            maximum=MAX_CANDIDATES,
        )
    if requested_major is not None:
        requested_major = _bounded_int(
            requested_major, 'result.budget.requested_major', minimum=0,
            maximum=MAX_CANDIDATES,
        )
    used_total = _bounded_int(
        r.used_total, 'result.budget.used_total', minimum=0,
        maximum=MAX_CANDIDATES,
    )
    used_major = _bounded_int(
        r.used_major, 'result.budget.used_major', minimum=0,
        maximum=MAX_CANDIDATES,
    )
    used_interface = _bounded_int(
        r.used_interface, 'result.budget.used_interface', minimum=0,
        maximum=MAX_CANDIDATES,
    )
    used_minor = _bounded_int(
        r.used_minor, 'result.budget.used_minor', minimum=0,
        maximum=MAX_CANDIDATES,
    )
    role_counts = {
        role: sum(1 for value in r.role.values() if value == role)
        for role in ('major', 'interface', 'minor')
    }
    if (used_total != len(selected)
            or used_major != role_counts['major']
            or used_interface != role_counts['interface']
            or used_minor != role_counts['minor']):
        raise _validation_error(
            'result.budget', 'used counts must match selected roles',
        )

    return {
        'selected_idx': list(r.selected_idx),
        'role': {str(index): r.role[index] for index in sorted(r.role)},
        'average_rate_bps_hz': average_rate,
        'coverage_ratio': coverage_ratio,
        'budget': {
            'requested_total': requested_total,
            'requested_major': requested_major,
            'used_total': used_total,
            'used_major': used_major,
            'used_interface': used_interface,
            'used_minor': used_minor,
        },
        'patterns': {str(key): value for key, value in pattern_payload.items()},
        'schema': 'metaclaw.flowform-result/2',
    }


def _result_json(r: FlowFormResult) -> str:
    """Serialize a result canonically; non-finite values are never emitted."""
    return yaml_io.dumps(result_to_dict(r), sort_keys=True, max_bytes=MAX_CONFIG_BYTES) + '\n'


def _write_result_json(path: str | Path, result: FlowFormResult) -> None:
    """Atomically replace an output with deterministic UTF-8 YAML."""
    destination = Path(path)
    if destination.suffix.lower() not in {'.yaml','.yml'}:
        raise _validation_error('out', 'current result requires a YAML path')
    if not destination.name:
        raise _validation_error('out', 'must identify a file')
    try:
        parent = destination.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _validation_error('out', 'parent directory is unavailable') from exc
    if not parent.is_dir():
        raise _validation_error('out', 'parent must be a directory')
    if destination.exists() and not destination.is_file():
        raise _validation_error('out', 'must identify a regular file')
    payload = _result_json(result)
    temporary_name: str | None = None
    try:
        try:
            with tempfile.NamedTemporaryFile(
                    mode='w', encoding='utf-8', newline='\n',
                    prefix=f'.{destination.name}.', suffix='.tmp',
                    dir=parent, delete=False) as stream:
                temporary_name = stream.name
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, destination)
            temporary_name = None
        except OSError as exc:
            raise _validation_error('out', f'could not write result: {exc}') from exc
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='FlowForm passive metasurface optimizer (Alg. 1).')
    ap.add_argument('--config', required=True, help='YAML file with SceneInputs.')
    ap.add_argument('--out', default='flowform_result.yaml')
    ap.add_argument('--seed', type=int, default=0)
    channel_mode = ap.add_mutually_exclusive_group()
    channel_mode.add_argument(
        '--raytracer', action='store_true',
        help='Use Sionna RT for the segment-gain channel '
             '(material-aware Fresnel transmission and reflection per '
             'ITU-R P.2040-3). Overrides use_raytracer in the config.',
    )
    channel_mode.add_argument(
        '--no-raytracer', dest='no_raytracer', action='store_true',
        help='Force the analytical channel even if the config sets '
             'use_raytracer=true.',
    )
    ap.add_argument('--rt-max-depth', type=int, default=None,
                    help='Sionna RT max reflection bounces (default: 2). '
                         '1 = LoS+single-bounce; higher is slower.')
    ap.add_argument('--rt-num-samples', type=int, default=None,
                    help='Sionna RT samples per compute_paths call '
                         '(default 50000). Lower for faster but noisier.')
    args = ap.parse_args(argv)

    inputs = load_inputs(args.config)
    if args.raytracer:
        inputs.use_raytracer = True
    if args.no_raytracer:
        inputs.use_raytracer = False
    if args.rt_max_depth is not None:
        inputs.raytracer_max_depth = args.rt_max_depth
    if args.rt_num_samples is not None:
        inputs.raytracer_num_samples = args.rt_num_samples
    # Sionna RT now runs on either Map3D directly OR an auto-extruded
    # Map3D synthesised from Map2D (FlowFormOptimizer._build_channel).
    # Construct first so a blocked RT request cannot print a successful
    # native-channel label before dependency and scene preflight completes.
    optimizer = FlowFormOptimizer(inputs, seed=args.seed)
    rt_active = inputs.use_raytracer and (
        inputs.map3d is not None or inputs.map2d is not None)
    extra = ''
    if rt_active and inputs.map3d is None and inputs.map2d is not None:
        extra = ', auto-extruded map2d→map3d'
    print(f'channel: {"sionna-rt" if rt_active else "analytical"}'
          + (f' (max_depth={inputs.raytracer_max_depth}, '
             f'samples={inputs.raytracer_num_samples}{extra})'
             if rt_active else ''))
    result = optimizer.run()
    _write_result_json(args.out, result)
    bt = 'unset' if result.budget_total is None else result.budget_total
    bm = 'unset' if result.budget_major is None else result.budget_major
    print(f'selected={result.selected_idx}')
    print(f'avg_rate={result.average_rate_bps_hz:.3f} bps/Hz, '
          f'coverage={result.coverage_ratio:.2%}')
    print(f'budget(total/major) requested={bt}/{bm}  '
          f'used={result.used_total}/{result.used_major} '
          f'(major={result.used_major}, interface={result.used_interface}, '
          f'minor={result.used_minor})')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
