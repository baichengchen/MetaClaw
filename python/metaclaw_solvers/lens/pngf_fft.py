"""Uniform-lattice matrix-free discrete-dipole PNGF path (FFT block-Toeplitz Green).

This module solves EXACTLY the discretized equations of :mod:`.pngf`
(radiatively corrected Clausius--Mossotti cells, zero self block,
``(G - diag(1/alpha)) (p/eps0) = -E_incident``, SI, ``exp(+j omega t)``,
outgoing ``exp(-j k r)``) for cell catalogues that lie on one uniform Cartesian
lattice. On such a lattice the Green interaction is block-Toeplitz, so ``G`` is
applied by FFT convolution of six unique dyadic components on a ``2n`` padded
grid; no ``(3N)^2`` matrix is formed. The system is solved by BiCGSTAB on the
equivalent well-scaled form ``(I - diag(alpha) G) x = diag(alpha) E_incident``
and the reported ``equation_residual`` uses the same definition as the dense
engine on the same scaled dense equation. Exterior observations are streamed by
direct summation in bounded chunks; no probe-by-dipole operator is stored.

The path is selected automatically by :func:`.pngf.preflight` only when the
dense route is inadmissible AND the stepped solid is exactly representable on a
uniform lattice. The dense route itself is unchanged. This is still the
experimental discrete-dipole method: not a native Yee/FDFD preparation, not a
measured or continuum-validated lens solver. Nothing is coarsened: pitches
satisfy the requested voxel size, the 0.5 rad material cell-phase bound and the
1.5 aspect-ratio rule; thickness values that are not exact multiples of the
vertical pitch are rejected rather than rounded.

This path does not import torch. The lens worker's Windows Job Object
committed-memory ceiling and the scene's ``optimization.max_memory_mb`` are the
binding budgets; :func:`preflight_fft` performs exact byte accounting of every
allocation class plus the measured interpreter/library overhead and fails
closed with the exact requirement.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable
import uuid

import numpy as np
import scipy.fft

from metaclaw_solvers.lens import pngf as _dense
from metaclaw_solvers.lens.pngf import (
    C0, MAX_MATERIAL_CELL_PHASE, MAX_PROBES, PngfAdmissionError, _array, _freeze,
)

METHOD_FFT = "experimental_pngf_dielectric_discrete_dipole_uniform_fft"
ENGINE_FFT = "metaclaw_solvers.lens.pngf_fft (BiCGSTAB, FFT block-Toeplitz free-space dyadic)"
RESIDUAL_TOLERANCE = 1e-10          # engine definition ||Ax-b||/(||Ax||+||b||), same as the dense route
MAX_ITERATIONS = 500                # declared before qualification; failure to converge fails closed
MAX_ASPECT_RATIO = 1.5
FFT_WORKERS = 1                     # worker processes run single-threaded BLAS/OMP; FFT follows
PROBE_CHUNK = 128                   # observers per streamed observation block
CELL_CHUNK = 1024                   # sources per streamed observation block
SOURCE_CHUNK = 2048                 # incident-field points per analytical source_basis call
PAIR_BYTES = 146                    # bytes per observer-source pair live at the streamed-dyadic peak: displacement 24 +
                                    # kernel n 24, dist 8, zero 1, intersection test 1, safe 8, kr 8, phase 16, f 8, tmp 16, A 16, B 16
                                    # (measured 146.0 B/pair on 131,072 pairs, 2026-09-22)
COMPLEX128 = 16
# Measured 2026-09-22 on the retained small reference under OPENBLAS/OMP/MKL threads = 1
# (tmp/lens-designer/working-size-20260922/small-reference-lifetimes.yaml): CPython 3.11.7 +
# numpy + scipy.fft + metaclaw_core/lens modules = 44,040,192 B RSS, 31,059,968 B committed.
# The larger value is declared. Importing torch (dense route only) raised this to 503,189,504 B
# RSS / 904,151,040 B committed; this path never imports torch.
MEASURED_RUNTIME_OVERHEAD_BYTES = 44_040_192
# Measured unified-evaluate serialization on the same reference: 107,085 Python-object bytes and
# 56,070 YAML text bytes for one record of 35 observation points (records are retained for every
# beam/frequency state while later states are solved).
MEASURED_RECORD_BYTES_PER_POINT_STATE = 3_060
MEASURED_YAML_BYTES_PER_POINT_STATE = 1_602
DIAGNOSTIC_ROWS_PER_GOAL_POINT = 290   # analytical.evaluate appends 1 goal + 17x17 diagnostic probes per goal point
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
_PAIR_INDEX = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (0, 2): 2, (2, 0): 2, (1, 1): 3, (1, 2): 4, (2, 1): 4, (2, 2): 5}


class PngfNumericalFailure(RuntimeError):
    """The iterative solve did not reach the declared residual; nothing is returned."""


def _check_cancel(cancel: Callable | None, stage: str) -> None:
    if cancel is not None and cancel():
        raise InterruptedError(f"Lens evaluation cancelled {stage}")


# --------------------------------------------------------------------------- lattice

@dataclass(frozen=True)
class UniformLattice:
    """Occupied cells of one uniform Cartesian lattice (world = rotation @ local + origin).

    Admission builds only the summary (count, shape, pitches); cell arrays are
    materialized for an admitted solve. Resident materialized bytes per cell:
    indices 24 + positions 24 + permittivity 16 + padded flat index 8 = 72.
    """
    origin_m: np.ndarray          # world centre of lattice cell (0,0,0)
    rotation: np.ndarray          # 3x3 local->world
    pitch_m: np.ndarray           # (px, py, pz)
    shape: tuple                  # (nx, ny, nz) bounding lattice
    count_cells: int
    lattice_id: str
    tile_count: int = 1           # stepped-solid tiles (fixed per-tile Python overhead in the accounting)
    indices: Any = None           # [N,3] int64 occupied lattice indices (materialized only)
    positions_m: Any = None       # [N,3] world centres (materialized only)
    permittivity: Any = None      # [N] complex relative permittivity (materialized only)
    padded_flat: Any = None       # [N] C-order flat index inside the padded grid (materialized only)

    @property
    def count(self) -> int:
        return int(self.count_cells)

    @property
    def materialized(self) -> bool:
        return self.indices is not None

    @property
    def cell_volume_m3(self) -> float:
        return float(np.prod(self.pitch_m))

    @property
    def padded_shape(self) -> tuple:
        return tuple(2 * int(n) for n in self.shape)

    def volumes(self) -> np.ndarray:
        return np.full(self.count, self.cell_volume_m3)


def _materialize(origin, rotation, pitch, shape, indices, permittivity, *, tile_count: int = 1) -> UniformLattice:
    """Build the resident cell arrays; peak transient 88 bytes per cell (indices 24, eps 16, two float temporaries 48)."""
    eps = _array(permittivity, complex_value=True)
    if eps.shape != (len(indices),):
        eps = np.broadcast_to(eps, (len(indices),)).copy()
    positions = indices.astype(float)
    positions *= pitch
    positions = positions @ rotation.T
    positions += origin
    px, py, pz = (2 * int(n) for n in shape)
    flat = (indices[:, 0] * py + indices[:, 1]) * pz + indices[:, 2]
    for a in (pitch, rotation, indices, positions, eps, flat):
        a.flags.writeable = False
    return UniformLattice(np.asarray(origin, float), rotation, pitch, tuple(int(n) for n in shape), int(len(indices)),
                          "lens-lattice-" + uuid.uuid4().hex[:12], tile_count=int(tile_count),
                          indices=indices, positions_m=positions, permittivity=eps, padded_flat=flat)


def lattice_from_mask(mask, pitch_m, origin_m=(0., 0., 0.), permittivity=1.0, rotation=None) -> UniformLattice:
    """Build a materialized lattice from a boolean occupancy array; used by tests and qualification."""
    occupancy = np.asarray(mask, dtype=bool)
    if occupancy.ndim != 3 or not occupancy.any():
        raise PngfAdmissionError("A uniform lattice needs a nonempty 3-D occupancy mask")
    pitch = np.broadcast_to(_array(pitch_m), (3,)).astype(float)
    if np.any(pitch <= 0):
        raise PngfAdmissionError("Lattice pitches must be positive")
    if float(pitch.max() / pitch.min()) > MAX_ASPECT_RATIO + 1e-10:
        raise PngfAdmissionError("Volume cells have aspect ratio above 1.5; select a finer isotropic mesh compatible with the physical thickness")
    rot = np.eye(3) if rotation is None else _array(rotation, 3)
    indices = np.argwhere(occupancy).astype(np.int64)
    return _materialize(np.asarray(origin_m, float), rot, pitch, occupancy.shape, indices, permittivity)


def _phase_bound_pitch(frequency_hz: float, eps: complex) -> float:
    return MAX_MATERIAL_CELL_PHASE * C0 / (2 * math.pi * float(frequency_hz) * abs(np.sqrt(eps)))


def _divide_exactly(extent: float, target: float) -> tuple[int, float]:
    """Smallest integer m with extent/m <= target; returns (m, extent/m)."""
    m = max(1, int(math.ceil(extent / target - 1e-10)))
    return m, extent / m


def uniform_voxelize_candidate(spec: dict, candidate: dict, *, materialize: bool = False):
    """Exact uniform-lattice representation of the stepped solid, or a precise rejection.

    Lateral pitches divide every tile width/height exactly; the vertical pitch
    divides ``thickness_step_m`` exactly and every tile thickness must be an
    exact multiple of it. All lenses must share one rotation and one lattice.
    The requested ``solver.voxel_size_m`` is an upper bound on the cell size,
    as on the dense route; the lattice is refined (never coarsened) to meet the
    0.5 rad material cell-phase bound. Admission works on per-tile integer
    arithmetic only; ``materialize=True`` additionally builds the cell arrays
    for an admitted solve. Returns ``(lattice, geometry_evidence)``.
    """
    solver = spec["solver"]
    requested = float(solver["voxel_size_m"])
    if not np.isfinite(requested) or requested <= 0:
        raise PngfAdmissionError("voxel_size_m must be positive")
    lower, upper = np.asarray(solver["domain_min_m"], float), np.asarray(solver["domain_max_m"], float)
    lenses = candidate.get("lenses", [])
    if not lenses:
        raise PngfAdmissionError("Uniform-grid path needs at least one physical lens")
    frequency = max(spec["frequencies_Hz"])
    # Pass 1: common rotation, pitches and material admission.
    rotation_deg = None
    bound = math.inf
    pitches = None
    materials = []
    for lens in lenses:
        if lens.get("family") != "dielectric_thickness" or lens.get("interaction") != "transmissive":
            raise PngfAdmissionError("PNGF dielectric evaluation requires a realized transmissive thickness lens; no phase sheet or metal-backed substitution")
        material = lens["material"]
        eps = float(material["epsilon_r"]) * (1 - 1j * float(material["loss_tangent"]))
        if not (1 <= eps.real <= 4 and -1 <= eps.imag <= 0 and abs(eps - 1) <= 3):
            raise PngfAdmissionError("Volume PNGF only admits passive low-contrast dielectrics, Re(epsilon) from 1 to 4 and -1<=Im(epsilon)<=0")
        materials.append(eps)
        bound = min(bound, _phase_bound_pitch(frequency, eps))
        rotation = [float(v) for v in lens["transform"].get("rotation_deg", [0., 0., 0.])]
        if rotation_deg is None:
            rotation_deg = rotation
        elif rotation != rotation_deg:
            raise PngfAdmissionError("Uniform-grid path requires every physical lens to share one rotation; lenses with different rotations are not representable on one lattice")
    target = min(requested, bound)
    for lens in lenses:
        nx, ny = lens["grid_shape"]
        width, height = float(lens["size_m"][0]), float(lens["size_m"][1])
        step = float(lens["thickness_step_m"])
        if step <= 0 or not np.isfinite(step):
            raise PngfAdmissionError("thickness_step_m must be positive for the uniform-grid path")
        _, px = _divide_exactly(width / nx, target)
        _, py = _divide_exactly(height / ny, target)
        _, pz = _divide_exactly(step, target)
        candidate_pitch = np.array([px, py, pz])
        if pitches is None:
            pitches = candidate_pitch
        elif not np.allclose(pitches, candidate_pitch, rtol=1e-12, atol=0):
            raise PngfAdmissionError("Uniform-grid path requires every physical lens to share one lattice pitch; tile sizes or thickness steps differ")
    if float(pitches.max() / pitches.min()) > MAX_ASPECT_RATIO + 1e-10:
        raise PngfAdmissionError("Volume cells have aspect ratio above 1.5; select a finer isotropic mesh compatible with the physical thickness")
    rotation = _dense._rotation({"rotation_deg": rotation_deg})
    # Pass 2: per-tile integer lattice arithmetic in half-pitch units of the first lens' frame
    # (cell centres sit at half-integers, so doubling keeps every coordinate an exact integer).
    origin0 = np.asarray(lenses[0]["transform"]["position_m"], float)
    tiles, layers_per_tile = [], {}
    for lens_index, (lens, eps) in enumerate(zip(lenses, materials)):
        nx, ny = lens["grid_shape"]
        width, height = float(lens["size_m"][0]), float(lens["size_m"][1])
        thickness = np.asarray(lens["thickness_m"], dtype=float).reshape(ny, nx)
        offset = rotation.T @ (np.asarray(lens["transform"]["position_m"], float) - origin0)
        ratio = offset / pitches
        if np.any(np.abs(ratio - np.round(ratio)) > 1e-9):
            raise PngfAdmissionError("Physical lenses are not commensurate with one uniform lattice (positions differ by non-integer pitch multiples); not representable without changing geometry")
        shift2 = 2 * np.round(ratio).astype(np.int64)
        mx, my = int(round(width / nx / pitches[0])), int(round(height / ny / pitches[1]))
        layers = np.zeros((ny, nx), dtype=np.int64)
        for iy in range(ny):
            for ix in range(nx):
                h = float(thickness[iy, ix])
                if h <= 0:
                    continue
                cx, cy = (ix + .5) * width / nx - width / 2, (iy + .5) * height / ny - height / 2
                if lens.get("shape") == "circle" and (cx / (width / 2))**2 + (cy / (height / 2))**2 > 1:
                    continue
                units = h / pitches[2]
                if abs(units - round(units)) * pitches[2] > 1e-12:
                    raise PngfAdmissionError(
                        f"Tile thickness {h:.9g} m of lens {lens.get('id')} is not an exact multiple of the vertical pitch {pitches[2]:.9g} m "
                        f"(thickness_step_m/{int(round(lens['thickness_step_m']/pitches[2]))}); the uniform-grid path does not round geometry")
                layers[iy, ix] = int(round(units))
                # First cell centre of this tile in half-pitch units: 2*shift + 2*ix*mx - nx*mx + 1.
                start2 = (int(shift2[0]) + 2 * ix * mx - nx * mx + 1, int(shift2[1]) + 2 * iy * my - ny * my + 1, int(shift2[2]) + 1)
                tiles.append((lens_index, start2, (mx, my, int(layers[iy, ix])), eps))
        layers_per_tile[str(lens.get("id"))] = layers.reshape(-1).tolist()
    if not tiles:
        raise PngfAdmissionError("Uniform-grid path found no material cells (zero thickness everywhere)")
    parity = {tuple(v % 2 for v in start2) for _, start2, _, _ in tiles}
    if len(parity) != 1:
        raise PngfAdmissionError("Physical lenses are offset by half a lattice pitch from each other; not representable on one uniform lattice")
    low2 = np.min([start2 for _, start2, _, _ in tiles], axis=0)
    high2 = np.max([[s + 2 * (n - 1) for s, n in zip(start2, extent)] for _, start2, extent, _ in tiles], axis=0)
    shape = tuple(int(v) for v in (high2 - low2) // 2 + 1)
    count = int(sum(int(np.prod(extent)) for _, _, extent, _ in tiles))
    # Tiles of one lens are disjoint by construction; tiles of different lenses must not overlap.
    for a in range(len(tiles)):
        for b in range(a + 1, len(tiles)):
            if tiles[a][0] == tiles[b][0]:
                continue
            sa, ea, sb, eb = tiles[a][1], tiles[a][2], tiles[b][1], tiles[b][2]
            if all(sa[i] <= sb[i] + 2 * (eb[i] - 1) and sb[i] <= sa[i] + 2 * (ea[i] - 1) for i in range(3)):
                raise PngfAdmissionError("Physical lenses overlap on the lattice; separate the lenses")
    origin = rotation @ (low2 * pitches / 2) + origin0
    # Domain check on every tile's world bounding box (the exact union of its cells).
    for _, start2, extent, _ in tiles:
        lo = (np.asarray(start2) - low2) / 2 * pitches - pitches / 2
        hi = lo + np.asarray(extent) * pitches
        corners = np.array([[[lo[0], hi[0]][i], [lo[1], hi[1]][j], [lo[2], hi[2]][k]]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ rotation.T + origin
        if np.any(corners.min(axis=0) < lower - 1e-12) or np.any(corners.max(axis=0) > upper + 1e-12):
            raise PngfAdmissionError("Physical lens extends outside the explicitly bounded full-wave domain; update domain bounds")
    lattice = UniformLattice(origin, rotation, pitches, shape, count, "lens-lattice-" + uuid.uuid4().hex[:12], tile_count=len(tiles))
    if materialize:
        # Peak 88 bytes per cell: index blocks + concatenation (48) transiently, then
        # indices 24 + permittivity 16 + two float [N,3] temporaries 48 inside _materialize.
        blocks = []
        for _, start2, extent, _ in tiles:
            base = ((np.asarray(start2) - low2) // 2).astype(np.int64)
            axes = [base[i] + np.arange(extent[i], dtype=np.int64) for i in range(3)]
            blocks.append(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3))
        indices = np.concatenate(blocks)
        del blocks
        eps_cells = np.empty(count, dtype=complex)
        cursor = 0
        for _, _, extent, eps in tiles:
            size = int(np.prod(extent))
            eps_cells[cursor:cursor + size] = eps
            cursor += size
        lattice = _materialize(origin, rotation, pitches, shape, indices, eps_cells, tile_count=len(tiles))
    geometry = {"voxel_count": lattice.count, "requested_voxel_size_m": requested, "phase_bound_pitch_m": float(bound),
                "selected_pitch_m": [float(v) for v in pitches], "pitch_refined_below_request": bool(pitches.max() < requested * (1 - 1e-12)),
                "lattice_shape": list(shape), "padded_fft_shape": list(lattice.padded_shape),
                "maximum_cell_aspect_ratio": float(pitches.max() / pitches.min()), "cell_volume_m3": lattice.cell_volume_m3,
                "lattice_origin_m": [float(v) for v in origin], "rotation_deg": rotation_deg,
                "thickness_layers_per_tile": layers_per_tile,
                "voxel_representation": "Exact stepped-solid cell volumes on one uniform lattice; equivalent-volume isotropic dipole quadrature; per-cell lists omitted (reconstructible from lattice + layers)",
                "material_epsilon_real": [eps.real for eps in materials], "material_epsilon_imag": [eps.imag for eps in materials]}
    return lattice, geometry


# --------------------------------------------------------------------------- dyadic kernels

def _kernel_scalars(displacement: np.ndarray, k: float, *, intersection_radius: float | None = None):
    """A, B, n with G(r) = A I + B n n^T (same expression as pngf.electric_dyadic).

    ``displacement`` [M,3] is copied into the ``n`` buffer. Zero displacement
    (self term) yields A = B = 0. Internal peak: n 24 + dist 8 + zero 1 +
    intersection test 1 + safe 8 + kr 8 + phase 16 + f 8 + tmp 16 + A 16 + B 16
    = 122 bytes per pair (measured 122.0); the caller's displacement adds 24.
    """
    n = np.array(displacement, dtype=float, copy=True).reshape(-1, 3)
    dist = np.einsum("mj,mj->m", n, n)
    np.sqrt(dist, out=dist)
    zero = dist == 0
    if intersection_radius is not None and np.any(dist < intersection_radius):
        raise PngfAdmissionError("Exterior observations intersect volume cells; move the plane outside the physical lens")
    safe = np.where(zero, 1., dist)
    n /= safe[:, None]
    kr = safe * k
    phase = np.multiply(kr, -1j)
    np.exp(phase, out=phase)
    f = safe * safe
    f *= safe
    f *= 4 * math.pi
    phase /= f
    np.multiply(kr, kr, out=f)
    tmp = f.astype(complex)
    A = np.multiply(kr, -1j)
    tmp += A
    tmp -= 1
    np.multiply(phase, tmp, out=A)
    tmp[:] = f
    tmp *= -1
    B = np.multiply(kr, 3j)
    tmp += B
    tmp += 3
    np.multiply(phase, tmp, out=B)
    if np.any(zero):
        A[zero] = 0
        B[zero] = 0
    return A, B, n


def streamed_dyadic(observers_m, sources_m, moments, frequency_hz, *, cancel=None,
                    intersection_radius: float | None = None, stage: str = "during exterior observations") -> np.ndarray:
    """E[obs] = sum_src G(obs - src) moments[src] in bounded chunks; no operator stored."""
    observers, sources = _array(observers_m, 3), _array(sources_m, 3)
    moments = _array(moments, complex_value=True).reshape(len(sources), 3)
    k = 2 * math.pi * float(frequency_hz) / C0
    out = np.zeros((len(observers), 3), dtype=complex)
    source_chunk = min(CELL_CHUNK, len(sources))
    observer_chunk = max(PROBE_CHUNK, (PROBE_CHUNK * CELL_CHUNK) // max(source_chunk, 1))
    for ps in range(0, len(observers), observer_chunk):
        _check_cancel(cancel, stage)
        pts = observers[ps:ps + observer_chunk]
        for cs in range(0, len(sources), source_chunk):
            src = sources[cs:cs + source_chunk]
            m = moments[cs:cs + source_chunk]
            A, B, n = _kernel_scalars((pts[:, None, :] - src[None, :, :]).reshape(-1, 3), k,
                                      intersection_radius=intersection_radius)
            A = A.reshape(len(pts), len(src))
            B = B.reshape(len(pts), len(src))
            n = n.reshape(len(pts), len(src), 3)
            dot = np.einsum("pcj,cj->pc", n, m)
            dot *= B
            out[ps:ps + observer_chunk] += A @ m
            out[ps:ps + observer_chunk] += np.einsum("pc,pcj->pj", dot, n)
            # Free this block before the next displacement/kernel allocation so the
            # peak stays at the counted PAIR_BYTES per pair (measured 2026-09-22).
            del A, B, n, dot
    return out


class GreenSpectrum:
    """FFT of the six unique free-space dyadic components on the padded lattice."""

    def __init__(self, lattice: UniformLattice, frequency_hz: float, *, dtype=np.complex128, cancel=None):
        if np.dtype(dtype) not in (np.dtype(np.complex128), np.dtype(np.complex64)):
            raise PngfAdmissionError("Green spectrum dtype must be complex128 or complex64")
        if not lattice.materialized:
            raise PngfAdmissionError("Green spectrum needs a materialized lattice (admission summaries carry no cell arrays)")
        self.lattice = lattice
        self.frequency_hz = float(frequency_hz)
        self.dtype = np.dtype(dtype)
        self.padded = lattice.padded_shape
        self.flat = lattice.padded_flat
        k = 2 * math.pi * self.frequency_hz / C0
        px, py, pz = self.padded
        nx, ny, nz = lattice.shape
        def offsets(n):
            i = np.arange(2 * n)
            return np.where(i < n, i, i - 2 * n), i != n
        dx, vx = offsets(nx)
        dy, vy = offsets(ny)
        dz, vz = offsets(nz)
        valid_xy = (vx[:, None] & vy[None, :]).reshape(-1)
        self.spectrum = [np.zeros(self.padded, dtype=self.dtype) for _ in _PAIRS]
        local = np.zeros((px * py, 3))
        grid_x, grid_y = np.meshgrid(dx * lattice.pitch_m[0], dy * lattice.pitch_m[1], indexing="ij")
        local[:, 0], local[:, 1] = grid_x.reshape(-1), grid_y.reshape(-1)
        for iz in range(pz):
            _check_cancel(cancel, "during Green spectrum preparation")
            local[:, 2] = dz[iz] * lattice.pitch_m[2]
            world = local @ lattice.rotation.T
            A, B, n = _kernel_scalars(world, k)
            keep = valid_xy & vz[iz]
            for index, (a, b) in enumerate(_PAIRS):
                component = B * n[:, a] * n[:, b]
                if a == b:
                    component += A
                component[~keep] = 0
                self.spectrum[index][:, :, iz] = component.reshape(px, py)
        for index in range(len(_PAIRS)):
            _check_cancel(cancel, "during Green spectrum FFT")
            self.spectrum[index] = scipy.fft.fftn(self.spectrum[index], overwrite_x=True, workers=FFT_WORKERS).astype(self.dtype, copy=False)
        self.preparation_id = "lens-fft-bank-" + uuid.uuid4().hex[:12]

    @property
    def nbytes(self) -> int:
        return int(sum(s.nbytes for s in self.spectrum))

    def apply(self, x: np.ndarray) -> np.ndarray:
        """G x for x [N,3] on occupied cells, via 9 forward and 3 inverse FFTs.

        Two padded complex128 work arrays plus the FFT output transient.
        """
        out = np.empty((self.lattice.count, 3), dtype=complex)
        pad = np.zeros(self.padded, dtype=complex)
        acc = np.zeros(self.padded, dtype=complex)
        for a in range(3):
            acc.fill(0)
            for b in range(3):
                pad.fill(0)
                pad.reshape(-1)[self.flat] = x[:, b]
                spectrum = scipy.fft.fftn(pad, overwrite_x=True, workers=FFT_WORKERS)
                np.multiply(spectrum, self.spectrum[_PAIR_INDEX[(a, b)]], out=spectrum)
                acc += spectrum
            field = scipy.fft.ifftn(acc, overwrite_x=True, workers=FFT_WORKERS)
            out[:, a] = field.reshape(-1)[self.flat]
        return out


# --------------------------------------------------------------------------- Krylov solve

def _engine_residual(residual_k: np.ndarray, alpha: np.ndarray, incident: np.ndarray, active: np.ndarray) -> float:
    """Dense-engine residual ||Ax-b||/(||Ax||+||b||) from the BiCGSTAB residual.

    r_k = alpha (A x - b) elementwise, with A = G - diag(1/alpha), b = -E_inc.
    """
    dense = np.zeros_like(residual_k)
    dense[active] = residual_k[active] / alpha[active, None]
    ax = dense - incident
    error = np.linalg.norm(dense)
    scale = np.linalg.norm(ax) + np.linalg.norm(incident)
    return float(error / scale) if scale > 0 else float(error)


def bicgstab(apply_green: Callable, alpha: np.ndarray, incident: np.ndarray, *, tolerance: float = RESIDUAL_TOLERANCE,
             max_iterations: int = MAX_ITERATIONS, cancel=None) -> tuple[np.ndarray, dict]:
    """Solve (I - diag(alpha) G) x = diag(alpha) E_inc; return x and convergence evidence.

    Inactive cells (alpha == 0) stay zero exactly as the dense engine's masked
    identity rows. The final residual is recomputed from a true matvec.
    """
    active = alpha != 0
    def operator(v):
        result = v - alpha[:, None] * apply_green(v)
        result[~active] = v[~active]
        return result
    b = alpha[:, None] * incident
    x = np.zeros_like(b)
    r = b.copy()
    r0 = r.copy()
    rho_old = alpha_k = omega = 1.0 + 0j
    v = np.zeros_like(b)
    p = np.zeros_like(b)
    iterations = 0
    history = []
    converged = False
    while iterations < max_iterations:
        _check_cancel(cancel, "during the iterative volume solve")
        rho = np.vdot(r0, r)
        if rho == 0:
            break
        beta = (rho / rho_old) * (alpha_k / omega)
        p = r + beta * (p - omega * v)
        v = operator(p)
        denominator = np.vdot(r0, v)
        if denominator == 0:
            break
        alpha_k = rho / denominator
        s = r - alpha_k * v
        x += alpha_k * p
        iterations += 1
        residual = _engine_residual(s, alpha, incident, active)
        history.append(residual)
        if residual <= tolerance:
            r = s
            converged = True
            break
        t = operator(s)
        tt = np.vdot(t, t)
        if tt == 0:
            break
        omega = np.vdot(t, s) / tt
        x += omega * s
        r = s - omega * t
        rho_old = rho
        residual = _engine_residual(r, alpha, incident, active)
        history.append(residual)
        if residual <= tolerance:
            converged = True
            break
        if omega == 0:
            break
    true_residual = _engine_residual(b - operator(x), alpha, incident, active)
    if not np.isfinite(true_residual) or not converged or true_residual > tolerance:
        raise PngfNumericalFailure(
            f"Uniform-grid PNGF solve reached residual {true_residual:.3e} after {iterations} BiCGSTAB iterations; the declared tolerance is {tolerance:.1e}. No result is returned.")
    return x, {"solver": "BiCGSTAB", "iterations": iterations, "recursive_residual": float(history[-1]) if history else 0.0,
               "true_residual": true_residual, "tolerance": tolerance, "max_iterations": max_iterations,
               "residual_definition": "||A x - b|| / (||A x|| + ||b||) on the dense-engine scaled equation, recomputed from a true matvec"}


def polarizability(lattice: UniformLattice, permittivity, frequency_hz: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Radiatively corrected CM polarizability per cell (alpha = 0 for eps == 1) and the engine scale."""
    eps = np.broadcast_to(_array(permittivity, complex_value=True), (lattice.count,))
    if np.any((eps.real < 1) | (eps.real > 4) | (eps.imag > 0) | (eps.imag < -1) | (np.abs(eps - 1) > 3)):
        raise PngfAdmissionError("PNGF volume path supports passive nonmagnetic dielectrics: 1<=Re(epsilon)<=4, -1<=Im(epsilon)<=0; no metal/PEC")
    k = 2 * math.pi * float(frequency_hz) / C0
    phase = k * np.cbrt(lattice.cell_volume_m3) * np.abs(np.sqrt(eps))
    if np.max(phase) > MAX_MATERIAL_CELL_PHASE * (1 + 1e-12):
        raise PngfAdmissionError(f"Material cell phase {float(np.max(phase)):.4g} exceeds 0.5; explicitly refine the volume mesh")
    active = eps != 1
    alpha = np.zeros(lattice.count, dtype=complex)
    alpha_cm = 3 * lattice.cell_volume_m3 * (eps[active] - 1) / (eps[active] + 2)
    inverse_alpha = 1 / alpha_cm + 1j * k**3 / (6 * math.pi)
    alpha[active] = 1 / inverse_alpha
    scale = max(float(np.max(np.abs(inverse_alpha))) if len(inverse_alpha) else 1., 1.)
    return alpha, eps, scale, float(np.max(phase))


def solve_uniform(lattice: UniformLattice, permittivity, incident_fields, observation_points_m, background_fields, *,
                  candidate_id, cancel=None, green_dtype=np.complex128, residual_tolerance: float = RESIDUAL_TOLERANCE,
                  spectrum: GreenSpectrum | None = None, frequency_hz: float | None = None) -> dict:
    """Matrix-free counterpart of pngf.solve_volume: E_design[N,3,S] -> E_total[P,3,S]."""
    if spectrum is None:
        if frequency_hz is None:
            raise PngfAdmissionError("solve_uniform needs a frequency or a prepared Green spectrum")
        spectrum = GreenSpectrum(lattice, frequency_hz, dtype=green_dtype, cancel=cancel)
    frequency = spectrum.frequency_hz
    alpha, eps, scale, max_phase = polarizability(lattice, permittivity, frequency)
    probes = _array(observation_points_m, 3)
    if not 1 <= len(probes) <= MAX_PROBES:
        raise PngfAdmissionError(f"PNGF observations require 1-{MAX_PROBES} points")
    incident = _array(incident_fields, complex_value=True)
    background = _array(background_fields, complex_value=True)
    if incident.ndim == 2:
        incident = incident[..., None]
    if background.ndim == 2:
        background = background[..., None]
    if (incident.ndim != 3 or incident.shape[:2] != (lattice.count, 3) or incident.shape[2] < 1
            or background.shape != (len(probes), 3, incident.shape[2])):
        raise PngfAdmissionError("Incident and background fields must contain the same independent complex vector source columns")
    _check_cancel(cancel, "before the iterative volume solve")
    radius = math.sqrt(3) / 2 * np.cbrt(lattice.cell_volume_m3)
    columns = incident.shape[2]
    reduced = np.empty((lattice.count, 3, columns), dtype=complex)
    scatter = np.empty_like(background)
    krylov = []
    for column in range(columns):
        x, info = bicgstab(spectrum.apply, alpha, incident[:, :, column], tolerance=residual_tolerance, cancel=cancel)
        reduced[:, :, column] = x
        scatter[:, :, column] = streamed_dyadic(probes, lattice.positions_m, x, frequency, cancel=cancel, intersection_radius=radius)
        krylov.append(info)
    total = background + scatter
    return {
        "total_fields": total, "background_fields": background.copy(), "scattered_fields": scatter, "reduced_dipoles": reduced,
        "evidence": {"method": METHOD_FFT, "candidate_id": str(candidate_id), "preparation_id": spectrum.preparation_id,
            "phase_convention": "exp(+j omega t)", "engine": ENGINE_FFT,
            "preparation": "lens-specific vacuum electric dyadic on a uniform lattice, six FFT components; no antenna-bank reuse",
            "boundary": "outgoing vacuum Green function, no truncated exterior mesh",
            "voxel_count": lattice.count, "active_voxel_count": int(np.sum(alpha != 0)), "source_columns": columns,
            "frequency_Hz": frequency, "equation_residual": float(max(info["true_residual"] for info in krylov)),
            "equation_scale": scale, "krylov": krylov, "green_spectrum_dtype": str(spectrum.dtype), "green_spectrum_bytes": spectrum.nbytes,
            "maximum_material_cell_phase": max_phase, "lattice_shape": list(lattice.shape), "padded_fft_shape": list(spectrum.padded),
            "observation_operator_reused": False, "observation_operator_streamed": True, "native_yee_preparation": False,
            "source_basis_solution_reused": False, "physical_geometry_evaluated": True, "continuum_validated": False,
            "limitations": ["Clausius-Mossotti volume discretization requires mesh convergence for each design",
                "No conductor, substrate, wave port, anisotropic or magnetic material support",
                "No native Yee/FDFD or measured lens correlation; E probes only, no H probes",
                "Source model and uncalibrated normalization remain those of the submitted aperture",
                "Iterative solve: equation residual is the declared Krylov tolerance, not a direct factorization"]},
    }


# --------------------------------------------------------------------------- accounting and admission

def accounting(lattice: UniformLattice, *, observation_count: int, source_elements: int, goal_count: int, states: int,
               observation_points: int, green_dtype=np.complex128) -> dict:
    """Exact byte accounting of every allocation class of one evaluate_fields call plus retained records."""
    n = lattice.count
    padded = int(np.prod(lattice.padded_shape))
    green_item = np.dtype(green_dtype).itemsize
    px, py, _ = lattice.padded_shape
    vector = 3 * n * COMPLEX128
    terms = {
        "runtime_overhead_measured": MEASURED_RUNTIME_OVERHEAD_BYTES,
        "lattice_materialization_peak": 88 * n + 1024 * lattice.tile_count + 65536,  # index blocks + two float temporaries (measured 88.17 B/cell) plus per-tile/fixed Python objects
        "lattice_arrays": n * (24 + 24 + 8 + 16),                                  # positions, indices, flat, permittivity
        "green_spectrum": 6 * padded * green_item,
        "green_build_transient": (112 + 6 * COMPLEX128) * px * py + padded * green_item,  # slab kernels + one FFT output
        "padded_work_arrays": 3 * padded * COMPLEX128,                             # pad, acc, FFT output transient
        "krylov_vectors": 8 * vector + n * COMPLEX128,                             # x, r, r0, p, v, s, t, b + alpha
        "operator_temporaries": 2 * vector,                                        # apply result and alpha-scaled copy
        "incident_and_solution_retained": 2 * vector,                              # incident column and solved/adjoint column
        "incident_chunk": SOURCE_CHUNK * 3 * source_elements * COMPLEX128,
        "observation_chunk": PAIR_BYTES * PROBE_CHUNK * CELL_CHUNK + 4 * PROBE_CHUNK * 3 * COMPLEX128,
        "probe_fields": 6 * observation_count * 3 * COMPLEX128,                    # tx/rx total, bare, scattered column
        "goal_basis_arrays": 2 * observation_count * 3 * source_elements * COMPLEX128,
        "retained_records_all_states": states * observation_points * (MEASURED_RECORD_BYTES_PER_POINT_STATE + MEASURED_YAML_BYTES_PER_POINT_STATE),
    }
    solve_phase = (terms["padded_work_arrays"] + terms["krylov_vectors"] + terms["operator_temporaries"]
                   + terms["incident_and_solution_retained"] + terms["incident_chunk"] + terms["observation_chunk"]
                   + terms["probe_fields"] + terms["goal_basis_arrays"])
    resident_phase = terms["lattice_arrays"] + terms["green_spectrum"] + max(terms["green_build_transient"], solve_phase)
    peak = (terms["runtime_overhead_measured"] + max(terms["lattice_materialization_peak"], resident_phase)
            + terms["retained_records_all_states"])
    return {"terms": terms, "solve_phase_bytes": int(solve_phase), "peak_bytes": int(peak),
            "green_spectrum_dtype": str(np.dtype(green_dtype)), "cells": n, "padded_points": padded,
            "solves_per_state": 2 + 3 * goal_count, "krylov_vector_bytes": vector}


def _elements(aperture: dict) -> int:
    if aperture["kind"] == "custom":
        return len(aperture["elements"])
    if aperture["kind"] == "single":
        return 1
    return aperture["counts"][0] * (1 if aperture["kind"] == "ula" else aperture["counts"][1])


def preflight_fft(spec: dict, candidate: dict, *, observation_count: int | None = None, green_dtype=np.complex128) -> dict:
    """Whole-job admission for the uniform-grid path: exact requirement versus the scene budget.

    Raises PngfAdmissionError when the geometry is not exactly representable; a
    representable but over-budget job returns ``admissible: False`` with the
    exact requirement in bytes and cells (nothing is allocated or reduced).
    """
    from metaclaw_solvers.lens import analytical
    lattice, geometry = uniform_voxelize_candidate(spec, candidate)
    solver = spec["solver"]
    memory = int(spec.get("optimization", {}).get("max_memory_mb", 512) * 1024**2)
    scene_max_voxels = int(solver.get("max_voxels", _dense.MAX_VOXELS))
    goal_count = max((len(analytical.goal_points(spec, beam)[0]) for beam in spec["beams"]), default=1)
    observation = spec["observation"]
    points = len(observation["points_m"]) if observation.get("points_m") else int(np.prod(observation["grid_shape"]))
    if points > MAX_PROBES:
        raise PngfAdmissionError(f"Requested {points} field observations exceed the {MAX_PROBES}-point bounded slice; no points were dropped")
    probes = observation_count if observation_count is not None else points + goal_count * DIAGNOSTIC_ROWS_PER_GOAL_POINT
    if probes > MAX_PROBES:
        raise PngfAdmissionError(f"Requested {probes} field observations exceed the {MAX_PROBES}-point bounded slice; no points were dropped")
    sources = max(_elements(spec["tx"]), _elements(spec["rx"]))
    states = len(spec["frequencies_Hz"]) * len(spec["beams"])
    account = accounting(lattice, observation_count=probes, source_elements=sources, goal_count=goal_count, states=states,
                         observation_points=points, green_dtype=green_dtype)
    reasons = []
    if lattice.count > scene_max_voxels:
        reasons.append(f"{lattice.count} uniform lattice voxels exceed the scene's declared solver.max_voxels {scene_max_voxels} (contract range 1-2000)")
    if account["peak_bytes"] > memory:
        reasons.append(f"whole-job requirement {account['peak_bytes']} bytes ({account['peak_bytes']/1024**2:.1f} MiB; Green spectrum {account['terms']['green_spectrum']} bytes, solve phase {account['solve_phase_bytes']} bytes, measured runtime overhead {MEASURED_RUNTIME_OVERHEAD_BYTES} bytes) exceeds the scene's optimization.max_memory_mb budget of {memory} bytes")
    result = {"admissible": not reasons, "method": METHOD_FFT, "voxel_count": lattice.count, "lattice_shape": list(lattice.shape),
              "padded_fft_shape": list(lattice.padded_shape), "selected_pitch_m": geometry["selected_pitch_m"],
              "requested_voxel_size_m": geometry["requested_voxel_size_m"], "phase_bound_pitch_m": geometry["phase_bound_pitch_m"],
              "pitch_refined_below_request": geometry["pitch_refined_below_request"], "observation_count": probes,
              "source_elements_per_aperture": sources, "solves_per_state": account["solves_per_state"], "goal_points": goal_count,
              "frequency_count": len(spec["frequencies_Hz"]), "beam_count": len(spec["beams"]),
              "scene_max_voxels": scene_max_voxels, "memory_budget_bytes": memory, "requirement": account,
              "whole_job_peak_bytes_estimate": account["peak_bytes"], "green_spectrum_dtype": account["green_spectrum_dtype"],
              "complex_field_bytes_per_state": points * 3 * 16 * 4,
              "factorization_complexity": "matrix-free BiCGSTAB; each matvec 12 FFTs of the padded lattice",
              "beam_weight_change_requires_resolve": True, "range_changes_physical_bank": False, "native_yee_preparation": False,
              "maximum_cell_aspect_ratio": geometry["maximum_cell_aspect_ratio"], "no_resolution_reduced": True}
    if reasons:
        result["reason"] = "Uniform-grid FFT path not admitted: " + "; ".join(reasons) + ". No lens, band, range, resolution or budget was changed."
    return result


def capabilities_fft() -> dict:
    return {"method": METHOD_FFT, "available": True, "selection": "automatic when the dense route is inadmissible and the stepped solid lies on one uniform lattice",
            "max_voxels": "scene solver.max_voxels and exact whole-job memory accounting against optimization.max_memory_mb",
            "solver": "BiCGSTAB, residual tolerance 1e-10 (dense-engine definition), FFT block-Toeplitz Green",
            "beam_weight_change_requires_resolve": True, "observation_operator_streamed": True, "caching": False,
            "native_yee_preparation": False, "continuum_validated": False}


# --------------------------------------------------------------------------- evaluator boundary

def _weighted_incident(aperture: dict, weights: np.ndarray, points: np.ndarray, frequency_hz: float, *, cancel=None) -> np.ndarray:
    """Beam-weighted incident field at many points, streamed through the shared source model."""
    from metaclaw_solvers.lens import analytical
    out = np.empty((len(points), 3), dtype=complex)
    for start in range(0, len(points), SOURCE_CHUNK):
        _check_cancel(cancel, "during incident field preparation")
        out[start:start + SOURCE_CHUNK] = analytical.source_basis(aperture, points[start:start + SOURCE_CHUNK], frequency_hz) @ weights
    return out


def _goal_rows(spec: dict, beam: dict, probes: np.ndarray) -> np.ndarray:
    from metaclaw_solvers.lens import analytical
    goal, _ = analytical.goal_points(spec, beam)
    rows = [index for index, point in enumerate(probes) if any(np.array_equal(point, g) for g in np.asarray(goal, float))]
    return np.asarray(rows, dtype=int)


def evaluate_fields_fft(spec: dict, candidate: dict, points_m, frequency_hz: float, beam: dict, *, cancel=None, cache=None,
                        fresh_solution: bool = False, green_dtype=np.complex128) -> dict:
    """Same return contract as pngf.evaluate_fields, solving weighted Tx/Rx columns on the uniform lattice.

    Per-element target transfer bases are recovered exactly at the goal rows by
    adjoint solves (A is complex-symmetric); other rows of ``basis_tx``/``basis_rx``
    are NaN because they are not computed on this path.
    """
    from metaclaw_solvers.lens import analytical
    cache = _dense.DEFAULT_CACHE if cache is None else cache
    probes = _array(points_m, 3)
    admission = preflight_fft(spec, candidate, observation_count=len(probes), green_dtype=green_dtype)
    if not admission["admissible"]:
        raise PngfAdmissionError(admission["reason"])
    lattice, geometry = uniform_voxelize_candidate(spec, candidate, materialize=True)
    frequency = float(frequency_hz)
    _check_cancel(cancel, "before Green spectrum preparation")
    spectrum = GreenSpectrum(lattice, frequency, dtype=green_dtype, cancel=cancel)
    alpha, eps, scale, max_phase = polarizability(lattice, lattice.permittivity, frequency)
    radius = math.sqrt(3) / 2 * np.cbrt(lattice.cell_volume_m3)
    output, krylov, apertures, weights = {}, {}, {}, {}
    for side in ("tx", "rx"):
        aperture = spec["tx"] if side == "rx" and spec.get("shared_aperture") else spec[side]
        excitation = analytical.excitation_weights(aperture, beam[side], frequency, spec["reference_frequency_Hz"], receive=(side == "rx"))
        apertures[side], weights[side] = aperture, excitation
        bare = _weighted_incident(aperture, excitation, probes, frequency, cancel=cancel)
        incident = _weighted_incident(aperture, excitation, lattice.positions_m, frequency, cancel=cancel)
        x, info = bicgstab(spectrum.apply, alpha, incident, cancel=cancel)
        del incident
        scattered = streamed_dyadic(probes, lattice.positions_m, x, frequency, cancel=cancel, intersection_radius=radius)
        del x
        output[side] = bare + scattered
        output["bare_" + side] = bare
        krylov[side] = info
    # Exact per-element transfer bases at the goal rows through adjoint solves.
    rows = _goal_rows(spec, beam, probes)
    basis = {side: np.full((len(probes), 3, len(analytical.aperture_elements(apertures[side]))), np.nan + 0j, dtype=complex) for side in ("tx", "rx")}
    adjoint = []
    for row in rows:
        for component in range(3):
            unit = np.zeros(3, dtype=complex)
            unit[component] = 1
            g = streamed_dyadic(lattice.positions_m, probes[row:row + 1], unit, frequency, cancel=cancel,
                                intersection_radius=radius, stage="during adjoint goal preparation")
            # (G - D) y = g  <=>  (I - alpha G) y = -alpha g : reuse bicgstab with incident = -g.
            y, info = bicgstab(spectrum.apply, alpha, -g, cancel=cancel)
            adjoint.append(info)
            for side in ("tx", "rx"):
                aperture = apertures[side]
                direct = analytical.source_basis(aperture, probes[row:row + 1], frequency)[0, component]
                scattered = np.zeros(basis[side].shape[-1], dtype=complex)
                for start in range(0, lattice.count, SOURCE_CHUNK):
                    _check_cancel(cancel, "during adjoint basis accumulation")
                    chunk = analytical.source_basis(aperture, lattice.positions_m[start:start + SOURCE_CHUNK], frequency)
                    scattered -= np.einsum("ci,cit->t", y[start:start + SOURCE_CHUNK], chunk)
                basis[side][row, component] = direct + scattered
            del y, g
    evidence = {"method": METHOD_FFT, "candidate_id": candidate["id"], "preparation_id": spectrum.preparation_id,
        "phase_convention": "exp(+j omega t)", "engine": ENGINE_FFT,
        "preparation": "lens-specific vacuum electric dyadic on a uniform lattice, six FFT components; no antenna-bank reuse",
        "boundary": "outgoing vacuum Green function, no truncated exterior mesh",
        "voxel_count": lattice.count, "active_voxel_count": int(np.sum(alpha != 0)),
        "source_columns": 2 + 3 * len(rows), "weighted_excitation_columns": ["tx", "rx"], "adjoint_goal_columns": 3 * len(rows),
        "frequency_Hz": frequency, "equation_residual": float(max([krylov["tx"]["true_residual"], krylov["rx"]["true_residual"]]
                                                                  + [info["true_residual"] for info in adjoint])),
        "equation_scale": scale, "krylov": {"tx": krylov["tx"], "rx": krylov["rx"], "adjoint": adjoint},
        "green_spectrum_dtype": str(spectrum.dtype), "green_spectrum_bytes": spectrum.nbytes,
        "estimated_dense_bytes": int(16 * (12 * (3 * lattice.count)**2 + 12 * 3 * lattice.count)),
        "whole_job_peak_bytes_estimate": admission["whole_job_peak_bytes_estimate"],
        "maximum_material_cell_phase": max_phase, "observation_operator_reused": False, "observation_operator_streamed": True,
        "native_yee_preparation": False, "source_basis_solution_reused": False, "operator_reused": False,
        "fresh_solution_requested": bool(fresh_solution), "beam_weight_change_requires_resolve": True,
        "goal_rows_with_exact_basis": [int(r) for r in rows], "basis_rows_not_computed_are_nan": True,
        "physical_geometry_evaluated": True, "continuum_validated": False,
        "limitations": ["Clausius-Mossotti volume discretization requires mesh convergence for each design",
            "No conductor, substrate, wave port, anisotropic or magnetic material support",
            "No native Yee/FDFD or measured lens correlation; E probes only, no H probes",
            "Source model and uncalibrated normalization remain those of the submitted aperture",
            "Iterative solve: equation residual is the declared Krylov tolerance, not a direct factorization",
            "Weighted-column solve: beam weight changes re-solve; per-element bases only at goal rows"],
        "cache": cache.snapshot(), "preflight": admission, "voxel_geometry": geometry,
        "all_physical_lenses_interact_with_both_apertures": True,
        "receive_convention": "Reciprocal test excitation uses conjugated receive combiner"}
    return {"tx": output["tx"], "rx": output["rx"], "bare_tx": output["bare_tx"], "bare_rx": output["bare_rx"],
            "basis_tx": basis["tx"], "basis_rx": basis["rx"], "evidence": evidence}
