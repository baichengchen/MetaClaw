"""Bounded dielectric PNGF using a free-space discrete-dipole Green bank.

The existing PNGF active-block engine solves real dielectric volume currents;
this adapter is NOT the native Yee/FDFD bank builder or an ideal phase screen.
The precomputed vacuum electric dyadic includes its radiative, induction and
electrostatic terms. Radiatively corrected Clausius--Mossotti cells approximate
the volume. SI units, exp(+j omega t), outgoing exp(-j k r), passive Im(eps)<=0.

Preparation, incident bases, and observation operators have independent bounded
caches. Physical/material changes cannot inherit a candidate's solved fields.
No observation-range choice enters a physical preparation key.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import threading
from typing import Any
import uuid

import numpy as np

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
MAX_VOXELS = 384
MAX_PROBES = 16384
MAX_MATERIAL_CELL_PHASE = 0.5
MAX_BANK_BYTES = 256 * 1024**2
MAX_CACHE_BYTES = 64 * 1024**2
METHOD = "experimental_pngf_dielectric_discrete_dipole"


class PngfAdmissionError(ValueError):
    """A requested physical problem exceeds this explicitly bounded method."""


def _array(value, columns=None, *, complex_value=False):
    if not complex_value and np.iscomplexobj(value):
        raise PngfAdmissionError("Coordinates and volumes must be real SI values")
    a = np.asarray(value, dtype=np.complex128 if complex_value else np.float64)
    if columns is not None and (a.ndim != 2 or a.shape[1] != columns):
        raise PngfAdmissionError(f"Expected a finite N-by-{columns} array")
    if not np.all(np.isfinite(a)):
        raise PngfAdmissionError("All solver inputs must be finite")
    return a


def _key(*values):
    """Exact in-memory values, without a separate checksum/audit workflow."""
    return tuple((v.shape, v.dtype.str, v.tobytes()) if isinstance(v, np.ndarray) else v for v in values)


@dataclass
class LensPngfCache:
    """Thread-safe bounded caches; cache identity never serves as run identity."""
    operators: OrderedDict = field(default_factory=OrderedDict)
    backgrounds: OrderedDict = field(default_factory=OrderedDict)
    observations: OrderedDict = field(default_factory=OrderedDict)
    solutions: OrderedDict = field(default_factory=OrderedDict)
    counts: dict = field(default_factory=lambda: {"operator_builds": 0, "background_builds": 0,
                                               "observation_builds": 0, "factorizations": 0})
    lock: Any = field(default_factory=threading.RLock, repr=False)

    @staticmethod
    def _bytes(value):
        if isinstance(value, np.ndarray):
            return value.nbytes
        if isinstance(value, bytes):
            return len(value)
        if isinstance(value, DielectricBank):
            return value.green.nbytes+value.positions_m.nbytes+value.volumes_m3.nbytes
        if isinstance(value, (tuple, list)):
            return sum(LensPngfCache._bytes(v) for v in value)
        return 0

    def resident_bytes(self):
        with self.lock:
            return sum(self._bytes(k)+self._bytes(v) for name in
                       ("operators", "backgrounds", "observations", "solutions")
                       for k, v in getattr(self, name).items())

    def get_or_build(self, layer, key, builder, *, refresh=False):
        with self.lock:
            store = getattr(self, layer)
            if refresh:
                store.pop(key, None)
            if key in store:
                store.move_to_end(key)
                return store[key], True
            result = builder()
            store[key] = result
            maximum = 2 if layer in ("operators", "solutions") else 8
            while len(store) > maximum:
                store.popitem(last=False)
            # Bound retained operators, observations and source bases together.
            while self.resident_bytes() > MAX_CACHE_BYTES:
                for name in ("observations", "backgrounds", "solutions", "operators"):
                    other = getattr(self, name)
                    if other:
                        other.popitem(last=False)
                        break
            self.counts[{"operators": "operator_builds", "backgrounds": "background_builds",
                         "observations": "observation_builds", "solutions": "factorizations"}[layer]] += 1
            return result, False

    def snapshot(self):
        with self.lock:
            return dict(self.counts)


DEFAULT_CACHE = LensPngfCache()


@dataclass(frozen=True)
class DielectricBank:
    preparation_id: str
    positions_m: np.ndarray
    volumes_m3: np.ndarray
    frequency_hz: float
    green: np.ndarray
    estimate_bytes: int


def electric_dyadic(observers_m, sources_m, frequency_hz, *, self_diagonal=False):
    """Map p/epsilon0 [V m²] to electric field [V/m], with no far-field fit."""
    observers, sources = _array(observers_m, 3), _array(sources_m, 3)
    r = observers[:, None, :] - sources[None, :, :]
    distance = np.linalg.norm(r, axis=2)
    if self_diagonal:
        if not np.array_equal(observers, sources):
            raise PngfAdmissionError("Self-term treatment requires the same physical catalogue")
        np.fill_diagonal(distance, 1.0)
    if np.any(distance <= 0):
        raise PngfAdmissionError("Coincident source and field locations are singular")
    normal = r / distance[..., None]
    kr = 2 * math.pi * float(frequency_hz) / C0 * distance
    tensor = np.exp(-1j * kr)[..., None, None] / (4 * math.pi * distance[..., None, None]**3) * (
        (kr**2 - 1j * kr - 1)[..., None, None] * np.eye(3)
        + (-kr**2 + 3j * kr + 3)[..., None, None] * normal[..., :, None] * normal[..., None, :])
    if self_diagonal:
        tensor[np.arange(len(sources)), np.arange(len(sources))] = 0
    return tensor.transpose(0, 2, 1, 3).reshape(3 * len(observers), 3 * len(sources))


def prepare_bank(positions_m, volumes_m3, frequency_hz, *, cache=None,
                 memory_budget_bytes=MAX_BANK_BYTES):
    """Prepare a lens-specific vacuum bank; no existing antenna bank is read."""
    cache = DEFAULT_CACHE if cache is None else cache
    positions = _array(positions_m, 3).copy()
    count = len(positions)
    volumes = np.broadcast_to(_array(volumes_m3), (count,)).copy()
    frequency = float(frequency_hz)
    if not 0 < frequency <= 1e12 or not np.isfinite(frequency):
        raise PngfAdmissionError("Frequency must be finite and in (0, 1 THz]")
    if not 1 <= count <= MAX_VOXELS:
        raise PngfAdmissionError(f"PNGF dielectric budget admits 1–{MAX_VOXELS} voxels; requested {count}. No geometry was reduced.")
    if np.any(volumes <= 0):
        raise PngfAdmissionError("All volume cells must have positive physical volume")
    estimate = int(16 * (12 * (3 * count)**2 + 12 * 3 * count))
    if estimate > MAX_BANK_BYTES or estimate+MAX_CACHE_BYTES > int(memory_budget_bytes):
        raise PngfAdmissionError(f"PNGF preparation requires approximately {estimate} bytes, above the supplied memory budget")
    for index, center in enumerate(positions[:-1]):
        distance = np.linalg.norm(positions[index+1:] - center, axis=1)
        if np.any(distance < .999999 * .5 * (np.cbrt(volumes[index+1:]) + np.cbrt(volumes[index]))):
            raise PngfAdmissionError("Volume cells overlap; refine or separate physical lenses")
    bank_key = _key(METHOD, "vacuum-open-space", frequency, positions, volumes)
    def build():
        green = electric_dyadic(positions, positions, frequency, self_diagonal=True)
        for a in (positions, volumes, green):
            a.flags.writeable = False
        return DielectricBank("lens-bank-" + uuid.uuid4().hex[:12], positions, volumes, frequency, green, estimate)
    bank, reused = cache.get_or_build("operators", bank_key, build)
    return bank, reused


def solve_volume(bank, relative_permittivity, incident_fields, observation_points_m,
                 background_fields, *, candidate_id, cache=None, cancel=None, fresh_solution=False):
    """Solve every independent illumination column and add its background field.

    Inputs E_design[N,3,S], E_background[P,3,S]; output E_total[P,3,S].
    Beam weights may be applied after this linear-basis solve. A solved result
    always receives the submitted candidate identity, never a cache identity.
    """
    import torch
    from metaclaw_solvers.pngf_gpu.engine import PngfEngine

    cache = DEFAULT_CACHE if cache is None else cache
    count = len(bank.positions_m)
    eps = np.broadcast_to(_array(relative_permittivity, complex_value=True), (count,))
    if np.any((eps.real < 1) | (eps.real > 4) | (eps.imag > 0) | (eps.imag < -1) | (np.abs(eps - 1) > 3)):
        raise PngfAdmissionError("PNGF volume path supports passive nonmagnetic dielectrics: 1<=Re(epsilon)<=4, -1<=Im(epsilon)<=0; no metal/PEC")
    k = 2 * math.pi * bank.frequency_hz / C0
    phase = k * np.cbrt(bank.volumes_m3) * np.abs(np.sqrt(eps))
    if np.max(phase) > MAX_MATERIAL_CELL_PHASE * (1 + 1e-12):
        raise PngfAdmissionError(f"Material cell phase {float(np.max(phase)):.4g} exceeds 0.5; explicitly refine the volume mesh")
    probes = _array(observation_points_m, 3)
    if not 1 <= len(probes) <= MAX_PROBES:
        raise PngfAdmissionError(f"PNGF observations require 1–{MAX_PROBES} points")
    incident = _array(incident_fields, complex_value=True)
    background = _array(background_fields, complex_value=True)
    if incident.ndim == 2:
        incident = incident[..., None]
    if background.ndim == 2:
        background = background[..., None]
    if (incident.ndim != 3 or incident.shape[:2] != (count, 3) or incident.shape[2] < 1
            or background.shape != (len(probes), 3, incident.shape[2])):
        raise PngfAdmissionError("Incident and background fields must contain the same independent complex vector source columns")
    if cancel is not None and cancel():
        raise InterruptedError("Lens evaluation cancelled before factorization")
    active = eps != 1
    alpha_cm = 3 * bank.volumes_m3[active] * (eps[active] - 1) / (eps[active] + 2)
    inverse_alpha = 1 / alpha_cm + 1j * k**3 / (6 * math.pi)
    effective = bank.green.copy()
    components = np.flatnonzero(np.repeat(active, 3))
    effective[components, components] -= np.repeat(inverse_alpha, 3)
    # Normalize the equation without changing its solution, avoiding a mixture
    # of inverse-volume diagonal magnitudes and unit inactive rows.
    equation_scale = max(float(np.max(np.abs(inverse_alpha))) if len(inverse_alpha) else 1., 1.)
    green_tensor = torch.as_tensor(effective[None] / equation_scale, dtype=torch.complex128)
    rhs = torch.as_tensor(incident.reshape(3 * count, -1)[None].copy() / equation_scale, dtype=torch.complex128)
    def factor_and_solve():
        engine = PngfEngine(green_tensor, rhs[:, :, 0], torch.zeros((1, 3, 3 * count), dtype=torch.complex128),
                            np.repeat(active, 3), memory_budget_bytes=MAX_BANK_BYTES, residual_tolerance=1e-10)
        dipoles, _, residual = engine.solve_sources(rhs)
        return dipoles.numpy()[0], residual
    (reduced, residual), solution_reused = cache.get_or_build("solutions",
        _key(bank.preparation_id, eps, incident), factor_and_solve, refresh=fresh_solution)
    scatter = np.empty_like(background)
    all_observations_reused = True
    for start in range(0, len(probes), 128):
        if cancel is not None and cancel():
            raise InterruptedError("Lens evaluation cancelled during exterior observations")
        points = probes[start:start+128]
        distances = np.linalg.norm(points[:, None] - bank.positions_m[None], axis=2)
        if np.any(distances < np.sqrt(3)/2 * np.cbrt(bank.volumes_m3)[None]):
            raise PngfAdmissionError("Exterior observations intersect volume cells; move the plane outside the physical lens")
        observation, reused = cache.get_or_build("observations", _key(bank.preparation_id, points),
            lambda points=points: electric_dyadic(points, bank.positions_m, bank.frequency_hz))
        all_observations_reused &= reused
        scatter[start:start+128] = (observation @ reduced).reshape(len(points), 3, -1)
    total = background + scatter
    return {
        "total_fields": total, "background_fields": background.copy(), "scattered_fields": scatter,
        "reduced_dipoles": reduced.reshape(count, 3, -1).copy(),
        "evidence": {"method": METHOD, "candidate_id": str(candidate_id), "preparation_id": bank.preparation_id,
            "phase_convention": "exp(+j omega t)", "engine": "metaclaw_solvers.pngf_gpu.engine.PngfEngine",
            "preparation": "lens-specific vacuum electric dyadic; no antenna-bank reuse",
            "boundary": "outgoing vacuum Green function, no truncated exterior mesh",
            "voxel_count": count, "active_voxel_count": int(np.sum(active)), "source_columns": incident.shape[2],
            "frequency_Hz": bank.frequency_hz, "equation_residual": float(max(residual)),
            "maximum_material_cell_phase": float(max(phase)), "estimated_dense_bytes": bank.estimate_bytes,
            "observation_operator_reused": bool(all_observations_reused), "native_yee_preparation": False,
            "source_basis_solution_reused": solution_reused,
            "fresh_solution_requested": bool(fresh_solution),
            "physical_geometry_evaluated": True, "continuum_validated": False,
            "limitations": ["Clausius-Mossotti volume discretization requires mesh convergence for each design",
                "No conductor, substrate, wave port, anisotropic or magnetic material support",
                "No native Yee/FDFD or measured lens correlation; E probes only, no H probes",
                "Source model and uncalibrated normalization remain those of the submitted aperture"],
            "cache": cache.snapshot()},
    }


def capabilities():
    """Expose actual implementation boundaries, including blocked families."""
    from metaclaw_solvers.lens import pngf_fft
    return {"method": METHOD, "available": True, "max_voxels": MAX_VOXELS,
        "uniform_grid_fft_path": pngf_fft.capabilities_fft(),
        "max_material_cell_phase": MAX_MATERIAL_CELL_PHASE, "max_observations": MAX_PROBES,
        "variable_dielectric": True, "material_loss": True, "multiple_excitation_columns": True,
        "multiple_disjoint_lenses": True, "complex_E_observations": True, "complex_H_observations": False,
        "conductive_occupancy": False, "native_yee_preparation": False,
        "supported_families": ["dielectric_thickness"],
        "unsupported": {"reflective": "Metal backing requires a conductor-capable native bank; this volume path is dielectric only",
            "ideal_phase": "An ideal phase sheet has no dielectric volume and cannot claim PNGF validation",
            "grin": "Effective permittivity versus infill needs a characterized material model",
            "metasurface": "A characterized complex unit-cell table/native pattern model is required"}}


def _rotation(pose):
    x, y, z = np.deg2rad(pose.get("rotation_deg", [0., 0., 0.]))
    cx, cy, cz, sx, sy, sz = np.cos(x), np.cos(y), np.cos(z), np.sin(x), np.sin(y), np.sin(z)
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.]]) @ np.array(
        [[cy, 0, sy], [0, 1., 0], [-sy, 0, cy]]) @ np.array([[1., 0, 0], [0, cx, -sx], [0, sx, cx]])


def voxelize_candidate(spec, candidate):
    """Use exact tile volumes, with explicitly reported dipole discretization.

    Each tile is partitioned into equal small cuboids. Cuboids are represented
    by their centers and equivalent-volume CM polarizability. Aspect ratios
    above 1.5 are refused. This is a numerical representation of the exact
    exported stepped solid; it is never silently substituted for that solid.
    """
    solver = spec["solver"]
    pitch = float(solver["voxel_size_m"])
    if not np.isfinite(pitch) or pitch <= 0:
        raise PngfAdmissionError("voxel_size_m must be positive")
    maximum = min(MAX_VOXELS, int(solver.get("max_voxels", MAX_VOXELS)))
    lower, upper = np.asarray(solver["domain_min_m"]), np.asarray(solver["domain_max_m"])
    positions, volumes, permittivity, shape_ratios, cell_sizes = [], [], [], [], []
    lenses = candidate.get("lenses", [])
    if not lenses:
        return np.empty((0, 3)), np.empty(0), np.empty(0, complex), {"voxel_count": 0}
    for lens in lenses:
        if lens.get("family") != "dielectric_thickness" or lens.get("interaction") != "transmissive":
            raise PngfAdmissionError("PNGF dielectric evaluation requires a realized transmissive thickness lens; no phase sheet or metal-backed substitution")
        nx, ny = lens["grid_shape"]
        width, height = lens["size_m"]
        thickness = np.asarray(lens["thickness_m"], dtype=float).reshape(ny, nx)
        material = lens["material"]
        eps = float(material["epsilon_r"]) * (1-1j * float(material["loss_tangent"]))
        if not (1 <= eps.real <= 4 and -1 <= eps.imag <= 0 and abs(eps-1) <= 3):
            raise PngfAdmissionError("Volume PNGF only admits passive low-contrast dielectrics, Re(epsilon) from 1 to 4 and -1<=Im(epsilon)<=0")
        required_pitch = MAX_MATERIAL_CELL_PHASE * C0 / (2 * math.pi * max(spec["frequencies_Hz"]) * abs(np.sqrt(eps)))
        if pitch > required_pitch * (1+1e-12):
            raise PngfAdmissionError(f"Requested voxel size {pitch:g} m exceeds this material/band bound {required_pitch:.6g} m. Set a finer explicit mesh; no resolution was changed.")
        rotation, origin = _rotation(lens["transform"]), np.asarray(lens["transform"]["position_m"], float)
        for iy in range(ny):
            for ix in range(nx):
                h = float(thickness[iy, ix])
                if h <= 0:
                    continue
                center_x, center_y = (ix+.5)*width/nx-width/2, (iy+.5)*height/ny-height/2
                if lens.get("shape") == "circle" and (center_x/(width/2))**2+(center_y/(height/2))**2 > 1:
                    continue
                dimensions = np.array([width/nx, height/ny, h])
                subdivisions = np.maximum(1, np.ceil(dimensions/pitch-1e-10).astype(int))
                count = int(np.prod(subdivisions))
                if len(positions)+count > maximum:
                    raise PngfAdmissionError(f"Physical lens requires more than {maximum} volume cells (next tile reaches {len(positions)+count}); increase compute capability or explicitly choose a smaller physical example. No lens, band or range was reduced.")
                sizes = dimensions/subdivisions
                ratio = float(max(sizes)/min(sizes))
                if ratio > 1.5+1e-10:
                    raise PngfAdmissionError("Volume cells have aspect ratio above 1.5; select a finer isotropic mesh compatible with the physical thickness")
                axes = [(np.arange(n)+.5)*d/n for n, d in zip(subdivisions, dimensions)]
                centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
                centers += [ix*width/nx-width/2, iy*height/ny-height/2, 0.]
                world = centers @ rotation.T + origin
                half_world = .5 * np.abs(rotation) @ sizes
                if np.any(world-half_world < lower-1e-12) or np.any(world+half_world > upper+1e-12):
                    raise PngfAdmissionError("Physical lens extends outside the explicitly bounded full-wave domain; update domain bounds")
                positions.extend(world)
                volumes.extend([float(np.prod(sizes))]*count)
                permittivity.extend([eps]*count)
                shape_ratios.extend([ratio]*count)
                cell_sizes.extend([sizes.tolist()]*count)
    return (np.asarray(positions, float).reshape(-1, 3), np.asarray(volumes), np.asarray(permittivity, complex),
        {"voxel_count": len(positions), "requested_voxel_size_m": pitch,
         "maximum_cell_aspect_ratio": max(shape_ratios, default=1.),
         "voxel_representation": "Exact stepped-solid cell volumes; equivalent-volume isotropic dipole quadrature",
         "positions_m": [list(map(float, row)) for row in positions], "cell_sizes_m": cell_sizes,
         "volumes_m3": volumes, "material_epsilon_real": [v.real for v in permittivity],
         "material_epsilon_imag": [v.imag for v in permittivity]})


def _uniform_grid_preflight(spec, candidate, observation_count, dense_rejection):
    """Consult the uniform-lattice FFT path only after the dense route was rejected.

    The dense rejection text is always retained. A geometry that is not exactly
    representable on one uniform lattice keeps the original rejection; a
    representable geometry receives the FFT path's own whole-job admission,
    which fails closed with its exact byte/cell requirement.
    """
    from metaclaw_solvers.lens import pngf_fft
    try:
        admission = pngf_fft.preflight_fft(spec, candidate, observation_count=observation_count)
    except (ValueError, KeyError, TypeError) as exc:
        return dict(dense_rejection, uniform_grid_path={"representable": False, "reason": str(exc)})
    admission["dense_rejection"] = dense_rejection["reason"]
    if not admission["admissible"]:
        admission["reason"] = f"{dense_rejection['reason']} {admission['reason']}"
        admission["max_voxels"] = MAX_VOXELS
    return admission


def preflight(spec, candidate, *, observation_count=None):
    """Admission and cost arithmetic before any matrix allocation or solve.

    The dense discrete-dipole route is checked first and is unchanged. Only when
    it is inadmissible is the uniform-lattice FFT route consulted.
    """
    dense = _dense_preflight(spec, candidate, observation_count=observation_count)
    if dense["admissible"]:
        return dense
    return _uniform_grid_preflight(spec, candidate, observation_count, dense)


def _dense_preflight(spec, candidate, *, observation_count=None):
    """Dense-route admission exactly as before the uniform-lattice path existed."""
    try:
        positions, volumes, eps, geometry = voxelize_candidate(spec, candidate)
        count = len(positions)
        estimate = int(16*(12*(3*count)**2+12*3*count))
        memory = int(spec.get("optimization", {}).get("max_memory_mb", 512)*1024**2)
        points = observation_count if observation_count is not None else int(np.prod(spec["observation"]["grid_shape"]))
        if points > MAX_PROBES:
            raise PngfAdmissionError(f"Requested {points} field observations exceed the {MAX_PROBES}-point bounded slice; no points were dropped")
        def elements(aperture):
            if aperture["kind"] == "custom":
                return len(aperture["elements"])
            if aperture["kind"] == "single":
                return 1
            return aperture["counts"][0] * (1 if aperture["kind"] == "ula" else aperture["counts"][1])
        source_count = elements(spec["tx"])+elements(spec["rx"])
        source_workspace = 6*(count+points)*3*16*source_count
        total_estimate = estimate+MAX_CACHE_BYTES+source_workspace
        if estimate > MAX_BANK_BYTES or total_estimate > memory:
            raise PngfAdmissionError(f"Estimated dense solve, source bases and bounded cache require {total_estimate} bytes, above the supplied {memory}-byte budget or dense solver cap")
        return {"admissible": True, "method": METHOD, "voxel_count": count,
            "dense_peak_bytes_per_frequency": estimate, "observation_count": points,
            "cache_resident_byte_limit": MAX_CACHE_BYTES,
            "source_basis_columns": source_count, "source_basis_workspace_bytes": source_workspace,
            "total_working_estimate_bytes": total_estimate,
            "frequency_count": len(spec["frequencies_Hz"]), "beam_count": len(spec["beams"]),
            "complex_field_bytes_per_state": points*3*16*4,
            "factorization_complexity": f"O(({3*count})^3) per physical material/frequency",
            "range_changes_physical_bank": False, "native_yee_preparation": False,
            "maximum_cell_aspect_ratio": geometry.get("maximum_cell_aspect_ratio", 1.)}
    except (ValueError, KeyError, TypeError) as exc:
        return {"admissible": False, "method": METHOD, "reason": str(exc),
                "max_voxels": MAX_VOXELS, "native_yee_preparation": False}


def _freeze(value):
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def evaluate_fields(spec, candidate, points_m, frequency_hz, beam, *, cancel=None, cache=None, fresh_solution=False):
    """Shared-evaluator boundary; compute every physical lens for both apertures."""
    from metaclaw_solvers.lens import analytical
    cache = DEFAULT_CACHE if cache is None else cache
    probes = _array(points_m, 3)
    admission = preflight(spec, candidate, observation_count=len(probes))
    if not admission["admissible"]:
        raise PngfAdmissionError(admission["reason"])
    if admission["method"] != METHOD:
        # Dense route inadmissible; the uniform-lattice FFT route was admitted
        # within the scene's own declared budget. The dense code below is untouched.
        from metaclaw_solvers.lens import pngf_fft
        return pngf_fft.evaluate_fields_fft(spec, candidate, probes, frequency_hz, beam, cancel=cancel, cache=cache,
                                            fresh_solution=fresh_solution)
    positions, volumes, eps, voxel_geometry = voxelize_candidate(spec, candidate)
    if not len(positions):
        tx = analytical.source_fields(spec, "tx", beam, probes, frequency_hz)
        rx = analytical.source_fields(spec, "rx", beam, probes, frequency_hz)
        return {"tx": tx, "rx": rx, "bare_tx": tx.copy(), "bare_rx": rx.copy(),
                "basis_tx": analytical.source_basis(spec["tx"], probes, frequency_hz),
                "basis_rx": analytical.source_basis(spec["rx"], probes, frequency_hz),
                "evidence": {"method": METHOD, "candidate_id": candidate["id"], "no_lens": True,
                             "physical_geometry_evaluated": True, "native_yee_preparation": False}}
    bank, reused = prepare_bank(positions, volumes, frequency_hz, cache=cache,
        memory_budget_bytes=int(spec.get("optimization", {}).get("max_memory_mb", 256)*1024**2))
    incident_columns, background_columns, weights = [], [], []
    counts = []
    for side in ("tx", "rx"):
        aperture = spec["tx"] if side == "rx" and spec.get("shared_aperture") else spec[side]
        # The aperture key includes source model, polarization, orientation,
        # calibration and frequency response; beam weights do not enter it.
        basis_key = _key(_freeze(aperture), float(frequency_hz), positions)
        basis, _ = cache.get_or_build("backgrounds", basis_key,
            lambda aperture=aperture: analytical.source_basis(aperture, positions, frequency_hz))
        direct_key = _key(_freeze(aperture), float(frequency_hz), probes)
        direct, _ = cache.get_or_build("backgrounds", direct_key,
            lambda aperture=aperture: analytical.source_basis(aperture, probes, frequency_hz))
        excitation = analytical.excitation_weights(aperture, beam[side], frequency_hz,
                                                  spec["reference_frequency_Hz"], receive=(side == "rx"))
        incident_columns.append(basis)
        background_columns.append(direct)
        weights.append(excitation)
        counts.append(basis.shape[-1])
    result = solve_volume(bank, eps, np.concatenate(incident_columns, axis=-1), probes,
        np.concatenate(background_columns, axis=-1), candidate_id=candidate["id"], cache=cache, cancel=cancel,
        fresh_solution=fresh_solution)
    tx = result["total_fields"][..., :counts[0]] @ weights[0]
    rx = result["total_fields"][..., counts[0]:] @ weights[1]
    result["evidence"].update({"operator_reused": reused, "preflight": admission,
        "voxel_geometry": voxel_geometry, "frequency_Hz": float(frequency_hz),
        "all_physical_lenses_interact_with_both_apertures": True,
        "receive_convention": "Reciprocal test excitation uses conjugated receive combiner"})
    return {"tx": tx, "rx": rx, "bare_tx": background_columns[0] @ weights[0],
            "bare_rx": background_columns[1] @ weights[1],
            "basis_tx": result["total_fields"][..., :counts[0]],
            "basis_rx": result["total_fields"][..., counts[0]:], "evidence": result["evidence"]}
