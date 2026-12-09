"""Bounded free-space discrete-dipole Maxwell reference solver.

This is a collocation volume-discretization nucleus for passive, low-contrast,
nonmagnetic dielectrics, not a conductor, layered-medium, or driven-port antenna
solver. SI units and the exp(-i*omega*t) phasor convention are used throughout;
passive permittivity has a nonnegative imaginary part and outgoing waves have
exp(+i*k*r). Cubic cell volumes use Clausius--Mossotti polarizability with the
radiative-reaction correction. No empirical RF curves are used.

The discrete system and its energy accounting follow the discrete-dipole
formulation described by Draine and Flatau, DDSCAT 7.2 user guide, sections 2,
3, and 14 (https://arxiv.org/abs/1202.3424). The continuum-to-dipole
approximation must be checked separately by mesh refinement and independent
solutions such as Mie theory. A small residual or conserved discrete power
does not establish continuum accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


VACUUM_LIGHT_SPEED_M_S = 299_792_458.0
IMPORTED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
VACUUM_PERMITTIVITY_F_M = 8.854_187_8128e-12
HARD_MAX_DIPOLES = 800
HARD_MAX_DENSE_BYTES = 512 * 1024 * 1024
MAX_CELL_MATERIAL_PHASE = 0.5
MAX_CLOUD_RADIUS_PHASE = 4.0
MAX_ABSOLUTE_INCIDENT_PHASE = 1e6
QUADRATURE_RELATIVE_TOLERANCE = 1e-5
POWER_BALANCE_RELATIVE_TOLERANCE = 2e-5
RESIDUAL_RELATIVE_TOLERANCE = 1e-10


class DipoleVolumeError(ValueError):
    """The request is outside this solver's admitted numerical domain."""


class DipoleVolumeConvergenceError(DipoleVolumeError):
    """A linear solve or independent radiation/power check did not pass."""


@dataclass(frozen=True)
class DipoleVolumeResult:
    """SI dipole solution and unmodified numerical diagnostics.

    Cross sections refer to an incident plane wave in vacuum. The scattering
    cross section is independently integrated over the sphere, not obtained
    by subtracting absorption from extinction. No negative powers are clipped.
    """

    dipole_moments_cm: NDArray[np.complex128]
    local_electric_field_v_m: NDArray[np.complex128]
    relative_residual: float
    extinction_cross_section_m2: float
    scattering_cross_section_m2: float
    absorption_cross_section_m2: float
    power_balance_relative_error: float
    quadrature_relative_error: float
    dipole_count: int
    active_dipole_count: int
    frequency_hz: float
    quadrature_order: int
    max_material_cell_phase: float


def _positive_integer(value: Any, name: str, maximum: int, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise DipoleVolumeError(f"{name} must be an integer")
    number = int(value)
    if not minimum <= number <= maximum:
        raise DipoleVolumeError(f"{name} must be between {minimum} and {maximum}")
    return number


def _finite_scalar(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0 or np.iscomplexobj(value):
        raise DipoleVolumeError(f"{name} must be a real finite scalar")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DipoleVolumeError(f"{name} must be a real finite scalar") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise DipoleVolumeError(f"{name} must be finite" + (" and positive" if positive else ""))
    return number


def _cell_values(value: Any, count: int, name: str, *, complex_values: bool) -> NDArray:
    dtype = np.complex128 if complex_values else np.float64
    if isinstance(value, (bool, np.bool_)):
        raise DipoleVolumeError(f"{name} must not contain booleans")
    if isinstance(value, np.ndarray):
        if value.ndim and value.shape != (count,):
            raise DipoleVolumeError(f"{name} must be a scalar or an array of length {count}")
        if value.dtype.kind == "b":
            raise DipoleVolumeError(f"{name} must not contain booleans")
    elif isinstance(value, (list, tuple)):
        if len(value) != count:
            raise DipoleVolumeError(f"{name} must be a scalar or an array of length {count}")
        if any(isinstance(item, (bool, np.bool_)) for item in value):
            raise DipoleVolumeError(f"{name} must not contain booleans")
    if not complex_values and np.iscomplexobj(value):
        raise DipoleVolumeError(f"{name} must be real")
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DipoleVolumeError(f"{name} must be numeric") from exc
    if array.ndim == 0:
        # Validate even scalar material/volume inputs for an empty geometry.
        if not np.isfinite(array):
            raise DipoleVolumeError(f"{name} must be finite")
        return np.full(count, array.item(), dtype=dtype)
    if array.shape != (count,):
        raise DipoleVolumeError(f"{name} must be a scalar or an array of length {count}")
    if not np.all(np.isfinite(array)):
        raise DipoleVolumeError(f"{name} must be finite")
    return array.copy()


def _readonly(array: NDArray) -> NDArray:
    owned = array.copy()
    owned.flags.writeable = False
    return owned


def _relative_difference(left: float, right: float) -> float:
    denominator = max(abs(left), abs(right))
    return abs(left - right) / denominator if denominator else 0.0


def _integrated_scattering(
    positions: NDArray[np.float64],
    reduced_dipoles: NDArray[np.complex128],
    wavenumber: float,
    incident_amplitude_squared: float,
    order: int,
) -> float:
    """Integrate the full dipole far field with product spherical quadrature.

    reduced_dipoles is p/epsilon_0, so E_far = exp(ikr)/r * k^2/(4*pi)
    * (I-nn) sum_j (p_j/epsilon_0) exp(-ik*n.r_j). Gaussian integration in
    cos(theta) needs no extra sin(theta) weight. Azimuth uses the periodic
    trapezoid rule. Batching bounds temporary storage independently of N.
    """
    cosine, weights = np.polynomial.legendre.leggauss(order)
    phi_count = 2 * order
    phi = 2.0 * math.pi * np.arange(phi_count, dtype=np.float64) / phi_count
    azimuth_weight = 2.0 * math.pi / phi_count
    integrated = 0.0
    for z, weight in zip(cosine, weights):
        radius = math.sqrt(max(0.0, 1.0 - z * z))
        directions = np.column_stack((radius * np.cos(phi), radius * np.sin(phi), np.full(phi_count, z)))
        phase = np.exp(-1j * wavenumber * (directions @ positions.T))
        coherent = phase @ reduced_dipoles
        transverse = coherent - directions * np.sum(directions * coherent, axis=1)[:, None]
        integrated += float(weight) * azimuth_weight * float(np.sum(np.abs(transverse) ** 2))
    return wavenumber**4 * integrated / (16.0 * math.pi**2 * incident_amplitude_squared)


def solve_dipole_volume(
    positions_m: Any,
    cell_volume_m3: Any,
    relative_permittivity: Any,
    frequency_hz: float,
    *,
    incident_direction: Any = (0.0, 0.0, 1.0),
    polarization: Any = (1.0, 0.0, 0.0),
    incident_amplitude_v_m: complex = 1.0,
    quadrature_order: int = 16,
    max_dipoles: int = HARD_MAX_DIPOLES,
) -> DipoleVolumeResult:
    """Solve a bounded passive dielectric cloud under plane-wave illumination.

    ``positions_m`` is N-by-3. Volume and relative permittivity may be scalar
    or length N. Direction is a real unit vector; polarization is a complex
    unit vector transverse to it. Dipole moments are returned in coulomb
    metres (``cm`` in the field name means C*m, not centimetres).

    Admission is intentionally conservative: 1 <= Re(epsilon_r) <= 4,
    0 <= Im(epsilon_r) <= 1, |epsilon_r-1| <= 3, |sqrt(epsilon_r)|*k*d <=
    0.5, and k times the cloud radius <= 4. Nonzero cells are represented as
    cubic-volume dipoles. Centres must be separated by at least the mean of
    their cell side lengths; this numerical check is not CAD containment or
    a general geometry nonintersection certificate.

    Dense resources are checked before allocating the interaction matrix.
    Radiation is integrated at ``quadrature_order`` and twice that order;
    inadequate agreement or discrete power balance raises an error. These
    checks never adjust, clamp, or rescale the computed cross sections.
    """
    cap = _positive_integer(max_dipoles, "max_dipoles", HARD_MAX_DIPOLES)
    order = _positive_integer(quadrature_order, "quadrature_order", 64, 2)
    try:
        count = len(positions_m)
    except TypeError as exc:
        raise DipoleVolumeError("positions_m must be an N-by-3 sized sequence") from exc
    if count > cap:
        raise DipoleVolumeError(f"dipole count {count} exceeds dense reference limit {cap}")
    # Four dense complex matrices conservatively include the matrix, LAPACK
    # factorization/copy, and solve workspace. This cap cannot be overridden.
    estimated_dense_bytes = 4 * (3 * count) ** 2 * np.dtype(np.complex128).itemsize
    if estimated_dense_bytes > HARD_MAX_DENSE_BYTES:
        raise DipoleVolumeError("dense reference memory estimate exceeds the fixed byte limit")
    if np.iscomplexobj(positions_m):
        raise DipoleVolumeError("positions_m must be real")
    try:
        positions = np.asarray(positions_m, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DipoleVolumeError("positions_m must be numeric") from exc
    if count == 0 and positions.shape == (0,):
        positions = positions.reshape(0, 3)
    if positions.shape != (count, 3) or not np.all(np.isfinite(positions)):
        raise DipoleVolumeError("positions_m must be a finite N-by-3 array")
    positions = positions.copy()
    frequency = _finite_scalar(frequency_hz, "frequency_hz", positive=True)
    wavenumber = 2.0 * math.pi * frequency / VACUUM_LIGHT_SPEED_M_S
    if not math.isfinite(wavenumber) or not 1e-10 < wavenumber < 1e10:
        raise DipoleVolumeError("frequency is outside the numerical scaling domain")
    volumes = _cell_values(cell_volume_m3, count, "cell_volume_m3", complex_values=False)
    eps = _cell_values(relative_permittivity, count, "relative_permittivity", complex_values=True)
    if np.any(volumes <= 0):
        raise DipoleVolumeError("cell volumes must be positive")
    # Empty requests still validate scalar values against the same domain.
    check_volumes = np.asarray(cell_volume_m3) if count == 0 else volumes
    check_eps = np.asarray(relative_permittivity, dtype=np.complex128) if count == 0 else eps
    if np.any(check_volumes <= 0):
        raise DipoleVolumeError("cell volumes must be positive")
    if np.any((check_eps.real < 1) | (check_eps.real > 4) | (check_eps.imag < 0) | (check_eps.imag > 1) | (np.abs(check_eps - 1) > 3)):
        raise DipoleVolumeError("only passive low-contrast dielectric permittivities are supported; no conductors")
    cell_sides = np.cbrt(volumes)
    material_phase = np.abs(np.sqrt(eps)) * wavenumber * cell_sides
    if np.any(material_phase > MAX_CELL_MATERIAL_PHASE):
        raise DipoleVolumeError("material cell phase exceeds 0.5; refine the volume discretization")
    direction = np.asarray(incident_direction)
    if np.iscomplexobj(direction):
        raise DipoleVolumeError("incident_direction must be real")
    try:
        direction = direction.astype(np.float64)
        pol = np.asarray(polarization, dtype=np.complex128)
        amplitude = complex(incident_amplitude_v_m)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DipoleVolumeError("incident wave must contain numeric values") from exc
    if direction.shape != (3,) or pol.shape != (3,) or not np.all(np.isfinite(direction)) or not np.all(np.isfinite(pol)):
        raise DipoleVolumeError("incident direction and polarization must be finite three-vectors")
    if not np.isclose(np.linalg.norm(direction), 1.0, rtol=0, atol=1e-10):
        raise DipoleVolumeError("incident_direction must be normalized")
    if not np.isclose(np.linalg.norm(pol), 1.0, rtol=0, atol=1e-10) or abs(np.dot(direction, pol)) > 1e-10:
        raise DipoleVolumeError("polarization must be normalized and transverse to incident_direction")
    if not np.isfinite(amplitude) or not 1e-100 < abs(amplitude) < 1e100:
        raise DipoleVolumeError("incident amplitude must be finite and nonzero within the numerical scaling domain")
    amplitude_squared = abs(amplitude) ** 2
    if count:
        # Translation removes irrelevant large phase factors and avoids loss of
        # geometry precision. Returned p and E use the original incident phase.
        origin = positions[0].copy()
        with np.errstate(over="ignore", invalid="ignore"):
            centered = positions - origin
        if not np.all(np.isfinite(centered)):
            raise DipoleVolumeError("position differences overflow")
        radius = np.max(np.linalg.norm(centered - np.mean(centered, axis=0), axis=1))
        if not np.isfinite(radius) or wavenumber * radius > MAX_CLOUD_RADIUS_PHASE:
            raise DipoleVolumeError("cloud extent exceeds the bounded angular/discretization domain")
        for index in range(count - 1):
            distances = np.linalg.norm(centered[index + 1 :] - centered[index], axis=1)
            minimum = 0.5 * (cell_sides[index + 1 :] + cell_sides[index])
            if np.any(distances < minimum * (1.0 - 1e-12)):
                raise DipoleVolumeError("dipole centres are coincident or closer than their cell exclusion distances")
        absolute_phase = wavenumber * float(np.dot(origin, direction))
        if not math.isfinite(absolute_phase) or abs(absolute_phase) > MAX_ABSOLUTE_INCIDENT_PHASE:
            raise DipoleVolumeError("absolute incident phase exceeds the precision domain; translate the geometry near the origin")
        global_phase = np.exp(1j * absolute_phase)
    else:
        centered = positions
        global_phase = 1.0 + 0.0j
    incident = amplitude * np.exp(1j * wavenumber * (centered @ direction))[:, None] * pol[None, :]
    active_mask = eps != 1.0
    active_positions = centered[active_mask]
    active_eps = eps[active_mask]
    active_volumes = volumes[active_mask]
    active_count = int(np.count_nonzero(active_mask))
    reduced = np.zeros((count, 3), dtype=np.complex128)
    local_field = incident.copy()
    if not active_count:
        return DipoleVolumeResult(
            _readonly(reduced), _readonly(local_field * global_phase), 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, count, 0, frequency, 2 * order,
            float(np.max(material_phase)) if count else 0.0,
        )
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            alpha_cm = 3.0 * active_volumes * (active_eps - 1.0) / (active_eps + 2.0)
            inverse_alpha = 1.0 / alpha_cm - 1j * wavenumber**3 / (6.0 * math.pi)
            matrix = np.zeros((3 * active_count, 3 * active_count), dtype=np.complex128)
            eye = np.eye(3, dtype=np.float64)
            for index in range(active_count):
                separation = active_positions[index] - active_positions
                distance = np.linalg.norm(separation, axis=1)
                # The diagonal is the analytical radiatively corrected cell
                # self term, never a softened or arbitrary nonzero radius.
                distance[index] = 1.0
                normal = separation / distance[:, None]
                kr = wavenumber * distance
                dyadic = np.exp(1j * kr)[:, None, None] / (4.0 * math.pi * distance[:, None, None] ** 3) * (
                    (kr**2 + 1j * kr - 1.0)[:, None, None] * eye[None, :, :]
                    + (-kr**2 - 3j * kr + 3.0)[:, None, None] * normal[:, :, None] * normal[:, None, :]
                )
                dyadic[index] = -inverse_alpha[index] * eye
                matrix[3 * index : 3 * index + 3, :] = -dyadic.transpose(1, 0, 2).reshape(3, -1)
            rhs = incident[active_mask].reshape(-1)
            # Scaling avoids SI-volume magnitudes dominating LAPACK's matrix
            # norm; the original physical equation remains unchanged.
            matrix_scale = float(np.max(np.abs(inverse_alpha)))
            matrix /= matrix_scale
            rhs_scaled = rhs / matrix_scale
            solution = np.linalg.solve(matrix, rhs_scaled)
            relative_residual = float(np.linalg.norm(matrix @ solution - rhs_scaled) / np.linalg.norm(rhs_scaled))
            if not np.all(np.isfinite(solution)) or not math.isfinite(relative_residual) or relative_residual > RESIDUAL_RELATIVE_TOLERANCE:
                raise DipoleVolumeConvergenceError("linear-system residual failed the reference tolerance")
            active_reduced = solution.reshape(active_count, 3)
            reduced[active_mask] = active_reduced
            # E_local is the exciting field acting on each polarizable cell.
            local_field[active_mask] = inverse_alpha[:, None] * active_reduced
            # Vacuum cells do not enter the matrix, but their field still
            # includes radiation from every nonzero dipole in the cloud.
            for index in np.flatnonzero(~active_mask):
                separation = centered[index] - active_positions
                distance = np.linalg.norm(separation, axis=1)
                normal = separation / distance[:, None]
                kr = wavenumber * distance
                dyadic = np.exp(1j * kr)[:, None, None] / (4.0 * math.pi * distance[:, None, None] ** 3) * (
                    (kr**2 + 1j * kr - 1.0)[:, None, None] * eye[None, :, :]
                    + (-kr**2 - 3j * kr + 3.0)[:, None, None] * normal[:, :, None] * normal[:, None, :]
                )
                local_field[index] += np.einsum("nij,nj->i", dyadic, active_reduced)
            extinction = float(wavenumber * np.imag(np.vdot(incident[active_mask], active_reduced)) / amplitude_squared)
            # Intrinsic material absorption excludes the radiative-reaction
            # term. This expression equals -Im(1/alpha_CM), but avoids
            # subtracting nearly equal radiative powers in a lossless medium.
            intrinsic_loss = active_eps.imag / (active_volumes * np.abs(active_eps - 1.0) ** 2)
            absorption = float(wavenumber * np.sum(intrinsic_loss * np.sum(np.abs(active_reduced) ** 2, axis=1)) / amplitude_squared)
            scattering_coarse = _integrated_scattering(active_positions, active_reduced, wavenumber, amplitude_squared, order)
            scattering = _integrated_scattering(active_positions, active_reduced, wavenumber, amplitude_squared, 2 * order)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise DipoleVolumeConvergenceError("numerical solve exceeded its stable scaling/conditioning domain") from exc
    quadrature_error = _relative_difference(scattering, scattering_coarse)
    power_error = _relative_difference(extinction, scattering + absorption)
    diagnostics = (extinction, scattering, absorption, quadrature_error, power_error)
    if not all(math.isfinite(value) for value in diagnostics):
        raise DipoleVolumeConvergenceError("cross-section diagnostics are nonfinite")
    if quadrature_error > QUADRATURE_RELATIVE_TOLERANCE:
        raise DipoleVolumeConvergenceError(
            f"far-field quadrature insufficient: relative change {quadrature_error:.6g}; increase quadrature_order"
        )
    if extinction < 0 or scattering < 0 or absorption < 0 or power_error > POWER_BALANCE_RELATIVE_TOLERANCE:
        raise DipoleVolumeConvergenceError(f"passive discrete power balance failed: relative error {power_error:.6g}")
    physical_dipoles = VACUUM_PERMITTIVITY_F_M * reduced * global_phase
    physical_fields = local_field * global_phase
    if not np.all(np.isfinite(physical_dipoles)) or not np.all(np.isfinite(physical_fields)):
        raise DipoleVolumeConvergenceError("returned SI fields or dipoles are nonfinite")
    return DipoleVolumeResult(
        _readonly(physical_dipoles),
        _readonly(physical_fields), relative_residual, extinction,
        scattering, absorption, power_error, quadrature_error, count,
        active_count, frequency, 2 * order, float(np.max(material_phase)),
    )
