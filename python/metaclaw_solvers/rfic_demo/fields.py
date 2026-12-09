"""Prescribed-current Hertzian dipole fields for the bounded RFIC demo.

All phasors are peak values with time convention Re(X exp(+j omega t)).
The coordinate-free equations retain electrostatic, induction, and radiation
terms, from W. C. Chew, Purdue ECE604, Lecture 25, equations 25.2.7–25.2.8:
https://engineering.purdue.edu/wcchew/ece604f20/Lecture%20Notes/Lect25.pdf

This one-way analytical model does not extract antenna impedance or model
conductors, package/PCB scattering, or the interior of the RF components.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
import math
from typing import Any

import numpy as np

from .contracts import CONSTANTS

C0_M_S = CONSTANTS["c0_m_s"]
# The model intentionally uses this engineering approximation to mu0.
MU0_H_M = CONSTANTS["mu0_H_m"]
EPS0_F_M = CONSTANTS["eps0_F_m"]
ETA0_OHM = CONSTANTS["eta0_ohm"]
EFFECTIVE_LENGTH_M = 0.006
EXCLUSION_RADIUS_M = 0.012
FIELD_MODEL = "hertzian_free_space_v1"
PHASOR_CONVENTION = "peak_exp_positive_jwt"
GRID_SHAPE = (129, 129)
EXTENT_M = (-0.4, 0.4, -0.4, 0.4)


def _finite_scalar(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(scalar) or (positive and scalar <= 0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite")
    return scalar


def evaluate_fields(
    points_m: Any,
    current_peak: complex,
    frequency_Hz: float,
    tilt_deg: float = 0.0,
    *,
    effective_length_m: float = EFFECTIVE_LENGTH_M,
    exclusion_radius_m: float = EXCLUSION_RADIUS_M,
    c0_m_s: float = C0_M_S,
    mu0_H_m: float = MU0_H_M,
) -> dict[str, np.ndarray]:
    """Evaluate E/H at arbitrary Cartesian points, preserving leading shape.

    ``points_m`` has shape (..., 3). Outputs E_V_m, H_A_m and
    S_average_W_m2 have that shape; valid_mask has shape (...,). Excluded
    samples are explicitly marked invalid and store finite zeros. Zero
    excitation gives exact zeros at every sample without division by zero.
    """
    points = np.asarray(points_m, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("points_m must contain finite Cartesian coordinates (..., 3)")
    if isinstance(current_peak, (bool, np.bool_)):
        raise ValueError("current_peak must be a finite complex peak current in A")
    try:
        current = complex(current_peak)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("current_peak must be a finite complex peak current in A") from exc
    if not (math.isfinite(current.real) and math.isfinite(current.imag)):
        raise ValueError("current_peak must be a finite complex peak current in A")
    frequency = _finite_scalar(frequency_Hz, "frequency_Hz", positive=True)
    tilt = _finite_scalar(tilt_deg, "tilt_deg")
    length = _finite_scalar(effective_length_m, "effective_length_m", positive=True)
    exclusion = _finite_scalar(exclusion_radius_m, "exclusion_radius_m", positive=True)
    c0 = _finite_scalar(c0_m_s, "c0_m_s", positive=True)
    mu0 = _finite_scalar(mu0_H_m, "mu0_H_m", positive=True)
    if exclusion < 2.0 * length:
        raise ValueError("exclusion_radius_m must be at least twice effective_length_m")

    original_shape = points.shape
    flat = points.reshape((-1, 3))
    radii = np.linalg.norm(flat, axis=1)
    valid = radii >= exclusion
    electric = np.zeros(flat.shape, dtype=np.complex128)
    magnetic = np.zeros(flat.shape, dtype=np.complex128)
    if current != 0j and np.any(valid):
        r = radii[valid]
        rhat = flat[valid] / r[:, None]
        alpha = math.radians(tilt)
        axis = np.array([math.sin(alpha), 0.0, math.cos(alpha)])
        ct = rhat @ axis
        omega = 2.0 * math.pi * frequency
        eps0 = 1.0 / (mu0 * c0**2)
        q = omega * r / c0
        current_moment = current * length
        retarded = np.exp(-1j * q)
        radial_term = (2.0 * ct * (1.0 + 1j * q))[:, None] * rhat
        transverse_term = (1.0 + 1j * q - q**2)[:, None] * (
            ct[:, None] * rhat - axis
        )
        electric[valid] = (
            current_moment * retarded / (1j * omega * eps0 * 4.0 * math.pi * r**3)
        )[:, None] * (radial_term + transverse_term)
        magnetic[valid] = (
            current_moment * retarded * (1.0 + 1j * q) / (4.0 * math.pi * r**2)
        )[:, None] * np.cross(axis, rhat)
    if not np.isfinite(electric).all() or not np.isfinite(magnetic).all():
        raise ValueError("field evaluation exceeded finite numerical range")
    poynting = 0.5 * np.real(np.cross(electric, np.conjugate(magnetic)))
    return {
        "E_V_m": electric.reshape(original_shape),
        "H_A_m": magnetic.reshape(original_shape),
        "S_average_W_m2": poynting.reshape(original_shape),
        "valid_mask": valid.reshape(original_shape[:-1]),
    }


def compute_field(
    project: Mapping[str, Any],
    current_peak: complex,
    cancel_check: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Compute the fixed display plane using only a solved feed-current phasor.

    Caller validates the complete project and supplies the selected MNA current.
    Cancellation callbacks may raise the worker's cancellation exception, or
    return True. No source-power or amplifier-gain value drives this evaluator.
    ``arrays`` is suitable for np.savez_compressed; ``transport`` contains only
    finite JSON-compatible values. Metadata/run binding belongs to the worker.
    """
    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check() is True:
            raise InterruptedError("RFIC field calculation cancelled")

    check_cancelled()
    field = project["field"]
    analysis = project["analysis"]
    antenna = project["parts"]["ANT1"]
    frequency = _finite_scalar(analysis["carrier_Hz"], "carrier_Hz", positive=True)
    tilt = _finite_scalar(field["tilt_deg"], "tilt_deg")
    length = _finite_scalar(antenna["effective_length_m"], "effective_length_m", positive=True)
    exclusion = _finite_scalar(field["exclusion_radius_m"], "exclusion_radius_m", positive=True)
    if field.get("model") != FIELD_MODEL or field.get("plane") != "xz":
        raise ValueError("Only hertzian_free_space_v1 on the xz plane is supported")
    if tuple(field.get("grid_shape", ())) != GRID_SHAPE or tuple(field.get("extent_m", ())) != EXTENT_M:
        raise ValueError("RFIC field plane is fixed at 129 x 129, -0.4 to +0.4 meters")
    if length != EFFECTIVE_LENGTH_M or exclusion != EXCLUSION_RADIUS_M:
        raise ValueError("RFIC field model fixes effective length at 6 mm and exclusion at 12 mm")
    if analysis.get("phasor_convention") != PHASOR_CONVENTION:
        raise ValueError("RFIC fields require peak_exp_positive_jwt phasors")
    if not (2e9 <= frequency <= 3e9 and 0.0 <= tilt <= 90.0):
        raise ValueError("RFIC fields support 2–3 GHz carrier and 0–90 degree tilt")

    x_m = np.linspace(EXTENT_M[0], EXTENT_M[1], GRID_SHAPE[1])
    z_m = np.linspace(EXTENT_M[2], EXTENT_M[3], GRID_SHAPE[0])
    x_grid, z_grid = np.meshgrid(x_m, z_m, indexing="xy")
    points = np.stack((x_grid, np.zeros_like(x_grid), z_grid), axis=-1)
    electric = np.zeros((*GRID_SHAPE, 3), dtype=np.complex128)
    magnetic = np.zeros_like(electric)
    poynting = np.zeros((*GRID_SHAPE, 3), dtype=np.float64)
    valid = np.zeros(GRID_SHAPE, dtype=bool)
    # Small row chunks make cancellation observable without replacing the
    # numerical result with an animation or a partial success.
    for start in range(0, GRID_SHAPE[0], 16):
        check_cancelled()
        stop = min(start + 16, GRID_SHAPE[0])
        evaluated = evaluate_fields(points[start:stop], current_peak, frequency, tilt)
        electric[start:stop] = evaluated["E_V_m"]
        magnetic[start:stop] = evaluated["H_A_m"]
        poynting[start:stop] = evaluated["S_average_W_m2"]
        valid[start:stop] = evaluated["valid_mask"]
    check_cancelled()
    e_rms = np.linalg.norm(electric, axis=-1) / math.sqrt(2.0)
    h_rms = np.linalg.norm(magnetic, axis=-1) / math.sqrt(2.0)
    arrays = {
        "x_m": x_m,
        "z_m": z_m,
        "points_m": points,
        "E_V_m": electric,
        "H_A_m": magnetic,
        "S_average_W_m2": poynting,
        "valid_mask": valid,
        "E_rms_V_m": e_rms,
        "H_rms_A_m": h_rms,
    }
    current = complex(current_peak)
    transport = {
        "model": FIELD_MODEL,
        "phasor_convention": PHASOR_CONVENTION,
        "shape": list(GRID_SHAPE),
        "order": "z-major-x-fast",
        "x_m": x_m.tolist(),
        "z_m": z_m.tolist(),
        "ez_real_V_m": electric[..., 2].real.ravel().tolist(),
        "ez_imag_V_m": electric[..., 2].imag.ravel().tolist(),
        "e_rms_V_m": e_rms.ravel().tolist(),
        "h_rms_A_m": h_rms.ravel().tolist(),
        "valid_mask": valid.ravel().tolist(),
        "carrier_Hz": frequency,
        "tilt_deg": tilt,
        "effective_length_m": length,
        "exclusion_radius_m": exclusion,
        "current_peak_A": {"re": current.real, "im": current.imag},
        "default_scale_V_m": baseline_display_scale(),
    }
    check_cancelled()
    return {"arrays": arrays, "transport": transport}


@lru_cache(maxsize=1)
def baseline_display_scale() -> float:
    """Fixed color range from baseline |Ez| outside one baseline wavelength.

    This reference establishes the display ruler, never a result or a drive.
    It stays independent of subsequent gain/frequency/orientation changes.
    """
    frequency = 2.45e9
    k = 2.0 * math.pi * frequency / C0_M_S
    radiation_resistance = ETA0_OHM * (k * EFFECTIVE_LENGTH_M) ** 2 / (6.0 * math.pi)
    baseline_current = 0.2 / (50.0 + 0.5 + radiation_resistance)
    axis = np.linspace(-0.4, 0.4, 129)
    x_grid, z_grid = np.meshgrid(axis, axis, indexing="xy")
    points = np.stack((x_grid, np.zeros_like(x_grid), z_grid), axis=-1)
    result = evaluate_fields(points, baseline_current, frequency)
    outside_wavelength = np.linalg.norm(points, axis=-1) >= C0_M_S / frequency
    return float(np.max(np.abs(result["E_V_m"][..., 2][outside_wavelength])))
