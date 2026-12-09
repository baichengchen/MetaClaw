"""Exact, source-only two-face conductor map for a uniform planar slab.

This is NOT a PNGF material, geometry lowerer, or native boundary condition.
The slab is infinite in both tangential directions; fields vary only normally.
Its two physical faces remain separated by ``thickness_m``. Edges, corners,
vias, normal current injection, and tangential field variation are unsupported.

Convention: exp(+j*w*t), RMS E_x and H_y, z from left to right. Currents into
the slab are [H_y(0), -H_y(t)] in A/m; E is V/m. Thus Re(E^H J) is accepted
power per area in W/m^2, with no extra factor of one half. Maxwell gives
E'=-j*w*mu*H, H'=-(sigma+w*epsilon*tan_delta+j*w*epsilon)*E.

The independently derived exact Dirichlet-to-Neumann map has even/odd
admittances q/(j*w*mu) * [tanh(q*t/2), coth(q*t/2)]. Keeping these parity
channels avoids cancellation of large matrix entries in the thin-slab limit.
The material constants are explicit, including vacuum constants if desired.
No physical qualification or solver-execution claim follows from this map.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _positive(name: str, value: float, *, zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not math.isfinite(number) or (number < 0 if zero else number <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def _faces(values: object) -> np.ndarray:
    result = np.asarray(values, dtype=np.complex128)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError("face values must contain exactly two finite complex RMS scalars")
    return result


def _matrix(even: complex, odd: complex) -> np.ndarray:
    return np.array([[(even + odd) / 2, (even - odd) / 2],
                     [(even - odd) / 2, (even + odd) / 2]], dtype=np.complex128)


@dataclass(frozen=True)
class PlanarConductor:
    """Homogeneous scalar conductor, without any finite lateral geometry."""

    frequency_hz: float
    thickness_m: float
    conductivity_S_m: float
    epsilon_F_m: float
    mu_H_m: float
    loss_tangent: float = 0.0

    def __post_init__(self) -> None:
        for name in ("frequency_hz", "thickness_m", "conductivity_S_m",
                     "epsilon_F_m", "mu_H_m", "loss_tangent"):
            object.__setattr__(self, name, _positive(name, getattr(self, name),
                                                   zero=name == "loss_tangent"))
        # Refuse overflow/underflow rather than returning a plausible matrix.
        with np.errstate(all="ignore"):
            q = np.sqrt(complex(1j * self.omega * self.mu_H_m * self.gamma_S_m))
            x = q * self.thickness_m
            parity = self._parity(q, x)
        if (not np.isfinite([q, x, *parity]).all() or q.real <= 0 or
                abs(x) == 0 or min(abs(v) for v in parity) == 0):
            raise ValueError("slab scales cannot be represented by finite complex128 values")

    @property
    def omega(self) -> float:
        return 2 * math.pi * self.frequency_hz

    @property
    def gamma_S_m(self) -> complex:
        """Total admittance density; dielectric dissipation is included once."""
        return complex(self.conductivity_S_m + self.omega * self.epsilon_F_m * self.loss_tangent,
                       self.omega * self.epsilon_F_m)

    @property
    def q_per_m(self) -> complex:
        # Principal square root has positive real and imaginary parts here.
        return complex(np.sqrt(1j * self.omega * self.mu_H_m * self.gamma_S_m))

    @property
    def attenuation_length_m(self) -> float:
        """1/Re(q); equals the usual skin depth in the good-conductor limit."""
        return 1 / self.q_per_m.real

    def _parity(self, q: complex, x: complex) -> tuple[complex, complex]:
        a = q / (1j * self.omega * self.mu_H_m)
        # tanh(x/2) written without the overflow-prone complex libm tanh path.
        b = -np.expm1(-x) / (1 + np.exp(-x))
        return complex(a * b), complex(a / b)

    @property
    def parity_admittance_S(self) -> tuple[complex, complex]:
        return self._parity(self.q_per_m, self.q_per_m * self.thickness_m)

    def admittance_S(self) -> np.ndarray:
        """Two-face field map, not a finite-width wire terminal admittance."""
        return _matrix(*self.parity_admittance_S)

    def impedance_ohm(self) -> np.ndarray:
        even, odd = self.parity_admittance_S
        return _matrix(1 / even, 1 / odd)

    def currents_A_m(self, electric_faces_V_m: object) -> np.ndarray:
        left, right = _faces(electric_faces_V_m)
        even, odd = self.parity_admittance_S
        a, b = even * ((left + right) / 2), odd * ((left - right) / 2)
        result = np.array([a + b, a - b])
        if not np.isfinite(result).all():
            raise ValueError("face drive overflows the admitted complex128 map")
        return result

    def accepted_power_W_m2(self, electric_faces_V_m: object) -> float:
        left, right = _faces(electric_faces_V_m)
        even, odd = self.parity_admittance_S
        with np.errstate(all="ignore"):
            value = 2 * (even.real * np.square(np.abs((left + right) / 2)) +
                         odd.real * np.square(np.abs((left - right) / 2)))
        if not math.isfinite(value) or value < 0:
            raise ValueError("nonfinite or nonpassive slab power")
        return float(value)

    def scattering(self, reference_ohm: float) -> np.ndarray:
        """Plane-wave field scattering at two real positive wave impedances.

        The reference is a wave impedance, not a claimed RFIC terminal 50 ohm
        normalization. Both references must be equal for this parity formula.
        """
        reference = _positive("reference_ohm", reference_ohm)
        channels = []
        for y in self.parity_admittance_S:
            # Equivalent to (1-R*y)/(1+R*y), avoiding overflow of R*y.
            z = 1 / y
            channels.append((z - reference) / (z + reference))
        return _matrix(*channels)

    def fields(self, z_m: object, electric_faces_V_m: object) -> tuple[np.ndarray, np.ndarray]:
        """Recover exact planar E_x,H_y without exp(+q*t) overflow.

        This does not reconstruct edge/fringing/via fields of a real shape.
        At most one million samples may be requested per call.
        """
        raw = np.asarray(z_m)
        if np.iscomplexobj(raw):
            raise ValueError("sample positions must be real")
        z = np.asarray(raw, dtype=np.float64)
        if (z.ndim != 1 or len(z) > 1_000_000 or not np.isfinite(z).all() or
                np.any(z < 0) or np.any(z > self.thickness_m)):
            raise ValueError("sample positions must be a bounded 1D array inside the slab")
        left, right = _faces(electric_faces_V_m)
        q, t = self.q_per_m, self.thickness_m
        denominator = -np.expm1(-2 * q * t)
        a, b = np.exp(-q * z), np.exp(-q * (t - z))
        ca, cb = np.exp(-2 * q * (t - z)), np.exp(-2 * q * z)
        # expm1 retains small differences for thin layers.
        e = (left * a * (-np.expm1(-2 * q * (t - z))) +
             right * b * (-np.expm1(-2 * q * z))) / denominator
        h = q * (left * a * (1 + ca) - right * b * (1 + cb)) / (
            denominator * 1j * self.omega * self.mu_H_m)
        if not np.isfinite(e).all() or not np.isfinite(h).all():
            raise ValueError("field recovery overflows complex128")
        return e, h

    def scope(self) -> dict:
        return {
            "schema": "metahz.planar-conductor-dtn/1",
            "method": "exact_uniform_planar_two_face_Maxwell",
            "phasor": "exp(+j*omega*t)", "amplitude": "RMS",
            "normal_coordinate": "z: left=0, right=thickness_m",
            "entering_current": "[H_y(left), -H_y(right)]",
            "frequency_hz": self.frequency_hz, "thickness_m": self.thickness_m,
            "conductivity_S_m": self.conductivity_S_m, "epsilon_F_m": self.epsilon_F_m,
            "mu_H_m": self.mu_H_m, "loss_tangent": self.loss_tangent,
            "physical_geometry_qualified": False, "native_boundary_implemented": False,
            "unsupported": ["finite lateral edges or corners", "vias or normal current injection",
                            "tangential field variation or oblique spatial harmonics",
                            "nonuniform/anisotropic/rough conductor", "semiconductor compact terminals"],
        }
