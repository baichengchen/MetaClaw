"""Independent homogeneous-sphere Maxwell reference for kernel verification.

Uses the spherical-Bessel boundary-condition expansion, not a dipole mesh or
polarizability approximation. SI units, vacuum background, mu_r=1, exp(-iwt),
outgoing h_n^(1), passive Im(epsilon_r)>=0. Deliberately limited to moderate
size/contrast; this is not a general-purpose replacement for a Mie library.

Equations: Bohren & Huffman, Absorption and Scattering of Light by Small
Particles, ch. 4; independently documented at
https://miepython.readthedocs.io/en/3.0.2/07_algorithm.html .
That library accepts the opposite sign of the imaginary refractive index.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import spherical_jn, spherical_yn


SPEED_OF_LIGHT_M_S = 299_792_458.0
IMPORTED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class SphereCrossSections:
    size_parameter: float
    multipole_order: int
    scattering_m2: float
    extinction_m2: float
    absorption_m2: float
    scattering_efficiency: float
    extinction_efficiency: float


def sphere_cross_sections(
    radius_m: float, frequency_hz: float, relative_permittivity: complex
) -> SphereCrossSections:
    """Return the converged truncated Mie expansion for one passive sphere.

    Accepted scope: 1e-3 <= ka <= 10, 1 <= Re(eps) <= 4, 0 <= Im(eps) <= 1.
    Outputs are mathematical benchmark cross sections, never antenna efficiency.
    """
    if isinstance(radius_m, (bool, complex)) or isinstance(frequency_hz, (bool, complex)):
        raise ValueError("radius and frequency must be positive finite real numbers")
    radius, frequency = float(radius_m), float(frequency_hz)
    if not all(math.isfinite(v) and v > 0 for v in (radius, frequency)):
        raise ValueError("radius and frequency must be positive finite real numbers")
    if isinstance(relative_permittivity, bool):
        raise ValueError("relative permittivity must be a passive dielectric")
    eps = complex(relative_permittivity)
    if not (math.isfinite(eps.real) and math.isfinite(eps.imag)
            and 1 <= eps.real <= 4 and 0 <= eps.imag <= 1):
        raise ValueError("reference supports only 1<=Re(eps)<=4 and 0<=Im(eps)<=1")
    area = math.pi * radius * radius
    if not math.isfinite(area) or area < sys.float_info.min:
        raise ValueError("sphere area is outside the representable numerical domain")
    x = 2 * math.pi * (frequency / SPEED_OF_LIGHT_M_S) * radius
    if not 1e-3 <= x <= 10:
        raise ValueError("reference size parameter ka must be in [1e-3, 10]")
    n_stop = int(math.ceil(x + 4 * x ** (1 / 3) + 2)) + 4
    if eps == 1:
        return SphereCrossSections(x, n_stop, 0., 0., 0., 0., 0.)
    orders = np.arange(1, n_stop + 1)
    m = np.sqrt(eps)
    mx = m * x
    jx = spherical_jn(orders, x)
    jmx = spherical_jn(orders, mx)
    yx = spherical_yn(orders, x)
    psi = x * jx
    psi_prime = jx + x * spherical_jn(orders, x, derivative=True)
    psi_m = mx * jmx
    psi_m_prime = jmx + mx * spherical_jn(orders, mx, derivative=True)
    xi = x * (jx + 1j * yx)
    xi_prime = psi_prime + 1j * (yx + x * spherical_yn(orders, x, derivative=True))
    a = (m * psi_m * psi_prime - psi * psi_m_prime) / (
        m * psi_m * xi_prime - xi * psi_m_prime
    )
    b = (psi_m * psi_prime - m * psi * psi_m_prime) / (
        psi_m * xi_prime - m * xi * psi_m_prime
    )
    qsca_terms = 2 / x**2 * (2 * orders + 1) * (np.abs(a)**2 + np.abs(b)**2)
    qext_terms = 2 / x**2 * (2 * orders + 1) * np.real(a + b)
    qsca, qext = float(sum(qsca_terms)), float(sum(qext_terms))
    if not all(math.isfinite(v) for v in (qsca, qext)):
        raise ArithmeticError("nonfinite Mie expansion")
    scale = max(abs(qext), qsca, np.finfo(float).tiny)
    if max(sum(abs(qext_terms[-3:])), sum(qsca_terms[-3:])) > 1e-10 * scale:
        raise ArithmeticError("Mie multipole tail has not converged")
    if qext < qsca - 1e-11 * scale:
        raise ArithmeticError("passive Mie reference violates power balance")
    scattering, extinction = qsca * area, qext * area
    if not all(math.isfinite(v) and v >= sys.float_info.min for v in (scattering, extinction)):
        raise ArithmeticError("Mie cross sections are outside the representable numerical domain")
    # Keep floating-point roundoff visible; do not force absorption to zero.
    return SphereCrossSections(x, n_stop, scattering, extinction,
                               (qext - qsca) * area, qsca, qext)
