"""Independent homogeneous-sphere series for explicit surface validation.

No surface mesh, Green quadrature, current coefficients, or solver imports are
used here. The convention is exp(+j omega t), outgoing h_n^(2), peak incident
E=exp(-jkz) xhat V/m, and H=E/eta0 yhat A/m. Passive epsilon has Im(epsilon)<=0.
The regular interior and outgoing exterior vector spherical waves are matched
analytically at the sphere. This helper performs no campaign on import.

References: NIST DLMF 10.47/10.51; Ladutenko et al., Computer Physics
Communications 214 (2017) 225-230, doi:10.1016/j.cpc.2017.01.017. The explicit
phasor conversion is checked separately against pinned miepython 3.3.0 fields.
"""

from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn, spherical_yn

C0 = 299792458.0
MU0 = 4e-7*np.pi
EPS0 = 1/(MU0*C0*C0)
ETA0 = MU0*C0


def _radial(n, z, outgoing=False):
    value = spherical_jn(n, z)
    derivative = spherical_jn(n, z, derivative=True)
    if outgoing:
        value = value-1j*spherical_yn(n, z)
        derivative = derivative-1j*spherical_yn(n, z, derivative=True)
    return value, value+z*derivative


def sphere_reference(points_m, *, radius_m=0.01, frequency_hz=2.4e9,
                     epsilon_r=2.2+0j, terms=12):
    """Total complex Cartesian E/H and cross sections for a nonmagnetic sphere.

    Explicit series order permits an independent order-convergence check. The
    interface itself and the coordinate origin are excluded from this reference
    API; use nonsingular interior/exterior probes. Only a +z/x-polarized plane
    wave and vacuum exterior are provided to keep the oracle unambiguous.
    """
    points = np.asarray(points_m, float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("reference points must be finite [P,3] coordinates")
    if not np.isfinite(radius_m) or radius_m <= 0 or not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("radius and frequency must be positive")
    eps = complex(epsilon_r)
    if not np.isfinite(eps) or eps.real <= 0 or eps.imag > 0:
        raise ValueError("reference permittivity must be passive under exp(+jwt)")
    if isinstance(terms, bool) or not isinstance(terms, (int, np.integer)) or not 2 <= terms <= 64:
        raise ValueError("explicit series order must be an integer from 2 to 64")
    radius = np.linalg.norm(points, axis=1)
    if np.any(radius == 0) or np.any(radius == radius_m):
        raise ValueError("choose probes away from the origin and material interface")
    k, index = 2*np.pi*frequency_hz/C0, np.sqrt(eps)
    x = k*radius_m
    n = np.arange(1, terms+1)
    j, dj = _radial(n, x)
    ji, dji = _radial(n, index*x)
    h, dh = _radial(n, x, True)
    # Riccati functions: psi=z*j and xi=z*h. d* already denotes their derivative.
    psi, psi_i, xi = x*j, index*x*ji, x*h
    electric_denominator = index*psi_i*dh-xi*dji
    magnetic_denominator = psi_i*dh-index*xi*dji
    a = (index*psi_i*dj-psi*dji)/electric_denominator
    b = (psi_i*dj-index*psi*dji)/magnetic_denominator
    # Tangential E of the M waves and H of the N waves determine regular waves.
    # psi*xi'-xi*psi'=-i for h^(2). This form avoids division by an interior
    # j_n zero even when the physical internal coefficient remains finite.
    c, d = -1j*index/magnetic_denominator, -1j*index/electric_denominator
    if not np.all(np.isfinite(np.array([a, b, c, d]))):
        raise ArithmeticError("sphere series coefficients are unresolved at this size/order")
    mu = points[:, 2]/radius
    sin_theta = np.sqrt(np.maximum(0., 1-mu*mu))
    phi = np.arctan2(points[:, 1], points[:, 0])
    cp, sp = np.cos(phi), np.sin(phi)
    pi = np.empty((len(points), terms))
    previous, current = np.zeros(len(points)), np.ones(len(points))
    tau = np.empty_like(pi)
    for offset, order in enumerate(n):
        pi[:, offset] = current
        tau[:, offset] = order*mu*current-(order+1)*previous
        following = ((2*order+1)*mu*current-(order+1)*previous)/order
        previous, current = current, following
    electric, magnetic = np.zeros(points.shape, complex), np.zeros(points.shape, complex)
    inside = radius < radius_m
    scale = (-1j)**n*(2*n+1)/(n*(n+1))
    for interior in (True, False):
        selected = np.flatnonzero(inside == interior)
        if not len(selected):
            continue
        medium = index if interior else 1.
        rho = k*medium*radius[selected, None]
        radial, riccati_derivative = _radial(n, rho, not interior)
        mt, mp = pi[selected]*radial, tau[selected]*radial
        nr = n*(n+1)*sin_theta[selected, None]*pi[selected]*radial/rho
        nt, np_ = tau[selected]*riccati_derivative/rho, pi[selected]*riccati_derivative/rho
        zero = np.zeros_like(mt)
        cosphi, sinphi = cp[selected, None], sp[selected, None]
        mo = np.stack((zero, cosphi*mt, -sinphi*mp), axis=-1)
        ne = np.stack((cosphi*nr, cosphi*nt, -sinphi*np_), axis=-1)
        me = np.stack((zero, -sinphi*mt, -cosphi*mp), axis=-1)
        no = np.stack((sinphi*nr, sinphi*nt, cosphi*np_), axis=-1)
        if interior:
            e_sph = np.sum(scale[None, :, None]*(c[None, :, None]*mo+1j*d[None, :, None]*ne), axis=1)
            h_sph = medium*np.sum(scale[None, :, None]*(-d[None, :, None]*me+1j*c[None, :, None]*no), axis=1)/ETA0
        else:
            e_sph = np.sum(scale[None, :, None]*(-b[None, :, None]*mo-1j*a[None, :, None]*ne), axis=1)
            h_sph = np.sum(scale[None, :, None]*(a[None, :, None]*me-1j*b[None, :, None]*no), axis=1)/ETA0
        er = points[selected]/radius[selected, None]
        et = np.column_stack((mu[selected]*cp[selected], mu[selected]*sp[selected], -sin_theta[selected]))
        ep = np.column_stack((-sp[selected], cp[selected], np.zeros(len(selected))))
        electric[selected] = e_sph[:, :1]*er+e_sph[:, 1:2]*et+e_sph[:, 2:]*ep
        magnetic[selected] = h_sph[:, :1]*er+h_sph[:, 1:2]*et+h_sph[:, 2:]*ep
        if not interior:
            incident = np.exp(-1j*k*points[selected, 2])
            electric[selected, 0] += incident
            magnetic[selected, 1] += incident/ETA0
    csca = float(2*np.pi/k**2*np.sum((2*n+1)*(abs(a)**2+abs(b)**2)))
    cext = float(2*np.pi/k**2*np.sum((2*n+1)*np.real(a+b)))
    if not np.all(np.isfinite(electric)) or not np.all(np.isfinite(magnetic)):
        raise ArithmeticError("sphere field series is unresolved at these probes/order")
    return {"E_total_v_per_m": electric, "H_total_a_per_m": magnetic,
            "interior_mask": inside, "scattering_cross_section_m2": csca,
            "extinction_cross_section_m2": cext, "absorption_cross_section_m2": cext-csca,
            "absorption_power_w": (cext-csca)/(2*ETA0), "series_terms": terms,
            "phasor_convention": "exp(+jwt)", "outgoing_radial_function": "h_n^(2)",
            "incident_electric_amplitude_v_per_m": 1.0}
