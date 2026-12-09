"""Triangle radiation integrals with exact static singularity extraction.

The scalar single layer, its first source moment and observation gradient are
integrated together.  The 1/R part uses boundary primitives, including its solid
angle. Well-separated pairs use direct Gaussian integration to avoid loss of
significance in the static boundary primitives. Near pairs integrate only the
bounded Helmholtz remainder with Gaussian quadrature. No
distance softening or diagonal kernel replacement is used.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

QUADRATURE_KERNEL_REVISION = "static_extraction_direct_far_64diam_v2"


@lru_cache(maxsize=32)
def triangle_rule(order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Positive tensor-Duffy rule on the reference triangle; weights sum to 1/2."""
    if isinstance(order, bool) or not 2 <= int(order) <= 32:
        raise ValueError("triangle quadrature order must be an integer from 2 to 32")
    if int(order) != order:
        raise ValueError("triangle quadrature order must be integral")
    x, w = leggauss(int(order))
    x, w = (x + 1.0) / 2.0, w / 2.0
    u, v = np.meshgrid(x, x, indexing="ij")
    weights = (w[:, None] * w[None, :] * (1.0 - u)).ravel()
    barycentric = np.stack((1.0 - u - (1.0-u)*v, u, (1.0-u)*v), axis=-1).reshape(-1, 3)
    barycentric.setflags(write=False)
    weights.setflags(write=False)
    return barycentric, weights


def triangle_geometry(triangles_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = np.asarray(triangles_m, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.all(np.isfinite(triangles)):
        raise ValueError("triangles must have finite [T,3,3] physical coordinates")
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(twice_area <= 0):
        raise ValueError("zero-area source triangle")
    return twice_area / 2.0, cross / twice_area[:, None]


def triangle_samples(triangles_m: np.ndarray, order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    barycentric, weights = triangle_rule(order)
    areas, _ = triangle_geometry(triangles_m)
    return np.einsum("qa,tac->tqc", barycentric, triangles_m), 2.0*areas[:, None]*weights


def static_triangle_integrals(points_m: np.ndarray, triangles_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return integrals of 1/R, r'/R and grad_r(1/R), without 1/(4*pi).

    Shapes are [P,T], [P,T,3], [P,T,3]. On-panel gradients are principal values.
    Points exactly on a panel edge are rejected: their tangential gradient can
    diverge and must not be converted into a fabricated finite field.
    """
    points = np.asarray(points_m, dtype=np.float64)
    triangles = np.asarray(triangles_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("observations must be finite [P,3] coordinates")
    areas, normals = triangle_geometry(triangles)
    displacement = points[:, None, :] - triangles[None, :, 0, :]
    d = np.einsum("ptc,tc->pt", displacement, normals)
    scale = np.sqrt(2.0*areas)
    # This is a geometric coplanarity predicate for the PV, not a softened R.
    d = np.where(np.abs(d) <= 2e-12*scale[None, :], 0.0, d)
    projection = points[:, None, :] - d[..., None]*normals[None, :, :]
    vectors = triangles[None, :, :, :] - points[:, None, None, :]
    radius = np.linalg.norm(vectors, axis=-1)
    determinant = np.einsum("ptc,ptc->pt", vectors[:, :, 0], np.cross(vectors[:, :, 1], vectors[:, :, 2]))
    denominator = np.prod(radius, axis=-1)
    denominator += np.einsum("ptc,ptc->pt", vectors[:, :, 0], vectors[:, :, 1])*radius[:, :, 2]
    denominator += np.einsum("ptc,ptc->pt", vectors[:, :, 1], vectors[:, :, 2])*radius[:, :, 0]
    denominator += np.einsum("ptc,ptc->pt", vectors[:, :, 2], vectors[:, :, 0])*radius[:, :, 1]
    omega = np.where(d == 0.0, 0.0, -2.0*np.arctan2(determinant, denominator))
    scalar = -d*omega
    gradient = -omega[..., None]*normals[None, :, :]
    relative_moment = np.zeros_like(gradient)
    for edge in range(3):
        start = triangles[:, edge]
        stop = triangles[:, (edge+1) % 3]
        edge_vector = stop-start
        length = np.linalg.norm(edge_vector, axis=-1)
        tangent = edge_vector/length[:, None]
        outward = np.cross(tangent, normals)
        relative_start = start[None, :, :]-projection
        p = np.einsum("ptc,tc->pt", relative_start, outward)
        s0 = np.einsum("ptc,tc->pt", relative_start, tangent)
        s1 = s0+length[None, :]
        a2 = p*p+d*d
        a = np.sqrt(a2)
        if np.any((a == 0) & (s0 <= 0) & (s1 >= 0)):
            raise ValueError("observation on an ideal triangle edge requires exclusion or a limiting trace")
        # Collinear, strictly outside the segment has a regular logarithmic limit.
        regular = a > 0
        line = np.empty_like(a)
        np.divide(s1, a, out=line, where=regular)
        second = np.zeros_like(a)
        np.divide(s0, a, out=second, where=regular)
        line[regular] = np.arcsinh(line[regular])-np.arcsinh(second[regular])
        line[~regular] = np.abs(np.log(np.abs(s1[~regular]/s0[~regular])))
        r0, r1 = np.sqrt(s0*s0+a2), np.sqrt(s1*s1+a2)
        line_radius = 0.5*(s1*r1-s0*r0+a2*line)
        scalar += p*line
        gradient -= line[..., None]*outward[None, :, :]
        relative_moment += line_radius[..., None]*outward[None, :, :]
    moment = projection*scalar[..., None]+relative_moment
    return scalar, moment, gradient


def radiation_integrals(points_m: np.ndarray, triangles_m: np.ndarray, k: complex, *, order: int = 4, use_native: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate exp(-j*k*R)/(4*pi*R) and its first moment/gradient.

    Temporary memory is O(P*T*order**2); callers must bound both point and
    source blocks. k uses the passive exp(+j*omega*t) outgoing convention.
    """
    if not np.isfinite(k) or np.real(k) < 0 or np.imag(k) > 0:
        raise ValueError("wavenumber must use the passive outgoing branch")
    points_m = np.asarray(points_m, dtype=float)
    if points_m.ndim != 2 or points_m.shape[1] != 3 or not np.all(np.isfinite(points_m)):
        raise ValueError("observations must be finite [P,3] coordinates")
    if use_native:
        from .surface_native import integrate_native
        areas, normals = triangle_geometry(triangles_m)
        source, weights = triangle_samples(triangles_m, order)
        native = integrate_native(points_m, triangles_m, areas, normals, source, weights, k)
        if native is not None:
            return native
    scalar, moment, gradient = static_triangle_integrals(points_m, triangles_m)
    scalar, moment, gradient = scalar.astype(complex), moment.astype(complex), gradient.astype(complex)
    triangles = np.asarray(triangles_m, float)
    diameter = np.max(np.linalg.norm(triangles[:, :, None]-triangles[:, None, :], axis=-1), axis=(1, 2))
    far = np.linalg.norm(points_m[:, None]-triangles[None, :, 0], axis=-1) > 64*diameter
    scalar[far], moment[far], gradient[far] = 0, 0, 0
    source, weights = triangle_samples(triangles_m, order)
    points = np.asarray(points_m, dtype=np.float64)
    # Loop over Gaussian source nodes instead of allocating P*T*Q*3 arrays.
    for node in range(source.shape[1]):
        delta = points[:, None, :]-source[None, :, node, :]
        radius = np.linalg.norm(delta, axis=-1)
        z = -1j*k*radius
        remainder = np.empty_like(radius, dtype=complex)
        nonzero = radius > 0
        np.divide(np.expm1(z), radius, out=remainder, where=nonzero)
        remainder[~nonzero] = -1j*k
        remainder[far] = np.exp(z[far])/radius[far]
        weighted = remainder*weights[None, :, node]
        scalar += weighted
        moment += weighted[..., None]*source[None, :, node, :]
        # exp(z)*(1-z)-1 = -z**2/2 - z**3/3 - z**4/8 - ...
        numerator = np.expm1(z)-z*np.exp(z)
        small = np.abs(z) < 1e-3
        zs = z[small]
        numerator[small] = -zs*zs*(0.5+zs*(1/3+zs*(1/8+zs*(1/30+zs/144))))
        radial = np.zeros_like(numerator)
        np.divide(-numerator, radius**3, out=radial, where=nonzero)
        radial[far] = -np.exp(z[far])*(1-z[far])/radius[far]**3
        gradient += (radial*weights[None, :, node])[..., None]*delta
    factor = 1.0/(4.0*np.pi)
    return scalar*factor, moment*factor, gradient*factor


def subdivide_triangle(triangle_m: np.ndarray) -> np.ndarray:
    a, b, c = np.asarray(triangle_m, dtype=np.float64)
    ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
    return np.asarray(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))


def adaptive_scalar_pair(test_triangle_m: np.ndarray, source_triangle_m: np.ndarray, k: complex = 0.0, *, order: int = 6, relative_tolerance: float = 1e-8, absolute_tolerance: float = 1e-18, max_depth: int = 8) -> tuple[complex, float]:
    """Independent, slow weak-singularity pair reference with a work limit.

    The source's static integral is exact; only the outer triangle is adaptively
    subdivided. Failure to achieve the declared estimate raises explicitly.
    """
    source = np.asarray(source_triangle_m)[None]

    def integrate(triangle: np.ndarray) -> complex:
        points, weights = triangle_samples(triangle[None], order)
        values = radiation_integrals(points[0], source, k, order=order)[0][:, 0]
        return complex(np.dot(weights[0], values))

    def recurse(triangle: np.ndarray, parent: complex, floor: float, depth: int) -> tuple[complex, float]:
        children = subdivide_triangle(triangle)
        child_values = [integrate(child) for child in children]
        total = sum(child_values)
        error = abs(total-parent)
        if error <= floor+relative_tolerance*abs(total):
            return total, error
        if depth >= max_depth:
            raise ArithmeticError("triangle-pair quadrature reached its subdivision limit before convergence")
        results = [recurse(child, value, floor/4, depth+1) for child, value in zip(children, child_values)]
        return sum(value for value, _ in results), sum(error for _, error in results)

    triangle = np.asarray(test_triangle_m, dtype=float)
    return recurse(triangle, integrate(triangle), absolute_tolerance, 0)
