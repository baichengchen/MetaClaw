"""Offline independent W03 quadrature and straight-cylinder kernel references.

The production tensor-Gauss assembler is compared with adaptive integration.
The circumference oracle integrates its static logarithmic singularity through
the complete elliptic integral, then adds a smooth dynamic remainder. It never
replaces a zero source distance with an epsilon. A model discrepancy is reported
separately from numerical integration error; this is not a full cylinder solve.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ellipkm1

from metaclaw_core import yaml_io
from .wire import EPSILON_0, MU_0, FREQUENCY_HZ, RADIUS_M, _pair_integrals, build_wire_mesh


@lru_cache(maxsize=8)
def _angular_rule(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x+1)*np.pi/4, w*np.pi/4


def circumference_green(separation_m, radius_m, wave_number, *, angular_order=64):
    """Uniform source/observer circumference average for a straight cylinder.

    Rotational symmetry reduces the two angular integrals to one. The static
    average is K(4a²/(d²+4a²))/(2π² sqrt(d²+4a²)); ellipkm1 evaluates the
    complementary parameter stably near the logarithmic axial coincidence.
    """
    d, a, k = float(separation_m), float(radius_m), float(wave_number)
    if not np.isfinite([d, a, k]).all() or a <= 0 or k < 0:
        raise ValueError('finite separation, positive radius and nonnegative wave number required')
    denominator = d*d+4*a*a
    static = ellipkm1(d*d/denominator)/(2*np.pi**2*np.sqrt(denominator))
    if k == 0:
        return complex(static)
    theta, weights = _angular_rule(angular_order)
    distance = np.sqrt(d*d+4*a*a*np.sin(theta)**2)
    # Angular Gauss points exclude the endpoint. The analytic remainder limit
    # is -j*k, so no singular regularization is introduced.
    remainder = np.full(distance.shape, -1j*k, dtype=complex)
    np.divide(np.expm1(-1j*k*distance), distance, out=remainder, where=distance > 0)
    return complex(static+np.dot(weights, remainder)/(2*np.pi**2))


def straight_pair_reference(length_m, offset_m, *, radius_m=RADIUS_M,
                            frequency_hz=FREQUENCY_HZ, kernel='reduced',
                            rtol=1e-10, angular_order=64):
    """Two equal parallel axial panels with independent polynomial convolution.

    Panels are [0,L] and [offset,offset+L]. For each axial difference, integrate
    the product of the two linear local hats exactly before adaptive integration
    over that difference. This differs from the production tensor rule.
    """
    length, offset = float(length_m), float(offset_m)
    if length <= 0 or not np.isfinite([length, offset, radius_m, frequency_hz]).all():
        raise ValueError('invalid straight-panel reference geometry')
    if radius_m <= 0 or frequency_hz <= 0 or kernel not in ('reduced', 'circumference', 'centerline'):
        raise ValueError('invalid reference radius, frequency or kernel')
    if kernel == 'centerline' and abs(offset) <= length:
        raise ValueError('centerline reference requires strictly separated panels')
    omega = 2*np.pi*frequency_hz
    k = omega*np.sqrt(MU_0*EPSILON_0)
    normalized_offset = offset/length
    lower, upper = -normalized_offset-1, -normalized_offset+1
    # Three Gauss samples integrate each polynomial overlap exactly.
    poly_x, poly_w = np.polynomial.legendre.leggauss(3)

    def integrand(delta):
        shift = delta+normalized_offset
        lo, hi = max(0., shift), min(1., shift+1)
        if hi <= lo:
            return np.zeros(5, complex)
        x = lo+(poly_x+1)*(hi-lo)/2
        y = x-shift
        moments = np.einsum('q,qa,qb->ab', poly_w*(hi-lo)/2,
                            np.column_stack((1-x, x)), np.column_stack((1-y, y)))
        axial = length*delta
        if kernel == 'circumference':
            green = circumference_green(axial, radius_m, k, angular_order=angular_order)
        else:
            distance = np.sqrt(axial*axial+(radius_m*radius_m if kernel == 'reduced' else 0.))
            green = np.exp(-1j*k*distance)/(4*np.pi*distance)
        return np.r_[hi-lo, moments.ravel()]*green

    points = sorted({p for p in (-normalized_offset, 0.) if lower < p < upper})
    integrals, estimate = quad_vec(integrand, lower, upper, points=points,
                                  epsabs=1e-10, epsrel=rtol, limit=1000)
    vector = 1j*omega*MU_0*length**2*integrals[1:].reshape(2, 2)
    charge = -1j/(omega*EPSILON_0)*integrals[0]*np.array([[1., -1.], [-1., 1.]])
    return vector, charge, float(estimate)


def reduced_pair_reference(mesh, left, right, *, rtol=1e-10):
    """Nested adaptive reference for arbitrary actual straight chord pairs."""
    a, b = mesh.nodes_m[left:left+2]
    c, d = mesh.nodes_m[right:right+2]
    omega = 2*np.pi*FREQUENCY_HZ
    k = omega*np.sqrt(MU_0*EPSILON_0)

    def outer(x):
        test = a+x*(b-a)
        def inner(y):
            displacement = test-c-y*(d-c)
            distance = np.sqrt(np.dot(displacement, displacement)+mesh.radius_m**2)
            green = np.exp(-1j*k*distance)/(4*np.pi*distance)
            return np.r_[1., np.outer([1-x, x], [1-y, y]).ravel()]*green
        return quad_vec(inner, 0., 1., epsabs=1e-9, epsrel=rtol, limit=300)[0]

    integrals, estimate = quad_vec(outer, 0., 1., epsabs=1e-9, epsrel=rtol, limit=300)
    jacobian = mesh.lengths_m[left]*mesh.lengths_m[right]
    tangent_product = np.dot(mesh.tangents[left], mesh.tangents[right])
    vector = 1j*omega*MU_0*jacobian*tangent_product*integrals[1:].reshape(2, 2)
    charge = -1j/(omega*EPSILON_0)*integrals[0]*np.array([[1., -1.], [-1., 1.]])
    return vector, charge, float(estimate)


def _relative(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def run_validation():
    # Fixed before evaluating the table: same production per-entry tolerance,
    # tighter independent-reference refinement, no cylinder-model error gate.
    policy = {'entry_relative_tolerance': 1e-6, 'entry_absolute_ohm': 1e-8,
              'reference_refinement_relative_max': 1e-8,
              'thin_radius_m': [5e-5, 2.5e-5, 1e-5, 5e-6, 1e-6],
              'thin_radius_self_discrepancy_must_decrease': True,
              'circumference_model_discrepancy_is_not_quadrature_error': True}
    started = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
    selected = []
    for q in (0., 40.):
        mesh = build_wire_mesh(q)
        for label, i, j in [('self', 20, 20), ('adjacent', 20, 21), ('near', 20, 23), ('far', 20, 80)]:
            production_v, production_c, _ = _pair_integrals(mesh, np.array([i]), np.array([j]), 256, FREQUENCY_HZ)
            ref = reduced_pair_reference(mesh, i, j, rtol=1e-11)
            coarse = reduced_pair_reference(mesh, i, j, rtol=1e-8)
            errors, checks = {}, {}
            for name, production, exact, earlier in zip(('vector', 'charge'),
                                                        (production_v[0], production_c[0]), ref[:2], coarse[:2]):
                errors[name+'_relative'] = _relative(production, exact)
                errors[name+'_reference_refinement'] = _relative(earlier, exact)
                checks[name] = bool(np.all(np.abs(production-exact) <= 1e-8+1e-6*np.abs(exact)))
                checks[name+'_reference'] = errors[name+'_reference_refinement'] <= 1e-8
            selected.append({'curvature_m_inv': q, 'class': label, 'segments': [i, j],
                             'errors': errors, 'checks': checks, 'passed': all(checks.values())})
    circumference = []
    for separation in (0., .0005, .001, .002, .004, .008, .016):
        reduced = straight_pair_reference(.0005, separation)
        oracle = straight_pair_reference(.0005, separation, kernel='circumference', rtol=1e-11, angular_order=64)
        earlier = straight_pair_reference(.0005, separation, kernel='circumference', rtol=1e-8, angular_order=32)
        row = {'panel_length_m': .0005, 'offset_m': separation,
               'vector_model_relative_difference': _relative(reduced[0], oracle[0]),
               'charge_model_relative_difference': _relative(reduced[1], oracle[1]),
               'vector_reference_refinement': _relative(earlier[0], oracle[0]),
               'charge_reference_refinement': _relative(earlier[1], oracle[1])}
        row['reference_passed'] = max(row['vector_reference_refinement'], row['charge_reference_refinement']) <= 1e-8
        if separation > .0005:
            centerline = straight_pair_reference(.0005, separation, kernel='centerline')
            row['reduced_vs_centerline_vector_relative'] = _relative(reduced[0], centerline[0])
            row['reduced_vs_centerline_charge_relative'] = _relative(reduced[1], centerline[1])
        circumference.append(row)
    thin = []
    for radius in policy['thin_radius_m']:
        reduced = straight_pair_reference(.0005, 0, radius_m=radius)
        oracle = straight_pair_reference(.0005, 0, radius_m=radius, kernel='circumference', rtol=1e-11)
        thin.append({'radius_m': radius, 'panel_length_m': .0005,
                     'vector_model_relative_difference': _relative(reduced[0], oracle[0]),
                     'charge_model_relative_difference': _relative(reduced[1], oracle[1])})
    thin_passed = all(thin[i][field] < thin[i-1][field] for i in range(1, len(thin))
                      for field in ('vector_model_relative_difference', 'charge_model_relative_difference'))
    return {'schema': 'metaclaw.flexible-wire-kernel-validation/1', 'started_at': started,
            'completed_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'kernel_id': 'reduced_radius_axial_v1', 'policy': policy,
            'selected_actual_chord_pairs': selected, 'straight_circumference_comparison': circumference,
            'thin_radius_self_comparison': thin, 'thin_radius_limit_passed': thin_passed,
            'passed': all(r['passed'] for r in selected) and all(r['reference_passed'] for r in circumference) and thin_passed,
            'scope': 'Independent integration verification and straight uniform-circumference model discrepancy; not a finite-cylinder antenna solve.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path; historical evidence is retained')
    report = run_validation()
    yaml_io.write_yaml(args.output, report)
    print(f"W03 selected pairs: {len(report['selected_actual_chord_pairs'])}; circumference cases: "
          f"{len(report['straight_circumference_comparison'])}; integration passed: {report['passed']}")
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
