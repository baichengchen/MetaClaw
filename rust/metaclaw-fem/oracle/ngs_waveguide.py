"""2D waveguide modes (beta^2) on a metaclaw-fem-mesh/1 tri mesh, two implementations.

Oracle-only (NGSolve 6.2.2608 interpreter, ``python -I``).

``--impl library`` calls the archived
``metaclaw_solvers.harp.waveguide_modes.solve_waveguide_modes`` (``sys.path``
is extended by ``D:\\GitHub\\MetaClaw\\python`` inside this script, the only
path manipulation of the oracle scripts). That function admits propagating,
positive-power modes only, so it may return fewer than ``--nev`` modes; the
count it admitted is reported.

``--impl direct`` writes the same mixed HCurl(order k) x H1(order k+1) pencil
A x = -beta^2 B x in NGSolve (u = beta E_t, p = -j E_z; exterior labels PEC,
or scalar Leontovich walls with ``--wall-sigma``; interior labels are material
interfaces) and solves it with scipy shift-invert ``eigs`` on (A + s B)^-1 B
exactly as ``waveguide_modes.py`` does (seeded start vector, tol 1e-10).

Both use the shift s = ``--target-beta2`` (default 1.001 k0^2 max(eps_r)) and
report beta^2 of the first ``--nev`` modes ordered by descending real part.
The pencil has a large spurious eigenvalue beta^2 = 0 (A has no p-block);
eigenvalues with |beta^2| <= 1e-9 max(k0^2 max(eps_r), |s|) are discarded and
counted. Evanescent modes (beta^2 < 0) lie beyond that cluster: reach them
with a negative ``--target-beta2`` and enough ``--candidates``.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import re
import sys
import time

sys.dont_write_bytecode = True

_SPEC = importlib.util.spec_from_file_location(
    'metaclaw_fem_oracle_common', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'common.py'))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)

REPO_PYTHON = r'D:\GitHub\MetaClaw\python'
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6


def surface_impedance(frequency_hz, sigma, mu_r):
    """Good-conductor Leontovich impedance (1 + j) sqrt(pi f mu0 mu_r / sigma), as fem_maxwell.py."""
    return (1 + 1j) * math.sqrt(math.pi * frequency_hz * MU0 * mu_r / sigma)


def solve_direct(ng, mesh, data, *, order, frequency, eps, exterior, wall_z, shift, candidates):
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import LinearOperator, eigs, splu

    pec = [] if wall_z is not None else exterior
    selector = '|'.join(re.escape(b) for b in pec)
    transverse = ng.HCurl(mesh, order=order, complex=True, dirichlet=selector)
    longitudinal = ng.H1(mesh, order=order + 1, complex=True, dirichlet=selector)
    space = transverse * longitudinal
    n = space.ndof
    (u, p), (v, q) = space.TrialFunction(), space.TestFunction()
    omega = 2 * math.pi * frequency
    k02 = omega ** 2 * EPS0 * MU0
    epsilon = ng.CoefficientFunction([complex(eps.get(name, 1.0)) for name in mesh.GetMaterials()])
    invmu = 1.0
    a = ng.BilinearForm(space, symmetric=False)
    b = ng.BilinearForm(space, symmetric=False)
    a += (invmu * ng.curl(u) * ng.curl(v) - k02 * epsilon * u * v) * ng.dx
    b += (invmu * (u + ng.grad(p)) * (v + ng.grad(q)) - k02 * epsilon * p * q) * ng.dx
    if wall_z is not None:
        coefficient = 1j * omega * MU0 / wall_z
        for label in exterior:
            boundary = mesh.Boundaries(re.escape(label))
            a += coefficient * (u.Trace() * v.Trace()) * ng.ds(definedon=boundary)
            b += coefficient * p * q * ng.ds(definedon=boundary)
    a.Assemble()
    b.Assemble()
    free = np.flatnonzero(np.asarray(list(space.FreeDofs()), dtype=bool))
    candidates = min(candidates, len(free) - 3)
    if candidates < 1:
        raise SystemExit('too few free DOFs for shift-invert eigs')

    def convert(form):
        row, col, val = form.mat.COO()
        result = sparse.coo_matrix((np.asarray(val, complex), (np.asarray(row), np.asarray(col))),
                                   shape=(n, n)).tocsr()[free][:, free]
        result.eliminate_zeros()
        return result

    A = convert(a)
    B = convert(b)
    factor = splu((A + shift * B).tocsc())
    operator = LinearOperator(A.shape, matvec=lambda x: factor.solve(B @ x), dtype=np.complex128)
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(len(free)) + 1j * rng.standard_normal(len(free))
    values, vectors = eigs(operator, k=candidates, which='LM', v0=v0, tol=1e-10, maxiter=2000)
    beta2 = shift - 1 / values
    residuals = []
    for j in range(len(values)):
        x = vectors[:, j]
        ax = A @ x
        bx = B @ x
        residuals.append(float(np.linalg.norm(ax + beta2[j] * bx)
                               / (np.linalg.norm(ax) + abs(beta2[j]) * np.linalg.norm(bx))))
    return beta2, residuals, dict(full_dofs=int(n), free_dofs=int(len(free)), candidates=candidates,
                                  nnz_a=int(A.nnz), nnz_b=int(B.nnz))


def solve_library(mesh, data, *, order, frequency, eps, exterior, interior, wall_z, shift, nev, candidates):
    if REPO_PYTHON not in sys.path:
        sys.path.append(REPO_PYTHON)
    import numpy as np
    from metaclaw_solvers.harp.waveguide_modes import ModeLimits, ModeMaterial, solve_waveguide_modes

    limits = ModeLimits(max_elements=2_000_000, max_dofs=2_000_000, max_nnz=200_000_000,
                        max_bytes=512 * 1024 ** 3, max_iterations=2000, max_matvecs=100_000,
                        seconds=36_000.0)
    materials = {name: ModeMaterial(float(eps.get(name, 1.0))) for name in data['region_names']}
    kwargs = dict(coordinate_unit='m', frequency_hz=float(frequency), materials=materials,
                  interface_boundaries=tuple(interior), order=order, target_beta_squared=shift,
                  candidates=candidates, limits=limits)
    if wall_z is None:
        kwargs['pec_boundaries'] = tuple(exterior)
    else:
        kwargs['pec_boundaries'] = ()
        kwargs['surface_impedances'] = {label: wall_z for label in exterior}
    failures = []
    for count in range(nev, 0, -1):
        try:
            modes, report = solve_waveguide_modes(mesh, modes=count, **kwargs)
        except ValueError as error:
            if 'Insufficient admitted propagating modes' not in str(error):
                raise
            failures.append(dict(requested=count, error=str(error)))
            continue
        beta2 = np.array([complex(m.beta_per_m) ** 2 for m in modes])
        residuals = [float(m.eigen_residual) for m in modes]
        report = {k: v for k, v in report.items() if isinstance(v, (int, float, str, list, bool, dict))}
        return beta2, residuals, dict(report=report, admitted=count, refused_requests=failures)
    raise SystemExit('the library admitted no propagating mode: ' + repr(failures))


def main(argv=None):
    threads = common.pre_parse_threads(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mesh', required=True, help='input metaclaw-fem-mesh/1 NPZ (tri)')
    parser.add_argument('--order', required=True, type=int, choices=(1, 2, 3))
    parser.add_argument('--freq', required=True, type=float, help='frequency in Hz')
    parser.add_argument('--eps', action='append', default=[], metavar='REGION=VALUE')
    parser.add_argument('--wall-sigma', type=float, default=None,
                        help='conductivity (S/m) of every exterior label as a Leontovich wall instead of PEC')
    parser.add_argument('--wall-mu-r', type=float, default=1.0, help='wall permeability for --wall-sigma')
    parser.add_argument('--nev', type=int, default=4)
    parser.add_argument('--candidates', type=int, default=None, help='eigenpairs computed (default nev + 4)')
    parser.add_argument('--target-beta2', type=float, default=None, help='shift s (rad^2/m^2)')
    parser.add_argument('--impl', required=True, choices=('direct', 'library'))
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', required=True, help='output JSON')
    args = parser.parse_args(argv)
    eps = common.parse_assignments(args.eps, '--eps')
    candidates = args.nev + 4 if args.candidates is None else args.candidates
    if not 1 <= args.nev <= candidates:
        parser.error('--nev and --candidates must satisfy 1 <= nev <= candidates')
    if not math.isfinite(args.freq) or args.freq <= 0:
        parser.error('--freq must be positive and finite')
    if args.wall_sigma is not None and (not math.isfinite(args.wall_sigma) or args.wall_sigma <= 0
                                        or not math.isfinite(args.wall_mu_r) or args.wall_mu_r <= 0):
        parser.error('--wall-sigma and --wall-mu-r must be positive and finite')
    started = common.utc_now()
    ng = common.import_ngsolve(threads)
    import numpy as np
    record = common.base_record('ngs_waveguide.py', ng, threads, started,
                                dict(mesh=os.path.abspath(args.mesh), order=args.order, freq=args.freq, eps=eps,
                                     wall_sigma=args.wall_sigma, wall_mu_r=args.wall_mu_r, nev=args.nev,
                                     candidates=candidates, impl=args.impl))
    data = common.read_mesh_npz(args.mesh)
    if data['kind'] != 'tri':
        raise SystemExit('ngs_waveguide.py needs a tri mesh')
    unknown = set(eps) - set(data['region_names'])
    if unknown:
        raise SystemExit('unknown regions in --eps: ' + repr(sorted(unknown)))
    exterior, interior = common.boundary_roles(data)
    mesh = common.ngsolve_mesh_from_arrays(data)
    k02 = (2 * math.pi * args.freq) ** 2 * EPS0 * MU0
    max_eps = max([eps.get(name, 1.0) for name in data['region_names']])
    shift = args.target_beta2 if args.target_beta2 is not None else 1.001 * k02 * max_eps
    wall_z = None if args.wall_sigma is None else surface_impedance(args.freq, args.wall_sigma, args.wall_mu_r)
    t0 = time.perf_counter()
    if args.impl == 'direct':
        beta2, residuals, info = solve_direct(ng, mesh, data, order=args.order, frequency=args.freq, eps=eps,
                                              exterior=exterior, wall_z=wall_z, shift=shift, candidates=candidates)
    else:
        beta2, residuals, info = solve_library(mesh, data, order=args.order, frequency=args.freq, eps=eps,
                                               exterior=exterior, interior=interior, wall_z=wall_z, shift=shift,
                                               nev=args.nev, candidates=candidates)
    seconds = time.perf_counter() - t0
    # A has no p-block, so every (0, p) vector satisfies A x = 0: beta^2 = 0 is a
    # large spurious eigenvalue of the pencil. Discard it explicitly and count it.
    null_tol = 1e-9 * max(k02 * max_eps, abs(shift))
    physical = np.flatnonzero(np.abs(beta2) > null_tol)
    null_discarded = int(len(beta2) - len(physical))
    order = physical[np.argsort(-np.real(beta2[physical]), kind='stable')][:args.nev]
    if len(order) < args.nev:
        record['warning'] = f'only {len(order)} of {args.nev} modes found; raise --candidates or move --target-beta2'
    record.update(exterior_labels=exterior, interior_labels=interior, k0_squared=k02, shift=shift,
                  null_tolerance=null_tol, null_modes_discarded=null_discarded,
                  wall_impedance_ohm=None if wall_z is None else common.complex_json(wall_z),
                  beta2=[common.complex_json(beta2[j]) for j in order],
                  eigen_residuals=[residuals[j] for j in order], seconds=seconds, info=info)
    record['finished_utc'] = common.utc_now()
    common.write_json(args.out, record)


if __name__ == '__main__':
    main()
