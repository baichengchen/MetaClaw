"""PEC cavity eigenvalues (k^2) with NGSolve HCurl on a metaclaw-fem-mesh/1 mesh.

Oracle-only (NGSolve 6.2.2608 interpreter, ``python -I``). PEC on every
exterior boundary label (interior labels such as material interfaces stay
free); curl-curl stiffness (mu_r = 1) and eps-weighted mass, free DOFs only.
Dense ``scipy.linalg.eigh(A, M)`` when free DOFs <= 4000, reporting the count
of eigenvalues below 1e-8 x the first eigenvalue above 1e-6 as the null count;
otherwise ``scipy.sparse.linalg.eigsh`` shift-invert around ``--sigma``
(required then; the null count is not available). Reports the lowest ``nev``
eigenvalues above the null space, their relative residuals
||A x - l M x|| / (|l| ||M x||), ndof, free ndof and timings.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import time

sys.dont_write_bytecode = True

_SPEC = importlib.util.spec_from_file_location(
    'metaclaw_fem_oracle_common', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'common.py'))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)

DENSE_LIMIT = 4000


def free_matrix(form, free, n):
    import numpy as np
    from scipy import sparse
    rows, cols, vals = form.mat.COO()
    full = sparse.coo_matrix((np.asarray(vals, dtype=float), (np.asarray(rows), np.asarray(cols))), shape=(n, n)).tocsr()
    return full[free][:, free].tocsr()


def main(argv=None):
    threads = common.pre_parse_threads(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mesh', required=True, help='input metaclaw-fem-mesh/1 NPZ (tet)')
    parser.add_argument('--order', required=True, type=int, help='NGSolve HCurl order (0 = Whitney)')
    parser.add_argument('--nev', type=int, default=12)
    parser.add_argument('--eps', action='append', default=[], metavar='REGION=VALUE',
                        help='relative permittivity of a region (default 1)')
    parser.add_argument('--sigma', type=float, default=None, help='shift for the sparse path (k^2 units)')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', required=True, help='output JSON')
    args = parser.parse_args(argv)
    if args.order < 0 or args.nev < 1:
        raise SystemExit('--order >= 0 and --nev >= 1 required')
    eps = common.parse_assignments(args.eps, '--eps')
    started = common.utc_now()
    ng = common.import_ngsolve(threads)
    record = common.base_record('ngs_cavity.py', ng, threads, started,
                                dict(mesh=os.path.abspath(args.mesh), order=args.order, nev=args.nev,
                                     eps=eps, sigma=args.sigma))
    data = common.read_mesh_npz(args.mesh)
    if data['kind'] != 'tet':
        raise SystemExit('ngs_cavity.py needs a tet mesh')
    unknown = set(eps) - set(data['region_names'])
    if unknown:
        raise SystemExit('unknown regions in --eps: ' + repr(sorted(unknown)))
    exterior, interior = common.boundary_roles(data)
    mesh = common.ngsolve_mesh_from_arrays(data)

    import numpy as np
    from scipy import linalg
    from scipy.sparse.linalg import eigsh

    t0 = time.perf_counter()
    fes = ng.HCurl(mesh, order=args.order, dirichlet='|'.join(re.escape(b) for b in exterior))
    u, v = fes.TnT()
    eps_cf = ng.CoefficientFunction([eps.get(name, 1.0) for name in mesh.GetMaterials()])
    a = ng.BilinearForm(fes, symmetric=False)
    a += ng.curl(u) * ng.curl(v) * ng.dx
    m = ng.BilinearForm(fes, symmetric=False)
    m += eps_cf * u * v * ng.dx
    a.Assemble()
    m.Assemble()
    free = np.flatnonzero(np.asarray(list(fes.FreeDofs()), dtype=bool))
    A = free_matrix(a, free, fes.ndof)
    M = free_matrix(m, free, fes.ndof)
    t_assembly = time.perf_counter() - t0

    t1 = time.perf_counter()
    null_count = None
    if len(free) <= DENSE_LIMIT:
        method = 'dense scipy.linalg.eigh'
        values, vectors = linalg.eigh(A.toarray(), M.toarray())
        above = np.flatnonzero(values > 1e-6)
        if not len(above):
            raise SystemExit('no eigenvalue above 1e-6')
        first = values[above[0]]
        null_count = int(np.count_nonzero(values < 1e-8 * first))
        keep = np.flatnonzero(values >= 1e-8 * first)[:args.nev]
    else:
        if args.sigma is None:
            raise SystemExit(f'{len(free)} free DOFs > {DENSE_LIMIT}: --sigma is required for the sparse path')
        method = 'scipy.sparse.linalg.eigsh shift-invert'
        values, vectors = eigsh(A.tocsc(), k=args.nev, M=M.tocsc(), sigma=args.sigma, which='LM', tol=1e-12)
        order = np.argsort(values)
        values, vectors = values[order], vectors[:, order]
        keep = np.flatnonzero(values > 1e-6)[:args.nev]
    t_eigen = time.perf_counter() - t1

    residuals = []
    for j in keep:
        x = vectors[:, j]
        mx = M @ x
        residuals.append(float(np.linalg.norm(A @ x - values[j] * mx) / (abs(values[j]) * np.linalg.norm(mx))))
    record.update(method=method, exterior_pec_labels=exterior, interior_labels=interior,
                  ndof=int(fes.ndof), free_ndof=int(len(free)), null_count=null_count,
                  eigenvalues=[float(values[j]) for j in keep], relative_residuals=residuals,
                  seconds_assembly=t_assembly, seconds_eigen=t_eigen,
                  mesh=dict(vertices=mesh.nv, elements=mesh.ne))
    record['finished_utc'] = common.utc_now()
    common.write_json(args.out, record)


if __name__ == '__main__':
    main()
