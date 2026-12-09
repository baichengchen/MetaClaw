"""NGSolve timing reference: HCurl assembly and a sparse-Cholesky driven solve.

Oracle-only (NGSolve 6.2.2608 interpreter, ``python -I``). On a
metaclaw-fem-mesh/1 tet mesh with PEC on every exterior label, measures
(three repetitions, median, wall seconds):

* assembly: curl-curl and mass (eps_r = 1) BilinearForms assembled inside
  ``ngsolve.TaskManager()`` (symmetric storage, as used by the solve);
* factor + solve: the driven system K - k^2 M (``--k2``, default 1.0, below
  the first cavity eigenvalue of meter-scale cases; the gradient null space
  makes it indefinite) with right-hand side integral((1, 1, 1) . v),
  ``a.mat.Inverse(freedofs, inverse="sparsecholesky")`` and one application.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import statistics
import sys
import time

sys.dont_write_bytecode = True

_SPEC = importlib.util.spec_from_file_location(
    'metaclaw_fem_oracle_common', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'common.py'))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)


def main(argv=None):
    threads = common.pre_parse_threads(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mesh', required=True, help='input metaclaw-fem-mesh/1 NPZ (tet)')
    parser.add_argument('--order', required=True, type=int)
    parser.add_argument('--k2', type=float, default=1.0, help='k^2 of the driven system (rad^2/m^2)')
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', required=True, help='output JSON')
    args = parser.parse_args(argv)
    if args.repeat < 1 or args.order < 0:
        raise SystemExit('--repeat >= 1 and --order >= 0 required')
    started = common.utc_now()
    ng = common.import_ngsolve(threads)
    record = common.base_record('ngs_timing.py', ng, threads, started,
                                dict(mesh=os.path.abspath(args.mesh), order=args.order, k2=args.k2,
                                     repeat=args.repeat))
    data = common.read_mesh_npz(args.mesh)
    if data['kind'] != 'tet':
        raise SystemExit('ngs_timing.py needs a tet mesh')
    exterior, _ = common.boundary_roles(data)
    mesh = common.ngsolve_mesh_from_arrays(data)
    import numpy as np

    fes = ng.HCurl(mesh, order=args.order, dirichlet='|'.join(re.escape(b) for b in exterior))
    u, v = fes.TnT()
    free_dofs = fes.FreeDofs()
    free = np.asarray(list(free_dofs), dtype=bool)
    if not free.any():
        raise SystemExit('timing requires at least one free DOF')
    assembly, factor_solve, norms = [], [], []
    for _ in range(args.repeat):
        with ng.TaskManager():
            t0 = time.perf_counter()
            k = ng.BilinearForm(fes, symmetric=True)
            k += ng.curl(u) * ng.curl(v) * ng.dx
            m = ng.BilinearForm(fes, symmetric=True)
            m += u * v * ng.dx
            k.Assemble()
            m.Assemble()
            assembly.append(time.perf_counter() - t0)
            a = ng.BilinearForm(fes, symmetric=True)
            a += (ng.curl(u) * ng.curl(v) - args.k2 * u * v) * ng.dx
            a.Assemble()
            f = ng.LinearForm(fes)
            f += ng.CoefficientFunction((1.0, 1.0, 1.0)) * v * ng.dx
            f.Assemble()
            gfu = ng.GridFunction(fes)
            t1 = time.perf_counter()
            inverse = a.mat.Inverse(free_dofs, inverse='sparsecholesky')
            gfu.vec.data = inverse * f.vec
            factor_solve.append(time.perf_counter() - t1)
            r = f.vec.CreateVector()
            r.data = f.vec - a.mat * gfu.vec
            rhs_norm = np.linalg.norm(f.vec.FV().NumPy()[free])
            if rhs_norm == 0:
                raise SystemExit('driven timing load vanishes on the free DOFs')
            norms.append(float(np.linalg.norm(r.FV().NumPy()[free]) / rhs_norm))
    record.update(ndof=int(fes.ndof), free_ndof=int(free.sum()), exterior_pec_labels=exterior,
                  seconds_assembly=assembly, seconds_factor_solve=factor_solve,
                  median_seconds_assembly=statistics.median(assembly),
                  median_seconds_factor_solve=statistics.median(factor_solve),
                  relative_residuals=norms, mesh=dict(vertices=mesh.nv, elements=mesh.ne))
    record['finished_utc'] = common.utc_now()
    common.write_json(args.out, record)


if __name__ == '__main__':
    main()
