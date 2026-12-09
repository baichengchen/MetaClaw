"""DOF census of NGSolve spaces on a metaclaw-fem-mesh/1 mesh (no Dirichlet).

Oracle-only (NGSolve 6.2.2608 interpreter, ``python -I``). Reports ndof of
HCurl orders 0..5, HCurl type1 orders 1..5 and H1 orders 1..6.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

_SPEC = importlib.util.spec_from_file_location(
    'metaclaw_fem_oracle_common', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'common.py'))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)


def main(argv=None):
    threads = common.pre_parse_threads(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mesh', required=True, help='input metaclaw-fem-mesh/1 NPZ')
    parser.add_argument('--out', required=True, help='output JSON')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    started = common.utc_now()
    ng = common.import_ngsolve(threads)
    record = common.base_record('ngs_census.py', ng, threads, started, dict(mesh=os.path.abspath(args.mesh)))
    mesh = common.ngsolve_mesh_from_npz(args.mesh)
    record['mesh'] = dict(dim=mesh.dim, vertices=mesh.nv, elements=mesh.ne, edges=mesh.nedge,
                          faces=mesh.nface)
    record['hcurl'] = {str(k): ng.HCurl(mesh, order=k).ndof for k in range(0, 6)}
    record['hcurl_type1'] = {str(k): ng.HCurl(mesh, order=k, type1=True).ndof for k in range(1, 6)}
    record['h1'] = {str(k): ng.H1(mesh, order=k).ndof for k in range(1, 7)}
    record['finished_utc'] = common.utc_now()
    common.write_json(args.out, record)


if __name__ == '__main__':
    main()
