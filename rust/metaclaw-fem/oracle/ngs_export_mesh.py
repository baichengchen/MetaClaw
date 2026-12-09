"""Generate an oracle case mesh with Netgen and export it as metaclaw-fem-mesh/1.

Oracle-only (NGSolve 6.2.2608 interpreter, ``python -I``). Geometries follow
ORACLE.md: C1 unit cube; C2 1.0 x 0.6 x 0.8 m; C3 = C2 with region "diel" for
z < 0.3 and "air" above; WR90_SHORT 22.86 x 10.16 x 30 mm ("port" z = 0,
"short" z = L, "wall" elsewhere); WR90_SLAB 30 mm long with region "slab" for
10 <= z <= 18 mm ("port1" z = 0, "port2" z = L); P1 WR-90 rectangle ("wall");
P2 P1 with an interior line at x = 8 mm, regions "diel" (x < 8 mm) and "air";
P3 coax annulus r_in = 0.5 mm, r_out = 1.75 mm as two 96-gons ("inner",
"outer"), region "teflon". Interior faces/lines between regions are labelled
"interface". Coordinates are metres; ``--maxh`` is in metres.

Writes the NPZ at the first ``--out`` path. A second ``--out`` writes the JSON
record to that path. By default the record goes to standard output.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys

sys.dont_write_bytecode = True

# ``python -I`` keeps the script folder off sys.path; load common.py by file location.
_SPEC = importlib.util.spec_from_file_location(
    'metaclaw_fem_oracle_common', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'common.py'))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)

CASES = ('C1', 'C2', 'C3', 'WR90_SHORT', 'WR90_SLAB', 'P1', 'P2', 'P3')
WR90_A, WR90_B = 0.02286, 0.01016


def box_case(case):
    from netgen.occ import Box, Glue, OCCGeometry, Pnt, Z

    if case == 'C1':
        solid = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
        solid.mat('air')
        solid.faces.name = 'wall'
        return OCCGeometry(solid)
    if case == 'C2':
        solid = Box(Pnt(0, 0, 0), Pnt(1.0, 0.6, 0.8))
        solid.mat('air')
        solid.faces.name = 'wall'
        return OCCGeometry(solid)
    if case == 'C3':
        diel = Box(Pnt(0, 0, 0), Pnt(1.0, 0.6, 0.3))
        air = Box(Pnt(0, 0, 0.3), Pnt(1.0, 0.6, 0.8))
        diel.mat('diel')
        air.mat('air')
        diel.faces.name = 'wall'
        air.faces.name = 'wall'
        diel.faces.Max(Z).name = 'interface'
        air.faces.Min(Z).name = 'interface'
        return OCCGeometry(Glue([diel, air]))
    if case == 'WR90_SHORT':
        length = 0.030
        solid = Box(Pnt(0, 0, 0), Pnt(WR90_A, WR90_B, length))
        solid.mat('air')
        solid.faces.name = 'wall'
        solid.faces.Min(Z).name = 'port'
        solid.faces.Max(Z).name = 'short'
        return OCCGeometry(solid)
    if case == 'WR90_SLAB':
        z = (0.0, 0.010, 0.018, 0.030)
        parts = []
        for i, name in enumerate(('air', 'slab', 'air')):
            part = Box(Pnt(0, 0, z[i]), Pnt(WR90_A, WR90_B, z[i + 1]))
            part.mat(name)
            part.faces.name = 'wall'
            part.faces.Min(Z).name = 'port1' if i == 0 else 'interface'
            part.faces.Max(Z).name = 'port2' if i == 2 else 'interface'
            parts.append(part)
        return OCCGeometry(Glue(parts))
    raise ValueError(case)


def planar_case(case):
    from netgen.geom2d import SplineGeometry

    geo = SplineGeometry()
    if case == 'P1':
        geo.AddRectangle((0, 0), (WR90_A, WR90_B), bc='wall', leftdomain=1, rightdomain=0)
        geo.SetMaterial(1, 'air')
        return geo
    if case == 'P2':
        xs = 0.008
        p = [geo.AppendPoint(x, y) for x, y in
             ((0, 0), (xs, 0), (WR90_A, 0), (WR90_A, WR90_B), (xs, WR90_B), (0, WR90_B))]
        outer = ((0, 1, 1), (1, 2, 2), (2, 3, 2), (3, 4, 2), (4, 5, 1), (5, 0, 1))
        for i, j, dom in outer:
            geo.Append(['line', p[i], p[j]], leftdomain=dom, rightdomain=0, bc='wall')
        geo.Append(['line', p[1], p[4]], leftdomain=1, rightdomain=2, bc='interface')
        geo.SetMaterial(1, 'diel')
        geo.SetMaterial(2, 'air')
        return geo
    if case == 'P3':
        n = 96
        for radius, bc, left, right in ((0.00175, 'outer', 1, 0), (0.0005, 'inner', 0, 1)):
            pts = [geo.AppendPoint(radius * math.cos(2 * math.pi * i / n), radius * math.sin(2 * math.pi * i / n))
                   for i in range(n)]
            for i in range(n):
                geo.Append(['line', pts[i], pts[(i + 1) % n]], leftdomain=left, rightdomain=right, bc=bc)
        geo.SetMaterial(1, 'teflon')
        return geo
    raise ValueError(case)


def main(argv=None):
    threads = common.pre_parse_threads(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--case', required=True, choices=CASES)
    parser.add_argument('--maxh', required=True, type=float, help='maximum element size in metres')
    parser.add_argument('--out', required=True, action='append',
                        help='output NPZ path, then optionally repeat --out for the JSON record')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    if not (args.maxh > 0 and math.isfinite(args.maxh)):
        raise SystemExit('--maxh must be positive and finite')
    if len(args.out) > 2:
        parser.error('--out accepts one mesh path and one optional JSON path')
    mesh_path = args.out[0]
    json_path = args.out[1] if len(args.out) == 2 else None
    if json_path is not None:
        same_path = os.path.normcase(os.path.realpath(mesh_path)) == os.path.normcase(os.path.realpath(json_path))
        if same_path or (os.path.exists(mesh_path) and os.path.exists(json_path)
                         and os.path.samefile(mesh_path, json_path)):
            parser.error('mesh and JSON output paths must be distinct')
    started = common.utc_now()
    ng = common.import_ngsolve(threads)
    record = common.base_record('ngs_export_mesh.py', ng, threads, started, dict(case=args.case, maxh=args.maxh))
    if args.case.startswith('P'):
        ngmesh = planar_case(args.case).GenerateMesh(maxh=args.maxh)
    else:
        ngmesh = box_case(args.case).GenerateMesh(maxh=args.maxh)
    summary = common.npz_from_ngsolve_mesh(ngmesh, mesh_path)
    # Round trip through the importer to prove the export is readable as written.
    back = common.ngsolve_mesh_from_npz(mesh_path)
    record.update(out=os.path.abspath(mesh_path), mesh=summary,
                  roundtrip=dict(vertices=back.nv, elements=back.ne,
                                 materials=list(back.GetMaterials()),
                                 boundaries=sorted(set(back.GetBoundaries()) - {''})))
    record['finished_utc'] = common.utc_now()
    if json_path is None:
        print(json.dumps(record, indent=2))
    else:
        common.write_json(json_path, record)


if __name__ == '__main__':
    main()
