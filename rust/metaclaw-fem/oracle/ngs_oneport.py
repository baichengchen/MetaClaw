"""One-port reflection with the archived Python FEM chain on a metaclaw-fem-mesh/1 mesh.

Oracle-only (NGSolve 6.2.2608 interpreter, ``python -I``). Follows
``python/metaclaw_solvers/harp/tests/test_fem_modal_integration.py`` with a
direct sparse solve in place of FGMRES:

1. The 2D port mesh is the "port" face of the 3D mesh: its triangles mapped
   into the port frame (origin at the face's lower (u, v) corner, inward
   normal n, right-handed (u, v, n) with u the global axis most
   perpendicular to n). Rim edges carry the label of the adjacent 3D
   boundary face; 2D regions carry the adjacent tet's region name.
2. Port mode: ``waveguide_modes.solve_waveguide_modes`` (order 1..3, the 3D
   order capped at 3), fundamental mode (shift 1.001 k0^2 max(eps_r)), 1 W.
3. Transfer: ``port_mode_transfer.project_mode_to_port`` into the exact HCurl
   space of the assembly.
4. ``fem_maxwell.assemble`` (exterior labels other than the port and the
   ``--outlet`` labels are PEC, or Leontovich walls with ``--wall-sigma``;
   interior labels are internal interfaces; an ``--outlet`` label gets the
   matched admittance beta / (omega mu0) of the computed port mode),
   ``modal_lift``, ``terminate_single_mode``, ``scipy.sparse.linalg.spsolve``.
5. Reflection = last reduced unknown - 1 (the test's definition).

Optionally samples E and H = curl E / (-j omega mu0) at ``--points`` (an
(n, 3) float64 .npy in metres).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time

sys.dont_write_bytecode = True

_SPEC = importlib.util.spec_from_file_location(
    'metaclaw_fem_oracle_common', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'common.py'))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)

REPO_PYTHON = r'D:\GitHub\MetaClaw\python'


def port_mesh(data, port_label):
    """2D port mesh dict (kind 'tri') and the PortFrame tuple for the named exterior face."""
    import numpy as np

    names = data['boundary_names']
    if port_label not in names:
        raise SystemExit(f'boundary {port_label!r} not in mesh')
    port_index = names.index(port_label)
    points = data['points']
    tris = [[int(v) for v in t] for t, l in zip(data['boundary'], data['boundary_label']) if int(l) == port_index]
    if not tris:
        raise SystemExit('empty port face')
    # Adjacent tet region per port triangle and its centroid (for the inward normal).
    face_tet = {}
    for t, tet in enumerate(data['elements']):
        tet = [int(v) for v in tet]
        for face in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
            face_tet.setdefault(tuple(sorted(tet[i] for i in face)), []).append(t)
    first = tris[0]
    p = points[first]
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    normal /= np.linalg.norm(normal)
    owner = face_tet[tuple(sorted(first))]
    if len(owner) != 1:
        raise SystemExit('the port face must be exterior')
    centroid = points[data['elements'][owner[0]]].mean(axis=0)
    if np.dot(normal, centroid - p.mean(axis=0)) < 0:
        normal = -normal  # inward
    axis = int(np.argmin(np.abs(normal)))
    u = np.zeros(3)
    u[axis] = 1.0
    u -= np.dot(u, normal) * normal
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    used = sorted({i for t in tris for i in t})
    local = {g: i for i, g in enumerate(used)}
    coords = points[used]
    plane = np.abs((coords - coords[0]) @ normal).max()
    if plane > 1e-12 * max(1.0, np.abs(coords).max()):
        raise SystemExit(f'port face is not planar (deviation {plane})')
    uu = (coords - coords[0]) @ u
    vv = (coords - coords[0]) @ v
    origin = coords[0] + uu.min() * u + vv.min() * v
    xy = np.column_stack(((coords - origin) @ u, (coords - origin) @ v))
    region_names = []
    tri_region, tri_local = [], []
    for t in tris:
        tet = face_tet[tuple(sorted(t))]
        name = data['region_names'][int(data['element_region'][tet[0]])]
        if name not in region_names:
            region_names.append(name)
        tri_region.append(region_names.index(name))
        tri_local.append([local[i] for i in t])
    # Rim edges (used once on the port face) take the label of the other boundary face on that edge.
    edge_count = {}
    for t in tri_local:
        for i in range(3):
            key = tuple(sorted((t[i], t[(i + 1) % 3])))
            edge_count[key] = edge_count.get(key, 0) + 1
    rim = {e for e, c in edge_count.items() if c == 1}
    edge_label = {}
    for t, l in zip(data['boundary'], data['boundary_label']):
        if int(l) == port_index:
            continue
        t = [int(x) for x in t]
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            if a in local and b in local:
                key = tuple(sorted((local[a], local[b])))
                if key in rim:
                    edge_label.setdefault(key, set()).add(names[int(l)])
    if set(edge_label) != rim or any(len(s) != 1 for s in edge_label.values()):
        raise SystemExit('every port rim edge needs exactly one adjacent boundary label')
    rim_names = sorted({next(iter(s)) for s in edge_label.values()})
    edges = sorted(rim)
    mesh2d = dict(kind='tri', points=xy, elements=np.array(tri_local), element_region=np.array(tri_region),
                  boundary=np.array(edges).reshape(-1, 2),
                  boundary_label=np.array([rim_names.index(next(iter(edge_label[e]))) for e in edges]),
                  region_names=region_names, boundary_names=rim_names)
    frame = (tuple(origin), tuple(u), tuple(v), tuple(normal))
    return mesh2d, frame, rim_names


def main(argv=None):
    threads = common.pre_parse_threads(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mesh', required=True, help='input metaclaw-fem-mesh/1 NPZ (tet)')
    parser.add_argument('--order', required=True, type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument('--freq', required=True, type=float, help='frequency in Hz')
    parser.add_argument('--eps', action='append', default=[], metavar='REGION=VALUE')
    parser.add_argument('--port', default='port', help='port boundary label')
    parser.add_argument('--outlet', action='append', default=[], help='matched-admittance boundary label')
    parser.add_argument('--wall-sigma', type=float, default=None,
                        help='conductivity (S/m): Leontovich walls instead of PEC on non-port exterior labels')
    parser.add_argument('--wall-mu-r', type=float, default=1.0)
    parser.add_argument('--points', default=None, help='optional (n, 3) float64 .npy of sample points in metres')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', required=True, help='output JSON')
    args = parser.parse_args(argv)
    eps = common.parse_assignments(args.eps, '--eps')
    started = common.utc_now()
    ng = common.import_ngsolve(threads)
    record = common.base_record('ngs_oneport.py', ng, threads, started,
                                dict(mesh=os.path.abspath(args.mesh), order=args.order, freq=args.freq, eps=eps,
                                     port=args.port, outlet=args.outlet, wall_sigma=args.wall_sigma,
                                     wall_mu_r=args.wall_mu_r,
                                     points=None if args.points is None else os.path.abspath(args.points)))
    if REPO_PYTHON not in sys.path:
        sys.path.append(REPO_PYTHON)
    import numpy as np
    from scipy.sparse.linalg import spsolve
    from metaclaw_solvers.harp.fem_maxwell import (EPS0, MU0, FEMMaterial, assemble, conductor_surface_impedance,
                                                   modal_lift, terminate_single_mode)
    from metaclaw_solvers.harp.port_mode_transfer import PortFrame, TransferLimits, project_mode_to_port
    from metaclaw_solvers.harp.waveguide_modes import ModeLimits, ModeMaterial, solve_waveguide_modes

    data = common.read_mesh_npz(args.mesh)
    if data['kind'] != 'tet':
        raise SystemExit('ngs_oneport.py needs a tet mesh')
    unknown = set(eps) - set(data['region_names'])
    if unknown:
        raise SystemExit('unknown regions in --eps: ' + repr(sorted(unknown)))
    exterior, interior = common.boundary_roles(data)
    if args.port not in exterior or any(o not in exterior for o in args.outlet):
        raise SystemExit('port and outlet labels must be exterior boundary labels')
    walls = [b for b in exterior if b != args.port and b not in args.outlet]
    zs = None
    if args.wall_sigma is not None:
        zs = conductor_surface_impedance(args.freq, conductivity_s_m=args.wall_sigma, mu_r=args.wall_mu_r)
    mesh3d = common.ngsolve_mesh_from_arrays(data)
    t0 = time.perf_counter()

    data2d, frame_tuple, rim_names = port_mesh(data, args.port)
    mesh2d = common.ngsolve_mesh_from_arrays(data2d)
    k02 = (2 * math.pi * args.freq) ** 2 * EPS0 * MU0
    port_eps = {name: eps.get(name, 1.0) for name in data2d['region_names']}
    mode_kwargs = dict(coordinate_unit='m', frequency_hz=float(args.freq),
                       materials={name: ModeMaterial(float(e)) for name, e in port_eps.items()},
                       order=min(args.order, 3), target_beta_squared=1.001 * k02 * max(port_eps.values()),
                       candidates=4, modes=1,
                       limits=ModeLimits(2_000_000, 2_000_000, 200_000_000, 512 * 1024 ** 3, 2000, 100_000, 36_000.0))
    rim_walls = [b for b in rim_names if b in walls]
    rim_other = [b for b in rim_names if b not in walls]
    if rim_other:
        raise SystemExit('port rim touches non-wall labels: ' + repr(rim_other))
    if zs is None:
        mode_kwargs['pec_boundaries'] = tuple(rim_walls)
    else:
        mode_kwargs['pec_boundaries'] = ()
        mode_kwargs['surface_impedances'] = {b: zs for b in rim_walls}
    modes, mode_report = solve_waveguide_modes(mesh2d, **mode_kwargs)
    mode = modes[0]
    t_mode = time.perf_counter() - t0

    frame = PortFrame(*frame_tuple)
    transfer_limits = TransferLimits(2_000_000, 200_000, 20_000_000, 5_000_000, 500_000, 400,
                                     64 * 1024 ** 3, 36_000.0, 10, .025, .01)

    def factory(space):
        return project_mode_to_port(space, mesh2d, mode.electric, mode.magnetic, frame=frame, boundary=args.port,
                                    material_map={name: name for name in data2d['region_names']},
                                    expected_power_w=1.0, limits=transfer_limits)

    omega = 2 * math.pi * args.freq
    beta = complex(mode.beta_per_m)
    admittance = beta.real / (omega * MU0)
    t1 = time.perf_counter()
    assembled = assemble(mesh3d, frequency_hz=float(args.freq),
                         materials={name: FEMMaterial(float(eps.get(name, 1.0))) for name in data['region_names']},
                         pec_boundaries=tuple(walls) if zs is None else (),
                         surface_impedances={} if zs is None else {b: zs for b in walls},
                         radiation_admittances={o: admittance for o in args.outlet},
                         port_boundary=args.port, internal_interfaces=tuple(interior),
                         port_transfer_factory=factory, order=args.order, max_dofs=20_000_000,
                         max_nnz=2_000_000_000, max_bytes=512 * 1024 ** 3, max_trace_projection_error=.025)
    lift = modal_lift(assembled['free_dofs'], assembled['port_dofs'], assembled['incident_trace'],
                      max_bytes=64 * 1024 ** 3)
    matrix, rhs = terminate_single_mode(assembled['matrix'], assembled['rhs'], lift,
                                        assembled['modal_boundary_coefficient'], max_bytes=512 * 1024 ** 3)
    t_assembly = time.perf_counter() - t1
    t2 = time.perf_counter()
    solution = spsolve(matrix.tocsc(), rhs)
    t_solve = time.perf_counter() - t2
    residual = float(np.linalg.norm(matrix @ solution - rhs) / np.linalg.norm(rhs))
    reflection = complex(solution[-1] - 1)
    record.update(exterior_labels=exterior, interior_labels=interior, wall_labels=walls,
                  wall_model='PEC' if zs is None else 'Leontovich',
                  wall_impedance_ohm=None if zs is None else common.complex_json(zs),
                  port_frame=dict(origin=list(frame_tuple[0]), u=list(frame_tuple[1]), v=list(frame_tuple[2]),
                                  inward_normal=list(frame_tuple[3])),
                  port_mesh=dict(vertices=len(data2d['points']), triangles=len(data2d['elements']),
                                 rim_labels=rim_names),
                  port_mode=dict(beta_per_m=common.complex_json(beta), order=min(args.order, 3),
                                 eigen_residual=float(mode.eigen_residual), free_dofs=mode_report['free_dofs']),
                  outlet_admittance_s=admittance if args.outlet else None,
                  reflection=common.complex_json(reflection), reflection_modulus=abs(reflection),
                  ndof=int(assembled['space'].ndof), reduced_unknowns=int(len(rhs)),
                  relative_residual=residual,
                  seconds=dict(port_mode=t_mode, assembly=t_assembly, solve=t_solve))
    if args.points is not None:
        pts = np.load(args.points, allow_pickle=False)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.dtype != np.float64:
            raise SystemExit('--points must be an (n, 3) float64 array')
        field = ng.GridFunction(assembled['space'])
        field.vec.FV().NumPy()[:] = np.asarray(lift @ solution)
        curl = ng.curl(field)
        e_out, h_out = [], []
        for x, y, z in pts:
            point = mesh3d(float(x), float(y), float(z))
            e = np.array(field(point), dtype=complex)
            h = np.array(curl(point), dtype=complex) / (-1j * omega * MU0)
            e_out.append([common.complex_json(c) for c in e])
            h_out.append([common.complex_json(c) for c in h])
        record['samples'] = dict(points=pts.tolist(), E=e_out, H=h_out,
                                 convention='peak phasor, exp(+j omega t), [re, im] per component')
    record['finished_utc'] = common.utc_now()
    common.write_json(args.out, record)


if __name__ == '__main__':
    main()
