"""Write Python-reference fixtures for the Rust filter_observers port (FIL-024).

Run from the repository root with the configured CPython 3.11.7 environment:

    PYTHONPATH=python <metaclawsim>/python.exe rust/metaclaw-harp/tools/gen_filter_observers_fixtures.py

The reference is metaclaw_solvers.harp.line_reference and .modal_energy,
evaluated on small synthetic native/reference meshes and fields. Inputs that
the Rust test cannot regenerate exactly are stored; deterministic integer
patterns (``det``) are regenerated on both sides instead of stored. Floats are
written with repr() so they round-trip exactly; non-finite values are strings.
Nothing here runs a native solve.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# HARP-033: this generator reads the archived Python solver.
try:
    __import__('metaclaw_solvers.harp')
except ModuleNotFoundError as error:
    raise SystemExit(f'gen_filter_observers_fixtures.py needs the archived Python HARP solver ({error}); '
                     'restore it as described in docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md') from error
from metaclaw_solvers.harp import line_reference as lr
from metaclaw_solvers.harp import modal_energy as me
from metaclaw_solvers.harp.field_observer import control_volumes
from metaclaw_solvers.harp.mesh import EPS0, MU0, build_mesh
from metaclaw_solvers.harp.whole_device_native import native_curl

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "filter_observers"


# ----------------------------------------------------------------- encoding

def num(x):
    x = float(x)
    if math.isfinite(x):
        return x
    return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")


def nums(values):
    return [num(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def cnum(z):
    z = complex(z)
    return [num(z.real), num(z.imag)]


def cnums(values):
    return [cnum(z) for z in np.asarray(values, dtype=complex).ravel()]


def cmat(values):
    return [cnums(row) for row in np.atleast_2d(np.asarray(values, dtype=complex))]


def ints(values):
    return [int(v) for v in np.asarray(values).ravel()]


def csr(matrix):
    m = matrix.tocsr()
    return dict(rows=int(m.shape[0]), cols=int(m.shape[1]), indptr=ints(m.indptr),
                indices=ints(m.indices), data=nums(m.data))


def det(n, a, b, m):
    """Deterministic pattern regenerated bit-for-bit by the Rust test."""
    return ((np.arange(n, dtype=np.int64) * a + b) % m) / m - .5


def cdet(n, a, b, m, c, d, k):
    z = np.empty(n, dtype=complex)
    z.real = det(n, a, b, m)
    z.imag = det(n, c, d, k)
    return z


def error_text(function):
    try:
        function()
    except (ValueError, ZeroDivisionError) as error:
        return str(error)
    raise AssertionError("expected a refusal")


def write(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (OUT / name).write_text(text + "\n", encoding="utf-8", newline="\n")
    return len(text)


# ------------------------------------------------------------ native mesh

def layout_of(axes):
    """Same 31-int layout as antenna.compile_scene / grid::Layout."""
    n = [len(a) - 1 for a in axes]
    edims = [[n[a] if a == c else n[a] - 1 for a in range(3)] for c in range(3)]
    hdims = [[n[a] + 1 if a == c else n[a] for a in range(3)] for c in range(3)]
    ecounts = [math.prod(v) for v in edims]
    hcounts = [math.prod(v) for v in hdims]
    eoff = np.cumsum([0] + ecounts)[:3]
    hoff = np.cumsum([0] + hcounts)[:3]
    woff = np.cumsum([0] + n)[:3]
    layout = np.array(n + [0] + sum(edims, []) + eoff.tolist() + sum(hdims, []) + hoff.tolist() + woff.tolist(),
                      dtype=np.int32)
    return layout, sum(ecounts), sum(hcounts)


AXES = [np.array([-1.0e-3, -.62e-3, -.21e-3, .17e-3, .6e-3]),
        np.array([-2.4e-3, -1.75e-3, -1.2e-3, -.7e-3, 0., .5e-3, 1.1e-3, 1.8e-3, 2.5e-3]),
        np.array([0., .25e-3, .5e-3, .762e-3, 1.2e-3, 1.9e-3])]
FACES = dict(x_low="pec", x_high="pec", y_low="pml", y_high="pml", z_low="pec", z_high="pml")
CASE = {"scene": {"mesh": {"pml_cells": 1}, "boundary": {"type": "faces", "faces": FACES}}}
LAYERS = [[0, 0], [1, 1], [0, 1]]


def native_mesh():
    axes = [a.copy() for a in AXES]
    layout, ne, nh = layout_of(axes)
    emesh = SimpleNamespace(axes=axes, layout=layout, ne=ne, nh=nh)
    ecoord = me.native_coordinates(emesh, magnetic=False)
    from metaclaw_solvers.harp.field_observer import _decode
    ecomp, _ = _decode(layout, np.arange(ne), False)
    z_ground, z_strip = axes[2][1], axes[2][3]
    y_strip = (axes[1][3], axes[1][5])
    eps = np.where(ecoord[:, 2] < z_strip - 1e-12, 3.0, np.where(abs(ecoord[:, 2] - z_strip) <= 1e-12, 2.0, 1.0))
    eps = eps * (1 + .02 * det(ne, 37, 5, 101))
    volume_e = control_volumes(axes, layout, np.arange(ne), magnetic=False)
    mass = EPS0 * eps * volume_e
    volume_h = control_volumes(axes, layout, np.arange(nh), magnetic=True)
    mu_r = 1 + .01 * det(nh, 53, 7, 97)
    sh = np.sqrt(volume_h / (MU0 * mu_r))
    transverse = (ecomp == 0) | (ecomp == 1)
    ground = transverse & (abs(ecoord[:, 2] - z_ground) <= 1e-12)
    strip = (transverse & (abs(ecoord[:, 2] - z_strip) <= 1e-12)
             & (ecoord[:, 1] >= y_strip[0] - 1e-12) & (ecoord[:, 1] <= y_strip[1] + 1e-12))
    pec = (ground | strip).astype(np.uint8)
    widths = np.concatenate([np.diff(a) for a in axes])
    zeros = np.zeros(ne)
    return SimpleNamespace(axes=axes, layout=layout, widths=widths, sh=sh, ie=1 / np.sqrt(mass), mass=mass,
                           loss=zeros, copper_loss=zeros.copy(), dielectric_loss=zeros.copy(), pec=pec,
                           ne=ne, nh=nh, port_indices=np.zeros(0, np.int64), port_g=np.zeros(0))


def ez_index(mesh, x, y, z):
    xyz = me.native_coordinates(mesh, magnetic=False)
    from metaclaw_solvers.harp.field_observer import _decode
    comp, _ = _decode(mesh.layout, np.arange(mesh.ne), False)
    rows = np.flatnonzero((comp == 2) & np.isclose(xyz[:, 0], x, rtol=0, atol=1e-12)
                          & np.isclose(xyz[:, 1], y, rtol=0, atol=1e-12) & np.isclose(xyz[:, 2], z, rtol=0, atol=1e-12))
    assert len(rows) == 1
    return int(rows[0])


def capacitance_json(result):
    return dict(capacitance_f_per_m=num(result["capacitance_f_per_m"]),
                charge_capacitance_f_per_m=num(result["charge_capacitance_f_per_m"]),
                energy_charge_relative_difference=num(result["energy_charge_relative_difference"]),
                relative_residual=num(result["relative_residual"]), boundary=result["boundary"],
                nodes=int(result["nodes"]), free_nodes=int(result["free_nodes"]), potential=nums(result["potential"]))


def summary_json(part):
    return part.summary()


def native_fixture():
    mesh = native_mesh()
    axes = mesh.axes
    out = dict(axes=[nums(a) for a in axes], layout=ints(mesh.layout), ne=mesh.ne, nh=mesh.nh,
               ie=nums(mesh.ie), sh=nums(mesh.sh), pec=ints(np.flatnonzero(mesh.pec)), layers=LAYERS)
    egeo, hgeo = lr.native_geometry(mesh)
    stride = 3
    out["geometry_stride"] = stride
    for name, geo in (("electric", egeo), ("magnetic", hgeo)):
        rows = np.arange(0, len(geo.components), stride)
        out[f"{name}_geometry"] = dict(coordinates=nums(geo.coordinates[rows]), components=ints(geo.components[rows]),
                                       scale=nums(geo.scale[rows]), length=nums(geo.length[rows]))
    x2 = float(axes[0][2])
    y4, z1, z3 = float(axes[1][4]), float(axes[2][1]), float(axes[2][3])
    line = dict(propagation_axis=0, plane_m=x2, vertical_axis=2, transverse_m=y4, from_m=z1, to_m=z3)
    path = lr.voltage_path(egeo, **line)
    reverse = lr.voltage_path(egeo, **dict(line, from_m=z3, to_m=z1))
    xc = float((axes[0][1] + axes[0][2]) / 2)
    yc, zc = (axes[1][:-1] + axes[1][1:]) / 2, (axes[2][:-1] + axes[2][1:]) / 2
    bounds = [float(yc[2]), float(yc[5]), float(zc[2]), float(zc[3])]
    loop = lr.current_loop(hgeo, propagation_axis=0, plane_m=xc, bounds_m=bounds)
    e_pattern = det(mesh.ne, 7919, 13, 1009) * 1e-3
    h_pattern = det(mesh.nh, 104729, 3, 997) * 1e-3
    out["paths"] = dict(
        voltage=dict(spec=line, indices=ints(path["indices"]), weights=nums(path["weights"]),
                     length_m=num(path["length_m"]), plane_m=num(path["plane_m"]),
                     value=num(path["weights"] @ e_pattern[path["indices"]])),
        reverse=dict(indices=ints(reverse["indices"]), weights=nums(reverse["weights"])),
        loop=dict(plane_m=xc, bounds_m=bounds, indices=ints(loop["indices"]), weights=nums(loop["weights"]),
                  value=num(loop["weights"] @ h_pattern[loop["indices"]])),
        errors=dict(
            voltage=error_text(lambda: lr.voltage_path(egeo, **dict(line, transverse_m=y4 + 1e-4))),
            loop=error_text(lambda: lr.current_loop(hgeo, propagation_axis=0, plane_m=xc,
                                                    bounds_m=[bounds[0] + 1e-5, *bounds[1:]])),
            axes=error_text(lambda: lr.voltage_path(egeo, **dict(line, vertical_axis=0))),
            extents=error_text(lambda: lr.current_loop(hgeo, propagation_axis=0, plane_m=xc,
                                                       bounds_m=[bounds[1], bounds[0], *bounds[2:]]))))
    graph = lr.native_cross_section(mesh, CASE, propagation_axis=0, plane_m=x2, strip_point_m=(x2, y4, z3),
                                    ground_point_m=(x2, float(axes[1][1]), z1))
    neumann = lr.cross_section_capacitance(graph["edges"], graph["kappa"], graph["node_count"],
                                           strip=graph["strip"], ground=graph["ground"])
    dirichlet = lr.cross_section_capacitance(graph["edges"], graph["kappa"], graph["node_count"],
                                             strip=graph["strip"], ground=graph["ground"], outer=graph["outer"],
                                             boundary="dirichlet")
    out["cross_section"] = dict(
        plane_request_m=x2, strip_point_m=[x2, y4, z3], ground_point_m=[x2, float(axes[1][1]), z1],
        edges=ints(graph["edges"]), kappa=nums(graph["kappa"]), node_count=int(graph["node_count"]),
        strip=ints(graph["strip"]), ground=ints(graph["ground"]), outer=ints(graph["outer"]),
        plane_m=num(graph["plane_m"]), box_m=[nums(b) for b in graph["box_m"]], scope=graph["scope"],
        neumann=capacitance_json(neumann), dirichlet=capacitance_json(dirichlet),
        errors=dict(
            plane=error_text(lambda: lr.native_cross_section(mesh, CASE, propagation_axis=0, plane_m=x2 + 1e-5,
                                                             strip_point_m=(x2, y4, z3), ground_point_m=(x2, 0, z1))),
            connected=error_text(lambda: lr.native_cross_section(mesh, CASE, propagation_axis=0, plane_m=x2,
                                                                 strip_point_m=(x2, y4, z1),
                                                                 ground_point_m=(x2, 0, z1))),
            disjoint=error_text(lambda: lr.cross_section_capacitance(graph["edges"], graph["kappa"],
                                                                     graph["node_count"], strip=graph["ground"],
                                                                     ground=graph["ground"])),
            kappa=error_text(lambda: lr.cross_section_capacitance(graph["edges"], -graph["kappa"],
                                                                  graph["node_count"], strip=graph["strip"],
                                                                  ground=graph["ground"])),
            outer=error_text(lambda: lr.cross_section_capacitance(graph["edges"], graph["kappa"],
                                                                  graph["node_count"], strip=graph["strip"],
                                                                  ground=graph["ground"], outer=graph["strip"],
                                                                  boundary="dirichlet"))))
    curl = native_curl(mesh)
    out["curl"] = dict(nnz=int(curl.nnz), matvec=nums(curl @ e_pattern), transpose_matvec=nums(curl.T @ h_pattern),
                       indptr=ints(curl.indptr))
    # Partition and an exact native-curl leapfrog with two passive terminals.
    y3, y5 = float(axes[1][3]), float(axes[1][5])
    box = [float(axes[0][1]), float(axes[0][3]), y3, y5, float(axes[2][0]), float(axes[2][2])]
    i1 = ez_index(mesh, x2, y4, float((axes[2][1] + axes[2][2]) / 2))
    i2 = ez_index(mesh, x2, y3, float((axes[2][0] + axes[2][1]) / 2))
    t1 = me.Terminal("P1", np.array([i1]), np.array([-.26e-3 * mesh.ie[i1]]))
    t2 = me.Terminal("P2", np.array([i2]), np.array([-.25e-3 * mesh.ie[i2]]))
    part = me.native_partition(mesh, CASE, box, terminals=[t1, t2])
    bare = me.native_partition(mesh, CASE, box)
    dt = .4 * 1.0e-13
    e = det(mesh.ne, 7919, 13, 1009) * 1e-3
    h = det(mesh.nh, 104729, 3, 997) * 1e-3
    pec = np.asarray(mesh.pec) != 0
    e[pec] = 0
    ledger = me.ChannelLedger(part, dt)
    states = [np.array([t.g @ e[t.indices], 0, 0, 0, 0], float) for t in (t1, t2)]
    cb = np.full(mesh.ne, dt)
    steps = []
    for n in range(120):
        h_new = h - dt * (part.curl @ e)
        e_new = e + dt * (part.curl.T @ h_new)
        e_new[pec] = 0
        for terminal, state in zip((t1, t2), states):
            me.reference_terminal_step(terminal, cb, e_new, 50., 0., state)
        step = ledger.observe(e, h, h_new, e_new, [s[1:3] for s in states])
        if n % 20 == 0 or n == 119:
            steps.append(dict(step=n, energy_j=num(step["energy_j"]), flux_in_j=num(step["flux_in_j"]),
                              material_in_j=num(step["material_in_j"]), drive_in_j=num(step["drive_in_j"]),
                              terminal_in_j=nums(step["terminal_in_j"]),
                              terminal_states=[nums(s) for s in states],
                              e_probe=nums(e_new[[i1, i2, 5, 77]]), h_probe=nums(h_new[[0, 40, 99]])))
        e, h = e_new, h_new
    receipt = ledger.close(e, h, h - dt * (part.curl @ e))
    lossy = SimpleNamespace(**vars(mesh))
    lossy.loss = np.zeros(mesh.ne)
    lossy.loss[i1] = 1e3
    out["partition"] = dict(
        box_m=box, terminals=[dict(label=t.label, indices=ints(t.indices), g=nums(t.g)) for t in (t1, t2)],
        interface=csr(part.interface), observed_electric=ints(part.observed_electric),
        observed_magnetic=ints(part.observed_magnetic), summary=part.summary(), bare_summary=bare.summary(),
        dt_s=dt, resistance=50., steps=steps,
        receipt={k: (num(v) if isinstance(v, float) else v) for k, v in receipt.items()},
        overlay=me.overlay_cost(part, frequencies=4, stride_steps=64, steps=6400),
        errors=dict(
            clearance=error_text(lambda: me.native_partition(mesh, CASE, [box[0], box[1], float(axes[1][2]), y5,
                                                                          box[4], box[5]])),
            straddles=error_text(lambda: me.native_partition(
                mesh, CASE, box, terminals=[me.Terminal("P1", np.array([i1, 0]), np.array([1., 1.]))])),
            outside=error_text(lambda: me.native_partition(
                mesh, CASE, box, terminals=[me.Terminal("P9", np.array([0]), np.array([1.]))])),
            overlap=error_text(lambda: me.native_partition(
                mesh, CASE, box, terminals=[t1, me.Terminal("P2", t1.indices, t1.g)])),
            labels=error_text(lambda: me.native_partition(
                mesh, CASE, box, terminals=[t1, me.Terminal("P1", t2.indices, t2.g)])),
            loss=error_text(lambda: me.native_partition(lossy, CASE, box)),
            box=error_text(lambda: me.native_partition(mesh, CASE, [box[1], box[0], *box[2:]])),
            no_steps=error_text(lambda: me.ChannelLedger(part, dt).close(e, h, h)),
            dt=error_text(lambda: me.ChannelLedger(part, 0.)),
            terminal_states=error_text(lambda: me.ChannelLedger(part, dt).observe(e, h, h, e, [[0., 1.]])),
        ))
    # Modal channels from deterministic phasors on the same partitions.
    poles = np.array([-2.1e8 + 2j * np.pi * 6.1e9, -3.4e8 + 2j * np.pi * 6.6e9])
    modal = []
    for label, p, with_terminals in (("terminals", part, True), ("bare", bare, False)):
        ne_obs, nh_obs = len(p.observed_electric), len(p.observed_magnetic)
        ep = cdet(ne_obs * 2, 31, 3, 89, 17, 11, 83).reshape(ne_obs, 2)
        hp = cdet(nh_obs * 2, 29, 7, 79, 13, 5, 73).reshape(nh_obs, 2) * 1e-2
        tp = cdet(8, 11, 2, 23, 7, 3, 19).reshape(2, 2, 2) if with_terminals else None
        modes = me.modal_channels(p, ep, hp, poles, dt, terminal_phasors=tp)
        modal.append(dict(case=label, modes=[mode_json(m) for m in modes],
                          admissions=[[admission_json(me.admit_channels(m, unexplained_fraction=u))
                                       for u in (None, 1e-5, .5)] for m in modes]))
    out["modal_channels"] = dict(poles=cnums(poles), cases=modal, errors=dict(
        coverage=error_text(lambda: me.modal_channels(part, np.zeros((1, 2)), np.zeros((1, 2)), poles, dt)),
        terminals=error_text(lambda: me.modal_channels(
            part, np.zeros((len(part.observed_electric), 2)), np.zeros((len(part.observed_magnetic), 2)), poles, dt))))
    return out


def mode_json(mode):
    out = {}
    for key, value in mode.items():
        if isinstance(value, dict):
            out[key] = {k: num(v) for k, v in value.items()}
        elif isinstance(value, list) and value and isinstance(value[0], str):
            out[key] = value
        elif isinstance(value, list):
            out[key] = nums(value) if value else []
        else:
            out[key] = num(value)
    return out


def admission_json(result):
    out = dict(result)
    out["intrinsic_q"] = None if result["intrinsic_q"] is None else num(result["intrinsic_q"])
    out["external_q"] = None if result["external_q"] is None else {k: num(v) for k, v in result["external_q"].items()}
    return out


# --------------------------------------------------------- reference mesh

def reference_fixture():
    widths = ([1.0e-3, 1.1e-3, .9e-3, 1.2e-3], [1.0e-3, .8e-3, 1.3e-3], [.7e-3, 1.0e-3, .9e-3])
    shape = (4, 3, 3)
    probe = build_mesh(shape, widths)
    eps = 2.2 + .3 * det(probe.ne, 13, 1, 17)
    sigma = np.where(det(probe.ne, 7, 2, 5) > 0, .02, 0.)
    mesh = build_mesh(shape, widths, epsilon_r=eps, conductivity_s_m=sigma)
    egeo, hgeo = lr.reference_geometry(mesh)
    xyz = mesh.electric_coordinates_m
    index = int(np.flatnonzero((mesh.electric_components == 2) & np.isclose(xyz[:, 0], 2.1e-3)
                               & np.isclose(xyz[:, 1], 1.8e-3))[0])
    terminal = me.Terminal("P1", np.array([index]), -.7e-3 / np.sqrt(mesh.electric_mass[[index]]))
    box = [0., 3e-3, 0., 2.5e-3, 0., 1.8e-3]
    part = me.reference_partition(mesh, box, terminals=[terminal])
    return dict(
        axes=[nums(a) for a in mesh.axes_m], curl=csr(mesh.curl), loss_rate=nums(mesh.loss_rate),
        electric_coordinates=nums(mesh.electric_coordinates_m), electric_components=ints(mesh.electric_components),
        electric_mass=nums(mesh.electric_mass), magnetic_coordinates=nums(mesh.magnetic_coordinates_m),
        magnetic_components=ints(mesh.magnetic_components), magnetic_mass=nums(mesh.magnetic_mass),
        geometry=dict(electric_length=nums(egeo.length), electric_scale=nums(egeo.scale),
                      magnetic_length=nums(hgeo.length), magnetic_scale=nums(hgeo.scale)),
        partition=dict(box_m=box, terminal=dict(label="P1", indices=[index], g=nums(terminal.g)),
                       interface=csr(part.interface), observed_electric=ints(part.observed_electric),
                       observed_magnetic=ints(part.observed_magnetic), summary=part.summary()))


# ---------------------------------------------------------------- line fits

def fit_json(fit):
    return dict(gamma_per_m=cnum(fit["gamma_per_m"]), gamma_source=fit["gamma_source"], zc_ohm=cnum(fit["zc_ohm"]),
                voltage_fit_relative_residual=num(fit["voltage_fit_relative_residual"]),
                current_fit_relative_residual=num(fit["current_fit_relative_residual"]),
                gamma_from_current_planes_per_m=(None if fit["gamma_from_current_planes_per_m"] is None
                                                 else cnum(fit["gamma_from_current_planes_per_m"])),
                gamma_current_relative_difference=(None if fit["gamma_current_relative_difference"] is None
                                                   else num(fit["gamma_current_relative_difference"])),
                wave_amplitudes=cmat(fit["wave_amplitudes"]))


def fit_case(name, xv, v, xi, i, **options):
    case = dict(name=name, xv=nums(xv), v=cmat(v), xi=nums(xi), i=cmat(i),
                options={k: (cnum(val) if isinstance(val, complex) else num(val)) for k, val in options.items()})
    try:
        case["fit"] = fit_json(lr.fit_uniform_line(xv, v, xi, i, **options))
    except ValueError as error:
        case["error"] = str(error)
    return case


def telegrapher(z, gamma, amplitudes, xv, xi):
    v = np.array([a * np.exp(-gamma * xv) + b * np.exp(gamma * xv) for a, b in amplitudes])
    i = np.array([(a * np.exp(-gamma * xi) - b * np.exp(gamma * xi)) / z for a, b in amplitudes])
    return v, i


def line_fixture():
    cases = []
    z, gamma = 48.7 - .9j, .31 + 152.0j
    rng = np.random.default_rng(11)
    amplitudes = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    xv = np.array([2e-3, 3e-3, 4e-3, 5e-3])
    xi = xv[:-1] + .37e-3
    v, i = telegrapher(z, gamma, amplitudes, xv, xi)
    cases.append(fit_case("reflections_beta", xv, v, xi, i, beta_estimate_per_m=150.))
    cases.append(fit_case("supplied_gamma", xv[:2], v[:, :2], xi[:1], i[:, :1], gamma_per_m=gamma))
    cases.append(fit_case("half_wavelength", np.array([0., math.pi / 152.]), v[:, :2], xi[:1], i[:, :1],
                          gamma_per_m=152.0j))
    # Lossy, dispersive line: five V planes, four equally spaced I planes, no beta.
    z2, g2 = 31.2 + 2.4j, 4.7 + 611.0j
    amp2 = np.array([[1.0 + .3j, -.42 + .17j]])
    xv2 = np.array([0., .6e-3, 1.2e-3, 1.8e-3, 2.4e-3]) + .11e-3
    xi2 = np.array([.3e-3, .9e-3, 1.5e-3, 2.1e-3]) + .11e-3
    v2, i2 = telegrapher(z2, g2, amp2, xv2, xi2)
    noise = 1e-7 * cdet(v2.size, 3, 1, 7, 5, 2, 11).reshape(v2.shape)
    cases.append(fit_case("lossy_noisy", xv2, v2 + noise, xi2, i2))
    cases.append(fit_case("lossy_beta_far", xv2, v2, xi2, i2, beta_estimate_per_m=9000.))
    cases.append(fit_case("unequal_spacing", np.array([0., 1e-3, 2.5e-3]), v2[:, :3], xi2, i2))
    cases.append(fit_case("misaligned", xv2[:4], v2, xi2, i2))
    nonfinite = v2.copy()
    nonfinite[0, 1] = np.nan
    cases.append(fit_case("nonfinite", xv2, nonfinite, xi2, i2))
    # Receipt (test_receipt_gates_consistency_and_retains_raw_planes plus failures).
    xv3, xi3 = np.array([0., 1e-3, 2e-3]), np.array([.5e-3, 1.5e-3])
    fit_sets, inputs = dict(clean=[], noisy=[]), dict(clean=[], noisy=[])
    for k, (gamma3, z3) in enumerate(((150j, 50.), (300j, 50.))):
        v3 = np.array([np.exp(-gamma3 * xv3) + .2 * np.exp(gamma3 * xv3)])
        i3 = np.array([(np.exp(-gamma3 * xi3) - .2 * np.exp(gamma3 * xi3)) / z3])
        noisy_i = i3 * (1 + 4e-3 * cdet(2, 3 + k, 1, 7, 5, 2, 11).reshape(1, 2))
        for key, current in (("clean", i3), ("noisy", noisy_i)):
            fit_sets[key].append(lr.fit_uniform_line(xv3, v3, xi3, current))
            inputs[key].append(dict(xv=nums(xv3), v=cmat(v3), xi=nums(xi3), i=cmat(current)))
    fits = fit_sets["clean"]
    c0 = 1 / math.sqrt(EPS0 * MU0)
    frequencies = [150 / (2 * math.pi) * c0 / 1.6, 300 / (2 * math.pi) * c0 / 1.6]
    c = 1.6 / (c0 * 50.)
    neumann = dict(capacitance_f_per_m=c, boundary="neumann", energy_charge_relative_difference=0.)
    dirichlet = dict(capacitance_f_per_m=c * 1.004, boundary="dirichlet", energy_charge_relative_difference=0.)
    variants = [("pass", "clean", neumann, dirichlet, {}),
                ("bracket", "clean", neumann, dict(dirichlet, capacitance_f_per_m=c * 1.05), {}),
                ("marks_williams", "clean", dict(neumann, capacitance_f_per_m=c * 1.03),
                 dict(dirichlet, capacitance_f_per_m=c * 1.034), {}),
                ("inverted", "clean", neumann, dict(dirichlet, capacitance_f_per_m=c * .99), {}),
                ("energy", "clean", dict(neumann, energy_charge_relative_difference=2e-9), dirichlet, {}),
                ("residual", "noisy", neumann, dirichlet, dict(consistency_tolerance=2e-3)),
                ("tight", "clean", neumann, dirichlet, dict(consistency_tolerance=1e-12, residual_tolerance=1e-6))]
    receipts = []
    for name, key, cn, cd, options in variants:
        receipt = lr.line_reference_receipt(frequencies, fit_sets[key], cn, cd, identity={"line": "unit", "n": 2},
                                            **options)
        receipts.append(dict(name=name, fits=key,
                             neumann={k: num(v) if not isinstance(v, str) else v for k, v in cn.items()},
                             dirichlet={k: num(v) if not isinstance(v, str) else v for k, v in cd.items()},
                             options=options, receipt=receipt))
    mw = lr.marks_williams(frequencies, [f["gamma_per_m"] for f in fits], c)
    return dict(cases=cases, receipt_inputs=inputs, receipt_frequencies=frequencies, receipts=receipts,
                marks_williams=dict(capacitance=c, values=cnums(mw)),
                receipt_errors=dict(
                    count=error_text(lambda: lr.line_reference_receipt(frequencies[:1], fits, neumann, dirichlet,
                                                                       identity={})),
                    boundaries=error_text(lambda: lr.line_reference_receipt(frequencies, fits, dirichlet, neumann,
                                                                            identity={}))))


# ------------------------------------------------------------- modal decay

def decay_signal(amplitudes, poles, times):
    """sum_m Re(a_m exp(s_m t)) in mode order (regenerated in Rust)."""
    x = np.zeros((amplitudes.shape[0], len(times)))
    for m, s in enumerate(poles):
        x += (amplitudes[:, m:m + 1] * np.exp(s * times)[None, :]).real
    return x


def modal_fixture():
    dt = 1e-11
    poles = np.array([-2e7 + 2j * np.pi * 6.0e9, -3e7 + 2j * np.pi * 6.4e9])
    steps = np.arange(400)
    te, th = me.clock_times(steps, dt, "E"), me.clock_times(steps, dt, "H")
    ae = cdet(10, 7, 1, 13, 5, 3, 11).reshape(5, 2)
    ah = cdet(8, 3, 2, 7, 11, 1, 9).reshape(4, 2) * 1e-2
    xe, xh = decay_signal(ae, poles, te), decay_signal(ah, poles, th)
    freqs = np.array([5.9e9, 6.05e9, 6.35e9, 6.5e9])
    de = me.windowed_dft(xe, te, freqs, dt)
    dh = me.windowed_dft(xh, th, freqs, dt)
    pe = me.project_modes(de, freqs, poles, te, dt)
    ph = me.project_modes(dh, freqs, poles, th, dt)
    kernels = [[cnum(me.modal_kernel(s, f, te, dt)) for f in freqs] for s in poles]
    # Matrix pencil on a separately sampled real decay (test_matrix_pencil...).
    t = np.arange(600) * dt
    signal = np.real(1.3 * np.exp(poles[0] * t) + (.4 - .9j) * np.exp(poles[1] * t))
    found = me.estimate_poles(signal, dt, 2)
    found_pencil = me.estimate_poles(signal, dt, 2, pencil=150)
    # One damped mode in a noisier mixture with an extra weak mode.
    three = np.array([*poles, -9e7 + 2j * np.pi * 7.3e9])
    signal3 = np.real(np.exp(three[0] * t) + (.2 + .1j) * np.exp(three[1] * t) + .05j * np.exp(three[2] * t))
    found3 = me.estimate_poles(signal3, dt, 3)
    hand = dict(negative_channels=["flux"], pole_closure_relative=.1, terminal_voltage_consistency={"P1": .5},
                intrinsic_q=100., external_q={"P1": 50.})
    return dict(
        dt_s=dt, poles=cnums(poles), steps=len(steps), times_e=nums(te[:5]), times_h=nums(th[:5]),
        amplitudes_e=cmat(ae), amplitudes_h=cmat(ah), frequencies_hz=nums(freqs),
        samples_e_probe=nums(xe[:, [0, 1, 199, 399]]), samples_h_probe=nums(xh[:, [0, 1, 199, 399]]),
        dft_e=cmat(de), dft_h=cmat(dh), kernels=kernels,
        projection_e=dict(phasors=cmat(pe["phasors"]), condition=num(pe["condition"]),
                          unexplained_fraction=num(pe["unexplained_fraction"])),
        projection_h=dict(phasors=cmat(ph["phasors"]), condition=num(ph["condition"]),
                          unexplained_fraction=num(ph["unexplained_fraction"])),
        pencil=dict(samples=600, found=cnums(found), found_pencil150=cnums(found_pencil),
                    three_poles=cnums(three), found_three=cnums(found3)),
        hand_admission=dict(full=admission_json(me.admit_channels(hand, unexplained_fraction=.2)),
                            missing=admission_json(me.admit_channels(dict(
                                hand, negative_channels=[], pole_closure_relative=0.,
                                terminal_voltage_consistency={})))),
        errors=dict(
            decaying=error_text(lambda: me.project_modes(np.ones((2, 2)), [1e9, 2e9], [1e9j], [0., 1e-12], 1e-12)),
            frequencies=error_text(lambda: me.project_modes(np.ones((2, 1)), [1e9], poles, te, dt)),
            inputs=error_text(lambda: me.project_modes(np.ones((2, 3)), [1e9, 2e9], poles, te, dt)),
            samples=error_text(lambda: me.estimate_poles(signal[:15], dt, 2)),
            shape=error_text(lambda: me.windowed_dft(np.ones((2, 3)), te[:4], freqs, dt))))


# --------------------------------------------------------- numeric helpers

def numeric_fixture():
    sums = []
    scales = np.array([1e-6, 1e-3, 1.0, 1e3, 1e6])
    for n in (0, 3, 7, 8, 9, 77, 128, 129, 300, 1000, 1537):
        x = det(n, 7919, 13, 1009) * scales[np.arange(n) % 5]
        sums.append(dict(n=n, sum=num(np.sum(x))))
    csums = []
    for n in (0, 2, 3, 4, 5, 64, 65, 66, 300, 1001):
        z = cdet(n, 7919, 13, 1009, 104729, 3, 997)
        z.real *= scales[np.arange(n) % 5]
        z.imag *= scales[np.arange(n) % 5]
        csums.append(dict(n=n, sum=cnum(np.sum(z))))
    pairs = [(1.3 - .2j, 2e-3 + 7j), (-4.1 + 9j, -.3 - .01j), (2.5 + 0j, 0 + 3.1j), (1 + 1j, 3.0 + 0j),
             (.7 - 1.9j, -5.5 + 5.5j)]
    divisions = [dict(a=cnum(a), b=cnum(b), numpy=cnum(np.complex128(a) / np.complex128(b)), python=cnum(a / b))
                 for a, b in pairs]
    logs = [dict(z=cnum(z), log=cnum(np.log(np.complex128(z)))) for z in
            (np.exp(-2e-4 + 1.3j), .999999 + .0001j, 1.5 - .2j, 3.0 + 4.0j, 1e-3 + 2e-3j, -.8 + .1j)]
    formats = []
    for x in (0., .00123456, 1.5e-5, 123456.789, 1e-3, .01, 2.5, 1e6, 999999.5, 1e16, -3.14159e-7, .1, 1234.5,
              12345678., math.inf, math.nan, 1e-4, 9.9999e-5):
        formats.append(dict(x=num(x), g3=format(x, ".3g"), g=format(x, "g")))
    repr_cases = ["P1", "it's", 'say "hi"', "back\\slash"]
    return dict(sums=sums, complex_sums=csums, divisions=divisions, logs=logs, formats=formats,
                reprs=[dict(s=s, repr=repr(s)) for s in repr_cases])


def main():
    sizes = {name: write(name, payload()) for name, payload in (
        ("numeric.json", numeric_fixture), ("line_fit.json", line_fixture), ("native_mesh.json", native_fixture),
        ("reference_mesh.json", reference_fixture), ("modal.json", modal_fixture))}
    for name, size in sizes.items():
        print(f"{name}: {size} bytes")
    print(f"total: {sum(sizes.values())} bytes")


if __name__ == "__main__":
    main()
