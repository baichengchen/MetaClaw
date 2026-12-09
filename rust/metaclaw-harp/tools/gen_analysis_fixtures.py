"""Python reference fixtures for the Rust solver-analysis port (HARP-033).

Runs the retained Python HARP analysis helpers and writes compact JSON
fixtures to rust/metaclaw-harp/tests/fixtures/analysis/:

- discretization.json: discretization_error.{grid_convergence,
  resonance_frequency, prolongation, goal_oriented_estimate[_exact]}.
- geometry.json: geometry_admissibility scene gates (self-intersection,
  zero-width copper, disconnected feed, short circuit, width/spacing,
  validate_admissibility) and the compiled-mesh provenance/reverse checks.
- native_mask.json: antenna_native_mask.executed_native_mask on the
  free-space port scene, with installed-state corruptions.
- memory.json: memory_admission.plan_case_memory plans and refusals.

Constructions are copied from the module tests (the tests directory is not an
importable package for every case). Every input is JSON round-tripped before
Python evaluates it, so Python and Rust see identical values. Non-finite
floats are written as the strings "inf", "-inf" and "nan"; complex numbers as
[re, im]. A refusal is recorded as {"error": {"class", "message"}}. The
output is a numerical port reference only; it is not solver convergence or
scientific validation.

Run from the repository root:
    PYTHONPATH=python <metaclawsim python> rust/metaclaw-harp/tools/gen_analysis_fixtures.py
"""
from __future__ import annotations

from copy import deepcopy
import ctypes
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

# HARP-033: this generator reads the archived Python solver.
try:
    __import__('metaclaw_solvers.harp')
except ModuleNotFoundError as error:
    raise SystemExit(f'gen_analysis_fixtures.py needs the archived Python HARP solver ({error}); '
                     'restore it as described in docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md') from error
from metaclaw_solvers.harp import antenna as harp_antenna
from metaclaw_solvers.harp import copper as harp_copper
from metaclaw_solvers.harp.antenna import compile_scene
from metaclaw_solvers.harp.antenna_native_mask import _declared_layout, executed_native_mask
from metaclaw_solvers.harp.benchmarks.cases import cavity_case
from metaclaw_solvers.harp.benchmarks.handover_geometry_gates import (
    create_dipole_fixture, create_patch_fixture, create_waveguide_fixture,
)
from metaclaw_solvers.harp.discretization_error import (
    goal_oriented_estimate, goal_oriented_estimate_exact, grid_convergence,
    prolongation, resonance_frequency,
)
from metaclaw_solvers.harp import geometry_admissibility as ga
from metaclaw_solvers.harp.memory_admission import plan_case_memory
from metaclaw_solvers.workspace_geometry import candidate_mask, lower_scene

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]/'tests'/'fixtures'/'analysis'
FREE_SPACE = ROOT/'python'/'metaclaw_solvers'/'antenna_evaluation'/'examples'/'free_space_port.json'


def roundtrip(value):
    return json.loads(json.dumps(value, allow_nan=False))


def f(x):
    """Encode one float; non-finite values become strings."""
    x = float(x)
    if math.isnan(x):
        return 'nan'
    if math.isinf(x):
        return 'inf' if x > 0 else '-inf'
    return x


def c(z):
    z = complex(z)
    return [f(z.real), f(z.imag)]


def unf(x):
    return float(x) if isinstance(x, str) else x


def unc(pair):
    return complex(unf(pair[0]), unf(pair[1]))


def error(exc):
    return {'error': {'class': type(exc).__name__, 'message': str(exc)}}


def write(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    (OUT/name).write_text(text + '\n', encoding='utf-8', newline='\n')
    print(f'{name}: {len(text)} bytes')


def csr_record(matrix, complex_data=False):
    m = sparse.csr_matrix(matrix)
    m.sort_indices()
    data = [c(v) for v in m.data] if complex_data else [float(v) for v in m.data]
    return dict(rows=int(m.shape[0]), cols=int(m.shape[1]), indptr=m.indptr.tolist(),
                indices=m.indices.tolist(), data=data)


def csr_from(record, complex_data=False):
    data = np.array([unc(v) for v in record['data']]) if complex_data else np.asarray(record['data'], dtype=float)
    return sparse.csr_matrix((data, np.asarray(record['indices']), np.asarray(record['indptr'])),
                             shape=(record['rows'], record['cols']))


# --------------------------------------------------------------------------
# discretization_error
# --------------------------------------------------------------------------

def gci_entry(values, spacings, safety=1.25, p_bounds=(.5, 4.)):
    complex_values = any(isinstance(v, complex) for v in values)
    entry = roundtrip(dict(kind='complex' if complex_values else 'real',
                           values=[c(v) for v in values] if complex_values else [float(v) for v in values],
                           spacings=[float(h) for h in spacings], safety=float(safety),
                           p_bounds=[float(b) for b in p_bounds]))
    decoded = ([unc(v) for v in entry['values']] if complex_values else [unf(v) for v in entry['values']])
    try:
        r = grid_convergence(np.array(decoded), entry['spacings'], safety=entry['safety'],
                             p_bounds=tuple(entry['p_bounds']))
        ext = r['extrapolated']
        entry['expected'] = dict(observed_order=f(r['observed_order']),
                                 extrapolated=c(ext) if isinstance(ext, complex) else f(ext),
                                 gci_fine=f(r['gci_fine']), asymptotic_ratio=f(r['asymptotic_ratio']),
                                 status=r['status'])
    except Exception as exc:  # noqa: BLE001 - recorded refusal
        entry.update(error(exc))
    return entry


def gci_cases():
    cases = []
    h = np.array([1., .7, .4])
    for p in (1., 2.):
        for coefficient in (.3, .3+.2j):
            exact = .4-.1j if isinstance(coefficient, complex) else .4
            cases.append(gci_entry(list(exact+coefficient*h**p), h))
    for values in ([1., .5, .75], [1.+1j, .5+.5j, .25+.6j]):
        cases.append(gci_entry(values, [1., .7, .4]))
    values = .4-.1j+(.3+.2j)*h**2
    cases.append(gci_entry(list(values), h))
    values[1] += .3*(values[0]-values[1])
    cases.append(gci_entry(list(values), h))
    for values in ([0., 1., 3.], [1., 1., .9], [1., .9, .9], [1., 1., 1.]):
        cases.append(gci_entry(values, [1., .7, .4], safety=1.5))
    values = .4+.3*h**5
    cases.append(gci_entry(list(values), h))
    cases.append(gci_entry(list(values), h, p_bounds=(.5, 6.)))
    values = .4+.3*h**2
    values[1] += .3*(values[1]-values[2])
    cases.append(gci_entry(list(values), h))
    for values, spacings, kwargs in (
            ([1., 2.], [1., .5, .25], {}), ([1., 2., 3.], [1., 1., .5], {}),
            ([1., 2., 3.], [1., .5, 0.], {}), ([1., 2., 3.], [1., .5, .25], {'safety': .5}),
            ([1., 2., 3.], [1., .5, .25], {'p_bounds': (4., .5)}), ([1., 2., 3.], [1., .5], {}),
            ([1., 2., 3.], [.25, .5, 1.], {})):
        cases.append(gci_entry(values, spacings, **kwargs))
    rng = np.random.default_rng(20261029)
    for k in range(40):
        spacings = np.sort(rng.uniform(.05, 1., 3))[::-1]
        if len(set(spacings)) < 3:
            continue
        p = rng.uniform(.2, 6.)
        if k % 2:
            coefficient = complex(rng.normal(), rng.normal()*(.0 if k % 4 == 1 else 1.))
            exact = complex(rng.normal(), rng.normal())
        else:
            coefficient, exact = rng.normal(), rng.normal()
        values = [exact+coefficient*s**p*(1+rng.normal()*.05*(k % 3)) for s in spacings]
        if k % 7 == 0:
            values[1] = values[0]+(values[2]-values[0])*rng.uniform(-.5, 1.5)
        cases.append(gci_entry(values, spacings, safety=rng.uniform(1., 3.)))
    return cases


def resonance_entry(freqs, s11, near, half):
    entry = roundtrip(dict(frequencies_hz=[float(x) for x in freqs], s11=[c(z) for z in s11],
                           near_hz=float(near), half_window_hz=float(half)))
    try:
        found, db, flag = resonance_frequency(np.asarray(entry['frequencies_hz']),
                                              np.array([unc(z) for z in entry['s11']]),
                                              entry['near_hz'], entry['half_window_hz'])
        entry['expected'] = dict(frequency_hz=f(found), db=f(db), flag=flag)
    except Exception as exc:  # noqa: BLE001
        entry.update(error(exc))
    return entry


def resonance_cases():
    cases = []
    exact, width, step = 60.037e9, 2e9, 50e6
    fr = np.arange(59e9, 61e9+step/2, step)
    x = (fr-exact)/width
    s11 = (.2+1j*x)/(1+1j*x)
    cases.append(resonance_entry(fr, s11, 60e9, .8e9))
    cases.append(resonance_entry(fr, s11, 59.4e9, .2e9))
    broken = s11.copy()
    broken[12] = .01
    cases.append(resonance_entry(fr, broken, 60e9, .8e9))
    fn = np.array([5., 6.1, 7.2, 9.])
    s = 10**(((fn-7.)**2-20)/20)*np.exp(.2j*fn)
    cases.append(resonance_entry(fn, s, 7., 3.))
    s[2] = 0.
    cases.append(resonance_entry(fn, s, 7., 3.))
    cases.append(resonance_entry(fn, s, 20., .1))
    cases.append(resonance_entry(fn[::-1], s, 7., 3.))
    cases.append(resonance_entry(fn, s[:3], 7., 3.))
    cases.append(resonance_entry(fn, s, 7., 0.))
    cases.append(resonance_entry(fn, s, 7., .5))  # one sample in the window
    rng = np.random.default_rng(7)
    for _ in range(8):
        n = int(rng.integers(3, 16))
        freqs = np.cumsum(rng.uniform(.1, 2., n))*1e9
        centre = rng.uniform(freqs[0], freqs[-1])
        xs = (freqs-centre)/rng.uniform(.5e9, 5e9)
        s11 = (rng.uniform(0, .5)+1j*xs)/(1+1j*xs)*np.exp(1j*rng.uniform(0, 6, n))
        cases.append(resonance_entry(freqs, s11, rng.uniform(freqs[0], freqs[-1]),
                                     rng.uniform(.5e9, 10e9)))
    return cases


def mesh_record(axes, rng, pec_fraction=.15, ne_override=None):
    axes = [np.asarray(a, dtype=float) for a in axes]
    layout, ne = _declared_layout([a.tolist() for a in axes])
    mass = rng.uniform(.5, 2., ne)*1e-12
    pec = (rng.random(ne) < pec_fraction).astype(np.uint8)
    return roundtrip(dict(axes=[a.tolist() for a in axes], layout=layout.tolist(),
                          ne=int(ne if ne_override is None else ne_override),
                          mass=mass.tolist(), pec=np.flatnonzero(pec).tolist()))


def mesh_object(record):
    ne = len(record['mass'])
    pec = np.zeros(ne, dtype=np.uint8)
    for i in record['pec']:
        pec[i] = 1
    return SimpleNamespace(axes=[np.asarray(a, dtype=float) for a in record['axes']],
                           layout=np.asarray(record['layout'], dtype=np.int32), ne=record['ne'],
                           mass=np.asarray(record['mass'], dtype=float), pec=pec)


def mutate(record, mutation):
    """Apply a recorded mesh mutation (mirrored by the Rust parity test)."""
    record = deepcopy(record)
    if 'axis_delta' in mutation:
        axis, node, delta = mutation['axis_delta']
        record['axes'][axis][node] += delta
    if 'axis_shift' in mutation:
        axis, delta = mutation['axis_shift']
        record['axes'][axis] = [x + delta for x in record['axes'][axis]]
    if 'axis_set' in mutation:
        axis, values = mutation['axis_set']
        record['axes'][axis] = list(values)
    if 'layout_delta' in mutation:
        slot, delta = mutation['layout_delta']
        record['layout'][slot] += delta
    if 'mass_set' in mutation:
        index, value = mutation['mass_set']
        record['mass'][index] = value
    return record


def refine(axis, extra=()):
    a = np.asarray(axis, dtype=float)
    return np.sort(np.r_[a, (a[:-1]+a[1:])/2, list(extra)])


def prolongation_section():
    rng = np.random.default_rng(33)
    meshes = {}
    coarse_axes = [[0., 1., 2.5], [-1., 0., .5, 2.], [0., .3, .9]]
    meshes['c1'] = mesh_record(coarse_axes, rng)
    meshes['f1'] = mesh_record([refine(a) for a in coarse_axes], rng)
    coarse2 = [[-.002, 0., .001], [0., .0005, .0015, .002], [0., .001, .003]]
    meshes['c2'] = mesh_record(coarse2, rng, pec_fraction=0.)
    meshes['f2'] = mesh_record([np.sort(np.r_[coarse2[0], [-.0013, -.0004, .0007]]),
                                refine(coarse2[1], [.00012]), np.sort(np.r_[coarse2[2], [.0025]])], rng,
                               pec_fraction=.3)
    # Goal-estimate meshes: four nodes per coarse axis, one inserted node each.
    goal_axes = [[0., 1e-3, 2e-3, 3e-3], [0., 1e-3, 2.5e-3], [0., 2e-3, 4e-3]]
    meshes['gc'] = mesh_record(goal_axes, rng, pec_fraction=.05)
    meshes['gf'] = mesh_record([np.sort(np.r_[goal_axes[0], [1.5e-3]]), np.sort(np.r_[goal_axes[1], [.4e-3]]),
                                np.sort(np.r_[goal_axes[2], [3e-3]])], rng, pec_fraction=.05)
    cases = []
    for coarse, fine, cm, fm in (
            ('c1', 'f1', {}, {}), ('c2', 'f2', {}, {}), ('gc', 'gf', {}, {}),
            ('c1', 'f1', {}, {'axis_delta': [0, 2, 1e-5]}), ('c1', 'f1', {}, {'axis_shift': [1, 1e-3]}),
            ('c1', 'f1', {}, {'layout_delta': [5, 1]}), ('c1', 'f1', {'mass_set': [3, -1e-12]}, {}),
            ('c1', 'f1', {}, {'mass_set': [0, 0.]}), ('c1', 'f1', {'axis_set': [2, [0., .9]]}, {}),
            ('f1', 'c1', {}, {})):
        entry = dict(coarse=coarse, fine=fine, coarse_mutation=cm, fine_mutation=fm)
        try:
            P, provenance = prolongation(mesh_object(mutate(meshes[coarse], cm)),
                                         mesh_object(mutate(meshes[fine], fm)))
            entry['expected'] = dict(matrix=csr_record(P), provenance=provenance)
        except Exception as exc:  # noqa: BLE001
            entry.update(error(exc))
        cases.append(entry)
    return meshes, cases


def operator_record(mesh, rng, *, dt, frequency, modal_edges=0):
    """A reduced operator on a mesh record: PEC-free lift (plus optional modal column)."""
    ne = len(mesh['mass'])
    pec = set(mesh['pec'])
    free = [i for i in range(ne) if i not in pec]
    port = []
    if modal_edges:
        port = free[len(free)//2:len(free)//2+modal_edges]
        free = [i for i in free if i not in port]
    rows, cols, vals = list(free), list(range(len(free))), [1.]*len(free)
    if port:
        u = rng.uniform(.5, 1.5, len(port))
        normalized = u/np.linalg.norm(u)
        rows += port
        cols += [len(free)]*len(port)
        vals += normalized.tolist()
    n = len(free)+(1 if port else 0)
    lift = sparse.coo_matrix((vals, (rows, cols)), shape=(ne, n)).tocsr()
    diag = rng.uniform(3., 5., n)+1j*rng.uniform(.2, .8, n)
    entries = [(i, i, diag[i]) for i in range(n)]
    for i in range(n):
        for j in rng.choice(n, 3, replace=False):
            if j != i:
                entries.append((i, int(j), complex(rng.normal()*.4, rng.normal()*.2)))
    r, cc, v = zip(*entries)
    matrix = sparse.coo_matrix((np.array(v), (r, cc)), shape=(n, n)).tocsr()
    g = np.where(rng.random(n) < .3, rng.normal(size=n), 0.)
    g[0] = 1.
    rhs = rng.normal(size=n)+1j*rng.normal(size=n)
    theta = 2*np.pi*frequency*dt
    return dict(dt=dt, frequency=frequency, native_edges=ne, theta=float(theta),
                omega=float(2*np.sin(theta/2)/dt), cosine=float(np.cos(theta/2)), distributed=False,
                lift=csr_record(lift), projected_g=g.tolist(), matrix=csr_record(matrix, True),
                rhs=[c(z) for z in rhs])


def operator_object(record):
    return SimpleNamespace(context=SimpleNamespace(dt=record['dt'], frequency=record['frequency'],
                                                   mesh=SimpleNamespace(ne=record['native_edges'])),
                           theta=record['theta'], omega=record['omega'], cosine=record['cosine'],
                           distributed={'plan': True} if record['distributed'] else None,
                           lift=csr_from(record['lift']), projected_g=np.asarray(record['projected_g'], dtype=float),
                           matrix=csr_from(record['matrix'], True), rhs=np.array([unc(z) for z in record['rhs']]))


def goal_section(meshes):
    rng = np.random.default_rng(44)
    systems = {}
    systems['coarse'] = operator_record(meshes['gc'], rng, dt=1e-13, frequency=6e10)
    systems['fine'] = operator_record(meshes['gf'], rng, dt=1e-13, frequency=6e10)
    systems['fine_modal'] = operator_record(meshes['gf'], rng, dt=8e-14, frequency=6e10, modal_edges=3)
    systems = roundtrip(systems)
    # Variants are recorded as field overrides of a base system.
    variants = {}
    # The approximate adjoint is admitted when the prolonged state explains the source.
    coarse_op = operator_object(systems['coarse'])
    P, _ = prolongation(mesh_object(meshes['gc']), mesh_object(meshes['gf']))
    transfer = csr_from(systems['fine']['lift']).T @ P @ coarse_op.lift
    uc = splu(coarse_op.matrix.tocsc()).solve(coarse_op.rhs.astype(complex))
    prolonged = np.asarray(transfer @ uc).ravel()
    rhs = np.asarray(csr_from(systems['fine']['matrix'], True) @ prolonged).ravel()
    rhs = rhs*(1+.01*rng.normal(size=len(rhs)))
    variants['fine_explained'] = dict(base='fine', set=dict(rhs=[c(z) for z in rhs]))
    variants['fine_stale'] = dict(base='fine', set=dict(dt=2*systems['fine']['dt']))
    theta = 2*np.pi*6.1e10*systems['fine']['dt']
    variants['fine_other_frequency'] = dict(base='fine', set=dict(
        frequency=6.1e10, theta=float(theta), omega=float(2*np.sin(theta/2)/systems['fine']['dt']),
        cosine=float(np.cos(theta/2))))
    variants['fine_distributed'] = dict(base='fine', set=dict(distributed=True))
    variants['fine_bad_clock'] = dict(base='fine', set=dict(dt=1e-11))  # theta >= pi
    variants = roundtrip(variants)

    def system(name):
        if name in systems:
            return systems[name]
        merged = dict(systems[variants[name]['base']])
        merged.update(variants[name]['set'])
        return merged

    cases = []
    for name, coarse, fine, mode, limits, p_rows in (
            ('exact', 'coarse', 'fine', 'exact', None, None),
            ('approximate', 'coarse', 'fine', 'approximate', None, None),
            ('approximate_unlimited', 'coarse', 'fine', 'approximate', ['inf', 'inf'], None),
            ('approximate_explained', 'coarse', 'fine_explained', 'approximate', None, None),
            ('exact_explained', 'coarse', 'fine_explained', 'exact', None, None),
            ('modal_exact', 'coarse', 'fine_modal', 'exact', None, None),
            ('modal_approximate', 'coarse', 'fine_modal', 'approximate', [10., 10.], None),
            ('stale_clock', 'coarse', 'fine_stale', 'approximate', None, None),
            ('other_frequency', 'coarse', 'fine_other_frequency', 'approximate', None, None),
            ('distributed', 'coarse', 'fine_distributed', 'approximate', None, None),
            ('bad_clock', 'coarse', 'fine_bad_clock', 'approximate', None, None),
            ('short_prolongation', 'coarse', 'fine', 'approximate', None, -1)):
        entry = dict(name=name, coarse=coarse, fine=fine, mode=mode, limits=limits, drop_last_row=p_rows == -1,
                     coarse_mesh='gc', fine_mesh='gf')
        coarse_op, fine_op = operator_object(system(coarse)), operator_object(system(fine))
        P, _ = prolongation(mesh_object(meshes['gc']), mesh_object(meshes['gf']))
        if p_rows == -1:
            P = P[:-1]
        try:
            cf = splu(coarse_op.matrix.tocsc())
            if mode == 'exact':
                ff = splu(fine_op.matrix.tocsc())
                r = goal_oriented_estimate_exact(coarse_op, fine_op, P, cf, ff)
            else:
                kwargs = {} if limits is None else dict(residual_limit=unf(limits[0]), correction_limit=unf(limits[1]))
                r = goal_oriented_estimate(coarse_op, fine_op, P, cf, **kwargs)
            entry['expected'] = dict(
                J_coarse=c(r['J_coarse']), J_prolongated=c(r['J_prolongated']), correction=c(r['correction']),
                J_est=c(r['J_est']), admitted=r['admitted'], rejection_reasons=r['rejection_reasons'],
                relative_residual=f(r['relative_residual']), correction_ratio=f(r['correction_ratio']),
                s11_coarse=c(r['s11_coarse']), s11_prolongated=c(r['s11_prolongated']), s11_est=c(r['s11_est']),
                exact_adjoint=r['exact_adjoint'],
                provenance=dict(frequency_hz=f(r['provenance']['frequency_hz']),
                                dt_seconds=[f(x) for x in r['provenance']['dt_seconds']],
                                temporal_discretization_change=bool(r['provenance']['temporal_discretization_change']),
                                adjoint=r['provenance']['adjoint']))
            if name in ('exact', 'approximate', 'modal_exact'):
                entry['expected'].update(prolonged_state=[c(z) for z in r['prolonged_state']],
                                         fine_residual=[c(z) for z in r['fine_residual']],
                                         fine_adjoint=[c(z) for z in r['fine_adjoint']])
        except Exception as exc:  # noqa: BLE001
            entry.update(error(exc))
        cases.append(entry)
    return dict(bases=systems, variants=variants), cases


# --------------------------------------------------------------------------
# geometry_admissibility
# --------------------------------------------------------------------------

SCENES = {}


def lean(scene):
    """Only the keys the admissibility and provenance checks read."""
    return roundtrip({k: scene[k] for k in ('id', 'conductors', 'dielectrics', 'ports') if k in scene})


def resolve(value):
    """Expand {"$scene": name}, {"$conductors": name} and {"$port_bounds": name}."""
    if isinstance(value, dict):
        if set(value) == {'$scene'}:
            return deepcopy(SCENES[value['$scene']])
        if set(value) == {'$conductors'}:
            return deepcopy(SCENES[value['$conductors']]['conductors'])
        if set(value) == {'$port_bounds'}:
            return deepcopy(SCENES[value['$port_bounds']]['ports'][0]['sheet_bounds_m'])
        return {k: resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v) for v in value]
    return value


def run_check(name, args, kwargs=None):
    kwargs = kwargs or {}
    entry = dict(function=name, args=roundtrip(args), kwargs=roundtrip(kwargs))
    call_args = resolve(entry['args'])
    if name == 'check_self_intersection':
        call_args = [[[tuple(p) for p in ring] for ring in call_args[0]]]
    try:
        getattr(ga, name)(*call_args, **entry['kwargs'])
        entry['expected'] = {'ok': True}
    except Exception as exc:  # noqa: BLE001
        entry.update(error(exc))
    return entry


def scene_checks():
    patch = lean(create_patch_fixture()['scene'])
    wave = lean(create_waveguide_fixture()['scene'])
    dipole = lean(create_dipole_fixture('m')['scene'])
    SCENES.update(patch=patch, waveguide=wave, dipole=dipole)
    rings = [
        [[(0., 0.), (2., 2.), (0., 2.), (2., 0.)]],
        [[(0., 0.), (1., 0.), (1., 1.), (0., 1.)]],
        [[(0., 0.), (1., 0.), (1., 1.), (0., 1.), (0., 0.)]],
        [[(0., 0.), (1., 0.), (0., 0.)]],
        [[(0., 0.), (2., 0.), (1., 0.), (1., 1.)]],
        [[(0., 0.), (4., 0.), (4., 4.), (2., 0.), (0., 4.)]],
        [[(0., 0.), (1., 0.), (1., 1.)], [(0., 0.), (3., 3.), (3., 0.), (0., 3.)]],
        [[(1e-3, 2.5e-4), (3e-3, 2.5e-4), (3e-3, 1e-3), (2e-3, 2.5e-4), (1e-3, 1e-3)]],
    ]
    cases = [run_check('check_self_intersection', [r]) for r in rings]
    copper = [
        [{'id': 'line1', 'kind': 'sheet', 'bounds_m': [0.0, 0.0, 0.0, 0.001, 0.0, 0.0]}],
        {'$conductors': 'patch'}, {'$conductors': 'waveguide'},
        [{'id': 'neg', 'bounds_m': [0.001, 0.0, 0.0, 0.001, 0.0, 0.0]}],
        [{'id': 'short', 'bounds_m': [0.0, 0.001, 0.0, 0.001, 0.0]}],
        [{'bounds_m': [0, 0, 0, 1, 0, 0]}],
        [{'id': 'block', 'kind': 'solid', 'bounds_m': [0., 1e-3, 0., 1e-3, 0., 0.]}],
        [{'id': 'block', 'kind': 'solid', 'bounds_m': [0., 1e-3, 0., 1e-3, 0., 1e-4]}],
        [{'id': 'wire', 'kind': 'wire', 'bounds_m': [0., 1e-3, 0., 0., 0., 0.]}],
        [{'id': 'poly', 'outer_um': [[0, 0], [10, 0]], 'thickness_um': 1}],
        [{'id': 'poly', 'outer_um': [[0, 0], [10, 0], [5, 0]], 'thickness_um': 1}],
        [{'id': 'poly', 'outer_um': [[0, 0], [10, 0], [5, 5]], 'thickness_um': 0}],
        [{'id': 'poly', 'outer_um': [[0, 0], [10, 0], [5, 5]]}],
        [{'id': 'poly', 'outer_um': [[0, 0], [10, 0], [5, 5]], 'thickness_um': 35.0}],
        [{'id': 'nobounds', 'bounds_m': None}],
    ]
    cases += [run_check('check_zero_width_copper', [cs]) for cs in copper]
    far = deepcopy(patch)
    far['ports'][0]['sheet_bounds_m'] = [0.05, 0.06, 0.05, 0.06, 0.05, 0.05]
    far['ports'][0]['integration_line_m'] = [[0.055, 0.06, 0.05], [0.055, 0.05, 0.05]]
    half = deepcopy(patch)
    half['ports'][0]['integration_line_m'] = [[0.0, -0.0044, 0.0002], [0.0, -0.0044, 0.05]]
    missing = deepcopy(patch)
    missing['ports'][0]['negative_conductor_ids'] = []
    undeclared = deepcopy(patch)
    undeclared['ports'][0]['positive_conductor_ids'] = ['terminal', 'ghost']
    portless = deepcopy(patch)
    portless['ports'] = []
    no_line = deepcopy(far)
    del no_line['ports'][0]['integration_line_m']
    no_id = deepcopy(missing)
    del no_id['ports'][0]['id']
    same = deepcopy(patch)
    same['ports'][0]['positive_conductor_ids'] = ['ground']
    same['ports'][0]['negative_conductor_ids'] = ['ground']
    nets = deepcopy(patch)
    nets['conductors'].append({'id': 'overlay', 'kind': 'sheet', 'net_id': 'B',
                               'bounds_m': [-0.004, 0.004, -0.004, 0.004, -0.0001, 0.0001]})
    nets['conductors'].append({'id': 'block', 'kind': 'solid', 'net_id': 'A',
                               'bounds_m': [-0.001, 0.001, -0.001, 0.001, -0.0002, 0.0002]})
    same_net = deepcopy(nets)
    same_net['conductors'][-1]['net_id'] = 'B'
    spaced = deepcopy(patch)
    spaced['conductors'].append({'id': 'island', 'kind': 'sheet',
                                 'bounds_m': [0.002, 0.003, 0.002, 0.003, 0.0002, 0.0002]})
    netted = deepcopy(spaced)
    for cond in netted['conductors']:
        cond['net_id'] = 'n1'
    SCENES.update(far=far, half=half, missing=missing, undeclared=undeclared, portless=portless,
                  no_line=no_line, no_id=no_id, same=same, nets=nets, same_net=same_net, spaced=spaced,
                  netted=netted, copper_only={'conductors': copper[0]})
    for name in ('patch', 'waveguide', 'dipole', 'far', 'half', 'missing', 'undeclared', 'portless',
                 'no_line', 'no_id'):
        cases.append(run_check('check_disconnected_feed', [{'$scene': name}]))
    for name in ('patch', 'waveguide', 'dipole', 'same', 'nets', 'same_net'):
        cases.append(run_check('check_short_circuit', [{'$scene': name}]))
    for name, kwargs in (('patch', dict(min_width_m=0.0010, min_spacing_m=0.0001)),
                         ('patch', dict(min_width_m=0.0001)), ('patch', dict(min_spacing_m=0.0001)),
                         ('spaced', dict(min_spacing_m=0.002)), ('spaced', dict(min_spacing_m=0.0009)),
                         ('netted', dict(min_spacing_m=0.002)), ('waveguide', dict(min_width_m=1e-3)),
                         ('dipole', dict(min_width_m=1e-4, min_spacing_m=1e-3)), ('patch', dict(min_width_m=0.))):
        cases.append(run_check('check_minimum_width_spacing', [{'$scene': name}], kwargs))
    for name, kwargs in (('patch', {}), ('waveguide', {}), ('dipole', {}), ('patch', dict(min_width_m=1e-3)),
                         ('spaced', dict(min_spacing_m=0.002)), ('far', {}), ('same', {}), ('copper_only', {})):
        cases.append(run_check('validate_admissibility', [{'$scene': name}], kwargs))
    return cases


def compiled_mesh_record(case):
    mesh = compile_scene(case)
    loss = mesh.dielectric_loss
    return roundtrip(dict(axes=[np.asarray(a, dtype=float).tolist() for a in mesh.axes],
                          mass=mesh.mass.tolist(), pec=np.flatnonzero(mesh.pec).tolist(),
                          dielectric_loss=None if loss is None else
                          [[int(i), float(loss[i])] for i in np.flatnonzero(loss)],
                          dielectric_loss_len=None if loss is None else int(len(loss)),
                          port_indices=[int(i) for i in mesh.port_indices]))


def mesh_from_record(record, mutation=None):
    """A compiled-mesh namespace with a recorded mutation (mirrored in Rust)."""
    mutation = mutation or {}
    ne = len(record['mass'])
    pec = np.zeros(ne, dtype=np.uint8)
    pec[record['pec']] = 1
    mass = np.asarray(record['mass'], dtype=float).copy()
    loss = None
    if record['dielectric_loss'] is not None:
        loss = np.zeros(record['dielectric_loss_len'])
        for i, v in record['dielectric_loss']:
            loss[i] = v
    if 'mass_scale_at_pec' in mutation:
        mass[pec == 1] *= mutation['mass_scale_at_pec']
    if mutation.get('pec_zero'):
        pec[:] = 0
    if 'pec_value_two_at' in mutation:
        pec[mutation['pec_value_two_at']] = 2
    if mutation.get('loss_none'):
        loss = None
    if 'loss_at_first_pec' in mutation:
        loss = np.zeros(ne) if loss is None else loss
        loss[record['pec'][0]] = mutation['loss_at_first_pec']
    ports = record['port_indices'] if not mutation.get('ports_empty') else []
    return SimpleNamespace(axes=[np.asarray(a, dtype=float) for a in record['axes']], mass=mass, pec=pec,
                           dielectric_loss=loss, port_indices=np.asarray(ports, dtype=np.int64))


def mesh_checks():
    source = create_waveguide_fixture()
    meshes = {'waveguide': compiled_mesh_record(source)}
    name = 'waveguide'
    cases = []

    def add(function, args, mutation=None, **kwargs):
        entry = dict(function=function, mesh=name, mutation=mutation or {}, args=roundtrip(args),
                     kwargs=roundtrip(kwargs))
        m = mesh_from_record(meshes[name], entry['mutation'])
        args = resolve(entry['args'])
        try:
            if function == 'build_coefficient_provenance_map':
                prov, unmapped = ga.build_coefficient_provenance_map(args[0], m)
                entry['expected'] = dict(entries=[[k[0], k[1], v] for k, v in prov.items()], unmapped=unmapped)
            elif function == 'reverse_check_conductor_extents':
                entry['expected'] = encode_floats(ga.reverse_check_conductor_extents(m, args[0], **entry['kwargs']))
            elif function == 'reverse_check_dielectric_volume':
                entry['expected'] = encode_floats(ga.reverse_check_dielectric_volume(m, args[0], **entry['kwargs']))
            elif function == 'reverse_check_port_location':
                entry['expected'] = encode_floats(ga.reverse_check_port_location(m, args[0], **entry['kwargs']))
            elif function == 'verify_pec_constraints':
                entry['expected'] = encode_floats(ga.verify_pec_constraints(m))
        except Exception as exc:  # noqa: BLE001
            entry.update(error(exc))
        cases.append(entry)

    scene = SCENES['waveguide']
    stripped = deepcopy(scene)
    stripped['dielectrics'] = []
    trimmed = deepcopy(scene)
    trimmed['conductors'] = trimmed['conductors'][:1]
    SCENES.update(waveguide_no_dielectric=stripped, waveguide_one_wall=trimmed)
    add('build_coefficient_provenance_map', [{'$scene': 'waveguide'}])
    add('build_coefficient_provenance_map', [{'$scene': 'waveguide_no_dielectric'}])
    add('build_coefficient_provenance_map', [{'$scene': 'waveguide_one_wall'}])
    moved = deepcopy(scene['conductors'])
    moved[0]['bounds_m'][2] = -0.010
    moved[4]['bounds_m'][0] = 0.001
    add('reverse_check_conductor_extents', [{'$conductors': 'waveguide'}], tolerance_m=0.0)
    add('reverse_check_conductor_extents', [{'$conductors': 'waveguide'}])
    add('reverse_check_conductor_extents', [moved])
    add('reverse_check_conductor_extents', [moved], tolerance_m=1e-3)
    add('reverse_check_conductor_extents', [{'$conductors': 'waveguide'}], {'pec_zero': True}, tolerance_m=0.0)
    add('reverse_check_conductor_extents', [[]])
    add('reverse_check_conductor_extents', [[{'id': 7, 'bounds_m': [0, 0.003759, 0, 0, 0, 0.005]}]],
        tolerance_m=0.0)
    add('reverse_check_port_location', [{'$port_bounds': 'waveguide'}])
    add('reverse_check_port_location', [{'$port_bounds': 'waveguide'}], tolerance_m=0.0)
    shifted = [v + 2e-4 for v in scene['ports'][0]['sheet_bounds_m']]
    add('reverse_check_port_location', [shifted], tolerance_m=1e-4)
    add('reverse_check_port_location', [shifted], {'ports_empty': True})
    add('verify_pec_constraints', [])
    add('verify_pec_constraints', [], {'mass_scale_at_pec': 1e8})
    add('verify_pec_constraints', [], {'pec_value_two_at': meshes[name]['pec'][0]})
    add('verify_pec_constraints', [], {'pec_zero': True})
    add('verify_pec_constraints', [], {'pec_zero': True, 'loss_none': True})
    add('verify_pec_constraints', [], {'loss_at_first_pec': 0.25})
    a, b, length = 0.003759, 0.001880, 0.005000
    add('reverse_check_dielectric_volume', [a*b*length], relative_permittivity=2.1)
    add('reverse_check_dielectric_volume', [a*b*length*1.2], relative_permittivity=2.1)
    add('reverse_check_dielectric_volume', [a*b*length])
    add('reverse_check_dielectric_volume', [0.0], relative_permittivity=4.0)
    add('reverse_check_dielectric_volume', [1e-9], {'mass_scale_at_pec': 1e8}, relative_permittivity=2.1)
    return meshes, cases


def encode_floats(value):
    if isinstance(value, float):
        return f(value)
    if isinstance(value, dict):
        return {k: encode_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_floats(v) for v in value]
    if isinstance(value, (np.floating,)):
        return f(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# --------------------------------------------------------------------------
# antenna_native_mask
# --------------------------------------------------------------------------

class DeviceTensor:
    """Software stand-in for a resident CUDA tensor (host bytes only via cpu())."""
    is_cuda = True

    def __init__(self, array):
        self.device_bytes = np.array(array, copy=True)

    def is_contiguous(self):
        return True

    def detach(self):
        return self

    def cpu(self):
        return SimpleNamespace(numpy=self.device_bytes.copy)


def fixture_scene(grid):
    scene = json.loads(FREE_SPACE.read_text(encoding='utf-8'))
    if grid == 'nonuniform':
        axes = scene['mesh']['axes_m']
        axes['x'] = sorted(axes['x'] + [0.0055])
        axes['y'] = sorted(axes['y'] + [-0.0095, -0.0045])
        axes['z'] = sorted(axes['z'] + [0.0025])
    return scene


def sparse_bytes(array):
    return [[int(i), int(array[i])] for i in np.flatnonzero(array)]


def dense_bytes(pairs, n):
    out = np.zeros(n, dtype=np.uint8)
    for i, v in pairs:
        out[i] = v
    return out


def native_mask_section():
    bases = {}
    for grid in ('uniform', 'nonuniform'):
        for ids in (['left'], ['right'], ['left', 'right'], []):
            scene = fixture_scene(grid)
            case = {'scene': scene, 'candidate': {'id': 'trial', 'conductor_ids': list(ids)}}
            mesh = compile_scene(case)
            lowered = lower_scene(scene, enforce_worker_limits=False, port_convention='positive_to_negative',
                                  allow_finite_conductivity=True, allow_uniform_electric_port=True)
            expected = np.asarray(candidate_mask(lowered, case['candidate']), dtype=bool)
            name = f"{grid}:{'+'.join(ids) or 'none'}"
            bases[name] = roundtrip(dict(
                axes=[np.asarray(a, dtype=float).tolist() for a in mesh.axes], layout=mesh.layout.tolist(),
                ne=int(mesh.ne), pec=sparse_bytes(mesh.pec), design_edges=lowered['design_edges'],
                fixed_pec_edges=lowered['fixed_pec_edges'],
                source_edges=[int(i) for i in lowered['port']['source_edges']],
                expected=expected.tolist()))

    def table(base):
        layout = np.asarray(base['layout'])
        out = {}
        for t in range(base['ne']):
            cc = 2 if t >= layout[15] else (1 if t >= layout[14] else 0)
            d1, d2 = int(layout[5+3*cc]), int(layout[6+3*cc])
            local = t-int(layout[13+cc])
            g = [local//(d1*d2), local//d2 % d1, local % d2]
            g[(cc+1) % 3] += 1
            g[(cc+2) % 3] += 1
            out[(cc, *g)] = t
        return out

    cases = []

    def add(name, base_name, **override):
        base = bases[base_name]
        spec = dict(name=name, base=base_name)
        spec.update(override)
        spec = roundtrip(spec)
        declared = dict(axes=base['axes'], design_edges=base['design_edges'],
                        fixed_pec_edges=base['fixed_pec_edges'], source_edges=base['source_edges'],
                        expected=spec.get('expected', base['expected']),
                        candidate_id=spec.get('candidate_id', 'trial'))
        ne = base['ne']
        pec = dense_bytes(spec.get('pec', base['pec']), spec.get('pec_len', ne))
        layout = np.asarray(spec.get('mesh_layout', base['layout']), dtype=np.int32)
        buffer = spec.get('layout_buffer', base['layout'])
        mesh_axes = spec.get('mesh_axes', base['axes'])
        mesh = SimpleNamespace(axes=None if mesh_axes is None else [np.asarray(a, dtype=float) for a in mesh_axes],
                               layout=layout, ne=spec.get('mesh_ne', ne), pec=pec)
        device = spec.get('device', 'cpu')
        buffers = {}
        if buffer is not None:
            buffers['layout'] = np.asarray(buffer, dtype=np.int32)
        if not spec.get('pec_missing'):
            buffers['pec'] = pec
        ev = SimpleNamespace(device=device, executed_mode=spec.get('executed_mode', 'direct'), mesh=mesh,
                             ne=spec.get('evaluator_ne', ne), buffers=buffers,
                             response_policy=spec.get('response_policy'))
        if device == 'cuda':
            ev.buffers = {k: DeviceTensor(v) for k, v in buffers.items()}
            launch = spec.get('launch_layout', base['layout'])
            if launch is not None:
                ev.layout_param = (ctypes.c_int*len(launch))(*launch)
        if 'local' in spec:
            kinds = dense_bytes(spec['local']['e_kind'], spec['local'].get('len', ne))
            ev.local_cuda = {ev.executed_mode: {'e_kind': DeviceTensor(kinds)}}
            ev.local_indices = np.asarray(spec['local']['local_indices'], dtype=np.int64)
        ev.case = {'scene': fixture_scene(base_name.split(':')[0]),
                   'candidate': {'id': declared['candidate_id'], 'conductor_ids': []}}
        if spec.get('auxiliary_fixture'):
            ev.case['auxiliary_fixture'] = 'vacuum_pulse'
        exclusion = spec.get('copper_exclusion')
        original = (harp_antenna.compile_scene, harp_copper.install_surface_geometry, candidate_mask)
        try:
            # The declared lowering/expectation are recorded inputs; the Python
            # function recomputes them, so feed it the recorded expectation.
            import metaclaw_solvers.harp.antenna_native_mask as native
            native.candidate_mask = lambda lowered, candidate: declared['expected']
            if exclusion is not None:
                ev.copper_surface = object()
                ev.case['finite_conductor'] = {}
                harp_antenna.compile_scene = lambda case: SimpleNamespace(pec=dense_bytes(exclusion, ne))
                harp_copper.install_surface_geometry = lambda *args: None
            r = executed_native_mask(ev)
            # Edge lists are the declared lowering by construction; record them once per base.
            assert r['design_edges'] == base['design_edges'] and r['fixed_pec_edges'] == base['fixed_pec_edges']
            spec['expected_result'] = dict(schema=r['schema'], selected=r['selected'])
        except Exception as exc:  # noqa: BLE001
            spec.update(error(exc))
        finally:
            native.candidate_mask = original[2]
            harp_antenna.compile_scene, harp_copper.install_surface_geometry = original[0], original[1]
        cases.append(spec)

    for name in bases:
        add(f'ok:{name}', name)
    t_u = table(bases['uniform:left'])
    t_n = table(bases['nonuniform:left'])
    pristine = bases['uniform:left']['pec']

    def edited(base_pairs, on=(), off=()):
        d = dict((i, v) for i, v in base_pairs)
        for i in on:
            d[i] = 1
        for i in off:
            d.pop(i, None)
        return sorted([i, v] for i, v in d.items())

    add('extra_air_edge', 'uniform:left', pec=edited(pristine, on=[t_u[(2, 10, 5, 5)]]))
    add('extra_first_dof', 'uniform:left', pec=edited(pristine, on=[0]))
    add('extra_last_dof', 'uniform:left', pec=edited(pristine, on=[bases['uniform:left']['ne']-1]))
    add('source_clamped', 'uniform:left', pec=edited(pristine, on=[t_u[(0, 9, 9, 10)]]))
    add('unselected_design_on', 'uniform:left', pec=edited(pristine, on=[t_u[(0, 13, 9, 10)]]))
    add('selected_design_off', 'uniform:left', pec=edited(pristine, off=[t_u[(1, 6, 9, 10)]]))
    add('fixed_dropped', 'uniform:left', pec=edited(pristine, off=[t_u[(0, 12, 10, 10)]]))
    add('fixed_shared_dropped', 'uniform:left', pec=edited(pristine, off=[t_u[(1, 7, 9, 10)]]))
    add('right_installed_for_left', 'nonuniform:left', pec=bases['nonuniform:right']['pec'])
    np_pristine = bases['nonuniform:left']['pec']
    add('fixed_moved_to_air', 'nonuniform:left',
        pec=edited(np_pristine, on=[t_n[(2, 10, 5, 5)]], off=[t_n[(0, 12, 12, 10)]]))
    add('rolled', 'nonuniform:left', pec=[[(i+1) % bases['nonuniform:left']['ne'], v] for i, v in np_pristine])
    add('candidate_renamed', 'uniform:left', candidate_id='renamed')
    add('candidate_changed', 'uniform:left', expected=bases['uniform:right']['expected'], candidate_id='renamed')
    add('pec_value_two', 'uniform:left', pec=[[i, 2] for i, _ in pristine])
    add('pec_value_255', 'uniform:left', pec=[[i, 255] for i, _ in pristine])
    add('pec_short', 'uniform:left', pec_len=bases['uniform:left']['ne']-1)
    add('pec_long', 'uniform:left', pec_len=bases['uniform:left']['ne']+1)
    add('pec_missing', 'uniform:left', pec_missing=True)
    good = bases['nonuniform:left']['layout']
    transposed = list(good)
    transposed[5], transposed[6] = good[6], good[5]
    offset = list(good)
    offset[14] += 1
    reserved = list(good)
    reserved[3] = 1
    cells = list(good)
    cells[1] -= 1
    foreign = bases['uniform:left']['layout']
    for label, layout in (('short', good[:30]), ('transposed', transposed), ('offset', offset),
                          ('reserved', reserved), ('cells', cells), ('foreign', foreign)):
        add(f'mesh_layout_{label}', 'nonuniform:left', mesh_layout=layout)
        add(f'buffer_layout_{label}', 'nonuniform:left', layout_buffer=layout)
    add('buffer_layout_missing', 'nonuniform:left', layout_buffer=None)
    axes = bases['nonuniform:left']['axes']
    nudged = deepcopy(axes)
    nudged[1][5] = float(np.nextafter(nudged[1][5], np.inf))
    for label, bad in (('swapped', [axes[1], axes[0], axes[2]]), ('two', axes[:2]),
                       ('shortened', [axes[0], axes[1][:-1], axes[2]]), ('nudged', nudged)):
        add(f'axes_{label}', 'nonuniform:left', mesh_axes=bad)
    ne_n = bases['nonuniform:left']['ne']
    add('mesh_ne_plus', 'nonuniform:left', mesh_ne=ne_n+1)
    add('evaluator_ne_minus', 'nonuniform:left', evaluator_ne=ne_n-1)
    add('cuda_direct', 'uniform:right', device='cuda')
    add('cuda_launch_missing', 'uniform:right', device='cuda', launch_layout=None)
    for slot, delta in ((1, -1), (5, 1), (14, 1), (3, 1)):
        launch = list(bases['uniform:right']['layout'])
        launch[slot] += delta
        add(f'cuda_launch_slot{slot}', 'uniform:right', device='cuda', launch_layout=launch)
    add('cuda_launch_short', 'uniform:right', device='cuda', launch_layout=bases['uniform:right']['layout'][:30])
    add('cpu_hybrid', 'uniform:right', executed_mode='hybrid')
    for mode in ('hybrid', 'hybrid_response', None):
        add(f'cuda_local_{mode}', 'uniform:right', device='cuda', executed_mode=mode)
    add('device_cuda0', 'uniform:right', device='cuda:0')
    add('auxiliary', 'uniform:left', auxiliary_fixture=True)
    right = bases['uniform:right']
    local_indices = [5, 17, 99, 1000]
    kinds = sorted([[i, 1] for i, _ in right['pec']] + [[i, 2] for i in local_indices])
    add('cuda_local_policy_ok', 'uniform:right', device='cuda', executed_mode='hybrid_response',
        response_policy={'kind': 'fixed'}, local=dict(e_kind=kinds, local_indices=local_indices))
    add('cuda_local_policy_partition', 'uniform:right', device='cuda', executed_mode='hybrid_response',
        response_policy={'kind': 'fixed'}, local=dict(e_kind=kinds, local_indices=local_indices[:-1]))
    add('cuda_local_policy_kind3', 'uniform:right', device='cuda', executed_mode='hybrid_response',
        response_policy={'kind': 'fixed'}, local=dict(e_kind=kinds+[[7, 3]], local_indices=local_indices))
    add('cuda_local_policy_pec_mismatch', 'uniform:right', device='cuda', executed_mode='hybrid_response',
        response_policy={'kind': 'fixed'}, local=dict(e_kind=kinds[1:], local_indices=local_indices))
    interior = [t_u[(2, 10, 5, 5)], t_u[(2, 10, 6, 5)]]
    with_interior = edited(pristine, on=interior)
    add('copper_exclusion_ok', 'uniform:left', pec=with_interior, copper_exclusion=with_interior)
    add('copper_exclusion_differs', 'uniform:left', pec=with_interior, copper_exclusion=pristine)
    return bases, cases


# --------------------------------------------------------------------------
# memory_admission
# --------------------------------------------------------------------------

def expand(value):
    if isinstance(value, dict):
        if set(value) == {'__range__'}:
            return list(range(value['__range__']))
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value


def memory_section():
    def cuda_case(cells=(16, 16, 16), *, lanes=1, precision='float32'):
        case = cavity_case(cells=cells, steps=67)
        case['execution'] = dict(device='cuda', precision=precision, chunk_size=32)
        case['sources'] = [dict(electric_index=i, amplitude=1.) for i in range(lanes)]
        case['monitor_e_indices'] = []
        case['frequencies_hz'] = []
        return case

    def small_case():
        return dict(schema='metahz.harp-case/1', id='production-small',
                    mesh=dict(shape=[4, 3, 3], spacing_m=[.001]*3, boundary='periodic'),
                    dt_s=1e-13, steps=32, execution=dict(device='cpu', precision='float32'),
                    sources=[dict(electric_index=0, amplitude=1.)],
                    waveform=dict(kind='gaussian', center_s=8e-13, width_s=4e-13),
                    frequencies_hz=[1e9], monitor_e_indices=[0])

    cases = []

    read = ('execution', 'mesh', 'sources', 'monitor_e_indices', 'frequencies_hz', 'steps',
            'implicit_e_indices', 'initialization')

    def add(name, case, mode='direct', cuda_route='csr'):
        # Only the keys plan_case_memory reads are recorded.
        case = {k: v for k, v in case.items() if k in read}
        if isinstance(case.get('mesh'), dict):
            case['mesh'] = {k: v for k, v in case['mesh'].items() if k in ('shape', 'boundary')}
        entry = roundtrip(dict(name=name, case=case, mode=mode, cuda_route=cuda_route))
        try:
            entry['expected'] = encode_floats(plan_case_memory(expand(deepcopy(entry['case'])),
                                                               mode=entry['mode'], cuda_route=entry['cuda_route']))
        except Exception as exc:  # noqa: BLE001
            entry.update(error(exc))
            plan = getattr(exc, 'memory_plan', None)
            if plan is not None:
                entry['error']['memory_plan'] = encode_floats(plan)
        cases.append(entry)

    base = cuda_case()
    add('cuda_csr_default', base)
    add('cuda_stencil', base, cuda_route='stencil')
    requested = deepcopy(base)
    requested['execution']['cuda_kernel'] = 'stencil'
    add('cuda_kernel_requested_csr', requested)
    for boundary in ('pec', 'periodic'):
        for precision in ('float32', 'float64'):
            case = cuda_case((13, 11, 9), lanes=3, precision=precision)
            case['mesh']['boundary'] = boundary
            add(f'stencil_{boundary}_{precision}', case, cuda_route='stencil')
            if (boundary == 'pec') == (precision == 'float32'):
                add(f'csr_{boundary}_{precision}', case)
    monitored = cuda_case(lanes=2)
    monitored['monitor_e_indices'] = [0, 3, 7]
    monitored['frequencies_hz'] = [1e9, 2e9, 3e9, 4e9, 5e9]
    add('stencil_monitors', monitored, cuda_route='stencil')
    history = deepcopy(monitored)
    history['execution']['record_history'] = True
    add('stencil_history', history, cuda_route='stencil')
    eager = deepcopy(base)
    eager['execution']['cuda_graph'] = False
    add('stencil_eager', eager, cuda_route='stencil')
    single = deepcopy(base)
    single['execution'].update(cuda_graph=True, chunk_size=1)
    add('stencil_chunk_one', single, cuda_route='stencil')
    for label, change in (('cpu', dict(device='cpu')), ('complex128', dict(spectral_precision='complex128')),
                          ('chunk0', dict(chunk_size=0)), ('chunk_float', dict(chunk_size=32.0)),
                          ('chunk300', dict(chunk_size=300)), ('float16', dict(precision='float16'))):
        case = deepcopy(base)
        case['execution'].update(change)
        add(f'stencil_refused_{label}', case, cuda_route='stencil')
    add('route_automatic', base, cuda_route='automatic')
    add('stencil_hybrid', base, mode='hybrid', cuda_route='stencil')
    cpml = deepcopy(base)
    cpml['mesh']['boundary'] = 'cpml'
    add('stencil_cpml', cpml, cuda_route='stencil')
    plan = plan_case_memory(deepcopy(base), cuda_route='stencil')
    limited = deepcopy(base)
    limited['execution']['memory_limits'] = dict(device_bytes=plan['device_peak_bytes']-1)
    add('stencil_device_cap', limited, cuda_route='stencil')
    for cells in ((32, 32, 32), (64, 64, 64), (128, 128, 128)):
        add(f'stencil_grid_{cells[0]}', cuda_case(cells), cuda_route='stencil')
    add('csr_grid_128', cuda_case((128, 128, 128)))
    small = small_case()
    add('small_direct', small)
    add('small_adaptive', small, mode='adaptive')
    add('small_hybrid_response', small, mode='hybrid_response')
    json_case = deepcopy(small)
    json_case['execution']['output_format'] = 'json'
    add('small_adaptive_json', json_case, mode='adaptive')
    graphs = deepcopy(json_case)
    graphs['execution'].update(device='cuda', cuda_graph=True)
    add('small_cuda_graphs', graphs)
    host = deepcopy(graphs)
    host['execution']['memory_limits'] = {'host_bytes': 1}
    add('small_host_cap', host)
    floats = deepcopy(small)
    floats['execution']['memory_limits'] = {'host_bytes': 1e9, 'device_bytes': 2.5e9, 'storage_bytes': 10.5}
    add('small_float_limits', floats)
    big_limits = deepcopy(small)
    big_limits['execution']['memory_limits'] = {'host_bytes': 1e12, 'storage_bytes': 2**40}
    add('small_large_limits', big_limits)
    arrays = deepcopy(small)
    arrays['initialization'] = {'kind': 'arrays'}
    arrays['implicit_e_indices'] = [0, 1, 2, 5]
    arrays['sources'] = [dict(electric_indices=[0, 1, 2], amplitude=1.), dict(electric_index=3)]
    add('small_arrays_hybrid_response', arrays, mode='hybrid_response')
    for precision, spectral in (('float32', 'complex64'), ('float64', 'complex128')):
        case = small_case()
        case['mesh'].update(shape=[40, 40, 40], boundary='pec')
        case.update(monitor_e_indices={'__range__': 182520}, frequencies_hz={'__range__': 256},
                    sources=[dict(electric_index=i, amplitude=1.) for i in range(32)])
        case['execution'].update(precision=precision, spectral_precision=spectral)
        add(f'review_accumulator_{precision}', case)
    add('huge_grid', dict(mesh=dict(shape=[100000, 100000, 100000]), steps=2))
    add('unknown_mode', small, mode='implicit')
    missing = deepcopy(small)
    del missing['steps']
    add('missing_steps', missing)
    no_mesh = deepcopy(small)
    del no_mesh['mesh']
    add('missing_mesh', no_mesh)
    two = deepcopy(small)
    two['mesh']['shape'] = [4, 3]
    add('shape_two', two)
    four = deepcopy(small)
    four['mesh']['shape'] = [4, 3, 3, 1]
    add('shape_four', four)
    return cases


def main():
    meshes, prolong = prolongation_section()
    systems, goal = goal_section(meshes)
    write('discretization.json', dict(schema='metaclaw.harp-analysis-parity/1', gci=gci_cases(),
                                      resonance=resonance_cases(), meshes=meshes, prolongation=prolong,
                                      systems=systems, goal=goal))
    scene_cases = scene_checks()
    compiled, mesh_cases = mesh_checks()
    write('geometry.json', dict(schema='metaclaw.harp-analysis-parity/1', scenes=SCENES, scene=scene_cases,
                                meshes=compiled, mesh=mesh_cases))
    bases, native = native_mask_section()
    write('native_mask.json', dict(schema='metaclaw.harp-analysis-parity/1', bases=bases, cases=native))
    write('memory.json', dict(schema='metaclaw.harp-analysis-parity/1', cases=memory_section()))


if __name__ == '__main__':
    main()
