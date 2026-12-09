"""Write Rust parity fixtures for the HARP adaptive tensor-mesh port.

Reference: python/metaclaw_solvers/harp/adaptive_mesh.py (read-only). Output:
rust/metaclaw-harp/tests/fixtures/adaptive_mesh/*.json, consumed by
rust/metaclaw-harp/tests/adaptive_mesh_parity.rs.

Run from the repository root:
    PYTHONPATH=python <metaclawsim python> rust/metaclaw-harp/tools/gen_adaptive_mesh_fixtures.py

Floats are written with repr (shortest round trip); non-finite floats as the
strings "inf", "-inf" and "nan"; complex values as [re, im]; sparse matrices
as CSR {shape, indptr, indices, data}.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
from scipy import sparse

# HARP-033: this generator reads the archived Python solver.
try:
    __import__('metaclaw_solvers.harp')
except ModuleNotFoundError as error:
    raise SystemExit(f'gen_adaptive_mesh_fixtures.py needs the archived Python HARP solver ({error}); '
                     'restore it as described in docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md') from error
from metaclaw_solvers.harp import adaptive_mesh as am

SCHEMA = 'metaclaw.harp-adaptive-mesh-parity/1'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'tests' / 'fixtures' / 'adaptive_mesh'


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def f(x):
    x = float(x)
    if math.isnan(x):
        return 'nan'
    if math.isinf(x):
        return 'inf' if x > 0 else '-inf'
    return x


def fl(values):
    return [f(v) for v in np.asarray(values, dtype=float).ravel()]


def c(z):
    z = complex(z)
    return [f(z.real), f(z.imag)]


def cl(values):
    return [c(z) for z in np.asarray(values, dtype=complex).ravel()]


def csr(matrix, complex_values=False):
    m = sparse.csr_matrix(matrix)
    m.sum_duplicates()
    m.sort_indices()
    data = cl(m.data) if complex_values else fl(m.data)
    return dict(shape=list(m.shape), indptr=m.indptr.tolist(), indices=m.indices.tolist(), data=data)


def spec_record(spec):
    return dict(anchors=fl(spec.anchors), rules=list(spec.rules), breaks=fl(spec.breaks),
                sizes=fl(spec.sizes), caps=fl(spec.caps))


def report_record(report):
    if report is None:
        return None
    out = {}
    for key, value in report.items():
        if key == 'unrepairable':
            out[key] = [dict(position_m=f(v['position_m']), ratio=f(v['ratio'])) for v in value]
        elif isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            out[key] = int(value)
        else:
            out[key] = f(value)
    return out


def error_of(callable_):
    try:
        callable_()
    except ValueError as exc:
        return str(exc)
    raise AssertionError('expected a ValueError')


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(schema=SCHEMA, rows=rows), separators=(',', ':'), allow_nan=False)
    (OUT / name).write_text(text + '\n', encoding='utf-8', newline='\n')
    print(f'{name}: {len(rows)} rows, {len(text)} bytes')
    return len(text)


# ---------------------------------------------------------------------------
# Axes
# ---------------------------------------------------------------------------

def axis_case(name, nodes, anchors, rules=None, soft=(), hard=(), *, ratio=am.RATIO_LIMIT,
              growth=am.GROWTH_FRACTION, max_repairs=200, refine=None, ratios=False):
    nodes = np.asarray(nodes, dtype=float)
    spec = am.axis_spec(nodes, anchors, rules)
    if soft:
        spec = am.with_targets(spec, soft)
    if hard:
        spec = am.with_targets(spec, hard, hard=True)
    row = dict(kind='graded', name=name, nodes=fl(nodes), anchors=fl(anchors),
               rules=None if rules is None else list(rules),
               soft=[fl(s) for s in soft], hard=[fl(s) for s in hard], ratio=f(ratio), growth=f(growth),
               max_repairs=max_repairs, spec=spec_record(spec))
    if refine is not None:
        base, spec, _ = am.graded_axis(spec, ratio=ratio, growth=growth, max_repairs=max_repairs)
        spec = am.refine_spec(spec, base, refine)
        row.update(refine=dict(base=fl(base), intervals=list(refine), spec=spec_record(spec)))
    out, final, report = am.graded_axis(spec, ratio=ratio, growth=growth, max_repairs=max_repairs)
    row.update(out=fl(out), final=spec_record(final), report=report_record(report))
    if len(out) <= 80:  # keeps the fixture budget; larger companions add no new branch
        row['companion'] = fl(am.companion_axis(final, out))
    if ratios:
        row['neighbour_ratios'] = fl(am.neighbour_ratios(out))
    return row


def axis_rows():
    rows = []
    for seed in range(3):  # the first three of the Python test's five seeds (fixture budget)
        rng = np.random.default_rng(seed)
        anchors = np.unique(np.r_[0., rng.uniform(0, 1, 8), 1.])
        nodes = np.unique(np.r_[anchors, np.linspace(0, 1, 21)])
        rows.append(axis_case(f'random_anchors_{seed}', nodes, anchors,
                              soft=[(.3, .35, .002), (.8, .81, .0005)]))
    nodes = np.r_[0., np.linspace(.1, 2.9, 29), 3.]
    rows.append(axis_case('frozen_uniform_odd', nodes, [.1, 1., 1.2, 2.9],
                          [am.FROZEN, am.GRADED, am.UNIFORM_ODD, am.GRADED, am.FROZEN],
                          soft=[(1., 1.2, .03), (1.2, 1.25, .01), (2.7, 2.8, .01)], ratios=True))
    rows.append(axis_case('unrepairable_large_frozen', [0., 1., 1.01, 2.], [1., 1.01],
                          [am.FROZEN, am.GRADED, am.FROZEN]))
    rows.append(axis_case('unrepairable_geometry_near_frozen', [0., 1., 1.5, 1.51, 3.], [1., 1.5, 1.51],
                          [am.FROZEN, am.GRADED, am.GRADED, am.GRADED]))
    rows.append(axis_case('local_refinement', np.linspace(0, 1, 101), np.linspace(0, 1, 11), refine=[55]))
    nodes = np.unique(np.r_[np.arange(0, 2.0001, .25), np.arange(1., 1.25001, .03125)])
    rows.append(axis_case('ratio_eight_hand_mesh', nodes, [0., 1., 1.25, 2.]))
    rows.append(axis_case('companion_rules', [0., 1., 1.1, 1.3, 1.6, 3.], [1., 1.3, 1.6],
                          [am.FROZEN, am.GRADED, am.UNIFORM_ODD, am.FROZEN]))
    rows.append(axis_case('uniform_rule_hard_cap', np.linspace(-.5, .5, 11), [-.2, .1],
                          [am.GRADED, am.UNIFORM, am.GRADED], soft=[(-.45, -.3, .013)], hard=[(.2, .4, .02)]))
    rows.append(axis_case('ratio_1p5_growth_1', np.linspace(0, 1, 11), [.5], soft=[(.48, .52, .001)],
                          ratio=1.5, growth=1.))
    rows.append(axis_case('ratio_1p2_growth_0p3_few_repairs', np.linspace(0, 2, 9), [.25, 1.75],
                          [am.FROZEN, am.GRADED, am.FROZEN], soft=[(1., 1.02, .0004)], ratio=1.2, growth=.3,
                          max_repairs=3))
    # HARP-like mesh: CPML cells frozen, port gap odd, a soft target near the gap.
    z = np.r_[-.006, -.005, -.0025, 0., .0002, .0025, .005, .006]
    rows.append(axis_case('harp_like_z', z, [-.005, 0., .0002, .005],
                          [am.FROZEN, am.GRADED, am.UNIFORM_ODD, am.GRADED, am.FROZEN],
                          hard=[(0., .0002, .0002/3)]))
    errors = [
        ('axis_spec', dict(nodes=[0., .5, 1.], anchors=[.3], rules=None),
         error_of(lambda: am.axis_spec([0., .5, 1.], [.3]))),
        ('axis_spec', dict(nodes=[0., .2, .5, 1.], anchors=[.5], rules=[am.FROZEN, am.GRADED]),
         error_of(lambda: am.axis_spec([0., .2, .5, 1.], [.5], [am.FROZEN, am.GRADED]))),
        ('axis_spec', dict(nodes=[0., .5, .4], anchors=[], rules=None),
         error_of(lambda: am.axis_spec([0., .5, .4], []))),
        ('axis_spec', dict(nodes=[0., .5, 1.], anchors=[.5], rules=[am.GRADED]),
         error_of(lambda: am.axis_spec([0., .5, 1.], [.5], [am.GRADED]))),
        ('with_targets', dict(nodes=[0., .5, 1.], anchors=[], rules=None, spans=[[.2, .2, .1]]),
         error_of(lambda: am.with_targets(am.axis_spec([0., .5, 1.]), [(.2, .2, .1)]))),
        ('with_targets', dict(nodes=[0., .5, 1.], anchors=[], rules=None, spans=[[.2, .4, -1.]]),
         error_of(lambda: am.with_targets(am.axis_spec([0., .5, 1.]), [(.2, .4, -1.)]))),
    ]
    for function, inputs, message in errors:
        inputs = dict(inputs, nodes=fl(inputs['nodes']), anchors=fl(inputs['anchors']))
        rows.append(dict(kind='error', function=function, inputs=inputs, message=message))
    return rows


# ---------------------------------------------------------------------------
# Work and marking
# ---------------------------------------------------------------------------

def work_record(w):
    out = dict(cells=int(w['cells']), steps_per_second=f(w['steps_per_second']), work=f(w['work']))
    if 'steps' in w:
        out['steps'] = int(w['steps'])
    return out


def mark_record(marked):
    return dict(marks=[[int(a), int(i)] for a, i in marked['marks']],
                specs=[spec_record(s) for s in marked['specs']], axes=[fl(a) for a in marked['axes']],
                reports=[report_record(r) for r in marked['reports']], eta_marked=f(marked['eta_marked']),
                eta_total=f(marked['eta_total']), work=f(marked['work']),
                predicted_work=f(marked['predicted_work']), trimmed=int(marked['trimmed']))


def mark_case(name, eta, specs, axes, **options):
    marked = am.mark(eta, specs, axes, **options)
    return dict(kind='mark', name=name, eta=[None if e is None else fl(e) for e in eta],
                specs=[spec_record(s) for s in specs], axes=[fl(a) for a in axes],
                options={k: (f(v) if isinstance(v, float) else v) for k, v in options.items()},
                expected=mark_record(marked))


def harp_eta():
    """Indicators of the auxiliary HARP case on all three axes (harmonic route)."""
    from metaclaw_solvers.harp.tests.test_antenna import auxiliary_case
    case = auxiliary_case()
    specs = am.harp_axis_specs(case)
    problem = am.HarpHarmonicProblem(case, [60e9])
    axes = [np.asarray(case['scene']['mesh']['axes_m'][k]) for k in 'xyz']
    system = problem.assemble(axes, 60e9)
    state, adjoint = am.direct_solutions(system)
    breaks = [s.anchors for s in specs]
    eta = []
    for a in range(3):
        fine_axes = list(axes)
        fine_axes[a] = am.companion_axis(specs[a], axes[a])
        fine = problem.assemble(fine_axes, 60e9)
        eta.append(am.directional_indicator(system, fine, state, adjoint, a, breaks=breaks)['eta'])
    return specs, axes, eta


def marking_rows():
    rows = []
    for name, axes, kw in (
            ('uniform', [np.linspace(0, 1, 11)]*3, {}),
            ('plane_added', [np.sort(np.r_[np.linspace(0, 1, 11), .05]), np.linspace(0, 1, 11),
                             np.linspace(0, 1, 11)], {}),
            ('graded_courant_duration', [np.r_[0., .1, .15, .3, 1.], np.linspace(-1e-3, 2e-3, 7),
                                         np.geomspace(1e-4, 1e-2, 9)],
             dict(courant=.7, speed_m_s=2.1e8, duration_s=3.3e-9))):
        rows.append(dict(kind='mesh_work', name=name, axes=[fl(a) for a in axes],
                         options={k: f(v) for k, v in kw.items()}, expected=work_record(am.mesh_work(axes, **kw))))
    x, _, _ = am.graded_axis(am.with_targets(am.axis_spec(np.linspace(0, 1, 11), [0., 1.]), [(.45, .55, .02)]))
    axes = [x, np.linspace(0, 1, 5), np.linspace(0, 1, 5)]
    specs = [am.axis_spec(a, [a[0], a[-1]]) for a in axes]
    fine, coarse = int(np.argmin(np.diff(x))), int(np.argmax(np.diff(x)))
    eta = np.zeros(len(x)-1)
    eta[[fine, coarse]] = 1.
    first = am.mark([eta, None, None], specs, axes, theta=.5)
    rows.append(mark_case('cheap_benefit_theta_half', [eta, None, None], specs, axes, theta=.5))
    rows.append(mark_case('cheap_benefit_theta_one', [eta, None, None], specs, axes, theta=1.))
    rows.append(mark_case('cell_budget_trim', [eta, None, None], specs, axes, theta=1.,
                          cell_budget=int(am.mesh_work(first['axes'])['cells'])))
    rows.append(mark_case('work_budget_exhausted', [eta, None, None], specs, axes, theta=1.,
                          work_budget=am.mesh_work(axes)['work']*.5))
    frozen = [am.axis_spec(x, x, [am.FROZEN]*(len(x)-1))]+specs[1:]
    rows.append(mark_case('frozen_nothing_markable', [np.ones(len(x)-1), None, None], frozen, axes))
    rng = np.random.default_rng(7)
    axes3 = [am.graded_axis(am.with_targets(am.axis_spec(np.linspace(0, 1, 11), [.3, .6]), [(.3, .32, .004)]))[0],
             np.linspace(0, .5, 6), am.graded_axis(am.axis_spec(np.r_[0., .1, .4, 1.], [.1, .4]))[0]]
    specs3 = [am.axis_spec(axes3[0], [.3, .6]), am.axis_spec(axes3[1], [.2]),
              am.axis_spec(axes3[2], [.1, .4], [am.GRADED, am.UNIFORM_ODD, am.GRADED])]
    eta3 = [rng.uniform(0, 1, len(a)-1)*(rng.uniform(0, 1, len(a)-1) > .3) for a in axes3]
    rows.append(mark_case('three_axes_random_eta', eta3, specs3, axes3, theta=.6))
    rows.append(mark_case('three_axes_max_candidates', eta3, specs3, axes3, theta=.9, max_candidates=2,
                          ratio=1.25, growth=.8))
    specs_h, axes_h, eta_h = harp_eta()
    rows.append(mark_case('harp_auxiliary_indicators', eta_h, specs_h, axes_h, theta=.5))
    return rows


def misc_rows():
    rows = []
    nodes = np.array([0., 1., 2., 4.])
    positions = np.array([.5, 1., 1., 3., 4., 0.])
    values = np.array([1., 2., 2j, 3., 5., 7.])
    rows.append(dict(kind='aggregate', positions=fl(positions), values=cl(values), nodes=fl(nodes),
                     expected=cl(am.aggregate_to_intervals(positions, values, nodes))))
    rng = np.random.default_rng(3)
    nodes = np.r_[-1e-3, np.sort(rng.uniform(-1e-3, 2e-3, 6)), 2e-3]
    positions = np.r_[rng.uniform(-1.2e-3, 2.2e-3, 40), nodes, nodes[2:5]]
    values = rng.normal(size=len(positions))
    rows.append(dict(kind='aggregate_real', positions=fl(positions), values=fl(values), nodes=fl(nodes),
                     expected=fl(am.aggregate_to_intervals(positions, values, nodes))))
    for s, e, a in ((.5, .005, True), (.5, .02, True), (.52, .005, True), (.505, .005, False)):
        rows.append(dict(kind='pass_converged', previous_s=f(s), estimate=f(e), admitted=a,
                         expected=bool(am.pass_converged(dict(frequencies={1.: dict(s=.5, error_estimate=e,
                                                                                     estimate_admitted=a)}),
                                                         dict(frequencies={1.: dict(s=s, error_estimate=.02,
                                                                                     estimate_admitted=True)}),
                                                         .01))))
    return rows


# ---------------------------------------------------------------------------
# Prolongation
# ---------------------------------------------------------------------------

class Mesh:
    def __init__(self, axes, mass, pec):
        self.axes, self.mass, self.pec = [np.asarray(a, dtype=float) for a in axes], mass, pec
        self.ne = len(mass)


def synthetic_mesh(axes, salt, pec_period=0):
    """Deterministic masses (1 + ((7 i + salt) mod 13)/13) 1e-12 and PEC edges
    i with (5 i + salt) mod pec_period == 0; the Rust test rebuilds both."""
    ne = len(am.edge_positions(axes))
    i = np.arange(ne)
    mass = (1.+((7*i+salt) % 13)/13.)*1e-12
    pec = (((5*i+salt) % pec_period) == 0).astype(np.uint8) if pec_period else np.zeros(ne, np.uint8)
    return Mesh(axes, mass, pec)


def mesh_ref(mesh, salt, pec_period):
    return dict(axes=[fl(a) for a in mesh.axes], salt=salt, pec_period=pec_period)


def prolongation_rows():
    rows = []
    axes = [np.r_[0., .3, .45, 1.], np.r_[-1., 0., 2.], np.r_[0., .1, .2, .5, .9]]
    rows.append(dict(kind='layout', axes=[fl(a) for a in axes], layout=[int(v) for v in am.native_layout(axes)],
                     positions=[fl(p) for p in am.edge_positions(axes)]))
    source = np.r_[.05, .2, .26, .5, .8, .95]
    target = np.r_[.0, .05, .1, .125, .2, .23, .26, .3, .45, .5, .7, .8, .9, .95, 1.]
    for order in (1, 3, 5):
        for walls in (None, (0., 1.)):
            for breaks in (None, np.r_[0., .26, .6, 1.]):
                if walls is None and breaks is None and order == 5:
                    continue
                m = am._lagrange(source, target, order, walls, breaks)
                rows.append(dict(kind='lagrange', source=fl(source), target=fl(target), order=order,
                                 walls=None if walls is None else fl(walls),
                                 breaks=None if breaks is None else fl(breaks), expected=csr(m)))
    coarse_axes = [np.r_[0., .2, .35, .6, 1.], np.r_[-.5, 0., .4, .5], np.r_[0., .3, .6, .9]]
    spec = [am.axis_spec(coarse_axes[0], [.35]), am.axis_spec(coarse_axes[1], [0.], [am.FROZEN, am.GRADED]),
            am.axis_spec(coarse_axes[2], [.3, .6], [am.GRADED, am.UNIFORM_ODD, am.GRADED])]
    small_axes = [np.r_[0., .35, .6, 1.], np.r_[-.5, 0., .5], np.r_[0., .3, .6, .9]]
    small_spec = [am.axis_spec(small_axes[0], [.35]), am.axis_spec(small_axes[1], [0.]), spec[2]]
    for name, axes_, specs_, refined, order, use_breaks in (
            ('x_cubic_breaks', coarse_axes, spec, (0,), 3, True), ('x_linear', coarse_axes, spec, (0,), 1, False),
            ('z_trisect_cubic', coarse_axes, spec, (2,), 3, True), ('y_cubic_breaks', coarse_axes, spec, (1,), 3, True),
            ('xyz_cubic_breaks', small_axes, small_spec, (0, 1, 2), 3, True),
            ('x_quintic', coarse_axes, spec, (0,), 5, False)):
        coarse = synthetic_mesh(axes_, 1, 9)
        fine_axes = [am.companion_axis(specs_[a], axes_[a]) if a in refined else axes_[a] for a in range(3)]
        fine = synthetic_mesh(fine_axes, 4, 6)
        breaks = [s.anchors for s in specs_] if use_breaks else None
        m = am.nested_prolongation(coarse, fine, order=order, breaks=breaks)
        rows.append(dict(kind='nested', name=name, order=order,
                         breaks=None if breaks is None else [fl(b) for b in breaks],
                         coarse=mesh_ref(coarse, 1, 9), fine=mesh_ref(fine, 4, 6), expected=csr(m)))
    coarse = synthetic_mesh(coarse_axes, 1, 9)
    bad = synthetic_mesh([np.r_[0., .5, 1.1], coarse_axes[1], coarse_axes[2]], 2, 0)
    rows.append(dict(kind='nested_error', order=3, coarse=mesh_ref(coarse, 1, 9), fine=mesh_ref(bad, 2, 0),
                     message=error_of(lambda: am.nested_prolongation(coarse, bad))))
    rows.append(dict(kind='nested_error', order=2, coarse=mesh_ref(coarse, 1, 9), fine=mesh_ref(coarse, 1, 9),
                     message=error_of(lambda: am.nested_prolongation(coarse, coarse, order=2))))
    return rows


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def system_record(system):
    mesh = system.mesh
    return dict(matrix=csr(system.matrix, True), rhs=cl(system.rhs), functional=cl(system.functional),
                lift=csr(system.lift), axes=[fl(a) for a in mesh.axes], mass=fl(mesh.mass),
                pec=np.asarray(mesh.pec, dtype=int).tolist(), s_scale=c(system.s_scale), s_offset=c(system.s_offset),
                denominator=None if system.denominator is None else cl(system.denominator),
                goal_offset=c(system.goal_offset))


def indicator_record(ind, vectors=False):
    out = dict(goal_change=c(ind['goal_change']), correction=c(ind['correction']),
               functional_change=c(ind['functional_change']), goal_prolonged=c(ind['goal_prolonged']),
               slab_change=cl(ind['slab_change']), eta=fl(ind['eta']), eta_absolute=fl(ind['eta_absolute']),
               relative_residual=f(ind['relative_residual']), correction_ratio=f(ind['correction_ratio']))
    if vectors:
        out.update(prolonged_state=cl(ind['prolonged_state']), weight=cl(ind['weight']), residual=cl(ind['residual']))
    return out


def canonical(system):
    """Sorted CSR operators, so the Python sparse products sum in the order the
    Rust CSR products use (residuals are cancellation-sensitive)."""
    for key in ('matrix', 'lift'):
        m = sparse.csr_matrix(getattr(system, key))
        m.sum_duplicates()
        m.sort_indices()
        setattr(system, key, m)
    return system


class _Mesh:
    def __init__(self, axes, mass, pec):
        self.axes, self.mass, self.pec, self.ne = axes, mass, pec, len(mass)


def reduced(system, keep_rule, extra, alpha=1.):
    """The same algebra on the non-PEC edges selected by ``keep_rule``, with the
    ratio goal f.x / (f.x + 50 alpha e.x)."""
    mesh = system.mesh
    positions = am.edge_positions(mesh.axes)
    layout = am.native_layout(mesh.axes)
    component = np.searchsorted(layout[13:16], np.arange(mesh.ne), side='right')-1
    pec = (~keep_rule(positions, component)).astype(np.uint8)
    free = np.flatnonzero(pec == 0)
    lift = sparse.coo_matrix((np.ones(len(free)), (free, np.arange(len(free)))), shape=(mesh.ne, len(free))).tocsr()
    matrix = (lift.T @ system.matrix @ lift).tocsr()
    rhs = lift.T @ system.rhs
    functional = lift.T @ system.functional
    denominator = functional+50*alpha*(lift.T @ extra(positions, component))
    return canonical(am.System(matrix, rhs, functional, lift, _Mesh(mesh.axes, mesh.mass, pec), s_scale=2.,
                               s_offset=-1., denominator=denominator))


def indicator_rows():
    rows = []
    control = am.LayeredGuideControl(nz=2)
    x = np.r_[0., .006, .012, .018, .024, .03]
    axes, specs = control.axes(x), control.specs(x)
    system = canonical(control.assemble(axes, control.frequencies[0]))
    state, adjoint = am.direct_solutions(system)
    breaks = [s.anchors for s in specs]
    fine_x = list(axes)
    fine_x[0] = am.companion_axis(specs[0], axes[0])
    fine_y = list(axes)
    fine_y[1] = np.linspace(0, control.height, 5)
    companion_x = canonical(control.assemble(fine_x, control.frequencies[0]))
    companion_y = canonical(control.assemble(fine_y, control.frequencies[0]))
    rows.append(dict(kind='system', name='control', system=system_record(system), state=cl(state),
                     adjoint=cl(adjoint)))
    rows.append(dict(kind='system', name='control_fine_x', system=system_record(companion_x)))
    rows.append(dict(kind='system', name='control_fine_y', system=system_record(companion_y)))
    for name, companion, axis, order, use_breaks in (
            ('control_x_cubic_breaks', 'control_fine_x', 0, 3, True),
            ('control_x_linear', 'control_fine_x', 0, 1, False),
            ('control_x_cubic_crossing', 'control_fine_x', 0, 3, False),
            ('control_y_uniform', 'control_fine_y', 1, 3, True)):
        fine = companion_x if companion == 'control_fine_x' else companion_y
        ind = am.directional_indicator(system, fine, state, adjoint, axis, order=order,
                                       breaks=breaks if use_breaks else None)
        rows.append(dict(kind='indicator', name=name, current='control', companion=companion, axis=axis,
                         order=order, breaks=[fl(b) for b in breaks] if use_breaks else None,
                         goal=c(system.goal(state)), expected=indicator_record(ind, name == 'control_x_cubic_breaks')))

    def keep(positions, component):
        return ~((component == 2) & (positions[:, 0] < .0045))

    def extra(positions, component):
        return np.where(component == 1, np.sin(1e3*positions[:, 0]), 0.)
    # Balance the denominator so that the ratio is near 1/2.3, as a matched
    # port's V/(V + 50 I) is near 1/2; a ratio near 1 would make the
    # linearized functional (n - R d)/D cancellation-dominated.
    probe = reduced(system, keep, extra)
    probe_state = am.direct_solutions(probe)[0]
    f_x = complex(probe.functional @ probe_state)
    e_x = complex((probe.denominator-probe.functional) @ probe_state)
    alpha = 1.3*f_x/e_x
    ratio_coarse = reduced(system, keep, extra, alpha)
    ratio_fine = reduced(companion_x, keep, extra, alpha)
    state, adjoint = am.direct_solutions(ratio_coarse)
    ind = am.directional_indicator(ratio_coarse, ratio_fine, state, adjoint, 0, order=3, breaks=breaks)
    point = ratio_coarse.linearization_point(state)
    rows.append(dict(kind='system', name='ratio', system=system_record(ratio_coarse), state=cl(state),
                     adjoint=cl(adjoint)))
    rows.append(dict(kind='system', name='ratio_fine_x', system=system_record(ratio_fine)))
    rows.append(dict(kind='indicator', name='ratio_goal_reduced_lift', current='ratio', companion='ratio_fine_x',
                     axis=0, order=3, breaks=[fl(b) for b in breaks],
                     goal=c(ratio_coarse.goal(state)), point=[c(point[0]), c(point[1])],
                     linearized_functional=cl(ratio_coarse.linearized(point).functional),
                     transfer=csr(am.transfer(ratio_coarse, ratio_fine, order=3, breaks=breaks)),
                     lift_weights=csr(am._lift_weights(ratio_fine.lift)), expected=indicator_record(ind, True)))
    return rows


# ---------------------------------------------------------------------------
# HARP antenna specs
# ---------------------------------------------------------------------------

def without_host_facts(case):
    """The fixture cases read live host memory and disk sizes into
    ``settings``; adaptive meshing never reads them, so they are dropped to
    keep the fixtures deterministic and free of host details."""
    for key in ('storage_bytes', 'host_memory_bytes'):
        case.get('settings', {}).pop(key, None)
    return case


def harp_rows():
    from metaclaw_solvers.harp.tests.test_antenna import auxiliary_case
    from metaclaw_solvers.harp.tests.test_distributed_edge_port import distributed_case
    rows = []
    case = without_host_facts(auxiliary_case())
    specs = am.harp_axis_specs(case)
    rows.append(dict(kind='harp_case', name='auxiliary', case=case))
    rows.append(dict(kind='harp_specs', name='auxiliary', case='auxiliary', port_gap_rule=am.UNIFORM_ODD,
                     extra_anchors=[[], [], []], expected=[spec_record(s) for s in specs]))
    extra = [[-.01], [], [.0052]]
    rows.append(dict(kind='harp_specs', name='auxiliary_uniform_gap_extra', case='auxiliary', port_gap_rule=am.UNIFORM,
                     extra_anchors=extra,
                     expected=[spec_record(s) for s in am.harp_axis_specs(case, port_gap_rule=am.UNIFORM,
                                                                          extra_anchors=extra)]))
    d = without_host_facts(distributed_case())
    z = d['scene']['mesh']['axes_m']['z']
    k = z.index(0)
    z[k+1:k+1] = [.0002/3, .0004/3]
    specs = am.harp_axis_specs(d)
    specs[2] = am.with_targets(specs[2], [(0., .0002, .0002/3)], hard=True)
    regenerated = [am.graded_axis(s) for s in specs]
    rows.append(dict(kind='harp_case', name='distributed_gap', case=d))
    rows.append(dict(kind='harp_specs', name='distributed_gap', case='distributed_gap', port_gap_rule=am.UNIFORM_ODD,
                     extra_anchors=[[], [], []], expected=[spec_record(s) for s in am.harp_axis_specs(d)],
                     hard_gap=[0., .0002, .0002/3], regenerated=[fl(g[0]) for g in regenerated],
                     regenerated_reports=[report_record(g[2]) for g in regenerated]))
    broken = deepcopy(case)
    broken['scene']['conductors'][-1]['bounds_m'][0] = -.0009
    rows.append(dict(kind='harp_specs_error', case='auxiliary', broken_conductor_x0=-.0009,
                     message=error_of(lambda: am.harp_axis_specs(broken))))
    cfl = am.HarpHarmonicProblem(case, [60e9], dt_policy='cfl')
    axes = [np.asarray(case['scene']['mesh']['axes_m'][k]) for k in 'xyz']
    axes[0] = am.companion_axis(am.harp_axis_specs(case)[0], axes[0])
    regenerated_case = cfl.case_for(axes)
    rows.append(dict(kind='harp_case_for', case='auxiliary', axes=[fl(a) for a in axes], courant=f(cfl.courant),
                     dt_seconds=f(regenerated_case['resource']['dt_seconds']),
                     axes_m={k: fl(v) for k, v in regenerated_case['scene']['mesh']['axes_m'].items()}))
    return rows


# ---------------------------------------------------------------------------
# Positive control: closed form and the adaptive driver end to end
# ---------------------------------------------------------------------------

THIN_LAYERS = ((0., .012, 1., 0.), (.012, .013, 40., 2.), (.013, .03, 1., 0.))


def pass_record(record):
    out = dict(index=record['index'], nodes=list(record['nodes']), cells=int(record['cells']),
               steps_per_second=f(record['steps_per_second']), work=f(record['work']),
               converged_pass=bool(record['converged_pass']), frequencies=[], marking=None)
    for frequency, entry in record['frequencies'].items():
        out['frequencies'].append(dict(
            frequency=f(frequency), s=c(entry['s']), error_estimate=f(entry['error_estimate']),
            estimate_admitted=bool(entry['estimate_admitted']), rejection_reasons=list(entry['rejection_reasons']),
            hindsight=None if 'hindsight' not in entry else [f(entry['hindsight']['observed']),
                                                              f(entry['hindsight']['predicted'])],
            axes=[dict(axis=a, delta_s=c(v['delta_s']), correction_ratio=f(v['correction_ratio']),
                       relative_residual=f(v['relative_residual']), cancellation=f(v['cancellation']))
                  for a, v in entry['axes'].items()]))
    if 'marking' in record:
        m = record['marking']
        out['marking'] = dict(marks=[[int(a), int(i)] for a, i in m['marks']], eta_marked=f(m['eta_marked']),
                              eta_total=f(m['eta_total']), work=f(m['work']), predicted_work=f(m['predicted_work']),
                              trimmed=int(m['trimmed']))
    return out


def adapt_case(name, control, x, options, verify_order):
    run = am.adapt(control, control.specs(x), **options)
    s_values = {f_: run.passes[-1]['frequencies'][f_]['s'] for f_ in control.frequencies}
    check = am.verify_by_uniform_refinement(control, run.specs, run.axes, s_values, tol=options['tol'],
                                            assumed_order=verify_order, active_axes=options['active_axes'])
    return dict(kind='adapt', name=name, layers=[fl(layer) for layer in control.layers], nz=control.nz,
                scale=f(control.scale), exact=c(control.exact()), x=fl(x),
                options={k: (list(v) if isinstance(v, tuple) else (f(v) if isinstance(v, float) else v))
                         for k, v in options.items()},
                status=run.status, passes=[pass_record(p) for p in run.passes],
                axes=[fl(a) for a in run.axes], specs=[spec_record(sp) for sp in run.specs],
                verification=dict(order=f(verify_order), nodes=list(check['nodes']), verified=bool(check['verified']),
                                  frequencies=[dict(frequency=f(k), s_fine=c(v['s_fine']), change=f(v['change']),
                                                    error_estimate=f(v['error_estimate']),
                                                    verified=bool(v['verified']))
                                               for k, v in check['frequencies'].items()]))


def control_rows():
    rows = []
    default = am.LayeredGuideControl()
    rows.append(dict(kind='exact', layers=[fl(layer) for layer in default.layers], nz=default.nz,
                     scale=f(default.scale), exact=c(default.exact())))
    thin = am.LayeredGuideControl(layers=THIN_LAYERS)
    # The Python test's thin-layer run: second-order extrapolation, x only.
    rows.append(adapt_case('thin_layer_tol_5e-3', thin, np.linspace(0, .03, 31),
                           dict(tol=5e-3, active_axes=(0,), consecutive=1, assumed_order=2., max_passes=10), 2.))
    # Driver defaults (theta 0.5, two consecutive passes, order 1), hindsight active.
    rows.append(adapt_case('default_layer_defaults', default, np.linspace(0, .03, 11),
                           dict(tol=2e-2, active_axes=(0,), max_passes=4), 1.))
    return rows


def main():
    total = 0
    total += write('axes.json', axis_rows())
    total += write('marking.json', marking_rows())
    total += write('misc.json', misc_rows())
    total += write('prolongation.json', prolongation_rows())
    total += write('indicator.json', indicator_rows())
    total += write('harp.json', harp_rows())
    total += write('control.json', control_rows())
    print(f'total {total} bytes')
    if total > 300_000:
        sys.exit('fixtures exceed the 300 KB budget')


if __name__ == '__main__':
    main()
