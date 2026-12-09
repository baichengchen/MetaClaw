"""FP64 physics parity fixture for rust/metaclaw-harp/src/float64/executor.rs (HARP-033).

Runs the frozen Python HARP Evaluator with precision='float64' on the CPU (the
production native loop antenna_cpu.cpp compiled with REAL=double) on a small
copper coupon with surface-admittance copper, and writes one compact JSON file
rust/metaclaw-harp/tests/fixtures/float64_physics/coupon.json with three cases:

- rank_one: legacy rank-one terminal + surface copper + closed power monitor;
- uniform: uniform tangential electric mode (+ zero constraints if any)
  + surface copper + closed power monitor;
- distributed: distributed_edges terminal + surface copper (Python refuses
  power outputs with this terminal).

Each case starts from a deterministic integer-formula E, H and copper state
(reproduced exactly in Rust; no random generator state crosses languages),
advances STEPS native steps and records the native E, H, CPML histories
(sparse), port state, port DFT, history, copper state and monitor DFT.
Shared coefficient arrays are stored once and checked equal across cases.

Run from the repository root:
  PYTHONPATH=python <metaclawsim python> rust/metaclaw-harp/tools/gen_float64_physics_fixtures.py
Python sources are read-only inputs; nothing under python/ is modified. The
Evaluator geometry caches live under tmp/harp/float64-physics/<case> and are
reused across runs (the loaded placement DLL cannot be deleted in-process).
"""
from __future__ import annotations

import json
import os
import sys
from copy import deepcopy
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '1')
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'python'))
OUT = REPO / 'rust/metaclaw-harp/tests/fixtures/float64_physics'
NATIVE_CACHE = REPO / 'tmp/harp/antenna-native'
GEOMETRY_CACHE = REPO / 'tmp/harp/float64-physics'
LIMIT_BYTES = 2_000_000
STEPS = 8
PADS = (4, 3, 2, 1)

import numpy as np  # noqa: E402

# HARP-033: this generator reads the archived Python solver.
try:
    __import__('metaclaw_solvers.harp')
except ModuleNotFoundError as error:
    raise SystemExit(f'gen_float64_physics_fixtures.py needs the archived Python HARP solver ({error}); '
                     'restore it as described in docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md') from error
from metaclaw_solvers.harp.antenna import Evaluator  # noqa: E402
from metaclaw_solvers.harp.benchmarks.equal_accuracy_contract import coupon_scene  # noqa: E402
from metaclaw_solvers.antenna_evaluation.contract import compile_case  # noqa: E402
from metaclaw_solvers.antenna_evaluation.frequency_sweep import forward_scene  # noqa: E402
from metaclaw_solvers.harp.port_mode import UNIFORM_E  # noqa: E402


def floats(values):
    return [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def ints(values):
    return [int(v) for v in np.asarray(values).ravel()]


def sparse(values):
    a = np.asarray(values, dtype=np.float64).ravel()
    nz = np.flatnonzero(a)
    return {'length': int(a.size), 'indices': ints(nz), 'values': floats(a[nz])}


def initial(n, multiplier, modulus, scale):
    """Exact in IEEE binary64 in both NumPy and Rust: integer, shift, one product."""
    k = (np.arange(n, dtype=np.int64) * multiplier) % modulus - modulus // 2
    return k.astype(np.float64) * scale


def coupon_case(*, representation=None, power=True, steps=STEPS):
    """test_copper_native.small_case with a thinner padding and a chosen terminal."""
    scene = forward_scene(coupon_scene(), 60e9)
    anchors = {'x': [-.002, -.00105, -.00005, 0, .00005, .00105, .002],
               'y': [-.002, -.00015, 0, .00015, .002], 'z': [0, .0002, .000218]}
    for key, points in anchors.items():
        scene['mesh']['axes_m'][key] = ([points[0] - .001 * k for k in PADS] + points +
                                        [points[-1] + .001 * k for k in reversed(PADS)])
    scene['mesh']['pml_cells'] = 1
    values = {'duration_ns': .01, 'finite_conductor': {'method': 'surface_admittance', 'fit_order': 16}}
    if power:
        values['power_outputs'] = True
    request = {'scene': deepcopy(scene), 'candidate': None, 'settings': deepcopy(values)}
    case = compile_case(scene, None, values, solver='harp_v1', precision='float64')
    case['resource']['required_time_steps_per_forward'] = steps
    # As test_copper_native and gen_port_models: the terminal is declared on
    # the compiled case, after the scene contract's own representation check.
    # The raw request for the Rust scene compiler declares it on the scene.
    if representation is not None:
        case['scene']['ports'][0]['representation'] = representation
        request['scene']['ports'][0]['representation'] = representation
    return case, request


COMMON = ('widths', 'sh', 'ie', 'ca', 'cb', 'profiles')


def run_case(name, case, request):
    cache = GEOMETRY_CACHE / name
    cache.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(case, device='cpu', precision='float64', cache_dir=cache, native_cache_dir=NATIVE_CACHE)
    try:
        if ev.cpml_packed is not None or ev.copper_surface is None or ev.precision != 'float64':
            raise AssertionError('fixture requires dense CPML, surface copper and FP64')
        host, b = ev.host, ev.buffers
        if any(b[k].dtype != np.float64 for k in ('e', 'h', 'he', 'hh', 'skin_state')):
            raise AssertionError('FP64 field buffers required')
        ne, nh = ev.ne, ev.nh
        if b['he'].size != 2 * ne or b['hh'].size != 2 * nh:
            raise AssertionError('dense histories required')
        if np.any(host['pec']):
            raise AssertionError('fixture assumes no PEC edges (initial E formula ignores PEC)')
        e0 = initial(ne, 7919, 2001, 1e-6)
        h0 = initial(nh, 104729, 2003, 1e-9)
        q0 = initial(b['skin_state'].size, 15485863, 1999, 1e-12).reshape(b['skin_state'].shape)
        b['e'][:] = e0
        b['h'][:] = h0
        b['skin_state'][:] = q0
        terminal = ('distributed' if ev.distributed_port is not None
                    else 'uniform' if ev.port_mode is not None else 'rank_one')
        ids = np.asarray(host['indices'], dtype=np.int64)
        if terminal == 'rank_one':
            # Rust's FP64 initialize() binds state[0] to g^T e of the admitted old E.
            s = 0.
            for j, i in enumerate(ids):
                s += float(host['g'][j]) * float(e0[i])
            b['port'][0] = s
        for _ in range(ev.steps):
            ev.advance(1)
        record = {
            'terminal': terminal, 'steps': int(ev.steps), 'dt': float(ev.dt),
            'resistance': 50., 'layout_cells': ints(host['layout'][:3]),
            'pulse': floats(host['pulse']), 'frequencies': floats(ev.frequencies),
            'indices': ints(ids),
            'skin_indices': ints(host['skin_indices']), 'skin_alpha': floats(host['skin_alpha']),
            'skin_beta': floats(host['skin_beta']), 'skin_coupling': floats(host['skin_coupling']),
            'expected': {
                'e': floats(b['e']), 'h': floats(b['h']),
                'he': sparse(b['he']), 'hh': sparse(b['hh']),
                'port': floats(b['port']), 'dft': floats(b['dft']), 'history': floats(b['history']),
                'skin_state': floats(b['skin_state']),
            },
            # Raw (pre-compile_case) request for ScenePlan::from_request.
            'request': request, 'precision': case['precision'],
        }
        if terminal == 'rank_one':
            record['g'] = floats(host['g'])
        if terminal == 'uniform':
            record['port_mode_u'] = floats(host['port_mode_u'])
            record['port_mode_metric'] = float(ev.port_mode['metric'])
            record['port_zero_indices'] = ints(host['port_zero_indices'])
        if terminal == 'distributed':
            for key in ('port_edge_rate', 'port_edge_drive', 'port_edge_voltage', 'port_loop_weights'):
                record[key] = floats(host[key])
            record['port_loop_indices'] = ints(host['port_loop_indices'])
        if hasattr(ev, 'surface'):
            s = ev.surface
            record['monitor'] = {'indices': ints(s['indices']), 'magnetic': ints(s['magnetic']),
                                 'scales': floats(s['scales'])}
            record['expected']['monitor_dft'] = floats(s['dft'])
        common = {k: np.asarray(host[k], dtype=np.float64).copy() for k in COMMON}
        return record, common
    finally:
        ev.close()


def main():
    cases = [('rank_one', coupon_case()), ('uniform', coupon_case(representation=UNIFORM_E)),
             ('distributed', coupon_case(representation='distributed_edges', power=False))]
    records, shared = {}, None
    for name, case in cases:
        record, common = run_case(name, *case)
        if record['terminal'] != name:
            raise AssertionError(f'{name} compiled as {record["terminal"]}')
        if shared is None:
            shared = common
        elif any(not np.array_equal(shared[k], common[k]) for k in COMMON):
            raise AssertionError(f'{name} coefficients differ from the shared case')
        records[name] = record
        print(f'{name}: ne={len(record["expected"]["e"])} nh={len(record["expected"]["h"])} '
              f'copper={len(record["skin_indices"])}x{len(record["skin_alpha"])} '
              f'monitors={len(record.get("monitor", {}).get("indices", []))}')
    value = {
        'schema': 'metaclaw.harp.fp64-physics-oracle/1',
        'source': 'metaclaw_solvers.harp.antenna.Evaluator(device=cpu, precision=float64), native antenna_cpu.cpp REAL=double',
        'initial_state': {'e': [7919, 2001, 1e-6], 'h': [104729, 2003, 1e-9], 'skin_state': [15485863, 1999, 1e-12],
                          'formula': '((i*multiplier) % modulus - modulus // 2) * scale; zero CPML histories'},
        'common': {k: floats(v) for k, v in shared.items()},
        'pec_count': 0,
        'cases': records,
    }
    text = json.dumps(value, separators=(',', ':'), allow_nan=False)
    if len(text) > LIMIT_BYTES:
        raise RuntimeError(f'fixture is {len(text)} bytes, above {LIMIT_BYTES}')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'coupon.json').write_text(text + '\n', encoding='utf-8', newline='\n')
    print(f'coupon.json: {len(text)} bytes')


if __name__ == '__main__':
    main()
