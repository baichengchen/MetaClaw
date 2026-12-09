"""Offline boundary to the Rust physical FP64 Direct cost probe."""
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import psutil

from .r6_native import build_example


def build_worker(repo):
    return build_example(repo, 'r6_cost_probe')


def run_level(executable, directory, case):
    shape = [len(case['scene']['mesh']['axes_m'][axis])-1 for axis in 'xyz']
    cells = int(np.prod(shape))
    steps = case['resource']['required_time_steps_per_forward']
    if cells > 300_000 or steps > 5000:
        raise MemoryError('Cost probe exceeds 300000 cells or 5000 steps; reduce declared duration/levels')
    frequencies = case['scene']['frequencies_hz']
    expected_e = sum(np.prod([n if a == component else n-1 for a, n in enumerate(shape)])
                     for component in range(3))
    expected_h = sum(np.prod([n+1 if a == component else n for a, n in enumerate(shape)])
                     for component in range(3))
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        output = Path(scratch)/'native'
        with (directory/'worker.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen([str(executable), str(directory/'case.json'), str(output)],
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as child:
                peak = 0
                initial = None
                while child.poll() is None:
                    try:
                        rss = psutil.Process(child.pid).memory_info().rss
                    except psutil.NoSuchProcess:
                        break
                    if initial is None:
                        initial = rss
                    peak = max(peak, rss)
                    time.sleep(.02)
                code = child.wait()
        if code:
            raise RuntimeError(f'Rust R6 cost probe exited {code}: '+(directory/'worker.log').read_text()[-4000:])
        receipt = json.loads((output/'result.json').read_text())
        if (receipt.get('schema') != 'metaclaw.r6.fp64-cost/1' or receipt['device'] != 'cpu'
                or receipt['completed_steps'] != steps or receipt['frequencies_hz'] != frequencies
                or receipt['electric_states'] != expected_e or receipt['magnetic_states'] != expected_h
                or receipt['complex_port_channels'] != ['voltage', 'current', 'source_voltage']
                or not np.isclose(receipt['dt_s'], case['resource']['dt_seconds'], rtol=2e-13, atol=0.)):
            raise ValueError('Rust R6 output differs from the authored field, terminal or clock roster')
        arrays = {name: np.fromfile(output/(name+'.f64'), dtype='<f8') for name in ('e', 'h')}
        # The retained cost-probe NPZ uses [frequency, voltage/current/source, real/imag].
        arrays['dft'] = np.fromfile(output/'dft.c128', dtype='<f8').reshape(len(frequencies), 3, 2)
        if (arrays['e'].size != expected_e or arrays['h'].size != expected_h
                or any(not np.isfinite(array).all() for array in arrays.values())):
            raise ValueError('Rust R6 returned incomplete or nonfinite FP64 fields')
        np.savez(directory/'fields-cost-only.npz', **arrays)
    ledger = dict(direct_dynamic_reserved_bytes=receipt['direct_dynamic_reserved_bytes'],
                  process_rss_initial_bytes=initial, process_peak_sampled_rss_bytes=peak,
                  scope='Native Rust child RSS; Direct dynamic buffers exclude borrowed immutable geometry.')
    (directory/'memory-ledger.json').write_text(json.dumps(ledger, indent=2)+'\n', encoding='utf-8')
    (directory/'rust-result.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    return dict(level=case['cost_probe']['level'], shape=shape, cells=cells,
                electric_states=receipt['electric_states'], magnetic_states=receipt['magnetic_states'],
                time_steps=steps, dt_s=receipt['dt_s'], duration_s=steps*receipt['dt_s'],
                preparation_seconds=receipt['preparation_seconds'], solve_seconds=receipt['solve_seconds'],
                cell_updates_per_second=cells*steps/receipt['solve_seconds'],
                direct_dynamic_reserved_bytes=ledger['direct_dynamic_reserved_bytes'],
                process_rss_initial_bytes=initial, process_peak_sampled_rss_bytes=peak,
                native_threads=receipt['native_threads'], finite_fields=True,
                field_norm=float(np.linalg.norm(arrays['e'])+np.linalg.norm(arrays['h'])),
                wall_seconds=time.perf_counter()-started)
