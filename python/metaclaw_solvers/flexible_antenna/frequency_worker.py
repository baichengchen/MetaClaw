"""Owned durable port sweep; complete points survive cancel/runtime restart."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from metaclaw_core import flexible_antenna_sweep as contract, yaml_io
from metaclaw_core.flexible_antenna_contract import RUN_ID, validate_solver_progress
from .frequency_sweep import FrequencySweepRequest, run_frequency_sweep, validate_reusable_sample


def write(path, value, *, overwrite=False):
    """Same bounded Windows publication retry as fixed-frame status writes."""
    deadline = time.monotonic() + 1
    while True:
        try:
            return yaml_io.write_yaml(path, value, max_bytes=contract.MAX_BYTES, overwrite=overwrite)
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(.025)


def run(directory):
    directory = Path(directory).resolve()
    raw = yaml_io.read_yaml(directory / 'request.yaml', max_bytes=contract.MAX_BYTES)
    if not isinstance(raw, dict) or set(raw) != {'run_id', 'project', 'operation', 'state_index', 'frequencies_hz'}:
        raise ValueError('Invalid sweep worker request')
    run_id = raw['run_id']
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id) or directory.name != run_id or raw['operation'] != 'sweep':
        raise ValueError('Sweep worker directory/attempt mismatch')
    request = contract.request_from_job(raw)
    numerical_request = FrequencySweepRequest(request['project']['model'], request['state_index'], tuple(request['frequencies_hz']))
    cancelled = lambda: (directory / 'cancel.requested').exists()
    sequence = contract.initial_sequence(request, run_id)
    expected_files = {f'point-{index:02}.yaml' for index in range(len(request['frequencies_hz']))}
    if any(path.name not in expected_files or path.is_symlink() for path in directory.glob('point-*.yaml')):
        raise ValueError('Unexpected durable sweep point file')
    seen_gap = False
    for index in range(len(request['frequencies_hz'])):
        path = directory / f'point-{index:02}.yaml'
        if not path.is_file():
            seen_gap = True
            continue
        if seen_gap:
            raise ValueError('Saved sweep points are not a contiguous prefix')
        point = contract.validate_point(yaml_io.read_yaml(path, max_bytes=contract.MAX_BYTES), request, run_id, index)
        validate_reusable_sample(numerical_request, point['sample'])
        sequence['samples'].append(point['sample'])
        sequence['point_source_run_ids'].append(point['numerical_source_run_id'])

    last_time, last_phase = 0., None

    def publish(phase=None):
        if phase is not None:
            sequence['phase'] = phase
        sequence['summary'] = contract.summarize(sequence['samples'], len(request['frequencies_hz']))
        contract.validate_sequence(sequence, request, run_id)
        write(directory / 'sequence.yaml', sequence, overwrite=True)

    def emit(event):
        nonlocal last_time, last_phase
        kind = event['type']
        if kind == 'started':
            publish('queued')
        elif kind == 'sample_started':
            index = event['point_index']
            if type(index) is not int or index != len(sequence['samples']) or event['frequency_hz'] != request['frequencies_hz'][index]:
                raise ValueError('Solver started an unexpected frequency point')
            sequence.update(current_point_index=index, current_frequency_hz=event['frequency_hz'], solver_progress=None)
            last_phase = None
            publish('solving')
        elif kind == 'solver_progress':
            if event['point_index'] != sequence['current_point_index'] or event['frequency_hz'] != sequence['current_frequency_hz']:
                raise ValueError('Solver progress belongs to another frequency point')
            progress = validate_solver_progress({**event['progress'], 'state_index': request['state_index']}, request['state_index'])
            key = progress['phase'], progress.get('region')
            now = time.monotonic()
            if key != last_phase or now-last_time >= 1 or progress['phase'] == 'completed':
                sequence['solver_progress'] = progress
                publish('solving')
                last_time, last_phase = now, key
        elif kind == 'sample_completed':
            index = len(sequence['samples'])
            sample = contract.validate_sample(event['sample'], request, index)
            point = {'schema': contract.POINT_SCHEMA, 'run_id': run_id, 'request': request,
                     'numerical_source_run_id': run_id, 'sample': sample}
            contract.validate_point(point, request, run_id, index)
            # A durable point precedes status publication. Recovery discovers the
            # completed file even if the process ends between these two writes.
            write(directory / f'point-{index:02}.yaml', point)
            sequence['samples'].append(sample)
            sequence['point_source_run_ids'].append(run_id)
            sequence['solver_progress'] = None
            publish('solving')
        elif kind in ('completed', 'cancelled', 'failed'):
            sequence.update(solver_progress=None, current_point_index=None, current_frequency_hz=None)
            publish({'completed': 'complete', 'cancelled': 'cancelled', 'failed': 'error'}[kind])
        else:
            raise ValueError('Unknown sweep solver event')

    try:
        result = run_frequency_sweep(numerical_request, emit=emit, cancel=cancelled, completed_samples=sequence['samples'])
        if result['samples'] != sequence['samples']:
            raise ValueError('Solver result differs from its durable sweep points')
        return sequence
    except BaseException:
        sequence.update(solver_progress=None, current_point_index=None, current_frequency_hz=None)
        publish('cancelled' if cancelled() else 'error')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    run(parser.parse_args().run_dir)


if __name__ == '__main__':
    main()
