"""Export completed native flexible-antenna states as a portable desktop project."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import yaml_io
from .flexible_antenna_contract import PLAYBACK, RUN_ID, SCHEMA, validate_frame, validate_project, validate_solver_progress

FILE_SCHEMA = 'metaclaw.flexible-project-file/1'
MAX_FILE_BYTES = 128*1024**2


def _inventory(value):
    if (not isinstance(value, list) or not 1 <= len(value) <= 31
            or any(type(i) is not int or not 0 <= i <= 30 for i in value)
            or len(set(value)) != len(value)):
        raise ValueError('Invalid completed-state inventory')
    return sorted(value)


def _scale(actual, expected):
    return type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)


def validate_project_file(value):
    """Validate an inert portable result; this does not authenticate its origin.

    Interrupted bend exports may contain a subset of solved frames. Only a
    complete 31-state inventory can claim a completed Bend sequence.
    """
    if not isinstance(value, dict) or value.get('schema') != FILE_SCHEMA:
        raise ValueError('Unsupported flexible project file')
    project = validate_project(value.get('project'))
    if value.get('playback') != PLAYBACK or any(type(i) is not int for i in value['playback']):
        raise ValueError('Invalid bend playback sequence')
    job = value.get('job')
    if (not isinstance(job, dict) or job.get('project') != project
            or not isinstance(job.get('run_id'), str) or not RUN_ID.fullmatch(job['run_id'])
            or job.get('operation') not in ('flat', 'bends')
            or job.get('status') not in ('queued', 'running', 'success', 'error', 'cancelled')
            or not isinstance(job.get('phase'), str)):
        raise ValueError('Invalid saved numerical job')
    validate_project(job['project'])
    indices = _inventory(job.get('completed_states'))
    if job['operation'] == 'flat' and indices != [15]:
        raise ValueError('A flat solve must contain exactly the flat state')
    if job['phase'] == 'complete' and (job['status'] != 'success' or (job['operation'] == 'bends' and indices != list(range(31)))):
        raise ValueError('Completed job lacks its required solved states')
    current = job.get('current_state')
    if current is not None and (type(current) is not int or not 0 <= current <= 30):
        raise ValueError('Invalid current bend state')
    validate_solver_progress(job.get('solver_progress'), current)
    frames = value.get('frames')
    if not isinstance(frames, list) or not 1 <= len(frames) <= 31 or len(frames) != len(indices):
        raise ValueError('Saved file is missing completed frames')
    seen, solutions = set(), set()
    scale_e = scale_h = 0.
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError('Invalid saved numerical frame')
        index = frame.get('state_index')
        validate_frame(frame, project, index)
        if frame['run_id'] != job['run_id'] or index not in indices or index in seen or frame['solution_id'] in solutions:
            raise ValueError('Saved frame inventory or numerical lineage is inconsistent')
        seen.add(index)
        solutions.add(frame['solution_id'])
        scale_e = max(scale_e, frame['field_scale_v_per_m'])
        scale_h = max(scale_h, frame['field_scale_a_per_m'])
    if not _scale(job.get('field_scale_v_per_m'), scale_e) or not _scale(job.get('field_scale_a_per_m'), scale_h):
        raise ValueError('Sequence scales differ from its solved field maxima')
    if type(job.get('qualified')) is not bool or job['qualified'] != all(f['status'] == 'qualified' for f in frames):
        raise ValueError('Sequence qualification differs from its solved frames')
    display = value.get('display')
    if (not isinstance(display, dict) or type(display.get('position')) is not int or not 0 <= display['position'] <= 60
            or type(display.get('phase')) not in (int, float) or not math.isfinite(display['phase']) or not 0 <= display['phase'] <= 360
            or display.get('field') not in ('e', 'h')
            or any(type(display.get(key)) is not bool for key in ('instantaneous', 'showFields'))
            or ('showMesh' in display and type(display['showMesh']) is not bool)
            or ('showCurrents' in display and type(display['showCurrents']) is not bool)
            or ('currentLayer' in display and display['currentLayer'] not in ('conductor', 'electric', 'magnetic'))
            or PLAYBACK[display['position']] not in seen):
        raise ValueError('Invalid saved field display state')
    return value


def read_project_file(path: Path):
    return validate_project_file(yaml_io.read_yaml(path, max_bytes=MAX_FILE_BYTES))


def timing_summary(frames):
    """Summarize already-admitted timing without relabeling reconstruction as solve."""
    retained = [f for f in frames if 'retained_electromagnetic_solve' in f['diagnostics']]
    recovered = [f for f in frames if 'operator_recovery' in f['diagnostics']]
    return {'fresh_solve_seconds': sum(f['timings_s']['total'] for f in frames
                                     if not any(key in f['diagnostics'] for key in ('retained_electromagnetic_solve', 'operator_recovery'))),
            'retained_original_solve_seconds': sum(f['timings_s']['total'] for f in retained if 'operator_recovery' not in f['diagnostics']),
            'field_reconstruction_seconds': sum(f['timings_s']['field_reconstruction'] for f in retained),
            'recovered_operator_cumulative_seconds': sum(f['timings_s']['total'] for f in recovered),
            'recovered_operator_execution_seconds': sum(f['diagnostics']['operator_recovery']['recovery_execution_s'] for f in recovered),
            'recovered_operator_original_elapsed_seconds': sum(f['diagnostics']['operator_recovery']['producer_elapsed_to_complete_rows_s'] for f in recovered)}


def export_project(run_directory: Path, destination: Path):
    directory = Path(run_directory).resolve()
    sequence = yaml_io.read_yaml(directory / 'sequence.yaml')
    if not isinstance(sequence, dict) or sequence.get('schema') != SCHEMA or sequence.get('phase') != 'complete':
        raise ValueError('Export requires a completed saved numerical sequence')
    project = validate_project(sequence.get('project'))
    indices = _inventory(sequence.get('completed_states'))
    if indices not in ([15], list(range(31))):
        raise ValueError('Completed export needs the flat state or all 31 bends')
    if not isinstance(sequence.get('run_id'), str) or not RUN_ID.fullmatch(sequence['run_id']):
        raise ValueError('Invalid saved numerical run identity')
    if sequence.get('playback') != PLAYBACK:
        raise ValueError('Invalid saved bend playback sequence')
    frames = []
    for i in sorted(indices):
        frame = validate_frame(yaml_io.read_yaml(directory / f'frame-{i:02}.yaml', max_bytes=8*1024**2), project, i)
        if frame['run_id'] != sequence['run_id']:
            raise ValueError('The sequence contains a frame from another run')
        frames.append(frame)
    scale_e = max(f['field_scale_v_per_m'] for f in frames)
    scale_h = max(f['field_scale_a_per_m'] for f in frames)
    if not _scale(sequence.get('field_scale_v_per_m'), scale_e) or not _scale(sequence.get('field_scale_a_per_m'), scale_h):
        raise ValueError('Saved sequence scales differ from its solved field maxima')
    if type(sequence.get('qualified')) is not bool or sequence['qualified'] != all(f['status'] == 'qualified' for f in frames):
        raise ValueError('Saved sequence qualification differs from its solved frames')
    job = {'run_id': sequence['run_id'], 'project': project, 'status': 'success',
           'operation': 'bends' if len(frames) > 1 else 'flat', 'completed_states': sorted(indices),
           'current_state': None, 'phase': 'complete', 'field_scale_v_per_m': scale_e,
           'field_scale_a_per_m': scale_h, 'qualified': all(f['status'] == 'qualified' for f in frames)}
    bundle = {'schema': FILE_SCHEMA, 'project': project, 'job': job,
              'playback': PLAYBACK, 'display': {'position': 0, 'phase': 0, 'field': 'e',
              'instantaneous': False, 'showFields': True, 'showMesh': False}, 'frames': frames}
    validate_project_file(bundle)
    yaml_io.write_yaml(destination, bundle, max_bytes=MAX_FILE_BYTES)
    return {'path': str(destination), 'model': project['model'], 'solved_states': len(frames),
            'qualified': job['qualified'], **timing_summary(frames)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(yaml_io.dumps(export_project(args.run_dir, args.output)))


if __name__ == '__main__':
    main()
