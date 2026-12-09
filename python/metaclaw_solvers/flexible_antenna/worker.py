"""Solve and atomically retain actual flexible-antenna mechanical states."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np
import psutil

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import (
    FRAME_SCHEMA, SCHEMA, SOLVE_ORDER, PLAYBACK, RUN_ID, curvature, validate_request, validate_frame, validate_solver_progress,
    validate_operator_recovery_timing,
)


def encoded(array, dtype='<f8'):
    a = np.ascontiguousarray(array, dtype=dtype)
    return {'dtype': dtype, 'shape': list(a.shape), 'data_base64': base64.b64encode(a.tobytes()).decode('ascii')}


def complex_array(array):
    a = np.asarray(array, dtype='<c16')
    return encoded(np.stack((a.real, a.imag), axis=-1))


def scalar(value):
    return [float(complex(value).real), float(complex(value).imag)]


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, complex):
        return scalar(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def observation_points(project):
    o = project['observation']
    x, z = np.meshgrid(np.linspace(*o['x_m'], o['count']), np.linspace(*o['z_m'], o['count']))
    return np.column_stack((x.ravel(), np.full(x.size, o['y_m']), z.ravel()))


def solve_frame(project, index, run_id, cancelled, progress=None):
    q = curvature(index)
    points = observation_points(project)
    start = time.perf_counter()
    if project['model'] == 'wire':
        from .wire import solve_wire
        result = solve_wire(q, points, cancelled=cancelled)
    else:
        from .surface import solve_surface
        from .surface_policy import SURFACE_NUMERICAL_POLICY_ID, surface_default_kwargs
        from .surface_validation import PROBES_M
        result = solve_surface(q, np.vstack((points, PROBES_M)), cancel=cancelled, progress=progress, **surface_default_kwargs())
        result.diagnostics['numerical_policy_id'] = SURFACE_NUMERICAL_POLICY_ID
    return pack_frame(project, index, run_id, result, fresh_started_at=start)


def surface_execution_timing(diag, fresh_started_at):
    """Select exact recovered cumulative work or the current fresh solve clock."""
    if 'operator_recovery' in diag:
        timing = {'total': diag.get('total_s')}
        validate_operator_recovery_timing(diag, 'printed', timing['total'])
        return timing
    if fresh_started_at is None:
        raise ValueError('Fresh surface packing requires its actual solve start time')
    return {'total': time.perf_counter() - fresh_started_at}


def pack_frame(project, index, run_id, result, *, fresh_started_at=None):
    """Encode one actual solved state, including retained-current reconstruction.

    Both paths share geometry, basis, port, fields and qualification admission.
    A retained source carries its original solve duration, never the time spent
    reconstructing another observation set in this process.
    """
    q = curvature(index)
    points = observation_points(project)
    reference_probes = None
    if project['model'] == 'wire':
        from .wire_qualification import bind_wire_qualification
        qualification = bind_wire_qualification(result)
        vertices, lines = result['nodes_m'], result['segments']
        geometry = {'kind': 'wire', 'vertices_m': encoded(vertices), 'segments': encoded(lines, '<i4'),
                    'radius_m': project['wire_radius_m']}
        currents = result['current_coefficients_a']
        basis = {'kind': 'continuous_piecewise_linear_axial_interior_nodes', 'kernel_id': result['kernel_id'],
                 'coefficient_count': len(currents), 'material_u_m': encoded(result['material_u_m']),
                 'source_weights': encoded(result['source_weights']), 'source_segments': encoded(result['source_segments'], '|u1'),
                 'current_units': 'A', 'charge_c_per_m': complex_array(result['segment_charge_c_per_m'])}
        e, h = result['e_v_per_m'], result['h_a_per_m']
        valid = result['valid']
        diag = result['diagnostics']
        diag['relative_residual'] = diag['actual_operator_relative_residual']
        port = {key: scalar(result[key]) for key in ('voltage_peak_v', 'current_peak_a', 'impedance_ohm', 's11')}
        port.update({key: result[key] for key in ('accepted_power_w', 'radiated_power_w')})
        timing = result['timings_s']
    else:
        from .surface_qualification import bind_surface_qualification
        from .surface_policy import compatible_surface_frame
        from .surface_validation import PROBES_M
        if not compatible_surface_frame({'diagnostics': result.diagnostics}):
            raise ValueError('Surface solution differs from the current numerical policy')
        if not np.array_equal(result.points_m, np.vstack((points, PROBES_M))):
            raise ValueError('Surface observations differ from the canonical plane and reference probes')
        mesh = result.mesh
        geometry = {'kind': 'laminate', 'vertices_m': encoded(mesh.vertices_m),
                    'triangles': encoded(mesh.triangles, '<i4'), 'regions': encoded(mesh.metal_region_ids, '<i4'),
                    'material_uv_m': encoded(mesh.material_uv_m), 'layer_offsets_m': encoded(mesh.layer_offsets_m),
                    'interface_ids': encoded(mesh.interface_ids, '<i4'), 'protected_face_mask': encoded(mesh.protected_face_mask, '|u1'),
                    'left_feed_vertex_ids': encoded(mesh.left_feed_vertex_ids, '<i4'),
                    'right_feed_vertex_ids': encoded(mesh.right_feed_vertex_ids, '<i4')}
        currents = np.concatenate((result.coefficients_c_a, result.coefficients_d_a, result.coefficients_m_v))
        qualification = bind_surface_qualification(result)
        basis = {'kind': 'contacted_conductor_electric_dielectric_electric_dielectric_magnetic_rwg',
                 'coefficient_count': len(currents), 'block_counts': [len(result.coefficients_c_a), len(result.coefficients_d_a), len(result.coefficients_m_v)],
                 'block_units': ['A', 'A', 'V'], 'formulation': result.diagnostics['formulation'],
                 'interface_coefficient_semantics': result.diagnostics.get('interface_coefficient_semantics'),
                 'basis_edges': encoded(result.basis.basis_edges, '<i4'),
                 'basis_triangles': encoded(result.basis.basis_triangles, '<i4'),
                 'conductor_basis_indices': encoded(result.conductor_basis_indices, '<i4'),
                 'source_face_mask': encoded(result.source_face_mask, '|u1')}
        e, h, valid = result.E_v_per_m[:len(points)], result.H_a_per_m[:len(points)], result.valid_mask[:len(points)]
        reference_probes = {'schema': 'metaclaw.flexible-surface-reference-probes/1',
                            'points_m': encoded(PROBES_M),
                            'e_v_per_m': complex_array(result.E_v_per_m[len(points):]),
                            'h_a_per_m': complex_array(result.H_a_per_m[len(points):]),
                            'valid': encoded(result.valid_mask[len(points):], '|u1')}
        diag = result.diagnostics
        diag['relative_residual'] = diag['true_scaled_relative_residual']
        port = {'voltage_peak_v': scalar(result.port_voltage_v), 'current_peak_a': scalar(result.port_current_a),
                'impedance_ohm': scalar(result.input_impedance_ohm), 's11': scalar(result.s11),
                'accepted_power_w': result.accepted_power_w, 'radiated_power_w': result.radiation_power_w}
        retained = diag.get('retained_electromagnetic_solve')
        if retained is not None:
            reconstruction = diag.get('retained_current_field_reconstruction', {})
            if (not isinstance(retained, dict) or not isinstance(reconstruction, dict)
                    or retained.get('currents_reused_without_interpolation') is not True
                    or reconstruction.get('fresh_electromagnetic_solve') is not False
                    or reconstruction.get('point_count') != len(points)+len(PROBES_M)):
                raise ValueError('Retained surface timing requires explicit current reconstruction provenance')
            total, reconstruction_s = retained.get('original_total_s'), reconstruction.get('elapsed_s')
            if any(type(value) not in (float, int) or not math.isfinite(value) or value <= 0
                   for value in (total, reconstruction_s)):
                raise ValueError('Retained surface solve and field reconstruction durations must be finite and positive')
            timing = {'total': total, 'field_reconstruction': reconstruction_s}
        else:
            timing = surface_execution_timing(diag, fresh_started_at)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any() or not np.isfinite(e[valid]).all() or not np.isfinite(h[valid]).all():
        raise ValueError('The solver returned no usable finite E/H observations')
    # Invalid points remain excluded; encoded NaNs are never converted to fake zeros.
    magnitude = np.sqrt(np.sum(np.abs(e[valid])**2, axis=1) / 2)
    solution = uuid.uuid4().hex
    frame = {'schema': FRAME_SCHEMA, 'run_id': run_id, 'solution_id': solution,
             'geometry_solution_id': solution, 'field_solution_id': solution,
             'project': project, 'backend_id': project['backend_id'], 'model_id': project['model_id'],
             'state_index': index, 'curvature_m_inv': q,
             'evidence_kind': 'native_wire_em' if project['model'] == 'wire' else 'native_surface_em',
             'status': 'qualified' if qualification['qualified'] else 'computed', 'qualification': qualification,
             'geometry': geometry, 'current_basis': basis, 'currents': complex_array(currents),
             'e_v_per_m': complex_array(e), 'h_a_per_m': complex_array(h), 'valid': encoded(valid, '|u1'),
             'port': plain(port), 'diagnostics': plain(diag), 'timings_s': plain(timing),
             'field_scale_v_per_m': float(np.max(magnitude)),
             'field_scale_a_per_m': float(np.max(np.sqrt(np.sum(np.abs(h[valid])**2, axis=1) / 2))),
             'field_scale_policy': 'common_absolute_rms_maximum_across_all_solved_states',
             'created_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
             'host_peak_rss_bytes': psutil.Process().memory_info().peak_wset if hasattr(psutil.Process().memory_info(), 'peak_wset') else psutil.Process().memory_info().rss,
             'device': 'cpu', 'numerical_qualification': 'qualified_for_declared_profile_and_reference_probes' if qualification['qualified'] else 'pending_independent_and_discretization_evidence'}
    if reference_probes is not None:
        frame['reference_probes'] = reference_probes
    from .far_field import pack_far_field
    frame['far_field'], far_provenance = pack_far_field(frame, result)
    frame['diagnostics']['far_field_persistence'] = far_provenance
    validate_frame(frame, project, index)
    return frame


def progress_publisher(sequence, index, publish, *, clock=None):
    """Publish measured callbacks at stage changes and at most every five seconds."""
    clock = clock or time.monotonic
    last_time, previous = None, None
    def update(event):
        nonlocal last_time, previous
        progress = validate_solver_progress({**event, 'state_index': index}, index)
        now = clock()
        key = (progress['phase'], progress.get('region'))
        same_stage = previous is not None and key == (previous['phase'], previous.get('region'))
        if previous is not None and progress['elapsed_s'] < previous['elapsed_s']:
            raise ValueError('Solver progress elapsed time went backwards')
        completed = any(progress.get(c) == progress.get(t) and t in progress
                        for c, t in [('completed_test_triangles', 'total_test_triangles'),
                                     ('completed_row_groups', 'total_row_groups'), ('completed_iterations', 'maximum_iterations')])
        if same_stage and not completed and now-last_time < 5:
            return
        sequence['solver_progress'] = progress
        publish('solving', index)
        previous, last_time = progress, now
    return update


def write_sequence(path, sequence, *, clock=time.monotonic, sleep=time.sleep):
    """Atomically publish status despite brief Windows reader sharing conflicts.

    The previous complete publication survives every failed replace. Permanent
    denial still fails after one second; other filesystem failures are immediate.
    """
    deadline, delay = clock()+1., .005
    while True:
        try:
            return yaml_io.write_yaml(path, sequence, overwrite=True)
        except PermissionError as exc:
            remaining = deadline-clock()
            if os.name != 'nt' or getattr(exc, 'winerror', None) not in (5, 32, 33) or remaining <= 0:
                raise
            sleep(min(delay, remaining))
            delay = min(.05, 2*delay)


def run(directory):
    """Bind printed scratch storage to this exact job, overriding inherited paths."""
    directory = Path(directory).resolve()
    request = yaml_io.read_yaml(directory/'request.yaml')
    if request.get('project', {}).get('model') != 'printed':
        return _run(directory)
    run_id = request.get('run_id')
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError('Invalid scratch job run identity')
    from metaclaw_core.owned_scratch import checked_root, TOKEN
    root = checked_root(directory/'operator-spool', create=True)
    names = ('METACLAW_SURFACE_SPOOL_ROOT', 'METACLAW_SURFACE_SPOOL_JOB_ID', 'METACLAW_SURFACE_SPOOL_OWNER_TOKEN')
    previous = {name: os.environ.get(name) for name in names}
    token = previous[names[2]] if previous[names[1]] == run_id else uuid.uuid4().hex
    if not isinstance(token, str) or not TOKEN.fullmatch(token):
        raise ValueError('Invalid inherited spool owner token for this job')
    os.environ.update(dict(zip(names, (str(root), run_id, token))))
    try:
        return _run(directory)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run(directory):
    request = yaml_io.read_yaml(directory / 'request.yaml')
    run_id = request.pop('run_id')
    request = validate_request(request)
    project = request['project']
    cancelled = lambda: (directory / 'cancel.requested').exists()
    completed, scale, h_scale = [], 0., 0.
    sequence = {'schema': SCHEMA, 'run_id': run_id, 'project': project, 'completed_states': completed,
                'playback': PLAYBACK, 'qualified': False, 'field_scale_v_per_m': scale}
    def record(phase, index=None):
        if phase != 'solving':
            sequence.pop('solver_progress', None)
        sequence.update(phase=phase, current_state=index, field_scale_v_per_m=scale, field_scale_a_per_m=h_scale)
        write_sequence(directory / 'sequence.yaml', sequence)
    order = SOLVE_ORDER if request['operation'] == 'bends' else [15]
    for index in order:
        if cancelled():
            record('cancelled')
            return
        path = directory / f'frame-{index:02}.yaml'
        if path.exists():
            frame = validate_frame(yaml_io.read_yaml(path, max_bytes=8*1024**2), project, index)
            if frame['run_id'] != run_id:
                raise ValueError('Retained frame belongs to another run')
            if project['model'] == 'printed':
                from .surface_policy import compatible_surface_frame
                if not compatible_surface_frame(frame):
                    raise ValueError('Retained printed frame uses an incompatible numerical policy; start a new run')
        else:
            record('solving', index)
            print(f'Solving {project["model"]} state {index}, q={curvature(index):.12g}', flush=True)
            frame = solve_frame(project, index, run_id, cancelled,
                                progress_publisher(sequence, index, record))
            if cancelled():
                record('cancelled')
                return
            if project['model'] == 'printed':
                from .surface_policy import compatible_surface_frame
                if not compatible_surface_frame(frame):
                    raise ValueError('Computed printed frame differs from the current numerical policy')
            yaml_io.write_yaml(path, frame, max_bytes=8*1024**2)
        completed.append(index)
        sequence['qualified'] = bool(frame['status'] == 'qualified' and sequence.get('all_saved_states_qualified', True))
        sequence['all_saved_states_qualified'] = sequence['qualified']
        scale = max(scale, frame['field_scale_v_per_m'])
        h_scale = max(h_scale, frame.get('field_scale_a_per_m', 0.))
        record('frame_saved', index)
    record('complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    run(args.run_dir.resolve())


if __name__ == '__main__':
    main()
