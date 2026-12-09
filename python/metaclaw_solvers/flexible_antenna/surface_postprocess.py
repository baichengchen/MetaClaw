"""Build a native application frame from locally retained solved surface currents.

This is field reconstruction, not a new electromagnetic solve. No HTTP endpoint
or qualification override is exposed. The worker's common packer binds the
actual geometry, currents, work-conjugate port and reconstructed observations.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import (PLAYBACK, RUN_ID, SCHEMA, curvature, default_project,
                                                    validate_encoded_array, validate_frame, validate_project)
from metaclaw_core.flexible_antenna_file import (MAX_FILE_BYTES, export_project, read_project_file,
                                               validate_project_file)
from . import surface_policy
from .surface_io import load_surface_solution
from .surface_validation import PROBES_M
from .worker import observation_points, pack_frame


PRESERVED_FRAME_FIELDS = ('solution_id', 'run_id', 'geometry_solution_id', 'field_solution_id',
    'geometry', 'current_basis', 'currents', 'port', 'e_v_per_m', 'h_a_per_m', 'valid', 'reference_probes',
    'timings_s', 'field_scale_v_per_m', 'field_scale_a_per_m', 'host_peak_rss_bytes', 'created_at')


def _array(value, dtype, shape):
    raw = validate_encoded_array(value, dtype=dtype, shape=list(shape))
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def _complex(value, shape):
    values = _array(value, '<f8', (*shape, 2))
    return values[..., 0]+1j*values[..., 1]


def saved_surface_solution(frame):
    """Decode actual saved arrays against the current mesh, without solving EM."""
    from .surface import SurfaceSolution, compile_surface

    project, index = frame['project'], frame['state_index']
    validate_frame(frame, project, index)
    if project['model'] != 'printed' or not surface_policy.compatible_surface_frame(frame):
        raise ValueError('Saved surface frame differs from the current printed numerical policy')
    diag = frame['diagnostics']
    disc = compile_surface(curvature(index), diag['max_step_m'], mesh_policy=diag['mesh_policy'],
                           local_refinement=diag['local_refinement'])
    geometry, basis, mesh = frame['geometry'], frame['current_basis'], disc.mesh
    expected_geometry = {'vertices_m': (mesh.vertices_m, '<f8'), 'triangles': (mesh.triangles, '<i4'),
        'regions': (mesh.metal_region_ids, '<i4'), 'material_uv_m': (mesh.material_uv_m, '<f8'),
        'layer_offsets_m': (mesh.layer_offsets_m, '<f8'), 'interface_ids': (mesh.interface_ids, '<i4'),
        'protected_face_mask': (mesh.protected_face_mask, '|u1'),
        'left_feed_vertex_ids': (mesh.left_feed_vertex_ids, '<i4'),
        'right_feed_vertex_ids': (mesh.right_feed_vertex_ids, '<i4')}
    expected_basis = {'basis_edges': (disc.basis.basis_edges, '<i4'),
        'basis_triangles': (disc.basis.basis_triangles, '<i4'),
        'conductor_basis_indices': (disc.conductor_basis_indices, '<i4'),
        'source_face_mask': (disc.source_face_mask, '|u1')}
    for container, expectations in ((geometry, expected_geometry), (basis, expected_basis)):
        for key, (expected, dtype) in expectations.items():
            if not np.array_equal(_array(container[key], dtype, expected.shape), expected):
                raise ValueError('Saved geometry, basis or source differs from its declared surface mesh')
    counts = (len(disc.conductor_basis_indices), disc.basis.count, disc.basis.count)
    if basis['block_counts'] != list(counts):
        raise ValueError('Saved surface coefficient blocks differ from the declared basis')
    coefficients = _complex(frame['currents'], (sum(counts),))
    c, d, m = np.split(coefficients, [counts[0], counts[0]+counts[1]])
    probes = frame.get('reference_probes', {})
    if (probes.get('schema') != 'metaclaw.flexible-surface-reference-probes/1' or
            not np.array_equal(_array(probes.get('points_m'), '<f8', PROBES_M.shape), PROBES_M)):
        raise ValueError('Saved surface reference coordinates differ from the canonical probes')
    points = observation_points(project)
    e = np.vstack((_complex(frame['e_v_per_m'], points.shape), _complex(probes['e_v_per_m'], PROBES_M.shape)))
    h = np.vstack((_complex(frame['h_a_per_m'], points.shape), _complex(probes['h_a_per_m'], PROBES_M.shape)))
    valid = np.concatenate((_array(frame['valid'], '|u1', (len(points),)),
                            _array(probes['valid'], '|u1', (len(PROBES_M),))))
    if not np.isin(valid, [0, 1]).all():
        raise ValueError('Saved surface observation validity contains an invalid value')
    port = frame['port']
    return SurfaceSolution(mesh, disc.basis, disc.conductor_basis_indices, disc.source_face_mask,
        c, d, m, complex(*port['voltage_peak_v']), complex(*port['current_peak_a']),
        complex(*port['impedance_ohm']), complex(*port['s11']), port['accepted_power_w'],
        port['radiated_power_w'], e, h, valid.astype(bool), np.vstack((points, PROBES_M)), deepcopy(diag))


def _admit_receipt(receipt_path, project, index, run_id):
    project = validate_project(project)
    if project['model'] != 'printed':
        raise ValueError('Retained surface currents require the canonical printed project')
    if type(index) is not int or not 0 <= index <= 30:
        raise ValueError('A canonical bend state index from 0 through 30 is required')
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError('A canonical run ID is required')
    receipt_path = Path(receipt_path).resolve()
    if receipt_path.stat().st_size > 8*1024**2:
        raise ValueError('Surface receipt exceeds the bounded metadata size')
    record = json.loads(receipt_path.read_text(encoding='utf-8'))
    diagnostics = record.get('diagnostics') if isinstance(record, dict) else None
    if not isinstance(diagnostics, dict) or diagnostics.get('curvature_m_inv') != curvature(index):
        raise ValueError('Retained surface receipt belongs to a different bend state')
    # Earlier numerical campaigns did not stamp the dispatch ID. Bind it only
    # when every declared numerical setting matches the current policy exactly.
    recorded_id = diagnostics.get('numerical_policy_id')
    if recorded_id is not None and recorded_id != surface_policy.SURFACE_NUMERICAL_POLICY_ID:
        raise ValueError('Retained surface receipt has an incompatible numerical policy ID')
    bound = dict(diagnostics, numerical_policy_id=surface_policy.SURFACE_NUMERICAL_POLICY_ID)
    if not surface_policy.compatible_surface_frame({'diagnostics': bound}):
        raise ValueError('Retained surface receipt settings differ from the current numerical policy')
    return receipt_path, project


def reconstruct_surface_frame(receipt_path, project, index, run_id, *, cancelled=None, require_qualified=False):
    """Reconstruct canonical observations; a real retained profile controls status."""
    receipt_path, project = _admit_receipt(receipt_path, project, index, run_id)
    cancelled = cancelled or (lambda: False)
    if cancelled():
        raise InterruptedError('Surface field reconstruction cancelled')
    result = load_surface_solution(receipt_path, np.vstack((observation_points(project), PROBES_M)), cancel=cancelled)
    if cancelled():
        raise InterruptedError('Surface field reconstruction cancelled')
    # Recheck the loader's receipt/arrays result, so a changed input cannot be
    # admitted solely by the metadata preflight above.
    if result.diagnostics.get('curvature_m_inv') != curvature(index):
        raise ValueError('Loaded surface solution belongs to a different bend state')
    recorded_id = result.diagnostics.get('numerical_policy_id')
    if recorded_id is not None and recorded_id != surface_policy.SURFACE_NUMERICAL_POLICY_ID:
        raise ValueError('Loaded surface solution has an incompatible numerical policy ID')
    result.diagnostics['numerical_policy_id'] = surface_policy.SURFACE_NUMERICAL_POLICY_ID
    if not surface_policy.compatible_surface_frame({'diagnostics': result.diagnostics}):
        raise ValueError('Loaded surface solution settings differ from the current numerical policy')
    result.diagnostics['retained_electromagnetic_solve']['policy_settings_verified'] = True
    frame = pack_frame(project, index, run_id, result)
    if require_qualified and frame['status'] != 'qualified':
        raise ValueError('Retained surface currents have no passing scientific qualification profile for this state')
    return frame


def resume_surface_frame(frame_path, receipt_path, project, index, run_id, *, require_qualified=False):
    """Reuse one exact retained-current frame after bounded field/current checks."""
    from .surface_qualification import validate_surface_field_coherence

    receipt_path, project = _admit_receipt(receipt_path, project, index, run_id)
    frame = yaml_io.read_yaml(frame_path, max_bytes=8*1024**2)
    validate_frame(frame, project, index)
    if frame['run_id'] != run_id:
        raise ValueError('Saved surface frame belongs to a different run')
    result = saved_surface_solution(frame)
    retained = load_surface_solution(receipt_path)
    for key in ('coefficients_c_a', 'coefficients_d_a', 'coefficients_m_v'):
        if not np.array_equal(getattr(result, key), getattr(retained, key)):
            raise ValueError('Saved frame currents differ from the retained solve receipt')
    if not np.array_equal(result.basis.vertices_m, retained.basis.vertices_m):
        raise ValueError('Saved frame geometry differs from the retained solve receipt')
    for key in ('port_voltage_v', 'port_current_a', 'input_impedance_ohm', 's11', 'accepted_power_w', 'radiation_power_w'):
        if not np.isclose(getattr(result, key), getattr(retained, key), rtol=1e-12, atol=1e-14):
            raise ValueError('Saved frame port or power differs from the retained solve receipt')
    provenance = frame['diagnostics'].get('retained_electromagnetic_solve', {})
    original = retained.diagnostics['retained_electromagnetic_solve']
    if any(provenance.get(key) != value for key, value in original.items()):
        raise ValueError('Saved frame original-solve provenance differs from its receipt')
    validate_surface_field_coherence(result, result.diagnostics['quadrature_order'])
    from .far_field import augment_frame,validate_far_field_current_coherence
    if 'far_field' not in frame:
        frame=augment_frame(frame)
    else:
        validate_far_field_current_coherence(frame,result)
    if require_qualified and frame['status'] != 'qualified':
        raise ValueError('Saved surface frame still awaits scientific qualification')
    return frame


def assemble_surface_frames(directory, destination, run_id, *, require_qualified=False):
    """Join already completed field frames using the common portable exporter."""
    directory, destination = Path(directory), Path(destination)
    if destination.exists():
        raise ValueError('Assembly requires a new portable output filename')
    frames = [yaml_io.read_yaml(path, max_bytes=8*1024**2) for path in sorted(directory.glob('frame-??.yaml'))]
    indices = [frame.get('state_index') for frame in frames]
    if indices not in ([15], list(range(31))):
        raise ValueError('Assembly requires the actual flat frame or every one of the 31 states')
    project = default_project('printed')
    for frame in frames:
        validate_frame(frame, project, frame['state_index'])
        if frame['run_id'] != run_id or not surface_policy.compatible_surface_frame(frame):
            raise ValueError('Assembly cannot mix run identities or numerical policies')
    qualified = all(frame['status'] == 'qualified' for frame in frames)
    if require_qualified and not qualified:
        raise ValueError('Assembled surface states still await scientific qualification')
    sequence = {'schema': SCHEMA, 'run_id': run_id, 'project': project, 'phase': 'complete',
                'completed_states': indices, 'current_state': None, 'playback': PLAYBACK, 'qualified': qualified,
                'field_scale_v_per_m': max(frame['field_scale_v_per_m'] for frame in frames),
                'field_scale_a_per_m': max(frame['field_scale_a_per_m'] for frame in frames)}
    yaml_io.write_yaml(directory/'sequence.yaml', sequence, overwrite=True)
    return export_project(directory, destination)


def rebind_surface_frame(frame):
    """Update qualification only; retain every saved numerical array and timing."""
    from .surface_qualification import bind_surface_qualification

    result=saved_surface_solution(frame)
    if 'far_field' in frame:
        from .far_field import validate_far_field_current_coherence
        validate_far_field_current_coherence(frame,result)
    qualification = bind_surface_qualification(result)
    if not qualification['qualified']:
        raise ValueError('Saved surface state cannot bind to a passing profile: '+qualification['reason'])
    rebound = deepcopy(frame)
    rebound.update(qualification=qualification, status='qualified',
                   numerical_qualification='qualified_for_declared_profile_and_reference_probes')
    rebound['diagnostics']['qualification_rebinding'] = {
        'recorded_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'previous_profile_id': frame['qualification'].get('profile_id'), 'profile_id': qualification['profile_id'],
        'fresh_electromagnetic_solve': False, 'full_field_reconstruction': False,
        'saved_geometry_currents_ports_bound': True, 'saved_fields_unchanged': True, 'original_timing_preserved': True}
    validate_frame(rebound, rebound['project'], rebound['state_index'])
    return rebound


def rebind_surface_project(source, destination):
    """Rebind a pending portable sequence after its final scientific gates pass."""
    source, destination = Path(source), Path(destination)
    if destination.exists() or source.resolve() == destination.resolve():
        raise ValueError('Qualification rebinding requires a new output filename')
    original = read_project_file(source)
    rebound = dict(original, frames=[rebind_surface_frame(frame) for frame in original['frames']])
    rebound['job'] = dict(original['job'], qualified=True)
    validate_project_file(rebound)
    yaml_io.write_yaml(destination, rebound, max_bytes=MAX_FILE_BYTES)
    reopened = read_project_file(destination)
    checks = {key: all(a[key] == b[key] for a, b in zip(original['frames'], reopened['frames']))
              for key in PRESERVED_FRAME_FIELDS}
    checks['far_field'] = all(a.get('far_field') == b.get('far_field')
                              for a,b in zip(original['frames'],reopened['frames']))
    if not all(checks.values()):
        raise ValueError('Surface qualification-only rebinding changed saved numerical evidence')
    return {'schema': 'metaclaw.flexible-surface-qualification-rebinding/1',
            'recorded_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'source': str(source), 'destination': str(destination), 'run_id': reopened['job']['run_id'],
            'profile_id': reopened['frames'][0]['qualification']['profile_id'],
            'solved_state_count': len(reopened['frames']), 'playback_entries': len(reopened['playback']),
            'fresh_electromagnetic_solves': 0, 'full_field_reconstructions': 0,
            'exact_preservation_checks': checks, 'portable_reopen_passed': True,
            'scope': 'qualification metadata only; bounded current-derived probes/field spots; no installer or website delivery claim'}


def _persist_far_field_upgrade(output,original,frame):
    """Resume safely after a crash between historical backup and publication."""
    output=Path(output)
    backup=output.with_name(output.stem+'.before-far-field.yaml')
    if backup.exists():
        if yaml_io.read_yaml(backup,max_bytes=8*1024**2)!=original:
            raise ValueError('Prior far-field backup differs from the original frame')
    else:
        yaml_io.write_yaml(backup,original,max_bytes=8*1024**2)
    yaml_io.write_yaml(output,frame,overwrite=True,max_bytes=8*1024**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--receipt', type=Path)
    mode.add_argument('--assemble-directory', type=Path)
    mode.add_argument('--rebind-project', type=Path)
    parser.add_argument('--state-index', type=int)
    parser.add_argument('--run-id')
    parser.add_argument('--project', type=Path, help='Optional canonical printed project YAML; fixed printed project is the default')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-qualified', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Validate and reuse an exact existing frame without full reconstruction')
    args = parser.parse_args()
    if args.assemble_directory:
        if not args.run_id or args.resume or args.state_index is not None or args.project:
            parser.error('Assembly requires a run ID and accepts no frame-only options')
        print(yaml_io.dumps(assemble_surface_frames(args.assemble_directory, args.output, args.run_id,
                                                    require_qualified=args.require_qualified)))
        return
    if args.rebind_project:
        if args.resume or args.state_index is not None or args.run_id or args.project:
            parser.error('Rebinding consumes the saved project and accepts no frame-only options')
        print(yaml_io.dumps(rebind_surface_project(args.rebind_project, args.output)))
        return
    if args.state_index is None or not args.run_id:
        parser.error('Frame reconstruction requires its state index and run ID')
    if args.output.exists() and not args.resume:
        parser.error('Output already exists; choose a new frame path')
    project = yaml_io.read_yaml(args.project) if args.project else default_project('printed')
    if args.output.exists():
        original=yaml_io.read_yaml(args.output,max_bytes=8*1024**2)
        frame = resume_surface_frame(args.output, args.receipt, project, args.state_index, args.run_id,
                                     require_qualified=args.require_qualified)
        if 'far_field' not in original:
            _persist_far_field_upgrade(args.output,original,frame)
        print(f"Reused exact {frame['status']} retained-current frame {frame['state_index']}; no full field reconstruction or fresh solve")
        return
    frame = reconstruct_surface_frame(args.receipt, project, args.state_index, args.run_id,
                                      require_qualified=args.require_qualified)
    yaml_io.write_yaml(args.output, frame, max_bytes=8*1024**2)
    print(f"Saved {frame['status']} retained-current frame {frame['state_index']}; "
          f"original solve {frame['timings_s']['total']:.6g} s; "
          f"field reconstruction {frame['timings_s']['field_reconstruction']:.6g} s")


if __name__ == '__main__':
    main()
