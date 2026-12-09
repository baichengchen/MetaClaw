"""Portable result admission, using one actual 129² wire solve for mutations.

The malformed copies are parsing fixtures, never independent EM validation.
"""
import base64
from copy import deepcopy
import importlib.util
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import (
    PLAYBACK, SCHEMA, _validate_printed_geometry, default_project, validate_encoded_array,
    validate_frame, validate_project, validate_request,
)
from metaclaw_core.flexible_antenna_file import (
    export_project, read_project_file, validate_project_file,
)


@pytest.fixture(scope='module')
def native_run(tmp_path_factory):
    if any(importlib.util.find_spec(name) is None for name in ('numpy', 'scipy', 'psutil')):
        pytest.skip('Actual native fixture requires the configured solver runtime')
    directory = tmp_path_factory.mktemp('portable-native-wire')
    request = {'run_id': 'aabbcc001122', 'project': default_project('wire'), 'operation': 'flat'}
    yaml_io.write_yaml(directory/'request.yaml', request)
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    completed = subprocess.run([sys.executable, '-m', 'metaclaw_solvers.flexible_antenna.worker',
                                '--run-dir', str(directory)], env=environment,
                               capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stdout+completed.stderr
    frame = yaml_io.read_yaml(directory/'frame-15.yaml', max_bytes=8*1024**2)
    assert frame['evidence_kind'] == 'native_wire_em'
    assert frame['status'] == 'qualified'
    return directory, frame


@pytest.fixture(scope='module')
def portable(native_run, tmp_path_factory):
    path = tmp_path_factory.mktemp('portable-export')/'wire.yaml'
    report = export_project(native_run[0], path)
    return path, read_project_file(path), report


def set_path(value, path, replacement):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = replacement


def edit_array(encoded, value, index=0):
    fmt = {'<f8': '<d', '<i4': '<i', '|u1': '<B'}[encoded['dtype']]
    raw = bytearray(base64.b64decode(encoded['data_base64']))
    struct.pack_into(fmt, raw, index*struct.calcsize(fmt), value)
    encoded['data_base64'] = base64.b64encode(raw).decode('ascii')


@pytest.mark.parametrize('project', [None, [], {'model': []}, {'model': 'air'},
    dict(default_project('wire'), incident_power_w=True),
    dict(default_project('printed'), epsilon_r=math.nan),
    dict(default_project('wire'), unexpected='value')])
def test_fixed_project_rejects_malformed_or_changed_physics(project):
    with pytest.raises(ValueError):
        validate_project(project)


def test_valid_project_is_detached_and_requests_are_closed():
    project = default_project('wire')
    cloned = validate_project(project)
    cloned['observation']['count'] = 2
    assert project['observation']['count'] == 129
    with pytest.raises(ValueError):
        validate_request({'project': project, 'operation': 'flat', 'backend': 'override'})


@pytest.mark.parametrize('encoded', [None, {}, {'dtype': '<f8', 'shape': [True], 'data_base64': ''},
    {'dtype': '<f8', 'shape': [1], 'data_base64': '!invalid!'},
    {'dtype': '<f8', 'shape': [1], 'data_base64': 'AAAA'},
    {'dtype': '<f8', 'shape': [1], 'data_base64': 'A'*16}])
def test_encoded_array_rejects_malformed_and_wrong_byte_counts(encoded):
    with pytest.raises(ValueError):
        validate_encoded_array(encoded, dtype='<f8', shape=[1])


def test_encoded_array_bounds_apply_before_decoding():
    with pytest.raises(ValueError, match='limit'):
        validate_encoded_array({}, dtype='<f8', shape=[2_000_001])


@pytest.mark.parametrize('path,replacement', [
    (('geometry', 'radius_m'), .0005), (('current_basis', 'current_units'), 'mA'),
    (('current_basis', 'kernel_id'), 'line_singularity'), (('diagnostics',), None),
    (('geometry',), []), (('geometry', 'vertices_m', 'shape'), 9),
    (('current_basis',), []), (('port',), None), (('qualification',), []),
    (('qualification',), {'qualified': True}), (('qualification', 'state_index'), 14),
    (('qualification', 'independent_full_observation_grid_comparison'), True),
    (('qualification', 'state_convergence', 'E_relative'), .2),
    (('qualification', 'reference_maxima', 'H_relative'), math.nan),
    (('qualification', 'current_power_policy_id'), 'unknown'),
    (('qualification', 'current_power_evidence'), ''),
    (('qualification', 'independent_radiated_power_method'), 'input_minus_loss'),
    (('qualification', 'state_convergence', 'current_relative'), .02),
    (('qualification', 'reference_maxima', 'radiated_power_relative'), .02),
    (('qualification', 'field_current_coherence'), None),
    (('qualification', 'field_current_coherence', 'E_relative'), .001),
    (('qualification', 'field_current_coherence', 'observation_indices'), [[]]*16),
    (('qualification', 'field_current_coherence', 'independent_reference_comparison'), True),
    (('status',), 'computed'), (('state_index',), 15.), (('curvature_m_inv',), False),
    (('run_id',), 123456789012), (('numerical_source_run_id',), '../outside'),
    (('field_solution_id',), '0'*32), (('backend_id',), 'flex_surface_mom_v1'),
    (('project', 'incident_power_w'), True), (('field_scale_v_per_m',), 1.),
    (('field_scale_a_per_m',), math.inf), (('field_scale_policy',), 'per_frame_percentile'),
    (('port', 's11'), [.3, .4]), (('port', 'impedance_ohm'), [50., 0.]),
    (('port', 'accepted_power_w'), .1), (('timings_s', 'total'), math.nan),
    (('port', 'radiated_power_w'), 10.),
    (('diagnostics', 'relative_residual'), 1e-3),
])
def test_native_frame_rejects_incoherent_metadata(native_run, path, replacement):
    frame = deepcopy(native_run[1])
    set_path(frame, path, replacement)
    with pytest.raises(ValueError):
        validate_frame(frame, default_project('wire'), 15)


@pytest.mark.parametrize('path,value,index', [
    (('current_basis', 'material_u_m'), math.nan, 0),
    (('current_basis', 'material_u_m'), -.03, 0),
    (('current_basis', 'source_weights'), .1, 0),
    (('current_basis', 'source_segments'), 2, 0),
    (('current_basis', 'charge_c_per_m'), .01, 0),
    (('geometry', 'vertices_m'), -.02, 0), (('geometry', 'segments'), 116, 0),
    (('currents',), math.nan, 0), (('currents',), .7, 0),
    (('valid',), 2, 0), (('e_v_per_m',), math.inf, 0), (('h_a_per_m',), math.nan, 0),
])
def test_native_frame_rejects_corrupted_numerical_bindings(native_run, path, value, index):
    frame = deepcopy(native_run[1])
    target = frame
    for key in path:
        target = target[key]
    edit_array(target, value, index)
    with pytest.raises(ValueError):
        validate_frame(frame, frame['project'], 15)


def test_native_fields_and_currents_survive_portable_export_reopen(native_run, portable):
    path, reopened, report = portable
    original = native_run[1]
    assert path.is_file() and report['solved_states'] == 1
    assert report['fresh_solve_seconds'] == original['timings_s']['total']
    assert reopened['frames'][0] == original
    assert reopened['frames'][0]['e_v_per_m']['shape'] == [129**2, 3, 2]
    assert reopened['playback'] == PLAYBACK and len(PLAYBACK) == 61
    assert reopened['job']['field_scale_v_per_m'] == original['field_scale_v_per_m']
    assert reopened['job']['field_scale_a_per_m'] == original['field_scale_a_per_m']
    assert reopened['job']['qualified'] is True


@pytest.mark.parametrize('path,replacement', [
    (('frames',), []), (('frames',), [None]), (('job', 'run_id'), 'f'*12),
    (('job', 'completed_states'), [15,15]), (('job', 'completed_states'), [True]),
    (('job', 'completed_states'), [31]), (('job', 'completed_states'), [[15]]),
    (('job', 'field_scale_v_per_m'), 100.), (('job', 'field_scale_a_per_m'), 100.),
    (('job', 'qualified'), False), (('job', 'operation'), 'bends'),
    (('display', 'position'), 61), (('display', 'position'), 1),
    (('display', 'phase'), math.nan), (('display', 'instantaneous'), 1),
    (('playback',), [15]), (('project',), default_project('printed')),
])
def test_portable_import_rejects_incomplete_offmodel_and_malformed_data(portable, path, replacement):
    bundle = deepcopy(portable[1])
    set_path(bundle, path, replacement)
    with pytest.raises(ValueError):
        validate_project_file(bundle)


def test_partial_cancelled_bend_can_reopen_without_claiming_complete(portable):
    bundle = deepcopy(portable[1])
    bundle['job'].update(operation='bends', phase='cancelled', status='cancelled')
    assert validate_project_file(bundle)['job']['completed_states'] == [15]


@pytest.mark.parametrize('key,value', [('showCurrents', 1), ('showCurrents', None), ('currentLayer', 'total'), ('currentLayer', [])])
def test_saved_current_display_controls_are_bounded(portable, key, value):
    bundle = deepcopy(portable[1])
    bundle['display'].update(showCurrents=True, currentLayer='conductor')
    validate_project_file(bundle)
    bundle['display'][key] = value
    with pytest.raises(ValueError, match='display'):
        validate_project_file(bundle)


def test_metadata_only_wire_rebinding_preserves_actual_solution(portable, tmp_path):
    from metaclaw_solvers.flexible_antenna.wire_qualification_rebind import rebind_project_file
    path, original, _ = portable
    output = tmp_path/'rebound.yaml'
    report = rebind_project_file(path, output)
    assert report['fresh_electromagnetic_solves'] == 0
    assert all(report['exact_preservation_checks'].values())
    assert read_project_file(output)['frames'][0]['solution_id'] == original['frames'][0]['solution_id']
    with pytest.raises(ValueError, match='new output'):
        rebind_project_file(path, output)


def test_historical_wire_profile_remains_readable_with_its_original_scope(portable):
    bundle = deepcopy(portable[1])
    q = bundle['frames'][0]['qualification']
    q['profile_id'] = 'ideal_wire_v1-reduced_radius_axial_v1-20261005'
    q['scope'] = 'Historical S/Z/E/H comparison; current and independent power comparison not included.'
    for key in ('current_power_evidence', 'current_power_policy_id', 'independent_radiated_power_method'):
        q.pop(key)
    validate_project_file(bundle)


def test_file_byte_limit_and_inert_yaml_reader(tmp_path, monkeypatch):
    from metaclaw_core import flexible_antenna_file
    monkeypatch.setattr(flexible_antenna_file, 'MAX_FILE_BYTES', 256)
    path = tmp_path/'oversized.yaml'
    path.write_text('value: '+ 'x'*300)
    with pytest.raises(ValueError):
        read_project_file(path)
    path.write_text('!!python/object/apply:os.system [echo should-not-execute]')
    with pytest.raises(ValueError):
        read_project_file(path)


@pytest.mark.parametrize('change', [
    {'phase':'solving'}, {'completed_states':[0]}, {'completed_states':[15,16]},
    {'completed_states':[[15]]}, {'field_scale_v_per_m':1.},
    {'field_scale_a_per_m':1.}, {'qualified':False}, {'run_id':'b'*12},
])
def test_export_rejects_bad_sequence_before_writing(native_run, tmp_path, change):
    directory = tmp_path/'run'
    directory.mkdir()
    sequence = yaml_io.read_yaml(native_run[0]/'sequence.yaml')
    sequence.update(change)
    yaml_io.write_yaml(directory/'sequence.yaml', sequence)
    yaml_io.write_yaml(directory/'frame-15.yaml', native_run[1], max_bytes=8*1024**2)
    destination = tmp_path/'must-not-exist.yaml'
    with pytest.raises(ValueError):
        export_project(directory, destination)
    assert not destination.exists()


def test_export_preserves_existing_destination(native_run, tmp_path):
    destination = tmp_path/'existing.yaml'
    destination.write_text('keep: original\n')
    with pytest.raises(FileExistsError):
        export_project(native_run[0], destination)
    assert destination.read_text() == 'keep: original\n'


@pytest.fixture(scope='module')
def printed_metadata():
    pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    from metaclaw_solvers.flexible_antenna.surface import compile_surface
    from metaclaw_solvers.flexible_antenna.worker import encoded
    disc = compile_surface(40., .02)
    mesh, basis = disc.mesh, disc.basis
    geometry = {key: encoded(getattr(mesh, key), '|u1' if key == 'protected_face_mask' else '<i4' if key in ('interface_ids','left_feed_vertex_ids','right_feed_vertex_ids') else '<f8')
                for key in ('material_uv_m','layer_offsets_m','interface_ids','protected_face_mask','left_feed_vertex_ids','right_feed_vertex_ids')}
    geometry['regions'] = encoded(mesh.metal_region_ids, '<i4')
    current = {'basis_edges':encoded(basis.basis_edges,'<i4'), 'basis_triangles':encoded(basis.basis_triangles,'<i4'),
               'conductor_basis_indices':encoded(disc.conductor_basis_indices,'<i4'), 'source_face_mask':encoded(disc.source_face_mask,'|u1')}
    return geometry, current, mesh.vertices_m.tolist(), [tuple(v) for v in mesh.triangles.tolist()], [len(disc.conductor_basis_indices),basis.count,basis.count]


def test_printed_actual_compiled_mesh_binds_without_claiming_a_solve(printed_metadata):
    _validate_printed_geometry(*printed_metadata, 30)
    with pytest.raises(ValueError, match='vertices'):
        _validate_printed_geometry(*printed_metadata, 15)


def test_printed_interface_orientation_is_physical(printed_metadata):
    geometry, basis, coordinates, triangles, blocks = deepcopy(printed_metadata)
    triangles[0] = triangles[0][::-1]
    with pytest.raises(ValueError, match='normal'):
        _validate_printed_geometry(geometry,basis,coordinates,triangles,blocks,30)


@pytest.mark.parametrize('group,key,value', [('geometry','material_uv_m',math.nan),
    ('geometry','layer_offsets_m',.0005), ('geometry','interface_ids',8),
    ('geometry','regions',2), ('geometry','protected_face_mask',2),
    ('geometry','left_feed_vertex_ids',0), ('basis','basis_edges',100000),
    ('basis','basis_triangles',100000), ('basis','conductor_basis_indices',0),
    ('basis','source_face_mask',2)])
def test_printed_material_and_rwg_binding_rejects_tampering(printed_metadata, group, key, value):
    geometry, basis, coordinates, triangles, blocks = deepcopy(printed_metadata)
    edit_array((geometry if group == 'geometry' else basis)[key], value)
    with pytest.raises(ValueError):
        _validate_printed_geometry(geometry,basis,coordinates,triangles,blocks,30)
