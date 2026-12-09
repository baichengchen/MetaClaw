"""Actual-current reconstruction and strict policy admission, without RF claims.

An explicit coarse test policy keeps this round trip bounded when the production
qualified policy becomes much larger. The physical project and 129² observations
are canonical; no field, current or port is fabricated.
"""
from copy import deepcopy
import base64
import json
import time

import numpy as np
import pytest

from metaclaw_core.flexible_antenna_contract import default_project, validate_frame
from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_file import read_project_file
from metaclaw_core import flexible_antenna_policy as core_policy
from metaclaw_solvers.flexible_antenna import surface_policy, surface_postprocess, worker
from metaclaw_solvers.flexible_antenna.surface import solve_surface
from metaclaw_solvers.flexible_antenna.surface_validation import PROBES_M, save_solution


@pytest.fixture(scope='module')
def actual_reconstruction(tmp_path_factory):
    project = default_project('printed')
    # Keep every expensive algorithm/mesh choice independent of a later
    # production-policy freeze; this is a small reconstruction fixture only.
    settings = dict(max_step_m=.02,quadrature_order=2,mesh_policy='uniform',local_refinement=0,
        formulation='direct_sheet',solve_method='dense',quadrature_policy='fixed_reference',
        adaptive_relative_tolerance=1e-4,assembly_workers=1,rigid_pair_reuse=False,
        memory_budget_bytes=8*1024**3)
    with pytest.MonkeyPatch.context() as patch:
        for policy in (surface_policy, core_policy):
            patch.setattr(policy, 'SURFACE_NUMERICAL_POLICY_ID', 'explicit_coarse_test_policy')
            patch.setattr(policy, 'surface_default_kwargs', lambda: dict(settings))
        points = np.vstack((worker.observation_points(project), PROBES_M))
        began = time.perf_counter()
        solution = solve_surface(0, points, **settings)
        # Legacy campaign receipts can lack an ID. They are only admitted after
        # every recorded numerical knob matches the selected test policy.
        directory = tmp_path_factory.mktemp('actual-surface-postprocess')
        save_solution(solution, directory, 'actual-coarse')
        receipt = directory/'actual-coarse.json'
        reconstructed = surface_postprocess.reconstruct_surface_frame(receipt, project, 15, 'a'*12)
        solution.diagnostics['numerical_policy_id'] = surface_policy.SURFACE_NUMERICAL_POLICY_ID
        fresh = worker.pack_frame(project, 15, 'b'*12, solution, fresh_started_at=began)
        yield receipt, solution, reconstructed, fresh


def test_actual_current_roundtrip_matches_fresh_geometry_port_and_fields(actual_reconstruction):
    _, original, retained, fresh = actual_reconstruction
    validate_frame(retained, default_project('printed'), 15)
    assert retained['e_v_per_m']['shape'] == [129**2, 3, 2]
    for key in ('geometry', 'current_basis', 'currents', 'valid'):
        assert retained[key] == fresh[key], key
    # The loader recomputes the conjugate current from already normalized
    # coefficients; fresh solving normalizes the previously summed current.
    # Their summation order can differ in the final floating-point bit.
    assert retained['port'].keys() == fresh['port'].keys()
    for key in retained['port']:
        np.testing.assert_allclose(retained['port'][key], fresh['port'][key], rtol=1e-13, atol=1e-14)
    # Fresh evaluation applies incident-wave normalization after the linear
    # field integral; reconstruction evaluates the already-normalized currents.
    # Compare that mathematically identical route at roundoff, not byte identity.
    def values(encoded):
        return np.frombuffer(base64.b64decode(encoded['data_base64']), '<f8')
    for left, right in ((retained, fresh), (retained['reference_probes'], fresh['reference_probes'])):
        assert left['valid'] == right['valid']
        for key in ('e_v_per_m', 'h_a_per_m'):
            observed, expected = values(left[key]), values(right[key])
            finite = np.isfinite(expected)
            assert np.array_equal(np.isfinite(observed), finite)
            assert np.linalg.norm(observed[finite]-expected[finite]) <= 1e-12*np.linalg.norm(expected[finite])
    assert retained['timings_s']['total'] == original.diagnostics['total_s']
    assert retained['timings_s']['field_reconstruction'] > 0
    assert retained['diagnostics']['retained_electromagnetic_solve']['currents_reused_without_interpolation'] is True
    assert retained['diagnostics']['retained_current_field_reconstruction']['fresh_electromagnetic_solve'] is False
    assert 'field_reconstruction' not in fresh['timings_s']
    assert retained['status'] == 'computed' and retained['qualification']['qualified'] is False


@pytest.mark.parametrize('defect', ['index', 'run_id', 'project', 'policy_id', 'settings', 'curvature', 'operator_kernel_revision', 'field_kernel_revision'])
def test_incompatible_receipt_is_rejected_before_field_reconstruction(actual_reconstruction, tmp_path, monkeypatch, defect):
    receipt, _, _, _ = actual_reconstruction
    data = json.loads(receipt.read_text(encoding='utf-8'))
    index, run_id, project = 15, 'a'*12, default_project('printed')
    if defect == 'index':
        index = True
    elif defect == 'run_id':
        run_id = '../foreign'
    elif defect == 'project':
        project = default_project('wire')
    elif defect == 'policy_id':
        data['diagnostics']['numerical_policy_id'] = 'obsolete_policy'
    elif defect == 'settings':
        data['diagnostics']['quadrature_order'] += 1
    elif defect in ('operator_kernel_revision', 'field_kernel_revision'):
        data['diagnostics'][defect] = 'historical_kernel'
    else:
        data['diagnostics']['curvature_m_inv'] = 40.
    candidate = tmp_path/'incompatible.json'
    candidate.write_text(json.dumps(data), encoding='utf-8')
    monkeypatch.setattr(surface_postprocess, 'load_surface_solution', lambda *_args, **_kwargs: pytest.fail('Preflight must reject incompatible receipts before reconstruction'))
    with pytest.raises(ValueError):
        surface_postprocess.reconstruct_surface_frame(candidate, project, index, run_id)


def test_qualified_export_cannot_promote_a_computed_reconstruction(actual_reconstruction, monkeypatch):
    receipt, solution, frame, _ = actual_reconstruction
    # The real result already passed above. Isolate the output status gate here
    # without reconstructing another full observation plane.
    loaded = deepcopy(solution)
    loaded.diagnostics['retained_electromagnetic_solve'] = frame['diagnostics']['retained_electromagnetic_solve']
    monkeypatch.setattr(surface_postprocess, 'load_surface_solution', lambda *_args, **_kwargs: deepcopy(loaded))
    monkeypatch.setattr(surface_postprocess, 'pack_frame', lambda *_args, **_kwargs: deepcopy(frame))
    with pytest.raises(ValueError, match='no passing scientific qualification'):
        surface_postprocess.reconstruct_surface_frame(receipt, default_project('printed'), 15, 'a'*12, require_qualified=True)


def test_cancelled_reconstruction_never_loads_receipt_arrays(actual_reconstruction, monkeypatch):
    receipt, _, _, _ = actual_reconstruction
    monkeypatch.setattr(surface_postprocess, 'load_surface_solution', lambda *_args, **_kwargs: pytest.fail('Cancelled reconstruction must not load arrays'))
    with pytest.raises(InterruptedError):
        surface_postprocess.reconstruct_surface_frame(receipt, default_project('printed'), 15, 'a'*12, cancelled=lambda: True)


def test_resume_preserves_exact_frame_without_full_field_reconstruction(actual_reconstruction, tmp_path, monkeypatch):
    receipt, _, frame, _ = actual_reconstruction
    path = tmp_path/'frame-15.yaml'
    yaml_io.write_yaml(path, frame, max_bytes=8*1024**2)
    loader = surface_postprocess.load_surface_solution
    def retained_only(source, points_m=None, **kwargs):
        assert points_m is None, 'Resume must use saved observations rather than reconstruct the whole plane'
        return loader(source, **kwargs)
    monkeypatch.setattr(surface_postprocess, 'load_surface_solution', retained_only)
    resumed = surface_postprocess.resume_surface_frame(path, receipt, frame['project'], 15, frame['run_id'])
    assert resumed == frame


@pytest.mark.parametrize('defect', ['run', 'currents', 'fields', 'provenance'])
def test_resume_rejects_mismatched_retained_evidence(actual_reconstruction, tmp_path, defect):
    receipt, _, source, _ = actual_reconstruction
    frame = deepcopy(source)
    if defect == 'run':
        frame['run_id'] = 'c'*12
    elif defect == 'currents':
        coefficients = np.frombuffer(base64.b64decode(frame['currents']['data_base64']), '<f8').copy()
        coefficients[0] *= 1.1
        frame['currents']['data_base64'] = base64.b64encode(coefficients.tobytes()).decode('ascii')
    elif defect == 'fields':
        for key in ('e_v_per_m', 'h_a_per_m'):
            fields = np.frombuffer(base64.b64decode(frame[key]['data_base64']), '<f8').reshape(-1, 3, 2)
            changed = np.stack((-fields[..., 1], fields[..., 0]), axis=-1)
            frame[key]['data_base64'] = base64.b64encode(changed.tobytes()).decode('ascii')
    else:
        frame['timings_s']['total'] += 1
        frame['diagnostics']['retained_electromagnetic_solve']['original_total_s'] += 1
    path = tmp_path/'frame-15.yaml'
    yaml_io.write_yaml(path, frame, max_bytes=8*1024**2)
    with pytest.raises(ValueError):
        surface_postprocess.resume_surface_frame(path, receipt, frame['project'], 15, source['run_id'])


def test_pending_frame_assembles_and_reopens_without_qualification(actual_reconstruction, tmp_path):
    _, _, frame, _ = actual_reconstruction
    directory = tmp_path/'fields'
    yaml_io.write_yaml(directory/'frame-15.yaml', frame, max_bytes=8*1024**2)
    output = tmp_path/'pending.yaml'
    report = surface_postprocess.assemble_surface_frames(directory, output, frame['run_id'])
    reopened = read_project_file(output)
    assert not report['qualified'] and not reopened['job']['qualified']
    assert reopened['frames'] == [frame]
    assert report['fresh_solve_seconds'] == 0
    assert report['retained_original_solve_seconds'] == frame['timings_s']['total']
    with pytest.raises(ValueError, match='await scientific qualification'):
        surface_postprocess.assemble_surface_frames(directory, tmp_path/'false-qualified.yaml', frame['run_id'], require_qualified=True)
    assert not (tmp_path/'false-qualified.yaml').exists()


def test_pending_profile_cannot_rebind_saved_surface_frame(actual_reconstruction):
    _, _, frame, _ = actual_reconstruction
    with pytest.raises(ValueError, match='cannot bind to a passing profile'):
        surface_postprocess.rebind_surface_frame(frame)


def test_arbitrary_printed_qualification_is_rejected_by_actual_frame_reader(actual_reconstruction):
    _, _, original, _ = actual_reconstruction
    frame = deepcopy(original)
    frame['status'] = 'qualified'
    frame['qualification'] = {'qualified': True, 'state_index': 15, 'profile_id': 'invented',
                               'evidence': 'invented', 'scope': 'invented'}
    with pytest.raises(ValueError, match='not-yet-admitted|Unknown'):
        validate_frame(frame, frame['project'], 15)


def test_metadata_rebinding_preserves_every_saved_array_and_time(actual_reconstruction, tmp_path, monkeypatch):
    from metaclaw_core.tests.test_flexible_antenna_surface_qualification import fixture as qualification_fixture, PROSPECTIVE_ID
    from metaclaw_solvers.flexible_antenna import surface_qualification
    _, _, frame, _ = actual_reconstruction
    directory = tmp_path/'fields'
    yaml_io.write_yaml(directory/'frame-15.yaml', frame, max_bytes=8*1024**2)
    pending = tmp_path/'pending.yaml'
    surface_postprocess.assemble_surface_frames(directory, pending, frame['run_id'])
    # This seam tests metadata-only persistence; it does not publish or assert
    # any physical qualification of the real coarse numerical fixture.
    monkeypatch.setattr(core_policy, 'SURFACE_QUALIFICATION_PROFILE_ID', PROSPECTIVE_ID)
    monkeypatch.setattr(surface_qualification, 'bind_surface_qualification', lambda result: qualification_fixture())
    output = tmp_path/'test-only-rebound.yaml'
    report = surface_postprocess.rebind_surface_project(pending, output)
    assert report['fresh_electromagnetic_solves'] == report['full_field_reconstructions'] == 0
    assert all(report['exact_preservation_checks'].values())
    assert read_project_file(output)['frames'][0]['diagnostics']['qualification_rebinding']['original_timing_preserved']
