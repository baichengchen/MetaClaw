"""Timing-provenance metadata fixtures; these assert no electromagnetic result."""
from copy import deepcopy
import math

import pytest

from metaclaw_core.flexible_antenna_contract import default_project, validate_frame_timings
from metaclaw_core.flexible_antenna_file import timing_summary


def retained():
    return {'timings_s': {'total': 20., 'field_reconstruction': 3.}, 'diagnostics': {
        'total_s': 20., 'assembly_s': 15., 'linear_solve_s': 4.,
        'retained_electromagnetic_solve': {'original_total_s': 20., 'original_assembly_s': 15.,
            'original_linear_solve_s': 4., 'receipt_name': 'solved.json',
            'recorded_at': '2026-10-05T00:00:00.000+00:00',
            'currents_reused_without_interpolation': True, 'policy_settings_verified': True},
        'retained_current_field_reconstruction': {'elapsed_s': 3., 'point_count': 16647,
                                                'fresh_electromagnetic_solve': False}}}


def test_original_and_reconstruction_are_distinct_and_fresh_compatibility_remains():
    validate_frame_timings(retained(), default_project('printed'))
    fresh = {'timings_s': {'total': 7.}, 'diagnostics': {}}
    validate_frame_timings(fresh, default_project('wire'))
    assert timing_summary([fresh, retained()]) == {'fresh_solve_seconds': 7.,
        'retained_original_solve_seconds': 20., 'field_reconstruction_seconds': 3.,
        'recovered_operator_cumulative_seconds': 0, 'recovered_operator_execution_seconds': 0,
        'recovered_operator_original_elapsed_seconds': 0}
    assert timing_summary([retained()])['fresh_solve_seconds'] == 0


@pytest.mark.parametrize('path,value', [
    (['timings_s', 'total'], 3.), (['timings_s', 'field_reconstruction'], math.nan),
    (['timings_s', 'field_reconstruction'], 20.), (['diagnostics', 'total_s'], 30.),
    (['diagnostics', 'retained_electromagnetic_solve', 'original_total_s'], 30.),
    (['diagnostics', 'retained_electromagnetic_solve', 'policy_settings_verified'], False),
    (['diagnostics', 'retained_electromagnetic_solve', 'currents_reused_without_interpolation'], False),
    (['diagnostics', 'retained_current_field_reconstruction', 'fresh_electromagnetic_solve'], True),
    (['diagnostics', 'retained_current_field_reconstruction', 'point_count'], 6),
    (['diagnostics', 'retained_current_field_reconstruction', 'elapsed_s'], -1.),
    (['diagnostics', 'retained_current_field_reconstruction'], None),
])
def test_malformed_or_relabelled_retained_timing_is_rejected(path, value):
    frame = deepcopy(retained())
    target = frame
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate_frame_timings(frame, default_project('printed'))


def test_reconstruction_duration_cannot_appear_without_retained_source_provenance():
    with pytest.raises(ValueError):
        validate_frame_timings({'timings_s': {'total': 3., 'field_reconstruction': 2.}, 'diagnostics': {}}, default_project('printed'))
    with pytest.raises(ValueError):
        validate_frame_timings(retained(), default_project('wire'))


def recovered():
    """Synthetic timing only; no electromagnetic evidence is asserted."""
    return {'timings_s': {'total': 105.}, 'diagnostics': {'total_s': 105., 'preconditioner_policy': 'declared_test_policy', 'operator_recovery': {
        'new_preconditioner_policy': 'declared_test_policy',
        'physical_binding_passed': True, 'recovered_operator': True, 'fresh_operator_assembly': False,
        'producer_elapsed_to_complete_rows_s': 90., 'capture_copy_s': 2., 'validation_s': 3.,
        'recovery_execution_s': 10., 'recompression_s': 4., 'preconditioner_preparation_s': 1.}}}


def test_recovered_work_is_distinct_from_fresh_and_retained_field_reconstruction():
    frame = recovered()
    validate_frame_timings(frame, default_project('printed'))
    summary = timing_summary([frame])
    assert summary['fresh_solve_seconds'] == summary['retained_original_solve_seconds'] == 0
    assert summary['recovered_operator_cumulative_seconds'] == 105.
    assert summary['recovered_operator_execution_seconds'] == 10.
    assert summary['recovered_operator_original_elapsed_seconds'] == 90.
    frame.update(timings_s={'total': 105., 'field_reconstruction': 3.})
    frame['diagnostics'].update(deepcopy(retained()['diagnostics']))
    frame['diagnostics']['total_s'] = 105.
    frame['diagnostics']['retained_electromagnetic_solve']['original_total_s'] = 105.
    validate_frame_timings(frame, default_project('printed'))
    assert timing_summary([frame])['field_reconstruction_seconds'] == 3.
    assert timing_summary([frame])['retained_original_solve_seconds'] == 0


@pytest.mark.parametrize('key,value', [
    ('physical_binding_passed', False), ('recovered_operator', False), ('fresh_operator_assembly', True),
    ('producer_elapsed_to_complete_rows_s', 0.), ('recovery_execution_s', 0.),
    ('capture_copy_s', -1.), ('validation_s', float('inf')), ('recompression_s', float('nan')),
    ('preconditioner_preparation_s', True), ('preconditioner_preparation_s', 11.),
    ('recompression_s', 11.), ('recovery_execution_s', 9.),
    ('new_preconditioner_policy', None), ('new_preconditioner_policy', ''),
    ('new_preconditioner_policy', 1), ('new_preconditioner_policy', 'different_test_policy'),
])
def test_malformed_or_relabelled_recovered_timing_is_rejected(key, value):
    frame = recovered(); frame['diagnostics']['operator_recovery'][key] = value
    with pytest.raises(ValueError):
        validate_frame_timings(frame, default_project('printed'))


def test_recovered_timing_requires_printed_scope_and_consistent_saved_totals():
    with pytest.raises(ValueError):
        validate_frame_timings(recovered(), default_project('wire'))
    for where, key in [('diagnostics', 'total_s'), ('timings_s', 'total')]:
        frame = recovered(); frame[where][key] = 10.
        with pytest.raises(ValueError):
            validate_frame_timings(frame, default_project('printed'))
    frame = recovered(); frame['diagnostics']['operator_recovery'] = None
    with pytest.raises(ValueError):
        validate_frame_timings(frame, default_project('printed'))
