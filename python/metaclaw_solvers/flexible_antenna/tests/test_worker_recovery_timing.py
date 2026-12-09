"""Packer timing dispatch using explicit synthetic provenance, no EM solve."""
import pytest
from metaclaw_solvers.flexible_antenna import worker


def test_current_process_clock_cannot_replace_recovered_cumulative_work(monkeypatch):
    monkeypatch.setattr(worker.time, 'perf_counter', lambda: 110.)
    diag = {'total_s': 105., 'preconditioner_policy': 'declared_test_policy', 'operator_recovery': {
        'new_preconditioner_policy': 'declared_test_policy',
        'physical_binding_passed': True, 'recovered_operator': True, 'fresh_operator_assembly': False,
        'producer_elapsed_to_complete_rows_s': 90., 'capture_copy_s': 2., 'validation_s': 3.,
        'recovery_execution_s': 10., 'recompression_s': 4., 'preconditioner_preparation_s': 1.}}
    assert worker.surface_execution_timing(diag, 100.) == {'total': 105.}
    assert worker.surface_execution_timing({}, 100.) == {'total': 10.}
    diag['total_s'] = 10.
    with pytest.raises(ValueError, match='cumulative'):
        worker.surface_execution_timing(diag, 100.)


def test_fresh_surface_still_requires_actual_start():
    with pytest.raises(ValueError, match='actual solve start'):
        worker.surface_execution_timing({}, None)
