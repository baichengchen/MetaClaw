"""Retained converged export failure admission; no native process is launched."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import request
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_retained_materials import retained


def inputs():
    original = request(); recovery = deepcopy(original)
    recovery['metadata']['canonical_design']['request']['execution']['retained_export'] = {
        'action': 'reopen_existing_solution_only', 'source_run_root': 'D:/retained'}
    _, report = retained()
    report.update(stage='native_exports', convergence_verified=True,
        error={'message': 'point field readback shape or finite data differs'},
        release_desktop={'success': True, 'owned_processes_exit_verified': True, 'unexpected_new_processes': []})
    report['construction']['accepted'] = True
    report['native_reopen']['verified'] = True
    return recovery, original, report, {'analyze_setup_returned_true': True, 'save_returned_true': True}


def test_converged_export_failure_admitted_only_as_retained_solution():
    native._validate_recovery_proofs(*inputs())


@pytest.mark.parametrize('defect', ['not_converged', 'wrong_stage', 'other_export_error', 'unsaved',
    'unreleased', 'false_construction', 'false_reopen', 'missing_materials', 'changed_material'])
def test_missing_or_changed_original_native_proofs_refuse_recovery(defect):
    recovery, original, report, preservation = inputs()
    if defect == 'not_converged': report['convergence_verified'] = False
    elif defect == 'wrong_stage': report['stage'] = 'solve'
    elif defect == 'other_export_error': report['error']['message'] = 'unknown'
    elif defect == 'unsaved': preservation['save_returned_true'] = False
    elif defect == 'unreleased': report['release_desktop']['owned_processes_exit_verified'] = False
    elif defect in ('false_construction', 'false_reopen'):
        section = 'construction' if defect == 'false_construction' else 'native_reopen'
        report[section]['rfic60_finite_volume_materials']['objects'][0]['raw_solve_inside_readback'] = 'false'
    elif defect == 'missing_materials': report['construction'].pop('rfic60_finite_volume_materials')
    else: report['native_reopen']['rfic60_finite_volume_materials']['objects'][0]['native_definition_raw'][-1] = '1'
    with pytest.raises(ValueError): native._validate_recovery_proofs(recovery, original, report, preservation)
