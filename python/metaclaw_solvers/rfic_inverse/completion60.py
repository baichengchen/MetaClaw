"""One completion predicate for already verified physical60 stage outcomes.

This is aggregation, not a native evidence reader. The owning executor must
replay the original artifacts before supplying a passed stage record. File
presence, process exit and flags in an imported study are never inputs here.
Every consumer receives the same seven outcomes and same-candidate decision.
"""
from copy import deepcopy
from .contract60 import SCHEMA, STUDY_ID, validate_specification

OUTCOMES = (
    'implementation_verified', 'model_loop_executed', 'numerics_qualified',
    'device_interface_qualified', 'design_targets_met', 'hfss_agreement_passed',
    'installed_preset_verified',
)
EXECUTION_INPUTS = ('candidate', 'source', 'mesh', 'basis', 'bank', 'normalization')


def assess_completion(expected_binding, specification, verified_stages=()):
    """Aggregate fresh reader results; missing/stale/partial never means pass.

    Binding contains the exact resolved candidate and frozen execution inputs
    supplied by the executor, including source, mesh, bank and normalization.
    This function deliberately has no deserializer for caller-supplied success
    labels. A saved completion projection is display data, not reusable proof.
    """
    validate_specification(specification)
    if (not isinstance(expected_binding, dict) or expected_binding.get('study_id') != STUDY_ID
            or not isinstance(expected_binding.get('candidate_id'), str) or not expected_binding['candidate_id']
            or expected_binding.get('specification') != specification):
        raise ValueError('Exact candidate and frozen specification binding required')
    candidate=expected_binding.get('candidate')
    if candidate is not None and (not isinstance(candidate, dict)
            or candidate.get('schema') != SCHEMA
            or candidate.get('candidate_id') != expected_binding['candidate_id']
            or candidate.get('study_id') != STUDY_ID):
        raise ValueError('Canonical candidate identity differs from completion binding')
    if not isinstance(verified_stages, (tuple, list)) or len(verified_stages) > len(OUTCOMES):
        raise ValueError('At most one verified record per independent outcome required')
    outcomes = dict.fromkeys(OUTCOMES, False)
    details = {name: dict(status='not_verified', reason='Original stage evidence has not been verified') for name in OUTCOMES}
    seen = set()
    for row in verified_stages:
        if (not isinstance(row, dict) or set(row) != {'outcome', 'binding', 'status', 'evidence', 'reason'}
                or row['outcome'] not in outcomes or row['outcome'] in seen
                or row['status'] not in {'passed', 'failed', 'incomplete', 'not_run', 'timed_out'}
                or not isinstance(row['reason'], str) or not isinstance(row['evidence'], list)
                or any(not isinstance(item, str) or not item for item in row['evidence'])):
            raise ValueError('Closed distinct original-reader outcome records required')
        name = row['outcome']; seen.add(name)
        current = row['binding'] == expected_binding
        passed = row['status'] == 'passed' and current and bool(row['evidence'])
        outcomes[name] = passed
        status=row['status'] if current else 'stale'
        reason=row['reason'] if current else 'Candidate or frozen execution dependencies differ'
        if current and status == 'passed' and not row['evidence']:
            status='incomplete';reason='Passed stage has no verified original evidence'
        details[name] = dict(status=status, evidence=list(row['evidence']),reason=reason)
    unresolved = []
    if specification['stability']['status'] != 'admitted': unresolved.append('joint_stability_coverage')
    if specification['field_comparison']['status'] != 'admitted': unresolved.append('final_field_comparison')
    absent = [name for name in EXECUTION_INPUTS if not expected_binding.get(name)]
    # Installation is verified after packaging in a fresh profile. Requiring
    # that outcome before creating the package would create a circular gate.
    ready_for_packaging = all(outcomes[name] for name in OUTCOMES
        if name != 'installed_preset_verified') and not unresolved and not absent
    complete = ready_for_packaging and outcomes['installed_preset_verified']
    return dict(schema='metahz.rfic-physical60-completion/1', study_id=STUDY_ID,
        candidate_id=expected_binding['candidate_id'], outcomes=deepcopy(outcomes), stages=details,
        unresolved_specification=unresolved, missing_execution_inputs=absent,
        ready_for_packaging=ready_for_packaging, complete=complete,
        status='COMPLETE_QUALIFIED_AND_INSTALLED' if complete else 'IMPLEMENTED_BUT_DESIGN_UNQUALIFIED',
        original_evidence_admission_performed_here=False)
