"""Bounded transport projections of immutable numerical campaign artifacts."""
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfic_inverse_contract import RESULT_SCHEMA,EVALUATION_SCHEMA


def hydrate(evaluation,root):
    if evaluation is None:return None
    root=Path(root).resolve()
    path=Path(evaluation['artifacts']['evaluation'])
    if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root)
            or any(p.is_symlink() for p in path.parents if p!=root and p.is_relative_to(root))):
        raise ValueError('Evaluation artifact is outside its owned campaign')
    value=yaml_io.read_yaml(path,max_bytes=16*1024*1024)
    for key in ('schema','id','candidate_id','parameters','fidelity_id','physics_revision','partition_revision','specification'):
        if value.get(key)!=evaluation.get(key):raise ValueError('Immutable evaluation artifact binding differs: '+key)
    if value.get('schema')!=EVALUATION_SCHEMA:raise ValueError('Unsupported evaluation artifact')
    return value


def project_result(state,ledger,root,run_id):
    evaluations=list(state['evaluations'])
    verification=state.get('verification') or {}
    for entry in verification.get('candidates',[]):
        if entry['id'] not in {e['id'] for e in evaluations}:evaluations.append(entry)
    def find(identity):return next((e for e in reversed(evaluations) if e['candidate_id']==identity),None)
    baseline=verification.get('baseline') or find(state.get('baseline_id'))
    selected=verification.get('selected') or find(state.get('selected_id'))
    complete=state['status']=='completed'
    # A completed search is not proof of a qualified or feasible finalist.
    passed=verification.get('passed') is True
    status=('completed_feasible' if passed and selected and selected['metrics']['feasible'] else 'completed_infeasible') if complete else {
        'blocked':'invalid_boundary','failed':'numerical_failure','created':'queued'}.get(state['status'],state['status'])
    return dict(schema=RESULT_SCHEMA,run_id=run_id,campaign_id=state['campaign']['id'],status=status,
        baseline=hydrate(baseline,root),selected=hydrate(selected,root),candidates=evaluations,
        rounds=state['rounds'],usage=ledger.snapshot(),gates=verification.get('gates',{}),
        campaign=state['campaign'],live_ADO_rounds=state['live_feedback_rounds'],
        verification=verification,error=state.get('error'))
