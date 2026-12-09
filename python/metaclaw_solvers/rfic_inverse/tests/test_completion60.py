"""Aggregation controls are not original scientific evidence."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_inverse.contract60 import frozen_specification, SCHEMA, STUDY_ID
from metaclaw_solvers.rfic_inverse.completion60 import OUTCOMES, assess_completion


def fixture():
    spec=frozen_specification(created_at='2026-09-26T20:11:10Z')
    binding=dict(study_id=STUDY_ID,candidate_id='manufactured_predicate_control',specification=spec,
        candidate=dict(schema=SCHEMA,study_id=STUDY_ID,candidate_id='manufactured_predicate_control',bias=1.2),
        mesh='manufactured_mesh',source='manufactured_source',bank='manufactured_bank',
        basis='manufactured_basis',normalization='manufactured_normalization')
    return spec,binding


def stages(binding):
    return [dict(outcome=name,binding=deepcopy(binding),status='passed',
        evidence=['Manufactured predicate control, not native proof'],reason='manufactured') for name in OUTCOMES]


def test_missing_and_unresolved_are_never_completion():
    spec,binding=fixture();result=assess_completion(binding,spec)
    assert not any(result['outcomes'].values()) and not result['complete']
    assert not assess_completion(binding,spec,stages(binding))['complete']


@pytest.mark.parametrize('change',['candidate','source','mesh','bank','status','empty','omitted'])
def test_one_stale_or_unfinished_stage_keeps_same_candidate_completion_false(change):
    spec,binding=fixture();spec['stability']['status']='admitted';spec['field_comparison']['status']='admitted'
    records=stages(binding)
    if change=='omitted':records.pop()
    elif change=='empty':records[2]['evidence']=[]
    elif change=='status':records[2]['status']='timed_out'
    else:records[2]['binding'][change]='another dependency'
    result=assess_completion(binding,spec,records)
    assert not result['complete']
    if change=='empty':assert result['stages'][OUTCOMES[2]]['status']=='incomplete'


def test_all_outcomes_required_and_duplicate_or_loose_flags_refused():
    spec,binding=fixture();spec['stability']['status']='admitted';spec['field_comparison']['status']='admitted'
    assert assess_completion(binding,spec,stages(binding))['complete']
    with pytest.raises(ValueError):assess_completion(binding,spec,[{'outcome':OUTCOMES[0],'passed':True}])
    with pytest.raises(ValueError):assess_completion(binding,spec,[stages(binding)[0]]*2)
    del binding['bank']
    assert not assess_completion(binding,spec,stages(binding))['complete']


@pytest.mark.parametrize('key',['candidate_id','study_id','schema'])
def test_wrong_canonical_candidate_label_cannot_aggregate(key):
    spec,binding=fixture();binding['candidate'][key]='different'
    with pytest.raises(ValueError,match='Canonical candidate identity'):
        assess_completion(binding,spec,stages(binding))


def test_installation_requires_an_independent_post_package_outcome():
    spec,binding=fixture();spec['stability']['status']='admitted';spec['field_comparison']['status']='admitted'
    records=stages(binding)[:-1]
    before=assess_completion(binding,spec,records)
    assert before['ready_for_packaging'] and not before['complete']
    assert not before['outcomes']['installed_preset_verified']
    records[3]['status']='incomplete'
    assert not assess_completion(binding,spec,records)['ready_for_packaging']
