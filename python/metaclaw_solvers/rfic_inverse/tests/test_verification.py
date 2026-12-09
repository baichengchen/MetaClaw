"""Pure gate tests, deliberately no synthetic native evidence."""
from types import SimpleNamespace
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse.campaign import new_allocation
from metaclaw_solvers.rfic_inverse.verification import (
    qualified_finalist,complete_verification,final_operation_projection,verify_finalists,
)


def test_guard_failure_cannot_be_promoted_by_inband_gain_or_convergence():
    entry=dict(eligible=True,metrics=dict(stability_defined=True,feasible=True),guard_stability_passed=False)
    assert not qualified_finalist(entry,guards_admitted=True)
    assert not complete_verification(True,[entry],guards_admitted=True,field_proof={'passed':True})


def test_missing_guards_or_field_qualification_is_not_complete():
    entry=dict(eligible=True,metrics=dict(stability_defined=True,feasible=True),guard_stability_passed=True)
    assert not complete_verification(True,[entry],guards_admitted=False,field_proof={'passed':True})
    assert not complete_verification(True,[entry],guards_admitted=True,field_proof={'passed':False})
    assert complete_verification(True,[entry],guards_admitted=True,field_proof={'passed':True})


def test_fresh_final_projection_counts_bank_preparation_separately():
    ledger=SimpleNamespace(allocation={'families':{'final':24}},snapshot=lambda:{'counts':{'final':0}})
    plan=final_operation_projection(ledger)
    assert plan['required_final_operations']==24
    assert plan['fits_frozen_allocation']
    ledger.snapshot=lambda:{'counts':{'final':1}}
    assert not final_operation_projection(ledger)['fits_frozen_allocation']


def test_insufficient_frozen_final_budget_blocks_before_any_candidate_launch(tmp_path):
    calls=[]
    ledger=SimpleNamespace(allocation={'families':{'final':12}},snapshot=lambda:{'counts':{'final':0}})
    evaluator=SimpleNamespace(root=tmp_path,campaign={},ledger=ledger,evaluate=lambda *a,**kw:calls.append((a,kw)))
    proof=verify_finalists(evaluator,{'id':'baseline'},[{'id':'finalist'}])
    assert calls==[]
    assert not proof['passed']
    assert proof['gates']['P6']['status']=='blocked'
    assert proof['budget_projection']['required_final_operations']==24
    assert ledger.allocation['families']['final']==12
    assert yaml_io.read_yaml(next((tmp_path/'verification').glob('*/verification.yaml')))==proof


def test_new_default_covers_spreading_cost_without_more_time_or_frozen_changes():
    allocation=new_allocation('new_test_campaign')
    ledger=SimpleNamespace(allocation=allocation,snapshot=lambda:{'counts':{'final':0}})
    assert allocation['families']['final']==24
    assert allocation['total_seconds']==21600
    assert final_operation_projection(ledger)['fits_frozen_allocation']


def test_explicit_bundle_policy_keeps_raw_operations_and_frozen_family_units_distinct():
    ledger=SimpleNamespace(allocation={'families':{'final':12}},snapshot=lambda:{
        'counts':{'final':16},'charged_family_counts':{'final':4},'accounting_policy':{'schema':'test-policy'}})
    plan=final_operation_projection(ledger)
    assert plan['required_final_operations']==24
    assert plan['consumed_final_operations']==16
    assert plan['consumed_family_units']==4
    assert plan['required_family_units']==4
    assert plan['available_family_units']==8
    assert plan['available_final_operations'] is None
    assert plan['fits_frozen_allocation']
    assert ledger.allocation['families']['final']==12
