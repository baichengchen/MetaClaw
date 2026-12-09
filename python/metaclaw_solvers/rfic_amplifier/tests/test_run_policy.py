"""Finite campaign accounting, with no native process launches."""
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import run_policy


def test_completed_and_running_cases_share_one_allowance(tmp_path,monkeypatch):
    plan=tmp_path/'run-plan.yaml'
    yaml_io.write_yaml(plan,{'limits':{'aggregate_native_seconds':100,'aggregate_native_runs':4,
        'circuit':{'maximum_runs':3,'timeout_seconds':20},
        'nonlinear':{'maximum_runs':1,'timeout_seconds':40},
        'em':{'maximum_runs':2,'timeout_seconds':60}}})
    monkeypatch.setattr(run_policy,'EVIDENCE',tmp_path)
    monkeypatch.setattr(run_policy,'PLAN',plan)
    ledger=tmp_path/'native-run-ledger';ledger.mkdir()
    yaml_io.write_yaml(ledger/'circuit.yaml',{'family':'circuit','elapsed_seconds':15,'timeout_seconds':20})
    yaml_io.write_yaml(ledger/'nonlinear.yaml',{'family':'nonlinear','timeout_seconds':40})
    available=run_policy.remaining_allowance()
    assert available['aggregate_seconds_remaining']==45
    assert available['families']['circuit']=={'runs_remaining':2,'allowed':True}
    assert not available['families']['nonlinear']['allowed']
    assert not available['families']['em']['allowed']
