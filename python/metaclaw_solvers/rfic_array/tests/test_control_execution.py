"""Synthetic production CLI composition; no HDL launches or real authority."""
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import control_execution as subject
from metaclaw_solvers.rfic_array.tests.test_engineering_campaign import case


def test_factory_rejects_missing_persisted_completion_amendment(case):
    adapter=subject.execution_adapter(case[0],authority_ref=case[1]['id'],case_prefix='synthetic_hdl')
    with pytest.raises(ValueError,match='completion'):adapter.policy()


def test_factory_resolves_actual_persisted_policy_without_resetting_allocation(case):
    from copy import deepcopy
    before=deepcopy(case[0].allocation)
    subject.engineering_campaign.bind_received_completion(case[0],authority_ref=case[1]['id'],
        event_ref='SYNTHETIC_TEST',instruction='Synthetic test only, not actual authorization')
    adapter=subject.execution_adapter(case[0],authority_ref=case[1]['id'],case_prefix='synthetic_hdl')
    assert adapter.run_command is subject.engineering_campaign.run_command
    assert adapter.policy()['deadline']=={'mode':'unbounded'}
    assert adapter.policy()['requested_timeout_seconds']==120
    assert case[0].allocation==before and case[0].snapshot()['executions']==[]


@pytest.mark.parametrize('operation',['verify-rtl','synthesize','verify-mapped'])
def test_cli_binds_existing_campaign_and_actual_entrypoint(case,monkeypatch,operation):
    subject.engineering_campaign.bind_received_completion(case[0],authority_ref=case[1]['id'],
        event_ref='SYNTHETIC_TEST',instruction='Synthetic test only, not actual authorization')
    root=Path(case[1]['execution_root'])/'hdl'
    seen=[]
    method={'verify-rtl':'verify','synthesize':'synthesize','verify-mapped':'verify_mapped'}[operation]
    monkeypatch.setattr(subject.verification,method,lambda output,**kwargs:seen.append((output,kwargs)))
    args=['--ledger',str(case[0].store.root),'--authority-ref',case[1]['id'],
          '--case-prefix','synthetic_hdl',operation,'--out',str(root),'--tools-directory','SYNTHETIC_TOOL_PATH']
    if operation=='synthesize':args+=['--liberty-file','SYNTHETIC_LIB']
    if operation=='verify-mapped':
        args+=['--mapped-netlist','SYNTHETIC_MAP','--cell-verilog','SYNTHETIC_CELL','--cell-udp','SYNTHETIC_UDP']
    assert subject.main(args)==0 and len(seen)==1
    assert seen[0][0]==root.resolve()
    assert seen[0][1]['execution'].ledger.store.root==case[0].store.root
    args[args.index('--out')+1]=str(root.parents[1]/'outside_campaign')
    with pytest.raises(ValueError,match='inside'):subject.main(args)
    assert len(seen)==1
