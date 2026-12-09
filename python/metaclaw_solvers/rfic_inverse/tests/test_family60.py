"""Real compiler/source controls; no native solve or SFT execution claims."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import pytest

from metaclaw_core.rfic_inverse_contract import PROPOSAL_SCHEMA
from metaclaw_solvers.rfic_inverse import family60
from metaclaw_solvers.rfic_inverse.conditional_interface60 import compile_conditional_interface
from metaclaw_solvers.rfic_inverse.contract60 import frozen_specification
from metaclaw_solvers.rfic_inverse.sft60 import ADAPTER, ADAPTER_RUN, SftPhysicalClient
from types import SimpleNamespace


@pytest.fixture(scope='module')
def parent():
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz','rt',encoding='utf-8') as f:
        return json.load(f)


def proposal(parent):
    return dict(schema=PROPOSAL_SCHEMA,parent_candidate_id=parent['candidate_id'],
        hypothesis='Source-only wider input control',operations=[dict(parameter_id='input_line_width_um',value_um=3.)])


@pytest.fixture(scope='module')
def child(parent):
    return family60.compile_matching_descendant(parent,proposal(parent),candidate_id='control_input_width',source='deterministic_control')


def test_actual_parent_and_seven_physical_route_shapes_are_preserved(parent,child):
    assert child['parent_candidate_id']==parent['candidate_id']
    assert child['candidate_id']!='sft_replay60_local_access'
    assert child['partition']==parent['partition']
    assert child['ports']==parent['ports']
    assert child['bias']==parent['bias']
    assert child['technology']==parent['technology']
    assert child['lineage']['source']=='deterministic_control'
    assert child['lineage']['model_receipt'] is None
    assert len(child['lineage']['changed_shape_ids'])==7
    assert child['qualification']['status']=='unqualified'
    assert child['layout']['coverage']['drc']=='not_run'
    assert child['layout']['coverage']['lvs']=='not_run'
    assert child['lineage']['evidence_inherited'] is False


def test_descendant_has_own_conditional_interface_without_impersonating_s1(parent,child):
    with pytest.raises(ValueError,match='actual S1'):compile_conditional_interface(child)
    record=family60.compile_matching_interface(child)
    assert record['candidate_id']==child['candidate_id']
    assert record['source_scene']==child
    assert record['member']==family60.FAMILY_MEMBER
    assert len(record['ports'])==16 and len(record['unique_caps'])==26
    assert record['physical_qualification'] is False
    assert record['native_execution_admitted'] is False
    assert record['external_conductors']==child['numerical_geometry']['conductors']


@pytest.mark.parametrize('edit',['device','source','bias','stack','geometry','unknown','qualified'])
def test_protected_or_invented_changes_refuse(parent,edit):
    changed=deepcopy(parent)
    if edit=='device':changed['partition']['devices'][0]['parameters']['Nx']=8
    elif edit=='source':changed['ports'][0]['reference_ohm']=25.
    elif edit=='bias':changed['bias']['collector_supply_V']=999.
    elif edit=='stack':changed['numerical_geometry']['background_volumes'][0]['conductivity_S_m']+=1.
    elif edit=='geometry':changed['layout']['flattened_shapes'][0]['outer_um'][0][0]+=.005
    elif edit=='unknown':changed['invented_solver_result']={'gain':20}
    else:changed['qualification']['status']='qualified'
    with pytest.raises(ValueError):family60.validate_matching_member(changed)


def test_model_receipt_binds_real_prompt_reply_parent_and_feedback(parent):
    p=proposal(parent);spec=frozen_specification(created_at='2026-09-26T22:55:00.000+00:00')
    model=SimpleNamespace(selected='S1',adapters={'S1':'S1'},adapter_paths={'S1':str(ADAPTER)},
        generate=lambda *a,**kw:dict(text=json.dumps(p),model='S1',terminal_eos=True,truncated=False,deadline_reached=False))
    client=SftPhysicalClient(model,dict(adapter_run=ADAPTER_RUN,loaded_as='S1',adapter=str(ADAPTER),trainable=False))
    result,receipt=client.propose_candidate(parent_scene=parent,
        history=[dict(id='control_only_not_native',candidate_id=parent['candidate_id'],status='unqualified',metrics={})],
        specification=spec,candidate_id='source_control_s1')
    # This tests receipt transport; the fake model cannot establish execution.
    actual=p
    assert result['lineage']['feedback_evaluation_ids']==['control_only_not_native']
    assert result['lineage']['model_execution_verified_here'] is False
    for field,value in [('parent_candidate_id','wrong'),('feedback_evaluation_ids',[]),('training',True)]:
        wrong=deepcopy(receipt);wrong[field]=value
        with pytest.raises(ValueError):family60._admit_model_receipt(wrong,parent,actual,spec)
    wrong=deepcopy(p);wrong['operations'][0]['value_um']=3.5
    with pytest.raises(ValueError,match='raw S1'):family60._admit_model_receipt(receipt,parent,wrong,spec)


def test_budget_and_bad_parameter_refuse_before_compilation(parent,monkeypatch):
    def fail(*a,**k):raise AssertionError('No compiler call permitted')
    monkeypatch.setattr(family60,'_canonical',fail)
    with pytest.raises(MemoryError):family60.validate_matching_member(parent,memory_budget_bytes=1)
    wrong=deepcopy(parent);wrong['parameters']['input_line_width_um']=float('nan')
    with pytest.raises(ValueError):family60.validate_matching_member(wrong)


def test_downstream_contracts_bind_descendant_and_reject_parent_proof(parent,child):
    from metaclaw_solvers.rfic_inverse.conditional_interface60 import validate_conditional_interface, MEMBER
    from metaclaw_solvers.rfic_inverse.conditional_material_contacts60 import compile_contact_contract
    from metaclaw_solvers.rfic_inverse.coupling60 import conditional_terminal_basis
    descriptor=family60.compile_matching_interface(child)
    validate_conditional_interface(descriptor,child)
    contract=compile_contact_contract(descriptor,child,frequency_hz=60e9)
    basis=conditional_terminal_basis(child,descriptor)
    assert contract['source_candidate_id']==child['candidate_id']
    assert contract['conditional_member']==family60.FAMILY_MEMBER
    assert contract['physical_qualification'] is False
    assert len(contract['primitive_provenance'])==241
    assert basis['contact_count']==26 and basis['native_terminal_count']==18
    assert basis['native_local_rank']==12 and basis['source_rank']==16
    assert basis['physical_interface_qualified'] is False
    with pytest.raises(ValueError):validate_conditional_interface(descriptor,parent)
    with pytest.raises(ValueError):validate_conditional_interface(compile_conditional_interface(parent),child)
    relabeled=deepcopy(descriptor);relabeled['member']=MEMBER
    with pytest.raises(ValueError):validate_conditional_interface(relabeled,child)
    changed=deepcopy(descriptor);changed['external_conductors'][0]['conductivity_S_m']*=2
    with pytest.raises(ValueError):validate_conditional_interface(changed,child)
