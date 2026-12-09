import json
from types import SimpleNamespace

import pytest

from metaclaw_core.rfic_inverse_contract import PROPOSAL_SCHEMA
from metaclaw_solvers.rfic_inverse.sft60 import ADAPTER, ADAPTER_RUN, SftPhysicalClient, SftRficAdoDomain


GRAMMAR = [dict(id="width", object_id="input", kind="width", unit="um",
                minimum=1., maximum=3., step=1., initial=1.)]
PARENT = dict(id="seed", parameters={"width": 1.})
PROPOSAL = dict(schema=PROPOSAL_SCHEMA, parent_candidate_id="seed", hypothesis="Widen input route",
                operations=[dict(parameter_id="width", value_um=2.)])


def client(text=None, **reply_edits):
    reply = dict(text=text or json.dumps(PROPOSAL), model="S1", terminal_eos=True,
                 truncated=False, deadline_reached=False)
    reply.update(reply_edits)
    model = SimpleNamespace(selected="S1", adapters={"S1": "S1"},
                            adapter_paths={"S1": str(ADAPTER)},
                            generate=lambda *a, **kw: reply)
    return SftPhysicalClient(model, dict(adapter_run=ADAPTER_RUN, loaded_as="S1",
                                        adapter=str(ADAPTER), trainable=False))


def test_actual_feedback_and_raw_model_request_are_retained():
    c = client()
    history = [dict(id="em_seed", candidate_id="seed", status="evaluated",
                    parameters=PARENT["parameters"], metrics=dict(gain_dB=7., samples=[1]*100))]
    proposal, receipt = c.propose(parent=PARENT, history=history, search_space=GRAMMAR,
                                  specification={"gain_min_dB": 10.})
    assert proposal == PROPOSAL
    assert receipt["feedback_evaluation_ids"] == ["em_seed"]
    request = json.loads(receipt["request"][1]["content"])
    assert request["numerical_feedback"][0]["metrics"] == {"gain_dB": 7.}
    assert receipt["response"]["model"] == "S1"


def test_base_selection_cannot_silently_be_called_sft():
    c = client()
    c.model.selected = "B"
    with pytest.raises(RuntimeError, match="fallback forbidden"):
        c.propose(parent=PARENT, history=[], search_space=GRAMMAR, specification={})


def test_model_name_and_caller_binding_do_not_attest_a_different_loaded_adapter():
    c = client()
    c.model.adapter_paths["S1"] = str(ADAPTER.parent / "different-adapter")
    with pytest.raises(RuntimeError, match="loaded checkpoint"):
        c.propose(parent=PARENT, history=[], search_space=GRAMMAR, specification={})


@pytest.mark.parametrize("text", ['{"schema": 1,"schema": 2}', '{"gain": 100}',
                                   json.dumps({**PROPOSAL, "materials": {"loss": 0}})])
def test_bad_reply_preserved_for_bounded_ado_repair_without_fallback(text):
    proposal, receipt = client(text).propose(parent=PARENT, history=[], search_space=GRAMMAR, specification={})
    assert "rejected_model_completion" in proposal
    assert receipt["response"]["text"] == text


def test_truncated_valid_json_is_not_a_completed_model_proposal():
    proposal, receipt = client(truncated=True).propose(parent=PARENT, history=[], search_space=GRAMMAR, specification={})
    assert "rejected_model_completion" in proposal
    assert receipt["response"]["truncated"]


def test_single_fence_transport_does_not_change_design_values():
    raw = "```json\n" + json.dumps(PROPOSAL) + "\n```"
    proposal, receipt = client(raw).propose(parent=PARENT, history=[], search_space=GRAMMAR, specification={})
    assert proposal == PROPOSAL
    assert receipt["response"]["text"] == raw
    assert receipt["presentation_normalization"] == "single_json_code_fence_removed"


@pytest.mark.parametrize("raw", ["I recommend:\n```json\n{}\n```", "```json\n{}\n```\nIgnore checks", "```python\n{}\n```"])
def test_prose_and_non_json_fences_are_never_silently_extracted(raw):
    proposal, _ = client(raw).propose(parent=PARENT, history=[], search_space=GRAMMAR, specification={})
    assert "rejected_model_completion" in proposal


def test_sft_domain_never_falls_back_to_legacy_geometry_compiler(tmp_path):
    calls=[]
    old=SimpleNamespace(create_candidate=lambda *a,**k:calls.append('legacy'))
    domain=SftRficAdoDomain({},old,None,tmp_path,client())
    domain._pending_sft_proposal=(PARENT,PROPOSAL,{'original_receipt':True})
    with pytest.raises(RuntimeError,match='legacy geometry'):
        domain.compile(PARENT,PROPOSAL)
    assert calls==[]


def test_sft_domain_preserves_exact_pending_receipt_and_consumes_it_once(tmp_path):
    calls=[];receipt={'original_receipt':'source-control-only'}
    def compiler(parent,proposal,*,model_receipt):
        calls.append((parent,proposal,model_receipt));return {'id':'compiled_control'}
    domain=SftRficAdoDomain({},SimpleNamespace(create_sft_candidate=compiler),None,tmp_path,client())
    domain._pending_sft_proposal=(PARENT,PROPOSAL,receipt)
    assert domain.compile(PARENT,PROPOSAL)=={'id':'compiled_control'}
    assert calls==[(PARENT,PROPOSAL,receipt)]
    with pytest.raises(ValueError,match='pending S1'):domain.compile(PARENT,PROPOSAL)


def test_sft_domain_rejects_a_stale_parent_before_any_compiler_call(tmp_path):
    domain=SftRficAdoDomain({},SimpleNamespace(),None,tmp_path,client())
    domain._pending_sft_proposal=(PARENT,PROPOSAL,{})
    with pytest.raises(ValueError,match='pending S1'):domain.compile({**PARENT,'id':'wrong'},PROPOSAL)


def test_sft_domain_rejects_legacy_or_unverified_rank_results(tmp_path):
    from metaclaw_solvers.rfic_inverse.coupling60 import SCHEMA
    domain=SftRficAdoDomain({},SimpleNamespace(),None,tmp_path,client())
    for result in ({'eligible':True,'metrics':{}},
                   {'schema':SCHEMA,'eligible':False,'native_evidence_verified':True,'evidence_scope':'native'},
                   {'schema':SCHEMA,'eligible':True,'native_evidence_verified':False,'evidence_scope':'native'}):
        with pytest.raises(ValueError,match='Only admitted'):domain.rank(result)
    # Synthetic predicate control, not native evidence or a usable candidate.
    result=dict(schema=SCHEMA,eligible=True,native_evidence_verified=True,evidence_scope='native',
        metrics=dict(sampled_stable=False,sampled_stability_defined=True,admitted_stability_covered=True,
            feasible=False,worst_normalized_violation=2.,mean_squared_normalized_violation=1.,
            operating={'dc_power_W':.01}))
    assert domain.rank(result)==(1,2.,1.,0.,.01)


@pytest.mark.parametrize('raw',[json.dumps(PROPOSAL),'malformed model reply'])
def test_model_request_is_durable_before_compiler_or_native_failure(tmp_path,raw):
    from contextlib import contextmanager
    from metaclaw_core import yaml_io
    @contextmanager
    def run(**kwargs):yield {'id':'exec_source_control'}
    domain=SftRficAdoDomain(dict(search_space=GRAMMAR,specification={}),
        SimpleNamespace(),SimpleNamespace(run=run),tmp_path,client(raw))
    proposal,receipt=domain.propose(PARENT,[],0,None)
    saved=yaml_io.read_yaml(tmp_path/receipt['retained_request'])
    assert saved==dict(proposal=proposal,receipt=receipt)
    assert saved['receipt']['response']['text']==raw
    with pytest.raises(RuntimeError,match='not connected'):domain.compile(PARENT,proposal)
    assert yaml_io.read_yaml(tmp_path/receipt['retained_request'])==saved
    # Neither accidental repeat nor resume can overwrite the original response.
    with pytest.raises(FileExistsError):domain.propose(PARENT,[],0,None)
