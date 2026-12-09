"""Canonical passive matching descendants with actual proposal-parent lineage.

This admits geometry construction, not its DRC, model attribution, Maxwell bank
or physical interfaces. A changed mesh/source/support still requires a new bank.
The historical S1 conditional compiler remains restricted to its original ID.
"""
from copy import deepcopy
import json

from metaclaw_core.rfic_inverse_contract import validate_proposal
from .contract60 import validate_scene, validate_specification
from .design60 import (SEARCH_SPACE, LOCAL_ACCESS_REVISION, compile_local_access_candidate60,
                       validate_parameters, _identity)
from .conditional_interface60 import _admit_tree, _compile_interface, _exact, MEMBER

FAMILY_MEMBER = 'matching-descendant-transparent-halo0p5-depth1-v1'
_IDENTITY = {'candidate_id', 'parent_candidate_id', 'lineage'}


def _canonical(parameters, identity):
    return compile_local_access_candidate60(parameters, candidate_id=identity,
        source_candidate_id='compiler60_unique', original_candidate_id='compiler60_seed')


def validate_matching_member(scene, *, memory_budget_bytes=256*2**20):
    """Replay all physical inputs through the current deterministic compiler.

    Causal lineage/IDs and a separately retained technology source-review record
    are metadata. Two identified historical prose encoding errors are compared
    as their intended en dash. No qualification flag, extra field, edited
    device, bias, stack, source, port or background can bypass reconstruction.
    """
    _admit_tree(scene,memory_budget_bytes)
    validate_scene(scene)
    _identity(scene['candidate_id'],'candidate_id')
    if scene.get('revision')!=LOCAL_ACCESS_REVISION or scene.get('search_space')!=SEARCH_SPACE:
        raise ValueError('Exact local-access matching family required')
    parameters=validate_parameters(scene['parameters'])
    if set(scene['parameters'])!=set(parameters):
        raise ValueError('Every frozen matching parameter must be explicit')
    reference=_canonical(parameters,scene['candidate_id'])
    if set(scene)!=set(reference):
        raise ValueError('Unknown or missing canonical scene fields')
    for key in set(reference)-_IDENTITY:
        actual=scene[key];expected=reference[key]
        if key=='technology':
            actual=deepcopy(actual);expected=deepcopy(expected)
            actual['source_review']=None;expected['source_review']=None
            # The original native scene stores UTF8 en dashes decoded as
            # CP1252 at exactly these two descriptive paths. Do not alter the
            # retained scene, broad-normalize prose, or ignore policy edits.
            for value in (actual,expected):
                notes=value['boundary_qualification_plan']['calibration_sequence']
                notes[2]=notes[2].replace('â€“','–')
                value['unresolved'][3]=value['unresolved'][3].replace('â€“','–')
        if not _exact(actual,expected):
            raise ValueError('Physical matching-family reconstruction differs: '+key)
    return scene


def compile_matching_descendant(parent, proposal, *, candidate_id, source,
                                model_receipt=None, specification=None,
                                memory_budget_bytes=256*2**20):
    """Compile a legal real edit; never inherit evidence or substitute parent IDs.

    An S1 receipt is checked against the exact raw reply/request, but cannot
    itself prove that a model executed. That authority remains the owned model
    process and its immutable ledger. Deterministic controls have distinct
    attribution and must never carry an S1 label or receipt.
    """
    validate_matching_member(parent,memory_budget_bytes=memory_budget_bytes)
    _identity(candidate_id,'candidate_id')
    if candidate_id in {parent['candidate_id'],'compiler60_unique','compiler60_seed'}:
        raise ValueError('A distinct physical candidate identity is required')
    if source not in {'actual_corrective_S1','deterministic_control'}:
        raise ValueError('Explicit S1 or deterministic control source required')
    parameters=validate_proposal(proposal,parent_id=parent['candidate_id'],
        search_space=SEARCH_SPACE,current_parameters=parent['parameters'])
    if source=='actual_corrective_S1':
        _admit_model_receipt(model_receipt,parent,proposal,specification)
    elif model_receipt is not None:
        raise ValueError('A deterministic control cannot carry model attribution')
    child=_canonical(parameters,candidate_id)
    # Compiler revisions are construction stages, not the design's causal parent.
    child['parent_candidate_id']=parent['candidate_id']
    child['lineage']=dict(source=source,parent_candidate_id=parent['candidate_id'],
        parent_revision=parent['revision'],proposal=deepcopy(proposal),
        geometry_changed=True,evidence_inherited=False,
        compiler_revision_chain=['ihp-sg13g2-60ghz-physical-compiler-v1',
            'ihp-sg13g2-60ghz-physical-compiler-v2',LOCAL_ACCESS_REVISION],
        feedback_evaluation_ids=deepcopy(model_receipt['feedback_evaluation_ids']) if model_receipt else [],
        model_receipt=deepcopy(model_receipt),model_execution_verified_here=False)
    child['technology']=deepcopy(parent['technology'])
    old={s['id']:s for s in parent['layout']['flattened_shapes']}
    new={s['id']:s for s in child['layout']['flattened_shapes']}
    if old.keys()!=new.keys():raise ValueError('Matching family must preserve the original shape identities')
    changed=[identity for identity in old if not _exact(old[identity],new[identity])]
    if not changed:raise ValueError('Parameter edit changed no actual physical geometry')
    editable={p['object_id'] for p in SEARCH_SPACE}
    if any(old[k]['ownership']!='em' or not any(k.startswith(prefix) for prefix in editable) for k in changed):
        raise ValueError('Matching proposal changed a protected physical object')
    child['lineage']['changed_shape_ids']=changed
    validate_scene(child)
    return child


def _admit_model_receipt(receipt,parent,proposal,specification):
    from .sft60 import ADAPTER, ADAPTER_RUN, decode_physical_reply
    from pathlib import Path
    if specification is None:raise ValueError('Frozen S1 proposal specification is required')
    validate_specification(specification)
    if not isinstance(receipt,dict) or receipt.get('schema')!='metahz.rfic-sft-physical-request/1':
        raise ValueError('Actual retained S1 request receipt required')
    binding=receipt.get('binding',{})
    if (binding.get('adapter_run')!=ADAPTER_RUN or binding.get('loaded_as')!='S1'
        or Path(binding.get('adapter',''))!=ADAPTER or binding.get('trainable') is not False
        or receipt.get('parent_candidate_id')!=parent['candidate_id']
        or receipt.get('training') is not False):
        raise ValueError('S1 checkpoint, parent or training attribution differs')
    response=receipt.get('response',{})
    if (response.get('model')!='S1' or response.get('terminal_eos') is not True
        or response.get('truncated') is not False or response.get('deadline_reached') is not False):
        raise ValueError('S1 completion is incomplete or belongs to another model')
    decoded,_=decode_physical_reply(response.get('text'))
    if not _exact(decoded,proposal):raise ValueError('Proposed edit differs from the raw S1 response')
    request=receipt.get('request')
    if (not isinstance(request,list) or len(request)!=2 or request[0].get('role')!='system'
        or request[1].get('role')!='user'):
        raise ValueError('Original two-message S1 prompt required')
    prompt=json.loads(request[1]['content'])
    if (prompt.get('parent_candidate_id')!=parent['candidate_id']
        or prompt.get('current_parameters')!=parent['parameters']
        or prompt.get('physical_parameters')!=SEARCH_SPACE
        or prompt.get('fixed_specification')!=specification):
        raise ValueError('Raw S1 prompt differs from the actual parent or frozen specification')
    feedback=prompt.get('numerical_feedback')
    if not isinstance(feedback,list) or len(feedback)>8:
        raise ValueError('Bounded original feedback is required')
    ids=[r.get('id') for r in feedback if isinstance(r,dict)]
    if (len(ids)!=len(feedback) or any(not isinstance(v,str) or not v for v in ids)
        or len(set(ids))!=len(ids) or ids!=receipt.get('feedback_evaluation_ids')):
        raise ValueError('Original feedback references differ from the model receipt')


def compile_matching_interface(scene, *, memory_budget_bytes=256*2**20):
    """Explicit conditional family construction; no source ID impersonation."""
    validate_matching_member(scene,memory_budget_bytes=memory_budget_bytes)
    result=_compile_interface(scene,memory_budget_bytes=memory_budget_bytes)
    result['member']=FAMILY_MEMBER
    result['interface_policy_revision']=MEMBER
    return result


def validate_matching_interface(record,scene,*,memory_budget_bytes=256*2**20):
    _admit_tree(record,memory_budget_bytes)
    if not _exact(record,compile_matching_interface(scene,memory_budget_bytes=memory_budget_bytes)):
        raise ValueError('Conditional matching descriptor differs from canonical reconstruction')
    return record


def connectivity_intent(scene):
    """Fixed-family strict LVS intent; never an executable RF/DC model.

    The independent PDK extractor uses global-axis emitter dimensions and one
    continuous-pwell connectivity net. Neither convention changes the actual
    compact devices or the separately extracted finite substrate network.
    """
    validate_matching_member(scene)
    return '''* Fixed physical60 matching family; connectivity-only, never simulate.
* Actual six devices and placement fixed by canonical geometry reconstruction.
* PDK extraction uses global-axis emitter dimensions and continuous pwell VSS.
.subckt rfic60 RF_IN RF_OUT VBIAS VCC VSS
Q1 VCC B VSS VSS npn13G2 Nx=10 we=900n le=70n m=1
CCIN RF_IN VBIAS VSS rfcmim w=7u l=7u wfeed=3u m=1
CCBYP B VBIAS VSS rfcmim w=8.2u l=8.2u wfeed=3u m=1
CCOUT VCC RF_OUT VSS rfcmim w=8.2u l=8.2u wfeed=3u m=1
RRSTAB B VBIAS VSS rhigh w=.5u l=1.72u b=0 ps=0 m=1
RTAP VSS VSS ptap1 w=2u l=2u A=4p P=8u
.ends rfic60
'''
