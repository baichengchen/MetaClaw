"""Pure mappings for canonical component edits and native worker requests.

No second project store or revision authority lives here. The core must first
install the declared parameter catalog in an explicit component-model variant.
Development footprint dimensions can never become device electrical values.
"""
from __future__ import annotations

from copy import deepcopy
from metaclaw_core.rfdesign import units
from metaclaw_core.rfdesign.design import instance_by_id, effective_parameters
from . import amplifier, phase_cell, records, switch_native

# Neutral core is the single catalog authority; adapters retain worker conversion.
from metaclaw_core.rfdesign.component_models import catalog

FIELDS = {kind: tuple((row['parameter'], row['worker_parameter'], row['unit'],
    row['quantity_kind'], row['worker_per_canonical_scale'],
    row['default']['value'] * row['worker_per_canonical_scale'])
    for row in catalog(kind)['parameters']) for kind in ('amplifier', 'phase_cell')}


def _instance(project,component_id):
    inst=instance_by_id(project['design'],component_id)
    kind='amplifier' if component_id.startswith('pa_') else 'phase_cell' if component_id.startswith('pc_') else None
    if kind is None: raise ValueError('Only pa_ch_NN and pc_ch_NN are native component mappings')
    return inst,kind


def native_request(project, component_id, frequencies_hz, *, state=None):
    inst,kind=_instance(project,component_id)
    binding=project['design']['masters'][inst['master_id']].get('model_binding', {})
    if (binding.get('model_variant') != catalog(kind)['model_variant']
            or binding.get('component_kind') != kind or binding.get('physical_qualified') is not False):
        raise records.Blocked([records.blocker('COMPONENT_MODEL_PARAMETERS_UNBOUND',
            'An explicit canonical compact-fixture model binding is required',
            repair_action='Bind the reviewed component model through a canonical design transaction',
            affected_scope=component_id, owner='foundation')])
    canonical=effective_parameters(project['design'],inst['master_id'],component_id)
    missing=[row[0] for row in FIELDS[kind] if row[0] not in canonical]
    if missing:
        raise records.Blocked([records.blocker('COMPONENT_MODEL_PARAMETERS_UNBOUND',
            'Canonical process component lacks: '+', '.join(missing),
            repair_action='Install the explicit IHP compact-fixture component catalog through a core design revision',
            affected_scope=component_id,owner='foundation')])
    p={}
    for name,worker,unit,qkind,scale,_ in FIELDS[kind]:
        quantities=deepcopy(project['design']['masters'][inst['master_id']]['parameters'])
        quantities.update(inst['overrides'])
        value=units.validate_quantity(quantities[name],kind=qkind)
        p[worker]=value['value']*scale
        if worker.endswith('_fingers'):
            if p[worker]!=round(p[worker]): raise ValueError('Finger count must be integral')
            p[worker]=int(p[worker])
    base=dict(architecture=project['architecture'],design_revision_id=project['revision']['design_revision_id'],component_id=component_id)
    if kind=='amplifier':
        request=dict(base,schema=records.REQUEST_SCHEMA,component=kind,channel_id=inst['channel_id'],parameters=p,
                     analysis={'kind':'small_signal','frequencies_hz':list(frequencies_hz)})
        amplifier._parameters(request)
        return request
    if state is None: raise ValueError('Phase-cell native characterization requires explicit state 0 or 1')
    return switch_native.validate(dict(base,kind='phase_cell',state=state,parameters=p,frequencies_hz=list(frequencies_hz)))


def candidate_transaction(project, component_id, worker_parameters, *, idempotency_key):
    inst,kind=_instance(project,component_id)
    fields={row[1]:row for row in FIELDS[kind]}
    if not worker_parameters or not set(worker_parameters)<=set(fields):
        raise ValueError('Candidate edits must name known component parameters')
    operations=[]
    for worker in sorted(worker_parameters):
        name,_,unit,qkind,scale,_=fields[worker]
        operations.append(dict(op='set_parameter',scope='instance',entity_id=component_id,parameter=name,
                               value=units.quantity(worker_parameters[worker]/scale,unit,qkind)))
    return {'expected_revision_id':project['revision']['design_revision_id'],
            'idempotency_key':idempotency_key,'operations':operations}


def iteration_plan(project, component_id, candidates, frequencies_hz):
    """Reviewable finite costs before a runtime reserves any native attempts."""
    _,kind=_instance(project,component_id)
    if not isinstance(candidates,list) or not 1<=len(candidates)<=32:
        raise ValueError('One to 32 explicitly enumerated candidates required')
    records.frequencies(list(frequencies_hz),maximum=32)
    transactions=[candidate_transaction(project,component_id,p,idempotency_key=f'component_candidate_{i:03d}') for i,p in enumerate(candidates)]
    per=1 if kind=='amplifier' else 2
    return {'component_id':component_id,'design_revision_id':project['revision']['design_revision_id'],
            'candidate_transactions':transactions,'candidate_count':len(candidates),
            'native_attempts_per_candidate':per,'native_attempt_ceiling':len(candidates)*per,
            'family':'array_amplifier' if kind=='amplifier' else switch_native.FAMILY,
            'per_attempt_timeout_seconds':120,'host_memory_ceiling_bytes':4*1024**3,'gpu_bytes':0,
            'model_calls':0,'fresh_budget_required':True,'replay_cost_native_attempts':0,
            'resume_rule':'Persist candidate transaction, immutable revision and both state run IDs; never relaunch a completed attempt',
            'objective_source':'System requirements with explicit quantity scaling; no language-model RF estimates',
            'acceptance_scope':'Device-circuit exploratory fixture, not extracted RFIC qualification'}
