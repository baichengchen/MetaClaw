"""Closed, solver-neutral RFIC inverse-design contracts; no native dispatch."""
from __future__ import annotations

from copy import deepcopy
import math
import re

from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger

CAMPAIGN_SCHEMA = 'metahz.rfic-inverse-campaign/1'
PROPOSAL_SCHEMA = 'metahz.rfic-ado-proposal/1'
EVALUATION_SCHEMA = 'metahz.rfic-inverse-evaluation/1'
RESULT_SCHEMA = 'metahz.rfic-inverse-result/1'
READINESS_SCHEMA = 'metahz.rfic-inverse-readiness/1'
CAPABILITIES = ('native_transistor', 'physical_partition', 'pngf_multiport',
                'coupled_evaluator', 'ado_feedback', 'candidate_fields', 'physical_nonlinear')
STATUSES = frozenset({'rejected_input', 'rejected_geometry', 'unsupported_model', 'invalid_boundary',
    'queued', 'running', 'numerical_failure', 'model_limit_violation', 'completed_infeasible',
    'completed_feasible', 'cancelled', 'interrupted'})


def identifier(value, name='identifier'):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,127}', value):
        raise ValueError(f'Invalid {name}')
    return value


def closed(value, fields, name):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f'{name} requires exactly {sorted(fields)}')
    return value


def finite(value, name, *, lower=None, upper=None):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError(f'{name} outside admitted bounds')
    return value


def frequencies(value, name):
    if not isinstance(value, list) or not 1 <= len(value) <= 121:
        raise ValueError(f'{name} requires 1..121 frequencies')
    if any(type(v) is not int or not 1_000_000 <= v <= 100_000_000_000 for v in value):
        raise ValueError(f'{name} outside current admitted PNGF sample range')
    if value != sorted(set(value)):
        raise ValueError(f'{name} requires ordered unique frequencies')
    return value


def validate_specification(value):
    fields = ('gain_min_dB', 's11_max_dB', 's22_max_dB', 'mu_min', 'mu_prime_min',
              'dc_power_max_W', 'normalization')
    closed(value, fields, 'RF specification')
    for key in fields[:-1]:
        finite(value[key], key)
    if value['dc_power_max_W'] <= 0 or value['mu_min'] <= 0 or value['mu_prime_min'] <= 0:
        raise ValueError('Positive DC/stability limits required')
    closed(value['normalization'], ('gain_dB', 'reflection_dB', 'mu', 'DC_power_W'), 'Normalization')
    for key, number in value['normalization'].items():
        if finite(number, key) <= 0:
            raise ValueError('Normalization scales must be positive')
    return deepcopy(value)


def validate_search_space(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise ValueError('One to 32 admitted geometry parameters required')
    ids = set()
    for item in value:
        closed(item, ('id', 'object_id', 'kind', 'unit', 'minimum', 'maximum', 'step', 'initial'), 'Geometry parameter')
        identifier(item['id']); identifier(item['object_id'])
        if item['id'] in ids or item['unit'] != 'um' or item['kind'] not in {'width', 'length', 'edge_shift'}:
            raise ValueError('Duplicate or unsupported physical parameter')
        ids.add(item['id'])
        low, high, step = (finite(item[k], k) for k in ('minimum', 'maximum', 'step'))
        if high <= low or step <= 0:
            raise ValueError('Nonempty bounds and positive geometry step required')
        finite(item['initial'], 'initial', lower=low, upper=high)
    return deepcopy(value)


def validate_campaign(value):
    fields = ('schema', 'id', 'created_at', 'study_id', 'source_reference', 'source_results_inherited',
        'seed', 'partition', 'search_space', 'analysis', 'specification', 'engines', 'allocation',
        'search', 'numerical', 'ready_for_native_submission')
    closed(value, fields, 'Resolved RFIC campaign')
    if value['schema'] != CAMPAIGN_SCHEMA or value['source_results_inherited'] is not False:
        raise ValueError('Separate physical study without inherited source results required')
    for key in ('id', 'study_id', 'source_reference'):
        identifier(value[key], key)
    if value['ready_for_native_submission'] is not True:
        raise ValueError('Unresolved campaign cannot reach a native worker')
    for key in ('seed', 'partition', 'engines', 'numerical'):
        if not isinstance(value[key], dict) or not value[key]:
            raise ValueError(f'Resolved {key} is required')
    def no_placeholders(obj):
        if obj is None:
            raise ValueError('Unresolved null in executable campaign')
        if isinstance(obj, dict):
            for v in obj.values(): no_placeholders(v)
        elif isinstance(obj, list):
            for v in obj: no_placeholders(v)
    no_placeholders(value)
    validate_search_space(value['search_space'])
    validate_specification(value['specification'])
    a = closed(value['analysis'], ('search_frequencies_Hz', 'final_frequencies_Hz', 'guard_frequencies_Hz',
        'temperature_C', 'collector_supply_V', 'bias_supply_V', 'external_references_ohm', 'phase_convention'), 'Analysis')
    for key in ('search_frequencies_Hz', 'final_frequencies_Hz'):
        frequencies(a[key], key)
    if a['guard_frequencies_Hz']:
        frequencies(a['guard_frequencies_Hz'], 'guard frequencies')
    if a['external_references_ohm'] != [50.0, 50.0] or a['phase_convention'] != 'RMS_exp_positive_j_omega_t':
        raise ValueError('Only the declared 50-ohm RMS convention is admitted')
    finite(a['temperature_C'], 'temperature', lower=27, upper=27)
    finite(a['collector_supply_V'], 'collector', lower=1.2, upper=1.5)
    finite(a['bias_supply_V'], 'bias', lower=1.05, upper=1.15)
    s = closed(value['search'], ('maximum_rounds', 'proposals_per_batch', 'minimum_live_rounds',
        'stagnation_rounds', 'improvement_resolution', 'maximum_finalists', 'master_seed'), 'Search')
    for key in ('maximum_rounds', 'proposals_per_batch', 'minimum_live_rounds', 'stagnation_rounds', 'maximum_finalists'):
        if type(s[key]) is not int or s[key] <= 0:
            raise ValueError('Positive finite search limits required')
    if not 3 <= s['minimum_live_rounds'] <= s['maximum_rounds'] <= 32 or s['proposals_per_batch'] > 8 or s['maximum_finalists'] > 3:
        raise ValueError('Search exceeds the admitted finite campaign envelope')
    finite(s['improvement_resolution'], 'improvement resolution', lower=0)
    CampaignLedger.validate_allocation(value['allocation'])
    if value['allocation']['campaign_id'] != value['id']:
        raise ValueError('Allocation belongs to another campaign')
    yaml_io.dumps(value, max_bytes=2*1024*1024)
    return deepcopy(value)


def validate_proposal(value, *, parent_id, search_space, current_parameters):
    closed(value, ('schema', 'parent_candidate_id', 'hypothesis', 'operations'), 'ADO proposal')
    if value['schema'] != PROPOSAL_SCHEMA or value['parent_candidate_id'] != parent_id:
        raise ValueError('Proposal schema or parent is stale')
    if not isinstance(value['hypothesis'], str) or not 1 <= len(value['hypothesis']) <= 500:
        raise ValueError('Bounded physical design hypothesis required')
    operations = value['operations']
    if not isinstance(operations, list) or not 1 <= len(operations) <= 8:
        raise ValueError('One to eight physical edits required')
    grammar = {p['id']: p for p in validate_search_space(search_space)}
    parameters = dict(current_parameters)
    used = set()
    for operation in operations:
        closed(operation, ('parameter_id', 'value_um'), 'Physical edit')
        name = operation['parameter_id']
        if name not in grammar or name in used:
            raise ValueError('Unknown or duplicate editable parameter')
        used.add(name)
        p = grammar[name]
        number = finite(operation['value_um'], name, lower=p['minimum'], upper=p['maximum'])
        steps = (number - p['minimum']) / p['step']
        if abs(steps - round(steps)) > 1e-7:
            raise ValueError('Physical edit is off the admitted PDK grid')
        parameters[name] = number
    if parameters == current_parameters:
        raise ValueError('No-op physical candidate')
    return parameters


def proposal_schema(parent_id, search_space):
    return {'type': 'object', 'additionalProperties': False,
        'required': ['schema', 'parent_candidate_id', 'hypothesis', 'operations'], 'properties': {
        'schema': {'const': PROPOSAL_SCHEMA}, 'parent_candidate_id': {'const': parent_id},
        'hypothesis': {'type': 'string', 'maxLength': 500},
        'operations': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['parameter_id', 'value_um'],
            'properties': {'parameter_id': {'enum': [p['id'] for p in search_space]},
                           'value_um': {'type': 'number'}}}}}}

