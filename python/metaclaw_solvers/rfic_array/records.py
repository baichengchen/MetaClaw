"""Worker-envelope helpers for the array process package.

Enums, quantities, the wave definition, ``MetricResult`` construction and
requirement evaluation all come from the neutral ``metaclaw_core.rfdesign``
package; nothing here redefines them. This module only adds the internal
request/result envelope that root maps to core records.
"""
from __future__ import annotations

import math
import json
from decimal import Decimal

import numpy as np

from metaclaw_core.rfdesign import budget, units
from metaclaw_core.rfdesign import records as core
from metaclaw_core.rfdesign.conventions import CHANNEL_IDS
from metaclaw_core.rfdesign.waves import WAVE_DEFINITION

REQUEST_SCHEMA = 'metahz.rfic-array-request/1'
RESULT_SCHEMA = 'metahz.rfic-array-result/1'
PLAN_SCHEMA = 'metahz.rfic-array-analysis-plan/1'
ARCHITECTURES = core.ARCHITECTURES
EVIDENCE_DOMAINS = core.EVIDENCE_DOMAINS
PHASOR_CONVENTION = 'exp(+j omega t), RMS, current into component'
HASH_BINDING = 'not_computed'
EVALUATION_POLICY = 'rfic-sampled-cases/v3'


class Blocked(RuntimeError):
    """A request that cannot run for named missing dependencies (job state ``blocked``)."""

    def __init__(self, blockers):
        self.blockers = list(blockers)
        super().__init__('; '.join(item['code'] for item in self.blockers))


def blocker(code, explanation, *, repair_action, affected_scope, owner):
    return {'code': code, 'explanation': explanation, 'repair_action': repair_action,
            'affected_scope': affected_scope, 'owner': owner}


def number(value, name, *, low=None, high=None):
    """Finite real number; booleans and strings are never numbers."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    result = float(value)
    if (low is not None and result < low) or (high is not None and result > high):
        raise ValueError(f'{name} must lie within [{low}, {high}]')
    return result


def transport(value):
    """Finite JSON/YAML scalars; complex numbers become ``{re, im}``."""
    if isinstance(value, np.ndarray):
        return transport(value.tolist())
    if isinstance(value, np.generic):
        return transport(value.item())
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError('Nonfinite complex value')
        return core.complex_record(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('Nonfinite value; use null with a validity and reason')
        return value
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('Record keys must be strings')
        return {key: transport(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [transport(item) for item in value]
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError(f'Unsupported record type: {type(value).__name__}')


def coverage_ref(conditions):
    """Version2 case identity. Every condition survives without display rounding.

    Decimal text preserves the supplied finite number's round-trip value; typed
    leaves distinguish a string from a number. This does not repair historical
    rounded identities or add physical evidence to them.
    """
    def canonical(value):
        if type(value) in (int, float):
            number(value, 'coverage condition')
            decimal = Decimal(str(value))
            text=format(decimal,'f')
            if '.' in text:text=text.rstrip('0').rstrip('.')
            return ['number', text if decimal else '0']
        if isinstance(value, str):return ['text', value]
        if isinstance(value, dict) and all(isinstance(k,str) and k for k in value):
            return {k:canonical(v) for k,v in sorted(value.items())}
        if isinstance(value, (list, tuple)):return [canonical(v) for v in value]
        raise ValueError('Coverage conditions require finite numbers, strings or structured axes')
    if not isinstance(conditions,dict):raise ValueError('Coverage conditions must be a mapping')
    return 'v2:' + json.dumps(canonical(conditions),ensure_ascii=True,separators=(',',':'))


def metric(metric_id, value, unit, kind, *, evidence_domain, conditions, validity='valid', reason_code=None):
    """Core ``MetricResult`` plus its analysis conditions; an undefined value is null, never NaN."""
    if evidence_domain not in EVIDENCE_DOMAINS:
        raise ValueError('Unknown evidence domain')
    if validity == 'valid':
        if reason_code is not None:
            raise ValueError('A valid metric carries no reason code')
        if isinstance(value,np.generic):value=value.item()
        value = units.quantity(number(value, metric_id), unit, kind)
    record = budget.metric_result(metric_id, value, validity,
                                  {'evidence_domain': evidence_domain, 'hash_binding': HASH_BINDING},
                                  coverage_ref(conditions), reason_code)
    record.setdefault('reason_code', None)
    return dict(record, unit=unit, quantity_kind=kind, evidence_domain=evidence_domain,
                conditions=transport(conditions))


def requirement_evaluation(requirement, metrics, *, expected_cases=None):
    """Sampled requirement check against cases frozen independently of results.

    Adapters supply original-request cases for this metric. Legacy callers with
    no manifest cannot PASS. An explicitly scoped subset may exclude exploratory
    points; other unexpected or duplicate cases are rejected. Continuous-band
    acceptance requires a separate interval certificate, unavailable here.
    """
    budget.validate_requirement(requirement)
    matching = [item for item in metrics if item['metric_id'] == requirement['metric']]
    def unavailable(reason):
        return {'requirement_id':requirement['id'],'outcome':'not_evaluated',
                'reason_code':reason,'metric_result_ids':[],'coverage_complete':False,
                'evaluation_policy':EVALUATION_POLICY}
    if expected_cases is None:return unavailable('FROZEN_CASE_MANIFEST_REQUIRED')
    if not isinstance(expected_cases,(list,tuple)) or not 1<=len(expected_cases)<=16384:
        raise ValueError('Frozen expected cases must be a nonempty bounded list')
    expected=[dict(case) for case in expected_cases]
    original_refs=[coverage_ref(case) for case in expected]
    if len(set(original_refs))!=len(original_refs):raise ValueError('Duplicate frozen case')
    if any(not str(item.get('coverage_ref','')).startswith('v2:') for item in matching):
        return unavailable('LEGACY_CASE_IDENTITY_UNQUALIFIED')
    if any(item['coverage_ref']!=coverage_ref(item['conditions']) for item in matching):
        raise ValueError('Metric case identity differs from its conditions')
    # Every required domain is an obligation, not a menu of interchangeable labels.
    # This adapter carries one domain per metric; multi-domain admission belongs
    # to the trusted claims adapter and cannot be assembled from different cases.
    required_domains=set(requirement['required_evidence'])
    observed = sorted({item['evidence_domain'] for item in matching})
    unsupported=required_domains-set(EVIDENCE_DOMAINS)
    if unsupported:
        return dict(unavailable('UNSUPPORTED_REQUIRED_EVIDENCE'),unsupported_evidence_domains=sorted(unsupported))
    if any(item['evidence_domain'] not in EVIDENCE_DOMAINS or
           not required_domains <= {item['evidence_domain']} for item in matching):
        return dict(unavailable('EVIDENCE_DOMAIN_INSUFFICIENT'),observed_evidence_domains=observed,
                    required_evidence=list(requirement['required_evidence']))
    targets = requirement['target'] if requirement['comparator'] == 'between' else [requirement['target']]
    canonical = {(q['unit'],q['quantity_kind']) for target in targets if target is not None
                 for q in [units.validate_quantity(target)]}
    for item in matching:
        semantic=(item['unit'],item['quantity_kind'])
        if canonical and semantic not in canonical:
            raise ValueError('Requirement and metric need identical canonical units and quantity kinds')
        if item['value'] is not None:
            q=units.validate_quantity(item['value'])
            if not core.same(q,item['value']):raise ValueError('Metric value must be an exact canonical quantity')
            if (q['unit'],q['quantity_kind'])!=semantic:raise ValueError('Metric quantity metadata mismatch')
    scope=requirement['scope']
    if 'frequency_band_hz' in scope:
        lower,upper=scope['frequency_band_hz']
        expected=[case for case in expected if lower<=case.get('frequency_hz',-math.inf)<=upper]
        matching=[item for item in matching if lower<=item['conditions'].get('frequency_hz',-math.inf)<=upper]
        if not expected:return unavailable('NO_FROZEN_CASES_IN_BAND')
    # Scope axes narrow/extend the request domain independently of returned data.
    for source_key,axis in [('frequencies_hz','frequency_hz'),('corner_ids','corner'),
                            ('component_ids','component_id'),('beam_request_ids','beam_request_id')]:
        if source_key not in scope:continue
        values=scope[source_key]
        if not values:raise ValueError('Empty mandatory scope axis')
        bases={coverage_ref({k:v for k,v in case.items() if k!=axis}):
               {k:v for k,v in case.items() if k!=axis} for case in expected}
        if len(bases)*len(values)>16384:raise ValueError('Frozen scope exceeds case ceiling')
        expected=[dict(base,**{axis:value}) for base in bases.values() for value in values]
        matching=[item for item in matching if item['conditions'].get(axis) in values]
    if 'conditions' in scope:
        # No guessed predicates: only exact declared condition equality is supported.
        filters=scope['conditions']
        if not isinstance(filters,dict):raise ValueError('Scope conditions require exact named values')
        coverage_ref(filters)
        expected=[dict(case,**filters) for case in expected]
        matching=[item for item in matching if all(item['conditions'].get(k)==v for k,v in filters.items())]
    required=list(dict.fromkeys(coverage_ref(case) for case in expected))
    samples = [{'coverage_id': item['coverage_ref'], 'validity': item['validity'],
                'value': None if item['value'] is None else item['value']['value'],
                'reason_code': item['reason_code'], 'metric_result_id': item['metric_id']} for item in matching]
    result = budget.evaluate_requirement(requirement, samples, required)
    if 'frequency_band_hz' in scope and result['outcome']=='pass':
        result.update(outcome='inconclusive',reason_code='CONTINUOUS_BAND_CERTIFICATE_REQUIRED',coverage_complete=False)
    result['evaluation_policy']=EVALUATION_POLICY
    result['required_case_ids']=required
    result['missing_case_ids']=[case for case in required if case not in {s['coverage_id'] for s in samples if s['validity']=='valid'}]
    result.setdefault('reason_code', None)
    return result


def frequencies(value, *, maximum=64):
    """Ordered unique finite positive frequencies in Hz."""
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= maximum:
        raise ValueError(f'1..{maximum} analysis frequencies are required')
    result = [number(item, 'frequency_hz') for item in value]
    if any(item <= 0 for item in result) or any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError('Frequencies must be positive and strictly increasing')
    return result


def validate_request(request, component):
    """Closed request admission shared by both component adapters."""
    required = {'schema', 'component', 'architecture', 'design_revision_id', 'component_id', 'parameters', 'analysis'}
    optional = {'channel_id', 'requirements'}
    if not isinstance(request, dict) or not required <= set(request) or set(request) - required - optional:
        raise ValueError('Request fields differ from the closed array request')
    if request['schema'] != REQUEST_SCHEMA or request['component'] != component:
        raise ValueError('Unsupported request schema or component')
    if request['architecture'] not in ARCHITECTURES:
        raise ValueError('architecture must be monolithic_on_die or single_die_aip')
    for key in ('design_revision_id', 'component_id'):
        if not isinstance(request[key], str) or not core.IDENTIFIER.match(request[key]):
            raise ValueError(f'{key} must be a core entity identifier')
    channel = request.get('channel_id')
    if channel is not None and channel not in CHANNEL_IDS:
        raise ValueError('channel_id must be null (master) or ch_00..ch_15')
    if not isinstance(request['parameters'], dict) or not isinstance(request['analysis'], dict):
        raise ValueError('parameters and analysis must be mappings')
    if not isinstance(request.get('requirements', []), list):
        raise ValueError('requirements must be a list of core Requirement records')
    return request


def network_record(frequencies_hz, s_matrix, port_order, reference_ohm):
    s = np.asarray(s_matrix, dtype=complex)
    if s.shape != (len(frequencies_hz), len(port_order), len(port_order)) or not np.all(np.isfinite(s)):
        raise ValueError('Complete finite S[f, out, in] required')
    return {'frequencies_hz': [float(f) for f in frequencies_hz], 'port_order': list(port_order),
            'reference_impedance_ohm': [float(reference_ohm)] * len(port_order),
            'wave_definition': WAVE_DEFINITION, 'phasor_convention': PHASOR_CONVENTION,
            'matrix_index_order': 'S[frequency, outgoing_port, incident_port]', 's': transport(s)}
