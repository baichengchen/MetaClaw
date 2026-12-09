"""Command 01 budgets and requirement semantics.

Scalar budgets here are *analytical allocations* that initialize targets and
explain losses; they never replace the assembled network solution. Requirement
outcome, metric validity and job state are separate enums.
"""
from __future__ import annotations

import math

from .records import (METRIC_VALIDITY, REQUIREMENT_OUTCOMES, RfDesignError, closed,
                      finite_number, identifier)
from .units import db_from_power_ratio, dbm_from_watts, validate_quantity, watts_from_dbm

COMPARATORS = ('le', 'ge', 'between', 'equals')
ROLES = ('hard_constraint', 'objective', 'reported_only')
ORIGINS = ('user', 'derived_budget', 'provisional_engineering')
STATISTICS = ('pointwise', 'worst_case', 'mean', 'percentile')

BUDGET_PLANES = ('external_rf_input', 'distribution_branch_output', 'phase_cell_output',
                 'amplifier_output', 'antenna_feed')


def ideal_split_loss_db(ways):
    """Allocation of input power among equal branches; not dissipative loss."""
    if type(ways) is not int or ways < 1:
        raise RfDesignError('OUT_OF_DOMAIN', 'branch count must be a positive integer', 'ways')
    return db_from_power_ratio(ways)


def branch_power_budget(input_power_dbm, *, ways=16, distribution_excess_loss_db,
                        phase_cell_loss_db, amplifier_gain_db, transition_loss_db):
    """P_feed = P_in - L_split - L_dist - L_phase + G_amp - L_transition (matched small signal).

    Returns the power at every physical reference plane so a feed target is
    never compared with a device limit defined at another plane.
    """
    values = {'input_power_dbm': input_power_dbm,
              'distribution_excess_loss_db': distribution_excess_loss_db,
              'phase_cell_loss_db': phase_cell_loss_db, 'amplifier_gain_db': amplifier_gain_db,
              'transition_loss_db': transition_loss_db}
    for key, value in values.items():
        values[key] = finite_number(value, key)
    for key in ('distribution_excess_loss_db', 'phase_cell_loss_db', 'transition_loss_db'):
        if values[key] < 0:
            raise RfDesignError('OUT_OF_DOMAIN', 'a passive loss allocation cannot be negative', key)
    split = ideal_split_loss_db(ways)
    branch = values['input_power_dbm'] - split - values['distribution_excess_loss_db']
    amplifier_in = branch - values['phase_cell_loss_db']
    amplifier_out = amplifier_in + values['amplifier_gain_db']
    feed = amplifier_out - values['transition_loss_db']
    for name,value in (('branch',branch),('amplifier_in',amplifier_in),('amplifier_out',amplifier_out),('feed',feed)):
        finite_number(value,name)
    return {
        'schema': 'metahz.rfdesign-power-budget/v1',
        'evidence_domain': 'analytical',
        'validity_note': 'matched small-signal scalar allocation; coupling, mismatch and '
                         'compression require the assembled network solution',
        'ways': ways,
        'allocations_db': {'ideal_split': split,
                           'distribution_excess_loss': values['distribution_excess_loss_db'],
                           'phase_cell_loss': values['phase_cell_loss_db'],
                           'amplifier_gain': values['amplifier_gain_db'],
                           'transition_loss': values['transition_loss_db']},
        'plane_power_dbm': {'external_rf_input': values['input_power_dbm'],
                            'distribution_branch_output': branch,
                            'phase_cell_output': amplifier_in,
                            'amplifier_output': amplifier_out,
                            'antenna_feed': feed},
        'plane_order': list(BUDGET_PLANES),
    }


def required_amplifier_gain_db(target_feed_dbm, input_power_dbm, *, ways=16,
                               distribution_excess_loss_db, phase_cell_loss_db, transition_loss_db):
    zero_gain = branch_power_budget(input_power_dbm, ways=ways, amplifier_gain_db=0.0,
                                    distribution_excess_loss_db=distribution_excess_loss_db,
                                    phase_cell_loss_db=phase_cell_loss_db,
                                    transition_loss_db=transition_loss_db)
    return finite_number(finite_number(target_feed_dbm, 'target_feed_dbm') - zero_gain['plane_power_dbm']['antenna_feed'],'required_gain_db')


def ideal_broadside_eirp(per_element_incident_dbm, element_realized_gain_dbi, elements=16):
    """Ideal uncoupled identical-element reference; one coherent 10log10(N) on gain only.

    EIRP = total incident power + (element gain + 10log10 N). Equivalent to one
    element's EIRP + 20log10 N at fixed per-element power; the two forms must
    not both be applied.
    """
    if type(elements) is not int or elements < 1:
        raise RfDesignError('OUT_OF_DOMAIN', 'element count must be a positive integer', 'elements')
    per = finite_number(per_element_incident_dbm, 'per_element_incident_dbm')
    gain = finite_number(element_realized_gain_dbi, 'element_realized_gain_dbi')
    total = dbm_from_watts(elements*watts_from_dbm(per))
    array_gain = gain + db_from_power_ratio(elements)
    return {'evidence_domain': 'analytical', 'total_incident_power_dbm': total,
            'array_realized_gain_dbi': finite_number(array_gain,'array_gain'), 'eirp_dbm': finite_number(total + array_gain,'eirp_dbm'),
            'gain_denominator': 'total incident antenna power (mismatch included in denominator)',
            'assumptions': ['uncoupled identical elements', 'equal in-phase incident waves',
                            'broadside', 'ideal reference curve, not a physical result']}


def dc_power_w(rail_entries):
    """P_DC = sum(V_rail * I_rail) over non-duplicated supply entries."""
    seen, total = set(), 0.0
    for index, entry in enumerate(rail_entries):
        closed(entry, f'rails[{index}]', ('id', 'voltage_v', 'current_a'))
        if entry['id'] in seen:
            raise RfDesignError('DUPLICATE_ID', 'a supply entry is counted once', f'rails[{index}].id')
        seen.add(entry['id'])
        total += finite_number(entry['voltage_v'], 'voltage_v')*finite_number(entry['current_a'], 'current_a')
    return finite_number(total,'dc_power_w')


def normalized_violation(comparator, value, target, scale):
    """Dimensionless violation: max(0, (m - t)/s) for `le`, reversed for `ge`."""
    scale = finite_number(scale, 'scale')
    if scale <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'normalization scale must be positive', 'scale')
    value = finite_number(value, 'value')
    if comparator == 'le':
        return finite_number(max(0.0, (value - finite_number(target, 'target'))/scale),'normalized_violation')
    if comparator == 'ge':
        return finite_number(max(0.0, (finite_number(target, 'target') - value)/scale),'normalized_violation')
    if comparator == 'between':
        if not isinstance(target,(list,tuple)) or len(target)!=2:
            raise RfDesignError('INVALID_TYPE','between needs two ordered finite targets','target')
        low, high = (finite_number(v,'target') for v in target)
        if low>high:raise RfDesignError('OUT_OF_DOMAIN','between targets are reversed','target')
        return finite_number(max(0.0, (low - value)/scale, (value - high)/scale),'normalized_violation')
    if comparator == 'equals':
        return finite_number(abs(value - finite_number(target, 'target'))/scale,'normalized_violation')
    raise RfDesignError('UNKNOWN_COMPARATOR', 'comparator must be le, ge, between or equals', 'comparator')


def validate_requirement(record, path='requirement'):
    closed(record, path, ('id', 'metric', 'comparator', 'target', 'scope', 'role', 'origin',
                          'rationale', 'required_evidence'),
           ('normalization_scale', 'applicability', 'name'))
    identifier(record['id'], path + '.id')
    if not isinstance(record['metric'], str) or not record['metric']:
        raise RfDesignError('INVALID_TYPE', 'metric is a non-empty string', path + '.metric')
    if record['comparator'] not in COMPARATORS:
        raise RfDesignError('UNKNOWN_COMPARATOR', 'comparator must be le, ge, between or equals',
                            path + '.comparator')
    if record['role'] not in ROLES:
        raise RfDesignError('UNKNOWN_ENUM', 'role must be ' + ', '.join(ROLES), path + '.role')
    if record['origin'] not in ORIGINS:
        raise RfDesignError('UNKNOWN_ENUM', 'origin must be ' + ', '.join(ORIGINS), path + '.origin')
    target = record['target']
    if record['comparator'] == 'between':
        if not isinstance(target, list) or len(target) != 2:
            raise RfDesignError('INVALID_TYPE', 'between needs [low, high]', path + '.target')
        low, high = (validate_quantity(t, f'{path}.target[{i}]') for i, t in enumerate(target))
        if low['quantity_kind'] != high['quantity_kind'] or low['value'] > high['value']:
            raise RfDesignError('OUT_OF_DOMAIN', 'between bounds must share a kind and be ordered',
                                path + '.target')
    elif target is None:
        if record['role'] != 'reported_only':
            raise RfDesignError('MISSING_TARGET', 'a null target is allowed only for a reported-only '
                                'metric; a missing threshold is never zero', path + '.target')
    else:
        validate_quantity(target, path + '.target')
    scope = closed(record['scope'], path + '.scope', ('statistic',),
                   ('frequencies_hz', 'frequency_band_hz', 'beam_request_ids', 'corner_ids',
                    'component_ids', 'percentile', 'conditions'))
    if scope['statistic'] not in STATISTICS:
        raise RfDesignError('UNKNOWN_ENUM', 'statistic must be ' + ', '.join(STATISTICS),
                            path + '.scope.statistic')
    if 'frequency_band_hz' in scope:
        band = scope['frequency_band_hz']
        if (not isinstance(band, list) or len(band) != 2
                or not 0 < finite_number(band[0], path) < finite_number(band[1], path)):
            raise RfDesignError('OUT_OF_DOMAIN', 'frequency band must be positive and ordered',
                                path + '.scope.frequency_band_hz')
    if 'frequencies_hz' in scope:
        frequencies=scope['frequencies_hz']
        if not isinstance(frequencies,list) or not 1<=len(frequencies)<=16384:
            raise RfDesignError('INVALID_COVERAGE','frequencies must be a nonempty bounded list',path+'.scope.frequencies_hz')
        values=[finite_number(v,path+'.scope.frequencies_hz') for v in frequencies]
        if any(v<=0 for v in values) or len(set(values))!=len(values):
            raise RfDesignError('INVALID_COVERAGE','frequencies must be positive and unique',path+'.scope.frequencies_hz')
        if 'frequency_band_hz' in scope and any(not scope['frequency_band_hz'][0]<=v<=scope['frequency_band_hz'][1] for v in values):
            raise RfDesignError('INVALID_COVERAGE','sample frequency lies outside declared band',path+'.scope.frequencies_hz')
    for name in ('beam_request_ids','corner_ids','component_ids'):
        if name in scope:
            values=scope[name]
            if not isinstance(values,list) or len(values)>16384 or any(not isinstance(v,str) or not v for v in values) or len(set(values))!=len(values):
                raise RfDesignError('INVALID_COVERAGE','scope identities must be unique strings',path+'.scope.'+name)
    if scope['statistic']=='percentile':
        percentile=finite_number(scope.get('percentile'),path+'.scope.percentile')
        if not 0<=percentile<=100:raise RfDesignError('OUT_OF_DOMAIN','percentile must be0..100',path+'.scope.percentile')
    elif 'percentile' in scope:
        raise RfDesignError('UNKNOWN_FIELD','percentile requires percentile statistic',path+'.scope.percentile')
    if not isinstance(record['rationale'], str) or not record['rationale'].strip():
        raise RfDesignError('MISSING_FIELD', 'a requirement records its rationale', path + '.rationale')
    evidence = record['required_evidence']
    if not isinstance(evidence, list) or not all(isinstance(e, str) and e for e in evidence) or len(set(evidence))!=len(evidence):
        raise RfDesignError('INVALID_TYPE', 'required_evidence is a list of evidence labels',
                            path + '.required_evidence')
    if 'normalization_scale' in record:
        if finite_number(record['normalization_scale'], path + '.normalization_scale') <= 0:
            raise RfDesignError('OUT_OF_DOMAIN', 'normalization scale must be positive',
                                path + '.normalization_scale')
    return record


def metric_result(metric_id, value, validity, provenance, coverage_ref, reason_code=None):
    """Build a MetricResult; a value exists only for a valid metric."""
    if validity not in METRIC_VALIDITY:
        raise RfDesignError('UNKNOWN_ENUM', 'validity must be valid, invalid or unavailable', 'validity')
    if validity == 'valid':
        if value is None:
            raise RfDesignError('MISSING_FIELD', 'a valid metric carries a value', 'value')
        value = validate_quantity(value, 'value')
    else:
        if value is not None:
            raise RfDesignError('INVALID_METRIC', 'an invalid/unavailable metric has a null value', 'value')
        if not reason_code:
            raise RfDesignError('MISSING_FIELD', 'an invalid/unavailable metric states its reason',
                                'reason_code')
    record = {'metric_id': identifier(metric_id, 'metric_id'), 'value': value, 'validity': validity,
              'provenance': provenance, 'coverage_ref': coverage_ref}
    if reason_code:
        record['reason_code'] = reason_code
    return record


def _violates(comparator, value, target, tolerance):
    if comparator == 'le':
        return value > target + tolerance
    if comparator == 'ge':
        return value < target - tolerance
    if comparator == 'between':
        return value < target[0] - tolerance or value > target[1] + tolerance
    return abs(value - target) > tolerance


def evaluate_requirement(requirement, samples, required_coverage, *, applicable=True,
                         numerical_tolerance=0.0):
    """Reduce per-sample evidence to a RequirementEvaluation.

    ``samples``: [{coverage_id, value (canonical number or None), validity,
    reason_code?, metric_result_id?}]. ``required_coverage``: the coverage IDs
    the frozen scope demands. Rules: one valid violating sample fails a
    pointwise/worst-case bound even when other coverage is missing; a pass
    needs every required coverage ID with valid non-violating evidence; no
    usable evidence is ``not_evaluated``; anything else is ``inconclusive``.
    ``numerical_tolerance`` is a comparison tolerance, not a relaxed target.
    """
    validate_requirement(requirement)
    if type(applicable) is not bool:raise RfDesignError('INVALID_TYPE','applicable must be boolean','applicable')
    numerical_tolerance=finite_number(numerical_tolerance,'numerical_tolerance')
    if numerical_tolerance<0:raise RfDesignError('OUT_OF_DOMAIN','comparison uncertainty must be nonnegative','numerical_tolerance')
    requirement_id = requirement['id']
    if not applicable:
        rule = requirement.get('applicability')
        if not rule:
            raise RfDesignError('MISSING_APPLICABILITY_RULE', 'not_applicable needs a declared '
                                'applicability rule', 'requirement.applicability')
        return {'requirement_id': requirement_id, 'outcome': 'not_applicable',
                'reason_code': 'APPLICABILITY_RULE', 'metric_result_ids': [], 'coverage_complete': False}
    if not isinstance(required_coverage,(list,tuple)) or len(required_coverage)>16384:
        raise RfDesignError('INVALID_COVERAGE','bounded required case list required','required_coverage')
    required = list(required_coverage)
    if not required or any(not isinstance(c,str) or not c for c in required) or len(set(required)) != len(required):
        raise RfDesignError('INVALID_COVERAGE', 'required coverage is a non-empty unique list',
                            'required_coverage')
    if requirement['target'] is None:
        target = None
    elif requirement['comparator'] == 'between':
        target = tuple(validate_quantity(t)['value'] for t in requirement['target'])
    else:
        target = validate_quantity(requirement['target'])['value']
    statistic = requirement['scope']['statistic']
    seen, valid_values, ids, reasons = {}, {}, [], []
    if not isinstance(samples,(list,tuple)) or len(samples)>16384:raise RfDesignError('INVALID_COVERAGE','bounded samples required','samples')
    for index, sample in enumerate(samples):
        closed(sample, f'samples[{index}]', ('coverage_id', 'value', 'validity'),
               ('reason_code', 'metric_result_id'))
        if not isinstance(sample['coverage_id'],str) or sample['coverage_id'] not in required:
            raise RfDesignError('UNKNOWN_COVERAGE','sample is outside frozen required coverage',f'samples[{index}].coverage_id')
        if sample['coverage_id'] in seen:
            raise RfDesignError('DUPLICATE_ID', 'one sample per coverage ID', f'samples[{index}]')
        if sample['validity'] not in METRIC_VALIDITY:
            raise RfDesignError('UNKNOWN_ENUM', 'unknown metric validity', f'samples[{index}].validity')
        seen[sample['coverage_id']] = sample
        if 'metric_result_id' in sample:
            ids.append(sample['metric_result_id'])
        if sample['validity'] == 'valid':
            valid_values[sample['coverage_id']] = finite_number(sample['value'], f'samples[{index}].value')
        else:
            if sample['value'] is not None:
                raise RfDesignError('INVALID_METRIC', 'an invalid/unavailable sample has a null value',
                                    f'samples[{index}].value')
            reasons.append(sample.get('reason_code') or sample['validity'].upper())
    covered = [c for c in required if c in valid_values]
    complete = len(covered) == len(required)

    def result(outcome, reason=None):
        assert outcome in REQUIREMENT_OUTCOMES
        record = {'requirement_id': requirement_id, 'outcome': outcome, 'metric_result_ids': ids,
                  'coverage_complete': complete}
        if reason:
            record['reason_code'] = reason
        return record

    if target is None:
        # A mandatory reported metric has no threshold to pass: reporting it is
        # the obligation, and missing data stays not_evaluated.
        if complete:
            return result('not_applicable', 'REPORTED_ONLY_NO_THRESHOLD')
        return result('not_evaluated', sorted(set(reasons))[0] if reasons else 'NO_EVIDENCE')
    comparator = requirement['comparator']
    if statistic in ('pointwise', 'worst_case'):
        for coverage_id in required:
            if coverage_id in valid_values and _violates(comparator, valid_values[coverage_id],
                                                         target, numerical_tolerance):
                return result('fail', 'REQUIREMENT_FAILED')
        if complete and numerical_tolerance:
            for value in valid_values.values():
                if (_violates(comparator,value-numerical_tolerance,target,0.)
                        or _violates(comparator,value+numerical_tolerance,target,0.)):
                    return result('inconclusive','THRESHOLD_UNCERTAINTY_OVERLAP')
        if complete:
            return result('pass')
    elif complete:
        values = sorted(valid_values[c] for c in required)
        if statistic == 'mean':
            reduced = math.fsum(v/len(values) for v in values)
        else:
            percentile = requirement['scope'].get('percentile')
            if percentile is None or not 0 <= percentile <= 100:
                raise RfDesignError('MISSING_FIELD', 'percentile statistic needs scope.percentile',
                                    'requirement.scope.percentile')
            rank = max(1, math.ceil(percentile/100.0*len(values)))
            reduced = values[rank - 1]
        if _violates(comparator,reduced,target,numerical_tolerance):return result('fail','REQUIREMENT_FAILED')
        if numerical_tolerance and (_violates(comparator,reduced-numerical_tolerance,target,0.)
                or _violates(comparator,reduced+numerical_tolerance,target,0.)):
            return result('inconclusive','THRESHOLD_UNCERTAINTY_OVERLAP')
        return result('pass')
    if not covered and all(seen.get(c, {'validity': 'unavailable'})['validity'] == 'unavailable'
                           for c in required):
        return result('not_evaluated', sorted(set(reasons))[0] if reasons else 'NO_EVIDENCE')
    return result('inconclusive', sorted(set(reasons))[0] if reasons else 'COVERAGE_INCOMPLETE')
