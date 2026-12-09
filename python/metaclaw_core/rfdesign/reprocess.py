"""Bounded replay of saved ideal analytical results, never a physical solver.

The saved effective request is complete enough to reproduce a selected word;
the original job request and any word-search optimality are not reconstructed.
"""
from copy import deepcopy
import math

from .beam import BEAM_SCHEMA, SEARCH_SCHEMA
from .conventions import bits_from_word, validate_bits
from .delivery import reopen_bundle
from .project import apply_transaction, create_project, evaluate_beam_analytical, provenance_for
from .records import RfDesignError, has_errors

SCHEMA = 'metahz.rfdesign-analytical-reprocess/v1'
FIELDS = ('schema', 'evidence_domain', 'physical_rf_evidence', 'model', 'radiation_scope',
          'conventions', 'frequency_hz', 'spacing_m', 'phase_bits', 'register_word',
          'register_word_hex', 'weights', 'requested', 'normalization',
          'isotropic_power_integral', 'metrics', 'domain', 'provenance',
          'matches_project_operating_state')


def _fail(code, message):
    raise RfDesignError(code, message, 'reprocess')


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _prepare(record):
    if not isinstance(record, dict):
        _fail('UNSUPPORTED_RESULT', 'A saved result mapping is required')
    search = record.get('schema') == SEARCH_SCHEMA
    saved = record.get('evaluation') if search else record
    if (not isinstance(saved, dict) or saved.get('schema') != BEAM_SCHEMA
            or saved.get('evidence_domain') != 'analytical'
            or saved.get('physical_rf_evidence') is not False
            or record.get('evidence_domain') != 'analytical'
            or record.get('physical_rf_evidence') is not False):
        _fail('UNSUPPORTED_RESULT', 'Only saved ideal analytical beam records are supported')
    provenance = saved['provenance']
    revision = provenance['revision']['design_revision_id']
    state = provenance['state_revision']
    if not isinstance(revision, str) or type(state) is not int or state < 0:
        _fail('MISSING_HISTORICAL_IDENTITY', 'A design revision and operating-state revision are required')
    domain, target = saved['domain'], saved['requested']
    theta, phi = domain['theta_count'], domain['phi_count']
    if type(theta) is not int or type(phi) is not int or not 3 <= theta <= 721 or not 4 <= phi <= 1440:
        _fail('UNSUPPORTED_GRID', 'The exact saved grid must lie in the analytical evaluator domain')
    # Absence of cuts is recorded absence; no default cut data is substituted.
    request = {'target': {'theta_rad': target['theta_rad'], 'phi_rad': target['phi_rad']},
               'frequency_hz': saved['frequency_hz'], 'register_word': saved['register_word'],
               'sector_half_angle_rad': target['sector_half_angle_rad'],
               'grid': {'theta_count': theta, 'phi_count': phi}, 'include_cuts': 'cuts' in saved}
    if (not all(_finite(value) for value in (request['frequency_hz'], target['theta_rad'],
            target['phi_rad'], target['sector_half_angle_rad'])) or request['frequency_hz'] <= 0
            or not 0 <= target['theta_rad'] <= math.pi/2 or not 0 <= target['phi_rad'] < 2*math.pi
            or not 0 < target['sector_half_angle_rad'] <= math.pi/2):
        _fail('UNSUPPORTED_EFFECTIVE_REQUEST', 'Saved frequency, target and sector must be finite and in the declared analytical domain')
    if bits_from_word(saved['register_word']) != validate_bits(saved['phase_bits']):
        _fail('WORD_SOURCE_MISMATCH', 'Saved phase bits disagree with the recorded word')
    if 'cuts' in saved and (not isinstance(saved['cuts'], list) or len(saved['cuts']) != 3
            or any(not isinstance(cut, dict) or cut.get('count') != 181 for cut in saved['cuts'])):
        _fail('UNSUPPORTED_CUT_GRID', 'Only the three recorded 181-point v1 analytical cuts are supported')
    if saved.get('phase_bits_source') not in ('request', 'project_operating_state', 'analytical_search'):
        _fail('MISSING_WORD_SOURCE', 'Saved phase-word source is absent or unsupported')
    if search != (saved['phase_bits_source'] == 'analytical_search'):
        _fail('WORD_SOURCE_MISMATCH', 'Search wrapper and phase-word source disagree')
    samples = (theta-1)*phi+1+2+(543 if request['include_cuts'] else 0)
    return {'record': record, 'saved': saved, 'search': search, 'key': (revision, state),
            'request': request, 'samples': samples}


def _historical_projects(project, requested):
    """Replay the already validated canonical journal; retain only requested states."""
    current = create_project(project['architecture'], project['project_id'])
    found = {}
    def retain():
        key = (current['revision']['design_revision_id'], current['operating_state']['state_revision'])
        if key in requested:
            found[key] = deepcopy(current)
    retain()
    entries = sorted(project['idempotency'].items(), key=lambda item: (
        int(item[1]['result_revision_id'].split('_')[1]), item[1]['result_state_revision'],
        item[1]['scope'] != 'design', item[0]))
    for key, entry in entries:
        request = {'expected_revision_id': current['revision']['design_revision_id'],
                   'idempotency_key': key, 'operations': entry['operations']}
        if entry['scope'] == 'operating_state':
            request['expected_state_revision'] = current['operating_state']['state_revision']
        outcome = apply_transaction(current, request)
        if outcome['status'] != 'applied':
            _fail('HISTORY_REPLAY_FAILED', 'A historical transaction did not replay')
        current = outcome['project']
        retain()
    return found


def _compare(saved, computed, absolute, relative):
    differences, count, numeric_count = [], 0, 0
    def mismatch(path, reason):
        nonlocal count
        count += 1
        if len(differences) < 50:
            differences.append({'field': path, 'reason': reason})
    def visit(a, b, path):
        nonlocal numeric_count
        if isinstance(b, dict):
            if not isinstance(a, dict):
                mismatch(path, 'mapping missing or wrong type'); return
            if set(a) != set(b):
                mismatch(path, 'mapping keys differ')
            for key in b:
                if key in a: visit(a[key], b[key], path+'.'+key)
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                mismatch(path, 'array type or length differs'); return
            for index, (left, right) in enumerate(zip(a, b)):
                visit(left, right, f'{path}[{index}]')
        elif type(b) in (int, float):
            numeric_count += 1
            if (not _finite(a) or not _finite(b)
                    or type(b) is int and (type(a) is not int or a != b)
                    or not math.isclose(a, b, abs_tol=absolute, rel_tol=relative)):
                mismatch(path, 'numeric value differs beyond declared tolerance or has wrong type')
        elif type(a) is not type(b) or a != b:
            mismatch(path, 'categorical value differs')
    visit(saved, computed, '')
    return {'passed': count == 0, 'difference_count': count, 'differences': differences,
            'differences_truncated': count > len(differences), 'numeric_values_compared': numeric_count}


def reprocess_bundle(bundle, *, absolute_tolerance=1e-12, relative_tolerance=1e-9,
                     max_sample_evaluations=1_000_000):
    """Return historical analytical recomputations and comparisons; inputs stay untouched.

    All result requests and the aggregate sample budget are inspected before any
    numerical evaluation. Unsupported/missing records remain not_evaluated.
    """
    for name, value in (('absolute_tolerance', absolute_tolerance), ('relative_tolerance', relative_tolerance)):
        if not _finite(value) or value <= 0:
            _fail('INVALID_TOLERANCE', name+' must be finite and positive')
    if type(max_sample_evaluations) is not int or not 1 <= max_sample_evaluations <= 10_000_000:
        _fail('INVALID_BUDGET', 'max_sample_evaluations must be an integer from 1 to 10000000')
    report = {'schema': SCHEMA, 'status': 'blocked', 'evidence_domain': 'analytical',
              'physical_rf_evidence': False, 'physical_qualification': 'not_evaluated',
              'native_solver_executed': False, 'search_rerun': False,
              'tolerance': {'absolute': absolute_tolerance, 'relative': relative_tolerance,
                            'rule': 'finite numeric values: abs(a-b) <= max(absolute,relative*max(abs(a),abs(b))); integer and categorical values exact'},
              'budget': {'max_sample_evaluations': max_sample_evaluations,
                         'estimated_sample_evaluations': 0, 'executed_sample_evaluations': 0},
              'results': [], 'issues': [],
              'limitations': ['Effective requests reconstructed from complete saved evaluation metadata; original raw job requests are not bundled.',
                  'Selected-word metrics, ideal power integral and three supported cuts only; no word-search optimality, tie count or candidate count replay.',
                  'No circuit, EM field, coupled power, physical requirement, fabrication or measured result is recalculated.']}
    opened = reopen_bundle(bundle)
    report['issues'] = deepcopy(opened['issues'])
    fatal = [item for item in opened['issues'] if not item.get('field_path', '').startswith('evaluations[')]
    if has_errors(fatal) or opened['project'] is None:
        return report
    project = opened['project']
    report['design_id'] = project['design_id']
    report['current_revision_id'] = project['revision']['design_revision_id']
    prepared = []
    for index, record in enumerate(opened['evaluations']):
        row = {'index': index, 'result_id': record.get('result_id') if isinstance(record, dict) else None,
               'outcome': 'not_evaluated', 'issues': []}
        report['results'].append(row)
        try:
            plan = _prepare(record)
            row.update({'source_revision_id': plan['key'][0], 'source_state_revision': plan['key'][1],
                        'stale_design_revision': plan['key'][0] != report['current_revision_id'],
                        'effective_request_source': 'saved_evaluation', 'effective_request': deepcopy(plan['request'])})
            prepared.append((row, plan))
        except (RfDesignError, KeyError, TypeError, ValueError) as error:
            row['issues'].append(error.issue() if isinstance(error, RfDesignError) else
                                 {'code': 'MISSING_EFFECTIVE_REQUEST', 'message': str(error)})
    total = sum(plan['samples'] for _, plan in prepared)
    report['budget']['estimated_sample_evaluations'] = total
    if total > max_sample_evaluations:
        report['issues'].append({'code': 'REPROCESS_BUDGET_EXCEEDED', 'severity': 'error',
                                 'message': 'No numerical evaluation started; aggregate saved grids exceed the sample budget'})
        return report
    snapshots = _historical_projects(project, {plan['key'] for _, plan in prepared})
    for row, plan in prepared:
        try:
            historical = snapshots.get(plan['key'])
            if historical is None:
                _fail('HISTORICAL_REVISION_MISSING', 'Exact saved design/operating revision was not reconstructed')
            saved, record = plan['saved'], plan['record']
            if saved['provenance'] != provenance_for(historical, ('analytical_beam_preview',)):
                _fail('PROVENANCE_MISMATCH', 'Saved result input identities do not match the reconstructed historical state')
            beam_id = record.get('beam_request_id')
            if beam_id is not None:
                target = next((item for item in historical['system_spec']['beam_requests'] if item['id'] == beam_id), None)
                if target is None or any(target[key] != plan['request']['target'][key] for key in ('theta_rad','phi_rad')):
                    _fail('BEAM_REQUEST_MISMATCH', 'Named request does not resolve to the recorded target in its historical revision')
            if saved['phase_bits_source'] == 'project_operating_state' and saved['phase_bits'] != historical['operating_state']['phase_bits']:
                _fail('WORD_SOURCE_MISMATCH', 'Recorded project-sourced word differs from the historical operating word')
            computed = evaluate_beam_analytical(historical, plan['request'])
            report['budget']['executed_sample_evaluations'] += plan['samples']
            reference = {key: saved.get(key) for key in FIELDS}
            reproduced = {key: computed[key] for key in FIELDS}
            if 'cuts' in saved:
                reference['cuts'], reproduced['cuts'] = saved['cuts'], computed['cuts']
            if plan['search']:
                reference['selected'] = record.get('selected')
                reproduced['selected'] = {'phase_bits': computed['phase_bits'], 'register_word': computed['register_word'],
                    'register_word_hex': computed['register_word_hex'],
                    'objective_response': computed['metrics']['requested_direction']['response']['value']['value']}
            comparison = _compare(reference, reproduced, absolute_tolerance, relative_tolerance)
            row.update({'outcome': 'pass' if comparison['passed'] else 'fail', 'comparison': comparison,
                        'recomputed': computed})
        except (RfDesignError, KeyError, TypeError, ValueError) as error:
            row['issues'].append(error.issue() if isinstance(error, RfDesignError) else
                                 {'code': 'UNSUPPORTED_SAVED_RESULT', 'message': str(error)})
    outcomes = [row['outcome'] for row in report['results']]
    report['status'] = 'completed' if outcomes and all(outcome == 'pass' for outcome in outcomes) else 'partial' if any(outcome in ('pass','fail') for outcome in outcomes) else 'blocked'
    return report
