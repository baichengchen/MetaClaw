"""Versioned SystemSpec (Command 01): development profile and validation.

User-fixed structure, provisional engineering numbers and derived allocations
are stored with their origin. Nothing here states that a process can meet a
threshold.
"""
from __future__ import annotations

import math

from .budget import (branch_power_budget, required_amplifier_gain_db, validate_requirement)
from .conventions import (CHANNEL_COUNT, CHANNEL_IDS, COLUMNS, COORDINATE_CONVENTION,
                          LOGICAL_CHANNEL_ORDER, NOMINAL_PHASE_STATES_RAD, ROWS,
                          continuous_grating_lobe_spacing_limit, free_space_wavelength)
from .records import (ARCHITECTURES, EVIDENCE_DOMAINS, RfDesignError, closed, finite_number,
                      identifier, issue, sorted_issues)
from .units import quantity

SPEC_SCHEMA = 'metahz.rfdesign-system-spec/v1'
SYSTEM_ID = 'rfic_4x4_binary_tx'
CENTER_HZ = 60e9
LOBE_EXPECTATIONS = ('conjugate_pair', 'unique')
_KEYS = ('schema', 'schema_version', 'system_id', 'architecture', 'architecture_comparison',
         'requirements_origin', 'mode', 'frequency', 'array', 'control', 'ports', 'models',
         'limits', 'development_profile', 'beam_requests', 'budget_allocations',
         'optimization_order', 'requirements', 'extension_boundaries')


def antenna_port_id(index):
    return 'port_ant_' + CHANNEL_IDS[index]


def _requirement(rid, metric, comparator, target, statistic, role, origin, rationale, evidence,
                 scale=None, **scope):
    record = {'id': rid, 'metric': metric, 'comparator': comparator, 'target': target,
              'scope': dict(scope, statistic=statistic), 'role': role, 'origin': origin,
              'rationale': rationale, 'required_evidence': list(evidence)}
    if scale is not None:
        record['normalization_scale'] = scale
    return record


def _development_requirements(band):
    nominal = {'process_corner': 'nominal', 'ambient': '25 degC'}
    prov, user = 'provisional_engineering', 'user'
    return [
        _requirement('req_active_die_count', 'active_die_count', 'equals', quantity(1, '1', 'count'),
                     'pointwise', 'hard_constraint', user,
                     'User-fixed single-RFIC target; logical 2x2 groups are not extra dies.',
                     ['physical_assembly_hierarchy']),
        _requirement('req_independent_binary_channels', 'independent_binary_channel_count', 'equals',
                     quantity(16, '1', 'count'), 'pointwise', 'hard_constraint', user,
                     'User-fixed sixteen independent one-bit controls.', ['register_to_physical_mapping']),
        _requirement('req_amplifier_gain', 'amplifier_chain_small_signal_gain', 'ge',
                     quantity(20, 'dB', 'log_power_ratio'), 'worst_case', 'hard_constraint', prov,
                     'Development allocation from the provisional feed-power budget; allowed to fail.',
                     ['device_circuit', 'em_extracted'], scale=1.0, frequency_band_hz=list(band),
                     conditions=dict(nominal, planes='amplifier input to amplifier output')),
        _requirement('req_phase_separation_error', 'phase_separation_error_from_pi', 'le',
                     quantity(15, 'deg', 'angle'), 'worst_case', 'hard_constraint', prov,
                     'Circular error of the two-state phase difference against pi; both states must '
                     'have valid transmission.', ['device_circuit', 'em_extracted'],
                     scale=math.radians(5.0), frequency_band_hz=list(band), conditions=nominal),
        _requirement('req_phase_cell_insertion_loss', 'phase_cell_insertion_loss', 'le',
                     quantity(6, 'dB', 'log_power_ratio'), 'worst_case', 'hard_constraint', prov,
                     'Worst of both states over the nominal band.', ['device_circuit', 'em_extracted'],
                     scale=1.0, frequency_band_hz=list(band), conditions=nominal),
        _requirement('req_state_loss_difference', 'phase_state_insertion_loss_difference', 'le',
                     quantity(1.5, 'dB', 'log_power_ratio'), 'worst_case', 'hard_constraint', prov,
                     'Matched cell characterization over the nominal band.',
                     ['device_circuit', 'em_extracted'], scale=0.5, frequency_band_hz=list(band),
                     conditions=nominal),
        _requirement('req_common_input_reflection', 'common_input_reflection_magnitude', 'le',
                     quantity(-10, 'dB', 'log_amplitude_ratio'), 'worst_case', 'hard_constraint', prov,
                     'Common external RF input over evaluated codebook states; not antenna S11.',
                     ['integrated_cosim'], scale=1.0, frequency_band_hz=list(band),
                     conditions=dict(nominal, port='port_rf_in', states='evaluated beam codebook')),
        _requirement('req_broadside_eirp', 'broadside_eirp', 'ge',
                     quantity(20, 'dBm', 'log_absolute_power'), 'pointwise', 'objective', prov,
                     'Objective until technology feasibility review; EIRP = 4*pi*U from the solved field.',
                     ['integrated_cosim'], scale=1.0, frequencies_hz=[CENTER_HZ],
                     beam_request_ids=['beam_broadside'],
                     conditions={'ambient': '25 degC', 'drive': 'below declared compression limit'}),
        _requirement('req_total_dc_power', 'total_dc_power', 'le', quantity(2, 'W', 'power'),
                     'pointwise', 'objective', prov,
                     'Objective until technology feasibility review; includes shared circuitry.',
                     ['device_circuit'], scale=0.2, frequencies_hz=[CENTER_HZ],
                     beam_request_ids=['beam_broadside']),
        _requirement('req_pointing_error', 'requested_sector_pointing_error', 'le',
                     quantity(5, 'deg', 'angle'), 'pointwise', 'reported_only', prov,
                     'Reported comparison target: binary feasibility of each request is unestablished.',
                     ['integrated_cosim'], scale=math.radians(1.0), frequencies_hz=[CENTER_HZ],
                     beam_request_ids=[b['id'] for b in _beam_requests() if b['id'] != 'beam_broadside']),
        _requirement('req_mirrored_lobe_level', 'mirrored_lobe_level', 'le', None, 'pointwise',
                     'reported_only', prov,
                     'Mandatory reported metric, no suppression threshold: the uniform-baseline '
                     'binary array has conjugate-paired lobes.', ['integrated_cosim'],
                     frequencies_hz=[CENTER_HZ]),
    ]


def _beam_requests():
    requests = [{'id': 'beam_broadside', 'theta_rad': 0.0, 'phi_rad': 0.0}]
    for plane, phis in (('x', (0.0, math.pi)), ('y', (math.pi/2, 3*math.pi/2))):
        for degrees in (15, 30):
            for sign, phi in zip(('p', 'm'), phis):
                requests.append({'id': f'beam_{plane}_{sign}{degrees}',
                                 'theta_rad': math.radians(degrees), 'phi_rad': phi})
    for request in requests:
        request.update(frequency_hz=CENTER_HZ, lobe_expectation='conjugate_pair',
                       origin='provisional_engineering',
                       note='a request, not a guaranteed attained beam direction')
    return requests


def development_system_spec(architecture='monolithic_on_die'):
    if architecture not in ARCHITECTURES:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'architecture must be monolithic_on_die or '
                            'single_die_aip', 'architecture')
    spacing = free_space_wavelength(CENTER_HZ)/2.0
    band = [59e9, 61e9]
    comparison = [a for a in ARCHITECTURES if a != architecture][0]
    return {
        'schema': SPEC_SCHEMA, 'schema_version': '1.0', 'system_id': SYSTEM_ID,
        'architecture': architecture, 'architecture_comparison': comparison,
        'requirements_origin': 'mixed_user_and_proposed_defaults',
        'mode': 'transmitter_external_rf',
        'frequency': {'center_hz': CENTER_HZ, 'intervals_hz': [band],
                      'initial_samples_hz': [59e9, 59.5e9, 60e9, 60.5e9, 61e9],
                      'band_origin': 'provisional_engineering',
                      'band_note': 'proposed 2 GHz development band; not a BGT60TR13C bandwidth claim'},
        'array': {'rows': ROWS, 'columns': COLUMNS, 'spacing_m': [spacing, spacing],
                  'spacing_origin': 'provisional_engineering',
                  'spacing_note': 'free-space half wavelength at the center frequency; an optimization '
                                  'variable with physical consequences, not a final geometry',
                  'coordinate_convention': COORDINATE_CONVENTION,
                  'polarization': 'linear_declared_by_generator'},
        'control': {'bits_per_channel': 1, 'nominal_phase_states_rad': list(NOMINAL_PHASE_STATES_RAD),
                    'logical_channel_order': LOGICAL_CHANNEL_ORDER, 'register_word_bits': CHANNEL_COUNT,
                    'hardware_wire_protocol_ref': 'unresolved',
                    'beam_symmetry_expectation': 'conjugate_pair_uniform_baseline'},
        'ports': {'external_rf_input': 'port_rf_in',
                  'antenna_port_ids': [antenna_port_id(i) for i in range(CHANNEL_COUNT)],
                  'antenna_port_count': CHANNEL_COUNT, 'canonical_reference_ohm': 50.0},
        'models': {'technology_manifest_ref': 'dev_stack_' + architecture,
                   'technology_status': 'development_fixture_not_a_pdk',
                   'requested_evidence': 'integrated_cosim',
                   'fabrication_signoff_required_for_fabrication_claim': True},
        'limits': {'active_die_count': 1,
                   'radiators_on_active_die': architecture == 'monolithic_on_die'},
        'development_profile': {
            'origin': 'provisional_engineering',
            'input_power_sweep_dbm': [-10.0, 10.0],
            'target_feed_power_dbm': 0.0,
            'target_feed_power_plane': 'antenna_feed incident wave',
            'ambient_cases_k': [273.15, 298.15, 343.15],
            'pattern_coverage': 'complete sphere when the model supports it; at least both mirrored '
                                'forward sectors and back radiation',
            'digital_state_count': 1 << CHANNEL_COUNT},
        'beam_requests': _beam_requests(),
        'budget_allocations': {'origin': 'provisional_engineering', 'input_power_dbm': 5.0,
                               'distribution_excess_loss_db': 4.0, 'phase_cell_loss_db': 6.0,
                               'amplifier_gain_db': 20.0, 'transition_loss_db': 1.5,
                               'note': 'allocations to test, not measured component specifications'},
        'optimization_order': ['structural_validity_and_one_die', 'legal_ports_and_technology_use',
                               'stable_admissible_active_operation',
                               'target_feed_power_and_required_matching', 'desired_sector_radiation',
                               'out_of_sector_radiation', 'dc_power', 'area'],
        'requirements': _development_requirements(band),
        'extension_boundaries': {'excluded_unless_separately_specified': [
            'receiver chain', 'PLL', 'VCO', 'mixers', 'ADC', 'waveform generator']},
    }


def derived_budget(spec):
    """Analytical allocations derived from the spec (labelled, never evidence)."""
    alloc = spec['budget_allocations']
    losses = {key: alloc[key] for key in ('distribution_excess_loss_db', 'phase_cell_loss_db',
                                         'transition_loss_db')}
    budget = branch_power_budget(alloc['input_power_dbm'], ways=CHANNEL_COUNT,
                                 amplifier_gain_db=alloc['amplifier_gain_db'], **losses)
    target = spec['development_profile']['target_feed_power_dbm']
    spacing = spec['array']['spacing_m']
    high = max(interval[1] for interval in spec['frequency']['intervals_hz'])
    theta_max = max(request['theta_rad'] for request in spec['beam_requests'])
    limit = continuous_grating_lobe_spacing_limit(high, theta_max)
    wavelength = free_space_wavelength(spec['frequency']['center_hz'])
    return {
        'schema': 'metahz.rfdesign-derived-budget/v1', 'evidence_domain': 'analytical',
        'origin': 'derived_budget', 'power_budget': budget,
        'required_amplifier_gain_db_for_target_feed': required_amplifier_gain_db(
            target, alloc['input_power_dbm'], ways=CHANNEL_COUNT, **losses),
        'target_feed_power_dbm': target,
        'center_wavelength_m': wavelength,
        'center_span_m': [(COLUMNS - 1)*spacing[0], (ROWS - 1)*spacing[1]],
        'grating_lobe_screen': {
            'kind': 'one_dimensional_continuous_phase_screen',
            'max_frequency_hz': high, 'max_requested_theta_rad': theta_max,
            'spacing_limit_m': limit, 'satisfied': max(spacing) <= limit,
            'does_not_cover': ['binary quantization lobes', 'finite-array sidelobes',
                               'mutual coupling', 'substrate modes']},
    }


def validate_spec(spec):
    """Return structured issues; an empty list means the spec is valid."""
    issues = []

    def guard(check):
        try:
            check()
        except RfDesignError as error:
            issues.append(error.issue(affected_commands=['01'],
                                      repair_action='correct the field named in field_path'))

    try:
        closed(spec, 'system_spec', _KEYS)
    except RfDesignError as error:
        return [error.issue(affected_commands=['01'], repair_action='use the system-spec/v1 shape')]
    if spec['schema'] != SPEC_SCHEMA or spec['schema_version'] != '1.0':
        issues.append(issue('UNSUPPORTED_SCHEMA', 'unsupported system-spec schema or version',
                            'system_spec.schema', affected_commands=['01']))

    def architecture():
        if spec['architecture'] not in ARCHITECTURES:
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'architecture must be monolithic_on_die or '
                                'single_die_aip', 'system_spec.architecture')
        if spec['architecture_comparison'] not in ARCHITECTURES or \
                spec['architecture_comparison'] == spec['architecture']:
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'the comparison architecture is the other, '
                                'separately named architecture', 'system_spec.architecture_comparison')
        limits = closed(spec['limits'], 'system_spec.limits', ('active_die_count', 'radiators_on_active_die'))
        if type(limits['active_die_count']) is not int or limits['active_die_count'] != 1:
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'exactly one active die is user-fixed',
                                'system_spec.limits.active_die_count')
        if type(limits['radiators_on_active_die']) is not bool:
            raise RfDesignError('INVALID_TYPE', 'expected boolean', 'system_spec.limits.radiators_on_active_die')
        if limits['radiators_on_active_die'] != (spec['architecture'] == 'monolithic_on_die'):
            raise RfDesignError('ARCHITECTURE_MISMATCH',
                                'monolithic_on_die keeps radiators on the active die; single_die_aip '
                                'keeps them in package layers. Change the architecture identity instead '
                                'of relabelling.', 'system_spec.limits.radiators_on_active_die')
        if spec['mode'] != 'transmitter_external_rf':
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'baseline is an external-RF-input transmitter',
                                'system_spec.mode')

    def frequency():
        f = closed(spec['frequency'], 'system_spec.frequency',
                   ('center_hz', 'intervals_hz', 'initial_samples_hz', 'band_origin'), ('band_note',))
        center = finite_number(f['center_hz'], 'system_spec.frequency.center_hz')
        if center <= 0:
            raise RfDesignError('OUT_OF_DOMAIN', 'frequency must be positive', 'system_spec.frequency.center_hz')
        intervals = f['intervals_hz']
        if not isinstance(intervals, list) or not intervals:
            raise RfDesignError('MISSING_FIELD', 'at least one frequency interval',
                                'system_spec.frequency.intervals_hz')
        previous = 0.0
        for index, interval in enumerate(intervals):
            where = f'system_spec.frequency.intervals_hz[{index}]'
            if not isinstance(interval, list) or len(interval) != 2:
                raise RfDesignError('INVALID_TYPE', 'interval is [low, high]', where)
            low, high = (finite_number(v, where) for v in interval)
            if not 0 < low < high:
                raise RfDesignError('OUT_OF_DOMAIN', 'interval endpoints must be positive and ordered', where)
            if low < previous:
                raise RfDesignError('OUT_OF_DOMAIN', 'intervals must be ordered and disjoint', where)
            previous = high
        if not any(low <= center <= high for low, high in intervals):
            raise RfDesignError('OUT_OF_DOMAIN', 'center frequency lies outside the declared band',
                                'system_spec.frequency.center_hz')
        samples = f['initial_samples_hz']
        if not isinstance(samples, list) or not samples:
            raise RfDesignError('MISSING_FIELD', 'a band needs sampled frequencies',
                                'system_spec.frequency.initial_samples_hz')
        last = 0.0
        for index, sample in enumerate(samples):
            where = f'system_spec.frequency.initial_samples_hz[{index}]'
            sample = finite_number(sample, where)
            if sample <= last:
                raise RfDesignError('OUT_OF_DOMAIN', 'samples must be strictly increasing', where)
            if not any(low <= sample <= high for low, high in intervals):
                raise RfDesignError('OUT_OF_DOMAIN', 'sample lies outside the declared band', where)
            last = sample
        for low, high in intervals:
            if low not in samples or high not in samples:
                raise RfDesignError('BAND_EDGE_UNSAMPLED', 'both band edges must be sampled',
                                    'system_spec.frequency.initial_samples_hz')

    def array():
        a = closed(spec['array'], 'system_spec.array',
                   ('rows', 'columns', 'spacing_m', 'coordinate_convention', 'polarization'),
                   ('spacing_origin', 'spacing_note'))
        if (type(a['rows']), type(a['columns'])) != (int, int) or (a['rows'], a['columns']) != (ROWS, COLUMNS):
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'the aperture is user-fixed at 4 x 4',
                                'system_spec.array.rows')
        if not isinstance(a['spacing_m'], list) or len(a['spacing_m']) != 2:
            raise RfDesignError('INVALID_TYPE', 'spacing_m is [dx, dy]', 'system_spec.array.spacing_m')
        for index, value in enumerate(a['spacing_m']):
            if finite_number(value, f'system_spec.array.spacing_m[{index}]') <= 0:
                raise RfDesignError('OUT_OF_DOMAIN', 'spacing must be positive',
                                    f'system_spec.array.spacing_m[{index}]')
        if a['coordinate_convention'] != COORDINATE_CONVENTION:
            raise RfDesignError('UNKNOWN_CONVENTION', 'coordinate convention must be shared_v1',
                                'system_spec.array.coordinate_convention')

    def control():
        c = closed(spec['control'], 'system_spec.control',
                   ('bits_per_channel', 'nominal_phase_states_rad', 'logical_channel_order',
                    'register_word_bits', 'hardware_wire_protocol_ref', 'beam_symmetry_expectation'))
        if type(c['bits_per_channel']) is not int or c['bits_per_channel'] != 1:
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'one bit per channel is user-fixed; extra '
                                'states are a different physical formulation',
                                'system_spec.control.bits_per_channel')
        states = c['nominal_phase_states_rad']
        if not isinstance(states, list) or len(states) != 2:
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'exactly two nominal phase states',
                                'system_spec.control.nominal_phase_states_rad')
        if [finite_number(s, 'system_spec.control.nominal_phase_states_rad') for s in states] != \
                list(NOMINAL_PHASE_STATES_RAD):
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'nominal states are 0 and +pi; fixed offsets '
                                'are a distinct physical variant',
                                'system_spec.control.nominal_phase_states_rad')
        if type(c['register_word_bits']) is not int or c['register_word_bits'] != CHANNEL_COUNT:
            raise RfDesignError('ARCHITECTURE_MISMATCH', 'the logical word has sixteen bits',
                                'system_spec.control.register_word_bits')
        if c['logical_channel_order'] != LOGICAL_CHANNEL_ORDER:
            raise RfDesignError('UNKNOWN_CONVENTION', 'logical order must be row_major_y_then_x',
                                'system_spec.control.logical_channel_order')
        if c['beam_symmetry_expectation'] != 'conjugate_pair_uniform_baseline':
            raise RfDesignError('ARCHITECTURE_CONSTRAINT', 'the uniform-baseline binary formulation '
                                'has conjugate-paired lobes', 'system_spec.control.beam_symmetry_expectation')

    def ports():
        p = closed(spec['ports'], 'system_spec.ports', ('external_rf_input', 'antenna_port_ids',
                                                        'antenna_port_count', 'canonical_reference_ohm'))
        ids = p['antenna_port_ids']
        if not isinstance(ids, list) or len(ids) != CHANNEL_COUNT or p['antenna_port_count'] != CHANNEL_COUNT:
            raise RfDesignError('PORT_BINDING_MISSING', 'exactly sixteen antenna ports',
                                'system_spec.ports.antenna_port_ids')
        every = [identifier(v, 'system_spec.ports') for v in ids + [p['external_rf_input']]]
        if len(set(every)) != len(every):
            raise RfDesignError('DUPLICATE_ID', 'port IDs are unique', 'system_spec.ports')
        if ids != [antenna_port_id(i) for i in range(CHANNEL_COUNT)]:
            raise RfDesignError('PORT_BINDING_MISSING', 'antenna ports are ordered by stable channel ID',
                                'system_spec.ports.antenna_port_ids')
        if finite_number(p['canonical_reference_ohm'], 'system_spec.ports.canonical_reference_ohm') <= 0:
            raise RfDesignError('PORT_REFERENCE_MISMATCH', 'reference impedance must be real positive',
                                'system_spec.ports.canonical_reference_ohm')

    def models():
        m = closed(spec['models'], 'system_spec.models',
                   ('technology_manifest_ref', 'requested_evidence',
                    'fabrication_signoff_required_for_fabrication_claim'), ('technology_status',))
        if m['requested_evidence'] not in EVIDENCE_DOMAINS:
            raise RfDesignError('UNKNOWN_ENUM', 'unknown evidence domain', 'system_spec.models.requested_evidence')
        if m['fabrication_signoff_required_for_fabrication_claim'] is not True:
            raise RfDesignError('ARCHITECTURE_CONSTRAINT', 'a fabrication claim always needs signoff',
                                'system_spec.models.fabrication_signoff_required_for_fabrication_claim')

    def profile():
        d = closed(spec['development_profile'], 'system_spec.development_profile',
                   ('origin', 'input_power_sweep_dbm', 'target_feed_power_dbm', 'target_feed_power_plane',
                    'ambient_cases_k', 'pattern_coverage', 'digital_state_count'))
        low, high = (finite_number(v, 'system_spec.development_profile.input_power_sweep_dbm')
                     for v in d['input_power_sweep_dbm'])
        if low > high:
            raise RfDesignError('OUT_OF_DOMAIN', 'sweep must be ordered',
                                'system_spec.development_profile.input_power_sweep_dbm')
        finite_number(d['target_feed_power_dbm'], 'system_spec.development_profile.target_feed_power_dbm')
        for index, kelvin in enumerate(d['ambient_cases_k']):
            if finite_number(kelvin, f'system_spec.development_profile.ambient_cases_k[{index}]') <= 0:
                raise RfDesignError('OUT_OF_DOMAIN', 'absolute temperature must be positive',
                                    f'system_spec.development_profile.ambient_cases_k[{index}]')
        b = closed(spec['budget_allocations'], 'system_spec.budget_allocations',
                   ('origin', 'input_power_dbm', 'distribution_excess_loss_db', 'phase_cell_loss_db',
                    'amplifier_gain_db', 'transition_loss_db'), ('note',))
        branch_power_budget(b['input_power_dbm'], ways=CHANNEL_COUNT,
                            distribution_excess_loss_db=b['distribution_excess_loss_db'],
                            phase_cell_loss_db=b['phase_cell_loss_db'],
                            amplifier_gain_db=b['amplifier_gain_db'],
                            transition_loss_db=b['transition_loss_db'])

    for check in (architecture, frequency, array, control, ports, models, profile):
        guard(check)

    seen = set()
    requests = spec['beam_requests'] if isinstance(spec['beam_requests'], list) else None
    if requests is None:
        issues.append(issue('INVALID_TYPE', 'beam_requests is a list', 'system_spec.beam_requests',
                            affected_commands=['01', '11']))
    for index, request in enumerate(requests or []):
        where = f'system_spec.beam_requests[{index}]'
        try:
            closed(request, where, ('id', 'theta_rad', 'phi_rad', 'frequency_hz', 'lobe_expectation'),
                   ('origin', 'note'))
            identifier(request['id'], where + '.id')
            if request['id'] in seen:
                raise RfDesignError('DUPLICATE_ID', 'beam request IDs are unique', where + '.id')
            seen.add(request['id'])
            theta = finite_number(request['theta_rad'], where + '.theta_rad')
            finite_number(request['phi_rad'], where + '.phi_rad')
            if not 0 <= theta <= math.pi:
                raise RfDesignError('OUT_OF_DOMAIN', 'theta is the polar angle in [0, pi]', where + '.theta_rad')
            if finite_number(request['frequency_hz'], where + '.frequency_hz') <= 0:
                raise RfDesignError('OUT_OF_DOMAIN', 'frequency must be positive', where + '.frequency_hz')
            if request['lobe_expectation'] not in LOBE_EXPECTATIONS:
                raise RfDesignError('UNKNOWN_ENUM', 'lobe_expectation is conjugate_pair or unique',
                                    where + '.lobe_expectation')
            if request['lobe_expectation'] == 'unique' and 1e-9 < theta < math.pi - 1e-9:
                issues.append(issue(
                    'UNIQUE_BEAM_UNREACHABLE_UNIFORM_BINARY',
                    'Real signed weights on a uniform-phase baseline give AF(-ux,-uy) = conj(AF(ux,uy)): '
                    'every off-broadside lobe has an equal-magnitude mirrored lobe, so a uniquely '
                    'dominant off-broadside beam is outside this formulation.',
                    where + '.lobe_expectation', affected_commands=['01', '07', '11'],
                    repair_action='request a conjugate pair, or propose a different physical '
                                  'formulation (fixed per-channel phase offsets, more phase states or '
                                  'true-time-delay elements) with its own loss and area',
                    related_ids=[request['id']]))
        except RfDesignError as error:
            issues.append(error.issue(affected_commands=['01', '11']))

    seen_requirements = set()
    requirements = spec['requirements'] if isinstance(spec['requirements'], list) else None
    if requirements is None:
        issues.append(issue('INVALID_TYPE', 'requirements is a list', 'system_spec.requirements',
                            affected_commands=['01']))
    for index, requirement in enumerate(requirements or []):
        where = f'system_spec.requirements[{index}]'
        try:
            validate_requirement(requirement, where)
            if requirement['id'] in seen_requirements:
                raise RfDesignError('DUPLICATE_ID', 'requirement IDs are unique', where + '.id')
            seen_requirements.add(requirement['id'])
            for beam in requirement['scope'].get('beam_request_ids', []):
                if beam not in seen:
                    raise RfDesignError('UNKNOWN_REFERENCE', f'beam request {beam!r} is not declared',
                                        where + '.scope.beam_request_ids')
        except RfDesignError as error:
            issues.append(error.issue(affected_commands=['01', '03']))
    for fixed in ('req_active_die_count', 'req_independent_binary_channels'):
        match = next((r for r in requirements or [] if isinstance(r, dict) and r.get('id') == fixed), None)
        if match is None or match.get('role') != 'hard_constraint' or match.get('origin') != 'user':
            issues.append(issue('USER_REQUIREMENT_WEAKENED', f'{fixed} is a user-fixed hard constraint '
                                'and cannot be removed or demoted', 'system_spec.requirements',
                                affected_commands=['01'], related_ids=[fixed]))
    return sorted_issues(issues)
