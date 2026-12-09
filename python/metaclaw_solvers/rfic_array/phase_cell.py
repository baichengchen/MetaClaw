"""Switched-line one-bit phase cell: device-level formulation and surrogate evaluation.

The cell is an input and an output series/shunt SPDT (eight ``sg13_lv_nmos``
devices) selecting a reference line or a longer delay line. Both branches are
always present in the solved network; a bit changes device states only.

What runs today is a ``surrogate``: every switch is a caller-declared on
resistance or off capacitance and each line is a caller-declared uniform
line. Those values are inputs, not foundry data, and the result can never
qualify a cell. The native-device route is returned as a blocked plan because
the PDK NMOS model binding has not been executed in this project.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from metaclaw_solvers.rfic_inverse.coupling import NetworkBlock, compose_networks

from . import records
from .records import Blocked, blocker, metric

COMPONENT = 'phase_cell'
REVISION = 'rfic-array-phase-cell-switched-line-20261002-v1'
EVIDENCE_DOMAIN = 'surrogate'
REFERENCE_OHM = 50.0
SPEED_OF_LIGHT_M_S = 299792458.0
TRANSMISSION_FLOOR = 1e-9
MAX_FREQUENCIES = 64
SCOPE = ('Linear two-state network of declared switch resistances/capacitances and uniform lines between '
         '50-ohm matched ports. No transistor model, layout, extraction, control circuit, corner, power or '
         'switching behaviour is represented.')
LIMITATIONS = (
    'Switch on resistance and off capacitance are caller-declared stand-ins, not sg13_lv_nmos results',
    'Switch geometry parameters are checked against PDK bounds but do not influence this surrogate',
    'Lines are isolated uniform lines with a frequency-independent impedance, eps_eff and attenuation; '
    'bends, vias, branch coupling and dispersion are absent',
    'The RF return is the ideal common node 0; no physical return conductor is modelled',
    'Gate bias resistors, control routing and their RF loading are absent',
    'Matched 50-ohm ports only; the distribution source and amplifier input load are not connected',
)
# name, role, branch, drain net, source net, gate net; shunt devices return to node 0.
DEVICES = (
    ('m_in_ref_ser', 'series', 'reference', 'RF_IN', 'REF_A', 'SEL_N'),
    ('m_in_ref_sh', 'shunt', 'reference', 'REF_A', '0', 'SEL'),
    ('m_in_dly_ser', 'series', 'delay', 'RF_IN', 'DLY_A', 'SEL'),
    ('m_in_dly_sh', 'shunt', 'delay', 'DLY_A', '0', 'SEL_N'),
    ('m_out_ref_ser', 'series', 'reference', 'REF_B', 'RF_OUT', 'SEL_N'),
    ('m_out_ref_sh', 'shunt', 'reference', 'REF_B', '0', 'SEL'),
    ('m_out_dly_ser', 'series', 'delay', 'DLY_B', 'RF_OUT', 'SEL'),
    ('m_out_dly_sh', 'shunt', 'delay', 'DLY_B', '0', 'SEL_N'),
)
LINES = (('tl_ref', 'reference', 'REF_A', 'REF_B'), ('tl_dly', 'delay', 'DLY_A', 'DLY_B'))
# Bounds read from the retained PDK PCell technology file (sg13g2_tech.json, rfnmos/nmos entries).
GEOMETRY = {
    'series_width_um': (0.15, 400.0), 'shunt_width_um': (0.15, 400.0),
    'series_fingers': (1, 40), 'shunt_fingers': (1, 40), 'gate_length_um': (0.13, 10.0),
}
FINGER_WIDTH_UM = (0.15, 10.0)
LENGTHS = {'reference_length_um': (1.0, 5000.0), 'delay_extra_length_um': (1.0, 5000.0)}
SURROGATE = {
    'series_on_ohm': (1e-3, 1e4), 'series_off_f': (1e-18, 1e-11),
    'shunt_on_ohm': (1e-3, 1e4), 'shunt_off_f': (1e-18, 1e-11),
    'line_impedance_ohm': (1.0, 500.0), 'line_eps_eff': (1.0, 20.0), 'line_attenuation_np_per_m': (0.0, 1e4),
}


def explanatory_surrogate():
    """Command 07's explanatory numbers. Synthetic: not a prediction for any process."""
    return {'origin': 'synthetic', 'series_on_ohm': 3.0, 'series_off_f': 20e-15, 'shunt_on_ohm': 3.0,
            'shunt_off_f': 20e-15, 'line_impedance_ohm': 50.0, 'line_eps_eff': 4.0,
            'line_attenuation_np_per_m': 0.0}


def initial_delay_length_m(design_frequency_hz, eps_eff):
    """Lossless seed for the extra half-wave length, pi/beta(f0). The solved cell decides the final value."""
    frequency = records.number(design_frequency_hz, 'design_frequency_hz', low=1.0)
    return SPEED_OF_LIGHT_M_S / (2 * frequency * math.sqrt(records.number(eps_eff, 'eps_eff', low=1.0)))


def series_impedance_transmission(impedance_ohm, reference_ohm=REFERENCE_OHM):
    """S21 = 2 Z0 / (2 Z0 + Z) of one series impedance between equal real references.

    First-order reasoning only (an on resistance or 1/(j omega Coff)); the cell
    itself is always solved as the complete connected network.
    """
    z = complex(impedance_ohm)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError('Finite series impedance required')
    reference = records.number(reference_ohm, 'reference_ohm', low=1e-9)
    return 2 * reference / (2 * reference + z)


def device_states(bit):
    """Truth table for one logical bit: bit 0 selects the reference line, bit 1 the delay line."""
    if type(bit) is not int or bit not in (0, 1):
        raise ValueError('bit must be the integer 0 or 1')
    levels = {'SEL': bit, 'SEL_N': 1 - bit}
    return [{'device': name, 'role': role, 'branch': branch, 'gate_net': gate,
             'gate_level': 'high' if levels[gate] else 'low', 'state': 'on' if levels[gate] else 'off'}
            for name, role, branch, _, _, gate in DEVICES]


def truth_table():
    return {'logical_states': [{'bit': 0, 'nominal_relative_phase_rad': 0.0, 'selected_branch': 'reference'},
                               {'bit': 1, 'nominal_relative_phase_rad': math.pi, 'selected_branch': 'delay'}],
            'control_nets': {'SEL': 'equals the logical bit', 'SEL_N': 'complement of the logical bit'},
            'device_states': {str(bit): device_states(bit) for bit in (0, 1)}}


def topology_decision():
    return {
        'selected': 'switched_line', 'rf_interface': 'single_ended', 'placement': 'before_driver_pa',
        'reason': 'The available amplifier fixture is single-ended; a switched line needs no balun and its '
                  'mechanism is directly traceable from bit to device to route',
        'alternatives': [
            {'topology': 'differential_polarity_reversal', 'status': 'deferred',
             'reason': 'Needs a differential RF chain or a balun whose area and loss are uncounted; the '
                       'amplifier and port contracts here are single-ended'},
            {'topology': 'switched_highpass_lowpass', 'status': 'deferred',
             'reason': 'Needs integrated inductor models with extraction; none is admitted'},
        ],
        'evidence': 'Reasoned from available interfaces only. No candidate has device-level results, so this '
                    'is not a measured trade study',
    }


def parameter_interface():
    rows = []

    def add(name, bounds, unit, kind, target, affects_surrogate, origin):
        rows.append({'name': name, 'kind': kind, 'unit': unit, 'minimum': bounds[0], 'maximum': bounds[1],
                     'physical_target': target, 'scope': 'master', 'affects_surrogate': affects_surrogate,
                     'bounds_origin': origin,
                     'invalidates': ['phase-cell state models', 'integrated channel and beam results']})

    pdk = 'IHP SG13G2 PCell technology file (finger width 0.15-10 um, up to 40 fingers, L 0.13-10 um)'
    add('series_width_um', GEOMETRY['series_width_um'], 'um', 'continuous', 'Total gate width of each series NMOS', False, pdk)
    add('series_fingers', GEOMETRY['series_fingers'], '1', 'integer', 'Gate fingers of each series NMOS', False, pdk)
    add('shunt_width_um', GEOMETRY['shunt_width_um'], 'um', 'continuous', 'Total gate width of each shunt NMOS', False, pdk)
    add('shunt_fingers', GEOMETRY['shunt_fingers'], '1', 'integer', 'Gate fingers of each shunt NMOS', False, pdk)
    add('gate_length_um', GEOMETRY['gate_length_um'], 'um', 'continuous', 'Gate length of all switch NMOS', False, pdk)
    software = 'Software admission range; not a layout rule'
    add('reference_length_um', LENGTHS['reference_length_um'], 'um', 'continuous', 'Reference line length', True, software)
    add('delay_extra_length_um', LENGTHS['delay_extra_length_um'], 'um', 'continuous',
        'Additional length of the delay line over the reference line', True, software)
    return {'variables': rows,
            'operating_controls': [{'name': 'bit', 'values': [0, 1],
                                    'note': 'Operating state, not fabricated geometry; changing it never invalidates passive extraction'}],
            'surrogate_inputs': {name: {'minimum': low, 'maximum': high} for name, (low, high) in SURROGATE.items()}}


def optimization_interface():
    return {
        'variables': [row['name'] for row in parameter_interface()['variables']],
        'effective_variables_now': ['reference_length_um', 'delay_extra_length_um'],
        'objective_metric_ids': ['phase_cell.phase_error_rad', 'phase_cell.insertion_loss_db',
                                 'phase_cell.amplitude_imbalance_db', 'phase_cell.s11_db', 'phase_cell.s22_db'],
        'formulation': 'Minimise the worst normalised violation over frequency and both states before area or loss',
        'hard_constraints': ['sg13_lv_nmos VDS at most 1.5 V', 'finger width 0.15-10 um', 'L 0.13-10 um'],
        'cost_per_candidate': {'native_launches': 0, 'note': 'Surrogate evaluation is in-process linear algebra'},
        'targets': None, 'targets_reason': 'Allocated by the system contract (Command 01); none are defined here',
    }


def _parameters(request):
    value = request['parameters']
    expected = set(GEOMETRY) | set(LENGTHS)
    if set(value) != expected:
        raise ValueError('phase-cell parameters must be exactly: ' + ', '.join(sorted(expected)))
    result = {}
    for name, (low, high) in {**GEOMETRY, **LENGTHS}.items():
        if name.endswith('_fingers'):
            if type(value[name]) is not int or not low <= value[name] <= high:
                raise ValueError(f'{name} must be an integer within [{low}, {high}]')
            result[name] = value[name]
        else:
            result[name] = records.number(value[name], name, low=low, high=high)
    for role in ('series', 'shunt'):
        finger = result[f'{role}_width_um'] / result[f'{role}_fingers']
        if not FINGER_WIDTH_UM[0] <= finger <= FINGER_WIDTH_UM[1]:
            raise ValueError(f'{role} finger width {finger:g} um is outside the PDK range 0.15-10 um')
    return result


def _surrogate(value):
    if not isinstance(value, dict) or set(value) != set(SURROGATE) | {'origin'}:
        raise ValueError('surrogate_model must declare origin and: ' + ', '.join(sorted(SURROGATE)))
    if value['origin'] != 'synthetic':
        raise ValueError("surrogate_model origin must be 'synthetic'; extracted or measured models use another route")
    return dict({name: records.number(value[name], name, low=low, high=high)
                 for name, (low, high) in SURROGATE.items()}, origin='synthetic')


def _analysis(request):
    analysis = request['analysis']
    kind = analysis.get('kind')
    if kind not in ('surrogate_small_signal', 'native_small_signal'):
        raise ValueError('analysis kind must be surrogate_small_signal or native_small_signal')
    expected = {'kind', 'frequencies_hz', 'design_frequency_hz'} | ({'surrogate_model'} if kind == 'surrogate_small_signal' else set())
    if set(analysis) != expected:
        raise ValueError('analysis fields must be exactly: ' + ', '.join(sorted(expected)))
    frequencies = records.frequencies(analysis['frequencies_hz'], maximum=MAX_FREQUENCIES)
    design = records.number(analysis['design_frequency_hz'], 'design_frequency_hz', low=1.0)
    surrogate = _surrogate(analysis['surrogate_model']) if kind == 'surrogate_small_signal' else None
    return kind, frequencies, design, surrogate


def component(request):
    """Component record: every device, line, terminal and its present owner."""
    request = records.validate_request(request, COMPONENT)
    parameters = _parameters(request)
    identity = request['component_id']
    devices = []
    for name, role, branch, drain, source, gate in DEVICES:
        devices.append({
            'id': f'{identity}.{name}', 'name': name, 'role': role, 'branch': branch,
            'model_ref': 'rf_switch_device', 'device': 'sg13_lv_nmos',
            'terminal_nets': {'d': drain, 'g': gate, 's': source, 'b': '0'},
            'parameters': {'w_um': parameters[f'{role}_width_um'], 'ng': parameters[f'{role}_fingers'],
                           'l_um': parameters['gate_length_um']},
            'owner': 'unresolved', 'owner_note': 'Native model binding unqualified; a declared surrogate stands in',
            'layout': None})
    lines = []
    for name, branch, node_a, node_b in LINES:
        length = parameters['reference_length_um'] + (parameters['delay_extra_length_um'] if branch == 'delay' else 0.0)
        lines.append({'id': f'{identity}.{name}', 'name': name, 'branch': branch, 'nets': [node_a, node_b],
                      'length_m': length * 1e-6, 'layer_binding': None,
                      'layer_binding_reason': 'Signal/return layers and width are not selected; no extraction exists',
                      'owner': 'analytical_line_model', 'layout': None})

    def terminal(name, kind, signal, owner, note, **extra):
        return dict({'id': f'{identity}.{name}', 'name': name, 'kind': kind, 'signal_net': signal,
                     'return_net': '0', 'owner': owner, 'note': note}, **extra)

    unowned = 'Circuit reference node 0; no physical return conductor is modelled'
    terminals = [
        terminal('rf_in', 'rf', 'RF_IN', 'ideal_fixture', unowned, reference_impedance_ohm=REFERENCE_OHM,
                 wave_definition=records.WAVE_DEFINITION, reference_plane='phase_cell_input_plane: circuit node only'),
        terminal('rf_out', 'rf', 'RF_OUT', 'ideal_fixture', unowned, reference_impedance_ohm=REFERENCE_OHM,
                 wave_definition=records.WAVE_DEFINITION, reference_plane='phase_cell_output_plane: circuit node only'),
        terminal('sel', 'digital', 'SEL', 'command_09', 'Logical bit from the channel latch; register bit i belongs to ch_i'),
        terminal('vdd_ctrl', 'dc', 'VDD_CTRL', 'command_09', 'Supply of the complement inverter and gate drive'),
        terminal('ground', 'reference', '0', 'unresolved', unowned),
    ]
    return {
        'component_type': 'binary_phase_cell', 'component_id': identity, 'channel_id': request.get('channel_id'),
        'architecture': request['architecture'], 'adapter_revision': REVISION,
        'topology': topology_decision(), 'state_count': 2, 'truth_table': truth_table(),
        'terminals': terminals, 'devices': devices, 'lines': lines,
        'control': {'derivation': 'SEL_N from SEL through one inverter; gates driven through bias resistors',
                    'cells': None, 'cells_reason': 'No digital cell library or gate-resistor realisation is bound '
                                                   '(libs.ref is absent from the retained PDK checkout)',
                    'default_state': None, 'default_state_reason': 'Reset/startup behaviour belongs to Command 09',
                    'gate_high_V': None, 'gate_high_reason': 'Not chosen; the LV NMOS model header states VDS max 1.5 V'},
        'technology_ref': 'ihp_sg13g2_open_preview',
        'actual_device_inserted': False,
    }


def _native_blockers():
    return [
        blocker('DEVICE_RF_ACCURACY_UNQUALIFIED',
                'Native RF-mode PSP has been exercised; measured RF comparison and device access partition are unqualified',
                repair_action='Use switch-evaluate for exploratory native circuit fixtures; validate measured RF accuracy and access ownership for physical use',
                affected_scope='physical phase-cell loss and isolation', owner='command_07'),
        blocker('PASSIVE_EXTRACTION_MISSING', 'Actual PDK devices and line/return geometry exist; local selector routes and passive extraction remain missing',
                repair_action='Generate the line/selector layout on selected layers and extract its multiport network',
                affected_scope='phase, loss and matching of the physical cell', owner='command_05'),
        blocker('CONTROL_CELLS_UNRESOLVED', 'No inverter, gate-resistor or latch realisation is bound',
                repair_action='Bind control cells and their RF loading (Command 09)',
                affected_scope='switching transients and control feedthrough', owner='command_09'),
    ]


def analysis_plan(request):
    """Plan with resource estimate; the native route lists its exact blockers. Launches nothing."""
    request = records.validate_request(request, COMPONENT)
    _parameters(request)
    kind, frequencies, _, _ = _analysis(request)
    count = len(frequencies)
    if kind == 'surrogate_small_signal':
        operations = [{'id': 'two_state_network', 'backend': 'in_process', 'depends_on': [],
                       'description': 'Augmented nodal solve of the complete cell for bit 0 and bit 1',
                       'outputs': ['S[state, f, out, in]', 'metrics']}]
        estimate = {'native_launches': 0, 'linear_solves': 2 * count, 'unknowns_per_solve': 10,
                    'host_memory_bytes': 'below 64 MiB', 'device_memory_bytes': 0, 'wall_seconds': 'below 1'}
        blockers, admission, domain = [], 'admitted_exploratory', EVIDENCE_DOMAIN
    else:
        operations = [
            {'id': 'switch_device_characterization', 'backend': 'ngspice', 'depends_on': [],
             'description': 'Isolated NMOS on/off DC and two-port AC over frequency, bias and geometry'},
            {'id': 'passive_extraction', 'backend': 'unselected_full_wave', 'depends_on': [],
             'description': 'Lines, selectors and return as one state-independent multiport'},
            {'id': 'two_state_composition', 'backend': 'in_process', 'depends_on':
                ['switch_device_characterization', 'passive_extraction'],
             'description': 'Connect native device blocks to the passive multiport for each bit'},
        ]
        estimate = {'native_launches': None, 'reason': 'No PSP launch has been observed on this host; cost unknown'}
        blockers, admission, domain = _native_blockers(), 'blocked', 'device_circuit'
    return {'schema': records.PLAN_SCHEMA, 'component': COMPONENT, 'adapter_revision': REVISION,
            'design_revision_id': request['design_revision_id'], 'architecture': request['architecture'],
            'operations': operations, 'resource_estimate': estimate, 'evidence_domain': domain,
            'reuse': 'A bit change reuses all geometry-dependent products; only the state solve repeats',
            'failure_policy': 'A singular or ill-conditioned state network is reported failed, never zero-filled',
            'blockers': blockers, 'admission': admission,
            'admission_note': 'Exploratory surrogate; cannot satisfy a device, physical or integrated requirement'
                              if kind == 'surrogate_small_signal' else 'Native route blocked'}


def line_admittance(frequency_hz, length_m, surrogate):
    """Two-port Y of a uniform line, exp(+j omega t): gamma = alpha + j beta, forward wave exp(-gamma l)."""
    beta = 2 * math.pi * frequency_hz * math.sqrt(surrogate['line_eps_eff']) / SPEED_OF_LIGHT_M_S
    gamma_l = (surrogate['line_attenuation_np_per_m'] + 1j * beta) * length_m
    sinh = np.sinh(gamma_l)
    if abs(sinh) < 1e-12:
        raise ValueError('Line length is a multiple of a half wavelength with no loss; its Y matrix is singular')
    zc = surrogate['line_impedance_ohm']
    diagonal, transfer = np.cosh(gamma_l) / (zc * sinh), -1 / (zc * sinh)
    return np.array([[diagonal, transfer], [transfer, diagonal]], dtype=complex)


def state_network(bit, frequencies_hz, parameters, surrogate):
    """Complete S[f, out, in] for one bit: both branches and all eight switches are in the network."""
    states = {row['device']: row['state'] for row in device_states(bit)}
    elements = []
    for name, role, _, drain, source, _ in DEVICES:
        on = states[name] == 'on'
        elements.append({'id': name, 'kind': 'R' if on else 'C', 'p': drain, 'n': source,
                         'value': surrogate[f'{role}_on_ohm'] if on else surrogate[f'{role}_off_f']})
    blocks = []
    for name, branch, node_a, node_b in LINES:
        length = (parameters['reference_length_um'] + (parameters['delay_extra_length_um'] if branch == 'delay' else 0.0)) * 1e-6
        data = np.array([line_admittance(f, length, surrogate) for f in frequencies_hz])
        blocks.append(NetworkBlock(name, [(node_a, '0'), (node_b, '0')], 'Y', data))
    solved = compose_networks(frequencies_hz, blocks, elements, [('RF_IN', '0'), ('RF_OUT', '0')],
                              reference_ohm=REFERENCE_OHM)
    return np.asarray(solved['S'])


def wrap_phase(value):
    """Wrap to (-pi, pi]."""
    return -((-value + math.pi) % (2 * math.pi) - math.pi)


def phase_error(h0, h1):
    """arg(H1 conj(H0)) - pi wrapped modulo 2 pi; None when either transmission is a null."""
    if abs(h0) < TRANSMISSION_FLOOR or abs(h1) < TRANSMISSION_FLOOR:
        return None
    return wrap_phase(float(np.angle(h1 * np.conj(h0))) - math.pi)


def metrics_from_states(frequencies_hz, s_by_state, conditions, *, evidence_domain=EVIDENCE_DOMAIN):
    """Command 07 section 8 metrics from S[state, f, out, in]; undefined phase is invalid, not zero."""
    f = np.asarray(frequencies_hz, dtype=float)
    s = np.asarray(s_by_state, dtype=complex)
    if s.shape != (2, len(f), 2, 2) or not np.all(np.isfinite(s)):
        raise ValueError('Complete finite S[state, frequency, out, in] for both states required')
    result = []

    kinds = {'dB': 'log_power_ratio', 'rad': 'angle', '1': 'linear_amplitude_ratio', 's': 'time'}

    def add(name, value, unit, extra, undefined=None):
        scope = dict(conditions, **extra)
        if undefined:
            result.append(metric(name, None, unit, kinds[unit], evidence_domain=evidence_domain, conditions=scope,
                                 validity='invalid', reason_code=undefined))
        else:
            result.append(metric(name, value, unit, kinds[unit], evidence_domain=evidence_domain, conditions=scope))

    def decibel(magnitude):
        return (None, 'TRANSMISSION_NULL') if magnitude < TRANSMISSION_FLOOR else (20 * math.log10(magnitude), None)

    for index, frequency in enumerate(f):
        h = [s[bit, index, 1, 0] for bit in (0, 1)]
        for bit in (0, 1):
            extra = {'frequency_hz': float(frequency), 'bit': bit}
            value, reason = decibel(abs(h[bit]))
            add('phase_cell.insertion_loss_db', None if value is None else -value, 'dB', extra, reason)
            add('phase_cell.transmission_phase_rad', None if reason else float(np.angle(h[bit])), 'rad', extra, reason)
            for name, entry in (('phase_cell.s11_db', s[bit, index, 0, 0]), ('phase_cell.s22_db', s[bit, index, 1, 1])):
                reflection, zero = decibel(abs(entry))
                add(name, reflection, 'dB', extra, 'ZERO_MAGNITUDE' if zero else None)
            add('phase_cell.passivity_margin', float(1 - np.linalg.norm(s[bit, index], 2)), '1', extra)
        extra = {'frequency_hz': float(frequency)}
        error = phase_error(h[0], h[1])
        undefined = 'TRANSMISSION_NULL' if error is None else None
        add('phase_cell.phase_error_rad', error, 'rad', extra, undefined)
        add('phase_cell.relative_phase_rad', None if error is None else float(np.angle(h[1] * np.conj(h[0]))),
            'rad', extra, undefined)
        add('phase_cell.amplitude_imbalance_db',
            None if error is None else 20 * math.log10(abs(h[1]) / abs(h[0])), 'dB', extra, undefined)
    for bit in (0, 1):
        delay, reason = group_delay(f, s[bit, :, 1, 0])
        for index, frequency in enumerate(f):
            add('phase_cell.group_delay_s', None if reason else float(delay[index]), 's',
                {'frequency_hz': float(frequency), 'bit': bit}, reason)
    for name, unit, kind in (('phase_cell.input_p1db_w', 'W', 'power'), ('phase_cell.switching_settling_s', 's', 'time'),
                             ('phase_cell.control_feedthrough_db', 'dB', 'log_power_ratio')):
        result.append(metric(name, None, unit, kind, evidence_domain=evidence_domain, conditions=dict(conditions),
                             validity='unavailable', reason_code='POWER_TRANSIENT_OR_CONTROL_NOT_EVALUATED'))
    return result


def group_delay(frequencies_hz, transmission):
    """-d unwrap(arg H)/d omega; refuses nulls and adjacent samples more than a quarter cycle apart.

    Sampling so coarse that the phase step aliases to a small value cannot be
    detected from the samples; the caller owns an adequate frequency plan.
    """
    f, h = np.asarray(frequencies_hz, dtype=float), np.asarray(transmission, dtype=complex)
    if len(f) < 3:
        return None, 'INSUFFICIENT_FREQUENCY_SAMPLES'
    if np.any(abs(h) < TRANSMISSION_FLOOR):
        return None, 'TRANSMISSION_NULL'
    steps = np.angle(h[1:] * np.conj(h[:-1]))
    if np.any(abs(steps) > math.pi / 2):
        return None, 'UNDERSAMPLED_PHASE'
    phase = np.concatenate([[np.angle(h[0])], np.angle(h[0]) + np.cumsum(steps)])
    return -np.gradient(phase, 2 * math.pi * f), None


def _metric_conditions(kind):
    return {'analysis':kind,'reference_impedance_ohm':REFERENCE_OHM,'source_load':'matched 50 ohm',
            'model':'declared synthetic surrogate'}


def expected_metric_cases(request, metric_id):
    """Both switch states are mandatory independently of the returned rows."""
    base=_metric_conditions(request['analysis']['kind'])
    if metric_id in ('phase_cell.input_p1db_w','phase_cell.switching_settling_s','phase_cell.control_feedthrough_db'):
        return [base]
    paired=('phase_cell.phase_error_rad','phase_cell.relative_phase_rad','phase_cell.amplitude_imbalance_db')
    result=[]
    for f in records.frequencies(request['analysis']['frequencies_hz']):
        if metric_id in paired:result.append(dict(base,frequency_hz=f))
        else:result.extend(dict(base,frequency_hz=f,bit=bit) for bit in (0,1))
    return result


def evaluate(request):
    """Surrogate two-state evaluation. A native request raises ``Blocked`` with its exact dependencies."""
    request = records.validate_request(request, COMPONENT)
    parameters = _parameters(request)
    kind, frequencies, design, surrogate = _analysis(request)
    if kind != 'surrogate_small_signal':
        raise Blocked(_native_blockers())
    s = np.array([state_network(bit, frequencies, parameters, surrogate) for bit in (0, 1)])
    conditions = _metric_conditions(kind)
    metrics = metrics_from_states(frequencies, s, conditions)
    return records.transport({
        'schema': records.RESULT_SCHEMA, 'job_state': 'succeeded', 'component_kind': COMPONENT,
        'architecture': request['architecture'], 'design_revision_id': request['design_revision_id'],
        'component': component(request), 'parameters': parameters,
        'analysis_plan': {'adapter_revision': REVISION, 'analysis': deepcopy(request['analysis'])},
        'initializer': {'delay_extra_length_seed_m': initial_delay_length_m(design, surrogate['line_eps_eff']),
                        'basis': 'pi/beta(f0) for the declared lossless eps_eff; selectors shift the solved value'},
        'metrics': metrics,
        'requirement_evaluations': [records.requirement_evaluation(item, metrics,
                                    expected_cases=expected_metric_cases(request,item['metric']))
                                    for item in request.get('requirements', [])],
        'state_networks': {str(bit): records.network_record(frequencies, s[bit], ['rf_in', 'rf_out'], REFERENCE_OHM)
                           for bit in (0, 1)},
        'state_order': [0, 1],
        'execution': {'native_launches': 0, 'surrogate_model': surrogate},
        'evidence': {'domain': EVIDENCE_DOMAIN, 'physical_qualified': False, 'scope': SCOPE,
                     'limitations': list(LIMITATIONS), 'native_route': analysis_plan(dict(
                         request, analysis={'kind': 'native_small_signal', 'frequencies_hz': frequencies,
                                            'design_frequency_hz': design}))['blockers'],
                     'radiation_scope': None},
    })
