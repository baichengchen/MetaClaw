"""Bounded native transistor-model amplifier adapter for one array channel.

The circuit is the retained 60 GHz common-emitter fixture
(``rfic_amplifier.study60.proposal_fixture``): the unchanged IHP npn13G2 VBIC
model with lumped matching, bias-tee and return fixtures. One evaluation is
one ngspice process through ``rfic_amplifier.native_boundary`` and the
caller's ``CampaignLedger``. Results are ``device_circuit`` evidence. No
element here is extracted layout, so nothing qualifies a physical amplifier.

Importing this module launches nothing. ``evaluate`` is the only launching
function and refuses to run without a ledger family allocated for it.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import numpy as np

from metaclaw_core import rfic_circuit_t1_contract as t1_contract
from metaclaw_solvers.rfic_amplifier import native_boundary, study60
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier.circuit_t1 import operating_point, verify_consumed_models
from metaclaw_solvers.rfic_amplifier.source_model import MODEL_REVISION
from metaclaw_solvers.rfic_inverse.objectives import amplifier_metrics

from . import records
from .records import Blocked, blocker, metric

COMPONENT = 'amplifier'
FAMILY = 'array_amplifier'
REVISION = 'rfic-array-amplifier-adapter-20261002-v1'
EVIDENCE_DOMAIN = 'device_circuit'
REFERENCE_OHM = 50.0
TIMEOUT_SECONDS = t1_contract.NATIVE_TIMEOUT_SECONDS
MAX_FREQUENCIES = 32
# Retained npn13G2 S-parameter measurement coverage; outside it the model is unexamined.
MODEL_FREQUENCY_SCOPE_HZ = (1e8, 65e9)
PHASE_MAGNITUDE_FLOOR = 1e-9
PARAMETERS = (
    ('cq_ff', 'fF', 'F', 1e-15, 'Series input matching capacitance CQ (lumped, Q=13 series loss at 60 GHz)'),
    ('lq_ph', 'pH', 'H', 1e-12, 'Shunt matching/bias inductance LQ (lumped, Q=13 series loss at 60 GHz)'),
    ('vcc_v', 'V', 'V', 1.0, 'Collector supply VCC'),
    ('vbias_v', 'V', 'V', 1.0, 'Base-bias supply VBIAS'),
)
SCOPE = ('Compact-circuit small-signal response between 50-ohm matched ports. Matching, bias feed, DC block, '
         'emitter return and substrate tie are ideal or numerical fixtures; no layout, passive extraction, '
         'EM, large-signal, corner or measurement evidence.')
LIMITATIONS = (
    'Matching elements are lumped values with a fixed series loss, not physical structures',
    'Return and substrate paths are numerical fixtures (0.2 ohm / 2 pH and 10 ohm), not extracted conductors',
    'Typical corner at 27 C only; Nx is fixed at 10',
    'Stability is sampled at the requested frequencies between 50-ohm terminations only',
    'An isolated 50-ohm characterization is not the response into a coupled antenna load',
    'Sixteen instances of this master assume isolation; no instance routing, supply drop or thermal coupling',
)


def parameter_interface():
    """Editable variables with engineering unit, SI mapping, bounds and invalidation."""
    rows = []
    for name, unit, si_unit, scale, target in PARAMETERS:
        low, high = study60.PROPOSAL_BOUNDS[name]
        rows.append({
            'name': name, 'kind': 'continuous', 'unit': unit, 'si_unit': si_unit, 'si_scale': scale,
            'minimum': low, 'maximum': high, 'physical_target': target, 'scope': 'master',
            'bounds_origin': 'Experimental search bounds of the retained 60 GHz study; not PDK fabrication limits',
            'invalidates': ['amplifier device-circuit results', 'integrated channel and beam results'],
            'reuses': ['passive antenna extraction', 'phase-cell passive geometry']})
    fixed = [
        {'name': 'Nx', 'value': 10, 'reason': 'The retained fixture and its model admission use Nx=10; another '
                                              'emitter count needs a new device admission'},
        {'name': 'temperature_C', 'value': 27.0, 'reason': 'Only the nominal temperature has been exercised'},
        {'name': 'corner', 'value': 'hbt_typ', 'reason': 'Only the typical corner has been exercised'},
    ]
    return {'variables': rows, 'fixed': fixed}


def optimization_interface():
    """What a search may vary and what it is scored on; targets come from the system spec."""
    return {
        'variables': [row['name'] for row in parameter_interface()['variables']],
        'objective_metric_ids': ['amplifier.transducer_gain_db', 'amplifier.s11_db', 'amplifier.s22_db',
                                 'amplifier.mu', 'amplifier.mu_prime', 'amplifier.dc_power_w'],
        'hard_constraints': ['npn13G2 VBE 0.65-0.96 V', 'npn13G2 VCE 0.4-1.6 V', 'collector current below 3 mA per stripe',
                             'junction temperature -40..125 C'],
        'cost_per_candidate': {'native_launches': 1, 'charged_even_on_failure': True},
        'targets': None, 'targets_reason': 'Allocated by the system contract (Command 01); none are defined here',
        'prior_result': {'ref': 'docs/rfic-studio/circuit-t1/NATIVE_RUN.md',
                         'summary': 'A 38-attempt search on this topology and these variables found no point '
                                    'meeting 10 dB gain, -10 dB match and mu >= 1.05 together'},
    }


def _parameters(request):
    try:
        return study60.validate_proposal(request['parameters'])
    except ValueError as exc:
        raise ValueError('amplifier parameters: ' + str(exc)) from exc


def _analysis(request):
    analysis = request['analysis']
    if set(analysis) != {'kind', 'frequencies_hz'} or analysis['kind'] not in ('small_signal', 'nonlinear_power'):
        raise ValueError('analysis requires kind (small_signal or nonlinear_power) and frequencies_hz')
    return analysis['kind'], records.frequencies(analysis['frequencies_hz'], maximum=MAX_FREQUENCIES)


def component(request):
    """Component record with real terminal and parasitic ownership for this fixture."""
    request = records.validate_request(request, COMPONENT)
    fixture = study60.proposal_fixture(_parameters(request))
    identity = request['component_id']
    nodes = fixture['terminal_nodes']

    def terminal(name, kind, signal, return_net, owner, note, **extra):
        return dict({'id': f'{identity}.{name}', 'name': name, 'kind': kind, 'signal_net': signal,
                     'return_net': return_net, 'owner': owner, 'note': note}, **extra)

    unowned_return = ('Circuit reference node 0. No physical return conductor is modelled; the assembly must '
                      'supply and extract one before any integrated claim.')
    terminals = [
        terminal('rf_in', 'rf', 'RF_IN', '0', 'ideal_fixture', unowned_return,
                 reference_impedance_ohm=REFERENCE_OHM, wave_definition=records.WAVE_DEFINITION,
                 reference_plane='pa_input_plane: circuit node ahead of CQ; no geometric plane exists yet'),
        terminal('rf_out', 'rf', 'RF_OUT', '0', 'ideal_fixture', unowned_return,
                 reference_impedance_ohm=REFERENCE_OHM, wave_definition=records.WAVE_DEFINITION,
                 reference_plane='pa_output_plane: circuit node after the ideal DC block; no geometric plane exists yet'),
        terminal('vcc', 'dc', 'VCC', '0', 'ideal_fixture', 'Ideal supply through a 1 uH feed; no supply routing or decoupling'),
        terminal('vbias', 'dc', 'VBIAS', '0', 'ideal_fixture', 'Ideal bias supply reached through LQ; no bias generator'),
        terminal('emitter_return', 'reference', nodes['e'], '0', 'ideal_fixture',
                 '0.2 ohm + 2 pH numerical return between the emitter and node 0'),
        terminal('substrate', 'reference', nodes['bn'], '0', 'ideal_fixture',
                 '10 ohm numerical tie from the compact substrate terminal to node 0'),
    ]
    device = {'id': f'{identity}.q1', 'model_ref': 'rf_gain_device', 'device': 'npn13G2', 'parameters': {'Nx': 10},
              'model_revision': MODEL_REVISION, 'terminal_order': list(native_boundary.TERMINALS),
              'terminal_nets': dict(nodes), 'owner': 'compact_model',
              'layout': None, 'layout_reason': 'No placed device geometry in this formulation'}
    elements = [dict(element, owner='ideal_fixture', layout=None) for element in fixture['elements']]
    return {
        'component_type': 'tx_amplifier', 'component_id': identity, 'channel_id': request.get('channel_id'),
        'architecture': request['architecture'], 'adapter_revision': REVISION,
        'topology': {'family': 'single_stage_common_emitter', 'stages': 1, 'differential': False,
                     'source': 'IHP AnalogAcademy module 2 input-matching schematic, retained 60 GHz fixture'},
        'placement': 'after_binary_phase_cell', 'terminals': terminals, 'devices': [device], 'elements': elements,
        'supplies_V': dict(fixture['supplies']), 'technology_ref': 'ihp_sg13g2_open_preview',
        'instance_note': None if request.get('channel_id') is None else
            'Instance evaluation equals the master: no instance routing, supply or load is modelled',
    }


def analysis_plan(request, *, ledger_allocation=None):
    """Reviewable plan: operations, resource estimate, outputs and exact blockers. Launches nothing."""
    request = records.validate_request(request, COMPONENT)
    if request['analysis'].get('kind') == 'nonlinear_power':
        from . import nonlinear
        return nonlinear.analysis_plan(request, ledger_allocation=ledger_allocation)
    _parameters(request)
    kind, frequencies = _analysis(request)
    blockers = []
    outside = [f for f in frequencies if not MODEL_FREQUENCY_SCOPE_HZ[0] <= f <= MODEL_FREQUENCY_SCOPE_HZ[1]]
    if outside:
        blockers.append(blocker(
            'BAND_OUTSIDE_MODEL_SCOPE', f'{len(outside)} frequencies lie outside the 0.1-65 GHz measured model coverage',
            repair_action='Restrict the analysis frequencies or admit a model with documented coverage',
            affected_scope='requested frequencies', owner='command_02'))
    if ledger_allocation is None or FAMILY not in ledger_allocation.get('families', {}):
        blockers.append(blocker(
            'FRESH_BUDGET_REQUIRED',
            f'No campaign ledger with family {FAMILY!r} was supplied; earlier RFIC budgets are spent or belong to other campaigns',
            repair_action=f'Root creates a new CampaignLedger whose allocation contains family {FAMILY!r}',
            affected_scope='native execution', owner='root'))
    count = len(frequencies)
    return {
        'schema': records.PLAN_SCHEMA, 'component': COMPONENT, 'adapter_revision': REVISION,
        'design_revision_id': request['design_revision_id'], 'architecture': request['architecture'],
        'operations': [
            {'id': 'native_dc_ac', 'backend': 'ngspice', 'backend_version': 'ngspice-47', 'depends_on': [],
             'description': 'DC operating point, then two independent port excitations at each frequency',
             'model_refs': ['rf_gain_device'], 'outputs': ['op.raw', 'reference_<f>_<port>.raw', 'native-receipt.yaml']},
            {'id': 'network_and_metrics', 'backend': 'in_process', 'depends_on': ['native_dc_ac'],
             'description': 'Complete 2x2 S from both excitations, DC point, model-limit check, metrics',
             'outputs': ['result']},
        ],
        'resource_estimate': {
            'native_launches': 1, 'dc_points': 1, 'source_rhs': 2 * count, 'frequencies': count, 'threads': 2,
            'timeout_seconds': TIMEOUT_SECONDS, 'host_memory_ceiling_bytes': 4 * 1024**3,
            'artifact_ceiling_bytes': 256 * 1024**2, 'device_memory_bytes': 0,
            'observed_reference': {'ref': 'docs/rfic-studio/circuit-t1/native-summary.yaml',
                                   'observation': 'Pilot maximum 0.5 s per attempt at 14 frequencies on this host',
                                   'is_guarantee': False},
            'ledger_charge': 'One execution of the family per launch, charged even when the launch fails'},
        'precision': 'ngspice double precision; reltol 1e-9, abstol 1e-15, vntol 1e-12',
        'stopping_criteria': 'Single deterministic solve; timeout, memory or artifact ceiling aborts the launch',
        'reuse': 'A retained run directory can be re-read without a launch (amplifier-replay)',
        'failure_policy': 'No automatic retry; a failed launch stays charged and is reported failed',
        'evidence_domain': EVIDENCE_DOMAIN, 'blockers': blockers,
        'admission': 'blocked' if blockers else 'admitted_exploratory',
        'admission_note': 'Exploratory: device-circuit evidence cannot satisfy a physical or integrated requirement',
    }


def _metric_conditions():
    return {'temperature_C':27.0,'corner':'hbt_typ','reference_impedance_ohm':REFERENCE_OHM,
            'source_load':'matched 50 ohm','analysis':'small_signal'}


def expected_metric_cases(request, metric_id):
    """Frozen fixture cases from the request, independent of any response rows."""
    base=_metric_conditions()
    if metric_id in ('amplifier.dc_power_w','amplifier.collector_current_a','amplifier.vbe_v',
                     'amplifier.vce_v','amplifier.self_heating_rise_k'):
        return [dict(temperature_C=base['temperature_C'],corner=base['corner'],analysis='dc_operating_point')]
    if metric_id in ('amplifier.output_power_w','amplifier.pae','amplifier.input_p1db_w'):
        return [{'analysis':'nonlinear_power'}]
    return [dict(base,frequency_hz=f) for f in records.frequencies(request['analysis']['frequencies_hz'])]


def metrics_from_network(frequencies_hz, s_matrix, dc):
    """Finite per-frequency and DC metrics; undefined quantities are invalid, never clamped."""
    f = np.asarray(frequencies_hz, dtype=float)
    s = np.asarray(s_matrix, dtype=complex)
    if s.shape != (len(f), 2, 2) or not np.all(np.isfinite(s)):
        raise ValueError('Complete finite two-port S matrix required at every frequency')
    violations = list(dc['model_limit_violations'])
    base = _metric_conditions()
    rows = amplifier_metrics(f, s, dc['Pdc_total_W'], t1_contract.TARGETS['spec'])['frequencies']
    result = []

    def add(name, value, unit, kind, conditions, *, undefined=None):
        reason = 'MODEL_LIMIT_VIOLATION' if violations else undefined
        if reason:
            result.append(metric(name, None, unit, kind, evidence_domain=EVIDENCE_DOMAIN, conditions=conditions,
                                 validity='invalid', reason_code=reason))
        else:
            result.append(metric(name, value, unit, kind, evidence_domain=EVIDENCE_DOMAIN, conditions=conditions))

    for frequency, matrix, row in zip(f, s, rows):
        conditions = dict(base, frequency_hz=float(frequency))
        magnitude = {key: abs(matrix[i, j]) for key, (i, j) in
                     {'s11': (0, 0), 's12': (0, 1), 's21': (1, 0), 's22': (1, 1)}.items()}

        def decibel(key):
            return (20 * math.log10(magnitude[key]), None) if magnitude[key] > 0 else (None, 'ZERO_MAGNITUDE')

        for name, key in (('amplifier.transducer_gain_db', 's21'), ('amplifier.s11_db', 's11'),
                          ('amplifier.s22_db', 's22'), ('amplifier.reverse_transmission_db', 's12')):
            value, reason = decibel(key)
            add(name, value, 'dB', 'log_power_ratio', conditions, undefined=reason)
        null_transmission = magnitude['s21'] < PHASE_MAGNITUDE_FLOOR
        add('amplifier.s21_phase_rad', None if null_transmission else float(np.angle(matrix[1, 0])), 'rad', 'angle',
            conditions, undefined='TRANSMISSION_NULL' if null_transmission else None)
        for name, key in (('amplifier.mu', 'mu'), ('amplifier.mu_prime', 'mu_prime'), ('amplifier.k_factor', 'K')):
            add(name, row[key], '1', 'linear_amplitude_ratio', conditions,
                undefined=None if row[key] is not None else 'STABILITY_UNDEFINED')
    dc_conditions = {key: base[key] for key in ('temperature_C', 'corner')}
    dc_conditions['analysis'] = 'dc_operating_point'
    # DC readings stay valid when a limit is violated: they are the evidence of the violation.
    for name, value, unit, kind in (
            ('amplifier.dc_power_w', dc['Pdc_total_W'], 'W', 'power'),
            ('amplifier.collector_current_a', dc['collector_current_A'], 'A', 'current'),
            ('amplifier.vbe_v', dc['VBE_V'], 'V', 'voltage'), ('amplifier.vce_v', dc['VCE_V'], 'V', 'voltage'),
            ('amplifier.self_heating_rise_k', dc['self_heating_rise_K'], 'K', 'temperature_difference')):
        result.append(metric(name, value, unit, kind, evidence_domain=EVIDENCE_DOMAIN, conditions=dc_conditions))
    for name, unit, kind in (('amplifier.output_power_w', 'W', 'power'), ('amplifier.pae', '1', 'linear_power_ratio'),
                             ('amplifier.input_p1db_w', 'W', 'power')):
        result.append(metric(name, None, unit, kind, evidence_domain=EVIDENCE_DOMAIN,
                             conditions={'analysis': 'nonlinear_power'},
                             validity='unavailable', reason_code='NONLINEAR_ANALYSIS_NOT_RUN'))
    return result


def _result(request, frequencies, response, dc, *, native, launched, model_binding):
    s = np.asarray(response['S'], dtype=complex)
    metrics = metrics_from_network(frequencies, s, dc)
    violations = list(dc['model_limit_violations'])
    return records.transport({
        'schema': records.RESULT_SCHEMA, 'job_state': 'succeeded', 'component_kind': COMPONENT,
        'architecture': request['architecture'], 'design_revision_id': request['design_revision_id'],
        'component': component(request), 'parameters': _parameters(request),
        'analysis_plan': {'adapter_revision': REVISION, 'analysis': deepcopy(request['analysis'])},
        'operating_point': dc, 'metrics': metrics,
        'requirement_evaluations': [records.requirement_evaluation(item, metrics,
                                    expected_cases=expected_metric_cases(request,item['metric']))
                                    for item in request.get('requirements', [])],
        'network': records.network_record(frequencies, s, ['rf_in', 'rf_out'], REFERENCE_OHM),
        'execution': {'native': native, 'native_launches': 1 if launched else 0, 'model_binding': model_binding,
                      'model_revision': MODEL_REVISION},
        'evidence': {'domain': EVIDENCE_DOMAIN, 'physical_qualified': False, 'model_limits_passed': not violations,
                     'model_limit_violations': violations, 'scope': SCOPE, 'limitations': list(LIMITATIONS),
                     'radiation_scope': None},
    })


def _dc(run_dir, fixture, response):
    dc = operating_point(parse_raw(Path(run_dir) / 'op.raw'), fixture)
    power = records.number(float(response['Pdc_total_W']), 'DC power')
    dc.update(supply_powers_delivered_W={name: float(value) for name, value in
                                         response['supply_powers_delivered_W'].items()}, Pdc_total_W=power)
    return dc


def evaluate(request, run_dir, *, ledger, cancel_check=None, model_snapshot=None, execution_context=None):
    """One charged native launch under the caller's fresh ledger; fails closed without one."""
    request = records.validate_request(request, COMPONENT)
    if request['analysis'].get('kind') == 'nonlinear_power':
        if execution_context is not None:raise ValueError('Component completion search supports small signal only')
        from . import nonlinear
        return nonlinear.evaluate(request, run_dir, ledger=ledger, cancel_check=cancel_check, model_snapshot=model_snapshot)
    allocation = getattr(ledger, 'allocation', None)
    plan = analysis_plan(request, ledger_allocation=allocation if isinstance(allocation, dict) else None)
    if execution_context is not None:
        from .component_execution import NativeCompletionExecution,policy
        if not isinstance(execution_context,NativeCompletionExecution) or execution_context.ledger is not ledger:
            raise ValueError('Typed original campaign execution context required')
        policy(ledger,execution_context.authority_ref)
        plan['blockers']=[b for b in plan['blockers'] if b.get('code')!='FRESH_BUDGET_REQUIRED']
    if plan['blockers']:
        raise Blocked(plan['blockers'])
    _, frequencies = _analysis(request)
    fixture = study60.proposal_fixture(_parameters(request))
    response = native_boundary.run_reference_fixture(
        fixture, frequencies, run_dir, ledger=ledger, cancel_check=cancel_check, family=FAMILY,
        timeout_seconds=TIMEOUT_SECONDS, case=f'{request["design_revision_id"]}:{request["component_id"]}',
        model_snapshot=model_snapshot,execution_context=execution_context)
    binding = None if model_snapshot is None else verify_consumed_models(run_dir, model_snapshot)
    result=_result(request, frequencies, response, _dc(run_dir, fixture, response),
                   native=response['solver'], launched=True, model_binding=binding)
    if execution_context is not None:execution_context.validated(run_dir,request)
    return result


def replay(request, run_dir):
    """Rebuild the result from a retained run directory. Never discovers or launches ngspice."""
    request = records.validate_request(request, COMPONENT)
    if request['analysis'].get('kind') == 'nonlinear_power':
        from . import nonlinear
        return nonlinear.replay(request, run_dir)
    kind, frequencies = _analysis(request)
    if kind != 'small_signal':
        raise ValueError('Only a retained small-signal run can be replayed')
    fixture = study60.proposal_fixture(_parameters(request))
    root = Path(run_dir)
    if (root / 'circuit.cir').read_text(encoding='ascii') != native_boundary.compile_reference_deck(fixture, frequencies):
        raise ValueError('Retained deck differs from the requested parameters or frequencies')
    response = native_boundary.read_reference_response(fixture, frequencies, root)
    return _result(request, frequencies, response, _dc(root, fixture, response),
                   native=None, launched=False, model_binding=None)
