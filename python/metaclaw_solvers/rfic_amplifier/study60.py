"""Closed experimental 60 GHz circuit comparison, separate from the 50 GHz preset.

This module never launches on import. The caller supplies a new finite campaign
ledger and explicitly invokes ``run_study``. Matching bounds are experimental
assumptions, not PDK fabrication limits. Native transistor execution and an
independent network-composition check do not establish physical EM performance.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse.coupling import (
    CONVENTION, NetworkBlock, compose_networks, measured_network,
)
from .native_boundary import (
    TERMINALS, characterize_terminal_network, reference_fixture,
    run_reference_fixture, compile_reference_deck, compile_terminal_deck,
    _dc_values, REVISION as TERMINAL_REVISION,
)
from .circuit import parse_raw
from .source_model import MODEL_REVISION, admitted_models
from .validation import model_limits

SCHEMA = 'metahz.rfic-60ghz-circuit-study/1'
FREQUENCIES_HZ = (58e9, 60e9, 62e9)
COMPOSITION_RELATIVE_TOLERANCE = 1e-6
K_DENOMINATOR_MINIMUM = 1e-15
DC_VOLTAGE_ABSOLUTE_TOLERANCE_V = 1e-12
PROPOSAL_BOUNDS = {
    'cq_ff': (25.0, 60.0),
    'lq_ph': (50.0, 130.0),
    'vcc_v': (1.2, 1.5),
    'vbias_v': (1.05, 1.15),
}


def validate_proposal(value: dict) -> dict:
    """Admit exactly four finite numeric controls; booleans are not numbers."""
    if not isinstance(value, dict) or set(value) != set(PROPOSAL_BOUNDS):
        raise ValueError('Proposal requires exactly cq_ff, lq_ph, vcc_v and vbias_v')
    result = {}
    for name, (low, high) in PROPOSAL_BOUNDS.items():
        number = value[name]
        if type(number) not in (int, float) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'{name} must be finite and within [{low}, {high}]')
        result[name] = float(number)
    return result


def parse_proposal(text: str) -> dict:
    """Strict JSON only: reject fences, duplicate keys, constants and extra text."""
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise ValueError('Proposal must be a nonempty JSON object of at most 4096 characters')

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate proposal key: {key}')
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f'Nonfinite JSON constant: {value}')

    return validate_proposal(json.loads(text, object_pairs_hook=pairs, parse_constant=constant))


def proposal_fixture(proposal: dict) -> dict:
    """Preserve topology and fixed fixtures; apply experimental matching and bias."""
    value = validate_proposal(proposal)
    fixture = reference_fixture(value['vcc_v'], value['vbias_v'])
    capacitance, inductance = value['cq_ff'] * 1e-15, value['lq_ph'] * 1e-12
    replacements = {
        'CQ': capacitance,
        'LQ': inductance,
        'RCQ': 1 / (2 * math.pi * 60e9 * capacitance * 13),
        'RLQ': 2 * math.pi * 60e9 * inductance / 13,
    }
    for element in fixture['elements']:
        if element['id'] in replacements:
            element['value'] = replacements[element['id']]
    return fixture


def _transport(value):
    """Lossless complex representation and finite JSON/YAML-compatible scalars."""
    if isinstance(value, np.ndarray):
        return _transport(value.tolist())
    if isinstance(value, np.generic):
        return _transport(value.item())
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError('Nonfinite complex study result')
        return {'re': float(value.real), 'im': float(value.imag)}
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite study result')
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('Study result keys must be strings')
        return {key: _transport(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_transport(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f'Unsupported study result type: {type(value).__name__}')


def _scattering(value):
    s = np.asarray(value, dtype=complex)
    if s.shape != (len(FREQUENCIES_HZ), 2, 2) or not np.all(np.isfinite(s)):
        raise ValueError('Complete finite 3-frequency by 2 by 2 complex S matrix required')
    return s


def two_port_metrics(s_matrix) -> list[dict]:
    """50-ohm matched small-signal metrics; undefined dB/K remain explicit nulls."""
    rows = []
    for frequency, s in zip(FREQUENCIES_HZ, _scattering(s_matrix)):
        s11, s12, s21, s22 = s[0, 0], s[0, 1], s[1, 0], s[1, 1]
        magnitudes = {name: float(abs(value)) for name, value in
                      (('S11', s11), ('S12', s12), ('S21', s21), ('S22', s22))}
        db = {name: 20 * math.log10(value) if value > 0 else None
              for name, value in magnitudes.items()}
        delta = s11 * s22 - s12 * s21
        denominator = float(2 * abs(s12 * s21))
        k = ((1 - abs(s11)**2 - abs(s22)**2 + abs(delta)**2) / denominator
             if denominator > K_DENOMINATOR_MINIMUM else None)
        rows.append(dict(
            frequency_Hz=frequency, matched_transducer_gain_linear=magnitudes['S21']**2,
            matched_transducer_gain_dB=db['S21'], reverse_transmission_dB=db['S12'],
            s11_dB=db['S11'], s22_dB=db['S22'],
            input_return_loss_dB=-db['S11'] if db['S11'] is not None else None,
            output_return_loss_dB=-db['S22'] if db['S22'] is not None else None,
            magnitudes=magnitudes, zero_magnitude_entries=[key for key, value in magnitudes.items() if value == 0],
            k_factor=float(k) if k is not None else None, delta_magnitude=float(abs(delta)),
            k_denominator=denominator, k_defined=k is not None,
            unconditionally_stable=bool(k > 1 and abs(delta) < 1) if k is not None else None,
            stability_scope='Frequency-local linearized K>1 and abs(Delta)<1; undefined K is not a stability pass',
        ))
    return _transport(rows)


def _compose(fixture, active):
    parts = deepcopy(fixture['elements'])
    for name in ('VCC', 'VBIAS'):
        parts.append(dict(id=name + '_SOURCE', kind='V', p=name, n='0', value=0))
    parts += [dict(id='VC', kind='V', p='COLLECTOR_FEED', n='COLLECTOR', value=0),
              dict(id='VB', kind='V', p='BASE_FEED', n='BASE', value=0)]
    ports = [(fixture['terminal_nodes'][terminal], '0') for terminal in TERMINALS]
    return compose_networks(
        FREQUENCIES_HZ, [NetworkBlock('npn13G3', ports, 'Y', active['Y_S'])],
        parts, fixture['external_ports'],
    )


def dc_voltage_agreement(direct_voltages, active_voltages):
    """Compare native readback using the deck's vntol, not bitwise identity.

    The native decks retain 17 significant digits and use vntol=1e-12 V.
    Independent operating-point readback can differ by a binary64 ulp even
    when the imposed voltage sources contain the exact original DC values.
    """
    if any(not isinstance(value, dict) or set(value) != set(TERMINALS)
           for value in (direct_voltages, active_voltages)):
        raise ValueError('Both DC readbacks require exactly c, b, e and bn')
    values = [[float(value[name]) for name in TERMINALS]
              for value in (direct_voltages, active_voltages)]
    if not np.all(np.isfinite(values)):
        raise ValueError('Nonfinite native DC readback')
    errors = {name: values[1][index] - values[0][index] for index, name in enumerate(TERMINALS)}
    maximum = max(abs(value) for value in errors.values())
    return dict(
        policy='native_voltage_source_readback_vntol_v1',
        direct_terminal_voltages_V=deepcopy(direct_voltages),
        active_terminal_voltages_V=deepcopy(active_voltages),
        active_minus_direct_V=errors, maximum_absolute_error_V=maximum,
        absolute_tolerance_V=DC_VOLTAGE_ABSOLUTE_TOLERANCE_V, relative_tolerance=0.,
        tolerance_basis='The original native decks specify vntol=1e-12 V; raw 17-digit values remain retained',
        passed=maximum <= DC_VOLTAGE_ABSOLUTE_TOLERANCE_V,
    )


def _check_active(active, direct):
    if (list(active['frequencies_Hz']) != list(FREQUENCIES_HZ)
            or active['terminal_order'] != list(TERMINALS)
            or active['convention'] != CONVENTION or active['current_direction'] != 'into_block'):
        raise ValueError('Active terminal basis frequency, order or convention mismatch')
    y = np.asarray(active['Y_S'], dtype=complex)
    if y.shape != (3, 4, 4) or not np.all(np.isfinite(y)):
        raise ValueError('Incomplete or nonfinite four-terminal active matrix')
    dc = active['dc']
    agreement = dc_voltage_agreement(direct['terminal_voltages_V'], dc['terminal_voltages_V'])
    if not agreement['passed']:
        raise ValueError('Active terminal characterization uses a different native DC point')
    violations = model_limits(dc['VBE_V'], dc['VCE_V'], dc['terminal_currents_into_A']['c'])
    if not math.isfinite(dc['temperature_C']) or not -40 <= dc['temperature_C'] <= 125:
        violations.append('Junction temperature outside model-valid -40..125 C')
    if dc['violations'] or violations:
        raise ValueError('Native DC point violates compact-model limits')
    return agreement


def _run_case(root, fixture, ledger, *, case_id, q_reference_Hz, native_options=None):
    root.mkdir()
    yaml_io.write_yaml(root / 'fixture.yaml', _transport(fixture), overwrite=False)
    # Optional cancellation/captured-model controls; absent keeps the legacy call binding.
    options = dict(native_options or {})
    direct = run_reference_fixture(fixture, FREQUENCIES_HZ, root / 'direct', ledger=ledger, **options)
    yaml_io.write_yaml(root / 'direct-response.yaml', _transport(direct), overwrite=False)
    direct_s = _scattering(direct['S'])
    active = characterize_terminal_network(
        direct['terminal_voltages_V'], FREQUENCIES_HZ, root / 'active', ledger=ledger, **options,
    )
    yaml_io.write_yaml(root / 'active-response.yaml', _transport(active), overwrite=False)
    return _finish_case(root, fixture, direct, active, case_id=case_id, q_reference_Hz=q_reference_Hz)


def _finish_case(root, fixture, direct, active, *, case_id, q_reference_Hz,
                 native_directories=('direct', 'active')):
    """Pure numerical finalization shared by fresh execution and raw recovery."""
    direct_s = _scattering(direct['S'])
    agreement = dc_voltage_agreement(direct['terminal_voltages_V'], active['dc']['terminal_voltages_V'])
    yaml_io.write_yaml(root / 'dc-agreement.yaml', _transport(agreement), overwrite=False)
    _check_active(active, direct)
    composed = _compose(fixture, active)
    yaml_io.write_yaml(root / 'composition-response.yaml', _transport(composed), overwrite=False)
    composed_s = _scattering(composed['S'])
    np.savez(root / 'network-arrays.npz', frequencies_Hz=FREQUENCIES_HZ,
             direct_S=direct_s, active_Y_S=active['Y_S'], composed_S=composed_s,
             direct_voltage_basis_rms_V=direct['voltage_basis_rms_V'],
             direct_current_basis_into_rms_A=direct['current_basis_into_rms_A'])
    relative = float(np.linalg.norm(composed_s - direct_s) / max(np.linalg.norm(direct_s), 1e-15))
    comparison = dict(complete_S_relative_error=relative,
                      max_absolute_complex_S_error=float(np.max(abs(composed_s - direct_s))),
                      relative_tolerance=COMPOSITION_RELATIVE_TOLERANCE,
                      maximum_MNA_residual=float(np.max(composed['normalized_residual'])),
                      maximum_scaled_condition=float(np.max(composed['equilibrated_condition'])),
                      passed=relative <= COMPOSITION_RELATIVE_TOLERANCE)
    report = _transport(dict(
        case_id=case_id, fixture=fixture, q_reference_Hz=q_reference_Hz, q_assumption=13,
        frequencies_Hz=FREQUENCIES_HZ, s_matrix=direct_s, metrics=two_port_metrics(direct_s),
        dc=active['dc'], dc_agreement=agreement, model_limits_passed=True,
        supply_powers_delivered_W=direct['supply_powers_delivered_W'], Pdc_total_W=direct['Pdc_total_W'],
        composition=comparison, native_solvers=dict(direct=direct['solver'], active=active['solver']),
        artifacts=dict(fixture='fixture.yaml', direct='direct-response.yaml', active='active-response.yaml',
                       composition='composition-response.yaml', arrays='network-arrays.npz',
                       dc_agreement='dc-agreement.yaml',
                       direct_native_directory=native_directories[0], active_native_directory=native_directories[1]),
        physical_EM_qualified=False,
    ))
    yaml_io.write_yaml(root / 'case-report.yaml', report, overwrite=False)
    if not comparison['passed']:
        raise ValueError(f'{case_id}: independent native/composed full S comparison exceeds 1e-6')
    return report


def run_study(root, proposal: dict, ledger, *, cancel_check=None, model_snapshot=None) -> dict:
    """Execute four bounded native jobs through the supplied fresh campaign ledger.

    The output root may also contain the caller's new ledger. Existing study
    outputs are never overwritten. Failures retain completed raw results and a
    failed report, then propagate to the caller; they cannot select a candidate.
    ``cancel_check`` and a captured ``model_snapshot`` are optional; omitting
    them keeps the original launch binding exactly.
    """
    value = validate_proposal(proposal)
    native_options = {key: item for key, item in (('cancel_check', cancel_check), ('model_snapshot', model_snapshot))
                      if item is not None}
    if ledger is None or not isinstance(getattr(ledger, 'allocation', None), dict):
        raise ValueError('Caller must supply a new explicitly allocated CampaignLedger')
    campaign_id = ledger.allocation.get('campaign_id')
    if not isinstance(campaign_id, str) or not campaign_id:
        raise ValueError('Supplied campaign ledger has no campaign identity')
    root = Path(root)
    targets = ('study-plan.yaml', 'study-report.yaml', 'baseline', 's1')
    if any((root / name).exists() for name in targets):
        raise FileExistsError('Study outputs already exist; retain them and choose a new study output directory')
    root.mkdir(parents=True, exist_ok=True)
    report = dict(
        schema=SCHEMA, campaign_id=campaign_id, created_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        status='running', proposal=value, frequencies_Hz=list(FREQUENCIES_HZ),
        phase_convention=CONVENTION, reference_impedances_ohm=[50., 50.],
        active_model=dict(name='npn13G2', Nx=10, revision=MODEL_REVISION, temperature_C=27,
                          unchanged=True, self_heating=True, electrical_terminal_order=list(TERMINALS)),
        experimental_matching_bounds={key: list(bound) for key, bound in PROPOSAL_BOUNDS.items()},
        assumptions=[
            'L/C proposal bounds are experimental search assumptions, not source-admitted physical realizations.',
            'Baseline preserves source 45 fF / 96 pH and fixed series losses calculated from Q=13 at 50 GHz.',
            'S1 series losses assume Q=13 at 60 GHz; R1/C13, return/substrate fixtures and ideal bias tees remain fixed.',
            'Both cases use numerical return 0.2 ohm / 2 pH and substrate 10 ohm fixtures, not extracted die boundaries.',
            '58/60/62 GHz lie within retained HBT measurements through 65 GHz; this does not qualify complete physical passives.',
            'Matched small-signal gain and DC power do not establish driven efficiency, compression or all-frequency stability.',
        ],
        physical_EM_qualified=False, cases=[],
    )
    yaml_io.write_yaml(root / 'study-plan.yaml', report, overwrite=False)
    try:
        for name, fixture, q_reference in (
            ('baseline', reference_fixture(), 50e9), ('s1', proposal_fixture(value), 60e9),
        ):
            report['cases'].append(_run_case(root / name, fixture, ledger, case_id=name, q_reference_Hz=q_reference,
                                             native_options=native_options))
        baseline, candidate = report['cases']
        report['comparison'] = dict(
            s1_minus_baseline_gain_dB=[
                b['matched_transducer_gain_dB'] - a['matched_transducer_gain_dB']
                if a['matched_transducer_gain_dB'] is not None and b['matched_transducer_gain_dB'] is not None else None
                for a, b in zip(baseline['metrics'], candidate['metrics'])],
            s1_minus_baseline_dc_power_W=candidate['Pdc_total_W'] - baseline['Pdc_total_W'],
            candidate_selected=False,
            selection_scope='A two-case comparison does not establish an optimum or a physically qualified design',
        )
        report['status'] = 'completed'
    except Exception as exc:
        report.update(status='failed', error=dict(type=type(exc).__name__, message=str(exc)))
        yaml_io.write_yaml(root / 'study-report.yaml', _transport(report), overwrite=False)
        raise
    report = _transport(report)
    yaml_io.write_yaml(root / 'study-report.yaml', report, overwrite=False)
    return report


def _decode_complex(value):
    if isinstance(value, dict):
        if set(value) == {'re', 'im'}:
            return complex(value['re'], value['im'])
        return {key: _decode_complex(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_complex(item) for item in value]
    return value


def _read_receipt(directory, campaign_id, case, source_rhs):
    receipt = yaml_io.read_yaml(directory / 'native-receipt.yaml')
    resources = receipt.get('resources', {})
    if (receipt.get('schema') != 'metahz.ado-native-execution/1'
            or receipt.get('campaign_id') != campaign_id or receipt.get('case') != case
            or receipt.get('engine') != 'ngspice' or receipt.get('status') != 'process_completed'
            or receipt.get('exit_code') != 0 or not receipt.get('id')
            or not str(receipt.get('engine_version', '')).startswith('ngspice-47')
            or Path(receipt.get('run_directory', '')).resolve() != directory.resolve()
            or resources.get('frequencies_Hz') != list(FREQUENCIES_HZ)
            or resources.get('source_rhs') != source_rhs or resources.get('native_launches') != 1):
        raise ValueError('Retained native receipt does not bind the completed requested execution')
    log = (directory / 'native.log').read_text(encoding='utf-8', errors='replace').lower()
    if not log.strip() or any(marker in log for marker in (
            'fatal error', 'unknown parameter', 'unknown model', 'timestep too small',
            'doanalyses:', 'error on line', 'syntax error', 'no such vector', 'simulation interrupted')):
        raise ValueError('Retained native log is missing or reports a solver failure')
    # Direct content equality binds retained inputs without introducing a digest audit.
    for source in admitted_models():
        if (directory / 'models' / source.name).read_bytes() != source.read_bytes():
            raise ValueError('Retained compact model input differs from the admitted unchanged model')
    return dict(engine='ngspice', version=receipt['engine_version'],
                receipt_id=receipt['id'], native_executed=True)


def _single_raw(path, frequency=None):
    raw = parse_raw(path)
    if not raw or any(np.asarray(value).shape != (1,) for value in raw.values()):
        raise ValueError('Retained native DC/AC sample must contain exactly one operating point')
    if frequency is None and any(np.any(value.imag != 0) for value in raw.values()):
        raise ValueError('A retained native DC operating point must contain real values')
    if frequency is not None:
        actual = raw.get('frequency')
        if actual is None or actual[0].imag != 0 or not np.isclose(actual[0].real, frequency, rtol=1e-12, atol=0):
            raise ValueError('Retained native AC sample frequency differs from the study')
    return raw


def _check_capture(path, reconstructed, array_keys):
    captured = _decode_complex(yaml_io.read_yaml(path))
    if captured.get('solver') != reconstructed['solver']:
        raise ValueError('Captured response solver identity differs from its native receipt')
    for key in array_keys:
        saved, native = np.asarray(captured.get(key), complex), np.asarray(reconstructed[key], complex)
        if saved.shape != native.shape or not np.array_equal(saved, native):
            raise ValueError('Captured response matrix differs from its original native raw samples: ' + key)


def _reconstruct_case(root, fixture, campaign_id):
    """Reconstruct every native value from retained ASCII raw files without launch."""
    direct_dir, active_dir = root / 'direct', root / 'active'
    direct_solver = _read_receipt(direct_dir, campaign_id, 'direct_native_vbic_RLC_fixture', 6)
    active_solver = _read_receipt(active_dir, campaign_id, 'four_terminal_vbic_linearization', 12)
    if (direct_dir / 'circuit.cir').read_text() != compile_reference_deck(fixture, FREQUENCIES_HZ):
        raise ValueError('Retained direct deck differs from the closed study fixture')
    op = _single_raw(direct_dir / 'op.raw')
    voltages = {name: float(op[f'v({node.lower()})'][0].real)
                for name, node in fixture['terminal_nodes'].items()}
    if (active_dir / 'circuit.cir').read_text() != compile_terminal_deck(voltages, FREQUENCIES_HZ):
        raise ValueError('Retained active deck is not bound to the exact original native DC point')
    direct_v, direct_i = np.zeros((3, 2, 2), complex), np.zeros((3, 2, 2), complex)
    active_v, active_i = np.zeros((3, 4, 4), complex), np.zeros((3, 4, 4), complex)
    for index, frequency in enumerate(FREQUENCIES_HZ):
        for column in range(2):
            raw = _single_raw(direct_dir / f'reference_{index}_{column}.raw', frequency)
            for row, name in enumerate(('rf_in', 'rf_out')):
                direct_v[index, row, column] = raw[f'v({name})'][0]
                direct_i[index, row, column] = -raw[f'i(vp{row})'][0]
        for column in range(4):
            raw = _single_raw(active_dir / f'terminal_{index}_{column}.raw', frequency)
            for row, name in enumerate(TERMINALS):
                active_v[index, row, column] = raw[f'v({name})'][0]
                active_i[index, row, column] = -raw[f'i(vt{row})'][0]
    if not np.allclose(active_v, np.eye(4)[None], rtol=0, atol=1e-12):
        raise ValueError('Retained active voltage basis is not four independent terminal excitations')
    scale = np.maximum(np.linalg.norm(active_i, axis=(1, 2)), 1e-30)
    gauge = np.linalg.norm(active_i.sum(axis=2), axis=1) / scale
    kcl = np.linalg.norm(active_i.sum(axis=1), axis=1) / scale
    if max(float(gauge.max()), float(kcl.max())) > 1e-7:
        raise ValueError('Retained active matrix violates electrical gauge or KCL')
    supplies = {name: -float(op[f'v({name.lower()})'][0].real) * float(op[f'i({name.lower()}_source)'][0].real)
                for name in fixture['supplies']}
    direct = dict(solver=direct_solver, terminal_voltages_V=voltages,
                  S=measured_network(direct_v, direct_i)['S'],
                  supply_powers_delivered_W=supplies, Pdc_total_W=sum(supplies.values()),
                  voltage_basis_rms_V=direct_v, current_basis_into_rms_A=direct_i)
    active = dict(schema='metahz.rfic-native-terminal-network/1', revision=TERMINAL_REVISION,
                  model_revision=MODEL_REVISION, solver=active_solver,
                  dc=_dc_values(_single_raw(active_dir / 'op.raw')),
                  frequencies_Hz=np.asarray(FREQUENCIES_HZ), terminal_order=list(TERMINALS),
                  Y_S=active_i, voltage_basis_rms_V=active_v, current_basis_into_rms_A=active_i,
                  gauge_residual=gauge, KCL_residual=kcl, convention=CONVENTION,
                  current_direction='into_block')
    _check_capture(root / 'direct-response.yaml', direct, ('S', 'voltage_basis_rms_V', 'current_basis_into_rms_A'))
    _check_capture(root / 'active-response.yaml', active, ('Y_S', 'voltage_basis_rms_V', 'current_basis_into_rms_A'))
    return direct, active


def finalize_retained_study(root) -> dict:
    """Re-evaluate original raw evidence under the repaired DC-readback gate.

    This function does not discover/launch an executable, instantiate a ledger,
    reserve jobs, or replace original reports. Recovery has distinct artifacts.
    """
    root = Path(root)
    if (root / 'recovery-report.yaml').exists() or any((root / case / 'recovery').exists() for case in ('baseline', 's1')):
        raise FileExistsError('Retained study recovery already has immutable artifacts')
    plan = yaml_io.read_yaml(root / 'study-plan.yaml')
    original = yaml_io.read_yaml(root / 'study-report.yaml')
    proposal = validate_proposal(plan.get('proposal'))
    expected_active = dict(name='npn13G2', Nx=10, revision=MODEL_REVISION, temperature_C=27,
                           unchanged=True, self_heating=True, electrical_terminal_order=list(TERMINALS))
    if (plan.get('schema') != SCHEMA or not isinstance(plan.get('campaign_id'), str) or not plan.get('campaign_id')
            or plan.get('frequencies_Hz') != list(FREQUENCIES_HZ)
            or plan.get('phase_convention') != CONVENTION
            or plan.get('reference_impedances_ohm') != [50., 50.]
            or plan.get('active_model') != expected_active or plan.get('physical_EM_qualified') is not False
            or plan.get('experimental_matching_bounds') != {key: list(value) for key, value in PROPOSAL_BOUNDS.items()}
            or original.get('schema') != SCHEMA or original.get('status') != 'failed'
            or any(original.get(key) != plan.get(key) for key in ('campaign_id', 'proposal', 'frequencies_Hz', 'active_model'))):
        raise ValueError('Original study plan/report do not bind this closed failed experiment')
    fixtures = [('baseline', reference_fixture(), 50e9), ('s1', proposal_fixture(proposal), 60e9)]
    # Verify both saved input fixtures before writing any recovery artifacts.
    for name, fixture, _ in fixtures:
        if yaml_io.read_yaml(root / name / 'fixture.yaml') != _transport(fixture):
            raise ValueError('Retained case fixture differs from the study proposal: ' + name)
    report = deepcopy(plan)
    report.update(status='running', cases=[], recovery=dict(
        recovered_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        original_report='study-report.yaml', original_status='failed',
        amendment='Replace bitwise DC dictionary equality with the original native vntol=1e-12 V readback gate',
        original_native_evidence_preserved=True, native_jobs_launched=0, ledger_mutated=False,
        raw_reconstruction=True, absolute_DC_tolerance_V=DC_VOLTAGE_ABSOLUTE_TOLERANCE_V,
    ))
    receipt_ids = []
    try:
        for name, fixture, q_reference in fixtures:
            direct, active = _reconstruct_case(root / name, fixture, plan['campaign_id'])
            receipt_ids.extend((direct['solver']['receipt_id'], active['solver']['receipt_id']))
            if len(receipt_ids) != len(set(receipt_ids)):
                raise ValueError('Retained cases reuse a native execution identity')
            target = root / name / 'recovery'
            target.mkdir()
            for filename, value in (('fixture.yaml', fixture), ('direct-response.yaml', direct), ('active-response.yaml', active)):
                yaml_io.write_yaml(target / filename, _transport(value), overwrite=False)
            case = _finish_case(target, fixture, direct, active, case_id=name, q_reference_Hz=q_reference,
                                native_directories=('../direct', '../active'))
            case['recovery_artifact_directory'] = name + '/recovery'
            report['cases'].append(case)
        baseline, candidate = report['cases']
        report['comparison'] = dict(
            s1_minus_baseline_gain_dB=[
                b['matched_transducer_gain_dB'] - a['matched_transducer_gain_dB']
                if a['matched_transducer_gain_dB'] is not None and b['matched_transducer_gain_dB'] is not None else None
                for a, b in zip(baseline['metrics'], candidate['metrics'])],
            s1_minus_baseline_dc_power_W=candidate['Pdc_total_W'] - baseline['Pdc_total_W'],
            candidate_selected=False,
            selection_scope='A two-case comparison does not establish an optimum or a physically qualified design',
        )
        report['recovery']['retained_native_receipt_ids'] = receipt_ids
        report['status'] = 'completed'
    except Exception as exc:
        report.update(status='failed', error=dict(type=type(exc).__name__, message=str(exc)))
        yaml_io.write_yaml(root / 'recovery-report.yaml', _transport(report), overwrite=False)
        raise
    report = _transport(report)
    yaml_io.write_yaml(root / 'recovery-report.yaml', report, overwrite=False)
    return report
