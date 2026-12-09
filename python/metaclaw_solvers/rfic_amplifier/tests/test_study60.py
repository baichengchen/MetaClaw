"""Closed study contracts and independent algebra; never execute native jobs."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_solvers.rfic_amplifier import study60
from metaclaw_solvers.rfic_amplifier.native_boundary import reference_fixture, compile_reference_deck


PROPOSAL = dict(cq_ff=37.5, lq_ph=80, vcc_v=1.3, vbias_v=1.10)


def test_strict_proposal_rejects_ambiguous_or_executable_model_output():
    assert study60.parse_proposal(json.dumps(PROPOSAL)) == PROPOSAL
    invalid = ['[]', '{}', 'null', '```json\n' + json.dumps(PROPOSAL) + '\n```',
               json.dumps(PROPOSAL) + ' extra',
               '{"cq_ff":37.5,"cq_ff":40,"lq_ph":80,"vcc_v":1.3,"vbias_v":1.1}',
               '{"cq_ff":NaN,"lq_ph":80,"vcc_v":1.3,"vbias_v":1.1}',
               '{"cq_ff":1e999,"lq_ph":80,"vcc_v":1.3,"vbias_v":1.1}',
               json.dumps(dict(PROPOSAL, code='launch something'))]
    for text in invalid:
        with pytest.raises(ValueError):
            study60.parse_proposal(text)
    for name, (low, high) in study60.PROPOSAL_BOUNDS.items():
        for rejected in (low - 1e-5, high + 1e-5, True, '50', None, math.nan, math.inf):
            with pytest.raises(ValueError):
                study60.validate_proposal(dict(PROPOSAL, **{name: rejected}))
        for admitted in (low, high):
            assert study60.validate_proposal(dict(PROPOSAL, **{name: admitted}))[name] == admitted


def test_proposed_fixture_changes_only_declared_matching_and_bias():
    before = reference_fixture(PROPOSAL['vcc_v'], PROPOSAL['vbias_v'])
    frozen = deepcopy(before)
    proposed = study60.proposal_fixture(PROPOSAL)
    assert before == frozen
    assert proposed['supplies'] == before['supplies']
    parts = {element['id']: element for element in proposed['elements']}
    for element in before['elements']:
        if element['id'] not in ('CQ', 'LQ', 'RCQ', 'RLQ'):
            assert parts[element['id']] == element
    assert parts['CQ']['value'] == pytest.approx(37.5e-15)
    assert parts['LQ']['value'] == pytest.approx(80e-12)
    assert parts['RCQ']['value'] == pytest.approx(1 / (2 * math.pi * 60e9 * 37.5e-15 * 13))
    assert parts['RLQ']['value'] == pytest.approx(2 * math.pi * 60e9 * 80e-12 / 13)
    # Constant reactance scaling preserves the old series loss, not the capacitance.
    originals = {element['id']: element for element in before['elements']}
    assert parts['RCQ']['value'] == pytest.approx(originals['RCQ']['value'])
    assert parts['RLQ']['value'] == pytest.approx(originals['RLQ']['value'])
    deck = compile_reference_deck(proposed, study60.FREQUENCIES_HZ)
    assert 'XQ COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10' in deck
    assert '.temp 27' in deck
    for frequency in study60.FREQUENCIES_HZ:
        assert deck.count(f'ac lin 1 {frequency:.17g} {frequency:.17g}') == 2


def test_metrics_use_correct_transmission_direction_and_missing_singular_k():
    s = np.array([[[.2, .05], [2, .3]], [[0, 0], [3, 0]], [[.1j, .02j], [0, .2]]], complex)
    rows = study60.two_port_metrics(s)
    assert rows[0]['matched_transducer_gain_dB'] == pytest.approx(20 * math.log10(2))
    assert rows[0]['reverse_transmission_dB'] == pytest.approx(20 * math.log10(.05))
    assert rows[0]['input_return_loss_dB'] == pytest.approx(-20 * math.log10(.2))
    assert rows[0]['delta_magnitude'] == pytest.approx(.04)
    assert rows[0]['k_factor'] == pytest.approx((1 - .2**2 - .3**2 + .04**2) / .2)
    for index in (1, 2):
        assert rows[index]['k_factor'] is None and rows[index]['unconditionally_stable'] is None
    assert rows[1]['input_return_loss_dB'] is None and 'S11' in rows[1]['zero_magnitude_entries']
    assert rows[2]['matched_transducer_gain_dB'] is None
    json.dumps(rows, allow_nan=False)
    for invalid in (s[:2], np.full((3, 2, 2), complex(math.nan, 0))):
        with pytest.raises(ValueError):
            study60.two_port_metrics(invalid)


def _ledger(root):
    return CampaignLedger(root, dict(
        schema='metahz.ado-campaign-allocation/1', campaign_id='test_study60',
        created_at='2026-09-24T00:00:00.000+00:00', total_seconds=900,
        per_job_seconds=180, ram_bytes=4 * 1024**3, vram_bytes=1024**3,
        bank_storage_bytes=1024**3, families={'qualification': 4},
    ))


def _direct_nodal_fixture(fixture, frequencies, active_y):
    """Independent nodal resistor-network fixture; no augmented multiport composer."""
    aliases = {'VCC': '0', 'VBIAS': '0', 'COLLECTOR_FEED': 'COLLECTOR', 'BASE_FEED': 'BASE'}
    node = lambda name: aliases.get(name, name)
    names = sorted({node(part[end]) for part in fixture['elements'] for end in ('p', 'n')} - {'0'})
    indices = {name: index for index, name in enumerate(names)}

    def basis(name):
        vector = np.zeros(len(names))
        if node(name) != '0':
            vector[indices[node(name)]] = 1
        return vector

    ports = np.stack([basis('RF_IN'), basis('RF_OUT')], axis=1)
    terminals = np.stack([basis(fixture['terminal_nodes'][name]) for name in ('c', 'b', 'e', 'bn')], axis=1)
    result = []
    for frequency, y in zip(frequencies, active_y):
        nodal = terminals @ y @ terminals.T + ports @ ports.T / 50
        for part in fixture['elements']:
            incidence = basis(part['p']) - basis(part['n'])
            admittance = {'R': lambda: 1 / part['value'],
                          'L': lambda: 1 / (2j * math.pi * frequency * part['value']),
                          'C': lambda: 2j * math.pi * frequency * part['value']}[part['kind']]()
            nodal += admittance * np.outer(incidence, incidence)
        voltage = np.linalg.solve(nodal, ports * (2 / math.sqrt(50)))
        result.append(ports.T @ voltage / math.sqrt(50) - np.eye(2))
    return np.array(result)


def _fake_native(monkeypatch, *, corrupt_direct=False, wrong_dc=False):
    """An independent passive nodal fixture feeds the real multiport composer."""
    # Pairwise resistor graph has exact charge conservation and a known native-sized basis.
    y = np.zeros((4, 4), complex)
    for a, b, conductance in ((0, 2, .002), (1, 2, .001), (0, 1, .0001), (2, 3, .0005)):
        direction = np.eye(4)[a] - np.eye(4)[b]
        y += conductance * np.outer(direction, direction)
    y = np.repeat(y[None], 3, axis=0)
    calls = []

    def characterize(dc_voltages, frequencies, directory, *, ledger):
        calls.append(('active', deepcopy(dc_voltages), tuple(frequencies), ledger))
        dc = dict(terminal_voltages_V=deepcopy(dc_voltages), VBE_V=.9, VCE_V=1.3,
                  temperature_C=42., terminal_currents_into_A={'c': .018, 'b': .0001, 'e': -.0181, 'bn': 0.},
                  violations=[])
        if wrong_dc:
            dc['terminal_voltages_V']['c'] += .001
        return dict(Y_S=y, dc=dc, frequencies_Hz=np.array(frequencies), terminal_order=['c', 'b', 'e', 'bn'],
                    convention=study60.CONVENTION, current_direction='into_block',
                    solver={'engine': 'test_fixture', 'version': 'not_native'})

    def direct(fixture, frequencies, directory, *, ledger):
        calls.append(('direct', deepcopy(fixture), tuple(frequencies), ledger))
        s = _direct_nodal_fixture(fixture, frequencies, y)
        if corrupt_direct:
            s[0, 0, 1] += .01  # A reverse entry must invalidate the full-matrix check.
        return dict(S=s, terminal_voltages_V={'c': 1.3, 'b': .9, 'e': 0., 'bn': 0.},
                    supply_powers_delivered_W={'VCC': .0234, 'VBIAS': .00011}, Pdc_total_W=.02351,
                    voltage_basis_rms_V=np.zeros((3, 2, 2), complex),
                    current_basis_into_rms_A=np.zeros((3, 2, 2), complex),
                    solver={'engine': 'test_fixture', 'version': 'not_native'})

    monkeypatch.setattr(study60, 'run_reference_fixture', direct)
    monkeypatch.setattr(study60, 'characterize_terminal_network', characterize)
    return calls


def test_study_retains_full_arrays_and_same_dc_without_resetting_ledger(monkeypatch, tmp_path):
    calls = _fake_native(monkeypatch)
    root = tmp_path / 'ledger-and-output'
    ledger = _ledger(root)
    result = study60.run_study(root, PROPOSAL, ledger)
    assert result['status'] == 'completed' and result['physical_EM_qualified'] is False
    assert [case['case_id'] for case in result['cases']] == ['baseline', 's1']
    assert [call[0] for call in calls] == ['direct', 'active', 'direct', 'active']
    assert all(call[2] == study60.FREQUENCIES_HZ and call[3] is ledger for call in calls)
    assert all(case['composition']['passed'] and case['model_limits_passed'] for case in result['cases'])
    assert result['cases'][0]['q_reference_Hz'] == 50e9
    assert result['cases'][1]['q_reference_Hz'] == 60e9
    for case in ('baseline', 's1'):
        with np.load(root / case / 'network-arrays.npz') as data:
            assert data['direct_S'].shape == (3, 2, 2)
            assert data['active_Y_S'].shape == (3, 4, 4)
            assert data['direct_S'].dtype.kind == 'c'
            # The unchanged ideal bias tee makes the independent unscaled nodal
            # fixture stiff. Apply the frozen circuit comparison tolerance.
            np.testing.assert_allclose(data['direct_S'], data['composed_S'], rtol=1e-6, atol=1e-12)
        assert (root / case / 'composition-response.yaml').is_file()
    assert ledger.snapshot()['executions'] == []  # Mocks reserve no native jobs.
    assert yaml_io.read_yaml(root / 'study-report.yaml') == result
    json.dumps(result, allow_nan=False)
    with pytest.raises(FileExistsError):
        study60.run_study(root, PROPOSAL, ledger)
    assert len(calls) == 4


def test_reverse_s_mismatch_fails_closed_and_preserves_failed_evidence(monkeypatch, tmp_path):
    calls = _fake_native(monkeypatch, corrupt_direct=True)
    ledger = _ledger(tmp_path / 'ledger')
    root = tmp_path / 'output'
    with pytest.raises(ValueError, match='full S comparison'):
        study60.run_study(root, PROPOSAL, ledger)
    assert len(calls) == 2  # Never launch the candidate after the baseline fails.
    case = yaml_io.read_yaml(root / 'baseline/case-report.yaml')
    assert case['composition']['passed'] is False
    assert (root / 'baseline/network-arrays.npz').is_file()
    assert yaml_io.read_yaml(root / 'study-report.yaml')['status'] == 'failed'


def test_dc_mismatch_rejects_before_composition_and_invalid_proposal_never_launches(monkeypatch, tmp_path):
    calls = _fake_native(monkeypatch, wrong_dc=True)
    ledger = _ledger(tmp_path / 'ledger')
    with pytest.raises(ValueError):
        study60.run_study(tmp_path / 'invalid', dict(PROPOSAL, cq_ff=1), ledger)
    assert not calls and not (tmp_path / 'invalid').exists()
    with pytest.raises(ValueError, match='different native DC'):
        study60.run_study(tmp_path / 'mismatch', PROPOSAL, ledger)
    assert (tmp_path / 'mismatch/baseline/active-response.yaml').is_file()
    assert not (tmp_path / 'mismatch/baseline/composition-response.yaml').exists()


def test_active_frequency_and_model_limits_are_not_inferred_from_successful_execution():
    point = {'c': 1.3, 'b': .9, 'e': 0., 'bn': 0.}
    active = dict(
        frequencies_Hz=list(study60.FREQUENCIES_HZ), terminal_order=['c', 'b', 'e', 'bn'],
        convention=study60.CONVENTION, current_direction='into_block', Y_S=np.zeros((3, 4, 4), complex),
        dc=dict(terminal_voltages_V=point, VBE_V=.9, VCE_V=1.3, temperature_C=40.,
                terminal_currents_into_A={'c': .018}, violations=[]),
    )
    direct = {'terminal_voltages_V': point}
    study60._check_active(active, direct)
    bad = deepcopy(active); bad['frequencies_Hz'] = [58e9, 60e9, 66e9]
    with pytest.raises(ValueError, match='frequency'):
        study60._check_active(bad, direct)
    bad = deepcopy(active); bad['dc']['terminal_currents_into_A']['c'] = .031
    with pytest.raises(ValueError, match='model limits'):
        study60._check_active(bad, direct)
    bad = deepcopy(active); bad['dc']['temperature_C'] = 126
    with pytest.raises(ValueError, match='model limits'):
        study60._check_active(bad, direct)


def test_dc_readback_preserves_actual_one_ulp_error_and_rejects_microvolt_change():
    # Exact retained S1 raw values: readback changed only the last binary64 bit.
    direct = dict(c=1.4, b=0.90461792157814058, e=0.0035362185017354321, bn=2.157198075273393e-11)
    active = dict(direct, b=0.90461792157814069)
    result = study60.dc_voltage_agreement(direct, active)
    assert result['passed'] and result['maximum_absolute_error_V'] == 1.1102230246251565e-16
    assert result['active_minus_direct_V']['b'] == active['b'] - direct['b']
    assert result['absolute_tolerance_V'] == 1e-12 and result['relative_tolerance'] == 0
    mismatch = study60.dc_voltage_agreement(direct, dict(direct, b=direct['b'] + 1e-6))
    assert mismatch['passed'] is False and mismatch['maximum_absolute_error_V'] > 1e-12
    for malformed in ({}, dict(direct, extra=0), dict(direct, bn=math.nan)):
        with pytest.raises(ValueError):
            study60.dc_voltage_agreement(direct, malformed)


def test_raw_recovery_requires_one_sample_at_the_exact_frequency(tmp_path):
    path = tmp_path / 'sample.raw'
    path.write_text('Title: retained\nFlags: complex\nNo. Variables: 2\nNo. Points: 1\nVariables:\n0 frequency frequency\n1 v(c) voltage\nValues:\n0 60000000000,0\n1,0\n')
    assert study60._single_raw(path, 60e9)['v(c)'][0] == 1
    with pytest.raises(ValueError, match='frequency'):
        study60._single_raw(path, 62e9)
    path.write_text(path.read_text().replace('1,0\n', 'nan,0\n'))
    with pytest.raises(ValueError, match='Nonfinite'):
        study60._single_raw(path, 60e9)


def test_offline_finalizer_preserves_original_reports_and_never_launches(monkeypatch, tmp_path):
    calls = _fake_native(monkeypatch)
    ledger = _ledger(tmp_path / 'ledger')
    root = tmp_path / 'study'
    study60.run_study(root, PROPOSAL, ledger)
    original = yaml_io.read_yaml(root / 'study-report.yaml')
    original.update(status='failed', error={'type': 'ValueError', 'message': 'original exact DC equality'})
    yaml_io.write_yaml(root / 'study-report.yaml', original, overwrite=True)
    protected = {path: path.read_bytes() for path in (root / 'study-report.yaml', root / 'baseline/case-report.yaml', root / 's1/case-report.yaml')}

    def retained(case_root, fixture, campaign_id):
        assert campaign_id == 'test_study60'
        # This test isolates immutable recovery orchestration. Production raw
        # reconstruction is exercised against retained native files separately.
        return tuple(study60._decode_complex(yaml_io.read_yaml(case_root / name))
                     for name in ('direct-response.yaml', 'active-response.yaml'))

    # Distinct execution receipts are required even in this non-native fixture.
    for name in ('baseline', 's1'):
        for kind in ('direct', 'active'):
            path = root / name / (kind + '-response.yaml')
            record = yaml_io.read_yaml(path)
            record['solver']['receipt_id'] = name + '_' + kind
            yaml_io.write_yaml(path, record, overwrite=True)
    monkeypatch.setattr(study60, '_reconstruct_case', retained)
    def forbidden(*args, **kwargs):
        raise AssertionError('Offline finalization cannot execute a native job')
    monkeypatch.setattr(study60, 'run_reference_fixture', forbidden)
    monkeypatch.setattr(study60, 'characterize_terminal_network', forbidden)
    result = study60.finalize_retained_study(root)
    assert result['status'] == 'completed' and result['recovery']['native_jobs_launched'] == 0
    assert result['recovery']['ledger_mutated'] is False
    assert len(calls) == 4 and ledger.snapshot()['executions'] == []
    assert all(path.read_bytes() == content for path, content in protected.items())
    assert (root / 's1/recovery/network-arrays.npz').is_file()
    assert result['cases'][1]['dc_agreement']['passed']
    with pytest.raises(FileExistsError):
        study60.finalize_retained_study(root)
