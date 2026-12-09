"""Packaged T1 retained-S1 reference: an exact projection of the historical native report.

The asset lets an installed runtime's smoke reproduce the retained S1 point
without the repository ``docs`` tree. It is native circuit consistency
evidence for the unchanged fixture, never physical RF accuracy.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core import rfic_circuit_t1_contract as contract
from metaclaw_solvers.rfic_amplifier import study60

PACKAGE = Path(__file__).resolve().parents[1]
ASSET = PACKAGE / 'assets' / 'circuit-t1-retained-s1.yaml'
REPOSITORY = PACKAGE.parents[2]
SOURCE_PATH = 'docs/roadmap/evidence/2026-09-24/rfic60/native/recovery-report.yaml'


def load_asset():
    return yaml_io.read_yaml(ASSET, max_bytes=64 * 1024)


def source_s1():
    report = yaml_io.read_yaml(REPOSITORY / SOURCE_PATH)
    return report, next(case for case in report['cases'] if case['case_id'] == 's1')


def test_asset_is_an_exact_projection_of_the_historical_s1_case():
    asset, (report, s1) = load_asset(), source_s1()
    assert asset['provenance']['source_path'] == SOURCE_PATH
    assert asset['provenance']['source_schema'] == report['schema']
    assert asset['provenance']['source_status'] == report['status'] == 'completed'
    assert asset['provenance']['source_created_at'] == report['created_at']
    assert asset['provenance']['source_recovered_at'] == report['recovery']['recovered_at']
    for key in ('campaign_id', 'proposal', 'frequencies_Hz', 'phase_convention', 'reference_impedances_ohm',
                'active_model'):
        assert asset[key] == report[key], key
    [case] = asset['cases']
    assert set(case) == {'case_id', 'q_reference_Hz', 'q_assumption', 'fixture', 'frequencies_Hz', 's_matrix',
                         'dc_agreement', 'Pdc_total_W', 'native_receipt_ids'}
    for key in ('case_id', 'q_reference_Hz', 'q_assumption', 'fixture', 'frequencies_Hz', 's_matrix', 'Pdc_total_W'):
        assert case[key] == s1[key], key
        assert type(case[key]) is type(s1[key]), key
    assert case['dc_agreement'] == {'direct_terminal_voltages_V': s1['dc_agreement']['direct_terminal_voltages_V']}
    assert case['native_receipt_ids'] == {name: s1['native_solvers'][name]['receipt_id'] for name in ('direct', 'active')}


def test_asset_holds_only_the_s1_reference_without_host_paths_or_baseline():
    asset = load_asset()
    text = ASSET.read_text(encoding='utf-8')
    assert [case['case_id'] for case in asset['cases']] == ['s1']
    assert 'baseline' not in {case['case_id'] for case in asset['cases']}
    assert not any(marker in text for marker in (':\\', ':/', 'artifacts', 'recovery_artifact_directory', '../'))
    assert asset['metadata']['physical_EM_qualified'] is False
    assert asset['metadata']['evidence_kind'] == 'retained_native_circuit_consistency_reference'


def test_retained_s_matrix_is_finite_complete_and_on_the_t1_band():
    asset = load_asset()
    [case] = asset['cases']
    assert asset['frequencies_Hz'] == case['frequencies_Hz'] == [58e9, 60e9, 62e9]
    assert all(int(f) in contract.FREQUENCIES_HZ and int(f) in contract.BAND_HZ for f in asset['frequencies_Hz'])
    matrix = case['s_matrix']
    assert len(matrix) == 3 and all(len(row) == 2 and all(len(pair) == 2 for pair in row) for row in matrix)
    for entry in (z for row in matrix for pair in row for z in pair):
        assert set(entry) == {'re', 'im'}
        assert all(type(entry[k]) is float and math.isfinite(entry[k]) for k in ('re', 'im'))
    s = np.array([[[complex(z['re'], z['im']) for z in pair] for pair in row] for row in matrix])
    assert s.shape == (3, 2, 2) and np.isfinite(s).all() and np.all(np.abs(s) > 0)
    voltages = case['dc_agreement']['direct_terminal_voltages_V']
    assert set(voltages) == {'c', 'b', 'e', 'bn'} and all(math.isfinite(v) for v in voltages.values())
    assert math.isfinite(case['Pdc_total_W']) and case['Pdc_total_W'] > 0


def test_reference_is_the_t1_retained_s1_point_and_its_fixture():
    asset = load_asset()
    assert asset['proposal'] == {'cq_ff': 40.0, 'lq_ph': 100.0, 'vcc_v': 1.4, 'vbias_v': 1.1}
    assert asset['proposal'] == contract.point_from_indices(contract.RETAINED_S1_INDICES)
    # The smoke compares this transported fixture with the one it compiles for the same point.
    assert asset['cases'][0]['fixture'] == study60._transport(study60.proposal_fixture(asset['proposal']))
    assert asset['active_model']['revision'] == contract.MODEL_REVISION
