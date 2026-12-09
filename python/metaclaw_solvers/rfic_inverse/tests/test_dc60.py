"""Physical DC binding and source-model contracts; no RF qualification."""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.dc60 import (
    physical_electrodes, access_regions, tap_resistance_ohm, compile_dc_deck, validate_reduction,
)
from metaclaw_solvers.rfic_inverse.design60 import compile_candidate60


def test_dc_electrodes_keep_return_cuts_separate_and_source_contact_faces():
    scene = compile_candidate60()
    electrodes = physical_electrodes(scene)
    assert len(electrodes) == 20
    by_name = {e['id']: e for e in electrodes}
    assert set(by_name) >= {'E', 'TAP', 'CIN_T', 'CBYP_T', 'COUT_T', 'RETURN_PAD'}
    assert by_name['E']['boxes_um'] != by_name['RETURN_PAD']['boxes_um']
    assert by_name['B']['boxes_um'][0] == [138.515, 75.7, 1.04, 138.755, 94.3, 1.46]
    assert by_name['RF_OUT']['boxes_um'][0][0] == by_name['RF_OUT']['boxes_um'][0][3] == 230
    assert len(access_regions(scene, .0625)) == 4


def test_tap_uses_both_official_area_and_perimeter_conductance():
    # Published PCell formula; native ptap1 ignores w and l for its R value.
    assert tap_resistance_ohm(2e-6, 2e-6) == pytest.approx(980/12)
    assert tap_resistance_ohm(.78e-6, .78e-6) == pytest.approx(980/(.78**2+4*.78))
    assert tap_resistance_ohm(4e-6, 2e-6) == pytest.approx(49.)
    with pytest.raises(ValueError): tap_resistance_ohm(0, 2e-6)


def _reduction(scene):
    # Deck compilation fixture only; deliberately not a native or solved G.
    names = [row['id'] for row in physical_electrodes(scene)]
    t = np.zeros(len(names)); t[names.index('VCC')] = 1; t[names.index('C')] = -1
    return dict(geometry_input=dict(conductors=deepcopy(scene['numerical_geometry']['conductors']),
        electrodes=physical_electrodes(scene)), dc_branches=[dict(kind='R', p='VCC', n='C',
        value=2.5, method='qualified_static_conduction')], terminals=names, G_S=(np.outer(t,t)/2.5).tolist())


def test_native_deck_has_actual_supplies_all_terminal_sensors_and_no_rf_analysis():
    scene = compile_candidate60()
    deck = compile_dc_deck(scene, _reduction(scene))
    assert 'VS_Q1_BN BN I_Q1_BN 0' in deck
    assert 'VS_TAP_SUB BN I_TAP_SUB 0' in deck
    assert 'npn13G2 Nx=10 Ny=1 selft=1 dtemp=0' in deck
    assert 'ptap1 w=' in deck and ' R=81.666666666666' in deck
    assert 'VVCC VCC RETURN_PAD 1.2' in deck
    assert 'VVBIAS VBIAS RETURN_PAD 1.05' in deck
    assert 'RDC0 VCC C 2.5' in deck
    assert '\nac ' not in deck
    assert not any(line.startswith(('L', 'C')) for line in deck.splitlines())
    assert 'RPORT1 RF_IN RETURN_PAD 50' in deck


def test_other_candidate_conductors_or_compact_parameters_rejected():
    scene = compile_candidate60()
    reduction = _reduction(scene)
    other = compile_candidate60({'input_line_width_um':2.5}, candidate_id='other')
    with pytest.raises(ValueError, match='conductors or electrodes'):
        compile_dc_deck(other, reduction)
    scene['partition']['devices'][0]['parameters']['Nx'] = 8
    with pytest.raises(ValueError, match='device partition'):
        compile_dc_deck(scene, reduction)


@pytest.mark.parametrize('value', [0, -1, np.nan, np.inf])
def test_invalid_ohmic_branches_fail_before_native(value):
    scene = compile_candidate60(); reduction = _reduction(scene)
    reduction['dc_branches'][0]['value'] = value
    with pytest.raises(ValueError, match='DC branch'):
        compile_dc_deck(scene, reduction)


def test_stamped_resistors_cannot_diverge_from_refinement_matrix():
    scene = compile_candidate60(); reduction = _reduction(scene)
    validate_reduction(scene, reduction)
    reduction['dc_branches'][0]['value'] *= 1e6
    with pytest.raises(ValueError, match='differ from the refined'):
        compile_dc_deck(scene, reduction)


def test_duplicate_missing_or_reordered_terminal_edges_rejected():
    scene = compile_candidate60(); reduction = _reduction(scene)
    duplicate = deepcopy(reduction); duplicate['dc_branches'] *= 2
    with pytest.raises(ValueError, match='Duplicate'):
        validate_reduction(scene, duplicate)
    missing = deepcopy(reduction); missing['dc_branches'] = []
    with pytest.raises(ValueError, match='Complete'):
        validate_reduction(scene, missing)
    reduction['terminals'].reverse()
    with pytest.raises(ValueError, match='terminal basis'):
        validate_reduction(scene, reduction)
