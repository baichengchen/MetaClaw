"""Finite-cap point -> unchanged compact clamp deck, without native execution."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_inverse import conditional_native_bias60 as point_reader
from metaclaw_solvers.rfic_inverse import native60
from metaclaw_solvers.rfic_inverse.tests.test_conditional_native_bias60 import control,case


def test_new_finite_cap_point_retains_all_models_and_measured_terminal_clamps(tmp_path,control):
    scene,reduction=case(tmp_path,control)
    point=point_reader.readback_native_point(scene,reduction,tmp_path)
    original=point_reader.compile_dc_deck(scene,reduction)
    deck,regular=native60.compile_deck(scene,reduction,point,[58e9,59e9,60e9,61e9,62e9])
    statements=lambda text:[line for line in text.splitlines() if line.startswith(('.lib ','.temp ','.options ','X'))]
    assert statements(deck)==statements(original)
    assert regular and deck.count('\nac lin 5 ')==18
    assert 'GDC_' not in deck and 'RETURN_PAD' not in deck
    for device in scene['partition']['devices']:
        for terminal,value in point['devices'][device['id']]['terminal_voltages_V'].items():
            assert f'VC_{device["id"]}_{terminal} I_{device["id"]}_{terminal} 0 DC {value:.17g} AC 0' in deck
    assert point['native_evidence_verified'] is False and point['physical_eligibility'] is False


def test_new_binding_reopens_actual_raw_before_admitting_characterization(tmp_path,control):
    scene,reduction=case(tmp_path,control)
    point=point_reader.readback_native_point(scene,reduction,tmp_path)
    (tmp_path/'op.raw').write_text((tmp_path/'op.raw').read_text().replace('No. Points: 1','No. Points: 2'))
    with pytest.raises(ValueError,match='one real'):
        native60.compile_deck(scene,reduction,point,[60e9])


def test_summary_changes_cannot_substitute_a_different_return(tmp_path,control):
    scene,reduction=case(tmp_path,control)
    point=deepcopy(point_reader.readback_native_point(scene,reduction,tmp_path))
    point['node_voltages_V']['LOCAL_RETURN_VBIAS']=0.
    with pytest.raises(ValueError,match='differs from original'):
        native60.compile_deck(scene,reduction,point,[60e9])
