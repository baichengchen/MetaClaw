"""Independent exact network identities, not native-execution substitutes."""
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.coupling import NetworkBlock, compose_networks, measured_network
from metaclaw_solvers.rfic_amplifier.native_boundary import compile_terminal_deck


def test_ideal_through_has_singular_y_but_original_wave_equations_work():
    s = np.array([[[0, 1], [1, 0]]], dtype=complex)
    result = compose_networks([50e9], [NetworkBlock('through', [('p1', '0'), ('p2', '0')], 'S', s)], [], [('p1', '0'), ('p2', '0')])
    np.testing.assert_allclose(result['S'], s, atol=1e-14)
    assert result['normalized_residual'].max() < 1e-14


def test_series_resistor_analytic_s_and_shared_return():
    # Differential port pairs retain a nonzero shared return; equivalent
    # series impedance is 7 ohm, not 5 ohm with an accidentally grounded node.
    elements = [dict(id='R', kind='R', p='p1', n='p2', value=5),
                dict(id='RG', kind='R', p='r2', n='0', value=2)]
    result = compose_networks([50e9], [], elements, [('p1', '0'), ('p2', 'r2')])
    expected = np.array([[[7/107, 100/107], [100/107, 7/107]]])
    np.testing.assert_allclose(result['S'], expected, atol=2e-14)


def test_unequal_reference_and_nontrivial_coherent_excitation():
    y = np.array([[[.2, -.2], [-.2, .2]]])
    waves = np.array([[.2+.4j, -.1+.3j]])
    result = compose_networks([50e9], [NetworkBlock('R5', [('a', '0'), ('b', '0')], 'Y', y)], [], [('a', '0'), ('b', '0')], reference_ohm=[25, 75], incident_waves=waves)
    expected = np.array([[[55/105, 2*np.sqrt(25*75)/105], [2*np.sqrt(25*75)/105, -45/105]]])
    np.testing.assert_allclose(result['S'], expected, atol=1e-14)
    current = result['excited_interfaces']['R5']['current_into_rms_A']
    voltage = result['excited_interfaces']['R5']['voltage_rms_V']
    np.testing.assert_allclose(current, np.einsum('fij,fj->fi', y, voltage), atol=1e-14)


def test_measured_complex_power_identity_and_complete_columns():
    v = np.array([[[1+1j, 2-1j], [.2+.4j, 1-.5j]]])
    i = np.array([[[.01-.02j, .01j], [.003-.001j, .02+.03j]]])
    result = measured_network(v, i, [40, 60])
    np.testing.assert_allclose(result['S']@result['incident'], result['outgoing'], atol=1e-15)
    assert result['power_identity_absolute_error_W'] < 1e-15
    with pytest.raises(ValueError, match='Incomplete'):
        measured_network(v[:, :, :1], i[:, :, :1])


@pytest.mark.parametrize('change', [{'convention': 'peak_exp_negative_j_omega_t'}, {'current_direction': 'out_of_block'}])
def test_wrong_normalization_or_current_direction_fails(change):
    block = NetworkBlock('bad', [('a', '0')], 'Y', np.ones((1, 1, 1)), **change)
    with pytest.raises(ValueError, match='Mixed'):
        compose_networks([50e9], [block], [], [('a', '0')])


def test_floating_return_is_rejected_without_loading():
    with pytest.raises(ValueError, match='singular'):
        compose_networks([50e9], [], [dict(id='R', kind='R', p='a', n='b', value=50)], [('a', 'b')])


def test_native_deck_preserves_four_terminals_and_each_frequency():
    text = compile_terminal_deck({'c': 1.3, 'b': .89, 'e': .01, 'bn': .001}, [48e9, 50.123e9])
    assert 'XQ c b e bn npn13G2 Nx=10' in text
    assert text.count('ac lin 1 ') == 8
    assert '50123000000 50123000000' in text
    assert 'VT3 bn 0 DC ' in text
    assert 'selft=0' not in text
    with pytest.raises(ValueError, match='All four'):
        compile_terminal_deck({'c': 1.3, 'b': .89, 'e': 0}, [50e9])
