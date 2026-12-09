"""Independent local differential coordinate and physical-return regressions."""
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.coupling import (
    NetworkBlock, compose_local_networks, local_terminal_block,
)


def test_disconnected_local_reference_coordinates_preserve_full_em_scattering():
    # Four actual terminal locations. The multiport already contains the
    # electromagnetic coupling and return response between its two cuts.
    s = np.array([[[.1+.02j, .17-.06j], [.6+.12j, -.12+.01j]]])
    pairs = [('IN', 'LOCAL_RETURN_1'), ('OUT', 'LOCAL_RETURN_2')]
    wave = np.array([[.004+.002j, -.001j]])
    result = compose_local_networks([60e9], [NetworkBlock('em', pairs, 'S', s)], [], pairs,
                                    incident_waves=wave)
    np.testing.assert_allclose(result['S'], s, atol=3e-16)
    assert len(result['local_voltage_gauges']) == 2
    assert 'LOCAL_RETURN_1' in result['node_order'] and 'LOCAL_RETURN_2' in result['node_order']
    p = result['excited_interfaces']['em']
    np.testing.assert_allclose(p['outgoing_sqrt_W'], np.einsum('fij,fj->fi', s, wave), atol=1e-17)


def test_finite_shared_return_branch_survives_coordinate_gauge_choice():
    parts = [dict(id='signal', kind='R', p='IN', n='OUT', value=5.),
             dict(id='return', kind='R', p='RET1', n='RET2', value=2.)]
    result = compose_local_networks([60e9], [], parts, [('IN', 'RET1'), ('OUT', 'RET2')])
    # Signal and return resistance both enter the independent exact answer.
    np.testing.assert_allclose(result['S'], [[[7/107, 100/107], [100/107, 7/107]]], atol=2e-14)
    assert len(result['local_voltage_gauges']) == 1
    v = result['node_voltage_basis_rms_V'][0]
    nodes = result['node_order']
    assert np.max(abs(v[nodes.index('RET1')]-v[nodes.index('RET2')])) > .1


def _native_y():
    y = np.zeros((1, 4, 4), complex)
    for a, b, value in ((0, 2, .002+.001j), (1, 2, .006j), (3, 2, .0005+.0001j)):
        t = np.zeros(4); t[a] = 1; t[b] = -1
        y += value*np.outer(t, t)
    # Native-like unilateral transconductance, including emitter return.
    y[:, 0, 1] += .12-.03j; y[:, 0, 2] -= .12-.03j
    y[:, 2, 1] -= .12-.03j; y[:, 2, 2] += .12-.03j
    return y


@pytest.mark.parametrize('reference', ['C', 'B', 'E', 'BN'])
def test_local_native_basis_recovers_every_original_terminal_current_and_power(reference):
    names = ('C', 'B', 'E', 'BN'); y = _native_y()
    b = local_terminal_block('native', names, y, reference_terminal=reference)
    voltage = np.array([.3+.1j, .002-.004j, -.01+.006j, .006+.0001j])
    expected = y[0] @ voltage
    keep = [k for k, name in enumerate(names) if name != reference]
    v_local = voltage[keep]-voltage[names.index(reference)]
    currents = b.data[0]@v_local
    recovered = np.empty(4, complex); recovered[keep] = currents
    recovered[names.index(reference)] = -sum(currents)
    np.testing.assert_allclose(recovered, expected, atol=1e-17)
    assert np.real(np.vdot(currents, v_local)) == pytest.approx(np.real(np.vdot(expected, voltage)), abs=1e-17)


def test_local_basis_cannot_hide_missing_bulk_current_or_grounded_terminal():
    y = _native_y(); y[:, 3, 3] += .01
    with pytest.raises(ValueError, match='KCL and gauge'):
        local_terminal_block('native', ['C', 'B', 'E', 'BN'], y, reference_terminal='E')
