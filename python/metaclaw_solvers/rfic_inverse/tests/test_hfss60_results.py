import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.hfss60_results import (
    power_wave_port_state, rms_vectors_from_hfss_peak, scattering_diagnostics,
)


def test_matched_attenuator_retains_phase_terminal_sign_and_known_power():
    # A matched reciprocal -6.02 dB attenuator with a 90 degree delay.
    network = np.array([[[0, -.5j], [-.5j, 0]]])
    result = power_wave_port_state(network, np.eye(2)[None], [50, 50])
    assert result["v_rms"][0, 0, 0] == pytest.approx(np.sqrt(50))
    assert result["i_rms_into_passive"][0, 0, 0] == pytest.approx(1/np.sqrt(50))
    assert result["v_rms"][0, 1, 0] == pytest.approx(-.5j*np.sqrt(50))
    assert result["i_rms_into_passive"][0, 1, 0] == pytest.approx(.5j/np.sqrt(50))
    np.testing.assert_allclose(result["incident_power_w"], [[1, 1]])
    np.testing.assert_allclose(result["network_accepted_power_w"], [[.75, .75]])
    assert np.max(abs(result["algebraic_power_identity_error_w"])) < 1e-15
    assert result["field_integral_voltage_current_verified"] is False


def test_coherent_reflecting_excitation_can_have_zero_accepted_power():
    network = np.array([[[0, 1], [1, 0]]], dtype=complex)
    incident = np.array([[[1+2j], [1+2j]]])
    result = power_wave_port_state(network, incident, [25, 100])
    np.testing.assert_allclose(result["i_rms_into_passive"], 0)
    np.testing.assert_allclose(result["network_accepted_power_w"], 0)
    np.testing.assert_allclose(result["incident_power_w"], [[10]])


def test_peak_to_rms_preserves_phase_and_time_average_poynting_vector():
    phase = np.exp(.6j)
    e = np.array([[2*phase, 0, 0]])
    h = np.array([[0, 3*phase, 0]])
    original_e = e.copy()
    result = rms_vectors_from_hfss_peak(e, h)
    np.testing.assert_array_equal(e, original_e)
    np.testing.assert_allclose(np.cross(result["e_rms"], result["h_rms"].conj()).real, [[0, 0, 3]])
    np.testing.assert_allclose(result["e_rms"]*np.sqrt(2), e)
    assert result["independent_normalization_calibration_verified"] is False


def test_full_matrix_diagnostics_detect_gain_and_nonreciprocity():
    result = scattering_diagnostics([[[0, .1], [2, 0]]])
    np.testing.assert_allclose(result["maximum_singular_value_per_frequency"], [2])
    np.testing.assert_allclose(result["maximum_reciprocity_error_per_frequency"], [1.9])
    assert result["scientific_validation_verified"] is False


@pytest.mark.parametrize("s,a,z", [
    ([], [], []), ([[[np.nan]]], [[[1]]], [50]),
    ([[[1]]], [[[1]]], [-50]), ([[[1]]], [[[1]]], [np.inf]),
    ([[[1]]], [[[1]]], np.array([50+1j])),
    ([[[1, 0]]], [[[1]]], [50]), ([[[1]]], [[1]], [50]),
])
def test_port_conversion_refuses_incomplete_nonfinite_or_nonpositive_data(s,a,z):
    with pytest.raises(ValueError):
        power_wave_port_state(s,a,z)


@pytest.mark.parametrize("e,h", [([], []), ([[np.nan,0,0]], [[0,1,0]]),
                                     ([[1,0]], [[0,1]]), ([[1,0,0]], [[[0,1,0]]])])
def test_field_conversion_refuses_invalid_vectors(e,h):
    with pytest.raises(ValueError):
        rms_vectors_from_hfss_peak(e,h)


def test_geometry_derived_terminal_mapping_transforms_vi_and_both_wave_coordinates():
    from metaclaw_solvers.rfic_inverse.hfss60_results import canonical_terminal_state
    lines=np.array([[[0,-5,.5],[0,5,.5]],[[40,-5,.5],[40,5,.5]]])
    modal=lines.copy();modal[1]=modal[1,::-1]
    s=np.array([[[.1,.8j],[.8j,.2]]]);a=np.array([[[1,.3j],[.2,1j]]])
    original=power_wave_port_state(s,a,[50,50])
    actual=canonical_terminal_state(s,a,[50,50],canonical_lines=lines,native_lines=modal)
    np.testing.assert_array_equal(actual['native_modal_to_canonical_sign'],[-1,1])
    for key in ('a','b','v_rms','i_rms_into_passive'):
        np.testing.assert_array_equal(actual[key],original[key]*np.array([-1,1])[None,:,None])
    np.testing.assert_allclose(np.einsum('fij,fjk->fik',actual['canonical_s'],actual['a']),actual['b'])
    np.testing.assert_allclose(actual['network_accepted_power_w'],original['network_accepted_power_w'])
    assert actual['raw_native_field_basis_unchanged']


@pytest.mark.parametrize('defect',['reordered','duplicate','degenerate','nan','shape'])
def test_terminal_mapping_rejects_nonbijective_or_unbound_geometry(defect):
    from metaclaw_solvers.rfic_inverse.hfss60_results import canonical_terminal_state
    lines=np.array([[[0.,-5,.5],[0,5,.5]],[[40,-5,.5],[40,5,.5]]]);modal=lines.copy()
    if defect=='reordered':modal=modal[::-1]
    elif defect=='duplicate':lines[1]=lines[0];modal=lines.copy()
    elif defect=='degenerate':lines[0,1]=lines[0,0];modal=lines.copy()
    elif defect=='nan':modal[0,0,0]=np.nan
    else:modal=modal[:1]
    with pytest.raises(ValueError):canonical_terminal_state(np.zeros((1,2,2)),np.eye(2)[None],[50,50],
        canonical_lines=lines,native_lines=modal)
