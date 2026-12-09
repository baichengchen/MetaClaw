"""Bounded microstrip fits checked against existing H-J and real scikit-rf.

The existing static helper is a reuse/units check; MLine is the independent
implementation check. Coupled/open-end wrappers are checked for exact reuse
and dimensional invariance, not claimed as independent EM validation.
"""
from dataclasses import replace

import numpy as np
import numpy.typing  # scikit-rf 2.0.1 expects this attribute during import.
import pytest

from simulation.filterlib.designer.contracts import ContractError, Substrate
from simulation.filterlib.designer.microstrip import (
    coupled_even_odd, line_attenuation, microstrip_z0_eeff,
    open_end_extension_m, width_for_z0,
)
from simulation.filterlib.planar_coupled import coupled_line_modal, open_end_extension
from simulation.filterlib.realization import microstrip_analysis

SUB = Substrate("ro4350b", 3.66, .0037, .508e-3)


def _mline(sub, width, frequencies):
    skrf = pytest.importorskip("skrf")
    return skrf.media.MLine(
        frequency=skrf.Frequency.from_f(frequencies, unit="Hz"),
        w=width, h=sub.height_m, t=sub.copper_thickness_m,
        ep_r=sub.eps_r, tand=sub.tan_delta, rho=1 / sub.conductivity_s_per_m,
        rough=sub.roughness_rms_m, model="hammerstadjensen",
        disp="kirschningjansen", diel="frequencyinvariant",
        compatibility_mode="qucs")


@pytest.mark.parametrize("width", [.2e-3, .5e-3, 1e-3, 4e-3])
@pytest.mark.parametrize("thickness", [0., 35e-6])
def test_static_reuse_matches_realization_units(width, thickness):
    sub = replace(SUB, copper_thickness_m=thickness)
    actual = microstrip_z0_eeff(width, sub, 0.)
    expected = microstrip_analysis(width * 1e3, sub.eps_r,
                                   sub.height_m * 1e3, thickness * 1e6)
    assert actual == pytest.approx((expected["z0"], expected["eeff"]), rel=1e-12)


@pytest.mark.parametrize("eps_r", [2.2, 3.66, 9.8, 18.])
@pytest.mark.parametrize("width_h", [.3, 1., 3., 9.])
def test_dispersion_matches_independent_skrf_mline(eps_r, width_h):
    sub = replace(SUB, eps_r=eps_r)
    width = width_h * sub.height_m
    f = np.array([1e9, 2.45e9, 5.8e9, 20e9])
    z, e = microstrip_z0_eeff(width, sub, f)
    reference = _mline(sub, width, f)
    np.testing.assert_allclose(z, reference.z0.real, rtol=2e-9)
    np.testing.assert_allclose(e, reference.ep_reff_f.real, rtol=2e-9)
    assert np.all(e[1:] >= e[:-1])


def test_mline_ro4350b_numerical_reference():
    # Recorded from scikit-rf 2.0.1 MLine with physical-width Qucs convention.
    z, e = microstrip_z0_eeff(1e-3, SUB, [0., 1e9, 5.8e9, 20e9])
    np.testing.assert_allclose(z, [52.14562082, 52.14001649, 52.13641725, 53.00787473], atol=1e-8)
    np.testing.assert_allclose(e, [2.78833524, 2.79032281, 2.81327707, 2.91387238], atol=1e-8)


def test_mline_width_convention_difference_is_explicit():
    skrf = pytest.importorskip("skrf")
    f = [20e9]
    physical_z, physical_e = microstrip_z0_eeff(1e-3, SUB, f)
    expanded = skrf.media.MLine(
        frequency=skrf.Frequency.from_f(f, unit="Hz"), w=1e-3,
        h=SUB.height_m, t=SUB.copper_thickness_m, ep_r=SUB.eps_r,
        tand=0., model="hammerstadjensen", disp="kirschningjansen",
        diel="frequencyinvariant")
    # MLine's default uses thickness-expanded width in dispersion. The chosen
    # physical-width Qucs convention differs; it is not an accuracy claim.
    assert abs(physical_z[0] - expanded.z0.real[0]) > .01
    assert abs(physical_e[0] - expanded.ep_reff_f.real[0]) > .001


@pytest.mark.parametrize("target", [25., 50., 100.])
def test_brent_width_matches_independent_mline(target):
    width = width_for_z0(target, SUB, 5.8e9)
    assert .1 <= width / SUB.height_m <= 10
    assert _mline(SUB, width, [5.8e9]).z0.real[0] == pytest.approx(target, rel=3e-9)


def test_width_inverse_rejects_unreachable_targets_and_vector_frequency():
    for target in (1., 1000.):
        with pytest.raises(ContractError, match="outside admissible width bracket"):
            width_for_z0(target, SUB, 1e9)
    with pytest.raises(ContractError):
        width_for_z0(50., SUB, [1e9, 2e9])


def test_width_impedance_monotonic_over_admissible_bracket():
    widths = np.linspace(.15e-3, 5e-3, 101)
    z = [microstrip_z0_eeff(w, SUB, 5.8e9)[0] for w in widths]
    assert np.all(np.diff(z) < 0)


@pytest.mark.parametrize("thickness", [0., 35e-6])
def test_coupled_wrapper_reuses_modal_model_and_preserves_frequency_shape(thickness):
    sub = replace(SUB, copper_thickness_m=thickness)
    f = np.array([1e9, 5.8e9, 20e9])
    actual = coupled_even_odd(1e-3, 1e-3, sub, f)
    reference = coupled_line_modal(1e-3, 1e-3, f, h_m=sub.height_m,
                                   er=sub.eps_r, t_m=thickness)
    for key, refkey in (("z0e", "ze"), ("z0o", "zo"), ("eeff_e", "eps_even"), ("eeff_o", "eps_odd")):
        np.testing.assert_array_equal(actual[key], reference[refkey])
        assert actual[key].shape == f.shape
    assert np.all(actual["z0e"] > actual["z0o"])
    assert reference["thickness_correction_applied"] == (thickness > 0)
    scalar = coupled_even_odd(1e-3, 1e-3, sub, 5.8e9)
    assert isinstance(scalar["z0e"], float)


def test_coupled_narrow_gap_uses_reported_zero_thickness_fit():
    narrow = coupled_even_odd(1e-3, .2e-3, SUB, 5.8e9)
    zero_t = coupled_line_modal(1e-3, .2e-3, [5.8e9], h_m=SUB.height_m, er=SUB.eps_r, t_m=0.)
    assert narrow["thickness_correction_applied"] is False
    assert narrow["z0e"] == pytest.approx(float(zero_t["ze"][0]))
    assert narrow["z0e"] > narrow["z0o"]
    assert coupled_even_odd(1e-3, 1e-3, SUB, 5.8e9)["thickness_correction_applied"] is True


def test_coupled_frequency_bound_is_rejected():
    with pytest.raises(ContractError, match="must not exceed 20"):
        coupled_even_odd(1e-3, 1e-3, SUB, 45e9)


def test_open_end_reuse_and_geometric_scale():
    extension = open_end_extension_m(1e-3, SUB)
    assert extension == pytest.approx(open_end_extension(1e-3, SUB.height_m, SUB.eps_r))
    assert 0 < extension < SUB.height_m
    scaled = replace(SUB, height_m=2 * SUB.height_m,
                     copper_thickness_m=2 * SUB.copper_thickness_m)
    assert open_end_extension_m(2e-3, scaled) == pytest.approx(2 * extension)


def test_attenuation_matches_independent_mline_and_roughness_bounds():
    f = np.array([1e9, 2.45e9, 5.8e9, 20e9])
    rough = replace(SUB, roughness_rms_m=2e-6)
    actual = line_attenuation(1e-3, rough, f)
    reference = _mline(rough, 1e-3, f)
    np.testing.assert_allclose(actual["alpha_c"], reference.alpha_conductor, rtol=3e-9)
    np.testing.assert_allclose(actual["alpha_d"], reference.alpha_dielectric, rtol=2e-9)
    smooth = line_attenuation(1e-3, SUB, f)
    ratio = actual["alpha_c"] / smooth["alpha_c"]
    assert np.all((1 <= ratio) & (ratio <= 2))
    # Skin approximation gives sqrt(f); dielectric filling gives f.
    np.testing.assert_allclose(smooth["alpha_c"] / np.sqrt(f), np.full(f.shape, smooth["alpha_c"][0] / np.sqrt(f[0])), rtol=1e-13)
    np.testing.assert_allclose(smooth["alpha_d"] / f, np.full(f.shape, smooth["alpha_d"][0] / f[0]), rtol=1e-13)


@pytest.mark.parametrize("sub,frequency,message", [
    (SUB, 1., "three skin depths"),
    (replace(SUB, copper_thickness_m=0.), 5.8e9, "three skin depths"),
    (replace(SUB, tan_delta=.2), 5.8e9, "tan_delta"),
    (replace(SUB, roughness_rms_m=40e-6), 5.8e9, "roughness"),
])
def test_loss_model_rejects_outside_applicability(sub, frequency, message):
    with pytest.raises(ContractError, match=message):
        line_attenuation(1e-3, sub, frequency)


def test_lossless_dielectric_and_air_model():
    lowloss = replace(SUB, tan_delta=0.)
    assert line_attenuation(1e-3, lowloss, 5.8e9)["alpha_d"] == 0
    air = replace(lowloss, eps_r=1.)
    z, e = microstrip_z0_eeff(1e-3, air, [0., 5.8e9])
    assert np.all(np.isfinite(z))
    np.testing.assert_array_equal(e, [1., 1.])
    assert line_attenuation(1e-3, air, 5.8e9)["alpha_d"] == 0


@pytest.mark.parametrize("width,sub,frequency", [
    (0., SUB, 1e9),
    (True, SUB, 1e9),
    (1e-3, SUB, [1e9, float("nan")]),
    (1e-3, SUB, []),
    (1e-3, SUB, -1.),
    (1e-3, SUB, 1j),
    (1e-3, SUB, [[1e9]]),
    (1e-3, SUB, True),
    (.02e-3, SUB, 1e9),
    (6e-3, SUB, 1e9),
    (1e-3, replace(SUB, eps_r=19.), 1e9),
    (1e-3, replace(SUB, copper_thickness_m=.1e-3), 1e9),
    (1e-3, SUB, 100e9),
])
def test_invalid_geometry_and_frequency_reject(width, sub, frequency):
    with pytest.raises(ContractError):
        microstrip_z0_eeff(width, sub, frequency)
