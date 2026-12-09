from pathlib import Path

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine.r6_port_spectra import extract, observe, pulse_end_seconds
from metaclaw_solvers.circuit_engine.rfic_onchip_antenna import _observe_column


def test_rust_norton_observes_each_source_column_and_returns_waves():
    repo = Path(__file__).resolve().parents[4]
    resistance = np.array([35., 75.])
    incident = np.array([[.2+.4j, .7-.2j], [.9-.4j, -.3+.7j]])
    scattering = np.array([[.1+.03j, .08-.02j], [.5+.02j, -.11j]])
    reflected = scattering @ incident
    scale = np.sqrt(resistance)[:, None]
    voltage = scale * (incident + reflected)
    source_current = 2 * incident / scale
    result = extract(repo, voltage[None], source_current[None], resistance)
    np.testing.assert_allclose(result['S'][0], scattering, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result['incident'][0], incident, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result['reflected'][0], reflected, atol=1e-13, rtol=0)
    column = np.repeat(voltage[:, :1], 2, axis=1)
    identical_sources = np.repeat(source_current[:, :1], 2, axis=1)
    with pytest.raises(ValueError, match='Incident basis ill-conditioned or rank deficient'):
        extract(repo, column[None], identical_sources[None], resistance)


def test_observed_aperture_keeps_midpoint_clock_prefix_port_order_and_retained_guard():
    dt = 0.125
    frequencies = np.array([2., 1.])
    history = np.zeros((4, 2, 3))
    history[0, :, 0] = [1., 2.]
    history[3, :, 0] = [-.2, .5]
    history[1, 1, 2] = 3.
    history[1, 0, 2] = 999.  # Only the driven aperture contributes to the source spectrum.
    first = dt * np.exp(-2j * np.pi * frequencies * .5 * dt)
    last = dt * np.exp(-2j * np.pi * frequencies * 3.5 * dt)
    drive = 3. / 50. * dt * np.exp(-2j * np.pi * frequencies * 1.5 * dt)
    saved = {
        'voltage': first[:, None] * history[0, :, 0] + last[:, None] * history[3, :, 0],
        'source_current': np.column_stack((np.zeros(2), drive)),
    }
    result = _observe_column(history, 1, frequencies, dt, retained=saved)
    np.testing.assert_allclose(result['prefix_voltage'], first[:, None] * history[0, :, 0],
                               rtol=1e-14, atol=0.)
    np.testing.assert_allclose(result['prefix_source_current'], drive, rtol=1e-14, atol=0.)
    assert result['prefix_samples'] == 3
    assert result['source_scale'] == .0075
    assert result['source_valid'].all()
    assert result['last_tenth_voltage_over_peak'] == .25
    saved['voltage'][0, 0] *= 1.001
    with pytest.raises(ValueError, match='Fourier outputs disagree'):
        _observe_column(history, 1, frequencies, dt, retained=saved)


def test_observed_aperture_zero_peak_and_incomplete_history():
    repo = Path(__file__).resolve().parents[4]
    history = np.zeros((1, 1, 3))
    result = observe(repo, history, 0, [2e9], 1e-12, 50.)
    assert result['last_tenth_voltage_over_peak'] is None
    assert result['source_scale'] == 0.
    assert not result['source_valid'].any()
    assert result['prefix_samples'] == 1
    history[0, 0, 1] = np.inf
    with pytest.raises(ValueError, match='Finite measured terminal history'):
        observe(repo, history, 0, [2e9], 1e-12, 50.)
    with pytest.raises(ValueError, match='aligned FP64 history'):
        observe(repo, history[:, :, 1:], 0, [2e9], 1e-12, 50.)


def test_observed_aperture_source_floor_is_strict():
    repo = Path(__file__).resolve().parents[4]
    history = np.zeros((2, 1, 3))
    # A near-zero positive frequency isolates the exact real cancellation.
    history[:, 0, 2] = [1000001., -999999.]
    result = observe(repo, history, 0, [1e-310], 1., 1.)
    assert abs(result['source_current'][0]) == 1e-6 * result['source_scale'] == 2.
    assert not result['source_valid'][0]
    history[0, 0, 2] += 1.
    result = observe(repo, history, 0, [1e-310], 1., 1.)
    assert result['source_valid'][0]


def test_pulse_end_preserves_source_width_cutoff():
    repo = Path(__file__).resolve().parents[4]
    assert pulse_end_seconds(repo, 3e9) == 12 / (2 * np.pi * 3e9)


@pytest.mark.parametrize("width", [0., -1., np.inf, np.nan])
def test_pulse_end_refuses_invalid_source_width(width):
    repo = Path(__file__).resolve().parents[4]
    with pytest.raises(ValueError, match='Positive finite source width'):
        pulse_end_seconds(repo, width)


def test_pulse_end_retains_the_binary64_cutoff_for_extreme_finite_widths():
    repo = Path(__file__).resolve().parents[4]
    assert pulse_end_seconds(repo, 1e-320) == np.inf
    assert pulse_end_seconds(repo, 1e308) == 0.
