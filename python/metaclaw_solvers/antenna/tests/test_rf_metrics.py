"""Mathematical fixtures only; these tests do not create demo RF artifacts."""

from dataclasses import FrozenInstanceError
import cmath
import hashlib
import json
import math
from pathlib import Path

import pytest

from metaclaw_solvers.antenna.rf_metrics import (
    analyze_s11,
    impedance_resonances,
    reflection_bandwidths,
    validate_frequency_grid,
)


def _s11(impedances, reference=50.0):
    return [(z - reference) / (z + reference) for z in impedances]


def test_matched_short_and_open_pointwise_metrics_are_distinct():
    metrics = analyze_s11([1, 2, 3], [0j, -1 + 0j, 1 + 0j])
    assert metrics.impedance_ohm == (50 + 0j, 0j, None)
    assert metrics.accepted_power_fraction == (1.0, 0.0, 0.0)
    assert metrics.impedance_unavailable_reasons[-1] == "open_circuit_or_ill_conditioned_impedance"
    with pytest.raises(FrozenInstanceError):
        metrics.reference_impedance_ohm = 75.0


def test_complex_inverse_and_accepted_fraction_with_nondefault_real_reference():
    original = [20 - 30j, 75 + 0j, 130 + 110j]
    metrics = analyze_s11([1e9, 1.08e9, 1.7e9], _s11(original, 75), reference_impedance_ohm=75)
    assert metrics.impedance_ohm == pytest.approx(original)
    for index, z in enumerate(original):
        # Independent impedance-domain accepted-power identity.
        expected = 4 * 75 * z.real / abs(z + 75) ** 2
        assert metrics.accepted_power_fraction[index] == pytest.approx(expected)


@pytest.mark.parametrize("frequencies", [[], [1], [1, 1], [2, 1], [0, 1], [-1, 1], [1, math.nan], [1, math.inf], [True, 2], ["1", 2]])
def test_invalid_frequency_grids_fail(frequencies):
    with pytest.raises(ValueError):
        validate_frequency_grid(frequencies)


@pytest.mark.parametrize("reference", [0, -1, math.nan, math.inf, 50 + 0j, True, "50"])
def test_reference_must_be_finite_positive_real(reference):
    with pytest.raises(ValueError):
        analyze_s11([1, 2], [0, 0], reference_impedance_ohm=reference)


@pytest.mark.parametrize("tolerance", [-1e-9, math.nan, math.inf, 1, True])
def test_invalid_passivity_tolerance_fails(tolerance):
    with pytest.raises(ValueError):
        analyze_s11([1, 2], [0, 0], passivity_tolerance=tolerance)


@pytest.mark.parametrize("samples", [[0], [0, complex(math.inf, 0)], [0, complex(0, math.nan)], [0, 1.001], [0, 1e308 + 1e308j], [0, True], [0, "0"]])
def test_invalid_s11_values_and_length_fail(samples):
    with pytest.raises(ValueError):
        analyze_s11([1, 2], samples)


def test_passivity_allowance_is_explicit_and_does_not_alter_s11():
    sample = -math.sqrt(1 + 1e-10)
    metrics = analyze_s11([1, 2], [sample, 0], passivity_tolerance=1e-9)
    assert metrics.s11[0] == sample
    assert metrics.accepted_power_fraction[0] == 0.0
    assert metrics.passivity_roundoff_clamped == (True, False)
    with pytest.raises(ValueError, match="passive"):
        analyze_s11([1, 2], [sample, 0], passivity_tolerance=0)


def test_linear_crossing_q_includes_resistance_derivative():
    frequencies = [8e8, 1.3e9, 1.9e9]
    # Z = (50 + 20 t) + j 100 t, t=f/(1 GHz)-1.
    impedances = [50 + (20 + 100j) * (f / 1e9 - 1) for f in frequencies]
    result = impedance_resonances(analyze_s11(frequencies, _s11(impedances)))
    assert result.reason is None
    assert len(result.estimates) == 1
    estimate = result.estimates[0]
    assert estimate.frequency_hz == pytest.approx(1e9)
    assert estimate.resistance_ohm == pytest.approx(50)
    assert estimate.q_impedance_slope == pytest.approx(math.hypot(20, 100) / 100)
    assert estimate.bracket_indices == (0, 1)
    assert estimate.crossing_kind == "positive_reactance_crossing"


def test_exact_sample_nonuniform_derivative_is_quadratic_exact():
    frequencies = [0.8e9, 1e9, 1.5e9]
    # Quadratic impedance, with exact zero at middle sample; unequal spacings.
    impedances = [50 + 1j * (100 * (f / 1e9 - 1) + 30 * (f / 1e9 - 1) ** 2) for f in frequencies]
    estimate = impedance_resonances(analyze_s11(frequencies, _s11(impedances))).estimates[0]
    assert estimate.frequency_hz == 1e9
    assert estimate.impedance_slope_ohm_per_hz == pytest.approx(1e-7j, abs=1e-14)
    assert estimate.q_impedance_slope == pytest.approx(1)
    assert estimate.bracket_indices == (0, 2)


def test_rlc_q_converges_with_grid_refinement():
    resistance, inductance, f0 = 5.0, 10e-9, 2.45e9
    omega0 = 2 * math.pi * f0
    capacitance = 1 / (omega0 * omega0 * inductance)
    expected = omega0 * inductance / resistance
    errors = []
    for spacing in (0.08, 0.01, 0.001):
        frequencies = [f0 * (1 - spacing), f0, f0 * (1 + 1.5 * spacing)]
        z = [resistance + 1j * (2 * math.pi * f * inductance - 1 / (2 * math.pi * f * capacitance)) for f in frequencies]
        estimates = impedance_resonances(analyze_s11(frequencies, _s11(z))).estimates
        assert len(estimates) == 1
        errors.append(abs(estimates[0].q_impedance_slope - expected))
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] / expected < 0.002


def test_multiple_crossings_and_negative_slope_are_retained():
    z = [50 - 10j, 50 + 10j, 50 - 20j]
    result = impedance_resonances(analyze_s11([1, 2, 4], _s11(z)))
    assert len(result.estimates) == 2
    assert result.estimates[1].crossing_kind == "negative_reactance_crossing"


@pytest.mark.parametrize("z", [[50 + 1j, 50 + 2j, 50 + 3j], [50, 50 + 1j, 50 + 2j], [50, 50, 50], [50 + 1j, 50, 50 + 1j]])
def test_no_bracket_zero_plateau_tangency_and_endpoint_do_not_invent_resonance(z):
    result = impedance_resonances(analyze_s11([1, 2, 3], _s11(z)))
    assert result.estimates == ()
    assert result.reason == "no_bracketed_reactance_zero"


def test_open_sample_is_not_bridged_to_invent_a_crossing():
    result = impedance_resonances(analyze_s11([1, 2, 3], [_s11([50 - 10j])[0], 1, _s11([50 + 10j])[0]]))
    assert result.estimates == ()
    assert "unavailable_impedance_samples_not_bridged" in result.diagnostics


def test_near_open_and_overflowed_impedance_have_no_finite_metric():
    near_open = analyze_s11([1, 2], [1 - 1e-14, 0])
    assert near_open.impedance_ohm[0] is None
    overflow = analyze_s11([1, 2], [0.9, 0], reference_impedance_ohm=1e308)
    assert overflow.impedance_ohm[0] is None
    assert overflow.impedance_unavailable_reasons[0] == "impedance_numeric_overflow"


def test_extreme_finite_grid_does_not_return_nonfinite_derivative_or_q():
    result = impedance_resonances(analyze_s11([1e-320, 2e-320, 3e-320], _s11([50 - 10j, 50, 50 + 10j])))
    estimate = result.estimates[0]
    assert estimate.impedance_slope_ohm_per_hz is None
    assert estimate.q_impedance_slope is None
    assert estimate.reason == "impedance_derivative_numeric_overflow"
    assert estimate.crossing_kind == "positive_reactance_crossing"


def test_input_collections_are_copied_into_immutable_tuples():
    frequencies, samples = [1, 2], [0, 0]
    metrics = analyze_s11(frequencies, samples)
    frequencies[0] = 999
    samples[0] = 1
    assert metrics.frequencies_hz == (1, 2)
    assert metrics.s11 == (0j, 0j)


def test_zero_resistance_yields_no_q_with_reason():
    result = impedance_resonances(analyze_s11([1, 2, 3], _s11([-10j, 0j, 10j])))
    assert len(result.estimates) == 1
    assert result.estimates[0].frequency_hz == 2
    assert result.estimates[0].q_impedance_slope is None
    assert result.estimates[0].reason == "nonpositive_resistance_prevents_q_estimate"


def test_power_interpolated_threshold_bandwidth_nonuniform_and_zero_match():
    metrics = analyze_s11([1, 3, 8], [0.5, 0, 0.5])
    result = reflection_bandwidths(metrics, threshold_db=10 * math.log10(0.125))
    band = result.bands[0]
    assert band.lower_frequency_hz == pytest.approx(2)
    assert band.upper_frequency_hz == pytest.approx(5.5)
    assert band.bandwidth_hz == pytest.approx(3.5)
    assert result.method == "linear_reflected_power_threshold_crossings"


@pytest.mark.parametrize("s,reason", [([0, 0, 0.5], "lower_threshold_edge_unobserved"), ([0.5, 0, 0], "upper_threshold_edge_unobserved"), ([0, 0, 0], "both_threshold_edges_unobserved")])
def test_truncated_threshold_bandwidth_has_no_invented_edge(s, reason):
    band = reflection_bandwidths(analyze_s11([1, 2, 4], s)).bands[0]
    assert band.bandwidth_hz is None
    assert band.reason == reason


def test_multiple_threshold_bands_and_no_threshold_success():
    bands = reflection_bandwidths(analyze_s11([1, 2, 3, 4, 5], [0.5, 0, 0.5, 0, 0.5])).bands
    assert len(bands) == 2
    assert all(band.bandwidth_hz is not None for band in bands)
    result = reflection_bandwidths(analyze_s11([1, 2], [0.5, 0.5]))
    assert result.bands == ()
    assert result.reason == "threshold_not_reached_on_sampled_grid"


@pytest.mark.parametrize("threshold", [0, 1, math.nan, math.inf, -1e100, True])
def test_invalid_threshold_fails(threshold):
    with pytest.raises(ValueError):
        reflection_bandwidths(analyze_s11([1, 2], [0, 0]), threshold_db=threshold)


def test_retained_m0_near_short_does_not_claim_resonance_or_bandwidth():
    repo = Path(__file__).resolve().parents[4]
    retained = repo / "python/results/hfss_projects/rb24_m0_20260904"
    path = retained / "exports/study_wifi24_compact_v2_single_port_S11_0.s1p"
    result_path = retained / "evidence/compact-v2-native-result.json"
    if not path.is_file() or not result_path.is_file():
        pytest.skip("optional retained native M0 evidence is absent in a clean checkout")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == result["artifacts"]["touchstone"]["sha256"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "# GHz S DB R 50.000000" in lines
    frequencies, samples = [], []
    for line in lines:
        if not line.strip() or line.lstrip().startswith(("!", "#")):
            continue
        frequency, db, phase = map(float, line.split())
        frequencies.append(frequency * 1e9)
        samples.append(10 ** (db / 20) * cmath.exp(1j * math.radians(phase)))
    metrics = analyze_s11(frequencies, samples)
    assert len(metrics.s11) == 81
    assert metrics.impedance_ohm[40] == pytest.approx(0.02460024444535218 + 2.105697900403634j)
    assert metrics.accepted_power_fraction[40] == pytest.approx(0.0019626070048137656)
    assert impedance_resonances(metrics).estimates == ()
    assert reflection_bandwidths(metrics).bands == ()
