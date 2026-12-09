"""Conservative one-port metrics from caller-supplied complex S11 samples.

These mathematical reductions neither run a solver nor establish provenance,
mesh convergence, radiation efficiency, or scientific validity. Frequency is
in Hz and the reference impedance must be a positive real constant. Resonance
and bandwidth boundaries are estimates between observed samples, never
extrapolations. Missing brackets remain explicitly unavailable.

The impedance-slope estimate is Q_Z = omega |dZ/domega| / (2 R), evaluated
only at a bracketed reactance zero. It includes the resistance derivative and
is not radiation Q or a stored-energy measurement. See Yaghjian, Fundamentals
of Antenna Bandwidth and Quality Factor, https://arxiv.org/abs/2501.03146.
Grid refinement and an isolated resonance must be established independently
before interpreting this finite-difference estimate as a bandwidth predictor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Number, Real
from typing import Iterable


OPEN_CIRCUIT_TOLERANCE = 1.0e-12


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _complex(value: object, name: str) -> complex:
    if isinstance(value, bool) or not isinstance(value, Number):
        raise ValueError(f"{name} must be a finite complex number")
    result = complex(value)
    if not math.isfinite(result.real) or not math.isfinite(result.imag):
        raise ValueError(f"{name} must be a finite complex number")
    return result


def validate_frequency_grid(frequencies_hz: Iterable[float]) -> tuple[float, ...]:
    """Require at least two finite positive, strictly increasing samples."""
    frequencies = tuple(_real(f, "frequency_hz") for f in frequencies_hz)
    if len(frequencies) < 2:
        raise ValueError("frequency grid requires at least two samples")
    if any(f <= 0.0 for f in frequencies):
        raise ValueError("frequencies must be positive")
    if any(right <= left for left, right in zip(frequencies, frequencies[1:])):
        raise ValueError("frequency grid must be strictly increasing without duplicates")
    return frequencies


@dataclass(frozen=True)
class S11Metrics:
    """Immutable validated samples and pointwise mathematical reductions.

    ``passivity_tolerance`` is an absolute allowance on |S11| squared, in
    [0, 1). Accepted fractions within this allowance above unity reflection
    are clamped to zero and flagged. S11 itself is never changed. Open-circuit
    or numerically ill-conditioned samples (|1-S11| <= 1e-12) have no finite
    impedance; they are never bridged during resonance extraction.
    """

    frequencies_hz: tuple[float, ...]
    s11: tuple[complex, ...]
    reference_impedance_ohm: float = 50.0
    passivity_tolerance: float = 1.0e-9
    impedance_ohm: tuple[complex | None, ...] = field(init=False)
    accepted_power_fraction: tuple[float, ...] = field(init=False)
    impedance_unavailable_reasons: tuple[str | None, ...] = field(init=False)
    passivity_roundoff_clamped: tuple[bool, ...] = field(init=False)

    def __post_init__(self) -> None:
        frequencies = validate_frequency_grid(self.frequencies_hz)
        samples = tuple(_complex(s, "S11") for s in self.s11)
        if len(samples) != len(frequencies):
            raise ValueError("S11 and frequency sample counts differ")
        reference = _real(self.reference_impedance_ohm, "reference_impedance_ohm")
        if reference <= 0.0:
            raise ValueError("reference_impedance_ohm must be positive")
        tolerance = _real(self.passivity_tolerance, "passivity_tolerance")
        if not 0.0 <= tolerance < 1.0:
            raise ValueError("passivity_tolerance must lie in [0, 1)")
        impedances: list[complex | None] = []
        accepted: list[float] = []
        reasons: list[str | None] = []
        clamped: list[bool] = []
        for index, sample in enumerate(samples):
            magnitude = abs(sample)
            # Compare magnitude first to avoid overflow in the power square.
            if magnitude > math.sqrt(1.0 + tolerance):
                raise ValueError(f"S11 sample {index} violates passive one-port tolerance")
            reflected = magnitude * magnitude
            accepted.append(max(0.0, 1.0 - reflected))
            clamped.append(reflected > 1.0)
            if abs(1.0 - sample) <= OPEN_CIRCUIT_TOLERANCE:
                impedances.append(None)
                reasons.append("open_circuit_or_ill_conditioned_impedance")
                continue
            impedance = reference * ((1.0 + sample) / (1.0 - sample))
            if not math.isfinite(impedance.real) or not math.isfinite(impedance.imag):
                impedances.append(None)
                reasons.append("impedance_numeric_overflow")
            else:
                impedances.append(impedance)
                reasons.append(None)
        for name, value in (
            ("frequencies_hz", frequencies),
            ("s11", samples),
            ("reference_impedance_ohm", reference),
            ("passivity_tolerance", tolerance),
            ("impedance_ohm", tuple(impedances)),
            ("accepted_power_fraction", tuple(accepted)),
            ("impedance_unavailable_reasons", tuple(reasons)),
            ("passivity_roundoff_clamped", tuple(clamped)),
        ):
            object.__setattr__(self, name, value)


def analyze_s11(
    frequencies_hz: Iterable[float],
    s11: Iterable[complex],
    *,
    reference_impedance_ohm: float = 50.0,
    passivity_tolerance: float = 1.0e-9,
) -> S11Metrics:
    """Reduce passive one-port S11; accepted power is not radiation efficiency."""
    return S11Metrics(
        tuple(frequencies_hz), tuple(s11), reference_impedance_ohm, passivity_tolerance
    )


@dataclass(frozen=True)
class ImpedanceResonance:
    frequency_hz: float
    resistance_ohm: float
    bracket_indices: tuple[int, int]
    impedance_slope_ohm_per_hz: complex | None
    crossing_kind: str
    q_impedance_slope: float | None
    reason: str | None
    method: str


@dataclass(frozen=True)
class ResonanceAnalysis:
    estimates: tuple[ImpedanceResonance, ...]
    reason: str | None
    diagnostics: tuple[str, ...] = ()


def _resonance(
    frequency: float,
    resistance: float,
    bracket: tuple[int, int],
    slope: complex,
    method: str,
    positive_crossing: bool,
) -> ImpedanceResonance:
    reason = None
    q = None
    finite_slope = math.isfinite(slope.real) and math.isfinite(slope.imag)
    if not finite_slope:
        reason = "impedance_derivative_numeric_overflow"
    elif resistance <= 0.0:
        reason = "nonpositive_resistance_prevents_q_estimate"
    else:
        # f |dZ/df| = omega |dZ/domega|; the 2*pi factors cancel.
        q = (frequency / resistance) * (abs(slope) / 2.0)
        if not math.isfinite(q):
            q = None
            reason = "q_estimate_numeric_overflow"
    return ImpedanceResonance(
        frequency, resistance, bracket, slope if finite_slope else None,
        "positive_reactance_crossing" if positive_crossing else "negative_reactance_crossing",
        q, reason, method,
    )


def impedance_resonances(metrics: S11Metrics) -> ResonanceAnalysis:
    """Find sign-bracketed reactance zeros, including negative-slope crossings.

    Inter-sample zeros use linear impedance interpolation and a secant slope.
    An exactly sampled zero needs opposite signs at its immediate neighbors;
    its derivative uses a three-point nonuniform-grid formula. Endpoint zeros,
    zero plateaus, tangencies and intervals containing unavailable impedance
    cannot establish an isolated crossing. No search outside the grid occurs.
    """
    if not isinstance(metrics, S11Metrics):
        raise TypeError("metrics must be validated S11Metrics")
    frequencies, impedances = metrics.frequencies_hz, metrics.impedance_ohm
    estimates: list[ImpedanceResonance] = []
    diagnostics: set[str] = set()
    for index, impedance in enumerate(impedances):
        if impedance is None:
            diagnostics.add("unavailable_impedance_samples_not_bridged")
            continue
        if impedance.imag == 0.0:
            if index == 0 or index == len(impedances) - 1:
                diagnostics.add("endpoint_reactance_zero_lacks_two_sided_bracket")
                continue
            left, right = impedances[index - 1], impedances[index + 1]
            if left is None or right is None:
                continue
            if not ((left.imag < 0.0 < right.imag) or (right.imag < 0.0 < left.imag)):
                diagnostics.add("reactance_zero_is_not_an_isolated_sign_crossing")
                continue
            h_left = frequencies[index] - frequencies[index - 1]
            h_right = frequencies[index + 1] - frequencies[index]
            left_slope = (impedance - left) / h_left
            right_slope = (right - impedance) / h_right
            weight = h_right / (h_left + h_right)
            slope = weight * left_slope + (1.0 - weight) * right_slope
            estimates.append(_resonance(
                frequencies[index], impedance.real, (index - 1, index + 1), slope,
                "sampled_zero_nonuniform_three_point_derivative",
                positive_crossing=left.imag < 0.0,
            ))
        if index == len(impedances) - 1:
            continue
        right = impedances[index + 1]
        if right is None or not (
            (impedance.imag < 0.0 < right.imag) or (right.imag < 0.0 < impedance.imag)
        ):
            continue
        # Normalized magnitudes avoid overflow when opposite reactances are large.
        scale = max(abs(impedance.imag), abs(right.imag))
        a, b = abs(impedance.imag) / scale, abs(right.imag) / scale
        fraction = a / (a + b)
        delta_f = frequencies[index + 1] - frequencies[index]
        frequency = frequencies[index] + fraction * delta_f
        resistance = (1.0 - fraction) * impedance.real + fraction * right.real
        slope = (right - impedance) / delta_f
        estimates.append(_resonance(
            frequency, resistance, (index, index + 1), slope,
            "linear_impedance_crossing_and_secant_derivative",
            positive_crossing=impedance.imag < 0.0,
        ))
    return ResonanceAnalysis(
        tuple(estimates), None if estimates else "no_bracketed_reactance_zero",
        tuple(sorted(diagnostics)),
    )


@dataclass(frozen=True)
class ReflectionBandwidth:
    first_sample_index: int
    last_sample_index: int
    lower_frequency_hz: float | None
    upper_frequency_hz: float | None
    bandwidth_hz: float | None
    reason: str | None


@dataclass(frozen=True)
class BandwidthAnalysis:
    threshold_db: float
    bands: tuple[ReflectionBandwidth, ...]
    reason: str | None
    method: str = "linear_reflected_power_threshold_crossings"


def reflection_bandwidths(
    metrics: S11Metrics, *, threshold_db: float = -10.0
) -> BandwidthAnalysis:
    """Find regions meeting a fixed S11 dB threshold on the sampled grid.

    Boundary interpolation is linear in reflected power |S11| squared, so an
    exact S11 zero is well-defined. Both an outside and an inside observation
    must support each edge. A sweep-edge-truncated region is retained with
    missing boundary and bandwidth fields, never assigned the sweep endpoint.
    """
    if not isinstance(metrics, S11Metrics):
        raise TypeError("metrics must be validated S11Metrics")
    threshold = _real(threshold_db, "threshold_db")
    if threshold >= 0.0:
        raise ValueError("threshold_db must be negative")
    threshold_power = 10.0 ** (threshold / 10.0)
    if threshold_power == 0.0:
        raise ValueError("threshold_db is below representable positive power")
    frequencies = metrics.frequencies_hz
    powers = tuple(abs(sample) ** 2 for sample in metrics.s11)
    bands: list[ReflectionBandwidth] = []

    def crossing(left: int, right: int) -> float:
        fraction = (threshold_power - powers[left]) / (powers[right] - powers[left])
        return frequencies[left] + fraction * (frequencies[right] - frequencies[left])

    index = 0
    while index < len(powers):
        if powers[index] > threshold_power:
            index += 1
            continue
        start = index
        while index + 1 < len(powers) and powers[index + 1] <= threshold_power:
            index += 1
        end = index
        lower = crossing(start - 1, start) if start > 0 else None
        upper = crossing(end, end + 1) if end + 1 < len(powers) else None
        width = None
        if lower is None and upper is None:
            reason = "both_threshold_edges_unobserved"
        elif lower is None:
            reason = "lower_threshold_edge_unobserved"
        elif upper is None:
            reason = "upper_threshold_edge_unobserved"
        elif upper <= lower:
            reason = "threshold_touch_has_no_positive_bandwidth"
        else:
            width = upper - lower
            reason = None
        bands.append(ReflectionBandwidth(start, end, lower, upper, width, reason))
        index += 1
    return BandwidthAnalysis(
        threshold, tuple(bands), None if bands else "threshold_not_reached_on_sampled_grid"
    )


__all__ = [
    "BandwidthAnalysis", "ImpedanceResonance", "ReflectionBandwidth", "ResonanceAnalysis",
    "S11Metrics", "analyze_s11", "impedance_resonances", "reflection_bandwidths",
    "validate_frequency_grid",
]
