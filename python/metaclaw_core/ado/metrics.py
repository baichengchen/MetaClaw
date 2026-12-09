"""Physical normalization and density-independent ADO comparison.

These formulas do not qualify a backend's observations. The production adapter
must separately prove its source, power and far-field normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .contracts import ContractError, EvaluationResult, EvaluationStatus, ProblemSpec, SamplingProtocol, finite
from .defaults import DEFAULTS


class NumericalMetricError(ContractError):
    """Malformed or nonphysical numerical evidence; never ordinary poor fitness."""


@dataclass(frozen=True)
class NormalizedPowers:
    s11_magnitude: float
    accepted_power_w: float
    radiation_efficiency: float | None
    total_efficiency: float
    realized_gain_linear: tuple[float, ...]
    s11_db: float | None
    realized_gain_dbi: tuple[float | None, ...]
    zero_reflection: bool
    zero_gain_directions: tuple[int, ...]
    status: EvaluationStatus
    reason: str


def normalize_powers(*, incident_power_w: float, reflected_power_w: float,
                     radiated_power_w: float, radiation_intensity_w_per_sr: Sequence[float],
                     s11_magnitude: float,
                     passivity_tolerance: float = DEFAULTS.passivity_tolerance,
                     accepted_power_relative_floor: float = DEFAULTS.accepted_power_relative_floor) -> NormalizedPowers:
    """Normalize already-qualified total-polarization power observations.

Radiated power is an independent full-domain quantity, never an integral of the
supplied horizontal pattern. Zero logarithms are represented by flags/nulls.
"""
    p_inc = finite(incident_power_w, "incident_power_w", minimum=0)
    p_ref = finite(reflected_power_w, "reflected_power_w", minimum=0)
    p_rad = finite(radiated_power_w, "radiated_power_w", minimum=0)
    s11 = finite(s11_magnitude, "s11_magnitude", minimum=0)
    tolerance = finite(passivity_tolerance, "passivity_tolerance", minimum=0)
    floor = finite(accepted_power_relative_floor, "accepted_power_relative_floor", minimum=0)
    if p_inc <= 0:
        raise NumericalMetricError("incident power must be positive for a normalized solve")
    if p_ref > p_inc * (1 + tolerance) or s11 > 1 + tolerance:
        raise NumericalMetricError("materially nonpassive reflected power")
    if abs(p_ref / p_inc - s11 * s11) > tolerance:
        raise NumericalMetricError("S11 and reflected power use inconsistent wave normalization")
    accepted = p_inc - p_ref
    if p_rad > accepted + p_inc * tolerance:
        raise NumericalMetricError("radiated power exceeds accepted power")
    intensities = tuple(finite(value, "radiation_intensity_w_per_sr", minimum=0) for value in radiation_intensity_w_per_sr)
    if not intensities:
        raise NumericalMetricError("radiation intensity observations are missing")
    gains = tuple(4 * math.pi * value / p_inc for value in intensities)
    for value in gains:
        finite(value, "normalized realized gain", minimum=0)
    degenerate = accepted <= p_inc * floor
    eta = None if degenerate else p_rad / accepted
    return NormalizedPowers(s11, accepted, eta, p_rad / p_inc, gains,
                            None if s11 == 0 else 20 * math.log10(s11),
                            tuple(None if gain == 0 else 10 * math.log10(gain) for gain in gains),
                            s11 == 0, tuple(i for i, gain in enumerate(gains) if gain == 0),
                            EvaluationStatus.CANDIDATE_DEGENERATE if degenerate else EvaluationStatus.OK,
                            "negligible accepted power; radiation efficiency is undefined" if degenerate else "")


@dataclass(frozen=True)
class Violation:
    band_id: str
    metric_id: str
    normalized: float | None
    passed: bool
    worst_frequency_hz: int
    worst_azimuth_deg: int | None
    observed: float | None
    unit: str
    zero_power: bool = False


@dataclass(frozen=True)
class RankScore:
    candidate_id: str
    protocol_id: str
    feasible: bool
    worst_violation: float | None
    summed_violation: float | None
    violations: tuple[Violation, ...]

    @property
    def key(self) -> tuple[int, float, float, str]:
        # Internal comparison only: JSON encodes an unbounded zero-gain
        # violation as null plus the explicit zero_power flag, never Infinity.
        return (0 if self.feasible else 1,
                math.inf if self.worst_violation is None else self.worst_violation,
                math.inf if self.summed_violation is None else self.summed_violation,
                self.candidate_id)


def validate_evaluation(result: EvaluationResult, protocol: SamplingProtocol, *, residual_limit: float = DEFAULTS.fresh_relative_residual_limit) -> None:
    if result.status != EvaluationStatus.OK:
        raise NumericalMetricError(f"unrankable {result.status.value}: {result.failure_reason}")
    if result.protocol_id != protocol.protocol_id or result.frequencies_hz != protocol.frequencies_hz or result.azimuths_deg != protocol.azimuths_deg:
        raise NumericalMetricError("result does not exactly match the frozen protocol samples")
    count, angles = len(protocol.frequencies_hz), len(protocol.azimuths_deg)
    if len(result.s11_magnitude) != count or len(result.radiation_efficiency) != count or len(result.realized_gain_linear) != count or any(len(row) != angles for row in result.realized_gain_linear):
        raise NumericalMetricError("missing or mismatched required metric samples")
    if any(value > 1 + DEFAULTS.passivity_tolerance for value in result.s11_magnitude):
        raise NumericalMetricError("materially nonpassive S11")
    if any(value > 1 + DEFAULTS.passivity_tolerance for value in result.radiation_efficiency):
        raise NumericalMetricError("materially nonpassive radiation efficiency; values are not clipped")
    if (result.fresh and result.residual is None) or (result.residual is not None and result.residual > residual_limit):
        raise NumericalMetricError("solve lacks an acceptable reported relative residual")


def rank_evaluation(result: EvaluationResult, problem: ProblemSpec, protocol: SamplingProtocol) -> RankScore:
    validate_evaluation(result, protocol)
    req, scales = problem.requirements, problem.normalization
    index = {frequency: i for i, frequency in enumerate(protocol.frequencies_hz)}
    violations: list[Violation] = []
    for band in problem.bands:
        frequencies = tuple(f for f in protocol.frequencies_hz if band.lower_hz <= f <= band.upper_hz)
        match_f = max(frequencies, key=lambda f: (result.s11_magnitude[index[f]], -f))
        magnitude = result.s11_magnitude[index[match_f]]
        db = None if magnitude == 0 else 20 * math.log10(magnitude)
        match_pass = magnitude <= 10 ** (req.max_s11_db / 20)
        violations.append(Violation(band.band_id, "matching", 0.0 if db is None else max(0.0, db - req.max_s11_db) / scales.matching_db,
                                    match_pass, match_f, None, db, "dB", magnitude == 0))
        eff_f = min(frequencies, key=lambda f: (result.radiation_efficiency[index[f]], f))
        eta = result.radiation_efficiency[index[eff_f]]
        violations.append(Violation(band.band_id, "radiation_efficiency", max(0.0, req.min_radiation_efficiency - eta) / scales.radiation_efficiency_absolute,
                                    eta >= req.min_radiation_efficiency, eff_f, None, eta, "ratio"))
        gain_f, gain_i = min(((f, a) for f in frequencies for a in range(len(protocol.azimuths_deg))),
                             key=lambda fa: (result.realized_gain_linear[index[fa[0]]][fa[1]], fa))
        gain = result.realized_gain_linear[index[gain_f]][gain_i]
        gain_db = None if gain == 0 else 10 * math.log10(gain)
        violations.append(Violation(band.band_id, "realized_gain", None if gain_db is None else max(0.0, req.min_total_realized_gain_dbi - gain_db) / scales.realized_gain_db,
                                    gain >= 10 ** (req.min_total_realized_gain_dbi / 10), gain_f, protocol.azimuths_deg[gain_i], gain_db, "dBi", gain == 0))
        ripples: list[tuple[float | None, int]] = []
        for frequency in frequencies:
            row = result.realized_gain_linear[index[frequency]]
            low, high = min(row), max(row)
            # No arbitrary plotting floor is admitted into ripple acceptance.
            ripples.append((None if low == 0 else 10 * (math.log10(high) - math.log10(low)), frequency))
        ripple, ripple_f = max(ripples, key=lambda pair: (math.inf if pair[0] is None else pair[0], -pair[1]))
        violations.append(Violation(band.band_id, "azimuthal_ripple", None if ripple is None else max(0.0, ripple - req.max_azimuthal_ripple_db) / scales.azimuthal_ripple_db,
                                    ripple is not None and ripple <= req.max_azimuthal_ripple_db, ripple_f, None, ripple, "dB", ripple is None))
    values = [violation.normalized for violation in violations]
    unbounded = any(value is None for value in values)
    return RankScore(result.candidate_id, protocol.protocol_id, all(value.passed for value in violations),
                     None if unbounded else max(values), None if unbounded else sum(values), tuple(violations))


def ranked_scores(scores: Sequence[RankScore]) -> tuple[RankScore, ...]:
    if len({score.protocol_id for score in scores}) > 1:
        raise ContractError("coarse and full scores cannot share a selection cohort")
    return tuple(sorted(scores, key=lambda score: score.key))
