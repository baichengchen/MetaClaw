"""Evaluator-owned observability experiments for semantic Maxwell faults.

The benchmark is deliberately synthetic and deterministic.  It uses passive,
reciprocal two-port transmission-line/RLC network families as inexpensive
linear frequency-domain Maxwell surrogates.  The evaluator injects semantic
faults after constructing the clean physical response, retains a fixed
development/evaluation split, and measures whether observability-certified
probes distinguish those faults under correlated complex uncertainty.

Nothing in this module is native-solver or hardware evidence.  In particular,
reported cost is an abstract probe cost and reported improvements are paired
algorithmic measurements on these synthetic cases only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import hmac
import itertools
from metaclaw_core import yaml_io
from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from scientific_compiler.observability_certified import (
    PhysicalProbe,
    compile_observability_certificate,
    replay_observability_report,
)


OBSERVABILITY_BENCHMARK_SCHEMA = "metaclaw.observability-benchmark/2.0"
OBSERVABILITY_RESULT_SCHEMA = "metaclaw.observability-benchmark-result/2.0"
OBSERVABILITY_RESULT_ATTESTATION_SCHEMA = (
    "metaclaw.observability-benchmark-result-attestation/2.0"
)

FAULT_TYPES: tuple[str, ...] = (
    "reference_plane_shift",
    "phasor_conjugation",
    "port_swap",
    "port_orientation",
    "impedance_renormalization",
    "unit_material_shift",
    "omitted_split_boundary_leakage",
    "wrong_observable",
)

SIMULTANEOUS_FAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("reference_plane_shift", "impedance_renormalization"),
    ("phasor_conjugation", "port_orientation"),
    ("unit_material_shift", "omitted_split_boundary_leakage"),
    ("port_swap", "wrong_observable"),
)

UNKNOWN_CONTROL_TYPES: tuple[str, ...] = (
    "global_phase_offset",
    "gain_drift",
    "smooth_frequency_ripple",
    "nonlibrary_complex_ripple",
)

CHANNELS: tuple[str, ...] = ("s11", "s21", "s12", "s22")
_CHANNEL_TO_INDEX: Mapping[str, tuple[int, int]] = {
    "s11": (0, 0),
    "s21": (1, 0),
    "s12": (0, 1),
    "s22": (1, 1),
}


def _canonicalize(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _canonicalize(value.item())
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, np.ndarray):
        return _canonicalize(value.tolist())
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite values cannot enter benchmark evidence")
        return 0.0 if value == 0 else float(value)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return canonical_yaml(_canonicalize(value)).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _benchmark_source_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    relative_paths = (
        "python/simulation/scientific_compiler/observability_benchmark.py",
        "python/simulation/scientific_compiler/observability_certified.py",
        "python/simulation/test_observability_benchmark.py",
        "python/simulation/test_observability_certified.py",
        "scripts/run_observability_benchmark.py",
    )
    files = [
        {
            "relative_path": relative_path,
            "sha256": _sha256_file(root / relative_path),
        }
        for relative_path in relative_paths
    ]
    return {
        "files": files,
        "manifest_sha256": sha256_json(files),
    }


@dataclass(frozen=True)
class ObservabilityBenchmarkConfig:
    """Fixed evaluator configuration.

    The split is encoded as explicit seeds rather than generated dynamically;
    changing the random generator therefore cannot move evaluation cases into
    development.
    """

    development_family_seeds: tuple[int, ...] = (101, 211, 307, 401)
    evaluation_family_seeds: tuple[int, ...] = (509, 601, 701, 809, 907, 1009)
    normalized_frequencies: tuple[float, ...] = (
        0.78,
        0.82,
        0.86,
        0.90,
        0.94,
        0.98,
        1.00,
        1.02,
        1.06,
        1.10,
        1.14,
        1.18,
        1.22,
    )
    samples_per_hypothesis: int = 3
    evaluator_seed: int = 20260814
    evaluator_key_id: str = "metaclaw-observability-evaluator-v1"
    evaluator_signing_key: bytes = b"metaclaw-observability-evaluator-key-2026"
    base_probe_budget: float = 12.0
    base_noise_scale: float = 1.0
    base_fault_magnitude: float = 1.0
    base_discretization_scale: float = 1.0
    minimum_pairwise_separation: float = 0.05
    minimum_sparse_singular_value: float = 0.001
    maximum_fault_sparsity: int = 1
    compiler_candidate_limit: int = 8
    relative_response_floor: float = 0.05
    open_set_calibration_quantile: float = 0.95
    noise_sweep: tuple[float, ...] = (1.0, 8.0)
    fault_magnitude_sweep: tuple[float, ...] = (0.10, 1.0)
    discretization_sweep: tuple[float, ...] = (1.0, 8.0)
    simultaneous_fault_sweep: tuple[int, ...] = (1, 2)
    probe_budget_sweep: tuple[float, ...] = (1.0, 4.0, 12.0)
    random_baseline_repetitions: int = 5
    include_robustness_sweeps: bool = True

    def __post_init__(self) -> None:
        if not self.development_family_seeds or not self.evaluation_family_seeds:
            raise ValueError("development and evaluation splits must be non-empty")
        if set(self.development_family_seeds) & set(self.evaluation_family_seeds):
            raise ValueError("development and evaluation family seeds must be disjoint")
        if len(self.normalized_frequencies) < 5:
            raise ValueError("at least five frequencies are required")
        if any(value <= 0 for value in self.normalized_frequencies):
            raise ValueError("frequencies must be positive")
        if tuple(sorted(self.normalized_frequencies)) != self.normalized_frequencies:
            raise ValueError("frequencies must be strictly ordered")
        if len(set(self.normalized_frequencies)) != len(self.normalized_frequencies):
            raise ValueError("frequencies must be unique")
        if self.samples_per_hypothesis < 1:
            raise ValueError("samples_per_hypothesis must be positive")
        if self.base_probe_budget <= 0:
            raise ValueError("base_probe_budget must be positive")
        if self.base_noise_scale < 0 or self.base_discretization_scale < 0:
            raise ValueError("uncertainty scales must be non-negative")
        if self.base_fault_magnitude <= 0:
            raise ValueError("fault magnitude must be positive")
        if self.minimum_pairwise_separation <= 0:
            raise ValueError("minimum separation must be positive")
        if self.minimum_sparse_singular_value <= 0:
            raise ValueError("minimum sparse singular value must be positive")
        if self.maximum_fault_sparsity < 1:
            raise ValueError("maximum_fault_sparsity must be positive")
        if not 2 <= self.compiler_candidate_limit <= 20:
            raise ValueError("compiler_candidate_limit must be between 2 and 20")
        if self.relative_response_floor <= 0:
            raise ValueError("relative_response_floor must be positive")
        if not 0 < self.open_set_calibration_quantile <= 1:
            raise ValueError("open_set_calibration_quantile must be in (0, 1]")
        if self.random_baseline_repetitions < 1:
            raise ValueError("random baseline repetitions must be positive")
        if len(self.evaluator_signing_key) < 32:
            raise ValueError("evaluator signing key must contain at least 32 bytes")
        for values, label, allow_zero in (
            (self.noise_sweep, "noise_sweep", True),
            (self.fault_magnitude_sweep, "fault_magnitude_sweep", False),
            (self.discretization_sweep, "discretization_sweep", True),
            (self.probe_budget_sweep, "probe_budget_sweep", False),
        ):
            if not values or any(value < 0 or (not allow_zero and value == 0) for value in values):
                raise ValueError(f"{label} contains an invalid value")
        if not self.simultaneous_fault_sweep or any(
            value not in {1, 2} for value in self.simultaneous_fault_sweep
        ):
            raise ValueError("simultaneous_fault_sweep supports one or two faults")

    def public_identity(self) -> dict[str, Any]:
        body = {
            "schema": OBSERVABILITY_BENCHMARK_SCHEMA,
            "development_family_seeds": list(self.development_family_seeds),
            "evaluation_family_seeds": list(self.evaluation_family_seeds),
            "normalized_frequencies": list(self.normalized_frequencies),
            "samples_per_hypothesis": self.samples_per_hypothesis,
            "evaluator_seed": self.evaluator_seed,
            "evaluator_key_id": self.evaluator_key_id,
            "base_probe_budget": self.base_probe_budget,
            "base_noise_scale": self.base_noise_scale,
            "base_fault_magnitude": self.base_fault_magnitude,
            "base_discretization_scale": self.base_discretization_scale,
            "minimum_pairwise_separation": self.minimum_pairwise_separation,
            "minimum_sparse_singular_value": self.minimum_sparse_singular_value,
            "maximum_fault_sparsity": self.maximum_fault_sparsity,
            "compiler_candidate_limit": self.compiler_candidate_limit,
            "relative_response_floor": self.relative_response_floor,
            "open_set_calibration_quantile": self.open_set_calibration_quantile,
            "noise_sweep": list(self.noise_sweep),
            "fault_magnitude_sweep": list(self.fault_magnitude_sweep),
            "discretization_sweep": list(self.discretization_sweep),
            "simultaneous_fault_sweep": list(self.simultaneous_fault_sweep),
            "probe_budget_sweep": list(self.probe_budget_sweep),
            "random_baseline_repetitions": self.random_baseline_repetitions,
            "include_robustness_sweeps": self.include_robustness_sweeps,
            "evidence_scope": "deterministic_synthetic_linear_frequency_domain_network_surrogates",
        }
        return {**body, "benchmark_definition_sha256": sha256_json(body)}


@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    frequency_index: int
    normalized_frequency: float
    channel: str
    cost: float


@dataclass(frozen=True)
class NetworkFamily:
    family_id: str
    seed: int
    center_frequency_hz: float
    reference_impedance_ohm: float
    effective_permittivity: float
    characteristic_impedance_ohm: float
    attenuation_neper_per_m: float
    line_length_1_m: float
    line_length_2_m: float
    shunt_capacitance_f: float
    shunt_inductance_h: float
    shunt_conductance_s: float
    series_resistance_ohm: float
    series_inductance_h: float
    leakage_conductance_s: float
    leakage_capacitance_f: float


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    sweep_axis: str
    noise_scale: float
    fault_magnitude: float
    discretization_scale: float
    simultaneous_fault_count: int
    probe_budget: float


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    family_id: str
    truth_hypothesis: str
    truth_faults: tuple[str, ...]
    replicate: int
    observed: np.ndarray
    noiseless_truth_response: np.ndarray
    candidate_responses: Mapping[str, np.ndarray]
    heldout_truth_responses: Mapping[str, np.ndarray]
    total_covariance: np.ndarray


@dataclass(frozen=True)
class MethodPlan:
    method_id: str
    selected_probe_ids: tuple[str, ...]
    total_probe_cost: float
    observation_mode: str
    covariance_mode: str
    maximum_whitened_residual: float = math.inf
    minimum_runner_up_margin: float = 0.0
    compiler_report: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class CaseOutcome:
    case_id: str
    truth_hypothesis: str
    predicted_hypothesis: str
    exact: bool
    truth_faults: tuple[str, ...]
    predicted_faults: tuple[str, ...]
    clean_truth: bool
    clean_prediction: bool
    truth_is_unknown: bool
    rejected_as_unknown: bool
    score_margin: float


@dataclass(frozen=True)
class FrozenTemplateLibrary:
    """Development-only semantic residual templates used unchanged at test time."""

    hypothesis_ids: tuple[str, ...]
    prototypes: Mapping[str, np.ndarray]
    development_examples: Mapping[str, tuple[np.ndarray, ...]]
    between_family_covariance: np.ndarray
    design_measurement_covariance: np.ndarray
    artifact_sha256: str


def build_probe_catalog(config: ObservabilityBenchmarkConfig) -> tuple[ProbeSpec, ...]:
    catalog: list[ProbeSpec] = []
    channel_cost = {"s11": 1.0, "s21": 1.08, "s12": 1.16, "s22": 1.04}
    midpoint = (len(config.normalized_frequencies) - 1) / 2
    for frequency_index, normalized_frequency in enumerate(config.normalized_frequencies):
        edge_penalty = 0.08 * abs(frequency_index - midpoint) / max(midpoint, 1)
        for channel in CHANNELS:
            catalog.append(
                ProbeSpec(
                    probe_id=f"f{frequency_index:02d}:{channel}",
                    frequency_index=frequency_index,
                    normalized_frequency=normalized_frequency,
                    channel=channel,
                    cost=float(channel_cost[channel] + edge_penalty),
                )
            )
    return tuple(catalog)


def build_network_family(seed: int, *, split: str) -> NetworkFamily:
    rng = np.random.default_rng(seed)
    center = float(rng.uniform(7.5e9, 13.5e9))
    epsilon = float(rng.uniform(2.1, 5.2))
    velocity = 299_792_458.0 / math.sqrt(epsilon)
    wavelength = velocity / center
    capacitance = float(rng.uniform(0.22e-12, 0.85e-12))
    resonant_frequency = center * float(rng.uniform(0.91, 1.09))
    inductance = 1.0 / ((2 * math.pi * resonant_frequency) ** 2 * capacitance)
    return NetworkFamily(
        family_id=f"{split}-network-{seed}",
        seed=seed,
        center_frequency_hz=center,
        reference_impedance_ohm=float(rng.uniform(47.0, 53.0)),
        effective_permittivity=epsilon,
        characteristic_impedance_ohm=float(rng.uniform(38.0, 72.0)),
        attenuation_neper_per_m=float(rng.uniform(0.015, 0.11)),
        line_length_1_m=float(wavelength * rng.uniform(0.18, 0.62)),
        line_length_2_m=float(wavelength * rng.uniform(0.12, 0.55)),
        shunt_capacitance_f=capacitance,
        shunt_inductance_h=float(inductance),
        shunt_conductance_s=float(1.0 / rng.uniform(700.0, 3200.0)),
        series_resistance_ohm=float(rng.uniform(0.15, 1.7)),
        series_inductance_h=float(rng.uniform(0.04e-9, 0.45e-9)),
        leakage_conductance_s=float(1.0 / rng.uniform(2400.0, 9000.0)),
        leakage_capacitance_f=float(rng.uniform(0.008e-12, 0.065e-12)),
    )


def _line_abcd(
    angular_frequency: float,
    *,
    length_m: float,
    characteristic_impedance_ohm: float,
    attenuation_neper_per_m: float,
    effective_permittivity: float,
) -> np.ndarray:
    velocity = 299_792_458.0 / math.sqrt(effective_permittivity)
    gamma = attenuation_neper_per_m + 1j * angular_frequency / velocity
    gl = gamma * length_m
    cosine = np.cosh(gl)
    sine = np.sinh(gl)
    return np.asarray(
        [
            [cosine, characteristic_impedance_ohm * sine],
            [sine / characteristic_impedance_ohm, cosine],
        ],
        dtype=np.complex128,
    )


def _shunt_abcd(admittance_s: complex) -> np.ndarray:
    return np.asarray([[1.0, 0.0], [admittance_s, 1.0]], dtype=np.complex128)


def _series_abcd(impedance_ohm: complex) -> np.ndarray:
    return np.asarray([[1.0, impedance_ohm], [0.0, 1.0]], dtype=np.complex128)


def _abcd_to_s(abcd: np.ndarray, reference_impedance_ohm: float) -> np.ndarray:
    a, b = abcd[0, 0], abcd[0, 1]
    c, d = abcd[1, 0], abcd[1, 1]
    z0 = reference_impedance_ohm
    denominator = a + b / z0 + c * z0 + d
    if abs(denominator) <= np.finfo(float).tiny:
        raise ValueError("degenerate ABCD-to-S conversion")
    determinant = a * d - b * c
    return np.asarray(
        [
            [
                (a + b / z0 - c * z0 - d) / denominator,
                2.0 * determinant / denominator,
            ],
            [
                2.0 / denominator,
                (-a + b / z0 - c * z0 + d) / denominator,
            ],
        ],
        dtype=np.complex128,
    )


def network_response(
    family: NetworkFamily,
    normalized_frequencies: Sequence[float],
    *,
    frequency_scale: float = 1.0,
    material_scale: float = 1.0,
    leakage_fraction: float = 1.0,
) -> np.ndarray:
    """Return the reciprocal two-port response for one declared family."""

    if frequency_scale <= 0 or material_scale <= 0:
        raise ValueError("frequency and material scales must be positive")
    if not 0 <= leakage_fraction <= 1:
        raise ValueError("leakage_fraction must be in [0, 1]")
    responses: list[np.ndarray] = []
    epsilon = family.effective_permittivity * material_scale
    characteristic_impedance = family.characteristic_impedance_ohm / math.sqrt(
        material_scale
    )
    for normalized_frequency in normalized_frequencies:
        frequency = family.center_frequency_hz * normalized_frequency * frequency_scale
        omega = 2 * math.pi * frequency
        line_1 = _line_abcd(
            omega,
            length_m=family.line_length_1_m,
            characteristic_impedance_ohm=characteristic_impedance,
            attenuation_neper_per_m=family.attenuation_neper_per_m,
            effective_permittivity=epsilon,
        )
        shunt_admittance = (
            family.shunt_conductance_s
            + 1j
            * (
                omega * family.shunt_capacitance_f
                - 1.0 / (omega * family.shunt_inductance_h)
            )
        )
        resonator = _shunt_abcd(shunt_admittance)
        series = _series_abcd(
            family.series_resistance_ohm + 1j * omega * family.series_inductance_h
        )
        leakage = _shunt_abcd(
            leakage_fraction
            * (
                family.leakage_conductance_s
                + 1j * omega * family.leakage_capacitance_f
            )
        )
        line_2 = _line_abcd(
            omega,
            length_m=family.line_length_2_m,
            characteristic_impedance_ohm=characteristic_impedance * 1.035,
            attenuation_neper_per_m=family.attenuation_neper_per_m * 1.12,
            effective_permittivity=epsilon * 1.025,
        )
        abcd = line_1 @ resonator @ series @ leakage @ line_2
        responses.append(_abcd_to_s(abcd, family.reference_impedance_ohm))
    response = np.asarray(responses, dtype=np.complex128)
    if response.shape != (len(normalized_frequencies), 2, 2):
        raise AssertionError("unexpected network response shape")
    if not np.all(np.isfinite(response.real)) or not np.all(np.isfinite(response.imag)):
        raise ValueError("network response contains non-finite values")
    return response


def _renormalize_s(
    response: np.ndarray,
    source_impedance_ohm: float,
    target_impedance_ohm: float,
) -> np.ndarray:
    identity = np.eye(2, dtype=np.complex128)
    renormalized: list[np.ndarray] = []
    for scattering in response:
        impedance = source_impedance_ohm * (identity + scattering) @ np.linalg.inv(
            identity - scattering
        )
        renormalized.append(
            (impedance - target_impedance_ohm * identity)
            @ np.linalg.inv(impedance + target_impedance_ohm * identity)
        )
    return np.asarray(renormalized, dtype=np.complex128)


def faulted_response(
    family: NetworkFamily,
    normalized_frequencies: Sequence[float],
    faults: Sequence[str],
    magnitude: float,
) -> np.ndarray:
    """Apply evaluator-owned semantic faults in a stable canonical order."""

    if magnitude <= 0:
        raise ValueError("fault magnitude must be positive")
    unknown = set(faults) - set(FAULT_TYPES)
    if unknown:
        raise ValueError(f"unknown semantic faults: {sorted(unknown)}")
    if len(set(faults)) != len(tuple(faults)):
        raise ValueError("faults must be unique")
    fault_set = set(faults)
    frequency_scale = 1.0
    material_scale = 1.0
    leakage_fraction = 1.0
    if "unit_material_shift" in fault_set:
        frequency_scale = 1.0 + 0.018 * magnitude
        material_scale = 1.0 + 0.055 * magnitude
    if "omitted_split_boundary_leakage" in fault_set:
        leakage_fraction = max(0.0, 1.0 - 0.42 * magnitude)
    response = network_response(
        family,
        normalized_frequencies,
        frequency_scale=frequency_scale,
        material_scale=material_scale,
        leakage_fraction=leakage_fraction,
    )

    for fault in FAULT_TYPES:
        if fault not in fault_set:
            continue
        if fault == "reference_plane_shift":
            velocity = 299_792_458.0 / math.sqrt(family.effective_permittivity)
            wavelength = velocity / family.center_frequency_hz
            shifts = (0.018 * magnitude * wavelength, -0.011 * magnitude * wavelength)
            for index, normalized_frequency in enumerate(normalized_frequencies):
                beta = (
                    2
                    * math.pi
                    * family.center_frequency_hz
                    * normalized_frequency
                    / velocity
                )
                phase = np.diag(
                    [np.exp(-1j * beta * shifts[0]), np.exp(-1j * beta * shifts[1])]
                )
                response[index] = phase @ response[index] @ phase
        elif fault == "phasor_conjugation":
            response = np.conjugate(response)
        elif fault == "port_swap":
            response = response[:, [1, 0], :][:, :, [1, 0]]
        elif fault == "port_orientation":
            orientation = np.diag([-1.0, 1.0]).astype(np.complex128)
            response = np.asarray(
                [orientation @ scattering @ orientation for scattering in response]
            )
        elif fault == "impedance_renormalization":
            response = _renormalize_s(
                response,
                family.reference_impedance_ohm,
                family.reference_impedance_ohm * (1.0 + 0.17 * magnitude),
            )
        elif fault in {"unit_material_shift", "omitted_split_boundary_leakage"}:
            # These faults are introduced in the underlying physical coefficients.
            continue
        elif fault == "wrong_observable":
            wrong = np.empty_like(response)
            wrong[:, 0, 0] = response[:, 1, 0]
            wrong[:, 1, 0] = response[:, 0, 0]
            wrong[:, 0, 1] = response[:, 1, 1]
            wrong[:, 1, 1] = response[:, 0, 1]
            response = wrong
    return np.ascontiguousarray(response)


def response_vector(response: np.ndarray, probes: Sequence[ProbeSpec]) -> np.ndarray:
    values = []
    for probe in probes:
        row, column = _CHANNEL_TO_INDEX[probe.channel]
        values.append(response[probe.frequency_index, row, column])
    return np.ascontiguousarray(values, dtype=np.complex128)


def _hypotheses(simultaneous_fault_count: int) -> tuple[tuple[str, tuple[str, ...]], ...]:
    hypotheses: list[tuple[str, tuple[str, ...]]] = [("clean", ())]
    hypotheses.extend((fault, (fault,)) for fault in FAULT_TYPES)
    if simultaneous_fault_count == 2:
        hypotheses.extend(
            ("+".join(pair), tuple(pair)) for pair in SIMULTANEOUS_FAULT_PAIRS
        )
    return tuple(hypotheses)


def _relative_denominator(clean: np.ndarray, floor: float) -> np.ndarray:
    phase = np.exp(1j * np.angle(clean))
    return np.where(np.abs(clean) >= floor, clean, floor * phase)


def relative_semantic_residual(
    candidate: np.ndarray,
    clean: np.ndarray,
    *,
    floor: float,
) -> np.ndarray:
    """Normalize a paired candidate/reference response without using its label."""

    if candidate.shape != clean.shape:
        raise ValueError("candidate and clean responses must have identical shapes")
    return np.ascontiguousarray(
        (candidate - clean) / _relative_denominator(clean, floor),
        dtype=np.complex128,
    )


def _unknown_control_response(
    clean: np.ndarray,
    probes: Sequence[ProbeSpec],
    control_type: str,
) -> np.ndarray:
    """Return an out-of-library, nonsemantic perturbation for open-set auditing."""

    if control_type == "global_phase_offset":
        return clean * np.exp(1j * math.radians(5.0))
    if control_type == "gain_drift":
        return clean * 1.025
    if control_type == "smooth_frequency_ripple":
        ripple = np.asarray(
            [
                1.0
                + 0.018
                * math.sin(3.0 * math.pi * (probe.normalized_frequency - 0.78))
                for probe in probes
            ],
            dtype=float,
        )
        return clean * ripple
    if control_type == "nonlibrary_complex_ripple":
        multiplier = np.asarray(
            [
                1.0
                + 0.24
                * np.exp(
                    1j
                    * (
                        9.0 * probe.normalized_frequency
                        + 1.7 * CHANNELS.index(probe.channel)
                    )
                )
                for probe in probes
            ],
            dtype=np.complex128,
        )
        return clean * multiplier
    raise ValueError(f"unknown open-set control: {control_type}")


def build_frozen_template_library(
    config: ObservabilityBenchmarkConfig,
    probes: Sequence[ProbeSpec],
    development_families: Sequence[NetworkFamily],
) -> FrozenTemplateLibrary:
    """Fit one centroid/covariance library using development families only.

    All single- and declared two-fault prototypes are fitted once at the base
    fault magnitude.  The same centroids and between-family covariance are
    then reused in every held-out and robustness condition.
    """

    hypotheses = _hypotheses(2)
    example_lists: dict[str, list[np.ndarray]] = {
        hypothesis_id: [] for hypothesis_id, _ in hypotheses
    }
    for family in development_families:
        clean = response_vector(
            network_response(family, config.normalized_frequencies), probes
        )
        for hypothesis_id, faults in hypotheses:
            candidate = (
                clean
                if not faults
                else response_vector(
                    faulted_response(
                        family,
                        config.normalized_frequencies,
                        faults,
                        config.base_fault_magnitude,
                    ),
                    probes,
                )
            )
            example_lists[hypothesis_id].append(
                relative_semantic_residual(
                    candidate,
                    clean,
                    floor=config.relative_response_floor,
                )
            )
    examples = {
        hypothesis_id: tuple(np.ascontiguousarray(item) for item in values)
        for hypothesis_id, values in example_lists.items()
    }
    prototypes = {
        hypothesis_id: np.ascontiguousarray(np.mean(np.vstack(values), axis=0))
        for hypothesis_id, values in examples.items()
    }
    deviations = np.vstack(
        [
            example - prototypes[hypothesis_id]
            for hypothesis_id, values in examples.items()
            if hypothesis_id != "clean"
            for example in values
        ]
    )
    between_family_covariance = (
        deviations.T @ deviations.conj() / max(len(deviations), 1)
    )
    between_family_covariance += np.eye(len(probes)) * 1e-7
    between_family_covariance = np.ascontiguousarray(
        (between_family_covariance + between_family_covariance.conj().T) / 2
    )

    base_scenario = Scenario(
        scenario_id="frozen_design",
        sweep_axis="design",
        noise_scale=config.base_noise_scale,
        fault_magnitude=config.base_fault_magnitude,
        discretization_scale=config.base_discretization_scale,
        simultaneous_fault_count=2,
        probe_budget=config.base_probe_budget,
    )
    _, _, raw_covariance = uncertainty_covariance(probes, base_scenario)
    normalized_measurement_covariances = []
    for family in development_families:
        clean = response_vector(
            network_response(family, config.normalized_frequencies), probes
        )
        inverse_denominator = 1.0 / _relative_denominator(
            clean, config.relative_response_floor
        )
        transform = np.diag(inverse_denominator)
        normalized_measurement_covariances.append(
            2.0 * transform @ raw_covariance @ transform.conj().T
        )
    design_measurement_covariance = np.ascontiguousarray(
        np.mean(np.stack(normalized_measurement_covariances), axis=0)
    )
    identity = {
        "development_family_ids": [family.family_id for family in development_families],
        "fault_magnitude": config.base_fault_magnitude,
        "relative_response_floor": config.relative_response_floor,
        "hypothesis_ids": [hypothesis_id for hypothesis_id, _ in hypotheses],
        "prototypes": prototypes,
        "between_family_covariance": between_family_covariance,
        "design_measurement_covariance": design_measurement_covariance,
    }
    return FrozenTemplateLibrary(
        hypothesis_ids=tuple(hypothesis_id for hypothesis_id, _ in hypotheses),
        prototypes=prototypes,
        development_examples=examples,
        between_family_covariance=between_family_covariance,
        design_measurement_covariance=design_measurement_covariance,
        artifact_sha256=sha256_json(identity),
    )


def build_scenarios(config: ObservabilityBenchmarkConfig) -> tuple[Scenario, ...]:
    base = {
        "noise_scale": config.base_noise_scale,
        "fault_magnitude": config.base_fault_magnitude,
        "discretization_scale": config.base_discretization_scale,
        "simultaneous_fault_count": 1,
        "probe_budget": config.base_probe_budget,
    }
    scenarios: list[Scenario] = [
        Scenario("base", "base", **base),
    ]
    if config.include_robustness_sweeps:
        axes: tuple[tuple[str, Iterable[float | int]], ...] = (
            ("noise_scale", config.noise_sweep),
            ("fault_magnitude", config.fault_magnitude_sweep),
            ("discretization_scale", config.discretization_sweep),
            ("simultaneous_fault_count", config.simultaneous_fault_sweep),
            ("probe_budget", config.probe_budget_sweep),
        )
        for axis, values in axes:
            for value in values:
                if value == base[axis]:
                    continue
                varied = dict(base)
                varied[axis] = value
                scenarios.append(
                    Scenario(
                        scenario_id=f"{axis}={value}",
                        sweep_axis=axis,
                        **varied,
                    )
                )
    return tuple(scenarios)


def uncertainty_covariance(
    probes: Sequence[ProbeSpec],
    scenario: Scenario,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct correlated circular-complex numerical/discretization covariance."""

    count = len(probes)
    if count == 0:
        raise ValueError("at least one probe is required")
    frequency_coordinates = np.asarray(
        [probe.normalized_frequency for probe in probes], dtype=float
    )
    channel_indices = np.asarray([CHANNELS.index(probe.channel) for probe in probes])

    channel_features = np.asarray(
        [
            [1.0, 0.30, 0.05],
            [0.42, 1.00, 0.25],
            [0.25, 1.00, 0.42],
            [0.05, 0.30, 1.00],
        ],
        dtype=float,
    )
    channel_correlation = channel_features @ channel_features.T
    channel_correlation /= np.sqrt(
        np.outer(np.diag(channel_correlation), np.diag(channel_correlation))
    )
    frequency_distance = np.abs(
        frequency_coordinates[:, None] - frequency_coordinates[None, :]
    )
    frequency_correlation = np.exp(-frequency_distance / 0.095)
    channel_kernel = channel_correlation[
        channel_indices[:, None], channel_indices[None, :]
    ]
    base_standard_deviation = np.asarray(
        [0.0018 if probe.channel in {"s21", "s12"} else 0.0024 for probe in probes],
        dtype=float,
    )
    standard_deviation = scenario.noise_scale * base_standard_deviation
    noise_covariance = (
        frequency_correlation
        * channel_kernel
        * np.outer(standard_deviation, standard_deviation)
    ).astype(np.complex128)

    x = frequency_coordinates - 1.0
    reflection = np.isin(channel_indices, [0, 3]).astype(float)
    transmission = 1.0 - reflection
    port_sign = np.asarray(
        [1.0 if probe.channel in {"s11", "s21"} else -1.0 for probe in probes]
    )
    nuisance_basis = np.column_stack(
        [
            np.ones(count, dtype=np.complex128),
            (x + 0.35j * x**2).astype(np.complex128),
            reflection * np.exp(1j * math.pi * x),
            transmission * np.exp(-2j * math.pi * x),
            port_sign * (0.4 + 1j * x),
        ]
    )
    nuisance_scales = np.asarray(
        [0.0011, 0.0018, 0.0013, 0.0013, 0.0008], dtype=float
    )
    nuisance_basis = nuisance_basis * nuisance_scales[None, :]
    nuisance_basis *= scenario.discretization_scale
    discretization_covariance = nuisance_basis @ nuisance_basis.conj().T
    total_covariance = noise_covariance + discretization_covariance
    total_covariance += np.eye(count) * 1e-14

    for covariance, label in (
        (noise_covariance, "noise"),
        (discretization_covariance, "discretization"),
        (total_covariance, "total"),
    ):
        if not np.allclose(covariance, covariance.conj().T, atol=1e-14):
            raise AssertionError(f"{label} covariance is not Hermitian")
        if float(np.min(np.linalg.eigvalsh(covariance))) < -1e-12:
            raise AssertionError(f"{label} covariance is not positive semidefinite")
    return noise_covariance, discretization_covariance, total_covariance


def _complex_normal(
    rng: np.random.Generator,
    covariance: np.ndarray,
) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues.real, 0.0)
    standard = (
        rng.standard_normal(covariance.shape[0])
        + 1j * rng.standard_normal(covariance.shape[0])
    ) / math.sqrt(2.0)
    return np.ascontiguousarray(eigenvectors @ (np.sqrt(eigenvalues) * standard))


def _development_response_maps(
    probes: Sequence[ProbeSpec],
    families: Sequence[NetworkFamily],
    scenario: Scenario,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    hypotheses = _hypotheses(scenario.simultaneous_fault_count)
    family_vectors: dict[str, list[np.ndarray]] = {
        hypothesis_id: [] for hypothesis_id, _ in hypotheses
    }
    unique_frequencies = tuple(
        sorted({probe.normalized_frequency for probe in probes})
    )
    frequency_lookup = {
        value: index for index, value in enumerate(unique_frequencies)
    }
    remapped_probes = tuple(
        ProbeSpec(
            probe_id=probe.probe_id,
            frequency_index=frequency_lookup[probe.normalized_frequency],
            normalized_frequency=probe.normalized_frequency,
            channel=probe.channel,
            cost=probe.cost,
        )
        for probe in probes
    )
    for family in families:
        clean = network_response(family, unique_frequencies)
        family_vectors["clean"].append(response_vector(clean, remapped_probes))
        for hypothesis_id, faults in hypotheses:
            if not faults:
                continue
            faulty = faulted_response(
                family,
                unique_frequencies,
                faults,
                scenario.fault_magnitude,
            )
            family_vectors[hypothesis_id].append(
                response_vector(faulty, remapped_probes)
            )

    reference_responses: dict[str, np.ndarray] = {}
    fault_responses: dict[str, dict[str, np.ndarray]] = {
        hypothesis_id: {}
        for hypothesis_id, faults in hypotheses
        if faults
    }
    stacked = {
        hypothesis_id: np.vstack(vectors)
        for hypothesis_id, vectors in family_vectors.items()
    }
    for probe_index, probe in enumerate(probes):
        reference_responses[probe.probe_id] = np.ascontiguousarray(
            stacked["clean"][:, probe_index]
        )
        for hypothesis_id in fault_responses:
            fault_responses[hypothesis_id][probe.probe_id] = np.ascontiguousarray(
                stacked[hypothesis_id][:, probe_index]
            )
    return reference_responses, fault_responses


def _pairwise_probe_contributions(
    probes: Sequence[ProbeSpec],
    reference_responses: Mapping[str, np.ndarray],
    fault_responses: Mapping[str, Mapping[str, np.ndarray]],
    covariance: np.ndarray,
) -> tuple[tuple[tuple[str, str], ...], np.ndarray]:
    hypothesis_ids = ("clean", *sorted(fault_responses))
    pairs = tuple(itertools.combinations(hypothesis_ids, 2))
    contributions = np.zeros((len(pairs), len(probes)), dtype=float)
    for pair_index, (left, right) in enumerate(pairs):
        for probe_index, probe in enumerate(probes):
            left_value = (
                reference_responses[probe.probe_id]
                if left == "clean"
                else fault_responses[left][probe.probe_id]
            )
            right_value = (
                reference_responses[probe.probe_id]
                if right == "clean"
                else fault_responses[right][probe.probe_id]
            )
            variance = max(float(covariance[probe_index, probe_index].real), 1e-14)
            contributions[pair_index, probe_index] = float(
                np.vdot(left_value - right_value, left_value - right_value).real
                / variance
            )
    return pairs, contributions


def _budgeted_robust_prefilter(
    probes: Sequence[ProbeSpec],
    reference_responses: Mapping[str, np.ndarray],
    fault_responses: Mapping[str, Mapping[str, np.ndarray]],
    covariance: np.ndarray,
    budget: float,
) -> tuple[ProbeSpec, ...]:
    """Deterministically restrict candidates before formal compilation."""

    _, contributions = _pairwise_probe_contributions(
        probes, reference_responses, fault_responses, covariance
    )
    selected: list[int] = []
    remaining = set(range(len(probes)))
    accumulated = np.zeros(contributions.shape[0], dtype=float)
    total_cost = 0.0
    while remaining:
        feasible = [
            index
            for index in remaining
            if total_cost + probes[index].cost <= budget + 1e-12
        ]
        if not feasible:
            break
        best_index = max(
            feasible,
            key=lambda index: (
                float(np.min(accumulated + contributions[:, index])),
                float(np.quantile(accumulated + contributions[:, index], 0.10)),
                float(np.mean(contributions[:, index]) / probes[index].cost),
                -probes[index].cost,
                probes[index].probe_id,
            ),
        )
        selected.append(best_index)
        remaining.remove(best_index)
        accumulated += contributions[:, best_index]
        total_cost += probes[best_index].cost
    return tuple(probes[index] for index in selected)


def _stable_seed(*parts: Any) -> int:
    # Current YAML generation: distinct from retained original JSON-seeded samples.
    digest = hashlib.sha256(canonical_json_bytes(list(parts))).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _build_evaluation_cases(
    config: ObservabilityBenchmarkConfig,
    probes: Sequence[ProbeSpec],
    families: Sequence[NetworkFamily],
    scenario: Scenario,
    template_library: FrozenTemplateLibrary,
) -> tuple[EvaluationCase, ...]:
    _, _, raw_covariance = uncertainty_covariance(probes, scenario)
    truth_hypotheses = _hypotheses(scenario.simultaneous_fault_count)
    candidate_responses = {
        hypothesis_id: np.ascontiguousarray(prototype)
        for hypothesis_id, prototype in template_library.prototypes.items()
    }
    cases: list[EvaluationCase] = []
    frequencies = config.normalized_frequencies
    for family in families:
        clean_response = network_response(family, frequencies)
        clean = response_vector(clean_response, probes)
        inverse_denominator = 1.0 / _relative_denominator(
            clean, config.relative_response_floor
        )
        transform = np.diag(inverse_denominator)
        measurement_covariance = (
            2.0 * transform @ raw_covariance @ transform.conj().T
        )
        total_covariance = (
            measurement_covariance + template_library.between_family_covariance
        )
        truth_rows: list[tuple[str, tuple[str, ...], np.ndarray]] = []
        heldout_truth_responses: dict[str, np.ndarray] = {}
        for hypothesis_id, faults in _hypotheses(2):
            candidate = (
                clean
                if not faults
                else response_vector(
                    faulted_response(
                        family,
                        frequencies,
                        faults,
                        scenario.fault_magnitude,
                    ),
                    probes,
                )
            )
            heldout_truth_responses[hypothesis_id] = relative_semantic_residual(
                candidate,
                clean,
                floor=config.relative_response_floor,
            )
        for hypothesis_id, faults in truth_hypotheses:
            truth_rows.append(
                (
                    hypothesis_id,
                    tuple(faults),
                    heldout_truth_responses[hypothesis_id],
                )
            )
        for control_type in UNKNOWN_CONTROL_TYPES:
            candidate = _unknown_control_response(clean, probes, control_type)
            truth_rows.append(
                (
                    f"unknown:{control_type}",
                    (control_type,),
                    relative_semantic_residual(
                        candidate,
                        clean,
                        floor=config.relative_response_floor,
                    ),
                )
            )
        for hypothesis_id, faults, truth_response in truth_rows:
            for replicate in range(config.samples_per_hypothesis):
                case_id = (
                    f"{scenario.scenario_id}/{family.family_id}/"
                    f"{hypothesis_id}/r{replicate}"
                )
                rng = np.random.default_rng(
                    _stable_seed(
                        config.evaluator_seed,
                        family.family_id,
                        hypothesis_id,
                        replicate,
                    )
                )
                # Between-family scatter belongs to the frozen predictive
                # uncertainty used for scoring; the held-out family already
                # supplies its actual residual and must not receive that scatter
                # a second time as artificial observation noise.
                observed = truth_response + _complex_normal(
                    rng, measurement_covariance
                )
                cases.append(
                    EvaluationCase(
                        case_id=case_id,
                        family_id=family.family_id,
                        truth_hypothesis=hypothesis_id,
                        truth_faults=tuple(faults),
                        replicate=replicate,
                        observed=np.ascontiguousarray(observed),
                        noiseless_truth_response=np.ascontiguousarray(
                            truth_response
                        ),
                        candidate_responses={
                            key: np.ascontiguousarray(value)
                            for key, value in candidate_responses.items()
                        },
                        heldout_truth_responses={
                            key: np.ascontiguousarray(value)
                            for key, value in heldout_truth_responses.items()
                        },
                        total_covariance=np.ascontiguousarray(total_covariance),
                    )
                )
    return tuple(cases)


def _covariance_inverse(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    floor = max(float(np.max(eigenvalues.real)) * 1e-11, 1e-14)
    inverse_values = 1.0 / np.maximum(eigenvalues.real, floor)
    return np.ascontiguousarray(
        (eigenvectors * inverse_values[None, :]) @ eigenvectors.conj().T
    )


def _faults_from_hypothesis(hypothesis_id: str) -> tuple[str, ...]:
    if hypothesis_id in {"clean", "unknown"}:
        return ()
    faults = tuple(hypothesis_id.split("+"))
    if any(fault not in FAULT_TYPES for fault in faults):
        raise ValueError(f"invalid hypothesis id: {hypothesis_id}")
    return faults


def _classify_case(
    case: EvaluationCase,
    plan: MethodPlan,
    probe_lookup: Mapping[str, int],
) -> CaseOutcome:
    indices = np.asarray(
        [probe_lookup[probe_id] for probe_id in plan.selected_probe_ids], dtype=int
    )
    if indices.size == 0:
        predicted = "clean"
        score_margin = 0.0
        best_score = 0.0
    else:
        observed = case.observed[indices]
        covariance = case.total_covariance[np.ix_(indices, indices)]
        if plan.covariance_mode == "diagonal":
            covariance = np.diag(np.diag(covariance))
        elif plan.covariance_mode != "full":
            raise ValueError(f"unsupported covariance mode: {plan.covariance_mode}")
        inverse = _covariance_inverse(covariance)
        scores: list[tuple[float, str]] = []
        for hypothesis_id, candidate in case.candidate_responses.items():
            candidate_selected = candidate[indices]
            if plan.observation_mode == "complex":
                difference = observed - candidate_selected
                score = float(np.vdot(difference, inverse @ difference).real)
            elif plan.observation_mode == "magnitude":
                difference = np.abs(observed) - np.abs(candidate_selected)
                variances = np.maximum(np.diag(covariance).real, 1e-14)
                score = float(np.sum(difference**2 / variances))
            else:
                raise ValueError(
                    f"unsupported observation mode: {plan.observation_mode}"
                )
            scores.append((score, hypothesis_id))
        scores.sort(key=lambda item: (item[0], item[1]))
        predicted = scores[0][1]
        best_score = float(scores[0][0])
        score_margin = (
            float(scores[1][0] - scores[0][0]) if len(scores) > 1 else math.inf
        )
        if (
            best_score > plan.maximum_whitened_residual
            or score_margin < plan.minimum_runner_up_margin
        ):
            predicted = "unknown"
    predicted_faults = _faults_from_hypothesis(predicted)
    truth_is_unknown = case.truth_hypothesis.startswith("unknown:")
    return CaseOutcome(
        case_id=case.case_id,
        truth_hypothesis=case.truth_hypothesis,
        predicted_hypothesis=predicted,
        exact=(
            predicted == "unknown" if truth_is_unknown else predicted == case.truth_hypothesis
        ),
        truth_faults=case.truth_faults,
        predicted_faults=predicted_faults,
        clean_truth=not case.truth_faults,
        clean_prediction=predicted == "clean",
        truth_is_unknown=truth_is_unknown,
        rejected_as_unknown=predicted == "unknown",
        score_margin=score_margin,
    )


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _aggregate_outcomes(
    outcomes: Sequence[CaseOutcome],
    plan: MethodPlan,
) -> dict[str, Any]:
    total = len(outcomes)
    unknown = [outcome for outcome in outcomes if outcome.truth_is_unknown]
    known = [outcome for outcome in outcomes if not outcome.truth_is_unknown]
    clean = [outcome for outcome in known if outcome.clean_truth]
    faulty = [outcome for outcome in known if not outcome.clean_truth]
    simultaneous = [outcome for outcome in faulty if len(outcome.truth_faults) > 1]
    exact_count = sum(outcome.exact for outcome in outcomes)
    false_positive_count = sum(
        outcome.clean_truth and not outcome.clean_prediction for outcome in outcomes
    )
    false_clear_count = sum(outcome.clean_prediction for outcome in faulty)
    detected_count = sum(not outcome.clean_prediction for outcome in faulty)
    localization_exact_count = sum(
        set(outcome.truth_faults) == set(outcome.predicted_faults)
        for outcome in faulty
    )
    jaccard_values: list[float] = []
    per_fault: dict[str, dict[str, int | float]] = {}
    for fault in FAULT_TYPES:
        relevant = [outcome for outcome in faulty if fault in outcome.truth_faults]
        localized = [outcome for outcome in relevant if fault in outcome.predicted_faults]
        per_fault[fault] = {
            "support": len(relevant),
            "localized_count": len(localized),
            "localization_recall": _safe_ratio(len(localized), len(relevant)),
        }
    per_unknown_control: dict[str, dict[str, int | float]] = {}
    for control_type in UNKNOWN_CONTROL_TYPES:
        relevant = [
            outcome
            for outcome in unknown
            if outcome.truth_hypothesis == f"unknown:{control_type}"
        ]
        rejected = [outcome for outcome in relevant if outcome.rejected_as_unknown]
        per_unknown_control[control_type] = {
            "support": len(relevant),
            "rejected_count": len(rejected),
            "rejection_rate": _safe_ratio(len(rejected), len(relevant)),
            "false_localization_rate": _safe_ratio(
                len(relevant) - len(rejected), len(relevant)
            ),
        }
    for outcome in faulty:
        truth = set(outcome.truth_faults)
        prediction = set(outcome.predicted_faults)
        union = truth | prediction
        jaccard_values.append(_safe_ratio(len(truth & prediction), len(union)))
    finite_margins = [
        outcome.score_margin
        for outcome in outcomes
        if math.isfinite(outcome.score_margin)
    ]
    return {
        "method_id": plan.method_id,
        "selected_probe_ids": list(plan.selected_probe_ids),
        "probe_count": len(plan.selected_probe_ids),
        "total_probe_cost": plan.total_probe_cost,
        "observation_mode": plan.observation_mode,
        "covariance_mode": plan.covariance_mode,
        "total_cases": total,
        "exact_localization_count": exact_count,
        "exact_localization_rate": _safe_ratio(exact_count, total),
        "exact_localization_rate_scope": (
            "combined_known_exact_classification_and_unknown_rejection"
        ),
        "known_closed_set_exact_rate": _safe_ratio(
            sum(outcome.exact for outcome in known), len(known)
        ),
        "fault_detection_count": detected_count,
        "fault_detection_recall": _safe_ratio(detected_count, len(faulty)),
        "fault_localization_exact_count": localization_exact_count,
        "fault_localization_exact_rate": _safe_ratio(
            localization_exact_count, len(faulty)
        ),
        "fault_set_mean_jaccard": (
            float(np.mean(jaccard_values)) if jaccard_values else 0.0
        ),
        "false_positive_count": false_positive_count,
        "false_positive_rate": _safe_ratio(false_positive_count, len(clean)),
        "false_clear_count": false_clear_count,
        "false_clear_rate": _safe_ratio(false_clear_count, len(faulty)),
        "simultaneous_support": len(simultaneous),
        "simultaneous_exact_count": sum(outcome.exact for outcome in simultaneous),
        "simultaneous_exact_rate": _safe_ratio(
            sum(outcome.exact for outcome in simultaneous), len(simultaneous)
        ),
        "clean_support": len(clean),
        "fault_support": len(faulty),
        "unknown_control_support": len(unknown),
        "unknown_rejection_count": sum(
            outcome.rejected_as_unknown for outcome in unknown
        ),
        "unknown_rejection_rate": _safe_ratio(
            sum(outcome.rejected_as_unknown for outcome in unknown), len(unknown)
        ),
        "unknown_false_localization_rate": _safe_ratio(
            sum(not outcome.rejected_as_unknown for outcome in unknown), len(unknown)
        ),
        "known_false_rejection_rate": _safe_ratio(
            sum(outcome.rejected_as_unknown for outcome in known), len(known)
        ),
        "maximum_whitened_residual": plan.maximum_whitened_residual,
        "minimum_runner_up_margin": plan.minimum_runner_up_margin,
        "mean_score_margin": (
            float(np.mean(finite_margins)) if finite_margins else 0.0
        ),
        "per_fault": per_fault,
        "per_unknown_control": per_unknown_control,
    }


def _paired_metrics(
    preferred: Sequence[CaseOutcome],
    baseline: Sequence[CaseOutcome],
) -> dict[str, Any]:
    preferred_by_id = {outcome.case_id: outcome for outcome in preferred}
    baseline_by_id = {outcome.case_id: outcome for outcome in baseline}
    if preferred_by_id.keys() != baseline_by_id.keys():
        raise ValueError("paired methods must evaluate identical case ids")
    pairs = [
        (preferred_by_id[case_id], baseline_by_id[case_id])
        for case_id in sorted(preferred_by_id)
    ]
    preferred_only = sum(left.exact and not right.exact for left, right in pairs)
    baseline_only = sum(not left.exact and right.exact for left, right in pairs)
    both_correct = sum(left.exact and right.exact for left, right in pairs)
    both_wrong = len(pairs) - preferred_only - baseline_only - both_correct
    faulty_pairs = [
        pair
        for pair in pairs
        if not pair[0].clean_truth and not pair[0].truth_is_unknown
    ]
    clean_pairs = [pair for pair in pairs if pair[0].clean_truth]
    unknown_pairs = [pair for pair in pairs if pair[0].truth_is_unknown]
    preferred_false_clear = sum(left.clean_prediction for left, _ in faulty_pairs)
    baseline_false_clear = sum(right.clean_prediction for _, right in faulty_pairs)
    preferred_false_positive = sum(not left.clean_prediction for left, _ in clean_pairs)
    baseline_false_positive = sum(not right.clean_prediction for _, right in clean_pairs)
    return {
        "case_count": len(pairs),
        "both_correct": both_correct,
        "preferred_only_correct": preferred_only,
        "baseline_only_correct": baseline_only,
        "both_wrong": both_wrong,
        "exact_accuracy_delta": _safe_ratio(
            preferred_only - baseline_only, len(pairs)
        ),
        "false_clear_rate_delta": _safe_ratio(
            preferred_false_clear - baseline_false_clear, len(faulty_pairs)
        ),
        "false_positive_rate_delta": _safe_ratio(
            preferred_false_positive - baseline_false_positive, len(clean_pairs)
        ),
        "unknown_rejection_rate_delta": _safe_ratio(
            sum(left.rejected_as_unknown for left, _ in unknown_pairs)
            - sum(right.rejected_as_unknown for _, right in unknown_pairs),
            len(unknown_pairs),
        ),
        "mcnemar_discordant_count": preferred_only + baseline_only,
    }


def _compile_observability_plan(
    config: ObservabilityBenchmarkConfig,
    catalog: Sequence[ProbeSpec],
    template_library: FrozenTemplateLibrary,
    probe_budget: float,
) -> tuple[MethodPlan, dict[str, Any]]:
    """Compile and replay a budget-constrained design on development families.

    The robust prefilter is explicitly part of the benchmark protocol.  The
    formal minimum-cost claim made by ``observability_certified`` is therefore
    scoped to this frozen candidate pool, never to the complete physical probe
    catalog.  This keeps exact enumeration tractable and the claim honest.
    """

    reference = {probe.probe_id: 0j for probe in catalog}
    faults = {
        fault: {
            probe.probe_id: complex(template_library.prototypes[fault][index])
            for index, probe in enumerate(catalog)
        }
        for fault in FAULT_TYPES
    }
    covariance = (
        template_library.between_family_covariance
        + template_library.design_measurement_covariance
    )
    candidate_pool = _budgeted_robust_prefilter(
        catalog,
        reference,
        faults,
        covariance,
        probe_budget,
    )[: config.compiler_candidate_limit]
    if not candidate_pool:
        raise ValueError("probe budget does not admit any candidate probe")

    candidate_indices = {
        probe.probe_id: index for index, probe in enumerate(catalog)
    }
    restricted_reference = {
        probe.probe_id: reference[probe.probe_id] for probe in candidate_pool
    }
    restricted_faults = {
        fault_id: {
            probe.probe_id: responses[probe.probe_id]
            for probe in candidate_pool
        }
        for fault_id, responses in faults.items()
    }
    # Every physical probe has one scalar complex response in both design and
    # held-out deployment.  Between-family variation is charged as uncertainty
    # rather than incorrectly stacked into a zero-cost response dimension.
    physical_probes = []
    for probe in candidate_pool:
        variance = max(
            float(
                covariance[
                    candidate_indices[probe.probe_id],
                    candidate_indices[probe.probe_id],
                ].real
            ),
            1e-14,
        )
        physical_probes.append(
            PhysicalProbe(
                probe_id=probe.probe_id,
                cost=probe.cost,
                noise_covariance=variance,
            )
        )

    report = compile_observability_certificate(
        physical_probes,
        restricted_reference,
        restricted_faults,
        minimum_pairwise_separation=config.minimum_pairwise_separation,
        minimum_sparse_singular_value=config.minimum_sparse_singular_value,
        maximum_fault_sparsity=min(
            config.maximum_fault_sparsity, len(restricted_faults)
        ),
        maximum_total_cost=probe_budget,
        evaluator_key_id=config.evaluator_key_id,
        evaluator_signing_key=config.evaluator_signing_key,
        exact_probe_limit=config.compiler_candidate_limit,
    )
    replay = replay_observability_report(
        report,
        trusted_evaluator_keys={
            config.evaluator_key_id: config.evaluator_signing_key
        },
    )
    selected = tuple(report["selection"]["selected_probe_ids"])
    plan = MethodPlan(
        method_id="observability_design",
        selected_probe_ids=selected,
        total_probe_cost=float(report["selection"]["total_cost"]),
        observation_mode="complex",
        covariance_mode="full",
        compiler_report=report,
    )
    audit = {
        "certificate_evidence_class": "synthetic_evaluator_attested",
        "certificate_scope": "frozen_development_centroids_and_prefiltered_candidate_pool",
        "terminal": report["terminal"],
        "report_sha256": report["report_sha256"],
        "problem_sha256": report["problem_sha256"],
        "replay": replay,
        "claims": report["claims"],
        "selection": report["selection"],
        "metrics": {
            "minimum_pairwise_separation": report["metrics"][
                "minimum_pairwise_separation"
            ],
            "minimum_restricted_singular_value": report["metrics"][
                "minimum_restricted_singular_value"
            ],
            "certified_threshold_margin": report["metrics"][
                "certified_threshold_margin"
            ],
        },
        "limitation": report["limitation"],
        "candidate_pool_probe_ids": [probe.probe_id for probe in candidate_pool],
        "candidate_pool_cost": float(sum(probe.cost for probe in candidate_pool)),
        "complete_catalog_probe_count": len(catalog),
        "candidate_pool_preselection": "deterministic_budgeted_robust_prefilter",
        "minimum_cost_claim_scope": "candidate_pool_only",
        "template_library_sha256": template_library.artifact_sha256,
        "response_dimension_per_physical_probe": 1,
        "train_deployment_response_dimension_match": True,
        "certificate_uncertainty_model": (
            "per_probe_marginal_of_measurement_plus_between_family_covariance"
        ),
        "heldout_uncertainty_model": (
            "full_cross_frequency_cross_channel_correlated_covariance"
        ),
    }
    return plan, audit


def _cost_of(probe_ids: Sequence[str], probe_by_id: Mapping[str, ProbeSpec]) -> float:
    return float(sum(probe_by_id[probe_id].cost for probe_id in probe_ids))


def _calibrate_open_set_gate(
    config: ObservabilityBenchmarkConfig,
    catalog: Sequence[ProbeSpec],
    template_library: FrozenTemplateLibrary,
    plan: MethodPlan,
) -> tuple[MethodPlan, dict[str, Any]]:
    probe_lookup = {probe.probe_id: index for index, probe in enumerate(catalog)}
    indices = np.asarray(
        [probe_lookup[probe_id] for probe_id in plan.selected_probe_ids], dtype=int
    )
    covariance = (
        template_library.between_family_covariance
        + template_library.design_measurement_covariance
    )[np.ix_(indices, indices)]
    if plan.covariance_mode == "diagonal":
        covariance = np.diag(np.diag(covariance))
    inverse = _covariance_inverse(covariance)
    variances = np.maximum(np.diag(covariance).real, 1e-14)
    best_scores: list[float] = []
    correct_scores: list[float] = []
    for hypothesis_id in template_library.hypothesis_ids:
        for example in template_library.development_examples[hypothesis_id]:
            selected_example = example[indices]
            scores = []
            for candidate_id in template_library.hypothesis_ids:
                prototype = template_library.prototypes[candidate_id][indices]
                if plan.observation_mode == "complex":
                    difference = selected_example - prototype
                    score = float(np.vdot(difference, inverse @ difference).real)
                else:
                    difference = np.abs(selected_example) - np.abs(prototype)
                    score = float(np.sum(difference**2 / variances))
                scores.append((score, candidate_id))
                if candidate_id == hypothesis_id:
                    correct_scores.append(score)
            best_scores.append(min(scores)[0])
    threshold = float(
        np.quantile(best_scores, config.open_set_calibration_quantile)
    )
    threshold = max(threshold * 1.05, 1e-9)
    calibrated = replace(
        plan,
        maximum_whitened_residual=threshold,
        minimum_runner_up_margin=0.0,
    )
    return calibrated, {
        "policy": "development_best_residual_quantile_times_1.05",
        "quantile": config.open_set_calibration_quantile,
        "development_example_count": len(best_scores),
        "maximum_whitened_residual": threshold,
        "development_best_score_maximum": float(max(best_scores)),
        "development_correct_score_mean": float(np.mean(correct_scores)),
        "unknown_controls_used_for_calibration": False,
    }


def _fixed_handwritten_plan(
    catalog: Sequence[ProbeSpec], target_count: int
) -> MethodPlan:
    by_coordinate = {
        (probe.frequency_index, probe.channel): probe for probe in catalog
    }
    frequency_count = 1 + max(probe.frequency_index for probe in catalog)
    anchors = tuple(
        dict.fromkeys(
            (
                0,
                frequency_count // 2,
                frequency_count - 1,
                frequency_count // 4,
                (3 * frequency_count) // 4,
            )
        )
    )
    # A common handwritten RF check samples the forward transmission trace at
    # a few anchor frequencies.  It is plausible and cheap, but in a reciprocal
    # two-port it is structurally blind to a port swap.  Count matching avoids
    # granting the learned design more measurements; exact costs remain visible.
    ordered = [
        by_coordinate[(frequency_index, "s21")]
        for frequency_index in anchors
        if (frequency_index, "s21") in by_coordinate
    ]
    ordered.extend(
        probe
        for probe in catalog
        if probe.channel == "s21" and probe not in ordered
    )
    selected = [
        probe.probe_id for probe in ordered[: max(1, min(target_count, len(ordered)))]
    ]
    probe_by_id = {probe.probe_id: probe for probe in catalog}
    cost = _cost_of(selected, probe_by_id)
    return MethodPlan(
        method_id="fixed_handwritten_probes",
        selected_probe_ids=tuple(selected),
        total_probe_cost=float(cost),
        observation_mode="complex",
        covariance_mode="full",
    )


def _random_cost_matched_plan(
    catalog: Sequence[ProbeSpec],
    target_cost: float,
    *,
    seed: int,
    repetition: int,
) -> MethodPlan:
    rng = np.random.default_rng(seed)
    selected: list[str] = []
    cost = 0.0
    for index in rng.permutation(len(catalog)):
        probe = catalog[int(index)]
        if cost + probe.cost <= target_cost + 1e-12:
            selected.append(probe.probe_id)
            cost += probe.cost
    if not selected:
        cheapest = min(catalog, key=lambda item: (item.cost, item.probe_id))
        selected = [cheapest.probe_id]
        cost = cheapest.cost
    return MethodPlan(
        method_id=f"random_cost_matched_r{repetition}",
        selected_probe_ids=tuple(sorted(selected)),
        total_probe_cost=float(cost),
        observation_mode="complex",
        covariance_mode="full",
    )


def _baseline_plans(
    config: ObservabilityBenchmarkConfig,
    catalog: Sequence[ProbeSpec],
    preferred: MethodPlan,
    template_library: FrozenTemplateLibrary,
    design_budget: float,
) -> tuple[MethodPlan, ...]:
    probe_by_id = {probe.probe_id: probe for probe in catalog}
    selected_cost = _cost_of(preferred.selected_probe_ids, probe_by_id)
    plans = [
        MethodPlan(
            method_id="magnitude_only_same_probes",
            selected_probe_ids=preferred.selected_probe_ids,
            total_probe_cost=selected_cost,
            observation_mode="magnitude",
            covariance_mode="full",
        ),
        MethodPlan(
            method_id="diagonal_uncertainty_same_probes",
            selected_probe_ids=preferred.selected_probe_ids,
            total_probe_cost=selected_cost,
            observation_mode="complex",
            covariance_mode="diagonal",
        ),
        _fixed_handwritten_plan(
            catalog, len(preferred.selected_probe_ids)
        ),
    ]
    for repetition in range(config.random_baseline_repetitions):
        plans.append(
            _random_cost_matched_plan(
                catalog,
                selected_cost,
                seed=_stable_seed(
                    config.evaluator_seed,
                    "frozen_development_budget",
                    design_budget,
                    "random_cost_matched",
                    repetition,
                ),
                repetition=repetition,
            )
        )
    plans.append(
        MethodPlan(
            method_id="exhaustive_all_probes",
            selected_probe_ids=tuple(probe.probe_id for probe in catalog),
            total_probe_cost=float(sum(probe.cost for probe in catalog)),
            observation_mode="complex",
            covariance_mode="full",
        )
    )
    return tuple(
        _calibrate_open_set_gate(config, catalog, template_library, plan)[0]
        for plan in plans
    )


def _evaluate_plan(
    cases: Sequence[EvaluationCase],
    plan: MethodPlan,
    probe_lookup: Mapping[str, int],
) -> tuple[CaseOutcome, ...]:
    """Evaluate one frozen plan; family-specific covariance is never reused."""

    return tuple(_classify_case(case, plan, probe_lookup) for case in cases)


def _heldout_observability(
    cases: Sequence[EvaluationCase],
    plan: MethodPlan,
    probe_lookup: Mapping[str, int],
    required_separation: float,
) -> dict[str, Any]:
    indices = np.asarray(
        [probe_lookup[probe_id] for probe_id in plan.selected_probe_ids], dtype=int
    )
    if indices.size == 0:
        return {
            "minimum_whitened_pairwise_separation": 0.0,
            "alias_pair_count_below_development_threshold": 0,
            "evaluated_pair_count": 0,
        }
    representative_by_family: dict[str, EvaluationCase] = {}
    for case in cases:
        representative_by_family.setdefault(case.family_id, case)
    distance_rows: list[dict[str, Any]] = []
    for family_id, representative in sorted(representative_by_family.items()):
        covariance = representative.total_covariance[np.ix_(indices, indices)]
        inverse = _covariance_inverse(covariance)
        truth_responses = representative.heldout_truth_responses
        for left, right in itertools.combinations(sorted(truth_responses), 2):
            difference = (
                truth_responses[left][indices]
                - truth_responses[right][indices]
            )
            squared = max(float(np.vdot(difference, inverse @ difference).real), 0.0)
            distance_rows.append(
                {
                    "family_id": family_id,
                    "left_hypothesis": left,
                    "right_hypothesis": right,
                    "whitened_separation": math.sqrt(squared),
                }
            )
    distance_rows.sort(
        key=lambda row: (
            row["whitened_separation"],
            row["family_id"],
            row["left_hypothesis"],
            row["right_hypothesis"],
        )
    )
    minimum = float(distance_rows[0]["whitened_separation"]) if distance_rows else 0.0
    return {
        "minimum_whitened_pairwise_separation": minimum,
        "alias_pair_count_below_development_threshold": sum(
            float(row["whitened_separation"]) + 1e-12 < required_separation
            for row in distance_rows
        ),
        "evaluated_pair_count": len(distance_rows),
        "uncertainty_model": "full_correlated_heldout_covariance",
        "signature_source": "actual_noiseless_heldout_family_truth",
        "worst_case_witness": distance_rows[0] if distance_rows else None,
    }


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "standard_deviation": float(np.std(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _random_baseline_summary(
    metrics: Sequence[Mapping[str, Any]],
    paired: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    metric_keys = (
        "exact_localization_rate",
        "fault_detection_recall",
        "fault_localization_exact_rate",
        "false_positive_rate",
        "false_clear_rate",
        "total_probe_cost",
    )
    paired_keys = (
        "exact_accuracy_delta",
        "false_clear_rate_delta",
        "false_positive_rate_delta",
    )
    return {
        "repetition_count": len(metrics),
        "aggregate_metrics": {
            key: _mean_std([float(item[key]) for item in metrics])
            for key in metric_keys
        },
        "paired_preferred_minus_random": {
            key: _mean_std([float(item[key]) for item in paired])
            for key in paired_keys
        },
        "repetitions": list(metrics),
    }


def _run_scenario(
    config: ObservabilityBenchmarkConfig,
    catalog: Sequence[ProbeSpec],
    evaluation_families: Sequence[NetworkFamily],
    scenario: Scenario,
    template_library: FrozenTemplateLibrary,
    preferred: MethodPlan,
    certificate_audit: Mapping[str, Any],
    baselines: Sequence[MethodPlan],
) -> dict[str, Any]:
    cases = _build_evaluation_cases(
        config, catalog, evaluation_families, scenario, template_library
    )
    probe_lookup = {probe.probe_id: index for index, probe in enumerate(catalog)}
    preferred_outcomes = _evaluate_plan(cases, preferred, probe_lookup)
    preferred_metrics = _aggregate_outcomes(preferred_outcomes, preferred)

    baseline_metrics: dict[str, dict[str, Any]] = {}
    paired: dict[str, dict[str, Any]] = {}
    random_metrics: list[dict[str, Any]] = []
    random_paired: list[dict[str, Any]] = []
    for plan in baselines:
        outcomes = _evaluate_plan(cases, plan, probe_lookup)
        metrics = _aggregate_outcomes(outcomes, plan)
        comparison = _paired_metrics(preferred_outcomes, outcomes)
        if plan.method_id.startswith("random_cost_matched_r"):
            random_metrics.append(metrics)
            random_paired.append(comparison)
        else:
            baseline_metrics[plan.method_id] = metrics
            paired[plan.method_id] = comparison

    result = {
        "scenario": asdict(scenario),
        "evidence_class": "synthetic_evaluator_controlled_heldout",
        "deterministic_seed_derivation": (
            "sha256(evaluator_seed, family_id, truth_hypothesis, replicate)"
        ),
        "common_random_numbers_across_robustness_conditions": True,
        "case_count": len(cases),
        "known_truth_hypothesis_count": len(
            _hypotheses(scenario.simultaneous_fault_count)
        ),
        "candidate_hypothesis_count": len(template_library.hypothesis_ids),
        "unknown_control_count": len(UNKNOWN_CONTROL_TYPES),
        "candidate_library_independent_of_injected_truth": True,
        "frozen_template_library_sha256": template_library.artifact_sha256,
        "design_reused_without_refit": True,
        "certificate": dict(certificate_audit),
        "certificate_applicability": {
            "single_fault_centroid_observability": (
                certificate_audit["terminal"] == "certified"
            ),
            "maximum_certified_fault_sparsity": config.maximum_fault_sparsity,
            "multi_fault_localization_certified": False,
            "multi_fault_results_are_empirical_only": True,
            "certificate_covers_complete_classifier_library": False,
            "reason": (
                "the formal certificate contains the eight single-fault "
                "development centroids; declared two-fault classifier prototypes "
                "are evaluated empirically and are outside that certificate"
            ),
        },
        "heldout_observability": _heldout_observability(
            cases,
            preferred,
            probe_lookup,
            config.minimum_pairwise_separation,
        ),
        "preferred": preferred_metrics,
        "headline_metrics": {
            "known_closed_set_exact_rate": preferred_metrics[
                "known_closed_set_exact_rate"
            ],
            "fault_detection_recall": preferred_metrics[
                "fault_detection_recall"
            ],
            "fault_localization_exact_rate": preferred_metrics[
                "fault_localization_exact_rate"
            ],
            "false_positive_rate": preferred_metrics["false_positive_rate"],
            "false_clear_rate": preferred_metrics["false_clear_rate"],
            "unknown_rejection_rate": preferred_metrics[
                "unknown_rejection_rate"
            ],
            "unknown_false_localization_rate": preferred_metrics[
                "unknown_false_localization_rate"
            ],
            "known_false_rejection_rate": preferred_metrics[
                "known_false_rejection_rate"
            ],
            "combined_task_exact_rate": preferred_metrics[
                "exact_localization_rate"
            ],
            "primary_scores_are_separated": True,
        },
        "baselines": baseline_metrics,
        "baseline_protocol": {
            "magnitude_only_same_probes": "same probe identities and cost",
            "diagonal_uncertainty_same_probes": "same probe identities and cost",
            "fixed_handwritten_probes": (
                "same probe count; deliberately channel-restricted conventional "
                "forward-transmission anchors; not a general handwritten baseline; "
                "reported abstract cost may differ"
            ),
            "random_cost_matched": (
                "same or lower abstract cost; deterministic independent repetitions"
            ),
            "exhaustive_all_probes": "uncosted upper-information reference",
        },
        "random_cost_matched": _random_baseline_summary(
            random_metrics, random_paired
        ),
        "paired_preferred_minus_baseline": paired,
        "paired_with_without": {
            "with_method": "observability_design",
            "without_method": "fixed_handwritten_probes",
            "metrics": paired["fixed_handwritten_probes"],
        },
    }
    return result


def _robustness_grids(
    scenario_results: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    base = next(
        result for result in scenario_results if result["scenario"]["scenario_id"] == "base"
    )
    grids: dict[str, list[dict[str, Any]]] = {}
    for axis in (
        "noise_scale",
        "fault_magnitude",
        "discretization_scale",
        "simultaneous_fault_count",
        "probe_budget",
    ):
        rows = [base]
        rows.extend(
            result
            for result in scenario_results
            if result["scenario"]["sweep_axis"] == axis
        )
        rows.sort(key=lambda item: float(item["scenario"][axis]))
        grids[axis] = [
            {
                axis: result["scenario"][axis],
                "certificate_terminal": result["certificate"]["terminal"],
                "selected_probe_count": result["preferred"]["probe_count"],
                "selected_probe_cost": result["preferred"]["total_probe_cost"],
                "exact_localization_rate": result["preferred"][
                    "exact_localization_rate"
                ],
                "fault_detection_recall": result["preferred"][
                    "fault_detection_recall"
                ],
                "fault_localization_exact_rate": result["preferred"][
                    "fault_localization_exact_rate"
                ],
                "false_positive_rate": result["preferred"][
                    "false_positive_rate"
                ],
                "false_clear_rate": result["preferred"]["false_clear_rate"],
                "paired_exact_delta_vs_handwritten": result[
                    "paired_preferred_minus_baseline"
                ]["fixed_handwritten_probes"]["exact_accuracy_delta"],
                "paired_exact_delta_vs_magnitude_only": result[
                    "paired_preferred_minus_baseline"
                ]["magnitude_only_same_probes"]["exact_accuracy_delta"],
                "heldout_minimum_separation": result["heldout_observability"][
                    "minimum_whitened_pairwise_separation"
                ],
            }
            for result in rows
        ]
    return grids


def _budget_curve_summary(
    scenario_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    base = next(
        result for result in scenario_results if result["scenario"]["scenario_id"] == "base"
    )
    rows = [base]
    rows.extend(
        result
        for result in scenario_results
        if result["scenario"]["sweep_axis"] == "probe_budget"
    )
    unique = {
        float(result["scenario"]["probe_budget"]): result for result in rows
    }
    ordered = [unique[budget] for budget in sorted(unique)]
    budgets = [float(item["scenario"]["probe_budget"]) for item in ordered]

    def normalized_auc(values: Sequence[float]) -> float:
        if len(values) < 2 or budgets[-1] == budgets[0]:
            return float(values[0]) if values else 0.0
        area = sum(
            (budgets[index + 1] - budgets[index])
            * (values[index + 1] + values[index])
            / 2.0
            for index in range(len(values) - 1)
        )
        return float(area / (budgets[-1] - budgets[0]))

    preferred = [
        float(item["preferred"]["exact_localization_rate"]) for item in ordered
    ]
    random_mean = [
        float(
            item["random_cost_matched"]["aggregate_metrics"][
                "exact_localization_rate"
            ]["mean"]
        )
        for item in ordered
    ]
    return {
        "budget_values": budgets,
        "preferred_exact_localization": preferred,
        "random_cost_matched_mean_exact_localization": random_mean,
        "preferred_normalized_budget_auc": normalized_auc(preferred),
        "random_normalized_budget_auc": normalized_auc(random_mean),
        "auc_delta_preferred_minus_random": normalized_auc(preferred)
        - normalized_auc(random_mean),
        "interpretation": (
            "descriptive held-out budget curve; every point was fitted on the "
            "same development library before evaluation"
        ),
    }


def run_observability_benchmark(
    config: ObservabilityBenchmarkConfig | None = None,
) -> dict[str, Any]:
    """Run the deterministic development/held-out observability experiment."""

    config = config or ObservabilityBenchmarkConfig()
    catalog = build_probe_catalog(config)
    development_families = tuple(
        build_network_family(seed, split="development")
        for seed in config.development_family_seeds
    )
    evaluation_families = tuple(
        build_network_family(seed, split="evaluation")
        for seed in config.evaluation_family_seeds
    )
    template_library = build_frozen_template_library(
        config, catalog, development_families
    )
    design_budgets = {config.base_probe_budget}
    if config.include_robustness_sweeps:
        design_budgets.update(config.probe_budget_sweep)
    frozen_designs: dict[
        float, tuple[MethodPlan, dict[str, Any], tuple[MethodPlan, ...]]
    ] = {}
    for budget in sorted(design_budgets):
        preferred, certificate_audit = _compile_observability_plan(
            config, catalog, template_library, float(budget)
        )
        preferred, open_set_calibration = _calibrate_open_set_gate(
            config, catalog, template_library, preferred
        )
        certificate_audit = {
            **certificate_audit,
            "frozen_design_budget": float(budget),
            "open_set_calibration": open_set_calibration,
        }
        baselines = _baseline_plans(
            config,
            catalog,
            preferred,
            template_library,
            float(budget),
        )
        frozen_designs[float(budget)] = (
            preferred,
            certificate_audit,
            baselines,
        )

    scenario_results: list[dict[str, Any]] = []
    for scenario in build_scenarios(config):
        design_budget = (
            scenario.probe_budget
            if scenario.sweep_axis == "probe_budget"
            else config.base_probe_budget
        )
        preferred, certificate_audit, baselines = frozen_designs[
            float(design_budget)
        ]
        result = _run_scenario(
            config,
            catalog,
            evaluation_families,
            scenario,
            template_library,
            preferred,
            certificate_audit,
            baselines,
        )
        scenario_results.append(result)

    split_manifest = {
        "development": [
            {
                "family_id": family.family_id,
                "seed": family.seed,
                "parameter_sha256": sha256_json(asdict(family)),
            }
            for family in development_families
        ],
        "heldout_evaluation": [
            {
                "family_id": family.family_id,
                "seed": family.seed,
                "parameter_sha256": sha256_json(asdict(family)),
            }
            for family in evaluation_families
        ],
        "split_disjoint": True,
        "heldout_from_probe_design": True,
        "blind_or_private_split": False,
    }
    body = {
        "schema": OBSERVABILITY_RESULT_SCHEMA,
        "benchmark": config.public_identity(),
        "evidence_class": "synthetic_evaluator_controlled",
        "split_manifest": split_manifest,
        "fault_library": {
            "single_faults": list(FAULT_TYPES),
            "simultaneous_fault_pairs": [list(pair) for pair in SIMULTANEOUS_FAULT_PAIRS],
            "semantic_fault_source": "evaluator_owned_transformations",
        },
        "probe_catalog": {
            "probe_count": len(catalog),
            "total_abstract_cost": float(sum(probe.cost for probe in catalog)),
            "catalog_sha256": sha256_json([asdict(probe) for probe in catalog]),
        },
        "frozen_design_protocol": {
            "template_library_sha256": template_library.artifact_sha256,
            "template_estimator": "complex_centroid_plus_full_between_family_covariance",
            "template_fault_magnitude": config.base_fault_magnitude,
            "candidate_library_contains_all_declared_single_and_pair_faults": True,
            "candidate_library_is_never_conditioned_on_injected_truth": True,
            "base_plan_reused_for_noise_fault_discretization_and_multifault": True,
            "budget_curve_plans_fit_once_on_same_development_library": True,
            "physical_probe_response_dimension_in_design": 1,
            "physical_probe_response_dimension_in_deployment": 1,
            "open_set_controls_excluded_from_gate_calibration": True,
            "common_random_numbers_across_robustness_conditions": True,
        },
        "scenario_results": scenario_results,
        "primary_metrics": next(
            result["headline_metrics"]
            for result in scenario_results
            if result["scenario"]["scenario_id"] == "base"
        ),
        "robustness_grids": _robustness_grids(scenario_results),
        "budget_curve": _budget_curve_summary(scenario_results),
        "source_manifest": _benchmark_source_manifest(),
        "evaluator_artifacts": {
            "observability_certificates_by_budget": {
                str(budget): design[0].compiler_report
                for budget, design in sorted(frozen_designs.items())
            },
        },
        "claims_and_limitations": {
            "native_solver_evidence": False,
            "hardware_measurement_evidence": False,
            "continuum_maxwell_correctness_claimed": False,
            "wall_clock_or_compute_speedup_claimed": False,
            "abstract_probe_cost_only": True,
            "fixed_heldout_but_not_private": True,
            "certificate_minimum_cost_scope": "prefiltered_candidate_pool_only",
            "cross_probe_correlated_uncertainty_used_for_heldout_scoring": True,
            "cross_probe_correlated_uncertainty_in_certificate": False,
            "probe_selection_novelty_claimed": False,
            "reason_selection_novelty_not_claimed": (
                "descriptive paired results against fixed and random baselines are "
                "reported without treating this evaluator-authored study as proof "
                "of algorithmic novelty"
            ),
            "closed_set_only": False,
            "unknown_control_rejection_scored": True,
            "multi_fault_localization_certified": False,
            "benchmark_attestation_security": (
                "reproducibility and integrity under the configured evaluator "
                "key; not independent third-party authentication"
            ),
            "valid_claim": (
                "paired semantic-fault detection/localization on deterministic "
                "synthetic passive reciprocal network-surrogate cases"
            ),
        },
    }
    attestation = {
        "schema": OBSERVABILITY_RESULT_ATTESTATION_SCHEMA,
        "algorithm": "hmac-sha256",
        "evaluator_key_id": config.evaluator_key_id,
        "body_sha256": sha256_json(body),
        "signature": hmac.new(
            config.evaluator_signing_key,
            canonical_json_bytes(body),
            hashlib.sha256,
        ).hexdigest(),
        "security_scope": (
            "configured-key reproducibility/integrity; not independent authentication"
        ),
    }
    semantic = {**body, "benchmark_attestation": attestation}
    return {**semantic, "result_sha256": sha256_json(semantic)}


def replay_observability_benchmark_report(
    report: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
    verify_source_manifest: bool = False,
) -> dict[str, Any]:
    """Verify the full result envelope and optionally bind it to local sources."""

    if not isinstance(report, Mapping):
        raise ValueError("benchmark report must be a mapping")
    semantic = {key: value for key, value in report.items() if key != "result_sha256"}
    if report.get("result_sha256") != sha256_json(semantic):
        raise ValueError("benchmark result SHA-256 mismatch")
    attestation = semantic.get("benchmark_attestation")
    if not isinstance(attestation, Mapping):
        raise ValueError("benchmark attestation is missing")
    if attestation.get("schema") != OBSERVABILITY_RESULT_ATTESTATION_SCHEMA:
        raise ValueError("benchmark attestation schema is invalid")
    if attestation.get("algorithm") != "hmac-sha256":
        raise ValueError("benchmark attestation algorithm is invalid")
    key_id = str(attestation.get("evaluator_key_id", ""))
    if key_id not in trusted_evaluator_keys:
        raise ValueError("benchmark evaluator key is not trusted")
    body = {
        key: value for key, value in semantic.items() if key != "benchmark_attestation"
    }
    if attestation.get("body_sha256") != sha256_json(body):
        raise ValueError("benchmark attested body SHA-256 mismatch")
    expected_signature = hmac.new(
        trusted_evaluator_keys[key_id],
        canonical_json_bytes(body),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(
        str(attestation.get("signature", "")), expected_signature
    ):
        raise ValueError("benchmark attestation signature mismatch")
    source_valid = None
    if verify_source_manifest:
        current_manifest = _benchmark_source_manifest()
        source_valid = canonical_json_bytes(current_manifest) == canonical_json_bytes(
            body.get("source_manifest")
        )
        if not source_valid:
            raise ValueError("benchmark source manifest mismatch")
    return {
        "valid": True,
        "result_sha256": report["result_sha256"],
        "body_sha256": attestation["body_sha256"],
        "evaluator_key_id": key_id,
        "source_manifest_verified": source_valid,
    }


def write_observability_benchmark_report(
    output_path: str | Path,
    config: ObservabilityBenchmarkConfig | None = None,
) -> dict[str, Any]:
    """Write a create-only YAML report and return its object."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current observability report requires a YAML path')
    if path.exists():
        raise FileExistsError(path)
    report = run_observability_benchmark(config)
    yaml_io.write_yaml(path, _canonicalize(report), sort_keys=True, max_bytes=64*1024*1024)
    return report
