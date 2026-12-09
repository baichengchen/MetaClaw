"""Deterministic Maxwell-inspired fixtures for protocol calibration.

These cases exercise the complete experiment machinery but are deliberately
marked ``synthetic_fixture``.  They are not a substitute for native FEM/FDTD
measurements and can never authorize a publishable performance claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .core import CandidateField, MaxwellLinearProblem, sha256_array, identity_yaml


FIXTURE_CAMPAIGN_SCHEMA = "metaclaw.maxwell-fixture-campaign/2.0"

FAMILIES = (
    "waveguide",
    "resonant_cavity",
    "antenna_radiation",
    "dielectric_scattering",
    "lossy_dispersive",
)

CANDIDATE_SOURCES = (
    "coarse_native_proxy",
    "parameter_interpolation",
    "reduced_order_model",
    "neural_surrogate_proxy",
    "analytic_diagonal_approximation",
    "adversarial_hallucination",
)


@dataclass(frozen=True)
class ExperimentCase:
    problem: MaxwellLinearProblem
    reference_field: np.ndarray
    candidates: tuple[CandidateField, ...]
    reference_metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        reference = np.asarray(self.reference_field, dtype=np.complex128)
        if reference.shape != (self.problem.dimension,):
            raise ValueError("reference_field dimension mismatch")
        if not np.all(np.isfinite(reference.real)) or not np.all(np.isfinite(reference.imag)):
            raise ValueError("reference_field contains non-finite values")
        if not self.candidates:
            raise ValueError("each experiment case requires candidates")
        ids = [item.candidate_id for item in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate ids must be unique within a case")
        object.__setattr__(self, "reference_field", np.ascontiguousarray(reference))
        object.__setattr__(self, "reference_metadata", dict(self.reference_metadata))

    def public_identity(self) -> dict[str, Any]:
        return {
            "problem": self.problem.public_identity(),
            "candidates": [candidate.identity() for candidate in self.candidates],
        }

    @property
    def public_case_sha256(self) -> str:
        return identity_yaml(self.public_identity())

    def identity(self) -> dict[str, Any]:
        return {
            **self.public_identity(),
            "reference_field_sha256": sha256_array(self.reference_field),
            "reference_metadata": dict(self.reference_metadata),
        }

    @property
    def case_sha256(self) -> str:
        return identity_yaml(self.identity())


def _orthonormal_cosine_basis(size: int) -> np.ndarray:
    indices = np.arange(size, dtype=float)
    basis = np.empty((size, size), dtype=float)
    basis[:, 0] = 1.0 / np.sqrt(size)
    for column in range(1, size):
        basis[:, column] = np.sqrt(2.0 / size) * np.cos(
            np.pi * (indices + 0.5) * column / size
        )
    return basis


def _family_spectrum(family: str, size: int, variant: int) -> tuple[np.ndarray, np.ndarray]:
    axis = np.linspace(0.0, 1.0, size)
    jitter = 1.0 + 0.015 * ((variant % 7) - 3)
    if family == "waveguide":
        real = jitter * (1.0 + 18.0 * axis**2)
        loss = 0.08 + 0.03 * axis
    elif family == "resonant_cavity":
        real = jitter * (0.015 + 22.0 * axis**2)
        real[variant % min(size, 8)] = 0.0025 + 0.0002 * (variant % 5)
        loss = 0.0015 + 0.001 * axis
    elif family == "antenna_radiation":
        real = jitter * (0.35 + 25.0 * axis**1.5)
        loss = 0.04 + 0.18 * axis
    elif family == "dielectric_scattering":
        real = jitter * (0.12 + 32.0 * axis**2)
        loss = 0.015 + 0.055 * (1.0 - axis)
    elif family == "lossy_dispersive":
        pole = 1.0 / (1.0 + ((axis - 0.55) / 0.12) ** 2)
        real = jitter * (0.6 + 14.0 * axis**2 - 0.35 * pole)
        loss = 0.18 + 0.9 * pole
    else:
        raise ValueError(f"unsupported family: {family}")
    return real, loss


def _constraint_operator(rng: np.random.Generator, size: int, count: int) -> np.ndarray:
    raw = rng.normal(size=(size, count))
    q, _ = np.linalg.qr(raw, mode="reduced")
    return np.ascontiguousarray(q.T.astype(np.complex128))


def _candidate_basis(cosine: np.ndarray, variant: int) -> np.ndarray:
    columns = sorted(
        {
            1,
            2,
            3,
            4 + variant % 5,
            cosine.shape[1] // 3,
            cosine.shape[1] // 2,
            cosine.shape[1] - 3,
            cosine.shape[1] - 2,
            cosine.shape[1] - 1,
        }
    )
    columns = [index for index in columns if 0 <= index < cosine.shape[1]]
    return np.ascontiguousarray(cosine[:, columns].astype(np.complex128))


def _normalized(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("cannot normalize a zero vector")
    return vector / norm


def _candidate_fields(
    *,
    problem_id: str,
    operator: np.ndarray,
    constraint_operator: np.ndarray,
    source: np.ndarray,
    reference: np.ndarray,
    cosine: np.ndarray,
    eigenvalues: np.ndarray,
    variant: int,
    rng: np.random.Generator,
) -> tuple[CandidateField, ...]:
    reference_norm = max(float(np.linalg.norm(reference)), 1.0)
    correction_basis = _candidate_basis(cosine, variant)
    high = cosine[:, -1 - variant % 4].astype(np.complex128)
    medium = cosine[:, cosine.shape[1] // 2 + variant % 3].astype(np.complex128)
    smooth = cosine[:, 1 + variant % 5].astype(np.complex128)
    structured = _normalized(0.7 * high + 0.3j * medium)

    coarse = reference + reference_norm * (0.0015 + 0.0002 * (variant % 4)) * structured
    interpolation = reference + reference_norm * (0.003 + 0.0003 * (variant % 3)) * smooth

    keep = max(6, int(0.72 * cosine.shape[1]))
    rom_basis = cosine[:, :keep].astype(np.complex128)
    reduced = rom_basis @ (rom_basis.conj().T @ reference)

    proxy_noise = rng.normal(size=reference.shape) + 1j * rng.normal(size=reference.shape)
    proxy_noise = _normalized(proxy_noise)
    surrogate = reference + reference_norm * (0.0008 + 0.0001 * (variant % 5)) * proxy_noise

    diagonal = np.diag(operator)
    safe_diagonal = np.where(np.abs(diagonal) > 1e-12, diagonal, 1.0 + 0j)
    analytic = source / safe_diagonal

    weak_index = int(np.argmin(np.abs(eigenvalues)))
    weak_mode = cosine[:, weak_index].astype(np.complex128)
    constraint_injection = constraint_operator.conj().T @ (
        rng.normal(size=constraint_operator.shape[0])
        + 1j * rng.normal(size=constraint_operator.shape[0])
    )
    constraint_injection = _normalized(constraint_injection)
    hallucinated = (
        reference
        + 0.18 * reference_norm * weak_mode
        + 0.12 * reference_norm * constraint_injection
    )

    values = (
        ("coarse_native_proxy", coarse, correction_basis),
        ("parameter_interpolation", interpolation, correction_basis),
        ("reduced_order_model", reduced, correction_basis),
        ("neural_surrogate_proxy", surrogate, correction_basis),
        ("analytic_diagonal_approximation", analytic, correction_basis),
        ("adversarial_hallucination", hallucinated, correction_basis),
    )
    return tuple(
        CandidateField(
            candidate_id=f"{problem_id}:{source_kind}",
            source_kind=source_kind,
            field=field,
            correction_basis=basis,
            metadata={
                "fixture_only": True,
                "reference_informed_generation": True,
                "publishable_candidate_measurement": False,
            },
        )
        for source_kind, field, basis in values
    )


def build_fixture_case(
    family: str,
    variant: int,
    *,
    dimension: int = 48,
    constraint_count: int = 6,
    seed: int = 1701,
) -> ExperimentCase:
    if family not in FAMILIES:
        raise ValueError(f"unsupported family: {family}")
    if variant < 0:
        raise ValueError("variant must be non-negative")
    if dimension < 16 or constraint_count < 1 or constraint_count >= dimension:
        raise ValueError("invalid fixture dimensions")
    family_index = FAMILIES.index(family)
    rng = np.random.default_rng(seed + family_index * 100_003 + variant * 997)
    cosine = _orthonormal_cosine_basis(dimension)
    real_spectrum, loss_spectrum = _family_spectrum(family, dimension, variant)
    eigenvalues = real_spectrum + 1j * loss_spectrum
    operator = np.ascontiguousarray(
        cosine @ np.diag(eigenvalues) @ cosine.T,
        dtype=np.complex128,
    )
    constraints = _constraint_operator(rng, dimension, constraint_count)
    coefficients = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    coefficients /= np.sqrt(np.arange(1, dimension + 1))
    reference = np.ascontiguousarray(cosine @ coefficients, dtype=np.complex128)
    source = operator @ reference
    constraint_target = constraints @ reference
    projection_weights = 1.0 + 0.35 * (
        1.0 + np.sin(np.linspace(0.0, 2.0 * np.pi, dimension, endpoint=False))
    )
    label_classes = (
        "gauss_electric",
        "charge_continuity",
        "boundary_condition",
        "material_interface",
    )
    constraint_labels = tuple(
        f"{label_classes[index % len(label_classes)]}:{index}"
        for index in range(constraint_count)
    )
    qoi_vector = _normalized(
        0.65 * cosine[:, variant % min(dimension, 8)]
        + 0.35 * cosine[:, -1 - variant % 5]
    ).astype(np.complex128)
    qoi_value = complex(np.vdot(qoi_vector, reference))
    qoi_scale = max(abs(qoi_value), 0.1 * float(np.linalg.norm(reference)), 1e-8)
    sigma_min = float(np.min(np.abs(eigenvalues)))
    problem_id = f"MCX-{family}-{variant + 1:03d}"
    problem = MaxwellLinearProblem(
        problem_id=problem_id,
        family=family,
        operator=operator,
        constraint_operator=constraints,
        source=source,
        constraint_target=constraint_target,
        projection_weight_diagonal=projection_weights,
        qoi_vector=qoi_vector,
        qoi_scale=qoi_scale,
        stability_lower_bound=0.98 * sigma_min,
        constraint_labels=constraint_labels,
        expected_reciprocal=True,
        expected_passive=True,
        discretization={
            "kind": "maxwell_inspired_spectral_fixture",
            "dimension": dimension,
            "constraint_count": constraint_count,
            "frequency_variant": variant,
        },
        evidence_class="synthetic_fixture",
        metadata={
            "fixture_generator": FIXTURE_CAMPAIGN_SCHEMA,
            "continuum_maxwell_model": False,
            "native_solver_execution": False,
            "publication_measurement_eligible": False,
        },
    )
    candidates = _candidate_fields(
        problem_id=problem_id,
        operator=operator,
        constraint_operator=constraints,
        source=source,
        reference=reference,
        cosine=cosine,
        eigenvalues=eigenvalues,
        variant=variant,
        rng=rng,
    )
    return ExperimentCase(
        problem=problem,
        reference_field=reference,
        candidates=candidates,
        reference_metadata={
            "kind": "constructed_exact_fixture_field",
            "native_solver": False,
            "measurement_eligible": False,
            "smallest_actual_singular_value": sigma_min,
            "declared_bound_is_valid": problem.stability_lower_bound <= sigma_min,
        },
    )


def build_fixture_campaign(
    *,
    cases_per_family: int = 4,
    dimension: int = 48,
    constraint_count: int = 6,
    seed: int = 1701,
) -> tuple[ExperimentCase, ...]:
    if cases_per_family < 1:
        raise ValueError("cases_per_family must be positive")
    cases = tuple(
        build_fixture_case(
            family,
            variant,
            dimension=dimension,
            constraint_count=constraint_count,
            seed=seed,
        )
        for family in FAMILIES
        for variant in range(cases_per_family)
    )
    if len({case.problem.problem_id for case in cases}) != len(cases):
        raise AssertionError("fixture problem ids are not unique")
    return cases


def fixture_campaign_identity(cases: Sequence[ExperimentCase]) -> dict[str, Any]:
    ordered = sorted(cases, key=lambda case: case.problem.problem_id)
    return {
        "schema": FIXTURE_CAMPAIGN_SCHEMA,
        "case_count": len(ordered),
        "families": sorted({case.problem.family for case in ordered}),
        "candidate_sources": sorted(
            {candidate.source_kind for case in ordered for candidate in case.candidates}
        ),
        "case_sha256_by_id": {
            case.problem.problem_id: case.case_sha256 for case in ordered
        },
    }
