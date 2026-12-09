"""Representation-aware correction and goal-oriented Maxwell certification.

This module accepts a field produced in one numerical representation, transfers
it into the declared target discretization, restores target constraints, applies
an optional low-rank residual correction, and certifies a declared linear QoI.

The certificate is deliberately narrow.  It covers the finite-dimensional
target operator plus an evaluator-reviewed transfer-error bound.  It does not
turn a discretization into a proof of continuum Maxwell correctness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import math
import platform
import sys
from typing import Any, Mapping

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

from .core import (
    MaxwellLinearProblem,
    canonical_yaml_bytes,
    project_constraints,
    reduced_residual_correction,
    sha256_array,
    identity_yaml,
)


TRANSFER_SCHEMA = "metaclaw.maxwell-compatible-transfer/2.0"
TRANSFER_BOUND_SCHEMA = "metaclaw.maxwell-transfer-bound/2.0"
DUAL_EVIDENCE_SCHEMA = "metaclaw.maxwell-dual-evidence/2.0"
RACC_POLICY_SCHEMA = "metaclaw.maxwell-racc-policy/2.0"
RACC_REPORT_SCHEMA = "metaclaw.maxwell-racc-report/2.0"
RACC_ATTESTATION_SCHEMA = "metaclaw.maxwell-racc-evaluator-attestation/2.0"


def _finite_vector(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.complex128)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array.real)) or not np.all(np.isfinite(array.imag)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(array)


def _finite_matrix(value: Any, *, name: str):
    if sparse.issparse(value):
        matrix = sparse.csr_matrix(value, dtype=np.complex128)
        if matrix.ndim != 2:
            raise ValueError(f"{name} must be two-dimensional")
        if not np.all(np.isfinite(matrix.data.real)) or not np.all(
            np.isfinite(matrix.data.imag)
        ):
            raise ValueError(f"{name} contains non-finite values")
        matrix.sort_indices()
        return matrix
    array = np.asarray(value, dtype=np.complex128)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(array.real)) or not np.all(np.isfinite(array.imag)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(array)


def _relative_norm(value: Any, scale: Any) -> float:
    numerator = float(sparse_linalg.norm(value) if sparse.issparse(value) else np.linalg.norm(value))
    denominator_value = (
        sparse_linalg.norm(scale) if sparse.issparse(scale) else np.linalg.norm(scale)
    )
    denominator = max(float(denominator_value), np.finfo(float).tiny)
    return numerator / denominator


def _symmetric_relative_error(left: Any, right: Any) -> float:
    """Scale-invariant normwise relative difference."""

    difference = left - right
    numerator = float(
        sparse_linalg.norm(difference)
        if sparse.issparse(difference)
        else np.linalg.norm(difference)
    )
    left_norm = float(
        sparse_linalg.norm(left) if sparse.issparse(left) else np.linalg.norm(left)
    )
    right_norm = float(
        sparse_linalg.norm(right) if sparse.issparse(right) else np.linalg.norm(right)
    )
    return numerator / max(left_norm, right_norm, np.finfo(float).tiny)


def _componentwise_relative_error(left: Any, right: Any) -> float:
    """Maximum symmetric per-row error, invariant to constraint row scaling."""

    lhs = np.asarray(left, dtype=np.complex128).reshape(-1)
    rhs = np.asarray(right, dtype=np.complex128).reshape(-1)
    if lhs.shape != rhs.shape:
        raise ValueError("relative-error operands have different shapes")
    denominator = np.maximum.reduce(
        [np.abs(lhs), np.abs(rhs), np.full(lhs.shape, np.finfo(float).tiny)]
    )
    return float(np.max(np.abs(lhs - rhs) / denominator, initial=0.0))


def _rowwise_operator_relative_error(left: Any, right: Any) -> float:
    lhs = sparse.csr_matrix(left) if sparse.issparse(left) else np.asarray(left)
    rhs = sparse.csr_matrix(right) if sparse.issparse(right) else np.asarray(right)
    if lhs.shape != rhs.shape or len(lhs.shape) != 2:
        raise ValueError("operator compatibility operands have different shapes")
    errors: list[float] = []
    for row_index in range(lhs.shape[0]):
        lhs_row = lhs.getrow(row_index) if sparse.issparse(lhs) else lhs[row_index]
        rhs_row = rhs.getrow(row_index) if sparse.issparse(rhs) else rhs[row_index]
        errors.append(_symmetric_relative_error(lhs_row, rhs_row))
    return max(errors, default=0.0)


def _constraint_relative_error(operator: Any, field: np.ndarray, target: Any) -> float:
    matrix = sparse.csr_matrix(operator) if sparse.issparse(operator) else np.asarray(operator)
    expected = np.asarray(target, dtype=np.complex128).reshape(-1)
    observed = np.asarray(operator @ field, dtype=np.complex128).reshape(-1)
    field_norm = float(np.linalg.norm(field))
    if observed.shape != expected.shape or matrix.shape[0] != observed.shape[0]:
        raise ValueError("constraint residual dimensions do not match")
    errors: list[float] = []
    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index) if sparse.issparse(matrix) else matrix[row_index]
        row_norm = float(
            sparse_linalg.norm(row) if sparse.issparse(row) else np.linalg.norm(row)
        )
        scale = max(
            row_norm * field_norm,
            abs(expected[row_index]),
            np.finfo(float).tiny,
        )
        errors.append(float(abs(observed[row_index] - expected[row_index]) / scale))
    return max(errors, default=0.0)


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _deterministic_diagnostics(value: Mapping[str, Any]) -> dict[str, Any]:
    """Remove wall-clock observations from proof semantics."""

    return {
        key: nested
        for key, nested in value.items()
        if key not in {"elapsed_seconds", "wall_seconds"}
    }


@dataclass(frozen=True)
class CompatibleTransfer:
    """A discrete transfer and its commuting-constraint declaration.

    ``target_constraint @ transfer == constraint_map @ source_constraint`` is
    checked directly.  This prevents a field transfer from silently changing
    the discrete divergence/boundary constraint represented by either space.
    """

    transfer_id: str
    source_representation_sha256: str
    target_problem_sha256: str
    operator: Any
    source_constraint_operator: Any
    constraint_map: Any
    source_constraint_target: np.ndarray
    method: str
    implementation_sha256: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.transfer_id or not self.method:
            raise ValueError("transfer_id and method are required")
        for label, value in (
            ("source_representation_sha256", self.source_representation_sha256),
            ("target_problem_sha256", self.target_problem_sha256),
            ("implementation_sha256", self.implementation_sha256),
        ):
            if not _valid_sha256(value):
                raise ValueError(f"{label} must be a lowercase SHA-256")
        operator = _finite_matrix(self.operator, name="operator")
        source_constraints = _finite_matrix(
            self.source_constraint_operator,
            name="source_constraint_operator",
        )
        constraint_map = _finite_matrix(self.constraint_map, name="constraint_map")
        source_target = _finite_vector(
            self.source_constraint_target,
            name="source_constraint_target",
        )
        if operator.shape[1] != source_constraints.shape[1]:
            raise ValueError("source dimension mismatch")
        if source_target.shape != (source_constraints.shape[0],):
            raise ValueError("source constraint target mismatch")
        if constraint_map.shape[1] != source_constraints.shape[0]:
            raise ValueError("constraint map source dimension mismatch")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "source_constraint_operator", source_constraints)
        object.__setattr__(self, "constraint_map", constraint_map)
        object.__setattr__(self, "source_constraint_target", source_target)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def identity(self) -> dict[str, Any]:
        body = {
            "schema": TRANSFER_SCHEMA,
            "transfer_id": self.transfer_id,
            "source_representation_sha256": self.source_representation_sha256,
            "target_problem_sha256": self.target_problem_sha256,
            "operator_sha256": sha256_array(self.operator),
            "source_constraint_operator_sha256": sha256_array(
                self.source_constraint_operator
            ),
            "constraint_map_sha256": sha256_array(self.constraint_map),
            "source_constraint_target_sha256": sha256_array(
                self.source_constraint_target
            ),
            "source_dimension": int(self.operator.shape[1]),
            "target_dimension": int(self.operator.shape[0]),
            "method": self.method,
            "implementation_sha256": self.implementation_sha256,
            "metadata": dict(self.metadata),
        }
        return {**body, "transfer_sha256": identity_yaml(body)}


@dataclass(frozen=True)
class TransferBoundEvidence:
    """Evaluator-reviewed upper bound for representation-transfer QoI error."""

    transfer_sha256: str
    target_problem_sha256: str
    qoi_absolute_error_upper_bound: float
    derivation: str
    evidence_class: str
    evidence_artifact_sha256: str

    def __post_init__(self) -> None:
        if not _valid_sha256(self.transfer_sha256):
            raise ValueError("transfer_sha256 must be a lowercase SHA-256")
        if not _valid_sha256(self.target_problem_sha256):
            raise ValueError("target_problem_sha256 must be a lowercase SHA-256")
        if not _valid_sha256(self.evidence_artifact_sha256):
            raise ValueError("evidence_artifact_sha256 must be a lowercase SHA-256")
        if (
            not math.isfinite(self.qoi_absolute_error_upper_bound)
            or self.qoi_absolute_error_upper_bound < 0
        ):
            raise ValueError("transfer error bound must be finite and non-negative")
        if not self.derivation:
            raise ValueError("a transfer-bound derivation is required")
        if self.evidence_class not in {
            "evaluator_reviewed",
            "external_native",
            "synthetic_fixture",
        }:
            raise ValueError("unsupported transfer evidence class")

    def identity(self) -> dict[str, Any]:
        body = {
            "schema": TRANSFER_BOUND_SCHEMA,
            "transfer_sha256": self.transfer_sha256,
            "target_problem_sha256": self.target_problem_sha256,
            "qoi_absolute_error_upper_bound": self.qoi_absolute_error_upper_bound,
            "derivation": self.derivation,
            "evidence_class": self.evidence_class,
            "evidence_artifact_sha256": self.evidence_artifact_sha256,
        }
        return {**body, "bound_evidence_sha256": identity_yaml(body)}


@dataclass(frozen=True)
class DualEvidence:
    """A reusable approximate adjoint with a replayable residual."""

    target_problem_sha256: str
    dual_field: np.ndarray
    construction: str
    implementation_sha256: str
    evidence_class: str = "evaluator_reviewed"

    def __post_init__(self) -> None:
        if not _valid_sha256(self.target_problem_sha256):
            raise ValueError("target_problem_sha256 must be a lowercase SHA-256")
        if not _valid_sha256(self.implementation_sha256):
            raise ValueError("implementation_sha256 must be a lowercase SHA-256")
        if not self.construction:
            raise ValueError("dual construction is required")
        if self.evidence_class not in {
            "evaluator_reviewed",
            "external_native",
            "synthetic_fixture",
        }:
            raise ValueError("unsupported dual evidence class")
        object.__setattr__(
            self,
            "dual_field",
            _finite_vector(self.dual_field, name="dual_field"),
        )

    def identity(self) -> dict[str, Any]:
        body = {
            "schema": DUAL_EVIDENCE_SCHEMA,
            "target_problem_sha256": self.target_problem_sha256,
            "dual_field_sha256": sha256_array(self.dual_field),
            "construction": self.construction,
            "implementation_sha256": self.implementation_sha256,
            "evidence_class": self.evidence_class,
        }
        return {**body, "dual_evidence_sha256": identity_yaml(body)}


@dataclass(frozen=True)
class RACCPolicy:
    qoi_relative_tolerance: float = 0.01
    constraint_relative_tolerance: float = 1e-10
    compatibility_relative_tolerance: float = 1e-12
    stability_safety_factor: float = 0.9
    reciprocity_relative_tolerance: float = 1e-10
    passivity_absolute_tolerance: float = 1e-10
    require_invariants: bool = True

    def __post_init__(self) -> None:
        for label, value in (
            ("qoi_relative_tolerance", self.qoi_relative_tolerance),
            ("constraint_relative_tolerance", self.constraint_relative_tolerance),
            ("compatibility_relative_tolerance", self.compatibility_relative_tolerance),
            ("reciprocity_relative_tolerance", self.reciprocity_relative_tolerance),
            ("passivity_absolute_tolerance", self.passivity_absolute_tolerance),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and non-negative")
        if not 0 < self.stability_safety_factor <= 1:
            raise ValueError("stability_safety_factor must be in (0, 1]")

    def identity(self) -> dict[str, Any]:
        return {
            "schema": RACC_POLICY_SCHEMA,
            "qoi_relative_tolerance": self.qoi_relative_tolerance,
            "constraint_relative_tolerance": self.constraint_relative_tolerance,
            "compatibility_relative_tolerance": self.compatibility_relative_tolerance,
            "stability_safety_factor": self.stability_safety_factor,
            "reciprocity_relative_tolerance": self.reciprocity_relative_tolerance,
            "passivity_absolute_tolerance": self.passivity_absolute_tolerance,
            "require_invariants": self.require_invariants,
        }


def _compatibility_diagnostics(
    problem: MaxwellLinearProblem,
    transfer: CompatibleTransfer,
    policy: RACCPolicy,
) -> dict[str, Any]:
    if transfer.target_problem_sha256 != problem.problem_sha256:
        raise ValueError("transfer is not bound to the target problem")
    if transfer.operator.shape[0] != problem.dimension:
        raise ValueError("transfer target dimension mismatch")
    if transfer.constraint_map.shape[0] != problem.constraint_operator.shape[0]:
        raise ValueError("constraint map target dimension mismatch")
    lhs = problem.constraint_operator @ transfer.operator
    rhs = transfer.constraint_map @ transfer.source_constraint_operator
    operator_error = _rowwise_operator_relative_error(lhs, rhs)
    mapped_target = transfer.constraint_map @ transfer.source_constraint_target
    target_error = _componentwise_relative_error(
        problem.constraint_target,
        mapped_target,
    )
    return {
        "commuting_operator_relative_error": operator_error,
        "constraint_target_relative_error": target_error,
        "tolerance": policy.compatibility_relative_tolerance,
        "compatible": bool(
            operator_error <= policy.compatibility_relative_tolerance
            and target_error <= policy.compatibility_relative_tolerance
        ),
    }


def _goal_oriented_certificate(
    problem: MaxwellLinearProblem,
    field: np.ndarray,
    dual: DualEvidence,
    transfer_bound: TransferBoundEvidence,
    policy: RACCPolicy,
) -> dict[str, Any]:
    if dual.target_problem_sha256 != problem.problem_sha256:
        raise ValueError("dual evidence is not bound to target problem")
    if transfer_bound.target_problem_sha256 != problem.problem_sha256:
        raise ValueError("transfer bound is not bound to target problem")
    constraint_count = int(problem.constraint_operator.shape[0])
    augmented_dimension = problem.dimension + constraint_count
    if dual.dual_field.shape != (augmented_dimension,):
        raise ValueError(
            "dual field must match the target KKT system dimension"
        )
    use_sparse = sparse.issparse(problem.operator) or sparse.issparse(
        problem.constraint_operator
    )
    if use_sparse:
        a = sparse.csr_matrix(problem.operator, dtype=np.complex128)
        bmat = sparse.csr_matrix(
            problem.constraint_operator, dtype=np.complex128
        )
        kkt = sparse.bmat(
            [
                [a, bmat.conj().T],
                [
                    bmat,
                    sparse.csr_matrix(
                        (constraint_count, constraint_count),
                        dtype=np.complex128,
                    ),
                ],
            ],
            format="csr",
        )
    else:
        a = np.asarray(problem.operator)
        bmat = np.asarray(problem.constraint_operator)
        kkt = np.block(
            [
                [a, bmat.conj().T],
                [
                    bmat,
                    np.zeros(
                        (constraint_count, constraint_count),
                        dtype=np.complex128,
                    ),
                ],
            ]
        )
    equilibrium_target = problem.source - problem.operator @ field
    if use_sparse:
        multiplier = sparse_linalg.lsmr(
            bmat.conj().T,
            equilibrium_target,
            atol=1e-12,
            btol=1e-12,
            maxiter=max(100, 4 * constraint_count),
        )[0]
    else:
        multiplier, _, _, _ = np.linalg.lstsq(
            bmat.conj().T,
            equilibrium_target,
            rcond=None,
        )
    augmented_field = np.concatenate([field, multiplier])
    augmented_rhs = np.concatenate(
        [problem.source, problem.constraint_target]
    )
    residual = augmented_rhs - kkt @ augmented_field
    augmented_qoi = np.concatenate(
        [problem.qoi_vector, np.zeros(constraint_count, dtype=np.complex128)]
    )
    dual_residual = augmented_qoi - kkt.conj().T @ dual.dual_field
    beta = problem.metadata.get("kkt_stability_lower_bound")
    if not isinstance(beta, (int, float)) or not math.isfinite(float(beta)) or beta <= 0:
        return {
            "supported": False,
            "failure_reason": "kkt_stability_lower_bound_missing",
            "qoi_relative_error_upper_bound": None,
        }
    beta_used = float(beta) * policy.stability_safety_factor
    weighted_residual = abs(np.vdot(dual.dual_field, residual))
    dual_remainder = float(
        np.linalg.norm(dual_residual) * np.linalg.norm(residual) / beta_used
    )
    transfer_error = transfer_bound.qoi_absolute_error_upper_bound
    absolute_bound = float(weighted_residual + dual_remainder + transfer_error)
    relative_bound = absolute_bound / problem.qoi_scale
    return {
        "supported": bool(math.isfinite(relative_bound)),
        "failure_reason": None if math.isfinite(relative_bound) else "non_finite_bound",
        "kkt_residual_norm": float(np.linalg.norm(residual)),
        "equilibrium_multiplier_norm": float(np.linalg.norm(multiplier)),
        "dual_residual_norm": float(np.linalg.norm(dual_residual)),
        "dual_weighted_residual": float(weighted_residual),
        "dual_remainder_upper_bound": dual_remainder,
        "transfer_qoi_error_upper_bound": transfer_error,
        "qoi_absolute_error_upper_bound": absolute_bound,
        "qoi_relative_error_upper_bound": relative_bound,
        "qoi_relative_tolerance": policy.qoi_relative_tolerance,
        "qoi_bound_passed": bool(relative_bound <= policy.qoi_relative_tolerance),
        "stability_lower_bound_used": beta_used,
        "guarantee_scope": "declared_target_discrete_kkt_model_plus_reviewed_transfer_bound",
    }


def _physics_invariants(
    problem: MaxwellLinearProblem,
    field: np.ndarray,
    policy: RACCPolicy,
) -> dict[str, Any]:
    operator = problem.operator
    reciprocity_error = _symmetric_relative_error(operator, operator.T)
    dissipated = float(
        problem.passive_quadratic_form_sign
        * np.imag(np.vdot(field, operator @ field))
    )
    finite = bool(
        np.all(np.isfinite(field.real)) and np.all(np.isfinite(field.imag))
    )
    reciprocity_passed = bool(
        not problem.expected_reciprocal
        or reciprocity_error <= policy.reciprocity_relative_tolerance
    )
    passivity_passed = bool(
        not problem.expected_passive
        or dissipated >= -policy.passivity_absolute_tolerance
    )
    return {
        "finite_field": finite,
        "reciprocity_relative_error": reciprocity_error,
        "reciprocity_passed": reciprocity_passed,
        "dissipated_power_proxy": dissipated,
        "passivity_passed": passivity_passed,
        "phasor_convention": problem.phasor_convention,
        "all_passed": bool(finite and reciprocity_passed and passivity_passed),
        "scope": "declared_discrete_operator_only",
    }


def run_representation_aware_correction(
    problem: MaxwellLinearProblem,
    source_field: np.ndarray,
    transfer: CompatibleTransfer,
    transfer_bound: TransferBoundEvidence,
    dual: DualEvidence,
    policy: RACCPolicy,
    *,
    correction_basis: np.ndarray | None = None,
    evaluator_key_id: str | None = None,
    evaluator_signing_key: bytes | None = None,
) -> dict[str, Any]:
    """Run the ordered transfer/project/correct/certify/escalate dispatcher."""

    source = _finite_vector(source_field, name="source_field")
    if source.shape != (transfer.operator.shape[1],):
        raise ValueError("source field dimension mismatch")
    transfer_identity = transfer.identity()
    if transfer_bound.transfer_sha256 != transfer_identity["transfer_sha256"]:
        raise ValueError("transfer-bound evidence is bound to another transfer")
    compatibility = _compatibility_diagnostics(problem, transfer, policy)
    source_constraint_relative = _constraint_relative_error(
        transfer.source_constraint_operator,
        source,
        transfer.source_constraint_target,
    )
    transferred = np.ascontiguousarray(transfer.operator @ source)
    stages: list[dict[str, Any]] = [
        {
            "stage": "compatible_transfer",
            "field_sha256": sha256_array(transferred),
            "source_constraint_relative_residual": source_constraint_relative,
            "compatibility": compatibility,
        }
    ]
    terminal = "full_solve_required"
    selected_stage = None
    final_field = transferred
    certificate: dict[str, Any] = {
        "supported": False,
        "failure_reason": "transfer_incompatible",
        "qoi_relative_error_upper_bound": None,
    }

    if compatibility["compatible"]:
        candidates: list[tuple[str, np.ndarray]] = [("transferred", transferred)]
        projected = None
        try:
            projected, projection = project_constraints(problem, transferred)
        except ValueError as exc:
            candidates = []
            certificate = {
                "supported": False,
                "failure_reason": "constraint_projection_failed",
                "failure_detail": str(exc),
                "qoi_relative_error_upper_bound": None,
            }
            stages.append(
                {
                    "stage": "constraint_projection_failed",
                    "failure_reason": str(exc),
                }
            )
        else:
            stages.append(
                {
                    "stage": "constraint_projection",
                    "field_sha256": sha256_array(projected),
                    "diagnostics": _deterministic_diagnostics(projection),
                }
            )
            candidates.append(("projected", projected))
        if correction_basis is not None and projected is not None:
            try:
                corrected, correction = reduced_residual_correction(
                    problem,
                    projected,
                    correction_basis,
                )
                corrected, post_projection = project_constraints(problem, corrected)
            except ValueError as exc:
                stages.append(
                    {
                        "stage": "reduced_correction_failed",
                        "failure_reason": str(exc),
                    }
                )
            else:
                stages.append(
                    {
                        "stage": "reduced_correction",
                        "field_sha256": sha256_array(corrected),
                        "diagnostics": _deterministic_diagnostics(correction),
                        "post_projection": _deterministic_diagnostics(post_projection),
                    }
                )
                candidates.append(("corrected", corrected))

        for stage_name, candidate in candidates:
            constraint_relative = _constraint_relative_error(
                problem.constraint_operator,
                candidate,
                problem.constraint_target,
            )
            trial_certificate = _goal_oriented_certificate(
                problem,
                candidate,
                dual,
                transfer_bound,
                policy,
            )
            invariants = _physics_invariants(problem, candidate, policy)
            trial_certificate["physics_invariants"] = invariants
            stages.append(
                {
                    "stage": f"certificate:{stage_name}",
                    "field_sha256": sha256_array(candidate),
                    "constraint_relative_residual": constraint_relative,
                    "certificate": trial_certificate,
                }
            )
            certificate = trial_certificate
            final_field = candidate
            if (
                trial_certificate.get("supported") is True
                and trial_certificate.get("qoi_bound_passed") is True
                and constraint_relative <= policy.constraint_relative_tolerance
                and (
                    not policy.require_invariants
                    or invariants["all_passed"] is True
                )
            ):
                selected_stage = stage_name
                terminal = (
                    "certified_reuse"
                    if stage_name in {"transferred", "projected"}
                    else "corrected_and_certified"
                )
                break

    external_classes = {"evaluator_reviewed", "external_native"}
    native_problem_evidence = bool(
        problem.evidence_class == "external_native"
        and all(
            _valid_sha256(problem.metadata.get(key))
            for key in (
                "native_artifact_sha256",
                "stability_evidence_sha256",
                "reference_validation_sha256",
            )
        )
    )
    invariants_passed = bool(
        certificate.get("physics_invariants", {}).get("all_passed") is True
    )
    native_evidence_ready = bool(
        terminal in {"certified_reuse", "corrected_and_certified"}
        and invariants_passed
        and native_problem_evidence
        and transfer_bound.evidence_class in external_classes
        and dual.evidence_class in external_classes
    )
    evaluator_attestation_ready = bool(
        isinstance(evaluator_key_id, str)
        and evaluator_key_id
        and isinstance(evaluator_signing_key, bytes)
        and len(evaluator_signing_key) >= 32
    )
    if (evaluator_key_id is None) != (evaluator_signing_key is None):
        raise ValueError("evaluator key id and signing key must be supplied together")
    if evaluator_signing_key is not None and not evaluator_attestation_ready:
        raise ValueError("evaluator signing keys must contain at least 32 bytes")
    measurement_candidate = native_evidence_ready and evaluator_attestation_ready

    body = {
        "schema": RACC_REPORT_SCHEMA,
        "problem_id": problem.problem_id,
        "problem_sha256": problem.problem_sha256,
        "source_field_sha256": sha256_array(source),
        "transfer": transfer_identity,
        "transfer_bound": transfer_bound.identity(),
        "dual_evidence": dual.identity(),
        "policy": policy.identity(),
        "correction_basis_sha256": (
            sha256_array(np.asarray(correction_basis, dtype=np.complex128))
            if correction_basis is not None
            else None
        ),
        "terminal": terminal,
        "selected_stage": selected_stage,
        "final_field_sha256": sha256_array(final_field),
        "certificate": certificate,
        "stages": stages,
        "measurement_eligible": False,
        "measurement_eligibility_candidate": measurement_candidate,
        "measurement_eligibility_reason": (
            "trusted_replay_required"
            if measurement_candidate
            else (
                "external_evaluator_attestation_missing"
                if native_evidence_ready
                else "native_evidence_requirements_not_met"
            )
        ),
        "full_solve_requested": terminal == "full_solve_required",
        "continuum_physical_correctness_claimed": False,
        "performance_claim_authorized": False,
        "numerical_runtime": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "byteorder": sys.byteorder,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "numpy_build_sha256": identity_yaml(
                getattr(np.__config__, "CONFIG", {})
            ),
            "sparse_lsmr": {
                "atol": 1e-12,
                "btol": 1e-12,
                "maxiter_rule": "max(100,4*constraint_count)",
            },
        },
    }
    attestation = None
    if measurement_candidate:
        signing_body = {
            "schema": RACC_ATTESTATION_SCHEMA,
            "evaluator_key_id": evaluator_key_id,
            "report_body_sha256": identity_yaml(body),
        }
        attestation = {
            **signing_body,
            "hmac_sha256": hmac.new(
                evaluator_signing_key,
                canonical_yaml_bytes(signing_body),
                hashlib.sha256,
            ).hexdigest(),
        }
    attested_body = {**body, "evaluator_attestation": attestation}
    return {**attested_body, "report_sha256": identity_yaml(attested_body)}


def replay_representation_aware_report(
    report: Mapping[str, Any],
    problem: MaxwellLinearProblem,
    source_field: np.ndarray,
    transfer: CompatibleTransfer,
    transfer_bound: TransferBoundEvidence,
    dual: DualEvidence,
    policy: RACCPolicy,
    *,
    correction_basis: np.ndarray | None = None,
    trusted_evaluator_keys: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    """Semantically replay a report; hashing alone is not accepted as proof."""

    if report.get("schema") != RACC_REPORT_SCHEMA:
        raise ValueError("unsupported RACC report schema")
    evaluator_key_id = None
    evaluator_signing_key = None
    if report.get("measurement_eligibility_candidate") is True:
        attestation = report.get("evaluator_attestation")
        if not isinstance(attestation, Mapping):
            raise ValueError("measurement-eligible report lacks evaluator attestation")
        evaluator_key_id = attestation.get("evaluator_key_id")
        if not isinstance(evaluator_key_id, str) or not evaluator_key_id:
            raise ValueError("evaluator attestation key id is invalid")
        if trusted_evaluator_keys is None or evaluator_key_id not in trusted_evaluator_keys:
            raise ValueError("evaluator attestation key is not trusted")
        evaluator_signing_key = trusted_evaluator_keys[evaluator_key_id]
    expected = run_representation_aware_correction(
        problem,
        source_field,
        transfer,
        transfer_bound,
        dual,
        policy,
        correction_basis=correction_basis,
        evaluator_key_id=evaluator_key_id,
        evaluator_signing_key=evaluator_signing_key,
    )
    if canonical_yaml_bytes(dict(report)) != canonical_yaml_bytes(expected):
        raise ValueError("RACC report semantic replay mismatch")
    return {
        "valid": True,
        "terminal": expected["terminal"],
        "measurement_eligible": bool(
            expected["measurement_eligibility_candidate"]
            and evaluator_signing_key is not None
        ),
        "report_sha256": expected["report_sha256"],
    }


__all__ = [
    "CompatibleTransfer",
    "DualEvidence",
    "RACCPolicy",
    "TransferBoundEvidence",
    "replay_representation_aware_report",
    "run_representation_aware_correction",
]
