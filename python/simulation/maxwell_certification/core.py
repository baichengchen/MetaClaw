"""Deterministic correction, certification, and escalation primitives.

The kernel works on a finite-dimensional constrained linear system

    A x = b,    B x = g,

representing a declared discrete Maxwell model.  It does *not* claim that the
discrete model is an exact representation of a physical device.  Continuum,
geometry, material, and truncation errors require independent evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from metaclaw_core import yaml_io
from . import data_protocol as data
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg


CORE_SCHEMA = "metaclaw.maxwell-certification-core/2.0"
PROBLEM_SCHEMA = "metaclaw.discrete-maxwell-problem/2.0"
CANDIDATE_SCHEMA = "metaclaw.maxwell-candidate-field/2.0"
CERTIFICATE_SCHEMA = "metaclaw.maxwell-qoi-certificate/2.0"
METHOD_OUTCOME_SCHEMA = "metaclaw.maxwell-method-outcome/2.0"


def canonical_yaml_bytes(value: Any) -> bytes:
    return data.canonical_bytes(value)


def identity_yaml(value: Any) -> str:
    return data.identity(value)


# Import compatibility only: these names emit current YAML identities.
canonical_json_bytes = canonical_yaml_bytes
sha256_json = identity_yaml

def sha256_array(value: np.ndarray) -> str:
    if sparse.issparse(value):
        matrix = sparse.csr_matrix(value, dtype=np.complex128)
        h = hashlib.sha256()
        h.update(b"scipy.sparse.csr\0")
        h.update(canonical_yaml_bytes(list(matrix.shape)))
        for array in (matrix.indptr, matrix.indices, matrix.data):
            h.update(b"\0")
            h.update(str(array.dtype).encode("ascii"))
            h.update(b"\0")
            h.update(memoryview(np.ascontiguousarray(array)).cast("B"))
        return h.hexdigest()
    arr = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(b"\0")
    h.update(canonical_yaml_bytes(list(arr.shape)))
    h.update(b"\0")
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _finite_complex_array(value: np.ndarray, *, ndim: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.complex128)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.all(np.isfinite(array.real)) or not np.all(np.isfinite(array.imag)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(array)


def _finite_complex_matrix(value: Any, *, name: str):
    if sparse.issparse(value):
        matrix = sparse.csr_matrix(value, dtype=np.complex128)
        if matrix.ndim != 2:
            raise ValueError(f"{name} must be 2-dimensional")
        if not np.all(np.isfinite(matrix.data.real)) or not np.all(
            np.isfinite(matrix.data.imag)
        ):
            raise ValueError(f"{name} contains non-finite values")
        matrix.sort_indices()
        return matrix
    return _finite_complex_array(value, ndim=2, name=name)


def _finite_real_array(value: np.ndarray, *, ndim: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(array)


def _norm(value: Any) -> float:
    if sparse.issparse(value):
        return float(sparse_linalg.norm(value))
    return float(np.linalg.norm(value))


def storage_nbytes(value: Any) -> int:
    if sparse.issparse(value):
        matrix = sparse.csr_matrix(value)
        return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    return int(np.asarray(value).nbytes)


def relative_norm(residual: np.ndarray, scale: np.ndarray | float) -> float:
    denominator = max(_norm(scale), np.finfo(float).tiny)
    return _norm(residual) / denominator


@dataclass(frozen=True)
class MaxwellLinearProblem:
    """A declared discrete Maxwell linear system and its certificate contract."""

    problem_id: str
    family: str
    operator: Any
    constraint_operator: Any
    source: np.ndarray
    constraint_target: np.ndarray
    projection_weight_diagonal: np.ndarray
    qoi_vector: np.ndarray
    qoi_scale: float
    stability_lower_bound: float | None
    constraint_labels: tuple[str, ...] = ()
    expected_reciprocal: bool = True
    expected_passive: bool = True
    phasor_convention: str = "exp(-iwt)"
    passive_quadratic_form_sign: int = 1
    discretization: Mapping[str, Any] = field(default_factory=dict)
    evidence_class: str = "external_native"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.problem_id or not self.family:
            raise ValueError("problem_id and family are required")
        a = _finite_complex_matrix(self.operator, name="operator")
        bmat = _finite_complex_matrix(
            self.constraint_operator, name="constraint_operator"
        )
        source = _finite_complex_array(self.source, ndim=1, name="source")
        target = _finite_complex_array(
            self.constraint_target, ndim=1, name="constraint_target"
        )
        projection_weights = _finite_real_array(
            self.projection_weight_diagonal,
            ndim=1,
            name="projection_weight_diagonal",
        )
        qoi = _finite_complex_array(self.qoi_vector, ndim=1, name="qoi_vector")
        if a.shape[0] != a.shape[1] or a.shape[0] == 0:
            raise ValueError("operator must be a non-empty square matrix")
        n = a.shape[0]
        if source.shape != (n,) or qoi.shape != (n,):
            raise ValueError("source and qoi_vector must match operator size")
        if projection_weights.shape != (n,) or np.any(projection_weights <= 0):
            raise ValueError(
                "projection_weight_diagonal must be positive and match operator size"
            )
        if bmat.shape[1] != n or target.shape != (bmat.shape[0],):
            raise ValueError("constraint dimensions do not match operator")
        if bmat.shape[0] == 0:
            raise ValueError("at least one constraint is required")
        labels = tuple(self.constraint_labels)
        if labels and (
            len(labels) != bmat.shape[0]
            or any(not isinstance(label, str) or not label for label in labels)
        ):
            raise ValueError("constraint_labels must name every constraint row")
        if not labels:
            labels = tuple(f"constraint_{index:04d}" for index in range(bmat.shape[0]))
        if not math.isfinite(self.qoi_scale) or self.qoi_scale <= 0:
            raise ValueError("qoi_scale must be positive and finite")
        if self.stability_lower_bound is not None and (
            not math.isfinite(self.stability_lower_bound)
            or self.stability_lower_bound <= 0
        ):
            raise ValueError("stability_lower_bound must be positive when supplied")
        if self.evidence_class not in {"external_native", "synthetic_fixture"}:
            raise ValueError("unsupported evidence_class")
        if self.phasor_convention not in {"exp(-iwt)", "exp(+iwt)"}:
            raise ValueError("phasor_convention must be explicit")
        if self.passive_quadratic_form_sign not in {-1, 1}:
            raise ValueError("passive_quadratic_form_sign must be -1 or 1")
        object.__setattr__(self, "operator", a)
        object.__setattr__(self, "constraint_operator", bmat)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "constraint_target", target)
        object.__setattr__(self, "projection_weight_diagonal", projection_weights)
        object.__setattr__(self, "qoi_vector", qoi)
        object.__setattr__(self, "constraint_labels", labels)
        object.__setattr__(self, "discretization", dict(self.discretization))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def dimension(self) -> int:
        return int(self.operator.shape[0])

    def public_identity(self) -> dict[str, Any]:
        return {
            "schema": PROBLEM_SCHEMA,
            "problem_id": self.problem_id,
            "family": self.family,
            "dimension": self.dimension,
            "constraint_count": int(self.constraint_operator.shape[0]),
            "operator_sha256": sha256_array(self.operator),
            "constraint_operator_sha256": sha256_array(self.constraint_operator),
            "source_sha256": sha256_array(self.source),
            "constraint_target_sha256": sha256_array(self.constraint_target),
            "projection_weight_diagonal_sha256": sha256_array(
                self.projection_weight_diagonal
            ),
            "qoi_vector_sha256": sha256_array(self.qoi_vector),
            "qoi_scale": float(self.qoi_scale),
            "stability_lower_bound": self.stability_lower_bound,
            "constraint_labels": list(self.constraint_labels),
            "expected_reciprocal": self.expected_reciprocal,
            "expected_passive": self.expected_passive,
            "phasor_convention": self.phasor_convention,
            "passive_quadratic_form_sign": self.passive_quadratic_form_sign,
            "discretization": dict(self.discretization),
            "evidence_class": self.evidence_class,
            "metadata": dict(self.metadata),
        }

    @property
    def problem_sha256(self) -> str:
        return identity_yaml(self.public_identity())


@dataclass(frozen=True)
class CandidateField:
    candidate_id: str
    source_kind: str
    field: np.ndarray
    correction_basis: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.source_kind:
            raise ValueError("candidate_id and source_kind are required")
        vector = _finite_complex_array(self.field, ndim=1, name="candidate field")
        basis = self.correction_basis
        if basis is not None:
            basis = _finite_complex_array(basis, ndim=2, name="correction_basis")
            if basis.shape[0] != vector.shape[0]:
                raise ValueError("correction_basis dimension mismatch")
            if basis.shape[1] == 0:
                raise ValueError("correction_basis must have at least one vector")
        object.__setattr__(self, "field", vector)
        object.__setattr__(self, "correction_basis", basis)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def identity(self) -> dict[str, Any]:
        return {
            "schema": CANDIDATE_SCHEMA,
            "candidate_id": self.candidate_id,
            "source_kind": self.source_kind,
            "field_sha256": sha256_array(self.field),
            "correction_basis_sha256": (
                sha256_array(self.correction_basis)
                if self.correction_basis is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }

    @property
    def candidate_sha256(self) -> str:
        return identity_yaml(self.identity())


@dataclass(frozen=True)
class CertificationPolicy:
    qoi_relative_tolerance: float = 0.01
    constraint_relative_tolerance: float = 1e-10
    residual_relative_tolerance: float = 0.01
    reciprocity_relative_tolerance: float = 1e-10
    passivity_absolute_tolerance: float = 1e-12
    stability_safety_factor: float = 0.95
    reduced_correction: bool = True
    enforce_constraints: bool = True
    require_invariants: bool = True
    require_certificate: bool = True
    escalate_on_failure: bool = True

    def __post_init__(self) -> None:
        positive = {
            "qoi_relative_tolerance": self.qoi_relative_tolerance,
            "constraint_relative_tolerance": self.constraint_relative_tolerance,
            "residual_relative_tolerance": self.residual_relative_tolerance,
            "reciprocity_relative_tolerance": self.reciprocity_relative_tolerance,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.passivity_absolute_tolerance) or self.passivity_absolute_tolerance < 0:
            raise ValueError("passivity_absolute_tolerance must be finite and non-negative")
        if not 0 < self.stability_safety_factor <= 1:
            raise ValueError("stability_safety_factor must lie in (0, 1]")

    def identity(self) -> dict[str, Any]:
        return {
            "qoi_relative_tolerance": self.qoi_relative_tolerance,
            "constraint_relative_tolerance": self.constraint_relative_tolerance,
            "residual_relative_tolerance": self.residual_relative_tolerance,
            "reciprocity_relative_tolerance": self.reciprocity_relative_tolerance,
            "passivity_absolute_tolerance": self.passivity_absolute_tolerance,
            "stability_safety_factor": self.stability_safety_factor,
            "reduced_correction": self.reduced_correction,
            "enforce_constraints": self.enforce_constraints,
            "require_invariants": self.require_invariants,
            "require_certificate": self.require_certificate,
            "escalate_on_failure": self.escalate_on_failure,
        }


@dataclass(frozen=True)
class MethodOutcome:
    method: str
    terminal: str
    accepted_without_native: bool
    escalated: bool
    final_field: np.ndarray | None
    evaluated_field: np.ndarray
    certificate: Mapping[str, Any]
    diagnostics: Mapping[str, Any]
    elapsed_seconds: float

    def __post_init__(self) -> None:
        allowed = {"certified", "accepted_unverified", "escalated_native", "not_certified"}
        if self.terminal not in allowed:
            raise ValueError("invalid method terminal")
        object.__setattr__(
            self, "evaluated_field", _finite_complex_array(self.evaluated_field, ndim=1, name="evaluated_field")
        )
        if self.final_field is not None:
            object.__setattr__(
                self, "final_field", _finite_complex_array(self.final_field, ndim=1, name="final_field")
            )
        object.__setattr__(self, "certificate", dict(self.certificate))
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))


def solve_reference(problem: MaxwellLinearProblem) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve the constrained system through a KKT formulation.

    This function is a fixture/reference implementation, not a native solver
    claim.  External experiments must supply an evaluator-owned reference.
    """

    started = time.perf_counter()
    a = problem.operator
    bmat = problem.constraint_operator
    rhs = np.concatenate([problem.source, problem.constraint_target])
    if sparse.issparse(a) or sparse.issparse(bmat):
        a_sparse = sparse.csr_matrix(a)
        b_sparse = sparse.csr_matrix(bmat)
        zero = sparse.csr_matrix((b_sparse.shape[0], b_sparse.shape[0]), dtype=np.complex128)
        kkt = sparse.bmat(
            [[a_sparse, b_sparse.conj().T], [b_sparse, zero]], format="csr"
        )
        try:
            solution = sparse_linalg.spsolve(kkt, rhs)
        except Exception as exc:
            raise ValueError("sparse constrained reference solve failed") from exc
        if not np.all(np.isfinite(solution)):
            raise ValueError("sparse constrained reference solve is non-finite")
        solver = "spsolve"
    else:
        zero = np.zeros((bmat.shape[0], bmat.shape[0]), dtype=np.complex128)
        kkt = np.block([[a, bmat.conj().T], [bmat, zero]])
        try:
            solution = np.linalg.solve(kkt, rhs)
            solver = "solve"
        except np.linalg.LinAlgError:
            solution, _, rank, _ = np.linalg.lstsq(kkt, rhs, rcond=None)
            if rank < kkt.shape[0]:
                raise ValueError("constrained reference system is rank deficient")
            solver = "lstsq"
    field = solution[: problem.dimension]
    elapsed = time.perf_counter() - started
    diagnostics = {
        "solver": solver,
        "elapsed_seconds": elapsed,
        "system_relative_residual": relative_norm(
            problem.source - problem.operator @ field, problem.source
        ),
        "constraint_relative_residual": relative_norm(
            problem.constraint_operator @ field - problem.constraint_target,
            max(float(np.linalg.norm(problem.constraint_target)), 1.0),
        ),
    }
    return np.ascontiguousarray(field), diagnostics


def project_constraints(
    problem: MaxwellLinearProblem,
    candidate: np.ndarray,
    *,
    weight_diagonal: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimum weighted-norm projection onto the declared affine constraints."""

    xhat = _finite_complex_array(candidate, ndim=1, name="candidate")
    if xhat.shape != (problem.dimension,):
        raise ValueError("candidate dimension mismatch")
    if weight_diagonal is None:
        weights = problem.projection_weight_diagonal
    else:
        weights = _finite_real_array(weight_diagonal, ndim=1, name="weight_diagonal")
        if weights.shape != (problem.dimension,) or np.any(weights <= 0):
            raise ValueError("weight_diagonal must be positive and match problem size")
    started = time.perf_counter()
    bmat = problem.constraint_operator
    mismatch = problem.constraint_target - bmat @ xhat
    if sparse.issparse(bmat):
        winv_bh = sparse.diags(1.0 / weights) @ bmat.conj().T
        schur = sparse.csr_matrix(bmat @ winv_bh)
        try:
            multiplier = sparse_linalg.spsolve(schur, mismatch)
        except Exception as exc:
            raise ValueError("sparse constraint projection failed") from exc
        if not np.all(np.isfinite(multiplier)):
            raise ValueError("sparse constraint projection is rank deficient")
        rank: int | None = None
    else:
        winv_bh = bmat.conj().T / weights[:, None]
        schur = bmat @ winv_bh
        multiplier, _, rank, _ = np.linalg.lstsq(schur, mismatch, rcond=None)
        if rank < bmat.shape[0]:
            raise ValueError("constraint projection is rank deficient")
    corrected = xhat + winv_bh @ multiplier
    post = bmat @ corrected - problem.constraint_target
    diagnostics = {
        "elapsed_seconds": time.perf_counter() - started,
        "constraint_rank": int(rank) if rank is not None else None,
        "projection_solver": "spsolve" if sparse.issparse(bmat) else "lstsq",
        "pre_constraint_relative_residual": relative_norm(
            bmat @ xhat - problem.constraint_target,
            max(float(np.linalg.norm(problem.constraint_target)), 1.0),
        ),
        "post_constraint_relative_residual": relative_norm(
            post, max(float(np.linalg.norm(problem.constraint_target)), 1.0)
        ),
        "relative_correction_norm": relative_norm(corrected - xhat, xhat),
    }
    return np.ascontiguousarray(corrected), diagnostics


def reduced_residual_correction(
    problem: MaxwellLinearProblem,
    candidate: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Correct the residual in a supplied low-dimensional trial space."""

    x = _finite_complex_array(candidate, ndim=1, name="candidate")
    q = _finite_complex_array(basis, ndim=2, name="basis")
    if x.shape != (problem.dimension,) or q.shape[0] != problem.dimension:
        raise ValueError("reduced correction dimensions do not match problem")
    started = time.perf_counter()
    q, _ = np.linalg.qr(q, mode="reduced")
    residual = problem.source - problem.operator @ x
    aq = problem.operator @ q
    coefficients, _, rank, _ = np.linalg.lstsq(aq, residual, rcond=None)
    corrected = x + q @ coefficients
    return np.ascontiguousarray(corrected), {
        "elapsed_seconds": time.perf_counter() - started,
        "basis_dimension": int(q.shape[1]),
        "least_squares_rank": int(rank),
        "pre_system_relative_residual": relative_norm(residual, problem.source),
        "post_system_relative_residual": relative_norm(
            problem.source - problem.operator @ corrected, problem.source
        ),
    }


def _invariant_diagnostics(
    problem: MaxwellLinearProblem,
    field: np.ndarray,
    policy: CertificationPolicy,
) -> dict[str, Any]:
    a = problem.operator
    reciprocity_error = relative_norm(a - a.T, a)
    dissipated = float(
        problem.passive_quadratic_form_sign
        * np.imag(np.vdot(field, a @ field))
    )
    finite = bool(np.all(np.isfinite(field.real)) and np.all(np.isfinite(field.imag)))
    reciprocity_passed = (
        not problem.expected_reciprocal
        or reciprocity_error <= policy.reciprocity_relative_tolerance
    )
    passivity_passed = (
        not problem.expected_passive
        or dissipated >= -policy.passivity_absolute_tolerance
    )
    return {
        "finite_field": finite,
        "reciprocity_relative_error": reciprocity_error,
        "reciprocity_passed": reciprocity_passed,
        "dissipated_power_proxy": dissipated,
        "phasor_convention": problem.phasor_convention,
        "passive_quadratic_form_sign": problem.passive_quadratic_form_sign,
        "passivity_passed": passivity_passed,
        "all_passed": finite and reciprocity_passed and passivity_passed,
        "scope": "declared_discrete_operator_only",
    }


def certify_candidate(
    problem: MaxwellLinearProblem,
    field: np.ndarray,
    policy: CertificationPolicy,
) -> dict[str, Any]:
    """Return a fail-closed residual/stability certificate for one QoI.

    The inequality used is

        |cᴴ e| <= ||c||₂ ||r||₂ / beta,

    where ``beta`` is a reviewed lower bound on the smallest singular value of
    the declared discrete operator.  Absence of that bound is not evidence of
    failure; it is insufficient evidence and therefore cannot certify.
    """

    x = _finite_complex_array(field, ndim=1, name="field")
    if x.shape != (problem.dimension,):
        raise ValueError("field dimension mismatch")
    residual = problem.source - problem.operator @ x
    constraint_residual = problem.constraint_operator @ x - problem.constraint_target
    system_relative = relative_norm(residual, problem.source)
    constraint_relative = relative_norm(
        constraint_residual,
        max(float(np.linalg.norm(problem.constraint_target)), 1.0),
    )
    invariants = _invariant_diagnostics(problem, x, policy)
    beta_declared = problem.stability_lower_bound
    beta_used = (
        beta_declared * policy.stability_safety_factor
        if beta_declared is not None
        else None
    )
    if beta_used is None:
        absolute_bound = None
        relative_bound = None
        certificate_supported = False
        reason = "stability_lower_bound_missing"
    else:
        absolute_bound = float(np.linalg.norm(problem.qoi_vector) * np.linalg.norm(residual) / beta_used)
        relative_bound = absolute_bound / problem.qoi_scale
        certificate_supported = bool(math.isfinite(relative_bound))
        reason = None if certificate_supported else "non_finite_bound"
    constraint_passed = constraint_relative <= policy.constraint_relative_tolerance
    residual_heuristic_passed = system_relative <= policy.residual_relative_tolerance
    qoi_bound_passed = bool(
        certificate_supported and relative_bound is not None
        and relative_bound <= policy.qoi_relative_tolerance
    )
    invariant_passed = invariants["all_passed"] or not policy.require_invariants
    certified = (
        constraint_passed
        and invariant_passed
        and qoi_bound_passed
        and certificate_supported
    )
    return {
        "schema": CERTIFICATE_SCHEMA,
        "problem_id": problem.problem_id,
        "problem_sha256": problem.problem_sha256,
        "field_sha256": sha256_array(x),
        "stability_lower_bound_declared": beta_declared,
        "stability_lower_bound_used": beta_used,
        "stability_evidence_scope": "caller_declared_reviewed_discrete_bound",
        "system_residual_norm": float(np.linalg.norm(residual)),
        "system_relative_residual": system_relative,
        "constraint_relative_residual": constraint_relative,
        "residual_heuristic_passed": residual_heuristic_passed,
        "qoi_absolute_error_upper_bound": absolute_bound,
        "qoi_relative_error_upper_bound": relative_bound,
        "qoi_tolerance": policy.qoi_relative_tolerance,
        "constraint_passed": constraint_passed,
        "qoi_bound_passed": qoi_bound_passed,
        "invariants": invariants,
        "certificate_supported": certificate_supported,
        "certified": certified,
        "failure_reason": reason,
        "guarantee_scope": "declared_finite_dimensional_model_and_qoi_only",
        "continuum_physical_correctness_claimed": False,
    }


def _policy_for_method(base: CertificationPolicy, method: str) -> CertificationPolicy:
    options = base.identity()
    if method == "raw_unverified":
        options.update(
            enforce_constraints=False,
            reduced_correction=False,
            require_certificate=False,
            require_invariants=False,
            escalate_on_failure=False,
        )
    elif method == "constraint_projection_only":
        options.update(
            reduced_correction=False,
            require_certificate=False,
            require_invariants=False,
            escalate_on_failure=False,
        )
    elif method == "residual_threshold":
        options.update(
            enforce_constraints=False,
            reduced_correction=False,
            require_certificate=False,
            require_invariants=False,
            escalate_on_failure=False,
        )
    elif method == "projection_residual_threshold":
        options.update(
            reduced_correction=False,
            require_certificate=False,
            require_invariants=False,
            escalate_on_failure=False,
        )
    elif method == "certified_projection":
        options.update(reduced_correction=False)
    elif method == "certified_projection_correction":
        pass
    elif method == "ablation_no_projection":
        options.update(enforce_constraints=False)
    elif method == "ablation_no_invariants":
        options.update(require_invariants=False)
    elif method == "ablation_no_certificate":
        options.update(require_certificate=False)
    elif method == "ablation_no_escalation":
        options.update(escalate_on_failure=False)
    elif method == "always_native":
        pass
    else:
        raise ValueError(f"unsupported method: {method}")
    return CertificationPolicy(**options)


METHODS = (
    "raw_unverified",
    "constraint_projection_only",
    "residual_threshold",
    "projection_residual_threshold",
    "certified_projection",
    "certified_projection_correction",
    "ablation_no_projection",
    "ablation_no_invariants",
    "ablation_no_certificate",
    "ablation_no_escalation",
    "always_native",
)


def apply_method(
    problem: MaxwellLinearProblem,
    candidate: CandidateField,
    method: str,
    base_policy: CertificationPolicy,
    *,
    reference_field: np.ndarray | None = None,
) -> MethodOutcome:
    """Apply one baseline/ablation/full method and optionally escalate."""

    if candidate.field.shape != (problem.dimension,):
        raise ValueError("candidate does not match problem dimension")
    if method not in METHODS:
        raise ValueError(f"unsupported method: {method}")
    started = time.perf_counter()
    policy = _policy_for_method(base_policy, method)
    stages: dict[str, Any] = {}
    x = candidate.field.copy()

    if method == "always_native":
        if reference_field is None:
            return MethodOutcome(
                method=method,
                terminal="not_certified",
                accepted_without_native=False,
                escalated=False,
                final_field=None,
                evaluated_field=x,
                certificate={"failure_reason": "reference_field_missing"},
                diagnostics={"stages": stages},
                elapsed_seconds=time.perf_counter() - started,
            )
        ref = _finite_complex_array(reference_field, ndim=1, name="reference_field")
        return MethodOutcome(
            method=method,
            terminal="escalated_native",
            accepted_without_native=False,
            escalated=True,
            final_field=ref,
            evaluated_field=ref,
            certificate={"native_reference_used": True},
            diagnostics={"stages": stages},
            elapsed_seconds=time.perf_counter() - started,
        )

    if policy.reduced_correction and candidate.correction_basis is not None:
        x, stages["reduced_correction"] = reduced_residual_correction(
            problem, x, candidate.correction_basis
        )
    if policy.enforce_constraints:
        x, stages["constraint_projection"] = project_constraints(problem, x)

    certificate = certify_candidate(problem, x, policy)
    if method == "raw_unverified":
        accepted = True
    elif method == "constraint_projection_only":
        accepted = bool(certificate["constraint_passed"])
    elif method in {"residual_threshold", "projection_residual_threshold"}:
        accepted = bool(certificate["residual_heuristic_passed"])
        if method == "projection_residual_threshold":
            accepted = accepted and bool(certificate["constraint_passed"])
    elif not policy.require_certificate:
        accepted = bool(certificate["constraint_passed"])
        if policy.require_invariants:
            accepted = accepted and bool(certificate["invariants"]["all_passed"])
    else:
        accepted = bool(certificate["certified"])

    if accepted:
        terminal = "certified" if policy.require_certificate else "accepted_unverified"
        return MethodOutcome(
            method=method,
            terminal=terminal,
            accepted_without_native=True,
            escalated=False,
            final_field=x,
            evaluated_field=x,
            certificate=certificate,
            diagnostics={"stages": stages, "policy": policy.identity()},
            elapsed_seconds=time.perf_counter() - started,
        )

    if policy.escalate_on_failure and reference_field is not None:
        ref = _finite_complex_array(reference_field, ndim=1, name="reference_field")
        return MethodOutcome(
            method=method,
            terminal="escalated_native",
            accepted_without_native=False,
            escalated=True,
            final_field=ref,
            evaluated_field=x,
            certificate=certificate,
            diagnostics={"stages": stages, "policy": policy.identity()},
            elapsed_seconds=time.perf_counter() - started,
        )
    return MethodOutcome(
        method=method,
        terminal="not_certified",
        accepted_without_native=False,
        escalated=False,
        final_field=None,
        evaluated_field=x,
        certificate=certificate,
        diagnostics={"stages": stages, "policy": policy.identity()},
        elapsed_seconds=time.perf_counter() - started,
    )


def qoi(problem: MaxwellLinearProblem, field: np.ndarray) -> complex:
    x = _finite_complex_array(field, ndim=1, name="field")
    return complex(np.vdot(problem.qoi_vector, x))


def evaluator_diagnostics(
    problem: MaxwellLinearProblem,
    field: np.ndarray,
    reference_field: np.ndarray,
    policy: CertificationPolicy,
) -> dict[str, Any]:
    x = _finite_complex_array(field, ndim=1, name="field")
    ref = _finite_complex_array(reference_field, ndim=1, name="reference_field")
    true_qoi_error = abs(qoi(problem, x) - qoi(problem, ref)) / problem.qoi_scale
    field_error = relative_norm(x - ref, ref)
    constraint_error = relative_norm(
        problem.constraint_operator @ x - problem.constraint_target,
        max(float(np.linalg.norm(problem.constraint_target)), 1.0),
    )
    return {
        "true_qoi_relative_error": float(true_qoi_error),
        "true_field_relative_error": field_error,
        "constraint_relative_residual": constraint_error,
        "meets_true_qoi_tolerance": bool(true_qoi_error <= policy.qoi_relative_tolerance),
        "meets_constraint_tolerance": bool(
            constraint_error <= policy.constraint_relative_tolerance
        ),
    }
