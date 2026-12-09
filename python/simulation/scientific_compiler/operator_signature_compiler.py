"""Attested first-order signatures for sparse Maxwell operator perturbations.

The compiler operates on the assembled linear problem

    A u = b,             y = C u

and a declared perturbation ``(dA, db, dC)``.  It computes

    du = A^-1 (db - dA u)
    dy = C du + dC u

twice: once by a direct tangent solve and once by an adjoint solve for every
output.  It then performs exact solves of ``(A + eps*dA)`` over an evaluator-
owned epsilon sweep.  Certification is fail-closed within the declared
floating-point residual policy: a sample is accepted only when an
induced-one-norm Neumann bound supports the requested relative remainder limit
and the measured nonlinear solve remainder agrees with that bound.

Sparse inputs are canonicalized as CSR triples and all numerical work uses
sparse SuperLU solves.  No sparse system or observation matrix is converted to
a dense matrix.  The exact norm certificates intentionally cost up to ``n``
linear solves; problems above the declared dimension cap return
``insufficient_evidence`` instead of substituting an unproved estimate.

The HMAC envelope proves provenance from a trusted evaluator key.  It does not
prove that an assembler, perturbation model, or artifact represents physical
truth.  Semantic replay reconstructs every operator from the signed payload
and recomputes the complete decision.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, splu

from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml, normalized_yaml_identity as yaml_identity


SYSTEM_SCHEMA = "metaclaw.maxwell-operator-system/3.0"
PERTURBATION_SCHEMA = "metaclaw.maxwell-operator-perturbation/3.0"
REASSEMBLY_SCHEMA = "metaclaw.maxwell-operator-reassembly-sample/2.0"
SPARSE_MATRIX_SCHEMA = "metaclaw.sparse-complex-csr/2.0"
COMPLEX_VECTOR_SCHEMA = "metaclaw.complex-vector/2.0"
PROBLEM_SCHEMA = "metaclaw.operator-signature-problem/3.0"
REPORT_SCHEMA = "metaclaw.operator-signature-report/3.0"
ATTESTATION_SCHEMA = "metaclaw.operator-signature-attestation/3.0"
ALGORITHM = "reassembly-bound-sparse-tangent-plus-goal-residual/2.0"
TERMINALS = (
    "certified",
    "outside_certified_linear_regime",
    "ill_conditioned",
    "singular_operator",
    "insufficient_evidence",
)
_ID_MAX_LENGTH = 128
_NUMERIC_SLACK = 1e-10


class OperatorSignatureError(ValueError):
    """Raised for malformed, untrusted, or non-replayable inputs."""


@dataclass(frozen=True)
class MaxwellOperatorSystem:
    """Typed assembled Maxwell system with artifact-bound provenance."""

    system_id: str
    operator_a: Any
    source_b: Any
    observation_c: Any
    assembler: str
    assembler_version: str
    artifact_sha256: str
    output_reference_scales: Any | None = None
    output_units: Sequence[str] | None = None
    basis_identity_sha256: str | None = None
    output_contract_id: str | None = None
    assembler_authority_sha256: str | None = None
    physics_contract_sha256: str | None = None
    physics_invariant_report_sha256: str | None = None


@dataclass(frozen=True)
class OperatorPerturbation:
    """Typed first-order corruption of ``A``, ``b``, and ``C``."""

    fault_id: str
    delta_a: Any
    delta_b: Any
    delta_c: Any
    generator: str
    generator_version: str
    artifact_sha256: str
    reassembly_samples: Sequence["ReassembledOperatorSample | Mapping[str, Any]"] | None = None


@dataclass(frozen=True)
class ReassembledOperatorSample:
    """Evaluator-owned assembled operator at a signed physical perturbation."""

    epsilon: float
    operator_a: Any
    source_b: Any
    observation_c: Any
    assembler: str
    assembler_version: str
    artifact_sha256: str
    pristine_operator_a: Any
    pristine_source_b: Any
    pristine_observation_c: Any
    pristine_artifact_sha256: str
    basis_identity_sha256: str
    output_contract_id: str
    assembler_authority_sha256: str
    state_prolongation: Any | None = None
    residual_restriction: Any | None = None


def canonical_json_bytes(value: Any) -> bytes:
    return canonical_yaml(value).encode("utf-8")


def sha256_json(value: Any) -> str:
    return yaml_identity(value)[1]


def compile_operator_signature_certificate(
    system: MaxwellOperatorSystem | Mapping[str, Any],
    perturbations: Sequence[OperatorPerturbation | Mapping[str, Any]],
    *,
    epsilons: Sequence[float],
    maximum_relative_remainder: float,
    maximum_neumann_ratio: float = 0.5,
    minimum_empirical_order: float = 1.8,
    maximum_condition_number: float = 1e12,
    solve_residual_tolerance: float = 1e-10,
    direct_adjoint_tolerance: float = 1e-10,
    maximum_exact_norm_dimension: int = 512,
    require_reassembly_evidence: bool = False,
    maximum_reassembly_derivative_relative_error: float = 0.05,
    maximum_reassembly_derivative_consistency: float = 0.25,
    maximum_transfer_output_relative_error: float = 0.05,
    reassembly_derivative_absolute_floor_factor: float = 1e-10,
    maximum_central_even_contraction: float = 0.8,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
) -> dict[str, Any]:
    """Compile and attest operator-derived physical fault signatures."""

    problem = _normalize_problem(
        system,
        perturbations,
        epsilons=epsilons,
        maximum_relative_remainder=maximum_relative_remainder,
        maximum_neumann_ratio=maximum_neumann_ratio,
        minimum_empirical_order=minimum_empirical_order,
        maximum_condition_number=maximum_condition_number,
        solve_residual_tolerance=solve_residual_tolerance,
        direct_adjoint_tolerance=direct_adjoint_tolerance,
        maximum_exact_norm_dimension=maximum_exact_norm_dimension,
        require_reassembly_evidence=require_reassembly_evidence,
        maximum_reassembly_derivative_relative_error=(
            maximum_reassembly_derivative_relative_error
        ),
        maximum_reassembly_derivative_consistency=(
            maximum_reassembly_derivative_consistency
        ),
        maximum_transfer_output_relative_error=maximum_transfer_output_relative_error,
        reassembly_derivative_absolute_floor_factor=(
            reassembly_derivative_absolute_floor_factor
        ),
        maximum_central_even_contraction=maximum_central_even_contraction,
    )
    return _compile_normalized_problem(
        problem,
        evaluator_key_id=evaluator_key_id,
        evaluator_signing_key=evaluator_signing_key,
    )


def replay_operator_signature_report(
    report: Mapping[str, Any], *, trusted_evaluator_keys: Mapping[str, bytes]
) -> dict[str, Any]:
    """Verify trust, reconstruct sparse operators, and replay the decision."""

    normalized = _verify_report_envelope(report, trusted_evaluator_keys)
    key_id = normalized["evaluator_attestation"]["evaluator_key_id"]
    expected = _compile_normalized_problem(
        normalized["problem"],
        evaluator_key_id=key_id,
        evaluator_signing_key=_trusted_key(
            trusted_evaluator_keys[key_id], f"trusted evaluator key: {key_id}"
        ),
    )
    if canonical_json_bytes(expected) != canonical_json_bytes(normalized):
        raise OperatorSignatureError("operator signature semantic replay mismatch")
    return {
        "valid": True,
        "terminal": normalized["terminal"],
        "problem_sha256": normalized["problem_sha256"],
        "report_sha256": normalized["report_sha256"],
    }


def _normalize_problem(
    system: MaxwellOperatorSystem | Mapping[str, Any],
    perturbations: Sequence[OperatorPerturbation | Mapping[str, Any]],
    **policy_values: Any,
) -> dict[str, Any]:
    normalized_system = _normalize_system(system)
    shape = normalized_system["operator_a"]["shape"]
    n = int(shape[0])
    m = int(normalized_system["observation_c"]["shape"][0])
    if (
        not isinstance(perturbations, Sequence)
        or isinstance(perturbations, (str, bytes, bytearray))
        or not perturbations
    ):
        raise OperatorSignatureError("perturbations must be a non-empty sequence")
    normalized_perturbations = [
        _normalize_perturbation(
            item,
            n=n,
            m=m,
            nominal_basis_identity_sha256=normalized_system["provenance"][
                "basis_identity_sha256"
            ],
            nominal_output_contract_id=normalized_system["output_contract"][
                "contract_id"
            ],
            nominal_assembler_authority_sha256=normalized_system["provenance"][
                "assembler_authority_sha256"
            ],
        )
        for item in perturbations
    ]
    fault_ids = [item["fault_id"] for item in normalized_perturbations]
    if len(fault_ids) != len(set(fault_ids)):
        raise OperatorSignatureError("fault_id values must be unique")
    normalized_perturbations.sort(key=lambda item: item["fault_id"])

    raw_eps = policy_values["epsilons"]
    if (
        not isinstance(raw_eps, Sequence)
        or isinstance(raw_eps, (str, bytes, bytearray))
        or len(raw_eps) < 2
    ):
        raise OperatorSignatureError("epsilons must contain at least two values")
    epsilons = sorted({_positive_finite(item, "epsilon") for item in raw_eps})
    if len(epsilons) != len(raw_eps):
        raise OperatorSignatureError("epsilons must be unique")
    max_remainder = _positive_finite(
        policy_values["maximum_relative_remainder"],
        "maximum_relative_remainder",
    )
    max_neumann = _positive_finite(
        policy_values["maximum_neumann_ratio"], "maximum_neumann_ratio"
    )
    if max_neumann >= 1.0:
        raise OperatorSignatureError("maximum_neumann_ratio must be less than one")
    min_order = _positive_finite(
        policy_values["minimum_empirical_order"], "minimum_empirical_order"
    )
    max_condition = _positive_finite(
        policy_values["maximum_condition_number"], "maximum_condition_number"
    )
    solve_tolerance = _positive_finite(
        policy_values["solve_residual_tolerance"], "solve_residual_tolerance"
    )
    parity_tolerance = _positive_finite(
        policy_values["direct_adjoint_tolerance"], "direct_adjoint_tolerance"
    )
    norm_cap = policy_values["maximum_exact_norm_dimension"]
    if isinstance(norm_cap, bool) or not isinstance(norm_cap, int) or norm_cap < 1:
        raise OperatorSignatureError(
            "maximum_exact_norm_dimension must be a positive integer"
        )
    require_reassembly = policy_values["require_reassembly_evidence"]
    if not isinstance(require_reassembly, bool):
        raise OperatorSignatureError("require_reassembly_evidence must be boolean")
    derivative_error = _positive_finite(
        policy_values["maximum_reassembly_derivative_relative_error"],
        "maximum_reassembly_derivative_relative_error",
    )
    derivative_consistency = _positive_finite(
        policy_values["maximum_reassembly_derivative_consistency"],
        "maximum_reassembly_derivative_consistency",
    )
    transfer_output_error = _positive_finite(
        policy_values["maximum_transfer_output_relative_error"],
        "maximum_transfer_output_relative_error",
    )
    derivative_floor_factor = _positive_finite(
        policy_values["reassembly_derivative_absolute_floor_factor"],
        "reassembly_derivative_absolute_floor_factor",
    )
    even_contraction = _positive_finite(
        policy_values["maximum_central_even_contraction"],
        "maximum_central_even_contraction",
    )
    if even_contraction >= 1.0:
        raise OperatorSignatureError(
            "maximum_central_even_contraction must be less than one"
        )
    return {
        "schema": PROBLEM_SCHEMA,
        "system": normalized_system,
        "perturbations": normalized_perturbations,
        "policy": {
            "algorithm": ALGORITHM,
            "epsilons": [_stable_float(item) for item in epsilons],
            "maximum_relative_remainder": _stable_float(max_remainder),
            "maximum_neumann_ratio": _stable_float(max_neumann),
            "minimum_empirical_order": _stable_float(min_order),
            "maximum_condition_number": _stable_float(max_condition),
            "solve_residual_tolerance": _stable_float(solve_tolerance),
            "direct_adjoint_tolerance": _stable_float(parity_tolerance),
            "maximum_exact_norm_dimension": norm_cap,
            "require_reassembly_evidence": require_reassembly,
            "maximum_reassembly_derivative_relative_error": _stable_float(
                derivative_error
            ),
            "maximum_reassembly_derivative_consistency": _stable_float(
                derivative_consistency
            ),
            "maximum_transfer_output_relative_error": _stable_float(
                transfer_output_error
            ),
            "reassembly_derivative_absolute_floor_factor": _stable_float(
                derivative_floor_factor
            ),
            "maximum_central_even_contraction": _stable_float(even_contraction),
            "norm_model": "exact_induced_one_norm_by_sparse_column_solves",
            "remainder_model": (
                "goal_oriented_residual_on_control_differenced_reassembly_or_affine_scope"
            ),
            "signature_source_model": (
                "evaluator_reassembled_operator_derivative_required"
                if require_reassembly
                else "manual_catalog_allowed_with_scoped_claim"
            ),
        },
    }


def _normalize_system(value: MaxwellOperatorSystem | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, MaxwellOperatorSystem):
        raw = {
            "system_id": value.system_id,
            "operator_a": value.operator_a,
            "source_b": value.source_b,
            "observation_c": value.observation_c,
            "assembler": value.assembler,
            "assembler_version": value.assembler_version,
            "artifact_sha256": value.artifact_sha256,
            "output_reference_scales": value.output_reference_scales,
            "output_units": value.output_units,
            "basis_identity_sha256": value.basis_identity_sha256,
            "output_contract_id": value.output_contract_id,
            "assembler_authority_sha256": value.assembler_authority_sha256,
            "physics_contract_sha256": value.physics_contract_sha256,
            "physics_invariant_report_sha256": value.physics_invariant_report_sha256,
        }
    elif isinstance(value, Mapping):
        required = {
            "system_id",
            "operator_a",
            "source_b",
            "observation_c",
            "assembler",
            "assembler_version",
            "artifact_sha256",
        }
        optional = {
            "output_reference_scales",
            "output_units",
            "basis_identity_sha256",
            "output_contract_id",
            "assembler_authority_sha256",
            "physics_contract_sha256",
            "physics_invariant_report_sha256",
        }
        if not required <= set(value) or set(value) - required - optional:
            raise OperatorSignatureError("operator system fields are invalid")
        raw = dict(value)
        raw.setdefault("output_reference_scales", None)
        raw.setdefault("output_units", None)
        raw.setdefault("basis_identity_sha256", None)
        raw.setdefault("output_contract_id", None)
        raw.setdefault("assembler_authority_sha256", None)
        raw.setdefault("physics_contract_sha256", None)
        raw.setdefault("physics_invariant_report_sha256", None)
    else:
        raise OperatorSignatureError("system must be MaxwellOperatorSystem or mapping")
    a = _encode_sparse_matrix(raw["operator_a"], "operator_a")
    if a["shape"][0] != a["shape"][1]:
        raise OperatorSignatureError("operator_a must be square")
    n = int(a["shape"][0])
    b = _encode_vector(raw["source_b"], "source_b", expected_length=n)
    c = _encode_sparse_matrix(raw["observation_c"], "observation_c")
    if c["shape"][1] != n or c["shape"][0] < 1:
        raise OperatorSignatureError(
            "observation_c must have one or more rows and match operator_a"
        )
    m = int(c["shape"][0])
    raw_scales = raw["output_reference_scales"]
    if raw_scales is None:
        scales = np.ones(m, dtype=float)
    else:
        try:
            scales = np.asarray(raw_scales, dtype=float)
        except (TypeError, ValueError) as exc:
            raise OperatorSignatureError(
                "output_reference_scales must be real values"
            ) from exc
        if scales.shape != (m,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
            raise OperatorSignatureError(
                "output_reference_scales must contain one positive value per output"
            )
    raw_units = raw["output_units"]
    if raw_units is None:
        units = ["dimensionless"] * m
    elif (
        not isinstance(raw_units, Sequence)
        or isinstance(raw_units, (str, bytes, bytearray))
        or len(raw_units) != m
    ):
        raise OperatorSignatureError("output_units must contain one unit per output")
    else:
        units = [_nonempty_text(item, "output unit") for item in raw_units]
    return {
        "schema": SYSTEM_SCHEMA,
        "system_id": _identifier(raw["system_id"], "system_id"),
        "operator_a": a,
        "source_b": b,
        "observation_c": c,
        "output_contract": {
            "reference_scales": [_stable_float(item) for item in scales],
            "units": units,
            "normalized_output_norm": "sum_j_abs(y_j/reference_scale_j)",
            "contract_id": (
                None
                if raw["output_contract_id"] is None
                else _identifier(raw["output_contract_id"], "output_contract_id")
            ),
        },
        "physics_contract": {
            "physics_contract_sha256": _optional_sha256(
                raw["physics_contract_sha256"], "physics_contract_sha256"
            ),
            "physics_invariant_report_sha256": _optional_sha256(
                raw["physics_invariant_report_sha256"],
                "physics_invariant_report_sha256",
            ),
            "compiler_verifies_maxwell_contract": False,
        },
        "provenance": {
            "assembler": _nonempty_text(raw["assembler"], "assembler"),
            "assembler_version": _nonempty_text(
                raw["assembler_version"], "assembler_version"
            ),
            "artifact_sha256": _sha256(raw["artifact_sha256"], "artifact_sha256"),
            "basis_identity_sha256": _optional_sha256(
                raw["basis_identity_sha256"], "basis_identity_sha256"
            ),
            "assembler_authority_sha256": _optional_sha256(
                raw["assembler_authority_sha256"],
                "assembler_authority_sha256",
            ),
        },
    }


def _normalize_perturbation(
    value: OperatorPerturbation | Mapping[str, Any],
    *,
    n: int,
    m: int,
    nominal_basis_identity_sha256: str | None,
    nominal_output_contract_id: str | None,
    nominal_assembler_authority_sha256: str | None,
) -> dict[str, Any]:
    if isinstance(value, OperatorPerturbation):
        raw = {
            "fault_id": value.fault_id,
            "delta_a": value.delta_a,
            "delta_b": value.delta_b,
            "delta_c": value.delta_c,
            "generator": value.generator,
            "generator_version": value.generator_version,
            "artifact_sha256": value.artifact_sha256,
            "reassembly_samples": value.reassembly_samples,
        }
    elif isinstance(value, Mapping):
        required = {
            "fault_id",
            "delta_a",
            "delta_b",
            "delta_c",
            "generator",
            "generator_version",
            "artifact_sha256",
        }
        optional = {"reassembly_samples"}
        if not required <= set(value) or set(value) - required - optional:
            raise OperatorSignatureError("operator perturbation fields are invalid")
        raw = dict(value)
        raw.setdefault("reassembly_samples", None)
    else:
        raise OperatorSignatureError(
            "perturbation must be OperatorPerturbation or mapping"
        )
    da = _encode_sparse_matrix(raw["delta_a"], "delta_a")
    dc = _encode_sparse_matrix(raw["delta_c"], "delta_c")
    if da["shape"] != [n, n]:
        raise OperatorSignatureError("delta_a shape must match operator_a")
    if dc["shape"] != [m, n]:
        raise OperatorSignatureError("delta_c shape must match observation_c")
    raw_samples = raw["reassembly_samples"]
    if raw_samples is None:
        samples: list[dict[str, Any]] = []
    elif (
        not isinstance(raw_samples, Sequence)
        or isinstance(raw_samples, (str, bytes, bytearray))
    ):
        raise OperatorSignatureError("reassembly_samples must be a sequence")
    else:
        samples = [
            _normalize_reassembly_sample(
                sample,
                nominal_n=n,
                output_m=m,
                nominal_basis_identity_sha256=nominal_basis_identity_sha256,
                nominal_output_contract_id=nominal_output_contract_id,
                nominal_assembler_authority_sha256=(
                    nominal_assembler_authority_sha256
                ),
            )
            for sample in raw_samples
        ]
    epsilons = [item["epsilon"] for item in samples]
    if len(epsilons) != len(set(epsilons)):
        raise OperatorSignatureError("reassembly sample epsilons must be unique")
    samples.sort(key=lambda item: item["epsilon"])
    return {
        "schema": PERTURBATION_SCHEMA,
        "fault_id": _identifier(raw["fault_id"], "fault_id"),
        "delta_a": da,
        "delta_b": _encode_vector(raw["delta_b"], "delta_b", expected_length=n),
        "delta_c": dc,
        "reassembly_samples": samples,
        "provenance": {
            "generator": _nonempty_text(raw["generator"], "generator"),
            "generator_version": _nonempty_text(
                raw["generator_version"], "generator_version"
            ),
            "artifact_sha256": _sha256(raw["artifact_sha256"], "artifact_sha256"),
        },
    }


def _normalize_reassembly_sample(
    value: ReassembledOperatorSample | Mapping[str, Any],
    *,
    nominal_n: int,
    output_m: int,
    nominal_basis_identity_sha256: str | None,
    nominal_output_contract_id: str | None,
    nominal_assembler_authority_sha256: str | None,
) -> dict[str, Any]:
    if isinstance(value, ReassembledOperatorSample):
        raw = {
            "epsilon": value.epsilon,
            "operator_a": value.operator_a,
            "source_b": value.source_b,
            "observation_c": value.observation_c,
            "assembler": value.assembler,
            "assembler_version": value.assembler_version,
            "artifact_sha256": value.artifact_sha256,
            "pristine_operator_a": value.pristine_operator_a,
            "pristine_source_b": value.pristine_source_b,
            "pristine_observation_c": value.pristine_observation_c,
            "pristine_artifact_sha256": value.pristine_artifact_sha256,
            "basis_identity_sha256": value.basis_identity_sha256,
            "output_contract_id": value.output_contract_id,
            "assembler_authority_sha256": value.assembler_authority_sha256,
            "state_prolongation": value.state_prolongation,
            "residual_restriction": value.residual_restriction,
        }
    elif isinstance(value, Mapping):
        required = {
            "epsilon",
            "operator_a",
            "source_b",
            "observation_c",
            "assembler",
            "assembler_version",
            "artifact_sha256",
            "pristine_operator_a",
            "pristine_source_b",
            "pristine_observation_c",
            "pristine_artifact_sha256",
            "basis_identity_sha256",
            "output_contract_id",
            "assembler_authority_sha256",
        }
        optional = {"state_prolongation", "residual_restriction"}
        if not required <= set(value) or set(value) - required - optional:
            raise OperatorSignatureError("reassembly sample fields are invalid")
        raw = dict(value)
        raw.setdefault("state_prolongation", None)
        raw.setdefault("residual_restriction", None)
    else:
        raise OperatorSignatureError(
            "reassembly sample must be ReassembledOperatorSample or mapping"
        )
    epsilon = _finite(raw["epsilon"], "reassembly epsilon")
    if epsilon == 0.0:
        raise OperatorSignatureError("reassembly epsilon must be nonzero")
    operator = _encode_sparse_matrix(raw["operator_a"], "reassembled operator_a")
    assembled_n = int(operator["shape"][0])
    if operator["shape"] != [assembled_n, assembled_n]:
        raise OperatorSignatureError("reassembled operator_a must be square")
    source = _encode_vector(
        raw["source_b"], "reassembled source_b", expected_length=assembled_n
    )
    observation = _encode_sparse_matrix(
        raw["observation_c"], "reassembled observation_c"
    )
    if observation["shape"] != [output_m, assembled_n]:
        raise OperatorSignatureError(
            "reassembled observation_c must preserve the output contract"
        )
    pristine_operator = _encode_sparse_matrix(
        raw["pristine_operator_a"], "pristine operator_a"
    )
    pristine_source = _encode_vector(
        raw["pristine_source_b"],
        "pristine source_b",
        expected_length=assembled_n,
    )
    pristine_observation = _encode_sparse_matrix(
        raw["pristine_observation_c"], "pristine observation_c"
    )
    if pristine_operator["shape"] != [assembled_n, assembled_n] or pristine_observation[
        "shape"
    ] != [output_m, assembled_n]:
        raise OperatorSignatureError(
            "pristine reassembly must share the perturbed discretization"
        )
    sample_basis = _sha256(raw["basis_identity_sha256"], "basis_identity_sha256")
    sample_contract = _identifier(raw["output_contract_id"], "output_contract_id")
    sample_authority = _sha256(
        raw["assembler_authority_sha256"], "assembler_authority_sha256"
    )
    prolongation = raw["state_prolongation"]
    restriction = raw["residual_restriction"]
    if (
        assembled_n == nominal_n
        and prolongation is None
        and restriction is None
        and nominal_basis_identity_sha256 is not None
        and sample_basis == nominal_basis_identity_sha256
    ):
        transfer = {
            "mode": "identity_by_matching_dof_lineage_digest",
            "basis_identity_sha256": sample_basis,
        }
    elif prolongation is None or restriction is None:
        transfer = {
            "mode": "missing_or_untrusted_basis_transfer",
            "assembled_state_dimension": assembled_n,
            "nominal_state_dimension": nominal_n,
        }
    else:
        encoded_p = _encode_sparse_matrix(prolongation, "state_prolongation")
        encoded_r = _encode_sparse_matrix(restriction, "residual_restriction")
        if encoded_p["shape"] != [assembled_n, nominal_n]:
            raise OperatorSignatureError(
                "state_prolongation must map nominal to assembled states"
            )
        if encoded_r["shape"] != [nominal_n, assembled_n]:
            raise OperatorSignatureError(
                "residual_restriction must map assembled to nominal residuals"
            )
        p_matrix = _decode_sparse_matrix(encoded_p, "state_prolongation")
        r_matrix = _decode_sparse_matrix(encoded_r, "residual_restriction")
        left_inverse_residual = _sparse_one_norm(
            r_matrix @ p_matrix - sparse.eye(nominal_n, format="csr")
        )
        transfer = {
            "mode": "petrov_galerkin_declared_transfer",
            "state_prolongation": encoded_p,
            "residual_restriction": encoded_r,
            "left_inverse_residual_one_norm": _stable_float(
                left_inverse_residual
            ),
            "left_inverse_tolerance": 1e-8,
            "left_inverse_validated": left_inverse_residual <= 1e-8,
        }
    return {
        "schema": REASSEMBLY_SCHEMA,
        "epsilon": _stable_float(epsilon),
        "operator_a": operator,
        "source_b": source,
        "observation_c": observation,
        "pristine_operator_a": pristine_operator,
        "pristine_source_b": pristine_source,
        "pristine_observation_c": pristine_observation,
        "transfer": transfer,
        "contract_binding": {
            "basis_identity_sha256": sample_basis,
            "output_contract_id": sample_contract,
            "output_contract_matches_nominal": (
                nominal_output_contract_id is not None
                and sample_contract == nominal_output_contract_id
            ),
            "assembler_authority_sha256": sample_authority,
            "assembler_authority_matches_nominal": (
                nominal_assembler_authority_sha256 is not None
                and sample_authority == nominal_assembler_authority_sha256
            ),
        },
        "provenance": {
            "assembler": _nonempty_text(raw["assembler"], "assembler"),
            "assembler_version": _nonempty_text(
                raw["assembler_version"], "assembler_version"
            ),
            "artifact_sha256": _sha256(raw["artifact_sha256"], "artifact_sha256"),
            "pristine_artifact_sha256": _sha256(
                raw["pristine_artifact_sha256"], "pristine_artifact_sha256"
            ),
        },
    }


def _decode_reassembly_sample_for_normalization(
    value: Any,
    *,
    nominal_n: int,
    output_m: int,
    nominal_basis_identity_sha256: str | None,
    nominal_output_contract_id: str | None,
    nominal_assembler_authority_sha256: str | None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "epsilon",
        "operator_a",
        "source_b",
        "observation_c",
        "pristine_operator_a",
        "pristine_source_b",
        "pristine_observation_c",
        "transfer",
        "contract_binding",
        "provenance",
    }:
        raise OperatorSignatureError("normalized reassembly sample is invalid")
    if value.get("schema") != REASSEMBLY_SCHEMA:
        raise OperatorSignatureError("reassembly sample schema is invalid")
    epsilon = _finite(value.get("epsilon"), "reassembly epsilon")
    if epsilon == 0.0:
        raise OperatorSignatureError("reassembly epsilon must be nonzero")
    operator = _decode_sparse_matrix(value.get("operator_a"), "reassembled operator_a")
    if operator.shape[0] != operator.shape[1]:
        raise OperatorSignatureError("reassembled operator_a must be square")
    assembled_n = operator.shape[0]
    source = _decode_vector(
        value.get("source_b"),
        "reassembled source_b",
        expected_length=assembled_n,
    )
    observation = _decode_sparse_matrix(
        value.get("observation_c"), "reassembled observation_c"
    )
    if observation.shape != (output_m, assembled_n):
        raise OperatorSignatureError("reassembled observation_c shape is invalid")
    pristine_operator = _decode_sparse_matrix(
        value.get("pristine_operator_a"), "pristine operator_a"
    )
    pristine_source = _decode_vector(
        value.get("pristine_source_b"),
        "pristine source_b",
        expected_length=assembled_n,
    )
    pristine_observation = _decode_sparse_matrix(
        value.get("pristine_observation_c"), "pristine observation_c"
    )
    if pristine_operator.shape != (assembled_n, assembled_n) or (
        pristine_observation.shape != (output_m, assembled_n)
    ):
        raise OperatorSignatureError("pristine reassembly shape is invalid")
    transfer = value.get("transfer")
    if not isinstance(transfer, Mapping):
        raise OperatorSignatureError("reassembly transfer is invalid")
    mode = transfer.get("mode")
    prolongation = None
    restriction = None
    if mode == "identity_by_matching_dof_lineage_digest":
        if set(transfer) != {"mode", "basis_identity_sha256"} or (
            assembled_n != nominal_n
        ):
            raise OperatorSignatureError("identity reassembly transfer is invalid")
    elif mode == "missing_or_untrusted_basis_transfer":
        if set(transfer) != {
            "mode",
            "assembled_state_dimension",
            "nominal_state_dimension",
        } or transfer.get("assembled_state_dimension") != assembled_n or transfer.get(
            "nominal_state_dimension"
        ) != nominal_n:
            raise OperatorSignatureError("missing reassembly transfer is invalid")
    elif mode == "petrov_galerkin_declared_transfer":
        if set(transfer) != {
            "mode",
            "state_prolongation",
            "residual_restriction",
            "left_inverse_residual_one_norm",
            "left_inverse_tolerance",
            "left_inverse_validated",
        }:
            raise OperatorSignatureError("declared reassembly transfer is invalid")
        prolongation = _decode_sparse_matrix(
            transfer.get("state_prolongation"), "state_prolongation"
        )
        restriction = _decode_sparse_matrix(
            transfer.get("residual_restriction"), "residual_restriction"
        )
        if prolongation.shape != (assembled_n, nominal_n) or restriction.shape != (
            nominal_n,
            assembled_n,
        ):
            raise OperatorSignatureError("declared transfer shape is invalid")
        replay_residual = _sparse_one_norm(
            restriction @ prolongation - sparse.eye(nominal_n, format="csr")
        )
        if (
            float(transfer.get("left_inverse_tolerance", math.nan)) != 1e-8
            or transfer.get("left_inverse_validated")
            != (replay_residual <= 1e-8)
            or not math.isclose(
                float(transfer.get("left_inverse_residual_one_norm", math.nan)),
                replay_residual,
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        ):
            raise OperatorSignatureError("declared transfer validation mismatch")
    else:
        raise OperatorSignatureError("reassembly transfer mode is unsupported")
    binding = value.get("contract_binding")
    if not isinstance(binding, Mapping) or set(binding) != {
        "basis_identity_sha256",
        "output_contract_id",
        "output_contract_matches_nominal",
        "assembler_authority_sha256",
        "assembler_authority_matches_nominal",
    }:
        raise OperatorSignatureError("reassembly contract binding is invalid")
    basis_identity = _sha256(
        binding.get("basis_identity_sha256"), "basis_identity_sha256"
    )
    output_contract_id = _identifier(
        binding.get("output_contract_id"), "output_contract_id"
    )
    assembler_authority = _sha256(
        binding.get("assembler_authority_sha256"), "assembler_authority_sha256"
    )
    if binding.get("output_contract_matches_nominal") != (
        nominal_output_contract_id is not None
        and output_contract_id == nominal_output_contract_id
    ) or binding.get("assembler_authority_matches_nominal") != (
        nominal_assembler_authority_sha256 is not None
        and assembler_authority == nominal_assembler_authority_sha256
    ):
        raise OperatorSignatureError("reassembly contract binding replay mismatch")
    if mode == "identity_by_matching_dof_lineage_digest" and (
        basis_identity != nominal_basis_identity_sha256
        or transfer.get("basis_identity_sha256") != basis_identity
    ):
        raise OperatorSignatureError("identity basis lineage replay mismatch")
    provenance = value.get("provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "assembler",
        "assembler_version",
        "artifact_sha256",
        "pristine_artifact_sha256",
    }:
        raise OperatorSignatureError("reassembly provenance is invalid")
    _nonempty_text(provenance.get("assembler"), "assembler")
    _nonempty_text(provenance.get("assembler_version"), "assembler_version")
    _sha256(provenance.get("artifact_sha256"), "artifact_sha256")
    _sha256(
        provenance.get("pristine_artifact_sha256"), "pristine_artifact_sha256"
    )
    return {
        "epsilon": epsilon,
        "operator_a": operator,
        "source_b": source,
        "observation_c": observation,
        "pristine_operator_a": pristine_operator,
        "pristine_source_b": pristine_source,
        "pristine_observation_c": pristine_observation,
        "pristine_artifact_sha256": provenance["pristine_artifact_sha256"],
        "basis_identity_sha256": basis_identity,
        "output_contract_id": output_contract_id,
        "assembler_authority_sha256": assembler_authority,
        "state_prolongation": prolongation,
        "residual_restriction": restriction,
        "assembler": provenance["assembler"],
        "assembler_version": provenance["assembler_version"],
        "artifact_sha256": provenance["artifact_sha256"],
    }


def _validate_normalized_problem(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "system",
        "perturbations",
        "policy",
    }:
        raise OperatorSignatureError("operator signature problem fields are invalid")
    if value.get("schema") != PROBLEM_SCHEMA:
        raise OperatorSignatureError("operator signature problem schema is invalid")
    system = value.get("system")
    perturbations = value.get("perturbations")
    policy = value.get("policy")
    if not isinstance(system, Mapping) or set(system) != {
        "schema",
        "system_id",
        "operator_a",
        "source_b",
        "observation_c",
        "output_contract",
        "physics_contract",
        "provenance",
    }:
        raise OperatorSignatureError("normalized operator system is invalid")
    if system.get("schema") != SYSTEM_SCHEMA:
        raise OperatorSignatureError("operator system schema is invalid")
    _identifier(system.get("system_id"), "system_id")
    a = _decode_sparse_matrix(system.get("operator_a"), "operator_a")
    if a.shape[0] != a.shape[1]:
        raise OperatorSignatureError("operator_a must be square")
    n = a.shape[0]
    _decode_vector(system.get("source_b"), "source_b", expected_length=n)
    c = _decode_sparse_matrix(system.get("observation_c"), "observation_c")
    if c.shape[1] != n or c.shape[0] < 1:
        raise OperatorSignatureError("observation_c shape is invalid")
    output_contract = system.get("output_contract")
    if not isinstance(output_contract, Mapping) or set(output_contract) != {
        "reference_scales",
        "units",
        "normalized_output_norm",
        "contract_id",
    }:
        raise OperatorSignatureError("output contract is invalid")
    raw_scales = output_contract.get("reference_scales")
    raw_units = output_contract.get("units")
    if (
        not isinstance(raw_scales, list)
        or len(raw_scales) != c.shape[0]
        or any(_positive_finite(item, "output reference scale") <= 0 for item in raw_scales)
        or not isinstance(raw_units, list)
        or len(raw_units) != c.shape[0]
    ):
        raise OperatorSignatureError("output contract dimensions are invalid")
    for unit in raw_units:
        _nonempty_text(unit, "output unit")
    if output_contract.get("normalized_output_norm") != (
        "sum_j_abs(y_j/reference_scale_j)"
    ):
        raise OperatorSignatureError("normalized output norm is unsupported")
    contract_id = output_contract.get("contract_id")
    if contract_id is not None:
        _identifier(contract_id, "output_contract_id")
    physics_contract = system.get("physics_contract")
    if not isinstance(physics_contract, Mapping) or set(physics_contract) != {
        "physics_contract_sha256",
        "physics_invariant_report_sha256",
        "compiler_verifies_maxwell_contract",
    }:
        raise OperatorSignatureError("physics contract is invalid")
    _optional_sha256(
        physics_contract.get("physics_contract_sha256"), "physics_contract_sha256"
    )
    _optional_sha256(
        physics_contract.get("physics_invariant_report_sha256"),
        "physics_invariant_report_sha256",
    )
    if physics_contract.get("compiler_verifies_maxwell_contract") is not False:
        raise OperatorSignatureError("Maxwell physics verification claim is invalid")
    system_provenance = system.get("provenance")
    if not isinstance(system_provenance, Mapping) or set(system_provenance) != {
        "assembler",
        "assembler_version",
        "artifact_sha256",
        "basis_identity_sha256",
        "assembler_authority_sha256",
    }:
        raise OperatorSignatureError("operator provenance is invalid")
    _nonempty_text(system_provenance.get("assembler"), "assembler")
    _nonempty_text(system_provenance.get("assembler_version"), "assembler_version")
    _sha256(system_provenance.get("artifact_sha256"), "artifact_sha256")
    _optional_sha256(
        system_provenance.get("basis_identity_sha256"), "basis_identity_sha256"
    )
    _optional_sha256(
        system_provenance.get("assembler_authority_sha256"),
        "assembler_authority_sha256",
    )
    if not isinstance(perturbations, list) or not perturbations:
        raise OperatorSignatureError("normalized perturbations are invalid")
    fault_ids: list[str] = []
    for item in perturbations:
        if not isinstance(item, Mapping) or set(item) != {
            "schema",
            "fault_id",
            "delta_a",
            "delta_b",
            "delta_c",
            "reassembly_samples",
            "provenance",
        }:
            raise OperatorSignatureError("normalized perturbation is invalid")
        if item.get("schema") != PERTURBATION_SCHEMA:
            raise OperatorSignatureError("perturbation schema is invalid")
        fault_ids.append(_identifier(item.get("fault_id"), "fault_id"))
        if _decode_sparse_matrix(item.get("delta_a"), "delta_a").shape != (n, n):
            raise OperatorSignatureError("delta_a shape is invalid")
        _decode_vector(item.get("delta_b"), "delta_b", expected_length=n)
        if _decode_sparse_matrix(item.get("delta_c"), "delta_c").shape != c.shape:
            raise OperatorSignatureError("delta_c shape is invalid")
        raw_samples = item.get("reassembly_samples")
        if not isinstance(raw_samples, list):
            raise OperatorSignatureError("normalized reassembly samples are invalid")
        for sample in raw_samples:
            _decode_reassembly_sample_for_normalization(
                sample,
                nominal_n=n,
                output_m=c.shape[0],
                nominal_basis_identity_sha256=system_provenance[
                    "basis_identity_sha256"
                ],
                nominal_output_contract_id=contract_id,
                nominal_assembler_authority_sha256=system_provenance[
                    "assembler_authority_sha256"
                ],
            )
        if [sample["epsilon"] for sample in raw_samples] != sorted(
            sample["epsilon"] for sample in raw_samples
        ):
            raise OperatorSignatureError("reassembly sample order is invalid")
        _validate_provenance(
            item.get("provenance"), ("generator", "generator_version")
        )
    if fault_ids != sorted(fault_ids) or len(fault_ids) != len(set(fault_ids)):
        raise OperatorSignatureError("normalized fault order or uniqueness is invalid")
    expected_policy_fields = {
        "algorithm",
        "epsilons",
        "maximum_relative_remainder",
        "maximum_neumann_ratio",
        "minimum_empirical_order",
        "maximum_condition_number",
        "solve_residual_tolerance",
        "direct_adjoint_tolerance",
        "maximum_exact_norm_dimension",
        "require_reassembly_evidence",
        "maximum_reassembly_derivative_relative_error",
        "maximum_reassembly_derivative_consistency",
        "maximum_transfer_output_relative_error",
        "reassembly_derivative_absolute_floor_factor",
        "maximum_central_even_contraction",
        "norm_model",
        "remainder_model",
        "signature_source_model",
    }
    if not isinstance(policy, Mapping) or set(policy) != expected_policy_fields:
        raise OperatorSignatureError("operator signature policy is invalid")
    if policy.get("algorithm") != ALGORITHM:
        raise OperatorSignatureError("operator signature algorithm is unsupported")
    # Re-normalization supplies strict numeric and enum validation.
    return _normalize_problem(
        {
            "system_id": system["system_id"],
            "operator_a": a,
            "source_b": _decode_vector(system["source_b"], "source_b"),
            "observation_c": c,
            "assembler": system_provenance["assembler"],
            "assembler_version": system_provenance["assembler_version"],
            "artifact_sha256": system_provenance["artifact_sha256"],
            "output_reference_scales": raw_scales,
            "output_units": raw_units,
            "basis_identity_sha256": system_provenance["basis_identity_sha256"],
            "output_contract_id": contract_id,
            "assembler_authority_sha256": system_provenance[
                "assembler_authority_sha256"
            ],
            "physics_contract_sha256": physics_contract["physics_contract_sha256"],
            "physics_invariant_report_sha256": physics_contract[
                "physics_invariant_report_sha256"
            ],
        },
        [
            {
                "fault_id": item["fault_id"],
                "delta_a": _decode_sparse_matrix(item["delta_a"], "delta_a"),
                "delta_b": _decode_vector(item["delta_b"], "delta_b"),
                "delta_c": _decode_sparse_matrix(item["delta_c"], "delta_c"),
                "reassembly_samples": [
                    _decode_reassembly_sample_for_normalization(
                        sample,
                        nominal_n=n,
                        output_m=c.shape[0],
                        nominal_basis_identity_sha256=system_provenance[
                            "basis_identity_sha256"
                        ],
                        nominal_output_contract_id=contract_id,
                        nominal_assembler_authority_sha256=system_provenance[
                            "assembler_authority_sha256"
                        ],
                    )
                    for sample in item["reassembly_samples"]
                ],
                "generator": item["provenance"]["generator"],
                "generator_version": item["provenance"]["generator_version"],
                "artifact_sha256": item["provenance"]["artifact_sha256"],
            }
            for item in perturbations
        ],
        epsilons=policy["epsilons"],
        maximum_relative_remainder=policy["maximum_relative_remainder"],
        maximum_neumann_ratio=policy["maximum_neumann_ratio"],
        minimum_empirical_order=policy["minimum_empirical_order"],
        maximum_condition_number=policy["maximum_condition_number"],
        solve_residual_tolerance=policy["solve_residual_tolerance"],
        direct_adjoint_tolerance=policy["direct_adjoint_tolerance"],
        maximum_exact_norm_dimension=policy["maximum_exact_norm_dimension"],
        require_reassembly_evidence=policy["require_reassembly_evidence"],
        maximum_reassembly_derivative_relative_error=policy[
            "maximum_reassembly_derivative_relative_error"
        ],
        maximum_reassembly_derivative_consistency=policy[
            "maximum_reassembly_derivative_consistency"
        ],
        maximum_transfer_output_relative_error=policy[
            "maximum_transfer_output_relative_error"
        ],
        reassembly_derivative_absolute_floor_factor=policy[
            "reassembly_derivative_absolute_floor_factor"
        ],
        maximum_central_even_contraction=policy[
            "maximum_central_even_contraction"
        ],
    )


def _compile_normalized_problem(
    problem: Mapping[str, Any], *, evaluator_key_id: str, evaluator_signing_key: bytes
) -> dict[str, Any]:
    problem = _validate_normalized_problem(problem)
    key_id = _identifier(evaluator_key_id, "evaluator_key_id")
    key = _trusted_key(evaluator_signing_key, "evaluator_signing_key")
    policy = problem["policy"]
    system = problem["system"]
    a = _decode_sparse_matrix(system["operator_a"], "operator_a").tocsc()
    b = _decode_vector(system["source_b"], "source_b")
    c = _decode_sparse_matrix(system["observation_c"], "observation_c").tocsr()
    output_scales = np.asarray(
        system["output_contract"]["reference_scales"], dtype=float
    )
    n = a.shape[0]
    problem_sha256 = sha256_json(problem)

    base = {
        "schema": REPORT_SCHEMA,
        "problem": problem,
        "problem_sha256": problem_sha256,
        "claims": {
            "operator_derived_signatures": False,
            "direct_adjoint_parity": False,
            "linear_regime_certified": False,
            "native_solver_evidence": False,
            "performance_improvement": False,
            "hmac_proves_physical_truth": False,
            "formal_floating_point_error_bound": False,
            "assembled_linear_operator_correctness_only": True,
            "maxwell_physics_certified": False,
            "de_rham_gauge_boundary_contract_verified": False,
            "passivity_reciprocity_energy_invariants_verified": False,
            "representation_invariant_operator_conditioning": False,
            "real_assembly_derivative_certified": False,
        },
    }
    if n > int(policy["maximum_exact_norm_dimension"]):
        return _finish_report(
            {
                **base,
                "terminal": "insufficient_evidence",
                "base_solution": None,
                "signatures": [],
                "limitation": {
                    "reason": "exact_norm_dimension_cap_exceeded",
                    "system_dimension": n,
                    "maximum_exact_norm_dimension": policy[
                        "maximum_exact_norm_dimension"
                    ],
                },
            },
            key_id,
            key,
        )
    try:
        lu = splu(a)
    except RuntimeError:
        return _finish_report(
            {
                **base,
                "terminal": "singular_operator",
                "base_solution": None,
                "signatures": [],
                "limitation": {"reason": "base_sparse_factorization_failed"},
            },
            key_id,
            key,
        )

    a_norm = _sparse_one_norm(a)
    inverse_certificate = _inverse_one_norm_certificate(lu, a)
    inverse_norm = inverse_certificate["computed_one_norm"]
    inverse_upper = inverse_certificate["residual_inflated_upper_bound"]
    condition_number = a_norm * inverse_upper
    try:
        u = np.asarray(lu.solve(b), dtype=np.complex128)
    except (RuntimeError, ValueError) as exc:
        raise OperatorSignatureError("base solve failed") from exc
    if not _finite_array(u):
        return _finish_report(
            {
                **base,
                "terminal": "singular_operator",
                "base_solution": None,
                "signatures": [],
                "limitation": {"reason": "base_solution_is_nonfinite"},
            },
            key_id,
            key,
        )
    base_residual = _relative_residual(a, u, b)
    y = np.asarray(c @ u, dtype=np.complex128).reshape(-1)
    base_solution = {
        "state": _encode_complex_values(u),
        "output": _encode_complex_values(y),
        "normalized_output_one_norm": _stable_float(
            _scaled_output_one_norm(y, output_scales)
        ),
        "relative_solve_residual": _stable_float(base_residual),
        "operator_one_norm": _stable_float(a_norm),
        "inverse_operator_one_norm": _stable_float(inverse_norm),
        "inverse_operator_one_norm_upper_bound": _finite_or_none(inverse_upper),
        "inverse_column_residual_one_norm": _stable_float(
            inverse_certificate["column_residual_one_norm"]
        ),
        "condition_number_one_norm": _finite_or_none(condition_number),
        "condition_number_method": "complete_columns_floating_point_sparse_solves",
        "complete_inverse_column_enumeration": True,
        "formal_roundoff_certificate": False,
    }
    if (
        not math.isfinite(condition_number)
        or condition_number > float(policy["maximum_condition_number"])
        or base_residual > float(policy["solve_residual_tolerance"])
    ):
        return _finish_report(
            {
                **base,
                "terminal": "ill_conditioned",
                "base_solution": base_solution,
                "signatures": [],
                "limitation": {
                    "reason": (
                        "condition_number_exceeds_policy"
                        if condition_number > float(policy["maximum_condition_number"])
                        else "base_solve_residual_exceeds_policy"
                    )
                },
            },
            key_id,
            key,
        )

    signatures = [
        _compile_signature(
            item,
            a=a,
            b=b,
            c=c,
            lu=lu,
            u=u,
            y=y,
            output_scales=output_scales,
            inverse_a_upper=inverse_upper,
            policy=policy,
        )
        for item in problem["perturbations"]
    ]
    parity_ok = all(item["direct_adjoint_parity"]["passes"] for item in signatures)
    regime_ok = all(item["remainder_certificate"]["passes"] for item in signatures)
    reassembly_ok = all(
        item["reassembly_certificate"]["terminal"] == "certified"
        for item in signatures
    )
    reassembly_missing = bool(policy["require_reassembly_evidence"]) and any(
        item["reassembly_certificate"]["terminal"]
        in {"manual_catalog_only", "insufficient_reassembly_evidence"}
        for item in signatures
    )
    terminal = (
        "insufficient_evidence"
        if reassembly_missing
        else (
            "certified"
            if parity_ok and regime_ok
            else "outside_certified_linear_regime"
        )
    )
    claims = dict(base["claims"])
    claims.update(
        {
            "operator_derived_signatures": True,
            "direct_adjoint_parity": parity_ok,
            "linear_regime_certified": parity_ok and regime_ok,
            "real_assembly_derivative_certified": reassembly_ok,
        }
    )
    return _finish_report(
        {
            **base,
            "terminal": terminal,
            "claims": claims,
            "base_solution": base_solution,
            "signatures": signatures,
            "limitation": (
                None
                if terminal == "certified"
                else {
                    "reason": (
                        "required_reassembly_evidence_is_missing_or_untrusted"
                        if terminal == "insufficient_evidence"
                        else "one_or_more_faults_failed_certificate"
                    )
                }
            ),
        },
        key_id,
        key,
    )


def _compile_signature(
    item: Mapping[str, Any],
    *,
    a: sparse.csc_matrix,
    b: np.ndarray,
    c: sparse.csr_matrix,
    lu: Any,
    u: np.ndarray,
    y: np.ndarray,
    output_scales: np.ndarray,
    inverse_a_upper: float,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    da = _decode_sparse_matrix(item["delta_a"], "delta_a").tocsc()
    db = _decode_vector(item["delta_b"], "delta_b")
    dc = _decode_sparse_matrix(item["delta_c"], "delta_c").tocsr()
    reassembly_certificate, reassembled_by_epsilon = (
        _compile_reassembly_certificate(
            item,
            nominal_a=a,
            nominal_b=b,
            nominal_c=c,
            declared_da=da,
            declared_db=db,
            declared_dc=dc,
            output_scales=output_scales,
            policy=policy,
        )
    )
    with np.errstate(over="ignore", invalid="ignore"):
        tangent_rhs = np.asarray(db - da @ u, dtype=np.complex128)
    if not _finite_array(tangent_rhs):
        return _failed_signature(
            item, reassembly_certificate, "nonfinite_tangent_rhs"
        )
    try:
        du = np.asarray(lu.solve(tangent_rhs), dtype=np.complex128)
    except (RuntimeError, ValueError):
        return _failed_signature(item, reassembly_certificate, "tangent_solve_failed")
    if not _finite_array(du):
        return _failed_signature(
            item, reassembly_certificate, "nonfinite_tangent_solution"
        )
    scaled_c = sparse.diags(1.0 / output_scales, format="csr") @ c
    scaled_dc = sparse.diags(1.0 / output_scales, format="csr") @ dc
    c_norm = _sparse_one_norm(scaled_c)
    dc_norm = _sparse_one_norm(scaled_dc)
    base_state_residual = np.asarray(b - a @ u, dtype=np.complex128)
    base_state_error_bound = inverse_a_upper * float(
        np.linalg.norm(base_state_residual, ord=1)
    )
    tangent_residual = np.asarray(
        tangent_rhs - a @ du, dtype=np.complex128
    )
    tangent_state_error_bound = inverse_a_upper * (
        float(np.linalg.norm(tangent_residual, ord=1))
        + _sparse_one_norm(da) * base_state_error_bound
    )
    direct_output_uncertainty = (
        c_norm * tangent_state_error_bound + dc_norm * base_state_error_bound
    )
    dy_direct = np.asarray(c @ du + dc @ u, dtype=np.complex128).reshape(-1)
    dy_adjoint, maximum_adjoint_residual, adjoint_solve_uncertainty = (
        _adjoint_output(
            c,
            dc,
            lu,
            tangent_rhs,
            u,
            operator_a=a,
            inverse_a_upper=inverse_a_upper,
            output_scales=output_scales,
        )
    )
    if not (_finite_array(dy_direct) and _finite_array(dy_adjoint)):
        return _failed_signature(
            item, reassembly_certificate, "nonfinite_output_signature"
        )
    adjoint_output_uncertainty = (
        adjoint_solve_uncertainty
        + c_norm * inverse_a_upper * _sparse_one_norm(da) * base_state_error_bound
        + dc_norm * base_state_error_bound
    )
    parity_abs = _scaled_output_one_norm(
        dy_direct - dy_adjoint, output_scales
    )
    signature_norm = _scaled_output_one_norm(dy_direct, output_scales)
    parity_scale = max(
        signature_norm, 128.0 * np.finfo(float).eps
    )
    parity_rel = parity_abs / parity_scale
    uncertainty_relative = max(
        direct_output_uncertainty, adjoint_output_uncertainty
    ) / parity_scale
    parity_pass = (
        parity_abs
        <= direct_output_uncertainty
        + adjoint_output_uncertainty
        + float(policy["direct_adjoint_tolerance"]) * parity_scale
        and uncertainty_relative <= float(policy["direct_adjoint_tolerance"])
    )
    beta_certificate = _inverse_product_one_norm_certificate(
        lu, a, da, inverse_a_upper
    )
    beta = beta_certificate["residual_inflated_upper_bound"]
    b_du_rhs = np.asarray(da @ du).reshape(-1)
    b_du_certificate = _solve_vector_norm_upper(
        lu, a, b_du_rhs, inverse_a_upper
    )
    if not (
        math.isfinite(beta)
        and math.isfinite(b_du_certificate["residual_inflated_upper_bound"])
    ):
        return _failed_signature(
            item, reassembly_certificate, "nonfinite_perturbation_gain"
        )
    du_norm = float(np.linalg.norm(du, ord=1))

    samples: list[dict[str, Any]] = []
    for epsilon in policy["epsilons"]:
        samples.append(
            _epsilon_sample(
                float(epsilon),
                a=a,
                b=b,
                c=c,
                da=da,
                db=db,
                dc=dc,
                u=u,
                du=du,
                y=y,
                dy=dy_direct,
                output_scales=output_scales,
                beta=beta,
                b_du_norm=b_du_certificate["residual_inflated_upper_bound"],
                c_norm=c_norm,
                dc_norm=dc_norm,
                du_norm=du_norm,
                policy=policy,
                reassembled_operator_family=reassembled_by_epsilon.get(
                    float(epsilon)
                ),
            )
        )
    empirical = _empirical_order(samples, float(policy["minimum_empirical_order"]))
    samples_pass = all(sample["passes"] for sample in samples)
    reassembly_pass = (
        reassembly_certificate["terminal"] == "certified"
        or (
            not policy["require_reassembly_evidence"]
            and reassembly_certificate["terminal"] == "manual_catalog_only"
        )
    )
    certificate_pass = (
        parity_pass and samples_pass and empirical["passes"] and reassembly_pass
    )
    return {
        "fault_id": item["fault_id"],
        "tangent_rhs": _encode_complex_values(tangent_rhs),
        "state_signature_du": _encode_complex_values(du),
        "output_signature_dy": _encode_complex_values(dy_direct),
        "adjoint_output_signature_dy": _encode_complex_values(dy_adjoint),
        "direct_adjoint_parity": {
            "absolute_one_norm_error": _stable_float(parity_abs),
            "relative_one_norm_error": _stable_float(parity_rel),
            "base_state_error_upper_bound": _stable_float(
                base_state_error_bound
            ),
            "tangent_state_error_upper_bound": _stable_float(
                tangent_state_error_bound
            ),
            "direct_scaled_output_uncertainty_upper_bound": _stable_float(
                direct_output_uncertainty
            ),
            "adjoint_scaled_output_uncertainty_upper_bound": _stable_float(
                adjoint_output_uncertainty
            ),
            "maximum_adjoint_residual_infinity_norm": _stable_float(
                maximum_adjoint_residual
            ),
            "relative_signature_uncertainty_upper_bound": _stable_float(
                uncertainty_relative
            ),
            "tolerance": policy["direct_adjoint_tolerance"],
            "passes": bool(parity_pass),
        },
        "perturbation_gain": {
            "inverse_delta_a_one_norm": _stable_float(beta),
            "computed_inverse_delta_a_one_norm": _stable_float(
                beta_certificate["computed_one_norm"]
            ),
            "column_residual_one_norm": _stable_float(
                beta_certificate["column_residual_one_norm"]
            ),
            "method": "complete_columns_floating_point_sparse_solves",
            "complete_column_enumeration": True,
            "formal_roundoff_certificate": False,
        },
        "reassembly_certificate": reassembly_certificate,
        "exact_sweep": samples,
        "remainder_certificate": {
            "model": "goal_oriented_perturbed_adjoint_residual_bound/1.0",
            "global_neumann_bound_retained_as_stability_diagnostic": True,
            "global_neumann_output_bound_is_accuracy_gate": False,
            "target_functional_bound_is_accuracy_gate": True,
            "formal_interval_roundoff_proof": False,
            "empirical_order": empirical,
            "all_epsilon_samples_pass": samples_pass,
            "passes": certificate_pass,
        },
    }


def _failed_signature(
    item: Mapping[str, Any],
    reassembly_certificate: Mapping[str, Any],
    reason: str,
) -> dict[str, Any]:
    return {
        "fault_id": item["fault_id"],
        "tangent_rhs": None,
        "state_signature_du": None,
        "output_signature_dy": None,
        "adjoint_output_signature_dy": None,
        "direct_adjoint_parity": {
            "passes": False,
            "limitation": reason,
        },
        "perturbation_gain": None,
        "reassembly_certificate": dict(reassembly_certificate),
        "exact_sweep": [],
        "remainder_certificate": {
            "model": "goal_oriented_perturbed_adjoint_residual_bound/1.0",
            "empirical_order": None,
            "all_epsilon_samples_pass": False,
            "passes": False,
            "limitation": reason,
        },
    }


def _compile_reassembly_certificate(
    item: Mapping[str, Any],
    *,
    nominal_a: sparse.csc_matrix,
    nominal_b: np.ndarray,
    nominal_c: sparse.csr_matrix,
    declared_da: sparse.csc_matrix,
    declared_db: np.ndarray,
    declared_dc: sparse.csr_matrix,
    output_scales: np.ndarray,
    policy: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[float, tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]]]:
    samples = item["reassembly_samples"]
    if not samples:
        return (
            {
                "terminal": "manual_catalog_only",
                "sample_count": 0,
                "finite_difference_scheme": None,
                "derivative_metrics": None,
                "artifact_bindings": [],
                "real_assembly_derivative_certified": False,
                "limitation": (
                    "no evaluator-owned perturbed/pristine reassembly evidence"
                ),
            },
            {},
        )

    projected: dict[
        float, tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]
    ] = {}
    delta_families: dict[
        float, tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]
    ] = {}
    artifacts: list[dict[str, Any]] = []
    projection_rows: list[dict[str, Any]] = []
    binding_failure = False
    transfer_failure = False
    for raw in samples:
        binding = raw["contract_binding"]
        if not (
            binding["output_contract_matches_nominal"]
            and binding["assembler_authority_matches_nominal"]
        ):
            binding_failure = True
        transfer = raw["transfer"]
        if transfer["mode"] == "missing_or_untrusted_basis_transfer":
            transfer_failure = True
            continue
        if (
            transfer["mode"] == "petrov_galerkin_declared_transfer"
            and not transfer["left_inverse_validated"]
        ):
            transfer_failure = True
            continue
        perturbation, pristine = _project_reassembly_pair(raw)
        delta_a = (perturbation[0] - pristine[0]).tocsc()
        delta_b = np.asarray(perturbation[1] - pristine[1], dtype=np.complex128)
        delta_c = (perturbation[2] - pristine[2]).tocsr()
        epsilon = float(raw["epsilon"])
        delta_families[epsilon] = (delta_a, delta_b, delta_c)
        projected[epsilon] = (
            (nominal_a + delta_a).tocsc(),
            nominal_b + delta_b,
            (nominal_c + delta_c).tocsr(),
        )
        projection_rows.append(
            _projection_output_consistency(
                raw,
                projected[epsilon],
                nominal_a,
                nominal_b,
                nominal_c,
                output_scales,
                policy,
            )
        )
        artifacts.append(
            {
                "epsilon": epsilon,
                "perturbed_artifact_sha256": raw["provenance"]["artifact_sha256"],
                "pristine_artifact_sha256": raw["provenance"][
                    "pristine_artifact_sha256"
                ],
                "transfer_mode": transfer["mode"],
                "assembler": raw["provenance"]["assembler"],
                "assembler_version": raw["provenance"]["assembler_version"],
            }
        )
    if binding_failure:
        return (
            _failed_reassembly_certificate(
                "contract_or_assembler_authority_mismatch", samples, artifacts
            ),
            projected,
        )
    if transfer_failure:
        return (
            _failed_reassembly_certificate(
                "missing_or_invalid_basis_transfer", samples, artifacts
            ),
            projected,
        )
    maximum_projection_error = max(
        (
            (
                float(row["relative_output_increment_error"])
                if row["relative_output_increment_error"] is not None
                else math.inf
            )
            for row in projection_rows
        ),
        default=math.inf,
    )
    if (
        not math.isfinite(maximum_projection_error)
        or maximum_projection_error
        > float(policy["maximum_transfer_output_relative_error"])
    ):
        result = _failed_reassembly_certificate(
            "projected_family_disagrees_with_native_reassembled_output_increment",
            samples,
            artifacts,
        )
        result["projection_output_consistency"] = projection_rows
        result["maximum_projection_output_relative_error"] = _finite_or_none(
            maximum_projection_error
        )
        return result, projected
    missing_sweep = [
        epsilon
        for epsilon in policy["epsilons"]
        if float(epsilon) not in projected
    ]
    if missing_sweep and policy["require_reassembly_evidence"]:
        result = _failed_reassembly_certificate(
            "missing_reassembled_operator_for_epsilon_sweep", samples, artifacts
        )
        result["missing_positive_epsilons"] = missing_sweep
        return result, projected

    stencil = _select_reassembly_stencil(delta_families)
    if stencil is None:
        return (
            _failed_reassembly_certificate(
                "at_least_two_derivative_resolutions_are_required",
                samples,
                artifacts,
            ),
            projected,
        )
    fine = stencil["fine_derivative"]
    coarse = stencil["coarse_derivative"]
    derivative_metrics = _reassembly_derivative_metrics(
        fine,
        coarse,
        (declared_da, declared_db, declared_dc),
        output_scales,
        additional_comparisons=stencil["comparison_derivatives"][1:],
        nominal_reference=(nominal_a, nominal_b, nominal_c),
        absolute_floor_factor=float(
            policy["reassembly_derivative_absolute_floor_factor"]
        ),
    )
    maximum_error = max(
        channel["declared_derivative_relative_error"]
        for channel in derivative_metrics.values()
    )
    maximum_consistency = max(
        channel["two_resolution_relative_difference"]
        for channel in derivative_metrics.values()
    )
    error_pass = maximum_error <= float(
        policy["maximum_reassembly_derivative_relative_error"]
    )
    consistency_pass = maximum_consistency <= float(
        policy["maximum_reassembly_derivative_consistency"]
    )
    even_contraction = _central_even_contraction(
        stencil.get("central_even_terms", []),
        nominal_a,
        nominal_b,
        nominal_c,
        output_scales,
        float(policy["reassembly_derivative_absolute_floor_factor"]),
    )
    nonsmooth_pass = (
        even_contraction is None
        or even_contraction <= float(policy["maximum_central_even_contraction"])
    )
    central_scheme = stencil["scheme"].startswith("two_resolution_central")
    terminal = (
        "certified"
        if error_pass and consistency_pass and central_scheme and nonsmooth_pass
        else (
            "declared_derivative_mismatch"
            if not error_pass
            else (
                "derivative_inconsistent_or_nonsmooth"
                if not consistency_pass or not nonsmooth_pass
                else "directional_derivative_only"
            )
        )
    )
    return (
        {
            "terminal": terminal,
            "sample_count": len(samples),
            "finite_difference_scheme": stencil["scheme"],
            "fine_resolution": stencil["fine_resolution"],
            "coarse_resolution": stencil["coarse_resolution"],
            "derivative_metrics": derivative_metrics,
            "maximum_declared_derivative_relative_error": _stable_float(
                maximum_error
            ),
            "maximum_two_resolution_relative_difference": _stable_float(
                maximum_consistency
            ),
            "maximum_derivative_error_policy": policy[
                "maximum_reassembly_derivative_relative_error"
            ],
            "maximum_derivative_consistency_policy": policy[
                "maximum_reassembly_derivative_consistency"
            ],
            "maximum_central_even_contraction_observed": (
                None if even_contraction is None else _stable_float(even_contraction)
            ),
            "maximum_central_even_contraction_policy": policy[
                "maximum_central_even_contraction"
            ],
            "artifact_bindings": artifacts,
            "projection_output_consistency": projection_rows,
            "maximum_projection_output_relative_error": _stable_float(
                maximum_projection_error
            ),
            "maximum_projection_output_error_policy": policy[
                "maximum_transfer_output_relative_error"
            ],
            "pristine_control_required_and_used": True,
            "signed_central_derivative_certified": central_scheme,
            "real_assembly_derivative_certified": terminal == "certified",
            "formal_nonsmoothness_proof": False,
            "limitation": (
                None
                if terminal == "certified"
                else "reassembled derivative failed the declared gate"
            ),
        },
        projected,
    )


def _failed_reassembly_certificate(
    reason: str, samples: Sequence[Mapping[str, Any]], artifacts: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "terminal": "insufficient_reassembly_evidence",
        "sample_count": len(samples),
        "finite_difference_scheme": None,
        "derivative_metrics": None,
        "artifact_bindings": artifacts,
        "real_assembly_derivative_certified": False,
        "limitation": reason,
    }


def _projection_output_consistency(
    raw: Mapping[str, Any],
    effective_family: tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
    nominal_a: sparse.csc_matrix,
    nominal_b: np.ndarray,
    nominal_c: sparse.csr_matrix,
    output_scales: np.ndarray,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare native paired output change with the projected hybrid family."""

    perturbed_a = _decode_sparse_matrix(raw["operator_a"], "reassembled operator_a").tocsc()
    perturbed_b = _decode_vector(raw["source_b"], "reassembled source_b")
    perturbed_c = _decode_sparse_matrix(
        raw["observation_c"], "reassembled observation_c"
    ).tocsr()
    pristine_a = _decode_sparse_matrix(
        raw["pristine_operator_a"], "pristine operator_a"
    ).tocsc()
    pristine_b = _decode_vector(raw["pristine_source_b"], "pristine source_b")
    pristine_c = _decode_sparse_matrix(
        raw["pristine_observation_c"], "pristine observation_c"
    ).tocsr()
    perturbed_solve = _checked_reassembly_solve(
        perturbed_a, perturbed_b, policy
    )
    pristine_solve = _checked_reassembly_solve(pristine_a, pristine_b, policy)
    nominal_solve = _checked_reassembly_solve(nominal_a, nominal_b, policy)
    effective_solve = _checked_reassembly_solve(
        effective_family[0], effective_family[1], policy
    )
    diagnostics = {
        "perturbed": perturbed_solve[1],
        "pristine": pristine_solve[1],
        "nominal": nominal_solve[1],
        "projected_effective": effective_solve[1],
    }
    if not all(value["passes"] for value in diagnostics.values()):
        return {
            "epsilon": raw["epsilon"],
            "status": "solve_condition_or_residual_gate_failed",
            "relative_output_increment_error": None,
            "solve_diagnostics": diagnostics,
        }
    native_perturbed_u = perturbed_solve[0]
    native_pristine_u = pristine_solve[0]
    nominal_u = nominal_solve[0]
    effective_u = effective_solve[0]
    native_increment = np.asarray(
        perturbed_c @ native_perturbed_u - pristine_c @ native_pristine_u,
        dtype=np.complex128,
    ).reshape(-1)
    projected_increment = np.asarray(
        effective_family[2] @ effective_u - nominal_c @ nominal_u,
        dtype=np.complex128,
    ).reshape(-1)
    if not (_finite_array(native_increment) and _finite_array(projected_increment)):
        return {
            "epsilon": raw["epsilon"],
            "status": "nonfinite_output_increment",
            "relative_output_increment_error": None,
            "solve_diagnostics": diagnostics,
        }
    native_norm = _scaled_output_one_norm(native_increment, output_scales)
    projected_norm = _scaled_output_one_norm(projected_increment, output_scales)
    error = _scaled_output_one_norm(
        native_increment - projected_increment, output_scales
    )
    reference = max(native_norm, projected_norm, np.finfo(float).tiny)
    return {
        "epsilon": raw["epsilon"],
        "status": "evaluated",
        "native_scaled_output_increment_one_norm": _stable_float(native_norm),
        "projected_scaled_output_increment_one_norm": _stable_float(
            projected_norm
        ),
        "relative_output_increment_error": _stable_float(error / reference),
        "native_output_increment": _encode_complex_values(native_increment),
        "projected_output_increment": _encode_complex_values(projected_increment),
        "native_and_projected_solves_share_evaluator_numerics": True,
        "solve_diagnostics": diagnostics,
    }


def _checked_reassembly_solve(
    operator: sparse.csc_matrix,
    source: np.ndarray,
    policy: Mapping[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    n = operator.shape[0]
    if n > int(policy["maximum_exact_norm_dimension"]):
        return None, {
            "passes": False,
            "reason": "exact_norm_dimension_cap_exceeded",
            "dimension": n,
        }
    try:
        lu = splu(operator)
        solution = np.asarray(lu.solve(source), dtype=np.complex128)
    except (RuntimeError, ValueError):
        return None, {"passes": False, "reason": "sparse_factorization_failed"}
    if not _finite_array(solution):
        return None, {"passes": False, "reason": "nonfinite_solution"}
    inverse = _inverse_one_norm_certificate(lu, operator)
    condition = _sparse_one_norm(operator) * inverse[
        "residual_inflated_upper_bound"
    ]
    residual = _relative_residual(operator, solution, source)
    passes = (
        math.isfinite(condition)
        and condition <= float(policy["maximum_condition_number"])
        and residual <= float(policy["solve_residual_tolerance"])
    )
    return solution, {
        "passes": bool(passes),
        "condition_number_one_norm_upper_bound": _finite_or_none(condition),
        "relative_solve_residual": _finite_or_none(residual),
        "formal_roundoff_certificate": False,
    }


def _project_reassembly_pair(
    raw: Mapping[str, Any],
) -> tuple[
    tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
    tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
]:
    perturbed_a = _decode_sparse_matrix(raw["operator_a"], "reassembled operator_a")
    perturbed_b = _decode_vector(raw["source_b"], "reassembled source_b")
    perturbed_c = _decode_sparse_matrix(
        raw["observation_c"], "reassembled observation_c"
    )
    pristine_a = _decode_sparse_matrix(raw["pristine_operator_a"], "pristine operator_a")
    pristine_b = _decode_vector(raw["pristine_source_b"], "pristine source_b")
    pristine_c = _decode_sparse_matrix(
        raw["pristine_observation_c"], "pristine observation_c"
    )
    transfer = raw["transfer"]
    if transfer["mode"] == "identity_by_matching_dof_lineage_digest":
        return (
            (perturbed_a.tocsc(), perturbed_b, perturbed_c.tocsr()),
            (pristine_a.tocsc(), pristine_b, pristine_c.tocsr()),
        )
    p = _decode_sparse_matrix(transfer["state_prolongation"], "state_prolongation")
    r = _decode_sparse_matrix(transfer["residual_restriction"], "residual_restriction")

    def project(
        operator: sparse.csr_matrix, source: np.ndarray, observation: sparse.csr_matrix
    ) -> tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]:
        return (
            (r @ operator @ p).tocsc(),
            np.asarray(r @ source, dtype=np.complex128).reshape(-1),
            (observation @ p).tocsr(),
        )

    return project(perturbed_a, perturbed_b, perturbed_c), project(
        pristine_a, pristine_b, pristine_c
    )


def _select_reassembly_stencil(
    deltas: Mapping[
        float, tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]
    ]
) -> dict[str, Any] | None:
    central_h = sorted(
        epsilon
        for epsilon in deltas
        if epsilon > 0.0 and -epsilon in deltas
    )
    if len(central_h) >= 2:
        fine_h, coarse_h = central_h[0], central_h[1]

        def central(h: float):
            positive = deltas[h]
            negative = deltas[-h]
            return (
                ((positive[0] - negative[0]) / (2.0 * h)).tocsc(),
                (positive[1] - negative[1]) / (2.0 * h),
                ((positive[2] - negative[2]) / (2.0 * h)).tocsr(),
            )

        derivatives = [central(h) for h in central_h]

        def even_term(h: float):
            positive = deltas[h]
            negative = deltas[-h]
            return (
                ((positive[0] + negative[0]) / (2.0 * h)).tocsc(),
                (positive[1] + negative[1]) / (2.0 * h),
                ((positive[2] + negative[2]) / (2.0 * h)).tocsr(),
            )

        return {
            "scheme": "two_resolution_central_pristine_control_difference",
            "fine_resolution": fine_h,
            "coarse_resolution": coarse_h,
            "fine_derivative": derivatives[0],
            "coarse_derivative": derivatives[1],
            "comparison_derivatives": derivatives[1:],
            "central_even_terms": [even_term(h) for h in central_h],
        }
    positive = sorted(epsilon for epsilon in deltas if epsilon > 0.0)
    negative = sorted(
        (epsilon for epsilon in deltas if epsilon < 0.0), key=abs
    )
    side = positive if len(positive) >= 2 else negative
    if len(side) < 2:
        return None
    fine_epsilon, coarse_epsilon = side[0], side[1]

    def one_sided(epsilon: float):
        delta = deltas[epsilon]
        return (
            (delta[0] / epsilon).tocsc(),
            delta[1] / epsilon,
            (delta[2] / epsilon).tocsr(),
        )

    derivatives = [one_sided(epsilon) for epsilon in side]
    return {
        "scheme": "two_resolution_one_sided_pristine_control_difference",
        "fine_resolution": abs(fine_epsilon),
        "coarse_resolution": abs(coarse_epsilon),
        "fine_derivative": derivatives[0],
        "coarse_derivative": derivatives[1],
        "comparison_derivatives": derivatives[1:],
        "central_even_terms": [],
    }


def _reassembly_derivative_metrics(
    fine: tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
    coarse: tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
    declared: tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
    output_scales: np.ndarray,
    *,
    additional_comparisons: Sequence[
        tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]
    ],
    nominal_reference: tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix],
    absolute_floor_factor: float,
) -> dict[str, dict[str, float]]:
    output_scaling = sparse.diags(1.0 / output_scales, format="csr")
    a_floor = absolute_floor_factor * max(
        _sparse_frobenius_norm(nominal_reference[0]), np.finfo(float).tiny
    )
    b_floor = absolute_floor_factor * max(
        float(np.linalg.norm(nominal_reference[1])), np.finfo(float).tiny
    )
    c_floor = absolute_floor_factor * max(
        _sparse_frobenius_norm(output_scaling @ nominal_reference[2]),
        np.finfo(float).tiny,
    )

    def sparse_metrics(
        fine_value: sparse.spmatrix,
        coarse_value: sparse.spmatrix,
        declared_value: sparse.spmatrix,
        additional_values: Sequence[sparse.spmatrix],
        absolute_floor: float,
    ) -> dict[str, float]:
        fine_norm = _sparse_frobenius_norm(fine_value)
        coarse_norm = _sparse_frobenius_norm(coarse_value)
        declared_norm = _sparse_frobenius_norm(declared_value)
        derivative_scale = max(fine_norm, declared_norm, absolute_floor)
        consistency_scale = max(fine_norm, coarse_norm, np.finfo(float).tiny)
        consistency = max(
            (
                _sparse_frobenius_norm(fine_value - candidate)
                / max(
                    fine_norm,
                    _sparse_frobenius_norm(candidate),
                    absolute_floor,
                )
                for candidate in (coarse_value, *additional_values)
            ),
            default=0.0,
        )
        return {
            "declared_derivative_relative_error": _stable_float(
                _sparse_frobenius_norm(fine_value - declared_value)
                / derivative_scale
            ),
            "two_resolution_relative_difference": _stable_float(
                consistency
            ),
        }

    fine_b_norm = float(np.linalg.norm(fine[1]))
    coarse_b_norm = float(np.linalg.norm(coarse[1]))
    declared_b_norm = float(np.linalg.norm(declared[1]))
    b_consistency = max(
        (
            float(np.linalg.norm(fine[1] - candidate[1]))
            / max(
                fine_b_norm,
                float(np.linalg.norm(candidate[1])),
                b_floor,
            )
            for candidate in (coarse, *additional_comparisons)
        ),
        default=0.0,
    )
    b_metrics = {
        "declared_derivative_relative_error": _stable_float(
            float(np.linalg.norm(fine[1] - declared[1]))
            / max(fine_b_norm, declared_b_norm, b_floor)
        ),
        "two_resolution_relative_difference": _stable_float(
            b_consistency
        ),
    }
    return {
        "operator_a": sparse_metrics(
            fine[0],
            coarse[0],
            declared[0],
            [candidate[0] for candidate in additional_comparisons],
            a_floor,
        ),
        "source_b": b_metrics,
        "observation_c": sparse_metrics(
            output_scaling @ fine[2],
            output_scaling @ coarse[2],
            output_scaling @ declared[2],
            [output_scaling @ candidate[2] for candidate in additional_comparisons],
            c_floor,
        ),
    }


def _central_even_contraction(
    terms: Sequence[tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]],
    nominal_a: sparse.csc_matrix,
    nominal_b: np.ndarray,
    nominal_c: sparse.csr_matrix,
    output_scales: np.ndarray,
    floor_factor: float,
) -> float | None:
    if len(terms) < 2:
        return None
    scaling = sparse.diags(1.0 / output_scales, format="csr")
    floors = (
        floor_factor
        * max(_sparse_frobenius_norm(nominal_a), np.finfo(float).tiny),
        floor_factor * max(float(np.linalg.norm(nominal_b)), np.finfo(float).tiny),
        floor_factor
        * max(
            _sparse_frobenius_norm(scaling @ nominal_c), np.finfo(float).tiny
        ),
    )

    def norms(term):
        return (
            _sparse_frobenius_norm(term[0]),
            float(np.linalg.norm(term[1])),
            _sparse_frobenius_norm(scaling @ term[2]),
        )

    values = [norms(term) for term in terms]
    ratios: list[float] = []
    for fine, coarse in zip(values, values[1:]):
        for channel in range(3):
            if coarse[channel] <= floors[channel] and fine[channel] <= floors[channel]:
                ratios.append(0.0)
            else:
                ratios.append(fine[channel] / max(coarse[channel], floors[channel]))
    return max(ratios, default=0.0)


def _sparse_frobenius_norm(matrix: sparse.spmatrix) -> float:
    return float(np.linalg.norm(np.asarray(matrix.data, dtype=np.complex128)))


def _failed_epsilon_sample(
    epsilon: float,
    *,
    status: str,
    neumann_ratio: float,
    operator_family_source: str,
    linearized_y: np.ndarray | None,
) -> dict[str, Any]:
    encoded_linearized = (
        _encode_complex_values(linearized_y)
        if linearized_y is not None and _finite_array(linearized_y)
        else None
    )
    return {
        "epsilon": _stable_float(epsilon),
        "status": status,
        "operator_family_source": operator_family_source,
        "neumann_ratio": _finite_or_none(neumann_ratio),
        "exact_output": None,
        "linearized_output": encoded_linearized,
        "relative_solve_residual": None,
        "scaled_output_remainder_one_norm": None,
        "output_remainder_resolution_floor": None,
        "relative_output_remainder": None,
        "global_neumann_output_remainder_bound": None,
        "relative_global_neumann_remainder_bound": None,
        "target_functional_output_remainder_bound": None,
        "relative_target_functional_remainder_bound": None,
        "target_functional_error_prediction": None,
        "global_bound_consistent_with_nonlinear_solve": False,
        "target_bound_consistent_with_nonlinear_solve": False,
        "passes": False,
    }


def _epsilon_sample(
    epsilon: float,
    *,
    a: sparse.csc_matrix,
    b: np.ndarray,
    c: sparse.csr_matrix,
    da: sparse.csc_matrix,
    db: np.ndarray,
    dc: sparse.csr_matrix,
    u: np.ndarray,
    du: np.ndarray,
    y: np.ndarray,
    dy: np.ndarray,
    output_scales: np.ndarray,
    beta: float,
    b_du_norm: float,
    c_norm: float,
    dc_norm: float,
    du_norm: float,
    policy: Mapping[str, Any],
    reassembled_operator_family: (
        tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix] | None
    ),
) -> dict[str, Any]:
    q = epsilon * beta
    if reassembled_operator_family is None:
        with np.errstate(over="ignore", invalid="ignore"):
            perturbed_a = (a + epsilon * da).tocsc()
            perturbed_b = b + epsilon * db
            perturbed_c = (c + epsilon * dc).tocsr()
        operator_family_source = "affine_manual_catalog_surrogate"
    else:
        perturbed_a, perturbed_b, perturbed_c = reassembled_operator_family
        perturbed_a = perturbed_a.tocsc()
        perturbed_b = np.asarray(perturbed_b, dtype=np.complex128).reshape(-1)
        perturbed_c = perturbed_c.tocsr()
        operator_family_source = (
            "nominal_basis_projected_perturbed_minus_pristine_control_family"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        linearized_y = y + epsilon * dy
        linearized_u = u + epsilon * du
    if not (
        _finite_array(perturbed_a.data)
        and _finite_array(perturbed_b)
        and _finite_array(perturbed_c.data)
        and _finite_array(linearized_y)
        and _finite_array(linearized_u)
        and math.isfinite(q)
    ):
        return _failed_epsilon_sample(
            epsilon,
            status="nonfinite_perturbed_inputs",
            neumann_ratio=q,
            operator_family_source=operator_family_source,
            linearized_y=linearized_y,
        )
    try:
        perturbed_lu = splu(perturbed_a)
        exact_u = np.asarray(perturbed_lu.solve(perturbed_b), dtype=np.complex128)
    except (RuntimeError, ValueError):
        return _failed_epsilon_sample(
            epsilon,
            status="singular_perturbed_operator",
            neumann_ratio=q,
            operator_family_source=operator_family_source,
            linearized_y=linearized_y,
        )
    if not _finite_array(exact_u):
        return _failed_epsilon_sample(
            epsilon,
            status="nonfinite_perturbed_solution",
            neumann_ratio=q,
            operator_family_source=operator_family_source,
            linearized_y=linearized_y,
        )
    residual = _relative_residual(perturbed_a, exact_u, perturbed_b)
    exact_y = np.asarray(perturbed_c @ exact_u, dtype=np.complex128).reshape(-1)
    remainder = _scaled_output_one_norm(
        exact_y - linearized_y, output_scales
    )
    normalized_y_norm = _scaled_output_one_norm(y, output_scales)
    normalized_correction_norm = _scaled_output_one_norm(
        epsilon * dy, output_scales
    )
    scale_floor = (
        128.0
        * np.finfo(float).eps
        * max(
            normalized_y_norm,
            normalized_correction_norm,
            np.finfo(float).tiny,
        )
    )
    correction_scale = max(
        normalized_correction_norm, scale_floor
    )
    relative_remainder = remainder / correction_scale
    if q < 1.0:
        delta_u_bound = epsilon * epsilon * b_du_norm / (1.0 - q)
        output_bound = (
            (c_norm + epsilon * dc_norm) * delta_u_bound
            + epsilon * epsilon * dc_norm * du_norm
        )
        relative_bound = output_bound / correction_scale
    else:
        output_bound = math.inf
        relative_bound = math.inf
    global_bound_consistent = (
        math.isfinite(output_bound)
        and remainder <= output_bound * (1.0 + _NUMERIC_SLACK) + 1e-13
    )
    target = _target_functional_remainder_bound(
        perturbed_a,
        perturbed_b,
        perturbed_c,
        perturbed_lu,
        linearized_u,
        linearized_y,
        exact_y,
        output_scales,
    )
    target_bound = target["output_remainder_upper_bound"]
    relative_target_bound = target_bound / correction_scale
    passes = (
        q <= float(policy["maximum_neumann_ratio"])
        and residual <= float(policy["solve_residual_tolerance"])
        and relative_remainder <= float(policy["maximum_relative_remainder"])
        and relative_target_bound <= float(policy["maximum_relative_remainder"])
        and target["bound_consistent_with_nonlinear_solve"]
        and target["inverse_residual_certificate_valid"]
        and _finite_array(exact_y)
    )
    return {
        "epsilon": _stable_float(epsilon),
        "status": "evaluated",
        "operator_family_source": operator_family_source,
        "neumann_ratio": _stable_float(q),
        "exact_output": _encode_complex_values(exact_y),
        "linearized_output": _encode_complex_values(linearized_y),
        "relative_solve_residual": _stable_float(residual),
        "scaled_output_remainder_one_norm": _stable_float(remainder),
        "output_remainder_resolution_floor": _stable_float(scale_floor),
        "relative_output_remainder": _stable_float(relative_remainder),
        "global_neumann_output_remainder_bound": (
            _stable_float(output_bound) if math.isfinite(output_bound) else None
        ),
        "relative_global_neumann_remainder_bound": (
            _stable_float(relative_bound) if math.isfinite(relative_bound) else None
        ),
        "target_functional_output_remainder_bound": _finite_or_none(target_bound),
        "relative_target_functional_remainder_bound": _finite_or_none(
            relative_target_bound
        ),
        "target_functional_error_prediction": _encode_complex_values(
            target["predicted_output_error"]
        ),
        "target_functional_state_residual_one_norm": _stable_float(
            target["state_residual_one_norm"]
        ),
        "maximum_adjoint_residual_infinity_norm": _stable_float(
            target["maximum_adjoint_residual_infinity_norm"]
        ),
        "floating_point_roundoff_guard": _stable_float(
            target["floating_point_roundoff_guard"]
        ),
        "perturbed_inverse_one_norm_upper_bound": _finite_or_none(
            target["inverse_one_norm_upper_bound"]
        ),
        "inverse_residual_certificate_valid": target[
            "inverse_residual_certificate_valid"
        ],
        "global_bound_consistent_with_nonlinear_solve": global_bound_consistent,
        "target_bound_consistent_with_nonlinear_solve": target[
            "bound_consistent_with_nonlinear_solve"
        ],
        "nonlinear_solve_is_independent_oracle": False,
        "passes": bool(passes),
    }


def _empirical_order(samples: Sequence[Mapping[str, Any]], minimum: float) -> dict[str, Any]:
    resolved = [
        item
        for item in samples
        if item["status"] == "evaluated"
        and item["scaled_output_remainder_one_norm"] is not None
        and item["output_remainder_resolution_floor"] is not None
        and float(item["scaled_output_remainder_one_norm"])
        > 32.0 * float(item["output_remainder_resolution_floor"])
    ]
    orders: list[float] = []
    for left, right in zip(resolved, resolved[1:]):
        e1 = float(left["epsilon"])
        e2 = float(right["epsilon"])
        r1 = float(left["scaled_output_remainder_one_norm"])
        r2 = float(right["scaled_output_remainder_one_norm"])
        if e2 > e1 and r2 > 0.0 and r1 > 0.0:
            orders.append(math.log(r2 / r1) / math.log(e2 / e1))
    if len(resolved) == 0:
        bounds_below_resolution = all(
            item["status"] == "evaluated"
            and item["target_functional_output_remainder_bound"] is not None
            and item["output_remainder_resolution_floor"] is not None
            and float(item["target_functional_output_remainder_bound"])
            <= 32.0 * float(item["output_remainder_resolution_floor"])
            for item in samples
        )
        return {
            "status": "not_numerically_resolved",
            "consecutive_orders": [],
            "minimum_observed_order": None,
            "minimum_required_order": _stable_float(minimum),
            "passes": bounds_below_resolution,
            "basis": (
                "all_target_bounds_below_scale_aware_resolution"
                if bounds_below_resolution
                else "unresolved_remainders_not_bounded_below_resolution"
            ),
        }
    if len(resolved) == 1:
        return {
            "status": "insufficient_resolved_samples",
            "consecutive_orders": [],
            "minimum_observed_order": None,
            "minimum_required_order": _stable_float(minimum),
            "passes": False,
            "basis": "exactly_one_scale_resolved_remainder_cannot_estimate_order",
        }
    minimum_observed = min(orders)
    return {
        "status": "resolved",
        "consecutive_orders": [_stable_float(item) for item in orders],
        "minimum_observed_order": _stable_float(minimum_observed),
        "minimum_required_order": _stable_float(minimum),
        "passes": minimum_observed >= minimum,
        "basis": "exact_perturbed_solve_remainders",
    }


def _adjoint_output(
    c: sparse.csr_matrix,
    dc: sparse.csr_matrix,
    lu: Any,
    tangent_rhs: np.ndarray,
    u: np.ndarray,
    *,
    operator_a: sparse.csc_matrix,
    inverse_a_upper: float,
    output_scales: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    result = np.asarray(dc @ u, dtype=np.complex128).reshape(-1)
    n = c.shape[1]
    maximum_residual = 0.0
    uncertainty = 0.0
    operator_ah = operator_a.conjugate().transpose().tocsc()
    rhs_norm = float(np.linalg.norm(tangent_rhs, ord=1))
    for row_index in range(c.shape[0]):
        row = c.getrow(row_index)
        rhs = np.zeros(n, dtype=np.complex128)
        rhs[row.indices] = np.conjugate(row.data)
        adjoint = np.asarray(lu.solve(rhs, trans="H"), dtype=np.complex128)
        residual = rhs - operator_ah @ adjoint
        residual_norm = float(np.linalg.norm(residual, ord=np.inf))
        maximum_residual = max(maximum_residual, residual_norm)
        uncertainty += (
            inverse_a_upper
            * residual_norm
            * rhs_norm
            / float(output_scales[row_index])
        )
        result[row_index] += np.vdot(adjoint, tangent_rhs)
    return result, maximum_residual, uncertainty


def _target_functional_remainder_bound(
    operator_a: sparse.csc_matrix,
    source_b: np.ndarray,
    observation_c: sparse.csr_matrix,
    lu: Any,
    linearized_u: np.ndarray,
    linearized_y: np.ndarray,
    nonlinear_y: np.ndarray,
    output_scales: np.ndarray,
) -> dict[str, Any]:
    """Compute a goal-oriented a-posteriori output error certificate.

    For ``r = b - A u_lin`` and the exact adjoint ``A^H z_j = c_j^H``,

        y_j - y_lin_j = z_j^H r + (c_j u_lin - y_lin_j).

    The implemented adjoint is floating point.  Its residual ``rho_j`` is
    bounded with ``||A^-1||_1 ||rho_j||_inf ||r||_1``.  A separately computed
    nonlinear forward solution checks consistency, but is not used to form the
    target-functional bound and is not claimed to be an independent oracle.
    """

    inverse = _inverse_one_norm_certificate(lu, operator_a)
    inverse_upper = inverse["residual_inflated_upper_bound"]
    certificate_valid = math.isfinite(inverse_upper)
    state_residual = np.asarray(
        source_b - operator_a @ linearized_u, dtype=np.complex128
    ).reshape(-1)
    residual_one_norm = float(np.linalg.norm(state_residual, ord=1))
    offset = np.asarray(
        observation_c @ linearized_u - linearized_y, dtype=np.complex128
    ).reshape(-1)
    predicted = np.empty(observation_c.shape[0], dtype=np.complex128)
    component_bounds: list[float] = []
    maximum_adjoint_residual = 0.0
    n = operator_a.shape[0]
    operator_ah = operator_a.conjugate().transpose().tocsc()
    for row_index in range(observation_c.shape[0]):
        row = observation_c.getrow(row_index)
        rhs = np.zeros(n, dtype=np.complex128)
        rhs[row.indices] = np.conjugate(row.data)
        adjoint = np.asarray(lu.solve(rhs, trans="H"), dtype=np.complex128)
        adjoint_residual = rhs - operator_ah @ adjoint
        residual_infinity_norm = float(
            np.linalg.norm(adjoint_residual, ord=np.inf)
        )
        maximum_adjoint_residual = max(
            maximum_adjoint_residual, residual_infinity_norm
        )
        predicted[row_index] = np.vdot(adjoint, state_residual) + offset[row_index]
        uncertainty = inverse_upper * residual_infinity_norm * residual_one_norm
        component_bounds.append(
            (float(abs(predicted[row_index])) + uncertainty)
            / float(output_scales[row_index])
        )
    # This guard prevents ordinary round-to-nearest arithmetic from reporting
    # a bound microscopically below its own consistency value.  It is explicit
    # and conservative in scale, but is not directed-rounding interval proof.
    roundoff_guard = (
        128.0
        * np.finfo(float).eps
        * max(
            _scaled_output_one_norm(linearized_y, output_scales),
            _scaled_output_one_norm(
                np.asarray(observation_c @ linearized_u).reshape(-1),
                output_scales,
            ),
            np.finfo(float).tiny,
        )
    )
    output_bound = float(sum(component_bounds)) + roundoff_guard
    actual_error = np.asarray(nonlinear_y - linearized_y, dtype=np.complex128)
    actual_remainder = _scaled_output_one_norm(actual_error, output_scales)
    predicted_mismatch = _scaled_output_one_norm(
        actual_error - predicted, output_scales
    )
    uncertainty_budget = output_bound - _scaled_output_one_norm(
        predicted, output_scales
    )
    bound_consistent = (
        certificate_valid
        and actual_remainder <= output_bound * (1.0 + _NUMERIC_SLACK) + 1e-13
        and predicted_mismatch
        <= uncertainty_budget * (1.0 + _NUMERIC_SLACK) + 1e-13
    )
    return {
        "predicted_output_error": predicted,
        "output_remainder_upper_bound": output_bound,
        "state_residual_one_norm": residual_one_norm,
        "maximum_adjoint_residual_infinity_norm": maximum_adjoint_residual,
        "inverse_one_norm_upper_bound": inverse_upper,
        "inverse_column_residual_one_norm": inverse[
            "column_residual_one_norm"
        ],
        "floating_point_roundoff_guard": roundoff_guard,
        "inverse_residual_certificate_valid": certificate_valid,
        "predicted_error_mismatch_one_norm": predicted_mismatch,
        "bound_consistent_with_nonlinear_solve": bool(bound_consistent),
    }


def _inverse_one_norm_certificate(lu: Any, matrix: sparse.csc_matrix) -> dict[str, float]:
    """Bound ``||A^-1||_1`` from a complete approximate inverse solve.

    If ``X`` contains the computed inverse columns and ``R = I - A X``, then
    ``A^-1 = X (I - R)^-1`` and therefore
    ``||A^-1||_1 <= ||X||_1 / (1 - ||R||_1)`` when ``||R||_1 < 1``.
    This is an a-posteriori floating-point residual bound, not an interval-
    arithmetic proof with directed rounding.
    """

    n = matrix.shape[0]
    solution_norm = 0.0
    residual_norm = 0.0
    rhs = np.zeros(n, dtype=np.complex128)
    for column in range(n):
        rhs.fill(0.0)
        rhs[column] = 1.0
        solution = np.asarray(lu.solve(rhs), dtype=np.complex128)
        if not _finite_array(solution):
            return {
                "computed_one_norm": math.inf,
                "column_residual_one_norm": math.inf,
                "residual_inflated_upper_bound": math.inf,
            }
        residual = rhs - matrix @ solution
        solution_norm = max(solution_norm, float(np.linalg.norm(solution, ord=1)))
        residual_norm = max(residual_norm, float(np.linalg.norm(residual, ord=1)))
    upper = (
        solution_norm / (1.0 - residual_norm)
        if residual_norm < 1.0
        else math.inf
    )
    return {
        "computed_one_norm": solution_norm,
        "column_residual_one_norm": residual_norm,
        "residual_inflated_upper_bound": upper,
    }


def _inverse_product_one_norm_certificate(
    lu: Any,
    operator_a: sparse.csc_matrix,
    matrix: sparse.csc_matrix,
    inverse_a_upper: float,
) -> dict[str, float]:
    """Bound ``||A^-1 D||_1`` from all sparse columns and solve residuals."""

    matrix = matrix.tocsc()
    n = matrix.shape[0]
    solution_norm = 0.0
    residual_norm = 0.0
    rhs = np.zeros(n, dtype=np.complex128)
    for column in range(matrix.shape[1]):
        rhs.fill(0.0)
        start, end = matrix.indptr[column], matrix.indptr[column + 1]
        if start != end:
            rhs[matrix.indices[start:end]] = matrix.data[start:end]
        solution = np.asarray(lu.solve(rhs), dtype=np.complex128)
        if not _finite_array(solution):
            return {
                "computed_one_norm": math.inf,
                "column_residual_one_norm": math.inf,
                "residual_inflated_upper_bound": math.inf,
            }
        residual = rhs - operator_a @ solution
        solution_norm = max(solution_norm, float(np.linalg.norm(solution, ord=1)))
        residual_norm = max(residual_norm, float(np.linalg.norm(residual, ord=1)))
    return {
        "computed_one_norm": solution_norm,
        "column_residual_one_norm": residual_norm,
        "residual_inflated_upper_bound": solution_norm
        + inverse_a_upper * residual_norm,
    }


def _solve_vector_norm_upper(
    lu: Any,
    operator_a: sparse.csc_matrix,
    rhs: np.ndarray,
    inverse_a_upper: float,
) -> dict[str, float]:
    solution = np.asarray(lu.solve(rhs), dtype=np.complex128)
    if not _finite_array(solution):
        return {
            "computed_one_norm": math.inf,
            "residual_one_norm": math.inf,
            "residual_inflated_upper_bound": math.inf,
        }
    residual = rhs - operator_a @ solution
    solution_norm = float(np.linalg.norm(solution, ord=1))
    residual_norm = float(np.linalg.norm(residual, ord=1))
    return {
        "computed_one_norm": solution_norm,
        "residual_one_norm": residual_norm,
        "residual_inflated_upper_bound": solution_norm
        + inverse_a_upper * residual_norm,
    }


def _sparse_one_norm(matrix: sparse.spmatrix) -> float:
    csc = matrix.tocsc()
    if csc.shape[1] == 0:
        return 0.0
    return max(
        (
            float(np.sum(np.abs(csc.data[csc.indptr[j] : csc.indptr[j + 1]])))
            for j in range(csc.shape[1])
        ),
        default=0.0,
    )


def _scaled_output_one_norm(values: np.ndarray, scales: np.ndarray) -> float:
    vector = np.asarray(values, dtype=np.complex128).reshape(-1)
    scale_vector = np.asarray(scales, dtype=float).reshape(-1)
    if vector.shape != scale_vector.shape:
        raise OperatorSignatureError("output scale dimension mismatch")
    return float(np.sum(np.abs(vector) / scale_vector))


def _relative_residual(matrix: sparse.spmatrix, x: np.ndarray, rhs: np.ndarray) -> float:
    residual = float(np.linalg.norm(matrix @ x - rhs, ord=1))
    denominator = (
        _sparse_one_norm(matrix) * float(np.linalg.norm(x, ord=1))
        + float(np.linalg.norm(rhs, ord=1))
    )
    return residual / max(denominator, np.finfo(float).tiny)


def _finish_report(body: Mapping[str, Any], key_id: str, key: bytes) -> dict[str, Any]:
    attestation = _make_attestation(
        body,
        schema=ATTESTATION_SCHEMA,
        evaluator_key_id=key_id,
        evaluator_signing_key=key,
    )
    semantic = {**body, "evaluator_attestation": attestation}
    return {**semantic, "report_sha256": sha256_json(semantic)}


def _verify_report_envelope(
    report: Mapping[str, Any], trusted_evaluator_keys: Mapping[str, bytes]
) -> dict[str, Any]:
    if not isinstance(report, Mapping) or report.get("schema") != REPORT_SCHEMA:
        raise OperatorSignatureError("operator signature report schema is invalid")
    normalized = dict(report)
    semantic = {key: value for key, value in normalized.items() if key != "report_sha256"}
    if normalized.get("report_sha256") != sha256_json(semantic):
        raise OperatorSignatureError("operator signature report hash mismatch")
    _verify_attestation(
        semantic,
        expected_schema=ATTESTATION_SCHEMA,
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    if normalized.get("terminal") not in TERMINALS:
        raise OperatorSignatureError("operator signature terminal is invalid")
    problem = _validate_normalized_problem(normalized.get("problem"))
    if normalized.get("problem_sha256") != sha256_json(problem):
        raise OperatorSignatureError("operator signature problem hash mismatch")
    return normalized


def _make_attestation(
    body: Mapping[str, Any], *, schema: str, evaluator_key_id: str, evaluator_signing_key: bytes
) -> dict[str, Any]:
    key_id = _identifier(evaluator_key_id, "evaluator_key_id")
    key = _trusted_key(evaluator_signing_key, f"evaluator key: {key_id}")
    signing_body = {
        "schema": schema,
        "evaluator_key_id": key_id,
        "body_sha256": sha256_json(body),
    }
    return {
        **signing_body,
        "hmac_sha256": hmac.new(
            key, canonical_json_bytes(signing_body), hashlib.sha256
        ).hexdigest(),
    }


def _verify_attestation(
    semantic: Mapping[str, Any], *, expected_schema: str, trusted_evaluator_keys: Mapping[str, bytes]
) -> None:
    attestation = semantic.get("evaluator_attestation")
    if not isinstance(attestation, Mapping):
        raise OperatorSignatureError("evaluator attestation is missing")
    key_id = attestation.get("evaluator_key_id")
    if not isinstance(key_id, str) or key_id not in trusted_evaluator_keys:
        raise OperatorSignatureError("evaluator key is not trusted")
    body = {key: value for key, value in semantic.items() if key != "evaluator_attestation"}
    expected = _make_attestation(
        body,
        schema=expected_schema,
        evaluator_key_id=key_id,
        evaluator_signing_key=_trusted_key(
            trusted_evaluator_keys[key_id], f"trusted evaluator key: {key_id}"
        ),
    )
    if not hmac.compare_digest(
        canonical_json_bytes(dict(attestation)), canonical_json_bytes(expected)
    ):
        raise OperatorSignatureError("evaluator attestation mismatch")


def _encode_sparse_matrix(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, LinearOperator):
        # A generic matrix-free callback cannot be embedded in an attested,
        # semantically replayable report.  SciPy's MatrixLinearOperator keeps
        # its source matrix as ``A``; accept that replayable case without ever
        # densifying it and reject opaque callbacks explicitly.
        backing = getattr(value, "A", None)
        if not sparse.issparse(backing):
            raise OperatorSignatureError(
                f"{label} matrix-free LinearOperator lacks a sparse replay commitment"
            )
        if tuple(value.shape) != tuple(backing.shape):
            raise OperatorSignatureError(f"{label} LinearOperator shape is invalid")
        value = backing
    if sparse.issparse(value):
        matrix = value.astype(np.complex128).tocsr(copy=True)
    else:
        try:
            array = np.asarray(value, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise OperatorSignatureError(f"{label} is not a matrix") from exc
        if array.ndim != 2:
            raise OperatorSignatureError(f"{label} must be two-dimensional")
        matrix = sparse.csr_matrix(array)
    if len(matrix.shape) != 2 or min(matrix.shape) < 1:
        raise OperatorSignatureError(f"{label} dimensions must be positive")
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not _finite_array(matrix.data):
        raise OperatorSignatureError(f"{label} entries must be finite")
    return {
        "schema": SPARSE_MATRIX_SCHEMA,
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "format": "csr",
        "indptr": [int(item) for item in matrix.indptr],
        "indices": [int(item) for item in matrix.indices],
        "data": _encode_complex_values(matrix.data),
    }


def _decode_sparse_matrix(value: Any, label: str) -> sparse.csr_matrix:
    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "shape",
        "format",
        "indptr",
        "indices",
        "data",
    }:
        raise OperatorSignatureError(f"{label} sparse payload is invalid")
    if value.get("schema") != SPARSE_MATRIX_SCHEMA or value.get("format") != "csr":
        raise OperatorSignatureError(f"{label} sparse schema is invalid")
    shape = value.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in shape)
    ):
        raise OperatorSignatureError(f"{label} sparse shape is invalid")
    indptr = value.get("indptr")
    indices = value.get("indices")
    if not isinstance(indptr, list) or not isinstance(indices, list):
        raise OperatorSignatureError(f"{label} sparse indices are invalid")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in indptr + indices):
        raise OperatorSignatureError(f"{label} sparse indices are invalid")
    data = _decode_complex_values(value.get("data"), f"{label} data")
    try:
        matrix = sparse.csr_matrix(
            (data, np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
            shape=tuple(shape),
        )
    except (ValueError, TypeError) as exc:
        raise OperatorSignatureError(f"{label} sparse structure is invalid") from exc
    canonical = _encode_sparse_matrix(matrix, label)
    if canonical_json_bytes(canonical) != canonical_json_bytes(dict(value)):
        raise OperatorSignatureError(f"{label} sparse payload is not canonical")
    return matrix


def _encode_vector(value: Any, label: str, *, expected_length: int) -> dict[str, Any]:
    try:
        vector = np.asarray(value, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise OperatorSignatureError(f"{label} is not a vector") from exc
    if vector.ndim != 1 or len(vector) != expected_length:
        raise OperatorSignatureError(f"{label} must contain {expected_length} values")
    if not _finite_array(vector):
        raise OperatorSignatureError(f"{label} entries must be finite")
    return {
        "schema": COMPLEX_VECTOR_SCHEMA,
        "length": expected_length,
        "values": _encode_complex_values(vector),
    }


def _decode_vector(value: Any, label: str, expected_length: int | None = None) -> np.ndarray:
    if not isinstance(value, Mapping) or set(value) != {"schema", "length", "values"}:
        raise OperatorSignatureError(f"{label} vector payload is invalid")
    if value.get("schema") != COMPLEX_VECTOR_SCHEMA:
        raise OperatorSignatureError(f"{label} vector schema is invalid")
    length = value.get("length")
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise OperatorSignatureError(f"{label} vector length is invalid")
    if expected_length is not None and length != expected_length:
        raise OperatorSignatureError(f"{label} vector length is invalid")
    vector = _decode_complex_values(value.get("values"), f"{label} values")
    if len(vector) != length:
        raise OperatorSignatureError(f"{label} vector values are invalid")
    return vector


def _encode_complex_values(values: Any) -> list[list[float]]:
    vector = np.asarray(values, dtype=np.complex128).reshape(-1)
    if not _finite_array(vector):
        raise OperatorSignatureError("computed complex values are not finite")
    return [[_stable_float(item.real), _stable_float(item.imag)] for item in vector]


def _decode_complex_values(value: Any, label: str) -> np.ndarray:
    if not isinstance(value, list):
        raise OperatorSignatureError(f"{label} must be a list of complex pairs")
    result: list[complex] = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise OperatorSignatureError(f"{label} must contain complex pairs")
        result.append(complex(_finite(pair[0], label), _finite(pair[1], label)))
    return np.asarray(result, dtype=np.complex128)


def _validate_provenance(value: Any, text_fields: tuple[str, str]) -> None:
    if not isinstance(value, Mapping) or set(value) != {*text_fields, "artifact_sha256"}:
        raise OperatorSignatureError("operator provenance is invalid")
    for field in text_fields:
        _nonempty_text(value.get(field), field)
    _sha256(value.get("artifact_sha256"), "artifact_sha256")


def _finite_array(value: np.ndarray) -> bool:
    array = np.asarray(value)
    return bool(np.all(np.isfinite(array.real)) and np.all(np.isfinite(array.imag)))


def _identifier(value: Any, label: str) -> str:
    result = _nonempty_text(value, label)
    if len(result) > _ID_MAX_LENGTH or any(character.isspace() for character in result):
        raise OperatorSignatureError(f"{label} must be a compact identifier")
    return result


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OperatorSignatureError(f"{label} must be non-empty text")
    return value


def _sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise OperatorSignatureError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _optional_sha256(value: Any, label: str) -> str | None:
    return None if value is None else _sha256(value, label)


def _trusted_key(value: Any, label: str) -> bytes:
    if not isinstance(value, bytes) or len(value) < 16:
        raise OperatorSignatureError(f"{label} must contain at least 16 bytes")
    return value


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise OperatorSignatureError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OperatorSignatureError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise OperatorSignatureError(f"{label} must be finite")
    return result


def _positive_finite(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result <= 0.0:
        raise OperatorSignatureError(f"{label} must be positive")
    return result


def _finite_or_none(value: float) -> float | None:
    return _stable_float(value) if math.isfinite(float(value)) else None


def _stable_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise OperatorSignatureError("computed metric is not finite")
    # Normalize signed zero only.  Thresholding small nonzero values here would
    # alter the signed operator itself and can manufacture a wrong tangent.
    if result == 0.0:
        return 0.0
    # Preserve the complete binary64 value.  RFC 8785/JCS is responsible for
    # shortest-roundtrip text; pre-rounding here could collapse distinct
    # near-singular operators into the same committed payload.
    return result


__all__ = [
    "ALGORITHM",
    "MaxwellOperatorSystem",
    "OperatorPerturbation",
    "ReassembledOperatorSample",
    "OperatorSignatureError",
    "PROBLEM_SCHEMA",
    "REPORT_SCHEMA",
    "TERMINALS",
    "compile_operator_signature_certificate",
    "replay_operator_signature_report",
    "sha256_json",
]
