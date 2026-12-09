"""Risk-calibrated observability thresholds for complex measurements.

The algebraic observability compiler measures a whitened distance between
hypotheses.  A distance by itself is not a probability of error.  This module
adds the missing statistical contract for the special case in which

* observations are proper complex Gaussian;
* every hypothesis has the same, known covariance;
* hypotheses have equal prior probability; and
* the hypothesis means, covariance, and policy were frozen before evaluation.

For two hypotheses separated by

``d**2 = (mu_i - mu_j)^H Sigma^-1 (mu_i - mu_j)``,

the equal-prior likelihood-ratio error is exactly
``Phi(-d / sqrt(2))``.  Consequently a target error ``alpha`` requires
``d >= sqrt(2) * Phi^-1(1 - alpha)``.  An optional family-wise target uses the
union bound (Bonferroni): with at most ``M`` comparisons, each comparison is
limited to ``familywise_error / M``.  No non-Gaussian guarantee is implied.

Optional frozen calibration samples are evaluated with simultaneous,
one-sided Clopper-Pearson bounds.  The confidence failure budget is divided
over every directed pairwise bound and every multiclass bound.  Small samples,
unbound tuning, a declared distribution mismatch, or a failed empirical bound
produce ``insufficient_evidence`` rather than a probabilistic claim.

Reports bind the complete assumptions, targets, covariance, raw calibration
samples and their hashes, and runtime provenance under an evaluator HMAC.  The
HMAC supplies local/shared-secret integrity only; it is not an independent
identity or public-verifiability mechanism.  Semantic replay additionally
requires caller-pinned external hashes and recomputes the complete decision
rather than trusting fields that merely carry a valid digest.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtri_exp
from scipy.stats import beta as beta_distribution
from scipy.stats import norm

from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml, normalized_yaml_identity as yaml_identity


PROBLEM_SCHEMA = "metaclaw.risk-calibrated-observability-problem/3.0"
REPORT_SCHEMA = "metaclaw.risk-calibrated-observability-report/3.0"
ATTESTATION_SCHEMA = "metaclaw.risk-calibrated-observability-attestation/3.0"
CALIBRATION_SCHEMA = "metaclaw.risk-calibration-samples/3.0"
ALGORITHM = "proper-complex-gaussian-distance-plus-simultaneous-cp/2.0"
TERMINALS = ("risk_calibrated", "algebraic_only", "insufficient_evidence")

ASSUMPTION_FIELDS = {
    "proper_complex_gaussian",
    "shared_known_covariance",
    "equal_priors",
    "frozen_before_evaluation",
    "calibration_iid",
    "calibration_independent_of_tuning",
    "labels_truth_oracle_attested",
    "sampling_frame_frozen",
    "no_sample_exclusion",
}
RUNTIME_FIELDS = {"runtime_id", "runtime_version", "implementation_sha256"}
_ANALYTIC_ASSUMPTIONS = (
    "proper_complex_gaussian",
    "shared_known_covariance",
    "equal_priors",
)
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class RiskCalibrationError(ValueError):
    """Raised when a risk-calibration input or signed report is invalid."""


def required_mahalanobis_separation(
    target_pairwise_error: float,
    *,
    target_familywise_error: float | None = None,
    familywise_comparison_count: int | None = None,
) -> dict[str, Any]:
    """Derive (never accept) the separation required by the risk policy.

    ``target_pairwise_error`` and ``target_familywise_error`` must lie strictly
    between zero and one half.  If a family-wise target is supplied, ``M`` is
    the maximum number of pairwise error events entering one decision.  The
    resulting family-wise statement is a conservative union-bound guarantee,
    not an assertion that those events are independent.
    """

    pairwise = _risk_probability(target_pairwise_error, "target_pairwise_error")
    if target_familywise_error is None:
        if familywise_comparison_count is not None:
            raise RiskCalibrationError(
                "familywise_comparison_count requires target_familywise_error"
            )
        familywise = None
        count = None
    else:
        familywise = _risk_probability(
            target_familywise_error, "target_familywise_error"
        )
        count = _positive_integer(
            familywise_comparison_count, "familywise_comparison_count"
        )

    log_pairwise = math.log(pairwise)
    log_adjusted = (
        None if familywise is None else math.log(familywise) - math.log(count)
    )
    log_effective = (
        log_pairwise if log_adjusted is None else min(log_pairwise, log_adjusted)
    )
    # ``1 - p`` rounds to one for small p, and p/M can underflow before an
    # inverse CDF sees it.  ndtri_exp consumes log(Phi(x)) directly, so this is
    # stable down to the smallest representable positive input probability.
    quantile = -float(ndtri_exp(log_effective))
    threshold = math.sqrt(2.0) * quantile
    if not math.isfinite(quantile) or not math.isfinite(threshold):
        raise RiskCalibrationError("derived risk threshold is not finite")
    adjusted = None
    if familywise is not None:
        direct_adjusted = familywise / count
        adjusted = direct_adjusted if direct_adjusted > 0.0 else None
    effective = pairwise if log_effective == log_pairwise else adjusted
    return {
        "threshold_source": "derived_from_declared_risk_not_manual_gamma",
        "target_pairwise_error": _json_float(pairwise),
        "target_familywise_error": (
            None if familywise is None else _json_float(familywise)
        ),
        "familywise_comparison_count": count,
        "bonferroni_per_comparison_error": (
            None if adjusted is None else _json_float(adjusted)
        ),
        "bonferroni_log_probability": (
            None if log_adjusted is None else _json_float(log_adjusted)
        ),
        "effective_per_comparison_error": (
            None if effective is None else _json_float(effective)
        ),
        "effective_log_probability": _json_float(log_effective),
        "required_minimum_mahalanobis_separation": _json_float(threshold),
        "pairwise_error_formula": "Phi(-d/sqrt(2))",
        "familywise_method": (
            "not_requested" if familywise is None else "union_bound_bonferroni"
        ),
    }


def compile_risk_calibrated_observability(
    hypothesis_means: Mapping[str, complex | Sequence[complex]],
    covariance: Any,
    *,
    target_pairwise_error: float,
    assumptions: Mapping[str, bool],
    deployment_distribution_id: str,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
    runtime_provenance: Mapping[str, str],
    distribution_manifest_sha256: str,
    sampling_protocol_sha256: str,
    decision_rule_sha256: str,
    target_familywise_error: float | None = None,
    familywise_comparison_count: int | None = None,
    calibration_samples: (
        Mapping[str, Sequence[complex | Sequence[complex]]] | None
    ) = None,
    calibration_distribution_id: str | None = None,
    calibration_split_sha256: str | None = None,
    truth_oracle_sha256: str | None = None,
    calibration_confidence: float = 0.95,
    minimum_calibration_samples_per_hypothesis: int = 1,
) -> dict[str, Any]:
    """Compile a signed risk report from a frozen hypothesis library.

    There is intentionally no user-supplied separation/gamma argument.  The
    threshold is derived solely from the bound risk targets.  Calibration data
    are optional; when supplied they become an additional mandatory gate and
    are never used to retune means, covariance, or the threshold.
    """

    problem = _normalize_problem(
        hypothesis_means,
        covariance,
        target_pairwise_error=target_pairwise_error,
        target_familywise_error=target_familywise_error,
        familywise_comparison_count=familywise_comparison_count,
        assumptions=assumptions,
        deployment_distribution_id=deployment_distribution_id,
        runtime_provenance=runtime_provenance,
        distribution_manifest_sha256=distribution_manifest_sha256,
        sampling_protocol_sha256=sampling_protocol_sha256,
        decision_rule_sha256=decision_rule_sha256,
        calibration_samples=calibration_samples,
        calibration_distribution_id=calibration_distribution_id,
        calibration_split_sha256=calibration_split_sha256,
        truth_oracle_sha256=truth_oracle_sha256,
        calibration_confidence=calibration_confidence,
        minimum_calibration_samples_per_hypothesis=(
            minimum_calibration_samples_per_hypothesis
        ),
    )
    key_id = _identifier(evaluator_key_id, "evaluator_key_id")
    key = _trusted_key(evaluator_signing_key, "evaluator_signing_key")
    return _compile_normalized_problem(problem, key_id, key)


def runtime_provenance_sha256(runtime_provenance: Mapping[str, str]) -> str:
    """Return the canonical digest callers must pin for semantic replay."""

    return _sha256_json(_runtime(runtime_provenance))


def replay_risk_calibration(
    report: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
    expected_distribution_manifest_sha256: str,
    expected_sampling_protocol_sha256: str,
    expected_decision_rule_sha256: str,
    expected_runtime_provenance_sha256: str,
    expected_calibration_split_sha256: str | None = None,
    expected_truth_oracle_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify trust and semantically recompute a risk-calibration report."""

    normalized = _verify_report_envelope(report, trusted_evaluator_keys)
    _verify_external_bindings(
        normalized["problem"],
        expected_distribution_manifest_sha256=expected_distribution_manifest_sha256,
        expected_sampling_protocol_sha256=expected_sampling_protocol_sha256,
        expected_decision_rule_sha256=expected_decision_rule_sha256,
        expected_runtime_provenance_sha256=expected_runtime_provenance_sha256,
        expected_calibration_split_sha256=expected_calibration_split_sha256,
        expected_truth_oracle_sha256=expected_truth_oracle_sha256,
    )
    key_id = normalized["evaluator_attestation"]["evaluator_key_id"]
    expected = _compile_normalized_problem(
        normalized["problem"],
        key_id,
        _trusted_key(trusted_evaluator_keys[key_id], f"trusted key: {key_id}"),
    )
    if _canonical_bytes(expected) != _canonical_bytes(normalized):
        raise RiskCalibrationError("risk report semantic replay mismatch")
    return {
        "valid": True,
        "terminal": normalized["terminal"],
        "report_sha256": normalized["report_sha256"],
        "problem_sha256": normalized["problem_sha256"],
        "required_minimum_mahalanobis_separation": normalized["metrics"]["threshold"][
            "required_minimum_mahalanobis_separation"
        ],
    }


def _normalize_problem(
    hypothesis_means: Mapping[str, complex | Sequence[complex]],
    covariance: Any,
    *,
    target_pairwise_error: float,
    target_familywise_error: float | None,
    familywise_comparison_count: int | None,
    assumptions: Mapping[str, bool],
    deployment_distribution_id: str,
    runtime_provenance: Mapping[str, str],
    distribution_manifest_sha256: str,
    sampling_protocol_sha256: str,
    decision_rule_sha256: str,
    calibration_samples: Mapping[str, Sequence[complex | Sequence[complex]]] | None,
    calibration_distribution_id: str | None,
    calibration_split_sha256: str | None,
    truth_oracle_sha256: str | None,
    calibration_confidence: float,
    minimum_calibration_samples_per_hypothesis: int,
) -> dict[str, Any]:
    if not isinstance(hypothesis_means, Mapping) or len(hypothesis_means) < 2:
        raise RiskCalibrationError("hypothesis_means must contain at least two items")
    ids = sorted(_identifier(item, "hypothesis_id") for item in hypothesis_means)
    if len(ids) != len(set(ids)):
        raise RiskCalibrationError("hypothesis IDs must be unique after normalization")
    means: dict[str, np.ndarray] = {}
    dimension: int | None = None
    for hypothesis_id in ids:
        vector = _complex_vector(
            hypothesis_means[hypothesis_id], f"mean: {hypothesis_id}"
        )
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise RiskCalibrationError("all hypothesis means must have one dimension")
        means[hypothesis_id] = vector
    assert dimension is not None
    covariance_matrix = _covariance_matrix(covariance, dimension)

    threshold = required_mahalanobis_separation(
        target_pairwise_error,
        target_familywise_error=target_familywise_error,
        familywise_comparison_count=familywise_comparison_count,
    )
    if (
        threshold["familywise_comparison_count"] is not None
        and threshold["familywise_comparison_count"] < len(ids) - 1
    ):
        raise RiskCalibrationError(
            "familywise_comparison_count cannot be smaller than the known "
            "competitor count"
        )

    normalized_assumptions = _assumptions(assumptions)
    normalized_runtime = _runtime(runtime_provenance)
    runtime_sha256 = _sha256_json(normalized_runtime)
    normalized_bindings = {
        "distribution_manifest_sha256": _sha256(
            distribution_manifest_sha256, "distribution_manifest_sha256"
        ),
        "sampling_protocol_sha256": _sha256(
            sampling_protocol_sha256, "sampling_protocol_sha256"
        ),
        "decision_rule_sha256": _sha256(decision_rule_sha256, "decision_rule_sha256"),
    }
    deployment_id = _identifier(
        deployment_distribution_id, "deployment_distribution_id"
    )
    confidence = _confidence_probability(
        calibration_confidence, "calibration_confidence"
    )
    minimum_samples = _positive_integer(
        minimum_calibration_samples_per_hypothesis,
        "minimum_calibration_samples_per_hypothesis",
    )

    calibration = None
    if calibration_samples is None:
        if any(
            item is not None
            for item in (
                calibration_distribution_id,
                calibration_split_sha256,
                truth_oracle_sha256,
            )
        ):
            raise RiskCalibrationError(
                "calibration distribution, split, and truth-oracle bindings "
                "require calibration_samples"
            )
    else:
        if not isinstance(calibration_samples, Mapping):
            raise RiskCalibrationError("calibration_samples must be a mapping")
        if set(calibration_samples) != set(ids):
            raise RiskCalibrationError(
                "calibration_samples must exactly match the hypothesis IDs"
            )
        distribution_id = _identifier(
            calibration_distribution_id, "calibration_distribution_id"
        )
        split_sha256 = _sha256(calibration_split_sha256, "calibration_split_sha256")
        oracle_sha256 = _sha256(truth_oracle_sha256, "truth_oracle_sha256")
        normalized_by_hypothesis = []
        for hypothesis_id in ids:
            raw_samples = calibration_samples[hypothesis_id]
            if (
                not isinstance(raw_samples, Sequence)
                or isinstance(raw_samples, (str, bytes, bytearray))
                or not raw_samples
            ):
                raise RiskCalibrationError(
                    f"calibration samples must be a non-empty sequence: {hypothesis_id}"
                )
            encoded_samples = [
                _encode_complex_vector(
                    _complex_vector(
                        sample,
                        f"calibration sample: {hypothesis_id}",
                        expected_dimension=dimension,
                    )
                )
                for sample in raw_samples
            ]
            sample_body = {
                "hypothesis_id": hypothesis_id,
                "samples": encoded_samples,
            }
            normalized_by_hypothesis.append(
                {**sample_body, "samples_sha256": _sha256_json(sample_body)}
            )
        calibration_body = {
            "schema": CALIBRATION_SCHEMA,
            "distribution_id": distribution_id,
            "calibration_split_sha256": split_sha256,
            "truth_oracle_sha256": oracle_sha256,
            "by_hypothesis": normalized_by_hypothesis,
        }
        calibration = {
            **calibration_body,
            "calibration_sha256": _sha256_json(calibration_body),
        }

    return {
        "schema": PROBLEM_SCHEMA,
        "hypotheses": [
            {"hypothesis_id": item, "mean": _encode_complex_vector(means[item])}
            for item in ids
        ],
        "observation_dimension": dimension,
        "covariance": _encode_complex_matrix(covariance_matrix),
        "risk_policy": {
            "target_pairwise_error": threshold["target_pairwise_error"],
            "target_familywise_error": threshold["target_familywise_error"],
            "familywise_comparison_count": threshold["familywise_comparison_count"],
            "calibration_confidence": _json_float(confidence),
            "minimum_calibration_samples_per_hypothesis": minimum_samples,
            "decision_comparison": "no_positive_acceptance_slack_one_ulp_ties_are_errors",
        },
        "assumptions": normalized_assumptions,
        "deployment_distribution_id": deployment_id,
        "binding_manifest": normalized_bindings,
        "runtime_provenance": normalized_runtime,
        "runtime_provenance_sha256": runtime_sha256,
        "calibration_evidence": calibration,
    }


def _compile_normalized_problem(
    problem: Mapping[str, Any], evaluator_key_id: str, evaluator_key: bytes
) -> dict[str, Any]:
    normalized = _validate_normalized_problem(problem)
    means = {
        item["hypothesis_id"]: _decode_complex_vector(item["mean"])
        for item in normalized["hypotheses"]
    }
    ids = sorted(means)
    covariance = _decode_complex_matrix(normalized["covariance"])
    inverse_covariance = np.linalg.inv(covariance)
    policy = normalized["risk_policy"]
    threshold = required_mahalanobis_separation(
        policy["target_pairwise_error"],
        target_familywise_error=policy["target_familywise_error"],
        familywise_comparison_count=policy["familywise_comparison_count"],
    )

    pairs = []
    minimum_distance = math.inf
    maximum_exact_pairwise_error = 0.0
    maximum_exact_pairwise_log_error = -math.inf
    minimum_pair: tuple[str, str] | None = None
    for left_index, left_id in enumerate(ids):
        for right_id in ids[left_index + 1 :]:
            delta = means[left_id] - means[right_id]
            squared = float(np.real(delta.conj().T @ inverse_covariance @ delta))
            if not math.isfinite(squared):
                raise RiskCalibrationError(
                    "computed Mahalanobis distance is not finite"
                )
            squared = max(0.0, squared)
            distance = math.sqrt(squared)
            log_error = float(norm.logsf(distance / math.sqrt(2.0)))
            error = float(norm.sf(distance / math.sqrt(2.0)))
            if not math.isfinite(log_error) or not math.isfinite(error):
                raise RiskCalibrationError("computed Gaussian error is not finite")
            if distance < minimum_distance:
                minimum_distance = distance
                minimum_pair = (left_id, right_id)
            maximum_exact_pairwise_error = max(maximum_exact_pairwise_error, error)
            maximum_exact_pairwise_log_error = max(
                maximum_exact_pairwise_log_error, log_error
            )
            pairs.append(
                {
                    "left_hypothesis_id": left_id,
                    "right_hypothesis_id": right_id,
                    "mahalanobis_separation": _json_float(distance),
                    "exact_equal_prior_pairwise_error": _json_float(error),
                    "exact_equal_prior_pairwise_log_error": _json_float(log_error),
                }
            )

    required_distance = float(threshold["required_minimum_mahalanobis_separation"])
    # No positive slack is allowed: a value even one ULP below the derived
    # threshold fails.  This comparison is intentionally asymmetric.
    separation_passed = minimum_distance >= required_distance
    assumptions = normalized["assumptions"]
    analytic_assumptions_attested = all(
        assumptions[item] for item in _ANALYTIC_ASSUMPTIONS
    )
    frozen = assumptions["frozen_before_evaluation"]

    family_count = policy["familywise_comparison_count"]
    family_log_upper = (
        None
        if family_count is None
        else min(0.0, math.log(family_count) + maximum_exact_pairwise_log_error)
    )
    family_upper = (
        None if family_log_upper is None else _exp_probability_or_none(family_log_upper)
    )
    calibration_metrics = _evaluate_calibration(
        normalized,
        means,
        inverse_covariance,
    )

    limitation: dict[str, Any] | None = None
    if not frozen:
        terminal = "insufficient_evidence"
        limitation = {
            "reason": "hypotheses_covariance_or_policy_not_frozen_before_evaluation",
            "meaning": "post-evaluation tuning invalidates both analytic and empirical risk accounting",
        }
    elif (
        normalized["calibration_evidence"] is not None
        and not calibration_metrics["passed"]
    ):
        terminal = "insufficient_evidence"
        limitation = {
            "reason": calibration_metrics["status"],
            "meaning": calibration_metrics["limitation"],
        }
    elif not analytic_assumptions_attested or not separation_passed:
        terminal = "algebraic_only"
        if minimum_distance == 0.0:
            reason = "hypothesis_mean_collision"
            meaning = (
                "at least two hypotheses have identical declared means and are "
                "an exact observational alias; algebraic discrimination is impossible"
            )
        elif not analytic_assumptions_attested:
            reason = "proper_complex_gaussian_risk_assumptions_not_attested"
            meaning = (
                "the measured separation is algebraic; no probability-of-error "
                "guarantee follows for an unspecified distribution"
            )
        else:
            reason = "derived_risk_separation_not_met"
            meaning = (
                "the minimum nonzero separation is below "
                "the threshold derived from the requested risk"
            )
        limitation = {"reason": reason, "meaning": meaning}
    else:
        terminal = "risk_calibrated"

    empirical_requested = normalized["calibration_evidence"] is not None
    body = {
        "schema": REPORT_SCHEMA,
        "algorithm": ALGORITHM,
        "problem": normalized,
        "problem_sha256": _sha256_json(normalized),
        "terminal": terminal,
        "metrics": {
            "threshold": threshold,
            "pairwise_distances": pairs,
            "minimum_mahalanobis_separation": _json_float(minimum_distance),
            "minimum_separation_pair": list(minimum_pair) if minimum_pair else None,
            "maximum_exact_equal_prior_pairwise_error": _json_float(
                maximum_exact_pairwise_error
            ),
            "maximum_exact_equal_prior_pairwise_log_error": _json_float(
                maximum_exact_pairwise_log_error
            ),
            "familywise_union_bound": (
                None if family_upper is None else _json_float(family_upper)
            ),
            "familywise_union_log_bound": (
                None if family_log_upper is None else _json_float(family_log_upper)
            ),
            "separation_threshold_met": separation_passed,
            "calibration": calibration_metrics,
        },
        "claims": {
            "threshold_derived_from_bound_risk": True,
            "manual_gamma_accepted": False,
            "proper_complex_gaussian_assumptions_attested": (
                analytic_assumptions_attested
            ),
            "equal_prior_pairwise_risk_calibrated": terminal == "risk_calibrated",
            "familywise_union_bound_calibrated": (
                terminal == "risk_calibrated"
                and policy["target_familywise_error"] is not None
            ),
            "finite_sample_simultaneous_bound_passed": (
                empirical_requested and calibration_metrics["passed"]
            ),
            "non_gaussian_parametric_guarantee": False,
            "distribution_shift_robustness_guarantee": False,
            "hmac_proves_physical_assumptions": False,
            "hmac_trust_scope": "local_or_shared_secret_integrity_only",
            "hmac_provides_independent_identity": False,
            "algebraically_distinct_hypotheses": minimum_distance > 0.0,
            "external_binding_pins_required_for_replay": True,
        },
        "limitation": limitation,
    }
    attestation = _make_attestation(body, evaluator_key_id, evaluator_key)
    semantic = {**body, "evaluator_attestation": attestation}
    return {**semantic, "report_sha256": _sha256_json(semantic)}


def _evaluate_calibration(
    problem: Mapping[str, Any],
    means: Mapping[str, np.ndarray],
    inverse_covariance: np.ndarray,
) -> dict[str, Any]:
    evidence = problem["calibration_evidence"]
    if evidence is None:
        return {
            "status": "not_supplied",
            "passed": True,
            "simultaneous_confidence": None,
            "per_bound_tail_probability": None,
            "bound_count": 0,
            "minimum_sample_count": None,
            "pairwise_bounds": [],
            "familywise_bounds": [],
            "limitation": "analytic model only; no finite-sample distribution audit was supplied",
        }

    ids = sorted(means)
    policy = problem["risk_policy"]
    assumptions = problem["assumptions"]
    pairwise_bound_count = len(ids) * (len(ids) - 1)
    family_bound_count = (
        len(ids) if policy["target_familywise_error"] is not None else 0
    )
    bound_count = pairwise_bound_count + family_bound_count
    confidence = float(policy["calibration_confidence"])
    per_bound_tail = (1.0 - confidence) / bound_count
    sample_items = {item["hypothesis_id"]: item for item in evidence["by_hypothesis"]}
    counts = {item: len(sample_items[item]["samples"]) for item in ids}
    minimum_count = min(counts.values())

    if evidence["distribution_id"] != problem["deployment_distribution_id"]:
        status = "calibration_distribution_mismatch"
        precondition = False
        limitation = (
            "calibration and deployment distribution identifiers differ; no "
            "exchangeable-sample risk statement is valid"
        )
    elif not assumptions["calibration_iid"]:
        status = "calibration_iid_not_attested"
        precondition = False
        limitation = "finite-sample binomial bounds require IID labeled trials"
    elif not assumptions["calibration_independent_of_tuning"]:
        status = "calibration_reused_for_tuning"
        precondition = False
        limitation = "means, covariance, and policy must be frozen independently of calibration samples"
    elif not assumptions["labels_truth_oracle_attested"]:
        status = "calibration_truth_oracle_not_attested"
        precondition = False
        limitation = "labeled error counts require an evaluator-attested truth oracle"
    elif not assumptions["sampling_frame_frozen"]:
        status = "calibration_sampling_frame_not_frozen"
        precondition = False
        limitation = "the population sampling frame must be frozen before evaluation"
    elif not assumptions["no_sample_exclusion"]:
        status = "calibration_sample_exclusion_not_ruled_out"
        precondition = False
        limitation = "post-hoc sample exclusion invalidates the binomial risk bound"
    elif minimum_count < policy["minimum_calibration_samples_per_hypothesis"]:
        status = "calibration_sample_count_below_minimum"
        precondition = False
        limitation = "at least one hypothesis lacks the declared minimum sample count"
    else:
        status = "evaluated"
        precondition = True
        limitation = ""

    pairwise_bounds: list[dict[str, Any]] = []
    familywise_bounds: list[dict[str, Any]] = []
    for true_id in ids:
        samples = [
            _decode_complex_vector(item) for item in sample_items[true_id]["samples"]
        ]
        true_mean = means[true_id]
        true_distances = [
            _squared_distance(sample, true_mean, inverse_covariance)
            for sample in samples
        ]
        for competitor_id in ids:
            if competitor_id == true_id:
                continue
            competitor_mean = means[competitor_id]
            errors = int(
                sum(
                    bool(
                        _squared_distance(sample, competitor_mean, inverse_covariance)
                        <= np.nextafter(true_distance, math.inf)
                    )
                    for sample, true_distance in zip(samples, true_distances)
                )
            )
            upper = _clopper_pearson_upper(errors, len(samples), per_bound_tail)
            pairwise_bounds.append(
                {
                    "true_hypothesis_id": true_id,
                    "competitor_hypothesis_id": competitor_id,
                    "errors": errors,
                    "trials": len(samples),
                    "error_rate": _json_float(errors / len(samples)),
                    "one_sided_upper_bound": _json_float(upper),
                    "target": policy["target_pairwise_error"],
                    "passed": upper <= policy["target_pairwise_error"],
                }
            )
        if policy["target_familywise_error"] is not None:
            errors = 0
            for sample, true_distance in zip(samples, true_distances):
                if any(
                    _squared_distance(sample, means[item], inverse_covariance)
                    <= np.nextafter(true_distance, math.inf)
                    for item in ids
                    if item != true_id
                ):
                    errors += 1
            upper = _clopper_pearson_upper(errors, len(samples), per_bound_tail)
            familywise_bounds.append(
                {
                    "true_hypothesis_id": true_id,
                    "errors": errors,
                    "trials": len(samples),
                    "error_rate": _json_float(errors / len(samples)),
                    "one_sided_upper_bound": _json_float(upper),
                    "target": policy["target_familywise_error"],
                    "passed": upper <= policy["target_familywise_error"],
                }
            )

    bounds_passed = all(item["passed"] for item in pairwise_bounds) and all(
        item["passed"] for item in familywise_bounds
    )
    passed = precondition and bounds_passed
    if precondition and not bounds_passed:
        status = "calibration_confidence_bound_failed"
        limitation = (
            "a simultaneous one-sided error bound exceeds its frozen risk target"
        )
    elif precondition:
        status = "passed"
        limitation = ""

    return {
        "status": status,
        "passed": passed,
        "simultaneous_confidence": policy["calibration_confidence"],
        "per_bound_tail_probability": _json_float(per_bound_tail),
        "bound_count": bound_count,
        "minimum_sample_count": minimum_count,
        "pairwise_bounds": pairwise_bounds,
        "familywise_bounds": familywise_bounds,
        "limitation": limitation,
    }


def _validate_normalized_problem(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "hypotheses",
        "observation_dimension",
        "covariance",
        "risk_policy",
        "assumptions",
        "deployment_distribution_id",
        "binding_manifest",
        "runtime_provenance",
        "runtime_provenance_sha256",
        "calibration_evidence",
    }:
        raise RiskCalibrationError("risk problem fields are invalid")
    if value.get("schema") != PROBLEM_SCHEMA:
        raise RiskCalibrationError("risk problem schema is invalid")

    hypotheses = value.get("hypotheses")
    dimension = _positive_integer(
        value.get("observation_dimension"), "observation_dimension"
    )
    if not isinstance(hypotheses, list) or len(hypotheses) < 2:
        raise RiskCalibrationError("problem hypotheses are invalid")
    means: dict[str, np.ndarray] = {}
    for item in hypotheses:
        if not isinstance(item, Mapping) or set(item) != {"hypothesis_id", "mean"}:
            raise RiskCalibrationError("problem hypothesis fields are invalid")
        hypothesis_id = _identifier(item.get("hypothesis_id"), "hypothesis_id")
        if hypothesis_id in means:
            raise RiskCalibrationError("duplicate problem hypothesis")
        means[hypothesis_id] = _decode_complex_vector(
            item.get("mean"), expected_dimension=dimension
        )
    if list(means) != sorted(means):
        raise RiskCalibrationError("problem hypotheses are not canonically ordered")
    covariance = _covariance_matrix(
        _decode_complex_matrix(value.get("covariance"), dimension), dimension
    )

    policy = value.get("risk_policy")
    if not isinstance(policy, Mapping) or set(policy) != {
        "target_pairwise_error",
        "target_familywise_error",
        "familywise_comparison_count",
        "calibration_confidence",
        "minimum_calibration_samples_per_hypothesis",
        "decision_comparison",
    }:
        raise RiskCalibrationError("risk policy fields are invalid")
    if (
        policy.get("decision_comparison")
        != "no_positive_acceptance_slack_one_ulp_ties_are_errors"
    ):
        raise RiskCalibrationError("decision comparison policy is unsupported")
    threshold = required_mahalanobis_separation(
        policy.get("target_pairwise_error"),
        target_familywise_error=policy.get("target_familywise_error"),
        familywise_comparison_count=policy.get("familywise_comparison_count"),
    )
    if (
        threshold["familywise_comparison_count"] is not None
        and threshold["familywise_comparison_count"] < len(means) - 1
    ):
        raise RiskCalibrationError("familywise comparison count is underdeclared")
    confidence = _confidence_probability(
        policy.get("calibration_confidence"), "calibration_confidence"
    )
    minimum_samples = _positive_integer(
        policy.get("minimum_calibration_samples_per_hypothesis"),
        "minimum_calibration_samples_per_hypothesis",
    )
    assumptions = _assumptions(value.get("assumptions"))
    runtime = _runtime(value.get("runtime_provenance"))
    runtime_sha256 = _sha256(
        value.get("runtime_provenance_sha256"), "runtime_provenance_sha256"
    )
    if runtime_sha256 != _sha256_json(runtime):
        raise RiskCalibrationError("runtime provenance hash mismatch")
    bindings = _binding_manifest(value.get("binding_manifest"))
    deployment_id = _identifier(
        value.get("deployment_distribution_id"), "deployment_distribution_id"
    )

    calibration = value.get("calibration_evidence")
    normalized_calibration = None
    if calibration is not None:
        normalized_calibration = _validate_calibration(
            calibration, sorted(means), dimension
        )

    normalized = {
        "schema": PROBLEM_SCHEMA,
        "hypotheses": [
            {"hypothesis_id": item, "mean": _encode_complex_vector(means[item])}
            for item in sorted(means)
        ],
        "observation_dimension": dimension,
        "covariance": _encode_complex_matrix(covariance),
        "risk_policy": {
            "target_pairwise_error": threshold["target_pairwise_error"],
            "target_familywise_error": threshold["target_familywise_error"],
            "familywise_comparison_count": threshold["familywise_comparison_count"],
            "calibration_confidence": _json_float(confidence),
            "minimum_calibration_samples_per_hypothesis": minimum_samples,
            "decision_comparison": "no_positive_acceptance_slack_one_ulp_ties_are_errors",
        },
        "assumptions": assumptions,
        "deployment_distribution_id": deployment_id,
        "binding_manifest": bindings,
        "runtime_provenance": runtime,
        "runtime_provenance_sha256": runtime_sha256,
        "calibration_evidence": normalized_calibration,
    }
    if _canonical_bytes(normalized) != _canonical_bytes(dict(value)):
        raise RiskCalibrationError("risk problem is not canonically normalized")
    return normalized


def _validate_calibration(value: Any, ids: list[str], dimension: int) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "distribution_id",
        "calibration_split_sha256",
        "truth_oracle_sha256",
        "by_hypothesis",
        "calibration_sha256",
    }:
        raise RiskCalibrationError("calibration evidence fields are invalid")
    if value.get("schema") != CALIBRATION_SCHEMA:
        raise RiskCalibrationError("calibration evidence schema is invalid")
    raw_items = value.get("by_hypothesis")
    if not isinstance(raw_items, list) or len(raw_items) != len(ids):
        raise RiskCalibrationError("calibration hypothesis samples are invalid")
    items = []
    for raw, expected_id in zip(raw_items, ids):
        if not isinstance(raw, Mapping) or set(raw) != {
            "hypothesis_id",
            "samples",
            "samples_sha256",
        }:
            raise RiskCalibrationError("calibration sample fields are invalid")
        hypothesis_id = _identifier(
            raw.get("hypothesis_id"), "calibration hypothesis_id"
        )
        if hypothesis_id != expected_id:
            raise RiskCalibrationError(
                "calibration samples are not canonically ordered"
            )
        raw_samples = raw.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise RiskCalibrationError("calibration samples must be a non-empty array")
        samples = [
            _encode_complex_vector(
                _decode_complex_vector(item, expected_dimension=dimension)
            )
            for item in raw_samples
        ]
        body = {"hypothesis_id": hypothesis_id, "samples": samples}
        if raw.get("samples_sha256") != _sha256_json(body):
            raise RiskCalibrationError("calibration sample hash mismatch")
        items.append({**body, "samples_sha256": raw["samples_sha256"]})
    body = {
        "schema": CALIBRATION_SCHEMA,
        "distribution_id": _identifier(
            value.get("distribution_id"), "calibration distribution_id"
        ),
        "calibration_split_sha256": _sha256(
            value.get("calibration_split_sha256"), "calibration_split_sha256"
        ),
        "truth_oracle_sha256": _sha256(
            value.get("truth_oracle_sha256"), "truth_oracle_sha256"
        ),
        "by_hypothesis": items,
    }
    if value.get("calibration_sha256") != _sha256_json(body):
        raise RiskCalibrationError("calibration evidence hash mismatch")
    return {**body, "calibration_sha256": value["calibration_sha256"]}


def _verify_report_envelope(
    report: Mapping[str, Any], trusted_keys: Mapping[str, bytes]
) -> dict[str, Any]:
    if not isinstance(report, Mapping) or set(report) != {
        "schema",
        "algorithm",
        "problem",
        "problem_sha256",
        "terminal",
        "metrics",
        "claims",
        "limitation",
        "evaluator_attestation",
        "report_sha256",
    }:
        raise RiskCalibrationError("risk report fields are invalid")
    if report.get("schema") != REPORT_SCHEMA or report.get("algorithm") != ALGORITHM:
        raise RiskCalibrationError("risk report schema or algorithm is invalid")
    if report.get("terminal") not in TERMINALS:
        raise RiskCalibrationError("risk report terminal is invalid")
    semantic = {
        key: copy.deepcopy(value)
        for key, value in report.items()
        if key != "report_sha256"
    }
    if report.get("report_sha256") != _sha256_json(semantic):
        raise RiskCalibrationError("risk report hash mismatch")
    attestation = report.get("evaluator_attestation")
    if not isinstance(attestation, Mapping) or set(attestation) != {
        "schema",
        "evaluator_key_id",
        "trust_scope",
        "body_sha256",
        "hmac_sha256",
    }:
        raise RiskCalibrationError("evaluator attestation is invalid")
    key_id = attestation.get("evaluator_key_id")
    if not isinstance(key_id, str) or key_id not in trusted_keys:
        raise RiskCalibrationError("evaluator key is not trusted")
    body = {
        key: value for key, value in semantic.items() if key != "evaluator_attestation"
    }
    expected = _make_attestation(
        body, key_id, _trusted_key(trusted_keys[key_id], f"trusted key: {key_id}")
    )
    if not hmac.compare_digest(
        _canonical_bytes(attestation), _canonical_bytes(expected)
    ):
        raise RiskCalibrationError("evaluator attestation mismatch")
    if report.get("problem_sha256") != _sha256_json(report.get("problem")):
        raise RiskCalibrationError("risk problem hash mismatch")
    _validate_normalized_problem(report["problem"])
    return copy.deepcopy(dict(report))


def _verify_external_bindings(
    problem: Mapping[str, Any],
    *,
    expected_distribution_manifest_sha256: str,
    expected_sampling_protocol_sha256: str,
    expected_decision_rule_sha256: str,
    expected_runtime_provenance_sha256: str,
    expected_calibration_split_sha256: str | None,
    expected_truth_oracle_sha256: str | None,
) -> None:
    """Require caller-pinned trust anchors instead of trusting self-description."""

    expected = {
        "distribution_manifest_sha256": _sha256(
            expected_distribution_manifest_sha256,
            "expected_distribution_manifest_sha256",
        ),
        "sampling_protocol_sha256": _sha256(
            expected_sampling_protocol_sha256, "expected_sampling_protocol_sha256"
        ),
        "decision_rule_sha256": _sha256(
            expected_decision_rule_sha256, "expected_decision_rule_sha256"
        ),
    }
    bindings = problem["binding_manifest"]
    for field, expected_digest in expected.items():
        if bindings[field] != expected_digest:
            raise RiskCalibrationError(f"external binding mismatch: {field}")
    runtime_digest = _sha256(
        expected_runtime_provenance_sha256,
        "expected_runtime_provenance_sha256",
    )
    if problem["runtime_provenance_sha256"] != runtime_digest:
        raise RiskCalibrationError(
            "external binding mismatch: runtime_provenance_sha256"
        )

    calibration = problem["calibration_evidence"]
    if calibration is None:
        if (
            expected_calibration_split_sha256 is not None
            or expected_truth_oracle_sha256 is not None
        ):
            raise RiskCalibrationError(
                "external calibration binding supplied without calibration evidence"
            )
        return
    expected_split = _sha256(
        expected_calibration_split_sha256,
        "expected_calibration_split_sha256",
    )
    expected_oracle = _sha256(
        expected_truth_oracle_sha256,
        "expected_truth_oracle_sha256",
    )
    if calibration["calibration_split_sha256"] != expected_split:
        raise RiskCalibrationError(
            "external binding mismatch: calibration_split_sha256"
        )
    if calibration["truth_oracle_sha256"] != expected_oracle:
        raise RiskCalibrationError("external binding mismatch: truth_oracle_sha256")


def _make_attestation(
    body: Mapping[str, Any], evaluator_key_id: str, evaluator_key: bytes
) -> dict[str, Any]:
    key_id = _identifier(evaluator_key_id, "evaluator_key_id")
    key = _trusted_key(evaluator_key, f"evaluator key: {key_id}")
    signing_body = {
        "schema": ATTESTATION_SCHEMA,
        "evaluator_key_id": key_id,
        "trust_scope": "local_or_shared_secret_only_not_independent_identity",
        "body_sha256": _sha256_json(body),
    }
    return {
        **signing_body,
        "hmac_sha256": hmac.new(
            key, _canonical_bytes(signing_body), hashlib.sha256
        ).hexdigest(),
    }


def _assumptions(value: Any) -> dict[str, bool]:
    if not isinstance(value, Mapping) or set(value) != ASSUMPTION_FIELDS:
        raise RiskCalibrationError("risk assumptions fields are invalid")
    result = {}
    for item in sorted(ASSUMPTION_FIELDS):
        if not isinstance(value[item], bool):
            raise RiskCalibrationError(f"risk assumption must be boolean: {item}")
        result[item] = value[item]
    return result


def _runtime(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != RUNTIME_FIELDS:
        raise RiskCalibrationError("runtime provenance fields are invalid")
    return {
        "runtime_id": _identifier(value.get("runtime_id"), "runtime_id"),
        "runtime_version": _nonempty(value.get("runtime_version"), "runtime_version"),
        "implementation_sha256": _sha256(
            value.get("implementation_sha256"), "implementation_sha256"
        ),
    }


def _binding_manifest(value: Any) -> dict[str, str]:
    fields = {
        "distribution_manifest_sha256",
        "sampling_protocol_sha256",
        "decision_rule_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise RiskCalibrationError("binding manifest fields are invalid")
    return {field: _sha256(value.get(field), field) for field in sorted(fields)}


def _covariance_matrix(value: Any, dimension: int) -> np.ndarray:
    if isinstance(value, bool):
        raise RiskCalibrationError("covariance is invalid")
    if isinstance(value, (int, float, complex, np.number)):
        scalar = complex(value)
        if not math.isfinite(scalar.real) or not math.isfinite(scalar.imag):
            raise RiskCalibrationError("covariance scalar must be finite")
        if scalar.imag != 0.0 or scalar.real <= 0.0:
            raise RiskCalibrationError("covariance scalar must be positive and real")
        matrix = np.eye(dimension, dtype=np.complex128) * scalar.real
    else:
        try:
            matrix = np.asarray(value, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise RiskCalibrationError("covariance is invalid") from exc
        if matrix.shape != (dimension, dimension):
            raise RiskCalibrationError(
                f"covariance must have shape {dimension}x{dimension}"
            )
    if not np.all(np.isfinite(matrix.real)) or not np.all(np.isfinite(matrix.imag)):
        raise RiskCalibrationError("covariance must be finite")
    if not np.array_equal(matrix, matrix.conj().T):
        raise RiskCalibrationError("covariance must be Hermitian")
    eigenvalues = np.linalg.eigvalsh(matrix)
    largest = float(np.max(eigenvalues))
    if not math.isfinite(largest) or float(np.min(eigenvalues)) <= 0.0:
        raise RiskCalibrationError("covariance must be positive definite")
    return matrix


def _complex_vector(
    value: complex | Sequence[complex],
    label: str,
    expected_dimension: int | None = None,
) -> np.ndarray:
    if isinstance(value, bool):
        raise RiskCalibrationError(f"{label} is invalid")
    if isinstance(value, (int, float, complex, np.number)):
        vector = np.asarray([value], dtype=np.complex128)
    else:
        try:
            vector = np.asarray(value, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise RiskCalibrationError(f"{label} is invalid") from exc
        if vector.ndim != 1 or len(vector) < 1:
            raise RiskCalibrationError(f"{label} must be a non-empty vector")
    if expected_dimension is not None and len(vector) != expected_dimension:
        raise RiskCalibrationError(
            f"{label} must contain {expected_dimension} complex values"
        )
    if not np.all(np.isfinite(vector.real)) or not np.all(np.isfinite(vector.imag)):
        raise RiskCalibrationError(f"{label} must be finite")
    return vector


def _encode_complex_vector(value: np.ndarray) -> list[list[float]]:
    return [[_json_float(item.real), _json_float(item.imag)] for item in value]


def _decode_complex_vector(
    value: Any, expected_dimension: int | None = None
) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise RiskCalibrationError("encoded complex vector is invalid")
    result = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise RiskCalibrationError(
                "encoded complex value must be a [real, imag] pair"
            )
        result.append(
            complex(_finite(pair[0], "complex real"), _finite(pair[1], "complex imag"))
        )
    vector = np.asarray(result, dtype=np.complex128)
    if expected_dimension is not None and len(vector) != expected_dimension:
        raise RiskCalibrationError(
            f"encoded complex vector must contain {expected_dimension} pairs"
        )
    return vector


def _encode_complex_matrix(value: np.ndarray) -> list[list[list[float]]]:
    return [_encode_complex_vector(row) for row in value]


def _decode_complex_matrix(value: Any, dimension: int | None = None) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise RiskCalibrationError("encoded complex matrix is invalid")
    rows = [_decode_complex_vector(row, expected_dimension=dimension) for row in value]
    matrix = np.asarray(rows, dtype=np.complex128)
    if dimension is not None and matrix.shape != (dimension, dimension):
        raise RiskCalibrationError(
            f"encoded complex matrix must have shape {dimension}x{dimension}"
        )
    return matrix


def _squared_distance(
    observation: np.ndarray, mean: np.ndarray, inverse_covariance: np.ndarray
) -> float:
    delta = observation - mean
    result = float(np.real(delta.conj().T @ inverse_covariance @ delta))
    return max(0.0, result)


def _clopper_pearson_upper(errors: int, trials: int, tail_probability: float) -> float:
    if trials <= 0:
        return 1.0
    if errors < 0 or errors > trials:
        raise RiskCalibrationError("binomial error count is invalid")
    if not math.isfinite(tail_probability) or not 0.0 < tail_probability < 1.0:
        raise RiskCalibrationError("Clopper-Pearson tail probability is invalid")
    if errors >= trials:
        return 1.0
    if errors == 0:
        # Avoid forming 1-tail, which erases extreme confidence levels.
        result = -math.expm1(math.log(tail_probability) / trials)
    else:
        result = float(
            beta_distribution.isf(tail_probability, errors + 1, trials - errors)
        )
    if not math.isfinite(result):
        raise RiskCalibrationError("Clopper-Pearson bound is not finite")
    if not 0.0 <= result <= 1.0:
        raise RiskCalibrationError("Clopper-Pearson bound is outside [0, 1]")
    return result


def _canonical_bytes(value: Any) -> bytes:
    return canonical_yaml(value).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return yaml_identity(value)[1]


def _identifier(value: Any, label: str) -> str:
    text = value if isinstance(value, str) else ""
    if not _ID_RE.fullmatch(text):
        raise RiskCalibrationError(f"{label} is invalid")
    return text


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RiskCalibrationError(f"{label} must be a non-empty string")
    return value


def _sha256(value: Any, label: str) -> str:
    text = value.lower() if isinstance(value, str) else ""
    if len(text) != 64 or any(item not in "0123456789abcdef" for item in text):
        raise RiskCalibrationError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _trusted_key(value: Any, label: str) -> bytes:
    if not isinstance(value, (bytes, bytearray)) or len(value) < 32:
        raise RiskCalibrationError(f"{label} must contain at least 32 bytes")
    return bytes(value)


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise RiskCalibrationError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise RiskCalibrationError(f"{label} must be a finite number")
    return result


def _risk_probability(value: Any, label: str) -> float:
    result = _finite(value, label)
    if not 0.0 < result < 0.5:
        raise RiskCalibrationError(f"{label} must be strictly between zero and 0.5")
    return result


def _confidence_probability(value: Any, label: str) -> float:
    result = _finite(value, label)
    if not 0.5 < result < 1.0:
        raise RiskCalibrationError(f"{label} must be strictly between 0.5 and one")
    return result


def _positive_integer(value: Any, label: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise RiskCalibrationError(f"{label} must be a positive integer")
    return int(value)


def _json_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise RiskCalibrationError("computed metric is not finite")
    if result == 0.0:
        return 0.0
    return result


def _exp_probability_or_none(log_probability: float) -> float | None:
    """Return a representable probability while retaining log form separately."""

    log_value = _json_float(log_probability)
    value = math.exp(log_value)
    if value == 0.0:
        return None
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise RiskCalibrationError("derived probability is invalid")
    return value


__all__ = [
    "ALGORITHM",
    "ATTESTATION_SCHEMA",
    "PROBLEM_SCHEMA",
    "REPORT_SCHEMA",
    "RiskCalibrationError",
    "TERMINALS",
    "compile_risk_calibrated_observability",
    "replay_risk_calibration",
    "required_mahalanobis_separation",
    "runtime_provenance_sha256",
]
