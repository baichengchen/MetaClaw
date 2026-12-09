from __future__ import annotations

import copy
import math
from statistics import NormalDist

import numpy as np
import pytest

from scientific_compiler import risk_calibrated_observability as risk
from scientific_compiler.risk_calibrated_observability import (
    RiskCalibrationError,
    compile_risk_calibrated_observability,
    replay_risk_calibration,
    required_mahalanobis_separation,
    runtime_provenance_sha256,
)


EVALUATOR_KEY_ID = "independent-evaluator"
EVALUATOR_KEY = b"risk-calibration-evaluator-key!!" * 2
TRUSTED_KEYS = {EVALUATOR_KEY_ID: EVALUATOR_KEY}
RUNTIME = {
    "runtime_id": "metaclaw-python",
    "runtime_version": "risk-core-test-1",
    "implementation_sha256": "a" * 64,
}
DISTRIBUTION_MANIFEST_SHA256 = "b" * 64
SAMPLING_PROTOCOL_SHA256 = "c" * 64
DECISION_RULE_SHA256 = "d" * 64
CALIBRATION_SPLIT_SHA256 = "e" * 64
TRUTH_ORACLE_SHA256 = "f" * 64
RUNTIME_SHA256 = runtime_provenance_sha256(RUNTIME)


def _assumptions(**updates):
    result = {
        "proper_complex_gaussian": True,
        "shared_known_covariance": True,
        "equal_priors": True,
        "frozen_before_evaluation": True,
        "calibration_iid": True,
        "calibration_independent_of_tuning": True,
        "labels_truth_oracle_attested": True,
        "sampling_frame_frozen": True,
        "no_sample_exclusion": True,
    }
    result.update(updates)
    return result


def _compile(means, covariance=1.0, **kwargs):
    if "calibration_samples" in kwargs:
        kwargs.setdefault("calibration_split_sha256", CALIBRATION_SPLIT_SHA256)
        kwargs.setdefault("truth_oracle_sha256", TRUTH_ORACLE_SHA256)
    return compile_risk_calibrated_observability(
        means,
        covariance,
        target_pairwise_error=kwargs.pop("target_pairwise_error", 0.05),
        assumptions=kwargs.pop("assumptions", _assumptions()),
        deployment_distribution_id=kwargs.pop(
            "deployment_distribution_id", "frozen-distribution-v1"
        ),
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
        runtime_provenance=kwargs.pop("runtime_provenance", RUNTIME),
        distribution_manifest_sha256=kwargs.pop(
            "distribution_manifest_sha256", DISTRIBUTION_MANIFEST_SHA256
        ),
        sampling_protocol_sha256=kwargs.pop(
            "sampling_protocol_sha256", SAMPLING_PROTOCOL_SHA256
        ),
        decision_rule_sha256=kwargs.pop("decision_rule_sha256", DECISION_RULE_SHA256),
        **kwargs,
    )


def _replay(report, **updates):
    arguments = {
        "trusted_evaluator_keys": TRUSTED_KEYS,
        "expected_distribution_manifest_sha256": DISTRIBUTION_MANIFEST_SHA256,
        "expected_sampling_protocol_sha256": SAMPLING_PROTOCOL_SHA256,
        "expected_decision_rule_sha256": DECISION_RULE_SHA256,
        "expected_runtime_provenance_sha256": RUNTIME_SHA256,
    }
    if report["problem"]["calibration_evidence"] is not None:
        arguments.update(
            {
                "expected_calibration_split_sha256": CALIBRATION_SPLIT_SHA256,
                "expected_truth_oracle_sha256": TRUTH_ORACLE_SHA256,
            }
        )
    arguments.update(updates)
    return replay_risk_calibration(report, **arguments)


def _proper_complex_samples(mean, covariance, count, seed):
    rng = np.random.default_rng(seed)
    mean = np.atleast_1d(np.asarray(mean, dtype=np.complex128))
    covariance = np.asarray(covariance, dtype=np.complex128)
    if covariance.ndim == 0:
        covariance = np.eye(len(mean), dtype=np.complex128) * covariance
    standard = (
        rng.standard_normal((count, len(mean)))
        + 1j * rng.standard_normal((count, len(mean)))
    ) / math.sqrt(2.0)
    # Samples are stored as rows.  If y = L z in column notation, then the
    # row representation is z.T @ L.T (not L.H).
    return mean + standard @ np.linalg.cholesky(covariance).T


def test_pairwise_threshold_is_derived_from_exact_complex_gaussian_formula():
    threshold = required_mahalanobis_separation(0.1)
    expected = math.sqrt(2.0) * NormalDist().inv_cdf(0.9)

    assert threshold["required_minimum_mahalanobis_separation"] == pytest.approx(
        expected, rel=1e-14
    )
    assert threshold["pairwise_error_formula"] == "Phi(-d/sqrt(2))"
    assert (
        threshold["threshold_source"] == "derived_from_declared_risk_not_manual_gamma"
    )
    assert NormalDist().cdf(-expected / math.sqrt(2.0)) == pytest.approx(0.1)


def test_one_ulp_below_separation_threshold_is_not_accepted():
    required = required_mahalanobis_separation(0.05)[
        "required_minimum_mahalanobis_separation"
    ]
    below = _compile({"clean": 0.0, "fault": np.nextafter(required, -math.inf)})
    above = _compile({"clean": 0.0, "fault": np.nextafter(required, math.inf)})

    assert below["terminal"] == "algebraic_only"
    assert below["metrics"]["separation_threshold_met"] is False
    assert above["terminal"] == "risk_calibrated"
    assert above["metrics"]["separation_threshold_met"] is True


def test_familywise_target_uses_conservative_union_bound_and_larger_m_is_stricter():
    m2 = required_mahalanobis_separation(
        0.1, target_familywise_error=0.08, familywise_comparison_count=2
    )
    m8 = required_mahalanobis_separation(
        0.1, target_familywise_error=0.08, familywise_comparison_count=8
    )

    assert m2["bonferroni_per_comparison_error"] == pytest.approx(0.04)
    assert m8["bonferroni_per_comparison_error"] == pytest.approx(0.01)
    assert (
        m8["required_minimum_mahalanobis_separation"]
        > m2["required_minimum_mahalanobis_separation"]
    )
    assert m8["familywise_method"] == "union_bound_bonferroni"


def test_extreme_tail_targets_remain_nonzero_and_use_log_domain_quantiles():
    target = 1e-250
    threshold = required_mahalanobis_separation(target)
    assert threshold["target_pairwise_error"] == target
    assert threshold["effective_per_comparison_error"] == target
    assert math.isfinite(threshold["required_minimum_mahalanobis_separation"])
    assert threshold["effective_log_probability"] == pytest.approx(math.log(target))

    report = _compile(
        {
            "clean": 0.0,
            "fault": threshold["required_minimum_mahalanobis_separation"] + 0.25,
        },
        target_pairwise_error=target,
    )
    assert report["terminal"] == "risk_calibrated"
    assert report["metrics"]["maximum_exact_equal_prior_pairwise_error"] > 0.0

    # The Bonferroni quotient is below the smallest representable positive
    # float.  Its log probability remains bound and drives a finite threshold.
    subnormal = required_mahalanobis_separation(
        1e-300,
        target_familywise_error=np.nextafter(0.0, 1.0),
        familywise_comparison_count=2,
    )
    assert subnormal["bonferroni_per_comparison_error"] is None
    assert math.isfinite(subnormal["bonferroni_log_probability"])
    assert math.isfinite(subnormal["required_minimum_mahalanobis_separation"])


@pytest.mark.parametrize("invalid", [0.0, -1e-9, 0.5, math.inf, math.nan])
def test_invalid_or_nonfinite_risk_targets_are_rejected(invalid):
    with pytest.raises(RiskCalibrationError):
        required_mahalanobis_separation(invalid)


def test_deterministic_monte_carlo_verifies_proper_complex_formula_convention():
    covariance = np.asarray(
        [[1.7, 0.35 + 0.2j], [0.35 - 0.2j, 0.9]], dtype=np.complex128
    )
    raw_delta = np.asarray([1.0 + 0.7j, -0.4 + 0.8j])
    inverse = np.linalg.inv(covariance)
    raw_distance = math.sqrt(float(np.real(raw_delta.conj().T @ inverse @ raw_delta)))
    target_distance = 2.0
    delta = raw_delta * (target_distance / raw_distance)
    count = 120_000
    samples = _proper_complex_samples(np.zeros(2), covariance, count, seed=4711)
    midpoint = delta / 2.0

    distance_to_zero = np.einsum("bi,ij,bj->b", samples.conj(), inverse, samples).real
    shifted = samples - delta
    distance_to_delta = np.einsum("bi,ij,bj->b", shifted.conj(), inverse, shifted).real
    empirical = float(np.mean(distance_to_delta <= distance_to_zero))
    theoretical = NormalDist().cdf(-target_distance / math.sqrt(2.0))

    # The midpoint is unused algebraically but makes the equal-prior geometry
    # explicit: the nearest-mean boundary passes through it.
    assert midpoint.shape == (2,)
    assert empirical == pytest.approx(theoretical, abs=0.003)


def test_correlated_complex_covariance_yields_a_risk_calibrated_report():
    covariance = np.asarray(
        [[2.0, 0.3 + 0.25j], [0.3 - 0.25j, 1.1]], dtype=np.complex128
    )
    delta = np.asarray([3.0 + 1.0j, -1.0 + 2.0j])
    distance = math.sqrt(
        float(np.real(delta.conj().T @ np.linalg.inv(covariance) @ delta))
    )
    exact_error = NormalDist().cdf(-distance / math.sqrt(2.0))
    report = _compile(
        {"clean": np.zeros(2), "fault": delta},
        covariance,
        target_pairwise_error=min(0.49, exact_error * 1.1),
    )

    assert report["terminal"] == "risk_calibrated"
    assert report["metrics"]["minimum_mahalanobis_separation"] == pytest.approx(
        distance, rel=1e-12
    )
    assert report["metrics"][
        "maximum_exact_equal_prior_pairwise_error"
    ] == pytest.approx(exact_error, rel=1e-12)
    assert report["claims"]["non_gaussian_parametric_guarantee"] is False
    assert _replay(report)["valid"]


def test_short_separation_or_unattested_distribution_is_only_algebraic():
    short = _compile({"clean": 0.0, "fault": 0.2})
    unknown_distribution = _compile(
        {"clean": 0.0, "fault": 6.0},
        assumptions=_assumptions(proper_complex_gaussian=False),
    )

    assert short["terminal"] == "algebraic_only"
    assert short["limitation"]["reason"] == "derived_risk_separation_not_met"
    assert unknown_distribution["terminal"] == "algebraic_only"
    assert (
        unknown_distribution["limitation"]["reason"]
        == "proper_complex_gaussian_risk_assumptions_not_attested"
    )
    assert (
        unknown_distribution["claims"]["equal_prior_pairwise_risk_calibrated"] is False
    )


def test_unbound_post_evaluation_tuning_fails_closed():
    report = _compile(
        {"clean": 0.0, "fault": 6.0},
        assumptions=_assumptions(frozen_before_evaluation=False),
    )

    assert report["terminal"] == "insufficient_evidence"
    assert "not_frozen" in report["limitation"]["reason"]


def test_frozen_finite_calibration_passes_simultaneous_one_sided_bounds():
    means = {"left": -4.0, "middle": 0.0, "right": 4.0}
    samples = {
        item: list(_proper_complex_samples(value, 1.0, 600, seed=index + 10)[:, 0])
        for index, (item, value) in enumerate(means.items())
    }
    report = _compile(
        means,
        target_pairwise_error=0.05,
        target_familywise_error=0.08,
        familywise_comparison_count=2,
        calibration_samples=samples,
        calibration_distribution_id="frozen-distribution-v1",
        calibration_confidence=0.95,
        minimum_calibration_samples_per_hypothesis=500,
    )

    calibration = report["metrics"]["calibration"]
    assert report["terminal"] == "risk_calibrated"
    assert calibration["status"] == "passed"
    assert calibration["bound_count"] == 9  # six directed pairs + three family bounds
    assert calibration["minimum_sample_count"] == 600
    assert all(item["passed"] for item in calibration["pairwise_bounds"])
    assert all(item["passed"] for item in calibration["familywise_bounds"])
    assert report["claims"]["finite_sample_simultaneous_bound_passed"] is True
    evidence = report["problem"]["calibration_evidence"]
    assert len(evidence["calibration_sha256"]) == 64
    assert all(len(item["samples_sha256"]) == 64 for item in evidence["by_hypothesis"])


def test_small_finite_sample_abstains_even_with_zero_observed_errors():
    samples = {"clean": [0.0] * 8, "fault": [6.0] * 8}
    report = _compile(
        {"clean": 0.0, "fault": 6.0},
        calibration_samples=samples,
        calibration_distribution_id="frozen-distribution-v1",
        calibration_confidence=0.95,
    )

    bounds = report["metrics"]["calibration"]["pairwise_bounds"]
    assert all(item["errors"] == 0 for item in bounds)
    assert all(item["one_sided_upper_bound"] > 0.05 for item in bounds)
    assert report["terminal"] == "insufficient_evidence"
    assert report["limitation"]["reason"] == "calibration_confidence_bound_failed"


def test_cp_upper_bound_one_ulp_above_target_is_not_accepted():
    # Freeze the exact binary64 bound produced by the report policy, then put
    # the target exactly one representable float below it.
    baseline = _compile(
        {"clean": 0.0, "fault": 20.0},
        target_pairwise_error=0.1,
        calibration_samples={"clean": [0.0] * 100, "fault": [20.0] * 100},
        calibration_distribution_id="frozen-distribution-v1",
        calibration_confidence=0.95,
    )
    upper = baseline["metrics"]["calibration"]["pairwise_bounds"][0][
        "one_sided_upper_bound"
    ]
    target = np.nextafter(upper, 0.0)
    report = _compile(
        {"clean": 0.0, "fault": 20.0},
        target_pairwise_error=target,
        calibration_samples={"clean": [0.0] * 100, "fault": [20.0] * 100},
        calibration_distribution_id="frozen-distribution-v1",
        calibration_confidence=0.95,
    )

    assert (
        report["metrics"]["calibration"]["pairwise_bounds"][0]["one_sided_upper_bound"]
        == upper
    )
    assert report["terminal"] == "insufficient_evidence"
    assert report["limitation"]["reason"] == "calibration_confidence_bound_failed"


def test_shifted_calibration_labels_and_distribution_id_mismatch_fail_closed():
    swapped = {"clean": [6.0] * 80, "fault": [0.0] * 80}
    empirical_shift = _compile(
        {"clean": 0.0, "fault": 6.0},
        calibration_samples=swapped,
        calibration_distribution_id="frozen-distribution-v1",
    )
    declared_shift = _compile(
        {"clean": 0.0, "fault": 6.0},
        calibration_samples={"clean": [0.0] * 80, "fault": [6.0] * 80},
        calibration_distribution_id="different-distribution-v2",
    )

    assert empirical_shift["terminal"] == "insufficient_evidence"
    assert (
        empirical_shift["limitation"]["reason"] == "calibration_confidence_bound_failed"
    )
    assert declared_shift["terminal"] == "insufficient_evidence"
    assert declared_shift["limitation"]["reason"] == "calibration_distribution_mismatch"
    assert declared_shift["claims"]["distribution_shift_robustness_guarantee"] is False


def test_calibration_reused_for_tuning_is_not_accepted_as_validation():
    report = _compile(
        {"clean": 0.0, "fault": 6.0},
        assumptions=_assumptions(calibration_independent_of_tuning=False),
        calibration_samples={"clean": [0.0] * 100, "fault": [6.0] * 100},
        calibration_distribution_id="frozen-distribution-v1",
    )

    assert report["terminal"] == "insufficient_evidence"
    assert report["limitation"]["reason"] == "calibration_reused_for_tuning"


@pytest.mark.parametrize(
    ("assumption", "reason"),
    [
        ("labels_truth_oracle_attested", "calibration_truth_oracle_not_attested"),
        ("sampling_frame_frozen", "calibration_sampling_frame_not_frozen"),
        ("no_sample_exclusion", "calibration_sample_exclusion_not_ruled_out"),
    ],
)
def test_calibration_population_and_label_assumptions_fail_closed(assumption, reason):
    report = _compile(
        {"clean": 0.0, "fault": 6.0},
        assumptions=_assumptions(**{assumption: False}),
        calibration_samples={"clean": [0.0] * 100, "fault": [6.0] * 100},
        calibration_distribution_id="frozen-distribution-v1",
    )
    assert report["terminal"] == "insufficient_evidence"
    assert report["limitation"]["reason"] == reason


def test_calibration_requires_split_and_truth_oracle_hashes():
    with pytest.raises(RiskCalibrationError, match="calibration_split_sha256"):
        _compile(
            {"clean": 0.0, "fault": 6.0},
            calibration_samples={"clean": [0.0], "fault": [6.0]},
            calibration_distribution_id="frozen-distribution-v1",
            calibration_split_sha256=None,
        )
    with pytest.raises(RiskCalibrationError, match="truth_oracle_sha256"):
        _compile(
            {"clean": 0.0, "fault": 6.0},
            calibration_samples={"clean": [0.0], "fault": [6.0]},
            calibration_distribution_id="frozen-distribution-v1",
            truth_oracle_sha256=None,
        )


def test_invalid_covariances_and_underdeclared_family_size_are_rejected():
    with pytest.raises(RiskCalibrationError, match="Hermitian"):
        _compile(
            {"a": [0.0, 0.0], "b": [3.0, 0.0]},
            np.asarray([[1.0, 0.5j], [0.5j, 1.0]]),
        )
    with pytest.raises(RiskCalibrationError, match="positive definite"):
        _compile(
            {"a": [0.0, 0.0], "b": [3.0, 0.0]},
            np.asarray([[1.0, 1.0], [1.0, 1.0]]),
        )
    with pytest.raises(RiskCalibrationError, match="known competitor count"):
        _compile(
            {"a": 0.0, "b": 4.0, "c": 8.0},
            target_familywise_error=0.1,
            familywise_comparison_count=1,
        )


def test_api_has_no_manual_gamma_escape_hatch():
    with pytest.raises(TypeError, match="unexpected keyword"):
        _compile(
            {"clean": 0.0, "fault": 6.0},
            minimum_mahalanobis_separation=0.01,
        )


def test_duplicate_hypothesis_means_report_an_exact_alias_not_distinctness():
    report = _compile({"clean": 0.0, "fault": 0.0})
    assert report["terminal"] == "algebraic_only"
    assert report["limitation"]["reason"] == "hypothesis_mean_collision"
    assert "alias" in report["limitation"]["meaning"]
    assert report["claims"]["algebraically_distinct_hypotheses"] is False


def test_replay_requires_every_externally_pinned_hash():
    report = _compile(
        {"clean": 0.0, "fault": 6.0},
        calibration_samples={"clean": [0.0] * 100, "fault": [6.0] * 100},
        calibration_distribution_id="frozen-distribution-v1",
    )
    fields = [
        "expected_distribution_manifest_sha256",
        "expected_sampling_protocol_sha256",
        "expected_decision_rule_sha256",
        "expected_runtime_provenance_sha256",
        "expected_calibration_split_sha256",
        "expected_truth_oracle_sha256",
    ]
    for field in fields:
        with pytest.raises(RiskCalibrationError, match="binding mismatch"):
            _replay(report, **{field: "0" * 64})
    with pytest.raises(RiskCalibrationError, match="expected_calibration_split_sha256"):
        _replay(report, expected_calibration_split_sha256=None)


def test_report_states_shared_secret_hmac_scope_explicitly():
    report = _compile({"clean": 0.0, "fault": 6.0})
    assert (
        report["evaluator_attestation"]["trust_scope"]
        == "local_or_shared_secret_only_not_independent_identity"
    )
    assert report["claims"]["hmac_provides_independent_identity"] is False


def test_tamper_wrong_key_and_semantic_forgery_are_rejected():
    report = _compile({"clean": 0.0, "fault": 6.0})
    with pytest.raises(RiskCalibrationError, match="attestation"):
        _replay(
            report,
            trusted_evaluator_keys={
                EVALUATOR_KEY_ID: b"wrong-evaluator-key-material!!!!"
            },
        )

    tampered = copy.deepcopy(report)
    tampered["problem"]["runtime_provenance"]["runtime_version"] = "forged"
    tampered["problem_sha256"] = risk._sha256_json(tampered["problem"])
    semantic = {key: value for key, value in tampered.items() if key != "report_sha256"}
    tampered["report_sha256"] = risk._sha256_json(semantic)
    with pytest.raises(RiskCalibrationError, match="attestation"):
        _replay(tampered)

    # Even a party holding the evaluator key cannot alter a derived metric and
    # obtain semantic replay: the implementation recomputes it from the problem.
    forged = copy.deepcopy(report)
    forged["metrics"]["minimum_mahalanobis_separation"] = 999.0
    body = {
        key: value
        for key, value in forged.items()
        if key not in {"evaluator_attestation", "report_sha256"}
    }
    forged["evaluator_attestation"] = risk._make_attestation(
        body, EVALUATOR_KEY_ID, EVALUATOR_KEY
    )
    semantic = {key: value for key, value in forged.items() if key != "report_sha256"}
    forged["report_sha256"] = risk._sha256_json(semantic)
    with pytest.raises(RiskCalibrationError, match="semantic replay"):
        _replay(forged)


def test_calibration_sample_tamper_is_detected_before_statistics():
    report = _compile(
        {"clean": 0.0, "fault": 6.0},
        calibration_samples={"clean": [0.0] * 100, "fault": [6.0] * 100},
        calibration_distribution_id="frozen-distribution-v1",
    )
    tampered = copy.deepcopy(report)
    tampered["problem"]["calibration_evidence"]["by_hypothesis"][0]["samples"][0] = [
        9.0,
        0.0,
    ]
    with pytest.raises(RiskCalibrationError, match="hash mismatch"):
        _replay(tampered)
