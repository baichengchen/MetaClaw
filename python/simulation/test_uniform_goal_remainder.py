from __future__ import annotations

import copy
import hashlib
import hmac
from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse

from metaclaw_core.canonical_yaml import normalized_yaml_text as jcs_json, normalized_yaml_identity as sha256_jcs
from scientific_compiler.uniform_goal_remainder import (
    UniformGoalRemainderError,
    compile_uniform_goal_remainder,
    replay_uniform_goal_remainder,
)


KEY = b"uniform-goal-remainder-test-key-2026"
KEY_ID = "test-evaluator"


def _units(outputs: int) -> dict[str, object]:
    names = [f"output-{index}" for index in range(outputs)]
    return {
        "parameter": "dimensionless-amplitude",
        "state": "normalized-state",
        "residual": "normalized-residual",
        "outputs": names,
        "covariance_outputs": list(names),
    }


def _compile(
    A: object,
    b: object,
    C: object,
    D: object,
    f: object,
    G: object,
    covariance: object,
    **kwargs: object,
) -> dict[str, object]:
    return compile_uniform_goal_remainder(
        A,
        b,
        C,
        D,
        f,
        G,
        covariance,
        radius=float(kwargs.pop("radius", 0.1)),
        m=int(kwargs.pop("m", 2)),
        units=kwargs.pop("units", _units(int(C.shape[0]))),
        evaluator_key_id=KEY_ID,
        evaluator_integrity_key=KEY,
        validation_epsilons=kwargs.pop("validation_epsilons", ()),
        **kwargs,
    )


def _scalar_report(**kwargs: object) -> dict[str, object]:
    return _compile(
        np.array([[2.0 + 0.0j]]),
        np.array([1.0 + 0.0j]),
        np.array([[1.0 + 0.0j]]),
        np.array([[0.5 + 0.0j]]),
        np.array([0.1 + 0.0j]),
        np.array([[0.2 + 0.0j]]),
        np.array([[1.0 + 0.0j]]),
        **kwargs,
    )


def _rehash_and_retag(report: dict[str, object]) -> None:
    semantic = {key: value for key, value in report.items() if key != "report_sha256"}
    body = {key: value for key, value in semantic.items() if key != "integrity"}
    integrity = semantic["integrity"]
    assert isinstance(integrity, dict)
    integrity["body_sha256"] = sha256_jcs(body)[1]
    integrity["hmac_sha256"] = hmac.new(
        KEY,
        jcs_json(
            {
                "schema": integrity["schema"],
                "evaluator_key_id": integrity["evaluator_key_id"],
                "body": body,
            }
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    report["report_sha256"] = sha256_jcs(semantic)[1]


def test_scalar_identity_bound_and_replay() -> None:
    report = _scalar_report(validation_epsilons=())
    assert report["terminal"] == "certified"
    certificate = report["certificate"]
    assert isinstance(certificate, dict)
    assert certificate["uniform_whitened_l2_remainder_bound"] == pytest.approx(
        3.846153846153846e-5
    )
    assert report["validation"] == []
    replay = replay_uniform_goal_remainder(report, trusted_integrity_keys={KEY_ID: KEY})
    assert replay["valid"] is True
    assert replay["semantic_replay_verified"] is True


def test_random_complex_signed_grid_is_covered() -> None:
    rng = np.random.default_rng(41)
    n, p = 5, 3
    raw = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = raw.conj().T @ raw + 4.0 * np.eye(n)
    D = 0.08 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    b = rng.normal(size=n) + 1j * rng.normal(size=n)
    f = 0.1 * (rng.normal(size=n) + 1j * rng.normal(size=n))
    C = rng.normal(size=(p, n)) + 1j * rng.normal(size=(p, n))
    G = 0.1 * (rng.normal(size=(p, n)) + 1j * rng.normal(size=(p, n)))
    cov_raw = rng.normal(size=(p, p)) + 1j * rng.normal(size=(p, p))
    covariance = cov_raw @ cov_raw.conj().T + 0.5 * np.eye(p)
    covariance = (
        np.diag(np.real(np.diag(covariance)))
        + np.tril(covariance, -1)
        + np.tril(covariance, -1).conj().T
    )
    epsilons = np.linspace(-0.2, 0.2, 81)
    report = _compile(
        A,
        b,
        C,
        D,
        f,
        G,
        covariance,
        radius=0.2,
        validation_epsilons=tuple(epsilons),
    )
    assert report["terminal"] == "certified"
    assert len(report["validation"]) == 81
    assert all(item["covered_by_certificate"] for item in report["validation"])


def test_sparse_and_dense_paths_have_bound_parity() -> None:
    A = np.array([[3.0, 0.2], [0.1, 2.5]], dtype=np.complex128)
    D = np.array([[0.2, 0.1], [0.0, -0.1]], dtype=np.complex128)
    b = np.array([1.0, 0.5], dtype=np.complex128)
    f = np.array([0.1, -0.2], dtype=np.complex128)
    C = np.array([[1.0, 0.3]], dtype=np.complex128)
    G = np.array([[0.2, -0.1]], dtype=np.complex128)
    covariance = np.array([[0.7]], dtype=np.complex128)
    dense = _compile(A, b, C, D, f, G, covariance)
    sparse_report = _compile(
        sparse.csr_matrix(A),
        b,
        sparse.csr_matrix(C),
        sparse.csr_matrix(D),
        f,
        sparse.csr_matrix(G),
        covariance,
    )
    assert dense["terminal"] == sparse_report["terminal"] == "certified"
    assert sparse_report["certificate"][
        "uniform_whitened_l2_remainder_bound"
    ] == pytest.approx(
        dense["certificate"]["uniform_whitened_l2_remainder_bound"], rel=1e-12
    )


def test_correlated_covariance_changes_whitened_bound() -> None:
    A = np.diag([2.0, 3.0]).astype(np.complex128)
    b = np.array([1.0, 0.5], dtype=np.complex128)
    C = np.eye(2, dtype=np.complex128)
    D = np.array([[0.2, 0.0], [0.0, -0.1]], dtype=np.complex128)
    zero_b = np.zeros(2, dtype=np.complex128)
    zero_c = np.zeros((2, 2), dtype=np.complex128)
    identity = _compile(A, b, C, D, zero_b, zero_c, np.eye(2))
    correlated = _compile(
        A,
        b,
        C,
        D,
        zero_b,
        zero_c,
        np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.complex128),
    )
    assert identity["terminal"] == correlated["terminal"] == "certified"
    assert correlated["certificate"][
        "uniform_whitened_l2_remainder_bound"
    ] != pytest.approx(identity["certificate"]["uniform_whitened_l2_remainder_bound"])


def test_output_unit_rescaling_with_covariance_is_invariant() -> None:
    scale = 1e-9
    base = _scalar_report()
    scaled = _compile(
        np.array([[2.0]]),
        np.array([1.0]),
        scale * np.array([[1.0]]),
        np.array([[0.5]]),
        np.array([0.1]),
        scale * np.array([[0.2]]),
        np.array([[scale**2]]),
    )
    assert scaled["terminal"] == "certified"
    assert scaled["certificate"][
        "uniform_whitened_l2_remainder_bound"
    ] == pytest.approx(
        base["certificate"]["uniform_whitened_l2_remainder_bound"], rel=1e-11
    )


def test_q_at_or_above_one_fails_closed() -> None:
    report = _compile(
        np.array([[1.0]]),
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([[2.0]]),
        np.array([0.0]),
        np.array([[0.0]]),
        np.array([[1.0]]),
        radius=0.5,
    )
    assert report["terminal"] == "outside_certified_domain"
    assert report["certificate"]["admissible"] is False
    assert report["certificate"]["uniform_whitened_l2_remainder_bound"] is None


def test_validation_samples_do_not_change_bound_but_may_veto_certificate() -> None:
    arguments = (
        np.array([[3.0]]),
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([[float(1.0 / 3.0)]]),
        np.array([[1.0]]),
    )
    without = _compile(*arguments, radius=0.2, validation_epsilons=())
    with_samples = _compile(
        *arguments,
        radius=0.2,
        validation_epsilons=(-0.2, 0.05, 0.2),
    )
    without_certificate = copy.deepcopy(without["certificate"])
    with_certificate = copy.deepcopy(with_samples["certificate"])
    assert without_certificate.pop("admissible") is True
    assert with_certificate.pop("admissible") is False
    assert without_certificate.pop("validation_vetoed_certificate") is False
    assert with_certificate.pop("validation_vetoed_certificate") is True
    assert without_certificate == with_certificate
    assert without["terminal"] == "certified"
    assert with_samples["terminal"] == "insufficient_evidence"
    assert any(
        item.get("covered_by_certificate") is False
        for item in with_samples["validation"]
    )
    assert without["claims"]["validation_samples_used_to_form_certificate"] is False


def test_wrong_key_and_naive_tamper_are_rejected() -> None:
    report = _scalar_report()
    with pytest.raises(UniformGoalRemainderError, match="HMAC"):
        replay_uniform_goal_remainder(
            report,
            trusted_integrity_keys={KEY_ID: b"wrong-key-wrong-key-wrong-key-1234"},
        )
    tampered = copy.deepcopy(report)
    tampered["certificate"]["uniform_whitened_l2_remainder_bound"] = 0.0
    with pytest.raises(UniformGoalRemainderError, match="SHA-256"):
        replay_uniform_goal_remainder(tampered, trusted_integrity_keys={KEY_ID: KEY})


def test_validly_retagged_semantic_forgery_is_rejected() -> None:
    forged = copy.deepcopy(_scalar_report())
    forged["certificate"]["uniform_whitened_l2_remainder_bound"] = 0.0
    _rehash_and_retag(forged)
    with pytest.raises(UniformGoalRemainderError, match="semantic replay"):
        replay_uniform_goal_remainder(forged, trusted_integrity_keys={KEY_ID: KEY})


def test_validly_retagged_claim_forgery_is_rejected() -> None:
    forged = copy.deepcopy(_scalar_report())
    forged["claims"]["maxwell_physics_certified"] = True
    _rehash_and_retag(forged)
    with pytest.raises(UniformGoalRemainderError, match="claims semantic replay"):
        replay_uniform_goal_remainder(forged, trusted_integrity_keys={KEY_ID: KEY})


def test_invalid_units_and_nonpositive_covariance_are_rejected() -> None:
    bad_units = _units(1)
    bad_units["covariance_outputs"] = ["different"]
    with pytest.raises(UniformGoalRemainderError, match="units"):
        _scalar_report(units=bad_units)
    with pytest.raises(UniformGoalRemainderError, match="positive definite"):
        _compile(
            np.array([[2.0]]),
            np.array([1.0]),
            np.array([[1.0]]),
            np.array([[0.5]]),
            np.array([0.1]),
            np.array([[0.2]]),
            np.array([[0.0]]),
        )


def test_claim_scope_explicitly_excludes_non_affine_and_physics_truth() -> None:
    report = _scalar_report()
    assert report["claims"]["non_affine_paths_covered"] is False
    assert report["claims"]["maxwell_physics_certified"] is False
    assert report["claims"]["directed_rounding_interval_proof"] is False
    assert report["claims"]["hmac_integrity_not_physical_truth"] is True


def test_roundoff_enclosure_rejects_float_q_singularity_trap() -> None:
    report = _compile(
        np.array([[1.114289155882109e29]]),
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([[7.625799319879215e27]]),
        np.array([0.0]),
        np.array([[0.0]]),
        np.array([[1.0]]),
        radius=14.612096504786573,
        validation_epsilons=(-14.612096504786573,),
    )
    assert report["terminal"] != "certified"
    assert (
        report["claims"]["uniform_for_every_real_epsilon_in_declared_affine_interval"]
        is False
    )


def test_cancellation_error_is_inflated_and_validation_vetoes_undercoverage() -> None:
    arguments = (
        np.array([[3.0]]),
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([[float(1.0 / 3.0)]]),
        np.array([[1.0]]),
    )
    certificate_only = _compile(*arguments, radius=0.2)
    assert certificate_only["terminal"] == "certified"
    assert certificate_only["certificate"]["uniform_whitened_l2_remainder_bound"] > 0.0
    validated = _compile(*arguments, radius=0.2, validation_epsilons=(-0.2, 0.05, 0.2))
    assert validated["terminal"] == "insufficient_evidence"
    assert validated["certificate"]["validation_vetoed_certificate"] is True
    assert any(
        item.get("covered_by_certificate") is False for item in validated["validation"]
    )


def test_tangent_state_cancellation_and_tiny_norms_do_not_collapse_to_zero() -> None:
    tangent_cancellation = _compile(
        np.array([[3.0]]),
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([[1.0]]),
        np.array([float(1.0 / 3.0)]),
        np.array([[0.0]]),
        np.array([[1.0]]),
        radius=0.2,
    )
    assert tangent_cancellation["terminal"] == "certified"
    assert (
        tangent_cancellation["certificate"]["uniform_whitened_l2_remainder_bound"] > 0.0
    )

    tiny = _compile(
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([[0.0]]),
        np.array([[0.0]]),
        np.array([1.0]),
        np.array([[1e-200]]),
        np.array([[1.0]]),
        radius=1.0,
        validation_epsilons=(-1.0, 1.0),
    )
    assert tiny["terminal"] == "certified"
    assert tiny["certificate"]["uniform_whitened_l2_remainder_bound"] >= 1e-200
    assert all(item["covered_by_certificate"] for item in tiny["validation"])


def test_extreme_products_fail_closed_instead_of_underflowing_or_crashing() -> None:
    report = _compile(
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([[0.0]]),
        np.array([[0.0]]),
        np.array([1e200]),
        np.array([[1e200]]),
        np.array([[1.0]]),
        radius=1e-200,
        solve_residual_tolerance=1e190,
    )
    assert report["terminal"] in {"certified", "insufficient_evidence"}
    if report["terminal"] == "certified":
        assert report["certificate"]["uniform_whitened_l2_remainder_bound"] >= 1.0


def test_nonhermitian_covariance_is_not_silently_completed() -> None:
    covariance = np.array(
        [[1.0, 1.0 - 1e-14 + 5e-13j], [1.0 - 1e-14, 1.0]],
        dtype=np.complex128,
    )
    with pytest.raises(UniformGoalRemainderError, match="Hermitian"):
        _compile(
            np.eye(2),
            np.ones(2),
            np.eye(2),
            np.zeros((2, 2)),
            np.zeros(2),
            np.zeros((2, 2)),
            covariance,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("maximum_condition_number", "nan"),
        ("solve_residual_tolerance", "nan"),
        ("moment_order", True),
        ("validation_epsilons", [False]),
    ],
)
def test_replay_rejects_validly_retagged_malformed_policy(
    field: str, value: object
) -> None:
    forged = copy.deepcopy(_scalar_report())
    forged["policy"][field] = value
    policy_body = {
        key: item for key, item in forged["policy"].items() if key != "policy_sha256"
    }
    forged["policy"]["policy_sha256"] = sha256_jcs(policy_body)[1]
    _rehash_and_retag(forged)
    with pytest.raises(UniformGoalRemainderError, match="policy values"):
        replay_uniform_goal_remainder(forged, trusted_integrity_keys={KEY_ID: KEY})


def test_hmac_binds_integrity_schema_and_key_identity() -> None:
    report = copy.deepcopy(_scalar_report())
    report["integrity"]["evaluator_key_id"] = "alias-evaluator"
    semantic = {key: value for key, value in report.items() if key != "report_sha256"}
    report["report_sha256"] = sha256_jcs(semantic)[1]
    with pytest.raises(UniformGoalRemainderError, match="HMAC"):
        replay_uniform_goal_remainder(
            report,
            trusted_integrity_keys={KEY_ID: KEY, "alias-evaluator": KEY},
        )

    bad_schema = copy.deepcopy(_scalar_report())
    bad_schema["integrity"]["schema"] = "attacker-controlled-integrity/1.0"
    semantic = {
        key: value for key, value in bad_schema.items() if key != "report_sha256"
    }
    bad_schema["report_sha256"] = sha256_jcs(semantic)[1]
    with pytest.raises(UniformGoalRemainderError, match="integrity envelope semantics"):
        replay_uniform_goal_remainder(bad_schema, trusted_integrity_keys={KEY_ID: KEY})


def test_covariance_whitener_error_is_debited_from_mahalanobis_bound() -> None:
    covariance = np.array(
        [
            [0.44525275617116467, -0.4969378975872555],
            [-0.4969378975872555, 0.5548472267225251],
        ],
        dtype=np.complex128,
    )
    delta_c = np.array(
        [[-0.028168049919382047], [0.016466071097401832]],
        dtype=np.complex128,
    )
    report = _compile(
        np.array([[1.0]]),
        np.array([0.0]),
        np.zeros((2, 1)),
        np.array([[0.0]]),
        np.array([1.0]),
        delta_c,
        covariance,
        radius=1.0,
        m=1,
        validation_epsilons=(-1.0, 1.0),
    )
    assert report["terminal"] == "certified"
    certificate = report["certificate"]
    bound = certificate["uniform_covariance_mahalanobis_l2_remainder_bound"]

    a = Fraction.from_float(float(covariance[0, 0].real))
    b = Fraction.from_float(float(covariance[0, 1].real))
    d = Fraction.from_float(float(covariance[1, 1].real))
    x = Fraction.from_float(float(delta_c[0, 0].real))
    y = Fraction.from_float(float(delta_c[1, 0].real))
    exact_squared_norm = (d * x * x - 2 * b * x * y + a * y * y) / (a * d - b * b)
    assert Fraction.from_float(float(bound)) ** 2 >= exact_squared_norm
    assert certificate["covariance_metric_inflation"] > 1.0


def test_gradual_underflow_in_long_complex_dot_products_is_enclosed() -> None:
    dimension = 64
    eta = float(np.nextafter(0.0, 1.0))
    delta_a = sparse.csr_matrix(
        (
            np.full(dimension, eta),
            (np.arange(dimension), np.zeros(dimension, dtype=int)),
        ),
        shape=(dimension, dimension),
    )
    delta_b = np.zeros(dimension)
    delta_b[0] = 1.0
    report = _compile(
        sparse.eye(dimension, format="csr"),
        np.zeros(dimension),
        np.full((1, dimension), 0.5),
        delta_a,
        delta_b,
        np.zeros((1, dimension)),
        np.ones((1, 1)),
        radius=1.0,
        m=1,
        validation_epsilons=(-1.0, 1.0),
    )
    assert report["terminal"] == "certified"
    bound = report["certificate"]["uniform_covariance_mahalanobis_l2_remainder_bound"]
    exact_float_remainder = (
        Fraction(dimension, 2)
        * Fraction.from_float(eta)
        / (Fraction(1) + Fraction.from_float(eta))
    )
    assert Fraction.from_float(float(bound)) >= exact_float_remainder
