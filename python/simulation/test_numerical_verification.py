from __future__ import annotations

import copy
from metaclaw_core import yaml_io

import pytest

from validation.numerical_verification import (
    AXIS_CONTROL_COMPONENT,
    EVIDENCE_SCHEMA,
    REQUIRED_AXES,
    SETUP_FINGERPRINT_COMPONENTS,
    certify_numerical_verification,
    verify_numerical_verification,
    write_numerical_verification,
)


def _hash(index: int) -> str:
    return f"{index:064x}"


def _reference_fingerprints() -> dict[str, str]:
    return {
        component: _hash(index + 1)
        for index, component in enumerate(SETUP_FINGERPRINT_COMPONENTS)
    }


def _fingerprints(
    reference: dict[str, str], axis: str, observation_index: int
) -> dict[str, str]:
    result = dict(reference)
    if observation_index:
        result[AXIS_CONTROL_COMPONENT[axis]] = _hash(
            100 + 10 * REQUIRED_AXES.index(axis) + observation_index
        )
    return result


def _refinement_observations(
    axis: str,
    reference: dict[str, str],
) -> list[dict]:
    controls = (1.0, 2.0, 4.0) if axis == "run_duration" else (1.0, 0.5, 0.25)
    observations = []
    for index, (control, value) in enumerate(zip(controls, (11.0, 10.25, 10.0625))):
        item = {
            "run_id": f"{axis}-{index}",
            "control_value": control,
            "value": value,
            "artifact_sha256": _hash(1000 + 10 * REQUIRED_AXES.index(axis) + index),
            "setup_fingerprints": _fingerprints(reference, axis, index),
        }
        if axis == "time_step":
            item.update({"cfl_number": 0.8 * control, "cfl_limit": 1.0})
        observations.append(item)
    return observations


def _evidence() -> dict:
    reference = _reference_fingerprints()
    spectral_observations = []
    for index, (value, method, window) in enumerate(
        (
            (10.0, "fft_peak", "hann"),
            (10.01, "lorentzian_fit", "blackman"),
            (9.99, "matrix_pencil", "hann"),
        )
    ):
        spectral_observations.append(
            {
                "run_id": f"spectral-{index}",
                "value": value,
                "artifact_sha256": _hash(2000 + index),
                "fit_method": method,
                "window_function": window,
                "fit_residual_relative": 0.002,
                "setup_fingerprints": _fingerprints(reference, "spectral_fit", index),
            }
        )
    return {
        "schema": EVIDENCE_SCHEMA,
        "quantity": "resonant_frequency",
        "unit": "GHz",
        "reference_setup_fingerprints": reference,
        "axes": {
            "spatial_mesh": {
                "observations": _refinement_observations("spatial_mesh", reference)
            },
            "time_step": {
                "observations": _refinement_observations("time_step", reference)
            },
            "run_duration": {
                "observations": _refinement_observations("run_duration", reference)
            },
            "spectral_fit": {"observations": spectral_observations},
        },
    }


def test_pass_is_explicitly_a_numerical_diagnostic_not_scientific_certification() -> None:
    report = certify_numerical_verification(_evidence())

    assert report["terminal"] == "numerical_diagnostics_passed"
    assert report["success"] is True
    assert report["claims"] == ["independent_multi_axis_numerical_diagnostics_passed"]
    assert report["verification_scope"]["full_scientific_certification"] is False
    assert "end_to_end_scientific_correctness" in report["verification_scope"][
        "does_not_establish"
    ]
    assert report["solver_declared_convergence_used"] is False
    assert all(axis["terminal"] == "verified" for axis in report["axes"].values())


def test_numerical_verification_is_exposed_by_validation_package() -> None:
    from validation import certify_numerical_verification as exported

    assert exported(_evidence())["success"] is True


def test_input_contract_is_versioned_and_fails_closed() -> None:
    evidence = _evidence()
    evidence["schema"] = "metaclaw.multi-axis-numerical-evidence/999.0"

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert "evidence_schema_invalid" in report["input_errors"]


@pytest.mark.parametrize("axis", REQUIRED_AXES)
def test_missing_axis_fails_closed(axis: str) -> None:
    evidence = _evidence()
    del evidence["axes"][axis]

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert any(f"axes.{axis}_missing" in error for error in report["input_errors"])


@pytest.mark.parametrize("axis", REQUIRED_AXES)
def test_invariant_fingerprint_change_rejects_confounding(axis: str) -> None:
    evidence = _evidence()
    evidence["axes"][axis]["observations"][1]["setup_fingerprints"]["materials"] = _hash(
        9999
    )

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert any("materials_confounds" in error for error in report["input_errors"])


def test_declared_control_fingerprint_must_actually_vary() -> None:
    evidence = _evidence()
    reference = evidence["reference_setup_fingerprints"]
    for observation in evidence["axes"]["spatial_mesh"]["observations"]:
        observation["setup_fingerprints"]["mesh"] = reference["mesh"]

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert any("mesh_fingerprint_does_not_vary" in error for error in report["input_errors"])


def test_each_study_must_include_the_declared_reference_control() -> None:
    evidence = _evidence()
    for index, observation in enumerate(evidence["axes"]["run_duration"]["observations"]):
        observation["setup_fingerprints"]["run_duration"] = _hash(8000 + index)

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert any(
        "run_duration_reference_fingerprint_not_observed" in error
        for error in report["input_errors"]
    )


def test_each_distinct_control_value_requires_a_distinct_fingerprint() -> None:
    evidence = _evidence()
    observations = evidence["axes"]["spatial_mesh"]["observations"]
    observations[2]["setup_fingerprints"]["mesh"] = observations[1][
        "setup_fingerprints"
    ]["mesh"]

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert any(
        "mesh_fingerprint_reused_for_distinct_values" in error
        for error in report["input_errors"]
    )


def test_cfl_limit_violation_is_a_failed_diagnostic() -> None:
    evidence = _evidence()
    evidence["axes"]["time_step"]["observations"][0]["cfl_number"] = 1.1

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "not_numerically_verified"
    assert any("cfl_exceeds_declared_limit" in failure for failure in report["scientific_failures"])


def test_cfl_must_scale_with_time_step_when_mesh_is_fixed() -> None:
    evidence = _evidence()
    evidence["axes"]["time_step"]["observations"][1]["cfl_number"] = 0.7

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "not_numerically_verified"
    assert any("cfl_does_not_scale_with_time_step" in failure for failure in report["scientific_failures"])


def test_run_duration_uses_inverse_control_refinement() -> None:
    report = certify_numerical_verification(_evidence())
    duration = report["axes"]["run_duration"]

    assert duration["diagnostics"]["method"] == "inverse_duration_richardson_diagnostic"
    assert duration["diagnostics"]["refinement"]["observed_order"] == pytest.approx(2.0)


def test_spectral_fit_requires_independent_methods_and_windows() -> None:
    evidence = _evidence()
    for observation in evidence["axes"]["spectral_fit"]["observations"]:
        observation["fit_method"] = "fft_peak"
        observation["window_function"] = "hann"

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "insufficient_evidence"
    assert any("spectral_fit_methods_insufficient" in error for error in report["input_errors"])
    assert any("window_functions_insufficient" in error for error in report["input_errors"])


def test_spectral_disagreement_or_bad_fit_is_not_verified() -> None:
    evidence = _evidence()
    evidence["axes"]["spectral_fit"]["observations"][2]["value"] = 11.0
    evidence["axes"]["spectral_fit"]["observations"][1]["fit_residual_relative"] = 0.02

    report = certify_numerical_verification(evidence)

    assert report["terminal"] == "not_numerically_verified"
    assert any("spectral_estimates_disagree" in failure for failure in report["scientific_failures"])
    assert any("fit_residual_exceeds" in failure for failure in report["scientific_failures"])


def test_individually_converged_axes_must_agree_on_retained_qoi() -> None:
    evidence = _evidence()
    offsets = {
        "spatial_mesh": 0.0,
        "time_step": 100.0,
        "run_duration": 200.0,
        "spectral_fit": 300.0,
    }
    for axis, offset in offsets.items():
        for observation in evidence["axes"][axis]["observations"]:
            observation["value"] += offset

    report = certify_numerical_verification(evidence)

    assert all(axis["success"] for axis in report["axes"].values())
    assert report["terminal"] == "not_numerically_verified"
    assert report["cross_axis_consistency"]["success"] is False
    assert (
        "cross_axis_retained_estimates_disagree_beyond_tolerance"
        in report["scientific_failures"]
    )


def test_write_replay_and_tamper_detection(tmp_path) -> None:
    retained = write_numerical_verification(tmp_path / "multi-axis.yaml", _evidence())
    report = yaml_io.loads((tmp_path / "multi-axis.yaml").read_text(encoding="utf-8"))

    assert retained["artifact"]["size_bytes"] > 0
    assert verify_numerical_verification(report)["success"] is True

    report["terminal"] = "not_numerically_verified"
    verification = verify_numerical_verification(report)
    assert verification["success"] is False
    assert "report_replay_mismatch" in verification["errors"]


def test_source_hash_is_deterministic() -> None:
    first = certify_numerical_verification(_evidence())
    second = certify_numerical_verification(copy.deepcopy(_evidence()))
    assert first["source_sha256"] == second["source_sha256"]
