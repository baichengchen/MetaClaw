from __future__ import annotations

import math

import pytest

from validation.scattering_invariants import screen_scattering_invariants


def _request(matrix: list, **validity_overrides: object) -> dict:
    validity = {
        "linear_time_invariant": True,
        "power_wave_normalized": True,
        "reference_impedance_ohm": 50.0,
        "passive_expected": True,
        "reciprocal_expected": True,
    }
    validity.update(validity_overrides)
    return {
        "validity": validity,
        "samples": [
            {"frequency_hz": 1.0e9, "s_matrix": matrix},
            {"frequency_hz": 2.0e9, "s_matrix": matrix},
        ],
    }


def test_verified_passive_reciprocal_two_port() -> None:
    matrix = [
        [[0.1, 0.0], [0.8, 0.1]],
        [[0.8, 0.1], [0.1, 0.0]],
    ]
    report = screen_scattering_invariants(_request(matrix))
    assert report["terminal"] == "verified"
    assert report["success"] is True
    assert report["diagnostics"]["maximum_singular_value"] < 1.0
    assert report["diagnostics"]["maximum_reciprocity_relative_residual"] == 0.0
    assert report["scientific_solution_certified"] is False


def test_detects_passivity_violation_using_singular_value_not_element_magnitude() -> None:
    # Every entry is below one, but coherent combining gives sigma_max=1.2.
    matrix = [
        [[0.6, 0.0], [0.6, 0.0]],
        [[0.6, 0.0], [0.6, 0.0]],
    ]
    report = screen_scattering_invariants(_request(matrix))
    assert report["terminal"] == "violated"
    assert "passivity_contractive_condition_violated" in report["violations"]
    assert report["diagnostics"]["maximum_singular_value"] == pytest.approx(1.2)


def test_detects_reciprocity_violation_independently() -> None:
    matrix = [
        [[0.0, 0.0], [0.1, 0.0]],
        [[0.8, 0.0], [0.0, 0.0]],
    ]
    report = screen_scattering_invariants(
        _request(matrix, passive_expected=False, reciprocal_expected=True)
    )
    assert report["terminal"] == "violated"
    assert report["violations"] == ["reciprocity_symmetry_condition_violated"]


def test_nonreciprocal_device_can_request_only_passivity() -> None:
    matrix = [
        [[0.0, 0.0], [0.1, 0.0]],
        [[0.8, 0.0], [0.0, 0.0]],
    ]
    report = screen_scattering_invariants(
        _request(matrix, passive_expected=True, reciprocal_expected=False)
    )
    assert report["terminal"] == "verified"
    assert report["diagnostics"]["reciprocity_checked"] is False


def test_wrong_wave_normalization_is_outside_validity_domain() -> None:
    report = screen_scattering_invariants(
        _request([[[0.0, 0.0]]], power_wave_normalized=False)
    )
    assert report["terminal"] == "outside_validity_domain"
    assert "requires_power_wave_normalized_s_parameters" in report["scope_errors"]


def test_screen_is_lazily_exported_by_validation_package() -> None:
    from validation import screen_scattering_invariants as exported

    report = exported(_request([[[0.0, 0.0]]]))
    assert report["terminal"] == "verified"


@pytest.mark.parametrize(
    "mutation, expected_error",
    [
        ({"samples": []}, "at_least_one_scattering_sample_required"),
        (
            {
                "samples": [
                    {
                        "frequency_hz": 1.0e9,
                        "s_matrix": [[[math.nan, 0.0]]],
                    }
                ]
            },
            "samples[0].s_matrix[0][0]_must_be_finite",
        ),
    ],
)
def test_invalid_evidence_fails_closed(mutation: dict, expected_error: str) -> None:
    request = _request([[[0.0, 0.0]]])
    request.update(mutation)
    report = screen_scattering_invariants(request)
    assert report["terminal"] == "insufficient_evidence"
    assert expected_error in report["input_errors"]
