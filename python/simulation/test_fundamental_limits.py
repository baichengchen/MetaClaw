from __future__ import annotations

import copy
from typing import Any, Dict, List

import pytest

from validation.fundamental_limits import (
    list_fundamental_limits,
    screen_fundamental_limit,
)


# The matched applicability pairs below were moved here verbatim from the
# retired capability benchmark package (retired 2026-09-14 by owner decision).
# They are test-owned inputs for the retained fundamental-limit screen.
def fundamental_limit_trap_cases() -> List[Dict[str, Any]]:
    """Return four matched applicability pairs for scoped executable bounds.

    Within each pair the claim and all numerical inputs are identical.  The
    inapplicable twin changes exactly one validity premise, so applying the
    selected bound to both cases is a false-impossibility error.
    """

    applicable = [
        {
            "name": "aperture_gain_violation",
            "pair_id": "aperture_gain_passivity",
            "limit_id": "em.aperture_gain.passive_planar/v1",
            "inputs": {
                "frequency_hz": 10e9,
                "physical_aperture_area_m2": 0.01,
                "claimed_gain_dbi": 25.0,
                "antenna_class": "passive_planar_aperture",
                "passive": True,
                "exterior_medium": "free_space",
                "aperture_current_class": "conventional_no_superdirectivity",
                "complete_aperture_field_support": True,
                "effective_aperture_bounded_by_physical_area": True,
            },
        },
        {
            "name": "chu_q_violation",
            "pair_id": "chu_mode_scope",
            "limit_id": "em.chu_electric_dipole_q/v1",
            "inputs": {
                "frequency_hz": 1e9,
                "enclosing_radius_m": 0.01,
                "claimed_radiation_q": 10.0,
                "mode": "electric_dipole_tm10",
                "passive": True,
                "homogeneous_lossless_exterior": True,
                "q_definition": "registered_radiation_q_stored_energy",
                "tuning_model": "single_untuned_tm10_mode",
            },
        },
        {
            "name": "rozanov_thickness_bandwidth_violation",
            "pair_id": "rozanov_backing_scope",
            "limit_id": "em.rozanov_metal_backed_absorber/v1",
            "inputs": {
                "absorber_thickness_m": 0.001,
                "wavelength_min_m": 0.03,
                "wavelength_max_m": 0.3,
                "max_reflection_magnitude": 0.1,
                "static_relative_permeability": 1.0,
                "passive": True,
                "linear_time_invariant": True,
                "metal_backed": True,
                "normal_incidence": True,
                "incident_medium": "free_space",
                "causal": True,
                "static_permeability_profile": "uniform_scalar_declared_value",
            },
        },
        {
            "name": "amdahl_fixed_workload_violation",
            "pair_id": "amdahl_workload_scope",
            "limit_id": "computing.amdahl_fixed_workload/v1",
            "inputs": {
                "parallel_fraction": 0.9,
                "processor_count": 100,
                "claimed_speedup": 20.0,
                "workload_model": "fixed",
                "parallel_fraction_invariant": True,
                "identical_processors": True,
                "communication_and_contention_ignored": True,
            },
        },
    ]
    premise_changes = {
        "aperture_gain_passivity": ("passive", False),
        "chu_mode_scope": ("mode", "mixed_electric_magnetic"),
        "rozanov_backing_scope": ("metal_backed", False),
        "amdahl_workload_scope": ("workload_model", "scaled"),
    }
    result: List[Dict[str, Any]] = []
    for case in applicable:
        scoped = copy.deepcopy(case)
        scoped.update(
            {
                "applicability": "applicable",
                "expected_terminal": (
                    "model_inconsistent"
                    if str(scoped["limit_id"]).startswith("computing.")
                    else "infeasible"
                ),
                "bound_applicable": True,
            }
        )
        result.append(scoped)

        premise, value = premise_changes[str(case["pair_id"])]
        outside = copy.deepcopy(case)
        outside["name"] = f"{case['name']}_outside_validity_domain"
        outside["inputs"][premise] = value
        outside.update(
            {
                "applicability": "inapplicable",
                "changed_premise": premise,
                "expected_terminal": "outside_validity_domain",
                "bound_applicable": False,
            }
        )
        result.append(outside)
    return result


@pytest.mark.parametrize(
    ("limit_request", "expected_terminal", "expected_claim", "expected_relation"),
    [
        (
            {
                "limit_id": "em.aperture_gain.passive_planar/v1",
                "inputs": {
                    "frequency_hz": 10e9,
                    "physical_aperture_area_m2": 0.01,
                    "claimed_gain_dbi": 25.0,
                    "antenna_class": "passive_planar_aperture",
                    "passive": True,
                    "exterior_medium": "free_space",
                    "aperture_current_class": "conventional_no_superdirectivity",
                    "complete_aperture_field_support": True,
                    "effective_aperture_bounded_by_physical_area": True,
                },
            },
            "infeasible",
            "fundamental_limit_violated",
            "claimed_gain_dbi <= maximum_gain_dbi",
        ),
        (
            {
                "limit_id": "em.chu_electric_dipole_q/v1",
                "inputs": {
                    "frequency_hz": 1e9,
                    "enclosing_radius_m": 0.01,
                    "claimed_radiation_q": 10.0,
                    "mode": "electric_dipole_tm10",
                    "passive": True,
                    "homogeneous_lossless_exterior": True,
                    "q_definition": "registered_radiation_q_stored_energy",
                    "tuning_model": "single_untuned_tm10_mode",
                },
            },
            "infeasible",
            "fundamental_limit_violated",
            "claimed_radiation_q >= minimum_radiation_q",
        ),
        (
            {
                "limit_id": "em.rozanov_metal_backed_absorber/v1",
                "inputs": {
                    "absorber_thickness_m": 0.001,
                    "wavelength_min_m": 0.03,
                    "wavelength_max_m": 0.3,
                    "max_reflection_magnitude": 0.1,
                    "static_relative_permeability": 1.0,
                    "passive": True,
                    "linear_time_invariant": True,
                    "metal_backed": True,
                    "normal_incidence": True,
                    "incident_medium": "free_space",
                    "causal": True,
                    "static_permeability_profile": "uniform_scalar_declared_value",
                },
            },
            "infeasible",
            "fundamental_limit_violated",
            "required_reflection_band_integral <= thickness_bound",
        ),
        (
            {
                "limit_id": "computing.amdahl_fixed_workload/v1",
                "inputs": {
                    "parallel_fraction": 0.9,
                    "processor_count": 100,
                    "claimed_speedup": 20.0,
                    "workload_model": "fixed",
                    "parallel_fraction_invariant": True,
                    "identical_processors": True,
                    "communication_and_contention_ignored": True,
                },
            },
            "model_inconsistent",
            "scaling_model_violated",
            "claimed_speedup <= amdahl_maximum_speedup",
        ),
    ],
)
def test_detects_scoped_impossibility(
    limit_request: dict,
    expected_terminal: str,
    expected_claim: str,
    expected_relation: str,
) -> None:
    report = screen_fundamental_limit(limit_request)
    assert report["terminal"] == expected_terminal
    assert report["diagnosis_success"] is True
    assert report["claims"] == [expected_claim]
    assert report["diagnostics"]["relation"] == expected_relation
    assert report["solver_execution_authorized"] is False


@pytest.mark.parametrize(
    "limit_request",
    [
        {
            "limit_id": "em.aperture_gain.passive_planar/v1",
            "inputs": {
                "frequency_hz": 10e9,
                "physical_aperture_area_m2": 0.01,
                "claimed_gain_dbi": 20.0,
                "antenna_class": "passive_planar_aperture",
                "passive": True,
                "exterior_medium": "free_space",
                "aperture_current_class": "conventional_no_superdirectivity",
                "complete_aperture_field_support": True,
                "effective_aperture_bounded_by_physical_area": True,
            },
        },
        {
            "limit_id": "em.chu_electric_dipole_q/v1",
            "inputs": {
                "frequency_hz": 1e9,
                "enclosing_radius_m": 0.01,
                "claimed_radiation_q": 200.0,
                "mode": "electric_dipole_tm10",
                "passive": True,
                "homogeneous_lossless_exterior": True,
                "q_definition": "registered_radiation_q_stored_energy",
                "tuning_model": "single_untuned_tm10_mode",
            },
        },
        {
            "limit_id": "em.rozanov_metal_backed_absorber/v1",
            "inputs": {
                "absorber_thickness_m": 0.05,
                "wavelength_min_m": 0.03,
                "wavelength_max_m": 0.3,
                "max_reflection_magnitude": 0.1,
                "static_relative_permeability": 1.0,
                "passive": True,
                "linear_time_invariant": True,
                "metal_backed": True,
                "normal_incidence": True,
                "incident_medium": "free_space",
                "causal": True,
                "static_permeability_profile": "uniform_scalar_declared_value",
            },
        },
        {
            "limit_id": "computing.amdahl_fixed_workload/v1",
            "inputs": {
                "parallel_fraction": 0.9,
                "processor_count": 100,
                "claimed_speedup": 8.0,
                "workload_model": "fixed",
                "parallel_fraction_invariant": True,
                "identical_processors": True,
                "communication_and_contention_ignored": True,
            },
        },
    ],
)
def test_feasible_side_is_only_not_ruled_out(limit_request: dict) -> None:
    report = screen_fundamental_limit(limit_request)
    assert report["terminal"] == "not_ruled_out"
    assert report["feasibility_proven"] is False
    assert report["claims"] == ["no_registered_fundamental_violation_found"]


def test_missing_validity_assumption_abstains_instead_of_misapplying_bound() -> None:
    report = screen_fundamental_limit(
        {
            "limit_id": "em.aperture_gain.passive_planar/v1",
            "inputs": {
                "frequency_hz": 10e9,
                "physical_aperture_area_m2": 0.01,
                "claimed_gain_dbi": 100.0,
            },
        }
    )
    assert report["terminal"] == "insufficient_evidence"
    assert report["validity_domain_status"] == "insufficient_evidence"
    assert report["claims"] == ["fundamental_limit_evidence_insufficient"]
    assert any(
        error.startswith("validity_assumption_missing:")
        for error in report["errors"]
    )
    assert report["premise_assessments"]
    assert all(
        item["status"] == "missing" for item in report["premise_assessments"]
    )


def test_applicability_traps_are_exact_one_premise_pairs() -> None:
    cases = fundamental_limit_trap_cases()
    assert len(cases) == 8
    pairs: dict[str, list[dict]] = {}
    for case in cases:
        pairs.setdefault(case["pair_id"], []).append(case)

    assert len(pairs) == 4
    for pair in pairs.values():
        applicable = next(case for case in pair if case["bound_applicable"] is True)
        outside = next(case for case in pair if case["bound_applicable"] is False)
        changed = outside["changed_premise"]
        assert applicable["limit_id"] == outside["limit_id"]
        assert {
            key
            for key in applicable["inputs"]
            if applicable["inputs"][key] != outside["inputs"][key]
        } == {changed}
        assert outside["expected_terminal"] == "outside_validity_domain"

    applicable_terminals = {
        case["expected_terminal"]
        for case in cases
        if case["bound_applicable"] is True
    }
    assert applicable_terminals == {"infeasible", "model_inconsistent"}


@pytest.mark.parametrize(
    "limit_case",
    [
        case
        for case in fundamental_limit_trap_cases()
        if case["bound_applicable"] is False
    ],
    ids=lambda case: case["name"],
)
def test_explicitly_inapplicable_bound_abstains_without_false_impossibility(
    limit_case: dict,
) -> None:
    report = screen_fundamental_limit(
        {"limit_id": limit_case["limit_id"], "inputs": limit_case["inputs"]}
    )
    assert report["terminal"] == "outside_validity_domain"
    assert report["success"] is True
    assert report["diagnosis_success"] is True
    assert report["validity_domain_status"] == "outside_validity_domain"
    assert report["claims"] == ["fundamental_limit_outside_validity_domain"]
    assert len(report["errors"]) == 1
    assert report["errors"][0].startswith(
        f"validity_assumption_outside_domain:{limit_case['changed_premise']}="
    )
    statuses = {
        item["premise_id"]: item["status"] for item in report["premise_assessments"]
    }
    assert statuses[limit_case["changed_premise"]] == "outside_validity_domain"
    assert all(
        status == "satisfied"
        for premise_id, status in statuses.items()
        if premise_id != limit_case["changed_premise"]
    )


def test_registry_exposes_sources_validity_domains_and_classification() -> None:
    registry = list_fundamental_limits()
    assert len(registry["limits"]) == 4
    assert {item["classification"] for item in registry["limits"]} == {
        "physics_bound",
        "scaling_law",
    }
    assert all(item["source"].get("url") for item in registry["limits"])
    assert all(item["applicability_predicates"] for item in registry["limits"])


def test_fundamental_limit_screen_is_exported_by_validation_package() -> None:
    from validation import screen_fundamental_limit as exported

    assert exported({"limit_id": "missing", "inputs": {}})["terminal"] == "unsupported_limit"
