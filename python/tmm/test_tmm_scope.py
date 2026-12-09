from __future__ import annotations

from metaclaw_core.yaml_io import dumps, loads
from pathlib import Path

import pytest

from tmm import (
    CAPABILITY_SCOPE_SCHEMA,
    SUPPORTED_COMPLEX_TRACES,
    capability_scope_yaml,
    get_capability_scope,
)


def test_scope_descriptor_is_deterministic_yaml_and_defensively_copied() -> None:
    first = get_capability_scope()
    second = get_capability_scope()

    assert first == second
    assert first is not second
    first["claim"]["full_wave"] = True
    first["ports_and_traces"]["complex_traces"].append("Sxy")

    fresh = get_capability_scope()
    assert fresh["claim"]["full_wave"] is False
    assert fresh["ports_and_traces"]["complex_traces"] == list(SUPPORTED_COMPLEX_TRACES)
    assert loads(capability_scope_yaml()) == fresh
    assert capability_scope_yaml() == capability_scope_yaml()
    dumps(fresh)


def test_scope_descriptor_access_has_no_filesystem_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    before = tuple(tmp_path.iterdir())

    get_capability_scope()
    capability_scope_yaml()

    assert tuple(tmp_path.iterdir()) == before


def test_scope_descriptor_matches_the_public_trace_contract() -> None:
    scope = get_capability_scope()

    assert scope["schema"] == CAPABILITY_SCOPE_SCHEMA
    assert scope["engine"] == "tmm"
    assert scope["execution_mode"] == "reduced_order_transfer_matrix"
    assert tuple(scope["ports_and_traces"]["complex_traces"]) == SUPPORTED_COMPLEX_TRACES
    assert scope["ports_and_traces"]["semantics"] == {
        "S11": "port_1_reflection_on_returned_branch",
        "S21": "port_1_to_port_2_transmission_on_returned_branch",
        "S12": "port_2_to_port_1_transmission_on_returned_branch",
        "S22": "port_2_reflection_on_returned_branch",
    }
    assert scope["ports_and_traces"]["cross_polarization_interpretation"] is False


def test_scope_fails_closed_on_unestablished_polarization_and_angle_conventions() -> None:
    scope = get_capability_scope()
    polarization = scope["polarization"]

    assert polarization["returned_branch"] == "first_branch_constructed_from_epsilon_x"
    assert polarization["returned_branch_physical_name"] == "unknown"
    assert polarization["te_tm_mapping"] == "unknown"
    assert polarization["plane_of_incidence_mapping"] == "unknown"
    assert polarization["second_epsilon_y_branch_exposed"] is False
    assert polarization["cross_polarization_conversion"] == "not_modeled_or_exposed"
    assert polarization["incidence_angles"]["reviewed_oblique_propagation_model"] is False
    assert (
        polarization["incidence_angles"]["scientific_support_for_nonzero_angles"]
        == "not_established"
    )


def test_scope_records_exact_effective_permittivity_and_loss_conventions() -> None:
    scope = get_capability_scope()
    model = scope["constitutive_model"]

    assert model["material_endpoint_inputs"]["complex_permittivity_convention"] == (
        "e2_times_1_minus_j_loss_tangent"
    )
    assert model["material_endpoint_inputs"]["time_harmonic_phasor_convention"] == (
        "not_documented"
    )
    assert model["effective_medium_mixing"]["epsilon_x"] == "(1-f)*e1 + f*e2_complex"
    assert model["effective_medium_mixing"]["epsilon_y"] == (
        "1 / ((1-f)/e1 + f/e2_complex)"
    )
    assert model["effective_medium_mixing"]["historical_infill_factors"] == (
        "accepted_only_when_both_equal_1.0"
    )
    assert model["relative_permeability"]["value"] == 1.0
    assert model["relative_permeability"]["configurable"] is False


def test_scope_does_not_upgrade_reduced_order_results_to_full_wave_evidence() -> None:
    scope = get_capability_scope()

    assert scope["claim"]["full_wave"] is False
    assert scope["claim"]["external_solver_execution"] is False
    assert scope["claim"]["independent_full_wave_cross_validation"] == (
        "not_established_by_this_package"
    )
    assert "three_dimensional_full_wave_validation" in scope["explicit_non_capabilities"]
    assert "polarization_conversion_or_cross_polarized_s_parameters" in (
        scope["explicit_non_capabilities"]
    )
    assert "phase" in scope["accepted_but_inactive_configuration"]
    assert "phase_weight" in scope["accepted_but_inactive_configuration"]
