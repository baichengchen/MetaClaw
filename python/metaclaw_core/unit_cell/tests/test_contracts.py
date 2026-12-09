"""Contract tests: tiers cannot serialize as one another; approval voids on edit; no digest."""
from __future__ import annotations

import copy

import pytest

from metaclaw_core.unit_cell import contracts as c


def request(**over):
    base = {
        "schema": c.REQUEST_SCHEMA,
        "geometry": {"kind": "printed_square_patch", "kind_version": 1, "parameters": {"patch_mm": 2.0}},
        "lattice": {"pitch_x_mm": 5.0, "pitch_y_mm": 5.0},
        "material_stack": [{"name": "declared laminate", "eps_r": 3.55, "loss_tangent": 0.0027, "thickness_mm": 0.813,
                            "provenance_class": "declared"}],
        "frequency_grid": {"start_ghz": 25.2, "stop_ghz": 30.8, "points": 9},
        "incidence": [{"theta_deg": 0, "phi_deg": 0}],
        "polarization_basis": {"mode_order": ["TE", "TM"], "basis": "floquet_native"},
        "reference_planes": {"port_offset_mm": 3.6, "deembed_mm": 3.6, "reference": "scatterer_top"},
        "normalization": {"renormalize": False},
        "sweep": {"sweep_type": "Discrete"},
    }
    base.update(over)
    return base


def rungs(*established, variant="touchstone_only"):
    out = {}
    for name in c.LADDER_RUNGS:
        entry = {"established": name in established, "basis": "test"}
        if name == "native_observed" and name in established:
            entry["variant"] = variant
        out[name] = entry
    return out


def record(tier, *, established=("native_observed",), solver=True, convergence=True):
    grid = c.normalize_frequency_grid({"start_ghz": 25.2, "stop_ghz": 30.8, "points": 3})
    body = {k: v for k, v in request().items() if k not in ("schema", "sweep")}
    body.update({
        "schema": c.LABEL_RECORD_SCHEMA, "tier": tier, "frequency_grid": grid,
        "coefficients": [{"frequency_ghz": f, "terms": {"S11": [0.9, -0.1], "S22": [0.9, -0.1]}} for f in grid["values_ghz"]],
        "support_domain": {"frequency_ghz": [25.2, 30.8], "incidence": [{"theta_deg": 0, "phi_deg": 0}]},
        "qualification": {"rungs": rungs(*established)},
    })
    if solver:
        body["solver"] = {"engine": "hfss", "version": "2024.2.0", "run_id": "design-test"}
    if convergence:
        body["convergence"] = {"adaptive_frequencies_ghz": [28.0], "passes": 3, "criterion": 0.02, "final_delta_s": 0.0003,
                               "scope": "28 GHz only"}
    return body


def test_request_normalizes_and_reports_all_errors_together():
    normalized = c.validate_request(request())
    assert normalized["frequency_grid"]["values_ghz"][0] == 25.2 and len(normalized["frequency_grid"]["values_ghz"]) == 9
    assert list(normalized) == sorted(normalized)
    bad = request(lattice={"pitch_x_mm": float("nan"), "pitch_y_mm": -1}, extra="x")
    bad["material_stack"][0]["provenance_class"] = "guessed"
    with pytest.raises(c.ContractError) as info:
        c.validate_request(bad)
    message = str(info.value)
    assert "unknown keys: extra" in message and "pitch_x_mm" in message and "pitch_y_mm" in message
    assert "provenance_class" in message


def test_request_has_no_default_family_band_or_laminate():
    minimal = request()
    minimal.pop("phase_targets", None)
    normalized = c.validate_request(minimal)
    assert "phase_targets" not in normalized and "seat_budget_seconds" not in normalized and "port_policy" not in normalized


@pytest.mark.parametrize("grid", [
    {"values_ghz": [1, 2, 2]}, {"values_ghz": [3, 2]}, {"start_ghz": 2, "stop_ghz": 1, "points": 3},
    {"start_ghz": 1, "stop_ghz": 2, "points": 0}, {"values_ghz": [1], "points": 1}, {"unit": "MHz", "values_ghz": [1]},
])
def test_frequency_grid_rejections(grid):
    with pytest.raises(c.ContractError):
        c.normalize_frequency_grid(grid)


def test_native_tiers_require_identity_and_estimate_tiers_forbid_it():
    assert c.validate_label_record(record("native_not_admitted"))["tier"] == "native_not_admitted"
    with pytest.raises(c.ContractError, match="solver"):
        c.validate_label_record(record("native_not_admitted", solver=False))
    with pytest.raises(c.ContractError, match="convergence"):
        c.validate_label_record(record("native_not_admitted", convergence=False))
    with pytest.raises(c.ContractError, match="must not carry a solver identity"):
        c.validate_label_record(record("advisory_interpolation", established=()))
    estimate = record("advisory_interpolation", established=(), solver=False, convergence=False)
    assert c.validate_label_record(estimate)["tier"] == "advisory_interpolation"
    with pytest.raises(c.ContractError, match="cannot claim an established native_observed"):
        c.validate_label_record(record("advisory_interpolation", solver=False, convergence=False))


def test_display_tier_is_derived_never_set():
    assert c.display_tier(rungs("native_observed")) == "native_not_admitted"
    assert c.display_tier(rungs(*c.LADDER_RUNGS)) == "native_admitted_label"
    with pytest.raises(c.ContractError):
        c.display_tier(rungs())
    admitted = record("native_admitted_label", established=tuple(c.LADDER_RUNGS))
    assert c.validate_label_record(admitted)["tier"] == "native_admitted_label"
    lying = record("native_admitted_label", established=("native_observed",))
    with pytest.raises(c.ContractError, match="disagrees with the ladder-derived tier"):
        c.validate_label_record(lying)


def test_reserved_tiers_and_unknown_tiers_are_refused():
    for tier in c.RESERVED_TIERS:
        with pytest.raises(c.ContractError, match="reserved"):
            c.validate_label_record(record(tier, established=(), solver=False, convergence=False))
    with pytest.raises(c.ContractError, match="tier must be one of"):
        c.validate_label_record(record("native", established=()))


def test_no_tier_serializes_as_another():
    native = c.validate_label_record(record("native_not_admitted"))
    estimate = c.validate_label_record(record("advisory_interpolation", established=(), solver=False, convergence=False))
    for source, target in ((native, "advisory_interpolation"), (estimate, "native_not_admitted")):
        relabelled = dict(source, tier=target)
        with pytest.raises(c.ContractError):
            c.validate_label_record(relabelled)


def test_plan_approval_voids_on_any_field_change_without_digest():
    entries = [{"kind": "printed_square_patch", "kind_version": 1, "request_sha256": "r1", "simir_sha256": "s1"},
               {"kind": "printed_square_patch", "kind_version": 1, "request_sha256": "r2", "simir_sha256": "s2"}]
    plan = c.build_plan(entries, seat_budget_seconds=3600.0, critic_policy_version="unit-cell-critic/1")
    approval = c.approve_plan(plan, approver="owner", approved_at="2026-09-22T00:00:00+00:00")
    assert approval["authority"] == "human"
    assert not any(key.endswith("sha256") for key in approval if key != "approved_plan")
    assert c.approval_status(approval, plan)["valid"] is True
    edited = copy.deepcopy(plan)
    edited["entries"][1]["simir_sha256"] = "s3"
    status = c.approval_status(approval, edited)
    assert status["valid"] is False and status["differences"] == ["plan.entries[1].simir_sha256"]
    reordered = copy.deepcopy(plan)
    reordered["entries"].reverse()
    assert c.approval_status(approval, reordered)["valid"] is False
    budget = copy.deepcopy(plan)
    budget["seat_budget_seconds"] = 7200.0
    assert c.approval_status(approval, budget)["differences"] == ["plan.seat_budget_seconds"]


def test_plan_without_declared_budget_cannot_be_approved():
    plan = c.build_plan([], seat_budget_seconds=None, critic_policy_version="unit-cell-critic/1")
    assert plan["seat_budget_status"] == "unspecified"
    with pytest.raises(c.ContractError, match="owner decision 5"):
        c.approve_plan(plan, approver="owner", approved_at="2026-09-22T00:00:00+00:00")


def test_seat_ledger_entry_schema():
    entry = {
        "schema": c.SEAT_LEDGER_SCHEMA, "run_id": "design-x", "host_wall_seconds": 907.953, "campaign_seconds": 844.782,
        "managed_child_seconds": 554.403, "native_seconds": 542.005,
        "native_phases": {"design_validation": 0, "initial_meshing": 8, "adaptive_meshing": 80, "frequency_sweep": 339,
                          "solution_process": 427, "construction": 2.158, "other_native": 115.005},
        "host_phases": {"child_preflight": 52.2}, "license_feature_hold_seconds": "not_retained",
        "unattributed_from_retained_files": {"native": 112.847}, "basis": ["evidence/hfss-run-report.json"],
    }
    assert c.validate_seat_ledger_entry(entry)["license_feature_hold_seconds"] == "not_retained"
    with pytest.raises(c.ContractError, match="license_feature_hold_seconds"):
        c.validate_seat_ledger_entry(dict(entry, license_feature_hold_seconds="unknown"))
    with pytest.raises(c.ContractError, match="unattributed"):
        c.validate_seat_ledger_entry(dict(entry, unattributed_from_retained_files={}))


def test_llm_cannot_approve_fabrication():
    assert c.recommendation_from_source("fabricate", source="llm")["recommendation"] == "continue"
    assert c.recommendation_from_source("fabricate", source="human")["recommendation"] == "fabricate"
    assert c.recommendation_from_source("abandon", source="llm")["recommendation"] == "abandon"
    assert c.recommendation_from_source("ship it", source="llm")["recommendation"] == "continue"
