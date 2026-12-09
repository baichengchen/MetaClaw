"""Covering tests for the lead-applied shared patches (route registration, kind registry).

Each test skips until its patch lands, so this module is collectable now and
becomes the covering test the moment the lead applies the corresponding change
from docs/roadmap/evidence/2026-09-22/unit-cell-progress.md. No solver runs.
"""
from __future__ import annotations

import importlib

import pytest

from simulation.simir import unit_cell_builders as ucb

CREATED = "2026-09-22T00:00:00+00:00"
LAM28 = 299.792458 / 28.0
CASES = {
    ("hollow_cube_unit_cell", 2): {"frequency_ghz": 77, "edge_lambda": .5, "void_lambda": .25, "pitch_lambda": .6, "material_name": "PLA",
                                   "eps_r": 2.55, "loss_tangent": .01, "provenance_class": "declared", "port_offset_lambda": .5, "sweep_points": 9},
    ("pec_ground_anchor", 1): {"frequency_ghz": 28, "pitch_lambda": .5, "port_offset_lambda": .30, "sweep_points": 9},
    ("grounded_slab_anchor", 1): {"frequency_ghz": 28, "pitch_lambda": .5, "port_offset_lambda": .37, "thickness_mm": .813,
                                  "material_name": "declared laminate", "eps_r": 3.55, "loss_tangent": .0027, "provenance_class": "declared"},
    ("strip_grating_anchor", 1): {"frequency_ghz": 28, "pitch_lambda": .2, "strip_width_lambda": .02, "spacer_lambda": .15, "rotation_deg": 0,
                                  "port_offset_lambda": .5},
    ("printed_square_patch", 1): {"frequency_ghz": 28, "patch_mm": 2.4, "pitch_mm": LAM28 / 2, "laminate_material_name": "declared laminate",
                                  "laminate_eps_r": 3.55, "laminate_loss_tangent": .0027, "laminate_thickness_mm": .813,
                                  "laminate_provenance_class": "declared", "port_offset_lambda": .35},
}


def registry():
    module = importlib.import_module("simulation.adapters.hfss_construction.canonical_design")
    return module, getattr(module, "UNIT_CELL_KINDS", frozenset())


def test_kind_registry_accepts_every_v2_kind_and_rejects_edits():
    canonical_design, kinds = registry()
    if "printed_square_patch" not in kinds:
        pytest.skip("canonical_design.py kind-registry patch not applied yet (shared change request)")
    for (kind, version), spec in CASES.items():
        built = ucb.build(kind, version, spec, created_at=CREATED)
        assert canonical_design.validate_design(built["simir"], rebuild=True)["kind"] == kind
        edited = dict(built["simir"])
        edited["nodes"] = [dict(edited["nodes"][0], label="edited")] + list(edited["nodes"][1:])
        with pytest.raises(ValueError):
            canonical_design.validate_design(edited, rebuild=True)
    assert canonical_design.s11_source_binding("printed_square_patch", ["P1:1", "Floquet Port", "P1:2", "Floquet Port"])["native_source_order"] == ["P1:1", "P1:2"]


def test_app_registers_the_read_only_unit_cell_routes():
    runtime = importlib.import_module("app")
    rules = {rule.rule for rule in runtime.app.url_map.iter_rules()}
    if "/api/unit-cell/retained-runs" not in rules:
        pytest.skip("app.py registration patch not applied yet (shared change request)")
    assert "/api/unit-cell/retained-runs/<run_id>" in rules
    methods = {rule.rule: rule.methods for rule in runtime.app.url_map.iter_rules() if rule.rule.startswith("/api/unit-cell/")}
    assert all("POST" not in allowed for allowed in methods.values())
