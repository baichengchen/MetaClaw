"""M1 structural tests: v1 hollow cube byte-identical, v2 kinds rebuild-equal, critic enforced, no solver.

The v1 expectation was captured from the current tree (see
``test_unit_cell_v1_expectation.py``); serialized text comparison is a
regression check, not a hashing gate.
"""
from __future__ import annotations

import json

import pytest

from simulation.simir import unit_cell_builders as ucb
from simulation.simir.design_builders import build_hollow_cube_unit_cell
from simulation.simir.validate import validate_simir
from test_unit_cell_v1_expectation import EXPECTED_V1

CREATED = "2026-09-22T00:00:00+00:00"
LAM28 = 299.792458 / 28.0

V2_CUBE = {"frequency_ghz": 77, "edge_lambda": .5, "void_lambda": .25, "pitch_lambda": .6, "material_name": "PLA", "eps_r": 2.55,
           "loss_tangent": .01, "provenance_class": "declared", "port_offset_lambda": .5, "sweep_points": 9}
PEC = {"frequency_ghz": 28, "pitch_lambda": .5, "port_offset_lambda": .30, "sweep_points": 9}
SLAB = {"frequency_ghz": 28, "pitch_lambda": .5, "port_offset_lambda": .37, "thickness_mm": .813, "material_name": "declared laminate",
        "eps_r": 3.55, "loss_tangent": .0027, "provenance_class": "declared"}
STRIP = {"frequency_ghz": 28, "pitch_lambda": .2, "strip_width_lambda": .02, "spacer_lambda": .15, "rotation_deg": 0, "port_offset_lambda": .5}
PATCH = {"frequency_ghz": 28, "patch_mm": 2.4, "pitch_mm": LAM28 / 2, "laminate_material_name": "declared laminate", "laminate_eps_r": 3.55,
         "laminate_loss_tangent": .0027, "laminate_thickness_mm": .813, "laminate_provenance_class": "declared", "port_offset_lambda": .35}


def serialized_without_policy_identity(document):
    doc = json.loads(json.dumps(document))
    policy = doc["studies"][0]["solver_hints"]["resource_policy"]
    policy.pop("policy_sha256")
    policy.pop("policy_byte_count")
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def test_v1_hollow_cube_output_is_byte_identical_to_the_stored_expectation():
    for row in EXPECTED_V1:
        out = build_hollow_cube_unit_cell(row["request"], created_at=row["created_at"])
        assert serialized_without_policy_identity(out["simir"]) == row["serialized_without_policy_identity"]
        assert out["request_sha256"] == row["request_sha256"] and out["simir_sha256"] == row["simir_sha256"]
        assert out["geometry_ir"] == row["geometry_ir"] and out["dimensions"] == row["dimensions"]
        assert out["simir"]["studies"][0]["solver_hints"]["resource_policy"]["policy_uri"].endswith("resource-policy-v1.yaml")
        assert "unit_cell_v2" not in out["simir"]["studies"][0]["solver_hints"]
        assert "kind_version" not in out["simir"]["metadata"]["canonical_design"]


@pytest.mark.parametrize("kind,version,spec", [
    ("hollow_cube_unit_cell", 2, V2_CUBE), ("pec_ground_anchor", 1, PEC), ("grounded_slab_anchor", 1, SLAB),
    ("strip_grating_anchor", 1, STRIP), ("printed_square_patch", 1, PATCH),
])
def test_rebuild_equality_and_validity(kind, version, spec):
    first = ucb.build(kind, version, spec, created_at=CREATED)
    second = ucb.build(kind, version, dict(spec), created_at=CREATED)
    assert first["simir"] == second["simir"] and first["simir_sha256"] == second["simir_sha256"]
    assert first["request_sha256"] == second["request_sha256"]
    assert validate_simir(first["simir"]) == []
    metadata = first["simir"]["metadata"]["canonical_design"]
    assert metadata["kind"] == kind and metadata["kind_version"] == version
    hints = first["simir"]["studies"][0]["solver_hints"]["unit_cell_v2"]
    assert hints["kind_version"] == version and hints["sweep_type"] == "Discrete"
    assert first["simir"]["studies"][0]["sweeps"][0]["sweep_type"] == "Discrete"
    assert first["solver_execution_verified"] is False and first["native_registration"].startswith("blocked")
    audit = ucb.structural_audit(first["simir"])
    assert audit["passed"] is True, audit
    assert "hfss_periodic_floquet" in audit["source"]


def test_v2_cube_carries_explicit_port_policy_and_modes_calculator():
    out = ucb.build_hollow_cube_unit_cell_v2(V2_CUBE, created_at=CREATED)
    waveform = out["simir"]["excitations"][0]["waveform"]
    lam = out["dimensions"]["wavelength_mm"]
    assert waveform["port_offset"]["value"] == pytest.approx(0.5 * lam) and waveform["deembed_distance"]["value"] == pytest.approx(0.5 * lam)
    assert waveform["modes"] == 2 and waveform["renormalize"] is False
    hints = out["simir"]["studies"][0]["solver_hints"]["unit_cell_v2"]
    assert hints["modes_calculator"]["frequency_ghz"] == pytest.approx(84.7) and hints["adapt_policy"] == "single_f0"
    assert hints["port_policy"]["r2_floor_db"] is None and "not_evaluable" == out["critic"]["R2"]["verdict"]
    assert out["material_provenance_class"] == "declared"
    v1 = build_hollow_cube_unit_cell({k: v for k, v in V2_CUBE.items() if k not in ("provenance_class", "port_offset_lambda")}, created_at=CREATED)
    assert [n["geometry"] for n in v1["simir"]["nodes"]] == [n["geometry"] for n in out["simir"]["nodes"]]  # same geometry family


def test_r2_is_enforced_when_a_floor_is_declared_and_r1_r4_r7_refusals():
    with pytest.raises(ucb.BuilderRefusal, match="R2"):
        ucb.build_hollow_cube_unit_cell_v2({**V2_CUBE, "port_offset_lambda": .25, "r2_floor_db": 30.0}, created_at=CREATED)
    ok = ucb.build_hollow_cube_unit_cell_v2({**V2_CUBE, "port_offset_lambda": .5, "r2_floor_db": 30.0}, created_at=CREATED)
    assert ok["critic"]["R2"]["verdict"] == "pass" and ok["critic"]["R2"]["results"]["margin_db"] > 0
    with pytest.raises(ucb.BuilderRefusal, match="R1"):
        ucb.build_pec_ground_anchor({**PEC, "pitch_lambda": 1.2}, created_at=CREATED)
    with pytest.raises(ucb.BuilderRefusal, match="R4"):
        ucb.build_printed_square_patch({**PATCH, "laminate_thickness_mm": 1.524}, created_at=CREATED)
    with pytest.raises(ucb.BuilderRefusal, match="multi_frequency"):
        ucb.build_pec_ground_anchor({**PEC, "adapt_policy": "multi_frequency"}, created_at=CREATED)
    assert ucb.MULTI_FREQUENCY_ADAPTIVE_STATIC_CHECK["status"] == "not_established"


def test_requests_have_no_hidden_defaults_for_family_band_or_laminate():
    with pytest.raises(ucb.BuilderRefusal, match="provenance_class"):
        ucb.build_grounded_slab_anchor({k: v for k, v in SLAB.items() if k != "provenance_class"}, created_at=CREATED)
    with pytest.raises(ucb.BuilderRefusal, match="missing laminate_eps_r"):
        ucb.build_printed_square_patch({k: v for k, v in PATCH.items() if k != "laminate_eps_r"}, created_at=CREATED)
    with pytest.raises(ucb.BuilderRefusal, match="missing port_offset_lambda"):
        ucb.build_pec_ground_anchor({k: v for k, v in PEC.items() if k != "port_offset_lambda"}, created_at=CREATED)
    with pytest.raises(ucb.BuilderRefusal, match="unknown"):
        ucb.build_pec_ground_anchor({**PEC, "laminate": "RO4003C"}, created_at=CREATED)
    with pytest.raises(ucb.BuilderRefusal, match="unknown canonical unit-cell kind/version"):
        ucb.build("hollow_cube_unit_cell", 3, V2_CUBE, created_at=CREATED)


def test_anchor_specifics():
    pec = ucb.build_pec_ground_anchor(PEC, created_at=CREATED)
    assert pec["sign_error_signature_deg"] == pytest.approx([28.8, 72.0, 115.2], abs=1e-9)
    assert all(row["expected_reflection_at_ground"] == [-1.0, 0.0] for row in pec["expected"])
    assert [n["id"] for n in pec["simir"]["nodes"]] == ["ground"] and pec["simir"]["materials"] == []
    strip0 = ucb.build_strip_grating_anchor(STRIP, created_at=CREATED)
    strip90 = ucb.build_strip_grating_anchor({**STRIP, "rotation_deg": 90}, created_at=CREATED)
    s0 = next(n for n in strip0["simir"]["nodes"] if n["id"] == "strip")["geometry"]["parameters"]["size"]
    s90 = next(n for n in strip90["simir"]["nodes"] if n["id"] == "strip")["geometry"]["parameters"]["size"]
    assert s0 == list(reversed(s90)) and strip0["strip_axis"] == "y" and strip90["strip_axis"] == "x"
    with pytest.raises(ucb.BuilderRefusal, match="rotation_deg"):
        ucb.build_strip_grating_anchor({**STRIP, "rotation_deg": 45}, created_at=CREATED)
    patch = ucb.build_printed_square_patch(PATCH, created_at=CREATED)
    ids = [n["id"] for n in patch["simir"]["nodes"]]
    assert ids == ["laminate", "patch", "ground"]
    assert patch["critic"]["R4"]["verdict"] == "pass" and patch["dimensions"]["patch_mm"] == 2.4


def test_structural_audit_reports_missing_obligations():
    out = ucb.build_pec_ground_anchor(PEC, created_at=CREATED)
    broken = json.loads(json.dumps(out["simir"]))
    broken["excitations"] = []
    audit = ucb.structural_audit(broken)
    assert audit["passed"] is False and "floquet_planes" in audit["missing"] and "mode_roster" in audit["missing"]
