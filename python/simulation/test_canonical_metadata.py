"""test_canonical_metadata.py — tests for canonical schema cross-physics blocks."""
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from canonical_validator import validate_canonical
from modules.skill_profiles import is_hfss_skill_profile, load_skill_profiles

SCHEMA_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Production catalog compatibility
# ---------------------------------------------------------------------------
def test_production_hfss_skills_validate_strictly():
    profiles = load_skill_profiles()
    production = {
        key: profile
        for key, profile in profiles.items()
        if is_hfss_skill_profile(profile) and profile.get("status") == "production"
    }
    assert production, "No production HFSS profiles found"
    for key, profile in production.items():
        errors = validate_canonical(profile["canonical"])
        assert errors == [], f"Production HFSS skill {key} failed: {errors}"


# ---------------------------------------------------------------------------
# New metadata blocks present and valid
# ---------------------------------------------------------------------------
def test_modality_block_validates():
    base = _minimal_rf_record()
    base["modality"] = {"primary": "mmwave", "secondary": ["wifi"]}
    errors = validate_canonical(base)
    assert errors == [], f"modality block failed: {errors}"


def test_model_stack_validates():
    base = _minimal_rf_record()
    base["model_stack"] = {
        "family": "foundation_model",
        "training_mode": "federated",
        "deployment_target": "mobile_gpu",
        "synthetic_data": True,
    }
    errors = validate_canonical(base)
    assert errors == [], f"model_stack block failed: {errors}"


def test_control_loop_validates():
    base = _minimal_rf_record()
    base["control_loop"] = {
        "closed_loop": True,
        "controller_type": "rl",
        "update_policy": "adaptive",
    }
    errors = validate_canonical(base)
    assert errors == [], f"control_loop block failed: {errors}"


def test_fabrication_validates():
    base = _minimal_rf_record()
    base["fabrication"] = {"process": "pcb", "tolerance_mm": 0.1, "fabricated": True}
    errors = validate_canonical(base)
    assert errors == [], f"fabrication block failed: {errors}"


def test_provenance_validates():
    base = _minimal_rf_record()
    base["provenance"] = {
        "paper_source": "MilliMirror_MobiCom2022.pdf",
        "extraction_model": "gemma3:27b",
        "simulation_tool": "HFSS",
        "fabricated": True,
        "measured": True,
        "measurement_files": ["millimirror_s11.s1p"],
        "sim_to_real_delta": "< 0.5 dB in S11 magnitude",
    }
    errors = validate_canonical(base)
    assert errors == [], f"provenance block failed: {errors}"


def test_digital_twin_validates():
    base = _minimal_rf_record()
    base["digital_twin"] = {
        "scene_ref": "office_10x8_60ghz",
        "scene_kind": "room",
        "surface_instance": {
            "instance_id": "ris_south_wall",
            "source_ref": "skills/rflens.yaml",
            "mount_surface": "wall",
            "mount_pos": [5.0, 0.05, 2.0],
            "mount_orientation_deg": [0.0, 0.0, 0.0],
            "rows": 16,
            "cols": 16,
        },
        "control_profile": {"mode": "passive"},
    }
    errors = validate_canonical(base)
    assert errors == [], f"digital_twin block failed: {errors}"


# ---------------------------------------------------------------------------
# Missing new blocks still valid (backward compat)
# ---------------------------------------------------------------------------
def test_record_without_new_blocks_still_validates():
    base = _minimal_rf_record()
    # No modality, model_stack, etc.
    errors = validate_canonical(base)
    assert errors == [], f"bare record failed: {errors}"


# ---------------------------------------------------------------------------
# Full cross-physics record
# ---------------------------------------------------------------------------
def test_full_cross_physics_record_validates():
    record = {
        "schema_version": "1.0.0",
        "physics_domain": "rf",
        "unit_cell": {"width_mm": 12.0, "height_mm": 12.0},
        "layers": [
            {
                "name": "ground",
                "role": "metal",
                "material": "copper",
                "thickness_mm": 0.035,
            },
            {
                "name": "substrate",
                "role": "dielectric",
                "material": "Rogers RO4003C",
                "thickness_mm": 0.508,
                "eps_r": 3.55,
                "loss_tangent": 0.0027,
            },
            {
                "name": "patch",
                "role": "metal",
                "material": "copper",
                "thickness_mm": 0.035,
            },
        ],
        "pattern": "patch",
        "pattern_params": {"patch_length_mm": 9.0, "patch_width_mm": 9.0},
        "boundaries": {"xy": "periodic", "z_min": "pec", "z_top": "open"},
        "frequency": {"center_ghz": 60.0},
        "outputs": ["S11"],
        "application_context": {
            "task_type": "health_sensing",
            "objective": "glucose monitoring",
        },
        "modality": {"primary": "mmwave", "secondary": ["sub_thz"]},
        "model_stack": {
            "family": "transformer",
            "training_mode": "test_time_adaptation",
            "deployment_target": "npu",
            "hardware_in_the_loop": True,
        },
        "control_loop": {"closed_loop": False},
        "fabrication": {"process": "pcb", "tolerance_mm": 0.05, "fabricated": True},
        "measurement": {"artifact_types": ["vna_trace"], "measured": True},
        "deployment": {"environment_type": "wearable", "mounting_surface": "body"},
        "digital_twin": {"scene_ref": "wearable_wrist_scene", "scene_kind": "body"},
        "provenance": {
            "paper_source": "wearable_glucose_SenSys2024.pdf",
            "simulation_tool": "HFSS",
            "fabricated": True,
        },
    }
    errors = validate_canonical(record)
    assert errors == [], f"full cross-physics record failed: {errors}"


# ---------------------------------------------------------------------------
# Malformed new blocks produce errors
# ---------------------------------------------------------------------------
def test_malformed_modality_produces_errors():
    base = _minimal_rf_record()
    base["modality"] = {"primary": 123}  # primary must be string
    errors = validate_canonical(base)
    assert len(errors) > 0, "Expected errors for malformed modality, got none"


def test_malformed_model_stack_produces_errors():
    base = _minimal_rf_record()
    base["model_stack"] = {"synthetic_data": "yes"}  # must be bool
    errors = validate_canonical(base)
    assert len(errors) > 0, "Expected errors for malformed model_stack, got none"


def test_malformed_fabrication_produces_errors():
    base = _minimal_rf_record()
    base["fabrication"] = {"tolerance_mm": -1.0}  # must be >= 0
    errors = validate_canonical(base)
    assert len(errors) > 0, "Expected errors for negative tolerance_mm, got none"


def test_malformed_digital_twin_surface_instance_produces_errors():
    base = _minimal_rf_record()
    base["digital_twin"] = {
        "surface_instance": {"instance_id": 42, "mount_pos": ["x", 0.0, 2.0]}
    }
    errors = validate_canonical(base)
    assert len(errors) > 0, "Expected errors for malformed surface_instance.instance_id, got none"


def test_schema_version_is_required_and_not_defaulted():
    base = _minimal_rf_record()
    del base["schema_version"]
    errors = validate_canonical(base)
    assert any("schema_version" in error for error in errors), errors


def test_physics_domain_is_required_and_not_defaulted():
    base = _minimal_rf_record()
    del base["physics_domain"]
    errors = validate_canonical(base)
    assert any("physics_domain" in error for error in errors), errors


def test_schema_validator_handles_wrong_container_types_without_crashing():
    base = _minimal_rf_record()
    base["unit_cell"] = "not-an-object"
    base["ports"] = ["not-an-object"]
    errors = validate_canonical(base)
    assert any("unit_cell" in error for error in errors), errors
    assert any("ports" in error for error in errors), errors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _minimal_rf_record():
    return {
        "schema_version": "1.0.0",
        "physics_domain": "rf",
        "unit_cell": {"width_mm": 5.0, "height_mm": 5.0},
        "layers": [
            {
                "name": "sub",
                "role": "dielectric",
                "material": "FR4",
                "thickness_mm": 1.6,
                "eps_r": 4.4,
            }
        ],
        "boundaries": {"xy": "periodic", "z_min": "pec", "z_top": "open"},
        "frequency": {"center_ghz": 5.8},
        "outputs": ["S11"],
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
