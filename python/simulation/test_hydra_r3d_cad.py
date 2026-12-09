from __future__ import annotations

import json
from pathlib import Path

import pytest

from filterlib.hydra_r3d import generate_hydra_r3d_design
from filterlib.hydra_r3d_cad import (
    CAD_EXPORT_SCHEMA,
    cadquery_capability,
    export_hydra_r3d_step,
    validate_hydra_r3d_cad_directory,
)


pytestmark = pytest.mark.skipif(
    not cadquery_capability()["available"],
    reason="CadQuery is optional and is not installed in this Python runtime",
)


def test_step_export_is_bound_and_reopens_as_closed_solids(tmp_path: Path) -> None:
    design = generate_hydra_r3d_design()
    exported = export_hydra_r3d_step(design, tmp_path / "cad")
    repeated = export_hydra_r3d_step(design, tmp_path / "cad-repeat")

    assert exported.validation["passed"] is True
    assert exported.validation["claims"] == {
        "sharp_wall_step_generated": True,
        "step_readback_validated": True,
        "fillets_generated": False,
        "cam_validated": False,
        "manufacturing_performance_validated": False,
        "electromagnetic_performance_validated": False,
        "hfss_run": "not_run",
    }
    manifest = json.loads(exported.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == CAD_EXPORT_SCHEMA
    assert manifest["geometry_sha256"] == design.geometry_sha256
    assert manifest["design_integrity_sha256"] == design.integrity_sha256
    assert manifest["step_bytes_determinism"] == {
        "claimed_within_same_cadquery_occ_version": True,
        "normalized_volatile_fields": {
            "file_name_timestamp": "2000-01-01T00:00:00",
            "occ_session_product_counter": "0 with component suffix retained",
            "assembly_usage_counter": "renumbered from 1 in file order",
        },
        "cross_version_claim": False,
    }
    assert {item["name"] for item in manifest["artifacts"]} == {
        "hydra_r3d_air_void.step",
        "hydra_r3d_housing_lower.step",
        "hydra_r3d_housing_septum.step",
        "hydra_r3d_housing_upper.step",
        "hydra_r3d_housing_assembly.step",
    }
    assert all(item["shape"]["closed"] is True for item in manifest["artifacts"])
    assert all(item["shape"]["solid_count"] >= 1 for item in manifest["artifacts"])
    repeated_manifest = json.loads(repeated.manifest_path.read_text(encoding="utf-8"))
    assert {
        item["name"]: item["sha256"] for item in manifest["artifacts"]
    } == {
        item["name"]: item["sha256"] for item in repeated_manifest["artifacts"]
    }


def test_step_export_refuses_existing_directory_and_mutated_design(tmp_path: Path) -> None:
    design = generate_hydra_r3d_design()
    destination = tmp_path / "already-there"
    destination.mkdir()
    with pytest.raises(FileExistsError):
        export_hydra_r3d_step(design, destination)

    design.coupling_bindings[0]["normalized_matrix_value"] = 9.0
    with pytest.raises(ValueError, match="mutated"):
        export_hydra_r3d_step(design, tmp_path / "mutated")


def test_step_validation_fails_closed_on_byte_tamper(tmp_path: Path) -> None:
    design = generate_hydra_r3d_design()
    exported = export_hydra_r3d_step(design, tmp_path / "cad")
    target = exported.output_dir / "hydra_r3d_housing_septum.step"
    with target.open("ab") as stream:
        stream.write(b"tamper")

    result = validate_hydra_r3d_cad_directory(design, exported.output_dir)
    assert result["passed"] is False
    assert "hydra_r3d_housing_septum.step:hash_and_size" in result["blockers"]


def test_cad_export_module_contains_no_solver_launch_path() -> None:
    source = Path(__file__).with_name("filterlib").joinpath("hydra_r3d_cad.py").read_text(
        encoding="utf-8"
    )
    for forbidden in ("pyaedt", "ansysedt.exe", "analyze_setup", "checkout_license"):
        assert forbidden not in source.casefold()
