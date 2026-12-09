from __future__ import annotations

import json
from metaclaw_core import yaml_io
from types import SimpleNamespace

import pytest

from modules import engine_registry
from modules import openems_integration as openems
from modules import sionna_integration as sionna
from modules import witwin_integration as witwin


def _write_skill(tmp_path, engine: str, defaults=None) -> None:
    (tmp_path / "fixture.yaml").write_text(
        yaml_io.dumps(
            {
                "catalog_schema_version": "metaclaw.runtime-skill-profile/1.0",
                "key": "fixture",
                "engine": engine,
                "defaults": dict(defaults or {}),
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
            }
        ),
        encoding="utf-8",
    )


def test_openems_missing_dependency_never_runs_analytical_fallback(
    tmp_path, monkeypatch
) -> None:
    _write_skill(tmp_path, "openems")
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    monkeypatch.setattr(openems, "OPENEMS_AVAILABLE", False)
    monkeypatch.setattr(
        openems,
        "_analytical_reflectarray_s11",
        lambda **_kwargs: pytest.fail("analytical fallback must not run"),
    )

    result = openems.OpenEmsEngineBackend().simulate_skill(
        "fixture", {}, lambda _line: None
    )

    assert result["success"] is False
    assert result["stage"] == "model_failed"
    assert result["failure"]["category"] == "engine_unavailable"
    assert result["outcome_contract"]["status"] == "model_failed"


def test_openems_native_failure_never_runs_analytical_fallback(monkeypatch) -> None:
    native_called = False

    class FailingFdtd:
        def Run(self, *_args, **_kwargs):
            nonlocal native_called
            native_called = True
            raise RuntimeError("native failure")

    monkeypatch.setattr(openems, "OPENEMS_AVAILABLE", True)
    monkeypatch.setattr(openems, "_global_fdtd", FailingFdtd())
    monkeypatch.setattr(openems, "_global_sim_dir", None)
    monkeypatch.setattr(openems, "_global_metadata", {"mode": "openems"})
    monkeypatch.setattr(
        openems,
        "_analytical_reflectarray_s11",
        lambda **_kwargs: pytest.fail("analytical fallback must not run"),
    )

    result = openems.OpenEmsEngineBackend().solve(lambda _line: None)

    assert result["success"] is False
    assert result["failure"]["category"] == "native_solver_lifecycle_unimplemented"
    assert result["launch_attempted"] is False
    assert native_called is False


def test_openems_rejects_finite_conductor_instead_of_substituting_pec(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "fixture.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": "metaclaw.runtime-skill-profile/1.0",
                "key": "fixture",
                "engine": "openems",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
                "canonical": {
                    "unit_cell": {"width_mm": 2.5, "height_mm": 2.5},
                    "layers": [
                        {
                            "role": "dielectric",
                            "material": "substrate",
                            "eps_r": 2.55,
                            "loss_tangent": 0.0,
                            "thickness_mm": 1.0,
                        },
                        {"role": "metal", "material": "copper"},
                    ],
                    "frequency": {"center_ghz": 60.0},
                    "boundaries": {"xy": "pec"},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    monkeypatch.setattr(openems, "OPENEMS_AVAILABLE", True)

    result = openems.OpenEmsEngineBackend().model(
        "fixture", {}, lambda _line: None
    )

    assert result["success"] is False
    assert result["failure"]["category"] == "unsupported_material_semantics"
    assert "No PEC substitution" in result["error"]


def test_openems_rejects_periodic_boundary_instead_of_using_pec_walls(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "fixture.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": "metaclaw.runtime-skill-profile/1.0",
                "key": "fixture",
                "engine": "openems",
                "defaults": {"metal_material": "pec"},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
                "canonical": {
                    "unit_cell": {"width_mm": 2.5, "height_mm": 2.5},
                    "layers": [
                        {
                            "role": "dielectric",
                            "material": "substrate",
                            "eps_r": 2.55,
                            "loss_tangent": 0.0,
                            "thickness_mm": 1.0,
                        },
                        {"role": "metal", "material": "pec"},
                    ],
                    "frequency": {"center_ghz": 60.0},
                    "boundaries": {"xy": "periodic"},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    monkeypatch.setattr(openems, "OPENEMS_AVAILABLE", True)

    result = openems.OpenEmsEngineBackend().model(
        "fixture", {}, lambda _line: None
    )

    assert result["success"] is False
    assert result["failure"]["category"] == "unsupported_boundary_semantics"
    assert "No non-equivalent boundary substitution" in result["error"]


def test_sionna_missing_dependency_never_runs_analytical_fallback(
    tmp_path, monkeypatch
) -> None:
    _write_skill(tmp_path, "sionna")
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    monkeypatch.setattr(sionna, "SIONNA_AVAILABLE", False)
    monkeypatch.setattr(
        sionna,
        "_analytical_ris_channel",
        lambda **_kwargs: pytest.fail("analytical fallback must not run"),
    )

    result = sionna.SionnaEngineBackend().simulate_skill(
        "fixture", {}, lambda _line: None
    )

    assert result["success"] is False
    assert result["stage"] == "model_failed"
    assert result["failure"]["category"] == "engine_unavailable"


def test_sionna_blocks_untranslated_ris_instead_of_simulating_free_space(
    tmp_path, monkeypatch
) -> None:
    _write_skill(tmp_path, "sionna", {"ris_rows": 4, "ris_cols": 8})
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    monkeypatch.setattr(sionna, "SIONNA_AVAILABLE", True)
    backend = sionna.SionnaEngineBackend()
    monkeypatch.setattr(
        backend,
        "_model_sionna",
        lambda *_args, **_kwargs: pytest.fail("untranslated RIS must not be modeled"),
    )

    result = backend.simulate_skill("fixture", {}, lambda _line: None)

    assert result["success"] is False
    assert result["failure"]["category"] == "unsupported_geometry_semantics"
    assert "free-space TX/RX scene cannot represent" in result["error"]


def test_witwin_convenience_api_labels_tlm_as_evidence_only(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "model_unit_cell_witwin", lambda **_kwargs: {"success": True})
    monkeypatch.setattr(
        witwin,
        "run_simulation_witwin",
        lambda: {
            "success": True,
            "mode": "analytical_tlm",
            "solver_execution_verified": False,
        },
    )
    monkeypatch.setattr(
        witwin,
        "generate_report_witwin",
        lambda: {"success": True, "report_file": "estimate.csv"},
    )

    result = witwin.simulate_skill_witwin()

    assert result["success"] is False
    assert result["execution_mode"] == "analytical_tlm"
    assert result["solver_execution_verified"] is False
    assert result["result_semantics_verified"] is False
    assert result["outcome_contract"]["status"] == "evidence_only"


def test_witwin_unknown_material_never_becomes_vacuum() -> None:
    with pytest.raises(ValueError, match="Unknown Witwin material"):
        witwin._get_material("unreviewed-medium")


def test_witwin_analytical_estimate_uses_explicit_dielectric_value(monkeypatch) -> None:
    captured = {}

    def fake_estimate(**kwargs):
        captured.update(kwargs)
        return {
            "freq_ghz": [60.0],
            "s11_mag_db": [-1.0],
            "s11_phase_deg": [0.0],
        }

    monkeypatch.setattr(witwin, "WITWIN_AVAILABLE", True)
    monkeypatch.setattr(witwin, "_is_legacy_scene", lambda scene: True)
    monkeypatch.setattr(
        witwin,
        "_global_scene",
        SimpleNamespace(
            metadata={
                "frequency_ghz": 60.0,
                "substrate_eps_r": 3.14159,
                "substrate_thickness_mm": 1.0,
                "cell_width_mm": 2.5,
            }
        ),
    )
    monkeypatch.setattr(witwin, "_analytical_reflectarray_s11", fake_estimate)

    result = witwin.run_simulation_witwin()

    assert result["success"] is True
    assert result["execution_mode"] == "analytical_tlm"
    assert result["solver_execution_verified"] is False
    assert captured["substrate_er"] == pytest.approx(3.14159)
