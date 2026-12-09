from __future__ import annotations

from dataclasses import replace
from metaclaw_core import yaml_io
from pathlib import Path
import sys

import pytest

import filterlib
from filterlib.catalog import (
    CATALOG_SCHEMA,
    VALIDATION_SCHEMA,
    CatalogError,
    CatalogValidationError,
    catalog_payload,
    describe_entrypoint,
    list_entrypoints,
    main,
    validate_catalog,
    validate_entrypoints,
)


def test_package_root_exposes_catalog_lazily() -> None:
    assert filterlib.list_entrypoints() == list_entrypoints()
    assert filterlib.CATALOG_SCHEMA == CATALOG_SCHEMA


def test_catalog_is_deterministic_versioned_and_yaml_serializable() -> None:
    first = catalog_payload()
    second = catalog_payload()

    assert first == second
    assert first["schema"] == CATALOG_SCHEMA
    assert first["entrypoint_count"] == len(first["entrypoints"])
    ids = [record["id"] for record in first["entrypoints"]]
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids))
    assert yaml_io.loads(yaml_io.dumps(first, sort_keys=True)) == first


def test_catalog_classifies_every_demo_module() -> None:
    package_dir = Path(__file__).resolve().parent / "filterlib"
    expected = {
        "filterlib." + ".".join(path.relative_to(package_dir).with_suffix("").parts)
        for path in package_dir.rglob("demo_*.py")
    }
    actual = {
        record.module
        for record in list_entrypoints(kind="demo")
    }

    assert actual == expected
    assert all(not record.recommended_for_new_callers for record in list_entrypoints(kind="demo"))


def test_filters_and_describe_fail_closed() -> None:
    stable = list_entrypoints(lifecycle="stable")
    assert stable
    assert all(record.lifecycle == "stable" for record in stable)

    recommended = list_entrypoints(recommended_only=True)
    assert recommended
    assert all(record.recommended_for_new_callers for record in recommended)
    assert all(record.lifecycle != "legacy" for record in recommended)

    assert describe_entrypoint("analytical.response").module == "filterlib.response"
    with pytest.raises(CatalogError, match="unknown filterlib entrypoint"):
        describe_entrypoint("missing")
    with pytest.raises(CatalogError, match="unsupported lifecycle"):
        list_entrypoints(lifecycle="planned")


def test_static_validation_finds_targets_without_importing_them() -> None:
    target_module = "filterlib.hfss_validate"
    sys.modules.pop(target_module, None)

    report = validate_catalog()

    assert report == {
        "schema": VALIDATION_SCHEMA,
        "valid": True,
        "entrypoint_count": len(list_entrypoints()),
        "module_count": len({record.module for record in list_entrypoints()}),
        "validation_mode": "static_ast_no_import_no_launch",
    }
    assert target_module not in sys.modules


def test_static_validation_reports_missing_symbol() -> None:
    records = list(list_entrypoints())
    records[0] = replace(records[0], symbol="definitely_missing")

    with pytest.raises(CatalogValidationError) as caught:
        validate_entrypoints(records)

    assert caught.value.errors == (
        "entrypoints[0] target is missing: "
        "filterlib.synthesis:definitely_missing",
    )


def test_cli_lists_describes_validates_and_rejects_unknown(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--recommended"]) == 0
    listed = yaml_io.loads(capsys.readouterr().out)
    assert listed["schema"] == CATALOG_SCHEMA
    assert all(item["recommended_for_new_callers"] for item in listed["entrypoints"])

    assert main(["--describe", "workflow.hydra_v2_seed"]) == 0
    described = yaml_io.loads(capsys.readouterr().out)
    assert described["entrypoint"]["evidence_role"] == "structural_artifact"

    assert main(["--validate"]) == 0
    validated = yaml_io.loads(capsys.readouterr().out)
    assert validated["valid"] is True

    assert main(["--describe", "unknown.entrypoint"]) == 2
    error = yaml_io.loads(capsys.readouterr().err)
    assert error["schema"] == CATALOG_SCHEMA
    assert "unknown filterlib entrypoint" in error["error"]



def test_designer_architecture_entrypoints_are_explicitly_classified() -> None:
    expected = {
        "units": {"parse_quantity"},
        "prototypes": {"butterworth_g", "chebyshev_g", "minimum_order", "lowpass_prototype_omega"},
        "networks": {"tline_abcd", "series_z_abcd", "shunt_y_abcd", "cascade", "abcd_to_s",
                     "s_to_abcd", "passivity_max_singular_value", "reciprocity_error", "group_delay_s"},
        "microstrip": {"microstrip_z0_eeff", "width_for_z0", "coupled_even_odd",
                       "open_end_extension_m", "line_attenuation"},
        "synthesis": {"synthesize"},
        "analytic": {"response"},
        "layout": {"generate", "regenerate"},
        "circuit": {"response"},
        "drc": {"check"},
        "exports": {"scene_json", "touchstone_s2p", "svg", "dxf", "gerber_copper",
                    "excellon_drill", "harp_bundle"},
        "harp_adapter": {"capabilities", "preflight", "compile_scene", "evaluate", "qualify"},
        "intent": {"interpret"},
        "planner": {"candidates"},
        "optimize": {"run"},
    }
    records = {record.id: record for record in list_entrypoints()}
    for module, symbols in expected.items():
        for symbol in symbols:
            record = records[f"designer.{module}.{symbol}"]
            assert record.module == f"filterlib.designer.{module}"
            assert record.symbol == symbol
            assert record.lifecycle == "experimental"
            assert record.claim_limit and record.summary
    for module in ("harp_adapter", "openems_adapter"):
        for symbol in ("evaluate", "qualify"):
            record = records[f"designer.{module}.{symbol}"]
            assert record.availability == "externally_gated"
            assert record.evidence_role == "solver_execution"
            assert not record.recommended_for_new_callers
    assert records["designer.circuit.response"].evidence_role == "analytical_model"
    assert records["designer.exports.harp_bundle"].evidence_role == "structural_artifact"
    demo = records["designer.demo_runs.run_demos"]
    assert demo.kind == "demo" and not demo.recommended_for_new_callers
    showcase = records["designer.demo_showcase.run_showcase"]
    assert showcase.kind == "demo" and not showcase.recommended_for_new_callers


def test_catalog_cli_validates_with_only_standard_library_dependencies() -> None:
    import os
    import subprocess

    python_root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONPATH=str(python_root))
    child = subprocess.run(
        [sys.executable, "-S", "-B", "-m", "simulation.filterlib.catalog", "--validate"],
        env=environment, capture_output=True, text=True, timeout=30,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    report = yaml_io.loads(child.stdout)
    assert report["valid"] is True
    assert report["validation_mode"] == "static_ast_no_import_no_launch"


def test_designer_target_discovery_never_imports_stage_modules(monkeypatch) -> None:
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith(("filterlib.designer", "simulation.filterlib.designer",
                            "metaclaw_solvers", "numpy", "scipy", "skrf")):
            raise AssertionError(f"catalog imported a stage or solver dependency: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert validate_catalog()["valid"] is True
