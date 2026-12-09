from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest import mock


SIMULATION_ROOT = Path(__file__).resolve().parent
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

import geometry_translators as translators  # noqa: E402
from modules.simulation_outcome import outcome_contract_error  # noqa: E402


VALID_IR = [
    {"op": "domain", "physics": "rf"},
    {
        "op": "box",
        "name": "substrate",
        "center": [0.0, 0.0, 0.5],
        "size": [2.5, 2.5, 1.0],
        "material": "PLA",
        "eps_r": 2.57,
    },
    {"op": "port", "type": "floquet", "location": "top"},
    {"op": "boundary", "xy": "periodic", "z_top": "open"},
    {"op": "frequency", "center_ghz": 60.0},
    {"op": "output", "terms": ["S11"]},
]


def test_every_legacy_solver_route_is_terminal_and_non_scientific() -> None:
    for engine in ("hfss", "witwin", "openems"):
        result = translators.translate_and_simulate(VALID_IR, engine=engine)
        assert result["success"] is False
        assert result["requested_solver"] == engine
        assert result["executed_solver"] is None
        assert result["native_executed"] is False
        assert result["launch_attempted"] is False
        assert result["solver_execution_verified"] is False
        assert result["result_semantics_verified"] is False
        assert result["failure"]["category"] == "legacy_geometry_execution_disabled"
        assert result["outcome_contract"]["terminal"] is True
        assert result["outcome_contract"]["scientific_success"] is False
        assert outcome_contract_error(result) is None
        assert "no analytical substitute" in result["message"].lower()


def test_hfss_route_does_not_import_or_construct_pyaedt() -> None:
    hfss_factory = mock.Mock(name="Hfss")
    ansys_module = types.ModuleType("ansys")
    aedt_module = types.ModuleType("ansys.aedt")
    core_module = types.ModuleType("ansys.aedt.core")
    core_module.Hfss = hfss_factory
    ansys_module.aedt = aedt_module
    aedt_module.core = core_module

    with mock.patch.dict(
        sys.modules,
        {
            "ansys": ansys_module,
            "ansys.aedt": aedt_module,
            "ansys.aedt.core": core_module,
        },
    ):
        result = translators.translate_and_simulate(VALID_IR, engine="hfss")

    assert result["success"] is False
    hfss_factory.assert_not_called()


def test_unsupported_engine_and_invalid_ir_use_failure_contracts() -> None:
    unsupported = translators.translate_and_simulate(VALID_IR, engine="remcom")
    assert unsupported["failure"]["category"] == "unsupported_engine"
    assert outcome_contract_error(unsupported) is None

    invalid = translators.translate_and_simulate([], engine="hfss")
    assert invalid["failure"]["category"] == "invalid_geometry_ir"
    assert invalid["launch_attempted"] is False
    assert outcome_contract_error(invalid) is None


def test_matrix_deduplicates_engines_and_never_claims_success() -> None:
    results = translators.translate_all_engines(
        VALID_IR,
        engines=["hfss", "HFSS", "openems", "unknown"],
    )
    assert set(results) == {"hfss", "openems", "unknown"}
    assert all(result["success"] is False for result in results.values())
    assert all(result["launch_attempted"] is False for result in results.values())
