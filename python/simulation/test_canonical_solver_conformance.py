from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validation.canonical_solver_conformance import (  # noqa: E402
    COMMON_BOOLEANS,
    COMMON_PRIMITIVES,
    COMMON_TRANSFORMS,
    SOLVERS,
    build_common_operations_model,
    evaluate_common_operations_conformance,
)


def _core(model: dict[str, object]) -> dict[str, object]:
    result = copy.deepcopy(model)
    result["geometry"] = [
        item for item in result["geometry"] if item["id"] != "RadiationTop"
    ]
    result.pop("selections", None)
    result["boundaries"] = []
    result["monitors"] = []
    result["studies"] = []
    return result


def test_solver_models_share_an_identical_geometry_material_source_core() -> None:
    models = {solver: build_common_operations_model(solver) for solver in SOLVERS}
    assert _core(models["hfss"]) == _core(models["comsol"]) == _core(models["remcom_xfdtd"])
    with pytest.raises(ValueError, match="unsupported solver"):
        build_common_operations_model("invented")


def test_common_operations_report_passes_all_projectors_without_launch() -> None:
    report = evaluate_common_operations_conformance()
    assert report["summary"] == {
        "case_count": 3,
        "passed_count": 3,
        "passed_all": True,
        "launch_attempted": False,
        "scientific_validation": False,
    }
    assert len(report["report_sha256"]) == 64
    assert report["near_field_semantics"]["silent_equivalence_forbidden"] is True
    for case in report["cases"]:
        assert case["canonical_primitives"] == sorted(COMMON_PRIMITIVES)
        assert case["canonical_booleans"] == sorted(COMMON_BOOLEANS)
        assert case["projected_booleans"] == sorted(COMMON_BOOLEANS)
        assert case["canonical_transforms"] == sorted(COMMON_TRANSFORMS)
        assert case["projected_transforms"] == sorted(COMMON_TRANSFORMS)
        assert all(case["checks"].values())
        assert case["launch_attempted"] is False
        assert case["native_project_created"] is False


def test_report_is_deterministic() -> None:
    assert evaluate_common_operations_conformance() == evaluate_common_operations_conformance()
