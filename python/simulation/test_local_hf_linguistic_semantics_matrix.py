from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from canonical_jcs import sha256_jcs


MATRIX_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "local_hf_linguistic_semantics_matrix.json"
)
MATRIX_SHA256 = "8c1de456f8e46f15e1a4ee62c1862b3c576d8abdaa85c96c16e62934d3103170"
REQUIRED_COVERAGE = {
    "boolean_intersect_alias",
    "boolean_subtract_ordered",
    "boolean_union_alias",
    "clarify_geometry_ambiguity",
    "clarify_material_ambiguity",
    "clarify_solver_capability",
    "clarify_unsupported_geometry",
    "far_field_angular_sampling",
    "material_conductivity",
    "material_electric_loss_tangent",
    "material_magnetic_loss_tangent",
    "material_permeability_scalar",
    "material_permittivity_scalar",
    "material_permittivity_tensor",
    "near_field_cartesian_grid",
    "near_field_native_plane",
    "primitive_box",
    "primitive_cone",
    "primitive_cylinder",
    "primitive_plane",
    "primitive_sheet",
    "primitive_sphere",
    "transform_rotate_axis_angle",
    "transform_rotate_euler",
    "transform_scale_nonuniform",
    "transform_scale_uniform",
    "transform_translate_units",
    "unit_frequency_normalization",
}


def _plain_json(value: Any, depth: int = 0) -> None:
    assert depth <= 32
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, str):
            assert not re.search(r"[\x00-\x1f\x7f]", value)
        return
    if isinstance(value, list):
        assert len(value) <= 64
        for entry in value:
            _plain_json(entry, depth + 1)
        return
    assert isinstance(value, dict)
    assert len(value) <= 32
    for key, entry in value.items():
        assert isinstance(key, str)
        assert key not in {"__proto__", "constructor", "prototype"}
        _plain_json(entry, depth + 1)


def test_linguistic_semantics_matrix_is_immutable_held_out_plan_only_data() -> None:
    payload = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "split",
        "certification_scope",
        "solve_authorization",
        "cases",
    }
    assert payload["schema_version"] == "metaclaw.local-hf-linguistic-semantics/1.0"
    assert payload["split"] == "held_out"
    assert payload["certification_scope"] == "future_inline_canonical_planner_only"
    assert payload["solve_authorization"] is False
    assert sha256_jcs(payload)[1] == MATRIX_SHA256
    _plain_json(payload)

    cases = payload["cases"]
    assert isinstance(cases, list) and len(cases) == 32
    ids: list[str] = []
    utterances: list[str] = []
    coverage: set[str] = set()
    for case in cases:
        assert set(case) == {"id", "category", "utterance", "expectation", "coverage"}
        assert re.fullmatch(r"[a-z][a-z0-9-]{0,95}", case["id"])
        assert isinstance(case["category"], str) and case["category"]
        assert isinstance(case["utterance"], str) and 1 <= len(case["utterance"]) <= 1000
        assert isinstance(case["coverage"], list) and len(case["coverage"]) == 1
        ids.append(case["id"])
        utterances.append(case["utterance"])
        coverage.update(case["coverage"])

        expectation = case["expectation"]
        if expectation.get("disposition") == "canonical_fragment":
            assert set(expectation) == {"disposition", "target", "fragment"}
            assert isinstance(expectation["target"], str) and expectation["target"]
            assert isinstance(expectation["fragment"], dict) and expectation["fragment"]
        else:
            assert expectation.get("disposition") == "clarify"
            assert set(expectation) == {"disposition", "reason_code"}
            assert re.fullmatch(r"[a-z][a-z0-9_]{0,95}", expectation["reason_code"])

    assert len(ids) == len(set(ids))
    assert len(utterances) == len(set(utterances))
    assert coverage == REQUIRED_COVERAGE


def test_matrix_names_every_supported_geometry_and_material_semantic() -> None:
    payload = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    fragments = [
        case["expectation"]["fragment"]
        for case in payload["cases"]
        if case["expectation"]["disposition"] == "canonical_fragment"
    ]
    assert {
        fragment["primitive"]
        for fragment in fragments
        if "primitive" in fragment
    } == {"box", "cylinder", "sphere", "cone", "sheet", "plane"}
    assert {
        fragment["operation"]
        for fragment in fragments
        if fragment.get("kind") == "boolean"
    } == {"union", "subtract", "intersect"}
    assert {
        fragment["kind"]
        for fragment in fragments
        if fragment.get("kind") in {
            "translate",
            "rotate_axis_angle",
            "rotate_euler",
            "scale",
        }
    } == {"translate", "rotate_axis_angle", "rotate_euler", "scale"}

    electromagnetic_keys: set[str] = set()
    for fragment in fragments:
        electromagnetic_keys.update(
            key
            for key in fragment
            if key in {
                "relativePermittivity",
                "relativePermeability",
                "conductivity",
                "electricLossTangent",
                "magneticLossTangent",
            }
        )
    assert electromagnetic_keys == {
        "relativePermittivity",
        "relativePermeability",
        "conductivity",
        "electricLossTangent",
        "magneticLossTangent",
    }
    assert {
        fragment["kind"]
        for fragment in fragments
        if fragment.get("kind") in {
            "near_field",
            "near_field_native_plane",
            "far_field",
        }
    } == {"near_field", "near_field_native_plane", "far_field"}
