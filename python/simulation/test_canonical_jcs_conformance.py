"""Cross-projector conformance tests for the shared canonical JCS binding."""

from __future__ import annotations

import copy

import pytest

from canonical_hfss_projection import (
    CanonicalHfssProjectionError,
    _jcs_serialize as hfss_jcs_json,
    canonical_v1_jcs_json,
    canonical_v1_sha256,
    canonicalize_canonical_v1,
)
from canonical_jcs import CanonicalJcsError, jcs_json, sha256_jcs
from modules.remcom_xfdtd_canonical_projection import (
    XfdtdCanonicalProjectionError,
    _canonicalize_model_for_jcs as canonicalize_for_xfdtd,
    _sha256_jcs as xfdtd_sha256_jcs,
)


UNITS = {
    "length": "mm",
    "frequency": "GHz",
    "angle": "deg",
    "time": "ns",
    "conductivity": "S/m",
    "density": "kg/m^3",
    "electricField": "V/m",
    "impedance": "ohm",
    "power": "W",
}


def _scalar(value: object) -> dict[str, object]:
    return {"representation": "scalar", "value": value, "unit": "1"}


def _fixed_hash_model() -> dict[str, object]:
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "HashVector",
        "units": copy.deepcopy(UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [
            {
                "id": "Tiny",
                "dimension": "dimensionless",
                "value": 1e-7,
                "description": "\u00c5ngstr\u00f6m \U0001f600",
            },
            {"id": "NegativeZero", "dimension": "dimensionless", "value": -0.0},
        ],
        "materials": [
            {
                "id": "UnicodeMat",
                "name": "\u00c5ngstr\u00f6m \U0001f600",
                "kind": "dielectric",
                "electromagnetic": {"relativePermittivity": _scalar(2.2)},
            }
        ],
        "geometry": [
            {
                "id": "HashBox",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [1, 1, 1],
                    "unit": "mm",
                },
                "materialId": "UnicodeMat",
            }
        ],
        "excitations": [],
        "boundaries": [],
        "monitors": [],
        "studies": [
            {
                "id": "EigenHash",
                "kind": "eigenmode_em",
                "geometryIds": ["HashBox"],
                "excitationIds": [],
                "boundaryIds": [],
                "monitorIds": [],
                "outputs": ["field_profile"],
            }
        ],
    }


def _permutation_model() -> dict[str, object]:
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "PermutationVector",
        "units": copy.deepcopy(UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [
            {"id": "Beta", "dimension": "dimensionless", "value": 2},
            {"id": "Alpha", "dimension": "dimensionless", "value": 1},
        ],
        "materials": [
            {"id": "Void", "name": "Vacuum", "kind": "vacuum"},
            {
                "id": "BodyMaterial",
                "name": "Body dielectric",
                "kind": "dielectric",
                "electromagnetic": {"relativePermittivity": _scalar(2.2)},
                "aliases": ["second", "first"],
            },
        ],
        "geometry": [
            {
                "id": "FinalBody",
                "kind": "boolean",
                "operation": "union",
                "operands": ["Right", "Left"],
                "keepOperands": False,
                "materialId": "BodyMaterial",
            },
            {
                "id": "Right",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [1, 1, 1],
                    "unit": "mm",
                },
                "materialId": "BodyMaterial",
                "constructionOnly": True,
            },
            {
                "id": "Left",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [1, 1, 1],
                    "unit": "mm",
                },
                "materialId": "BodyMaterial",
                "constructionOnly": True,
            },
        ],
        "excitations": [],
        "boundaries": [],
        "monitors": [],
        "studies": [
            {
                "id": "EigenStudy",
                "kind": "eigenmode_em",
                "geometryIds": ["FinalBody"],
                "excitationIds": [],
                "boundaryIds": [],
                "monitorIds": [],
                "outputs": ["field_profile"],
            }
        ],
    }


def _assert_all_bindings_match(model: dict[str, object]) -> tuple[str, str]:
    hfss_normalized = canonicalize_canonical_v1(model)
    xfdtd_normalized = canonicalize_for_xfdtd(model)
    assert hfss_normalized == xfdtd_normalized

    hfss_json = canonical_v1_jcs_json(model)
    hfss_digest = canonical_v1_sha256(model)
    xfdtd_json, xfdtd_digest = xfdtd_sha256_jcs(xfdtd_normalized)
    shared_json, shared_digest = sha256_jcs(hfss_normalized)

    assert hfss_json == xfdtd_json == shared_json
    assert hfss_digest == xfdtd_digest == shared_digest
    return shared_json, shared_digest


def test_fixed_typescript_hash_vector_matches_both_projectors_and_shared_jcs() -> None:
    canonical, digest = _assert_all_bindings_match(_fixed_hash_model())
    assert '"value":1e-7' in canonical
    assert '"id":"NegativeZero","value":0' in canonical
    assert "\u00c5ngstr\u00f6m \U0001f600" in canonical
    assert digest == "34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260"


def test_shared_wrappers_match_number_and_utf16_object_key_rules() -> None:
    value = {
        "\ue000": "private-use",
        "\U0001f600": "astral",
        "numbers": [-0.0, 1e-7, 1e-6, 1e20, 1e21],
        "unicode": "\u00c5ngstr\u00f6m \U0001f600",
    }
    shared_json, shared_digest = sha256_jcs(value)
    xfdtd_json, xfdtd_digest = xfdtd_sha256_jcs(value)
    assert hfss_jcs_json(value) == xfdtd_json == shared_json
    assert xfdtd_digest == shared_digest
    assert shared_json.startswith('{"numbers"')
    assert shared_json.index('"\U0001f600"') < shared_json.index('"\ue000"')
    assert '"numbers":[0,1e-7,0.000001,100000000000000000000,1e+21]' in shared_json


def test_canonical_permutations_bind_to_one_byte_sequence() -> None:
    original = _permutation_model()
    permuted = copy.deepcopy(original)
    permuted["parameters"].reverse()
    permuted["materials"].reverse()
    permuted["materials"][0]["aliases"].reverse()
    permuted["geometry"].reverse()
    for node in permuted["geometry"]:
        if node["kind"] == "boolean":
            node["operands"].reverse()

    original_json, original_digest = _assert_all_bindings_match(original)
    permuted_json, permuted_digest = _assert_all_bindings_match(permuted)
    assert permuted_json == original_json
    assert permuted_digest == original_digest


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_numbers_fail_closed_in_every_binding(invalid: float) -> None:
    with pytest.raises(CanonicalJcsError) as shared_error:
        sha256_jcs({"value": invalid})
    assert shared_error.value.issue.code == "non_json_number"

    with pytest.raises(XfdtdCanonicalProjectionError) as xfdtd_error:
        xfdtd_sha256_jcs({"value": invalid})
    assert xfdtd_error.value.issues[0]["feature"] == "canonical_number"

    model = _fixed_hash_model()
    model["parameters"][0]["value"] = invalid
    with pytest.raises(CanonicalHfssProjectionError) as hfss_error:
        canonical_v1_jcs_json(model)
    assert {issue.code for issue in hfss_error.value.issues} == {"non_json_number"}


def test_unpaired_surrogates_fail_closed_in_every_binding() -> None:
    invalid = {"value": "\ud800"}
    with pytest.raises(CanonicalJcsError) as shared_error:
        jcs_json(invalid)
    assert shared_error.value.issue.code == "invalid_unicode"

    with pytest.raises(XfdtdCanonicalProjectionError) as xfdtd_error:
        xfdtd_sha256_jcs(invalid)
    assert xfdtd_error.value.issues[0]["feature"] == "jcs_unicode"

    model = _fixed_hash_model()
    model["parameters"][0]["description"] = "\ud800"
    with pytest.raises(CanonicalHfssProjectionError) as hfss_error:
        canonical_v1_jcs_json(model)
    assert {issue.code for issue in hfss_error.value.issues} == {"invalid_unicode"}
