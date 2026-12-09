from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest


SIMULATION_DIR = Path(__file__).resolve().parent
if str(SIMULATION_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATION_DIR))

from modules.comsol_canonical_projector import (  # noqa: E402
    COMSOL_CANONICAL_CAPABILITIES,
    COMSOL_CANONICAL_CONSTRAINTS,
    CanonicalComsolProjectionError,
    canonical_model_jcs,
    canonical_model_jcs_sha256,
    project_canonical_to_comsol,
    write_canonical_comsol_project,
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


# Retained original-protocol fixtures explicitly exercise their JCS binding.
# Fresh default gateway/projector coverage is in test_canonical_gateway.py.
from functools import partial as _original_protocol
project_canonical_to_comsol = _original_protocol(project_canonical_to_comsol, binding_format="legacy-jcs-v1")
write_canonical_comsol_project = _original_protocol(write_canonical_comsol_project, binding_format="legacy-jcs-v1")


def _hash_vector_model() -> dict[str, object]:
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
                "description": "Ångström 😀",
            },
            {"id": "NegativeZero", "dimension": "dimensionless", "value": -0.0},
        ],
        "materials": [
            {
                "id": "UnicodeMat",
                "name": "Ångström 😀",
                "kind": "dielectric",
                "electromagnetic": {
                    "relativePermittivity": {
                        "representation": "scalar",
                        "value": 2.2,
                        "unit": "1",
                    }
                },
            }
        ],
        "geometry": [
            {
                "id": "HashBox",
                "kind": "primitive",
                "definition": {"primitive": "box", "size": [1, 1, 1], "unit": "mm"},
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


def _blocked_driven_model() -> dict[str, object]:
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "BlockedComsolDriven",
        "units": copy.deepcopy(UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [
            {"id": "Freq", "dimension": "frequency", "value": 60},
            {"id": "Amp", "dimension": "electric_field", "value": 1},
        ],
        "materials": [
            {
                "id": "Vacuum",
                "name": "Vacuum",
                "kind": "vacuum",
            }
        ],
        "geometry": [
            {
                "id": "Air",
                "kind": "primitive",
                "definition": {"primitive": "box", "size": [20, 20, 20], "unit": "mm"},
                "materialId": "Vacuum",
            }
        ],
        "excitations": [
            {
                "id": "Incident",
                "kind": "plane_wave",
                "propagationDirection": [0, 0, -1],
                "polarization": [1, 0, 0],
                "amplitude": {"value": {"parameterId": "Amp"}, "unit": "V/m"},
                "phase": {"value": 0, "unit": "deg"},
            }
        ],
        "boundaries": [],
        "monitors": [
            {
                "id": "NearGrid",
                "kind": "near_field",
                "fields": ["E", "H"],
                "components": ["x", "y", "z"],
                "grid": {
                    "origin": [-1, -1, -1],
                    "spacing": [1, 1, 1],
                    "counts": [3, 3, 3],
                    "unit": "mm",
                },
                "sampling": {
                    "domain": "frequency",
                    "frequencies": {"kind": "single", "value": {"parameterId": "Freq"}, "unit": "GHz"},
                },
                "complexRepresentation": "real_imag",
            }
        ],
        "studies": [
            {
                "id": "Driven",
                "kind": "frequency_domain_em",
                "geometryIds": ["Air"],
                "excitationIds": ["Incident"],
                "boundaryIds": [],
                "monitorIds": ["NearGrid"],
                "frequencies": {"kind": "single", "value": {"parameterId": "Freq"}, "unit": "GHz"},
                "mesh": {"maxElementSize": {"value": 0.5, "unit": "mm"}},
                "outputs": ["near_field_e", "near_field_h"],
            }
        ],
    }


def _selection_driven_model(*, scope: str = "computational_domain") -> dict[str, object]:
    model = _blocked_driven_model()
    selection: dict[str, object] = {
        "id": "OuterFaces",
        "version": "1.0",
        "entityKind": "face",
        "entityDimension": 2,
        "scope": scope,
        "selector": {"kind": "all_boundary_faces"},
        "expectedCardinality": 6,
    }
    if scope == "geometry":
        selection["ownerGeometryIds"] = ["Air"]
    model["selections"] = [selection]
    model["boundaries"] = [
        {
            "id": "OpenBoundary",
            "kind": "radiation",
            "targetSelectionIds": ["OuterFaces"],
        }
    ]
    model["studies"][0]["boundaryIds"] = ["OpenBoundary"]
    return model


def test_fixed_cross_language_jcs_vector() -> None:
    model = _hash_vector_model()
    encoded = canonical_model_jcs(model)

    assert '"value":1e-7' in encoded
    assert '"id":"NegativeZero","value":0' in encoded
    assert "Ångström 😀" in encoded
    assert canonical_model_jcs_sha256(model) == (
        "34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260"
    )


def test_selection_model_matches_typescript_jcs_vector_including_fraction() -> None:
    model = _selection_driven_model(scope="geometry")
    encoded = canonical_model_jcs(model)

    assert '"maxElementSize":{"unit":"mm","value":0.5}' in encoded
    assert canonical_model_jcs_sha256(model) == (
        "2dada8ddabdf71a01804cb2d7c0179fb18ea2ae83ca617d5290cd63f88cd7040"
    )


def test_capability_profile_matches_shared_camel_case_shape_and_is_json() -> None:
    json.dumps(COMSOL_CANONICAL_CAPABILITIES, allow_nan=False)
    assert COMSOL_CANONICAL_CAPABILITIES["profileVersion"] == "1.0"
    assert COMSOL_CANONICAL_CAPABILITIES["target"] == "comsol"
    assert COMSOL_CANONICAL_CAPABILITIES["projectGeneration"] == "solver_script"
    assert set(COMSOL_CANONICAL_CAPABILITIES) == {
        "profileVersion",
        "target",
        "canonicalSchemaVersions",
        "projectGeneration",
        "lifecycle",
        "namedParameters",
        "primitives",
        "booleans",
        "keepBooleanOperands",
        "selections",
        "transforms",
        "materials",
        "excitations",
        "boundaries",
        "monitors",
        "studies",
        "outputs",
        "mesh",
    }
    assert COMSOL_CANONICAL_CAPABILITIES["boundaries"]["pmlLayers"] is False
    assert COMSOL_CANONICAL_CAPABILITIES["selections"] == {
        "versions": ["1.0"],
        "entityKinds": ["face"],
        "geometryOwners": True,
        "computationalDomain": True,
        "selectors": ["all_boundary_faces"],
        "projectCoordinateFrame": False,
        "expectedCardinality": True,
        "topologyFingerprint": False,
    }
    assert COMSOL_CANONICAL_CAPABILITIES["lifecycle"]["nativeLaunch"] == {
        "status": "unsupported",
        "evidence": [],
    }
    assert COMSOL_CANONICAL_CAPABILITIES["lifecycle"]["outputParsing"]["far_field"]["status"] == "unsupported"
    assert COMSOL_CANONICAL_CAPABILITIES["lifecycle"]["physicsSetup"]["status"] == "implemented_unverified"
    assert any(
        "RF_Module_Users_Guide_6.2" in item
        for item in COMSOL_CANONICAL_CAPABILITIES["lifecycle"]["physicsSetup"]["evidence"]
    )


def test_constraints_publish_surface_and_pml_blockers() -> None:
    json.dumps(COMSOL_CANONICAL_CONSTRAINTS, allow_nan=False)
    boundary = COMSOL_CANONICAL_CONSTRAINTS["boundaries"]
    assert boundary["status"] == "supported_subset_via_named_face_selection"
    assert boundary["pml_layers_preserved"] is False
    assert boundary["entity_dimension_readback"] == 2
    assert boundary["expected_cardinality_readback"] is True
    assert boundary["topology_fingerprint_readback"] is False
    assert "axis-extremum" in boundary["blocker"].lower()
    assert COMSOL_CANONICAL_CONSTRAINTS["native_launch_permitted"] is False


@pytest.mark.parametrize("scope", ["geometry", "computational_domain"])
def test_projection_emits_named_face_selection_with_runtime_readback_gates(
    scope: str,
    tmp_path: Path,
) -> None:
    model = _selection_driven_model(scope=scope)
    projection = project_canonical_to_comsol(
        model,
        expected_canonical_model_sha256=canonical_model_jcs_sha256(model),
    )

    selection = projection["builder_payload"]["geometry"]["selections"][0]
    assert selection["scope"] == scope
    assert selection["entity_dimension"] == 2
    assert selection["expected_cardinality"] == 6
    assert projection["id_map"]["selections"] == {"OuterFaces": "sel_OuterFaces"}
    # Projectors publish the builder input schema so the writer can perform an
    # independent validation pass; derived readback fields stay internal to the
    # normalized builder contract.
    assert projection["builder_payload"]["rf"]["boundaries"][0][
        "selection"
    ] == "sel_OuterFaces"

    generated = write_canonical_comsol_project(
        model,
        output_directory=tmp_path / scope,
    )
    source = Path(generated["artifacts"]["java_source"]["path"]).read_text(
        encoding="utf-8"
    )
    assert 'selection("sel_OuterFaces").dim() != 2' not in source
    assert "model.selection(tag).dim() != 2" in source
    assert "model.selection(tag).entities(2)" in source
    assert "Named face selection cardinality mismatch" in source
    assert "escaped its declared owner boundaries" in source
    assert "requireDisjointFaceSelections" in source
    if scope == "geometry":
        assert 'selection().create("sel_OuterFaces", "Union")' in source
        assert 'selection("sel_OuterFaces").set("entitydim", "2")' in source
        assert 'new String[] {"geom1_g_Air_bnd"}' in source
        assert "new String[] {\"geom1_g_Air_bnd\"}, true" in source
    else:
        assert 'selection().create("sel_OuterFaces")' in source
        assert 'selection("sel_OuterFaces").geom("geom1", 3, 2, new String[] {"exterior"})' in source
        assert "new String[] {\"geom1_g_Air_bnd\"}, false" in source
    assert generated["launch_attempted"] is False
    assert generated["native_project_created"] is False
    manifest = json.loads(
        Path(generated["artifacts"]["contract_manifest"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    assert manifest["selection_configuration_emitted"] is True
    assert manifest["selection_runtime_readback_emitted"] is True
    assert manifest["selection_runtime_verified"] is False
    assert manifest["selection_contracts"][0]["scope"] == scope
    assert (
        "selection_dimension_cardinality_and_ownership_require_COMSOL_runtime_readback"
        in manifest["blocked_capabilities"]
    )


def test_projection_blocks_unproven_selection_predicates_and_fingerprints() -> None:
    axis_model = _selection_driven_model(scope="geometry")
    axis_model["selections"][0]["selector"] = {
        "kind": "axis_extremum",
        "axis": "z",
        "extremum": "maximum",
        "coordinateFrame": "project",
        "tolerance": {"value": 0.001, "unit": "mm"},
    }
    with pytest.raises(CanonicalComsolProjectionError) as axis_error:
        project_canonical_to_comsol(axis_model)
    assert any(
        issue["feature"] == "selection_selector:axis_extremum"
        for issue in axis_error.value.issues
    )

    fingerprint_model = _selection_driven_model(scope="geometry")
    fingerprint_model["selections"][0]["topologyFingerprint"] = {
        "algorithm": "sha256",
        "digest": "a" * 64,
    }
    with pytest.raises(CanonicalComsolProjectionError) as fingerprint_error:
        project_canonical_to_comsol(fingerprint_model)
    assert any(
        issue["feature"] == "selection_topology_fingerprint"
        for issue in fingerprint_error.value.issues
    )


def test_projection_rejects_automatic_default_boundary_instead_of_inventing_physics() -> None:
    model = _blocked_driven_model()
    expected_hash = canonical_model_jcs_sha256(model)

    with pytest.raises(CanonicalComsolProjectionError) as captured:
        project_canonical_to_comsol(
            model,
            expected_canonical_model_sha256=expected_hash,
        )

    payload = captured.value.as_dict()
    assert payload["canonical_model_sha256"] == expected_hash
    assert payload["launch_attempted"] is False
    assert any(
        issue["feature"] == "explicit_open_boundary"
        for issue in payload["issues"]
    )


def test_projection_rejects_pml_layers_and_unverified_surface_geometry() -> None:
    pml_model = _blocked_driven_model()
    pml_model["boundaries"] = [
        {"id": "Pml", "kind": "pml", "targetGeometryIds": ["Air"], "layers": 8}
    ]
    pml_model["studies"][0]["boundaryIds"] = ["Pml"]
    with pytest.raises(CanonicalComsolProjectionError) as pml_error:
        project_canonical_to_comsol(pml_model)
    assert any(issue["feature"] == "boundary:pml_layers" for issue in pml_error.value.issues)

    surface_model = _blocked_driven_model()
    surface_model["geometry"].append(
        {
            "id": "OuterSheet",
            "kind": "primitive",
            "definition": {"primitive": "sheet", "size": [20, 20], "unit": "mm"},
        }
    )
    surface_model["boundaries"] = [
        {"id": "Radiation", "kind": "radiation", "targetGeometryIds": ["OuterSheet"]}
    ]
    surface_model["studies"][0]["geometryIds"].append("OuterSheet")
    surface_model["studies"][0]["boundaryIds"] = ["Radiation"]
    with pytest.raises(CanonicalComsolProjectionError) as surface_error:
        project_canonical_to_comsol(surface_model)
    assert any(
        issue["feature"] == "legacy_surface_target:sheet"
        for issue in surface_error.value.issues
    )


def test_projection_rejects_lossy_geometry_material_and_mesh_features() -> None:
    model = _blocked_driven_model()
    model["geometry"][0]["transforms"] = [
        {
            "kind": "rotate_euler",
            "angles": [10, 20, 30],
            "convention": "intrinsic_xyz",
            "unit": "deg",
            "basis": "project",
            "pivot": [0, 0, 0],
            "pivotUnit": "mm",
        }
    ]
    model["materials"][0]["kind"] = "dielectric"
    model["materials"][0]["density"] = {"value": 1.2, "unit": "kg/m^3"}
    model["materials"][0]["electromagnetic"] = {}
    model["materials"][0]["electromagnetic"]["relativePermittivity"] = {
        "representation": "tensor",
        "value": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "unit": "1",
    }
    model["materials"][0]["electromagnetic"]["electricLossTangent"] = {
        "representation": "scalar",
        "value": 0.001,
        "unit": "1",
    }
    model["studies"][0]["mesh"]["cellsPerWavelength"] = 12

    with pytest.raises(CanonicalComsolProjectionError) as captured:
        project_canonical_to_comsol(model)

    features = {issue["feature"] for issue in captured.value.issues}
    assert "transform:rotate_euler" in features
    assert "material:density" in features
    assert "material:relativePermittivity" in features
    assert "material:electricLossTangent" in features
    assert "mesh:cellsPerWavelength" in features


def test_projection_rejects_ports_and_near_field_representation_loss() -> None:
    model = _blocked_driven_model()
    model["excitations"] = [
        {
            "id": "Port",
            "kind": "wave_port",
            "sheetGeometryId": "Air",
            "referenceImpedance": {"value": 50, "unit": "ohm"},
            "modeCount": 1,
            "propagationDirection": [0, 0, 1],
        }
    ]
    model["studies"][0]["excitationIds"] = ["Port"]
    model["monitors"][0]["components"] = ["magnitude"]
    model["monitors"][0]["complexRepresentation"] = "magnitude_phase"

    with pytest.raises(CanonicalComsolProjectionError) as captured:
        project_canonical_to_comsol(model)

    features = {issue["feature"] for issue in captured.value.issues}
    assert "excitation:wave_port" in features
    assert "near_field_components" in features
    assert "near_field_complex_representation" in features


def test_projection_rejects_lossy_far_field_semantics_and_sampling() -> None:
    model = _blocked_driven_model()
    model["monitors"] = [
        {
            "id": "FarPattern",
            "kind": "far_field",
            "theta": {"kind": "linear", "start": 0, "stop": 180, "points": 37, "unit": "deg"},
            "phi": {"kind": "linear", "start": 0, "stop": 355, "points": 72, "unit": "deg"},
            "frequencies": {"kind": "single", "value": 59, "unit": "GHz"},
            "polarization": "rhcp",
            "quantity": "realized_gain",
            "normalization": "normalized",
        }
    ]
    model["studies"][0]["monitorIds"] = ["FarPattern"]
    model["studies"][0]["outputs"] = ["far_field"]

    with pytest.raises(CanonicalComsolProjectionError) as captured:
        project_canonical_to_comsol(model)

    features = {issue["feature"] for issue in captured.value.issues}
    assert "far_field:quantity" in features
    assert "far_field:polarization" in features
    assert "far_field:normalization" in features
    assert "far_field_frequency_sampling" in features


def test_expected_hash_mismatch_is_rejected_before_builder_generation() -> None:
    model = _blocked_driven_model()
    with pytest.raises(CanonicalComsolProjectionError) as captured:
        project_canonical_to_comsol(
            model,
            expected_canonical_model_sha256="0" * 64,
        )
    assert captured.value.issues == [
        {
            "path": "$.expected_canonical_model_sha256",
            "code": "inconsistent",
            "feature": "canonical_hash",
            "message": "does not match the selected normalized model binding",
        }
    ]


def test_write_api_is_noop_on_projection_rejection(tmp_path: Path) -> None:
    target = tmp_path / "generated"
    with pytest.raises(CanonicalComsolProjectionError):
        write_canonical_comsol_project(
            _blocked_driven_model(), output_directory=target
        )
    assert not target.exists()


def test_hash_is_stable_under_every_canonical_set_ordering() -> None:
    model = _hash_vector_model()
    shuffled = copy.deepcopy(model)
    shuffled["parameters"].reverse()
    expected = canonical_model_jcs_sha256(model)
    assert canonical_model_jcs_sha256(shuffled) == expected
