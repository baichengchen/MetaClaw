from __future__ import annotations

import copy
import hashlib
import json  # Original fixture evidence only.
from metaclaw_core.yaml_io import loads as yaml_loads
from metaclaw_core import yaml_io
import sys
from pathlib import Path

import pytest


SIMULATION_DIR = Path(__file__).resolve().parent
if str(SIMULATION_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATION_DIR))

from modules.remcom_xfdtd_canonical_projection import (  # noqa: E402
    REMCOM_XFDTD_CANONICAL_CAPABILITIES,
    REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS,
    X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION,
    X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION,
    XfdtdCanonicalProjectionError,
    _canonicalize_model_for_jcs,
    _sha256_jcs,
    project_canonical_simulation_to_xfdtd,
)
from modules.remcom_xfdtd_project_builder import (  # noqa: E402
    X_FDTD_PROJECT_SCHEMA_VERSION,
    normalize_xfdtd_project_payload,
    write_xfdtd_project_macro,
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
project_canonical_simulation_to_xfdtd = _original_protocol(project_canonical_simulation_to_xfdtd, binding_format="legacy-jcs-v1")


def _settings() -> dict[str, object]:
    return {
        "schemaVersion": X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION,
        "grid": {
            "targetCellSize": {"value": [0.2, 0.2, 0.1], "unit": "mm"},
            "minimumCellRatio": [0.1, 0.1, 0.1],
            "padding": {
                "lower": [2, 2, 2],
                "upper": [2, 2, 2],
                "unit": "mm",
                "includeUnmeshedObjects": True,
                "includeCircuitComponents": False,
            },
            "maximumStepFactor": 1.4,
            "maximumCells": 20_000_000,
        },
        "outerBoundary": {
            "absorptionType": "pml",
            "pmlLayers": 8,
            "faces": {
                "xLower": "absorbing",
                "xUpper": "absorbing",
                "yLower": "absorbing",
                "yUpper": "absorbing",
                "zLower": "absorbing",
                "zUpper": "absorbing",
            },
        },
        "termination": {
            "convergenceThresholdDb": -40,
            "maximumTime": {"value": 20, "unit": "ns"},
        },
    }


def _model() -> dict[str, object]:
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "XfdtdFarFieldCase",
        "units": copy.deepcopy(UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [
            {"id": "Turn", "dimension": "angle", "value": 15},
            {"id": "Length", "dimension": "length", "value": 12},
            {"id": "Er", "dimension": "dimensionless", "value": 2.57},
        ],
        "materials": [
            {
                "id": "Void",
                "name": "Vacuum",
                "kind": "vacuum",
            },
            {
                "id": "BodyMaterial",
                "name": "Reviewed dielectric",
                "kind": "dielectric",
                "electromagnetic": {
                    "relativePermittivity": {
                        "representation": "scalar",
                        "value": {"parameterId": "Er"},
                        "unit": "1",
                    },
                    "relativePermeability": {
                        "representation": "scalar",
                        "value": 1,
                        "unit": "1",
                    },
                    "conductivity": {
                        "representation": "scalar",
                        "value": 0,
                        "unit": "S/m",
                    },
                },
                "density": {"value": 2200, "unit": "kg/m^3"},
                "aliases": ["substrate", "reviewed body"],
            },
        ],
        "geometry": [
            {
                "id": "Body",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [{"parameterId": "Length"}, 8, 2],
                    "unit": "mm",
                },
                "materialId": "BodyMaterial",
                "constructionOnly": True,
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [1, 2, 0],
                        "unit": "mm",
                        "basis": "project",
                    },
                    {
                        "kind": "rotate_axis_angle",
                        "axis": [0, 0, 1],
                        "angle": {"parameterId": "Turn"},
                        "unit": "deg",
                        "basis": "project",
                        "pivot": [0, 0, 0],
                        "pivotUnit": "mm",
                    },
                    {
                        "kind": "scale",
                        "factors": [1.1, 1, 1],
                        "basis": "project",
                        "pivot": [0, 0, 0],
                        "pivotUnit": "mm",
                    },
                ],
            },
            {
                "id": "Bore",
                "kind": "primitive",
                "definition": {
                    "primitive": "cylinder",
                    "radius": 1,
                    "height": 4,
                    "axis": "z",
                    "unit": "mm",
                },
                "materialId": "Void",
                "constructionOnly": True,
            },
            {
                "id": "FinalBody",
                "kind": "boolean",
                "operation": "subtract",
                "operands": ["Body", "Bore"],
                "keepOperands": False,
                "materialId": "BodyMaterial",
            },
        ],
        "excitations": [
            {
                "id": "IncidentWave",
                "kind": "plane_wave",
                "propagationDirection": [0, 0, -1],
                "polarization": [1, 0, 0],
                "amplitude": {"value": 1, "unit": "V/m"},
                "phase": {"value": 0, "unit": "deg"},
            }
        ],
        "boundaries": [],
        "monitors": [
            {
                "id": "FarPattern",
                "kind": "far_field",
                "theta": {
                    "kind": "linear",
                    "start": 0,
                    "stop": 180,
                    "points": 19,
                    "unit": "deg",
                },
                "phi": {
                    "kind": "linear",
                    "start": 0,
                    "stop": 350,
                    "points": 36,
                    "unit": "deg",
                },
                "frequencies": {"kind": "single", "value": 60, "unit": "GHz"},
                "polarization": "total",
                "quantity": "electric_field",
                "normalization": "absolute",
            }
        ],
        "studies": [
            {
                "id": "FarFieldStudy",
                "kind": "frequency_domain_em",
                "geometryIds": ["FinalBody"],
                "excitationIds": ["IncidentWave"],
                "boundaryIds": [],
                "monitorIds": ["FarPattern"],
                "frequencies": {"kind": "single", "value": 60, "unit": "GHz"},
                "outputs": ["far_field"],
            }
        ],
    }


def _near_field_model() -> dict[str, object]:
    model = _model()
    model["id"] = "XfdtdNativeNearFieldCase"
    model["monitors"] = [
        {
            "id": "NativePlane",
            "kind": "near_field_native_plane",
            "fields": ["H", "E"],
            "position": [0, {"parameterId": "Length"}, 1.5],
            "normal": [0, 1, 0],
            "unit": "mm",
            "coordinateFrame": "project",
            "samplingGrid": "solver_native",
            "sampling": {
                "domain": "frequency",
                "frequencies": {"kind": "single", "value": 60, "unit": "GHz"},
            },
        }
    ]
    study = model["studies"][0]
    study["id"] = "NearFieldStudy"
    study["monitorIds"] = ["NativePlane"]
    study["outputs"] = ["near_field_h", "near_field_e"]
    return model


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


def test_capability_profile_matches_typescript_shape_and_does_not_overclaim() -> None:
    profile = REMCOM_XFDTD_CANONICAL_CAPABILITIES
    assert profile["profileVersion"] == "1.0"
    assert profile["target"] == "remcom_xfdtd"
    assert profile["canonicalSchemaVersions"] == ["1.0"]
    assert profile["projectGeneration"] == "solver_script"
    assert profile["boundaries"]["kinds"] == []
    assert profile["monitors"]["nearField"]["cartesianGrid"] is False
    assert profile["monitors"]["nearField"]["nativePlaneGrid"] is True
    assert profile["monitors"]["nearField"]["enabled"] is True
    assert profile["monitors"]["nearField"]["fields"] == ["E", "H"]
    assert profile["outputs"] == ["near_field_e", "near_field_h", "far_field"]
    assert profile["monitors"]["farField"]["quantities"] == ["electric_field"]
    lifecycle = profile["lifecycle"]
    assert lifecycle["deterministicSource"]["status"] == "implemented_unverified"
    assert lifecycle["physicsSetup"]["status"] == "implemented_unverified"
    for stage in (
        "nativeProjectMaterialization",
        "solverInputGeneration",
        "nativeLaunch",
        "scientificValidation",
    ):
        assert lifecycle[stage] == {"status": "unsupported", "evidence": []}
    assert lifecycle["outputParsing"]["near_field_e"]["status"] == "unsupported"
    assert lifecycle["outputParsing"]["near_field_h"]["status"] == "unsupported"
    assert lifecycle["outputParsing"]["far_field"]["status"] == "unsupported"
    json.dumps(profile, allow_nan=False)
    constraints = REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS
    assert constraints["artifactCeiling"] == "deterministic_source"
    assert constraints["requiresExplicitProjectionSettings"] is True
    assert constraints["crossLanguageBinding"]["consolidation"] == (
        "python/simulation/canonical_jcs.py"
    )
    assert constraints["nearField"]["supported"] is True
    assert constraints["nearField"]["canonicalKind"] == "near_field_native_plane"
    assert constraints["nearField"]["samplingGrid"] == "solver_native"
    assert constraints["nearField"]["frequencySampling"] == (
        "single_and_identical_to_study"
    )
    assert constraints["nearField"]["legacyCartesianNearField"]["supported"] is False
    assert constraints["nearField"]["resultParser"] is False
    assert constraints["sideEffects"] == {
        "filesystemWrite": False,
        "macroExecution": False,
        "nativeProjectCreation": False,
        "solverInputGeneration": False,
        "solverLaunch": False,
    }
    json.dumps(constraints, allow_nan=False)


def test_uses_the_typescript_rfc8785_fixed_hash_vector() -> None:
    canonical = _canonicalize_model_for_jcs(_hash_vector_model())
    serialized, digest = _sha256_jcs(canonical)
    assert '"value":1e-7' in serialized
    assert '"id":"NegativeZero","value":0' in serialized
    assert "Ångström 😀" in serialized
    assert digest == "34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260"


def test_native_plane_hash_matches_the_typescript_canonicalizer_vector() -> None:
    canonical = _canonicalize_model_for_jcs(_near_field_model())
    _serialized, digest = _sha256_jcs(canonical)
    assert digest == "1231715a9072a1fa521dcea787cef73b8c577b666b2259006c9aaea633aef4e3"


def test_jcs_number_format_matches_ecmascript_boundaries() -> None:
    serialized, _ = _sha256_jcs(
        [
            333333333.33333329,
            1e30,
            4.50,
            2e-3,
            1e-27,
            1e-6,
            1e-7,
            1e20,
            1e21,
            -0.0,
        ]
    )
    assert serialized == (
        "[333333333.3333333,1e+30,4.5,0.002,1e-27,0.000001,"
        "1e-7,100000000000000000000,1e+21,0]"
    )


def test_projects_exact_supported_subset_and_binds_every_input() -> None:
    first = project_canonical_simulation_to_xfdtd(_model(), _settings())
    metadata = first["metadata"]
    payload = first["builderPayload"]

    assert first["schemaVersion"] == X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION
    assert first["target"] == "remcom_xfdtd"
    assert payload["schema_version"] == X_FDTD_PROJECT_SCHEMA_VERSION
    assert payload["sources"][0] == {
        "id": "IncidentWave",
        "label": "IncidentWave",
        "kind": "plane_wave",
        "waveform": {"kind": "sinusoid", "frequency": "60 GHz", "phase": "0 deg"},
        "incident_theta": "0 deg",
        "incident_phi": "0 deg",
        "polarization": "theta",
        "amplitude": "1",
    }
    assert payload["monitors"][0]["data"] == "raw_far_zone_fields"
    assert payload["monitors"][0]["theta"]["step"] == "((180 deg) - (0 deg)) / 18"
    assert payload["geometry"]["outputs"] == ["FinalBody"]
    assert [material["id"] for material in payload["materials"]] == ["BodyMaterial"]
    assert metadata["exact"] is True
    assert metadata["artifactStage"] == "deterministic_source"
    assert metadata["claims"] == {
        "macroSourceEmittable": True,
        "macroExecuted": False,
        "nativeProjectCreated": False,
        "physicsReadBack": False,
        "solverInputCreated": False,
        "solverLaunched": False,
        "resultParsed": False,
        "scientificallyValidated": False,
    }
    assert len(metadata["canonicalModelSha256"]) == 64
    assert len(metadata["projectionSettingsSha256"]) == 64
    assert len(metadata["capabilityProfileSha256"]) == 64
    assert len(metadata["projectionConstraintsSha256"]) == 64
    assert len(metadata["builderPayloadSha256"]) == 64
    assert len(metadata["bindingSha256"]) == 64
    assert (
        metadata["binding"]["builderPayloadSha256"] == metadata["builderPayloadSha256"]
    )
    assert (
        normalize_xfdtd_project_payload(payload, legacy_read_only=True).payload_sha256
        == metadata["builderPayloadSha256"]
    )
    expected_binding = hashlib.sha256(
        _sha256_jcs(metadata["binding"])[0].encode("utf-8")
    ).hexdigest()
    assert metadata["bindingSha256"] == expected_binding
    json.dumps(first, ensure_ascii=False, allow_nan=False)


def test_projects_exact_native_grid_near_field_plane_to_reviewed_builder_contract() -> None:
    projection = project_canonical_simulation_to_xfdtd(
        _near_field_model(), _settings()
    )
    payload = projection["builderPayload"]
    assert payload["monitors"] == [
        {
            "id": "NativePlane",
            "label": "NativePlane",
            "kind": "near_field_plane",
            "domain": "frequency",
            "sampling_grid": "native_fdtd",
            "quantities": ["electric_field", "magnetic_field"],
            "position": ["0 mm", "Length", "1.5 mm"],
            "normal": [0.0, 1.0, 0.0],
        }
    ]
    contract = normalize_xfdtd_project_payload(payload)
    assert contract.requested_domains == ("near-field",)
    assert projection["metadata"]["exact"] is True
    assert "proprietary_near_field_result_not_parsed" in projection["metadata"][
        "blockingReasons"
    ]
    assert "proprietary_far_field_result_not_parsed" not in projection["metadata"][
        "blockingReasons"
    ]
    assert projection["metadata"]["claims"]["macroSourceEmittable"] is True
    assert projection["metadata"]["claims"]["macroExecuted"] is False
    assert projection["metadata"]["claims"]["nativeProjectCreated"] is False
    assert projection["metadata"]["claims"]["solverInputCreated"] is False
    assert projection["metadata"]["claims"]["solverLaunched"] is False
    assert projection["metadata"]["claims"]["resultParsed"] is False


def test_native_grid_near_field_macro_is_inert_and_configures_only_reviewed_e_h_plane(
    tmp_path: Path,
) -> None:
    projection = project_canonical_simulation_to_xfdtd(
        _near_field_model(), _settings()
    )
    final_project = tmp_path / "native" / "near-field.xf"
    macro, manifest, contract, paths = write_xfdtd_project_macro(
        projection["builderPayload"],
        output_directory=tmp_path / "artifacts",
        final_project_path=final_project,
    )
    source = macro.read_text(encoding="utf-8")
    assert "new SurfaceSensorDataDefinition()" in source
    assert ".setCollectSteadyEFieldsVsFreqOfInterest(true);" in source
    assert ".setCollectSteadyHFieldsVsFreqOfInterest(true);" in source
    assert "new PlaneSurfaceGeometry()" in source
    assert "new CoordinateSystemPosition(\"0 mm\", \"Length\", \"1.5 mm\")" in source
    assert "new CoordinateSystemDirection(0, 1, 0)" in source
    assert contract.requested_domains == ("near-field",)
    assert manifest.is_file()
    assert not paths["final_project"].exists()
    assert not paths["staging_project"].exists()


def test_returned_payload_writes_only_inert_builder_artifacts(tmp_path: Path) -> None:
    from metaclaw_core.canonical_yaml import CANONICAL_MODEL_BINDING
    projection = project_canonical_simulation_to_xfdtd(
        _model(), _settings(), binding_format=CANONICAL_MODEL_BINDING)
    final_project = tmp_path / "native" / "case.xf"
    macro, manifest, contract, paths = write_xfdtd_project_macro(
        projection["builderPayload"],
        output_directory=tmp_path / "artifacts",
        final_project_path=final_project,
    )
    assert macro.is_file()
    assert manifest.is_file()
    assert contract.payload_sha256 == projection["metadata"]["builderPayloadSha256"]
    assert paths["final_project"] == final_project.resolve(strict=False)
    assert not paths["final_project"].exists()
    assert not paths["staging_project"].exists()
    manifest_payload = yaml_loads(manifest.read_text(encoding="utf-8"))
    assert manifest_payload["execution_state"] == "not_attempted"
    assert manifest_payload["launch_permitted"] is False
    assert manifest_payload["native_project_created"] is False
    assert manifest_payload["solver_input_created"] is False


def test_projection_is_invariant_to_canonical_collection_order() -> None:
    original = _model()
    shuffled = copy.deepcopy(original)
    shuffled["parameters"].reverse()
    shuffled["materials"].reverse()
    shuffled["geometry"].reverse()
    left = project_canonical_simulation_to_xfdtd(original, _settings())
    right = project_canonical_simulation_to_xfdtd(shuffled, _settings())
    assert left == right


def test_projects_every_advertised_geometry_primitive_boolean_and_transform() -> None:
    model = _model()
    body = model["geometry"][0]
    bore = model["geometry"][1]
    model["geometry"] = [
        body,
        bore,
        {
            "id": "Joined",
            "kind": "boolean",
            "operation": "union",
            "operands": ["Body", "Bore"],
            "keepOperands": False,
            "materialId": "BodyMaterial",
            "constructionOnly": True,
        },
        {
            "id": "Ball",
            "kind": "primitive",
            "definition": {"primitive": "sphere", "radius": 2, "unit": "mm"},
            "materialId": "BodyMaterial",
            "constructionOnly": True,
        },
        {
            "id": "Cut",
            "kind": "boolean",
            "operation": "subtract",
            "operands": ["Joined", "Ball"],
            "keepOperands": False,
            "materialId": "BodyMaterial",
            "constructionOnly": True,
        },
        {
            "id": "Taper",
            "kind": "primitive",
            "definition": {
                "primitive": "cone",
                "bottomRadius": 2,
                "topRadius": 0,
                "height": 6,
                "axis": "z",
                "unit": "mm",
            },
            "materialId": "BodyMaterial",
            "constructionOnly": True,
        },
        {
            "id": "FinalBody",
            "kind": "boolean",
            "operation": "intersect",
            "operands": ["Cut", "Taper"],
            "keepOperands": False,
            "materialId": "BodyMaterial",
        },
        {
            "id": "ReviewSheet",
            "kind": "primitive",
            "definition": {"primitive": "sheet", "size": [2, 3], "unit": "mm"},
            "materialId": "BodyMaterial",
            "constructionOnly": True,
        },
    ]
    payload = project_canonical_simulation_to_xfdtd(model, _settings())[
        "builderPayload"
    ]
    kinds = {node["kind"] for node in payload["geometry"]["nodes"]}
    assert {
        "box",
        "cylinder",
        "sphere",
        "cone",
        "sheet",
        "union",
        "subtract",
        "intersect",
        "translate",
        "rotate",
        "scale",
    } <= kinds
    assert payload["geometry"]["outputs"] == ["FinalBody"]
    normalize_xfdtd_project_payload(payload)


def test_projects_every_advertised_material_kind_without_scalarization() -> None:
    model = _model()
    model["materials"] = [
        {"id": "Vac", "name": "Vacuum", "kind": "vacuum"},
        {
            "id": "Diel",
            "name": "Dielectric",
            "kind": "dielectric",
            "electromagnetic": {
                "relativePermittivity": {
                    "representation": "scalar",
                    "value": 2.2,
                    "unit": "1",
                },
                "relativePermeability": {
                    "representation": "scalar",
                    "value": 1.1,
                    "unit": "1",
                },
            },
            "density": {"value": 1200, "unit": "kg/m^3"},
        },
        {
            "id": "Cond",
            "name": "Conductor",
            "kind": "conductor",
            "electromagnetic": {
                "relativePermittivity": {
                    "representation": "scalar",
                    "value": 1,
                    "unit": "1",
                },
                "conductivity": {
                    "representation": "scalar",
                    "value": 5.8e7,
                    "unit": "S/m",
                },
            },
        },
        {
            "id": "Pec",
            "name": "PEC",
            "kind": "perfect_electric_conductor",
        },
    ]
    model["geometry"] = [
        {
            "id": "VacuumBox",
            "kind": "primitive",
            "definition": {"primitive": "box", "size": [1, 1, 1], "unit": "mm"},
            "materialId": "Vac",
        },
        {
            "id": "DielectricBall",
            "kind": "primitive",
            "definition": {"primitive": "sphere", "radius": 1, "unit": "mm"},
            "materialId": "Diel",
        },
        {
            "id": "ConductorRod",
            "kind": "primitive",
            "definition": {
                "primitive": "cylinder",
                "radius": 0.5,
                "height": 2,
                "axis": "z",
                "unit": "mm",
            },
            "materialId": "Cond",
        },
        {
            "id": "PecSheet",
            "kind": "primitive",
            "definition": {"primitive": "sheet", "size": [1, 1], "unit": "mm"},
            "materialId": "Pec",
        },
    ]
    model["studies"][0]["geometryIds"] = [
        "VacuumBox",
        "DielectricBall",
        "ConductorRod",
        "PecSheet",
    ]
    payload = project_canonical_simulation_to_xfdtd(model, _settings())[
        "builderPayload"
    ]
    materials = {material["id"]: material for material in payload["materials"]}
    assert set(materials) == {"Vac", "Diel", "Cond", "Pec"}
    assert materials["Diel"]["relative_permittivity"] == "2.2"
    assert materials["Diel"]["relative_permeability"] == "1.1"
    assert materials["Diel"]["density"] == "1200 kg/m^3"
    assert materials["Cond"]["electric_conductivity"] == "58000000 S/m"
    normalize_xfdtd_project_payload(payload)


def test_maps_pure_phi_polarization_and_sign_into_phase_exactly() -> None:
    model = _model()
    model["excitations"][0]["propagationDirection"] = [-1, 0, 0]
    model["excitations"][0]["polarization"] = [0, -1, 0]
    model["excitations"][0]["phase"] = {"value": 25, "unit": "deg"}
    source = project_canonical_simulation_to_xfdtd(model, _settings())[
        "builderPayload"
    ]["sources"][0]
    assert source["incident_theta"] == "90 deg"
    assert source["incident_phi"] == "0 deg"
    assert source["polarization"] == "phi"
    assert source["waveform"]["phase"] == "(25 deg) + 180 deg"


def test_rejects_hash_mismatch_before_projection() -> None:
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(
            _model(),
            _settings(),
            expected_canonical_model_sha256="0" * 64,
        )
    assert exc_info.value.issues[0]["feature"] == "canonical_hash_mismatch"


@pytest.mark.parametrize(
    ("mutator", "feature"),
    [
        (
            lambda model: model["geometry"][0]["transforms"].append(
                {
                    "kind": "rotate_euler",
                    "angles": [10, 20, 30],
                    "convention": "intrinsic_xyz",
                    "unit": "deg",
                    "basis": "project",
                    "pivot": [0, 0, 0],
                    "pivotUnit": "mm",
                }
            ),
            "euler:intrinsic_xyz",
        ),
        (
            lambda model: model["geometry"][0]["transforms"][2].update(
                {"factors": [-1, 1, 1]}
            ),
            "negative_scale",
        ),
        (
            lambda model: model["geometry"][2].update({"keepOperands": True}),
            "boolean:keep_operands",
        ),
        (
            lambda model: model["materials"][1]["electromagnetic"].update(
                {
                    "electricLossTangent": {
                        "representation": "scalar",
                        "value": 0.001,
                        "unit": "1",
                    }
                }
            ),
            "material:electricLossTangent",
        ),
        (
            lambda model: model["materials"][1]["electromagnetic"].update(
                {
                    "relativePermittivity": {
                        "representation": "tensor",
                        "value": [[2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5]],
                        "unit": "1",
                    }
                }
            ),
            "material:relativePermittivity:tensor",
        ),
        (
            lambda model: model["studies"][0].update(
                {"mesh": {"cellsPerWavelength": 20}}
            ),
            "canonical_mesh",
        ),
        (
            lambda model: model["parameters"][0].update(
                {"minimum": -180, "maximum": 180}
            ),
            "parameter_bounds_not_native",
        ),
        (
            lambda model: model["monitors"][0].update({"quantity": "realized_gain"}),
            "monitor:far_field_quantity_realized_gain",
        ),
    ],
)
def test_rejects_lossy_geometry_material_mesh_and_far_field_semantics(
    mutator: object, feature: str
) -> None:
    model = _model()
    mutator(model)  # type: ignore[operator]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(model, _settings())
    assert exc_info.value.issues[0]["feature"] == feature
    assert exc_info.value.issues[0]["code"] in {"unsupported", "lossy"}


def test_rejects_canonical_near_field_instead_of_mapping_to_native_grid() -> None:
    model = _model()
    model["monitors"] = [
        {
            "id": "NearGrid",
            "kind": "near_field",
            "fields": ["E", "H"],
            "components": ["x", "y", "z"],
            "grid": {
                "origin": [-1, -1, 1],
                "spacing": [0.1, 0.1, 0.1],
                "counts": [21, 21, 1],
                "unit": "mm",
            },
            "sampling": {
                "domain": "frequency",
                "frequencies": {"kind": "single", "value": 60, "unit": "GHz"},
            },
            "complexRepresentation": "real_imag",
        }
    ]
    model["studies"][0]["monitorIds"] = ["NearGrid"]
    model["studies"][0]["outputs"] = ["near_field_e", "near_field_h"]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(model, _settings())
    assert exc_info.value.issues[0]["feature"] == "monitor:near_field_cartesian_grid"
    assert exc_info.value.issues[0]["code"] == "lossy"


@pytest.mark.parametrize(
    ("mutator", "feature", "code"),
    [
        (
            lambda monitor: monitor.update({"samplingGrid": "cartesian"}),
            "monitor:near_field_native_plane",
            "lossy",
        ),
        (
            lambda monitor: monitor.update({"coordinateFrame": "local"}),
            "near_field_coordinate_frame",
            "lossy",
        ),
        (
            lambda monitor: monitor.update({"normal": [0, 0, 2]}),
            "unit_vector",
            "invalid",
        ),
        (
            lambda monitor: monitor.update({"fields": ["E", "E"]}),
            "monitor:near_field_fields",
            "invalid",
        ),
        (
            lambda monitor: monitor["sampling"]["frequencies"].update(
                {"value": 59}
            ),
            "near_field_frequency",
            "lossy",
        ),
    ],
)
def test_native_grid_near_field_rejects_nonexact_plane_semantics(
    mutator: object, feature: str, code: str
) -> None:
    model = _near_field_model()
    mutator(model["monitors"][0])  # type: ignore[operator]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(model, _settings())
    assert exc_info.value.issues[0]["feature"] == feature
    assert exc_info.value.issues[0]["code"] == code


def test_near_field_outputs_must_match_selected_e_h_quantities_exactly() -> None:
    model = _near_field_model()
    model["studies"][0]["outputs"] = ["near_field_e"]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(model, _settings())
    assert exc_info.value.issues[0]["feature"] == "study_outputs"
    assert exc_info.value.issues[0]["code"] == "lossy"


def test_near_field_skill_metadata_matches_the_macro_only_capability_boundary() -> None:
    profile = yaml_io.loads(
        (SIMULATION_DIR / "skills" / "remcom_xfdtd_nearfield.yaml").read_text(
            encoding="utf-8"
        )
    )
    model_contract = profile["model_contract"]
    assert model_contract["canonical_generation_interface"] == (
        "canonical_control_plane_only"
    )
    assert model_contract["supported_monitor_kind"] == "near_field_native_plane"
    assert model_contract["sampling_grid"] == "solver_native"
    assert model_contract["legacy_cartesian_near_field_supported"] is False
    assert model_contract["deterministic_macro_source_generation_supported"] is True
    assert model_contract["macro_execution_supported"] is False
    assert model_contract["native_project_materialization_supported"] is False
    assert model_contract["solver_input_generation_supported"] is False
    assert profile["observable_contract"]["scientific_result_parser_available"] is False
    assert profile["observable_contract"]["scientific_semantics_verified"] is False


def test_rejects_geometry_targeted_boundary_and_non_plane_wave_source() -> None:
    boundary_model = _model()
    boundary_model["boundaries"] = [
        {"id": "PecFace", "kind": "pec", "targetGeometryIds": ["FinalBody"]}
    ]
    boundary_model["studies"][0]["boundaryIds"] = ["PecFace"]
    with pytest.raises(XfdtdCanonicalProjectionError) as boundary_error:
        project_canonical_simulation_to_xfdtd(boundary_model, _settings())
    assert (
        boundary_error.value.issues[0]["feature"]
        == "canonical_geometry_targeted_boundaries"
    )

    source_model = _model()
    source_model["excitations"][0] = {
        "id": "Port",
        "kind": "wave_port",
        "sheetGeometryId": "FinalBody",
        "referenceImpedance": {"value": 50, "unit": "ohm"},
        "modeCount": 1,
        "propagationDirection": [0, 0, 1],
    }
    source_model["studies"][0]["excitationIds"] = ["Port"]
    with pytest.raises(XfdtdCanonicalProjectionError) as source_error:
        project_canonical_simulation_to_xfdtd(source_model, _settings())
    assert source_error.value.issues[0]["feature"] == "excitation:wave_port"


def test_rejects_ambiguous_arbitrary_plane_wave_polarization() -> None:
    model = _model()
    inv = 2**-0.5
    model["excitations"][0]["propagationDirection"] = [-1, 0, 0]
    model["excitations"][0]["polarization"] = [0, inv, inv]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(model, _settings())
    assert exc_info.value.issues[0]["feature"] == "plane_wave_arbitrary_polarization"


def test_requires_complete_explicit_solver_settings() -> None:
    settings = _settings()
    del settings["grid"]["maximumCells"]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(_model(), settings)
    assert exc_info.value.issues[0]["feature"] == "canonical_structure"

    settings = _settings()
    settings["outerBoundary"]["faces"]["xLower"] = "periodic"
    with pytest.raises(XfdtdCanonicalProjectionError) as periodic_error:
        project_canonical_simulation_to_xfdtd(_model(), settings)
    assert periodic_error.value.issues[0]["feature"] == "projection_settings_boundary"

    settings = _settings()
    settings["outerBoundary"]["faces"]["zLower"] = "periodic"
    settings["outerBoundary"]["faces"]["zUpper"] = "periodic"
    with pytest.raises(XfdtdCanonicalProjectionError) as phase_error:
        project_canonical_simulation_to_xfdtd(_model(), settings)
    assert phase_error.value.issues[0]["feature"] == "periodic_phase_shift"


def test_rejects_duplicate_study_monitor_reference() -> None:
    model = _model()
    model["studies"][0]["monitorIds"] = ["FarPattern", "FarPattern"]
    with pytest.raises(XfdtdCanonicalProjectionError) as exc_info:
        project_canonical_simulation_to_xfdtd(model, _settings())
    assert exc_info.value.issues[0]["feature"] == "duplicate_monitor_reference"
