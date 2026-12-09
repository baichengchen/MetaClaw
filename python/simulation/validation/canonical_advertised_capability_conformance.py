"""Exhaustive no-launch conformance for advertised canonical solver features.

This gate derives its required feature set directly from each registered
capability profile.  Every advertised primitive, boolean operation, transform
variant, material kind/property tier, and named-parameter claim is mapped to a
canonical model that must pass the exact registered projector and inert source
generator in two different roots.  Conditional, explicitly unadvertised
transform variants are exercised as structured blocker cases.

No native solver module, executable, license utility, macro, or generated
source is executed by this module.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
from metaclaw_core import yaml_io
from metaclaw_hfss.runtime import native_protocol
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Mapping, Sequence, Tuple


if __package__ in {None, ""}:  # Direct CLI execution from python/simulation.
    simulation_root = Path(__file__).resolve().parent.parent
    if str(simulation_root) not in sys.path:
        sys.path.insert(0, str(simulation_root))

try:
    from ..canonical_gateway import (
        CANONICAL_SOLVER_ADAPTERS,
        CanonicalGatewayService,
    )
    from ..canonical_jcs import sha256_jcs
    from ..canonical_skill_source_certification import (
        _artifact_inventory,
        _solver_model_sha256,
    )
    from .canonical_solver_conformance import build_common_operations_model
except ImportError:  # pragma: no cover - direct execution compatibility
    from canonical_gateway import (  # type: ignore
        CANONICAL_SOLVER_ADAPTERS,
        CanonicalGatewayService,
    )
    from canonical_jcs import sha256_jcs  # type: ignore
    from canonical_skill_source_certification import (  # type: ignore
        _artifact_inventory,
        _solver_model_sha256,
    )
    from validation.canonical_solver_conformance import (  # type: ignore
        build_common_operations_model,
    )


ADVERTISED_CONFORMANCE_SCHEMA_VERSION = (
    "metaclaw.canonical-advertised-capability-conformance/2.0"
)
EVIDENCE_SCOPE = (
    "advertised_canonical_geometry_material_parameter_projector_source_no_launch"
)
SOLVERS = ("hfss", "comsol", "remcom_xfdtd")
LEGACY_REPORT_FILENAME = "canonical_advertised_capability_conformance.json"
REPORT_FILENAME = "canonical_advertised_capability_conformance.yaml"
REPORT_BINDING = "metaclaw.advertised-conformance-binding/2"
REPORT_SHA256_FILENAME = f"{REPORT_FILENAME}.sha256"
_MAX_REPORT_BYTES = 2 * 1024 * 1024

_MATERIAL_PROPERTY_KEYS = (
    ("relativePermittivity", "relative_permittivity"),
    ("relativePermeability", "relative_permeability"),
    ("conductivity", "conductivity"),
    ("electricLossTangent", "electric_loss_tangent"),
    ("magneticLossTangent", "magnetic_loss_tangent"),
    ("density", "density"),
    ("frequencyValidity", "frequency_validity"),
    ("perfectElectricConductor", "perfect_electric_conductor"),
)

_PARAMETER_DEFAULTS: Mapping[str, float] = {
    "dimensionless": 2.4,
    "length": 8.0,
    "frequency": 5.8,
    "angle": 12.0,
    "time": 1.0,
    "conductivity": 5.8e7,
    "density": 1200.0,
    "electric_field": 1.0,
    "impedance": 50.0,
    "power": 1.0,
}
_PARAMETER_IDS: Mapping[str, str] = {
    "dimensionless": "DimensionlessP",
    "length": "LengthP",
    "frequency": "FrequencyP",
    "angle": "AngleP",
    "time": "TimeP",
    "conductivity": "ConductivityP",
    "density": "DensityP",
    "electric_field": "ElectricFieldP",
    "impedance": "ImpedanceP",
    "power": "PowerP",
}


class AdvertisedCapabilityConformanceError(RuntimeError):
    """The conformance harness itself is invalid or nondeterministic."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_link_or_reparse(path: Path) -> bool:
    try:
        stat_result = path.lstat()
    except FileNotFoundError:
        return False
    if path.is_symlink():
        return True
    file_attributes = getattr(stat_result, "st_file_attributes", 0)
    reparse_attribute = getattr(stat_result, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(file_attributes & reparse_attribute)


def _binding_sha256(value: Any) -> str:
    encoded = yaml_io.dumps({"binding": REPORT_BINDING, "value": value}, sort_keys=True,
                            max_bytes=_MAX_REPORT_BYTES).encode("utf-8")
    return _sha256_bytes(encoded)


def _scalar(value: Any, unit: str = "1") -> Dict[str, Any]:
    return {"representation": "scalar", "value": value, "unit": unit}


def _parameter_ref(dimension: str) -> Dict[str, str]:
    return {"parameterId": _PARAMETER_IDS[dimension]}


def _profile_features(profile: Mapping[str, Any]) -> Sequence[str]:
    """Enumerate exactly the coarse features the public profile advertises."""

    features = []
    if profile.get("namedParameters") is True:
        features.append("named_parameters")
    for primitive in profile.get("primitives", []):
        features.append(f"primitive:{primitive}")
    for operation in profile.get("booleans", []):
        features.append(f"boolean:{operation}")

    transforms = profile.get("transforms") or {}
    transform_flags = (
        ("ordered", "ordered"),
        ("projectBasis", "project_basis"),
        ("arbitraryPivot", "arbitrary_pivot"),
        ("translate", "translate"),
        ("rotateAxisAngle", "rotate_axis_angle"),
        ("uniformScale", "uniform_scale"),
        ("nonUniformScale", "non_uniform_scale"),
        ("negativeScale", "negative_scale"),
    )
    for source_key, feature_name in transform_flags:
        if transforms.get(source_key) is True:
            features.append(f"transform:{feature_name}")
    for convention in transforms.get("eulerConventions", []):
        features.append(f"transform:euler:{convention}")

    materials = profile.get("materials") or {}
    for kind in materials.get("kinds", []):
        features.append(f"material:kind:{kind}")
    for source_key, feature_name in _MATERIAL_PROPERTY_KEYS:
        value = materials.get(source_key)
        if value is True:
            features.append(f"material:{feature_name}:true")
        elif isinstance(value, str) and value != "none":
            features.append(f"material:{feature_name}:{value}")
    return tuple(sorted(set(features)))


def _geometry_features(profile: Mapping[str, Any]) -> Sequence[str]:
    return tuple(
        feature
        for feature in _profile_features(profile)
        if feature.startswith(("primitive:", "boolean:", "transform:"))
    )


def _material_features(profile: Mapping[str, Any]) -> Sequence[str]:
    return tuple(
        feature
        for feature in _profile_features(profile)
        if feature.startswith("material:")
    )


def _geometry_model(solver: str) -> Dict[str, Any]:
    model = build_common_operations_model(solver)
    geometry = {item["id"]: item for item in model["geometry"]}
    seed = geometry["SeedA"]
    if solver == "hfss":
        seed["transforms"].extend(
            [
                {
                    "kind": "rotate_euler",
                    "angles": [5.0, 0.0, 0.0],
                    "convention": "extrinsic_xyz",
                    "unit": "deg",
                    "basis": "project",
                    "pivot": [0.0, 0.0, 0.0],
                    "pivotUnit": "mm",
                },
                {
                    "kind": "scale",
                    "factors": [1.05, 1.05, 1.05],
                    "basis": "project",
                    "pivot": [0.0, 0.0, 0.0],
                    "pivotUnit": "mm",
                },
            ]
        )
    else:
        for transform in seed["transforms"]:
            if transform["kind"] in {"rotate_axis_angle", "scale"}:
                transform["pivot"] = [0.25, -0.5, 0.0]
                transform["pivotUnit"] = "mm"
        seed["transforms"].append(
            {
                "kind": "scale",
                "factors": [1.05, 1.05, 1.05],
                "basis": "project",
                "pivot": [0.25, -0.5, 0.0],
                "pivotUnit": "mm",
            }
        )

    if solver == "remcom_xfdtd":
        model["geometry"].extend(
            [
                {
                    "id": "ConeObject",
                    "kind": "primitive",
                    "definition": {
                        "primitive": "cone",
                        "bottomRadius": 2.0,
                        "topRadius": 0.5,
                        "height": 4.0,
                        "axis": "z",
                        "unit": "mm",
                    },
                    "materialId": "Dielectric",
                    "transforms": [
                        {
                            "kind": "translate",
                            "vector": [8.0, 0.0, 0.0],
                            "unit": "mm",
                            "basis": "project",
                        }
                    ],
                },
                {
                    "id": "SheetObject",
                    "kind": "primitive",
                    "definition": {
                        "primitive": "sheet",
                        "size": [3.0, 2.0],
                        "unit": "mm",
                    },
                    "materialId": "Dielectric",
                    "transforms": [
                        {
                            "kind": "translate",
                            "vector": [-8.0, 0.0, 0.0],
                            "unit": "mm",
                            "basis": "project",
                        }
                    ],
                },
            ]
        )
        model["studies"][0]["geometryIds"].extend(["ConeObject", "SheetObject"])
    return model


def _material_model(solver: str) -> Dict[str, Any]:
    model = build_common_operations_model(solver)
    dielectric = next(item for item in model["materials"] if item["id"] == "Dielectric")
    dielectric["electromagnetic"] = {
        "relativePermittivity": _scalar(2.2),
        "relativePermeability": _scalar(1.1),
        "conductivity": _scalar(0.02, "S/m"),
    }
    if solver == "hfss":
        dielectric["electromagnetic"].update(
            {
                "electricLossTangent": _scalar(0.001),
                "frequencyValidity": {
                    "minimum": 5.0,
                    "maximum": 6.0,
                    "unit": "GHz",
                },
            }
        )
    if solver == "remcom_xfdtd":
        dielectric["density"] = {"value": 1200.0, "unit": "kg/m^3"}

    model["materials"].append(
        {
            "id": "Conductor",
            "name": "Scalar conductor",
            "kind": "conductor",
            "electromagnetic": {
                "relativePermittivity": _scalar(1.0),
                "relativePermeability": _scalar(1.0),
                "conductivity": _scalar(5.8e7, "S/m"),
            },
        }
    )
    model["geometry"].append(
        {
            "id": "ConductorObject",
            "kind": "primitive",
            "definition": {
                "primitive": "box",
                "size": [2.0, 2.0, 2.0],
                "unit": "mm",
            },
            "materialId": "Conductor",
            "transforms": [
                {
                    "kind": "translate",
                    "vector": [10.0, 0.0, 0.0],
                    "unit": "mm",
                    "basis": "project",
                }
            ],
        }
    )
    model["studies"][0]["geometryIds"].append("ConductorObject")

    if solver == "remcom_xfdtd":
        model["materials"].append(
            {
                "id": "Pec",
                "name": "Perfect electric conductor",
                "kind": "perfect_electric_conductor",
            }
        )
        model["geometry"].append(
            {
                "id": "PecObject",
                "kind": "primitive",
                "definition": {
                    "primitive": "sheet",
                    "size": [2.0, 2.0],
                    "unit": "mm",
                },
                "materialId": "Pec",
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [-10.0, 0.0, 0.0],
                        "unit": "mm",
                        "basis": "project",
                    }
                ],
            }
        )
        model["studies"][0]["geometryIds"].append("PecObject")
    return model


def _parameter_dimensions(solver: str) -> Sequence[str]:
    if solver == "remcom_xfdtd":
        return (
            "dimensionless",
            "length",
            "frequency",
            "angle",
            "time",
            "conductivity",
            "density",
        )
    return tuple(_PARAMETER_DEFAULTS)


def _parameter_model(solver: str) -> Dict[str, Any]:
    model = _material_model(solver)
    dimensions = _parameter_dimensions(solver)
    model["parameters"] = [
        {
            "id": _PARAMETER_IDS[dimension],
            "dimension": dimension,
            "value": _PARAMETER_DEFAULTS[dimension],
        }
        for dimension in dimensions
    ]
    seed = next(item for item in model["geometry"] if item["id"] == "SeedA")
    seed["definition"]["size"][0] = _parameter_ref("length")
    for transform in seed.get("transforms", []):
        if transform["kind"] == "rotate_axis_angle":
            transform["angle"] = _parameter_ref("angle")
            break
    dielectric = next(item for item in model["materials"] if item["id"] == "Dielectric")
    dielectric["electromagnetic"]["relativePermittivity"] = _scalar(
        _parameter_ref("dimensionless")
    )
    conductor = next(item for item in model["materials"] if item["id"] == "Conductor")
    conductor["electromagnetic"]["conductivity"] = _scalar(
        _parameter_ref("conductivity"), "S/m"
    )
    if solver == "remcom_xfdtd":
        dielectric["density"] = {
            "value": _parameter_ref("density"),
            "unit": "kg/m^3",
        }
    frequency = {
        "kind": "single",
        "value": _parameter_ref("frequency"),
        "unit": "GHz",
    }
    model["studies"][0]["frequencies"] = copy.deepcopy(frequency)
    monitor = model["monitors"][0]
    monitor["sampling"]["frequencies"] = copy.deepcopy(frequency)
    return model


def _case_models_and_features(
    solver: str, profile: Mapping[str, Any]
) -> Sequence[Tuple[str, Dict[str, Any], Sequence[str]]]:
    return (
        (f"{solver}_geometry", _geometry_model(solver), _geometry_features(profile)),
        (f"{solver}_materials", _material_model(solver), _material_features(profile)),
        (
            f"{solver}_named_parameters",
            _parameter_model(solver),
            ("named_parameters",) if profile.get("namedParameters") is True else (),
        ),
    )


def _structured_issues(exc: BaseException) -> Sequence[Dict[str, str]]:
    raw_issues = getattr(exc, "issues", None)
    issues = []
    if isinstance(raw_issues, Sequence) and not isinstance(raw_issues, (str, bytes)):
        for raw in raw_issues[:128]:
            if isinstance(raw, Mapping):
                issues.append(
                    {
                        "path": str(raw.get("path", "$"))[:512],
                        "code": str(raw.get("code", "unsupported"))[:128],
                        "feature": str(
                            raw.get("feature", raw.get("code", "projection"))
                        )[:256],
                        "message": str(raw.get("message", "projection rejected"))[
                            :2048
                        ],
                    }
                )
            else:
                issues.append(
                    {
                        "path": str(getattr(raw, "path", "$"))[:512],
                        "code": str(getattr(raw, "code", "unsupported"))[:128],
                        "feature": str(
                            getattr(raw, "feature", getattr(raw, "code", "projection"))
                        )[:256],
                        "message": str(
                            getattr(raw, "message", "projection rejected")
                        )[:2048],
                    }
                )
    if not issues:
        issues.append(
            {
                "path": "$",
                "code": type(exc).__name__,
                "feature": "canonical_projection",
                "message": str(exc)[:2048],
            }
        )
    return tuple(
        sorted(
            issues,
            key=lambda item: (
                item["path"], item["code"], item["feature"], item["message"]
            ),
        )
    )


def _nonzero_expression(value: Any) -> bool:
    text = str(value).strip().lower()
    return text not in {"0", "0.0", "0[mm]", "0 mm", "0[deg]", "0 deg"}


def _literal_number(value: Any) -> float | None:
    """Return a finite-ish numeric literal without consuming parameter references."""

    if isinstance(value, bool) or isinstance(value, Mapping):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _nonzero_projected_scalar(value: Any) -> bool:
    """Recognize either a nonzero literal or a retained backend expression/ref."""

    number = _literal_number(value)
    if number is not None:
        return abs(number) > 1e-12
    return bool(value) and _nonzero_expression(value)


def _nonunit_projected_scalar(value: Any) -> bool:
    number = _literal_number(value)
    if number is not None:
        return abs(number - 1.0) > 1e-12
    return bool(value) and str(value).strip().lower() not in {"1", "1.0"}


def _projected_scalars_equal(left: Any, right: Any) -> bool:
    left_number = _literal_number(left)
    right_number = _literal_number(right)
    if left_number is not None and right_number is not None:
        return abs(left_number - right_number) <= 1e-12
    return left == right


def _projection_witness(
    solver: str, projection: Mapping[str, Any]
) -> Dict[str, Any]:
    """Extract backend-payload witnesses, not merely canonical input claims."""

    if solver == "hfss":
        simir = projection["simir"]
        raw_nodes = simir["nodes"]
        primitive_map = {
            "box": "box",
            "cylinder": "cylinder",
            "sphere": "sphere",
            "plane": "sheet",
        }
        primitives = sorted(
            {
                primitive_map[str(node.get("geometry", {}).get("kind"))]
                for node in raw_nodes
                if str(node.get("geometry", {}).get("kind")) in primitive_map
            }
        )
        booleans = sorted(
            {
                str(relation.get("kind")).removeprefix("boolean_")
                for relation in simir["relations"]
                if str(relation.get("kind")).startswith("boolean_")
            }
        )
        frames = [frame for frame in simir["frames"] if frame.get("id") != "world"]
        translations = [frame["transform"]["translation"] for frame in frames]
        rotations = [frame["transform"]["rotation"]["value"] for frame in frames]
        scales = [frame["transform"]["scale"] for frame in frames]
        material_kinds = sorted(
            {str(material.get("canonical_kind")) for material in simir["materials"]}
        )
        material_properties = set()
        for material in simir["materials"]:
            electromagnetic = material.get("domains", {}).get("em", {})
            for key in electromagnetic:
                material_properties.add(
                    "electric_loss_tangent" if key == "loss_tangent" else key
                )
            if any(
                isinstance(value, Mapping) and "valid_range" in value
                for value in electromagnetic.values()
            ):
                material_properties.add("frequency_validity")
        parameter_ids = [str(item["id"]) for item in simir.get("parameters", [])]
        parameter_dimensions = [
            str(item["dimension"]) for item in simir.get("parameters", [])
        ]
        return {
            "projected_primitives": primitives,
            "projected_booleans": booleans,
            "transform_operations": sorted(
                {
                    *(
                        ["translate"]
                        if any(
                            any(_nonzero_projected_scalar(item) for item in row)
                            for row in translations
                        )
                        else []
                    ),
                    *(
                        ["rotate"]
                        if any(
                            any(_nonzero_projected_scalar(item) for item in row)
                            for row in rotations
                        )
                        else []
                    ),
                    *(
                        ["scale"]
                        if any(
                            any(_nonunit_projected_scalar(item) for item in row)
                            for row in scales
                        )
                        else []
                    ),
                }
            ),
            "rotation_count": sum(
                any(_nonzero_projected_scalar(item) for item in row)
                for row in rotations
            ),
            "uniform_scale": any(
                _nonunit_projected_scalar(row[0])
                and _projected_scalars_equal(row[0], row[1])
                and _projected_scalars_equal(row[1], row[2])
                for row in scales
            ),
            "non_uniform_scale": any(
                not (
                    _projected_scalars_equal(row[0], row[1])
                    and _projected_scalars_equal(row[1], row[2])
                )
                for row in scales
            ),
            "nonzero_pivot": False,
            "ordered_transform_depth": max(
                (
                    sum(
                        1
                        for candidate in frames
                        if str(candidate.get("id", "")).startswith(
                            str(frame.get("id", "")).rsplit("_", 1)[0]
                        )
                    )
                    for frame in frames
                ),
                default=0,
            ),
            "project_basis": True,
            "material_kinds": material_kinds,
            "material_properties": sorted(material_properties),
            "parameter_ids": sorted(parameter_ids),
            "parameter_dimensions": sorted(parameter_dimensions),
        }

    payload = (
        projection["builder_payload"]
        if solver == "comsol"
        else projection["builderPayload"]
    )
    nodes = payload["geometry"]["nodes"]
    primitive_map = {
        "block": "box",
        "box": "box",
        "cylinder": "cylinder",
        "sphere": "sphere",
        "cone": "cone",
        "sheet": "sheet",
    }
    primitives = sorted(
        {primitive_map[str(node.get("kind"))] for node in nodes if str(node.get("kind")) in primitive_map}
    )
    booleans = sorted(
        {str(node["kind"]) for node in nodes if node.get("kind") in {"union", "subtract", "intersect"}}
    )
    transforms = [
        node for node in nodes if node.get("kind") in {"translate", "rotate", "scale"}
    ]
    scale_nodes = [node for node in transforms if node.get("kind") == "scale"]
    nonzero_pivot = any(
        any(_nonzero_expression(value) for value in node.get("center", []))
        for node in transforms
    )
    if solver == "comsol":
        material_kinds = sorted(
            {
                str(material["id"]).split("_", 2)[1].casefold()
                for material in payload["materials"]
            }
        )
        material_properties = sorted(
            {
                {
                    "relative_permittivity": "relative_permittivity",
                    "relative_permeability": "relative_permeability",
                    "electric_conductivity": "conductivity",
                }[key]
                for material in payload["materials"]
                for key in material
                if key
                in {
                    "relative_permittivity",
                    "relative_permeability",
                    "electric_conductivity",
                }
            }
        )
        parameter_ids = [
            str(item["name"]).removeprefix("p_")
            for item in payload.get("parameters", [])
            if str(item.get("name")) != "canonical_model_sha256"
        ]
        parameter_dimensions = []
    else:
        material_kinds = sorted(
            {str(material.get("kind")) for material in payload["materials"]}
        )
        property_map = {
            "relative_permittivity": "relative_permittivity",
            "relative_permeability": "relative_permeability",
            "electric_conductivity": "conductivity",
            "density": "density",
        }
        material_properties = sorted(
            {
                property_map[key]
                for material in payload["materials"]
                for key in material
                if key in property_map
            }
            | (
                {"perfect_electric_conductor"}
                if "perfect_electric_conductor" in material_kinds
                else set()
            )
        )
        parameter_ids = [str(item["name"]) for item in payload.get("parameters", [])]
        parameter_dimensions = [
            str(item["dimension"]) for item in payload.get("parameters", [])
        ]
    return {
        "projected_primitives": primitives,
        "projected_booleans": booleans,
        "transform_operations": sorted({str(node["kind"]) for node in transforms}),
        "rotation_count": sum(node.get("kind") == "rotate" for node in transforms),
        "uniform_scale": any(
            len({str(item) for item in node.get("factors", [])}) == 1
            and any(_nonzero_expression(item) and str(item) not in {"1", "1.0"} for item in node.get("factors", []))
            for node in scale_nodes
        ),
        "non_uniform_scale": any(
            len({str(item) for item in node.get("factors", [])}) > 1
            for node in scale_nodes
        ),
        "nonzero_pivot": nonzero_pivot,
        "ordered_transform_depth": len(transforms),
        "project_basis": True,
        "material_kinds": material_kinds,
        "material_properties": material_properties,
        "parameter_ids": sorted(parameter_ids),
        "parameter_dimensions": sorted(parameter_dimensions),
    }


def _require_feature_witnesses(
    solver: str, features: Sequence[str], witness: Mapping[str, Any]
) -> None:
    for feature in features:
        if feature.startswith("primitive:"):
            accepted = feature.split(":", 1)[1] in witness["projected_primitives"]
        elif feature.startswith("boolean:"):
            accepted = feature.split(":", 1)[1] in witness["projected_booleans"]
        elif feature == "transform:translate":
            accepted = "translate" in witness["transform_operations"]
        elif feature == "transform:rotate_axis_angle":
            accepted = "rotate" in witness["transform_operations"]
        elif feature.startswith("transform:euler:"):
            accepted = witness["rotation_count"] >= 2
        elif feature == "transform:uniform_scale":
            accepted = witness["uniform_scale"] is True
        elif feature == "transform:non_uniform_scale":
            accepted = witness["non_uniform_scale"] is True
        elif feature == "transform:arbitrary_pivot":
            accepted = witness["nonzero_pivot"] is True
        elif feature == "transform:ordered":
            accepted = witness["ordered_transform_depth"] >= 3
        elif feature == "transform:project_basis":
            accepted = witness["project_basis"] is True
        elif feature.startswith("material:kind:"):
            accepted = feature.split(":", 2)[2] in witness["material_kinds"]
        elif feature.startswith("material:"):
            property_name = feature.split(":", 2)[1]
            accepted = property_name in witness["material_properties"]
        elif feature == "named_parameters":
            accepted = set(witness["parameter_ids"]) == {
                _PARAMETER_IDS[dimension] for dimension in _parameter_dimensions(solver)
            }
            if solver != "comsol":
                accepted = accepted and set(witness["parameter_dimensions"]) == set(
                    _parameter_dimensions(solver)
                )
        else:
            accepted = False
        if not accepted:
            raise ValueError(
                f"projected payload has no semantic witness for advertised feature {solver}:{feature}"
            )


def _read_emitted_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = yaml_io.read_yaml(path, max_bytes=64 * 1024 * 1024)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise AdvertisedCapabilityConformanceError(
            f"Generated semantic binding {path.name!r} is not valid UTF-8 YAML."
        ) from exc
    if not isinstance(payload, Mapping):
        raise AdvertisedCapabilityConformanceError(
            f"Generated semantic binding {path.name!r} must be an object."
        )
    return payload


def _require_text_markers(
    *, solver: str, feature: str, source: str, markers: Sequence[str]
) -> None:
    if not markers or not all(marker in source for marker in markers):
        raise ValueError(
            f"generated {solver} source has no semantic marker for advertised feature {feature}"
        )


def _emitted_source_witness(
    *,
    solver: str,
    projection: Mapping[str, Any],
    summary: Mapping[str, Any],
    features: Sequence[str],
    case_root: Path,
) -> Dict[str, Any]:
    """Prove the generated source carries the projected semantic constructs."""

    if solver == "hfss":
        simir_path = case_root / "simir_input.yaml"
        manifest_path = case_root / "hfss_manifest.yaml"
        runner_path = case_root / "run_hfss.py"
        emitted_simir = _read_emitted_json(simir_path)
        if emitted_simir != projection["simir"]:
            raise ValueError("generated HFSS SimIR input does not equal projected SimIR")
        emitted_witness = _projection_witness("hfss", {"simir": emitted_simir})
        _require_feature_witnesses("hfss", features, emitted_witness)
        manifest = _read_emitted_json(manifest_path)
        if manifest.get("schema_version") != "3.0" or manifest.get("encoding") != native_protocol.ENCODING:
            raise ValueError("Fresh HFSS source requires YAML generation 3")
        bindings = manifest.get("bindings")
        if not isinstance(bindings, Mapping):
            raise ValueError("generated HFSS manifest has no source bindings")
        for key, path in (("simir_input", simir_path), ("generated_runner", runner_path)):
            binding = bindings.get(key)
            if (
                not isinstance(binding, Mapping)
                or binding.get("sha256") != _sha256_bytes(path.read_bytes())
                or binding.get("size_bytes") != path.stat().st_size
            ):
                raise ValueError(f"generated HFSS {key} binding does not match source bytes")
        return {
            "semantic_source": "simir_input.yaml",
            "configuration_payload_sha256": native_protocol.canonical_sha256(emitted_simir),
            "configuration_payload_encoding": native_protocol.ENCODING,
            "emitted_feature_count": len(features),
            "source_binding_verified": True,
        }

    if solver == "comsol":
        from modules.comsol_project_builder import (normalize_comsol_project_payload, COMSOL_PROJECT_BINDING, COMSOL_DATA_ENCODING)

        manifest_path = case_root / "metaclaw_project.mph.contract.yaml"
        source_path = case_root / "MetaClawProjectBuilder.java"
        manifest = _read_emitted_json(manifest_path)
        if (manifest.get("storage_schema") != "metaclaw.comsol.project-manifest/2"
                or manifest.get("encoding") != COMSOL_DATA_ENCODING
                or manifest.get("payload_binding_format") != COMSOL_PROJECT_BINDING):
            raise ValueError("Fresh COMSOL source requires YAML project generation 2")
        emitted_payload = manifest.get("canonical_payload")
        expected_contract = normalize_comsol_project_payload(
            projection["builder_payload"]
        )
        if emitted_payload != expected_contract.canonical_payload:
            raise ValueError("generated COMSOL contract payload does not equal projection")
        emitted_witness = _projection_witness(
            "comsol", {"builder_payload": emitted_payload}
        )
        _require_feature_witnesses("comsol", features, emitted_witness)
        source_bytes = source_path.read_bytes()
        source = source_bytes.decode("utf-8")
        payload_sha256 = str(manifest.get("payload_sha256", ""))
        if (
            manifest.get("source_sha256") != _sha256_bytes(source_bytes)
            or summary.get("builder_payload_sha256") != payload_sha256
            or payload_sha256 not in source
        ):
            raise ValueError("generated COMSOL Java is not bound to its canonical payload")
        for node in emitted_payload["geometry"]["nodes"]:
            _require_text_markers(
                solver=solver,
                feature=f"geometry-node:{node['id']}",
                source=source,
                markers=(f'"{node["id"]}"',),
            )
        for material in emitted_payload["materials"]:
            _require_text_markers(
                solver=solver,
                feature=f"material:{material['id']}",
                source=source,
                markers=(f'"{material["id"]}"',),
            )
        for parameter in emitted_payload.get("parameters", []):
            _require_text_markers(
                solver=solver,
                feature=f"parameter:{parameter['name']}",
                source=source,
                markers=(f'"{parameter["name"]}"',),
            )
        marker_map = {
            "primitive:box": ('"Block"',),
            "primitive:cylinder": ('"Cylinder"',),
            "primitive:sphere": ('"Sphere"',),
            "boolean:union": ('"Union"',),
            "boolean:subtract": ('"Difference"',),
            "boolean:intersect": ('"Intersection"',),
            "transform:translate": ('"Move"',),
            "transform:rotate_axis_angle": ('"Rotate"',),
            "transform:uniform_scale": ('"Scale"',),
            "transform:non_uniform_scale": ('"Scale"',),
            "transform:arbitrary_pivot": ('.set("pos"',),
            "material:kind:vacuum": ("m_Vacuum_",),
            "material:kind:dielectric": ("m_Dielectric_",),
            "material:kind:conductor": ("m_Conductor_",),
            "material:relative_permittivity:scalar": ("relpermittivity",),
            "material:relative_permeability:scalar": ("relpermeability",),
            "material:conductivity:scalar": ("electricconductivity",),
            "named_parameters": ("model.param().set(",),
        }
        for feature in features:
            if feature in {"transform:ordered", "transform:project_basis"}:
                continue
            _require_text_markers(
                solver=solver,
                feature=feature,
                source=source,
                markers=marker_map.get(feature, ()),
            )
        return {
            "semantic_source": "MetaClawProjectBuilder.java",
            "configuration_payload_sha256": payload_sha256,
            "emitted_geometry_node_count": len(emitted_payload["geometry"]["nodes"]),
            "emitted_material_count": len(emitted_payload["materials"]),
            "emitted_parameter_count": len(emitted_payload.get("parameters", [])),
            "emitted_feature_count": len(features),
            "source_binding_verified": True,
        }

    manifest_path = case_root / "xfdtd_project_build_manifest.yaml"
    source_path = case_root / "build_metaclaw_xfdtd_project.xmacro"
    manifest = _read_emitted_json(manifest_path)
    source_bytes = source_path.read_bytes()
    source = source_bytes.decode("utf-8")
    payload = projection["builderPayload"]
    payload_sha256 = str(manifest.get("payload_sha256", ""))
    if (
        manifest.get("macro_sha256") != _sha256_bytes(source_bytes)
        or summary.get("builder_payload_sha256") != payload_sha256
        or payload_sha256 not in source
    ):
        raise ValueError("generated XFdtd macro is not bound to its canonical payload")
    for node in payload["geometry"]["nodes"]:
        _require_text_markers(
            solver=solver,
            feature=f"geometry-node:{node['id']}",
            source=source,
            markers=(str(node["id"]),),
        )
    for material in payload["materials"]:
        _require_text_markers(
            solver=solver,
            feature=f"material:{material['id']}",
            source=source,
            markers=(str(material["id"]),),
        )
    for parameter in payload.get("parameters", []):
        _require_text_markers(
            solver=solver,
            feature=f"parameter:{parameter['name']}",
            source=source,
            markers=(f'addParameter("{parameter["name"]}"',),
        )
    marker_map = {
        "primitive:box": ("new Extrude(",),
        "primitive:cylinder": ("new Revolve(",),
        "primitive:cone": ("new Revolve(",),
        "primitive:sphere": ("new Arc(", "new Revolve("),
        "primitive:sheet": ("new Cover(",),
        "boolean:union": ("BooleanOperation.UnionBooleanOperation",),
        "boolean:subtract": ("BooleanOperation.SubtractBooleanOperation",),
        "boolean:intersect": ("BooleanOperation.IntersectBooleanOperation",),
        "transform:translate": ("new Translate(",),
        "transform:rotate_axis_angle": ("new Rotate(",),
        "transform:uniform_scale": ("new Scale(",),
        "transform:non_uniform_scale": ("new Scale(",),
        "transform:arbitrary_pivot": ("new CoordinateSystemPosition(\"0.25 mm\"",),
        "material:kind:vacuum": ("new ElectricFreespace()",),
        "material:kind:dielectric": ("new ElectricIsotropic()",),
        "material:kind:conductor": ("new ElectricIsotropic()",),
        "material:kind:perfect_electric_conductor": ("new PEC()",),
        "material:relative_permittivity:scalar": ("setRelativePermittivity(",),
        "material:relative_permeability:scalar": ("setRelativePermeability(",),
        "material:conductivity:scalar": ("setConductivity(",),
        "material:density:true": ("setDensity(",),
        "material:perfect_electric_conductor:true": ("new PEC()",),
        "named_parameters": ("addParameter(",),
    }
    for feature in features:
        if feature in {"transform:ordered", "transform:project_basis"}:
            continue
        _require_text_markers(
            solver=solver,
            feature=feature,
            source=source,
            markers=marker_map.get(feature, ()),
        )
    return {
        "semantic_source": "build_metaclaw_xfdtd_project.xmacro",
        "configuration_payload_sha256": payload_sha256,
        "emitted_geometry_node_count": len(payload["geometry"]["nodes"]),
        "emitted_material_count": len(payload["materials"]),
        "emitted_parameter_count": len(payload.get("parameters", [])),
        "emitted_feature_count": len(features),
        "source_binding_verified": True,
    }


def _project_source_once(
    *,
    service: CanonicalGatewayService,
    solver: str,
    model: Mapping[str, Any],
    case_id: str,
    features: Sequence[str],
    output_root: Path,
) -> Tuple[str, str, Mapping[str, Any], Sequence[Dict[str, Any]], str, int]:
    adapter = CANONICAL_SOLVER_ADAPTERS[solver]
    model_sha256 = _solver_model_sha256(solver, model)
    profile_record = service.projection_profile_record(solver, adapter.profile_id)
    raw_settings = profile_record.get("projection_settings")
    settings = copy.deepcopy(dict(raw_settings)) if isinstance(raw_settings, Mapping) else None
    projection = adapter.projector(
        copy.deepcopy(dict(model)), model_sha256, settings
    )
    witness = _projection_witness(solver, projection)
    _require_feature_witnesses(solver, features, witness)
    case_root = output_root / case_id
    summary = adapter.source_generator(projection, case_root, profile_record)
    if not isinstance(summary, Mapping):
        raise AdvertisedCapabilityConformanceError(
            f"Registered source generator returned no summary for {case_id!r}."
        )
    inventory, source_sha256, total_bytes = _artifact_inventory(
        case_root, skill_key=case_id
    )
    emitted_source = _emitted_source_witness(
        solver=solver,
        projection=projection,
        summary=summary,
        features=features,
        case_root=case_root,
    )
    witness = copy.deepcopy(witness)
    witness["emitted_source"] = emitted_source
    return (
        model_sha256,
        _binding_sha256(projection),
        witness,
        inventory,
        source_sha256,
        total_bytes,
    )


def _exact_case(
    *,
    service: CanonicalGatewayService,
    solver: str,
    case_id: str,
    model: Mapping[str, Any],
    features: Sequence[str],
    root_a: Path,
    root_b: Path,
) -> Dict[str, Any]:
    try:
        first = _project_source_once(
            service=service,
            solver=solver,
            model=model,
            case_id=case_id,
            features=features,
            output_root=root_a,
        )
        second = _project_source_once(
            service=service,
            solver=solver,
            model=model,
            case_id=case_id,
            features=features,
            output_root=root_b,
        )
    except (TypeError, ValueError, KeyError, RuntimeError) as exc:
        issues = _structured_issues(exc)
        return {
            "case_id": case_id,
            "solver": solver,
            "features": list(sorted(features)),
            "status": "structured_blocker",
            "advertised_feature_defect": True,
            "issues": list(issues),
            "blocker_sha256": _binding_sha256(list(issues)),
            "model_sha256": _solver_model_sha256(solver, model),
            "projector_source_test_sha256": None,
            "two_root_stable": False,
            "artifact_count": 0,
            "normalized_total_bytes": 0,
            "launch_attempted": False,
            "native_project_created": False,
        }
    if first != second:
        raise AdvertisedCapabilityConformanceError(
            f"Advertised capability case {case_id!r} is not two-root deterministic."
        )
    model_sha256, projection_sha256, witness, inventory, source_sha256, total_bytes = first
    return {
        "case_id": case_id,
        "solver": solver,
        "features": list(sorted(features)),
        "status": "exact_source_generated",
        "advertised_feature_defect": False,
        "issues": [],
        "blocker_sha256": None,
        "model_sha256": model_sha256,
        "projection_sha256": projection_sha256,
        "projection_witness": witness,
        "projector_source_test_sha256": source_sha256,
        "two_root_stable": True,
        "artifact_count": len(inventory),
        "normalized_total_bytes": total_bytes,
        "artifact_inventory_sha256": _binding_sha256(list(inventory)),
        "launch_attempted": False,
        "native_project_created": False,
    }


def _constraint_blocker_models(solver: str) -> Sequence[Tuple[str, Dict[str, Any]]]:
    cases = []
    if solver == "hfss":
        arbitrary_axis = build_common_operations_model(solver)
        seed = next(item for item in arbitrary_axis["geometry"] if item["id"] == "SeedA")
        rotation = next(
            item for item in seed["transforms"] if item["kind"] == "rotate_axis_angle"
        )
        rotation["axis"] = [1.0, 1.0, 0.0]
        cases.append(("hfss_noncardinal_axis_angle", arbitrary_axis))

        arbitrary_pivot = build_common_operations_model(solver)
        seed = next(item for item in arbitrary_pivot["geometry"] if item["id"] == "SeedA")
        rotation = next(
            item for item in seed["transforms"] if item["kind"] == "rotate_axis_angle"
        )
        rotation["pivot"] = [1.0, 0.0, 0.0]
        cases.append(("hfss_arbitrary_pivot", arbitrary_pivot))
    else:
        euler = build_common_operations_model(solver)
        seed = next(item for item in euler["geometry"] if item["id"] == "SeedA")
        seed["transforms"].append(
            {
                "kind": "rotate_euler",
                "angles": [5.0, 0.0, 0.0],
                "convention": "extrinsic_xyz",
                "unit": "deg",
                "basis": "project",
                "pivot": [0.0, 0.0, 0.0],
                "pivotUnit": "mm",
            }
        )
        cases.append((f"{solver}_unadvertised_euler", euler))

    negative_scale = build_common_operations_model(solver)
    seed = next(item for item in negative_scale["geometry"] if item["id"] == "SeedA")
    seed["transforms"].append(
        {
            "kind": "scale",
            "factors": [-1.0, 1.0, 1.0],
            "basis": "project",
            "pivot": [0.0, 0.0, 0.0],
            "pivotUnit": "mm",
        }
    )
    cases.append((f"{solver}_negative_scale", negative_scale))
    return tuple(cases)


def _expected_blocker_case(
    *, service: CanonicalGatewayService, solver: str, case_id: str, model: Mapping[str, Any]
) -> Dict[str, Any]:
    adapter = CANONICAL_SOLVER_ADAPTERS[solver]
    profile_record = service.projection_profile_record(solver, adapter.profile_id)
    settings_raw = profile_record.get("projection_settings")
    settings = copy.deepcopy(dict(settings_raw)) if isinstance(settings_raw, Mapping) else None
    model_sha256 = _solver_model_sha256(solver, model)
    try:
        adapter.projector(copy.deepcopy(dict(model)), model_sha256, settings)
    except (TypeError, ValueError, KeyError, RuntimeError) as exc:
        issues = _structured_issues(exc)
        return {
            "case_id": case_id,
            "solver": solver,
            "status": "expected_structured_blocker",
            "issues": list(issues),
            "blocker_sha256": _binding_sha256(list(issues)),
            "launch_attempted": False,
            "source_generated": False,
            "native_project_created": False,
        }
    return {
        "case_id": case_id,
        "solver": solver,
        "status": "unexpected_acceptance",
        "issues": [],
        "blocker_sha256": None,
        "launch_attempted": False,
        "source_generated": False,
        "native_project_created": False,
    }


def evaluate_advertised_capability_conformance() -> Dict[str, Any]:
    """Return a deterministic exhaustive report without retaining source bytes."""

    with tempfile.TemporaryDirectory(
        prefix="metaclaw-advertised-capability-"
    ) as workspace_name:
        workspace = Path(workspace_name)
        root_a = workspace / "source-root-a"
        root_b = workspace / "source-root-b"
        root_a.mkdir()
        root_b.mkdir()
        service = CanonicalGatewayService(workspace / "gateway-never-materialized")
        solver_records = []
        feature_matrix = []
        blocker_cases = []

        for solver in SOLVERS:
            adapter = CANONICAL_SOLVER_ADAPTERS[solver]
            profile, constraints = adapter.capability_loader()
            advertised = set(_profile_features(profile))
            cases = [
                _exact_case(
                    service=service,
                    solver=solver,
                    case_id=case_id,
                    model=model,
                    features=features,
                    root_a=root_a,
                    root_b=root_b,
                )
                for case_id, model, features in _case_models_and_features(
                    solver, profile
                )
            ]
            covered: Dict[str, Mapping[str, Any]] = {}
            for case in cases:
                for feature in case["features"]:
                    if feature in covered:
                        raise AdvertisedCapabilityConformanceError(
                            f"Feature {solver}:{feature} is covered by multiple cases."
                        )
                    covered[feature] = case
            if set(covered) != advertised:
                raise AdvertisedCapabilityConformanceError(
                    f"Advertised feature extraction mismatch for {solver}: "
                    f"missing={sorted(advertised - set(covered))!r}, "
                    f"extra={sorted(set(covered) - advertised)!r}."
                )
            for feature in sorted(advertised):
                case = covered[feature]
                feature_matrix.append(
                    {
                        "solver": solver,
                        "feature": feature,
                        "advertised": True,
                        "case_id": case["case_id"],
                        "status": (
                            "exact_source_generated"
                            if case["status"] == "exact_source_generated"
                            else "advertised_feature_defect"
                        ),
                        "projector_source_test_sha256": case[
                            "projector_source_test_sha256"
                        ],
                    }
                )
            solver_records.append(
                {
                    "solver": solver,
                    "projection_profile": adapter.profile_id,
                    "capability_profile_sha256": _binding_sha256(profile),
                    "projection_constraints_sha256": _binding_sha256(constraints),
                    "advertised_features": sorted(advertised),
                    "case_count": len(cases),
                    "cases": cases,
                    "passed": all(
                        case["status"] == "exact_source_generated" for case in cases
                    ),
                }
            )
            blocker_cases.extend(
                _expected_blocker_case(
                    service=service,
                    solver=solver,
                    case_id=case_id,
                    model=model,
                )
                for case_id, model in _constraint_blocker_models(solver)
            )

    exact_features = sum(
        item["status"] == "exact_source_generated" for item in feature_matrix
    )
    core: Dict[str, Any] = {
        "schema_version": ADVERTISED_CONFORMANCE_SCHEMA_VERSION,
        "binding_encoding": REPORT_BINDING,
        "evidence_scope": EVIDENCE_SCOPE,
        "deterministic": True,
        "artifact_retention_mode": (
            "normalized_inventory_only_source_bytes_ephemeral"
        ),
        "two_root_stable": all(
            case["two_root_stable"]
            for solver_record in solver_records
            for case in solver_record["cases"]
            if case["status"] == "exact_source_generated"
        ),
        "launch_attempted": False,
        "native_project_created": False,
        "solvers": solver_records,
        "feature_matrix": sorted(
            feature_matrix, key=lambda item: (item["solver"], item["feature"])
        ),
        "constraint_blocker_cases": sorted(
            blocker_cases, key=lambda item: (item["solver"], item["case_id"])
        ),
        "summary": {
            "solver_count": len(solver_records),
            "advertised_feature_count": len(feature_matrix),
            "exact_source_feature_count": exact_features,
            "advertised_feature_defect_count": len(feature_matrix) - exact_features,
            "expected_blocker_count": sum(
                case["status"] == "expected_structured_blocker"
                for case in blocker_cases
            ),
            "unexpected_constraint_acceptance_count": sum(
                case["status"] == "unexpected_acceptance" for case in blocker_cases
            ),
            "passed_all": (
                exact_features == len(feature_matrix)
                and all(
                    case["status"] == "expected_structured_blocker"
                    for case in blocker_cases
                )
            ),
        },
    }
    core["report_sha256"] = _binding_sha256(core)
    return core


def _report_bytes(report: Mapping[str, Any]) -> bytes:
    encoded = yaml_io.dumps(dict(report), sort_keys=True, max_bytes=_MAX_REPORT_BYTES).encode("utf-8")
    if not encoded or len(encoded) > _MAX_REPORT_BYTES:
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability report exceeds the retained-evidence quota."
        )
    return encoded


def _new_evidence_root(value: Path | str) -> Path:
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence directory must be absolute."
        )
    supplied_parent = root.parent
    if _is_link_or_reparse(supplied_parent):
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence parent may not be a link or reparse point."
        )
    try:
        parent = supplied_parent.resolve(strict=True)
    except OSError as exc:
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence parent must already exist."
        ) from exc
    if not parent.is_dir():
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence parent must be a plain directory."
        )
    candidate = parent / root.name
    try:
        candidate.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence directory must not already exist."
        ) from exc
    return candidate


def _write_new(path: Path, content: bytes) -> None:
    try:
        with path.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise AdvertisedCapabilityConformanceError(
            f"Refusing to replace retained evidence file {path.name!r}."
        ) from exc


def retain_advertised_capability_conformance(
    output_directory: Path | str,
) -> Dict[str, Any]:
    """Retain a deterministic report and byte-level SHA-256 sidecar."""

    report = evaluate_advertised_capability_conformance()
    if report["summary"]["passed_all"] is not True:
        raise AdvertisedCapabilityConformanceError(
            "Cannot retain a capability report that contains a defect."
        )
    report_bytes = _report_bytes(report)
    report_file_sha256 = _sha256_bytes(report_bytes)
    output_root = _new_evidence_root(output_directory)
    _write_new(output_root / REPORT_FILENAME, report_bytes)
    _write_new(
        output_root / REPORT_SHA256_FILENAME,
        f"{report_file_sha256}  {REPORT_FILENAME}\n".encode("ascii"),
    )
    result = copy.deepcopy(report)
    result["report_file_sha256"] = report_file_sha256
    result["report_relative_path"] = REPORT_FILENAME
    return result


def _load_retained_report(output_directory: Path | str) -> Tuple[Path, Dict[str, Any], bytes]:
    supplied_root = Path(output_directory).expanduser()
    if not supplied_root.is_absolute():
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence directory must be absolute."
        )
    if _is_link_or_reparse(supplied_root):
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence directory may not be a link or reparse point."
        )
    try:
        output_root = supplied_root.resolve(strict=True)
    except OSError as exc:
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence directory does not exist."
        ) from exc
    if not output_root.is_dir():
        raise AdvertisedCapabilityConformanceError(
            "Advertised-capability evidence root must be a plain directory."
        )
    report_path = output_root / REPORT_FILENAME
    if not report_path.exists() and not report_path.is_symlink():
        report_path = output_root / LEGACY_REPORT_FILENAME
    if _is_link_or_reparse(report_path) or not report_path.is_file():
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report must be a plain file."
        )
    size_before = report_path.stat().st_size
    if size_before <= 0 or size_before > _MAX_REPORT_BYTES:
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report size is invalid."
        )
    raw = report_path.read_bytes()
    if len(raw) != size_before or report_path.stat().st_size != size_before:
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report changed while it was read."
        )
    try:
        report = yaml_io.loads(raw, max_bytes=_MAX_REPORT_BYTES)
    except (UnicodeDecodeError, ValueError) as exc:
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report is invalid YAML."
        ) from exc
    if not isinstance(report, dict):
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report must be an object."
        )
    return output_root, report, raw


def verify_retained_advertised_capability_conformance(
    output_directory: Path | str,
) -> Dict[str, Any]:
    """Recompute the complete matrix and reject stale or tampered evidence."""

    output_root, report, report_bytes = _load_retained_report(output_directory)
    if report.get("schema_version") == "metaclaw.canonical-advertised-capability-conformance/1.0":
        original = copy.deepcopy(report)
        expected = original.pop("report_sha256", None)
        if sha256_jcs(original)[1] != expected:
            raise AdvertisedCapabilityConformanceError("Retained original report core binding does not match")
        raise AdvertisedCapabilityConformanceError(
            "Retained generation-1 evidence is unchanged historical data; it cannot qualify the new YAML source generation")
    if (
        report.get("schema_version") != ADVERTISED_CONFORMANCE_SCHEMA_VERSION
        or report.get("binding_encoding") != REPORT_BINDING
        or report.get("evidence_scope") != EVIDENCE_SCOPE
        or report.get("artifact_retention_mode")
        != "normalized_inventory_only_source_bytes_ephemeral"
        or report.get("deterministic") is not True
        or report.get("two_root_stable") is not True
        or report.get("launch_attempted") is not False
        or report.get("native_project_created") is not False
        or not isinstance(report.get("summary"), Mapping)
        or report["summary"].get("passed_all") is not True
    ):
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report has an unsupported contract."
        )
    expected_core_sha256 = report.get("report_sha256")
    if not isinstance(expected_core_sha256, str) or len(expected_core_sha256) != 64:
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report has no valid core hash."
        )
    core = copy.deepcopy(report)
    del core["report_sha256"]
    if _binding_sha256(core) != expected_core_sha256:
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability report core hash does not match."
        )
    current = evaluate_advertised_capability_conformance()
    if current != report:
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability evidence is stale for current profiles/projectors/source generators."
        )
    sidecar = output_root / REPORT_SHA256_FILENAME
    expected_sidecar = (
        f"{_sha256_bytes(report_bytes)}  {REPORT_FILENAME}\n".encode("ascii")
    )
    if (
        _is_link_or_reparse(sidecar)
        or not sidecar.is_file()
        or sidecar.stat().st_size != len(expected_sidecar)
        or sidecar.read_bytes() != expected_sidecar
    ):
        raise AdvertisedCapabilityConformanceError(
            "Retained advertised-capability SHA-256 sidecar does not match."
        )
    return {
        "schema_version": ADVERTISED_CONFORMANCE_SCHEMA_VERSION,
        "binding_encoding": REPORT_BINDING,
        "verified": True,
        "evidence_scope": EVIDENCE_SCOPE,
        "report_sha256": expected_core_sha256,
        "report_file_sha256": _sha256_bytes(report_bytes),
        "advertised_feature_count": report["summary"][
            "advertised_feature_count"
        ],
        "expected_blocker_count": report["summary"]["expected_blocker_count"],
        "current_projector_source_regenerated": True,
        "launch_attempted": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="No-launch canonical solver capability conformance."
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("evaluate", help="Evaluate without retaining evidence.")
    certify_parser = subparsers.add_parser(
        "certify", help="Retain report and SHA-256 sidecar in a new directory."
    )
    certify_parser.add_argument("--output-directory", type=Path, required=True)
    verify_parser = subparsers.add_parser(
        "verify", help="Verify retained evidence against current code."
    )
    verify_parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "certify":
        report = retain_advertised_capability_conformance(args.output_directory)
    elif args.command == "verify":
        report = verify_retained_advertised_capability_conformance(
            args.output_directory
        )
    else:
        report = evaluate_advertised_capability_conformance()
    print(yaml_io.dumps(report, sort_keys=True), end="")
    if args.command == "verify":
        return 0 if report["verified"] is True else 1
    return 0 if report["summary"]["passed_all"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "ADVERTISED_CONFORMANCE_SCHEMA_VERSION",
    "AdvertisedCapabilityConformanceError",
    "EVIDENCE_SCOPE",
    "REPORT_FILENAME",
    "REPORT_SHA256_FILENAME",
    "SOLVERS",
    "evaluate_advertised_capability_conformance",
    "retain_advertised_capability_conformance",
    "verify_retained_advertised_capability_conformance",
]
