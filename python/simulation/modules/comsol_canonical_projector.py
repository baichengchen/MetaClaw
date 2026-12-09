"""Fail-closed canonical-simulation 1.0 projection for COMSOL 6.2.

This module is an inert translation boundary.  It accepts MetaClaw's solver-
neutral ``metaclaw.canonical_simulation/1.0`` document, recomputes the versioned
YAML identity used by the TypeScript control plane, and lowers only the
semantics that the version-pinned COMSOL project builder can preserve.

No function in this module imports, starts, attaches to, or controls COMSOL.
``write_canonical_comsol_project`` writes a Java source file and contract
manifest only; the generated Java still requires a separate, explicitly
authorized COMSOL 6.2 execution before an MPH can exist.

The original JCS implementation remains only for explicit original-protocol
verification. Fresh model identity uses the shared ``canonical_yaml`` module;
fresh builder output uses its own versioned YAML binding without changing the
physical model or project schemas.
"""

from __future__ import annotations

import copy
from metaclaw_core.canonical_yaml import CANONICAL_MODEL_BINDING, CANONICAL_DATA_BINDING, canonical_data_sha256
from metaclaw_core.yaml_io import dumps as yaml_dumps
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

try:
    from .comsol_project_builder import (
        COMSOL_PROJECT_SCHEMA_VERSION,
        COMSOL_PROJECT_TARGET_VERSION,
        COMSOL_PROJECT_BINDING,
        LEGACY_PROJECT_BINDING,
        normalize_comsol_project_payload,
        write_comsol_project_java,
    )
except ImportError:  # pragma: no cover - direct python/simulation/modules import
    from comsol_project_builder import (  # type: ignore
        COMSOL_PROJECT_SCHEMA_VERSION,
        COMSOL_PROJECT_TARGET_VERSION,
        COMSOL_PROJECT_BINDING,
        LEGACY_PROJECT_BINDING,
        normalize_comsol_project_payload,
        write_comsol_project_java,
    )


CANONICAL_SCHEMA_NAME = "metaclaw.canonical_simulation"
CANONICAL_SCHEMA_VERSION = "1.0"
COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION = (
    "metaclaw.comsol.canonical_projection/1"
)
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
_IDENTIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_CANONICAL_UNITS: Dict[str, str] = {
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
_PARAMETER_UNITS: Dict[str, str] = {
    "dimensionless": "1",
    "length": "mm",
    "frequency": "GHz",
    "angle": "deg",
    "time": "ns",
    "conductivity": "S/m",
    "density": "kg/m^3",
    "electric_field": "V/m",
    "impedance": "ohm",
    "power": "W",
}
_LIMITS = {
    "parameters": 256,
    "materials": 256,
    # The COMSOL builder is stricter than canonical 1.0's 1,024-node ceiling.
    "geometry": 512,
    "selections": 1024,
    "excitations": 128,
    "boundaries": 64,
    "monitors": 32,
    "studies": 64,
    "transforms_per_node": 64,
    "boolean_operands": 512,
}


def _evidence(status: str, *items: str) -> Dict[str, Any]:
    return {"status": status, "evidence": list(items)}


# Keep this object structurally identical to TypeScript CanonicalSolverCapabilities:
# camelCase keys, no backend-specific extension fields, and target exactly "comsol".
COMSOL_CANONICAL_CAPABILITIES: Dict[str, Any] = {
    "profileVersion": "1.0",
    "target": "comsol",
    "canonicalSchemaVersions": ["1.0"],
    "projectGeneration": "solver_script",
    "lifecycle": {
        "deterministicSource": _evidence(
            "implemented_unverified",
            "python/simulation/modules/comsol_canonical_projector.py",
            "python/simulation/test_comsol_canonical_projector.py",
        ),
        "nativeProjectMaterialization": _evidence(
            "implemented_unverified",
            "python/simulation/modules/comsol_project_builder.py#target=6.2.0.290",
        ),
        "physicsSetup": _evidence(
            "implemented_unverified",
            "sha256:f7ff700dbc7dde0398bc0e64cbe0fc7eb3cf5efdd7ff64a38f5b29c9e861d9ed#RF_Module_Users_Guide_6.2",
            "sha256:bf5fd737898558476dc044afe675536e1c43c612c63e4f0d523501833fcee7ae#rcs_sphere_6.2.0.260_structural_only",
        ),
        "solverInputGeneration": _evidence(
            "implemented_unverified",
            "python/simulation/modules/comsol_project_builder.py#frequency_domain_scaffold",
        ),
        "nativeLaunch": _evidence("unsupported"),
        "outputParsing": {
            "s_parameters": _evidence("unsupported"),
            "near_field_e": _evidence("unsupported"),
            "near_field_h": _evidence("unsupported"),
            "far_field": _evidence("unsupported"),
            "surface_current": _evidence("unsupported"),
            "field_profile": _evidence("unsupported"),
        },
        "scientificValidation": _evidence("unsupported"),
    },
    "namedParameters": True,
    "primitives": ["box", "cylinder", "sphere"],
    "booleans": ["union", "subtract", "intersect"],
    "keepBooleanOperands": False,
    "selections": {
        "versions": ["1.0"],
        "entityKinds": ["face"],
        "geometryOwners": True,
        "computationalDomain": True,
        "selectors": ["all_boundary_faces"],
        "projectCoordinateFrame": False,
        "expectedCardinality": True,
        "topologyFingerprint": False,
    },
    "transforms": {
        "ordered": True,
        "projectBasis": True,
        "arbitraryPivot": True,
        "translate": True,
        "rotateAxisAngle": True,
        "eulerConventions": [],
        "uniformScale": True,
        "nonUniformScale": True,
        "negativeScale": False,
    },
    "materials": {
        "kinds": ["vacuum", "dielectric", "conductor"],
        "relativePermittivity": "scalar",
        "relativePermeability": "scalar",
        "conductivity": "scalar",
        "electricLossTangent": "none",
        "magneticLossTangent": "none",
        "density": False,
        "frequencyValidity": False,
        "perfectElectricConductor": False,
    },
    "excitations": {
        "kinds": ["plane_wave"],
        "planeWaveAmplitudePhase": True,
        "portReferenceImpedance": False,
        "portDrivePower": False,
    },
    "boundaries": {
        "kinds": ["pec", "radiation", "pml"],
        "pmlLayers": False,
        "periodicPhaseShift": False,
        "complexImpedance": False,
    },
    "monitors": {
        "nearField": {
            "enabled": True,
            "fields": ["E", "H"],
            "components": ["x", "y", "z"],
            "frequencySampling": True,
            "timeSampling": False,
            "cartesianGrid": True,
            "complexRepresentations": ["real_imag"],
        },
        "farField": {
            "enabled": True,
            "quantities": ["electric_field"],
            "polarizations": ["total"],
            "angularSampling": True,
            "frequencySampling": True,
            "normalizations": ["absolute"],
        },
    },
    "studies": ["frequency_domain_em"],
    "outputs": ["near_field_e", "near_field_h", "far_field"],
    "mesh": {
        "maxElementSize": True,
        "cellsPerWavelength": False,
        "adaptivePasses": False,
        "convergenceDelta": False,
    },
}


# Conditional restrictions that cannot be expressed by the coarse shared
# capability type.  This object is public and JSON-serializable so the control
# plane can render an exact repair/blocker instead of trying a lossy lowering.
COMSOL_CANONICAL_CONSTRAINTS: Dict[str, Any] = {
    "schema_version": COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION,
    "target_comsol_version": COMSOL_PROJECT_TARGET_VERSION,
    "execution_mode": "no_launch_java_source_only",
    "cross_language_binding": {
        "authoritative_contract": "src/agents/ir/canonical/contract.ts",
        "implementation": "python_conformance_port",
        "fixed_vector_sha256": (
            "34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260"
        ),
        "consolidation": "shared_jcs_package_pending",
    },
    "study": {
        "count": 1,
        "kind": "frequency_domain_em",
        "frequency_sampling": ["single", "list", "linear"],
        "source_count": 1,
        "source_kind": "plane_wave",
    },
    "geometry": {
        "terminal_nodes_must_equal_study_geometry": True,
        "shared_boolean_operands": False,
        "keep_boolean_operands": False,
        "unsupported_primitives": ["cone", "sheet", "plane"],
        "unsupported_transforms": ["rotate_euler", "negative_scale"],
    },
    "materials": {
        "terminal_assignment_required": True,
        "scalar_isotropic_only": True,
        "unsupported": [
            "perfect_electric_conductor_material",
            "electric_loss_tangent",
            "magnetic_loss_tangent",
            "frequency_validity",
            "density",
        ],
    },
    "boundaries": {
        "legacy_surface_geometry_target_supported": False,
        "named_face_selection_supported": True,
        "selection_version": "1.0",
        "supported_selector": "all_boundary_faces",
        "geometry_owner_membership_readback": True,
        "computational_domain_exterior_readback": True,
        "entity_dimension_readback": 2,
        "expected_cardinality_readback": True,
        "topology_fingerprint_readback": False,
        "pml_layers_preserved": False,
        "status": "supported_subset_via_named_face_selection",
        "blocker": (
            "Legacy sheet/plane targets, axis-extremum/normal predicates, topology "
            "fingerprints, multi-selection boundary unions, and canonical PML "
            "layer counts remain blocked. PEC/radiation can use one version-1.0 "
            "all_boundary_faces named selection with runtime dimension, exact "
            "cardinality, ownership, coverage, and disjointness checks."
        ),
    },
    "near_field": {
        "components": ["x", "y", "z"],
        "complex_representation": "real_imag",
        "sampling_must_equal_study_frequency_sampling": True,
        "exporter": "blocked_unverified_regular_grid_exporter",
    },
    "far_field": {
        "quantity": "electric_field",
        "polarization": "total",
        "normalization": "absolute",
        "sampling": "linear_theta_and_phi_only",
        "frequency_sampling_must_equal_study": True,
        "exporter": "blocked_unverified_angular_exporter",
    },
    "lifecycle_ceiling": "deterministic_source_emission",
    "native_launch_permitted": False,
    "scientific_success": False,
}


class CanonicalComsolProjectionError(ValueError):
    """Structured, fail-closed canonical-to-COMSOL projection failure."""

    def __init__(
        self,
        issues: Sequence[Mapping[str, str]],
        *,
        canonical_model_sha256: Optional[str] = None,
    ) -> None:
        self.issues = [dict(issue) for issue in issues]
        self.canonical_model_sha256 = canonical_model_sha256
        detail = "; ".join(
            f"{issue.get('path', '$')}: {issue.get('message', 'projection failed')}"
            for issue in self.issues
        )
        super().__init__(f"COMSOL canonical projection rejected: {detail}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION,
            "success": False,
            "target": "comsol",
            "canonical_model_sha256": self.canonical_model_sha256,
            "issues": copy.deepcopy(self.issues),
            "launch_attempted": False,
            "scientific_success": False,
        }


def _issue(path: str, code: str, feature: str, message: str) -> Dict[str, str]:
    return {"path": path, "code": code, "feature": feature, "message": message}


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise CanonicalComsolProjectionError(
            [_issue(path, "type", "canonical_object", "must be an object with string keys")]
        )
    return value


def _array(value: Any, path: str, *, maximum: Optional[int] = None) -> List[Any]:
    if not isinstance(value, list):
        raise CanonicalComsolProjectionError(
            [_issue(path, "type", "canonical_array", "must be an array")]
        )
    if maximum is not None and len(value) > maximum:
        raise CanonicalComsolProjectionError(
            [_issue(path, "range", "resource_limit", f"may contain at most {maximum} entries")]
        )
    return value


def _exact_keys(
    value: Mapping[str, Any],
    path: str,
    *,
    required: Iterable[str],
    optional: Iterable[str] = (),
) -> None:
    required_set = set(required)
    allowed = required_set | set(optional)
    missing = sorted(required_set - set(value))
    unknown = sorted(set(value) - allowed)
    issues: List[Dict[str, str]] = []
    if missing:
        issues.append(
            _issue(path, "type", "required_fields", f"missing required keys: {', '.join(missing)}")
        )
    if unknown:
        issues.append(
            _issue(path, "unknown", "schema_1_0", f"unsupported keys: {', '.join(unknown)}")
        )
    if issues:
        raise CanonicalComsolProjectionError(issues)


def _identifier(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise CanonicalComsolProjectionError(
            [_issue(path, "type", "identifier", "must match ^[A-Za-z][A-Za-z0-9_]{0,63}$")]
        )
    return value


def _finite(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalComsolProjectionError(
            [_issue(path, "type", "number", "must be a finite JSON number")]
        )
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise CanonicalComsolProjectionError(
            [_issue(path, "range", "number", "must fit an IEEE-754 binary64 value")]
        ) from exc
    if not math.isfinite(result):
        raise CanonicalComsolProjectionError(
            [_issue(path, "range", "number", "must be a finite JSON number")]
        )
    return 0.0 if result == 0.0 else result


def _normalize_unicode(value: str, path: str) -> str:
    """Combine valid surrogate pairs and reject unpaired I-JSON surrogates."""

    try:
        return value.encode("utf-16", "surrogatepass").decode("utf-16")
    except UnicodeError as exc:
        raise CanonicalComsolProjectionError(
            [_issue(path, "type", "unicode", "contains an unpaired Unicode surrogate")]
        ) from exc


def _ecmascript_number(value: Any, path: str = "$") -> str:
    """Serialize one finite binary64 with ECMAScript JSON number thresholds."""

    number = _finite(value, path)
    if number == 0.0:
        return "0"
    negative = number < 0.0
    absolute = -number if negative else number
    representation = repr(absolute).lower()
    if "e" in representation:
        mantissa, exponent_text = representation.split("e", 1)
        exponent = int(exponent_text)
    else:
        mantissa = representation
        exponent = 0
    if "." in mantissa:
        integer, fraction = mantissa.split(".", 1)
    else:
        integer, fraction = mantissa, ""
    # Python deliberately retains ``.0`` in a float repr; ECMAScript
    # JSON.stringify emits an integral token for the same binary64 value.
    if fraction == "0":
        fraction = ""
    combined = integer + fraction
    leading_zero_count = len(combined) - len(combined.lstrip("0"))
    digits = combined[leading_zero_count:] or "0"
    # ``decimal_position`` is relative to ``digits`` after leading zeroes are
    # removed.  Without this adjustment 0.5 was serialized as 5, breaking the
    # TypeScript/JCS hash boundary while still producing syntactically valid
    # JSON.
    decimal_position = len(integer) + exponent - leading_zero_count
    sign = "-" if negative else ""
    if 1e-6 <= absolute < 1e21:
        if decimal_position <= 0:
            result = "0." + ("0" * (-decimal_position)) + digits
        elif decimal_position >= len(digits):
            result = digits + ("0" * (decimal_position - len(digits)))
        else:
            result = digits[:decimal_position] + "." + digits[decimal_position:]
        return sign + result
    scientific_exponent = decimal_position - 1
    scientific_mantissa = digits[0]
    if len(digits) > 1:
        scientific_mantissa += "." + digits[1:]
    exponent_sign = "+" if scientific_exponent >= 0 else ""
    return f"{sign}{scientific_mantissa}e{exponent_sign}{scientific_exponent}"


def _jcs_key(value: str) -> bytes:
    normalized = _normalize_unicode(value, "$.<key>")
    return normalized.encode("utf-16-be")


def _jcs_serialize(value: Any, path: str = "$") -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return _ecmascript_number(value, path)
    if isinstance(value, str):
        normalized = _normalize_unicode(value, path)
        return json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, list):
        return "[" + ",".join(
            _jcs_serialize(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ) + "]"
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise CanonicalComsolProjectionError(
                [_issue(path, "type", "json_object", "object keys must be strings")]
            )
        parts: List[str] = []
        for key in sorted(value, key=_jcs_key):
            normalized_key = _normalize_unicode(key, f"{path}.<key>")
            parts.append(
                json.dumps(normalized_key, ensure_ascii=False, separators=(",", ":"))
                + ":"
                + _jcs_serialize(value[key], f"{path}.{key}")
            )
        return "{" + ",".join(parts) + "}"
    raise CanonicalComsolProjectionError(
        [_issue(path, "type", "json_value", f"unsupported JSON value type {type(value).__name__}")]
    )


def _parameter_lookup(model: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(parameter["id"]).casefold(): parameter
        for parameter in model["parameters"]
        if isinstance(parameter, Mapping) and "id" in parameter
    }


def _resolve_scalar(
    value: Any,
    *,
    dimension: str,
    parameters: Mapping[str, Mapping[str, Any]],
    path: str,
) -> float:
    if isinstance(value, Mapping):
        _exact_keys(value, path, required=("parameterId",))
        parameter_id = _identifier(value["parameterId"], f"{path}.parameterId")
        parameter = parameters.get(parameter_id.casefold())
        if parameter is None:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.parameterId", "missing_reference", "parameter", f"unknown parameter {parameter_id!r}")]
            )
        if parameter.get("dimension") != dimension:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.parameterId", "dimension", "parameter", f"expected {dimension}; parameter is {parameter.get('dimension')}")]
            )
        return _finite(parameter.get("value"), f"$.parameters[{parameter_id}].value")
    return _finite(value, path)


def _sort_sample_values(
    values: Sequence[Any],
    parameters: Mapping[str, Mapping[str, Any]],
    dimension: str,
    path: str,
) -> List[Any]:
    decorated = [
        (
            _resolve_scalar(
                value,
                dimension=dimension,
                parameters=parameters,
                path=f"{path}[{index}]",
            ),
            index,
            copy.deepcopy(value),
        )
        for index, value in enumerate(values)
    ]
    decorated.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in decorated]


def _topological_geometry(nodes: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    by_id = {str(node["id"]).casefold(): node for node in nodes}
    indegree = {key: 0 for key in by_id}
    consumers: Dict[str, List[str]] = {key: [] for key in by_id}
    for node in nodes:
        if node.get("kind") != "boolean":
            continue
        node_key = str(node["id"]).casefold()
        for operand in node.get("operands", []):
            operand_key = str(operand).casefold()
            if operand_key not in by_id:
                raise CanonicalComsolProjectionError(
                    [_issue(f"$.geometry[{node['id']}].operands", "missing_reference", "geometry", f"unknown geometry {operand!r}")]
                )
            indegree[node_key] += 1
            consumers[operand_key].append(node_key)
    ready = sorted(key for key, degree in indegree.items() if degree == 0)
    result: List[Mapping[str, Any]] = []
    while ready:
        key = ready.pop(0)
        result.append(by_id[key])
        for consumer in sorted(consumers[key]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort()
    if len(result) != len(nodes):
        cyclic = sorted(by_id[key]["id"] for key, degree in indegree.items() if degree > 0)
        raise CanonicalComsolProjectionError(
            [_issue("$.geometry", "cycle", "geometry_dag", f"dependency cycle involves: {', '.join(cyclic)}")]
        )
    return result


def _canonicalize_model(model: Mapping[str, Any]) -> Dict[str, Any]:
    """Mirror TypeScript canonicalizeSimulationModel ordering exactly."""

    result: Dict[str, Any] = copy.deepcopy(dict(model))
    parameters = _parameter_lookup(result)
    result["parameters"].sort(key=lambda item: item["id"])
    result["materials"].sort(key=lambda item: item["id"])
    for material in result["materials"]:
        if "aliases" in material:
            material["aliases"].sort(key=_jcs_key)
    result["geometry"] = [copy.deepcopy(node) for node in _topological_geometry(result["geometry"])]
    for node in result["geometry"]:
        if node.get("kind") == "boolean" and node.get("operation") != "subtract":
            node["operands"].sort()
    if "selections" in result:
        result["selections"].sort(key=lambda item: item["id"])
        for selection in result["selections"]:
            if "ownerGeometryIds" in selection:
                selection["ownerGeometryIds"].sort()
    for collection in ("excitations", "boundaries", "monitors", "studies"):
        result[collection].sort(key=lambda item: item["id"])
    for boundary in result["boundaries"]:
        if "targetSelectionIds" in boundary:
            boundary["targetSelectionIds"].sort()
    for study in result["studies"]:
        for collection in (
            "geometryIds",
            "excitationIds",
            "boundaryIds",
            "monitorIds",
            "outputs",
        ):
            study[collection].sort()
        frequencies = study.get("frequencies")
        if isinstance(frequencies, MutableMapping) and frequencies.get("kind") == "list":
            frequencies["values"] = _sort_sample_values(
                frequencies["values"], parameters, "frequency", "$.studies.frequencies.values"
            )
    for monitor in result["monitors"]:
        if monitor.get("kind") == "near_field":
            monitor["fields"].sort()
            monitor["components"].sort()
            sampling = monitor["sampling"]
            sample = sampling["frequencies"] if sampling["domain"] == "frequency" else sampling["times"]
            if sample.get("kind") == "list":
                dimension = "frequency" if sampling["domain"] == "frequency" else "time"
                sample["values"] = _sort_sample_values(
                    sample["values"], parameters, dimension, "$.monitors.sampling.values"
                )
        elif monitor.get("kind") == "far_field":
            for key, dimension in (("frequencies", "frequency"), ("theta", "angle"), ("phi", "angle")):
                sample = monitor[key]
                if sample.get("kind") == "list":
                    sample["values"] = _sort_sample_values(
                        sample["values"], parameters, dimension, f"$.monitors.{key}.values"
                    )
    return result


def _validate_canonical_shell(model: Mapping[str, Any], *, binding_format: str = "legacy-jcs-v1") -> None:
    """Validate the strict structural/hash trust boundary used by this projector."""

    root = _object(model, "$")
    _exact_keys(
        root,
        "$",
        required=(
            "schema",
            "id",
            "units",
            "coordinateSystem",
            "parameters",
            "materials",
            "geometry",
            "excitations",
            "boundaries",
            "monitors",
            "studies",
        ),
        optional=("selections",),
    )
    schema = _object(root["schema"], "$.schema")
    _exact_keys(schema, "$.schema", required=("name", "version"))
    if schema.get("name") != CANONICAL_SCHEMA_NAME or schema.get("version") != CANONICAL_SCHEMA_VERSION:
        raise CanonicalComsolProjectionError(
            [_issue("$.schema", "enum", "canonical_schema", "must be metaclaw.canonical_simulation version 1.0")]
        )
    _identifier(root["id"], "$.id")
    units = _object(root["units"], "$.units")
    _exact_keys(units, "$.units", required=_CANONICAL_UNITS)
    if dict(units) != _CANONICAL_UNITS:
        raise CanonicalComsolProjectionError(
            [_issue("$.units", "unit", "canonical_units", "must match canonical schema 1.0 units exactly")]
        )
    if root["coordinateSystem"] != "right_handed_z_up":
        raise CanonicalComsolProjectionError(
            [_issue("$.coordinateSystem", "enum", "coordinate_system", "must be right_handed_z_up")]
        )

    collections = {
        name: _array(root[name], f"$.{name}", maximum=_LIMITS[name])
        for name in ("parameters", "materials", "geometry", "excitations", "boundaries", "monitors", "studies")
    }
    collections["selections"] = _array(
        root.get("selections", []),
        "$.selections",
        maximum=_LIMITS["selections"],
    )
    if not collections["geometry"] or not collections["studies"]:
        raise CanonicalComsolProjectionError(
            [_issue("$", "range", "canonical_model", "geometry and studies must be nonempty")]
        )

    global_ids: Dict[str, str] = {}
    for collection_name, values in collections.items():
        for index, value in enumerate(values):
            item = _object(value, f"$.{collection_name}[{index}]")
            identifier = _identifier(item.get("id"), f"$.{collection_name}[{index}].id")
            folded = identifier.casefold()
            if folded in global_ids:
                raise CanonicalComsolProjectionError(
                    [_issue(f"$.{collection_name}[{index}].id", "duplicate_id", "global_identifier", f"collides case-insensitively with {global_ids[folded]!r}")]
                )
            global_ids[folded] = identifier

    parameters: Dict[str, Mapping[str, Any]] = {}
    for index, raw in enumerate(collections["parameters"]):
        path = f"$.parameters[{index}]"
        parameter = _object(raw, path)
        _exact_keys(parameter, path, required=("id", "dimension", "value"), optional=("minimum", "maximum", "description"))
        dimension = parameter["dimension"]
        if dimension not in _PARAMETER_UNITS:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.dimension", "enum", "parameter_dimension", "is not a canonical parameter dimension")]
            )
        value = _finite(parameter["value"], f"{path}.value")
        minimum = _finite(parameter["minimum"], f"{path}.minimum") if "minimum" in parameter else None
        maximum = _finite(parameter["maximum"], f"{path}.maximum") if "maximum" in parameter else None
        if minimum is not None and maximum is not None and minimum > maximum:
            raise CanonicalComsolProjectionError(
                [_issue(path, "range", "parameter_bounds", "minimum must not exceed maximum")]
            )
        if minimum is not None and value < minimum or maximum is not None and value > maximum:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.value", "range", "parameter_bounds", "value lies outside its inclusive bounds")]
            )
        if "description" in parameter and not isinstance(parameter["description"], str):
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.description", "type", "description", "must be a string")]
            )
        parameters[str(parameter["id"]).casefold()] = parameter

    geometry_ids = {str(item["id"]).casefold() for item in collections["geometry"]}
    material_ids = {str(item["id"]).casefold() for item in collections["materials"]}
    for index, raw in enumerate(collections["geometry"]):
        path = f"$.geometry[{index}]"
        node = _object(raw, path)
        kind = node.get("kind")
        if kind == "primitive":
            _exact_keys(node, path, required=("id", "kind", "definition"), optional=("materialId", "transforms", "constructionOnly"))
            definition = _object(node["definition"], f"{path}.definition")
            primitive = definition.get("primitive")
            required_by_primitive = {
                "box": ("primitive", "size", "unit"),
                "cylinder": ("primitive", "radius", "height", "axis", "unit"),
                "sphere": ("primitive", "radius", "unit"),
                "cone": ("primitive", "bottomRadius", "topRadius", "height", "axis", "unit"),
                "sheet": ("primitive", "size", "unit"),
                "plane": ("primitive",),
            }
            if primitive not in required_by_primitive:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.definition.primitive", "enum", "primitive", "is not a canonical primitive")]
                )
            _exact_keys(definition, f"{path}.definition", required=required_by_primitive[str(primitive)])
        elif kind == "boolean":
            _exact_keys(node, path, required=("id", "kind", "operation", "operands", "keepOperands"), optional=("materialId", "transforms", "constructionOnly"))
            if node.get("operation") not in {"union", "subtract", "intersect"}:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.operation", "enum", "boolean", "must be union, subtract, or intersect")]
                )
            operands = _array(node["operands"], f"{path}.operands", maximum=_LIMITS["boolean_operands"])
            if len(operands) < 2:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.operands", "range", "boolean", "must contain at least two operands")]
                )
            for operand_index, operand in enumerate(operands):
                operand_id = _identifier(operand, f"{path}.operands[{operand_index}]")
                if operand_id.casefold() not in geometry_ids:
                    raise CanonicalComsolProjectionError(
                        [_issue(f"{path}.operands[{operand_index}]", "missing_reference", "geometry", f"unknown geometry {operand_id!r}")]
                    )
            if not isinstance(node["keepOperands"], bool):
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.keepOperands", "type", "boolean", "must be an explicit boolean")]
                )
        else:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.kind", "enum", "geometry_kind", "must be primitive or boolean")]
            )
        if "materialId" in node:
            material_id = _identifier(node["materialId"], f"{path}.materialId")
            if material_id.casefold() not in material_ids:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.materialId", "missing_reference", "material", f"unknown material {material_id!r}")]
                )
        if "constructionOnly" in node and not isinstance(node["constructionOnly"], bool):
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.constructionOnly", "type", "construction_only", "must be a boolean")]
            )
        transforms = _array(node.get("transforms", []), f"{path}.transforms", maximum=_LIMITS["transforms_per_node"])
        for transform_index, transform_raw in enumerate(transforms):
            transform_path = f"{path}.transforms[{transform_index}]"
            transform = _object(transform_raw, transform_path)
            transform_kind = transform.get("kind")
            required = {
                "translate": ("kind", "vector", "unit", "basis"),
                "rotate_axis_angle": ("kind", "axis", "angle", "unit", "basis", "pivot", "pivotUnit"),
                "rotate_euler": ("kind", "angles", "convention", "unit", "basis", "pivot", "pivotUnit"),
                "scale": ("kind", "factors", "basis", "pivot", "pivotUnit"),
            }.get(str(transform_kind))
            if required is None:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{transform_path}.kind", "enum", "transform", "is not a canonical transform")]
                )
            _exact_keys(transform, transform_path, required=required)
            if transform.get("basis") != "project":
                raise CanonicalComsolProjectionError(
                    [_issue(f"{transform_path}.basis", "enum", "transform_basis", "must be project")]
                )
    _topological_geometry(collections["geometry"])

    for index, raw in enumerate(collections["selections"]):
        path = f"$.selections[{index}]"
        selection = _object(raw, path)
        _exact_keys(
            selection,
            path,
            required=(
                "id",
                "version",
                "entityKind",
                "entityDimension",
                "scope",
                "selector",
                "expectedCardinality",
            ),
            optional=("ownerGeometryIds", "topologyFingerprint"),
        )
        if selection.get("version") != "1.0":
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.version", "enum", "selection_version", "must be 1.0")]
            )
        if selection.get("entityKind") != "face" or selection.get("entityDimension") != 2:
            raise CanonicalComsolProjectionError(
                [_issue(path, "dimension", "selection_entity", "selection version 1.0 requires face entities of topological dimension 2")]
            )
        expected = selection.get("expectedCardinality")
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1 or expected > 1_000_000:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.expectedCardinality", "range", "selection_cardinality", "must be an integer from 1 through 1,000,000")]
            )
        scope = selection.get("scope")
        owners = selection.get("ownerGeometryIds")
        if scope == "geometry":
            owner_values = _array(owners, f"{path}.ownerGeometryIds", maximum=1024)
            if not owner_values:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.ownerGeometryIds", "range", "selection_owners", "must be nonempty for geometry scope")]
                )
            seen_owners: set[str] = set()
            for owner_index, owner_raw in enumerate(owner_values):
                owner = _identifier(owner_raw, f"{path}.ownerGeometryIds[{owner_index}]")
                owner_key = owner.casefold()
                if owner_key not in geometry_ids:
                    raise CanonicalComsolProjectionError(
                        [_issue(f"{path}.ownerGeometryIds[{owner_index}]", "missing_reference", "selection_owner", f"unknown geometry {owner!r}")]
                    )
                if owner_key in seen_owners:
                    raise CanonicalComsolProjectionError(
                        [_issue(f"{path}.ownerGeometryIds[{owner_index}]", "inconsistent", "selection_owner", "duplicates an earlier owner")]
                    )
                seen_owners.add(owner_key)
        elif scope == "computational_domain":
            if owners is not None:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.ownerGeometryIds", "inconsistent", "selection_owners", "must be omitted for computational_domain scope")]
                )
        else:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.scope", "enum", "selection_scope", "must be geometry or computational_domain")]
            )

        selector = _object(selection.get("selector"), f"{path}.selector")
        selector_kind = selector.get("kind")
        if selector_kind == "all_boundary_faces":
            _exact_keys(selector, f"{path}.selector", required=("kind",))
        elif selector_kind == "axis_extremum":
            _exact_keys(
                selector,
                f"{path}.selector",
                required=("kind", "axis", "extremum", "coordinateFrame", "tolerance"),
            )
            if selector.get("axis") not in {"x", "y", "z"} or selector.get("extremum") not in {"minimum", "maximum"} or selector.get("coordinateFrame") != "project":
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.selector", "enum", "selection_selector", "axis_extremum requires x/y/z, minimum/maximum, and project coordinates")]
                )
            tolerance = _object(selector.get("tolerance"), f"{path}.selector.tolerance")
            _exact_keys(tolerance, f"{path}.selector.tolerance", required=("value", "unit"))
            if tolerance.get("unit") != "mm" or _resolve_scalar(tolerance.get("value"), dimension="length", parameters=parameters, path=f"{path}.selector.tolerance.value") <= 0:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.selector.tolerance", "range", "selection_tolerance", "must be positive and use mm")]
                )
        elif selector_kind == "normal":
            _exact_keys(
                selector,
                f"{path}.selector",
                required=("kind", "direction", "coordinateFrame", "angularTolerance"),
            )
            direction = _array(selector.get("direction"), f"{path}.selector.direction")
            if len(direction) != 3:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.selector.direction", "type", "selection_normal", "must have three components")]
                )
            direction_values = [
                _finite(value, f"{path}.selector.direction[{axis}]")
                for axis, value in enumerate(direction)
            ]
            if abs(math.sqrt(sum(value * value for value in direction_values)) - 1.0) > 1e-9 or selector.get("coordinateFrame") != "project":
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.selector", "range", "selection_normal", "requires a unit direction in project coordinates")]
                )
            tolerance = _object(selector.get("angularTolerance"), f"{path}.selector.angularTolerance")
            _exact_keys(tolerance, f"{path}.selector.angularTolerance", required=("value", "unit"))
            tolerance_value = _resolve_scalar(tolerance.get("value"), dimension="angle", parameters=parameters, path=f"{path}.selector.angularTolerance.value")
            if tolerance.get("unit") != "deg" or tolerance_value <= 0 or tolerance_value > 180:
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.selector.angularTolerance", "range", "selection_tolerance", "must be in (0, 180] deg")]
                )
        else:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.selector.kind", "enum", "selection_selector", "must be all_boundary_faces, axis_extremum, or normal")]
            )

        if "topologyFingerprint" in selection:
            fingerprint = _object(selection["topologyFingerprint"], f"{path}.topologyFingerprint")
            _exact_keys(fingerprint, f"{path}.topologyFingerprint", required=("algorithm", "digest"))
            if fingerprint.get("algorithm") != "sha256" or not isinstance(fingerprint.get("digest"), str) or not _SHA256_RE.fullmatch(str(fingerprint.get("digest"))):
                raise CanonicalComsolProjectionError(
                    [_issue(f"{path}.topologyFingerprint", "type", "selection_fingerprint", "must be a lowercase SHA-256 digest")]
                )

    # Validate all remaining values are strict JSON and bounded before hashing.
    encoded = (_jcs_serialize(root) if binding_format == "legacy-jcs-v1" else yaml_dumps(dict(root), sort_keys=True)).encode("utf-8")
    if len(encoded) > MAX_CANONICAL_BYTES:
        raise CanonicalComsolProjectionError(
            [_issue("$", "range", "canonical_bytes", f"canonical model exceeds {MAX_CANONICAL_BYTES} encoded bytes")]
        )


def canonical_model_jcs(model: Mapping[str, Any]) -> str:
    """Return the TypeScript-compatible normalized RFC 8785/JCS document."""

    _validate_canonical_shell(model)
    return _jcs_serialize(_canonicalize_model(model))


def canonical_model_yaml_sha256(model: Mapping[str, Any]) -> str:
    _validate_canonical_shell(model, binding_format=CANONICAL_MODEL_BINDING)
    return canonical_data_sha256(_canonicalize_model(model), "canonical-model")


def canonical_model_jcs_sha256(model: Mapping[str, Any]) -> str:
    """Return the canonical simulation SHA-256 used by the TS control plane."""

    return hashlib.sha256(canonical_model_jcs(model).encode("utf-8")).hexdigest()


def _jcs_sha256(value: Any) -> str:
    return hashlib.sha256(_jcs_serialize(value).encode("utf-8")).hexdigest()


def _safe_tag(prefix: str, identifier: str, discriminator: str = "") -> str:
    raw = f"{prefix}_{identifier}{discriminator}"
    if len(raw) <= 63:
        return raw
    digest = hashlib.sha256(raw.encode("ascii")).hexdigest()[:12]
    return raw[: 63 - 13] + "_" + digest


def _number(value: float) -> str:
    return _ecmascript_number(value)


def _scalar_expression(
    value: Any,
    *,
    dimension: str,
    parameters: Mapping[str, Mapping[str, Any]],
    parameter_tags: Mapping[str, str],
    path: str,
    with_unit: bool = True,
) -> str:
    resolved = _resolve_scalar(value, dimension=dimension, parameters=parameters, path=path)
    if isinstance(value, Mapping):
        expression = parameter_tags[str(value["parameterId"]).casefold()]
    else:
        expression = _number(resolved)
        unit = _PARAMETER_UNITS[dimension]
        if with_unit and unit != "1":
            expression += f"[{unit}]"
    return expression


def _resolved_sampling_signature(
    sampling: Mapping[str, Any],
    *,
    dimension: str,
    parameters: Mapping[str, Mapping[str, Any]],
    path: str,
) -> Tuple[Any, ...]:
    kind = sampling.get("kind")
    unit = "GHz" if dimension == "frequency" else "deg"
    if sampling.get("unit") != unit:
        raise CanonicalComsolProjectionError(
            [_issue(f"{path}.unit", "unit", "sampling", f"must be {unit}")]
        )
    if kind == "single":
        return ("single", _resolve_scalar(sampling.get("value"), dimension=dimension, parameters=parameters, path=f"{path}.value"))
    if kind == "list":
        values = _array(sampling.get("values"), f"{path}.values")
        return ("list", *(
            _resolve_scalar(value, dimension=dimension, parameters=parameters, path=f"{path}.values[{index}]")
            for index, value in enumerate(values)
        ))
    if kind in {"linear", "log"}:
        points = sampling.get("points")
        if isinstance(points, bool) or not isinstance(points, int) or points < 2:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.points", "range", "sampling", "must be an integer of at least 2")]
            )
        return (
            kind,
            _resolve_scalar(sampling.get("start"), dimension=dimension, parameters=parameters, path=f"{path}.start"),
            _resolve_scalar(sampling.get("stop"), dimension=dimension, parameters=parameters, path=f"{path}.stop"),
            points,
        )
    raise CanonicalComsolProjectionError(
        [_issue(f"{path}.kind", "enum", "sampling", "is not a supported canonical sampling kind")]
    )


def _frequency_expression(
    sampling: Mapping[str, Any],
    *,
    parameters: Mapping[str, Mapping[str, Any]],
    parameter_tags: Mapping[str, str],
    path: str,
) -> str:
    kind = sampling.get("kind")
    if kind == "single":
        return _scalar_expression(
            sampling.get("value"), dimension="frequency", parameters=parameters,
            parameter_tags=parameter_tags, path=f"{path}.value"
        )
    if kind == "list":
        values = _array(sampling.get("values"), f"{path}.values")
        if not values:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.values", "range", "frequency_sampling", "must be nonempty")]
            )
        return " ".join(
            _scalar_expression(
                value, dimension="frequency", parameters=parameters,
                parameter_tags=parameter_tags, path=f"{path}.values[{index}]"
            )
            for index, value in enumerate(values)
        )
    if kind == "linear":
        points = sampling.get("points")
        if isinstance(points, bool) or not isinstance(points, int) or points < 2 or points > 1_000_000:
            raise CanonicalComsolProjectionError(
                [_issue(f"{path}.points", "range", "frequency_sampling", "must be an integer from 2 through 1,000,000")]
            )
        start = _scalar_expression(
            sampling.get("start"), dimension="frequency", parameters=parameters,
            parameter_tags=parameter_tags, path=f"{path}.start"
        )
        stop = _scalar_expression(
            sampling.get("stop"), dimension="frequency", parameters=parameters,
            parameter_tags=parameter_tags, path=f"{path}.stop"
        )
        return f"range({start},({stop}-{start})/{points - 1},{stop})"
    raise CanonicalComsolProjectionError(
        [_issue(f"{path}.kind", "unsupported", "frequency_sampling", "COMSOL projection supports single, list, and linear frequency sampling only")]
    )


def _linear_angle_range(
    sampling: Mapping[str, Any],
    *,
    parameters: Mapping[str, Mapping[str, Any]],
    path: str,
    minimum: float,
    maximum: float,
    exclude_stop: Optional[float] = None,
) -> Dict[str, float]:
    signature = _resolved_sampling_signature(
        sampling, dimension="angle", parameters=parameters, path=path
    )
    if signature[0] != "linear":
        raise CanonicalComsolProjectionError(
            [_issue(f"{path}.kind", "unsupported", "far_field_angular_sampling", "must be linear for exact COMSOL angular contract")]
        )
    _, start, stop, points = signature
    if start < minimum or stop > maximum or start > stop:
        raise CanonicalComsolProjectionError(
            [_issue(path, "range", "far_field_angular_sampling", f"must satisfy {minimum} <= start <= stop <= {maximum}")]
        )
    if exclude_stop is not None and stop >= exclude_stop:
        raise CanonicalComsolProjectionError(
            [_issue(f"{path}.stop", "range", "far_field_angular_sampling", f"must be below {exclude_stop} to avoid duplicate endpoint")]
        )
    step = (stop - start) / (points - 1)
    if step <= 0.0:
        raise CanonicalComsolProjectionError(
            [_issue(path, "range", "far_field_angular_sampling", "must have positive angular step")]
        )
    return {"start": start, "stop": stop, "step": step}


def _material_values(
    material: Mapping[str, Any],
    *,
    parameters: Mapping[str, Mapping[str, Any]],
    parameter_tags: Mapping[str, str],
    path: str,
) -> Tuple[str, str, str, List[Dict[str, str]]]:
    issues: List[Dict[str, str]] = []
    kind = material.get("kind")
    if kind not in COMSOL_CANONICAL_CAPABILITIES["materials"]["kinds"]:
        issues.append(_issue(f"{path}.kind", "unsupported", f"material_kind:{kind}", f"material kind {kind!r} is unsupported"))
        return "", "", "", issues
    if material.get("density") is not None:
        issues.append(_issue(f"{path}.density", "lossy", "material:density", "COMSOL EM builder would discard density"))
    electromagnetic = material.get("electromagnetic")
    if kind == "vacuum":
        if electromagnetic is None:
            return "1", "1", "0[S/m]", issues
        issues.append(_issue(f"{path}.electromagnetic", "inconsistent", "material:vacuum_contract", "canonical vacuum constants are defined by the contract and electromagnetic must be omitted"))
        return "", "", "", issues
    if not isinstance(electromagnetic, Mapping):
        issues.append(_issue(f"{path}.electromagnetic", "unsupported", "material:electromagnetic", "explicit scalar EM properties are required"))
        return "", "", "", issues
    for field in ("electricLossTangent", "magneticLossTangent", "frequencyValidity"):
        if field in electromagnetic:
            issues.append(_issue(f"{path}.electromagnetic.{field}", "lossy", f"material:{field}", "COMSOL project builder has no exact mapping"))

    def property_expression(field: str, dimension: str, unit: str, default: Optional[str]) -> str:
        raw = electromagnetic.get(field)
        if raw is None:
            if default is None:
                issues.append(_issue(f"{path}.electromagnetic.{field}", "unsupported", f"material:{field}", "explicit scalar property is required"))
                return ""
            return default
        if not isinstance(raw, Mapping) or raw.get("representation") != "scalar" or raw.get("unit") != unit:
            issues.append(_issue(f"{path}.electromagnetic.{field}", "lossy", f"material:{field}", f"requires scalar representation with unit {unit}"))
            return ""
        return _scalar_expression(
            raw.get("value"), dimension=dimension, parameters=parameters,
            parameter_tags=parameter_tags, path=f"{path}.electromagnetic.{field}.value"
        )

    epsilon = property_expression("relativePermittivity", "dimensionless", "1", "1" if kind == "vacuum" else None)
    mu = property_expression("relativePermeability", "dimensionless", "1", "1")
    sigma = property_expression("conductivity", "conductivity", "S/m", "0[S/m]")
    if kind == "vacuum" and (epsilon != "1" or mu != "1" or sigma != "0[S/m]"):
        issues.append(_issue(path, "inconsistent", "material:vacuum", "vacuum must lower to exact epsilon_r=1, mu_r=1, sigma=0 S/m"))
    return epsilon, mu, sigma, issues


def _project_canonical_payload(
    model: Mapping[str, Any],
    canonical_sha256: str,
    *, binding_format: str = "legacy-jcs-v1",
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, str]]]:
    issues: List[Dict[str, str]] = []
    parameters = _parameter_lookup(model)
    parameter_tags = {
        key: _safe_tag("p", str(value["id"])) for key, value in parameters.items()
    }
    geometry_by_id = {str(node["id"]).casefold(): node for node in model["geometry"]}
    selection_by_id = {
        str(item["id"]).casefold(): item for item in model.get("selections", [])
    }
    material_by_id = {str(item["id"]).casefold(): item for item in model["materials"]}
    excitation_by_id = {str(item["id"]).casefold(): item for item in model["excitations"]}
    boundary_by_id = {str(item["id"]).casefold(): item for item in model["boundaries"]}
    monitor_by_id = {str(item["id"]).casefold(): item for item in model["monitors"]}

    if len(model["studies"]) != 1:
        issues.append(_issue("$.studies", "unsupported", "study_count", "COMSOL projection requires exactly one study"))
        return {}, {}, issues
    study = model["studies"][0]
    if study.get("kind") != "frequency_domain_em":
        issues.append(_issue("$.studies[0].kind", "unsupported", f"study:{study.get('kind')}", "only frequency_domain_em is supported"))
    if len(study.get("excitationIds", [])) != 1:
        issues.append(_issue("$.studies[0].excitationIds", "unsupported", "source_count", "exactly one plane-wave source is required"))
    source: Optional[Mapping[str, Any]] = None
    if len(study.get("excitationIds", [])) == 1:
        source_id = str(study["excitationIds"][0]).casefold()
        source = excitation_by_id.get(source_id)
        if source is None:
            issues.append(_issue("$.studies[0].excitationIds[0]", "missing_reference", "excitation", "references an unknown excitation"))
        elif source.get("kind") != "plane_wave":
            issues.append(_issue("$.studies[0].excitationIds[0]", "unsupported", f"excitation:{source.get('kind')}", "COMSOL projection supports only a plane wave"))
    if set(str(item).casefold() for item in study.get("excitationIds", [])) != set(excitation_by_id):
        issues.append(_issue("$.excitations", "lossy", "unreferenced_excitations", "every canonical excitation must belong to the single projected study"))

    canonical_order = _topological_geometry(model["geometry"])
    consumers: Dict[str, int] = {key: 0 for key in geometry_by_id}
    for node in canonical_order:
        if node.get("kind") == "boolean":
            for operand in node.get("operands", []):
                key = str(operand).casefold()
                consumers[key] = consumers.get(key, 0) + 1
    for key, count in consumers.items():
        if count > 1:
            issues.append(_issue(f"$.geometry[{geometry_by_id[key]['id']}]", "unsupported", "shared_boolean_operand", "COMSOL builder consumes geometry operands and cannot preserve DAG fan-out"))

    terminal_ids = {
        key for key, count in consumers.items() if count == 0
    }
    study_geometry = {str(item).casefold() for item in study.get("geometryIds", [])}
    if terminal_ids != study_geometry:
        issues.append(_issue("$.studies[0].geometryIds", "lossy", "terminal_geometry", "must contain every and only unconsumed terminal geometry node"))

    final_tags = {key: _safe_tag("g", str(node["id"])) for key, node in geometry_by_id.items()}
    geometry_nodes: List[Dict[str, Any]] = []
    id_map: Dict[str, Any] = {
        "parameters": {value["id"]: parameter_tags[key] for key, value in parameters.items()},
        "geometry": {node["id"]: final_tags[key] for key, node in geometry_by_id.items()},
        "selections": {},
        "materials": {},
        "excitations": {},
        "boundaries": {},
        "monitors": {},
        "study": {study.get("id", "unknown"): "std1"},
    }

    for node_index, node in enumerate(canonical_order):
        path = f"$.geometry[{node_index}]"
        key = str(node["id"]).casefold()
        transforms = node.get("transforms", [])
        base_tag = final_tags[key] if not transforms else _safe_tag("gb", str(node["id"]))
        if node.get("kind") == "primitive":
            definition = node.get("definition", {})
            primitive = definition.get("primitive")
            if primitive not in {"box", "cylinder", "sphere"}:
                issues.append(_issue(f"{path}.definition.primitive", "unsupported", f"primitive:{primitive}", f"COMSOL builder has no exact {primitive!r} lowering"))
                continue
            if definition.get("unit") != "mm":
                issues.append(_issue(f"{path}.definition.unit", "unit", "geometry_unit", "must be mm"))
                continue
            if primitive == "box":
                size = definition.get("size")
                if not isinstance(size, list) or len(size) != 3:
                    issues.append(_issue(f"{path}.definition.size", "type", "box", "must have three size values"))
                    continue
                geometry_nodes.append({
                    "id": base_tag,
                    "kind": "block",
                    "label": str(node["id"]),
                    "size": [
                        _scalar_expression(value, dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{path}.definition.size[{index}]")
                        for index, value in enumerate(size)
                    ],
                    "position": ["0[mm]", "0[mm]", "0[mm]"],
                    "base": "center",
                })
            elif primitive == "sphere":
                geometry_nodes.append({
                    "id": base_tag,
                    "kind": "sphere",
                    "label": str(node["id"]),
                    "radius": _scalar_expression(definition.get("radius"), dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{path}.definition.radius"),
                    "position": ["0[mm]", "0[mm]", "0[mm]"],
                })
            else:
                axis_name = definition.get("axis")
                axis_vectors = {"x": ["1", "0", "0"], "y": ["0", "1", "0"], "z": ["0", "0", "1"]}
                if axis_name not in axis_vectors:
                    issues.append(_issue(f"{path}.definition.axis", "enum", "cylinder_axis", "must be x, y, or z"))
                    continue
                height = _scalar_expression(definition.get("height"), dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{path}.definition.height")
                position = ["0[mm]", "0[mm]", "0[mm]"]
                position[{"x": 0, "y": 1, "z": 2}[str(axis_name)]] = f"-({height})/2"
                geometry_nodes.append({
                    "id": base_tag,
                    "kind": "cylinder",
                    "label": str(node["id"]),
                    "radius": _scalar_expression(definition.get("radius"), dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{path}.definition.radius"),
                    "height": height,
                    "position": position,
                    "axis": axis_vectors[str(axis_name)],
                })
        else:
            if node.get("keepOperands") is not False:
                issues.append(_issue(f"{path}.keepOperands", "lossy", "boolean:keep_operands", "COMSOL builder cannot preserve consumed operands"))
                continue
            operation = node.get("operation")
            operands = [final_tags[str(item).casefold()] for item in node.get("operands", [])]
            if operation == "subtract":
                geometry_nodes.append({"id": base_tag, "kind": "subtract", "label": str(node["id"]), "base": operands[0], "tools": operands[1:], "keep_interior_boundaries": False})
            elif operation in {"union", "intersect"}:
                geometry_nodes.append({"id": base_tag, "kind": operation, "label": str(node["id"]), "inputs": operands, "keep_interior_boundaries": False})
            else:
                issues.append(_issue(f"{path}.operation", "unsupported", f"boolean:{operation}", "unsupported boolean operation"))
                continue

        input_tag = base_tag
        for transform_index, transform in enumerate(transforms):
            transform_path = f"{path}.transforms[{transform_index}]"
            is_last = transform_index == len(transforms) - 1
            output_tag = final_tags[key] if is_last else _safe_tag("gt", str(node["id"]), f"_{transform_index + 1}")
            kind = transform.get("kind")
            if kind == "translate":
                if transform.get("unit") != "mm" or transform.get("basis") != "project":
                    issues.append(_issue(transform_path, "lossy", "transform:translate", "requires mm in project basis"))
                    break
                geometry_nodes.append({"id": output_tag, "kind": "translate", "label": f"{node['id']} translate {transform_index + 1}", "input": input_tag, "vector": [
                    _scalar_expression(value, dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{transform_path}.vector[{index}]")
                    for index, value in enumerate(transform.get("vector", []))
                ]})
            elif kind == "rotate_axis_angle":
                if transform.get("unit") != "deg" or transform.get("pivotUnit") != "mm" or transform.get("basis") != "project":
                    issues.append(_issue(transform_path, "lossy", "transform:rotate_axis_angle", "requires deg/mm in project basis"))
                    break
                axis = transform.get("axis")
                if not isinstance(axis, list) or len(axis) != 3:
                    issues.append(_issue(f"{transform_path}.axis", "type", "rotation_axis", "must have three numeric components"))
                    break
                resolved_axis = [_finite(value, f"{transform_path}.axis[{index}]") for index, value in enumerate(axis)]
                norm = math.sqrt(sum(value * value for value in resolved_axis))
                if abs(norm - 1.0) > 1e-9:
                    issues.append(_issue(f"{transform_path}.axis", "range", "rotation_axis", "must be a unit vector within 1e-9"))
                    break
                geometry_nodes.append({"id": output_tag, "kind": "rotate", "label": f"{node['id']} rotate {transform_index + 1}", "input": input_tag, "axis": [_number(value) for value in resolved_axis], "angle": _scalar_expression(transform.get("angle"), dimension="angle", parameters=parameters, parameter_tags=parameter_tags, path=f"{transform_path}.angle"), "center": [
                    _scalar_expression(value, dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{transform_path}.pivot[{index}]")
                    for index, value in enumerate(transform.get("pivot", []))
                ]})
            elif kind == "scale":
                factors = transform.get("factors")
                if transform.get("pivotUnit") != "mm" or transform.get("basis") != "project" or not isinstance(factors, list) or len(factors) != 3:
                    issues.append(_issue(transform_path, "lossy", "transform:scale", "requires three factors and an mm pivot in project basis"))
                    break
                resolved = [_resolve_scalar(value, dimension="dimensionless", parameters=parameters, path=f"{transform_path}.factors[{index}]") for index, value in enumerate(factors)]
                if any(value <= 0.0 for value in resolved):
                    issues.append(_issue(f"{transform_path}.factors", "lossy", "negative_scale", "all factors must be positive; reflections are unsupported"))
                    break
                geometry_nodes.append({"id": output_tag, "kind": "scale", "label": f"{node['id']} scale {transform_index + 1}", "input": input_tag, "factors": [
                    _scalar_expression(value, dimension="dimensionless", parameters=parameters, parameter_tags=parameter_tags, path=f"{transform_path}.factors[{index}]", with_unit=False)
                    for index, value in enumerate(factors)
                ], "center": [
                    _scalar_expression(value, dimension="length", parameters=parameters, parameter_tags=parameter_tags, path=f"{transform_path}.pivot[{index}]")
                    for index, value in enumerate(transform.get("pivot", []))
                ]})
            else:
                issues.append(_issue(f"{transform_path}.kind", "unsupported", f"transform:{kind}", "COMSOL builder supports translate, axis-angle rotate, and positive scale only"))
                break
            input_tag = output_tag

    selection_tags = {
        key: _safe_tag("sel", str(selection["id"]))
        for key, selection in selection_by_id.items()
    }
    selection_payloads: List[Dict[str, Any]] = []
    for selection_index, selection in enumerate(model.get("selections", [])):
        path = f"$.selections[{selection_index}]"
        selection_key = str(selection["id"]).casefold()
        id_map["selections"][selection["id"]] = selection_tags[selection_key]
        if selection.get("version") != "1.0":
            issues.append(_issue(f"{path}.version", "unsupported", f"selection_version:{selection.get('version')}", "COMSOL projector supports selection version 1.0 only"))
        if selection.get("entityKind") != "face" or selection.get("entityDimension") != 2:
            issues.append(_issue(path, "lossy", "selection_entity:face", "COMSOL canonical selection lowering requires face entities of topological dimension 2"))
        selector = selection.get("selector")
        selector_kind = selector.get("kind") if isinstance(selector, Mapping) else None
        if selector_kind != "all_boundary_faces":
            issues.append(_issue(f"{path}.selector.kind", "unsupported", f"selection_selector:{selector_kind}", "only all_boundary_faces has retained COMSOL 6.2 construction and exact readback evidence"))
        if selection.get("topologyFingerprint") is not None:
            issues.append(_issue(f"{path}.topologyFingerprint", "lossy", "selection_topology_fingerprint", "canonical topology fingerprint serialization is not defined by retained COMSOL 6.2 evidence"))
        expected_cardinality = selection.get("expectedCardinality")
        if isinstance(expected_cardinality, bool) or not isinstance(expected_cardinality, int) or expected_cardinality < 1 or expected_cardinality > 1_000_000:
            issues.append(_issue(f"{path}.expectedCardinality", "range", "selection_expected_cardinality", "must be an integer from 1 through 1,000,000"))

        scope = selection.get("scope")
        owner_outputs: List[str] = []
        if scope == "geometry":
            raw_owners = selection.get("ownerGeometryIds")
            if not isinstance(raw_owners, list) or not raw_owners:
                issues.append(_issue(f"{path}.ownerGeometryIds", "type", "selection_owner", "geometry-scoped selection requires at least one owner"))
            else:
                for owner_index, owner in enumerate(raw_owners):
                    owner_key = str(owner).casefold()
                    if owner_key not in terminal_ids:
                        issues.append(_issue(f"{path}.ownerGeometryIds[{owner_index}]", "unsupported", "selection_owner_terminal", "COMSOL builder can prove ownership only for terminal geometry outputs retained in the finalized geometry"))
                    elif owner_key in final_tags:
                        owner_outputs.append(final_tags[owner_key])
        elif scope != "computational_domain":
            issues.append(_issue(f"{path}.scope", "unsupported", f"selection_scope:{scope}", "selection scope must be geometry or computational_domain"))

        if (
            selector_kind == "all_boundary_faces"
            and selection.get("topologyFingerprint") is None
            and isinstance(expected_cardinality, int)
            and not isinstance(expected_cardinality, bool)
            and 1 <= expected_cardinality <= 1_000_000
            and scope in {"geometry", "computational_domain"}
            and (scope != "geometry" or owner_outputs)
        ):
            selection_payload: Dict[str, Any] = {
                "id": selection_tags[selection_key],
                "label": str(selection["id"]),
                "kind": "all_boundary_faces",
                "scope": scope,
                "entity_dimension": 2,
                "expected_cardinality": expected_cardinality,
            }
            if scope == "geometry":
                selection_payload["owner_outputs"] = owner_outputs
            selection_payloads.append(selection_payload)

    material_payloads: List[Dict[str, Any]] = []
    background_material_id: Optional[str] = None
    non_pml_vacuum_materials: List[str] = []
    pml_targets = {
        str(target).casefold()
        for boundary_id in study.get("boundaryIds", [])
        for boundary in [boundary_by_id.get(str(boundary_id).casefold())]
        if boundary is not None and boundary.get("kind") == "pml"
        for target in boundary.get("targetGeometryIds", [])
    }
    for output_key in sorted(terminal_ids):
        node = geometry_by_id[output_key]
        material_id_raw = node.get("materialId")
        if not isinstance(material_id_raw, str):
            issues.append(_issue(f"$.geometry[{node['id']}].materialId", "unsupported", "terminal_material", "every COMSOL terminal solid requires an explicit material"))
            continue
        material = material_by_id.get(material_id_raw.casefold())
        if material is None:
            issues.append(_issue(f"$.geometry[{node['id']}].materialId", "missing_reference", "material", f"unknown material {material_id_raw!r}"))
            continue
        epsilon, mu, sigma, material_issues = _material_values(
            material, parameters=parameters, parameter_tags=parameter_tags,
            path=f"$.materials[{material['id']}]"
        )
        issues.extend(material_issues)
        lowered_material_id = _safe_tag("m", f"{material['id']}_{node['id']}")
        id_map["materials"][f"{material['id']}@{node['id']}"] = lowered_material_id
        material_payloads.append({
            "id": lowered_material_id,
            "label": f"{material.get('name', material['id'])} on {node['id']}",
            "selection": final_tags[output_key],
            "relative_permittivity": epsilon,
            "relative_permeability": mu,
            "electric_conductivity": sigma,
        })
        if material.get("kind") == "vacuum" and output_key not in pml_targets:
            non_pml_vacuum_materials.append(lowered_material_id)
    if len(non_pml_vacuum_materials) == 1:
        background_material_id = non_pml_vacuum_materials[0]
    elif source is not None:
        issues.append(_issue("$.materials", "inconsistent", "plane_wave_background", "exactly one non-PML terminal vacuum domain is required for the COMSOL scattered-field plane wave"))

    rf_boundaries: List[Dict[str, Any]] = []
    selected_boundary_ids = {str(item).casefold() for item in study.get("boundaryIds", [])}
    if selected_boundary_ids != set(boundary_by_id):
        issues.append(_issue("$.boundaries", "lossy", "unreferenced_boundaries", "every canonical boundary must belong to the single projected study"))
    pec_count = 0
    has_open_boundary = False
    for boundary_id in study.get("boundaryIds", []):
        boundary = boundary_by_id.get(str(boundary_id).casefold())
        if boundary is None:
            issues.append(_issue("$.studies[0].boundaryIds", "missing_reference", "boundary", f"unknown boundary {boundary_id!r}"))
            continue
        kind = boundary.get("kind")
        if kind == "pml":
            issues.append(_issue(f"$.boundaries[{boundary['id']}].layers", "lossy", "boundary:pml_layers", "explicit canonical PML layer count has no COMSOL builder mapping"))
            continue
        if kind not in {"pec", "radiation"}:
            issues.append(_issue(f"$.boundaries[{boundary['id']}].kind", "unsupported", f"boundary:{kind}", "COMSOL projector supports only PEC/radiation request contracts; PML layers remain lossy"))
            continue
        if boundary.get("targetGeometryIds") is not None:
            targets = boundary.get("targetGeometryIds")
            primitive: Any = None
            if isinstance(targets, list) and len(targets) == 1:
                target = geometry_by_id.get(str(targets[0]).casefold())
                primitive = target.get("definition", {}).get("primitive") if isinstance(target, Mapping) else None
            issues.append(_issue(f"$.boundaries[{boundary['id']}].targetGeometryIds", "unsupported", f"legacy_surface_target:{primitive}", "COMSOL canonical projection requires a versioned named face selection; legacy sheet/plane geometry has no retained exact topology readback contract"))
            continue
        target_selection_ids = boundary.get("targetSelectionIds")
        if not isinstance(target_selection_ids, list) or len(target_selection_ids) != 1:
            issues.append(_issue(f"$.boundaries[{boundary['id']}].targetSelectionIds", "unsupported", "boundary_selection_count", "exactly one named face selection is required by the evidence-bound COMSOL boundary lowering"))
            continue
        selection_id = str(target_selection_ids[0])
        selection_key = selection_id.casefold()
        selection = selection_by_id.get(selection_key)
        if selection is None:
            issues.append(_issue(f"$.boundaries[{boundary['id']}].targetSelectionIds[0]", "missing_reference", "boundary_selection", f"unknown selection {selection_id!r}"))
            continue
        if selection.get("selector", {}).get("kind") != "all_boundary_faces" or selection.get("topologyFingerprint") is not None:
            # The selection-specific issue above is authoritative. Avoid
            # emitting a boundary that could outlive a rejected selection.
            continue
        if kind == "pec":
            pec_count += 1
            lowered_boundary_id = "pec1"
        else:
            has_open_boundary = True
            lowered_boundary_id = _safe_tag("b", str(boundary["id"]))
        id_map["boundaries"][boundary["id"]] = lowered_boundary_id
        boundary_payload: Dict[str, Any] = {
            "id": lowered_boundary_id,
            "kind": kind,
            "label": str(boundary["id"]),
            "selection": selection_tags[selection_key],
        }
        if kind == "radiation":
            boundary_payload.update({"wave_type": "plane_wave", "order": "first"})
        rf_boundaries.append(boundary_payload)
    if not has_open_boundary:
        issues.append(_issue("$.studies[0].boundaryIds", "unsupported", "explicit_open_boundary", "COMSOL EMW has an automatic PEC default; one explicit canonical radiation selection (or a future exact PML mapping) is required to avoid inventing open-region physics"))
    if pec_count > 1:
        issues.append(_issue("$.studies[0].boundaryIds", "unsupported", "pec_boundary_count", "COMSOL builder supports at most one explicit PEC feature"))

    monitor_payloads: List[Dict[str, Any]] = []
    selected_monitor_ids = {str(item).casefold() for item in study.get("monitorIds", [])}
    if selected_monitor_ids != set(monitor_by_id):
        issues.append(_issue("$.monitors", "lossy", "unreferenced_monitors", "every canonical monitor must belong to the single projected study"))
    study_frequency = study.get("frequencies")
    if not isinstance(study_frequency, Mapping):
        issues.append(_issue("$.studies[0].frequencies", "type", "frequency_sampling", "frequency_domain_em requires frequency sampling"))
        study_signature: Optional[Tuple[Any, ...]] = None
    else:
        study_signature = _resolved_sampling_signature(study_frequency, dimension="frequency", parameters=parameters, path="$.studies[0].frequencies")
        if study_signature[0] == "log":
            issues.append(_issue("$.studies[0].frequencies.kind", "unsupported", "frequency_sampling:log", "exact COMSOL log sampling syntax is not retained in the 6.2 evidence set"))
    has_far_field = False
    for monitor_id in study.get("monitorIds", []):
        monitor = monitor_by_id.get(str(monitor_id).casefold())
        if monitor is None:
            issues.append(_issue("$.studies[0].monitorIds", "missing_reference", "monitor", f"unknown monitor {monitor_id!r}"))
            continue
        path = f"$.monitors[{monitor['id']}]"
        lowered_id = _safe_tag("mon", str(monitor["id"]))
        id_map["monitors"][monitor["id"]] = lowered_id
        if monitor.get("kind") == "near_field":
            if monitor.get("complexRepresentation") != "real_imag":
                issues.append(_issue(f"{path}.complexRepresentation", "lossy", "near_field_complex_representation", "must be real_imag"))
            components = monitor.get("components")
            if not isinstance(components, list) or set(components) != {"x", "y", "z"}:
                issues.append(_issue(f"{path}.components", "lossy", "near_field_components", "COMSOL request contract emits exactly x, y, and z complex components"))
            sampling = monitor.get("sampling")
            if not isinstance(sampling, Mapping) or sampling.get("domain") != "frequency":
                issues.append(_issue(f"{path}.sampling", "unsupported", "near_field_sampling", "must use frequency sampling"))
            else:
                signature = _resolved_sampling_signature(sampling.get("frequencies", {}), dimension="frequency", parameters=parameters, path=f"{path}.sampling.frequencies")
                if study_signature is not None and signature != study_signature:
                    issues.append(_issue(f"{path}.sampling.frequencies", "lossy", "near_field_frequency_sampling", "must equal the study frequency sampling exactly"))
            grid = monitor.get("grid")
            if not isinstance(grid, Mapping) or grid.get("unit") != "mm":
                issues.append(_issue(f"{path}.grid", "unit", "near_field_grid", "must be a millimetre Cartesian grid"))
                continue
            origin = grid.get("origin")
            spacing = grid.get("spacing")
            counts = grid.get("counts")
            if not isinstance(origin, list) or len(origin) != 3 or not isinstance(spacing, list) or len(spacing) != 3 or not isinstance(counts, list) or len(counts) != 3:
                issues.append(_issue(f"{path}.grid", "type", "near_field_grid", "origin, spacing, and counts must each have three values"))
                continue
            origin_values = [_resolve_scalar(value, dimension="length", parameters=parameters, path=f"{path}.grid.origin[{index}]") for index, value in enumerate(origin)]
            spacing_values = [_resolve_scalar(value, dimension="length", parameters=parameters, path=f"{path}.grid.spacing[{index}]") for index, value in enumerate(spacing)]
            if any(value <= 0 for value in spacing_values):
                issues.append(_issue(f"{path}.grid.spacing", "range", "near_field_grid", "spacing must be positive"))
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in counts):
                issues.append(_issue(f"{path}.grid.counts", "range", "near_field_grid", "counts must be positive integers"))
            fields = monitor.get("fields")
            if not isinstance(fields, list) or not fields or not set(fields).issubset({"E", "H"}):
                issues.append(_issue(f"{path}.fields", "enum", "near_field_fields", "must be a nonempty subset of E and H"))
                continue
            monitor_payloads.append({
                "id": lowered_id,
                "kind": "near_field_cartesian",
                "label": str(monitor["id"]),
                "origin": origin_values,
                "spacing": spacing_values,
                "counts": counts,
                "quantities": [*(["electric_field"] if "E" in fields else []), *(["magnetic_field"] if "H" in fields else [])],
                "coordinate_system": "global_cartesian",
                "complex_representation": "real_imag_columns",
                "outside_domain": "error",
                "artifact_name": f"{lowered_id}_near_field.csv",
            })
        elif monitor.get("kind") == "far_field":
            has_far_field = True
            for field, expected in (("quantity", "electric_field"), ("polarization", "total"), ("normalization", "absolute")):
                if monitor.get(field) != expected:
                    issues.append(_issue(f"{path}.{field}", "lossy", f"far_field:{field}", f"must be {expected}"))
            signature = _resolved_sampling_signature(monitor.get("frequencies", {}), dimension="frequency", parameters=parameters, path=f"{path}.frequencies")
            if study_signature is not None and signature != study_signature:
                issues.append(_issue(f"{path}.frequencies", "lossy", "far_field_frequency_sampling", "must equal the study frequency sampling exactly"))
            theta = _linear_angle_range(monitor.get("theta", {}), parameters=parameters, path=f"{path}.theta", minimum=0.0, maximum=180.0)
            phi = _linear_angle_range(monitor.get("phi", {}), parameters=parameters, path=f"{path}.phi", minimum=0.0, maximum=360.0, exclude_stop=360.0)
            monitor_payloads.append({
                "id": lowered_id,
                "kind": "far_field_angular",
                "label": str(monitor["id"]),
                "theta_deg": theta,
                "phi_deg": phi,
                "quantity": "electric_field_complex",
                "normalization": "none",
                "coordinate_system": "global_spherical_theta_from_positive_z",
                "complex_representation": "real_imag_columns",
                "artifact_name": f"{lowered_id}_far_field.csv",
            })
        else:
            issues.append(_issue(f"{path}.kind", "unsupported", f"monitor:{monitor.get('kind')}", "unsupported monitor kind"))

    outputs = set(study.get("outputs", []))
    supported_outputs = set(COMSOL_CANONICAL_CAPABILITIES["outputs"])
    for output in sorted(outputs - supported_outputs):
        issues.append(_issue("$.studies[0].outputs", "unsupported", f"output:{output}", f"COMSOL builder has no exact {output!r} output request contract"))
    expected_outputs: set[str] = set()
    for monitor_id in study.get("monitorIds", []):
        monitor = monitor_by_id.get(str(monitor_id).casefold())
        if not monitor:
            continue
        if monitor.get("kind") == "near_field":
            if "E" in monitor.get("fields", []):
                expected_outputs.add("near_field_e")
            if "H" in monitor.get("fields", []):
                expected_outputs.add("near_field_h")
        elif monitor.get("kind") == "far_field":
            expected_outputs.add("far_field")
    if outputs != expected_outputs:
        issues.append(_issue("$.studies[0].outputs", "inconsistent", "monitor_output_binding", f"must equal monitor-derived outputs {sorted(expected_outputs)!r}"))

    mesh = study.get("mesh", {})
    if mesh is None:
        mesh = {}
    if not isinstance(mesh, Mapping):
        issues.append(_issue("$.studies[0].mesh", "type", "mesh", "must be an object"))
        mesh = {}
    for field in ("cellsPerWavelength", "adaptivePasses", "convergenceDelta"):
        if field in mesh:
            issues.append(_issue(f"$.studies[0].mesh.{field}", "lossy", f"mesh:{field}", "COMSOL builder cannot preserve this canonical mesh control"))
    if "maxElementSize" in mesh:
        maximum = mesh["maxElementSize"]
        if not isinstance(maximum, Mapping) or maximum.get("unit") != "mm":
            issues.append(_issue("$.studies[0].mesh.maxElementSize", "unit", "mesh:max_element_size", "must use mm"))
            hmax = "c_const/(6*freq)"
        else:
            hmax = _scalar_expression(maximum.get("value"), dimension="length", parameters=parameters, parameter_tags=parameter_tags, path="$.studies[0].mesh.maxElementSize.value")
    else:
        hmax = "c_const/(6*freq)"
    hmin = f"({hmax})/10"

    if source is not None:
        propagation = source.get("propagationDirection")
        polarization = source.get("polarization")
        if not isinstance(propagation, list) or len(propagation) != 3 or not isinstance(polarization, list) or len(polarization) != 3:
            issues.append(_issue("$.excitations", "type", "plane_wave_vectors", "propagation and polarization must each have three values"))
            propagation_values = [0.0, 0.0, -1.0]
            polarization_values = [1.0, 0.0, 0.0]
        else:
            propagation_values = [_finite(value, f"$.excitations[{source['id']}].propagationDirection") for value in propagation]
            polarization_values = [_finite(value, f"$.excitations[{source['id']}].polarization") for value in polarization]
        for vector, label in ((propagation_values, "propagationDirection"), (polarization_values, "polarization")):
            if abs(math.sqrt(sum(item * item for item in vector)) - 1.0) > 1e-9:
                issues.append(_issue(f"$.excitations[{source['id']}].{label}", "range", "plane_wave_unit_vector", "must be a unit vector within 1e-9"))
        if abs(sum(a * b for a, b in zip(propagation_values, polarization_values))) > 1e-9:
            issues.append(_issue(f"$.excitations[{source['id']}].polarization", "inconsistent", "plane_wave_orthogonality", "must be orthogonal to propagation within 1e-9"))
        amplitude = source.get("amplitude")
        phase = source.get("phase")
        if not isinstance(amplitude, Mapping) or amplitude.get("unit") != "V/m" or not isinstance(phase, Mapping) or phase.get("unit") != "deg":
            issues.append(_issue(f"$.excitations[{source['id']}]", "unit", "plane_wave_amplitude_phase", "amplitude must be V/m and phase must be deg"))
            amplitude_expression = "1[V/m]"
        else:
            amplitude_value = _scalar_expression(amplitude.get("value"), dimension="electric_field", parameters=parameters, parameter_tags=parameter_tags, path=f"$.excitations[{source['id']}].amplitude.value")
            phase_value = _scalar_expression(phase.get("value"), dimension="angle", parameters=parameters, parameter_tags=parameter_tags, path=f"$.excitations[{source['id']}].phase.value")
            amplitude_expression = f"({amplitude_value})*exp(j*(({phase_value})/1[rad]))"
        source_payload = {
            "id": _safe_tag("src", str(source["id"])),
            "kind": "plane_wave",
            "label": str(source["id"]),
            "amplitude_expression": amplitude_expression,
            "propagation_direction": propagation_values,
            "polarization_direction": polarization_values,
            "phase_origin": [0.0, 0.0, 0.0],
            "background_material": background_material_id or "missing_vacuum",
        }
        id_map["excitations"][source["id"]] = source_payload["id"]
    else:
        source_payload = {}

    if has_far_field:
        # A far-field domain needs an unambiguous physical vacuum domain.  The
        # builder currently accepts radiation+FarFieldDomain at contract level,
        # but actual surface selection remains blocked above.
        vacuum_outputs = [
            final_tags[key]
            for key in terminal_ids
            if geometry_by_id[key].get("materialId")
            and material_by_id.get(str(geometry_by_id[key]["materialId"]).casefold(), {}).get("kind") == "vacuum"
            and key not in pml_targets
        ]
        if len(vacuum_outputs) == 1:
            far_field_domain: Optional[Dict[str, Any]] = {
                "id": "ffd1",
                "selection": vacuum_outputs[0],
                "calculation_tag": "ffc1",
                "variable_name": "Efar",
            }
        else:
            issues.append(_issue("$.studies[0].geometryIds", "inconsistent", "far_field_domain", "far field requires exactly one non-PML terminal vacuum domain"))
            far_field_domain = None
    else:
        far_field_domain = None

    parameter_payloads: List[Dict[str, str]] = []
    for key, parameter in sorted(parameters.items(), key=lambda item: item[1]["id"]):
        unit = _PARAMETER_UNITS[str(parameter["dimension"])]
        expression = _number(_finite(parameter["value"], f"$.parameters[{parameter['id']}].value"))
        if unit != "1":
            expression += f"[{unit}]"
        role = "geometry" if parameter["dimension"] in {"length", "angle"} else "material" if parameter["dimension"] in {"conductivity", "density"} else "simulation"
        parameter_payloads.append({
            "name": parameter_tags[key],
            "expression": expression,
            "role": role,
            "description": str(parameter.get("description", f"Canonical parameter {parameter['id']}"))[:256],
        })
    parameter_payloads.append({
        "name": "canonical_model_sha256",
        "expression": "0",
        "role": "simulation",
        "description": f"MetaClaw canonical JCS SHA-256: {canonical_sha256}" if binding_format == "legacy-jcs-v1" else f"MetaClaw canonical YAML v2 SHA-256: {canonical_sha256}",
    })

    if issues:
        return {}, id_map, issues
    frequency_expression = _frequency_expression(
        study_frequency, parameters=parameters, parameter_tags=parameter_tags,
        path="$.studies[0].frequencies"
    )
    payload: Dict[str, Any] = {
        "schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
        "model": {
            "label": f"{model['id']} [{canonical_sha256[:12]}]",
            "length_unit": "mm",
        },
        "parameters": parameter_payloads,
        "geometry": {
            "nodes": geometry_nodes,
            "outputs": [final_tags[key] for key in sorted(terminal_ids)],
            **({"selections": selection_payloads} if selection_payloads else {}),
        },
        "materials": material_payloads,
        "simulation": {
            "kind": "frequency_domain",
            "study_tag": "std1",
            "step_tag": "freq",
            "label": str(study["id"]),
            "frequency_expression": frequency_expression,
            "run": False,
        },
        "rf": {
            "physics_tag": "emw",
            "source": source_payload,
            "boundaries": rf_boundaries,
            "mesh": {
                "tag": "mesh1",
                "kind": "free_tetrahedral",
                "maximum_element_size": hmax,
                "minimum_element_size": hmin,
                "run": False,
            },
            "monitors": monitor_payloads,
            **({"far_field_domain": far_field_domain} if far_field_domain is not None else {}),
        },
    }
    return payload, id_map, issues


def project_canonical_to_comsol(
    model: Mapping[str, Any],
    *,
    expected_canonical_model_sha256: Optional[str] = None,
    binding_format: str = CANONICAL_MODEL_BINDING,
) -> Dict[str, Any]:
    """Project one canonical model to the exact no-launch COMSOL builder input.

    Unsupported or lossy semantics raise ``CanonicalComsolProjectionError``;
    callers must never continue to generation after that exception.
    """

    if binding_format == CANONICAL_MODEL_BINDING:
        _validate_canonical_shell(model, binding_format=binding_format)
        canonical_document = yaml_dumps(_canonicalize_model(model), sort_keys=True)
        canonical_sha256 = canonical_data_sha256(_canonicalize_model(model), "canonical-model")
    elif binding_format == "legacy-jcs-v1":
        canonical_document = canonical_model_jcs(model)
        canonical_sha256 = hashlib.sha256(canonical_document.encode("utf-8")).hexdigest()
    else:
        raise ValueError("Unsupported canonical model binding format")
    if expected_canonical_model_sha256 is not None:
        if not isinstance(expected_canonical_model_sha256, str) or not _SHA256_RE.fullmatch(expected_canonical_model_sha256):
            raise CanonicalComsolProjectionError(
                [_issue("$.expected_canonical_model_sha256", "type", "canonical_hash", "must be a lowercase SHA-256")],
                canonical_model_sha256=canonical_sha256,
            )
        if expected_canonical_model_sha256 != canonical_sha256:
            raise CanonicalComsolProjectionError(
                [_issue("$.expected_canonical_model_sha256", "inconsistent", "canonical_hash", "does not match the selected normalized model binding")],
                canonical_model_sha256=canonical_sha256,
            )
    canonical = _canonicalize_model(model)
    payload, id_map, issues = _project_canonical_payload(canonical, canonical_sha256, binding_format=binding_format)
    if issues:
        raise CanonicalComsolProjectionError(
            issues, canonical_model_sha256=canonical_sha256
        )
    try:
        builder_contract = normalize_comsol_project_payload(payload, binding_format=LEGACY_PROJECT_BINDING if binding_format == "legacy-jcs-v1" else COMSOL_PROJECT_BINDING)
    except (TypeError, ValueError, KeyError) as exc:
        raise CanonicalComsolProjectionError(
            [_issue("$.builder_payload", "inconsistent", "builder_contract", f"COMSOL builder rejected the deterministic projection: {exc}")],
            canonical_model_sha256=canonical_sha256,
        ) from exc
    capability_profile_sha256 = (_jcs_sha256(COMSOL_CANONICAL_CAPABILITIES) if binding_format == "legacy-jcs-v1" else canonical_data_sha256(COMSOL_CANONICAL_CAPABILITIES, "comsol-capabilities"))
    projection_constraints_sha256 = (_jcs_sha256(COMSOL_CANONICAL_CONSTRAINTS) if binding_format == "legacy-jcs-v1" else canonical_data_sha256(COMSOL_CANONICAL_CONSTRAINTS, "comsol-constraints"))
    projection_binding = hashlib.sha256(
        (
            f"{COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION}\n"
            f"{canonical_sha256}\n"
            f"{builder_contract.payload_sha256}\n"
            f"{capability_profile_sha256}\n"
            f"{projection_constraints_sha256}\n"
        ).encode("ascii")
    ).hexdigest()
    if binding_format != "legacy-jcs-v1":
        projection_binding = canonical_data_sha256({
            "schema": "metaclaw.comsol.canonical_projection/2",
            "model": canonical_sha256, "builder": builder_contract.payload_sha256,
            "capabilities": capability_profile_sha256, "constraints": projection_constraints_sha256,
        }, "comsol-projection")
    return {
        "schema_version": COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION if binding_format == "legacy-jcs-v1" else "metaclaw.comsol.canonical_projection/2",
        **({} if binding_format == "legacy-jcs-v1" else {"model_binding_format": binding_format, "binding_format": CANONICAL_DATA_BINDING, "builder_payload_binding_format": COMSOL_PROJECT_BINDING}),
        "success": True,
        "target": "comsol",
        "target_comsol_version": COMSOL_PROJECT_TARGET_VERSION,
        "canonical_schema": {
            "name": CANONICAL_SCHEMA_NAME,
            "version": CANONICAL_SCHEMA_VERSION,
        },
        "canonical_model_id": canonical["id"],
        "canonical_model_sha256": canonical_sha256,
        ("canonical_model_jcs_bytes" if binding_format == "legacy-jcs-v1" else "canonical_model_yaml_bytes"): len(canonical_document.encode("utf-8")),
        "builder_schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
        "builder_payload_sha256": builder_contract.payload_sha256,
        "capability_profile_sha256": capability_profile_sha256,
        "projection_constraints_sha256": projection_constraints_sha256,
        "projection_binding_sha256": projection_binding,
        # Publish the validated input-schema payload, not the builder's derived
        # canonical record.  The writer intentionally validates its input again;
        # returning the derived record here made projector -> writer composition
        # fail because derived readback fields are not caller-authored inputs.
        "builder_payload": copy.deepcopy(payload),
        "id_map": id_map,
        "capability_profile": copy.deepcopy(COMSOL_CANONICAL_CAPABILITIES),
        "lifecycle_decision": {
            "execution_mode": "no_launch_java_source_only",
            "deterministic_source": True,
            "native_project_created": False,
            "native_launch_permitted": False,
            "near_field_export_available": False,
            "far_field_export_available": False,
            "result_parsing_available": False,
            "scientific_success": False,
            "blocked_capabilities": [
                "native_mph_requires_separate_version_guarded_COMSOL_execution",
                "near_field_regular_grid_exporter_unverified",
                "far_field_angular_exporter_unverified",
                "result_semantics_unverified",
            ],
        },
    }


def write_canonical_comsol_project(
    model: Mapping[str, Any],
    *,
    output_directory: Path | str,
    expected_canonical_model_sha256: Optional[str] = None,
    mph_name: str = "metaclaw_project.mph",
    class_name: str = "MetaClawProjectBuilder",
    binding_format: str = CANONICAL_MODEL_BINDING,
) -> Dict[str, Any]:
    """Write hash-bound Java/manifest artifacts without launching COMSOL."""

    projection = project_canonical_to_comsol(
        model,
        expected_canonical_model_sha256=expected_canonical_model_sha256,
        binding_format=binding_format,
    )
    # ``builder_payload`` in the public projection is the builder's normalized,
    # hash-bound contract.  Recreate the pre-normalization input rather than
    # feeding a normalized document back through a deliberately strict ingress
    # validator that rejects derived fields.
    canonical = _canonicalize_model(model)
    builder_input, _id_map, projection_issues = _project_canonical_payload(
        canonical,
        projection["canonical_model_sha256"],
        binding_format=binding_format,
    )
    if projection_issues:
        raise CanonicalComsolProjectionError(
            projection_issues,
            canonical_model_sha256=projection["canonical_model_sha256"],
        )
    write_contract = normalize_comsol_project_payload(builder_input, binding_format=LEGACY_PROJECT_BINDING if binding_format == "legacy-jcs-v1" else COMSOL_PROJECT_BINDING)
    if write_contract.payload_sha256 != projection["builder_payload_sha256"]:
        raise CanonicalComsolProjectionError(
            [_issue("$.builder_payload", "inconsistent", "builder_contract", "write-time normalized payload hash diverged from the reviewed projection")],
            canonical_model_sha256=projection["canonical_model_sha256"],
        )
    source_path, manifest_path, contract, paths = write_comsol_project_java(
        builder_input,
        output_directory=output_directory,
        mph_name=mph_name,
        class_name=class_name,
        binding_format=LEGACY_PROJECT_BINDING if binding_format == "legacy-jcs-v1" else COMSOL_PROJECT_BINDING,
    )
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return {
        **projection,
        "artifacts": {
            "java_source": {
                "path": str(source_path),
                "sha256": source_sha256,
            },
            "contract_manifest": {
                "path": str(manifest_path),
                "sha256": manifest_sha256,
            },
            "target_mph": {
                "path": str(paths["target_mph"]),
                "exists": paths["target_mph"].exists(),
            },
        },
        "builder_payload_sha256": contract.payload_sha256,
        "launch_attempted": False,
        "native_project_created": False,
    }


__all__ = [
    "CANONICAL_SCHEMA_NAME",
    "CANONICAL_SCHEMA_VERSION",
    "COMSOL_CANONICAL_CAPABILITIES",
    "COMSOL_CANONICAL_CONSTRAINTS",
    "COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION",
    "CanonicalComsolProjectionError",
    "canonical_model_jcs",
    "canonical_model_jcs_sha256",
    "project_canonical_to_comsol",
    "write_canonical_comsol_project",
]
