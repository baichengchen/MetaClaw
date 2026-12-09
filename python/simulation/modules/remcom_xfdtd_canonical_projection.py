"""Fail-closed canonical simulation projection for Remcom XFdtd.

This module is a deterministic, no-launch boundary between MetaClaw's
``metaclaw.canonical_simulation/1.0`` construction graph and the narrow
``metaclaw.remcom.xfdtd.project/2`` macro-source contract.  It deliberately
does not execute the macro, create an ``.xf`` project, generate ``project.input``,
launch ``xfsolver``, parse proprietary results, or claim scientific validity.

The canonical schema cannot express XFdtd's complete FDTD grid, outer-grid
boundary, or termination configuration.  Those values are therefore required
as an explicit solver-specific settings object and are independently hash
bound.  No solver default is silently substituted.

The authoritative canonicalizer currently lives in TypeScript.  Python solver
adapters share one strict JCS/SHA-256 implementation while retaining their
explicit semantic array-normalization wrappers.  Fixed TypeScript hash vectors
and cross-projector conformance tests prevent unobserved hash divergence.
"""

from __future__ import annotations

import copy
from metaclaw_core.canonical_yaml import CANONICAL_MODEL_BINDING, CANONICAL_DATA_BINDING, canonical_data_sha256
from metaclaw_core.yaml_io import dumps as yaml_dumps
import hashlib
import math
import re
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence, Set, Tuple

try:
    from canonical_jcs import (
        CanonicalJcsError,
        ecmascript_number as _shared_ecmascript_number,
        jcs_json as _shared_jcs_json,
        sha256_jcs as _shared_sha256_jcs,
        utf16_sort_key as _shared_utf16_sort_key,
    )
except ImportError:  # pragma: no cover - package import mode
    from ..canonical_jcs import (
        CanonicalJcsError,
        ecmascript_number as _shared_ecmascript_number,
        jcs_json as _shared_jcs_json,
        sha256_jcs as _shared_sha256_jcs,
        utf16_sort_key as _shared_utf16_sort_key,
    )

from .remcom_xfdtd_project_builder import (
    MAX_X_FDTD_GEOMETRY_NODES,
    MAX_X_FDTD_GRID_CELLS,
    X_FDTD_PROJECT_SCHEMA_VERSION,
    normalize_xfdtd_project_payload,
)


CANONICAL_SCHEMA_NAME = "metaclaw.canonical_simulation"
CANONICAL_SCHEMA_VERSION = "1.0"
X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION = (
    "metaclaw.remcom.xfdtd.canonical_projection/1"
)
X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION = (
    "metaclaw.remcom.xfdtd.projection_settings/1"
)

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SUPPORTED_PARAMETER_DIMENSIONS = frozenset(
    {
        "dimensionless",
        "length",
        "frequency",
        "angle",
        "time",
        "conductivity",
        "density",
    }
)
_PARAMETER_UNITS: Mapping[str, str] = {
    "dimensionless": "",
    "length": "mm",
    "frequency": "GHz",
    "angle": "deg",
    "time": "ns",
    "conductivity": "S/m",
    "density": "kg/m^3",
}
_CANONICAL_UNITS: Mapping[str, str] = {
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
_MAX_CANONICAL_BYTES = 2 * 1024 * 1024


REMCOM_XFDTD_CANONICAL_CAPABILITIES: Mapping[str, Any] = {
    "profileVersion": "1.0",
    "target": "remcom_xfdtd",
    "canonicalSchemaVersions": ["1.0"],
    "projectGeneration": "solver_script",
    "lifecycle": {
        "deterministicSource": {
            "status": "implemented_unverified",
            "evidence": [
                "python/simulation/modules/remcom_xfdtd_project_builder.py"
                "#schema=metaclaw.remcom.xfdtd.project/2",
                "python/simulation/test_remcom_xfdtd_project_builder.py",
                "python/simulation/test_remcom_xfdtd_canonical_projection.py",
            ],
        },
        "nativeProjectMaterialization": {
            "status": "unsupported",
            "evidence": [],
        },
        "physicsSetup": {
            "status": "implemented_unverified",
            "evidence": [
                "python/simulation/modules/remcom_xfdtd_project_builder.py"
                "#configuration_source_emitted"
            ],
        },
        "solverInputGeneration": {
            "status": "unsupported",
            "evidence": [],
        },
        "nativeLaunch": {"status": "unsupported", "evidence": []},
        "outputParsing": {
            "near_field_e": {"status": "unsupported", "evidence": []},
            "near_field_h": {"status": "unsupported", "evidence": []},
            "far_field": {"status": "unsupported", "evidence": []},
        },
        "scientificValidation": {"status": "unsupported", "evidence": []},
    },
    "namedParameters": True,
    "primitives": ["box", "cylinder", "sphere", "cone", "sheet"],
    "booleans": ["union", "subtract", "intersect"],
    "keepBooleanOperands": False,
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
        "kinds": [
            "vacuum",
            "dielectric",
            "conductor",
            "perfect_electric_conductor",
        ],
        "relativePermittivity": "scalar",
        "relativePermeability": "scalar",
        "conductivity": "scalar",
        "electricLossTangent": "none",
        "magneticLossTangent": "none",
        "density": True,
        "frequencyValidity": False,
        "perfectElectricConductor": True,
    },
    "excitations": {
        "kinds": ["plane_wave"],
        "planeWaveAmplitudePhase": True,
        "portReferenceImpedance": False,
        "portDrivePower": False,
    },
    # Canonical boundaries target explicit geometry.  XFdtd /2 configures six
    # computational-grid faces instead, so no canonical boundary kind is
    # advertised as equivalent.
    "boundaries": {
        "kinds": [],
        "pmlLayers": False,
        "periodicPhaseShift": False,
        "complexImpedance": False,
    },
    "monitors": {
        "nearField": {
            "enabled": True,
            "fields": ["E", "H"],
            "components": [],
            "frequencySampling": True,
            "timeSampling": False,
            "cartesianGrid": False,
            "nativePlaneGrid": True,
            "complexRepresentations": [],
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
        "maxElementSize": False,
        "cellsPerWavelength": False,
        "adaptivePasses": False,
        "convergenceDelta": False,
    },
}


# Conditional constraints that cannot be represented by the coarse-grained
# TypeScript ``CanonicalSolverCapabilities`` shape.  This object is public,
# JSON serializable, and hash-bound into every successful projection.
REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS: Mapping[str, Any] = {
    "schemaVersion": X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION,
    "target": "remcom_xfdtd",
    "artifactCeiling": "deterministic_source",
    "requiresExplicitProjectionSettings": True,
    "crossLanguageBinding": {
        "authoritativeContract": "src/agents/ir/canonical/contract.ts",
        "implementation": "python_conformance_port",
        "fixedVectorSha256": (
            "34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260"
        ),
        "consolidation": "python/simulation/canonical_jcs.py",
    },
    "geometry": {
        "maximumCanonicalNodes": MAX_X_FDTD_GEOMETRY_NODES,
        "maximumProjectedNodesIncludingTransforms": MAX_X_FDTD_GEOMETRY_NODES,
        "booleanOperandFanout": 1,
        "keepBooleanOperands": False,
        "eulerRotation": False,
        "negativeScale": False,
    },
    "materials": {
        "scalarIsotropicOnly": True,
        "lossTangents": False,
        "frequencyValidity": False,
    },
    "parameters": {
        "namedValues": True,
        "minimumMaximumConstraints": False,
        "supportedDimensions": sorted(_SUPPORTED_PARAMETER_DIMENSIONS),
    },
    "physics": {
        "studyCount": 1,
        "studyKind": "frequency_domain_em",
        "frequencySampling": "single",
        "excitationCount": 1,
        "excitationKind": "plane_wave",
        "planeWavePolarization": "pure_local_e_theta_or_e_phi",
        "canonicalGeometryTargetedBoundaries": False,
        "canonicalMeshControls": False,
    },
    "nearField": {
        "supported": True,
        "canonicalKind": "near_field_native_plane",
        "fields": ["E", "H"],
        "coordinateFrame": "project",
        "samplingGrid": "solver_native",
        "position": "explicit_project_frame_mm",
        "normal": "explicit_unit_vector",
        "frequencySampling": "single_and_identical_to_study",
        "legacyCartesianNearField": {
            "supported": False,
            "reason": "canonical_cartesian_grid_is_not_xfdtd_native_grid_plane",
        },
        "resultParser": False,
    },
    "farField": {
        "quantity": "electric_field",
        "polarization": "total",
        "normalization": "absolute",
        "angularSampling": ["single", "linear"],
        "frequencySampling": "single_and_identical_to_study",
        "resultParser": False,
    },
    "sideEffects": {
        "filesystemWrite": False,
        "macroExecution": False,
        "nativeProjectCreation": False,
        "solverInputGeneration": False,
        "solverLaunch": False,
    },
}


class XfdtdCanonicalProjectionError(ValueError):
    """A structural, unsupported, or lossy canonical projection request."""

    def __init__(self, issues: Sequence[Mapping[str, str]]) -> None:
        self.issues = tuple(dict(issue) for issue in issues)
        detail = "; ".join(
            f"{issue['path']}: {issue['message']}" for issue in self.issues
        )
        super().__init__(f"remcom_xfdtd cannot preserve the canonical model: {detail}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target": "remcom_xfdtd",
            "compatible": False,
            "exact": False,
            "issues": [dict(issue) for issue in self.issues],
        }


def _issue(
    path: str,
    feature: str,
    message: str,
    *,
    code: str = "unsupported",
) -> Dict[str, str]:
    return {"path": path, "code": code, "feature": feature, "message": message}


def _raise_issue(
    path: str,
    feature: str,
    message: str,
    *,
    code: str = "unsupported",
) -> None:
    raise XfdtdCanonicalProjectionError([_issue(path, feature, message, code=code)])


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        _raise_issue(path, "canonical_structure", "must be an object", code="invalid")
    return value


def _array(value: Any, path: str, *, maximum: int) -> Sequence[Any]:
    if not isinstance(value, list):
        _raise_issue(path, "canonical_structure", "must be an array", code="invalid")
    if len(value) > maximum:
        _raise_issue(
            path,
            "resource_limit",
            f"must contain at most {maximum} entries",
            code="invalid",
        )
    return value


def _keys(
    value: Mapping[str, Any],
    path: str,
    *,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> None:
    required_set = set(required)
    allowed = required_set | set(optional)
    missing = sorted(required_set - set(value))
    unknown = sorted(set(value) - allowed)
    if missing:
        _raise_issue(
            path,
            "canonical_structure",
            "is missing required keys: " + ", ".join(missing),
            code="invalid",
        )
    if unknown:
        _raise_issue(
            path,
            "canonical_structure",
            "contains unsupported keys: " + ", ".join(unknown),
            code="invalid",
        )


def _text(value: Any, path: str, *, maximum: int = 1000) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        _raise_issue(
            path,
            "canonical_structure",
            f"must be a non-empty string of at most {maximum} characters",
            code="invalid",
        )
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        _raise_issue(
            path,
            "jcs_unicode",
            "contains an invalid Unicode surrogate",
            code="invalid",
        )
    return value


def _identifier(value: Any, path: str) -> str:
    result = _text(value, path, maximum=64)
    if not _ID_RE.fullmatch(result):
        _raise_issue(
            path,
            "canonical_identifier",
            "must match ^[A-Za-z][A-Za-z0-9_]{0,63}$",
            code="invalid",
        )
    return result


def _finite(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _raise_issue(
            path, "canonical_number", "must be a finite number", code="invalid"
        )
    try:
        result = float(value)
    except (OverflowError, ValueError):
        result = math.nan
    if not math.isfinite(result):
        _raise_issue(
            path, "canonical_number", "must be a finite number", code="invalid"
        )
    return result


def _integer(value: Any, path: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _raise_issue(path, "canonical_integer", "must be an integer", code="invalid")
    if value < minimum or value > maximum:
        _raise_issue(
            path,
            "canonical_integer",
            f"must be from {minimum} through {maximum}",
            code="invalid",
        )
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _raise_issue(path, "canonical_boolean", "must be a boolean", code="invalid")
    return value


def _utf16_key(value: str) -> bytes:
    """Compatibility wrapper for the shared RFC 8785 key ordering."""

    return _shared_utf16_sort_key(value)


def _raise_shared_jcs_error(exc: CanonicalJcsError) -> None:
    issue = exc.issue
    feature_by_code = {
        "invalid_unicode": "jcs_unicode",
        "non_json_key": "jcs_object",
        "non_json_number": "canonical_number",
        "non_json_type": "jcs_type",
        "non_json_cycle": "jcs_structure",
        "json_depth": "resource_limit",
        "json_size": "resource_limit",
        "canonical_json_bytes": "resource_limit",
    }
    raise XfdtdCanonicalProjectionError(
        [
            _issue(
                issue.path,
                feature_by_code.get(issue.code, "jcs"),
                issue.message,
                code="invalid",
            )
        ]
    ) from exc


def _ecmascript_number(value: int | float) -> str:
    """Serialize one finite value like ECMAScript JSON.stringify/JSON JCS."""

    try:
        return _shared_ecmascript_number(value)
    except CanonicalJcsError as exc:
        _raise_shared_jcs_error(exc)
    raise AssertionError("unreachable")


def _jcs_json(value: Any) -> str:
    try:
        return _shared_jcs_json(value)
    except CanonicalJcsError as exc:
        _raise_shared_jcs_error(exc)
    raise AssertionError("unreachable")


def _sha256_jcs(value: Any) -> Tuple[str, str]:
    try:
        return _shared_sha256_jcs(value, max_bytes=_MAX_CANONICAL_BYTES)
    except CanonicalJcsError as exc:
        _raise_shared_jcs_error(exc)
    raise AssertionError("unreachable")


def _resolved_scalar(
    value: Any,
    path: str,
    parameters: Mapping[str, Mapping[str, Any]],
    *,
    dimension: str,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, Mapping):
        _keys(value, path, required=("parameterId",))
        parameter_id = _identifier(value["parameterId"], f"{path}.parameterId")
        parameter = parameters.get(parameter_id.casefold())
        if parameter is None:
            _raise_issue(
                path,
                "parameter_reference",
                f"references unknown parameter {parameter_id!r}",
                code="invalid",
            )
        if parameter["dimension"] != dimension:
            _raise_issue(
                path,
                "parameter_dimension",
                f"requires {dimension}, but {parameter_id!r} is {parameter['dimension']}",
                code="invalid",
            )
        result = float(parameter["value"])
    else:
        result = _finite(value, path)
    if positive and result <= 0:
        _raise_issue(path, "positive_value", "must resolve positive", code="invalid")
    if nonnegative and result < 0:
        _raise_issue(
            path, "nonnegative_value", "must resolve nonnegative", code="invalid"
        )
    return result


def _scalar_formula(
    value: Any,
    path: str,
    parameters: Mapping[str, Mapping[str, Any]],
    *,
    dimension: str,
    unit: str,
    positive: bool = False,
    nonnegative: bool = False,
) -> str:
    _resolved_scalar(
        value,
        path,
        parameters,
        dimension=dimension,
        positive=positive,
        nonnegative=nonnegative,
    )
    if isinstance(value, Mapping):
        return _identifier(value["parameterId"], f"{path}.parameterId")
    rendered = _ecmascript_number(value)
    return f"{rendered} {unit}" if unit else rendered


def _vector_formula(
    value: Any,
    path: str,
    parameters: Mapping[str, Mapping[str, Any]],
    *,
    length: int,
    dimension: str,
    unit: str,
    positive: bool = False,
) -> List[str]:
    raw = _array(value, path, maximum=length)
    if len(raw) != length:
        _raise_issue(
            path,
            "canonical_vector",
            f"must contain exactly {length} entries",
            code="invalid",
        )
    return [
        _scalar_formula(
            entry,
            f"{path}[{index}]",
            parameters,
            dimension=dimension,
            unit=unit,
            positive=positive,
        )
        for index, entry in enumerate(raw)
    ]


def _canonicalize_model_for_jcs(model: Mapping[str, Any]) -> Mapping[str, Any]:
    """Mirror ``canonicalizeSimulationModel`` in the TypeScript contract."""

    result: MutableMapping[str, Any] = copy.deepcopy(dict(model))
    parameters = result.get("parameters")
    materials = result.get("materials")
    geometry = result.get("geometry")
    if (
        not isinstance(parameters, list)
        or not isinstance(materials, list)
        or not isinstance(geometry, list)
    ):
        _raise_issue(
            "$", "canonical_structure", "canonical arrays are missing", code="invalid"
        )
    for collection_name, collection in (
        ("parameters", parameters),
        ("materials", materials),
    ):
        for index, item in enumerate(collection):
            if not isinstance(item, Mapping):
                _raise_issue(
                    f"$.{collection_name}[{index}]",
                    "canonical_structure",
                    "must be an object",
                    code="invalid",
                )
            _identifier(item.get("id"), f"$.{collection_name}[{index}].id")
        collection.sort(key=lambda item: _utf16_key(str(item["id"])))
    for material in materials:
        aliases = material.get("aliases") if isinstance(material, Mapping) else None
        if isinstance(aliases, list):
            aliases.sort(key=lambda item: _utf16_key(str(item)))

    by_id: Dict[str, Any] = {}
    for index, node in enumerate(geometry):
        if not isinstance(node, Mapping):
            _raise_issue(
                f"$.geometry[{index}]",
                "canonical_structure",
                "must be an object",
                code="invalid",
            )
        node_id = _identifier(node.get("id"), f"$.geometry[{index}].id")
        key = node_id.casefold()
        if key in by_id:
            _raise_issue(
                f"$.geometry[{index}].id",
                "duplicate_id",
                f"duplicates {node_id!r}",
                code="invalid",
            )
        by_id[key] = node
    indegree = {key: 0 for key in by_id}
    consumers: Dict[str, List[str]] = {key: [] for key in by_id}
    for index, node in enumerate(geometry):
        if node.get("kind") != "boolean":
            continue
        node_key = str(node["id"]).casefold()
        operands = node.get("operands")
        if not isinstance(operands, list):
            _raise_issue(
                f"$.geometry[{index}].operands",
                "canonical_structure",
                "must be an array",
                code="invalid",
            )
        for operand in operands:
            operand_key = str(operand).casefold()
            if operand_key in by_id:
                indegree[node_key] += 1
                consumers[operand_key].append(node_key)
    ready = sorted(key for key, degree in indegree.items() if degree == 0)
    ordered: List[Any] = []
    while ready:
        key = ready.pop(0)
        node = by_id[key]
        if node.get("kind") == "boolean" and node.get("operation") != "subtract":
            node = dict(node)
            node["operands"] = sorted(
                list(node["operands"]), key=lambda item: _utf16_key(str(item))
            )
        ordered.append(node)
        for consumer in sorted(consumers[key]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort()
    if len(ordered) != len(geometry):
        cyclic = sorted(key for key, degree in indegree.items() if degree > 0)
        _raise_issue(
            "$.geometry",
            "geometry_cycle",
            "dependency cycle involves: " + ", ".join(cyclic),
            code="invalid",
        )
    result["geometry"] = ordered

    for collection_name in ("excitations", "boundaries", "monitors", "studies"):
        collection = result.get(collection_name)
        if not isinstance(collection, list):
            _raise_issue(
                f"$.{collection_name}",
                "canonical_structure",
                "must be an array",
                code="invalid",
            )
        for index, item in enumerate(collection):
            if not isinstance(item, Mapping):
                _raise_issue(
                    f"$.{collection_name}[{index}]",
                    "canonical_structure",
                    "must be an object",
                    code="invalid",
                )
            _identifier(item.get("id"), f"$.{collection_name}[{index}].id")
        collection.sort(key=lambda item: _utf16_key(str(item["id"])))

    parameter_values: Dict[str, float] = {}
    for index, parameter in enumerate(parameters):
        parameter_values[str(parameter["id"]).casefold()] = _finite(
            parameter.get("value"), f"$.parameters[{index}].value"
        )

    def resolved(value: Any) -> float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _finite(value, "$.sampling.value")
        if isinstance(value, Mapping):
            parameter_id = _identifier(
                value.get("parameterId"), "$.sampling.value.parameterId"
            )
            resolved_value = parameter_values.get(parameter_id.casefold())
            if resolved_value is None:
                _raise_issue(
                    "$.sampling.value.parameterId",
                    "parameter_reference",
                    f"references unknown parameter {parameter_id!r}",
                    code="invalid",
                )
            return resolved_value
        _raise_issue(
            "$.sampling.value",
            "canonical_scalar",
            "must be a number or parameter reference",
            code="invalid",
        )
        raise AssertionError("unreachable")

    for study in result["studies"]:
        for key in (
            "geometryIds",
            "excitationIds",
            "boundaryIds",
            "monitorIds",
            "outputs",
        ):
            if isinstance(study.get(key), list):
                study[key].sort(key=lambda item: _utf16_key(str(item)))
        frequencies = study.get("frequencies")
        if isinstance(frequencies, Mapping) and frequencies.get("kind") == "list":
            frequencies["values"].sort(key=resolved)
    for monitor in result["monitors"]:
        if monitor.get("kind") == "near_field":
            for key in ("fields", "components"):
                if isinstance(monitor.get(key), list):
                    monitor[key].sort(key=lambda item: _utf16_key(str(item)))
            sampling = monitor.get("sampling")
            if isinstance(sampling, Mapping):
                values = (
                    sampling.get("frequencies")
                    if sampling.get("domain") == "frequency"
                    else sampling.get("times")
                )
                if isinstance(values, Mapping) and values.get("kind") == "list":
                    values["values"].sort(key=resolved)
        elif monitor.get("kind") == "near_field_native_plane":
            if isinstance(monitor.get("fields"), list):
                monitor["fields"].sort(key=lambda item: _utf16_key(str(item)))
            sampling = monitor.get("sampling")
            frequencies = (
                sampling.get("frequencies")
                if isinstance(sampling, Mapping)
                else None
            )
            if isinstance(frequencies, Mapping) and frequencies.get("kind") == "list":
                frequencies["values"].sort(key=resolved)
        else:
            for key in ("frequencies", "theta", "phi"):
                sampling = monitor.get(key)
                if isinstance(sampling, Mapping) and sampling.get("kind") == "list":
                    sampling["values"].sort(key=resolved)
    return result


def _normalize_parameters(
    model: Mapping[str, Any]
) -> Tuple[List[Dict[str, str]], Dict[str, Mapping[str, Any]]]:
    raw_parameters = _array(model["parameters"], "$.parameters", maximum=256)
    parameters: Dict[str, Mapping[str, Any]] = {}
    projected: List[Dict[str, str]] = []
    for index, raw in enumerate(raw_parameters):
        path = f"$.parameters[{index}]"
        item = _object(raw, path)
        _keys(
            item,
            path,
            required=("id", "dimension", "value"),
            optional=("minimum", "maximum", "description"),
        )
        identifier = _identifier(item["id"], f"{path}.id")
        key = identifier.casefold()
        if key in parameters:
            _raise_issue(
                f"{path}.id",
                "duplicate_id",
                f"duplicates parameter {identifier!r}",
                code="invalid",
            )
        dimension = _text(item["dimension"], f"{path}.dimension", maximum=32)
        if dimension not in _SUPPORTED_PARAMETER_DIMENSIONS:
            _raise_issue(
                f"{path}.dimension",
                "named_parameter_dimension",
                f"{dimension!r} cannot be represented as an XFdtd project parameter",
                code="lossy",
            )
        value = _finite(item["value"], f"{path}.value")
        minimum = (
            _finite(item["minimum"], f"{path}.minimum") if "minimum" in item else None
        )
        maximum = (
            _finite(item["maximum"], f"{path}.maximum") if "maximum" in item else None
        )
        if minimum is not None and value < minimum:
            _raise_issue(
                path, "parameter_bounds", "value is below minimum", code="invalid"
            )
        if maximum is not None and value > maximum:
            _raise_issue(
                path, "parameter_bounds", "value is above maximum", code="invalid"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            _raise_issue(
                path, "parameter_bounds", "minimum exceeds maximum", code="invalid"
            )
        if minimum is not None or maximum is not None:
            _raise_issue(
                path,
                "parameter_bounds_not_native",
                "XFdtd project parameters do not preserve canonical minimum/maximum constraints",
                code="lossy",
            )
        if "description" in item:
            description = _text(item["description"], f"{path}.description", maximum=256)
        else:
            description = f"Canonical {dimension} parameter {identifier}"
        normalized = {
            "id": identifier,
            "dimension": dimension,
            "value": value,
        }
        parameters[key] = normalized
        unit = _PARAMETER_UNITS[dimension]
        formula = _ecmascript_number(value)
        if unit:
            formula += f" {unit}"
        projected.append(
            {
                "name": identifier,
                "formula": formula,
                "dimension": dimension,
                "description": description,
            }
        )
    return projected, parameters


def _normalize_materials(
    model: Mapping[str, Any],
    parameters: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    raw_materials = _array(model["materials"], "$.materials", maximum=256)
    materials: Dict[str, Dict[str, Any]] = {}
    for index, raw in enumerate(raw_materials):
        path = f"$.materials[{index}]"
        item = _object(raw, path)
        _keys(
            item,
            path,
            required=("id", "name", "kind"),
            optional=("aliases", "electromagnetic", "density"),
        )
        identifier = _identifier(item["id"], f"{path}.id")
        key = identifier.casefold()
        if key in materials:
            _raise_issue(
                f"{path}.id",
                "duplicate_id",
                f"duplicates material {identifier!r}",
                code="invalid",
            )
        name = _text(item["name"], f"{path}.name", maximum=128)
        kind = _text(item["kind"], f"{path}.kind", maximum=40)
        if kind not in {
            "vacuum",
            "dielectric",
            "conductor",
            "perfect_electric_conductor",
        }:
            _raise_issue(
                f"{path}.kind",
                f"material:{kind}",
                f"material kind {kind!r} is unsupported",
            )
        if "aliases" in item:
            aliases = _array(item["aliases"], f"{path}.aliases", maximum=32)
            seen_aliases: Set[str] = set()
            for alias_index, alias in enumerate(aliases):
                normalized_alias = _text(
                    alias, f"{path}.aliases[{alias_index}]", maximum=160
                )
                if normalized_alias in seen_aliases:
                    _raise_issue(
                        f"{path}.aliases[{alias_index}]",
                        "duplicate_alias",
                        "duplicates an earlier alias",
                        code="invalid",
                    )
                seen_aliases.add(normalized_alias)
        projected: Dict[str, Any] = {"id": identifier, "label": name, "kind": kind}
        em = (
            _object(item["electromagnetic"], f"{path}.electromagnetic")
            if "electromagnetic" in item
            else {}
        )
        _keys(
            em,
            f"{path}.electromagnetic",
            required=(),
            optional=(
                "relativePermittivity",
                "relativePermeability",
                "conductivity",
                "electricLossTangent",
                "magneticLossTangent",
                "frequencyValidity",
            ),
        )
        for unsupported_key in (
            "electricLossTangent",
            "magneticLossTangent",
            "frequencyValidity",
        ):
            if unsupported_key in em:
                _raise_issue(
                    f"{path}.electromagnetic.{unsupported_key}",
                    f"material:{unsupported_key}",
                    f"{unsupported_key} cannot be preserved by the reviewed XFdtd /2 material projection",
                    code="lossy",
                )

        def property_formula(
            source_key: str,
            target_key: str,
            dimension: str,
            unit: str,
            *,
            positive: bool = False,
            nonnegative: bool = False,
        ) -> None:
            if source_key not in em:
                return
            property_path = f"{path}.electromagnetic.{source_key}"
            prop = _object(em[source_key], property_path)
            _keys(prop, property_path, required=("representation", "value", "unit"))
            if prop["representation"] != "scalar":
                _raise_issue(
                    f"{property_path}.representation",
                    f"material:{source_key}:tensor",
                    "anisotropic tensors are unsupported and will not be scalarized",
                    code="lossy",
                )
            expected_unit = "S/m" if dimension == "conductivity" else "1"
            if prop["unit"] != expected_unit:
                _raise_issue(
                    f"{property_path}.unit",
                    "material_unit",
                    f"must be {expected_unit}",
                    code="invalid",
                )
            projected[target_key] = _scalar_formula(
                prop["value"],
                f"{property_path}.value",
                parameters,
                dimension=dimension,
                unit=unit,
                positive=positive,
                nonnegative=nonnegative,
            )

        property_formula(
            "relativePermittivity",
            "relative_permittivity",
            "dimensionless",
            "",
            positive=True,
        )
        property_formula(
            "relativePermeability",
            "relative_permeability",
            "dimensionless",
            "",
            positive=True,
        )
        property_formula(
            "conductivity",
            "electric_conductivity",
            "conductivity",
            "S/m",
            nonnegative=True,
        )
        if kind == "vacuum" and em:
            _raise_issue(
                f"{path}.electromagnetic",
                "material:vacuum_override",
                "vacuum electromagnetic properties cannot be overridden",
                code="invalid",
            )
        if kind == "perfect_electric_conductor" and em:
            _raise_issue(
                f"{path}.electromagnetic",
                "material:pec_override",
                "PEC electromagnetic properties cannot be overridden",
                code="invalid",
            )
        if (
            kind in {"dielectric", "conductor"}
            and "relative_permittivity" not in projected
        ):
            _raise_issue(
                path,
                "material:relativePermittivity",
                f"{kind} requires scalar relativePermittivity",
                code="invalid",
            )
        if kind == "conductor" and "electric_conductivity" not in projected:
            _raise_issue(
                path,
                "material:conductivity",
                "conductor requires scalar conductivity",
                code="invalid",
            )
        if "density" in item:
            density_path = f"{path}.density"
            density = _object(item["density"], density_path)
            _keys(density, density_path, required=("value", "unit"))
            if density["unit"] != "kg/m^3":
                _raise_issue(
                    f"{density_path}.unit",
                    "material_unit",
                    "must be kg/m^3",
                    code="invalid",
                )
            projected["density"] = _scalar_formula(
                density["value"],
                f"{density_path}.value",
                parameters,
                dimension="density",
                unit="kg/m^3",
                positive=True,
            )
        materials[key] = {"canonical": item, "projected": projected}
    return materials


def _derived_geometry_id(node_id: str, stage: str, index: int) -> str:
    digest = hashlib.sha256(f"{node_id}\0{stage}\0{index}".encode("ascii")).hexdigest()[
        :24
    ]
    return f"MCX_{digest}"


def _normalize_geometry(
    model: Mapping[str, Any],
    parameters: Mapping[str, Mapping[str, Any]],
    materials: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Mapping[str, Any]], Set[str], Set[str]]:
    raw_nodes = _array(
        model["geometry"],
        "$.geometry",
        maximum=MAX_X_FDTD_GEOMETRY_NODES,
    )
    if not raw_nodes:
        _raise_issue(
            "$.geometry", "geometry", "must contain at least one node", code="invalid"
        )
    nodes: Dict[str, Mapping[str, Any]] = {}
    dependencies: Dict[str, List[str]] = {}
    parsed: Dict[str, Dict[str, Any]] = {}
    for index, raw in enumerate(raw_nodes):
        path = f"$.geometry[{index}]"
        item = _object(raw, path)
        node_id = _identifier(item.get("id"), f"{path}.id")
        key = node_id.casefold()
        if key in nodes:
            _raise_issue(
                f"{path}.id",
                "duplicate_id",
                f"duplicates geometry {node_id!r}",
                code="invalid",
            )
        kind = item.get("kind")
        common_optional = ("materialId", "transforms", "constructionOnly")
        result: Dict[str, Any] = {"id": node_id, "kind": kind}
        if kind == "primitive":
            _keys(
                item,
                path,
                required=("id", "kind", "definition"),
                optional=common_optional,
            )
            definition_path = f"{path}.definition"
            definition = _object(item["definition"], definition_path)
            primitive = definition.get("primitive")
            if primitive == "box":
                _keys(
                    definition, definition_path, required=("primitive", "size", "unit")
                )
                if definition["unit"] != "mm":
                    _raise_issue(
                        f"{definition_path}.unit",
                        "geometry_unit",
                        "must be mm",
                        code="invalid",
                    )
                result["projected"] = {
                    "kind": "box",
                    "size": _vector_formula(
                        definition["size"],
                        f"{definition_path}.size",
                        parameters,
                        length=3,
                        dimension="length",
                        unit="mm",
                        positive=True,
                    ),
                }
            elif primitive == "cylinder":
                _keys(
                    definition,
                    definition_path,
                    required=("primitive", "radius", "height", "axis", "unit"),
                )
                if definition["unit"] != "mm" or definition["axis"] not in {
                    "x",
                    "y",
                    "z",
                }:
                    _raise_issue(
                        definition_path,
                        "primitive:cylinder",
                        "requires unit mm and axis x, y, or z",
                        code="invalid",
                    )
                result["projected"] = {
                    "kind": "cylinder",
                    "radius": _scalar_formula(
                        definition["radius"],
                        f"{definition_path}.radius",
                        parameters,
                        dimension="length",
                        unit="mm",
                        positive=True,
                    ),
                    "height": _scalar_formula(
                        definition["height"],
                        f"{definition_path}.height",
                        parameters,
                        dimension="length",
                        unit="mm",
                        positive=True,
                    ),
                    "axis": definition["axis"],
                }
            elif primitive == "sphere":
                _keys(
                    definition,
                    definition_path,
                    required=("primitive", "radius", "unit"),
                )
                if definition["unit"] != "mm":
                    _raise_issue(
                        f"{definition_path}.unit",
                        "geometry_unit",
                        "must be mm",
                        code="invalid",
                    )
                result["projected"] = {
                    "kind": "sphere",
                    "radius": _scalar_formula(
                        definition["radius"],
                        f"{definition_path}.radius",
                        parameters,
                        dimension="length",
                        unit="mm",
                        positive=True,
                    ),
                }
            elif primitive == "cone":
                _keys(
                    definition,
                    definition_path,
                    required=(
                        "primitive",
                        "bottomRadius",
                        "topRadius",
                        "height",
                        "axis",
                        "unit",
                    ),
                )
                if definition["unit"] != "mm" or definition["axis"] not in {
                    "x",
                    "y",
                    "z",
                }:
                    _raise_issue(
                        definition_path,
                        "primitive:cone",
                        "requires unit mm and axis x, y, or z",
                        code="invalid",
                    )
                bottom = _resolved_scalar(
                    definition["bottomRadius"],
                    f"{definition_path}.bottomRadius",
                    parameters,
                    dimension="length",
                    nonnegative=True,
                )
                top = _resolved_scalar(
                    definition["topRadius"],
                    f"{definition_path}.topRadius",
                    parameters,
                    dimension="length",
                    nonnegative=True,
                )
                if bottom == 0 and top == 0:
                    _raise_issue(
                        definition_path,
                        "primitive:cone",
                        "at least one cone radius must resolve positive",
                        code="invalid",
                    )
                result["projected"] = {
                    "kind": "cone",
                    "bottom_radius": _scalar_formula(
                        definition["bottomRadius"],
                        f"{definition_path}.bottomRadius",
                        parameters,
                        dimension="length",
                        unit="mm",
                        nonnegative=True,
                    ),
                    "top_radius": _scalar_formula(
                        definition["topRadius"],
                        f"{definition_path}.topRadius",
                        parameters,
                        dimension="length",
                        unit="mm",
                        nonnegative=True,
                    ),
                    "height": _scalar_formula(
                        definition["height"],
                        f"{definition_path}.height",
                        parameters,
                        dimension="length",
                        unit="mm",
                        positive=True,
                    ),
                    "axis": definition["axis"],
                }
            elif primitive == "sheet":
                _keys(
                    definition, definition_path, required=("primitive", "size", "unit")
                )
                if definition["unit"] != "mm":
                    _raise_issue(
                        f"{definition_path}.unit",
                        "geometry_unit",
                        "must be mm",
                        code="invalid",
                    )
                result["projected"] = {
                    "kind": "sheet",
                    "size": _vector_formula(
                        definition["size"],
                        f"{definition_path}.size",
                        parameters,
                        length=2,
                        dimension="length",
                        unit="mm",
                        positive=True,
                    ),
                }
            else:
                _raise_issue(
                    f"{definition_path}.primitive",
                    f"primitive:{primitive}",
                    f"primitive {primitive!r} is unsupported",
                )
            dependencies[key] = []
            if primitive not in {"sheet", "plane"} and "materialId" not in item:
                _raise_issue(
                    f"{path}.materialId",
                    "geometry_material",
                    "volumetric primitive requires an explicit material",
                    code="invalid",
                )
        elif kind == "boolean":
            _keys(
                item,
                path,
                required=("id", "kind", "operation", "operands", "keepOperands"),
                optional=common_optional,
            )
            operation = item["operation"]
            if operation not in {"union", "subtract", "intersect"}:
                _raise_issue(
                    f"{path}.operation",
                    f"boolean:{operation}",
                    f"boolean {operation!r} is unsupported",
                )
            if _boolean(item["keepOperands"], f"{path}.keepOperands"):
                _raise_issue(
                    f"{path}.keepOperands",
                    "boolean:keep_operands",
                    "XFdtd recipe booleans consume operands",
                    code="lossy",
                )
            operands = _array(item["operands"], f"{path}.operands", maximum=512)
            if len(operands) < 2:
                _raise_issue(
                    f"{path}.operands",
                    "boolean_operands",
                    "must contain at least two ids",
                    code="invalid",
                )
            normalized_operands = [
                _identifier(operand, f"{path}.operands[{operand_index}]")
                for operand_index, operand in enumerate(operands)
            ]
            if len({operand.casefold() for operand in normalized_operands}) != len(
                normalized_operands
            ):
                _raise_issue(
                    f"{path}.operands",
                    "boolean_operands",
                    "contains duplicate operands",
                    code="invalid",
                )
            result["operation"] = operation
            result["operands"] = normalized_operands
            dependencies[key] = [operand.casefold() for operand in normalized_operands]
            if "materialId" not in item:
                _raise_issue(
                    f"{path}.materialId",
                    "geometry_material",
                    "boolean result requires an explicit material",
                    code="invalid",
                )
        else:
            _raise_issue(
                f"{path}.kind",
                f"geometry:{kind}",
                "must be primitive or boolean",
                code="invalid",
            )

        if "materialId" in item:
            material_id = _identifier(item["materialId"], f"{path}.materialId")
            if material_id.casefold() not in materials:
                _raise_issue(
                    f"{path}.materialId",
                    "geometry_material",
                    f"references unknown material {material_id!r}",
                    code="invalid",
                )
            result["materialId"] = material_id
        result["constructionOnly"] = _boolean(
            item.get("constructionOnly", False), f"{path}.constructionOnly"
        )
        transforms = _array(
            item.get("transforms", []), f"{path}.transforms", maximum=64
        )
        normalized_transforms: List[Dict[str, Any]] = []
        for transform_index, transform_raw in enumerate(transforms):
            transform_path = f"{path}.transforms[{transform_index}]"
            transform = _object(transform_raw, transform_path)
            transform_kind = transform.get("kind")
            if transform_kind == "translate":
                _keys(
                    transform,
                    transform_path,
                    required=("kind", "vector", "unit", "basis"),
                )
                if transform["unit"] != "mm" or transform["basis"] != "project":
                    _raise_issue(
                        transform_path,
                        "transform:translate",
                        "requires mm in project basis",
                        code="invalid",
                    )
                normalized_transforms.append(
                    {
                        "kind": "translate",
                        "vector": _vector_formula(
                            transform["vector"],
                            f"{transform_path}.vector",
                            parameters,
                            length=3,
                            dimension="length",
                            unit="mm",
                        ),
                    }
                )
            elif transform_kind == "rotate_axis_angle":
                _keys(
                    transform,
                    transform_path,
                    required=(
                        "kind",
                        "axis",
                        "angle",
                        "unit",
                        "basis",
                        "pivot",
                        "pivotUnit",
                    ),
                )
                if (
                    transform["unit"] != "deg"
                    or transform["basis"] != "project"
                    or transform["pivotUnit"] != "mm"
                ):
                    _raise_issue(
                        transform_path,
                        "transform:rotate_axis_angle",
                        "requires deg, mm pivot, and project basis",
                        code="invalid",
                    )
                axis_raw = _array(
                    transform["axis"], f"{transform_path}.axis", maximum=3
                )
                if len(axis_raw) != 3:
                    _raise_issue(
                        f"{transform_path}.axis",
                        "rotation_axis",
                        "must have three entries",
                        code="invalid",
                    )
                axis = [
                    _finite(value, f"{transform_path}.axis[{axis_index}]")
                    for axis_index, value in enumerate(axis_raw)
                ]
                norm = math.sqrt(sum(value * value for value in axis))
                if abs(norm - 1.0) > 1e-9:
                    _raise_issue(
                        f"{transform_path}.axis",
                        "rotation_axis",
                        "must be a unit vector",
                        code="invalid",
                    )
                normalized_transforms.append(
                    {
                        "kind": "rotate",
                        "axis": axis,
                        "angle": _scalar_formula(
                            transform["angle"],
                            f"{transform_path}.angle",
                            parameters,
                            dimension="angle",
                            unit="deg",
                        ),
                        "center": _vector_formula(
                            transform["pivot"],
                            f"{transform_path}.pivot",
                            parameters,
                            length=3,
                            dimension="length",
                            unit="mm",
                        ),
                    }
                )
            elif transform_kind == "rotate_euler":
                _raise_issue(
                    transform_path,
                    f"euler:{transform.get('convention')}",
                    "Euler rotations are not rewritten as axis-angle sequences",
                    code="lossy",
                )
            elif transform_kind == "scale":
                _keys(
                    transform,
                    transform_path,
                    required=("kind", "factors", "basis", "pivot", "pivotUnit"),
                )
                if transform["basis"] != "project" or transform["pivotUnit"] != "mm":
                    _raise_issue(
                        transform_path,
                        "transform:scale",
                        "requires mm pivot and project basis",
                        code="invalid",
                    )
                factors_raw = _array(
                    transform["factors"], f"{transform_path}.factors", maximum=3
                )
                if len(factors_raw) != 3:
                    _raise_issue(
                        f"{transform_path}.factors",
                        "scale",
                        "must have three entries",
                        code="invalid",
                    )
                factors: List[str] = []
                for factor_index, factor in enumerate(factors_raw):
                    factor_path = f"{transform_path}.factors[{factor_index}]"
                    resolved = _resolved_scalar(
                        factor, factor_path, parameters, dimension="dimensionless"
                    )
                    if resolved <= 0:
                        _raise_issue(
                            factor_path,
                            "negative_scale",
                            "XFdtd projection requires every scale factor positive",
                            code="lossy",
                        )
                    factors.append(
                        _scalar_formula(
                            factor,
                            factor_path,
                            parameters,
                            dimension="dimensionless",
                            unit="",
                            positive=True,
                        )
                    )
                normalized_transforms.append(
                    {
                        "kind": "scale",
                        "factors": factors,
                        "center": _vector_formula(
                            transform["pivot"],
                            f"{transform_path}.pivot",
                            parameters,
                            length=3,
                            dimension="length",
                            unit="mm",
                        ),
                    }
                )
            else:
                _raise_issue(
                    f"{transform_path}.kind",
                    f"transform:{transform_kind}",
                    f"transform {transform_kind!r} is unsupported",
                )
        result["transforms"] = normalized_transforms
        nodes[key] = item
        parsed[key] = result

    consumers: Dict[str, int] = {key: 0 for key in nodes}
    for node_key, operands in dependencies.items():
        for operand_key in operands:
            if operand_key not in nodes:
                _raise_issue(
                    f"$.geometry[{parsed[node_key]['id']}].operands",
                    "geometry_reference",
                    f"references unknown geometry {operand_key!r}",
                    code="invalid",
                )
            consumers[operand_key] += 1
            if consumers[operand_key] > 1:
                _raise_issue(
                    f"$.geometry[{parsed[node_key]['id']}].operands",
                    "geometry_fanout",
                    f"geometry {nodes[operand_key]['id']!r} has multiple consumers; destructive XFdtd recipes cannot preserve fan-out",
                    code="lossy",
                )
    indegree = {key: len(dependencies[key]) for key in nodes}
    next_nodes: Dict[str, List[str]] = {key: [] for key in nodes}
    for node_key, operands in dependencies.items():
        for operand_key in operands:
            next_nodes[operand_key].append(node_key)
    ready = sorted(key for key, degree in indegree.items() if degree == 0)
    order: List[str] = []
    while ready:
        key = ready.pop(0)
        order.append(key)
        for consumer in sorted(next_nodes[key]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort()
    if len(order) != len(nodes):
        _raise_issue(
            "$.geometry",
            "geometry_cycle",
            "contains a dependency cycle",
            code="invalid",
        )

    projected_nodes: List[Dict[str, Any]] = []
    generated_ids = {parsed[key]["id"].casefold() for key in parsed}
    for key in order:
        node = parsed[key]
        transforms = node["transforms"]
        base_id = (
            node["id"]
            if not transforms
            else _derived_geometry_id(node["id"], "base", 0)
        )
        if base_id.casefold() in generated_ids and base_id != node["id"]:
            _raise_issue(
                "$.geometry",
                "generated_id_collision",
                "derived geometry id collision",
                code="invalid",
            )
        generated_ids.add(base_id.casefold())
        if node["kind"] == "primitive":
            projected_node = {"id": base_id, "label": node["id"], **node["projected"]}
        else:
            operation = node["operation"]
            operands = list(node["operands"])
            if operation == "subtract":
                projected_node = {
                    "id": base_id,
                    "label": node["id"],
                    "kind": "subtract",
                    "base": operands[0],
                    "tools": operands[1:],
                }
            else:
                projected_node = {
                    "id": base_id,
                    "label": node["id"],
                    "kind": operation,
                    "inputs": operands,
                }
        projected_nodes.append(projected_node)
        previous = base_id
        for transform_index, transform in enumerate(transforms):
            terminal = transform_index == len(transforms) - 1
            transform_id = (
                node["id"]
                if terminal
                else _derived_geometry_id(node["id"], "transform", transform_index)
            )
            if transform_id.casefold() in generated_ids and transform_id != node["id"]:
                _raise_issue(
                    "$.geometry",
                    "generated_id_collision",
                    "derived transform id collision",
                    code="invalid",
                )
            generated_ids.add(transform_id.casefold())
            projected_transform = {
                "id": transform_id,
                "label": node["id"],
                "input": previous,
                **transform,
            }
            projected_nodes.append(projected_transform)
            previous = transform_id
    if len(projected_nodes) > MAX_X_FDTD_GEOMETRY_NODES:
        _raise_issue(
            "$.geometry",
            "projected_geometry_limit",
            "primitive/boolean nodes plus lowered transforms exceed "
            f"the XFdtd builder limit of {MAX_X_FDTD_GEOMETRY_NODES}",
            code="invalid",
        )
    terminal = {key for key, count in consumers.items() if count == 0}
    construction_only = {
        key for key, node in parsed.items() if node["constructionOnly"]
    }
    return projected_nodes, parsed, terminal, construction_only


def _normalize_projection_settings(
    settings: Mapping[str, Any]
) -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    root = _object(settings, "$.projectionSettings")
    _keys(
        root,
        "$.projectionSettings",
        required=("schemaVersion", "grid", "outerBoundary", "termination"),
    )
    if root["schemaVersion"] != X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION:
        _raise_issue(
            "$.projectionSettings.schemaVersion",
            "projection_settings_version",
            f"must be {X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION}",
            code="invalid",
        )
    grid = _object(root["grid"], "$.projectionSettings.grid")
    _keys(
        grid,
        "$.projectionSettings.grid",
        required=(
            "targetCellSize",
            "minimumCellRatio",
            "padding",
            "maximumStepFactor",
            "maximumCells",
        ),
    )

    def numeric_vector(
        value: Any, path: str, *, positive: bool = False, nonnegative: bool = False
    ) -> List[float]:
        raw = _array(value, path, maximum=3)
        if len(raw) != 3:
            _raise_issue(
                path,
                "projection_settings_vector",
                "must contain three numbers",
                code="invalid",
            )
        result = [_finite(entry, f"{path}[{index}]") for index, entry in enumerate(raw)]
        if positive and any(entry <= 0 for entry in result):
            _raise_issue(
                path,
                "projection_settings_range",
                "entries must be positive",
                code="invalid",
            )
        if nonnegative and any(entry < 0 for entry in result):
            _raise_issue(
                path,
                "projection_settings_range",
                "entries must be nonnegative",
                code="invalid",
            )
        return result

    target = _object(grid["targetCellSize"], "$.projectionSettings.grid.targetCellSize")
    _keys(
        target, "$.projectionSettings.grid.targetCellSize", required=("value", "unit")
    )
    if target["unit"] != "mm":
        _raise_issue(
            "$.projectionSettings.grid.targetCellSize.unit",
            "projection_settings_unit",
            "must be mm",
            code="invalid",
        )
    target_values = numeric_vector(
        target["value"], "$.projectionSettings.grid.targetCellSize.value", positive=True
    )
    minimum_ratio = numeric_vector(
        grid["minimumCellRatio"],
        "$.projectionSettings.grid.minimumCellRatio",
        positive=True,
    )
    if any(value > 1 for value in minimum_ratio):
        _raise_issue(
            "$.projectionSettings.grid.minimumCellRatio",
            "projection_settings_range",
            "entries must be at most one",
            code="invalid",
        )
    padding = _object(grid["padding"], "$.projectionSettings.grid.padding")
    _keys(
        padding,
        "$.projectionSettings.grid.padding",
        required=(
            "lower",
            "upper",
            "unit",
            "includeUnmeshedObjects",
            "includeCircuitComponents",
        ),
    )
    if padding["unit"] != "mm":
        _raise_issue(
            "$.projectionSettings.grid.padding.unit",
            "projection_settings_unit",
            "must be mm",
            code="invalid",
        )
    lower = numeric_vector(
        padding["lower"], "$.projectionSettings.grid.padding.lower", nonnegative=True
    )
    upper = numeric_vector(
        padding["upper"], "$.projectionSettings.grid.padding.upper", nonnegative=True
    )
    include_unmeshed = _boolean(
        padding["includeUnmeshedObjects"],
        "$.projectionSettings.grid.padding.includeUnmeshedObjects",
    )
    include_circuit = _boolean(
        padding["includeCircuitComponents"],
        "$.projectionSettings.grid.padding.includeCircuitComponents",
    )
    max_step = _finite(
        grid["maximumStepFactor"], "$.projectionSettings.grid.maximumStepFactor"
    )
    if max_step <= 0:
        _raise_issue(
            "$.projectionSettings.grid.maximumStepFactor",
            "projection_settings_range",
            "must be positive",
            code="invalid",
        )
    max_cells = _integer(
        grid["maximumCells"],
        "$.projectionSettings.grid.maximumCells",
        minimum=1,
        maximum=MAX_X_FDTD_GRID_CELLS,
    )

    boundary = _object(root["outerBoundary"], "$.projectionSettings.outerBoundary")
    _keys(
        boundary,
        "$.projectionSettings.outerBoundary",
        required=("absorptionType", "pmlLayers", "faces"),
    )
    absorption = boundary["absorptionType"]
    if absorption not in {"pml", "liao"}:
        _raise_issue(
            "$.projectionSettings.outerBoundary.absorptionType",
            "projection_settings_boundary",
            "must be pml or liao",
            code="invalid",
        )
    pml_layers = _integer(
        boundary["pmlLayers"],
        "$.projectionSettings.outerBoundary.pmlLayers",
        minimum=1,
        maximum=100,
    )
    faces = _object(boundary["faces"], "$.projectionSettings.outerBoundary.faces")
    face_names = ("xLower", "xUpper", "yLower", "yUpper", "zLower", "zUpper")
    _keys(faces, "$.projectionSettings.outerBoundary.faces", required=face_names)
    normalized_faces: Dict[str, str] = {}
    face_key = {
        "xLower": "x_lower",
        "xUpper": "x_upper",
        "yLower": "y_lower",
        "yUpper": "y_upper",
        "zLower": "z_lower",
        "zUpper": "z_upper",
    }
    for name in face_names:
        value = faces[name]
        if value not in {"absorbing", "pec", "pmc", "periodic"}:
            _raise_issue(
                f"$.projectionSettings.outerBoundary.faces.{name}",
                "projection_settings_boundary",
                "must be absorbing, pec, pmc, or periodic",
                code="invalid",
            )
        normalized_faces[face_key[name]] = value
    for lower_name, upper_name in (
        ("xLower", "xUpper"),
        ("yLower", "yUpper"),
        ("zLower", "zUpper"),
    ):
        if (faces[lower_name] == "periodic") != (faces[upper_name] == "periodic"):
            _raise_issue(
                "$.projectionSettings.outerBoundary.faces",
                "projection_settings_boundary",
                f"{lower_name} and {upper_name} periodic faces must be paired",
                code="invalid",
            )

    termination = _object(root["termination"], "$.projectionSettings.termination")
    _keys(
        termination,
        "$.projectionSettings.termination",
        required=("convergenceThresholdDb", "maximumTime"),
    )
    convergence = _finite(
        termination["convergenceThresholdDb"],
        "$.projectionSettings.termination.convergenceThresholdDb",
    )
    if convergence < -300 or convergence >= 0:
        _raise_issue(
            "$.projectionSettings.termination.convergenceThresholdDb",
            "projection_settings_range",
            "must be in [-300, 0)",
            code="invalid",
        )
    max_time = _object(
        termination["maximumTime"], "$.projectionSettings.termination.maximumTime"
    )
    _keys(
        max_time,
        "$.projectionSettings.termination.maximumTime",
        required=("value", "unit"),
    )
    if max_time["unit"] != "ns":
        _raise_issue(
            "$.projectionSettings.termination.maximumTime.unit",
            "projection_settings_unit",
            "must be ns",
            code="invalid",
        )
    maximum_time = _finite(
        max_time["value"], "$.projectionSettings.termination.maximumTime.value"
    )
    if maximum_time <= 0:
        _raise_issue(
            "$.projectionSettings.termination.maximumTime.value",
            "projection_settings_range",
            "must be positive",
            code="invalid",
        )

    normalized = {
        "schemaVersion": X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION,
        "grid": {
            "targetCellSize": {"value": target_values, "unit": "mm"},
            "minimumCellRatio": minimum_ratio,
            "padding": {
                "lower": lower,
                "upper": upper,
                "unit": "mm",
                "includeUnmeshedObjects": include_unmeshed,
                "includeCircuitComponents": include_circuit,
            },
            "maximumStepFactor": max_step,
            "maximumCells": max_cells,
        },
        "outerBoundary": {
            "absorptionType": absorption,
            "pmlLayers": pml_layers,
            "faces": {name: faces[name] for name in face_names},
        },
        "termination": {
            "convergenceThresholdDb": convergence,
            "maximumTime": {"value": maximum_time, "unit": "ns"},
        },
    }
    projected = {
        "grid": {
            "kind": "uniform_target",
            "target_cell_size": [
                f"{_ecmascript_number(value)} mm" for value in target_values
            ],
            "minimum_cell_ratio": [
                _ecmascript_number(value) for value in minimum_ratio
            ],
            "padding_cells": {
                "lower": [f"{_ecmascript_number(value)} mm" for value in lower],
                "upper": [f"{_ecmascript_number(value)} mm" for value in upper],
                "include_unmeshed_objects": include_unmeshed,
                "include_circuit_components": include_circuit,
            },
            "maximum_step_factor": _ecmascript_number(max_step),
            "maximum_cells": str(max_cells),
        },
        "boundaries": {
            "absorption_type": absorption,
            "pml_layers": str(pml_layers),
            "faces": normalized_faces,
        },
        "termination": {
            "convergence_threshold_db": convergence,
            "maximum_time": f"{_ecmascript_number(maximum_time)} ns",
        },
    }
    return normalized, projected


def _unit_vector(value: Any, path: str) -> List[float]:
    raw = _array(value, path, maximum=3)
    if len(raw) != 3:
        _raise_issue(
            path, "unit_vector", "must have exactly three entries", code="invalid"
        )
    result = [_finite(entry, f"{path}[{index}]") for index, entry in enumerate(raw)]
    if abs(math.sqrt(sum(entry * entry for entry in result)) - 1.0) > 1e-9:
        _raise_issue(path, "unit_vector", "must be normalized", code="invalid")
    return result


def _plane_wave_angles_and_polarization(
    propagation: Sequence[float], polarization: Sequence[float], path: str
) -> Tuple[float, float, str, bool]:
    if abs(sum(propagation[index] * polarization[index] for index in range(3))) > 1e-9:
        _raise_issue(
            f"{path}.polarization",
            "plane_wave_polarization",
            "must be orthogonal to propagationDirection",
            code="invalid",
        )
    radial = [-entry for entry in propagation]
    theta = math.acos(max(-1.0, min(1.0, radial[2])))
    sin_theta = math.sin(theta)
    if abs(sin_theta) <= 1e-12:
        if theta <= math.pi / 2:
            phi = math.atan2(polarization[1], polarization[0])
        else:
            phi = math.atan2(-polarization[1], -polarization[0])
    else:
        phi = math.atan2(radial[1], radial[0])
    if phi < 0:
        phi += 2 * math.pi
    e_theta = [
        math.cos(theta) * math.cos(phi),
        math.cos(theta) * math.sin(phi),
        -math.sin(theta),
    ]
    e_phi = [-math.sin(phi), math.cos(phi), 0.0]

    def match(basis: Sequence[float], sign: float) -> bool:
        return (
            max(abs(polarization[index] - sign * basis[index]) for index in range(3))
            <= 1e-9
        )

    if match(e_theta, 1.0):
        basis_name, invert = "theta", False
    elif match(e_theta, -1.0):
        basis_name, invert = "theta", True
    elif match(e_phi, 1.0):
        basis_name, invert = "phi", False
    elif match(e_phi, -1.0):
        basis_name, invert = "phi", True
    else:
        _raise_issue(
            f"{path}.polarization",
            "plane_wave_arbitrary_polarization",
            "the reviewed /2 builder preserves only pure local E-theta or E-phi polarization",
            code="lossy",
        )
    theta_degrees = (
        0.0
        if abs(theta) < 1e-14
        else (180.0 if abs(theta - math.pi) < 1e-14 else math.degrees(theta))
    )
    phi_degrees = 0.0 if abs(phi) < 1e-14 else math.degrees(phi)
    return theta_degrees, phi_degrees, basis_name, invert


def _normalize_single_frequency_sampling(
    value: Any,
    path: str,
    parameters: Mapping[str, Mapping[str, Any]],
) -> Tuple[Any, str, float]:
    sampling = _object(value, path)
    _keys(sampling, path, required=("kind", "value", "unit"))
    if sampling["kind"] != "single":
        _raise_issue(
            f"{path}.kind",
            "frequency_sampling",
            "XFdtd /2 supports exactly one frequency",
            code="lossy",
        )
    if sampling["unit"] != "GHz":
        _raise_issue(f"{path}.unit", "frequency_unit", "must be GHz", code="invalid")
    formula = _scalar_formula(
        sampling["value"],
        f"{path}.value",
        parameters,
        dimension="frequency",
        unit="GHz",
        positive=True,
    )
    resolved = _resolved_scalar(
        sampling["value"],
        f"{path}.value",
        parameters,
        dimension="frequency",
        positive=True,
    )
    return sampling["value"], formula, resolved


def _same_scalar(left: Any, right: Any) -> bool:
    # Both values have already passed the finite scalar/reference validator.
    # Numeric equality retains 1 == 1.0 without serializing an owned document.
    return left == right


def _angular_range(
    value: Any,
    path: str,
    parameters: Mapping[str, Mapping[str, Any]],
    *,
    theta: bool,
) -> Dict[str, str]:
    sampling = _object(value, path)
    kind = sampling.get("kind")
    if kind == "single":
        _keys(sampling, path, required=("kind", "value", "unit"))
        if sampling["unit"] != "deg":
            _raise_issue(f"{path}.unit", "angle_unit", "must be deg", code="invalid")
        resolved = _resolved_scalar(
            sampling["value"], f"{path}.value", parameters, dimension="angle"
        )
        if theta and not 0 <= resolved <= 180:
            _raise_issue(
                f"{path}.value",
                "far_field_theta",
                "must resolve within [0, 180] deg",
                code="invalid",
            )
        formula = _scalar_formula(
            sampling["value"],
            f"{path}.value",
            parameters,
            dimension="angle",
            unit="deg",
        )
        return {"start": formula, "stop": formula, "step": "1 deg"}
    if kind == "linear":
        _keys(sampling, path, required=("kind", "start", "stop", "points", "unit"))
        if sampling["unit"] != "deg":
            _raise_issue(f"{path}.unit", "angle_unit", "must be deg", code="invalid")
        points = _integer(
            sampling["points"], f"{path}.points", minimum=2, maximum=1_000_000
        )
        start_value = _resolved_scalar(
            sampling["start"], f"{path}.start", parameters, dimension="angle"
        )
        stop_value = _resolved_scalar(
            sampling["stop"], f"{path}.stop", parameters, dimension="angle"
        )
        if stop_value < start_value:
            _raise_issue(
                path,
                "far_field_angle_range",
                "stop must not precede start",
                code="invalid",
            )
        if theta and (start_value < 0 or stop_value > 180):
            _raise_issue(
                path,
                "far_field_theta",
                "theta range must stay within [0, 180] deg",
                code="invalid",
            )
        start_formula = _scalar_formula(
            sampling["start"],
            f"{path}.start",
            parameters,
            dimension="angle",
            unit="deg",
        )
        stop_formula = _scalar_formula(
            sampling["stop"], f"{path}.stop", parameters, dimension="angle", unit="deg"
        )
        step = f"(({stop_formula}) - ({start_formula})) / {points - 1}"
        return {"start": start_formula, "stop": stop_formula, "step": step}
    _raise_issue(
        f"{path}.kind",
        "far_field_angular_sampling",
        "only single and linear angular sampling are supported",
        code="lossy",
    )
    raise AssertionError("unreachable")


def project_canonical_simulation_to_xfdtd(
    canonical_model: Mapping[str, Any],
    projection_settings: Mapping[str, Any],
    *,
    expected_canonical_model_sha256: str | None = None,
    binding_format: str = CANONICAL_MODEL_BINDING,
) -> Dict[str, Any]:
    """Project one exact canonical subset into a normalized XFdtd /2 payload.

    The return value is owned YAML data and contains ``builderPayload`` plus
    complete canonical/settings/profile/project hash lineage.  This function
    performs no filesystem writes and launches no process.
    """

    model = _object(canonical_model, "$")
    _keys(
        model,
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
    )
    schema = _object(model["schema"], "$.schema")
    _keys(schema, "$.schema", required=("name", "version"))
    if (
        schema["name"] != CANONICAL_SCHEMA_NAME
        or schema["version"] != CANONICAL_SCHEMA_VERSION
    ):
        _raise_issue(
            "$.schema",
            "canonical_schema_version",
            f"requires {CANONICAL_SCHEMA_NAME}/1.0",
            code="invalid",
        )
    model_id = _identifier(model["id"], "$.id")
    units = _object(model["units"], "$.units")
    _keys(units, "$.units", required=tuple(_CANONICAL_UNITS))
    if dict(units) != dict(_CANONICAL_UNITS):
        _raise_issue(
            "$.units",
            "canonical_units",
            "must equal the fixed canonical unit system",
            code="invalid",
        )
    if model["coordinateSystem"] != "right_handed_z_up":
        _raise_issue(
            "$.coordinateSystem",
            "coordinate_system",
            "must be right_handed_z_up",
            code="invalid",
        )

    canonicalized = _canonicalize_model_for_jcs(model)
    if binding_format == CANONICAL_MODEL_BINDING:
        canonical_document = yaml_dumps(canonicalized, sort_keys=True)
        model_sha256 = canonical_data_sha256(canonicalized, "canonical-model")
    elif binding_format == "legacy-jcs-v1":
        canonical_document, model_sha256 = _sha256_jcs(canonicalized)
    else:
        raise ValueError("Unsupported canonical model binding format")
    if expected_canonical_model_sha256 is not None:
        if not isinstance(
            expected_canonical_model_sha256, str
        ) or not _SHA256_RE.fullmatch(expected_canonical_model_sha256):
            _raise_issue(
                "$.expectedCanonicalModelSha256",
                "canonical_hash",
                "must be a lowercase SHA-256 digest",
                code="invalid",
            )
        if expected_canonical_model_sha256 != model_sha256:
            _raise_issue(
                "$.expectedCanonicalModelSha256",
                "canonical_hash_mismatch",
                f"expected {expected_canonical_model_sha256}, recomputed {model_sha256}",
                code="invalid",
            )

    # Translate the same normalized graph that was hash-bound.  In particular,
    # this makes caller array order and commutative boolean operand order unable
    # to alter the emitted project payload behind one canonical model hash.
    model = canonicalized
    projected_parameters, parameters = _normalize_parameters(model)
    materials = _normalize_materials(model, parameters)
    projected_geometry, geometry, terminal, construction_only = _normalize_geometry(
        model, parameters, materials
    )
    normalized_settings, settings_projection = _normalize_projection_settings(
        projection_settings
    )

    raw_boundaries = _array(model["boundaries"], "$.boundaries", maximum=256)
    if raw_boundaries:
        _raise_issue(
            "$.boundaries",
            "canonical_geometry_targeted_boundaries",
            "XFdtd /2 outer-grid faces are not equivalent to canonical geometry-targeted boundaries; use explicit projectionSettings.outerBoundary only when the canonical study has no boundary objects",
            code="lossy",
        )

    raw_studies = _array(model["studies"], "$.studies", maximum=64)
    if len(raw_studies) != 1:
        _raise_issue(
            "$.studies",
            "study_count",
            "XFdtd /2 requires exactly one study",
            code="unsupported",
        )
    study = _object(raw_studies[0], "$.studies[0]")
    _keys(
        study,
        "$.studies[0]",
        required=(
            "id",
            "kind",
            "geometryIds",
            "excitationIds",
            "boundaryIds",
            "monitorIds",
            "outputs",
        ),
        optional=("frequencies", "duration", "mesh"),
    )
    _identifier(study["id"], "$.studies[0].id")
    if study["kind"] != "frequency_domain_em":
        _raise_issue(
            "$.studies[0].kind",
            f"study:{study['kind']}",
            "the reviewed /2 projection supports one single-frequency frequency_domain_em request",
        )
    if "duration" in study:
        _raise_issue(
            "$.studies[0].duration",
            "study_duration",
            "frequency-domain projection cannot preserve a canonical duration",
            code="lossy",
        )
    mesh = _object(study["mesh"], "$.studies[0].mesh") if "mesh" in study else {}
    _keys(
        mesh,
        "$.studies[0].mesh",
        required=(),
        optional=(
            "maxElementSize",
            "cellsPerWavelength",
            "adaptivePasses",
            "convergenceDelta",
        ),
    )
    if mesh:
        _raise_issue(
            "$.studies[0].mesh",
            "canonical_mesh",
            "canonical FEM-style mesh controls cannot be relabeled as XFdtd grid controls; supply exact grid controls in projectionSettings",
            code="lossy",
        )
    if "frequencies" not in study:
        _raise_issue(
            "$.studies[0].frequencies", "study_frequency", "is required", code="invalid"
        )
    frequency_scalar, frequency_formula, _ = _normalize_single_frequency_sampling(
        study["frequencies"], "$.studies[0].frequencies", parameters
    )

    geometry_ids = _array(
        study["geometryIds"], "$.studies[0].geometryIds", maximum=1024
    )
    active_geometry: List[str] = []
    for index, value in enumerate(geometry_ids):
        identifier = _identifier(value, f"$.studies[0].geometryIds[{index}]")
        key = identifier.casefold()
        if key not in geometry:
            _raise_issue(
                f"$.studies[0].geometryIds[{index}]",
                "study_geometry",
                f"references unknown geometry {identifier!r}",
                code="invalid",
            )
        if key not in terminal:
            _raise_issue(
                f"$.studies[0].geometryIds[{index}]",
                "study_geometry",
                f"{identifier!r} is consumed by another construction node",
                code="invalid",
            )
        if key in construction_only:
            _raise_issue(
                f"$.studies[0].geometryIds[{index}]",
                "study_geometry",
                f"{identifier!r} is constructionOnly",
                code="invalid",
            )
        if key in {entry.casefold() for entry in active_geometry}:
            _raise_issue(
                f"$.studies[0].geometryIds[{index}]",
                "study_geometry",
                "duplicates an earlier geometry",
                code="invalid",
            )
        active_geometry.append(geometry[key]["id"])
    expected_active = {key for key in terminal if key not in construction_only}
    if {value.casefold() for value in active_geometry} != expected_active:
        missing = sorted(
            geometry[key]["id"]
            for key in expected_active - {value.casefold() for value in active_geometry}
        )
        _raise_issue(
            "$.studies[0].geometryIds",
            "study_geometry_totality",
            "must select every non-construction terminal geometry; missing: "
            + ", ".join(missing),
            code="lossy",
        )

    material_selections: Dict[str, List[str]] = {}
    for geometry_id in active_geometry:
        node = geometry[geometry_id.casefold()]
        material_id = node.get("materialId")
        if not isinstance(material_id, str):
            _raise_issue(
                f"$.geometry[{geometry_id}].materialId",
                "geometry_material",
                "study geometry requires one explicit material",
                code="invalid",
            )
        material_selections.setdefault(material_id.casefold(), []).append(geometry_id)
    projected_materials: List[Dict[str, Any]] = []
    for material_key in sorted(material_selections):
        projected = copy.deepcopy(materials[material_key]["projected"])
        projected["selections"] = sorted(
            material_selections[material_key], key=_utf16_key
        )
        projected_materials.append(projected)

    raw_excitations = _array(model["excitations"], "$.excitations", maximum=128)
    excitation_ids = _array(
        study["excitationIds"], "$.studies[0].excitationIds", maximum=128
    )
    if len(raw_excitations) != 1 or len(excitation_ids) != 1:
        _raise_issue(
            "$.excitations",
            "single_plane_wave",
            "XFdtd /2 requires exactly one declared and selected plane wave",
        )
    excitation = _object(raw_excitations[0], "$.excitations[0]")
    excitation_id = _identifier(excitation["id"], "$.excitations[0].id")
    if excitation.get("kind") != "plane_wave":
        _raise_issue(
            "$.excitations[0].kind",
            f"excitation:{excitation.get('kind')}",
            "only plane_wave is supported",
        )
    _keys(
        excitation,
        "$.excitations[0]",
        required=(
            "id",
            "kind",
            "propagationDirection",
            "polarization",
            "amplitude",
            "phase",
        ),
    )
    if (
        _identifier(excitation_ids[0], "$.studies[0].excitationIds[0]").casefold()
        != excitation_id.casefold()
    ):
        _raise_issue(
            "$.studies[0].excitationIds[0]",
            "study_excitation",
            "must select the declared plane wave",
            code="invalid",
        )
    propagation = _unit_vector(
        excitation["propagationDirection"], "$.excitations[0].propagationDirection"
    )
    polarization = _unit_vector(
        excitation["polarization"], "$.excitations[0].polarization"
    )
    theta, phi, polarization_name, invert_phase = _plane_wave_angles_and_polarization(
        propagation, polarization, "$.excitations[0]"
    )
    projected_faces = settings_projection["boundaries"]["faces"]
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        if projected_faces[f"{axis_name}_lower"] != "periodic":
            continue
        if abs(propagation[axis_index]) > 1e-12:
            _raise_issue(
                f"$.projectionSettings.outerBoundary.faces.{axis_name}",
                "periodic_phase_shift",
                "the reviewed /2 builder emits zero-phase periodic faces, but the "
                f"plane wave has a nonzero {axis_name}-directed propagation component",
                code="lossy",
            )
    amplitude = _object(excitation["amplitude"], "$.excitations[0].amplitude")
    _keys(amplitude, "$.excitations[0].amplitude", required=("value", "unit"))
    if amplitude["unit"] != "V/m":
        _raise_issue(
            "$.excitations[0].amplitude.unit",
            "plane_wave_amplitude_unit",
            "must be V/m",
            code="invalid",
        )
    if isinstance(amplitude["value"], Mapping):
        _raise_issue(
            "$.excitations[0].amplitude.value",
            "electric_field_parameter",
            "XFdtd /2 cannot declare a V/m-dimension project parameter without scalarizing its dimension",
            code="lossy",
        )
    amplitude_value = _resolved_scalar(
        amplitude["value"],
        "$.excitations[0].amplitude.value",
        parameters,
        dimension="electric_field",
        positive=True,
    )
    phase = _object(excitation["phase"], "$.excitations[0].phase")
    _keys(phase, "$.excitations[0].phase", required=("value", "unit"))
    if phase["unit"] != "deg":
        _raise_issue(
            "$.excitations[0].phase.unit",
            "plane_wave_phase_unit",
            "must be deg",
            code="invalid",
        )
    phase_formula = _scalar_formula(
        phase["value"],
        "$.excitations[0].phase.value",
        parameters,
        dimension="angle",
        unit="deg",
    )
    if invert_phase:
        phase_formula = f"({phase_formula}) + 180 deg"
    projected_source = {
        "id": excitation_id,
        "label": excitation_id,
        "kind": "plane_wave",
        "waveform": {
            "kind": "sinusoid",
            "frequency": frequency_formula,
            "phase": phase_formula,
        },
        "incident_theta": f"{_ecmascript_number(theta)} deg",
        "incident_phi": f"{_ecmascript_number(phi)} deg",
        "polarization": polarization_name,
        "amplitude": _ecmascript_number(amplitude_value),
    }

    boundary_ids = _array(study["boundaryIds"], "$.studies[0].boundaryIds", maximum=256)
    if boundary_ids:
        _raise_issue(
            "$.studies[0].boundaryIds",
            "canonical_boundaries",
            "must be empty because XFdtd outer-grid settings are separately explicit",
            code="lossy",
        )

    raw_monitors = _array(model["monitors"], "$.monitors", maximum=128)
    monitor_ids = _array(study["monitorIds"], "$.studies[0].monitorIds", maximum=128)
    if not raw_monitors:
        _raise_issue(
            "$.monitors",
            "field_monitor",
            "at least one supported field monitor is required",
            code="invalid",
        )
    selected_monitor_list = [
        _identifier(value, f"$.studies[0].monitorIds[{index}]").casefold()
        for index, value in enumerate(monitor_ids)
    ]
    selected_monitor_keys = set(selected_monitor_list)
    if len(selected_monitor_keys) != len(selected_monitor_list):
        _raise_issue(
            "$.studies[0].monitorIds",
            "duplicate_monitor_reference",
            "contains duplicate monitor ids",
            code="invalid",
        )
    projected_monitors: List[Dict[str, Any]] = []
    declared_monitor_keys: Set[str] = set()
    expected_outputs: Set[str] = set()
    for index, raw_monitor in enumerate(raw_monitors):
        path = f"$.monitors[{index}]"
        monitor = _object(raw_monitor, path)
        identifier = _identifier(monitor.get("id"), f"{path}.id")
        key = identifier.casefold()
        if key in declared_monitor_keys:
            _raise_issue(
                f"{path}.id",
                "duplicate_id",
                f"duplicates monitor {identifier!r}",
                code="invalid",
            )
        declared_monitor_keys.add(key)
        if key not in selected_monitor_keys:
            _raise_issue(
                path,
                "unused_monitor",
                "every declared monitor must be selected by the sole study",
                code="lossy",
            )
        if monitor.get("kind") == "near_field":
            _raise_issue(
                path,
                "monitor:near_field_cartesian_grid",
                "XFdtd /2 native-grid plane sensors cannot preserve the canonical Cartesian grid, components, sampling, and complex-representation contract",
                code="lossy",
            )
        if monitor.get("kind") == "near_field_native_plane":
            _keys(
                monitor,
                path,
                required=(
                    "id",
                    "kind",
                    "fields",
                    "position",
                    "normal",
                    "unit",
                    "coordinateFrame",
                    "samplingGrid",
                    "sampling",
                ),
            )
            fields = _array(monitor["fields"], f"{path}.fields", maximum=2)
            if not fields:
                _raise_issue(
                    f"{path}.fields",
                    "monitor:near_field_fields",
                    "must contain E and/or H",
                    code="invalid",
                )
            normalized_fields: List[str] = []
            for field_index, field in enumerate(fields):
                if not isinstance(field, str) or field not in {"E", "H"}:
                    _raise_issue(
                        f"{path}.fields[{field_index}]",
                        "monitor:near_field_field",
                        "must be E or H",
                    )
                normalized_fields.append(field)
            if len(set(normalized_fields)) != len(normalized_fields):
                _raise_issue(
                    f"{path}.fields",
                    "monitor:near_field_fields",
                    "must not contain duplicates",
                    code="invalid",
                )
            if monitor["unit"] != "mm":
                _raise_issue(
                    f"{path}.unit",
                    "near_field_position_unit",
                    "must be mm",
                    code="invalid",
                )
            if monitor["coordinateFrame"] != "project":
                _raise_issue(
                    f"{path}.coordinateFrame",
                    "near_field_coordinate_frame",
                    "must be project",
                    code="lossy",
                )
            if monitor["samplingGrid"] != "solver_native":
                _raise_issue(
                    f"{path}.samplingGrid",
                    "monitor:near_field_native_plane",
                    "must be solver_native; explicit Cartesian sample coordinates are not supported",
                    code="lossy",
                )
            sampling = _object(monitor["sampling"], f"{path}.sampling")
            _keys(
                sampling,
                f"{path}.sampling",
                required=("domain", "frequencies"),
            )
            if sampling["domain"] != "frequency":
                _raise_issue(
                    f"{path}.sampling.domain",
                    "monitor:near_field_frequency_sampling",
                    "must be frequency",
                    code="lossy",
                )
            monitor_frequency, _, _ = _normalize_single_frequency_sampling(
                sampling["frequencies"],
                f"{path}.sampling.frequencies",
                parameters,
            )
            if not _same_scalar(monitor_frequency, frequency_scalar):
                _raise_issue(
                    f"{path}.sampling.frequencies",
                    "near_field_frequency",
                    "must be structurally identical to the single study frequency",
                    code="lossy",
                )
            quantities_by_field = {
                "E": "electric_field",
                "H": "magnetic_field",
            }
            for field in normalized_fields:
                expected_outputs.add(
                    "near_field_e" if field == "E" else "near_field_h"
                )
            projected_monitors.append(
                {
                    "id": identifier,
                    "label": identifier,
                    "kind": "near_field_plane",
                    "domain": "frequency",
                    "sampling_grid": "native_fdtd",
                    "quantities": [
                        quantities_by_field[field]
                        for field in sorted(normalized_fields, key=_utf16_key)
                    ],
                    "position": _vector_formula(
                        monitor["position"],
                        f"{path}.position",
                        parameters,
                        length=3,
                        dimension="length",
                        unit="mm",
                    ),
                    "normal": _unit_vector(monitor["normal"], f"{path}.normal"),
                }
            )
            continue
        _keys(
            monitor,
            path,
            required=(
                "id",
                "kind",
                "theta",
                "phi",
                "frequencies",
                "polarization",
                "quantity",
                "normalization",
            ),
        )
        if monitor["kind"] != "far_field":
            _raise_issue(
                f"{path}.kind",
                f"monitor:{monitor['kind']}",
                "only far_field is supported",
            )
        if monitor["quantity"] != "electric_field":
            _raise_issue(
                f"{path}.quantity",
                f"monitor:far_field_quantity_{monitor['quantity']}",
                "raw far-zone source does not certify gain, directivity, or realized-gain semantics",
                code="lossy",
            )
        if monitor["polarization"] != "total":
            _raise_issue(
                f"{path}.polarization",
                f"monitor:far_field_polarization_{monitor['polarization']}",
                "raw far-zone source does not select a certified polarization component",
                code="lossy",
            )
        if monitor["normalization"] != "absolute":
            _raise_issue(
                f"{path}.normalization",
                "monitor:far_field_normalization",
                "normalized far-field semantics are unsupported",
                code="lossy",
            )
        monitor_frequency, _, _ = _normalize_single_frequency_sampling(
            monitor["frequencies"], f"{path}.frequencies", parameters
        )
        if not _same_scalar(monitor_frequency, frequency_scalar):
            _raise_issue(
                f"{path}.frequencies",
                "far_field_frequency",
                "must be structurally identical to the single study frequency",
                code="lossy",
            )
        projected_monitors.append(
            {
                "id": identifier,
                "label": identifier,
                "kind": "far_zone",
                "domain": "frequency",
                "data": "raw_far_zone_fields",
                "coordinate_system": "theta_phi",
                "theta": _angular_range(
                    monitor["theta"], f"{path}.theta", parameters, theta=True
                ),
                "phi": _angular_range(
                    monitor["phi"], f"{path}.phi", parameters, theta=False
                ),
            }
        )
        expected_outputs.add("far_field")
    if selected_monitor_keys != declared_monitor_keys:
        unknown = sorted(selected_monitor_keys - declared_monitor_keys)
        _raise_issue(
            "$.studies[0].monitorIds",
            "study_monitor",
            "references unknown monitors: " + ", ".join(unknown),
            code="invalid",
        )

    outputs = _array(study["outputs"], "$.studies[0].outputs", maximum=6)
    normalized_outputs = [
        _text(output, f"$.studies[0].outputs[{index}]", maximum=32)
        for index, output in enumerate(outputs)
    ]
    if len(set(normalized_outputs)) != len(normalized_outputs):
        _raise_issue(
            "$.studies[0].outputs",
            "study_outputs",
            "must not contain duplicates",
            code="invalid",
        )
    if set(normalized_outputs) != expected_outputs:
        _raise_issue(
            "$.studies[0].outputs",
            "study_outputs",
            "must request exactly the outputs implied by the selected monitors: "
            + ", ".join(sorted(expected_outputs, key=_utf16_key)),
            code="lossy",
        )

    payload: Dict[str, Any] = {
        "schema_version": X_FDTD_PROJECT_SCHEMA_VERSION,
        "model": {"label": model_id, "length_unit": "mm"},
        "parameters": projected_parameters,
        "geometry": {"nodes": projected_geometry, "outputs": active_geometry},
        "materials": projected_materials,
        "grid": settings_projection["grid"],
        "sources": [projected_source],
        "boundaries": settings_projection["boundaries"],
        "monitors": projected_monitors,
        "study": {
            "kind": "time_domain_em",
            "source": excitation_id,
            "frequencies": [frequency_formula],
            "field_normalization": "none",
            "termination": settings_projection["termination"],
            "create_solver_input": False,
            "run": False,
        },
    }
    builder_contract = normalize_xfdtd_project_payload(payload, legacy_read_only=binding_format == "legacy-jcs-v1")
    normalized_payload = copy.deepcopy(dict(builder_contract.canonical_payload))
    # ``target_xfdtd_version`` is builder-owned normalization evidence rather
    # than an accepted /2 input key.  Return a payload that can be passed back
    # into the public builder without weakening its unknown-key rejection.
    normalized_payload.pop("target_xfdtd_version", None)
    if binding_format == "legacy-jcs-v1":
        _, settings_sha256 = _sha256_jcs(normalized_settings)
        _, capability_sha256 = _sha256_jcs(REMCOM_XFDTD_CANONICAL_CAPABILITIES)
        _, constraints_sha256 = _sha256_jcs(REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS)
    else:
        settings_sha256 = canonical_data_sha256(normalized_settings, "xfdtd-settings")
        capability_sha256 = canonical_data_sha256(dict(REMCOM_XFDTD_CANONICAL_CAPABILITIES), "xfdtd-capabilities")
        constraints_sha256 = canonical_data_sha256(dict(REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS), "xfdtd-constraints")
    binding = {
        "schemaVersion": X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION if binding_format == "legacy-jcs-v1" else "metaclaw.remcom.xfdtd.canonical_projection/2",
        "canonicalModelSha256": model_sha256,
        "projectionSettingsSha256": settings_sha256,
        "capabilityProfileSha256": capability_sha256,
        "projectionConstraintsSha256": constraints_sha256,
        "builderPayloadSha256": builder_contract.payload_sha256,
    }
    if binding_format != "legacy-jcs-v1":
        binding["builderBindingFormat"] = builder_contract.binding_format
    if binding_format == "legacy-jcs-v1":
        _, binding_sha256 = _sha256_jcs(binding)
    else:
        binding_sha256 = canonical_data_sha256(binding, "xfdtd-projection")
    lifecycle = copy.deepcopy(REMCOM_XFDTD_CANONICAL_CAPABILITIES["lifecycle"])
    blocking_reasons = [
        "macro_not_executed_in_visible_xfdtd_ui",
        "native_project_not_created_or_read_back",
        "simulation_run_directory_not_created",
        "expected_output_paths_not_reviewed",
    ]
    if "near-field" in builder_contract.requested_domains:
        blocking_reasons.append("proprietary_near_field_result_not_parsed")
    if "far-field" in builder_contract.requested_domains:
        blocking_reasons.append("proprietary_far_field_result_not_parsed")
    blocking_reasons.append("scientific_semantics_and_convergence_not_certified")
    return {
        "schemaVersion": X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION if binding_format == "legacy-jcs-v1" else "metaclaw.remcom.xfdtd.canonical_projection/2",
        "target": "remcom_xfdtd",
        "builderPayload": normalized_payload,
        "metadata": {
            "canonicalSchemaName": CANONICAL_SCHEMA_NAME,
            "canonicalSchemaVersion": CANONICAL_SCHEMA_VERSION,
            "canonicalModelId": model_id,
            ("canonicalModelJson" if binding_format == "legacy-jcs-v1" else "canonicalModelYaml"): canonical_document,
            **({} if binding_format == "legacy-jcs-v1" else {"modelBindingFormat": binding_format, "bindingFormat": CANONICAL_DATA_BINDING}),
            "canonicalModelSha256": model_sha256,
            "projectionSettings": copy.deepcopy(dict(normalized_settings)),
            "projectionSettingsSha256": settings_sha256,
            "capabilityProfile": copy.deepcopy(
                dict(REMCOM_XFDTD_CANONICAL_CAPABILITIES)
            ),
            "capabilityProfileSha256": capability_sha256,
            "projectionConstraints": copy.deepcopy(
                dict(REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS)
            ),
            "projectionConstraintsSha256": constraints_sha256,
            "builderSchemaVersion": X_FDTD_PROJECT_SCHEMA_VERSION,
            "builderPayloadSha256": builder_contract.payload_sha256,
            **({} if binding_format == "legacy-jcs-v1" else {"builderBindingFormat": builder_contract.binding_format}),
            "binding": binding,
            "bindingSha256": binding_sha256,
            "exact": True,
            "artifactStage": "deterministic_source",
            "lifecycle": lifecycle,
            "claims": {
                "macroSourceEmittable": True,
                "macroExecuted": False,
                "nativeProjectCreated": False,
                "physicsReadBack": False,
                "solverInputCreated": False,
                "solverLaunched": False,
                "resultParsed": False,
                "scientificallyValidated": False,
            },
            "blockingReasons": blocking_reasons,
        },
    }


__all__ = [
    "CANONICAL_SCHEMA_NAME",
    "CANONICAL_SCHEMA_VERSION",
    "REMCOM_XFDTD_CANONICAL_CAPABILITIES",
    "REMCOM_XFDTD_CANONICAL_PROJECTION_CONSTRAINTS",
    "X_FDTD_CANONICAL_PROJECTION_SCHEMA_VERSION",
    "X_FDTD_PROJECTION_SETTINGS_SCHEMA_VERSION",
    "XfdtdCanonicalProjectionError",
    "project_canonical_simulation_to_xfdtd",
]
