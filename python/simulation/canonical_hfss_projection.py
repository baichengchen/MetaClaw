"""Deterministic canonical-simulation v1 -> HFSS SimIR 0.1 projection.

This module is intentionally a *no-launch* boundary.  It validates one canonical
model, recomputes its RFC 8785/JCS SHA-256 in Python, lowers only the semantics
that :class:`adapters.hfss_adapter.HfssPyaedtAdapter` currently preserves, and
then asks that adapter for a no-launch compatibility/readback plan.  Unsupported
features are errors; there is no approximation or default-invention mode.

The generated SimIR remains the authority consumed by the existing hash-bound
HFSS runner.  Launch authorization, license checkout, AEDT ownership, solving,
and scientific certification belong to later gates and are never performed
here.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from metaclaw_core.canonical_yaml import CANONICAL_MODEL_BINDING, canonical_data_sha256
from metaclaw_core.yaml_io import dumps as yaml_dumps, read_yaml
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence

try:
    from canonical_jcs import (
        CanonicalJcsError,
        ecmascript_number as _shared_ecmascript_number,
        jcs_json as _shared_jcs_json,
        sha256_jcs as _shared_sha256_jcs,
        utf16_sort_key as _shared_utf16_sort_key,
        validate_i_json as _shared_validate_i_json,
    )
except ImportError:  # pragma: no cover - package import mode
    from .canonical_jcs import (
        CanonicalJcsError,
        ecmascript_number as _shared_ecmascript_number,
        jcs_json as _shared_jcs_json,
        sha256_jcs as _shared_sha256_jcs,
        utf16_sort_key as _shared_utf16_sort_key,
        validate_i_json as _shared_validate_i_json,
    )


CANONICAL_SCHEMA_NAME = "metaclaw.canonical_simulation"
CANONICAL_SCHEMA_VERSION = "1.0"
SIMIR_SCHEMA_NAME = "metaclaw.simir"
SIMIR_SCHEMA_VERSION = "0.1"
PROJECTION_SCHEMA = "metaclaw.canonical_hfss_projection/1.0"
PROJECTION_VERSION = "1.0"
DETERMINISTIC_CREATED_AT = "1970-01-01T00:00:00Z"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CANONICAL_SCHEMA_PATH = (
    _REPO_ROOT / "src" / "agents" / "ir" / "canonical-simulation.schema.yaml"
)
_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_FLOAT_TOLERANCE = 1.0e-10
_MAX_SAMPLING_POINTS_PER_AXIS = 1_000_000
_MAX_FAR_FIELD_SAMPLES = 1_000_000
_MAX_TOTAL_FIELD_SAMPLES = 10_000_000
_HFSS_PARAMETER_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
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


_HFSS_CANONICAL_CAPABILITY_PROFILE: Dict[str, Any] = {
    "profileVersion": "1.0",
    "target": "hfss",
    "canonicalSchemaVersions": ["1.0"],
    "projectGeneration": "solver_script",
    "lifecycle": {
        "deterministicSource": {
            "status": "certified",
            "evidence": [
                "python/simulation/test_canonical_hfss_projection.py",
                "src/__tests__/canonical-simulation-contract.test.ts",
            ],
        },
        "nativeProjectMaterialization": {
            "status": "implemented_unverified",
            "evidence": [],
        },
        "physicsSetup": {"status": "implemented_unverified", "evidence": []},
        "solverInputGeneration": {
            "status": "implemented_unverified",
            "evidence": [],
        },
        "nativeLaunch": {"status": "unsupported", "evidence": []},
        "outputParsing": {
            "near_field_e": {"status": "implemented_unverified", "evidence": []},
            "far_field": {"status": "implemented_unverified", "evidence": []},
        },
        "scientificValidation": {"status": "unsupported", "evidence": []},
    },
    "namedParameters": True,
    "primitives": ["box", "cylinder", "sphere", "sheet"],
    "booleans": ["union", "subtract", "intersect"],
    "keepBooleanOperands": False,
    "transforms": {
        "ordered": True,
        "projectBasis": True,
        "arbitraryPivot": False,
        "translate": True,
        # Family support is advertised here; signed-cardinal/value constraints
        # are enforced by the bound projector after generic negotiation.
        "rotateAxisAngle": True,
        "eulerConventions": ["extrinsic_xyz"],
        "uniformScale": True,
        "nonUniformScale": True,
        "negativeScale": False,
    },
    "materials": {
        "kinds": ["vacuum", "dielectric", "conductor"],
        "relativePermittivity": "scalar",
        "relativePermeability": "scalar",
        "conductivity": "scalar",
        "electricLossTangent": "scalar",
        "magneticLossTangent": "none",
        "density": False,
        "frequencyValidity": True,
        "perfectElectricConductor": False,
    },
    "excitations": {
        "kinds": ["plane_wave"],
        # The bound projector enforces the exact 1 V/m, zero-phase subset.
        "planeWaveAmplitudePhase": True,
        "portReferenceImpedance": False,
        "portDrivePower": False,
    },
    "boundaries": {
        "kinds": ["radiation"],
        "pmlLayers": False,
        "periodicPhaseShift": False,
        "complexImpedance": False,
    },
    "monitors": {
        "nearField": {
            "enabled": True,
            "fields": ["E"],
            "components": ["magnitude"],
            "frequencySampling": True,
            "timeSampling": False,
            "cartesianGrid": True,
            "complexRepresentations": ["magnitude_phase"],
        },
        "farField": {
            "enabled": True,
            "quantities": ["directivity", "gain", "realized_gain"],
            "polarizations": ["total"],
            "angularSampling": True,
            "frequencySampling": True,
            "normalizations": ["absolute"],
        },
    },
    "studies": ["frequency_domain_em"],
    "outputs": ["near_field_e", "far_field"],
    "mesh": {
        "maxElementSize": True,
        "cellsPerWavelength": False,
        "adaptivePasses": False,
        "convergenceDelta": False,
    },
}


# Value- and topology-dependent restrictions cannot be represented by the
# standard boolean capability fields above.  This companion contract is also
# JSON-serializable and is embedded in every projection result; it never widens
# the conservative CanonicalSolverCapabilities profile.
_HFSS_CANONICAL_PROJECTION_CONSTRAINTS: Dict[str, Any] = {
    "schema": "metaclaw.canonical_hfss_projection_constraints/1.0",
    "target": "hfss",
    "exactSurface": {
        "namedParameters": {
            "enabled": True,
            "lookup": "case_insensitive",
            "referenceSyntax": "object containing only parameter_id, whose value is a declared SimIR parameter id",
            "backend": "independent_hfss_design_variable",
            "supportedDimensions": sorted(_PARAMETER_UNITS),
            "arbitraryExpressions": False,
            "identifierPolicy": "adapter_generated_injection_safe_token",
        },
        "primitives": ["box", "cylinder", "sphere", "sheet"],
        "booleans": ["union", "subtract", "intersect"],
        "booleanConstraints": {
            "keepOperands": False,
            "consumeOnceTree": True,
            "sameDimensionality": True,
        },
        "transforms": {
            "ordered": True,
            "basis": "project",
            "pivot": [0.0, 0.0, 0.0],
            "translate": True,
            "rotateAxisAngle": "cardinal_project_axes_only",
            "eulerConventions": ["extrinsic_xyz"],
            "positiveUniformScale": True,
            "positiveNonUniformScale": True,
            "negativeScale": False,
        },
        "materials": {
            "kinds": ["vacuum", "dielectric", "conductor"],
            "representation": "constant_scalar_isotropic",
            "properties": [
                "relativePermittivity",
                "relativePermeability",
                "conductivity",
                "electricLossTangent",
                "frequencyValidity",
            ],
            "density": False,
            "magneticLossTangent": False,
            "tensor": False,
            "dispersionModels": False,
            "perfectElectricConductorMaterial": False,
        },
        "excitations": {
            "kinds": ["plane_wave"],
            "count": 1,
            "amplitudeVPerM": [1.0],
            "phaseDeg": [0.0],
            "polarization": "positive_project_axis_unit_vector",
            "propagation": "explicit_unit_vector",
        },
        "boundaries": {
            "kinds": ["radiation"],
            "surface": "explicit_parameter_preserving_axis_aligned_xy_sheet_matching_retained_study_target_xy_extent",
            "sides": ["top", "bottom"],
            "uniqueTargets": True,
            "uniqueGeneratedSurfaces": True,
        },
        "studies": {
            "kinds": ["frequency_domain_em"],
            "count": 1,
            "frequencySampling": ["single"],
            "mesh": ["maxElementSize"],
        },
        "nearField": {
            "fields": ["E"],
            "components": ["magnitude"],
            "quantity": "ComplexMag_E",
            "sampling": "single_frequency",
            "grid": "axis_aligned_cartesian_explicit_origin_spacing_counts_2_to_201_per_axis",
            "complexRepresentations": ["magnitude_phase"],
        },
        "farField": {
            "quantities": ["directivity", "gain", "realized_gain"],
            "polarizations": ["total"],
            "normalizations": ["absolute"],
            "thetaPhiSampling": ["linear"],
            "frequencySampling": ["single"],
        },
        "outputs": ["near_field_e", "far_field"],
        "resourceLimits": {
            "maximumFarFieldAngularSamplesPerMonitor": _MAX_FAR_FIELD_SAMPLES,
            "maximumAggregateFieldSamples": _MAX_TOTAL_FIELD_SAMPLES,
        },
    },
}


@dataclass(frozen=True)
class ProjectionIssue:
    path: str
    code: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"path": self.path, "code": self.code, "message": self.message}


class CanonicalHfssProjectionError(ValueError):
    """Fail-closed canonical/HFSS incompatibility with structured issues."""

    def __init__(self, issues: Sequence[ProjectionIssue]):
        ordered = sorted(issues, key=lambda item: (item.path, item.code, item.message))
        self.issues = tuple(ordered)
        super().__init__(
            "HFSS cannot preserve the canonical model: "
            + "; ".join(f"{item.path}: {item.message}" for item in ordered)
        )


class CanonicalHfssProjection(dict):
    """JSON-native projection envelope with attribute access for Python callers.

    Subclassing :class:`dict` is intentional: the control plane can pass the
    result directly to ``json.dumps`` without a custom encoder, while existing
    Python integrations retain readable attributes for the important fields.
    """

    def __init__(
        self,
        *,
        canonical_sha256: str,
        canonical_document: str,
        binding_format: str = "legacy-jcs-v1",
        capability_profile: Mapping[str, Any],
        simir: Mapping[str, Any],
        adapter_assessment: Mapping[str, Any],
        adapter_output_plan: Sequence[Mapping[str, Any]],
    ) -> None:
        super().__init__(
            schema=PROJECTION_SCHEMA if binding_format == "legacy-jcs-v1" else "metaclaw.canonical_hfss_projection/2.0",
            canonical_sha256=canonical_sha256,
            **({"canonical_jcs_json": canonical_document} if binding_format == "legacy-jcs-v1" else {"canonical_yaml": canonical_document, "model_binding_format": binding_format}),
            capability_profile=copy.deepcopy(dict(capability_profile)),
            simir=copy.deepcopy(dict(simir)),
            adapter_assessment=copy.deepcopy(dict(adapter_assessment)),
            adapter_output_plan=copy.deepcopy(list(adapter_output_plan)),
        )

    @property
    def canonical_sha256(self) -> str:
        return self["canonical_sha256"]

    @property
    def canonical_jcs_json(self) -> str:
        return self["canonical_jcs_json"]

    @property
    def capability_profile(self) -> Mapping[str, Any]:
        return self["capability_profile"]

    @property
    def simir(self) -> Mapping[str, Any]:
        return self["simir"]

    @property
    def adapter_assessment(self) -> Mapping[str, Any]:
        return self["adapter_assessment"]

    @property
    def adapter_output_plan(self) -> Sequence[Mapping[str, Any]]:
        return self["adapter_output_plan"]

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(dict(self))


def hfss_canonical_capability_profile() -> Dict[str, Any]:
    """Return a mutable copy without exposing the module-level authority."""

    return copy.deepcopy(_HFSS_CANONICAL_CAPABILITY_PROFILE)


def hfss_canonical_projection_constraints() -> Dict[str, Any]:
    """Return the exact conditional subset enforced after standard negotiation."""

    return copy.deepcopy(_HFSS_CANONICAL_PROJECTION_CONSTRAINTS)


def _utf16_sort_key(value: str) -> bytes:
    """Compatibility wrapper for the shared RFC 8785 key ordering."""

    return _shared_utf16_sort_key(value)


def _reject_non_i_json_strings(
    value: Any,
    path: str = "$",
    *,
    _active: set[int] | None = None,
    _state: Dict[str, int] | None = None,
    _depth: int = 0,
) -> None:
    # ``_active``, ``_state``, and ``_depth`` were private recursion plumbing in
    # the original implementation.  Reject external attempts to resume a walk
    # so one bounded shared validation pass remains the only authority.
    if _active is not None or _state is not None or _depth != 0:
        raise ValueError("recursive JSON validation state is internal")
    try:
        _shared_validate_i_json(value, path=path)
    except CanonicalJcsError as exc:
        issue = exc.issue
        raise CanonicalHfssProjectionError(
            [ProjectionIssue(issue.path, issue.code, issue.message)]
        ) from exc


def _ecmascript_number(value: int | float) -> str:
    """Serialize one Python JSON number using ECMAScript/JCS thresholds.

    CPython 3.11 and ECMAScript both select the shortest round-tripping decimal
    for an IEEE-754 binary64 value.  This function normalizes CPython's display
    thresholds and exponent spelling to ECMAScript Number::toString: fixed form
    for ``1e-6 <= abs(x) < 1e21`` and scientific form otherwise.
    """

    if isinstance(value, bool):
        raise TypeError("booleans are not JSON numbers")
    try:
        return _shared_ecmascript_number(value)
    except CanonicalJcsError as exc:
        try:
            converted = float(value)
        except (OverflowError, TypeError, ValueError):
            converted = math.nan
        if not math.isfinite(converted):
            raise ValueError("JCS forbids NaN and Infinity") from exc
        raise ValueError(
            f"number cannot be represented as IEEE-754 binary64: {value!r}"
        ) from exc


def _jcs_serialize(value: Any) -> str:
    return _shared_jcs_json(value)


def _resolve_scalar(model: Mapping[str, Any], value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    if isinstance(value, Mapping) and isinstance(value.get("parameterId"), str):
        wanted = str(value["parameterId"]).casefold()
        for parameter in model.get("parameters", []) or []:
            if isinstance(parameter, Mapping) and str(parameter.get("id", "")).casefold() == wanted:
                return float(parameter["value"])
    raise ValueError(f"Cannot resolve canonical scalar {value!r}")


def _declared_parameter(
    model: Mapping[str, Any], parameter_id: str
) -> Mapping[str, Any]:
    wanted = str(parameter_id).casefold()
    for parameter in model.get("parameters", []) or []:
        if (
            isinstance(parameter, Mapping)
            and str(parameter.get("id", "")).casefold() == wanted
        ):
            return parameter
    raise ValueError(f"Unknown canonical parameter {parameter_id!r}")


def _simir_scalar(model: Mapping[str, Any], value: Any) -> Any:
    """Preserve a canonical direct parameter reference in solver-neutral SimIR."""

    if isinstance(value, Mapping) and isinstance(value.get("parameterId"), str):
        parameter = _declared_parameter(model, str(value["parameterId"]))
        return {"parameter_id": str(parameter["id"])}
    return _resolve_scalar(model, value)


def _simir_vector(model: Mapping[str, Any], value: Sequence[Any]) -> List[Any]:
    return [_simir_scalar(model, item) for item in value]


def _is_parameter_reference(value: Any) -> bool:
    return isinstance(value, Mapping) and isinstance(value.get("parameterId"), str)


def _contains_parameter_reference(value: Any) -> bool:
    if _is_parameter_reference(value):
        return True
    if isinstance(value, Mapping):
        return any(_contains_parameter_reference(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_parameter_reference(item) for item in value)
    return False


def _hfss_parameter_name(parameter_id: str) -> str:
    """Return a deterministic AEDT-safe design-variable token.

    Canonical identifiers already exclude expression punctuation.  A fixed
    prefix prevents collisions with AEDT built-ins; long identifiers are
    hash-suffixed without ever accepting caller-authored expression text.
    """

    candidate = f"mc_p_{parameter_id}"
    if len(candidate) > 64:
        suffix = hashlib.sha256(parameter_id.casefold().encode("utf-8")).hexdigest()[:12]
        candidate = f"{candidate[:51]}_{suffix}"
    if not _HFSS_PARAMETER_NAME_PATTERN.fullmatch(candidate):
        raise ValueError(f"Cannot construct an injection-safe HFSS parameter name for {parameter_id!r}")
    return candidate


def _simir_parameters(model: Mapping[str, Any]) -> List[Dict[str, Any]]:
    emitted: List[Dict[str, Any]] = []
    backend_names: set[str] = set()
    for parameter in model.get("parameters", []) or []:
        dimension = str(parameter["dimension"])
        unit = _PARAMETER_UNITS[dimension]
        backend_name = _hfss_parameter_name(str(parameter["id"]))
        backend_key = backend_name.casefold()
        if backend_key in backend_names:
            raise CanonicalHfssProjectionError(
                [
                    ProjectionIssue(
                        "$.parameters",
                        "backend_parameter_collision",
                        f"multiple canonical parameters map to HFSS variable {backend_name!r}",
                    )
                ]
            )
        backend_names.add(backend_key)
        item: Dict[str, Any] = {
            "id": str(parameter["id"]),
            "dimension": dimension,
            "value": float(parameter["value"]),
            "unit": unit,
            "backend_names": {"hfss": backend_name},
        }
        for key in ("minimum", "maximum"):
            if key in parameter:
                item[key] = float(parameter[key])
        if "description" in parameter:
            item["description"] = str(parameter["description"])
        emitted.append(item)
    return emitted


def _topological_geometry(model: Mapping[str, Any]) -> List[Dict[str, Any]]:
    nodes = [copy.deepcopy(dict(item)) for item in model.get("geometry", [])]
    by_key = {str(node["id"]).casefold(): node for node in nodes}
    indegree = {key: 0 for key in by_key}
    consumers: Dict[str, List[str]] = {key: [] for key in by_key}
    for node in nodes:
        if node.get("kind") != "boolean":
            continue
        node_key = str(node["id"]).casefold()
        for operand in node.get("operands", []):
            operand_key = str(operand).casefold()
            if operand_key in by_key:
                indegree[node_key] += 1
                consumers[operand_key].append(node_key)
    ready = sorted(key for key, degree in indegree.items() if degree == 0)
    ordered: List[Dict[str, Any]] = []
    while ready:
        key = ready.pop(0)
        ordered.append(by_key[key])
        for consumer in sorted(consumers[key]):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort()
    if len(ordered) != len(nodes):
        cyclic = sorted(by_key[key]["id"] for key, degree in indegree.items() if degree > 0)
        raise CanonicalHfssProjectionError(
            [ProjectionIssue("$.geometry", "cycle", f"geometry dependency cycle involves: {', '.join(cyclic)}")]
        )
    return ordered


def _canonicalize_validated(model: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(dict(model))
    lexical = lambda item: str(item.get("id", ""))
    result["parameters"] = sorted(result["parameters"], key=lexical)
    result["materials"] = sorted(result["materials"], key=lexical)
    for material in result["materials"]:
        if isinstance(material.get("aliases"), list):
            material["aliases"].sort()
    result["geometry"] = _topological_geometry(result)
    for node in result["geometry"]:
        if node.get("kind") == "boolean" and node.get("operation") != "subtract":
            node["operands"] = sorted(node["operands"])
    for key in ("excitations", "boundaries", "monitors", "studies"):
        result[key] = sorted(result[key], key=lexical)
    for study in result["studies"]:
        for key in ("geometryIds", "excitationIds", "boundaryIds", "monitorIds", "outputs"):
            study[key].sort()
        sampling = study.get("frequencies")
        if isinstance(sampling, MutableMapping) and sampling.get("kind") == "list":
            sampling["values"].sort(key=lambda item: _resolve_scalar(result, item))
    for monitor in result["monitors"]:
        if monitor.get("kind") == "near_field":
            monitor["fields"].sort()
            monitor["components"].sort()
            sampling_container = monitor["sampling"]
            sampling = (
                sampling_container.get("frequencies")
                if sampling_container.get("domain") == "frequency"
                else sampling_container.get("times")
            )
            if isinstance(sampling, MutableMapping) and sampling.get("kind") == "list":
                sampling["values"].sort(key=lambda item: _resolve_scalar(result, item))
        else:
            for key in ("frequencies", "theta", "phi"):
                sampling = monitor.get(key)
                if isinstance(sampling, MutableMapping) and sampling.get("kind") == "list":
                    sampling["values"].sort(key=lambda item: _resolve_scalar(result, item))
    return result


def canonicalize_canonical_v1(model: Mapping[str, Any]) -> Dict[str, Any]:
    """Mirror the TypeScript canonical-v1 normalization before JCS hashing."""

    validate_canonical_v1(model, capability_checks=False)
    return _canonicalize_validated(model)


def canonical_v1_jcs_json(model: Mapping[str, Any]) -> str:
    normalized = canonicalize_canonical_v1(model)
    canonical_json, _ = _shared_sha256_jcs(normalized)
    return canonical_json


def canonical_v1_yaml_sha256(model: Mapping[str, Any]) -> str:
    """Fresh version-2 identity; the physical canonical schema remains v1."""
    return canonical_data_sha256(canonicalize_canonical_v1(model), "canonical-model")


def canonical_v1_sha256(model: Mapping[str, Any]) -> str:
    normalized = canonicalize_canonical_v1(model)
    _, digest = _shared_sha256_jcs(normalized)
    return digest


@lru_cache(maxsize=1)
def _canonical_schema_validator() -> Any:
    from jsonschema import Draft202012Validator

    schema = read_yaml(_CANONICAL_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _schema_issues(model: Mapping[str, Any]) -> List[ProjectionIssue]:
    try:
        validator = _canonical_schema_validator()
    except ImportError as exc:  # pragma: no cover - production dependency gate
        return [ProjectionIssue("$", "validator_unavailable", f"jsonschema is required: {exc}")]
    except Exception as exc:  # pragma: no cover - immutable repository failure
        return [ProjectionIssue("$", "schema_unavailable", f"canonical schema could not be loaded: {exc}")]
    issues: List[ProjectionIssue] = []
    for error in sorted(validator.iter_errors(model), key=lambda item: [str(part) for part in item.absolute_path]):
        path = "$"
        for part in error.absolute_path:
            path += f"[{part}]" if isinstance(part, int) else f".{part}"
        issues.append(ProjectionIssue(path, "schema", error.message))
    return issues


def _global_id_issues(model: Mapping[str, Any]) -> List[ProjectionIssue]:
    entries: List[tuple[str, Any]] = [("$.id", model.get("id"))]
    for collection in ("parameters", "materials", "geometry", "selections", "excitations", "boundaries", "monitors", "studies"):
        for index, item in enumerate(model.get(collection, []) or []):
            if isinstance(item, Mapping):
                entries.append((f"$.{collection}[{index}].id", item.get("id")))
    seen: Dict[str, str] = {}
    issues: List[ProjectionIssue] = []
    for path, raw in entries:
        if not isinstance(raw, str) or not _ID_PATTERN.fullmatch(raw):
            continue
        key = raw.casefold()
        if key in seen:
            issues.append(ProjectionIssue(path, "duplicate_id", f"collides case-insensitively with {seen[key]}"))
        else:
            seen[key] = path
    return issues


def _reference_issues(model: Mapping[str, Any]) -> List[ProjectionIssue]:
    issues: List[ProjectionIssue] = []
    geometry = {str(item["id"]).casefold(): item for item in model.get("geometry", []) if isinstance(item, Mapping) and "id" in item}
    selections = {str(item["id"]).casefold(): item for item in model.get("selections", []) if isinstance(item, Mapping) and "id" in item}
    materials = {str(item["id"]).casefold() for item in model.get("materials", []) if isinstance(item, Mapping) and "id" in item}
    excitations = {str(item["id"]).casefold() for item in model.get("excitations", []) if isinstance(item, Mapping) and "id" in item}
    boundaries = {str(item["id"]).casefold() for item in model.get("boundaries", []) if isinstance(item, Mapping) and "id" in item}
    monitors = {str(item["id"]).casefold() for item in model.get("monitors", []) if isinstance(item, Mapping) and "id" in item}
    for index, node in enumerate(model.get("geometry", []) or []):
        path = f"$.geometry[{index}]"
        material_id = node.get("materialId") if isinstance(node, Mapping) else None
        if material_id is not None and str(material_id).casefold() not in materials:
            issues.append(ProjectionIssue(f"{path}.materialId", "missing_reference", f"unknown material {material_id!r}"))
        if isinstance(node, Mapping) and node.get("kind") == "boolean":
            for operand_index, operand in enumerate(node.get("operands", [])):
                if str(operand).casefold() not in geometry:
                    issues.append(ProjectionIssue(f"{path}.operands[{operand_index}]", "missing_reference", f"unknown geometry {operand!r}"))
    for index, selection in enumerate(model.get('selections', []) or []):
        for owner in selection.get('ownerGeometryIds', []):
            if str(owner).casefold() not in geometry:
                issues.append(ProjectionIssue(f'$.selections[{index}].ownerGeometryIds', 'missing_reference', 'unknown selection owner geometry'))
    for index, excitation in enumerate(model.get("excitations", []) or []):
        if isinstance(excitation, Mapping) and excitation.get("kind") != "plane_wave":
            if 'apertureSelectionId' in excitation:
                if str(excitation['apertureSelectionId']).casefold() not in selections:
                    issues.append(ProjectionIssue(f'$.excitations[{index}].apertureSelectionId', 'missing_reference', 'unknown aperture face selection'))
            elif str(excitation.get('sheetGeometryId', '')).casefold() not in geometry:
                issues.append(ProjectionIssue(f"$.excitations[{index}].sheetGeometryId", "missing_reference", "unknown port sheet geometry"))
    for index, boundary in enumerate(model.get("boundaries", []) or []):
        if not isinstance(boundary, Mapping):
            continue
        refs = list(boundary.get("targetGeometryIds", []) or [])
        if boundary.get("kind") == "periodic":
            refs.extend(boundary[key] for key in ('primaryGeometryId', 'secondaryGeometryId') if key in boundary)
        selected_refs = list(boundary.get('targetSelectionIds', []))
        selected_refs.extend(boundary[key] for key in ('primarySelectionId', 'secondarySelectionId') if key in boundary)
        for selected in selected_refs:
            if str(selected).casefold() not in selections:
                issues.append(ProjectionIssue(f'$.boundaries[{index}].selections', 'missing_reference', 'unknown boundary face selection'))
        for ref_index, ref in enumerate(refs):
            if str(ref).casefold() not in geometry:
                issues.append(ProjectionIssue(f"$.boundaries[{index}].targets[{ref_index}]", "missing_reference", f"unknown geometry {ref!r}"))
    for index, study in enumerate(model.get("studies", []) or []):
        if not isinstance(study, Mapping):
            continue
        for field, known in (
            ("geometryIds", set(geometry)),
            ("excitationIds", excitations),
            ("boundaryIds", boundaries),
            ("monitorIds", monitors),
        ):
            for ref_index, ref in enumerate(study.get(field, []) or []):
                if str(ref).casefold() not in known:
                    issues.append(ProjectionIssue(f"$.studies[{index}].{field}[{ref_index}]", "missing_reference", f"unknown referenced ID {ref!r}"))
    try:
        _topological_geometry(model)
    except CanonicalHfssProjectionError as exc:
        issues.extend(exc.issues)
    return issues


def _semantic_issues(model: Mapping[str, Any]) -> List[ProjectionIssue]:
    """Mirror canonical-v1 invariants that JSON Schema cannot express.

    The repository schema deliberately delegates resolved scalar dimensions,
    physical ranges, geometry/study consistency, and monitor/output coupling to
    a semantic validator.  Rechecking those invariants in Python is mandatory:
    this module is a separate trust boundary and must not rely on a TypeScript
    caller having validated the object first.
    """

    issues: List[ProjectionIssue] = []
    parameters: Dict[str, Mapping[str, Any]] = {
        str(item["id"]).casefold(): item for item in model["parameters"]
    }

    def scalar(
        raw: Any,
        path: str,
        dimension: str,
        *,
        positive: bool = False,
        non_negative: bool = False,
        non_zero: bool = False,
    ) -> float | None:
        value: float | None = None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
            if not math.isfinite(value):
                issues.append(ProjectionIssue(path, "type", "must be finite"))
                return None
        elif isinstance(raw, Mapping) and isinstance(raw.get("parameterId"), str):
            parameter_id = str(raw["parameterId"])
            parameter = parameters.get(parameter_id.casefold())
            if parameter is None:
                issues.append(
                    ProjectionIssue(
                        f"{path}.parameterId",
                        "missing_reference",
                        f"unknown parameter {parameter_id!r}",
                    )
                )
                return None
            if parameter["dimension"] != dimension:
                issues.append(
                    ProjectionIssue(
                        f"{path}.parameterId",
                        "dimension",
                        f"parameter {parameter['id']!r} is {parameter['dimension']}; expected {dimension}",
                    )
                )
            value = float(parameter["value"])
            if not math.isfinite(value):
                issues.append(ProjectionIssue(path, "type", "referenced parameter must be finite"))
                return None
        else:  # guarded by JSON Schema, retained as a fail-closed boundary
            issues.append(
                ProjectionIssue(path, "type", "must be a finite number or { parameterId }")
            )
            return None
        if positive and value <= 0.0:
            issues.append(ProjectionIssue(path, "range", "must resolve to a positive value"))
        if non_negative and value < 0.0:
            issues.append(ProjectionIssue(path, "range", "must resolve to a non-negative value"))
        if non_zero and value == 0.0:
            issues.append(ProjectionIssue(path, "range", "must resolve to a nonzero value"))
        return value

    def vector(
        raw: Sequence[Any],
        path: str,
        dimension: str,
        *,
        positive: bool = False,
        non_negative: bool = False,
        non_zero: bool = False,
    ) -> List[float] | None:
        resolved = [
            scalar(
                entry,
                f"{path}[{index}]",
                dimension,
                positive=positive,
                non_negative=non_negative,
                non_zero=non_zero,
            )
            for index, entry in enumerate(raw)
        ]
        return None if any(item is None for item in resolved) else [float(item) for item in resolved]

    def sampling_bounds(
        sampling: Mapping[str, Any] | None,
        path: str,
        dimension: str,
        *,
        positive: bool = False,
        non_negative: bool = False,
        limits: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        if not isinstance(sampling, Mapping):
            return None
        kind = sampling.get("kind")
        values: List[float | None]
        if kind == "single":
            values = [
                scalar(
                    sampling["value"],
                    f"{path}.value",
                    dimension,
                    positive=positive,
                    non_negative=non_negative,
                )
            ]
        elif kind == "list":
            if len(sampling["values"]) > _MAX_SAMPLING_POINTS_PER_AXIS:
                issues.append(
                    ProjectionIssue(
                        f"{path}.values",
                        "range",
                        f"may not exceed {_MAX_SAMPLING_POINTS_PER_AXIS} samples",
                    )
                )
            values = [
                scalar(
                    item,
                    f"{path}.values[{index}]",
                    dimension,
                    positive=positive,
                    non_negative=non_negative,
                )
                for index, item in enumerate(sampling["values"])
            ]
            concrete = [item for item in values if item is not None]
            if len(concrete) == len(values) and len(set(concrete)) != len(concrete):
                issues.append(
                    ProjectionIssue(f"{path}.values", "inconsistent", "contains duplicate resolved sample values")
                )
        elif kind in {"linear", "log"}:
            values = [
                scalar(
                    sampling["start"],
                    f"{path}.start",
                    dimension,
                    positive=positive,
                    non_negative=non_negative,
                ),
                scalar(
                    sampling["stop"],
                    f"{path}.stop",
                    dimension,
                    positive=positive,
                    non_negative=non_negative,
                ),
            ]
            if values[0] is not None and values[1] is not None and values[0] >= values[1]:
                issues.append(ProjectionIssue(path, "range", "start must be below stop"))
            if int(sampling["points"]) > _MAX_SAMPLING_POINTS_PER_AXIS:
                issues.append(
                    ProjectionIssue(
                        f"{path}.points",
                        "range",
                        f"may not exceed {_MAX_SAMPLING_POINTS_PER_AXIS}",
                    )
                )
        else:
            return None
        concrete = [item for item in values if item is not None]
        if limits is not None:
            for index, item in enumerate(concrete):
                if item < limits[0] or item > limits[1]:
                    issues.append(
                        ProjectionIssue(
                            path,
                            "range",
                            f"sample {index + 1} must be within [{limits[0]}, {limits[1]}]",
                        )
                    )
        if len(concrete) != len(values) or not concrete:
            return None
        return min(concrete), max(concrete)

    def bounds_within(
        inner: tuple[float, float] | None,
        outer: tuple[float, float] | None,
        path: str,
        label: str,
        *,
        code: str = "inconsistent",
    ) -> None:
        if inner is not None and outer is not None and (
            inner[0] < outer[0] - _FLOAT_TOLERANCE
            or inner[1] > outer[1] + _FLOAT_TOLERANCE
        ):
            issues.append(
                ProjectionIssue(path, code, f"{label} lies outside the enclosing range")
            )

    for index, parameter in enumerate(model["parameters"]):
        path = f"$.parameters[{index}]"
        value = float(parameter["value"])
        if not math.isfinite(value):
            issues.append(ProjectionIssue(f"{path}.value", "type", "must be finite"))
            continue
        minimum = parameter.get("minimum")
        maximum = parameter.get("maximum")
        if minimum is not None and not math.isfinite(float(minimum)):
            issues.append(ProjectionIssue(f"{path}.minimum", "type", "must be finite"))
        if maximum is not None and not math.isfinite(float(maximum)):
            issues.append(ProjectionIssue(f"{path}.maximum", "type", "must be finite"))
        if minimum is not None and maximum is not None and float(minimum) > float(maximum):
            issues.append(ProjectionIssue(path, "range", "minimum must not exceed maximum"))
        if minimum is not None and value < float(minimum):
            issues.append(ProjectionIssue(f"{path}.value", "range", "is below minimum"))
        if maximum is not None and value > float(maximum):
            issues.append(ProjectionIssue(f"{path}.value", "range", "is above maximum"))
        description = parameter.get("description")
        if isinstance(description, str) and re.search(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", description
        ):
            issues.append(
                ProjectionIssue(f"{path}.description", "type", "must contain only printable text")
            )

    material_by_id = {str(item["id"]).casefold(): item for item in model["materials"]}
    material_validity_bounds: Dict[str, tuple[float, float] | None] = {}
    for index, material in enumerate(model["materials"]):
        path = f"$.materials[{index}]"
        if not str(material["name"]).strip() or re.search(r"[\x00-\x1f\x7f]", str(material["name"])):
            issues.append(
                ProjectionIssue(f"{path}.name", "type", "must be a non-empty printable name")
            )
        aliases = list(material.get("aliases", []))
        if any(not str(alias).strip() or re.search(r"[\x00-\x1f\x7f]", str(alias)) for alias in aliases):
            issues.append(
                ProjectionIssue(f"{path}.aliases", "type", "aliases must be non-empty printable strings")
            )
        if len({str(alias).lower() for alias in aliases}) != len(aliases):
            issues.append(
                ProjectionIssue(f"{path}.aliases", "inconsistent", "contains case-insensitive duplicates")
            )
        em = material.get("electromagnetic")
        if material["kind"] == "vacuum" and em is not None:
            issues.append(
                ProjectionIssue(f"{path}.electromagnetic", "inconsistent", "must be omitted for vacuum")
            )
        if material["kind"] == "dielectric" and (
            not isinstance(em, Mapping) or em.get("relativePermittivity") is None
        ):
            issues.append(
                ProjectionIssue(
                    f"{path}.electromagnetic.relativePermittivity",
                    "inconsistent",
                    "is required for a dielectric",
                )
            )
        if material["kind"] == "conductor" and (
            not isinstance(em, Mapping) or em.get("conductivity") is None
        ):
            issues.append(
                ProjectionIssue(
                    f"{path}.electromagnetic.conductivity",
                    "inconsistent",
                    "is required for a conductor",
                )
            )
        if material["kind"] == "perfect_electric_conductor" and em is not None:
            issues.append(
                ProjectionIssue(
                    f"{path}.electromagnetic",
                    "inconsistent",
                    "must be omitted for ideal PEC",
                )
            )
        if isinstance(em, Mapping):
            property_rules = {
                "relativePermittivity": ("dimensionless", True, False),
                "relativePermeability": ("dimensionless", True, False),
                "conductivity": ("conductivity", False, True),
                "electricLossTangent": ("dimensionless", False, True),
                "magneticLossTangent": ("dimensionless", False, True),
            }
            for field, (dimension, positive, non_negative) in property_rules.items():
                prop = em.get(field)
                if not isinstance(prop, Mapping):
                    continue
                prop_path = f"{path}.electromagnetic.{field}.value"
                if prop["representation"] == "scalar":
                    scalar(
                        prop["value"],
                        prop_path,
                        dimension,
                        positive=positive,
                        non_negative=non_negative,
                    )
                else:
                    for row_index, row in enumerate(prop["value"]):
                        for column_index, entry in enumerate(row):
                            scalar(
                                entry,
                                f"{prop_path}[{row_index}][{column_index}]",
                                dimension,
                                positive=positive and row_index == column_index,
                                non_negative=non_negative and row_index == column_index,
                            )
            validity = em.get("frequencyValidity")
            if isinstance(validity, Mapping):
                minimum = scalar(
                    validity["minimum"],
                    f"{path}.electromagnetic.frequencyValidity.minimum",
                    "frequency",
                    positive=True,
                )
                maximum = scalar(
                    validity["maximum"],
                    f"{path}.electromagnetic.frequencyValidity.maximum",
                    "frequency",
                    positive=True,
                )
                if minimum is not None and maximum is not None and minimum > maximum:
                    issues.append(
                        ProjectionIssue(
                            f"{path}.electromagnetic.frequencyValidity",
                            "range",
                            "minimum must not exceed maximum",
                        )
                    )
                material_validity_bounds[str(material["id"]).casefold()] = (
                    (minimum, maximum)
                    if minimum is not None and maximum is not None
                    else None
                )
        density = material.get("density")
        if isinstance(density, Mapping):
            scalar(density["value"], f"{path}.density.value", "density", positive=True)

    geometry_by_id = {str(item["id"]).casefold(): item for item in model["geometry"]}
    for index, node in enumerate(model["geometry"]):
        path = f"$.geometry[{index}]"
        if node["kind"] == "primitive":
            definition = node["definition"]
            primitive = definition["primitive"]
            if primitive == "box":
                vector(definition["size"], f"{path}.definition.size", "length", positive=True)
            elif primitive == "sheet":
                vector(definition["size"], f"{path}.definition.size", "length", positive=True)
            elif primitive == "sphere":
                scalar(definition["radius"], f"{path}.definition.radius", "length", positive=True)
            elif primitive == "cylinder":
                scalar(definition["radius"], f"{path}.definition.radius", "length", positive=True)
                scalar(definition["height"], f"{path}.definition.height", "length", positive=True)
            elif primitive == "cone":
                bottom = scalar(
                    definition["bottomRadius"],
                    f"{path}.definition.bottomRadius",
                    "length",
                    non_negative=True,
                )
                top = scalar(
                    definition["topRadius"],
                    f"{path}.definition.topRadius",
                    "length",
                    non_negative=True,
                )
                scalar(definition["height"], f"{path}.definition.height", "length", positive=True)
                if bottom == 0.0 and top == 0.0:
                    issues.append(ProjectionIssue(f"{path}.definition", "range", "at least one cone radius must be positive"))
        else:
            folded = [str(item).casefold() for item in node["operands"]]
            if len(folded) != len(set(folded)):
                issues.append(
                    ProjectionIssue(f"{path}.operands", "inconsistent", "contains duplicate operands case-insensitively")
                )
        for transform_index, transform in enumerate(node.get("transforms", [])):
            transform_path = f"{path}.transforms[{transform_index}]"
            if transform["kind"] == "translate":
                vector(transform["vector"], f"{transform_path}.vector", "length")
            elif transform["kind"] == "scale":
                vector(transform["factors"], f"{transform_path}.factors", "dimensionless", non_zero=True)
                vector(transform["pivot"], f"{transform_path}.pivot", "length")
            elif transform["kind"] == "rotate_euler":
                vector(transform["angles"], f"{transform_path}.angles", "angle")
                vector(transform["pivot"], f"{transform_path}.pivot", "length")
            else:
                axis = [float(item) for item in transform["axis"]]
                if not all(math.isfinite(item) for item in axis) or math.hypot(*axis) == 0.0:
                    issues.append(
                        ProjectionIssue(f"{transform_path}.axis", "range", "rotation axis must be finite and nonzero")
                    )
                scalar(transform["angle"], f"{transform_path}.angle", "angle")
                vector(transform["pivot"], f"{transform_path}.pivot", "length")

    def unit_numeric_vector(raw: Sequence[Any], path: str) -> List[float]:
        values = [float(item) for item in raw]
        if not all(math.isfinite(item) for item in values) or not math.isclose(
            math.hypot(*values), 1.0, rel_tol=0.0, abs_tol=1.0e-9
        ):
            issues.append(
                ProjectionIssue(path, "range", "must be a finite normalized unit vector")
            )
        return values

    for index, selection in enumerate(model.get('selections', [])):
        path = f'$.selections[{index}]'
        owners = selection.get('ownerGeometryIds', [])
        folded = [str(owner).casefold() for owner in owners]
        if len(set(folded)) != len(folded):
            issues.append(ProjectionIssue(path, 'inconsistent', 'duplicate selection owner'))
        for owner in folded:
            if geometry_by_id[owner].get('constructionOnly'):
                issues.append(ProjectionIssue(path, 'inconsistent', 'selection cannot target construction-only geometry'))
        selector = selection['selector']
        if selector['kind'] == 'axis_extremum':
            scalar(selector['tolerance']['value'], path+'.selector.tolerance.value', 'length', non_negative=True)
        elif selector['kind'] == 'normal':
            unit_numeric_vector(selector['direction'], path+'.selector.direction')
            tolerance = scalar(selector['angularTolerance']['value'], path+'.selector.angularTolerance.value', 'angle', non_negative=True)
            if tolerance is not None and tolerance > 180:
                issues.append(ProjectionIssue(path, 'range', 'angular selection tolerance exceeds180degrees'))

    for index, excitation in enumerate(model["excitations"]):
        path = f"$.excitations[{index}]"
        if excitation["kind"] == "plane_wave":
            direction = unit_numeric_vector(
                excitation["propagationDirection"], f"{path}.propagationDirection"
            )
            polarization = unit_numeric_vector(
                excitation["polarization"], f"{path}.polarization"
            )
            if all(math.isfinite(item) for item in direction + polarization):
                dot = sum(direction[axis] * polarization[axis] for axis in range(3))
                if abs(dot) > 1.0e-9:
                    issues.append(
                        ProjectionIssue(
                            f"{path}.polarization",
                            "inconsistent",
                            "must be orthogonal to propagationDirection",
                        )
                    )
            scalar(excitation["amplitude"]["value"], f"{path}.amplitude.value", "electric_field", positive=True)
            scalar(excitation["phase"]["value"], f"{path}.phase.value", "angle")
            continue

        if 'apertureSelectionId' in excitation:
            aperture = next(s for s in model.get('selections', []) if s['id'].casefold() == excitation['apertureSelectionId'].casefold())
            if aperture['expectedCardinality'] != 1:
                issues.append(ProjectionIssue(f'{path}.apertureSelectionId', 'inconsistent', 'port aperture must select exactly one face'))
            definition = None
        else:
            target = geometry_by_id[str(excitation["sheetGeometryId"]).casefold()]
            definition = target.get("definition") or {}
        if definition is not None and definition.get("primitive") != "sheet":
            issues.append(
                ProjectionIssue(
                    f"{path}.sheetGeometryId",
                    "inconsistent",
                    "a port aperture must reference a finite sheet primitive",
                )
            )
        scalar(
            excitation["referenceImpedance"]["value"],
            f"{path}.referenceImpedance.value",
            "impedance",
            positive=True,
        )
        if "drivePower" in excitation:
            scalar(
                excitation["drivePower"]["value"],
                f"{path}.drivePower.value",
                "power",
                positive=True,
            )
        if "phase" in excitation:
            scalar(excitation["phase"]["value"], f"{path}.phase.value", "angle")
        if excitation["kind"] == "lumped_port":
            line = excitation["integrationLine"]
            start = vector(line["start"], f"{path}.integrationLine.start", "length")
            end = vector(line["end"], f"{path}.integrationLine.end", "length")
            if start is not None and end is not None and all(
                _close(start[axis], end[axis]) for axis in range(3)
            ):
                issues.append(
                    ProjectionIssue(
                        f"{path}.integrationLine",
                        "range",
                        "start and end must differ",
                    )
                )
        else:
            unit_numeric_vector(
                excitation["propagationDirection"], f"{path}.propagationDirection"
            )

    for index, boundary in enumerate(model["boundaries"]):
        path = f"$.boundaries[{index}]"
        if boundary["kind"] == "periodic":
            if 'primarySelectionId' in boundary:
                a, b = (next(s for s in model.get('selections', []) if s['id'].casefold() == boundary[key].casefold())
                        for key in ('primarySelectionId', 'secondarySelectionId'))
                if a['id'].casefold() == b['id'].casefold() or a['expectedCardinality'] != b['expectedCardinality']:
                    issues.append(ProjectionIssue(path, 'inconsistent', 'periodic face selections must differ and have equal cardinality'))
                scalar(boundary['phaseShift']['value'], f'{path}.phaseShift.value', 'angle')
                continue
            primary_key = str(boundary["primaryGeometryId"]).casefold()
            secondary_key = str(boundary["secondaryGeometryId"]).casefold()
            for field, key in (
                ("primaryGeometryId", primary_key),
                ("secondaryGeometryId", secondary_key),
            ):
                definition = geometry_by_id[key].get("definition") or {}
                if definition.get("primitive") not in {"sheet", "plane"}:
                    issues.append(
                        ProjectionIssue(
                            f"{path}.{field}",
                            "inconsistent",
                            "periodic target must be an explicit sheet or plane primitive",
                        )
                    )
            if primary_key == secondary_key:
                issues.append(
                    ProjectionIssue(path, "inconsistent", "periodic primary and secondary targets must differ")
                )
            scalar(
                boundary["phaseShift"]["value"],
                f"{path}.phaseShift.value",
                "angle",
            )
            continue

        seen_targets: set[str] = set()
        for target_index, target_id in enumerate(boundary.get("targetGeometryIds", [])):
            key = str(target_id).casefold()
            if key in seen_targets:
                issues.append(
                    ProjectionIssue(
                        f"{path}.targetGeometryIds[{target_index}]",
                        "inconsistent",
                        "duplicates an earlier target case-insensitively",
                    )
                )
            seen_targets.add(key)
            target = geometry_by_id[key]
            definition = target.get("definition") or {}
            is_surface = definition.get("primitive") in {"sheet", "plane"}
            if boundary["kind"] == "pml" and is_surface:
                issues.append(
                    ProjectionIssue(
                        f"{path}.targetGeometryIds[{target_index}]",
                        "inconsistent",
                        "volumetric PML target cannot be a sheet or plane",
                    )
                )
            elif boundary["kind"] != "pml" and not is_surface:
                issues.append(
                    ProjectionIssue(
                        f"{path}.targetGeometryIds[{target_index}]",
                        "inconsistent",
                        "surface boundary targets must be explicit sheet or plane primitives",
                    )
                )
        if boundary["kind"] == "impedance":
            impedance = boundary["surfaceImpedance"]
            scalar(
                impedance["real"],
                f"{path}.surfaceImpedance.real",
                "impedance",
                non_negative=True,
            )
            scalar(
                impedance["imaginary"],
                f"{path}.surfaceImpedance.imaginary",
                "impedance",
            )

    monitor_by_id = {str(item["id"]).casefold(): item for item in model["monitors"]}
    monitor_frequency_bounds: Dict[str, tuple[float, float] | None] = {}
    monitor_time_bounds: Dict[str, tuple[float, float] | None] = {}
    for index, monitor in enumerate(model["monitors"]):
        path = f"$.monitors[{index}]"
        if monitor["kind"] == "near_field":
            grid = monitor["grid"]
            vector(grid["origin"], f"{path}.grid.origin", "length")
            vector(grid["spacing"], f"{path}.grid.spacing", "length", positive=True)
            if math.prod(grid["counts"]) > 10_000_000:
                issues.append(
                    ProjectionIssue(f"{path}.grid.counts", "range", "grid exceeds the 10,000,000-point safety limit")
                )
            sampling = monitor["sampling"]
            if sampling["domain"] == "frequency":
                monitor_frequency_bounds[str(monitor["id"]).casefold()] = sampling_bounds(
                    sampling["frequencies"], f"{path}.sampling.frequencies", "frequency", positive=True
                )
            else:
                monitor_time_bounds[str(monitor["id"]).casefold()] = sampling_bounds(
                    sampling["times"], f"{path}.sampling.times", "time", non_negative=True
                )
        else:
            sampling_bounds(monitor["theta"], f"{path}.theta", "angle", limits=(0.0, 180.0))
            sampling_bounds(monitor["phi"], f"{path}.phi", "angle", limits=(-360.0, 360.0))
            monitor_frequency_bounds[str(monitor["id"]).casefold()] = sampling_bounds(
                monitor["frequencies"], f"{path}.frequencies", "frequency", positive=True
            )

    boundary_by_id = {str(item["id"]).casefold(): item for item in model["boundaries"]}
    excitation_by_id = {str(item["id"]).casefold(): item for item in model["excitations"]}
    for study_index, study in enumerate(model["studies"]):
        path = f"$.studies[{study_index}]"
        study_frequency_bounds = sampling_bounds(
            study.get("frequencies"), f"{path}.frequencies", "frequency", positive=True
        )
        study_time_bounds: tuple[float, float] | None = None
        if study["kind"] == "frequency_domain_em" and study.get("frequencies") is None:
            issues.append(
                ProjectionIssue(f"{path}.frequencies", "inconsistent", "is required for frequency-domain EM")
            )
        duration = study.get("duration")
        if study["kind"] == "time_domain_em":
            if not isinstance(duration, Mapping):
                issues.append(
                    ProjectionIssue(f"{path}.duration", "inconsistent", "is required for time-domain EM")
                )
            else:
                resolved_duration = scalar(
                    duration["value"], f"{path}.duration.value", "time", positive=True
                )
                if resolved_duration is not None:
                    study_time_bounds = (0.0, resolved_duration)
        elif duration is not None:
            issues.append(
                ProjectionIssue(f"{path}.duration", "inconsistent", "is only valid for time-domain EM")
            )
        mesh = study.get("mesh") or {}
        if "maxElementSize" in mesh:
            scalar(mesh["maxElementSize"]["value"], f"{path}.mesh.maxElementSize.value", "length", positive=True)
        for mesh_field in ("cellsPerWavelength", "convergenceDelta"):
            if mesh_field in mesh and not math.isfinite(float(mesh[mesh_field])):
                issues.append(
                    ProjectionIssue(f"{path}.mesh.{mesh_field}", "range", "must be finite")
                )
        if study["kind"] in {"frequency_domain_em", "time_domain_em"} and not study["excitationIds"]:
            issues.append(
                ProjectionIssue(f"{path}.excitationIds", "inconsistent", "driven EM studies require at least one source or port")
            )
        if study["kind"] == "eigenmode_em" and study["excitationIds"]:
            issues.append(
                ProjectionIssue(f"{path}.excitationIds", "inconsistent", "eigenmode studies cannot contain driven excitations")
            )

        selected: set[str] = set()
        for selected_index, geometry_id in enumerate(study["geometryIds"]):
            key = str(geometry_id).casefold()
            if key in selected:
                issues.append(
                    ProjectionIssue(
                        f"{path}.geometryIds[{selected_index}]",
                        "inconsistent",
                        "duplicates an earlier target case-insensitively",
                    )
                )
            selected.add(key)
            if geometry_by_id[key].get("constructionOnly") is True:
                issues.append(
                    ProjectionIssue(
                        f"{path}.geometryIds[{selected_index}]",
                        "inconsistent",
                        "cannot select a construction-only node",
                    )
                )

        for reference_field in ("excitationIds", "boundaryIds", "monitorIds"):
            folded_references = [
                str(item).casefold() for item in study[reference_field]
            ]
            if len(folded_references) != len(set(folded_references)):
                issues.append(
                    ProjectionIssue(
                        f"{path}.{reference_field}",
                        "inconsistent",
                        "contains duplicate references case-insensitively",
                    )
                )

        scoped_excitations = [excitation_by_id[str(item).casefold()] for item in study["excitationIds"]]
        scoped_boundaries = [boundary_by_id[str(item).casefold()] for item in study["boundaryIds"]]
        scoped_monitors = [monitor_by_id[str(item).casefold()] for item in study["monitorIds"]]
        required_targets: set[str] = set()
        by_selection = {s['id'].casefold(): s for s in model.get('selections', [])}
        def require_selection_owners(selection_id):
            required_targets.update(str(owner).casefold() for owner in by_selection[str(selection_id).casefold()].get('ownerGeometryIds', []))
        for excitation in scoped_excitations:
            if excitation["kind"] != "plane_wave":
                if 'apertureSelectionId' in excitation:
                    require_selection_owners(excitation['apertureSelectionId'])
                else:
                    required_targets.add(str(excitation["sheetGeometryId"]).casefold())
        for boundary in scoped_boundaries:
            required_targets.update(str(item).casefold() for item in boundary.get("targetGeometryIds", []))
            for selection_id in boundary.get('targetSelectionIds', []):
                require_selection_owners(selection_id)
            if boundary["kind"] == "periodic":
                if 'primarySelectionId' in boundary:
                    require_selection_owners(boundary['primarySelectionId'])
                    require_selection_owners(boundary['secondarySelectionId'])
                else:
                    required_targets.update({str(boundary['primaryGeometryId']).casefold(), str(boundary['secondaryGeometryId']).casefold()})
        missing_targets = required_targets - selected
        for target in sorted(missing_targets):
            issues.append(
                ProjectionIssue(
                    f"{path}.geometryIds",
                    "inconsistent",
                    f"must include functional geometry {geometry_by_id[target]['id']!r}",
                )
            )

        for geometry_id in selected:
            node = geometry_by_id[geometry_id]
            definition = node.get("definition") or {}
            functional_surface = (
                definition.get("primitive") in {"sheet", "plane"}
                and geometry_id in required_targets
            )
            material_id = node.get("materialId")
            if material_id is None and not functional_surface:
                suffix = " on the boolean result" if node["kind"] == "boolean" else ""
                issues.append(
                    ProjectionIssue(
                        f"{path}.geometryIds",
                        "inconsistent",
                        f"study-visible geometry {node['id']!r} requires an explicit materialId{suffix}",
                    )
                )
            if material_id is not None and study_frequency_bounds is not None:
                material = material_by_id[str(material_id).casefold()]
                validity = (material.get("electromagnetic") or {}).get("frequencyValidity")
                if isinstance(validity, Mapping):
                    validity_bounds = material_validity_bounds.get(
                        str(material["id"]).casefold()
                    )
                    bounds_within(
                        study_frequency_bounds,
                        validity_bounds,
                        f"{path}.frequencies",
                        f"study range for material {material['id']!r}",
                    )

        outputs = set(study["outputs"])
        has_port = any(item["kind"] != "plane_wave" for item in scoped_excitations)
        if "s_parameters" in outputs and not has_port:
            issues.append(
                ProjectionIssue(f"{path}.outputs", "inconsistent", "s_parameters requires a referenced port excitation")
            )
        near_monitors = [item for item in scoped_monitors if item["kind"] == "near_field"]
        has_near_e = any("E" in item["fields"] for item in near_monitors)
        has_near_h = any("H" in item["fields"] for item in near_monitors)
        has_far = any(item["kind"] == "far_field" for item in scoped_monitors)
        if "near_field_e" in outputs and not has_near_e:
            issues.append(ProjectionIssue(f"{path}.monitorIds", "inconsistent", "near_field_e requires a referenced near-field E monitor"))
        if "near_field_h" in outputs and not has_near_h:
            issues.append(ProjectionIssue(f"{path}.monitorIds", "inconsistent", "near_field_h requires a referenced near-field H monitor"))
        if "far_field" in outputs and not has_far:
            issues.append(ProjectionIssue(f"{path}.monitorIds", "inconsistent", "far_field requires a referenced far-field monitor"))
        for monitor in scoped_monitors:
            monitor_id = str(monitor["id"]).casefold()
            if monitor["kind"] == "near_field":
                expected_domain = (
                    "frequency"
                    if study["kind"] == "frequency_domain_em"
                    else "time"
                    if study["kind"] == "time_domain_em"
                    else None
                )
                if expected_domain is not None and monitor["sampling"]["domain"] != expected_domain:
                    issues.append(
                        ProjectionIssue(
                            f"{path}.monitorIds",
                            "inconsistent",
                            f"monitor {monitor['id']!r} must use {expected_domain} sampling",
                        )
                    )
                if "E" in monitor["fields"] and "near_field_e" not in outputs:
                    issues.append(ProjectionIssue(f"{path}.outputs", "inconsistent", f"near-field E monitor {monitor['id']!r} is referenced but near_field_e is not requested"))
                if "H" in monitor["fields"] and "near_field_h" not in outputs:
                    issues.append(ProjectionIssue(f"{path}.outputs", "inconsistent", f"near-field H monitor {monitor['id']!r} is referenced but near_field_h is not requested"))
            elif "far_field" not in outputs:
                issues.append(ProjectionIssue(f"{path}.outputs", "inconsistent", f"far-field monitor {monitor['id']!r} is referenced but far_field is not requested"))
            bounds_within(
                monitor_frequency_bounds.get(monitor_id),
                study_frequency_bounds,
                f"{path}.monitorIds",
                f"monitor {monitor['id']!r} frequency range",
                code="frequency_mismatch",
            )
            bounds_within(
                monitor_time_bounds.get(monitor_id),
                study_time_bounds,
                f"{path}.monitorIds",
                f"monitor {monitor['id']!r} time range",
            )
    return issues


def validate_canonical_v1(
    model: Mapping[str, Any], *, capability_checks: bool = True
) -> None:
    """Validate structure, cross-references, and optionally this HFSS subset."""

    if not isinstance(model, Mapping):
        raise CanonicalHfssProjectionError([ProjectionIssue("$", "type", "must be a JSON object")])
    _reject_non_i_json_strings(model)
    issues = _schema_issues(model) + _global_id_issues(model)
    if issues:
        raise CanonicalHfssProjectionError(issues)
    issues = _reference_issues(model)
    if issues:
        raise CanonicalHfssProjectionError(issues)
    issues = _semantic_issues(model)
    if issues:
        raise CanonicalHfssProjectionError(issues)
    if capability_checks:
        subset_issues = _hfss_subset_issues(model)
        if subset_issues:
            raise CanonicalHfssProjectionError(subset_issues)


def _value(model: Mapping[str, Any], raw: Any) -> float:
    return _resolve_scalar(model, raw)


def _vector(model: Mapping[str, Any], raw: Sequence[Any]) -> List[float]:
    return [_value(model, item) for item in raw]


def _is_zero_vector(values: Sequence[float]) -> bool:
    return all(abs(value) <= _FLOAT_TOLERANCE for value in values)


def _hfss_subset_issues(model: Mapping[str, Any]) -> List[ProjectionIssue]:
    issues: List[ProjectionIssue] = []
    if len(model.get("studies", [])) != 1:
        issues.append(ProjectionIssue("$.studies", "unsupported_study_count", "exact HFSS projection currently requires exactly one study"))

    for index, material in enumerate(model.get("materials", [])):
        path = f"$.materials[{index}]"
        if material.get("kind") not in {"vacuum", "dielectric", "conductor"}:
            issues.append(ProjectionIssue(f"{path}.kind", "unsupported_material_kind", "HFSS scalar projection supports vacuum, dielectric, and finite conductor materials"))
        if material.get("density") is not None:
            issues.append(ProjectionIssue(f"{path}.density", "lossy_material_property", "HFSS EM material lowering does not preserve density"))
        em = material.get("electromagnetic") or {}
        if em.get("magneticLossTangent") is not None:
            issues.append(ProjectionIssue(f"{path}.electromagnetic.magneticLossTangent", "unsupported_material_property", "the runner only preserves electric dielectric loss tangent"))
        for field in ("relativePermittivity", "relativePermeability", "conductivity", "electricLossTangent"):
            prop = em.get(field)
            if prop is not None and prop.get("representation") != "scalar":
                issues.append(ProjectionIssue(f"{path}.electromagnetic.{field}", "unsupported_tensor", "tensor/anisotropic material properties are not preserved by the current runner"))

    for index, node in enumerate(model.get("geometry", [])):
        path = f"$.geometry[{index}]"
        if node.get("kind") == "primitive" and node.get("definition", {}).get("primitive") not in {"box", "sphere", "cylinder", "sheet"}:
            issues.append(ProjectionIssue(f"{path}.definition.primitive", "unsupported_primitive", "HFSS projection supports box, sphere, cylinder, and finite sheet primitives"))
        if node.get("kind") == "boolean" and node.get("keepOperands") is not False:
            issues.append(ProjectionIssue(f"{path}.keepOperands", "unsupported_keep_operands", "the current runner requires consume-once keepOperands=false booleans"))
        for transform_index, transform in enumerate(node.get("transforms", []) or []):
            transform_path = f"{path}.transforms[{transform_index}]"
            if transform.get("kind") != "translate":
                pivot = _vector(model, transform.get("pivot", []))
                if _contains_parameter_reference(transform.get("pivot", [])):
                    issues.append(
                        ProjectionIssue(
                            f"{transform_path}.pivot",
                            "unsupported_parameterized_pivot",
                            "the verified PyAEDT frame path cannot preserve a variable rotation/scale pivot",
                        )
                    )
                if not _is_zero_vector(pivot):
                    issues.append(ProjectionIssue(f"{transform_path}.pivot", "unsupported_pivot", "the current PyAEDT frame path preserves only project-origin rotation/scale pivots"))
            if transform.get("kind") == "scale":
                factors = _vector(model, transform["factors"])
                if any(value <= 0.0 for value in factors):
                    issues.append(ProjectionIssue(f"{transform_path}.factors", "unsupported_negative_scale", "HFSS projection requires strictly positive scale factors"))
            elif transform.get("kind") == "rotate_euler" and transform.get("convention") != "extrinsic_xyz":
                issues.append(ProjectionIssue(f"{transform_path}.convention", "unsupported_euler_convention", "the runner's fixed-axis X/Y/Z order is exactly extrinsic_xyz only"))
            elif transform.get("kind") == "rotate_axis_angle":
                axis = [float(item) for item in transform["axis"]]
                nonzero = [idx for idx, item in enumerate(axis) if abs(item) > _FLOAT_TOLERANCE]
                if len(nonzero) != 1 or abs(abs(axis[nonzero[0]]) - 1.0) > _FLOAT_TOLERANCE:
                    issues.append(ProjectionIssue(f"{transform_path}.axis", "unsupported_rotation_axis", "axis-angle rotation must use a signed project X, Y, or Z unit axis"))
                elif axis[nonzero[0]] < 0.0 and _is_parameter_reference(transform.get("angle")):
                    issues.append(
                        ProjectionIssue(
                            f"{transform_path}.angle",
                            "unsupported_parameterized_negative_axis_angle",
                            "a negative signed axis would require an undeclared derived expression; use the positive cardinal axis and a signed angle parameter",
                        )
                    )

    studies = model.get("studies", [])
    if len(studies) == 1:
        study = studies[0]
        if study.get("kind") != "frequency_domain_em":
            issues.append(ProjectionIssue("$.studies[0].kind", "unsupported_study", "the current HFSS runner supports driven frequency-domain EM only"))
        if (study.get("frequencies") or {}).get("kind") != "single":
            issues.append(ProjectionIssue("$.studies[0].frequencies", "unsupported_frequency_sampling", "exact canonical projection currently requires one setup frequency"))
        mesh = study.get("mesh") or {}
        for field in ("cellsPerWavelength", "adaptivePasses", "convergenceDelta"):
            if field in mesh:
                issues.append(ProjectionIssue(f"$.studies[0].mesh.{field}", "unsupported_mesh_control", f"the generated runner does not enforce canonical {field}"))
        if {str(item).casefold() for item in study.get("excitationIds", [])} != {
            str(item["id"]).casefold() for item in model.get("excitations", [])
        }:
            issues.append(ProjectionIssue("$.studies[0].excitationIds", "unsupported_scoping", "the sole study must reference every declared excitation"))
        if {str(item).casefold() for item in study.get("boundaryIds", [])} != {
            str(item["id"]).casefold() for item in model.get("boundaries", [])
        }:
            issues.append(ProjectionIssue("$.studies[0].boundaryIds", "unsupported_scoping", "the sole study must reference every declared boundary"))
        if {str(item).casefold() for item in study.get("monitorIds", [])} != {
            str(item["id"]).casefold() for item in model.get("monitors", [])
        }:
            issues.append(ProjectionIssue("$.studies[0].monitorIds", "unsupported_scoping", "the sole study must reference every declared monitor"))
        unsupported_outputs = set(study.get("outputs", [])) - {"near_field_e", "far_field"}
        if unsupported_outputs:
            issues.append(ProjectionIssue("$.studies[0].outputs", "unsupported_outputs", f"unsupported exact HFSS outputs: {sorted(unsupported_outputs)}"))

    excitations = model.get("excitations", [])
    if len(excitations) != 1:
        issues.append(ProjectionIssue("$.excitations", "unsupported_excitation_count", "near/far HFSS projection requires exactly one unambiguous excitation"))
    elif excitations[0].get("kind") != "plane_wave":
        issues.append(ProjectionIssue("$.excitations[0].kind", "unsupported_excitation", "canonical port semantics do not contain the extra conductor/integration data required by the current runner"))
    else:
        excitation = excitations[0]
        amplitude = _value(model, excitation["amplitude"]["value"])
        phase = _value(model, excitation["phase"]["value"])
        if _is_parameter_reference(excitation["amplitude"]["value"]):
            issues.append(
                ProjectionIssue(
                    "$.excitations[0].amplitude.value",
                    "unsupported_parameterized_plane_wave_amplitude",
                    "the verified PyAEDT plane-wave contract has fixed 1 V/m normalization and cannot retain an amplitude design-variable reference",
                )
            )
        if _is_parameter_reference(excitation["phase"]["value"]):
            issues.append(
                ProjectionIssue(
                    "$.excitations[0].phase.value",
                    "unsupported_parameterized_plane_wave_phase",
                    "the verified PyAEDT plane-wave contract has fixed zero phase and cannot retain a phase design-variable reference",
                )
            )
        if not math.isclose(amplitude, 1.0, rel_tol=0.0, abs_tol=_FLOAT_TOLERANCE):
            issues.append(ProjectionIssue("$.excitations[0].amplitude", "unsupported_plane_wave_amplitude", "PyAEDT plane_wave lowering preserves only its fixed 1 V/m normalization"))
        if not math.isclose(phase, 0.0, rel_tol=0.0, abs_tol=_FLOAT_TOLERANCE):
            issues.append(ProjectionIssue("$.excitations[0].phase", "unsupported_plane_wave_phase", "PyAEDT plane_wave lowering preserves only zero reference phase"))
        polarization = [float(item) for item in excitation["polarization"]]
        if not any(
            all(_close(polarization[index], 1.0 if index == axis else 0.0) for index in range(3))
            for axis in range(3)
        ):
            issues.append(ProjectionIssue("$.excitations[0].polarization", "unsupported_plane_wave_polarization", "strict SimIR 0.1 can encode only positive project X, Y, or Z plane-wave polarization without loss"))

    for index, boundary in enumerate(model.get("boundaries", [])):
        if boundary.get("kind") != "radiation":
            issues.append(ProjectionIssue(f"$.boundaries[{index}].kind", "unsupported_boundary", "only explicit top/bottom targeted radiation sheets are currently exact"))

    aggregate_field_samples = 0
    for index, monitor in enumerate(model.get("monitors", [])):
        path = f"$.monitors[{index}]"
        if monitor.get("kind") == "near_field":
            if monitor.get("fields") != ["E"] and set(monitor.get("fields", [])) != {"E"}:
                issues.append(ProjectionIssue(f"{path}.fields", "unsupported_near_field", "the runner's verified scalar export is full-vector ComplexMag_E only"))
            if monitor.get("components") != ["magnitude"] and set(monitor.get("components", [])) != {"magnitude"}:
                issues.append(ProjectionIssue(f"{path}.components", "unsupported_near_component", "only full-vector magnitude is preserved"))
            if monitor.get("complexRepresentation") != "magnitude_phase":
                issues.append(ProjectionIssue(f"{path}.complexRepresentation", "unsupported_complex_representation", "ComplexMag_E preserves the magnitude branch of magnitude_phase"))
            sampling = monitor.get("sampling") or {}
            if sampling.get("domain") != "frequency" or (sampling.get("frequencies") or {}).get("kind") != "single":
                issues.append(ProjectionIssue(f"{path}.sampling", "unsupported_near_sampling", "near-field export requires one frequency sample"))
            counts = (monitor.get("grid") or {}).get("counts", [])
            if any(not isinstance(item, int) or isinstance(item, bool) or not 2 <= item <= 201 for item in counts):
                issues.append(ProjectionIssue(f"{path}.grid.counts", "unsupported_grid_count", "HFSS Cartesian exports support 2 through 201 samples per axis"))
            elif len(counts) == 3:
                aggregate_field_samples += math.prod(counts)
        else:
            if monitor.get("quantity") not in {"directivity", "gain", "realized_gain"}:
                issues.append(ProjectionIssue(f"{path}.quantity", "unsupported_far_quantity", "HFSS report lowering supports total directivity, gain, or realized gain"))
            if monitor.get("polarization") != "total":
                issues.append(ProjectionIssue(f"{path}.polarization", "unsupported_far_polarization", "the current report path preserves total polarization only"))
            if monitor.get("normalization") != "absolute":
                issues.append(ProjectionIssue(f"{path}.normalization", "unsupported_far_normalization", "the current report path emits absolute linear quantities"))
            for field in ("theta", "phi"):
                if (monitor.get(field) or {}).get("kind") != "linear":
                    issues.append(ProjectionIssue(f"{path}.{field}", "unsupported_angular_sampling", "HFSS infinite-sphere lowering requires a linear angular grid"))
                if _contains_parameter_reference(monitor.get(field) or {}):
                    issues.append(
                        ProjectionIssue(
                            f"{path}.{field}",
                            "unsupported_parameterized_angular_grid",
                            "the linear point-count contract requires a derived step expression that SimIR 0.1 does not represent; use literal theta/phi bounds",
                        )
                    )
            if (monitor.get("frequencies") or {}).get("kind") != "single":
                issues.append(ProjectionIssue(f"{path}.frequencies", "unsupported_far_frequency_sampling", "one far-field report frequency is currently exact"))
            theta_points = (monitor.get("theta") or {}).get("points")
            phi_points = (monitor.get("phi") or {}).get("points")
            if isinstance(theta_points, int) and isinstance(phi_points, int):
                angular_samples = theta_points * phi_points
                aggregate_field_samples += angular_samples
                if angular_samples > _MAX_FAR_FIELD_SAMPLES:
                    issues.append(
                        ProjectionIssue(
                            path,
                            "unsupported_far_grid_size",
                            f"far-field grid contains {angular_samples} samples; limit is {_MAX_FAR_FIELD_SAMPLES}",
                        )
                    )
    if aggregate_field_samples > _MAX_TOTAL_FIELD_SAMPLES:
        issues.append(
            ProjectionIssue(
                "$.monitors",
                "unsupported_aggregate_output_size",
                f"requested field grids contain {aggregate_field_samples} samples; aggregate limit is {_MAX_TOTAL_FIELD_SAMPLES}",
            )
        )
    return issues


def _material_to_simir(model: Mapping[str, Any], material: Mapping[str, Any]) -> Dict[str, Any]:
    source_id = "source_canonical_projection"
    em_source = material.get("electromagnetic") or {}
    em: Dict[str, Any] = {}
    mapping = {
        "relativePermittivity": ("relative_permittivity", ""),
        "relativePermeability": ("relative_permeability", ""),
        "conductivity": ("conductivity", "S/m"),
        "electricLossTangent": ("loss_tangent", ""),
    }
    validity = em_source.get("frequencyValidity")
    valid_range = None
    if validity:
        valid_range = {
            "frequency": {
                "start": {"value": _simir_scalar(model, validity["minimum"]), "unit": "GHz"},
                "stop": {"value": _simir_scalar(model, validity["maximum"]), "unit": "GHz"},
            }
        }
    for canonical_key, (simir_key, unit) in mapping.items():
        prop = em_source.get(canonical_key)
        if prop is None:
            continue
        payload: Dict[str, Any] = {
            "kind": "constant",
            "value": _simir_scalar(model, prop["value"]),
            "source_ref": source_id,
        }
        if unit:
            payload["unit"] = unit
        if valid_range:
            payload["valid_range"] = copy.deepcopy(valid_range)
        em[simir_key] = payload
    backend_names = {"hfss": "vacuum"} if material.get("kind") == "vacuum" else {}
    return {
        "id": material["id"],
        "name": material["name"],
        "aliases": list(material.get("aliases", [])),
        "domains": {"em": em},
        "composition": [],
        "provenance": [{"id": source_id, "kind": "generated", "label": "Canonical v1 deterministic HFSS projection"}],
        "backend_names": backend_names,
        "canonical_kind": material["kind"],
    }


def _primitive_dimension(node: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> str:
    if node.get("kind") == "primitive":
        return "sheet" if node["definition"]["primitive"] == "sheet" else "solid"
    dimensions = {_primitive_dimension(by_id[str(item).casefold()], by_id) for item in node["operands"]}
    return dimensions.pop() if len(dimensions) == 1 else "mixed"


def _composition_plan(
    model: Mapping[str, Any], physical_roots: Sequence[str]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_id = {str(item["id"]).casefold(): item for item in model["geometry"]}
    consumers: Dict[str, List[str]] = {key: [] for key in by_id}
    for node in model["geometry"]:
        if node["kind"] == "boolean":
            for operand in node["operands"]:
                consumers[str(operand).casefold()].append(node["id"])
    issues: List[ProjectionIssue] = []
    for key, owners in consumers.items():
        if len(owners) > 1:
            issues.append(ProjectionIssue("$.geometry", "shared_boolean_operand", f"geometry {by_id[key]['id']!r} is consumed by multiple booleans {owners!r}"))
    root_keys = {item.casefold() for item in physical_roots}
    for root in root_keys:
        if consumers[root]:
            issues.append(ProjectionIssue("$.studies[0].geometryIds", "selected_consumed_operand", f"selected geometry {by_id[root]['id']!r} is consumed by {consumers[root]!r}"))

    reachable: set[str] = set()

    def visit(key: str) -> None:
        if key in reachable:
            return
        reachable.add(key)
        node = by_id[key]
        if node["kind"] == "boolean":
            for operand in node["operands"]:
                visit(str(operand).casefold())

    for root in root_keys:
        visit(root)
    if issues:
        raise CanonicalHfssProjectionError(issues)

    emitted_nodes: List[Dict[str, Any]] = []
    relations: List[Dict[str, Any]] = []
    aliases: set[str] = set()

    def lower(key: str, alias: str, inherited: Sequence[Mapping[str, Any]]) -> None:
        node = by_id[key]
        if node["kind"] == "primitive":
            if alias.casefold() in aliases:
                raise CanonicalHfssProjectionError([ProjectionIssue("$.geometry", "alias_collision", f"duplicate projected node alias {alias!r}")])
            aliases.add(alias.casefold())
            definition = node["definition"]
            primitive = definition["primitive"]
            if primitive == "box":
                geometry = {"kind": "box", "parameters": {"size": _simir_vector(model, definition["size"])}}
            elif primitive == "sphere":
                geometry = {"kind": "sphere", "parameters": {"radius": _simir_scalar(model, definition["radius"])}}
            elif primitive == "cylinder":
                geometry = {"kind": "cylinder", "parameters": {"radius": _simir_scalar(model, definition["radius"]), "height": _simir_scalar(model, definition["height"]), "axis": definition["axis"]}}
            elif primitive == "sheet":
                geometry = {"kind": "plane", "parameters": {"orientation": "XY", "size": _simir_vector(model, definition["size"])}}
            else:  # guarded by capability validation
                raise AssertionError(primitive)
            material_id = node.get("materialId")
            slots = [] if material_id is None else [{"slot": "surface" if primitive == "sheet" else "body", "material_id": material_id}]
            emitted_nodes.append({
                "id": alias,
                "kind": "object",
                "label": alias,
                "semantic_tags": ["canonical_v1", primitive],
                "frame": "world",  # replaced after deterministic frame emission
                "geometry": geometry,
                "material_slots": slots,
                "_canonical_transforms": list(node.get("transforms", [])) + list(inherited),
            })
            return

        if _primitive_dimension(node, by_id) == "mixed":
            raise CanonicalHfssProjectionError([ProjectionIssue("$.geometry", "mixed_boolean_dimensions", f"boolean {node['id']!r} mixes sheet and solid operands")])
        inherited_here = list(node.get("transforms", [])) + list(inherited)
        operands = list(node["operands"])
        lower(str(operands[0]).casefold(), alias, inherited_here)
        for operand_index, operand in enumerate(operands[1:], start=1):
            tool_node = by_id[str(operand).casefold()]
            tool_alias = str(tool_node["id"])
            lower(str(operand).casefold(), tool_alias, inherited_here)
            relations.append({
                "id": f"rel_{node['id']}_{operand_index}",
                "kind": f"boolean_{node['operation']}",
                "source": tool_alias,
                "target": alias,
                "properties": {"keep_originals": False},
            })
        # The retained blank carries the authoritative boolean-result material.
        retained = next(item for item in emitted_nodes if item["id"] == alias)
        material_id = node.get("materialId")
        retained["material_slots"] = [] if material_id is None else [{"slot": "surface" if _primitive_dimension(node, by_id) == "sheet" else "body", "material_id": material_id}]

    for root in sorted(physical_roots):
        lower(root.casefold(), root, [])
    return emitted_nodes, relations


def _transform_to_frame(model: Mapping[str, Any], transform: Mapping[str, Any]) -> Dict[str, Any]:
    identity = {
        "translation": [0.0, 0.0, 0.0],
        "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
        "scale": [1.0, 1.0, 1.0],
    }
    kind = transform["kind"]
    if kind == "translate":
        identity["translation"] = _simir_vector(model, transform["vector"])
    elif kind == "scale":
        identity["scale"] = _simir_vector(model, transform["factors"])
    elif kind == "rotate_euler":
        identity["rotation"]["value"] = _simir_vector(model, transform["angles"])
    elif kind == "rotate_axis_angle":
        axis = [float(item) for item in transform["axis"]]
        axis_index = next(index for index, value in enumerate(axis) if abs(value) > _FLOAT_TOLERANCE)
        angles: List[Any] = [0.0, 0.0, 0.0]
        if axis[axis_index] > 0:
            angles[axis_index] = _simir_scalar(model, transform["angle"])
        else:
            # Parameterized negative-axis angles are rejected by the exact
            # subset gate because SimIR intentionally has no raw expressions.
            angles[axis_index] = -_value(model, transform["angle"])
        identity["rotation"]["value"] = angles
    return identity


def _emit_frames(model: Mapping[str, Any], nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    frames: List[Dict[str, Any]] = [{"id": "world", "parent": None, "transform": {"translation": [0.0, 0.0, 0.0], "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]}, "scale": [1.0, 1.0, 1.0]}}]
    for node_index, node in enumerate(nodes):
        transforms = node.pop("_canonical_transforms")
        parent = "world"
        # Frame traversal is leaf -> parent, so build parents from the final
        # canonical operation backwards and point the node at operation zero.
        frame_ids = [f"hfss_frame_{node_index}_{index}" for index in range(len(transforms))]
        for reverse_index in range(len(transforms) - 1, -1, -1):
            frame_id = frame_ids[reverse_index]
            frames.append({"id": frame_id, "parent": parent, "transform": _transform_to_frame(model, transforms[reverse_index])})
            parent = frame_id
        node["frame"] = frame_ids[0] if frame_ids else "world"
    return frames


def _matmul(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[sum(left[row][k] * right[k][col] for k in range(4)) for col in range(4)] for row in range(4)]


def _affine_for_transforms(model: Mapping[str, Any], transforms: Sequence[Mapping[str, Any]]) -> List[List[float]]:
    matrix = [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]
    for transform in transforms:
        operation = [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]
        kind = transform["kind"]
        if kind == "translate":
            for index, value in enumerate(_vector(model, transform["vector"])):
                operation[index][3] = value
        elif kind == "scale":
            for index, value in enumerate(_vector(model, transform["factors"])):
                operation[index][index] = value
        else:
            rotations: List[tuple[int, float]] = []
            if kind == "rotate_euler":
                rotations = list(enumerate(_vector(model, transform["angles"])))
            else:
                axis = [float(item) for item in transform["axis"]]
                index = next(i for i, value in enumerate(axis) if abs(value) > _FLOAT_TOLERANCE)
                rotations = [(index, _value(model, transform["angle"]) * (1.0 if axis[index] > 0 else -1.0))]
            operation = [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]
            for axis, angle_deg in rotations:
                angle = math.radians(angle_deg)
                cosine, sine = math.cos(angle), math.sin(angle)
                rotation = [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]
                a, b = ((1, 2) if axis == 0 else (0, 2) if axis == 1 else (0, 1))
                rotation[a][a] = cosine
                rotation[b][b] = cosine
                if axis == 1:
                    rotation[a][b], rotation[b][a] = sine, -sine
                else:
                    rotation[a][b], rotation[b][a] = -sine, sine
                operation = _matmul(rotation, operation)
        matrix = _matmul(operation, matrix)
    return matrix


def _apply(matrix: Sequence[Sequence[float]], point: Sequence[float]) -> List[float]:
    return [sum(matrix[row][col] * (point[col] if col < 3 else 1.0) for col in range(4)) for row in range(3)]


def _resolve_simir_scalar(
    parameters: Sequence[Mapping[str, Any]], value: Any
) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, Mapping) and isinstance(value.get("parameter_id"), str):
        wanted = str(value["parameter_id"]).casefold()
        for parameter in parameters:
            if str(parameter.get("id", "")).casefold() == wanted:
                return float(parameter["value"])
    raise ValueError(f"Cannot resolve SimIR scalar {value!r}")


def _node_bounds_from_projected(
    node: Mapping[str, Any],
    frames: Mapping[str, Mapping[str, Any]],
    parameters: Sequence[Mapping[str, Any]],
) -> List[List[float]]:
    transforms: List[Mapping[str, Any]] = []
    frame_id = node["frame"]
    while frame_id != "world":
        frame = frames[frame_id]
        t = frame["transform"]
        scale = [_resolve_simir_scalar(parameters, value) for value in t["scale"]]
        if any(abs(v - 1.0) > _FLOAT_TOLERANCE for v in scale):
            transforms.append({"kind": "scale", "factors": scale})
        for axis, angle in enumerate(t["rotation"]["value"]):
            angle = _resolve_simir_scalar(parameters, angle)
            if abs(angle) > _FLOAT_TOLERANCE:
                unit_axis = [0.0, 0.0, 0.0]
                unit_axis[axis] = 1.0
                transforms.append({"kind": "rotate_axis_angle", "axis": unit_axis, "angle": angle})
        translation = [
            _resolve_simir_scalar(parameters, value) for value in t["translation"]
        ]
        if any(abs(v) > _FLOAT_TOLERANCE for v in translation):
            transforms.append({"kind": "translate", "vector": translation})
        frame_id = frame["parent"]
    fake_model = {"parameters": []}
    matrix = _affine_for_transforms(fake_model, transforms)
    geometry = node["geometry"]
    kind = geometry["kind"]
    params = geometry["parameters"]
    if kind == "box":
        half = [
            _resolve_simir_scalar(parameters, value) / 2.0
            for value in params["size"]
        ]
        points = [_apply(matrix, [x, y, z]) for x in (-half[0], half[0]) for y in (-half[1], half[1]) for z in (-half[2], half[2])]
    elif kind == "plane":
        half = [
            _resolve_simir_scalar(parameters, params["size"][0]) / 2.0,
            _resolve_simir_scalar(parameters, params["size"][1]) / 2.0,
        ]
        points = [_apply(matrix, [x, y, 0.0]) for x in (-half[0], half[0]) for y in (-half[1], half[1])]
    elif kind == "sphere":
        center = _apply(matrix, [0.0, 0.0, 0.0])
        radius = _resolve_simir_scalar(parameters, params["radius"])
        extents = [radius * math.sqrt(sum(matrix[row][col] ** 2 for col in range(3))) for row in range(3)]
        return [[center[i] - extents[i] for i in range(3)], [center[i] + extents[i] for i in range(3)]]
    else:
        axis_index = {"x": 0, "y": 1, "z": 2}[params["axis"]]
        radial = [idx for idx in range(3) if idx != axis_index]
        center = _apply(matrix, [0.0, 0.0, 0.0])
        height = _resolve_simir_scalar(parameters, params["height"])
        radius = _resolve_simir_scalar(parameters, params["radius"])
        extents = [
            abs(matrix[row][axis_index]) * height / 2.0
            + radius * math.sqrt(matrix[row][radial[0]] ** 2 + matrix[row][radial[1]] ** 2)
            for row in range(3)
        ]
        return [[center[i] - extents[i] for i in range(3)], [center[i] + extents[i] for i in range(3)]]
    return [[min(point[axis] for point in points) for axis in range(3)], [max(point[axis] for point in points) for axis in range(3)]]


def _scene_bounds(
    nodes: Sequence[Mapping[str, Any]],
    frames: Sequence[Mapping[str, Any]],
    target_ids: Sequence[str],
    parameters: Sequence[Mapping[str, Any]],
) -> List[List[float]]:
    frame_map = {str(item["id"]): item for item in frames}
    node_map = {str(item["id"]): item for item in nodes}
    bounds = [
        _node_bounds_from_projected(node_map[item], frame_map, parameters)
        for item in target_ids
    ]
    return [[min(item[0][axis] for item in bounds) for axis in range(3)], [max(item[1][axis] for item in bounds) for axis in range(3)]]


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1.0e-10, abs_tol=1.0e-10)


def _radiation_boundaries(
    model: Mapping[str, Any], scene: Sequence[Sequence[float]], geometry_by_id: Mapping[str, Mapping[str, Any]]
) -> tuple[List[Dict[str, Any]], set[str]]:
    result: List[Dict[str, Any]] = []
    functional: set[str] = set()
    issues: List[ProjectionIssue] = []
    for boundary_index, boundary in enumerate(model["boundaries"]):
        for target_index, target_id in enumerate(boundary["targetGeometryIds"]):
            key = str(target_id).casefold()
            path = f"$.boundaries[{boundary_index}].targetGeometryIds[{target_index}]"
            if key in functional:
                issues.append(
                    ProjectionIssue(
                        path,
                        "duplicate_boundary_target",
                        "one functional sheet cannot be lowered as multiple coincident HFSS radiation sheets",
                    )
                )
                continue
            functional.add(key)
            node = geometry_by_id[key]
            if node.get("kind") != "primitive" or node.get("definition", {}).get("primitive") != "sheet":
                issues.append(ProjectionIssue(path, "unsupported_radiation_target", "targeted HFSS radiation requires a finite canonical sheet"))
                continue
            if node.get("materialId") is not None:
                issues.append(ProjectionIssue(path, "radiation_sheet_material", "a functional radiation sheet cannot also carry a volume/surface material"))
            if any(transform.get("kind") not in {"translate", "scale"} for transform in node.get("transforms", []) or []):
                issues.append(ProjectionIssue(path, "unsupported_radiation_orientation", "radiation sheet must remain axis-aligned in the project XY plane"))
                continue
            matrix = _affine_for_transforms(model, node.get("transforms", []) or [])
            size = _vector(model, node["definition"]["size"])
            corners = [_apply(matrix, [x, y, 0.0]) for x in (-size[0] / 2.0, size[0] / 2.0) for y in (-size[1] / 2.0, size[1] / 2.0)]
            lower = [min(point[axis] for point in corners) for axis in range(3)]
            upper = [max(point[axis] for point in corners) for axis in range(3)]
            if not all(_close(lower[axis], scene[0][axis]) and _close(upper[axis], scene[1][axis]) for axis in (0, 1)):
                issues.append(ProjectionIssue(path, "radiation_extent_mismatch", "radiation sheet XY extent must exactly match the projected study scene XY extent"))
                continue
            z = (lower[2] + upper[2]) / 2.0
            if z > scene[1][2] + _FLOAT_TOLERANCE:
                side, offset = "z_top", z - scene[1][2]
            elif z < scene[0][2] - _FLOAT_TOLERANCE:
                side, offset = "z_bottom", scene[0][2] - z
            else:
                issues.append(ProjectionIssue(path, "radiation_offset_invalid", "radiation sheet must lie strictly above or below the study scene"))
                continue
            if any(
                item["canonical_nominal_side"] == side
                and _close(float(item["canonical_nominal_offset"]["value"]), offset)
                for item in result
            ):
                issues.append(
                    ProjectionIssue(
                        path,
                        "duplicate_radiation_sheet",
                        "multiple canonical targets resolve to the same generated HFSS radiation sheet",
                    )
                )
                continue
            result.append({
                "id": f"canonical_radiation_{boundary_index + 1}_{target_index + 1}",
                "kind": "radiation",
                "target": str(node["id"]),
                "properties": {"assignment": "object"},
                "canonical_boundary_id": boundary["id"],
                "canonical_target_geometry_id": str(node["id"]),
                "canonical_nominal_side": side,
                "canonical_nominal_offset": {"value": offset, "unit": "mm"},
            })
    if issues:
        raise CanonicalHfssProjectionError(issues)
    return result, functional


def _sampling_single(model: Mapping[str, Any], sampling: Mapping[str, Any]) -> float:
    return _value(model, sampling["value"])


def _outputs(
    model: Mapping[str, Any], study: Mapping[str, Any], scene: Sequence[Sequence[float]]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    monitors = {str(item["id"]).casefold(): item for item in model["monitors"]}
    study_frequency = _sampling_single(model, study["frequencies"])
    outputs: List[Dict[str, Any]] = []
    expected: List[Dict[str, Any]] = []
    issues: List[ProjectionIssue] = []
    expression_map = {"directivity": "DirectivityTotal", "gain": "GainTotal", "realized_gain": "RealizedGainTotal"}
    excitation_id = model["excitations"][0]["id"]
    for output_index, monitor_id in enumerate(study["monitorIds"]):
        monitor = monitors[str(monitor_id).casefold()]
        path = f"$.monitors[{model['monitors'].index(monitor)}]"
        if monitor["kind"] == "near_field":
            frequency = _sampling_single(model, monitor["sampling"]["frequencies"])
            if not _close(frequency, study_frequency):
                issues.append(ProjectionIssue(f"{path}.sampling", "frequency_mismatch", "near-field sample must equal the single HFSS setup frequency"))
                continue
            grid = monitor["grid"]
            origin = _vector(model, grid["origin"])
            spacing = _vector(model, grid["spacing"])
            counts = list(grid["counts"])
            stop = [origin[axis] + spacing[axis] * (counts[axis] - 1) for axis in range(3)]
            padding_values = [scene[0][axis] - origin[axis] for axis in range(3)] + [stop[axis] - scene[1][axis] for axis in range(3)]
            padding = padding_values[0]
            if padding < -_FLOAT_TOLERANCE or not all(_close(value, padding) for value in padding_values):
                issues.append(ProjectionIssue(f"{path}.grid", "unsupported_grid_bounds", "current HFSS exporter requires one uniform non-negative padding around projected study bounds"))
                continue
            expected_spacing = [(scene[1][axis] - scene[0][axis] + 2.0 * padding) / (counts[axis] - 1) for axis in range(3)]
            if not all(_close(spacing[axis], expected_spacing[axis]) for axis in range(3)):
                issues.append(ProjectionIssue(f"{path}.grid.spacing", "unsupported_grid_spacing", "spacing/counts do not exactly cover the requested uniformly padded HFSS volume"))
                continue
            payload = {
                "kind": "near_field",
                "target": "study_target_nodes",
                "format": "volume",
                "properties": {
                    "quantity": "ComplexMag_E",
                    "grid_type": "Cartesian",
                    "grid_samples": counts,
                    "padding": {"value": max(0.0, padding), "unit": "mm"},
                    "canonical_grid": {
                        "origin": _simir_vector(model, grid["origin"]),
                        "spacing": _simir_vector(model, grid["spacing"]),
                        "counts": counts,
                        "unit": "mm",
                    },
                    "coordinate_system": "Global",
                    "is_vector": False,
                    "export_with_sample_points": True,
                    "export_in_si_system": False,
                    "export_field_in_reference": True,
                },
            }
            outputs.append(payload)
            expected.append({"kind": "near_field_volume", "grid_start": origin, "grid_stop": stop, "grid_samples": counts, "quantity": "ComplexMag_E"})
        else:
            frequency = _sampling_single(model, monitor["frequencies"])
            if not _close(frequency, study_frequency):
                issues.append(ProjectionIssue(f"{path}.frequencies", "frequency_mismatch", "far-field sample must equal the single HFSS setup frequency"))
                continue
            theta, phi = monitor["theta"], monitor["phi"]
            theta_start, theta_stop = _value(model, theta["start"]), _value(model, theta["stop"])
            phi_start, phi_stop = _value(model, phi["start"]), _value(model, phi["stop"])
            theta_step = (theta_stop - theta_start) / (theta["points"] - 1)
            phi_step = (phi_stop - phi_start) / (phi["points"] - 1)
            payload = {
                "kind": "far_field",
                "target": f"far_field_{monitor['id']}",
                "format": "csv",
                "properties": {
                    "expression": expression_map[monitor["quantity"]],
                    "report_name": f"Canonical_{monitor['id']}_Report",
                    "setup_sweep": "LastAdaptive",
                    "frequency": {
                        "value": _simir_scalar(model, monitor["frequencies"]["value"]),
                        "unit": "GHz",
                    },
                    "primary_sweep": "Phi",
                    "secondary_sweep": "Theta",
                    "source_context": f"{excitation_id}:1",
                    "sphere": {
                        "name": f"Canonical_{monitor['id']}_Sphere",
                        "definition": "Theta-Phi",
                        "theta": {"start": {"value": theta_start, "unit": "deg"}, "stop": {"value": theta_stop, "unit": "deg"}, "step": {"value": theta_step, "unit": "deg"}},
                        "phi": {"start": {"value": phi_start, "unit": "deg"}, "stop": {"value": phi_stop, "unit": "deg"}, "step": {"value": phi_step, "unit": "deg"}},
                    },
                },
            }
            outputs.append(payload)
            expected.append({"kind": "far_field_csv", "expression": expression_map[monitor["quantity"]], "frequency": frequency, "theta": [theta_start, theta_stop, theta_step], "phi": [phi_start, phi_stop, phi_step], "source_context": f"{excitation_id}:1"})
    if issues:
        raise CanonicalHfssProjectionError(issues)
    return outputs, expected


def _verify_adapter_plan(actual: Sequence[Mapping[str, Any]], expected: Sequence[Mapping[str, Any]]) -> None:
    issues: List[ProjectionIssue] = []
    if len(actual) != len(expected):
        issues.append(ProjectionIssue("$.adapter_output_plan", "output_count_mismatch", f"adapter planned {len(actual)} outputs; expected {len(expected)}"))
    for index, contract in enumerate(expected):
        if index >= len(actual):
            break
        item = actual[index]
        if not isinstance(item, Mapping):
            issues.append(
                ProjectionIssue(
                    f"$.adapter_output_plan[{index}]",
                    "output_plan_type",
                    "adapter output plan item must be an object",
                )
            )
            continue
        if item.get("kind") != contract["kind"]:
            issues.append(ProjectionIssue(f"$.adapter_output_plan[{index}].kind", "output_kind_mismatch", f"expected {contract['kind']!r}, got {item.get('kind')!r}"))
            continue
        if contract["kind"] == "near_field_volume":
            for key in ("grid_start", "grid_stop"):
                observed = item.get(key)
                if not (
                    isinstance(observed, list)
                    and len(observed) == 3
                    and all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                        for value in observed
                    )
                    and all(
                        _close(float(observed[position]), float(contract[key][position]))
                        for position in range(3)
                    )
                ):
                    issues.append(ProjectionIssue(f"$.adapter_output_plan[{index}].{key}", "near_grid_mismatch", "adapter-derived grid differs from canonical grid"))
            if item.get("grid_samples") != contract["grid_samples"] or item.get("quantity") != contract["quantity"]:
                issues.append(ProjectionIssue(f"$.adapter_output_plan[{index}]", "near_contract_mismatch", "adapter changed samples or field quantity"))
        else:
            if item.get("expression") != contract["expression"] or item.get("source_context") != contract["source_context"]:
                issues.append(ProjectionIssue(f"$.adapter_output_plan[{index}]", "far_contract_mismatch", "adapter changed expression or source context"))
            frequency_payload = item.get("frequency")
            frequency_value = (
                frequency_payload.get("value")
                if isinstance(frequency_payload, Mapping)
                else None
            )
            if not (
                isinstance(frequency_value, (int, float))
                and not isinstance(frequency_value, bool)
                and math.isfinite(float(frequency_value))
                and _close(float(frequency_value), contract["frequency"])
            ):
                issues.append(ProjectionIssue(f"$.adapter_output_plan[{index}].frequency", "far_frequency_mismatch", "adapter changed far-field frequency"))
            for field in ("theta", "phi"):
                observed = item.get(field)
                values = (
                    [observed.get("start"), observed.get("stop"), observed.get("step")]
                    if isinstance(observed, Mapping)
                    else []
                )
                if not (
                    len(values) == 3
                    and all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                        for value in values
                    )
                    and all(
                        _close(float(values[position]), float(contract[field][position]))
                        for position in range(3)
                    )
                ):
                    issues.append(ProjectionIssue(f"$.adapter_output_plan[{index}].{field}", "far_grid_mismatch", "adapter changed angular grid"))
    if issues:
        raise CanonicalHfssProjectionError(issues)


def _verify_adapter_bounds(
    observed: Any, expected: Sequence[Sequence[float]], path: str
) -> None:
    valid_shape = (
        isinstance(observed, list)
        and len(observed) == 2
        and all(isinstance(row, list) and len(row) == 3 for row in observed)
    )
    if not valid_shape or not all(
        isinstance(observed[row][axis], (int, float))
        and not isinstance(observed[row][axis], bool)
        and math.isfinite(float(observed[row][axis]))
        and _close(float(observed[row][axis]), float(expected[row][axis]))
        for row in range(2)
        for axis in range(3)
    ):
        raise CanonicalHfssProjectionError(
            [
                ProjectionIssue(
                    path,
                    "adapter_bounds_mismatch",
                    "adapter static bounds differ from the canonical projection",
                )
            ]
        )


def project_canonical_v1_to_hfss_simir(model: Mapping[str, Any], *, binding_format: str = CANONICAL_MODEL_BINDING) -> CanonicalHfssProjection:
    """Project a canonical-v1 model into exact, adapter-preflighted HFSS SimIR.

    This function performs no filesystem writes and imports no PyAEDT module.
    """

    validate_canonical_v1(model)
    normalized = _canonicalize_validated(model)
    if binding_format == CANONICAL_MODEL_BINDING:
        canonical_document = yaml_dumps(normalized, sort_keys=True)
        canonical_hash = canonical_data_sha256(normalized, "canonical-model")
    elif binding_format == "legacy-jcs-v1":
        canonical_document, canonical_hash = _shared_sha256_jcs(normalized)
    else:
        raise ValueError("Unsupported canonical model binding format")
    study = normalized["studies"][0]
    geometry_by_id = {str(item["id"]).casefold(): item for item in normalized["geometry"]}

    functional_keys = {
        str(target).casefold()
        for boundary in normalized["boundaries"]
        for target in boundary.get("targetGeometryIds", [])
    }
    physical_roots = [
        str(geometry_by_id[str(item).casefold()]["id"])
        for item in study["geometryIds"]
        if str(item).casefold() not in functional_keys
    ]
    if not physical_roots:
        raise CanonicalHfssProjectionError([ProjectionIssue("$.studies[0].geometryIds", "missing_physical_geometry", "study needs at least one non-boundary geometry root")])

    functional_roots = sorted(
        str(geometry_by_id[key]["id"]) for key in functional_keys
    )
    simir_parameters = _simir_parameters(normalized)
    nodes, relations = _composition_plan(
        normalized, [*physical_roots, *functional_roots]
    )
    frames = _emit_frames(normalized, nodes)
    # The adapter intentionally derives both near-field and generated-radiation
    # bounds from retained study targets.  Consume-once boolean tools are not
    # targets even though they remain present in the declarative node list.
    study_scene = _scene_bounds(
        nodes, frames, physical_roots, simir_parameters
    )
    runner_scene = copy.deepcopy(study_scene)
    boundaries, verified_functional = _radiation_boundaries(
        normalized, runner_scene, geometry_by_id
    )
    if verified_functional != functional_keys:
        raise CanonicalHfssProjectionError([ProjectionIssue("$.boundaries", "functional_surface_mismatch", "not every functional surface was verified")])
    outputs, expected_outputs = _outputs(normalized, study, study_scene)

    max_element = (study.get("mesh") or {}).get("maxElementSize")
    mesh: Dict[str, Any] = {"resolution": "adaptive"}
    if max_element:
        mesh["local_refinements"] = [
            {
                "id": f"mesh_{node_id}",
                "target": node_id,
                "max_cell_size": {
                    "value": _simir_scalar(normalized, max_element["value"]),
                    "unit": "mm",
                },
            }
            for node_id in physical_roots
        ]

    frequency = _sampling_single(normalized, study["frequencies"])
    excitation = normalized["excitations"][0]
    polarization_values = [float(item) for item in excitation["polarization"]]
    polarization_token = ("linear_x", "linear_y", "linear_z")[
        max(range(3), key=lambda index: polarization_values[index])
    ]
    simir: Dict[str, Any] = {
        "schema": {"name": SIMIR_SCHEMA_NAME, "version": SIMIR_SCHEMA_VERSION},
        "metadata": {
            "id": normalized["id"],
            "created_at": DETERMINISTIC_CREATED_AT,
            "intent": {"task_type": "custom", "summary": "Deterministic canonical-v1 HFSS project projection", "audience": "engineer", "metrics": sorted(study["outputs"])},
            "source_refs": [{"id": "source_canonical_projection", "kind": "generated", "label": "MetaClaw canonical simulation v1"}],
            "canonical_binding": {
                "schema": PROJECTION_SCHEMA if binding_format == "legacy-jcs-v1" else "metaclaw.canonical_hfss_projection/2.0",
                **({"model_binding_format": binding_format} if binding_format != "legacy-jcs-v1" else {}),
                "projection_version": PROJECTION_VERSION if binding_format == "legacy-jcs-v1" else "2.0",
                "canonical_schema": f"{CANONICAL_SCHEMA_NAME}/{CANONICAL_SCHEMA_VERSION}",
                "canonical_sha256": canonical_hash,
                "hash_algorithm": "RFC8785/JCS + SHA-256" if binding_format == "legacy-jcs-v1" else "canonical-data-binding/2 canonical-model + SHA-256",
                "deterministic_timestamp_policy": "fixed_sentinel_no_wall_clock",
                "launch_authorized": False,
            },
            "capability_profile": hfss_canonical_capability_profile(),
            "projection_constraints": hfss_canonical_projection_constraints(),
        },
        "units": {"length": "mm", "frequency": "GHz", "time": "ns", "temperature": "K", "angle": "deg", "coordinate_system": "right_handed_z_up"},
        "parameters": simir_parameters,
        "frames": frames,
        "materials": [_material_to_simir(normalized, material) for material in normalized["materials"]],
        "nodes": nodes,
        "relations": relations,
        "excitations": [{
            "id": excitation["id"],
            "kind": "plane_wave",
            "frame": "world",
            "frequency": {"value": _simir_scalar(normalized, study["frequencies"]["value"]), "unit": "GHz"},
            "polarization": polarization_token,
            "waveform": {"propagation_vector": list(excitation["propagationDirection"]), "wave_type": "propagating"},
            "canonical_fixed_amplitude": {"value": 1.0, "unit": "V/m"},
            "canonical_fixed_phase": {"value": 0.0, "unit": "deg"},
        }],
        "sensors": [],
        "boundaries": boundaries,
        "studies": [{
            "id": study["id"],
            "kind": "fem_frequency_domain",
            "target_nodes": physical_roots,
            "frequency": {"value": _simir_scalar(normalized, study["frequencies"]["value"]), "unit": "GHz"},
            "mesh": mesh,
            "solver_hints": {"hfss_solution_type": "Modal", "canonical_sha256": canonical_hash, "launch_authorized": False},
            "outputs": outputs,
        }],
        "adapter_policy": {"preferred_targets": ["hfss", "ansys_aedt"], "accuracy_mode": "engineering", "require_loss_report": True, "allow_surrogates": False},
    }

    # The public adapter assessment includes strict SimIR schema/semantic checks;
    # the output plan is then compared numerically with the canonical request.
    if __package__:
        from .adapters.hfss_adapter import (
            HfssPyaedtAdapter,
            _hfss_output_export_plan,
            _scene_bounds as _adapter_scene_bounds,
            _study_target_bounds as _adapter_study_target_bounds,
        )
    else:  # Direct ``python/simulation`` entry-point compatibility.
        from adapters.hfss_adapter import (
            HfssPyaedtAdapter,
            _hfss_output_export_plan,
            _scene_bounds as _adapter_scene_bounds,
            _study_target_bounds as _adapter_study_target_bounds,
        )

    _verify_adapter_bounds(
        _adapter_scene_bounds(simir), runner_scene, "$.simir.nodes"
    )
    _verify_adapter_bounds(
        _adapter_study_target_bounds(simir["studies"][0], simir),
        study_scene,
        "$.simir.studies[0].target_nodes",
    )
    assessment = HfssPyaedtAdapter().assess(simir)
    blocking = [
        ProjectionIssue(loss.simir_path or "$.simir", f"adapter_{loss.severity.value}", f"{loss.code}: {loss.message}")
        for loss in assessment.losses
        if loss.severity.value in {"warning", "error"}
    ]
    if not assessment.compatible or blocking:
        if not blocking:
            blocking.append(ProjectionIssue("$.simir", "adapter_incompatible", "HFSS adapter reported incompatible without a structured error"))
        raise CanonicalHfssProjectionError(blocking)
    output_plan = _hfss_output_export_plan(simir)
    _verify_adapter_plan(output_plan, expected_outputs)
    return CanonicalHfssProjection(
        canonical_sha256=canonical_hash,
        canonical_document=canonical_document,
        binding_format=binding_format,
        capability_profile=hfss_canonical_capability_profile(),
        simir=simir,
        adapter_assessment=assessment.to_dict(),
        adapter_output_plan=output_plan,
    )


__all__ = [
    "CANONICAL_SCHEMA_NAME",
    "CANONICAL_SCHEMA_VERSION",
    "CanonicalHfssProjection",
    "CanonicalHfssProjectionError",
    "ProjectionIssue",
    "canonical_v1_jcs_json",
    "canonical_v1_sha256",
    "canonical_v1_yaml_sha256",
    "canonicalize_canonical_v1",
    "hfss_canonical_capability_profile",
    "hfss_canonical_projection_constraints",
    "project_canonical_v1_to_hfss_simir",
    "validate_canonical_v1",
]
