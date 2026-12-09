"""Trusted registered-skill compilers for canonical simulation models.

The local planner may select one of the keys in :data:`CANONICAL_SKILL_COMPILERS`
and provide only the declared scalar parameters.  It cannot supply source code,
paths, native solver payloads, material names, topology, or launch policy.  Each
compiler is a deterministic, versioned function owned by the server.

This module performs no filesystem access and never imports or launches a
solver.  Solver projectors remain the authority for exact-capability assessment;
in particular the COMSOL far-field construction is representable in canonical
IR but is expected to remain blocked until the version-pinned angular export
and open-region contracts are independently retained.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Sequence

from canonical_jcs import sha256_jcs


COMPILER_SCHEMA_VERSION = "metaclaw.canonical-skill-compiler/1.0"
CANONICAL_SCHEMA_NAME = "metaclaw.canonical_simulation"
CANONICAL_SCHEMA_VERSION = "1.0"

_SKILL_KEY_RE = re.compile(r"[a-z][a-z0-9_]{0,127}\Z")
_PARAM_KEY_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_INSTRUCTION_CHARS = 32_768
_MAX_PARAM_CHARS = 256

_UNITS: Dict[str, str] = {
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


@dataclass(frozen=True)
class CanonicalSkillIssue:
    path: str
    code: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"path": self.path, "code": self.code, "message": self.message}


class CanonicalSkillCompilerError(ValueError):
    """Bounded, structured refusal at the registered-construction boundary."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        issues: Sequence[CanonicalSkillIssue] = (),
    ) -> None:
        self.code = code
        self.issues = tuple(issues[:128])
        super().__init__(message)


@dataclass(frozen=True)
class NumericParameter:
    default: float
    minimum: float
    maximum: float
    canonical_unit: str

    def manifest(self) -> Dict[str, Any]:
        return {
            "type": "number",
            "default": self.default,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "canonical_unit": self.canonical_unit,
        }


@dataclass(frozen=True)
class CanonicalSkillCompiler:
    skill_key: str
    compiler_id: str
    solver: str
    projection_profile: str
    output_domain: str
    parameters: Mapping[str, NumericParameter]
    build: Callable[[Mapping[str, float]], Dict[str, Any]]
    exact_project_generation_expected: bool

    def manifest(self) -> Dict[str, Any]:
        return {
            "schema_version": COMPILER_SCHEMA_VERSION,
            "skill_key": self.skill_key,
            "compiler_id": self.compiler_id,
            "solver": self.solver,
            "projection_profile": self.projection_profile,
            "output_domain": self.output_domain,
            "parameters": {
                key: value.manifest()
                for key, value in sorted(self.parameters.items())
            },
            "instruction_semantics": "selection_only_not_interpreted",
            "exact_project_generation_expected": self.exact_project_generation_expected,
            "native_launch_permitted": False,
        }

    @property
    def manifest_sha256(self) -> str:
        _encoded, digest = sha256_jcs(self.manifest())
        return digest


@dataclass(frozen=True)
class CanonicalSkillCompilation:
    skill_key: str
    compiler_id: str
    solver: str
    projection_profile: str
    compiler_manifest_sha256: str
    instruction_sha256: str
    normalized_params: Mapping[str, float]
    model: Mapping[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": COMPILER_SCHEMA_VERSION,
            "skill_key": self.skill_key,
            "compiler_id": self.compiler_id,
            "solver": self.solver,
            "projection_profile": self.projection_profile,
            "compiler_manifest_sha256": self.compiler_manifest_sha256,
            "instruction_sha256": self.instruction_sha256,
            "normalized_params": dict(self.normalized_params),
            "model": copy.deepcopy(dict(self.model)),
        }


def _scalar(value: Any, unit: str = "1") -> Dict[str, Any]:
    return {"representation": "scalar", "value": value, "unit": unit}


def _parameter_ref(identifier: str) -> Dict[str, str]:
    return {"parameterId": identifier}


def _model_shell(identifier: str) -> Dict[str, Any]:
    return {
        "schema": {"name": CANONICAL_SCHEMA_NAME, "version": CANONICAL_SCHEMA_VERSION},
        "id": identifier,
        "units": copy.deepcopy(_UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [],
        "materials": [],
        "geometry": [],
        "excitations": [],
        "boundaries": [],
        "monitors": [],
        "studies": [],
    }


def _hfss_model(values: Mapping[str, float], *, far_field: bool) -> Dict[str, Any]:
    frequency = values["frequency_ghz"]
    epsilon_r = values["substrate_er"]
    loss_tangent = values["substrate_loss_tangent"]
    model = _model_shell(
        "HfssCanonicalFarField" if far_field else "HfssCanonicalNearField"
    )
    model["materials"] = [
        {
            "id": "Dielectric",
            "name": "Canonical isotropic dielectric",
            "kind": "dielectric",
            "electromagnetic": {
                "relativePermittivity": _scalar(epsilon_r),
                "relativePermeability": _scalar(1.0),
                "electricLossTangent": _scalar(loss_tangent),
                "frequencyValidity": {
                    "minimum": frequency * 0.9,
                    "maximum": frequency * 1.1,
                    "unit": "GHz",
                },
            },
        }
    ]
    model["geometry"] = [
        {
            "id": "Body",
            "kind": "primitive",
            "definition": {
                "primitive": "box",
                "size": [10.0, 8.0, 4.0],
                "unit": "mm",
            },
            "materialId": "Dielectric",
        },
        {
            "id": "RadiationTop",
            "kind": "primitive",
            "definition": {
                "primitive": "sheet",
                "size": [10.0, 8.0],
                "unit": "mm",
            },
            "transforms": [
                {
                    "kind": "translate",
                    "vector": [0.0, 0.0, 8.0],
                    "unit": "mm",
                    "basis": "project",
                }
            ],
        },
    ]
    model["excitations"] = [
        {
            "id": "IncidentWave",
            "kind": "plane_wave",
            "propagationDirection": [0.0, 0.0, -1.0],
            "polarization": [1.0, 0.0, 0.0],
            "amplitude": {"value": 1.0, "unit": "V/m"},
            "phase": {"value": 0.0, "unit": "deg"},
        }
    ]
    model["boundaries"] = [
        {
            "id": "OpenTop",
            "kind": "radiation",
            "targetGeometryIds": ["RadiationTop"],
        }
    ]
    if far_field:
        monitor = {
            "id": "FarPattern",
            "kind": "far_field",
            "theta": {
                "kind": "linear",
                "start": 0.0,
                "stop": 180.0,
                "points": 37,
                "unit": "deg",
            },
            "phi": {
                "kind": "linear",
                "start": -180.0,
                "stop": 180.0,
                "points": 73,
                "unit": "deg",
            },
            "frequencies": {
                "kind": "single",
                "value": frequency,
                "unit": "GHz",
            },
            "polarization": "total",
            "quantity": "realized_gain",
            "normalization": "absolute",
        }
        outputs = ["far_field"]
    else:
        monitor = {
            "id": "NearGrid",
            "kind": "near_field",
            "fields": ["E"],
            "components": ["magnitude"],
            "grid": {
                "origin": [-6.0, -5.0, -3.0],
                "spacing": [1.0, 1.0, 1.0],
                "counts": [13, 11, 7],
                "unit": "mm",
            },
            "sampling": {
                "domain": "frequency",
                "frequencies": {
                    "kind": "single",
                    "value": frequency,
                    "unit": "GHz",
                },
            },
            "complexRepresentation": "magnitude_phase",
        }
        outputs = ["near_field_e"]
    model["monitors"] = [monitor]
    model["studies"] = [
        {
            "id": "DrivenStudy",
            "kind": "frequency_domain_em",
            "geometryIds": ["Body", "RadiationTop"],
            "excitationIds": ["IncidentWave"],
            "boundaryIds": ["OpenTop"],
            "monitorIds": [monitor["id"]],
            "frequencies": {
                "kind": "single",
                "value": frequency,
                "unit": "GHz",
            },
            "mesh": {"maxElementSize": {"value": 0.5, "unit": "mm"}},
            "outputs": outputs,
        }
    ]
    return model


def _parameterized_scatterer_shell(
    identifier: str,
    values: Mapping[str, float],
    *,
    include_density: bool,
) -> Dict[str, Any]:
    model = _model_shell(identifier)
    model["parameters"] = [
        {
            "id": "Frequency",
            "dimension": "frequency",
            "value": values["frequency_ghz"],
            "minimum": 0.001,
        },
        {
            "id": "Width",
            "dimension": "length",
            "value": values["cell_width"],
            "minimum": 0.001,
        },
        {
            "id": "Height",
            "dimension": "length",
            "value": values["cell_height"],
            "minimum": 0.001,
        },
        {
            "id": "Thickness",
            "dimension": "length",
            "value": values["substrate_thickness"],
            "minimum": 0.001,
        },
        {
            "id": "Er",
            "dimension": "dimensionless",
            "value": values["substrate_er"],
            "minimum": 1.0,
        },
        {
            "id": "Amplitude",
            "dimension": "electric_field",
            "value": 1.0,
            "minimum": 0.0,
        },
    ]
    material: Dict[str, Any] = {
        "id": "BodyMaterial",
        "name": "Canonical isotropic dielectric",
        "kind": "dielectric",
        "electromagnetic": {
            "relativePermittivity": _scalar(_parameter_ref("Er")),
            "relativePermeability": _scalar(1.0),
            "conductivity": _scalar(0.0, "S/m"),
        },
    }
    if include_density:
        material["density"] = {"value": 2200.0, "unit": "kg/m^3"}
    model["materials"] = [material]
    model["geometry"] = [
        {
            "id": "Body",
            "kind": "primitive",
            "definition": {
                "primitive": "box",
                "size": [
                    _parameter_ref("Width"),
                    _parameter_ref("Height"),
                    _parameter_ref("Thickness"),
                ],
                "unit": "mm",
            },
            "materialId": "BodyMaterial",
        }
    ]
    model["excitations"] = [
        {
            "id": "IncidentWave",
            "kind": "plane_wave",
            "propagationDirection": [0.0, 0.0, -1.0],
            "polarization": [1.0, 0.0, 0.0],
            "amplitude": {"value": _parameter_ref("Amplitude"), "unit": "V/m"},
            "phase": {"value": 0.0, "unit": "deg"},
        }
    ]
    return model


def _comsol_model(values: Mapping[str, float], *, far_field: bool) -> Dict[str, Any]:
    model = _parameterized_scatterer_shell(
        "ComsolCanonicalFarField" if far_field else "ComsolCanonicalNearField",
        values,
        include_density=False,
    )
    model["materials"].insert(
        0,
        {
            "id": "Vacuum",
            "name": "Vacuum background",
            "kind": "vacuum",
        },
    )
    model["geometry"].insert(
        0,
        {
            "id": "Air",
            "kind": "primitive",
            "definition": {
                "primitive": "box",
                "size": [20.0, 20.0, 20.0],
                "unit": "mm",
            },
            "materialId": "Vacuum",
        },
    )
    model["selections"] = [
        {
            "id": "OuterFaces",
            "version": "1.0",
            "entityKind": "face",
            "entityDimension": 2,
            "scope": "computational_domain",
            "selector": {"kind": "all_boundary_faces"},
            "expectedCardinality": 6,
        }
    ]
    model["boundaries"] = [
        {
            "id": "OpenBoundary",
            "kind": "radiation",
            "targetSelectionIds": ["OuterFaces"],
        }
    ]
    frequency_sampling = {
        "kind": "single",
        "value": _parameter_ref("Frequency"),
        "unit": "GHz",
    }
    if far_field:
        monitor = {
            "id": "FarPattern",
            "kind": "far_field",
            "theta": {
                "kind": "linear",
                "start": 0.0,
                "stop": 180.0,
                "points": 37,
                "unit": "deg",
            },
            "phi": {
                "kind": "linear",
                "start": 0.0,
                "stop": 355.0,
                "points": 72,
                "unit": "deg",
            },
            "frequencies": copy.deepcopy(frequency_sampling),
            "polarization": "total",
            "quantity": "electric_field",
            "normalization": "absolute",
        }
        outputs = ["far_field"]
    else:
        monitor = {
            "id": "NearGrid",
            "kind": "near_field",
            "fields": ["E", "H"],
            "components": ["x", "y", "z"],
            "grid": {
                "origin": [-5.0, -5.0, -5.0],
                "spacing": [1.0, 1.0, 1.0],
                "counts": [11, 11, 11],
                "unit": "mm",
            },
            "sampling": {
                "domain": "frequency",
                "frequencies": copy.deepcopy(frequency_sampling),
            },
            "complexRepresentation": "real_imag",
        }
        outputs = ["near_field_e", "near_field_h"]
    model["monitors"] = [monitor]
    model["studies"] = [
        {
            "id": "DrivenStudy",
            "kind": "frequency_domain_em",
            "geometryIds": ["Air", "Body"],
            "excitationIds": ["IncidentWave"],
            "boundaryIds": ["OpenBoundary"],
            "monitorIds": [monitor["id"]],
            "frequencies": copy.deepcopy(frequency_sampling),
            "mesh": {"maxElementSize": {"value": 0.5, "unit": "mm"}},
            "outputs": outputs,
        }
    ]
    return model


def _xfdtd_model(values: Mapping[str, float], *, far_field: bool) -> Dict[str, Any]:
    model = _parameterized_scatterer_shell(
        "XfdtdCanonicalFarField" if far_field else "XfdtdCanonicalNearField",
        values,
        include_density=True,
    )
    model["parameters"] = [
        {key: value for key, value in parameter.items() if key not in {"minimum", "maximum"}}
        for parameter in model["parameters"]
        if parameter["id"] != "Amplitude"
    ]
    model["excitations"][0]["amplitude"] = {"value": 1.0, "unit": "V/m"}
    frequency_sampling = {
        "kind": "single",
        "value": _parameter_ref("Frequency"),
        "unit": "GHz",
    }
    if far_field:
        monitor = {
            "id": "FarPattern",
            "kind": "far_field",
            "theta": {
                "kind": "linear",
                "start": 0.0,
                "stop": 180.0,
                "points": 19,
                "unit": "deg",
            },
            "phi": {
                "kind": "linear",
                "start": 0.0,
                "stop": 350.0,
                "points": 36,
                "unit": "deg",
            },
            "frequencies": copy.deepcopy(frequency_sampling),
            "polarization": "total",
            "quantity": "electric_field",
            "normalization": "absolute",
        }
        outputs = ["far_field"]
    else:
        monitor = {
            "id": "NativePlane",
            "kind": "near_field_native_plane",
            "fields": ["E", "H"],
            "position": [0.0, 0.0, _parameter_ref("Thickness")],
            "normal": [0.0, 0.0, 1.0],
            "unit": "mm",
            "coordinateFrame": "project",
            "samplingGrid": "solver_native",
            "sampling": {
                "domain": "frequency",
                "frequencies": copy.deepcopy(frequency_sampling),
            },
        }
        outputs = ["near_field_e", "near_field_h"]
    model["monitors"] = [monitor]
    model["studies"] = [
        {
            "id": "DrivenStudy",
            "kind": "frequency_domain_em",
            "geometryIds": ["Body"],
            "excitationIds": ["IncidentWave"],
            "boundaryIds": [],
            "monitorIds": [monitor["id"]],
            "frequencies": copy.deepcopy(frequency_sampling),
            "outputs": outputs,
        }
    ]
    return model


_HFSS_PARAMS = MappingProxyType(
    {
        "frequency_ghz": NumericParameter(5.8, 0.001, 1_000_000.0, "GHz"),
        "substrate_er": NumericParameter(2.2, 1.0, 100_000.0, "1"),
        "substrate_loss_tangent": NumericParameter(0.001, 0.0, 1.0, "1"),
    }
)
_PARAMETRIC_SCATTERER_PARAMS = MappingProxyType(
    {
        "frequency_ghz": NumericParameter(5.8, 0.001, 1_000_000.0, "GHz"),
        "cell_width": NumericParameter(10.0, 0.001, 1_000_000.0, "mm"),
        "cell_height": NumericParameter(8.0, 0.001, 1_000_000.0, "mm"),
        "substrate_thickness": NumericParameter(4.0, 0.001, 1_000_000.0, "mm"),
        "substrate_er": NumericParameter(2.2, 1.0, 100_000.0, "1"),
    }
)


def _compiler(
    key: str,
    solver: str,
    profile: str,
    domain: str,
    parameters: Mapping[str, NumericParameter],
    builder: Callable[[Mapping[str, float]], Dict[str, Any]],
    *,
    exact_expected: bool = True,
) -> CanonicalSkillCompiler:
    return CanonicalSkillCompiler(
        skill_key=key,
        compiler_id=f"{key}_v1",
        solver=solver,
        projection_profile=profile,
        output_domain=domain,
        parameters=parameters,
        build=builder,
        exact_project_generation_expected=exact_expected,
    )


_COMPILERS: Dict[str, CanonicalSkillCompiler] = {
    "hfss_canonical_nearfield": _compiler(
        "hfss_canonical_nearfield",
        "hfss",
        "hfss_v242_canonical_source_v1",
        "near_field",
        _HFSS_PARAMS,
        lambda values: _hfss_model(values, far_field=False),
    ),
    "hfss_canonical_farfield": _compiler(
        "hfss_canonical_farfield",
        "hfss",
        "hfss_v242_canonical_source_v1",
        "far_field",
        _HFSS_PARAMS,
        lambda values: _hfss_model(values, far_field=True),
    ),
    "comsol_canonical_nearfield": _compiler(
        "comsol_canonical_nearfield",
        "comsol",
        "comsol_620_canonical_source_v1",
        "near_field",
        _PARAMETRIC_SCATTERER_PARAMS,
        lambda values: _comsol_model(values, far_field=False),
    ),
    "comsol_canonical_farfield": _compiler(
        "comsol_canonical_farfield",
        "comsol",
        "comsol_620_canonical_source_v1",
        "far_field",
        _PARAMETRIC_SCATTERER_PARAMS,
        lambda values: _comsol_model(values, far_field=True),
        exact_expected=False,
    ),
    "remcom_xfdtd_canonical_nearfield": _compiler(
        "remcom_xfdtd_canonical_nearfield",
        "remcom_xfdtd",
        "remcom_xfdtd_7111_balanced_v1",
        "near_field",
        _PARAMETRIC_SCATTERER_PARAMS,
        lambda values: _xfdtd_model(values, far_field=False),
    ),
    "remcom_xfdtd_canonical_farfield": _compiler(
        "remcom_xfdtd_canonical_farfield",
        "remcom_xfdtd",
        "remcom_xfdtd_7111_balanced_v1",
        "far_field",
        _PARAMETRIC_SCATTERER_PARAMS,
        lambda values: _xfdtd_model(values, far_field=True),
    ),
}

CANONICAL_SKILL_COMPILERS: Mapping[str, CanonicalSkillCompiler] = MappingProxyType(
    _COMPILERS
)


def compiler_registry_manifest() -> Dict[str, Any]:
    """Return the immutable public registry without executable callables."""

    return {
        "schema_version": COMPILER_SCHEMA_VERSION,
        "compilers": [
            CANONICAL_SKILL_COMPILERS[key].manifest()
            for key in sorted(CANONICAL_SKILL_COMPILERS)
        ],
    }


def compiler_registry_sha256() -> str:
    _encoded, digest = sha256_jcs(compiler_registry_manifest())
    return digest


def _normalize_params(
    compiler: CanonicalSkillCompiler,
    supplied: Mapping[str, str],
) -> Dict[str, float]:
    unknown = sorted(set(supplied) - set(compiler.parameters))
    if unknown:
        raise CanonicalSkillCompilerError(
            "The registered construction received undeclared parameters.",
            code="undeclared_skill_parameter",
            issues=[
                CanonicalSkillIssue(
                    f"$.params.{key}",
                    "undeclared",
                    f"{key!r} is not declared by {compiler.skill_key!r}",
                )
                for key in unknown
            ],
        )

    normalized: Dict[str, float] = {}
    issues = []
    for key, spec in sorted(compiler.parameters.items()):
        raw = supplied.get(key)
        if raw is None:
            value = spec.default
        elif (
            not isinstance(raw, str)
            or not raw
            or len(raw) > _MAX_PARAM_CHARS
            or _CONTROL_CHARS_RE.search(raw)
        ):
            issues.append(
                CanonicalSkillIssue(
                    f"$.params.{key}", "type", "must be bounded printable numeric text"
                )
            )
            continue
        else:
            try:
                value = float(raw.strip())
            except ValueError:
                value = math.nan
        if not math.isfinite(value):
            issues.append(
                CanonicalSkillIssue(
                    f"$.params.{key}", "finite", "must be a finite number"
                )
            )
        elif value < spec.minimum or value > spec.maximum:
            issues.append(
                CanonicalSkillIssue(
                    f"$.params.{key}",
                    "range",
                    f"must be in [{spec.minimum}, {spec.maximum}] {spec.canonical_unit}",
                )
            )
        else:
            normalized[key] = value
    if issues:
        raise CanonicalSkillCompilerError(
            "The registered construction parameters are invalid.",
            code="invalid_skill_parameter",
            issues=issues,
        )
    return normalized


def compile_registered_skill(
    skill_key: str,
    params: Mapping[str, str],
    *,
    user_instruction: str,
) -> CanonicalSkillCompilation:
    """Compile one exact registered construction without interpreting prose."""

    if not isinstance(skill_key, str) or not _SKILL_KEY_RE.fullmatch(skill_key):
        raise CanonicalSkillCompilerError(
            "skill_key is invalid.", code="invalid_skill_key"
        )
    compiler = CANONICAL_SKILL_COMPILERS.get(skill_key)
    if compiler is None:
        raise CanonicalSkillCompilerError(
            "The registered skill has no canonical construction compiler.",
            code="canonical_skill_compiler_unavailable",
            issues=[
                CanonicalSkillIssue(
                    "$.skill_key",
                    "unsupported",
                    f"no trusted canonical compiler is registered for {skill_key!r}",
                )
            ],
        )
    if not isinstance(params, Mapping) or len(params) > len(compiler.parameters):
        raise CanonicalSkillCompilerError(
            "params must be a bounded object.", code="invalid_skill_parameters"
        )
    for key in params:
        if not isinstance(key, str) or not _PARAM_KEY_RE.fullmatch(key):
            raise CanonicalSkillCompilerError(
                "params contains an invalid key.", code="invalid_skill_parameters"
            )
    if (
        not isinstance(user_instruction, str)
        or len(user_instruction) > _MAX_INSTRUCTION_CHARS
        or _CONTROL_CHARS_RE.search(user_instruction.replace("\n", "").replace("\r", "").replace("\t", ""))
    ):
        raise CanonicalSkillCompilerError(
            "user_instruction must be bounded printable text.",
            code="invalid_user_instruction",
        )

    normalized = _normalize_params(compiler, params)
    model = compiler.build(normalized)
    # The builder output is copied before publication so a caller cannot mutate
    # registry-owned defaults or reuse one compilation as hidden state.
    model = copy.deepcopy(model)
    _encoded, _digest = sha256_jcs(model)
    return CanonicalSkillCompilation(
        skill_key=compiler.skill_key,
        compiler_id=compiler.compiler_id,
        solver=compiler.solver,
        projection_profile=compiler.projection_profile,
        compiler_manifest_sha256=compiler.manifest_sha256,
        instruction_sha256=hashlib.sha256(user_instruction.encode("utf-8")).hexdigest(),
        normalized_params=MappingProxyType(dict(normalized)),
        model=MappingProxyType(model),
    )


__all__ = [
    "CANONICAL_SKILL_COMPILERS",
    "COMPILER_SCHEMA_VERSION",
    "CanonicalSkillCompilation",
    "CanonicalSkillCompiler",
    "CanonicalSkillCompilerError",
    "CanonicalSkillIssue",
    "compile_registered_skill",
    "compiler_registry_manifest",
    "compiler_registry_sha256",
]
