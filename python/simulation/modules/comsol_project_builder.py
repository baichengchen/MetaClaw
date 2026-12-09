"""Deterministic, no-launch COMSOL 6.2 project generation.

This module lowers one deliberately small, typed canonical contract to a
COMSOL 6.2 Model Java source file.  Rendering and writing the source are inert:
the generated class creates geometry and saves a *new* MPH only when an
operator separately compiles and executes it with COMSOL.

The supported geometry surface is explicit and fail-closed:

* primitives: 3D block, sphere, and cylinder;
* Boolean operations: union, subtraction, and intersection;
* ordered transforms: translation, axis-angle rotation, and scaling;
* versioned face selections lowered to COMSOL named selections only for the
  exact ``all_boundary_faces`` semantics documented by the COMSOL 6.2 Model
  API, with generated runtime dimension/cardinality/ownership checks;
* isotropic dielectric material properties bound through geometry-generated
  domain selections;
* a deliberately narrow COMSOL RF surface: one vacuum plane wave in scattered-
  field formulation, PEC/radiation/PML conditions, a far-field domain, an
  unbuilt free-tetrahedral mesh, and an unexecuted frequency-domain study; and
* exact, hash-bound near- and far-field *request contracts*.  Those request
  contracts are not silently lowered to COMSOL result exports: the required
  regular-grid and angular exporters are still blocked pending version-matched
  runtime and result-semantic evidence.

COMSOL's complete geometry and physics catalogs are intentionally not treated
as portable semantics.  Unknown keys, kinds, tensors, transform conventions,
and study types are rejected before Java is emitted.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from metaclaw_core.yaml_io import dumps as yaml_dumps
from metaclaw_core.canonical_yaml import canonical_data_sha256
from metaclaw_core.source_literal import java_string_literal


COMSOL_PROJECT_SCHEMA_VERSION = "metaclaw.comsol.project/1"
COMSOL_PROJECT_BINDING = "metaclaw.comsol-project-binding/2"
COMSOL_DATA_ENCODING = "metaclaw.comsol-owned-yaml/2"
LEGACY_PROJECT_BINDING = "legacy-json-v1"
COMSOL_PROJECT_TARGET_VERSION = "6.2.0.290"
MAX_COMSOL_PROJECT_BYTES = 2 * 1024 * 1024
MAX_COMSOL_PROJECT_PARAMETERS = 256
MAX_COMSOL_PROJECT_GEOMETRY_NODES = 512
MAX_COMSOL_PROJECT_SELECTIONS = 1024
MAX_COMSOL_PROJECT_MATERIALS = 256
MAX_COMSOL_PROJECT_BOUNDARIES = 64
MAX_COMSOL_PROJECT_MONITORS = 32
MAX_COMSOL_NEAR_FIELD_SAMPLES = 1_000_000
MAX_COMSOL_FAR_FIELD_SAMPLES = 250_000

_TAG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_ARTIFACT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_JAVA_RESERVED = frozenset(
    {
        "abstract",
        "assert",
        "boolean",
        "break",
        "byte",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extends",
        "false",
        "final",
        "finally",
        "float",
        "for",
        "goto",
        "if",
        "implements",
        "import",
        "instanceof",
        "int",
        "interface",
        "long",
        "native",
        "new",
        "null",
        "package",
        "private",
        "protected",
        "public",
        "return",
        "short",
        "static",
        "strictfp",
        "super",
        "switch",
        "synchronized",
        "this",
        "throw",
        "throws",
        "transient",
        "true",
        "try",
        "void",
        "volatile",
        "while",
    }
)
_LENGTH_UNITS = frozenset({"m", "cm", "mm", "um", "nm", "in", "ft"})
_PARAMETER_ROLES = frozenset({"geometry", "material", "simulation"})
_PRIMITIVE_KINDS = frozenset({"block", "sphere", "cylinder"})
_BOOLEAN_KINDS = frozenset({"union", "subtract", "intersect"})
_TRANSFORM_KINDS = frozenset({"translate", "rotate", "scale"})
_NODE_KINDS = _PRIMITIVE_KINDS | _BOOLEAN_KINDS | _TRANSFORM_KINDS
_RESERVED_PREFIX = "metaclaw_"
_AUTOMATIC_EMW_FEATURE_TAGS = frozenset({"wee1", "pec1", "init1"})
_RF_BOUNDARY_KINDS = frozenset({"pec", "radiation", "pml"})
_RF_MONITOR_KINDS = frozenset({"near_field_cartesian", "far_field_angular"})
_FACE_SELECTION_SCOPES = frozenset({"geometry", "computational_domain"})

# These hashes bind the API surface to read-only evidence inspected from the
# locally installed COMSOL 6.2 Application Library.  The saved examples are
# structural/API evidence only; their older patch builds are explicitly not
# accepted as runtime or scientific verification for the 6.2.0.290 target.
COMSOL_RF_API_EVIDENCE = {
    "programming_reference_manual": {
        "version": "6.2",
        "sha256": "0185286a0839107440feb9d8ce5bf4e8a17991025db40cd4105fcb5cd489417d",
        "supports": [
            "component named Explicit and Union selections",
            "entitydim=2 selection construction",
            "finalized-geometry exterior-face selection",
            "selection dim() and entities(2) readback",
        ],
    },
    "rf_module_users_guide_pdf": {
        "version": "6.2",
        "sha256": "f7ff700dbc7dde0398bc0e64cbe0fc7eb3cf5efdd7ff64a38f5b29c9e861d9ed",
        "supports": [
            "scattered-field formulation",
            "far-field direction convention",
            "Efarx/Efary/Efarz function semantics",
        ],
    },
    "rcs_sphere_mph": {
        "saved_version": "6.2.0.260",
        "sha256": "bf5fd737898558476dc044afe675536e1c43c612c63e4f0d523501833fcee7ae",
        "supports": [
            "ElectromagneticWaves",
            "BackgroundField/SolveFor=scatteredField",
            "Scattering",
            "PerfectElectricConductor",
            "PML",
            "FarFieldDomain/FarFieldCalculation",
            "FreeTet",
            "Frequency",
        ],
    },
}


@dataclass(frozen=True)
class ComsolProjectContract:
    """A validated canonical project plus its immutable SHA-256 binding."""

    canonical_payload: Mapping[str, Any]
    canonical_yaml: Optional[str]
    legacy_canonical_json: Optional[str]
    binding_format: str
    payload_sha256: str
    output_ids: Tuple[str, ...]
    selection_tags: Mapping[str, str]
    face_selection_tags: Mapping[str, str]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
            "target_comsol_version": COMSOL_PROJECT_TARGET_VERSION,
            "payload_sha256": self.payload_sha256,
            "canonical_payload": copy.deepcopy(dict(self.canonical_payload)),
            "output_ids": list(self.output_ids),
            "selection_tags": dict(self.selection_tags),
            "face_selection_tags": dict(self.face_selection_tags),
        }


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{path} keys must be strings")
    return value


def _array(value: Any, path: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be an array")
    return value


def _keys(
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
    if missing:
        raise ValueError(f"{path} is missing required keys: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{path} contains unsupported keys: {', '.join(unknown)}")


def _text(value: Any, path: str, *, maximum: int = 512) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > maximum:
        raise ValueError(f"{path} must contain 1 to {maximum} characters")
    if any(ord(character) < 32 for character in normalized):
        raise ValueError(f"{path} cannot contain control characters")
    return normalized


def _tag(value: Any, path: str, *, reserve_internal: bool = True) -> str:
    tag = _text(value, path, maximum=63)
    if not _TAG_RE.fullmatch(tag):
        raise ValueError(f"{path} must be a valid COMSOL tag")
    if reserve_internal and tag.casefold().startswith(_RESERVED_PREFIX):
        raise ValueError(f"{path} uses the reserved {_RESERVED_PREFIX!r} prefix")
    return tag


def _expression(value: Any, path: str) -> str:
    return _text(value, path, maximum=1024)


def _expression_vector(value: Any, path: str, *, length: int = 3) -> List[str]:
    items = _array(value, path)
    if len(items) != length:
        raise ValueError(f"{path} must contain exactly {length} expressions")
    return [_expression(item, f"{path}[{index}]") for index, item in enumerate(items)]


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be a JSON boolean")
    return value


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite JSON number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{path} must be a finite JSON number")
    # JSON and COMSOL do not need a distinct negative-zero coordinate.  Folding
    # it also makes the hash contract independent of Python's -0.0 rendering.
    return 0.0 if normalized == 0.0 else normalized


def _positive_integer(value: Any, path: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    if value < 1 or value > maximum:
        raise ValueError(f"{path} must be between 1 and {maximum}")
    return value


def _number_vector(value: Any, path: str, *, length: int = 3) -> List[float]:
    items = _array(value, path)
    if len(items) != length:
        raise ValueError(f"{path} must contain exactly {length} numbers")
    return [
        _finite_number(item, f"{path}[{index}]") for index, item in enumerate(items)
    ]


def _unit_vector(value: Any, path: str) -> List[float]:
    vector = _number_vector(value, path)
    magnitude = math.sqrt(sum(component * component for component in vector))
    if abs(magnitude - 1.0) > 1e-9:
        raise ValueError(f"{path} must be a unit vector within 1e-9")
    return vector


def _safe_csv_name(value: Any, path: str) -> str:
    name = _text(value, path, maximum=128)
    if not _ARTIFACT_RE.fullmatch(name) or Path(name).name != name:
        raise ValueError(f"{path} must be a safe artifact filename")
    if Path(name).suffix.lower() != ".csv":
        raise ValueError(f"{path} must end in .csv")
    return name


def _range_count(
    value: Any,
    path: str,
    *,
    minimum: float,
    maximum: float,
) -> Tuple[Dict[str, float], int]:
    item = _object(value, path)
    _keys(item, path, required=("start", "stop", "step"))
    start = _finite_number(item["start"], f"{path}.start")
    stop = _finite_number(item["stop"], f"{path}.stop")
    step = _finite_number(item["step"], f"{path}.step")
    if start < minimum or stop > maximum or stop < start:
        raise ValueError(f"{path} must satisfy {minimum} <= start <= stop <= {maximum}")
    if step <= 0.0:
        raise ValueError(f"{path}.step must be positive")
    intervals = (stop - start) / step
    nearest = round(intervals)
    if abs(intervals - nearest) > 1e-9 * max(1.0, abs(intervals)):
        raise ValueError(f"{path}.step must land exactly on stop")
    return {"start": start, "stop": stop, "step": step}, int(nearest) + 1


def _safe_output_directory(value: Path | str) -> Path:
    if isinstance(value, bool) or not isinstance(value, (str, os.PathLike)):
        raise ValueError("output_directory must be a path string")
    text = str(value)
    if not text or any(ord(character) < 32 for character in text):
        raise ValueError("output_directory must be non-empty and contain no controls")
    return Path(text).expanduser().resolve(strict=False)


def _canonical_document(payload: Mapping[str, Any], binding_format: str) -> str:
    if binding_format == LEGACY_PROJECT_BINDING:
        from .comsol_legacy import canonical_project
        encoded = canonical_project(payload)
    elif binding_format == COMSOL_PROJECT_BINDING:
        encoded = yaml_dumps(dict(payload), sort_keys=True)
    else:
        raise ValueError('Unknown COMSOL project binding format')
    if len(encoded.encode("utf-8")) > MAX_COMSOL_PROJECT_BYTES:
        raise ValueError(
            f"canonical project exceeds {MAX_COMSOL_PROJECT_BYTES} encoded bytes"
        )
    return encoded


def _normalize_parameter(raw: Any, index: int) -> Dict[str, str]:
    path = f"parameters[{index}]"
    parameter = _object(raw, path)
    _keys(
        parameter,
        path,
        required=("name", "expression", "role"),
        optional=("description",),
    )
    name = _tag(parameter["name"], f"{path}.name")
    role = _text(parameter["role"], f"{path}.role", maximum=32)
    if role not in _PARAMETER_ROLES:
        raise ValueError(
            f"{path}.role must be one of: {', '.join(sorted(_PARAMETER_ROLES))}"
        )
    return {
        "name": name,
        "expression": _expression(parameter["expression"], f"{path}.expression"),
        "description": _text(
            parameter.get("description", f"MetaClaw {role} parameter {name}"),
            f"{path}.description",
            maximum=256,
        ),
        "role": role,
    }


def _normalize_node(raw: Any, index: int) -> Dict[str, Any]:
    path = f"geometry.nodes[{index}]"
    node = _object(raw, path)
    if "kind" not in node:
        raise ValueError(f"{path} is missing required keys: kind")
    kind = _text(node["kind"], f"{path}.kind", maximum=32)
    if kind not in _NODE_KINDS:
        raise ValueError(
            f"{path}.kind {kind!r} is unsupported; supported kinds are "
            + ", ".join(sorted(_NODE_KINDS))
        )
    common = {"id", "kind", "label"}
    specific: Dict[str, Set[str]] = {
        "block": {"size", "position", "base"},
        "sphere": {"radius", "position"},
        "cylinder": {"radius", "height", "position", "axis"},
        "union": {"inputs", "keep_interior_boundaries"},
        "subtract": {"base", "tools", "keep_interior_boundaries"},
        "intersect": {"inputs", "keep_interior_boundaries"},
        "translate": {"input", "vector"},
        "rotate": {"input", "axis", "angle", "center"},
        "scale": {"input", "factors", "center"},
    }
    required_by_kind: Dict[str, Set[str]] = {
        "block": {"size"},
        "sphere": {"radius"},
        "cylinder": {"radius", "height"},
        "union": {"inputs"},
        "subtract": {"base", "tools"},
        "intersect": {"inputs"},
        "translate": {"input", "vector"},
        "rotate": {"input", "axis", "angle"},
        "scale": {"input", "factors"},
    }
    _keys(
        node,
        path,
        required={"id", "kind"} | required_by_kind[kind],
        optional=(common | specific[kind]) - ({"id", "kind"} | required_by_kind[kind]),
    )
    node_id = _tag(node["id"], f"{path}.id")
    normalized: Dict[str, Any] = {
        "id": node_id,
        "kind": kind,
        "label": _text(node.get("label", node_id), f"{path}.label", maximum=128),
    }
    if kind == "block":
        normalized["size"] = _expression_vector(node["size"], f"{path}.size")
        normalized["position"] = _expression_vector(
            node.get("position", ["0", "0", "0"]), f"{path}.position"
        )
        base = _text(node.get("base", "corner"), f"{path}.base", maximum=16)
        if base not in {"corner", "center"}:
            raise ValueError(f"{path}.base must be 'corner' or 'center'")
        normalized["base"] = base
    elif kind == "sphere":
        normalized["radius"] = _expression(node["radius"], f"{path}.radius")
        normalized["position"] = _expression_vector(
            node.get("position", ["0", "0", "0"]), f"{path}.position"
        )
    elif kind == "cylinder":
        normalized["radius"] = _expression(node["radius"], f"{path}.radius")
        normalized["height"] = _expression(node["height"], f"{path}.height")
        normalized["position"] = _expression_vector(
            node.get("position", ["0", "0", "0"]), f"{path}.position"
        )
        normalized["axis"] = _expression_vector(
            node.get("axis", ["0", "0", "1"]), f"{path}.axis"
        )
    elif kind in {"union", "intersect"}:
        inputs = _array(node["inputs"], f"{path}.inputs")
        if len(inputs) < 2:
            raise ValueError(f"{path}.inputs must contain at least two node ids")
        normalized["inputs"] = [
            _tag(item, f"{path}.inputs[{item_index}]")
            for item_index, item in enumerate(inputs)
        ]
        normalized["keep_interior_boundaries"] = _boolean(
            node.get("keep_interior_boundaries", False),
            f"{path}.keep_interior_boundaries",
        )
    elif kind == "subtract":
        normalized["base"] = _tag(node["base"], f"{path}.base")
        tools = _array(node["tools"], f"{path}.tools")
        if not tools:
            raise ValueError(f"{path}.tools must contain at least one node id")
        normalized["tools"] = [
            _tag(item, f"{path}.tools[{item_index}]")
            for item_index, item in enumerate(tools)
        ]
        normalized["keep_interior_boundaries"] = _boolean(
            node.get("keep_interior_boundaries", False),
            f"{path}.keep_interior_boundaries",
        )
    elif kind == "translate":
        normalized["input"] = _tag(node["input"], f"{path}.input")
        normalized["vector"] = _expression_vector(node["vector"], f"{path}.vector")
    elif kind == "rotate":
        normalized["input"] = _tag(node["input"], f"{path}.input")
        normalized["axis"] = _expression_vector(node["axis"], f"{path}.axis")
        normalized["angle"] = _expression(node["angle"], f"{path}.angle")
        normalized["center"] = _expression_vector(
            node.get("center", ["0", "0", "0"]), f"{path}.center"
        )
    elif kind == "scale":
        normalized["input"] = _tag(node["input"], f"{path}.input")
        raw_factors = node["factors"]
        if isinstance(raw_factors, str):
            normalized["factors"] = [_expression(raw_factors, f"{path}.factors")] * 3
        else:
            normalized["factors"] = _expression_vector(raw_factors, f"{path}.factors")
        normalized["center"] = _expression_vector(
            node.get("center", ["0", "0", "0"]), f"{path}.center"
        )
    return normalized


def _node_inputs(node: Mapping[str, Any]) -> List[str]:
    kind = node["kind"]
    if kind in {"union", "intersect"}:
        return list(node["inputs"])
    if kind == "subtract":
        return [node["base"], *node["tools"]]
    if kind in _TRANSFORM_KINDS:
        return [node["input"]]
    return []


def _normalize_face_selection(
    raw: Any,
    index: int,
    *,
    output_ids: Set[str],
) -> Dict[str, Any]:
    """Normalize the evidence-bound COMSOL face-selection subset.

    Selection versioning remains at the canonical projector boundary.  This
    lower-level builder accepts only the one selector whose construction and
    readback calls are documented in the pinned COMSOL 6.2 Programming
    Reference Manual: every boundary face of either explicit owner outputs or
    the exterior of the finalized computational geometry.
    """

    path = f"geometry.selections[{index}]"
    selection = _object(raw, path)
    _keys(
        selection,
        path,
        required=(
            "id",
            "kind",
            "scope",
            "entity_dimension",
            "expected_cardinality",
        ),
        optional=("label", "owner_outputs"),
    )
    selection_id = _tag(selection["id"], f"{path}.id")
    kind = _text(selection["kind"], f"{path}.kind", maximum=64)
    if kind != "all_boundary_faces":
        raise ValueError(
            f"{path}.kind must be 'all_boundary_faces'; coordinate and normal "
            "predicates require separately verified COMSOL 6.2 semantics"
        )
    scope = _text(selection["scope"], f"{path}.scope", maximum=32)
    if scope not in _FACE_SELECTION_SCOPES:
        raise ValueError(
            f"{path}.scope must be one of: "
            + ", ".join(sorted(_FACE_SELECTION_SCOPES))
        )
    entity_dimension = selection["entity_dimension"]
    if isinstance(entity_dimension, bool) or entity_dimension != 2:
        raise ValueError(f"{path}.entity_dimension must be exactly 2")
    expected_cardinality = _positive_integer(
        selection["expected_cardinality"],
        f"{path}.expected_cardinality",
        maximum=1_000_000,
    )

    raw_owners = selection.get("owner_outputs")
    owner_outputs: List[str] = []
    if scope == "geometry":
        if raw_owners is None:
            raise ValueError(
                f"{path}.owner_outputs is required for a geometry-scoped selection"
            )
        owners = _array(raw_owners, f"{path}.owner_outputs")
        if not owners:
            raise ValueError(f"{path}.owner_outputs must be nonempty")
        owner_outputs = [
            _tag(owner, f"{path}.owner_outputs[{owner_index}]")
            for owner_index, owner in enumerate(owners)
        ]
        if len(owner_outputs) != len(set(owner_outputs)):
            raise ValueError(f"{path}.owner_outputs cannot contain duplicates")
        unknown = sorted(set(owner_outputs) - output_ids)
        if unknown:
            raise ValueError(
                f"{path}.owner_outputs must reference terminal geometry outputs; "
                f"unknown/nonterminal values: {unknown!r}"
            )
    elif raw_owners is not None:
        raise ValueError(
            f"{path}.owner_outputs must be omitted for a computational-domain selection"
        )

    membership_outputs = owner_outputs if scope == "geometry" else sorted(output_ids)
    return {
        "id": selection_id,
        "selection_tag": selection_id,
        "label": _text(
            selection.get("label", selection_id), f"{path}.label", maximum=128
        ),
        "kind": kind,
        "scope": scope,
        "entity_dimension": 2,
        "expected_cardinality": expected_cardinality,
        "owner_outputs": owner_outputs,
        "owner_selection_tags": [
            f"geom1_{owner}_bnd" for owner in membership_outputs
        ],
        "require_owner_coverage": scope == "geometry",
        "construction": (
            "union_of_generated_owner_boundaries"
            if scope == "geometry"
            else "finalized_geometry_exterior_boundaries"
        ),
    }


def _normalize_material(raw: Any, index: int) -> Dict[str, str]:
    path = f"materials[{index}]"
    material = _object(raw, path)
    _keys(
        material,
        path,
        required=("id", "selection", "relative_permittivity"),
        optional=(
            "label",
            "relative_permeability",
            "electric_conductivity",
        ),
    )
    material_id = _tag(material["id"], f"{path}.id")
    return {
        "id": material_id,
        "label": _text(
            material.get("label", material_id), f"{path}.label", maximum=128
        ),
        "selection": _tag(material["selection"], f"{path}.selection"),
        "relative_permittivity": _expression(
            material["relative_permittivity"], f"{path}.relative_permittivity"
        ),
        "relative_permeability": _expression(
            material.get("relative_permeability", "1"),
            f"{path}.relative_permeability",
        ),
        "electric_conductivity": _expression(
            material.get("electric_conductivity", "0[S/m]"),
            f"{path}.electric_conductivity",
        ),
    }


def _normalize_plane_wave(
    raw: Any,
    *,
    materials_by_id: Mapping[str, Mapping[str, str]],
) -> Dict[str, Any]:
    path = "rf.source"
    source = _object(raw, path)
    _keys(
        source,
        path,
        required=(
            "id",
            "kind",
            "amplitude_expression",
            "propagation_direction",
            "polarization_direction",
            "background_material",
        ),
        optional=("label", "phase_origin"),
    )
    kind = _text(source["kind"], f"{path}.kind", maximum=32)
    if kind != "plane_wave":
        raise ValueError(
            "rf.source.kind must be 'plane_wave'; COMSOL port and arbitrary "
            "background-field lowerings are not certified by this builder"
        )
    propagation = _unit_vector(
        source["propagation_direction"], f"{path}.propagation_direction"
    )
    polarization = _unit_vector(
        source["polarization_direction"], f"{path}.polarization_direction"
    )
    dot = sum(propagation[index] * polarization[index] for index in range(3))
    if abs(dot) > 1e-9:
        raise ValueError(
            "rf.source.polarization_direction must be orthogonal to "
            "rf.source.propagation_direction within 1e-9"
        )
    background_material = _tag(
        source["background_material"], f"{path}.background_material"
    )
    material = materials_by_id.get(background_material)
    if material is None:
        raise ValueError(
            "rf.source.background_material must reference a declared material"
        )
    # The emitted phase uses emw.k0, so this exact plane-wave lowering is valid
    # only in a vacuum background.  Parameterized or lossy backgrounds need a
    # separately derived and verified wave-number expression.
    if (
        material["relative_permittivity"] != "1"
        or material["relative_permeability"] != "1"
        or material["electric_conductivity"] != "0[S/m]"
    ):
        raise ValueError(
            "rf.source.background_material must be exact vacuum "
            "(relative_permittivity='1', relative_permeability='1', "
            "electric_conductivity='0[S/m]')"
        )
    source_id = _tag(source["id"], f"{path}.id")
    return {
        "id": source_id,
        "kind": "plane_wave",
        "label": _text(source.get("label", source_id), f"{path}.label", maximum=128),
        "amplitude_expression": _expression(
            source["amplitude_expression"], f"{path}.amplitude_expression"
        ),
        "propagation_direction": propagation,
        "polarization_direction": polarization,
        "phase_origin": _number_vector(
            source.get("phase_origin", [0.0, 0.0, 0.0]),
            f"{path}.phase_origin",
        ),
        "background_material": background_material,
        "formulation": "scattered_field",
        "background_wave_type": "user_defined",
        "time_convention": "exp(+j*omega*t)",
    }


def _normalize_rf_boundary(
    raw: Any,
    index: int,
    *,
    output_ids: Set[str],
    face_selection_tags: Mapping[str, str],
) -> Dict[str, Any]:
    path = f"rf.boundaries[{index}]"
    boundary = _object(raw, path)
    if "kind" not in boundary:
        raise ValueError(f"{path} is missing required keys: kind")
    kind = _text(boundary["kind"], f"{path}.kind", maximum=32)
    if kind not in _RF_BOUNDARY_KINDS:
        raise ValueError(
            f"{path}.kind is unsupported; supported kinds are "
            + ", ".join(sorted(_RF_BOUNDARY_KINDS))
        )
    required = {"id", "kind", "selection"}
    optional = {"label"}
    if kind == "radiation":
        required |= {"wave_type", "order"}
    elif kind == "pml":
        required |= {"scaling"}
    _keys(boundary, path, required=required, optional=optional)
    boundary_id = _tag(boundary["id"], f"{path}.id")
    selection = _tag(boundary["selection"], f"{path}.selection")
    if kind == "pml":
        if selection not in output_ids:
            raise ValueError(
                f"{path}.selection must reference a terminal geometry output; "
                "a face selection cannot define a volumetric PML domain"
            )
        selection_tag = f"geom1_{selection}_dom"
        selection_source = "terminal_geometry_domain"
    elif selection in face_selection_tags:
        selection_tag = face_selection_tags[selection]
        selection_source = "named_face_selection"
    elif selection in output_ids:
        # Backward-compatible builder-only form. Canonical projection never
        # uses this shortcut because it cannot carry explicit topology intent.
        selection_tag = f"geom1_{selection}_bnd"
        selection_source = "legacy_generated_geometry_boundary"
    else:
        raise ValueError(
            f"{path}.selection must reference a declared named face selection "
            "or terminal geometry output"
        )
    normalized: Dict[str, Any] = {
        "id": boundary_id,
        "kind": kind,
        "label": _text(
            boundary.get("label", boundary_id), f"{path}.label", maximum=128
        ),
        "selection": selection,
        "entity_dimension": "domain" if kind == "pml" else "boundary",
        "selection_tag": selection_tag,
        "selection_source": selection_source,
    }
    if kind == "pec":
        if boundary_id != "pec1":
            raise ValueError(
                f"{path}.id must be 'pec1' because COMSOL creates that default "
                "EMW PEC feature automatically"
            )
    elif kind == "radiation":
        if boundary_id in _AUTOMATIC_EMW_FEATURE_TAGS:
            raise ValueError(f"{path}.id collides with an automatic EMW feature tag")
        wave_type = _text(boundary["wave_type"], f"{path}.wave_type", maximum=32)
        order = _text(boundary["order"], f"{path}.order", maximum=32)
        if wave_type != "plane_wave" or order != "first":
            raise ValueError(
                f"{path} supports only wave_type='plane_wave' and order='first'"
            )
        normalized.update(
            {
                "wave_type": "plane_wave",
                "order": "first",
                "comsol_feature_type": "Scattering",
                "comsol_wave_type": "PlaneWave",
                "comsol_order": "FirstOrder",
            }
        )
    else:
        scaling = _text(boundary["scaling"], f"{path}.scaling", maximum=32)
        scaling_map = {
            "cartesian": "Cartesian",
            "cylindrical": "Cylindrical",
            "spherical": "Spherical",
        }
        if scaling not in scaling_map:
            raise ValueError(
                f"{path}.scaling must be one of: " + ", ".join(sorted(scaling_map))
            )
        normalized.update(
            {"scaling": scaling, "comsol_scaling_type": scaling_map[scaling]}
        )
    return normalized


def _normalize_rf_mesh(raw: Any) -> Dict[str, Any]:
    path = "rf.mesh"
    mesh = _object(raw, path)
    _keys(
        mesh,
        path,
        required=(
            "tag",
            "kind",
            "maximum_element_size",
            "minimum_element_size",
            "run",
        ),
        optional=("label",),
    )
    tag = _tag(mesh["tag"], f"{path}.tag")
    if tag != "mesh1":
        raise ValueError("rf.mesh.tag must be 'mesh1' for this exact lowering")
    kind = _text(mesh["kind"], f"{path}.kind", maximum=32)
    if kind != "free_tetrahedral":
        raise ValueError("rf.mesh.kind must be 'free_tetrahedral'")
    if _boolean(mesh["run"], f"{path}.run"):
        raise ValueError("rf.mesh.run must be false for no-launch project generation")
    return {
        "tag": tag,
        "kind": kind,
        "label": _text(
            mesh.get("label", "RF Free Tetrahedral Mesh"),
            f"{path}.label",
            maximum=128,
        ),
        "feature_tag": "ftet1",
        "maximum_element_size": _expression(
            mesh["maximum_element_size"], f"{path}.maximum_element_size"
        ),
        "minimum_element_size": _expression(
            mesh["minimum_element_size"], f"{path}.minimum_element_size"
        ),
        "run": False,
        "build_state": "not_attempted",
    }


def _normalize_rf_monitor(raw: Any, index: int) -> Dict[str, Any]:
    path = f"rf.monitors[{index}]"
    monitor = _object(raw, path)
    if "kind" not in monitor:
        raise ValueError(f"{path} is missing required keys: kind")
    kind = _text(monitor["kind"], f"{path}.kind", maximum=32)
    if kind not in _RF_MONITOR_KINDS:
        raise ValueError(
            f"{path}.kind is unsupported; supported kinds are "
            + ", ".join(sorted(_RF_MONITOR_KINDS))
        )
    if kind == "near_field_cartesian":
        _keys(
            monitor,
            path,
            required=(
                "id",
                "kind",
                "origin",
                "spacing",
                "counts",
                "quantities",
                "coordinate_system",
                "complex_representation",
                "outside_domain",
                "artifact_name",
            ),
            optional=("label",),
        )
        origin = _number_vector(monitor["origin"], f"{path}.origin")
        spacing = _number_vector(monitor["spacing"], f"{path}.spacing")
        if any(value <= 0.0 for value in spacing):
            raise ValueError(f"{path}.spacing components must be positive")
        raw_counts = _array(monitor["counts"], f"{path}.counts")
        if len(raw_counts) != 3:
            raise ValueError(f"{path}.counts must contain exactly 3 integers")
        counts = [
            _positive_integer(value, f"{path}.counts[{axis}]", maximum=100_000)
            for axis, value in enumerate(raw_counts)
        ]
        sample_count = counts[0] * counts[1] * counts[2]
        if sample_count > MAX_COMSOL_NEAR_FIELD_SAMPLES:
            raise ValueError(
                f"{path} requests {sample_count} samples; maximum is "
                f"{MAX_COMSOL_NEAR_FIELD_SAMPLES}"
            )
        raw_quantities = _array(monitor["quantities"], f"{path}.quantities")
        quantities = [
            _text(value, f"{path}.quantities[{item_index}]", maximum=32)
            for item_index, value in enumerate(raw_quantities)
        ]
        allowed_quantities = {"electric_field", "magnetic_field"}
        if (
            not quantities
            or len(quantities) != len(set(quantities))
            or not set(quantities).issubset(allowed_quantities)
        ):
            raise ValueError(
                f"{path}.quantities must be a nonempty unique subset of "
                "electric_field, magnetic_field"
            )
        fixed_values = {
            "coordinate_system": "global_cartesian",
            "complex_representation": "real_imag_columns",
            "outside_domain": "error",
        }
        for key, expected in fixed_values.items():
            actual = _text(monitor[key], f"{path}.{key}", maximum=64)
            if actual != expected:
                raise ValueError(f"{path}.{key} must be {expected!r}")
        normalized = {
            "id": _tag(monitor["id"], f"{path}.id"),
            "kind": kind,
            "label": _text(
                monitor.get("label", monitor["id"]),
                f"{path}.label",
                maximum=128,
            ),
            "origin": origin,
            "spacing": spacing,
            "counts": counts,
            "sample_count": sample_count,
            "spatial_sample_count": sample_count,
            "quantities": sorted(quantities),
            **fixed_values,
            "artifact_name": _safe_csv_name(
                monitor["artifact_name"], f"{path}.artifact_name"
            ),
            "columns": [
                "x",
                "y",
                "z",
                *(
                    ["Ex_re", "Ex_im", "Ey_re", "Ey_im", "Ez_re", "Ez_im"]
                    if "electric_field" in quantities
                    else []
                ),
                *(
                    ["Hx_re", "Hx_im", "Hy_re", "Hy_im", "Hz_re", "Hz_im"]
                    if "magnetic_field" in quantities
                    else []
                ),
            ],
            "comsol_expressions": {
                "electric_field": ["emw.Ex", "emw.Ey", "emw.Ez"],
                "magnetic_field": ["emw.Hx", "emw.Hy", "emw.Hz"],
            },
            "quantity_units": {
                "electric_field": "V/m",
                "magnetic_field": "A/m",
            },
            "field_definition": "total_complex_phasor",
            "time_convention": "exp(+j*omega*t)",
            "export_lowering_state": "blocked_unverified_regular_grid_exporter",
        }
        return normalized

    _keys(
        monitor,
        path,
        required=(
            "id",
            "kind",
            "theta_deg",
            "phi_deg",
            "quantity",
            "normalization",
            "coordinate_system",
            "complex_representation",
            "artifact_name",
        ),
        optional=("label",),
    )
    theta, theta_count = _range_count(
        monitor["theta_deg"], f"{path}.theta_deg", minimum=0.0, maximum=180.0
    )
    phi, phi_count = _range_count(
        monitor["phi_deg"], f"{path}.phi_deg", minimum=0.0, maximum=360.0
    )
    if phi["stop"] >= 360.0:
        raise ValueError(
            f"{path}.phi_deg.stop must be less than 360 to avoid duplicating 0 degrees"
        )
    sample_count = theta_count * phi_count
    if sample_count > MAX_COMSOL_FAR_FIELD_SAMPLES:
        raise ValueError(
            f"{path} requests {sample_count} angular samples; maximum is "
            f"{MAX_COMSOL_FAR_FIELD_SAMPLES}"
        )
    fixed_values = {
        "quantity": "electric_field_complex",
        "normalization": "none",
        "coordinate_system": "global_spherical_theta_from_positive_z",
        "complex_representation": "real_imag_columns",
    }
    for key, expected in fixed_values.items():
        actual = _text(monitor[key], f"{path}.{key}", maximum=64)
        if actual != expected:
            raise ValueError(f"{path}.{key} must be {expected!r}")
    return {
        "id": _tag(monitor["id"], f"{path}.id"),
        "kind": kind,
        "label": _text(
            monitor.get("label", monitor["id"]), f"{path}.label", maximum=128
        ),
        "theta_deg": theta,
        "phi_deg": phi,
        "sample_count": sample_count,
        "angular_sample_count": sample_count,
        **fixed_values,
        "angle_unit": "deg",
        "theta_definition": "angle_from_positive_z",
        "phi_definition": "angle_from_positive_x_toward_positive_y",
        "artifact_name": _safe_csv_name(
            monitor["artifact_name"], f"{path}.artifact_name"
        ),
        "direction_mapping": [
            "sin(theta_deg*pi/180)*cos(phi_deg*pi/180)",
            "sin(theta_deg*pi/180)*sin(phi_deg*pi/180)",
            "cos(theta_deg*pi/180)",
        ],
        "comsol_expressions": [
            "emw.Efarx(sin(theta_deg*pi/180)*cos(phi_deg*pi/180),sin(theta_deg*pi/180)*sin(phi_deg*pi/180),cos(theta_deg*pi/180))",
            "emw.Efary(sin(theta_deg*pi/180)*cos(phi_deg*pi/180),sin(theta_deg*pi/180)*sin(phi_deg*pi/180),cos(theta_deg*pi/180))",
            "emw.Efarz(sin(theta_deg*pi/180)*cos(phi_deg*pi/180),sin(theta_deg*pi/180)*sin(phi_deg*pi/180),cos(theta_deg*pi/180))",
        ],
        "field_definition": "far_electric_field_from_relative_scattered_field",
        "time_convention": "exp(+j*omega*t)",
        "quantity_unit_state": "blocked_pending_COMSOL_result_metadata_readback",
        "columns": [
            "theta_deg",
            "phi_deg",
            "Efarx_re",
            "Efarx_im",
            "Efary_re",
            "Efary_im",
            "Efarz_re",
            "Efarz_im",
        ],
        "export_lowering_state": "blocked_unverified_angular_exporter",
    }


def _normalize_rf(
    raw: Any,
    *,
    output_ids: Sequence[str],
    face_selections: Sequence[Mapping[str, Any]],
    materials: Sequence[Mapping[str, str]],
) -> Dict[str, Any]:
    path = "rf"
    rf = _object(raw, path)
    _keys(
        rf,
        path,
        required=("physics_tag", "source", "boundaries", "mesh", "monitors"),
        optional=("label", "far_field_domain"),
    )
    physics_tag = _tag(rf["physics_tag"], f"{path}.physics_tag")
    if physics_tag != "emw":
        raise ValueError("rf.physics_tag must be 'emw' for this exact lowering")
    materials_by_id = {material["id"]: material for material in materials}
    source = _normalize_plane_wave(rf["source"], materials_by_id=materials_by_id)

    raw_boundaries = _array(rf["boundaries"], f"{path}.boundaries")
    if not raw_boundaries:
        raise ValueError("rf.boundaries must contain at least one explicit condition")
    if len(raw_boundaries) > MAX_COMSOL_PROJECT_BOUNDARIES:
        raise ValueError(
            f"rf.boundaries may contain at most {MAX_COMSOL_PROJECT_BOUNDARIES} entries"
        )
    output_set = set(output_ids)
    face_selection_tags = {
        str(selection["id"]): str(selection["selection_tag"])
        for selection in face_selections
    }
    boundaries = [
        _normalize_rf_boundary(
            item,
            index,
            output_ids=output_set,
            face_selection_tags=face_selection_tags,
        )
        for index, item in enumerate(raw_boundaries)
    ]
    boundary_ids = [boundary["id"] for boundary in boundaries]
    if len(boundary_ids) != len(set(boundary_ids)):
        raise ValueError("rf boundary ids must be unique")
    if sum(boundary["kind"] == "pec" for boundary in boundaries) > 1:
        raise ValueError("rf supports at most one explicit PEC selection")
    surface_targets = [
        boundary["selection_tag"]
        for boundary in boundaries
        if boundary["kind"] in {"pec", "radiation"}
    ]
    if len(surface_targets) != len(set(surface_targets)):
        raise ValueError(
            "rf PEC and radiation conditions cannot target the same generated "
            "boundary selection"
        )
    pml_targets = [
        boundary["selection"] for boundary in boundaries if boundary["kind"] == "pml"
    ]
    if len(pml_targets) != len(set(pml_targets)):
        raise ValueError("rf PML domain selections must be unique")
    if not any(boundary["kind"] in {"radiation", "pml"} for boundary in boundaries):
        raise ValueError(
            "rf requires an explicit radiation boundary or PML open-region condition"
        )
    boundaries.sort(key=lambda boundary: (boundary["kind"], boundary["id"]))

    far_field_domain: Optional[Dict[str, Any]] = None
    if "far_field_domain" in rf:
        raw_domain = _object(rf["far_field_domain"], f"{path}.far_field_domain")
        _keys(
            raw_domain,
            f"{path}.far_field_domain",
            required=("id", "selection", "calculation_tag", "variable_name"),
            optional=("label",),
        )
        domain_id = _tag(raw_domain["id"], f"{path}.far_field_domain.id")
        calculation_tag = _tag(
            raw_domain["calculation_tag"],
            f"{path}.far_field_domain.calculation_tag",
        )
        variable_name = _tag(
            raw_domain["variable_name"], f"{path}.far_field_domain.variable_name"
        )
        if (domain_id, calculation_tag, variable_name) != ("ffd1", "ffc1", "Efar"):
            raise ValueError(
                "rf.far_field_domain must use id='ffd1', "
                "calculation_tag='ffc1', and variable_name='Efar'"
            )
        if domain_id in boundary_ids:
            raise ValueError("rf.far_field_domain.id collides with a boundary id")
        selection = _tag(raw_domain["selection"], f"{path}.far_field_domain.selection")
        if selection not in output_set:
            raise ValueError(
                "rf.far_field_domain.selection must reference a terminal geometry output"
            )
        if not pml_targets:
            raise ValueError(
                "rf.far_field_domain requires a PML created first so COMSOL can "
                "establish the integration boundary"
            )
        if selection in pml_targets:
            raise ValueError(
                "rf.far_field_domain.selection must be a physical domain, not a PML domain"
            )
        far_field_domain = {
            "id": domain_id,
            "label": _text(
                raw_domain.get("label", "Far-Field Domain"),
                f"{path}.far_field_domain.label",
                maximum=128,
            ),
            "selection": selection,
            "selection_tag": f"geom1_{selection}_dom",
            "calculation_tag": calculation_tag,
            "variable_name": variable_name,
            "boundary_side": "outside",
        }

    raw_monitors = _array(rf["monitors"], f"{path}.monitors")
    if len(raw_monitors) > MAX_COMSOL_PROJECT_MONITORS:
        raise ValueError(
            f"rf.monitors may contain at most {MAX_COMSOL_PROJECT_MONITORS} entries"
        )
    monitors = [
        _normalize_rf_monitor(item, index) for index, item in enumerate(raw_monitors)
    ]
    monitor_ids = [monitor["id"] for monitor in monitors]
    if len(monitor_ids) != len(set(monitor_ids)):
        raise ValueError("rf monitor ids must be unique")
    artifact_names = [monitor["artifact_name"] for monitor in monitors]
    if len(artifact_names) != len(set(artifact_names)):
        raise ValueError("rf monitor artifact names must be unique")
    if any(monitor["kind"] == "far_field_angular" for monitor in monitors):
        if far_field_domain is None:
            raise ValueError("far_field_angular monitors require rf.far_field_domain")
    monitors.sort(key=lambda monitor: monitor["id"])
    return {
        "physics_tag": physics_tag,
        "label": _text(
            rf.get("label", "Electromagnetic Waves, Frequency Domain"),
            f"{path}.label",
            maximum=128,
        ),
        "source": source,
        "boundaries": boundaries,
        "mesh": _normalize_rf_mesh(rf["mesh"]),
        "monitors": monitors,
        "far_field_domain": far_field_domain,
        "physics_interface": "ElectromagneticWaves",
        "required_license": "RF_Module",
        "project_generation_state": "source_emitted_not_runtime_verified",
    }


def normalize_comsol_project_payload(
    payload: Mapping[str, Any], *, binding_format: str = COMSOL_PROJECT_BINDING
) -> ComsolProjectContract:
    """Validate physical data; fresh storage uses an explicitly versioned identity."""

    root = _object(payload, "project")
    _keys(
        root,
        "project",
        required=(
            "schema_version",
            "model",
            "parameters",
            "geometry",
            "materials",
            "simulation",
        ),
        optional=("rf",),
    )
    schema_version = _text(root["schema_version"], "schema_version", maximum=64)
    if schema_version != COMSOL_PROJECT_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be exactly {COMSOL_PROJECT_SCHEMA_VERSION!r}"
        )

    model = _object(root["model"], "model")
    _keys(model, "model", required=("label", "length_unit"))
    length_unit = _text(model["length_unit"], "model.length_unit", maximum=8)
    if length_unit not in _LENGTH_UNITS:
        raise ValueError(
            "model.length_unit is unsupported; supported units are "
            + ", ".join(sorted(_LENGTH_UNITS))
        )
    normalized_model = {
        "label": _text(model["label"], "model.label", maximum=128),
        "length_unit": length_unit,
        "space_dimension": 3,
        "angular_unit": "deg",
    }

    raw_parameters = _array(root["parameters"], "parameters")
    if len(raw_parameters) > MAX_COMSOL_PROJECT_PARAMETERS:
        raise ValueError(
            f"parameters may contain at most {MAX_COMSOL_PROJECT_PARAMETERS} entries"
        )
    parameters = [
        _normalize_parameter(item, index) for index, item in enumerate(raw_parameters)
    ]
    parameter_names = [item["name"] for item in parameters]
    if len(parameter_names) != len(set(parameter_names)):
        raise ValueError("parameter names must be unique")
    parameters.sort(key=lambda item: item["name"])

    geometry = _object(root["geometry"], "geometry")
    _keys(geometry, "geometry", required=("nodes", "outputs"), optional=("selections",))
    raw_nodes = _array(geometry["nodes"], "geometry.nodes")
    if not raw_nodes:
        raise ValueError("geometry.nodes must contain at least one node")
    if len(raw_nodes) > MAX_COMSOL_PROJECT_GEOMETRY_NODES:
        raise ValueError(
            "geometry.nodes may contain at most "
            f"{MAX_COMSOL_PROJECT_GEOMETRY_NODES} entries"
        )
    nodes = [_normalize_node(item, index) for index, item in enumerate(raw_nodes)]
    node_ids = [node["id"] for node in nodes]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("geometry node ids must be unique")

    active: Set[str] = set()
    seen: Set[str] = set()
    for index, node in enumerate(nodes):
        node_id = node["id"]
        references = _node_inputs(node)
        if len(references) != len(set(references)):
            raise ValueError(f"geometry.nodes[{index}] contains duplicate input ids")
        for reference in references:
            if reference not in seen:
                raise ValueError(
                    f"geometry.nodes[{index}] references missing or forward node {reference!r}"
                )
            if reference not in active:
                raise ValueError(
                    f"geometry.nodes[{index}] reuses consumed node {reference!r}; "
                    "copy/keep semantics are not part of this canonical contract"
                )
        active.difference_update(references)
        active.add(node_id)
        seen.add(node_id)

    raw_outputs = _array(geometry["outputs"], "geometry.outputs")
    if not raw_outputs:
        raise ValueError("geometry.outputs must contain at least one terminal node id")
    outputs = [
        _tag(item, f"geometry.outputs[{index}]")
        for index, item in enumerate(raw_outputs)
    ]
    if len(outputs) != len(set(outputs)):
        raise ValueError("geometry.outputs cannot contain duplicate node ids")
    if set(outputs) != active:
        raise ValueError(
            "geometry.outputs must list every and only unconsumed terminal node; "
            f"expected {sorted(active)!r}"
        )

    raw_selections = _array(geometry.get("selections", []), "geometry.selections")
    if len(raw_selections) > MAX_COMSOL_PROJECT_SELECTIONS:
        raise ValueError(
            "geometry.selections may contain at most "
            f"{MAX_COMSOL_PROJECT_SELECTIONS} entries"
        )
    face_selections = [
        _normalize_face_selection(item, index, output_ids=set(outputs))
        for index, item in enumerate(raw_selections)
    ]
    face_selection_ids = [selection["id"] for selection in face_selections]
    if len(face_selection_ids) != len(set(face_selection_ids)):
        raise ValueError("geometry selection ids must be unique")
    if set(face_selection_ids) & set(node_ids):
        raise ValueError("geometry selection ids must not collide with geometry node ids")
    face_selections.sort(key=lambda selection: selection["id"])

    raw_materials = _array(root["materials"], "materials")
    if len(raw_materials) > MAX_COMSOL_PROJECT_MATERIALS:
        raise ValueError(
            f"materials may contain at most {MAX_COMSOL_PROJECT_MATERIALS} entries"
        )
    materials = [
        _normalize_material(item, index) for index, item in enumerate(raw_materials)
    ]
    material_ids = [material["id"] for material in materials]
    if len(material_ids) != len(set(material_ids)):
        raise ValueError("material ids must be unique")
    material_selections = [material["selection"] for material in materials]
    if len(material_selections) != len(set(material_selections)):
        raise ValueError("each terminal geometry output must have exactly one material")
    if set(material_selections) != set(outputs):
        raise ValueError(
            "materials must assign every and only terminal geometry output exactly once"
        )
    materials.sort(key=lambda item: item["id"])

    normalized_rf: Optional[Dict[str, Any]] = None
    if "rf" in root:
        normalized_rf = _normalize_rf(
            root["rf"],
            output_ids=outputs,
            face_selections=face_selections,
            materials=materials,
        )

    simulation = _object(root["simulation"], "simulation")
    _keys(
        simulation,
        "simulation",
        required=("kind", "study_tag", "step_tag", "frequency_expression", "run"),
        optional=("label",),
    )
    kind = _text(simulation["kind"], "simulation.kind", maximum=32)
    if kind != "frequency_domain":
        raise ValueError(
            "simulation.kind must be 'frequency_domain'; other study semantics "
            "require a version- and physics-specific lowering"
        )
    run = _boolean(simulation["run"], "simulation.run")
    if run:
        raise ValueError("simulation.run must be false for a project scaffold")
    normalized_simulation = {
        "kind": kind,
        "study_tag": _tag(simulation["study_tag"], "simulation.study_tag"),
        "step_tag": _tag(simulation["step_tag"], "simulation.step_tag"),
        "label": _text(
            simulation.get("label", "Frequency Domain (Unsolved Scaffold)"),
            "simulation.label",
            maximum=128,
        ),
        "frequency_expression": _expression(
            simulation["frequency_expression"], "simulation.frequency_expression"
        ),
        "run": False,
        "physics_binding": normalized_rf["physics_tag"] if normalized_rf else "unbound",
        "mesh_binding": normalized_rf["mesh"]["tag"] if normalized_rf else "unbound",
    }

    if normalized_rf is not None:
        for monitor in normalized_rf["monitors"]:
            monitor["frequency_expression"] = normalized_simulation[
                "frequency_expression"
            ]
            monitor[
                "frequency_sample_count_state"
            ] = "unresolved_until_COMSOL_expression_evaluation"
            monitor[
                "total_sample_count_state"
            ] = "blocked_until_frequency_expression_is_evaluated"
            if monitor["kind"] == "near_field_cartesian":
                monitor["coordinate_unit"] = normalized_model["length_unit"]

    normalized_geometry: Dict[str, Any] = {"nodes": nodes, "outputs": outputs}
    if face_selections:
        normalized_geometry["selections"] = face_selections
    canonical: Dict[str, Any] = {
        "schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
        "target_comsol_version": COMSOL_PROJECT_TARGET_VERSION,
        "model": normalized_model,
        "parameters": parameters,
        "geometry": normalized_geometry,
        "materials": materials,
        "simulation": normalized_simulation,
    }
    if normalized_rf is not None:
        canonical["rf"] = normalized_rf
    document = _canonical_document(canonical, binding_format)
    legacy = binding_format == LEGACY_PROJECT_BINDING
    payload_sha256 = (hashlib.sha256(document.encode('utf-8')).hexdigest() if legacy
                      else canonical_data_sha256({'format': binding_format, 'payload': canonical}, 'comsol-project'))
    selection_tags = {output: f"geom1_{output}_dom" for output in outputs}
    face_selection_tags = {
        selection["id"]: selection["selection_tag"]
        for selection in face_selections
    }
    return ComsolProjectContract(
        canonical_payload=canonical,
        canonical_yaml=None if legacy else document,
        legacy_canonical_json=document if legacy else None,
        binding_format=binding_format,
        payload_sha256=payload_sha256,
        output_ids=tuple(outputs),
        selection_tags=selection_tags,
        face_selection_tags=face_selection_tags,
    )


def _java_string(value: Any) -> str:
    return java_string_literal(str(value))


def _java_string_array(values: Iterable[Any]) -> str:
    return "new String[] {" + ", ".join(_java_string(value) for value in values) + "}"


def _comsol_number(value: float) -> str:
    return format(0.0 if value == 0.0 else value, ".17g")


def _plane_wave_expressions(
    source: Mapping[str, Any], *, length_unit: str
) -> List[str]:
    axes = ("x", "y", "z")
    phase_terms: List[str] = []
    for axis, coefficient, origin in zip(
        axes, source["propagation_direction"], source["phase_origin"]
    ):
        if coefficient == 0.0:
            continue
        coordinate = axis
        if origin != 0.0:
            coordinate = f"({axis}-{_comsol_number(origin)}[{length_unit}])"
        if coefficient == 1.0:
            phase_terms.append(coordinate)
        elif coefficient == -1.0:
            phase_terms.append(f"-({coordinate})")
        else:
            phase_terms.append(f"({_comsol_number(coefficient)})*({coordinate})")
    if not phase_terms:
        raise ValueError("plane-wave propagation direction collapsed to zero")
    phase_coordinate = "+".join(phase_terms)
    carrier = f"exp(-j*emw.k0*({phase_coordinate}))"
    amplitude = source["amplitude_expression"]
    fields: List[str] = []
    for component in source["polarization_direction"]:
        if component == 0.0:
            fields.append("0")
        else:
            fields.append(f"({amplitude})*({_comsol_number(component)})*{carrier}")
    return fields


def _emit_rf(rf: Mapping[str, Any], *, length_unit: str) -> List[str]:
    physics_tag = _java_string(rf["physics_tag"])
    source = rf["source"]
    lines = [
        f'    model.component("comp1").physics().create({physics_tag}, "ElectromagneticWaves", "geom1");',
        f'    model.component("comp1").physics({physics_tag}).label({_java_string(rf["label"])});',
        f'    model.component("comp1").physics({physics_tag}).prop("BackgroundField").set("SolveFor", "scatteredField");',
        f'    model.component("comp1").physics({physics_tag}).prop("BackgroundField").set("WaveType", "userdef");',
        f'    model.component("comp1").physics({physics_tag}).prop("BackgroundField").set("Eb", {_java_string_array(_plane_wave_expressions(source, length_unit=length_unit))});',
    ]
    for boundary in rf["boundaries"]:
        tag = _java_string(boundary["id"])
        if boundary["kind"] == "pec":
            lines.extend(
                [
                    f'    model.component("comp1").physics({physics_tag}).feature({tag}).label({_java_string(boundary["label"])});',
                    f'    model.component("comp1").physics({physics_tag}).feature({tag}).selection().named({_java_string(boundary["selection_tag"])});',
                ]
            )
        elif boundary["kind"] == "radiation":
            lines.extend(
                [
                    f'    model.component("comp1").physics({physics_tag}).create({tag}, {_java_string(boundary["comsol_feature_type"])}, 2);',
                    f'    model.component("comp1").physics({physics_tag}).feature({tag}).label({_java_string(boundary["label"])});',
                    f'    model.component("comp1").physics({physics_tag}).feature({tag}).selection().named({_java_string(boundary["selection_tag"])});',
                    f'    model.component("comp1").physics({physics_tag}).feature({tag}).set("WaveType", {_java_string(boundary["comsol_wave_type"])});',
                    f'    model.component("comp1").physics({physics_tag}).feature({tag}).set("Order", {_java_string(boundary["comsol_order"])});',
                ]
            )
        else:
            lines.extend(
                [
                    f'    model.component("comp1").coordSystem().create({tag}, "PML", "geom1");',
                    f'    model.component("comp1").coordSystem({tag}).label({_java_string(boundary["label"])});',
                    f'    model.component("comp1").coordSystem({tag}).selection().named({_java_string(boundary["selection_tag"])});',
                    f'    model.component("comp1").coordSystem({tag}).set("ScalingType", {_java_string(boundary["comsol_scaling_type"])});',
                ]
            )

    far_field_domain = rf["far_field_domain"]
    if far_field_domain is not None:
        domain_tag = _java_string(far_field_domain["id"])
        calculation_tag = _java_string(far_field_domain["calculation_tag"])
        lines.extend(
            [
                f'    model.component("comp1").physics({physics_tag}).create({domain_tag}, "FarFieldDomain", 3);',
                f'    model.component("comp1").physics({physics_tag}).feature({domain_tag}).label({_java_string(far_field_domain["label"])});',
                f'    model.component("comp1").physics({physics_tag}).feature({domain_tag}).selection().named({_java_string(far_field_domain["selection_tag"])});',
                f'    model.component("comp1").physics({physics_tag}).feature({domain_tag}).feature({calculation_tag}).set("FarName", {_java_string(far_field_domain["variable_name"])});',
                f'    model.component("comp1").physics({physics_tag}).feature({domain_tag}).feature({calculation_tag}).set("FarFieldBoundarySide", "FarFieldBoundaryOutside");',
            ]
        )

    mesh = rf["mesh"]
    mesh_tag = _java_string(mesh["tag"])
    feature_tag = _java_string(mesh["feature_tag"])
    lines.extend(
        [
            f'    model.component("comp1").mesh().create({mesh_tag}, "geom1");',
            f'    model.component("comp1").mesh({mesh_tag}).label({_java_string(mesh["label"])});',
            f'    model.component("comp1").mesh({mesh_tag}).create({feature_tag}, "FreeTet");',
            f'    model.component("comp1").mesh({mesh_tag}).feature("size").set("custom", true);',
            f'    model.component("comp1").mesh({mesh_tag}).feature("size").set("hmax", {_java_string(mesh["maximum_element_size"])});',
            f'    model.component("comp1").mesh({mesh_tag}).feature("size").set("hmin", {_java_string(mesh["minimum_element_size"])});',
        ]
    )
    return lines


def _emit_feature_common(node: Mapping[str, Any]) -> List[str]:
    tag = _java_string(node["id"])
    return [
        f'    model.geom("geom1").feature({tag}).label({_java_string(node["label"])});',
        f'    model.geom("geom1").feature({tag}).set("selresult", "on");',
        f'    model.geom("geom1").feature({tag}).set("selresultshow", "all");',
    ]


def _emit_geometry_node(node: Mapping[str, Any]) -> List[str]:
    tag = _java_string(node["id"])
    kind = node["kind"]
    feature_type = {
        "block": "Block",
        "sphere": "Sphere",
        "cylinder": "Cylinder",
        "union": "Union",
        "subtract": "Difference",
        "intersect": "Intersection",
        "translate": "Move",
        "rotate": "Rotate",
        "scale": "Scale",
    }[kind]
    lines = [f'    model.geom("geom1").create({tag}, "{feature_type}");']
    if kind == "block":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).set("size", {_java_string_array(node["size"])});',
                f'    model.geom("geom1").feature({tag}).set("pos", {_java_string_array(node["position"])});',
                f'    model.geom("geom1").feature({tag}).set("base", {_java_string(node["base"])});',
            ]
        )
    elif kind == "sphere":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).set("r", {_java_string(node["radius"])});',
                f'    model.geom("geom1").feature({tag}).set("pos", {_java_string_array(node["position"])});',
            ]
        )
    elif kind == "cylinder":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).set("r", {_java_string(node["radius"])});',
                f'    model.geom("geom1").feature({tag}).set("h", {_java_string(node["height"])});',
                f'    model.geom("geom1").feature({tag}).set("pos", {_java_string_array(node["position"])});',
                f'    model.geom("geom1").feature({tag}).set("axis", {_java_string_array(node["axis"])});',
            ]
        )
    elif kind in {"union", "intersect"}:
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).selection("input").set({_java_string_array(node["inputs"])});',
                f'    model.geom("geom1").feature({tag}).set("intbnd", "{"on" if node["keep_interior_boundaries"] else "off"}");',
            ]
        )
    elif kind == "subtract":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).selection("input").set({_java_string_array([node["base"]])});',
                f'    model.geom("geom1").feature({tag}).selection("input2").set({_java_string_array(node["tools"])});',
                f'    model.geom("geom1").feature({tag}).set("intbnd", "{"on" if node["keep_interior_boundaries"] else "off"}");',
            ]
        )
    elif kind == "translate":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).selection("input").set({_java_string_array([node["input"]])});',
                f'    model.geom("geom1").feature({tag}).set("displ", {_java_string_array(node["vector"])});',
            ]
        )
    elif kind == "rotate":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).selection("input").set({_java_string_array([node["input"]])});',
                f'    model.geom("geom1").feature({tag}).set("specify", "axis");',
                f'    model.geom("geom1").feature({tag}).set("axis", {_java_string_array(node["axis"])});',
                f'    model.geom("geom1").feature({tag}).set("rot", {_java_string(node["angle"])});',
                f'    model.geom("geom1").feature({tag}).set("pos", {_java_string_array(node["center"])});',
            ]
        )
    elif kind == "scale":
        lines.extend(
            [
                f'    model.geom("geom1").feature({tag}).selection("input").set({_java_string_array([node["input"]])});',
                f'    model.geom("geom1").feature({tag}).set("factor", {_java_string_array(node["factors"])});',
                f'    model.geom("geom1").feature({tag}).set("pos", {_java_string_array(node["center"])});',
            ]
        )
    lines.extend(_emit_feature_common(node))
    return lines


def _emit_face_selection(selection: Mapping[str, Any]) -> List[str]:
    """Emit only pinned COMSOL 6.2 finalized-geometry selection calls."""

    tag = _java_string(selection["selection_tag"])
    if selection["scope"] == "geometry":
        lines = [
            f'    model.component("comp1").selection().create({tag}, "Union");',
            f'    model.component("comp1").selection({tag}).set("entitydim", "2");',
            f'    model.component("comp1").selection({tag}).set("input", {_java_string_array(selection["owner_selection_tags"])});',
        ]
    else:
        lines = [
            f'    model.component("comp1").selection().create({tag});',
            f'    model.component("comp1").selection({tag}).geom("geom1", 3, 2, new String[] {{"exterior"}});',
            f'    model.component("comp1").selection({tag}).all();',
        ]
    lines.append(
        f'    model.component("comp1").selection({tag}).label({_java_string(selection["label"])});'
    )
    return lines


def render_comsol_project_java(
    payload: Mapping[str, Any],
    *,
    output_directory: Path | str,
    mph_name: str = "metaclaw_project.mph",
    class_name: str = "MetaClawProjectBuilder",
    binding_format: str = COMSOL_PROJECT_BINDING,
) -> Tuple[str, ComsolProjectContract, Dict[str, Path]]:
    """Render a COMSOL 6.2 project builder without invoking COMSOL."""

    contract = normalize_comsol_project_payload(payload, binding_format=binding_format)
    output = _safe_output_directory(output_directory)
    if not isinstance(mph_name, str) or not _ARTIFACT_RE.fullmatch(mph_name):
        raise ValueError("mph_name must be a safe artifact filename")
    if Path(mph_name).name != mph_name or Path(mph_name).suffix.lower() != ".mph":
        raise ValueError("mph_name must be a simple .mph filename")
    if (
        not isinstance(class_name, str)
        or not _TAG_RE.fullmatch(class_name)
        or class_name in _JAVA_RESERVED
    ):
        raise ValueError("class_name must be a valid simple Java identifier")

    target_mph = (output / mph_name).resolve(strict=False)
    if target_mph.parent != output:
        raise ValueError("target MPH must stay inside output_directory")
    staging_name = (
        f".{target_mph.stem}.metaclaw-{contract.payload_sha256[:16]}.staging.mph"
    )
    staging_mph = (output / staging_name).resolve(strict=False)
    suffix = '.json' if binding_format == LEGACY_PROJECT_BINDING else '.yaml'
    contract_manifest = (output / f"{target_mph.name}.contract{suffix}").resolve(
        strict=False
    )

    canonical = contract.canonical_payload
    model = canonical["model"]
    simulation = canonical["simulation"]
    rf = canonical.get("rf")
    model_tag = f"MetaClawProject_{contract.payload_sha256[:12]}"
    lines: List[str] = [
        "import com.comsol.model.Model;",
        "import com.comsol.model.util.ModelUtil;",
        "import java.io.File;",
        "import java.util.HashSet;",
        "",
        "/** MetaClaw generated COMSOL 6.2 project builder.",
        " * Rendering/compilation is inert. This class creates a new MPH only",
        " * when separately executed; it never loads or mutates an input model.",
        " */",
        f"public final class {class_name} {{",
        f"  private static final String EXPECTED_COMSOL_VERSION = {_java_string(COMSOL_PROJECT_TARGET_VERSION)};",
        f"  private static final String PAYLOAD_SHA256 = {_java_string(contract.payload_sha256)};",
        f"  private static final String MODEL_TAG = {_java_string(model_tag)};",
        f"  private static final String OUTPUT_DIRECTORY = {_java_string(output.as_posix())};",
        f"  private static final String OUTPUT_MODEL = {_java_string(target_mph.as_posix())};",
        f"  private static final String STAGING_MODEL = {_java_string(staging_mph.as_posix())};",
        "",
        f"  private {class_name}() {{}}",
        "",
        "  private static void requireSafeOutputPaths() throws Exception {",
        "    File root = new File(OUTPUT_DIRECTORY).getCanonicalFile();",
        "    File target = new File(OUTPUT_MODEL).getCanonicalFile();",
        "    File staging = new File(STAGING_MODEL).getCanonicalFile();",
        "    if (!root.isDirectory()) {",
        '      throw new IllegalStateException("Output directory must already exist");',
        "    }",
        "    if (!root.equals(target.getParentFile()) || !root.equals(staging.getParentFile())) {",
        '      throw new SecurityException("Generated project paths escaped the output directory");',
        "    }",
        "    if (target.exists() || staging.exists()) {",
        '      throw new SecurityException("Refusing to overwrite an existing MPH or staging file");',
        "    }",
        "  }",
        "",
        "  private static void requireDisjointNonemptySelections(Model model, String[] tags) {",
        "    HashSet<Integer> observed = new HashSet<Integer>();",
        "    for (int tagIndex = 0; tagIndex < tags.length; tagIndex++) {",
        "      int[] entities = model.selection(tags[tagIndex]).entities();",
        "      if (entities.length == 0) {",
        '        throw new IllegalStateException("Generated domain selection is empty: " + tags[tagIndex]);',
        "      }",
        "      for (int entityIndex = 0; entityIndex < entities.length; entityIndex++) {",
        "        Integer entity = Integer.valueOf(entities[entityIndex]);",
        "        if (!observed.add(entity)) {",
        '          throw new IllegalStateException("Generated domain selections overlap at entity " + entity);',
        "        }",
        "      }",
        "    }",
        "  }",
        "",
        "  private static void requireExactFaceSelection(",
        "      Model model, String tag, int expectedCardinality,",
        "      String[] ownerTags, boolean requireOwnerCoverage) {",
        "    if (model.selection(tag).dim() != 2) {",
        '      throw new IllegalStateException("Named face selection has the wrong entity dimension: " + tag);',
        "    }",
        "    int[] entities = model.selection(tag).entities(2);",
        "    if (entities.length != expectedCardinality) {",
        '      throw new IllegalStateException("Named face selection cardinality mismatch: " + tag + " expected=" + expectedCardinality + " actual=" + entities.length);',
        "    }",
        "    HashSet<Integer> selected = new HashSet<Integer>();",
        "    for (int entityIndex = 0; entityIndex < entities.length; entityIndex++) {",
        "      selected.add(Integer.valueOf(entities[entityIndex]));",
        "    }",
        "    HashSet<Integer> owners = new HashSet<Integer>();",
        "    for (int ownerIndex = 0; ownerIndex < ownerTags.length; ownerIndex++) {",
        "      if (model.selection(ownerTags[ownerIndex]).dim() != 2) {",
        '        throw new IllegalStateException("Owner boundary selection has the wrong entity dimension: " + ownerTags[ownerIndex]);',
        "      }",
        "      int[] ownerEntities = model.selection(ownerTags[ownerIndex]).entities(2);",
        "      for (int entityIndex = 0; entityIndex < ownerEntities.length; entityIndex++) {",
        "        owners.add(Integer.valueOf(ownerEntities[entityIndex]));",
        "      }",
        "    }",
        "    if (!owners.containsAll(selected)) {",
        '      throw new IllegalStateException("Named face selection escaped its declared owner boundaries: " + tag);',
        "    }",
        "    if (requireOwnerCoverage && !selected.equals(owners)) {",
        '      throw new IllegalStateException("all_boundary_faces does not cover every declared owner boundary: " + tag);',
        "    }",
        "  }",
        "",
        "  private static void requireDisjointFaceSelections(Model model, String[] tags) {",
        "    HashSet<Integer> observed = new HashSet<Integer>();",
        "    for (int tagIndex = 0; tagIndex < tags.length; tagIndex++) {",
        "      if (model.selection(tags[tagIndex]).dim() != 2) {",
        '        throw new IllegalStateException("RF boundary selection has the wrong entity dimension: " + tags[tagIndex]);',
        "      }",
        "      int[] entities = model.selection(tags[tagIndex]).entities(2);",
        "      if (entities.length == 0) {",
        '        throw new IllegalStateException("RF boundary selection is empty: " + tags[tagIndex]);',
        "      }",
        "      for (int entityIndex = 0; entityIndex < entities.length; entityIndex++) {",
        "        Integer entity = Integer.valueOf(entities[entityIndex]);",
        "        if (!observed.add(entity)) {",
        '          throw new IllegalStateException("RF boundary selections overlap at entity " + entity);',
        "        }",
        "      }",
        "    }",
        "  }",
        "",
        "  public static Model run() throws Exception {",
        '    if (!System.getProperty("os.name", "").startsWith("Windows")) {',
        '      throw new IllegalStateException("This exact no-overwrite promotion contract targets Windows");',
        "    }",
        "    if (!EXPECTED_COMSOL_VERSION.equals(ModelUtil.getComsolVersion())) {",
        '      throw new IllegalStateException("COMSOL runtime version does not match the 6.2.0.290 contract");',
        "    }",
        "    requireSafeOutputPaths();",
        "    Model model = ModelUtil.create(MODEL_TAG);",
        "    boolean promoted = false;",
        "    try {",
        f"      model.label({_java_string(model['label'])});",
        "      model.param().set(",
        '          "metaclaw_contract_marker",',
        '          "0",',
        '          "MetaClaw canonical payload SHA-256: " + PAYLOAD_SHA256',
        "      );",
    ]
    for parameter in canonical["parameters"]:
        lines.append(
            "      model.param().set("
            f"{_java_string(parameter['name'])}, "
            f"{_java_string(parameter['expression'])}, "
            f"{_java_string(parameter['description'])});"
        )
    lines.extend(
        [
            '      model.component().create("comp1");',
            '      model.geom().create("geom1", 3);',
            f'      model.geom("geom1").lengthUnit({_java_string(model["length_unit"])});',
            '      model.geom("geom1").angularUnit("deg");',
        ]
    )
    for node in canonical["geometry"]["nodes"]:
        lines.extend(
            line.replace("    ", "      ", 1) for line in _emit_geometry_node(node)
        )
    output_selection_tags = [
        contract.selection_tags[output_id] for output_id in contract.output_ids
    ]
    lines.extend(
        [
            '      model.geom("geom1").run();',
            "      requireDisjointNonemptySelections(model, "
            + _java_string_array(output_selection_tags)
            + ");",
        ]
    )
    for selection in canonical["geometry"].get("selections", []):
        lines.extend(
            line.replace("    ", "      ", 1)
            for line in _emit_face_selection(selection)
        )
        lines.append(
            "      requireExactFaceSelection(model, "
            + _java_string(selection["selection_tag"])
            + ", "
            + str(selection["expected_cardinality"])
            + ", "
            + _java_string_array(selection["owner_selection_tags"])
            + ", "
            + ("true" if selection["require_owner_coverage"] else "false")
            + ");"
        )
    if rf is not None:
        surface_selection_tags = [
            boundary["selection_tag"]
            for boundary in rf["boundaries"]
            if boundary["kind"] in {"pec", "radiation"}
        ]
        if surface_selection_tags:
            lines.append(
                "      requireDisjointFaceSelections(model, "
                + _java_string_array(surface_selection_tags)
                + ");"
            )
    for material in canonical["materials"]:
        selection_tag = contract.selection_tags[material["selection"]]
        material_tag = _java_string(material["id"])
        lines.extend(
            [
                f'      model.material().create({material_tag}, "Common", "comp1");',
                f"      model.material({material_tag}).label({_java_string(material['label'])});",
                f"      model.material({material_tag}).selection().named({_java_string(selection_tag)});",
                f'      model.material({material_tag}).propertyGroup("def").set("relpermittivity", {_java_string_array([material["relative_permittivity"]])});',
                f'      model.material({material_tag}).propertyGroup("def").set("relpermeability", {_java_string_array([material["relative_permeability"]])});',
                f'      model.material({material_tag}).propertyGroup("def").set("electricconductivity", {_java_string_array([material["electric_conductivity"]])});',
            ]
        )
    if rf is not None:
        lines.extend(
            line.replace("    ", "      ", 1)
            for line in _emit_rf(rf, length_unit=model["length_unit"])
        )
    lines.extend(
        [
            f'      model.study().create({_java_string(simulation["study_tag"])});',
            f'      model.study({_java_string(simulation["study_tag"])}).label({_java_string(simulation["label"])});',
            f'      model.study({_java_string(simulation["study_tag"])}).create({_java_string(simulation["step_tag"])}, "Frequency");',
            f'      model.study({_java_string(simulation["study_tag"])}).feature({_java_string(simulation["step_tag"])}).set("plist", {_java_string(simulation["frequency_expression"])});',
        ]
    )
    if rf is not None:
        lines.extend(
            [
                f'      model.study({_java_string(simulation["study_tag"])}).feature({_java_string(simulation["step_tag"])}).setSolveFor("/physics/{rf["physics_tag"]}", true);',
                f'      model.study({_java_string(simulation["study_tag"])}).feature({_java_string(simulation["step_tag"])}).mesh("geom1", {_java_string(rf["mesh"]["tag"])});',
            ]
        )
    lines.extend(
        [
            "      requireSafeOutputPaths();",
            "      model.save(STAGING_MODEL);",
            "      File staging = new File(STAGING_MODEL);",
            "      File target = new File(OUTPUT_MODEL);",
            "      if (!staging.isFile() || staging.length() <= 0L) {",
            '        throw new IllegalStateException("COMSOL did not create a nonempty staging MPH");',
            "      }",
            "      requireSafeOutputPaths();",
            "      if (target.exists() || !staging.renameTo(target)) {",
            '        throw new SecurityException("Could not promote the new MPH without overwriting a target");',
            "      }",
            "      promoted = true;",
            "      return model;",
            "    } catch (Exception failure) {",
            "      if (!promoted) {",
            "        File staging = new File(STAGING_MODEL);",
            "        if (staging.exists() && !staging.delete()) {",
            '          failure.addSuppressed(new IllegalStateException("Could not remove owned staging MPH"));',
            "        }",
            "        try {",
            "          ModelUtil.remove(MODEL_TAG);",
            "        } catch (Exception cleanupFailure) {",
            "          failure.addSuppressed(cleanupFailure);",
            "        }",
            "      }",
            "      throw failure;",
            "    }",
            "  }",
            "",
            "  public static void main(String[] args) throws Exception { run(); }",
            "}",
            "",
        ]
    )
    source = "\n".join(lines)
    return (
        source,
        contract,
        {
            "target_mph": target_mph,
            "staging_mph": staging_mph,
            "contract_manifest": contract_manifest,
            "java_source": output / f"{class_name}.java",
        },
    )


def _write_idempotent(path: Path, content: bytes) -> bool:
    if path.exists():
        if not path.is_file() or path.is_symlink():
            raise ValueError(
                f"refusing to replace non-regular generated artifact: {path}"
            )
        if path.read_bytes() == content:
            return False
        raise FileExistsError(
            f"refusing to overwrite changed generated artifact: {path}"
        )
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        # A same-directory hard link promotes the already flushed bytes without
        # ever replacing a destination that appeared concurrently.  The
        # Windows/NTFS production target supports this primitive.
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise FileExistsError(
                f"generated artifact appeared concurrently: {path}"
            ) from exc
        return True
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def write_comsol_project_java(
    payload: Mapping[str, Any],
    *,
    output_directory: Path | str,
    mph_name: str = "metaclaw_project.mph",
    class_name: str = "MetaClawProjectBuilder",
    binding_format: str = COMSOL_PROJECT_BINDING,
) -> Tuple[Path, Path, ComsolProjectContract, Dict[str, Path]]:
    """Write source and a hash-bound contract manifest without launching COMSOL."""

    source, contract, paths = render_comsol_project_java(
        payload,
        output_directory=output_directory,
        mph_name=mph_name,
        class_name=class_name,
        binding_format=binding_format,
    )
    output = _safe_output_directory(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    if paths["target_mph"].exists() or paths["staging_mph"].exists():
        raise FileExistsError(
            "refusing to generate a runner for an existing target/staging MPH"
        )
    source_bytes = source.encode("utf-8")
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    rf = contract.canonical_payload.get("rf")
    monitor_contracts = copy.deepcopy(list(rf["monitors"])) if rf is not None else []
    selection_contracts = copy.deepcopy(
        list(contract.canonical_payload["geometry"].get("selections", []))
    )
    manifest = {
        "schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
        "target_comsol_version": COMSOL_PROJECT_TARGET_VERSION,
        "execution_state": "not_attempted",
        "launch_permitted": False,
        "project_source_emitted": True,
        "source_compile_verified": False,
        "native_project_created": False,
        "physics_configuration_emitted": rf is not None,
        "physics_runtime_verified": False,
        "selection_configuration_emitted": bool(selection_contracts),
        "selection_runtime_readback_emitted": bool(selection_contracts),
        "selection_runtime_verified": False,
        "mesh_configuration_emitted": rf is not None,
        "mesh_built": False,
        "near_field_export_emitted": False,
        "far_field_export_emitted": False,
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "scientific_success": False,
        "payload_sha256": contract.payload_sha256,
        "source_sha256": source_sha256,
        "source_name": paths["java_source"].name,
        "target_mph_name": paths["target_mph"].name,
        "staging_mph_name": paths["staging_mph"].name,
        "monitor_contracts": monitor_contracts,
        "selection_contracts": selection_contracts,
        "blocked_capabilities": [
            "native_mph_creation_requires_separate_version_guarded_COMSOL_execution",
            *(
                ["selection_dimension_cardinality_and_ownership_require_COMSOL_runtime_readback"]
                if selection_contracts
                else []
            ),
            *(
                ["near_field_cartesian_export_requires_verified_regular_grid_exporter"]
                if any(
                    monitor["kind"] == "near_field_cartesian"
                    for monitor in monitor_contracts
                )
                else []
            ),
            *(
                [
                    "far_field_angular_export_requires_verified_angular_exporter",
                    "far_field_complex_unit_requires_result_metadata_readback",
                ]
                if any(
                    monitor["kind"] == "far_field_angular"
                    for monitor in monitor_contracts
                )
                else []
            ),
        ],
        "api_evidence": copy.deepcopy(COMSOL_RF_API_EVIDENCE),
        "canonical_payload": copy.deepcopy(dict(contract.canonical_payload)),
    }
    if binding_format == LEGACY_PROJECT_BINDING:
        from .comsol_legacy import manifest_bytes as legacy_manifest_bytes
        manifest_bytes = legacy_manifest_bytes(manifest)
    else:
        manifest.update(storage_schema='metaclaw.comsol.project-manifest/2',
                        encoding=COMSOL_DATA_ENCODING, payload_binding_format=binding_format)
        manifest_bytes = yaml_dumps(manifest, sort_keys=True).encode('utf-8')
    source_created = _write_idempotent(paths["java_source"], source_bytes)
    try:
        _write_idempotent(paths["contract_manifest"], manifest_bytes)
    except Exception:
        # Remove only the exact source this call created and only when its bytes
        # still match; never erase a concurrently modified artifact.
        try:
            if source_created and paths["java_source"].read_bytes() == source_bytes:
                paths["java_source"].unlink()
        except OSError:
            pass
        raise
    return (
        paths["java_source"],
        paths["contract_manifest"],
        contract,
        paths,
    )


__all__ = [
    "COMSOL_PROJECT_BINDING",
    "COMSOL_DATA_ENCODING",
    "LEGACY_PROJECT_BINDING",
    "COMSOL_PROJECT_SCHEMA_VERSION",
    "COMSOL_PROJECT_TARGET_VERSION",
    "COMSOL_RF_API_EVIDENCE",
    "ComsolProjectContract",
    "normalize_comsol_project_payload",
    "render_comsol_project_java",
    "write_comsol_project_java",
]
