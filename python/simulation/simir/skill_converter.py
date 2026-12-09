"""Fail-closed HFSS skill-profile to SimIR canonical extraction.

This module is intentionally independent of the legacy Geometry IR pipeline.
It accepts only the production ``passive_cuboid`` topology currently described
completely by the HFSS skill catalog, validates every solver-significant field,
and emits a provenance-carrying canonical-extraction bundle.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Sequence

from metaclaw_core import yaml_io

if __package__ == "simir":  # Retained flat runtime import surface.
    from adapters.hfss_adapter import HfssPyaedtAdapter
else:
    from ..adapters.hfss_adapter import HfssPyaedtAdapter

try:
    from ..canonical_validator import validate_canonical
    from ..modules.skill_profile_contract import RUNTIME_SKILL_PROFILE_SCHEMA
    from ..modules.skill_profiles import validate_hfss_skill_profile
except ImportError:  # Imported with python/simulation directly on sys.path.
    from canonical_validator import validate_canonical  # type: ignore
    from modules.skill_profile_contract import RUNTIME_SKILL_PROFILE_SCHEMA  # type: ignore
    from modules.skill_profiles import validate_hfss_skill_profile  # type: ignore

from .models import identity_transform, make_property, make_quantity, stable_id, world_frame
from .validate import validate_simir


REPO_ROOT = Path(__file__).resolve().parents[3]
CANONICAL_SCHEMA_PATH = REPO_ROOT / "python" / "simulation" / "canonical_schema.yaml"
EXTRACTION_SCHEMA_PATH = REPO_ROOT / "src" / "agents" / "ir" / "canonical-extraction.schema.yaml"
EXTRACTION_SCHEMA_NAME = "metaclaw.canonical_extraction"
EXTRACTION_SCHEMA_VERSION = "2.0"
GENERATOR_NAME = "metaclaw.hfss_skill_to_simir"
GENERATOR_VERSION = "2.0"
SUPPORTED_HFSS_PATTERN = "passive_cuboid"
SUPPORTED_CANONICAL_PATTERN = "none"
SUPPORTED_OUTPUTS = {
    "S11": "S(1,1)",
    "S12": "S(1,2)",
    "S21": "S(2,1)",
    "S22": "S(2,2)",
}
HFSS_NATIVE_CONDUCTORS = {"copper"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CanonicalExtractionError(ValueError):
    """Raised when a skill cannot be represented without guessing."""


class DuplicateJsonKeyError(ValueError):
    """Raised when source JSON repeats a key and is therefore ambiguous."""


def _reject_duplicate_json_keys(pairs: Sequence[tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJsonKeyError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load_profile_object_strict(raw: bytes, *, label: str) -> Dict[str, Any]:
    """Read owned YAML profiles, including explicit historical flow inputs."""
    try:
        value = yaml_io.loads(raw, max_bytes=1024 * 1024)
    except yaml_io.YamlError as exc:
        raise CanonicalExtractionError(f"invalid duplicate-free UTF-8 YAML {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise CanonicalExtractionError(f"{label} root must be an object")
    return value


_SOURCE_ACCOUNTING_RULES: Dict[str, Dict[str, str]] = {
    "mapped": {
        "key": "normalizes deterministic SimIR and study identifiers",
        "description": "maps to simir.metadata.intent.summary",
        "canonical": "is retained verbatim and all closed solver fields map to SimIR",
    },
    "cross_checked": {
        "catalog_schema_version": "gates the shared cross-engine runtime profile contract version",
        "profile_schema_version": "gates the production profile contract version",
        "engine": "must select the HFSS adapter",
        "status": "must be production",
        "hfss_pattern": "must select the only supported passive_cuboid lowering",
        "implemented": "must explicitly authorize deterministic execution",
        "ui_enabled": "must explicitly authorize catalog exposure",
        "author_verified": "must attest human review",
        "hfss.variables": "must be the closed empty variable object",
        "hfss.geometry": "is closed and cross-checked against canonical geometry and flags",
        "hfss.ports": "is closed and cross-checked against canonical port semantics",
        "defaults.cell_width": "must equal canonical.unit_cell.width_mm",
        "defaults.cell_height": "must equal canonical.unit_cell.height_mm",
        "defaults.substrate_er": "must equal the canonical dielectric permittivity",
        "defaults.substrate_loss_tangent": "must equal the canonical dielectric loss tangent",
        "defaults.substrate_thickness": "must equal the canonical dielectric thickness",
        "defaults.frequency_ghz": "must equal canonical.frequency.center_ghz",
        "defaults.substrate_material": "must equal the canonical dielectric material",
        "defaults.metal_material": "must equal the canonical ground material",
        "simulation": "is closed and cross-checked against canonical ports and outputs",
    },
    "ignored": {
        "label": "catalog display text; description is the canonical SimIR intent summary",
        "title": "optional catalog display text with no solver semantics",
        "paper_title": "catalog citation text; canonical.provenance is retained separately",
        "paper_file": "catalog attachment locator; canonical.provenance is retained separately",
        "source_type": "catalog classification with no solver semantics",
        "defaults.substrate_material_note": "human material caveat retained only in the source profile",
        "defaults.metal_material_note": "human material caveat retained only in the source profile",
        "hfss.mock_response": "test-only surrogate metadata; live SimIR explicitly disallows surrogates",
        "engines": "multi-engine catalog routing; the selected engine field is cross-checked",
        "witwin": "configuration for a different backend and outside the HFSS lowering",
        "alternate_engine_blockers": (
            "fail-closed routing constraints for other backends; retained and hash-bound "
            "in the source profile but outside the selected HFSS lowering"
        ),
    },
}


def _source_accounting(profile: Mapping[str, Any]) -> Dict[str, List[Dict[str, str]]]:
    """Return an exhaustive, inspectable disposition for every source subtree."""

    present_paths: set[str] = set()
    for key in profile:
        if key == "hfss":
            hfss = profile.get("hfss")
            if not isinstance(hfss, Mapping):
                raise CanonicalExtractionError("hfss must be an object for source accounting")
            present_paths.update(f"hfss.{child}" for child in hfss)
        elif key == "defaults":
            defaults = profile.get("defaults")
            if not isinstance(defaults, Mapping):
                raise CanonicalExtractionError("defaults must be an object for source accounting")
            present_paths.update(f"defaults.{child}" for child in defaults)
        else:
            present_paths.add(str(key))

    disposition_by_path: Dict[str, tuple[str, str]] = {}
    for category, rules in _SOURCE_ACCOUNTING_RULES.items():
        for path, reason in rules.items():
            if path in disposition_by_path:
                raise RuntimeError(f"duplicate source-accounting rule for {path}")
            disposition_by_path[path] = (category, reason)
    unaccounted = sorted(present_paths - set(disposition_by_path))
    if unaccounted:
        raise CanonicalExtractionError(
            "unaccounted source profile field(s): " + ", ".join(unaccounted)
        )

    result: Dict[str, List[Dict[str, str]]] = {
        "mapped": [],
        "cross_checked": [],
        "ignored": [],
    }
    for path in sorted(present_paths):
        category, reason = disposition_by_path[path]
        result[category].append({"path": path, "reason": reason})
    return result


def canonical_yaml_bytes(value: Any) -> bytes:
    """Current v2 extraction identity; never verifies original v1 bundles."""
    return ("# metaclaw.canonical-extraction-yaml/2\n" + yaml_io.dumps(value, sort_keys=True)).encode("utf-8")


# Retained import spelling only. Current callers emit YAML and schema v2.
canonical_json_bytes = canonical_yaml_bytes


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@lru_cache(maxsize=1)
def load_canonical_extraction_schema() -> Dict[str, Any]:
    return yaml_io.read_yaml(EXTRACTION_SCHEMA_PATH)


def validate_canonical_extraction(bundle: Mapping[str, Any]) -> List[str]:
    """Independently validate schema, hashes, IRs, mappings, and loss claims.

    The validation records inside a bundle are untrusted assertions.  This
    function reruns each validator and the HFSS adapter, regenerates the
    deterministic SimIR solver projection from the embedded canonical record,
    and compares the fresh results with every embedded claim.
    """

    errors: List[str] = []
    if bundle.get("schema") != {"name": EXTRACTION_SCHEMA_NAME, "version": EXTRACTION_SCHEMA_VERSION}:
        return ["Current extraction requires schema 2.0; original v1 evidence requires its retained verifier."]
    try:
        from jsonschema import Draft202012Validator, FormatChecker

        validator = Draft202012Validator(
            load_canonical_extraction_schema(),
            format_checker=FormatChecker(),
        )
        for error in sorted(validator.iter_errors(bundle), key=lambda item: list(item.path)):
            path = ".".join(str(item) for item in error.path)
            errors.append(f"{path}: {error.message}" if path else error.message)
    except ImportError:
        errors.append("jsonschema is required to validate canonical extraction bundles")
    except Exception as exc:
        errors.append(f"canonical extraction schema validation failed: {type(exc).__name__}: {exc}")

    validation = bundle.get("validation")
    validation_record = validation if isinstance(validation, Mapping) else {}

    source_document: Mapping[str, Any] | None = None
    source_record = bundle.get("source")
    if isinstance(source_record, Mapping):
        document = source_record.get("document")
        if isinstance(document, Mapping):
            source_document = document
            if source_record.get("sha256") != canonical_sha256(document):
                errors.append("source.sha256 does not match source.document")
            profile_errors = validate_hfss_skill_profile(dict(document))
            errors.extend(f"source.document: {error}" for error in profile_errors)
            if source_record.get("skill_key") != document.get("key"):
                errors.append("source.skill_key does not match source.document.key")
            if source_record.get("hfss_pattern") != document.get("hfss_pattern"):
                errors.append("source.hfss_pattern does not match source.document.hfss_pattern")
            if source_record.get("profile_schema_version") != document.get("profile_schema_version"):
                errors.append(
                    "source.profile_schema_version does not match source.document.profile_schema_version"
                )
            try:
                expected_accounting = _source_accounting(document)
            except Exception as exc:
                errors.append(f"source accounting failed: {type(exc).__name__}: {exc}")
            else:
                if validation_record.get("source_accounting") != expected_accounting:
                    errors.append(
                        "validation.source_accounting does not match the independently "
                        "recomputed source-field disposition"
                    )

    canonical_document: Mapping[str, Any] | None = None
    canonical_record = bundle.get("canonical")
    if isinstance(canonical_record, Mapping):
        document = canonical_record.get("document")
        expected = canonical_record.get("sha256")
        if document is not None and expected != canonical_sha256(document):
            errors.append("canonical.sha256 does not match canonical.document")
        if isinstance(document, Mapping):
            canonical_document = document
            if source_document is not None and source_document.get("canonical") != document:
                errors.append("canonical.document does not match source.document.canonical")
            canonical_errors = validate_canonical(dict(document))
            expected_validation = {"valid": not canonical_errors, "errors": canonical_errors}
            if validation_record.get("canonical") != expected_validation:
                errors.append(
                    "validation.canonical does not match independently rerun canonical validation"
                )
            errors.extend(f"canonical.document: {error}" for error in canonical_errors)

    simir_document: Mapping[str, Any] | None = None
    simir_record = bundle.get("simir")
    if isinstance(simir_record, Mapping):
        document = simir_record.get("document")
        expected = simir_record.get("semantic_sha256")
        if isinstance(document, Mapping) and expected != _simir_semantic_sha256(document):
            errors.append("simir.semantic_sha256 does not match timestamp-free simir.document")
        if isinstance(document, Mapping):
            simir_document = document
            simir_errors = validate_simir(dict(document))
            expected_validation = {"valid": not simir_errors, "errors": simir_errors}
            if validation_record.get("simir") != expected_validation:
                errors.append("validation.simir does not match independently rerun SimIR validation")
            errors.extend(f"simir.document: {error}" for error in simir_errors)

            try:
                expected_adapter = _hfss_adapter_assessment(document)
            except Exception as exc:
                errors.append(
                    "HFSS adapter assessment failed during independent validation: "
                    f"{type(exc).__name__}: {exc}"
                )
            else:
                if validation_record.get("hfss_adapter") != expected_adapter:
                    errors.append(
                        "validation.hfss_adapter does not match independently rerun "
                        "HfssPyaedtAdapter assessment and losses"
                    )

    metadata = bundle.get("metadata")
    if isinstance(metadata, Mapping):
        expected = metadata.get("content_sha256")
        if expected != _bundle_content_sha256(bundle):
            errors.append("metadata.content_sha256 does not match timestamp-free bundle content")

    if source_document is not None and canonical_document is not None:
        try:
            _validate_production_profile(source_document, canonical_document)
            _validate_canonical_schema(canonical_document)
        except Exception as exc:
            errors.append(
                "source/canonical production semantic validation failed: "
                f"{type(exc).__name__}: {exc}"
            )

    if canonical_document is not None and simir_document is not None:
        try:
            expected_simir, expected_extraction = _regenerate_embedded_mapping(
                bundle,
                canonical_document,
                source_document,
            )
        except Exception as exc:
            errors.append(
                "canonical-to-SimIR mapping could not be independently regenerated: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            mapping_errors: List[str] = []
            if canonical_json_bytes(simir_document) != canonical_json_bytes(expected_simir):
                mapping_errors.append(
                    "simir.document is not the deterministic solver mapping of canonical.document"
                )
            if validation_record.get("extraction") != expected_extraction:
                mapping_errors.append(
                    "validation.extraction normalizations/losses do not match independently "
                    "regenerated extraction claims"
                )
            expected_mapping_validation = {
                "consistent": not mapping_errors,
                "errors": mapping_errors,
            }
            if validation_record.get("canonical_simir") != expected_mapping_validation:
                errors.append(
                    "validation.canonical_simir does not match independently regenerated mapping"
                )
            errors.extend(mapping_errors)

    return list(dict.fromkeys(errors))


def _hfss_adapter_assessment(simir: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the complete normalized adapter claim for one SimIR document."""

    assessment = HfssPyaedtAdapter().assess(dict(simir))
    record = assessment.to_dict()
    counts = {
        severity: sum(1 for loss in record["losses"] if loss["severity"] == severity)
        for severity in ("info", "warning", "error")
    }
    record["severity_counts"] = counts
    record["compatibility_status"] = (
        "incompatible"
        if not record["compatible"] or counts["error"]
        else "compatible_with_warnings"
        if counts["warning"]
        else "compatible_with_information"
        if counts["info"]
        else "compatible"
    )
    return record


def _extraction_validation_record(
    normalizations: Sequence[Mapping[str, Any]],
    losses: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    severities = {str(loss.get("severity")) for loss in losses}
    status = (
        "complete_with_warnings"
        if "warning" in severities
        else "complete_with_information"
        if "info" in severities
        else "complete"
    )
    return {
        "status": status,
        "normalizations": copy.deepcopy(list(normalizations)),
        "losses": copy.deepcopy(list(losses)),
    }


def _regenerate_embedded_mapping(
    bundle: Mapping[str, Any],
    canonical: Mapping[str, Any],
    source_document: Mapping[str, Any] | None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Regenerate the deterministic mapping without trusting validation claims."""

    source = _require_mapping(bundle, "source")
    metadata = _require_mapping(bundle, "metadata")
    if source_document is None:
        raise CanonicalExtractionError("source.document is required for independent mapping regeneration")
    expected, normalizations, losses = _passive_cuboid_to_simir(
        source_document,
        canonical,
        source_path=_require_string(source, "path", prefix="source"),
        source_sha256=_require_string(source, "sha256", prefix="source"),
        created_at=_require_string(metadata, "created_at", prefix="metadata"),
    )
    return expected, _extraction_validation_record(normalizations, losses)


def extract_hfss_skill(
    source_path: Path | str,
    *,
    created_at: str,
    repo_root: Path | str = REPO_ROOT,
) -> Dict[str, Any]:
    """Read one repository skill file and return a validated extraction bundle."""

    root = Path(repo_root).resolve()
    path = Path(source_path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    try:
        relative_path = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise CanonicalExtractionError(f"source_path must be inside repository root: {path}") from exc
    if not path.is_file():
        raise CanonicalExtractionError(f"HFSS skill profile does not exist: {relative_path}")

    profile = _load_profile_object_strict(
        path.read_bytes(),
        label=f"skill profile {relative_path}",
    )
    return convert_hfss_skill_profile(
        profile,
        source_path=relative_path,
        source_sha256=canonical_sha256(profile),
        created_at=created_at,
    )


def convert_hfss_skill_profile(
    profile: Mapping[str, Any],
    *,
    source_path: str,
    source_sha256: str,
    created_at: str,
) -> Dict[str, Any]:
    """Convert an already-loaded production HFSS skill profile directly to SimIR."""

    if not isinstance(profile, Mapping):
        raise CanonicalExtractionError("skill profile root must be an object")
    profile = copy.deepcopy(dict(profile))
    profile_errors = validate_hfss_skill_profile(profile)
    if profile_errors:
        raise CanonicalExtractionError(
            "HFSS skill profile validation failed: " + "; ".join(profile_errors)
        )

    source_path = _repository_relative_path(source_path)
    if not SHA256_RE.fullmatch(str(source_sha256)):
        raise CanonicalExtractionError("source_sha256 must be a lowercase 64-character SHA-256 digest")
    computed_source_sha256 = canonical_sha256(profile)
    if source_sha256 != computed_source_sha256:
        raise CanonicalExtractionError(
            "source_sha256 must match the canonical sorted/compact hash of the supplied profile"
        )
    normalized_created_at = _normalize_created_at(created_at)
    canonical = copy.deepcopy(_require_mapping(profile, "canonical"))
    _validate_production_profile(profile, canonical)
    _validate_canonical_schema(canonical)

    simir, normalizations, extraction_losses = _passive_cuboid_to_simir(
        profile,
        canonical,
        source_path=source_path,
        source_sha256=source_sha256,
        created_at=normalized_created_at,
    )
    simir_errors = validate_simir(simir)
    if simir_errors:
        raise CanonicalExtractionError("generated SimIR is invalid: " + "; ".join(simir_errors))

    adapter_assessment = _hfss_adapter_assessment(simir)
    error_losses = [
        loss for loss in adapter_assessment["losses"] if loss["severity"] == "error"
    ]
    if error_losses or not adapter_assessment["compatible"]:
        details = "; ".join(f"{loss['code']}: {loss['message']}" for loss in error_losses)
        raise CanonicalExtractionError(f"generated SimIR is not HFSS-compatible: {details}")

    profile_schema_version = _require_string(profile, "profile_schema_version")
    source_record: Dict[str, Any] = {
        "path": source_path,
        "sha256": source_sha256,
        "hash_basis": "metaclaw.canonical-extraction-yaml/2",
        "skill_key": _require_string(profile, "key"),
        "hfss_pattern": SUPPORTED_HFSS_PATTERN,
        "document": copy.deepcopy(profile),
    }
    source_record["profile_schema_version"] = profile_schema_version

    bundle: Dict[str, Any] = {
        "schema": {"name": EXTRACTION_SCHEMA_NAME, "version": EXTRACTION_SCHEMA_VERSION},
        "metadata": {
            "created_at": normalized_created_at,
            "generator": {"name": GENERATOR_NAME, "version": GENERATOR_VERSION},
            "content_sha256": "0" * 64,
        },
        "source": source_record,
        "canonical": {
            "sha256": canonical_sha256(canonical),
            "document": canonical,
        },
        "simir": {
            "semantic_sha256": _simir_semantic_sha256(simir),
            "document": simir,
        },
        "validation": {
            "source_accounting": _source_accounting(profile),
            "canonical": {"valid": True, "errors": []},
            "simir": {"valid": True, "errors": []},
            "hfss_adapter": adapter_assessment,
            "canonical_simir": {"consistent": True, "errors": []},
            "extraction": _extraction_validation_record(normalizations, extraction_losses),
        },
    }
    bundle["metadata"]["content_sha256"] = _bundle_content_sha256(bundle)
    bundle_errors = validate_canonical_extraction(bundle)
    if bundle_errors:
        raise CanonicalExtractionError("generated extraction bundle is invalid: " + "; ".join(bundle_errors))
    return bundle


def _validate_production_profile(profile: Mapping[str, Any], canonical: Mapping[str, Any]) -> None:
    key = _require_string(profile, "key")
    _require_string(profile, "label")
    if _require_string(profile, "catalog_schema_version") != RUNTIME_SKILL_PROFILE_SCHEMA:
        raise CanonicalExtractionError(
            f"catalog_schema_version must be {RUNTIME_SKILL_PROFILE_SCHEMA!r}"
        )
    if _require_string(profile, "profile_schema_version") != "1.0.0":
        raise CanonicalExtractionError("profile_schema_version must be '1.0.0'")
    if _require_string(profile, "status") != "production":
        raise CanonicalExtractionError(f"skill {key!r} is not a production profile")
    if _require_string(profile, "engine") != "hfss":
        raise CanonicalExtractionError(f"skill {key!r} does not select the HFSS engine")
    if profile.get("implemented") is not True:
        raise CanonicalExtractionError(f"skill {key!r} is not marked implemented")
    if profile.get("ui_enabled") is not True:
        raise CanonicalExtractionError(f"skill {key!r} is not UI-enabled")
    if profile.get("author_verified") is not True:
        raise CanonicalExtractionError(f"skill {key!r} is not author-verified")

    engines = profile.get("engines")
    if engines is not None and (not isinstance(engines, list) or "hfss" not in engines):
        raise CanonicalExtractionError("when present, engines must be an array containing 'hfss'")
    if _require_string(profile, "hfss_pattern") != SUPPORTED_HFSS_PATTERN:
        raise CanonicalExtractionError(
            f"unsupported hfss_pattern {profile.get('hfss_pattern')!r}; only {SUPPORTED_HFSS_PATTERN!r} is lowerable"
        )

    physics_domain = _require_string(canonical, "physics_domain")
    if physics_domain not in {"rf", "electromagnetics"}:
        raise CanonicalExtractionError(f"HFSS extraction requires RF/electromagnetics, got {physics_domain!r}")
    if _require_string(canonical, "pattern") != SUPPORTED_CANONICAL_PATTERN:
        raise CanonicalExtractionError(
            f"passive_cuboid requires canonical.pattern='none', got {canonical.get('pattern')!r}"
        )
    pattern_params = _require_mapping(canonical, "pattern_params")
    if pattern_params:
        raise CanonicalExtractionError("passive_cuboid pattern_params must be empty; patterned topology is unsupported")

    flags = _require_mapping(canonical, "design_flags")
    expected_flags = {"transmissive": False, "ground_plane": True, "is_unit_cell": True}
    for field, expected in expected_flags.items():
        if flags.get(field) is not expected:
            raise CanonicalExtractionError(f"canonical.design_flags.{field} must be {expected!r}")

    geometry = _require_mapping(_require_mapping(profile, "hfss"), "geometry", prefix="hfss")
    if _require_string(geometry, "cuboid_origin_mode", prefix="hfss.geometry") != "bottom_at_zero":
        raise CanonicalExtractionError("hfss.geometry.cuboid_origin_mode must be 'bottom_at_zero'")
    _validate_accounted_hfss_fields(profile, canonical)

    _validate_stack(canonical)
    _validate_boundaries(canonical)
    _validate_ports(profile, canonical)
    _validate_frequency_and_defaults(profile, canonical)
    _validate_outputs(profile, canonical)


def _validate_accounted_hfss_fields(
    profile: Mapping[str, Any],
    canonical: Mapping[str, Any],
) -> None:
    """Cross-check every allowed legacy HFSS field against canonical meaning.

    The profile schema closes all four solver-significant subtrees.  This
    function accounts for the few retained compatibility-template fields so
    they cannot disagree with the canonical record while still passing.
    """

    hfss = _require_mapping(profile, "hfss")
    variables = hfss.get("variables")
    if variables is not None and variables != {}:
        raise CanonicalExtractionError("hfss.variables must be empty for passive_cuboid extraction")

    geometry = _require_mapping(hfss, "geometry", prefix="hfss")
    flags = _require_mapping(canonical, "design_flags")
    for field in ("transmissive", "ground_plane"):
        if field in geometry and geometry[field] is not flags[field]:
            raise CanonicalExtractionError(
                f"hfss.geometry.{field} disagrees with canonical.design_flags.{field}"
            )

    legacy_layers = geometry.get("layers")
    if legacy_layers is not None:
        if not isinstance(legacy_layers, list) or len(legacy_layers) != 1:
            raise CanonicalExtractionError("hfss.geometry.layers must contain the one reviewed compatibility template")
        template = _require_mapping_index(legacy_layers, 0, "hfss.geometry.layers")
        expected_scalars = {"repeat": 1, "z_base": "cuboidPositionZ"}
        for field, expected in expected_scalars.items():
            if template.get(field) != expected:
                raise CanonicalExtractionError(
                    f"hfss.geometry.layers[0].{field} must equal {expected!r}"
                )
        if template.get("metal_sides") != [] or template.get("primitives") != []:
            raise CanonicalExtractionError(
                "hfss.geometry.layers[0] cannot add metal_sides or primitives to passive_cuboid"
            )
        substrate = _require_mapping(template, "substrate", prefix="hfss.geometry.layers[0]")
        expected_substrate = {
            "name": "Substrate",
            "origin": ["cuboidPositionX", "cuboidPositionY", "cuboidPositionZ"],
            "sizes": ["cuboidSizeX", "cuboidSizeY", "cuboidSizeZ"],
            "material": "{substrate_material}",
        }
        if dict(substrate) != expected_substrate:
            raise CanonicalExtractionError(
                "hfss.geometry.layers[0].substrate must equal the reviewed canonical-variable template"
            )

    mock_response = hfss.get("mock_response")
    if mock_response is not None:
        mock = _require_mapping(hfss, "mock_response", prefix="hfss")
        _require_positive_number(mock, "q_factor", prefix="hfss.mock_response")
        loss = _require_nonnegative_number(mock, "loss", prefix="hfss.mock_response")
        if loss > 1.0:
            raise CanonicalExtractionError("hfss.mock_response.loss must be <= 1")


def _validate_stack(canonical: Mapping[str, Any]) -> None:
    unit_cell = _require_mapping(canonical, "unit_cell")
    _require_positive_number(unit_cell, "width_mm", prefix="canonical.unit_cell")
    _require_positive_number(unit_cell, "height_mm", prefix="canonical.unit_cell")
    layers = _require_list(canonical, "layers")
    if len(layers) != 2:
        raise CanonicalExtractionError("passive_cuboid requires exactly two full-cell layers: ground then substrate")
    ground = _require_mapping_index(layers, 0, "canonical.layers")
    substrate = _require_mapping_index(layers, 1, "canonical.layers")
    if _require_string(ground, "role", prefix="canonical.layers[0]") != "metal":
        raise CanonicalExtractionError("canonical.layers[0] must be the metal ground layer")
    if _require_string(substrate, "role", prefix="canonical.layers[1]") != "dielectric":
        raise CanonicalExtractionError("canonical.layers[1] must be the dielectric substrate layer")
    for index, layer in enumerate((ground, substrate)):
        prefix = f"canonical.layers[{index}]"
        _require_string(layer, "name", prefix=prefix)
        _require_string(layer, "material", prefix=prefix)
        _require_positive_number(layer, "thickness_mm", prefix=prefix)
    _require_positive_number(substrate, "eps_r", prefix="canonical.layers[1]")
    _require_nonnegative_number(substrate, "loss_tangent", prefix="canonical.layers[1]")
    for index, layer in enumerate((ground, substrate)):
        parametric = layer.get("parametric")
        if parametric is None:
            continue
        if not isinstance(parametric, Mapping):
            raise CanonicalExtractionError(f"canonical.layers[{index}].parametric must be an object")
        if parametric.get("field") != "thickness_mm":
            raise CanonicalExtractionError(
                f"canonical.layers[{index}].parametric supports only field='thickness_mm'"
            )
        minimum = _require_positive_number(parametric, "min", prefix=f"canonical.layers[{index}].parametric")
        maximum = _require_positive_number(parametric, "max", prefix=f"canonical.layers[{index}].parametric")
        nominal = float(layer["thickness_mm"])
        if maximum < minimum or not (minimum <= nominal <= maximum):
            raise CanonicalExtractionError(
                f"canonical.layers[{index}].parametric range must be ordered and contain thickness_mm"
            )
        steps = parametric.get("steps")
        if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool) or steps < 2):
            raise CanonicalExtractionError(f"canonical.layers[{index}].parametric.steps must be an integer >= 2")


def _validate_boundaries(canonical: Mapping[str, Any]) -> None:
    boundaries = _require_mapping(canonical, "boundaries")
    expected = {"xy": "periodic", "z_min": "pec", "z_top": "open"}
    for field, value in expected.items():
        if boundaries.get(field) != value:
            raise CanonicalExtractionError(
                f"unsupported passive_cuboid boundary canonical.boundaries.{field}={boundaries.get(field)!r}; expected {value!r}"
            )


def _validate_ports(profile: Mapping[str, Any], canonical: Mapping[str, Any]) -> None:
    ports = _require_list(canonical, "ports")
    if len(ports) != 1:
        raise CanonicalExtractionError("passive_cuboid requires exactly one two-mode Floquet port definition")
    port = _require_mapping_index(ports, 0, "canonical.ports")
    if _require_string(port, "type", prefix="canonical.ports[0]") != "floquet":
        raise CanonicalExtractionError("canonical.ports[0].type must be 'floquet'")
    if _require_string(port, "location", prefix="canonical.ports[0]") != "top":
        raise CanonicalExtractionError("canonical.ports[0].location must be 'top'")
    deembed_mm = _require_nonnegative_number(port, "deembed_mm", prefix="canonical.ports[0]")
    deembed_ref = _require_string(port, "deembed_ref", prefix="canonical.ports[0]")
    if deembed_ref not in {"cuboid_top", "cuboid_bottom"}:
        raise CanonicalExtractionError(f"unsupported canonical.ports[0].deembed_ref {deembed_ref!r}")

    hfss_ports = _require_mapping(_require_mapping(profile, "hfss"), "ports", prefix="hfss")
    if _require_string(hfss_ports, "mode", prefix="hfss.ports") != "floquet_two_port":
        raise CanonicalExtractionError("hfss.ports.mode must be 'floquet_two_port'")
    backend_deembed = _require_mapping(hfss_ports, "port1_deembed", prefix="hfss.ports")
    if _require_string(backend_deembed, "reference", prefix="hfss.ports.port1_deembed") != deembed_ref:
        raise CanonicalExtractionError("canonical and HFSS de-embedding references disagree")
    backend_offset = _require_nonnegative_number(
        backend_deembed,
        "offset_mm",
        prefix="hfss.ports.port1_deembed",
    )
    if not math.isclose(backend_offset, deembed_mm, rel_tol=0.0, abs_tol=1.0e-12):
        raise CanonicalExtractionError("canonical and HFSS de-embedding distances disagree")
    simulation = _require_mapping(profile, "simulation")
    if simulation.get("force_two_port") is not True:
        raise CanonicalExtractionError("simulation.force_two_port must be true for the two-mode Floquet model")


def _validate_frequency_and_defaults(profile: Mapping[str, Any], canonical: Mapping[str, Any]) -> None:
    frequency = _require_mapping(canonical, "frequency")
    center = _require_positive_number(frequency, "center_ghz", prefix="canonical.frequency")
    has_span = "span_ghz" in frequency
    has_bounds = "start_ghz" in frequency or "stop_ghz" in frequency
    if has_span and has_bounds:
        raise CanonicalExtractionError("frequency must use span_ghz or start_ghz/stop_ghz, not both")
    if has_span:
        span = _require_positive_number(frequency, "span_ghz", prefix="canonical.frequency")
        if center - span / 2.0 <= 0.0:
            raise CanonicalExtractionError("canonical.frequency span reaches a non-positive frequency")
        _require_sweep_contract(frequency)
    elif has_bounds:
        start = _require_positive_number(frequency, "start_ghz", prefix="canonical.frequency")
        stop = _require_positive_number(frequency, "stop_ghz", prefix="canonical.frequency")
        if stop <= start or not (start <= center <= stop):
            raise CanonicalExtractionError("canonical.frequency bounds must be ordered and contain center_ghz")
        _require_sweep_contract(frequency)
    elif "sweep_points" in frequency or "sweep_type" in frequency:
        raise CanonicalExtractionError("sweep_points/sweep_type require span_ghz or start_ghz/stop_ghz")

    defaults = _require_mapping(profile, "defaults")
    comparisons = (
        ("cell_width", _require_positive_number(_require_mapping(canonical, "unit_cell"), "width_mm", prefix="canonical.unit_cell")),
        ("cell_height", _require_positive_number(_require_mapping(canonical, "unit_cell"), "height_mm", prefix="canonical.unit_cell")),
        ("frequency_ghz", center),
    )
    for field, expected in comparisons:
        actual = _require_positive_number(defaults, field, prefix="defaults")
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise CanonicalExtractionError(f"defaults.{field} disagrees with canonical data")
    layers = _require_list(canonical, "layers")
    ground = _require_mapping_index(layers, 0, "canonical.layers")
    substrate = _require_mapping_index(layers, 1, "canonical.layers")
    exact_strings = (
        ("substrate_material", _require_string(substrate, "material", prefix="canonical.layers[1]")),
        ("metal_material", _require_string(ground, "material", prefix="canonical.layers[0]")),
    )
    for field, expected in exact_strings:
        if _require_string(defaults, field, prefix="defaults") != expected:
            raise CanonicalExtractionError(f"defaults.{field} disagrees with canonical data")
    numeric_fields = (
        ("substrate_thickness", _require_positive_number(substrate, "thickness_mm", prefix="canonical.layers[1]")),
        ("substrate_er", _require_positive_number(substrate, "eps_r", prefix="canonical.layers[1]")),
    )
    for field, expected in numeric_fields:
        actual = _require_positive_number(defaults, field, prefix="defaults")
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise CanonicalExtractionError(f"defaults.{field} disagrees with canonical data")
    default_loss = _require_nonnegative_number(defaults, "substrate_loss_tangent", prefix="defaults")
    canonical_loss = _require_nonnegative_number(substrate, "loss_tangent", prefix="canonical.layers[1]")
    if not math.isclose(default_loss, canonical_loss, rel_tol=0.0, abs_tol=1.0e-12):
        raise CanonicalExtractionError("defaults.substrate_loss_tangent disagrees with canonical data")


def _require_sweep_contract(frequency: Mapping[str, Any]) -> None:
    points = frequency.get("sweep_points")
    if not isinstance(points, int) or isinstance(points, bool) or points < 2:
        raise CanonicalExtractionError("canonical.frequency.sweep_points must be an integer >= 2 for a band sweep")
    sweep_type = frequency.get("sweep_type")
    if sweep_type not in {"Discrete", "Fast", "Interpolating"}:
        raise CanonicalExtractionError(
            "canonical.frequency.sweep_type must be Discrete, Fast, or Interpolating for a band sweep"
        )


def _validate_outputs(profile: Mapping[str, Any], canonical: Mapping[str, Any]) -> None:
    outputs = _require_list(canonical, "outputs")
    if not outputs:
        raise CanonicalExtractionError("canonical.outputs must not be empty")
    if len(set(outputs)) != len(outputs):
        raise CanonicalExtractionError("canonical.outputs must not contain duplicates")
    unsupported = [item for item in outputs if item not in SUPPORTED_OUTPUTS]
    if unsupported:
        raise CanonicalExtractionError(f"unsupported passive_cuboid output(s): {unsupported!r}")
    report_terms = _require_list(_require_mapping(profile, "simulation"), "report_terms", prefix="simulation")
    if report_terms != outputs:
        raise CanonicalExtractionError("simulation.report_terms must exactly match canonical.outputs in order")


def _passive_cuboid_to_simir(
    profile: Mapping[str, Any],
    canonical: Mapping[str, Any],
    *,
    source_path: str,
    source_sha256: str,
    created_at: str,
) -> tuple[Dict[str, Any], List[Dict[str, str]], List[Dict[str, Any]]]:
    key = _require_string(profile, "key")
    label = _require_string(profile, "label")
    unit_cell = _require_mapping(canonical, "unit_cell")
    width = float(unit_cell["width_mm"])
    height = float(unit_cell["height_mm"])
    layers = _require_list(canonical, "layers")
    frequency = _require_mapping(canonical, "frequency")
    center = float(frequency["center_ghz"])
    source_ref = {
        "id": "source_skill_profile",
        "kind": "local_file",
        "label": f"MetaClaw HFSS skill profile {key}",
        "uri": source_path,
        "sha256": source_sha256,
    }

    frames: List[Dict[str, Any]] = [world_frame()]
    nodes: List[Dict[str, Any]] = []
    relations: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    material_records: Dict[str, Dict[str, Any]] = {}
    used_ids: set[str] = set()
    z_cursor = 0.0
    previous_node_id = ""
    normalizations: List[Dict[str, str]] = []
    extraction_losses: List[Dict[str, Any]] = []

    for index, _ in enumerate(layers):
        layer = _require_mapping_index(layers, index, "canonical.layers")
        layer_name = _require_string(layer, "name", prefix=f"canonical.layers[{index}]")
        layer_slug = stable_id(layer_name)
        if layer_slug in used_ids:
            raise CanonicalExtractionError(f"layer names collide after ID normalization: {layer_name!r}")
        used_ids.add(layer_slug)
        thickness = float(layer["thickness_mm"])
        frame_id = f"frame_{layer_slug}"
        node_id = f"node_{layer_slug}"
        material_id = _material_id_for_layer(layer)
        material = _material_record(layer, source_ref)
        existing = material_records.get(material_id)
        if existing is not None and canonical_json_bytes(existing) != canonical_json_bytes(material):
            raise CanonicalExtractionError(
                f"material {layer.get('material')!r} has conflicting properties across layers"
            )
        if existing is None:
            material_records[material_id] = material
            materials.append(material)

        center_z = z_cursor + thickness / 2.0
        frames.append(
            {
                "id": frame_id,
                "parent": "world",
                "transform": identity_transform(translation=[0.0, 0.0, center_z]),
            }
        )
        role = str(layer["role"])
        node: Dict[str, Any] = {
                "id": node_id,
                "kind": "object",
                "label": layer_name,
                "semantic_tags": ["unit_cell_layer", role, "ground_plane" if index == 0 else "substrate"],
                "frame": frame_id,
                "geometry": {
                    "kind": "box",
                    "parameters": {"size": [width, height, thickness]},
                    "bounds": [width, height, thickness],
                },
                "material_slots": [
                    {
                        "slot": "body",
                        "material_id": material_id,
                        "thickness": make_quantity(thickness, "mm"),
                    }
                ],
                "source_path": f"canonical.layers[{index}]",
            }
        if isinstance(layer.get("parametric"), Mapping):
            node["parameterization"] = {
                "thickness_mm": copy.deepcopy(dict(layer["parametric"])),
                "nominal_value": thickness,
                "unit": "mm",
            }
            extraction_losses.append(
                {
                    "path": f"canonical.layers[{index}].parametric",
                    "severity": "warning",
                    "code": "hfss_parameter_sweep_not_lowered",
                    "message": (
                        "The design-variable range is preserved on the SimIR node, but the current HFSS adapter "
                        "runs only the nominal layer thickness."
                    ),
                    "unsupported_value": copy.deepcopy(dict(layer["parametric"])),
                    "recommended_action": (
                        "Add an explicit HFSS Optimetrics/parameter-sweep contract before treating the extracted "
                        "artifact as a swept study."
                    ),
                }
            )
        nodes.append(node)
        if previous_node_id:
            relations.append(
                {
                    "id": f"rel_{node_id}_on_{previous_node_id}",
                    "kind": "layered_on",
                    "source": node_id,
                    "target": previous_node_id,
                }
            )
        previous_node_id = node_id
        z_cursor += thickness

    port = _require_mapping_index(_require_list(canonical, "ports"), 0, "canonical.ports")
    waveform = {
        "location": "top",
        "modes": 2,
        "deembed_distance": make_quantity(float(port["deembed_mm"]), "mm"),
        "renormalize": True,
        "offset_wavelengths": 0.25,
    }
    excitations = [
        {
            "id": "excitation_floquet_top",
            "kind": "floquet_port",
            "frame": "world",
            "frequency": make_quantity(center, "GHz"),
            "waveform": waveform,
            "source_semantics": {
                "canonical_path": "canonical.ports[0]",
                "deembed_ref": str(port["deembed_ref"]),
            },
        }
    ]
    normalizations.extend(
        [
            {
                "target": "simir.excitations[0].waveform.modes",
                "source": "hfss.ports.mode=floquet_two_port",
                "rule": "two-mode Floquet port maps to modes=2",
            },
            {
                "target": "simir.excitations[0].waveform.renormalize",
                "source": "extractor policy hfss_passive_cuboid/1.0",
                "rule": "emit the PyAEDT default explicitly as true",
            },
            {
                "target": "simir.excitations[0].waveform.offset_wavelengths",
                "source": "extractor policy hfss_passive_cuboid/1.0",
                "rule": "emit the adapter's solver-domain air offset explicitly as 0.25 wavelength",
            },
        ]
    )

    boundaries = [
        {
            "id": "boundary_periodic_xy",
            "kind": "periodic",
            "target": "domain",
            "properties": {"axes": ["x", "y"]},
            "source_path": "canonical.boundaries.xy",
        },
        {
            "id": "boundary_pec_z_min",
            "kind": "pec",
            "target": nodes[0]["id"],
            "properties": {"side": "z_min"},
            "source_path": "canonical.boundaries.z_min",
        },
        {
            "id": "boundary_open_z_top",
            "kind": "radiation",
            "target": "domain",
            "properties": {"side": "z_top"},
            "source_path": "canonical.boundaries.z_top",
        },
    ]

    sweep_name = "OperatingBand"
    study: Dict[str, Any] = {
        "id": f"study_{stable_id(key)}_frequency_domain",
        "kind": "fem_frequency_domain",
        "target_nodes": [node["id"] for node in nodes],
        "frequency": make_quantity(center, "GHz"),
        "solver_hints": {
            "preferred_target": "hfss",
            "hfss_solution_type": "Modal",
        },
        "outputs": [],
    }
    sweep = _frequency_sweep(frequency, sweep_name)
    if sweep is not None:
        study["frequency_sweeps"] = [sweep]
    setup_sweep = sweep_name if sweep is not None else "LastAdaptive"
    for output_index, output in enumerate(_require_list(canonical, "outputs")):
        expression = SUPPORTED_OUTPUTS[str(output)]
        report_name = f"MetaClaw_{stable_id(key)}_{output}"
        study["outputs"].append(
            {
                "kind": "s_parameters",
                "target": str(output),
                "format": "csv",
                "properties": {
                    "expression": expression,
                    "report_name": report_name,
                    "setup_sweep": setup_sweep,
                    "report_category": "modal_solution",
                    "primary_sweep": "Freq",
                },
                "source_path": f"canonical.outputs[{output_index}]",
            }
        )
        normalizations.append(
            {
                "target": f"simir.studies[0].outputs[{len(study['outputs']) - 1}].format",
                "source": f"canonical output {output}",
                "rule": "represent the requested S-parameter as an explicit solved HFSS CSV report",
            }
        )
    normalizations.append(
        {
            "target": "simir.studies[0].solver_hints.hfss_solution_type",
            "source": "hfss.ports.mode=floquet_two_port",
            "rule": "two-mode Floquet profile requires HFSS Modal solution type",
        }
    )

    return (
        {
            "schema": {"name": "metaclaw.simir", "version": "0.1"},
            "metadata": {
                "id": f"hfss_skill_{stable_id(key)}",
                "created_at": created_at,
                "intent": {
                    "task_type": "ris_optimization",
                    "summary": str(profile.get("description") or f"HFSS passive cuboid model for {label}"),
                    "audience": "engineer",
                    "metrics": [str(item) for item in canonical["outputs"]],
                },
                "source_refs": [source_ref],
            },
            "units": {
                "length": "mm",
                "frequency": "GHz",
                "time": "ns",
                "temperature": "K",
                "angle": "deg",
                "coordinate_system": "right_handed_z_up",
            },
            "frames": frames,
            "materials": materials,
            "nodes": nodes,
            "relations": relations,
            "excitations": excitations,
            "sensors": [],
            "boundaries": boundaries,
            "studies": [study],
            "adapter_policy": {
                "preferred_targets": ["hfss", "ansys_aedt"],
                "accuracy_mode": "engineering",
                "require_loss_report": True,
                "allow_surrogates": False,
            },
        },
        normalizations,
        extraction_losses,
    )


def _frequency_sweep(frequency: Mapping[str, Any], name: str) -> Dict[str, Any] | None:
    if "span_ghz" in frequency:
        center = float(frequency["center_ghz"])
        span = float(frequency["span_ghz"])
        start, stop = center - span / 2.0, center + span / 2.0
    elif "start_ghz" in frequency or "stop_ghz" in frequency:
        start, stop = float(frequency["start_ghz"]), float(frequency["stop_ghz"])
    else:
        return None
    return {
        "id": "sweep_operating_band",
        "name": name,
        "type": "linear_count",
        "sweep_type": str(frequency["sweep_type"]),
        "start": make_quantity(start, "GHz"),
        "stop": make_quantity(stop, "GHz"),
        "points": int(frequency["sweep_points"]),
        "save_fields": False,
        "save_rad_fields": False,
    }


def _material_id_for_layer(layer: Mapping[str, Any]) -> str:
    return stable_id(_require_string(layer, "material"), prefix="mat")


def _material_record(layer: Mapping[str, Any], source_ref: Mapping[str, Any]) -> Dict[str, Any]:
    material_name = _require_string(layer, "material")
    role = _require_string(layer, "role")
    em: Dict[str, Any] = {}
    property_map = (
        ("eps_r", "relative_permittivity", ""),
        ("mu_r", "relative_permeability", ""),
        ("loss_tangent", "loss_tangent", ""),
        ("sigma_S_m", "conductivity", "S/m"),
    )
    for source_key, target_key, unit in property_map:
        if source_key not in layer:
            continue
        value = layer[source_key]
        if not _is_finite_number(value) or float(value) < 0.0:
            raise CanonicalExtractionError(f"material property {source_key} must be a finite non-negative number")
        em[target_key] = make_property(
            float(value),
            unit,
            source_ref=str(source_ref["id"]),
        )
    if role == "dielectric" and "relative_permittivity" not in em:
        raise CanonicalExtractionError("dielectric layers require explicit eps_r")
    if role == "metal" and "conductivity" not in em and material_name.casefold() not in HFSS_NATIVE_CONDUCTORS:
        raise CanonicalExtractionError(
            f"metal material {material_name!r} requires explicit sigma_S_m or a reviewed HFSS native-material mapping"
        )
    return {
        "id": _material_id_for_layer(layer),
        "name": material_name,
        "aliases": [material_name],
        "domains": {"em": em},
        "composition": [],
        "provenance": [dict(source_ref)],
        "backend_names": {"hfss": material_name, "ansys_aedt": material_name},
        "resolution": {
            "kind": "backend_native_name",
            "note": "Material name is explicit in the source profile; no library-property inference was applied.",
        },
    }


def _validate_canonical_schema(canonical: Mapping[str, Any]) -> None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise CanonicalExtractionError("jsonschema is required for canonical extraction") from exc
    schema = yaml_io.read_yaml(CANONICAL_SCHEMA_PATH)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(canonical), key=lambda item: list(item.path))
    if errors:
        messages = []
        for error in errors:
            path = ".".join(str(item) for item in error.path)
            messages.append(f"{path}: {error.message}" if path else error.message)
        raise CanonicalExtractionError("canonical schema validation failed: " + "; ".join(messages))


def _simir_semantic_sha256(simir: Mapping[str, Any]) -> str:
    return canonical_sha256(_without_timestamps(simir))


def _bundle_content_sha256(bundle: Mapping[str, Any]) -> str:
    basis = copy.deepcopy(dict(bundle))
    metadata = basis.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("content_sha256", None)
    canonical_record = basis.get("canonical")
    if isinstance(canonical_record, dict):
        canonical_record.pop("sha256", None)
    simir_record = basis.get("simir")
    if isinstance(simir_record, dict):
        simir_record.pop("semantic_sha256", None)
    return canonical_sha256(_without_timestamps(basis))


def _without_timestamps(value: Any) -> Any:
    temporal_keys = {"created_at", "updated_at", "checked_at", "timestamp"}
    if isinstance(value, Mapping):
        return {
            str(key): _without_timestamps(item)
            for key, item in value.items()
            if str(key) not in temporal_keys
        }
    if isinstance(value, list):
        return [_without_timestamps(item) for item in value]
    return copy.deepcopy(value)


def _normalize_created_at(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CanonicalExtractionError("created_at must be an explicit RFC 3339 timestamp")
    candidate = value.strip()
    parse_value = candidate[:-1] + "+00:00" if candidate.endswith("Z") else candidate
    try:
        parsed = datetime.fromisoformat(parse_value)
    except ValueError as exc:
        raise CanonicalExtractionError(f"created_at is not an RFC 3339 timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CanonicalExtractionError("created_at must include a UTC offset or Z suffix")
    normalized = parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat()
    return normalized.replace("+00:00", "Z")


def _repository_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CanonicalExtractionError("source_path must be a non-empty repository-relative path")
    if "\\" in value or re.match(r"^[A-Za-z]:", value) or value.startswith("/") or "://" in value:
        raise CanonicalExtractionError("source_path must use a normalized repository-relative POSIX path")
    path = PurePosixPath(value)
    if path.as_posix() != value or any(part in {"", ".", ".."} for part in path.parts):
        raise CanonicalExtractionError("source_path cannot contain empty, '.', or '..' segments")
    return path.as_posix()


def _require_mapping(record: Mapping[str, Any], key: str, *, prefix: str = "") -> Mapping[str, Any]:
    value = record.get(key)
    path = f"{prefix}.{key}" if prefix else key
    if not isinstance(value, Mapping):
        raise CanonicalExtractionError(f"{path} must be an object")
    return value


def _require_list(record: Mapping[str, Any], key: str, *, prefix: str = "") -> List[Any]:
    value = record.get(key)
    path = f"{prefix}.{key}" if prefix else key
    if not isinstance(value, list):
        raise CanonicalExtractionError(f"{path} must be an array")
    return value


def _require_mapping_index(values: Sequence[Any], index: int, prefix: str) -> Mapping[str, Any]:
    value = values[index]
    if not isinstance(value, Mapping):
        raise CanonicalExtractionError(f"{prefix}[{index}] must be an object")
    return value


def _require_string(record: Mapping[str, Any], key: str, *, prefix: str = "") -> str:
    value = record.get(key)
    path = f"{prefix}.{key}" if prefix else key
    if not isinstance(value, str) or not value.strip():
        raise CanonicalExtractionError(f"{path} must be a non-empty string")
    return value.strip()


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_positive_number(record: Mapping[str, Any], key: str, *, prefix: str = "") -> float:
    value = record.get(key)
    path = f"{prefix}.{key}" if prefix else key
    if not _is_finite_number(value) or float(value) <= 0.0:
        raise CanonicalExtractionError(f"{path} must be a finite positive number")
    return float(value)


def _require_nonnegative_number(record: Mapping[str, Any], key: str, *, prefix: str = "") -> float:
    value = record.get(key)
    path = f"{prefix}.{key}" if prefix else key
    if not _is_finite_number(value) or float(value) < 0.0:
        raise CanonicalExtractionError(f"{path} must be a finite non-negative number")
    return float(value)
