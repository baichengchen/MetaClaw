from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from metaclaw_core import yaml_io


REPO_ROOT = Path(__file__).resolve().parents[3]
MATERIAL_LIBRARY_SCHEMA_PATH = Path(__file__).with_name("material_library.schema.yaml")
DEFAULT_LIBRARY_PATH = REPO_ROOT / ".metaclaw" / "materials" / "material_library.yaml"
SCHEMA_VERSION = "metaclaw.material-library/0.1"
DOMAIN_NAMES = ("em", "optical", "thermal", "mechanical", "acoustic", "biological")
FREQUENCY_UNITS_HZ = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
    "thz": 1.0e12,
}


class MaterialLibraryError(RuntimeError):
    """Base exception for material library failures."""


class MaterialValidationError(MaterialLibraryError, ValueError):
    """Raised when a material library payload is not schema or semantically valid."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("Material library validation failed: " + "; ".join(self.errors))


class MaterialLookupError(MaterialLibraryError, LookupError):
    """Raised when a material cannot be resolved deterministically."""


@dataclass(frozen=True)
class MaterialRecord:
    payload: Mapping[str, Any]

    @property
    def id(self) -> str:
        return str(self.payload.get("id", ""))

    @property
    def name(self) -> str:
        return str(self.payload.get("name", ""))

    @property
    def material_class(self) -> str:
        return str(self.payload.get("class", "unknown"))

    @property
    def aliases(self) -> List[str]:
        aliases = self.payload.get("aliases", [])
        return [str(item) for item in aliases] if isinstance(aliases, list) else []

    def domain(self, domain_name: str) -> Mapping[str, Any]:
        value = self.payload.get(domain_name)
        return value if isinstance(value, Mapping) else {}

    def has_domain(self, domain_name: str) -> bool:
        return bool(self.domain(domain_name))


@dataclass(frozen=True)
class MaterialSearchResult:
    material: MaterialRecord
    score: float
    matched_fields: List[str]


@dataclass(frozen=True)
class MaterialFrequencySearchResult:
    material: MaterialRecord
    score: float
    matched_fields: List[str]
    covering_properties: List[Mapping[str, Any]]


def normalize_material_key(value: Any) -> str:
    """Normalize IDs, names, and aliases into a deterministic lookup key."""

    text = str(value or "").casefold().strip()
    return re.sub(r"[^a-z0-9]+", "", text)


def create_empty_library_payload() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "sources": [],
        "materials": [],
    }


def _read_yaml(path: Path) -> Any:
    try:
        return yaml_io.read_yaml(path)
    except (OSError, yaml_io.YamlError) as exc:
        raise MaterialLibraryError(f"Could not read bounded YAML library data: {path}") from exc


def _load_schema(schema_path: Path = MATERIAL_LIBRARY_SCHEMA_PATH) -> Mapping[str, Any]:
    payload = _read_yaml(schema_path)
    if not isinstance(payload, Mapping):
        raise MaterialLibraryError(f"Material schema must be a YAML mapping: {schema_path}")
    return payload


def validate_library_payload(payload: Mapping[str, Any], *, schema_path: Path = MATERIAL_LIBRARY_SCHEMA_PATH) -> None:
    errors: List[str] = []
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except Exception as exc:  # pragma: no cover - depends on runtime packaging
        raise MaterialValidationError(
            ["The `jsonschema` package is required for material library validation."]
        ) from exc

    schema = _load_schema(schema_path)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    for error in sorted(validator.iter_errors(payload), key=lambda item: list(item.absolute_path)):
        path = ".".join(str(part) for part in error.absolute_path) or "$"
        errors.append(f"{path}: {error.message}")

    errors.extend(_semantic_errors(payload))
    if errors:
        raise MaterialValidationError(errors)


def _semantic_errors(payload: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")

    sources = payload.get("sources", [])
    materials = payload.get("materials", [])
    if not isinstance(sources, list):
        sources = []
    if not isinstance(materials, list):
        materials = []

    source_ids: Dict[str, int] = {}
    for index, source in enumerate(sources):
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("id", "")).strip()
        if not source_id:
            errors.append(f"sources[{index}].id must not be empty")
        elif source_id in source_ids:
            errors.append(f"duplicate source id {source_id!r} at sources[{index}]")
        else:
            source_ids[source_id] = index

    material_ids: Dict[str, int] = {}
    lookup_keys: Dict[str, str] = {}
    for index, material in enumerate(materials):
        if not isinstance(material, Mapping):
            continue
        material_id = str(material.get("id", "")).strip()
        if not material_id:
            errors.append(f"materials[{index}].id must not be empty")
            continue
        if material_id in material_ids:
            errors.append(f"duplicate material id {material_id!r} at materials[{index}]")
        else:
            material_ids[material_id] = index

        for label in _lookup_labels(material):
            key = normalize_material_key(label)
            if not key:
                continue
            existing_id = lookup_keys.get(key)
            if existing_id and existing_id != material_id:
                errors.append(f"lookup key {label!r} maps to both {existing_id!r} and {material_id!r}")
            else:
                lookup_keys[key] = material_id

    known_sources = set(source_ids)
    known_materials = set(material_ids)
    for index, material in enumerate(materials):
        if not isinstance(material, Mapping):
            continue
        material_id = str(material.get("id", "")).strip() or f"materials[{index}]"
        provenance = material.get("provenance", {})
        source_refs = provenance.get("source_ids", []) if isinstance(provenance, Mapping) else []
        if not source_refs:
            errors.append(f"{material_id}: provenance.source_ids must contain at least one source id")
        elif isinstance(source_refs, list):
            for source_id in source_refs:
                if source_id not in known_sources:
                    errors.append(f"{material_id}: provenance references unknown source {source_id!r}")
        errors.extend(_composition_errors(material, material_id, known_materials))

    return errors


def _lookup_labels(material: Mapping[str, Any]) -> Iterable[str]:
    yield str(material.get("id", ""))
    yield str(material.get("name", ""))
    aliases = material.get("aliases", [])
    if isinstance(aliases, list):
        for alias in aliases:
            yield str(alias)


def _composition_errors(material: Mapping[str, Any], material_id: str, known_materials: set[str]) -> List[str]:
    errors: List[str] = []
    composition = material.get("composition")
    if not isinstance(composition, Mapping):
        return errors

    components = composition.get("components", [])
    if isinstance(components, list):
        total_fraction = 0.0
        for index, component in enumerate(components):
            if not isinstance(component, Mapping):
                continue
            child_id = str(component.get("material_id", "")).strip()
            if child_id == material_id:
                errors.append(f"{material_id}: composition.components[{index}] must not reference itself")
            elif child_id and child_id not in known_materials:
                errors.append(f"{material_id}: composition.components[{index}] references unknown material {child_id!r}")
            fraction = component.get("fraction")
            if isinstance(fraction, (int, float)):
                total_fraction += float(fraction)
                if fraction < 0 or fraction > 1:
                    errors.append(f"{material_id}: composition.components[{index}].fraction must be between 0 and 1")
        if total_fraction > 1.000001:
            errors.append(f"{material_id}: composition component fractions sum to {total_fraction:.6g}, above 1")

    layers = composition.get("layer_stack", [])
    if isinstance(layers, list):
        for index, layer in enumerate(layers):
            if not isinstance(layer, Mapping):
                continue
            child_id = str(layer.get("material_id", "")).strip()
            if child_id == material_id:
                errors.append(f"{material_id}: composition.layer_stack[{index}] must not reference itself")
            elif child_id and child_id not in known_materials:
                errors.append(f"{material_id}: composition.layer_stack[{index}] references unknown material {child_id!r}")
            thickness = layer.get("thickness")
            if isinstance(thickness, Mapping):
                value = thickness.get("value")
                if isinstance(value, (int, float)) and value <= 0:
                    errors.append(f"{material_id}: composition.layer_stack[{index}].thickness.value must be positive")
    return errors


class MaterialLibraryStore:
    """Schema-backed local store with deterministic alias lookup and search."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        path: Optional[Path] = None,
        schema_path: Path = MATERIAL_LIBRARY_SCHEMA_PATH,
        validate: bool = True,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.schema_path = Path(schema_path)
        self._payload: Dict[str, Any] = copy.deepcopy(dict(payload))
        if validate:
            validate_library_payload(self._payload, schema_path=self.schema_path)
        self._records = self._build_records()
        self._lookup = self._build_lookup()

    @classmethod
    def load(cls, path: Path, *, schema_path: Path = MATERIAL_LIBRARY_SCHEMA_PATH, validate: bool = True) -> "MaterialLibraryStore":
        path = Path(path)
        if path.suffix.lower() not in {".yaml", ".yml"}:
            raise MaterialLibraryError("Canonical material libraries use YAML; use import_legacy_json for an old JSON library.")
        payload = _read_yaml(path)
        if not isinstance(payload, Mapping):
            raise MaterialLibraryError(f"Material library must be a YAML mapping: {path}")
        return cls(payload, path=Path(path), schema_path=schema_path, validate=validate)

    @classmethod
    def import_legacy_json(cls, source_path: Path, target_path: Path, *, schema_path: Path = MATERIAL_LIBRARY_SCHEMA_PATH) -> "MaterialLibraryStore":
        """Explicit one-way import; validate, preserve source and create YAML once."""
        source_path, target_path = Path(source_path), Path(target_path)
        if source_path.suffix.lower() != ".json":
            raise MaterialLibraryError("Legacy import requires an explicit .json source.")
        payload = _read_yaml(source_path)  # JSON flow syntax uses the same strict owned reader.
        if not isinstance(payload, Mapping):
            raise MaterialLibraryError("Legacy material library must contain a mapping.")
        store = cls(payload, path=target_path, schema_path=schema_path)
        yaml_io.write_yaml(target_path, store.payload, sort_keys=True)
        return store

    @classmethod
    def empty(cls, *, path: Optional[Path] = None, schema_path: Path = MATERIAL_LIBRARY_SCHEMA_PATH) -> "MaterialLibraryStore":
        return cls(create_empty_library_payload(), path=path, schema_path=schema_path)

    @property
    def payload(self) -> Dict[str, Any]:
        return copy.deepcopy(self._payload)

    @property
    def materials(self) -> List[MaterialRecord]:
        return list(self._records.values())

    @property
    def sources(self) -> List[Mapping[str, Any]]:
        sources = self._payload.get("sources", [])
        return copy.deepcopy(sources) if isinstance(sources, list) else []

    def material_ids(self) -> List[str]:
        return list(self._records.keys())

    def get(self, material_id: str) -> MaterialRecord:
        try:
            return self._records[str(material_id)]
        except KeyError as exc:
            raise MaterialLookupError(f"Unknown material id: {material_id}") from exc

    def resolve(self, query: str, *, required_domains: Optional[Sequence[str]] = None) -> MaterialRecord:
        key = normalize_material_key(query)
        material_id = self._lookup.get(key)
        if material_id:
            record = self._records[material_id]
            self._check_required_domains(record, required_domains)
            return record

        suggestions = self.search(query, limit=3, required_domains=required_domains)
        suffix = ""
        if suggestions:
            suffix = "; nearest matches: " + ", ".join(item.material.id for item in suggestions)
        raise MaterialLookupError(f"Could not resolve material {query!r}{suffix}")

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        required_domains: Optional[Sequence[str]] = None,
    ) -> List[MaterialSearchResult]:
        key = normalize_material_key(query)
        text = str(query or "").casefold().strip()
        results: List[MaterialSearchResult] = []
        for record in self._records.values():
            if not self._has_required_domains(record, required_domains):
                continue
            score = 0.0
            matched: List[str] = []
            for label, weight, field_name in self._weighted_labels(record):
                label_key = normalize_material_key(label)
                label_text = str(label or "").casefold()
                if key and label_key == key:
                    score = max(score, weight)
                    matched.append(field_name)
                elif key and (key in label_key or label_key in key):
                    score = max(score, weight * 0.65)
                    matched.append(field_name)
                elif text and text in label_text:
                    score = max(score, weight * 0.5)
                    matched.append(field_name)
            if score > 0:
                results.append(MaterialSearchResult(record, score, sorted(set(matched))))
        results.sort(key=lambda item: (-item.score, item.material.id))
        return results[: max(0, int(limit))]

    def search_frequency_compatible(
        self,
        query: str,
        *,
        start_hz: float,
        stop_hz: float,
        limit: int = 20,
        required_domains: Optional[Sequence[str]] = ("em",),
        property_names: Optional[Sequence[str]] = None,
    ) -> List[MaterialFrequencySearchResult]:
        """Search for records with explicit property ranges covering a frequency request."""

        if start_hz < 0 or stop_hz < 0:
            raise MaterialLookupError("Requested frequency bounds must be non-negative.")
        request_start = min(float(start_hz), float(stop_hz))
        request_stop = max(float(start_hz), float(stop_hz))

        candidates = self.search(
            query,
            limit=max(int(limit) * 5, 20),
            required_domains=required_domains,
        )
        results: List[MaterialFrequencySearchResult] = []
        for candidate in candidates:
            covering = self._covering_frequency_properties(
                candidate.material,
                request_start,
                request_stop,
                property_names=property_names,
            )
            if not covering:
                continue
            results.append(
                MaterialFrequencySearchResult(
                    material=candidate.material,
                    score=candidate.score + min(5.0, len(covering)),
                    matched_fields=list(candidate.matched_fields),
                    covering_properties=covering,
                )
            )
        results.sort(key=lambda item: (-item.score, item.material.id))
        return results[: max(0, int(limit))]

    def upsert_material(self, material: Mapping[str, Any]) -> MaterialRecord:
        material_id = str(material.get("id", "")).strip()
        if not material_id:
            raise MaterialValidationError(["material.id must not be empty"])
        updated = self.payload
        materials = updated.setdefault("materials", [])
        if not isinstance(materials, list):
            raise MaterialValidationError(["materials must be an array"])

        replacement = copy.deepcopy(dict(material))
        for index, existing in enumerate(materials):
            if isinstance(existing, Mapping) and existing.get("id") == material_id:
                materials[index] = replacement
                break
        else:
            materials.append(replacement)

        validate_library_payload(updated, schema_path=self.schema_path)
        self._payload = updated
        self._records = self._build_records()
        self._lookup = self._build_lookup()
        return self._records[material_id]

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path or self.path or DEFAULT_LIBRARY_PATH)
        validate_library_payload(self._payload, schema_path=self.schema_path)
        yaml_io.write_yaml(target, self._payload, overwrite=True, sort_keys=True)
        self.path = target
        return target

    def _build_records(self) -> Dict[str, MaterialRecord]:
        records: Dict[str, MaterialRecord] = {}
        materials = self._payload.get("materials", [])
        if not isinstance(materials, list):
            return records
        for material in materials:
            if isinstance(material, Mapping):
                records[str(material.get("id", ""))] = MaterialRecord(copy.deepcopy(dict(material)))
        return records

    def _build_lookup(self) -> Dict[str, str]:
        lookup: Dict[str, str] = {}
        for record in self._records.values():
            for label in _lookup_labels(record.payload):
                key = normalize_material_key(label)
                if key:
                    lookup[key] = record.id
        return lookup

    def _check_required_domains(self, record: MaterialRecord, required_domains: Optional[Sequence[str]]) -> None:
        missing = [domain for domain in required_domains or [] if not record.has_domain(domain)]
        if missing:
            raise MaterialLookupError(f"Material {record.id!r} lacks required domains: {', '.join(missing)}")

    def _has_required_domains(self, record: MaterialRecord, required_domains: Optional[Sequence[str]]) -> bool:
        return all(record.has_domain(domain) for domain in required_domains or [])

    def _weighted_labels(self, record: MaterialRecord) -> Iterable[tuple[str, float, str]]:
        yield record.id, 100.0, "id"
        yield record.name, 95.0, "name"
        for alias in record.aliases:
            yield alias, 90.0, "alias"
        yield record.material_class, 35.0, "class"

    def _covering_frequency_properties(
        self,
        record: MaterialRecord,
        request_start_hz: float,
        request_stop_hz: float,
        *,
        property_names: Optional[Sequence[str]],
    ) -> List[Mapping[str, Any]]:
        em_domain = record.domain("em")
        if not em_domain:
            return []
        wanted = {str(name) for name in property_names or [] if str(name)}
        covering: List[Mapping[str, Any]] = []
        for property_name, property_payload in sorted(em_domain.items()):
            if wanted and property_name not in wanted:
                continue
            if not isinstance(property_payload, Mapping):
                continue
            for range_payload, bounds in _frequency_valid_ranges_hz(property_payload):
                range_start_hz, range_stop_hz = bounds
                if range_start_hz <= request_start_hz and request_stop_hz <= range_stop_hz:
                    covering.append(
                        {
                            "domain": "em",
                            "property_name": str(property_name),
                            "valid_range": copy.deepcopy(dict(range_payload)),
                            "valid_start_hz": range_start_hz,
                            "valid_stop_hz": range_stop_hz,
                        }
                    )
        return covering


def _frequency_valid_ranges_hz(property_payload: Mapping[str, Any]) -> List[tuple[Mapping[str, Any], tuple[float, float]]]:
    ranges = property_payload.get("valid_ranges", [])
    if not isinstance(ranges, list):
        return []
    result: List[tuple[Mapping[str, Any], tuple[float, float]]] = []
    for range_payload in ranges:
        if not isinstance(range_payload, Mapping):
            continue
        bounds = _frequency_range_bounds_hz(range_payload)
        if bounds is not None:
            result.append((range_payload, bounds))
    return result


def _frequency_range_bounds_hz(range_payload: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    unit = str(range_payload.get("unit") or "").strip().casefold()
    scale = FREQUENCY_UNITS_HZ.get(unit)
    if scale is None:
        return None
    raw_min = range_payload.get("min")
    raw_max = range_payload.get("max")
    if raw_min is None and raw_max is None:
        return None
    start = 0.0 if raw_min is None else float(raw_min) * scale
    stop = float("inf") if raw_max is None else float(raw_max) * scale
    if stop < start:
        start, stop = stop, start
    return start, stop


def load_default_library(*, create: bool = False) -> MaterialLibraryStore:
    env_path = os.environ.get("METACLAW_MATERIAL_LIBRARY_PATH")
    path = Path(env_path) if env_path else DEFAULT_LIBRARY_PATH
    if not path.exists():
        legacy = path.with_suffix(".json")
        if legacy.exists():
            raise MaterialLibraryError(
                f"Legacy material library retained at {legacy}; import it explicitly with "
                "MaterialLibraryStore.import_legacy_json(source_path, target_path) before creating a replacement."
            )
        if create:
            store = MaterialLibraryStore.empty(path=path)
            store.save(path)
            return store
        raise MaterialLibraryError(
            f"Material library not found at {path}. Set METACLAW_MATERIAL_LIBRARY_PATH or call create=True."
        )
    return MaterialLibraryStore.load(path)
