from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

if __package__ == "simir":  # Retained flat runtime import surface.
    from materials import (
        DEFAULT_LIBRARY_PATH, REMCOM_LIBRARY_PATH, MaterialLibraryError, MaterialFrequencySearchResult,
        MaterialLibraryStore, MaterialLookupError, MaterialRecord,
    )
else:
    from ..materials import (
        DEFAULT_LIBRARY_PATH, REMCOM_LIBRARY_PATH, MaterialLibraryError, MaterialFrequencySearchResult,
        MaterialLibraryStore, MaterialLookupError, MaterialRecord,
    )

from .models import make_property, make_source_ref


SOURCE_KIND_MAP = {
    "vendor_library": "vendor_library",
    "measurement": "measurement",
    "paper": "paper",
    "standards_table": "paper",
    "user_defined": "user",
    "computed": "generated",
    "unknown": "assumption",
}

DOMAIN_PROPERTY_MAP = {
    "em": {
        "epsilon_r": "relative_permittivity",
        "mu_r": "relative_permeability",
        "conductivity": "conductivity",
        "loss_tangent": "loss_tangent",
        "roughness": "roughness",
    },
    "thermal": {
        "density": "density",
        "specific_heat": "specific_heat",
        "thermal_conductivity": "thermal_conductivity",
    },
    "mechanical": {
        "density": "density",
        "youngs_modulus": "youngs_modulus",
        "poisson_ratio": "poissons_ratio",
        "yield_strength": "yield_strength",
    },
    "acoustic": {
        "density": "density",
        "sound_speed": "sound_speed",
        "attenuation": "attenuation",
        "bulk_modulus": "bulk_modulus",
    },
    "biological": {
        "water_fraction": "water_fraction",
        "sar_limits_note": "sar_limits_note",
        "tissue_type": "tissue_type",
    },
    "optical": {
        "refractive_index_n": "refractive_index",
        "extinction_coeff_k": "extinction_coeff",
        "permittivity_complex": "permittivity_complex",
    },
}

TABLE_BASES = {"frequency", "temperature", "wavelength", "time", "tabular"}
SIMIR_TO_LIBRARY_EM_PROPERTIES = {
    "relative_permittivity": ("epsilon_r",),
    "relative_permeability": ("mu_r",),
    "conductivity": ("conductivity",),
    "loss_tangent": ("loss_tangent",),
    "roughness": ("roughness",),
}


@dataclass(frozen=True)
class MaterialGroundingContext:
    store: Optional[MaterialLibraryStore]
    library_path: str = ""
    unavailable_reason: str = ""

    @property
    def available(self) -> bool:
        return self.store is not None


def load_material_grounding_context(
    *,
    store: Optional[MaterialLibraryStore] = None,
) -> MaterialGroundingContext:
    if store is not None:
        return MaterialGroundingContext(store=store, library_path=str(store.path or "<in-memory>"))

    env_path = os.environ.get("METACLAW_MATERIAL_LIBRARY_PATH")
    if env_path:
        return _load_store_path(Path(env_path), explicit=True)

    for candidate in (DEFAULT_LIBRARY_PATH, REMCOM_LIBRARY_PATH):
        if candidate.is_file():
            return _load_store_path(candidate, explicit=False)

    return MaterialGroundingContext(
        store=None,
        unavailable_reason=(
            f"No material library found. Checked {DEFAULT_LIBRARY_PATH} and {REMCOM_LIBRARY_PATH}; "
            "legacy material properties will be preserved with explicit conversion warnings."
        ),
    )


def ground_material_record(
    material_name: str,
    *,
    context: MaterialGroundingContext,
    required_domains: Optional[Sequence[str]] = ("em",),
) -> Optional[MaterialRecord]:
    if not context.store:
        return None
    return context.store.resolve(material_name, required_domains=required_domains)


def material_record_to_simir(record: MaterialRecord, *, context: Optional[MaterialGroundingContext] = None) -> Dict[str, Any]:
    payload = record.payload
    domains = _domains_to_simir(payload)
    if not domains:
        domains = {"em": {"relative_permittivity": make_property(1.0, source_ref=_first_source_id(payload))}}

    return {
        "id": record.id,
        "name": record.name,
        "aliases": record.aliases,
        "domains": domains,
        "composition": _composition_to_simir(payload.get("composition")),
        "provenance": _source_refs_for_record(payload, context=context),
        "backend_names": _backend_names(payload.get("backend_mappings")),
        "material_library_record": {
            "id": record.id,
            "class": record.material_class,
        },
    }


def resolve_material_suggestions(
    material_name: str,
    *,
    context: MaterialGroundingContext,
    required_domains: Optional[Sequence[str]] = ("em",),
    limit: int = 3,
) -> List[str]:
    if not context.store:
        return []
    return [item.material.id for item in context.store.search(material_name, required_domains=required_domains, limit=limit)]


def material_frequency_repair_payload(
    *,
    material_id: str,
    property_name: str,
    start_hz: float,
    stop_hz: float,
    simir: Optional[Mapping[str, Any]] = None,
    context: Optional[MaterialGroundingContext] = None,
    store: Optional[MaterialLibraryStore] = None,
    limit: int = 5,
) -> Dict[str, Any]:
    grounding = context or load_material_grounding_context(store=store)
    if not grounding.store:
        return {
            "status": "material_library_unavailable",
            "library_path": grounding.library_path,
            "unavailable_reason": grounding.unavailable_reason,
            "query_terms": [material_id],
            "property_names": list(library_em_property_names(property_name)),
            "candidates": [],
        }

    simir_material = _simir_material_by_id(simir, material_id)
    query_terms = _material_repair_query_terms(material_id, simir_material)
    property_names = list(library_em_property_names(property_name))
    seen: set[str] = set()
    candidates: List[Dict[str, Any]] = []
    for query in query_terms:
        results = grounding.store.search_frequency_compatible(
            query,
            start_hz=start_hz,
            stop_hz=stop_hz,
            required_domains=["em"],
            property_names=property_names,
            limit=max(limit, 10),
        )
        for result in results:
            if result.material.id in seen:
                continue
            seen.add(result.material.id)
            candidates.append(_frequency_candidate_payload(result))
            if len(candidates) >= max(0, int(limit)):
                break
        if len(candidates) >= max(0, int(limit)):
            break

    return {
        "status": "candidates_found" if candidates else "no_frequency_compatible_material",
        "library_path": grounding.library_path,
        "query_terms": query_terms,
        "property_names": property_names,
        "candidates": candidates,
    }


def _load_store_path(path: Path, *, explicit: bool) -> MaterialGroundingContext:
    try:
        store = MaterialLibraryStore.load(path)
    except MaterialLibraryError as exc:
        prefix = "Configured" if explicit else "Detected"
        return MaterialGroundingContext(store=None, library_path=str(path), unavailable_reason=f"{prefix} material library could not be loaded: {exc}")
    return MaterialGroundingContext(store=store, library_path=str(path))


def _simir_material_by_id(simir: Optional[Mapping[str, Any]], material_id: str) -> Mapping[str, Any]:
    if not isinstance(simir, Mapping):
        return {}
    materials = simir.get("materials", [])
    if not isinstance(materials, list):
        return {}
    for material in materials:
        if isinstance(material, Mapping) and str(material.get("id")) == str(material_id):
            return material
    return {}


def _material_repair_query_terms(material_id: str, material: Mapping[str, Any]) -> List[str]:
    terms: List[str] = [str(material_id)]
    if material:
        terms.append(str(material.get("name") or ""))
        aliases = material.get("aliases", [])
        if isinstance(aliases, list):
            terms.extend(str(alias) for alias in aliases)
        record = material.get("material_library_record")
        if isinstance(record, Mapping):
            terms.append(str(record.get("class") or ""))
    seen: set[str] = set()
    result: List[str] = []
    for term in terms:
        text = str(term).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def library_em_property_names(property_name: str) -> Sequence[str]:
    return SIMIR_TO_LIBRARY_EM_PROPERTIES.get(str(property_name), (str(property_name),))


def _frequency_candidate_payload(result: MaterialFrequencySearchResult) -> Dict[str, Any]:
    payload = result.material.payload
    provenance = payload.get("provenance", {}) if isinstance(payload.get("provenance"), Mapping) else {}
    source_ids = provenance.get("source_ids", [])
    return {
        "material_id": result.material.id,
        "name": result.material.name,
        "class": result.material.material_class,
        "aliases": result.material.aliases[:5],
        "score": result.score,
        "matched_fields": list(result.matched_fields),
        "covering_properties": [dict(item) for item in result.covering_properties],
        "confidence": str(provenance.get("confidence") or ""),
        "source_ids": [str(item) for item in source_ids] if isinstance(source_ids, list) else [],
    }


def _domains_to_simir(payload: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for domain_name, property_map in DOMAIN_PROPERTY_MAP.items():
        raw_domain = payload.get(domain_name)
        if not isinstance(raw_domain, Mapping):
            continue
        domain_payload: Dict[str, Any] = {}
        for source_key, simir_key in property_map.items():
            raw_value = raw_domain.get(source_key)
            if raw_value is None:
                continue
            domain_payload[simir_key] = _quantity_to_property(raw_value)
        if domain_payload:
            result[domain_name] = domain_payload
    return result


def _quantity_to_property(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        basis = str(value.get("basis") or "constant")
        kind = "table" if basis in TABLE_BASES else basis
        if kind not in {"constant", "table", "expression", "tensor", "model_ref"}:
            kind = "constant"
        payload: Dict[str, Any] = {
            "kind": kind,
            "value": value.get("value"),
        }
        if value.get("unit") is not None:
            payload["unit"] = str(value.get("unit"))
        if value.get("source_id"):
            payload["source_ref"] = str(value.get("source_id"))
        if value.get("valid_ranges"):
            payload["valid_ranges"] = value.get("valid_ranges")
            ranges = value.get("valid_ranges")
            if isinstance(ranges, list) and ranges:
                payload["valid_range"] = _range_to_simir_valid_range(ranges[0])
        if value.get("uncertainty") is not None:
            payload["uncertainty"] = value.get("uncertainty")
        if value.get("notes") is not None:
            payload["notes"] = value.get("notes")
        return payload
    return make_property(value, source_ref="source_material_library")


def _range_to_simir_valid_range(range_payload: Any) -> Dict[str, Any]:
    if not isinstance(range_payload, Mapping):
        return {"notes": str(range_payload)}
    unit = str(range_payload.get("unit") or "").strip()
    min_value = range_payload.get("min")
    max_value = range_payload.get("max")
    if isinstance(min_value, (int, float)) or isinstance(max_value, (int, float)):
        start = float(min_value if isinstance(min_value, (int, float)) else max_value)
        stop = float(max_value if isinstance(max_value, (int, float)) else min_value)
        quantity_range = {
            "start": {"value": start, "unit": unit or "1"},
            "stop": {"value": stop, "unit": unit or "1"},
        }
        if unit.casefold() in {"hz", "khz", "mhz", "ghz"}:
            return {"frequency": quantity_range}
        if unit.casefold() in {"k", "c", "degc", "celsius"}:
            return {"temperature": quantity_range}
        return {"notes": f"Material-library range {start:g} to {stop:g} {unit}".strip()}
    return {"notes": f"Material-library range in {unit}".strip()}


def _source_refs_for_record(payload: Mapping[str, Any], *, context: Optional[MaterialGroundingContext]) -> List[Dict[str, Any]]:
    source_ids = []
    provenance = payload.get("provenance")
    if isinstance(provenance, Mapping):
        raw_ids = provenance.get("source_ids", [])
        source_ids = [str(item) for item in raw_ids] if isinstance(raw_ids, list) else []

    source_payloads = _source_payloads(context)
    refs: List[Dict[str, Any]] = []
    for source_id in source_ids:
        source = source_payloads.get(source_id, {})
        refs.append(_source_ref_from_payload(source_id, source, payload))
    if refs:
        return refs
    return [make_source_ref("source_material_library", kind="assumption", label="Material library record without source metadata")]


def _source_payloads(context: Optional[MaterialGroundingContext]) -> Dict[str, Mapping[str, Any]]:
    if context and context.store:
        return {str(item.get("id")): item for item in context.store.sources if isinstance(item, Mapping)}
    return {}


def _source_ref_from_payload(source_id: str, source: Mapping[str, Any], material: Mapping[str, Any]) -> Dict[str, Any]:
    source_kind = str(source.get("kind") or "unknown")
    kind = SOURCE_KIND_MAP.get(source_kind, "assumption")
    label = str(source.get("name") or material.get("name") or source_id)
    uri = str(source.get("url") or source.get("path") or "")
    license_note = str(source.get("license_note") or material.get("provenance", {}).get("license_restrictions") or "")
    return make_source_ref(source_id, kind=kind, label=label, uri=uri, license_note=license_note)


def _first_source_id(payload: Mapping[str, Any]) -> str:
    provenance = payload.get("provenance")
    if isinstance(provenance, Mapping):
        source_ids = provenance.get("source_ids")
        if isinstance(source_ids, list) and source_ids:
            return str(source_ids[0])
    return "source_material_library"


def _composition_to_simir(composition: Any) -> List[Dict[str, Any]]:
    if not isinstance(composition, Mapping):
        return []
    components = composition.get("components", [])
    if not isinstance(components, list):
        return []
    result = []
    for component in components:
        if not isinstance(component, Mapping):
            continue
        result.append(
            {
                "material_id": str(component.get("material_id") or ""),
                "fraction": float(component.get("fraction") or 0.0),
                "basis": str(component.get("fraction_basis") or "unknown"),
            }
        )
    return result


def _backend_names(backend_mappings: Any) -> Dict[str, str]:
    if not isinstance(backend_mappings, Mapping):
        return {}
    names: Dict[str, str] = {}
    for backend, payload in backend_mappings.items():
        if isinstance(payload, Mapping):
            native_name = payload.get("native_name")
            if native_name:
                names[str(backend)] = str(native_name)
    return names
