from __future__ import annotations

import argparse
import copy
from metaclaw_core import yaml_io
from metaclaw_core import materials as _cat
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .store import (
    DEFAULT_LIBRARY_PATH,
    REPO_ROOT,
    MaterialLibraryError,
    MaterialLibraryStore,
    create_empty_library_payload,
    normalize_material_key,
)

# Seed materials with catalogue backing: seed id -> (catalogue id, variant or None).
_CATALOGUE_MAP: Dict[str, tuple[str, str | None]] = {
    "air_dry_20c": ("air", "simulation_common_seed_dry_air_20c"),
    "copper_annealed_20c": ("copper", "simulation_common_seed_annealed_20c"),
    "fr4_generic_rf_estimate": ("fr4_epoxy", None),
}


def _cat_em(cat_id: str, variant: str | None) -> dict:
    """Read EM values from the shared catalogue for a mapped seed material."""
    row = _cat.record(cat_id, variant)
    loss = row["loss"]
    return {
        "epsilon_r": row["epsilon_r"],
        "mu_r": row["mu_r"],
        "loss_kind": loss["kind"],
        "tan_delta": loss.get("tan_delta", 0.0),
        "sigma_s_m": loss.get("sigma_s_m", 0.0),
    }


REMCOM_LIBRARY_PATH = REPO_ROOT / ".metaclaw" / "materials" / "remcom_wireless_insite_material_library.yaml"

SOURCE_ITU_P2040 = "source_itu_r_p2040_4_building_materials"
SOURCE_ENGINEERING_TOOLBOX_PERMITTIVITY = "source_engineering_toolbox_relative_permittivity"
SOURCE_ENGINEERING_TOOLBOX_CONDUCTIVITY = "source_engineering_toolbox_conductivity"
SOURCE_CABLEIZER_IEC_60287 = "source_cableizer_iec_60287_relative_permittivity"
SOURCE_FR4_PUBLIC_GUIDANCE = "source_public_fr4_generic_guidance"
SOURCE_ITIS_GABRIEL = "source_itis_gabriel_tissue_database"
SOURCE_NICT_TISSUE_5G = "source_nict_5g_tissue_database"
SOURCE_FOOD_DIELECTRIC_LITERATURE = "source_food_dielectric_literature"
SOURCE_RFC_COMMON_ESTIMATE = "source_metaclaw_common_rf_screening_estimate"


COMMON_MATERIAL_IDS = (
    "air_dry_20c",
    "copper_annealed_20c",
    "fr4_generic_rf_estimate",
    "ldpe_plastic_bag_generic",
    "paper_cardboard_dry_generic",
    "water_rich_fruit_generic_2_45ghz",
    "human_body_tissue_generic_2_45ghz",
    "soda_lime_glass_itu_p2040_60ghz",
    "wood_itu_p2040_60ghz",
    "plasterboard_itu_p2040_60ghz",
)


def common_material_seed_payload() -> Dict[str, Any]:
    """Return a schema-valid seed library for common conversational materials."""

    payload = create_empty_library_payload()
    payload["sources"] = [
        {
            "id": SOURCE_ITU_P2040,
            "kind": "standards_table",
            "name": "ITU-R P.2040-4 Effects of building materials and structures on radiowave propagation",
            "url": "https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.2040-4-202509-I!!PDF-E.pdf",
            "license_note": "Open ITU Recommendation. MetaClaw stores derived representative constants and source metadata only.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_ENGINEERING_TOOLBOX_PERMITTIVITY,
            "kind": "unknown",
            "name": "Engineering ToolBox relative permittivity tables",
            "url": "https://www.engineeringtoolbox.com/relative-permittivity-d_1660.html",
            "license_note": "Public engineering reference used for screening constants; verify against primary data for production solves.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_ENGINEERING_TOOLBOX_CONDUCTIVITY,
            "kind": "unknown",
            "name": "Engineering ToolBox electrical conductivity table",
            "url": "https://www.engineeringtoolbox.com/conductors-d_1381.html",
            "license_note": "Public engineering reference used for screening constants; verify alloy/temperature for production solves.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_CABLEIZER_IEC_60287,
            "kind": "standards_table",
            "name": "Cableizer IEC 60287-1-1 insulation relative permittivity table",
            "url": "https://www.cableizer.com/documentation/epsilon_i/",
            "license_note": "Public documentation reports insulation permittivity values taken from IEC 60287-1-1 where available.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_FR4_PUBLIC_GUIDANCE,
            "kind": "unknown",
            "name": "Public FR-4 dielectric guidance",
            "url": "https://resources.altium.com/p/fr4",
            "license_note": "Generic FR-4 values are estimates. Replace with the laminate vendor datasheet for high-frequency design.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_ITIS_GABRIEL,
            "kind": "paper",
            "name": "IT'IS tissue properties database based on Gabriel dispersion relationships",
            "url": "https://itis.swiss/virtual-population/tissue-properties/database/dielectric-properties",
            "license_note": "Use the IT'IS/Gabriel model or database export for tissue-specific production values.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_NICT_TISSUE_5G,
            "kind": "measurement",
            "name": "NICT database of tissue dielectric properties for the 5G era",
            "url": "https://www.nict.go.jp/en/press/2023/08/21-1.html",
            "license_note": "Use NICT CSV/database values for tissue-specific mmWave exposure simulations.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_FOOD_DIELECTRIC_LITERATURE,
            "kind": "paper",
            "name": "Open food and fruit dielectric-property literature",
            "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3551172/",
            "license_note": "Food properties are moisture, temperature, salinity, density, and frequency dependent; generic values are screening estimates.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
        {
            "id": SOURCE_RFC_COMMON_ESTIMATE,
            "kind": "computed",
            "name": "MetaClaw common RF screening estimates",
            "license_note": "Used only where conversational object classes need a conservative starting point before measurement/vendor grounding.",
            "imported_by": "metaclaw.materials.common_seed.common_material_seed_payload",
            "imported_at": _now_utc(),
        },
    ]

    _air = _cat_em(*_CATALOGUE_MAP["air_dry_20c"])
    _cu = _cat_em(*_CATALOGUE_MAP["copper_annealed_20c"])
    _fr4 = _cat_em(*_CATALOGUE_MAP["fr4_generic_rf_estimate"])

    payload["materials"] = [
        _material(
            "air_dry_20c",
            "Dry air at 20 C",
            aliases=["air", "dry air", "free space air", "ambient air"],
            material_class="air",
            sources=[SOURCE_ENGINEERING_TOOLBOX_PERMITTIVITY],
            confidence="standard",
            notes="Dry-air screening value near room temperature and 1 atm; humidity and pressure can shift the last digits.",
            visual={"color_srgb": [0.78, 0.9, 1.0, 0.16], "opacity": 0.16},
            em={
                "epsilon_r": _quantity(
                    _air["epsilon_r"],
                    "1",
                    SOURCE_ENGINEERING_TOOLBOX_PERMITTIVITY,
                    notes="Representative dry-air relative permittivity at approximately 20 C and 1 atm.",
                ),
                "mu_r": _quantity(_air["mu_r"], "1", SOURCE_RFC_COMMON_ESTIMATE),
                "conductivity": _quantity(_air["sigma_s_m"], "S/m", SOURCE_RFC_COMMON_ESTIMATE),
            },
        ),
        _material(
            "copper_annealed_20c",
            "Annealed copper at 20 C",
            aliases=["copper", "Cu", "copper foil", "copper conductor"],
            material_class="metal",
            sources=[SOURCE_ENGINEERING_TOOLBOX_CONDUCTIVITY],
            confidence="standard",
            notes="Use actual copper roughness, plating, and temperature coefficients for precision RF loss work.",
            visual={"color_srgb": [0.78, 0.42, 0.22, 1.0], "opacity": 1.0, "metallic": 1.0, "roughness": 0.34},
            em={
                "epsilon_r": _quantity(_cu["epsilon_r"], "1", SOURCE_RFC_COMMON_ESTIMATE, notes="Solver placeholder; metal behavior is represented by conductivity."),
                "mu_r": _quantity(_cu["mu_r"], "1", SOURCE_RFC_COMMON_ESTIMATE, notes="Near-unity relative permeability for copper."),
                "conductivity": _quantity(
                    _cu["sigma_s_m"],
                    "S/m",
                    SOURCE_ENGINEERING_TOOLBOX_CONDUCTIVITY,
                    valid_ranges=[{"min": 15.0, "max": 25.0, "unit": "C"}],
                    notes="Annealed copper electrical conductivity near 20 C.",
                ),
            },
            thermal={
                "density": _quantity(8960.0, "kg/m^3", SOURCE_RFC_COMMON_ESTIMATE),
                "thermal_conductivity": _quantity(401.0, "W/(m*K)", SOURCE_RFC_COMMON_ESTIMATE),
            },
        ),
        _material(
            "fr4_generic_rf_estimate",
            "Generic FR-4 glass epoxy RF estimate",
            aliases=["FR4", "FR-4", "glass epoxy", "pcb substrate", "FR4 epoxy"],
            material_class="composite",
            sources=[SOURCE_FR4_PUBLIC_GUIDANCE, SOURCE_RFC_COMMON_ESTIMATE],
            confidence="estimated",
            notes="Generic FR-4 varies by weave, resin, humidity, temperature, copper roughness, and frequency; replace with laminate vendor data for production RF design.",
            visual={"color_srgb": [0.16, 0.46, 0.27, 1.0], "opacity": 1.0, "roughness": 0.6},
            em={
                "epsilon_r": _quantity(
                    _fr4["epsilon_r"],
                    "1",
                    SOURCE_FR4_PUBLIC_GUIDANCE,
                    valid_ranges=[{"min": 0.001, "max": 1.0, "unit": "GHz"}],
                    notes="Representative low-GHz FR-4 value; high-frequency laminates require vendor Dk/Df curves.",
                ),
                "loss_tangent": _quantity(
                    _fr4["tan_delta"],
                    "1",
                    SOURCE_FR4_PUBLIC_GUIDANCE,
                    valid_ranges=[{"min": 0.001, "max": 1.0, "unit": "GHz"}],
                    notes="Screening loss tangent; FR-4 often becomes unsuitable for precision work above low GHz.",
                ),
            },
            thermal={"density": _quantity(1850.0, "kg/m^3", SOURCE_RFC_COMMON_ESTIMATE)},
        ),
        _material(
            "ldpe_plastic_bag_generic",
            "Low-density polyethylene plastic bag film",
            aliases=["plastic bag", "LDPE", "low density polyethylene", "polyethylene film", "plastic", "bag plastic"],
            material_class="dielectric",
            sources=[SOURCE_CABLEIZER_IEC_60287, SOURCE_RFC_COMMON_ESTIMATE],
            confidence="estimated",
            notes="Represents thin LDPE packaging film. Thickness, additives, wrinkles, and trapped air should be modeled explicitly for packaging simulations.",
            visual={"color_srgb": [0.92, 0.96, 1.0, 0.32], "opacity": 0.32, "roughness": 0.22},
            em={
                "epsilon_r": _quantity(
                    2.3,
                    "1",
                    SOURCE_CABLEIZER_IEC_60287,
                    notes="Polyethylene relative permittivity from insulation tables; LDPE film is used as a packaging approximation.",
                ),
                "mu_r": _quantity(1.0, "1", SOURCE_RFC_COMMON_ESTIMATE),
                "conductivity": _quantity(0.0, "S/m", SOURCE_RFC_COMMON_ESTIMATE, notes="Treated as a low-loss dielectric screening approximation."),
            },
        ),
        _material(
            "paper_cardboard_dry_generic",
            "Dry paper and cardboard packaging",
            aliases=["paper", "cardboard", "paper box", "carton", "box paper", "corrugated cardboard"],
            material_class="dielectric",
            sources=[SOURCE_ENGINEERING_TOOLBOX_PERMITTIVITY, SOURCE_RFC_COMMON_ESTIMATE],
            confidence="estimated",
            notes="Dry packaging estimate; humidity, coatings, inks, glue, corrugation voids, and compression can dominate RF behavior.",
            visual={"color_srgb": [0.68, 0.58, 0.42, 1.0], "opacity": 1.0, "roughness": 0.78},
            em={
                "epsilon_r": _quantity(
                    2.8,
                    "1",
                    SOURCE_ENGINEERING_TOOLBOX_PERMITTIVITY,
                    notes="Representative dry paper/cardboard screening value within common dielectric-constant table ranges.",
                ),
                "mu_r": _quantity(1.0, "1", SOURCE_RFC_COMMON_ESTIMATE),
                "conductivity": _quantity(0.001, "S/m", SOURCE_RFC_COMMON_ESTIMATE, notes="Low finite conductivity placeholder for dry packaging; measure humidity-sensitive loss for production."),
            },
        ),
        _material(
            "water_rich_fruit_generic_2_45ghz",
            "Water-rich fruit tissue at 2.45 GHz screening estimate",
            aliases=["fruit", "apple", "orange", "banana", "water-rich fruit", "fruit flesh"],
            material_class="food",
            sources=[SOURCE_FOOD_DIELECTRIC_LITERATURE, SOURCE_RFC_COMMON_ESTIMATE],
            confidence="estimated",
            notes="Fruit dielectric properties vary strongly with moisture, temperature, sugar/salt content, density, variety, skin, and frequency; use measured fruit-specific data when available.",
            visual={"color_srgb": [0.93, 0.48, 0.22, 1.0], "opacity": 1.0, "roughness": 0.52},
            em={
                "epsilon_r": _quantity(
                    55.0,
                    "1",
                    SOURCE_FOOD_DIELECTRIC_LITERATURE,
                    valid_ranges=[{"min": 2.4, "max": 2.5, "unit": "GHz"}],
                    notes="Screening value for high-moisture fruit flesh near the 2.45 GHz ISM band.",
                ),
                "mu_r": _quantity(1.0, "1", SOURCE_RFC_COMMON_ESTIMATE),
                "conductivity": _quantity(
                    1.2,
                    "S/m",
                    SOURCE_FOOD_DIELECTRIC_LITERATURE,
                    valid_ranges=[{"min": 2.4, "max": 2.5, "unit": "GHz"}],
                    notes="Screening conductivity for water-rich food near 2.45 GHz; not a substitute for moisture-specific data.",
                ),
            },
        ),
        _material(
            "human_body_tissue_generic_2_45ghz",
            "Homogeneous human body tissue at 2.45 GHz screening estimate",
            aliases=["human body", "person", "human", "human tissue", "body tissue", "torso"],
            material_class="biological_tissue",
            sources=[SOURCE_ITIS_GABRIEL, SOURCE_NICT_TISSUE_5G, SOURCE_RFC_COMMON_ESTIMATE],
            confidence="estimated",
            notes="Conversation-friendly homogeneous body surrogate. Production exposure, SAR, implant, and mmWave work must select tissue-specific Gabriel/IT'IS or NICT data at the requested frequency.",
            visual={"color_srgb": [0.74, 0.5, 0.4, 1.0], "opacity": 1.0, "roughness": 0.56},
            em={
                "epsilon_r": _quantity(
                    52.7,
                    "1",
                    SOURCE_RFC_COMMON_ESTIMATE,
                    valid_ranges=[{"min": 2.4, "max": 2.5, "unit": "GHz"}],
                    notes="Homogeneous-body screening value near 2.45 GHz; replace with tissue-specific Gabriel/IT'IS or NICT records.",
                ),
                "mu_r": _quantity(1.0, "1", SOURCE_RFC_COMMON_ESTIMATE),
                "conductivity": _quantity(
                    1.95,
                    "S/m",
                    SOURCE_RFC_COMMON_ESTIMATE,
                    valid_ranges=[{"min": 2.4, "max": 2.5, "unit": "GHz"}],
                    notes="Homogeneous-body screening conductivity near 2.45 GHz; not suitable for SAR certification.",
                ),
            },
            biological={
                "tissue_type": "homogeneous_body_surrogate",
                "sar_limits_note": "Screening material only. Use regulated SAR workflows, tissue-specific properties, and validated voxel/body models for exposure compliance.",
            },
        ),
        _itu_building_material(
            "soda_lime_glass_itu_p2040_60ghz",
            "Soda-lime glass ITU-R P.2040 60 GHz representative",
            aliases=["glass", "window glass", "soda lime glass", "glass pane"],
            epsilon_r=6.27,
            conductivity=_itu_sigma_at_ghz(0.0043, 1.1925, 60.0),
            color=[0.82, 0.94, 1.0, 0.42],
            notes="Representative constant lowered from ITU-R P.2040 conductivity law sigma=c*f^d at 60 GHz; use frequency-dependent/tabled data where supported.",
        ),
        _itu_building_material(
            "wood_itu_p2040_60ghz",
            "Wood ITU-R P.2040 60 GHz representative",
            aliases=["wood", "wooden chair", "chair wood", "timber"],
            epsilon_r=1.99,
            conductivity=_itu_sigma_at_ghz(0.0047, 1.0718, 60.0),
            color=[0.54, 0.32, 0.18, 1.0],
            notes="Representative constant lowered from ITU-R P.2040 conductivity law sigma=c*f^d at 60 GHz; real wood varies with species and moisture.",
        ),
        _itu_building_material(
            "plasterboard_itu_p2040_60ghz",
            "Plasterboard ITU-R P.2040 60 GHz representative",
            aliases=["plasterboard", "drywall", "wallboard", "gypsum board"],
            epsilon_r=2.94,
            conductivity=_itu_sigma_at_ghz(0.0116, 0.7076, 60.0),
            color=[0.86, 0.84, 0.78, 1.0],
            notes="Representative constant lowered from ITU-R P.2040 conductivity law sigma=c*f^d at 60 GHz; multilayer walls should model layers explicitly.",
        ),
    ]

    MaterialLibraryStore(payload)
    return payload


def merge_material_library_payloads(
    base_payloads: Sequence[Mapping[str, Any]],
    *,
    seed_payload: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge existing libraries with common seeds while preserving existing aliases."""

    merged = create_empty_library_payload()
    for payload in base_payloads:
        _merge_sources(merged, payload.get("sources", []) if isinstance(payload, Mapping) else [])
        _merge_materials(merged, payload.get("materials", []) if isinstance(payload, Mapping) else [], sanitize_aliases=False)

    seed = seed_payload or common_material_seed_payload()
    _merge_sources(merged, seed.get("sources", []) if isinstance(seed, Mapping) else [])
    _merge_materials(merged, seed.get("materials", []) if isinstance(seed, Mapping) else [], sanitize_aliases=True)

    MaterialLibraryStore(merged)
    return merged


def seed_common_materials_to_library(
    *,
    output_path: Path = DEFAULT_LIBRARY_PATH,
    base_paths: Optional[Sequence[Path]] = None,
    seed_only: bool = False,
) -> MaterialLibraryStore:
    """Write a merged material library containing existing records plus common seeds."""

    output_path = Path(output_path)
    payloads: List[Mapping[str, Any]] = []
    if not seed_only:
        paths = list(base_paths) if base_paths is not None else default_base_paths(output_path)
        for path in paths:
            path = Path(path)
            if not path.is_file():
                raise MaterialLibraryError(f"Base material library does not exist: {path}")
            payload = _read_library_input(path)
            if not isinstance(payload, Mapping):
                raise MaterialLibraryError(f"Base material library must be a mapping: {path}")
            payloads.append(payload)

    merged = merge_material_library_payloads(payloads)
    store = MaterialLibraryStore(merged, path=output_path)
    store.save(output_path)
    return store


def default_base_paths(output_path: Path = DEFAULT_LIBRARY_PATH) -> List[Path]:
    output_path = Path(output_path)
    candidates: List[Path] = []
    if output_path.is_file():
        candidates.append(output_path)
    elif output_path.with_suffix(".json").is_file():
        raise MaterialLibraryError("A legacy library exists; supply it explicitly with --base before writing YAML.")
    if REMCOM_LIBRARY_PATH.is_file() and REMCOM_LIBRARY_PATH.resolve() not in {path.resolve() for path in candidates}:
        candidates.append(REMCOM_LIBRARY_PATH)
    elif not REMCOM_LIBRARY_PATH.is_file() and REMCOM_LIBRARY_PATH.with_suffix(".json").is_file():
        raise MaterialLibraryError("A legacy Remcom library exists; supply it explicitly with --base before writing YAML.")
    return candidates


def _itu_building_material(
    material_id: str,
    name: str,
    *,
    aliases: Sequence[str],
    epsilon_r: float,
    conductivity: float,
    color: Sequence[float],
    notes: str,
) -> Dict[str, Any]:
    return _material(
        material_id,
        name,
        aliases=aliases,
        material_class="dielectric",
        sources=[SOURCE_ITU_P2040],
        confidence="standard",
        notes=notes,
        visual={"color_srgb": list(color), "opacity": float(color[3]) if len(color) > 3 else 1.0, "roughness": 0.5},
        em={
            "epsilon_r": _quantity(
                epsilon_r,
                "1",
                SOURCE_ITU_P2040,
                valid_ranges=[{"min": 1.0, "max": 100.0, "unit": "GHz"}],
                notes="Frequency-independent relative permittivity parameter from ITU-R P.2040 building-material model.",
            ),
            "mu_r": _quantity(1.0, "1", SOURCE_RFC_COMMON_ESTIMATE),
            "conductivity": _quantity(
                conductivity,
                "S/m",
                SOURCE_ITU_P2040,
                valid_ranges=[{"min": 60.0, "max": 60.0, "unit": "GHz"}],
                notes="Representative 60 GHz conductivity from ITU-R P.2040 sigma=c*f^d, with f in GHz.",
            ),
        },
    )


def _material(
    material_id: str,
    name: str,
    *,
    aliases: Sequence[str],
    material_class: str,
    sources: Sequence[str],
    confidence: str,
    notes: str,
    visual: Optional[Mapping[str, Any]] = None,
    em: Optional[Mapping[str, Any]] = None,
    thermal: Optional[Mapping[str, Any]] = None,
    mechanical: Optional[Mapping[str, Any]] = None,
    biological: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    material: Dict[str, Any] = {
        "id": material_id,
        "name": name,
        "aliases": list(aliases),
        "class": material_class,
        "composition": None,
        "visual": copy.deepcopy(dict(visual)) if isinstance(visual, Mapping) else None,
        "em": copy.deepcopy(dict(em)) if isinstance(em, Mapping) and em else None,
        "thermal": copy.deepcopy(dict(thermal)) if isinstance(thermal, Mapping) and thermal else None,
        "mechanical": copy.deepcopy(dict(mechanical)) if isinstance(mechanical, Mapping) and mechanical else None,
        "biological": copy.deepcopy(dict(biological)) if isinstance(biological, Mapping) and biological else None,
        "provenance": {
            "source_ids": list(sources),
            "confidence": confidence,
            "notes": notes,
        },
    }
    return material


def _quantity(
    value: Any,
    unit: str,
    source_id: str,
    *,
    basis: str = "constant",
    valid_ranges: Optional[Sequence[Mapping[str, Any]]] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "value": value,
        "unit": unit,
        "basis": basis,
        "source_id": source_id,
    }
    if valid_ranges:
        payload["valid_ranges"] = [dict(item) for item in valid_ranges]
    if notes:
        payload["notes"] = notes
    return payload


def _itu_sigma_at_ghz(c: float, d: float, frequency_ghz: float) -> float:
    return float(c) * math.pow(float(frequency_ghz), float(d))


def _merge_sources(merged: Dict[str, Any], sources: Any) -> None:
    if not isinstance(sources, list):
        return
    existing_ids = {str(source.get("id")) for source in merged.get("sources", []) if isinstance(source, Mapping)}
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("id", "")).strip()
        if source_id and source_id not in existing_ids:
            merged["sources"].append(copy.deepcopy(dict(source)))
            existing_ids.add(source_id)


def _merge_materials(merged: Dict[str, Any], materials: Any, *, sanitize_aliases: bool) -> None:
    if not isinstance(materials, list):
        return
    material_ids = {str(material.get("id")) for material in merged.get("materials", []) if isinstance(material, Mapping)}
    lookup = _lookup_keys(merged.get("materials", []))
    for material in materials:
        if not isinstance(material, Mapping):
            continue
        material_id = str(material.get("id", "")).strip()
        if not material_id or material_id in material_ids:
            continue

        candidate = copy.deepcopy(dict(material))
        if sanitize_aliases and _collides_with_lookup(candidate.get("id"), lookup):
            continue
        if sanitize_aliases and _collides_with_lookup(candidate.get("name"), lookup):
            continue
        if sanitize_aliases:
            candidate["aliases"] = _non_colliding_aliases(candidate.get("aliases", []), lookup)

        merged["materials"].append(candidate)
        material_ids.add(material_id)
        lookup.update(_lookup_keys([candidate]))


def _lookup_keys(materials: Any) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    if not isinstance(materials, list):
        return lookup
    for material in materials:
        if not isinstance(material, Mapping):
            continue
        material_id = str(material.get("id", ""))
        labels: List[str] = [material_id, str(material.get("name", ""))]
        aliases = material.get("aliases", [])
        if isinstance(aliases, list):
            labels.extend(str(alias) for alias in aliases)
        for label in labels:
            key = normalize_material_key(label)
            if key:
                lookup[key] = material_id
    return lookup


def _non_colliding_aliases(aliases: Any, lookup: Mapping[str, str]) -> List[str]:
    if not isinstance(aliases, list):
        return []
    result: List[str] = []
    seen: set[str] = set()
    for alias in aliases:
        text = str(alias)
        key = normalize_material_key(text)
        if not key or key in lookup or key in seen:
            continue
        result.append(text)
        seen.add(key)
    return result


def _collides_with_lookup(value: Any, lookup: Mapping[str, str]) -> bool:
    key = normalize_material_key(value)
    return bool(key and key in lookup)


def _read_library_input(path: Path) -> Any:
    """Explicit --base importer accepts YAML and retained legacy flow data."""
    try:
        return yaml_io.read_yaml(path)
    except (OSError, yaml_io.YamlError) as exc:
        raise MaterialLibraryError(f"Could not parse material library {path}: {exc}") from exc


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _summary(store: MaterialLibraryStore) -> Dict[str, Any]:
    return {
        "path": str(store.path or ""),
        "source_count": len(store.sources),
        "material_count": len(store.materials),
        "seed_material_count": sum(1 for material_id in COMMON_MATERIAL_IDS if material_id in store.material_ids()),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Seed common source-backed MetaClaw material records.")
    parser.add_argument("--output", type=Path, default=DEFAULT_LIBRARY_PATH, help="Merged material library output path.")
    parser.add_argument("--base", type=Path, action="append", default=None, help="Existing library to merge before common seeds. Repeatable.")
    parser.add_argument("--seed-only", action="store_true", help="Write only common seed records instead of merging existing libraries.")
    args = parser.parse_args(argv)

    store = seed_common_materials_to_library(
        output_path=args.output,
        base_paths=args.base,
        seed_only=args.seed_only,
    )
    print(yaml_io.dumps(_summary(store)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
