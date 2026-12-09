"""Production material library utilities for MetaClaw simulation planning."""

from importlib import import_module

from .store import (
    DEFAULT_LIBRARY_PATH,
    MATERIAL_LIBRARY_SCHEMA_PATH,
    MaterialLibraryError,
    MaterialFrequencySearchResult,
    MaterialLookupError,
    MaterialRecord,
    MaterialSearchResult,
    MaterialValidationError,
    MaterialLibraryStore,
    create_empty_library_payload,
    load_default_library,
    normalize_material_key,
    validate_library_payload,
)

_COMMON_SEED_EXPORTS = {
    "COMMON_MATERIAL_IDS",
    "REMCOM_LIBRARY_PATH",
    "common_material_seed_payload",
    "default_base_paths",
    "merge_material_library_payloads",
    "seed_common_materials_to_library",
}


def __getattr__(name):
    if name in _COMMON_SEED_EXPORTS:
        module = import_module(".common_seed", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "COMMON_MATERIAL_IDS",
    "DEFAULT_LIBRARY_PATH",
    "MATERIAL_LIBRARY_SCHEMA_PATH",
    "REMCOM_LIBRARY_PATH",
    "MaterialLibraryError",
    "MaterialFrequencySearchResult",
    "MaterialLookupError",
    "MaterialRecord",
    "MaterialSearchResult",
    "MaterialValidationError",
    "MaterialLibraryStore",
    "common_material_seed_payload",
    "create_empty_library_payload",
    "default_base_paths",
    "load_default_library",
    "merge_material_library_payloads",
    "normalize_material_key",
    "seed_common_materials_to_library",
    "validate_library_payload",
]
