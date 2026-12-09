"""MetaClaw Simulation Intermediate Representation helpers.

This package owns the Python side of SimIR. It loads the shared JSON Schema
from ``src/agents/ir/simir.schema.yaml``, validates documents, and converts
legacy Geometry IR / Scene IR records into schema-backed SimIR documents.
"""

from .converters import (
    ConversionResult,
    geometry_ir_to_simir,
    scene_ir_to_simir,
)
from .adapter_selection import (
    available_simir_adapters,
    build_adapter_compatibility_report,
    geometry_ir_compatibility_payload,
    scene_ir_compatibility_payload,
)
from .material_grounding import (
    MaterialGroundingContext,
    library_em_property_names,
    load_material_grounding_context,
    material_frequency_repair_payload,
    material_record_to_simir,
)
from .material_repair import apply_material_frequency_repair
from .terminal_repair import apply_terminal_sheet_conductor_repair
from .motion import (
    MotionSnapshot,
    MotionSnapshotExpansion,
    expand_motion_snapshots,
)
from .models import (
    SIMIR_NAME,
    SIMIR_VERSION,
    build_simir_document,
    identity_transform,
    make_imported_asset_geometry,
    make_property,
    make_quantity,
    make_source_ref,
    world_frame,
)
from .validate import load_simir_schema, validate_simir
from .skill_converter import (
    CanonicalExtractionError,
    canonical_json_bytes,
    canonical_sha256,
    convert_hfss_skill_profile,
    extract_hfss_skill,
    load_canonical_extraction_schema,
    validate_canonical_extraction,
)

__all__ = [
    "ConversionResult",
    "CanonicalExtractionError",
    "MaterialGroundingContext",
    "MotionSnapshot",
    "MotionSnapshotExpansion",
    "SIMIR_NAME",
    "SIMIR_VERSION",
    "available_simir_adapters",
    "apply_material_frequency_repair",
    "apply_terminal_sheet_conductor_repair",
    "build_simir_document",
    "build_adapter_compatibility_report",
    "canonical_json_bytes",
    "canonical_sha256",
    "convert_hfss_skill_profile",
    "extract_hfss_skill",
    "geometry_ir_to_simir",
    "geometry_ir_compatibility_payload",
    "expand_motion_snapshots",
    "identity_transform",
    "make_imported_asset_geometry",
    "load_simir_schema",
    "load_canonical_extraction_schema",
    "library_em_property_names",
    "load_material_grounding_context",
    "material_frequency_repair_payload",
    "material_record_to_simir",
    "make_property",
    "make_quantity",
    "make_source_ref",
    "scene_ir_to_simir",
    "scene_ir_compatibility_payload",
    "validate_simir",
    "validate_canonical_extraction",
    "world_frame",
]
