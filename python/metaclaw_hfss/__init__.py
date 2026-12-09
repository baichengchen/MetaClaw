"""Canonical MetaClaw HFSS adapter: lossless .aedt text engine, diagnostics, repair, creation, managed engine."""
from .adapter import HfssAdapter
from .aedt_doc import (
    AedtDocument, AedtError, AedtMutationError, AedtParseError, Block, RequiresAedtEngine,
    frequency_ghz, parse_quantity,
)
from .create import (
    SCENE_SCHEMA, SceneSpecError, cavity_filter_scene, create_cavity_filter_project,
    create_from_scene_spec, create_patch_antenna_project, create_unit_cell_project,
    emit_pyaedt_script, patch_antenna_scene, unit_cell_scene,
)
from .diagnose import DiagnosticReport, Issue, diagnose_project
from .engine import (
    HfssEngineConfig, HfssEngineError, HfssLease, HfssLeaseBusy, PreflightResult, TouchstoneData,
    acquire_hfss_lease, allocate_scratch, build_batch_command, parse_touchstone_export,
    preflight_aedt_environment, run_managed_process,
)
from .materials import STANDARD_MATERIALS
from .repair import RepairAction, RepairPlan, RepairReceipt, apply_text_repairs, plan_repairs

__all__ = [
    "AedtDocument", "AedtError", "AedtMutationError", "AedtParseError", "Block", "DiagnosticReport",
    "HfssAdapter", "HfssEngineConfig", "HfssEngineError", "HfssLease", "HfssLeaseBusy", "Issue",
    "PreflightResult", "RepairAction", "RepairPlan", "RepairReceipt", "RequiresAedtEngine",
    "SCENE_SCHEMA", "STANDARD_MATERIALS", "SceneSpecError", "TouchstoneData", "acquire_hfss_lease",
    "allocate_scratch", "apply_text_repairs", "build_batch_command", "cavity_filter_scene",
    "create_cavity_filter_project", "create_from_scene_spec", "create_patch_antenna_project",
    "create_unit_cell_project", "diagnose_project", "emit_pyaedt_script", "frequency_ghz",
    "parse_quantity", "parse_touchstone_export", "patch_antenna_scene", "plan_repairs",
    "preflight_aedt_environment", "run_managed_process", "unit_cell_scene",
]
