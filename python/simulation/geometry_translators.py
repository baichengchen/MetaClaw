"""Fail-closed compatibility boundary for the legacy Geometry IR.

The legacy Geometry IR predates MetaClaw's canonical simulation document and
cannot preserve the complete geometry, material, excitation, boundary, mesh,
study, and requested-result semantics needed for a native solver run.  Older
versions of this module silently substituted a grounded-slab analytical S11
estimate for requested HFSS, Witwin, and OpenEMS simulations.  The HFSS path
could also launch AEDT without the canonical runtime, license, project, and
result-evidence contracts.

That behavior is intentionally retired.  This module remains only so old API
callers receive a deterministic, structured refusal instead of importing or
launching a solver.  Native execution must use the canonical control plane and
an adapter-owned project/preflight/solve/results lifecycle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from geometry_ir import validate_geometry_ir
from modules.simulation_outcome import failure_outcome

logger = logging.getLogger(__name__)

LEGACY_GEOMETRY_EXECUTION_STAGE = "legacy_geometry_execution_blocked"
CANONICAL_ROUTE = "/api/canonical-simulations/compile"
_ENGINE_NAMES = ("hfss", "witwin", "openems")


def _failure(
    engine: str,
    message: str,
    *,
    category: str,
    semantic_blockers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build the common non-scientific terminal failure payload."""

    blockers = list(dict.fromkeys(str(item) for item in (semantic_blockers or ()) if str(item)))
    return {
        "success": False,
        "engine": engine,
        "requested_solver": engine,
        "executed_solver": None,
        "stage": LEGACY_GEOMETRY_EXECUTION_STAGE,
        "execution_mode": "blocked",
        "native_executed": False,
        "launch_attempted": False,
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "scientific_claim_blockers": blockers,
        "canonical_route": CANONICAL_ROUTE,
        "outcome_contract": failure_outcome(LEGACY_GEOMETRY_EXECUTION_STAGE),
        "failure": {
            "category": category,
            "message": message,
            "retryable": False,
            "evidence": [],
            "semantic_blockers": blockers,
        },
        "error": message,
        "message": message,
    }


def _legacy_semantic_blockers(ops: Sequence[Mapping[str, Any]]) -> List[str]:
    """Explain which solver semantics the legacy request cannot prove.

    The list is diagnostic only.  It is never used to selectively enable a
    solver: even an apparently simple legacy request lacks an immutable native
    project/preflight/results evidence chain.
    """

    blockers = [
        "legacy_ir_has_no_hash_bound_native_project_contract",
        "legacy_ir_has_no_adapter_owned_preflight_and_launch_authorization",
        "legacy_ir_has_no_verified_result_semantics_contract",
    ]
    op_names = {str(op.get("op") or "") for op in ops if isinstance(op, Mapping)}
    if op_names.intersection({"subtract", "union", "intersect"}):
        blockers.append("legacy_boolean_result_identity_is_not_read_back")
    if op_names.intersection({"port", "excitation"}):
        blockers.append("legacy_excitation_semantics_are_not_lowered_and_verified")
    if "boundary" in op_names:
        blockers.append("legacy_boundary_semantics_are_not_lowered_and_verified")
    if op_names.intersection({"mesh_override", "solver_hint"}):
        blockers.append("legacy_mesh_and_solver_settings_are_not_lowered_and_verified")
    if "assign_material" in op_names or any(
        isinstance(op, Mapping) and op.get("material") is not None for op in ops
    ):
        blockers.append("legacy_material_properties_are_not_preserved_and_read_back")
    if "output" in op_names:
        blockers.append("legacy_requested_outputs_are_not_bound_to_verified_exports")
    return blockers


@dataclass(frozen=True)
class GeometryTranslator:
    """Compatibility translator that always refuses native execution."""

    engine_name: str

    def translate(
        self,
        ops: List[Dict[str, Any]],
        log: Callable[[str], None],
    ) -> Dict[str, Any]:
        blockers = _legacy_semantic_blockers(ops)
        message = (
            f"Legacy Geometry IR execution for '{self.engine_name}' is disabled because it "
            "cannot preserve or verify the complete native solver contract. Use the "
            f"canonical simulation compile/project/preflight/solve workflow ({CANONICAL_ROUTE}). "
            "No solver was launched and no analytical substitute was generated."
        )
        log(f"[{self.engine_name}] {message}")
        return _failure(
            self.engine_name,
            message,
            category="legacy_geometry_execution_disabled",
            semantic_blockers=blockers,
        )


class HfssGeometryTranslator(GeometryTranslator):
    """Fail-closed legacy HFSS compatibility boundary."""

    def __init__(self) -> None:
        super().__init__("hfss")


class WitwinGeometryTranslator(GeometryTranslator):
    """Fail-closed legacy Witwin compatibility boundary."""

    def __init__(self) -> None:
        super().__init__("witwin")


class OpenEmsGeometryTranslator(GeometryTranslator):
    """Fail-closed legacy OpenEMS compatibility boundary."""

    def __init__(self) -> None:
        super().__init__("openems")


TRANSLATORS: Dict[str, GeometryTranslator] = {
    "hfss": HfssGeometryTranslator(),
    "witwin": WitwinGeometryTranslator(),
    "openems": OpenEmsGeometryTranslator(),
}


def translate_and_simulate(
    ops: List[Dict[str, Any]],
    engine: str = "hfss",
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Reject legacy solver execution with an exact outcome contract.

    Validation is still performed so malformed input is distinguished from a
    well-formed request that must be routed through the canonical compiler.
    """

    log_fn = log or (lambda _message: None)
    normalized_engine = str(engine or "").strip().lower()
    if normalized_engine not in TRANSLATORS:
        message = (
            f"No legacy geometry translator is registered for '{normalized_engine}'. "
            f"Registered compatibility identifiers: {', '.join(_ENGINE_NAMES)}."
        )
        return _failure(
            normalized_engine or "unknown",
            message,
            category="unsupported_engine",
            semantic_blockers=["requested_engine_is_not_registered"],
        )

    errors = validate_geometry_ir(ops)
    if errors:
        message = "Invalid legacy Geometry IR: " + "; ".join(str(error) for error in errors)
        return _failure(
            normalized_engine,
            message,
            category="invalid_geometry_ir",
            semantic_blockers=["legacy_geometry_ir_validation_failed"],
        )

    return TRANSLATORS[normalized_engine].translate(ops, log_fn)


def translate_all_engines(
    ops: List[Dict[str, Any]],
    engines: Optional[List[str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return deterministic per-engine refusals without launching anything."""

    requested = list(_ENGINE_NAMES if engines is None else engines)
    results: Dict[str, Dict[str, Any]] = {}
    for raw_engine in requested:
        engine = str(raw_engine or "").strip().lower()
        if engine in results:
            continue
        if log:
            log(f"--- Checking legacy {engine.upper() or 'UNKNOWN'} route ---")
        results[engine or "unknown"] = translate_and_simulate(ops, engine=engine, log=log)
    return results


__all__ = [
    "CANONICAL_ROUTE",
    "LEGACY_GEOMETRY_EXECUTION_STAGE",
    "GeometryTranslator",
    "HfssGeometryTranslator",
    "OpenEmsGeometryTranslator",
    "TRANSLATORS",
    "WitwinGeometryTranslator",
    "translate_all_engines",
    "translate_and_simulate",
]
