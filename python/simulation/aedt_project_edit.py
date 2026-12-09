"""Stable control-plane facade for no-launch AEDT project edits.

The canonical implementation lives in :mod:`metaclaw_core.aedt_edit`.
Keeping this facade thin lets API/intent layers call one stable surface without
importing either the compatibility MetaMaxwell namespace or live PyAEDT.
"""

from __future__ import annotations

from typing import Any, Mapping

from metaclaw_core.aedt_edit import (
    apply_manifest,
    apply_recipe,
    describe_recipe,
    list_recipes,
    plan_manifest,
    plan_recipe,
)
from metaclaw_core.aedt_edit.model import EditManifest
from metaclaw_core.aedt_edit.profiles.polar_srr_flowform import (
    PolarSrrFlowformRequest,
    apply_polar_srr_flowform,
    plan_polar_srr_flowform,
)


def plan_existing_aedt_project(
    manifest: EditManifest | dict[str, Any],
) -> dict[str, Any]:
    """Validate and plan a generic exact/block edit without writing."""

    return plan_manifest(manifest)


def edit_existing_aedt_project(
    manifest: EditManifest | dict[str, Any],
) -> dict[str, Any]:
    """Create a new generic-edited AEDT project; never overwrite the source."""

    return apply_manifest(manifest)


def list_aedt_edit_recipes() -> list[dict[str, Any]]:
    """Return deterministic metadata for reviewed no-launch edit recipes."""

    return list_recipes()


def describe_aedt_edit_recipe(recipe_id: str) -> dict[str, Any]:
    """Describe one exact reviewed recipe ID without starting a solver."""

    return describe_recipe(recipe_id)


def plan_registered_aedt_recipe(recipe_id: str, request: Any) -> dict[str, Any]:
    """Plan an already-normalized request through a reviewed recipe."""

    return plan_recipe(recipe_id, request)


def edit_registered_aedt_recipe(recipe_id: str, request: Any) -> dict[str, Any]:
    """Apply an already-normalized request through a reviewed recipe."""

    return apply_recipe(recipe_id, request)


def plan_polar_srr_project(
    request: PolarSrrFlowformRequest | Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the AutoMS-to-FlowForm Polar-SRR recipe without writing."""

    return plan_polar_srr_flowform(request)


def edit_polar_srr_project(
    request: PolarSrrFlowformRequest | Mapping[str, Any],
) -> dict[str, Any]:
    """Create and statically verify a new FlowForm Polar-SRR AEDT project."""

    return apply_polar_srr_flowform(request)


__all__ = [
    "edit_existing_aedt_project",
    "edit_polar_srr_project",
    "edit_registered_aedt_recipe",
    "describe_aedt_edit_recipe",
    "list_aedt_edit_recipes",
    "plan_existing_aedt_project",
    "plan_polar_srr_project",
    "plan_registered_aedt_recipe",
]
