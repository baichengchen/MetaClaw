"""Discover and dispatch reviewed no-launch AEDT edit recipes.

The registry is intentionally static and fail closed.  Listing or describing a
recipe does not import its implementation module.  Execution imports only the
module and symbols named by a reviewed registration after an exact recipe-ID
lookup; there is no module-name or callable-name input from the request.
"""

from __future__ import annotations

from metaclaw_core.yaml_io import dumps as dump_yaml
import re
from dataclasses import dataclass
from importlib import import_module
from os import PathLike
from types import MappingProxyType, ModuleType
from typing import Any, Callable, Mapping


CATALOG_SCHEMA = "metaclaw.aedt_edit_recipe_catalog/1.0"
DESCRIPTOR_SCHEMA = "metaclaw.aedt_edit_recipe_descriptor/1.0"
_RECIPE_ID = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*\Z")
_PROFILE_MODULE_PREFIX = "metaclaw_core.aedt_edit.profiles."


class RecipeRegistryError(ValueError):
    """Raised when a recipe ID or reviewed registration is invalid."""


@dataclass(frozen=True)
class RecipeDescriptor:
    """JSON-serializable public metadata for one reviewed recipe."""

    recipe_id: str
    title: str
    summary: str
    module: str
    request_schema: str
    plan_schema: str
    evidence_schema: str
    input_contract: tuple[str, ...]
    capabilities: tuple[str, ...]
    verification_scope: str
    limitations: tuple[str, ...]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": DESCRIPTOR_SCHEMA,
            "id": self.recipe_id,
            "title": self.title,
            "summary": self.summary,
            "module": self.module,
            "request_schema": self.request_schema,
            "plan_schema": self.plan_schema,
            "evidence_schema": self.evidence_schema,
            "input_contract": list(self.input_contract),
            "capabilities": list(self.capabilities),
            "verification_scope": self.verification_scope,
            "limitations": list(self.limitations),
            "cli": (
                "python -m metaclaw_core.aedt_edit "
                f"--recipe {self.recipe_id} <request.yaml>"
            ),
        }


@dataclass(frozen=True)
class _RecipeRegistration:
    descriptor: RecipeDescriptor
    request_type_symbol: str
    plan_symbol: str
    apply_symbol: str


_REGISTRATIONS = (
    _RecipeRegistration(
        descriptor=RecipeDescriptor(
            recipe_id="polar_srr_flowform",
            title="AutoMS to FlowForm Polar-SRR",
            summary=(
                "Create a hash-bound FlowForm paper-stack Polar-SRR project from "
                "reviewed AutoMS and Floquet-template AEDT inputs."
            ),
            module="metaclaw_core.aedt_edit.profiles.polar_srr_flowform",
            request_schema="metaclaw.polar_srr_flowform_request/2.0",
            plan_schema="metaclaw.polar_srr_flowform_plan/2.0",
            evidence_schema="metaclaw.polar_srr_flowform_evidence/2.0",
            input_contract=(
                "absolute hash-bound AutoMS source .aedt",
                "absolute hash-bound Floquet-template .aedt",
                "distinct absent target .aedt",
                "closed finite parameter object",
            ),
            capabilities=(
                "seven-layer PET/aluminum/paper stack",
                "outer-minus-inner split ring with radial gap and rotation",
                "dual-polarization Floquet setup and four S11 report definitions",
                "discrete linear-step frequency sweep",
                "create-only publication with independent static reparse",
            ),
            verification_scope=(
                "static_structure_and_recipe_semantics_not_native_aedt_readback"
            ),
            limitations=(
                "Does not launch AEDT or prove native project openability.",
                "Does not solve the project or produce S-parameter samples.",
                "Topology is bound to the reviewed AutoMS and Floquet-template families.",
            ),
        ),
        request_type_symbol="PolarSrrFlowformRequest",
        plan_symbol="plan_polar_srr_flowform",
        apply_symbol="apply_polar_srr_flowform",
    ),
)


def _validate_registrations(
    registrations: tuple[_RecipeRegistration, ...],
) -> Mapping[str, _RecipeRegistration]:
    by_id: dict[str, _RecipeRegistration] = {}
    for registration in registrations:
        descriptor = registration.descriptor
        if _RECIPE_ID.fullmatch(descriptor.recipe_id) is None:
            raise RuntimeError(f"invalid registered AEDT recipe ID: {descriptor.recipe_id!r}")
        if descriptor.recipe_id in by_id:
            raise RuntimeError(f"duplicate registered AEDT recipe ID: {descriptor.recipe_id!r}")
        if not descriptor.module.startswith(_PROFILE_MODULE_PREFIX):
            raise RuntimeError(
                f"AEDT recipe {descriptor.recipe_id!r} is outside the reviewed profile namespace"
            )
        for label, symbol in (
            ("request type", registration.request_type_symbol),
            ("plan", registration.plan_symbol),
            ("apply", registration.apply_symbol),
        ):
            if not symbol.isidentifier():
                raise RuntimeError(
                    f"AEDT recipe {descriptor.recipe_id!r} has invalid {label} symbol"
                )
        schemas = (
            descriptor.request_schema,
            descriptor.plan_schema,
            descriptor.evidence_schema,
        )
        if any(not schema.startswith("metaclaw.") or "/" not in schema for schema in schemas):
            raise RuntimeError(f"AEDT recipe {descriptor.recipe_id!r} has invalid schemas")
        if not descriptor.input_contract or not descriptor.capabilities or not descriptor.limitations:
            raise RuntimeError(f"AEDT recipe {descriptor.recipe_id!r} has incomplete metadata")
        try:
            dump_yaml(descriptor.to_mapping(), sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"AEDT recipe {descriptor.recipe_id!r} metadata is not finite YAML"
            ) from exc
        by_id[descriptor.recipe_id] = registration
    if not by_id:
        raise RuntimeError("at least one reviewed AEDT recipe must be registered")
    return MappingProxyType(by_id)


_REGISTRY = _validate_registrations(_REGISTRATIONS)


def recipe_ids() -> tuple[str, ...]:
    """Return canonical recipe IDs in deterministic order."""

    return tuple(sorted(_REGISTRY))


def _registration(recipe_id: str) -> _RecipeRegistration:
    if not isinstance(recipe_id, str) or _RECIPE_ID.fullmatch(recipe_id) is None:
        raise RecipeRegistryError("recipe ID must be a canonical lowercase underscore name")
    try:
        return _REGISTRY[recipe_id]
    except KeyError as exc:
        available = ", ".join(recipe_ids())
        raise RecipeRegistryError(
            f"unknown AEDT edit recipe {recipe_id!r}; available recipes: {available}"
        ) from exc


def list_recipes() -> list[dict[str, Any]]:
    """Return deterministic YAML-ready metadata for every reviewed recipe."""

    return [_REGISTRY[recipe_id].descriptor.to_mapping() for recipe_id in recipe_ids()]


def recipe_catalog() -> dict[str, Any]:
    """Return the versioned recipe catalog used by CLI introspection."""

    recipes = list_recipes()
    return {
        "schema": CATALOG_SCHEMA,
        "recipe_count": len(recipes),
        "recipes": recipes,
        "execution": {
            "copy_on_write": True,
            "aedt_launch_surface": False,
            "dynamic_module_names_from_requests": False,
        },
    }


def describe_recipe(recipe_id: str) -> dict[str, Any]:
    """Return one exact recipe descriptor or fail closed for unknown IDs."""

    return _registration(recipe_id).descriptor.to_mapping()


def _load_module(registration: _RecipeRegistration) -> ModuleType:
    try:
        return import_module(registration.descriptor.module)
    except ImportError as exc:
        raise RecipeRegistryError(
            f"registered AEDT recipe {registration.descriptor.recipe_id!r} could not be loaded"
        ) from exc


def _load_callable(module: ModuleType, symbol: str, recipe_id: str) -> Callable[..., Any]:
    value = getattr(module, symbol, None)
    if not callable(value):
        raise RecipeRegistryError(
            f"registered AEDT recipe {recipe_id!r} is missing callable {symbol!r}"
        )
    return value


def _load_request(registration: _RecipeRegistration, path: str | PathLike[str]) -> Any:
    module = _load_module(registration)
    request_type = getattr(module, registration.request_type_symbol, None)
    loader = getattr(request_type, "from_yaml_file", None)
    if not callable(loader):
        raise RecipeRegistryError(
            f"registered AEDT recipe {registration.descriptor.recipe_id!r} "
            "has no request-file loader"
        )
    return loader(path)


def plan_recipe(recipe_id: str, request: Any) -> dict[str, Any]:
    """Plan an already-normalized request through one exact reviewed recipe."""

    registration = _registration(recipe_id)
    module = _load_module(registration)
    plan = _load_callable(module, registration.plan_symbol, recipe_id)
    return plan(request)


def apply_recipe(recipe_id: str, request: Any) -> dict[str, Any]:
    """Apply an already-normalized request through one exact reviewed recipe."""

    registration = _registration(recipe_id)
    module = _load_module(registration)
    apply = _load_callable(module, registration.apply_symbol, recipe_id)
    return apply(request)


def plan_recipe_file(recipe_id: str, path: str | PathLike[str]) -> dict[str, Any]:
    """Strictly load and plan a recipe request file."""

    registration = _registration(recipe_id)
    return plan_recipe(recipe_id, _load_request(registration, path))


def apply_recipe_file(recipe_id: str, path: str | PathLike[str]) -> dict[str, Any]:
    """Strictly load and apply a recipe request file."""

    registration = _registration(recipe_id)
    return apply_recipe(recipe_id, _load_request(registration, path))


__all__ = [
    "CATALOG_SCHEMA",
    "DESCRIPTOR_SCHEMA",
    "RecipeDescriptor",
    "RecipeRegistryError",
    "apply_recipe",
    "apply_recipe_file",
    "describe_recipe",
    "list_recipes",
    "plan_recipe",
    "plan_recipe_file",
    "recipe_catalog",
    "recipe_ids",
]
