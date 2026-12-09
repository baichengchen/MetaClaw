"""filterlib: coupling-matrix filter synthesis, realization, and export.

Core synthesis (spec.py, synthesis.py, response.py) implements Cameron's
generalized Chebyshev method (IEEE T-MTT 2003 / Cameron-Kudsia-Mansour):
polynomial synthesis, N+2 transversal coupling matrix, Givens-rotation
reduction to folded form, and coupling-matrix S-parameter evaluation.

Topology-constrained extensions include true branched graphs, hard-pinned
cross-couplings, and the three-parallel-path contract in parallel_paths.py.
Those results are circuit models until a separately bound physical realization
and full-wave evidence package exists.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_CATALOG_EXPORTS = frozenset(
    {
        "CATALOG_SCHEMA",
        "CatalogError",
        "CatalogValidationError",
        "Entrypoint",
        "catalog_payload",
        "describe_entrypoint",
        "list_entrypoints",
        "validate_catalog",
        "validate_entrypoints",
    }
)

__all__ = sorted(_CATALOG_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily expose the standard-library-only entrypoint catalog API."""

    if name not in _CATALOG_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(".catalog", __name__), name)
