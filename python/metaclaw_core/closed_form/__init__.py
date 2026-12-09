"""Bounded analytic EM benchmarks; no symbolic evaluation or solver dispatch."""

from .api import InputError, describe, describe_catalog, evaluate, list_evaluators

__all__ = ["InputError", "describe", "describe_catalog", "evaluate", "list_evaluators"]
