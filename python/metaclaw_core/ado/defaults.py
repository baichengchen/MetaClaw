"""Versioned algorithm defaults with provenance; physical inputs are not guessed."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

from .contracts import Band, ContractError, ProblemSpec, SamplingProtocol, finite, identifier, integer

DEFAULTS_VERSION = "ado.defaults.v1"
MUTATION_SIGMAS = {"SMALL": 0.025, "MEDIUM": 0.05, "LARGE": 0.1}


@dataclass(frozen=True)
class AlgorithmDefaults:
    total_active_seconds: float = 1800.0
    minimum_active_seconds: float = 600.0
    maximum_active_seconds: float = 86400.0
    logical_batch_size: int = 32
    minimum_population_size: int = 64
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.8
    master_seed: int = 42
    search_timeout_seconds: float = 30.0
    setup_timeout_seconds: float = 120.0
    automatic_retries: int = 0
    strategy_horizon_batches: int = 2
    screening_max_groups: int = 8
    screening_normalized_step: float = 0.05
    screening_time_fraction: float = 0.1
    minimum_parameter_batches: int = 6
    stagnation_window: int = 4
    improvement_absolute: float = 0.001
    improvement_relative: float = 0.01
    minimum_topology_batches: int = 2
    minimum_verification_reserve_seconds: float = 15.0
    max_seed_fraction: float = 0.25
    focused_fraction: float = 0.75
    low_diversity_unique_fraction: float = 0.5
    low_diversity_distance: float = 0.05
    max_attempts_per_slot: int = 20
    max_exported_candidates: int = 5
    numerical_consecutive_limit: int = 3
    numerical_batch_fraction_limit: float = 0.2
    fresh_relative_residual_limit: float = 1e-8
    passivity_tolerance: float = 1e-9
    accepted_power_relative_floor: float = 1e-12
    worker_poll_seconds: float = 2.0
    worker_lease_seconds: float = 60.0
    worker_quiesce_seconds: float = 30.0
    topology_default_edit_units: int = 1
    topology_max_edit_units: int = 4
    topology_edge_change_fraction: float = 0.01


DEFAULTS = AlgorithmDefaults()


@dataclass(frozen=True)
class ResolvedRunConfig:
    total_active_seconds: float
    logical_batch_size: int
    population_size: int
    elite_count: int
    master_seed: int
    model: str | None
    origins: tuple[tuple[str, str], ...]
    schema_version: str = "ado.config.v1"
    defaults_version: str = DEFAULTS_VERSION

    def __post_init__(self) -> None:
        duration = finite(self.total_active_seconds, "total_active_seconds")
        if not DEFAULTS.minimum_active_seconds <= duration <= DEFAULTS.maximum_active_seconds:
            raise ContractError("total_active_seconds must be between 600 and 86400")
        integer(self.logical_batch_size, "logical_batch_size", minimum=1)
        integer(self.population_size, "population_size", minimum=3)
        integer(self.elite_count, "elite_count", minimum=1)
        integer(self.master_seed, "master_seed")
        if self.model is not None:
            identifier(self.model, "model")
        if type(self.origins) is not tuple or any(type(pair) is not tuple or len(pair) != 2 or pair[1] not in {"user", "existing_repository", "spec_default"} for pair in self.origins):
            raise ContractError("configuration origins must be immutable named resolution records")
        if self.elite_count >= self.population_size or self.population_size < self.logical_batch_size + self.elite_count:
            raise ContractError("population must contain a full logical batch and preserved elites")
        if self.schema_version != "ado.config.v1" or self.defaults_version != DEFAULTS_VERSION:
            raise ContractError("unsupported resolved configuration version")


def resolve_run_config(user: Mapping[str, Any] | None = None, existing: Mapping[str, Any] | None = None) -> ResolvedRunConfig:
    user, existing = dict(user or {}), dict(existing or {})
    allowed = {"total_active_seconds", "logical_batch_size", "population_size", "elite_count", "master_seed", "model"}
    if set(user) - allowed:
        raise ContractError(f"unsupported configuration fields: {sorted(set(user) - allowed)}")
    values: dict[str, Any] = {}
    origins: list[tuple[str, str]] = []
    fallbacks = {"total_active_seconds": DEFAULTS.total_active_seconds, "logical_batch_size": DEFAULTS.logical_batch_size, "elite_count": DEFAULTS.elite_count, "master_seed": DEFAULTS.master_seed, "model": None}
    for name in ("total_active_seconds", "logical_batch_size", "elite_count", "master_seed", "model", "population_size"):
        fallback = max(DEFAULTS.minimum_population_size, values["logical_batch_size"] + values["elite_count"]) if name == "population_size" else fallbacks[name]
        source = "user" if user.get(name) is not None else "existing_repository" if existing.get(name) is not None and name in {"logical_batch_size", "population_size", "elite_count", "model"} else "spec_default"
        value = user[name] if source == "user" else existing[name] if source == "existing_repository" else fallback
        if name == "population_size" and source == "existing_repository" and (type(value) is not int or value < max(3, values["logical_batch_size"] + values["elite_count"])):
            value, source = fallback, "spec_default"
        if name in {"logical_batch_size", "elite_count", "master_seed"}:
            integer(value, name, minimum=0 if name == "master_seed" else 1)
        values[name] = value
        origins.append((name, source))
    return ResolvedRunConfig(**values, origins=tuple(origins))


def demo_problem(*, problem_revision: str = "triband-demo-v1", coordinate_transform: str | None = None) -> ProblemSpec:
    bands = (Band("band_24", 2400000000, 2500000000, 10000000),
             Band("band_5", 5150000000, 5850000000, 25000000),
             Band("band_6", 5925000000, 7125000000, 25000000))
    coarse = SamplingProtocol("triband-coarse-v1", tuple(f for band in bands for f in band.coarse_frequencies), tuple(range(0, 360, 15)), False)
    full = SamplingProtocol("triband-full-v1", tuple(f for band in bands for f in band.full_frequencies), tuple(range(0, 360, 5)), True)
    return ProblemSpec(problem_revision, bands, coarse, full, coordinate_transform=coordinate_transform)


def defaults_document() -> dict[str, Any]:
    return {"schema_version": DEFAULTS_VERSION, "algorithm": {field.name: getattr(DEFAULTS, field.name) for field in fields(DEFAULTS)},
            "mutation_sigmas": dict(MUTATION_SIGMAS), "required_physical_inputs_have_no_defaults": True}
