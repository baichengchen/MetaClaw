"""Small typed-parameter fallback for the injected existing ADO controller.

The audited legacy GA operates on registered binary surface cells, not arbitrary
physical parameter registries. This documented fallback supplies those missing
operators only. The mandatory compiler validates real geometry and maps it to
the solver domain; this module never invents masks or executes a solver.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Mapping, Sequence

from .contracts import (AgentProposal, Candidate, ContractError, DiversifyProposal,
                        FocusProposal, MutationProposal, SamplingProtocol,
                        SeedsProposal, Stage, finite, identifier, primitive)
from .defaults import DEFAULTS, MUTATION_SIGMAS
from .metrics import RankScore


@dataclass(frozen=True)
class ParameterGene:
    parameter_id: str
    group_id: str
    unit: str
    dtype: str
    initial_value: float | int | str
    lower_bound: float | int | None = None
    upper_bound: float | int | None = None
    allowed_values: tuple[float | int | str, ...] = ()
    frozen: bool = False

    def __post_init__(self) -> None:
        for name in ("parameter_id", "group_id", "unit"):
            identifier(getattr(self, name), name)
        if self.dtype not in {"continuous", "integer", "categorical"} or type(self.frozen) is not bool:
            raise ContractError("gene dtype/frozen contract is invalid")
        if type(self.allowed_values) is not tuple:
            raise ContractError("allowed gene values must be immutable")
        if self.dtype == "categorical":
            if len(self.allowed_values) < 2 or len(set(self.allowed_values)) != len(self.allowed_values) or self.initial_value not in self.allowed_values:
                raise ContractError("categorical gene requires distinct registered values and a legal initial value")
            if self.lower_bound is not None or self.upper_bound is not None:
                raise ContractError("categorical genes cannot have Gaussian numerical bounds")
            for value in self.allowed_values:
                if not isinstance(value, str):
                    finite(value, "categorical value")
        else:
            lo, hi = finite(self.lower_bound, "gene lower bound"), finite(self.upper_bound, "gene upper bound")
            if lo >= hi or self.allowed_values:
                raise ContractError("numerical gene requires ordered bounds and no categorical values")
            if self.dtype == "integer" and (type(self.lower_bound) is not int or type(self.upper_bound) is not int):
                raise ContractError("integer gene requires integer bounds")
        self.validate(self.initial_value)

    def validate(self, value: Any) -> None:
        if self.dtype == "categorical":
            if value not in self.allowed_values or isinstance(value, bool):
                raise ContractError(f"{self.parameter_id}: unregistered categorical value")
        else:
            number = finite(value, self.parameter_id)
            if not self.lower_bound <= number <= self.upper_bound or (self.dtype == "integer" and type(value) is not int):
                raise ContractError(f"{self.parameter_id}: outside typed approved bounds")
        if self.frozen and value != self.initial_value:
            raise ContractError(f"{self.parameter_id}: frozen gene changed")


@dataclass(frozen=True)
class ScreeningTrial:
    candidate: Candidate
    group_id: str
    direction: str


Compiler = Callable[[tuple[tuple[str, float | int | str], ...], str, tuple[str, ...], str], Candidate]


class ParameterGenerator:
    """Seeded tournament/crossover/mutation operators with a mandatory compiler.

    Population input is already sorted by the controller's feasible/W/S order.
    Bounds use rejection sampling (never relaxed/clipped); integer draws use
    Python's documented nearest-even rounding. Categorical mutation chooses a
    different registered category without applying numerical noise.
    """
    def __init__(self, genes: tuple[ParameterGene, ...], compiler: Compiler, *,
                 seed: int = DEFAULTS.master_seed, max_attempts_per_slot: int = DEFAULTS.max_attempts_per_slot,
                 topology_generator: Any = None) -> None:
        if type(genes) is not tuple or not genes or len({gene.parameter_id for gene in genes}) != len(genes):
            raise ContractError("generator requires an immutable unique typed gene registry")
        if type(seed) is not int or seed < 0 or type(max_attempts_per_slot) is not int or max_attempts_per_slot <= 0:
            raise ContractError("seed/attempt bound must be positive integers")
        self.genes, self.compiler = genes, compiler
        self.seed, self.max_attempts_per_slot = seed, max_attempts_per_slot
        self.topology_generator = topology_generator
        self.rng = random.Random(seed)
        self.next_candidate_index = 1
        self.seen_masks: set[tuple[str, str]] = set()
        self.statistics = {"proposal_attempts": 0, "invalid_geometry": 0, "duplicates": 0, "generated": 0,
                           "focused_offspring": 0, "joint_offspring": 0}
        self.screening_unavailable: list[str] = []

    def _values(self, candidate: Candidate | None = None) -> dict[str, float | int | str]:
        values = {gene.parameter_id: gene.initial_value for gene in self.genes} if candidate is None else dict(candidate.parameters)
        if set(values) != {gene.parameter_id for gene in self.genes}:
            raise ContractError("candidate does not match the frozen gene registry")
        for gene in self.genes:
            gene.validate(values[gene.parameter_id])
        return values

    def _parent(self, population: tuple[Candidate, ...]) -> Candidate | None:
        if not population:
            return None
        indices = self.rng.sample(range(len(population)), min(DEFAULTS.tournament_size, len(population)))
        return population[min(indices)]

    def _compile(self, values: Mapping[str, float | int | str], parents: tuple[str, ...], action: str,
                 protocol: SamplingProtocol) -> Candidate:
        self.statistics["proposal_attempts"] += 1
        ordered = tuple((gene.parameter_id, values[gene.parameter_id]) for gene in self.genes)
        for gene in self.genes:
            gene.validate(values[gene.parameter_id])
        candidate_id = f"ado-c{self.next_candidate_index:08d}"
        candidate = self.compiler(ordered, candidate_id, parents, action)
        if not isinstance(candidate, Candidate) or candidate.candidate_id != candidate_id or candidate.parameters != ordered or candidate.parent_ids != parents or candidate.genesis_action != action:
            raise ContractError("compiler changed canonical candidate identity or typed parameters")
        key = (candidate.mask_revision, protocol.protocol_id)
        if key in self.seen_masks:
            self.statistics["duplicates"] += 1
            raise ContractError("compiled candidate duplicates an already proposed mask/protocol")
        self.seen_masks.add(key)
        self.next_candidate_index += 1
        self.statistics["generated"] += 1
        return candidate

    def _mutate(self, gene: ParameterGene, value: float | int | str, sigma: float, *, uniform: bool = False) -> float | int | str:
        if gene.dtype == "categorical":
            return self.rng.choice(tuple(item for item in gene.allowed_values if item != value))
        lo, hi = gene.lower_bound, gene.upper_bound
        for _ in range(self.max_attempts_per_slot):
            normalized = self.rng.random() if uniform else (value - lo) / (hi - lo) + self.rng.gauss(0, sigma)
            if 0 <= normalized <= 1:
                result = lo + normalized * (hi - lo)
                return round(result) if gene.dtype == "integer" else result
        raise ContractError("bounded mutation rejected every draw")

    def _offspring(self, population: tuple[Candidate, ...], action: AgentProposal | None,
                   *, focused: bool, diversify: bool) -> tuple[dict[str, float | int | str], tuple[str, ...]]:
        first, second = self._parent(population), self._parent(population)
        values, other = self._values(first), self._values(second)
        groups = frozenset(action.parameter_group_ids) if focused and isinstance(action, FocusProposal) else None
        active = tuple(gene for gene in self.genes if not gene.frozen and (groups is None or gene.group_id in groups))
        if not active:
            raise ContractError("no editable genes in this declared parameter domain")
        if self.rng.random() < DEFAULTS.crossover_probability:
            for gene in active:
                if self.rng.random() < 0.5:
                    values[gene.parameter_id] = other[gene.parameter_id]
        profile = action.mutation_profile if isinstance(action, (MutationProposal, FocusProposal)) else "MEDIUM"
        probability = 1 / len(active)
        for gene in active:
            if diversify or self.rng.random() < probability:
                values[gene.parameter_id] = self._mutate(gene, values[gene.parameter_id], MUTATION_SIGMAS[profile], uniform=diversify)
        parents = tuple(dict.fromkeys(parent.candidate_id for parent in (first, second) if parent is not None))
        return values, parents

    def next_batch(self, population: tuple[Candidate, ...], count: int, action: AgentProposal | None,
                   stage: Stage, protocol: SamplingProtocol) -> tuple[Candidate, ...]:
        if type(count) is not int or count <= 0:
            raise ContractError("logical batch count must be positive")
        if stage == Stage.TOPOLOGY_REFINEMENT:
            if self.topology_generator is None:
                raise ContractError("BLOCKED_CAPABILITY: no registered topology generator for this physical representation")
            return tuple(self.topology_generator.next_batch(population, count, action, stage, protocol))
        if stage == Stage.BASELINE and not population:
            if count != 1:
                raise ContractError("baseline evaluation is exactly the supplied initial candidate")
            return (self._compile(self._values(), (), "INITIAL", protocol),)
        result: list[Candidate] = []
        focus_count = math.floor(DEFAULTS.focused_fraction * count) if isinstance(action, FocusProposal) else 0
        diversify_count = math.floor(action.fraction * count) if isinstance(action, DiversifyProposal) else 0
        seeds = action.seeds if isinstance(action, SeedsProposal) else ()
        if len(seeds) > count // 4:
            raise ContractError("seed injection exceeds the frozen 25 percent quota")
        for slot in range(count):
            last_error = ""
            for _ in range(self.max_attempts_per_slot):
                try:
                    if slot < len(seeds):
                        seed = seeds[slot]
                        parent = next((candidate for candidate in population if candidate.candidate_id == seed.parent_id), None)
                        if parent is None:
                            raise ContractError("bounded seed parent is not in the retained population")
                        values = self._values(parent) | dict(seed.parameters)
                        parents = (parent.candidate_id,)
                    else:
                        values, parents = self._offspring(population, action, focused=slot < focus_count, diversify=slot < diversify_count)
                    candidate = self._compile(values, parents, "CONTINUE" if action is None else action.operation, protocol)
                    result.append(candidate)
                    self.statistics["focused_offspring" if slot < focus_count else "joint_offspring"] += 1
                    break
                except ContractError as error:
                    last_error = str(error)
                    self.statistics["invalid_geometry"] += int("duplicates" not in last_error)
                    if slot < len(seeds):
                        break  # An invalid explicit seed is not silently rewritten.
            else:
                raise ContractError(f"candidate slot {slot} exhausted {self.max_attempts_per_slot} attempts: {last_error}")
            if len(result) != slot + 1:
                raise ContractError(f"bounded seed rejected: {last_error}")
        return tuple(result)

    def screening_candidates(self, initial: Candidate, protocol: SamplingProtocol, *,
                             max_groups: int = DEFAULTS.screening_max_groups,
                             normalized_step: float = DEFAULTS.screening_normalized_step,
                             logical_batch_size: int = DEFAULTS.logical_batch_size) -> tuple[ScreeningTrial, ...]:
        """Paired legal 5%-range perturbations, padded with seeded joint trials.

        Padding preserves the frozen review batch. Failed perturbations remain
        explicitly unknown; no invalid geometry becomes a phantom evaluation.
        The controller separately admits this work against the 10% time cap.
        """
        if type(max_groups) is not int or not 1 <= max_groups <= DEFAULTS.screening_max_groups:
            raise ContractError("screening group limit exceeds the registered bound")
        step = finite(normalized_step, "screening normalized step")
        if not 0 < step <= 1 or type(logical_batch_size) is not int or logical_batch_size <= 0:
            raise ContractError("invalid screening step or logical batch size")
        initial_values = self._values(initial)
        groups = tuple(dict.fromkeys(gene.group_id for gene in self.genes if not gene.frozen))[:max_groups]
        trials = []
        for group in groups:
            for direction in (-1, 1):
                values = dict(initial_values)
                try:
                    for gene in self.genes:
                        if gene.frozen or gene.group_id != group:
                            continue
                        if gene.dtype == "categorical":
                            choices = gene.allowed_values
                            position = choices.index(values[gene.parameter_id])
                            values[gene.parameter_id] = choices[(position + direction) % len(choices)]
                        else:
                            value = values[gene.parameter_id] + direction * step * (gene.upper_bound - gene.lower_bound)
                            values[gene.parameter_id] = round(value) if gene.dtype == "integer" else value
                    candidate = self._compile(values, (initial.candidate_id,), "SCREENING", protocol)
                    trials.append(ScreeningTrial(candidate, group, "minus" if direction < 0 else "plus"))
                except ContractError as error:
                    self.screening_unavailable.append(f"{group}/{direction}: {error}")
        target = max(logical_batch_size, math.ceil((len(trials) + 1) / logical_batch_size) * logical_batch_size)
        while len(trials) < target:
            candidates = self.next_batch((initial,), 1, None, Stage.PARAMETER_SEARCH, protocol)
            trials.append(ScreeningTrial(candidates[0], "joint", "seeded"))
        return tuple(trials)

    def checkpoint(self) -> dict[str, Any]:
        return {"schema_version": "ado.parameter-generator.v1", "genes": primitive(self.genes), "seed": self.seed,
                "max_attempts_per_slot": self.max_attempts_per_slot, "next_candidate_index": self.next_candidate_index,
                "rng_state": primitive(self.rng.getstate()), "seen_masks": primitive(sorted(self.seen_masks)),
                "statistics": dict(self.statistics), "screening_unavailable": list(self.screening_unavailable),
                "topology_state": None if self.topology_generator is None else primitive(self.topology_generator.checkpoint())}

    def diversity(self, population: Sequence[Candidate]) -> float:
        return parameter_diversity(population, self.genes)

    def restore(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != "ado.parameter-generator.v1" or state["genes"] != primitive(self.genes) or state["seed"] != self.seed or state["max_attempts_per_slot"] != self.max_attempts_per_slot:
            raise ContractError("generator checkpoint registry or seeded policy differs")
        rng = state["rng_state"]
        if not isinstance(rng, (list, tuple)) or len(rng) != 3 or rng[0] != 3 or len(rng[1]) != 625:
            raise ContractError("unsupported inert RNG state")
        if any(type(value) is not int or not 0 <= value < 2**32 for value in rng[1][:-1]) or type(rng[1][-1]) is not int or not 0 <= rng[1][-1] <= 624:
            raise ContractError("invalid inert RNG integer state")
        if rng[2] is not None:
            finite(rng[2], "RNG normal cache")
        self.rng.setstate((3, tuple(rng[1]), rng[2]))
        self.next_candidate_index = state["next_candidate_index"]
        self.seen_masks = {tuple(key) for key in state["seen_masks"]}
        self.statistics = dict(state["statistics"])
        self.screening_unavailable = list(state["screening_unavailable"])
        if state["topology_state"] is not None:
            if self.topology_generator is None:
                raise ContractError("checkpoint requires its registered topology generator")
            self.topology_generator.restore(state["topology_state"])


def parameter_diversity(population: Sequence[Candidate], genes: tuple[ParameterGene, ...]) -> float:
    """Mean pairwise per-gene distance: range-normalized numbers, 0/1 categories."""
    active = tuple(gene for gene in genes if not gene.frozen)
    if len(population) < 2 or not active:
        return 0.0
    distances = []
    for index, first in enumerate(population):
        left = dict(first.parameters)
        for second in population[index + 1:]:
            right = dict(second.parameters)
            values = []
            for gene in active:
                gene.validate(left[gene.parameter_id]); gene.validate(right[gene.parameter_id])
                values.append(float(left[gene.parameter_id] != right[gene.parameter_id]) if gene.dtype == "categorical" else
                              abs(left[gene.parameter_id] - right[gene.parameter_id]) / (gene.upper_bound - gene.lower_bound))
            distances.append(sum(values) / len(values))
    return sum(distances) / len(distances)


def screening_effects(baseline: RankScore, trials: Sequence[ScreeningTrial], scores: Mapping[str, RankScore]) -> tuple[dict[str, Any], ...]:
    result = []
    for trial in trials:
        score = scores.get(trial.candidate.candidate_id)
        comparable = score is not None and score.protocol_id == baseline.protocol_id
        result.append({"candidate_id": trial.candidate.candidate_id, "group_id": trial.group_id, "direction": trial.direction,
                       "status": "MEASURED_LOCAL_EFFECT" if comparable else "UNKNOWN_UNTESTED_OR_INCOMPARABLE",
                       "delta_worst_violation": None if not comparable or score.worst_violation is None or baseline.worst_violation is None else score.worst_violation - baseline.worst_violation,
                       "delta_summed_violation": None if not comparable or score.summed_violation is None or baseline.summed_violation is None else score.summed_violation - baseline.summed_violation,
                       "global_causality_established": False})
    return tuple(result)
