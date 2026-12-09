"""Immutable, dependency-free ADO contracts; no solver or transport imports.

Revision identifiers are opaque caller-owned identities. Compatibility uses exact
recorded data, never a label as a substitute for the physical contract.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from metaclaw_core.yaml_io import loads
import math
from typing import Any, Mapping, TypeAlias


class ContractError(ValueError):
    """An inert input failed its explicit contract."""


def finite(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError(f"{name}: expected a finite number")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ContractError(f"{name}: must be >= {minimum}")
    return result


def integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{name}: expected integer >= {minimum}")
    return value


def identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ContractError(f"{name}: expected a nonempty identifier of at most 256 characters")
    if any(ord(character) < 32 for character in value):
        raise ContractError(f"{name}: control characters are prohibited")
    return value


def strict_object(value: Any, required: set[str], optional: set[str] = frozenset()) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("expected an object")
    extra = set(value) - required - optional
    missing = required - set(value)
    if extra or missing:
        raise ContractError(f"unknown fields: {sorted(extra)}; missing fields: {sorted(missing)}")
    return dict(value)


def primitive(value: Any) -> Any:
    """Inert data conversion. Nonfinite values never become zero/null."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: primitive(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): primitive(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [primitive(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError("nonfinite data value")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ContractError(f"unsupported data type {type(value).__name__}")


def strict_yaml(text: str, *, max_bytes: int = 65536) -> dict[str, Any]:
    if not isinstance(text, str) or len(text.encode("utf-8")) > max_bytes:
        raise ContractError("YAML message exceeds its size limit")
    try:
        value = loads(text, max_bytes=max_bytes)
    except (ValueError, RecursionError) as error:
        raise ContractError(f"invalid complete YAML message: {error}") from error
    if not isinstance(value, dict):
        raise ContractError("YAML message must be a mapping")
    primitive(value)
    return value


# Import compatibility for existing consumers; all parsing is owned YAML.
strict_json = strict_yaml


class Stage(str, Enum):
    READINESS = "READINESS"
    BASELINE = "BASELINE"
    PARAMETER_SEARCH = "PARAMETER_SEARCH"
    TOPOLOGY_REFINEMENT = "TOPOLOGY_REFINEMENT"
    VERIFICATION = "VERIFICATION"
    FINALIZE = "FINALIZE"


class RunStatus(str, Enum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    PAUSING = "PAUSING"
    PAUSED = "PAUSED"
    BLOCKED_CAPABILITY = "BLOCKED_CAPABILITY"
    VERIFIED_SUCCESS = "VERIFIED_SUCCESS"
    SYNTHETIC_TEST_SUCCESS = "SYNTHETIC_TEST_SUCCESS"
    COMPLETED_TARGETS_UNMET = "COMPLETED_TARGETS_UNMET"
    COMPLETED_UNVERIFIED = "COMPLETED_UNVERIFIED"
    CANCELLED = "CANCELLED"


class EvaluationStatus(str, Enum):
    OK = "OK"
    CANDIDATE_DEGENERATE = "CANDIDATE_DEGENERATE"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    BLOCKED_CAPABILITY = "BLOCKED_CAPABILITY"


@dataclass(frozen=True)
class Band:
    band_id: str
    lower_hz: int
    upper_hz: int
    verification_step_hz: int

    def __post_init__(self) -> None:
        identifier(self.band_id, "band_id")
        integer(self.lower_hz, "lower_hz", minimum=1)
        integer(self.upper_hz, "upper_hz", minimum=self.lower_hz)
        integer(self.verification_step_hz, "verification_step_hz", minimum=1)
        if (self.upper_hz - self.lower_hz) // self.verification_step_hz > 100000:
            raise ContractError("frequency protocol exceeds the bounded sample count")
        if (self.upper_hz - self.lower_hz) % self.verification_step_hz:
            raise ContractError("frequency spacing must include both band endpoints exactly")
        if len(self.full_frequencies) < 5:
            raise ContractError("each band must contain at least five full samples")

    @property
    def full_frequencies(self) -> tuple[int, ...]:
        return tuple(range(self.lower_hz, self.upper_hz + 1, self.verification_step_hz))

    @property
    def coarse_frequencies(self) -> tuple[int, ...]:
        full = self.full_frequencies
        return tuple(full[j * (len(full) - 1) // 4] for j in range(5))


@dataclass(frozen=True)
class Requirements:
    max_s11_db: float = -10.0
    min_radiation_efficiency: float = 0.5
    min_total_realized_gain_dbi: float = 0.0
    max_azimuthal_ripple_db: float = 6.0

    def __post_init__(self) -> None:
        for field in fields(self):
            finite(getattr(self, field.name), field.name)
        if self.max_s11_db > 0 or not 0 < self.min_radiation_efficiency <= 1 or self.max_azimuthal_ripple_db < 0:
            raise ContractError("invalid physical acceptance threshold")


@dataclass(frozen=True)
class NormalizationScales:
    matching_db: float = 3.0
    radiation_efficiency_absolute: float = 0.1
    realized_gain_db: float = 3.0
    azimuthal_ripple_db: float = 3.0

    def __post_init__(self) -> None:
        for field in fields(self):
            if finite(getattr(self, field.name), field.name) <= 0:
                raise ContractError("normalization scales must be positive")


@dataclass(frozen=True)
class SamplingProtocol:
    protocol_id: str
    frequencies_hz: tuple[int, ...]
    azimuths_deg: tuple[int, ...]
    full: bool
    elevation_deg: int = 0

    def __post_init__(self) -> None:
        identifier(self.protocol_id, "protocol_id")
        for name in ("frequencies_hz", "azimuths_deg"):
            values = getattr(self, name)
            if type(values) is not tuple or not values or tuple(sorted(set(values))) != values:
                raise ContractError(f"{name}: expected immutable sorted unique samples")
            for value in values:
                integer(value, name, minimum=1 if name == "frequencies_hz" else 0)
        if self.azimuths_deg[0] != 0 or self.azimuths_deg[-1] >= 360:
            raise ContractError("azimuths must include zero and exclude 360 degrees")
        if type(self.full) is not bool or self.elevation_deg != 0:
            raise ContractError("this protocol supports only the declared horizontal coverage circle")


@dataclass(frozen=True)
class ProblemSpec:
    problem_revision: str
    bands: tuple[Band, ...]
    coarse: SamplingProtocol
    full: SamplingProtocol
    requirements: Requirements = Requirements()
    normalization: NormalizationScales = NormalizationScales()
    envelope_m: tuple[float, float, float] = (0.05, 0.05, 0.005)
    reference_impedance_ohm: float = 50.0
    coordinate_transform: str | None = None
    schema_version: str = "ado.problem.v1"

    def __post_init__(self) -> None:
        identifier(self.problem_revision, "problem_revision")
        if self.schema_version != "ado.problem.v1" or type(self.bands) is not tuple or not self.bands:
            raise ContractError("unsupported or mutable problem contract")
        if len({band.band_id for band in self.bands}) != len(self.bands):
            raise ContractError("duplicate band ID")
        expected = tuple(f for band in self.bands for f in band.full_frequencies)
        if expected != tuple(sorted(set(expected))) or self.full.frequencies_hz != expected:
            raise ContractError("full protocol must contain exactly the specified nonoverlapping bands")
        coarse = tuple(f for band in self.bands for f in band.coarse_frequencies)
        if self.coarse.frequencies_hz != coarse or not self.full.full or self.coarse.full:
            raise ContractError("coarse/full protocol does not match the frozen band definition")
        if not set(self.coarse.azimuths_deg).issubset(self.full.azimuths_deg):
            raise ContractError("coarse angular samples must be a subset of full samples")
        if type(self.envelope_m) is not tuple or len(self.envelope_m) != 3:
            raise ContractError("envelope requires three immutable SI dimensions")
        for dimension in self.envelope_m:
            if finite(dimension, "envelope_m") <= 0:
                raise ContractError("envelope dimensions must be positive")
        if self.reference_impedance_ohm != 50.0:
            raise ContractError("demonstration requires one real 50-ohm reference")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    physical_revision: str
    mask_revision: str
    parameters: tuple[tuple[str, float | int | str], ...] = ()
    parent_ids: tuple[str, ...] = ()
    genesis_action: str = "INITIAL"
    topology_delta: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("candidate_id", "physical_revision", "mask_revision", "genesis_action"):
            identifier(getattr(self, name), name)
        if any(type(getattr(self, name)) is not tuple for name in ("parameters", "parent_ids", "topology_delta")):
            raise ContractError("candidate fields must be immutable tuples")
        names: set[str] = set()
        for pair in self.parameters:
            if type(pair) is not tuple or len(pair) != 2:
                raise ContractError("parameter requires an immutable ID/value pair")
            name, value = pair
            identifier(name, "parameter ID")
            if name in names:
                raise ContractError("duplicate parameter ID")
            names.add(name)
            if not isinstance(value, str):
                finite(value, name)
        for value in self.parent_ids + self.topology_delta:
            identifier(value, "candidate reference")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Candidate:
        data = strict_object(value, {field.name for field in fields(cls)})
        for name in ("parameters", "parent_ids", "topology_delta"):
            data[name] = tuple(tuple(v) for v in data[name]) if name == "parameters" else tuple(data[name])
        return cls(**data)


@dataclass(frozen=True)
class EvaluationResult:
    candidate_id: str
    physical_revision: str
    mask_revision: str
    protocol_id: str
    frequencies_hz: tuple[int, ...] = ()
    azimuths_deg: tuple[int, ...] = ()
    s11_magnitude: tuple[float, ...] = ()
    radiation_efficiency: tuple[float, ...] = ()
    realized_gain_linear: tuple[tuple[float, ...], ...] = ()
    status: EvaluationStatus = EvaluationStatus.OK
    fresh: bool = False
    qualified: bool = False
    evidence_kind: str = "UNQUALIFIED"
    bank_revision: str = "UNSPECIFIED"
    numerical_revision: str = "UNSPECIFIED"
    residual: float | None = None
    failure_reason: str = ""
    receipt_id: str = "UNSPECIFIED"

    def __post_init__(self) -> None:
        for name in ("candidate_id", "physical_revision", "mask_revision", "protocol_id", "bank_revision", "numerical_revision", "receipt_id"):
            identifier(getattr(self, name), name)
        if not isinstance(self.status, EvaluationStatus):
            raise ContractError("evaluation status must be typed")
        if type(self.fresh) is not bool or type(self.qualified) is not bool:
            raise ContractError("fresh and qualified must be booleans")
        for name in ("frequencies_hz", "azimuths_deg", "s11_magnitude", "radiation_efficiency", "realized_gain_linear"):
            if type(getattr(self, name)) is not tuple:
                raise ContractError(f"{name} must be immutable")
        for value in self.frequencies_hz:
            integer(value, "frequencies_hz", minimum=1)
        for value in self.azimuths_deg:
            integer(value, "azimuths_deg")
        if self.status != EvaluationStatus.OK and not self.failure_reason:
            raise ContractError("failed evaluation requires an exact reason")
        if self.residual is not None:
            finite(self.residual, "residual", minimum=0)
        for name in ("s11_magnitude", "radiation_efficiency"):
            for value in getattr(self, name):
                finite(value, name, minimum=0)
        for row in self.realized_gain_linear:
            if type(row) is not tuple:
                raise ContractError("gain rows must be immutable")
            for value in row:
                finite(value, "realized_gain_linear", minimum=0)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EvaluationResult:
        data = strict_object(value, {field.name for field in fields(cls)})
        for name in ("frequencies_hz", "azimuths_deg", "s11_magnitude", "radiation_efficiency"):
            data[name] = tuple(data[name])
        data["realized_gain_linear"] = tuple(tuple(row) for row in data["realized_gain_linear"])
        data["status"] = EvaluationStatus(data["status"])
        return cls(**data)


@dataclass(frozen=True)
class ReadinessReceipt:
    bank_prepared: bool = False
    bank_loaded: bool = False
    bank_validated: bool = False
    full_protocol_available: bool = False
    metric_qualification: bool = False
    physical_inputs_validated: bool = False
    bank_revision: str = "UNSPECIFIED"
    numerical_revision: str = "UNSPECIFIED"
    evidence_kind: str = "UNQUALIFIED"
    blockers: tuple[str, ...] = ()
    verification_seconds: tuple[float, ...] = ()
    report_flush_seconds: float = 0.0
    topology_ready: bool = False

    def __post_init__(self) -> None:
        for name in ("bank_prepared", "bank_loaded", "bank_validated", "full_protocol_available", "metric_qualification", "physical_inputs_validated", "topology_ready"):
            if type(getattr(self, name)) is not bool:
                raise ContractError(f"{name}: expected boolean")
        for name in ("bank_revision", "numerical_revision", "evidence_kind"):
            identifier(getattr(self, name), name)
        if type(self.blockers) is not tuple or type(self.verification_seconds) is not tuple:
            raise ContractError("readiness collections must be immutable")
        for value in self.verification_seconds:
            if finite(value, "verification timing", minimum=0) == 0:
                raise ContractError("verification timing must be measured and positive")
        finite(self.report_flush_seconds, "report_flush_seconds", minimum=0)

    @property
    def ready(self) -> bool:
        return all(getattr(self, name) is True for name in (
            "bank_prepared", "bank_loaded", "bank_validated", "full_protocol_available",
            "metric_qualification", "physical_inputs_validated")) and not self.blockers and bool(self.verification_seconds)


@dataclass(frozen=True)
class ProposalContext:
    state_revision: str
    stage: Stage
    evidence_ids: frozenset[str]
    parameter_group_ids: frozenset[str] = frozenset()
    parameter_bounds: tuple[tuple[str, float, float], ...] = ()
    parent_ids: frozenset[str] = frozenset()
    topology_edits: frozenset[tuple[str, str]] = frozenset()
    allowed_operations: frozenset[str] = frozenset({"CONTINUE"})
    batch_size: int = 32
    experiment_pending: bool = False
    expected_metric_ids: frozenset[str] = frozenset({"matching", "radiation_efficiency", "realized_gain", "azimuthal_ripple"})
    parameter_effect_evidence: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True, kw_only=True)
class ProposalBase:
    schema_version: str
    state_revision: str
    stage: Stage
    operation: str
    evidence_ids: tuple[str, ...]
    hypothesis: str
    expected_metric_id: str
    experiment_rule_id: str
    explanation: str


@dataclass(frozen=True, kw_only=True)
class ContinueProposal(ProposalBase):
    pass


@dataclass(frozen=True, kw_only=True)
class FocusProposal(ProposalBase):
    parameter_group_ids: tuple[str, ...]
    mutation_profile: str
    exploratory: bool


@dataclass(frozen=True, kw_only=True)
class MutationProposal(ProposalBase):
    mutation_profile: str


@dataclass(frozen=True)
class BoundedSeed:
    parent_id: str
    parameters: tuple[tuple[str, float], ...]


@dataclass(frozen=True, kw_only=True)
class SeedsProposal(ProposalBase):
    seeds: tuple[BoundedSeed, ...]


@dataclass(frozen=True, kw_only=True)
class DiversifyProposal(ProposalBase):
    fraction: float


@dataclass(frozen=True, kw_only=True)
class TopologyProposal(ProposalBase):
    region_id: str
    edit_operation_id: str
    edit_units: int


AgentProposal: TypeAlias = ContinueProposal | FocusProposal | MutationProposal | SeedsProposal | DiversifyProposal | TopologyProposal
PROPOSAL_TYPES = {
    "CONTINUE": ContinueProposal, "FOCUS_PARAMETER_GROUP": FocusProposal,
    "SET_MUTATION_PROFILE": MutationProposal, "INJECT_BOUNDED_SEEDS": SeedsProposal,
    "DIVERSIFY_WITHIN_DOMAIN": DiversifyProposal, "APPLY_DECLARED_TOPOLOGY_EDIT": TopologyProposal,
}


def decode_proposal(value: Mapping[str, Any] | str, context: ProposalContext) -> AgentProposal:
    """Parse a closed discriminated union, then authorize against exact evidence."""
    raw = strict_yaml(value) if isinstance(value, str) else value
    if not isinstance(raw, Mapping) or raw.get("operation") not in PROPOSAL_TYPES:
        raise ContractError("unknown action operation")
    cls = PROPOSAL_TYPES[raw["operation"]]
    data = strict_object(raw, {field.name for field in fields(cls)})
    if data["schema_version"] != "ado.action.v1" or data["state_revision"] != context.state_revision:
        raise ContractError("stale action state or schema")
    try:
        data["stage"] = Stage(data["stage"])
    except (TypeError, ValueError) as error:
        raise ContractError("unknown action stage") from error
    if data["stage"] != context.stage or data["operation"] not in context.allowed_operations:
        raise ContractError("action is not authorized in the current stage")
    if context.experiment_pending and data["operation"] != "CONTINUE":
        raise ContractError("two-batch experiment is pending; only CONTINUE is eligible")
    evidence = data["evidence_ids"]
    if not isinstance(evidence, (list, tuple)) or not evidence or any(not isinstance(v, str) for v in evidence):
        raise ContractError("action requires explicit evidence references")
    if len(set(evidence)) != len(evidence) or not set(evidence).issubset(context.evidence_ids):
        raise ContractError("unknown or duplicate evidence reference")
    data["evidence_ids"] = tuple(evidence)
    for name in ("hypothesis", "explanation"):
        if not isinstance(data[name], str) or not data[name].strip() or len(data[name]) > 4096:
            raise ContractError(f"{name}: expected bounded nonempty text")
    if data["expected_metric_id"] not in context.expected_metric_ids:
        raise ContractError("unknown expected metric")
    expected_rule = "ONE_BATCH_SEEDS_V1" if cls is SeedsProposal else "TWO_BATCH_COMPARE_V1"
    if data["experiment_rule_id"] != expected_rule:
        raise ContractError("unknown experiment rule")
    if cls in (FocusProposal, MutationProposal) and data["mutation_profile"] not in {"SMALL", "MEDIUM", "LARGE"}:
        raise ContractError("unregistered mutation profile")
    if cls is FocusProposal:
        groups = data["parameter_group_ids"]
        if not isinstance(groups, (list, tuple)) or not 1 <= len(groups) <= 3 or len(set(groups)) != len(groups) or not set(groups).issubset(context.parameter_group_ids):
            raise ContractError("focus requires one to three unique registered groups")
        if type(data["exploratory"]) is not bool:
            raise ContractError("exploratory must be boolean")
        effects = dict(context.parameter_effect_evidence)
        if not data["exploratory"] and any(not set(effects.get(group, ())).intersection(evidence) for group in groups):
            raise ContractError("nonexploratory focus must cite matching measured parameter-effect evidence")
        data["parameter_group_ids"] = tuple(groups)
    if cls is SeedsProposal:
        raw_seeds = data["seeds"]
        if not isinstance(raw_seeds, (list, tuple)) or not 1 <= len(raw_seeds) <= context.batch_size // 4:
            raise ContractError("seed quota exceeds 25 percent of the frozen batch")
        bounds = {name: (lo, hi) for name, lo, hi in context.parameter_bounds}
        seeds = []
        for raw_seed in raw_seeds:
            seed = strict_object(raw_seed, {"parent_id", "parameters"})
            if seed["parent_id"] not in context.parent_ids or not isinstance(seed["parameters"], Mapping) or not seed["parameters"]:
                raise ContractError("seed requires a known parent and bounded parameters")
            values = []
            for name, value in sorted(seed["parameters"].items()):
                number = finite(value, name)
                if name not in bounds or not bounds[name][0] <= number <= bounds[name][1]:
                    raise ContractError("seed changes unknown/frozen parameter or exceeds approved bounds")
                values.append((name, number))
            seeds.append(BoundedSeed(seed["parent_id"], tuple(values)))
        data["seeds"] = tuple(seeds)
    if cls is DiversifyProposal:
        if not 0 < finite(data["fraction"], "fraction") <= 0.25:
            raise ContractError("diversification exceeds the non-elite 25 percent quota")
    if cls is TopologyProposal:
        if context.stage != Stage.TOPOLOGY_REFINEMENT or (data["region_id"], data["edit_operation_id"]) not in context.topology_edits:
            raise ContractError("topology requires a declared stage, region and operation")
        if integer(data["edit_units"], "edit_units", minimum=1) > 4:
            raise ContractError("topology edit units exceed the registered cap")
    return cls(**data)


def proposal_document(proposal: AgentProposal) -> dict[str, Any]:
    value = primitive(proposal)
    if isinstance(proposal, SeedsProposal):
        value["seeds"] = [{"parent_id": seed.parent_id, "parameters": dict(seed.parameters)} for seed in proposal.seeds]
    return value
