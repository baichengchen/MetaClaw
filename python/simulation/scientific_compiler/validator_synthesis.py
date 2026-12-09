"""Physics-oracle validator synthesis with deterministic CEGIS replay.

The module deliberately treats a synthesized validator as a small, declarative
program.  Predicate truth values are recomputed here from evaluator-owned case
payloads; no truth table or pass/fail claim supplied by a system under test is
accepted.  Synthesis is an exact minimum hitting-set search while the reviewed
predicate pool is within a declared cap, with a deterministic greedy fallback
only for larger pools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
from metaclaw_core import yaml_io
import math
import re
from typing import Any, Callable, Mapping, Sequence


SOURCE_BINDING_SCHEMA = "metaclaw.validator-synthesis-source-binding/2.0"
ORACLE_BINDING_SCHEMA = "metaclaw.validator-synthesis-oracle-binding/2.0"
VALID_CASE_SCHEMA = "metaclaw.validator-synthesis-valid-case/2.0"
DEFECT_MUTANT_SCHEMA = "metaclaw.validator-synthesis-defect-mutant/2.0"
PREDICATE_SCHEMA = "metaclaw.validator-synthesis-predicate/2.0"
PROBLEM_SCHEMA = "metaclaw.validator-synthesis-problem/2.0"
ARTIFACT_SCHEMA = "metaclaw.physics-oracle-validator-synthesis/3.0"
VALIDATOR_SCHEMA = "metaclaw.synthesized-physics-validator/3.0"
DECISION_SCHEMA = "metaclaw.synthesized-validator-decision/2.0"
REPLAY_SCHEMA = "metaclaw.validator-synthesis-replay/2.0"

TERMINAL_SYNTHESIZED = "synthesized"
TERMINAL_INSUFFICIENT = "insufficient_predicates"
TERMINAL_INCONSISTENT = "inconsistent_oracle"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MISSING = object()
_OPERATORS = frozenset(
    {
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "in",
        "not_in",
        "present",
        "missing",
        "truthy",
        "falsy",
        "is_finite",
        "not_finite",
        "abs_gt",
        "abs_ge",
    }
)


class ValidatorSynthesisError(ValueError):
    """Fail-closed input or replay error with a stable machine-readable code."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        super().__init__(message or code)


def _canonical_json(value: Any) -> str:
    try:
        return yaml_io.dumps(value, sort_keys=True, max_bytes=16 * 1024 * 1024)
    except (TypeError, ValueError) as exc:
        raise ValidatorSynthesisError("non_canonical_yaml_value", str(exc)) from exc


def _clone_json(value: Any) -> Any:
    return yaml_io.loads(_canonical_json(value), max_bytes=16 * 1024 * 1024)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _require_exact_keys(raw: Mapping[str, Any], expected: set[str], kind: str) -> None:
    if set(raw) != expected:
        raise ValidatorSynthesisError(
            f"{kind}_keys_invalid",
            f"{kind} keys must be exactly {sorted(expected)}",
        )


def _require_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValidatorSynthesisError(f"{field_name}_invalid")
    return value


def _require_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValidatorSynthesisError(f"{field_name}_invalid")
    return value


@dataclass(frozen=True)
class SourceBinding:
    source_id: str
    source_version: str
    source_sha256: str
    schema: str = field(default=SOURCE_BINDING_SCHEMA, init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.source_id, "source_id")
        _require_identifier(self.source_version, "source_version")
        _require_hex64(self.source_sha256, "source_sha256")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SourceBinding":
        if not isinstance(raw, Mapping):
            raise ValidatorSynthesisError("source_binding_not_mapping")
        _require_exact_keys(
            raw,
            {"schema", "source_id", "source_version", "source_sha256"},
            "source_binding",
        )
        if raw.get("schema") != SOURCE_BINDING_SCHEMA:
            raise ValidatorSynthesisError("source_binding_schema_invalid")
        return cls(
            source_id=raw["source_id"],
            source_version=raw["source_version"],
            source_sha256=raw["source_sha256"],
        )


@dataclass(frozen=True)
class CounterexampleOracleBinding:
    oracle_id: str
    oracle_version: str
    oracle_sha256: str
    schema: str = field(default=ORACLE_BINDING_SCHEMA, init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.oracle_id, "oracle_id")
        _require_identifier(self.oracle_version, "oracle_version")
        _require_hex64(self.oracle_sha256, "oracle_sha256")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "oracle_id": self.oracle_id,
            "oracle_version": self.oracle_version,
            "oracle_sha256": self.oracle_sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CounterexampleOracleBinding":
        if not isinstance(raw, Mapping):
            raise ValidatorSynthesisError("oracle_binding_not_mapping")
        _require_exact_keys(
            raw,
            {"schema", "oracle_id", "oracle_version", "oracle_sha256"},
            "oracle_binding",
        )
        if raw.get("schema") != ORACLE_BINDING_SCHEMA:
            raise ValidatorSynthesisError("oracle_binding_schema_invalid")
        return cls(
            oracle_id=raw["oracle_id"],
            oracle_version=raw["oracle_version"],
            oracle_sha256=raw["oracle_sha256"],
        )


@dataclass(frozen=True)
class ValidCase:
    case_id: str
    payload: Mapping[str, Any]
    source_binding: SourceBinding
    schema: str = field(default=VALID_CASE_SCHEMA, init=False)
    oracle_label: str = field(default="valid", init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.case_id, "case_id")
        if not isinstance(self.payload, Mapping):
            raise ValidatorSynthesisError("valid_case_payload_not_mapping")
        _clone_json(dict(self.payload))
        if not isinstance(self.source_binding, SourceBinding):
            raise ValidatorSynthesisError("valid_case_source_binding_invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "case_id": self.case_id,
            "oracle_label": self.oracle_label,
            "payload": _clone_json(dict(self.payload)),
            "source_binding": self.source_binding.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ValidCase":
        if not isinstance(raw, Mapping):
            raise ValidatorSynthesisError("valid_case_not_mapping")
        _require_exact_keys(
            raw,
            {"schema", "case_id", "oracle_label", "payload", "source_binding"},
            "valid_case",
        )
        if raw.get("schema") != VALID_CASE_SCHEMA or raw.get("oracle_label") != "valid":
            raise ValidatorSynthesisError("valid_case_schema_or_label_invalid")
        return cls(
            case_id=raw["case_id"],
            payload=raw["payload"],
            source_binding=SourceBinding.from_dict(raw["source_binding"]),
        )


@dataclass(frozen=True)
class DefectMutant:
    mutant_id: str
    payload: Mapping[str, Any]
    source_binding: SourceBinding
    source_case_id: str | None = None
    schema: str = field(default=DEFECT_MUTANT_SCHEMA, init=False)
    oracle_label: str = field(default="defect", init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.mutant_id, "mutant_id")
        if self.source_case_id is not None:
            _require_identifier(self.source_case_id, "source_case_id")
        if not isinstance(self.payload, Mapping):
            raise ValidatorSynthesisError("defect_mutant_payload_not_mapping")
        _clone_json(dict(self.payload))
        if not isinstance(self.source_binding, SourceBinding):
            raise ValidatorSynthesisError("defect_mutant_source_binding_invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mutant_id": self.mutant_id,
            "oracle_label": self.oracle_label,
            "payload": _clone_json(dict(self.payload)),
            "source_binding": self.source_binding.to_dict(),
            "source_case_id": self.source_case_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DefectMutant":
        if not isinstance(raw, Mapping):
            raise ValidatorSynthesisError("defect_mutant_not_mapping")
        _require_exact_keys(
            raw,
            {
                "schema",
                "mutant_id",
                "oracle_label",
                "payload",
                "source_binding",
                "source_case_id",
            },
            "defect_mutant",
        )
        if (
            raw.get("schema") != DEFECT_MUTANT_SCHEMA
            or raw.get("oracle_label") != "defect"
        ):
            raise ValidatorSynthesisError("defect_mutant_schema_or_label_invalid")
        return cls(
            mutant_id=raw["mutant_id"],
            payload=raw["payload"],
            source_binding=SourceBinding.from_dict(raw["source_binding"]),
            source_case_id=raw["source_case_id"],
        )


@dataclass(frozen=True)
class PredicateSpec:
    """A reviewed declarative rejection predicate.

    ``evaluate`` returns true when a payload should be rejected.  The expression
    language is intentionally non-executable and contains no SUT callback.
    """

    predicate_id: str
    path: tuple[str | int, ...]
    operator: str
    expected: Any
    source_binding: SourceBinding
    schema: str = field(default=PREDICATE_SCHEMA, init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.predicate_id, "predicate_id")
        if not isinstance(self.path, tuple) or not self.path:
            raise ValidatorSynthesisError("predicate_path_invalid")
        for part in self.path:
            if isinstance(part, bool) or not isinstance(part, (str, int)):
                raise ValidatorSynthesisError("predicate_path_segment_invalid")
            if isinstance(part, str) and not part:
                raise ValidatorSynthesisError("predicate_path_segment_invalid")
            if isinstance(part, int) and part < 0:
                raise ValidatorSynthesisError("predicate_path_segment_invalid")
        if self.operator not in _OPERATORS:
            raise ValidatorSynthesisError("predicate_operator_invalid")
        if self.operator in {"in", "not_in"} and not isinstance(
            self.expected, (list, tuple)
        ):
            raise ValidatorSynthesisError("predicate_expected_collection_required")
        if self.operator in {"lt", "le", "gt", "ge", "abs_gt", "abs_ge"}:
            if not _is_finite_number(self.expected):
                raise ValidatorSynthesisError(
                    "predicate_expected_finite_number_required"
                )
        _clone_json(self.expected)
        if not isinstance(self.source_binding, SourceBinding):
            raise ValidatorSynthesisError("predicate_source_binding_invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "predicate_id": self.predicate_id,
            "path": list(self.path),
            "operator": self.operator,
            "expected": _clone_json(self.expected),
            "source_binding": self.source_binding.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PredicateSpec":
        if not isinstance(raw, Mapping):
            raise ValidatorSynthesisError("predicate_not_mapping")
        _require_exact_keys(
            raw,
            {
                "schema",
                "predicate_id",
                "path",
                "operator",
                "expected",
                "source_binding",
            },
            "predicate",
        )
        if raw.get("schema") != PREDICATE_SCHEMA:
            raise ValidatorSynthesisError("predicate_schema_invalid")
        path = raw["path"]
        if not isinstance(path, list):
            raise ValidatorSynthesisError("predicate_path_invalid")
        return cls(
            predicate_id=raw["predicate_id"],
            path=tuple(path),
            operator=raw["operator"],
            expected=raw["expected"],
            source_binding=SourceBinding.from_dict(raw["source_binding"]),
        )

    @property
    def definition_sha256(self) -> str:
        return _sha256_json(self.to_dict())

    @property
    def expression_sha256(self) -> str:
        value = self.to_dict()
        value.pop("predicate_id")
        return _sha256_json(value)

    def evaluate(self, payload: Mapping[str, Any]) -> bool:
        if not isinstance(payload, Mapping):
            raise ValidatorSynthesisError("predicate_payload_not_mapping")
        actual = _resolve_path(payload, self.path)
        return _evaluate_operator(self.operator, actual, self.expected)


@dataclass(frozen=True)
class ValidatorSynthesisProblem:
    source_binding: SourceBinding
    valid_cases: tuple[ValidCase, ...]
    defect_mutants: tuple[DefectMutant, ...]
    predicates: tuple[PredicateSpec, ...]
    schema: str = field(default=PROBLEM_SCHEMA, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source_binding, SourceBinding):
            raise ValidatorSynthesisError("problem_source_binding_invalid")
        object.__setattr__(self, "valid_cases", tuple(self.valid_cases))
        object.__setattr__(self, "defect_mutants", tuple(self.defect_mutants))
        object.__setattr__(self, "predicates", tuple(self.predicates))
        if not all(isinstance(item, ValidCase) for item in self.valid_cases):
            raise ValidatorSynthesisError("problem_valid_cases_invalid")
        if not all(isinstance(item, DefectMutant) for item in self.defect_mutants):
            raise ValidatorSynthesisError("problem_defect_mutants_invalid")
        if not all(isinstance(item, PredicateSpec) for item in self.predicates):
            raise ValidatorSynthesisError("problem_predicates_invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_binding": self.source_binding.to_dict(),
            "valid_cases": [item.to_dict() for item in self.valid_cases],
            "defect_mutants": [item.to_dict() for item in self.defect_mutants],
            "predicates": [item.to_dict() for item in self.predicates],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ValidatorSynthesisProblem":
        if not isinstance(raw, Mapping):
            raise ValidatorSynthesisError("problem_not_mapping")
        _require_exact_keys(
            raw,
            {"schema", "source_binding", "valid_cases", "defect_mutants", "predicates"},
            "problem",
        )
        if raw.get("schema") != PROBLEM_SCHEMA:
            raise ValidatorSynthesisError("problem_schema_invalid")
        for key in ("valid_cases", "defect_mutants", "predicates"):
            if not isinstance(raw[key], list):
                raise ValidatorSynthesisError(f"problem_{key}_invalid")
        return cls(
            source_binding=SourceBinding.from_dict(raw["source_binding"]),
            valid_cases=tuple(ValidCase.from_dict(item) for item in raw["valid_cases"]),
            defect_mutants=tuple(
                DefectMutant.from_dict(item) for item in raw["defect_mutants"]
            ),
            predicates=tuple(
                PredicateSpec.from_dict(item) for item in raw["predicates"]
            ),
        )


@dataclass(frozen=True)
class SynthesisPolicy:
    max_false_positives: int = 0
    max_false_positive_rate: float | None = None
    protected_valid_case_ids: tuple[str, ...] = ()
    exact_predicate_cap: int = 20
    max_cegis_iterations: int = 8

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_false_positives, bool)
            or not isinstance(self.max_false_positives, int)
            or self.max_false_positives < 0
        ):
            raise ValidatorSynthesisError("max_false_positives_invalid")
        if self.max_false_positive_rate is not None:
            rate = self.max_false_positive_rate
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise ValidatorSynthesisError("max_false_positive_rate_invalid")
            if not math.isfinite(float(rate)) or not 0.0 <= float(rate) <= 1.0:
                raise ValidatorSynthesisError("max_false_positive_rate_invalid")
        object.__setattr__(
            self, "protected_valid_case_ids", tuple(self.protected_valid_case_ids)
        )
        if len(set(self.protected_valid_case_ids)) != len(
            self.protected_valid_case_ids
        ):
            raise ValidatorSynthesisError("protected_valid_case_ids_duplicate")
        for case_id in self.protected_valid_case_ids:
            _require_identifier(case_id, "protected_valid_case_id")
        if (
            isinstance(self.exact_predicate_cap, bool)
            or not isinstance(self.exact_predicate_cap, int)
            or self.exact_predicate_cap < 1
        ):
            raise ValidatorSynthesisError("exact_predicate_cap_invalid")
        if (
            isinstance(self.max_cegis_iterations, bool)
            or not isinstance(self.max_cegis_iterations, int)
            or self.max_cegis_iterations < 0
        ):
            raise ValidatorSynthesisError("max_cegis_iterations_invalid")

    def false_positive_cap(self, valid_case_count: int) -> int:
        cap = self.max_false_positives
        if self.max_false_positive_rate is not None:
            cap = min(
                cap, math.floor(float(self.max_false_positive_rate) * valid_case_count)
            )
        return cap

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_false_positives": self.max_false_positives,
            "max_false_positive_rate": self.max_false_positive_rate,
            "protected_valid_case_ids": sorted(self.protected_valid_case_ids),
            "exact_predicate_cap": self.exact_predicate_cap,
            "max_cegis_iterations": self.max_cegis_iterations,
        }


@dataclass(frozen=True)
class CounterexampleBatch:
    valid_cases: tuple[ValidCase, ...] = ()
    defect_mutants: tuple[DefectMutant, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "valid_cases", tuple(self.valid_cases))
        object.__setattr__(self, "defect_mutants", tuple(self.defect_mutants))
        if not all(isinstance(item, ValidCase) for item in self.valid_cases):
            raise ValidatorSynthesisError("counterexample_valid_cases_invalid")
        if not all(isinstance(item, DefectMutant) for item in self.defect_mutants):
            raise ValidatorSynthesisError("counterexample_mutants_invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_cases": [item.to_dict() for item in self.valid_cases],
            "defect_mutants": [item.to_dict() for item in self.defect_mutants],
        }


@dataclass(frozen=True)
class CandidateValidator:
    source_binding: SourceBinding
    predicates: tuple[PredicateSpec, ...]

    @property
    def predicate_ids(self) -> tuple[str, ...]:
        return tuple(item.predicate_id for item in self.predicates)

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        triggered = tuple(
            predicate.predicate_id
            for predicate in self.predicates
            if predicate.evaluate(payload)
        )
        return {
            "reject": bool(triggered),
            "triggered_predicate_ids": list(triggered),
        }


@dataclass(frozen=True)
class SynthesisIteration:
    iteration: int
    candidate: CandidateValidator
    oracle_binding: CounterexampleOracleBinding
    valid_case_ids: tuple[str, ...]
    defect_mutant_ids: tuple[str, ...]
    false_positive_case_ids: tuple[str, ...]
    solver_mode: str


CounterexampleCallback = Callable[[SynthesisIteration], CounterexampleBatch | None]


@dataclass(frozen=True)
class _Solution:
    solver_mode: str
    selected: tuple[PredicateSpec, ...]
    false_positive_case_ids: tuple[str, ...]
    uncovered_mutant_ids: tuple[str, ...]
    matrix: Mapping[str, Any]
    failure_reason: str | None = None


def synthesize_validator(
    problem: ValidatorSynthesisProblem,
    *,
    policy: SynthesisPolicy | None = None,
    counterexample_callback: CounterexampleCallback | None = None,
    counterexample_oracle_binding: CounterexampleOracleBinding | None = None,
) -> dict[str, Any]:
    """Synthesize and evidence a source-bound validator.

    A callback is an evaluator-side oracle.  It receives a candidate whose
    predicate evaluation is implemented in this module and may return new
    labelled cases.  ``None`` certifies that no counterexample was found.
    """

    if not isinstance(problem, ValidatorSynthesisProblem):
        raise ValidatorSynthesisError("problem_type_invalid")
    selected_policy = policy or SynthesisPolicy()
    if not isinstance(selected_policy, SynthesisPolicy):
        raise ValidatorSynthesisError("policy_type_invalid")
    if counterexample_callback is not None and not isinstance(
        counterexample_oracle_binding, CounterexampleOracleBinding
    ):
        raise ValidatorSynthesisError("counterexample_oracle_binding_required")
    if counterexample_callback is None and counterexample_oracle_binding is not None:
        raise ValidatorSynthesisError("counterexample_callback_required")
    _validate_source_bindings(problem)

    valid_cases, defect_mutants, conflicts = _normalize_cases(
        problem.valid_cases, problem.defect_mutants
    )
    predicates, aliases = _normalize_predicates(problem.predicates)
    initial_problem_sha256 = _sha256_json(problem.to_dict())
    iterations: list[dict[str, Any]] = []
    final_solution: _Solution | None = None
    forced_terminal: str | None = None
    failure_reason: str | None = None

    if not valid_cases:
        forced_terminal = TERMINAL_INSUFFICIENT
        failure_reason = "valid_case_corpus_empty"
    elif not defect_mutants:
        forced_terminal = TERMINAL_INSUFFICIENT
        failure_reason = "defect_mutant_corpus_empty"
    elif counterexample_callback is None:
        forced_terminal = TERMINAL_INSUFFICIENT
        failure_reason = "counterexample_oracle_required"

    for iteration_index in range(selected_policy.max_cegis_iterations + 1):
        if forced_terminal is not None:
            break
        if conflicts:
            forced_terminal = TERMINAL_INCONSISTENT
            failure_reason = "contradictory_oracle_labels"
            break

        final_solution = _solve(
            valid_cases,
            defect_mutants,
            predicates,
            selected_policy,
        )
        snapshot = {
            "iteration": iteration_index,
            "solver_mode": final_solution.solver_mode,
            "candidate_count": len(predicates),
            "selected_predicate_ids": [
                item.predicate_id for item in final_solution.selected
            ],
            "false_positive_case_ids": list(final_solution.false_positive_case_ids),
            "uncovered_mutant_ids": list(final_solution.uncovered_mutant_ids),
            "evaluation_matrix_sha256": _sha256_json(final_solution.matrix),
        }
        iterations.append(snapshot)

        if final_solution.failure_reason is not None:
            forced_terminal = TERMINAL_INSUFFICIENT
            failure_reason = final_solution.failure_reason
            break
        if iteration_index >= selected_policy.max_cegis_iterations:
            forced_terminal = TERMINAL_INSUFFICIENT
            failure_reason = "cegis_iteration_cap_reached"
            break

        query = SynthesisIteration(
            iteration=iteration_index,
            candidate=CandidateValidator(
                source_binding=problem.source_binding,
                predicates=final_solution.selected,
            ),
            oracle_binding=counterexample_oracle_binding,
            valid_case_ids=tuple(item.case_id for item in valid_cases),
            defect_mutant_ids=tuple(item.mutant_id for item in defect_mutants),
            false_positive_case_ids=final_solution.false_positive_case_ids,
            solver_mode=final_solution.solver_mode,
        )
        try:
            batch = counterexample_callback(query)
        except Exception as exc:
            raise ValidatorSynthesisError(
                "counterexample_callback_failed", str(exc)
            ) from exc
        if batch is None:
            snapshot["counterexample_batch_sha256"] = None
            forced_terminal = TERMINAL_SYNTHESIZED
            break
        if not isinstance(batch, CounterexampleBatch):
            raise ValidatorSynthesisError("counterexample_batch_type_invalid")
        _validate_counterexample_bindings(batch, problem.source_binding)
        _validate_actual_counterexamples(batch, query.candidate)
        batch_dict = batch.to_dict()
        snapshot["counterexample_batch_sha256"] = _sha256_json(batch_dict)
        before = _sha256_json(
            {
                "valid": [item.to_dict() for item in valid_cases],
                "defect": [item.to_dict() for item in defect_mutants],
            }
        )
        valid_cases, defect_mutants, conflicts = _normalize_cases(
            (*valid_cases, *batch.valid_cases),
            (*defect_mutants, *batch.defect_mutants),
        )
        after = _sha256_json(
            {
                "valid": [item.to_dict() for item in valid_cases],
                "defect": [item.to_dict() for item in defect_mutants],
            }
        )
        if before == after:
            forced_terminal = TERMINAL_INSUFFICIENT
            failure_reason = "counterexample_no_progress"
            break

    if forced_terminal is None:
        forced_terminal = TERMINAL_INSUFFICIENT
        failure_reason = "cegis_iteration_cap_reached"

    # Recompute final evidence when a callback added cases immediately before a
    # terminal such as inconsistent_oracle or iteration-cap exhaustion.
    if not conflicts:
        final_solution = _solve(
            valid_cases,
            defect_mutants,
            predicates,
            selected_policy,
        )
    else:
        final_solution = None

    return _build_artifact(
        terminal=forced_terminal,
        source_binding=problem.source_binding,
        oracle_binding=counterexample_oracle_binding,
        policy=selected_policy,
        initial_problem_sha256=initial_problem_sha256,
        valid_cases=valid_cases,
        defect_mutants=defect_mutants,
        predicates=predicates,
        aliases=aliases,
        iterations=iterations,
        conflicts=conflicts,
        solution=final_solution,
        failure_reason=failure_reason,
    )


def verify_synthesis_artifact(
    problem: ValidatorSynthesisProblem,
    artifact: Mapping[str, Any],
    *,
    policy: SynthesisPolicy | None = None,
    counterexample_callback: CounterexampleCallback | None = None,
    counterexample_oracle_binding: CounterexampleOracleBinding | None = None,
    current_source_binding: SourceBinding | None = None,
) -> dict[str, Any]:
    """Replay synthesis and reject byte-semantic tampering or source drift."""

    errors: list[str] = []
    if not isinstance(artifact, Mapping):
        return _replay_result(False, ["artifact_not_mapping"], None)
    if artifact.get("schema") != ARTIFACT_SCHEMA:
        errors.append("artifact_schema_invalid")
    supplied_sha = artifact.get("artifact_sha256")
    unsigned = dict(artifact)
    unsigned.pop("artifact_sha256", None)
    try:
        if supplied_sha != _sha256_json(unsigned):
            errors.append("artifact_sha256_mismatch")
    except ValidatorSynthesisError:
        errors.append("artifact_not_canonical_json")

    expected_binding = current_source_binding or problem.source_binding
    if not isinstance(expected_binding, SourceBinding):
        errors.append("current_source_binding_invalid")
    else:
        if artifact.get("source_binding") != expected_binding.to_dict():
            errors.append("source_binding_drift")
        if problem.source_binding != expected_binding:
            errors.append("problem_source_binding_drift")

    artifact_oracle_binding = artifact.get("counterexample_oracle_binding")
    if artifact_oracle_binding is None:
        if counterexample_callback is not None or counterexample_oracle_binding is not None:
            errors.append("counterexample_oracle_binding_drift")
    elif not isinstance(counterexample_oracle_binding, CounterexampleOracleBinding):
        errors.append("current_counterexample_oracle_binding_required")
    elif artifact_oracle_binding != counterexample_oracle_binding.to_dict():
        errors.append("counterexample_oracle_binding_drift")

    try:
        replay = synthesize_validator(
            problem,
            policy=policy,
            counterexample_callback=counterexample_callback,
            counterexample_oracle_binding=counterexample_oracle_binding,
        )
        if _canonical_json(dict(artifact)) != _canonical_json(replay):
            errors.append("synthesis_replay_mismatch")
    except (ValidatorSynthesisError, TypeError, ValueError):
        replay = None
        errors.append("synthesis_replay_failed")
    return _replay_result(not errors, sorted(set(errors)), replay)


def evaluate_synthesized_validator(
    artifact: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    current_source_binding: SourceBinding,
    current_counterexample_oracle_binding: CounterexampleOracleBinding,
    replay_verification: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate only an evaluator-replayed validator, never a self-trusted hash."""

    if not isinstance(artifact, Mapping) or artifact.get("schema") != ARTIFACT_SCHEMA:
        raise ValidatorSynthesisError("artifact_schema_invalid")
    unsigned = dict(artifact)
    supplied_sha = unsigned.pop("artifact_sha256", None)
    if supplied_sha != _sha256_json(unsigned):
        raise ValidatorSynthesisError("artifact_sha256_mismatch")
    if (
        not isinstance(replay_verification, Mapping)
        or replay_verification.get("schema") != REPLAY_SCHEMA
        or replay_verification.get("valid") is not True
        or replay_verification.get("errors") != []
        or replay_verification.get("replayed_terminal") != TERMINAL_SYNTHESIZED
        or replay_verification.get("replayed_artifact_sha256") != supplied_sha
    ):
        raise ValidatorSynthesisError("trusted_replay_verification_required")
    if artifact.get("terminal") != TERMINAL_SYNTHESIZED:
        raise ValidatorSynthesisError("validator_not_synthesized")
    if artifact.get("source_binding") != current_source_binding.to_dict():
        raise ValidatorSynthesisError("source_binding_drift")
    if not isinstance(
        current_counterexample_oracle_binding, CounterexampleOracleBinding
    ) or artifact.get(
        "counterexample_oracle_binding"
    ) != current_counterexample_oracle_binding.to_dict():
        raise ValidatorSynthesisError("counterexample_oracle_binding_drift")
    validator = artifact.get("validator")
    if (
        not isinstance(validator, Mapping)
        or validator.get("schema") != VALIDATOR_SCHEMA
    ):
        raise ValidatorSynthesisError("validator_schema_invalid")
    validator_unsigned = dict(validator)
    validator_sha = validator_unsigned.pop("validator_sha256", None)
    if validator_sha != _sha256_json(validator_unsigned):
        raise ValidatorSynthesisError("validator_sha256_mismatch")

    raw_predicates = artifact.get("predicates")
    if not isinstance(raw_predicates, list):
        raise ValidatorSynthesisError("artifact_predicates_invalid")
    predicates = {
        item.predicate_id: item for item in map(PredicateSpec.from_dict, raw_predicates)
    }
    if any(
        item.source_binding != current_source_binding for item in predicates.values()
    ):
        raise ValidatorSynthesisError("predicate_source_binding_drift")
    selected_ids = validator.get("predicate_ids")
    if not isinstance(selected_ids, list) or any(
        not isinstance(item, str) for item in selected_ids
    ):
        raise ValidatorSynthesisError("validator_predicate_ids_invalid")
    if len(selected_ids) != len(set(selected_ids)) or any(
        item not in predicates for item in selected_ids
    ):
        raise ValidatorSynthesisError("validator_predicate_binding_invalid")
    expected_hashes = [predicates[item].definition_sha256 for item in selected_ids]
    if validator.get("predicate_definition_sha256s") != expected_hashes:
        raise ValidatorSynthesisError("validator_predicate_hash_mismatch")
    candidate = CandidateValidator(
        source_binding=current_source_binding,
        predicates=tuple(predicates[item] for item in selected_ids),
    )
    decision = candidate.evaluate(payload)
    return {
        "schema": DECISION_SCHEMA,
        "terminal": "rejected" if decision["reject"] else "accepted",
        **decision,
        "validator_sha256": validator_sha,
        "source_binding": current_source_binding.to_dict(),
    }


def _validate_source_bindings(problem: ValidatorSynthesisProblem) -> None:
    expected = problem.source_binding
    for item in (*problem.valid_cases, *problem.defect_mutants, *problem.predicates):
        if item.source_binding != expected:
            raise ValidatorSynthesisError("source_binding_mismatch")


def _validate_counterexample_bindings(
    batch: CounterexampleBatch, expected: SourceBinding
) -> None:
    for item in (*batch.valid_cases, *batch.defect_mutants):
        if item.source_binding != expected:
            raise ValidatorSynthesisError("counterexample_source_binding_mismatch")


def _validate_actual_counterexamples(
    batch: CounterexampleBatch, candidate: CandidateValidator
) -> None:
    for item in batch.valid_cases:
        if not candidate.evaluate(item.payload)["reject"]:
            raise ValidatorSynthesisError("counterexample_valid_case_not_rejected")
    for item in batch.defect_mutants:
        if candidate.evaluate(item.payload)["reject"]:
            raise ValidatorSynthesisError("counterexample_mutant_already_rejected")


def _normalize_cases(
    valid_cases: Sequence[ValidCase],
    defect_mutants: Sequence[DefectMutant],
) -> tuple[tuple[ValidCase, ...], tuple[DefectMutant, ...], tuple[str, ...]]:
    conflicts: set[str] = set()
    valid_by_id: dict[str, ValidCase] = {}
    defect_by_id: dict[str, DefectMutant] = {}
    for item in valid_cases:
        prior = valid_by_id.get(item.case_id)
        if prior is not None and prior.to_dict() != item.to_dict():
            conflicts.add(f"duplicate_valid_case_id:{item.case_id}")
        else:
            valid_by_id[item.case_id] = item
    for item in defect_mutants:
        prior = defect_by_id.get(item.mutant_id)
        if prior is not None and prior.to_dict() != item.to_dict():
            conflicts.add(f"duplicate_defect_mutant_id:{item.mutant_id}")
        else:
            defect_by_id[item.mutant_id] = item
    for identifier in set(valid_by_id).intersection(defect_by_id):
        conflicts.add(f"case_id_has_both_labels:{identifier}")
    valid_payloads: dict[str, list[str]] = {}
    defect_payloads: dict[str, list[str]] = {}
    for item in valid_by_id.values():
        valid_payloads.setdefault(_sha256_json(dict(item.payload)), []).append(
            item.case_id
        )
    for item in defect_by_id.values():
        defect_payloads.setdefault(_sha256_json(dict(item.payload)), []).append(
            item.mutant_id
        )
    for digest in set(valid_payloads).intersection(defect_payloads):
        conflicts.add(
            "payload_has_both_labels:"
            + ",".join(sorted(valid_payloads[digest]))
            + ":"
            + ",".join(sorted(defect_payloads[digest]))
        )
    # Case identifiers are provenance handles, not statistical weight.  Count
    # each distinct same-label payload once so aliases cannot inflate the
    # false-positive denominator or mutation coverage.
    unique_valid = {
        digest: min(
            (valid_by_id[key] for key in keys), key=lambda item: item.case_id
        )
        for digest, keys in valid_payloads.items()
    }
    unique_defect = {
        digest: min(
            (defect_by_id[key] for key in keys), key=lambda item: item.mutant_id
        )
        for digest, keys in defect_payloads.items()
    }
    return (
        tuple(sorted(unique_valid.values(), key=lambda item: item.case_id)),
        tuple(sorted(unique_defect.values(), key=lambda item: item.mutant_id)),
        tuple(sorted(conflicts)),
    )


def _normalize_predicates(
    predicates: Sequence[PredicateSpec],
) -> tuple[tuple[PredicateSpec, ...], Mapping[str, str]]:
    by_id: dict[str, PredicateSpec] = {}
    for item in predicates:
        prior = by_id.get(item.predicate_id)
        if prior is not None and prior.to_dict() != item.to_dict():
            raise ValidatorSynthesisError("duplicate_predicate_id_conflict")
        by_id[item.predicate_id] = item
    by_expression: dict[str, PredicateSpec] = {}
    aliases: dict[str, str] = {}
    for item in sorted(by_id.values(), key=lambda value: value.predicate_id):
        representative = by_expression.get(item.expression_sha256)
        if representative is None:
            by_expression[item.expression_sha256] = item
        else:
            aliases[item.predicate_id] = representative.predicate_id
    unique = tuple(sorted(by_expression.values(), key=lambda item: item.predicate_id))
    return unique, dict(sorted(aliases.items()))


def _matrix(
    valid_cases: Sequence[ValidCase],
    defect_mutants: Sequence[DefectMutant],
    predicates: Sequence[PredicateSpec],
) -> dict[str, Any]:
    return {
        "valid_triggered_by": {
            case.case_id: [
                predicate.predicate_id
                for predicate in predicates
                if predicate.evaluate(case.payload)
            ]
            for case in valid_cases
        },
        "defect_triggered_by": {
            mutant.mutant_id: [
                predicate.predicate_id
                for predicate in predicates
                if predicate.evaluate(mutant.payload)
            ]
            for mutant in defect_mutants
        },
    }


def _solve(
    valid_cases: Sequence[ValidCase],
    defect_mutants: Sequence[DefectMutant],
    predicates: Sequence[PredicateSpec],
    policy: SynthesisPolicy,
) -> _Solution:
    matrix = _matrix(valid_cases, defect_mutants, predicates)
    predicate_index = {
        item.predicate_id: index for index, item in enumerate(predicates)
    }
    valid_index = {item.case_id: index for index, item in enumerate(valid_cases)}
    mutant_index = {item.mutant_id: index for index, item in enumerate(defect_mutants)}
    coverage = [0] * len(predicates)
    false_positives = [0] * len(predicates)
    for mutant_id, triggered in matrix["defect_triggered_by"].items():
        bit = 1 << mutant_index[mutant_id]
        for predicate_id in triggered:
            coverage[predicate_index[predicate_id]] |= bit
    for case_id, triggered in matrix["valid_triggered_by"].items():
        bit = 1 << valid_index[case_id]
        for predicate_id in triggered:
            false_positives[predicate_index[predicate_id]] |= bit
    target = (1 << len(defect_mutants)) - 1
    protected_mask = 0
    unknown_protected = set(policy.protected_valid_case_ids).difference(valid_index)
    if unknown_protected:
        raise ValidatorSynthesisError("protected_valid_case_unknown")
    for case_id in policy.protected_valid_case_ids:
        protected_mask |= 1 << valid_index[case_id]
    fp_cap = policy.false_positive_cap(len(valid_cases))

    if len(predicates) <= policy.exact_predicate_cap:
        mode = "exact_minimum_hitting_set"
        selected_indices = _exact_hitting_set(
            predicates,
            coverage,
            false_positives,
            target,
            protected_mask,
            fp_cap,
        )
    else:
        mode = "deterministic_greedy_irredundant_not_globally_minimal"
        selected_indices = _greedy_hitting_set(
            predicates,
            coverage,
            false_positives,
            target,
            protected_mask,
            fp_cap,
        )

    if selected_indices is None:
        possible = 0
        for value in coverage:
            possible |= value
        uncovered = tuple(
            mutant.mutant_id
            for index, mutant in enumerate(defect_mutants)
            if not possible & (1 << index)
        )
        reason = "uncovered_defect_mutants" if uncovered else "no_feasible_hitting_set"
        return _Solution(mode, (), (), uncovered, matrix, reason)

    selected = tuple(predicates[index] for index in selected_indices)
    fp_mask = 0
    covered = 0
    for index in selected_indices:
        fp_mask |= false_positives[index]
        covered |= coverage[index]
    fp_ids = tuple(
        case.case_id for index, case in enumerate(valid_cases) if fp_mask & (1 << index)
    )
    uncovered_ids = tuple(
        mutant.mutant_id
        for index, mutant in enumerate(defect_mutants)
        if not covered & (1 << index)
    )
    return _Solution(mode, selected, fp_ids, uncovered_ids, matrix)


def _exact_hitting_set(
    predicates: Sequence[PredicateSpec],
    coverage: Sequence[int],
    false_positives: Sequence[int],
    target: int,
    protected_mask: int,
    fp_cap: int,
) -> tuple[int, ...] | None:
    if target == 0:
        return ()
    for size in range(1, len(predicates) + 1):
        best: tuple[tuple[Any, ...], tuple[int, ...]] | None = None
        for indices in itertools.combinations(range(len(predicates)), size):
            covered = 0
            fp_mask = 0
            for index in indices:
                covered |= coverage[index]
                fp_mask |= false_positives[index]
            if (
                covered != target
                or fp_mask & protected_mask
                or fp_mask.bit_count() > fp_cap
            ):
                continue
            ids = tuple(predicates[index].predicate_id for index in indices)
            key = (fp_mask.bit_count(), ids)
            if best is None or key < best[0]:
                best = (key, indices)
        if best is not None:
            return best[1]
    return None


def _greedy_hitting_set(
    predicates: Sequence[PredicateSpec],
    coverage: Sequence[int],
    false_positives: Sequence[int],
    target: int,
    protected_mask: int,
    fp_cap: int,
) -> tuple[int, ...] | None:
    if target == 0:
        return ()
    selected: list[int] = []
    covered = 0
    fp_mask = 0
    remaining = set(range(len(predicates)))
    while covered != target:
        choices: list[tuple[tuple[Any, ...], int, int, int]] = []
        for index in remaining:
            next_fp = fp_mask | false_positives[index]
            if next_fp & protected_mask or next_fp.bit_count() > fp_cap:
                continue
            gain = (coverage[index] & ~covered).bit_count()
            if gain == 0:
                continue
            new_fp = (next_fp & ~fp_mask).bit_count()
            key = (-gain, new_fp, next_fp.bit_count(), predicates[index].predicate_id)
            choices.append((key, index, covered | coverage[index], next_fp))
        if not choices:
            return None
        _key, index, covered, fp_mask = min(choices, key=lambda item: item[0])
        selected.append(index)
        remaining.remove(index)

    # Deterministic deletion pass removes redundant greedy choices.
    for index in sorted(
        selected, key=lambda item: predicates[item].predicate_id, reverse=True
    ):
        trial = [item for item in selected if item != index]
        trial_coverage = 0
        trial_fp = 0
        for item in trial:
            trial_coverage |= coverage[item]
            trial_fp |= false_positives[item]
        if (
            trial_coverage == target
            and not trial_fp & protected_mask
            and trial_fp.bit_count() <= fp_cap
        ):
            selected = trial
    return tuple(sorted(selected, key=lambda item: predicates[item].predicate_id))


def _build_artifact(
    *,
    terminal: str,
    source_binding: SourceBinding,
    oracle_binding: CounterexampleOracleBinding | None,
    policy: SynthesisPolicy,
    initial_problem_sha256: str,
    valid_cases: Sequence[ValidCase],
    defect_mutants: Sequence[DefectMutant],
    predicates: Sequence[PredicateSpec],
    aliases: Mapping[str, str],
    iterations: Sequence[Mapping[str, Any]],
    conflicts: Sequence[str],
    solution: _Solution | None,
    failure_reason: str | None,
) -> dict[str, Any]:
    validator: dict[str, Any] | None = None
    if terminal == TERMINAL_SYNTHESIZED and solution is not None:
        validator = {
            "schema": VALIDATOR_SCHEMA,
            "source_binding": source_binding.to_dict(),
            "decision_rule": "reject_if_any_predicate_true",
            "predicate_ids": [item.predicate_id for item in solution.selected],
            "predicate_definition_sha256s": [
                item.definition_sha256 for item in solution.selected
            ],
            "global_minimality_certified": (
                solution.solver_mode == "exact_minimum_hitting_set"
            ),
        }
        validator["validator_sha256"] = _sha256_json(validator)
    evaluation = (
        solution.matrix
        if solution is not None
        else {
            "valid_triggered_by": {},
            "defect_triggered_by": {},
        }
    )
    body: dict[str, Any] = {
        "schema": ARTIFACT_SCHEMA,
        "terminal": terminal,
        "source_binding": source_binding.to_dict(),
        "counterexample_oracle_binding": (
            oracle_binding.to_dict() if oracle_binding is not None else None
        ),
        "initial_problem_sha256": initial_problem_sha256,
        "final_training_set_sha256": _sha256_json(
            {
                "valid_cases": [item.to_dict() for item in valid_cases],
                "defect_mutants": [item.to_dict() for item in defect_mutants],
            }
        ),
        "policy": policy.to_dict(),
        "valid_cases": [item.to_dict() for item in valid_cases],
        "defect_mutants": [item.to_dict() for item in defect_mutants],
        "predicates": [item.to_dict() for item in predicates],
        "duplicate_predicate_aliases": dict(aliases),
        "iterations": [_clone_json(dict(item)) for item in iterations],
        "evaluation_matrix": _clone_json(evaluation),
        "evaluation_matrix_sha256": _sha256_json(evaluation),
        "oracle_conflicts": list(conflicts),
        "failure_reason": failure_reason,
        "validator": validator,
    }
    body["artifact_sha256"] = _sha256_json(body)
    return body


def _replay_result(
    valid: bool, errors: Sequence[str], replay: Mapping[str, Any] | None
) -> dict[str, Any]:
    return {
        "schema": REPLAY_SCHEMA,
        "valid": valid,
        "errors": list(errors),
        "replayed_terminal": replay.get("terminal") if replay else None,
        "replayed_artifact_sha256": replay.get("artifact_sha256") if replay else None,
    }


def _resolve_path(payload: Mapping[str, Any], path: Sequence[str | int]) -> Any:
    current: Any = payload
    for part in path:
        if isinstance(part, int):
            if not isinstance(current, list) or part >= len(current):
                return _MISSING
            current = current[part]
        else:
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
    return current


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _json_equal(left: Any, right: Any) -> bool:
    """Typed semantic equality without Python's ``True == 1`` coercion."""

    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if _is_finite_number(left) and _is_finite_number(right):
        return float(left) == float(right)
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        return set(left) == set(right) and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(
            right, (list, tuple)
        ):
            return False
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _evaluate_operator(operator: str, actual: Any, expected: Any) -> bool:
    if operator == "present":
        return actual is not _MISSING
    if operator == "missing":
        return actual is _MISSING
    if actual is _MISSING:
        return False
    if operator == "eq":
        return _json_equal(actual, expected)
    if operator == "ne":
        return not _json_equal(actual, expected)
    if operator == "truthy":
        return bool(actual)
    if operator == "falsy":
        return not bool(actual)
    if operator == "is_finite":
        return _is_finite_number(actual)
    if operator == "not_finite":
        return not _is_finite_number(actual)
    if operator == "in":
        return any(_json_equal(actual, item) for item in expected)
    if operator == "not_in":
        return all(not _json_equal(actual, item) for item in expected)
    if not _is_finite_number(actual):
        return False
    left = float(actual)
    right = float(expected)
    if operator == "lt":
        return left < right
    if operator == "le":
        return left <= right
    if operator == "gt":
        return left > right
    if operator == "ge":
        return left >= right
    if operator == "abs_gt":
        return abs(left) > right
    if operator == "abs_ge":
        return abs(left) >= right
    raise ValidatorSynthesisError("predicate_operator_invalid")


__all__ = [
    "ARTIFACT_SCHEMA",
    "CounterexampleBatch",
    "CounterexampleOracleBinding",
    "CandidateValidator",
    "DefectMutant",
    "PredicateSpec",
    "PROBLEM_SCHEMA",
    "ORACLE_BINDING_SCHEMA",
    "SOURCE_BINDING_SCHEMA",
    "SourceBinding",
    "SynthesisIteration",
    "SynthesisPolicy",
    "TERMINAL_INCONSISTENT",
    "TERMINAL_INSUFFICIENT",
    "TERMINAL_SYNTHESIZED",
    "ValidCase",
    "ValidatorSynthesisError",
    "ValidatorSynthesisProblem",
    "evaluate_synthesized_validator",
    "synthesize_validator",
    "verify_synthesis_artifact",
]
