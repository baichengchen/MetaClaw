"""Strict bridge from a real COMSOL backend to the dataset store.

There is deliberately no synthetic or analytical fallback.  A backend result is
committed only when it carries artifact-backed solver-execution evidence.
"""

from __future__ import annotations

import inspect
import re
import socket
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from .dataset import (
    DATASET_SCHEMA_VERSION,
    DATASET_BINDING,
    AppendReport,
    DatasetSample,
    DatasetValidationError,
    DistillationDataset,
    SimulationFailure,
    sample_fingerprint,
)
from .resources import ResourceAssignment


BACKEND_REQUEST_SCHEMA_VERSION = "metaclaw.comsol-backend-request/2.0"
_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_AFFINITY_PATTERNS = (
    "omp error #115",
    "kmp_set_affinity",
    "invalid mask",
    "processor group affinity",
)
_FALSE_SUCCESS_FLAGS = {
    "mock",
    "mocked",
    "is_mock",
    "synthetic",
    "is_synthetic",
    "analytical",
    "analytical_fallback",
    "fallback_used",
    "used_fallback",
    "approximation_only",
}


class StrictBackend(Protocol):
    """Supported backends accept either Agent A's signature or one request map."""

    def __call__(self, *args: Any, **kwargs: Any) -> Mapping[str, Any]: ...


class BackendContractError(RuntimeError):
    pass


@dataclass(frozen=True)
class SimulationCase:
    problem: Mapping[str, Any]
    geometry_family: str
    template_id: str
    template_version: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    requested_fidelity: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    attempt: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.problem, Mapping) or not self.problem:
            raise ValueError("case.problem must be a nonempty mapping")
        if not self.geometry_family or not self.template_id or not self.template_version:
            raise ValueError(
                "case geometry_family, template_id, and template_version must be nonempty"
            )
        if self.attempt <= 0:
            raise ValueError("case attempt must be positive")

    @property
    def sample_id(self) -> str:
        return sample_fingerprint(
            self.problem,
            self.template_id,
            self.template_version,
            self.requested_fidelity,
            self.inputs,
        )

    @property
    def parameter_overrides(self) -> Mapping[str, Any]:
        return _derive_parameter_overrides(self.inputs)

    @property
    def effective_problem(self) -> Mapping[str, Any]:
        value = dict(self.problem)
        value["distillation_inputs"] = dict(self.inputs)
        if self.parameter_overrides:
            existing = value.get("parameter_overrides")
            merged = dict(existing) if isinstance(existing, Mapping) else {}
            merged.update(self.parameter_overrides)
            value["parameter_overrides"] = merged
        return value

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SimulationCase":
        return cls(
            problem=_required_mapping(value, "problem"),
            geometry_family=str(value.get("geometry_family") or ""),
            template_id=str(value.get("template_id") or ""),
            template_version=str(value.get("template_version") or ""),
            inputs=_optional_mapping(value, "inputs"),
            requested_fidelity=_optional_mapping(value, "requested_fidelity"),
            metadata=_optional_mapping(value, "metadata"),
            attempt=int(value.get("attempt", 1)),
        )


@dataclass(frozen=True)
class RunOutcome:
    status: str
    sample_id: str
    attempts: int
    append_report: AppendReport | None = None
    failure: SimulationFailure | None = None
    resource_assignment: Mapping[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status in {"committed", "duplicate"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "success": self.success,
            "dataset_commit_success": self.success,
            "scientific_success": False,
            "sample_id": self.sample_id,
            "attempts": self.attempts,
            "append_report": self.append_report.to_dict() if self.append_report else None,
            "failure": self.failure.to_record() if self.failure else None,
            "resource_assignment": dict(self.resource_assignment),
        }


class ComsolDatasetRunner:
    """Commit operationally verified COMSOL evidence, never scientific success."""

    def __init__(
        self,
        backend: StrictBackend,
        dataset: DistillationDataset,
        work_root: Path | str,
        *,
        retry_affinity_failures: bool = True,
    ):
        if not callable(backend):
            raise TypeError("backend must be callable")
        dataset._require_writable()
        self.backend = backend
        self.dataset = dataset
        self.work_root = Path(work_root).expanduser().resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.retry_affinity_failures = retry_affinity_failures

    def run_case(
        self,
        case: SimulationCase,
        resource_assignment: ResourceAssignment,
    ) -> RunOutcome:
        if self.dataset.contains(case.sample_id):
            return RunOutcome(
                status="duplicate",
                sample_id=case.sample_id,
                attempts=0,
                resource_assignment=resource_assignment.to_dict(),
            )

        assignment = resource_assignment
        attempt = case.attempt
        initial_failure: SimulationFailure | None = None
        while True:
            output_dir = self.work_root / case.sample_id / f"attempt-{attempt:03d}"
            output_dir.mkdir(parents=True, exist_ok=True)
            resource_request = assignment.to_dict()
            # Agent A's backend consumes the documented COMSOL ``-np`` value
            # through ``cores``.  ``cpu_count`` remains manifest metadata.
            resource_request["cores"] = len(assignment.cpu_ids)
            if case.parameter_overrides:
                resource_request["parameters"] = dict(case.parameter_overrides)
            request = {
                "schema_version": BACKEND_REQUEST_SCHEMA_VERSION,
                "encoding": DATASET_BINDING,
                "sample_id": case.sample_id,
                "problem": dict(case.effective_problem),
                "inputs": dict(case.inputs),
                "output_dir": str(output_dir),
                "resource_assignment": resource_request,
                "attempt": attempt,
            }
            result, invocation_failure = self._invoke(request)
            if invocation_failure is not None:
                failure = self._failure_from_exception(
                    case, invocation_failure, attempt=attempt, request=request
                )
            else:
                try:
                    sample = self._validated_sample(case, result, assignment)
                except BackendContractError as exc:
                    failure = self._failure_from_contract(
                        case, result, exc, attempt=attempt
                    )
                else:
                    report = self.dataset.append([sample])
                    return RunOutcome(
                        status="committed" if report.appended else "duplicate",
                        sample_id=case.sample_id,
                        attempts=attempt - case.attempt + 1,
                        append_report=report,
                        resource_assignment=assignment.to_dict(),
                    )

            if (
                self.retry_affinity_failures
                and initial_failure is None
                and _is_affinity_failure(failure)
                and len(assignment.cpu_ids) > 1
            ):
                initial_failure = failure
                safe_count = min(16, max(1, len(assignment.cpu_ids) // 2))
                assignment = ResourceAssignment(
                    cpu_ids=assignment.cpu_ids[:safe_count],
                    gpu_ids=assignment.gpu_ids,
                    memory_limit_bytes=assignment.memory_limit_bytes,
                    scratch_dir=assignment.scratch_dir,
                    label=f"{assignment.label or 'worker'}-affinity-retry",
                )
                attempt += 1
                continue

            if initial_failure is not None:
                evidence = dict(failure.evidence)
                evidence["initial_affinity_failure"] = {
                    "classification": initial_failure.classification,
                    "message": initial_failure.message,
                    "attempt": initial_failure.attempt,
                }
                failure = SimulationFailure(
                    sample_id=failure.sample_id,
                    classification=failure.classification,
                    message=failure.message,
                    retryable=failure.retryable,
                    problem_hash=failure.problem_hash,
                    problem=failure.problem,
                    backend=failure.backend,
                    attempt=failure.attempt,
                    evidence=evidence,
                    occurred_at=failure.occurred_at,
                )
            self.dataset.record_failure(failure)
            return RunOutcome(
                status="failed",
                sample_id=case.sample_id,
                attempts=attempt - case.attempt + 1,
                failure=failure,
                resource_assignment=assignment.to_dict(),
            )

    def _invoke(
        self, request: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], BaseException | None]:
        try:
            signature = inspect.signature(self.backend)
        except (TypeError, ValueError) as exc:
            return {}, BackendContractError(f"Backend signature is not inspectable: {exc}")

        problem = request["problem"]
        output_dir = Path(str(request["output_dir"]))
        resources = request["resource_assignment"]
        candidates = (
            ((problem, output_dir), {"resource_assignment": resources}),
            ((request,), {}),
        )
        selected: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        for args, kwargs in candidates:
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                continue
            selected = (args, kwargs)
            break
        if selected is None:
            return {}, BackendContractError(
                "Backend must accept (problem, output_dir, *, resource_assignment=...) "
                "or a single request mapping"
            )
        try:
            value = self.backend(*selected[0], **selected[1])
        except BaseException as exc:  # convert solver crashes into explicit failures
            return {}, exc
        if not isinstance(value, Mapping):
            return {}, BackendContractError(
                f"Backend returned {type(value).__name__}; a mapping is required"
            )
        return value, None

    def _validated_sample(
        self,
        case: SimulationCase,
        result: Mapping[str, Any],
        assignment: ResourceAssignment,
    ) -> DatasetSample:
        if result.get("success") is not True:
            failure = result.get("failure")
            message = (
                str(failure.get("message") or "")
                if isinstance(failure, Mapping)
                else str(result.get("error") or "")
            )
            raise BackendContractError(message or "COMSOL backend reported explicit failure")
        if str(result.get("backend") or "").strip().lower() != "comsol":
            raise BackendContractError("Successful result must declare backend='comsol'")
        outputs = result.get("outputs")
        provenance = result.get("provenance")
        fidelity = result.get("fidelity")
        solver = result.get("solver")
        if not isinstance(outputs, Mapping) or not outputs:
            raise BackendContractError("Successful result has no exported outputs")
        if not isinstance(provenance, Mapping):
            raise BackendContractError("Successful result has no provenance mapping")
        if str(provenance.get("backend") or "").strip().lower() != "comsol":
            raise BackendContractError("Provenance must declare backend='comsol'")
        if provenance.get("solver_execution_verified") is not True:
            raise BackendContractError(
                "solver_execution_verified must be literal true before dataset commit"
            )
        if not str(provenance.get("comsol_version") or "").strip():
            raise BackendContractError("Provenance lacks COMSOL version evidence")
        for key in ("model_sha256", "result_sha256", "log_sha256"):
            value = str(provenance.get(key) or "").strip().lower()
            if not _HASH_PATTERN.fullmatch(value):
                raise BackendContractError(f"Provenance {key} is not a SHA-256 digest")
        if not isinstance(fidelity, Mapping) or not fidelity:
            raise BackendContractError("Successful result has no fidelity mapping")
        convergence = fidelity.get("convergence")
        if not isinstance(convergence, Mapping):
            raise BackendContractError("Fidelity lacks convergence evidence")
        state = str(convergence.get("state") or "").strip().lower()
        if state not in {"converged", "verified", "success", "completed"}:
            raise BackendContractError(f"Unverified convergence state {state!r}")
        if not convergence.get("evidence"):
            raise BackendContractError("Convergence state has no evidence")
        if not isinstance(solver, Mapping) or not solver:
            raise BackendContractError("Successful result has no solver metadata")
        offending = _find_false_success_flag(result)
        if offending:
            raise BackendContractError(
                f"Successful COMSOL result carries prohibited fallback flag {offending!r}"
            )
        outcome_contract = result.get("outcome_contract")
        if isinstance(outcome_contract, Mapping) and outcome_contract.get(
            "scientific_success"
        ) is not False:
            raise BackendContractError(
                "Dataset generation cannot accept a scientific-success claim from "
                "the generic COMSOL backend"
            )

        scalars = result.get("scalars", {})
        if not isinstance(scalars, Mapping):
            raise BackendContractError("result.scalars must be a mapping")
        result_inputs = result.get("inputs", {})
        if not isinstance(result_inputs, Mapping):
            raise BackendContractError("result.inputs must be a mapping")
        # Backend exports are the canonical serialized inputs (mesh, parameters,
        # masks). Preserve request-only keys alongside them without nesting or
        # overwriting solver-observed values.
        inputs = dict(result_inputs)
        conflicting_input_keys: list[str] = []
        for key, value in case.inputs.items():
            if key in inputs:
                conflicting_input_keys.append(str(key))
            else:
                inputs[key] = value
        complete_provenance = dict(provenance)
        complete_provenance.update(
            {
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "generation_host": socket.gethostname(),
                "resource_assignment": assignment.to_dict(),
                "scientific_success": False,
                "arbitrary_customer_model_scientific_validity": False,
                "evidence_scope": "solver_process_and_exported_artifacts_only",
            }
        )
        metadata = dict(case.metadata)
        metadata["solver"] = dict(solver)
        if conflicting_input_keys:
            metadata["request_input_conflicts"] = sorted(conflicting_input_keys)
        if isinstance(result.get("artifacts"), Mapping):
            metadata["artifacts"] = dict(result["artifacts"])
        elif isinstance(result.get("artifacts"), (list, tuple)):
            metadata["artifacts"] = list(result["artifacts"])
        try:
            return DatasetSample(
                problem=case.problem,
                inputs=inputs,
                identity_inputs=case.inputs,
                outputs=outputs,
                provenance=complete_provenance,
                fidelity=fidelity,
                requested_fidelity=case.requested_fidelity,
                scalars=scalars,
                metadata=metadata,
                geometry_family=case.geometry_family,
                template_id=case.template_id,
                template_version=case.template_version,
                sample_id=case.sample_id,
            )
        except DatasetValidationError as exc:
            raise BackendContractError(f"Result cannot be serialized safely: {exc}") from exc

    def _failure_from_contract(
        self,
        case: SimulationCase,
        result: Mapping[str, Any],
        error: BackendContractError,
        *,
        attempt: int,
    ) -> SimulationFailure:
        failure_value = result.get("failure")
        if isinstance(failure_value, Mapping) and result.get("success") is not True:
            classification = _normalize_classification(
                failure_value.get("category") or failure_value.get("classification")
            )
            message = str(failure_value.get("message") or error)
            retryable = bool(
                failure_value.get("retryable", failure_value.get("recoverable", False))
            )
            evidence = failure_value.get("evidence", {})
            if not isinstance(evidence, Mapping):
                evidence = {"raw_evidence": str(evidence)}
        else:
            classification = "backend_contract_error"
            message = str(error)
            retryable = False
            evidence = {
                "result_keys": sorted(str(key) for key in result.keys()),
                "success_value": result.get("success"),
            }
        if _contains_affinity_error(message, evidence):
            classification = "cpu_affinity_error"
            retryable = True
        return SimulationFailure(
            sample_id=case.sample_id,
            classification=classification,
            message=message,
            retryable=retryable,
            problem_hash=case.sample_id,
            problem=case.problem,
            attempt=attempt,
            evidence=dict(evidence),
        )

    def _failure_from_exception(
        self,
        case: SimulationCase,
        error: BaseException,
        *,
        attempt: int,
        request: Mapping[str, Any],
    ) -> SimulationFailure:
        message = f"{type(error).__name__}: {error}"
        classification = (
            "cpu_affinity_error"
            if _contains_affinity_error(message, {})
            else "backend_exception"
        )
        return SimulationFailure(
            sample_id=case.sample_id,
            classification=classification,
            message=message,
            retryable=classification == "cpu_affinity_error",
            problem_hash=case.sample_id,
            problem=case.problem,
            attempt=attempt,
            evidence={
                "output_dir": request.get("output_dir"),
                "exception_type": type(error).__name__,
                "traceback": "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                )[-8000:],
            },
        )


def _required_mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return item


def _optional_mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    item = value.get(key, {})
    if not isinstance(item, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return item


def _derive_parameter_overrides(inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Choose one explicit COMSOL global-parameter override mapping."""

    for key in ("parameter_overrides", "parameters", "geometry_parameters"):
        value = inputs.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def _normalize_classification(value: Any) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value or "backend_failure").lower()).strip(
        "_"
    )
    return normalized or "backend_failure"


def _find_false_success_flag(value: Any, path: str = "result") -> str | None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key).lower()
            item_path = f"{path}.{key}"
            if key_text in _FALSE_SUCCESS_FLAGS and item not in (False, None, 0, "", "none"):
                return item_path
            nested = _find_false_success_flag(item, item_path)
            if nested:
                return nested
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            nested = _find_false_success_flag(item, f"{path}[{index}]")
            if nested:
                return nested
    return None


def _contains_affinity_error(message: str, evidence: Mapping[str, Any]) -> bool:
    text = f"{message}\n{evidence}".lower()
    return any(pattern in text for pattern in _AFFINITY_PATTERNS)


def _is_affinity_failure(failure: SimulationFailure) -> bool:
    return failure.classification == "cpu_affinity_error" or _contains_affinity_error(
        failure.message, failure.evidence
    )
