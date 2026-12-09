"""MetaClaw engine adapter for existing Remcom XFdtd simulations.

The backend accepts only caller-supplied absolute ``project_dir`` and
``simulation_dir`` paths.  It can inspect a saved project, but native execution
stays blocked unless the selected directory contains XFdtd-generated solver
input and the caller explicitly binds the project/executable hashes, expected
outputs, license reference, and launch authorization.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Dict, Mapping, Optional

try:
    from ..remcom_xfdtd import (
        data,
        XfdtdInstallation,
        XfdtdValidationError,
        discover_xfdtd_installations,
    )
    from ..remcom_xfdtd_runner import (
        MAX_EXPECTED_OUTPUT_PATH_CHARS,
        MAX_EXPECTED_OUTPUTS,
        MAX_EXPECTED_OUTPUTS_TOTAL_CHARS,
        ProcessRunner,
        XfdtdExecutionValidationError,
        XfdtdRunClassification,
        XfdtdRunRequest,
        XfdtdRunResult,
        preflight_xfdtd_execution,
        run_xfdtd_simulation,
    )
except ImportError:  # Flask adds python/simulation directly to sys.path.
    from remcom_xfdtd import (  # type: ignore
        data,
        XfdtdInstallation,
        XfdtdValidationError,
        discover_xfdtd_installations,
    )
    from remcom_xfdtd_runner import (  # type: ignore
        MAX_EXPECTED_OUTPUT_PATH_CHARS,
        MAX_EXPECTED_OUTPUTS,
        MAX_EXPECTED_OUTPUTS_TOTAL_CHARS,
        ProcessRunner,
        XfdtdExecutionValidationError,
        XfdtdRunClassification,
        XfdtdRunRequest,
        XfdtdRunResult,
        preflight_xfdtd_execution,
        run_xfdtd_simulation,
    )

from .engine_registry import EngineBackend, LogFn, PhaseFn, REPORTS_DIR
from .simulation_outcome import (
    evidence_only_outcome,
    is_completed_evidence_outcome,
    preparation_outcome,
)


class RemcomXfdtdEngineBackend(EngineBackend):
    """Inspect or execute an existing XFdtd-generated Simulation/Run directory."""

    engine_name = "remcom_xfdtd"

    def __init__(
        self,
        installation: XfdtdInstallation | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        process_runner: ProcessRunner | None = None,
    ) -> None:
        self.installation = installation
        self._environ = environ
        self._process_runner = process_runner
        self._request: XfdtdRunRequest | None = None
        self._preflight: dict[str, Any] | None = None
        self._last_result: XfdtdRunResult | None = None
        self._lock = threading.RLock()

    def _installation(self) -> XfdtdInstallation | None:
        if self.installation is not None:
            return self.installation
        try:
            installations = discover_xfdtd_installations(environ=self._environ)
        except (OSError, XfdtdValidationError):
            return None
        return installations[0] if installations else None

    def start(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        installation = self._installation()
        if phase:
            phase("XFdtd Doctor", "Non-launching installation discovery completed.", 1.0)
        if installation is None:
            log("[remcom_xfdtd] Canonical XFdtd installation was not discovered.")
            return self._failure(
                "not_installed", "Canonical XFdtd executables were not discovered."
            )
        log(
            "[remcom_xfdtd] XFdtd executables discovered and hash-bound; no process "
            "or license client was launched."
        )
        return {
            "success": True,
            "engine": self.engine_name,
            "stage": "doctor",
            "installation": installation.to_dict(),
            "solver_execution_verified": False,
            "license_checkout_verified": False,
            "result_semantics_verified": False,
            "message": "XFdtd installation discovered without launching it.",
        }

    @staticmethod
    def _required_absolute_path(
        overrides: Mapping[str, Any], key: str
    ) -> tuple[Path | None, str | None]:
        value = overrides.get(key)
        if not isinstance(value, str) or not value.strip():
            return None, f"{key} must be a non-empty absolute path string"
        path = Path(value)
        if not path.is_absolute():
            return None, f"{key} must be an absolute path"
        return path, None

    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        project_dir, error = self._required_absolute_path(overrides, "project_dir")
        if error is not None or project_dir is None:
            return self._failure("invalid_request", error or "project_dir is required")
        simulation_dir, error = self._required_absolute_path(overrides, "simulation_dir")
        if error is not None or simulation_dir is None:
            return self._failure("invalid_request", error or "simulation_dir is required")

        raw_expected = overrides.get("expected_outputs", [])
        if not isinstance(raw_expected, (list, tuple)):
            return self._failure(
                "invalid_request", "expected_outputs must be an array of relative paths"
            )
        if len(raw_expected) > MAX_EXPECTED_OUTPUTS or not all(
            isinstance(item, str) for item in raw_expected
        ):
            return self._failure(
                "invalid_request",
                f"expected_outputs must contain at most {MAX_EXPECTED_OUTPUTS} strings",
            )
        if any(len(item) > MAX_EXPECTED_OUTPUT_PATH_CHARS for item in raw_expected):
            return self._failure(
                "invalid_request", "an expected output path exceeds its character limit"
            )
        if sum(len(item) for item in raw_expected) > MAX_EXPECTED_OUTPUTS_TOTAL_CHARS:
            return self._failure(
                "invalid_request", "expected_outputs exceeds its aggregate character limit"
            )

        allow_launch = overrides.get("allow_launch", False)
        if type(allow_launch) is not bool:
            return self._failure("invalid_request", "allow_launch must be a JSON boolean")
        output_value = overrides.get("output_root") or overrides.get("output_dir")
        if output_value is None or (isinstance(output_value, str) and not output_value.strip()):
            output_root = (REPORTS_DIR / "remcom_xfdtd").resolve()
        elif isinstance(output_value, str):
            output_root = Path(output_value)
        else:
            return self._failure("invalid_request", "output_root must be a path string")
        if not output_root.is_absolute():
            return self._failure("invalid_request", "output_root must be an absolute path")

        try:
            timeout_seconds = float(overrides.get("timeout_seconds", 3600.0))
            raw_threads = overrides.get("num_threads", 1)
            if isinstance(raw_threads, bool):
                raise ValueError("boolean thread count")
            num_threads = int(raw_threads)
            if isinstance(raw_threads, float) and not raw_threads.is_integer():
                raise ValueError("fractional thread count")
        except (TypeError, ValueError):
            return self._failure(
                "invalid_request", "timeout_seconds and num_threads must be numeric"
            )

        project_hash = overrides.get("expected_project_manifest_sha256")
        solver_hash = overrides.get("expected_solver_sha256")
        if project_hash is not None and not isinstance(project_hash, str):
            return self._failure(
                "invalid_request", "expected_project_manifest_sha256 must be a string"
            )
        if solver_hash is not None and not isinstance(solver_hash, str):
            return self._failure(
                "invalid_request", "expected_solver_sha256 must be a string"
            )

        self._request = XfdtdRunRequest(
            project_dir=project_dir,
            simulation_dir=simulation_dir,
            output_root=output_root,
            expected_outputs=tuple(raw_expected),
            timeout_seconds=timeout_seconds,
            num_threads=num_threads,
            allow_launch=allow_launch,
            expected_project_manifest_sha256=project_hash,
            expected_solver_sha256=solver_hash,
        )
        self._last_result = None
        try:
            self._preflight = preflight_xfdtd_execution(
                self._request,
                installation=self._installation(),
                environ=self._environ,
            )
        except (OSError, TypeError, ValueError, XfdtdValidationError) as exc:
            self._request = None
            return self._failure("invalid_request", str(exc))

        if phase:
            phase("XFdtd Preflight", "Existing simulation input inspected.", 0.25)
        log(
            "[remcom_xfdtd] Existing XFdtd project and Simulation/Run directory "
            "inspected; no process was launched."
        )
        return {
            "success": True,
            "engine": self.engine_name,
            "skill_key": skill_key,
            "stage": "input_prepared",
            "execution_mode": "authorized_live_solve" if allow_launch else "preflight_only",
            "allow_launch": allow_launch,
            "launch_attempted": False,
            "preflight": self._preflight,
            "ready_for_native_execution": bool(
                self._preflight.get("ready_for_native_execution")
            ),
            "solver_execution_verified": False,
            "license_checkout_verified": False,
            "result_semantics_verified": False,
            "outcome_contract": preparation_outcome("input_prepared"),
            "message": "Existing XFdtd Simulation/Run request inspected and prepared.",
        }

    def solve(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        if self._request is None:
            return self._failure(
                "not_prepared", "model() must validate an existing simulation first"
            )
        installation = self._installation()
        try:
            self._preflight = preflight_xfdtd_execution(
                self._request, installation=installation, environ=self._environ
            )
        except (OSError, TypeError, ValueError, XfdtdValidationError) as exc:
            return self._failure("preflight_rejected", str(exc))
        if not self._preflight.get("ready_for_native_execution"):
            log("[remcom_xfdtd] Native execution blocked by fail-closed preflight.")
            return {
                **self._failure(
                    "preflight_blocked",
                    "XFdtd native execution prerequisites were not satisfied.",
                ),
                "preflight": self._preflight,
            }
        if installation is None:
            return self._failure("not_installed", "XFdtd installation is unavailable")

        if phase:
            phase("XFdtd Process", "Executing staged xfsolver process.", 0.5)
        log("[remcom_xfdtd] Starting isolated, hash-bound existing-simulation execution.")
        try:
            result = run_xfdtd_simulation(
                self._request,
                installation=installation,
                environ=self._environ,
                process_runner=self._process_runner,
            )
        except (OSError, XfdtdExecutionValidationError) as exc:
            return {
                **self._failure("execution_rejected", str(exc)),
                "preflight": self._preflight,
            }
        self._last_result = result
        payload = self._result_payload(result)
        if result.classification is XfdtdRunClassification.COMPLETED_WITH_OUTPUTS:
            log(
                "[remcom_xfdtd] Process exited with expected changed files; license, "
                "solver completion, and scientific semantics remain unverified."
            )
            return {
                "success": False,
                **payload,
                "stage": "process_and_filesystem_evidence_retained",
                "outcome_contract": evidence_only_outcome(
                    "xfdtd_process_and_changed_expected_output_files"
                ),
            }
        return {
            "success": False,
            **payload,
            "failure": {
                "category": result.classification.value,
                "message": f"XFdtd execution ended as {result.classification.value}.",
                "retryable": result.classification
                in {
                    XfdtdRunClassification.TIMED_OUT,
                    XfdtdRunClassification.LAUNCH_ERROR,
                },
                "evidence": [str(result.manifest_path)],
            },
        }

    def report(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        if self._last_result is None:
            return self._failure("not_executed", "No XFdtd process evidence is available")
        if self._last_result.classification is not XfdtdRunClassification.COMPLETED_WITH_OUTPUTS:
            return self._failure(
                self._last_result.classification.value,
                "XFdtd did not complete with the explicitly expected changed files",
            )
        if phase:
            phase("XFdtd Evidence", "Returning unparsed process/file evidence.", 1.0)
        log("[remcom_xfdtd] Returning evidence manifest; outputs were not scientifically parsed.")
        return {
            "success": False,
            **self._result_payload(self._last_result),
            "stage": "process_and_filesystem_evidence_retained",
            "outcome_contract": evidence_only_outcome(
                "xfdtd_process_and_changed_expected_output_files"
            ),
        }

    def simulate_skill(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            try:
                merged_overrides = self.merge_skill_overrides(skill_key, overrides)
            except (TypeError, ValueError) as exc:
                return self._failure("invalid_request", str(exc))
            prepared = self.model(skill_key, merged_overrides, log, phase)
            if not prepared.get("success"):
                return prepared
            if merged_overrides.get("allow_launch") is not True:
                return prepared
            execution = self.solve(log, phase)
            if not execution.get("success") and not is_completed_evidence_outcome(execution):
                return execution
            return self.report(log, phase)

    def _result_payload(self, result: XfdtdRunResult) -> Dict[str, Any]:
        return {
            "engine": self.engine_name,
            **result.to_dict(),
            "preflight": self._preflight,
            "solver_execution_verified": False,
            "license_checkout_verified": False,
            "result_semantics_verified": False,
            "certification": self._uncertified_payload(
                "license_checkout_not_verified",
                "solver_completion_not_verified",
                "result_semantics_not_verified",
            ),
        }

    @staticmethod
    def _uncertified_payload(*blocking_reasons: str) -> Dict[str, Any]:
        return {
            "schema": "metaclaw.remcom-xfdtd.certification/v2",
            "encoding": data.ENCODING,
            "status": "uncertified",
            "certified": False,
            "gates": {
                "project_hash_bound": False,
                "canonical_executable_hash_bound": False,
                "existing_solver_input_validated": False,
                "expected_changed_outputs_observed": False,
                "native_process_exit_zero": False,
                "license_checkout_verified": False,
                "solver_execution_verified": False,
                "result_semantics_verified": False,
            },
            "blocking_reasons": list(blocking_reasons),
        }

    def _failure(self, category: str, message: str) -> Dict[str, Any]:
        return {
            "success": False,
            "engine": self.engine_name,
            "solver_execution_verified": False,
            "license_checkout_verified": False,
            "result_semantics_verified": False,
            "certification": self._uncertified_payload(
                category,
                "license_checkout_not_verified",
                "solver_completion_not_verified",
                "result_semantics_not_verified",
            ),
            "failure": {
                "category": category,
                "message": message,
                "retryable": False,
                "evidence": [],
            },
        }


__all__ = ["RemcomXfdtdEngineBackend"]
