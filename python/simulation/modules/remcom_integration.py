"""MetaClaw engine adapter for existing Remcom Wireless InSite projects.

This adapter intentionally does not generate Wireless InSite XML and does not
claim that output files prove a licensed or scientifically valid solve.  It
exposes the deterministic, isolated ``wibatch.exe`` process boundary while
retaining that evidence limitation in every result.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

try:
    from ..remcom_wireless_insite import (
        MAX_EXPECTED_OUTPUT_PATH_CHARS,
        MAX_EXPECTED_OUTPUTS,
        MAX_EXPECTED_OUTPUTS_TOTAL_CHARS,
        RunClassification,
        WirelessInSiteInstallation,
        WirelessInSiteNotFoundError,
        WirelessInSiteRunRequest,
        WirelessInSiteRunResult,
        discover_wireless_insite,
        doctor_wireless_insite,
        preflight_wireless_insite,
        run_wireless_insite,
    )
except ImportError:  # Flask imports modules with python/simulation on sys.path.
    from remcom_wireless_insite import (  # type: ignore
        MAX_EXPECTED_OUTPUT_PATH_CHARS,
        MAX_EXPECTED_OUTPUTS,
        MAX_EXPECTED_OUTPUTS_TOTAL_CHARS,
        RunClassification,
        WirelessInSiteInstallation,
        WirelessInSiteNotFoundError,
        WirelessInSiteRunRequest,
        WirelessInSiteRunResult,
        discover_wireless_insite,
        doctor_wireless_insite,
        preflight_wireless_insite,
        run_wireless_insite,
    )

from .engine_registry import EngineBackend, LogFn, PhaseFn, REPORTS_DIR
from .simulation_outcome import (
    evidence_only_outcome,
    is_completed_evidence_outcome,
    preparation_outcome,
)

try:
    from ..validation.remcom_fixture_inventory import verify_inventory_report
except ImportError:  # Flask imports modules with python/simulation on sys.path.
    from validation.remcom_fixture_inventory import verify_inventory_report  # type: ignore


REMCOM_FIXTURE_INVENTORY_ENV = "METACLAW_REMCOM_FIXTURE_INVENTORY"


class RemcomWirelessInSiteEngineBackend(EngineBackend):
    """Run a caller-supplied Wireless InSite XML project through ``wibatch``."""

    engine_name = "remcom_wireless_insite"

    def __init__(
        self,
        installation: Optional[WirelessInSiteInstallation] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.installation = installation
        self._environ = environ
        self._request: Optional[WirelessInSiteRunRequest] = None
        self._last_result: Optional[WirelessInSiteRunResult] = None
        self._preflight: Optional[Dict[str, Any]] = None
        self._last_fixture_qualification: Dict[str, Any] = {
            "verified": False,
            "status": "not_configured",
            "blocking_reason": "fixture_inventory_not_configured",
        }
        self._lock = threading.RLock()

    def _installation(self) -> Optional[WirelessInSiteInstallation]:
        if self.installation is not None:
            return self.installation
        try:
            # Keep discovery on the same injected environment boundary used by
            # doctor/preflight.  Tests, embedded runtimes, and managed desktop
            # launches may deliberately provide a reduced environment; falling
            # back to the parent process here could discover a different binary
            # than the one later qualified for execution.
            return discover_wireless_insite(environ=self._environ)
        except WirelessInSiteNotFoundError:
            return None

    def _fixture_qualification(
        self,
        installation: Optional[WirelessInSiteInstallation],
        *,
        requested_project_xml: Optional[Path] = None,
    ) -> Dict[str, Any]:
        environment = self._environ if self._environ is not None else os.environ
        report_value = str(environment.get(REMCOM_FIXTURE_INVENTORY_ENV, "") or "").strip()
        if not report_value:
            return {
                "verified": False,
                "status": "not_configured",
                "blocking_reason": "fixture_inventory_not_configured",
                "environment_variable": REMCOM_FIXTURE_INVENTORY_ENV,
            }
        if installation is None:
            return {
                "verified": False,
                "status": "installation_unavailable",
                "blocking_reason": "wireless_insite_installation_unavailable",
                "environment_variable": REMCOM_FIXTURE_INVENTORY_ENV,
            }
        try:
            return {
                "status": "verified",
                **verify_inventory_report(
                    Path(report_value),
                    installation=installation,
                    requested_project_xml=requested_project_xml,
                ),
            }
        except Exception as exc:
            return {
                "verified": False,
                "status": "invalid",
                "blocking_reason": "fixture_inventory_verification_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "environment_variable": REMCOM_FIXTURE_INVENTORY_ENV,
            }

    def start(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        installation = self._installation()
        doctor = doctor_wireless_insite(
            [installation.installation_dir] if installation is not None else None,
            environ=self._environ,
        )
        payload = doctor.to_dict()
        self._last_fixture_qualification = self._fixture_qualification(installation)
        if phase:
            phase(
                "Wireless InSite Doctor",
                "Non-launching installation discovery completed.",
                1.0,
            )
        log(
            "[remcom_wireless_insite] wibatch discovered; license checkout and solve "
            "remain unverified until an authorized run."
            if doctor.executable_discovered
            else "[remcom_wireless_insite] canonical wibatch executable was not discovered."
        )
        return {
            "success": doctor.executable_discovered,
            "engine": self.engine_name,
            "stage": "doctor",
            "solver_execution_verified": False,
            "license_checkout_verified": False,
            "result_semantics_verified": False,
            "certification": self._uncertified_payload(
                "license_checkout_not_verified",
                "electromagnetic_solve_not_verified",
                "result_semantics_not_verified",
            ),
            "doctor": payload,
            "fixture_qualification": self._last_fixture_qualification,
            "message": (
                "Wireless InSite is discoverable without launching it."
                if doctor.executable_discovered
                else "Wireless InSite is unavailable."
            ),
        }

    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        project_value = overrides.get("project_xml") or overrides.get(
            "wireless_insite_xml"
        )
        if not isinstance(project_value, str) or not project_value.strip():
            return self._failure(
                "invalid_request",
                "Remcom Wireless InSite requires an absolute overrides.project_xml path.",
            )
        expected_raw = overrides.get("expected_outputs") or []
        if not isinstance(expected_raw, (list, tuple)):
            return self._failure(
                "invalid_request",
                "expected_outputs must be an array of relative paths.",
            )
        if not expected_raw:
            return self._failure(
                "invalid_request",
                "expected_outputs must declare at least one concrete relative result path.",
            )
        if len(expected_raw) > MAX_EXPECTED_OUTPUTS:
            return self._failure(
                "invalid_request",
                f"expected_outputs must contain at most {MAX_EXPECTED_OUTPUTS} paths.",
            )
        if not all(isinstance(item, str) for item in expected_raw):
            return self._failure(
                "invalid_request",
                "expected_outputs must be an array of relative path strings.",
            )
        if any(len(item) > MAX_EXPECTED_OUTPUT_PATH_CHARS for item in expected_raw):
            return self._failure(
                "invalid_request",
                "Each expected output path must contain at most "
                f"{MAX_EXPECTED_OUTPUT_PATH_CHARS} characters.",
            )
        total_expected_chars = sum(len(item) for item in expected_raw)
        if total_expected_chars > MAX_EXPECTED_OUTPUTS_TOTAL_CHARS:
            return self._failure(
                "invalid_request",
                "Expected output paths must contain at most "
                f"{MAX_EXPECTED_OUTPUTS_TOTAL_CHARS} characters in aggregate.",
            )
        allow_launch_value = overrides.get("allow_launch", False)
        if not isinstance(allow_launch_value, bool):
            return self._failure(
                "invalid_request", "allow_launch must be a JSON boolean."
            )
        output_value = overrides.get("output_root") or overrides.get("output_dir")
        if isinstance(output_value, str) and output_value.strip():
            output_root = Path(output_value)
        else:
            output_root = (REPORTS_DIR / "remcom_wireless_insite").resolve()
            try:
                output_root.mkdir(parents=True, exist_ok=True)
            except OSError:
                return self._failure(
                    "output_unavailable",
                    "The managed Wireless InSite evidence directory could not be created.",
                )
        project_root_value = overrides.get("project_root")
        if project_root_value is not None and (
            not isinstance(project_root_value, str) or not project_root_value.strip()
        ):
            return self._failure(
                "invalid_request", "project_root must be a non-empty absolute path."
            )
        try:
            timeout_seconds = float(overrides.get("timeout_seconds", 3600.0))
        except (TypeError, ValueError):
            return self._failure("invalid_request", "timeout_seconds must be numeric.")

        self._request = WirelessInSiteRunRequest(
            project_xml=Path(project_value),
            project_root=(
                Path(project_root_value)
                if isinstance(project_root_value, str)
                else None
            ),
            output_root=output_root,
            expected_outputs=tuple(expected_raw),
            timeout_seconds=timeout_seconds,
            allow_launch=allow_launch_value,
        )
        self._last_result = None
        installation = self._installation()
        preflight = preflight_wireless_insite(
            self._request,
            executable=installation.executable if installation is not None else None,
            environ=self._environ,
        )
        self._preflight = preflight.to_dict()
        self._last_fixture_qualification = self._fixture_qualification(
            installation,
            requested_project_xml=self._request.project_xml,
        )
        if not preflight.input_validated:
            return {
                **self._failure(
                    "invalid_request",
                    "Wireless InSite project preflight rejected the input.",
                ),
                "preflight": self._preflight,
            }
        log(
            "[remcom_wireless_insite] Existing project request prepared; no XML was generated or modified."
        )
        if phase:
            phase("Wireless InSite Input", "Existing-project request prepared.", 0.25)
        return {
            "success": True,
            "engine": self.engine_name,
            "stage": "input_prepared",
            "project_xml": str(self._request.project_xml),
            "preflight": self._preflight,
            "fixture_qualification": self._last_fixture_qualification,
            "solver_execution_verified": False,
            "outcome_contract": preparation_outcome("input_prepared"),
            "message": "Existing Wireless InSite project request prepared.",
        }

    def solve(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        if self._request is None:
            return self._failure(
                "not_prepared",
                "model() must prepare an existing project before execution.",
            )
        installation = self._installation()
        if installation is None:
            return self._failure(
                "not_installed",
                "Canonical Wireless InSite wibatch.exe was not discovered.",
            )

        preflight = preflight_wireless_insite(
            self._request,
            executable=installation.executable,
            environ=self._environ,
        )
        self._preflight = preflight.to_dict()
        if not preflight.ready_for_native_execution:
            log(
                "[remcom_wireless_insite] Native execution blocked by fail-closed preflight."
            )
            return {
                **self._failure(
                    "preflight_blocked",
                    "Wireless InSite native execution prerequisites were not satisfied.",
                ),
                "preflight": self._preflight,
            }

        self._last_fixture_qualification = self._fixture_qualification(
            installation,
            requested_project_xml=self._request.project_xml,
        )
        if not self._last_fixture_qualification.get("verified"):
            log(
                "[remcom_wireless_insite] Native execution blocked because the retained "
                "v4 fixture inventory is missing, stale, or invalid."
            )
            return {
                **self._failure(
                    "fixture_qualification_required",
                    "A verified, hash-bound native v4 fixture inventory is required before Wireless InSite launch.",
                ),
                "preflight": self._preflight,
                "fixture_qualification": self._last_fixture_qualification,
            }

        qualified_executable_sha256 = self._last_fixture_qualification.get(
            "executable_sha256"
        )
        qualified_project_sha256 = self._last_fixture_qualification.get(
            "authorized_project_sha256"
        )
        qualified_project_xml = self._last_fixture_qualification.get(
            "authorized_project_xml"
        )
        preflight_project_xml = self._preflight.get("project_xml")
        qualification_matches_preflight = all(
            (
                isinstance(qualified_executable_sha256, str),
                isinstance(qualified_project_sha256, str),
                isinstance(qualified_project_xml, str),
                self._preflight.get("executable_sha256")
                == qualified_executable_sha256,
                self._preflight.get("project_xml_sha256") == qualified_project_sha256,
                isinstance(preflight_project_xml, str),
                isinstance(qualified_project_xml, str)
                and isinstance(preflight_project_xml, str)
                and os.path.normcase(os.path.abspath(qualified_project_xml))
                == os.path.normcase(os.path.abspath(preflight_project_xml)),
            )
        )
        if not qualification_matches_preflight:
            log(
                "[remcom_wireless_insite] Native execution blocked because fixture "
                "qualification does not match the exact preflight project/executable."
            )
            return {
                **self._failure(
                    "fixture_qualification_required",
                    "Fixture qualification must match the exact requested project path, project SHA-256, and wibatch SHA-256.",
                ),
                "preflight": self._preflight,
                "fixture_qualification": self._last_fixture_qualification,
            }

        if phase:
            phase("Wireless InSite Process", "Executing isolated wibatch process.", 0.5)
        log(
            "[remcom_wireless_insite] Starting isolated existing-project wibatch execution."
        )
        try:
            result = run_wireless_insite(
                self._request,
                executable=installation.executable,
                environ=self._environ,
                expected_project_sha256=qualified_project_sha256,
                expected_executable_sha256=qualified_executable_sha256,
            )
        except Exception as exc:
            log(
                f"[remcom_wireless_insite] Execution boundary rejected the request: {type(exc).__name__}."
            )
            return {
                **self._failure("execution_rejected", str(exc)),
                "preflight": self._preflight,
                "fixture_qualification": self._last_fixture_qualification,
            }
        self._last_result = result
        completed_with_outputs = (
            result.classification is RunClassification.COMPLETED_WITH_OUTPUTS
        )
        payload = self._result_payload(result)
        if completed_with_outputs:
            log(
                "[remcom_wireless_insite] Process exited with output files; license, solve, and "
                "result semantics remain unverified."
            )
            if phase:
                phase(
                    "Wireless InSite Evidence",
                    "Process and filesystem evidence retained.",
                    0.9,
                )
            return {
                "success": False,
                **payload,
                "stage": "process_and_filesystem_evidence_retained",
                "outcome_contract": evidence_only_outcome(
                    "wireless_insite_process_and_expected_output_files"
                ),
            }
        return {
            "success": False,
            **payload,
            "failure": {
                "category": result.classification.value,
                "message": f"Wireless InSite execution ended as {result.classification.value}.",
                "retryable": result.classification
                in {RunClassification.TIMED_OUT, RunClassification.LAUNCH_ERROR},
                "evidence": [str(result.manifest_path)],
            },
        }

    def report(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        if self._last_result is None:
            return self._failure(
                "not_executed", "No Wireless InSite process evidence is available."
            )
        if (
            self._last_result.classification
            is not RunClassification.COMPLETED_WITH_OUTPUTS
        ):
            return self._failure(
                self._last_result.classification.value,
                "Wireless InSite did not complete with the required output files.",
            )
        if phase:
            phase(
                "Wireless InSite Evidence",
                "Returning unparsed process/file evidence.",
                1.0,
            )
        log(
            "[remcom_wireless_insite] Returning evidence manifest; scientific outputs were not parsed."
        )
        return {
            "success": False,
            **self._result_payload(self._last_result),
            "stage": "process_and_filesystem_evidence_retained",
            "outcome_contract": evidence_only_outcome(
                "wireless_insite_process_and_expected_output_files"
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
            merged_overrides = self.merge_skill_overrides(skill_key, overrides)
            prepared = self.model(skill_key, merged_overrides, log, phase)
            if not prepared.get("success"):
                return prepared
            execution = self.solve(log, phase)
            if not execution.get("success") and not is_completed_evidence_outcome(
                execution
            ):
                return execution
            evidence = self.report(log, phase)
            if not evidence.get("success") and not is_completed_evidence_outcome(
                evidence
            ):
                return evidence
            return {
                **evidence,
                "success": False,
                "engine": self.engine_name,
                "execution_mode": "existing_project_xml",
                "stage": "process_and_filesystem_evidence_retained",
                "solver_execution_verified": False,
                "license_checkout_verified": False,
                "result_semantics_verified": False,
                "outcome_contract": evidence_only_outcome(
                    "wireless_insite_process_and_expected_output_files"
                ),
                "message": (
                    "Wireless InSite process completed with output files; scientific result "
                    "semantics and license checkout are not verified."
                ),
            }

    def _result_payload(self, result: WirelessInSiteRunResult) -> Dict[str, Any]:
        certification = (
            result.certification.to_dict()
            if result.certification is not None
            else self._uncertified_payload(
                "license_checkout_not_verified",
                "electromagnetic_solve_not_verified",
                "result_semantics_not_verified",
            )
        )
        return {
            "engine": self.engine_name,
            "classification": result.classification.value,
            "job_id": result.job_id,
            "workspace": str(result.workspace),
            "results_dir": str(result.results_dir),
            "returncode": result.returncode,
            "outputs": [
                {
                    "relative_path": item.relative_path,
                    "size_bytes": item.size_bytes,
                    "sha256": item.sha256,
                }
                for item in result.outputs
            ],
            "missing_expected_outputs": list(result.missing_expected_outputs),
            "manifest_path": str(result.manifest_path),
            "manifest_sha256": result.manifest_sha256,
            "manifest_sha256_path": str(result.manifest_sha256_path),
            "stdout_log_path": str(result.stdout_log_path),
            "stderr_log_path": str(result.stderr_log_path),
            "duration_seconds": result.duration_seconds,
            "preflight": self._preflight,
            "fixture_qualification": self._last_fixture_qualification,
            "certification": certification,
            "solver_execution_verified": bool(
                certification["gates"]["electromagnetic_solve_verified"]
            ),
            "license_checkout_verified": bool(
                certification["gates"]["license_checkout_verified"]
            ),
            "result_semantics_verified": bool(
                certification["gates"]["result_semantics_verified"]
            ),
        }

    @staticmethod
    def _uncertified_payload(*blocking_reasons: str) -> Dict[str, Any]:
        return {
            "schema": "metaclaw.remcom-wireless-insite.certification/v1",
            "status": "uncertified",
            "certified": False,
            "gates": {
                "canonical_executable_bound": False,
                "input_installation_version_compatible": False,
                "input_hash_bound": False,
                "explicit_expected_outputs_declared": False,
                "explicit_expected_outputs_observed": False,
                "native_process_exit_zero": False,
                "license_reference_configured": False,
                "license_checkout_verified": False,
                "electromagnetic_solve_verified": False,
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
                "electromagnetic_solve_not_verified",
                "result_semantics_not_verified",
            ),
            "failure": {
                "category": category,
                "message": message,
                "retryable": False,
                "evidence": [],
            },
        }


__all__ = ["RemcomWirelessInSiteEngineBackend"]
