"""Ansys Nuhertz FilterSolutions backend for MetaClaw — fail-closed by design.

FilterSolutions 2024 R2 (the release installed with AEDT 2024.2 under
``C:\\Program Files\\AnsysEM\\v242\\Win64\\Nuhertz``) has **no headless
automation route** on this platform.  Three independently verified blockers
(see ``scratch_nuhertz_api_findings.md`` and
``skills/ansys-nuhertz-filtersolutions/references/``):

1. The pyaedt ``ansys.aedt.core.filtersolutions`` API hard-gates at AEDT
   2025 R1+ (``filtersolutions_core/dll_interface.py`` raises ``ValueError``
   for anything older), and ``FilterSolutionsAPI.dll`` — the DLL that API
   loads — first ships with AEDT 2025 R1.  It does not exist anywhere in the
   2024 R2 (or 2023 R1) install tree.
2. There is no COM server: the registered ProgIDs are ``.ftr`` file
   associations without CLSIDs.
3. There is no CLI: ``filter_solutions.exe`` is a GUI-subsystem binary that
   only accepts an ``.ftr`` path to open interactively.

This backend therefore implements exactly what is executable today:

* ``model()`` validates a lumped filter design **specification** and retains
  it as a design-entry artifact.  This is preparation only — it never claims
  any synthesis, response, or export happened.
* ``solve()`` **always fails closed** with a structured error citing the
  version gate, and directs callers to the two real routes:
  (a) ``skills/ansys-nuhertz-filtersolutions`` (``scripts/nuhertz_case.py
  write-ftr``) for GUI design entry, and (b) ``python/simulation/filterlib``
  for executable filter synthesis that does not involve FilterSolutions.
* ``report()`` fails closed because no solver result can exist.

The terminology vocabulary in ``terminology/mappings/nuhertz.toml`` describes
words, not capabilities; per
``research/solver_terminology_and_discovery_roadmap.md`` it must never be
presented as proof of executable support.
"""

from __future__ import annotations

import copy
import hashlib
from metaclaw_core import yaml_io
import logging
import math
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from modules.engine_registry import (
    EngineBackend,
    LogFn,
    PhaseFn,
    register_engine,
)
from modules.simulation_outcome import failure_outcome, preparation_outcome

logger = logging.getLogger(__name__)

ENGINE_NAME = "nuhertz_filtersolutions"

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
NUHERTZ_DESIGNS_DIR = RESULTS_DIR / "nuhertz_designs"

INSTALLED_RELEASE = "FilterSolutions 2024 R2 (Ansys Electromagnetics Suite v242)"
HEADLESS_API_FIRST_SHIPS_WITH = "AEDT 2025 R1 (FilterSolutionsAPI.dll)"
PYAEDT_VERSION_GATE = (
    "ansys.aedt.core.filtersolutions_core.dll_interface refuses AEDT versions "
    "below 2025 R1 and loads <install>/nuhertz/FilterSolutionsAPI.dll, which "
    "does not ship with 2024 R2"
)
DESIGN_ENTRY_SKILL_PATH = "skills/ansys-nuhertz-filtersolutions"
DESIGN_ENTRY_SCRIPT_HINT = (
    f"{DESIGN_ENTRY_SKILL_PATH}/scripts/nuhertz_case.py write-ftr"
)
EXECUTABLE_SYNTHESIS_PATH = "python/simulation/filterlib"

SOLVE_BLOCKED_MESSAGE = (
    "Headless FilterSolutions execution is unavailable on 2024 R2: the pyaedt "
    "filtersolutions API requires AEDT 2025 R1 or later ("
    + PYAEDT_VERSION_GATE
    + "); there is additionally no COM server and no CLI. No result was "
    "fabricated. Use (a) the repo skill "
    + DESIGN_ENTRY_SKILL_PATH
    + " (scripts write-ftr) to generate .ftr design-entry files for the GUI, "
    "or (b) " + EXECUTABLE_SYNTHESIS_PATH + " for executable filter synthesis "
    "that does not involve FilterSolutions."
)

VALID_FILTER_CLASSES = ("band_pass", "band_stop", "high_pass", "low_pass")
VALID_RESPONSE_TYPES = (
    "bessel",
    "butterworth",
    "chebyshev_i",
    "chebyshev_ii",
    "elliptic",
    "gaussian",
    "legendre",
)
RIPPLE_REQUIRED_RESPONSES = ("chebyshev_i", "elliptic")
MIN_ORDER = 1
MAX_ORDER = 40

_SPEC_KEYS = frozenset(
    {
        "filter_class",
        "response_type",
        "order",
        "passband_ripple_db",
        "center_frequency_hz",
        "bandwidth_hz",
        "cutoff_frequency_hz",
        "source_impedance_ohm",
        "load_impedance_ohm",
        "allow_launch",
    }
)
# Keys injected by generic dispatch surfaces (for example the Node skill
# loader always sends pattern_type). They are acknowledged and ignored, never
# silently treated as filter parameters.
_TOLERATED_TRANSPORT_KEYS = frozenset({"pattern_type", "skill_key"})


def _canonical_yaml(payload: Any) -> str:
    return yaml_io.dumps(payload, sort_keys=True)


def _retain_design_spec_artifact(
    skill_key: str, spec_document: Dict[str, Any]
) -> Path:
    """Create a uniquely named spec artifact without ever replacing a peer.

    ``time_ns`` keeps filenames sortable for operators while the UUID makes
    independent calls unique even when the system clock is frozen or has
    insufficient resolution.  Exclusive mode is the final race-free guard:
    an existing artifact is immutable, so a (vanishingly unlikely) UUID
    collision is retried instead of overwritten.
    """

    NUHERTZ_DESIGNS_DIR.mkdir(parents=True, exist_ok=True)
    serialized = yaml_io.dumps(spec_document, sort_keys=True)
    timestamp_ns = time.time_ns()
    for _attempt in range(16):
        nonce = uuid.uuid4().hex
        tag = f"nuhertz_{skill_key}_{timestamp_ns}_{nonce}"
        spec_file = NUHERTZ_DESIGNS_DIR / f"{tag}_lumped_spec.yaml"
        try:
            with spec_file.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(serialized)
        except FileExistsError:
            continue
        return spec_file

    raise RuntimeError(
        "unable to allocate a unique Nuhertz design-spec artifact after 16 attempts"
    )


# ---------------------------------------------------------------------------
# Capability surface (truthful, YAML-serializable, hash-bound)
# ---------------------------------------------------------------------------
NUHERTZ_FILTERSOLUTIONS_CAPABILITY_PROFILE: Dict[str, Any] = {
    "schema": "metaclaw.nuhertz-filtersolutions-capability/v2",
    "engine": ENGINE_NAME,
    "vendor_tool": "Ansys Nuhertz FilterSolutions",
    "installed_release": INSTALLED_RELEASE,
    "current_capability": "design_entry_only",
    "headless_api_available": False,
    "headless_api_first_ships_with": HEADLESS_API_FIRST_SHIPS_WITH,
    "pyaedt_version_gate": PYAEDT_VERSION_GATE,
    "com_server_available": False,
    "cli_available": False,
    "supported_operations": [
        "lumped_filter_design_spec_validation",
        "design_spec_artifact_retention",
        f"ftr_design_entry_file_generation (via {DESIGN_ENTRY_SKILL_PATH})",
    ],
    "blocked_operations": [
        "headless_filter_synthesis",
        "netlist_extraction",
        "ideal_response_extraction",
        "s_parameter_export",
        "aedt_export_automation",
    ],
    "executable_alternatives": {
        "design_entry": DESIGN_ENTRY_SCRIPT_HINT,
        "filter_synthesis": EXECUTABLE_SYNTHESIS_PATH,
        "upgrade_path": (
            "Install AEDT 2025 R1+ so FilterSolutionsAPI.dll exists, then "
            "re-run the skill preflight before promoting any headless claim."
        ),
    },
    "vocabulary_profile": (
        "python/simulation/terminology/mappings/nuhertz.toml "
        "(vocabulary only; never proof of executable support)"
    ),
}


def capability_profile() -> Dict[str, Any]:
    """Return the immutable capability declaration plus its content hash."""

    profile = copy.deepcopy(NUHERTZ_FILTERSOLUTIONS_CAPABILITY_PROFILE)
    digest = hashlib.sha256(
        _canonical_yaml(NUHERTZ_FILTERSOLUTIONS_CAPABILITY_PROFILE).encode("utf-8")
    ).hexdigest()
    return {
        "capability_profile": profile,
        "capability_profile_sha256": digest,
    }


# ---------------------------------------------------------------------------
# Spec validation helpers
# ---------------------------------------------------------------------------
def _positive_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _validate_lumped_spec(params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a lumped filter spec. Returns {'spec': ...} or {'errors': [...]}."""

    errors: List[str] = []
    ignored = sorted(k for k in params if k in _TOLERATED_TRANSPORT_KEYS)
    unknown = sorted(
        k for k in params if k not in _SPEC_KEYS and k not in _TOLERATED_TRANSPORT_KEYS
    )
    if unknown:
        errors.append(
            "unknown filter spec keys (silently discarding inputs is not "
            "allowed): " + ", ".join(unknown)
        )

    filter_class = str(params.get("filter_class") or "").strip().lower()
    if filter_class not in VALID_FILTER_CLASSES:
        errors.append(
            f"filter_class must be one of {', '.join(VALID_FILTER_CLASSES)}; "
            f"got {params.get('filter_class')!r}"
        )

    response_type = str(params.get("response_type") or "").strip().lower()
    if response_type not in VALID_RESPONSE_TYPES:
        errors.append(
            f"response_type must be one of {', '.join(VALID_RESPONSE_TYPES)}; "
            f"got {params.get('response_type')!r}"
        )

    order_raw = params.get("order")
    order: Optional[int] = None
    if isinstance(order_raw, bool) or not isinstance(order_raw, int):
        errors.append(f"order must be an integer; got {order_raw!r}")
    elif not (MIN_ORDER <= order_raw <= MAX_ORDER):
        errors.append(f"order must be within [{MIN_ORDER}, {MAX_ORDER}]; got {order_raw}")
    else:
        order = order_raw

    spec: Dict[str, Any] = {
        "filter_class": filter_class,
        "response_type": response_type,
        "order": order,
    }

    ripple = params.get("passband_ripple_db")
    if ripple is not None:
        if (
            isinstance(ripple, bool)
            or not isinstance(ripple, (int, float))
            or not math.isfinite(float(ripple))
            or float(ripple) < 0.0
        ):
            errors.append(f"passband_ripple_db must be a finite number >= 0; got {ripple!r}")
        else:
            spec["passband_ripple_db"] = float(ripple)
    elif response_type in RIPPLE_REQUIRED_RESPONSES:
        errors.append(f"passband_ripple_db is required for response_type {response_type!r}")

    if filter_class in {"band_pass", "band_stop"}:
        center = _positive_number(params.get("center_frequency_hz"))
        width = _positive_number(params.get("bandwidth_hz"))
        if center is None:
            errors.append(
                "center_frequency_hz must be a finite positive number for "
                f"filter_class {filter_class!r}"
            )
        if width is None:
            errors.append(
                "bandwidth_hz must be a finite positive number for "
                f"filter_class {filter_class!r}"
            )
        if center is not None and width is not None and width >= 2.0 * center:
            errors.append("bandwidth_hz must be smaller than twice center_frequency_hz")
        spec["center_frequency_hz"] = center
        spec["bandwidth_hz"] = width
    elif filter_class in {"low_pass", "high_pass"}:
        cutoff = _positive_number(params.get("cutoff_frequency_hz"))
        if cutoff is None:
            errors.append(
                "cutoff_frequency_hz must be a finite positive number for "
                f"filter_class {filter_class!r}"
            )
        spec["cutoff_frequency_hz"] = cutoff

    for key in ("source_impedance_ohm", "load_impedance_ohm"):
        value = _positive_number(params.get(key))
        if value is None:
            errors.append(f"{key} must be a finite positive number; got {params.get(key)!r}")
        spec[key] = value

    if params.get("allow_launch") not in (False, None):
        errors.append(
            "allow_launch must remain false: this backend never launches the "
            "FilterSolutions GUI; supervised launches belong to "
            + DESIGN_ENTRY_SKILL_PATH
        )
    spec["allow_launch"] = False

    if errors:
        return {"errors": errors, "ignored_keys": ignored}
    return {"spec": spec, "ignored_keys": ignored}


# ---------------------------------------------------------------------------
# EngineBackend implementation
# ---------------------------------------------------------------------------
class NuhertzFilterSolutionsEngineBackend(EngineBackend):
    """Design-entry-only backend; native execution always fails closed."""

    engine_name = ENGINE_NAME

    def __init__(self) -> None:
        self._last_model_result: Optional[Dict[str, Any]] = None

    # -- step 1 -------------------------------------------------------------
    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        self._last_model_result = None
        params = self.merge_skill_overrides(skill_key, overrides)

        if phase:
            phase("Validating Filter Spec", f"Checking lumped filter spec for {skill_key}.", 0.3)

        validation = _validate_lumped_spec(params)
        if "errors" in validation:
            message = (
                "Nuhertz FilterSolutions design spec rejected: "
                + "; ".join(validation["errors"])
            )
            log(f"[{ENGINE_NAME}] {message}")
            return {
                "success": False,
                "engine": ENGINE_NAME,
                "error": message,
                "failure": {
                    "category": "invalid_design_spec",
                    "message": message,
                    "retryable": False,
                    "evidence": validation["errors"],
                },
            }

        spec = validation["spec"]
        spec_document = {
            "schema": "metaclaw.nuhertz-lumped-filter-spec/v2",
            "engine": ENGINE_NAME,
            "skill_key": skill_key,
            "spec": spec,
            "capability": capability_profile(),
            "next_steps": {
                "design_entry": DESIGN_ENTRY_SCRIPT_HINT,
                "executable_synthesis": EXECUTABLE_SYNTHESIS_PATH,
            },
        }
        spec_file = _retain_design_spec_artifact(skill_key, spec_document)

        log(
            f"[{ENGINE_NAME}] Validated lumped filter spec for {skill_key}: "
            f"{spec['filter_class']}/{spec['response_type']} order {spec['order']}."
        )
        log(f"[{ENGINE_NAME}] Design-entry spec retained: {spec_file}")
        if phase:
            phase("Design Spec Prepared", "Spec retained for .ftr design entry.", 1.0)

        result: Dict[str, Any] = {
            "success": True,
            "engine": ENGINE_NAME,
            "skill_key": skill_key,
            "stage": "design_spec_prepared",
            "execution_mode": "design_entry_preparation_only",
            "spec": spec,
            "spec_file": str(spec_file),
            "ignored_transport_keys": validation["ignored_keys"],
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "outcome_contract": preparation_outcome("design_spec_prepared"),
            "message": (
                "Lumped filter spec validated and retained for design entry. "
                "No FilterSolutions synthesis ran and none can run headless on "
                "2024 R2."
            ),
        }
        self._last_model_result = result
        return result

    # -- step 2 -------------------------------------------------------------
    def solve(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        log(f"[{ENGINE_NAME}] {SOLVE_BLOCKED_MESSAGE}")
        if phase:
            phase("FilterSolutions Blocked", "No headless execution route exists on 2024 R2.", 1.0)
        return {
            "success": False,
            "engine": ENGINE_NAME,
            "stage": "headless_execution_unavailable",
            "execution_mode": "design_entry_preparation_only",
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "error": SOLVE_BLOCKED_MESSAGE,
            "outcome_contract": failure_outcome("headless_execution_unavailable"),
            "failure": {
                "category": "headless_vendor_api_unavailable",
                "message": SOLVE_BLOCKED_MESSAGE,
                "retryable": False,
                "installed_release": INSTALLED_RELEASE,
                "version_gate": PYAEDT_VERSION_GATE,
                "evidence": [
                    "pyaedt_filtersolutions_hard_gates_below_aedt_2025r1",
                    "filtersolutionsapi_dll_absent_from_2024r2_install",
                    "no_com_server_progids_are_file_associations_only",
                    "no_cli_gui_subsystem_binary_only",
                ],
                "remediation": [
                    f"design entry: {DESIGN_ENTRY_SCRIPT_HINT}",
                    f"executable synthesis: {EXECUTABLE_SYNTHESIS_PATH}",
                    "upgrade: install AEDT 2025 R1+ (ships FilterSolutionsAPI.dll), then re-run the skill preflight",
                ],
            },
        }

    # -- step 3 -------------------------------------------------------------
    def report(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        message = (
            "No FilterSolutions result exists to report: headless execution is "
            "blocked on 2024 R2, so there is nothing to extract. Retained "
            "design-entry artifacts live under results/nuhertz_designs."
        )
        log(f"[{ENGINE_NAME}] {message}")
        if phase:
            phase("No Report", "No solver result exists to report.", 1.0)
        return {
            "success": False,
            "engine": ENGINE_NAME,
            "stage": "no_solver_result",
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "error": message,
            "outcome_contract": failure_outcome("no_solver_result"),
            "failure": {
                "category": "headless_vendor_api_unavailable",
                "message": message,
                "retryable": False,
                "evidence": [],
            },
        }

    # -- metadata -----------------------------------------------------------
    def capability(self) -> Dict[str, Any]:
        """Truthful machine-readable capability/status declaration."""

        return {
            "engine": ENGINE_NAME,
            **capability_profile(),
        }


def register() -> NuhertzFilterSolutionsEngineBackend:
    """Instantiate and register the backend under 'nuhertz_filtersolutions'."""

    backend = NuhertzFilterSolutionsEngineBackend()
    register_engine(backend)
    return backend


__all__ = [
    "ENGINE_NAME",
    "NUHERTZ_FILTERSOLUTIONS_CAPABILITY_PROFILE",
    "NuhertzFilterSolutionsEngineBackend",
    "SOLVE_BLOCKED_MESSAGE",
    "capability_profile",
    "register",
]
