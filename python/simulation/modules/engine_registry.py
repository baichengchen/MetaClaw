"""Flask-compatible simulation engine registry for MetaClaw.

Backends owned by the Flask runtime implement ``EngineBackend`` and register at
import time. TMM is intentionally owned by the Node orchestrator and does not
implement this interface. The cross-runtime taxonomy lives in
``src/metaclaw/simulation-backend-catalog.ts`` and ``engine_ids.yaml``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional

from metaclaw_core import yaml_io

from .simulation_outcome import (
    evidence_only_outcome,
    failure_outcome,
    preparation_outcome,
    scientific_success_outcome,
)
from .engine_ids import REGISTERED_ENGINE_IDS
from .skill_profile_contract import (
    SKILL_KEY_RE,
    SkillProfileError,
    validate_runtime_skill_profile,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Skill catalog helpers
# ---------------------------------------------------------------------------
SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "results" / "reports"
_MAX_SKILL_PROFILE_BYTES = 1024 * 1024


def load_skill_json(skill_key: str) -> Dict[str, Any]:
    """Compatibility callable name; read a canonical YAML skill profile."""
    normalized = str(skill_key or "").strip().lower()
    if not SKILL_KEY_RE.fullmatch(normalized):
        raise ValueError("skill_key must be a bounded lowercase identifier")
    path = (SKILLS_DIR / f"{normalized}.yaml").resolve(strict=False)
    if not path.is_relative_to(SKILLS_DIR.resolve(strict=False)):
        raise ValueError("skill_key resolves outside the skill catalog")
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Skill file not found: {path}")
    size = path.stat().st_size
    if size <= 0 or size > _MAX_SKILL_PROFILE_BYTES:
        raise ValueError(f"Skill file is outside the bounded size contract: {path}")
    payload = yaml_io.read_yaml(path, max_bytes=_MAX_SKILL_PROFILE_BYTES)
    if not isinstance(payload, dict):
        raise ValueError(f"Skill file must contain a YAML mapping: {path}")
    try:
        return validate_runtime_skill_profile(
            payload,
            expected_key=normalized,
            registered_engine_ids=REGISTERED_ENGINE_IDS,
        )
    except SkillProfileError as exc:
        raise ValueError(str(exc)) from exc


def resolve_engine_for_skill(skill_key: str) -> str:
    """Return the declared engine only for an explicitly executable profile."""

    data = load_skill_json(skill_key)
    if data["implemented"] is not True:
        raise ValueError(f"Skill '{skill_key}' is not executable")
    return str(data["engine"])


def load_prompt_skill_module(skill_key: str) -> ModuleType:
    """Load the Python prompt module referenced by a prompt-generation skill."""
    skill = load_skill_json(skill_key)
    module_stem = str(skill.get("prompt_module") or f"{skill_key}_prompt").strip()
    module_stem = Path(module_stem).name.removesuffix(".py")
    if not module_stem:
        raise RuntimeError(f"Skill '{skill_key}' does not define a prompt module.")

    module_path = SKILLS_DIR / f"{module_stem}.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Prompt module not found for skill '{skill_key}': {module_path}")

    module_name = f"metaclaw_prompt_skill_{module_stem}_{int(module_path.stat().st_mtime_ns)}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load prompt module spec: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Abstract backend interface
# ---------------------------------------------------------------------------
LogFn = Callable[[str], None]
PhaseFn = Callable[[str, str, float], None]


class EngineBackend(ABC):
    """Three-step interface for backends registered in this Flask process."""

    engine_name: str = ""

    @abstractmethod
    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Step 1: Build the unit-cell geometry."""
        ...

    @abstractmethod
    def solve(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Step 2: Run the EM solve."""
        ...

    @abstractmethod
    def report(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Step 3: Extract S-parameters and write CSV."""
        ...

    def start(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Start/launch the engine (no-op for engines without a persistent process)."""
        log(f"[{self.engine_name}] Engine ready (no persistent process required).")
        return {"success": True, "engine": self.engine_name, "message": f"{self.engine_name} is ready."}

    def stop(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Stop/close the engine (no-op for engines without a persistent process)."""
        log(f"[{self.engine_name}] Engine stopped.")
        return {"success": True, "engine": self.engine_name, "message": f"{self.engine_name} stopped."}

    def merge_skill_overrides(
        self, skill_key: str, overrides: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge catalog defaults and enforce the profile/backend binding.

        Structured backends with an atomic ``simulate_skill`` override must
        call this method before ``model``. Unknown direct-request keys remain
        supported when the caller supplies a complete manifest.
        """

        if not isinstance(overrides, dict):
            raise ValueError("simulation overrides must be a JSON object")
        merged: Dict[str, Any] = {}
        try:
            profile = load_skill_json(skill_key)
        except FileNotFoundError:
            profile = None
        if profile is not None:
            declared_engine = resolve_engine_for_skill(skill_key)
            declared_alternates = profile.get("engines")
            if declared_alternates is None:
                supported_engines = (declared_engine,)
            else:
                if (
                    not isinstance(declared_alternates, list)
                    or any(
                        not isinstance(name, str) or not name.strip()
                        for name in declared_alternates
                    )
                ):
                    raise ValueError(
                        f"Skill '{skill_key}' engines must be a non-empty string list."
                    )
                normalized_engines = tuple(
                    str(name).strip().lower() for name in declared_alternates
                )
                if (
                    not normalized_engines
                    or len(normalized_engines) != len(set(normalized_engines))
                    or declared_engine not in normalized_engines
                ):
                    raise ValueError(
                        f"Skill '{skill_key}' engines must be unique and include its primary engine."
                    )
                supported_engines = normalized_engines
            if self.engine_name not in supported_engines:
                raise ValueError(
                    f"Skill '{skill_key}' declares engine '{declared_engine}', "
                    f"not a reviewed '{self.engine_name}' alternate."
                )
            defaults = profile.get("defaults", {})
            if not isinstance(defaults, dict):
                raise ValueError(f"Skill '{skill_key}' defaults must be a JSON object.")
            immutable_defaults = profile.get("immutable_defaults", [])
            if (
                not isinstance(immutable_defaults, list)
                or any(
                    not isinstance(key, str) or not key.strip()
                    for key in immutable_defaults
                )
                or len(immutable_defaults) != len(set(immutable_defaults))
            ):
                raise ValueError(
                    f"Skill '{skill_key}' immutable_defaults must be a unique string list."
                )
            missing_immutable = [
                key for key in immutable_defaults if key not in defaults
            ]
            if missing_immutable:
                raise ValueError(
                    f"Skill '{skill_key}' immutable default is missing: "
                    + ", ".join(missing_immutable)
                )
            for key in immutable_defaults:
                if key in overrides and overrides[key] != defaults[key]:
                    raise ValueError(
                        f"Skill '{skill_key}' does not allow overriding catalog default '{key}'."
                    )
            merged.update(defaults)
        merged.update(overrides)
        return merged

    def simulate_skill(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Run the full 3-step pipeline: model → solve → report."""
        log(f"[{self.engine_name}] Starting simulation for {skill_key}...")

        # Callers may send only per-run overrides, while the Node orchestrator
        # already supplies defaults. Merge at this authoritative execution
        # boundary so every surface executes the same typed skill profile.
        merged_overrides = self.merge_skill_overrides(skill_key, overrides)

        model_result = self.model(skill_key, merged_overrides, log, phase)
        if not model_result.get("success"):
            return {
                **model_result,
                "success": False,
                "engine": self.engine_name,
                "stage": "model_failed",
                "solver_execution_verified": False,
                "result_semantics_verified": False,
                "outcome_contract": model_result.get("outcome_contract")
                or failure_outcome("model_failed"),
            }

        solve_result = self.solve(log, phase)
        if not solve_result.get("success"):
            return {
                **solve_result,
                "success": False,
                "engine": self.engine_name,
                "stage": "solve_failed",
                "model": model_result,
                "solver_execution_verified": False,
                "result_semantics_verified": False,
                "outcome_contract": solve_result.get("outcome_contract")
                or failure_outcome("solve_failed"),
            }

        report_result = self.report(log, phase)
        if not report_result.get("success"):
            return {
                **report_result,
                "success": False,
                "engine": self.engine_name,
                "stage": "report_failed",
                "model": model_result,
                "simulation": solve_result,
                "solver_execution_verified": solve_result.get(
                    "solver_execution_verified"
                )
                is True,
                "result_semantics_verified": False,
                "outcome_contract": report_result.get("outcome_contract")
                or failure_outcome("report_failed"),
            }

        execution_mode = str(
            solve_result.get("execution_mode")
            or solve_result.get("mode")
            or model_result.get("execution_mode")
            or model_result.get("mode")
            or ""
        ).strip().lower()
        estimate_only = execution_mode in {
            "analytical",
            "analytical_estimate",
            "analytical_tlm",
            "mock",
            "surrogate",
            "synthetic",
        }
        solver_execution_verified = (
            solve_result.get("solver_execution_verified") is True
            and not estimate_only
        )
        result_semantics_verified = (
            report_result.get("result_semantics_verified") is True
            and not estimate_only
        )
        scientific_success = (
            solver_execution_verified and result_semantics_verified
        )

        blockers: List[str] = []
        if estimate_only:
            blockers.append("analytical_or_surrogate_result_is_not_a_native_solver_run")
        if not solver_execution_verified:
            blockers.append("solver_execution_not_verified")
        if not result_semantics_verified:
            blockers.append("result_semantics_not_verified")

        if scientific_success:
            outcome_contract = scientific_success_outcome()
            message = (
                f"[{self.engine_name}] Verified solver execution and result semantics "
                "completed successfully."
            )
            stage = "scientific_success"
        else:
            evidence_scope = (
                "analytical_or_surrogate_estimate_only"
                if estimate_only
                else "backend_pipeline_without_scientific_verification"
            )
            outcome_contract = evidence_only_outcome(evidence_scope)
            message = (
                f"[{self.engine_name}] Pipeline completed, but only non-scientific "
                "evidence was retained; no verified solver result is claimed."
            )
            stage = "evidence_retained"

        return {
            **report_result,
            "success": scientific_success,
            "engine": self.engine_name,
            "stage": stage,
            "execution_mode": execution_mode or "unspecified",
            "model": model_result,
            "simulation": solve_result,
            "report": report_result,
            "solver_execution_verified": solver_execution_verified,
            "result_semantics_verified": result_semantics_verified,
            "scientific_claim_blockers": blockers,
            "outcome_contract": outcome_contract,
            "message": message,
        }


class LlmHfssPromptBackend(EngineBackend):
    """Prompt-only backend for LLM-generated HFSS/PyAEDT setup scripts.

    This backend does not execute generated code. It packages the constrained
    system prompt from a Python skill module so higher-level MetaClaw workflows
    can hand it to the internal LLM code-generation step.
    """

    engine_name = "llm_hfss"

    def __init__(self) -> None:
        self._last_result: Optional[Dict[str, Any]] = None

    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        if phase:
            phase("Generating Prompt", f"Loading LLM-to-HFSS prompt skill '{skill_key}'.", 0.3)

        skill = load_skill_json(skill_key)
        module = load_prompt_skill_module(skill_key)
        if not hasattr(module, "build_prompt_bundle"):
            raise RuntimeError(
                f"Prompt module for skill '{skill_key}' must define build_prompt_bundle(overrides)."
            )

        defaults = skill.get("defaults", {})
        merged_overrides = dict(defaults if isinstance(defaults, dict) else {})
        merged_overrides.update({k: v for k, v in dict(overrides or {}).items() if v not in (None, "")})

        bundle = module.build_prompt_bundle(merged_overrides)
        system_prompt = str(bundle.get("system_prompt") or "")
        user_prompt = str(bundle.get("user_prompt") or "")
        if not system_prompt.strip():
            raise RuntimeError(f"Prompt skill '{skill_key}' produced an empty system prompt.")

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        prompt_file = REPORTS_DIR / f"{skill_key}_hfss_prompt_{int(time.time())}.txt"
        prompt_file.write_text(
            "SYSTEM PROMPT\n"
            "=============\n"
            f"{system_prompt}\n\n"
            "USER PROMPT\n"
            "===========\n"
            f"{user_prompt}\n",
            encoding="utf-8",
        )

        result: Dict[str, Any] = {
            "success": True,
            "engine": self.engine_name,
            "skill_key": skill_key,
            "label": str(skill.get("label") or bundle.get("label") or skill_key),
            "target": str(bundle.get("target") or "hfss_pyaedt"),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "parameters": bundle.get("parameters", merged_overrides),
            "prompt_file": str(prompt_file),
            "message": f"Generated LLM-to-HFSS prompt for {skill_key}.",
        }
        self._last_result = result
        log(f"[llm_hfss] Generated prompt for {skill_key}.")
        log(f"[llm_hfss] Prompt file: {prompt_file}")
        if phase:
            phase("Prompt Ready", "LLM-to-HFSS prompt generated.", 1.0)
        return result

    def solve(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        if phase:
            phase("Skipped Solve", "Prompt backend does not execute generated PyAEDT code.", 1.0)
        log("[llm_hfss] Solve skipped; this backend only generates the constrained PyAEDT prompt.")
        return {"success": True, "engine": self.engine_name, "skipped": True}

    def report(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        if phase:
            phase("Prompt Report", "Returning generated prompt metadata.", 1.0)
        return {
            "success": True,
            "engine": self.engine_name,
            "skipped": True,
            "prompt_file": self._last_result.get("prompt_file") if self._last_result else None,
        }

    def simulate_skill(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        result = self.model(
            skill_key, self.merge_skill_overrides(skill_key, overrides), log, phase
        )
        return {
            **result,
            "simulation": {"success": True, "skipped": True},
            "reports_generated": False,
            "stage": "prompt_generated",
            "execution_mode": "prompt_only",
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "outcome_contract": preparation_outcome("prompt_generated"),
            "message": f"Generated LLM-to-HFSS prompt for {skill_key}; no HFSS solve was run.",
        }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
ENGINE_REGISTRY: Dict[str, EngineBackend] = {}
_ENGINE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def register_engine(backend: EngineBackend) -> None:
    """Add one canonical, uniquely named backend to the process registry.

    Registration happens during application bootstrap. Silently replacing a
    previously registered backend would make import order an execution-policy
    decision, so malformed names and duplicate registrations fail closed.
    """

    if not isinstance(backend, EngineBackend):
        raise TypeError("simulation engine backend must implement EngineBackend")
    name = backend.engine_name
    if not isinstance(name, str) or not _ENGINE_NAME_RE.fullmatch(name):
        raise ValueError(
            "simulation engine name must be a canonical lowercase identifier"
        )
    if name not in REGISTERED_ENGINE_IDS:
        raise ValueError(f"simulation engine name is not registered: {name}")
    if name in ENGINE_REGISTRY:
        raise RuntimeError(f"Simulation engine '{name}' is already registered")
    ENGINE_REGISTRY[name] = backend
    logger.info("Registered simulation engine: %s", name)


def get_engine(name: str) -> EngineBackend:
    """Look up a registered engine by name."""
    if name not in ENGINE_REGISTRY:
        available = ", ".join(sorted(ENGINE_REGISTRY.keys())) or "(none)"
        raise RuntimeError(
            f"Unknown simulation engine '{name}'. Available engines: {available}"
        )
    return ENGINE_REGISTRY[name]


def list_engines() -> List[str]:
    """Return names of all registered engines."""
    return sorted(ENGINE_REGISTRY.keys())


def recommend_engine_strategy(
    skill_key: str, overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Return efficiency-aware engine allocation for a task.

    Uses the cost model B* >= (H - V) / (eta * C) to recommend which
    engines to use, in what order, and how many queries to budget.
    """
    from simulation.efficiency_advisor import recommend

    return recommend(skill_key, overrides or {}, list_engines())
