#!/usr/bin/env python
"""Plan overlay lifecycle actions and audit the exclusive source owner.

This module is deliberately inert: it does not import GUI modules, inspect the
process table, contact a server, or launch/terminate a process.  It makes the
preconditions for those effects explicit for the TypeScript owner and provides
a bounded static audit for duplicate helper consumers.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import runpy
from types import SimpleNamespace
from functools import lru_cache
import os
from pathlib import Path, PurePosixPath
import stat
from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import Any

@lru_cache(maxsize=1)
def _yaml_codec():
    # Fixed packaged source, never a document-provided import or path.
    source = Path(__file__).resolve().parents[1] / 'metaclaw_core' / 'yaml_io.py'
    return SimpleNamespace(**runpy.run_path(str(source)))



SNAPSHOT_SCHEMA = "metaclaw.overlay-owner-snapshot/2.0"
PLAN_SCHEMA = "metaclaw.overlay-lifecycle-plan/2.0"
SCENARIO_SCHEMA = "metaclaw.overlay-lifecycle-scenario/2.0"
TRANSCRIPT_SCHEMA = "metaclaw.overlay-lifecycle-transcript/2.0"
AUDIT_SCHEMA = "metaclaw.overlay-ownership-audit/2.0"
ERROR_SCHEMA = "metaclaw.overlay-lifecycle-error/2.0"

EXCLUSIVE_OWNER = "typescript_control_plane"
ACTIONS = ("start", "status", "stop")
CALLERS = (EXCLUSIVE_OWNER, "compatibility_helper", "external")
OWNER_STATES = ("active", "inactive")
CAPABILITY_STATES = ("present", "absent")
HELPER_STATES = ("available", "unavailable")
PREFLIGHT_STATES = ("ready", "blocked")
CHILD_STATES = (
    "absent",
    "owned_running",
    "owned_stopping",
    "owned_exited",
    "unowned_running",
)

SNAPSHOT_KEYS = frozenset(
    {
        "schema",
        "caller",
        "owner_state",
        "capability_state",
        "helper_state",
        "preflight_state",
        "child_state",
    }
)

OWNER_PATH = "src/commands/metaclaw.ts"
CAPABILITY_BOUNDARY_PATH = "src/overlay/overlay-server.ts"
HELPER_PATH = "python/overlay/start_overlay.py"
PACKAGING_PATH = "scripts/python-runtime-files.js"

EXPECTED_CONSUMERS = {
    OWNER_PATH: "exclusive_process_owner",
    PACKAGING_PATH: "packaging_manifest",
}
HELPER_FILENAMES = ("metaclaw_tray.ps1", "start_overlay.py")
OWNER_MARKERS = (
    "The Node process exclusively owns the overlay helper.",
    "let overlayProc: ChildProcess | null = null;",
    "const startOwnedOverlay",
    "const stopOwnedOverlay",
    "const owned = overlayProc;",
    "terminateOwnedChild(",
    "spawnOverlayProcess(",
    "detached: false",
    "shell: false",
)
CAPABILITY_BOUNDARY_MARKERS = (
    'const OVERLAY_TOKEN_ENV = "METACLAW_OVERLAY_TOKEN";',
    'const OVERLAY_WINDOW_TOKEN_ENV = "METACLAW_OVERLAY_WINDOW_TOKEN";',
    "buildHelperEnvironment(",
    "buildFlaskWindowEnvironment()",
    "this.windowCommandHandler",
    'url === "/overlay/window"',
    "Overlay window process owner is not ready",
)
LAUNCH_MARKERS = (
    "spawn(",
    "spawnSync(",
    "execFile(",
    "execFileSync(",
    "Start-Process",
    "subprocess.",
    "Popen(",
)

SCAN_ROOTS = ("scripts", "src")
SOURCE_SUFFIXES = frozenset(
    {".cjs", ".js", ".json", ".mjs", ".ps1", ".py", ".ts", ".tsx"}
)
EXCLUDED_DIRECTORY_NAMES = frozenset(
    {
        ".git",
        ".pytest_cache",
        "__pycache__",
        "dist",
        "node_modules",
        "output",
        "tmp",
    }
)
EXCLUDED_PREFIXES = (
    "scripts/tests/",
    "src/__tests__/",
    "src/generated/",
)
EXCLUDED_FILES = frozenset({"src/installer/python-assets.ts"})

MAX_SCAN_FILES = 4_096
MAX_SOURCE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_SOURCE_BYTES = 64 * 1024 * 1024
MAX_SNAPSHOT_BYTES = 32 * 1024
MAX_SCENARIO_BYTES = 256 * 1024
MAX_SCENARIO_STEPS = 256

SCENARIO_KEYS = frozenset({"schema", "initial_snapshot", "steps"})
SCENARIO_STEP_TYPES = (
    "action",
    "readiness_observation",
    "owner_observation",
    "child_exit",
)
RETAINED_CHILD_SOURCE = "retained_owned_child_handle"

CLAIM_LIMITS = (
    "This is a no-launch plan or static source audit, not runtime lifecycle evidence.",
    "It does not inspect processes, contact a server, create a GUI, or prove cleanup.",
    "It never authorizes adopting or terminating a process without an owned handle.",
)


class LifecycleExitCode(IntEnum):
    """Stable command exit codes."""

    SAFE = 0
    DENIED = 20
    INVALID_INPUT = 21
    AUDIT_FAILED = 22


class LifecycleContractError(ValueError):
    """Raised when lifecycle input cannot be admitted safely."""


def render_yaml(value: Mapping[str, Any]) -> str:
    """Render stable, UTF-8 YAML for automation."""

    return _yaml_codec().dumps(value, sort_keys=True)


render_json = render_yaml  # Legacy import name; current output is YAML.

def _closed_value(name: str, value: object, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        rendered = ", ".join(choices)
        raise LifecycleContractError(f"{name} must be exactly one of: {rendered}")
    return value


def validate_snapshot(snapshot: Mapping[str, object]) -> dict[str, str]:
    """Validate and normalize an exact-key owner snapshot."""

    if not isinstance(snapshot, Mapping):
        raise LifecycleContractError("snapshot must be a YAML object")
    supplied_keys = set(snapshot)
    if any(not isinstance(key, str) for key in supplied_keys):
        raise LifecycleContractError("snapshot keys must be strings")
    if supplied_keys != SNAPSHOT_KEYS:
        missing = sorted(SNAPSHOT_KEYS - supplied_keys)
        extra = sorted(supplied_keys - SNAPSHOT_KEYS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys: {', '.join(missing)}")
        if extra:
            parts.append(f"unexpected keys: {', '.join(extra)}")
        raise LifecycleContractError("snapshot keys are not exact (" + "; ".join(parts) + ")")

    if snapshot["schema"] != SNAPSHOT_SCHEMA:
        raise LifecycleContractError(f"schema must equal {SNAPSHOT_SCHEMA}")

    return {
        "schema": SNAPSHOT_SCHEMA,
        "caller": _closed_value("caller", snapshot["caller"], CALLERS),
        "owner_state": _closed_value(
            "owner_state", snapshot["owner_state"], OWNER_STATES
        ),
        "capability_state": _closed_value(
            "capability_state", snapshot["capability_state"], CAPABILITY_STATES
        ),
        "helper_state": _closed_value(
            "helper_state", snapshot["helper_state"], HELPER_STATES
        ),
        "preflight_state": _closed_value(
            "preflight_state", snapshot["preflight_state"], PREFLIGHT_STATES
        ),
        "child_state": _closed_value(
            "child_state", snapshot["child_state"], CHILD_STATES
        ),
    }


def _precondition(
    identifier: str,
    *,
    required: str,
    observed: str,
    applicable: bool = True,
) -> dict[str, str]:
    return {
        "id": identifier,
        "required": required,
        "observed": observed,
        "status": (
            "not_applicable"
            if not applicable
            else ("pass" if observed == required else "fail")
        ),
    }


def _plan_result(
    *,
    action: str,
    snapshot: Mapping[str, str],
    decision: str,
    operation: str,
    reason_code: str,
    reason: str,
    projected_child_state: str,
    preconditions: list[dict[str, str]],
) -> dict[str, Any]:
    return {
        "schema": PLAN_SCHEMA,
        "action": action,
        "decision": decision,
        "operation": operation,
        "reason_code": reason_code,
        "reason": reason,
        "snapshot": dict(snapshot),
        "projected_child_state": projected_child_state,
        "preconditions": preconditions,
        "mutation_performed": False,
        "claim_limits": list(CLAIM_LIMITS),
    }


def plan_lifecycle(action: str, snapshot: Mapping[str, object]) -> dict[str, Any]:
    """Return a deterministic no-effect plan for one lifecycle action.

    An allowed effect is still only a plan.  A runtime executor must retain the
    exact child handle before exposing control and must never replace it with a
    PID lookup or process-name search.
    """

    normalized_action = _closed_value("action", action, ACTIONS)
    state = validate_snapshot(snapshot)
    child_state = state["child_state"]

    if normalized_action == "status":
        checks = [
            _precondition(
                "operation.read-only",
                required="status",
                observed="status",
            ),
            _precondition(
                "caller.exclusive-owner",
                required=EXCLUSIVE_OWNER,
                observed=state["caller"],
                applicable=False,
            ),
        ]
        return _plan_result(
            action=normalized_action,
            snapshot=state,
            decision="allow",
            operation="report_snapshot_only",
            reason_code="status_read_only",
            reason="Status may report the validated snapshot without changing process state.",
            projected_child_state=child_state,
            preconditions=checks,
        )

    checks = [
        _precondition(
            "caller.exclusive-owner",
            required=EXCLUSIVE_OWNER,
            observed=state["caller"],
        ),
        _precondition(
            "owner.active",
            required="active",
            observed=state["owner_state"],
        ),
        _precondition(
            "owner-capability.present",
            required="present",
            observed=state["capability_state"],
        ),
    ]
    failed_authorization = next(
        (check for check in checks if check["status"] == "fail"), None
    )
    if failed_authorization is not None:
        reason_codes = {
            "caller.exclusive-owner": "caller_not_exclusive_owner",
            "owner.active": "owner_not_active",
            "owner-capability.present": "owner_capability_absent",
        }
        return _plan_result(
            action=normalized_action,
            snapshot=state,
            decision="deny",
            operation="none",
            reason_code=reason_codes[failed_authorization["id"]],
            reason="Only the active TypeScript owner with its private capability may mutate lifecycle state.",
            projected_child_state=child_state,
            preconditions=checks,
        )

    if child_state == "unowned_running":
        checks.append(
            _precondition(
                "child.owned-handle",
                required="owned",
                observed="unowned",
            )
        )
        return _plan_result(
            action=normalized_action,
            snapshot=state,
            decision="deny",
            operation="none",
            reason_code="unowned_process_refused",
            reason="An unowned process may not be adopted, replaced, or terminated by PID or name.",
            projected_child_state=child_state,
            preconditions=checks,
        )

    if normalized_action == "start":
        if child_state == "owned_running":
            checks.append(
                _precondition(
                    "child.startable",
                    required="owned_running",
                    observed="owned_running",
                )
            )
            return _plan_result(
                action=normalized_action,
                snapshot=state,
                decision="allow",
                operation="none",
                reason_code="already_running",
                reason="The owned child is already running; duplicate launch is a safe no-op.",
                projected_child_state=child_state,
                preconditions=checks,
            )
        if child_state == "owned_stopping":
            checks.append(
                _precondition(
                    "child.startable",
                    required="absent_or_exited",
                    observed="owned_stopping",
                )
            )
            return _plan_result(
                action=normalized_action,
                snapshot=state,
                decision="deny",
                operation="none",
                reason_code="owned_child_still_stopping",
                reason="Wait for the owned child exit event before another launch.",
                projected_child_state=child_state,
                preconditions=checks,
            )

        checks.extend(
            [
                _precondition(
                    "helper.available",
                    required="available",
                    observed=state["helper_state"],
                ),
                _precondition(
                    "preflight.ready",
                    required="ready",
                    observed=state["preflight_state"],
                ),
            ]
        )
        failed_start = next(
            (check for check in checks if check["status"] == "fail"), None
        )
        if failed_start is not None:
            code = (
                "helper_unavailable"
                if failed_start["id"] == "helper.available"
                else "preflight_not_ready"
            )
            return _plan_result(
                action=normalized_action,
                snapshot=state,
                decision="deny",
                operation="none",
                reason_code=code,
                reason="A fresh launch requires both the reviewed helper and a passing structural preflight.",
                projected_child_state=child_state,
                preconditions=checks,
            )
        return _plan_result(
            action=normalized_action,
            snapshot=state,
            decision="allow",
            operation="spawn_and_record_exact_child_handle",
            reason_code="fresh_owned_start",
            reason="The owner may spawn once and must record the exact child handle before exposing control.",
            projected_child_state="owned_running",
            preconditions=checks,
        )

    if child_state == "owned_running":
        checks.append(
            _precondition(
                "child.owned-handle",
                required="owned_running",
                observed="owned_running",
            )
        )
        return _plan_result(
            action=normalized_action,
            snapshot=state,
            decision="allow",
            operation="signal_exact_owned_child_handle",
            reason_code="owned_stop",
            reason="The owner may signal only the exact retained child handle.",
            projected_child_state="owned_stopping",
            preconditions=checks,
        )

    checks.append(
        _precondition(
            "child.stop-state",
            required=child_state,
            observed=child_state,
        )
    )
    return _plan_result(
        action=normalized_action,
        snapshot=state,
        decision="allow",
        operation="none",
        reason_code=(
            "already_stopping" if child_state == "owned_stopping" else "already_stopped"
        ),
        reason=(
            "The owned child is already stopping; retain the handle until its exit event."
            if child_state == "owned_stopping"
            else "No running owned child requires a termination signal."
        ),
        projected_child_state=child_state,
        preconditions=checks,
    )


def _validate_exact_keys(
    value: Mapping[str, object], expected: frozenset[str], *, label: str
) -> None:
    supplied = set(value)
    if any(not isinstance(key, str) for key in supplied):
        raise LifecycleContractError(f"{label} keys must be strings")
    if supplied == expected:
        return
    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected)
    parts: list[str] = []
    if missing:
        parts.append(f"missing keys: {', '.join(missing)}")
    if extra:
        parts.append(f"unexpected keys: {', '.join(extra)}")
    raise LifecycleContractError(
        f"{label} keys are not exact (" + "; ".join(parts) + ")"
    )


def validate_scenario(scenario: Mapping[str, object]) -> dict[str, object]:
    """Validate a closed, bounded no-effect lifecycle scenario."""

    if not isinstance(scenario, Mapping):
        raise LifecycleContractError("scenario must be a YAML object")
    _validate_exact_keys(scenario, SCENARIO_KEYS, label="scenario")
    if scenario["schema"] != SCENARIO_SCHEMA:
        raise LifecycleContractError(f"scenario schema must equal {SCENARIO_SCHEMA}")

    initial = scenario["initial_snapshot"]
    if not isinstance(initial, Mapping):
        raise LifecycleContractError("initial_snapshot must be a YAML object")
    normalized_initial = validate_snapshot(initial)

    raw_steps = scenario["steps"]
    if not isinstance(raw_steps, list):
        raise LifecycleContractError("steps must be a YAML array")
    if not raw_steps:
        raise LifecycleContractError("steps must contain at least one step")
    if len(raw_steps) > MAX_SCENARIO_STEPS:
        raise LifecycleContractError(
            f"steps exceeds the limit of {MAX_SCENARIO_STEPS}"
        )

    normalized_steps: list[dict[str, str]] = []
    expected_by_type = {
        "action": frozenset({"type", "action"}),
        "readiness_observation": frozenset(
            {"type", "helper_state", "preflight_state"}
        ),
        "owner_observation": frozenset(
            {"type", "owner_state", "capability_state"}
        ),
        "child_exit": frozenset({"type", "source"}),
    }
    for index, raw_step in enumerate(raw_steps):
        label = f"steps[{index}]"
        if not isinstance(raw_step, Mapping):
            raise LifecycleContractError(f"{label} must be a YAML object")
        step_type = _closed_value(
            f"{label}.type", raw_step.get("type"), SCENARIO_STEP_TYPES
        )
        _validate_exact_keys(raw_step, expected_by_type[step_type], label=label)
        if step_type == "action":
            normalized_steps.append(
                {
                    "type": step_type,
                    "action": _closed_value(
                        f"{label}.action", raw_step["action"], ACTIONS
                    ),
                }
            )
        elif step_type == "readiness_observation":
            normalized_steps.append(
                {
                    "type": step_type,
                    "helper_state": _closed_value(
                        f"{label}.helper_state",
                        raw_step["helper_state"],
                        HELPER_STATES,
                    ),
                    "preflight_state": _closed_value(
                        f"{label}.preflight_state",
                        raw_step["preflight_state"],
                        PREFLIGHT_STATES,
                    ),
                }
            )
        elif step_type == "owner_observation":
            normalized_steps.append(
                {
                    "type": step_type,
                    "owner_state": _closed_value(
                        f"{label}.owner_state",
                        raw_step["owner_state"],
                        OWNER_STATES,
                    ),
                    "capability_state": _closed_value(
                        f"{label}.capability_state",
                        raw_step["capability_state"],
                        CAPABILITY_STATES,
                    ),
                }
            )
        else:
            source = raw_step["source"]
            if source != RETAINED_CHILD_SOURCE:
                raise LifecycleContractError(
                    f"{label}.source must equal {RETAINED_CHILD_SOURCE}"
                )
            normalized_steps.append({"type": step_type, "source": source})

    return {
        "schema": SCENARIO_SCHEMA,
        "initial_snapshot": normalized_initial,
        "steps": normalized_steps,
    }


def _scenario_step_result(
    *,
    index: int,
    step: Mapping[str, str],
    before: Mapping[str, str],
    after: Mapping[str, str],
    decision: str,
    operation: str,
    reason_code: str,
) -> dict[str, object]:
    return {
        "index": index,
        "type": step["type"],
        "input": dict(step),
        "decision": decision,
        "operation": operation,
        "reason_code": reason_code,
        "before": dict(before),
        "after": dict(after),
        "simulation_state_changed": dict(before) != dict(after),
        "external_mutation_performed": False,
    }


def run_lifecycle_scenario(scenario: Mapping[str, object]) -> dict[str, object]:
    """Replay lifecycle interactions against simulated state only.

    Allowed action plans advance only the in-memory snapshot. Readiness and
    owner steps are caller-supplied observations, and child exit is admitted
    only when attributed to the exact retained owned-child handle. No process,
    network, GUI, or operating-system probe is performed.
    """

    normalized = validate_scenario(scenario)
    initial_snapshot = dict(normalized["initial_snapshot"])
    state = dict(initial_snapshot)
    results: list[dict[str, object]] = []
    denied_steps = 0

    for index, step_object in enumerate(normalized["steps"]):
        step = dict(step_object)
        before = dict(state)
        step_type = step["type"]

        if step_type == "action":
            plan = plan_lifecycle(step["action"], state)
            decision = str(plan["decision"])
            operation = str(plan["operation"])
            reason_code = str(plan["reason_code"])
            if decision == "allow":
                state["child_state"] = str(plan["projected_child_state"])
        elif step_type == "readiness_observation":
            decision = "allow"
            operation = "update_simulated_readiness"
            reason_code = "readiness_observation_applied"
            state["helper_state"] = step["helper_state"]
            state["preflight_state"] = step["preflight_state"]
        elif step_type == "owner_observation":
            decision = "allow"
            operation = "update_simulated_owner"
            reason_code = "owner_observation_applied"
            state["owner_state"] = step["owner_state"]
            state["capability_state"] = step["capability_state"]
        else:
            child_state = state["child_state"]
            if child_state in {"owned_running", "owned_stopping"}:
                decision = "allow"
                operation = "record_simulated_owned_child_exit"
                reason_code = "owned_child_exit_observed"
                state["child_state"] = "owned_exited"
            elif child_state == "unowned_running":
                decision = "deny"
                operation = "none"
                reason_code = "unowned_process_event_refused"
            else:
                decision = "deny"
                operation = "none"
                reason_code = "no_owned_child_to_exit"

        if decision == "deny":
            denied_steps += 1
        results.append(
            _scenario_step_result(
                index=index,
                step=step,
                before=before,
                after=state,
                decision=decision,
                operation=operation,
                reason_code=reason_code,
            )
        )

    return {
        "schema": TRANSCRIPT_SCHEMA,
        "scenario_schema": SCENARIO_SCHEMA,
        "status": "completed" if denied_steps == 0 else "completed-with-denials",
        "initial_snapshot": initial_snapshot,
        "final_snapshot": state,
        "step_count": len(results),
        "denied_step_count": denied_steps,
        "steps": results,
        "simulation_state_changed": initial_snapshot != state,
        "external_mutation_performed": False,
        "claim_limits": list(CLAIM_LIMITS),
    }


def _is_reparse_point(path: Path) -> bool:
    try:
        attributes = path.lstat().st_file_attributes
    except AttributeError:
        attributes = 0
    return path.is_symlink() or bool(
        attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _repository_root(root: Path) -> Path:
    try:
        resolved = root.resolve(strict=True)
    except OSError as exc:
        raise LifecycleContractError("repository root does not exist") from exc
    if not resolved.is_dir():
        raise LifecycleContractError("repository root must be a directory")
    return resolved


def _candidate_path(
    root: Path, relative_path: str, *, expected_kind: str = "file"
) -> Path:
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts:
        raise LifecycleContractError("repository-relative source path is invalid")
    candidate = root.joinpath(*pure.parts)
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise LifecycleContractError(f"source is missing or escapes the root: {relative_path}") from exc
    if _is_reparse_point(candidate):
        raise LifecycleContractError(f"source may not be a link or reparse point: {relative_path}")
    if expected_kind == "file" and not resolved.is_file():
        raise LifecycleContractError(f"source is not a regular file: {relative_path}")
    if expected_kind == "directory" and not resolved.is_dir():
        raise LifecycleContractError(f"source is not a directory: {relative_path}")
    return resolved


def _read_source(root: Path, relative_path: str) -> tuple[str, dict[str, object]]:
    source_path = _candidate_path(root, relative_path)
    size = source_path.stat().st_size
    if size > MAX_SOURCE_BYTES:
        raise LifecycleContractError(f"source exceeds the per-file byte limit: {relative_path}")
    data = source_path.read_bytes()
    if len(data) != size:
        raise LifecycleContractError(f"source changed while it was read: {relative_path}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LifecycleContractError(f"source is not strict UTF-8: {relative_path}") from exc
    return text, {
        "path": relative_path,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _is_excluded(relative_path: str) -> bool:
    return relative_path in EXCLUDED_FILES or any(
        relative_path.startswith(prefix) for prefix in EXCLUDED_PREFIXES
    )


def _scan_source_consumers(
    root: Path,
) -> tuple[list[dict[str, object]], list[str], int, int]:
    consumers: list[dict[str, object]] = []
    issues: list[str] = []
    scanned_files = 0
    scanned_bytes = 0

    for scan_root_name in SCAN_ROOTS:
        try:
            scan_root = _candidate_path(
                root, scan_root_name, expected_kind="directory"
            )
        except LifecycleContractError as exc:
            issues.append(str(exc))
            continue
        if not scan_root.is_dir():
            issues.append(f"scan root is not a directory: {scan_root_name}")
            continue

        for directory, directory_names, file_names in os.walk(
            scan_root, topdown=True, followlinks=False
        ):
            directory_path = Path(directory)
            retained_directories: list[str] = []
            for name in sorted(directory_names):
                child = directory_path / name
                relative = child.relative_to(root).as_posix() + "/"
                if name in EXCLUDED_DIRECTORY_NAMES or _is_excluded(relative):
                    continue
                if _is_reparse_point(child):
                    issues.append(f"scan refused linked directory: {relative.rstrip('/')}")
                    continue
                retained_directories.append(name)
            directory_names[:] = retained_directories

            for file_name in sorted(file_names):
                candidate = directory_path / file_name
                relative = candidate.relative_to(root).as_posix()
                if _is_excluded(relative) or candidate.suffix.lower() not in SOURCE_SUFFIXES:
                    continue
                scanned_files += 1
                if scanned_files > MAX_SCAN_FILES:
                    issues.append(f"scan exceeded {MAX_SCAN_FILES} source files")
                    return consumers, issues, scanned_files, scanned_bytes
                if _is_reparse_point(candidate):
                    issues.append(f"scan refused linked source: {relative}")
                    continue
                try:
                    size = candidate.stat().st_size
                except OSError:
                    issues.append(f"scan could not stat source: {relative}")
                    continue
                if size > MAX_SOURCE_BYTES:
                    issues.append(f"scan source exceeds per-file limit: {relative}")
                    continue
                scanned_bytes += size
                if scanned_bytes > MAX_TOTAL_SOURCE_BYTES:
                    issues.append(
                        f"scan exceeded {MAX_TOTAL_SOURCE_BYTES} total source bytes"
                    )
                    return consumers, issues, scanned_files, scanned_bytes
                try:
                    data = candidate.read_bytes()
                except OSError:
                    issues.append(f"scan could not read source: {relative}")
                    continue
                if len(data) != size:
                    issues.append(f"scan source changed while read: {relative}")
                    continue
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    issues.append(f"scan source is not strict UTF-8: {relative}")
                    continue
                matched_helpers = sorted(
                    name for name in HELPER_FILENAMES if name in text
                )
                if not matched_helpers:
                    continue
                consumers.append(
                    {
                        "path": relative,
                        "role": EXPECTED_CONSUMERS.get(relative, "unexpected"),
                        "helpers": matched_helpers,
                        "launch_api_present": any(marker in text for marker in LAUNCH_MARKERS),
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )

    consumers.sort(key=lambda item: str(item["path"]))
    issues.sort()
    return consumers, issues, scanned_files, scanned_bytes


def _helper_forbidden_apis(source: str) -> list[str]:
    try:
        tree = ast.parse(source, filename=HELPER_PATH)
    except SyntaxError as exc:
        return [f"syntax-error:{exc.lineno or 0}"]

    forbidden: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in {"multiprocessing", "subprocess"}:
                    forbidden.add(f"import:{alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in {"multiprocessing", "subprocess"}:
                forbidden.add(f"import:{node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                if node.func.attr == "system" or node.func.attr == "startfile" or node.func.attr.startswith("spawn"):
                    forbidden.add(f"call:os.{node.func.attr}")
    return sorted(forbidden)


def _check(identifier: str, passed: bool, detail: str) -> dict[str, str]:
    return {
        "id": identifier,
        "status": "pass" if passed else "fail",
        "detail": detail,
    }


def audit_repository(root: Path | str) -> dict[str, Any]:
    """Audit bounded repository sources for one exclusive overlay owner."""

    repository_root = _repository_root(Path(root))
    anchors: list[dict[str, object]] = []
    anchor_sources: dict[str, str] = {}
    anchor_errors: dict[str, str] = {}
    for relative_path in (OWNER_PATH, CAPABILITY_BOUNDARY_PATH, HELPER_PATH, PACKAGING_PATH):
        try:
            source, record = _read_source(repository_root, relative_path)
        except LifecycleContractError as exc:
            anchor_errors[relative_path] = str(exc)
        else:
            anchor_sources[relative_path] = source
            anchors.append(record)
    anchors.sort(key=lambda item: str(item["path"]))

    consumers, scan_issues, scanned_files, scanned_bytes = _scan_source_consumers(
        repository_root
    )
    consumer_by_path = {str(item["path"]): item for item in consumers}
    unexpected_consumers = sorted(
        path for path in consumer_by_path if path not in EXPECTED_CONSUMERS
    )
    owner_candidates = sorted(
        str(item["path"])
        for item in consumers
        if bool(item["launch_api_present"])
    )

    owner_source = anchor_sources.get(OWNER_PATH, "")
    missing_owner_markers = sorted(
        marker for marker in OWNER_MARKERS if marker not in owner_source
    )
    boundary_source = anchor_sources.get(CAPABILITY_BOUNDARY_PATH, "")
    missing_boundary_markers = sorted(
        marker for marker in CAPABILITY_BOUNDARY_MARKERS if marker not in boundary_source
    )
    helper_source = anchor_sources.get(HELPER_PATH, "")
    helper_forbidden = _helper_forbidden_apis(helper_source) if helper_source else []
    packaging_source = anchor_sources.get(PACKAGING_PATH, "")
    packaging_launch_markers = sorted(
        marker for marker in LAUNCH_MARKERS if marker in packaging_source
    )
    missing_consumers = sorted(set(EXPECTED_CONSUMERS) - set(consumer_by_path))

    checks: list[dict[str, str]] = []
    for label, path in (
        ("owner", OWNER_PATH),
        ("capability-boundary", CAPABILITY_BOUNDARY_PATH),
        ("helper", HELPER_PATH),
        ("packaging", PACKAGING_PATH),
    ):
        checks.append(
            _check(
                f"anchor.{label}",
                path in anchor_sources,
                "read and SHA-256 bound"
                if path in anchor_sources
                else anchor_errors.get(path, "unreadable"),
            )
        )

    checks.extend(
        [
            _check(
                "owner.required-markers",
                not missing_owner_markers,
                "all reviewed ownership markers present"
                if not missing_owner_markers
                else "missing: " + ", ".join(missing_owner_markers),
            ),
            _check(
                "boundary.separate-capabilities",
                not missing_boundary_markers,
                "helper and window-control capabilities remain distinct"
                if not missing_boundary_markers
                else "missing: " + ", ".join(missing_boundary_markers),
            ),
            _check(
                "helper.no-child-process-api",
                bool(helper_source) and not helper_forbidden,
                "no child-process API found"
                if helper_source and not helper_forbidden
                else "found: " + ", ".join(helper_forbidden or ["helper unreadable"]),
            ),
            _check(
                "packaging.no-launch-api",
                bool(packaging_source) and not packaging_launch_markers,
                "packaging reference is inventory-only"
                if packaging_source and not packaging_launch_markers
                else "found: " + ", ".join(packaging_launch_markers or ["packaging unreadable"]),
            ),
            _check(
                "consumers.expected-present",
                not missing_consumers,
                "all reviewed consumers present"
                if not missing_consumers
                else "missing: " + ", ".join(missing_consumers),
            ),
            _check(
                "consumers.no-unexpected-paths",
                not unexpected_consumers,
                "no unreviewed helper consumers found"
                if not unexpected_consumers
                else "unexpected: " + ", ".join(unexpected_consumers),
            ),
            _check(
                "owner.exclusive-launch-path",
                owner_candidates == [OWNER_PATH],
                "one launch-capable consumer: " + OWNER_PATH
                if owner_candidates == [OWNER_PATH]
                else "launch-capable consumers: " + (", ".join(owner_candidates) or "none"),
            ),
            _check(
                "scan.bounded-and-complete",
                not scan_issues,
                f"scanned {scanned_files} files / {scanned_bytes} bytes"
                if not scan_issues
                else "; ".join(scan_issues),
            ),
        ]
    )

    valid = all(check["status"] == "pass" for check in checks)
    return {
        "schema": AUDIT_SCHEMA,
        "status": "passed" if valid else "failed",
        "valid": valid,
        "exclusive_owner": OWNER_PATH,
        "exclusive_owner_count": len(owner_candidates),
        "owner_candidates": owner_candidates,
        "consumers": consumers,
        "unexpected_consumers": unexpected_consumers,
        "anchors": anchors,
        "checks": checks,
        "bounds": {
            "scan_roots": list(SCAN_ROOTS),
            "max_files": MAX_SCAN_FILES,
            "max_source_bytes": MAX_SOURCE_BYTES,
            "max_total_source_bytes": MAX_TOTAL_SOURCE_BYTES,
            "scanned_files": scanned_files,
            "scanned_bytes": scanned_bytes,
        },
        "mutation_performed": False,
        "claim_limits": list(CLAIM_LIMITS),
    }


def _load_yaml_document(
    path: Path, *, label: str, max_bytes: int
) -> dict[str, object]:
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise LifecycleContractError("Current lifecycle input requires a YAML path; original inputs remain read-only")
    try:
        is_link = _is_reparse_point(path)
    except OSError as exc:
        raise LifecycleContractError(
            f"{label} is not a readable regular file"
        ) from exc
    if is_link:
        raise LifecycleContractError(f"{label} may not be a link or reparse point")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise LifecycleContractError(
            f"{label} is not a readable regular file"
        ) from exc
    if not path.is_file():
        raise LifecycleContractError(f"{label} is not a readable regular file")
    if size > max_bytes:
        raise LifecycleContractError(f"{label} exceeds {max_bytes} bytes")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise LifecycleContractError(f"{label} could not be read") from exc
    if len(data) != size:
        raise LifecycleContractError(f"{label} changed while it was read")
    try:
        value = _yaml_codec().loads(data, max_bytes=max_bytes)
    except (UnicodeDecodeError, ValueError) as exc:
        raise LifecycleContractError(f"{label} must be strict UTF-8 YAML") from exc
    if not isinstance(value, dict):
        raise LifecycleContractError(f"{label} must be a YAML object")
    return value


def _load_snapshot(path: Path) -> dict[str, object]:
    return _load_yaml_document(
        path, label="snapshot", max_bytes=MAX_SNAPSHOT_BYTES
    )


def _load_scenario(path: Path) -> dict[str, object]:
    return _load_yaml_document(
        path, label="scenario", max_bytes=MAX_SCENARIO_BYTES
    )


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit", help="audit static source ownership without importing or launching it"
    )
    audit_parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root (defaults to the root containing this module)",
    )

    plan_parser = subparsers.add_parser(
        "plan", help="evaluate one no-effect lifecycle transition"
    )
    plan_parser.add_argument("--action", required=True, choices=ACTIONS)
    plan_parser.add_argument("--snapshot", required=True, type=Path)

    replay_parser = subparsers.add_parser(
        "replay", help="replay a bounded lifecycle scenario without external effects"
    )
    replay_parser.add_argument("--scenario", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    try:
        if args.command == "audit":
            report = audit_repository(args.root)
            print(render_yaml(report))
            return int(
                LifecycleExitCode.SAFE
                if report["valid"]
                else LifecycleExitCode.AUDIT_FAILED
            )

        if args.command == "replay":
            scenario = _load_scenario(args.scenario)
            transcript = run_lifecycle_scenario(scenario)
            print(render_yaml(transcript))
            return int(
                LifecycleExitCode.SAFE
                if transcript["denied_step_count"] == 0
                else LifecycleExitCode.DENIED
            )

        snapshot = _load_snapshot(args.snapshot)
        plan = plan_lifecycle(args.action, snapshot)
        print(render_yaml(plan))
        return int(
            LifecycleExitCode.SAFE
            if plan["decision"] == "allow"
            else LifecycleExitCode.DENIED
        )
    except LifecycleContractError as exc:
        print(
            render_yaml(
                {
                    "schema": ERROR_SCHEMA,
                    "status": "invalid-input",
                    "exit_code": int(LifecycleExitCode.INVALID_INPUT),
                    "error": str(exc),
                    "mutation_performed": False,
                }
            )
        )
        return int(LifecycleExitCode.INVALID_INPUT)


if __name__ == "__main__":
    raise SystemExit(main())
