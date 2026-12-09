"""Typed local HFSS client over the existing managed host.

The client owns operation policy: the closed roster, one serialized command at
a time per session, idempotency keys, execution-kind classification and
unknown completion. Native work runs only through the managed host and its
license, private-Job, source and terminal-evidence gates. This module never
launches or terminates AEDT and holds no vendor handle; there is no implicit
close on garbage collection.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading

from . import API_VERSION, result_transport, selection, transport
from .errors import ErrorCode, HfssApiError, require
from .protocol import (CLEANUP_FACTS, GENERIC_SCOPE_KIND, PRODUCTION_EXTRACTION, ArtifactRecord, Command,
                       ExecutionKind, ExtractionReceipt, FreshSolveReceipt, NATIVE_OPERATIONS, NativeStatus,
                       Operation, OperationLedger, Reply, cleanup_assessment, cleanup_record, expected_kind,
                       new_identifier, same_root, with_cleanup)

PLAN_SCHEMA = "metaclaw.hfss.plan/1"
CAPABILITIES_SCHEMA = "metaclaw.hfss.capabilities/1"
INSPECTION_SCHEMA = "metaclaw.hfss.inspection/1"
REUSE_SCHEMA = "metaclaw.hfss.reuse-classification/1"
CANCELLATION_SCHEMA = "metaclaw.hfss.cancellation/1"
CLOSE_SCHEMA = "metaclaw.hfss.session-close/1"
DIAGNOSTIC_SCHEMA = "metaclaw.hfss.diagnostic-extraction/1"
# Typed read-only recovery inspection of the Rust client: the original native
# command and the scope its durable reservation bound, answered from evidence.
RECOVERY_REQUEST_SCHEMA = "metaclaw.hfss.recovery-request/1"
RECOVERY_SCHEMA = "metaclaw.hfss.recovery/1"
COMPAT_REPLY_KEY = "hfss_api_reply"
HOST_REQUEST_REF = "request.yaml"
# Exact original command identity a canonical managed host request carries as
# data (``design_host.validate_api_command_identity``): the reserving command's
# session, operation key and original request id, never a retry's. Recovery
# binds a run root's host evidence to exactly that command; a request without
# it stays inspectable but never satisfies a recovery claim. It is distinct
# from code identity (source snapshots, worker digests) and from physics or
# excitation identity (plan identity, command digests), and it stays outside
# the ledger intent so same-key retries keep replaying.
HOST_IDENTITY_KEY = "api_command_identity"
HOST_IDENTITY_FIELDS = ("session_id", "operation_key", "request_id")
EXTRACTION_FAMILIES = frozenset({"antenna_scene", "rfic60"})
IDENTITY_SECTIONS = ("physical", "source", "output_scope", "numerics", "request", "environment")
PINNED_ENVIRONMENT = {"python": ".".join(map(str, transport.PYTHON_VERSION)), "pyaedt": transport.PYAEDT_VERSION,
                      "aedt": transport.AEDT_VERSION, "aedt_file_version": transport.AEDT_FILE_VERSION,
                      "aedt_sha256": transport.AEDT_SHA256}
# Typed EXTRACT subtype: saved auxiliary MC_TraceRank source states of one
# identified auxiliary owner. Diagnostic record only; never Analyze or production.
TERMINAL_SUBTYPE = "retained_auxiliary_terminals"
TERMINAL_ROLE = "auxiliary_retained_terminals"
TERMINAL_OPERATION_SCHEMA = "metaclaw.hfss-retained-terminal-extraction/1"
TERMINAL_RESULT_SCHEMA = "metaclaw.hfss-retained-terminal-extraction-result/1"
_TERMINAL_KEYS = frozenset({"schema", "analysis_owner_run_id", "analysis_owner_native_root", "source_design",
                            "solution", "samples_per_axis", "current_contour"})
# Typed EXTRACT subtype: one saved, completed adaptive pass copied from a
# terminal (possibly failed) original owner, read at LastAdaptive only. The
# request travels inside the frozen SimIR (``hfss_numerics.retained_export``);
# no fresh-solve receipt of the donor exists or is forged. Diagnostic record
# only; never Analyze, production RF, timing or a fresh solve.
ADAPTIVE_PASS_SUBTYPE = "retained_adaptive_pass_snapshot"
ADAPTIVE_PASS_ROLE = "retained_adaptive_pass_rf"
ADAPTIVE_PASS_ACTION = "reopen_adaptive_pass_snapshot_only"
ADAPTIVE_PASS_RESULT_SCHEMA = "metaclaw.hfss-retained-adaptive-pass-export/1"
ADAPTIVE_PASS_SOLUTION = "study_design : LastAdaptive"
_ADAPTIVE_PASS_KEYS = frozenset({"action", "source_run_root", "original_native_run_id", "snapshot_receipt", "pass_number"})
_RECOVERY_REQUEST_KEYS = frozenset({"schema", "command", "binding"})
_RECOVERY_BINDING_KEYS = frozenset({"run_root", "original_run_root", "plan_identity"})
_FREQUENCY_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}
_MAX_EVIDENCE_BYTES = 64 * 1024 * 1024
# Registered generic SimIR compatibility route (Python in-process only). A
# request of this kind is the legacy ``hfss_simir`` facade's validated input,
# skill identity, parsed options and owned run root frozen together. It is
# distinct from every canonical family request: a SimIR that carries
# ``metadata.canonical_design`` is refused here, and no wire command of the
# closed roster can carry it. Its accepted live outcome is never a completed
# fresh solve, a receipt or a production artifact.
GENERIC_REQUEST_SCHEMA = "metaclaw.hfss.generic-simir-request/1"
GENERIC_PROVENANCE_SCHEMA = "metaclaw.hfss.generic-simir-provenance/1"
# The ledger recognises this scope kind for the route's one prepare-then-solve pair on one root.
GENERIC_KIND = GENERIC_SCOPE_KIND
GENERIC_REQUEST_REF = "generic-simir-request.yaml"
GENERIC_PAYLOAD_KEY = "generic_simir"
GENERIC_STAGES = ("prepare", "solve")
_GENERIC_STAGE_OPERATIONS = {"prepare": Operation.PREPARE, "solve": Operation.SOLVE_FRESH}
_GENERIC_REQUEST_KEYS = frozenset({"schema", "kind", "skill_key", "execution_id", "run_root", "simir", "source",
                                   "options", "catalog_fixture_binding"})
_GENERIC_SOURCE_KEYS = frozenset({"kind", "canonical_sha256", "canonical_encoding", "canonical_size_bytes"})
_GENERIC_PATH_SOURCE_KEYS = _GENERIC_SOURCE_KEYS | {"path", "source_file_sha256", "source_file_size_bytes"}
_GENERIC_OPTION_KEYS = frozenset({"allow_launch", "allow_mesh_policy_warnings", "graphical",
                                  "mesh_policy_review_note_sha256", "preflight_timeout_seconds",
                                  "solve_timeout_seconds", "max_log_bytes_per_stream"})
_GENERIC_CATALOG_KEYS = frozenset({"bound", "profile", "source_file_sha256", "simir_id"})
# The facade's own operational bounds: defaults 120 s / 3600 s, ceiling 7 days,
# logs 16 MiB. The canonical 60..7200 s plan ceiling is not substituted here.
_GENERIC_MAX_TIMEOUT_SECONDS = 7 * 24 * 60 * 60
_GENERIC_MAX_LOG_BYTES = 16 * 1024 * 1024
_GENERIC_PREPARED_STAGE = "preflight_verified"
_GENERIC_ACCEPTED_STAGE = "solve_completed_unverified"
_GENERIC_ACCEPTED_CATEGORY = "convergence_unverified"
# The exact flag set the facade's live validator admits: operational and
# solver-API completion with artifact integrity, nothing verified beyond that.
_GENERIC_ACCEPTED_FLAGS = {"success": False, "stage": _GENERIC_ACCEPTED_STAGE, "launch_attempted": True,
                           "preflight_verified": True, "operational_completion_observed": True,
                           "solver_api_completion_observed": True, "artifact_integrity_observed": True,
                           "solver_execution_verified": False, "artifacts_verified": False,
                           "convergence_verified": False, "result_semantics_verified": False}
_GENERIC_UNSUPPORTED = ("cooperative_in_flight_cancellation", "durable_recovery_reconciliation",
                        "retained_solution_extraction", "warm_native_model_reuse", "changed_input_reuse",
                        "physical_convergence_verification")
_GENERIC_INVALID_INPUT_CATEGORIES = frozenset({
    "invalid_request", "invalid_profile", "profile_fixture_mismatch", "input_unavailable", "input_changed",
    "translation_rejected", "translation_evidence_invalid", "translation_changed", "license_policy_invalid",
    "license_policy_unavailable", "license_policy_changed", "preflight_evidence_rejected",
    "live_evidence_rejected", "failed_live_evidence_rejected", "path_budget_rejected",
    "python_executable_changed", "not_prepared", "preflight_required", "launch_not_authorized",
    "canonical_design_route_required"})
_GENERIC_OWNERSHIP_CATEGORIES = frozenset({"prepared_state_mismatch", "generic_request_binding_changed"})
_GENERIC_IO_CATEGORIES = frozenset({"workspace_unavailable", "evidence_invalid"})
# Close lists at most this many operations so its reply stays well inside 1 MiB.
_CLOSE_ROWS = 1000
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _get(value, *path):
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _identifier_or_none(value):
    return value if isinstance(value, str) and _ID.match(value) else None


def _digest(value, *, strict=True):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=not strict,
                         default=None if strict else repr).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise HfssApiError(ErrorCode.INVALID_INPUT, "SimIR is not finite JSON data: " + str(exc)) from exc
    return hashlib.sha256(raw).hexdigest()


def _root_key(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _read_evidence(path):
    """Bounded native YAML/JSON evidence through the canonical inert data codec."""
    from metaclaw_core import yaml_io
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= _MAX_EVIDENCE_BYTES,
            ErrorCode.IO, "Evidence must be a bounded regular file: " + path.name)
    raw = path.read_bytes()
    try:
        return yaml_io.loads(raw, max_bytes=_MAX_EVIDENCE_BYTES), raw
    except ValueError as exc:
        raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH, "Evidence is not inert YAML data: " + path.name) from exc


def capabilities():
    """Static source declaration of this API version. Nothing is probed here:
    AEDT, license and managed-host availability stay explicitly unverified."""
    return {
        "schema": CAPABILITIES_SCHEMA, "api_version": API_VERSION,
        "probe_origin": "static_source_declaration", "native_availability": "not_probed",
        "operations": [operation.value for operation in Operation],
        "families": {
            "planar_filter": "parameterized canonical filter rebuild; Driven Modal discrete S-parameter sweep",
            "hollow_cube_unit_cell": "ground-backed periodic unit cell with two normal-incidence Floquet modes",
            "antenna_scene": "one finite open antenna scene; finite-conductivity or historical PEC conductors; "
                             "one 50-ohm lumped port; production complex RF output",
            "rfic60": "reviewed RFIC60 family source extension inside the managed host",
            "rfic_array": "reviewed RFIC array family source extension inside the managed host"},
        "execution_kinds": {"fresh_solve": sorted(selection.FAMILIES),
                            "extraction_only": sorted(EXTRACTION_FAMILIES)},
        "extraction_subtypes": {
            PRODUCTION_EXTRACTION: "designated production output from an identified retained original solve",
            TERMINAL_SUBTYPE: "saved MC_TraceRank auxiliary source states of one identified auxiliary owner; "
                              "diagnostic record only, zero Analyze, no production RF (Python session API)",
            ADAPTIVE_PASS_SUBTYPE: "one saved completed adaptive pass of a terminal original owner (its final Analyze "
                                   "need not have completed), read at study_design : LastAdaptive at 60 GHz from a "
                                   "stable file snapshot; diagnostic record only, zero Analyze, no production RF, "
                                   "no timing or qualification; native openability of a snapshot is unverified "
                                   "(Python session API)"},
        "auxiliary_native_work": {key: work for key, _, _, work in selection.AUXILIARY_DIAGNOSTICS},
        "production_roles": {role: {"type": spec.export_type, "families": sorted(spec.families),
                                    "payload_schema": spec.payload_schema}
                             for role, spec in selection.ROLES.items()},
        "transports": {"canonical_design": transport.WNUA_TRANSPORT,
                       "retained_microstrip": transport.LEGACY_TRANSPORT,
                       "endpoint_authentication": transport.LOCAL_OWNERSHIP_ONLY},
        "pinned_environment": dict(PINNED_ENVIRONMENT),
        "solver": {"lane": "HFSS Driven Modal", "sweep": "discrete", "precision": "vendor native"},
        "reuse_classes": ["none", "identical_request_new_run", "extraction_only_from_retained_solution"],
        "generic_simir_compatibility": {
            "schema": GENERIC_REQUEST_SCHEMA, "entry": "HfssSession.run_generic (Python in-process only; no wire command)",
            "stages": list(GENERIC_STAGES),
            "outcome": "accepted generic live reports stay failed/unqualified attempted fresh solves with observed "
                       "invocation facts; never a completed fresh solve, receipt or production artifact",
            "unsupported": list(_GENERIC_UNSUPPORTED)},
        "unavailable": {
            "remote_hosts": "only owned local WNUA or loopback sessions; process ownership is not remote authentication",
            "persistent_native_model": "each native command builds, reads back and closes its own owned session",
            "answer_cache": "a fresh solve always creates a new run identity",
            "cancellation_without_registered_host": "cooperative cancellation requires the registered managed host"},
    }


def _frequency_hz(value, label):
    require(isinstance(value, dict) and type(value.get("value")) in (int, float)
            and value.get("unit") in _FREQUENCY_UNITS, ErrorCode.INVALID_INPUT,
            f"{label} needs a numeric value and a known frequency unit")
    hertz = float(value["value"]) * _FREQUENCY_UNITS[value["unit"]]
    require(math.isfinite(hertz) and hertz > 0, ErrorCode.INVALID_INPUT, f"{label} must be finite and positive")
    return hertz


def declared_frequencies(simir):
    """Every declared study/sweep frequency in Hz; units and positivity are checked."""
    found = []
    studies = simir.get("studies")
    require(isinstance(studies, list) and studies, ErrorCode.INVALID_INPUT, "Plan requires at least one study")
    for index, study in enumerate(studies):
        require(isinstance(study, dict), ErrorCode.INVALID_INPUT, "Each study must be a mapping")
        label = "study " + str(study.get("id", index))
        if study.get("frequency") is not None:
            found.append(_frequency_hz(study["frequency"], label + " frequency"))
        sweeps = study.get("sweeps") or []
        require(isinstance(sweeps, list), ErrorCode.INVALID_INPUT, label + " sweeps must be a list")
        for sweep in sweeps:
            require(isinstance(sweep, dict), ErrorCode.INVALID_INPUT, label + " sweep must be a mapping")
            bounds = [_frequency_hz(sweep[key], f"{label} sweep {key}") for key in ("start", "stop")
                      if sweep.get(key) is not None]
            require(len(bounds) != 2 or bounds[0] <= bounds[1], ErrorCode.INVALID_INPUT,
                    label + " sweep start exceeds stop")
            found.extend(bounds)
            listed = sweep.get("frequencies") or []
            require(isinstance(listed, list), ErrorCode.INVALID_INPUT, label + " sweep frequencies must be a list")
            found.extend(_frequency_hz(item, label + " sweep frequency") for item in listed)
    require(found, ErrorCode.INVALID_INPUT, "Plan found no declared study frequency")
    return found


def plan_identity(simir, *, strict=True):
    """Section digests used to bind commands and classify reuse; never by file name."""
    simir = simir if isinstance(simir, dict) else {}
    studies = simir.get("studies") if isinstance(simir.get("studies"), list) else []
    design = _get(simir, "metadata", "canonical_design")
    sections = {
        "physical": {key: simir.get(key) for key in ("units", "parameters", "frames", "materials", "nodes",
                                                     "relations", "boundaries")},
        "source": {"excitations": simir.get("excitations")},
        "output_scope": {"outputs": [study.get("outputs") if isinstance(study, dict) else None for study in studies],
                         "sensors": simir.get("sensors")},
        "numerics": {"studies": [{key: item for key, item in study.items() if key != "outputs"}
                                 if isinstance(study, dict) else study for study in studies],
                     "adapter_policy": simir.get("adapter_policy"), "multiphysics": simir.get("multiphysics")},
        "request": {"kind": _get(design, "kind"), "request_sha256": _get(design, "request_sha256")},
        "environment": {"api_version": API_VERSION, **PINNED_ENVIRONMENT},
    }
    return {name: _digest(value, strict=strict) for name, value in sections.items()}


def command_bindings(operation, simir, *, strict=True):
    """Digests a native command carries; the worker re-derives them from its SimIR."""
    operation = Operation(operation)
    if operation is Operation.PREPARE:
        return {}
    identity = plan_identity(simir, strict=strict)
    bindings = {"expected_source_sha256": identity["source"], "output_scope_sha256": identity["output_scope"]}
    if operation is Operation.SOLVE_FRESH:
        bindings["expected_model_sha256"] = identity["physical"]
    return bindings


def ledger_scope(run_root, simir, *, diagnostic=None):
    """What one idempotency key binds besides its command: the owned run root,
    the complete request identity and any typed diagnostic operation."""
    if diagnostic is None and _is_adaptive_pass(simir):
        diagnostic = {"schema": DIAGNOSTIC_SCHEMA, "subtype": ADAPTIVE_PASS_SUBTYPE,
                      "operation": adaptive_pass_operation(simir)}
    return {"run_root": _root_key(run_root),
            "request": _digest(plan_identity(simir, strict=False), strict=False),
            "diagnostic": None if diagnostic is None else _digest(diagnostic, strict=False)}


def _retained_export(simir):
    kind = _get(simir, "metadata", "canonical_design", "kind")
    request = _get(simir, "metadata", "canonical_design", "request")
    if kind == "antenna_scene":
        return _get(request, "hfss_numerics", "retained_export")
    if kind == "rfic60":
        return _get(request, "execution", "retained_export")
    return None


def _is_adaptive_pass(simir):
    return (_get(simir, "metadata", "canonical_design", "kind") == "antenna_scene"
            and _get(_retained_export(simir), "action") == ADAPTIVE_PASS_ACTION)


def _declared_auxiliary(simir):
    """Declared auxiliary native work of an antenna retained export, else None."""
    if _get(simir, "metadata", "canonical_design", "kind") != "antenna_scene" or _retained_export(simir) is None:
        return None
    return selection.declared_auxiliary_work(_get(simir, "metadata", "canonical_design", "request", "hfss_numerics"))


def extraction_source(simir):
    """Original run root of a retained-solution export request, else None."""
    value = _retained_export(simir)
    if value is None:
        return None
    root = _get(value, "source_run_root")
    require(isinstance(root, str) and Path(root).is_absolute(), ErrorCode.INVALID_INPUT,
            "Retained-solution export must name its original absolute run root")
    return root


def output_contract_advisory(simir):
    """Advisory expected-output contract of one frozen canonical source, at plan time.

    ``contract`` is ``selection.expected_output_contract(simir).to_mapping()``
    or None. ``status`` is ``declared`` (a source-selected contract; its
    ``role`` is None for a diagnostic variant, which can never gain a
    production requirement), ``none`` (the family has no source-selected
    contract: antenna keeps its family role) or ``unavailable`` (the resolver
    refused the shape as ``unsupported``; the plan is not made stricter and
    ``detail`` records why). Invalid input and other errors are never masked.
    Admission at result time re-resolves the contract from the frozen source;
    nothing here selects or admits an output.
    """
    try:
        contract = selection.expected_output_contract(simir)
    except HfssApiError as exc:
        if exc.code is not ErrorCode.UNSUPPORTED:
            raise
        return {"status": "unavailable", "contract": None, "detail": exc.message}
    if contract is None:
        return {"status": "none", "contract": None, "detail": None}
    return {"status": "declared", "contract": contract.to_mapping(), "detail": None}


def plan(simir, *, timeout_seconds=3600, rebuild=True):
    """Pure validation and execution plan: no license, process or file side effect."""
    require(isinstance(simir, dict), ErrorCode.INVALID_INPUT, "Plan requires a SimIR mapping")
    design = _get(simir, "metadata", "canonical_design")
    require(isinstance(design, dict) and design.get("kind") in selection.FAMILIES
            and isinstance(design.get("request"), dict), ErrorCode.INVALID_INPUT,
            "Plan requires an explicit canonical design binding")
    family = design["kind"]
    frequencies = declared_frequencies(simir)
    outputs = [item for study in simir["studies"] for item in (study.get("outputs") or [])]
    require(outputs, ErrorCode.INVALID_INPUT, "Plan requires a nonempty output roster")
    ceiling = 14400 if family == "rfic60" else 7200
    require(type(timeout_seconds) in (int, float) and math.isfinite(timeout_seconds)
            and 60 <= timeout_seconds <= ceiling, ErrorCode.INVALID_INPUT,
            f"Native timeout must be 60..{ceiling} seconds; a timeout is not convergence")
    extraction = extraction_source(simir) is not None
    rebuilt = "deferred_to_managed_host_family_source" if family in ("rfic60", "rfic_array") else "not_requested"
    if rebuild and family not in ("rfic60", "rfic_array"):
        from simulation.adapters.hfss_construction import canonical_design
        try:
            canonical_design.validate_design(simir, rebuild=True)
        except (ValueError, KeyError, TypeError) as exc:
            raise HfssApiError(ErrorCode.INVALID_INPUT, "Canonical rebuild failed: " + str(exc)) from exc
        rebuilt = "verified"
    operation = Operation.EXTRACT if extraction else Operation.SOLVE_FRESH
    isolated = _get(design, "request", "hfss_numerics", "execution_policy") == "isolated_readonly_dso_v1"
    declared = _declared_auxiliary(simir) or []
    ownership = ("fresh_solve" if not extraction else "extraction_with_auxiliary_fresh_solve"
                 if any(row["declared_work"] == "fresh_auxiliary_solve" for row in declared) else "extraction_only")
    # Legacy family-wide roles (antenna only) stay as they were. The advisory
    # source-selected contract is reported beside them; ``expected_production_roles``
    # unites both and is None when the contract could not be resolved.
    family_roles = [] if _is_adaptive_pass(simir) else list(selection.required_roles(family))
    advisory = output_contract_advisory(simir)
    contract_role = _get(advisory["contract"], "role")
    expected_roles = (None if advisory["status"] == "unavailable"
                      else family_roles + ([contract_role] if isinstance(contract_role, str) else []))
    return {"schema": PLAN_SCHEMA, "api_version": API_VERSION, "family": family, "operation": operation.value,
            "execution_kind": expected_kind(operation).value, "request_sha256": design.get("request_sha256"),
            "execution_ownership": ownership, "auxiliary_native_work": declared,
            "identity": plan_identity(simir), "declared_frequency_points_hz": sorted(set(frequencies)),
            "output_count": len(outputs), "required_production_roles": family_roles,
            "output_contract": advisory["contract"], "output_contract_status": advisory["status"],
            "output_contract_detail": advisory["detail"], "expected_production_roles": expected_roles,
            "resources": {"policy": "isolated_readonly_dso_v1" if isolated else "exclusive_p0_four_core",
                          "cpu_cores": None if isolated else 4, "gpu_count": None if isolated else 0,
                          "admission": "host-global campaign mutex and fresh license gate at launch"},
            "timeout_seconds": float(timeout_seconds), "pinned_environment": dict(PINNED_ENVIRONMENT),
            "transport": transport.WNUA_TRANSPORT, "parameterized_rebuild": rebuilt,
            "native_model_readback": "performed inside each owned native command before analysis",
            "native_launch_performed": False}


def classify_reuse(old_plan, new_plan):
    """Allowed retained assets and explicit invalidations between two plans.

    Advisory only: a retained-solution export is re-proven by the native
    recovery gate. Geometry, material, source or numerics changes never inherit
    compatibility, and identical requests still need a new run (no answer cache).
    """
    for value in (old_plan, new_plan):
        require(isinstance(value, dict) and value.get("schema") == PLAN_SCHEMA
                and isinstance(value.get("identity"), dict)
                and set(value["identity"]) == set(IDENTITY_SECTIONS), ErrorCode.INVALID_INPUT,
                "classify_reuse compares two plans produced by plan()")
    changed = ["family"] if old_plan.get("family") != new_plan.get("family") else []
    changed += [name for name in IDENTITY_SECTIONS if old_plan["identity"][name] != new_plan["identity"][name]]
    blocking = {"family", "physical", "source", "numerics", "environment"} & set(changed)
    if not changed:
        reuse, allowed = "identical_request_new_run", ["validated_plan"]
    elif not blocking and new_plan.get("family") in EXTRACTION_FAMILIES:
        reuse, allowed = "extraction_only_from_retained_solution", ["retained_solved_project", "retained_field_solution"]
    else:
        reuse, allowed = "none", []
    return {"schema": REUSE_SCHEMA, "reuse_class": reuse, "allowed_retained_assets": allowed,
            "invalidations": changed, "fresh_solve_required": reuse != "extraction_only_from_retained_solution",
            "answer_cache_permitted": False,
            "authority": "advisory; native recovery proofs re-verify source and numerics before any extraction"}


def terminal_operation(value):
    """Structural check of the typed saved-terminal operation.

    The managed host capture and the bound worker apply the owner proofs and
    the physics helper's full contract; this only refuses malformed input early.
    """
    require(isinstance(value, dict) and set(value) == _TERMINAL_KEYS
            and value.get("schema") == TERMINAL_OPERATION_SCHEMA and value.get("source_design") == "MC_TraceRank"
            and value.get("solution") == "study_design : LastAdaptive", ErrorCode.INVALID_INPUT,
            "Saved-terminal extraction requires its exact typed operation")
    root = value["analysis_owner_native_root"]
    require(_identifier_or_none(value["analysis_owner_run_id"]) is not None and isinstance(root, str)
            and Path(root).is_absolute(), ErrorCode.INVALID_INPUT,
            "Saved-terminal extraction names one auxiliary owner run and its absolute native root")
    counts = value["samples_per_axis"]
    require(isinstance(counts, list) and len(counts) >= 2 and all(type(n) is int and 4 <= n <= 128 for n in counts)
            and all(a < b for a, b in zip(counts, counts[1:])), ErrorCode.INVALID_INPUT,
            "Saved-terminal extraction requires increasing voltage quadratures")
    require(isinstance(value["current_contour"], dict), ErrorCode.INVALID_INPUT,
            "Saved-terminal extraction requires explicit current contour controls")
    _digest(value)
    return copy.deepcopy(value)


def adaptive_pass_operation(simir):
    """Structural check of the closed retained adaptive-pass snapshot request.

    The request travels inside the frozen SimIR (``hfss_numerics.retained_export``);
    the managed host capture and the bound worker apply the donor, snapshot and
    native proofs. This only refuses malformed input early.
    """
    value = _retained_export(simir)
    require(_get(simir, "metadata", "canonical_design", "kind") == "antenna_scene" and isinstance(value, dict)
            and set(value) == _ADAPTIVE_PASS_KEYS and value.get("action") == ADAPTIVE_PASS_ACTION,
            ErrorCode.INVALID_INPUT, "Retained adaptive-pass extraction requires its exact closed retained_export request")
    require(_identifier_or_none(value["original_native_run_id"]) is not None
            and all(isinstance(value[key], str) and Path(value[key]).is_absolute()
                    for key in ("source_run_root", "snapshot_receipt"))
            and type(value["pass_number"]) is int and 1 <= value["pass_number"] <= 999, ErrorCode.INVALID_INPUT,
            "Retained adaptive-pass extraction names one original native run, absolute owned paths and a finite "
            "positive pass")
    _digest(value)
    return copy.deepcopy(value)


def command_identity(command):
    """The exact original command identity bound into its managed host request (data only)."""
    require(isinstance(command, Command), ErrorCode.INVALID_INPUT, "Command identity needs a Command")
    return {name: getattr(command, name) for name in HOST_IDENTITY_FIELDS}


def _require_host_identity(request, command):
    """The host request must carry exactly this original command's identity.

    A request without it (the compatible route, evidence older than this
    binding, or a legacy-shaped request supplied for a new claim) stays
    inspectable but never satisfies a recovery claim; one naming another
    command or malformed is another owner's evidence. Whatever the caller's
    binding looks like, recovery compares only against the actual original
    command, so a legacy-shaped binding cannot omit the identity to bypass it.
    """
    recorded = request.get(HOST_IDENTITY_KEY)
    require(recorded is not None, ErrorCode.OWNERSHIP_MISMATCH,
            "Managed host request carries no API command identity; legacy or unbound evidence stays inspectable "
            "but cannot satisfy a recovery claim")
    require(isinstance(recorded, dict) and set(recorded) == set(HOST_IDENTITY_FIELDS)
            and all(_identifier_or_none(recorded[name]) is not None for name in HOST_IDENTITY_FIELDS),
            ErrorCode.OWNERSHIP_MISMATCH, "Managed host request carries a malformed API command identity")
    require(recorded == command_identity(command), ErrorCode.OWNERSHIP_MISMATCH,
            "Managed host request belongs to another command: its API command identity differs from the "
            "reserved original command")


def host_stage(run_root):
    root = Path(run_root)
    return root.with_name(root.name + "-host")


def _host_request(run_root):
    """The managed host's exact request beside this run root, or None without a host stage."""
    path = host_stage(run_root) / "request.yaml"
    if not path.is_file():
        return None
    request, _ = _read_evidence(path)
    require(isinstance(request, dict) and isinstance(request.get("simir"), dict), ErrorCode.PROTOCOL_MISMATCH,
            "Managed host request differs")
    return request


def cancellation_observation(run_root):
    """Observed cancellation transitions from the managed host's release record."""
    observed = {"schema": CANCELLATION_SCHEMA, "acknowledged": None, "stopped": None, "cleaned": None}
    path = host_stage(run_root) / "host-release.yaml"
    try:
        release, _ = _read_evidence(path)
    except (HfssApiError, OSError, ValueError):
        return observed
    if isinstance(release, dict):
        failure = release.get("failure") if isinstance(release.get("failure"), dict) else {}
        observed.update(acknowledged=failure.get("type") == "InterruptedError",
                        stopped=release.get("exitCode") is not None or release.get("jobTerminationPerformed") is True,
                        cleaned=release.get("processReleaseVerified") is True)
    return observed


def _native_ran(run_root, result):
    return (isinstance(result, dict) and "host_execution" in result) or (
        run_root is not None and (Path(run_root) / "evidence" / "canonical-host-outcome.yaml").is_file())


def _flag(value):
    return value if type(value) is bool else None


def cleanup_evidence(result, run_root, *, inspection=None):
    """Release facts of one managed outcome, bound into its terminal reply.

    ``native_session_release`` comes only from the native worker's tested
    Desktop release receipt. ``supervisor_job_release`` is the contained
    runner's private Job observed empty and ``host_job_release`` the managed
    host's; each proves the owned process tree gone, not native acknowledgement.
    Facts that were not observed stay None; nothing is inferred from status.
    """
    result = result if isinstance(result, dict) else {}
    report = result.get("native_report") if isinstance(result.get("native_report"), dict) else {}
    receipt = (report.get("native_cleanup") if isinstance(report.get("native_cleanup"), dict)
               else transport.cleanup_receipt(report.get("release_desktop"))
               if isinstance(report.get("release_desktop"), dict) else _get(inspection, "native_cleanup"))
    supervisor = _flag(_get(result, "host_execution", "process_release_verified"))
    if supervisor is None:
        supervisor = _flag(_get(inspection, "supervisor_process_release_verified"))
    host = None if run_root is None else cancellation_observation(run_root)["cleaned"]
    return cleanup_record(native_session_release=_flag(_get(receipt, "cleaned")),
                          supervisor_job_release=supervisor, host_job_release=_flag(host))


def failure_reply(command, code, message, status, *, run_id=None, payload=None):
    expected = expected_kind(command.operation)
    if expected not in (ExecutionKind.FRESH_SOLVE, ExecutionKind.EXTRACTION_ONLY):
        status = NativeStatus.NOT_RUN
    if status is NativeStatus.UNKNOWN:
        code = ErrorCode.UNKNOWN_COMPLETION
    elif status is NativeStatus.CANCELLED:
        code = ErrorCode.CANCELLED
    return Reply(request_id=command.request_id, operation=command.operation, execution_kind=expected,
                 native_status=status, run_id=_identifier_or_none(run_id), payload=payload,
                 error={"code": ErrorCode(code).value, "message": str(message)[:4096]})


def _production_artifacts(result):
    selected = _get(result, "production_exports", "selected") or {}
    require(isinstance(selected, dict), ErrorCode.PROTOCOL_MISMATCH, "Production selection receipt differs")
    return tuple(ArtifactRecord(role=role, path=record["path"], sha256=record["sha256"], size_bytes=record["size"])
                 for role, record in sorted(selected.items()))


def extraction_ownership(report, *, run_id, original, role, declared=None):
    """Explicit primary/auxiliary ownership of one retained-export run.

    The primary output is extraction-only from ``original``. Each declared
    auxiliary diagnostic keeps its own observed Analyze count; a nonzero count
    is a fresh auxiliary solve owned by this run, never part of the extraction.
    """
    require(not selection.primary_analyze_observed(report), ErrorCode.PROTOCOL_MISMATCH,
            "Extraction run records a primary native Analyze")
    auxiliary = selection.auxiliary_native_work(report)
    if declared is not None:
        require(sorted(row["diagnostic"] for row in declared) == sorted(row["diagnostic"] for row in auxiliary),
                ErrorCode.PROTOCOL_MISMATCH, "Declared and observed auxiliary native work differ")
    calls = sum(row["analyze_calls"] for row in auxiliary)
    rows = [dict(row, execution_kind=ExecutionKind.FRESH_SOLVE.value if row["fresh_auxiliary_solve_performed"] else None,
                 solve_owner_run_id=run_id if row["fresh_auxiliary_solve_performed"] else None)
            for row in auxiliary]
    return {"schema": selection.OWNERSHIP_SCHEMA,
            "classification": "extraction_with_auxiliary_fresh_solve" if calls else "extraction_only",
            "primary": {"execution_kind": ExecutionKind.EXTRACTION_ONLY.value, "original_solve_id": original,
                        "production_export_role": role, "analyze_calls": 0},
            "auxiliary": rows, "fresh_auxiliary_analyze_calls": calls}


def reply_for_result(command, result, *, run_root=None, declared=None):
    """Classify one managed-host result mapping into the closed reply contract."""
    operation = command.operation
    expected = expected_kind(operation)
    if not isinstance(result, dict):
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, "Managed host returned no result mapping",
                              NativeStatus.UNKNOWN)
    run_id = _identifier_or_none(result.get("execution_id"))
    if operation is Operation.PREPARE:
        if result.get("success") is True and result.get("stage") == "bound_preflight_verified":
            return Reply(request_id=command.request_id, operation=operation, execution_kind=expected,
                         native_status=NativeStatus.NOT_RUN,
                         payload={"stage": "bound_preflight_verified", "run_dir": str(result.get("run_dir"))})
        return failure_reply(command, ErrorCode.INVALID_INPUT, result.get("message") or "Bound preflight did not verify",
                              NativeStatus.NOT_RUN)
    if result.get("success") is not True:
        status = NativeStatus.FAILED if _native_ran(run_root, result) else NativeStatus.NOT_RUN
        return failure_reply(command, ErrorCode.NATIVE_FAILURE,
                              result.get("message") or result.get("stage") or "Managed native run failed",
                              status, run_id=run_id)
    report = result.get("native_report") if isinstance(result.get("native_report"), dict) else {}
    kind = result.get("execution_kind") or selection.classify_execution(
        report, host_accepted=_get(result, "host_execution", "accepted") is True)["execution_kind"]
    if kind != expected.value:
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH,
                              f"Managed result is {kind}, not the requested {expected.value}; it is not promoted",
                              NativeStatus.FAILED, run_id=run_id)
    if run_id is None:
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, "Completed native result has no run identity",
                              NativeStatus.FAILED)
    try:
        artifacts = _production_artifacts(result)
    except (HfssApiError, KeyError, TypeError) as exc:
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, "Production selection receipt differs: " + str(exc),
                              NativeStatus.FAILED, run_id=run_id)
    readback = _get(report, "native_reopen", "saved_project_sha256")
    common = dict(request_id=command.request_id, operation=operation, execution_kind=expected,
                  native_status=NativeStatus.COMPLETED, run_id=run_id, artifacts=artifacts,
                  production_export_role=artifacts[0].role if len(artifacts) == 1 else None,
                  design_readback_sha256=readback if isinstance(readback, str) and _SHA256.match(readback) else None)
    if expected is ExecutionKind.FRESH_SOLVE:
        if result.get("solver_execution_verified") is not True:
            return failure_reply(command, ErrorCode.NATIVE_FAILURE, "Native completion lacks verified solver execution",
                                  NativeStatus.FAILED, run_id=run_id)
        return Reply(solve_id=run_id, **common)
    original = _identifier_or_none(_get(result, "execution_classification", "original_solve_id")
                                   or _get(report, "construction", "original_native_run_id"))
    if result.get("retained_solution_export_verified") is not True or original is None or original == run_id:
        return failure_reply(command, ErrorCode.NATIVE_FAILURE,
                              "Extraction lacks a verified retained-solution export linked to its original solve",
                              NativeStatus.FAILED, run_id=run_id)
    try:
        ownership = extraction_ownership(report, run_id=run_id, original=original,
                                         role=common["production_export_role"], declared=declared)
    except HfssApiError as exc:
        return failure_reply(command, exc.code, "Extraction ownership cannot be classified: " + exc.message,
                              NativeStatus.FAILED, run_id=run_id)
    return Reply(original_solve_id=original, payload={"execution_ownership": ownership}, **common)


def reply_for_terminal_extraction(command, result, *, run_root=None, operation):
    """Classify the typed saved-terminal extraction into the closed reply contract.

    It reads existing auxiliary fields only: a completed reply is extraction
    linked to the auxiliary analysis owner, with one diagnostic artifact and no
    solve, production role or timing eligibility.
    """
    operation = terminal_operation(operation)
    if not isinstance(result, dict):
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, "Managed host returned no result mapping",
                              NativeStatus.UNKNOWN)
    run_id = _identifier_or_none(result.get("execution_id"))
    if result.get("success") is not True:
        status = NativeStatus.FAILED if _native_ran(run_root, result) else NativeStatus.NOT_RUN
        return failure_reply(command, ErrorCode.NATIVE_FAILURE,
                              result.get("message") or result.get("stage") or "Managed native run failed",
                              status, run_id=run_id)

    def refused(message):
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, message, NativeStatus.FAILED, run_id=run_id)

    report = result.get("native_report") if isinstance(result.get("native_report"), dict) else {}
    owner = operation["analysis_owner_run_id"]
    record = report.get(selection.DIAGNOSTIC_REPORT_KEY)
    if run_id is None or run_id == owner:
        return refused("Diagnostic extraction has no new run identity distinct from its analysis owner")
    if not (isinstance(record, dict) and record.get("schema") == DIAGNOSTIC_SCHEMA
            and record.get("subtype") == TERMINAL_SUBTYPE and record.get("operation") == operation
            and record.get("analysis_owner_run_id") == owner and record.get("result_schema") == TERMINAL_RESULT_SCHEMA
            and record.get("status") == "completed"):
        return refused("Native report does not carry this typed saved-terminal extraction")
    if not (record.get("analyze_calls") == 0 and record.get("primary_fresh_solve_performed") is False
            and record.get("auxiliary_fresh_solve_performed") is False and record.get("preservation_verified") is True
            and record.get("production_timing_eligible") is False):
        return refused("Saved-terminal extraction lacks zero-Analyze, source-restoration or non-timing evidence")
    if (result.get("execution_kind") != ExecutionKind.EXTRACTION_ONLY.value
            or result.get("solver_execution_verified") is True or result.get("retained_solution_export_verified") is not True
            or selection.primary_analyze_observed(report) or report.get("auxiliary_trace_rank") is not None
            or report.get("algebraic_diagnostic") is not None or report.get("mesh_only_diagnostic") is not None
            or _get(result, "production_exports", "selected")):
        return refused("Saved-terminal extraction reported a solve or production output; it is not admitted")
    original = _get(result, "execution_classification", "original_solve_id") or _get(
        report, "construction", "original_native_run_id")
    if original != owner:
        return refused("Saved-terminal extraction is linked to another analysis owner")
    descriptor = record.get("record")
    try:
        artifact = ArtifactRecord(role=TERMINAL_ROLE, path=descriptor["path"], sha256=descriptor["sha256"],
                                  size_bytes=descriptor["size"])
        if run_root is not None:
            relative = Path(artifact.path).resolve().relative_to(Path(run_root).resolve()).as_posix()
            sealed = _get(result, "artifact_evidence", relative)
            require(isinstance(sealed, dict) and sealed.get("sha256") == artifact.sha256
                    and sealed.get("size_bytes") == artifact.size_bytes, ErrorCode.OWNERSHIP_MISMATCH,
                    "record is not an integrity-verified export of this run")
    except (HfssApiError, KeyError, TypeError, ValueError) as exc:
        return refused("Saved-terminal record descriptor differs: " + str(exc))
    summary = {"schema": DIAGNOSTIC_SCHEMA, "subtype": TERMINAL_SUBTYPE, "analysis_owner_run_id": owner,
               "source_design": operation["source_design"], "solution": operation["solution"],
               "source_states": record.get("source_states"), "original_source_state": record.get("original_source_state"),
               "analyze_calls": 0, "fresh_solve_performed": False, "auxiliary_fresh_solve_performed": False,
               "preservation_verified": True, "production_output": None, "timing_eligible": False, "qualified": False}
    return Reply(request_id=command.request_id, operation=Operation.EXTRACT,
                 execution_kind=ExecutionKind.EXTRACTION_ONLY, native_status=NativeStatus.COMPLETED, run_id=run_id,
                 original_solve_id=owner, artifacts=(artifact,), payload={"diagnostic_extraction": summary})


def _result_classifier(declared=None):
    return lambda command, result, run_root: reply_for_result(command, result, run_root=run_root, declared=declared)


def _terminal_classifier(operation):
    return lambda command, result, run_root: reply_for_terminal_extraction(command, result, run_root=run_root,
                                                                           operation=operation)


def reply_for_adaptive_pass_extraction(command, result, *, run_root=None, operation):
    """Classify the typed saved adaptive-pass extraction into the closed reply contract.

    A completed reply is extraction linked to the terminal original owner (its
    recorded status is retained, never promoted to a fresh solve), with one
    diagnostic RF artifact, no solve_id, no production role and no timing
    eligibility. Forged native flags, any Analyze, a DesignSweep read, production
    output or missing owned release evidence refuse the reply.
    """
    if not isinstance(result, dict):
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, "Managed host returned no result mapping",
                              NativeStatus.UNKNOWN)
    run_id = _identifier_or_none(result.get("execution_id"))
    if result.get("success") is not True:
        status = NativeStatus.FAILED if _native_ran(run_root, result) else NativeStatus.NOT_RUN
        return failure_reply(command, ErrorCode.NATIVE_FAILURE,
                              result.get("message") or result.get("stage") or "Managed native run failed",
                              status, run_id=run_id)

    def refused(message):
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, message, NativeStatus.FAILED, run_id=run_id)

    report = result.get("native_report") if isinstance(result.get("native_report"), dict) else {}
    owner = operation["original_native_run_id"]
    record = report.get(selection.DIAGNOSTIC_REPORT_KEY)
    if run_id is None or run_id == owner:
        return refused("Diagnostic extraction has no new run identity distinct from its original analysis owner")
    if not (isinstance(record, dict) and record.get("schema") == DIAGNOSTIC_SCHEMA
            and record.get("subtype") == ADAPTIVE_PASS_SUBTYPE
            and record.get("result_schema") == ADAPTIVE_PASS_RESULT_SCHEMA and record.get("status") == "completed"
            and record.get("original_native_run_id") == owner and record.get("pass_number") == operation["pass_number"]
            and record.get("solution") == ADAPTIVE_PASS_SOLUTION):
        return refused("Native report does not carry this typed retained adaptive-pass extraction")
    if not (record.get("analyze_calls") == 0 and record.get("fresh_solve_performed") is False
            and record.get("auxiliary_fresh_solve_performed") is False and record.get("design_sweep_queried") is False
            and record.get("production_output") is None and record.get("production_role") is None
            and record.get("timing_eligible") is False and record.get("production_timing_eligible") is False
            and record.get("qualified") is False):
        return refused("Retained adaptive-pass extraction lacks zero-Analyze, LastAdaptive-only, non-production or "
                       "non-timing evidence")
    if (result.get("execution_kind") != ExecutionKind.EXTRACTION_ONLY.value
            or result.get("solver_execution_verified") is True
            or result.get("retained_solution_export_verified") is not True or selection.primary_analyze_observed(report)
            or any(report.get(key) is not None for _, key, _, _ in selection.AUXILIARY_DIAGNOSTICS)
            or report.get("resident_fresh") is not None or report.get("antenna_complex_rf") is not None
            or report.get(selection.MANIFEST_KEY) or _get(result, "production_exports", "selected")
            or result.get("antenna_rf") is not None):
        return refused("Retained adaptive-pass extraction reported a solve or production output; it is not admitted")
    original = _get(result, "execution_classification", "original_solve_id") or _get(
        report, "construction", "original_native_run_id")
    if original != owner:
        return refused("Retained adaptive-pass extraction is linked to another original analysis owner")
    proof = record.get("pass_verification")
    cross = record.get("stored_pass_matrix_cross_check")
    if not (isinstance(proof, dict) and proof.get("expected_pass") == operation["pass_number"]
            and proof.get("native_profile_pass_reported") is True
            and all(type(proof.get(key)) is int and proof[key] > 0 for key in ("matrix_size", "tetrahedra"))
            and isinstance(record.get("lastadaptive_matrix"), str)
            and isinstance(record.get("native_field_directory"), str)
            and proof.get("lastadaptive_matrix") == record["lastadaptive_matrix"]
            and proof.get("native_field_directory") == record["native_field_directory"]
            and isinstance(cross, dict) and cross.get("matches") is True
            and all(type(cross.get(key)) in (int, float) and math.isfinite(cross[key])
                    for key in ("absolute_difference", "tolerance"))
            and 0 <= cross["absolute_difference"] <= cross["tolerance"] <= 1e-6):
        return refused("Retained adaptive-pass extraction lacks the native pass, mesh, field or matrix cross-check")
    if (_get(result, "host_execution", "process_release_verified") is not True
            or _get(report, "release_desktop", "success") is not True
            or _get(report, "release_desktop", "owned_processes_exit_verified") is not True
            or _get(report, "release_desktop", "unexpected_new_processes") != []
            or _get(report, "readonly_resource_closure", "terminal_verified") is not True
            or report.get("cleanup_error") is not None):
        return refused("Retained adaptive-pass extraction lacks verified owned release evidence")
    descriptor = record.get("record")
    try:
        artifact = ArtifactRecord(role=ADAPTIVE_PASS_ROLE, path=descriptor["path"], sha256=descriptor["sha256"],
                                  size_bytes=descriptor["size"])
        if run_root is not None:
            relative = Path(artifact.path).resolve().relative_to(Path(run_root).resolve()).as_posix()
            sealed = _get(result, "artifact_evidence", relative)
            require(isinstance(sealed, dict) and sealed.get("sha256") == artifact.sha256
                    and sealed.get("size_bytes") == artifact.size_bytes, ErrorCode.OWNERSHIP_MISMATCH,
                    "record is not an integrity-verified export of this run")
    except (HfssApiError, KeyError, TypeError, ValueError) as exc:
        return refused("Retained adaptive-pass record descriptor differs: " + str(exc))
    summary = {"schema": DIAGNOSTIC_SCHEMA, "subtype": ADAPTIVE_PASS_SUBTYPE, "original_native_run_id": owner,
               "analysis_owner_run_id": owner, "donor_status": record.get("donor_status"),
               "donor_stage": record.get("donor_stage"), "pass_number": operation["pass_number"],
               "solution": ADAPTIVE_PASS_SOLUTION, "lastadaptive_matrix": record.get("lastadaptive_matrix"),
               "native_field_directory": record.get("native_field_directory"),
               "snapshot_root": record.get("snapshot_root"), "outputs": record.get("outputs"),
               "analyze_calls": 0, "fresh_solve_performed": False, "auxiliary_fresh_solve_performed": False,
               "design_sweep_queried": False, "production_output": None, "production_role": None,
               "timing_eligible": False, "qualified": False, "donor_fresh_solve_receipt": None}
    return Reply(request_id=command.request_id, operation=Operation.EXTRACT,
                 execution_kind=ExecutionKind.EXTRACTION_ONLY, native_status=NativeStatus.COMPLETED, run_id=run_id,
                 original_solve_id=owner, artifacts=(artifact,), payload={"diagnostic_extraction": summary})


def _adaptive_pass_classifier(operation):
    return lambda command, result, run_root: reply_for_adaptive_pass_extraction(command, result, run_root=run_root,
                                                                                operation=operation)


def _source_classifier(simir, operation, declared=None):
    """Choose the diagnostic from its frozen request on every public entry path."""
    if operation is Operation.EXTRACT and _is_adaptive_pass(simir):
        return _adaptive_pass_classifier(adaptive_pass_operation(simir))
    return _result_classifier(declared)


@dataclass(frozen=True)
class GenericSimirRequest:
    """Frozen registered generic SimIR compatibility request (Python in-process only).

    The legacy ``hfss_simir`` facade binds its full validated input, skill
    identity, parsed bounded options, source identity and owned run root here
    before any command is dispatched. Fields are closed. A SimIR carrying
    ``metadata.canonical_design`` is a canonical family request and is refused:
    canonical requests never run generically and generic requests never pass
    canonical family validation. The mesh-policy review note travels only as
    its digest, so the request can be recorded durably without the note text.
    Nothing here names a module, callable, executable or path to execute.
    """
    skill_key: str
    execution_id: str
    run_root: str
    simir: dict
    source: dict
    options: dict
    catalog_fixture_binding: dict = field(default_factory=dict)
    kind: str = GENERIC_KIND
    schema: str = GENERIC_REQUEST_SCHEMA

    def __post_init__(self):
        require(self.schema == GENERIC_REQUEST_SCHEMA and self.kind == GENERIC_KIND, ErrorCode.PROTOCOL_MISMATCH,
                "Generic SimIR request schema or kind is outside " + GENERIC_REQUEST_SCHEMA)
        require(isinstance(self.skill_key, str) and 0 < len(self.skill_key) <= 128
                and all(32 <= ord(character) < 127 for character in self.skill_key), ErrorCode.INVALID_INPUT,
                "Generic SimIR request needs a bounded printable skill_key")
        require(_identifier_or_none(self.execution_id) is not None, ErrorCode.INVALID_INPUT,
                "Generic SimIR request needs a bounded execution identifier")
        require(isinstance(self.run_root, str) and os.path.isabs(self.run_root), ErrorCode.INVALID_INPUT,
                "Generic SimIR request needs its absolute owned run root")
        require(isinstance(self.simir, dict) and bool(self.simir), ErrorCode.INVALID_INPUT,
                "Generic SimIR request needs a SimIR mapping")
        # Classified by key presence, as the facade's generic binding does: a null or malformed marker is a
        # canonical family request, never a generic fallback.
        metadata = self.simir.get("metadata")
        require(not (isinstance(metadata, dict) and "canonical_design" in metadata), ErrorCode.UNSUPPORTED,
                "A SimIR carrying metadata.canonical_design is a canonical family request; the generic "
                "compatibility route refuses it (use plan/prepare/solve_fresh or run_compat)")
        _digest(self.simir)
        source = self.source
        require(isinstance(source, dict) and source.get("kind") in ("nested_simir", "simir_path")
                and set(source) == (_GENERIC_PATH_SOURCE_KEYS if source["kind"] == "simir_path"
                                    else _GENERIC_SOURCE_KEYS)
                and _SHA256.match(str(source.get("canonical_sha256") or "")) is not None
                and isinstance(source.get("canonical_encoding"), str)
                and type(source.get("canonical_size_bytes")) is int and source["canonical_size_bytes"] > 0,
                ErrorCode.INVALID_INPUT, "Generic SimIR request source identity differs from the facade's record")
        if source["kind"] == "simir_path":
            require(isinstance(source.get("path"), str) and os.path.isabs(source["path"])
                    and _SHA256.match(str(source.get("source_file_sha256") or "")) is not None
                    and type(source.get("source_file_size_bytes")) is int and source["source_file_size_bytes"] > 0,
                    ErrorCode.INVALID_INPUT, "Generic SimIR path source needs its absolute path and file identity")
        options = self.options
        require(isinstance(options, dict) and set(options) == _GENERIC_OPTION_KEYS, ErrorCode.INVALID_INPUT,
                "Generic SimIR request options differ from the closed option set")
        require(all(type(options[name]) is bool for name in ("allow_launch", "allow_mesh_policy_warnings", "graphical")),
                ErrorCode.INVALID_INPUT, "Generic SimIR launch, graphical and warning options must be literal booleans")
        note = options["mesh_policy_review_note_sha256"]
        require(note is None or (isinstance(note, str) and _SHA256.match(note) is not None), ErrorCode.INVALID_INPUT,
                "mesh_policy_review_note_sha256 must be null or a lowercase SHA-256 digest")
        require((note is not None) == (options["allow_mesh_policy_warnings"] is True), ErrorCode.INVALID_INPUT,
                "A mesh-policy warning waiver requires its bounded review note digest, and only then")
        for name in ("preflight_timeout_seconds", "solve_timeout_seconds"):
            value = options[name]
            require(type(value) in (int, float) and math.isfinite(value) and 1 <= value <= _GENERIC_MAX_TIMEOUT_SECONDS,
                    ErrorCode.INVALID_INPUT,
                    f"{name} must be 1..{_GENERIC_MAX_TIMEOUT_SECONDS} seconds (operational limit, not convergence)")
        logs = options["max_log_bytes_per_stream"]
        require(type(logs) is int and 0 <= logs <= _GENERIC_MAX_LOG_BYTES, ErrorCode.INVALID_INPUT,
                f"max_log_bytes_per_stream must be 0..{_GENERIC_MAX_LOG_BYTES}")
        catalog = self.catalog_fixture_binding
        require(isinstance(catalog, dict) and set(catalog) <= _GENERIC_CATALOG_KEYS, ErrorCode.INVALID_INPUT,
                "Generic SimIR catalog fixture binding differs from the facade's record")
        _digest({"source": source, "options": options, "catalog": catalog})
        for name in ("simir", "source", "options", "catalog_fixture_binding"):
            object.__setattr__(self, name, copy.deepcopy(getattr(self, name)))

    @property
    def allow_launch(self):
        return self.options["allow_launch"] is True

    def timeout_seconds(self, stage):
        require(stage in GENERIC_STAGES, ErrorCode.UNSUPPORTED, "Generic stage must be prepare or solve")
        return float(self.options["preflight_timeout_seconds" if stage == "prepare" else "solve_timeout_seconds"])

    def record(self):
        """Compact durable binding record: identities and options, never the SimIR body or note text."""
        return {"schema": self.schema, "kind": self.kind, "api_version": API_VERSION, "skill_key": self.skill_key,
                "execution_id": self.execution_id, "run_root": self.run_root, "simir_sha256": _digest(self.simir),
                "source": copy.deepcopy(self.source), "options": copy.deepcopy(self.options),
                "catalog_fixture_binding": copy.deepcopy(self.catalog_fixture_binding),
                "pinned_environment": dict(PINNED_ENVIRONMENT)}

    def identity(self):
        """Digest of the request content; the ledger scope binds the run root separately."""
        record = self.record()
        record.pop("run_root")
        return _digest(record, strict=False)

    def to_mapping(self):
        return {"schema": self.schema, "kind": self.kind, "skill_key": self.skill_key,
                "execution_id": self.execution_id, "run_root": self.run_root, "simir": copy.deepcopy(self.simir),
                "source": copy.deepcopy(self.source), "options": copy.deepcopy(self.options),
                "catalog_fixture_binding": copy.deepcopy(self.catalog_fixture_binding)}

    @classmethod
    def from_mapping(cls, value):
        require(isinstance(value, dict) and set(value) == _GENERIC_REQUEST_KEYS, ErrorCode.PROTOCOL_MISMATCH,
                "Generic SimIR request fields differ from " + GENERIC_REQUEST_SCHEMA)
        return cls(**value)


def generic_ledger_scope(request):
    """What one generic operation key binds: the owned run root, the request identity and the generic kind.

    The kind marker keeps the canonical recovery binding from ever matching a
    generic reservation; generic recovery is refused explicitly instead.
    """
    require(isinstance(request, GenericSimirRequest), ErrorCode.INVALID_INPUT,
            "Generic ledger scope needs a GenericSimirRequest")
    return {"run_root": _root_key(request.run_root), "request": request.identity(), "diagnostic": None,
            "kind": GENERIC_KIND}


def is_generic_scope(scope):
    return isinstance(scope, dict) and scope.get("kind") == GENERIC_KIND


def generic_command_bindings(operation, request):
    """Command digests re-derived from the frozen generic SimIR (the same sections canonical commands bind)."""
    return command_bindings(operation, request.simir, strict=False)


def generic_observation(result):
    """Observed invocation facts of one legacy generic result; nothing is inferred from ``success``.

    ``launch_attempted`` alone proves a dispatch attempt, not a completed
    solver. ``process_returned`` is True only when the solve process record
    shows a non-timed-out integer exit, and terminal report evidence counts
    only when the facade hashed the live run report. Flags are read literally;
    a missing flag is False.
    """
    result = result if isinstance(result, dict) else {}
    process = _get(result, "process", "solve")
    process = process if isinstance(process, dict) else None
    hashes = result.get("hashes") if isinstance(result.get("hashes"), dict) else {}
    failure = result.get("failure") if isinstance(result.get("failure"), dict) else {}
    returncode = None if process is None else process.get("returncode")
    timed_out = None if process is None else process.get("timed_out") is True
    observed = {"launch_attempted": result.get("launch_attempted") is True,
                "process_record": process is not None,
                "process_returned": None if process is None else (timed_out is False and type(returncode) is int),
                "process_timed_out": timed_out,
                "returncode": returncode if type(returncode) is int else None,
                "run_report_evidence_retained": isinstance(hashes.get("solve_run_report"), dict)}
    for name in ("preflight_verified", "operational_completion_observed", "solver_api_completion_observed",
                 "artifact_integrity_observed", "solver_execution_verified", "artifacts_verified",
                 "convergence_verified", "result_semantics_verified", "license_checkout_verified"):
        observed[name] = result.get(name) is True
    observed.update(legacy_stage=result.get("stage") if isinstance(result.get("stage"), str) else None,
                    legacy_success=result.get("success") is True,
                    failure_category=failure.get("category") if isinstance(failure.get("category"), str) else None)
    return observed


def _process_keys(rows):
    return {(row.get("process_id"), row.get("creation_time")) for row in rows if isinstance(row, dict)}


def generic_native_release_verified(report):
    """The generated runner's Desktop release contract, re-read from the generic report.

    True only when the release names this run, refreshed the creation-bound
    roster, saw every owned process exit, closed the loopback listener and left
    the baseline untouched (the facts the facade's live validator requires).
    False for an attempted release that fails any of them; None when no
    attempted release is recorded. A ``constructor_cleanup`` record alone never
    satisfies this contract.
    """
    report = report if isinstance(report, dict) else {}
    release = report.get("release_desktop")
    if not isinstance(release, dict) or release.get("attempted") is not True:
        return None
    ownership = report.get("process_ownership") if isinstance(report.get("process_ownership"), dict) else {}
    owned, states = ownership.get("owned_processes"), release.get("owned_process_states")
    post, baseline = release.get("post_aedt_processes"), ownership.get("baseline_aedt_processes")
    run_id = report.get("run_id")
    try:
        verified = (run_id is not None and release.get("run_id") == run_id and ownership.get("run_id") == run_id
                    and all(release.get(name) is True for name in (
                        "api_release_returned_true", "success", "owned_process_exit_verified",
                        "owned_processes_exit_verified", "ownership_refresh_verified",
                        "grpc_listener_closed_verified", "baseline_processes_untouched"))
                    and release.get("unexpected_new_processes") in ([], ())
                    and all(release.get(name) is None for name in (
                        "grpc_listener_inventory_error", "post_process_inventory_error", "ownership_refresh_error"))
                    and isinstance(owned, list) and bool(owned) and isinstance(states, list)
                    and isinstance(post, list) and isinstance(baseline, list)
                    and baseline == report.get("baseline_aedt_processes")
                    and release.get("pre_release_owned_processes") == owned
                    and len(states) == len(owned) and _process_keys(states) == _process_keys(owned)
                    and all(isinstance(row, dict) and row.get("state") == "exited" for row in states)
                    and _process_keys(post) == _process_keys(baseline))
    except TypeError:
        verified = False
    return bool(verified)


def generic_cleanup_observation(result):
    """Release facts of one generic result, read only from its own retained generic report.

    ``native_session_release`` is recorded only after the full release contract
    above verified. The generic runner's timeout cleanup is a best-effort
    ``taskkill`` of its owned PID tree, not a private Job observed empty, so
    ``supervisor_job_release`` and ``host_job_release`` stay None: native
    acknowledgement is not proof that every descendant process is gone.
    Canonical host siblings beside the run root are never consulted.
    """
    report = _get(result, "runner_report", "solve")
    report = report if isinstance(report, dict) else None
    verified = None if report is None else generic_native_release_verified(report)
    if verified is True:
        basis = "native_release_contract_verified"
    elif verified is False:
        basis = "native_release_contract_failed"
    elif report is not None and isinstance(report.get("constructor_cleanup"), dict):
        basis = "constructor_cleanup_retained_unverified"
    else:
        basis = "unobserved"
    return {"native_release": basis, "owned_process_tree": "unobserved_no_private_job",
            "record": cleanup_record(native_session_release=verified)}


def generic_cleanup_evidence(result, run_root=None):
    """Cleanup strategy of generic commands; ``run_root`` is deliberately never read."""
    return generic_cleanup_observation(result)["record"]


def _generic_failure_code(category):
    if category in _GENERIC_INVALID_INPUT_CATEGORIES:
        return ErrorCode.INVALID_INPUT
    if category in _GENERIC_OWNERSHIP_CATEGORIES:
        return ErrorCode.OWNERSHIP_MISMATCH
    if category in _GENERIC_IO_CATEGORIES:
        return ErrorCode.IO
    return ErrorCode.NATIVE_FAILURE


def _generic_payload(request, stage, result, observed, *, evidence_only):
    result = result if isinstance(result, dict) else {}
    observation = generic_cleanup_observation(result)
    return {GENERIC_PAYLOAD_KEY: {
        "schema": GENERIC_PROVENANCE_SCHEMA, "kind": GENERIC_KIND, "stage": stage, "skill_key": request.skill_key,
        "execution_id": request.execution_id, "request_sha256": request.identity(),
        "backend_run_id": _identifier_or_none(result.get("run_id")), "observed": observed,
        "qualification": {"evidence_only": evidence_only, "fresh_solve_receipt": False, "production_artifacts": 0,
                          "scientific_success": False, "convergence_verified": False},
        "cleanup_observation": {key: value for key, value in observation.items() if key != "record"},
        "unsupported": list(_GENERIC_UNSUPPORTED)}}


def reply_for_generic_result(command, result, *, request, stage, run_root=None):
    """Classify one legacy generic result into the closed reply contract.

    Prepare: accepted preparation (``preflight_verified``) is ``plan_only`` /
    ``not_run``; nothing else is. Solve: the facade's deliberately unqualified
    accepted outcome (``solve_completed_unverified`` with operational and
    solver-API completion, artifact integrity and ``convergence_unverified``)
    stays an attempted ``fresh_solve`` with ``failed`` native status, its
    invocation facts recorded, never ``completed``, never a receipt and with
    zero admitted artifacts. A failure before ``launch_attempted`` is
    ``not_run`` (no native invocation); a returned process that exited nonzero
    or whose retained evidence was rejected is ``failed``; a timeout, a lost
    process record or an exit without retained terminal evidence is ``unknown``
    and blocks the key. A legacy ``success: true`` at the solve stage is never
    promoted. Canonical host files are never consulted, so an executed generic
    run is never called ``not_run`` merely because they are absent.
    """
    require(isinstance(request, GenericSimirRequest), ErrorCode.INVALID_INPUT, "Generic classification needs its request")
    require(stage in GENERIC_STAGES and command.operation is _GENERIC_STAGE_OPERATIONS[stage],
            ErrorCode.PROTOCOL_MISMATCH, "Generic stage and command operation differ")
    if not isinstance(result, dict):
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH, "Generic executor returned no result mapping",
                              NativeStatus.UNKNOWN)
    observed = generic_observation(result)
    execution_id, run_dir = result.get("execution_id"), result.get("run_dir")
    bound = ((execution_id is None or execution_id == request.execution_id)
             and (run_dir is None or run_root is None or same_root(run_dir, run_root)))
    failure = result.get("failure") if isinstance(result.get("failure"), dict) else {}
    category = observed["failure_category"]
    message = (category + ": " + str(failure.get("message")) if category else
               str(result.get("message") or result.get("stage") or "Generic HFSS request failed"))[:4096]
    payload = _generic_payload(request, stage, result, observed, evidence_only=False)
    run_id = _identifier_or_none(execution_id)
    if not bound:
        status = NativeStatus.UNKNOWN if stage == "solve" and observed["launch_attempted"] else NativeStatus.NOT_RUN
        return failure_reply(command, ErrorCode.OWNERSHIP_MISMATCH,
                              "Generic result names another execution or run root; it is not bound to this command",
                              status, payload=payload)
    if stage == "prepare":
        prepared = (result.get("success") is True and result.get("stage") == _GENERIC_PREPARED_STAGE
                    and observed["preflight_verified"] and not observed["launch_attempted"]
                    and not observed["solver_execution_verified"] and not observed["operational_completion_observed"])
        if prepared:
            return Reply(request_id=command.request_id, operation=Operation.PREPARE,
                         execution_kind=ExecutionKind.PLAN_ONLY, native_status=NativeStatus.NOT_RUN,
                         payload={"stage": _GENERIC_PREPARED_STAGE, "run_dir": str(run_dir), **payload})
        if result.get("success") is True:
            return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH,
                                  "Generic preparation reported an unexpected success shape; it is not accepted",
                                  NativeStatus.NOT_RUN, payload=payload)
        return failure_reply(command, _generic_failure_code(category), message, NativeStatus.NOT_RUN, payload=payload)
    if result.get("success") is True:
        return failure_reply(command, ErrorCode.PROTOCOL_MISMATCH,
                              "Generic compatibility results cannot report a completed fresh solve; the result is "
                              "not promoted", NativeStatus.FAILED if observed["launch_attempted"] else NativeStatus.NOT_RUN,
                              run_id=run_id, payload=payload)
    if not observed["launch_attempted"]:
        # Failed admission: binding, authorization, translation or license refused before any native dispatch.
        return failure_reply(command, _generic_failure_code(category), message, NativeStatus.NOT_RUN, run_id=run_id,
                              payload=payload)
    accepted = (all(result.get(name) == value for name, value in _GENERIC_ACCEPTED_FLAGS.items())
                and category == _GENERIC_ACCEPTED_CATEGORY and observed["process_returned"] is True
                and observed["run_report_evidence_retained"] and isinstance(result.get("artifact_evidence"), dict)
                and bool(result["artifact_evidence"]))
    if accepted:
        return Reply(request_id=command.request_id, operation=Operation.SOLVE_FRESH,
                     execution_kind=ExecutionKind.FRESH_SOLVE, native_status=NativeStatus.FAILED, run_id=run_id,
                     payload=_generic_payload(request, stage, result, observed, evidence_only=True),
                     error={"code": ErrorCode.NATIVE_FAILURE.value,
                            "message": "Generic HFSS run completed its API workflow and retained evidence, but solver "
                                       "execution, convergence and result semantics remain unverified "
                                       "(convergence_unverified); no production artifact is admitted"})
    if observed["process_returned"] is True and (observed["returncode"] != 0 or observed["run_report_evidence_retained"]):
        # The native attempt returned and was rejected (nonzero exit or refused evidence); nothing is promoted.
        return failure_reply(command, _generic_failure_code(category), message, NativeStatus.FAILED, run_id=run_id,
                              payload=payload)
    return failure_reply(command, ErrorCode.UNKNOWN_COMPLETION,
                          "Generic native outcome unknown after launch (" + message + "); the owned run root keeps "
                          "its evidence and this key stays blocked; no reviewed generic recovery reader exists",
                          NativeStatus.UNKNOWN, run_id=run_id, payload=payload)


def _generic_classifier(request, stage):
    return lambda command, result, run_root: reply_for_generic_result(command, result, request=request, stage=stage,
                                                                      run_root=run_root)


def reply_for_exception(command, error, *, run_root=None, cancelled=False):
    """Classify a managed-host exception. Possible native work becomes unknown."""
    if cancelled or isinstance(error, InterruptedError):
        return failure_reply(command, ErrorCode.CANCELLED, str(error) or "Cancelled", NativeStatus.CANCELLED,
                              payload=cancellation_observation(run_root) if run_root is not None else None)
    if command.operation in NATIVE_OPERATIONS and run_root is not None and Path(run_root).exists():
        return failure_reply(command, ErrorCode.UNKNOWN_COMPLETION,
                              "Native outcome unknown after host failure (" + type(error).__name__ + ": "
                              + str(error)[:2048] + "); reconcile before any retry", NativeStatus.UNKNOWN)
    if isinstance(error, HfssApiError):
        code = error.code
    elif isinstance(error, OSError):
        code = ErrorCode.IO
    elif isinstance(error, (ValueError, TypeError, KeyError)):
        code = ErrorCode.INVALID_INPUT
    else:
        code = ErrorCode.NATIVE_FAILURE
    return failure_reply(command, code, str(error) or type(error).__name__, NativeStatus.NOT_RUN)


def inspect_run(run_root):
    """Read-only owner and outcome inspection of one managed run root.

    Missing or conflicting ownership is a typed error; nothing is repaired,
    launched, released or promoted.
    """
    root = Path(run_root)
    require(root.is_absolute(), ErrorCode.INVALID_INPUT, "Inspection requires an absolute run root")
    evidence = root / "evidence"
    report_path, manifest_path = evidence / "hfss-run-report.yaml", evidence / "hfss-output-manifest.yaml"
    outcome_path, release_path = evidence / "canonical-host-outcome.yaml", host_stage(root) / "host-release.yaml"
    require(report_path.is_file() or release_path.is_file(), ErrorCode.INVALID_INPUT,
            "Not an owned HFSS run root: no native report or managed host release")
    report, report_raw = _read_evidence(report_path) if report_path.is_file() else ({}, None)
    manifest, manifest_raw = _read_evidence(manifest_path) if manifest_path.is_file() else (None, None)
    outcome, _ = _read_evidence(outcome_path) if outcome_path.is_file() else ({}, None)
    release, _ = _read_evidence(release_path) if release_path.is_file() else ({}, None)
    for value, name in ((report, "native report"), (outcome, "host outcome"), (release, "host release")):
        require(isinstance(value, dict), ErrorCode.PROTOCOL_MISMATCH, name + " must be a mapping")
    sealed = {}
    for name, raw in (("run_report", report_raw), ("output_manifest", manifest_raw)):
        pin = _get(outcome, "terminal_artifacts", name)
        if isinstance(pin, dict) and raw is not None:
            require(hashlib.sha256(raw).hexdigest() == pin.get("sha256") and len(raw) == pin.get("byte_count"),
                    ErrorCode.OWNERSHIP_MISMATCH, "Inspected " + name + " differs from its sealed terminal identity")
            sealed[name] = True
    owners = {value for value in (report.get("run_id"), _get(manifest, "run_id"), outcome.get("run_id"),
                                  _get(report, "process_ownership", "run_id"), _get(report, "release_desktop", "run_id"))
              if value is not None}
    require(len(owners) <= 1, ErrorCode.OWNERSHIP_MISMATCH, "Run evidence names conflicting native owners")
    run_id = next(iter(owners), None)
    ownership = report.get("process_ownership") if isinstance(report.get("process_ownership"), dict) else {}
    summary = {"schema": INSPECTION_SCHEMA, "run_root": str(root), "run_id": run_id,
               "status": report.get("status"), "stage": report.get("stage"), "success": report.get("success") is True,
               "terminal_sealed": bool(sealed) and _get(outcome, "terminal_artifacts", "verified") is True,
               "host_accepted": outcome.get("accepted") is True,
               "supervisor_process_release_verified": _flag(outcome.get("process_release_verified"))}
    if report:
        summary["execution"] = selection.classify_execution(report, host_accepted=outcome.get("accepted") is True)
        if run_id is not None:
            summary["production"] = selection.plan_production_exports(
                report, family=None, run_id=run_id, run_root=root, manifest=manifest).receipt()
    summary["ownership"] = {"transport": ownership.get("transport"),
                            "endpoint_kind": _get(ownership, "grpc_listener_endpoint", "kind"),
                            "bind_scope": _get(ownership, "grpc_listener_endpoint", "bind_scope"),
                            "process_id": _get(ownership, "process", "process_id"),
                            "creation_time": _get(ownership, "process", "creation_time"),
                            "lease": ownership.get("session_lease")}
    summary["native_cleanup"] = (report.get("native_cleanup") if isinstance(report.get("native_cleanup"), dict)
                                 else transport.cleanup_receipt(report.get("release_desktop"))
                                 if isinstance(report.get("release_desktop"), dict) else None)
    summary["host_release"] = {key: release.get(key) for key in ("exitCode", "timedOut", "processReleaseVerified",
                                                                  "jobTerminationPerformed")} if release else None
    # The host's admitted outcome stays distinct from the native report: a
    # failed outer lifecycle is retained even when native work completed.
    summary["host_result"] = None
    if (host_stage(root) / "result.yaml").is_file():
        envelope, _ = _read_evidence(host_stage(root) / "result.yaml")
        admitted = envelope.get("result") if isinstance(envelope, dict) else None
        if isinstance(envelope, dict) and envelope.get("schema") == result_transport.REFERENCE_SCHEMA:
            # Declared metadata only; the payload is admitted through the host's
            # terminal digest or the sealed-release recovery path.
            admitted = result_transport.reference_summary(envelope)
        if isinstance(admitted, dict):
            summary["host_result"] = {key: admitted.get(key) for key in (
                "success", "stage", "message", "execution_id", "execution_kind", "solver_execution_verified",
                "retained_solution_export_verified")}
    return summary


def recover_outcome(command, run_root, *, bound):
    """Canonical read-only recovery of one owned native command's outcome.

    Shared by :meth:`HfssSession.reconcile` and the Rust client's typed
    recovery inspection: one inspection, managed-host request binding,
    ``result_transport.recover`` admission, classification and cleanup-fact
    path. Nothing is launched, released or written. ``command`` must be the
    actual original reserved command: the managed host request at ``root``
    must carry exactly its API command identity (session, operation key,
    original request id), and ``bound(request, root)`` then raises unless the
    request is this command's exact reserved request by content. A root
    without a host request, or whose request carries no identity, is never
    recovered (inspection stays read-only and unaffected). Returns ``(reply,
    evidence)``. The reply answers ``command`` itself. It is never success
    without a host-admitted result, and it carries the release facts observed
    at the root. Completion, cleanup, IPC reaping and numerical qualification
    stay separate facts.
    """
    require(isinstance(command, Command) and command.operation in NATIVE_OPERATIONS, ErrorCode.INVALID_INPUT,
            "Recovery needs the original native command")
    root = Path(run_root)
    require(root.is_absolute(), ErrorCode.INVALID_INPUT, "Recovery requires an absolute run root")
    inspection = inspect_run(root)
    require(inspection["terminal_sealed"] or _get(inspection, "host_release", "processReleaseVerified") is True,
            ErrorCode.UNKNOWN_COMPLETION, "Native outcome is still unknown: no sealed or released evidence")
    request = _host_request(root)
    require(request is not None, ErrorCode.OWNERSHIP_MISMATCH,
            "No managed host request binds this run root to an API command; a pinned or foreign run cannot be recovered")
    require(same_root(request.get("run_root"), root), ErrorCode.OWNERSHIP_MISMATCH,
            "Managed host request at this run root belongs to another command")
    _require_host_identity(request, command)
    bound(request, root)
    result = absent = recovery = None
    try:
        # Recover only a result the managed host admitted and sealed for
        # this exact request and run root. Native files alone are insufficient.
        envelope, recovery = result_transport.recover(root)
        result = envelope["result"]
    except HfssApiError as exc:
        if exc.code not in result_transport.NOT_ADMITTED:
            raise
        absent = exc.message
    diagnostic = request.get("diagnostic")
    if not isinstance(result, dict):
        reply = failure_reply(command, ErrorCode.NATIVE_FAILURE,
                              "Owned run ended without an admitted host result (" + str(absent)
                              + "); evidence is retained", NativeStatus.FAILED, run_id=inspection["run_id"])
    elif diagnostic is not None:
        reply = reply_for_terminal_extraction(command, result, run_root=root, operation=_get(diagnostic, "operation"))
    else:
        reply = _source_classifier(request["simir"], command.operation, _declared_auxiliary(request["simir"]))(
            command, result, root)
    require(reply.run_id is None or inspection["run_id"] is None or reply.run_id == inspection["run_id"],
            ErrorCode.OWNERSHIP_MISMATCH, "Host result names another native run than its retained evidence")
    # The recovered record carries the release facts observed at this root.
    reply = with_cleanup(reply, cleanup_evidence(result, root, inspection=inspection))
    return reply, {"run_root": str(root), "inspection": _digest(inspection, strict=False), "host_recovery": recovery}


def _scope_binding(scope):
    """Content check of the host request against a Python ledger scope: run root, request identity, diagnostic.

    :func:`recover_outcome` has already required the request's exact API
    command identity; this binds the content the reservation scope recorded.
    """
    def bound(request, root):
        require(ledger_scope(root, request["simir"], diagnostic=request.get("diagnostic")) == scope,
                ErrorCode.OWNERSHIP_MISMATCH, "Managed host request at this run root belongs to another command")
    return bound


def _reservation_binding(command, binding):
    """Content check of the host request against a Rust reservation scope.

    The request must carry the complete reserved plan identity (physical,
    source, output scope, numerics, request, environment) and the command's
    own digests. An extraction must also name its reserved original run root.
    The Rust client requests no typed diagnostic. The exact API command
    identity was already required by :func:`recover_outcome` from the original
    command the Rust reservation restored.
    """
    def bound(request, root):
        simir = request["simir"]
        try:
            digests = command_bindings(command.operation, simir, strict=False)
            matches = (request.get("diagnostic") is None
                       and plan_identity(simir, strict=False) == binding["plan_identity"]
                       and all(getattr(command, name) == value for name, value in digests.items())
                       and (command.operation is not Operation.EXTRACT
                            or Path(extraction_source(simir)).resolve()
                            == Path(binding["original_run_root"]).resolve()))
        except (HfssApiError, OSError, TypeError, ValueError):
            matches = False
        require(matches, ErrorCode.OWNERSHIP_MISMATCH, "Managed host request at this run root belongs to another command")
    return bound


def recovery_inspection(payload, *, session_id):
    """Typed read-only recovery inspection requested by the Rust client.

    ``payload["recover"]`` names the original native command and the scope its
    durable reservation bound. The answer embeds :func:`recover_outcome`'s
    reply to that original command and its evidence. The caller resolves only
    its own ledger entry from it. Nothing here can name code or start native
    work, and no success is accepted from the caller.
    """
    request = payload.get("recover")
    require(isinstance(request, dict) and set(request) == _RECOVERY_REQUEST_KEYS
            and request["schema"] == RECOVERY_REQUEST_SCHEMA, ErrorCode.INVALID_INPUT,
            "Recovery request fields differ from " + RECOVERY_REQUEST_SCHEMA)
    command = Command.from_mapping(request["command"])
    require(command.session_id == session_id, ErrorCode.OWNERSHIP_MISMATCH, "Recovery names a command of another session")
    require(command.operation in NATIVE_OPERATIONS, ErrorCode.INVALID_INPUT,
            "Only native commands have native evidence to recover")
    binding = request["binding"]
    require(isinstance(binding, dict) and set(binding) == _RECOVERY_BINDING_KEYS
            and isinstance(binding["plan_identity"], dict), ErrorCode.INVALID_INPUT,
            "Recovery binding names the reserved run root, original run root and plan identity")
    run_root = payload.get("run_root")
    require(isinstance(run_root, str) and os.path.isabs(run_root) and isinstance(binding["run_root"], str)
            and same_root(binding["run_root"], run_root), ErrorCode.OWNERSHIP_MISMATCH,
            "Recovery run root is not the run root reserved for this operation")
    reply, evidence = recover_outcome(command, run_root, bound=_reservation_binding(command, binding))
    return {"schema": RECOVERY_SCHEMA, "operation_key": command.operation_key, "reply": reply.to_mapping(),
            "evidence": evidence}


@dataclass(frozen=True)
class PreparedSession:
    """Validated plan plus a frozen copy of its SimIR; no native session is held."""
    session_id: str
    plan: dict
    simir: dict
    preflight: dict | None = None


@dataclass(frozen=True)
class Outcome:
    """A native command's reply, its distinct receipt type and the host result.

    A retry answered from the ledger carries the receipt only when this session
    minted it; a restarted session gets ``receipt=None``, never a new receipt.
    ``replayed`` marks an answer taken from the ledger without an executor call.
    """
    reply: Reply
    receipt: object = None
    result: dict | None = None
    replayed: bool = False


_NativeOutcome = namedtuple("_NativeOutcome", "reply result error replayed")


def managed_host_executor(simir, run_root, *, allow_launch, timeout_seconds, log, progress, cancellation,
                          diagnostic=None, api_command_identity=None):
    """The registered managed host (or the developer pin), without re-entering this client.

    ``api_command_identity`` is the dispatching command's exact original
    identity, carried as data into the managed host request; the developer pin
    has no host stage and never receives it.
    """
    from metaclaw_hfss.runtime import design_host
    extra = {} if diagnostic is None else {"diagnostic": diagnostic}
    if api_command_identity is not None:
        extra["api_command_identity"] = api_command_identity
    return design_host._dispatch_registered_or_pinned(
        simir, run_root, allow_launch=allow_launch, timeout_seconds=timeout_seconds, log=log,
        progress=progress, cancellation=cancellation, **extra)


class HfssSession:
    """Serialized owner of one client session's commands.

    The vendor process is a serialized actor: one command executes at a time
    and a concurrent command is refused, never interleaved. ``cancel`` is the
    only call admitted while a command is in flight. Close is explicit. A
    restarted owner reopens the same ``session_id`` and ``ledger_root``.
    """

    def __init__(self, *, session_id=None, ledger_root=None, executor=None, generic_executor=None):
        # ``generic_executor`` is the facade's pinned private generic executor
        # (a local constructor dependency); only :meth:`run_generic` uses it.
        self.session_id = session_id or new_identifier("hfss-session")
        self._ledger = OperationLedger(ledger_root)
        self._executor = executor or managed_host_executor
        self._generic_executor = generic_executor
        self._command_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._solve_counter = 0
        self._in_flight = None
        self._history = []
        self._receipts = {}

    # -- pure operations -------------------------------------------------
    def capabilities(self):
        return self._pure(Operation.CAPABILITIES, None, capabilities)

    def plan(self, simir, *, timeout_seconds=3600, rebuild=True):
        return self._pure(Operation.PLAN, "simir.json", lambda: plan(simir, timeout_seconds=timeout_seconds,
                                                                    rebuild=rebuild))

    def classify_reuse(self, old_plan, new_plan):
        return self._pure(Operation.CLASSIFY_REUSE, "plans.json", lambda: classify_reuse(old_plan, new_plan))

    def inspect(self, run_root):
        return self._pure(Operation.INSPECT, "run-root.json", lambda: inspect_run(run_root))

    # -- owned native operations -----------------------------------------
    def prepare(self, simir, *, timeout_seconds=3600, preflight_root=None, log=None, progress=None):
        """Validate and freeze a request; optionally run the no-launch bound preflight."""
        planned = plan(simir, timeout_seconds=timeout_seconds)
        frozen = copy.deepcopy(simir)
        if preflight_root is None:
            reply = self._pure(Operation.PREPARE, HOST_REQUEST_REF, lambda: {"plan": planned, "preflight": None})
            return reply, PreparedSession(self.session_id, planned, frozen)
        command = self._command(Operation.PREPARE, payload_ref=HOST_REQUEST_REF)
        native = self._native(command, preflight_root, frozen, allow_launch=False, timeout_seconds=timeout_seconds,
                              log=log, progress=progress, scope=ledger_scope(preflight_root, frozen))
        if native.error is not None:
            raise native.error
        prepared = PreparedSession(self.session_id, planned, frozen,
                                   preflight=native.result if native.reply.succeeded else None)
        return native.reply, prepared

    def solve_fresh(self, prepared, *, run_root, operation_key=None, timeout_seconds=None, log=None, progress=None):
        """New native propagation/backsolve with a new run identity; never cached."""
        require(isinstance(prepared, PreparedSession) and prepared.session_id == self.session_id,
                ErrorCode.OWNERSHIP_MISMATCH, "Prepared state belongs to another session")
        require(prepared.plan["operation"] == Operation.SOLVE_FRESH.value, ErrorCode.UNSUPPORTED,
                "Retained-solution export requests use extract(), never solve_fresh()")
        require(plan_identity(prepared.simir) == prepared.plan["identity"], ErrorCode.INVALID_INPUT,
                "Prepared SimIR changed after planning")
        command = self._command(Operation.SOLVE_FRESH, operation_key=operation_key, payload_ref=HOST_REQUEST_REF,
                                **command_bindings(Operation.SOLVE_FRESH, prepared.simir))
        native = self._native(command, run_root, prepared.simir, allow_launch=True,
                              timeout_seconds=timeout_seconds or prepared.plan["timeout_seconds"], log=log,
                              progress=progress, fresh_root=True, scope=ledger_scope(run_root, prepared.simir))
        receipt = None
        if native.reply.native_status is NativeStatus.COMPLETED and native.error is None:
            with self._state_lock:
                # A retry is answered from the ledger: no new solve, counter or receipt.
                receipt = self._receipts.get(command.operation_key)
                if receipt is None and not native.replayed:
                    self._solve_counter += 1
                    receipt = FreshSolveReceipt(self.session_id, command.request_id, command.operation_key,
                                                native.reply.run_id, str(Path(run_root).resolve()),
                                                self._solve_counter, native.reply.artifacts)
                    self._receipts[command.operation_key] = receipt
        return Outcome(native.reply, receipt, native.result)

    def extract(self, solution, simir, *, run_root, operation_key=None, timeout_seconds=3600, log=None,
                progress=None):
        """Extraction from a retained original solve; returns an ExtractionReceipt link.

        Declared auxiliary diagnostics are classified separately in the reply's
        ``execution_ownership``; their Analyze calls never become extraction.
        """
        require(isinstance(solution, FreshSolveReceipt), ErrorCode.UNSUPPORTED,
                "Extraction requires the original fresh-solve receipt; extraction chains are not admitted")
        source = extraction_source(simir)
        require(source is not None and Path(source).resolve() == Path(solution.run_root).resolve(),
                ErrorCode.OWNERSHIP_MISMATCH, "Extraction request is not bound to the identified original solve")
        planned = plan(simir, timeout_seconds=timeout_seconds)
        command = self._command(Operation.EXTRACT, operation_key=operation_key, payload_ref=HOST_REQUEST_REF,
                                **command_bindings(Operation.EXTRACT, simir))
        native = self._native(command, run_root, copy.deepcopy(simir), allow_launch=True,
                              timeout_seconds=timeout_seconds, log=log, progress=progress, fresh_root=True,
                              scope=ledger_scope(run_root, simir),
                              classify=_result_classifier(planned["auxiliary_native_work"]))
        receipt = None
        if native.reply.native_status is NativeStatus.COMPLETED and native.error is None:
            if native.reply.original_solve_id != solution.solve_id:
                raise HfssApiError(ErrorCode.OWNERSHIP_MISMATCH,
                                   "Extraction run names another original solve; receipt withheld")
            with self._state_lock:
                receipt = self._receipts.get(command.operation_key)
                if receipt is None and not native.replayed:
                    receipt = ExtractionReceipt(
                        self.session_id, command.request_id, command.operation_key, native.reply.run_id,
                        str(Path(run_root).resolve()), native.reply.original_solve_id, native.reply.artifacts,
                        auxiliary_fresh_analyze_calls=_get(native.reply.payload, "execution_ownership",
                                                           "fresh_auxiliary_analyze_calls") or 0)
                    self._receipts[command.operation_key] = receipt
        return Outcome(native.reply, receipt, native.result)

    def extract_retained_terminals(self, simir, operation, *, run_root, operation_key=None, timeout_seconds=3600,
                                   log=None, progress=None):
        """Typed EXTRACT subtype: saved auxiliary terminal fields of one owner.

        The managed host captures the identified auxiliary owner's closed
        two-design project, sealed report, trace-rank record and native profile;
        the bound worker reopens a new owned copy and calls the physics helper.
        It never calls Analyze, never yields production RF and is never a fresh
        solve. ``simir`` is the frozen physical request; its scene and candidate
        must equal the owner's bound capture.
        """
        operation = terminal_operation(operation)
        require(_retained_export(simir) is None, ErrorCode.UNSUPPORTED,
                "Saved-terminal extraction captures its own auxiliary owner; the request cannot name a retained export")
        planned = plan(simir, timeout_seconds=timeout_seconds)
        require(planned["family"] == "antenna_scene" and planned["resources"]["policy"] == "isolated_readonly_dso_v1",
                ErrorCode.UNSUPPORTED, "Saved-terminal extraction requires an isolated antenna scene request")
        diagnostic = {"schema": DIAGNOSTIC_SCHEMA, "subtype": TERMINAL_SUBTYPE, "operation": operation}
        command = self._command(Operation.EXTRACT, operation_key=operation_key, payload_ref=HOST_REQUEST_REF,
                                **command_bindings(Operation.EXTRACT, simir))
        native = self._native(command, run_root, copy.deepcopy(simir), allow_launch=True,
                              timeout_seconds=timeout_seconds, log=log, progress=progress, fresh_root=True,
                              scope=ledger_scope(run_root, simir, diagnostic=diagnostic), diagnostic=diagnostic,
                              classify=_terminal_classifier(operation))
        receipt = None
        if native.reply.native_status is NativeStatus.COMPLETED and native.error is None:
            with self._state_lock:
                receipt = self._receipts.get(command.operation_key)
                if receipt is None and not native.replayed:
                    receipt = ExtractionReceipt(self.session_id, command.request_id, command.operation_key,
                                                native.reply.run_id, str(Path(run_root).resolve()),
                                                native.reply.original_solve_id, (), subtype=TERMINAL_SUBTYPE)
                    self._receipts[command.operation_key] = receipt
        return Outcome(native.reply, receipt, native.result)

    def extract_retained_adaptive_pass(self, simir, *, run_root, operation_key=None, timeout_seconds=3600, log=None,
                                       progress=None):
        """Typed EXTRACT subtype: one saved adaptive pass of a terminal original owner.

        The frozen request names the original run, its snapshot receipt and the
        completed pass in ``hfss_numerics.retained_export``; no fresh-solve
        receipt exists or is forged for a donor whose final Analyze did not
        complete. The managed host captures the donor's bound source, terminal
        report and the stable snapshot copy as data; the bound worker stages a
        create-only owned copy, verifies the original model readback and reads
        ``study_design : LastAdaptive`` at 60 GHz. Never Analyze, never
        production RF, never a fresh solve or timing evidence.
        """
        operation = adaptive_pass_operation(simir)
        planned = plan(simir, timeout_seconds=timeout_seconds)
        require(planned["family"] == "antenna_scene" and planned["operation"] == Operation.EXTRACT.value
                and planned["resources"]["policy"] == "isolated_readonly_dso_v1"
                and planned["auxiliary_native_work"] == [], ErrorCode.UNSUPPORTED,
                "Retained adaptive-pass extraction requires an isolated antenna extraction request without "
                "auxiliary native work")
        diagnostic = {"schema": DIAGNOSTIC_SCHEMA, "subtype": ADAPTIVE_PASS_SUBTYPE, "operation": operation}
        command = self._command(Operation.EXTRACT, operation_key=operation_key, payload_ref=HOST_REQUEST_REF,
                                **command_bindings(Operation.EXTRACT, simir))
        # The typed request already travels inside the frozen SimIR, so the
        # managed host request carries no separate diagnostic; the ledger scope
        # binds the diagnostic identity to this key beside the request identity.
        native = self._native(command, run_root, copy.deepcopy(simir), allow_launch=True,
                              timeout_seconds=timeout_seconds, log=log, progress=progress, fresh_root=True,
                              scope=ledger_scope(run_root, simir, diagnostic=diagnostic),
                              classify=_adaptive_pass_classifier(operation))
        receipt = None
        if native.reply.native_status is NativeStatus.COMPLETED and native.error is None:
            if native.reply.original_solve_id != operation["original_native_run_id"]:
                raise HfssApiError(ErrorCode.OWNERSHIP_MISMATCH,
                                   "Retained adaptive-pass run names another original owner; receipt withheld")
            with self._state_lock:
                receipt = self._receipts.get(command.operation_key)
                if receipt is None and not native.replayed:
                    receipt = ExtractionReceipt(self.session_id, command.request_id, command.operation_key,
                                                native.reply.run_id, str(Path(run_root).resolve()),
                                                native.reply.original_solve_id, (), subtype=ADAPTIVE_PASS_SUBTYPE)
                    self._receipts[command.operation_key] = receipt
        return Outcome(native.reply, receipt, native.result)

    def cancel(self):
        """Request cancellation of this session's in-flight owned command only.

        An in-flight command whose executor has no cooperative cancellation
        (the generic compatibility route) is reported as not cancellable:
        nothing is signalled and no process is claimed stopped.
        """
        with self._state_lock:
            in_flight = self._in_flight
        command = Command(request_id=new_identifier("hfss-request"), operation_key=new_identifier("hfss-operation"),
                          operation=Operation.CANCEL, session_id=self.session_id)
        payload = {"schema": CANCELLATION_SCHEMA, "requested": False, "acknowledged": None, "stopped": None,
                   "cleaned": None, "target_request_id": None}
        if in_flight is None:
            return Reply(request_id=command.request_id, operation=Operation.CANCEL,
                         execution_kind=ExecutionKind.SOFTWARE_DIAGNOSTIC, native_status=NativeStatus.NOT_RUN,
                         payload=payload, error={"code": ErrorCode.INVALID_INPUT.value,
                                                 "message": "No cancellable owned native command is in flight"})
        if in_flight["cancellation"] is None:
            payload.update(target_request_id=in_flight["request_id"])
            return Reply(request_id=command.request_id, operation=Operation.CANCEL,
                         execution_kind=ExecutionKind.SOFTWARE_DIAGNOSTIC, native_status=NativeStatus.NOT_RUN,
                         payload=payload, error={"code": ErrorCode.UNSUPPORTED.value,
                                                 "message": "The in-flight command runs without cooperative "
                                                            "cancellation; nothing was signalled or stopped"})
        in_flight["cancellation"].set()
        payload.update(requested=True, target_request_id=in_flight["request_id"])
        return Reply(request_id=command.request_id, operation=Operation.CANCEL,
                     execution_kind=ExecutionKind.SOFTWARE_DIAGNOSTIC, native_status=NativeStatus.NOT_RUN,
                     payload=payload)

    def reconcile(self, operation_key, run_root, *, command=None):
        """Close an unknown operation from released or sealed evidence at its reserved run root.

        The run root must be the one reserved with the key, and the managed
        host request found there must carry this exact original command's API
        identity and be its exact request by content. ``command`` is required
        only when the key was reserved by another process; it must equal the
        original command identity the reservation recorded (session, key and
        original request id, never a retry's). A reservation without that
        recorded identity cannot gain a new ownership claim. The outcome comes
        from :func:`recover_outcome`, the same path the Rust client's recovery
        inspection uses; a mismatch leaves the key unknown.
        """
        if command is None:
            with self._state_lock:
                command = next((entry["command"] for entry in reversed(self._history)
                                if entry["command"].operation_key == operation_key), None)
        require(isinstance(command, Command) and command.operation_key == operation_key
                and command.operation in NATIVE_OPERATIONS, ErrorCode.INVALID_INPUT,
                "Reconciliation needs the original native command for this operation key")
        root = Path(run_root)
        require(root.is_absolute(), ErrorCode.INVALID_INPUT, "Reconciliation requires an absolute run root")
        reservation = self._ledger.reservation(operation_key)
        scope = reservation["scope"] if reservation is not None else None
        require(isinstance(scope, dict), ErrorCode.PROTOCOL_MISMATCH, "Operation key has no reserved scope")
        require(not is_generic_scope(scope), ErrorCode.UNSUPPORTED,
                "Generic SimIR compatibility operations have no reviewed recovery reader; the key stays "
                "unresolved and canonical recovery heuristics are not applied")
        recorded = {"session_id": reservation["session_id"], "operation_key": operation_key,
                    "request_id": reservation["request_id"]}
        require(all(_identifier_or_none(value) is not None for value in recorded.values()), ErrorCode.PROTOCOL_MISMATCH,
                "Reservation records no complete original command identity; a legacy reservation cannot gain a "
                "new ownership claim")
        require(command_identity(command) == recorded, ErrorCode.OWNERSHIP_MISMATCH,
                "Supplied original command differs from the reservation's recorded original command identity")
        require(same_root(scope.get("run_root"), root), ErrorCode.OWNERSHIP_MISMATCH,
                "Reconciliation run root is not the run root reserved for this operation")
        reply, evidence = recover_outcome(command, root, bound=_scope_binding(scope))
        return self._ledger.reconcile(command, reply, evidence=evidence)

    def close(self, *, wait=False, command=None):
        """Explicit close: refuse new commands and judge each recorded operation's cleanup.

        The verdict comes from the release facts bound into every terminal
        reply in the ledger, so it survives retries and restarts. A terminal
        or completed status never verifies cleanup; an operation without a
        terminal record has unobserved cleanup; commands without native work
        own none. Output completion is reported separately and scientific
        qualification is never assessed here.
        """
        require(self._command_lock.acquire(blocking=wait), ErrorCode.RESOURCE_UNAVAILABLE,
                "A command is in flight; cancel it or close with wait=True")
        try:
            with self._state_lock:
                self._closed = True
                commands = len(self._history)
            try:
                operations, ledger_error = [_operation_cleanup(row) for row in self._ledger.records()], None
            except (HfssApiError, OSError, ValueError) as exc:
                operations, ledger_error = None, str(exc)[:4096]
            unverified = None if operations is None else [row for row in operations if not row["cleanup_verified"]]
            unresolved = (None if operations is None else
                          [row["operation_key"] for row in operations if row["completion"] != "completed"])
            verified = unverified == []
            listed = operations
            if operations is not None and len(operations) > _CLOSE_ROWS:
                # Every row decides the verdict; the listing keeps unverified rows first within the bound.
                listed = (unverified + [row for row in operations if row["cleanup_verified"]])[:_CLOSE_ROWS]
            command = command or Command(request_id=new_identifier("hfss-request"),
                                         operation_key=new_identifier("hfss-operation"),
                                         operation=Operation.CLOSE, session_id=self.session_id)
            payload = {"schema": CLOSE_SCHEMA, "session_id": self.session_id, "commands": commands,
                       "native_runs": listed, "native_runs_total": None if operations is None else len(operations),
                       "cleanup_verified": verified,
                       "unresolved_operations": unresolved, "completion_resolved": unresolved == [],
                       "ledger_error": ledger_error, "client_process_terminations": 0,
                       "note": "Native release is performed and verified inside each owned worker; foreign "
                               "sessions are never targeted. Cleanup, output completion and scientific "
                               "qualification are distinct; close judges cleanup only."}
            if operations is None:
                error = {"code": ErrorCode.CLEANUP_FAILED.value, "message": "Ledger could not be read: " + ledger_error}
            elif unverified:
                detail = "; ".join(f"{row['operation_key']}: missing {row['missing']}, failed {row['failed']}"
                                   for row in unverified)
                error = {"code": ErrorCode.CLEANUP_FAILED.value,
                         "message": (f"{len(unverified)} operation(s) lack verified cleanup: " + detail)[:4096]}
            elif unresolved:
                error = {"code": ErrorCode.UNKNOWN_COMPLETION.value,
                         "message": f"{len(unresolved)} operation(s) have unknown completion; reconcile them"}
            else:
                error = None
            return Reply(request_id=command.request_id, operation=Operation.CLOSE,
                         execution_kind=ExecutionKind.SOFTWARE_DIAGNOSTIC, native_status=NativeStatus.NOT_RUN,
                         payload=payload, error=error)
        finally:
            self._command_lock.release()

    # -- protocol entry ----------------------------------------------------
    def handle(self, command, payload=None, *, cancellation=None):
        """Answer one decoded protocol command under its own request identity.

        This is the worker/Rust entry. The roster is closed and payloads are
        data. Native operations need ``allow_launch: true`` and digests that
        bind the SimIR they carry; failures return typed replies. An
        ``inspect`` payload with a typed ``recover`` request is answered by
        :func:`recovery_inspection` from retained evidence only.
        """
        require(isinstance(command, Command) and command.session_id == self.session_id,
                ErrorCode.OWNERSHIP_MISMATCH, "Command belongs to another session")
        payload = {} if payload is None else payload
        try:
            require(isinstance(payload, dict), ErrorCode.INVALID_INPUT, "Command payload must be a mapping")
            operation = command.operation
            pure = {Operation.CAPABILITIES: capabilities,
                    Operation.PLAN: lambda: plan(payload.get("simir"), timeout_seconds=payload.get("timeout_seconds", 3600),
                                                 rebuild=payload.get("rebuild", True) is not False),
                    Operation.CLASSIFY_REUSE: lambda: classify_reuse(payload.get("old_plan"), payload.get("new_plan")),
                    # A typed recovery request is read-only inspection of one reserved run root.
                    Operation.INSPECT: lambda: (recovery_inspection(payload, session_id=self.session_id)
                                                if "recover" in payload else inspect_run(payload.get("run_root") or ""))}
            if operation in pure:
                return self._pure(operation, command.payload_ref, pure[operation], command=command)
            if operation is Operation.CANCEL:
                return failure_reply(command, ErrorCode.UNSUPPORTED,
                                      "A per-command worker has no in-flight command; the owning client cancels "
                                      "through its worker cancellation file", NativeStatus.NOT_RUN)
            if operation is Operation.CLOSE:
                # The one-command worker owns no persistent session ledger, so its
                # empty close verdict would say nothing about the caller's operations.
                return failure_reply(command, ErrorCode.UNSUPPORTED,
                                      "A per-command worker owns no persistent session ledger; the owning client "
                                      "judges cleanup from its own ledger (HfssSession.close or HfssClient::close)",
                                      NativeStatus.NOT_RUN)
            simir = payload.get("simir")
            planned = plan(simir, timeout_seconds=payload.get("timeout_seconds", 3600))
            identity = planned["identity"]
            supplied = payload.get("plan_identity")
            require(supplied is None or supplied == identity, ErrorCode.OWNERSHIP_MISMATCH,
                    "plan_identity does not bind the supplied SimIR")
            for name, section in (("expected_model_sha256", "physical"), ("expected_source_sha256", "source"),
                                  ("output_scope_sha256", "output_scope")):
                require(getattr(command, name) in (None, identity[section]), ErrorCode.OWNERSHIP_MISMATCH,
                        name + " does not bind the supplied SimIR")
            run_root = payload.get("run_root")
            allow_launch = False
            if operation is Operation.PREPARE:
                if run_root is None:
                    return self._pure(operation, command.payload_ref, lambda: {"plan": planned, "preflight": None},
                                      command=command)
            else:
                require(payload.get("allow_launch") is True, ErrorCode.INVALID_INPUT,
                        "Native operations require explicit allow_launch: true")
                require(planned["operation"] == operation.value, ErrorCode.UNSUPPORTED,
                        f"This request is {planned['operation']}, not {operation.value}")
                if operation is Operation.EXTRACT:
                    original = payload.get("original_run_root")
                    require(isinstance(original, str)
                            and Path(extraction_source(simir)).resolve() == Path(original).resolve(),
                            ErrorCode.OWNERSHIP_MISMATCH, "Extraction request is not bound to the identified original run")
                allow_launch = True
            require(isinstance(run_root, str) and Path(run_root).is_absolute(), ErrorCode.INVALID_INPUT,
                    "Native commands require an absolute run root")
            declared = planned["auxiliary_native_work"] if operation is Operation.EXTRACT else None
            native = self._native(command, run_root, simir, allow_launch=allow_launch,
                                  timeout_seconds=planned["timeout_seconds"], log=None, progress=None,
                                  cancellation=cancellation, fresh_root=True, scope=ledger_scope(run_root, simir),
                                  classify=_source_classifier(simir, operation, declared))
            return native.reply
        except HfssApiError as exc:
            if getattr(exc, "reply", None) is not None and command.operation in NATIVE_OPERATIONS:
                # Native work was observed but its terminal record was lost.
                return failure_reply(command, ErrorCode.UNKNOWN_COMPLETION, exc.message, NativeStatus.UNKNOWN)
            return failure_reply(command, exc.code, exc.message, NativeStatus.NOT_RUN)

    # -- compatibility entry ---------------------------------------------
    def run_managed(self, simir, run_root, *, allow_launch, timeout_seconds, log, progress, cancellation):
        """Existing managed-host callers through this session, behavior preserved.

        Returns ``(reply, result, error)``: the unchanged host result mapping or
        the original exception, plus its typed classification. A retained
        export with declared auxiliary diagnostics is classified explicitly as
        extraction plus separately owned auxiliary native work.
        """
        if allow_launch is not True:
            operation = Operation.PREPARE
        elif _retained_export(simir) is not None:
            operation = Operation.EXTRACT
        else:
            operation = Operation.SOLVE_FRESH
        command = self._command(operation, payload_ref=HOST_REQUEST_REF,
                                **command_bindings(operation, simir, strict=False))
        declared = _declared_auxiliary(simir) if operation is Operation.EXTRACT else None
        native = self._native(command, run_root, simir, allow_launch=allow_launch, timeout_seconds=timeout_seconds,
                              log=log, progress=progress, cancellation=cancellation, compat=True,
                              scope=ledger_scope(run_root, simir), classify=_source_classifier(simir, operation, declared))
        return native.reply, native.result, native.error

    # -- registered generic SimIR compatibility entry ----------------------
    def run_generic(self, request, *, stage, run_root, operation_key=None, cancellation=None, log=None, progress=None):
        """Registered generic SimIR compatibility command (Python in-process only).

        ``request`` is a :class:`GenericSimirRequest`; ``stage`` is ``prepare``
        (the generated runner's no-launch translation and preflight on the
        request's own freshly allocated run root) or ``solve`` (one authorized
        native solve of exactly that prepared root, which legitimately already
        exists). The command uses this session's serialization, operation
        ledger, durable write-before-completion and same-root/request scope, is
        classified by :func:`reply_for_generic_result` and carries only the
        release facts of :func:`generic_cleanup_evidence`. Dispatch goes to the
        private generic executor bound at construction, which must not re-enter
        this session. That executor has no cooperative cancellation: a
        cancellation already requested is refused before dispatch and nothing
        in flight can be stopped. A completed key replays its recorded reply
        without an executor call; an unknown key stays blocked and
        :meth:`reconcile` refuses it. ``progress`` passes through unchanged.
        The outcome never carries a receipt.
        """
        require(self._generic_executor is not None, ErrorCode.UNSUPPORTED,
                "Generic SimIR compatibility commands require a session constructed with its private generic executor")
        require(isinstance(request, GenericSimirRequest), ErrorCode.INVALID_INPUT,
                "Generic SimIR compatibility commands require a GenericSimirRequest")
        require(stage in GENERIC_STAGES, ErrorCode.UNSUPPORTED, "Generic stage must be prepare or solve")
        root = Path(run_root)
        require(root.is_absolute() and same_root(root, request.run_root), ErrorCode.OWNERSHIP_MISMATCH,
                "Generic command run root is not the request's owned run root")
        operation = _GENERIC_STAGE_OPERATIONS[stage]
        command = self._command(operation, operation_key=operation_key, payload_ref=GENERIC_REQUEST_REF,
                                **generic_command_bindings(operation, request))
        executor = self._generic_executor

        def dispatch(simir, run_root, *, allow_launch, timeout_seconds, log, progress, cancellation):
            # The bound executor receives the frozen request and stage as data and holds no cancellation handle.
            return executor(request, stage=stage, run_root=run_root, allow_launch=allow_launch,
                            timeout_seconds=timeout_seconds, log=log, progress=progress)

        native = self._native(command, root, request.simir, allow_launch=stage == "solve" and request.allow_launch,
                              timeout_seconds=request.timeout_seconds(stage), log=log, progress=progress,
                              cancellation=cancellation, scope=generic_ledger_scope(request), cooperative=False,
                              executor=dispatch, classify=_generic_classifier(request, stage),
                              cleanup=generic_cleanup_evidence)
        if native.error is not None:
            try:
                native.error.hfss_api_reply = native.reply.to_mapping()
            except (AttributeError, TypeError):
                pass
            raise native.error
        return Outcome(native.reply, None, native.result, native.replayed)

    # -- internals ---------------------------------------------------------
    def _command(self, operation, *, operation_key=None, payload_ref=None, **bindings):
        return Command(request_id=new_identifier("hfss-request"),
                       operation_key=operation_key or new_identifier("hfss-operation"), operation=operation,
                       session_id=self.session_id, payload_ref=payload_ref, **bindings)

    def _acquire(self):
        with self._state_lock:
            require(not self._closed, ErrorCode.RESOURCE_UNAVAILABLE, "HFSS session is closed")
        require(self._command_lock.acquire(blocking=False), ErrorCode.RESOURCE_UNAVAILABLE,
                "HFSS session is executing another command")

    def _record(self, command, reply, run_root, result=None):
        with self._state_lock:
            self._history.append({"request_id": command.request_id, "operation": command.operation.value,
                                  "command": command, "reply": reply,
                                  "run_root": None if run_root is None else str(run_root), "result": result})

    def _pure(self, operation, payload_ref, function, *, command=None):
        self._acquire()
        try:
            command = command or self._command(operation, payload_ref=payload_ref)
            try:
                payload = function()
                reply = Reply(request_id=command.request_id, operation=operation,
                              execution_kind=expected_kind(operation), native_status=NativeStatus.NOT_RUN,
                              payload=payload)
            except HfssApiError as exc:
                reply = failure_reply(command, exc.code, exc.message, NativeStatus.NOT_RUN)
            except OSError as exc:
                reply = failure_reply(command, ErrorCode.IO, str(exc), NativeStatus.NOT_RUN)
            except (ValueError, TypeError, KeyError) as exc:
                reply = failure_reply(command, ErrorCode.INVALID_INPUT, str(exc) or type(exc).__name__,
                                      NativeStatus.NOT_RUN)
            self._record(command, reply, None)
            return reply
        finally:
            self._command_lock.release()

    def _native(self, command, run_root, simir, *, allow_launch, timeout_seconds, log, progress, scope,
                cancellation=None, compat=False, fresh_root=False, diagnostic=None, classify=None,
                cooperative=True, executor=None, cleanup=None):
        # ``cooperative=False`` (generic route): no event is minted or handed to
        # the executor, only an already-requested cancellation is honoured, and
        # that before dispatch. ``executor``/``cleanup`` default to the managed
        # host and its canonical release facts; canonical callers never pass them.
        self._acquire()
        try:
            recorded = self._ledger.begin(command, scope=scope)
            if recorded is not None:
                self._record(command, recorded, None)
                return _NativeOutcome(recorded, None, None, True)
            if fresh_root and Path(run_root).exists():
                # Checked after the ledger so a retried key still finds its reply.
                return self._finish_without_dispatch(command, failure_reply(
                    command, ErrorCode.INVALID_INPUT, "Native commands require a new owned run root",
                    NativeStatus.NOT_RUN))
            if cancellation is None and not compat and cooperative:
                cancellation = threading.Event()
            if not compat and cancellation is not None and cancellation.is_set():
                # A request cancelled before dispatch never enters the managed host or executor.
                return self._finish_without_dispatch(command, failure_reply(
                    command, ErrorCode.CANCELLED, "Cancellation was requested before native dispatch; "
                    "no native work was started", NativeStatus.NOT_RUN))
            # An executor without cooperative cancellation never receives the
            # event; cancel() then reports the in-flight command as not cancellable.
            dispatched = cancellation if cooperative else None
            with self._state_lock:
                self._in_flight = {"request_id": command.request_id, "cancellation": dispatched}
            result = error = None
            extra = {} if diagnostic is None else {"diagnostic": diagnostic}
            if executor is None and not compat:
                # Canonical managed dispatch carries this exact original command's
                # identity as data; the compatible route and the generic executor
                # carry none, so their host evidence is inspectable only.
                extra[HOST_IDENTITY_KEY] = command_identity(command)
            try:
                result = (executor or self._executor)(simir, run_root, allow_launch=allow_launch,
                                                      timeout_seconds=timeout_seconds, log=log or (lambda _: None),
                                                      progress=progress, cancellation=dispatched, **extra)
            except BaseException as exc:  # recorded, then returned for the caller to raise unchanged
                error = exc
            finally:
                with self._state_lock:
                    self._in_flight = None
            cancelled = dispatched is not None and dispatched.is_set()
            try:
                reply = (reply_for_exception(command, error, run_root=run_root, cancelled=cancelled)
                         if error is not None else (classify or reply_for_result)(command, result, run_root=run_root))
            except Exception as exc:  # classification never changes the caller's outcome
                reply = failure_reply(command, ErrorCode.PROTOCOL_MISMATCH,
                                       "Result classification failed: " + str(exc), NativeStatus.UNKNOWN)
            retained = result if isinstance(result, dict) else None
            # Release facts travel durably with the terminal reply for close and
            # restarts; a generic command reads only its own generic report.
            try:
                reply = with_cleanup(reply, (cleanup or cleanup_evidence)(retained, run_root))
            except Exception:  # without bound facts close reports unobserved cleanup, never verified
                pass
            try:
                self._ledger.finish(command, reply)
            except HfssApiError as exc:
                # The observed reply travels with the durable-ledger failure.
                exc.reply, exc.result = reply, retained
                raise
            finally:
                self._record(command, reply, run_root, retained)
            return _NativeOutcome(reply, result, error, False)
        finally:
            self._command_lock.release()

    def _finish_without_dispatch(self, command, reply):
        # Nothing was dispatched, so no release fact was observed or needed.
        reply = with_cleanup(reply, cleanup_record())
        try:
            self._ledger.finish(command, reply)
        finally:
            self._record(command, reply, None)
        return _NativeOutcome(reply, None, None, False)


def _operation_cleanup(row):
    """One ledger operation's close verdict; a missing terminal record is unobserved cleanup."""
    reply = row["reply"]
    if reply is None:
        verdict = {"operation": None, "native_status": None, "cleanup_verified": False, "basis": "unobserved",
                   "missing": ["terminal_record"], "failed": [], **dict.fromkeys(CLEANUP_FACTS)}
    else:
        verdict = cleanup_assessment(reply)
    ownership = None if reply is None else _get(reply.payload, "execution_ownership")
    # One owned release covers the primary extraction and any auxiliary solve in the run.
    return {"operation_key": row["operation_key"], "completion": row["state"],
            "run_id": None if reply is None else reply.run_id,
            "fresh_auxiliary_analyze_calls": _get(ownership, "fresh_auxiliary_analyze_calls"), **verdict}


def run_compat(simir, run_root, *, allow_launch, timeout_seconds, log, progress, cancellation, executor):
    """``design_host.run_registered_or_pinned`` through one transient session.

    Existing callers keep their exact result or exception; the result gains only
    ``hfss_api_reply`` and an exception gains the same attribute.
    """
    session = HfssSession(executor=executor)
    reply, result, error = session.run_managed(simir, run_root, allow_launch=allow_launch,
                                               timeout_seconds=timeout_seconds, log=log, progress=progress,
                                               cancellation=cancellation)
    if error is not None:
        try:
            error.hfss_api_reply = reply.to_mapping()
        except (AttributeError, TypeError):
            pass
        raise error
    return dict(result, **{COMPAT_REPLY_KEY: reply.to_mapping()}) if isinstance(result, dict) else result
