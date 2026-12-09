"""Versioned local HFSS command/reply protocol with a closed operation roster.

Small commands and receipts are JSON. Meshes, fields and native exports stay in
owned files referenced by path, byte count and SHA-256. No message names a
module, callable, script or shell command: ``Operation`` is the whole surface.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import threading
import uuid

from .errors import ErrorCode, HfssApiError, require

COMMAND_SCHEMA = "metaclaw.hfss.command/1"
REPLY_SCHEMA = "metaclaw.hfss.reply/1"
# /2: a reservation binds the command intent together with its scope (owned
# run root and complete request identity), not the command fields alone.
LEDGER_SCHEMA = "metaclaw.hfss.operation-ledger/2"
PRODUCTION_EXTRACTION = "production_export"
# Release facts bound into a reply payload under CLEANUP_KEY; None is "not
# observed". native_session_release is the tested Desktop release receipt. A
# Job fact is a private Job observed empty: every owned descendant process is
# gone, which is not native acknowledgement.
CLEANUP_SCHEMA = "metaclaw.hfss.cleanup/1"
CLEANUP_KEY = "cleanup"
CLEANUP_FACTS = ("native_session_release", "supervisor_job_release", "host_job_release")
_CLEANUP_KEYS = frozenset({"schema", *CLEANUP_FACTS})
_OWNED_TREE = "owned_process_tree_release"
FRESH_SOLVE_RECEIPT_SCHEMA = "metaclaw.hfss.fresh-solve-receipt/1"
EXTRACTION_RECEIPT_SCHEMA = "metaclaw.hfss.extraction-receipt/1"
MAX_MESSAGE_BYTES = 1024 * 1024
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


class Operation(str, Enum):
    CAPABILITIES = "capabilities"
    PLAN = "plan"
    PREPARE = "prepare"
    SOLVE_FRESH = "solve_fresh"
    EXTRACT = "extract"
    INSPECT = "inspect"
    CLASSIFY_REUSE = "classify_reuse"
    CANCEL = "cancel"
    CLOSE = "close"


class ExecutionKind(str, Enum):
    """Mirrors ``metaclaw-contracts::ExecutionKind``; there is no cached solve."""
    PLAN_ONLY = "plan_only"
    FRESH_SOLVE = "fresh_solve"
    EXTRACTION_ONLY = "extraction_only"
    SOFTWARE_DIAGNOSTIC = "software_diagnostic"


class NativeStatus(str, Enum):
    NOT_RUN = "not_run"
    COMPLETED = "completed"
    FAILED = "failed"
    UNKNOWN = "unknown"
    CANCELLED = "cancelled"


NATIVE_OPERATIONS = frozenset({Operation.SOLVE_FRESH, Operation.EXTRACT})
NATIVE_KINDS = frozenset({ExecutionKind.FRESH_SOLVE, ExecutionKind.EXTRACTION_ONLY})
# Operations whose reservation scope owns a native run root: the managed host
# requires a fresh root for every bound preflight, fresh solve or extraction.
# Read-only commands (inspect, including the typed recovery inspection) may
# name a run root in their scope without owning it.
ROOT_OWNING_OPERATIONS = frozenset({Operation.PREPARE, Operation.SOLVE_FRESH, Operation.EXTRACT})
_NON_OWNING_OPERATIONS = frozenset(item.value for item in Operation if item not in ROOT_OWNING_OPERATIONS)
# Scope marker of the registered generic SimIR compatibility route
# (``client.GENERIC_KIND``): its one prepare-then-solve pair shares one root.
GENERIC_SCOPE_KIND = "generic_simir_compat"
# Bindings each operation must carry before dispatch.
_COMMAND_FIELDS = {
    Operation.CAPABILITIES: (),
    Operation.PLAN: ("payload_ref",),
    Operation.PREPARE: ("payload_ref",),
    Operation.SOLVE_FRESH: ("payload_ref", "expected_model_sha256", "expected_source_sha256", "output_scope_sha256"),
    Operation.EXTRACT: ("payload_ref", "expected_source_sha256", "output_scope_sha256"),
    Operation.INSPECT: ("payload_ref",),
    Operation.CLASSIFY_REUSE: ("payload_ref",),
    Operation.CANCEL: (),
    Operation.CLOSE: (),
}
_REPLY_KIND = {
    Operation.CAPABILITIES: ExecutionKind.SOFTWARE_DIAGNOSTIC,
    Operation.PLAN: ExecutionKind.PLAN_ONLY,
    Operation.PREPARE: ExecutionKind.PLAN_ONLY,
    Operation.SOLVE_FRESH: ExecutionKind.FRESH_SOLVE,
    Operation.EXTRACT: ExecutionKind.EXTRACTION_ONLY,
    Operation.INSPECT: ExecutionKind.SOFTWARE_DIAGNOSTIC,
    Operation.CLASSIFY_REUSE: ExecutionKind.PLAN_ONLY,
    Operation.CANCEL: ExecutionKind.SOFTWARE_DIAGNOSTIC,
    Operation.CLOSE: ExecutionKind.SOFTWARE_DIAGNOSTIC,
}
_COMMAND_KEYS = frozenset({"schema", "request_id", "operation_key", "operation", "session_id",
                           "expected_model_sha256", "expected_source_sha256", "output_scope_sha256",
                           "payload_ref"})
_REPLY_KEYS = frozenset({"schema", "request_id", "operation", "execution_kind", "native_status", "run_id",
                         "solve_id", "original_solve_id", "design_readback_sha256",
                         "production_export_role", "artifacts", "payload", "error"})
_ARTIFACT_KEYS = frozenset({"role", "path", "sha256", "size_bytes"})


def new_identifier(prefix):
    """A fresh request, operation or session identity; never derived from a file name."""
    return _identifier(prefix + "-" + uuid.uuid4().hex, "identifier")


def expected_kind(operation):
    return _REPLY_KIND[Operation(operation)]


def _enum(kind, value, name):
    try:
        return kind(value)
    except (TypeError, ValueError):
        code = ErrorCode.UNSUPPORTED if kind is Operation else ErrorCode.PROTOCOL_MISMATCH
        raise HfssApiError(code, f"{name} is outside the closed HFSS protocol") from None


def _identifier(value, name):
    require(isinstance(value, str) and _ID.match(value) is not None, ErrorCode.INVALID_INPUT,
            f"{name} must be a bounded identifier")
    return value


def _optional_identifier(value, name):
    return None if value is None else _identifier(value, name)


def _sha256(value, name, *, optional=True):
    if value is None and optional:
        return None
    require(isinstance(value, str) and _SHA256.match(value) is not None, ErrorCode.INVALID_INPUT,
            f"{name} must be a lowercase SHA-256 digest")
    return value


def _payload_ref(value):
    if value is None:
        return None
    require(isinstance(value, str) and 0 < len(value) <= 512 and "\\" not in value, ErrorCode.INVALID_INPUT,
            "payload_ref must be a relative POSIX path")
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.parts and all(_PART.match(part) for part in path.parts)
            and path.as_posix() == value, ErrorCode.INVALID_INPUT,
            "payload_ref must stay inside the owned command directory")
    return value


def _finite_float(text):
    value = float(text)
    require(math.isfinite(value), ErrorCode.PROTOCOL_MISMATCH, "Nonfinite HFSS message number")
    return value


def encode_json(value):
    """Sorted, finite, bounded UTF-8 JSON; large arrays belong in artifact files."""
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise HfssApiError(ErrorCode.INVALID_INPUT, "HFSS message is not finite JSON data: " + str(exc)) from exc
    require(len(raw) <= MAX_MESSAGE_BYTES, ErrorCode.INVALID_INPUT,
            "HFSS message exceeds 1 MiB; reference owned artifact files instead")
    return raw


def decode_json(raw, *, max_bytes=MAX_MESSAGE_BYTES):
    """Strict JSON: no duplicate keys, NaN, infinity or oversized input."""
    require(isinstance(raw, (bytes, bytearray)) and len(raw) <= max_bytes, ErrorCode.PROTOCOL_MISMATCH,
            "HFSS message must be bounded bytes")

    def pairs(items):
        result = {}
        for key, item in items:
            require(key not in result, ErrorCode.PROTOCOL_MISMATCH, "Duplicate HFSS message key: " + key)
            result[key] = item
        return result

    def constant(name):
        raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH, "Nonfinite HFSS message number: " + name)

    try:
        return json.loads(bytes(raw).decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=constant, parse_float=_finite_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH, "HFSS message is not UTF-8 JSON") from exc


@dataclass(frozen=True)
class Command:
    request_id: str
    operation_key: str
    operation: Operation
    session_id: str
    expected_model_sha256: str | None = None
    expected_source_sha256: str | None = None
    output_scope_sha256: str | None = None
    payload_ref: str | None = None
    schema: str = COMMAND_SCHEMA

    def __post_init__(self):
        require(self.schema == COMMAND_SCHEMA, ErrorCode.PROTOCOL_MISMATCH, "Unsupported HFSS command schema")
        operation = _enum(Operation, self.operation, "operation")
        object.__setattr__(self, "operation", operation)
        for name in ("request_id", "operation_key", "session_id"):
            _identifier(getattr(self, name), name)
        for name in ("expected_model_sha256", "expected_source_sha256", "output_scope_sha256"):
            _sha256(getattr(self, name), name)
        _payload_ref(self.payload_ref)
        missing = [name for name in _COMMAND_FIELDS[operation] if getattr(self, name) is None]
        require(not missing, ErrorCode.INVALID_INPUT, operation.value + " requires " + ", ".join(missing))

    def to_mapping(self):
        return {"schema": self.schema, "request_id": self.request_id, "operation_key": self.operation_key,
                "operation": self.operation.value, "session_id": self.session_id,
                "expected_model_sha256": self.expected_model_sha256,
                "expected_source_sha256": self.expected_source_sha256,
                "output_scope_sha256": self.output_scope_sha256, "payload_ref": self.payload_ref}

    @classmethod
    def from_mapping(cls, value):
        require(isinstance(value, dict) and set(value) == _COMMAND_KEYS, ErrorCode.PROTOCOL_MISMATCH,
                "HFSS command fields differ from " + COMMAND_SCHEMA)
        return cls(**value)

    def intent_sha256(self):
        """Identity of the intended command; a transport retry changes only request_id."""
        value = self.to_mapping()
        value.pop("request_id")
        return hashlib.sha256(encode_json(value)).hexdigest()


@dataclass(frozen=True)
class ArtifactRecord:
    role: str
    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self):
        _identifier(self.role, "artifact role")
        require(isinstance(self.path, str) and os.path.isabs(self.path), ErrorCode.INVALID_INPUT,
                "Artifact path must be absolute")
        _sha256(self.sha256, "artifact sha256", optional=False)
        require(type(self.size_bytes) is int and self.size_bytes >= 0, ErrorCode.INVALID_INPUT,
                "Artifact size must be a nonnegative integer")

    def to_mapping(self):
        return {"role": self.role, "path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes}

    @classmethod
    def from_mapping(cls, value):
        require(isinstance(value, dict) and set(value) == _ARTIFACT_KEYS, ErrorCode.PROTOCOL_MISMATCH,
                "Artifact record fields differ")
        return cls(**value)


def _error_mapping(value):
    if value is None:
        return None
    if isinstance(value, HfssApiError):
        return value.to_mapping()
    require(isinstance(value, dict) and set(value) == {"code", "message"} and isinstance(value["message"], str),
            ErrorCode.PROTOCOL_MISMATCH, "Reply error must contain exactly code and message")
    return {"code": _enum(ErrorCode, value["code"], "error code").value, "message": value["message"]}


@dataclass(frozen=True)
class Reply:
    """One terminal answer to one command. Invariants make promotion impossible:
    extraction never carries a solve_id, failure never carries artifacts, and
    unknown completion is never success."""
    request_id: str
    operation: Operation
    execution_kind: ExecutionKind
    native_status: NativeStatus
    run_id: str | None = None
    solve_id: str | None = None
    original_solve_id: str | None = None
    design_readback_sha256: str | None = None
    production_export_role: str | None = None
    artifacts: tuple = ()
    payload: dict | None = None
    error: dict | None = None
    schema: str = REPLY_SCHEMA

    def __post_init__(self):
        require(self.schema == REPLY_SCHEMA, ErrorCode.PROTOCOL_MISMATCH, "Unsupported HFSS reply schema")
        operation = _enum(Operation, self.operation, "operation")
        kind = _enum(ExecutionKind, self.execution_kind, "execution_kind")
        status = _enum(NativeStatus, self.native_status, "native_status")
        artifacts = tuple(item if isinstance(item, ArtifactRecord) else ArtifactRecord.from_mapping(item)
                          for item in self.artifacts)
        error = _error_mapping(self.error)
        for name, value in (("operation", operation), ("execution_kind", kind), ("native_status", status),
                            ("artifacts", artifacts), ("error", error)):
            object.__setattr__(self, name, value)
        _identifier(self.request_id, "request_id")
        for name in ("run_id", "solve_id", "original_solve_id", "production_export_role"):
            _optional_identifier(getattr(self, name), name)
        _sha256(self.design_readback_sha256, "design_readback_sha256")
        if self.payload is not None:
            require(isinstance(self.payload, dict), ErrorCode.PROTOCOL_MISMATCH, "Reply payload must be a mapping")
            encode_json(self.payload)
            if CLEANUP_KEY in self.payload:
                _cleanup(self.payload[CLEANUP_KEY])
        require(kind is _REPLY_KIND[operation], ErrorCode.PROTOCOL_MISMATCH,
                f"{operation.value} cannot report execution kind {kind.value}")
        roles = [item.role for item in artifacts]
        require(len(roles) == len(set(roles)), ErrorCode.OWNERSHIP_MISMATCH, "Reply repeats a production role")
        require(self.production_export_role is None or self.production_export_role in roles,
                ErrorCode.PROTOCOL_MISMATCH, "Designated production role is not among reply artifacts")
        if kind not in NATIVE_KINDS:
            require(status is NativeStatus.NOT_RUN and not artifacts and self.solve_id is None
                    and self.original_solve_id is None, ErrorCode.PROTOCOL_MISMATCH,
                    "Non-native operations cannot report native work")
        if status is NativeStatus.COMPLETED:
            require(error is None, ErrorCode.PROTOCOL_MISMATCH, "Completed replies cannot carry an error")
            if kind is ExecutionKind.FRESH_SOLVE:
                require(self.run_id is not None and self.solve_id == self.run_id
                        and self.original_solve_id is None, ErrorCode.PROTOCOL_MISMATCH,
                        "A fresh solve reply binds exactly its new run as solve_id")
            else:
                require(self.run_id is not None and self.solve_id is None and self.original_solve_id is not None
                        and self.original_solve_id != self.run_id, ErrorCode.PROTOCOL_MISMATCH,
                        "Extraction is linked to its original solve and never carries a solve_id")
        elif status is NativeStatus.NOT_RUN:
            require(self.solve_id is None and self.original_solve_id is None and not artifacts,
                    ErrorCode.PROTOCOL_MISMATCH, "A reply without native work cannot bind solves or artifacts")
            require(kind not in NATIVE_KINDS or error is not None, ErrorCode.PROTOCOL_MISMATCH,
                    "A native operation that did not run must report its error")
        else:
            expected = {NativeStatus.UNKNOWN: ErrorCode.UNKNOWN_COMPLETION,
                        NativeStatus.CANCELLED: ErrorCode.CANCELLED}.get(status)
            require(error is not None and (expected is None or error["code"] == expected.value)
                    and self.solve_id is None and not artifacts, ErrorCode.PROTOCOL_MISMATCH,
                    f"A {status.value} reply carries its error and no admitted solve or artifacts")

    @property
    def succeeded(self):
        return self.error is None

    def answering(self, command):
        """This recorded terminal reply addressed to a retry of the same intent.

        Run, solve, original-solve and artifact ownership are unchanged; the
        payload records that the retry itself performed no native work.
        """
        if command.request_id == self.request_id:
            return self
        require(command.operation is self.operation, ErrorCode.PROTOCOL_MISMATCH, "Retry names another operation")
        payload = dict(self.payload or {})
        payload["idempotent_replay"] = {"original_request_id": self.request_id, "native_work_performed": False}
        return replace(self, request_id=command.request_id, payload=payload)

    def to_mapping(self):
        return {"schema": self.schema, "request_id": self.request_id, "operation": self.operation.value,
                "execution_kind": self.execution_kind.value, "native_status": self.native_status.value,
                "run_id": self.run_id, "solve_id": self.solve_id, "original_solve_id": self.original_solve_id,
                "design_readback_sha256": self.design_readback_sha256,
                "production_export_role": self.production_export_role,
                "artifacts": [item.to_mapping() for item in self.artifacts],
                "payload": self.payload, "error": self.error}

    @classmethod
    def from_mapping(cls, value):
        require(isinstance(value, dict) and set(value) == _REPLY_KEYS and isinstance(value["artifacts"], list),
                ErrorCode.PROTOCOL_MISMATCH, "HFSS reply fields differ from " + REPLY_SCHEMA)
        return cls(**dict(value, artifacts=tuple(value["artifacts"])))


def _cleanup(value):
    require(isinstance(value, dict) and set(value) == _CLEANUP_KEYS and value["schema"] == CLEANUP_SCHEMA
            and all(value[name] is None or type(value[name]) is bool for name in CLEANUP_FACTS),
            ErrorCode.PROTOCOL_MISMATCH, "Reply cleanup facts differ from " + CLEANUP_SCHEMA)
    return value


def cleanup_record(*, native_session_release=None, supervisor_job_release=None, host_job_release=None):
    """Compact release facts of one operation; unobserved facts stay None."""
    return _cleanup({"schema": CLEANUP_SCHEMA, "native_session_release": native_session_release,
                     "supervisor_job_release": supervisor_job_release, "host_job_release": host_job_release})


def with_cleanup(reply, record):
    """``reply`` with release facts bound into its payload, where the ledger keeps them."""
    payload = dict(reply.payload or {})
    payload[CLEANUP_KEY] = _cleanup(record)
    return replace(reply, payload=payload)


def cleanup_assessment(reply):
    """Explicit-close verdict from the release facts bound into ``reply``.

    A terminal or completed status never verifies cleanup by itself, and a
    reply without native work owns no native resources. A completed native run
    needs its native session release and an empty owned process tree. After
    failed, cancelled or unknown execution an empty private Job proves the owned
    process tree gone; that basis is reported as such, never as native
    acknowledgement, and an observed failed native release stays visible.
    """
    record = reply.payload.get(CLEANUP_KEY) if isinstance(reply.payload, dict) else None
    facts = {name: None if record is None else record[name] for name in CLEANUP_FACTS}
    tree = facts["supervisor_job_release"] is True or facts["host_job_release"] is True
    status = reply.native_status
    if reply.operation not in NATIVE_OPERATIONS or status is NativeStatus.NOT_RUN:
        basis, missing = "no_native_work", []
    elif record is None:
        basis, missing = "unobserved", ["cleanup_evidence"]
    elif status is NativeStatus.COMPLETED:
        basis = "native_session_and_owned_process_tree_release"
        missing = [name for name, observed in (("native_session_release", facts["native_session_release"] is True),
                                               (_OWNED_TREE, tree)) if not observed]
    else:
        basis, missing = _OWNED_TREE, [] if tree else [_OWNED_TREE]
    failed = [name for name in CLEANUP_FACTS if facts[name] is False]
    # A failed native release blocks unless an empty Job proved the owned
    # process tree gone after failed, cancelled or unknown execution.
    excused = basis == _OWNED_TREE and tree
    blocking = [name for name in failed if name != "native_session_release" or not excused]
    return {"operation": reply.operation.value, "native_status": status.value,
            "cleanup_verified": not missing and not blocking, "basis": basis, "missing": missing,
            "failed": failed, **facts}


def error_reply(command, error, *, native_status=NativeStatus.NOT_RUN, run_id=None):
    """Typed failure for ``command``; unavailable work is never fake success."""
    if not isinstance(error, HfssApiError):
        error = HfssApiError(ErrorCode.NATIVE_FAILURE if native_status is NativeStatus.FAILED
                             else ErrorCode.INVALID_INPUT, str(error))
    return Reply(request_id=command.request_id, operation=command.operation,
                 execution_kind=expected_kind(command.operation), native_status=native_status,
                 run_id=run_id, error=error.to_mapping())


def encode_command(command):
    return encode_json(command.to_mapping())


def decode_command(raw):
    return Command.from_mapping(decode_json(raw))


def encode_reply(reply):
    return encode_json(reply.to_mapping())


def decode_reply(raw, *, command=None):
    reply = Reply.from_mapping(decode_json(raw))
    if command is not None:
        require(reply.request_id == command.request_id and reply.operation is command.operation,
                ErrorCode.PROTOCOL_MISMATCH, "Reply does not answer this command")
    return reply


@dataclass(frozen=True)
class FreshSolveReceipt:
    """A new native propagation/backsolve with a new run identity."""
    session_id: str
    request_id: str
    operation_key: str
    run_id: str
    run_root: str
    solve_counter: int
    production: tuple = ()
    schema: str = FRESH_SOLVE_RECEIPT_SCHEMA

    def __post_init__(self):
        for name in ("session_id", "request_id", "operation_key", "run_id"):
            _identifier(getattr(self, name), name)
        require(type(self.solve_counter) is int and self.solve_counter > 0, ErrorCode.INVALID_INPUT,
                "Fresh solve counter must be positive")
        object.__setattr__(self, "production", tuple(self.production))

    @property
    def solve_id(self):
        return self.run_id

    @property
    def fresh_solve_performed(self):
        return True


@dataclass(frozen=True)
class ExtractionReceipt:
    """Extraction from identified stored fields, linked to its original solve.

    It has no solve counter and no conversion into ``FreshSolveReceipt``. A
    retained-export run that also performed declared auxiliary Analyze calls
    keeps them here, separate from its extraction-only primary output.
    ``subtype`` distinguishes production export from typed diagnostic reads."""
    session_id: str
    request_id: str
    operation_key: str
    run_id: str
    run_root: str
    original_solve_id: str
    production: tuple = ()
    subtype: str = PRODUCTION_EXTRACTION
    auxiliary_fresh_analyze_calls: int = 0
    schema: str = EXTRACTION_RECEIPT_SCHEMA

    def __post_init__(self):
        for name in ("session_id", "request_id", "operation_key", "run_id", "original_solve_id", "subtype"):
            _identifier(getattr(self, name), name)
        require(self.original_solve_id != self.run_id, ErrorCode.PROTOCOL_MISMATCH,
                "Extraction run cannot be its own original solve")
        require(type(self.auxiliary_fresh_analyze_calls) is int and self.auxiliary_fresh_analyze_calls >= 0,
                ErrorCode.INVALID_INPUT, "Auxiliary Analyze count must be a nonnegative integer")
        object.__setattr__(self, "production", tuple(self.production))

    @property
    def fresh_solve_performed(self):
        return False

    @property
    def auxiliary_fresh_solve_performed(self):
        return self.auxiliary_fresh_analyze_calls > 0


def same_root(left, right):
    """Two absolute run roots name one directory (case-insensitive on Windows)."""
    return (isinstance(left, (str, os.PathLike)) and isinstance(right, (str, os.PathLike))
            and os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right)))


def reserved_run_root(operation, scope):
    """The native run root a reservation owns, or None.

    Only root-owning operations own their scope's ``run_root``; a read-only
    command may name one without owning it. A reservation whose operation is
    not a known read-only operation is treated as owning its root (fail closed).
    """
    root = scope.get("run_root") if isinstance(scope, dict) else None
    if not isinstance(root, str) or not root:
        return None
    operation = operation.value if isinstance(operation, Operation) else operation
    return None if operation in _NON_OWNING_OPERATIONS else root


def staged_generic_pair(command, scope, reservation):
    """The generic route's one prepare-then-solve pair on exactly one prepared root.

    The earlier reservation is the prepare stage of the same session with the
    identical generic scope (run root, request identity, no diagnostic and
    ``kind``); the new command is its solve stage. Nothing else shares a root:
    a changed request identity, a repeated stage, another session or a
    canonical reservation at the same root is refused.
    """
    return (isinstance(scope, dict) and scope.get("kind") == GENERIC_SCOPE_KIND
            and reservation.get("scope") == scope and reservation.get("session_id") == command.session_id
            and reservation.get("operation") == Operation.PREPARE.value
            and command.operation is Operation.SOLVE_FRESH)


class OperationLedger:
    """Idempotency keys for one session; unknown completion is never resubmitted.

    A key binds the command intent and its ``scope`` (the owned run root and
    complete request identity). A retry of the same intent is answered from the
    recorded terminal reply under the retry's own request_id; another command,
    run root or request under the same key is refused. An unknown native
    outcome blocks the key until :meth:`reconcile` binds evidence from the
    reserved run root. With a ``root`` every record is a create-only file
    published before memory changes, so a lost write or crash reads as unknown
    completion in this process and the next one.

    One run root has one owner: a new root-owning key (bound preflight, fresh
    solve, extraction) is refused with ``protocol_mismatch`` naming the earlier
    key when any reservation of this ledger (in memory or durable, in flight,
    unknown or completed) already owns the same root, so recovery can never
    attribute an earlier run to a later command. Same-key retries, read-only
    inspection and the generic route's exact prepare-then-solve pair are the
    only admitted sharing. This binds ownership within one ledger only.
    """

    def __init__(self, root=None):
        self._lock = threading.Lock()
        self._entries = {}
        self._root = None if root is None else Path(root)
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def intent(command, scope=None):
        """Digest of the command intent (request_id excluded) and its scope."""
        return hashlib.sha256(encode_json({"command": command.intent_sha256(), "scope": scope})).hexdigest()

    def begin(self, command, *, scope=None):
        """Reserve ``command``; a retry receives the recorded reply addressed to it.

        A new key is refused before its durable reservation when another key of
        this ledger already owns the scope's run root.
        """
        intent = self.intent(command, scope)
        key = command.operation_key
        with self._lock:
            entry = self._entries.get(key) or self._load(key)
            if entry is None:
                self._require_root_unreserved(command, scope)
                # The original request id is reservation metadata outside the
                # intent: retries (other request ids) keep replaying, while a
                # restarted owner can verify the exact original command for recovery.
                self._write(key, "reserved", {"schema": LEDGER_SCHEMA, "operation_key": key,
                                              "operation": command.operation.value, "session_id": command.session_id,
                                              "request_id": command.request_id, "intent_sha256": intent,
                                              "scope": scope})
                self._entries[key] = {"intent": intent, "scope": scope, "state": "in_flight", "reply": None,
                                      "operation": command.operation.value, "session_id": command.session_id,
                                      "request_id": command.request_id}
                return None
            self._entries[key] = entry
            require(entry["intent"] == intent, ErrorCode.PROTOCOL_MISMATCH,
                    "Operation key is already bound to a different command, run root or request")
            if entry["state"] == "completed":
                return entry["reply"].answering(command)
            if entry["state"] == "in_flight":
                raise HfssApiError(ErrorCode.RESOURCE_UNAVAILABLE, "Operation is already in flight for this key")
            raise HfssApiError(ErrorCode.UNKNOWN_COMPLETION,
                               "Operation completion is unknown; reconcile the owned native run before any retry")

    def finish(self, command, reply):
        """Record a terminal reply; unknown native status keeps the key blocked.

        The durable record is published first. If that fails, the key becomes
        unknown here exactly as a restarted process would read it. An
        unknown-completion reply is kept with the release facts it carries.
        """
        key = command.operation_key
        with self._lock:
            entry = self._entries.get(key)
            require(entry is not None and entry["state"] == "in_flight"
                    and entry["intent"] == self.intent(command, entry["scope"])
                    and reply.request_id == command.request_id and reply.operation is command.operation,
                    ErrorCode.PROTOCOL_MISMATCH, "Reply does not finish an operation reserved by this ledger")
            unknown = reply.native_status is NativeStatus.UNKNOWN
            try:
                self._write(key, "unknown" if unknown else "reply", reply.to_mapping())
            except BaseException as exc:
                entry.update(state="unknown", reply=None)
                if isinstance(exc, Exception) and not isinstance(exc, HfssApiError):
                    raise HfssApiError(ErrorCode.IO, "Terminal operation record was not persisted; the key stays "
                                       "blocked as unknown completion until reconciled") from exc
                raise
            entry.update(state="unknown" if unknown else "completed", reply=reply)
            return reply

    def reconcile(self, command, reply, *, evidence):
        """Close an unknown key from evidence retained at its reserved run root."""
        key = command.operation_key
        with self._lock:
            entry = self._entries.get(key) or self._load(key)
            require(entry is not None and entry["state"] == "unknown"
                    and entry["intent"] == self.intent(command, entry["scope"]), ErrorCode.PROTOCOL_MISMATCH,
                    "Only an unknown operation reserved for this command can be reconciled")
            require(reply.native_status is not NativeStatus.UNKNOWN and reply.operation is command.operation
                    and reply.request_id == command.request_id, ErrorCode.PROTOCOL_MISMATCH,
                    "Reconciliation requires an observed terminal reply to the reserved command")
            require(isinstance(evidence, dict) and bool(evidence), ErrorCode.INVALID_INPUT,
                    "Reconciliation requires retained native evidence")
            reserved = entry["scope"].get("run_root") if isinstance(entry["scope"], dict) else None
            require(reserved is None or same_root(evidence.get("run_root"), reserved), ErrorCode.OWNERSHIP_MISMATCH,
                    "Reconciliation evidence is not from the reserved run root")
            self._write(key, "reconciled", {"reply": reply.to_mapping(), "evidence": evidence})
            entry.update(state="completed", reply=reply)
            self._entries[key] = entry
            return reply

    def state(self, operation_key):
        with self._lock:
            entry = self._entries.get(operation_key) or self._load(operation_key)
            return None if entry is None else entry["state"]

    def reserved_scope(self, operation_key):
        """The scope bound at reservation, or None for an unreserved key."""
        with self._lock:
            entry = self._entries.get(operation_key) or self._load(operation_key)
            return None if entry is None else entry["scope"]

    def reservation(self, operation_key):
        """The reservation of ``operation_key`` (operation, session, original
        request id, scope and state), from memory or the durable record; None
        for an unreserved key. A record older than the original request id
        reports ``request_id`` None."""
        with self._lock:
            entry = self._entries.get(operation_key) or self._load(operation_key)
            if entry is None:
                return None
            return {"operation_key": operation_key, "operation": entry.get("operation"),
                    "session_id": entry.get("session_id"), "request_id": entry.get("request_id"),
                    "scope": entry.get("scope"), "state": entry["state"]}

    def records(self):
        """Every reserved operation with its state and terminal reply (None when
        no terminal record exists), including durable reservations of earlier
        processes, ordered by key. Explicit close reads release facts here."""
        with self._lock:
            return [{"operation_key": key, "state": entry["state"], "reply": entry["reply"]}
                    for key, entry in self._reservations()]

    def unresolved(self):
        """Keys without a completed terminal record, including durable ones from earlier processes."""
        return [row["operation_key"] for row in self.records() if row["state"] != "completed"]

    def _durable_keys(self):
        """Keys of every durable reservation, each verified against its own record."""
        keys = []
        if self._root is not None:
            for path in self._root.glob("*.reserved.json"):
                reserved = decode_json(path.read_bytes())
                key = reserved.get("operation_key") if isinstance(reserved, dict) else None
                require(isinstance(key, str) and self._path(key, "reserved") == path, ErrorCode.PROTOCOL_MISMATCH,
                        "Durable operation reservation differs")
                keys.append(key)
        return keys

    def _reservations(self):
        """Every reservation of this ledger ordered by key: memory entries, then
        durable records of other processes. The caller holds the lock."""
        rows = dict(self._entries)
        for key in self._durable_keys():
            if key not in rows:
                entry = self._load(key)
                if entry is not None:
                    rows[key] = entry
        return sorted(rows.items())

    def _require_root_unreserved(self, command, scope):
        """A new ownership key never adopts a run root another key already reserved.

        Checked under the lock before the durable reservation is published, over
        every reservation of this ledger (this process and durable records of
        earlier ones), whatever their state. The only admitted sharing is the
        generic route's exact prepare-then-solve pair. Same-key retries never
        reach here, and read-only commands own no root on either side.
        """
        root = reserved_run_root(command.operation, scope)
        if root is None:
            return
        for key, entry in self._reservations():
            if key == command.operation_key:
                continue
            other = reserved_run_root(entry.get("operation"), entry.get("scope"))
            if other is not None and same_root(other, root) and not staged_generic_pair(command, scope, entry):
                raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH,
                                   f"Run root is already reserved by operation key {key}; a new ownership key "
                                   "cannot adopt another operation's native root")

    def _path(self, key, suffix):
        return self._root / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:40] + "." + suffix + ".json")

    def _load(self, key):
        if self._root is None or not self._path(key, "reserved").is_file():
            return None
        reserved = decode_json(self._path(key, "reserved").read_bytes())
        require(isinstance(reserved, dict) and reserved.get("schema") == LEDGER_SCHEMA
                and reserved.get("operation_key") == key and isinstance(reserved.get("intent_sha256"), str),
                ErrorCode.PROTOCOL_MISMATCH, "Durable operation reservation differs")
        entry = {"intent": reserved["intent_sha256"], "scope": reserved.get("scope"), "state": "unknown", "reply": None,
                 "operation": reserved.get("operation"), "session_id": reserved.get("session_id"),
                 "request_id": reserved.get("request_id")}
        if self._path(key, "reconciled").is_file():
            recorded = decode_json(self._path(key, "reconciled").read_bytes())
            entry.update(state="completed", reply=Reply.from_mapping(recorded["reply"]))
        elif self._path(key, "reply").is_file():
            entry.update(state="completed", reply=Reply.from_mapping(decode_json(self._path(key, "reply").read_bytes())))
        elif self._path(key, "unknown").is_file():
            # The unknown-completion reply keeps its bound release facts.
            entry["reply"] = Reply.from_mapping(decode_json(self._path(key, "unknown").read_bytes()))
        # A reservation without a terminal reply was in flight in another
        # process or lost with it: that is unknown completion, never failure.
        return entry

    def _write(self, key, suffix, value):
        """Create-only publication: a staged file is hard-linked into place."""
        if self._root is None:
            return
        raw = encode_json(value)
        target = self._path(key, suffix)
        staged = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
        try:
            with staged.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(staged, target)
        except FileExistsError as exc:
            raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH, "Durable operation record already exists") from exc
        finally:
            if staged.exists():
                staged.unlink()
