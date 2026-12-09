"""Bounded managed-host result transport: inline envelope or one owned payload.

The managed host child returns one logical result mapping to its control
process through ``<stage>/result.yaml``, bound by the terminal digest the child
prints on stdout. An encoded envelope within the unchanged 16 MiB control bound
stays inline, byte for byte as before. A larger one, up to the declared 64 MiB
logical bound, is written once to the fixed owned artifact
``<stage>/result-payload.yaml``; ``result.yaml`` then holds a compact versioned
reference that pins the payload's byte count and SHA-256 (the existing
``{"sha256", "byte_count"}`` pin shape) together with the request binding and a
deterministic summary of the transported result.

Only the fixed member names below, directly inside the exact host stage, are
written or read; a reference cannot name another path, module or callable.
Reads are bounded and bind the opened handle to a regular single-link file with
no symbolic-link or reparse-point component. Writes are create-only, staged
under a fixed partial name, fsynced and verified before publication; nothing is
published past a declared bound and a failed publication leaves a failure
record instead of a result. Transport admission is not solver, convergence or
scientific evidence. Module-level imports are standard library only; the data
codec is the canonical inert ``metaclaw_core.yaml_io`` (the generation-3 native
projection is pinned to the same source).

Recovery (:func:`recover`) re-admits, read-only, only a result that the managed
host itself admitted: ``host-release.yaml`` must record the completed lifecycle,
this stage's exact request and the admitted result identity. Native files alone
never become a host result.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat

from .errors import ErrorCode, HfssApiError, require

RESULT_SCHEMA = "metaclaw.hfss-design-host-result/2"
REFERENCE_SCHEMA = "metaclaw.hfss-design-host-result-ref/1"
FAILURE_SCHEMA = "metaclaw.hfss-host-result-transport-failure/1"
OMISSION_SCHEMA = "metaclaw.hfss-execution-record-omission/1"
RESULT_NAME = "result.yaml"
PAYLOAD_NAME = "result-payload.yaml"
FAILURE_NAME = "result-transport-failure.yaml"
REQUEST_NAME = "request.yaml"
RELEASE_NAME = "host-release.yaml"
REQUEST_SCHEMA = "metaclaw.hfss-design-host-request/2"
RECOVERY_SCHEMA = "metaclaw.hfss-host-result-recovery/1"
PARTIAL_SUFFIX = ".partial"
TERMINAL_PREFIX = "METACLAW_HOST_RESULT_SHA256="
# Unchanged control bound: design_host._MAX_JSON for requests, stdout, source
# members and every inline result envelope.
INLINE_MAX_BYTES = 16 * 1024 * 1024
# Declared logical bound: the generation-3 native codec's MAX_BYTES, so the
# writer's encoder and this reader admit the same documents.
LOGICAL_MAX_BYTES = 64 * 1024 * 1024
# Parser limits: the canonical codec defaults its encoder also enforces. The
# observed 26.42 MB extraction result is about 0.81 million nodes.
MAX_DEPTH = 64
MAX_NODES = 1_000_000
REFERENCE_MAX_BYTES = 64 * 1024
RELEASE_MAX_BYTES = 64 * 1024
# design_host.launch writes these host-release.yaml values together only on the
# path that admitted the child's stdout terminal digest and returned its result;
# its resultIdentity is recorded only after that admission.
HOST_COMPLETION = {"exitCode": 0, "timedOut": False, "processReleaseVerified": True,
                   "jobTerminationPerformed": False, "failure": None}
# Recovery refusals meaning that no admitted result exists, as distinct from
# conflicting, missing or altered evidence (every other error code).
NOT_ADMITTED = frozenset({ErrorCode.UNKNOWN_COMPLETION, ErrorCode.CLEANUP_FAILED, ErrorCode.NATIVE_FAILURE})
SUMMARY_KEYS = ("success", "stage", "message", "execution_id", "execution_kind", "solver_execution_verified",
                "retained_solution_export_verified", "run_dir", "original_solve_id")
# Logical members a caller's ordinary 16 MiB record omits; both stay retained
# in owned native artifacts and in this transport.
BULK_KEYS = ("antenna_rf", "native_report")
OMISSION_KEY = "logical_result_omission"
_SUMMARY_TEXT = 512
_REFERENCE_KEYS = frozenset({"schema", "requestSha256", "payload", "limits", "summary"})
_PAYLOAD_KEYS = frozenset({"path", "schema", "sha256", "byte_count"})
_ENVELOPE_KEYS = frozenset({"schema", "requestSha256", "result"})
_RELEASE_KEYS = frozenset(HOST_COMPLETION) | {"requestSha256", "resultIdentity"}
_IDENTITY_KEYS = frozenset({"path", "sha256", "byte_count"})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REPARSE_POINT = 0x400
# Module seams for deterministic link/reparse tests; production never rebinds them.
_lstat = os.lstat
_fstat = os.fstat
_fsync = os.fsync


@dataclass(frozen=True)
class Limits:
    """Transport bounds. A caller may only tighten the declared policy."""
    inline_max_bytes: int = INLINE_MAX_BYTES
    max_bytes: int = LOGICAL_MAX_BYTES
    max_depth: int = MAX_DEPTH
    max_nodes: int = MAX_NODES

    def __post_init__(self):
        for name, ceiling in (("inline_max_bytes", INLINE_MAX_BYTES), ("max_bytes", LOGICAL_MAX_BYTES),
                              ("max_depth", MAX_DEPTH), ("max_nodes", MAX_NODES)):
            value = getattr(self, name)
            require(type(value) is int and 0 < value <= ceiling, ErrorCode.INVALID_INPUT,
                    "Host result transport limits may only tighten the declared policy: " + name)
        require(self.inline_max_bytes < self.max_bytes, ErrorCode.INVALID_INPUT,
                "The logical result bound must exceed the inline control bound")

    @property
    def reference_max_bytes(self):
        return min(REFERENCE_MAX_BYTES, self.inline_max_bytes)

    def to_mapping(self):
        return {"inline_max_bytes": self.inline_max_bytes, "max_bytes": self.max_bytes,
                "max_depth": self.max_depth, "max_nodes": self.max_nodes}


POLICY = Limits()


def _codec():
    from metaclaw_core import yaml_io
    return yaml_io


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _REPARSE_POINT)


def _exists(path):
    try:
        _lstat(path)
    except FileNotFoundError:
        return False
    return True


def _stage(stage):
    """The exact host output directory: absolute, a directory, no link or reparse component."""
    require(isinstance(stage, (str, os.PathLike)) and os.path.isabs(os.fspath(stage)), ErrorCode.INVALID_INPUT,
            "Host result transport requires the absolute host stage directory")
    path = Path(os.path.abspath(os.fspath(stage)))
    try:
        for part in (path, *path.parents):
            require(not _linked(_lstat(part)), ErrorCode.OWNERSHIP_MISMATCH,
                    "Host result stage is linked or reparse-backed: " + str(part))
        info = _lstat(path)
    except OSError as exc:
        raise HfssApiError(ErrorCode.IO, "Host result stage is unavailable: " + str(exc)) from exc
    require(stat.S_ISDIR(info.st_mode), ErrorCode.OWNERSHIP_MISMATCH, "Host result stage is not a directory")
    return path


def _read(stage, name, *, maximum, expected_size=None):
    """Bounded bytes of one fixed member, bound to the opened handle."""
    path = stage / name
    try:
        info = _lstat(path)
    except FileNotFoundError as exc:
        raise HfssApiError(ErrorCode.IO, "Owned host result member is missing: " + name) from exc
    except OSError as exc:
        raise HfssApiError(ErrorCode.IO, "Owned host result member is unavailable: " + name) from exc
    require(not _linked(info), ErrorCode.OWNERSHIP_MISMATCH, "Owned host result member is linked or reparse-backed: " + name)
    require(stat.S_ISREG(info.st_mode), ErrorCode.OWNERSHIP_MISMATCH, "Owned host result member is not a regular file: " + name)
    require(info.st_nlink == 1, ErrorCode.OWNERSHIP_MISMATCH, "Owned host result member has another hard link: " + name)
    require(0 < info.st_size <= maximum, ErrorCode.PROTOCOL_MISMATCH,
            f"Owned host result member {name} is empty or exceeds its {maximum}-byte bound")
    require(expected_size is None or info.st_size == expected_size, ErrorCode.PROTOCOL_MISMATCH,
            "Owned host result member size differs from its reference (truncated or replaced): " + name)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            opened = _fstat(stream.fileno())
            require((opened.st_dev, opened.st_ino, opened.st_size) == (info.st_dev, info.st_ino, info.st_size)
                    and stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1, ErrorCode.OWNERSHIP_MISMATCH,
                    "Owned host result member changed while opening: " + name)
            raw = stream.read(info.st_size + 1)
            after = _fstat(stream.fileno())
        final = _lstat(path)
    except OSError as exc:
        raise HfssApiError(ErrorCode.IO, "Owned host result member could not be read: " + name) from exc
    require(len(raw) == info.st_size
            and (after.st_size, after.st_mtime_ns, after.st_nlink) == (opened.st_size, opened.st_mtime_ns, 1)
            and (final.st_dev, final.st_ino, final.st_size) == (info.st_dev, info.st_ino, info.st_size)
            and not _linked(final), ErrorCode.IO, "Owned host result member changed while reading: " + name)
    return raw


def _write(stage, name, raw, *, maximum):
    """Create-only, durable publication of one fixed member; returns its pin."""
    require(isinstance(raw, bytes) and 0 < len(raw) <= maximum, ErrorCode.INVALID_INPUT,
            f"Owned host result member {name} is empty or exceeds its {maximum}-byte bound")
    target, staged = stage / name, stage / (name + PARTIAL_SUFFIX)
    require(not _exists(target) and not _exists(staged), ErrorCode.OWNERSHIP_MISMATCH,
            "Owned host result member already exists; publication is create-only: " + name)
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0)
             | getattr(os, "O_NOFOLLOW", 0))
    try:
        descriptor = os.open(staged, flags, 0o600)
    except FileExistsError as exc:
        raise HfssApiError(ErrorCode.OWNERSHIP_MISMATCH, "Owned host result staging file already exists: " + name) from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            _fsync(stream.fileno())
        # Neither publication replaces an existing name: Windows rename refuses
        # an existing target; elsewhere a hard link does and the staged name goes.
        if os.name == "nt":
            os.rename(staged, target)
        else:
            os.link(staged, target)
    except FileExistsError as exc:
        raise HfssApiError(ErrorCode.OWNERSHIP_MISMATCH, "Owned host result member appeared concurrently: " + name) from exc
    finally:
        # The staged name is this call's own create-only file; a complete
        # target never depends on it and an incomplete one was never linked.
        if _exists(staged):
            os.unlink(staged)
    if os.name != "nt":
        directory = os.open(stage, os.O_RDONLY)
        try:
            _fsync(directory)
        finally:
            os.close(directory)
    require(_read(stage, name, maximum=maximum, expected_size=len(raw)) == raw, ErrorCode.IO,
            "Owned host result create-only write differs: " + name)
    os.chmod(stage / name, stat.S_IMODE(_lstat(stage / name).st_mode) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return {"sha256": hashlib.sha256(raw).hexdigest(), "byte_count": len(raw)}


def _decode(raw, *, max_bytes, limits):
    try:
        value = _codec().loads(raw, max_bytes=max_bytes, max_depth=limits.max_depth, max_nodes=limits.max_nodes)
    except (ValueError, TypeError, RecursionError) as exc:
        raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH, "Host result is not bounded inert YAML data: " + str(exc)) from exc
    require(isinstance(value, dict), ErrorCode.PROTOCOL_MISMATCH, "Host result document must be a mapping")
    return value


def _document(value, *, maximum):
    """The canonical sorted file encoding of one small transport record."""
    try:
        return _codec().dumps(value, sort_keys=True, max_bytes=maximum).encode("utf-8")
    except ValueError as exc:
        raise HfssApiError(ErrorCode.INVALID_INPUT, "Host result transport record is not bounded YAML data: "
                           + str(exc)) from exc


def encode_result(envelope, *, limits=POLICY):
    """Canonical file encoding of a result envelope under explicit codec limits."""
    try:
        return _codec().dumps(envelope, sort_keys=True, max_bytes=limits.max_bytes, max_depth=limits.max_depth,
                              max_nodes=limits.max_nodes).encode("utf-8")
    except ValueError as exc:
        raise HfssApiError(ErrorCode.INVALID_INPUT, "Host logical result is not encodable within the declared "
                           "transport bounds: " + str(exc)) from exc


def _require_digest(value, name):
    require(isinstance(value, str) and _SHA256.match(value) is not None, ErrorCode.INVALID_INPUT,
            name + " must be a lowercase SHA-256 digest")
    return value


def _require_envelope(envelope, request_sha256):
    require(isinstance(envelope, dict) and set(envelope) == _ENVELOPE_KEYS and envelope["schema"] == RESULT_SCHEMA
            and envelope["requestSha256"] == request_sha256 and isinstance(envelope["result"], dict),
            ErrorCode.OWNERSHIP_MISMATCH, "Qualified host result binding differs")
    return envelope


def _summary_value(value):
    if value is None or type(value) is bool:
        return value
    return value[:_SUMMARY_TEXT] if type(value) is str else None


def result_summary(result):
    """Deterministic compact facts of one transported result mapping.

    The original owner is read as the canonical client reads it. A summary is
    declared transport metadata, never admission or scientific evidence.
    """
    require(isinstance(result, dict), ErrorCode.PROTOCOL_MISMATCH, "Host result must be a mapping")
    classification = result.get("execution_classification")
    report = result.get("native_report")
    construction = report.get("construction") if isinstance(report, dict) else None
    original = classification.get("original_solve_id") if isinstance(classification, dict) else None
    if not original and isinstance(construction, dict):
        original = construction.get("original_native_run_id")
    values = {key: result.get(key) for key in SUMMARY_KEYS}
    values["original_solve_id"] = original
    return {key: _summary_value(values[key]) for key in SUMMARY_KEYS}


def _same_root(left, right):
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _require_run(result, run_root):
    """A result that names its native run directory must name this run root."""
    run_dir = result.get("run_dir")
    if run_root is not None and isinstance(run_dir, str):
        require(os.path.isabs(run_dir) and _same_root(run_dir, os.fspath(run_root)), ErrorCode.OWNERSHIP_MISMATCH,
                "Qualified host result names another native run root")


def _validated_reference(value, *, request_sha256, limits):
    require(isinstance(value, dict) and set(value) == _REFERENCE_KEYS and value["schema"] == REFERENCE_SCHEMA,
            ErrorCode.PROTOCOL_MISMATCH, "Host result reference fields differ from " + REFERENCE_SCHEMA)
    require(isinstance(value["requestSha256"], str) and _SHA256.match(value["requestSha256"]) is not None,
            ErrorCode.PROTOCOL_MISMATCH, "Host result reference request binding is malformed")
    require(request_sha256 is None or value["requestSha256"] == request_sha256, ErrorCode.OWNERSHIP_MISMATCH,
            "Host result reference names another request (stale or foreign run)")
    payload = value["payload"]
    require(isinstance(payload, dict) and set(payload) == _PAYLOAD_KEYS, ErrorCode.PROTOCOL_MISMATCH,
            "Host result payload pin fields differ")
    require(payload["path"] == PAYLOAD_NAME, ErrorCode.OWNERSHIP_MISMATCH,
            "Host result reference names a path other than its fixed owned payload")
    require(payload["schema"] == RESULT_SCHEMA and isinstance(payload["sha256"], str)
            and _SHA256.match(payload["sha256"]) is not None, ErrorCode.PROTOCOL_MISMATCH,
            "Host result payload pin is malformed")
    require(type(payload["byte_count"]) is int and limits.inline_max_bytes < payload["byte_count"] <= limits.max_bytes,
            ErrorCode.PROTOCOL_MISMATCH, "Host result payload size is outside the declared transport bounds")
    bounds = value["limits"]
    require(isinstance(bounds, dict) and all(type(item) is int for item in bounds.values())
            and bounds == limits.to_mapping(), ErrorCode.PROTOCOL_MISMATCH,
            "Host result reference was produced under another transport policy")
    summary = value["summary"]
    require(isinstance(summary, dict) and set(summary) == set(SUMMARY_KEYS)
            and all(type(summary[key]) is type(_summary_value(summary[key])) and summary[key] == _summary_value(summary[key])
                    for key in SUMMARY_KEYS), ErrorCode.PROTOCOL_MISMATCH, "Host result reference summary is malformed")
    return value


def reference_summary(document, *, limits=POLICY):
    """Declared summary of a well-formed reference for read-only inspection.

    It is not admission: only :func:`admit` binds the payload to the terminal
    digest, the request and this summary.
    """
    return dict(_validated_reference(document, request_sha256=None, limits=limits)["summary"])


def _record_failure(stage, request_sha256, step, error, attempted, limits):
    """Durable create-only evidence of a refused or failed publication."""
    try:
        staged = {name + PARTIAL_SUFFIX: _exists(stage / (name + PARTIAL_SUFFIX)) for name in (RESULT_NAME, PAYLOAD_NAME)}
        record = {"schema": FAILURE_SCHEMA, "requestSha256": request_sha256, "step": step,
                  "error_type": type(error).__name__, "message": str(error)[:4096],
                  "attempted_byte_count": attempted, "limits": limits.to_mapping(),
                  "published": {name: _exists(stage / name) for name in (RESULT_NAME, PAYLOAD_NAME)},
                  "staged_members_remaining": staged, "terminal_digest_emitted": False, "result_admitted": False,
                  "meaning": "The host result was not published or not completed; the outer lifecycle fails and "
                             "native evidence under the run root is unchanged."}
        _write(stage, FAILURE_NAME, _document(record, maximum=REFERENCE_MAX_BYTES), maximum=REFERENCE_MAX_BYTES)
    except Exception:
        # The original failure stays the reported outcome.
        pass


def publish(stage, envelope, *, request_sha256, encode=None, limits=POLICY):
    """Publish one host result envelope from the child; returns the terminal pin.

    ``encode`` is the caller's existing envelope encoding (the routing shared
    writer or the canonical document bytes); the default is
    :func:`encode_result`. The returned ``sha256`` is the terminal digest of
    ``result.yaml``. Nothing is created when encoding fails or the result
    exceeds the logical bound; any failure leaves a failure record instead.
    """
    stage = _stage(stage)
    _require_digest(request_sha256, "Host request digest")
    require(isinstance(limits, Limits), ErrorCode.INVALID_INPUT, "Host result transport limits are required")
    step, attempted = "envelope", None
    try:
        _require_envelope(envelope, request_sha256)
        step = "encode"
        raw = (encode or (lambda value: encode_result(value, limits=limits)))(envelope)
        require(isinstance(raw, bytes), ErrorCode.INVALID_INPUT, "Host result encoding must produce bytes")
        step, attempted = "bound", len(raw)
        require(0 < attempted <= limits.max_bytes, ErrorCode.INVALID_INPUT,
                f"Host logical result is {attempted} bytes; the declared transport bound is {limits.max_bytes} "
                "bytes; nothing was published")
        if attempted <= limits.inline_max_bytes:
            step = "inline"
            return {"mode": "inline", "path": RESULT_NAME,
                    **_write(stage, RESULT_NAME, raw, maximum=limits.inline_max_bytes)}
        step = "payload"
        payload = _write(stage, PAYLOAD_NAME, raw, maximum=limits.max_bytes)
        step = "reference"
        reference = {"schema": REFERENCE_SCHEMA, "requestSha256": request_sha256,
                     "payload": {"path": PAYLOAD_NAME, "schema": RESULT_SCHEMA, **payload},
                     "limits": limits.to_mapping(), "summary": result_summary(envelope["result"])}
        maximum = limits.reference_max_bytes
        document = _document(reference, maximum=maximum)
        require(_decode(document, max_bytes=maximum, limits=limits) == reference, ErrorCode.INVALID_INPUT,
                "Host result reference encoding does not round trip")
        pin = _write(stage, RESULT_NAME, document, maximum=maximum)
        return {"mode": "reference", "path": RESULT_NAME, **pin, "payload": {"path": PAYLOAD_NAME, **payload}}
    except BaseException as exc:
        _record_failure(stage, request_sha256, step, exc, attempted, limits)
        raise


def terminal_line(pin):
    """The child's compact stdout line binding ``result.yaml``."""
    return TERMINAL_PREFIX + _require_digest(pin.get("sha256") if isinstance(pin, dict) else None,
                                             "Host terminal digest") + "\n"


def admit(stage, *, terminal_sha256, request_sha256, run_root=None, limits=POLICY, expected=None):
    """Admit the child's terminal result in the control process.

    Returns ``(envelope, identity)``: the exact ``metaclaw.hfss-design-host-result/2``
    envelope and the ``resultIdentity`` record. Callers then apply their
    unchanged ``resolve_result`` and production selection. ``expected`` is a
    sealed release ``resultIdentity`` (:func:`recover`): the retained result
    must equal it, and a reference's payload pin is compared before reading.
    """
    stage = _stage(stage)
    _require_digest(request_sha256, "Host request digest")
    require(isinstance(limits, Limits), ErrorCode.INVALID_INPUT, "Host result transport limits are required")
    require(expected is None or isinstance(expected, dict), ErrorCode.INVALID_INPUT,
            "A sealed host result identity must be a mapping")
    require(isinstance(terminal_sha256, str) and _SHA256.match(terminal_sha256) is not None,
            ErrorCode.PROTOCOL_MISMATCH, "Qualified host terminal result changed: no terminal digest was emitted")
    raw = _read(stage, RESULT_NAME, maximum=limits.inline_max_bytes,
                expected_size=None if expected is None else expected.get("byte_count"))
    require(hashlib.sha256(raw).hexdigest() == terminal_sha256, ErrorCode.PROTOCOL_MISMATCH,
            "Qualified host terminal result changed")
    document = _decode(raw, max_bytes=limits.inline_max_bytes, limits=limits)
    identity = {"path": RESULT_NAME, "sha256": terminal_sha256, "byte_count": len(raw)}
    if document.get("schema") != REFERENCE_SCHEMA:
        envelope = _require_envelope(document, request_sha256)
    else:
        require(len(raw) <= limits.reference_max_bytes, ErrorCode.PROTOCOL_MISMATCH,
                "Host result reference exceeds its compact bound")
        reference = _validated_reference(document, request_sha256=request_sha256, limits=limits)
        pin = reference["payload"]
        sealed = {"path": PAYLOAD_NAME, "sha256": pin["sha256"], "byte_count": pin["byte_count"]}
        require(expected is None or expected.get("payload") == sealed, ErrorCode.OWNERSHIP_MISMATCH,
                "Host result payload pin differs from its sealed release identity")
        payload = _read(stage, PAYLOAD_NAME, maximum=limits.max_bytes, expected_size=pin["byte_count"])
        require(hashlib.sha256(payload).hexdigest() == pin["sha256"], ErrorCode.OWNERSHIP_MISMATCH,
                "Host result payload differs from its pinned reference")
        envelope = _require_envelope(_decode(payload, max_bytes=limits.max_bytes, limits=limits), request_sha256)
        require(result_summary(envelope["result"]) == reference["summary"], ErrorCode.OWNERSHIP_MISMATCH,
                "Host result reference summary differs from its payload run/owner identity")
        identity["payload"] = sealed
    require(expected is None or identity == expected, ErrorCode.OWNERSHIP_MISMATCH,
            "Retained host result differs from its sealed release identity")
    _require_run(envelope["result"], run_root)
    _stage(stage)  # No ancestor became a link or reparse point while admitting.
    return envelope, identity


def _host_stage(run_root):
    require(isinstance(run_root, (str, os.PathLike)) and os.path.isabs(os.fspath(run_root)), ErrorCode.INVALID_INPUT,
            "Host result recovery requires the absolute native run root")
    root = Path(os.path.abspath(os.fspath(run_root)))
    return root, root.with_name(root.name + "-host")


def _sealed_identity(identity, limits):
    """A release ``resultIdentity`` naming only the fixed members, within finite bounds."""
    def pinned(value, low, high):
        return (isinstance(value, dict) and set(value) == _IDENTITY_KEYS and isinstance(value["sha256"], str)
                and _SHA256.match(value["sha256"]) is not None and type(value["byte_count"]) is int
                and low < value["byte_count"] <= high)
    require(isinstance(identity, dict) and set(identity) in (_IDENTITY_KEYS, _IDENTITY_KEYS | {"payload"})
            and pinned({key: identity[key] for key in _IDENTITY_KEYS}, 0, limits.inline_max_bytes)
            and ("payload" not in identity or pinned(identity["payload"], limits.inline_max_bytes, limits.max_bytes)),
            ErrorCode.PROTOCOL_MISMATCH, "Sealed host result identity is malformed")
    require(identity["path"] == RESULT_NAME and identity.get("payload", {"path": PAYLOAD_NAME})["path"] == PAYLOAD_NAME,
            ErrorCode.OWNERSHIP_MISMATCH, "Sealed host result identity names a member other than its fixed owned files")
    return identity


def recover(run_root, *, limits=POLICY):
    """Read-only recovery of the result one managed host admitted and sealed.

    ``design_host.launch`` writes ``host-release.yaml`` in every outcome, and
    its ``resultIdentity`` only after admitting the child's stdout terminal
    digest. Recovery requires that record to show :data:`HOST_COMPLETION`,
    to name this stage's exact ``request.yaml`` (whose ``run_root`` is this
    run root) and to carry a fixed-name identity; :func:`admit` then reads the
    retained result against that identity. Returns ``(envelope, receipt)``.
    The receipt states transport admission and owned-process release only; the
    result's own native, solver and scientific fields are not interpreted, and
    a native failure result is returned unchanged. A refusal whose code is in
    :data:`NOT_ADMITTED` means no admitted result exists; any other code means
    conflicting, missing or altered evidence. Nothing is written.
    """
    require(isinstance(limits, Limits), ErrorCode.INVALID_INPUT, "Host result transport limits are required")
    root, stage = _host_stage(run_root)
    require(_exists(stage), ErrorCode.UNKNOWN_COMPLETION,
            "No managed host stage exists for this run root; host completion is unknown")
    stage = _stage(stage)
    require(_exists(stage / RELEASE_NAME), ErrorCode.UNKNOWN_COMPLETION,
            "The managed host release is not recorded; host completion is unknown")
    release = _decode(_read(stage, RELEASE_NAME, maximum=RELEASE_MAX_BYTES), max_bytes=RELEASE_MAX_BYTES,
                      limits=limits)
    require(_RELEASE_KEYS <= set(release), ErrorCode.PROTOCOL_MISMATCH,
            "Managed host release lacks its completion fields")
    request_raw = _read(stage, REQUEST_NAME, maximum=limits.inline_max_bytes)
    request = _decode(request_raw, max_bytes=limits.inline_max_bytes, limits=limits)
    require(request.get("schema") == REQUEST_SCHEMA, ErrorCode.PROTOCOL_MISMATCH,
            "Managed host request schema differs from " + REQUEST_SCHEMA)
    require(isinstance(request.get("run_root"), str) and os.path.isabs(request["run_root"])
            and _same_root(request["run_root"], root), ErrorCode.OWNERSHIP_MISMATCH,
            "Managed host request names another native run root")
    request_sha256 = hashlib.sha256(request_raw).hexdigest()
    require(release["requestSha256"] == request_sha256, ErrorCode.OWNERSHIP_MISMATCH,
            "Managed host release names another request (stale or foreign run)")
    require(release["processReleaseVerified"] is True, ErrorCode.CLEANUP_FAILED,
            "Managed host process release is not verified; no result is recovered")
    failure = release["failure"]
    require(type(release["exitCode"]) is int and release["exitCode"] == 0 and release["timedOut"] is False
            and release["jobTerminationPerformed"] is False and failure is None, ErrorCode.NATIVE_FAILURE,
            "Managed host completion admitted no result (exitCode={!r}, timedOut={!r}, jobTerminationPerformed={!r}, "
            "failure={!r})".format(release["exitCode"], release["timedOut"], release["jobTerminationPerformed"],
                                   failure.get("type") if isinstance(failure, dict) else failure))
    require(release["resultIdentity"] is not None, ErrorCode.PROTOCOL_MISMATCH,
            "A completed managed host release records no admitted result identity")
    sealed = _sealed_identity(release["resultIdentity"], limits)
    envelope, identity = admit(stage, terminal_sha256=sealed["sha256"], request_sha256=request_sha256, run_root=root,
                               limits=limits, expected=sealed)
    return envelope, {"schema": RECOVERY_SCHEMA, "run_root": str(root), "request_sha256": request_sha256,
                      "transport": "reference" if "payload" in identity else "inline", "result_identity": identity,
                      "host_completion": {key: release[key] for key in HOST_COMPLETION}, "result_admitted": True,
                      "scope": "managed-host transport admission and owned process release only; the result's own "
                               "native, solver and scientific fields are not interpreted"}


def execution_record(result, *, max_bytes=INLINE_MAX_BYTES):
    """A caller's retained execution record under its ordinary YAML bound.

    A result whose ordinary encoding fits is returned unchanged. A larger one
    keeps every other member (flags, paths, hashes, production selection, host
    execution, API reply) and replaces only :data:`BULK_KEYS` with one typed
    omission. The omitted data stay in the run's owned native artifacts and in
    the managed host transport. It is a record, never a result for consumers.
    """
    require(isinstance(result, dict), ErrorCode.INVALID_INPUT, "Execution record requires a result mapping")
    require(type(max_bytes) is int and 0 < max_bytes <= INLINE_MAX_BYTES, ErrorCode.INVALID_INPUT,
            "Execution record bound may only tighten the ordinary 16 MiB bound")
    try:
        ordinary = len(encode_result(result))
    except HfssApiError:
        ordinary = None  # Beyond the logical codec bounds: certainly beyond this one.
    if ordinary is not None and ordinary <= max_bytes:
        return result
    omitted = [key for key in BULK_KEYS if key in result]
    require(omitted and OMISSION_KEY not in result, ErrorCode.INVALID_INPUT,
            "Execution record exceeds its bound without omittable logical members")
    record = {key: value for key, value in result.items() if key not in BULK_KEYS}
    record[OMISSION_KEY] = {"schema": OMISSION_SCHEMA, "omitted_keys": omitted, "ordinary_byte_count": ordinary,
                            "bound_bytes": max_bytes,
                            "retained_by": "owned native artifacts named in paths, artifact_evidence and "
                                           "production_exports, and the managed host result transport"}
    require(len(encode_result(record)) <= max_bytes, ErrorCode.INVALID_INPUT,
            "Execution record still exceeds its bound after omitting logical members")
    return record
