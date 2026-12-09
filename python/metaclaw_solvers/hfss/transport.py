"""Owned AEDT session lease, pinned PyAEDT transport and explicit close.

Vendor calls stay in the compatibility workers. This module owns the facts they
share: the pinned version tuple, exact PyAEDT transport settings, launch
environment checks, process/endpoint ownership capture and the close receipt.
Importing it starts nothing and imports no vendor package.

Proven local process ownership is not remote authentication. An owned TCP
endpoint is recorded with its observed bind scope; a wildcard listener is never
described as loopback, and no remote client route is offered.
"""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import socket
import sys
import uuid

from .errors import ErrorCode, HfssApiError

PYTHON_VERSION = (3, 11, 7)
PYAEDT_VERSION = "1.0.1"
AEDT_VERSION = "2024.2"
AEDT_FILE_VERSION = "2024.2.0.1"
AEDT_EXE = Path(r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe")
AEDT_SHA256 = "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199"

LEGACY_TRANSPORT = "grpc_plaintext_loopback_client"
WNUA_TRANSPORT = "grpc_wnua"
TRANSPORTS = (LEGACY_TRANSPORT, WNUA_TRANSPORT)
LEGACY_ENV = "PYAEDT_USE_PRE_GRPC_ARGS"
# PyAEDT 1.0.1 silently switches secure local WNUA to remote mTLS when this
# variable exists, so the WNUA route requires its absence.
WNUA_CERTIFICATE_ENV = "ANSYS_GRPC_CERTIFICATES"
REDIRECTION_KEYS = ("PYAEDT_PROCESS_ID", "PYAEDT_DESKTOP_PORT", "PYAEDT_SCRIPT_OBJECT",
                    "PYAEDT_DOC_GENERATION", "PYAEDT_USE_LEGACY_COM")
LOOPBACK_CLIENT = "127.0.0.1"
WILDCARD_ADDRESSES = frozenset({"0.0.0.0", "::", ""})
LOCAL_OWNERSHIP_ONLY = "local_process_ownership_only"
RELEASE_OWNER_KIND = "desktop_session"
LEASE_SCHEMA = "metaclaw.hfss.session-lease/1"
CLEANUP_SCHEMA = "metaclaw.hfss.cleanup-receipt/1"
_SETTINGS = {
    LEGACY_TRANSPORT: {
        "use_grpc_api": True, "grpc_secure_mode": False, "grpc_local": False,
        "grpc_listen_all": False, "enable_screen_logs": False,
        "enable_error_handler": False, "release_on_exception": False,
        "desktop_launch_timeout": 60,
    },
    WNUA_TRANSPORT: {
        "use_grpc_api": None, "grpc_secure_mode": True, "grpc_local": True,
        "grpc_listen_all": False, "enable_screen_logs": False,
        "enable_error_handler": False, "release_on_exception": False,
        "desktop_launch_timeout": 120,
    },
}
# PyAEDT 1.0.1 WNUA sets its client machine to "" for the local channel. The
# legacy pre-gRPC-argument route keeps the explicit loopback client only.
_CLIENT_MACHINES = {LEGACY_TRANSPORT: (LOOPBACK_CLIENT,), WNUA_TRANSPORT: (LOOPBACK_CLIENT, "")}


def _require(ok, code, message):
    if not ok:
        raise HfssApiError(code, message)


def _require_transport(transport):
    _require(transport in TRANSPORTS, ErrorCode.UNSUPPORTED, "Unknown HFSS transport capture mode")


def settings_for(transport):
    _require_transport(transport)
    return dict(_SETTINGS[transport])


def require_pinned_runtime():
    """Exact Windows CPython/PyAEDT tuple, checked before importing the vendor package."""
    _require(os.name == "nt" and sys.version_info[:3] == PYTHON_VERSION, ErrorCode.UNSUPPORTED,
             "Pinned Windows CPython 3.11.7 required")
    _require(importlib.metadata.version("pyaedt") == PYAEDT_VERSION, ErrorCode.UNSUPPORTED,
             "Pinned PyAEDT 1.0.1 required")


def require_installed_aedt(backend):
    _require(backend.sha256_file(AEDT_EXE) == AEDT_SHA256
             and backend.windows_file_version(AEDT_EXE) == AEDT_FILE_VERSION,
             ErrorCode.UNSUPPORTED, "Installed v242 executable changed")


def require_launch_environment(transport, environ=None):
    """Refuse session redirection before any vendor import or launch."""
    _require_transport(transport)
    environ = os.environ if environ is None else environ
    for key in REDIRECTION_KEYS:
        _require(key not in environ, ErrorCode.OWNERSHIP_MISMATCH, "Native session redirection is present: " + key)
    _require(LEGACY_ENV not in environ, ErrorCode.OWNERSHIP_MISMATCH,
             "Legacy launch mode must be scoped to this admitted session")
    if transport == WNUA_TRANSPORT:
        _require(WNUA_CERTIFICATE_ENV not in environ, ErrorCode.UNSUPPORTED,
                 "Local WNUA cannot run with remote gRPC certificates configured: " + WNUA_CERTIFICATE_ENV)


def apply_settings(settings, transport, previous):
    """Apply the pinned settings, recording each prior value before it changes."""
    for key, value in settings_for(transport).items():
        previous[key] = getattr(settings, key)
        setattr(settings, key, value)
    return previous


def restore_settings(settings, previous):
    for key, value in previous.items():
        setattr(settings, key, value)


def reserve_loopback_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((LOOPBACK_CLIENT, 0))
        return probe.getsockname()[1]


def desktop_launch_options(port):
    """The tested PyAEDT 1.0.1 constructor form for a new owned Desktop.

    ``close_on_exit=False`` disables the vendor atexit/``__del__`` close, which
    can fall back to killing a PID. Only :func:`release_owned_session` closes.
    """
    _require(type(port) is int and 0 < port < 65536, ErrorCode.INVALID_INPUT, "Owned Desktop port must be explicit")
    return {"version": AEDT_VERSION, "new_desktop": True, "non_graphical": True,
            "close_on_exit": False, "machine": LOOPBACK_CLIENT, "port": port}


def bind_scope(listeners):
    """Observed exposure of owned TCP listeners; ownership is not authentication."""
    if not listeners:
        return "no_tcp_listener"
    if all(row.get("loopback") is True for row in listeners):
        return "loopback"
    if {str(row.get("address", "")) for row in listeners} & WILDCARD_ADDRESSES:
        return "wildcard"
    return "interface"


def classify_endpoint(transport, listeners, owned_pids):
    """Return (endpoint, listener_owned, listener_loopback_only); foreign rows fail closed."""
    _require_transport(transport)
    _require(isinstance(listeners, list) and all(isinstance(row, dict) for row in listeners),
             ErrorCode.PROTOCOL_MISMATCH, "Listener inventory must be a list of observations")
    owned = all(row.get("process_id") in owned_pids for row in listeners)
    loopback_only = all(row.get("loopback") is True for row in listeners)
    common = {"inventory_available": True, "ownership_verified": True, "bind_scope": bind_scope(listeners),
              "authentication": LOCAL_OWNERSHIP_ONLY}
    if transport == LEGACY_TRANSPORT:
        _require(bool(listeners) and owned, ErrorCode.OWNERSHIP_MISMATCH,
                 "Requested legacy gRPC listener is missing or belongs to another process")
        return {"kind": "tcp", "listeners": listeners, **common}, True, loopback_only
    # WNUA is the supported Windows local route. Depending on the installed v242
    # patch level it presents a named local channel or a process-owned TCP
    # listener (observed bound to 0.0.0.0/::). Keep what the process presents.
    _require(owned, ErrorCode.OWNERSHIP_MISMATCH, "WNUA listener is missing ownership or belongs to another process")
    if listeners:
        return {"kind": "wnua_tcp_process_owned", "tcp_listeners": listeners, **common,
                "coverage": "Observed owned TCP endpoint for the WNUA session; loopback binding is recorded, not assumed"
                }, True, loopback_only
    return {"kind": "wnua_local_channel", "tcp_listeners": [], **common,
            "coverage": "WNUA endpoint is not represented by TCP listener inventory"}, False, None


def capture_owned_session(desktop, *, port, started, backend, run_id, transport, purpose, schema, encoding):
    """Prove exact process ownership before accepting the client's transport identity.

    An unverified process receives no ownership record and therefore no native
    release: it stays with the containing private Job. Once the process is
    proven owned, any later rejection carries ``retained_cleanup_ownership`` so
    the caller releases exactly that child.
    """
    _require_transport(transport)
    pid = getattr(desktop, "aedt_process_id", None)
    _require(type(pid) is int and pid > 0, ErrorCode.OWNERSHIP_MISMATCH, "Desktop did not expose an exact process ID")
    identity = backend.process_identity(pid)
    session_id = backend.windows_session_id(os.getpid())
    _require(identity.get("identity_readable") is True
             and Path(identity["executable"]).resolve() == AEDT_EXE.resolve()
             and identity.get("executable_sha256") == AEDT_SHA256
             and identity["parent_process_id"] == os.getpid()
             and identity["windows_session_id"] == session_id
             and identity["creation_time"] + 2.0 >= started,
             ErrorCode.OWNERSHIP_MISMATCH, "Retained Desktop process is not the newly owned exact v242 child")
    owned = {
        "schema": schema, "encoding": encoding,
        "accepted": False, "cleanup_authorized": True, "purpose": purpose,
        "run_id": run_id, "transport": transport, "process": identity,
        "owned_processes": [identity], "runner_process_id": os.getpid(),
        "runner_windows_session_id": session_id, "launch_started_epoch": started,
        "grpc_port": port, "baseline_aedt_processes": [],
        "grpc_listener_loopback_only": False,
        "session_lease": {"schema": LEASE_SCHEMA, "lease_id": uuid.uuid4().hex, "state": "process_owned",
                          "host": socket.gethostname(), "runner_process_id": os.getpid(),
                          "runner_windows_session_id": session_id, "transport": transport,
                          "requested_port": port, "launch_started_epoch": started,
                          "process_key": {"process_id": pid, "creation_time": identity["creation_time"],
                                          "executable_sha256": identity["executable_sha256"]}},
    }
    try:
        _require(desktop.machine in _CLIENT_MACHINES[transport] and desktop.port == port
                 and str(desktop.aedt_version_id) == AEDT_VERSION
                 and desktop.launched_by_pyaedt is True and desktop.is_grpc_api is True,
                 ErrorCode.OWNERSHIP_MISMATCH, "Retained Desktop client/version/new-session binding differs")
        tokens = identity.get("command_line_tokens", [])
        flags = [index for index, token in enumerate(tokens) if token.casefold() == "-grpcsrv"]
        _require(len(flags) == 1 and flags[0] + 1 < len(tokens) and tokens[flags[0] + 1] == str(port),
                 ErrorCode.OWNERSHIP_MISMATCH, "Owned AEDT did not use the requested legacy port-only launch")
        owned["owned_processes"] = backend.refresh_owned_process_tree(owned)
        pids = {row["process_id"] for row in owned["owned_processes"]}
        listeners = backend.grpc_listener_inventory(port)
        endpoint, listener_owned, loopback_only = classify_endpoint(transport, listeners, pids)
        owned.update(accepted=True, grpc_listeners=listeners, grpc_listener_owned=listener_owned,
                     grpc_listener_loopback_only=loopback_only, grpc_listener_endpoint=endpoint,
                     all_owned_tcp_listeners=backend.owned_process_tcp_listener_inventory(owned["owned_processes"]),
                     requested_client_machine=LOOPBACK_CLIENT, observed_client_machine=desktop.machine,
                     launch_argument_form="port-only", all_owned_listeners_loopback_claimed=False)
        owned["session_lease"].update(state="owned", endpoint_kind=endpoint["kind"], bind_scope=endpoint["bind_scope"])
        return owned
    except Exception as exc:
        exc.retained_cleanup_ownership = owned
        raise


def bind_project_lock(ownership, project_path):
    """Record the owned project and its native lock observation in the lease."""
    if not isinstance(ownership, dict) or not isinstance(ownership.get("session_lease"), dict):
        return None
    path = Path(project_path)
    lock = path.with_name(path.name + ".lock")
    try:
        observed = lock.is_file()
    except OSError:
        observed = None
    record = {"project_path": str(path), "lock_path": str(lock), "lock_observed": observed}
    ownership["session_lease"]["project"] = record
    return record


def cleanup_receipt(release):
    """Separate requested, acknowledged, stopped and cleaned transitions."""
    release = release if isinstance(release, dict) else {}
    cleaned = release.get("success") is True
    return {"schema": CLEANUP_SCHEMA, "release_api": release.get("release_api"),
            "requested": release.get("attempted") is True,
            "acknowledged": release.get("api_release_returned_true") is True,
            "stopped": (release.get("owned_processes_exit_verified") is True
                        and release.get("transport_listener_close_verified") is True),
            "baseline_untouched": (release.get("baseline_processes_untouched") is True
                                   and not release.get("unexpected_new_processes")),
            "cleaned": cleaned, "forced_termination": False,
            "failure": None if cleaned else str(release.get("reason") or "owned_session_cleanup_unverified")}


def release_owned_session(backend, desktop, ownership, baseline, run_id):
    """Explicit close through the installed version's tested Desktop API.

    The generated backend calls ``Desktop.release_desktop(close_projects=True,
    close_on_exit=True)`` for the captured session and verifies owned exits,
    listener closure and the untouched baseline. This is never an OS kill.
    """
    _require(isinstance(ownership, dict) and ownership.get("cleanup_authorized") is True,
             ErrorCode.OWNERSHIP_MISMATCH, "Only a captured owned session can be closed")
    release = backend.release_hfss_desktop(desktop, ownership, baseline, run_id, RELEASE_OWNER_KIND)
    receipt = cleanup_receipt(release)
    lease = ownership.get("session_lease")
    if isinstance(lease, dict):
        lease["state"] = "released" if receipt["cleaned"] else "release_unverified"
        receipt["lease_id"] = lease.get("lease_id")
    return release, receipt
