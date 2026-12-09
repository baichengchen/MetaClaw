"""Configurator bridge: handshake, hosted-origin CORS, and pairing.

The MetaClaw configurator is a browser page that connects to the loopback
control plane the way a flight-controller configurator connects to a board.
Two deployments are supported:

* **Local.** The runtime serves ``/configurator`` itself.  Requests are
  same-origin, so the existing host/origin guard rails and the optional
  control token apply unchanged.
* **Hosted.** The same page is served from an operator-configured origin
  (``METACLAW_CONFIGURATOR_ORIGINS``).  A hosted page may only talk to the
  runtime after pairing: the runtime shows a short pairing code locally, or
  an explicit launcher opt-in authorizes automatic pairing for an exact HTTPS
  origin. The hosted page receives a short-lived session token,
  and every later request carries that token.  Browsers additionally require
  CORS headers and, for a public page reaching loopback, a private-network
  preflight answer; both are emitted here for allowlisted origins only.

Nothing in this module widens what an *unlisted* origin can do.  Without an
allowlist entry there is no CORS header, no preflight answer, no pairing
grant, and the cross-origin mutation block in :mod:`web_security` stays in
force.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hmac
import ipaddress
import os
import re
import secrets
import threading
import time
from typing import Any, Callable, Deque, Iterable, Mapping, Optional
from urllib.parse import urlsplit

from flask import Flask, Response, current_app, g, make_response, request
try:
    from .yaml_http import yamlify, yaml_request, yaml_route
except ImportError:
    from yaml_http import yamlify, yaml_request, yaml_route

from simulation.runtime_release import install_runtime_release

from control_auth import (
    AUTH_SOURCE_SESSION,
    CONTROL_TOKEN_HEADER,
    ControlAuthenticator,
    current_auth_source,
    local_principal_id,
)
from web_security import register_cross_origin_grant, request_candidate_is_same_origin


CONFIGURATOR_ORIGINS_ENV = "METACLAW_CONFIGURATOR_ORIGINS"
CONFIGURATOR_AUTO_PAIR_ORIGINS_ENV = "METACLAW_CONFIGURATOR_AUTO_PAIR_ORIGINS"
CONFIGURATOR_PROTOCOL = "metaclaw.configurator/1"
PAIRING_CODE_DIGITS = 6
PAIRING_CODE_TTL_SECONDS = 10 * 60
PAIRING_SESSION_TTL_SECONDS = 12 * 60 * 60
PAIRING_MAX_ATTEMPTS = 5
PAIRING_ATTEMPT_WINDOW_SECONDS = 5 * 60
PAIRING_LOCKOUT_SECONDS = 5 * 60
MAX_CONFIGURATOR_ORIGINS = 8
CORS_ALLOWED_HEADERS = f"Content-Type, {CONTROL_TOKEN_HEADER}, X-Antenna-Client-Version"
CORS_ALLOWED_METHODS = "GET, POST, OPTIONS"
CORS_EXPOSED_HEADERS = "X-Request-ID"
CORS_MAX_AGE_SECONDS = 600
PRIVATE_NETWORK_REQUEST_HEADER = "Access-Control-Request-Private-Network"
PRIVATE_NETWORK_RESPONSE_HEADER = "Access-Control-Allow-Private-Network"
PAIR_ENDPOINT = "api_configurator_pair"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_CODE_RE = re.compile(rf"\d{{{PAIRING_CODE_DIGITS}}}\Z")
_DNS_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")


class ConfiguratorConfigurationError(ValueError):
    """Raised when the configurator origin allowlist is malformed."""


class PairingRejected(Exception):
    """Raised when a pairing code cannot be redeemed."""

    def __init__(self, reason: str, *, retry_after_seconds: int = 0, attempts_remaining: int = 0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after_seconds = int(retry_after_seconds)
        self.attempts_remaining = int(attempts_remaining)


def normalize_origin(value: object) -> Optional[str]:
    """Return a canonical ``scheme://host[:port]`` origin, or ``None`` if invalid.

    Only ``https`` origins are accepted for remote hosts.  Plain ``http`` is
    allowed solely for loopback hostnames so a locally served copy of the
    configurator on another port can be tested.
    """

    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = urlsplit(text)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        return None
    host = str(parsed.hostname or "").rstrip(".").lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        return None
    default_port = 443 if scheme == "https" else 80
    authority = host if ":" not in host else f"[{host}]"
    if port is not None and port != default_port:
        authority = f"{authority}:{port}"
    return f"{scheme}://{authority}"


def configurator_origins_from_environment(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Parse the comma-separated hosted-origin allowlist (fail closed)."""

    source = os.environ if environ is None else environ
    raw = str(source.get(CONFIGURATOR_ORIGINS_ENV, "") or "")
    origins: list[str] = []
    for part in raw.split(","):
        candidate = part.strip()
        if not candidate:
            continue
        normalized = normalize_origin(candidate)
        if normalized is None:
            raise ConfiguratorConfigurationError(
                f"{CONFIGURATOR_ORIGINS_ENV} entries must be https origins "
                "(or http loopback origins) without a path, for example "
                "https://configurator.example.com."
            )
        if normalized not in origins:
            origins.append(normalized)
    if len(origins) > MAX_CONFIGURATOR_ORIGINS:
        raise ConfiguratorConfigurationError(
            f"At most {MAX_CONFIGURATOR_ORIGINS} configurator origins are supported."
        )
    return tuple(origins)


def _canonical_https_origin(value: str) -> Optional[str]:
    """Require a serialized HTTPS origin, without hostname aliases or paths."""

    normalized = normalize_origin(value)
    if normalized != value or not value.startswith("https://"):
        return None
    host = str(urlsplit(value).hostname or "")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if len(host) > 253 or not all(_DNS_LABEL_RE.fullmatch(label) for label in host.split(".")):
            return None
    return normalized


def configurator_auto_pair_origins_from_environment(
    origins: Iterable[str], environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Read the explicit automatic-pairing opt-in; never expand the CORS list."""

    source = os.environ if environ is None else environ
    entries = str(source.get(CONFIGURATOR_AUTO_PAIR_ORIGINS_ENV, "") or "").split(",")
    return _validate_auto_pair_origins(entries, origins)


def _validate_auto_pair_origins(entries: Iterable[str], origins: Iterable[str]) -> tuple[str, ...]:
    allowed = frozenset(origins)
    result: list[str] = []
    for entry in entries:
        candidate = str(entry).strip()
        if not candidate:
            continue
        if _canonical_https_origin(candidate) is None or candidate not in allowed:
            raise ConfiguratorConfigurationError(
                f"{CONFIGURATOR_AUTO_PAIR_ORIGINS_ENV} entries must be exact canonical HTTPS "
                f"origins already listed in {CONFIGURATOR_ORIGINS_ENV}."
            )
        if candidate not in result:
            result.append(candidate)
    if len(result) > MAX_CONFIGURATOR_ORIGINS:
        raise ConfiguratorConfigurationError(
            f"At most {MAX_CONFIGURATOR_ORIGINS} automatic pairing origins are supported."
        )
    return tuple(result)


@dataclass(frozen=True)
class PairingResult:
    token: str
    principal_id: str
    expires_in_seconds: int


class PairingService:
    """Single-use, time-limited pairing codes that mint session tokens."""

    def __init__(
        self,
        authenticator: ControlAuthenticator,
        *,
        principal_id_getter: Callable[[], str] = local_principal_id,
        code_ttl_seconds: float = PAIRING_CODE_TTL_SECONDS,
        session_ttl_seconds: float = PAIRING_SESSION_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._authenticator = authenticator
        self._principal_id_getter = principal_id_getter
        self._code_ttl = max(30.0, float(code_ttl_seconds))
        self._session_ttl = float(session_ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._code: Optional[str] = None
        self._code_expires_at = 0.0
        self._attempts: Deque[float] = deque()
        self._locked_until = 0.0
        self._automatic_grants: Deque[float] = deque()

    def _rotate_locked(self, now: float) -> str:
        self._code = f"{secrets.randbelow(10 ** PAIRING_CODE_DIGITS):0{PAIRING_CODE_DIGITS}d}"
        self._code_expires_at = now + self._code_ttl
        return self._code

    def _current_locked(self, now: float) -> str:
        if self._code is None or now >= self._code_expires_at:
            return self._rotate_locked(now)
        return self._code

    def current_code(self) -> tuple[str, int]:
        """Return the live code and its remaining validity in seconds."""

        now = self._clock()
        with self._lock:
            code = self._current_locked(now)
            remaining = max(0, int(round(self._code_expires_at - now)))
            return code, remaining

    def rotate(self) -> str:
        now = self._clock()
        with self._lock:
            return self._rotate_locked(now)

    def _prune_attempts_locked(self, now: float) -> None:
        while self._attempts and now - self._attempts[0] > PAIRING_ATTEMPT_WINDOW_SECONDS:
            self._attempts.popleft()

    def status(self) -> dict[str, Any]:
        """Non-secret pairing status for the handshake payload."""

        now = self._clock()
        with self._lock:
            self._current_locked(now)
            self._prune_attempts_locked(now)
            locked_for = max(0, int(round(self._locked_until - now)))
            return {
                "code_expires_in_seconds": max(0, int(round(self._code_expires_at - now))),
                "locked_for_seconds": locked_for,
                "attempts_remaining": (
                    0 if locked_for else max(0, PAIRING_MAX_ATTEMPTS - len(self._attempts))
                ),
            }

    def redeem(self, supplied: object, *, label: str = "") -> PairingResult:
        """Exchange a correct pairing code for a session token exactly once."""

        candidate = re.sub(r"[\s-]", "", str(supplied or ""))
        now = self._clock()
        with self._lock:
            if now < self._locked_until:
                raise PairingRejected(
                    "locked", retry_after_seconds=int(round(self._locked_until - now))
                )
            self._prune_attempts_locked(now)
            if len(self._attempts) >= PAIRING_MAX_ATTEMPTS:
                self._locked_until = now + PAIRING_LOCKOUT_SECONDS
                self._attempts.clear()
                raise PairingRejected("locked", retry_after_seconds=PAIRING_LOCKOUT_SECONDS)
            self._attempts.append(now)
            expected = self._current_locked(now)
            well_formed = bool(_CODE_RE.fullmatch(candidate))
            matched = well_formed and hmac.compare_digest(
                candidate.encode("utf-8"), expected.encode("utf-8")
            )
            if not matched:
                remaining = max(0, PAIRING_MAX_ATTEMPTS - len(self._attempts))
                if remaining == 0:
                    self._locked_until = now + PAIRING_LOCKOUT_SECONDS
                    self._attempts.clear()
                    raise PairingRejected("locked", retry_after_seconds=PAIRING_LOCKOUT_SECONDS)
                raise PairingRejected("invalid", attempts_remaining=remaining)
            principal = self._principal_id_getter()
            token = self._authenticator.issue_session_token(
                principal, ttl_seconds=self._session_ttl, label=label or "configurator"
            )
            # A code is single-use.  Rotate immediately so a shoulder-surfed
            # value cannot be replayed by a second page.
            self._rotate_locked(now)
            self._attempts.clear()
            return PairingResult(
                token=token,
                principal_id=principal,
                expires_in_seconds=int(self._session_ttl),
            )

    def grant_automatic(self, *, label: str) -> PairingResult:
        """Mint a bounded session after the bridge checks the explicit trust policy.

        Successful grants count against a separate fixed-size rate window;
        automatic refreshes cannot reset or consume the manual-code lockout.
        """

        now = self._clock()
        with self._lock:
            while self._automatic_grants and now - self._automatic_grants[0] >= PAIRING_ATTEMPT_WINDOW_SECONDS:
                self._automatic_grants.popleft()
            if len(self._automatic_grants) >= PAIRING_MAX_ATTEMPTS:
                retry = PAIRING_ATTEMPT_WINDOW_SECONDS - (now - self._automatic_grants[0])
                raise PairingRejected("locked", retry_after_seconds=max(1, int(retry) + 1))
            principal = self._principal_id_getter()
            token = self._authenticator.issue_session_token(
                principal, ttl_seconds=self._session_ttl, label=label,
            )
            self._automatic_grants.append(now)
            return PairingResult(token, principal, int(self._session_ttl))


def _request_origin() -> Optional[str]:
    return normalize_origin(request.headers.get("Origin"))


def _request_is_cross_origin() -> bool:
    raw = request.headers.get("Origin") or ""
    if not raw:
        return False
    return not request_candidate_is_same_origin(raw)


def _session_authenticated(authenticator: ControlAuthenticator) -> bool:
    """Whether the active request carries a live session token.

    Falls back to a direct token check when called before the control-auth
    hook has resolved the principal for this request.
    """

    source = current_auth_source()
    if source is not None:
        return source == AUTH_SOURCE_SESSION
    _principal, direct_source = authenticator.authenticate_detailed(
        request.headers.get(CONTROL_TOKEN_HEADER)
    )
    return direct_source == AUTH_SOURCE_SESSION


class ConfiguratorBridge:
    """Runtime-side state for the configurator handshake and pairing."""

    def __init__(
        self,
        *,
        origins: Iterable[str],
        auto_pair_origins: Iterable[str] = (),
        pairing: PairingService,
        authenticator: ControlAuthenticator,
        contract: str,
        fingerprint: str,
        version: str,
        product: str,
        hello_extra: Callable[[], Mapping[str, Any]] | None,
        multi_principal: Callable[[], bool],
    ) -> None:
        self.origins = tuple(origins)
        self.auto_pair_origins = tuple(auto_pair_origins)
        self.pairing = pairing
        self.authenticator = authenticator
        self.contract = contract
        self.fingerprint = fingerprint
        self.version = version
        self.product = product
        self._hello_extra = hello_extra
        self._multi_principal = multi_principal

    # ---- policy -------------------------------------------------------------

    def origin_allowed(self, origin: Optional[str]) -> bool:
        return bool(origin) and origin in self.origins

    def request_origin_allowed(self) -> Optional[str]:
        origin = _request_origin()
        return origin if self.origin_allowed(origin) else None

    def automatic_pairing_available(self) -> bool:
        """Automatic trust applies only to an exact browser origin on loopback."""

        raw = request.headers.get("Origin", "")
        if raw not in self.auto_pair_origins or _canonical_https_origin(raw) is None:
            return False
        if self._multi_principal() or not _request_is_cross_origin():
            return False
        # Do not trust forwarded client addresses or an extra allowed Host.
        try:
            peer = ipaddress.ip_address(request.remote_addr or "")
            if isinstance(peer, ipaddress.IPv6Address) and peer.ipv4_mapped:
                peer = peer.ipv4_mapped
            hostname = urlsplit(f"//{request.host}").hostname
        except ValueError:
            return False
        return peer.is_loopback and hostname in _LOOPBACK_HOSTS

    def allows_unauthenticated_bootstrap(self) -> bool:
        """Permit only hosted discovery and pairing before authentication."""

        if not _request_is_cross_origin() or not self.request_origin_allowed():
            return False
        if request.method == "GET" and request.endpoint == "api_hello":
            return True
        return bool(
            request.method == "POST"
            and request.endpoint == PAIR_ENDPOINT
            and not self._multi_principal()
        )

    def grants_cross_origin_mutation(self, candidate: str) -> bool:
        """Cross-origin grant consulted by :mod:`web_security` for mutations."""

        origin = normalize_origin(candidate)
        if not self.origin_allowed(origin):
            return False
        if self._multi_principal():
            return False
        # The pairing exchange is the only unauthenticated cross-origin write.
        if str(request.endpoint or "") == PAIR_ENDPOINT:
            return True
        return _session_authenticated(self.authenticator)

    # ---- payloads -----------------------------------------------------------

    def hello_payload(self) -> dict[str, Any]:
        cross_origin = _request_is_cross_origin()
        origin = _request_origin()
        paired = _session_authenticated(self.authenticator)
        payload: dict[str, Any] = {
            "success": True,
            "product": self.product,
            "protocol": CONFIGURATOR_PROTOCOL,
            "contract": self.contract,
            "fingerprint": self.fingerprint,
            "version": self.version,
            **current_app.extensions["metaclaw_runtime_release"].payload(current_app),
            "server_time": time.time(),
            "configurator": {
                "origins": list(self.origins),
                "cross_origin": cross_origin,
                "origin_allowed": self.origin_allowed(origin) if cross_origin else True,
                "paired": paired,
                "pairing_required": bool(cross_origin and not paired),
                "automatic_pairing_available": self.automatic_pairing_available(),
                "pairing": self.pairing.status(),
                "multi_principal": self._multi_principal(),
            },
        }
        # The unpaired hosted handshake is discovery, not access to local
        # machine paths, provider configuration, or installed solver metadata.
        if self._hello_extra is not None and (not cross_origin or paired):
            extra = self._hello_extra()
            if isinstance(extra, Mapping):
                for key, value in extra.items():
                    payload.setdefault(str(key), value)
        return payload

    def startup_banner(self) -> str:
        """Console line printed at startup when a hosted origin is configured."""

        if not self.origins:
            return ""
        if self._multi_principal():
            return "[MetaClaw Configurator] Hosted pairing is disabled in multi-principal mode."
        automatic = (
            f"Automatic connection enabled for {', '.join(self.auto_pair_origins)}; no code needed. "
            if self.auto_pair_origins else ""
        )
        manual_origins = tuple(origin for origin in self.origins if origin not in self.auto_pair_origins)
        if not manual_origins:
            return "[MetaClaw Configurator] " + automatic.rstrip()
        code, remaining = self.pairing.current_code()
        minutes = max(1, remaining // 60)
        return (
            f"[MetaClaw Configurator] {automatic}Manual pairing for {', '.join(manual_origins)}. "
            f"Pairing code: {code} (valid {minutes} min; a fresh code is always shown "
            "on the local configurator page)."
        )

    # ---- CORS helpers -------------------------------------------------------

    def apply_cors_headers(self, response: Response, origin: str) -> Response:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Headers"] = CORS_ALLOWED_HEADERS
        response.headers["Access-Control-Allow-Methods"] = CORS_ALLOWED_METHODS
        response.headers["Access-Control-Expose-Headers"] = CORS_EXPOSED_HEADERS
        response.headers["Access-Control-Max-Age"] = str(CORS_MAX_AGE_SECONDS)
        response.headers.add("Vary", "Origin")
        if (
            request.method == "OPTIONS"
            and request.headers.get(PRIVATE_NETWORK_REQUEST_HEADER, "").strip().lower() == "true"
        ):
            # Chrome's Private Network Access / Local Network Access preflight.
            response.headers[PRIVATE_NETWORK_RESPONSE_HEADER] = "true"
        return response


def install_configurator_bridge(
    app: Flask,
    authenticator: ControlAuthenticator,
    *,
    contract: str,
    fingerprint: str,
    version: str = "",
    product: str = "metaclaw",
    hello_extra: Callable[[], Mapping[str, Any]] | None = None,
    origins: Iterable[str] | None = None,
    auto_pair_origins: Iterable[str] | None = None,
    principal_id_getter: Callable[[], str] = local_principal_id,
    multi_principal: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> ConfiguratorBridge:
    """Attach the configurator handshake, CORS policy, and pairing routes."""

    if origins is None:
        allowlist = configurator_origins_from_environment()
    else:
        allowlist = []
        for entry in origins:
            normalized = normalize_origin(entry)
            if normalized is None:
                raise ConfiguratorConfigurationError(f"Invalid configurator origin: {entry!r}")
            if normalized not in allowlist:
                allowlist.append(normalized)
    pairing = PairingService(
        authenticator, principal_id_getter=principal_id_getter, clock=clock
    )
    bridge = ConfiguratorBridge(
        origins=allowlist,
        auto_pair_origins=(
            configurator_auto_pair_origins_from_environment(allowlist)
            if auto_pair_origins is None else _validate_auto_pair_origins(auto_pair_origins, allowlist)
        ),
        pairing=pairing,
        authenticator=authenticator,
        contract=str(contract),
        fingerprint=str(fingerprint),
        version=str(version or ""),
        product=str(product),
        hello_extra=hello_extra,
        multi_principal=multi_principal or (lambda: authenticator.principal_count > 1),
    )
    app.extensions["metaclaw_configurator_bridge"] = bridge
    app.extensions["metaclaw_control_auth_bootstrap"] = bridge.allows_unauthenticated_bootstrap
    register_cross_origin_grant(app, bridge.grants_cross_origin_mutation)

    @app.before_request
    def _configurator_preflight() -> Response | None:
        if not request.path.startswith("/api/"):
            return None
        origin = bridge.request_origin_allowed()
        if request.method == "OPTIONS":
            if origin is None:
                return None
            response = make_response("", 204)
            return bridge.apply_cors_headers(response, origin)
        if not _request_is_cross_origin():
            return None
        if request.endpoint == "api_hello" and request.method == "GET":
            return None
        if request.endpoint == "api_configurator_pairing":
            # Its handler always refuses cross-origin disclosure, including
            # an unpaired caller that has no API session yet.
            return None
        if bridge.allows_unauthenticated_bootstrap():
            return None
        if origin is None or bridge._multi_principal():
            return yamlify({"success": False, "error": "Hosted API access is not allowed."}), 403
        if not _session_authenticated(authenticator):
            return yamlify(
                {"success": False, "error": "Pair this page with the runtime before accessing its APIs.",
                 "pairing_required": True}
            ), 401
        return None

    @app.after_request
    def _configurator_cors(response: Response) -> Response:
        if not request.path.startswith("/api/"):
            return response
        origin = bridge.request_origin_allowed()
        if origin is None:
            return response
        if "Access-Control-Allow-Origin" in response.headers:
            return response
        return bridge.apply_cors_headers(response, origin)

    @app.get("/api/hello")
    @yaml_route
    def api_hello():
        response = yamlify(bridge.hello_payload())
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/configurator/pairing")
    @yaml_route
    def api_configurator_pairing():
        """Reveal the live pairing code to the local page only."""

        if bridge._multi_principal():
            return yamlify(
                {
                    "success": False,
                    "error": "Configurator pairing is unavailable in multi-principal mode.",
                    "code_available": False,
                }
            ), 403
        if _request_is_cross_origin() or _session_authenticated(authenticator):
            return yamlify(
                {
                    "success": False,
                    "error": "Pairing codes are only shown on the runtime's own page.",
                    "code_available": False,
                }
            ), 403
        code, remaining = pairing.current_code()
        return yamlify(
            {
                "success": True,
                "code": code,
                "expires_in_seconds": remaining,
                "origins": list(bridge.origins),
                "hosted_origins_configured": bool(bridge.origins),
                "pairing": pairing.status(),
            }
        )

    @app.post("/api/configurator/pair")
    @yaml_route
    def api_configurator_pair():
        if bridge._multi_principal():
            return yamlify(
                {"success": False, "error": "Configurator pairing is unavailable in multi-principal mode."}
            ), 403
        body = yaml_request(silent=True)
        if not isinstance(body, Mapping):
            return yamlify({"success": False, "error": "A JSON object is required."}), 400
        origin = _request_origin()
        if _request_is_cross_origin() and not bridge.origin_allowed(origin):
            return yamlify(
                {"success": False, "error": "This origin is not allowed to pair with the runtime."}
            ), 403
        try:
            if "automatic" in body:
                if body.get("automatic") is not True or set(body) != {"automatic"}:
                    return yamlify({"success": False, "error": "Use exactly {automatic: true} for automatic pairing."}), 400
                if not bridge.automatic_pairing_available():
                    return yamlify({"success": False, "error": "Automatic pairing is not enabled for this page."}), 403
                result = pairing.grant_automatic(label=origin or "")
            else:
                result = pairing.redeem(body.get("code"), label=origin or "local")
        except PairingRejected as exc:
            if exc.reason == "locked":
                response = yamlify(
                    {
                        "success": False,
                        "error": "Too many pairing attempts. Wait before trying again.",
                        "reason": "locked",
                        "retry_after_seconds": exc.retry_after_seconds,
                    }
                )
                response.headers["Retry-After"] = str(max(1, exc.retry_after_seconds))
                return response, 429
            return yamlify(
                {
                    "success": False,
                    "error": "That pairing code is not valid. Read the current code from the runtime.",
                    "reason": exc.reason,
                    "attempts_remaining": exc.attempts_remaining,
                }
            ), 401
        return yamlify(
            {
                "success": True,
                "token": result.token,
                "principal": result.principal_id,
                "expires_in_seconds": result.expires_in_seconds,
                "protocol": CONFIGURATOR_PROTOCOL,
            }
        )

    @app.post("/api/configurator/unpair")
    @yaml_route
    def api_configurator_unpair():
        revoked = authenticator.revoke_session_token(request.headers.get(CONTROL_TOKEN_HEADER))
        return yamlify({"success": True, "revoked": bool(revoked)})

    install_runtime_release(app)
    return bridge


__all__ = (
    "CONFIGURATOR_ORIGINS_ENV",
    "CONFIGURATOR_AUTO_PAIR_ORIGINS_ENV",
    "CONFIGURATOR_PROTOCOL",
    "CORS_ALLOWED_HEADERS",
    "CORS_ALLOWED_METHODS",
    "PAIRING_CODE_DIGITS",
    "PAIRING_CODE_TTL_SECONDS",
    "PAIRING_MAX_ATTEMPTS",
    "PAIRING_SESSION_TTL_SECONDS",
    "PRIVATE_NETWORK_REQUEST_HEADER",
    "PRIVATE_NETWORK_RESPONSE_HEADER",
    "ConfiguratorBridge",
    "ConfiguratorConfigurationError",
    "PairingRejected",
    "PairingResult",
    "PairingService",
    "configurator_origins_from_environment",
    "configurator_auto_pair_origins_from_environment",
    "install_configurator_bridge",
    "normalize_origin",
)
