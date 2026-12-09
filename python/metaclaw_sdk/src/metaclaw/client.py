"""Zero-dependency HTTP client for the MetaClaw / MetaHz local Studio Runtime."""

from __future__ import annotations

import copy
import json
import os
import urllib.error
import urllib.request
from typing import Any, Mapping

DEFAULT_BASE_URL = "http://127.0.0.1:5000"

AMPLIFIER_FIELD_POINT: dict[str, Any] = {
    "layout_revision": "ihp-sg13g2-routed-candidate-20260921",
    "physical_parameters": {"access_widening_um": 0.0},
    "circuit_settings": {
        "collector_supply_v": 1.3,
        "base_bias_v": 1.1,
        "drive_dbm": -20.0,
        "temperature_c": 27.0,
        "frequency_ghz": 50.0,
    },
    "source": {"enabled": True},
}


class MetaClawAPIError(RuntimeError):
    """Raised when the MetaClaw runtime returns an HTTP error or invalid payload."""

    def __init__(self, status: int, message: str, body: Any = None) -> None:
        super().__init__(f"MetaClaw API error (HTTP {status}): {message}")
        self.status = status
        self.message = message
        self.body = body


class VnaNamespace:
    """Virtual VNA endpoints (`/api/vna/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run Virtual VNA trace/marker/TDR/limit analysis (`POST /api/vna/analyze`)."""
        return self._client.request("POST", "/api/vna/analyze", payload)

    def export_touchstone(self, payload: Mapping[str, Any]) -> str:
        """Export Touchstone `.s1p`/`.s2p` text (`POST /api/vna/export-touchstone`)."""
        return self._client.request_text("POST", "/api/vna/export-touchstone", payload)


class RficNamespace:
    """RFIC Amplifier and RF arithmetic endpoints (`/api/rfic/*`, `/api/rfic-math/v1/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def amplifier_model(self, project: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Describe the default or project-specific RFIC amplifier model."""
        if project is None:
            return self._client.request("GET", "/api/rfic/amplifier/model")
        return self._client.request("POST", "/api/rfic/amplifier/model", {"project": dict(project)})

    def coupled_field_overlay_project(
        self,
        base_project: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a project configured for the bound 9-port 50 GHz E/H field overlay point."""
        project: dict[str, Any] = copy.deepcopy(dict(base_project)) if base_project is not None else {}
        project["layout_revision"] = AMPLIFIER_FIELD_POINT["layout_revision"]
        project["physical_parameters"] = copy.deepcopy(AMPLIFIER_FIELD_POINT["physical_parameters"])
        settings = dict(project.get("circuit_settings") or {})
        settings.update(AMPLIFIER_FIELD_POINT["circuit_settings"])
        project["circuit_settings"] = settings
        source = dict(project.get("source") or {})
        source.update(AMPLIFIER_FIELD_POINT["source"])
        project["source"] = source
        return project

    def math(self, family: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Call Rust RF arithmetic route (`POST /api/rfic-math/v1/{family}`)."""
        clean_family = family.strip().strip("/")
        if not clean_family:
            raise ValueError("family must be a non-empty route name (e.g. 'filter', 'flexible', 'ports', 'evidence')")
        return self._client.request("POST", f"/api/rfic-math/v1/{clean_family}", payload)


class EmNamespace:
    """EM & Antenna Studio workspace and discovery endpoints (`/api/antenna/live/workspace/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def workspace(self) -> dict[str, Any]:
        """Fetch live EM / Antenna Studio workspace state (`GET /api/antenna/live/workspace`)."""
        return self._client.request("GET", "/api/antenna/live/workspace")

    def start_discovery(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Start a HARP / ADO antenna discovery job (`POST /api/antenna/live/workspace/discoveries`)."""
        return self._client.request("POST", "/api/antenna/live/workspace/discoveries", payload)

    def discovery(self, job_id: str) -> dict[str, Any]:
        """Poll a discovery job record (`GET /api/antenna/live/workspace/discoveries/{job_id}`)."""
        return self._client.request("GET", f"/api/antenna/live/workspace/discoveries/{job_id}")

    def stop_discovery(self, job_id: str) -> dict[str, Any]:
        """Request stop on a discovery job (`POST /api/antenna/live/workspace/discoveries/{job_id}/stop`)."""
        return self._client.request("POST", f"/api/antenna/live/workspace/discoveries/{job_id}/stop", {})


class HarpNamespace:
    """HARP unit-cell solver endpoints (`/api/unit-cell/harp/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def capabilities(self) -> dict[str, Any]:
        """Query HARP unit-cell solver capabilities (`GET /api/unit-cell/harp/capabilities`)."""
        return self._client.request("GET", "/api/unit-cell/harp/capabilities")

    def submit_job(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Submit a HARP unit-cell sweep job (`POST /api/unit-cell/harp/jobs`)."""
        return self._client.request("POST", "/api/unit-cell/harp/jobs", payload)

    def job(self, job_id: str) -> dict[str, Any]:
        """Poll a HARP unit-cell job (`GET /api/unit-cell/harp/jobs/{job_id}`)."""
        return self._client.request("GET", f"/api/unit-cell/harp/jobs/{job_id}")

    def stop_job(self, job_id: str) -> dict[str, Any]:
        """Stop a running HARP unit-cell job (`POST /api/unit-cell/harp/jobs/{job_id}/stop`)."""
        return self._client.request("POST", f"/api/unit-cell/harp/jobs/{job_id}/stop", {})


class BoardNamespace:
    """Board Studio PCB / KiCad endpoints (`/api/board/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def capabilities(self) -> dict[str, Any]:
        """Query Board Studio capabilities (`GET /api/board/capabilities`)."""
        return self._client.request("GET", "/api/board/capabilities")

    def list_boards(self) -> dict[str, Any]:
        """List stored boards (`GET /api/board/boards`)."""
        return self._client.request("GET", "/api/board/boards")

    def get_board(self, board_id: str) -> dict[str, Any]:
        """Fetch a board record (`GET /api/board/boards/{board_id}`)."""
        return self._client.request("GET", f"/api/board/boards/{board_id}")

    def create_empty(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Create an empty KiCad board (`POST /api/board/boards/create-empty`)."""
        return self._client.request("POST", "/api/board/boards/create-empty", payload)

    def create_from_draft(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Create a board from a draft payload (`POST /api/board/boards/create-from-draft`)."""
        return self._client.request("POST", "/api/board/boards/create-from-draft", payload)


class FilterNamespace:
    """Filter Designer & Filter Studio endpoints (`/api/filter/designer/*`, `/api/filter/studio/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def evaluate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate a filter design (`POST /api/filter/designer/evaluate`)."""
        return self._client.request("POST", "/api/filter/designer/evaluate", payload)

    def synthesize(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Synthesize a filter topology (`POST /api/filter/designer/synthesize`)."""
        return self._client.request("POST", "/api/filter/designer/synthesize", payload)

    def studio(
        self,
        subpath: str,
        *,
        method: str = "GET",
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call a Filter Studio route (`/api/filter/studio/{subpath}`)."""
        clean = subpath.strip().lstrip("/")
        return self._client.request(method, f"/api/filter/studio/{clean}", payload)


class LensNamespace:
    """Lens Designer endpoints (`/api/lens/*`)."""

    def __init__(self, client: MetaClawClient) -> None:
        self._client = client

    def capabilities(self) -> dict[str, Any]:
        """Query Lens Designer capabilities (`GET /api/lens/capabilities`)."""
        return self._client.request("GET", "/api/lens/capabilities")

    def list_jobs(self) -> dict[str, Any]:
        """List Lens Designer jobs (`GET /api/lens/jobs`)."""
        return self._client.request("GET", "/api/lens/jobs")

    def submit_job(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Submit a Lens Designer job (`POST /api/lens/jobs`)."""
        return self._client.request("POST", "/api/lens/jobs", payload)

    def job(self, job_id: str) -> dict[str, Any]:
        """Poll a Lens Designer job (`GET /api/lens/jobs/{job_id}`)."""
        return self._client.request("GET", f"/api/lens/jobs/{job_id}")

    def job_result(self, job_id: str) -> dict[str, Any]:
        """Fetch completed Lens Designer job result (`GET /api/lens/jobs/{job_id}/result`)."""
        return self._client.request("GET", f"/api/lens/jobs/{job_id}/result")


class MetaClawClient:
    """Typed client for the MetaClaw / MetaHz local Studio Runtime HTTP API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        resolved_url = base_url or os.environ.get("METACLAW_RUNTIME_URL") or DEFAULT_BASE_URL
        self.base_url = resolved_url.rstrip("/")
        self.token = token if token is not None else os.environ.get("METACLAW_RUNTIME_TOKEN")
        self.timeout = float(timeout)
        self.vna = VnaNamespace(self)
        self.rfic = RficNamespace(self)
        self.em = EmNamespace(self)
        self.harp = HarpNamespace(self)
        self.board = BoardNamespace(self)
        self.filter = FilterNamespace(self)
        self.lens = LensNamespace(self)

    def _headers(self, *, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/plain;q=0.9",
            "User-Agent": "metaclaw-python/0.2.0",
        }
        if content_type:
            headers["Content-Type"] = content_type
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _open(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> bytes:
        normalized_path = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{normalized_path}"
        data: bytes | None = None
        content_type: str | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            content_type = "application/json"
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(content_type=content_type),
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            parsed: Any = raw
            msg = raw or exc.reason or "request failed"
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    msg = str(parsed.get("error") or parsed.get("message") or msg)
            except Exception:
                pass
            raise MetaClawAPIError(exc.code, msg, parsed) from exc

    def request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a JSON HTTP request to the local MetaClaw runtime."""
        raw = self._open(method, path, payload)
        if not raw:
            return {}
        decoded = json.loads(raw.decode("utf-8"))
        if not isinstance(decoded, dict):
            return {"data": decoded}
        return decoded

    def request_text(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> str:
        """Send an HTTP request and return the UTF-8 text body."""
        return self._open(method, path, payload).decode("utf-8")

    def health(self) -> dict[str, Any]:
        """Query runtime health, GPU probe, and license readiness (`GET /api/engine-health`)."""
        return self.request("GET", "/api/engine-health")

    def suite_status(self) -> dict[str, Any]:
        """Query installed runtime suite version and owner readiness (`GET /api/suite/status`)."""
        return self.request("GET", "/api/suite/status")


Client = MetaClawClient
