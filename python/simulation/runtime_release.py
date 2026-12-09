"""Release dates and callable browser features; solver readiness stays separate.

The shared YAML file is embedded in the web build and packaged with the runtime.
Read it once at startup so replacing installed files cannot relabel a running
process. Missing metadata keeps discovery and job recovery available, but never
advertises or dispatches a release-gated feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from metaclaw_core.yaml_io import loads
from pathlib import Path
import re

from flask import Flask, request
try:
    from .yaml_http import yamlify, yaml_request
except ImportError:
    from yaml_http import yamlify, yaml_request


RELEASE_PATH = Path(__file__).with_name("runtime-release.yaml")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{3})?Z\Z")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")

# These are runtime API functions, not declarations that an external service,
# GPU, license, solver result, or convergence check is ready.
CAPABILITY_ENDPOINTS = {
    "runtime.setup": ("api_runtime_setup",),
    "runtime.providers": ("api_runtime_providers",),
    "antenna.pngf": ("api_antenna_live",),
    "antenna.flexible": ("api_antenna_live",),
    "antenna.witwin": ("api_antenna_live",),
    "antenna.studio": ("api_antenna_live",),
    "antenna.workspace": ("api_antenna_live",),
    "antenna.model-placement": ("api_antenna_live",),
    "simulation.plan": ("api_simulation_plan",),
    "design.native": (
        "api_design_unit_cell", "api_filter_canonical_hfss",
        "api_simulation_run", "api_design_native_s11",
    ),
    "scene.ris": ("scene_native_ris",),
    "rf.calculate": ("api_calc",),
    "filter.studio": (
        "api_filter_studio_presets", "api_filter_studio_evaluate", "api_filter_studio_jobs_start",
        "api_filter_studio_job", "api_filter_studio_job_stop", "api_filter_studio_job_export",
    ),
    "filter.studio.history": ("api_filter_studio_jobs", "api_filter_studio_job", "api_filter_studio_job_export"),
    "lens.designer": ("lens_capabilities", "lens_jobs", "lens_submit", "lens_status", "lens_cancel", "lens_result", "lens_artifact"),
}
_DIRECT_FEATURES = {
    "api_runtime_setup": "runtime.setup",
    "api_runtime_providers": "runtime.providers",
    "api_simulation_plan": "simulation.plan",
    "api_design_unit_cell": "design.native",
    "api_filter_canonical_hfss": "design.native",
    "api_calc": "rf.calculate",
    # Stopping an existing Filter Studio job stays ungated across upgrades, like cancellation.
    "api_filter_studio_evaluate": "filter.studio",
    "api_filter_studio_jobs_start": "filter.studio",
    "lens_submit": "lens.designer",
}


def _capability_owner_is_callable(app: Flask, capability: str) -> bool:
    if capability != 'antenna.flexible':
        return True
    try:
        from simulation.flexible_antenna_service import FlexibleAntennaService
    except ImportError:
        return False

    owner = app.extensions.get('metaclaw_flexible_antenna')
    proxy = app.extensions.get('metaclaw_antenna_proxy')
    route = app.view_functions.get('api_antenna_live')
    if not isinstance(owner, FlexibleAntennaService) or proxy is None or not callable(route):
        return False
    handler = getattr(proxy, 'flexible_handler', None)
    return (getattr(route, '_metaclaw_antenna_proxy', None) is proxy
            and callable(handler) and getattr(handler, '__self__', None) is owner
            and getattr(handler, '__func__', None) is FlexibleAntennaService.dispatch)


def _release_timestamp(value: object) -> str:
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        raise ValueError("Expected a UTC release timestamp")
    datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ" if "." in value else "%Y-%m-%dT%H:%M:%SZ")
    return value


@dataclass(frozen=True)
class RuntimeRelease:
    version: str | None
    declared_capabilities: frozenset[str]
    error: str | None = None

    def capabilities(self, app: Flask) -> list[str]:
        registered = {rule.endpoint for rule in app.url_map.iter_rules()}
        return sorted(
            capability for capability, endpoints in CAPABILITY_ENDPOINTS.items()
            if capability in self.declared_capabilities and _capability_owner_is_callable(app, capability) and all(
                endpoint in registered and callable(app.view_functions.get(endpoint))
                for endpoint in endpoints
            )
        )

    def payload(self, app: Flask) -> dict:
        payload = {"releaseVersion": self.version, "capabilities": self.capabilities(app)}
        if self.error:
            payload["releaseMetadataError"] = self.error
        return payload


def load_runtime_release(path: Path = RELEASE_PATH) -> RuntimeRelease:
    """Malformed or absent installed metadata never manufactures a current date."""
    try:
        with path.open("r", encoding="utf-8") as source:
            raw = source.read(16_385)
        if len(raw) > 16_384:
            raise ValueError("Release metadata is too large")
        metadata = loads(raw)
        if not isinstance(metadata, dict):
            raise ValueError("Release metadata must be an object")
        version = _release_timestamp(metadata.get("version"))
        required = _release_timestamp(metadata.get("requiredRuntimeVersion"))
        if datetime.fromisoformat(required) > datetime.fromisoformat(version):
            raise ValueError("Minimum runtime cannot be newer than the release")
        features = metadata.get("featureRequirements")
        if not isinstance(features, dict) or not features or len(features) > 64:
            raise ValueError("Release features are missing or invalid")
        capabilities = set()
        for name, requirements in features.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ValueError("Invalid feature name")
            if not isinstance(requirements, list) or not 1 <= len(requirements) <= 32:
                raise ValueError("Invalid feature requirements")
            if any(not isinstance(item, str) or not _NAME.fullmatch(item) for item in requirements):
                raise ValueError("Invalid capability name")
            if len(requirements) != len(set(requirements)):
                raise ValueError("Duplicate feature requirements")
            capabilities.update(requirements)
        return RuntimeRelease(version, frozenset(capabilities))
    except FileNotFoundError:
        return RuntimeRelease(None, frozenset(), "Runtime release metadata is missing. Upgrade or repair the runtime.")
    except (OSError, UnicodeError, ValueError, TypeError):
        return RuntimeRelease(None, frozenset(), "Runtime release metadata is invalid. Upgrade or repair the runtime.")


def _requested_capability() -> str | None:
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    endpoint = request.endpoint
    if endpoint in _DIRECT_FEATURES:
        return _DIRECT_FEATURES[endpoint]
    if endpoint in {"api_antenna_live", "scene_native_ris"}:
        arguments = request.view_args or {}
        parts = str(arguments.get("path", arguments.get("subpath", ""))).split("/")
        # Existing job cancellation and recovery must work across upgrades.
        if parts[-1] == "cancel":
            return None
        if endpoint == "scene_native_ris":
            return "scene.ris" if parts == ["jobs"] else None
        if parts[0] == "workspace":
            return "antenna.workspace"
        if parts[0] == "flexible":
            return "antenna.flexible" if (parts[1:] == ["jobs"] or
                len(parts) == 4 and parts[1] == "jobs" and parts[3] == "resume") else None
        if parts[0] == "witwin":
            if parts[1:] == ["studio", "model-placement"]:
                return "antenna.model-placement"
            if parts[1:] in (["studio", "jobs"], ["studio", "setup"], ["studio", "placement"]):
                return "antenna.studio"
            return "antenna.witwin" if parts[1:] in (["jobs"], ["setup"]) else None
        return "antenna.pngf" if parts in (["jobs"], ["environments"]) else None
    if endpoint == "api_simulation_run":
        data = yaml_request(silent=True)
        if isinstance(data, dict) and str(data.get("engine") or "").strip().lower() == "hfss_simir":
            return "design.native"
    return None


def install_runtime_release(app: Flask, *, path: Path = RELEASE_PATH) -> RuntimeRelease:
    """Install after authentication; keep reads, pairing, and cancellation intact."""
    existing = app.extensions.get("metaclaw_runtime_release")
    if existing is not None:
        return existing
    release = load_runtime_release(path)
    app.extensions["metaclaw_runtime_release"] = release

    @app.before_request
    def _runtime_feature_gate():
        capability = _requested_capability()
        if capability is None or capability in release.capabilities(app):
            return None
        response = yamlify({
            "success": False,
            "error": release.error or f"This runtime does not support {capability}. Upgrade the runtime.",
            "code": "runtime_capability_unavailable",
            "capability": capability,
            **release.payload(app),
        })
        response.status_code = 409
        response.headers["Cache-Control"] = "no-store"
        return response

    return release
