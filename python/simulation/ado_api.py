"""Local ADO dispatch behind the existing antenna proxy authentication."""
from __future__ import annotations

import os
from pathlib import Path
import threading

from flask import Response

from metaclaw_core.ado.ollama import ModelIntervention, OllamaClient
from metaclaw_core.ado.contracts import primitive
from metaclaw_core.ado.persistence import MAX_DOCUMENT_BYTES, RevisionConflict, decode
from simulation.yaml_http import yaml_response
from metaclaw_core.ado.service import AdoService
from metaclaw_solvers.pngf_gpu.ado_adapter import repository_capabilities
from simulation.harp_discovery_runtime import DiscoveryError, HarpDiscoveryRuntime

DISCOVERY_CONFIG_ENV = "METACLAW_HARP_DISCOVERY_CONFIG"


def configured_local_model():
    """Read only the existing public model selection through its native API."""
    from simulation.provider_settings import resolve_env
    from simulation.runtime_setup import tool_llm
    selection = tool_llm("antenna")
    if selection is not None:
        return selection["model"] if selection["provider"] in {"ollama", "remote_ollama"} else None
    return (os.environ.get("METACLAW_RUNTIME_OLLAMA_MODEL") or resolve_env("METACLAW_EXTRACTION_MODEL")
            or resolve_env("OLLAMA_MODEL") or None)


class ConfiguredOllamaClient:
    """Resolve current tool selection for each operation; never fall back hosts."""
    def _client_and_target(self):
        from simulation.llm_handler import local_ollama_base_url
        from simulation.runtime_setup import tool_llm
        from simulation.remote_llm import RemoteLLMError, selected_execution_context
        selection = tool_llm("antenna")
        if selection is not None and selection["provider"] not in {"ollama", "remote_ollama"}:
            raise ModelIntervention("OLLAMA_SELECTION_REQUIRED", "Choose Local Ollama or Remote GPU · Ollama for Antenna Studio in Dashboard LLM engine.")
        try:
            if selection and selection["provider"] == "remote_ollama":
                endpoint, target = selected_execution_context()
            else:
                endpoint, target = local_ollama_base_url(), {"provider": "ollama", "preset_id": None, "label": "Local Ollama"}
        except RemoteLLMError as exc:
            raise ModelIntervention(exc.code, str(exc)) from None
        return OllamaClient(endpoint), target

    def _client(self):
        return self._client_and_target()[0]

    def models(self, **kwargs):
        return self._client().models(**kwargs)

    def models_payload(self):
        client, target = self._client_and_target()
        return {"models": client.models(), "default_model": configured_local_model(), "execution_target": target}

    def propose(self, **kwargs):
        client, target = self._client_and_target()
        proposal, receipt = client.propose(**kwargs)
        return proposal, {**receipt, "execution_target": target}


class AdoRuntime:
    """Lazy initialization cannot disturb Basic GA or read credential contents."""
    def __init__(self, root: Path | None = None, service: AdoService | None = None):
        self.root = root or Path(__file__).resolve().parents[2] / ".metaclaw/runtime/ado"
        self.service = service
        self.metamaterial = None
        self.discovery = None
        self.lock = threading.RLock()

    def discovery_runtime(self) -> HarpDiscoveryRuntime:
        """HARP discovery service; configuration path is server-owned (env or runtime default)."""
        with self.lock:
            if self.discovery is None:
                configured = os.environ.get(DISCOVERY_CONFIG_ENV)
                config_path = Path(configured) if configured else Path(__file__).resolve().parents[2] / ".metaclaw/runtime/harp-discovery.yaml"
                self.discovery = HarpDiscoveryRuntime(self.root / "discovery", config_path=config_path)
            return self.discovery

    def _owner(self):
        with self.lock:
            if self.service is None:
                library = []
                configured = os.environ.get("METACLAW_ADO_CONFIGURATION_LIBRARY")
                if configured:
                    path = Path(configured)
                    if path.stat().st_size > 1024 * 1024:
                        raise ValueError("ADO configuration library exceeds 1 MiB")
                    library = decode(path.read_text(encoding="utf-8"))
                    if not isinstance(library, list):
                        raise ValueError("ADO configuration library must be a registered configuration array")
                self.service = AdoService(self.root, model_client=ConfiguredOllamaClient(), library=library,
                    default_model=configured_local_model,
                    capabilities=repository_capabilities, catalog_provider=registered_worker_configurations)
            return self.service

    def handle(self, parts: list[str], method: str, body: dict | None) -> Response:
        try:
            if parts and parts[0] == 'discovery':
                value = self.discovery_runtime().dispatch(parts[1:], method, body)
                return yaml_response(primitive(value), max_bytes=MAX_DOCUMENT_BYTES, headers={'Cache-Control': 'no-store'})
            if parts and parts[0] == 'metamaterial':
                from simulation.surface3d_ado_runtime import MetamaterialAdoRuntime
                with self.lock:
                    if self.metamaterial is None:
                        self.metamaterial = MetamaterialAdoRuntime(self.root / 'metamaterial',
                            model_factory=ConfiguredOllamaClient()._client_and_target)
                value = self.metamaterial.dispatch(parts[1:], method, body)
                return yaml_response(primitive(value), max_bytes=MAX_DOCUMENT_BYTES, headers={'Cache-Control': 'no-store'})
            owner = self._owner()
            if parts == ["models"] and method == "GET" and isinstance(owner.model_client, ConfiguredOllamaClient):
                try:
                    value = owner.model_client.models_payload()
                except (ModelIntervention, OSError) as error:
                    value = {"models": [], "default_model": configured_local_model(), "error": str(error), "code": getattr(error, "code", "MODEL_UNAVAILABLE")}
            else:
                value = owner.dispatch(parts, method, body)
            status = 200
        except RevisionConflict as error:
            value, status = {"error": str(error), "code": "REVISION_CONFLICT"}, 409
        except DiscoveryError as error:
            value, status = {"error": str(error), "code": error.code, "detail": error.detail}, error.status
        except KeyError:
            value, status = {"error": "Unknown saved ADO entity or operation.", "code": "NOT_FOUND"}, 404
        except (ValueError, TypeError, RecursionError) as error:
            value, status = {"error": str(error), "code": "INVALID_ADO_REQUEST"}, 422
        except OSError:
            value, status = {"error": "ADO configuration or artifact storage is unavailable on this runtime.", "code": "ADO_STORAGE_UNAVAILABLE"}, 503
        return yaml_response(primitive(value), status=status, max_bytes=MAX_DOCUMENT_BYTES, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


def registered_worker_configurations():
    """Read one configured loopback worker; no client host/path or job dispatch.

    Reuse the proxy's size bound, absolute deadline and no-redirect transport.
    The explicit GET remains GET even while validating a posted setup draft.
    """
    from simulation.antenna_proxy import AntennaProxy, DEFAULT_ANTENNA_SOLVER_URL, _upstream_address
    endpoint = os.environ.get("ANTENNA_SOLVER_URL", DEFAULT_ANTENNA_SOLVER_URL)
    host, port = _upstream_address(endpoint)
    source = f"http://{'[' + host + ']' if ':' in host else host}:{port}/surface3d/status"
    response = AntennaProxy(endpoint, timeout_seconds=3)._fetch(host, port, "/surface3d/status", None, method="GET")
    if response.status_code != 200:
        raise ValueError("The configured PNGF worker's registered configuration catalog is unavailable. Connect the worker and refresh; saved choices remain retained.")
    value = decode(response.get_data(as_text=True))
    if not isinstance(value, dict) or not isinstance(value.get("contracts"), list):
        raise ValueError("The connected PNGF worker does not expose registered Surface3D physical contracts. Update the worker or configure a reviewed planar library.")
    return {"contracts": value["contracts"], "source_endpoint": source}
