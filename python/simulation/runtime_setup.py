"""Saved, non-secret defaults for the runtime's actual tool workflows."""
from __future__ import annotations

from copy import deepcopy
import threading

from metaclaw_core import yaml_io
from simulation.provider_settings import ProviderSettingsStore, canonical_settings_path


SCHEMA = "metaclaw.runtime-setup/1"
TOOLS = (
    ("unit_cell", "Unit Cell Designer", "/3d", True, (("hfss_simir", "HFSS · optional EM verification"),)),
    ("ris", "Metasurface Designer", "/scene", False, (("sionna", "Sionna RT"), ("witwin-rayd", "WiTwin Channel / RayD"))),
    ("filter", "Filter Designer", "/filter", False, (
        ("filterlib", "MetaClaw filterlib · analytical synthesis"),
        ("nuhertz_filtersolutions", "PyAEDT · Ansys Nuhertz FilterSolutions"),
    )),
    ("antenna", "Antenna Studio", "/antenna", True, (("witwin_maxwell", "WiTwin Maxwell · antenna design"), ("pngf", "PNGF · retained workflow"))),
    ("calculator", "RF Calculator", "/calc", True, (("analytical_rf", "MetaClaw RF calculators"),)),
    ("simulation", "Simulation planner", "#simulation", True, (("skill_profile", "Use the reviewed skill's solver"),)),
)
_store = None


class SetupConflict(ValueError):
    pass


def initial_settings():
    return {"revision": 0, "default_llm": {"provider": "runtime", "model": ""}, "tools": {
        key: {"llm": {"provider": "runtime" if uses_llm else "none", "model": ""}, "solver": solvers[0][0]}
        for key, _, _, uses_llm, solvers in TOOLS
    }}


class RuntimeSetupStore:
    _writer_lock = ProviderSettingsStore._writer_lock

    def __init__(self, path, providers, installed_models):
        self.path = canonical_settings_path(path)
        self.providers = providers
        self.installed_models = installed_models
        self.lock = threading.RLock()

    def read(self):
        with self.lock:
            try:
                if not self.path.exists():
                    legacy = self.path.with_suffix(".json")
                    if not legacy.exists():
                        return initial_settings()
                    with self._writer_lock():
                        if not self.path.exists():
                            value = yaml_io.read_yaml(legacy, max_bytes=32768)
                            self.validate(value, check_availability=False)
                            yaml_io.write_yaml(self.path, value, max_bytes=32768)
                value = yaml_io.read_yaml(self.path, max_bytes=32768)
                self.validate(value, check_availability=False)
                return value
            except (ValueError, OSError, TypeError, KeyError) as exc:
                raise ValueError("Saved runtime defaults cannot be read. Repair runtime-setup.yaml or its retained legacy import on the runtime computer.") from exc

    def validate(self, value, *, check_availability=True):
        if not isinstance(value, dict) or set(value) != {"revision", "default_llm", "tools"}:
            raise ValueError("Expected a revision, default LLM and tool defaults.")
        if type(value["revision"]) is not int or value["revision"] < 0:
            raise ValueError("Invalid settings revision.")
        if not isinstance(value["tools"], dict) or set(value["tools"]) != {tool[0] for tool in TOOLS}:
            raise ValueError("Send defaults for every supported tool.")
        providers = {p["id"]: p for p in self.providers()["providers"] if p["id"] != "local_hf"}
        local_models = None
        remote_models = None

        def llm(selection):
            nonlocal local_models, remote_models
            if not isinstance(selection, dict) or set(selection) != {"provider", "model"}:
                raise ValueError("An LLM selection needs provider and model fields.")
            provider, model = selection["provider"], selection["model"]
            if not isinstance(provider, str) or not isinstance(model, str) or len(model) > 256 or model != model.strip() or any(ord(c) < 32 for c in model):
                raise ValueError("Invalid provider or model name.")
            if provider in {"runtime", "none"}:
                if model:
                    raise ValueError("An inherited or disabled LLM must not specify a model.")
                return
            if provider not in providers or not model:
                raise ValueError("Choose a supported provider and a model.")
            if check_availability:
                if provider == "ollama":
                    if local_models is None:
                        local_models = {entry["name"] for entry in self.installed_models()}
                    if model not in local_models:
                        raise ValueError("Choose an installed Ollama model; refresh the model list.")
                elif provider == "remote_ollama":
                    if remote_models is None:
                        from simulation.remote_llm import selected_models
                        remote_models = {entry["name"] for entry in selected_models()}
                    if model not in remote_models:
                        raise ValueError("Choose an installed model on the selected Remote GPU preset; connect and refresh its models.")
                elif not providers[provider]["configured"]:
                    raise ValueError("Configure this provider in Runtime setup before selecting it.")

        llm(value["default_llm"])
        for key, _, _, uses_llm, solvers in TOOLS:
            item = value["tools"][key]
            if not isinstance(item, dict) or set(item) != {"llm", "solver"} or item["solver"] not in {s[0] for s in solvers}:
                raise ValueError("Choose a supported solver for " + key + ".")
            llm(item["llm"])
            if not uses_llm and item["llm"] != {"provider": "none", "model": ""}:
                raise ValueError(key + " does not use an LLM in its current workflow.")

    def save(self, value):
        self.validate(value)
        with self.lock, self._writer_lock():
            current = self.read()
            if value["revision"] != current["revision"]:
                raise SetupConflict("Defaults changed in another page. Reload defaults before saving.")
            saved = deepcopy(value)
            saved["revision"] += 1
            yaml_io.write_yaml(self.path, saved, overwrite=True, max_bytes=32768)
            return saved

    def selection(self, tool=None):
        settings = self.read()
        value = settings["tools"][tool]["llm"] if tool else settings["default_llm"]
        if value["provider"] == "runtime":
            value = settings["default_llm"]
        return None if value["provider"] == "runtime" else deepcopy(value)

    def payload(self):
        settings = self.read()
        providers = self.providers()
        return {"success": True, "schema": SCHEMA, "revision": settings["revision"],
                "default_llm": settings["default_llm"], "startup_llm": {key: providers.get(key) for key in ("provider", "model", "provider_label", "kind")},
                "providers": [p for p in providers["providers"] if p["id"] != "local_hf"],
                "tools": [{"id": key, "label": label, "href": href, "llm_enabled": uses_llm,
                           **settings["tools"][key], "solvers": [{"id": sid, "label": title} for sid, title in solvers]}
                          for key, label, href, uses_llm, solvers in TOOLS]}


def configure(path, providers, installed_models):
    global _store
    _store = RuntimeSetupStore(path, providers, installed_models)
    return _store


def tool_llm(tool=None):
    """None preserves the existing environment selection, without changing it."""
    return _store.selection(tool) if _store else None
