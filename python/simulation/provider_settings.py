"""Runtime-owned provider configuration; secret values never enter API payloads.

Windows DPAPI protects the complete settings document for the current OS user.
No plaintext credential fallback is supported. Saving does not contact providers.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from copy import deepcopy
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit

from metaclaw_core import yaml_io

SCHEMA = "metaclaw.provider-settings/1"
STORAGE_SCHEMA = "metaclaw.provider-settings/2"
MAX_SETTINGS_BYTES = 131072
_store = None


def canonical_settings_path(path):
    """Old explicit .json paths designate a legacy source, never new output."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return path.with_suffix(".yaml")
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Canonical runtime settings require a YAML path.")
    return path


class ProviderSettingsConflict(ValueError):
    pass


class ProviderSettingsUnavailable(RuntimeError):
    pass


class WindowsSecretProtector:
    """User-scoped, non-interactive DPAPI (never machine-wide protection).

    API contract: https://learn.microsoft.com/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata
    """
    def _transform(self, data: bytes, *, decrypt: bool) -> bytes:
        if os.name != "nt":
            raise ProviderSettingsUnavailable("Saving provider settings requires the Windows runtime.")

        class Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

        buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        source, target = Blob(len(data), buffer), Blob()
        crypt = ctypes.WinDLL("crypt32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
        operation.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        operation.restype = wintypes.BOOL
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree.restype = ctypes.c_void_p
        try:
            if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
                raise ProviderSettingsUnavailable("Windows could not unlock or protect provider settings for this user.")
            return ctypes.string_at(target.pbData, target.cbData)
        finally:
            ctypes.memset(buffer, 0, len(data))
            if target.pbData:
                ctypes.memset(target.pbData, 0, target.cbData)
                kernel.LocalFree(target.pbData)

    def protect(self, data: bytes) -> bytes:
        return self._transform(data, decrypt=False)

    def unprotect(self, data: bytes) -> bytes:
        return self._transform(data, decrypt=True)


def _valid_endpoint(provider, value):
    if not value:
        return True
    try:
        parsed = urlsplit(value)
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or "?" in value or "#" in value or "\\" in value or any(c.isspace() for c in value)
                or not 1 <= (parsed.port or (443 if parsed.scheme == "https" else 80)) <= 65535):
            return False
        if provider == "ollama":
            return (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                    and parsed.path.rstrip("/") in {"", "/v1"})
        return parsed.scheme == "https"
    except ValueError:
        return False


class ProviderSettingsStore:
    def __init__(self, path, configs, *, protector=None, environ=None):
        self.path = canonical_settings_path(path)
        self.configs = configs
        self.protector = protector or WindowsSecretProtector()
        self.environ = os.environ if environ is None else environ
        self.lock = threading.RLock()
        self._cache_stamp = None
        self._cache = None
        self.fields = {}
        for provider, config in configs.items():
            if provider == "local_hf":
                self.fields[provider] = {}
                continue
            fields = {"model": (config["model_env"], "Model", False, True, config.get("default_model", ""))}
            if provider != "ollama":
                fields["api_key"] = (config["api_key_env"], "API key", True, True, "")
            if config.get("base_url_env"):
                fields["base_url"] = (config["base_url_env"], "API endpoint", False, False, config.get("default_base_url", ""))
            if provider == "bedrock":
                fields["region"] = ("BEDROCK_REGION", "AWS region", False, True, "us-east-1")
            self.fields[provider] = fields
        self._env_fields = {field[0]: (provider, key) for provider, fields in self.fields.items() for key, field in fields.items()}

    def _validate_values(self, provider, values):
        fields = self.fields.get(provider)
        if not fields or not isinstance(values, dict) or not set(values).issubset(fields):
            raise ValueError("Choose a supported provider and its configuration fields.")
        for key, value in values.items():
            if not isinstance(value, str) or len(value) > (4096 if fields[key][2] else 2048) or value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
                raise ValueError("Provider fields must be bounded text without control characters.")
            if key == "api_key" and any(c.isspace() for c in value):
                raise ValueError("An API key cannot contain whitespace.")
            if key == "model" and (len(value) > 256 or any(c.isspace() for c in value)):
                raise ValueError("Enter a valid provider model identifier.")
            if key == "base_url" and not _valid_endpoint(provider, value):
                raise ValueError("Use HTTPS for an online endpoint, or HTTP localhost for Ollama, without embedded credentials or query parameters.")
            if key == "region" and value and not re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-\d", value):
                raise ValueError("Enter a valid AWS region.")

    def read(self):
        with self.lock:
            if not self.path.exists() and self.path.with_suffix(".json").exists():
                try:
                    with self._writer_lock():
                        if not self.path.exists():
                            value = self._read_document(self.path.with_suffix(".json"), legacy=True)
                            self._write_document(value, overwrite=False)
                except Exception:
                    raise ProviderSettingsUnavailable("Saved provider settings cannot be imported. Use the Windows user that saved them or restore the runtime settings.") from None
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                self._cache_stamp = self._cache = None
                return {"revision": 0, "providers": {}}
            try:
                stamp = (stat.st_mtime_ns, stat.st_size)
                if self._cache is not None and stamp == self._cache_stamp:
                    return deepcopy(self._cache)
                if self.path.is_symlink() or stat.st_size > MAX_SETTINGS_BYTES:
                    raise ValueError()
                value = self._read_document(self.path)
                self._cache, self._cache_stamp = value, stamp
                return deepcopy(value)
            except Exception:
                raise ProviderSettingsUnavailable("Saved provider settings cannot be unlocked. Use the Windows user that saved them or restore the runtime settings.") from None

    def _read_document(self, path, *, legacy=False):
        envelope = yaml_io.read_yaml(path, max_bytes=MAX_SETTINGS_BYTES)
        if (not isinstance(envelope, dict) or set(envelope) != {"schema", "protection", "data"}
                or envelope["schema"] != (SCHEMA if legacy else STORAGE_SCHEMA)
                or envelope["protection"] != "windows-dpapi-user"):
            raise ValueError("Invalid protected settings envelope.")
        data = self.protector.unprotect(base64.b64decode(envelope["data"], validate=True))
        value = yaml_io.loads(data, max_bytes=MAX_SETTINGS_BYTES)
        if (not isinstance(value, dict) or set(value) != {"revision", "providers"}
                or type(value["revision"]) is not int or value["revision"] < 0
                or not isinstance(value["providers"], dict)):
            raise ValueError("Invalid settings document.")
        for provider, values in value["providers"].items():
            self._validate_values(provider, values)
        return value

    def _write_document(self, value, *, overwrite=True):
        protected = self.protector.protect(yaml_io.dumps(value, max_bytes=MAX_SETTINGS_BYTES).encode("utf-8"))
        envelope = {"schema": STORAGE_SCHEMA, "protection": "windows-dpapi-user", "data": base64.b64encode(protected).decode("ascii")}
        yaml_io.write_yaml(self.path, envelope, overwrite=overwrite, max_bytes=MAX_SETTINGS_BYTES)
        self._cache_stamp = self._cache = None

    def _value(self, saved, provider, key):
        env, _, _, _, default = self.fields[provider][key]
        return saved["providers"].get(provider, {}).get(key, self.environ.get(env, "").strip()) or default

    def _endpoint(self, saved, provider):
        value = self._value(saved, provider, "base_url")
        if provider == "bedrock" and not value:
            region = self._value(saved, provider, "region")
            return f"https://bedrock-mantle.{region}.api.aws/v1"
        return value

    def resolve_env(self, name):
        if name not in self._env_fields:
            return self.environ.get(name, "").strip()
        provider, key = self._env_fields[name]
        saved = self.read()
        # Defaults remain the caller's responsibility; a blank override clears
        # startup settings so the existing provider-specific fallback can apply.
        return saved["providers"].get(provider, {}).get(key, self.environ.get(name, "").strip())

    def environment_overrides(self):
        saved = self.read()
        return {self.fields[provider][key][0]: value
                for provider, values in saved["providers"].items() for key, value in values.items()}

    def environment_snapshot(self):
        saved = self.read()
        return {env: saved["providers"].get(provider, {}).get(key, self.environ.get(env, "").strip())
                for env, (provider, key) in self._env_fields.items()}

    def payload(self):
        from simulation.provider_model_catalog import models_for
        saved = self.read()
        providers = []
        for provider, config in self.configs.items():
            fields = []
            for key, (_, label, secret, required, _) in self.fields[provider].items():
                value = self._value(saved, provider, key)
                field = {"id": key, "label": label, "secret": secret, "required": required}
                if secret:
                    field["configured"] = bool(value)
                else:
                    field["value"] = value if key != "base_url" or _valid_endpoint(provider, value) else ""
                fields.append(field)
            configured = (bool(self.resolve_env("OLLAMA_MODEL") or self.resolve_env("OLLAMA_BASE_URL")) if provider == "ollama" else
                          bool(self._value(saved, provider, "api_key")) if provider != "local_hf" else False)
            entry = {"id": provider, "label": config["display_name"], "kind": "local" if provider in {"ollama", "local_hf"} else "online",
                     "configured": configured, "configurable": provider != "local_hf", "fields": fields,
                     "models": models_for(provider)}
            if provider == "local_hf":
                entry["reason"] = "Local Hugging Face uses the reviewed local planner worker and is not available in website tools."
            providers.append(entry)
        return {"success": True, "schema": SCHEMA, "revision": saved["revision"], "providers": providers}

    @contextmanager
    def _writer_lock(self):
        # A second runtime process must not race a revision check and replace.
        # A save can trigger first-read migration under this same lock. The
        # instance RLock makes that nesting reentrant only for its owning thread.
        with self.lock:
            if getattr(self, "_writer_held", False):
                yield
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_suffix(".lock").open("a+b") as handle:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    if not handle.read(1):
                        handle.write(b"0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._writer_held = True
                try:
                    yield
                finally:
                    self._writer_held = False
                    if os.name == "nt":
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle, fcntl.LOCK_UN)

    def save(self, body):
        if not isinstance(body, dict) or set(body) != {"revision", "provider", "values"} or type(body["revision"]) is not int or body["revision"] < 0 or not isinstance(body["provider"], str):
            raise ValueError("Send a provider, settings revision and configuration values.")
        provider, values = body["provider"], body["values"]
        self._validate_values(provider, values)
        with self.lock, self._writer_lock():
            saved = self.read()
            if body["revision"] != saved["revision"]:
                raise ProviderSettingsConflict("Provider settings changed in another page. Reload provider settings before saving.")
            original = deepcopy(saved)
            merged = saved["providers"].setdefault(provider, {})
            for key, value in values.items():
                if not (self.fields[provider][key][2] and not value):
                    merged[key] = value
            for key, (_, _, _, required, _) in self.fields[provider].items():
                if required and not self._value(saved, provider, key):
                    raise ValueError("Enter the required API key, model and provider settings.")
            if "base_url" in self.fields[provider]:
                endpoint = self._endpoint(saved, provider)
                if not _valid_endpoint(provider, endpoint):
                    raise ValueError("Replace the configured endpoint with a valid URL before saving this provider.")
                if (provider != "ollama" and endpoint != self._endpoint(original, provider)
                        and self._value(original, provider, "api_key") and not values.get("api_key")):
                    raise ValueError("Enter the API key again when changing its provider endpoint.")
            saved["revision"] += 1
            self._write_document(saved)
            return self.payload()


def configure(path, configs):
    global _store
    _store = ProviderSettingsStore(path, configs)
    return _store


def resolve_env(name):
    return _store.resolve_env(name) if _store else os.environ.get(name, "").strip()


def environment_overrides():
    """For explicitly owned child processes only; never serialize into responses."""
    return _store.environment_overrides() if _store else {}


def environment_snapshot():
    return _store.environment_snapshot() if _store else None
