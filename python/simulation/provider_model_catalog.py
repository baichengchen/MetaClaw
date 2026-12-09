"""Validated, runtime-shipped model suggestions for online provider selectors.

The table is a maintained set of choices, not an account entitlement check or
an exhaustive model allowlist. Custom and previously saved IDs remain usable.
Local Ollama choices come exclusively from the installed-model discovery API.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from metaclaw_core import yaml_io


SCHEMA = "metaclaw.provider-model-catalog/1"
CATALOG_PATH = Path(__file__).with_name("provider-model-catalog.yaml")
ONLINE_PROVIDERS = frozenset({"openai", "claude", "groq", "deepseek", "gemini", "mistral", "bedrock"})
MAX_CATALOG_BYTES = 262144


class ModelCatalogError(ValueError):
    """The shipped provider-model table is missing or malformed."""


def _bounded_text(value, limit, *, identifier=False):
    return (isinstance(value, str) and 1 <= len(value) <= limit and value == value.strip()
            and not any(ord(char) < 32 or ord(char) == 127 or (identifier and char.isspace()) for char in value))


def validate_catalog(value):
    if not isinstance(value, dict) or set(value) != {"schema", "updated_at", "providers"} or value["schema"] != SCHEMA:
        raise ModelCatalogError("The provider model catalog schema is invalid.")
    try:
        updated_at = datetime.fromisoformat(value["updated_at"].replace("Z", "+00:00"))
        if updated_at.tzinfo is None:
            raise ValueError()
    except (AttributeError, TypeError, ValueError):
        raise ModelCatalogError("The provider model catalog needs a dated timestamp with a timezone.") from None
    if not isinstance(value["providers"], dict) or set(value["providers"]) != ONLINE_PROVIDERS:
        raise ModelCatalogError("The provider model catalog must cover every supported online provider.")
    for entry in value["providers"].values():
        if not isinstance(entry, dict) or set(entry) != {"models", "sources"}:
            raise ModelCatalogError("Each provider needs model choices and official source links.")
        models = entry["models"]
        if not isinstance(models, list) or not 1 <= len(models) <= 200:
            raise ModelCatalogError("Each online provider needs a bounded, nonempty model list.")
        seen = set()
        for model in models:
            if (not isinstance(model, dict) or set(model) != {"id", "label"}
                    or not _bounded_text(model["id"], 256, identifier=True)
                    or not _bounded_text(model["label"], 200) or model["id"] in seen):
                raise ModelCatalogError("Model choices need unique identifiers and readable labels.")
            seen.add(model["id"])
        if not isinstance(entry["sources"], list) or not 1 <= len(entry["sources"]) <= 12:
            raise ModelCatalogError("Provider model choices need source links.")
        for source in entry["sources"]:
            try:
                if not _bounded_text(source, 2048, identifier=True):
                    raise ValueError()
                parsed = urlsplit(source)
                if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                    raise ValueError()
            except ValueError:
                raise ModelCatalogError("Model catalog source links must be HTTPS URLs without credentials.") from None
    return value


@lru_cache(maxsize=4)
def _read_catalog(path, modified_ns, size):
    del modified_ns, size  # File metadata invalidates the small process-local cache.
    try:
        with Path(path).open("rb") as source:
            raw = source.read(MAX_CATALOG_BYTES + 1)
        if len(raw) > MAX_CATALOG_BYTES:
            raise ValueError()
        return validate_catalog(yaml_io.loads(raw, max_bytes=MAX_CATALOG_BYTES))
    except (OSError, TypeError, ValueError):
        raise ModelCatalogError("The runtime's provider model catalog is missing or invalid. Update or repair the runtime.") from None


def load_catalog(path=None):
    source = CATALOG_PATH if path is None else Path(path)
    try:
        stat = source.stat()
        if stat.st_size > MAX_CATALOG_BYTES:
            raise ValueError()
    except (OSError, ValueError):
        raise ModelCatalogError("The runtime's provider model catalog is missing or invalid. Update or repair the runtime.") from None
    return deepcopy(_read_catalog(str(source), stat.st_mtime_ns, stat.st_size))


def models_for(provider):
    if provider not in ONLINE_PROVIDERS:
        return []
    return load_catalog()["providers"][provider]["models"]
