"""One-way library migration uses isolated fixtures and never machine state."""
import json  # Explicit legacy-input fixture only.

import pytest

from metaclaw_core import yaml_io
from simulation.materials import store as materials


def test_legacy_import_preserves_input_and_creates_valid_yaml_once(tmp_path):
    payload = materials.create_empty_library_payload()
    legacy, canonical = tmp_path / "library.json", tmp_path / "library.yaml"
    raw = json.dumps(payload).encode("utf-8")
    legacy.write_bytes(raw)
    result = materials.MaterialLibraryStore.import_legacy_json(legacy, canonical)
    assert legacy.read_bytes() == raw
    assert result.payload == payload == materials.MaterialLibraryStore.load(canonical).payload
    assert yaml_io.read_yaml(canonical) == payload
    with pytest.raises(FileExistsError):
        materials.MaterialLibraryStore.import_legacy_json(legacy, canonical)
    assert legacy.read_bytes() == raw


def test_invalid_legacy_input_does_not_publish_or_replace(tmp_path):
    legacy, canonical = tmp_path / "library.json", tmp_path / "library.yaml"
    legacy.write_text('{"schema_version":"bad","materials":[]}', encoding="utf-8")
    with pytest.raises(materials.MaterialValidationError):
        materials.MaterialLibraryStore.import_legacy_json(legacy, canonical)
    assert not canonical.exists()
    legacy.write_text('{"materials":[],"materials":[]}', encoding="utf-8")
    with pytest.raises(materials.MaterialLibraryError):
        materials.MaterialLibraryStore.import_legacy_json(legacy, canonical)
    assert not canonical.exists()


def test_default_create_cannot_hide_an_existing_legacy_library(tmp_path, monkeypatch):
    legacy, canonical = tmp_path / "library.json", tmp_path / "library.yaml"
    legacy.write_text("retained input is not opened by default selection", encoding="utf-8")
    monkeypatch.setattr(materials, "DEFAULT_LIBRARY_PATH", canonical)
    monkeypatch.delenv("METACLAW_MATERIAL_LIBRARY_PATH", raising=False)
    with pytest.raises(materials.MaterialLibraryError, match="import it explicitly"):
        materials.load_default_library(create=True)
    assert not canonical.exists()


def test_canonical_store_never_writes_or_implicitly_loads_json(tmp_path):
    store = materials.MaterialLibraryStore.empty()
    target = tmp_path / "library.json"
    with pytest.raises(yaml_io.YamlError, match="extension"):
        store.save(target)
    with pytest.raises(materials.MaterialLibraryError, match="import_legacy_json"):
        materials.MaterialLibraryStore.load(target)
    assert not target.exists()
