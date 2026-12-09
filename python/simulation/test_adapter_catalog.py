from __future__ import annotations

import copy
from metaclaw_core import yaml_io
from pathlib import Path

from simulation.adapters import catalog as adapter_catalog


SIMULATION_ROOT = Path(__file__).resolve().parent
ADAPTERS_ROOT = SIMULATION_ROOT / "adapters"
REPOSITORY_ROOT = SIMULATION_ROOT.parents[1]


def _catalog() -> dict:
    return yaml_io.loads((ADAPTERS_ROOT / "catalog.yaml").read_text(encoding="utf-8"))


def _validate(value: dict) -> dict:
    return adapter_catalog.validate_catalog(
        value,
        adapters_root=ADAPTERS_ROOT,
        runtime_files_path=REPOSITORY_ROOT / "scripts" / "python-runtime-files.js",
        selection_path=SIMULATION_ROOT / "simir" / "adapter_selection.py",
    )


def test_shipped_adapter_catalog_matches_source_packaging_and_selection() -> None:
    report = _validate(_catalog())
    assert report["valid"] is True, report["errors"]
    assert report["adapter_count"] == 5
    assert report["runtime_packaged_count"] == 4
    assert report["runtime_selected_count"] == 3
    assert report["experimental_parallel_count"] == 1
    assert all(entry["sha256"] and entry["size_bytes"] for entry in report["adapters"])


def test_hfss_parallel_variant_cannot_be_silently_promoted() -> None:
    value = _catalog()
    entry = next(item for item in value["adapters"] if item["id"] == "hfss_adapter_v2")
    entry["maturity"] = "active_externally_gated"
    entry["runtime_packaged"] = True
    entry["runtime_selected"] = True
    report = _validate(value)
    assert report["valid"] is False
    assert any("parallel *_v2.py" in error for error in report["errors"])
    assert any("packaging policy" in error for error in report["errors"])


def test_catalog_requires_exact_implementation_coverage() -> None:
    value = _catalog()
    value["adapters"] = [item for item in value["adapters"] if item["module"] != "comsol_adapter.py"]
    report = _validate(value)
    assert report["valid"] is False
    assert any("missing implementation files" in error for error in report["errors"])


def test_duplicate_yaml_keys_fail_before_validation(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text('{"schema":"a","schema":"b"}', encoding="utf-8")
    try:
        adapter_catalog.load_catalog(path)
    except adapter_catalog.AdapterCatalogError as exc:
        assert "Duplicate mapping key" in str(exc)
    else:
        raise AssertionError("duplicate keys were accepted")
