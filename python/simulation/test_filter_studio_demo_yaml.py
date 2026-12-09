"""Artifact-only demo checks with injected export operations; no circuit search."""

import json  # Historical import fixtures only.
import numpy as np
import pytest

from metaclaw_core import yaml_io
from simulation.filterlib import demo_filter_studio_three_path as demo


def test_demo_import_preserves_legacy_and_prefers_canonical(tmp_path):
    legacy = tmp_path / "spec.json"
    original = json.dumps({"label": "historical", "value": 1.25}).encode()
    legacy.write_bytes(original)
    assert demo._load(tmp_path, "spec.yaml") == {"label": "historical", "value": 1.25}
    assert not (tmp_path / "spec.yaml").exists()
    demo._write_yaml(tmp_path / "spec.yaml", {"label": "new", "value": np.float64(2.5), "rows": (1, 2)})
    assert demo._load(tmp_path, "spec.yaml") == {"label": "new", "value": 2.5, "rows": [1, 2]}
    assert legacy.read_bytes() == original
    (tmp_path / "spec.yaml").write_text("value: 1\nvalue: 2\n")
    with pytest.raises(yaml_io.YamlError):
        demo._load(tmp_path, "spec.yaml")


def test_demo_writer_rejects_nonfinite_without_replacing_output(tmp_path):
    path = tmp_path / "summary.yaml"
    demo._write_yaml(path, {"score": 1.0})
    original = path.read_bytes()
    with pytest.raises(yaml_io.YamlError):
        demo._write_yaml(path, {"score": np.float64("nan")})
    assert path.read_bytes() == original


def test_all_new_demo_records_are_yaml_without_running_models(tmp_path, monkeypatch):
    best = {"id": "fixture", "geometry": {"declared": "synthetic writer input"}, "value": np.float64(1.25)}
    task = {"kind": "headline", "seed": 1, "spec": {"schema": "fixture"}, "search": {"seed": 1},
            "full_best": best, "full_controls": [], "best": {"value": 1.25}, "controls": []}
    runs = {"tasks": [task], "seeds": [1], "workers": 1, "contrast_seeds": [],
            "short_seeds": [], "short_seconds": 1, "wall_s": 0}
    monkeypatch.setattr(demo, "_preset", lambda: {})
    monkeypatch.setattr(demo, "write_readme", lambda _: "synthetic report renderer omitted")
    exports = []
    def export(_spec, _candidate, fmt):
        exports.append(fmt)
        return b"synthetic export fixture", "text/plain", "fixture"
    monkeypatch.setattr(demo.studio, "export_candidate", export)
    legacy = tmp_path / "summary.json"
    legacy.write_bytes(b'{"historical":true}')
    demo.write_artifacts(runs, tmp_path)
    assert {path.name for path in tmp_path.glob("*.yaml")} == {
        "spec.yaml", "search.yaml", "best_candidate.yaml", "control_candidates.yaml",
        "best_geometry.yaml", "summary.yaml"}
    assert yaml_io.read_yaml(tmp_path / "best_candidate.yaml")["value"] == 1.25
    assert exports == ["s2p", "svg"]
    assert legacy.read_bytes() == b'{"historical":true}'


def test_new_site_fixture_rejects_json_destination_before_engine_use(tmp_path, monkeypatch):
    monkeypatch.setattr(demo.studio, "evaluate", lambda *_: pytest.fail("No computation before output validation"))
    with pytest.raises(ValueError, match=".yaml"):
        demo.write_site_fixture(tmp_path, tmp_path / "fixture.json")
