"""Paired static handoff import fixtures; no native input or historical rehash."""
import json
from pathlib import Path

import pytest

from metaclaw_core import yaml_io
from simulation.modules import polar_srr_handoff as handoff


@pytest.mark.parametrize("format", ["yaml-v2", "legacy-flow-v1", "duplicate-yaml"])
def test_static_handoff_reads_versioned_yaml_and_retained_flow(tmp_path, monkeypatch, format):
    profile = yaml_io.read_yaml(Path(__file__).parent / "skills" / "polar_srr_flowform.yaml")
    project = tmp_path / "fixture.aedt"
    project.write_bytes(b"static fixture only")
    evidence = {
        "schema": "metaclaw.polar_srr_flowform_evidence/" + ("1.0" if format == "legacy-flow-v1" else "2.0"),
        "output": {"target_sha256": "a" * 64},
        "safety": {"aedt_launched": False, "solve_performed": False},
        "facts": {
            "reports": ["S11_TE_Magnitude", "S11_TE_Phase", "S11_TM_Magnitude", "S11_TM_Phase"],
            "sweep": {"point_count": 71, "start_ghz": 42.0, "step_ghz": 0.5, "stop_ghz": 77.0, "type": "Discrete"},
        },
    }
    path = tmp_path / ("retained.json" if format == "legacy-flow-v1" else "evidence.yaml")
    text = json.dumps(evidence) if format == "legacy-flow-v1" else yaml_io.dumps(evidence)
    if format == "duplicate-yaml":
        text += "schema: ambiguous\n"
    path.write_text(text, encoding="utf8")
    original = path.read_bytes()
    for binding in profile["artifact_bindings"]:
        target = project if binding["role"] == "canonical_aedt_project" else path
        binding.update(path=target.name, byte_count=target.stat().st_size, sha256="a" * 64)
    # This check targets parsing/paired contracts, not file-digest implementation.
    monkeypatch.setattr(handoff, "_sha256", lambda ignored: "a" * 64)
    errors = handoff.validate_polar_srr_handoff_contract(profile, repository_root=tmp_path)
    if format == "duplicate-yaml":
        assert len(errors) == 1 and "cannot be read strictly" in errors[0]
    else:
        assert errors == []
    assert path.read_bytes() == original
    assert profile["execution_contract"]["execution_authorized"] is False
