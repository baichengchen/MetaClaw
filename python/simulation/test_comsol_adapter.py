from __future__ import annotations

import copy
from metaclaw_core.yaml_io import read_yaml
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from adapters.comsol_adapter import ComsolAdapter  # noqa: E402
from multiphysics_ir import build_multiphysics_problem  # noqa: E402
from simir.adapter_selection import available_simir_adapters  # noqa: E402
from simir.validate import validate_simir  # noqa: E402


def _simir() -> dict:
    path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _problem(template_path: Path) -> dict:
    problem = build_multiphysics_problem(
        problem_id="rf_thermal_cell",
        template_id="rf_heat_thermal_expansion",
        geometry={"dimension": 3, "objects": [{"id": "cell", "kind": "block"}]},
        materials=[{"id": "copper", "properties": {}}],
        parameters={"frequency": {"value": 10.0, "unit": "GHz"}},
    )
    problem["execution"] = {
        "template_path": str(template_path),
        "study": "std1",
        "compute_mode": "cpu",
        "export_fields": True,
    }
    return problem


def test_comsol_is_a_registered_real_simir_adapter() -> None:
    ids = [adapter.capability.adapter_id for adapter in available_simir_adapters()]
    assert "comsol" in ids


def test_comsol_adapter_requires_versioned_problem_and_real_template(tmp_path: Path) -> None:
    adapter = ComsolAdapter()
    simir = _simir()
    simir["adapter_policy"] = {"preferred_targets": ["comsol"], "allow_surrogates": False}

    assessment = adapter.assess(simir)

    assert assessment.compatible is False
    assert any(loss.code == "multiphysics_problem_missing" for loss in assessment.losses)

    template = tmp_path / "missing.mph"
    simir["multiphysics"] = _problem(template)
    assessment = adapter.assess(simir)
    assert assessment.compatible is False
    assert any(loss.code == "comsol_template_unavailable" for loss in assessment.losses)


def test_comsol_adapter_emits_strict_execution_manifest(tmp_path: Path) -> None:
    template = tmp_path / "reviewed_template.mph"
    template.write_bytes(b"mph fixture marker")
    simir = _simir()
    simir["metadata"]["id"] = "rf_thermal_comsol_translation"
    simir["adapter_policy"] = {"preferred_targets": ["comsol"], "allow_surrogates": False}
    simir["multiphysics"] = _problem(template)

    assert validate_simir(simir) == []
    result = ComsolAdapter().translate(simir, tmp_path / "translated")

    assert result.success is True
    assert result.backend_payload["solver_execution"] is False
    manifest = result.backend_payload["manifest"]
    assert manifest["backend"]["callable"].endswith(":run_comsol_problem")
    assert manifest["backend"]["success_requires_solver_execution_verified"] is True
    assert manifest["backend"]["generic_model_completion_contract"] == "evidence_only"
    assert manifest["backend"]["scientific_success_supported"] is False
    assert manifest["backend"]["resource_assignment"]["export_fields"] is True
    assert manifest["template"]["sha256"]
    assert manifest["translation_only"] is True
    assert all("mock" not in artifact.description.lower() for artifact in result.artifacts)


def test_fresh_adapter_writes_yaml_with_explicit_generation(tmp_path):
    template = tmp_path / 'reviewed.mph'
    template.write_bytes(b'fixture, never executed')
    simir = _simir()
    simir['multiphysics'] = _problem(template)
    output = tmp_path / 'translated'
    result = ComsolAdapter().translate(simir, output)
    assert result.success
    assert {p.name for p in output.iterdir()} == {'simir_input.yaml', 'multiphysics_problem.yaml', 'comsol_execution_manifest.yaml'}
    manifest = read_yaml(output / 'comsol_execution_manifest.yaml')
    assert manifest['storage_schema'] == 'metaclaw.comsol.execution-plan/2'
    assert manifest['encoding'] == 'metaclaw.comsol-owned-yaml/2'
    assert read_yaml(output / 'multiphysics_problem.yaml') == result.backend_payload['problem']
    assert all(a.media_type == 'application/yaml' for a in result.artifacts)

