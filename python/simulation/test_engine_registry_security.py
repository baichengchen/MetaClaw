from __future__ import annotations

import json
from metaclaw_core import yaml_io
import os
from pathlib import Path
import subprocess
import sys

import pytest

from simulation.modules import engine_registry


@pytest.mark.parametrize("style", ["canonical", "legacy"])
def test_registry_and_hfss_backend_import_in_clean_package_context(tmp_path, style):
    """The metamaxwell lane cannot rely on the core lane's flat-module imports."""
    root = Path(__file__).resolve().parents[2]
    paths = [str(root / "python")]
    prefix = "simulation.modules"
    if style == "legacy":
        paths.append(str(root / "python" / "simulation"))
        prefix = "modules"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    probe = """
import importlib, sys
prefix = sys.argv[1]
registry = importlib.import_module(prefix + '.engine_registry')
integration = importlib.import_module(prefix + '.hfss_simir_integration')
assert integration.EngineBackend is registry.EngineBackend
assert issubclass(integration.HfssSimirEngineBackend, registry.EngineBackend)
assert registry.failure_outcome.__module__ == prefix + '.simulation_outcome'
assert registry.validate_runtime_skill_profile.__module__ == prefix + '.skill_profile_contract'
if prefix == 'simulation.modules':
    assert 'modules' not in sys.modules
assert 'engine_registry' not in sys.modules
assert 'ansys.aedt.core' not in sys.modules
print('registry/HFSS import contract passed: ' + prefix)
"""
    completed = subprocess.run(
        [sys.executable, "-s", "-B", "-c", probe, prefix],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _profile(key: str, engine: str, defaults=None, **extra):
    return {
        "catalog_schema_version": "metaclaw.runtime-skill-profile/1.0",
        "key": key,
        "engine": engine,
        "defaults": dict(defaults or {}),
        "status": "production",
        "implemented": True,
        "ui_enabled": True,
        **extra,
    }


class _RecordingBackend(engine_registry.EngineBackend):
    engine_name = "comsol"

    def __init__(self) -> None:
        self.received = None

    def model(self, skill_key, overrides, log, phase=None):
        self.received = overrides
        return {"success": True}

    def solve(self, log, phase=None):
        return {"success": True, "solver_execution_verified": True}

    def report(self, log, phase=None):
        return {"success": True, "result_semantics_verified": True}


class _UnverifiedBackend(_RecordingBackend):
    engine_name = "openems"

    def solve(self, log, phase=None):
        return {"success": True, "mode": "analytical"}

    def report(self, log, phase=None):
        return {"success": True, "report_file": "estimate.csv"}


class _NamedBackend(_RecordingBackend):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.engine_name = name


def test_skill_loader_rejects_path_traversal() -> None:
    with pytest.raises(ValueError, match="identifier"):
        engine_registry.load_skill_json("../secrets")


def test_missing_skill_is_not_silently_routed_to_hfss(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        engine_registry.resolve_engine_for_skill("missing")


def test_profile_key_must_match_requested_filename(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "foo.yaml").write_text(
        json.dumps(_profile("bar", "hfss")), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="mismatched key"):
        engine_registry.load_skill_json("foo")


@pytest.mark.parametrize("version", [None, "metaclaw.runtime-skill-profile/999.0"])
def test_profile_requires_exact_shared_catalog_schema(
    tmp_path, monkeypatch, version
) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    profile = _profile("schema_case", "hfss")
    if version is None:
        profile.pop("catalog_schema_version")
    else:
        profile["catalog_schema_version"] = version
    (tmp_path / "schema_case.yaml").write_text(json.dumps(profile), encoding="utf-8")

    with pytest.raises(ValueError, match="catalog schema"):
        engine_registry.load_skill_json("schema_case")


@pytest.mark.parametrize(
    "name",
    ["", " HFSS", "HFSS", "hfss-simir", "../hfss", "a" * 65],
)
def test_registry_rejects_noncanonical_engine_names(name, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "ENGINE_REGISTRY", {})

    with pytest.raises(ValueError, match="canonical lowercase identifier"):
        engine_registry.register_engine(_NamedBackend(name))


def test_registry_rejects_duplicate_engine_registration(monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "ENGINE_REGISTRY", {})
    first = _NamedBackend("hfss")
    engine_registry.register_engine(first)

    with pytest.raises(RuntimeError, match="already registered"):
        engine_registry.register_engine(_NamedBackend("hfss"))

    assert engine_registry.ENGINE_REGISTRY == {"hfss": first}


def test_missing_or_unknown_engine_never_defaults_to_hfss(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "legacy.yaml").write_text(
        json.dumps({
            "catalog_schema_version": "metaclaw.runtime-skill-profile/1.0",
            "key": "legacy",
            "defaults": {},
            "status": "production",
            "implemented": True,
            "ui_enabled": True,
        }),
        encoding="utf-8",
    )
    (tmp_path / "typo.yaml").write_text(
        json.dumps(_profile("typo", "hffs")),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="engine"):
        engine_registry.resolve_engine_for_skill("legacy")
    with pytest.raises(ValueError, match="unknown engine"):
        engine_registry.resolve_engine_for_skill("typo")


def test_non_implemented_profiles_cannot_reach_dispatch(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "inactive.yaml").write_text(
        json.dumps(_profile("inactive", "hfss", implemented=False)),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not executable"):
        engine_registry.resolve_engine_for_skill("inactive")


def test_hidden_implemented_profile_remains_executable(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "hidden.yaml").write_text(
        json.dumps(_profile("hidden", "hfss", ui_enabled=False)),
        encoding="utf-8",
    )

    assert engine_registry.resolve_engine_for_skill("hidden") == "hfss"


@pytest.mark.parametrize(
    "marker",
    [
        {"skill_source": "batch_extracted"},
        {"extraction_errors": ["failed"]},
    ],
)
def test_rejected_extraction_markers_cannot_reach_dispatch(
    tmp_path, monkeypatch, marker
) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    profile = _profile("rejected", "hfss", **marker)
    (tmp_path / "rejected.yaml").write_text(json.dumps(profile), encoding="utf-8")

    with pytest.raises(ValueError, match="rejected extraction"):
        engine_registry.resolve_engine_for_skill("rejected")


def test_backend_merges_nested_skill_defaults_at_the_execution_boundary(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "nearfield.yaml").write_text(
        json.dumps(
            _profile(
                "nearfield",
                "comsol",
                {
                    "multiphysics_problem": {"problem_id": "probe"},
                    "export_fields": True,
                },
            )
        ),
        encoding="utf-8",
    )
    backend = _RecordingBackend()

    result = backend.simulate_skill(
        "nearfield",
        {"template_path": "reviewed.mph", "export_fields": False},
        lambda _: None,
    )

    assert result["success"] is True
    assert result["outcome_contract"]["scientific_success"] is True
    assert result["solver_execution_verified"] is True
    assert result["result_semantics_verified"] is True
    assert backend.received == {
        "multiphysics_problem": {"problem_id": "probe"},
        "export_fields": False,
        "template_path": "reviewed.mph",
    }


def test_backend_rejects_skill_engine_mismatch(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "wrong.yaml").write_text(
        json.dumps(_profile("wrong", "hfss_simir")),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="declares engine"):
        _RecordingBackend().simulate_skill("wrong", {}, lambda _: None)


def test_reviewed_alternate_engine_is_explicit_and_fail_closed(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "alternate.yaml").write_text(
        json.dumps(
            _profile("alternate", "hfss", engines=["hfss", "openems"])
        ),
        encoding="utf-8",
    )

    result = _UnverifiedBackend().simulate_skill("alternate", {}, lambda _: None)

    assert result["success"] is False
    assert result["execution_mode"] == "analytical"
    assert result["solver_execution_verified"] is False
    assert result["result_semantics_verified"] is False
    assert result["outcome_contract"]["status"] == "evidence_only"
    assert result["outcome_contract"]["scientific_success"] is False
    assert "analytical_or_surrogate_result_is_not_a_native_solver_run" in result[
        "scientific_claim_blockers"
    ]


@pytest.mark.parametrize(
    "engines",
    [[], ["openems"], ["hfss", "openems", "openems"], ["hfss", 7]],
)
def test_malformed_alternate_engine_declarations_are_rejected(
    tmp_path, monkeypatch, engines
) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    (tmp_path / "alternate.yaml").write_text(
        json.dumps(
            _profile("alternate", "hfss", engines=engines)
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="engines"):
        _UnverifiedBackend().simulate_skill("alternate", {}, lambda _: None)


def test_backend_rejects_override_of_immutable_catalog_default(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(engine_registry, "SKILLS_DIR", tmp_path)
    problem = {"problem_id": "reviewed-nearfield"}
    (tmp_path / "nearfield.yaml").write_text(
        json.dumps(
            _profile(
                "nearfield",
                "comsol",
                {
                    "multiphysics_problem": problem,
                    "export_fields": True,
                },
                immutable_defaults=["multiphysics_problem", "export_fields"],
            )
        ),
        encoding="utf-8",
    )
    backend = _RecordingBackend()

    accepted = backend.simulate_skill(
        "nearfield",
        {"multiphysics_problem": problem, "template_path": "reviewed.mph"},
        lambda _: None,
    )
    assert accepted["success"] is True

    with pytest.raises(ValueError, match="does not allow overriding"):
        backend.simulate_skill(
            "nearfield",
            {"multiphysics_problem": {"problem_id": "replacement"}},
            lambda _: None,
        )
    with pytest.raises(ValueError, match="does not allow overriding"):
        backend.simulate_skill(
            "nearfield", {"export_fields": False}, lambda _: None
        )
