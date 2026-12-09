from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.skill_mirror_audit import SkillMirrorAuditError, audit_skill_mirror, main
from scripts.yaml_data import dumps, loads


def _repository(tmp_path: Path, ids: tuple[str, ...] = ("alpha",)) -> Path:
    repository = tmp_path / "repo"
    skills = repository / "skills"
    skills.mkdir(parents=True)
    (skills / "catalog.yaml").write_text(
        dumps(
            {
                "schema": "metaclaw.codex-solver-skill-catalog/1.0",
                "component_registry_id": "codex_solver_skills",
                "skills": [{"id": identifier} for identifier in ids],
            }
        ),
        encoding="utf-8",
    )
    for identifier in ids:
        skill = skills / identifier
        skill.mkdir()
        (skill / "SKILL.md").write_text(f"skill {identifier}\n", encoding="utf-8")
        (skill / "scripts").mkdir()
        (skill / "scripts" / "run.py").write_text("print('ok')\n", encoding="utf-8")
    return repository


def _copy_fixture(repository: Path, destination: Path, skill_id: str = "alpha") -> None:
    source = repository / "skills" / skill_id
    target = destination / skill_id
    (target / "scripts").mkdir(parents=True)
    for relative in ("SKILL.md", "scripts/run.py"):
        (target / relative).write_bytes((source / relative).read_bytes())


def test_identical_hash_bound_mirror_is_accepted(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    destination = tmp_path / "cache"
    _copy_fixture(repository, destination)

    report = audit_skill_mirror(repository, destination)

    assert report["accepted"] is True
    assert report["read_only"] is True
    assert report["totals"] == {
        "skills": 1,
        "identical_skills": 1,
        "missing_files": 0,
        "changed_files": 0,
        "extra_files": 0,
        "unsafe_paths": 0,
    }
    assert len(report["skills"][0]["source_manifest_sha256"]) == 64


def test_reports_missing_changed_extra_and_ignores_generated_files(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    destination = tmp_path / "cache"
    _copy_fixture(repository, destination)
    skill = destination / "alpha"
    (skill / "SKILL.md").write_text("changed\n", encoding="utf-8")
    (skill / "scripts" / "run.py").unlink()
    (skill / "extra.txt").write_text("extra\n", encoding="utf-8")
    cache = skill / "scripts" / "__pycache__"
    cache.mkdir()
    (cache / "run.pyc").write_bytes(b"generated")
    (skill / "loose.pyc").write_bytes(b"generated")
    uia_bin = skill / "scripts" / "uia" / "bin"
    uia_bin.mkdir(parents=True)
    (uia_bin / "HfssUiaDriver.exe").write_bytes(b"generated")

    source_skill = repository / "skills" / "alpha"
    source_cache = source_skill / "__pycache__"
    source_cache.mkdir()
    (source_cache / "source.pyc").write_bytes(b"generated")
    source_uia_bin = source_skill / "scripts" / "uia" / "bin"
    source_uia_bin.mkdir(parents=True)
    (source_uia_bin / "HfssUiaDriver.dll").write_bytes(b"generated")

    row = audit_skill_mirror(repository, destination)["skills"][0]

    assert row["identical"] is False
    assert row["changed_files"] == ["SKILL.md"]
    assert row["missing_files"] == ["scripts/run.py"]
    assert row["extra_files"] == ["extra.txt"]


def test_selection_is_exact_and_unknown_ids_fail(tmp_path: Path) -> None:
    repository = _repository(tmp_path, ("alpha", "beta"))
    destination = tmp_path / "cache"
    _copy_fixture(repository, destination, "beta")

    report = audit_skill_mirror(repository, destination, selected_skills=("beta",))
    assert [row["id"] for row in report["skills"]] == ["beta"]

    with pytest.raises(SkillMirrorAuditError, match="Unknown selected skills") as failure:
        audit_skill_mirror(repository, destination, selected_skills=("gamma",))
    assert failure.value.code == "unknown_skill"


def test_duplicate_catalog_ids_fail_closed(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    (repository / "skills" / "catalog.yaml").write_text(
        dumps(
            {
                "schema": "metaclaw.codex-solver-skill-catalog/1.0",
                "component_registry_id": "codex_solver_skills",
                "skills": [{"id": "alpha"}, {"id": "alpha"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SkillMirrorAuditError) as failure:
        audit_skill_mirror(repository, tmp_path / "cache")
    assert failure.value.code == "duplicate_skill_id"


def test_catalog_identity_and_skill_entrypoint_fail_closed(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    catalog = repository / "skills" / "catalog.yaml"
    payload = loads(catalog.read_text(encoding="utf-8"))
    payload["schema"] = "unreviewed/v9"
    catalog.write_text(dumps(payload), encoding="utf-8")
    with pytest.raises(SkillMirrorAuditError) as identity_failure:
        audit_skill_mirror(repository, tmp_path / "cache")
    assert identity_failure.value.code == "invalid_catalog_identity"

    repository = _repository(tmp_path / "second")
    (repository / "skills" / "alpha" / "SKILL.md").unlink()
    with pytest.raises(SkillMirrorAuditError) as entrypoint_failure:
        audit_skill_mirror(repository, tmp_path / "second-cache")
    assert entrypoint_failure.value.code == "missing_skill_entrypoint"


def test_missing_destination_is_reported_without_creating_cache(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    destination = tmp_path / "absent-cache"

    report = audit_skill_mirror(repository, destination)

    assert report["accepted"] is False
    assert report["totals"]["missing_files"] == 2
    assert not destination.exists()


def test_destination_root_must_be_a_directory(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    destination = tmp_path / "not-a-cache"
    destination.write_text("not a directory\n", encoding="utf-8")

    with pytest.raises(SkillMirrorAuditError) as failure:
        audit_skill_mirror(repository, destination)
    assert failure.value.code == "unsafe_destination"


def test_check_exit_code_distinguishes_drift_and_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = _repository(tmp_path)
    destination = tmp_path / "cache"

    assert main(["--repository", str(repository), "--destination", str(destination), "--check"]) == 1
    drift = loads(capsys.readouterr().out)
    assert drift["accepted"] is False

    assert main(["--repository", str(repository), "--destination", str(destination), "--skill", "bad"]) == 2
    error = loads(capsys.readouterr().out)
    assert error["error"]["code"] == "unknown_skill"


def test_package_commands_separate_live_cache_state_from_architecture_contract() -> None:
    repository = Path(__file__).resolve().parents[2]
    package = json.loads((repository / "package.json").read_text(encoding="utf-8"))
    scripts = package["scripts"]

    assert scripts["audit:skill-mirror"] == "python scripts/skill_mirror_audit.py --check"
    assert scripts["verify:skill-mirror-contract"] == (
        "node scripts/run-python311.js -m pytest -q --confcutdir=scripts "
        "scripts/tests/test_skill_mirror_audit.py scripts/tests/test_sync_agent_skills.py"
    )
    architecture = scripts["verify:architecture"].split(" && ")
    assert architecture.count("npm run verify:skill-mirror-contract") == 1
    assert "npm run audit:skill-mirror" not in architecture
