from __future__ import annotations

from scripts.yaml_data import loads, dumps
import shutil
from pathlib import Path

import pytest

from scripts import skill_catalog


REPOSITORY = Path(__file__).resolve().parents[2]


def test_repository_inventory_is_complete_and_deterministic() -> None:
    first = skill_catalog.build_inventory(REPOSITORY)
    second = skill_catalog.build_inventory(REPOSITORY)

    assert first == second
    assert first["ok"] is True
    assert first["counts"]["skills"] == 6
    assert first["counts"]["runtime_profile_bindings"] == 10
    assert first["component"]["documentation"] == {
        "instructions": "skills/AGENTS.md",
        "readme": "skills/README.md",
        "catalog": "skills/catalog.yaml",
    }
    assert [item["id"] for item in first["skills"]] == [
        "aedt-project-only",
        "ansys-nuhertz-filtersolutions",
        "comsol-desktop-methods",
        "hfss-desktop-pyaedt",
        "remcom-xfdtd",
        "reverse-engineer-anything",
    ]
    for item in first["skills"]:
        assert item["documentation"]["capability_rows"] >= 2
        assert item["current_capabilities"]
        assert item["future"]
        assert item["needs_work"]
        if item["id"] in {"aedt-project-only", "reverse-engineer-anything"}:
            assert item["runtime_profiles"] == []
        else:
            assert item["runtime_profiles"]


def test_no_launch_architecture_gate_includes_skill_catalog_validation() -> None:
    package = loads((REPOSITORY / "package.yaml").read_text(encoding="utf-8"))
    scripts = package["scripts"]

    assert scripts["verify:skill-catalog"] == "python scripts/skill_catalog.py --check"
    architecture_steps = scripts["verify:architecture"].split(" && ")
    assert architecture_steps.count("npm run verify:skill-catalog") == 1
    assert architecture_steps.index("npm run verify:skill-catalog") == (
        architecture_steps.index("npm run verify:repo-structure") + 1
    )


def test_runtime_bindings_resolve_to_schema_checked_profiles() -> None:
    report = skill_catalog.build_inventory(REPOSITORY)
    bindings = {
        binding["key"]: binding
        for item in report["skills"]
        for binding in item["runtime_profiles"]
    }

    assert bindings["hfss_simir"]["engine"] == "hfss_simir"
    assert bindings["comsol_nearfield"]["engine"] == "comsol"
    assert bindings["remcom_xfdtd_farfield"]["engine"] == "remcom_xfdtd"
    assert bindings["nuhertz_filtersolutions"]["implemented"] is False
    assert all(
        binding["path"] == f"python/simulation/skills/{binding['key']}.yaml"
        for binding in bindings.values()
    )


def test_markdown_and_compact_cli_are_stable(capsys: pytest.CaptureFixture[str]) -> None:
    report = skill_catalog.build_inventory(REPOSITORY)
    rendered = skill_catalog.render_markdown(report)
    assert "| `hfss-desktop-pyaedt` | `mixed` |" in rendered
    assert "Validated 6 skills and 10 unique runtime-profile bindings." in rendered

    assert skill_catalog.main(["--repository", str(REPOSITORY), "--check"]) == 0
    output = loads(capsys.readouterr().out)
    assert output == {
        "schema": skill_catalog.INVENTORY_SCHEMA,
        "ok": True,
        "counts": report["counts"],
    }


def _copy_fixture_repository(tmp_path: Path) -> Path:
    for relative in (
        "skills",
        "docs/capabilities/registry.yaml",
        "python/simulation/skills",
    ):
        source = REPOSITORY / relative
        destination = tmp_path / relative
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return tmp_path


def test_duplicate_catalog_skill_id_fails_closed(tmp_path: Path) -> None:
    repository = _copy_fixture_repository(tmp_path)
    catalog_path = repository / "skills/catalog.yaml"
    catalog = loads(catalog_path.read_text(encoding="utf-8"))
    catalog["skills"].append(dict(catalog["skills"][0]))
    catalog_path.write_text(dumps(catalog), encoding="utf-8")

    with pytest.raises(skill_catalog.SkillCatalogError) as captured:
        skill_catalog.build_inventory(repository)
    assert captured.value.code == "duplicate_skill_id"


def test_explicit_empty_runtime_bindings_are_valid(tmp_path: Path) -> None:
    repository = _copy_fixture_repository(tmp_path)
    catalog_path = repository / "skills/catalog.yaml"
    catalog = loads(catalog_path.read_text(encoding="utf-8"))
    target_id = catalog["skills"][0]["id"]
    catalog["skills"][0]["runtime_profiles"] = []
    catalog_path.write_text(dumps(catalog), encoding="utf-8")
    report = skill_catalog.build_inventory(repository)
    assert next(item for item in report["skills"] if item["id"] == target_id)["runtime_profiles"] == []


@pytest.mark.parametrize("invalid", [None, "", {}, ["hfss_simir"]])
def test_empty_binding_support_does_not_accept_non_arrays_or_invalid_entries(tmp_path: Path, invalid) -> None:
    repository = _copy_fixture_repository(tmp_path)
    catalog_path = repository / "skills/catalog.yaml"
    catalog = loads(catalog_path.read_text(encoding="utf-8"))
    catalog["skills"][0]["runtime_profiles"] = invalid
    catalog_path.write_text(dumps(catalog), encoding="utf-8")
    with pytest.raises(skill_catalog.SkillCatalogError) as captured:
        skill_catalog.build_inventory(repository)
    assert captured.value.code in {"invalid_field", "invalid_binding"}


def test_duplicate_runtime_binding_fails_closed(tmp_path: Path) -> None:
    repository = _copy_fixture_repository(tmp_path)
    catalog_path = repository / "skills/catalog.yaml"
    catalog = loads(catalog_path.read_text(encoding="utf-8"))
    source = next(item for item in catalog["skills"] if item["id"] == "ansys-nuhertz-filtersolutions")
    target = next(item for item in catalog["skills"] if item["id"] == "comsol-desktop-methods")
    duplicate_key = source["runtime_profiles"][0]["key"]
    assert target["runtime_profiles"][0]["key"] != duplicate_key
    target["runtime_profiles"][0]["key"] = duplicate_key
    catalog_path.write_text(dumps(catalog), encoding="utf-8")

    with pytest.raises(skill_catalog.SkillCatalogError) as captured:
        skill_catalog.build_inventory(repository)
    assert captured.value.code == "duplicate_runtime_binding"


def test_missing_matrix_link_fails_closed(tmp_path: Path) -> None:
    repository = _copy_fixture_repository(tmp_path)
    skill_path = repository / "skills/remcom-xfdtd/SKILL.md"
    skill_path.write_text(
        skill_path.read_text(encoding="utf-8").replace(
            "- `references/capability-matrix.md`: current supported, gated, unsupported, and future routes.\n",
            "",
        ),
        encoding="utf-8",
    )

    with pytest.raises(skill_catalog.SkillCatalogError) as captured:
        skill_catalog.build_inventory(repository)
    assert captured.value.code == "undocumented_capability_matrix"


def test_invalid_yaml_has_stable_cli_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = _copy_fixture_repository(tmp_path)
    (repository / "skills/catalog.yaml").write_text(
        '{"schema":"one","schema":"two"}', encoding="utf-8"
    )

    assert skill_catalog.main(["--repository", str(repository)]) == 2
    error = loads(capsys.readouterr().err)
    assert error["ok"] is False
    assert error["error"]["code"] == "invalid_yaml"
