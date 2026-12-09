from __future__ import annotations

from metaclaw_core import yaml_io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from metaclaw_core.aedt_edit import recipes
from metaclaw_core.aedt_edit.profiles import polar_srr_flowform


def test_recipe_catalog_is_deterministic_closed_yaml() -> None:
    first = recipes.recipe_catalog()
    second = recipes.recipe_catalog()

    assert first == second
    assert first["schema"] == "metaclaw.aedt_edit_recipe_catalog/1.0"
    assert first["recipe_count"] == 1
    assert [item["id"] for item in first["recipes"]] == ["polar_srr_flowform"]
    assert first["execution"] == {
        "copy_on_write": True,
        "aedt_launch_surface": False,
        "dynamic_module_names_from_requests": False,
    }
    yaml_io.dumps(first, sort_keys=True)


def test_recipe_descriptor_matches_implementation_schemas() -> None:
    descriptor = recipes.describe_recipe("polar_srr_flowform")

    assert descriptor["schema"] == "metaclaw.aedt_edit_recipe_descriptor/1.0"
    assert descriptor["request_schema"] == polar_srr_flowform.REQUEST_SCHEMA
    assert descriptor["plan_schema"] == polar_srr_flowform.PLAN_SCHEMA
    assert descriptor["evidence_schema"] == polar_srr_flowform.EVIDENCE_SCHEMA
    assert descriptor["verification_scope"] == (
        "static_structure_and_recipe_semantics_not_native_aedt_readback"
    )
    assert "S-parameter samples" in " ".join(descriptor["limitations"])


def test_introspection_does_not_import_recipe_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_import(_module: str) -> None:
        raise AssertionError("introspection imported a recipe implementation")

    monkeypatch.setattr(recipes, "import_module", refuse_import)
    assert recipes.recipe_ids() == ("polar_srr_flowform",)
    assert recipes.list_recipes()[0]["id"] == "polar_srr_flowform"
    assert recipes.describe_recipe("polar_srr_flowform")["module"].endswith(
        ".polar_srr_flowform"
    )


@pytest.mark.parametrize("recipe_id", ["missing", "../polar_srr_flowform", "PolarSRR"])
def test_unknown_or_noncanonical_recipe_ids_fail_closed(recipe_id: str) -> None:
    with pytest.raises(recipes.RecipeRegistryError):
        recipes.describe_recipe(recipe_id)


def test_file_dispatch_uses_only_reviewed_symbols(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    request_path = tmp_path / "request.yaml"
    request_path.write_text("{}", encoding="utf-8")
    calls: list[tuple[str, object]] = []

    class FakeRequest:
        @classmethod
        def from_yaml_file(cls, path: str | Path) -> dict[str, str]:
            calls.append(("load", Path(path)))
            return {"loaded": str(path)}

    def fake_plan(request: object) -> dict[str, object]:
        calls.append(("plan", request))
        return {"accepted": True, "dry_run": True}

    def fake_apply(request: object) -> dict[str, object]:
        calls.append(("apply", request))
        return {"accepted": True, "dry_run": False}

    fake_module = SimpleNamespace(
        PolarSrrFlowformRequest=FakeRequest,
        plan_polar_srr_flowform=fake_plan,
        apply_polar_srr_flowform=fake_apply,
    )
    monkeypatch.setattr(recipes, "import_module", lambda _module: fake_module)

    assert recipes.plan_recipe_file("polar_srr_flowform", request_path)["dry_run"] is True
    assert recipes.apply_recipe_file("polar_srr_flowform", request_path)["dry_run"] is False
    assert [name for name, _value in calls] == ["load", "plan", "load", "apply"]


def test_root_cli_lists_and_describes_recipes_without_request_files() -> None:
    root = Path(__file__).resolve().parents[4]
    commands = (
        (["--list-recipes"], "metaclaw.aedt_edit_recipe_catalog/1.0"),
        (
            ["--describe-recipe", "polar_srr_flowform"],
            "metaclaw.aedt_edit_recipe_descriptor/1.0",
        ),
    )
    for arguments, expected_schema in commands:
        result = subprocess.run(
            [sys.executable, "-m", "metaclaw_core.aedt_edit", *arguments],
            cwd=root / "python",
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert yaml_io.loads(result.stdout)["schema"] == expected_schema


def test_cli_refuses_unknown_recipe_before_reading_request() -> None:
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "metaclaw_core.aedt_edit",
            "--recipe",
            "missing",
            "does-not-exist.yaml",
        ],
        cwd=root / "python",
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 1
    assert "unknown AEDT edit recipe" in result.stderr
    assert "could not be read" not in result.stderr
