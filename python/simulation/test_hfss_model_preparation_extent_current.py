"""Current-project extent saves remain owned, path-bound and fail closed."""
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import units
from simulation.test_hfss_model_preparation_cache_extent import (
    RAW_SET, geometry_core_text, saved_extent,
)


@pytest.fixture
def current(saved_extent):
    env = saved_extent
    def save(*args):
        env.state.events.append(("save_current", args))
        assert args == ()
        env.state.path.write_text(geometry_core_text(extent=env.state.extent,
            unit=env.state.unit, design=env.state.design), encoding="utf-8")
        return True
    env.app.save_project = save
    return env


def apply(env, **kwargs):
    return units.apply_native_model_extent_current(env.app, 100,
        project_path=kwargs.get("project_path", env.state.path),
        owned_run_root=kwargs.get("owned_run_root", env.root))


def test_current_extent_uses_save_without_save_as_and_independent_readback(current):
    env = current
    original = env.state.path
    result = apply(env)
    assert env.state.events == [("set", RAW_SET), ("save_current", ())]
    assert env.state.path == original
    assert result["model_extent"] == 100 and result["units"] == "mm"
    assert result["saved_project_path"] == str(original.resolve())
    assert result["owned_run_root"] == str(env.root.resolve())
    assert result["save_mode"] == "current_owned_project"
    assert result["save_as_performed"] is False
    assert result["native_setter_used_for_observation"] is False
    assert sorted(env.root.glob("*.aedt")) == [original]


@pytest.mark.parametrize("extent", [None, True, "100", 100.0, 10000, 8])
def test_other_extent_selections_fail_before_setter(current, extent):
    with pytest.raises(ValueError):
        units.apply_native_model_extent_current(current.app, extent,
            project_path=current.state.path, owned_run_root=current.root)
    assert not current.state.events


@pytest.mark.parametrize("fault", ["relative_project", "relative_root", "missing_root",
    "outside", "missing_project", "wrong_native_path", "wrong_units"])
def test_current_extent_rejects_unowned_or_unbound_input_before_setter(current, fault):
    env = current
    path, root = env.state.path, env.root
    if fault == "relative_project": path = Path(path.name)
    elif fault == "relative_root": root = Path("relative")
    elif fault == "missing_root": root = root/"missing"
    elif fault == "outside":
        root = root/"owned"; root.mkdir()
    elif fault == "missing_project": path = root/"missing.aedt"
    elif fault == "wrong_native_path":
        path = root/"different.aedt"; path.write_text("preserve", encoding="utf-8")
    else: env.state.unit = "cm"
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        apply(env, project_path=path, owned_run_root=root)
    assert not env.state.events


@pytest.mark.parametrize("fault", ["ignored_setter", "save_false", "save_none", "saved_reset",
    "saved_wrong_design", "setter_navigates_project", "setter_navigates_design",
    "save_navigates_project", "save_navigates_design"])
def test_current_extent_cannot_claim_changed_or_unsaved_native_state(current, fault):
    env = current
    if fault == "ignored_setter": env.state.ignore_setter = True
    elif fault in {"setter_navigates_project", "setter_navigates_design"}:
        original_set = env.app.modeler.oeditor.SetModelUnits
        def changed_set(args):
            original_set(args)
            if fault.endswith("project"):
                env.state.path = env.root/"other.aedt"
                env.state.path.write_text(geometry_core_text(), encoding="utf-8")
            else: env.state.design = "Other"
        env.app.modeler.oeditor.SetModelUnits = changed_set
    else:
        original_save = env.app.save_project
        def changed_save():
            if fault == "save_false": return False
            if fault == "save_none": return None
            if fault == "saved_reset": env.state.extent = 10000
            result = original_save()
            if fault == "saved_wrong_design":
                env.state.path.write_text(geometry_core_text(design="Other"), encoding="utf-8")
            elif fault == "save_navigates_project":
                env.state.path = env.root/"other.aedt"
                env.state.path.write_text(geometry_core_text(), encoding="utf-8")
            elif fault == "save_navigates_design": env.state.design = "Other"
            return result
        env.app.save_project = changed_save
    with pytest.raises((ValueError, RuntimeError)):
        apply(env)
    assert env.state.events[0] == ("set", RAW_SET)


def test_current_extent_remains_absent_from_standalone_generic_unit_helpers():
    assert "apply_native_model_extent_current" not in units.render_standalone_helpers()
