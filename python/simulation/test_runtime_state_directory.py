"""Explicit development state selection keeps source paths and auth separate."""
import pytest

from control_server import ControlServerConfigurationError, runtime_directory


def test_default_state_root_is_unchanged(tmp_path):
    assert runtime_directory(tmp_path, environ={}) == tmp_path / ".metaclaw" / "runtime"


def test_absolute_override_selects_only_explicit_directory(tmp_path):
    isolated = tmp_path / "isolated" / "runtime"
    assert runtime_directory(tmp_path / "project", environ={"METACLAW_RUNTIME_DIR": str(isolated)}) == isolated
    assert not isolated.exists()  # Selection alone does not mutate disk.


def test_relative_override_fails_instead_of_touching_working_directory(tmp_path):
    with pytest.raises(ControlServerConfigurationError, match="absolute"):
        runtime_directory(tmp_path, environ={"METACLAW_RUNTIME_DIR": "relative/runtime"})


def test_application_binds_ado_and_witwin_to_selected_runtime_root():
    import app
    assert app.app.extensions["metaclaw_ado_service"].root == app.RUNTIME_DIR / "ado"
    assert app.app.extensions["metaclaw_witwin_service"].root == app.RUNTIME_DIR / "witwin"
