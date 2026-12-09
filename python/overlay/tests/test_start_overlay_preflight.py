from __future__ import annotations

from metaclaw_core import yaml_io
from pathlib import Path

from overlay import start_overlay


REQUIRED_FILES = (
    "__init__.py",
    "metaclaw_overlay.py",
    "metaclaw_tray.ps1",
    "overlay_control.mjs",
    "start_overlay.py",
)


def _component_fixture(tmp_path: Path, *, missing: str | None = None) -> Path:
    component_dir = tmp_path / "overlay"
    component_dir.mkdir(parents=True)
    for filename in REQUIRED_FILES:
        if filename != missing:
            (component_dir / filename).write_text("# fixture\n", encoding="utf-8")
    return component_dir


def _ready_report(tmp_path: Path, **overrides: object) -> dict[str, object]:
    arguments: dict[str, object] = {
        "component_dir": _component_fixture(tmp_path),
        "platform_name": "win32",
        "environment": {},
        "module_available": lambda _name: True,
        "executable_lookup": lambda name: f"C:/Windows/{name}",
    }
    arguments.update(overrides)
    return start_overlay.collect_preflight(**arguments)  # type: ignore[arg-type]


def test_ready_report_is_deterministic_and_side_effect_free(tmp_path: Path) -> None:
    component_dir = _component_fixture(tmp_path)
    kwargs = {
        "component_dir": component_dir,
        "platform_name": "win32",
        "environment": {"METACLAW_OVERLAY_PORT": "18765"},
        "module_available": lambda _name: True,
        "executable_lookup": lambda name: f"C:/Windows/{name}",
    }

    first = start_overlay.collect_preflight(**kwargs)
    second = start_overlay.collect_preflight(**kwargs)

    assert first == second
    assert first["schema"] == "metaclaw.overlay-preflight.v2"
    assert first["status"] == "ready"
    assert first["exit_code"] == start_overlay.PreflightExitCode.READY
    assert start_overlay.render_preflight(first) == start_overlay.render_preflight(second)


def test_preflight_reports_unsupported_platform(tmp_path: Path) -> None:
    report = _ready_report(tmp_path, platform_name="linux")

    assert report["status"] == "blocked"
    assert report["exit_code"] == start_overlay.PreflightExitCode.UNSUPPORTED_PLATFORM


def test_preflight_reports_missing_required_file(tmp_path: Path) -> None:
    report = _ready_report(
        tmp_path,
        component_dir=_component_fixture(tmp_path / "missing", missing="metaclaw_overlay.py"),
    )

    assert report["exit_code"] == start_overlay.PreflightExitCode.REQUIRED_FILE_MISSING
    failed_ids = [
        check["id"]
        for check in report["checks"]  # type: ignore[union-attr]
        if check["status"] == "fail"
    ]
    assert failed_ids == ["file.metaclaw_overlay.py"]


def test_preflight_reports_missing_dependency(tmp_path: Path) -> None:
    report = _ready_report(tmp_path, module_available=lambda _name: False)

    assert report["exit_code"] == start_overlay.PreflightExitCode.REQUIRED_DEPENDENCY_MISSING


def test_preflight_reports_invalid_explicit_port(tmp_path: Path) -> None:
    report = _ready_report(
        tmp_path,
        environment={"METACLAW_OVERLAY_PORT": "70000"},
    )

    assert report["exit_code"] == start_overlay.PreflightExitCode.INVALID_CONFIGURATION
    port_check = next(
        check
        for check in report["checks"]  # type: ignore[union-attr]
        if check["id"] == "configuration.overlay-port"
    )
    assert port_check["status"] == "fail"


def test_preflight_cli_prints_json_without_launching(monkeypatch, capsys) -> None:
    expected = {
        "schema": start_overlay.PREFLIGHT_SCHEMA,
        "status": "blocked",
        "exit_code": int(start_overlay.PreflightExitCode.REQUIRED_DEPENDENCY_MISSING),
        "checks": [],
    }
    monkeypatch.setattr(start_overlay, "collect_preflight", lambda: expected)
    monkeypatch.setattr(
        start_overlay,
        "_launch_overlay",
        lambda: (_ for _ in ()).throw(AssertionError("overlay must not launch")),
    )

    exit_code = start_overlay.main(["--status"])

    assert exit_code == start_overlay.PreflightExitCode.REQUIRED_DEPENDENCY_MISSING
    assert yaml_io.loads(capsys.readouterr().out) == expected


def test_no_arguments_preserves_overlay_launch_behavior(monkeypatch) -> None:
    launches: list[bool] = []
    monkeypatch.setattr(start_overlay, "_launch_overlay", lambda: launches.append(True))

    assert start_overlay.main([]) == 0
    assert launches == [True]
