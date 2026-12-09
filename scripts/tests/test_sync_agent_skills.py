from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def _powershell() -> str:
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if executable is None:
        pytest.skip("PowerShell is unavailable")
    return executable


def _fixture_repository(tmp_path: Path) -> tuple[Path, Path]:
    repository = tmp_path / "repo"
    scripts = repository / "scripts"
    skill = repository / "skills" / "alpha"
    scripts.mkdir(parents=True)
    (skill / "scripts" / "uia" / "bin").mkdir(parents=True)
    source_script = Path(__file__).resolve().parents[1] / "sync-agent-skills.ps1"
    sync_script = scripts / "sync-agent-skills.ps1"
    shutil.copyfile(source_script, sync_script)
    (skill / "SKILL.md").write_text("fixture\n", encoding="utf-8")
    (skill / "scripts" / "run.py").write_text("print('fixture')\n", encoding="utf-8")
    (skill / "scripts" / "run.pyc").write_bytes(b"generated")
    (skill / "scripts" / "uia" / "bin" / "driver.dll").write_bytes(b"generated")
    cache = skill / "scripts" / "__pycache__"
    cache.mkdir()
    (cache / "run.pyc").write_bytes(b"generated")
    return repository, sync_script


def _wrapper(path: Path) -> None:
    path.write_text(
        """
function global:robocopy {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]] $RoboArgs
    )
    [System.IO.File]::WriteAllLines($env:ROBOCOPY_ARGS_LOG, $RoboArgs)
    if (-not ($RoboArgs -contains '/L')) {
        [System.IO.File]::WriteAllText($env:ROBOCOPY_MUTATION_MARKER, 'mutated')
    }
    $global:LASTEXITCODE = 1
    return '    New File                  1 fixture'
}
& $env:SYNC_SCRIPT -WhatIfMode -Skill alpha
""".lstrip(),
        encoding="utf-8",
    )


def _snapshot(root: Path) -> tuple[tuple[str, ...], dict[str, bytes]]:
    if not root.exists():
        return (), {}
    directories = tuple(
        sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_dir()
        )
    )
    files = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    return directories, files


def _run_dry_sync(tmp_path: Path, *, create_destination: bool) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
    _, sync_script = _fixture_repository(tmp_path)
    profile = tmp_path / "profile"
    profile.mkdir(parents=True)
    destination = profile / ".codex" / "skills"
    if create_destination:
        generated = destination / "alpha" / "scripts" / "uia" / "bin"
        generated.mkdir(parents=True)
        (destination / "alpha" / "owner.txt").write_bytes(b"owner-data")
        (generated / "driver.dll").write_bytes(b"generated-owner-data")
    wrapper = tmp_path / "invoke-sync.ps1"
    _wrapper(wrapper)
    arguments_log = tmp_path / "robocopy-arguments.txt"
    mutation_marker = tmp_path / "robocopy-mutated.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "USERPROFILE": str(profile),
            "SYNC_SCRIPT": str(sync_script),
            "ROBOCOPY_ARGS_LOG": str(arguments_log),
            "ROBOCOPY_MUTATION_MARKER": str(mutation_marker),
        }
    )
    completed = subprocess.run(
        [
            _powershell(),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(wrapper),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=environment,
    )
    return completed, destination, arguments_log, mutation_marker


def test_dry_run_is_non_destructive_and_excludes_generated_artifacts(
    tmp_path: Path,
) -> None:
    _, sync_script = _fixture_repository(tmp_path)
    profile = tmp_path / "profile"
    destination = profile / ".codex" / "skills"
    generated = destination / "alpha" / "scripts" / "uia" / "bin"
    generated.mkdir(parents=True)
    (destination / "alpha" / "owner.txt").write_bytes(b"owner-data")
    (generated / "driver.dll").write_bytes(b"generated-owner-data")
    before = _snapshot(destination)

    wrapper = tmp_path / "invoke-sync.ps1"
    _wrapper(wrapper)
    arguments_log = tmp_path / "robocopy-arguments.txt"
    mutation_marker = tmp_path / "robocopy-mutated.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "USERPROFILE": str(profile),
            "SYNC_SCRIPT": str(sync_script),
            "ROBOCOPY_ARGS_LOG": str(arguments_log),
            "ROBOCOPY_MUTATION_MARKER": str(mutation_marker),
        }
    )
    completed = subprocess.run(
        [
            _powershell(),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(wrapper),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr
    assert _snapshot(destination) == before
    assert not mutation_marker.exists()
    arguments = arguments_log.read_text(encoding="utf-8").splitlines()
    assert "/L" in arguments
    assert "/XD" in arguments
    assert "__pycache__" in arguments
    assert ".pytest_cache" in arguments
    assert "/XF" in arguments
    assert "*.pyc" in arguments
    assert "*.pyo" in arguments
    assert "/XJ" in arguments
    normalized = [argument.replace("/", "\\").casefold() for argument in arguments]
    assert sum(argument.endswith("scripts\\uia\\bin") for argument in normalized) == 2


def test_dry_run_does_not_create_a_missing_destination_root(tmp_path: Path) -> None:
    completed, destination, _, mutation_marker = _run_dry_sync(
        tmp_path, create_destination=False
    )

    assert completed.returncode == 0, completed.stderr
    assert not destination.exists()
    assert not mutation_marker.exists()


def test_sync_script_statically_guards_every_mirror_destination() -> None:
    source = (
        Path(__file__).resolve().parents[1] / "sync-agent-skills.ps1"
    ).read_text(encoding="utf-8")

    assert "Assert-SafeSkillName $candidate.Name" in source
    assert "Assert-ImmediateChild $sourceRoot $dir.FullName 'Source skill'" in source
    assert "Assert-ImmediateChild $destRoot" in source
    assert "Assert-SafeExistingDirectory $dst 'Destination skill'" in source
    assert "Assert-NoReparseDescendants $dst 'Destination skill'" in source
    assert "Assert-NoReparseDescendants $src 'Source skill'" in source
    assert "[System.IO.FileAttributes]::ReparsePoint" in source
    robocopy_index = source.index("$output = & robocopy @roboArgs")
    assert source.rindex("Assert-ImmediateChild $destRoot", 0, robocopy_index) < robocopy_index
    assert source.rindex("Assert-NoReparseDescendants $dst", 0, robocopy_index) < robocopy_index
    assert source.rindex("Assert-NoReparseDescendants $src", 0, robocopy_index) < robocopy_index


def test_dry_run_rejects_unsafe_selected_skill_name_before_robocopy(
    tmp_path: Path,
) -> None:
    _, sync_script = _fixture_repository(tmp_path)
    profile = tmp_path / "profile"
    profile.mkdir()
    wrapper = tmp_path / "invoke-sync.ps1"
    _wrapper(wrapper)
    wrapper.write_text(
        wrapper.read_text(encoding="utf-8").replace(
            "& $env:SYNC_SCRIPT -WhatIfMode -Skill alpha",
            "& $env:SYNC_SCRIPT -WhatIfMode -Skill '../unsafe'",
        ),
        encoding="utf-8",
    )
    arguments_log = tmp_path / "robocopy-arguments.txt"
    mutation_marker = tmp_path / "robocopy-mutated.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "USERPROFILE": str(profile),
            "SYNC_SCRIPT": str(sync_script),
            "ROBOCOPY_ARGS_LOG": str(arguments_log),
            "ROBOCOPY_MUTATION_MARKER": str(mutation_marker),
        }
    )
    completed = subprocess.run(
        [
            _powershell(),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(wrapper),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=environment,
    )

    assert completed.returncode != 0
    assert "Unsafe skill folder name" in (completed.stdout + completed.stderr)
    assert not arguments_log.exists()
    assert not mutation_marker.exists()
    assert not (profile / ".codex" / "skills").exists()


def test_dry_run_rejects_reparse_destination_before_robocopy(tmp_path: Path) -> None:
    _, sync_script = _fixture_repository(tmp_path)
    profile = tmp_path / "profile"
    destination = profile / ".codex" / "skills"
    outside = tmp_path / "outside-owner"
    destination.mkdir(parents=True)
    outside.mkdir()
    link = destination / "alpha"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlink creation is unavailable: {exc}")

    wrapper = tmp_path / "invoke-sync.ps1"
    _wrapper(wrapper)
    arguments_log = tmp_path / "robocopy-arguments.txt"
    mutation_marker = tmp_path / "robocopy-mutated.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "USERPROFILE": str(profile),
            "SYNC_SCRIPT": str(sync_script),
            "ROBOCOPY_ARGS_LOG": str(arguments_log),
            "ROBOCOPY_MUTATION_MARKER": str(mutation_marker),
        }
    )
    completed = subprocess.run(
        [
            _powershell(),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(wrapper),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=environment,
    )

    assert completed.returncode != 0
    assert "symlink or reparse-point" in (completed.stdout + completed.stderr)
    assert not arguments_log.exists()
    assert not mutation_marker.exists()
    assert list(outside.iterdir()) == []


def test_dry_run_rejects_nested_reparse_destination_before_robocopy(
    tmp_path: Path,
) -> None:
    _, sync_script = _fixture_repository(tmp_path)
    profile = tmp_path / "profile"
    destination = profile / ".codex" / "skills"
    skill = destination / "alpha"
    outside = tmp_path / "outside-owner"
    skill.mkdir(parents=True)
    outside.mkdir()
    link = skill / "nested-owner"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlink creation is unavailable: {exc}")

    wrapper = tmp_path / "invoke-sync.ps1"
    _wrapper(wrapper)
    arguments_log = tmp_path / "robocopy-arguments.txt"
    mutation_marker = tmp_path / "robocopy-mutated.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "USERPROFILE": str(profile),
            "SYNC_SCRIPT": str(sync_script),
            "ROBOCOPY_ARGS_LOG": str(arguments_log),
            "ROBOCOPY_MUTATION_MARKER": str(mutation_marker),
        }
    )
    completed = subprocess.run(
        [
            _powershell(),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(wrapper),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=environment,
    )

    assert completed.returncode != 0
    assert "symlink or reparse point" in (completed.stdout + completed.stderr)
    assert not arguments_log.exists()
    assert not mutation_marker.exists()
    assert list(outside.iterdir()) == []
