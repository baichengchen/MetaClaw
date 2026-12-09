"""Retired Python HARP release builder and installed acceptance: refusal only (HARP-033)."""
import ast
import builtins
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
ARCHIVED = ('metaclaw_solvers.harp', 'metaclaw_solvers.antenna_evaluation')
ARCHIVED_PATHS = ('metaclaw_solvers/harp', 'metaclaw_solvers/antenna_evaluation')
COMMANDS = {
    'build-harp-windows-runtime.py': ('build', ['--root', 'ROOT', '--output', 'OUT'],
                                      'metaclaw.harp-windows-native/2'),
    'verify-installed-antenna.py': ('verify', ['--install-root', 'ROOT', '--scene', 'SCENE', '--output', 'OUT'],
                                    'metaclaw.installed-antenna-acceptance/2'),
}


def script(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_').removesuffix('.py'), SCRIPTS/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('name', sorted(COMMANDS))
def test_retired_command_source_names_no_archived_solver_and_imports_only_the_standard_library(name):
    text = (SCRIPTS/name).read_text(encoding='utf-8')
    assert not any(item in text for item in ARCHIVED + ARCHIVED_PATHS)
    imported = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import): imported.update(alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom): imported.add(node.module)
    assert imported == {'__future__', 'argparse', 'json', 'sys'}


@pytest.mark.parametrize('name', sorted(COMMANDS))
def test_retired_command_refuses_with_exit_3_and_touches_nothing(name, tmp_path, monkeypatch, capsys):
    entry, arguments, schema = COMMANDS[name]
    module = script(name)
    real_import = builtins.__import__
    def no_application_import(target, *args, **kwargs):
        assert not target.startswith(('metaclaw_', 'simulation')), target
        return real_import(target, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_application_import)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('retired command launched a process'))
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: pytest.fail('retired command launched a process'))
    monkeypatch.chdir(tmp_path)
    before = dict(os.environ)
    arguments = [str(tmp_path/value) if value.isupper() else value for value in arguments]
    assert module.main(arguments) == module.EXIT_RETIRED == 3
    value = json.loads(capsys.readouterr().out)
    assert value == module.retired()
    assert value['schema'] == schema and value['status'] == 'retired'
    assert value['code'] == module.RETIREMENT_CODE == 'HARP_PYTHON_SOLVER_RETIRED'
    assert all(item is False for key, item in value.items() if isinstance(item, bool))
    with pytest.raises(RuntimeError, match='HARP_PYTHON_SOLVER_RETIRED'):
        getattr(module, entry)(tmp_path/'ROOT', tmp_path/'OUT')
    assert list(tmp_path.iterdir()) == [] and dict(os.environ) == before


@pytest.mark.parametrize('name', sorted(COMMANDS))
def test_retired_command_process_exits_3_with_one_json_line(name, tmp_path):
    done = subprocess.run([sys.executable, str(SCRIPTS/name), *COMMANDS[name][1]], cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 3 and done.stderr == ''
    assert json.loads(done.stdout)['code'] == 'HARP_PYTHON_SOLVER_RETIRED'
    assert list(tmp_path.iterdir()) == []


def test_no_tracked_top_level_script_imports_the_archived_python_solver():
    """HARP-033: active scripts neither import nor path-address the archived solver."""
    offenders = []
    for path in sorted(SCRIPTS.glob('*.py')):
        text = path.read_text(encoding='utf-8', errors='replace')
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            offenders += [(path.name, item) for item in names if item.startswith(ARCHIVED)]
    assert offenders == []
