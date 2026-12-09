"""Exercise entrypoint startup without loading the Flask application or a solver."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest


def _startup_before_external_import(path: Path) -> str:
    """Run real startup statements up to its first non-stdlib dependency."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    prefix = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in sys.stdlib_module_names | {"__future__"}:
                break
        if isinstance(node, ast.Import):
            if any(item.name.split(".")[0] not in sys.stdlib_module_names for item in node.names):
                break
        if isinstance(node, (ast.FunctionDef, ast.If)):
            break
        prefix.append(node)
    return ast.unparse(ast.Module(body=prefix, type_ignores=[]))


@pytest.mark.parametrize("entrypoint", ["app.py", "launch.py"])
def test_direct_and_isolated_startup_prevents_dependency_and_child_caches(tmp_path, entrypoint):
    source = Path(__file__).with_name(entrypoint)
    startup = tmp_path / "startup.py"
    startup.write_text(_startup_before_external_import(source), encoding="utf-8")
    (tmp_path / "profile_probe.py").write_text("value = 42\n", encoding="utf-8")
    probe = """
import os, sys
from pathlib import Path
assert not sys.dont_write_bytecode
namespace = {'__file__': sys.argv[2], '__name__': 'startup_probe'}
exec(compile(Path(sys.argv[1]).read_text(), sys.argv[2], 'exec'), namespace)
assert sys.dont_write_bytecode
assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import profile_probe
assert profile_probe.value == 42
import subprocess
child = 'import sys; sys.path.insert(0, sys.argv[1]); import profile_probe; assert sys.dont_write_bytecode'
subprocess.run([sys.executable, '-c', child, str(Path(sys.argv[1]).parent)], check=True)
"""
    env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONDONTWRITEBYTECODE"}
    # -I deliberately ignores inherited PYTHON* settings, like a private _pth runtime.
    result = subprocess.run([sys.executable, "-I", "-S", "-c", probe, str(startup), str(source)],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.rglob("*.pyc"))
    assert not list(tmp_path.rglob("__pycache__"))


def test_unprotected_import_reproduces_cache_write(tmp_path):
    (tmp_path / "profile_probe.py").write_text("value = 42\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", "-S", "-c",
                             "import sys; sys.path.insert(0, sys.argv[1]); import profile_probe", str(tmp_path)],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.rglob("*.pyc")), "Negative control must actually exercise bytecode writes"
