"""Package boundary: explicit closures, stdlib-only imports, pins and real callers."""
import ast
import inspect
from pathlib import Path
import subprocess
import sys

import pytest

import metaclaw_solvers.hfss as package
from metaclaw_solvers.hfss import protocol, transport

ROOT = Path(package.__file__).resolve().parent


def test_declared_host_closure_is_exactly_the_package_modules():
    assert sorted(package.HOST_MODULES) == sorted(path.name for path in ROOT.glob("*.py"))
    assert set(package.WORKER_MODULES) < set(package.HOST_MODULES)
    assert {"client.py", "worker.py"}.isdisjoint(package.WORKER_MODULES)


def test_managed_host_snapshot_and_bound_worker_closures_include_the_api():
    from metaclaw_hfss.runtime import design_campaign, design_host
    assets = [name for name in design_host._ASSETS if name.startswith("python/metaclaw_solvers/hfss/")]
    assert assets == ["python/metaclaw_solvers/hfss/" + name for name in package.HOST_MODULES]
    support = design_campaign.bound_simulation_support()
    bound = sorted(name for name in support if name.startswith("hfss/metaclaw_solvers/hfss/"))
    assert bound == sorted("hfss/metaclaw_solvers/hfss/" + name for name in package.WORKER_MODULES)
    assert all(Path(support[name]).resolve() == (ROOT / name.rsplit("/", 1)[1]).resolve() for name in bound)


@pytest.mark.parametrize("name", package.HOST_MODULES)
def test_module_level_imports_are_standard_library_or_package_relative(name):
    tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names), name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module == "__future__" or node.module.split(".")[0] in sys.stdlib_module_names, name
        elif isinstance(node, ast.ImportFrom) and name in package.WORKER_MODULES:
            # Bound native workers never receive the host-only client or worker.
            assert node.module not in ("client", "worker"), name
            assert not {alias.name for alias in node.names} & {"client", "worker"}, name


def test_worker_closure_imports_without_checkout_site_or_vendor_packages(tmp_path):
    for name in package.WORKER_MODULES:
        target = tmp_path / "metaclaw_solvers/hfss" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    (tmp_path / "metaclaw_solvers/__init__.py").write_bytes((ROOT.parent / "__init__.py").read_bytes())
    script = """
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from metaclaw_solvers.hfss import protocol, selection, transport
for name, module in list(sys.modules.items()):
    if name.split('.')[0] == 'metaclaw_solvers':
        assert Path(module.__file__).resolve().is_relative_to(root), name
assert not any(name.split('.')[0] in ('ansys', 'pyaedt', 'metamaxwell', 'metaclaw_hfss', 'simulation') for name in sys.modules)
print('closed canonical worker imports')
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", script, str(tmp_path)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "closed canonical worker imports" in result.stdout


def test_transport_pins_match_the_license_authority():
    from simulation import hfss_license_gate as gate
    assert transport.AEDT_EXE == gate.CANONICAL_AEDT_EXECUTABLE
    assert transport.AEDT_SHA256 == gate.EXACT_BASE_AEDT_SHA256
    assert transport.AEDT_FILE_VERSION == gate.EXACT_BASE_AEDT_FILE_VERSION
    assert transport.desktop_launch_options(5000)["close_on_exit"] is False


def test_protocol_messages_have_no_code_or_shell_escape():
    fields = protocol._COMMAND_KEYS | protocol._REPLY_KEYS
    assert not {"module", "callable", "callback", "script", "argv", "eval", "exec", "import", "shell"} & fields
    roster = {operation.value for operation in protocol.Operation}
    assert roster == {operation.value for operation in protocol._COMMAND_FIELDS}
    assert roster == {operation.value for operation in protocol._REPLY_KIND}


def test_real_consumers_use_the_one_canonical_seam():
    from metaclaw_hfss.runtime import design_campaign
    from simulation.adapters.hfss_construction import canonical_design, retained_field_transport
    result = inspect.getsource(design_campaign.result_from_run)
    assert "plan_production_exports" in result and "classify_execution" in result
    assert "antenna-complex-rf.yaml" not in result  # never selected by basename
    assert canonical_design.owned_transport is transport and retained_field_transport.owned_transport is transport
    assert retained_field_transport._SETTINGS == transport.settings_for(transport.LEGACY_TRANSPORT)
    assert retained_field_transport.WNUA_SETTINGS == transport.settings_for(transport.WNUA_TRANSPORT)
    dispatch = inspect.getsource(canonical_design.dispatch)
    for name in ("capture_owned_session", "release_owned_session", "desktop_launch_options",
                 "require_launch_environment", "production_declaration"):
        assert name in dispatch
    assert "release_hfss_desktop" not in dispatch


def test_existing_managed_host_callers_enter_the_canonical_client(monkeypatch, tmp_path):
    from metaclaw_hfss.runtime import design_host
    monkeypatch.setattr(design_host, "load_registered_profile", lambda: {"registered": True})
    monkeypatch.setattr(design_host, "launch", lambda *args, **kwargs: {"success": False, "stage": "test_only"})
    value = design_host.run_registered_or_pinned({"design": 1}, tmp_path / "native", allow_launch=True)
    assert value["success"] is False and value["stage"] == "test_only"
    assert value["hfss_api_reply"]["schema"] == protocol.REPLY_SCHEMA
    assert value["hfss_api_reply"]["operation"] == "solve_fresh"
