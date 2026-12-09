"""Storage/IPC migration checks only; all resource operations are mocked."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_owned_probe_argv_and_yaml_reader(monkeypatch):
    deploy = module('deploy/deploy.py', 'yaml_deploy_probe')
    calls = []
    expected = {'executable': 'fixture-python', 'version': '3.11.7', 'implementation': 'CPython',
                'bits': 64, 'system': deploy.platform.system(), 'machine': 'AMD64'}
    def run(argv, **kw):
        calls.append(argv)
        assert argv[1:4] == ['-I', '-B', '-c']
        assert Path(argv[5]) == deploy.protocol.CORE / 'yaml_io.py'
        assert 'sys.path' not in argv[4] and 'import json' not in argv[4]
        compile(argv[4], '<owned-probe-fixture>', 'exec')
        return deploy.protocol.yaml.dumps(expected)
    monkeypatch.setattr(deploy, 'run', run)
    assert deploy.python_identity('fixture-python') == expected
    assert len(calls) == 1
    for system in ('windows', 'linux'):
        _, path = deploy.lock_paths(system)
        packages = deploy.protocol.read(path)
        assert path.suffix == '.yaml' and any(p['name'] == 'torch' for p in packages)


def test_explicit_runtime_import_requalifies_without_rewriting_original(tmp_path, monkeypatch):
    deploy = module('deploy/deploy.py', 'yaml_deploy_import')
    monkeypatch.setattr(deploy, 'REPO_ROOT', tmp_path / 'fictional-source')
    root = tmp_path / 'runtime'
    root.mkdir()
    stack = {'comfyui_commit': deploy.COMFY_COMMIT, 'platform': 'fixture', 'packages_sha256': 'current-encoding'}
    identity = {'executable': 'fixture-python', 'version': '3.11.7'}
    old = {'schema': 'metaclaw.videogen.deployment/1', 'runtime_dir': str(root.resolve()),
           'state': 'installed', 'stack': {**stack, 'packages_sha256': 'original-encoding'},
           'python_runtime': identity, 'python_bootstrap': identity}
    path = root / 'videogen-deployment.json'
    original = deploy.protocol.external.dumps(old).encode('utf8')
    path.write_bytes(original)
    calls = []
    monkeypatch.setattr(deploy, 'stack_identity', lambda: stack)
    for name, result in [('validate_checkout', {}), ('python_identity', identity), ('verify_packages', {'fixture': '1'}), ('gpu_probe', {'kernel_smoke': 'fixture_only'})]:
        monkeypatch.setattr(deploy, name, lambda *a, name=name, result=result: (calls.append(name), result)[1])
    args = SimpleNamespace(runtime_dir=root, gpu=0)
    with pytest.raises(deploy.DeploymentError, match='no current'):
        deploy.load_marker(root)
    assert calls == []
    result = deploy.import_original_runtime(args)
    assert result['migration'] == 'explicit_requalified_import'
    assert calls == ['validate_checkout', 'python_identity', 'verify_packages', 'gpu_probe']
    assert path.read_bytes() == original
    assert deploy.load_marker(root, complete=True) == result
    (root / deploy.MARKER).write_text('invalid: current', encoding='utf8')
    with pytest.raises(ValueError):
        deploy.load_marker(root)
    with pytest.raises(deploy.DeploymentError, match='authoritative'):
        deploy.import_original_runtime(args)
    assert path.read_bytes() == original


def test_bootstrap_import_does_not_install_and_preserves_old(tmp_path, monkeypatch):
    deploy = module('deploy/deploy.py', 'yaml_bootstrap_deploy')
    monkeypatch.setitem(sys.modules, 'deploy', deploy)
    bootstrap = module('deploy/bootstrap_python.py', 'yaml_bootstrap')
    root = tmp_path / 'runtime'
    root.mkdir()
    monkeypatch.setattr(bootstrap, 'checked_runtime', lambda p: p)
    monkeypatch.setattr(bootstrap, 'host_platform', lambda: 'windows')
    monkeypatch.setattr(bootstrap, 'sha256', lambda p: 'fixture-binary')
    identity = {'executable': 'fixture-python', 'version': bootstrap.PYTHON_VERSION}
    monkeypatch.setattr(bootstrap, 'python_identity', lambda p: identity)
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda *a, **k: pytest.fail('unexpected install'))
    monkeypatch.setattr(bootstrap.subprocess, 'check_output', lambda *a, **k: pytest.fail('unexpected install'))
    (root / 'uv.exe').write_bytes(b'fixture')
    old = {'schema': 'metaclaw.videogen.python-bootstrap/1', 'root': str(root), 'state': 'installed',
           'uv_archive_sha256': bootstrap.ASSETS['windows'][1], 'uv_binary_sha256': 'fixture-binary',
           'python_version': bootstrap.PYTHON_VERSION, 'python': identity}
    raw = deploy.protocol.external.dumps(old).encode('utf8')
    (root / 'bootstrap.json').write_bytes(raw)
    result = bootstrap.bootstrap(root, import_original=True)
    assert result['schema'].endswith('/2')
    assert (root / 'bootstrap.json').read_bytes() == raw


def test_acquisition_events_and_legacy_import_are_copy_on_write(tmp_path, monkeypatch):
    downloader = module('scripts/download_models.py', 'yaml_download_import')
    catalog = tmp_path / 'catalog'
    catalog.mkdir()
    legacy = catalog / ('download-events-' + downloader.RUN_NAME + '.jsonl')
    legacy.write_bytes(b'{"historical":true}\n')
    downloader.append_event(catalog, {'status': 'fixture'})
    files = list((catalog / ('download-events-' + downloader.RUN_NAME)).glob('*.yaml'))
    assert len(files) == 1 and downloader.protocol.read(files[0])['status'] == 'fixture'
    assert legacy.read_bytes() == b'{"historical":true}\n'
    old = tmp_path / 'zoo.json'
    old.write_bytes(b'{"models":[]}')
    current = old.with_suffix('.yaml')
    current.write_text('invalid: current', encoding='utf8')
    monkeypatch.setattr(downloader, 'validate_models', lambda *a: pytest.fail('invalid current fell back'))
    assert downloader.main(['--manifest', str(old), '--dry-run']) == 2
    assert old.read_bytes() == b'{"models":[]}'


def test_authored_project_to_vendor_graph_keeps_physical_settings():
    demo = module('scripts/run_demo.py', 'yaml_demo')
    project, shot, directory = demo.load_shot('robot-demo', 'shot-001')
    graph, info = demo.build_graph(shot, directory, 'fixture.png', 'fixture', {})
    assert project['id'] == 'robot-demo'
    assert info['params']['width'] == shot['width']
    assert any(n['class_type'] == 'KSampler' for n in graph.values())
    assert info['workflow_path'].endswith('.api.yaml')
    for name in ('text-to-video', 'image-to-video'):
        value = demo.protocol.import_request(ROOT / 'projects/deployment-smoke' / (name + '.yaml'))
        assert isinstance(value['prompt'], str)
