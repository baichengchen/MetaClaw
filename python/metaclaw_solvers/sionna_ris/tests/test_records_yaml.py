"""Synthetic persistence/IPC fixtures only; never import a native solver."""
import contextlib
import hashlib
import io
import json
from types import SimpleNamespace

import pytest

from metaclaw_solvers.sionna_ris import records, service, worker, house_worker
from metaclaw_solvers.sionna_ris.retained_jobs import recover_completed_job
from metaclaw_solvers.sionna_ris.scene import VERSIONS, request_contract


def completed_records(directory):
    directory.mkdir()
    native = directory / 'native'
    native.mkdir()
    request = request_contract({'scenePreset': 'house_reference', 'maxCandidates': 1})
    records.save(directory / 'request.yaml', request)
    records.save(native / 'input.yaml', {'request': request})
    result = {'schema': 'metaclaw.sionna-ris-result/1', 'status': 'completed', 'request': request,
              'native': {'versions': VERSIONS}, 'evidence': {'nativeExecution': True},
              'timing': {'totalSeconds': 1.5},
              'binding': {'inputSha256': hashlib.sha256((native / 'input.yaml').read_bytes()).hexdigest()}}
    records.save(native / 'result.yaml', result)
    update_manifest(native)
    return result


def update_manifest(native):
    records.save(native / 'manifest.yaml', {'schema': 'metaclaw.sionna-ris-manifest/1', 'files': [
        {'path': path.name, 'bytes': path.stat().st_size,
         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in [native / 'input.yaml', native / 'result.yaml']]})


def test_closed_record_roundtrip_and_strict_limits(tmp_path):
    payload = {'number': 3.0, 'complex': [[1.2, -3.0]], 'missing': None, 'name': '场景 🛰'}
    path = tmp_path / 'result.yaml'
    records.save(path, payload)
    raw = path.read_bytes()
    assert raw.startswith(b'encoding: yaml-v2\n') and raw.endswith(b'\n')
    assert records.read(path) == payload
    assert type(records.read(path)['number']) is float
    with pytest.raises(ValueError):
        records.decode(raw, max_bytes=10)
    with pytest.raises(ValueError):
        records.decode(raw + b'encoding: yaml-v2\n')
    with pytest.raises(ValueError, match='closed'):
        records.decode('encoding: yaml-v2\nstorage_schema: metaclaw.sionna-ris-storage/2\npayload: []\n')
    with pytest.raises(ValueError, match='plain .yaml'):
        records.save(tmp_path / 'result.json', payload)


def test_current_malformed_record_never_falls_back_to_original(tmp_path):
    (tmp_path / 'job.json').write_text('{"id":"original","status":"completed"}', encoding='utf-8')
    assert records.read(records.selected(tmp_path, 'job'))['id'] == 'original'
    (tmp_path / 'job.yaml').write_text('status: completed\n', encoding='utf-8')
    assert records.selected(tmp_path, 'job').suffix == '.yaml'
    with pytest.raises(ValueError, match='closed'):
        records.read(records.selected(tmp_path, 'job'))


def test_fresh_recovery_is_read_only_and_result_requires_actual_binding(tmp_path, monkeypatch):
    identifier = 'a' * 32
    directory = tmp_path / identifier
    expected = completed_records(directory)
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}
    native_service = service.Service.__new__(service.Service)
    native_service.root, native_service.jobs = tmp_path, {}
    monkeypatch.setattr(service.subprocess, 'Popen', lambda *a, **k: pytest.fail('No worker is authorized'))
    assert native_service.get(identifier)['recoveredFromArtifacts'] is True
    assert native_service.result(identifier) == expected
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}
    # Persisted status alone cannot bypass the exact input/result admission.
    records.save(directory / 'job.yaml', {'id': identifier, 'status': 'completed'})
    expected['binding']['inputSha256'] = '0' * 64
    records.save(directory / 'native/result.yaml', expected)
    update_manifest(directory / 'native')
    with pytest.raises(RuntimeError, match='input hash differs'):
        native_service.result(identifier)


def test_recovery_rejects_mixed_record_generations(tmp_path):
    directory = tmp_path / 'case'
    completed_records(directory)
    (directory / 'request.yaml').unlink()
    (directory / 'request.json').write_text(json.dumps(request_contract({'scenePreset': 'house_reference', 'maxCandidates': 1})), encoding='utf-8')
    with pytest.raises(RuntimeError, match='Mixed native record generations'):
        recover_completed_job(directory, 'b' * 32)


@pytest.mark.parametrize('module', [worker, house_worker])
def test_cli_rejects_original_request_before_worker_execution(tmp_path, monkeypatch, module):
    original = tmp_path / 'request.json'
    original.write_text('{"maxCandidates":1}', encoding='utf-8')
    output = tmp_path / 'output'
    monkeypatch.setattr('sys.argv', ['worker', '--request', str(original), '--output', str(output)])
    monkeypatch.setattr(module, 'run', lambda *a, **k: pytest.fail('Rejected ingress must not execute'))
    with pytest.raises(ValueError, match='Fresh Sionna request'):
        module.main()
    assert records.read(output / 'error.yaml')['status'] == 'failed'
    assert not (output / 'error.json').exists()


def test_probe_uses_complete_yaml_and_separates_vendor_diagnostics(tmp_path, monkeypatch):
    identity = {'versions': VERSIONS, 'variant': 'llvm_ad_rgb', 'device': 'CPU'}
    monkeypatch.setattr(service.importlib.metadata, 'version', lambda name: VERSIONS[name])
    def native_identity():
        print('synthetic vendor diagnostic')
        return identity
    monkeypatch.setattr(worker, 'native_identity', native_identity)
    captures = []
    def child(command, **options):
        assert options['timeout'] == 30 and options['capture_output']
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            exec(command[2], {})
        captures.append((out.getvalue(), err.getvalue()))
        return SimpleNamespace(returncode=0, stdout=out.getvalue(), stderr=err.getvalue())
    monkeypatch.setattr(service.subprocess, 'run', child)
    actual = service.Service(tmp_path / 'jobs')
    assert actual.native == identity
    assert records.decode(captures[0][0]) == identity
    assert captures[0][1] == 'synthetic vendor diagnostic\n'
    monkeypatch.setattr(service.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout='arbitrary diagnostic\n' + records.document(identity), stderr=''))
    malformed = service.Service(tmp_path / 'bad-jobs')
    assert malformed.native is None and malformed.error
