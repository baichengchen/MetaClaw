"""Versioned scheduler/CLI transport with mocked processes; no jobs are run."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from distillation import scheduler as s, cli_dataset as cli
from distillation.dataset import DistillationDataset, DatasetCorruptionError
from distillation.dataset_legacy import canonical_json
from distillation.resources import ResourceAssignment


def test_new_supervisor_and_launcher_pair_yaml_with_mocked_processes(tmp_path, monkeypatch):
    observed = []
    def fake_popen(command, **kwargs):
        observed.append(command)
        if '_supervise-job' in command:
            path = Path(command[command.index('--manifest') + 1])
            nonce = command[command.index('--launch-nonce') + 1]
            manifest = yaml_io.read_yaml(path)
            assert path.name == 'manifest.yaml'
            assert manifest['encoding'] == s.SCHEDULER_BINDING
            assert s.supervise_job(path, nonce) == 0
        class Process:
            pid = 54321
            def wait(self): return 0
        return Process()
    monkeypatch.setattr(s.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(s, '_wait_for_process_create_time', lambda *_: 123.5)
    monkeypatch.setattr(s, '_apply_cpu_affinity', lambda *_: None)
    manager = s.BackgroundJobManager(tmp_path / 'jobs')
    first = manager.launch(['never-executed.exe', 'fixture'], working_directory=tmp_path,
                           resource_assignment=ResourceAssignment((0,), label='fixture'))
    assert first['status'] == 'succeeded' and first['return_code'] == 0
    assert first['schema_version'] == s.JOB_SCHEMA_VERSION
    second = manager.resume(first['job_id'])
    assert second['status'] == 'succeeded' and second['parent_job_id'] == first['job_id']
    assert len(observed) == 4
    assert not list((tmp_path / 'jobs').rglob('*.json'))
    assert len(manager.list()) == 2


def test_old_jobs_are_read_only_and_current_corruption_never_downgrades(tmp_path, monkeypatch):
    manager = s.BackgroundJobManager(tmp_path)
    directory = tmp_path / 'original'
    directory.mkdir()
    path = directory / 'manifest.json'
    original = {'schema_version': s.LEGACY_JOB_SCHEMA_VERSION, 'job_id': 'original', 'status': 'running', 'created_at': 'old'}
    path.write_text(canonical_json(original), encoding='utf-8')
    before = path.read_bytes()
    monkeypatch.setattr(s, '_process_matches', lambda *_: pytest.fail('old job must not probe processes'))
    monkeypatch.setattr(s, '_wait_for_process_create_time', lambda *_: pytest.fail('old supervisor must not inspect processes'))
    monkeypatch.setattr(s.subprocess, 'Popen', lambda *_a, **_k: pytest.fail('old job must not replay'))
    assert manager.status('original') == original
    assert manager.list() == [original]
    for operation in (lambda: manager.cancel('original'), lambda: manager.resume('original')):
        with pytest.raises(DatasetCorruptionError, match='read-only'):
            operation()
    assert s.supervise_job(path, 'anything') == 125
    assert path.read_bytes() == before
    assert not (directory / '.job.lock').exists()
    (directory / 'manifest.yaml').write_text('schema_version: a\nschema_version: b\n', encoding='utf-8')
    with pytest.raises(DatasetCorruptionError):
        manager.status('original')


def test_original_queue_retains_records_but_cannot_claim_or_requeue(tmp_path):
    path = tmp_path / 'queue.jsonl'
    original = {'schema_version': s.LEGACY_QUEUE_SCHEMA_VERSION, 'queue_id': 'original-id',
                'status': 'pending', 'score': 1.0, 'created_at': 'old'}
    path.write_text(canonical_json(original) + '\n', encoding='utf-8')
    before = path.read_bytes()
    queue = s.ActiveLearningQueue(tmp_path / 'queue.yaml')
    assert queue.records() == [original]
    for operation in (lambda: queue.claim('worker'), lambda: queue.requeue('original-id'),
                      lambda: queue.enqueue([{'x': 1}], score=1, reason='fixture', model_version='fixture')):
        with pytest.raises(DatasetCorruptionError, match='read-only'):
            operation()
    assert path.read_bytes() == before
    assert not (tmp_path / 'queue.jsonl.lock').exists()
    (tmp_path / 'queue.yaml').write_text('---\nschema_version: broken\n', encoding='utf-8')
    with pytest.raises(DatasetCorruptionError):
        s.ActiveLearningQueue(tmp_path / 'queue.yaml')


def test_cli_summary_and_cases_use_one_yaml_document_or_explicit_stream(tmp_path, capsys):
    store = DistillationDataset(tmp_path / 'data')
    assert cli.main(['summary', '--root', str(store.root)]) == 0
    output = capsys.readouterr()
    assert output.err == ''
    assert yaml_io.loads(output.out)['schema_version'] == store.schema_version
    path = tmp_path / 'cases.yaml'
    expected = [{'problem': {'id': 'first'}}, {'problem': {'id': 'second'}}]
    for content in (yaml_io.dumps(expected), yaml_io.dumps({'cases': expected}), yaml_io.dump_all(expected)):
        path.write_text(content, encoding='utf-8')
        assert cli._read_case_records(path) == expected
    path.write_text('cases: []\ncases: []\n', encoding='utf-8')
    with pytest.raises(ValueError):
        cli._read_case_records(path)


def test_bad_generation_or_nonce_never_starts_mocked_target(tmp_path, monkeypatch):
    path = tmp_path / 'manifest.yaml'
    monkeypatch.setattr(s.subprocess, 'Popen', lambda *_a, **_k: pytest.fail('invalid authority must not start'))
    monkeypatch.setattr(s, '_wait_for_process_create_time', lambda *_: 123.0)
    for document in ({'schema_version': s.LEGACY_JOB_SCHEMA_VERSION},
                     {'schema_version': s.JOB_SCHEMA_VERSION, 'encoding': s.SCHEDULER_BINDING,
                      'launch_nonce_sha256': 'a' * 64}):
        path.write_text(yaml_io.dumps(document), encoding='utf-8')
        assert s.supervise_job(path, 'wrong nonce') == 125
