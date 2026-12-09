"""Local HTTP contract checks with fake GPU operations and optional aiohttp."""
from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip('aiohttp')
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from service import api


async def yaml_response(response):
    assert response.content_type == 'application/yaml'
    return api.data.yaml.loads(await response.text())


async def post_job(client, value, headers=None):
    return await client.post('/jobs', data=api.data.yaml.dumps(value),
                             headers={'Content-Type': 'application/yaml', **(headers or {})})


@pytest.fixture
def tmp_path():
    (ROOT / 'tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='api-test-', dir=ROOT / 'tmp') as directory:
        yield Path(directory)


@pytest.fixture
def gpu(monkeypatch):
    class OfflineWorker:
        endpoint = 'http://127.0.0.1:18188'
        device_type = 'cuda'

        def request(self, route):
            assert route == '/system_stats'
            return {'devices': [{'type': self.device_type, 'name': 'offline-contract-GPU'}]}

    worker = OfflineWorker()
    monkeypatch.setattr(api, 'ComfyClient', lambda endpoint: worker)
    monkeypatch.setattr(api, 'status', lambda *args, **kwargs: {'state': 'queued'})
    return worker


def submitted(root, job_id):
    job = root / job_id
    job.mkdir(parents=True)
    api.data.write_new(job / 'submission.yaml', {'prompt_id': 'offline-prompt'})
    return job


def http_client(root):
    return TestClient(TestServer(api.make_app(jobs_root=root, port=8190)), headers={'Host': '127.0.0.1:8190'})


def test_health_distinguishes_cuda_from_unavailable(tmp_path, gpu):
    async def scenario():
        async with http_client(tmp_path) as client:
            response = await client.get('/health')
            assert response.status == 200
            assert (await yaml_response(response))['capabilities'] == ['text-to-video']
            gpu.device_type = 'cpu'
            response = await client.get('/health')
            assert response.status == 503 and (await yaml_response(response))['state'] == 'unavailable'

    asyncio.run(scenario())


@pytest.mark.parametrize('headers', [{'Host': 'gpu.example:8190'}, {'Host': '127.0.0.1:80'}, {'Origin': 'https://untrusted.example'}, {'Origin': 'null'}])
def test_host_and_browser_origin_boundary_blocks_before_submission(tmp_path, gpu, monkeypatch, headers):
    calls = []
    monkeypatch.setattr(api, 'submit', lambda *args, **kwargs: calls.append(args))

    async def scenario():
        async with http_client(tmp_path) as client:
            response = await post_job(client, {'prompt': 'A bird.'}, headers=headers)
            assert response.status == 403
            assert calls == []

    asyncio.run(scenario())


@pytest.mark.parametrize('payload', [[], {'prompt': 'x', 'image': 'C:/private.png'}, {'prompt': 'x', 'image': None}, {'prompt': 'x', 'steps': True}, {'prompt': 'x', 'unknown': 1}, {}])
def test_api_rejects_file_references_and_invalid_settings_without_gpu_call(tmp_path, gpu, monkeypatch, payload):
    calls = []
    monkeypatch.setattr(api, 'submit', lambda *args, **kwargs: calls.append(args))

    async def scenario():
        async with http_client(tmp_path) as client:
            response = await post_job(client, payload)
            assert response.status == 400
            assert 'error' in await yaml_response(response)
            assert calls == []

    asyncio.run(scenario())


def test_request_content_type_yaml_parse_and_size_limits(tmp_path, gpu):
    async def scenario():
        async with http_client(tmp_path) as client:
            assert (await client.post('/jobs', data='prompt=x')).status == 415
            bad = await client.post('/jobs', data='{', headers={'Content-Type': 'application/yaml'})
            assert bad.status == 400
            huge = await client.post('/jobs', data='{"prompt":"' + 'x' * 70000 + '"}', headers={'Content-Type': 'application/yaml'})
            assert huge.status == 413

    asyncio.run(scenario())


def test_concurrent_submissions_are_serialized_and_pending_limit_is_enforced(tmp_path, gpu, monkeypatch):
    calls = []

    def fake_submit(client, raw, *, jobs_root):
        assert client is gpu
        calls.append(dict(raw))
        return submitted(jobs_root, f'{len(calls):032x}')

    monkeypatch.setattr(api, 'submit', fake_submit)

    async def scenario():
        async with http_client(tmp_path) as client:
            responses = await asyncio.gather(*(post_job(client, {'prompt': f'Bird {i}', 'seed': i}) for i in range(5)))
            assert sorted(response.status for response in responses) == [202, 202, 202, 202, 429]
            accepted = [await yaml_response(response) for response in responses if response.status == 202]
            assert len({record['job_id'] for record in accepted}) == 4
            assert all(record['status_url'] == f'/jobs/{record["job_id"]}' for record in accepted)
            assert all(record['video_url'].endswith('/video') for record in accepted)
            assert len(calls) == 4
            assert all(raw['width'] == 832 for raw in calls)

    asyncio.run(scenario())


def test_submission_failure_returns_service_error_without_api_retry(tmp_path, gpu, monkeypatch):
    calls = []

    def failed_submit(*args, **kwargs):
        calls.append(args)
        raise RuntimeError('Submission was not confirmed; inspect retained record before retrying')

    monkeypatch.setattr(api, 'submit', failed_submit)

    async def scenario():
        async with http_client(tmp_path) as client:
            response = await post_job(client, {'prompt': 'A bird.'})
            assert response.status == 503
            assert 'not confirmed' in (await yaml_response(response))['error']
            assert len(calls) == 1

    asyncio.run(scenario())


def test_unknown_jobs_are_404_and_unverified_video_is_conflict(tmp_path, gpu):
    job = submitted(tmp_path, 'a' * 32)

    async def scenario():
        async with http_client(tmp_path) as client:
            assert (await client.get('/jobs/not-a-job')).status == 404
            assert (await client.get('/jobs/' + 'b' * 32)).status == 404
            assert (await client.get(f'/jobs/{job.name}/video')).status == 409

    asyncio.run(scenario())


def test_status_omits_raw_workflow_history_and_reads_terminal_failure(tmp_path, gpu, monkeypatch):
    job = submitted(tmp_path, 'a' * 32)
    monkeypatch.setattr(api, 'status', lambda *args, **kwargs: {'state': 'running', 'prompt_id': 'pid', 'history': {'large_internal_graph': {}}})

    async def scenario():
        async with http_client(tmp_path) as client:
            response = await client.get(f'/jobs/{job.name}')
            assert await yaml_response(response) == {'state': 'running', 'prompt_id': 'pid'}
            api.data.write_new(job / 'failure.yaml', {'state': 'verification_failed', 'error': 'bad frame count'})
            response = await client.get(f'/jobs/{job.name}')
            assert (await yaml_response(response))['state'] == 'verification_failed'

    asyncio.run(scenario())


def test_verified_video_is_downloadable_with_job_filename(tmp_path, gpu):
    job = submitted(tmp_path, 'a' * 32)
    api.data.write_new(job / 'result.yaml', {'state': 'complete'})
    (job / 'video.mp4').write_bytes(b'verified-output-fixture')

    async def scenario():
        async with http_client(tmp_path) as client:
            response = await client.get(f'/jobs/{job.name}/video')
            assert response.status == 200
            assert await response.read() == b'verified-output-fixture'
            assert response.headers['Content-Disposition'] == f'attachment; filename="{job.name}.mp4"'

    asyncio.run(scenario())


def test_restart_collector_records_verification_failure_and_continues_other_jobs(tmp_path, gpu, monkeypatch):
    bad = submitted(tmp_path, 'a' * 32)
    good = submitted(tmp_path, 'b' * 32)
    calls = []
    monkeypatch.setattr(api, 'status', lambda *args, **kwargs: {'state': 'ready', 'prompt_id': 'pid'})

    def fake_collect(job, current, **kwargs):
        calls.append(job.name)
        if job == bad:
            raise ValueError('Video decoder rejected invalid media')
        api.data.write_new(job / 'result.yaml', {'state': 'complete'})

    monkeypatch.setattr(api, 'collect', fake_collect)

    async def scenario():
        async with http_client(tmp_path):
            for _ in range(100):
                if (good / 'result.yaml').exists():
                    break
                await asyncio.sleep(0.01)
            assert api.data.read(bad / 'failure.yaml')['state'] == 'verification_failed'
            assert (good / 'result.yaml').is_file()
            assert calls == [bad.name, good.name]

    asyncio.run(scenario())
