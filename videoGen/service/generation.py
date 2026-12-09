"""Prompt-to-video jobs with exact submitted graphs and resumable collection.

ComfyUI owns its GPU queue. Submission is never retried automatically: a lost
POST acknowledgement is ambiguous and must not silently duplicate GPU work.
"""
from __future__ import annotations

import hashlib
from . import data_protocol as data
import xml.etree.ElementTree as ET
import math
import os
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .client import ComfyClient, ClientError, HTTPClientError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOBS = ROOT / 'output' / 'jobs'
DEFAULTS = {'width': 832, 'height': 480, 'length': 81, 'fps': 24, 'steps': 20,
            'cfg': 5.0, 'seed': 20260905, 'shift': 8.0,
            'negative_prompt': 'blurry, distorted, subtitles, watermark, low quality, deformed hands'}
FIELDS = set(DEFAULTS) | {'prompt', 'image'}


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return data.canonical(value)


def write_new(path, value):
    data.write_new(path, value)


def event(job, state, **details):
    write_new(job / f'event-{time.time_ns()}-{uuid.uuid4().hex[:8]}.yaml',
              {'at': utc_now(), 'state': state, **details})


def validate_request(raw):
    if not isinstance(raw, dict) or set(raw) - FIELDS:
        raise ValueError(f'Request fields must be among {sorted(FIELDS)}')
    request = {**DEFAULTS, **raw}
    for name in ('prompt', 'negative_prompt'):
        value = request.get(name)
        if not isinstance(value, str) or len(value) > 10000 or (name == 'prompt' and not value.strip()):
            raise ValueError(f'{name} must be text of at most 10000 characters; prompt cannot be empty')
    bounds = {'width': (256, 1280), 'height': (256, 1280), 'length': (5, 241),
              'fps': (1, 60), 'steps': (1, 60), 'seed': (0, 2**63 - 1)}
    for name, (low, high) in bounds.items():
        value = request[name]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{name} must be an integer from {low} to {high}')
    if request['width'] % 32 or request['height'] % 32:
        raise ValueError('width and height must be multiples of 32')
    if request['width'] * request['height'] > 1280 * 704:
        raise ValueError('This profile allows at most 1280 x 704 pixels per frame')
    if (request['length'] - 1) % 4:
        raise ValueError('length must be 4n+1 frames, for example 49, 81 or 121')
    for name, low, high in (('cfg', 0, 20), ('shift', 0, 20)):
        value = request[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'{name} must be a finite number from {low} to {high}')
    if request.get('image') is not None:
        path = Path(request['image']).expanduser().resolve()
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp') or not path.is_file():
            raise ValueError('image must name an existing PNG, JPEG or WebP file')
        if not 0 < path.stat().st_size <= 32 * 1024 * 1024:
            raise ValueError('image must contain between 1 byte and 32 MiB')
        request['image'] = str(path)
    return request


def build_graph(request, job_id, uploaded_image=None):
    graph = data.read(ROOT / 'workflows' / 'image-to-video-5b.api.yaml')
    graph.pop('_meta', None)
    for node in graph.values():
        node.pop('_meta', None)
    graph['6']['inputs']['text'] = request['prompt']
    graph['7']['inputs']['text'] = request['negative_prompt']
    graph['55']['inputs'].update({k: request[k] for k in ('width', 'height', 'length')})
    graph['3']['inputs'].update({k: request[k] for k in ('seed', 'steps', 'cfg')})
    graph['48']['inputs']['shift'] = request['shift']
    graph['57']['inputs']['fps'] = request['fps']
    graph['58']['inputs'].update(filename_prefix=f'videoGen/{job_id}', format='mp4', codec='h264')
    if uploaded_image is None:
        del graph['56']
        graph['55']['inputs'].pop('start_image', None)
    else:
        graph['56']['inputs']['image'] = uploaded_image
    return graph


def validate_graph(graph, info, *, skip_image_choice=False):
    problems = []
    for key, node in graph.items():
        kind = node['class_type']
        if kind not in info:
            problems.append(f'{key}: missing node class {kind}')
            continue
        spec = info[kind].get('input', {})
        required, optional = spec.get('required', {}), spec.get('optional', {})
        inputs = node['inputs']
        for missing in set(required) - set(inputs):
            problems.append(f'{key}: missing required input {missing}')
        for name, value in inputs.items():
            entry = required.get(name, optional.get(name))
            if entry is None:
                problems.append(f'{key}: unknown input {name}')
                continue
            if skip_image_choice and kind == 'LoadImage' and name == 'image':
                continue
            if isinstance(value, list):
                if len(value) != 2 or value[0] not in graph or type(value[1]) is not int or value[1] < 0:
                    problems.append(f'{key}: invalid link {name}')
            elif isinstance(entry[0], list) and value not in entry[0]:
                problems.append(f'{key}: unavailable choice for {name}: {value}')
    if problems:
        raise ValueError('Workflow preflight failed: ' + '; '.join(problems))


def preflight(client, request):
    stats = client.request('/system_stats')
    devices = stats.get('devices', [])
    if not devices or devices[0].get('type') != 'cuda':
        raise ValueError('This profile requires a running CUDA GPU worker')
    info = client.request('/object_info', timeout=120)
    graph = build_graph(request, 'preflight', 'reference.png' if request.get('image') else None)
    validate_graph(graph, info, skip_image_choice=True)
    return stats


def submit(client, raw, *, jobs_root=DEFAULT_JOBS):
    request = validate_request(raw)
    # Read-only checks before creating a job or uploading its reference.
    stats = preflight(client, request)
    job_id = uuid.uuid4().hex
    job = Path(jobs_root).resolve() / job_id
    job.mkdir(parents=True, exist_ok=False)
    image_info = None
    if request.get('image'):
        original = Path(request['image'])
        retained = job / ('reference' + original.suffix.lower())
        shutil.copyfile(original, retained)
        image_info = {'path': retained.name, 'sha256': hash_file(retained)}
    write_new(job / 'request.yaml', {'schema': 'metaclaw.videogen.request/2', 'job_id': job_id,
                                    'created_at': utc_now(), 'endpoint': client.endpoint,
                                    'request': request, 'reference': image_info, 'machine': stats})
    try:
        uploaded = client.upload(retained, job_id + retained.suffix) if image_info else None
        graph = build_graph(request, job_id, uploaded)
        validate_graph(graph, client.request('/object_info', timeout=120))
        zoo = data.read(ROOT / 'models' / 'zoo.yaml')
        model = next(m for m in zoo['models'] if m['id'] == 'wan2.2-ti2v-5b')
        expected = {k: model[k] for k in ('id', 'repo', 'revision_sha', 'license', 'files')}
        write_new(job / 'workflow.yaml', graph)
        write_new(job / 'provenance.yaml', {'graph_binding_encoding': data.ENCODING, 'graph_sha256': hashlib.sha256(canonical(graph)).hexdigest(),
                                          'expected_model': expected,
                                          'model_identity_note': 'Expected manifest identity. ComfyUI HTTP does not attest loaded file hashes; see the worker deployment record.'})
    except Exception as exc:
        event(job, 'preparation_failed', detail=str(exc))
        raise
    event(job, 'submitting')
    try:
        response = client.request('/prompt', {'prompt': graph, 'client_id': job_id,
                                              'extra_data': {'videogen_job_id': job_id}})
    except Exception as exc:
        if (isinstance(exc, HTTPClientError) and exc.code in (400, 422) and
                isinstance(exc.body, dict) and (exc.body.get('error') or exc.body.get('node_errors'))):
            event(job, 'submission_rejected', response=exc.body)
            raise ClientError(f'ComfyUI rejected submission; record: {job}') from None
        event(job, 'submission_unconfirmed', note='Do not automatically resubmit. Inspect ComfyUI queue/history for extra_data.videogen_job_id.', job_id=job_id)
        raise ClientError(f'Submission was not confirmed; inspect {job} before retrying') from None
    prompt_id = response.get('prompt_id')
    if response.get('node_errors') or response.get('error'):
        event(job, 'submission_rejected', response=response)
        raise ClientError(f'ComfyUI rejected submission; record: {job}')
    if not isinstance(prompt_id, str) or not prompt_id:
        event(job, 'submission_unconfirmed', response=response, note='Malformed acknowledgement; do not automatically resubmit')
        raise ClientError(f'Submission was not confirmed; inspect {job} before retrying')
    write_new(job / 'submission.yaml', {'prompt_id': prompt_id, 'submitted_at': utc_now(),
                                      'endpoint': client.endpoint, 'response': response})
    event(job, 'submitted', prompt_id=prompt_id)
    return job


def load_job(job):
    job = Path(job).resolve()
    request = data.read_retained(job, 'request')
    submission = data.read_retained(job, 'submission')
    request_path = data.path_for(job, 'request')
    if request_path.suffix != data.path_for(job, 'submission').suffix:
        raise ValueError('Mixed original/current job records are not admitted')
    if request_path.suffix == '.yaml' and request.get('schema') != 'metaclaw.videogen.request/2':
        raise ValueError('Current job requires the versioned YAML request contract')
    result_path = data.path_for(job, 'result')
    if (result_path.exists() or result_path.is_symlink()) and result_path.suffix != request_path.suffix:
        raise ValueError('Mixed original/current result records are not admitted')
    return job, request, submission


def status(job, *, client=None):
    job, request, submission = load_job(job)
    if data.path_for(job, 'result').exists():
        return data.read_retained(job, 'result')
    if data.path_for(job, 'request').suffix == '.json':
        return {'state': 'historical', 'read_only': True, 'prompt_id': submission['prompt_id'],
                'note': 'Original incomplete job is inspection-only; no collection or resubmission was started.'}
    client = client or ComfyClient(submission['endpoint'])
    pid = submission['prompt_id']
    history = client.request('/history/' + pid)
    entry = history.get(pid)
    if entry:
        st = entry.get('status', {})
        if st.get('status_str') == 'error':
            return {'state': 'failed', 'prompt_id': pid, 'status': st}
        if st.get('completed') is True and st.get('status_str') == 'success':
            return {'state': 'ready', 'prompt_id': pid, 'history': entry}
    queue = client.request('/queue')
    for key, label in (('queue_running', 'running'), ('queue_pending', 'queued')):
        if any(isinstance(row, list) and len(row) > 1 and row[1] == pid for row in queue.get(key, [])):
            return {'state': label, 'prompt_id': pid}
    return {'state': 'unknown', 'prompt_id': pid,
            'note': 'Not in current history or queue; server restart/deletion may have lost the job. No resubmission performed.'}


def _inspect_video(path):
    ffprobe = shutil.which('ffprobe')
    if ffprobe:
        try:
            result = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                                     '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames,duration',
                                     '-of', 'xml', str(path)], check=True, capture_output=True, text=True, timeout=180)
        except subprocess.SubprocessError as exc:
            raise ValueError(f'Video decoding failed: {exc}') from None
        if len(result.stdout.encode('utf8')) > 1024 * 1024 or '<!DOCTYPE' in result.stdout or '<!ENTITY' in result.stdout:
            raise ValueError('Invalid or oversized FFprobe XML')
        streams = [dict(node.attrib) for node in ET.fromstring(result.stdout).findall('./streams/stream')]
        if not streams:
            raise ValueError('No video stream in generated artifact')
        stream = streams[0]
        numerator, denominator = map(int, stream['avg_frame_rate'].split('/'))
        return {'width': int(stream['width']), 'height': int(stream['height']), 'fps': numerator / denominator,
                'frames': int(stream['nb_read_frames']), 'decoder': 'ffprobe'}
    try:
        import av
    except ImportError:
        raise ValueError('Video verification needs ffprobe on PATH or PyAV (included in the deployed worker environment)') from None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        metadata = {'width': stream.width, 'height': stream.height, 'fps': float(stream.average_rate), 'decoder': 'PyAV'}
        metadata['frames'] = sum(1 for _ in container.decode(stream))
        return metadata


def inspect_video(path):
    try:
        metadata = _inspect_video(path)
        for field in ('width', 'height', 'frames'):
            if type(metadata[field]) is not int or metadata[field] <= 0:
                raise ValueError(f'Missing or invalid decoded {field}')
        if not math.isfinite(metadata['fps']) or metadata['fps'] <= 0:
            raise ValueError('Missing or invalid decoded frame rate')
        return metadata
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f'Video decoding or metadata inspection failed: {exc}') from None


def collect(job, ready, *, client=None):
    job, request, submission = load_job(job)
    if data.path_for(job, 'request').suffix == '.json' or data.path_for(job, 'submission').suffix == '.json':
        raise ValueError('Original jobs are read-only; cannot create fresh collection evidence')
    client = client or ComfyClient(submission['endpoint'])
    if ready.get('state') != 'ready':
        raise ValueError('Only a successful completed ComfyUI job can be collected')
    if ready.get('prompt_id') != submission['prompt_id']:
        raise ValueError('Completed history belongs to a different prompt')
    lock = job / 'collect.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        if data.path_for(job, 'result').exists():
            return data.read_retained(job, 'result')
        outputs = ready['history'].get('outputs', {}).get('58', {})
        files = [item for values in outputs.values() if isinstance(values, list) for item in values
                 if isinstance(item, dict) and str(item.get('filename', '')).endswith('.mp4') and item.get('type') == 'output']
        if len(files) != 1:
            raise ValueError('Expected exactly one MP4 from the workflow SaveVideo node')
        temp = job / 'video.download.mp4'
        temp.unlink(missing_ok=True)  # Only our interrupted collector's staging file.
        identity = client.download(files[0], temp)
        decoded = inspect_video(temp)
        wanted = request['request']
        if any(decoded[k] != wanted[k] for k in ('width', 'height', 'fps')) or decoded['frames'] != wanted['length']:
            raise ValueError(f'Decoded video does not match requested dimensions/frame count/fps: {decoded}')
        video = job / 'video.mp4'
        if video.exists():
            if hash_file(video) != identity['sha256']:
                raise ValueError('A different video already exists in this job; refusing overwrite')
            temp.unlink()
        else:
            temp.rename(video)
        write_new(job / 'history.yaml', ready['history']) if not (job / 'history.yaml').exists() else None
        result = {'schema': 'metaclaw.videogen.result/2', 'state': 'complete', 'job_id': request['job_id'],
                  'prompt_id': submission['prompt_id'], 'completed_at': utc_now(),
                  'output': {'path': 'video.mp4', **identity, **decoded},
                  'evidence': 'GPU process completion and decoded media structure only; visual quality is not assessed.'}
        write_new(job / 'result.yaml', result)
        event(job, 'complete')
        return result
    finally:
        lock.unlink(missing_ok=True)


def wait(job, *, timeout=1800, interval=3, client=None, progress=None):
    if timeout <= 0 or interval <= 0:
        raise ValueError('timeout and interval must be positive')
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        current = status(job, client=client)
        state = current['state']
        if progress and state != last:
            progress(state)
        last = state
        if state == 'ready':
            return collect(job, current, client=client)
        if state in ('complete', 'historical'):
            return current
        if state == 'failed':
            event(Path(job), 'failed', status=current['status'])
            raise ClientError(f'ComfyUI execution failed: {current["status"]}')
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
    event(Path(job), 'wait_timeout', note='The server job was not cancelled. Resume with wait; do not resubmit.')
    raise TimeoutError(f'Wait timed out; resume collection with wait {job}')
