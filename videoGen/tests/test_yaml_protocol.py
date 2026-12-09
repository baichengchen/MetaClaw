"""Minimal owned-format fixtures; no render, service listener, GPU or model IO."""
import asyncio
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from service import data_protocol as data
from service import generation as gen


def test_exact_isolated_codec_and_wire_projection():
    helper = Path(data.__file__).resolve()
    code = """import runpy,sys
data=runpy.run_path(sys.argv[1]);wire=data['wire']
value={'seed':9223372036854775807,'prompt':'fixture'}
raw=wire.encode_payload(value)
assert wire.decode_body(raw,content_type='application/yaml')==value
for raw,media,status in [(b'a: 1\\na: 2\\n','application/yaml',400),(b'{}','application/json',415)]:
 try: wire.decode_body(raw,content_type=media)
 except wire.WireError as exc: assert exc.status==status
 else: raise AssertionError('invalid wire accepted')
print('isolated YAML wire passed')
"""
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(helper)], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'isolated YAML wire passed'


def test_new_job_pair_and_original_are_distinct(tmp_path, monkeypatch):
    source_root = tmp_path/'source'
    (source_root/'models').mkdir(parents=True)
    (source_root/'workflows').mkdir()
    (source_root/'workflows'/'image-to-video-5b.api.yaml').write_bytes((gen.ROOT/'workflows'/'image-to-video-5b.api.yaml').read_bytes())
    data.write_new(source_root/'models'/'zoo.yaml', {'models': [{'id':'wan2.2-ti2v-5b', 'repo':'synthetic', 'revision_sha':'fixture', 'license':'fixture', 'files':[]}]})
    monkeypatch.setattr(gen, 'ROOT', source_root)
    monkeypatch.setattr(gen, 'preflight', lambda *a: {'devices':[]})
    monkeypatch.setattr(gen, 'validate_graph', lambda *a, **k: None)
    calls=[]
    def request(route, payload=None, **kwargs):
        calls.append(route)
        return {'prompt_id':'synthetic-prompt'} if route=='/prompt' else {}
    client=SimpleNamespace(endpoint='http://127.0.0.1:18188', request=request)
    job=gen.submit(client, {'prompt':'synthetic fixture'}, jobs_root=tmp_path/'jobs')
    _, current, submission=gen.load_job(job)
    assert current['schema']=='metaclaw.videogen.request/2'
    assert submission['prompt_id']=='synthetic-prompt' and calls.count('/prompt')==1
    assert not list(job.glob('*.json'))
    assert data.read(job/'provenance.yaml')['graph_binding_encoding']==data.ENCODING
    legacy=tmp_path/'original';legacy.mkdir()
    (legacy/'request.json').write_bytes(b'{"job_id":"original","request":{}}')
    (legacy/'submission.json').write_bytes(b'{"prompt_id":"old","endpoint":"original"}')
    assert gen.status(legacy,client=client)['state']=='historical'
    with pytest.raises(ValueError,match='read-only'):
        gen.collect(legacy,{'state':'ready'},client=client)
    assert calls.count('/prompt')==1 and not list(legacy.glob('*.yaml'))
    (job/'result.json').write_bytes(b'{"state":"complete"}')
    with pytest.raises(ValueError,match='Mixed original/current'):
        gen.load_job(job)


def test_mocked_api_rejects_before_submit_and_returns_yaml(tmp_path,monkeypatch):
    class HTTPError(Exception):
        pass
    class Router:
        def __init__(self): self.routes={}
        def add_get(self,path,handler): self.routes[('GET',path)]=handler
        def add_post(self,path,handler): self.routes[('POST',path)]=handler
    class App:
        def __init__(self,**kwargs): self.middlewares=kwargs['middlewares'];self.router=Router();self.cleanup_ctx=[]
    web=SimpleNamespace(middleware=lambda f:f,Application=App,
                        Response=lambda **kw:SimpleNamespace(**kw),HTTPException=HTTPError)
    monkeypatch.setitem(sys.modules,'aiohttp',SimpleNamespace(web=web))
    module_spec=importlib.util.spec_from_file_location('service._yaml_api_fixture',Path(data.__file__).with_name('api.py'))
    api=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(api)
    calls=[]
    monkeypatch.setattr(api,'ComfyClient',lambda endpoint:object())
    def submit(*a,**kw): calls.append(kw);return tmp_path/('a'*32)
    monkeypatch.setattr(api,'submit',submit)
    app=api.make_app(jobs_root=tmp_path)
    async def scenario():
        async def run(raw,headers):
            async def read():return raw
            request=SimpleNamespace(host='127.0.0.1:8190',path='/jobs',headers=headers,read=read)
            return await app.middlewares[0](request,app.router.routes[('POST','/jobs')])
        base={'Content-Type':'application/yaml','Accept':'application/yaml'}
        for raw,headers,status in [(b'{}',dict(base,**{'Accept':'application/json'}),406),
                                    (b'{}',dict(base,**{'Content-Type':'application/json'}),415),
                                    (b'prompt: first\nprompt: second\n',base,400),
                                    (b'{}',dict(base,Origin='https://other.invalid'),403)]:
            result=await run(raw,headers)
            assert result.status==status and not calls
        result=await run(b'prompt: fixture\n',base)
        assert result.status==202 and len(calls)==1
        assert result.headers['Content-Type']=='application/yaml; charset=utf-8'
        assert data.yaml.loads(result.body)['job_id']=='a'*32
        job = tmp_path / ('b' * 32)
        job.mkdir()
        data.write_new(job / 'submission.yaml', {'prompt_id': 'fixture'})
        (job / 'result.yaml').write_text('invalid: current', encoding='utf8')
        (job / 'result.json').write_text('{"state":"complete"}', encoding='utf8')
        request = SimpleNamespace(host='127.0.0.1:8190', path=f'/jobs/{job.name}/video',
                                  headers={}, match_info={'job_id': job.name})
        rejected = await app.middlewares[0](request, app.router.routes[('GET', '/jobs/{job_id}/video')])
        assert rejected.status == 400
    asyncio.run(scenario())


def test_ffprobe_xml_shape_without_running_decoder(tmp_path,monkeypatch):
    monkeypatch.setattr(gen.shutil,'which',lambda name:'synthetic-ffprobe')
    def run(argv,**kwargs):
        assert argv[argv.index('-of')+1]=='xml'
        return SimpleNamespace(stdout='<ffprobe><streams><stream width="832" height="480" avg_frame_rate="24/1" nb_read_frames="81"/></streams></ffprobe>')
    monkeypatch.setattr(gen.subprocess,'run',run)
    assert gen.inspect_video(tmp_path/'synthetic.mp4')=={'width':832,'height':480,'fps':24.0,'frames':81,'decoder':'ffprobe'}
