"""Leased paired comparison with copied native evidence and inert raw replay.

The historical journals remain read-only. Fresh stage requests use only the
named raw-copy binary; no real circuit calculation or model inference is allowed.
"""
import json, shutil, sqlite3, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import psutil
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'python'))
from metaclaw_core import yaml_io

driver, worker, fixture, original, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=False)
def save(n, v): (out / n).write_text(json.dumps(v, indent=2, allow_nan=False)+'\n', encoding='utf-8')
traffic, public, calls = [], [], []
process = server = None
class Tags(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        calls.append(self.path)
        assert self.path == '/api/tags'
        raw = b'{"models":[{"name":"gemma4:e4b"}]}'
        self.send_response(200); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def do_POST(self): raise AssertionError('Model inference is not allowed')

def send(v, okay=True):
    process.stdin.write(json.dumps(v)+'\n'); process.stdin.flush()
    line = process.stdout.readline()
    assert line, process.stderr.read()
    r = json.loads(line); traffic.append(dict(request=v, response=r))
    if okay: assert 'ok' in r, r
    return r.get('ok', r)
def call(tail, body=None, okay=True):
    return send(dict(tail=tail, post=body is not None, **({'body':body} if body is not None else {})), okay)
def launch(config):
    global process
    process = subprocess.Popen([str(driver)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
    process.stdin.write(json.dumps(config)+'\n'); process.stdin.flush()
    line = process.stdout.readline(); assert line, process.stderr.read()
    opened = json.loads(line); traffic.append(dict(opened=opened))
    end = time.monotonic()+20
    while time.monotonic() < end:
        v = call('readiness')
        if v['ready']: public.append(v); return opened
        time.sleep(.04)
    raise AssertionError('Readiness deadline')
def wait(id):
    end = time.monotonic()+120
    while time.monotonic() < end:
        v = call('jobs/'+id)
        if v['status'] not in ('queued','running','cancelling'): public.append(v); return v
        time.sleep(.04)
    raise AssertionError('Comparison deadline')
def close():
    global process
    end = time.monotonic()+20
    while time.monotonic() < end:
        r = send(dict(close=True), False)
        if 'error' not in r:
            assert process.wait(10) == 0
            process = None
            assert r['cleanup_verified'], r
            return r
        time.sleep(.03)
    raise AssertionError('Close deadline')

receipt = dict(schema='metaclaw.rust-t1-comparison-service-fixture/1',passed=False,real_ngspice_calls=0,real_model_calls=0,groups=[],failures=[])
try:
    owned = out/'owned'; owned.mkdir()
    source = yaml_io.read_yaml(original/'ado/campaign.yaml')
    shutil.copytree(original/'ado/snapshot/source', owned/'source')
    shutil.copytree(original/'ado/snapshot/models', owned/'models')
    server = ThreadingHTTPServer(('127.0.0.1',0), Tags)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    config = dict(root=str(owned/'service'),source_root=str(owned/'source'),source_files=source['snapshot']['sources'],model_root=str(owned/'models'),model_endpoint='http://127.0.0.1:'+str(server.server_port),default_model='gemma4:e4b',native=dict(worker_executable=str(worker),ngspice_executable=str(fixture),expected_version='ngspice-fixture : inert T1 software only'))
    save('CONFIG.json', config)
    namespace = launch(config)['capabilities']['namespace_id']; close()
    pid = source['pair_id']; pair = owned/'service/p'/pid[-6:]; pair.mkdir()
    campaigns = {}
    # An owned software fixture adopts exact historical journals. Only the
    # explicit executable identity is changed to the inert raw-copy boundary.
    for arm in ['ado','control']:
        shutil.copytree(original/arm, pair/arm, ignore=shutil.ignore_patterns('final-verification.yaml'))
        c = yaml_io.read_yaml(pair/arm/'campaign.yaml')
        c['source_identity']['ngspice_executable'] = str(fixture)
        c['source_identity']['ngspice_version'] = config['native']['expected_version']
        yaml_io.write_yaml(pair/arm/'campaign.yaml', c, overwrite=True); campaigns[arm] = c
        # The copied controller revisions own an embedded immutable campaign.
        # Bind those fixture-only copies to the same inert identity as the
        # copied input; no original database is opened for writing.
        with sqlite3.connect(pair/arm/'ado.sqlite3') as db:
            for table in ['entities','revisions','events']:
                for rowid,raw_document in db.execute(f'SELECT rowid,document FROM {table} WHERE id=?',(c['id'],)).fetchall():
                    d=yaml_io.loads(raw_document,max_bytes=8<<20)
                    if isinstance(d,dict) and isinstance(d.get('campaign'),dict):
                        assert d['campaign']['id']==c['id'];d['campaign']=c
                        db.execute(f'UPDATE {table} SET document=? WHERE rowid=?',(json.dumps(d,allow_nan=False),rowid))
    record = dict(schema='metahz.rfic-circuit-t1-catalog/1',pair_id=pid,created_at=source['created_at'],updated_at=source['created_at'],state='ready',model='gemma4:e4b',arms={a:campaigns[a]['id'] for a in campaigns},campaigns={a:None for a in campaigns},init_run_id='000000000001',comparison_run_id=None,latest_comparison_run_id=None,error=None)
    # Public immutable campaign projections are obtained from the original
    # reader; this fixture never initializes or evaluates either search arm.
    from metaclaw_solvers.rfic_amplifier import circuit_t1_worker as old_worker
    record['campaigns'] = {a:old_worker.campaign_inputs(campaigns[a]) for a in campaigns}
    (owned/'service/catalog'/f'{pid}.json').write_text(json.dumps(record),encoding='utf-8')
    models = pair/'ado/snapshot/models'; (models/'fixture-mode.txt').write_text('verification',encoding='utf-8')
    raw = models/'fixture-raw'; raw.mkdir()
    for group in sorted((original/'compare/verification/comp').iterdir()):
        if not group.is_dir(): continue
        paths = ['fresh/'+group.name+'/a1']+[f'comp/{group.name}/a1/{part}/{child}' for part in ['baseline','s1'] for child in ['direct','active']]
        for relative in paths:
            dest = raw/relative; dest.mkdir(parents=True)
            for p in (original/'compare/verification'/relative).glob('*.raw'): shutil.copyfile(p,dest/p.name)
    assert launch(config)['capabilities']['namespace_id'] == namespace
    request = dict(schema='metahz.rfic-circuit-t1-submit/1',pair_id=pid,operation='compare',client_request_id='d'*32)
    job = call('jobs',request); public.append(job); rid=job['run_id']
    assert call('jobs',request)['run_id'] == rid
    done=wait(rid); assert done['status']=='completed',done
    result=call('jobs/'+rid+'/result'); public.append(result)
    assert result['report']['primary_endpoint']['evaluable']
    assert result['report']['primary_endpoint']['verdict']=='control_better'
    assert done['usage']['charged_native_attempts']==10
    save('COMPLETED.json',result)
    stage=pair/'compare/verification'
    assert yaml_io.read_yaml(pair/'ado/final-verification.yaml')==yaml_io.read_yaml(pair/'control/final-verification.yaml')
    # NumPy admits each exact six-array archive and reconstructs the original
    # complex C-order arrays. This is independent of the archive writer.
    archives=0
    for p in stage.glob('comp/*/a1/*/network-arrays.npz'):
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)=={'frequencies_Hz','direct_S','active_Y_S','composed_S','direct_voltage_basis_rms_V','direct_current_basis_into_rms_A'}
            assert np.array_equal(z['frequencies_Hz'],[58e9,60e9,62e9])
            assert z['active_Y_S'].shape==(3,4,4) and z['direct_S'].shape==(3,2,2)
            assert all(np.isfinite(z[n]).all() for n in z.files)
        archives+=1
    assert archives==4
    receipt['groups'].append('exact immutable paired stage, 2 fresh + 8 qualification, complete arrays and original gated verdict')
    frozen=call('campaigns/'+pid); public.append(frozen)
    assert frozen['comparison_run_id']==rid and frozen['latest_comparison_run_id']==rid
    assert 'error' in call('jobs',dict(schema=request['schema'],pair_id=pid,operation='run',arm='ado'),False)
    assert call('jobs/'+rid+'/result')==result
    close(); assert launch(config)['capabilities']['namespace_id']==namespace
    assert call('jobs',request)['run_id']==rid and call('jobs/'+rid+'/result')==result
    repeat=call('jobs',{**request,'client_request_id':'e'*32}); assert wait(repeat['run_id'])['status']=='completed'
    again=call('jobs/'+repeat['run_id']+'/result'); public.append(again)
    assert again['job']['usage']['charged_native_attempts']==10
    assert again['report']['primary_endpoint']==result['report']['primary_endpoint']
    close_record=call('jobs/'+repeat['run_id']+'/artifacts/close.json')
    assert json.loads(close_record['text'])['native_or_model_dispatched'] is False
    receipt['groups'].append('exact request dedup, freeze after completion, restart and new comparison reopen with zero additional dispatch')
    corrupt=next(stage.glob('fresh/*/a1/outcome.json')); data=corrupt.read_bytes()
    v=json.loads(data); v['S'][0][0][0]['re']+=1; corrupt.write_text(json.dumps(v),encoding='utf-8')
    assert 'error' in call('jobs/'+rid+'/result',okay=False)
    corrupt.write_bytes(data); assert call('jobs/'+rid+'/result')==result
    receipt['groups'].append('corrupt completed raw projection refuses without replacement or dispatch')
    close()
    owners=[]
    for p in stage.rglob('*owner.json'):
        v=json.loads(p.read_bytes());owners.append(v);n=v.get('pid',v.get('native_pid'));assert not n or not psutil.pid_exists(n)
    save('OWNERS.json',owners);save('PUBLIC.json',public)
    assert owned.resolve().parent==out.resolve();shutil.rmtree(owned)
    receipt.update(passed=True,cleanup_verified=True,fixture_removed=True,inert_stage_attempts=10,npz_archives=archives)
except Exception as e:
    receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
finally:
    if process:
        try:receipt['cleanup']=close()
        except Exception as e:receipt['cleanup_error']=str(e)
    if server:server.shutdown();server.server_close()
    save('TRAFFIC.json',traffic);save('MODEL_REQUESTS.json',calls);save('RESULT.json',receipt)
print(json.dumps(receipt));sys.exit(0 if receipt['passed'] else 1)
