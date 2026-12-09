"""Corrective replay of an already completed inert stage; zero new attempts.

The failed fixture's receipts and old jobs remain intact. Only a new service job
and readiness ownership records are added to its retained, owned namespace.
"""
import json, subprocess, sys, threading, time, traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import psutil

driver, previous, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=False)
config=json.loads((previous/'CONFIG.json').read_bytes())
traffic=[]; public=[]; process=None; server=None
receipt=dict(schema='metaclaw.rust-t1-comparison-reopen/1',passed=False,prior_fixture=str(previous),real_ngspice_calls=0,real_model_calls=0,inert_stage_attempts=0,groups=[])
def save(n,v): (out/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
class Tags(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        assert self.path=='/api/tags'
        body=b'{"models":[{"name":"gemma4:e4b"}]}'
        self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_POST(self):raise AssertionError('Inference forbidden')
def send(v,okay=True):
    process.stdin.write(json.dumps(v)+'\n');process.stdin.flush()
    line=process.stdout.readline();assert line,process.stderr.read()
    r=json.loads(line);traffic.append(dict(request=v,response=r))
    if okay:assert 'ok' in r,r
    return r.get('ok',r)
def call(tail,body=None,okay=True):return send(dict(tail=tail,post=body is not None,**({'body':body} if body is not None else {})),okay)
def start():
    global process
    process=subprocess.Popen([str(driver)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    process.stdin.write(json.dumps(config)+'\n');process.stdin.flush()
    opened=json.loads(process.stdout.readline());assert opened['opened'];traffic.append(dict(opened=opened))
    until=time.monotonic()+20
    while time.monotonic()<until:
        ready=call('readiness')
        if ready['ready']:public.append(ready);return opened['capabilities']['namespace_id']
        time.sleep(.04)
    raise AssertionError('Readiness timed out')
def close():
    global process
    r=send({'close_bounded_ms':30000})
    assert r['error'] is None and r['receipt']['cleanup_verified'],r
    r=send({'close':True});assert r['cleanup_verified'];assert process.wait(10)==0;process=None
    return r
def wait(id):
    until=time.monotonic()+120
    while time.monotonic()<until:
        j=call('jobs/'+id)
        if j['status'] not in ('queued','running','cancelling'):public.append(j);return j
        time.sleep(.04)
    raise AssertionError('Saved comparison deadline')
try:
    prior=json.loads((previous/'COMPLETED.json').read_bytes());pair=prior['job']['pair_id'];rid=prior['job']['run_id']
    stage=Path(config['root'])/'p'/pair[-6:]/'compare/verification'
    # Preserve every scientific raw/deck/report/receipt byte across replay.
    baseline={str(p.relative_to(stage)):p.read_bytes() for p in stage.rglob('*') if p.is_file() and 'ledger' not in p.relative_to(stage).parts}
    server=ThreadingHTTPServer(('127.0.0.1',int(config['model_endpoint'].rsplit(':',1)[1])),Tags)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    namespace=start();public.append(call('jobs/'+rid+'/result'));assert public[-1]==prior
    request=dict(schema='metahz.rfic-circuit-t1-submit/1',pair_id=pair,operation='compare',client_request_id='f'*32)
    job=call('jobs',request);public.append(job);assert call('jobs',request)['run_id']==job['run_id']
    done=wait(job['run_id']);assert done['status']=='completed',done
    value=call('jobs/'+job['run_id']+'/result');public.append(value)
    assert value['report']['primary_endpoint']==prior['report']['primary_endpoint']
    assert value['job']['usage']['charged_native_attempts']==10
    artifact=call('jobs/'+job['run_id']+'/artifacts/close.json')
    assert json.loads(artifact['text'])['native_or_model_dispatched'] is False
    record=call('campaigns/'+pair+'/comparison');public.append(record)
    assert record['run_id']==job['run_id'] and record['outcome']=='completed'
    assert call('comparisons/'+pair)==record
    assert set(call('jobs'))=={'jobs'}
    receipt['groups'].append('exact completed paired verdict and original comparison route, duplicate identity, zero extra attempts')
    close();assert start()==namespace
    assert call('jobs',request)['run_id']==job['run_id'];reopened=call('jobs/'+job['run_id']+'/result');assert reopened==value;public.append(reopened)
    corrupt=next(stage.glob('fresh/*/a1/outcome.json'));old=corrupt.read_bytes()
    try:
        v=json.loads(old);v['S'][0][0][0]['re']+=1;corrupt.write_text(json.dumps(v),encoding='utf-8')
        assert 'error' in call('jobs/'+job['run_id']+'/result',okay=False)
    finally:corrupt.write_bytes(old)
    assert call('jobs/'+job['run_id']+'/result')==value
    assert {str(p.relative_to(stage)):p.read_bytes() for p in stage.rglob('*') if p.is_file() and 'ledger' not in p.relative_to(stage).parts}==baseline
    receipt['groups'].append('restart exact reopening, corrupt result refusal, original artifact bytes preserved')
    receipt['cleanup']=close()
    owners=[]
    for p in Path(config['root']).rglob('*owner.json'):
        v=json.loads(p.read_bytes());n=v.get('pid',v.get('native_pid'));assert not n or not psutil.pid_exists(n);owners.append(v)
    save('OWNERS.json',owners);save('PUBLIC.json',public);save('COMPLETED.json',value)
    receipt.update(passed=True,cleanup_verified=True,original_fixture_retained=True,charged_stage_attempts=10)
except Exception as e:
    receipt['error']=str(e);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
finally:
    if process:
        try:receipt['cleanup']=close()
        except Exception as e:receipt['cleanup_error']=str(e)
    if server:server.shutdown();server.server_close()
    save('TRAFFIC.json',traffic);save('RESULT.json',receipt)
print(json.dumps(receipt));sys.exit(0 if receipt['passed'] else 1)
