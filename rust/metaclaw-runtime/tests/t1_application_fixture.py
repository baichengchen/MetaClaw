"""Actual leased Rust service, inert ngspice and tags-only model server.

No real native circuit or inference is permitted. All protocol traffic and failed
fixtures remain retained. Successful owned trees are removed after process checks.
"""
import copy,json,shutil,subprocess,sys,threading,time,traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
driver,worker,fixture,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
traffic=[];public=[];calls=[];process=None;server=None
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  calls.append(self.path);assert self.path=='/api/tags';body=json.dumps(dict(models=[dict(name='gemma4:e4b')])).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def do_POST(self):raise AssertionError('No model inference authorized')
def send(v,okay=True):
 process.stdin.write(json.dumps(v)+'\n');process.stdin.flush();line=process.stdout.readline();assert line,process.stderr.read();r=json.loads(line);traffic.append(dict(request=v,response=r))
 if okay:assert 'ok'in r,r
 return r.get('ok',r)
def call(tail,body=None,okay=True):return send(dict(tail=tail,post=body is not None,**({'body':body}if body is not None else{})),okay)
def wait_job(id):
 end=time.monotonic()+50
 while time.monotonic()<end:
  j=call('jobs/'+id)
  if j['status']not in ('queued','running','cancelling'):public.append(j);return j
  time.sleep(.04)
 raise AssertionError('Service job deadline')
def launch(config):
 global process
 process=subprocess.Popen([str(driver)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
 process.stdin.write(json.dumps(config)+'\n');process.stdin.flush();line=process.stdout.readline();assert line,process.stderr.read();opened=json.loads(line);traffic.append(dict(open=opened));return opened
def ready():
 end=time.monotonic()+20
 while time.monotonic()<end:
  r=call('readiness')
  if r['ready']:public.append(r);return r
  time.sleep(.05)
 raise AssertionError('Readiness did not complete: '+str(r))
def close():
 global process
 end=time.monotonic()+20
 while time.monotonic()<end:
  r=send(dict(close=True),False)
  if 'error'not in r:
   assert r['cleanup_verified'],r;assert process.wait(10)==0;process=None;return r
  time.sleep(.03)
 raise AssertionError('Close deadline')
receipt=dict(schema='metaclaw.rust-t1-leased-application-fixture/1',passed=False,real_ngspice_calls=0,real_model_calls=0,groups=[],failures=[])
try:
 owned=out/'owned';owned.mkdir();source=pair/'control';original=yaml_io.read_yaml(source/'campaign.yaml')
 shutil.copytree(source/'snapshot/source',owned/'source');shutil.copytree(source/'snapshot/models',owned/'models')
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
 config=dict(root=str(owned/'service'),source_root=str(owned/'source'),source_files=original['snapshot']['sources'],model_root=str(owned/'models'),model_endpoint='http://127.0.0.1:'+str(server.server_port),default_model='gemma4:e4b',native=dict(worker_executable=str(worker),ngspice_executable=str(fixture),expected_version='ngspice-fixture : inert T1 software only'))
 save('CONFIG.json',config);opened=launch(config);ready();namespace=opened['capabilities']['namespace_id']
 create=dict(schema='metahz.rfic-circuit-t1-create/1',model='gemma4:e4b',client_request_id='1'*32)
 created=call('campaigns',create);public.append(created['pair']);public.append(created['job']);pid=created['pair']['pair_id'];init=created['job']['run_id'];wait_job(init)
 public.append(call('jobs/'+init+'/result'));assert call('campaigns',create)['job']['run_id']==init
 assert 'error'in call('campaigns',{**create,'model':'different'},False)
 p=call('campaigns/'+pid);public.append(p);assert p['state']=='ready';assert p['campaigns']['ado']['budget']['native_attempts']==38 and p['campaigns']['control']['budget']['model_requests']==0
 assert 'error'in call('jobs',dict(schema='metahz.rfic-circuit-t1-submit/1',pair_id=pid,operation='compare'),False)
 receipt['groups'].append('immutable independent pair, original public inputs, exact create dedup and conflict refusal')
 base=dict(schema='metahz.rfic-circuit-t1-submit/1',pair_id=pid,operation='status',arm='control',client_request_id='2'*32)
 j=call('jobs',base);wait_job(j['run_id']);before=call('jobs/'+j['run_id']+'/result');public.append(before);assert before['report']['usage']['charged_native_attempts']==0
 arm=owned/'service/p'/pid[-6:]/'control'
 reconcile={**base,'operation':'reconcile','reason':'Inspect unused arm without starting its execution clock','client_request_id':'7'*32}
 rj=call('jobs',reconcile);wait_job(rj['run_id']);public.append(call('jobs/'+rj['run_id']+'/result'));assert not(arm/'arm-start.yaml').exists()
 # Fixture-only raw inputs are outside the declared scientific snapshot roster.
 models=arm/'snapshot/models';(models/'fixture-mode.txt').write_text('controller-cancel',encoding='utf-8');raw=models/'fixture-raw';raw.mkdir()
 for tid in ['t1ctl_b00_t01_a1','t1ctl_p00_t01_a1']:
  dest=raw/tid;dest.mkdir()
  for path in (source/'trials'/tid).glob('*.raw'):shutil.copyfile(path,dest/path.name)
 run={**base,'operation':'run','client_request_id':'3'*32};j=call('jobs',run);rid=j['run_id'];assert call('jobs',run)['run_id']==rid
 end=time.monotonic()+35;marker=arm/'trials/t1ctl_r01_t01_a1/fixture-started.txt'
 while not marker.exists()and time.monotonic()<end:call('jobs/'+rid);time.sleep(.03)
 assert marker.exists(),'Third inert attempt did not positively start'
 public.append(call('jobs/'+rid+'/cancel',{}));j=wait_job(rid);assert j['status']=='paused',j
 record=call('jobs/'+rid+'/result');public.append(record);assert record['report']['usage']['charged_native_attempts']==3
 assert [t['status']for t in record['report']['trials']]==['completed','completed','interrupted']
 assert call('jobs/'+before['job']['run_id']+'/result')==before,'Earlier status changed after new trial commits'
 result_path=owned/'service/jobs'/rid/'result.json';saved_bytes=result_path.read_bytes();saved=json.loads(saved_bytes);changed=copy.deepcopy(saved);changed['report']['trials'][0]['point']['cq_ff']+=.5;result_path.write_text(json.dumps(changed),encoding='utf-8');assert 'error'in call('jobs/'+rid+'/result',okay=False);result_path.write_bytes(saved_bytes)
 receipt['groups'].append('two inert results, positive-start third-attempt cancellation, exact history replay and corrupt report refusal')
 close();opened2=launch(config);assert opened2['capabilities']['namespace_id']==namespace;ready();assert call('jobs',run)['run_id']==rid;assert call('jobs/'+rid+'/result')==record
 assert call('jobs/'+rid+'/input')==run;assert len(call('jobs')['jobs'])==4
 # A different namespace/config must fail before adopting the prior journal.
 probe=subprocess.run([str(driver)],input=json.dumps(config)+'\n',capture_output=True,text=True,timeout=20);assert probe.returncode!=0 and 'Another process owns' in probe.stderr
 close();altered={**config,'default_model':'different'};probe=subprocess.run([str(driver)],input=json.dumps(altered)+'\n',capture_output=True,text=True,timeout=20);assert probe.returncode!=0 and 'namespace identity differs' in probe.stderr
 receipt['groups'].append('exact namespace and request ownership through restart, exclusive lease, changed profile refusal, no redispatch')
 # Crash the actual service process only after the owned inert attempt starts.
 # Reopening must retain uncertainty even though the fixture observes OS exit.
 launch(config);ready();created=call('campaigns',{**create,'client_request_id':'4'*32});pid2=created['pair']['pair_id'];wait_job(created['job']['run_id'])
 arm2=owned/'service/p'/pid2[-6:]/'control';models2=arm2/'snapshot/models';(models2/'fixture-mode.txt').write_text('controller-cancel',encoding='utf-8');shutil.copytree(raw,models2/'fixture-raw')
 request2={**run,'pair_id':pid2,'client_request_id':'5'*32};job2=call('jobs',request2);rid2=job2['run_id'];marker2=arm2/'trials/t1ctl_r01_t01_a1/fixture-started.txt';end=time.monotonic()+35
 while not marker2.exists()and time.monotonic()<end:call('jobs/'+rid2);time.sleep(.03)
 assert marker2.exists(),'Crash fixture did not positively start'
 children=[dict(pid=p.pid,birth=p.create_time())for p in psutil.Process(process.pid).children(recursive=True)];save('CRASH_OWNERS.json',children)
 process.stdin.write(json.dumps(dict(abort=True))+'\n');process.stdin.flush();assert process.wait(10)==37;process=None
 end=time.monotonic()+8
 for o in children:
  while psutil.pid_exists(o['pid'])and time.monotonic()<end:time.sleep(.03)
  assert not psutil.pid_exists(o['pid']),'Owned inert child survived OS Job closure'
 unknown=launch(config);assert unknown['capabilities']['unknown_completion']
 assert call('jobs',request2)['run_id']==rid2 and call('jobs/'+rid2)['status']=='interrupted'
 assert 'error'in call('jobs',{**base,'client_request_id':'6'*32},False)
 close_unknown=send(dict(close=True));assert not close_unknown['cleanup_verified'];save('UNKNOWN_CLOSE.json',close_unknown)
 process.stdin.close();assert process.wait(10)==0;process=None
 save('INTERRUPTED_LEDGER.json',yaml_io.read_yaml(arm2/'campaign.yaml'))
 receipt['groups'].append('actual service exit during a positively started inert attempt, OS child exit, durable unknown ownership, duplicate-only recovery, no new dispatch')
 owners=[]
 for path in (owned/'service').rglob('*owner.json'):
  o=json.loads(path.read_bytes());owners.append(o);pid=o.get('pid',o.get('native_pid'));assert not pid or not psutil.pid_exists(pid)
 for path in (owned/'service').rglob('*close.json'):
  o=json.loads(path.read_bytes())
  if 'active_job_processes'in o:assert o['child_exited']and o['active_job_processes']==0
 save('OWNERS.json',owners);save('PUBLIC.json',public);save('HTTP_MODEL_READS.json',calls)
 assert all(p=='/api/tags'for p in calls)
 assert owned.resolve().parent==out.resolve();shutil.rmtree(owned);receipt.update(passed=True,fixture_removed=True,owned_processes_closed=True)
except Exception as e:
 receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
finally:
 if process is not None and process.poll()is None:
  try:send(dict(close=True),False);process.communicate(timeout=25)
  except Exception as e:receipt['failures'].append('Fixture cleanup: '+str(e));process.kill();process.communicate(timeout=10)
 if server is not None:server.shutdown();server.server_close()
 save('TRAFFIC.json',traffic);save('RESULT.json',receipt)
print(json.dumps(receipt));sys.exit(0 if receipt['passed']else 1)
