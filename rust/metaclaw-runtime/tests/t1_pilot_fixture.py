"""Actual leased T1 pilot controller with inert process output only.

Each process copies retained raw files; no ngspice calculation or inference is
allowed. Exact owned fixture trees are removed only after child-exit checks.
"""
import copy,json,shutil,subprocess,sys,threading,time,traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import circuit_t1_worker as original
driver,worker,fixture,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
traffic=[];public=[];process=None;server=None;reads=[];counter=0
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  reads.append(self.path);assert self.path=='/api/tags';raw=json.dumps(dict(models=[dict(name='gemma4:e4b')])).encode();self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
 def do_POST(self):raise AssertionError('Model inference forbidden')
def send(v,okay=True):
 process.stdin.write(json.dumps(v)+'\n');process.stdin.flush();line=process.stdout.readline();assert line,process.stderr.read();r=json.loads(line);traffic.append(dict(request=v,response=r))
 if okay:assert 'ok'in r,r
 return r.get('ok',r)
def call(tail,body=None,okay=True):return send(dict(tail=tail,post=body is not None,**({'body':body}if body is not None else{})),okay)
def request_id():
 global counter
 counter+=1;return format(counter,'032x')
def wait(id):
 end=time.monotonic()+45
 while time.monotonic()<end:
  j=call('jobs/'+id)
  if j['status']not in ('queued','running','cancelling'):public.append(j);return j
  time.sleep(.03)
 raise AssertionError('Pilot job did not close')
def launch():
 global process
 process=subprocess.Popen([str(driver)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8');process.stdin.write(json.dumps(config)+'\n');process.stdin.flush();line=process.stdout.readline();assert line,process.stderr.read();opened=json.loads(line)
 end=time.monotonic()+20
 while time.monotonic()<end:
  r=call('readiness')
  if r['ready']:public.append(r);return opened
  time.sleep(.03)
 raise AssertionError('Readiness deadline')
def close():
 global process
 end=time.monotonic()+20
 while time.monotonic()<end:
  r=send(dict(close=True),False)
  if 'error'not in r:assert r['cleanup_verified'];assert process.wait(10)==0;process=None;return r
  time.sleep(.03)
 raise AssertionError('Close deadline')
def prepare(mode):
 c=call('campaigns',dict(schema='metahz.rfic-circuit-t1-create/1',model='gemma4:e4b',client_request_id=request_id()));public.extend([c['pair'],c['job']]);assert wait(c['job']['run_id'])['status']=='completed';pid=c['pair']['pair_id'];send(dict(prepare_pilot=pid));root=owned/'service/p'/pid[-6:]/'smoke';models=root/'snapshot/models';(models/'fixture-mode.txt').write_text(mode,encoding='utf-8');raw=models/'fixture-raw';raw.mkdir()
 for name in ['s01','s02','s03']:
  tid='t1smk_'+name+'_t01_a1';dest=raw/tid;dest.mkdir()
  for path in (pair/'smoke/trials'/tid).glob('*.raw'):shutil.copyfile(path,dest/path.name)
 return pid,root
def submit(pid):
 body=dict(schema='metahz.rfic-circuit-t1-submit/1',pair_id=pid,operation='smoke',client_request_id=request_id());job=call('jobs',body);return body,job
receipt=dict(schema='metaclaw.rust-t1-pilot-process-fixture/1',passed=False,real_ngspice_calls=0,real_model_calls=0,groups=[],failures=[])
try:
 owned=out/'owned';owned.mkdir();campaign=yaml_io.read_yaml(pair/'control/campaign.yaml');shutil.copytree(pair/'control/snapshot/source',owned/'source');shutil.copytree(pair/'control/snapshot/models',owned/'models')
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
 config=dict(root=str(owned/'service'),source_root=str(owned/'source'),source_files=campaign['snapshot']['sources'],model_root=str(owned/'models'),model_endpoint='http://127.0.0.1:'+str(server.server_port),default_model='gemma4:e4b',native=dict(worker_executable=str(worker),ngspice_executable=str(fixture),expected_version='ngspice-fixture : inert T1 software only'));save('CONFIG.json',config);opened=launch()
 pid,root=prepare('pilot');marker=root/'cancel.requested';marker.write_text('Explicit software fixture uncharged pause',encoding='utf-8');body,job=submit(pid);assert wait(job['run_id'])['status']=='paused';paused=call('jobs/'+job['run_id']+'/result');public.append(paused);assert paused['report']['trials']==[] and paused['job']['usage']['charged_native_attempts']==0;marker.unlink()
 body,job=submit(pid);assert call('jobs',body)['run_id']==job['run_id'];done=wait(job['run_id']);assert done['status']=='completed',done;record=call('jobs/'+job['run_id']+'/result');public.append(record);assert record['report']['status']=='passed'and done['usage']['charged_native_attempts']==3
 # Compare the actual original public projection against this exact Rust journal.
 document=yaml_io.read_yaml(root/'smoke-report.yaml');before=list(root.glob('trials/*/worker-owner.json'));original_report=original.smoke_report(document,root,pid);assert original_report==record['report'];save('ORIGINAL_PUBLIC.json',original_report)
 assert call('jobs/'+paused['job']['run_id']+'/result')==paused,'Historical uncharged pause changed after completion'
 replay_body,replay=submit(pid);assert wait(replay['run_id'])['status']=='completed';reopened=call('jobs/'+replay['run_id']+'/result');public.append(reopened);assert reopened['report']==record['report'];assert list(root.glob('trials/*/worker-owner.json'))==before
 corrupt=owned/'service/jobs'/job['run_id']/'result.json';raw=corrupt.read_bytes();value=json.loads(raw);value['report']['trials'][0]['point']['cq_ff']+=.5;corrupt.write_text(json.dumps(value),encoding='utf-8');assert 'error'in call('jobs/'+job['run_id']+'/result',okay=False);corrupt.write_bytes(raw)
 close();assert launch()['capabilities']['namespace_id']==opened['capabilities']['namespace_id'];assert call('jobs',body)['run_id']==job['run_id'];assert call('jobs/'+job['run_id']+'/result')==record
 receipt['groups'].append('uncharged pause resumes, exactly three inert attempts, original report acceptance, completed reopen and restart dispatch zero, corrupt result refused')
 pid2,root2=prepare('pilot-cancel');body2,job2=submit(pid2);positive=root2/'trials/t1smk_s03_t01_a1/fixture-started.txt';end=time.monotonic()+35
 while not positive.exists()and time.monotonic()<end:call('jobs/'+job2['run_id']);time.sleep(.03)
 assert positive.exists(),'Third pilot did not positively start';call('jobs/'+job2['run_id']+'/cancel',{});blocked=wait(job2['run_id']);assert blocked['status']=='blocked',blocked;blocked_record=call('jobs/'+job2['run_id']+'/result');public.append(blocked_record);assert blocked_record['report']['status']=='blocked'and blocked['usage']['charged_native_attempts']==3
 assert not(root2/'smoke-report.yaml').exists();evidence=json.loads((owned/'service/jobs'/job2['run_id']/'report-source.json').read_bytes());assert evidence['document']['stopped']is None and not evidence['document']['passed'];assert original.smoke_report(evidence['document'],root2,pid2)==blocked_record['report']
 blocked_before=list(root2.glob('trials/*/worker-owner.json'));_,again=submit(pid2);assert wait(again['run_id'])['status']=='blocked';again_record=call('jobs/'+again['run_id']+'/result');public.append(again_record);assert len(again_record['report']['trials'])==3 and list(root2.glob('trials/*/worker-owner.json'))==blocked_before
 receipt['groups'].append('positive-start charged third-attempt cancellation closes owned job, remains permanently blocked with no retry and no evaluated pilot claims')
 # No stage work can change either arm ledger or start its clock.
 for pair_id in [pid,pid2]:
  for arm in ['control','ado']:
   r=owned/'service/p'/pair_id[-6:]/arm;assert not(r/'arm-start.yaml').exists()
   import sqlite3
   db=sqlite3.connect((r/'ado.sqlite3').as_uri()+'?mode=ro',uri=True)
   try:assert db.execute('SELECT count(*) FROM campaign_executions').fetchone()[0]==0
   finally:db.close()
 close();owners=[]
 for p in (owned/'service').rglob('*owner.json'):
  o=json.loads(p.read_bytes());owners.append(o);pid=o.get('pid',o.get('native_pid'));assert not pid or not psutil.pid_exists(pid)
 for p in (owned/'service').rglob('*close.json'):
  o=json.loads(p.read_bytes())
  if 'active_job_processes'in o:assert o['child_exited']and o['active_job_processes']==0
 save('OWNERS.json',owners);save('PUBLIC.json',public);save('MODEL_READS.json',reads);save('BLOCKED_SOURCE.json',evidence)
 assert owned.resolve().parent==out.resolve();shutil.rmtree(owned);receipt.update(passed=True,fixture_removed=True,owned_processes_closed=True,inert_attempts=6)
except Exception as e:receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
finally:
 if process is not None and process.poll()is None:
  try:send(dict(close=True),False);process.communicate(timeout=25)
  except Exception as e:receipt['failures'].append('Fixture cleanup: '+str(e));process.kill();process.communicate(timeout=10)
 if server is not None:server.shutdown();server.server_close()
 save('TRAFFIC.json',traffic);save('RESULT.json',receipt)
print(json.dumps(receipt));sys.exit(0 if receipt['passed']else 1)
