"""Two actual inert worker results, positive-start cancellation, no circuit solver."""
import json,shutil,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io,rfic_circuit_t1_contract as contract
driver,worker,fixture,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
receipt=dict(schema='metaclaw.rust-t1-controller-owned-fixture/1',passed=False,real_ngspice_calls=0,model_calls=0,failures=[])
try:
 source=pair/'control';original=yaml_io.read_yaml(source/'campaign.yaml');root=out/'owned';root.mkdir();shutil.copytree(source/'snapshot',root/'snapshot')
 raw=root/'snapshot/models/fixture-raw';raw.mkdir();(root/'snapshot/models/fixture-mode.txt').write_text('controller-cancel',encoding='utf-8')
 for tid in ['t1ctl_b00_t01_a1','t1ctl_p00_t01_a1']:
  dest=raw/tid;dest.mkdir()
  for p in (source/'trials'/tid).glob('*.raw'):shutil.copyfile(p,dest/p.name)
 config=dict(worker_executable=str(worker),ngspice_executable=str(fixture),expected_version='ngspice-fixture : inert T1 software only')
 identity={**original['source_identity'],'ngspice_version':config['expected_version'],'ngspice_executable':str(fixture)}
 c=contract.new_campaign(arm='control',campaign_id='t1ctl_fixture',pair_id='pair_fixture',created_at='2026-10-13T00:00:00.000Z',source_identity=identity,snapshot=original['snapshot'])
 (root/'campaign.yaml').write_text(json.dumps(c),encoding='utf-8');request=dict(root=str(root),config=config,campaign=c);save('REQUEST.json',request)
 p=subprocess.run([str(driver)],input=json.dumps(request).encode(),capture_output=True,timeout=70);(out/'stdout.txt').write_bytes(p.stdout);(out/'stderr.txt').write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode(errors='replace')
 r=json.loads(p.stdout);save('RUST.json',r);assert r['closed'] and r['close']['cleanup_verified'] and r['reopen_close']['cleanup_verified']
 assert r['state']['status']=='failed' and r['state']['pending']['kind']=='evaluation' and r['reopen']['Ok']['status']=='interrupted',r['result']
 assert r['state']['geometry_causality']['passed'] and len(r['state']['evaluations'])==2
 assert r['usage']['counts']['t1_trial']==3 and not r['usage']['unresolved_execution_ids']
 assert [e['status']for e in r['usage']['executions']]==['process_completed','process_completed','failed_or_interrupted']
 owners=[]
 import psutil
 for d in list((root/'trials').iterdir())+list((root/'readiness').iterdir()):
  for p in d.glob('*owner.json'):
   o=json.loads(p.read_text());owners.append(o);pid=o.get('pid',o.get('native_pid'));assert not pid or not psutil.pid_exists(pid)
  for p in d.glob('*close.json'):
   close=json.loads(p.read_text());assert close['child_exited']and close['active_job_processes']==0
   assert close['resources']['job_memory_limit_bytes']==1<<30
 save('OWNERS.json',owners)
 db=sqlite3.connect((root/'ado.sqlite3').as_uri()+'?mode=ro',uri=True)
 try:trials=[yaml_io.loads(x[0])for x in db.execute("SELECT document FROM entities WHERE kind='rfic_t1_trial'")]
 finally:db.close()
 save('TRIALS.json',trials);assert sorted(t['status']for t in trials)==['completed','completed','interrupted']
 assert root.resolve().parent==out.resolve();shutil.rmtree(root)
 receipt.update(passed=True,completed_inert_results=2,positive_start_cancelled_inert_attempts=1,charged_attempts=3,causality_gate=True,owned_processes_closed=True,reopen_dispatches=0,fixture_removed=True)
except Exception as e:receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',receipt);print(json.dumps(receipt));sys.exit(0 if receipt['passed']else 1)
