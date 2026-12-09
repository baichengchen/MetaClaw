"""Actual owned Rust worker boundary, with an inert executable and retained raw data."""
import json,shutil,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io,rfic_circuit_t1_contract as contract
driver,worker,fixture,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
result=dict(schema='metaclaw.rust-t1-owned-process-fixture/1',passed=False,real_ngspice_calls=0,model_calls=0,software_trials=0,groups=[],failures=[])
try:
 source=pair/'control';original=yaml_io.read_yaml(source/'campaign.yaml')
 db=sqlite3.connect((source/'ado.sqlite3').as_uri()+'?mode=ro',uri=True)
 try:trial=yaml_io.loads(db.execute("SELECT document FROM entities WHERE id='t1ctl_b00_t01_a1'").fetchone()[0])
 finally:db.close()
 config=dict(worker_executable=str(worker),ngspice_executable=str(fixture),expected_version='ngspice-fixture : inert T1 software only')
 for index,(mode,cancel,timeout)in enumerate([('normal',False,120),('hang',True,120),('hang',False,1),('oversize',False,120),('descendant',False,120),('corrupt',False,120),('changed_model',False,120),('nonconvergence',False,120)]):
  name=f'{index:02}-{mode}';root=out/name;root.mkdir();models=root/'snapshot/models';shutil.copytree(source/'snapshot/models',models)
  raw=models/'fixture-raw';raw.mkdir();location=source/trial['run_directory']
  for path in location.glob('*.raw'):shutil.copyfile(path,raw/path.name)
  (models/'fixture-mode.txt').write_text(mode,encoding='utf-8')
  identity={**original['source_identity'],'ngspice_version':config['expected_version'],'ngspice_executable':str(fixture)}
  c=contract.new_campaign(arm='control',campaign_id='t1ctl_fixture',pair_id='pair_fixture',created_at='2026-10-13T00:00:00.000Z',source_identity=identity,snapshot=original['snapshot'],native_timeout_seconds=timeout)
  request=dict(root=str(root),config=config,campaign=c,cancel=cancel);save(name+'-REQUEST.json',request)
  p=subprocess.run([str(driver)],input=json.dumps(request).encode(),capture_output=True,timeout=25);(out/(name+'-stdout.txt')).write_bytes(p.stdout);(out/(name+'-stderr.txt')).write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode(errors='replace')
  r=json.loads(p.stdout);save(name+'-RESULT.json',r);result['software_trials']+=1;e=r['execution'];assert r['closed']and e['cleanup_verified'],e
  assert r['usage']['counts']['t1_trial']==1 and not r['usage']['unresolved_execution_ids']
  receipt=e['receipt'];close=receipt['owned_process_close'];assert close['child_exited']and close['active_job_processes']==0
  assert close['resources']['hard_process_memory_limit']and close['resources']['job_memory_limit_bytes']==1<<30
  if mode=='normal':assert e['outcome']['eligible']and not e['error']and receipt['status']=='process_completed'
  else:assert e['outcome']is None and e['error']and receipt['status']=='failed_or_interrupted'
  if cancel:assert e['cancelled']
  if mode in ['oversize','descendant']or cancel:assert close['forced_owned_job_termination']
  run=root/trial['run_directory'];retained={}
  for name2 in ['native-owner.json','worker-owner.json','worker-close.json','native-process.json','native-receipt.yaml']:
   path=run/name2
   if path.exists():retained[name2]=yaml_io.read_yaml(path)
  import psutil
  for owner in [retained.get('native-owner.json',{}),retained.get('worker-owner.json',{})]:
   pid=owner.get('native_pid',owner.get('pid'))
   if pid:assert not psutil.pid_exists(pid),f'owned fixture pid {pid} still present'
  save(name+'-OWNERS.json',retained)
  assert root.resolve().parent==out.resolve();shutil.rmtree(root)
  result['groups'].append(dict(case=name,timeout_seconds=timeout,cleanup_verified=True,fixture_removed=True,charged_attempts=1))
 result['passed']=True
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
