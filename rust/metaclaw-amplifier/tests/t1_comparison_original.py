"""Original paired endpoint/public projection oracle; no native or model work.

Original readers initialize SQLite, so they only receive owned metadata copies.
The original retained raw tree and database are never writable in this test.
"""
import copy,json,shutil,subprocess,sys,traceback
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import circuit_t1 as t1,circuit_t1_ado as old,circuit_t1_worker as worker
driver,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def forbidden(*a,**kw):raise AssertionError('Native/model dispatch forbidden')
t1.evaluate_point=forbidden
requests=[];expected=[];names=[];norm_errors={}
def add(name,op,value):names.append(name);requests.append(op);expected.append(dict(ok=value))
def same(a,b,p=''):
 if isinstance(a,dict):
  assert isinstance(b,dict)and a.keys()==b.keys(),p+': keys'
  for k in a:same(a[k],b[k],p+'/'+k)
 elif isinstance(a,list):
  assert isinstance(b,list)and len(a)==len(b),p+': length'
  for i,(x,y)in enumerate(zip(a,b)):same(x,y,p+'/'+str(i))
 elif isinstance(a,float)and p.endswith('/relative_S_difference'):
  d=abs(a-b);assert d<=1e-15,(p,a,b);norm_errors[p]=d
 else:assert a==b,(p,a,b)
receipt=dict(schema='metaclaw.rust-t1-comparison-original/1',passed=False,cases=0,refusals=0,real_native_calls=0,real_model_calls=0,failures=[])
try:
 owned=out/'owned';owned.mkdir();base={};public={}
 for arm in ['ado','control']:
  r=owned/arm;r.mkdir()
  for n in ['ado.sqlite3','campaign.yaml','arm-start.yaml']:
   if(pair/arm/n).exists():shutil.copyfile(pair/arm/n,r/n)
  # No raw arrays or solver processes are needed to project recorded outcomes.
  view=old._arm_view(r);usage=view['ledger'].snapshot()
  base[arm]=dict(root=str(r.resolve()),campaign=view['campaign'],state=view['state'],trials=list(view['trials'].values()),usage=usage,terminal=None,deadline=False,cancel=False,start=view['start'],live_owners=False)
  add(arm+'_status',dict(op='arm_status',view=base[arm]),view['status'])
  public[arm]=worker.arm_report(r)
 final=yaml_io.read_yaml(pair/'compare/comparison.yaml')['final_verification']
 for name in ['not_run','completed','snapshots_refused','order_refused','protocol_refused','replay_refused']:
  v=copy.deepcopy(base);v.update(snapshot_differences=[],cross_arm_leakage=[],final_verification=copy.deepcopy(final)if name=='completed'else dict(status='not_run',ledger=None,checks=[]),created_at='2026-10-13T23:48:00.000Z')
  if name=='snapshots_refused':v['snapshot_differences']=['sources:'+v['ado']['campaign']['snapshot']['sources'][0]]
  if name=='order_refused':v['ado']['start']['started_at']='2020-01-01T00:00:00.000Z'
  if name=='protocol_refused':v['ado']['campaign']['source_identity']['ngspice_version']='ngspice-fixture-other';v['ado']['state']['campaign']=copy.deepcopy(v['ado']['campaign'])
  if name=='replay_refused':v['ado']['state']['verification']['passed']=False
  def arm_view(root):
   arm=Path(root).name;x=v[arm]
   s=copy.deepcopy(expected[0 if arm=='ado'else 1]['ok'])
   return dict(root=Path(x['root']),campaign=x['campaign'],state=x['state'],trials={t['id']:t for t in x['trials']},executions=x['usage']['executions'],status=s,start=x['start'])
  with patch.object(old,'_arm_view',arm_view),patch.object(t1,'compare_snapshot_trees',lambda *a:v['snapshot_differences']),patch.object(old,'timestamp',lambda:v['created_at']),patch.object(old,'_native_verification',lambda *a,**kw:copy.deepcopy(final)):
   document=old.compare(owned/'ado',owned/'control',owned/('reports-'+name),native_verification=name!='not_run')
  v['final_verification']=document['final_verification']
  add(name,dict(op='compare',input=v),document)
  with patch.object(worker,'arm_report',lambda r:public[Path(r).name]):
   projected=worker.comparison_report(document,owned/'ado',owned/'control')
  add(name+'_public',dict(op='public_report',document=document,ado=public['ado'],control=public['control']),projected)
 # Admission refusals protect owners, state binding and the fixed attempt roster.
 for mutate in ['same_root','foreign_trial','changed_state_campaign','forged_final','duplicate_trial']:
  v=copy.deepcopy(base);v.update(snapshot_differences=[],cross_arm_leakage=[],final_verification=dict(status='not_run',ledger=None,checks=[]),created_at='2026-10-13T23:48:00.000Z')
  if mutate=='same_root':v['control']['root']=v['ado']['root']
  elif mutate=='foreign_trial':v['ado']['trials'][0]=v['control']['trials'][0]
  elif mutate=='changed_state_campaign':v['ado']['state']['campaign']['source_identity']['ngspice_version']='ngspice-forged'
  elif mutate=='forged_final':v['final_verification']=dict(status='completed',ledger=None,checks=[])
  elif mutate=='duplicate_trial':v['ado']['trials'].append(v['ado']['trials'][0])
  names.append(mutate);requests.append(dict(op='compare',input=v));expected.append(dict(error=True))
 save('REQUEST.json',requests);save('ORIGINAL.json',expected);save('CASE_NAMES.json',names)
 p=subprocess.run([str(driver)],input=json.dumps(requests,allow_nan=False).encode(),capture_output=True,timeout=60);(out/'stderr.txt').write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode(errors='replace')
 actual=json.loads(p.stdout);save('RUST.json',actual);assert len(actual)==len(expected)
 for i,(a,b)in enumerate(zip(expected,actual)):
  if 'error'in a:assert 'error'in b,(i,b);receipt['refusals']+=1
  else:assert 'ok'in b,(i,b);same(a['ok'],b['ok'],names[i]);receipt['cases']+=1
 assert owned.resolve().parent==out.resolve();shutil.rmtree(owned)
 receipt.update(passed=True,norm_differences=norm_errors,fixture_removed=True)
except Exception as e:receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',receipt);print(json.dumps(receipt));sys.exit(0 if receipt['passed']else 1)
