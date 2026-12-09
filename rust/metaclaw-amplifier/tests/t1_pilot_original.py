"""Original pilot reports from retained journals; native callback forbidden."""
import copy,json,shutil,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_solvers.rfic_amplifier import circuit_t1_ado as ado,circuit_t1 as t1,circuit_t1_worker as worker
driver,source,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def compare(a,b,p=''):
 if isinstance(a,dict):
  assert isinstance(b,dict)and a.keys()==b.keys(),p+': keys differ'
  for k in a:compare(a[k],b[k],p+'/'+k)
 elif isinstance(a,list):
  assert isinstance(b,list)and len(a)==len(b),p+': lengths differ'
  for i,(x,y)in enumerate(zip(a,b)):compare(x,y,p+'/'+str(i))
 elif isinstance(a,float)and p.endswith(('complete_S_relative_change','complete_S_relative_difference')):assert abs(a-b)<=1e-15,p+': independent norm reduction differs'
 else:assert a==b,p+': '+str(a)[:120]+' != '+str(b)[:120]
def forbidden(*a,**kw):raise AssertionError('Native callback forbidden in retained pilot oracle')
t1.evaluate_point=forbidden
result=dict(schema='metaclaw.rust-t1-pilot-original/1',passed=False,cases=0,real_native_calls=0,real_model_calls=0,failures=[])
try:
 plan=yaml_io.read_yaml(source/'smoke-plan.yaml');reference=yaml_io.read_yaml(source/'snapshot/source'/t1.SMOKE_REFERENCE)
 requests=[dict(op='pilot_plan',plan=plan),dict(op='pilot_reference',reference=reference)];expected=[True,True]
 for count in range(4):
  root=out/('owned-'+str(count));root.mkdir();shutil.copy2(source/'ado.sqlite3',root/'ado.sqlite3');shutil.copy2(source/'smoke-plan.yaml',root/'smoke-plan.yaml');shutil.copytree(source/'snapshot',root/'snapshot')
  db=sqlite3.connect(root/'ado.sqlite3')
  try:
   trials=[yaml_io.loads(s)for (s,)in db.execute("SELECT document FROM entities WHERE kind='rfic_t1_trial' ORDER BY id")]
   keep=[t['id']for t in trials[:count]]
   for t in trials[count:]:db.execute('DELETE FROM entities WHERE id=?',(t['id'],))
   remove=[i for i,s in db.execute('SELECT id,document FROM campaign_executions')if yaml_io.loads(s)['case']not in keep]
   for i in remove:db.execute('DELETE FROM campaign_executions WHERE id=?',(i,))
   db.commit()
  finally:db.close()
  original=ado.smoke(root,repo_root=source/'snapshot/source',model_root=source/'snapshot/models',cancel_check=lambda:True)
  usage=CampaignLedger(root).snapshot();request=dict(op='pilot_report',plan=plan,trials=trials[:count],usage=usage,reference=reference,stopped=original['stopped'],at=original['recorded_at']);requests.append(request);expected.append(original)
  requests.append(dict(op='pilot_outcome',document=original));expected.append(list(worker.pilot_outcome(original)))
  pair_id='t1pair_20261013t000000000_abcd01';requests.append(dict(op='pilot_public',document=original,trials=trials[:count],usage=usage,pair_id=pair_id));expected.append(worker.smoke_report(original,root,pair_id))
  shutil.rmtree(root)
 save('REQUEST.json',requests);save('ORIGINAL.json',expected)
 p=subprocess.run([str(driver)],input=json.dumps(requests).encode(),capture_output=True,timeout=30);assert p.returncode==0,p.stderr.decode(errors='replace');actual=json.loads(p.stdout);save('RUST.json',actual)
 for i,(a,b)in enumerate(zip(actual,expected)):assert 'ok'in a,str(a);compare(b,a['ok'],str(i));result['cases']+=1
 result['passed']=True
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
