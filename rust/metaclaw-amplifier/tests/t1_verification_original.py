"""Original final-check and complete study projections; read-only, no dispatch."""
import copy,json,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import circuit_t1 as t1,circuit_t1_ado as ado
driver,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def documents(path,query):
 db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
 try:return [yaml_io.loads(s) for (s,) in db.execute(query)]
 finally:db.close()
def forbidden(*args,**kw):raise AssertionError('Native dispatch forbidden in original read-only oracle')
t1.evaluate_point=forbidden
class Guard:
 before_launch=staticmethod(forbidden)
class Ledger:
 def snapshot(self):return dict(executions=executions)
requests=[];expected=[];names=[];errors={}
def add(name,request,value):names.append(name);requests.append(request);expected.append(dict(ok=value))
def check(a,b,path=''):
 if isinstance(a,dict):
  assert isinstance(b,dict)and a.keys()==b.keys(),path+': keys'
  for k in a:check(a[k],b[k],path+'/'+k)
 elif isinstance(a,list):
  assert isinstance(b,list)and len(a)==len(b),path+': length'
  for i,(x,y)in enumerate(zip(a,b)):check(x,y,path+'/'+str(i))
 elif isinstance(a,float)and '/relative_S_difference/'in path:
  delta=abs(a-b);assert delta<=1e-15,(path,a,b);errors[path]=delta
 else:assert a==b,(path,a,b)
receipt=dict(schema='metaclaw.rust-t1-final-verification-original/1',passed=False,cases=0,refusals=0,real_native_calls=0,real_model_calls=0,failures=[])
try:
 root=pair/'compare/verification';executions=documents(root/'ledger/ado.sqlite3','SELECT document FROM campaign_executions ORDER BY rowid');comparison=yaml_io.read_yaml(pair/'compare/comparison.yaml');groups={};members=[];baselines=[]
 for arm in ['ado','control']:
  trials=documents(pair/arm/'ado.sqlite3',"SELECT document FROM entities WHERE kind='rfic_t1_trial'");best=comparison['diagnostics'][arm]['best_trial_id'];trial=next(t for t in trials if t['id']==best);member=dict(arm=arm,trial=trial);members.append(member);groups.setdefault(trial['point_key'],[]).append(member)
  baselines.append(dict(arm=arm,trial=next(t for t in trials if t['candidate_id'].endswith('_b00'))))
 add('groups',dict(op='verification_groups',members=members),[dict(point_key=k,members=v)for k,v in sorted(groups.items())])
 for key,group in sorted(groups.items()):
  trial=group[0]['trial'];label=ado.point_label(trial['indices']);old=ado._fresh_check(root,Ledger(),comparison['final_verification']['binding']['verify_campaign_id'],[(m['arm'],m['trial'])for m in group],pair/'ado/snapshot/models',Guard());assert old['passed'],old
  execution=next(e for e in executions if e['id']==old['execution_id']);outcome=t1.replay_outcome(dict(run_directory='fresh/'+label+'/a1',indices=trial['indices']),root,ado.contract.TARGETS,pair/'ado/snapshot/models')
  add('fresh',dict(op='verification_fresh',members=group,outcome=outcome,receipt=execution,snapshot=str(pair/'ado/snapshot')),old)
  sr=root/'comp'/label/'a1';plan=yaml_io.read_yaml(sr/'study-plan.yaml');report=yaml_io.read_yaml(sr/'study-report.yaml');add('plan',dict(op='study_plan',proposal=plan['proposal'],campaign_id=plan['campaign_id'],created_at=plan['created_at']),plan);add('complete',dict(op='study_complete',plan=plan,cases=report['cases']),report)
  bad=copy.deepcopy(requests[-1]);bad['cases'][1]['composition']['passed']=False;requests.append(bad);expected.append(dict(error=True));names.append('failed_composition')
 # Same point across both arms is a single verification group, in original arm order.
 add('shared_group',dict(op='verification_groups',members=list(reversed(baselines))),[dict(point_key=baselines[0]['trial']['point_key'],members=baselines)])
 add('single_group',dict(op='verification_groups',members=[members[0]]),[dict(point_key=members[0]['trial']['point_key'],members=[members[0]])])
 for bad in [members+members[:1],[members[0],members[0]]]:requests.append(dict(op='verification_groups',members=bad));expected.append(dict(error=True));names.append('duplicate_arm')
 save('REQUEST.json',requests);save('ORIGINAL.json',expected);save('CASE_NAMES.json',names)
 p=subprocess.run([str(driver)],input=json.dumps(requests).encode(),capture_output=True,timeout=45);(out/'stderr.txt').write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode(errors='replace');actual=json.loads(p.stdout);save('RUST.json',actual);assert len(actual)==len(expected)
 for i,(a,b)in enumerate(zip(expected,actual)):
  if 'error'in a:assert 'error'in b,(i,b);receipt['refusals']+=1
  else:assert 'ok'in b,(i,b);check(a['ok'],b['ok'],names[i]);receipt['cases']+=1
 receipt.update(passed=True,norm_differences=errors)
except Exception as e:receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',receipt);print(json.dumps(receipt));sys.exit(0 if receipt['passed']else 1)
