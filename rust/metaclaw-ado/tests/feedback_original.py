"""Original outer controller using actual retained records through inert callbacks."""
import copy,json,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.ado import feedback
from metaclaw_core import yaml_io
AT='2026-10-13T00:00:00.000Z';feedback.timestamp=lambda:AT
driver,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
class Store:
 def __init__(self):self.state=None;self.history=[]
 def get(self,_):
  if self.state is None:raise KeyError()
  return copy.deepcopy(self.state)
 def save(self,kind,v,revision,operation):
  assert revision==(self.state or {}).get('revision');v=copy.deepcopy(v);v.update(revision=(revision or 0)+1,updated_at=AT);self.state=copy.deepcopy(v);self.history.append(dict(operation=operation,state=copy.deepcopy(v)));return v
class Domain:
 maximum_proposal_attempts=3;feedback_failure_statuses={'no_eligible_trial'}
 def __init__(self,reference,mode):self.reference=reference;self.mode=mode;self.calls=[];self.proposals=0;self.compiles=0
 def readiness(self):self.calls.append(dict(kind='readiness'));return dict(ready=self.mode!='blocked',blockers=['Software fixture unavailable'])
 def baseline(self):return copy.deepcopy(self.reference['candidates'][0])
 def deliberate_perturbation(self,_):return copy.deepcopy(self.reference['candidates'][1])
 def propose(self,parent,history,round_index,repair):
  self.calls.append(dict(kind='propose',parent=parent['id'],feedback=[e['id']for e in history],round_index=round_index,repair=repair));self.proposals+=1;p=self.reference['rounds'][round_index]['proposals'][0];return copy.deepcopy(p['proposal']),copy.deepcopy(p['receipt'])
 def compile(self,parent,proposal):
  self.compiles+=1
  if self.mode=='reject_all' or self.mode=='reject_two' and self.compiles<=2:raise ValueError('Retained software rejection')
  round_index=next(c['round_index']for c in reversed(self.calls)if c['kind']=='propose');cid=self.reference['rounds'][round_index]['candidate_id'];return copy.deepcopy(next(c for c in self.reference['candidates']if c['id']==cid))
 def evaluate(self,candidate,*,fresh=False):
  self.calls.append(dict(kind='evaluate',candidate_id=candidate['id'],fresh=fresh))
  if self.mode=='interrupt_baseline':raise RuntimeError('Retained software external interruption')
  e=copy.deepcopy(next(e for e in self.reference['evaluations']if e['candidate_id']==candidate['id']))
  if self.mode=='ineligible'and candidate.get('round_index',0)>0:e.update(eligible=False,status='no_eligible_trial')
  return e
 def rank(self,e):return tuple(e['metrics']['rank'])
 def verification(self,b,f):self.calls.append(dict(kind='verification',baseline=b['id'],finalists=[c['id']for c in f]));return copy.deepcopy(self.reference['verification'])
 def verify_perturbation(self,*_):return copy.deepcopy(self.reference['geometry_causality'])
 def cancelled(self):return self.mode=='cancelled'
 def search_exhausted(self):return dict(reason='software_fixture_exhausted')if self.mode=='exhausted'and self.proposals==2 else None
def run(case):
 store=Store();d=Domain(case['reference'],case['mode']);controller=feedback.FeedbackController(store,case['reference']['campaign'],d);error=None
 try:controller.run()
 except Exception as e:error=str(e)
 resumed=feedback.FeedbackController(store,case['reference']['campaign'],d).run()if case.get('resume')else None
 return dict(state=store.state,history=store.history,calls=d.calls,error=error,resumed=resumed)
def normalize(value):
 # Rust errors preserve the concrete message; Python adds its language exception
 # type to durable error text. Neither is native/model completion evidence.
 if isinstance(value,dict):return {k:(v.removeprefix('RuntimeError: ')if k=='error'and isinstance(v,str)else normalize(v))for k,v in value.items()}
 if isinstance(value,list):return [normalize(v)for v in value]
 return value
result=dict(schema='metaclaw.rust-feedback-original/1',passed=False,cases=0,native_calls=0,model_calls=0,failures=[])
try:
 cases=[]
 for arm in ['control','ado']:
  db=sqlite3.connect((pair/arm/'ado.sqlite3').as_uri()+'?mode=ro',uri=True)
  try:ref=yaml_io.loads(db.execute("SELECT document FROM entities WHERE kind='domain_campaign'").fetchone()[0])
  finally:db.close()
  for mode in ['normal','reject_two','reject_all','ineligible','exhausted','cancelled','blocked','interrupt_baseline']:cases.append(dict(reference=ref,mode=mode,resume=mode in ['normal','interrupt_baseline']))
 expected=[run(c)for c in cases];save('ORIGINAL.json',expected);save('INPUT.json',cases)
 p=subprocess.run([str(driver)],input=json.dumps(cases,allow_nan=False).encode(),capture_output=True,timeout=30,check=True);actual=json.loads(p.stdout);save('RUST.json',actual)
 for i,(a,b)in enumerate(zip(actual,expected)):
  assert normalize(a)==normalize(b),f'case {i} {cases[i]["mode"]} differs'
  result['cases']+=1
 result.update(passed=True,exact_events=sum(len(x['history'])for x in expected),callback_binding_equal=True,pending_resume_dispatches=0,exception_type_prefix_only_normalized=True)
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
