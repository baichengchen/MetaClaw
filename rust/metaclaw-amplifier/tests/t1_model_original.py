"""Original six-round planner evidence from retained same-arm data; no inference."""
import copy,json,sqlite3,subprocess,sys,traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io,rfic_circuit_t1_contract as c
from metaclaw_solvers.rfic_amplifier import circuit_t1_ado as ado
driver,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
result=dict(schema='metaclaw.rust-t1-planner-evidence/1',passed=False,cases=0,native_calls=0,model_calls=0,failures=[])
try:
 root=pair/'ado';campaign=yaml_io.read_yaml(root/'campaign.yaml');db=sqlite3.connect((root/'ado.sqlite3').as_uri()+'?mode=ro',uri=True)
 try:docs={i:yaml_io.loads(s)for i,s in db.execute('SELECT id,document FROM entities')}
 finally:db.close()
 full=docs[campaign['id']];requests=[];expected=[]
 for round_index in range(6):
  row=full['rounds'][round_index];state=copy.deepcopy(full);state['candidates']=full['candidates'][:round_index+2];state['evaluations']=full['evaluations'][:round_index+2];cids={v['id']for v in state['candidates']};trials=sorted([t for t in docs.values()if t.get('schema')==c.TRIAL_SCHEMA and t['candidate_id']in cids],key=lambda t:(t['candidate_id'],t['sequence'],t['attempt']))
  d=ado.CircuitT1Domain.__new__(ado.CircuitT1Domain);d.campaign=campaign;d.targets=campaign['targets'];d.controller_state=lambda:state;d.charged_arm=lambda:len(trials);d.ledger=SimpleNamespace(snapshot=lambda:dict(executions=[dict(family='model')for _ in range(round_index)]))
  offered=sorted([t for t in trials if t['status']=='completed'],key=lambda t:t['rank'])[:8]
  for repair in [None,'Correct the retained invalid control','🚫'*510]:
   request=dict(op='model_evidence',campaign=campaign,state=state,parent=row['parent_id'],round=round_index+1,trials=trials,native_used=len(trials),model_used=round_index,repair=repair);requests.append(copy.deepcopy(request));expected.append(d.model_evidence(dict(id=row['parent_id']),round_index,repair,offered))
 save('REQUEST.json',requests);save('ORIGINAL.json',expected);p=subprocess.run([str(driver)],input=json.dumps(requests).encode(),capture_output=True,timeout=30,check=True);actual=json.loads(p.stdout);save('RUST.json',actual)
 for i,(a,e)in enumerate(zip(actual,expected)):assert a.get('ok')==e,f'planner evidence {i} differs: {a.get("error")}';result['cases']+=1
 result['passed']=True
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
