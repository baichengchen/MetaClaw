"""Exact original prompt text, including scalars and retained six-round evidence."""
import json,shutil,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.ado.persistence import encode
from metaclaw_core import rfic_circuit_t1_contract as c
driver,evidence,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);root=out/'store';root.mkdir()
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
result=dict(schema='metaclaw.rust-t1-prompt-text/1',passed=False,cases=0,native_calls=0,model_calls=0,failures=[])
try:
 docs=json.loads((evidence/'ORIGINAL.json').read_text());values=[dict(evidence=e,response_schema=c.plan_schema(e['parent']['candidate_id'],[t['trial_id']for t in e['offered_trials']]))for e in docs]
 values+=[dict(strings=['','true','tRuE','null','nUlL','YES','on','-.5','+.5','.5','1day','nan','hello: there','😀','#tag',' leading','tail:','quote\'s','first\n second\n\n','tabs\tend','\u0085\u2028'],numbers=[-0.,1e-6,1e-4,1e15,1e16,1.234e-10],nested=[[],[1,2],dict(a=[dict(name='value')])])]
 expected=[encode(v)for v in values];save('ORIGINAL.json',expected)
 request=dict(root=str(root),create=True,read_only=False,operations=[dict(op='prompt_yaml',value=v)for v in values]);p=subprocess.run([str(driver)],input=json.dumps(request).encode(),capture_output=True,timeout=30,check=True);actual=json.loads(p.stdout);save('RUST.json',actual)
 for i,(r,e)in enumerate(zip(actual['results'],expected)):assert r.get('ok')==e,f'prompt {i} differs: {r.get("error")}';result['cases']+=1
 assert actual['closed'];assert root.resolve().parent==out.resolve();shutil.rmtree(root);result.update(passed=True,fixture_removed=True)
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
