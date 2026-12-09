"""Run the complete Rust controller with retained-data callbacks, no workers/model.
Original databases are read-only; successful owned SQLite fixtures are removed.
"""
import copy,json,sqlite3,subprocess,sys,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
driver,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def strip(v):
    if isinstance(v,dict):return {k:strip(x) for k,x in v.items() if k not in ('revision','updated_at','started_at','completed_at')}
    if isinstance(v,list):return [strip(x) for x in v]
    return v
def remap(v,ids):
    if isinstance(v,dict):return {k:remap(x,ids) for k,x in v.items()}
    if isinstance(v,list):return [remap(x,ids) for x in v]
    return ids.get(v,v) if isinstance(v,str) else v
def compare(a,b,path=''):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys(),path+': keys differ'
        for k in a:compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b),path+': list differs'
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif isinstance(a,float) and path.endswith('complete_S_relative_change'):
        assert abs(a-b)<=1e-15*max(1,abs(a)),path+': independent norm reduction differs'
    else: assert a==b,path+': '+str(a)[:160]+' != '+str(b)[:160]
receipt=dict(schema='metaclaw.rust-t1-whole-controller-replay/1',passed=False,real_native_calls=0,real_model_calls=0,cases=[],failures=[])
try:
    for arm in ['control','ado']:
        source=pair/arm
        campaign=yaml_io.read_yaml(source/'campaign.yaml')
        with sqlite3.connect((source/'ado.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
            docs={i:yaml_io.loads(t) for i,t in db.execute('SELECT id,document FROM entities')}
        original=docs[campaign['id']]
        trials=[]
        for c in original['candidates']:
            trials+=sorted([v for v in docs.values() if v.get('schema')=='metahz.rfic-circuit-t1-trial/1' and v['candidate_id']==c['id']],key=lambda t:(t['sequence'],t['attempt']))
        proposals=[p for r in original['rounds'] for p in r['proposals']]
        for failed in [None,1,9]:
            name=arm+('-complete' if failed is None else '-unknown-'+str(failed));root=out/name;root.mkdir()
            request=dict(software_retained_replay=True,root=str(root.resolve()),campaign=campaign,trials=trials,proposals=proposals,fail=failed)
            save(name+'.request.json',request)
            p=subprocess.run([str(driver)],input=json.dumps(request,allow_nan=False).encode(),capture_output=True,timeout=180)
            (out/(name+'.stderr')).write_bytes(p.stderr)
            assert p.returncode==0,p.stderr.decode(errors='replace')
            reply=json.loads(p.stdout);save(name+'.reply.json',reply)
            assert reply['closed'] and reply['real_native_calls']==reply['real_model_calls']==0
            if failed is None:
                assert reply['state']['status']=='completed',reply['result']
                compare(remap(strip(original),reply['execution_id_map']),strip(reply['state']),name)
                assert reply['fixture_native_callbacks']==38 and reply['fixture_model_callbacks']==(6 if arm=='ado' else 0)
                assert reply['replayed_trials']==38 and reply['reopen']['Ok']['status']=='completed'
            else:
                assert reply['state']['status']=='failed' and reply['state']['pending']['kind']=='evaluation'
                assert reply['fixture_native_callbacks']==failed and reply['reopen']['Ok']['status']=='interrupted'
                assert len(reply['usage']['unresolved_execution_ids'])==1
                assert reply['usage']['executions'][-1].get('elapsed_seconds') is None
            assert root.resolve().parent==out.resolve();shutil.rmtree(root)
            receipt['cases'].append(dict(name=name,passed=True,fixture_native_callbacks=reply['fixture_native_callbacks'],fixture_model_callbacks=reply['fixture_model_callbacks'],no_reopen_dispatch=True,fixture_removed=True))
    receipt['passed']=True
except Exception as e:
    receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',receipt);print(json.dumps(receipt));sys.exit(0 if receipt['passed'] else 1)
