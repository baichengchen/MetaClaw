"""Original public T1 projections from read-only retained records; no execution.

The original reader initializes its SQLite schema, so it is called only on
owned copies. Native raw trees, model servers and original stores are untouched.
"""
import copy,json,shutil,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_solvers.rfic_amplifier import circuit_t1_worker as original
driver,pair,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(name,v):(out/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def equal(a,b,path=''):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys(),path+': keys differ'
        for k in a:equal(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b),path+': lengths differ'
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'/'+str(i))
    else:assert a==b,path+': '+repr(a)[:200]+' != '+repr(b)[:200]
result=dict(schema='metaclaw.rust-t1-public-projections/1',passed=False,cases=0,real_native_calls=0,real_model_calls=0,failures=[])
try:
    requests=[dict(op='report_catalog')];expected=[original.study_catalog()]
    for arm in ['control','ado']:
        source=pair/arm;owned=out/arm;owned.mkdir()
        shutil.copy2(source/'ado.sqlite3',owned/'ado.sqlite3');shutil.copy2(source/'campaign.yaml',owned/'campaign.yaml')
        campaign=yaml_io.read_yaml(owned/'campaign.yaml')
        db=sqlite3.connect((owned/'ado.sqlite3').as_uri()+'?mode=ro',uri=True)
        try:docs={i:yaml_io.loads(t) for i,t in db.execute('SELECT id,document FROM entities')}
        finally:db.close()
        state=docs[campaign['id']];trials=[]
        for c in state['candidates']:
            trials+=sorted([v for v in docs.values() if v.get('schema')=='metahz.rfic-circuit-t1-trial/1' and v['candidate_id']==c['id']],key=lambda t:(t['sequence'],t['attempt']))
        usage=CampaignLedger(owned).snapshot()
        requests.append(dict(op='report_inputs',campaign=campaign));expected.append(original.campaign_inputs(campaign))
        for i,t in enumerate(trials,1):
            round_index=next(c['round_index'] for c in state['candidates'] if c['id']==t['candidate_id'])
            requests.append(dict(op='report_trial',trial=t,charged_index=i,round=round_index));expected.append(original.trial_view(t,i,round_index))
        for live in [False,True]:
            e=original.arm_report(owned,live=live,blockers=['Retained replay only'])
            requests.append(dict(op='report_arm',campaign=campaign,state=state,trials=trials,usage=usage,live=live,blockers=['Retained replay only'],at=e['recorded_at']))
            expected.append(e)
        # Test interruption/status rendering on a separate owned database,
        # preserving the recorded outcome and usage rather than manufacturing RF.
        for mode in ['pending','cancelled','running','terminal','deadline','initialized']:
            s=copy.deepcopy(state)
            if mode in ['pending','cancelled']:
                s['status']='interrupted';s['pending']={'kind':'verification','candidate_id':None}
            elif mode=='running':s['status']='running'
            terminal=dict(schema='metahz.rfic-circuit-t1-terminal/1',status='blocked',reason='fixture source changed',detail='projection fixture',recorded_at=campaign['created_at'],resumable=False) if mode=='terminal' else None
            db=sqlite3.connect(owned/'ado.sqlite3')
            try:
                if mode=='initialized':db.execute('DELETE FROM entities WHERE id=?',(campaign['id'],));db.execute('DELETE FROM campaign_executions')
                else:db.execute('UPDATE entities SET document=? WHERE id=?',(json.dumps(s),campaign['id']))
                db.commit()
            finally:db.close()
            if terminal:yaml_io.write_yaml(owned/'arm-terminal.yaml',terminal)
            if mode=='deadline':(owned/'deadline-reached.yaml').write_text('{}',encoding='utf-8')
            if mode=='cancelled':(owned/'cancel.requested').write_text('{}',encoding='utf-8')
            e=original.arm_report(owned)
            requests.append(dict(op='report_arm',campaign=campaign,state=None if mode=='initialized' else s,trials=[] if mode=='initialized' else trials,usage=CampaignLedger(owned).snapshot(),terminal=terminal,deadline=mode=='deadline',cancel=mode=='cancelled',live=False,blockers=[],at=e['recorded_at']))
            expected.append(e)
            for n in ['arm-terminal.yaml','deadline-reached.yaml','cancel.requested']:(owned/n).unlink(missing_ok=True)
        shutil.rmtree(owned)
    save('REQUEST.json',requests);save('ORIGINAL.json',expected)
    p=subprocess.run([str(driver)],input=json.dumps(requests,allow_nan=False).encode(),capture_output=True,timeout=60)
    (out/'driver.stderr').write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode(errors='replace')
    actual=json.loads(p.stdout);save('RUST.json',actual);assert len(actual)==len(expected)
    for i,(a,e) in enumerate(zip(actual,expected)):
        assert 'ok' in a,str(i)+': '+str(a);equal(e,a['ok'],str(i));result['cases']+=1
    result['passed']=True
except Exception as e:
    result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed'] else 1)
