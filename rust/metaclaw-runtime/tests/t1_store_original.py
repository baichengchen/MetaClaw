"""Original Python and Rust SQLite transaction/readback, only owned software fixtures."""
import copy,json,shutil,sqlite3,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.ado.persistence import ArtifactStore
driver,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);root=out/'store'
def save(name,x):(out/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
result=dict(schema='metaclaw.rust-t1-original-store/1',passed=False,native_calls=0,model_calls=0,groups=[],failures=[])
def invoke(ops,readonly=False):
    v=dict(root=str(root),create=False,read_only=readonly,operations=ops)
    p=subprocess.run([str(driver)],input=json.dumps(v).encode(),capture_output=True,timeout=30,check=True)
    o=json.loads(p.stdout);assert o['closed'] is True
    return o['results']
try:
    original=ArtifactStore(root)
    document=dict(id='t1ado_software',nested=[[1,2],[3,4]],epsilon=1e-6,negative_zero=-0.0,title='Fixture only')
    first=original.save('rfic_t1_trial',document,None,'reserved',{'checkpoint.yaml':document})
    second=original.save('rfic_t1_trial',{**document,'title':'Second'},1,'updated')
    reply=invoke([dict(op='get',id=document['id']),dict(op='get',id=document['id'],revision=1),dict(op='replay',id=document['id'])],True)
    assert reply[0]['ok']==second and reply[1]['ok']==first and reply[2]['ok']==original.replay(document['id'])
    result['groups'].append('Original-created store opens read-only with exact current/history/replay')
    third={**second,'title':'Rust third'}
    request=dict(op='save',kind='rfic_t1_trial',document=third,expected=2,operation='rust_update',at='2026-10-13T00:00:00.000Z',artifacts={'checkpoint.yaml':third,'raw.txt':'exact\nbytes\n'})
    reply=invoke([request,request,dict(op='get',id=document['id'])]);saved=reply[0]['ok']
    assert saved['revision']==3 and 'error'in reply[1] and reply[2]['ok']==saved
    assert original.get(document['id'])==saved and original.replay(document['id'])['event_count']==3
    package=original.package(document['id']);assert package['artifacts']['revisions/000003/raw.txt']=='exact\nbytes\n'
    from metaclaw_core import yaml_io
    assert yaml_io.loads(package['artifacts']['revisions/000003/checkpoint.yaml'])==saved
    save('ORIGINAL_READBACK.json',package);result['groups'].append('Rust CAS commit and bound artifacts accepted by original reader; stale retry refused')
    # Fail after entity write but before revision/event commit in a distinct, inert process.
    crash="import sqlite3,sys,os;c=sqlite3.connect(sys.argv[1]);c.execute('BEGIN IMMEDIATE');c.execute(\"UPDATE entities SET document='corrupt' WHERE id='t1ado_software'\");os._exit(0)"
    subprocess.run([sys.executable,'-c',crash,str(root/'ado.sqlite3')],check=True,timeout=10)
    reply=invoke([dict(op='get',id=document['id']),dict(op='replay',id=document['id'])])
    assert reply[0]['ok']==saved and reply[1]['ok']['event_count']==3
    result['groups'].append('Abrupt process exit before commit recovers original complete transaction')
    fourth=original.save('rfic_t1_trial',{**saved,'title':'Python fourth'},3,'original_update')
    before=(root/'ado.sqlite3').read_bytes();reply=invoke([dict(op='get',id=document['id']),dict(op='replay',id=document['id']),request],True)
    assert reply[0]['ok']==fourth and reply[1]['ok']==original.replay(document['id']) and 'error'in reply[2]
    assert (root/'ado.sqlite3').read_bytes()==before
    save('FINAL_REPLAY.json',reply);result['groups'].append('Original writer continues Rust revision; read-only read/rejected write leaves database bytes unchanged')
    assert root.resolve().parent==out.resolve() and root.name=='store'
    shutil.rmtree(root)
    result.update(passed=True,owned_fixture_removed=True)
except Exception as e:
    result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed'] else 1)
