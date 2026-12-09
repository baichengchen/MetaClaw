"""Actual bounded loopback transport against an inert server, zero inference."""
import copy,json,shutil,socket,subprocess,sys,threading,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.ado.ollama import RFIC_CIRCUIT_PLAN_PROMPT
from metaclaw_core.ado.persistence import encode
from metaclaw_core import rfic_circuit_t1_contract as contract
driver,evidence,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
result=dict(schema='metaclaw.rust-t1-provider-transport-fixture/1',passed=False,model_inference_calls=0,native_calls=0,cases=[],failures=[])
try:
 base=json.loads((evidence/'REQUEST.json').read_text())[0];original_evidence=json.loads((evidence/'ORIGINAL.json').read_text())[0]
 for mode in ['accepted','malformed','incomplete','wrong_model','not_installed','lost_reply','cancelled','duplicate_key','alias']:
  root=out/mode;root.mkdir();listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);listener.settimeout(4);port=listener.getsockname()[1];calls=[];errors=[];stop=threading.Event()
  proposal=dict(schema=contract.PLAN_SCHEMA,parent_candidate_id=base['parent'],controls=['cq_ff'],start_trial_id=original_evidence['offered_trials'][0]['trial_id'],initial_step=1,hypothesis='Inert transport fixture; no model inference.')
  contract.parse_plan(proposal,parent_id=base['parent'],offered_trial_ids=[t['trial_id']for t in original_evidence['offered_trials']])
  def server():
   try:
    for index in range(1 if mode=='not_installed'else 2):
     conn,_=listener.accept();conn.settimeout(4)
     with conn:
      data=b''
      while b'\r\n\r\n'not in data:data+=conn.recv(8192)
      header,body=data.split(b'\r\n\r\n',1);length=int(next(x.split(b':',1)[1]for x in header.split(b'\r\n')if x.lower().startswith(b'content-length:')))
      while len(body)<length:body+=conn.recv(8192)
      method,path,_=header.split(b'\r\n')[0].decode().split();request=json.loads(body)if body else None;calls.append(dict(method=method,path=path,request=request))
      if path=='/api/tags':reply=dict(models=[]if mode=='not_installed'else[dict(name='inert-t1-fixture')])
      else:
       if mode=='lost_reply':continue
       if mode=='cancelled':stop.wait(3);continue
       content=encode(proposal)
       if mode=='malformed':content='['
       if mode=='duplicate_key':content+='controls: [lq_ph]\n'
       if mode=='alias':content='x: &alias [1]\ny: *alias\n'
       reply=dict(model='foreign-model'if mode=='wrong_model'else'inert-t1-fixture',done=mode!='incomplete',done_reason='length'if mode=='incomplete'else'stop',message=dict(content=content),total_duration=1)
      b=json.dumps(reply).encode();conn.sendall(f'HTTP/1.1 200 OK\r\nContent-Length: {len(b)}\r\n\r\n'.encode()+b)
   except Exception as e:errors.append(repr(e))
   finally:listener.close()
  thread=threading.Thread(target=server);thread.start()
  c=copy.deepcopy(base['campaign']);c['planner']['endpoint']=f'http://127.0.0.1:{port}';c['planner']['model']='inert-t1-fixture';state=copy.deepcopy(base['state']);state['campaign']=c
  request=dict(root=str(root),campaign=c,state=state,parent=base['parent'],trials=base['trials'],cancel=mode=='cancelled',repeat=True);save(mode+'-REQUEST.json',request)
  try:p=subprocess.run([str(driver)],input=json.dumps(request).encode(),capture_output=True,timeout=12)
  finally:stop.set();thread.join(5)
  assert not thread.is_alive()and not errors,errors;assert p.returncode==0,p.stderr.decode(errors='replace');r=json.loads(p.stdout);save(mode+'-RESULT.json',r);save(mode+'-HTTP.json',calls)
  assert r['closed']and r['usage']['counts']['model']==1 and len(r['replies'])==2 and 'error'in r['replies'][1]
  if mode in ['lost_reply','cancelled']:assert r['usage']['unresolved_execution_ids']and r['usage']['executions'][-1]['elapsed_seconds']is None
  else:assert not r['usage']['unresolved_execution_ids']
  reply=r['replies'][0]
  if mode=='accepted':assert reply['proposal']==proposal
  elif mode in ['malformed','incomplete','duplicate_key','alias']:assert reply['proposal']['invalid_model_output']in ['MODEL_OUTPUT_INVALID','MODEL_OUTPUT_INCOMPLETE']
  else:assert 'error'in reply
  if len(calls)>1:
   expected=dict(model='inert-t1-fixture',stream=False,think=False,messages=[dict(role='system',content=RFIC_CIRCUIT_PLAN_PROMPT),dict(role='user',content=encode(dict(evidence=original_evidence,response_schema=contract.plan_schema(base['parent'],[t['trial_id']for t in original_evidence['offered_trials']]))))],options=dict(temperature=0,seed=(42*1000003+10007)%2147483647,num_ctx=8192,num_predict=1024))
   assert calls[1]['request']==expected
  records={p.name:p.read_text(encoding='utf-8')for p in (root/'model-requests').glob('*')};save(mode+'-RETAINED.json',records)
  assert root.resolve().parent==out.resolve();shutil.rmtree(root);result['cases'].append(dict(mode=mode,http_requests=len(calls),posts=sum(c['method']=='POST'for c in calls),charged_model_attempts=1,fixture_removed=True))
 result['passed']=True
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
