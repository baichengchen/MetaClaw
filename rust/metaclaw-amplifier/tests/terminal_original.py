"""Original four-terminal decks/raw and complete study cases, zero native calls."""
import copy,json,shutil,subprocess,sys,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import native_boundary as n,study60 as s
driver,retained,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(name,v):(out/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def raw_request(root,prefix,count):return dict(op_raw=(root/'op.raw').read_text(encoding='utf-8'),ac_raw=[[(root/f'{prefix}_{f}_{c}.raw').read_text(encoding='utf-8')for c in range(count)]for f in range(3)])
requests=[];expected=[];bounds=[];names=[];errors={}
def add(name,request,expected_value,bound=2e-12):requests.append(request);expected.append(dict(ok=s._transport(expected_value)));bounds.append(bound);names.append(name)
def compare(a,b,p,bound):
 if isinstance(a,dict):
  assert isinstance(b,dict)and a.keys()==b.keys(),p+': keys differ'
  for k in a:compare(a[k],b[k],p+'/'+k,bound)
 elif isinstance(a,list):
  assert isinstance(b,list)and len(a)==len(b),p+': lengths differ'
  for i,(x,y)in enumerate(zip(a,b)):compare(x,y,p+'/'+str(i),bound)
 elif isinstance(a,(int,float))and not isinstance(a,bool):
  assert isinstance(b,(int,float)),p+': number missing';delta=abs(a-b);scaled=delta/max(1.,abs(a));assert scaled<=bound,p+': '+str((a,b,scaled,bound));key='/'.join(k for k in p.split('/')if not k.isdigit()and k not in ['re','im']);v=errors.setdefault(key,dict(max_absolute=0.,max_scaled=0.));v['max_absolute']=max(v['max_absolute'],delta);v['max_scaled']=max(v['max_scaled'],scaled)
 else:assert a==b,p+': '+str((a,b))[:300]
receipt=dict(schema='metaclaw.rust-four-terminal-original/1',passed=False,cases=0,refusals=0,native_calls=0,model_calls=0,failures=[])
try:
 add('baseline_fixture',dict(op='study_baseline'),n.reference_fixture())
 for value in [dict(cq_ff=40.,lq_ph=100.,vcc_v=1.4,vbias_v=1.1),dict(cq_ff=40.125,lq_ph=93.7,vcc_v=1.333,vbias_v=1.102),dict(cq_ff=60.,lq_ph=130.,vcc_v=1.5,vbias_v=1.15)]:add('proposal_fixture',dict(op='study_proposal',proposal=value),s.proposal_fixture(value))
 owned=out/'owned';owned.mkdir()
 for index,path in enumerate(sorted(retained.glob('verification/comp/*/a1/*/active-response.yaml'))):
  root=path.parent;fixture=yaml_io.read_yaml(root/'fixture.yaml');active_saved=yaml_io.read_yaml(path);direct_saved=yaml_io.read_yaml(root/'direct-response.yaml');freq=list(s.FREQUENCIES_HZ)
  add('terminal_deck',dict(op='terminal_deck',voltages=direct_saved['terminal_voltages_V'],frequencies_Hz=freq),n.compile_terminal_deck(direct_saved['terminal_voltages_V'],freq))
  add('reference_deck',dict(op='reference_deck',fixture=fixture,frequencies_Hz=freq),n.compile_reference_deck(fixture,freq))
  direct=dict(solver=direct_saved['solver'],**n.read_reference_response(fixture,freq,root/'direct'));add('direct_raw',dict(op='reference_readback',fixture=fixture,frequencies_Hz=freq,solver=direct_saved['solver'],**raw_request(root/'direct','reference',2)),direct)
  copied=owned/str(index);copied.mkdir();active_dir=copied/'active';active_dir.mkdir()
  for raw in (root/'active').glob('*.raw'):shutil.copyfile(raw,active_dir/raw.name)
  def no_execution(*args,**kwargs):return active_saved['solver']
  n.execute_native=no_execution
  active=n.characterize_terminal_network(direct['terminal_voltages_V'],freq,active_dir,ledger=None)
  add('active_raw',dict(op='terminal_readback',frequencies_Hz=freq,solver=active_saved['solver'],**raw_request(root/'active','terminal',4)),active)
  final=copied/'finish';final.mkdir();q=50e9 if root.name=='baseline' else 60e9
  report=s._finish_case(final,fixture,direct,active,case_id=root.name,q_reference_Hz=q)
  arrays=dict(np.load(final/'network-arrays.npz'));composition=yaml_io.read_yaml(final/'composition-response.yaml');agreement=yaml_io.read_yaml(final/'dc-agreement.yaml');bound=max(2e-12,8*np.finfo(np.float64).eps*max(composition['equilibrated_condition']))
  add('complete_case',dict(op='study_finish',fixture=fixture,direct=s._transport(direct),active=s._transport(active),case_id=root.name,q_reference_Hz=q),dict(report=report,composition=composition,dc_agreement=agreement,arrays=arrays),bound)
  shutil.rmtree(copied)
 # Exact original deck validation and active-basis/DC/convention refusals.
 for volts in [dict(c=1.3,b=.89,e=0),dict(c=1.3,b=.3,e=0,bn=0),dict(c=2.,b=.89,e=0,bn=0)]:
  try:n.compile_terminal_deck(volts,[58e9]);raise AssertionError('Original admitted invalid terminal point')
  except ValueError:requests.append(dict(op='terminal_deck',voltages=volts,frequencies_Hz=[58e9]));expected.append(dict(error=True));bounds.append(0.);names.append('bad_terminal')
 good=requests[next(i for i,v in enumerate(requests)if v['op']=='study_finish')]
 for key,value in [('convention','peak'),('terminal_order',['b','c','e','bn']),('frequencies_Hz',[58e9,59e9,62e9])]:
  bad=copy.deepcopy(good);bad['active'][key]=value
  try:s._check_active(s._decode_complex(bad['active']),s._decode_complex(bad['direct']));raise AssertionError('Original admitted invalid active binding')
  except ValueError:requests.append(bad);expected.append(dict(error=True));bounds.append(0.);names.append('bad_active')
 save('REQUEST.json',requests);save('ORIGINAL.json',expected);save('CASE_NAMES.json',names)
 p=subprocess.run([str(driver)],input=json.dumps(requests).encode(),capture_output=True,timeout=45);assert p.returncode==0,p.stderr.decode(errors='replace');actual=json.loads(p.stdout);save('RUST.json',actual)
 for i,(a,b,bound)in enumerate(zip(expected,actual,bounds)):
  if 'error'in a:assert 'error'in b,(i,b);receipt['refusals']+=1
  else:
   assert 'ok'in b,(i,b);compare(a['ok'],b['ok'],names[i],bound);receipt['cases']+=1
   if names[i]=='complete_case':assert b['ok']['report']['composition']['passed'];assert b['ok']['report']['composition']['relative_tolerance']==1e-6
 assert owned.resolve().parent==out.resolve();shutil.rmtree(owned);receipt.update(passed=True,fixture_removed=True,maximum_errors=errors,unchanged_gate='native/composed complete S relative <= 1e-6; MNA condition <=1e12 and residual <=1e-10',roundoff_bound='max(2e-12, 8 * binary64 epsilon * original equilibrated condition) for composition; 2e-12 for native readback; exact deck text')
except Exception as e:receipt['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',receipt);print(json.dumps({k:v for k,v in receipt.items()if k!='maximum_errors'}));sys.exit(0 if receipt['passed']else 1)
