"""Independent original MNA projections and retained native four-terminal data.

No solver or model dispatch. Every returned matrix/interface is compared, and
singularity/convention/duplicate/invalid branch refusals must agree.
"""
import copy,json,subprocess,sys,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import coupling as c
from metaclaw_solvers.rfic_amplifier import study60
driver,retained,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def encode(v):return study60._transport(v)
def decode(v):
 if isinstance(v,dict)and set(v)=={'re','im'}:return complex(v['re'],v['im'])
 if isinstance(v,list):return [decode(x)for x in v]
 return v
def block(id,ports,kind,data,**extra):return dict(id=id,ports=ports,kind=kind,data=encode(np.asarray(data,dtype=complex)),reference_ohm=50.,convention=c.CONVENTION,current_direction=c.CURRENT_DIRECTION,**extra)
def case(blocks=[],elements=[],ports=[['a','0'],['b','0']],freq=[50e9],reference=50.,waves=None):return dict(frequencies_Hz=freq,blocks=blocks,elements=elements,external_ports=ports,reference_ohm=reference,incident_waves=encode(waves),condition_limit=1e12)
def part(id,kind,p,n,value):return dict(id=id,kind=kind,p=p,n=n,value=value)
max_error={};arrays={};count=0
def compare(a,b,p='',tol=2e-12):
 global count
 if isinstance(a,dict):
  assert isinstance(b,dict)and a.keys()==b.keys(),p+': keys differ'
  for k in a:compare(a[k],b[k],p+'/'+k,tol)
 elif isinstance(a,list):
  assert isinstance(b,list)and len(a)==len(b),p+': length differs'
  for i,(x,y)in enumerate(zip(a,b)):compare(x,y,p+'/'+str(i),tol)
 elif isinstance(a,(int,float))and not isinstance(a,bool):
  assert isinstance(b,(int,float)),p+': number missing'
  error=abs(a-b)/max(1.,abs(a));max_error['condition'if '/equilibrated_condition/'in p else'values']=max(error,max_error.get('condition'if '/equilibrated_condition/'in p else'values',0.));assert error<=tol,p+': '+str((a,b,error));count+=1
  key='/'.join(x for x in p.split('/')if not x.isdigit()and x not in ['re','im']);record=arrays.setdefault(key,dict(max_absolute=0.,max_scaled=0.));record['max_absolute']=max(record['max_absolute'],abs(a-b));record['max_scaled']=max(record['max_scaled'],error)
 else:assert a==b,p+': scalar differs'
result=dict(schema='metaclaw.rust-original-mna/1',passed=False,cases=0,refusals=0,native_calls=0,model_calls=0,failures=[])
try:
 through=case([block('through',[['a','0'],['b','0']],'S',[[[0,1],[1,0]]])])
 cases=[through,case(elements=[part('R','R','a','b',5),part('RG','R','r2','0',2)],ports=[['a','0'],['b','r2']]),case([block('R5',[['a','0'],['b','0']],'Y',[[[.2,-.2],[-.2,.2]]])],reference=[25,75],waves=np.array([[.2+.4j,-.1+.3j]])),case([block('z',[['a','0'],['b','0']],'Z',[[[30+2j,10+1j],[10+1j,40-3j]]])])]
 for r in [1.,5.,50.,150.]:
  cases.append(case(elements=[part('R','R','a','b',r),part('L','L','b','n',1e-10),part('C','C','n','0',1e-14)],freq=[58e9,60e9,62e9]))
 # Four exact retained baseline/proposal terminal networks, including physical
 # shared return and substrate fixture nodes. No rewrite of measured entries.
 for path in sorted(retained.glob('verification/comp/*/a1/*/active-response.yaml')):
  active=yaml_io.read_yaml(path);fixture=yaml_io.read_yaml(path.with_name('fixture.yaml'));parts=copy.deepcopy(fixture['elements'])+[part(n+'_SOURCE','V',n,'0',0)for n in ['VCC','VBIAS']]+[part('VC','V','COLLECTOR_FEED','COLLECTOR',0),part('VB','V','BASE_FEED','BASE',0)]
  cases.append(case([block('npn13G3',[[fixture['terminal_nodes'][n],'0']for n in ['c','b','e','bn']],'Y',decode(active['Y_S']))],parts,fixture['external_ports'],[58e9,60e9,62e9]))
 assert len(cases)==12
 bad=[]
 for key,value in [('convention','peak_exp_negative_j_omega_t'),('current_direction','out_of_block')]:
  v=copy.deepcopy(through);v['blocks'][0][key]=value;bad.append(v)
 v=copy.deepcopy(through);v['blocks']*=2;bad.append(v)
 bad.append(case(elements=[part('floating','R','a','b',50)],ports=[['a','b']]))
 for kind,value in [('R',0),('C',-1),('V',1),('G',1)]:bad.append(case(elements=[part('bad',kind,'a','b',value)]))
 for key,value in [('frequencies_Hz',[0]),('frequencies_Hz',[2.,1.]),('reference_ohm',[-1,50]),('external_ports',[['a','a']])]:
  v=copy.deepcopy(through);v[key]=value;bad.append(v)
 cases+=bad;requests=[];expected=[]
 for v in cases:
  requests.append(dict(op='compose',input=v))
  try:
   blocks=[c.NetworkBlock(**{**b,'data':np.asarray(decode(b['data']))})for b in v['blocks']]
   original=c.compose_networks(v['frequencies_Hz'],blocks,v['elements'],v['external_ports'],reference_ohm=v['reference_ohm'],incident_waves=decode(v['incident_waves']),condition_limit=v['condition_limit']);expected.append(dict(ok=encode(original)))
  except ValueError as e:expected.append(dict(error=str(e)))
 save('REQUEST.json',requests);save('ORIGINAL.json',expected)
 p=subprocess.run([str(driver)],input=json.dumps(requests).encode(),capture_output=True,timeout=40);assert p.returncode==0,p.stderr.decode(errors='replace');actual=json.loads(p.stdout);save('RUST.json',actual)
 for i,(a,b)in enumerate(zip(expected,actual)):
  if 'error'in a:assert 'error'in b,(i,b);result['refusals']+=1
  else:
   assert 'ok'in b,(i,b);bound=max(2e-12,8*np.finfo(np.float64).eps*max(a['ok']['equilibrated_condition']));compare(a['ok'],b['ok'],str(i),bound);result['cases']+=1
   assert max(b['ok']['normalized_residual'])<=1e-10 and max(b['ok']['equilibrated_condition'])<=1e12
   if i>=8:
    path=sorted(retained.glob('verification/comp/*/a1/*/active-response.yaml'))[i-8];direct=np.asarray(decode(yaml_io.read_yaml(path.with_name('direct-response.yaml'))['S']));composed=np.asarray(decode(b['ok']['S']));relative=float(np.linalg.norm(composed-direct)/max(np.linalg.norm(direct),1e-15));assert relative<=1e-6;result.setdefault('native_composition_gates',[]).append(dict(case=str(path.parent),relative_S_error=relative,limit=1e-6,passed=True,roundoff_bound=bound))
 result.update(passed=True,compared_numbers=count,max_scaled_error=max_error,per_array_error=arrays,comparison_bound='max(2e-12, 8 * binary64 epsilon * original equilibrated condition); abs(delta)/max(1,abs(original))',scientific_gate_changed=False)
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
save('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed']else 1)
