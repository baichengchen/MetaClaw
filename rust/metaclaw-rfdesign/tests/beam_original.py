"""Original full-record array-factor oracle. Does not run circuit/EM/model workers."""
import copy,json,math,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.rfdesign import project as p
from metaclaw_core.rfdesign.records import RfDesignError

def cases():
    cases=[]
    for arch in ('monolithic_on_die','single_die_aip'):
        base=p.create_project(arch)
        specs=[('broadside',{'target':{'theta_rad':0,'phi_rad':0}}),
          ('signed_word',{'target':{'theta_rad':.57,'phi_rad':-2.1},'register_word':23851,'frequency_hz':61e9,'grid':{'theta_count':23,'phi_count':36}}),
          ('unsampled_sector',{'target':{'theta_rad':.071,'phi_rad':.13},'register_word':42132,'sector_half_angle_rad':1e-8,'grid':{'theta_count':3,'phi_count':4},'include_cuts':False}),
          ('complement',{'target':{'theta_rad':math.pi/2,'phi_rad':8.2},'phase_bits':[1]*16,'grid':{'theta_count':9,'phi_count':16}}),
          ('declared_beam',{'beam_request_id':base['system_spec']['beam_requests'][0]['id'],'grid':{'theta_count':9,'phi_count':16}})]
        for name,request in specs:cases.append({'id':arch+'-'+name,'mode':'evaluate_word','project':base,'request':request})
        for method in ('exhaustive','quantized_seed'):
            cases.append({'id':arch+'-'+method,'mode':'find_word','project':base,'request':{'target':{'theta_rad':.72,'phi_rad':1.23},'method':method,'grid':{'theta_count':13,'phi_count':24}}})
        changed=p.apply_transaction(base,{'expected_revision_id':'rev_0001','idempotency_key':'geometry','operations':[{'op':'set_parameter','scope':'master','entity_id':'master_array','parameter':'dx','value':{'value':base['design']['masters']['master_array']['parameters']['dx']['value']+2e-6,'unit':'m'}}]})
        assert changed['status']=='applied',changed
        cases.append({'id':arch+'-edited-spacing','mode':'evaluate_word','project':changed['project'],'request':{'target':{'theta_rad':.48,'phi_rad':.76},'register_word':4834,'grid':{'theta_count':11,'phi_count':20}}})
    base=cases[0]['project'];r={'target':{'theta_rad':.4,'phi_rad':.1}}
    invalid=[dict(r,unknown=1),dict(r,include_cuts=1),dict(r,register_word=True),dict(r,phase_bits=[0]*15),dict(r,phase_bits=[0]*16,register_word=0),dict(r,grid={'theta_count':3.0}),dict(r,grid={'phi_count':3}),dict(r,frequency_hz=-1),dict(r,target={'theta_rad':2,'phi_rad':0}),dict(r,sector_half_angle_rad=0),dict(r,beam_request_id='absent')]
    for i,request in enumerate(invalid):cases.append({'id':'refusal-'+str(i),'mode':'evaluate_word','project':base,'request':request})
    return cases

def main():
    out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    rows=cases();expected=[]
    for row in rows:
        old=copy.deepcopy(row['project'])
        try:
            f=p.search_binary_word_analytical if row['mode']=='find_word' else p.evaluate_beam_analytical
            expected.append({'result':f(row['project'],row['request'])})
        except RfDesignError as e:expected.append({'error':{'code':e.code,'field_path':e.field_path}})
        assert old==row['project']
    (out/'INPUT.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    (out/'ORIGINAL.json').write_text(json.dumps(expected,allow_nan=False))
    proc=subprocess.run([sys.argv[1]],input=(out/'INPUT.jsonl').read_text(),text=True,capture_output=True,check=True,timeout=120)
    (out/'RUST.jsonl').write_text(proc.stdout);(out/'stderr.log').write_text(proc.stderr)
    got=[json.loads(l) for l in proc.stdout.splitlines()];assert len(got)==len(rows)
    differences=[];maxima={};count=0
    def compare(a,b,path):
        nonlocal count
        if isinstance(a,bool) or a is None or isinstance(a,str):assert type(a)==type(b) and a==b,(path,a,b)
        elif isinstance(a,dict):
            assert isinstance(b,dict) and a.keys()==b.keys(),(path,a.keys(),b.keys())
            for k in a:compare(a[k],b[k],path+'.'+k)
        elif isinstance(a,list):
            assert isinstance(b,list) and len(a)==len(b),(path,len(a),len(b))
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f'[{i}]')
        elif isinstance(a,(int,float)):
            assert type(b) in (int,float) and math.isfinite(b),(path,b)
            count+=1;delta=abs(a-b)
            # 64 FP64 ulps per 16-term sum; the integral has 256 terms.
            # acos near a pole is conditioned as sqrt(epsilon).
            terms=256 if 'isotropic_power_integral' in path else 16
            limit=64*sys.float_info.epsilon*terms*max(1,abs(a))
            if 'requested_sector_pointing_error.value.value' in path:limit=4*math.sqrt(sys.float_info.epsilon)
            if isinstance(a,int):limit=0
            if delta:
                normalized=delta/max(1,abs(a));key='angle' if 'pointing_error' in path else 'number'
                if normalized>maxima.get(key,{}).get('normalized',-1):maxima[key]={'path':path,'absolute':delta,'normalized':normalized,'limit':limit}
            if delta>limit:differences.append({'path':path,'original':a,'rust':b,'absolute':delta,'limit':limit})
        else:raise AssertionError((path,type(a)))
    for row,a,b in zip(rows,expected,got):compare(a,b,row['id'])
    result={'passed':not differences,'cases':len(rows),'successful':sum('result'in e for e in expected),'refusals':sum('error'in e for e in expected),'numeric_values':count,'maxima':maxima,'differences':differences,'native_calls':0,'model_calls':0,'definition':'Original ideal isotropic signed array factor only; no physical RF evidence.'}
    (out/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':result['passed'],'cases':len(rows),'differences':len(differences)}))
    assert result['passed'],differences[:5]
if __name__=='__main__':main()
