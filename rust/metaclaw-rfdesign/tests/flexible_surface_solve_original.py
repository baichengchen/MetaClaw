"""One new lossless coarse port fixture for integrated solve/residual ownership.
No production mesh, field job, GPU, qualification or retained-result replacement.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'python'))
from metaclaw_solvers.flexible_antenna import surface as s,quadrature as q
raw_radiation=q.radiation_integrals
def radiation(*a,**k):k['use_native']=False;return raw_radiation(*a,**k)
q.radiation_integrals=radiation;s.radiation_integrals=radiation
raw_local=s._local_operators
def local(*a,**k):k['use_native_local']=False;return raw_local(*a,**k)
s._local_operators=local
def main():
    p=argparse.ArgumentParser();p.add_argument('--driver',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    def save(n,v):(out/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    epsilon=np.finfo(float).eps;gamma=lambda n:n*epsilon/(1-n*epsilon)
    save('PLAN.json',{'physical':'one coarse flat lossless 2.2 laminate port fixture, step.02m/order2; original independent dense reference','rust_methods':['dense','compressed full-band spooled','matrix_free one-iteration refusal'],'response_bound':'32 * cond2(scaled original matrix) * gamma(32*n) * max(1,abs(original))','residual_gate':1e-6,'original_optional_cpp':False,'scientifically_qualified':False,'fields':0})
    condition=[];raw_solve=s.dense_solve
    def spy(matrix,*a,**kw):condition.append((float(np.linalg.cond(matrix)),len(matrix)));return raw_solve(matrix,*a,**kw)
    s.dense_solve=spy
    begin=time.perf_counter();reference=s.solve_surface(0.,max_step_m=.02,quadrature_order=2,epsilon_r=2.2,port_only=True)
    expected={'port_voltage_v':reference.port_voltage_v,'port_current_a':reference.port_current_a,'input_impedance_ohm':reference.input_impedance_ohm,'s11':reference.s11,'accepted_power_w':reference.accepted_power_w}
    def portable(v):return [float(v.real),float(v.imag)] if isinstance(v,complex) else float(v)
    save('ORIGINAL.json',{'port':{k:portable(v) for k,v in expected.items()},'diagnostics':reference.diagnostics,'condition':condition,'seconds':time.perf_counter()-begin})
    bound=32*condition[0][0]*gamma(32*condition[0][1]);checks=[];errors=[]
    for name,method,settings in [('dense','dense',{}),('compressed','compressed',{'true_residual_method':'spooled_uncompressed','preconditioner_policy':'equilibrated_full_band_from_blocks_v6'}),('iteration-refusal','matrix_free',{'max_iterations':1})]:
        root=out/(name+'-spool');root.mkdir()
        config={'geometry':{'curvature_m_inv':0.,'max_step_m':.02},'quadrature_order':2,'epsilon_r':2.2,'solve_method':method,'port_only':True,**settings}
        request={'config':config,'spool_root':str(root.resolve())};save(name+'-request.json',request)
        r=subprocess.run([a.driver],input=json.dumps(request)+'\n',capture_output=True,text=True,timeout=180,check=True);(out/(name+'-stderr.log')).write_text(r.stderr);reply=json.loads(r.stdout);save(name+'-rust.json',reply)
        assert list(root.iterdir())==[],(name,'owned spool remains',reply);root.rmdir()
        if name=='iteration-refusal':assert not reply['ok'] and 'GMRES failed' in reply['error'],reply;checks.append(name);continue
        assert reply['ok'],reply
        solution=reply['solution'];assert solution['true_scaled_relative_residual']<=1e-6
        for key,value in expected.items():
            actual=solution['input_impedance_ohm'] if key=='input_impedance_ohm' else solution['port'][key]
            if isinstance(actual,list):actual=complex(*actual)
            error=abs(actual-value);limit=bound*max(1.,abs(value));errors.append({'case':name,'value':key,'error':error,'bound':limit});assert error<=limit,errors[-1]
        assert not any(k in reply['postprocessing'] for k in ('fields','pattern','classification'))
        assert reply['diagnostics']['scientifically_qualified'] is False
        if method=='compressed':assert reply['diagnostics']['operator_spool']['closed'] and reply['diagnostics']['operator_spool']['complete'];assert reply['diagnostics']['gmres_exit_code']==0
        checks.append(name)
    save('ERRORS.json',errors);save('RESULT.json',{'status':'passed','checks':checks,'port_values':len(errors),'fields':0,'production_mesh':False,'scientifically_qualified':False});print(json.dumps({'status':'passed','checks':checks}))
if __name__=='__main__':main()
