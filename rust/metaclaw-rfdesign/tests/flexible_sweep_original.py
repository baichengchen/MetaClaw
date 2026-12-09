"""Three actual original/Rust port samples; no fields, radiation or qualification."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.owned_process import WindowsOwnedProcess
from metaclaw_solvers.flexible_antenna.frequency_sweep import solve_wire_port
from metaclaw_solvers.flexible_antenna import wire

def portable(x):
    if isinstance(x,dict):return {k:portable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [portable(v) for v in x]
    if isinstance(x,np.ndarray):return portable(x.tolist())
    if isinstance(x,complex):return [x.real,x.imag]
    if isinstance(x,np.generic):return x.item()
    return x
def save(p,v):p.write_text(json.dumps(portable(v),indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--driver',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    req=[{'curvature_m_inv':0.,'frequency_hz':f} for f in (1e9,2.4e9,4e9)]
    save(out/'PLAN.json',{'requests':req,'fresh_solves_per_implementation':3,'threads':1,'response_bound':'32*max(1,cond2(original_operator))*gamma(16*n)*max(1,abs(reference))','actual_residual_gate':1e-8,'fields':False,'radiation':False,'qualification':False,'timeout_s':120,'rust_job_memory_limit_bytes':256<<20})
    stdin=out/'requests.jsonl';stdin.write_text(''.join(json.dumps(v)+'\n' for v in req),encoding='utf-8')
    begin=time.perf_counter()
    with stdin.open('rb') as i,(out/'rust.stdout').open('wb') as o,(out/'rust.stderr').open('wb') as e:
        p=WindowsOwnedProcess([args.driver],cwd=out,stdin=i,stdout=o,stderr=e,env=os.environ.copy(),max_memory_bytes=256<<20)
        save(out/'OWNER.json',{'pid':p.pid,'birth':p.creation_time(),'executable':args.driver})
        try:code=p.wait(120)
        except subprocess.TimeoutExpired:p.terminate();code=p.wait(5);raise
        finally:
            deadline=time.monotonic()+3
            while p.tree_status()['active_processes'] and time.monotonic()<deadline:time.sleep(.01)
            tree=p.tree_status();usage=p.resource_usage();p.close();save(out/'CLEANUP.json',{'tree':tree,'usage':usage})
    assert code==0 and tree['active_processes']==0
    rust=[json.loads(line) for line in (out/'rust.stdout').read_text(encoding='utf-8').splitlines()];assert len(rust)==3
    rust_wall=time.perf_counter()-begin;rows=[]
    for index,request in enumerate(req):
        captured={};assemble=wire.assemble_wire_operator
        def tap(*a,**kw):
            value=assemble(*a,**kw);captured['operator']=value[0];return value
        wire.assemble_wire_operator=tap
        try:original=solve_wire_port(**request)
        finally:wire.assemble_wire_operator=assemble
        assert rust[index]['ok'],rust[index];actual=rust[index]['value']
        save(out/f'original-{index}.json',original);save(out/f'rust-{index}.json',actual)
        np.save(out/f'operator-original-{index}.npy',captured['operator'],allow_pickle=False)
        n=len(captured['operator']);condition=float(np.linalg.cond(captured['operator']));eps=np.finfo(float).eps;gamma=16*n*eps/(1-16*n*eps);bound=32*max(1.,condition)*gamma
        errors={}
        for key in ('voltage_v','current_a','z_in_ohm','s11','accepted_power_w'):
            reference=original[key];value=complex(*actual[key]) if isinstance(actual[key],list) else actual[key]
            error=abs(value-reference)/max(1.,abs(reference));errors[key]={'scaled_absolute_error':float(error),'bound':bound,'pass':bool(error<=bound)}
        assert original['true_relative_residual']<=1e-8 and actual['true_relative_residual']<=1e-8
        rows.append({'frequency_hz':request['frequency_hz'],'curvature_m_inv':0.,'unknowns':n,'condition2':condition,'errors':errors,'original_residual':original['true_relative_residual'],'rust_residual':actual['true_relative_residual'],'original_total_s':original['diagnostics']['total_s'],'rust_total_s':actual['diagnostics']['total_s']})
    result={'status':'PASS' if all(v['pass'] for r in rows for v in r['errors'].values()) else 'FAIL','rows':rows,'rust_process_wall_s':rust_wall,'qualification':False,'no_fields_or_radiation':True};save(out/'RESULT.json',result);print(json.dumps(result),flush=True)
    return 0 if result['status']=='PASS' else 1
if __name__=='__main__':sys.exit(main())
