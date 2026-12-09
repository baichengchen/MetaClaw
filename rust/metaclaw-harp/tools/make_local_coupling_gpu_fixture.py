"""Original CUDA-map scalar oracle; no device dispatch.

The fixture retains original NumPy preparation and exact CUDA terminal operand
promotion. It does not include exterior Yee/CPML updates, DFTs, or a physical mesh.
"""
import argparse
import json
import os
from pathlib import Path
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
# HARP-033: this generator reads the archived Python solver.
try:
    __import__('make_local_coupling512_fixture')
except ModuleNotFoundError as error:
    raise SystemExit(f'make_local_coupling_gpu_fixture.py needs the archived Python HARP solver ({error}); '
                     'restore it as described in docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md') from error
from make_local_coupling512_fixture import inputs


def make(c, g, loss, dt, basis, e, h, z, sources, explicits, compact):
    n = len(e); nh = len(h); rank = basis.shape[1]; gf = g.astype(np.float32)
    k = .25 * ((dt*c).T @ (dt*c)); load = dt*np.outer(g, g)/100
    a = np.eye(n)+k+load+np.diag(dt*loss/2)
    b = np.eye(n)+k-load-np.diag(dt*loss/2)
    ar = basis.T @ a @ basis
    old = np.linalg.solve(ar, basis.T @ b @ basis if compact else basis.T @ b)
    hm = np.linalg.solve(ar, .5*dt*basis.T @ c.T)
    sm = np.linalg.solve(ar, dt/50*basis.T @ gf.astype(float))
    result = dict(n=n, nh=nh, rank=rank, dt=dt, compact=compact,
        curl=c.ravel().tolist(), old_map=old.ravel().tolist(), h_map=hm.ravel().tolist(),
        source_map=sm.tolist(), basis=basis.ravel().tolist(), source_g=gf.tolist(),
        initial_e=e.tolist(), initial_h=h.tolist(), initial_z=z.tolist(), steps=[])
    for source, explicit in zip(sources, explicits):
        nz = np.empty(rank)
        state = z if compact else e.astype(float)
        for r in range(rank):
            value = 0.
            for j in range(len(state)): value += float(old[r,j])*float(state[j])
            for q in range(nh): value += float(hm[r,q])*(float(h[q])+float(explicit[q]))
            nz[r] = value + float(sm[r])*source
        ne = np.empty(n)
        for j in range(n):
            value = 0.
            for r in range(rank): value += float(basis[j,r])*float(nz[r])
            ne[j] = value
        he = explicit.copy()
        for q in range(nh):
            correction = 0.
            for j in range(n): correction += float(c[q,j])*(float(e[j])-float(ne[j]))
            he[q] = np.float32(he[q] + np.float32(.5*dt*correction))
        rounded = ne.astype(np.float32); voltage = 0.; oldv = 0.; cpu_v = 0.
        for j in range(n):
            voltage += float(gf[j])*float(rounded[j]); oldv += float(gf[j])*float(e[j])
            cpu_v += float(np.float32(gf[j]*rounded[j]))
        mid = .5*(voltage+oldv)
        result['steps'].append(dict(source=source, explicit_h=explicit.tolist(),
            e_bits=rounded.view(np.uint32).tolist(), h_bits=he.view(np.uint32).tolist(),
            unrounded_e=ne.tolist(), z=nz.tolist(), terminal=[voltage,mid,(source-mid)/50,source],
            cpu_terminal_product_voltage=cpu_v))
        e,h,z = rounded,he,nz
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    fixtures=Path(__file__).resolve().parents[1]/'tests/fixtures'
    small=json.loads((fixtures/'local-coupling-algebra-01.json').read_text(encoding='utf-8'))
    large=json.loads((fixtures/'local-coupling512-algebra-01.json').read_text(encoding='utf-8'))
    cases=[]
    for case in small['cases']:
        reduced=case['reduced']; n=case['n']; rank=case['rank'] if reduced else n
        cases.append(make(np.array(case['curl']).reshape(case['nh'],n),np.array(case['source']),
            np.array(case['loss']),case['dt'],np.array(case['basis']).reshape(n,rank) if reduced else np.eye(n),
            np.array(case['initial_e'],dtype=np.float32),np.array(case['initial_h'],dtype=np.float32),
            np.array(case['initial_z']) if reduced else np.zeros(n),
            [s['source'] for s in case['steps']], [np.array(s['explicit_h'],dtype=np.float32) for s in case['steps']],reduced))
    for case in large['cases']:
        c,g,loss,basis,e,h,z=inputs(); reduced=case['reduced']
        cases.append(make(c,g,loss,.0125,basis if reduced else np.eye(512),e,h,z if reduced else np.zeros(512),
            [s['source'] for s in case['steps']],[np.array(s['explicit_h'],dtype=np.float32) for s in case['steps']],reduced))
    result=dict(schema='metaclaw.local-cuda-algebra-oracle/1',native_dispatches=0,
        oracle='antenna.py CUDA congruence maps and antenna_cuda.cu scalar loop/cast transcription; no compiled original kernel claimed',
        numpy_version=np.__version__, cases=cases)
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,separators=(',',':'),allow_nan=False);f.write('\n')
    print(json.dumps(dict(path=str(a.out),bytes=a.out.stat().st_size,cases=len(cases))))


if __name__=='__main__':main()
