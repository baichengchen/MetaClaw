"""Read-only comparison of actual general worker outputs to original CPU runs.

Uses retained independent original factors for local modes, the complete three-
frequency source roster, and the original requested exterior field subset.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path,required=True)
    args=parser.parse_args(); root=args.evidence.resolve()
    origins=[root/'original-cpu-f0-01',root/'original-cpu-01',root/'original-cpu-f2-01']
    rows=[]
    def z(v): return v[...,0]+1j*v[...,1]
    for mode, filename in [('direct','rust-direct.npz'),('hybrid','original-hybrid.npz'),('hybrid_response','original-reduced.npz')]:
        originals=[]; field=None
        for index,origin in enumerate(origins):
            with np.load(origin/filename,allow_pickle=False) as raw:
                originals.append(z(raw['dft'])[0])
                if index==1:field=z(raw['obs_dft'])[:,0]
        ports=np.array(originals)
        s11=(ports[:,0]-50*ports[:,1])/(ports[:,0]+50*ports[:,1])
        field_peak=field/ports[1,2]*20
        path=root/'native-02/session/first'/('qualification-'+mode)
        with np.load(path/'native.npz',allow_pickle=False) as raw,np.load(path/'payload.npz',allow_pickle=False) as output:
            serror=float(np.max(abs(output['s11']-s11)))
            raw_errors=[]; normalized=[]
            for ids in (slice(0,3),slice(3,6)):
                raw_errors.append(float(np.linalg.norm(raw['field_raw_dft'][ids,0]-field[ids])/max(np.linalg.norm(field[ids]),np.finfo(float).tiny)))
                normalized.append(float(np.linalg.norm(output['field_peak'][0,ids,0]-field_peak[ids])/max(np.linalg.norm(field_peak[ids]),np.finfo(float).tiny)))
            port_error=float(np.linalg.norm(raw['port_dft']-ports)/np.linalg.norm(ports))
            rows.append(dict(mode=mode,s11_complex_max=serror,raw_E_H_relative=raw_errors,normalized_E_H_relative=normalized,port_dft_relative=port_error,
                             passed=max(serror,port_error,*raw_errors,*normalized)<=1e-6))
    result=dict(status='pass' if all(r['passed'] for r in rows) else 'fail',rows=rows,
                threshold=1e-6,scope='complete general RF roster and sparse source-normalized E/H; original compiled CPU independent local factors versus Rust CUDA',
                physical_accuracy_qualified=False,new_native_dispatches=0)
    (root/'ORIGINAL_OUTPUT_COMPARISON.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='pass' else 1


if __name__=='__main__':raise SystemExit(main())
