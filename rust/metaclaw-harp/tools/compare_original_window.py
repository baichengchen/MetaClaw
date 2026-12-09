"""Compare unchanged required finite-window outputs; no solves or fitting."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path);p.add_argument('rust',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    original=json.loads(a.original.read_text(encoding='utf-8'));rust=json.loads(a.rust.read_text(encoding='utf-8'))
    assert original['passed'] and rust['passed'] and len(original['rows'])==len(rust['rows'])==4
    records=[];passed=True
    for index,(reference,candidate) in enumerate(zip(original['rows'],rust['rows'])):
        assert reference['width_mm']==candidate['width_mm']
        assert reference['fresh_solve_count']==candidate['fresh_solve_count']==index+1
        differences={}
        for key in ('frequencies_hz','impedance_pole','excitation_valid'):
            assert reference[key]==candidate[key],key
        for key in ('source_voltage','voltage','current','s11','impedance_ohm'):
            ref=reference[key];got=candidate[key]
            if key=='impedance_ohm':
                selected=[i for i,pole in enumerate(reference['impedance_pole']) if not pole]
                ref=[ref[i] for i in selected];got=[got[i] for i in selected]
            x=np.asarray(ref,dtype=np.float64);y=np.asarray(got,dtype=np.float64)
            if not len(x):error=0.
            else:
                x=x[:,0]+1j*x[:,1];y=y[:,0]+1j*y[:,1]
                error=float(np.max(np.abs(y-x))/max(float(np.max(np.abs(x))),np.finfo(float).tiny))
            differences[key]=error;passed &= error<=2e-11
        records.append(dict(width_mm=reference['width_mm'],relative_to_reference_peak=differences,original_timings_s=reference['timings_s'],rust_timings_s=candidate['timings_s']))
    for key in ('source_voltage','voltage','current','s11','impedance_ohm','impedance_pole','excitation_valid'):
        assert rust['rows'][0][key]==rust['rows'][1][key],key
    assert rust['rows'][1]['factor_cache_hit']
    result=dict(passed=bool(passed),threshold=2e-11,threshold_origin='unchanged whole_device_window original fixture comparison',records=records,
                exact_fresh_repeat=True,all_eight_required_arrays_compared=True,new_full_grid_steps=0,gpu_calls=0,
                physical_convergence='not_established',scope='software differential over identical retained coefficients/source/window; no physical or performance ranking')
    with a.output.open('x',encoding='utf-8') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(dict(passed=bool(passed),maximum_error=max(max(r['relative_to_reference_peak'].values()) for r in records))))
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':main()
