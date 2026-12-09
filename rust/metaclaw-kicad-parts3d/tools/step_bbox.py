"""Bounding boxes of KiCad 10's STEP models with OpenCASCADE (OCP), in parallel.

Usage: python step_bbox.py <3dmodels dir> <list of relative paths> <out.jsonl> [processes] [filter-regex]
Each output line: {"path", "min": [x,y,z], "max": [x,y,z], "ms", "error"}. Units mm (STEP files of the KiCad
library are in mm; the reader converts to mm). The box is BRepBndLib.AddOptimal (exact on the B-rep, no
triangulation). Nothing is written back to the model library.
"""
import json
import multiprocessing as mp
import os
import re
import sys
import time


def one(args):
    root, rel = args
    t0 = time.time()
    try:
        from OCP.STEPControl import STEPControl_Reader
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.Interface import Interface_Static
        Interface_Static.SetCVal_s('xstep.cascade.unit', 'MM')
        r = STEPControl_Reader()
        st = r.ReadFile(os.path.join(root, rel))
        if st != IFSelect_RetDone:
            return {'path': rel, 'error': f'read status {st}', 'ms': (time.time() - t0) * 1e3}
        r.TransferRoots()
        shape = r.OneShape()
        b = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, b, False, False)
        lo, hi = b.CornerMin(), b.CornerMax()
        x0, y0, z0, x1, y1, z1 = lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()
        return {'path': rel, 'min': [round(x0, 4), round(y0, 4), round(z0, 4)],
                'max': [round(x1, 4), round(y1, 4), round(z1, 4)], 'ms': round((time.time() - t0) * 1e3, 1)}
    except Exception as e:  # noqa: BLE001
        return {'path': rel, 'error': repr(e)[:200], 'ms': (time.time() - t0) * 1e3}


def main():
    root, lst, out = sys.argv[1], sys.argv[2], sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    pat = re.compile(sys.argv[5]) if len(sys.argv) > 5 else None
    rels = [l.strip() for l in open(lst, encoding='utf-8') if l.strip()]
    if pat:
        rels = [r for r in rels if pat.search(r)]
    done = set()
    if os.path.exists(out):
        for l in open(out, encoding='utf-8'):
            try:
                done.add(json.loads(l)['path'])
            except Exception:  # noqa: BLE001
                pass
    todo = [r for r in rels if r not in done]
    print('models', len(rels), 'to do', len(todo), flush=True)
    t0 = time.time()
    with mp.Pool(procs, maxtasksperchild=50) as pool, open(out, 'a', encoding='utf-8') as o:
        for i, res in enumerate(pool.imap_unordered(one, [(root, r) for r in todo], chunksize=2), 1):
            o.write(json.dumps(res) + '\n')
            if i % 250 == 0:
                o.flush()
                print(i, f'{time.time() - t0:.0f} s', flush=True)
    print('done', f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
