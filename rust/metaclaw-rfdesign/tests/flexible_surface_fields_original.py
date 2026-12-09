"""Original field/radiation operators on retained dense coefficients; zero solves."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from metaclaw_solvers.flexible_antenna import surface as s, quadrature as q
original_radiation = q.radiation_integrals
def radiation(*args, **kwargs):
    kwargs["use_native"] = False
    return original_radiation(*args, **kwargs)
s.radiation_integrals = radiation

def portable(v):
    if isinstance(v, np.ndarray):
        if np.iscomplexobj(v):
            return np.stack((v.real, v.imag), axis=-1).tolist()
        return v.tolist()
    if isinstance(v, dict): return {k: portable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [portable(x) for x in v]
    if isinstance(v, np.generic): return v.item()
    return v
def save(path, value):
    path.write_text(json.dumps(portable(value), indent=2, allow_nan=False) + "\n")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--retained", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    retained = Path(args.retained)
    epsilon = np.finfo(float).eps
    gamma = lambda n: n*epsilon/(1-n*epsilon)
    save(out / "PLAN.json", {"scope": "Original E/H and radiation using existing original dense coefficients",
        "fresh_linear_solves": 0, "original_optional_cpp": False, "curvatures": [-40, 0, 40],
        "formulations": ["trace", "direct_sheet"], "source_quadrature_order": 4,
        "angular_order": 16, "bound": "gamma(128 * triangles * order^4) * max(1, norm(original_array))",
        "bound_basis": "FP64 accumulation allowance for the original static/dynamic triangle terms and complex field sums; independent from physical qualification",
        "classification_exact": True, "invalid_mask_exact": True, "driver_timeout_seconds": 120})
    records = []; cases = []
    def compare(label, actual, expected, bound):
        a = np.asarray(actual); b = np.asarray(portable(expected))
        assert a.shape == b.shape, (label, a.shape, b.shape)
        if b.dtype.kind in "biuUS":
            assert np.array_equal(a, b), label
            records.append({"array": label, "count": b.size, "exact": True}); return
        # JSON null is exactly the recorded invalid-complex sample, never zero.
        a = a.astype(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), (label, "invalid mask")
        finite = np.isfinite(b)
        assert np.isfinite(a[finite]).all(), label
        error = float(np.max(np.abs(a[finite]-b[finite]), initial=0))
        scaled = float(np.max(np.abs(a[finite]-b[finite])/np.maximum(1.,np.abs(b[finite])),initial=0))
        allowance = bound*max(1.,float(np.linalg.norm(b[finite])))
        row = {"array":label,"count":b.size,"max_absolute":error,"max_normalized":scaled,"bound":allowance}
        records.append(row); save(out / "ARRAY_ERRORS.json",records)
        assert scaled <= allowance, row
    for bend in (-40.,0.,40.):
        config = {"curvature_m_inv":bend,"max_step_m":.02}
        d = s.compile_surface(**config)
        points = np.array([[x,.0013,z] for x in np.linspace(-.04,.04,5) for z in np.linspace(-.03,.03,5)])
        tri = d.basis.triangle_vertices_m[0]
        center = tri.mean(axis=0)
        points = np.vstack((points,center,center-d.basis.normals[0]*1e-6,center+d.basis.normals[0]*2e-9))
        valid,reasons = s.classify_observations(d.basis,points)
        for form in ("trace","direct_sheet"):
            name = f"fields-{bend:g}-{form}"
            retained_file = retained / f"dense-{bend:g}-{form}-original.npz"
            with np.load(retained_file, allow_pickle=False) as saved:
                coefficients = saved["coefficients"].copy()
            nc,nd = len(d.conductor_basis_indices),d.basis.count
            electric = coefficients[nc:nc+nd].copy(); electric[d.conductor_basis_indices] += coefficients[:nc]
            magnetic = coefficients[nc+nd:]
            request = {"action":"fields","config":config,"points":points.tolist(),"order":4,
                       "angular_order":16,"electric":portable(electric),"magnetic":portable(magnetic)}
            save(out / (name+"-request.json"),request)
            start=time.perf_counter()
            proc=subprocess.run([args.driver],input=json.dumps(request)+"\n",text=True,capture_output=True,timeout=120,check=True)
            (out/(name+"-stderr.log")).write_text(proc.stderr)
            reply=json.loads(proc.stdout); save(out/(name+"-rust.json"),reply); assert reply["ok"],reply
            rust_seconds=time.perf_counter()-start; got=reply["value"]
            e,h=s.evaluate_fields(d.basis,electric,magnetic,points,quadrature_order=4,valid_mask=valid)
            pattern=s.radiation_pattern(d.basis,electric,magnetic,angular_order=16,quadrature_order=4)
            np.savez(out/(name+"-original.npz"),electric=e,magnetic=h,valid=valid,reasons=reasons,**pattern)
            bound=gamma(128*len(d.basis.triangles)*4**4)
            compare(name+".valid",got["classification"]["valid"],valid,bound)
            compare(name+".reasons",got["classification"]["reasons"],reasons,bound)
            compare(name+".electric",got["fields"]["electric_v_m"],e,bound)
            compare(name+".magnetic",got["fields"]["magnetic_a_m"],h,bound)
            for key,value in pattern.items(): compare(name+".pattern."+key,got["pattern"][key],value,bound)
            cases.append({"case":name,"retained_coefficients":str(retained_file),"triangles":len(d.basis.triangles),"points":len(points),"directions":len(pattern["directions"]),"rust_seconds":rust_seconds})
    save(out/"ARRAY_ERRORS.json",records)
    save(out/"RESULT.json",{"passed":True,"cases":cases,"arrays":len(records),"values":sum(r["count"] for r in records),"fresh_linear_solves":0,"runtime_dispatches":0,"scientifically_qualified":False})
    print(json.dumps({"passed":True,"cases":len(cases),"arrays":len(records),"fresh_linear_solves":0}))
if __name__ == "__main__": main()
