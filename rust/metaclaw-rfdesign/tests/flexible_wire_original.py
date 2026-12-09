"""Bounded CPU differential against the original wire numerical owner.

Three real dense solves per implementation (flat and both maximum bends), no
runtime jobs, GPU, vendor solver or qualification promotion. Invalid masks,
complex currents, complete radiation grids and observer vectors remain visible.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from metaclaw_solvers.flexible_antenna import wire

def portable(v):
    if isinstance(v, np.ndarray):
        if np.iscomplexobj(v):
            return portable(np.stack((v.real, v.imag), axis=-1))
        return portable(v.tolist())
    if isinstance(v, (complex, np.complexfloating)):
        return portable([v.real, v.imag])
    if isinstance(v, dict):
        return {k: portable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [portable(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    return v

def save(path, value):
    path.write_text(json.dumps(portable(value), indent=2, allow_nan=False) + "\n")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    epsilon = np.finfo(float).eps
    # Declared before execution: summation/LU error envelope. It is not a
    # relaxation of either implementation's actual residual/quadrature gates.
    gamma = lambda n: n * epsilon / (1 - n * epsilon)
    save(out / "PLAN.json", {
        "curvatures_m_inv": [-40, 0, 40], "max_step_m": 0.0005,
        "actual_core_solves_per_implementation": 3,
        "additional_rust_assemblies": 3,
        "driver_timeout_seconds": 120, "blas_threads": 2,
        "operator_bound": "gamma(32 * 256^2) * max(1, Frobenius norm)",
        "response_bound": "32 * max(1, cond_2(Z)) * gamma(16 * unknown_count) * max(1, absolute reference value)",
        "geometry_bound": "64 * FP64 epsilon * max(1, absolute reference value)",
        "actual_residual_gate": 1e-8, "quadrature_rtol": 1e-6,
        "no_independent_qualification": True,
    })
    points = np.array([[x, y, z] for x in [-.04, -.012, 0, .012, .04]
                       for y, z in [(0, .02), (.007, -.01), (0, 0), (0, .00025), (0, .000251)]])
    requests = []
    for q in [-40., 0., 40.]:
        config = {"curvature_m_inv": q}
        requests += [{"action": "operator", "config": config},
                     {"action": "solve", "config": config, "points": points.tolist()}]
    refused = [
        {"action": "mesh", "config": {"curvature_m_inv": 41}},
        {"action": "mesh", "config": {"max_step_m": .0001}},
        {"action": "mesh", "config": {"max_step_m": .0011}},
        {"action": "mesh", "config": {"radius_m": .00006}},
        {"action": "mesh", "config": {"curvature_m_inv": 40, "max_step_m": .0004}},
        {"config": {"frequency_hz": 2.5e9}},
        {"config": {"field_clearance_radii": 4.9}},
        {"config": {}, "cancel": True},
    ]
    requests += refused
    save(out / "REQUESTS.json", requests)
    start = time.monotonic()
    run = subprocess.run([args.driver], input="".join(json.dumps(r) + "\n" for r in requests),
                         text=True, capture_output=True, timeout=120, check=False)
    (out / "driver.stdout.jsonl").write_text(run.stdout)
    (out / "driver.stderr.log").write_text(run.stderr)
    assert run.returncode == 0, run.stderr
    replies = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(replies) == len(requests)
    assert all(not r["ok"] for r in replies[6:])
    all_cases = []
    for case, q in enumerate([-40., 0., 40.]):
        assert replies[2*case]["ok"] and replies[2*case+1]["ok"], replies[2*case:2*case+2]
        directory = out / f"case{case}"
        directory.mkdir()
        captured = {}
        original_assemble = wire.assemble_wire_operator
        def assemble(*args, **kwargs):
            value = original_assemble(*args, **kwargs)
            captured["operator"] = value[0]
            return value
        wire.assemble_wire_operator = assemble
        try:
            original = wire.solve_wire(q, points)
        finally:
            wire.assemble_wire_operator = original_assemble
        result = replies[2*case+1]["value"]
        save(directory / "ORIGINAL.json", original)
        save(directory / "RUST.json", result)
        z = captured["operator"]
        n = len(z)
        rust_z = np.array(replies[2*case]["value"]["operator"])
        rust_z = (rust_z[:, 0] + 1j*rust_z[:, 1]).reshape(n, n)
        save(directory / "OPERATOR_ORIGINAL.json", z)
        save(directory / "OPERATOR_RUST.json", rust_z)
        error = np.linalg.norm(rust_z-z)
        operator_bound = gamma(32*256**2)*max(1, np.linalg.norm(z))
        assert error <= operator_bound, (q, error, operator_bound)
        condition = np.linalg.cond(z)
        response_bound = 32 * max(1, condition) * gamma(16*n)
        checks = {}
        original_json = portable(original)
        def compare(a, b, path, bound):
            if isinstance(b, (bool, str)) or b is None:
                assert a == b, (path, a, b)
            elif isinstance(b, (float, int)):
                assert isinstance(a, (int, float)) and math.isfinite(a), (path, a)
                absolute = abs(a-b)
                normalized = absolute/max(1, abs(b))
                group = path.split("[")[0]
                prior = checks.setdefault(group, {"values": 0, "max_absolute": 0., "max_normalized": 0., "bound": bound})
                prior["values"] += 1
                prior["max_absolute"] = max(prior["max_absolute"], absolute)
                prior["max_normalized"] = max(prior["max_normalized"], normalized)
                assert normalized <= bound, (path, a, b, normalized, bound)
            elif isinstance(b, list):
                assert len(a) == len(b), path
                for i, (x, y) in enumerate(zip(a, b)):
                    compare(x, y, f"{path}[{i}]", bound)
            elif isinstance(b, dict):
                for key, value in b.items():
                    compare(a[key], value, f"{path}.{key}", bound)
        geometry_keys = {"nodes_m", "material_u_m", "segments", "source_segments", "segment_lengths_m", "source_weights", "points_m"}
        for key, value in original_json.items():
            if key in ("diagnostics", "timings_s"):
                continue
            compare(result[key], value, key, 64*epsilon if key in geometry_keys else response_bound)
        oq = original["diagnostics"]["quadrature"]
        rq = result["diagnostics"]["quadrature"]
        for key in ("policy", "pair_count", "unresolved_pairs", "pairs_accepted_at_order", "operator_bytes", "quadrature_rtol", "quadrature_atol_ohm"):
            assert rq[key] == oq[key], (key, rq[key], oq[key])
        assert rq["max_accepted_error_over_tolerance"] <= 1
        for actual in (original["diagnostics"], result["diagnostics"]):
            assert actual["actual_operator_relative_residual"] <= 1e-8
            assert actual["independent_qualification"] == "NOT_ESTABLISHED_BY_THIS_SOLVE"
        assert result["diagnostics"]["passive_port"] == original["diagnostics"]["passive_port"]
        receipt = {"curvature_m_inv": q, "unknowns": n, "condition_2": condition,
                   "operator_frobenius_difference": error, "operator_bound": operator_bound,
                   "response_bound": response_bound, "raw_array_errors": checks,
                   "original_residual": original["diagnostics"]["actual_operator_relative_residual"],
                   "rust_residual": result["diagnostics"]["actual_operator_relative_residual"]}
        save(directory / "RESULT.json", receipt)
        all_cases.append(receipt)
    save(out / "RESULT.json", {"passed": True, "cases": all_cases, "refusals": len(refused),
                              "elapsed_seconds": time.monotonic()-start,
                              "runtime_jobs": 0, "gpu_jobs": 0, "model_calls": 0,
                              "scientific_qualification": "not established by this source differential"})
    print(json.dumps({"passed": True, "cases": len(all_cases), "refusals": len(refused)}))

if __name__ == "__main__":
    main()
