"""Original Filter Studio search oracle for the Rust port (bounded; no vendor solver, no HFSS, no hardware).

Usage: python filter-search-original.py <output-dir>

Runs the canonical engine (python/simulation/filterlib/branched_studio.py, hydra_pcb.py, parallel_paths.py,
branched.py) in the pinned environment and writes one JSON file per case plus INDEX.json:

* ``search``: ``run_search`` with ``branched_studio.time`` replaced by a frozen clock (``monotonic()`` is always
  0.0), so every wall-clock decision is decided by the generation budget and the run is reproducible; a stop case
  sets the ``threading.Event`` from inside the progress callback after a fixed number of events;
* ``seed``: ``evaluate(spec, None)`` seed candidates (including the Hydra matrix rows);
* ``hydra_targets`` / ``hydra_seed_design``: ``hydra_pcb.circuit_targets`` + ``hydra_pcb_targets`` and
  ``hydra_pcb.seed_design`` for the recorded requirement on the retained drawable graph, and one non-retained
  graph that exercises the multi-start fit;
* ``normalize_search``: ``_normalize_search`` outputs and rejection messages;
* ``rng`` and ``lsq``: reference draws of ``np.random.default_rng`` and ``scipy.optimize.least_squares`` results
  consumed by the Rust unit tests of ``src/filter/search/{rng,lsq}.rs``.

Consumers: ``tests/filter_search.rs::original_python_search_differential`` and the ignored unit tests in
``src/filter/search``, all reading ``METACLAW_FILTER_SEARCH_ORACLE`` (this output directory).
"""
from __future__ import annotations

import copy
import json
import math
from numbers import Integral, Real
from pathlib import Path
import sys
import threading

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "python" / "simulation"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from filterlib import branched_studio as studio  # noqa: E402
from filterlib import hydra_pcb  # noqa: E402


class FrozenClock:
    """Replaces the ``time`` module inside branched_studio: ``monotonic()`` never advances."""

    @staticmethod
    def monotonic() -> float:
        return 0.0


def json_safe(value):
    """Same projection as simulation.filter_studio_service._json_safe (numpy scalars and arrays included)."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def small_cascade():
    return {"f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 41,
            "topology": {"kind": "cascade", "resonators_per_path": [2]},
            "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                     "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}}


def two_path_worst():
    spec = small_cascade()
    spec["topology"] = {"kind": "parallel_paths", "paths": 2, "resonators_per_path": [2, 2],
                        "min_path_power_fraction": 0.1}
    spec["robustness"] = {"mode": "worst_case", "corners": [{"er_delta": -0.05}, {"etch_mm": 0.013}]}
    return spec


def two_path_nominal():
    spec = two_path_worst()
    spec.pop("robustness")
    return spec


def candidate_view(c):
    return {k: c.get(k) for k in ("id", "label", "fitness", "mask_margin_db", "feasible", "design")}


def result_view(result):
    view = {k: result.get(k) for k in ("schema", "status", "evaluations", "job_evaluations", "objective",
                                       "history", "search", "controls_budget_complete")}
    view["candidates"] = [candidate_view(c) for c in result["candidates"]]
    view["best"] = candidate_view(result["best"])
    view["controls"] = [dict(candidate_view(c), budget_complete=c.get("budget_complete"),
                             control_label=c.get("label")) for c in result["controls"]]
    view["control_runs"] = [{k: r.get(k) for k in ("label", "evaluations", "status", "network_solves",
                                                   "objective_mode")} for r in result["control_runs"]]
    return view


def event_view(event):
    best = event.get("best")
    return {"generation": event.get("generation"), "evaluations": event.get("evaluations"),
            "phase": event.get("phase"), "grid": event.get("grid"), "best_fitness": event.get("best_fitness"),
            "feasible_fraction": event.get("feasible_fraction"), "job_evaluations": event.get("job_evaluations"),
            "control_index": event.get("control_index"), "control_count": event.get("control_count"),
            "best_id": None if best is None else best.get("id"),
            "best_candidate_fitness": None if best is None else best.get("fitness")}


def run_frozen(spec, search, stop_after_events=None):
    events = []
    stop = threading.Event()

    def progress(event):
        events.append(event_view(event))
        if stop_after_events is not None and len(events) >= stop_after_events:
            stop.set()

    original = studio.time
    studio.time = FrozenClock()
    try:
        result = studio.run_search(spec, search, progress, stop)
    finally:
        studio.time = original
    return {"result": result_view(result), "trace": events}


def search_cases():
    return [
        ("search-cascade", small_cascade(), {"population": 8, "generations": 3, "max_seconds": 5, "seed": 7}, None),
        ("search-two-path-worst-case", two_path_worst(), {"population": 8, "generations": 2, "max_seconds": 5,
                                                          "seed": 3}, None),
        ("search-stop-after-first-event", small_cascade(), {"population": 8, "generations": 3, "max_seconds": 5,
                                                            "seed": 7}, 1),
        ("search-controls", two_path_nominal(), {"population": 8, "generations": 1, "max_seconds": 5, "seed": 5,
                                                 "include_controls": True}, None),
    ]


def _design_differences(a, b, prefix, out):
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            out.append({"path": f"{prefix}.{key}", "abs": None})
            continue
        d = abs(float(a[key]) - float(b[key]))
        item = {"path": f"{prefix}.{key}", "abs": d}
        if key.endswith("phase_deg"):
            item["unit_cube"] = d / 360.0
        out.append(item)


def sensitivity(out: Path, names) -> None:
    """Original-only measurement: rerun a search case with every polish residual scaled by (1 + 2**-52).

    That is a perturbation of the size of one rounding error.  The resulting differences between the two original
    runs measure how strongly the source's own polish amplifies rounding (no fixture is rewritten)."""
    cases = {c[0]: c for c in search_cases()}
    original = studio._polish_residuals

    def perturbed(ctx, U, target):
        return original(ctx, U, target) * (1.0 + 2.0 ** -52)

    for name in names:
        _, spec, search, stop_after = cases[name]
        base = run_frozen(spec, search, stop_after)
        studio._polish_residuals = perturbed
        try:
            alt = run_frozen(spec, search, stop_after)
        finally:
            studio._polish_residuals = original
        diffs = []
        for i, (a, b) in enumerate(zip(base["result"]["candidates"], alt["result"]["candidates"])):
            _design_differences(a["design"], b["design"], f"candidates[{i}].design", diffs)
            for key in ("fitness", "mask_margin_db"):
                diffs.append({"path": f"candidates[{i}].{key}", "abs": abs(float(a[key]) - float(b[key]))})
        finite = [d for d in diffs if d["abs"] is not None]
        worst = max(finite, key=lambda d: d["abs"]) if finite else None
        doc = {"case": name, "perturbation": "polish residuals x (1 + 2**-52)", "numpy": np.__version__,
               "scipy": scipy.__version__, "worst": worst,
               "evaluations": [base["result"]["evaluations"], alt["result"]["evaluations"]],
               "differences": sorted(finite, key=lambda d: -d["abs"])[:20]}
        (out / f"SENSITIVITY-{name}.json").write_text(json.dumps(json_safe(doc), indent=1) + "\n", encoding="utf-8")
        print(json.dumps(json_safe({"case": name, "worst": worst})))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[2] == "--sensitivity":
        sensitivity(out, sys.argv[3:] or ["search-controls"])
        return
    index = []

    def write(name, kind, payload):
        payload = dict(payload, name=name, kind=kind)
        (out / f"{name}.json").write_text(json.dumps(json_safe(payload), indent=1) + "\n", encoding="utf-8")
        index.append({"name": name, "kind": kind})

    # normalize_search
    for name, search in [("defaults", {}), ("null", None), ("explicit", {"population": 16, "generations": 5,
                                                                          "max_seconds": 30, "seed": 9,
                                                                          "include_controls": True}),
                         ("bad-key", {"pop": 8}), ("bad-controls", {"include_controls": 1}),
                         ("bad-population", {"population": 4}), ("bad-seconds", {"max_seconds": 0.5}),
                         ("bad-type", [1])]:
        try:
            write(f"normalize-search-{name}", "normalize_search", {"input": search, "output": studio._normalize_search(search)})
        except studio.StudioSpecError as exc:
            write(f"normalize-search-{name}", "normalize_search", {"input": search, "error": str(exc)})

    # Frozen-clock searches (small population and generation budgets).
    for name, spec, search, stop_after in search_cases():
        write(name, "search", {"input": {"spec": spec, "search": search, "stop_after_events": stop_after},
                               "output": run_frozen(spec, search, stop_after)})

    # Seed candidates (evaluate(spec, None)).
    hydra_spec = hydra_pcb.studio_spec()
    for name, spec in [("seed-cascade", small_cascade()), ("seed-two-path-worst-case", two_path_worst()),
                       ("seed-hydra", hydra_spec)]:
        cand = studio.evaluate(spec, None)
        write(name, "seed", {"input": {"spec": spec}, "output": dict(candidate_view(cand), s21_db=cand["s21_db"])})

    # Hydra circuit targets: the recorded requirement on the retained graph, and a non-retained graph.
    hint = hydra_spec["seed"]
    alt_spec = copy.deepcopy(hydra_spec)
    alt_spec["topology"]["cross_couplings"] = [{"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 1}}]
    alt_spec = studio.normalize_spec(alt_spec)
    for name, spec in [("hydra-targets-retained", hydra_spec), ("hydra-targets-single-cross", alt_spec)]:
        result = hydra_pcb.circuit_targets(hint["f0_hz"], hint["bw_hz"], hint["return_loss_db"], hint["tx_zeros"],
                                           spec["topology"]["cross_couplings"])
        targets = hydra_pcb.hydra_pcb_targets(result, hint["f0_hz"], hint["bw_hz"])
        write(name, "hydra_targets", {"input": {"spec": spec},
                                      "output": {"matrix": np.asarray(result.M).tolist(),
                                                 "residual": float(result.fit.residual),
                                                 "circuit_exact": bool(result.fit.exact),
                                                 "paths": targets["paths"],
                                                 "cross_couplings": targets["cross_couplings"]}})
    for scale_index in range(3):
        write(f"hydra-seed-design-{scale_index}", "hydra_seed_design",
              {"input": {"spec": hydra_spec, "scale_index": scale_index},
               "output": hydra_pcb.seed_design(hydra_spec, scale_index)})

    # NumPy Generator reference draws (one generator, in this order).
    rng = np.random.default_rng(12345)
    draws = {"random": rng.random(), "integers_0_10": rng.integers(0, 10, 3).tolist(),
             "normal": rng.normal(0.25, 3.0, 4).tolist(), "standard_cauchy": rng.standard_cauchy(3).tolist(),
             "uniform": rng.uniform(-1.5, 2.5, 3).tolist(), "integers_0_7": rng.integers(0, 7, 5).tolist(),
             "random_2": rng.random(2).tolist(), "integers_0_300": rng.integers(0, 300, 4).tolist()}
    write("rng-default-rng-12345", "rng", {"input": {"seed": 12345}, "output": draws})

    # SciPy least_squares references (Rosenbrock; the TRF call mirrors _polish's options).
    def fun(x):
        return np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]])

    def jac(x):
        return np.array([[-20 * x[0], 10.0], [-1.0, 0.0]])

    trf = least_squares(fun, np.array([2.0, 2.0]), jac=jac, bounds=([-np.inf, 1.5], np.inf), x_scale="jac",
                        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=60)
    lm = least_squares(fun, np.array([2.0, 2.0]), jac=jac, method="lm", ftol=1e-14, xtol=1e-14, gtol=1e-14,
                       max_nfev=400)
    for name, res in [("lsq-trf-rosenbrock-bounded", trf), ("lsq-lm-rosenbrock", lm)]:
        write(name, "lsq", {"input": {"x0": [2.0, 2.0]},
                            "output": {"x": res.x.tolist(), "cost": float(res.cost), "nfev": int(res.nfev),
                                       "status": int(res.status), "fun": res.fun.tolist()}})

    (out / "INDEX.json").write_text(json.dumps({"cases": index, "studio": studio.STUDIO_VERSION,
                                                "numpy": np.__version__, "scipy": scipy.__version__,
                                                "clock": "frozen (branched_studio.time.monotonic() == 0.0)",
                                                "native_jobs": 0}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(index), "numpy": np.__version__, "scipy": scipy.__version__}))


if __name__ == "__main__":
    main()
