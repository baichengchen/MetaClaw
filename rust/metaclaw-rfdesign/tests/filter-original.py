"""Original Filter Studio oracle for the Rust port (bounded; no search, no vendor solver).

Usage: python filter-original.py <output-dir>

Runs the canonical engine (python/simulation/filterlib/branched_studio.py on branched_network.py) in the
pinned repository environment and writes one JSON file per case plus INDEX.json:

* ``normalize``: ``normalize_spec`` outputs for valid specs and the exact rejection messages for invalid ones;
* ``evaluate``: ``evaluate(spec, design)`` candidates (explicit retained designs, seed designs with
  ``design=None``) and the exact rejection messages for invalid designs;
* ``presets``: the full ``presets()`` document.

Candidates are projected through the same wire rule as ``filter_studio_service._json_safe`` (non-finite numbers
become null).  The Rust consumer is ``tests/filter.rs::original_python_filter_differential`` (ignored unless
``METACLAW_FILTER_ORACLE`` points at this output directory).
"""
from __future__ import annotations

import copy
import json
import math
from numbers import Integral, Real
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "python" / "simulation"))

from filterlib import branched_studio as studio  # noqa: E402

ARTIFACT = REPO / studio.HEADLINE_ARTIFACT


def json_safe(value):
    """Same projection as simulation.filter_studio_service._json_safe."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def small_cascade():
    return {"f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 61,
            "topology": {"kind": "cascade", "resonators_per_path": [3]},
            "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                     "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}}


def two_path_fixed():
    spec = small_cascade()
    spec["topology"] = {"kind": "parallel_paths", "paths": 2, "resonators_per_path": [2, 2],
                        "divider": {"mode": "fixed", "split_percent": [40, 60]},
                        "phase": {"mode": "fixed", "deg": [0, 180]}, "min_path_power_fraction": 0.1}
    spec["mask"]["passbands"][0]["max_group_delay_ripple_ns"] = 5.0
    spec["mask"]["passbands"][0]["max_dissipated_fraction"] = 0.5
    spec["robustness"] = {"mode": "worst_case", "corners": [{"label": "thin board", "h_fraction": -0.05},
                                                            {"er_delta": 0.05, "etch_mm": 0.013}]}
    return spec


def pla_cross():
    return copy.deepcopy(studio._pla_spec())


def invalid_specs(base):
    cases = []

    def bad(name, mutate):
        spec = copy.deepcopy(base)
        mutate(spec)
        cases.append((name, spec))

    bad("unknown-field", lambda s: s.update(extra=1))
    bad("bad-schema", lambda s: s.update(schema="x"))
    bad("start-low", lambda s: s.update(f_start_hz=1e8))
    bad("stop-not-above", lambda s: s.update(f_stop_hz=s["f_start_hz"]))
    bad("ratio", lambda s: s.update(f_stop_hz=s["f_start_hz"] * 2.5))
    bad("points-float", lambda s: s.update(points=60.5))
    bad("points-bool", lambda s: s.update(points=True))
    bad("points-range", lambda s: s.update(points=5000))
    bad("z0-string", lambda s: s.update(z0_ohm="fifty"))
    bad("substrate-custom", lambda s: s.update(substrate={"id": "mine", "er": 3.0}))
    bad("substrate-thick", lambda s: s.update(substrate={"er": 3.0, "h_mm": 0.1, "tan_d": 0.001, "t_um": 20.0}))
    bad("substrate-tall", lambda s: s.update(substrate={"er": 3.0, "h_mm": 2.0, "tan_d": 0.001, "t_um": 35.0}))
    bad("kind", lambda s: s["topology"].update(kind="mesh"))
    bad("cascade-paths", lambda s: s["topology"].update(paths=2))
    bad("rpp", lambda s: s["topology"].update(resonators_per_path=[3, 3]))
    bad("rpp-range", lambda s: s["topology"].update(resonators_per_path=[13]))
    bad("cross-on-cascade", lambda s: s["topology"].update(
        cross_couplings=[{"a": {"path": 0, "resonator": 0}, "b": {"path": 0, "resonator": 1}}]))
    bad("no-passband", lambda s: s["mask"].update(passbands=[]))
    bad("overlap", lambda s: s["mask"]["stopbands"].append({"start_hz": 2.45e9, "stop_hz": 2.6e9}))
    bad("band-order", lambda s: s["mask"]["passbands"][0].update(stop_hz=2.3e9))
    bad("dissipation-range", lambda s: s["mask"]["passbands"][0].update(max_dissipated_fraction=1.5))
    bad("robustness-mode", lambda s: s.update(robustness={"mode": "best"}))
    bad("robustness-corners", lambda s: s.update(robustness={"mode": "worst_case", "corners": []}))
    bad("robustness-label", lambda s: s.update(robustness={"corners": [{"label": " "}]}))
    bad("robustness-er", lambda s: s.update(robustness={"corners": [{"er_delta": 0.9}]}))
    bad("seed-kind", lambda s: s.update(seed={"kind": "other"}))
    bad("seed-topology", lambda s: s.update(seed={"kind": "hydra6_three_path"}))
    return cases


def invalid_parallel(base):
    cases = []

    def bad(name, mutate):
        spec = copy.deepcopy(base)
        mutate(spec)
        cases.append((name, spec))

    bad("parallel-four", lambda s: s["topology"].update(paths=4, resonators_per_path=[2, 2, 2, 2]))
    bad("same-path-cross", lambda s: s["topology"].update(
        cross_couplings=[{"a": {"path": 0, "resonator": 0}, "b": {"path": 0, "resonator": 1}}]))
    bad("double-tap", lambda s: s["topology"].update(
        cross_couplings=[{"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 1}},
                         {"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 0}}]))
    bad("split-sum", lambda s: s["topology"].update(divider={"mode": "fixed", "split_percent": [30, 30]}))
    bad("phase-len", lambda s: s["topology"].update(phase={"mode": "fixed", "deg": [0]}))
    bad("floor-range", lambda s: s["topology"].update(min_path_power_fraction=0.9))
    return cases


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    index = []

    def write(name, kind, payload):
        payload = dict(payload, name=name, kind=kind)
        (out / f"{name}.json").write_text(json.dumps(json_safe(payload), indent=1) + "\n", encoding="utf-8")
        index.append({"name": name, "kind": kind})

    def normalize_case(name, spec):
        try:
            write(name, "normalize", {"input": spec, "output": studio.normalize_spec(spec)})
        except studio.StudioSpecError as exc:
            write(name, "normalize", {"input": spec, "error": str(exc)})

    def evaluate_case(name, spec, design):
        try:
            write(name, "evaluate", {"input": {"spec": spec, "design": design}, "output": studio.evaluate(spec, design)})
        except (studio.StudioSpecError, ValueError) as exc:
            write(name, "evaluate", {"input": {"spec": spec, "design": design}, "error": str(exc)})

    headline = json.loads((ARTIFACT / "spec.json").read_text(encoding="utf-8"))
    best = json.loads((ARTIFACT / "best_candidate.json").read_text(encoding="utf-8"))
    controls = json.loads((ARTIFACT / "control_candidates.json").read_text(encoding="utf-8"))
    for name, spec in [("norm-headline", headline), ("norm-cascade", small_cascade()),
                       ("norm-two-path-fixed", two_path_fixed()), ("norm-pla", pla_cross())]:
        normalize_case(name, spec)
    for name, spec in invalid_specs(small_cascade()):
        normalize_case(f"norm-invalid-{name}", spec)
    for name, spec in invalid_parallel(pla_cross()):
        normalize_case(f"norm-invalid-{name}", spec)

    evaluate_case("eval-headline-best", headline, best["design"])
    for i, (candidate, spec) in enumerate(zip(controls["controls"], controls["control_specs"])):
        evaluate_case(f"eval-headline-control{i}", spec, candidate["design"])
    evaluate_case("eval-cascade-seed", small_cascade(), None)
    evaluate_case("eval-two-path-fixed-seed", two_path_fixed(), None)
    evaluate_case("eval-pla-seed", pla_cross(), None)
    pla_seed = studio.evaluate(pla_cross(), None)
    evaluate_case("eval-pla-manual", pla_cross(), pla_seed["design"])
    design = dict(best["design"])
    design.pop(next(iter(design)))
    evaluate_case("eval-invalid-missing", headline, design)
    evaluate_case("eval-invalid-unknown", headline, dict(best["design"], extra_mm=1.0))
    evaluate_case("eval-invalid-range", headline, dict(best["design"], **{"path0.phase_deg": 400.0}))
    tap = dict(pla_seed["design"])
    tap["path0.resonator1.tap_offset_mm"] = 50.0
    evaluate_case("eval-invalid-tap", pla_cross(), tap)
    write("presets", "presets", {"output": studio.presets()})
    (out / "INDEX.json").write_text(json.dumps({"cases": index, "studio": studio.STUDIO_VERSION,
                                                "native_jobs": 0}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(index)}))


if __name__ == "__main__":
    main()
