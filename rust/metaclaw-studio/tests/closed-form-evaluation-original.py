"""Original closed-form numerical evaluator oracle for Rust parity.

Read-only: imports the source API, runs only its bounded analytic formulas and
writes one JSON oracle into a new directory. No solver, service or network use.
From the repository root, with the configured CPython 3.11.7:
  node scripts/run-python311.js rust/metaclaw-studio/tests/closed-form-evaluation-original.py NEW_OUTPUT_DIR
  METACLAW_CLOSED_FORM_EVALUATION_ORACLE=NEW_OUTPUT_DIR/ORACLE.json cargo test -p metaclaw-studio --test closed_form_evaluation -- --ignored
Every expected result or refusal is produced here by the original code; the Rust
evaluator never reads this file.
"""
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "python"))
from metaclaw_core.closed_form import InputError, describe, evaluate, list_evaluators
from metaclaw_core.closed_form.api import C0, EPS0, ETA0
from metaclaw_core.closed_form.http import _request

out = Path(sys.argv[1])
out.mkdir(parents=False, exist_ok=False)
cases = []


def case(name, request):
    """Record the original service envelope's result or InputError text."""
    try:
        cases.append({"name": name, "request": request, "result": _request(request)})
    except InputError as error:
        cases.append({"name": name, "request": request, "error": str(error)})


def run(name, evaluator, inputs):
    case(name, {"evaluator": evaluator, "inputs": inputs})


def up(x):
    return math.nextafter(x, math.inf)


def down(x):
    return math.nextafter(x, -math.inf)


ids = [item["id"] for item in list_evaluators()]
for key in ids:
    run(f"{key}.example", key, describe(key)["example_request"]["inputs"])

# Envelope, lookup and generic admission order.
case("envelope.missing-inputs", {"evaluator": "coulomb_point"})
case("envelope.extra-key", {"evaluator": "coulomb_point", "inputs": {}, "extra": 1})
case("envelope.list", [])
case("envelope.string", "coulomb_point")
case("envelope.null", None)
run("lookup.unknown", "unknown", {})
run("lookup.number", 5, {})
run("lookup.null", None, {})
run("lookup.before-inputs", "unknown", [])
run("inputs.list", "coulomb_point", [])
run("inputs.null", "coulomb_point", None)
run("inputs.string", "coulomb_point", "charge_c: 1")

# Coulomb: normal, extreme admitted bounds and every input-type refusal.
Q = {"charge_c": 1e-9, "distance_m": 0.1}
run("coulomb.dielectric", "coulomb_point", {"charge_c": -3e-9, "distance_m": 0.2, "epsilon_r": 4})
run("coulomb.zero-charge", "coulomb_point", {"charge_c": 0, "distance_m": 0.2})
run("coulomb.integer-inputs", "coulomb_point", {"charge_c": 1, "distance_m": 2})
run("coulomb.largest-field", "coulomb_point", {"charge_c": 1e3, "distance_m": 1e-12, "epsilon_r": 1e-6})
run("coulomb.smallest-field", "coulomb_point", {"charge_c": -1e3, "distance_m": 1e12, "epsilon_r": 1e6})
run("coulomb.integer-max-distance", "coulomb_point", {"charge_c": 1, "distance_m": 10**12})
run("coulomb.subnormal-charge", "coulomb_point", {"charge_c": 5e-324, "distance_m": 1})
run("coulomb.integer-above-max", "coulomb_point", {"charge_c": 1, "distance_m": 10**12 + 1})
run("coulomb.zero-distance", "coulomb_point", {"charge_c": 1, "distance_m": 0})
run("coulomb.below-min", "coulomb_point", {"charge_c": 1, "distance_m": down(1e-12)})
run("coulomb.above-max", "coulomb_point", {"charge_c": 1, "distance_m": up(1e12)})
run("coulomb.huge", "coulomb_point", {"charge_c": 1, "distance_m": 1e300})
run("coulomb.charge-above-max", "coulomb_point", {"charge_c": up(1e3), "distance_m": 1})
run("coulomb.charge-below-min", "coulomb_point", {"charge_c": -1001, "distance_m": 1})
run("coulomb.epsilon-zero", "coulomb_point", {**Q, "epsilon_r": 0})
run("coulomb.missing", "coulomb_point", {"charge_c": 1})
run("coulomb.order", "coulomb_point", {"charge_c": "1"})
run("coulomb.unsupported", "coulomb_point", {**Q, "zeta": 1, "expression": "1+1"})
run("coulomb.unsupported-unicode", "coulomb_point", {**Q, "é": 1, "z": 2})
for label, bad in [("true", True), ("false", False), ("string", "1"), ("null", None), ("object", {}), ("list", [])]:
    run(f"coulomb.type-{label}", "coulomb_point", {"charge_c": 1e-9, "distance_m": bad})

# Fresnel.
for label, first, second in [("matched", ETA0, ETA0), ("low-high", 1, 1e6), ("high-low", 100, 20),
                             ("extreme-up", 1e-9, 1e9), ("extreme-down", 1e9, 1e-9),
                             ("adjacent", 1e9, down(1e9))]:
    run(f"fresnel.{label}", "fresnel_normal", {"eta1_ohm": first, "eta2_ohm": second})
run("fresnel.zero", "fresnel_normal", {"eta1_ohm": 0, "eta2_ohm": 1})
run("fresnel.negative", "fresnel_normal", {"eta1_ohm": 1, "eta2_ohm": -1})
run("fresnel.missing", "fresnel_normal", {"eta1_ohm": 1})
run("fresnel.numeric-string", "fresnel_normal", {"eta1_ohm": "377", "eta2_ohm": 1})

# Coax, including the smallest separations admitted by log1p.
run("coax.dielectric", "coax_tem", {"inner_radius_m": 0.001, "outer_radius_m": 0.003, "epsilon_r": 2.1})
run("coax.scaled", "coax_tem", {"inner_radius_m": 0.01, "outer_radius_m": 0.03, "epsilon_r": 2.1})
run("coax.extreme", "coax_tem", {"inner_radius_m": 1e-12, "outer_radius_m": 1e12, "epsilon_r": 1e6, "mu_r": 1e-6})
run("coax.adjacent", "coax_tem", {"inner_radius_m": 1.0, "outer_radius_m": up(1.0)})
run("coax.adjacent-small", "coax_tem", {"inner_radius_m": 0.5, "outer_radius_m": up(0.5), "mu_r": 1e6})
run("coax.equal", "coax_tem", {"inner_radius_m": 1, "outer_radius_m": 1})
run("coax.reversed", "coax_tem", {"inner_radius_m": 2, "outer_radius_m": 1})
run("coax.range-before-geometry", "coax_tem", {"inner_radius_m": 2, "outer_radius_m": 1, "mu_r": 0})

# Rectangular waveguide. Exact cutoff cases use inputs whose hypot is exact.
GUIDE = {"width_m": 0.02286, "height_m": 0.01016, "frequency_hz": 1e10, "mode": "TE", "m": 1, "n": 0}
TE10 = evaluate("rectangular_waveguide", GUIDE)["outputs"]["cutoff_hz"]
TE01 = evaluate("rectangular_waveguide", {**GUIDE, "m": 0, "n": 1})["outputs"]["cutoff_hz"]
TRIPLE = {"width_m": 1.0, "height_m": 1.0, "frequency_hz": 1.0, "mode": "TM", "m": 3, "n": 4}
TM34 = evaluate("rectangular_waveguide", TRIPLE)["outputs"]["cutoff_hz"]
for label, inputs in [
    ("te10-cutoff", {**GUIDE, "frequency_hz": TE10}),
    ("te10-above-cutoff", {**GUIDE, "frequency_hz": up(TE10)}),
    ("te10-below-cutoff", {**GUIDE, "frequency_hz": down(TE10)}),
    ("te01-cutoff", {**GUIDE, "m": 0, "n": 1, "frequency_hz": TE01}),
    ("te01-propagating", {**GUIDE, "m": 0, "n": 1, "frequency_hz": 2e10}),
    ("tm34-cutoff", {**TRIPLE, "frequency_hz": TM34}),
    ("te34-cutoff", {**TRIPLE, "mode": "TE", "frequency_hz": TM34}),
    ("tm34-above-cutoff", {**TRIPLE, "frequency_hz": up(TM34)}),
    ("tm34-below-cutoff", {**TRIPLE, "frequency_hz": down(TM34)}),
    ("te10-evanescent", {**GUIDE, "frequency_hz": 1e9}),
    ("tm11-evanescent", {**GUIDE, "frequency_hz": 1e9, "mode": "TM", "m": 1, "n": 1}),
    ("te11-propagating", {**GUIDE, "frequency_hz": 2e10, "m": 1, "n": 1}),
    ("tm21-propagating", {**GUIDE, "frequency_hz": 4e10, "mode": "TM", "m": 2, "n": 1}),
    ("filled", {**GUIDE, "epsilon_r": 2.2, "mu_r": 1.5}),
    ("integer-frequency", {**GUIDE, "frequency_hz": 10**18}),
    ("max-index-evanescent-te", {**GUIDE, "width_m": 1e-12, "m": 10000, "frequency_hz": 1e18}),
    ("max-index-evanescent-tm", {**GUIDE, "width_m": 1e-12, "height_m": 1e-12, "m": 10000, "n": 1, "mode": "TM", "frequency_hz": 1e18}),
    ("lowest-cutoff-evanescent", {**GUIDE, "width_m": 1e12, "frequency_hz": 1e-6}),
    ("lowest-cutoff-propagating", {**GUIDE, "width_m": 1e12, "frequency_hz": 1e18}),
    ("te00", {**GUIDE, "m": 0}),
    ("tm10", {**GUIDE, "mode": "TM"}),
    ("tm01", {**GUIDE, "mode": "TM", "m": 0, "n": 1}),
    ("float-index", {**GUIDE, "m": 1.0}),
    ("boolean-index", {**GUIDE, "m": True}),
    ("negative-index", {**GUIDE, "n": -1}),
    ("index-above-max", {**GUIDE, "m": 10001}),
    ("lowercase-mode", {**GUIDE, "mode": "te"}),
    ("numeric-mode", {**GUIDE, "mode": 1}),
    ("integer-frequency-above-max", {**GUIDE, "frequency_hz": 10**18 + 1}),
    ("missing-mode", {key: value for key, value in GUIDE.items() if key != "mode"}),
]:
    run(f"waveguide.{label}", "rectangular_waveguide", inputs)

# Skin depth, including the admission ratio threshold.
OMEGA = 2 * math.pi * 1e6
THRESHOLD = 1000 * (OMEGA * EPS0 * 1.0)
for label, inputs in [
    ("copper-4mhz", {"frequency_hz": 4e6, "conductivity_s_m": 5.8e7}),
    ("magnetic", {"frequency_hz": 1e3, "conductivity_s_m": 1e7, "mu_r": 1000, "epsilon_r": 3}),
    ("threshold", {"frequency_hz": 1e6, "conductivity_s_m": THRESHOLD}),
    ("threshold-above", {"frequency_hz": 1e6, "conductivity_s_m": up(THRESHOLD)}),
    ("threshold-below", {"frequency_hz": 1e6, "conductivity_s_m": down(THRESHOLD)}),
    ("lowest-frequency", {"frequency_hz": 1e-6, "conductivity_s_m": 1e12, "epsilon_r": 1e-6, "mu_r": 1e6}),
    ("highest-frequency", {"frequency_hz": 1e18, "conductivity_s_m": 1e12}),
    ("poor-conductor", {"frequency_hz": 1e9, "conductivity_s_m": 1e-3}),
    ("zero-conductivity", {"frequency_hz": 1e6, "conductivity_s_m": 0}),
    ("zero-frequency", {"frequency_hz": 0, "conductivity_s_m": 1}),
    ("mu-above-max", {"frequency_hz": 1e6, "conductivity_s_m": 1, "mu_r": 1e7}),
]:
    run(f"skin.{label}", "skin_depth", inputs)

# Hertzian dipole, including the k0*l threshold.
LIMIT = 0.1 * C0 / (2 * math.pi * 1e8)
for label, inputs in [
    ("double-current", {"frequency_hz": 1e8, "current_peak_a": 2, "length_m": 0.01}),
    ("zero-current", {"frequency_hz": 1e8, "current_peak_a": 0, "length_m": 0.01}),
    ("current-square-underflows", {"frequency_hz": 1e8, "current_peak_a": 1e-200, "length_m": 0.01}),
    ("threshold", {"frequency_hz": 1e8, "current_peak_a": 1, "length_m": LIMIT}),
    ("threshold-above", {"frequency_hz": 1e8, "current_peak_a": 1, "length_m": up(LIMIT)}),
    ("threshold-below", {"frequency_hz": 1e8, "current_peak_a": 1, "length_m": down(LIMIT)}),
    ("smallest", {"frequency_hz": 1e-6, "current_peak_a": 1e6, "length_m": 1e-12}),
    ("long-wire", {"frequency_hz": 1e9, "current_peak_a": 1, "length_m": 1}),
    ("negative-current", {"frequency_hz": 1e8, "current_peak_a": -1, "length_m": 0.01}),
    ("current-above-max", {"frequency_hz": 1e8, "current_peak_a": 1000001, "length_m": 0.01}),
]:
    run(f"dipole.{label}", "hertzian_dipole", inputs)

# Rayleigh sphere, including interior and exterior size thresholds.
RADIUS = 1e-3
INTERIOR = 0.1 * C0 / (2 * math.pi * RADIUS * math.sqrt(2.25))
EXTERIOR = 0.1 * C0 / (2 * math.pi * RADIUS)
MIE = C0 * 0.03 / (2 * math.pi * RADIUS)
for label, inputs in [
    ("mie-small", {"frequency_hz": MIE, "radius_m": RADIUS, "sphere_epsilon_r": 1.5**2}),
    ("mie-doubled", {"frequency_hz": 2 * MIE, "radius_m": RADIUS, "sphere_epsilon_r": 1.5**2}),
    ("no-contrast", {"frequency_hz": MIE, "radius_m": RADIUS, "sphere_epsilon_r": 1}),
    ("negative-contrast", {"frequency_hz": MIE, "radius_m": RADIUS, "sphere_epsilon_r": 0.5}),
    ("min-permittivity", {"frequency_hz": 1e9, "radius_m": RADIUS, "sphere_epsilon_r": 1e-6}),
    ("smallest", {"frequency_hz": 1e-6, "radius_m": 1e-12, "sphere_epsilon_r": 1e6}),
    ("interior-threshold", {"frequency_hz": INTERIOR, "radius_m": RADIUS, "sphere_epsilon_r": 2.25}),
    ("interior-above", {"frequency_hz": up(INTERIOR), "radius_m": RADIUS, "sphere_epsilon_r": 2.25}),
    ("interior-below", {"frequency_hz": down(INTERIOR), "radius_m": RADIUS, "sphere_epsilon_r": 2.25}),
    ("exterior-threshold", {"frequency_hz": EXTERIOR, "radius_m": RADIUS, "sphere_epsilon_r": 0.25}),
    ("exterior-above", {"frequency_hz": up(EXTERIOR), "radius_m": RADIUS, "sphere_epsilon_r": 0.25}),
    ("exterior-below", {"frequency_hz": down(EXTERIOR), "radius_m": RADIUS, "sphere_epsilon_r": 0.25}),
    ("high-index", {"frequency_hz": 1e9, "radius_m": 0.003, "sphere_epsilon_r": 100}),
    ("large-sphere", {"frequency_hz": 1e12, "radius_m": 1, "sphere_epsilon_r": 1}),
    ("missing-permittivity", {"frequency_hz": 1e9, "radius_m": RADIUS}),
    ("zero-permittivity", {"frequency_hz": 1e9, "radius_m": RADIUS, "sphere_epsilon_r": 0}),
]:
    run(f"rayleigh.{label}", "rayleigh_sphere", inputs)

oracle = {
    "schema": "metaclaw.closed-form-evaluation-original-oracle/1",
    "source": "python/metaclaw_core/closed_form/api.py",
    "list": list_evaluators(),
    "describe": {key: describe(key) for key in ids},
    "cases": cases,
}
path = out / "ORACLE.json"
# allow_nan=False: JSON carries no nonfinite input or result.
path.write_text(json.dumps(oracle, allow_nan=False) + "\n", encoding="utf-8")
refusals = sum("error" in item for item in cases)
print(json.dumps({"passed": True, "cases": len(cases), "results": len(cases) - refusals, "refusals": refusals,
                  "oracle": str(path), "native_launches": 0}))
