"""Filter Studio engine checks: spec validation, dimension-bound responses, geometry, search and export.

These tests exercise the quasi-static network of drawn dimensions and the
layout generator.  They do not validate full-wave or measured behaviour.

The headline preset is scored worst case over the nominal board and 14 corners and has no cross coupling, so
tests of cross-coupling taps, nominal-objective arithmetic and the default one-at-a-time corners use an explicit
nominal cross-coupled study spec derived from it (``base_spec``).
"""
from __future__ import annotations

import copy
import dataclasses
import json
from metaclaw_core import yaml_io
import math
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from filterlib import branched_network as bn
from filterlib import branched_studio as studio
from filterlib import demo_filter_studio_three_path as demo
from filterlib.response import cm_sparams
from filterlib.synthesis import generalized_chebyshev, transversal_matrix

REPO = Path(__file__).resolve().parents[2]
HEADLINE = "three-path-divider-2g45"
CROSS = {"a": {"path": 1, "resonator": 1}, "b": {"path": 2, "resonator": 1}}
# The judged headline specification (2026-09-15 judge decision "C14L"), kept verbatim as the regression reference.
JUDGED_HEADLINE_SPEC = json.loads("""{"schema":"metaclaw.filter-studio.spec/1","f_start_hz":2100000000.0,
"f_stop_hz":2800000000.0,"points":176,"z0_ohm":50.0,"substrate":{"id":"ro4350b-0.508","er":3.66,"h_mm":0.508,
"tan_d":0.0037,"t_um":35.0,"sigma_s_per_m":58000000.0},"topology":{"kind":"parallel_paths","paths":3,
"resonators_per_path":[2,2,2],"cross_couplings":[],"divider":{"mode":"free","split_percent":null},
"phase":{"mode":"free","deg":null},"min_path_power_fraction":0.1},"mask":{"passbands":[{"start_hz":2400000000.0,
"stop_hz":2483500000.0,"min_s21_db":-3.25,"max_s11_db":-12.0,"max_dissipated_fraction":0.48}],"stopbands":[
{"start_hz":2100000000.0,"stop_hz":2280000000.0,"max_s21_db":-25.0},{"start_hz":2635000000.0,"stop_hz":2800000000.0,
"max_s21_db":-25.0}]},"robustness":{"mode":"worst_case","corners":[{"er_delta":-0.05,"h_fraction":0.0,"etch_mm":0.0},
{"er_delta":0.05,"h_fraction":0.0,"etch_mm":0.0},{"er_delta":0.0,"h_fraction":-0.05,"etch_mm":0.0},
{"er_delta":0.0,"h_fraction":0.05,"etch_mm":0.0},{"er_delta":0.0,"h_fraction":0.0,"etch_mm":0.013},
{"er_delta":0.0,"h_fraction":0.0,"etch_mm":-0.013},{"er_delta":-0.05,"h_fraction":-0.05,"etch_mm":-0.013},
{"er_delta":-0.05,"h_fraction":-0.05,"etch_mm":0.013},{"er_delta":-0.05,"h_fraction":0.05,"etch_mm":-0.013},
{"er_delta":-0.05,"h_fraction":0.05,"etch_mm":0.013},{"er_delta":0.05,"h_fraction":-0.05,"etch_mm":-0.013},
{"er_delta":0.05,"h_fraction":-0.05,"etch_mm":0.013},{"er_delta":0.05,"h_fraction":0.05,"etch_mm":-0.013},
{"er_delta":0.05,"h_fraction":0.05,"etch_mm":0.013}]}}""")
JUDGED_PLA_SPEC = json.loads("""{"schema":"metaclaw.filter-studio.spec/1","f_start_hz":2100000000.0,
"f_stop_hz":2800000000.0,"points":176,"z0_ohm":50.0,"substrate":{"id":"pla-1.0","er":2.7,"h_mm":1.0,"tan_d":0.009,
"t_um":60.0,"sigma_s_per_m":58000000.0},"topology":{"kind":"parallel_paths","paths":2,"resonators_per_path":[2,2],
"cross_couplings":[{"a":{"path":0,"resonator":1},"b":{"path":1,"resonator":1}}],"divider":{"mode":"free",
"split_percent":null},"phase":{"mode":"free","deg":null}},"mask":{"passbands":[{"start_hz":2400000000.0,
"stop_hz":2500000000.0,"min_s21_db":-8.0,"max_s11_db":-10.0}],"stopbands":[{"start_hz":2100000000.0,
"stop_hz":2300000000.0,"max_s21_db":-25.0},{"start_hz":2600000000.0,"stop_hz":2800000000.0,"max_s21_db":-25.0}]}}""")


def _preset(preset_id):
    return next(item for item in studio.presets()["presets"] if item["id"] == preset_id)


def _without_robustness(spec):
    spec = copy.deepcopy(spec)
    spec.pop("robustness", None)
    return studio.normalize_spec(spec)


def _nominal_base(spec):
    """Nominal cross-coupled study spec: the headline S21/S11 mask rows, one drawn cross coupling, no floor or corners."""
    base = copy.deepcopy(spec)
    base.pop("robustness", None)
    base["topology"].pop("min_path_power_fraction", None)
    base["topology"]["cross_couplings"] = [copy.deepcopy(CROSS)]
    for band in base["mask"]["passbands"]:
        band.pop("max_dissipated_fraction", None)
        band.pop("max_group_delay_ripple_ns", None)
    return studio.normalize_spec(base)


@pytest.fixture(scope="module")
def headline_spec():
    return studio.normalize_spec(_preset(HEADLINE)["spec"])


@pytest.fixture(scope="module")
def headline_seed(headline_spec):
    started = time.monotonic()
    candidate = studio.evaluate(headline_spec)
    return candidate, time.monotonic() - started


@pytest.fixture(scope="module")
def base_spec(headline_spec):
    return _nominal_base(headline_spec)


@pytest.fixture(scope="module")
def base_seed(base_spec):
    return studio.evaluate(base_spec)


@pytest.fixture(scope="module")
def cascade_seed():
    spec = studio.normalize_spec(_preset("cascade-baseline-2g45")["spec"])
    return spec, studio.evaluate(spec)


def test_presets_are_the_judged_headline_controls_and_contrasts():
    payload = studio.presets()
    assert payload["schema"] == "metaclaw.filter-studio.presets/1"
    ids = [item["id"] for item in payload["presets"]]
    assert ids == [HEADLINE, "cascade-baseline-2g45", "three-path-equal-no-phase-2g45", "three-path-nominal-only-2g4",
                   "two-path-divider-pla", "hydra6-three-path-pcb-2g44"]
    subs = {s["id"]: s for s in payload["substrates"]}
    ro = next(s for s in subs.values() if s["er"] == 3.66)
    assert (ro["h_mm"], ro["tan_d"], ro["t_um"]) == (0.508, 0.0037, 35.0)
    pla = next(s for s in subs.values() if s["er"] == 2.70)
    assert (pla["h_mm"], pla["tan_d"], pla["t_um"]) == (1.0, 0.009, 60.0)
    head = _preset(HEADLINE)
    assert studio.normalize_spec(head["spec"]) == studio.normalize_spec(JUDGED_HEADLINE_SPEC)
    assert head["spec"]["robustness"]["corners"] == studio.tolerance_corners(combined=True)
    assert head["search"] == {"population": 64, "generations": 1500, "max_seconds": 150.0, "seed": 1,
                              "include_controls": True}
    assert head["label"] == "Three phased paths, designable divider (2.4 GHz ISM band)"
    assert head["evaluations_warning_below"] == 14000 and head["evidence"] == studio.HEADLINE_ARTIFACT
    assert "Wi-Fi and Bluetooth" in head["story"] and all(isinstance(item, str) and item for item in head["claim_limits"])
    (_, cascade), (_, ablation) = studio.control_specs(head["spec"])
    assert _preset("cascade-baseline-2g45")["spec"] == cascade
    assert _preset("three-path-equal-no-phase-2g45")["spec"] == ablation
    assert cascade["topology"]["kind"] == "cascade" and cascade["topology"]["resonators_per_path"] == [6]
    assert cascade["topology"]["min_path_power_fraction"] == 0.1
    for preset_id in ("cascade-baseline-2g45", "three-path-equal-no-phase-2g45"):
        assert _preset(preset_id)["search"] == dict(head["search"], include_controls=False)
    nominal_only = _preset("three-path-nominal-only-2g4")
    assert nominal_only["spec"] == dict(head["spec"], robustness={"mode": "nominal", "corners": studio.tolerance_corners(True)})
    assert nominal_only["search"] == head["search"]
    pla_preset = _preset("two-path-divider-pla")
    assert studio.normalize_spec(pla_preset["spec"]) == studio.normalize_spec(JUDGED_PLA_SPEC)
    assert pla_preset["search"] == {"population": 48, "generations": 1500, "max_seconds": 60.0, "seed": 1,
                                    "include_controls": False}
    for item in payload["presets"]:
        assert set(item) >= {"id", "label", "description", "spec", "search"}
        assert studio.normalize_spec(item["spec"]) == studio.normalize_spec(studio.normalize_spec(item["spec"]))
    json.dumps(payload, allow_nan=False)


def test_control_specs_share_everything_but_the_removed_freedom(headline_spec, base_spec):
    for spec in (headline_spec, base_spec):
        controls = studio.control_specs(spec)
        assert len(controls) == 2
        (_, cascade), (_, ablation) = controls
        assert cascade["topology"]["kind"] == "cascade"
        assert cascade["topology"]["resonators_per_path"] == [6]
        assert ablation["topology"]["divider"]["mode"] == "equal" and ablation["topology"]["phase"]["mode"] == "zero"
        assert ablation["topology"]["cross_couplings"] == spec["topology"]["cross_couplings"]
        for control in (cascade, ablation):
            for key in ("mask", "substrate", "f_start_hz", "f_stop_hz", "points", "z0_ohm"):
                assert control[key] == spec[key]
            assert control.get("robustness") == spec.get("robustness")
    assert base_spec["topology"]["cross_couplings"] == [CROSS]


def _mutate(spec, path, value):
    spec = copy.deepcopy(spec)
    node = spec
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return spec


@pytest.mark.parametrize("path,value,message", [
    (("schema",), "other/1", "schema"),
    (("f_stop_hz",), 2.0e9, "greater"),
    (("f_stop_hz",), 5.0e9, "f_stop/f_start"),
    (("points",), 5, "points"),
    (("topology", "kind"), "star", "kind"),
    (("topology", "paths"), 4, "three paths"),
    (("topology", "resonators_per_path"), [2, 2], "resonators_per_path"),
    (("topology", "cross_couplings"), [{"a": {"path": 0, "resonator": 0}, "b": {"path": 0, "resonator": 1}}], "different paths"),
    (("topology", "cross_couplings"), [{"a": {"path": 0, "resonator": 0}, "b": {"path": 1, "resonator": 0}},
                                       {"a": {"path": 1, "resonator": 1}, "b": {"path": 2, "resonator": 0}},
                                       {"a": {"path": 0, "resonator": 1}, "b": {"path": 2, "resonator": 1}}], "adjacent"),
    (("topology", "divider"), {"mode": "fixed", "split_percent": [50, 30, 10]}, "sum to 100"),
    (("topology", "phase"), {"mode": "fixed", "deg": [0, 400, 0]}, "at most 360"),
    (("mask", "passbands"), [], "at least one"),
    (("mask", "stopbands"), [{"start_hz": 2.3e9, "stop_hz": 2.45e9, "max_s21_db": -30}], "overlap"),
    (("mask", "passbands"), [{"start_hz": 2.0e9, "stop_hz": 2.5e9, "min_s21_db": -3, "max_s11_db": -10}], "at least"),
    (("substrate",), {"er": 3.66, "h_mm": 0.508, "tan_d": 0.0037}, "t_um"),
    (("extra",), 1, "unknown"),
])
def test_invalid_specs_raise_readable_errors(headline_spec, path, value, message):
    with pytest.raises(studio.StudioSpecError, match=message):
        studio.normalize_spec(_mutate(headline_spec, path, value))
    assert issubclass(studio.StudioSpecError, ValueError)


def test_normalize_fills_defaults_and_known_substrate():
    spec = _preset(HEADLINE)["spec"]
    minimal = {"f_start_hz": spec["f_start_hz"], "f_stop_hz": spec["f_stop_hz"],
               "substrate": {"id": spec["substrate"]["id"]},
               "topology": {"kind": "parallel_paths", "paths": 3, "resonators_per_path": [2, 2, 2]},
               "mask": spec["mask"]}
    normalized = studio.normalize_spec(minimal)
    assert normalized["schema"] == studio.SPEC_SCHEMA and normalized["points"] == 201 and normalized["z0_ohm"] == 50.0
    assert normalized["substrate"]["er"] == 3.66
    assert normalized["topology"]["divider"] == {"mode": "free", "split_percent": None}
    assert normalized["topology"]["cross_couplings"] == [] and "robustness" not in normalized
    assert studio.normalize_spec(normalized) == normalized


CANDIDATE_KEYS = {"id", "source", "label", "fitness", "feasible", "mask_margin_db", "violations", "divider", "paths",
                  "cross_couplings", "design", "frequencies_hz", "s11_db", "s21_db", "s21_phase_deg", "group_delay_ns",
                  "path_contributions", "metrics", "geometry", "fidelity", "objective", "robustness"}


def test_seed_candidate_matches_contract_and_time_limit(headline_spec, headline_seed):
    candidate, elapsed = headline_seed
    # The seed ranking scores every seed row at the nominal board and 14 corners.
    assert elapsed < 5.0
    assert CANDIDATE_KEYS <= set(candidate)
    n = len(candidate["frequencies_hz"])
    for key in ("s11_db", "s21_db", "s21_phase_deg", "group_delay_ns"):
        assert len(candidate[key]) == n and all(math.isfinite(v) for v in candidate[key])
    f = np.array(candidate["frequencies_hz"])
    for band in headline_spec["mask"]["passbands"] + headline_spec["mask"]["stopbands"]:
        assert band["start_hz"] in f and band["stop_hz"] in f
    assert candidate["source"] == "seed"
    assert set(candidate["metrics"]) >= {"center_hz", "bw_3db_hz", "min_passband_s21_db", "worst_passband_s11_db",
                                         "worst_stopband_s21_db", "transmission_zeros_hz", "passband_max_dissipated_fraction",
                                         "center_dissipated_fraction", "stopband_cancellation_depth_db",
                                         "stopband_strongest_path_over_limit_db", "passband_min_path_power_share",
                                         "passband_group_delay_ripple_ns"}
    assert candidate["fidelity"]["model"] == "quasi_static_microstrip_network_from_dimensions"
    assert candidate["fidelity"]["full_wave_validation"] == "not_run"
    assert candidate["fidelity"]["studio"] == studio.STUDIO_VERSION == "filter-studio-engine-3"
    assert candidate["fidelity"]["claim_limits"] == list(studio.CLAIM_LIMITS)
    assert "all 14 listed substrate/etch corners" in candidate["fidelity"]["verdict_scope"]
    assert len(candidate["paths"]) == 3 and all(len(p["sections"]) == 3 for p in candidate["paths"])
    assert candidate["cross_couplings"] == []
    assert len(candidate["divider"]["split_percent"]) == 3
    assert sum(candidate["divider"]["split_percent"]) == pytest.approx(100.0, abs=1e-3)
    assert sum(candidate["divider"]["nominal_split_percent_from_impedance"]) == pytest.approx(100.0, abs=1e-3)
    assert "net real power" in candidate["divider"]["split_basis"]
    robustness = candidate["robustness"]
    assert len(robustness["corners"]) == 14 and robustness["in_objective"] is True
    assert robustness["worst_margin_db"] == min(c["mask_margin_db"] for c in robustness["corners"])
    assert [c["path"] for c in candidate["path_contributions"]] == [0, 1, 2]
    geometry = candidate["geometry"]
    assert geometry["schema"] == "metaclaw.filter-geometry/1.0" and geometry["units"] == "mm"
    json.dumps(candidate, allow_nan=False)


def test_headline_candidate_reports_robustness_path_power_and_stopband_reliance(headline_spec, headline_seed):
    candidate, _ = headline_seed
    objective, report, metrics = candidate["objective"], candidate["robustness"], candidate["metrics"]
    assert objective["mode"] == "worst_case" and len(objective["corners_evaluated"]) == 15
    assert objective["corners_evaluated"][1:] == [row["corner"] for row in report["corners"]]
    worst = int(np.argmin(objective["condition_margins_db"]))
    assert objective["worst_corner"] == objective["corners_evaluated"][worst]
    deltas = None if worst == 0 else {k: report["corners"][worst - 1][k] for k in ("er_delta", "h_fraction", "etch_mm")}
    assert objective["worst_corner_deltas"] == deltas
    worst_row = min(report["corners"], key=lambda row: row["mask_margin_db"])
    assert report["worst_corner"] == worst_row["corner"]
    assert report["worst_corner_deltas"] == {k: worst_row[k] for k in ("er_delta", "h_fraction", "etch_mm")}
    # Passband path shares: every passband grid sample solved with the same terminated circuit as the band-centre share.
    ctx = studio._context(headline_spec)
    bt = studio._decode(ctx, studio._row_from_design(ctx, candidate["design"])[None, :])
    f = np.array(candidate["frequencies_hz"])
    band = headline_spec["mask"]["passbands"][0]
    inside = (f >= band["start_hz"]) & (f <= band["stop_hz"])
    shares = studio._path_power_shares_at(ctx, bt, f[inside])[0]
    assert shares.shape == (inside.sum(), 3)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, atol=1e-9)
    assert metrics["passband_min_path_power_share"] == pytest.approx(shares.min(), abs=1e-12)
    assert metrics["passband_min_path_power_share_hz"] == f[inside][np.unravel_index(np.argmin(shares), shares.shape)[0]]
    np.testing.assert_allclose(studio._path_power_shares_at(ctx, bt, [ctx.f_center])[:, 0], studio._path_power_shares(ctx, bt))
    nodal = studio._junction_power_split(ctx, bt, [f"path{p}.piece0" for p in range(3)])
    np.testing.assert_allclose(100 * studio._path_power_shares(ctx, bt)[0], nodal, atol=1e-7)
    # Strongest single path over the stopband limit, from the returned contributions.
    largest = np.max([np.array(c["magnitude"]) for c in candidate["path_contributions"]], axis=0)
    over = []
    for stop in headline_spec["mask"]["stopbands"]:
        sel = (f >= stop["start_hz"]) & (f <= stop["stop_hz"])
        over += list(20 * np.log10(largest[sel]) - stop["max_s21_db"])
    assert metrics["stopband_strongest_path_over_limit_db"] == pytest.approx(max(over), abs=1e-4)
    assert objective["min_path_power_fraction"] == 0.1


def test_mask_margin_and_fitness_follow_the_returned_samples(base_spec, base_seed):
    candidate = base_seed
    f = np.array(candidate["frequencies_hz"])
    s21 = np.array(candidate["s21_db"])
    s11 = np.array(candidate["s11_db"])
    margins = []
    for band in base_spec["mask"]["passbands"]:
        sel = (f >= band["start_hz"]) & (f <= band["stop_hz"])
        margins += list(s21[sel] - band["min_s21_db"]) + list(band["max_s11_db"] - s11[sel])
    for band in base_spec["mask"]["stopbands"]:
        sel = (f >= band["start_hz"]) & (f <= band["stop_hz"])
        margins += list(band["max_s21_db"] - s21[sel])
    margins = np.array(margins)
    shortfall = candidate["geometry"]["layout_shortfall_mm"]
    assert candidate["mask_margin_db"] == pytest.approx(margins.min(), abs=1e-5)
    expected = np.sum(np.minimum(margins, 0) ** 2) + studio.GEOMETRY_PENALTY_WEIGHT * shortfall ** 2
    assert candidate["fitness"] == pytest.approx(expected, rel=1e-5, abs=1e-4)
    assert candidate["feasible"] == bool(margins.min() >= 0 and shortfall == 0)
    if margins.min() < 0:
        assert candidate["violations"]


def test_path_contributions_sum_exactly_to_s21(base_spec, base_seed):
    candidate = base_seed
    ctx = studio._context(base_spec)
    x = studio._row_from_design(ctx, candidate["design"])
    bt = studio._decode(ctx, x[None, :])
    net, groups, downstream = studio._build_network(ctx, bt, ctx.f)
    solution = net.solve()
    decomposition = net.cut_contributions(solution, cut_node="J2", groups=groups, downstream=downstream)
    total = sum(decomposition["contributions"].values())
    np.testing.assert_allclose(total, solution.s[..., 1, 0], rtol=0, atol=1e-9)
    assert candidate["contribution_closure_max_abs"] < 1e-9
    # The rounded JSON phasors still close on the rounded S21 samples.
    phasor = sum(np.array(c["magnitude"]) * np.exp(1j * np.radians(c["phase_deg"])) for c in candidate["path_contributions"])
    s21 = 10 ** (np.array(candidate["s21_db"]) / 20) * np.exp(1j * np.radians(candidate["s21_phase_deg"]))
    np.testing.assert_allclose(phasor, s21, atol=5e-6)


@pytest.mark.parametrize("preset_id", [HEADLINE, "cascade-baseline-2g45", "three-path-equal-no-phase-2g45",
                                       "two-path-divider-pla", "cross-coupled-base"])
def test_population_scoring_path_equals_the_nodal_reference(preset_id):
    head = studio.normalize_spec(_preset(HEADLINE)["spec"])
    spec = _nominal_base(head) if preset_id == "cross-coupled-base" else studio.normalize_spec(_preset(preset_id)["spec"])
    ctx = studio._context(spec)
    U = np.random.default_rng(5).random((6, len(ctx.params)))
    bt = studio._decode(ctx, studio._to_physical(ctx, U))
    net, _, _ = studio._build_network(ctx, bt, ctx.f)
    reference = net.solve(excite=(0,)).s
    s11, s21 = studio._fast_s(ctx, bt, ctx.f)
    np.testing.assert_allclose(s11, reference[..., 0, 0], atol=1e-11)
    np.testing.assert_allclose(s21, reference[..., 1, 0], atol=1e-11)


def _response_from_drawn_elements(spec, candidate):
    """Rebuild the circuit only from drawn element dimensions, with explicit coupled four-ports."""
    sub = bn.Substrate.from_mapping(spec["substrate"])
    elements = {el["id"]: el for el in candidate["geometry"]["elements"]}
    f = np.array(candidate["frequencies_hz"])
    net = bn.NodalNetwork(f, z0_ohm=spec["z0_ohm"])
    line = lambda name, a, b: net.add_line(name, a, b, width_mm=elements[name]["width_mm"],
                                           length_mm=elements[name]["length_mm"], substrate=sub)
    line("feed_in", "P1", "J1")
    line("feed_out", "J2", "P2")
    topo = spec["topology"]
    taps = {}
    for i, c in enumerate(topo["cross_couplings"]):
        pts = elements[f"cross{i}"]["centerline"]
        taps[(c["a"]["path"], c["a"]["resonator"])] = (i, pts)
        taps[(c["b"]["path"], c["b"]["resonator"])] = (i, pts)
    tap_nodes = {}
    for p, n_res in enumerate(topo["resonators_per_path"]):
        node = "J1"
        if topo["kind"] == "parallel_paths":
            line(f"path{p}.branch_in", "J1", f"A{p}")
            node = f"A{p}"
            if f"path{p}.phase" in elements:
                line(f"path{p}.phase", node, f"B{p}")
                node = f"B{p}"
        for k in range(n_res + 1):
            lower, upper = elements[f"path{p}.section{k}.input"], elements[f"path{p}.section{k}.output"]
            gap = abs(upper["centerline"][0][1] - lower["centerline"][0][1]) - lower["width_mm"]
            out = f"T{p}_{k}"
            net.add_coupled_lines(f"C{p}_{k}", (node, f"o{p}_{k}a", f"o{p}_{k}b", out), width_mm=lower["width_mm"],
                                  gap_mm=gap, length_mm=lower["length_mm"], substrate=sub)
            net.add_open_end(f"E{p}_{k}a", f"o{p}_{k}a", width_mm=lower["width_mm"], substrate=sub)
            net.add_open_end(f"E{p}_{k}b", f"o{p}_{k}b", width_mm=upper["width_mm"], substrate=sub)
            node = out
            if (p, k) in taps:
                seg = elements[f"path{p}.resonator{k}.tap_segment"]
                (x0, _), (x1, _) = seg["centerline"]
                i, pts = taps[(p, k)]
                ends = [pt for pt in (pts[0], pts[-1]) if x0 - 1e-9 <= pt[0] <= x1 + 1e-9 and
                        abs(pt[1] - seg["centerline"][0][1]) < 1e-9]
                x_tap = ends[0][0]
                tap = f"X{p}_{k}"
                net.add_line(f"segL{p}_{k}", node, tap, width_mm=seg["width_mm"], length_mm=max(x_tap - x0, 1e-9),
                             substrate=sub)
                net.add_line(f"segR{p}_{k}", tap, f"S{p}_{k}", width_mm=seg["width_mm"], length_mm=max(x1 - x_tap, 1e-9),
                             substrate=sub)
                tap_nodes.setdefault(i, []).append(tap)
                node = f"S{p}_{k}"
        if topo["kind"] == "parallel_paths":
            line(f"path{p}.branch_out", node, "J2")
        else:
            net.add_line("join", node, "J2", width_mm=1.0, length_mm=1e-9, substrate=sub)
    for i, nodes in tap_nodes.items():
        net.add_line(f"cross{i}", nodes[0], nodes[1], width_mm=elements[f"cross{i}"]["width_mm"],
                     length_mm=elements[f"cross{i}"]["length_mm"], substrate=sub)
    net.set_ports("P1", "P2")
    return net.solve(excite=(0,)).s[:, 1, 0]


def test_response_is_reproduced_from_the_drawn_geometry_alone(headline_spec, headline_seed, base_spec, base_seed,
                                                              cascade_seed):
    spec, cascade = cascade_seed
    for spec_, candidate in ((headline_spec, headline_seed[0]), (base_spec, base_seed), (spec, cascade)):
        s21 = _response_from_drawn_elements(spec_, candidate)
        np.testing.assert_allclose(20 * np.log10(np.abs(s21)), candidate["s21_db"], atol=2e-5)


def test_cascade_single_contribution_is_the_whole_response(cascade_seed):
    _, candidate = cascade_seed
    assert len(candidate["path_contributions"]) == 1
    contribution = candidate["path_contributions"][0]
    np.testing.assert_allclose(contribution["magnitude"], 10 ** (np.array(candidate["s21_db"]) / 20), atol=2e-9)
    np.testing.assert_allclose(np.exp(1j * np.radians(contribution["phase_deg"])),
                               np.exp(1j * np.radians(candidate["s21_phase_deg"])), atol=1e-3)
    assert candidate["divider"]["split_percent"] == [100.0]
    assert len(candidate["paths"][0]["sections"]) == 7
    assert candidate["metrics"]["passband_min_path_power_share"] is None
    assert candidate["metrics"]["stopband_strongest_path_over_limit_db"] is None


def test_design_round_trip_and_rejections(headline_spec, headline_seed):
    candidate, _ = headline_seed
    again = studio.evaluate(headline_spec, candidate["design"])
    assert again["source"] == "manual"
    np.testing.assert_array_equal(again["s21_db"], candidate["s21_db"])
    assert again["objective"] == candidate["objective"] and again["robustness"] == candidate["robustness"]
    design = dict(candidate["design"])
    design["path0.section0.gap_mm"] = 0.01
    with pytest.raises(studio.StudioSpecError, match="outside"):
        studio.evaluate(headline_spec, design)
    design = dict(candidate["design"])
    design.pop("path1.section2.width_mm")
    with pytest.raises(studio.StudioSpecError, match="missing"):
        studio.evaluate(headline_spec, design)
    design = dict(candidate["design"])
    design["path9.phase_deg"] = 10.0
    with pytest.raises(studio.StudioSpecError, match="does not use"):
        studio.evaluate(headline_spec, design)


@pytest.mark.parametrize("name,delta", [("path1.phase_deg", 20.0), ("cross0.line_length_mm", 3.0),
                                        ("path2.section1.gap_mm", 0.2), ("path0.branch_width_mm", 0.1)])
def test_each_designable_dimension_changes_the_response(base_spec, base_seed, name, delta):
    design = dict(base_seed["design"])
    design[name] += delta
    changed = studio.evaluate(base_spec, design)
    assert np.max(np.abs(np.array(changed["s21_db"]) - np.array(base_seed["s21_db"]))) > 1e-3


def _rect_bounds(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), max(xs), min(ys), max(ys)


def _components(polygons, tol=1e-6):
    bounds = [_rect_bounds(p["points"]) for p in polygons]
    parent = list(range(len(polygons)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(bounds)):
        for j in range(i + 1, len(bounds)):
            a, b = bounds[i], bounds[j]
            if a[0] <= b[1] + tol and b[0] <= a[1] + tol and a[2] <= b[3] + tol and b[2] <= a[3] + tol:
                parent[find(i)] = find(j)
    groups = {}
    for i, poly in enumerate(polygons):
        groups.setdefault(find(i), set()).add(poly["element"])
    return [frozenset(g) for g in groups.values()], bounds, [find(i) for i in range(len(polygons))]


def _expected_nets(spec, candidate):
    topo = spec["topology"]
    nets = []
    input_net = {"feed_in"}
    output_net = {"feed_out"}
    for p, n in enumerate(topo["resonators_per_path"]):
        if topo["kind"] == "parallel_paths":
            input_net |= {f"path{p}.branch_in"}
            output_net |= {f"path{p}.branch_out"}
            if candidate["paths"][p]["phase_line_length_mm"] > 1e-6:
                input_net.add(f"path{p}.phase")
        input_net.add(f"path{p}.section0.input")
        output_net.add(f"path{p}.section{n}.output")
        for r in range(n):
            net = {f"path{p}.section{r}.output", f"path{p}.section{r + 1}.input"}
            if any((c["a"]["path"], c["a"]["resonator"]) == (p, r) or (c["b"]["path"], c["b"]["resonator"]) == (p, r)
                   for c in topo["cross_couplings"]):
                net.add(f"path{p}.resonator{r}.tap_segment")
            nets.append(net)
    for i, c in enumerate(topo["cross_couplings"]):
        ends = [(c["a"]["path"], c["a"]["resonator"]), (c["b"]["path"], c["b"]["resonator"])]
        merged = {f"cross{i}"}
        keep = []
        for net in nets:
            if any(f"path{p}.section{r}.output" in net for p, r in ends):
                merged |= net
            else:
                keep.append(net)
        nets = keep + [merged]
    return sorted([frozenset(input_net), frozenset(output_net)] + [frozenset(n) for n in nets], key=sorted)


def _check_geometry(spec, candidate):
    geometry = candidate["geometry"]
    polygons = geometry["polygons"]
    width, height = geometry["board"]["width_mm"], geometry["board"]["height_mm"]
    for poly in polygons:
        pts = poly["points"]
        assert len(pts) == 4
        for a, b in zip(pts, pts[1:] + pts[:1]):
            assert abs(a[0] - b[0]) < 1e-9 or abs(a[1] - b[1]) < 1e-9, "edges must be axis-aligned"
        x0, x1, y0, y1 = _rect_bounds(pts)
        assert x0 >= -1e-6 and x1 <= width + 1e-6 and y0 >= -1e-6 and y1 <= height + 1e-6
        assert poly["role"] in {"divider", "phase_line", "resonator", "cross_coupling", "combiner", "feed"}
    ports = {p["name"]: p for p in geometry["ports"]}
    assert ports["P1"]["x"] == 0.0 and ports["P2"]["x"] == pytest.approx(width, abs=1e-6)
    components, bounds, roots = _components(polygons)
    assert sorted(components, key=sorted) == _expected_nets(spec, candidate)
    # Separate nets never come closer than the minimum admitted gap.
    min_gap = np.inf
    for i in range(len(bounds)):
        for j in range(i + 1, len(bounds)):
            if roots[i] == roots[j]:
                continue
            a, b = bounds[i], bounds[j]
            dx = max(a[0] - b[1], b[0] - a[1], 0.0)
            dy = max(a[2] - b[3], b[2] - a[3], 0.0)
            min_gap = min(min_gap, math.hypot(dx, dy))
    assert min_gap >= studio.GAP_MIN_MM - 1e-6
    _assert_lines_do_not_fold_onto_themselves(geometry)
    return geometry


def _assert_lines_do_not_fold_onto_themselves(geometry):
    """Non-adjacent segments of one drawn line keep the minimum gap, so drawn copper length equals modelled length."""
    for el in geometry["elements"]:
        if el["kind"] != "line":
            continue
        rects = [_rect_bounds(r) for r in studio._polyline_rects(el["centerline"], el["width_mm"])]
        for i in range(len(rects)):
            for j in range(i + 2, len(rects)):
                a, b = rects[i], rects[j]
                dx = max(a[0] - b[1], b[0] - a[1], 0.0)
                dy = max(a[2] - b[3], b[2] - a[3], 0.0)
                assert math.hypot(dx, dy) >= studio.GAP_MIN_MM - 1e-6, (el["id"], i, j)


def _check_dimensions(spec, candidate):
    geometry = candidate["geometry"]
    elements = {el["id"]: el for el in geometry["elements"]}
    design = candidate["design"]
    for el in geometry["elements"]:
        if el["kind"] == "line":
            drawn = sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(el["centerline"], el["centerline"][1:]))
            assert drawn == pytest.approx(el["length_mm"], abs=1e-9), el["id"]
    topo = spec["topology"]
    for p, path in enumerate(candidate["paths"]):
        prefix = f"path{p}." if topo["kind"] == "parallel_paths" else ""
        for k, section in enumerate(path["sections"]):
            lower = elements[f"path{p}.section{k}.input"]
            upper = elements[f"path{p}.section{k}.output"]
            for strip in (lower, upper):
                assert strip["width_mm"] == pytest.approx(design[f"{prefix}section{k}.width_mm"], abs=1e-9)
                assert strip["length_mm"] == pytest.approx(design[f"{prefix}section{k}.length_mm"], abs=1e-9)
            centre_gap = abs(lower["centerline"][0][1] - upper["centerline"][0][1]) - design[f"{prefix}section{k}.width_mm"]
            assert centre_gap == pytest.approx(design[f"{prefix}section{k}.gap_mm"], abs=1e-9)
        if topo["kind"] == "parallel_paths":
            for side in ("branch_in", "branch_out"):
                drawn = elements[f"path{p}.{side}"]
                assert drawn["length_mm"] == pytest.approx(candidate["divider"]["branch_length_mm"][p], abs=1e-5)
                if topo["divider"]["mode"] == "free":
                    assert drawn["length_mm"] == pytest.approx(design[f"path{p}.branch_length_mm"], abs=1e-12)
                    assert drawn["width_mm"] == pytest.approx(design[f"path{p}.branch_width_mm"], abs=1e-12)
            if topo["phase"]["mode"] == "free" and f"path{p}.phase" in elements:
                assert elements[f"path{p}.phase"]["length_mm"] == pytest.approx(path["phase_line_length_mm"], abs=1e-5)
    for i, cross in enumerate(candidate["cross_couplings"]):
        assert elements[f"cross{i}"]["length_mm"] == pytest.approx(design[f"cross{i}.line_length_mm"], abs=1e-12)
        assert cross["line_length_mm"] == pytest.approx(design[f"cross{i}.line_length_mm"], abs=1e-5)


def test_seed_geometry_is_drawn_from_the_modelled_dimensions(base_spec, base_seed, headline_seed):
    geometry = _check_geometry(base_spec, base_seed)
    assert geometry["layout_feasible"] is True
    _check_dimensions(base_spec, base_seed)
    # The coupling-matrix seeds of the three-path topology without a cross-coupling channel do not fit the drawn
    # rows; the layout shortfall is reported (and penalized) rather than hidden, and the search removes it.
    seed_geometry = headline_seed[0]["geometry"]
    assert seed_geometry["layout_feasible"] is False and seed_geometry["layout_shortfall_mm"] > 0
    assert any(v["kind"] == "geometry" for v in headline_seed[0]["violations"]) and not headline_seed[0]["feasible"]


def _retained():
    best = json.loads((ARTIFACT / "best_candidate.json").read_text(encoding="utf-8"))
    controls = json.loads((ARTIFACT / "control_candidates.json").read_text(encoding="utf-8"))
    return best, list(zip(controls["controls"], controls["control_specs"]))


def test_retained_designs_are_reproduced_and_drawn_from_their_dimensions(headline_spec):
    best, controls = _retained()
    for spec, candidate in [(headline_spec, best)] + [(studio.normalize_spec(s), c) for c, s in controls]:
        geometry = _check_geometry(spec, candidate)
        assert geometry["layout_feasible"] is True
        _check_dimensions(spec, candidate)
        again = studio.evaluate(spec, candidate["design"])
        np.testing.assert_allclose(again["s21_db"], candidate["s21_db"], rtol=0, atol=2e-6)
        np.testing.assert_allclose(again["objective"]["condition_margins_db"], candidate["objective"]["condition_margins_db"],
                                   rtol=0, atol=2e-6)
        assert again["objective"]["worst_corner"] == candidate["objective"]["worst_corner"]
        assert again["feasible"] == candidate["feasible"]
    assert best["feasible"] is True and best["mask_margin_db"] >= 0
    assert [c["feasible"] for c, _ in controls] == [False, False]


def test_cascade_geometry_is_drawn_from_the_modelled_dimensions(cascade_seed):
    spec, candidate = cascade_seed
    _check_geometry(spec, candidate)
    _check_dimensions(spec, candidate)


def test_ablation_fixes_equal_split_and_removes_phase_lines():
    spec = studio.normalize_spec(_preset("three-path-equal-no-phase-2g45")["spec"])
    candidate = studio.evaluate(spec)
    _, controls = _retained()
    retained, retained_spec = controls[1]
    assert studio.normalize_spec(retained_spec) == spec
    for item in (candidate, retained):
        assert all(v == pytest.approx(100 / 3, abs=1e-3) for v in item["divider"]["nominal_split_percent_from_impedance"])
        assert all(p["phase_line_length_mm"] == 0.0 for p in item["paths"])
        assert not any(k.endswith("phase_deg") or "branch_" in k for k in item["design"])
    # The drawable retained control (its seed does not fit the drawn rows) keeps every drawn dimension.
    _check_geometry(spec, retained)
    _check_dimensions(spec, retained)


def test_three_path_pairing_reproduces_generalized_chebyshev_exactly():
    """Physical basis of the seeds: P synchronously tuned 2-resonator paths realize a degree-2P response."""
    for zeros in ([1.45, -1.45, 1.9, -1.9], []):
        M = transversal_matrix(generalized_chebyshev(6, 15.0, zeros))
        lam = -np.diag(M)[1:-1]
        r21 = M[0, 1:-1] * M[1:-1, -1]
        order = np.argsort(lam)
        np.testing.assert_allclose(lam[order], -lam[order][::-1], atol=1e-9)
        paths = np.zeros((8, 8))
        signs = []
        for p in range(3):
            k = order[5 - p]
            rho, sign = abs(r21[k]), np.sign(r21[k])
            signs.append(sign)
            a, b = 1 + 2 * p, 2 + 2 * p
            paths[a, b] = paths[b, a] = -lam[k]
            paths[0, a] = paths[a, 0] = math.sqrt(2 * rho)
            paths[b, 7] = paths[7, b] = sign * math.sqrt(2 * rho)
        omega = np.linspace(-3, 3, 61)
        np.testing.assert_allclose(np.abs(cm_sparams(paths, omega)["S21"]), np.abs(cm_sparams(M, omega)["S21"]), atol=1e-10)
        assert sorted(signs) == [-1.0, 1.0, 1.0]   # one path must be inverted: the phase-line freedom


def test_search_reports_progress_controls_and_stops(base_spec):
    events = []
    result = studio.run_search(base_spec, {"population": 10, "generations": 3, "max_seconds": 4.0, "seed": 3,
                                           "include_controls": True}, events.append, threading.Event())
    assert result["schema"] == "metaclaw.filter-studio.result/1"
    assert result["status"] == "completed"
    assert CANDIDATE_KEYS <= set(result["best"])
    assert 1 <= len(result["candidates"]) <= 8
    assert [c["source"] for c in result["controls"]] == ["control", "control"]
    assert "cascade" in result["controls"][0]["label"].lower()
    assert result["controls"][1]["label"] == "3 paths, equal split, no phase lines"
    assert all(c["budget_complete"] is True for c in result["controls"]) and result["controls_budget_complete"] is True
    assert result["history"] and set(result["history"][0]) == {"generation", "best_fitness", "mean_fitness",
                                                                 "feasible_fraction", "elapsed_s", "grid"}
    search_events = [e for e in events if e["phase"] == "search"]
    assert {e["generation"] for e in search_events} >= {0, 1, 2, 3}
    for event in events:
        assert set(event) >= {"generation", "generations", "evaluations", "elapsed_s", "best_fitness",
                              "feasible_fraction", "phase", "best", "grid", "job_elapsed_s", "job_evaluations",
                              "control_count"}
        # Emitted best-so-far candidates carry the same full-grid fitness that progress reports.
        if event["best"] is not None:
            assert event["best_fitness"] == pytest.approx(event["best"]["fitness"], abs=1e-6)
    control_events = [e for e in events if e["phase"] == "controls"]
    assert {e["control_index"] for e in control_events} == {0, 1}
    assert control_events[-1]["job_evaluations"] > result["evaluations"]
    assert control_events[-1]["job_elapsed_s"] >= max(e["elapsed_s"] for e in events if e["phase"] != "controls")
    assert any(e["phase"] == "controls" for e in events)
    # Once controls start, every event (their polish included) is labelled "controls" and carries no best.
    first_control = next(i for i, e in enumerate(events) if e["phase"] == "controls")
    assert all(e["phase"] == "controls" and e["best"] is None for e in events[first_control:])
    assert all(e["phase"] in {"search", "polish"} for e in events[:first_control])
    assert result["evaluations"] > 10
    json.dumps(result, allow_nan=False)
    stop = threading.Event()
    stop.set()
    stopped = studio.run_search(base_spec, {"population": 10, "generations": 50, "max_seconds": 30, "seed": 1,
                                            "include_controls": True}, lambda e: None, stop)
    assert stopped["status"] == "stopped" and stopped["controls"] == []


def test_a_control_stopped_early_is_flagged_as_not_same_budget(base_spec):
    stop = threading.Event()

    def progress(event):
        if event["phase"] == "controls":
            stop.set()

    result = studio.run_search(base_spec, {"population": 10, "generations": 3, "max_seconds": 4.0, "seed": 3,
                                           "include_controls": True}, progress, stop)
    assert result["status"] == "stopped"
    assert len(result["controls"]) == 1 and result["controls"][0]["budget_complete"] is False
    assert result["control_runs"][0]["status"] == "stopped"
    assert result["controls_budget_complete"] is False


def test_divider_split_is_the_solved_junction_power(base_spec, base_seed):
    candidate = base_seed
    ctx = studio._context(base_spec)
    x = studio._row_from_design(ctx, candidate["design"])
    bt = studio._decode(ctx, x[None, :])
    net, _, _ = studio._build_network(ctx, bt, np.array([ctx.f_center]))
    sol = net.solve(excite=(0,))
    v = sol.node_voltage("J1")[0, 0]
    power = []
    for p in range(3):
        el = net.element(f"path{p}.piece0")
        current = sol.element_terminal_currents(el.name)[0, 0, el.nodes.index("J1")]
        power.append(0.5 * np.real(v * np.conj(current)))
    # Power delivered to the junction by the feed equals the sum over the paths (Kirchhoff at J1).
    feed = net.element("feed_in")
    i_feed = -sol.element_terminal_currents("feed_in")[0, 0, feed.nodes.index("J1")]
    assert 0.5 * np.real(v * np.conj(i_feed)) == pytest.approx(sum(power), rel=1e-9, abs=1e-15)
    assert candidate["divider"]["split_percent"] == pytest.approx([100 * w / sum(power) for w in power], abs=1e-3)


def test_dissipation_and_cancellation_metrics_follow_the_samples(headline_spec, headline_seed):
    candidate, _ = headline_seed
    s11 = 10 ** (np.array(candidate["s11_db"]) / 20)
    s21 = 10 ** (np.array(candidate["s21_db"]) / 20)
    f = np.array(candidate["frequencies_hz"])
    band = headline_spec["mask"]["passbands"][0]
    inside = (f >= band["start_hz"]) & (f <= band["stop_hz"])
    loss = 1 - s11 ** 2 - s21 ** 2
    assert candidate["metrics"]["passband_max_dissipated_fraction"] == pytest.approx(loss[inside].max(), abs=1e-4)
    assert 0 < candidate["metrics"]["passband_max_dissipated_fraction"] < 1
    stop = np.zeros(f.size, dtype=bool)
    for sb in headline_spec["mask"]["stopbands"]:
        stop |= (f >= sb["start_hz"]) & (f <= sb["stop_hz"])
    largest = np.max([np.array(c["magnitude"]) for c in candidate["path_contributions"]], axis=0)
    depth = np.max(20 * np.log10(largest[stop] / s21[stop]))
    assert candidate["metrics"]["stopband_cancellation_depth_db"] == pytest.approx(depth, abs=1e-3)


def test_tolerance_corners_move_only_the_named_parameter(base_spec, base_seed, headline_seed):
    candidate = base_seed
    corners = candidate["robustness"]["corners"]
    assert [c["corner"].split(" ")[0] for c in corners] == ["er", "er", "h", "h", "under-etch:", "over-etch:"]
    assert all(c["mask_margin_db"] is not None and math.isfinite(c["mask_margin_db"]) for c in corners)
    # A zero-size corner reproduces the nominal margin exactly.
    ctx = studio._context(base_spec)
    x = studio._row_from_design(ctx, candidate["design"])
    s11, s21 = studio._fast_s(ctx, studio._perturbed_batch(studio._decode(ctx, x[None, :]), 0.0, 0.0), ctx.f)
    assert float(studio._margins(ctx, s11, s21)[0].min()) == pytest.approx(candidate["mask_margin_db"], abs=1e-6)
    # The headline's combined corners name every moved parameter.
    combined = headline_seed[0]["robustness"]["corners"][6:]
    assert len(combined) == 8 and all(row["corner"].count(" & ") == 2 for row in combined)


def test_search_is_deterministic_for_a_seed(cascade_seed, monkeypatch):
    # The population search is deterministic for a seed; the least-squares polish is not bit-reproducible (see
    # _search_one: last-bit LAPACK differences change its evaluation count and end point), so it is disabled here.
    spec = _without_robustness(cascade_seed[0])
    monkeypatch.setattr(studio, "FINAL_POLISH_STARTS", 0)
    runs = [studio.run_search(spec, {"population": 8, "generations": 2, "max_seconds": 120, "seed": 11},
                              lambda e: None, threading.Event()) for _ in range(2)]
    first, second = runs[0]["best"]["design"], runs[1]["best"]["design"]
    assert first.keys() == second.keys()
    np.testing.assert_allclose([first[k] for k in first], [second[k] for k in first], rtol=1e-12)
    assert runs[0]["evaluations"] == runs[1]["evaluations"]
    assert runs[0]["best"]["fitness"] <= studio.evaluate(spec)["fitness"] + 1e-9


def test_invalid_search_parameters_are_rejected(headline_spec):
    with pytest.raises(studio.StudioSpecError):
        studio.run_search(headline_spec, {"population": 2}, lambda e: None, threading.Event())
    with pytest.raises(studio.StudioSpecError):
        studio.run_search(headline_spec, {"include_controls": "yes"}, lambda e: None, threading.Event())


def test_exports_are_recomputed_from_dimensions(headline_spec, headline_seed):
    candidate, _ = headline_seed
    body, content_type, filename = studio.export_candidate(headline_spec, candidate, "s2p")
    assert filename.endswith(".s2p") and content_type.startswith("text/plain")
    lines = body.decode("ascii").splitlines()
    assert next(line for line in lines if line.startswith("#")).split() == ["#", "HZ", "S", "RI", "R", "50"]
    rows = np.array([[float(v) for v in line.split()] for line in lines if line and not line.startswith(("!", "#"))])
    assert rows.shape == (len(candidate["frequencies_hz"]), 9)
    s21 = rows[:, 3] + 1j * rows[:, 4]
    s12 = rows[:, 5] + 1j * rows[:, 6]
    np.testing.assert_allclose(20 * np.log10(np.abs(s21)), candidate["s21_db"], atol=1e-5)
    np.testing.assert_allclose(s12, s21, atol=1e-12)
    doc = yaml_io.loads(studio.export_candidate(headline_spec, candidate, "yaml")[0])
    assert doc["candidate"]["id"] == candidate["id"]
    svg = studio.export_candidate(headline_spec, candidate, "svg")[0].decode()
    assert svg.startswith("<svg") and svg.count("<polygon") == len(candidate["geometry"]["polygons"])
    dxf = studio.export_candidate(headline_spec, candidate, "dxf")[0].decode("ascii")
    assert "$INSUNITS" in dxf and dxf.count("LWPOLYLINE") == len(candidate["geometry"]["polygons"]) + 1
    with pytest.raises(studio.StudioSpecError):
        studio.export_candidate(headline_spec, candidate, "gds")


def test_cross_coupling_ablation_changes_only_the_cross_line(base_spec, base_seed):
    ablation = studio.cross_coupling_ablation(base_spec, base_seed["design"])
    np.testing.assert_allclose(ablation["with_cross"]["s21_db"], base_seed["s21_db"], atol=1e-9)
    assert ablation["max_abs_s21_change_db"] > 0
    assert ablation["with_cross"]["mask_margin_db"] == pytest.approx(base_seed["mask_margin_db"], abs=1e-5)


def test_cross_coupling_ablation_reports_corners_with_the_objective_solver(base_spec, base_seed):
    design = base_seed["design"]
    worst = _variant(base_spec, robustness=WORST_CASE)
    ablation = studio.cross_coupling_ablation(worst, design)
    assert ablation["conditions"][0] == "nominal" and len(ablation["conditions"]) == 7
    for key in ("with_cross", "without_cross"):
        margins = ablation[key]["condition_margins_db"]
        assert len(margins) == 7 and ablation[key]["worst_corner_margin_db"] == pytest.approx(min(margins), abs=1e-6)
        assert ablation[key]["mask_margin_db"] == pytest.approx(margins[0], abs=1e-6)
    assert ablation["with_cross"]["condition_margins_db"][0] == pytest.approx(base_seed["mask_margin_db"], abs=1e-5)
    assert ablation["with_cross"]["condition_margins_db"][1:] == pytest.approx(
        [row["mask_margin_db"] for row in base_seed["robustness"]["corners"]], abs=1e-4)
    # A zero-size corner through the stacked solver equals the nodal solve, with and without the drawn line.
    zero = studio.cross_coupling_ablation(_variant(base_spec, robustness={"mode": "worst_case", "corners": [{"er_delta": 0.0}]}),
                                          design)
    for key in ("with_cross", "without_cross"):
        nominal, corner = zero[key]["condition_margins_db"]
        assert corner == pytest.approx(nominal, abs=1e-6)


# ---------------------------------------------------------------------------
# Objective options: worst-case tolerance corners, passband extras, path power floor
# ---------------------------------------------------------------------------

def _variant(spec, *, robustness=None, passband=None, topology=None):
    spec = copy.deepcopy(spec)
    if robustness is not None:
        spec["robustness"] = robustness
    spec["mask"]["passbands"][0].update(passband or {})
    spec["topology"].update(topology or {})
    return studio.normalize_spec(spec)


WORST_CASE = {"mode": "worst_case", "corners": None}


def _passband_samples(spec, candidate):
    f = np.array(candidate["frequencies_hz"])
    band = spec["mask"]["passbands"][0]
    return (f >= band["start_hz"]) & (f <= band["stop_hz"])


def test_objective_fields_validate_and_round_trip(base_spec, headline_spec):
    assert "robustness" not in base_spec and "min_path_power_fraction" not in base_spec["topology"]
    assert set(base_spec["mask"]["passbands"][0]) == {"start_hz", "stop_hz", "min_s21_db", "max_s11_db"}
    assert headline_spec["robustness"]["mode"] == "worst_case" and len(headline_spec["robustness"]["corners"]) == 14
    assert headline_spec["mask"]["passbands"][0]["max_dissipated_fraction"] == 0.48
    worst = _variant(base_spec, robustness={"mode": "worst_case"})
    assert worst["robustness"] == {"mode": "worst_case", "corners": None}
    corners = [{"label": "hot and thin", "er_delta": 0.05, "h_fraction": -0.05}, {"etch_mm": -0.013}]
    full = _variant(base_spec, robustness={"mode": "worst_case", "corners": corners},
                    passband={"max_dissipated_fraction": 0.4, "max_group_delay_ripple_ns": None},
                    topology={"min_path_power_fraction": 0.0})
    assert full["robustness"]["corners"] == [{"label": "hot and thin", "er_delta": 0.05, "h_fraction": -0.05, "etch_mm": 0.0},
                                             {"er_delta": 0.0, "h_fraction": 0.0, "etch_mm": -0.013}]
    assert full["mask"]["passbands"][0]["max_dissipated_fraction"] == 0.4
    assert full["mask"]["passbands"][0]["max_group_delay_ripple_ns"] is None
    assert full["topology"]["min_path_power_fraction"] == 0.0
    assert studio.normalize_spec(full) == full and studio.normalize_spec(worst) == worst
    assert len(studio.tolerance_corners()) == 6 and len(studio.tolerance_corners(combined=True)) == 14
    ctx = studio._context(full)
    assert [c.label for c in ctx.corners] == ["hot and thin", "over-etch: widths -13 um, gaps +13 um"]
    for bad, message in [
        (dict(robustness={"mode": "robust"}), "robustness.mode"),
        (dict(robustness={"mode": "worst_case", "corners": []}), "corners"),
        (dict(robustness={"mode": "worst_case", "corners": [{"er_delta": 0.9}]}), "at most"),
        (dict(robustness={"mode": "worst_case", "corners": [{"etch_um": 13}]}), "unknown"),
        (dict(robustness={"mode": "worst_case", "extra": 1}), "unknown"),
        (dict(passband={"max_dissipated_fraction": 1.5}), "max_dissipated_fraction"),
        (dict(passband={"max_group_delay_ripple_ns": -1}), "max_group_delay_ripple_ns"),
        (dict(topology={"min_path_power_fraction": 0.5}), "min_path_power_fraction"),
    ]:
        with pytest.raises(studio.StudioSpecError, match=message):
            _variant(base_spec, **bad)


def test_worst_case_fitness_bounds_nominal_and_corners_move_the_response(base_spec):
    nominal_ctx = studio._context(base_spec)
    worst_ctx = studio._context(_variant(base_spec, robustness=WORST_CASE))
    X_seed, _, _ = studio._seed_design(nominal_ctx)
    U = np.vstack([studio._to_unit(nominal_ctx, X_seed[:3]), np.random.default_rng(2).random((5, len(nominal_ctx.params)))])
    X = studio._to_physical(nominal_ctx, U)
    nominal, worst = studio._score(nominal_ctx, X), studio._score(worst_ctx, X)
    assert np.all(worst["fitness"] >= nominal["fitness"] - 1e-9)
    assert np.all(worst["margin"] <= nominal["margin"])
    assert worst["condition_margins"].shape == (8, 7) and nominal["condition_margins"].shape == (8, 1)
    np.testing.assert_allclose(worst["condition_margins"][:, 0], nominal["margin"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(worst["margin"], worst["condition_margins"].min(axis=1))
    per_condition = np.sum(np.minimum(worst["margins"].reshape(8, 7, -1), 0) ** 2, axis=2)
    np.testing.assert_allclose(worst["fitness"], per_condition.max(axis=1) + studio.GEOMETRY_PENALTY_WEIGHT * worst["shortfall"] ** 2)
    bt = studio._decode(worst_ctx, X)
    s11, s21 = studio._fast_s(worst_ctx, bt, worst_ctx.f)
    c11, c21 = studio._corner_s(worst_ctx, bt, worst_ctx.corners)
    assert c21.shape == (6,) + s21.shape
    for k in range(6):
        assert np.max(np.abs(c21[k] - s21)) > 1e-3 and np.max(np.abs(c11[k] - s11)) > 1e-3
    # A zero-size corner is the nominal design: the worst case then equals the nominal objective.
    zero = studio._context(_variant(base_spec, robustness={"mode": "worst_case", "corners": [{"er_delta": 0.0}]}))
    same = studio._score(zero, X)
    np.testing.assert_allclose(same["fitness"], nominal["fitness"], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(same["margin"], nominal["margin"], rtol=0, atol=1e-9)


@pytest.mark.parametrize("preset_id", [HEADLINE, "cascade-baseline-2g45", "three-path-equal-no-phase-2g45",
                                       "two-path-divider-pla", "cross-coupled-base"])
def test_stacked_corner_evaluation_equals_a_loop_over_corners(preset_id, monkeypatch):
    head = studio.normalize_spec(_preset(HEADLINE)["spec"])
    source = _nominal_base(head) if preset_id == "cross-coupled-base" else studio.normalize_spec(_preset(preset_id)["spec"])
    spec = dict(source, robustness={"mode": "worst_case", "corners": studio.tolerance_corners(combined=True)})
    ctx = studio._context(spec)
    bt = studio._decode(ctx, studio._to_physical(ctx, np.random.default_rng(4).random((5, len(ctx.params)))))
    loop11, loop21 = studio._corner_s_loop(ctx, bt, ctx.corners)
    for rows in (studio.MAX_STACKED_ROWS, 10_000, 1):   # production blocks, all corners in one solve, one per call
        monkeypatch.setattr(studio, "MAX_STACKED_ROWS", rows)
        s11, s21 = studio._corner_s(ctx, bt, ctx.corners)
        np.testing.assert_allclose(s11, loop11, rtol=0, atol=1e-12)
        np.testing.assert_allclose(s21, loop21, rtol=0, atol=1e-12)
    # Without robustness corners the report falls back to the one-at-a-time corners.
    default = studio._context(_without_robustness(source))
    assert [(c.er_delta, c.h_fraction, c.etch_mm) for c in default.corners] == [
        (-0.05, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, -0.05, 0.0), (0.0, 0.05, 0.0), (0.0, 0.0, 0.013), (0.0, 0.0, -0.013)]


def test_per_row_perturbations_equal_single_corner_solves(headline_spec):
    ctx = studio._context(headline_spec)
    X = studio._to_physical(ctx, np.random.default_rng(8).random((5, len(ctx.params))))
    er = np.array([-0.05, 0.02, 0.0, 0.05, -0.01])
    h = np.array([0.0, -0.05, 0.03, 0.05, 0.0])
    etch = np.array([0.013, 0.0, -0.01, 0.013, 0.0])
    s11, s21 = studio._rows_s(ctx, X, er, h, etch)
    for i in range(5):
        corner = studio._Corner(label="row", er_delta=er[i], h_fraction=h[i], etch_mm=etch[i])
        a11, a21 = studio._corner_s_loop(ctx, studio._decode(ctx, X[i:i + 1]), [corner])
        np.testing.assert_allclose(s11[i], a11[0, 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(s21[i], a21[0, 0], rtol=0, atol=1e-12)


def test_tolerance_monte_carlo_is_deterministic_and_counts_passing_boards(headline_spec, headline_seed):
    design = headline_seed[0]["design"]
    mc = studio.tolerance_monte_carlo(headline_spec, design, samples=12, length_errors_mm=(0.0, 0.05), seed=3)
    assert mc == studio.tolerance_monte_carlo(headline_spec, design, samples=12, length_errors_mm=(0.0, 0.05), seed=3)
    assert mc["samples"] == 12 and mc["box"] == {"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": 0.013}
    # A zero length error re-solves exactly the substrate/etch boards.
    assert {k: v for k, v in mc["with_length_errors"][0].items() if k != "length_error_mm"} == mc["substrate_and_etch"]
    ctx = studio._context(headline_spec)
    x = studio._row_from_design(ctx, design)
    rng = np.random.default_rng(3)
    er, h, etch = (rng.uniform(-limit, limit, 12) for limit in (0.05, 0.05, 0.013))
    worst = []
    for i in range(12):
        corner = studio._Corner(label="board", er_delta=er[i], h_fraction=h[i], etch_mm=etch[i])
        c11, c21 = studio._corner_s_loop(ctx, studio._decode(ctx, x[None, :]), [corner])
        worst.append(float(studio._margins(ctx, c11[0], c21[0]).min()))
    assert mc["substrate_and_etch"]["pass_fraction"] == pytest.approx(np.mean(np.array(worst) >= 0), abs=1e-6)
    assert mc["substrate_and_etch"]["margin_db_p50"] == pytest.approx(np.percentile(worst, 50), abs=1e-4)
    with pytest.raises(studio.StudioSpecError, match="samples"):
        studio.tolerance_monte_carlo(headline_spec, design, samples=0)


def test_pruned_trial_scoring_selects_exactly_like_full_scoring(headline_spec):
    ctx = studio._context(headline_spec)
    X_seed, _, _ = studio._seed_design(ctx)
    rng = np.random.default_rng(9)
    base = studio._to_unit(ctx, X_seed[:1])
    U = np.clip(base + rng.normal(0, 0.02, (24, base.shape[1])), 0, 1)
    T = np.clip(U + rng.normal(0, 0.01, U.shape), 0, 1)
    targets = studio._score(ctx, studio._to_physical(ctx, U))
    bound = studio._rank_key(targets["fitness"], targets["margin"])
    full = studio._score(ctx, studio._to_physical(ctx, T))
    order = np.argsort(np.median(targets["condition_margins"][:, 1:], axis=0), kind="stable")
    pruned = studio._score(ctx, studio._to_physical(ctx, T), bound=bound, corner_order=order)
    wins_full = studio._rank_key(full["fitness"], full["margin"]) <= bound
    wins_pruned = studio._rank_key(pruned["fitness"], pruned["margin"]) <= bound
    np.testing.assert_array_equal(wins_pruned, wins_full)
    assert wins_full.any() and (~wins_full).any()
    np.testing.assert_allclose(pruned["fitness"][wins_full], full["fitness"][wins_full], rtol=1e-12)
    np.testing.assert_allclose(pruned["margin"][wins_full], full["margin"][wins_full], rtol=0, atol=1e-12)
    assert full["solves"] == 24 * 15 and pruned["solves"] < full["solves"]
    assert np.all(np.isinf(pruned["fitness"][np.isnan(pruned["condition_margins"]).any(axis=1)]))


def test_polish_residuals_aim_above_the_path_floor(headline_spec, headline_seed):
    ctx = studio._context(headline_spec)
    U = studio._to_unit(ctx, studio._row_from_design(ctx, headline_seed[0]["design"])[None, :])
    score = studio._score(ctx, studio._to_physical(ctx, U))
    low = float(score["min_path_share"][0])
    target = 0.5 + max(float(score["margin"][0]), 0.0)
    for slack_points, expected in ((0.2, 0.3), (0.6, 0.0), (-0.4, 0.9)):
        floored = dataclasses.replace(ctx, min_path_fraction=low - slack_points / 100)
        residuals = studio._polish_residuals(floored, U, target)
        sc = studio._score(floored, studio._to_physical(ctx, U))
        assert residuals.shape[1] == sc["margins"].shape[1] + 2
        np.testing.assert_allclose(residuals[0, :-2], np.maximum(-(sc["margins"][0] - target), 0.0))
        assert residuals[0, -1] == pytest.approx(math.sqrt(15) * expected, abs=1e-6)
        # The objective itself only penalizes shares below the floor.
        assert sc["power_deficit"][0] == pytest.approx(max(-slack_points, 0.0), abs=1e-6)
    assert studio.POLISH_TARGET_PATH_SHARE_POINTS == 0.5
    # With the nominal objective one condition is scored, so the share residual carries unit weight.
    nominal = dataclasses.replace(studio._context(_without_robustness(headline_spec)), min_path_fraction=low - 0.002)
    assert studio._polish_residuals(nominal, U, target)[0, -1] == pytest.approx(0.3, abs=1e-6)


def test_dissipation_limit_enters_margins_fitness_and_violations(base_spec, base_seed):
    base = base_seed
    tight_spec = _variant(base_spec, passband={"max_dissipated_fraction": 0.2})
    tight = studio.evaluate(tight_spec, base["design"])
    inside = _passband_samples(base_spec, base)
    delivered = 10 ** (np.array(base["s11_db"]) / 10) + 10 ** (np.array(base["s21_db"]) / 10)
    margin = 10 * np.log10(delivered[inside]) - 10 * np.log10(0.8)
    assert margin.min() < 0   # the seed dissipates more than 20 % somewhere in the passband
    assert tight["mask_margin_db"] == pytest.approx(min(base["mask_margin_db"], margin.min()), abs=1e-4)
    assert tight["fitness"] == pytest.approx(base["fitness"] + np.sum(np.minimum(margin, 0) ** 2), rel=1e-5)
    item = next(v for v in tight["violations"] if v["kind"] == "passband_dissipation")
    assert item["unit"] == "fraction" and item["limit"] == 0.2
    assert item["value"] == pytest.approx(1 - delivered[inside].min(), abs=1e-5)
    assert item["margin_db"] == pytest.approx(margin.min(), abs=1e-4)
    assert item["value_db"] - item["limit_db"] == pytest.approx(item["margin_db"], abs=1e-9)
    assert not tight["feasible"]
    loose = studio.evaluate(_variant(base_spec, passband={"max_dissipated_fraction": 0.99}), base["design"])
    assert loose["fitness"] == pytest.approx(base["fitness"], rel=1e-12)
    assert not any(v["kind"] == "passband_dissipation" for v in loose["violations"])
    np.testing.assert_array_equal(loose["s21_db"], base["s21_db"])


def test_group_delay_ripple_limit_enters_margins_fitness_and_violations(base_spec, base_seed):
    base = base_seed
    inside = _passband_samples(base_spec, base)
    delay = np.array(base["group_delay_ns"])[inside]
    ripple = delay.max() - delay.min()
    assert base["metrics"]["passband_group_delay_ripple_ns"] == pytest.approx(ripple, abs=1e-5)
    limit = 0.5 * ripple
    tight = studio.evaluate(_variant(base_spec, passband={"max_group_delay_ripple_ns": limit}), base["design"])
    margin = studio.GROUP_DELAY_DB_PER_DECADE * math.log10(limit / ripple)
    assert margin == pytest.approx(-6.0206, abs=1e-3)
    item = next(v for v in tight["violations"] if v["kind"] == "passband_group_delay_ripple")
    assert (item["unit"], item["limit"]) == ("ns", limit)
    assert item["value"] == pytest.approx(ripple, abs=1e-5) and item["margin_db"] == pytest.approx(margin, abs=1e-4)
    assert item["frequency_hz"] == base["frequencies_hz"][int(np.nonzero(inside)[0][np.argmax(delay)])]
    assert tight["mask_margin_db"] == pytest.approx(min(base["mask_margin_db"], margin), abs=1e-4)
    assert tight["fitness"] == pytest.approx(base["fitness"] + margin ** 2, rel=1e-5)
    loose = studio.evaluate(_variant(base_spec, passband={"max_group_delay_ripple_ns": 2 * ripple}), base["design"])
    assert loose["fitness"] == pytest.approx(base["fitness"], rel=1e-12)
    # The coarse search grid keeps every sample the passband group delay uses, so its ripple is the full-grid one.
    ctx = studio._context(_variant(base_spec, passband={"max_group_delay_ripple_ns": limit}))
    coarse = studio._coarse_context(ctx)
    X = studio._to_physical(ctx, np.random.default_rng(1).random((4, len(ctx.params))))
    bt = studio._decode(ctx, X)

    def ripple_margin(context):
        column = 0
        for _, _, kind, sel, _ in context.mask_rows["rows"]:
            if kind == "passband_group_delay_ripple":
                return studio._margins(context, *studio._fast_s(context, bt, context.f))[:, column]
            column += sel.size
        raise AssertionError("no group-delay row")

    np.testing.assert_allclose(ripple_margin(coarse), ripple_margin(ctx), rtol=0, atol=1e-9)
    assert coarse.f.size < ctx.f.size


def test_path_power_floor_penalizes_weak_or_circulating_paths(base_spec, base_seed):
    base = base_seed
    ctx0 = studio._context(base_spec)
    x = studio._row_from_design(ctx0, base["design"])
    bt = studio._decode(ctx0, x[None, :])
    shares = studio._path_power_shares(ctx0, bt)[0]
    nodal = studio._junction_power_split(ctx0, bt, [f"path{p}.piece0" for p in range(3)])
    np.testing.assert_allclose(shares, np.array(nodal) / 100, rtol=0, atol=1e-9)
    np.testing.assert_allclose(shares, np.array(base["divider"]["split_percent"]) / 100, rtol=0, atol=1e-6)
    floor = min(1 / 3, float(shares.min()) + 0.05)
    spec = _variant(base_spec, topology={"min_path_power_fraction": floor})
    floored = studio.evaluate(spec, base["design"])
    deficit = 100 * (floor - max(shares.min(), studio.PATH_SHARE_CLIP[0]))
    assert floored["objective"]["path_power_deficit_percent"] == pytest.approx(deficit, rel=1e-6)
    assert floored["fitness"] == pytest.approx(base["fitness"] + studio.PATH_POWER_PENALTY_WEIGHT * deficit ** 2, rel=1e-6)
    assert floored["mask_margin_db"] == base["mask_margin_db"] and not floored["feasible"]
    item = next(v for v in floored["violations"] if v["kind"] == "path_power")
    assert item["path"] == int(np.argmin(shares)) and item["unit"] == "percent"
    assert item["value_db"] == pytest.approx(100 * shares.min(), rel=1e-9) and item["limit_db"] == pytest.approx(100 * floor)
    score = studio._score(studio._context(spec), x[None, :])
    assert score["fitness"][0] == pytest.approx(floored["fitness"], rel=1e-6)
    lenient = studio.evaluate(_variant(base_spec, topology={"min_path_power_fraction": -1.0}), base["design"])
    assert lenient["fitness"] == pytest.approx(base["fitness"], rel=1e-12)
    assert not any(v["kind"] == "path_power" for v in lenient["violations"])


def test_nominal_objective_block_is_unchanged_by_an_explicit_nominal_mode(base_spec, base_seed):
    base = base_seed
    objective = base["objective"]
    assert objective["mode"] == "nominal" and objective["corners_evaluated"] == ["nominal"]
    assert objective["nominal_margin_db"] == objective["worst_corner_margin_db"] == base["mask_margin_db"]
    assert objective["worst_corner"] == "nominal" and objective["worst_corner_deltas"] is None
    assert base["robustness"]["in_objective"] is False and len(base["robustness"]["corners"]) == 6
    assert "6 substrate and etch corners in robustness are reported, not scored" in base["fidelity"]["verdict_scope"]
    explicit = studio.evaluate(_variant(base_spec, robustness={"mode": "nominal"}), base["design"])
    for key in ("fitness", "mask_margin_db", "s21_db", "s11_db", "violations", "objective", "robustness"):
        assert explicit[key] == base[key], key


def test_worst_case_candidate_objective_matches_search_score_and_report(base_spec, base_seed):
    base = base_seed
    spec = _variant(base_spec, robustness=WORST_CASE)
    candidate = studio.evaluate(spec, base["design"])
    objective, report = candidate["objective"], candidate["robustness"]
    assert CANDIDATE_KEYS <= set(candidate)
    assert objective["mode"] == "worst_case" and report["in_objective"] is True
    assert objective["corners_evaluated"] == ["nominal"] + [c["corner"] for c in report["corners"]]
    assert objective["nominal_margin_db"] == pytest.approx(base["mask_margin_db"], abs=1e-9)
    assert candidate["mask_margin_db"] == objective["worst_corner_margin_db"]
    assert objective["worst_corner_margin_db"] == pytest.approx(min(objective["nominal_margin_db"], report["worst_margin_db"]), abs=1e-4)
    assert objective["worst_corner"] == objective["corners_evaluated"][int(np.argmin(objective["condition_margins_db"]))]
    for row, value in zip(report["corners"], objective["condition_margins_db"][1:]):
        assert row["mask_margin_db"] == pytest.approx(value, abs=1e-4)
    ctx = studio._context(spec)
    x = studio._row_from_design(ctx, candidate["design"])
    assert studio._score(ctx, x[None, :])["fitness"][0] == pytest.approx(candidate["fitness"], rel=1e-6)
    assert candidate["fitness"] >= base["fitness"]
    corner_rows = [v for v in candidate["violations"] if "corner" in v]
    assert {v["corner"] for v in corner_rows} == {c["corner"] for c in report["corners"] if not c["meets_mask"]}
    assert "nominal" in candidate["fidelity"]["verdict_scope"] and "corner" in candidate["fidelity"]["verdict_scope"]
    json.dumps(candidate, allow_nan=False)


def test_negative_controls_inherit_the_objective_and_run_it(headline_spec):
    spec = _variant(headline_spec, robustness={"mode": "worst_case", "corners": studio.tolerance_corners(combined=True)},
                    passband={"max_dissipated_fraction": 0.6, "max_group_delay_ripple_ns": 400.0},
                    topology={"min_path_power_fraction": 0.0})
    (_, cascade), (_, ablation) = studio.control_specs(spec)
    for control in (cascade, ablation):
        assert control["robustness"] == spec["robustness"] and control["mask"] == spec["mask"]
        assert control["topology"]["min_path_power_fraction"] == 0.0
    result = studio.run_search(spec, {"population": 8, "generations": 2, "max_seconds": 3.0, "seed": 5,
                                      "include_controls": True}, lambda e: None, threading.Event())
    assert result["objective"]["mode"] == "worst_case" and result["objective"]["conditions_per_evaluation"] == 15
    assert result["objective"]["network_solves"] > 15 * 8
    headline_conditions = result["best"]["objective"]["corners_evaluated"]
    assert len(headline_conditions) == 15
    for run in result["control_runs"]:
        assert run["objective_mode"] == "worst_case" and run["status"] == "completed"
    for control in result["controls"]:
        assert control["objective"]["mode"] == "worst_case"
        assert control["objective"]["corners_evaluated"] == headline_conditions
        assert control["control_spec"]["robustness"] == spec["robustness"]
        assert control["mask_margin_db"] == control["objective"]["worst_corner_margin_db"]
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------------------
# Retained demonstration artifact
# ---------------------------------------------------------------------------

def test_condition_diagnostics_matches_the_candidate_and_scales_loss(headline_spec):
    candidate = studio.evaluate(headline_spec)
    diag = studio.condition_diagnostics(headline_spec, candidate["design"], conductor_factors=(1.0, 1.3), tan_d_factor=1.2)
    assert diag["conditions"] == 1 + len(headline_spec["robustness"]["corners"])
    assert diag["worst_margin_db"] == pytest.approx(candidate["mask_margin_db"], abs=1e-3)
    assert diag["binding"]["worst"]["margin_db"] == pytest.approx(diag["worst_margin_db"], abs=1e-3)
    assert diag["binding"]["nominal"]["margin_db"] == pytest.approx(candidate["objective"]["nominal_margin_db"], abs=1e-3)
    same, rough, lossy = diag["loss"]
    assert same["worst_margin_db"] == pytest.approx(diag["worst_margin_db"], abs=1e-6)
    assert rough["conductor_factor"] == 1.3 and lossy["tan_d_factor"] == 1.2
    share = diag["passband_min_path_share_all_conditions"]
    assert share["share"] <= candidate["metrics"]["passband_min_path_power_share"] + 1e-9
    json.dumps(diag, allow_nan=False)


ARTIFACT = REPO / studio.HEADLINE_ARTIFACT


def test_retained_artifact_matches_the_headline_preset_and_its_story(headline_spec):
    spec = json.loads((ARTIFACT / "spec.json").read_text(encoding="utf-8"))
    search = json.loads((ARTIFACT / "search.json").read_text(encoding="utf-8"))
    summary = json.loads((ARTIFACT / "summary.json").read_text(encoding="utf-8"))
    head = _preset(HEADLINE)
    assert studio.normalize_spec(spec) == headline_spec
    assert search["preset"] == HEADLINE and search["search"] == head["search"] and search["story"] == head["story"]
    assert summary["engine"] == search["engine"] == studio.STUDIO_VERSION
    ranges = demo.headline_ranges(summary)
    assert ranges["seeds"] >= 5 and ranges["seeds"] == len(search["seeds"])
    for runs in (summary["headline"], summary["cross_coupled_variant"], summary["nominal_only"]):
        assert all(run["search"]["max_seconds"] == head["search"]["max_seconds"] for run in runs)
    # Every number in the story and in the preset claim limits is the retained artifact's measured range.
    for key, words in (("cascade_worst_db", "in-line cascade fails that check by"),
                       ("ablation_worst_db", "divider and no delay lines fail by")):
        shortfall = [-v for v in ranges[key]]
        assert min(shortfall) > 0
        assert f"{words} {min(shortfall):.1f}-{max(shortfall):.1f} dB" in head["story"]
    claims = " ".join(head["claim_limits"])
    heads = summary["headline"]
    worst = ranges["headline_worst_db"]
    assert ranges["headline_strict"] == ranges["seeds"] and min(worst) >= 0
    assert (f"In the {ranges['seeds']} retained searches the margin at the worst corner was only "
            f"{min(worst):+.2f} to {max(worst):+.2f} dB") in claims
    monte_carlo = [t["best"]["monte_carlo"] for t in heads]
    assert all(mc["substrate_and_etch"]["pass_fraction"] == 1.0 for mc in monte_carlo)
    assert f"{monte_carlo[0]['samples']} random boards inside that box all passed for every retained design" in claims
    share = lambda amplitude: [next(row["pass_fraction"] for row in mc["with_length_errors"]
                                    if row["length_error_mm"] == amplitude) for mc in monte_carlo]
    span = lambda values: f"{round(100 * min(values))}-{round(100 * max(values))} %"
    assert f"{span(share(0.05))} passed with random +-0.05 mm" in claims and f"{span(share(0.10))} with +-0.10 mm" in claims
    # Report-only diagnostics: loss sensitivity, path shares at every condition, cancellation reliance.
    assert all("diagnostics" in r for t in heads for r in [t["best"]] + t["controls"])
    for case, words in (("conductor loss K=1.1", "at K=1.1"), ("conductor loss K=1.2", "at K=1.2"),
                        ("conductor loss K=1.5", "at K=1.5"), ("tan_d x1.1", "tan_d 10 % high gives")):
        values = ranges["loss_worst_db"][case]
        text = f"{min(values):+.2f} to {max(values):+.2f} dB"
        fails = sum(v < 0 for v in values)
        phrase = f"{text} {words} (" if words.startswith("at") else f"{words} {text} ("
        assert phrase in claims, case
        tail = claims[claims.index(phrase) + len(phrase):][:24]
        assert tail.startswith("all fail" if fails == len(values) else f"{fails} of {len(values)}"), case
    shares = ranges["all_conditions_min_path_share"]
    assert f"all 15 conditions the weakest path carries {100 * min(shares):.1f}-{100 * max(shares):.1f} %" in claims
    over = ranges["strongest_path_over_limit_db"]
    assert f"the strongest single path alone is {min(over):.1f}-{max(over):.1f} dB" in claims
    assert all(t["best"]["diagnostics"]["worst_margin_db"] == pytest.approx(t["best"]["mask_margin_db"], abs=1e-3)
               for t in heads)
    gaps = [g for t in heads for g in t["best"]["gaps_below_0p2_mm"]]
    assert f"Several coupled gaps are {min(gaps):.3f}-{max(gaps):.3f} mm" in claims
    evaluations = ranges["evaluations"]
    assert f"({min(evaluations):,}-{max(evaluations):,} evaluations per 150 s search" in claims
    assert min(evaluations) >= head["evaluations_warning_below"]
    cascade_nominal = [-v for v in ranges["cascade_nominal_db"]]
    assert min(cascade_nominal) > 0 and f"misses by only {min(cascade_nominal):.2f}-{max(cascade_nominal):.2f} dB" in claims
    paper, corner = ranges["nominal_only_nominal_db"], [-v for v in ranges["nominal_only_worst_db"]]
    assert (f"shows {min(paper):+.2f} to {max(paper):+.2f} dB of margin on paper but misses by {min(corner):.2f} to "
            f"{max(corner):.2f} dB at its worst corner") in claims
    assert all(t["controls"][0]["objective"]["nominal_margin_db"] >= 0 for t in summary["nominal_only"])
    readme = (ARTIFACT / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Filter Studio demonstration") and summary["generated_at"] in readme
    assert "## Verdict" in readme and "## Claim limits" in readme and "not a yield estimate" in readme
    size = sum(path.stat().st_size for path in ARTIFACT.iterdir())
    assert size < 2_000_000
