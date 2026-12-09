"""Hydra-6 physical PCB realization (FIL-005): frozen case, drawable topology, dimension-driven response, search,
CAD readback, independent reference and prepared (never launched) canonical HFSS export.

Everything here is quasi-static component-model evidence of the drawn copper on the declared PLA stackup; nothing
is full-wave or measured.  Searches use tiny budgets; no external solver runs.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from filterlib import branched_network as bn  # noqa: E402
from filterlib import branched_studio as studio  # noqa: E402
from filterlib import hydra_pcb  # noqa: E402
from filterlib import hydra_pcb_reference as reference  # noqa: E402
from filterlib.parallel_paths import HYDRA6_FIXED_CROSS_COUPLINGS, hydra6_spec, three_path_sparameters  # noqa: E402
from filterlib.response import cm_sparams_bandpass  # noqa: E402
from filterlib.synthesis import generalized_chebyshev, transversal_matrix  # noqa: E402

CASE = hydra_pcb.case()
F0, BW = CASE["f0_hz"], CASE["bw_hz"]
# Frozen in docs/roadmap/evidence/2026-09-22/filter-progress.md (F01) before any physical result.
ZERO_HZ = [2211774867.315513, 2308731777.425665, 2599918199.040615, 2736013029.281400]
PASSBAND_HZ = [2342048320.570254, 2542048320.570254]
DERIVED = {"min_s21_db": -10.0, "max_s11_db": -14.5, "max_dissipated_fraction": 0.86,
           "lower_stop_db": -36.0, "upper_stop_db": -44.5}
REFERENCE_TOL = 1e-6      # independent assembly vs engine, identical dimensions
READBACK_S_TOL = 1e-5     # reanalysis of six-decimal CAD dimensions vs the reported response
READBACK_DIM_TOL = 2e-5   # mm


def _complex_s(spec, candidate):
    return reference.engine_touchstone(spec, candidate)


@pytest.fixture(scope="module")
def spec():
    return hydra_pcb.studio_spec()


@pytest.fixture(scope="module")
def seed_design(spec):
    return hydra_pcb.seed_design(spec)


@pytest.fixture(scope="module")
def seed_candidate(spec, seed_design):
    return studio.evaluate(spec, seed_design)


# ---------------------------------------------------------------------------
# F01: the recorded case, frozen
# ---------------------------------------------------------------------------

def test_case_freezes_the_recorded_requirement():
    recorded = hydra6_spec()
    assert (CASE["f0_hz"], CASE["bw_hz"], CASE["return_loss_db"]) == (recorded.f0_hz, recorded.bw_hz, recorded.return_loss_db)
    assert CASE["tx_zeros"] == list(recorded.tx_zeros) == [-2.4, -1.35, 1.55, 2.8]
    assert CASE["order"] == 6 and CASE["z0_ohm"] == 50.0
    np.testing.assert_allclose(CASE["zero_frequencies_hz"], ZERO_HZ, atol=1.0)
    np.testing.assert_allclose(CASE["passband_hz"], PASSBAND_HZ, atol=1.0)
    assert math.isclose(CASE["passband_hz"][0] * CASE["passband_hz"][1], F0 ** 2, rel_tol=1e-12)
    assert math.isclose(CASE["passband_hz"][1] - CASE["passband_hz"][0], BW, rel_tol=1e-12)
    assert CASE["modes"] == ["Ax", "Ay", "Bx", "By", "Cx", "Cy"] and len(CASE["paths"]) == 3
    assert {(tuple(c["nodes"]), c["value"]) for c in CASE["recorded_cross_couplings"]} == \
        {(c.nodes, c.value) for c in HYDRA6_FIXED_CROSS_COUPLINGS}
    pla = {k: v for k, v in studio.SUBSTRATES[1].items() if k != "label"}
    assert CASE["substrate"] == pla == {"id": "pla-1.0", "er": 2.70, "h_mm": 1.0, "tan_d": 0.009, "t_um": 60.0,
                                        "sigma_s_per_m": 5.8e7}
    assert "5.0 mm 50 ohm" in CASE["ports"] and "unresolved" in CASE["geometry_bounds"]["note"]


def test_band_convention_matches_the_response_module():
    for z in CASE["tx_zeros"]:
        f = hydra_pcb.omega_to_hz(z, F0, BW)
        assert math.isclose(hydra_pcb.hz_to_omega(f, F0, BW), z, abs_tol=1e-12)
    # The lossless recorded response has its transmission nulls exactly at the frozen zero frequencies.
    synth = generalized_chebyshev(6, 20.0, CASE["tx_zeros"])
    s = cm_sparams_bandpass(transversal_matrix(synth), np.array(ZERO_HZ), F0, BW)
    assert np.all(np.abs(s["S21"]) < 1e-6)
    edges = cm_sparams_bandpass(transversal_matrix(synth), np.array(PASSBAND_HZ), F0, BW)
    np.testing.assert_allclose(20 * np.log10(np.abs(edges["S11"])), -20.0, atol=1e-3)


def test_derived_mask_follows_the_frozen_rules(spec):
    derived = hydra_pcb.derived_mask(F0, BW, 20.0, CASE["tx_zeros"], CASE["substrate"])
    q = derived["basis"]["material_q"]
    assert 100.0 < q < 105.0 and math.isclose(hydra_pcb.material_q(CASE["substrate"], F0)["width_mm"], 2.699, abs_tol=2e-3)
    band = derived["mask"]["passbands"][0]
    np.testing.assert_allclose([band["start_hz"], band["stop_hz"]], PASSBAND_HZ, atol=1.0)
    assert (band["min_s21_db"], band["max_s11_db"], band["max_dissipated_fraction"]) == \
        (DERIVED["min_s21_db"], DERIVED["max_s11_db"], DERIVED["max_dissipated_fraction"])
    lower, upper = derived["mask"]["stopbands"]
    assert lower["max_s21_db"] == DERIVED["lower_stop_db"] and upper["max_s21_db"] == DERIVED["upper_stop_db"]
    assert math.isclose(lower["start_hz"], hydra_pcb.omega_to_hz(-3.0, F0, BW), abs_tol=1.0)
    assert math.isclose(lower["stop_hz"], ZERO_HZ[1] - BW / 40, abs_tol=1.0)
    assert math.isclose(upper["start_hz"], ZERO_HZ[2] + BW / 40, abs_tol=1.0)
    assert math.isclose(upper["stop_hz"], hydra_pcb.omega_to_hz(3.0, F0, BW), abs_tol=1.0)
    proj = derived["basis"]["projection_in_band"]
    assert proj["min_s21_db"] > band["min_s21_db"] and proj["max_s11_db"] < band["max_s11_db"]
    assert "user acceptance values unspecified" in derived["basis"]["label"]
    assert spec["mask"] == derived["mask"] and spec["substrate"] == CASE["substrate"] and spec["z0_ohm"] == 50.0
    # A lower-loss stackup projects a looser floor: the mask is material-derived, not a free parameter.
    lossless = dict(CASE["substrate"], tan_d=0.0)
    assert hydra_pcb.derived_mask(F0, BW, 20.0, CASE["tx_zeros"], lossless)["mask"]["passbands"][0]["min_s21_db"] > -5.0


# ---------------------------------------------------------------------------
# F02: drawable topology and the matrix-driven seed
# ---------------------------------------------------------------------------

def test_drawable_two_line_graph_is_circuit_exact():
    result = hydra_pcb.circuit_targets(F0, BW, 20.0, CASE["tx_zeros"])
    assert result.exact and result.residual < 1e-6
    assert result.topology.cross_edges == frozenset({(2, 4), (3, 6)})       # Ay-By, Bx-Cy
    assert hydra_pcb.TOPOLOGY_DECISION["physical_edges"] == ["Ay-By", "Bx-Cy"]
    targets = hydra_pcb.hydra_pcb_targets(result, F0, BW)
    assert targets["circuit_exact"] and len(targets["paths"]) == 3
    assert [p["modes"] for p in targets["paths"]] == [["Ax", "Ay"], ["Bx", "By"], ["Cx", "Cy"]]
    source = [p["source_coupling_m"] for p in targets["paths"]]
    load = [p["load_coupling_m"] for p in targets["paths"]]
    assert len({round(abs(v), 3) for v in source}) == 3 and len({round(abs(v), 3) for v in load}) == 3
    assert all(abs(d) > 0.1 for p in targets["paths"] for d in p["detuning_m"])
    frequencies = [f for p in targets["paths"] for f in p["resonant_frequency_hz"]]
    assert all(PASSBAND_HZ[0] - BW / 2 < f < PASSBAND_HZ[1] + BW / 2 for f in frequencies)
    assert math.isclose(sum(p["source_power_share"] for p in targets["paths"]), 1.0, abs_tol=1e-12)
    assert sorted(c["labels"] for c in targets["cross_couplings"]) == [["Ay", "By"], ["Bx", "Cy"]]
    assert {c["sign"] for c in targets["cross_couplings"]} == {-1}
    # The exact fit reproduces the recorded response: the same nulls and the same 20 dB ripple level.
    f = np.array(sorted(ZERO_HZ + PASSBAND_HZ))
    s = three_path_sparameters(result, f, F0, BW)
    at_zero = np.isin(f, ZERO_HZ)
    assert np.all(np.abs(s["S21"][at_zero]) < 1e-6)
    np.testing.assert_allclose(20 * np.log10(np.abs(s["S11"][~at_zero])), -20.0, atol=1e-3)


def test_graph_without_interpath_lines_is_not_exact():
    result = hydra_pcb.circuit_targets(F0, BW, 20.0, CASE["tx_zeros"], cross_couplings=(), n_starts=2)
    assert not result.exact and result.residual > 1e-3


def test_seed_maps_every_circuit_quantity_to_a_physical_dof(spec, seed_design):
    ctx = studio._context(spec)
    studio._row_from_design(ctx, seed_design)          # every value inside the engine's bounds
    for p in range(3):
        for name in ("branch_width_mm", "branch_length_mm", "phase_deg"):
            assert f"path{p}.{name}" in seed_design
        for k in range(3):
            for name in ("width_mm", "gap_mm", "length_mm"):
                assert f"path{p}.section{k}.{name}" in seed_design
    assert {k for k in seed_design if k.endswith("tap_segment_mm")} == {
        "path0.resonator1.tap_segment_mm", "path1.resonator1.tap_segment_mm",
        "path1.resonator0.tap_segment_mm", "path2.resonator1.tap_segment_mm"}
    assert {k for k in seed_design if k.startswith("cross")} == {f"cross{c}.{n}" for c in (0, 1) for n in ("line_width_mm", "line_length_mm")}
    targets = hydra_pcb.hydra_pcb_targets(hydra_pcb.circuit_targets(F0, BW, 20.0, CASE["tx_zeros"]), F0, BW)
    widths = [seed_design[f"path{p}.branch_width_mm"] for p in range(3)]
    assert len({round(w, 4) for w in widths}) == 3                                     # unequal feeds
    order = np.argsort([-p["source_power_share"] for p in targets["paths"]])
    assert widths[order[0]] > widths[order[1]] > widths[order[2]]                        # larger share, wider branch
    for path in targets["paths"]:
        p = path["path"]
        assert seed_design[f"path{p}.phase_deg"] == (180.0 if path["sign"] < 0 else 0.0)  # sign -> phase line
        first = seed_design[f"path{p}.section0.length_mm"] + seed_design[f"path{p}.section1.length_mm"]
        second = seed_design[f"path{p}.section1.length_mm"] + seed_design[f"path{p}.section2.length_mm"]
        f_first, f_second = path["resonant_frequency_hz"]
        assert (first > second) == (f_first < f_second)                                  # detuning -> lengths
    for c in targets["cross_couplings"]:
        a, b = c["a"], c["b"]
        oa = seed_design[f"path{a['path']}.resonator{a['resonator']}.tap_offset_mm"]
        ob = seed_design[f"path{b['path']}.resonator{b['resonator']}.tap_offset_mm"]
        assert oa != 0 and ob != 0 and np.sign(oa * ob) == c["sign"]                     # cross sign -> tap signs
    strong = seed_design["path0.resonator1.tap_offset_mm"]
    weak = seed_design["path2.resonator1.tap_offset_mm"]
    assert abs(strong) > abs(weak)                                                       # magnitude -> offset
    assert seed_design["cross0.line_length_mm"] > 5.0 and seed_design["cross1.line_length_mm"] > 5.0


def test_seed_candidate_is_a_drawn_six_resonator_three_path_board(spec, seed_candidate):
    cand = seed_candidate
    geometry = cand["geometry"]
    assert geometry["layout_feasible"] and geometry["layout_shortfall_mm"] == 0.0
    assert len(cand["paths"]) == 3 and all(len(p["resonators"]) == 2 for p in cand["paths"])
    rects = studio._rects_from_polygons(geometry["polygons"])
    strips = [r for r in rects if r.role == "resonator"]
    assert len(strips) == 18 + 4                                            # 3 paths x 3 sections x 2 strips + 4 tap segments
    assert sorted(el["id"] for el in geometry["elements"] if el["role"] == "cross_coupling") == ["cross0", "cross1"]
    assert len(cand["cross_couplings"]) == 2 and all(c["electrical_deg_at_center"] > 0 for c in cand["cross_couplings"])
    assert len({round(z, 3) for z in cand["divider"]["branch_impedance_ohm"]}) == 3
    w, h = geometry["board"]["width_mm"], geometry["board"]["height_mm"]
    assert all(0 <= x <= w and 0 <= y <= h for poly in geometry["polygons"] for x, y in poly["points"])
    ports = {p["name"]: p for p in geometry["ports"]}
    assert ports["P1"]["x"] == 0.0 and math.isclose(ports["P2"]["x"], w, abs_tol=1e-6)
    assert math.isclose(ports["P1"]["width_mm"], 2.699, abs_tol=2e-3)
    # Resonator and phase-line copper of different paths never overlaps (divider and combiner branches share the
    # junction nodes by design) and every coupled gap stays at or above the engine floor.
    by_path = {}
    for r in rects:
        if r.path is not None and r.role in ("resonator", "phase_line"):
            by_path.setdefault(r.path, []).append(r)
    for pa in by_path:
        for pb in by_path:
            if pa < pb:
                assert all(a.overlap(b) == 0.0 for a in by_path[pa] for b in by_path[pb])
    assert min(s["gap_mm"] for p in cand["paths"] for s in p["sections"]) >= studio.GAP_MIN_MM - 1e-9
    assert cand["fidelity"]["model"] == studio.MODEL_ID and cand["fidelity"]["full_wave_validation"] == "not_run"


# ---------------------------------------------------------------------------
# F03: the response comes from the drawn dimensions and materials
# ---------------------------------------------------------------------------

def _perturbed_response(spec, design, *, design_patch=None, substrate_patch=None):
    spec2 = copy.deepcopy(spec)
    if substrate_patch:
        spec2["substrate"].update(substrate_patch)
    spec2 = studio.normalize_spec(spec2)
    design2 = dict(design, **(design_patch or {}))
    return _complex_s(spec2, studio.evaluate(spec2, design2))[1]


def test_response_changes_with_each_drawn_dimension_and_material(spec, seed_design, seed_candidate):
    _, base = _complex_s(spec, seed_candidate)
    cases = {
        "resonator length": dict(design_patch={"path1.section1.length_mm": seed_design["path1.section1.length_mm"] + 0.5}),
        "coupled gap": dict(design_patch={"path0.section1.gap_mm": seed_design["path0.section1.gap_mm"] * 1.2}),
        "permittivity": dict(substrate_patch={"er": 2.75}),
        "loss tangent": dict(substrate_patch={"tan_d": 0.02}),
        "conductivity": dict(substrate_patch={"sigma_s_per_m": 1.0e7}),
    }
    for label, patch in cases.items():
        delta = np.max(np.abs(_perturbed_response(spec, seed_design, **patch) - base))
        assert delta > 1e-3, label
    # Higher loss tangent lowers the delivered power everywhere in band (dissipation grows).
    lossy = _perturbed_response(spec, seed_design, substrate_patch={"tan_d": 0.02})
    band = (np.array(seed_candidate["frequencies_hz"]) >= PASSBAND_HZ[0]) & (np.array(seed_candidate["frequencies_hz"]) <= PASSBAND_HZ[1])
    delivered = lambda s: np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
    assert np.all(delivered(lossy)[band] < delivered(base)[band])
    # Copper thickness is a declared neglected effect of this quasi-static model (zero-thickness impedances; it
    # only gates loss admission), so the response is identical for 35 um and 60 um copper: reported, not hidden.
    thin = _perturbed_response(spec, seed_design, substrate_patch={"t_um": 35.0})
    assert np.max(np.abs(thin - base)) < 1e-12
    assert any("finite copper thickness" in item for item in seed_candidate["fidelity"]["neglected"])


def test_all_loss_enters_through_the_material_attenuation(spec, seed_design, monkeypatch):
    """With the attenuation formula forced to zero the drawn network is unitary: no assumed Q exists anywhere."""
    monkeypatch.setattr(bn, "microstrip_attenuation", lambda f, w, er, ee, z, za, tand, sigma, include_conductor_loss=True:
                        np.zeros(np.broadcast(np.asarray(f, dtype=float), np.asarray(ee, dtype=float)).shape))
    _, s = _complex_s(spec, studio.evaluate(spec, seed_design))
    gram = np.swapaxes(s.conj(), 1, 2) @ s
    assert np.max(np.abs(gram - np.eye(2))) < 1e-8
    monkeypatch.undo()
    _, lossy = _complex_s(spec, studio.evaluate(spec, seed_design))
    dissipated = 1 - np.abs(lossy[:, 0, 0]) ** 2 - np.abs(lossy[:, 1, 0]) ** 2
    assert dissipated.max() > 0.1


def test_evaluate_never_consumes_the_seed_hint_or_a_target_response(spec, seed_design, seed_candidate, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("evaluate must not synthesize or read the target circuit")
    monkeypatch.setattr(hydra_pcb, "circuit_targets", forbidden)
    monkeypatch.setattr(hydra_pcb, "matrix_seed_rows", forbidden)
    same = studio.evaluate(spec, seed_design)
    no_hint = copy.deepcopy(spec)
    no_hint.pop("seed")
    other_hint = copy.deepcopy(spec)
    other_hint["seed"]["tx_zeros"] = [-2.0, 2.0]
    for variant in (studio.normalize_spec(no_hint), studio.normalize_spec(other_hint)):
        alt = studio.evaluate(variant, seed_design)
        assert alt["s21_db"] == same["s21_db"] and alt["s11_db"] == same["s11_db"] == seed_candidate["s11_db"]
        assert alt["design"] == same["design"]


def test_full_complex_two_port_data_reference_and_grid_are_retained(spec, seed_candidate):
    body, mime, name = studio.export_candidate(spec, seed_candidate, "s2p")
    text = body.decode("ascii")
    assert "# HZ S RI R 50" in text and name.endswith(".s2p") and "full-wave validation not run" in text
    f, s = _complex_s(spec, seed_candidate)
    np.testing.assert_allclose(f, seed_candidate["frequencies_hz"], rtol=0, atol=1e-6)
    assert f.size == len(seed_candidate["frequencies_hz"]) and f.size >= spec["points"]
    assert np.max(np.abs(s[:, 0, 1] - s[:, 1, 0])) < 1e-12                     # reciprocal
    assert np.max(np.abs(s[:, 0, 0] - s[:, 1, 1])) > 1e-3                      # unequal feeds: S22 differs from S11
    np.testing.assert_allclose(20 * np.log10(np.abs(s[:, 1, 0])), seed_candidate["s21_db"], atol=2e-6)
    np.testing.assert_allclose(20 * np.log10(np.abs(s[:, 0, 0])), seed_candidate["s11_db"], atol=2e-6)
    np.testing.assert_allclose(np.degrees(np.angle(s[:, 1, 0])), seed_candidate["s21_phase_deg"], atol=2e-6)


# ---------------------------------------------------------------------------
# F04: bounded tuning through run_search and the runtime service (tiny budgets)
# ---------------------------------------------------------------------------

TINY = {"population": 8, "generations": 2, "max_seconds": 3.0, "seed": 1, "include_controls": False}


def test_seed_hint_validation_and_controls(spec):
    assert spec["seed"] == {"kind": "hydra6_three_path", "f0_hz": F0, "bw_hz": BW, "return_loss_db": 20.0,
                            "tx_zeros": [-2.4, -1.35, 1.55, 2.8]}
    bad = copy.deepcopy(spec)
    bad["seed"]["tx_zeros"] = [0.5]
    with pytest.raises(studio.StudioSpecError, match="outside the passband"):
        studio.normalize_spec(bad)
    cascade = copy.deepcopy(spec)
    cascade["topology"] = {"kind": "cascade", "paths": 1, "resonators_per_path": [6], "cross_couplings": [],
                           "divider": {"mode": "equal", "split_percent": None}, "phase": {"mode": "zero", "deg": None}}
    with pytest.raises(studio.StudioSpecError, match="three parallel paths"):
        studio.normalize_spec(cascade)
    (_, control_cascade), (_, ablation) = studio.control_specs(spec)
    assert "seed" not in control_cascade and ablation["seed"] == spec["seed"]
    studio.validate_search_inputs(spec, dict(TINY, include_controls=True))


def test_matrix_seed_enters_the_search_and_short_search_completes(spec):
    ctx = studio._context(spec)
    X, groups = studio._seed_rows(ctx)
    assert X.shape[0] > 3 and set(groups) >= {3, 4, 5}                        # engine prototypes plus three matrix groups
    events = []
    result = studio.run_search(spec, TINY, events.append, threading.Event())
    assert result["status"] == "completed" and result["best"]["geometry"]["polygons"]
    assert result["evaluations"] > X.shape[0] and math.isfinite(result["best"]["fitness"])
    assert result["best"]["fidelity"]["response_source"].startswith("nodal admittance solve")


def test_service_runs_the_preset_in_process_and_exports(tmp_path):
    from filter_studio_service import FilterStudioService

    preset = next(p for p in studio.presets()["presets"] if p["id"] == hydra_pcb.PRESET_ID)
    assert preset["spec"]["seed"]["kind"] == "hydra6_three_path" and preset["search"]["max_seconds"] <= 600
    service = FilterStudioService(tmp_path / "jobs")
    started = service.start({"spec": preset["spec"], "search": TINY}, owner="lane")
    assert service.wait(started["job_id"], 120.0)
    status = service.status(started["job_id"], "lane")
    assert status["status"] == "completed" and status["result"]["best"]["geometry"]["layout_feasible"] is not None
    for fmt in ("yaml", "dxf", "s2p", "svg"):
        body, mime, filename = service.export(started["job_id"], None, fmt, "lane")
        assert body and filename.endswith(f".{fmt}")
    yaml_body, _, _ = service.export(started["job_id"], None, "yaml", "lane")
    best = status["result"]["best"]
    if best["geometry"]["layout_feasible"]:
        readback = studio.read_candidate_geometry(yaml_body, "yaml")
        assert readback["spec"]["seed"] == preset["spec"]["seed"]
        assert readback["design_record_max_diff_mm"] <= READBACK_DIM_TOL
    else:
        # A 3 s search may end on a layout-infeasible incumbent; its stretched copper is refused, never read back.
        with pytest.raises(studio.StudioSpecError, match="not feasible"):
            studio.read_candidate_geometry(yaml_body, "yaml")


def test_changed_requirements_change_mask_fit_and_dimensions(spec, seed_design):
    variants = {
        "f0 2.40 GHz": dict(f0_hz=2.40e9),
        "BW 150 MHz": dict(bw_hz=150e6),
        "er 2.57": dict(substrate=dict(CASE["substrate"], er=2.57)),
    }
    for label, kwargs in variants.items():
        other = hydra_pcb.studio_spec(**kwargs)
        if "substrate" in kwargs:
            # A permittivity change leaves the band (and, after 0.5 dB rounding, the derived mask) alone but changes
            # the material Q slightly and every drawn dimension.
            assert other["mask"]["passbands"] == spec["mask"]["passbands"]
            assert hydra_pcb.material_q(kwargs["substrate"], F0)["q_unloaded"] != hydra_pcb.material_q(CASE["substrate"], F0)["q_unloaded"]
        else:
            assert other["mask"] != spec["mask"], label
        design = hydra_pcb.seed_design(other)
        assert max(abs(design[k] - seed_design[k]) for k in seed_design) > 1e-3, label
        cand = studio.evaluate(other, design)
        assert cand["geometry"]["layout_feasible"], label
    lower = hydra_pcb.studio_spec(f0_hz=2.40e9)
    assert lower["mask"]["passbands"][0]["start_hz"] < spec["mask"]["passbands"][0]["start_hz"]
    lower_design = hydra_pcb.seed_design(lower)
    assert lower_design["path1.section1.length_mm"] > seed_design["path1.section1.length_mm"]   # longer resonators
    # Different zeros need a fresh exact fit on the same drawable graph; exactness is reported, never assumed.
    zeros = [-2.0, -1.5, 1.4, 2.2]
    result = hydra_pcb.circuit_targets(F0, BW, 20.0, zeros, n_starts=3)
    assert result.residual < 1e-2
    changed = hydra_pcb.studio_spec(tx_zeros=zeros)
    assert changed["seed"]["tx_zeros"] == zeros and changed["mask"]["stopbands"][0]["stop_hz"] < spec["mask"]["stopbands"][0]["stop_hz"]


def test_legacy_design_route_payload_carries_the_physical_realization(spec, seed_candidate):
    """Body the shared app.py patch returns for technology microstrip_parallel_paths (see the lane record)."""
    cfg = {"f0_hz": F0, "bw_hz": BW, "order": 6, "return_loss_db": 20.0, "tx_zeros": list(CASE["tx_zeros"]),
           "topology": "parallel_3x2_6", "technology": hydra_pcb.PHYSICAL_TECHNOLOGY, "z0": 50.0,
           "substrate": {"name": "PLA", "er": 2.70, "h_mm": 1.0, "tand": 0.009, "metal_thickness_um": 60.0},
           "cross_couplings": [{"nodes": [2, 4], "value": 0.2838156675243346}]}
    payload = hydra_pcb.physical_design_payload(cfg, parse_log=["parsed"])
    assert payload["success"] and payload["route"] == "physical" and payload["spec"]["technology"] == "microstrip_parallel_paths"
    assert payload["spec"]["substrate"]["id"] == "pla-1.0" and payload["geometry"] is None and payload["evidence"] is None
    physical = payload["physical"]
    assert physical["preset_id"] == hydra_pcb.PRESET_ID and physical["studio_spec"] == spec
    assert physical["candidate"]["design"] == seed_candidate["design"]
    assert physical["candidate"]["s21_db"] == payload["response"]["s21_db"] == seed_candidate["s21_db"]
    assert payload["response"]["qu_estimate"] is None and "no assumed Q" in payload["response"]["source"]
    assert physical["targets"]["circuit_exact"] and physical["topology_decision"]["physical_edges"] == ["Ay-By", "Bx-Cy"]
    assert physical["recorded_pins_not_used_by_physical_route"] == cfg["cross_couplings"]
    assert {row["kind"] for row in physical["mask_rows"]} == {"passband_s21", "passband_s11", "stopband_s21"}
    studio.validate_search_inputs(physical["studio_request"]["spec"], physical["studio_request"]["search"])
    assert payload["design_log"][0] == "parsed" and any("no assumed Qu" in line for line in payload["design_log"])
    with pytest.raises(ValueError, match="parallel_3x2_6"):
        hydra_pcb.physical_design_payload(dict(cfg, topology="folded"))
    custom = hydra_pcb.physical_design_payload(dict(cfg, substrate={"name": "PLA-B", "er": 2.57, "h_mm": 0.8, "tand": 0.012, "metal_thickness_um": 35.0}))
    assert custom["spec"]["substrate"]["id"] == "PLA-B" and custom["physical"]["candidate"]["design"] != seed_candidate["design"]
    # A stackup the engine's own admission rejects fails closed: the 0.10 mm gap floor needs gap/h >= 0.1 (h <= 1.0 mm)
    # and the 0.15 mm strip floor needs w/h >= 0.1 (h <= 1.5 mm), so 1.6 mm FR4 is refused with the engine's reason.
    with pytest.raises(ValueError, match="physical realization rejected"):
        hydra_pcb.physical_design_payload(dict(cfg, substrate={"name": "FR4", "er": 4.3, "h_mm": 1.6, "tand": 0.02, "metal_thickness_um": 35.0}))


# ---------------------------------------------------------------------------
# F05: independent reference and prepared canonical HFSS export
# ---------------------------------------------------------------------------

def test_independent_scikit_rf_assembly_matches_the_engine(spec, seed_candidate):
    body, _, _ = studio.export_candidate(spec, seed_candidate, "yaml")
    design = studio.import_candidate_geometry(body, "yaml")
    report = reference.compare_with_engine(spec, design, tolerance=REFERENCE_TOL)
    assert report["within_tolerance"] and report["max_abs_delta"] < REFERENCE_TOL
    assert report["points"] == len(seed_candidate["frequencies_hz"]) and "not full-wave, not measured" in report["label"]
    assert report["reference_reciprocity_max_abs"] < 1e-12
    variant = reference.compare_with_engine(spec, design, tolerance=REFERENCE_TOL, single_line_model="mline")
    assert variant["within_tolerance"] and variant["max_abs_delta"] < REFERENCE_TOL


def test_canonical_hfss_simir_is_prepared_from_the_drawn_copper_without_launch(spec, seed_candidate):
    from adapters.hfss_adapter import HfssPyaedtAdapter

    prepared = hydra_pcb.prepare_hfss_simir(spec, seed_candidate, created_at="2026-09-22T00:00:00Z")
    assert prepared["launched"] is False and prepared["solver_execution_verified"] is False
    doc = prepared["simir"]
    assert prepared["partition"]["original_polygons"] == len(seed_candidate["geometry"]["elements"]) <= 128
    assert prepared["partition"]["rectangles"] >= prepared["partition"]["original_polygons"]
    assert doc["excitations"][0]["waveform"]["impedance"]["value"] == 50 and len(doc["excitations"]) == 2
    material = doc["materials"][0]
    assert material["name"] == "pla-1.0"
    assessment = HfssPyaedtAdapter().assess(doc)
    assert assessment.compatible
    assert not [x for x in assessment.losses if x.severity.value in {"warning", "error"}]
    geometry = hydra_pcb.canonical_hfss_geometry(seed_candidate["geometry"], f0_hz=F0, bw_hz=BW)
    assert geometry["substrate"]["metal_thickness_um"] == 60.0 and geometry["meta"] == {"f0_hz": F0, "bw_hz": BW}
    assert {p["edge"] for p in geometry["ports"]} == {"west", "east"}


# ---------------------------------------------------------------------------
# F06: CAD readback round trips
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["yaml", "dxf"])
def test_exported_cad_reads_back_to_the_same_design_and_response(spec, seed_candidate, fmt):
    body, _, _ = studio.export_candidate(spec, seed_candidate, fmt)
    report = studio.read_candidate_geometry(body, fmt, spec if fmt == "dxf" else None)
    assert report["format"] == fmt and report["polygons"] == len(seed_candidate["geometry"]["polygons"])
    assert report["max_polygon_error_mm"] <= studio.READBACK_POLYGON_TOL_MM
    design = report["design"]
    assert set(design) == set(seed_candidate["design"])
    assert max(abs(design[k] - seed_candidate["design"][k]) for k in design) <= READBACK_DIM_TOL
    _, original = _complex_s(spec, seed_candidate)
    _, again = _complex_s(spec, studio.evaluate(spec, design))
    assert np.max(np.abs(again - original)) <= READBACK_S_TOL
    if fmt == "dxf":
        text = body.decode("ascii")
        assert "TOP_RESONATOR_PATH0" in text and "TOP_CROSS_COUPLING" in text and "BOARD" in text
        with pytest.raises(studio.StudioSpecError, match="needs the spec"):
            studio.read_candidate_geometry(body, "dxf")


def test_readback_ignores_stored_design_and_responses_but_not_the_copper(spec, seed_candidate):
    from metaclaw_core import yaml_io

    body, _, _ = studio.export_candidate(spec, seed_candidate, "yaml")
    doc = yaml_io.loads(body.decode("utf-8"))
    tampered = copy.deepcopy(doc)
    tampered["candidate"]["design"]["path1.section1.length_mm"] += 3.0
    tampered["candidate"]["s21_db"] = [0.0] * len(tampered["candidate"]["s21_db"])
    tampered["candidate"].pop("frequencies_hz")
    design = studio.import_candidate_geometry(yaml_io.dumps(tampered), "yaml")
    assert math.isclose(design["path1.section1.length_mm"], seed_candidate["design"]["path1.section1.length_mm"], abs_tol=READBACK_DIM_TOL)
    moved = copy.deepcopy(doc)
    strip = next(p for p in moved["candidate"]["geometry"]["polygons"] if p["role"] == "resonator" and p["path"] == 1)
    strip["points"] = [[x + 0.05, y] for x, y in strip["points"]]
    with pytest.raises(studio.StudioSpecError):
        studio.import_candidate_geometry(yaml_io.dumps(moved), "yaml")
    wrong_spec = copy.deepcopy(spec)
    wrong_spec["substrate"]["er"] = 2.75
    with pytest.raises(studio.StudioSpecError, match="does not match"):
        studio.read_candidate_geometry(body, "yaml", wrong_spec)
