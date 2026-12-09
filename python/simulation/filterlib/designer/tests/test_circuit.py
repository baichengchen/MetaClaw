"""Real drawn-network checks; no EM/fabrication qualification is inferred."""
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import numpy.typing  # Installed scikit-rf needs numpy.typing initialized.
import pytest
from scipy.optimize import brentq

from simulation.filterlib.designer import analytic, circuit, layout, microstrip
from simulation.filterlib.designer.contracts import (
    ContractError, FilterRequirement, Layer, Substrate, insertion_loss_db,
    return_loss_db, unpack_s_matrix,
)
from simulation.filterlib.designer.drc import check
from simulation.filterlib.designer.synthesis import synthesize

TOPOLOGIES = ("stepped_impedance_lowpass", "parallel_coupled_bandpass",
              "hairpin_bandpass", "stub_bandstop")


@lru_cache(None)
def _case(topology, lossless=False):
    sub = Substrate("ro4350b", 3.66, 0. if lossless else .0037, .762e-3,
                    source="explicit Rogers design Dk; user-specified stack")
    if topology == TOPOLOGIES[0]:
        requirement = FilterRequirement("lowpass", passband_high_hz=2.45e9, substrate=sub)
        prototype = "butterworth"
    else:
        f0, bw = (2.4e9, 1.2e9) if topology == TOPOLOGIES[3] else (5.8e9, 200e6)
        lo = (-bw+math.sqrt(bw*bw+4*f0*f0))/2
        requirement = FilterRequirement("bandstop" if topology == TOPOLOGIES[3] else "bandpass",
                                        lo, lo+bw, ripple_db=.5, substrate=sub)
        prototype = "butterworth" if topology == TOPOLOGIES[3] else "chebyshev"
    synthesis = synthesize(requirement, topology, prototype, 3)
    design = layout.generate(requirement, synthesis)
    if lossless:
        design = replace(design, conductivity_s_per_m=None).finalize()
    return requirement, synthesis, design


def _matrix(design, frequencies):
    return unpack_s_matrix(circuit.response(design, frequencies).s_matrix)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_demonstrators_report_actual_circuit_versus_analytic(topology):
    req, syn, design = _case(topology)
    assert check(design) == []
    f0 = syn.cutoff_hz or syn.center_hz
    f = np.unique(np.r_[np.linspace(.5*f0, 1.5*f0, 2401), f0,
                        req.passband_low_hz or .5*f0, req.passband_high_hz])
    ev = circuit.response(design, f)
    s = unpack_s_matrix(ev.s_matrix)
    ideal = unpack_s_matrix(analytic.response(syn, f, req.port_z0_ohm).s_matrix)
    il, rl = insertion_loss_db(s[:, 1, 0]), return_loss_db(s[:, 0, 0])
    ai = insertion_loss_db(ideal[:, 1, 0])
    centre = np.argmin(abs(f-f0))
    if req.filter_class == "lowpass":
        feature = brentq(lambda hz: insertion_loss_db(_matrix(design, [hz])[0, 1, 0])-10*math.log10(2), .8*f0, 1.2*f0)
        ideal_feature = brentq(lambda hz: insertion_loss_db(unpack_s_matrix(analytic.response(syn, [hz], 50).s_matrix)[0, 1, 0])-10*math.log10(2), .8*f0, 1.2*f0)
        mask = f <= f0
        # A short-line seed plus uncalibrated shoulder C should reproduce the
        # ideal distributed cutoff within 3%, not promise the requested mask.
        assert abs(feature/ideal_feature-1) < .03
        assert abs(il[centre]-ai[centre]) < .5
    elif req.filter_class == "bandpass":
        window = (f > .95*f0) & (f < 1.05*f0)
        feature = f[window][np.argmin(il[window])]
        ideal_feature = f[window][np.argmin(ai[window])]
        mask = (f >= req.passband_low_hz) & (f <= req.passband_high_hz)
        # Uncalibrated modal dispersion, bends and taps: a 2% centre guard
        # and <6 dB coupled / <8 dB hairpin band IL are explicit first-order
        # guards. Hairpins retain residual asynchronous loading: pair-derived
        # gaps do not synchronously retune all three U resonators, so their
        # shifted upper edge has extra reflection beyond the ~3 dB loss.
        # They DO NOT establish a 0.5 dB/15 dB user-mask pass or EM accuracy.
        assert abs(feature/f0-1) < .02
        assert np.max(il[mask]) < (8 if topology == "hairpin_bandpass" else 6)
        assert il[centre] < 4
        assert rl[centre] > 8
    else:
        feature, ideal_feature = f[np.argmax(il)], f[np.argmax(ai)]
        mask = (f < req.passband_low_hz) | (f > req.passband_high_hz)
        assert abs(feature/f0-1) < .005
        assert il[centre] > 60
        assert "FBW exceeds 20%" in " ".join(syn.validity_warnings)
    shift = (feature/ideal_feature-1)*100
    complex_error = np.max(abs(s-ideal))
    print(f"{topology}: circuit_feature_hz={feature:.9g}, analytic_feature_hz={ideal_feature:.9g}, "
          f"shift_pct={shift:.6f}, center_IL_db={il[centre]:.6f}, center_RL_db={rl[centre]:.6f}, "
          f"band_max_IL_db={max(il[mask]):.6f}, band_min_RL_db={min(rl[mask]):.6f}, "
          f"max_complex_S_error={complex_error:.6g}")
    assert ev.fidelity == "circuit" and ev.badge == "circuit_only"
    assert ev.engine == "circuit:filterlib.designer" and ev.design_revision == design.revision
    assert ev.status == "completed" and not ev.qualifications
    assert ev.reciprocity_observed < 1e-9
    assert ev.passivity_max_singular_value <= 1+1e-9
    assert "radiation" in " ".join(ev.warnings)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_pec_lossless_limit_is_unitary_reciprocal_within_one_part_per_billion(topology):
    _, syn, design = _case(topology, True)
    f0 = syn.cutoff_hz or syn.center_hz
    ev = circuit.response(design, np.linspace(.6*f0, 1.4*f0, 401))
    s = unpack_s_matrix(ev.s_matrix)
    np.testing.assert_allclose(s.conj().transpose(0, 2, 1) @ s,
                               np.broadcast_to(np.eye(2), s.shape), atol=1e-9)
    assert ev.reciprocity_observed < 1e-9
    assert ev.passivity_max_singular_value <= 1+1e-9
    assert "idealised: no conductor loss" in ev.warnings


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_response_tracks_drawn_length_updates_instead_of_replaying_synthesis(topology):
    _, syn, design = _case(topology)
    key = next(k for k in design.parameters if k.startswith(("l_section_", "l_coupled_", "l_res_", "l_stub_")))
    edited = layout.regenerate(design, {key: 1.03*design.parameters[key]})
    f0 = syn.cutoff_hz or syn.center_hz
    f = np.linspace(.95*f0, 1.05*f0, 111)
    assert edited.revision != design.revision
    assert np.max(abs(_matrix(edited, f)-_matrix(design, f))) > .02
    assert edited.synthesis_ref == design.synthesis_ref


def test_stepped_network_against_independent_skrf_distributed_cascade():
    skrf = pytest.importorskip("skrf")
    req, _, design = _case(TOPOLOGIES[0])
    sub, p = req.substrate, design.parameters
    f = np.linspace(.5e9, 3e9, 77)
    frequency = skrf.Frequency.from_f(f, unit="Hz")

    def line(w, length):
        z, ee = microstrip.microstrip_z0_eeff(w, sub, f)
        losses = microstrip.line_attenuation(w, sub, f)
        gamma = losses["alpha_c"]+losses["alpha_d"]+2j*np.pi*f/microstrip.C0*np.sqrt(ee)
        return skrf.media.DefinedGammaZ0(frequency, z0_port=50, z0=z, gamma=gamma).line(length, unit="m")

    widths = [p["w_feed_m"], *(p[f"w_section_{i}_m"] for i in range(1, 4)), p["w_feed_m"]]
    reference = line(widths[0], p["l_feed_m"])
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        narrow, wide = sorted((a, b))
        # Independent transcription of the documented engineering shoulder
        # model, not an independent validation of its physical accuracy.
        delta = .5*(microstrip.open_end_extension_m(wide, sub)-microstrip.open_end_extension_m(narrow, sub))*(1-narrow/wide)
        z, ee = microstrip.microstrip_z0_eeff(wide, sub, 0)
        y = 2j*np.pi*f*delta*np.sqrt(ee)/(microstrip.C0*z)
        a_matrix = np.broadcast_to(np.eye(2, dtype=complex), (f.size, 2, 2)).copy()
        a_matrix[:, 1, 0] = y
        reference = reference ** skrf.Network(frequency=frequency, a=a_matrix, z0=50)
        reference = reference ** line(b, p[f"l_section_{i+1}_m"] if i < 3 else p["l_feed_m"])
    np.testing.assert_allclose(_matrix(design, f), reference.s, atol=5e-13)


def test_single_stub_pec_closed_form_includes_drawn_open_end_and_reference_planes():
    sub = Substrate("lossless", 3.66, 0., .762e-3)
    f0, bw = 2.4e9, 1.2e9
    lo = (-bw+math.sqrt(bw*bw+4*f0*f0))/2
    req = FilterRequirement("bandstop", lo, lo+bw, substrate=sub)
    design = replace(layout.generate(req, synthesize(req, "stub_bandstop", "butterworth", 1)),
                     conductivity_s_per_m=None).finalize()
    p = design.parameters
    f = f0*np.array([.8, .9, 1., 1.1, 1.2])
    w = p["w_stub_1_m"]
    z, ee = microstrip.microstrip_z0_eeff(w, sub, f)
    length = p["l_stub_1_m"]+microstrip.open_end_extension_m(w, sub)
    theta = 2*np.pi*f/microstrip.C0*np.sqrt(ee)*length
    # Bare shunt Y gives |S21|; equal-Z feed lines preserve magnitude to
    # within dispersive impedance mismatch (under 0.02% on this stack).
    expected = 2/(2+1j*50/z*np.tan(theta))
    s = _matrix(design, f)
    np.testing.assert_allclose(abs(s[:, 1, 0]), abs(expected), atol=2e-4)
    assert abs(s[2, 1, 0]) < 1e-6  # only integer-nm length rounding remains.


def test_hairpin_pair_curve_matches_independent_mode_admittance_root():
    req, syn, design = _case("hairpin_bandpass")
    p, sub, f0 = design.parameters, req.substrate, syn.center_hz
    w, gap, length, span = (p[k] for k in ("w_res_m", "gap_1_2_m", "l_res_1_m", "span_m"))
    modal = microstrip.coupled_even_odd(w, gap, sub, f0)
    arm = (length-span+2*(1-1/math.sqrt(2))*w)/2
    end = microstrip.open_end_extension_m(w, sub)
    roots = []
    for mode in ("e", "o"):
        zm, em = modal["z0"+mode], modal["eeff_"+mode]
        def residual(f):
            z, ee = microstrip.microstrip_z0_eeff(w, sub, f)
            beta = 2*np.pi*f/microstrip.C0*np.sqrt(ee)
            load_b = np.tan(beta*end)/z
            theta = 2*np.pi*f/microstrip.C0*np.sqrt(em)*arm
            y_arm = (load_b+np.tan(theta)/zm)/(1-zm*load_b*np.tan(theta))
            return y_arm+np.tan(beta*(length-arm+end))/z
        roots.append(brentq(residual, .96*f0, 1.07*f0))
    k = abs(roots[0]**2-roots[1]**2)/(roots[0]**2+roots[1]**2)
    assert k == pytest.approx(syn.couplings[0], rel=2e-5)  # nm-snapped gap.
    assert layout._hairpin_pair_k(w, gap, length, span, sub, f0) == pytest.approx(k, abs=2e-13)
    # This independent modal-reference curve explicitly catches the old
    # impedance-split map's omission of electric/magnetic cancellation.
    naive = (modal["z0e"]-modal["z0o"])/(modal["z0e"]+modal["z0o"])*2*arm/(length+2*end)
    assert abs(naive/k-1) > 1


@pytest.mark.parametrize("frequencies", [[], [0.], [-1.], [np.nan], [np.inf], [1., 1.], [2., 1.], [[1., 2.]], [1+1j], [True]])
def test_invalid_frequency_axes_fail_closed(frequencies):
    with pytest.raises(ContractError, match="frequencies_hz"):
        circuit.response(_case(TOPOLOGIES[0])[2], frequencies)


def test_stale_revision_and_polygon_edits_cannot_replay_a_saved_response():
    _, _, design = _case(TOPOLOGIES[0])
    with pytest.raises(ContractError, match="revision"):
        circuit.response(replace(design, conductivity_s_per_m=None), [1e9])
    conductor = design.conductors[1]
    points = tuple((x, y+1e-5) for x, y in conductor.points)
    edited = replace(design, conductors=(design.conductors[0], replace(conductor, points=points), *design.conductors[2:])).finalize()
    with pytest.raises(ContractError, match="drawn conductors"):
        circuit.response(edited, [1e9])


def test_missing_provenance_and_unfinalized_design_reject():
    _, _, design = _case(TOPOLOGIES[0])
    with pytest.raises(ContractError, match="finalized"):
        circuit.response(replace(design, revision=""), [1e9])
    with pytest.raises(ContractError, match="layout_meta"):
        circuit.response(replace(design, annotations=()).finalize(), [1e9])


def test_drc_failure_prevents_circuit_evaluation():
    _, _, design = _case(TOPOLOGIES[0])
    design = replace(design, manufacturing=replace(design.manufacturing, min_trace_m=.001)).finalize()
    with pytest.raises(ContractError, match="DRC.*min_trace"):
        circuit.response(design, [1e9])


def test_loss_model_domain_and_modal_thickness_warning_are_not_hidden():
    _, _, coupled = _case(TOPOLOGIES[1])
    ev = circuit.response(coupled, [5.8e9])
    assert any("thickness_correction_applied=False" in w for w in ev.warnings)
    _, _, stepped = _case(TOPOLOGIES[0])
    with pytest.raises(ContractError, match="three skin depths"):
        circuit.response(stepped, [1.])
    with pytest.raises(ContractError, match="f.h/c"):
        circuit.response(stepped, [1e12])


def test_material_edit_preserves_drawn_feed_path_in_hairpin_network():
    _, _, design = _case(TOPOLOGIES[2])
    layers = tuple(replace(layer, z_top_m=.8e-3) if layer.kind == "dielectric" else
                   replace(layer, z_bottom_m=.8e-3) for layer in design.stackup)
    edited = replace(design, stackup=layers, annotations=(*design.annotations, "user note")).finalize()
    rebuilt = layout.regenerate(edited, {})
    assert rebuilt.conductors == design.conductors and rebuilt.stackup == layers
    assert "user note" in rebuilt.annotations
    ev = circuit.response(edited, [5.8e9])
    assert ev.status == "completed"


@lru_cache(None)
def _square_case(lossless=False):
    req, syn, _ = _case("hairpin_bandpass", lossless)
    design = layout.generate(req, syn, corner_style="square")
    if lossless:
        design = replace(design, conductivity_s_per_m=None).finalize()
    return req, syn, design


def test_square_hairpin_peak_stays_near_mitred_with_explicit_first_order_warning():
    _, syn, square = _square_case()
    mitred = _case("hairpin_bandpass")[2]
    f = np.linspace(.95*syn.center_hz, 1.05*syn.center_hz, 2001)
    mev, sev = circuit.response(mitred, f), circuit.response(square, f)
    mil = insertion_loss_db(unpack_s_matrix(mev.s_matrix)[:, 1, 0])
    sil = insertion_loss_db(unpack_s_matrix(sev.s_matrix)[:, 1, 0])
    fm, fs = f[np.argmin(mil)], f[np.argmin(sil)]
    # Same effective half-wave length and independently inverted uniform pair
    # k; allow 1% on this specified stack for overlap/modal-loading differences.
    # This is a circuit regression bound, not square-vs-mitre EM agreement.
    assert abs(fs/fm-1) < .01
    assert sev.fidelity == "circuit" and sev.badge == "circuit_only"
    assert any("Square corners" in w and "w/8" in w for w in sev.warnings)
    assert any("Uniform orientation" in w for w in sev.warnings)
    assert not sev.qualifications
    print(f"square_vs_mitred: square_peak_hz={fs:.9g}, mitred_peak_hz={fm:.9g}, "
          f"shift_pct={(fs/fm-1)*100:.6f}, square_min_IL_db={min(sil):.6f}, "
          f"mitred_min_IL_db={min(mil):.6f}")


def test_square_hairpin_lossless_passive_reciprocal_within_one_part_per_billion():
    _, syn, design = _square_case(True)
    ev = circuit.response(design, np.linspace(.8*syn.center_hz, 1.2*syn.center_hz, 401))
    s = unpack_s_matrix(ev.s_matrix)
    np.testing.assert_allclose(s.conj().transpose(0, 2, 1) @ s,
                               np.broadcast_to(np.eye(2), s.shape), atol=1e-9)
    assert ev.reciprocity_observed < 1e-9
    assert ev.passivity_max_singular_value <= 1+1e-9
    assert "idealised: no conductor loss" in ev.warnings


def test_square_pair_curve_matches_independent_lossless_admittance_roots():
    req, syn, design = _square_case()
    p, sub, f0 = design.parameters, req.substrate, syn.center_hz
    w, gap, length, span = (p[k] for k in ("w_res_m", "gap_1_2_m", "l_res_1_m", "span_m"))
    # Effective base includes two area-equivalent w/8 corner lines; the
    # physical overlap does not include these extra phase sections.
    arm = (length-span-w/4)/2
    end = microstrip.open_end_extension_m(w, sub)
    modal = microstrip.coupled_even_odd(w, gap, sub, f0)
    roots = []
    for mode in ("e", "o"):
        zm, em = modal["z0"+mode], modal["eeff_"+mode]
        def susceptance(f):
            z, ee = microstrip.microstrip_z0_eeff(w, sub, f)
            beta = 2*np.pi*f/microstrip.C0*np.sqrt(ee)
            load = np.tan(beta*end)/z
            theta = 2*np.pi*f/microstrip.C0*np.sqrt(em)*arm
            modal_arm = (load+np.tan(theta)/zm)/(1-zm*load*np.tan(theta))
            other_arm_base = np.tan(beta*(arm+span+w/4+end))/z
            return modal_arm+other_arm_base
        roots.append(brentq(susceptance, .96*f0, 1.07*f0))
    k = abs(roots[0]**2-roots[1]**2)/(roots[0]**2+roots[1]**2)
    assert k == pytest.approx(syn.couplings[0], rel=3e-5)
    assert layout._hairpin_pair_k(w, gap, length, span, sub, f0, corner_style="square") == pytest.approx(k, abs=2e-13)


def test_single_square_hairpin_against_independent_skrf_open_branch_network():
    skrf = pytest.importorskip("skrf")
    req = _square_case()[0]
    syn = synthesize(req, "hairpin_bandpass", "chebyshev", 1)
    design = layout.generate(req, syn, corner_style="square")
    p, sub = design.parameters, req.substrate
    f = np.linspace(5.55e9, 6.05e9, 101)
    frequency = skrf.Frequency.from_f(f, unit="Hz")
    w, span, wf = p["w_res_m"], p["span_m"], p["w_feed_m"]

    def media(width):
        z, ee = microstrip.microstrip_z0_eeff(width, sub, f)
        loss = microstrip.line_attenuation(width, sub, f)
        gamma = loss["alpha_c"]+loss["alpha_d"]+2j*np.pi*f/microstrip.C0*np.sqrt(ee)
        return skrf.media.DefinedGammaZ0(frequency, z0_port=50, z0=z, gamma=gamma), z, gamma

    res, z, gamma = media(w)
    feed = media(wf)[0]
    arm = (p["l_res_1_m"]-span-w/4)/2
    end = microstrip.open_end_extension_m(w, sub)
    def branch(tap):
        length = span/2-tap+w/8+arm+end
        y = np.tanh(gamma*length)/z
        chain = np.broadcast_to(np.eye(2, dtype=complex), (f.size, 2, 2)).copy()
        chain[:, 1, 0] = y
        return skrf.Network(frequency=frequency, a=chain, z0=50)

    base_poly = next(poly for poly in design.conductors if poly.id == "resonator_1_base")
    xs = [xy[0] for xy in base_poly.points]
    midpoint = (min(xs)+max(xs))/2
    xin, xout = midpoint-p["tap_in_m"], midpoint+p["tap_out_m"]
    base_y = min(y for _, y in base_poly.points)+w/2
    vertical = base_y-design.ports[0].reference_plane_xy_m[1]
    bx = design.ports[1].reference_plane_xy_m[0]
    reference = (feed.line(xin+vertical, unit="m") ** branch(p["tap_in_m"]) **
                 res.line(p["tap_in_m"]+p["tap_out_m"], unit="m") ** branch(p["tap_out_m"]) **
                 feed.line(bx-xout+vertical, unit="m"))
    np.testing.assert_allclose(_matrix(design, f), reference.s, atol=2e-12)


def test_square_corner_model_rejects_electrically_large_bends():
    design = _square_case()[2]
    with pytest.raises(ContractError, match=r"square corner.*beta\*width"):
        circuit.response(design, [15e9])


@pytest.mark.parametrize("orientation", ["alternating", "typo"])
def test_tampered_orientation_metadata_cannot_evaluate_a_uniform_geometry(orientation):
    import json
    from simulation.filterlib.designer.contracts import canonical_json
    design = _square_case()[2]
    def annotation(value):
        if not value.startswith("layout_meta:"):
            return value
        metadata = json.loads(value[len("layout_meta:"):])
        metadata["options"]["orientation"] = orientation
        return "layout_meta:"+canonical_json(metadata)
    changed = replace(design, annotations=tuple(annotation(a) for a in design.annotations)).finalize()
    with pytest.raises(ContractError, match="orientation"):
        circuit.response(changed, [5.8e9])


def test_legacy_missing_options_keeps_default_hairpin_circuit_response():
    from simulation.filterlib.designer.contracts import canonical_json
    design = _case("hairpin_bandpass")[2]
    metadata = layout._metadata(design)
    metadata.pop("options")
    annotations = tuple("layout_meta:"+canonical_json(metadata) if a.startswith("layout_meta:") else a
                        for a in design.annotations)
    legacy = replace(design, annotations=annotations).finalize()
    f = np.linspace(5.7e9, 5.9e9, 31)
    np.testing.assert_allclose(_matrix(legacy, f), _matrix(design, f), atol=1e-13)


def test_square_length_edit_changes_drawn_network_and_preserves_invariants():
    design = _square_case()[2]
    edited = layout.regenerate(design, {"l_res_2_m": 1.01*design.parameters["l_res_2_m"]})
    f = np.linspace(5.7e9, 5.9e9, 71)
    ev = circuit.response(edited, f)
    assert np.max(abs(unpack_s_matrix(ev.s_matrix)-_matrix(design, f))) > .05
    assert ev.reciprocity_observed < 1e-9 and ev.passivity_max_singular_value <= 1+1e-9
    assert layout.is_axis_aligned(edited) and check(edited) == []
