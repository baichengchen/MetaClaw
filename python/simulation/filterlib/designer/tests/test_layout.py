"""Release-A dimension closure, artwork admission and bounded regeneration."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from simulation.filterlib.designer import microstrip
from simulation.filterlib.designer.contracts import (
    ContractError, FilterRequirement, ManufacturingRules, Substrate, canonical_json, revision_id,
)
from simulation.filterlib.designer.drc import check
from simulation.filterlib.designer.layout import generate, is_axis_aligned, regenerate
from simulation.filterlib.designer.synthesis import synthesize


TOPOLOGIES = ("stepped_impedance_lowpass", "parallel_coupled_bandpass",
              "hairpin_bandpass", "stub_bandstop")


def requirement_for(topology):
    substrate = Substrate("ro4350b", 3.66, .0037, .000762, .000035, 5.8e7,
                          source="library:ro4350b")
    if topology == "stepped_impedance_lowpass":
        return FilterRequirement("lowpass", passband_high_hz=2.45e9, substrate=substrate), "butterworth"
    center, bandwidth = (2.4e9, 1.2e9) if topology == "stub_bandstop" else (5.8e9, 200e6)
    low = (math.sqrt(bandwidth**2+4*center**2)-bandwidth)/2
    return FilterRequirement("bandstop" if topology == "stub_bandstop" else "bandpass",
                             low, low+bandwidth, ripple_db=.5, substrate=substrate), (
                                 "butterworth" if topology == "stub_bandstop" else "chebyshev")


@pytest.fixture(scope="module", params=TOPOLOGIES)
def demonstrator(request):
    requirement, prototype = requirement_for(request.param)
    synthesis = synthesize(requirement, request.param, prototype, 3)
    return requirement, synthesis, generate(requirement, synthesis)


def _metadata(design):
    records = [a[len("layout_meta:"):] for a in design.annotations if a.startswith("layout_meta:")]
    assert len(records) == 1
    return json.loads(records[0])


def _length_key(design):
    return {"stepped_impedance_lowpass": "l_section_1_m", "parallel_coupled_bandpass": "l_coupled_1_m",
            "hairpin_bandpass": "l_res_2_m", "stub_bandstop": "l_stub_1_m"}[design.topology]


def _area2(points):
    return sum(x*b-y*a for (x, y), (a, b) in zip(points, (*points[1:], points[0])))


def test_each_demonstrator_generates_clean_named_artwork(demonstrator):
    requirement, synthesis, design = demonstrator
    assert design.topology == synthesis.topology
    assert design.revision
    assert design.synthesis_ref == revision_id(synthesis.to_dict())
    assert check(design) == []
    assert all(polygon.id and polygon.net and polygon.role for polygon in design.conductors)
    assert len({p.id for p in design.conductors}) == len(design.conductors)
    assert all(len(p.points) >= 4 and len(set(p.points)) == len(p.points) and _area2(p.points) > 0 for p in design.conductors)
    assert _area2(design.board_outline) > 0
    assert len(design.ports) == 2
    assert design.conductivity_s_per_m == requirement.substrate.conductivity_s_per_m
    assert design.copper_thickness_m == requirement.substrate.copper_thickness_m
    assert design.substrate_id == requirement.substrate.id


def test_all_vertices_are_on_one_nm_grid(demonstrator):
    _, _, design = demonstrator
    coordinates = [coordinate for points in (design.board_outline, *(p.points for p in design.conductors)) for xy in points for coordinate in xy]
    assert all(math.isfinite(c) for c in coordinates)
    # Floating representation may contribute a few ulps at board-scale values.
    np.testing.assert_allclose(np.asarray(coordinates)*1e9, np.rint(np.asarray(coordinates)*1e9), rtol=0, atol=1e-7)


def test_stack_and_edge_reference_planes_use_requirement(demonstrator):
    requirement, synthesis, design = demonstrator
    dielectric, air = design.stackup
    assert dielectric.kind == "dielectric" and dielectric.z_bottom_m == 0
    assert dielectric.z_top_m == requirement.substrate.height_m
    assert dielectric.eps_r == requirement.substrate.eps_r
    assert dielectric.tan_delta == requirement.substrate.tan_delta
    assert air.kind == "air" and air.z_bottom_m >= dielectric.z_top_m
    assert air.z_top_m > dielectric.z_top_m+design.copper_thickness_m
    west = min(x for x, _ in design.board_outline)
    east = max(x for x, _ in design.board_outline)
    p1, p2 = design.ports
    assert (p1.id, p2.id) == ("P1", "P2")
    assert p1.reference_plane_xy_m[0] == west and p1.normal == (1., 0.)
    assert p2.reference_plane_xy_m[0] == east and p2.normal == (-1., 0.)
    for port in design.ports:
        assert port.net == "signal" and port.z0_ohm == requirement.port_z0_ohm
        assert port.trace_width_m == design.parameters["w_feed_m"]
    expected = microstrip.width_for_z0(requirement.port_z0_ohm, requirement.substrate,
                                       synthesis.electrical["reference_frequency_hz"])
    assert abs(design.parameters["w_feed_m"]-expected) <= 1.01e-9


def test_parameter_bounds_intersect_manufacturing_and_model_domains(demonstrator):
    requirement, _, design = demonstrator
    assert set(design.parameters) == set(design.parameter_bounds)
    for name, value in design.parameters.items():
        low, high = design.parameter_bounds[name]
        assert math.isfinite(low) and math.isfinite(high)
        assert 0 < low <= value <= high
        if name.startswith("w_"):
            assert low >= requirement.manufacturing.min_trace_m
            assert low >= .1*requirement.substrate.height_m
            assert low > 2*requirement.substrate.copper_thickness_m
            assert high <= 10*requirement.substrate.height_m+1e-15
        if name.startswith("gap_"):
            assert low >= requirement.manufacturing.min_gap_m
            assert low >= .1*requirement.substrate.height_m
            assert high <= 10*requirement.substrate.height_m+1e-15


def test_source_metadata_retains_exact_inputs_without_promoting_fidelity(demonstrator):
    requirement, synthesis, design = demonstrator
    metadata = _metadata(design)
    assert metadata["version"] == 1
    assert metadata["requirement"] == json.loads(json.dumps(requirement.to_dict()))
    assert metadata["synthesis"] == json.loads(json.dumps(synthesis.to_dict()))
    assert any("exactly abut" in annotation for annotation in design.annotations)
    if design.topology == "hairpin_bandpass":
        assert any("requires EM characterization" in a and "gap/k" in a for a in design.annotations)
        assert any("requires EM characterization" in a and "tap/Qe" in a for a in design.annotations)
        assert any("GEOMETRY_CALIBRATED is not earned" in a for a in design.annotations)


def test_noop_and_repeated_regeneration_are_deterministic(demonstrator):
    _, _, design = demonstrator
    assert regenerate(design, {}) == design
    name = _length_key(design)
    updates = {name: design.parameters[name]*1.01}
    first, second = regenerate(design, updates), regenerate(design, updates)
    assert first == second
    assert first.revision != design.revision
    assert first.conductors != design.conductors
    assert first.synthesis_ref == design.synthesis_ref
    assert first.topology == design.topology
    assert check(first) == []
    assert first.parameters[name] == round(updates[name]*1e9)/1e9
    assert all(first.parameters[key] == value for key, value in design.parameters.items() if key != name)


@pytest.mark.parametrize("side", ["low", "high", "nan", "infinity", "boolean"])
def test_regeneration_rejects_outside_bounds_and_nonreal_values(demonstrator, side):
    _, _, design = demonstrator
    name = _length_key(design)
    low, high = design.parameter_bounds[name]
    value = {"low": low-1e-9, "high": high+1e-9, "nan": float("nan"),
             "infinity": float("inf"), "boolean": True}[side]
    with pytest.raises(ContractError, match="bounds|finite real"):
        regenerate(design, {name: value})


def test_regeneration_rejects_unknown_parameters(demonstrator):
    _, _, design = demonstrator
    with pytest.raises(ContractError, match="unknown layout parameters"):
        regenerate(design, {"unowned_parameter_m": .001})


def test_subgrid_edits_snap_consistently_and_widths_keep_edges_on_grid(demonstrator):
    _, _, design = demonstrator
    name = _length_key(design)
    changed = regenerate(design, {name: design.parameters[name]+1.4e-9})
    assert changed.parameters[name] == pytest.approx(design.parameters[name]+1e-9, abs=1e-16)
    changed = regenerate(design, {"w_feed_m": design.parameters["w_feed_m"]+3.4e-9})
    assert changed.parameters["w_feed_m"] == pytest.approx(design.parameters["w_feed_m"]+4e-9, abs=1e-16)
    assert check(changed) == []


def test_regeneration_preserves_pec_material_and_owner_annotations(demonstrator):
    _, _, design = demonstrator
    modified = replace(design, conductivity_s_per_m=None,
                       annotations=(*design.annotations, "owner-note: preserve this annotation")).finalize()
    changed = regenerate(modified, {_length_key(design): design.parameters[_length_key(design)]*1.005})
    assert changed.conductivity_s_per_m is None
    assert "owner-note: preserve this annotation" in changed.annotations
    assert changed.stackup == modified.stackup and changed.manufacturing == modified.manufacturing


def test_stepped_line_lengths_include_declared_shoulder_correction():
    requirement, prototype = requirement_for("stepped_impedance_lowpass")
    synthesis = synthesize(requirement, "stepped_impedance_lowpass", prototype, 3)
    design = generate(requirement, synthesis)
    p, substrate = design.parameters, requirement.substrate
    widths = [p["w_feed_m"], *(p[f"w_section_{i}_m"] for i in range(1, 4)), p["w_feed_m"]]
    for index, section in enumerate(synthesis.electrical["sections"], 1):
        width = widths[index]
        correction = 0.
        for adjacent in (widths[index-1], widths[index+1]):
            if width > adjacent:
                correction += .5*(microstrip.open_end_extension_m(width, substrate)-microstrip.open_end_extension_m(adjacent, substrate))*(1-adjacent/width)
        beta = 2*math.pi*synthesis.cutoff_hz/microstrip.C0*math.sqrt(microstrip.microstrip_z0_eeff(width, substrate, synthesis.cutoff_hz)[1])
        assert beta*(p[f"l_section_{index}_m"]+correction) == pytest.approx(section["theta_rad"], abs=2e-7)
    assert widths[1] < widths[2] and widths[3] < widths[2]


def test_coupled_section_impedances_and_open_end_dimensional_closure():
    requirement, prototype = requirement_for("parallel_coupled_bandpass")
    synthesis = synthesize(requirement, "parallel_coupled_bandpass", prototype, 3)
    design = generate(requirement, synthesis)
    p, substrate = design.parameters, requirement.substrate
    assert len([poly for poly in design.conductors if poly.id.startswith("coupled_")]) == 2*(synthesis.order+1)
    thickness_omitted = False
    for index, section in enumerate(synthesis.electrical["sections"]):
        width, gap, length = (p[f"{key}_coupled_{index}_m"] for key in ("w", "gap", "l"))
        modal = microstrip.coupled_even_odd(width, gap, substrate, synthesis.center_hz)
        assert modal["z0e"] == pytest.approx(section["z0e_ohm"], rel=1e-5)
        assert modal["z0o"] == pytest.approx(section["z0o_ohm"], rel=1e-5)
        beta = math.pi*synthesis.center_hz/microstrip.C0*(math.sqrt(modal["eeff_e"])+math.sqrt(modal["eeff_o"]))
        assert beta*(length+microstrip.open_end_extension_m(width, substrate)) == pytest.approx(math.pi/2, abs=3e-7)
        thickness_omitted |= not modal["thickness_correction_applied"]
    assert thickness_omitted
    assert any("thickness_correction_applied=False" in a for a in design.annotations)


def test_hairpin_mitres_lengths_and_tap_location_close_geometrically():
    requirement, prototype = requirement_for("hairpin_bandpass")
    synthesis = synthesize(requirement, "hairpin_bandpass", prototype, 3)
    design = generate(requirement, synthesis)
    p, substrate = design.parameters, requirement.substrate
    width, span = p["w_res_m"], p["span_m"]
    corner = 2*(1-1/math.sqrt(2))*width
    for index in range(1, 4):
        polygon = next(poly for poly in design.conductors if poly.id == f"resonator_{index}")
        xs, ys = zip(*polygon.points)
        actual_span = max(xs)-min(xs)-width
        actual_arm = max(ys)-(min(ys)+width/2)
        assert actual_span == pytest.approx(span, abs=1e-9)
        assert 2*actual_arm+actual_span-corner == pytest.approx(p[f"l_res_{index}_m"], abs=2e-9)
    effective_length = p["l_res_1_m"]+2*microstrip.open_end_extension_m(width, substrate)
    for name, qe in (("tap_in_m", synthesis.qe_in), ("tap_out_m", synthesis.qe_out)):
        estimate = math.pi*requirement.port_z0_ohm/(2*synthesis.electrical["resonator_z0_ohm"]*math.sin(math.pi*p[name]/effective_length)**2)
        assert estimate == pytest.approx(qe, rel=3e-6)
    for poly_id, res_id, tap_name, sign in (("feed_p1_vertical", "resonator_1", "tap_in_m", -1),
                                           ("feed_p2_vertical", "resonator_3", "tap_out_m", 1)):
        feed_poly = next(poly for poly in design.conductors if poly.id == poly_id)
        resonator = next(poly for poly in design.conductors if poly.id == res_id)
        feed_center = (min(x for x, _ in feed_poly.points)+max(x for x, _ in feed_poly.points))/2
        res_center = (min(x for x, _ in resonator.points)+max(x for x, _ in resonator.points))/2
        assert feed_center-res_center == pytest.approx(sign*p[tap_name], abs=1e-9)


def test_stub_lengths_and_spacing_include_open_end_closure():
    requirement, prototype = requirement_for("stub_bandstop")
    synthesis = synthesize(requirement, "stub_bandstop", prototype, 3)
    design = generate(requirement, synthesis)
    p, substrate = design.parameters, requirement.substrate
    assert any("20%" in warning for warning in synthesis.validity_warnings)
    for index, stub in enumerate(synthesis.electrical["stubs"], 1):
        width, length = p[f"w_stub_{index}_m"], p[f"l_stub_{index}_m"]
        z, ee = microstrip.microstrip_z0_eeff(width, substrate, synthesis.center_hz)
        assert z == pytest.approx(stub["z0_ohm"], rel=1e-5)
        beta = 2*math.pi*synthesis.center_hz/microstrip.C0*math.sqrt(ee)
        assert beta*(length+microstrip.open_end_extension_m(width, substrate)) == pytest.approx(math.pi/2, abs=3e-7)
    beta = 2*math.pi*synthesis.center_hz/microstrip.C0*math.sqrt(microstrip.microstrip_z0_eeff(p["w_feed_m"], substrate, synthesis.center_hz)[1])
    assert all(beta*p[f"spacing_{i}_m"] == pytest.approx(math.pi/2, abs=3e-7) for i in (1, 2))


@pytest.mark.parametrize("topology", ["stepped_impedance_lowpass", "stub_bandstop"])
def test_even_chebyshev_ideal_transformer_is_rejected(topology):
    requirement, _ = requirement_for(topology)
    synthesis = synthesize(requirement, topology, "chebyshev", 2)
    with pytest.raises(ContractError, match="ideal output transformer"):
        generate(requirement, synthesis)


def test_missing_substrate_and_mismatched_source_impedance_or_frequency_reject():
    requirement, prototype = requirement_for("stepped_impedance_lowpass")
    synthesis = synthesize(requirement, "stepped_impedance_lowpass", prototype, 3)
    for changed, message in ((replace(requirement, substrate=None), "explicit substrate"),
                             (replace(requirement, port_z0_ohm=75), "reference impedance"),
                             (replace(requirement, passband_high_hz=2.8e9), "reference frequency")):
        with pytest.raises(ContractError, match=message):
            generate(changed, synthesis)


def test_explicit_other_port_impedance_and_substrate_are_used_without_defaults():
    requirement, _ = requirement_for("stepped_impedance_lowpass")
    alternate = replace(requirement.substrate, id="user-er4p4-h1mm", eps_r=4.4, height_m=.001, source="user")
    requirement = replace(requirement, port_z0_ohm=45., substrate=alternate)
    synthesis = synthesize(requirement, "stepped_impedance_lowpass", "butterworth", 3)
    design = generate(requirement, synthesis)
    assert check(design) == []
    assert all(port.z0_ohm == 45. for port in design.ports)
    assert design.substrate_id == alternate.id
    assert design.stackup[0].eps_r == 4.4 and design.stackup[0].z_top_m == .001
    z, _ = microstrip.microstrip_z0_eeff(design.parameters["w_feed_m"], alternate, 2.45e9)
    assert z == pytest.approx(45., rel=1e-5)


@pytest.mark.parametrize("rules", [ManufacturingRules(min_trace_m=.008), ManufacturingRules(min_gap_m=.008),
                                  ManufacturingRules(min_trace_m=.003)])
def test_incompatible_manufacturing_rules_reject_instead_of_clamping(rules):
    requirement, prototype = requirement_for("stepped_impedance_lowpass")
    requirement = replace(requirement, manufacturing=rules)
    synthesis = synthesize(requirement, "stepped_impedance_lowpass", prototype, 3)
    with pytest.raises(ContractError, match="manufacturing|bounds"):
        generate(requirement, synthesis)


def test_infeasible_narrowband_stub_impedance_fails_closed():
    requirement, _ = requirement_for("stub_bandstop")
    center, bandwidth = 2.4e9, 200e6
    low = (math.sqrt(bandwidth**2+4*center**2)-bandwidth)/2
    requirement = replace(requirement, passband_low_hz=low, passband_high_hz=low+bandwidth)
    synthesis = synthesize(requirement, "stub_bandstop", "butterworth", 3)
    with pytest.raises(ContractError, match="outside.*width bracket"):
        generate(requirement, synthesis)


def test_annotation_footprint_limits_reach_drc_without_silent_rescaling():
    requirement, prototype = requirement_for("stepped_impedance_lowpass")
    limited = replace(requirement, max_area_m2=1e-8, max_length_m=1e-4)
    synthesis = synthesize(limited, "stepped_impedance_lowpass", prototype, 3)
    design = generate(limited, synthesis)
    observed = {v["rule"] for v in check(design)}
    assert {"max_area", "max_length"} <= observed
    reference = generate(requirement, synthesize(requirement, "stepped_impedance_lowpass", prototype, 3))
    assert design.conductors == reference.conductors


def test_in_bounds_but_impossible_hairpin_shape_rejects():
    requirement, prototype = requirement_for("hairpin_bandpass")
    design = generate(requirement, synthesize(requirement, "hairpin_bandpass", prototype, 3))
    width = design.parameters["span_m"]
    assert design.parameter_bounds["w_res_m"][0] < width < design.parameter_bounds["w_res_m"][1]
    with pytest.raises(ContractError, match="inner-arm gap"):
        regenerate(design, {"w_res_m": width})


@pytest.mark.parametrize("kind", ["missing", "duplicate", "malformed", "wrong_version"])
def test_regeneration_requires_one_supported_provenance_record(kind):
    requirement, prototype = requirement_for("stepped_impedance_lowpass")
    design = generate(requirement, synthesize(requirement, "stepped_impedance_lowpass", prototype, 3))
    record = next(a for a in design.annotations if a.startswith("layout_meta:"))
    rest = tuple(a for a in design.annotations if not a.startswith("layout_meta:"))
    changed = {"missing": rest, "duplicate": (*rest, record, record), "malformed": (*rest, "layout_meta:{"),
               "wrong_version": (*rest, "layout_meta:"+json.dumps({**_metadata(design), "version": 2}))}[kind]
    with pytest.raises(ContractError, match="layout_meta|metadata"):
        regenerate(replace(design, annotations=changed).finalize(), {})


def test_regeneration_rejects_topology_change_and_non_mapping_updates():
    requirement, prototype = requirement_for("stepped_impedance_lowpass")
    design = generate(requirement, synthesize(requirement, "stepped_impedance_lowpass", prototype, 3))
    with pytest.raises(ContractError, match="stored topology"):
        regenerate(replace(design, topology="stub_bandstop").finalize(), {})
    with pytest.raises(ContractError, match="parameter mapping"):
        regenerate(design, [])


@pytest.fixture(scope="module")
def square_hairpin():
    requirement, prototype = requirement_for("hairpin_bandpass")
    synthesis = synthesize(requirement, "hairpin_bandpass", prototype, 3)
    return requirement, synthesis, generate(requirement, synthesis, corner_style="square")


def test_hairpin_options_preserve_defaults_and_do_not_enter_numeric_parameters(square_hairpin):
    requirement, synthesis, square = square_hairpin
    default = generate(requirement, synthesis)
    explicit = generate(requirement, synthesis, corner_style="mitred", orientation="uniform")
    assert default == explicit
    assert _metadata(default)["options"] == {"corner_style": "mitred", "orientation": "uniform"}
    assert _metadata(square)["options"] == {"corner_style": "square", "orientation": "uniform"}
    assert set(square.parameters) == set(default.parameters)
    assert all(isinstance(value, float) for value in square.parameters.values())


def test_square_dimensions_include_excess_area_equivalent_bend_length(square_hairpin):
    requirement, synthesis, design = square_hairpin
    p, sub = design.parameters, requirement.substrate
    width, span = p["w_res_m"], p["span_m"]
    for i in range(1, 4):
        rectangles = [poly for poly in design.conductors if poly.role == f"resonator_{i}"]
        assert len(rectangles) == 3
        assert all(len(poly.points) == 4 for poly in rectangles)
        xs, ys = zip(*(xy for poly in rectangles for xy in poly.points))
        actual_arm = max(ys)-(min(ys)+width/2)
        geometric_path = 2*actual_arm+span
        # Independent polygon-area reference: square-U area is w*(2A+B).
        # Restoring the two half-width mitre triangles adds w^2/4, hence
        # the chosen engineering excess length is area/w=w/4 per U.
        square_area = sum(_area2(poly.points)/2 for poly in rectangles)
        assert square_area == pytest.approx(width*geometric_path, abs=2e-12)
        assert geometric_path+width/4 == pytest.approx(p[f"l_res_{i}_m"], abs=2e-9)
        beta = 2*math.pi*synthesis.center_hz/microstrip.C0*math.sqrt(
            microstrip.microstrip_z0_eeff(width, sub, synthesis.center_hz)[1])
        assert beta*(geometric_path+width/4+2*microstrip.open_end_extension_m(width, sub)) == pytest.approx(math.pi, abs=5e-7)
    assert is_axis_aligned(design)


def test_corner_style_edits_preserve_effective_lengths_and_restore_original_design(square_hairpin):
    requirement, synthesis, _ = square_hairpin
    original = generate(requirement, synthesis)
    square = regenerate(original, {"corner_style": "square"})
    assert square.parameters == original.parameters  # no silent resynthesis.
    assert square.parameter_bounds == original.parameter_bounds
    assert square.conductors != original.conductors and square.revision != original.revision
    assert check(square) == [] and is_axis_aligned(square)
    assert regenerate(square, {}) == square
    assert regenerate(square, {"corner_style": "mitred"}) == original


def test_legacy_hairpin_metadata_without_options_still_regenerates_exactly(square_hairpin):
    requirement, synthesis, _ = square_hairpin
    design = generate(requirement, synthesis)
    data = _metadata(design)
    data.pop("options")
    annotations = tuple("layout_meta:"+canonical_json(data) if a.startswith("layout_meta:") else a for a in design.annotations)
    legacy = replace(design, annotations=annotations).finalize()
    assert regenerate(legacy, {}) == legacy
    assert "options" not in _metadata(regenerate(legacy, {}))
    assert _metadata(regenerate(legacy, {"corner_style": "square"}))["options"]["corner_style"] == "square"


@pytest.mark.parametrize("value", [None, True, 2, "chamfered", "SQUARE"])
def test_invalid_corner_styles_reject(value, square_hairpin):
    req, syn, square = square_hairpin
    with pytest.raises(ContractError, match="corner_style"):
        generate(req, syn, corner_style=value)
    with pytest.raises(ContractError, match="corner_style"):
        regenerate(square, {"corner_style": value})


@pytest.mark.parametrize("value", [None, False, 1, "reversed", "Alternating"])
def test_invalid_orientation_choices_reject(value, square_hairpin):
    req, syn, square = square_hairpin
    with pytest.raises(ContractError, match="orientation"):
        generate(req, syn, orientation=value)
    with pytest.raises(ContractError, match="orientation"):
        regenerate(square, {"orientation": value})


@pytest.mark.parametrize("style", ["mitred", "square"])
def test_alternating_orientation_fails_closed_before_drawing(style, square_hairpin):
    req, syn, square = square_hairpin
    with pytest.raises(ContractError, match="alternating.*anti-parallel.*not verified"):
        generate(req, syn, corner_style=style, orientation="alternating")
    with pytest.raises(ContractError, match="alternating.*anti-parallel.*not verified"):
        regenerate(square, {"corner_style": style, "orientation": "alternating"})


@pytest.mark.parametrize("topology", ["stepped_impedance_lowpass", "parallel_coupled_bandpass", "stub_bandstop"])
def test_hairpin_options_do_not_silently_apply_to_other_topologies(topology):
    req, prototype = requirement_for(topology)
    syn = synthesize(req, topology, prototype, 3)
    with pytest.raises(ContractError, match="only to hairpin"):
        generate(req, syn, corner_style="square")
    with pytest.raises(ContractError, match="only to hairpin"):
        regenerate(generate(req, syn), {"orientation": "uniform"})


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_generic_axis_alignment_predicate(topology):
    req, prototype = requirement_for(topology)
    design = generate(req, synthesize(req, topology, prototype, 3))
    assert is_axis_aligned(design) == (topology != "hairpin_bandpass")
    if topology == "hairpin_bandpass":
        assert is_axis_aligned(regenerate(design, {"corner_style": "square"}))


def test_axis_alignment_checks_board_and_copper_without_staircasing(square_hairpin):
    design = square_hairpin[2]
    assert not is_axis_aligned(replace(design, conductors=()))
    assert not is_axis_aligned(replace(design, board_outline=((0., 0.), (.001, 0.), (.002, 0.))))
    outline = list(design.board_outline)
    outline[1] = (outline[1][0], outline[1][1]+1e-9)
    assert not is_axis_aligned(replace(design, board_outline=tuple(outline)))
    polygon = design.conductors[0]
    for value in (1e-9, 1e-15, math.nan):
        vertices = list(polygon.points)
        vertices[0] = vertices[0][0]+value, vertices[0][1]
        changed = replace(polygon, points=tuple(vertices))
        assert not is_axis_aligned(replace(design, conductors=(changed, *design.conductors[1:])))
    with pytest.raises(ContractError, match="FilterPhysicalDesign"):
        is_axis_aligned(None)
