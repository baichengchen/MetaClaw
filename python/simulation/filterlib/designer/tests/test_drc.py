"""Independent rectangular/45-degree artwork references for DRC predicates."""
from dataclasses import replace

import pytest

from simulation.filterlib.designer.contracts import (
    ContractError, FilterPhysicalDesign, FilterRequirement, Layer,
    ManufacturingRules, Polygon, Port, Substrate, canonical_json,
)
from simulation.filterlib.designer.drc import check


def rect(name, net, x0, y0, x1, y1, role=""):
    return Polygon(name, net, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), role)


def scene(*copper, topology="stepped_impedance_lowpass", **kwargs):
    return FilterPhysicalDesign(
        topology=topology, parameters={}, parameter_bounds={},
        board_outline=((0., 0.), (.02, 0.), (.02, .01), (0., .01)),
        stackup=(Layer("substrate", 0., .000762, 3.48, .0037),
                 Layer("air", .000797, .01, kind="air")),
        conductors=copper or (rect("through", "signal", 0., .004, .02, .006, "feed"),),
        ports=(Port("P1", 50., (0., .005), (1., 0.), .002),
               Port("P2", 50., (.02, .005), (-1., 0.), .002)),
        copper_thickness_m=35e-6, conductivity_s_per_m=5.8e7,
        substrate_id="test", **kwargs,
    ).finalize()


def rules(design):
    return {v["rule"] for v in check(design)}


def test_connected_line_and_launch_clearance_are_clean():
    assert check(scene()) == []


def test_shared_edges_connect_without_overlap():
    assert check(scene(rect("a", "signal", 0., .004, .01, .006),
                       rect("b", "signal", .01, .004, .02, .006))) == []


@pytest.mark.parametrize("net", ["signal", "island"])
def test_subminimum_gap_includes_non_touching_same_net(net):
    design = scene(rect("through", "signal", 0., .004, .02, .006),
                   rect("island", net, .005, .00605, .01, .007))
    assert "min_gap" in rules(design)


@pytest.mark.parametrize("gap_nm,should_fail", [(99999, True), (100000, False), (100001, False)])
def test_exact_integer_gap_boundary(gap_nm, should_fail):
    design = scene(rect("through", "signal", 0., .004, .02, .006),
                   rect("island", "resonator", .005, (.006+gap_nm/1e9), .01, .007))
    assert ("min_gap" in rules(design)) == should_fail


def test_short_between_distinct_nets():
    design = scene(rect("through", "signal", 0., .004, .02, .006),
                   rect("res", "resonator_1", .005, .005, .01, .007))
    assert "accidental_short" in rules(design)


def test_distinct_net_shared_edge_is_also_a_short():
    design = scene(rect("through", "signal", 0., .004, .02, .006),
                   rect("res", "resonator_1", .005, .006, .01, .007))
    assert "accidental_short" in rules(design)


def test_same_net_overlap_requires_union():
    design = scene(rect("a", "signal", 0., .004, .011, .006),
                   rect("b", "signal", .01, .004, .02, .006))
    assert "copper_overlap" in rules(design)


def test_identical_polygon_overlap_is_detected_without_inside_vertex():
    polygon = rect("a", "signal", 0., .004, .02, .006)
    assert "copper_overlap" in rules(scene(polygon, replace(polygon, id="b")))


def test_point_contact_does_not_establish_through_connectivity():
    design = scene(rect("a", "signal", 0., .004, .01, .006),
                   rect("b", "signal", .01, .006, .015, .008),
                   rect("c", "signal", .015, .004, .02, .006))
    assert {"point_contact", "through_connectivity"} <= rules(design)


def test_disconnected_internal_through_path():
    design = scene(rect("a", "signal", 0., .004, .009, .006),
                   rect("b", "signal", .011, .004, .02, .006))
    assert "through_connectivity" in rules(design)
    assert "port_connectivity" not in rules(design)


def test_coupled_topology_allows_separate_signal_feeds():
    design = scene(rect("a", "signal", 0., .004, .009, .006, "feed"),
                   rect("b", "signal", .011, .004, .02, .006, "feed"),
                   topology="parallel_coupled_bandpass")
    assert check(design) == []


def test_coupled_ports_require_named_feeds():
    design = scene(rect("a", "signal", 0., .004, .009, .006, "resonator"),
                   rect("b", "signal", .011, .004, .02, .006, "resonator"),
                   topology="parallel_coupled_bandpass")
    assert "port_connectivity" in rules(design)


def test_disconnected_port_aperture():
    design = scene(rect("through", "signal", .001, .004, .02, .006))
    assert "port_connectivity" in rules(design)


def test_port_aperture_must_cover_the_whole_trace_width():
    design = scene(rect("through", "signal", 0., .0045, .02, .0055))
    assert "port_connectivity" in rules(design)


@pytest.mark.parametrize("port", [Port("P1", 50., (.001, .005), (1., 0.), .002),
                                  Port("P1", 50., (0., .005), (-1., 0.), .002)])
def test_port_reference_plane_and_normal(port):
    design = scene()
    assert "port_connectivity" in rules(replace(design, ports=(port, design.ports[1])))


def test_polygon_self_intersection():
    bow = Polygon("bow", "res", ((.003, .001), (.006, .003), (.003, .003), (.006, .001)))
    assert "polygon_self_intersection" in rules(scene(*scene().conductors, bow))


def test_polygon_repeated_vertex():
    bad = Polygon("repeat", "res", ((.003, .001), (.006, .001), (.006, .003), (.003, .001), (.003, .003)))
    assert "polygon_self_intersection" in rules(scene(*scene().conductors, bad))


def test_zero_edge_and_negative_parameter_length():
    bad = Polygon("zero", "res", ((.003, .001), (.006, .001), (.006, .001), (.003, .003)))
    design = replace(scene(*scene().conductors, bad), parameters={"l_res_1_m": -.001})
    assert sum(v["rule"] == "positive_length" for v in check(design)) == 2


@pytest.mark.parametrize("name", ["spacing_1_m", "tap_in_m", "tap_out_m", "span_m", "edge_clearance_m"])
@pytest.mark.parametrize("value", [0., -.001])
def test_all_generated_length_parameters_must_be_positive(name, value):
    design = replace(scene(), parameters={name: value})
    assert "positive_length" in rules(design)


@pytest.mark.parametrize("value", ["not-a-number", None, object(), True])
def test_invalid_manufacturing_values_return_violation(value):
    design = replace(scene(), manufacturing=replace(ManufacturingRules(), min_trace_m=value))
    violations = check(design)
    assert len(violations) == 1
    assert violations[0]["rule"] == "manufacturing"


def test_zero_area_polygon():
    bad = Polygon("flat", "res", ((.003, .001), (.006, .001), (.004, .001)))
    assert {"positive_length", "polygon_self_intersection"}.intersection(rules(scene(*scene().conductors, bad)))


def test_geometry_detects_minimum_width_without_parameter_hint():
    design = scene(*scene().conductors, rect("narrow", "res", .005, .001, .01, .00105))
    assert "min_trace" in rules(design)


@pytest.mark.parametrize("width_nm,should_fail", [(99999, True), (100000, False), (100001, False)])
def test_exact_integer_trace_boundary(width_nm, should_fail):
    design = scene(*scene().conductors, rect("narrow", "res", .005, .001, .01, .001+width_nm/1e9))
    assert ("min_trace" in rules(design)) == should_fail


def test_u_shape_width_is_copper_not_air_between_arms():
    u = Polygon("u", "res", ((.003, .001), (.006, .001), (.006, .003), (.0055, .003),
                              (.0055, .0015), (.0035, .0015), (.0035, .003), (.003, .003)))
    assert check(scene(*scene().conductors, u)) == []
    narrow_u = replace(u, points=((.003, .001), (.006, .001), (.006, .003), (.00595, .003),
                                  (.00595, .0015), (.0035, .0015), (.0035, .003), (.003, .003)))
    assert "min_trace" in rules(scene(*scene().conductors, narrow_u))


def test_minimum_gap_also_checks_slots_within_one_polygon():
    u = Polygon("slot", "res", ((.003, .001), (.00405, .001), (.00405, .003), (.00355, .003),
                                 (.00355, .0015), (.0035, .0015), (.0035, .003), (.003, .003)))
    assert "min_gap" in rules(scene(*scene().conductors, u))


def test_45_degree_strip_width_matches_normal_distance():
    # Width is 0.1 mm / sqrt(2), not its x/y projection 0.1 mm.
    diagonal = Polygon("diagonal", "res", ((.003, .001), (.0031, .001), (.0051, .003), (.005, .003)))
    assert "min_trace" in rules(scene(*scene().conductors, diagonal))


def test_other_slopes_fail_width_certification_closed():
    triangle = Polygon("taper", "res", ((.003, .001), (.006, .001), (.004, .003)))
    assert "unsupported_geometry" in rules(scene(*scene().conductors, triangle))


@pytest.mark.parametrize("y", [-.0001, .0001])
def test_copper_outside_or_too_close_to_board(y):
    design = scene(*scene().conductors, rect("edge", "res", .005, y, .01, y+.0005))
    assert "copper_edge_clearance" in rules(design)


def test_port_exemption_does_not_exempt_unrelated_edge_copper():
    design = scene(*scene().conductors, rect("edge", "res", 0., .001, .003, .002))
    assert "copper_edge_clearance" in rules(design)


@pytest.mark.parametrize("drill,pad,expected", [(.0001, .0005, "via_drill"),
                                              (.0002, .0003, "annular_ring"),
                                              (0., .0005, "via_geometry")])
def test_via_rules(drill, pad, expected):
    design = scene(vias=({"id": "V1", "xy_m": (.005, .005), "drill_m": drill, "pad_m": pad, "net": "signal"},))
    assert expected in rules(design)


def test_via_drill_and_annular_ring_exact_boundaries():
    design = scene(vias=({"id": "V1", "xy_m": (.005, .005), "drill_m": .0002, "pad_m": .0004, "net": "signal"},))
    assert "unsupported_via" in rules(design)
    assert not {"via_drill", "annular_ring"}.intersection(rules(design))


def test_footprint_limits_from_requirement_and_annotations():
    requirement = FilterRequirement("lowpass", passband_high_hz=2.45e9, max_area_m2=.0001, max_length_m=.01)
    assert {"max_area", "max_length"} <= {v["rule"] for v in check(scene(), requirement)}
    design = replace(scene(), annotations=("layout_meta:"+canonical_json({"requirement": requirement.to_dict()}),))
    assert {"max_area", "max_length"} <= rules(design)


def test_footprint_exact_boundaries():
    assert check(scene(), {"max_area_m2": .0002, "max_length_m": .02}) == []


def test_maximum_length_checks_both_board_axes():
    design = replace(scene(rect("through", "signal", 0., .004, .005, .006)),
                     board_outline=((0., 0.), (.005, 0.), (.005, .02), (0., .02)),
                     ports=(scene().ports[0], replace(scene().ports[1], reference_plane_xy_m=(.005, .005))))
    assert "max_length" in {v["rule"] for v in check(design, {"max_length_m": .01})}


def test_invalid_annotation_is_an_actionable_violation():
    assert "footprint_constraint" in rules(replace(scene(), annotations=("layout_meta:{",)))


def test_off_grid_vertices_fail_closed():
    design = scene(*scene().conductors, rect("fine", "res", .0050000004, .001, .01, .002))
    assert "polygon_geometry" in rules(design)


def test_inverted_stack_and_missing_ports():
    design = replace(scene(), stackup=(Layer("bad", .001, .0005),), ports=())
    assert {"stackup", "port_connectivity"} <= rules(design)


def test_malformed_board_fails_closed():
    design = replace(scene(), board_outline=((0., 0.), (.02, .01), (.02, 0.), (0., .01)))
    assert "board_outline" in rules(design)


def test_unrecognized_input_type():
    with pytest.raises(ContractError, match="FilterPhysicalDesign"):
        check({})


@pytest.mark.parametrize("topology,kind,center,bw,prototype", [
    ("stepped_impedance_lowpass", "lowpass", 2.45e9, None, "butterworth"),
    ("parallel_coupled_bandpass", "bandpass", 5.8e9, .2e9, "chebyshev"),
    ("hairpin_bandpass", "bandpass", 5.8e9, .2e9, "chebyshev"),
    ("stub_bandstop", "bandstop", 2.4e9, 1.2e9, "butterworth"),
])
def test_generated_release_a_artwork_is_clean(topology, kind, center, bw, prototype):
    from simulation.filterlib.designer.layout import generate
    from simulation.filterlib.designer.synthesis import synthesize

    if bw is None:
        lo, hi = None, center
    else:
        hi = (bw+(bw*bw+4*center*center)**.5)/2
        lo = center*center/hi
    requirement = FilterRequirement(kind, lo, hi, ripple_db=.5,
                                    substrate=Substrate("RO4350B-test", 3.48, .0037, .000762))
    design = generate(requirement, synthesize(requirement, topology, prototype, 3))
    assert check(design) == []


def test_roundoff_in_grid_aligned_port_is_not_a_disconnect():
    design = scene()
    ports = (replace(design.ports[0], reference_plane_xy_m=(0., .005000000000000001)), design.ports[1])
    assert check(replace(design, ports=ports)) == []


@pytest.fixture(scope="module")
def square_hairpin():
    from simulation.filterlib.designer.layout import generate
    from simulation.filterlib.designer.synthesis import synthesize

    center, bandwidth = 5.8e9, 200e6
    hi = (bandwidth+(bandwidth*bandwidth+4*center*center)**.5)/2
    requirement = FilterRequirement("bandpass", center*center/hi, hi, ripple_db=.5,
                                    substrate=Substrate("ro4350b", 3.66, .0037, .000762))
    return generate(requirement, synthesize(requirement, "hairpin_bandpass", "chebyshev", 3),
                    corner_style="square")


@pytest.mark.parametrize("edit_length", [False, True])
def test_square_hairpin_rectangles_are_axis_aligned_and_drc_clean(square_hairpin, edit_length):
    from simulation.filterlib.designer.layout import is_axis_aligned, regenerate

    design = square_hairpin
    if edit_length:
        design = regenerate(design, {"l_res_2_m": 1.01*design.parameters["l_res_2_m"]})
    assert is_axis_aligned(design)
    assert check(design) == []
    for index in range(1, 4):
        pieces = [polygon for polygon in design.conductors if polygon.role == f"resonator_{index}"]
        assert len(pieces) == 3
        assert len({polygon.net for polygon in pieces}) == 1
        assert all(len(polygon.points) == 4 for polygon in pieces)


def test_square_hairpin_lifted_arm_reports_same_net_gap(square_hairpin):
    index = next(i for i, polygon in enumerate(square_hairpin.conductors)
                 if polygon.id == "resonator_2_left_arm")
    arm = square_hairpin.conductors[index]
    shifted = replace(arm, points=tuple((x, round((y+1e-9)*1e9)/1e9) for x, y in arm.points))
    copper = list(square_hairpin.conductors)
    copper[index] = shifted
    assert "min_gap" in rules(replace(square_hairpin, conductors=tuple(copper)))


def test_square_hairpin_abutting_arm_with_different_net_reports_short(square_hairpin):
    copper = tuple(replace(polygon, net="accidental_other_net")
                   if polygon.id == "resonator_2_left_arm" else polygon
                   for polygon in square_hairpin.conductors)
    assert "accidental_short" in rules(replace(square_hairpin, conductors=copper))


@pytest.fixture
def l12_geometry():
    """Exact shared L12-02..04 fixture; geometry only, without simulation."""
    through = Polygon("through", "signal",
                      ((0., .001), (.01, .001), (.01, .002), (0., .002)), "feed")
    return FilterPhysicalDesign(
        "stepped_impedance_lowpass", {}, {},
        ((0., 0.), (.01, 0.), (.01, .005), (0., .005)),
        (Layer("sub", 0., .0008, 3.48, 0.),), (through,),
        (Port("P1", 50., (0., .0015), (1., 0.), .001),
         Port("P2", 50., (.01, .0015), (-1., 0.), .001)),
        35e-6, 5.8e7, "review")


def test_l12_shared_geometry_valid_control(l12_geometry):
    assert check(l12_geometry) == []


def test_l12_02_exact_one_nm_shared_contact_neck_reproducer(l12_geometry):
    a = Polygon("a", "signal",
                ((0., .001), (.005, .001), (.005, .002), (0., .002)), "feed")
    b = Polygon("b", "signal",
                ((.005, .001999999), (.01, .001999999),
                 (.01, .002999999), (.005, .002999999)), "feed")
    neck = replace(l12_geometry, conductors=(a, b), ports=(l12_geometry.ports[0],
                   replace(l12_geometry.ports[1], reference_plane_xy_m=(.01, .002499999))))
    assert "min_trace" in rules(neck)


@pytest.mark.parametrize("contact_nm,should_fail", [(99999, True), (100000, False), (100001, False)])
def test_l12_shared_contact_width_exact_integer_boundary(l12_geometry, contact_nm, should_fail):
    lower = (2_000_000-contact_nm)/1e9
    upper = lower+.001
    copper = (rect("a", "signal", 0., .001, .005, .002, "feed"),
              rect("b", "signal", .005, lower, .01, upper, "feed"))
    design = replace(l12_geometry, conductors=copper,
                     ports=(l12_geometry.ports[0], replace(l12_geometry.ports[1],
                            reference_plane_xy_m=(.01, lower+.0005))))
    assert ("min_trace" in rules(design)) == should_fail
    if not should_fail:
        assert check(design) == []


def test_l12_02_same_neck_in_a_single_union_polygon_is_not_missed(l12_geometry):
    union = Polygon("union", "signal", (
        (0., .001), (.005, .001), (.005, .001999999), (.01, .001999999),
        (.01, .002999999), (.005, .002999999), (.005, .002), (0., .002)), "feed")
    neck = replace(l12_geometry, conductors=(union,), ports=(l12_geometry.ports[0],
                   replace(l12_geometry.ports[1], reference_plane_xy_m=(.01, .002499999))))
    assert "min_trace" in rules(neck)


@pytest.mark.parametrize("width_nm,should_fail", [(1, True), (99999, True), (100000, False), (100001, False)])
def test_local_width_at_reflex_notch_tip_uses_opposite_edge(l12_geometry, width_nm, should_fail):
    # A 45-degree V-notch leaves this copper width against the bottom edge.
    # No pair of parallel notch/bottom edges can certify the actual neck.
    tip_y = (1_000_000+width_nm)/1e9
    delta = .002-tip_y
    notched = Polygon("v_notch", "signal", (
        (0., .001), (.01, .001), (.01, .002), (.005+delta, .002),
        (.005, tip_y), (.005-delta, .002), (0., .002)), "feed")
    violations = check(replace(l12_geometry, conductors=(notched,)))
    assert ("min_trace" in {v["rule"] for v in violations}) == should_fail
    if not should_fail:
        assert violations == []


def test_collinear_contact_fragments_merge_before_width_comparison(l12_geometry):
    # The accepted 100 um contact is split into two 50 um edge records.
    a = Polygon("a", "signal", ((0., .001), (.005, .001), (.005, .00195),
                (.005, .002), (0., .002)), "feed")
    b = rect("b", "signal", .005, .0019, .01, .0029, "feed")
    design = replace(l12_geometry, conductors=(a, b), ports=(l12_geometry.ports[0],
                     replace(l12_geometry.ports[1], reference_plane_xy_m=(.01, .0024))))
    assert check(design) == []


def test_disconnected_contact_lengths_do_not_sum_to_minimum_width(l12_geometry):
    a = rect("a", "signal", 0., .002, .005, .003, "feed")
    upper = rect("upper", "signal", .005, .00295, .01, .00395, "feed")
    lower = rect("lower", "signal", .005, .00105, .01, .00205, "feed")
    design = replace(l12_geometry, conductors=(a, upper, lower),
                     ports=(replace(l12_geometry.ports[0], reference_plane_xy_m=(0., .0025)),
                            replace(l12_geometry.ports[1], reference_plane_xy_m=(.01, .00345))))
    assert "min_trace" in rules(design)


def test_wide_t_junction_retains_valid_copper_connectivity(l12_geometry):
    stub = rect("stub", "signal", .0045, .002, .0055, .0035, "stub")
    assert check(replace(l12_geometry, conductors=(*l12_geometry.conductors, stub))) == []


def test_l12_03_exact_outside_board_via_reproducer_fails_closed(l12_geometry):
    bad = replace(l12_geometry, vias=({"id": "V1", "xy_m": (.02, .02),
                  "drill_m": .0003, "pad_m": .0006, "net": "signal"},))
    assert "unsupported_via" in rules(bad)


@pytest.mark.parametrize("xy", [(.005, .0015), (.0001, .0015), (.02, .02), (),
                                  (.005,), (.005, .0015, .001), (.0050000001, .0015)])
def test_any_via_cannot_receive_drc_acceptance_until_geometry_is_supported(l12_geometry, xy):
    design = replace(l12_geometry, vias=({"id": "V1", "xy_m": xy,
                     "drill_m": .0003, "pad_m": .0006, "net": "signal"},))
    assert "unsupported_via" in rules(design)


def test_l12_04_exact_interrupted_aperture_reproducer(l12_geometry):
    notched = Polygon("through", "signal", (
        (0., .001), (.01, .001), (.01, .002), (0., .002),
        (0., .0012), (.0002, .0012), (.0002, .0011), (0., .0011)), "feed")
    violations = check(replace(l12_geometry, conductors=(notched,)))
    assert any(v["rule"] == "port_connectivity" and "P1" in v["message"] for v in violations)


@pytest.mark.parametrize("port_id", ["P1", "P2"])
@pytest.mark.parametrize("gap_nm", [1, 100000])
def test_whole_aperture_coverage_detects_gap_away_from_sampled_points(l12_geometry, port_id, gap_nm):
    low, high = .0011, (1_100_000+gap_nm)/1e9
    vertices = ((0., .001), (.01, .001), (.01, .002), (0., .002),
                (0., high), (.0002, high), (.0002, low), (0., low))
    if port_id == "P2":
        vertices = tuple((.01-x, y) for x, y in reversed(vertices))
    notched = Polygon("notched", "signal", vertices, "feed")
    violations = check(replace(l12_geometry, conductors=(notched,)))
    assert any(v["rule"] == "port_connectivity" and port_id in v["message"] for v in violations)


def test_full_port_aperture_can_be_covered_by_union_of_abutting_primitives(l12_geometry):
    copper = (rect("bottom", "signal", 0., .001, .01, .0015, "feed"),
              rect("top", "signal", 0., .0015, .01, .002, "feed"))
    assert check(replace(l12_geometry, conductors=copper)) == []


def test_other_net_copper_cannot_fill_a_declared_port_aperture(l12_geometry):
    copper = (rect("bottom", "signal", 0., .001, .01, .0015, "feed"),
              rect("top", "other_net", 0., .0015, .01, .002, "feed"))
    assert {"accidental_short", "port_connectivity"} <= rules(replace(l12_geometry, conductors=copper))


def test_connected_same_net_nonparallel_air_gap_is_not_hidden_by_union(l12_geometry):
    copper = (*l12_geometry.conductors,
              rect("lv", "signal", .003, .002, .004, .003),
              rect("lh", "signal", .003, .003, .005, .004),
              rect("rv", "signal", .006, .002, .007, .004000001),
              rect("rh", "signal", .005, .004000001, .007, .005000001))
    design = replace(l12_geometry, conductors=copper,
                     board_outline=((0., 0.), (.01, 0.), (.01, .008), (0., .008)))
    assert "min_gap" in rules(design)


def test_thin_primitive_subdivision_does_not_reduce_actual_union_width(l12_geometry):
    copper = tuple(rect(f"slab_{i}", "signal", 0., (1_000_000+50_000*i)/1e9,
                        .01, (1_000_000+50_000*(i+1))/1e9, "feed") for i in range(20))
    assert check(replace(l12_geometry, conductors=copper)) == []


def test_third_primitive_fills_an_apparent_source_polygon_gap(l12_geometry):
    copper = (rect("left", "signal", 0., .001, .005, .002, "feed"),
              rect("right", "signal", .00505, .001, .01, .002, "feed"),
              rect("fill", "signal", .005, .001, .00505, .002, "feed"))
    assert check(replace(l12_geometry, conductors=copper)) == []


@pytest.mark.parametrize("hole_height_nm,should_fail", [(50_000, True), (500_000, False)])
def test_union_holes_are_air_and_not_artificial_narrow_copper(l12_geometry, hole_height_nm, should_fail):
    top_bottom = (2_500_000+hole_height_nm)/1e9
    top = (3_000_000+hole_height_nm)/1e9
    copper = (*l12_geometry.conductors,
              rect("frame_bottom", "signal", .003, .002, .007, .0025),
              rect("frame_left", "signal", .003, .0025, .0035, top),
              rect("frame_right", "signal", .0065, .0025, .007, top),
              rect("frame_top", "signal", .0035, top_bottom, .0065, top))
    violations = check(replace(l12_geometry, conductors=copper))
    assert ("min_gap" in {v["rule"] for v in violations}) == should_fail
    assert "min_trace" not in {v["rule"] for v in violations}
    if not should_fail:
        assert violations == []


def test_port_halo_does_not_exempt_unrelated_same_net_edge_island(l12_geometry):
    island = rect("island", "signal", 0., .00215, .001, .00315)
    assert "copper_edge_clearance" in rules(replace(l12_geometry, conductors=(*l12_geometry.conductors, island)))


def test_45_degree_shared_contact_uses_true_union_neck_distance(l12_geometry):
    # Exact integer linear rotation/scaling: all widths scale by sqrt(2).
    def rotated(name, vertices):
        points = tuple(((x-y+4_000_000)/1e9, (x+y+4_000_000)/1e9) for x, y in vertices)
        return Polygon(name, "resonator", points, "resonator")
    a = rotated("a", ((0, 0), (1_500_000, 0), (1_500_000, 1_000_000), (0, 1_000_000)))
    b = rotated("b", ((1_500_000, 999_999), (3_000_000, 999_999),
                      (3_000_000, 1_999_999), (1_500_000, 1_999_999)))
    design = replace(l12_geometry, conductors=(*l12_geometry.conductors, a, b),
                     board_outline=((0., 0.), (.01, 0.), (.01, .012), (0., .012)))
    assert "min_trace" in rules(design)
