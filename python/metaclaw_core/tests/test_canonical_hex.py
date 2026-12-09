"""Behavioral checks for generated canonical geometry, not template matching."""
from copy import deepcopy
import math

import pytest

from metaclaw_core.canonical_hex import (
    DEFAULTS, build_metahawk_hex, describe_metahawk_hex, normalize_request,
    preview_from_canonical, request_from_canonical, _canonical_wall_outline,
)


def area(points):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])) / 2


def test_nominal_reference_is_generated_as_one_loop_with_exact_source_dimensions():
    model = build_metahawk_hex()
    assert model["schema"] == {"name": "metaclaw.canonical_simulation", "version": "1.0"}
    preview = preview_from_canonical(model)
    assert preview["bounds_mm"] == pytest.approx([-4.038675134594813, -2.1650635094610964, 0,
                                                  4.038675134594813, 2.1650635094610964, 1], abs=1e-9)
    wall, = preview["screen_polygons"]
    assert len(wall["exterior_xy_mm"]) == 12
    assert len(wall["holes_xy_mm"]) == 1
    assert len(wall["holes_xy_mm"][0]) == 6
    assert wall["volume_mm3"] == pytest.approx(13.845299461620742, abs=1e-8)
    assert area(wall["exterior_xy_mm"]) > 0
    assert area(wall["holes_xy_mm"][0]) < 0
    assert all("aedt" not in str(value).lower() for value in model.values())


@pytest.mark.parametrize("aperture,wall,height", [(4.2, .8, 1.3), (2.9, 1.2, .7), (.2, .02, .02), (100, 10, 10)])
def test_unprepared_dimensions_drive_both_canonical_csg_and_actual_preview(aperture, wall, height):
    model = build_metahawk_hex({"aperture_mm": aperture, "wall_mm": wall, "thickness_mm": height})
    preview = preview_from_canonical(model)
    solid, = preview["screen_polygons"]
    nominal = (aperture + wall) / math.sqrt(3)
    outer = nominal + wall / math.sqrt(3)
    hx, hy = nominal + outer / 2, (aperture + wall) / 2
    assert preview["bounds_mm"] == pytest.approx([-hx, -hy, 0, hx, hy, height], abs=1e-8)
    hole = solid["holes_xy_mm"][0]
    assert max(y for _, y in hole) - min(y for _, y in hole) == pytest.approx(aperture, abs=1e-8)
    assert len(hole) == 6 and len(solid["exterior_xy_mm"]) == 12
    assert solid["z_mm"] == [0, height]
    # Independent analytic outline of the reference tabs and half-wall trims.
    join = outer - wall / (2 * math.sqrt(3))
    trim = outer - nominal / 2
    expected_outline = [[hx, -wall / 2], [hx, wall / 2], [join, wall / 2], [trim, hy], [-trim, hy], [-join, wall / 2],
                        [-hx, wall / 2], [-hx, -wall / 2], [-join, -wall / 2], [-trim, -hy], [trim, -hy], [join, -wall / 2]]
    expected_volume = (area(expected_outline) - math.sqrt(3) * aperture ** 2 / 2) * height
    assert solid["volume_mm3"] == pytest.approx(expected_volume, abs=1e-6)
    assert model != build_metahawk_hex()
    native_box = next(node for node in model["geometry"] if node["id"] == "OuterSlab0")
    assert native_box["definition"]["size"] == pytest.approx([2 * outer, math.sqrt(3) * outer, height])


def test_preview_evaluates_changed_graph_instead_of_reading_dimension_labels():
    original = build_metahawk_hex()
    altered = deepcopy(original)
    slab = next(node for node in altered["geometry"] if node["id"] == "LeftTab")
    slab["definition"]["size"][1] *= 1.1
    before = _canonical_wall_outline(original)
    after = _canonical_wall_outline(altered)
    assert before != after
    # Public family admission refuses label/graph divergence rather than showing
    # a plausible replacement preview for a modified construction record.
    with pytest.raises(ValueError, match="graph/material/study"):
        preview_from_canonical(altered)


def test_material_and_study_values_come_from_the_same_canonical_record():
    request = {"eps_r": 4.2, "mu_r": 1.1, "conductivity_s_m": 17.3, "loss_tangent": .03,
               "adaptive_frequency_ghz": 82, "sweep_start_ghz": 78, "sweep_stop_ghz": 86, "sweep_step_ghz": .2}
    model = build_metahawk_hex(request)
    facts = describe_metahawk_hex(model)
    parameters = {row["id"]: row["value"] for row in model["parameters"]}
    assert all(parameters[name] == value for name, value in request.items())
    assert facts["material"] == {"eps_r_real": 4.2, "mu_r": 1.1, "conductivity_s_m": 17.3, "additional_loss_tangent": .03}
    assert facts["study"]["adaptive_frequency_ghz"] == 82
    assert model["studies"][1]["frequencies"]["points"] == 41
    for prop, source in [("relativePermittivity", "eps_r"), ("relativePermeability", "mu_r"),
                         ("conductivity", "conductivity_s_m"), ("electricLossTangent", "loss_tangent")]:
        assert model["materials"][0]["electromagnetic"][prop]["value"] == {"parameterId": source}


def test_periodic_and_port_targets_are_exact_existing_canonical_face_selections():
    model = build_metahawk_hex()
    assert len(model["selections"]) == 6
    for selection in model["selections"]:
        assert selection["version"] == "1.0" and selection["scope"] == "geometry"
        assert selection["ownerGeometryIds"] == ["AirDomain"]
        assert selection["selector"]["kind"] == "axis_extremum"
        assert selection["expectedCardinality"] == 1
    assert model["excitations"][0]["apertureSelectionId"] == "PortTop"
    assert model["excitations"][1]["apertureSelectionId"] == "PortBottom"
    assert model["excitations"][0]["modes"] == ["TE", "TM"]
    assert model["boundaries"][0]["primarySelectionId"] == "PeriodicXPrimary"
    assert all(row["kind"] == "periodic" and row["phaseShift"]["value"] == 0 for row in model["boundaries"])
    assert not any(row["id"] in {"condPLAFloor", "copperGND"} for row in model["geometry"])


def test_invalid_and_ambiguous_requests_refuse():
    for request in [{"aperture_mm": 0}, {"aperture_mm": True}, {"thickness_mm": 20},
                    {"eps_r": float("nan")}, {"loss_tangent": -.1}, {"unknown": 1},
                    {"sweep_start_ghz": 85, "sweep_stop_ghz": 77}, {"sweep_step_ghz": .3},
                    {"adaptive_frequency_ghz": 90}]:
        with pytest.raises(ValueError):
            build_metahawk_hex(request)
    model = build_metahawk_hex()
    model["parameters"] = model["parameters"][1:]
    with pytest.raises(ValueError, match="incomplete"):
        request_from_canonical(model)
    assert normalize_request({}) == DEFAULTS


def test_deterministic_and_independent_design_records():
    first = build_metahawk_hex({"aperture_mm": 4.2})
    second = build_metahawk_hex({"aperture_mm": 4.2})
    assert first == second
    first["materials"][0]["name"] = "changed"
    assert second["materials"][0]["name"] == "Conductive PLA"


def test_canonical_collection_and_commutative_operand_order_do_not_change_admission():
    original = build_metahawk_hex({"aperture_mm": 4.2})
    reordered = deepcopy(original)
    for key in ("parameters", "materials", "geometry", "selections", "excitations", "boundaries", "studies"):
        reordered[key].reverse()
    for node in reordered["geometry"]:
        if node["kind"] == "boolean" and node["operation"] in ("union", "intersect"):
            node["operands"].reverse()
    for study in reordered["studies"]:
        for key in ("geometryIds", "excitationIds", "boundaryIds", "monitorIds"):
            study[key].reverse()
    assert request_from_canonical(reordered) == request_from_canonical(original)
    assert preview_from_canonical(reordered)["screen_polygons"][0]["volume_mm3"] == pytest.approx(
        preview_from_canonical(original)["screen_polygons"][0]["volume_mm3"], abs=1e-8)
