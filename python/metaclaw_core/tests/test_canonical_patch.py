"""Physical construction/initializer contracts only; no numerical or native job."""
from copy import deepcopy
import math

import pytest

from metaclaw_core.canonical_patch import (
    DEFAULTS, build_rectangular_patch, box_bounds, describe_rectangular_patch,
    normalize_request, request_from_canonical,
)


def test_retained_si_initializer_fixture_has_expected_fringing_and_dimensions():
    model = build_rectangular_patch()
    facts = describe_rectangular_patch(model)
    assert facts["dimensions"]["patch_width_mm"] == pytest.approx(1.766544000003194, abs=1e-12)
    assert facts["dimensions"]["patch_length_mm"] == pytest.approx(1.4028416641455137, abs=1e-12)
    assert facts["initializer"]["effective_permittivity"] == pytest.approx(2.771679, abs=1e-6)
    assert facts["initializer"]["fringing_extension_mm"] == pytest.approx(.0488844, abs=1e-7)
    assert facts["initializer"]["qualified"] is False
    assert "unvalidated" in facts["initializer"]["approximation"]
    assert model["schema"] == {"name": "metaclaw.canonical_simulation", "version": "1.0"}


def test_finite_boxes_feed_contact_air_and_actual_port_share_one_graph():
    model = build_rectangular_patch()
    facts = describe_rectangular_patch(model)
    bodies = {s["role"]: s["bounds_mm"] for s in facts["geometry"]["solids"]}
    assert set(bodies) == {"substrate", "ground", "patch", "feed"}
    assert bodies["ground"][2] == -.018 and bodies["ground"][5] == 0
    assert bodies["substrate"][2] == 0 and bodies["substrate"][5] == .1
    assert bodies["patch"][2] == pytest.approx(.1) and bodies["patch"][5] == pytest.approx(.118)
    assert bodies["feed"][4] == pytest.approx(bodies["patch"][1])
    assert bodies["feed"][0] > bodies["patch"][0] and bodies["feed"][3] < bodies["patch"][3]
    # Finite feed/patch solids touch at a face; they do not overlap in volume.
    assert min(bodies["feed"][4], bodies["patch"][4]) - max(bodies["feed"][1], bodies["patch"][1]) == pytest.approx(0)
    physical = facts["geometry"]["bounds_mm"]
    air = facts["geometry"]["air_region"]["bounds_mm"]
    assert air == pytest.approx([physical[i] - 1.5 for i in range(3)] + [physical[i + 3] + 1.5 for i in range(3)])
    port = facts["geometry"]["port"]
    assert port["plane"] == "ZX" and port["signal"] == "feed" and port["reference"] == "ground"
    assert port["integration_line_mm"] == [[0., bodies["feed"][1], 0.], [0., bodies["feed"][1], .1]]
    assert all(point[1] == bodies["feed"][1] for point in port["vertices_mm"])
    assert {point[2] for point in port["vertices_mm"]} == {0., .1}
    assert port["reference_impedance_ohm"] == 50 and port["renormalize"] is True and port["deembed"] is False
    assert port["power_w"] == 1 and port["phase_deg"] == 0
    assert not any(b["kind"] == "periodic" for b in model["boundaries"])
    assert not any(e["kind"] == "floquet_port" for e in model["excitations"])
    assert len(model["geometry"]) == 6


@pytest.mark.parametrize("name,value", [
    ("frequency_ghz", 61.), ("sweep_start_ghz", 54.), ("sweep_stop_ghz", 66.), ("sweep_step_ghz", .25),
    ("substrate_eps_r", 3.4), ("substrate_loss_tangent", .008), ("substrate_thickness_mm", .08),
    ("metal_thickness_mm", .02), ("metal_conductivity_s_m", 4.8e7), ("feed_length_mm", .7),
    ("feed_width_mm", .18), ("ground_margin_mm", .8), ("air_padding_mm", 1.8),
])
def test_each_variable_parameter_changes_its_canonical_source_and_copied_facts(name, value):
    request = {**DEFAULTS, name: value}
    model = build_rectangular_patch(request)
    assert request_from_canonical(model) == request
    assert model != build_rectangular_patch()
    values = {row["id"]: row["value"] for row in model["parameters"]}
    assert values[name] == value
    facts = describe_rectangular_patch(model)
    if name in facts["dimensions"]:
        assert facts["dimensions"][name] == value
    assert facts["study"]["sweep_points"] == round((request["sweep_stop_ghz"] - request["sweep_start_ghz"]) / request["sweep_step_ghz"]) + 1


@pytest.mark.parametrize("changes", [
    {"frequency_ghz": True}, {"substrate_eps_r": math.inf}, {"metal_conductivity_s_m": math.nan},
    {"substrate_thickness_mm": 0}, {"feed_width_mm": 0}, {"metal_thickness_mm": .2},
    {"feed_width_mm": 2.}, {"substrate_thickness_mm": .8}, {"reference_impedance_ohm": 75.},
    {"sweep_step_ghz": .3}, {"sweep_stop_ghz": 54.}, {"frequency_ghz": 70.},
    {"sweep_step_ghz": .001}, {"source_path": "untrusted.aedt"},
])
def test_invalid_or_out_of_scope_initializer_refuses(changes):
    with pytest.raises(ValueError):
        build_rectangular_patch(changes)


@pytest.mark.parametrize("mutation", ["box", "material", "line", "phase", "radiation", "sheet_rotation", "extra", "boolean_numeric"])
def test_graph_material_port_or_study_tampering_cannot_gain_a_plausible_preview(mutation):
    model = build_rectangular_patch()
    if mutation == "box":
        next(g for g in model["geometry"] if g["id"] == "feed")["definition"]["size"][0] *= 1.1
    elif mutation == "material":
        model["materials"][0]["electromagnetic"]["relativePermeability"]["value"] = 1.1
    elif mutation == "line":
        model["excitations"][0]["integrationLine"]["end"][0] = .1
    elif mutation == "phase":
        next(p for p in model["parameters"] if p["id"] == "phase_deg")["value"] = 1.
    elif mutation == "radiation":
        model["boundaries"][0]["kind"] = "pec"
    elif mutation == "sheet_rotation":
        next(g for g in model["geometry"] if g["id"] == "P1Sheet")["transforms"].reverse()
    elif mutation == "extra":
        model["hidden_template_path"] = "foreign.aedt"
    else:
        model["materials"][0]["electromagnetic"]["relativePermeability"]["value"] = True
    with pytest.raises(ValueError, match="graph/material/port/study"):
        describe_rectangular_patch(model)


def test_independent_collection_order_does_not_change_patch_geometry():
    model = build_rectangular_patch()
    changed = deepcopy(model)
    for collection in ("parameters", "materials", "geometry", "selections", "studies"):
        changed[collection].reverse()
    for study in changed["studies"]:
        study["geometryIds"].reverse()
    changed["boundaries"][0]["targetSelectionIds"].reverse()
    assert describe_rectangular_patch(changed) == describe_rectangular_patch(model)
    assert box_bounds(changed, "AirDomain") == box_bounds(model, "AirDomain")
