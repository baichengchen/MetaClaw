"""Boundary physics/extent contracts; no AEDT process or solver is involved."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import boundaries


def source(kind="radiation", properties=None, target="domain", excitation="lumped_port"):
    return {"units": {"length": "mm"}, "studies": [{"frequency": {"value": 3, "unit": "GHz"}}],
            "nodes": [{"id": "body"}, {"id": "port"}],
            "excitations": [{"kind": excitation}],
            "boundaries": [{"id": "boundary1", "kind": kind, "target": target,
                            "properties": properties if properties is not None else {"all_sides": True}}]}


def measured():
    return {"model_units": "mm", "objects": [
        {"name": "Body", "node_id": "body", "bounds": [-2, -3, -4, 2, 3, 4],
         "semantic_tags": ["explicit_source_airbox"]},
        {"name": "Port", "node_id": "port", "bounds": [-1, -1, 4, 1, 1, 4],
         "face_ids": [700], "semantic_tags": ["port_sheet"]}]}


def test_quarter_wavelength_uses_frequency_and_actual_source_extents():
    simir = source(properties={"all_sides": True, "quarter_wavelength_padding_requested": True})
    plan = boundaries.plan_boundaries(simir, measured())
    bc = plan["boundaries"][0]
    padding = 299792458.0 / 3e9 / 0.001 / 4
    assert bc["requested_padding"]["x_neg"] == pytest.approx(padding)
    assert bc["required_bounds"][0] == pytest.approx(-2 - padding)
    result = boundaries.verify_enclosure(plan, bc, bc["required_bounds"])
    assert result["actual_padding"]["z_pos"] == pytest.approx(padding)
    bad = list(bc["required_bounds"])
    bad[5] -= 0.1
    with pytest.raises(RuntimeError, match="z_pos"):
        boundaries.verify_enclosure(plan, bc, bad)


def test_native_padding_is_measured_without_inventing_missing_source_value():
    plan = boundaries.plan_boundaries(source(excitation="plane_wave"), measured())
    bc = plan["boundaries"][0]
    assert plan["intent"]["family"] == "scattering"
    assert bc["requested_padding"] is None
    assert bc["enclosed_object_names"] == ["Body", "Port"]
    assert "face_ids" not in plan["source_objects"][0]  # CAD faces remain lazy.
    with pytest.raises(RuntimeError, match="z_pos"):
        boundaries.verify_enclosure(plan, bc, [-3, -4, -5, 3, 4, 3.9])


def test_waveguide_face_exclusions_preserve_target_and_port_identity():
    plan = boundaries.plan_boundaries(source("pec", {"selection": "exterior_faces_except_ports",
                                     "exclude_nodes": ["port"]}, "body", "wave_port"), measured())
    bc = plan["boundaries"][0]
    assert plan["intent"]["family"] == "guided_port_driven"
    assert "required_bounds" not in bc
    assert bc["target_objects"][0]["name"] == "Body"
    assert bc["excluded_port_objects"]["port"][0]["face_ids"] == [700]
    assert plan["source_bounds"] == [-2, -3, -4, 2, 3, 4]


@pytest.mark.parametrize("kind,properties,target,excitation", [
    ("periodic", {"axes": ["x", "y"], "phase_delay_param1": "12deg"}, "domain", "floquet_port"),
    ("radiation", {"assignment": "object"}, "port", "wave_port"),
])
def test_cell_and_explicit_carrier_do_not_gain_surrounding_airbox_rule(kind, properties, target, excitation):
    plan = boundaries.plan_boundaries(source(kind, properties, target, excitation), measured())
    bc = plan["boundaries"][0]
    assert "required_bounds" not in bc
    assert bc["properties"] == properties
    if target == "port":
        assert bc["target_objects"][0]["face_ids"] == [700]


def test_parameter_padding_converts_declared_units_without_six_digit_rounding():
    simir = source(properties={"all_sides": True, "padding": {"parameter_id": "clearance"}})
    simir["parameters"] = [{"id": "clearance", "dimension": "length", "unit": "mm", "value": .1896054}]
    plan = boundaries.plan_boundaries(simir, measured())
    assert plan["boundaries"][0]["requested_padding"]["x_neg"] == .1896054


@pytest.mark.parametrize("mutation", ["units", "nonfinite", "reversed"])
def test_corrupt_measured_coordinates_are_not_accepted(mutation):
    geometry = measured()
    if mutation == "units":
        geometry["model_units"] = "m"
    elif mutation == "nonfinite":
        geometry["objects"][0]["bounds"][0] = float("nan")
    else:
        geometry["objects"][0]["bounds"][0] = 8
    with pytest.raises(ValueError):
        boundaries.plan_boundaries(source(), geometry)


def fake_backend(region_bounds=None, domain=None, padding=None):
    functions = {f"create_{route}_{kind}{suffix}_boundaries": lambda *args: []
                 for kind in ("pec", "pmc")
                 for route, suffix in (("exterior", ""), ("targeted", "_side"), ("targeted", "_object"))}
    functions.update(require_disjoint_perfect_native_assignments=lambda records: records,
                     create_solver_domain=lambda *args: domain,
                     solver_domain_padding=lambda *args: padding,
                     create_open_region_boundaries=lambda *args: [] if region_bounds is None else [
                         {"boundary_id": "boundary1", "region_bounding_box": region_bounds}],
                     create_targeted_radiation_boundaries=lambda *args: None,
                     create_periodic_boundaries=lambda *args: [])
    return SimpleNamespace(**functions)


def context():
    return {"frames": {}, "length_unit": "mm", "objects": {}, "measured_geometry": measured(),
            "phase": lambda name: nullcontext()}


def test_apply_rejects_native_region_that_does_not_enclose_source_carriers():
    with pytest.raises(RuntimeError, match="z_pos"):
        boundaries.apply(None, source(), fake_backend([-3, -4, -5, 3, 4, 3.9]), context())
    report = boundaries.apply(None, source(), fake_backend([-3, -4, -5, 3, 4, 5]), context())
    assert report["open_region_boundaries"][0]["measured_enclosure"]["enclosure_verified"] is True


def test_apply_preserves_periodic_zero_lateral_padding_and_owned_domain():
    domain = SimpleNamespace(name="Cell", bounding_box=[-2, -3, -4.001, 2, 3, 4.001])
    padding = dict(x_neg=0, y_neg=0, z_neg=.001, x_pos=0, y_pos=0, z_pos=.001)
    ctx = context()
    report = boundaries.apply(None, source("periodic", {"axes": ["x", "y"]}, excitation="floquet_port"),
                              fake_backend(domain=domain, padding=padding), ctx)
    assert ctx["domain"] is domain
    assert report["solver_domain"]["padding"] == padding
    assert report["solver_domain"]["measured_extent_check"]["enclosure_verified"] is True
