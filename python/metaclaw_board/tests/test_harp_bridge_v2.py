"""Board-artwork protocol tests; these do not substitute for physical tests."""

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely; managed locks are deferred to WP9")
import copy
import json
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from .support import settings as harp_settings
from metaclaw_board import harp_input as bridge


def polygon(poly):
    return [[list(poly.exterior.coords), *[list(r.coords) for r in poly.interiors]]]


def inputs():
    job = {"net": "RF", "excite": "all", "frequency": {"f_min": 1e9, "f_max": 2e9, "n_points": 2},
           "boundary": {"x": "open", "y": "open", "z_top": "open", "z_bottom": "open", "absorber": "pml"}}
    layers = {"units": "mm", "frame": "solver", "net": "RF", "reference_nets": ["GND"],
              "extent": polygon(box(0, -1, 2, 0)), "barrels": [],
              "copper": {"F.Cu": {"RF": polygon(box(0.25, -0.75, 1.75, -0.25))},
                         "B.Cu": {"GND": polygon(box(0, -1, 2, 0))}},
              "stack": [{"name": "F.Cu", "kind": "copper", "z0": 0.254, "z1": 0.289},
                        {"name": "core", "kind": "dielectric", "z0": 0, "z1": 0.254,
                         "eps_r": 3.66, "tan_d": 0.0037},
                        {"name": "B.Cu", "kind": "copper", "z0": -0.035, "z1": 0}]}
    ports = [{"name": name, "net": "RF", "layer": "F.Cu", "ref_layer": "B.Cu", "x": x,
              "y": -0.5, "width": 0.5, "z0": 50, "z_signal": 0.254, "z_reference": 0}
             for name, x in (("right", 1.5), ("left", 0.5))]
    return job, layers, ports, harp_settings()


def test_harp_v2_preserves_pad_centres_order_and_loss_policy():
    args = inputs()
    warnings = []
    inp = bridge.map_job(*args, warnings)["input"]
    assert inp["schema"] == "metahz.layout-em-input/2"
    assert [p["at_mm"] for p in inp["ports"]] == [[1.5, -0.5], [0.5, -0.5]]
    assert [p["id"] for p in inp["ports"]] == ["P1", "P2"]
    assert all(p["kind"] == "pad" for p in inp["ports"])
    assert inp["substrate"]["loss_tangent"] == 0
    assert any("0.0037" in w and "loss tangent" in w for w in warnings)
    assert "dielectric_loss" not in inp["settings"]
    assert "solve_band_hz" not in inp["settings"]
    args[-1]["dielectric_loss"] = "per_frequency"
    assert bridge.map_job(*args)["input"]["substrate"]["loss_tangent"] == 0.0037


def test_harp_v2_keeps_ground_holes_outline_and_coplanar_reference():
    job, layers, ports, settings = inputs()
    ground = box(0, -1, 2, 0).difference(box(0.8, -0.9, 1.2, -0.7))
    layers["copper"]["B.Cu"]["GND"] = polygon(ground)
    layers["copper"]["F.Cu"]["GND"] = polygon(box(0.25, -0.125, 1.75, 0))
    inp = bridge.map_job(job, layers, ports, settings)["input"]
    ground_out = [p for p in inp["polygons"] if p["layer"] == "ground"]
    assert len(ground_out) == 1 and len(ground_out[0]["holes_mm"]) == 1
    assert bridge.Polygon(ground_out[0]["points_mm"], ground_out[0]["holes_mm"]).equals(ground)
    assert len([p for p in inp["polygons"] if p["layer"] == "signal"]) == 2
    assert all(p["polygon_id"] == inp["polygons"][0]["id"] for p in inp["ports"])


def test_harp_v2_maps_reference_barrels_only():
    args = inputs()
    args[1]["copper"]["F.Cu"]["GND"] = polygon(box(0.25, -0.125, 1.75, 0))
    args[1]["barrels"] = [{"net": "GND", "x": 1, "y": -0.0625, "drill": 0.1,
                           "layers": ["F.Cu", "B.Cu"]}]
    warnings = []
    inp = bridge.map_job(*args, warnings)["input"]
    assert inp["vias"] == [{"id": "via_0", "at_mm": [1, -0.0625], "size_mm": 0.1}]
    assert any("square solid PEC" in w for w in warnings)
    args[1]["barrels"][0]["net"] = "RF"
    with pytest.raises(bridge.BridgeError, match="changes layers"):
        bridge.map_job(*args)


def test_harp_v2_drops_only_screened_lower_copper():
    args = inputs()
    args[1]["stack"].append({"name": "lower", "kind": "copper", "z0": -1, "z1": -0.965})
    args[1]["copper"]["lower"] = {"GND": args[1]["extent"]}
    warnings = []
    bridge.map_job(*args, warnings)
    assert any("Dropped copper layer lower" in w for w in warnings)
    args[1]["copper"]["B.Cu"]["GND"] = polygon(box(0.25, -1, 2, 0))
    with pytest.raises(bridge.BridgeError, match="Cannot drop lower"):
        bridge.map_job(*args)
    args[1]["copper"]["B.Cu"]["GND"] = args[1]["extent"]
    args[1]["reference_covers_extent"] = {"B.Cu": False}
    with pytest.raises(bridge.BridgeError, match="Cannot drop lower"):
        bridge.map_job(*args)


def test_harp_v2_drop_refusal_names_original_missing_trace_fraction_and_layer():
    args = inputs()
    layers = args[1]
    layers["stack"].append({"name": "lower", "kind": "copper", "z0": -1, "z1": -0.965})
    layers["copper"]["lower"] = {"GND": layers["extent"]}
    layers["reference_covers_extent"] = {"B.Cu": False}
    # Original coverage is retained even if the raster subsequently fills a
    # small gap; it cannot authorize dropping the lower copper.
    layers["reference_trace_coverage"] = {"B.Cu": 0.891362}
    layers["reference_extent_coverage"] = {"B.Cu": 0.88}
    with pytest.raises(bridge.BridgeError, match=r"0\.108638 \(10\.864%\).*B.Cu.*88\.000%"):
        bridge.map_job(*args)


@pytest.mark.parametrize("change,reason", [
    (lambda j, l, p, s: p.append(copy.deepcopy(p[0])), "exactly two"),
    (lambda j, l, p, s: p[0].update(z0=75), "50-ohm"),
    (lambda j, l, p, s: l["copper"].update({"extra": {"RF": l["copper"]["F.Cu"]["RF"]}}), "changes layers"),
    (lambda j, l, p, s: p[0].update(x=2.5), "aperture"),
    (lambda j, l, p, s: l["copper"]["B.Cu"].update(GND=polygon(box(0, -0.4, 2, 0))), "no reference copper"),
    (lambda j, l, p, s: s.update(dielectric_loss="unknown"), "dielectric_loss"),
])
def test_harp_v2_still_refuses_unsupported_cases(change, reason):
    args = inputs()
    change(*args)
    with pytest.raises(bridge.BridgeError, match=reason):
        bridge.map_job(*args)


def test_harp_v2_caps_native_frequency_count_and_includes_pulse_tail():
    args = inputs()
    args[-1].pop("solve_band_hz", None)    # the requested-band plan; the shared band is tested below
    args[0]["frequency"].update(f_min=8e9, f_max=12e9, n_points=201)
    args[-1]["duration_ns"] = 0.2
    warnings = []
    inp = bridge.map_job(*args, warnings)["input"]
    # Was 41 (board.rs's limit); the native scene admits 32 targets, one per frequency.
    assert len(inp["frequencies_hz"]) == 32
    assert inp["frequencies_hz"][0] == 8e9 and inp["frequencies_hz"][-1] == 12e9
    sigma_ns = 1e9 / (2 * np.pi * 5e9)
    assert inp["settings"]["duration_ns"] * 0.75 >= 12 * sigma_ns + 0.3
    assert any("interpolates" in w for w in warnings)


def test_harp_v2_shared_solve_band_covers_requests_inside_it():
    args = inputs()
    args[-1]["solve_band_hz"] = [1e8, 2e10]
    shared = np.linspace(1e8, 2e10, 32).tolist()    # was 41 native points; the scene admits 32
    requests = []
    for low, high, count in ((1e8, 2e10, 201), (4e9, 9e9, 41), (1e9, 1e10, 41), (5e9, 5e9, 1)):
        args[0]["frequency"].update(f_min=low, f_max=high, n_points=count)
        warnings = []
        requests.append(bridge.map_job(*args, warnings))
        assert requests[-1]["input"]["frequencies_hz"] == shared
        assert any("shared band" in w and "interpolates" in w for w in warnings)
    assert all(r == requests[0] for r in requests[1:])
    # A request reaching outside the band is solved on its own band, never extrapolated.
    args[0]["frequency"].update(f_min=1e9, f_max=2.5e10, n_points=11)
    warnings = []
    inp = bridge.map_job(*args, warnings)["input"]
    assert inp["frequencies_hz"] == np.linspace(1e9, 2.5e10, 11).tolist()
    assert any("outside solve_band_hz" in w for w in warnings)
    args[-1]["solve_band_hz"] = [2e10, 1e8]
    with pytest.raises(bridge.BridgeError, match="solve_band_hz"):
        bridge.map_job(*args)


