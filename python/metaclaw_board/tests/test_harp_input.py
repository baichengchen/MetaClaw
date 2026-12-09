"""Multilayer HARP input emission tests; these are software evidence only."""

import json

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely")
from shapely.geometry import box

from metaclaw_board import harp_input
from metaclaw_board.harp_cost import estimate


def polygon(shape):
    return [[list(shape.exterior.coords), *[list(ring.coords) for ring in shape.interiors]]]


def settings():
    return {
        "max_cell_mm": 0.2,
        "duration_ns": 1.0,
        "air_padding_mm": 0.5,
        "pml_cells": 4,
        "cpu_threads": 16,
        "max_wall_s": 28800,
        "memory_limit_mb": 65536,
        "dielectric_loss": "lossless",
    }


def job():
    return {
        "net": "RF",
        "excite": "all",
        "frequency": {"f_min": 8e9, "f_max": 12e9, "n_points": 3},
        "boundary": {
            "x": "open",
            "y": "open",
            "z_top": "open",
            "z_bottom": "open",
            "absorber": "pml",
        },
    }


def v4_inputs():
    extent = box(0, -1, 4, 1)
    ground = polygon(extent)
    trace = polygon(box(0.5, -0.25, 3.5, 0.25))
    via_pad = polygon(box(1.9, 0.65, 2.1, 0.85))
    # The source stack is intentionally top-down. The /4 builder must emit the
    # native bottom-up alternating stack and collapse finite copper thickness.
    layers = {
        "units": "mm",
        "frame": "solver",
        "net": "RF",
        "reference_nets": ["GND"],
        "extent": polygon(extent),
        "stack": [
            {"name": "S", "kind": "copper", "z0": 0.670, "z1": 0.705},
            {"name": "prepreg", "kind": "dielectric", "z0": 0.470, "z1": 0.670,
             "eps_r": 3.2, "tan_d": 0.003},
            {"name": "M2", "kind": "copper", "z0": 0.435, "z1": 0.470},
            {"name": "core2", "kind": "dielectric", "z0": 0.235, "z1": 0.435,
             "eps_r": 4.1, "tan_d": 0.004},
            {"name": "M1", "kind": "copper", "z0": 0.200, "z1": 0.235},
            {"name": "core1", "kind": "dielectric", "z0": 0.000, "z1": 0.200,
             "eps_r": 3.8, "tan_d": 0.002},
            {"name": "G", "kind": "copper", "z0": -0.035, "z1": 0.000},
        ],
        "copper": {
            "S": {"RF": trace, "GND": via_pad},
            "M2": {"GND": ground},
            "M1": {"GND": ground},
            "G": {"GND": ground},
        },
        "barrels": [{"net": "GND", "x": 2.0, "y": 0.75, "drill": 0.1,
                     "layers": ["S", "M2", "M1", "G"]}],
    }
    ports = [
        {"name": name, "net": "RF", "layer": "S", "ref_layer": "M2",
         "x": x, "y": 0.0, "width": 0.4, "z0": 50,
         "z_signal": 0.670, "z_reference": 0.470}
        for name, x in (("left", 0.75), ("right", 3.25))
    ]
    return job(), layers, ports, settings()


def v2_inputs():
    extent = box(0, -1, 2, 0)
    layers = {
        "units": "mm",
        "frame": "solver",
        "net": "RF",
        "reference_nets": ["GND"],
        "extent": polygon(extent),
        "barrels": [],
        "copper": {
            "F.Cu": {"RF": polygon(box(0.25, -0.75, 1.75, -0.25))},
            "B.Cu": {"GND": polygon(extent)},
        },
        "stack": [
            {"name": "F.Cu", "kind": "copper", "z0": 0.254, "z1": 0.289},
            {"name": "core", "kind": "dielectric", "z0": 0, "z1": 0.254,
             "eps_r": 3.66, "tan_d": 0.0037},
            {"name": "B.Cu", "kind": "copper", "z0": -0.035, "z1": 0},
        ],
    }
    ports = [
        {"name": name, "net": "RF", "layer": "F.Cu", "ref_layer": "B.Cu",
         "x": x, "y": -0.5, "width": 0.5, "z0": 50,
         "z_signal": 0.254, "z_reference": 0}
        for name, x in (("right", 1.5), ("left", 0.5))
    ]
    return job(), layers, ports, settings()


def test_map_job_keeps_v2_as_the_default_schema():
    request = harp_input.map_job(*v2_inputs())

    assert request["schema"] == "metaclaw.layout-em-request/1"
    assert request["input"]["schema"] == harp_input.BOARD_INPUT_SCHEMA
    assert "substrate" in request["input"] and "vias" in request["input"]
    assert "stackup" not in request["input"] and "barrels" not in request["input"]


def test_map_job_emits_complete_v4_multilayer_input_and_barrel():
    args = v4_inputs()
    warnings = []
    request = harp_input.map_job(*args, warnings, schema=harp_input.STACK_INPUT_SCHEMA)
    native = request["input"]

    assert native["schema"] == "metahz.layout-em-input/4"
    assert native["bounds_mm"] == [0.0, 4.0, -1.0, 1.0]
    assert [row.get("id") for row in native["stackup"] if row["kind"] == "copper"] == [
        "G", "M1", "M2", "S"
    ]
    dielectric = [row for row in native["stackup"] if row["kind"] == "dielectric"]
    assert [row["thickness_mm"] for row in dielectric] == pytest.approx([0.2, 0.2, 0.2])
    assert [row["epsilon_r"] for row in dielectric] == [3.8, 4.1, 3.2]
    assert [row["loss_tangent"] for row in dielectric] == [0.0, 0.0, 0.0]
    assert {row["layer_id"] for row in native["polygons"]} == {"G", "M1", "M2", "S"}
    assert [(port["layer_id"], port["reference_layer_id"]) for port in native["ports"]] == [
        ("S", "M2"), ("S", "M2")
    ]
    assert native["barrels"] == [{
        "id": "V1", "at_mm": [2.0, 0.75], "size_mm": 0.1,
        "from_layer": "G", "to_layer": "S",
    }]
    assert sum("dropped loss tangent" in warning for warning in warnings) == 3
    assert any("square solid PEC" in warning for warning in warnings)


def test_v4_json_round_trip_is_accepted_by_harp_cost():
    request = harp_input.build_v4(*v4_inputs())
    decoded = json.loads(json.dumps(request))
    before_estimate = json.dumps(decoded, sort_keys=True)

    cost = estimate(decoded["input"])

    assert json.dumps(decoded, sort_keys=True) == before_estimate
    assert cost["admissible"] is True
    assert cost["number_of_runs"] == 6
    assert len(cost["grids"]) == 3
    assert all(grid["cells_xyz"][2] > 1 for grid in cost["grids"])


def test_v4_per_frequency_loss_retains_each_dielectric_value():
    job_value, layers, ports, settings_value = v4_inputs()
    settings_value["dielectric_loss"] = "per_frequency"

    native = harp_input.map_job(
        job_value, layers, ports, settings_value, schema=harp_input.STACK_INPUT_SCHEMA
    )["input"]

    assert [row["loss_tangent"] for row in native["stackup"] if row["kind"] == "dielectric"] == [
        0.002, 0.004, 0.003
    ]


def test_map_job_refuses_unknown_layout_input_schema():
    with pytest.raises(harp_input.BridgeError, match="Unsupported HARP layout input schema"):
        harp_input.map_job(*v2_inputs(), schema="metahz.layout-em-input/3")


def test_recorded_barrel_moves_and_dropped_slivers_become_plan_notes():
    job_, layers, ports, settings_ = v2_inputs()
    layers["barrel_displacements"] = [
        {"net": "GND", "drill_mm": 0.3, "from_mm": [1.0, -0.5], "to_mm": [1.004, -0.5],
         "delta_mm": [0.004, 0.0], "distance_mm": 0.004},
        {"net": "GND", "drill_mm": 0.3, "from_mm": [1.2, -0.5], "to_mm": [1.2, -0.507],
         "delta_mm": [0.0, -0.007], "distance_mm": 0.007},
    ]
    layers["dropped_slivers"] = [
        {"layer": "F.Cu", "net": "GND", "area_mm2": 0.00002, "bounds_mm": [0.1, -0.9, 0.12, -0.899]},
    ]
    layers["ortho_raster"] = {"authored_line_displacements": [{"from_mm": 0.5, "to_mm": 0.503}],
                              "merge_below_mm": 0.005}
    warnings = []
    harp_input.map_job(job_, layers, ports, settings_, warnings)

    assert "Common raster moved 2 via barrels of net GND by at most 0.007 mm in solver frame" in warnings
    sliver = [note for note in warnings if note.startswith("Dropped 1 floating copper sliver ")]
    assert len(sliver) == 1 and "GND on F.Cu" in sliver[0] and "2e-05 mm^2" in sliver[0]
    coalesced = [note for note in warnings if note.startswith("Common raster coalesced")]
    assert len(coalesced) == 1 and coalesced[0].endswith(
        "the other copper islands, holes and same-layer net separation retained")


def test_no_barrel_or_sliver_note_without_records_and_unchanged_island_wording():
    job_, layers, ports, settings_ = v2_inputs()
    layers["ortho_raster"] = {"authored_line_displacements": [{"from_mm": 0.5, "to_mm": 0.503}]}
    warnings = []
    harp_input.map_job(job_, layers, ports, settings_, warnings)

    assert not any("via barrel" in note or "sliver" in note for note in warnings)
    assert any(note.endswith("; copper islands, holes and same-layer net separation retained") for note in warnings)
