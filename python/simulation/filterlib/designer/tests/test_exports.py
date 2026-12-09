"""Scene/export round trips with independent readers and integer-nm vertices."""
from __future__ import annotations

import io
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from simulation.filterlib.designer import exports
from simulation.filterlib.designer.contracts import (
    ContractError, Evaluation, FilterPhysicalDesign, FilterRequirement, Layer, Polygon, Port, Substrate,
    pack_s_matrix,
)


@pytest.fixture
def design():
    # Deliberately nonrectangular copper and nonzero/negative board origin;
    # exporting only bounding boxes or four-decimal-mm coordinates must fail.
    return FilterPhysicalDesign(
        topology="hairpin_bandpass", parameters={"w_res_m": .001000001},
        parameter_bounds={"w_res_m": (.0001, .003)},
        board_outline=((-0.001, -.002), (.02, -.002), (.02, .014), (-.001, .014)),
        stackup=(Layer("substrate", 0., .000762, 3.66, .0037),
                 Layer("air", .000797, .006, kind="air")),
        conductors=(Polygon("U_1", "resonator_1", (
            (.003000001, .002), (.006, .002), (.0065, .0025),
            (.0065, .011), (.0055, .011), (.0055, .003),
            (.004, .003), (.004, .011), (.003000001, .011)), "resonator_1"),
            Polygon("feed<1>", "signal", ((-.001, .004), (.0015, .004),
                    (.0015, .005200001), (-.001, .005200001)), "feed")),
        ports=(Port("P1", 50., (-.001, .0046000005), (1., 0.), .001200001),
               Port("P2", 50., (.02, .0046), (-1., 0.), .0012)),
        copper_thickness_m=.000035, conductivity_s_per_m=5.8e7,
        substrate_id="ro4350b").finalize()


@pytest.fixture
def evaluation(design):
    # Nonreciprocal fixture tests the export format, not a passive-filter model.
    s = np.array([[[.1+.2j, .21-.03j], [.85+.04j, -.12+.09j]],
                  [[.11+.19j, .19-.05j], [.81+.06j, -.13+.07j]]])
    return Evaluation("format_fixture", "1", "circuit", design.revision, "completed",
                      (1e9, 1.000123456789e9), pack_s_matrix(s), badge="circuit_only")


def _nm_points(points):
    return tuple((round(x*1e9), round(y*1e9)) for x, y in points)


def _dxf_polygons(text):
    """Read the DXF code-value stream independently of the writer."""
    lines = text.splitlines()
    tags = [(int(lines[i]), lines[i+1]) for i in range(0, len(lines), 2)]
    result = []
    index = 0
    while index < len(tags):
        if tags[index] != (0, "LWPOLYLINE"):
            index += 1
            continue
        index += 1
        entity = []
        while index < len(tags) and tags[index][0] != 0:
            entity.append(tags[index])
            index += 1
        layer = next(value for code, value in entity if code == 8)
        assert next(value for code, value in entity if code == 70) == "1"
        coordinates = [(code, float(value)) for code, value in entity if code in (10, 20)]
        assert len(coordinates) == 2*int(next(value for code, value in entity if code == 90))
        assert all(coordinates[i][0] == 10 and coordinates[i+1][0] == 20 for i in range(0, len(coordinates), 2))
        points = [(coordinates[i][1]/1000, coordinates[i+1][1]/1000) for i in range(0, len(coordinates), 2)]
        result.append((layer, _nm_points(points)))
    return result


def _gerber_regions(text):
    """Decode 4.6-mm RS-274X contours without sharing exporter internals."""
    assert "%FSLAX46Y46*%" in text and "%MOMM*%" in text
    result = []
    for region in text.split("G36*\n")[1:]:
        commands = region.split("G37*", 1)[0]
        points = []
        for x, y, op in re.findall(r"X(-?\d+)Y(-?\d+)D(0[12])\*", commands):
            assert op == ("02" if not points else "01")
            # 1 Gerber DBU = 1e-6 mm = 1 nm.
            points.append((int(x), int(y)))
        assert points[-1] == points[0]
        result.append(tuple(points[:-1]))
    return result


def test_canonical_scene_reload_preserves_revision_and_all_fields(design):
    text = exports.scene_json(design)
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"), allow_nan=False)
    loaded = FilterPhysicalDesign.from_dict(json.loads(text))
    assert loaded == design
    assert loaded.revision == design.revision
    assert exports.scene_json(loaded) == text


def test_dxf_declares_supported_version_layers_and_exact_vertices(design):
    text = exports.dxf(design)
    assert "AC1015" in text and "AC1009" not in text
    assert design.revision in text
    read = _dxf_polygons(text)
    assert read == [("BOARD_OUTLINE", _nm_points(design.board_outline))]+[("TOP_COPPER", _nm_points(p.points)) for p in design.conductors]
    text.encode("ascii")


def test_gerber_regions_reproduce_every_vertex_and_outline(design):
    result = exports.gerber_copper(design)
    assert set(result) == {"top_copper.gbr", "board_outline.gbr"}
    assert _gerber_regions(result["top_copper.gbr"]) == [_nm_points(p.points) for p in design.conductors]
    outline = result["board_outline.gbr"]
    coordinates = [(int(x), int(y)) for x, y in re.findall(r"X(-?\d+)Y(-?\d+)D0[12]\*", outline)]
    assert tuple(coordinates[:-1]) == _nm_points(design.board_outline)
    assert coordinates[0] == coordinates[-1]
    for text in result.values():
        assert design.revision in text
        assert text.endswith("M02*\n")
        text.encode("ascii")


def test_svg_has_well_formed_escaped_labels_and_full_vertex_precision(design):
    root = ET.fromstring(exports.svg(design))
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert design.revision in root.find("s:metadata", ns).text
    polygons = root.findall("s:polygon", ns)
    assert len(polygons) == len(design.conductors)+1
    for element, expected in zip(polygons, (design.board_outline, *(p.points for p in design.conductors))):
        coordinates = [tuple(float(v) for v in pair.split(",")) for pair in element.attrib["points"].split()]
        assert _nm_points([(x/1000, -y/1000) for x, y in coordinates]) == _nm_points(expected)
    assert "feed<1>" in polygons[2].find("s:title", ns).text
    assert any("Board:" in element.text for element in root.findall("s:text", ns))
    assert {"P1", "P2"} <= {element.text for element in root.findall("s:text", ns)}


def test_touchstone_preserves_full_matrix_order_and_metadata(evaluation):
    text = exports.touchstone_s2p(evaluation)
    assert "# HZ S RI R 50\n" in text
    assert evaluation.design_revision in text
    assert "engine: format_fixture" in text and "fidelity: circuit" in text
    assert "frequency_grid_hz: count=2" in text
    rows = np.array([[float(x) for x in line.split()] for line in text.splitlines() if line and line[0] not in "!#"])
    s = np.asarray(evaluation.s_matrix)
    np.testing.assert_array_equal(rows[:, 0], evaluation.frequencies_hz)
    np.testing.assert_array_equal(rows[:, 1:], s[:, (0, 1, 0, 1), (0, 0, 1, 1)].reshape(2, 8))


def test_touchstone_read_by_installed_scikit_rf(evaluation):
    # skrf 2.0.1 expects numpy.typing to have been imported under NumPy 1.26.
    import numpy.typing  # noqa: F401
    skrf = pytest.importorskip("skrf")
    stream = io.StringIO(exports.touchstone_s2p(evaluation))
    stream.name = "export.s2p"
    network = skrf.Network(stream)
    packed = np.asarray(evaluation.s_matrix)
    np.testing.assert_array_equal(network.f, evaluation.frequencies_hz)
    np.testing.assert_allclose(network.s, packed[..., 0]+1j*packed[..., 1], rtol=0, atol=1e-15)


def test_touchstone_retains_non_50_ohm_reference(evaluation):
    text = exports.touchstone_s2p(replace(evaluation, reference_impedance_ohm=75.))
    assert "# HZ S RI R 75\n" in text


def test_touchstone_preserves_unqualified_status_and_idealization_warning(evaluation):
    text = exports.touchstone_s2p(replace(evaluation, status="unqualified",
                                         warnings=("idealised: no conductor loss",)))
    assert "status: unqualified" in text
    assert "! warning: idealised: no conductor loss" in text


@pytest.mark.parametrize("updates", [
    {"status": "failed"}, {"design_revision": ""}, {"reference_impedance_ohm": 0},
    {"frequencies_hz": ()}, {"frequencies_hz": (1e9, 1e9)},
    {"frequencies_hz": (1e9, float("nan"))}, {"frequencies_hz": (-1., 1.)},
    {"frequencies_hz": (1e9+1j, 2e9)}, {"frequencies_hz": (False, True)},
    {"s_matrix": ()}, {"s_matrix": ((((1., 0.),),),)},
    {"s_matrix": ((((float("nan"), 0.), (1., 0.)), ((1., 0.), (0., 0.))),)*2},
])
def test_touchstone_rejects_incomplete_or_nonfinite_data(evaluation, updates):
    with pytest.raises(ContractError):
        exports.touchstone_s2p(replace(evaluation, **updates))


def test_excellon_empty_is_valid_terminated_and_revision_bound(design):
    text = exports.excellon_drill(design)
    assert text.startswith("M48\n") and text.endswith("M30\n")
    assert "METRIC,TZ\n%\nG90\nM71\n" in text
    assert design.revision in text
    assert not re.search(r"^T\d|^X", text, flags=re.MULTILINE)


def test_excellon_tools_and_coordinates_preserve_drills(design):
    vias = ({"id": "v1", "xy_m": (.004000001, .002), "drill_m": .0002, "pad_m": .0004, "net": "ground"},
            {"id": "v2", "xy_m": (.007, .009000001), "drill_m": .0003, "pad_m": .0005, "net": "ground"})
    text = exports.excellon_drill(replace(design, vias=vias).finalize())
    assert "T01C0.200000" in text and "T02C0.300000" in text
    coordinates = [(float(x)/1000, float(y)/1000) for x, y in re.findall(r"^X([-.\d]+)Y([-.\d]+)$", text, flags=re.MULTILINE)]
    assert _nm_points(coordinates) == _nm_points([via["xy_m"] for via in vias])


def test_harp_bundle_is_explicitly_inputs_and_settings_are_revision_bound(design):
    settings = {"frequencies_hz": [5.7e9, 5.8e9], "requested_cell_m": .0001}
    bundle = exports.harp_bundle(design, settings)
    assert set(bundle) == {"scene.json", "settings.json", "README.txt"}
    assert "input bundle, not a result" in bundle["README.txt"]
    envelope = json.loads(bundle["settings.json"])
    assert envelope["design_revision"] == design.revision
    assert envelope["settings"] == settings
    assert FilterPhysicalDesign.from_dict(json.loads(bundle["scene.json"])) == design
    assert all(design.revision in text for text in bundle.values())


@pytest.mark.parametrize("settings", [[], {"cell_m": float("nan")}, {"value": object()}])
def test_harp_bundle_rejects_non_json_settings(design, settings):
    with pytest.raises(ContractError):
        exports.harp_bundle(design, settings)


@pytest.mark.parametrize("writer", [exports.scene_json, exports.svg, exports.dxf,
                                  exports.gerber_copper, exports.excellon_drill])
def test_unfinalized_scene_rejected(design, writer):
    with pytest.raises(ContractError, match="finalized"):
        writer(replace(design, revision=""))


@pytest.mark.parametrize("writer", [exports.scene_json, exports.svg, exports.dxf,
                                  exports.gerber_copper, exports.excellon_drill])
def test_changed_scene_without_new_revision_rejected(design, writer):
    with pytest.raises(ContractError, match="revision"):
        writer(replace(design, copper_thickness_m=.00004))


def test_gerber_coordinate_overflow_rejected(design):
    huge = replace(design, conductors=(Polygon("huge", "signal", ((11., 0.), (11.1, 0.), (11., .01))),)).finalize()
    with pytest.raises(ContractError, match="4.6"):
        exports.gerber_copper(huge)


@pytest.mark.parametrize("topology", ["stepped_impedance_lowpass", "parallel_coupled_bandpass", "hairpin_bandpass", "stub_bandstop"])
def test_generated_topologies_roundtrip_all_copper_exports(topology):
    from simulation.filterlib.designer.layout import generate
    from simulation.filterlib.designer.synthesis import synthesize
    substrate = Substrate("ro4350b", 3.66, .0037, .000762, .000035, 5.8e7,
                          source="library:ro4350b")
    if topology == "stepped_impedance_lowpass":
        requirement = FilterRequirement("lowpass", passband_high_hz=2.45e9, substrate=substrate)
        prototype = "butterworth"
    else:
        center, bandwidth = (2.4e9, 1.2e9) if topology == "stub_bandstop" else (5.8e9, 200e6)
        lo = (math.sqrt(bandwidth**2+4*center**2)-bandwidth)/2
        requirement = FilterRequirement("bandstop" if topology == "stub_bandstop" else "bandpass",
                                        lo, lo+bandwidth, ripple_db=.5, substrate=substrate)
        prototype = "butterworth" if topology == "stub_bandstop" else "chebyshev"
    design = generate(requirement, synthesize(requirement, topology, prototype, 3))
    loaded = FilterPhysicalDesign.from_dict(json.loads(exports.scene_json(design)))
    assert loaded.revision == design.revision
    assert loaded.conductors == design.conductors
    assert _gerber_regions(exports.gerber_copper(loaded)["top_copper.gbr"]) == [_nm_points(p.points) for p in design.conductors]
    copper = [points for layer, points in _dxf_polygons(exports.dxf(loaded)) if layer == "TOP_COPPER"]
    assert copper == [_nm_points(p.points) for p in design.conductors]


@pytest.fixture(scope="module", params=["generate", "convert", "edited"])
def square_hairpin(request):
    from simulation.filterlib.designer.layout import generate, regenerate
    from simulation.filterlib.designer.synthesis import synthesize

    center, bandwidth = 5.8e9, 200e6
    low = (math.sqrt(bandwidth**2+4*center**2)-bandwidth)/2
    requirement = FilterRequirement("bandpass", low, low+bandwidth, ripple_db=.5,
                                    substrate=Substrate("ro4350b", 3.66, .0037, .000762))
    synthesis = synthesize(requirement, "hairpin_bandpass", "chebyshev", 3)
    if request.param == "convert":
        return regenerate(generate(requirement, synthesis), {"corner_style": "square"})
    design = generate(requirement, synthesis, corner_style="square")
    if request.param == "edited":
        design = regenerate(design, {"l_res_2_m": 1.01*design.parameters["l_res_2_m"]})
    return design


def test_square_hairpin_scene_and_regeneration_preserve_options(square_hairpin):
    from simulation.filterlib.designer.layout import is_axis_aligned, regenerate

    design = square_hairpin
    loaded = FilterPhysicalDesign.from_dict(json.loads(exports.scene_json(design)))
    metadata = json.loads(next(a[len("layout_meta:"):] for a in loaded.annotations if a.startswith("layout_meta:")))
    assert metadata["options"]["corner_style"] == "square"
    assert metadata["options"]["orientation"] == "uniform"
    assert all(isinstance(value, (float, int)) for value in loaded.parameters.values())
    assert loaded == design and loaded.revision == design.revision
    assert regenerate(loaded, {}) == loaded
    assert is_axis_aligned(loaded)


def test_square_hairpin_manufacturing_exports_preserve_every_rectangle(square_hairpin):
    design = square_hairpin
    resonators = [polygon for polygon in design.conductors if polygon.role.startswith("resonator_")]
    assert len(resonators) == 9 and all(len(polygon.points) == 4 for polygon in resonators)
    expected = [_nm_points(polygon.points) for polygon in design.conductors]
    assert _gerber_regions(exports.gerber_copper(design)["top_copper.gbr"]) == expected
    copper = [points for layer, points in _dxf_polygons(exports.dxf(design)) if layer == "TOP_COPPER"]
    assert copper == expected
    root = ET.fromstring(exports.svg(design))
    polygons = root.findall("{http://www.w3.org/2000/svg}polygon")
    assert len(polygons) == len(design.conductors)+1
    assert design.revision in exports.svg(design)


def test_square_hairpin_harp_input_bundle_preserves_style_and_revision(square_hairpin):
    design = square_hairpin
    bundle = exports.harp_bundle(design, {"frequencies_hz": [5.7e9, 5.8e9, 5.9e9]})
    assert FilterPhysicalDesign.from_dict(json.loads(bundle["scene.json"])) == design
    assert json.loads(bundle["settings.json"])["design_revision"] == design.revision
    assert "input bundle, not a result" in bundle["README.txt"]
