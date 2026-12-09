"""No-launch v242 mode-count boundary in static and generated adapter routes."""
from copy import deepcopy
from pathlib import Path
import tempfile

import pytest

from simulation.adapters import hfss_adapter
from simulation.adapters.hfss_construction import data_protocol


@pytest.fixture(scope="module")
def generated():
    root = Path(__file__).parents[2] / "tmp"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-floquet-limit-", dir=root) as folder:
        path = Path(folder) / "generated.py"
        script = hfss_adapter.render_hfss_pyaedt_script()
        path.write_text(script, encoding="utf-8")
        namespace = {"__name__": "hfss_floquet_limit_no_launch", "__file__": str(path)}
        exec(compile(script, str(path), "exec"), namespace)
        yield namespace


def cube():
    scene = {"units": {"length": "mm"},
             "frames": [{"id": "world", "parent": None,
                         "transform": {"translation": [0., 0., 0.], "rotation": {"kind": "euler_xyz", "value": [0., 0., 0.]},
                                       "scale": [1., 1., 1.]}}],
             "nodes": [{"id": "cube", "kind": "object", "frame": "world",
                        "geometry": {"kind": "box", "parameters": {"size": [10., 10., 10.]}}}],
             "boundaries": [{"kind": "periodic", "target": "domain", "properties": {"axes": ["x", "y"]}}]}
    source = {"kind": "floquet_port", "waveform": {"location": "top", "modes": 2, "offset": 1.}}
    return scene, source


def both(generated, scene, source):
    frames = {frame["id"]: frame for frame in scene.get("frames", [])}
    return (hfss_adapter._is_lowerable_floquet_excitation(source, scene),
            generated["is_lowerable_floquet_excitation"](source, scene, frames, scene["units"]["length"]))


@pytest.mark.parametrize("modes", [1, 2, 99, 100])
def test_native_legal_count_boundaries_agree_in_both_adapter_routes(generated, modes):
    scene, source = cube()
    source["waveform"]["modes"] = modes
    original = deepcopy(source)
    assert both(generated, scene, source) == (True, True)
    assert source == original


@pytest.mark.parametrize("modes", [-1, 0, 101, 114, 182, 374, 650, True, False, None,
                                  1., 100., 101., "100", [], {}, float("nan"), float("inf")])
def test_over_limit_and_invalid_count_types_refuse_without_native_calls(generated, modes):
    scene, source = cube()
    source["waveform"]["modes"] = modes
    assert both(generated, scene, source) == (False, False)
    assert source["waveform"]["modes"] is modes


def test_default_two_modes_and_both_cube_port_sides_remain_lowerable(generated):
    scene, source = cube()
    for side in ("top", "bottom"):
        source["waveform"]["location"] = side
        assert both(generated, scene, source) == (True, True)
        source["waveform"].pop("modes", None)
        assert both(generated, scene, source) == (True, True)


def test_existing_patch_antenna_two_mode_fixture_still_passes_count_gate(generated):
    path = Path(__file__).parents[2] / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
    scene = data_protocol.loads(path.read_bytes())
    sources = [source for source in scene["excitations"] if source["kind"] == "floquet_port"]
    assert sources
    for source in sources:
        source["waveform"]["modes"] = 2
        assert both(generated, scene, source) == (True, True)


def test_legal_mode_count_does_not_bypass_periodicity_or_target_contract(generated):
    scene, source = cube()
    source["waveform"]["modes"] = 100
    source["target_node"] = "cube"
    assert both(generated, scene, source) == (False, False)
    source.pop("target_node")
    scene["boundaries"] = []
    assert both(generated, scene, source) == (False, False)
