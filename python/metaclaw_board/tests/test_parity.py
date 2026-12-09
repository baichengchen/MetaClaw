"""Exact kit/library parity. JSON floats are compared without any tolerance."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

np = pytest.importorskip("numpy", reason="Board parity requires numpy")
pytest.importorskip("shapely", reason="Board parity requires shapely; managed locks are deferred to WP9")
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from metaclaw_board.board import Board
from metaclaw_board.board_json import board_json
from metaclaw_board import harp_input, region
from metaclaw_board.solvers import harp
from .support import settings, capabilities

KIT = Path("D:/GitHub/metaclaw-board-kit")
FIXTURES = Path(__file__).parent / "fixtures"


def _selected_module(name, path, names, namespace):
    """Load original pure nodes only, excluding the kit's launcher and config imports."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    nodes = []
    for node in tree.body:
        identifiers = {node.name} if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else set()
        if isinstance(node, ast.Assign):
            identifiers = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if identifiers & names:
            nodes.append(node)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update(namespace)
    sys.modules[name] = module
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def kit_reference():
    if not (KIT / "metaclaw_board" / "__init__.py").is_file():
        pytest.skip("Optional parity reference D:/GitHub/metaclaw-board-kit is absent")
    name = "_board_kit_parity_reference"
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(
            name, KIT / "metaclaw_board" / "__init__.py",
            submodule_search_locations=[str(KIT / "metaclaw_board")])
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
        board = importlib.import_module(name + ".board")
        geom = importlib.import_module(name + ".geom")
        cutouts = importlib.import_module(name + ".region")
        preparation = importlib.import_module(name + ".solvers.harp")
        cost = _selected_module(name + ".cost", KIT / "tools" / "harp_cost.py",
                                {"device_ordinal", "limits", "_number", "_integer",
                                 "MAX_AXIS_CELLS", "MAX_WALL_S", "MAX_TIME_STEPS", "MAX_SCENE_TARGETS"},
                                {"math": math})
        mapper = _selected_module(
            name + ".mapping", KIT / "tools" / "harp_bridge.py",
            {"BridgeError", "require", "finite", "geometry", "polygon_points",
             "frequency_plan", "rings", "native_settings", "map_job",
             "MAX_NATIVE_FREQUENCIES", "KIT_SETTINGS", "mesh_target"},
            {"np": np, "math": math, "LineString": LineString, "Polygon": Polygon,
             "box": box, "unary_union": unary_union, "device_ordinal": cost.device_ordinal,
             **({"limits": cost.limits} if hasattr(cost, "limits") else {})})
        viewer_path = KIT / "metaclaw_board" / "viewer" / "server.py"
        app = next(node for node in ast.parse(viewer_path.read_text(encoding="utf-8")).body
                   if isinstance(node, ast.ClassDef) and node.name == "App")
        method = next(node for node in app.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_board_json")
        namespace = {"geom": geom, "box": box}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(viewer_path), "exec"), namespace)
        yield SimpleNamespace(Board=board.Board, region=cutouts, harp=preparation,
                              mapper=mapper, board_json=namespace["_board_json"])
    finally:
        sys.dont_write_bytecode = previous
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]


def _json(value):
    # Tuple/list normalization and JSON float round-trip only: no numerical tolerance.
    return json.loads(json.dumps(value, allow_nan=False))


@pytest.mark.parametrize("fixture", ["fx_line", "fx_stub"])
def test_exact_board_region_and_request_parity(kit_reference, fixture, tmp_path):
    path = FIXTURES / (fixture + ".kicad_pcb")
    local_board = Board(path)
    kit_board = kit_reference.Board(path)
    cfg = {"viewer": {"f_min": 1e8, "f_max": 2e10, "n_points": 201}, "harp": {"command": ""}}
    holder = SimpleNamespace(board=kit_board, cfg=cfg, _board=None,
                             ref=kit_reference.region.guess_reference(kit_board))
    assert _json(board_json(local_board, cfg)) == _json(kit_reference.board_json(holder))
    local_region = region.extract(local_board, "RF")
    kit_region = kit_reference.region.extract(kit_board, "RF")
    assert local_region.hash == kit_region.hash
    requests = []
    # The independently evolving kit now has a 41-point default. Compare the
    # same explicitly requested 32-point band, not different default policies.
    common_settings = settings()
    common_settings.pop("solve_band_hz")
    for label, board, cutout, preparation, mapper in (
        ("local", local_board, local_region, harp, harp_input),
        ("kit", kit_board, kit_region, kit_reference.harp, kit_reference.mapper),
    ):
        folder = preparation.prepare(board, cutout, np.linspace(1e8, 2e10, 32),
                                     tmp_path / label, capabilities(), common_settings)
        read = lambda filename: json.loads((folder / filename).read_text(encoding="utf-8"))
        requests.append(mapper.map_job(read("job.json"), read("layers_ortho.json"),
                                       read("ports.json"), common_settings))
    assert _json(requests[0]) == _json(requests[1])
