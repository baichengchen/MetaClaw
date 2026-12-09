"""HFSS full-wave validation for filterlib geometry YAML (metaclaw.filter-geometry/1.0).

Consumes the pinned geometry YAML schema (see the filterlib interface contract),
builds the planar filter in HFSS via PyAEDT (``ansys.aedt.core``), solves a
driven-modal interpolating sweep, exports a Touchstone .s2p file, parses it
back with :mod:`touchstone_utils`, and returns the S-parameter curves.

Model construction (all conductors as 2D PerfE sheets; metal thickness ignored):
  * substrate box  : z in [0, h_mm], footprint = board (origin lower-left corner)
  * ground plane   : PerfE sheet on the full bottom face (z = 0)
  * top shapes     : covered polylines at z = h_mm, PerfE
  * lumped ports   : vertical rectangle on the board edge from the trace plane
                     (z = h_mm) down to ground (z = 0), integration line vertical
  * airbox         : overhangs the board on all sides so the edge ports are
                     interior lumped ports (a flush PEC outer wall would short
                     trace to ground — observed live); radiation boundary on
                     all faces, with at least lambda/8 (at fstart) of air
                     above the board

CLI (env metaclawsim)::

    conda run --no-capture-output -n metaclawsim python \
        python/simulation/filterlib/hfss_validate.py \
        --geometry <path.yaml> --fstart 1.8e9 --fstop 3.2e9 --out <path.s2p>

The desktop is ALWAYS released in a ``finally`` block. Geometry validation and
all port/airbox arithmetic are pure functions, unit-testable without AEDT.
"""

from __future__ import annotations

import argparse
from metaclaw_core.yaml_io import read_yaml, dumps, YamlError
import math
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from touchstone_utils import parse_touchstone  # noqa: E402

REPO_ROOT = SIM_ROOT.parents[1]
DEFAULT_PROJECT_ROOT = REPO_ROOT / "output" / "filter_demo" / "hfss"

GEOMETRY_SCHEMA = "metaclaw.filter-geometry/1.0"
VALID_EDGES = ("west", "east", "north", "south")
C0_MM_PER_S = 299792458000.0  # speed of light in mm/s
EDGE_TOL_MM = 1e-4
STOCK_RO4350B_NAMES = ("rogers ro4350 (tm)", "rogers ro4350b (tm)")


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] [hfss_validate] {message}", flush=True)


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", str(name).strip())
    if not safe or not (safe[0].isalpha() or safe[0] == "_"):
        safe = f"obj_{safe}" if safe else "obj"
    return safe


# ---------------------------------------------------------------------------
# Geometry YAML validation (pure, no AEDT)
# ---------------------------------------------------------------------------

def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _polygon_area(points: List[List[float]]) -> float:
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _edge_line(edge: str, board_w: float, board_l: float):
    """Return (fixed_axis_index, fixed_value, span_axis_index) for a board edge."""
    if edge == "west":
        return 0, 0.0, 1
    if edge == "east":
        return 0, board_w, 1
    if edge == "south":
        return 1, 0.0, 0
    if edge == "north":
        return 1, board_l, 0
    raise ValueError(f"unknown edge {edge!r}")


def _port_touches_shape(port: Dict[str, Any], shapes: List[Dict[str, Any]],
                        board_w: float, board_l: float, tol: float = EDGE_TOL_MM) -> bool:
    """True when some polygon has a segment lying on the port's board edge that
    covers the port center (contract: feed polygon must touch the edge exactly)."""
    fixed_axis, fixed_value, span_axis = _edge_line(port["edge"], board_w, board_l)
    center = [float(port["x_mm"]), float(port["y_mm"])]
    span_center = center[span_axis]
    for shape in shapes:
        pts = shape["points_mm"]
        n = len(pts)
        for i in range(n):
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            if abs(p1[fixed_axis] - fixed_value) > tol or abs(p2[fixed_axis] - fixed_value) > tol:
                continue
            lo = min(p1[span_axis], p2[span_axis]) - tol
            hi = max(p1[span_axis], p2[span_axis]) + tol
            if lo <= span_center <= hi:
                return True
    return False


def validate_geometry_dict(geom: Any) -> Dict[str, Any]:
    """Validate a geometry dict against the pinned schema. Raises ValueError.

    Returns the geometry dict with defaults filled in (substrate tand/name).
    """
    if not isinstance(geom, dict):
        raise ValueError("geometry must be a YAML mapping")
    if geom.get("schema") != GEOMETRY_SCHEMA:
        raise ValueError(f"geometry schema must be {GEOMETRY_SCHEMA!r}, got {geom.get('schema')!r}")
    if geom.get("units") != "mm":
        raise ValueError(f"geometry units must be 'mm', got {geom.get('units')!r}")

    substrate = geom.get("substrate")
    if not isinstance(substrate, dict):
        raise ValueError("geometry.substrate must be an object")
    er = substrate.get("er")
    h_mm = substrate.get("h_mm")
    if not _is_finite_number(er) or not (1.0 < float(er) < 100.0):
        raise ValueError(f"substrate.er must be a number in (1, 100), got {er!r}")
    if not _is_finite_number(h_mm) or float(h_mm) <= 0.0:
        raise ValueError(f"substrate.h_mm must be > 0, got {h_mm!r}")
    tand = substrate.get("tand", 0.0)
    if not _is_finite_number(tand) or float(tand) < 0.0:
        raise ValueError(f"substrate.tand must be >= 0, got {tand!r}")
    substrate.setdefault("tand", float(tand))
    substrate.setdefault("name", "custom_dielectric")

    board = geom.get("board")
    if not isinstance(board, dict):
        raise ValueError("geometry.board must be an object")
    board_w = board.get("w_mm")
    board_l = board.get("l_mm")
    if not _is_finite_number(board_w) or float(board_w) <= 0.0:
        raise ValueError(f"board.w_mm must be > 0, got {board_w!r}")
    if not _is_finite_number(board_l) or float(board_l) <= 0.0:
        raise ValueError(f"board.l_mm must be > 0, got {board_l!r}")
    board_w = float(board_w)
    board_l = float(board_l)

    shapes = geom.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError("geometry.shapes must be a non-empty list")
    seen_ids: set = set()
    for index, shape in enumerate(shapes):
        label = f"shapes[{index}]"
        if not isinstance(shape, dict):
            raise ValueError(f"{label} must be an object")
        sid = shape.get("id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"{label}.id must be a non-empty string")
        if sid in seen_ids:
            raise ValueError(f"duplicate shape id {sid!r}")
        seen_ids.add(sid)
        if shape.get("type") != "polygon":
            raise ValueError(f"{label} ({sid}) type must be 'polygon', got {shape.get('type')!r}")
        if shape.get("layer") != "top":
            raise ValueError(f"{label} ({sid}) layer must be 'top', got {shape.get('layer')!r}")
        points = shape.get("points_mm")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"{label} ({sid}) points_mm must be a list of >= 3 points")
        for pindex, point in enumerate(points):
            if (not isinstance(point, (list, tuple)) or len(point) != 2
                    or not all(_is_finite_number(v) for v in point)):
                raise ValueError(f"{label} ({sid}) points_mm[{pindex}] must be [x, y] finite numbers")
            x, y = float(point[0]), float(point[1])
            if x < -EDGE_TOL_MM or x > board_w + EDGE_TOL_MM or y < -EDGE_TOL_MM or y > board_l + EDGE_TOL_MM:
                raise ValueError(
                    f"{label} ({sid}) point ({x}, {y}) lies outside the board "
                    f"(0..{board_w} x 0..{board_l} mm)"
                )
        if abs(_polygon_area([[float(p[0]), float(p[1])] for p in points])) < 1e-9:
            raise ValueError(f"{label} ({sid}) polygon has (near) zero area")

    ports = geom.get("ports")
    if not isinstance(ports, list) or len(ports) != 2:
        raise ValueError("geometry.ports must be a list of exactly 2 ports for .s2p export")
    seen_port_ids: set = set()
    for index, port in enumerate(ports):
        label = f"ports[{index}]"
        if not isinstance(port, dict):
            raise ValueError(f"{label} must be an object")
        pid = port.get("id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"{label}.id must be a non-empty string")
        if pid in seen_port_ids:
            raise ValueError(f"duplicate port id {pid!r}")
        seen_port_ids.add(pid)
        edge = port.get("edge")
        if edge not in VALID_EDGES:
            raise ValueError(f"{label} ({pid}) edge must be one of {VALID_EDGES}, got {edge!r}")
        width = port.get("width_mm")
        if not _is_finite_number(width) or float(width) <= 0.0:
            raise ValueError(f"{label} ({pid}) width_mm must be > 0, got {width!r}")
        for key in ("x_mm", "y_mm"):
            if not _is_finite_number(port.get(key)):
                raise ValueError(f"{label} ({pid}) {key} must be a finite number")
        x = float(port["x_mm"])
        y = float(port["y_mm"])
        fixed_axis, fixed_value, span_axis = _edge_line(edge, board_w, board_l)
        actual_fixed = (x, y)[fixed_axis]
        if abs(actual_fixed - fixed_value) > EDGE_TOL_MM:
            axis_name = "x_mm" if fixed_axis == 0 else "y_mm"
            raise ValueError(
                f"{label} ({pid}) on edge {edge!r} requires {axis_name} == {fixed_value}, "
                f"got {actual_fixed}"
            )
        span_value = (x, y)[span_axis]
        span_limit = board_l if span_axis == 1 else board_w
        half = float(width) / 2.0
        if span_value - half < -EDGE_TOL_MM or span_value + half > span_limit + EDGE_TOL_MM:
            raise ValueError(f"{label} ({pid}) port strip extends beyond the board edge")
        if not _port_touches_shape(port, shapes, board_w, board_l):
            raise ValueError(
                f"{label} ({pid}) has no shape polygon segment on the {edge!r} board edge "
                "covering the port position (feed line must touch the board edge exactly)"
            )
    return geom


def load_geometry(path: str | Path) -> Dict[str, Any]:
    """Load and validate a geometry YAML file. Raises ValueError on any problem."""
    geometry_path = Path(path)
    if not geometry_path.is_file():
        raise ValueError(f"geometry file not found: {geometry_path}")
    try:
        geom = read_yaml(geometry_path)
    except YamlError as exc:
        raise ValueError(f"geometry file is not valid YAML: {exc}") from exc
    return validate_geometry_dict(geom)


# ---------------------------------------------------------------------------
# Port / airbox arithmetic (pure, no AEDT)
# ---------------------------------------------------------------------------

def port_sheet_spec(port: Dict[str, Any], board: Dict[str, Any], h_mm: float) -> Dict[str, Any]:
    """Compute the lumped-port rectangle for a port entry.

    The sheet is a vertical rectangle on the board edge spanning from ground
    (z=0) up to the trace plane (z=h_mm), width = port width, centered on the
    port position. PyAEDT ``create_rectangle`` takes a PLANE string ("YZ" ->
    normal X, "ZX" -> normal Y, "XY" -> normal Z) and cyclic sizes: normal X
    -> sizes [y_size, z_size]; normal Y -> sizes [z_size, x_size].
    The integration line runs vertically from ground to the trace plane.
    """
    edge = port["edge"]
    x = float(port["x_mm"])
    y = float(port["y_mm"])
    w = float(port["width_mm"])
    h = float(h_mm)
    board_w = float(board["w_mm"])
    board_l = float(board["l_mm"])
    half = w / 2.0
    if edge in ("west", "east"):
        x_fixed = 0.0 if edge == "west" else board_w
        origin = [x_fixed, y - half, 0.0]
        orientation = "YZ"  # plane YZ -> normal along X
        sizes = [w, h]  # [y_size, z_size]
        line_xy = (x_fixed, y)
    else:
        y_fixed = 0.0 if edge == "south" else board_l
        origin = [x - half, y_fixed, 0.0]
        orientation = "ZX"  # plane ZX -> normal along Y
        sizes = [h, w]  # [z_size, x_size]
        line_xy = (x, y_fixed)
    integration_line = [
        [line_xy[0], line_xy[1], 0.0],  # start on ground
        [line_xy[0], line_xy[1], h],    # end on trace plane
    ]
    return {
        "name": f"port_sheet_{_sanitize_name(port['id'])}",
        "port_name": _sanitize_name(port["id"]),
        "orientation": orientation,
        "origin": origin,
        "sizes": sizes,
        "integration_line": integration_line,
    }


def airbox_spec(board: Dict[str, Any], h_mm: float, fstart_hz: float,
                side_margin_mm: Optional[float] = None,
                below_margin_mm: Optional[float] = None) -> Dict[str, Any]:
    """Airbox enclosing the board with overhang on ALL sides (ports internal).

    The overhang matters: an airbox flush with the port edges leaves the
    default-PerfE outer wall touching both the trace end and ground, which
    short-circuits the edge ports (observed live: |S11| ~ 0 dB). With overhang
    the lumped ports are interior sheets and radiation goes on every face.
    Air above the board is at least lambda/8 at fstart (contract requirement).
    """
    if fstart_hz <= 0:
        raise ValueError(f"fstart_hz must be > 0, got {fstart_hz!r}")
    board_w = float(board["w_mm"])
    board_l = float(board["l_mm"])
    h = float(h_mm)
    lambda_mm = C0_MM_PER_S / float(fstart_hz)
    above = max(lambda_mm / 8.0, 5.0)
    side = side_margin_mm if side_margin_mm is not None else max(10.0 * h, 3.0)
    below = below_margin_mm if below_margin_mm is not None else max(4.0 * h, 2.0)
    return {
        "origin": [-side, -side, -below],
        "sizes": [board_w + 2.0 * side, board_l + 2.0 * side, h + above + below],
        "above_mm": above,
        "side_mm": side,
        "below_mm": below,
        "lambda_start_mm": lambda_mm,
    }


# ---------------------------------------------------------------------------
# HFSS build/solve (AEDT imported lazily so unit tests never launch it)
# ---------------------------------------------------------------------------

def _import_pyaedt():
    """Import PyAEDT. Prefer the .NET/COM transport only when pywin32 is
    available (older repo scripts force it); otherwise keep the default gRPC
    transport, which is the launch path verified in the metaclawsim env."""
    try:
        import pythoncom  # noqa: F401  (pywin32; required by the COM transport)
        import pythonnet  # noqa: F401
        from ansys.aedt.core.generic.settings import settings as pyaedt_settings

        pyaedt_settings.use_grpc_api = False
    except Exception:
        pass
    from ansys.aedt.core import Hfss

    return Hfss


def _cleanup_project_artifacts(project_path: Path) -> None:
    """Remove a stale project and its lock/result artifacts (fresh build)."""
    project_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        project_path,
        Path(str(project_path) + ".lock"),
        project_path.with_suffix(".aedt.lock"),
        project_path.with_suffix(".aedtresults"),
        project_path.with_suffix(".aedb"),
        project_path.with_suffix(".pyaedt"),
    ]
    for candidate in candidates:
        try:
            if candidate.is_dir():
                shutil.rmtree(candidate)
            elif candidate.exists():
                candidate.unlink()
        except OSError as exc:
            _log(f"warning: could not remove stale artifact {candidate}: {exc}")


def _material_exists(hfss: Any, name: str) -> bool:
    existing: set = set()
    try:
        existing.update(str(item).lower() for item in hfss.materials.mat_names_aedt)
    except Exception:
        pass
    try:
        existing.update(str(item).lower() for item in hfss.materials.material_keys.keys())
    except Exception:
        pass
    return name.lower() in existing


def _resolve_substrate_material(hfss: Any, substrate: Dict[str, Any]) -> str:
    """Use stock RO4350B when the document names it and the library has it;
    otherwise create a project dielectric from er/tand."""
    name = str(substrate.get("name", "custom_dielectric"))
    normalized = name.replace(" ", "").replace("-", "").lower()
    if normalized in ("ro4350b", "ro4350", "rogersro4350b(tm)", "rogersro4350(tm)"):
        for stock in STOCK_RO4350B_NAMES:
            if _material_exists(hfss, stock):
                _log(f"substrate material: using stock library material {stock!r}")
                return stock
    safe = _sanitize_name(f"{name}_filterlib")
    er = float(substrate["er"])
    tand = float(substrate.get("tand", 0.0))
    if _material_exists(hfss, safe):
        mat = hfss.materials[safe]
    else:
        mat = hfss.materials.add_material(safe)
    mat.permittivity = er
    mat.dielectric_loss_tangent = tand
    _log(f"substrate material: created {safe!r} (er={er}, tand={tand})")
    return safe


def _require(obj: Any, what: str) -> Any:
    if obj in (None, False):
        raise RuntimeError(f"HFSS failed to create {what}")
    return obj


def _build_model(hfss: Any, geom: Dict[str, Any], fstart_hz: float) -> List[str]:
    """Build substrate, ground, top sheets, lumped ports, and airbox.

    Returns the HFSS port names in geometry order.
    """
    substrate = geom["substrate"]
    board = geom["board"]
    h_mm = float(substrate["h_mm"])
    board_w = float(board["w_mm"])
    board_l = float(board["l_mm"])

    try:
        hfss.modeler.model_units = "mm"
    except Exception:
        hfss.modeler.oeditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])

    material = _resolve_substrate_material(hfss, substrate)

    _log(f"building substrate box {board_w} x {board_l} x {h_mm} mm")
    substrate_box = _require(
        hfss.modeler.create_box(
            origin=[0.0, 0.0, 0.0],
            sizes=[board_w, board_l, h_mm],
            name="substrate",
            material=material,
        ),
        "substrate box",
    )
    try:
        substrate_box.transparency = 0.6
    except Exception:
        pass

    _log("building full bottom ground plane (PerfE sheet)")
    _require(
        hfss.modeler.create_rectangle(
            orientation="XY",  # plane XY -> normal along Z
            origin=[0.0, 0.0, 0.0],
            sizes=[board_w, board_l],
            name="ground_plane",
            is_covered=True,
        ),
        "ground plane sheet",
    )
    _require(
        hfss.assign_perfecte_to_sheets("ground_plane", name="PerfE_ground"),
        "PerfE on ground plane",
    )

    sheet_names: List[str] = []
    for shape in geom["shapes"]:
        name = _sanitize_name(shape["id"])
        points = [[float(p[0]), float(p[1]), h_mm] for p in shape["points_mm"]]
        _log(f"building top sheet {name!r} ({len(points)} vertices)")
        poly = _require(
            hfss.modeler.create_polyline(
                points=points,
                close_surface=True,
                cover_surface=True,
                name=name,
            ),
            f"top polygon sheet {name!r}",
        )
        try:
            if not poly.faces:
                raise RuntimeError(f"top polygon {name!r} was not covered (no faces)")
        except AttributeError:
            pass
        sheet_names.append(name)
    _require(
        hfss.assign_perfecte_to_sheets(sheet_names, name="PerfE_top_metal"),
        "PerfE on top metal sheets",
    )

    port_names: List[str] = []
    for port in geom["ports"]:
        spec = port_sheet_spec(port, board, h_mm)
        _log(f"creating lumped port {spec['port_name']!r} on edge {port['edge']!r}")
        sheet = _require(
            hfss.modeler.create_rectangle(
                orientation=spec["orientation"],
                origin=spec["origin"],
                sizes=spec["sizes"],
                name=spec["name"],
                material="vacuum",
                is_covered=True,
            ),
            f"port sheet {spec['name']!r}",
        )
        _require(
            hfss.lumped_port(
                assignment=sheet,
                reference=None,
                create_port_sheet=False,
                integration_line=spec["integration_line"],
                impedance=50,
                name=spec["port_name"],
                renormalize=True,
                deembed=False,
            ),
            f"lumped port {spec['port_name']!r}",
        )
        port_names.append(spec["port_name"])

    air = airbox_spec(board, h_mm, fstart_hz)
    _log(
        "building airbox: sizes "
        f"{air['sizes'][0]:.2f} x {air['sizes'][1]:.2f} x {air['sizes'][2]:.2f} mm "
        f"(air above board {air['above_mm']:.2f} mm >= lambda/8 at fstart)"
    )
    airbox = _require(
        hfss.modeler.create_box(
            origin=air["origin"],
            sizes=air["sizes"],
            name="airbox",
            material="vacuum",
        ),
        "airbox",
    )
    try:
        airbox.transparency = 0.95
    except Exception:
        pass

    # Ports are interior sheets (airbox overhangs the board), so radiation
    # can go on every airbox face.
    _require(
        hfss.assign_radiation_boundary_to_objects("airbox", name="Radiation_Air"),
        "radiation boundary",
    )
    return port_names


def validate_geometry(
    geometry_json_path: str | Path,
    fstart_hz: float,
    fstop_hz: float,
    npts: int = 401,
    out_s2p: Optional[str | Path] = None,
    non_graphical: bool = True,
    version: str = "2024.2",
    project_dir: Optional[str | Path] = None,
    cores: int = 4,
) -> Dict[str, Any]:
    """Build the geometry in HFSS, solve, export .s2p, and parse it back.

    Returns ``{"s2p_path", "f_hz", "s11_db", "s21_db", "project_path"}``.
    Raises ValueError for bad inputs (before AEDT launches) and RuntimeError
    for solver-side failures. The AEDT desktop is always released.
    """
    t0 = time.monotonic()
    if not (fstart_hz > 0 and fstop_hz > fstart_hz):
        raise ValueError(f"need 0 < fstart_hz < fstop_hz, got {fstart_hz!r}, {fstop_hz!r}")
    if int(npts) < 2:
        raise ValueError(f"npts must be >= 2, got {npts!r}")
    npts = int(npts)

    geometry_json_path = Path(geometry_json_path)
    _log(f"loading geometry {geometry_json_path}")
    geom = load_geometry(geometry_json_path)
    name = _sanitize_name(geometry_json_path.stem)

    if project_dir is None:
        project_dir = DEFAULT_PROJECT_ROOT / name
    project_dir = Path(project_dir)
    project_path = project_dir / f"{name}.aedt"
    _cleanup_project_artifacts(project_path)

    if out_s2p is None:
        out_s2p = project_dir / f"{name}.s2p"
    out_s2p = Path(out_s2p)
    out_s2p.parent.mkdir(parents=True, exist_ok=True)

    _log(f"importing PyAEDT and launching AEDT {version} (non_graphical={non_graphical})")
    Hfss = _import_pyaedt()
    hfss = Hfss(
        project=str(project_path),
        design=name,
        solution_type="Modal",
        version=version,
        non_graphical=non_graphical,
        new_desktop=True,
        close_on_exit=False,
    )
    _log(f"AEDT launched ({time.monotonic() - t0:.0f} s elapsed)")
    exported_path: Optional[Path] = None
    try:
        port_names = _build_model(hfss, geom, fstart_hz)

        _log(f"creating driven-modal setup (adaptive at {fstop_hz / 1e9:.4g} GHz)")
        setup = hfss.create_setup("Setup1")
        setup.props["Frequency"] = f"{fstop_hz / 1e9:.6g}GHz"
        setup.props["MaxDeltaS"] = 0.02
        setup.props["MaximumPasses"] = 14
        setup.props["MinimumPasses"] = 2
        setup.props["MinimumConvergedPasses"] = 1
        try:
            setup.update()
        except Exception:
            pass

        _log(f"creating interpolating sweep {fstart_hz / 1e9:.4g}-{fstop_hz / 1e9:.4g} GHz, {npts} pts")
        sweep = hfss.create_linear_count_sweep(
            setup="Setup1",
            unit="GHz",
            start_frequency=fstart_hz / 1e9,
            stop_frequency=fstop_hz / 1e9,
            num_of_freq_points=npts,
            name="Sweep1",
            save_fields=False,
            save_rad_fields=False,
            sweep_type="Interpolating",
        )
        _require(sweep, "interpolating sweep")

        hfss.save_project(str(project_path))
        _log(f"analyzing Setup1 ({time.monotonic() - t0:.0f} s elapsed)...")
        ok = hfss.analyze_setup("Setup1", cores=cores, blocking=True)
        if not ok:
            raise RuntimeError("HFSS analyze_setup('Setup1') returned False")
        _log(f"solve complete ({time.monotonic() - t0:.0f} s elapsed)")

        _log(f"exporting touchstone to {out_s2p}")
        exported = hfss.export_touchstone(
            setup="Setup1",
            sweep="Sweep1",
            output_file=str(out_s2p),
            renormalization=False,
            gamma_impedance_comments=False,
        )
        exported_path = Path(exported) if isinstance(exported, str) else out_s2p
        if not exported or not exported_path.exists():
            raise RuntimeError(f"HFSS touchstone export failed: {out_s2p}")
        hfss.save_project(str(project_path))
        _log(f"touchstone exported: {exported_path} (ports: {port_names})")
    finally:
        _log("releasing AEDT desktop")
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception as exc:
            _log(f"warning: release_desktop raised: {exc}")
        _log(f"desktop released ({time.monotonic() - t0:.0f} s elapsed)")

    parsed = parse_touchstone(str(exported_path))
    if parsed.get("n_ports") != 2 or "S21_mag_db" not in parsed:
        raise RuntimeError(f"exported touchstone is not a 2-port file: {exported_path}")
    result = {
        "s2p_path": str(exported_path),
        "f_hz": list(parsed["freq_hz"]),
        "s11_db": list(parsed["S11_mag_db"]),
        "s21_db": list(parsed["S21_mag_db"]),
        "project_path": str(project_path),
    }
    _log(
        f"done in {time.monotonic() - t0:.0f} s: {len(result['f_hz'])} points, "
        f"S11 in [{min(result['s11_db']):.2f}, {max(result['s11_db']):.2f}] dB, "
        f"S21 in [{min(result['s21_db']):.2f}, {max(result['s21_db']):.2f}] dB"
    )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hfss_validate",
        description="Validate a filterlib geometry YAML in HFSS and export a .s2p file.",
    )
    parser.add_argument("--geometry", required=True, help="Path to geometry YAML (pinned schema).")
    parser.add_argument("--fstart", type=float, required=True, help="Sweep start frequency in Hz.")
    parser.add_argument("--fstop", type=float, required=True, help="Sweep stop frequency in Hz.")
    parser.add_argument("--npts", type=int, default=401, help="Number of sweep points (default 401).")
    parser.add_argument("--out", default=None, help="Output .s2p path (default: next to the project).")
    parser.add_argument("--project-dir", default=None,
                        help="Project directory (default: output/filter_demo/hfss/<name>).")
    parser.add_argument("--version", default="2024.2", help="AEDT version (default 2024.2).")
    parser.add_argument("--cores", type=int, default=4, help="Solver cores (default 4).")
    parser.add_argument("--graphical", action="store_true", help="Launch AEDT with a GUI.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        result = validate_geometry(
            args.geometry,
            fstart_hz=args.fstart,
            fstop_hz=args.fstop,
            npts=args.npts,
            out_s2p=args.out,
            non_graphical=not args.graphical,
            version=args.version,
            project_dir=args.project_dir,
            cores=args.cores,
        )
    except ValueError as exc:
        _log(f"ERROR (input): {exc}")
        return 2
    except Exception as exc:
        _log(f"ERROR (run): {exc}")
        return 1
    summary = {
        "s2p_path": result["s2p_path"],
        "project_path": result["project_path"],
        "n_points": len(result["f_hz"]),
        "f_hz_range": [result["f_hz"][0], result["f_hz"][-1]],
        "s11_db_range": [min(result["s11_db"]), max(result["s11_db"])],
        "s21_db_range": [min(result["s21_db"]), max(result["s21_db"])],
    }
    print(dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
