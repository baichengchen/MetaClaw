"""Parametric HFSS project creation from a typed scene description.

Two outputs come from the same scene:

* :func:`create_from_scene_spec` writes an ASCII ``.aedt`` whose geometry is a
  set of parametric primitives (box, rectangle, cylinder) and whose boundaries
  are assigned to whole objects. It parses back, round-trips and diagnoses with
  no errors. Whether AEDT opens it is not established here: the file carries no
  kernel identity, and :mod:`metaclaw_hfss.diagnose` says so (``NOT_NATIVE_SAVED``).
* :func:`emit_pyaedt_script` writes a PyAEDT script that builds the same model
  through the AEDT kernel. That is the route to a native B-rep project.

The templates give sensible starting dimensions from textbook formulas. They
are starting points, not synthesized or validated designs.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .aedt_doc import AedtDocument, AedtError, Block, format_number, quote
from .diagnose import diagnose_project
from .materials import standard_material

__all__ = [
    "SCENE_SCHEMA", "SceneSpecError", "cavity_filter_scene", "create_cavity_filter_project",
    "create_from_scene_spec", "create_patch_antenna_project", "create_unit_cell_project",
    "emit_pyaedt_script", "patch_antenna_scene", "unit_cell_scene",
]

SCENE_SCHEMA = "metaclaw.hfss-scene/1"
C0_MM_GHZ = 299.792458  # speed of light in mm * GHz
_NAME = re.compile(r"^[A-Za-z_]\w*$")
_SOLUTION_TEXT = {"DrivenModal": "HFSS Modal Network", "DrivenTerminal": "HFSS Terminal Network"}
_BOUND_TEXT = {
    "radiation": "Radiation", "perfect_e": "Perfect E", "perfect_h": "Perfect H",
    "lumped_port": "Lumped Port", "wave_port": "Wave Port",
    "lattice_pair": "Lattice Pair", "floquet_port": "Floquet Port",
}
_PLANES = {"X": "YZ", "Y": "ZX", "Z": "XY"}
_UNITS = ("mm", "um", "cm", "meter", "mil", "in")


class SceneSpecError(AedtError):
    """The scene description is incomplete or inconsistent."""


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise SceneSpecError(message)


def _expr(value: Any, units: str, what: str) -> str:
    """A length expression: numbers get the scene unit, strings are kept as expressions."""
    if isinstance(value, bool) or value is None:
        raise SceneSpecError(f"{what} must be a number or an expression")
    if isinstance(value, (int, float)):
        _need(math.isfinite(value), f"{what} must be finite")
        return f"{format_number(value)}{units}"
    text = str(value).strip()
    _need(bool(text) and not re.search(r"['\"\\\r\n]", text), f"{what}: invalid expression {value!r}")
    return text


def _triple(value: Any, units: str, what: str, n: int = 3) -> list[str]:
    _need(isinstance(value, (list, tuple)) and len(value) == n, f"{what} needs {n} components")
    return [_expr(v, units, f"{what}[{i}]") for i, v in enumerate(value)]


def _point(value: Any, what: str) -> list[float]:
    _need(isinstance(value, (list, tuple)) and len(value) == 3, f"{what} needs three numbers")
    try:
        point = [float(v) for v in value]
    except (TypeError, ValueError):
        raise SceneSpecError(f"{what} needs three numbers") from None
    _need(all(math.isfinite(v) for v in point), f"{what} must be finite")
    return point


def _line(value: Any, what: str) -> list[list[float]]:
    _need(isinstance(value, (list, tuple)) and len(value) == 2, f"{what} needs a start and an end point")
    line = [_point(value[0], what), _point(value[1], what)]
    _need(line[0] != line[1], f"{what} has zero length")
    return line


def normalize_scene(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a scene description and fill defaults. Raises :class:`SceneSpecError`."""
    _need(isinstance(spec, Mapping), "scene must be a mapping")
    _need(spec.get("schema", SCENE_SCHEMA) == SCENE_SCHEMA, f"scene schema must be {SCENE_SCHEMA!r}")
    unknown = set(spec) - {"schema", "design", "solution_type", "units", "variables", "materials",
                           "objects", "boundaries", "setup", "sweep", "notes"}
    _need(not unknown, f"unknown scene keys {sorted(unknown)}")
    design = str(spec.get("design", "HFSSDesign1"))
    _need(bool(_NAME.match(design)), f"invalid design name {design!r}")
    solution = spec.get("solution_type", "DrivenModal")
    _need(solution in _SOLUTION_TEXT, f"solution_type must be one of {sorted(_SOLUTION_TEXT)}; "
          "other solution types need the AEDT engine")
    units = spec.get("units", "mm")
    _need(units in _UNITS, f"units must be one of {_UNITS}")

    variables: dict[str, str] = {}
    for name, value in dict(spec.get("variables") or {}).items():
        _need(bool(_NAME.match(str(name))), f"invalid variable name {name!r}")
        variables[str(name)] = _expr(value, "", f"variable {name}")

    materials: dict[str, dict[str, Any]] = {}
    for entry in spec.get("materials") or []:
        if isinstance(entry, str):
            found = standard_material(entry)
            _need(found is not None, f"material {entry!r} is not a standard material; give its properties")
            materials[entry] = found[1]
        else:
            _need(isinstance(entry, Mapping) and "name" in entry, "a material needs a name")
            materials[str(entry["name"])] = {k: v for k, v in entry.items() if k != "name"}

    objects, names = [], set()
    for raw in spec.get("objects") or []:
        _need(isinstance(raw, Mapping), "an object must be a mapping")
        name, kind = str(raw.get("name", "")), raw.get("type")
        _need(bool(_NAME.match(name)) and name not in names, f"object name {name!r} is invalid or repeated")
        names.add(name)
        item: dict[str, Any] = {"name": name, "type": kind, "model": bool(raw.get("model", True)),
                                "text_only": bool(raw.get("text_only", False))}
        if kind == "box":
            item["position"] = _triple(raw.get("position"), units, f"{name}.position")
            item["size"] = _triple(raw.get("size"), units, f"{name}.size")
        elif kind == "rectangle":
            item["axis"] = raw.get("axis", "Z")
            item["position"] = _triple(raw.get("position"), units, f"{name}.position")
            item["size"] = _triple(raw.get("size"), units, f"{name}.size", 2)
        elif kind == "cylinder":
            item["axis"] = raw.get("axis", "Z")
            item["position"] = _triple(raw.get("center", raw.get("position")), units, f"{name}.center")
            item["radius"] = _expr(raw.get("radius"), units, f"{name}.radius")
            item["height"] = _expr(raw.get("height"), units, f"{name}.height")
        else:
            raise SceneSpecError(
                f"object {name!r}: type {kind!r} is not a text primitive (box, rectangle, cylinder); "
                "imported or boolean geometry needs the AEDT engine"
            )
        _need(item.get("axis", "Z") in _PLANES, f"object {name!r}: axis must be X, Y or Z")
        material = raw.get("material", "vacuum")
        if material not in materials:
            found = standard_material(material)
            _need(found is not None, f"object {name!r}: material {material!r} is not defined in the scene")
            materials[material] = found[1]
        item["material"] = material
        conductor = isinstance(materials[material].get("conductivity"), (int, float)) and materials[material]["conductivity"] > 1e5
        item["solve_inside"] = bool(raw.get("solve_inside", not conductor))
        objects.append(item)
    _need(bool(objects), "scene has no objects")

    boundaries, bound_names = [], set()
    for raw in spec.get("boundaries") or []:
        _need(isinstance(raw, Mapping), "a boundary must be a mapping")
        name, kind = str(raw.get("name", "")), raw.get("type")
        _need(bool(_NAME.match(name)) and name not in bound_names, f"boundary name {name!r} is invalid or repeated")
        _need(kind in _BOUND_TEXT, f"boundary {name!r}: type must be one of {sorted(_BOUND_TEXT)}")
        bound_names.add(name)
        targets = [str(o) for o in raw.get("objects") or []]
        _need(bool(targets) and all(t in names for t in targets), f"boundary {name!r}: objects {targets} must exist")
        item = {"name": name, "type": kind, "objects": targets}
        if kind == "lumped_port":
            item["impedance_ohm"] = float(raw.get("impedance_ohm", 50))
            _need(math.isfinite(item["impedance_ohm"]) and item["impedance_ohm"] > 0, f"port {name!r}: bad impedance")
            item["integration_line"] = _line(raw.get("integration_line"), f"port {name!r} integration_line")
        elif kind == "wave_port":
            item["modes"] = int(raw.get("modes", 1))
            _need(1 <= item["modes"] <= 64, f"port {name!r}: modes out of range")
            if raw.get("integration_line") is not None:
                item["integration_line"] = _line(raw["integration_line"], f"port {name!r} integration_line")
        elif kind == "lattice_pair":
            _need(len(targets) == 2, f"lattice pair {name!r} needs a primary and a secondary sheet")
            item["u_vector"] = _line(raw.get("u_vector"), f"lattice pair {name!r} u_vector")
            item["reverse_v"] = bool(raw.get("reverse_v", False))
            item["region"] = raw.get("region")
        elif kind == "floquet_port":
            _need(len(targets) == 1, f"Floquet port {name!r} needs one sheet")
            item["modes"] = int(raw.get("modes", 2))
            _need(1 <= item["modes"] <= 64, f"port {name!r}: modes out of range")
            item["lattice_a"] = _line(raw.get("lattice_a"), f"Floquet port {name!r} lattice_a")
            item["lattice_b"] = _line(raw.get("lattice_b"), f"Floquet port {name!r} lattice_b")
            item["region"] = raw.get("region")
            item["region_face"] = raw.get("region_face", "top")
        if item.get("region") is not None:
            _need(item["region"] in names, f"boundary {name!r}: region {item['region']!r} must exist")
        boundaries.append(item)

    setup = dict(spec.get("setup") or {})
    _need("freq_ghz" in setup, "setup.freq_ghz is required")
    setup = {"name": str(setup.get("name", "Setup1")), "freq_ghz": float(setup["freq_ghz"]),
             "max_passes": int(setup.get("max_passes", 10)), "max_delta_s": float(setup.get("max_delta_s", 0.02))}
    sweep = spec.get("sweep")
    if sweep is not None:
        sweep = {"name": str(sweep.get("name", "Sweep1")), "start_ghz": float(sweep["start_ghz"]),
                 "stop_ghz": float(sweep["stop_ghz"]), "count": int(sweep.get("count", 201)),
                 "type": sweep.get("type", "Interpolating")}
    return {"schema": SCENE_SCHEMA, "design": design, "solution_type": solution, "units": units,
            "variables": variables, "materials": materials, "objects": objects, "boundaries": boundaries,
            "setup": setup, "sweep": sweep, "notes": str(spec.get("notes", ""))}


# --------------------------------------------------------------------------- text project

def _part_items(obj: dict[str, Any], op_id: int) -> tuple[str, list[Any]]:
    kind = obj["type"]
    if kind == "box":
        (x, y, z), (dx, dy, dz) = obj["position"], obj["size"]
        label, params = "Box", [f"XPosition={quote(x)}", f"YPosition={quote(y)}", f"ZPosition={quote(z)}",
                                f"XSize={quote(dx)}", f"YSize={quote(dy)}", f"ZSize={quote(dz)}"]
    elif kind == "rectangle":
        (x, y, z), (w, h) = obj["position"], obj["size"]
        label, params = "Rectangle", ["IsCovered=true", f"XStart={quote(x)}", f"YStart={quote(y)}",
                                      f"ZStart={quote(z)}", f"Width={quote(w)}", f"Height={quote(h)}",
                                      f"WhichAxis={quote(obj['axis'])}"]
    else:
        x, y, z = obj["position"]
        label, params = "Cylinder", [f"XCenter={quote(x)}", f"YCenter={quote(y)}", f"ZCenter={quote(z)}",
                                     f"Radius={quote(obj['radius'])}", f"Height={quote(obj['height'])}",
                                     f"WhichAxis={quote(obj['axis'])}", "NumSides='0'"]
    attributes = [
        f"Name={quote(obj['name'])}", f"Flags={quote('' if obj['model'] else 'NonModel#')}",
        "Color='(132 132 193)'", "Transparency=0.4", "PartCoordinateSystem=1", "UDMId=-1", "GroupId=-1",
        "MaterialValue=" + quote('"' + obj["material"] + '"'), "SurfaceMaterialValue='\"\"'",
        f"SolveInside={'true' if obj['solve_inside'] else 'false'}", "ShellElement=false",
        "ShellElementThickness='0mm'", "IsMaterialEditable=true", "UseMaterialAppearance=false",
        "IsLightweight=false",
    ]
    operation = [f"OperationType={quote(label)}", f"ID={op_id}", "ReferenceCoordSystemID=1",
                 (f"{label}Parameters", ["KernelVersion=24"] + params),
                 f"ParentPartID={op_id + 1}", "ReferenceUDMID=-1", "IsSuppressed=false"]
    return "GeometryPart", [("Attributes", attributes), ("Operations", [("Operation", operation)])]


def _position(point: Sequence[float]) -> tuple[str, list[Any]]:
    return "GeometryPosition", [
        "IsAttachedToEntity=false", "EntityID=-1", "FacetedBodyTriangleIndex=-1", "TriangleVertexIndex=-1",
        "hasXYZ=true", "PositionType='AbsolutePosition'", "UParam=0", "VParam=0",
        f"XPosition={quote(format_number(point[0]))}", f"YPosition={quote(format_number(point[1]))}",
        f"ZPosition={quote(format_number(point[2]))}",
    ]


def _modes(count: int, line: Sequence[Sequence[float]] | None, char_imp: str, block: str = "Modes") -> tuple[str, list[Any]]:
    modes = []
    for number in range(1, count + 1):
        items: list[Any] = [f"ModeNum={number}", f"UseIntLine={'true' if line and number == 1 else 'false'}"]
        if line and number == 1:
            items.append(("IntLine", [_position(line[0]), _position(line[1])]))
        items += ["AlignmentGroup=0", f"CharImp={quote(char_imp)}"]
        modes.append((f"Mode{number}", items))
    return block, modes


def _boundary_items(bound: dict[str, Any], bound_id: int, ids: dict[str, int]) -> tuple[str, list[Any]]:
    kind = bound["type"]
    targets = ", ".join(str(ids[o]) for o in bound["objects"])
    items: list[Any] = [f"ID={bound_id}", f"BoundType={quote(_BOUND_TEXT[kind])}", "IsComponent=false",
                        f"Objects({targets})"]
    if kind == "radiation":
        items += ["ParentBndID=-1", "UseAdaptiveIE=false", "IsFssReference=false", "IsForPML=false"]
    elif kind == "perfect_e":
        items += ["ParentBndID=-1", "InfGroundPlane=false"]
    elif kind == "perfect_h":
        items += ["ParentBndID=-1"]
    elif kind == "lumped_port":
        impedance = f"{format_number(bound['impedance_ohm'])}ohm"
        items += ["LumpedPortType='Modal'", "DoDeembed=false", "ParentBndID=-1"]
        name, modes = _modes(1, bound["integration_line"], "Zpi")
        modes[0][1].append(f"RenormImp={quote(impedance)}")
        items += [(name, modes), "LumpedPortSheetID=-1", f"Impedance={quote(impedance)}"]
    elif kind == "wave_port":
        items += ["WavePortType='Modal'", f"NumModes={bound['modes']}", "PECCapPartID=-1",
                  "UseLineModeAlignment=false", "DoDeembed=false", "DeembedDist='0mm'", "ParentBndID=-1",
                  _modes(bound["modes"], bound.get("integration_line"), "Zpi")]
    elif kind == "lattice_pair":
        u = bound["u_vector"]
        items += ["ParentBndID=-1", ("CoordSysVector", [_position(u[0]), _position(u[1])]),
                  f"ReverseV={'true' if bound['reverse_v'] else 'false'}", "PhaseDelay='UseScanAngle'",
                  "Phi='0deg'", "Theta='0deg'", "Phase='0deg'"]
    elif kind == "floquet_port":
        a, b = bound["lattice_a"], bound["lattice_b"]
        items += [f"NumModes={bound['modes']}", "DoDeembed=false", "DeembedDist='0mm'", "ParentBndID=-1",
                  _modes(bound["modes"], None, "Zpi"), "PhaseDelay='UseScanAngle'", "Phi='0deg'", "Theta='0deg'",
                  "APhaseDelay='0deg'", "BPhaseDelay='0deg'",
                  ("LatticeAVector", [_position(a[0]), _position(a[1])]),
                  ("LatticeBVector", [_position(b[0]), _position(b[1])])]
    return bound["name"], items


def create_from_scene_spec(spec: Mapping[str, Any], path: str | os.PathLike | None = None, *,
                           aedt_version: tuple[int, int] = (2025, 2), created: str = "",
                           overwrite: bool = False, strict: bool = True) -> AedtDocument:
    """Build a text ``.aedt`` from a scene. With ``strict`` the result must diagnose with no errors.

    ``created`` sets the project's ``Created`` stamp; it is left empty by default so
    that equal scenes give identical files. When ``path`` is given the file is saved.
    """
    scene = normalize_scene(spec)
    ids = {obj["name"]: 10 * index + 6 for index, obj in enumerate(scene["objects"])}
    variables = scene["variables"]
    order = ", ".join(quote(n) for n in variables)
    materials = []
    for name, properties in scene["materials"].items():
        items: list[Any] = ["CoordinateSystemType='Cartesian'", "BulkOrSurfaceType=1",
                            ("PhysicsTypes", ["set('Electromagnetic')"])]
        for key, value in properties.items():
            items.append(f"{key}={quote(format_number(value) if isinstance(value, (int, float)) else str(value))}")
        items += ["Library=''", "LibLocation='Project'", "ModSinceLib=true"]
        materials.append((name, items))
    design: list[Any] = [
        "RepRewriteV2=true", f"Name={quote(scene['design'])}", "DesignID=0",
        f"SolutionType={quote(_SOLUTION_TEXT[scene['solution_type']])}",
        ("ModelSetup", [
            ("Properties", [f"VariableProp({quote(n)}, 'UD', '', {quote(v)})" for n, v in variables.items()]),
            f"VariableOrders[{len(variables)}: {order}]" if variables else "VariableOrders[0:]",
            ("GeometryCore", [
                "BlockVersionID=3", "DataVersion=6", "NativeKernel='PARASOLID'", "NativeKernelVersionID=24",
                f"Units={quote(scene['units'])}", "InstanceID=-1",
                ("GeometryOperations", [
                    "BlockVersionID=2",
                    ("CoordinateSystems", []),
                    ("ToplevelParts", [_part_items(o, ids[o["name"]] - 1) for o in scene["objects"]]),
                    ("OperandParts", []),
                ]),
            ]),
        ]),
        ("BoundarySetup", [
            ("GlobalBoundData", ["PortImpedance='1'", "GlobalMaterialEnv='vacuum'"]),
            ("Boundaries", [f"NextUniqueID={len(scene['boundaries'])}", "MoveBackwards=false"]
             + [_boundary_items(b, i, ids) for i, b in enumerate(scene["boundaries"])]),
        ]),
        ("MeshSetup", [("MeshSettings", ["MeshMethod='Auto'"]),
                       ("MeshOperations", ["NextUniqueID=0", "MoveBackwards=false"])]),
        ("AnalysisSetup", [("SolveSetups", ["NextUniqueID=0", "MoveBackwards=false"])]),
    ]
    project = Block.build("AnsoftProject", [
        f"Created={quote(created)}", "Product='ElectronicsDesktop'", "FileOwnedByWorkbench=false",
        ("Desktop", [f"Version({aedt_version[0]}, {aedt_version[1]})", "InfrastructureVersion(1, 0)"]),
        "UsesAdvancedFeatures=false", "NextUniqueID=0", "MoveBackwards=false",
        ("HFSSEnvironment", ["Version(1, 0)"]), ("geometry3deditor", ["Version(1, 0)"]),
        "ReadVersion=12", "VariableOrders[0:]",
        ("Definitions", [("Materials", materials)]),
        ("HFSSModel", design),
    ])
    references = Block.build("AllReferencedFilesForProject")
    doc = AedtDocument.parse(project.to_text() + references.to_text())
    setup = scene["setup"]
    try:
        doc.upsert_setup(scene["design"], setup["name"], setup["freq_ghz"], setup["max_passes"], setup["max_delta_s"])
        if scene["sweep"]:
            sweep = scene["sweep"]
            doc.upsert_sweep(scene["design"], setup["name"], sweep["name"], sweep["start_ghz"], sweep["stop_ghz"],
                             sweep["count"], sweep["type"])
    except AedtError as exc:
        raise SceneSpecError(f"setup or sweep: {exc}") from exc
    if strict:
        errors = diagnose_project(doc).errors
        _need(not errors, "scene does not make a complete project: " + "; ".join(f"{e.code}: {e.message}" for e in errors))
    if path is not None:
        doc.save(path, overwrite=overwrite)
        doc.path = Path(path)
    return doc


# --------------------------------------------------------------------------- PyAEDT script

def emit_pyaedt_script(spec: Mapping[str, Any], project_path: str | os.PathLike, *,
                       aedt_version: str = "2025.2", non_graphical: bool = True) -> str:
    """Return a PyAEDT script that builds the scene through the AEDT kernel and saves it.

    The script is only text: this function starts nothing. Run it under a held
    HFSS lease (see :mod:`metaclaw_hfss.engine`). Objects marked ``text_only`` are
    helper sheets of the text project and are replaced by the faces of their
    ``region`` object.
    """
    scene = normalize_scene(spec)
    header = {"scene": scene, "project": str(Path(project_path)), "version": aedt_version,
              "non_graphical": bool(non_graphical)}
    lines = [
        '"""Generated by metaclaw_hfss.create.emit_pyaedt_script. Builds one HFSS design and saves it."""',
        "import json",
        "",
        "from ansys.aedt.core import Hfss",
        "",
        f"CONFIG = json.loads({json.dumps(json.dumps(header, sort_keys=True))})",
        "SCENE = CONFIG['scene']",
        "PLANES = " + repr(_PLANES),
        "",
        "",
        "def build(hfss):",
        "    hfss.modeler.model_units = SCENE['units']",
        "    for name, value in SCENE['variables'].items():",
        "        hfss[name] = value",
        "    for name, properties in SCENE['materials'].items():",
        "        if not hfss.materials.exists_material(name):",
        "            material = hfss.materials.add_material(name)",
        "            for key, value in properties.items():",
        "                setattr(material, key, value)",
        "    built = {}",
        "    for obj in SCENE['objects']:",
        "        if obj['text_only']:",
        "            continue",
        "        if obj['type'] == 'box':",
        "            part = hfss.modeler.create_box(obj['position'], obj['size'], name=obj['name'], material=obj['material'])",
        "        elif obj['type'] == 'rectangle':",
        "            part = hfss.modeler.create_rectangle(PLANES[obj['axis']], obj['position'], obj['size'], name=obj['name'])",
        "        else:",
        "            part = hfss.modeler.create_cylinder(PLANES[obj['axis']], obj['position'], obj['radius'], obj['height'],",
        "                                                name=obj['name'], material=obj['material'])",
        "        if not part:",
        "            raise RuntimeError('AEDT did not create ' + obj['name'])",
        "        if obj['type'] != 'rectangle':",
        "            part.solve_inside = obj['solve_inside']",
        "        part.model = obj['model']",
        "        built[obj['name']] = part",
        "    paired = set()",
        "    for bound in SCENE['boundaries']:",
        "        kind, name, targets = bound['type'], bound['name'], bound['objects']",
        "        if kind == 'radiation':",
        "            done = hfss.assign_radiation_boundary_to_objects(targets, name=name)",
        "        elif kind == 'perfect_e':",
        "            done = hfss.assign_perfecte_to_sheets(targets, name=name)",
        "        elif kind == 'perfect_h':",
        "            done = hfss.assign_perfecth_to_sheets(targets, name=name)",
        "        elif kind == 'lumped_port':",
        "            done = hfss.lumped_port(targets[0], create_port_sheet=False, integration_line=bound['integration_line'],",
        "                                    impedance=bound['impedance_ohm'], name=name, renormalize=True)",
        "        elif kind == 'wave_port':",
        "            done = hfss.wave_port(targets[0], integration_line=bound.get('integration_line') or 0,",
        "                                  modes=bound['modes'], name=name, renormalize=False)",
        "        elif kind == 'lattice_pair':",
        "            if not bound.get('region'):",
        "                raise RuntimeError(name + ': a kernel build needs the region object of the lattice pair')",
        "            done = True",
        "            if bound['region'] not in paired:",
        "                done = hfss.auto_assign_lattice_pairs(bound['region'])",
        "                paired.add(bound['region'])",
        "        else:",
        "            if not bound.get('region'):",
        "                raise RuntimeError(name + ': a kernel build needs the region object of the Floquet port')",
        "            region = built[bound['region']]",
        "            face = region.top_face_z if bound['region_face'] == 'top' else region.bottom_face_z",
        "            a, b = bound['lattice_a'], bound['lattice_b']",
        "            done = hfss.create_floquet_port(face, lattice_origin=a[0], lattice_a_end=a[1], lattice_b_end=b[1],",
        "                                            modes=bound['modes'], name=name)",
        "        if not done:",
        "            raise RuntimeError('AEDT rejected boundary ' + name)",
        "    setup = SCENE['setup']",
        "    created = hfss.create_setup(setup['name'], Frequency=str(setup['freq_ghz']) + 'GHz',",
        "                                MaximumPasses=setup['max_passes'], MaxDeltaS=setup['max_delta_s'])",
        "    if not created:",
        "        raise RuntimeError('AEDT rejected setup ' + setup['name'])",
        "    sweep = SCENE['sweep']",
        "    if sweep and not hfss.create_linear_count_sweep(setup['name'], 'GHz', sweep['start_ghz'], sweep['stop_ghz'],",
        "                                                    sweep['count'], name=sweep['name'], save_fields=False,",
        "                                                    sweep_type=sweep['type']):",
        "        raise RuntimeError('AEDT rejected sweep ' + sweep['name'])",
        "",
        "",
        "def main():",
        "    hfss = Hfss(project=CONFIG['project'], design=SCENE['design'], solution_type=SCENE['solution_type'],",
        "                version=CONFIG['version'], non_graphical=CONFIG['non_graphical'], new_desktop=True,",
        "                close_on_exit=True)",
        "    try:",
        "        build(hfss)",
        "        if not hfss.save_project():",
        "            raise RuntimeError('AEDT did not save ' + CONFIG['project'])",
        "    finally:",
        "        hfss.release_desktop(close_projects=True, close_desktop=True)",
        "",
        "",
        "if __name__ == '__main__':",
        "    main()",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- templates

def _positive(**values: float) -> None:
    for name, value in values.items():
        _need(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0,
              f"{name} must be a positive number")


def _permittivity(material: str, eps_r: float | None) -> float:
    if eps_r is not None:
        return float(eps_r)
    found = standard_material(material)
    _need(found is not None and "permittivity" in found[1],
          f"substrate {material!r} is not a standard material; pass eps_r and loss_tangent")
    return float(found[1]["permittivity"])


def _substrate_materials(material: str, eps_r: float | None, loss_tangent: float | None) -> list[Any]:
    if standard_material(material) and eps_r is None and loss_tangent is None:
        return [material]
    _need(eps_r is not None, f"substrate {material!r} needs eps_r")
    return [{"name": material, "permittivity": float(eps_r), "permeability": 1.0, "conductivity": 0.0,
             "dielectric_loss_tangent": float(loss_tangent or 0.0)}]


def _mm(value: float) -> str:
    return f"{format_number(round(value, 6))}mm"


def _microstrip_width(z0: float, eps_r: float, h: float) -> float:
    """Wheeler/Hammerstad closed-form microstrip width for a target impedance."""
    a = z0 / 60 * math.sqrt((eps_r + 1) / 2) + (eps_r - 1) / (eps_r + 1) * (0.23 + 0.11 / eps_r)
    ratio = 8 * math.exp(a) / (math.exp(2 * a) - 2)
    if ratio > 2:
        b = 377 * math.pi / (2 * z0 * math.sqrt(eps_r))
        ratio = 2 / math.pi * (b - 1 - math.log(2 * b - 1)
                               + (eps_r - 1) / (2 * eps_r) * (math.log(b - 1) + 0.39 - 0.61 / eps_r))
    return ratio * h


def patch_antenna_scene(*, freq_ghz: float = 2.45, substrate: str = "FR4_epoxy", eps_r: float | None = None,
                        loss_tangent: float | None = None, substrate_height_mm: float = 1.6,
                        design: str = "PatchAntenna") -> dict[str, Any]:
    """Edge-fed rectangular microstrip patch over a ground sheet, in an air box with a radiation boundary."""
    _positive(freq_ghz=freq_ghz, substrate_height_mm=substrate_height_mm)
    er, h = _permittivity(substrate, eps_r), float(substrate_height_mm)
    _need(er >= 1, "eps_r must be at least 1")
    wavelength = C0_MM_GHZ / freq_ghz
    width = wavelength / 2 * math.sqrt(2 / (er + 1))
    eeff = (er + 1) / 2 + (er - 1) / 2 / math.sqrt(1 + 12 * h / width)
    extension = 0.412 * h * (eeff + 0.3) * (width / h + 0.264) / ((eeff - 0.258) * (width / h + 0.8))
    length = wavelength / (2 * math.sqrt(eeff)) - 2 * extension
    _need(length > 0, "substrate is too thick for a patch at this frequency")
    feed_w = _microstrip_width(50.0, er, h)
    feed_l = wavelength / (4 * math.sqrt(eeff))
    sub_w, sub_l = width + 6 * h + feed_l, length + 2 * feed_l
    return {
        "schema": SCENE_SCHEMA, "design": design, "solution_type": "DrivenModal", "units": "mm",
        "notes": "Transmission-line model starting dimensions; not tuned.",
        "variables": {
            "f0": f"{format_number(freq_ghz)}GHz", "sub_h": _mm(h), "sub_w": _mm(sub_w), "sub_l": _mm(sub_l),
            "patch_w": _mm(width), "patch_l": _mm(length), "feed_w": _mm(feed_w), "air_pad": _mm(wavelength / 4),
        },
        "materials": _substrate_materials(substrate, eps_r, loss_tangent) + ["vacuum"],
        "objects": [
            {"name": "Substrate", "type": "box", "material": substrate,
             "position": ["-sub_w/2", "-sub_l/2", "0mm"], "size": ["sub_w", "sub_l", "sub_h"]},
            {"name": "Ground", "type": "rectangle", "axis": "Z",
             "position": ["-sub_w/2", "-sub_l/2", "0mm"], "size": ["sub_w", "sub_l"]},
            {"name": "Patch", "type": "rectangle", "axis": "Z",
             "position": ["-patch_w/2", "-patch_l/2", "sub_h"], "size": ["patch_w", "patch_l"]},
            {"name": "Feed", "type": "rectangle", "axis": "Z",
             "position": ["-feed_w/2", "-sub_l/2", "sub_h"], "size": ["feed_w", "sub_l/2-patch_l/2"]},
            {"name": "PortSheet", "type": "rectangle", "axis": "Y",
             "position": ["-feed_w/2", "-sub_l/2", "0mm"], "size": ["sub_h", "feed_w"]},
            {"name": "AirBox", "type": "box", "material": "vacuum",
             "position": ["-sub_w/2-air_pad", "-sub_l/2-air_pad", "-air_pad"],
             "size": ["sub_w+2*air_pad", "sub_l+2*air_pad", "sub_h+2*air_pad"]},
        ],
        "boundaries": [
            {"name": "GroundPEC", "type": "perfect_e", "objects": ["Ground"]},
            {"name": "TracePEC", "type": "perfect_e", "objects": ["Patch", "Feed"]},
            {"name": "Port1", "type": "lumped_port", "objects": ["PortSheet"], "impedance_ohm": 50,
             "integration_line": [[0.0, round(-sub_l / 2, 6), 0.0], [0.0, round(-sub_l / 2, 6), h]]},
            {"name": "Radiation", "type": "radiation", "objects": ["AirBox"]},
        ],
        "setup": {"name": "Setup1", "freq_ghz": freq_ghz, "max_passes": 12, "max_delta_s": 0.02},
        "sweep": {"name": "Sweep1", "start_ghz": 0.8 * freq_ghz, "stop_ghz": 1.2 * freq_ghz, "count": 201,
                  "type": "Interpolating"},
    }


def cavity_filter_scene(*, freq_ghz: float = 10.0, order: int = 3, waveguide_width_mm: float | None = None,
                        waveguide_height_mm: float | None = None, iris_thickness_mm: float = 1.0,
                        design: str = "CavityFilter") -> dict[str, Any]:
    """Inductive-iris rectangular-waveguide cavity filter between two wave ports.

    The outer surface is HFSS's default perfect conductor, so no radiation
    boundary is needed. Iris widths are equal starting values, not a synthesized
    response.
    """
    _positive(freq_ghz=freq_ghz, iris_thickness_mm=iris_thickness_mm)
    _need(isinstance(order, int) and not isinstance(order, bool) and 1 <= order <= 12, "order must be 1 to 12")
    wavelength = C0_MM_GHZ / freq_ghz
    a = float(waveguide_width_mm) if waveguide_width_mm else 0.75 * wavelength
    b = float(waveguide_height_mm) if waveguide_height_mm else a / 2
    _positive(waveguide_width_mm=a, waveguide_height_mm=b)
    _need(wavelength / 2 < a < wavelength, "waveguide width must put the frequency in the TE10-only band")
    guide = wavelength / math.sqrt(1 - (wavelength / (2 * a)) ** 2)
    variables = {"f0": f"{format_number(freq_ghz)}GHz", "wg_a": _mm(a), "wg_b": _mm(b),
                 "feed_l": _mm(guide / 2), "cav_l": _mm(guide / 2), "iris_t": _mm(iris_thickness_mm)}
    for k in range(order + 1):
        variables[f"iris_w{k}"] = _mm(a * (0.45 if k in (0, order) else 0.3))
    objects = [{"name": "FeedIn", "type": "box", "material": "vacuum",
                "position": ["-wg_a/2", "-wg_b/2", "0mm"], "size": ["wg_a", "wg_b", "feed_l"]}]
    for k in range(order + 1):
        z = f"feed_l+{k}*(iris_t+cav_l)"
        objects.append({"name": f"Iris{k}", "type": "box", "material": "vacuum",
                        "position": [f"-iris_w{k}/2", "-wg_b/2", z], "size": [f"iris_w{k}", "wg_b", "iris_t"]})
        if k < order:
            objects.append({"name": f"Cavity{k + 1}", "type": "box", "material": "vacuum",
                            "position": ["-wg_a/2", "-wg_b/2", f"{z}+iris_t"], "size": ["wg_a", "wg_b", "cav_l"]})
    end = f"feed_l+{order + 1}*iris_t+{order}*cav_l"
    total = guide / 2 * (order + 2) + (order + 1) * iris_thickness_mm
    objects += [
        {"name": "FeedOut", "type": "box", "material": "vacuum",
         "position": ["-wg_a/2", "-wg_b/2", end], "size": ["wg_a", "wg_b", "feed_l"]},
        {"name": "PortSheet1", "type": "rectangle", "axis": "Z",
         "position": ["-wg_a/2", "-wg_b/2", "0mm"], "size": ["wg_a", "wg_b"]},
        {"name": "PortSheet2", "type": "rectangle", "axis": "Z",
         "position": ["-wg_a/2", "-wg_b/2", f"{end}+feed_l"], "size": ["wg_a", "wg_b"]},
    ]
    return {
        "schema": SCENE_SCHEMA, "design": design, "solution_type": "DrivenModal", "units": "mm",
        "notes": "Half-guide-wavelength cavities with equal starting irises; not synthesized.",
        "variables": variables, "materials": ["vacuum"], "objects": objects,
        "boundaries": [
            {"name": "Port1", "type": "wave_port", "objects": ["PortSheet1"], "modes": 1,
             "integration_line": [[0.0, -b / 2, 0.0], [0.0, b / 2, 0.0]]},
            {"name": "Port2", "type": "wave_port", "objects": ["PortSheet2"], "modes": 1,
             "integration_line": [[0.0, -b / 2, round(total, 6)], [0.0, b / 2, round(total, 6)]]},
        ],
        "setup": {"name": "Setup1", "freq_ghz": freq_ghz, "max_passes": 15, "max_delta_s": 0.01},
        "sweep": {"name": "Sweep1", "start_ghz": 0.9 * freq_ghz, "stop_ghz": 1.1 * freq_ghz, "count": 401,
                  "type": "Interpolating"},
    }


def unit_cell_scene(*, freq_ghz: float = 60.0, period_mm: float | None = None, patch_mm: float | None = None,
                    substrate: str = "Rogers RT/duroid 5880 (tm)", eps_r: float | None = None,
                    loss_tangent: float | None = None, substrate_height_mm: float = 0.254,
                    design: str = "UnitCell") -> dict[str, Any]:
    """Grounded square-patch reflective unit cell with lattice pairs and one Floquet port."""
    _positive(freq_ghz=freq_ghz, substrate_height_mm=substrate_height_mm)
    wavelength = C0_MM_GHZ / freq_ghz
    period = float(period_mm) if period_mm else wavelength / 2
    patch = float(patch_mm) if patch_mm else 0.6 * period
    _positive(period_mm=period, patch_mm=patch)
    _need(patch < period, "patch must be smaller than the period")
    _permittivity(substrate, eps_r)
    h, air = float(substrate_height_mm), wavelength / 2
    top, half = round(h + air, 6), round(period / 2, 6)
    walls = [("WallXm", "X", ["-period/2", "-period/2", "0mm"]), ("WallXp", "X", ["period/2", "-period/2", "0mm"]),
             ("WallYm", "Y", ["-period/2", "-period/2", "0mm"]), ("WallYp", "Y", ["-period/2", "period/2", "0mm"])]
    objects = [
        {"name": "Substrate", "type": "box", "material": substrate,
         "position": ["-period/2", "-period/2", "0mm"], "size": ["period", "period", "sub_h"]},
        {"name": "AirBox", "type": "box", "material": "vacuum",
         "position": ["-period/2", "-period/2", "sub_h"], "size": ["period", "period", "air_h"]},
        {"name": "Ground", "type": "rectangle", "axis": "Z",
         "position": ["-period/2", "-period/2", "0mm"], "size": ["period", "period"]},
        {"name": "Patch", "type": "rectangle", "axis": "Z",
         "position": ["-patch_s/2", "-patch_s/2", "sub_h"], "size": ["patch_s", "patch_s"]},
        {"name": "FloquetSheet", "type": "rectangle", "axis": "Z", "text_only": True,
         "position": ["-period/2", "-period/2", "sub_h+air_h"], "size": ["period", "period"]},
    ]
    for name, axis, position in walls:
        size = ["period", "sub_h+air_h"] if axis == "X" else ["sub_h+air_h", "period"]
        objects.append({"name": name, "type": "rectangle", "axis": axis, "text_only": True,
                        "position": position, "size": size})
    return {
        "schema": SCENE_SCHEMA, "design": design, "solution_type": "DrivenModal", "units": "mm",
        "notes": "Half-wavelength period starting cell; text project uses wall sheets, kernel build uses region faces.",
        "variables": {"f0": f"{format_number(freq_ghz)}GHz", "period": _mm(period), "patch_s": _mm(patch),
                      "sub_h": _mm(h), "air_h": _mm(air)},
        "materials": _substrate_materials(substrate, eps_r, loss_tangent) + ["vacuum"],
        "objects": objects,
        "boundaries": [
            {"name": "GroundPEC", "type": "perfect_e", "objects": ["Ground"]},
            {"name": "PatchPEC", "type": "perfect_e", "objects": ["Patch"]},
            {"name": "LatticeX", "type": "lattice_pair", "objects": ["WallXm", "WallXp"], "region": "AirBox",
             "u_vector": [[-half, -half, 0.0], [-half, half, 0.0]]},
            {"name": "LatticeY", "type": "lattice_pair", "objects": ["WallYm", "WallYp"], "region": "AirBox",
             "u_vector": [[-half, -half, 0.0], [half, -half, 0.0]]},
            {"name": "FloquetPort1", "type": "floquet_port", "objects": ["FloquetSheet"], "region": "AirBox",
             "region_face": "top", "modes": 2,
             "lattice_a": [[-half, -half, top], [half, -half, top]],
             "lattice_b": [[-half, -half, top], [-half, half, top]]},
        ],
        "setup": {"name": "Setup1", "freq_ghz": freq_ghz, "max_passes": 12, "max_delta_s": 0.02},
        "sweep": {"name": "Sweep1", "start_ghz": 0.9 * freq_ghz, "stop_ghz": 1.1 * freq_ghz, "count": 101,
                  "type": "Interpolating"},
    }


def create_patch_antenna_project(path: str | os.PathLike | None = None, *, overwrite: bool = False,
                                 **parameters: Any) -> AedtDocument:
    return create_from_scene_spec(patch_antenna_scene(**parameters), path, overwrite=overwrite)


def create_cavity_filter_project(path: str | os.PathLike | None = None, *, overwrite: bool = False,
                                 **parameters: Any) -> AedtDocument:
    return create_from_scene_spec(cavity_filter_scene(**parameters), path, overwrite=overwrite)


def create_unit_cell_project(path: str | os.PathLike | None = None, *, overwrite: bool = False,
                             **parameters: Any) -> AedtDocument:
    return create_from_scene_spec(unit_cell_scene(**parameters), path, overwrite=overwrite)
