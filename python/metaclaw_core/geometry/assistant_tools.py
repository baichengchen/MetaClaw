"""Typed tools a local model uses to read and change a solid model draft (SOL-004 lane A).

The Rust host owns the conversation and the model call; this module owns the tools: their
definitions (``tool_definitions``) and their execution (``Toolbox.call``) over one draft
of the `drafts.DraftStore`. The reply shapes are those of the Board Studio toolbox
(``metaclaw_board.assistant_tools``), which the host's ``Surface::parse`` and
``Assistant::complete`` read without per-provider parsing: ``tools`` rows with
``parameters`` and ordered ``parameters_text``, ``step_schema_text``, ``guidance_text``,
``catalog_text`` and ``context.text``; results with ``status``, ``summary``, ``result``
and ``candidate`` (always null here). The host does not compare the ``schema`` strings, so
this toolbox names its own (``TOOLS_SCHEMA``, ``RESULT_SCHEMA``).

Arguments are flat objects (lengths in mm, angles in degrees); materials are a closed
enum of catalogue ids. Every changing tool validates, applies the change to a copy, checks
the whole draft as `BrepModel` would, writes a new draft revision and says which revision
and what changed. No tool solves or exports a file. ``check_model``
builds the model with the CAD kernel in a temporary folder when the geometry interpreter
is available and says plainly when it is not. ``lower_to_harp_scene`` (SOL-004) builds and
voxelizes the draft the same way and prepares a HARP scene request through
`scene_lowering.lower_draft` without starting it; the worker's
``POST models/<id>/lower-to-harp-scene`` route (`Toolbox.lower`) returns the request itself.

Bad arguments come back as results (``status: invalid_arguments`` with what was wrong
and what is allowed), never as exceptions.
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import tempfile
import time

from .. import materials
from ..tool_schema import (ToolError, allowed_text, array, boolean, catalog_text, clip, fmt, integer, number,
                           ordered_text, step_schema, string, tool_rows, validate)
from . import drafts
from .model import ModelError, bounds, cylinder, difference, intersection, prism, rotate, sphere, trace, \
    translate, union, wire, box, check_shape

TOOLS_SCHEMA = "metaclaw.geometry-assistant-tools/1"
RESULT_SCHEMA = "metaclaw.geometry-assistant-result/1"
SUMMARY_LIMIT = 1200
# The host's ``finish`` feature ends a turn on a tool that produced a candidate; these tools
# write draft revisions and produce none, so no optional feature is offered.
FEATURES = ()
LENGTH_MM = 10000.0                     # coordinate bound, mm
SIZE_MIN_MM = 0.0001                    # smallest size, radius, height, width or thickness, mm
PART_PATTERN = "^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
MAX_POINTS = 200
CONTEXT_PARTS = 30
# lower_to_harp_scene bounds (SOL-004): cell edge in mm, frequency list in GHz.
CELL_MM_MIN, CELL_MM_MAX = 0.001, 10.0
FREQUENCY_GHZ_MIN, FREQUENCY_GHZ_MAX = 1e-3, 1000.0
MAX_FREQUENCIES = 401
LOWERING_STATUS = "prepared_not_started"
NOTHING_SOLVED = "Nothing is solved or exported by a tool."
OVERLAP_NOTE = ("a bounding-box overlap is not proof that the solids overlap; the kernel build checks the "
                "solids themselves")

FIELDS = {
    "box": {"min_x": ("min", 0), "min_y": ("min", 1), "min_z": ("min", 2),
            "size_x": ("size", 0), "size_y": ("size", 1), "size_z": ("size", 2)},
    "cylinder": {"base_x": ("base", 0), "base_y": ("base", 1), "base_z": ("base", 2),
                 "radius": ("radius", None), "height": ("height", None)},
    "sphere": {"center_x": ("center", 0), "center_y": ("center", 1), "center_z": ("center", 2),
               "radius": ("radius", None)},
    "prism": {"z0": ("z0", None), "height": ("height", None)},
    "wire": {"radius": ("radius", None)},
    "trace": {"width": ("width_mm", None), "z0": ("z0_mm", None), "thickness": ("thickness_mm", None)},
}
FIELD_NAMES = list(dict.fromkeys(name for fields in FIELDS.values() for name in fields))
POSITIVE_FIELDS = {"size_x", "size_y", "size_z", "radius", "height", "width", "thickness"}


# ---- tool definitions ------------------------------------------------------------

def _length(description):
    return number(description, -LENGTH_MM, LENGTH_MM)


def _size(description):
    return number(description, SIZE_MIN_MM, LENGTH_MM)


def _point(description, size=3):
    return array(description, {"type": "number", "minimum": -LENGTH_MM, "maximum": LENGTH_MM}, size, size)


def _points(description, size, low):
    return array(description, _point(f"one point, {size} numbers in mm", size), low, MAX_POINTS)


def tool_definitions(finish=False):
    """Tool rows of the geometry toolbox (enums use the catalogue's material ids).

    With ``finish`` every row carries ``finish: false``: no tool here produces a candidate.
    """
    part = string("Part id as listed by list_parts or in the context (letters, digits, _ . -; up to 64).",
                  pattern=PART_PATTERN, minLength=1, maxLength=64)
    new_part = string("Id of the new part: letters, digits, _ . - (up to 64), not used by another part.",
                      pattern=PART_PATTERN, minLength=1, maxLength=64)
    role = string("conductor (metal) or dielectric (substrate, insulator, air volume).",
                  enum=["conductor", "dielectric"])
    material = string("Catalogue material id (see list_materials). A conductor uses pec or a catalogue "
                      "conductor (copper, aluminum, gold, silver); a dielectric uses a material that is not a "
                      "conductor.", enum=materials.ids())
    axis = string("Axis direction: x, y or z.", enum=["x", "y", "z"])
    limit = integer("Maximum rows, default 50.", 1, 200)
    head = [("part", new_part), ("role", role), ("material", material)]
    rows = [
        ("list_materials",
         "List catalogue materials with their numbers: relative permittivity, loss tangent or conductivity in S/m.",
         [("category", string("Optional: only this category.", enum=list(materials.CATEGORIES))),
          ("name_contains", string("Optional: only materials whose id, label or alias contains this text.",
                                   maxLength=100))], [], False),
        ("list_parts",
         "List the parts of the model: id, role, material, shape kind and bounds in mm.",
         [("role", string("Optional: only parts of this role.", enum=["conductor", "dielectric"])),
          ("material", string("Optional: only parts of this material.", enum=materials.ids())),
          ("limit", limit)], [], False),
        ("describe_part",
         "Describe one part: shape kind and its dimensions in mm, role, material with its numbers, bounds in mm, "
         "and which fields set_dimension can change.",
         [("part", part)], ["part"], False),
        ("model_summary",
         "Summarize the model: part count by role and material, overall bounds in mm, materials used, current "
         "draft revision and whether the CAD kernel is available.", [], [], False),
        ("add_box", "Add an axis-aligned box from its minimum corner and its edge lengths.",
         head + [("min_mm", _point("Minimum corner [x, y, z] in mm.")),
                 ("size_mm", array("Edge lengths [x, y, z] in mm, each positive.",
                                   {"type": "number", "minimum": SIZE_MIN_MM, "maximum": LENGTH_MM}, 3, 3))],
         ["part", "role", "material", "min_mm", "size_mm"], False),
        ("add_cylinder", "Add a right circular cylinder; base_mm is the centre of its low end along axis.",
         head + [("base_mm", _point("Centre of the low end [x, y, z] in mm.")),
                 ("radius_mm", _size("Radius in mm.")), ("height_mm", _size("Length along the axis in mm.")),
                 ("axis", axis)], ["part", "role", "material", "base_mm", "radius_mm", "height_mm", "axis"], False),
        ("add_sphere", "Add a sphere.",
         head + [("center_mm", _point("Centre [x, y, z] in mm.")), ("radius_mm", _size("Radius in mm."))],
         ["part", "role", "material", "center_mm", "radius_mm"], False),
        ("add_trace",
         "Add a flat trace of constant width along a polyline in the plane z = z0_mm, with mitred corners and "
         "square ends, thickness_mm thick along +z. set_dimension can later change its width, z0 and thickness.",
         head + [("points_mm", _points("Centre line points [[x, y], ...] in mm, at least two.", 2, 2)),
                 ("width_mm", _size("Trace width in mm.")), ("z0_mm", _length("Bottom face height z in mm.")),
                 ("thickness_mm", _size("Thickness along +z in mm, e.g. 0.035 for 1 oz copper."))],
         ["part", "role", "material", "points_mm", "width_mm", "z0_mm", "thickness_mm"], False),
        ("add_prism", "Add a closed polygon in the plane z = z0_mm extruded along +z by height_mm.",
         head + [("points_mm", _points("Polygon corners [[x, y], ...] in mm, at least three, in order.", 2, 3)),
                 ("z0_mm", _length("Bottom face height z in mm.")), ("height_mm", _size("Extrusion height in mm."))],
         ["part", "role", "material", "points_mm", "z0_mm", "height_mm"], False),
        ("add_wire", "Add a round wire along a 3D polyline with mitred bends (bends up to about 160 degrees).",
         head + [("points_mm", _points("Centre line points [[x, y, z], ...] in mm, at least two.", 3, 2)),
                 ("radius_mm", _size("Wire radius in mm."))], ["part", "role", "material", "points_mm", "radius_mm"],
         False),
        ("set_material", "Give a part another catalogue material (the role stays).",
         [("part", part), ("material", material)], ["part", "material"], False),
        ("set_dimension",
         "Change one dimension of a box, cylinder, sphere, prism, wire or trace part. Fields: box min_x min_y "
         "min_z size_x size_y size_z; cylinder base_x base_y base_z radius height; sphere center_x center_y "
         "center_z radius; prism z0 height; wire radius; trace width z0 thickness. Combined or rotated parts "
         "have no fields.",
         [("part", part), ("field", string("The dimension to change (see the description).", enum=FIELD_NAMES)),
          ("value_mm", _length("New value in mm (sizes, radius, height, width and thickness must be positive)."))],
         ["part", "field", "value_mm"], False),
        ("move_part", "Move a part by a vector.",
         [("part", part), ("by_mm", _point("Displacement [x, y, z] in mm."))], ["part", "by_mm"], False),
        ("rotate_part",
         "Rotate a part about a line through about_mm along axis, by angle_deg degrees (right-hand rule). After "
         "a rotation set_dimension no longer applies to the part.",
         [("part", part), ("about_mm", _point("A point on the rotation axis [x, y, z] in mm.")), ("axis", axis),
          ("angle_deg", number("Angle in degrees.", -360, 360))], ["part", "about_mm", "axis", "angle_deg"], False),
        ("combine_parts",
         "Combine parts with a boolean into one new part. union: all of them; difference: base minus the "
         "others; intersection: what they share. The inputs are removed; the new part takes the base's role and "
         "material.",
         [("part", new_part), ("operation", string("union, difference or intersection.",
                                                   enum=["union", "difference", "intersection"])),
          ("base", part), ("others", array("The other part ids, at least one.", part, 1, 32))],
         ["part", "operation", "base", "others"], False),
        ("remove_part", "Remove a part from the model.", [("part", part)], ["part"], False),
        ("rename_part", "Give a part a new id.", [("part", part), ("new_id", new_part)], ["part", "new_id"], False),
        ("check_model",
         "Check the model: ids, shapes, sizes, materials and bounding-box overlaps of parts of different "
         "material (warnings only). When the CAD kernel is available it also builds every part and reports its "
         "volume and bounds, or the kernel's refusal. Changes nothing.", [], [], False),
        ("lower_to_harp_scene",
         "Prepare (do not start) a HARP scene request from the current draft: build it with the CAD kernel, "
         "voxelize it at cell_mm, check every part's voxel volume and every scene material against the "
         "catalogue, and place one 50 ohm lumped port from start_mm (in positive_part) to end_mm (in "
         "negative_part). Conductors are PEC in this route; a finite conductor is refused unless "
         "allow_pec_approximation is true, which is then recorded. Changes nothing and runs no solver.",
         [("positive_part", part), ("negative_part", part),
          ("start_mm", _point("Port start [x, y, z] in mm, in or on positive_part.")),
          ("end_mm", _point("Port end [x, y, z] in mm, in or on negative_part.")),
          ("cell_mm", number("Voxel cell edge in mm.", CELL_MM_MIN, CELL_MM_MAX)),
          ("frequencies_ghz", array("Frequencies in GHz, positive and strictly increasing.",
                                    {"type": "number", "minimum": FREQUENCY_GHZ_MIN,
                                     "maximum": FREQUENCY_GHZ_MAX}, 1, MAX_FREQUENCIES)),
          ("allow_pec_approximation", boolean("Optional: model finite conductors (copper, ...) as PEC and "
                                              "record that approximation. Default false."))],
         ["positive_part", "negative_part", "start_mm", "end_mm", "cell_mm", "frequencies_ghz"], False),
    ]
    return tool_rows(rows, finish)


GUIDANCE = (
    "You build and change a 3D solid model (parts with a role, a material and a shape) only through the tools "
    "listed below. Each step, answer with exactly one JSON object: either {\"tool\": <name>, \"arguments\": "
    "{...}} to call a tool, or {\"tool\": \"reply\", \"message\": <text>} to answer the user and end your turn. "
    "Tool results arrive as messages starting with TOOL RESULT. Rules: (1) Lengths are millimetres and angles "
    "degrees; z is up. (2) Materials are catalogue ids only (list_materials gives their numbers); a conductor "
    "uses pec or a catalogue conductor, a dielectric any other material. (3) Every add_, set_, move_, rotate_, "
    "combine_, remove_ and rename_ call writes a new draft revision at once; the result names the revision and "
    "what changed. The user can undo a revision in the page. " + NOTHING_SOLVED + " Never claim a simulation, "
    "a field result or a file. (4) Use the part ids from the context or list_parts; a misspelt id is refused "
    "with the closest ids. (5) After building or changing several parts, call check_model once and report "
    "its problems and warnings. (6) An argument error comes back as a TOOL RESULT saying what was wrong; fix "
    "the arguments and call again. (7) Use the user's own sizes and materials; if a tool cannot do exactly what "
    "was asked, say what it can do instead of guessing. (8) When you reply, state the revision and the changed "
    "numbers with units, copied from the results. (9) lower_to_harp_scene only prepares a scene request for the "
    "user to start; say that it is prepared and not started, and never report it as a solved result.")


def guidance_text(finish=False):
    """The rules sent to the model (the ``finish`` feature adds nothing: no tool produces a candidate)."""
    return GUIDANCE


# ---- text helpers ------------------------------------------------------------------

def _vec(values):
    return "(" + ", ".join(fmt(v) for v in values) + ")"


def _bounds_text(b):
    if b is None:
        return "no material (empty intersection)"
    return f"x {fmt(b[0])} to {fmt(b[3])}, y {fmt(b[1])} to {fmt(b[4])}, z {fmt(b[2])} to {fmt(b[5])} mm"


def _round(b):
    return None if b is None else [round(v, 9) for v in b]


def kind(part):
    """The part's editable kind: trace (a prism kept with its trace parameters) or its shape op."""
    source = part.get("source") or {}
    if source.get("kind") == "trace" and part["shape"]["op"] == "prism":
        return "trace"
    return part["shape"]["op"]


def shape_text(part):
    """Plain text of a part's shape and its dimensions in mm."""
    shape, k = part["shape"], kind(part)
    if k == "trace":
        s = part["source"]
        return (f"trace of {len(s['points_mm'])} points, width {fmt(s['width_mm'])} mm, z0 {fmt(s['z0_mm'])} mm, "
                f"thickness {fmt(s['thickness_mm'])} mm, centre line " + ", ".join(_vec(p) for p in s["points_mm"][:8])
                + (" ..." if len(s["points_mm"]) > 8 else ""))
    if k == "box":
        return f"box, min corner {_vec(shape['min'])} mm, size {_vec(shape['size'])} mm"
    if k == "cylinder":
        return (f"cylinder along {shape.get('axis', 'z')}, base centre {_vec(shape['base'])} mm, radius "
                f"{fmt(shape['radius'])} mm, height {fmt(shape['height'])} mm")
    if k == "sphere":
        return f"sphere, centre {_vec(shape['center'])} mm, radius {fmt(shape['radius'])} mm"
    if k == "prism":
        return (f"prism of {len(shape['points'])} corners, z0 {fmt(shape['z0'])} mm, height {fmt(shape['height'])} mm")
    if k == "wire":
        return f"wire of {len(shape['points'])} points, radius {fmt(shape['radius'])} mm"
    if k == "translate":
        return f"translated {shape['item']['op']} by {_vec(shape['by'])} mm"
    if k == "rotate":
        return f"{shape['item']['op']} rotated {fmt(shape['angle_deg'], 2)} deg about {_vec(shape['axis'])}"
    if k == "difference":
        return f"difference: {shape['base']['op']} minus {len(shape['tools'])} shape(s)"
    return f"{k} of {len(shape['items'])} shapes"


def _material_name(material_id, draft):
    """The id of a catalogue material; the full line of a document-local one."""
    local = draft.get("local_materials") or {}
    return drafts.local_text(material_id, local[material_id]) if material_id in local else material_id


def _material_text(material_id, draft=None):
    local = (draft or {}).get("local_materials") or {}
    if material_id in local:
        return drafts.local_text(material_id, local[material_id])
    try:
        return materials.line(material_id)
    except materials.MaterialError:
        return f"{material_id} (not in the catalogue)"


def _count(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _changed_bounds(before, after):
    return f"bounds were {_bounds_text(before)}, now {_bounds_text(after)}"


# ---- the toolbox -------------------------------------------------------------------

class Toolbox:
    """Tools bound to one draft of a `drafts.DraftStore`."""

    def __init__(self, store, model_id, service=None):
        self.store, self.model_id = store, model_id
        if service is None:
            from .service import GeometryService
            service = GeometryService()
        self.service = service

    # -- state --
    def draft(self):
        """The current draft {id, name, revision, parts}."""
        return self.store.current(self.model_id)

    def kernel(self):
        """(available, reason): whether `check_model` can build with the CAD kernel, and why not."""
        from .service import INSTALL_HINT
        try:
            if self.service.available():
                return True, "the USD BRep kernel is available to check_model"
        except Exception as exc:              # an unreadable environment is reported, not raised
            return False, f"the geometry interpreter could not be located ({type(exc).__name__})"
        return False, "no interpreter with usd_brep was found; " + INSTALL_HINT

    def selection(self, value, draft):
        """The page's selection {kind, id, layer?} checked against the draft (never an error)."""
        if value in (None, {}):
            return {"kind": None, "valid": True, "problems": [], "text": "Nothing is selected in the page."}
        if not isinstance(value, dict):
            return {"kind": None, "valid": False, "problems": ["selection must be an object {kind, id}"],
                    "text": "The page sent an unreadable selection."}
        ids = [p["id"] for p in draft["parts"]]
        kind_, identity = value.get("kind"), value.get("id")
        problems = []
        if set(value) - {"kind", "id", "layer"}:
            problems.append("selection has unknown field(s) " + ", ".join(sorted(set(value) - {"kind", "id", "layer"})))
        if kind_ != "part":
            problems.append("selection kind must be part")
        elif identity not in ids:
            problems.append(f"selected part {json.dumps(identity)[:80]} is not in this model")
        out = {"kind": kind_, "id": identity, "valid": not problems, "problems": problems}
        out["text"] = (f"Selected in the page: part {identity}." if not problems else
                       "The page selection is not valid in this model: " + "; ".join(problems))
        return out

    def context(self, selection=None):
        """The MODEL CONTEXT text and its facts (parts, revision, kernel, selection)."""
        draft = self.draft()
        sel = self.selection(selection, draft)
        available, reason = self.kernel()
        lines = [f"Model {draft['name']!r} (id {self.model_id}), current draft revision {draft['revision']}, "
                 f"{len(draft['parts'])} part{'' if len(draft['parts']) == 1 else 's'}. Lengths in mm, z is up."]
        for part in draft["parts"][:CONTEXT_PARTS]:
            lines.append(f"- {part['id']}: {part['role']}, {part['material']}, {kind(part)}, "
                         f"{_bounds_text(bounds(part['shape']))}")
        if len(draft["parts"]) > CONTEXT_PARTS:
            lines.append(f"- ... {len(draft['parts']) - CONTEXT_PARTS} more parts (list_parts)")
        if not draft["parts"]:
            lines.append("The model has no parts yet.")
        lines.append("Catalogue material ids: " + ", ".join(materials.ids()) + ".")
        lines.append("CAD kernel: " + ("available to check_model." if available else
                                       "not available, so check_model runs only its pure-Python checks."))
        lines.append(sel["text"])
        return {"text": "\n".join(lines), "selection": sel, "revision": draft["revision"],
                "parts": len(draft["parts"]), "kernel_available": available, "kernel_reason": reason}

    # -- definitions --
    def tools(self, payload=None):
        """The assistant-tools reply: tool rows, ordered step schema text, guidance, catalog and context."""
        payload = payload or {}
        if not isinstance(payload, dict) or set(payload) - {"selection", "features"}:
            raise ToolError("Unknown assistant-tools fields; allowed: selection, features")
        asked = payload.get("features", [])
        if not isinstance(asked, list) or any(not isinstance(f, str) for f in asked):
            raise ToolError("features must be a list of strings")
        applied = [f for f in FEATURES if f in asked]          # unknown names are ignored
        finish = "finish" in applied
        tools = tool_definitions(finish)
        step = step_schema(tools, finish)
        return {"ok": True, "schema": TOOLS_SCHEMA, "model": self.model_id, "tools": tools, "step_schema": step,
                "step_schema_text": ordered_text(step), "guidance_text": guidance_text(finish),
                "catalog_text": catalog_text(tools), "context": self.context(payload.get("selection")),
                "summary_limit": SUMMARY_LIMIT, "features": applied, "writes_draft_revisions": True,
                "solves": False, "exports": False, "note": NOTHING_SOLVED}

    # -- execution --
    def call_payload(self, payload):
        """Run an assistant-call body {tool, arguments, selection}; unknown fields are an invalid_request result."""
        if not isinstance(payload, dict):
            raise ToolError("assistant-call body must be an object {tool, arguments, selection}")
        unknown = set(payload) - {"tool", "arguments", "selection"}
        if unknown:
            draft = self.draft()
            return self._answer(payload.get("tool"), payload.get("arguments", {}), draft, None, "invalid_request",
                                "The host sent unknown assistant-call fields: " + ", ".join(sorted(unknown))
                                + "; allowed: tool, arguments, selection.", {"errors": sorted(unknown)})
        return self.call(payload.get("tool"), payload.get("arguments", {}), payload.get("selection"))

    def _answer(self, name, args, draft, sel, status, summary, result=None, changed=False):
        return {"ok": True, "schema": RESULT_SCHEMA, "tool": name, "arguments": args, "candidate": None,
                "model": self.model_id, "revision": draft["revision"], "selection": sel, "status": status,
                "summary": clip(summary, SUMMARY_LIMIT), "result": result, "changed": changed,
                "summary_stands_alone": False, "summary_held_by": [], "timing": None}

    def call(self, name, arguments=None, selection=None):
        """Run one tool by name with its arguments; returns the result reply (never raises for bad arguments)."""
        started = time.perf_counter()
        draft = self.draft()
        sel = self.selection(selection, draft)
        args = {} if arguments is None else arguments
        tools = {t["name"]: t for t in tool_definitions()}
        if not isinstance(name, str) or name not in tools:
            hint = difflib.get_close_matches(name, list(tools), 1) if isinstance(name, str) else []
            return self._answer(name, args, draft, sel, "unknown_tool",
                                f"There is no tool {json.dumps(name)[:80]}." + (f" Did you mean {hint[0]}?" if hint
                                                                               else "")
                                + f" Tools: {', '.join(tools)}.", {"errors": ["unknown tool"], "tools": list(tools)})
        errors = validate(tools[name]["parameters"], args)
        if errors:
            return self._answer(name, args, draft, sel, "invalid_arguments",
                                f"{name} was not run: " + "; ".join(errors) + ". Allowed arguments: "
                                + allowed_text(tools[name]["parameters"]) + ".",
                                {"errors": errors, "parameters": tools[name]["parameters"]})
        args_used = {k: v for k, v in args.items() if v is not None}
        try:
            status, summary, result, new = getattr(self, "_" + name)(args_used, draft)
            if new is not None:
                drafts.export(new)            # the whole draft must still be a valid model
        except (ToolError, ModelError, drafts.DraftError, materials.MaterialError) as exc:
            return self._answer(name, args, draft, sel, "invalid_arguments", f"{name} was not run: {exc}",
                                {"errors": [str(exc)]})
        if new is None:
            out = self._answer(name, args, draft, sel, status, summary, result)
        else:
            revision = self.store.commit(self.model_id, new, f"{name}: {summary}")
            draft = self.draft()
            result = {**(result or {}), "revision": revision, "previous_revision": new["previous_revision"]}
            out = self._answer(name, args, draft, sel, status, f"Draft revision {revision} written (was "
                               f"{new['previous_revision']}). {summary}", result, changed=True)
        out["seconds"] = round(time.perf_counter() - started, 3)
        return out

    # -- helpers --
    @staticmethod
    def _part(draft, name):
        for part in draft["parts"]:
            if part["id"] == name:
                return part
        ids = [p["id"] for p in draft["parts"]]
        if not ids:
            raise ToolError(f"there is no part {name!r}: the model has no parts yet")
        close = difflib.get_close_matches(name, ids, 3, 0.5)
        raise ToolError(f"there is no part {name!r} in this model; " + (
            f"closest ids: {', '.join(close)}" if close else "its parts are: " + ", ".join(ids[:12])
            + (" ..." if len(ids) > 12 else "")))

    @staticmethod
    def _new_id(draft, name, reuse=()):
        if any(p["id"] == name for p in draft["parts"]) and name not in reuse:
            raise ToolError(f"a part {name!r} already exists; pick another id or remove it first")
        return name

    @staticmethod
    def _copy(draft):
        out = {"name": draft["name"], "parts": copy.deepcopy(draft["parts"]),
               "local_materials": copy.deepcopy(draft.get("local_materials") or {}),
               "previous_revision": draft["revision"]}
        return out

    @staticmethod
    def _role(role, material_id):
        problem = drafts.role_problem(role, material_id)
        if problem:
            raise ToolError(problem)

    def _add(self, draft, args, shape, source, text):
        self._new_id(draft, args["part"])
        self._role(args["role"], args["material"])
        check_shape(shape, args["part"])
        new = self._copy(draft)
        new["parts"].append({"id": args["part"], "role": args["role"], "material": args["material"],
                             "shape": shape, "source": source})
        b = bounds(shape)
        summary = (f"Added {args['part']} ({args['role']}, {_material_text(args['material'])}): {text}; "
                   f"bounds {_bounds_text(b)}. The model has {_count(len(new['parts']), 'part')}.")
        return "ok", summary, {"part": new["parts"][-1], "bounds_mm": _round(b)}, new

    # -- read tools --
    def _list_materials(self, args, draft):
        rows = materials.catalogue(with_variants=True)["materials"]
        if "category" in args:
            rows = [r for r in rows if r["category"] == args["category"]]
        if "name_contains" in args:
            needle = materials.key(args["name_contains"])
            rows = [r for r in rows if any(needle in materials.key(n) for n in (r["id"], r["label"],
                                                                                 *r.get("aliases", [])))]
        lines = [f"{len(rows)} catalogue materials match (frequency-independent constants):"]
        lines += [f"- {materials.line(r['id'])}" for r in rows]
        local = draft.get("local_materials") or {}
        text = "\n".join(lines)
        if local:
            tail = (f"The draft also holds {_count(len(local), 'document-local material')} from its imported "
                    f"document, not in the catalogue and not assignable by a tool: {', '.join(local)}.")
            text = clip(text, SUMMARY_LIMIT - len(tail) - 1) + "\n" + tail     # the closing line is never cut
        return "ok", text, {"materials": rows, "local_materials": list(local)}, None

    def _list_parts(self, args, draft):
        rows = draft["parts"]
        if "role" in args:
            rows = [p for p in rows if p["role"] == args["role"]]
        if "material" in args:
            rows = [p for p in rows if p["material"] == args["material"]]
        total, rows = len(rows), rows[:args.get("limit", 50)]
        out = [{"id": p["id"], "role": p["role"], "material": p["material"], "kind": kind(p),
                "bounds_mm": _round(bounds(p["shape"]))} for p in rows]
        lines = [f"{total} parts match" + (f" (showing {len(rows)})" if total > len(rows) else "")
                 + f" in draft revision {draft['revision']}:"]
        lines += [f"- {r['id']}: {r['role']}, {_material_name(r['material'], draft)}, {r['kind']}, "
                  f"{_bounds_text(r['bounds_mm'])}" for r in out]
        return "ok", "\n".join(lines), {"total": total, "parts": out}, None

    def _describe_part(self, args, draft):
        part = self._part(draft, args["part"])
        b = bounds(part["shape"])
        fields = list(FIELDS.get(kind(part), {}))
        text = (f"Part {part['id']}: {part['role']}, material {_material_text(part['material'], draft)}. Shape: "
                f"{shape_text(part)}. Bounds {_bounds_text(b)}. set_dimension fields: "
                + (", ".join(fields) if fields else "none (combined or rotated part)") + ".")
        return "ok", text, {"part": part, "kind": kind(part), "bounds_mm": _round(b), "fields": fields}, None

    def _model_summary(self, args, draft):
        parts = draft["parts"]
        by_role, by_material = {}, {}
        for p in parts:
            by_role[p["role"]] = by_role.get(p["role"], 0) + 1
            by_material[p["material"]] = by_material.get(p["material"], 0) + 1
        boxes = [b for b in (bounds(p["shape"]) for p in parts) if b is not None]
        overall = ([min(b[i] for b in boxes) for i in range(3)] + [max(b[i] for b in boxes) for i in range(3, 6)]
                   if boxes else None)
        available, reason = self.kernel()
        history = self.store.history(self.model_id)
        undo = sum(1 for h in history if h["revision"] < draft["revision"])
        text = (f"Model {draft['name']!r}, draft revision {draft['revision']} ({undo} earlier revision"
                f"{'' if undo == 1 else 's'} kept for undo). {_count(len(parts), 'part')}: "
                + (", ".join(f"{n} {r}" for r, n in by_role.items()) or "none") + ". By material: "
                + (", ".join(f"{m} {n}" for m, n in by_material.items()) or "none") + ". Overall bounds: "
                + (_bounds_text(overall) if overall else "none") + ".\nMaterials used:\n"
                + ("\n".join(f"- {_material_text(m, draft)}" for m in by_material) or "- none")
                + f"\nCAD kernel: {'available' if available else 'not available'} ({reason}). {NOTHING_SOLVED}")
        return "ok", text, {"parts": len(parts), "by_role": by_role, "by_material": by_material,
                            "bounds_mm": _round(overall), "materials": list(by_material),
                            "kernel": {"available": available, "reason": reason},
                            "revision": draft["revision"], "undo_revisions": undo}, None

    # -- add tools --
    def _add_box(self, args, draft):
        shape = box(args["min_mm"], args["size_mm"])
        return self._add(draft, args, shape, None,
                         f"box with min corner {_vec(args['min_mm'])} mm and size {_vec(args['size_mm'])} mm")

    def _add_cylinder(self, args, draft):
        shape = cylinder(args["base_mm"], args["radius_mm"], args["height_mm"], args["axis"])
        return self._add(draft, args, shape, None,
                         f"cylinder along {args['axis']}, base centre {_vec(args['base_mm'])} mm, radius "
                         f"{fmt(args['radius_mm'])} mm, height {fmt(args['height_mm'])} mm")

    def _add_sphere(self, args, draft):
        shape = sphere(args["center_mm"], args["radius_mm"])
        return self._add(draft, args, shape, None,
                         f"sphere, centre {_vec(args['center_mm'])} mm, radius {fmt(args['radius_mm'])} mm")

    def _add_trace(self, args, draft):
        source = {"kind": "trace", "points_mm": [list(p) for p in args["points_mm"]], "width_mm": args["width_mm"],
                  "z0_mm": args["z0_mm"], "thickness_mm": args["thickness_mm"]}
        shape = trace(source["points_mm"], source["width_mm"], source["z0_mm"], source["thickness_mm"])
        return self._add(draft, args, shape, source,
                         f"trace of {len(args['points_mm'])} points, width {fmt(args['width_mm'])} mm, z0 "
                         f"{fmt(args['z0_mm'])} mm, thickness {fmt(args['thickness_mm'])} mm")

    def _add_prism(self, args, draft):
        points = args["points_mm"]
        area = 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])))
        if area <= 1e-12:
            raise ToolError("points_mm encloses no area (the polygon is degenerate)")
        shape = prism(points, args["z0_mm"], args["height_mm"])
        return self._add(draft, args, shape, None,
                         f"prism of {len(points)} corners (area {fmt(area)} mm2), z0 {fmt(args['z0_mm'])} mm, height "
                         f"{fmt(args['height_mm'])} mm")

    def _add_wire(self, args, draft):
        shape = wire(args["points_mm"], args["radius_mm"])
        problem = _wire_problem(shape)
        if problem:
            raise ToolError(problem)
        return self._add(draft, args, shape, None,
                         f"wire of {len(args['points_mm'])} points, radius {fmt(args['radius_mm'])} mm")

    # -- change tools --
    def _set_material(self, args, draft):
        new = self._copy(draft)
        part = self._part(new, args["part"])
        self._role(part["role"], args["material"])
        before, part["material"] = part["material"], args["material"]
        return "ok", (f"{part['id']} material {before} -> {_material_text(args['material'])}."), \
            {"part": part["id"], "material_before": before, "material": args["material"]}, new

    def _set_dimension(self, args, draft):
        new = self._copy(draft)
        part = self._part(new, args["part"])
        k, field, value = kind(part), args["field"], float(args["value_mm"])
        fields = FIELDS.get(k)
        if not fields:
            raise ToolError(f"{part['id']} is a {shape_text(part)}; set_dimension changes only box, cylinder, sphere, "
                            "prism, wire and trace parts. Remove and rebuild it instead")
        if field not in fields:
            raise ToolError(f"{part['id']} is a {k}; its fields are {', '.join(fields)}")
        if field in POSITIVE_FIELDS and value < SIZE_MIN_MM:
            raise ToolError(f"{field} must be at least {SIZE_MIN_MM} mm; got {fmt(value, 6)} mm")
        key, index = fields[field]
        before_bounds = bounds(part["shape"])
        if k == "trace":
            source = part["source"]
            before = source[key]
            source[key] = value
            part["shape"] = trace(source["points_mm"], source["width_mm"], source["z0_mm"], source["thickness_mm"])
        else:
            shape = part["shape"]
            if index is None:
                before, shape[key] = shape[key], value
            else:
                before = shape[key][index]
                shape[key][index] = value
        check_shape(part["shape"], part["id"])
        after_bounds = bounds(part["shape"])
        return "ok", (f"{part['id']} ({k}) {field} {fmt(before)} mm -> {fmt(value)} mm; "
                      f"{_changed_bounds(before_bounds, after_bounds)}."), \
            {"part": part["id"], "field": field, "before_mm": before, "value_mm": value,
             "bounds_mm": _round(after_bounds)}, new

    def _move_part(self, args, draft):
        new = self._copy(draft)
        part = self._part(new, args["part"])
        by = [float(v) for v in args["by_mm"]]
        before = bounds(part["shape"])
        part["shape"] = _moved(part["shape"], by)
        source = part.get("source") or {}
        if source.get("kind") == "trace":
            source["points_mm"] = [[p[0] + by[0], p[1] + by[1]] for p in source["points_mm"]]
            source["z0_mm"] = source["z0_mm"] + by[2]
            part["shape"] = trace(source["points_mm"], source["width_mm"], source["z0_mm"], source["thickness_mm"])
        after = bounds(part["shape"])
        return "ok", f"{part['id']} moved by {_vec(by)} mm; {_changed_bounds(before, after)}.", \
            {"part": part["id"], "by_mm": by, "bounds_mm": _round(after)}, new

    def _rotate_part(self, args, draft):
        new = self._copy(draft)
        part = self._part(new, args["part"])
        axis = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}[args["axis"]]
        before = bounds(part["shape"])
        part["shape"] = rotate(part["shape"], args["about_mm"], axis, args["angle_deg"])
        part["source"] = None
        after = bounds(part["shape"])
        return "ok", (f"{part['id']} rotated {fmt(args['angle_deg'], 2)} deg about the {args['axis']} axis through "
                      f"{_vec(args['about_mm'])} mm; {_changed_bounds(before, after)} (a rotated part's box is "
                      "conservative). set_dimension no longer applies to it."), \
            {"part": part["id"], "bounds_mm": _round(after)}, new

    def _combine_parts(self, args, draft):
        base_id, others = args["base"], list(args["others"])
        if base_id in others or len(set(others)) != len(others):
            raise ToolError("base and others must name different parts, each once")
        base = self._part(draft, base_id)
        tools = [self._part(draft, o) for o in others]
        self._new_id(draft, args["part"], reuse=[base_id, *others])
        op = args["operation"]
        if op == "union":
            shape = union(base["shape"], *[t["shape"] for t in tools])
        elif op == "difference":
            shape = difference(base["shape"], *[t["shape"] for t in tools])
        else:
            shape = intersection(base["shape"], *[t["shape"] for t in tools])
        b = bounds(shape)
        if b is None:
            raise ToolError("the intersection is empty: the parts' bounding boxes do not overlap")
        new = self._copy(draft)
        index = next(i for i, p in enumerate(new["parts"]) if p["id"] == base_id)
        combined = {"id": args["part"], "role": base["role"], "material": base["material"], "shape": shape,
                    "source": None}
        new["parts"][index] = combined
        new["parts"] = [p for p in new["parts"] if p["id"] not in others]
        return "ok", (f"{args['part']} = {op} of {base_id} with {', '.join(others)} ({base['role']}, "
                      f"{base['material']}); the inputs were removed. Bounds {_bounds_text(b)}"
                      + ("" if op == "union" else " (conservative box)") + "."), \
            {"part": combined, "consumed": [base_id, *others], "bounds_mm": _round(b)}, new

    def _remove_part(self, args, draft):
        part = self._part(draft, args["part"])
        new = self._copy(draft)
        new["parts"] = [p for p in new["parts"] if p["id"] != part["id"]]
        return "ok", (f"Removed {part['id']} ({part['role']}, {part['material']}, {kind(part)}). "
                      f"{_count(len(new['parts']), 'part')} remain."), {"removed": part}, new

    def _rename_part(self, args, draft):
        self._part(draft, args["part"])
        if args["new_id"] == args["part"]:
            raise ToolError("new_id is the part's current id")
        self._new_id(draft, args["new_id"])
        new = self._copy(draft)
        part = self._part(new, args["part"])
        part["id"] = args["new_id"]
        return "ok", f"Renamed {args['part']} to {args['new_id']}.", {"part": args["part"], "new_id": args["new_id"]}, new

    # -- check --
    def _check_model(self, args, draft):
        report = check_draft(draft, self.service)
        problems, warnings, kernel = report["problems"], report["warnings"], report["kernel"]
        lines = [f"check_model on draft revision {draft['revision']} ({_count(len(draft['parts']), 'part')}): "
                 f"{len(problems)} problem{'' if len(problems) == 1 else 's'}, {len(warnings)} warning"
                 f"{'' if len(warnings) == 1 else 's'}."]
        lines += [f"- problem: {p}" for p in problems[:12]]
        lines += [f"- warning: {w}" for w in warnings[:8]]
        lines += [f"- note: {n}" for n in report["notes"][:8]]
        if warnings:
            lines.append(f"Overlap warnings: {OVERLAP_NOTE}.")
        if kernel["ran"]:
            if kernel["refused"]:
                lines.append(f"CAD kernel build refused the model: {kernel['refused']}")
            else:
                lines.append("CAD kernel built every part:")
                lines += [f"- {r['id']}: volume {fmt(r['volume_mm3'], 6)} mm3, {_bounds_text(r['bounds_mm'])}"
                          for r in kernel["parts"]]
        else:
            lines.append(f"Only the pure-Python checks ran: {kernel['reason']}.")
        lines.append(NOTHING_SOLVED)
        return "ok", "\n".join(lines), report, None

    # -- draft -> HARP scene request (SOL-004) --
    def lower(self, args, draft=None):
        """`scene_lowering.lower_draft` of the current draft with tool-shaped arguments.

        `args` must already satisfy the `lower_to_harp_scene` parameters. Returns the lowering
        reply (status `prepared_not_started`, request, material table, voxel report) plus the
        model id and draft revision. Raises ToolError for a port that names no conductor of the
        draft, `scene_lowering.LoweringError` for a draft that cannot be lowered, and
        `service.GeometryKernelUnavailable` when the CAD kernel is absent.
        """
        from . import scene_lowering
        from .harp_scene import LumpedPort
        from .service import GeometryKernelUnavailable

        draft = self.draft() if draft is None else draft
        for key in ("positive_part", "negative_part"):
            part = self._part(draft, args[key])
            if part["role"] != "conductor":
                raise ToolError(f"{key} {part['id']} is a {part['role']} part; a port joins two conductor parts")
        if args["positive_part"] == args["negative_part"]:
            raise ToolError("positive_part and negative_part must be two different conductor parts")
        if list(args["start_mm"]) == list(args["end_mm"]):
            raise ToolError("start_mm and end_mm must be different points")
        frequencies = [float(f) for f in args["frequencies_ghz"]]
        if any(b <= a for a, b in zip(frequencies, frequencies[1:])):
            raise ToolError("frequencies_ghz must be strictly increasing")
        available, reason = self.kernel()
        if not available:
            raise GeometryKernelUnavailable(reason)
        port = LumpedPort(args["positive_part"], args["negative_part"], tuple(float(v) for v in args["start_mm"]),
                          tuple(float(v) for v in args["end_mm"]))
        with tempfile.TemporaryDirectory(prefix="geometry-lower-") as folder:
            out = scene_lowering.lower_draft(
                draft, scene_id=f"{self.model_id}-r{draft['revision']}", frequencies_hz=[f * 1e9 for f in frequencies],
                port=port, cell_mm=float(args["cell_mm"]), out_dir=folder, service=self.service,
                allow_pec_conductor_approximation=bool(args.get("allow_pec_approximation", False)))
        if out.get("status") != LOWERING_STATUS:      # the lowering never starts a run; refuse anything else
            raise scene_lowering.LoweringError(f"the lowering returned status {out.get('status')!r}, "
                                               f"not {LOWERING_STATUS}")
        return {**out, "model": self.model_id, "revision": draft["revision"]}

    def _lower_to_harp_scene(self, args, draft):
        from . import scene_lowering
        from .service import GeometryError, GeometryKernelUnavailable
        try:
            out = self.lower(args, draft)
        except GeometryKernelUnavailable as exc:
            return ("unavailable", f"lower_to_harp_scene was not run: the CAD kernel is not available ({exc}). "
                    "Nothing was prepared.", {"status": "unavailable", "reason": str(exc)}, None)
        except (scene_lowering.LoweringError, GeometryError) as exc:
            return ("refused", f"lower_to_harp_scene refused draft revision {draft['revision']}: {exc}",
                    {"status": "refused", "reason": str(exc)[:600]}, None)
        scene = out["request"]["scene"]
        table = out["material_table"]
        cells = {r["id"]: r["cells"] for r in out["voxel_report"]}
        lines = [f"HARP scene request {scene['id']} prepared from draft "
                 f"revision {draft['revision']} at {fmt(args['cell_mm'])} mm cells; it is NOT started and nothing "
                 "is solved.",
                 "Materials: " + ", ".join(f"{r['part_id']} {r['material_id']} ({r['scene_representation']})"
                                           for r in table["parts"]) + "."]
        if table["pec_approximated_parts"]:
            lines.append("Modelled as PEC (recorded approximation): " + ", ".join(table["pec_approximated_parts"])
                         + ".")
        lines.append("Cells per part: " + ", ".join(f"{k} {v}" for k, v in cells.items()) + ".")
        result = {"status": LOWERING_STATUS, "revision": draft["revision"], "physical_qualified": False,
                  "frequencies_ghz": list(args["frequencies_ghz"]), "cell_mm": args["cell_mm"],
                  "material_table": table, "cells": cells, "limitations": out["limitations"]}
        return "ok", "\n".join(lines), result, None


def _moved(shape, by):
    """`shape` moved by `by`: primitive coordinates are shifted in place, anything else is wrapped."""
    shape = copy.deepcopy(shape)
    op = shape["op"]
    if op == "box":
        shape["min"] = [shape["min"][i] + by[i] for i in range(3)]
    elif op == "cylinder":
        shape["base"] = [shape["base"][i] + by[i] for i in range(3)]
    elif op == "sphere":
        shape["center"] = [shape["center"][i] + by[i] for i in range(3)]
    elif op == "prism":
        shape["points"] = [[p[0] + by[0], p[1] + by[1]] for p in shape["points"]]
        shape["z0"] = shape["z0"] + by[2]
    elif op == "wire":
        shape["points"] = [[p[i] + by[i] for i in range(3)] for p in shape["points"]]
    elif op == "translate":
        shape["by"] = [shape["by"][i] + by[i] for i in range(3)]
    else:
        shape = translate(shape, by)
    return shape


def _wire_problem(shape):
    """Why the kernel would refuse this wire (a bend sharper than about 160 degrees), or None."""
    points = shape["points"]
    for a, b, c in zip(points, points[1:], points[2:]):
        d1 = [b[i] - a[i] for i in range(3)]
        d2 = [c[i] - b[i] for i in range(3)]
        n1, n2 = math.sqrt(sum(v * v for v in d1)), math.sqrt(sum(v * v for v in d2))
        if n1 <= 0 or n2 <= 0:
            return "a wire has a zero-length segment"
        if sum(d1[i] * d2[i] for i in range(3)) / (n1 * n2) < -0.95:
            return f"the wire bends sharper than about 160 degrees at {_vec(b)} mm; the kernel refuses that"
    return None


def check_draft(draft, service=None):
    """Checks of a draft: pure-Python always; a kernel build in a temporary folder when available.

    Returns {problems, warnings, notes, parts, kernel: {ran, available, reason, refused, parts}}.
    Each document-local material in use is a note, not a problem.
    Bounding-box overlaps of parts of different material are warnings, never problems.
    """
    problems, warnings, rows = [], [], []
    local = draft.get("local_materials") or {}
    used = dict.fromkeys(p["material"] for p in draft["parts"])
    notes = [drafts.local_text(m, local[m]) + "; its numbers are the imported document's own" for m in used
             if m in local]
    seen = set()
    for part in draft["parts"]:
        ident = part.get("id")
        if ident in seen:
            problems.append(f"duplicate part id {ident!r}")
        seen.add(ident)
        try:
            check_shape(part["shape"], str(ident))
            b = bounds(part["shape"])
        except ModelError as exc:
            problems.append(str(exc))
            continue
        problem = drafts.role_problem(part["role"], part["material"], local)
        if problem:
            problems.append(f"{ident}: {problem}")
        if part["shape"]["op"] == "wire":
            problem = _wire_problem(part["shape"])
            if problem:
                problems.append(f"{ident}: {problem}")
        if b is None:
            warnings.append(f"{ident}: its bounding boxes do not overlap, so the intersection holds no material")
        rows.append({"id": ident, "material": part["material"], "bounds_mm": _round(b)})
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["material"] == b["material"] or a["bounds_mm"] is None or b["bounds_mm"] is None:
                continue
            overlap = [min(a["bounds_mm"][k + 3], b["bounds_mm"][k + 3]) - max(a["bounds_mm"][k], b["bounds_mm"][k])
                       for k in range(3)]
            if all(o > 1e-9 for o in overlap):
                warnings.append(f"bounding boxes of {a['id']} ({a['material']}) and {b['id']} ({b['material']}) "
                                f"overlap by {fmt(overlap[0])} x {fmt(overlap[1])} x {fmt(overlap[2])} mm")
    if not draft["parts"]:
        problems.append("the model has no parts")
    kernel = {"ran": False, "available": False, "reason": "", "refused": None, "parts": []}
    if service is None:
        from .service import GeometryService
        service = GeometryService()
    try:
        available = bool(service.available())
    except Exception as exc:
        available, kernel["reason"] = False, f"the geometry interpreter could not be located ({type(exc).__name__})"
    kernel["available"] = available
    if not available:
        if not kernel["reason"]:
            from .service import INSTALL_HINT
            kernel["reason"] = "no interpreter with usd_brep was found (" + INSTALL_HINT + ")"
    elif problems:
        kernel["reason"] = "the kernel build was not started because the pure-Python checks found problems"
    else:
        from .service import GeometryError, GeometryKernelUnavailable
        kernel["ran"] = True
        try:
            with tempfile.TemporaryDirectory(prefix="geometry-check-") as folder:
                built = service.build(drafts.export(draft), folder, chord_mm=0.1, angle_deg=20.0)
                kernel["parts"] = [{"id": p["id"], "volume_mm3": p["volume_mm3"],
                                    "bounds_mm": _round(p["bounds_mm"][0] + p["bounds_mm"][1]),
                                    "faces": p["faces"]} for p in built.parts]
        except GeometryKernelUnavailable as exc:
            kernel.update(ran=False, available=False, reason=f"the kernel could not be started ({exc})")
        except (GeometryError, ModelError, OSError) as exc:
            kernel["refused"] = str(exc)[:600]
        except Exception as exc:              # a kernel failure is a check result, never a tool failure
            kernel["refused"] = f"{type(exc).__name__}: {str(exc)[:500]}"
    return {"problems": problems, "warnings": warnings, "notes": notes, "parts": rows, "kernel": kernel,
            "overlap_note": OVERLAP_NOTE}
