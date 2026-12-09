"""Typed tool surface for the Board Studio assistant (WBA1).

The Rust host owns the conversation and the model call. This module owns the
tools the model may use: their definitions (``tool_definitions``) and their
execution (``Toolbox.call``). Every tool is a thin wrapper over an existing
service function (selection details, the edit engine's plan and check, revision
comparison). No tool accepts an edit or writes a revision: acceptance is a user
action in the page through ``edit-accept``.

Schemas are sent to a local model as ORDERED TEXT (``ordered_text``): the
host's JSON serializer sorts object keys, while a local model's output grammar
follows the schema's key order. Property order is the order declared here.

Every result carries a short model-readable ``summary`` (at most
``SUMMARY_LIMIT`` characters, ``PLAN_SUMMARY_LIMIT`` for a successful ``plan_``
tool; numbers with units) and the full structured ``result``. Bad arguments
come back as results the model can act on (``status: invalid_arguments`` with
what was wrong and what is allowed), never as exceptions. No network connection
or solver process is opened here; edit plans and checks may run the local
``kicad-cli`` exactly as the edit engine does.

A ``plan_`` result is written to stand as the answer: candidate id and that
nothing is applied until the user accepts, what was reached and what limited
the rest, the clearance checks, KiCad's DRC verdict (the plan's own KiCad
pass), and one row per segment or edge. ``summary_stands_alone`` says whether
it does (plan succeeded, candidate admissible, DRC not failed, text not cut).
With the ``finish`` feature the step schema lets the model end its turn on such
a result (``"finish": true`` beside the plan call); the host decides.
"""
from __future__ import annotations

from collections import OrderedDict
import difflib
import json
import math
import re
import time
from types import SimpleNamespace

from shapely.geometry import LineString

from . import checks, coplanar, region as R
from .editing import EditRefused
from .impedance import line_estimate, representative, segment_estimate, segment_profiles, width_for
from .objects import components as component_rows, vias as via_rows
from .placement import straight_edges
from .revisions import RevisionError
from . import geom
from . import brep, materials as board_materials
from . import ports as port_objects

TOOLS_SCHEMA = "metaclaw.board-assistant-tools/1"
RESULT_SCHEMA = "metaclaw.board-assistant-result/1"
SUMMARY_LIMIT = 1200
PLAN_SUMMARY_LIMIT = 2400        # a successful plan_ summary is the answer the user reads
ROW_BLOCK_LIMIT = 880            # legend and rows of a plan use the long wording while they fit this
FEATURES = ("finish",)           # optional surface features a host may ask for in assistant-tools
CANDIDATE_ID = re.compile(r"[a-f0-9]{16}\Z")
REVISION_ID = re.compile(r"r[0-9]{4}\Z")
SELECTION_KINDS = ("net", "track", "component", "via", "block")
NOT_APPLIED = "NOT applied: nothing is applied until you press Accept in Edit review"
FINISH_ARG = {"type": "boolean", "description": "true: end your turn with this tool's result summary as the "
              "answer when the plan succeeds"}
ESTIMATE_NOTE = "Z0 values are analytical line-model estimates, not field solves"
MATERIAL_CATEGORIES = ("dielectric", "conductor", "magnetic", "vacuum")    # metaclaw_core.materials.CATEGORIES
PART_KINDS = ("copper", "dielectric", "via")
FRAME_NOTE = "mm; x as KiCad, y = minus KiCad y, z up from the bottom face of the lowest copper"
MODEL_LEGEND = ("line model per segment: GCPW = grounded coplanar waveguide (same-layer ground on both sides "
                "within 3 h; gaps left|right in mm), MS = microstrip, SL = stripline")


# ---- ordered text --------------------------------------------------------------

def ordered_text(value):
    """Compact JSON text with object keys in their declared (insertion) order.

    Deterministic for the JSON types used in schemas; anything else is refused
    rather than guessed (a set has no declared order).
    """
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(str(k), ensure_ascii=True) + ":" + ordered_text(v)
                              for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(ordered_text(v) for v in value) + "]"
    if value is None or isinstance(value, (bool, str)):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Schemas hold finite numbers only")
        return json.dumps(value)
    raise TypeError(f"Cannot render {type(value).__name__} as ordered schema text")


# ---- tool definitions ------------------------------------------------------------

def _string(description, **extra):
    return {"type": "string", "description": description, **extra}


def _number(description, low, high):
    return {"type": "number", "description": description, "minimum": low, "maximum": high}


CANDIDATE_ARG = _string("Candidate id returned by a plan_ tool (16 hex characters). "
                        "Omit it to use the most recent candidate planned on this board.",
                        pattern="^[a-f0-9]{16}$")
SEGMENTS_ARG = {"type": "array", "description": "Optional: only these track segment ids (full ids or their "
                "first 8 characters, as shown in earlier results and in the selection). Omit to edit every segment "
                "of the net on the layer; when one track segment is selected and the user means that segment, "
                "pass its id here.",
                "items": {"type": "string", "minLength": 8, "maxLength": 64}, "minItems": 1, "maxItems": 200}
ZONES_ARG = {"type": "string", "description": "refill (default): KiCad re-pours the ground copper around the edit, "
             "so ground pours do not block it. fixed: existing pours stay as they are and count as obstacles.",
             "enum": ["refill", "fixed"]}


def tool_definitions(layers, finish=False):
    """Tool rows for a board whose copper layers are ``layers`` (enums use the board's own names).

    With ``finish`` every row says whether a step may end the turn on its result
    (``finish``: true exactly for the tools that produce a candidate).
    """
    layer = lambda d: _string(d, enum=list(layers))
    net = _string("Net name exactly as on the board, e.g. from list_nets. Omit it to use the net selected in "
                  "the page.", minLength=1, maxLength=200)
    rows = [
        ("describe_selection",
         "Describe what the user has selected in the page (a net, a track segment, a component or a via): "
         "layers, track widths, length, reference plane and the estimated impedance (Z0) of each width. "
         "Call this first when the request says it, this trace or the selected object.",
         [], [], False),
        ("list_nets",
         "List signal nets with their copper layers, number of track segments, routed length and track widths. "
         "Use it to find a net by name or the longest trace on a layer.",
         [("name_contains", _string("Optional: only nets whose name contains this text (case-insensitive).",
                                     maxLength=200)),
          ("layer", layer("Optional: only nets with tracks on this copper layer.")),
          ("sort", _string("length (default, longest first) or name.", enum=["length", "name"])),
          ("limit", {"type": "integer", "description": "Maximum rows, default 20.", "minimum": 1,
                     "maximum": 50})], [], False),
        ("list_components",
         "List components (footprints) with reference, value, side, position in mm and pad count.",
         [("reference_prefix", _string("Optional: only references starting with this text, e.g. U, J, C.",
                                        maxLength=50)),
          ("value_contains", _string("Optional: only values containing this text (case-insensitive).",
                                      maxLength=200)),
          ("side", _string("Optional: F (top) or B (bottom).", enum=["F", "B"])),
          ("limit", {"type": "integer", "description": "Maximum rows, default 20.", "minimum": 1,
                     "maximum": 50})], [], False),
        ("net_line_details",
         "Line details of one net on its layers: track widths, segment ids and lengths, the reference plane, "
         "substrate height and permittivity, and the estimated Z0 of each width. With target_ohm it also gives "
         "the width the line model needs for that impedance. Changes nothing.",
         [("net", net), ("layer", layer("Optional: one copper layer. Default: every layer of the net when net is "
                                        "given; the selected layer when net is omitted.")),
          ("target_ohm", _number("Optional: impedance in ohm to compute the required width for.", 1, 500))],
         [], False),
        ("plan_impedance_target",
         "Plan widening or narrowing the net's track segments on ONE layer toward a target impedance, "
         "as close as the board's clearance rules allow (segments of the net on other layers are not changed; "
         "the result says so). Each segment gets the widest legal width up to the "
         "width the target needs; a segment that cannot reach it is limited by a named neighbour. Returns a "
         "candidate id and per-segment old and new width and Z0. Nothing is applied: the user accepts it in the page.",
         [("target_ohm", _number("Target characteristic impedance in ohm, e.g. 50.", 1, 500)),
          ("net", net), ("layer", layer("Copper layer of the tracks to change. Omit it to use the selected "
                                        "layer, or the net's only layer.")),
          ("segments", SEGMENTS_ARG), ("zones", ZONES_ARG)], ["target_ohm"], True),
        ("plan_track_width",
         "Plan setting the net's track segments on one layer to one width in mm. Every change is checked against "
         "the clearance rules. Returns a candidate id and the checks; nothing is applied.",
         [("width_mm", _number("New track width in mm.", 0.05, 10)), ("net", net),
          ("layer", layer("Copper layer of the tracks to change. Omit it to use the selected layer.")),
          ("segments", SEGMENTS_ARG), ("zones", ZONES_ARG)], ["width_mm"], True),
        ("plan_mounting_holes_per_edge",
         "Plan one mounting (screw) hole on each straight edge of the board outline (the board's edge count is "
         "in the context). Each hole is placed where it clears components, copper, pads, other holes, "
         "silkscreen and the board edge by the rules, and moves further in from the edge when needed. "
         "An edge with no legal position is refused with the reason. Returns a candidate id and per edge the "
         "position and the smallest clearance; nothing is applied.",
         [("hole", _string("Screw size the user asked for, e.g. M3. Only M3 (KiCad MountingHole_3.2mm_M3, 3.2 mm "
                           "drill) exists; pass the size as asked, and any other size is refused with the reason.",
                           minLength=1, maxLength=20)),
          ("plated", {"type": "boolean", "description": "false (default): non-plated hole. true: plated pad "
                      "bonded to the ground net."}),
          ("edges", {"type": "array", "description": "Optional: only these outline edge indices (0-based). "
                     "Omit for every edge.", "items": {"type": "integer", "minimum": 0, "maximum": 999},
                     "minItems": 1, "maxItems": 64}),
          ("max_inset_mm", _number("How much further than the minimum inset a hole may move in from its edge "
                                   "to find a legal position, in mm; default 15.", 0, 50))], [], True),
        ("check_candidate",
         "Give KiCad's own design rule check (DRC) comparison of a planned candidate with the board it was "
         "planned from. A plan_ result already carries it; KiCad runs here only if the plan could not run it. "
         "Passes when the candidate adds no new violation.",
         [("candidate", CANDIDATE_ARG)], [], False),
        ("explain_limits",
         "Explain in plain terms, for a planned candidate, where and why the request was not fully met: which "
         "segment stopped short of the target impedance and which neighbour and rule stopped it, which edge "
         "has no hole or the tightest one, and any failed check.",
         [("candidate", CANDIDATE_ARG)], [], False),
        ("list_revisions",
         "List the board's accepted revisions (r0000 is the opened board) and which one is current (head).",
         [], [], False),
        ("compare_revisions",
         "Compare two accepted revisions: which tracks, holes, footprints and zones were added, removed or "
         "modified, with widths and positions.",
         [("a", _string("Earlier revision id, e.g. r0000. Default: the parent of b.", pattern="^r[0-9]{4}$")),
          ("b", _string("Later revision id. Default: the current head.", pattern="^r[0-9]{4}$"))], [], False),
        ("list_materials",
         "List the board's stackup layers with thickness, the file's material text, eps_r, loss tangent, the "
         "shared catalogue material the text resolves to and any difference from it. With catalogue true (or a "
         "category or name_contains filter) list the shared material catalogue instead. Changes nothing.",
         [("catalogue", {"type": "boolean", "description": "Optional: true lists the shared material catalogue "
                         "instead of the board's stack."}),
          ("category", _string("Optional: only catalogue materials of this category.", enum=list(MATERIAL_CATEGORIES))),
          ("name_contains", _string("Optional: only catalogue materials whose id, name or alias contains this text "
                                    "(case-insensitive).", maxLength=100))], [], False),
        ("list_parts",
         "List the board's named solid parts: one copper part per net and copper layer, one per dielectric layer "
         "and one per via barrel, with id, net, layer, material, bounds in mm and area in mm2. Changes nothing.",
         [("net", _string("Optional: only parts of this net, exactly as on the board.", minLength=1, maxLength=200)),
          ("layer", _string("Optional: only parts on this layer: a copper layer name such as F.Cu, or a dielectric "
                            "layer name from list_materials.", minLength=1, maxLength=100)),
          ("kind", _string("Optional: copper, dielectric or via.", enum=list(PART_KINDS))),
          ("limit", {"type": "integer", "description": "Maximum rows, default 20.", "minimum": 1,
                     "maximum": 50})], [], False),
        ("describe_part",
         "Describe one named part by its id from list_parts, or by net and copper layer: what it is, its material "
         "with numbers and units and where they come from (board file or catalogue), bounds, area, thickness, z "
         "range, the net's segment count on that layer and the board objects it was built from. Changes nothing.",
         [("id", _string("Part id from list_parts, e.g. cu.F.Cu.RF.", minLength=1, maxLength=64)),
          ("net", _string("Net name, with layer, instead of id.", minLength=1, maxLength=200)),
          ("layer", _string("Copper layer name, with net, instead of id.", minLength=1, maxLength=100))], [], False),
        # WEB-041: explicit 50-ohm port objects. The analytical estimate and HARP use a net's ports instead of its pads.
        ("list_ports",
         "List the board's placed 50-ohm ports: name, net, copper layer, position in mm, width, reference net and "
         "layer, and whether the service can use each one (with the reason when it cannot). Changes nothing.",
         [], [], False),
        ("plan_add_port",
         "Plan placing one lumped 50-ohm port on a track end (or another copper point without a pad) of a signal "
         "net, referenced to ground copper on another layer. A point near a track end snaps to it; the width is the "
         "track's unless given; the layer is the one with signal copper there and the reference the board's ground "
         "on the nearest other layer. The analytical estimate and HARP use the net's ports instead of component pads "
         "(HARP needs exactly two). Returns a candidate id and the port checks; nothing is applied.",
         [("x_mm", _number("x in mm.", -100000, 100000)),
          ("y_mm", _number("y in mm.", -100000, 100000)),
          ("name", _string("Name.", maxLength=32)),
          ("width_mm", _number("Width mm.", 0.05, 100))], ["x_mm", "y_mm"], True),
        ("plan_edit_port",
         "Plan renaming one placed port (by its name or id from list_ports); to move a port, remove it and add it "
         "again. Returns a candidate id and the port checks; nothing is applied.",
         [("port", _string("Name or id.", minLength=1, maxLength=64)),
          ("name", _string("New name.", maxLength=32))], ["port", "name"], True),
        ("plan_remove_port",
         "Plan removing one placed port (by its name or id from list_ports). Returns a candidate id; nothing is "
         "applied.",
         [("port", _string("Name or id.", minLength=1, maxLength=64))], ["port"], True),
    ]
    tools = []
    for name, description, props, required, produces in rows:
        schema = {"type": "object", "properties": {k: v for k, v in props}, "required": list(required),
                  "additionalProperties": False}
        row = {"name": name, "description": description, "parameters": schema,
               "parameters_text": ordered_text(schema), "produces_candidate": produces}
        if finish:
            row["finish"] = bool(produces)
        tools.append(row)
    return tools


def step_schema(tools, finish=False):
    """Output schema for one model step: call exactly one tool, or reply to the user.

    ``tool`` comes first so the grammar commits to a branch before writing
    its arguments; a reply carries ``message`` only. With ``finish`` the branch
    of each tool that produces a candidate also allows the optional boolean
    ``finish`` after ``arguments``.
    """
    branches = []
    for t in tools:
        props = {"tool": {"type": "string", "enum": [t["name"]]}, "arguments": t["parameters"]}
        if finish and t["produces_candidate"]:
            props["finish"] = dict(FINISH_ARG)
        branches.append({"type": "object", "properties": props, "required": ["tool", "arguments"],
                         "additionalProperties": False})
    branches.append({"type": "object", "properties": {"tool": {"type": "string", "enum": ["reply"]},
                                                      "message": {"type": "string", "maxLength": 2000}},
                     "required": ["tool", "message"], "additionalProperties": False})
    return {"anyOf": branches}


GUIDANCE = (
    "You edit a KiCad printed circuit board only through the tools listed below. You never write the board "
    "file. Each step, answer with exactly one JSON object: either {\"tool\": <name>, \"arguments\": {...}} to "
    "call a tool, or {\"tool\": \"reply\", \"message\": <text>} to answer the user and end your turn. "
    "Tool results arrive as messages starting with TOOL RESULT. Rules: (1) Use the selection and board "
    "context; when the user says it or this trace, the selected net and layer are meant, and you may omit net "
    "and layer. When one track segment is selected and the user means that segment, pass its id in segments; "
    "without segments a plan changes every segment of the net on the layer. A plan changes one layer: when "
    "the context says the net also has segments on another layer and the user asks for the whole net or every "
    "trace of it, one plan does not do that, so say which layer you planned and which remain. "
    "(2) For a change, call the matching plan_ tool once. Its result already holds the clearance "
    "checks and KiCad's DRC verdict: call check_candidate only if the result says KiCad DRC was not run, and "
    "explain_limits only if the user asks why; do not plan the same edit twice. (3) Nothing is applied until "
    "the user presses Accept in the page; say so, and never claim the board was changed. Every candidate is "
    "planned from the current revision: once the user accepts one, any other candidate planned from the same "
    "revision can no longer be accepted and has to be planned again, so when you plan more than one edit in a "
    "turn, say that they are accepted one at a time and the second must be planned again after the first. "
    "(4) When you reply "
    "after a plan, do not retype its rows (the page shows them from the result): state the candidate id, how "
    "many segments or edges succeeded, which are limited or refused and by what, and the DRC verdict, with "
    "numbers and units copied from the result. (5) If no tool can do what was asked, reply with the reason "
    "instead of guessing. "
    "(6) An argument error comes back as a TOOL RESULT saying what was wrong; fix the arguments and call again. "
    "(7) Never substitute a different request: pass sizes and values as the user gave them, and if a tool "
    "cannot do exactly what was asked (another hole size, holes at corners instead of edges), say what it "
    "can do and plan nothing unless the user agrees.")
GUIDANCE_FINISH = (
    " (8) On a plan_ call you may add \"finish\": true beside tool and arguments. The host then ends your turn "
    "with the tool's result summary as the answer if the plan succeeds with a candidate; otherwise you get the "
    "TOOL RESULT and continue. Set it only for a direct edit request that this one call carries out exactly as "
    "the user asked, with the user's own sizes and values. When the user says it, this trace or this net and "
    "a net and layer are selected, the selected net on the selected layer is what was asked (rule 1): a plan "
    "for that layer carries it out exactly, also when the context says the net has segments on another layer, "
    "so set finish; the result names the layers it did not change. "
    "Never set it for a question, for a request you have "
    "to explain, compare or refuse, when rule (7) applies, when more than one tool call is needed, or when the "
    "call covers less or more than the user asked (the whole net or every trace was asked and the net has "
    "segments on another layer; one selected segment was meant and the call has no segments).")


def guidance_text(finish=False):
    """The rules sent to the model; rule (8) only when the host applies the ``finish`` feature."""
    return GUIDANCE + (GUIDANCE_FINISH if finish else "")


# ---- argument validation -------------------------------------------------------

def _type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return {str: "string", list: "array", dict: "object"}.get(type(value), type(value).__name__)


def _allowed(schema):
    kind = schema.get("type")
    if "enum" in schema:
        return "one of " + ", ".join(json.dumps(v) for v in schema["enum"])
    if kind in ("number", "integer"):
        word = "an integer" if kind == "integer" else "a number"
        return f"{word} from {schema.get('minimum', '-inf')} to {schema.get('maximum', 'inf')}"
    if kind == "string":
        extra = f" matching {schema['pattern']}" if "pattern" in schema else ""
        return f"a string{extra}"
    if kind == "array":
        return f"a list of {_allowed(schema.get('items', {}))}"
    return f"a {kind}"


def validate(schema, value, path="arguments"):
    """Errors (strings saying what was wrong and what is allowed) for ``value`` against ``schema``."""
    kind = schema.get("type")
    errors = []
    ok_type = {"object": isinstance(value, dict), "array": isinstance(value, list),
               "string": isinstance(value, str), "boolean": isinstance(value, bool),
               "integer": type(value) is int,
               "number": type(value) in (int, float) and math.isfinite(value)}.get(kind, True)
    if not ok_type:
        return [f"{path} must be {_allowed(schema)}; got {_type_name(value)} {json.dumps(value)[:60]}"]
    if kind == "object":
        props = schema.get("properties", {})
        extra = [k for k in value if k not in props]
        if extra and schema.get("additionalProperties") is False:
            allowed = ", ".join(props) or "no arguments"
            errors.append(f"{path} has unknown field(s) {', '.join(extra)}; allowed: {allowed}")
        for key in schema.get("required", []):
            if value.get(key) is None:
                errors.append(f"{path}.{key} is required: {_allowed(props[key])}")
        for key, sub in props.items():
            if value.get(key) is not None:
                errors += validate(sub, value[key], f"{path}.{key}")
    elif kind == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10**9):
            errors.append(f"{path} must have {schema.get('minItems', 0)} to {schema.get('maxItems')} items")
        for i, item in enumerate(value[:200]):
            errors += validate(schema.get("items", {}), item, f"{path}[{i}]")
    elif kind in ("number", "integer"):
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            errors.append(f"{path} must be {_allowed(schema)}; got {value}")
    elif kind == "string":
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path} must be {_allowed(schema)}; got {json.dumps(value)[:60]}")
        elif not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 10**9):
            errors.append(f"{path} must have {schema.get('minLength', 0)} to {schema.get('maxLength')} characters")
        elif "pattern" in schema and not re.fullmatch(schema["pattern"].strip("^$"), value):
            errors.append(f"{path} must match {schema['pattern']}; got {json.dumps(value)[:60]}")
    elif "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} must be {_allowed(schema)}")
    return errors


def allowed_text(schema):
    """One line naming each argument, what it accepts and whether it is required."""
    props, required = schema.get("properties", {}), set(schema.get("required", []))
    if not props:
        return "none (pass an empty object)"
    return "; ".join(f"{k} ({'required' if k in required else 'optional'}): {_allowed(v)}" for k, v in props.items())


class ToolError(ValueError):
    """An argument the model can correct; becomes an ``invalid_arguments`` result."""


# ---- formatting helpers ----------------------------------------------------------

def _f(value, digits=3):
    if value is None:
        return "n/a"
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _span(values, digits=3):
    """One value, or low-high when the values differ at the shown precision."""
    low, high = _f(min(values), digits), _f(max(values), digits)
    return low if low == high else f"{low}-{high}"


def _short(identity):
    return (identity or "")[:8]


def short_ids(ids, minimum=8):
    """Shortest prefix (at least ``minimum`` characters) that is unique among ``ids``."""
    ids = list(ids)
    out = {}
    for identity in ids:
        n = minimum
        while n < len(identity) and any(o != identity and o.startswith(identity[:n]) for o in ids):
            n += 1
        out[identity] = identity[:n]
    return out


def _near(nearest):
    if not nearest:
        return "nothing nearby"
    return nearest.get("label") or f"{nearest.get('kind')} {_short(nearest.get('id'))}"


_COMPACT_REASON = {"one_side": "MS1", "unequal_gaps": "MSu", "wide_gaps": "MSw"}
_COMPACT_LEGEND = (("MS1", "ground on one side only"), ("MSu", "unequal gaps"), ("MSw", "gaps too wide for GCPW"))


def _compact_model(row):
    """:func:`coplanar.short` with the commonest microstrip reasons as one-token codes (MS1, MSu, MSw)."""
    if row["model"] == coplanar.MICROSTRIP and row.get("model_reason") in _COMPACT_REASON:
        return _COMPACT_REASON[row["model_reason"]]
    return coplanar.short(row)


def clip(text, limit=SUMMARY_LIMIT):
    """Cut ``text`` at a line boundary to at most ``limit`` characters, saying so."""
    if len(text) <= limit:
        return text
    note = "\n[... more rows in the structured result]"
    lines, out = text.split("\n"), []
    for line in lines:
        if len("\n".join(out + [line])) + len(note) > limit:
            break
        out.append(line)
    if not out:
        return text[:limit - 3] + "..."
    return "\n".join(out) + note


def _tightest(rows):
    """The measured check with the least slack (gap minus rule)."""
    best = None
    for r in rows:
        if r.get("measured_mm") is None or r.get("rule_mm") is None:
            continue
        slack = r["measured_mm"] - r["rule_mm"]
        if best is None or slack < best[0]:
            best = (slack, r)
    return best[1] if best else None


# ---- the toolbox -------------------------------------------------------------------

class Toolbox:
    """Tools bound to one service board (``service.App`` with its ``editor``)."""

    def __init__(self, app):
        self.app, self.editor = app, app.editor
        self._objects = OrderedDict()
        self._timing, self._clock = None, None
        self._hold = []               # why this call's plan summary cannot stand as the answer
        self._parts = OrderedDict()   # revision -> the named-parts index (brep.board_model)

    # -- board state at the current head revision --
    def head(self):
        return self.editor.store.head()

    def board(self, revision=None):
        return self.editor.board(revision or self.head())

    def _cached(self, cache, key, make, size=16):
        if key not in cache:
            cache[key] = make()
            while len(cache) > size:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def region(self, net, revision=None):
        """The edit engine's region of ``net`` (one per revision and net, shared with its plans)."""
        return self.editor.region(revision or self.head(), net)

    def scene(self, revision=None):
        """The edit engine's measured scene of ``revision`` (shared with its plans)."""
        revision = revision or self.head()
        board = self.board(revision)
        return self.editor.scene(revision, checks.design_rules(self.editor.store.original), R.guess_reference(board))

    def profiles(self, net, layer, revision=None):
        """{track uuid: same-layer ground profile} of ``net`` on ``layer`` (shared with the engine's plans)."""
        revision = revision or self.head()
        return self.editor.profiles(revision, checks.design_rules(self.editor.store.original),
                                    R.guess_reference(self.board(revision)), net, layer)

    def objects(self, revision=None):
        revision = revision or self.head()
        board = self.board(revision)
        return self._cached(self._objects, revision, lambda: (component_rows(board), via_rows(board)), 4)

    # -- selection --
    def selection(self, value):
        """Validate the page's selection {kind, id, layer?} against the head revision."""
        if value in (None, {}):
            return {"kind": None, "valid": True, "problems": [], "text": "Nothing is selected in the page."}
        problems = []
        if not isinstance(value, dict):
            return {"kind": None, "valid": False, "problems": ["selection must be an object {kind, id, layer?}"],
                    "text": "The page sent an unreadable selection."}
        extra = set(value) - {"kind", "id", "layer"}
        if extra:
            problems.append("selection has unknown field(s) " + ", ".join(sorted(extra)))
        kind, identity, layer = value.get("kind"), value.get("id"), value.get("layer")
        out = {"kind": kind, "id": identity, "layer": layer, "net": None}
        if kind not in SELECTION_KINDS:
            problems.append(f"selection kind must be one of {', '.join(SELECTION_KINDS)}")
        if not isinstance(identity, str) or not identity or len(identity) > 4096:
            problems.append("selection id must be a nonempty string")
        board = self.board()
        if layer is not None and layer not in board.copper_layers:
            problems.append(f"selection layer {layer!r} is not a copper layer of this board "
                            f"({', '.join(board.copper_layers)})")
        if not problems:
            if kind == "net":
                if identity not in board.nets() or not identity:
                    problems.append(f"selected net {identity!r} is not on this board")
                else:
                    out["net"] = identity
                    out["net_layers"] = self._net_layers(board, identity)
                    layers = sorted({t.layer for t in board.tracks if t.net == identity})
                    if layer is not None and layer not in layers:
                        problems.append(f"selected net {identity} has no tracks on {layer}"
                                        f" (it has tracks on {', '.join(layers) or 'no layer'})")
            elif kind == "track":
                track = next((t for t in board.tracks if t.uuid == identity), None)
                if track is None:
                    problems.append(f"selected track {identity!r} is not on this board revision")
                else:
                    out["net"] = track.net
                    out["net_layers"] = self._net_layers(board, track.net)
                    out["length_mm"] = round(geom.track_length(track), 6)
                    if layer is not None and layer != track.layer:
                        problems.append(f"selected track {_short(identity)} is on {track.layer}, not {layer}")
                    out["layer"] = track.layer
            elif kind == "component":
                if not any(c["id"] == identity for c in self.objects()[0]):
                    problems.append(f"selected component {identity!r} is not on this board revision")
            elif kind == "via":
                via = next((v for v in self.objects()[1] if v["id"] == identity), None)
                if via is None:
                    problems.append(f"selected via {identity!r} is not on this board revision")
                else:
                    out["net"] = via["net"]
            elif kind == "block":
                if not any(b["id"] == identity for b in self.app.board_json()["inventory"]["blocks"]):
                    problems.append(f"selected block {identity!r} is not on this board")
        out.update(valid=not problems, problems=problems)
        out["text"] = self._selection_text(out)
        return out

    def _selection_text(self, sel):
        if not sel["valid"]:
            return "The page selection is not valid on this board: " + "; ".join(sel["problems"])
        if sel["kind"] in ("net", "track"):
            what = f"net {sel['net']}" + (f" on layer {sel['layer']}" if sel.get("layer") else "")
            rows = sel.get("net_layers") or []
            own = next((r for r in rows if r["layer"] == sel.get("layer")), None)
            rest = [r for r in rows if r is not own]
            count = lambda r: f"{r['segments']} segment{'' if r['segments'] == 1 else 's'}, {_f(r['length_mm'], 2)} mm"
            if sel["kind"] == "track":
                text = (f"Selected in the page: ONE track segment, {_short(sel['id'])} "
                        f"({_f(sel.get('length_mm'), 2)} mm), of {what}")
                if own and own["segments"] > 1:
                    text += f"; the net has {own['segments']} segments on that layer"
                text += "."
            elif own:
                text = f"Selected in the page: {what} ({count(own)})."
            elif rows:
                text = (f"Selected in the page: {what} (no layer chosen; tracks on "
                        + "; ".join(f"{r['layer']}: {count(r)}" for r in rows) + ").")
                rest = []
            else:
                text = f"Selected in the page: {what} (no track segments)."
            if rest:
                text += (" The net also has track segments on " + "; ".join(f"{r['layer']} ({count(r)})" for r in rest)
                         + ", which the selected layer does not include.")
            return text
        return f"Selected in the page: {sel['kind']} {sel['id']}."

    @staticmethod
    def _net_layers(board, net):
        """[{layer, segments, length_mm}] of ``net``'s tracks, in the board's copper-layer order."""
        rows = {}
        for t in board.tracks:
            if t.net == net:
                row = rows.setdefault(t.layer, {"layer": t.layer, "segments": 0, "length_mm": 0.0})
                row["segments"] += 1
                row["length_mm"] += geom.track_length(t)
        order = list(board.copper_layers)
        return [{**rows[l], "length_mm": round(rows[l]["length_mm"], 6)} for l in sorted(rows, key=order.index)]

    def _left_out(self, board, net, layer):
        """(text, rows) naming the net's segments on other layers than ``layer`` ('' and [] when none)."""
        rest = [r for r in self._net_layers(board, net) if r["layer"] != layer]
        text = "; ".join(f"{r['segments']} segment{'' if r['segments'] == 1 else 's'} ({_f(r['length_mm'], 2)} mm) "
                         f"on {r['layer']}" for r in rest)
        return text, rest

    def context(self, selection):
        board = self.board()
        sel = self.selection(selection)
        edges = len(straight_edges(geom.outline(board)))
        x0, y0, x1, y1 = geom.outline(board).bounds
        text = (f"Board {self.app.board.path.name}, current revision {self.head()}. Copper layers: "
                f"{', '.join(board.copper_layers)}. Outline: {edges} straight edges, bounds x {_f(x0, 2)} to "
                f"{_f(x1, 2)} mm, y {_f(y0, 2)} to {_f(y1, 2)} mm. {len(board.footprints)} components, "
                f"{len([n for n in board.nets() if n])} nets; ground/reference nets: "
                f"{', '.join(R.guess_reference(board)) or 'none found'}. KiCad DRC referee: "
                f"{'available' if self.editor.cli else 'not installed'}. {sel['text']}")
        return {"text": text, "selection": sel, "revision": self.head(), "outline_edges": edges,
                "copper_layers": list(board.copper_layers)}

    # -- definitions --
    def definitions(self, payload):
        if set(payload) - {"selection", "features"}:
            raise ToolError("Unknown assistant-tools fields; allowed: selection, features")
        asked = payload.get("features", [])
        if not isinstance(asked, list) or any(not isinstance(f, str) for f in asked):
            raise ToolError("features must be a list of strings")
        applied = [f for f in FEATURES if f in asked]          # unknown names are ignored
        finish = "finish" in applied
        board = self.board()
        tools = tool_definitions(board.copper_layers, finish)
        step = step_schema(tools, finish)
        catalog = "\n".join(f"- {t['name']}: {t['description']}\n  arguments schema: {t['parameters_text']}"
                            for t in tools)
        context = self.context(payload.get("selection"))
        # The host asks for the tools when a turn starts: what a plan on the selected net needs
        # (baseline DRC, scene, the net's region and ground profiles) is computed while the model thinks.
        sel = context["selection"]
        net = sel.get("net") if sel["valid"] else None
        layer = sel.get("layer") if net else None
        if net and not layer:
            layers = sorted({t.layer for t in board.tracks if t.net == net})
            layer = layers[0] if len(layers) == 1 else None
        self.editor.prewarm(net=net, layer=layer)
        return {"ok": True, "schema": TOOLS_SCHEMA, "tools": tools, "step_schema": step,
                "step_schema_text": ordered_text(step), "guidance_text": guidance_text(finish),
                "catalog_text": catalog, "context": context, "summary_limit": SUMMARY_LIMIT,
                "plan_summary_limit": PLAN_SUMMARY_LIMIT, "features": applied, "accepts_edits": False,
                "acceptance": "No tool accepts an edit. The user accepts a candidate in the page (edit-accept)."}

    # -- execution --
    def call(self, payload):
        started = time.perf_counter()
        self._timing, self._clock = None, None
        self._hold = []
        unknown = set(payload) - {"tool", "arguments", "selection"}
        name, args = payload.get("tool"), payload.get("arguments", {})
        tools = {t["name"]: t for t in tool_definitions(self.board().copper_layers)}
        base = {"ok": True, "schema": RESULT_SCHEMA, "tool": name, "arguments": args, "candidate": None,
                "revision": self.head()}
        sel = self.selection(payload.get("selection"))
        base["selection"] = sel

        def answer(status, summary, result=None, candidate=None):
            plan = isinstance(name, str) and name.startswith("plan_") and status == "ok" and bool(candidate)
            text = clip(summary, PLAN_SUMMARY_LIMIT if plan else SUMMARY_LIMIT)
            # The summary can be the answer when the plan succeeded with an admissible candidate, KiCad's
            # DRC did not fail (passed, or kicad-cli is absent and the text says so), nothing was cut, and
            # the plan tool found no reason to leave the answer to the model (``_hold``: the candidate
            # covers more than the selected segment, or its readback differs from the prediction).
            held = list(self._hold) if plan else []
            stands = bool(plan and not held and candidate.get("admissible") is True and text == summary and (
                candidate.get("kicad_drc_passed") is True
                or (candidate.get("kicad_drc_passed") is None and not self.editor.cli)))
            timing = self._timing
            if timing is not None and self._clock is not None:
                # The toolbox's own time around the engine's plan: argument resolution, then the summary.
                now = time.perf_counter()
                extra = {"prepare": self._clock[0] - started, "summary": now - self._clock[1]}
                timing = {**timing, "total_seconds": round(now - started, 3), "phases": [
                    {"phase": row["phase"], "seconds": round(row["seconds"] + extra.get(row["phase"], 0.0), 3)}
                    for row in timing["phases"]]}
            return {**base, "status": status, "summary": text, "result": result, "candidate": candidate,
                    "summary_stands_alone": stands, "summary_held_by": held, "timing": timing}
        if unknown:
            return answer("invalid_request", "The host sent unknown assistant-call fields: "
                          + ", ".join(sorted(unknown)) + "; allowed: tool, arguments, selection.",
                          {"errors": sorted(unknown)})
        if not isinstance(name, str) or name not in tools:
            listed = ", ".join(tools)
            hint = difflib.get_close_matches(name, list(tools), 1) if isinstance(name, str) else []
            return answer("unknown_tool", f"There is no tool {json.dumps(name)[:80]}."
                          + (f" Did you mean {hint[0]}?" if hint else "") + f" Tools: {listed}. "
                          "No tool accepts an edit: the user does that in the page.",
                          {"errors": ["unknown tool"], "tools": list(tools)})
        if args is None:
            args = {}
        errors = validate(tools[name]["parameters"], args)
        if errors:
            return answer("invalid_arguments", f"{name} was not run: " + "; ".join(errors)
                          + ". Allowed arguments: " + allowed_text(tools[name]["parameters"]) + ".",
                          {"errors": errors, "parameters": tools[name]["parameters"]})
        args = {k: v for k, v in args.items() if v is not None}
        try:
            status, summary, result, candidate = getattr(self, "_" + name)(args, sel)
        except ToolError as exc:
            return answer("invalid_arguments", f"{name} was not run: {exc}", {"errors": [str(exc)]})
        except EditRefused as exc:
            return answer("refused", f"{name} was refused by the edit engine: {exc}",
                          {"errors": [str(exc)], "http_status": exc.status})
        return answer(status, summary, result, candidate)

    # -- argument helpers --
    def _net(self, args, sel, board):
        net = args.get("net")
        if net is None:
            if sel.get("net") and sel["valid"]:
                net = sel["net"]
            elif not sel["valid"]:
                raise ToolError("no net was given and the page selection is not valid ("
                                + "; ".join(sel["problems"]) + "); pass net")
            else:
                raise ToolError("no net was given and no net is selected in the page; pass net (see list_nets)")
        nets = [n for n in board.nets() if n]
        if net not in nets:
            close = difflib.get_close_matches(net, nets, 3, 0.5)
            raise ToolError(f"net {net!r} is not on this board" + (f"; closest names: {', '.join(close)}"
                                                                    if close else "; use list_nets"))
        if net in R.guess_reference(board):
            raise ToolError(f"{net} is a ground/reference net; pick a signal net")
        return net

    def _layer(self, args, sel, board, net, required=True, selected=True):
        """(layer, the net's layers). ``selected``: an omitted layer may come from the page selection."""
        layers = sorted({t.layer for t in board.tracks if t.net == net},
                        key=list(board.copper_layers).index)
        layer = args.get("layer")
        if layer is None and selected and sel["valid"] and sel.get("net") == net and sel.get("layer"):
            layer = sel["layer"]
        if layer is None and len(layers) == 1:
            layer = layers[0]
        if layer is None:
            if required:
                raise ToolError(f"layer is required: net {net} has tracks on {', '.join(layers) or 'no layer'}")
            return None, layers
        if layer not in layers:
            raise ToolError(f"net {net} has no tracks on {layer}; it has tracks on {', '.join(layers) or 'no layer'}")
        return layer, layers

    def _segments(self, args, board, net, layer):
        if "segments" not in args:
            return None
        own = [t.uuid for t in board.tracks if t.net == net and t.layer == layer]
        out = []
        for given in args["segments"]:
            matches = [u for u in own if u == given or u.startswith(given)]
            if len(matches) != 1:
                raise ToolError(f"segment {given!r} is {'ambiguous' if matches else 'not a segment of'} "
                                f"{net} on {layer}; its segments are " + ", ".join(_short(u) for u in own))
            out.append(matches[0])
        return list(dict.fromkeys(out))

    def _zones(self, args):
        zones = args.get("zones", "refill")
        if zones == "refill" and not self.editor.cli:
            return "fixed", "kicad-cli is not installed, so ground pours stay fixed and count as obstacles. "
        return zones, ""

    def _candidate(self, args):
        identity = args.get("candidate")
        if identity is None:
            if not self.editor.candidates:
                raise ToolError("no candidate has been planned on this board yet; call a plan_ tool first")
            identity = next(reversed(self.editor.candidates))
        if identity not in self.editor.candidates:
            recent = ", ".join(list(self.editor.candidates)[-4:]) or "none"
            raise ToolError(f"candidate {identity} is unknown or expired; recent candidates: {recent}")
        return identity, self.editor.candidates[identity]["candidate"]

    def _line(self, region, layer, width):
        z0, eps = line_estimate(region, layer, width)
        return round(z0, 3), round(eps, 3)

    def _reference_text(self, region, layer):
        ref = region.ref_of.get(layer) or {}
        if not ref.get("layer"):
            return "no reference plane found under it (estimate assumes the nearest layer)"
        text = f"{ref['kind']} over {ref['layer']}"
        if ref["kind"] == "stripline":
            text = f"stripline between {ref['layer']} and {ref.get('layer_above')}"
        return f"{text}, h {_f(ref['h'])} mm, eps_r {_f(ref['eps_r'], 2)}"

    # -- tools --
    def _describe_selection(self, args, sel):
        if not sel["valid"]:
            return "invalid_selection", sel["text"], {"selection": sel}, None
        if sel["kind"] is None:
            return "ok", ("Nothing is selected in the page. Use list_nets or list_components to find an object, "
                          "or ask the user to select one."), {"selection": sel}, None
        if sel["kind"] in ("net", "track"):
            board = self.board()
            net = sel["net"]
            if net in R.guess_reference(board):
                return "ok", f"The selection is on {net}, a ground/reference net.", {"selection": sel}, None
            prefix = f"Selected track segment {_short(sel['id'])} of net {net}. " if sel["kind"] == "track" else ""
            status, text, result, _ = self._net_line_details({"net": net, **(
                {"layer": sel["layer"]} if sel.get("layer") else {})}, sel, SUMMARY_LIMIT - len(prefix))
            return status, prefix + text, {"selection": sel, **result}, None
        if sel["kind"] == "component":
            c = next(c for c in self.objects()[0] if c["id"] == sel["id"])
            nets = sorted({p["net"] for p in c["pads"] if p["net"]})
            text = (f"Selected component {c['reference']} ({c['value']}, footprint {c['footprint_name']}) on side "
                    f"{c['layer']}, at ({_f(c['position'][0])}, {_f(c['position'][1])}) mm, rotation "
                    f"{_f(c['rotation'], 1)} deg, {len(c['pads'])} pads; nets: {', '.join(nets[:12]) or 'none'}"
                    + (" ..." if len(nets) > 12 else "") + ".")
            return "ok", text, {"selection": sel, "component": c}, None
        if sel["kind"] == "via":
            v = next(v for v in self.objects()[1] if v["id"] == sel["id"])
            text = (f"Selected via {_short(v['id'])} on net {v['net']} at ({_f(v['position'][0])}, "
                    f"{_f(v['position'][1])}) mm, pad {_f(v['pad_size'])} mm, drill {_f(v['drill'])} mm, layers "
                    f"{', '.join(v['layers'])}.")
            return "ok", text, {"selection": sel, "via": v}, None
        block = next(b for b in self.app.board_json()["inventory"]["blocks"] if b["id"] == sel["id"])
        return "ok", f"Selected block {sel['id']} (kind {block.get('kind')}).", {"selection": sel,
                                                                                 "block": block}, None

    def _list_nets(self, args, sel):
        board = self.board()
        ref = set(R.guess_reference(board))
        info = {}
        for t in board.tracks:
            if not t.net or t.net in ref:
                continue
            d = info.setdefault(t.net, {"net": t.net, "layers": set(), "tracks": 0, "length_mm": 0.0,
                                        "widths_mm": set()})
            d["layers"].add(t.layer)
            d["tracks"] += 1
            d["length_mm"] += geom.track_length(t)
            d["widths_mm"].add(t.width)
        rows = list(info.values())
        if "name_contains" in args:
            rows = [r for r in rows if args["name_contains"].lower() in r["net"].lower()]
        if "layer" in args:
            rows = [r for r in rows if args["layer"] in r["layers"]]
        order = list(board.copper_layers)
        for r in rows:
            r["layers"] = sorted(r["layers"], key=order.index)
            r["widths_mm"] = sorted(r["widths_mm"])
            r["length_mm"] = round(r["length_mm"], 3)
        if args.get("sort", "length") == "length":
            rows.sort(key=lambda r: (-r["length_mm"], r["net"]))
        else:
            rows.sort(key=lambda r: r["net"])
        total, rows = len(rows), rows[:args.get("limit", 20)]
        lines = [f"{total} signal nets match" + (f" (showing {len(rows)})" if total > len(rows) else "") + ":"]
        lines += [f"- {r['net']}: {', '.join(r['layers'])}; {r['tracks']} segments, {_f(r['length_mm'], 2)} mm; "
                  f"widths {', '.join(_f(w) for w in r['widths_mm'])} mm" for r in rows]
        return "ok", "\n".join(lines), {"total": total, "nets": rows}, None

    def _list_components(self, args, sel):
        rows = self.objects()[0]
        if "reference_prefix" in args:
            rows = [c for c in rows if (c["reference"] or "").startswith(args["reference_prefix"])]
        if "value_contains" in args:
            rows = [c for c in rows if args["value_contains"].lower() in (c["value"] or "").lower()]
        if "side" in args:
            rows = [c for c in rows if (c["layer"] or "").startswith(args["side"])]
        total = len(rows)
        rows = rows[:args.get("limit", 20)]
        out = [{k: c[k] for k in ("id", "reference", "value", "footprint_name", "layer", "position", "rotation",
                                  "bbox")} | {"pads": len(c["pads"])} for c in rows]
        lines = [f"{total} components match" + (f" (showing {len(rows)})" if total > len(rows) else "") + ":"]
        lines += [f"- {c['reference']} {c['value']} on {c['layer']} at ({_f(c['position'][0], 2)}, "
                  f"{_f(c['position'][1], 2)}) mm, {c['pads']} pads" for c in out]
        return "ok", "\n".join(lines), {"total": total, "components": out}, None

    def _net_line_details(self, args, sel, limit=SUMMARY_LIMIT):
        board = self.board()
        net = self._net(args, sel, board)
        # A net the model names is described on every layer; only "the selection" (no net given)
        # follows the selected layer. Either way the summary names the layers it leaves out.
        layer, layers = self._layer(args, sel, board, net, required=False, selected="net" not in args)
        left_out, other_layers = self._left_out(board, net, layer) if layer else ("", [])
        try:
            region = self.region(net)
        except (KeyError, ValueError) as exc:
            raise ToolError(str(exc).strip("'\"")) from exc
        chosen = [layer] if layer else layers
        # The required width uses the gaps of the edit plan_impedance_target would make by default.
        zones = self._zones({})[0]
        out, lines = [], []
        for l in chosen:
            tracks = [t for t in board.tracks if t.net == net and t.layer == l]
            profiles = self.profiles(net, l)
            segs = []
            for t in tracks:
                est = segment_estimate(region, l, t.width, profiles.get(t.uuid))
                seg = {"segment": t.uuid, "length_mm": round(geom.track_length(t), 6), "width_mm": t.width,
                       "z0_ohm": round(est["z0_ohm"], 3), "eps_eff": round(est["eps_eff"], 3), "model": est["model"],
                       "gap_mm": est["gap_mm"], "gap_used_mm": est["gap_used_mm"], "model_note": est["model_note"],
                       "model_reason": est["model_reason"]}
                if "target_ohm" in args:
                    try:
                        need = width_for(region, l, args["target_ohm"], profile=profiles.get(t.uuid), zones=zones)
                        at = segment_estimate(region, l, need, profiles.get(t.uuid), zones)
                        seg.update(required_width_mm=round(need, 6), required_model=at["model"],
                                   required_gap_mm=at["gap_mm"])
                    except ValueError as exc:
                        seg["required_width_error"] = str(exc)
                segs.append(seg)
            row = {"layer": l, "reference": region.ref_of.get(l), "widths": [], "segments": segs}
            groups = []
            for w in sorted({t.width for t in tracks}):
                group = [s for s in segs if s["width_mm"] == w]
                z0 = representative(group, "z0_ohm")
                first = next(s for s in group if s["z0_ohm"] == z0)
                zs = [s["z0_ohm"] for s in group]
                length = sum(s["length_mm"] for s in group)
                row["widths"].append({"width_mm": w, "z0_ohm": z0, "eps_eff": first["eps_eff"], "segments": len(group),
                                      "length_mm": round(length, 6), "model": first["model"],
                                      "z0_range_ohm": [min(zs), max(zs)], "models": sorted({s["model"] for s in group})})
                groups.append((w, zs, len(group), length))
            needs = [s["required_width_mm"] for s in segs if "required_width_mm" in s]
            target, pours, error = None, "", None
            if "target_ohm" in args:
                errors = [s["required_width_error"] for s in segs if "required_width_error" in s]
                if needs:
                    row["required_width_mm"] = representative([s for s in segs if "required_width_mm" in s],
                                                              "required_width_mm")
                    row["required_width_range_mm"] = [min(needs), max(needs)]
                    row["required_width_zones"] = zones
                    target = (f"{_f(args['target_ohm'], 2)} ohm needs {_span(needs)} mm"
                              + (" by segment" if _span(needs) != _f(needs[0]) else ""))
                    pours = ((" (pours refilled)" if zones == "refill" else " (pours fixed)") if any(
                        s.get("required_model") == coplanar.GCPW for s in segs) else "")
                if errors:
                    row["required_width_error"] = error = errors[0]
            lines.append({"layer": l, "count": len(tracks), "length": sum(geom.track_length(t) for t in tracks),
                          "groups": groups, "target": target, "pours": pours, "error": error, "segs": segs,
                          "names": short_ids(s["segment"] for s in segs), "each": len({_f(n) for n in needs}) > 1})
            out.append(row)

        def layer_text(info, level):
            l = info["layer"]
            if level < 2:
                parts = [f"{_f(w)} mm -> Z0 {_span(zs, 2)} ohm ({n} segments, {_f(length, 2)} mm)"
                         for w, zs, n, length in info["groups"]]
                text = (f"{l}: {self._reference_text(region, l)}; {info['count']} segments, "
                        f"{_f(info['length'], 2)} mm; " + "; ".join(parts) + ".")
            else:
                ref = region.ref_of.get(l) or {}
                over = (f"{coplanar.SHORT.get(ref.get('kind'), ref.get('kind'))} over {ref['layer']} h "
                        f"{_f(ref['h'])} er {_f(ref['eps_r'], 2)}" if ref.get("layer") else "no reference plane")
                parts = [f"{_f(w)}->{_span(zs, 2)} ({n})" for w, zs, n, _ in info["groups"]]
                text = (f"{l}: {over}; {info['count']} segments, {_f(info['length'], 2)} mm; width mm->Z0 ohm "
                        f"(segments): " + ", ".join(parts) + ".")
            if info["target"]:
                text += f" {info['target']}{info['pours']}."
            if info["error"]:
                text += f" {info['error']}."
            return text

        def assemble(level, caps=None):
            terse = level > 0
            scope = "" if not left_out else (f" Only {layer} is listed: the net also has {left_out}."
                                             if level < 2 else f" {layer} only; also {left_out}.")
            head = (f"Net {net} (revision {self.head()}).{scope} " + (
                f"{ESTIMATE_NOTE}; {MODEL_LEGEND}." if not terse else "Z0: closed-form estimates, not field solves; "
                "GCPW = grounded coplanar waveguide (gaps left|right mm), MS = microstrip, SL = stripline."
                if level < 2 else "Z0 closed-form estimates, not field solves; GCPW gaps left|right mm, MS "
                "microstrip (1 side: ground on one side only), SL stripline." if level == 2 else
                "Z0 closed-form estimates, not field solves; GCPW gaps left|right mm, MS microstrip, SL stripline"
                + "".join(f"; {code} = {meaning}" for code, meaning in _COMPACT_LEGEND
                          if any(_compact_model(s) == code for info in lines for s in info["segs"])) + "."))
            rows = [head]
            for k, info in enumerate(lines):
                segs, names, each = info["segs"], info["names"], info["each"]
                cap = (caps or {}).get(k, 12)
                need = lambda s: ("" if not (each and "required_width_mm" in s) else
                                  f" {'' if terse else 'needs '}{_f(s['required_width_mm'])}")
                model = (coplanar.short if level < 2 else
                         (lambda s: coplanar.short(s).replace("(ground 1 side)", "(1 side)")) if level == 2 else
                         _compact_model)
                if terse:
                    label = "Segments (id, length mm, model, Z0 ohm" + (", width needed mm" if each else "") + "): "
                    entries = [f"{names[s['segment']]} {_f(s['length_mm'], 2)} {model(s)} "
                               f"{_f(s['z0_ohm'], 2)}{need(s)}" for s in segs[:cap]]
                else:
                    label = "Segments: "
                    entries = [f"{names[s['segment']]} {_f(s['length_mm'], 2)} mm {model(s)} "
                               f"{_f(s['z0_ohm'], 2)} ohm{need(s)}" for s in segs[:cap]]
                more = "" if len(segs) <= cap else (" ..." if cap == 12 else f" (+{len(segs) - cap} more)")
                rows.append(f"{layer_text(info, level)} {label}{', '.join(entries)}{more}.")
            return "\n".join(rows)
        # Shorter wording first, then fewer segment entries per layer: every layer keeps its
        # line within the summary limit (all entries are in the structured result).
        summary = assemble(0)
        for level in (1, 2, 3):
            if len(summary) <= limit:
                break
            summary = assemble(level)
        caps = {k: min(12, len(info["segs"])) for k, info in enumerate(lines)}
        while len(summary) > limit and max(caps.values(), default=0) > 2:
            widest = max(caps, key=lambda k: (caps[k], -k))      # trim the layer showing the most entries
            caps[widest] -= 1
            summary = assemble(3, caps)
        return "ok", summary, {"net": net, "layers": out, "layers_not_listed": other_layers,
                               "model": ESTIMATE_NOTE, "line_model": MODEL_LEGEND}, None

    def _plan(self, operation, arguments):
        begun = time.perf_counter()
        plan = self.editor.plan({"operation": operation, "arguments": arguments})
        self._timing, self._clock = plan.get("timing"), (begun, time.perf_counter())
        cand = plan["candidate"]
        drc = cand.get("kicad_drc")
        return cand, {"id": cand["id"], "operation": operation, "admissible": cand["admissible"],
                      "summary": cand["summary"], "base": cand["base"],
                      "kicad_drc_passed": None if drc is None else bool(drc["passed"])}

    def _scope(self, board, net, layer, args, sel, count):
        """(sentence, structured scope) saying what a one-layer plan leaves out or adds to the selection.

        A candidate that changes every segment of the net on the layer although the page selection
        is one track segment does not stand as the answer (``_hold``): the model reads the result.
        """
        left_out, rest = self._left_out(board, net, layer)
        parts, scope = [], {"net": net, "layer": layer, "segments_changed": count, "layers_not_changed": rest,
                            "selected_segment": None, "wider_than_selection": False}
        if left_out:
            parts.append(f"Only {layer} is changed: {net} also has {left_out}, which this candidate leaves as "
                         f"{'it is' if sum(r['segments'] for r in rest) == 1 else 'they are'}.")
        if sel["valid"] and sel.get("kind") == "track" and sel.get("net") == net:
            scope["selected_segment"] = sel["id"]
            own = [t.uuid for t in board.tracks if t.net == net and t.layer == layer]
            if "segments" not in args and (len(own) > 1 or sel["id"] not in own):
                scope["wider_than_selection"] = True
                parts.append(f"The page selection is the single segment {_short(sel['id'])}; this candidate covers "
                             f"all {len(own)} segments of {net} on {layer}. To change only the selected segment, plan "
                             f"again with segments [\"{_short(sel['id'])}\"].")
                self._hold.append("the candidate covers every segment of the net on the layer although one track "
                                  "segment is selected")
        return " ".join(parts), scope

    def _planned(self, cand):
        """Sentence 1 of a plan summary: the candidate, its base revision, and that nothing is applied."""
        return f"Candidate {cand['id']} planned from revision {cand['base']}, {NOT_APPLIED}."

    def _drc_sentence(self, cand):
        """KiCad's DRC verdict on a candidate in one sentence (counts before, after, new), or why there is none."""
        drc = cand.get("kicad_drc")
        if drc is None:
            if not self.editor.cli:
                return ("KiCad DRC not run: kicad-cli is not installed; the page can accept only with an "
                        "explicit waiver.")
            why = (self.editor.candidates.get(cand["id"]) or {}).get("drc_error")
            return "KiCad DRC not run" + (f": {why[:160]}" if why else " yet") + " (check_candidate runs it)."
        text = (f"KiCad {drc.get('kicad_version', '')} DRC: {drc['base_count']} violations before, "
                f"{drc['candidate_count']} after, {drc['new_count']} new: ")
        if drc["passed"]:
            return text + "passed."
        return text + "FAILED, so it cannot be accepted. New: " + "; ".join(
            (v.get("description") or v.get("type") or "violation")[:120] for v in drc["new"][:4]) + "."

    def _plan_impedance_target(self, args, sel):
        board = self.board()
        net = self._net(args, sel, board)
        layer, _ = self._layer(args, sel, board, net)
        zones, note = self._zones(args)
        arguments = {"net": net, "layer": layer, "target_ohm": float(args["target_ohm"]), "zones": zones}
        segments = self._segments(args, board, net, layer)
        if segments:
            arguments["segments"] = segments
        cand, ref = self._plan("impedance_target", arguments)
        res = cand["results"]
        region = self.region(net, cand["base"])
        segs = res["segments"]
        scope_text, scope = self._scope(board, net, layer, args, sel, len(segs))
        names = short_ids(s["segment"] for s in segs)
        reached = [s for s in segs if s["outcome"] == "target reached"]
        short = [s for s in segs if s["outcome"] != "target reached"]
        need = _span(res.get("required_width_range_mm") or [res["required_width_mm"]])
        start = (f"Impedance target {_f(res['target_ohm'], 2)} ohm on {net} {layer} (over "
                 f"{(region.ref_of.get(layer) or {}).get('layer')}): the line model needs {need} mm. "
                 f"{len(reached)} of {len(segs)} segments reach it; "
                 f"{len(short)} {'is' if len(short) == 1 else 'are'} limited")
        after = ""
        readback = res.get("candidate_readback")
        if readback and readback["mismatched"]:
            # The rows below print the prediction; where KiCad's refill came out differently, say on
            # which segment and by how much, and leave the answer to the model.
            wrong = [s for s in segs if s["segment"] in set(readback["mismatched"])]

            def differs(s):
                pred, got = s["line_after"], s.get("line_candidate") or s["line_after"]
                parts = []
                if got["model"] != pred["model"]:
                    parts.append(f"line model {coplanar.short(pred)} predicted, {coplanar.short(got)} measured")
                for side in coplanar.SIDES:
                    a, b = pred["gap_mm"][side], got["gap_mm"][side]
                    if (a is None) != (b is None) or (a is not None and abs(a - b) > readback["gap_tolerance_mm"]):
                        gap = lambda v: "none" if v is None else f"{_f(v)} mm"
                        parts.append(f"{side} gap {gap(a)} predicted, {gap(b)} measured")
                parts.append(f"Z0 {_f(pred['z0_ohm'], 2)} ohm predicted, {_f(got['z0_ohm'], 2)} ohm measured")
                return f"{names[s['segment']]}: " + ", ".join(parts)
            n = len(wrong)
            after = (f" On {n} segment{'' if n == 1 else 's'} the pour KiCad refilled on the candidate differs from "
                     f"the predicted one (tolerance {_f(readback['gap_tolerance_mm'])} mm per gap, "
                     f"{_f(readback['z0_tolerance_ohm'])} ohm): " + "; ".join(differs(s) for s in wrong[:3])
                     + (f"; and {n - 3} more (line_candidate of each row)" if n > 3 else "")
                     + f". {'Its row shows' if n == 1 else 'Their rows show'} the predicted values.")
            self._hold.append(f"the candidate readback differs from the prediction on {n} segment"
                              f"{'' if n == 1 else 's'}")

        def stop(s):
            # Where a limited segment ends: final width and Z0.
            return f"{_f(s['new_width_mm'])} mm ({_f(s['new_z0_ohm'], 2)} ohm)"

        def limit(s):
            # What holds it there: the limiting object with its gap and rule, or the rule that applies.
            if s.get("limited_by"):
                lim = s["limited_by"][0]
                return (f"{_near(lim['nearest'])}, gap {_f(lim['measured_mm_at_final_width'])} mm, "
                        f"rule {_f(lim['rule_mm'])} mm")
            return "the minimum track width rule" if s["outcome"] == "minimum track width limited" else s["outcome"]

        def limited(variant):
            """The limited segments in words: one by one, then grouped by what limits them, then as ids."""
            if not short:
                return "."
            if variant == 0:
                return ": " + "; ".join(
                    f"{names[s['segment']]} " + ("stays" if s["outcome"] == "cannot widen" else "stops")
                    + f" at {stop(s)} at {limit(s)}" for s in short) + "."
            groups = OrderedDict()
            for s in short:
                groups.setdefault(limit(s), []).append(s)
            if variant == 1:
                return ": " + "; ".join("at " + key + ": " + ", ".join(
                    f"{names[s['segment']]} {stop(s)}" for s in rows) for key, rows in groups.items()) + "."
            if variant == 2:
                return ": " + "; ".join("at " + key + ": " + ", ".join(names[s["segment"]] for s in rows)
                                        for key, rows in groups.items()) + "."
            return " (what limits each one is in its row)."
        tail = self._candidate_tail(cand, note)
        verdict = self._drc_sentence(cand)
        legends = ("Per segment: id, length: width before -> after, Z0 before -> after, outcome; line model and "
                   "gap left|right mm before -> after (GCPW grounded coplanar waveguide, MS microstrip)",
                   "Rows: id, length: width, Z0 before -> after, outcome; model, gap left|right mm (GCPW grounded "
                   "coplanar waveguide, MS microstrip)",
                   "Rows: id length mm: width mm, Z0 ohm before->after, outcome (limit gap/rule mm); model, gap "
                   "left|right mm (GCPW grounded coplanar waveguide, MS microstrip)")

        def row_text(s, level):
            why = "reached"
            if s["outcome"] != "target reached":
                why = s["outcome"]
                if s.get("limited_by"):
                    lim = s["limited_by"][0]
                    gap, rule = _f(lim["measured_mm_at_final_width"]), _f(lim["rule_mm"])
                    why = (f"LIMITED by {_near(lim['nearest'])}, gap {gap} mm (rule {rule} mm)" if level < 2 else
                           f"LIMITED by {_near(lim['nearest'])} at {gap}/{rule} mm" if level == 2 else
                           f"LIMITED by {_near(lim['nearest'])} {gap}/{rule}")
            before, after_ = coplanar.short(s["line_before"]), coplanar.short(s["line_after"])
            model = before if before == after_ else f"{before} -> {after_}"
            w0, w1, z0, z1 = (_f(s["old_width_mm"]), _f(s["new_width_mm"]), _f(s["old_z0_ohm"], 2),
                              _f(s["new_z0_ohm"], 2))
            if level >= 3:
                if level > 3:
                    model = model.replace("(ground 1 side)", "(1 side)")
                return f"- {names[s['segment']]} {_f(s['length_mm'], 2)}: {w0}->{w1}, {z0}->{z1}, {why}; {model}"
            return (f"- {names[s['segment']]}, {_f(s['length_mm'], 2)} mm: {w0} -> {w1} mm, {z0} -> {z1} ohm, "
                    f"{why}; {model}")

        def grouped(level):
            # Segments whose rows match apart from id and length share one row, so every id stays.
            order, rows = [], {}
            for s in segs:
                body = row_text(s, 4).split(": ", 1)[1]
                if level > 5:          # the limiting object without its gap/rule numbers
                    body = re.sub(r" [0-9.]+/[0-9.]+;", ";", body)
                if body not in rows:
                    order.append(body)
                    rows[body] = []
                rows[body].append(names[s["segment"]] + ("" if level > 4 else f" {_f(s['length_mm'], 2)}"))
            return [f"- {', '.join(rows[body])}: {body}" for body in order]

        def block(level):
            legend = legends[min(level, 1) if level < 3 else 2]
            if level >= 6:
                legend = ("Rows: ids: width mm, Z0 ohm before->after, outcome (limit gap/rule mm); model" if level == 6
                          else "Rows: ids: width mm, Z0 ohm before->after, outcome (limiting object); model")
            elif level >= 4:
                legend = ("Rows: ids" + (" with length mm" if level == 4 else "") + " of segments with the same "
                          "result: width mm, Z0 ohm before->after, outcome (limit gap/rule mm); model, gap left|right "
                          "mm (GCPW grounded coplanar waveguide, MS microstrip, 1 side: ground on one side only)")
            return [legend] + ([row_text(s, level) for s in segs] if level < 4 else grouped(level if level != 6 else 5))

        def assemble(level, variant):
            return "\n".join([self._planned(cand), start + limited(variant) + after]
                             + ([scope_text] if scope_text else [])
                             + [tail, verdict, ESTIMATE_NOTE + "."] + block(level))
        # Every segment keeps its row or its id in a shared row. The rows use the long wording while
        # legend and rows fit ROW_BLOCK_LIMIT, then shorter wording, then segments with the same outcome
        # grouped (lengths dropped last). The limited segments are first told one by one, then grouped
        # by what limits them, then left to their rows, until the whole text fits the plan limit.
        level = next((k for k in range(8) if len("\n".join(block(k))) <= ROW_BLOCK_LIMIT), 7)
        first = 0 if len({limit(s) for s in short}) == len(short) else 1      # a shared limit is told once
        text = assemble(level, first)
        for level, variant in [(level, v) for v in (1, 2, 3) if v > first] + [(k, 3) for k in range(level + 1, 8)]:
            if len(text) <= PLAN_SUMMARY_LIMIT:
                break
            text = assemble(level, variant)
        return "ok", text, {"candidate": cand, "kicad_drc": cand["kicad_drc"], "scope": scope}, ref

    def _plan_track_width(self, args, sel):
        board = self.board()
        net = self._net(args, sel, board)
        layer, _ = self._layer(args, sel, board, net)
        zones, note = self._zones(args)
        arguments = {"net": net, "layer": layer, "width_mm": float(args["width_mm"]), "zones": zones}
        segments = self._segments(args, board, net, layer)
        if segments:
            arguments["segments"] = segments
        cand, ref = self._plan("set_track_width", arguments)
        region = self.region(net, cand["base"])
        tracks = [c for c in cand["objects_changed"] if c["kind"] == "track"]
        scope_text, scope = self._scope(board, net, layer, args, sel, len(tracks))
        old = sorted({c["before"]["width_mm"] if isinstance(c.get("before"), dict) and "width_mm" in c["before"]
                      else None for c in tracks} - {None})
        width = float(args["width_mm"])
        profiles = self.profiles(net, layer, cand["base"])
        # With refill every changed segment's pour is predicted with the others widened too.
        by_id = {t.uuid: t for t in board.tracks}
        moved = [(c["id"], LineString(geom.track_points(by_id[c["id"]])), by_id[c["id"]].width, width)
                 for c in tracks if c["id"] in by_id] if zones == "refill" else []
        changed = [segment_estimate(region, layer, width, profiles.get(c["id"]), zones,
                                    tuple(o for o in moved if o[0] != c["id"])) for c in tracks]
        z_new = [round(e["z0_ohm"], 3) for e in changed] or [self._line(region, layer, width)[0]]
        models = sorted({coplanar.SHORT[e["model"]] for e in changed}) or ["MS"]
        head = (f"{self._planned(cand)}\nWidth {_f(args['width_mm'])} mm on {net} "
                f"{layer}: {len(tracks)} segments changed" + (f" from {', '.join(_f(w) for w in old)} mm" if old else "")
                + f"; estimated Z0 at the new width {_span(z_new, 2)} ohm ({', '.join(models)}).")
        if scope_text:
            head += "\n" + scope_text
        tail = "\n".join([self._candidate_tail(cand, note), self._drc_sentence(cand), ESTIMATE_NOTE + "."])
        text = "\n".join([head] + [f"- check failed: {r}" for r in cand["refusals"][:4]] + [tail])
        if len(text) > SUMMARY_LIMIT:
            # Shorter failure lines: short ids, the rule sources once, and a count of the rest.
            failed = [r for r in cand["checks"] if not r["passed"]]
            names = short_ids(r["object"].get("id") or "" for r in failed)
            rows = [f"- {r['check']} FAILS for {r['object']['kind']} {names.get(r['object'].get('id') or '', '')}: "
                    f"{_f(r['measured_mm'])} mm, rule {_f(r['rule_mm'])} mm, nearest {_near(r.get('nearest'))}"
                    for r in failed[:4]]
            if len(failed) > 4:
                rows.append(f"- {len(failed) - 4} more failing checks in the result")
            sources = list(dict.fromkeys(r["rule_source"] for r in failed[:4]))
            if sources:
                rows.append("Rule source: " + "; ".join(sources) + ".")
            text = "\n".join([head] + rows + [tail])
        return "ok", text, {"candidate": cand, "kicad_drc": cand["kicad_drc"], "scope": scope}, ref

    def _plan_mounting_holes_per_edge(self, args, sel):
        hole = args.get("hole", "M3")
        if hole.strip().upper() != "M3":
            raise ToolError(f"only M3 mounting holes (3.2 mm drill, KiCad MountingHole_3.2mm_M3) are available; "
                            f"{hole} is not supported, so nothing was planned")
        zones, note = self._zones({})
        arguments = {"plated": bool(args.get("plated", False)), "zones": zones,
                     "inset_search_mm": float(args.get("max_inset_mm", 15.0))}
        if "edges" in args:
            arguments["edges"] = list(dict.fromkeys(args["edges"]))
        cand, ref = self._plan("mounting_holes_per_edge", arguments)
        res = cand["results"]
        kind = "plated pad on " + (cand["arguments"].get("net") or cand["ground_nets"][0]) if arguments["plated"] \
            else "non-plated"
        lines = [self._planned(cand),
                 f"M3 holes (3.2 mm drill, {kind}), one per straight "
                 f"outline edge: {res['placed']} of {len(res['edges'])} edges placed (outline has "
                 f"{res['edge_count']} edges; minimum inset {_f(res['inset_mm'], 2)} mm).",
                 self._candidate_tail(cand, note), self._drc_sentence(cand),
                 "Per edge: reference, position (x, y) mm in the KiCad frame, inset from the edge in mm, and the "
                 "tightest clearance as measured/rule mm to what:"]
        for e in res["edges"]:
            if e["refused"]:
                lines.append(f"- edge {e['edge']}: REFUSED, {e.get('refusal', '')[:220]}")
                continue
            t = _tightest(e["checks"])
            to = "board edge" if (t or {}).get("check") == "hole_to_edge" else _near((t or {}).get("nearest"))[:32]
            tight = f"{t['check'][5:]} {_f(t['measured_mm'])}/{_f(t['rule_mm'])} to {to}" if t else "none measured"
            lines.append(f"- e{e['edge']} {e.get('reference', '')} ({_f(e['position_mm'][0], 2)}, "
                         f"{_f(e['position_mm'][1], 2)}) inset {_f(e['inset_mm'], 2)}: {tight}")
        return "ok", "\n".join(lines), {"candidate": cand, "kicad_drc": cand["kicad_drc"]}, ref

    # ---- port objects (WEB-041) --------------------------------------------------
    @staticmethod
    def _port_line(row):
        x, y = row["position_mm"]
        state = "usable" if row["usable"] else "NOT usable: " + "; ".join(row["problems"])
        return (f"- {row['name']}: {row['net']} on {row['layer']} at ({_f(x)}, {_f(y)}) mm, {_f(row['width_mm'])} mm "
                f"wide, {_f(row['z0_ohm'])} ohm, reference {row['reference']['net']} on {row['reference']['layer']}; "
                f"{state}")

    def _list_ports(self, args, sel):
        rows = port_objects.rows(self.board())
        if not rows:
            return ("ok", f"Revision {self.head()} has no placed port. Ports come from component pads until ports are "
                    "placed (plan_add_port).", {"ports": []}, None)
        text = f"Revision {self.head()} has {len(rows)} placed ports:\n" + "\n".join(self._port_line(r) for r in rows)
        return "ok", text, {"ports": rows}, None

    def _port_plan(self, operation, arguments, verb):
        cand, ref = self._plan(operation, arguments)
        change = cand["objects_changed"][0] if cand["objects_changed"] else {}
        after = change.get("after") or {}
        where = ""
        if after:
            x, y = after["position_mm"]
            where = (f" {after['name']}: {after['net']} on {after['layer']} at ({_f(x)}, {_f(y)}) mm, "
                     f"{_f(after['width_mm'])} mm wide, reference {after['reference']['net']} on "
                     f"{after['reference']['layer']}.")
        snapped = change.get("snapped_from_mm")
        lines = [self._planned(cand), f"{verb} port{where or ' ' + str((change.get('before') or {}).get('name', '')) + '.'}"]
        if snapped:
            lines.append(f"The point ({_f(snapped[0])}, {_f(snapped[1])}) mm snapped to the track end.")
        lines += [f"- check failed: {r}" for r in cand["refusals"][:4]]
        lines += [self._candidate_tail(cand), self._drc_sentence(cand)]
        return "ok", "\n".join(lines), {"candidate": cand, "kicad_drc": cand["kicad_drc"]}, ref

    def _plan_add_port(self, args, sel):
        arguments = {k: (float(v) if k in ("x_mm", "y_mm", "width_mm") else v) for k, v in args.items()}
        if not self.editor.cli:
            arguments["zones"] = "fixed"
        return self._port_plan("add_port", arguments, "Add")

    def _plan_edit_port(self, args, sel):
        arguments = {k: (float(v) if k in ("x_mm", "y_mm", "width_mm") else v) for k, v in args.items()}
        if not self.editor.cli:
            arguments["zones"] = "fixed"
        return self._port_plan("edit_port", arguments, "Change")

    def _plan_remove_port(self, args, sel):
        return self._port_plan("remove_port", {"port": args["port"]}, "Remove")

    def _candidate_tail(self, cand, note=""):
        """Sentence 3 of a plan summary: what happened to the ground pours, and the clearance checks."""
        zones = cand["zones"]
        count = len(zones["zones_changed"])
        pour = (f"KiCad refilled {count} ground zone{'' if count == 1 else 's'}. "
                if zones["mode"] == "refill" else "Ground pours kept fixed. ")
        checks = ("Clearance checks pass." if cand["admissible"] else
                  f"{len(cand['refusals'])} clearance checks FAIL, so it cannot be accepted.")
        return note + pour + checks

    def _check_candidate(self, args, sel):
        identity, cand = self._candidate(args)
        if not self.editor.cli:
            return ("unavailable", f"kicad-cli is not installed on this computer, so KiCad's DRC cannot referee "
                    f"candidate {identity}. The page can accept it only with an explicit DRC waiver.",
                    {"candidate": identity, "kicad_drc": None}, None)
        reply, self._timing = self.editor.check_timed({"candidate": identity})
        drc = reply["kicad_drc"]
        origin = " (from the plan's KiCad pass)" if reply["cached"] else ""
        text = (f"KiCad {drc.get('kicad_version', '')} DRC on candidate {identity}{origin}: {drc['base_count']} "
                f"violations before, {drc['candidate_count']} after, {drc['new_count']} new. ")
        if drc["passed"]:
            text += "Passed: the candidate adds no DRC violation"
            text += ("; the user can accept it in the page." if cand["admissible"] else
                     ", but its geometric checks fail, so it cannot be accepted.")
        else:
            text += "FAILED: it cannot be accepted. New: " + "; ".join(
                (v.get("description") or v.get("type") or "violation")[:120] for v in drc["new"][:4])
        text += (f" Candidate: {cand['summary']}. The per-segment or per-edge rows are in the plan result "
                 f"for candidate {identity}.")
        return "ok", text, {"candidate": identity, "kicad_drc": drc, "cached": reply["cached"],
                            "source": reply["source"]}, {
            "id": identity, "operation": cand["operation"], "admissible": cand["admissible"],
            "summary": cand["summary"], "base": cand["base"], "kicad_drc_passed": drc["passed"]}

    def _explain_limits(self, args, sel):
        identity, cand = self._candidate(args)
        res, op = cand.get("results") or {}, cand["operation"]
        points, lines = [], [f"Candidate {identity} ({op}, from revision {cand['base']}):"]
        if op == "impedance_target":
            segs = res["segments"]
            short = [s for s in segs if s["outcome"] != "target reached"]
            names, sources = short_ids(s["segment"] for s in segs), {}
            need = _span(res.get("required_width_range_mm") or [res["required_width_mm"]])
            lines.append(f"Target {_f(res['target_ohm'], 2)} ohm needs {need} mm"
                         + (" (by segment line model)" if need != _f(res["required_width_mm"]) else "")
                         + f". {len(segs) - len(short)} of {len(segs)} segments reach it.")
            per_segment, groups, by_object = [], {}, {}
            for s in short:
                row = {"segment": s["segment"], "outcome": s["outcome"], "new_width_mm": s["new_width_mm"],
                       "new_z0_ohm": s["new_z0_ohm"], "limited_by": s.get("limited_by")}
                if s["outcome"] == "minimum track width limited":
                    text = (f"Segment {names[s['segment']]} cannot be narrower than the {_f(s['new_width_mm'])} mm "
                            "minimum track width rule, so it stays above the target.")
                    key = "the minimum track width rule"
                else:
                    stop = "could not be widened at all" if s["outcome"] == "cannot widen" else \
                        f"stops at {_f(s['new_width_mm'])} mm ({_f(s['new_z0_ohm'], 2)} ohm)"
                    text = f"Segment {names[s['segment']]} ({_f(s['length_mm'], 2)} mm) {stop}"
                    reasons, objects = [], []
                    for lim in (s.get("limited_by") or [])[:2]:
                        sources.setdefault(lim["check"], lim["rule_source"])
                        text += (f": 1 um wider would bring it under the {_f(lim['rule_mm'])} mm {lim['check']} rule "
                                 f"to {_near(lim['nearest'])}; the gap is "
                                 f"{_f(lim['measured_mm_at_final_width'])} mm at the final width")
                        reasons.append(f"the {_f(lim['rule_mm'])} mm {lim['check']} rule to {_near(lim['nearest'])} "
                                       f"(gap {_f(lim['measured_mm_at_final_width'])} mm)")
                        objects.append(f"the {_f(lim['rule_mm'])} mm {lim['check']} rule to {_near(lim['nearest'])}")
                    text += "."
                    key = " and ".join(reasons) or s["outcome"]
                    by_object.setdefault(" and ".join(objects) or s["outcome"], []).append(s)
                per_segment.append(text)
                groups.setdefault(key, []).append(s)
                if s["outcome"] == "minimum track width limited":
                    by_object.setdefault(key, []).append(s)
                points.append(row)

            def grouped(lengths):
                # One line per limiting object, listing every segment it stops.
                out = []
                for key, rows in groups.items():
                    items = []
                    for s in rows:
                        label = names[s["segment"]] + (f" ({_f(s['length_mm'], 2)} mm)" if lengths else "")
                        if s["outcome"] == "cannot widen":
                            items.append(f"{label} not widened")
                        elif s["outcome"] == "minimum track width limited":
                            items.append(f"{label} at {_f(s['new_width_mm'])} mm")
                        else:
                            items.append(f"{label} {_f(s['new_width_mm'])} mm/{_f(s['new_z0_ohm'], 2)} ohm")
                    out.append(f"Limited by {key}: " + ", ".join(items) + ".")
                return out
            def by_limit():
                # Last resort: one line per limiting object, each segment as id width/Z0 at its stop.
                out = ["Per limiting object, each segment as id width mm/Z0 ohm where it stops (0 = not widened):"]
                for key, rows in by_object.items():
                    out.append(f"{key}: " + ", ".join(
                        f"{names[s['segment']]} " + ("0" if s["outcome"] == "cannot widen" else
                                                     f"{_f(s['new_width_mm'])}/{_f(s['new_z0_ohm'], 2)}")
                        for s in rows) + ".")
                return out
            explain_rows = [per_segment, grouped(True), grouped(False), by_limit()]
            lines.append(explain_rows)
            for check, source in sources.items():
                lines.append(f"Rule source for {check}: {source}.")
            if short:
                lines.append("Getting closer would need the limiting object moved, or a smaller clearance rule; "
                             "these tools do not move other objects.")
        elif op == "mounting_holes_per_edge":
            refused = [e for e in res["edges"] if e["refused"]]
            lines.append(f"{res['placed']} of {len(res['edges'])} edges have a hole.")
            for e in refused:
                lines.append(f"Edge {e['edge']} has no hole: {e.get('refusal', '')[:300]}")
                points.append({"edge": e["edge"], "refused": True, "refusal": e.get("refusal")})
            deeper = [e for e in res["edges"] if not e["refused"] and e["inset_mm"] > res["inset_mm"] + 1e-6]
            for e in deeper:
                lines.append(f"Edge {e['edge']} hole moved {_f(e['inset_mm'], 2)} mm in from the edge (minimum "
                             f"{_f(res['inset_mm'], 2)} mm) because closer positions did not clear.")
            placed = sorted((e for e in res["edges"] if not e["refused"]), key=lambda e: e["min_slack_mm"])
            for e in placed[:2]:
                t = _tightest(e["checks"])
                if t:
                    lines.append(f"Tightest: edge {e['edge']}, {t['check']} {_f(t['measured_mm'])} mm against a "
                                 f"{_f(t['rule_mm'])} mm rule, to {_near(t.get('nearest'))}.")
                    points.append({"edge": e["edge"], "tightest": t})
        failed = [r for r in cand["checks"] if not r["passed"]]
        for r in failed[:4]:
            lines.append(f"Check failed: {r['check']} measured {_f(r['measured_mm'])} mm, rule {_f(r['rule_mm'])} mm "
                         f"({r['rule_source']}), nearest {_near(r.get('nearest'))}.")
        drc = cand.get("kicad_drc")
        if drc is None:
            lines.append("KiCad DRC has not been run on it yet.")
        else:
            lines.append(f"KiCad DRC: {'passed' if drc['passed'] else 'FAILED'}, {drc['new_count']} new violations.")
        if len(lines) == 2 and not failed and op not in ("impedance_target", "mounting_holes_per_edge"):
            lines.append("Every requested change was made; nothing fell short.")

        def render(variant):
            # Per-segment sentences first; segments grouped by limiting object when they do not fit.
            out = []
            for line in lines:
                out += line[variant] if isinstance(line, list) else [line]
            return "\n".join(out)
        variants = max((len(line) for line in lines if isinstance(line, list)), default=1)
        text = render(0)
        for variant in range(1, variants):
            if len(text) <= SUMMARY_LIMIT:
                break
            text = render(variant)
        return "ok", text, {"candidate": identity, "operation": op, "limits": points,
                            "failed_checks": failed, "kicad_drc": drc}, None

    def _list_revisions(self, args, sel):
        listing = self.editor.revisions()
        lines = [f"Current revision (head): {listing['head']}."]
        for r in listing["revisions"]:
            what = "the opened board" if r["parent"] is None else f"parent {r['parent']}: {r.get('summary')}"
            lines.append(f"- {r['id']} ({what})" + (" [head]" if r["head"] else ""))
        return "ok", "\n".join(lines), listing, None

    def _compare_revisions(self, args, sel):
        b = args.get("b", self.head())
        if not self.editor.store.exists(b):
            raise ToolError(f"revision {b} does not exist; see list_revisions")
        a = args.get("a")
        if a is None:
            try:
                a = self.editor.store.record(b).get("parent")
            except RevisionError as exc:
                raise ToolError(str(exc)) from exc
            if a is None:
                raise ToolError(f"{b} is the opened board and has no parent; pass a and b")
        if not self.editor.store.exists(a):
            raise ToolError(f"revision {a} does not exist; see list_revisions")
        diff = self.editor.compare({"a": a, "b": b})
        counts = {}
        for c in diff["changes"]:
            counts[(c["change"], c["kind"])] = counts.get((c["change"], c["kind"]), 0) + 1
        lines = [f"{a} -> {b}: " + (", ".join(f"{n} {kind} {what}" for (what, kind), n in sorted(counts.items()))
                                    or "no identified object differs") + "."]
        for c in diff["changes"][:12]:
            before, after = c.get("before") or {}, c.get("after") or {}
            if c["kind"] in ("segment", "arc") and before and after:
                lines.append(f"- track {_short(c['id'])} [{after.get('net')}] {after.get('layer')}: width "
                             f"{_f(before.get('width_mm'))} -> {_f(after.get('width_mm'))} mm")
            elif c["kind"] == "footprint":
                row = after or before
                pos = (row or {}).get("position") or [None, None]
                lines.append(f"- footprint {(row or {}).get('reference')} {c['change']} at ({_f(pos[0], 2)}, "
                             f"{_f(pos[1], 2)}) mm")
            elif c["kind"] == "zone":
                area = lambda d: sum(v["area_mm2"] for v in (d.get("layers") or {}).values())
                lines.append(f"- zone {_short(c['id'])} [{after.get('net') or before.get('net')}] {c['change']}: "
                             f"fill area {_f(area(before), 1)} -> {_f(area(after), 1)} mm2")
            else:
                lines.append(f"- {c['kind']} {_short(c['id'])} {c['change']}")
        return "ok", "\n".join(lines), diff, None

    # -- materials and named parts (SOL-004) --
    def parts(self, revision=None):
        """The named-parts index of ``revision`` (``brep.board_model``, unbounded), built once per revision."""
        revision = revision or self.head()

        def make():
            view = SimpleNamespace(board=self.board(revision), editor=self.editor, revision=revision)
            try:
                return brep.board_model(view, bounded=False)[1]
            except brep.BrepRefused as exc:
                raise ToolError(str(exc)) from exc
        return self._cached(self._parts, revision, make, 4)

    @staticmethod
    def _unavailable():
        text = f"No material data: {board_materials.UNAVAILABLE}. Stack and part tools cannot run here."
        return "refused", text, {"errors": [board_materials.UNAVAILABLE]}, None

    def _list_materials(self, args, sel):
        if not board_materials.available():
            return self._unavailable()
        cat = board_materials.catalogue
        if args.get("catalogue") or "category" in args or "name_contains" in args:
            rows = cat.catalogue(with_variants=True)["materials"]
            if "category" in args:
                rows = [r for r in rows if r["category"] == args["category"]]
            if "name_contains" in args:
                needle = cat.key(args["name_contains"])
                rows = [r for r in rows if any(needle in cat.key(n) for n in (r["id"], r["label"], *r.get("aliases", [])))]
            lines = [f"{len(rows)} catalogue materials match (ids are what tools accept):"]
            lines += [f"- {cat.line(r['id'])}" + (f"; also called {', '.join(r['aliases'][:4])}" if r.get("aliases") else "")
                      for r in rows]
            return "ok", "\n".join(lines), {"source": "catalogue", "materials": rows}, None
        stack = board_materials.stack_materials(self.board())
        lines = [f"Stackup of revision {self.head()}, {len(stack['layers'])} layers, top first"
                 + (" (ASSUMED: the file gives no complete stackup)" if stack["assumed"] else "")
                 + ". The board's own numbers are what its estimates use; a catalogue difference is reported, "
                   "not applied:"]
        for r in stack["layers"]:
            where = f"{r['name']} ({r['kind']}, {_f(r['thickness_mm'], 4)} mm, z {_f(r['z0_mm'], 4)}-{_f(r['z1_mm'], 4)} mm)"
            if r["kind"] == "copper":
                lines.append(f"- {where}: catalogue copper")
                continue
            text = f"'{r['material_text']}'" if r["material_text"] else "no material text"
            found = f"catalogue {r['catalogue_id']}" if r["catalogue_id"] else "not in the catalogue"
            line = (f"- {where}: {text} -> {found}; eps_r {_f(r['eps_r'], 4)}, loss tangent {_f(r['loss_tangent'], 5)} "
                    f"({r['values_from']})")
            for name, d in r["differences"].items():
                line += f"; {name.replace('_', ' ')} differs: file {_f(d['file'], 5)}, catalogue {_f(d['catalogue'], 5)}"
            lines.append(line)
        return "ok", "\n".join(lines), {"source": "board", **stack}, None

    def _part_rows(self, index, args):
        rows = index["parts"]
        if "net" in args and args["net"] not in index["by_net"]:
            close = difflib.get_close_matches(args["net"], [n for n in index["by_net"] if n], 3, 0.5)
            raise ToolError(f"net {args['net']!r} has no parts on this board"
                            + (f"; closest names: {', '.join(close)}" if close else "; use list_nets"))
        if "layer" in args and args["layer"] not in index["by_layer"]:
            names = list(index["by_layer"])
            close = difflib.get_close_matches(args["layer"], names, 3, 0.4)
            raise ToolError(f"layer {args['layer']!r} has no parts; layers with parts: {', '.join(close or names)}")
        return [(identity, r) for identity, r in rows.items()
                if ("net" not in args or r["net"] == args["net"])
                and ("layer" not in args or args["layer"] in r["layers"])
                and ("kind" not in args or r["kind"] == args["kind"])]

    @staticmethod
    def _where(r):
        b = r["bounds_mm"]
        return (f"x {_f(b[0], 3)} to {_f(b[3], 3)}, y {_f(b[1], 3)} to {_f(b[4], 3)}, "
                f"z {_f(b[2], 4)} to {_f(b[5], 4)} mm")

    def _list_parts(self, args, sel):
        if not board_materials.available():
            return self._unavailable()
        index = self.parts()
        found = self._part_rows(index, args)
        total, shown = len(found), found[:args.get("limit", 20)]
        lines = [f"{total} of {index['counts']['parts']} parts match"
                 + (f" (showing {len(shown)})" if total > len(shown) else "")
                 + f", revision {self.head()}; frame: {FRAME_NOTE}:"]
        for identity, r in shown:
            net = f"net {r['net'] or '(no net)'}, " if r["net"] is not None else ""
            lines.append(f"- {identity}: {r['kind']}, {net}{r['layer']}, {r['material']}; {self._where(r)}; "
                         f"area {_f(r['area_mm2'], 3)} mm2")
        rows = [{"id": identity, **{k: r[k] for k in ("kind", "net", "layer", "material", "bounds_mm", "area_mm2")}}
                for identity, r in shown]
        return "ok", "\n".join(lines), {"total": total, "parts": rows, "frame": dict(brep.FRAME)}, None

    def _describe_part(self, args, sel):
        if not board_materials.available():
            return self._unavailable()
        index = self.parts()
        if "id" in args:
            if "net" in args or "layer" in args:
                raise ToolError("pass id alone, or net and layer instead of id")
            identity = args["id"]
            if identity not in index["parts"]:
                close = difflib.get_close_matches(identity, list(index["parts"]), 3, 0.4)
                raise ToolError(f"part {identity!r} is not on this board revision"
                                + (f"; closest ids: {', '.join(close)}" if close else "; use list_parts"))
        elif "net" in args and "layer" in args:
            self._part_rows(index, args)                  # refuses an unknown net or layer with the closest names
            matches = [i for i, r in index["parts"].items()
                       if r["kind"] == "copper" and r["net"] == args["net"] and r["layer"] == args["layer"]]
            if not matches:
                layers = sorted({r["layer"] for r in index["parts"].values()
                                 if r["kind"] == "copper" and r["net"] == args["net"]})
                raise ToolError(f"net {args['net']} has no copper on {args['layer']}; it has copper on "
                                + (", ".join(layers) or "no layer"))
            identity = matches[0]
        else:
            raise ToolError("pass id (from list_parts), or both net and layer")
        r = index["parts"][identity]
        cat = board_materials.catalogue
        if r["kind"] == "dielectric":
            what = f"dielectric layer {r['layer']}, the board outline over {_f(r['thickness_mm'], 4)} mm"
            if r["material_source"] == "catalogue":
                numbers = f"{cat.line(r['material'])} (catalogue; the board file gives the same numbers)"
            else:
                text = f"'{r['material_text']}'" if r["material_text"] else "no material text"
                if r["catalogue_id"]:
                    differs = "; ".join(f"{k.replace('_', ' ')} file {_f(d['file'], 5)}, catalogue {_f(d['catalogue'], 5)}"
                                        for k, d in r["differences"].items())
                    origin = f"resolves to catalogue {r['catalogue_id']} ({cat.line(r['catalogue_id'])}), which differs: {differs}"
                else:
                    origin = "is not in the catalogue"
                numbers = (f"{r['material']}: eps_r {_f(r['eps_r'], 4)}, loss tangent {_f(r['loss_tangent'], 5)} from "
                           f"the board file ({r['values_from']}); the file's {text} {origin}")
        else:
            numbers = f"{cat.line('copper')} (catalogue; the board file gives no copper conductivity)"
            if r["kind"] == "via":
                what = (f"via barrel of net {r['net'] or '(no net)'}, a solid copper cylinder of drill "
                        f"{_f(r['drill_mm'], 3)} mm through {', '.join(r['layers'])}")
            else:
                what = (f"copper of net {r['net'] or '(no net)'} on {r['layer']}, {r['islands']} island(s) and "
                        f"{r['holes']} hole(s)")
        objects = r["object_ids"]
        built = ""
        if r["kind"] != "dielectric":
            tracks = list(short_ids(objects["tracks"]).values())
            more = lambda items: ", ".join(items[:6]) + (" ..." if len(items) > 6 else "")
            built = (f" Built from {len(objects['tracks'])} track segment(s) on {r['layer']}"
                     + (f" ({more(tracks)})" if tracks else "")
                     + f", {len(objects['vias'])} via(s), {len(objects['pads'])} pad(s)"
                     + (f" ({more(objects['pads'])})" if objects["pads"] else "")
                     + f", {objects['fills']} zone fill or copper graphic polygon(s).")
        text = (f"Part {identity} (revision {self.head()}): {what}. Material {numbers}. Bounds {self._where(r)} "
                f"({FRAME_NOTE}); thickness {_f(r['thickness_mm'], 4)} mm; area {_f(r['area_mm2'], 4)} mm2." + built)
        return "ok", text, {"id": identity, "part": r, "frame": dict(brep.FRAME)}, None
