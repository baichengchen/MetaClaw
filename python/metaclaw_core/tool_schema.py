"""Provider-neutral helpers for a model-facing toolbox (schemas, validation, text bounds).

A toolbox offers typed tools to a local model through a host that owns the conversation
(the Rust runtime's assistant loop). The host sends each tool's argument schema and the
step schema to the model as ORDERED TEXT (``ordered_text``): its JSON serializer sorts
object keys, while a local model's output grammar follows the schema's key order.

These helpers were moved out of ``metaclaw_board.assistant_tools`` so that a toolbox in
``metaclaw_core`` does not import the board package; for the same inputs they give the
same outputs as the board versions. Standard library only.
"""
from __future__ import annotations

import json
import math
import re

FINISH_ARG = {"type": "boolean", "description": "true: end your turn with this tool's result summary as the "
              "answer when the plan succeeds"}
REPLY_MESSAGE_LIMIT = 2000


class ToolError(ValueError):
    """An argument the model can correct; a toolbox turns it into an ``invalid_arguments`` result."""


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


# ---- schema builders ---------------------------------------------------------------

def string(description, **extra):
    """A string argument schema with a description and optional keywords (enum, pattern, lengths)."""
    return {"type": "string", "description": description, **extra}


def number(description, low, high):
    """A number argument schema bounded to [low, high]."""
    return {"type": "number", "description": description, "minimum": low, "maximum": high}


def integer(description, low, high):
    """An integer argument schema bounded to [low, high]."""
    return {"type": "integer", "description": description, "minimum": low, "maximum": high}


def boolean(description):
    """A boolean argument schema."""
    return {"type": "boolean", "description": description}


def array(description, items, low, high):
    """An array argument schema whose items follow ``items``, with ``low`` to ``high`` entries."""
    return {"type": "array", "description": description, "items": items, "minItems": low, "maxItems": high}


def object_schema(props, required=()):
    """A closed object schema from ``[(name, schema), ...]`` in the declared order."""
    return {"type": "object", "properties": {k: v for k, v in props}, "required": list(required),
            "additionalProperties": False}


def tool_rows(rows, finish=False):
    """Tool rows from ``[(name, description, props, required, produces_candidate), ...]``.

    Each row carries its schema as ``parameters`` and as ordered ``parameters_text``.
    With ``finish`` every row says whether a step may end the turn on its result
    (``finish``: true exactly for the tools that produce a candidate).
    """
    tools = []
    for name, description, props, required, produces in rows:
        schema = object_schema(props, required)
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
                                                      "message": {"type": "string",
                                                                  "maxLength": REPLY_MESSAGE_LIMIT}},
                     "required": ["tool", "message"], "additionalProperties": False})
    return {"anyOf": branches}


def catalog_text(tools):
    """The TOOLS section the host puts in the system prompt: one entry per tool with its schema text."""
    return "\n".join(f"- {t['name']}: {t['description']}\n  arguments schema: {t['parameters_text']}"
                     for t in tools)


# ---- argument validation -------------------------------------------------------

def type_name(value):
    """The JSON type name of ``value`` as a model reads it (null, boolean, number, string, array, object)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return {str: "string", list: "array", dict: "object"}.get(type(value), type(value).__name__)


def allowed(schema):
    """Short text naming what ``schema`` accepts (an enum, a range, a pattern, a list of ...)."""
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
        return f"a list of {allowed(schema.get('items', {}))}"
    return f"a {kind}"


def validate(schema, value, path="arguments"):
    """Errors (strings saying what was wrong and what is allowed) for ``value`` against ``schema``.

    An empty list means the value fits.
    """
    kind = schema.get("type")
    errors = []
    ok_type = {"object": isinstance(value, dict), "array": isinstance(value, list),
               "string": isinstance(value, str), "boolean": isinstance(value, bool),
               "integer": type(value) is int,
               "number": type(value) in (int, float) and math.isfinite(value)}.get(kind, True)
    if not ok_type:
        return [f"{path} must be {allowed(schema)}; got {type_name(value)} {json.dumps(value)[:60]}"]
    if kind == "object":
        props = schema.get("properties", {})
        extra = [k for k in value if k not in props]
        if extra and schema.get("additionalProperties") is False:
            names = ", ".join(props) or "no arguments"
            errors.append(f"{path} has unknown field(s) {', '.join(extra)}; allowed: {names}")
        for key in schema.get("required", []):
            if value.get(key) is None:
                errors.append(f"{path}.{key} is required: {allowed(props[key])}")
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
            errors.append(f"{path} must be {allowed(schema)}; got {value}")
    elif kind == "string":
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path} must be {allowed(schema)}; got {json.dumps(value)[:60]}")
        elif not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 10**9):
            errors.append(f"{path} must have {schema.get('minLength', 0)} to {schema.get('maxLength')} characters")
        elif "pattern" in schema and not re.fullmatch(schema["pattern"].strip("^$"), value):
            errors.append(f"{path} must match {schema['pattern']}; got {json.dumps(value)[:60]}")
    elif "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} must be {allowed(schema)}")
    return errors


def allowed_text(schema):
    """One line naming each argument, what it accepts and whether it is required."""
    props, required = schema.get("properties", {}), set(schema.get("required", []))
    if not props:
        return "none (pass an empty object)"
    return "; ".join(f"{k} ({'required' if k in required else 'optional'}): {allowed(v)}" for k, v in props.items())


# ---- text bounds -------------------------------------------------------------------

def clip(text, limit):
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


def fmt(value, digits=3):
    """A number with at most ``digits`` decimals and no trailing zeros ('n/a' for None)."""
    if value is None:
        return "n/a"
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"
