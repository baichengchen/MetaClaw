"""Provider-neutral tool schema helpers, and their parity with the board toolbox's copies."""
import json

import pytest

from metaclaw_core import tool_schema as S

SCHEMA = S.object_schema([
    ("width_mm", S.number("Width in mm.", 0.05, 10)),
    ("layer", S.string("Layer.", enum=["F.Cu", "B.Cu"])),
    ("id", S.string("Id.", pattern="^[a-f0-9]{16}$")),
    ("count", S.integer("Count.", 1, 5)),
    ("points", S.array("Points.", S.array("One point.", {"type": "number"}, 2, 2), 2, 4)),
    ("plated", S.boolean("Plated.")),
], ["width_mm"])
VALUES = [{}, {"width_mm": 1}, {"width_mm": 20}, {"width_mm": "1"}, {"width_mm": 1, "layer": "In1.Cu"},
          {"width_mm": 1, "id": "XYZ"}, {"width_mm": 1, "count": 2.0}, {"width_mm": 1, "points": [[0, 0]]},
          {"width_mm": 1, "points": [[0, 0], [1, "a"]]}, {"width_mm": 1, "extra": 1}, {"width_mm": float("nan")},
          {"width_mm": 1, "plated": 1}, [], None]


def test_ordered_text_keeps_declared_key_order():
    value = {"z": 1, "a": [True, None, 1.5, "x"], "m": {"y": 2, "b": 3}}
    assert S.ordered_text(value) == '{"z":1,"a":[true,null,1.5,"x"],"m":{"y":2,"b":3}}'
    assert json.loads(S.ordered_text(SCHEMA)) == SCHEMA
    assert list(json.loads(S.ordered_text(SCHEMA))["properties"]) == ["width_mm", "layer", "id", "count", "points",
                                                                    "plated"]
    with pytest.raises(ValueError):
        S.ordered_text({"a": float("inf")})
    with pytest.raises(TypeError):
        S.ordered_text({"a": {1, 2}})


def test_validate_reports_what_was_wrong_and_what_is_allowed():
    assert S.validate(SCHEMA, {"width_mm": 1}) == []
    errors = S.validate(SCHEMA, {"layer": "In1.Cu", "extra": 1})
    assert any("unknown field(s) extra" in e for e in errors)
    assert any("arguments.width_mm is required: a number from 0.05 to 10" in e for e in errors)
    assert any('one of "F.Cu", "B.Cu"' in e for e in errors)
    assert S.validate(SCHEMA, {"width_mm": 1, "count": 2.0})[0].startswith("arguments.count must be an integer")
    assert "none (pass an empty object)" == S.allowed_text(S.object_schema([]))
    assert S.allowed_text(SCHEMA).startswith("width_mm (required): a number from 0.05 to 10; layer (optional)")


def test_step_schema_has_one_branch_per_tool_plus_reply_and_optional_finish():
    rows = S.tool_rows([("a", "A.", [("x", S.number("X.", 0, 1))], ["x"], False),
                        ("plan_b", "B.", [], [], True)], finish=True)
    assert [r["finish"] for r in rows] == [False, True]
    assert json.loads(rows[0]["parameters_text"]) == rows[0]["parameters"]
    step = S.step_schema(rows, finish=True)
    assert len(step["anyOf"]) == 3
    assert "finish" not in step["anyOf"][0]["properties"] and step["anyOf"][1]["properties"]["finish"]["type"] == "boolean"
    assert list(step["anyOf"][0]["properties"]) == ["tool", "arguments"]
    assert step["anyOf"][2]["properties"]["tool"]["enum"] == ["reply"]
    assert "finish" not in S.step_schema(rows)["anyOf"][1]["properties"]


def test_clip_cuts_at_a_line_and_says_so():
    text = "\n".join(f"row {i}" for i in range(100))
    out = S.clip(text, 60)
    assert len(out) <= 60 and out.endswith("[... more rows in the structured result]")
    assert S.clip("short", 60) == "short"
    assert S.clip("x" * 100, 20) == "x" * 17 + "..."


def test_parity_with_the_board_toolbox_helpers():
    board = pytest.importorskip("metaclaw_board.assistant_tools", reason="metaclaw_board dependencies are missing")
    for value in (SCHEMA, {"b": [1, 2.5, None], "a": "x"}):
        assert S.ordered_text(value) == board.ordered_text(value)
    for value in VALUES:
        assert S.validate(SCHEMA, value) == board.validate(SCHEMA, value)
    assert S.allowed_text(SCHEMA) == board.allowed_text(SCHEMA)
    text = "\n".join(f"line {i} " * 5 for i in range(200))
    for limit in (40, 300, 1200):
        assert S.clip(text, limit) == board.clip(text, limit)
    tools = board.tool_definitions(["F.Cu", "B.Cu"], finish=True)
    for finish in (False, True):
        assert S.step_schema(tools, finish) == board.step_schema(tools, finish)
        assert S.ordered_text(S.step_schema(tools, finish)) == board.ordered_text(board.step_schema(tools, finish))
    rows = [(t["name"], t["description"], list(t["parameters"]["properties"].items()), t["parameters"]["required"],
             t["produces_candidate"]) for t in tools]
    assert S.tool_rows(rows, True) == tools
    assert S.fmt(1.23456) == board._f(1.23456) and S.fmt(-0.0001) == board._f(-0.0001)
