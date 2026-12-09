"""Bounded design/parameter discovery for the desktop file picker.

This uses the existing byte-preserving AEDT document scanner. It never imports
PyAEDT, opens AEDT, evaluates expressions, or changes the supplied file. The
result is static planning information; native import checks it independently.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from metaclaw_core.aedt_edit.document import AedtDocument

MAX_SOURCE = 8 * 1024 * 1024
_QUOTED = r"'((?:''|[^'])*)'"
_VARIABLE = re.compile(r"^\s*VariableProp\(" + _QUOTED + r",\s*" + _QUOTED
                       + r",\s*" + _QUOTED + r",\s*" + _QUOTED + r"\)\s*$")
_LITERAL = re.compile(r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*(mm|um|m)?\s*$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_ .-]{0,127}$")


def inspect_bytes(payload: bytes) -> dict:
    if not payload or len(payload) > MAX_SOURCE:
        raise ValueError("AEDT upload must be nonempty and at most 8 MiB")
    # Bound scanner work independently of the native adapter's separate limits.
    if payload.count(b"\n") > 200_000:
        raise ValueError("AEDT upload exceeds the static line bound")
    document = AedtDocument(payload)
    # The scanner is an in-repository contract. Use its exact spans rather than
    # interpreting Name assignments in nested geometry/settings blocks.
    spans = document._blocks
    if len(spans) > 50_000 or any(len(span.path) > 128 for span in spans):
        raise ValueError("AEDT upload exceeds the static structure bound")

    def direct_text(span):
        children = sorted((x for x in spans if x.parent_path == span.path
                           and span.start < x.start < x.end < span.end), key=lambda x: x.start)
        cursor, chunks = span.start, []
        for child in children:
            chunks.append(payload[cursor:child.start])
            cursor = child.end
        chunks.append(payload[cursor:span.end])
        return b"".join(chunks).decode("utf-8")

    designs = []
    seen = set()
    for span in spans:
        if span.path != ("AnsoftProject", "HFSSModel"):
            continue
        text = direct_text(span)
        names = re.findall(r"^\s*Name=" + _QUOTED + r"\s*$", text, re.MULTILINE)
        solutions = re.findall(r"^\s*SolutionType=" + _QUOTED + r"\s*$", text, re.MULTILINE)
        if len(names) != 1 or len(solutions) != 1:
            raise ValueError("HFSS design has ambiguous Name or SolutionType")
        name = names[0].replace("''", "'")
        if (name in seen or not name.strip() or len(name) > 128 or len(name.encode()) > 256
                or any(ord(char) < 32 or ord(char) == 127 for char in name)):
            raise ValueError("HFSS design names are duplicated or unsupported")
        seen.add(name)
        properties = [x for x in spans
                      if x.path == (*span.path, "ModelSetup", "Properties")
                      and span.start < x.start < x.end < span.end]
        if len(properties) > 1:
            raise ValueError("HFSS variable scope is ambiguous")
        variables, variable_names = [], set()
        if properties:
            for line in direct_text(properties[0]).splitlines():
                if not line.strip().startswith("VariableProp("):
                    continue
                match = _VARIABLE.fullmatch(line)
                if not match:
                    raise ValueError("Unsupported HFSS VariableProp syntax")
                variable, flag, _, expression = (x.replace("''", "'") for x in match.groups())
                if variable in variable_names:
                    raise ValueError("Duplicate HFSS variable name")
                variable_names.add(variable)
                literal = _LITERAL.fullmatch(expression)
                value = float(literal.group(1)) if literal else None
                finite = value is not None and math.isfinite(value)
                editable = bool(finite and _NAME.fullmatch(variable) and flag == "UD")
                variables.append({
                    "native_name": variable, "expression": expression,
                    "value": value if finite else None,
                    "unit": (literal.group(2) or "1") if literal else None,
                    "editable": editable,
                    "reason": None if editable else "Not an admitted independent literal parameter",
                })
        if len(variables) > 256:
            raise ValueError("HFSS variable count exceeds the designer bound")
        designs.append({"name": name, "solution_type": solutions[0].replace("''", "'"),
                        "parameters": variables})
    if not designs or len(designs) > 64:
        raise ValueError("Upload must contain 1 to 64 supported HFSS 3D designs")
    return {"schema": "metaclaw.designer-upload-inspection/1",
            "scope": "static_structure_only", "native_verified": False,
            "aedt_launched": False, "source_bytes": len(payload), "designs": designs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > MAX_SOURCE:
        raise ValueError("Static discovery requires a bounded regular source file")
    with source.open("rb") as stream:
        result = inspect_bytes(stream.read(MAX_SOURCE + 1))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
