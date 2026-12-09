"""Lossless block AST for ASCII AEDT project text. No AEDT and no PyAEDT.

The grammar is line oriented: ``$begin 'Name'`` opens a block, ``$end 'Name'``
closes it, and every other line is kept verbatim. Lines inside a
``$begin_cdata$`` region and backslash-continued value lines (embedded
thumbnails, kernel text) are opaque: they are never interpreted, so
``AedtDocument.parse(text).to_text() == text`` holds character for character.

Mutations edit the smallest number of lines and refuse, with
:class:`RequiresAedtEngine`, anything that only the AEDT geometry kernel can
do correctly. A successful mutation is structural evidence only; it does not
show that AEDT opens or solves the file.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence, Union

MAX_DEPTH = 256
MAX_BYTES = 512 * 1024 * 1024

__all__ = [
    "AedtDocument", "AedtError", "AedtMutationError", "AedtParseError", "Block",
    "RequiresAedtEngine", "Statement", "decode_value", "format_number",
    "frequency_ghz", "normalize_solution_type", "parse_quantity", "quote", "split_args",
]


class AedtError(ValueError):
    """Base error of the text engine."""


class AedtParseError(AedtError):
    def __init__(self, line: int, message: str):
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.reason = message


class AedtMutationError(AedtError):
    """The requested edit is invalid or its target is absent."""


class RequiresAedtEngine(AedtMutationError):
    """The edit cannot be made safely as text; it needs the AEDT engine."""


# --------------------------------------------------------------------------- lexical helpers

_NAME = r"'((?:[^'\\]|\\.)*)'"
_BEGIN = re.compile(r"^﻿?[ \t]*\$begin " + _NAME + r"[ \t]*\r?\n?$")
_END = re.compile(r"^[ \t]*\$end " + _NAME + r"[ \t]*\r?\n?$")
_KEY = r"(?:'(?:[^'\\]|\\.)*'|[A-Za-z_$][\w$.]*)"
_ASSIGN = re.compile(r"^([ \t]*)(" + _KEY + r")=(.*?)(\r?\n?)$", re.S)
_CALL = re.compile(r"^([ \t]*)(" + _KEY + r")\((.*)\)(\r?\n?)$", re.S)
_ARRAY = re.compile(r"^([ \t]*)(" + _KEY + r")\[(\d+):(.*)\](\r?\n?)$", re.S)
_INT = re.compile(r"^[-+]?\d+$")
_FLOAT = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
_QUANTITY = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z%]*)\s*$")
_IDENT = re.compile(r"^\$?[A-Za-z_]\w*$")
_FREQ_UNITS = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12}
_MATERIAL_PROPERTIES = (
    "permittivity", "permeability", "conductivity",
    "dielectric_loss_tangent", "magnetic_loss_tangent",
)
PRIMITIVE_OPERATIONS = frozenset({
    "Box", "Rectangle", "Cylinder", "Circle", "Sphere", "Cone", "Torus", "Ellipse",
    "RegularPolygon", "RegularPolyhedron", "Polyline", "Region",
})
EXCITATION_TYPES = frozenset({
    "Wave Port", "Lumped Port", "Floquet Port", "Terminal", "Voltage", "Current",
    "Magnetic Bias", "Plane Incident Wave", "Hertzian Dipole Incident Wave",
    "Gaussian Beam Incident Wave", "Linear Antenna Incident Wave",
    "Far Field Wave", "Near Field Wave", "Incident Wave", "Circuit Port",
})
OPEN_BOUNDARY_TYPES = frozenset({"Radiation", "PML", "FE-BI", "Hybrid Region"})
PERIODIC_BOUNDARY_TYPES = frozenset({
    "Lattice Pair", "Master", "Slave", "Primary", "Secondary",
})


def _split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only, keeping line ends, so no other character is lost."""
    lines = text.split("\n")
    tail = lines.pop()
    out = [line + "\n" for line in lines]
    if tail:
        out.append(tail)
    return out


def quote(value: str) -> str:
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _unquote(raw: str) -> str:
    return re.sub(r"\\(.)", r"\1", raw)


def decode_value(raw: str) -> Any:
    """Decode one AEDT scalar: quoted string, boolean, finite number, else raw text."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return _unquote(raw[1:-1])
    if raw == "true":
        return True
    if raw == "false":
        return False
    if _INT.match(raw):
        return int(raw)
    if _FLOAT.match(raw):
        number = float(raw)
        if math.isfinite(number):
            return number
    return raw


def split_args(raw: str) -> list[str]:
    """Split a call or array body at top-level commas; quotes and nesting are respected."""
    args, depth, start, quoted, i = [], 0, 0, False, 0
    while i < len(raw):
        ch = raw[i]
        if quoted:
            if ch == "\\":
                i += 1
            elif ch == "'":
                quoted = False
        elif ch == "'":
            quoted = True
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(raw[start:i].strip())
            start = i + 1
        i += 1
    last = raw[start:].strip()
    if last or args:
        args.append(last)
    return args


def format_number(value: float) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise AedtMutationError("a finite number is required")
    return format(value, ".15g")


def parse_quantity(text: Any) -> tuple[float, str]:
    """Parse ``<finite decimal literal><unit>``. Nonfinite and underflowing literals are refused."""
    match = _QUANTITY.match(str(text))
    if not match:
        raise ValueError(f"not a numeric literal with an optional unit: {text!r}")
    literal, unit = match.groups()
    number = float(literal)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite quantity: {text!r}")
    mantissa = re.split(r"[eE]", literal)[0]
    if number == 0.0 and re.search(r"[1-9]", mantissa):
        raise ValueError(f"quantity underflows to zero: {text!r}")
    return number, unit


def frequency_ghz(text: Any) -> float:
    """Convert a frequency literal with an explicit unit to GHz. A bare number is refused."""
    number, unit = parse_quantity(text)
    scale = _FREQ_UNITS.get(unit.casefold())
    if scale is None:
        raise ValueError(f"frequency needs an explicit Hz/kHz/MHz/GHz/THz unit: {text!r}")
    return number * scale / 1e9


def normalize_solution_type(raw: Any) -> str | None:
    text = str(raw or "").casefold().replace(" ", "")
    for needle, name in (
        ("eigen", "Eigenmode"), ("terminal", "DrivenTerminal"), ("modal", "DrivenModal"),
        ("transient", "Transient"), ("characteristic", "CharacteristicMode"), ("sbr", "SBR+"),
    ):
        if needle in text:
            return name
    return None


def _expression(value: Any, what: str = "value") -> str:
    """Validate text that will be written inside one quoted AEDT value."""
    if isinstance(value, bool):
        raise AedtMutationError(f"{what} must be a number or an expression")
    if isinstance(value, (int, float)):
        return format_number(value)
    text = str(value).strip()
    if not text:
        raise AedtMutationError(f"{what} is empty")
    if re.search(r"['\"\\\r\n]", text):
        raise AedtMutationError(f"{what} contains a quote, backslash or line break")
    depth = 0
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            break
    if depth:
        raise AedtMutationError(f"{what} has unbalanced parentheses: {text!r}")
    return text


def _positive(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AedtMutationError(f"{what} must be a number") from None
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise AedtMutationError(f"{what} must be finite and positive")
    return number


def _block_name(name: Any, what: str) -> str:
    text = str(name)
    if not text or text != text.strip() or re.search(r"['\\\r\n]", text):
        raise AedtMutationError(f"invalid {what}: {name!r}")
    return text


# --------------------------------------------------------------------------- AST

@dataclass(frozen=True)
class Statement:
    """A decoded view of one raw line. ``kind`` is assign, call, array or opaque."""
    kind: str
    key: str = ""
    raw_value: str = ""
    indent: str = ""
    eol: str = ""

    @property
    def value(self) -> Any:
        return decode_value(self.raw_value) if self.kind == "assign" else None

    @property
    def args(self) -> list[str]:
        if self.kind == "call":
            return split_args(self.raw_value)
        if self.kind == "array":
            return split_args(self.raw_value.split(":", 1)[1])
        return []

    @staticmethod
    def parse(raw: str) -> "Statement":
        for kind, pattern in (("assign", _ASSIGN), ("array", _ARRAY), ("call", _CALL)):
            match = pattern.match(raw)
            if not match:
                continue
            key = match.group(2)
            key = _unquote(key[1:-1]) if key.startswith("'") else key
            if kind == "array":
                return Statement(kind, key, f"{match.group(3)}:{match.group(4)}", match.group(1), match.group(5))
            return Statement(kind, key, match.group(3), match.group(1), match.group(4))
        return Statement("opaque")


def _key_text(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z_$][\w$.]*", key) else quote(key)


Item = Union[str, "Block"]


@dataclass(eq=False)
class Block:
    name: str
    begin_raw: str
    end_raw: str = ""
    children: list[Item] = field(default_factory=list)

    # ----- serialization
    def _parts(self, out: list[str]) -> None:
        out.append(self.begin_raw)
        for child in self.children:
            if isinstance(child, str):
                out.append(child)
            else:
                child._parts(out)
        out.append(self.end_raw)

    def to_text(self) -> str:
        out: list[str] = []
        self._parts(out)
        return "".join(out)

    # ----- layout
    @property
    def indent(self) -> str:
        return re.match(r"﻿?([ \t]*)", self.begin_raw).group(1)

    @property
    def eol(self) -> str:
        return "\r\n" if self.begin_raw.endswith("\r\n") else "\n"

    @property
    def child_indent(self) -> str:
        for child in self.children:
            raw = child.begin_raw if isinstance(child, Block) else child
            if raw.strip():
                return re.match(r"[ \t]*", raw).group(0)
        return self.indent + "\t"

    # ----- navigation
    def blocks(self, name: str | None = None) -> list["Block"]:
        return [c for c in self.children if isinstance(c, Block) and (name is None or c.name == name)]

    def child(self, name: str) -> "Block | None":
        for item in self.children:
            if isinstance(item, Block) and item.name == name:
                return item
        return None

    def find(self, *path: str) -> "Block | None":
        node: Block | None = self
        for name in path:
            node = node.child(name) if node is not None else None
        return node

    def walk(self) -> Iterator["Block"]:
        stack = list(reversed(self.blocks()))
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.blocks()))

    def statements(self) -> Iterator[tuple[int, Statement]]:
        for index, child in enumerate(self.children):
            if isinstance(child, str):
                statement = Statement.parse(child)
                if statement.kind != "opaque":
                    yield index, statement

    def _locate(self, kind: str, key: str) -> tuple[int, Statement] | None:
        for index, statement in self.statements():
            if statement.kind == kind and statement.key == key:
                return index, statement
        return None

    def get(self, key: str, default: Any = None) -> Any:
        found = self._locate("assign", key)
        return found[1].value if found else default

    def get_raw(self, key: str) -> str | None:
        found = self._locate("assign", key)
        return found[1].raw_value if found else None

    def call(self, key: str) -> list[str] | None:
        found = self._locate("call", key)
        return found[1].args if found else None

    def calls(self, key: str) -> list[list[str]]:
        return [s.args for _, s in self.statements() if s.kind == "call" and s.key == key]

    def array(self, key: str) -> list[str] | None:
        found = self._locate("array", key)
        return found[1].args if found else None

    # ----- edits
    def _statement_slot(self) -> int:
        """Index after the leading run of plain lines, before the first child block."""
        for index, child in enumerate(self.children):
            if isinstance(child, Block):
                return index
        return len(self.children)

    def _line(self, body: str) -> str:
        return f"{self.child_indent}{body}{self.eol}"

    def set(self, key: str, raw_value: str) -> None:
        """Set ``key=raw_value``; an existing line keeps its indentation and line end."""
        found = self._locate("assign", key)
        if found:
            index, statement = found
            self.children[index] = f"{statement.indent}{_key_text(key)}={raw_value}{statement.eol or self.eol}"
        else:
            self.children.insert(self._statement_slot(), self._line(f"{_key_text(key)}={raw_value}"))

    def remove_key(self, key: str) -> bool:
        found = self._locate("assign", key)
        if found:
            del self.children[found[0]]
        return bool(found)

    def append_line(self, body: str) -> None:
        self.children.append(self._line(body))

    def append_block(self, name: str, items: Sequence[Any] = ()) -> "Block":
        block = Block.build(name, items, indent=self.child_indent, eol=self.eol)
        self.children.append(block)
        return block

    def ensure_child(self, name: str) -> "Block":
        return self.child(name) or self.append_block(name)

    @staticmethod
    def build(name: str, items: Sequence[Any] = (), *, indent: str = "", eol: str = "\n") -> "Block":
        """Build a block from statement strings and nested ``(name, items)`` pairs."""
        block = Block(name, f"{indent}$begin {quote(name)}{eol}", f"{indent}$end {quote(name)}{eol}")
        for item in items:
            if isinstance(item, str):
                block.children.append(f"{indent}\t{item}{eol}")
            else:
                block.children.append(Block.build(item[0], item[1], indent=indent + "\t", eol=eol))
        return block


# --------------------------------------------------------------------------- templates for inserted blocks

def _setup_items(setup_id: int, freq_ghz: float, max_passes: int, max_delta_s: float) -> list[Any]:
    return [
        f"ID={setup_id}", "SetupType='HfssDriven'", "SolveType='Single'",
        f"Frequency='{format_number(freq_ghz)}GHz'", f"MaxDeltaS={format_number(max_delta_s)}",
        "UseMatrixConv=false", f"MaximumPasses={max_passes}", "MinimumPasses=1",
        "MinimumConvergedPasses=1", "PercentRefinement=30", "IsEnabled=true",
        ("MeshLink", ["ImportMesh=false"]),
        "BasisOrder=1", "DoLambdaRefine=true", "DoMaterialLambda=true", "SetLambdaTarget=false",
        "Target=0.3333", "UseMaxTetIncrease=false", "PortAccuracy=2", "UseABCOnPort=false",
        "SetPortMinMaxTri=false", "DrivenSolverType='Direct Solver'",
        "EnhancedLowFreqAccuracy=false", "SaveRadFieldsOnly=false", "SaveAnyFields=true",
        ("Sweeps", ["NextUniqueID=0", "MoveBackwards=false"]),
    ]


def _sweep_items(sweep_id: int, start: float, stop: float, count: int, sweep_type: str) -> list[Any]:
    items = [
        f"ID={sweep_id}", "IsEnabled=true", "RangeType='LinearCount'",
        f"RangeStart='{format_number(start)}GHz'", f"RangeEnd='{format_number(stop)}GHz'",
        f"RangeCount={count}", f"Type={quote(sweep_type)}",
        "SaveFields=false", "SaveRadFields=false",
    ]
    if sweep_type != "Discrete":
        items += [
            "InterpTolerance=0.5", "InterpMaxSolns=250", "InterpMinSolns=0",
            "InterpMinSubranges=1", "InterpUseS=true", "InterpUsePortImped=false",
            "InterpUsePropConst=true", "UseDerivativeConvergence=false",
            "InterpDerivTolerance=0.2", "UseFullBasis=true", "EnforcePassivity=true",
            "PassivityErrorTolerance=0.0001",
        ]
    return items


def _allocate_id(container: Block) -> int:
    """Take the container's next unique ID, never below any ID already used inside it."""
    used = [b.get("ID") for b in container.blocks()]
    floor = max([i for i in used if isinstance(i, int)], default=-1) + 1
    declared = container.get("NextUniqueID")
    new_id = max(floor, declared if isinstance(declared, int) else 0)
    container.set("NextUniqueID", str(new_id + 1))
    if container.get("MoveBackwards") is None:
        container.set("MoveBackwards", "false")
    return new_id


def _quantity_or_raw(raw: Any, converter=frequency_ghz) -> float | None:
    try:
        return converter(raw)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- document

class AedtDocument:
    """One parsed AEDT project. ``items`` holds top-level blocks and any stray lines."""

    def __init__(self, items: list[Item], *, path: Path | None = None, encoding: str = "utf-8"):
        self.items = items
        self.path = path
        self.encoding = encoding

    # ----- parse / serialize
    @classmethod
    def parse(cls, text: str, *, path: str | os.PathLike | None = None, encoding: str = "utf-8") -> "AedtDocument":
        if not isinstance(text, str):
            raise TypeError("AedtDocument.parse needs text; use AedtDocument.load for a file")
        root: list[Item] = []
        stack: list[Block] = []
        in_cdata = continued = False
        for number, raw in enumerate(_split_lines(text), 1):
            body = raw.rstrip("\r\n")
            opaque = in_cdata or continued
            if in_cdata:
                in_cdata = "$end_cdata$" not in body
            else:
                opened = body.rfind("$begin_cdata$")
                in_cdata = opened >= 0 and "$end_cdata$" not in body[opened:]
            continued = not in_cdata and body.endswith("\\")
            target = stack[-1].children if stack else root
            if not opaque:
                match = _BEGIN.match(raw)
                if match:
                    if len(stack) >= MAX_DEPTH:
                        raise AedtParseError(number, f"block nesting exceeds {MAX_DEPTH}")
                    block = Block(_unquote(match.group(1)), raw)
                    target.append(block)
                    stack.append(block)
                    continue
                match = _END.match(raw)
                if match:
                    name = _unquote(match.group(1))
                    if not stack:
                        raise AedtParseError(number, f"$end {name!r} has no open block")
                    if stack[-1].name != name:
                        raise AedtParseError(number, f"$end {name!r} closes open block {stack[-1].name!r}")
                    stack.pop().end_raw = raw
                    continue
            target.append(raw)
        if in_cdata:
            raise AedtParseError(number if text else 0, "unterminated $begin_cdata$ region")
        if stack:
            raise AedtParseError(len(_split_lines(text)), f"block {stack[-1].name!r} is never closed")
        return cls(root, path=Path(path) if path is not None else None, encoding=encoding)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "AedtDocument":
        path = Path(path)
        size = path.stat().st_size
        if size > MAX_BYTES:
            raise AedtError(f"{path}: {size} bytes exceeds the {MAX_BYTES}-byte reader limit")
        data = path.read_bytes()
        try:
            text, encoding = data.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            text, encoding = data.decode("latin-1"), "latin-1"
        return cls.parse(text, path=path, encoding=encoding)

    def to_text(self) -> str:
        out: list[str] = []
        for item in self.items:
            if isinstance(item, str):
                out.append(item)
            else:
                item._parts(out)
        return "".join(out)

    def to_bytes(self) -> bytes:
        return self.to_text().encode(self.encoding)

    def save(self, path: str | os.PathLike, *, overwrite: bool = False, allow_stale_results: bool = False) -> Path:
        """Write atomically. Refuses a locked project, an existing target, and stale solved results."""
        path = Path(path)
        if path.suffix.casefold() != ".aedt":
            raise AedtError(f"{path}: target must end in .aedt")
        if Path(str(path) + ".lock").exists():
            raise AedtError(f"{path}: project is locked by AEDT ({path.name}.lock exists)")
        if path.exists() and not overwrite:
            raise AedtError(f"{path}: target exists; pass overwrite=True to replace it")
        results = path.with_suffix(".aedtresults")
        if results.exists() and not allow_stale_results:
            raise AedtError(
                f"{path}: {results.name} exists; a text edit would leave AEDT's stored solutions "
                "describing a different model. Save under a new name."
            )
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_bytes(self.to_bytes())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path

    # ----- navigation
    @property
    def project(self) -> Block | None:
        for item in self.items:
            if isinstance(item, Block) and item.name == "AnsoftProject":
                return item
        return None

    def _project(self) -> Block:
        project = self.project
        if project is None:
            raise AedtMutationError("document has no AnsoftProject block")
        return project

    @property
    def is_encrypted(self) -> bool:
        return any(
            isinstance(item, Block) and item.name == "ProjectPreview" and item.get("IsEncrypted") is True
            for item in self.items
        )

    def designs(self) -> list[Block]:
        project = self.project
        return project.blocks("HFSSModel") if project else []

    def design_names(self) -> list[str]:
        return [str(d.get("Name", "")) for d in self.designs()]

    def design(self, name: str | None = None) -> Block:
        designs = self.designs()
        if name is None:
            if len(designs) != 1:
                raise AedtMutationError(
                    f"design name required: project has {len(designs)} HFSS designs {self.design_names()}"
                )
            return designs[0]
        matches = [d for d in designs if d.get("Name") == name]
        if len(matches) != 1:
            raise AedtMutationError(f"HFSS design {name!r} not found; designs are {self.design_names()}")
        return matches[0]

    def _design(self, design: str | Block | None) -> Block:
        return design if isinstance(design, Block) else self.design(design)

    @staticmethod
    def _property_blocks(design: Block) -> list[tuple[Block, Block]]:
        """(owner, Properties) pairs: ModelSetup is the native location; the bare design is accepted."""
        pairs = []
        for owner in (design.child("ModelSetup"), design):
            if owner is not None and owner.child("Properties") is not None:
                pairs.append((owner, owner.child("Properties")))
        return pairs

    @staticmethod
    def _variables_in(properties: Block | None) -> list[dict[str, Any]]:
        out = []
        if properties is None:
            return out
        for _, statement in properties.statements():
            if statement.kind == "call" and statement.key == "VariableProp" and len(statement.args) >= 4:
                args = statement.args
                out.append({"name": decode_value(args[0]), "kind": decode_value(args[1]),
                            "value": decode_value(args[3])})
        return out

    def project_variables(self) -> list[dict[str, Any]]:
        project = self.project
        return self._variables_in(project.child("Properties")) if project else []

    def variables(self, design: str | Block | None = None) -> list[dict[str, Any]]:
        out = []
        for _, properties in self._property_blocks(self._design(design)):
            out += self._variables_in(properties)
        return out

    def materials(self) -> list[dict[str, Any]]:
        project = self.project
        block = project.find("Definitions", "Materials") if project else None
        out = []
        for material in (block.blocks() if block else []):
            entry: dict[str, Any] = {"name": material.name, "library": material.get("LibLocation")}
            for prop in _MATERIAL_PROPERTIES:
                if material.child(prop) is not None:
                    entry[prop] = {"complex": True}
                elif material.get(prop) is not None:
                    entry[prop] = material.get(prop)
            out.append(entry)
        return out

    @staticmethod
    def _parts(design: Block) -> Block | None:
        return design.find("ModelSetup", "GeometryCore", "GeometryOperations", "ToplevelParts")

    def objects(self, design: str | Block | None = None) -> list[dict[str, Any]]:
        parts = self._parts(self._design(design))
        out = []
        for part in (parts.blocks("GeometryPart") if parts else []):
            attributes = part.child("Attributes")
            if attributes is None:
                continue
            flags = [f for f in str(attributes.get("Flags", "")).split("#") if f]
            operations = part.child("Operations")
            op_blocks = operations.blocks() if operations else []
            op_types = [str(op.get("OperationType", op.name)) for op in op_blocks]
            part_id = next((op.get("ParentPartID") for op in op_blocks if op.get("ParentPartID") is not None), None)
            material = str(attributes.get("MaterialValue", "")).strip().strip('"')
            out.append({
                "name": attributes.get("Name"), "id": part_id, "material": material or None,
                "solve_inside": attributes.get("SolveInside"),
                "model": "NonModel" not in flags, "flags": flags, "operations": op_types,
                "kernel_dependent": not op_types or any(t not in PRIMITIVE_OPERATIONS for t in op_types),
            })
        return out

    def boundaries(self, design: str | Block | None = None) -> list[dict[str, Any]]:
        block = self._design(design).find("BoundarySetup", "Boundaries")
        out = []
        for boundary in (block.blocks() if block else []):
            kind = boundary.get("BoundType")
            modes = boundary.child("Modes") or boundary.child("ModesList")
            entry = {
                "name": boundary.name, "id": boundary.get("ID"), "type": kind,
                "excitation": kind in EXCITATION_TYPES,
                "objects": [decode_value(a) for a in boundary.call("Objects") or []],
                "faces": [decode_value(a) for a in boundary.call("Faces") or []],
            }
            if entry["excitation"]:
                entry["modes"] = boundary.get("NumModes") or (len(modes.blocks()) if modes else None)
                entry["impedance"] = boundary.get("Impedance")
            out.append(entry)
        return out

    def excitations(self, design: str | Block | None = None) -> list[dict[str, Any]]:
        return [b for b in self.boundaries(design) if b["excitation"]]

    def setups(self, design: str | Block | None = None) -> list[dict[str, Any]]:
        block = self._design(design).find("AnalysisSetup", "SolveSetups")
        out = []
        for setup in (block.blocks() if block else []):
            sweeps = []
            for sweep in (setup.child("Sweeps").blocks() if setup.child("Sweeps") else []):
                sweeps.append({
                    "name": sweep.name, "type": sweep.get("Type"), "range_type": sweep.get("RangeType"),
                    "start": sweep.get("RangeStart"), "stop": sweep.get("RangeEnd"),
                    "start_ghz": _quantity_or_raw(sweep.get("RangeStart")),
                    "stop_ghz": _quantity_or_raw(sweep.get("RangeEnd")),
                    "count": sweep.get("RangeCount"), "step": sweep.get("RangeStep"),
                    "enabled": sweep.get("IsEnabled", True),
                })
            out.append({
                "name": setup.name, "type": setup.get("SetupType"),
                "frequency": setup.get("Frequency"),
                "frequency_ghz": _quantity_or_raw(setup.get("Frequency")),
                "max_passes": setup.get("MaximumPasses"), "max_delta_s": setup.get("MaxDeltaS"),
                "enabled": setup.get("IsEnabled", True), "sweeps": sweeps,
            })
        return out

    @property
    def aedt_version(self) -> str | None:
        project = self.project
        version = project.find("Desktop").call("Version") if project and project.find("Desktop") else None
        return ".".join(version) if version else None

    def inspect(self) -> dict[str, Any]:
        """Structured, JSON-serializable inventory of what the text declares."""
        project = self.project
        designs = []
        for design in self.designs():
            raw_type = design.get("SolutionType")
            designs.append({
                "name": design.get("Name"), "solution_type_raw": raw_type,
                "solution_type": normalize_solution_type(raw_type),
                "variables": self.variables(design), "objects": self.objects(design),
                "boundaries": [b for b in self.boundaries(design) if not b["excitation"]],
                "excitations": self.excitations(design), "setups": self.setups(design),
            })
        other = [
            {"block": b.name, "name": b.get("Name")} for b in (project.blocks() if project else [])
            if b.name != "HFSSModel" and (b.name.endswith("Model") or b.name.endswith("Circuit"))
            and b.get("Name") is not None
        ]
        return {
            "path": str(self.path) if self.path else None,
            "project_name": self.path.stem if self.path else None,
            "aedt_version": self.aedt_version,
            "product": project.get("Product") if project else None,
            "encrypted": self.is_encrypted,
            "project_variables": self.project_variables(),
            "materials": self.materials(), "designs": designs, "other_designs": other,
        }

    # ----- mutations
    def _writable(self) -> None:
        if self.is_encrypted:
            raise RequiresAedtEngine("project is encrypted; only AEDT can edit it")

    def _variable_scope(self, design: str | Block | None, name: str) -> tuple[Block, Block | None]:
        """Return (owner, Properties or None) for a project ($name) or design variable."""
        if not _IDENT.match(str(name)):
            raise AedtMutationError(f"invalid variable name {name!r}")
        if str(name).startswith("$"):
            owner = self._project()
            if owner.child("Properties") is not None or not self.designs():
                return owner, owner.child("Properties")
            # Small hand-authored projects keep project variables in the design table.
            for candidate, properties in self._property_blocks(self._design(design)):
                if any(v["name"] == name for v in self._variables_in(properties)):
                    return candidate, properties
            return owner, None
        block = self._design(design)
        pairs = self._property_blocks(block)
        if pairs:
            return pairs[0]
        return block.child("ModelSetup") or block, None

    def set_variable(self, design: str | Block | None, name: str, value: Any) -> None:
        """Change the value of an existing variable. ``$name`` addresses a project variable."""
        self._writable()
        text = _expression(value, f"variable {name}")
        scopes = [self._variable_scope(design, name)]
        if not str(name).startswith("$"):
            scopes = self._property_blocks(self._design(design)) or scopes
        for _, properties in scopes:
            for index, statement in (properties.statements() if properties else ()):
                if statement.kind == "call" and statement.key == "VariableProp":
                    args = statement.args
                    if len(args) >= 4 and decode_value(args[0]) == name:
                        args[3] = quote(text)
                        properties.children[index] = (
                            f"{statement.indent}VariableProp({', '.join(args)}){statement.eol or properties.eol}"
                        )
                        return
        raise AedtMutationError(f"variable {name!r} is not defined; use add_variable")

    def add_variable(self, design: str | Block | None, name: str, value: Any) -> None:
        self._writable()
        text = _expression(value, f"variable {name}")
        owner, properties = self._variable_scope(design, name)
        existing = self.project_variables() if str(name).startswith("$") else self.variables(design)
        if any(v["name"] == name for v in existing + self._variables_in(properties)):
            raise AedtMutationError(f"variable {name!r} already exists; use set_variable")
        if properties is None:
            properties = Block.build("Properties", indent=owner.child_indent, eol=owner.eol)
            owner.children.insert(owner._statement_slot(), properties)
        properties.append_line(f"VariableProp({quote(name)}, 'UD', '', {quote(text)})")
        found = owner._locate("array", "VariableOrders")
        if found:
            index, statement = found
            names = statement.args + [quote(name)]
            owner.children[index] = (
                f"{statement.indent}VariableOrders[{len(names)}: {', '.join(names)}]{statement.eol or owner.eol}"
            )

    def _materials(self, create: bool = False) -> Block | None:
        project = self._project()
        block = project.find("Definitions", "Materials")
        if block is None and create:
            definitions = project.child("Definitions")
            if definitions is None:
                definitions = Block.build("Definitions", indent=project.child_indent, eol=project.eol)
                designs = [i for i, c in enumerate(project.children) if isinstance(c, Block) and c.name == "HFSSModel"]
                project.children.insert(designs[0] if designs else len(project.children), definitions)
            block = Block.build("Materials", indent=definitions.child_indent, eol=definitions.eol)
            definitions.children.insert(0, block)
        return block

    def _material(self, name: str) -> Block | None:
        block = self._materials()
        for material in (block.blocks() if block else []):
            if material.name.casefold() == str(name).casefold():
                return material
        return None

    @staticmethod
    def _material_values(properties: dict[str, Any]) -> dict[str, str]:
        out = {}
        for key, value in properties.items():
            if value is None:
                continue
            if key not in _MATERIAL_PROPERTIES:
                raise AedtMutationError(f"unsupported material property {key!r}")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                floor_ok = float(value) > 0 if key in ("permittivity", "permeability") else float(value) >= 0
                if not math.isfinite(float(value)) or not floor_ok:
                    raise AedtMutationError(f"{key}={value!r} is outside its physical range")
            out[key] = _expression(value, key)
        return out

    def set_material(self, name: str, **properties: Any) -> None:
        """Set simple scalar properties of an existing project material definition."""
        self._writable()
        values = self._material_values(properties)
        if not values:
            raise AedtMutationError("set_material needs at least one property")
        material = self._material(name)
        if material is None:
            raise AedtMutationError(f"material {name!r} is not defined in this project; use add_material")
        for key in values:
            if material.child(key) is not None:
                raise RequiresAedtEngine(
                    f"material {name!r} defines {key} as an anisotropic or frequency-dependent block"
                )
        for key, text in values.items():
            material.set(key, quote(text))
        if material.get("ModSinceLib") is False:
            material.set("ModSinceLib", "true")

    def add_material(self, name: str, **properties: Any) -> None:
        self._writable()
        name = _block_name(name, "material name")
        values = self._material_values(properties)
        if self._material(name) is not None:
            raise AedtMutationError(f"material {name!r} already exists; use set_material")
        items: list[Any] = [
            "CoordinateSystemType='Cartesian'", "BulkOrSurfaceType=1",
            ("PhysicsTypes", ["set('Electromagnetic')"]),
        ]
        items += [f"{key}={quote(values[key])}" for key in _MATERIAL_PROPERTIES if key in values]
        items += ["Library=''", "LibLocation='Project'", "ModSinceLib=true"]
        self._materials(create=True).append_block(name, items)

    def set_object_model_flag(self, design: str | Block | None, obj_name: str, is_model: bool) -> None:
        """Toggle Model/Non-Model on a top-level object by editing its ``Flags`` attribute."""
        self._writable()
        if not isinstance(is_model, bool):
            raise AedtMutationError("is_model must be a boolean")
        block = self._design(design)
        parts = self._parts(block)
        for part in (parts.blocks("GeometryPart") if parts else []):
            attributes = part.child("Attributes")
            if attributes is None or attributes.get("Name") != obj_name:
                continue
            flags = [f for f in str(attributes.get("Flags", "")).split("#") if f and f != "NonModel"]
            if not is_model:
                flags.insert(0, "NonModel")
            attributes.set("Flags", quote("".join(f + "#" for f in flags)))
            return
        operations = block.find("ModelSetup", "GeometryCore", "GeometryOperations")
        for node in (operations.walk() if operations else ()):
            if node.name == "Attributes" and node.get("Name") == obj_name:
                raise RequiresAedtEngine(
                    f"object {obj_name!r} is an operand consumed by a geometry operation, not a top-level part"
                )
        raise AedtMutationError(f"object {obj_name!r} not found in design {block.get('Name')!r}")

    def _solve_setups(self, design: Block, create: bool) -> Block | None:
        setups = design.find("AnalysisSetup", "SolveSetups")
        if setups is None and create:
            analysis = design.child("AnalysisSetup")
            if analysis is None:
                analysis = Block.build("AnalysisSetup", indent=design.child_indent, eol=design.eol)
                anchor = [i for i, c in enumerate(design.children)
                          if isinstance(c, Block) and c.name in ("BoundarySetup", "MeshSetup", "ModelSetup")]
                design.children.insert(anchor[-1] + 1 if anchor else len(design.children), analysis)
            setups = analysis.append_block("SolveSetups", ["NextUniqueID=0", "MoveBackwards=false"])
        return setups

    def upsert_setup(self, design: str | Block | None, setup_name: str, freq_ghz: float,
                     max_passes: int, max_delta_s: float) -> str:
        """Create or update a driven adaptive setup. Returns ``'created'`` or ``'updated'``."""
        self._writable()
        setup_name = _block_name(setup_name, "setup name")
        freq = _positive(freq_ghz, "freq_ghz")
        delta = _positive(max_delta_s, "max_delta_s")
        if isinstance(max_passes, bool) or not isinstance(max_passes, int) or not 1 <= max_passes <= 1000:
            raise AedtMutationError("max_passes must be an integer from 1 to 1000")
        block = self._design(design)
        setups = self._solve_setups(block, create=False)
        existing = setups.child(setup_name) if setups else None
        if existing is not None:
            if existing.get("SetupType") != "HfssDriven":
                raise RequiresAedtEngine(
                    f"setup {setup_name!r} has type {existing.get('SetupType')!r}; only HfssDriven is edited as text"
                )
            existing.set("Frequency", quote(f"{format_number(freq)}GHz"))
            existing.set("MaximumPasses", str(max_passes))
            existing.set("MaxDeltaS", format_number(delta))
            return "updated"
        if normalize_solution_type(block.get("SolutionType")) not in ("DrivenModal", "DrivenTerminal"):
            raise RequiresAedtEngine(
                f"solution type {block.get('SolutionType')!r}: only driven setups are created as text"
            )
        setups = self._solve_setups(block, create=True)
        setups.append_block(setup_name, _setup_items(_allocate_id(setups), freq, max_passes, delta))
        return "created"

    def upsert_sweep(self, design: str | Block | None, setup_name: str, sweep_name: str,
                     start_ghz: float, stop_ghz: float, count: int,
                     sweep_type: str = "Interpolating") -> str:
        """Create or update a linear-count sweep. Returns ``'created'`` or ``'updated'``."""
        self._writable()
        sweep_name = _block_name(sweep_name, "sweep name")
        start, stop = _positive(start_ghz, "start_ghz"), _positive(stop_ghz, "stop_ghz")
        if not start < stop:
            raise AedtMutationError("start_ghz must be below stop_ghz")
        if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 1_000_000:
            raise AedtMutationError("count must be an integer of at least 2")
        if sweep_type not in ("Interpolating", "Discrete", "Fast"):
            raise AedtMutationError("sweep_type must be Interpolating, Discrete or Fast")
        setups = self._solve_setups(self._design(design), create=False)
        setup = setups.child(setup_name) if setups else None
        if setup is None:
            raise AedtMutationError(f"setup {setup_name!r} not found; create it with upsert_setup")
        if setup.get("SetupType") != "HfssDriven":
            raise RequiresAedtEngine(f"setup {setup_name!r} is not an HfssDriven setup")
        sweeps = setup.child("Sweeps") or setup.append_block("Sweeps", ["NextUniqueID=0", "MoveBackwards=false"])
        sweep = sweeps.child(sweep_name)
        if sweep is None:
            sweeps.append_block(sweep_name, _sweep_items(_allocate_id(sweeps), start, stop, count, sweep_type))
            return "created"
        sweep.set("RangeType", "'LinearCount'")
        sweep.set("RangeStart", quote(f"{format_number(start)}GHz"))
        sweep.set("RangeEnd", quote(f"{format_number(stop)}GHz"))
        found = sweep._locate("assign", "RangeStep")
        if found and sweep.get("RangeCount") is None:
            index, statement = found
            sweep.children[index] = f"{statement.indent}RangeCount={count}{statement.eol or sweep.eol}"
        else:
            sweep.remove_key("RangeStep")
            sweep.set("RangeCount", str(count))
        sweep.set("Type", quote(sweep_type))
        return "updated"


def load_document(source: Union[str, os.PathLike, AedtDocument]) -> AedtDocument:
    return source if isinstance(source, AedtDocument) else AedtDocument.load(source)


def iter_blocks(document: AedtDocument) -> Iterable[Block]:
    for item in document.items:
        if isinstance(item, Block):
            yield item
            yield from item.walk()
