"""Zero-dependency offline Ansys `.aedt` text project inspector."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DESIGN_RE = re.compile(r"^\s*\$begin 'HFSSModel'\s*$")
_NAME_RE = re.compile(r"^\s*Name='([^']+)'\s*$")
_VAR_RE = re.compile(r"^\s*VariableProp\('([^']+)',\s*'[^']*',\s*'[^']*',\s*'([^']*)'\)")
_SOLUTION_RE = re.compile(r"^\s*SolutionType='([^']+)'\s*$")
_SETUP_RE = re.compile(r"^\s*\$begin '([^']+)'\s*$")


@dataclass(frozen=True)
class AedtSummary:
    """Compact offline summary of an Ansys `.aedt` text project."""

    path: str | None
    designs: tuple[str, ...]
    solution_types: tuple[str, ...]
    variables: dict[str, str]
    line_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "designs": list(self.designs),
            "solution_types": list(self.solution_types),
            "variables": dict(self.variables),
            "line_count": self.line_count,
        }


def parse_aedt_text(text: str, *, path: str | None = None) -> AedtSummary:
    """Parse key metadata (designs, solution types, variables) from `.aedt` text offline."""
    designs: list[str] = []
    solution_types: list[str] = []
    variables: dict[str, str] = {}
    lines = text.splitlines()
    expect_design_name = False

    for line in lines:
        if _DESIGN_RE.match(line):
            expect_design_name = True
            continue
        if expect_design_name:
            m_name = _NAME_RE.match(line)
            if m_name:
                designs.append(m_name.group(1))
                expect_design_name = False
                continue
        m_sol = _SOLUTION_RE.match(line)
        if m_sol:
            sol = m_sol.group(1)
            if sol not in solution_types:
                solution_types.append(sol)
            continue
        m_var = _VAR_RE.match(line)
        if m_var:
            variables[m_var.group(1)] = m_var.group(2)

    return AedtSummary(
        path=path,
        designs=tuple(designs),
        solution_types=tuple(solution_types),
        variables=variables,
        line_count=len(lines),
    )


def inspect_aedt(path: str | Path) -> AedtSummary:
    """Read and summarize an Ansys `.aedt` project file offline (no Ansys license required)."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return parse_aedt_text(text, path=str(file_path))
