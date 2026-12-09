"""Shared read-only fixtures: optional .aedt files supplied under external-fixtures/."""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
UNIT_CELL = "external-fixtures/unit-cell.aedt"
CANONICAL = "external-fixtures/canonical.aedt"
PATCH_LITERAL = "external-fixtures/patch-literal.aedt"
RFIC_SETTINGS = "external-fixtures/rfic-settings.aedt"
REAL_AEDT = [UNIT_CELL, CANONICAL, PATCH_LITERAL, RFIC_SETTINGS]


def real(relative):
    path = REPO / relative
    if not path.is_file():
        pytest.skip(f"{relative} is not present in this checkout")
    return path


def changed_lines(before: str, after: str):
    a, b = before.split("\n"), after.split("\n")
    assert len(a) == len(b), "line count changed"
    return [(x, y) for x, y in zip(a, b) if x != y]
