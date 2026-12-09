"""Match saved-project solution types using the canonical HFSS vocabulary.

AEDT uses several names for driven modal and terminal solutions. Geometry
admission reads those names from ``metaclaw_hfss.solution_types``.
"""

from __future__ import annotations

from metaclaw_hfss.solution_types import ACCEPTED_NATIVE_SOLUTION_TYPES

__all__ = ["accepted_native_solution_types", "is_accepted_solution_type"]


def accepted_native_solution_types() -> tuple[str, ...]:
    """The canonical tuple, imported. Never a local literal."""
    return tuple(ACCEPTED_NATIVE_SOLUTION_TYPES)


def is_accepted_solution_type(text: str) -> tuple[bool, str | None]:
    """Does the saved file declare a solution type on the accepted list?

    Returns ``(ok, matched_value)``. ``text`` may be a bare solution-type string
    or the whole ``.aedt`` body -- substring matching is used because the file
    writes it as ``SolutionType='HFSS Modal Network'``.
    """
    accepted = accepted_native_solution_types()
    stripped = text.strip().strip("'\"")
    if stripped in accepted:
        return True, stripped
    # Longest first, so "HFSS Modal Network" wins over "Modal".
    for value in sorted(accepted, key=len, reverse=True):
        if value in text:
            return True, value
    return False, None


if __name__ == "__main__":
    types = accepted_native_solution_types()
    print(f"imported {len(types)} accepted solution types from the package:")
    for t in types:
        print(f"  {t}")
    for probe, expect in (
        ("SolutionType='HFSS Modal Network'", True),
        ("SolutionType='DrivenModal'", True),
        ("SolutionType='Eigenmode'", False),
    ):
        ok, matched = is_accepted_solution_type(probe)
        flag = "PASS" if ok is expect else "FAIL"
        print(f"[{flag}] {probe:<38} -> accepted={ok} matched={matched!r}")
