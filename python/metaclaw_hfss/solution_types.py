"""Native AEDT solution-type names accepted by the HFSS geometry guards."""

from typing import Final


ACCEPTED_NATIVE_SOLUTION_TYPES: Final = (
    "DrivenModal",
    "DrivenTerminal",
    "Modal",
    "Terminal",
    "HFSS Modal Network",
    "HFSS Terminal Network",
    "HFSS Hybrid Modal Network",
    "HFSS Hybrid Terminal Network",
)
