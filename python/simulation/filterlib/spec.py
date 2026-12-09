"""Filter specification dataclass (pinned interface contract)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FilterSpec:
    f0_hz: float                 # geometric center frequency
    bw_hz: float                 # equal-ripple bandwidth
    order: int                   # N
    return_loss_db: float        # e.g. 20.0 (positive number)
    tx_zeros: list               # finite tx zeros, lowpass prototype rad/s
    topology: str = "folded"     # "transversal" | "folded"
    technology: str = "microstrip_open_loop"   # | "lumped"
    substrate: dict = None       # e.g. {"name":"RO4350B","er":3.66,"h_mm":0.508,
                                 #       "tand":0.0037,"metal_thickness_um":35}
    z0: float = 50.0
