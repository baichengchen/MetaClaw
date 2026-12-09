"""Core-owned solver vocabulary needed by the read-only AEDT inventory.

The inventory ships independently of MetaMaxwell in the embedded runtime, so
it cannot import campaign contracts just to classify HFSS 3D Layout setup
records.  MetaMaxwell re-exports these constants from its own contract module
to keep the historical API stable.
"""

from __future__ import annotations

from typing import Any, Final


EXTENDED_SOLVER_LANES: Final[dict[str, dict[str, Any]]] = {
    "hfss_3d_layout_fem_terminal": {
        "canonical_name": "HFSS 3D Layout (HFSS 3D FEM solver)",
        "aedt_product": "HFSS 3D Layout",
        "native_solution_type": "Driven Terminal",
        "design_type": "planar_em_circuit",
        "solve_setup_type": "HFSS",
        "field_capable": True,
        "distinct_from": "hfss_driven_terminal",
        "comparison_profiles": [
            "frequency_domain_complex_cartesian_e_h",
            "network_s_parameters_terminal",
        ],
    },
    "planar_em_circuit_pem": {
        "canonical_name": "Planar EM Circuit (PEM)",
        "aedt_product": "HFSS 3D Layout",
        "native_solution_type": "Planar EM",
        "design_type": "planar_em_circuit",
        "solve_setup_type": "PEM",
        "field_capable": False,
        "comparison_profiles": ["network_s_parameters_terminal"],
    },
    "siwave": {
        "canonical_name": "SIwave",
        "aedt_product": "SIwave",
        "native_solution_type": "SIwave",
        "design_type": "planar_em_circuit",
        "solve_setup_type": "SIwave",
        "field_capable": False,
        "comparison_profiles": ["network_s_parameters_terminal"],
    },
}

BENCHMARK_ONLY_SOLVER_LANES: Final[frozenset[str]] = frozenset(
    {"planar_em_circuit_pem", "siwave"}
)
FIELD_CAPABLE_SOLVER_LANES: Final[frozenset[str]] = frozenset(
    {"hfss_driven_modal", "hfss_driven_terminal", "hfss_3d_layout_fem_terminal"}
)


def layout_lane_for_setup_type(solve_setup_type: str) -> str | None:
    """Return an exact 3D Layout lane, failing closed for unknown values."""

    for lane_id, lane in EXTENDED_SOLVER_LANES.items():
        if lane.get("solve_setup_type") == solve_setup_type:
            return lane_id
    return None


__all__ = [
    "BENCHMARK_ONLY_SOLVER_LANES",
    "EXTENDED_SOLVER_LANES",
    "FIELD_CAPABLE_SOLVER_LANES",
    "layout_lane_for_setup_type",
]
