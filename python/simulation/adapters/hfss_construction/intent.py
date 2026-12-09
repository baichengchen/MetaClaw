"""Select construction operations from declared electromagnetic physics."""
from __future__ import annotations


def plan(simir):
    excitations = {item["kind"] for item in simir.get("excitations", [])}
    boundaries = {item["kind"] for item in simir.get("boundaries", [])}
    radiation = "radiation" in boundaries
    if "floquet_port" in excitations:
        family = "periodic_cell"
    elif "plane_wave" in excitations:
        family = "scattering"
    elif excitations & {"wave_port", "lumped_port"}:
        family = "radiating_port_driven" if radiation else "guided_port_driven"
    else:
        family = "explicit_source_contract_required"
    return {
        "family": family,
        "basis": "Declared source excitations and boundaries; not filename inference",
        "excitation_kinds": sorted(excitations),
        "boundary_kinds": sorted(boundaries),
        "description": simir.get("metadata", {}).get("intent", {}),
        "assumptions": simir.get("metadata", {}).get("assumption_ledger", {}),
        "construction_order": ["units_and_parameters", "materials", "geometry", "booleans_and_mesh", "measured_bounds", "boundaries", "excitations", "setups", "save", "fresh_native_reopen"],
    }
