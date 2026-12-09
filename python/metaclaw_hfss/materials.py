"""Standard isotropic material definitions that may be injected as project materials.

Values are the nominal room-temperature constants of the like-named AEDT
system-library entries. They are simple scalars; dispersive or measured data
must come from the caller.
"""
from __future__ import annotations

STANDARD_MATERIALS: dict[str, dict[str, float]] = {
    "vacuum": {"permittivity": 1.0},
    "air": {"permittivity": 1.0006, "permeability": 1.0000004},
    "pec": {"conductivity": 1e30},
    "copper": {"permittivity": 1.0, "permeability": 0.999991, "conductivity": 58000000.0},
    "aluminum": {"permittivity": 1.0, "permeability": 1.000021, "conductivity": 38000000.0},
    "gold": {"permittivity": 1.0, "permeability": 0.99996, "conductivity": 41000000.0},
    "silver": {"permittivity": 1.0, "permeability": 0.99998, "conductivity": 61000000.0},
    "FR4_epoxy": {"permittivity": 4.4, "permeability": 1.0, "conductivity": 0.0,
                  "dielectric_loss_tangent": 0.02},
    "Rogers RO4003 (tm)": {"permittivity": 3.55, "permeability": 1.0, "conductivity": 0.0,
                           "dielectric_loss_tangent": 0.0027},
    "Rogers RT/duroid 5880 (tm)": {"permittivity": 2.2, "permeability": 1.0, "conductivity": 0.0,
                                   "dielectric_loss_tangent": 0.0009},
    "Teflon (tm)": {"permittivity": 2.1, "permeability": 1.0, "conductivity": 0.0,
                    "dielectric_loss_tangent": 0.001},
    "silicon": {"permittivity": 11.9, "permeability": 1.0, "conductivity": 0.0},
    "Al2_O3_ceramic": {"permittivity": 9.8, "permeability": 1.0, "conductivity": 0.0},
}


def standard_material(name: str) -> tuple[str, dict[str, float]] | None:
    """Case-insensitive lookup; returns the canonical name and a copy of its properties."""
    for key, properties in STANDARD_MATERIALS.items():
        if key.casefold() == str(name).casefold():
            return key, dict(properties)
    return None
