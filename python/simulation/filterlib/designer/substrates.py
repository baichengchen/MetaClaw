"""Substrate catalog and resolution for the MetaClaw Intelligent RF Filter Designer.

EM values (eps_r, tan_delta, conductivity) come from the shared material
catalogue (``metaclaw_core.materials``).  Heights, aliases and dispersion notes
are designer-only metadata kept here.

Unknown substrate names fail closed and return None (never a silent default).
Non-catalog heights are permitted only if explicitly stated by the user and
are recorded as assumptions.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from metaclaw_core import materials as _cat

from .contracts import Substrate

# (filterlib id) -> (catalogue id, variant or None for the canonical record).
_CATALOGUE_MAP: dict[str, tuple[str, str | None]] = {
    "ro4350b": ("ro4350", "filterlib_ro4350b"),
    "ro4003c": ("ro4003", None),
    "fr4": ("fr4_epoxy", None),
    "rt5880": ("rt5880", None),
    "pla": ("pla", "filterlib_pla_2_45ghz"),
}


def _em(cat_id: str, variant: str | None) -> tuple[float, float, float]:
    """Read eps_r, tan_delta, conductivity from the shared catalogue."""
    row = _cat.record(cat_id, variant)
    loss = row["loss"]
    tan_delta = loss["tan_delta"] if loss["kind"] == "loss_tangent" else 0.0
    copper = _cat.record("copper")
    sigma = copper["loss"]["sigma_s_m"]
    return row["epsilon_r"], tan_delta, sigma


@dataclass(frozen=True)
class SubstrateDefinition:
    """Library entry defining a substrate family and standard thicknesses."""
    id: str
    display_name: str
    catalogue_id: str
    catalogue_variant: str | None
    standard_heights_m: tuple[float, ...]
    default_height_m: float
    copper_thickness_m: float = 35.0e-6
    roughness_rms_m: float = 0.0
    dispersion_note: str = ""
    aliases: tuple[str, ...] = ()

    @property
    def eps_r(self) -> float:
        return _em(self.catalogue_id, self.catalogue_variant)[0]

    @property
    def tan_delta(self) -> float:
        return _em(self.catalogue_id, self.catalogue_variant)[1]

    @property
    def conductivity_s_per_m(self) -> float:
        return _em(self.catalogue_id, self.catalogue_variant)[2]

    @property
    def source(self) -> str:
        return f"library:{self.id}"


_DEFINITIONS: tuple[SubstrateDefinition, ...] = (
    SubstrateDefinition(
        id="ro4350b",
        display_name="Rogers RO4350B",
        catalogue_id="ro4350",
        catalogue_variant="filterlib_ro4350b",
        standard_heights_m=(
            0.168e-3,
            0.254e-3,
            0.338e-3,
            0.508e-3,
            0.762e-3,
            1.524e-3,
        ),
        default_height_m=0.762e-3,
        copper_thickness_m=35.0e-6,
        dispersion_note=(
            "Rogers RO4350B: Design Dk 3.66 at 10 GHz (process Dk 3.48 ± 0.05). "
            "tanδ 0.0037 at 10 GHz. Stable ceramic/hydrocarbon laminate for microwave applications."
        ),
        aliases=(
            "ro4350b",
            "ro4350",
            "ro 4350b",
            "ro 4350",
            "ro-4350b",
            "ro-4350",
            "rogers 4350b",
            "rogers 4350",
            "rogers4350b",
            "rogers4350",
            "4350b",
            "4350",
        ),
    ),
    SubstrateDefinition(
        id="ro4003c",
        display_name="Rogers RO4003C",
        catalogue_id="ro4003",
        catalogue_variant=None,
        standard_heights_m=(
            0.203e-3,
            0.305e-3,
            0.406e-3,
            0.508e-3,
            0.813e-3,
            1.524e-3,
        ),
        default_height_m=0.813e-3,
        copper_thickness_m=35.0e-6,
        dispersion_note=(
            "Rogers RO4003C: Design Dk 3.55 at 10 GHz (process Dk 3.38 ± 0.05). "
            "tanδ 0.0027 at 10 GHz. High-frequency hydrocarbon/ceramic laminate."
        ),
        aliases=(
            "ro4003c",
            "ro4003",
            "ro 4003c",
            "ro 4003",
            "ro-4003c",
            "ro-4003",
            "rogers 4003c",
            "rogers 4003",
            "rogers4003c",
            "rogers4003",
            "4003c",
            "4003",
        ),
    ),
    SubstrateDefinition(
        id="fr4",
        display_name="FR-4 Standard",
        catalogue_id="fr4_epoxy",
        catalogue_variant=None,
        standard_heights_m=(
            0.4e-3,
            0.6e-3,
            0.8e-3,
            1.0e-3,
            1.2e-3,
            1.6e-3,
            2.0e-3,
        ),
        default_height_m=1.6e-3,
        copper_thickness_m=35.0e-6,
        dispersion_note=(
            "FR-4 dispersion and loss warning: εr varies widely (4.3 to 4.6, nominal 4.4) with "
            "resin content, weave, and frequency. High loss tangent tanδ ~ 0.02 causes significant "
            "insertion loss above 2 GHz. Inappropriate for narrowband microwave resonators."
        ),
        aliases=(
            "fr4",
            "fr-4",
            "fr 4",
            "fr-4 standard",
            "fr4 standard",
            "flame retardant 4",
        ),
    ),
    SubstrateDefinition(
        id="rt5880",
        display_name="Rogers RT/duroid 5880",
        catalogue_id="rt5880",
        catalogue_variant=None,
        standard_heights_m=(
            0.127e-3,
            0.254e-3,
            0.381e-3,
            0.508e-3,
            0.787e-3,
            1.575e-3,
        ),
        default_height_m=0.508e-3,
        copper_thickness_m=35.0e-6,
        dispersion_note=(
            "Rogers RT/duroid 5880: PTFE glass microfiber composite, εr 2.20 ± 0.02, "
            "tanδ 0.0009 at 10 GHz. Exceptionally low loss, isotropic dielectric."
        ),
        aliases=(
            "rt5880",
            "rt 5880",
            "rt-5880",
            "rt/duroid 5880",
            "rt/duroid5880",
            "rt duroid 5880",
            "rt-duroid-5880",
            "duroid 5880",
            "duroid5880",
            "rogers 5880",
            "rogers rt5880",
            "5880",
        ),
    ),
    SubstrateDefinition(
        id="pla",
        display_name="3D-Printed PLA",
        catalogue_id="pla",
        catalogue_variant="filterlib_pla_2_45ghz",
        standard_heights_m=(
            1.0e-3,
            1.6e-3,
            2.0e-3,
        ),
        default_height_m=1.0e-3,
        copper_thickness_m=35.0e-6,
        dispersion_note=(
            "3D-printed PLA microstrip: εr 2.70, tanδ 0.009 at 2.45 GHz per MetaClaw filterlib "
            "retained evidence. Permittivity depends on infill percentage and printing raster orientation."
        ),
        aliases=(
            "pla",
            "3d-printed pla",
            "3d printed pla",
            "pla plastic",
            "polylactic acid",
        ),
    ),
)


# Build alias lookup table
_ALIAS_MAP: dict[str, SubstrateDefinition] = {}
for _defn in _DEFINITIONS:
    _ALIAS_MAP[_defn.id] = _defn
    for _alias in _defn.aliases:
        _ALIAS_MAP[_alias] = _defn


def _normalize_name(name: str) -> str:
    s = name.lower().strip()
    # Normalize punctuation and extra spaces
    s = re.sub(r"[\s_]+", " ", s)
    return s


def lookup(name: str, height_m: float | None = None) -> tuple[Substrate, list[str]] | None:
    """Resolve a substrate name alias and height to a validated Substrate record.

    Parameters
    ----------
    name : str
        Substrate identifier or common name (e.g. "RO4350B", "FR-4", "rt5880", "PLA").
    height_m : float | None, optional
        Dielectric height in metres. If None, the library's default catalog height is used.
        If a non-catalog height is provided, it is accepted and documented in the returned notes.

    Returns
    -------
    tuple[Substrate, list[str]] | None
        Pair of (Substrate, notes) if resolved, or None if unknown.
        Notes contain assumption / warning messages for the intent parser.
    """
    if not isinstance(name, str):
        return None

    clean = _normalize_name(name)
    defn = _ALIAS_MAP.get(clean)
    if defn is None:
        # Try stripping leading 'rogers ' or hyphens
        clean_no_hyphen = clean.replace("-", "")
        defn = _ALIAS_MAP.get(clean_no_hyphen)
    if defn is None:
        return None

    notes: list[str] = []

    # Include dispersion note if present
    if defn.dispersion_note:
        notes.append(defn.dispersion_note)

    if height_m is None:
        selected_height = defn.default_height_m
        notes.append(
            f"Using standard catalog default height {selected_height * 1e3:.3g} mm for {defn.display_name}."
        )
    else:
        # Check if height matches any standard catalog height within 1 µm
        matched_standard = None
        for std_h in defn.standard_heights_m:
            if math.isclose(height_m, std_h, abs_tol=1.0e-6):
                matched_standard = std_h
                break

        if matched_standard is not None:
            selected_height = matched_standard
            notes.append(
                f"Selected catalog thickness {selected_height * 1e3:.3g} mm for {defn.display_name}."
            )
        else:
            selected_height = float(height_m)
            notes.append(
                f"User stated non-catalog height {selected_height * 1e3:.3g} mm for {defn.display_name} "
                f"(catalog heights: {', '.join(f'{h*1e3:.3g} mm' for h in defn.standard_heights_m)})."
            )

    sub = Substrate(
        id=defn.id,
        eps_r=defn.eps_r,
        tan_delta=defn.tan_delta,
        height_m=selected_height,
        copper_thickness_m=defn.copper_thickness_m,
        conductivity_s_per_m=defn.conductivity_s_per_m,
        roughness_rms_m=defn.roughness_rms_m,
        source=defn.source,
        dispersion_note=defn.dispersion_note,
    ).validate()

    return sub, notes


def list_substrates() -> list[dict]:
    """Return catalog metadata for all registered substrates."""
    return [
        {
            "id": d.id,
            "display_name": d.display_name,
            "eps_r": d.eps_r,
            "tan_delta": d.tan_delta,
            "standard_heights_m": list(d.standard_heights_m),
            "default_height_m": d.default_height_m,
            "copper_thickness_m": d.copper_thickness_m,
            "conductivity_s_per_m": d.conductivity_s_per_m,
            "source": d.source,
            "dispersion_note": d.dispersion_note,
        }
        for d in _DEFINITIONS
    ]
