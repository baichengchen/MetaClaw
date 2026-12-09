"""
Surface phase calculator for 3D-printed metasurfaces.

Computes the 2D phase array needed to steer a reflected beam from a given
incident direction to a desired reflection direction, then maps those phases
to physical cuboid heights for fabrication.

Physics basis (MilliMirror, Qian et al., MobiCom '22):
  - Phase shift per element = 2*pi * d * (sin(ref) - sin(inc))  per axis
  - Cuboid height from phase:  h = (phase / 2*pi) * lambda / sqrt(eps_r)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

C_LIGHT_M_S = 299_792_458.0


class SurfacePhaseCalculator:
    """Calculate the per-element phase and height arrays for a metasurface."""

    def __init__(
        self,
        surface_size: int = 32,
        frequency_ghz: float = 60.0,
        element_spacing: float = 0.5,
        incident_angle: Sequence[float] = (0.0, 0.0),
        reflection_angle: Sequence[float] = (0.0, 0.0),
        substrate_er: float = 2.55,
    ) -> None:
        """
        Args:
            surface_size: Number of elements per side (NxN grid).
            frequency_ghz: Operating frequency in GHz.
            element_spacing: Element centre-to-centre spacing in wavelengths
                (0.5 = half-wavelength at *frequency_ghz*).
            incident_angle: [azimuth_deg, elevation_deg] of the incident wave.
            reflection_angle: [azimuth_deg, elevation_deg] of the desired
                reflected beam.
            substrate_er: Relative permittivity of the dielectric substrate.
        """
        self.surface_size = int(surface_size)
        self.frequency_ghz = float(frequency_ghz)
        self.element_spacing = float(element_spacing)
        self.incident_angle = (float(incident_angle[0]), float(incident_angle[1]))
        self.reflection_angle = (float(reflection_angle[0]), float(reflection_angle[1]))
        self.substrate_er = float(substrate_er)

        self.wavelength_mm = C_LIGHT_M_S / (self.frequency_ghz * 1e9) * 1e3
        self.element_pitch_mm = self.element_spacing * self.wavelength_mm

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def calculate_phase_array(self) -> np.ndarray:
        """Return the 2-D phase array in **radians** (shape ``[N, N]``).

        The phase gradient follows standard metasurface theory:
            phase_x = 2*pi * x * (sin(ref_az) - sin(inc_az))
            phase_y = 2*pi * y * (sin(ref_el) - sin(inc_el))
        where *x* and *y* are element positions in wavelengths.
        """
        n = self.surface_size
        min_coord = -n / 2 + 0.5
        max_coord = n / 2 - 0.5

        coords = np.arange(min_coord, max_coord + 1)
        x, y = np.meshgrid(coords, coords)

        x = x * self.element_spacing
        y = y * self.element_spacing

        inc_az_rad = np.deg2rad(self.incident_angle[0])
        inc_el_rad = np.deg2rad(self.incident_angle[1])
        ref_az_rad = np.deg2rad(self.reflection_angle[0])
        ref_el_rad = np.deg2rad(self.reflection_angle[1])

        phase_x = 2.0 * np.pi * x * (np.sin(ref_az_rad) - np.sin(inc_az_rad))
        phase_y = 2.0 * np.pi * y * (np.sin(ref_el_rad) - np.sin(inc_el_rad))

        return phase_x + phase_y

    def phase_to_height(
        self,
        phase_array: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Convert a phase array (radians) to cuboid heights in mm.

        Uses the MilliMirror closed-form model (Eq. 2-3, Qian et al.):
            Z_s  = j * Z_0 / sqrt(er) * tan(2*pi*sqrt(er)*t_d / lambda)
            Gamma = e^{-j*2*arctan( (1/sqrt(er)) * tan(sqrt(er)*k0*t_d) )}

        For the simplified linear mapping the full 2*pi phase cycle
        corresponds to one guided wavelength inside the substrate:
            lambda_guided = lambda_free / sqrt(er)
        So:
            height = (phase_wrapped / (2*pi)) * lambda_guided
        """
        if phase_array is None:
            phase_array = self.calculate_phase_array()

        wrapped = phase_array % (2.0 * np.pi)
        lambda_guided = self.wavelength_mm / np.sqrt(self.substrate_er)
        heights = (wrapped / (2.0 * np.pi)) * lambda_guided
        return heights

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def element_positions_mm(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (x, y) arrays of element centre positions in mm."""
        n = self.surface_size
        half = (n - 1) * self.element_pitch_mm / 2.0
        coords = np.linspace(-half, half, n)
        return np.meshgrid(coords, coords)

    def surface_extent_mm(self) -> Tuple[float, float]:
        """Total physical surface width and height in mm."""
        side = self.surface_size * self.element_pitch_mm
        return (side, side)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise current config + results to a JSON-safe dict."""
        phases = self.calculate_phase_array()
        heights = self.phase_to_height(phases)
        w, h = self.surface_extent_mm()
        return {
            "surface_size": self.surface_size,
            "frequency_ghz": self.frequency_ghz,
            "wavelength_mm": round(self.wavelength_mm, 4),
            "element_spacing_wl": self.element_spacing,
            "element_pitch_mm": round(self.element_pitch_mm, 4),
            "incident_angle_deg": list(self.incident_angle),
            "reflection_angle_deg": list(self.reflection_angle),
            "substrate_er": self.substrate_er,
            "surface_width_mm": round(w, 4),
            "surface_height_mm": round(h, 4),
            "phase_array_rad": phases.tolist(),
            "height_array_mm": heights.tolist(),
            "height_min_mm": round(float(np.min(heights)), 4),
            "height_max_mm": round(float(np.max(heights)), 4),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SurfacePhaseCalculator":
        """Reconstruct a calculator from a serialised dict."""
        return cls(
            surface_size=d["surface_size"],
            frequency_ghz=d["frequency_ghz"],
            element_spacing=d["element_spacing_wl"],
            incident_angle=d["incident_angle_deg"],
            reflection_angle=d["reflection_angle_deg"],
            substrate_er=d["substrate_er"],
        )
