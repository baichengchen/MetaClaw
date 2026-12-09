"""OpenEMS / CSXCAD simulation backend for MetaClaw.

Uses the open-source FDTD solver OpenEMS with CSXCAD geometry definitions.
The module follows the same three-step convention as the HFSS and Witwin
backends so the engine registry can dispatch to it transparently.

    1. ``model()``  – build CSXCAD geometry for the unit cell
    2. ``solve()``  – run the openEMS FDTD simulation
    3. ``report()`` – extract S-parameters and write CSV
"""

from __future__ import annotations

import csv
import logging
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from modules.engine_registry import EngineBackend, load_skill_json
from modules.simulation_outcome import failure_outcome, preparation_outcome

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# OpenEMS / CSXCAD availability check
# ---------------------------------------------------------------------------
OPENEMS_AVAILABLE = False
try:
    import CSXCAD
    from CSXCAD import ContinuousStructure
    import openEMS
    from openEMS import openEMS as OpenEMS
    OPENEMS_AVAILABLE = True
    logger.info("OpenEMS + CSXCAD loaded successfully")
except ImportError as exc:
    logger.warning("OpenEMS/CSXCAD not installed -- openems backend disabled: %s", exc)

# ---------------------------------------------------------------------------
# Results directories
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
OPENEMS_PROJECTS_DIR = RESULTS_DIR / "openems_projects"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
OPENEMS_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_global_sim_dir: Optional[Path] = None
_global_fdtd: Optional[Any] = None
_global_csx: Optional[Any] = None
_global_project_tag: Optional[str] = None
_global_metadata: Optional[Dict[str, Any]] = None
_global_solve_result: Optional[Dict[str, Any]] = None

# ---------------------------------------------------------------------------
# Material database (eps_r values for common substrates)
# ---------------------------------------------------------------------------
_SUBSTRATE_ER: Dict[str, float] = {
    "FR4_epoxy": 4.4,
    "Rogers RT/duroid 5880 (tm)": 2.2,
    "silicon": 11.9,
    "alumina": 9.8,
    "ABS": 2.5,
    "PLA": 2.55,
    "Nylon": 2.55,
    "PETG": 2.6,
}


# ---------------------------------------------------------------------------
# Standalone analytical utility (never routed through the OpenEMS engine)
# ---------------------------------------------------------------------------
def _analytical_reflectarray_s11(
    frequency_ghz: float,
    substrate_er: float,
    substrate_thickness_mm: float,
    *,
    freq_points: int = 201,
    bw_ghz: float = 14.0,
) -> Dict[str, np.ndarray]:
    """Return an explicitly analytical grounded-slab estimate for diagnostics.

    This helper is intentionally not called by ``OpenEmsEngineBackend``.
    Native OpenEMS failures are terminal and cannot activate this estimate.
    """
    c0 = 299_792_458.0
    Z0 = 376.73
    d = substrate_thickness_mm * 1e-3
    er = substrate_er
    Z_d = Z0 / math.sqrt(er)

    f_center = frequency_ghz * 1e9
    f_low = max(1e9, f_center - bw_ghz / 2 * 1e9)
    f_high = f_center + bw_ghz / 2 * 1e9
    freqs = np.linspace(f_low, f_high, freq_points)

    beta_d = 2 * np.pi * freqs * math.sqrt(er) / c0
    Z_in = 1j * Z_d * np.tan(beta_d * d)
    gamma = (Z_in - Z0) / (Z_in + Z0)

    return {
        "freq_ghz": freqs / 1e9,
        "s11_mag_db": 20 * np.log10(np.abs(gamma) + 1e-30),
        "s11_phase_deg": np.degrees(np.angle(gamma)),
    }


# ---------------------------------------------------------------------------
# Scene builder: passive cuboid (MilliMirror-style)
# ---------------------------------------------------------------------------
def _build_openems_passive_cuboid(
    cell_width_mm: float,
    cell_height_mm: float,
    substrate_thickness_mm: float,
    substrate_er: float,
    frequency_ghz: float,
    sim_dir: Path,
) -> Dict[str, Any]:
    """Build an OpenEMS FDTD simulation for a grounded dielectric slab.

    Builds a real CSXCAD geometry with waveguide-port excitation and periodic
    boundary conditions. Missing native dependencies are a hard failure; the
    OpenEMS engine never substitutes an analytical result.
    """
    if not OPENEMS_AVAILABLE:
        raise RuntimeError("OpenEMS and CSXCAD are not installed.")

    # Units: mm
    unit = 1e-3  # all dimensions in mm

    cw = cell_width_mm
    ch = cell_height_mm
    st = substrate_thickness_mm

    # Wavelength at center frequency
    wavelength_mm = 299.792458 / frequency_ghz
    mesh_res = wavelength_mm / 20  # λ/20 mesh resolution

    # Air box height above substrate
    air_height = max(st * 10, wavelength_mm * 1.5)

    # Create FDTD object
    fdtd = OpenEMS(NrTS=10000, EndCriteria=1e-4)
    fdtd.SetGaussExcite(frequency_ghz * 1e9, frequency_ghz * 0.5e9)

    # Boundary conditions: PML in z and literal PEC side walls in x/y.
    # PEC is not periodic; callers requesting periodic/Floquet semantics are
    # rejected by the projector before this builder is reached.
    fdtd.SetBoundaryCond(
        ["PEC", "PEC", "PEC", "PEC", "PML_8", "PML_8"]
    )

    # Create CSXCAD structure
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)

    # Ground plane (PEC at z=0)
    ground = csx.AddMetal("GroundPlane")
    ground.AddBox(
        start=[-cw / 2, -ch / 2, -0.015],
        stop=[cw / 2, ch / 2, 0],
        priority=10,
    )

    # Substrate
    substrate = csx.AddMaterial("Substrate", epsilon=substrate_er)
    substrate.AddBox(
        start=[-cw / 2, -ch / 2, 0],
        stop=[cw / 2, ch / 2, st],
        priority=5,
    )

    # Mesh definition
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(unit)

    # X mesh (periodic cell)
    mesh.AddLine("x", np.linspace(-cw / 2, cw / 2, max(3, int(cw / mesh_res) + 1)))
    # Y mesh (periodic cell)
    mesh.AddLine("y", np.linspace(-ch / 2, ch / 2, max(3, int(ch / mesh_res) + 1)))
    # Z mesh (ground → air)
    z_lines = np.concatenate([
        np.linspace(-0.015, 0, 2),
        np.linspace(0, st, max(3, int(st / mesh_res) + 1)),
        np.linspace(st, st + air_height, max(10, int(air_height / mesh_res) + 1)),
    ])
    mesh.AddLine("z", np.unique(z_lines))

    # Waveguide port above substrate
    port_z = st + air_height * 0.1
    port = fdtd.AddLumpedPort(
        port_nr=1,
        R=50,
        start=[-cw / 2, -ch / 2, port_z],
        stop=[cw / 2, ch / 2, port_z],
        p_dir="z",
        excite=1.0,
    )

    # Store globals
    global _global_fdtd, _global_csx
    _global_fdtd = fdtd
    _global_csx = csx

    # Write geometry
    csx_file = sim_dir / "geometry.xml"
    csx.Write2XML(str(csx_file))

    return {
        "success": True,
        "mode": "openems",
        "sim_dir": str(sim_dir),
        "csx_file": str(csx_file),
    }


_PATTERN_BUILDERS = {
    "passive_cuboid": _build_openems_passive_cuboid,
}


# ---------------------------------------------------------------------------
# EngineBackend implementation
# ---------------------------------------------------------------------------
def _read_canonical(skill: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Extract simulation parameters from canonical IR, falling back to defaults."""
    canonical = skill.get("canonical")
    defaults = skill.get("defaults", {})
    params = {**defaults, **{k: v for k, v in overrides.items() if v is not None and v != ""}}

    if canonical:
        uc = canonical.get("unit_cell", {})
        layers = canonical.get("layers", [])
        freq = canonical.get("frequency", {})

        substrate = next((l for l in layers if l.get("role") == "dielectric"), {})
        metal = next((l for l in layers if l.get("role") == "metal"), {})

        params.setdefault("cell_width", uc.get("width_mm", params.get("cell_width", 2.5)))
        params.setdefault("cell_height", uc.get("height_mm", params.get("cell_height", 2.5)))
        params.setdefault("frequency_ghz", freq.get("center_ghz", params.get("frequency_ghz", 60.0)))
        params.setdefault("substrate_er", substrate.get("eps_r", params.get("substrate_er", 2.55)))
        params.setdefault("substrate_thickness", substrate.get("thickness_mm", params.get("substrate_thickness", 1.0)))
        params.setdefault("substrate_material", substrate.get("material", params.get("substrate_material", "PLA")))
        params.setdefault("metal_material", metal.get("material", params.get("metal_material", "copper")))
        params.setdefault(
            "substrate_loss_tangent",
            substrate.get("loss_tangent", params.get("substrate_loss_tangent", 0.0)),
        )
        params["_canonical"] = canonical

    return params


class OpenEmsEngineBackend(EngineBackend):
    """OpenEMS FDTD simulation engine for MetaClaw."""

    engine_name = "openems"

    def model(self, skill_key, overrides, log, phase=None):
        global _global_sim_dir, _global_fdtd, _global_csx
        global _global_project_tag, _global_metadata, _global_solve_result

        if not OPENEMS_AVAILABLE:
            _global_sim_dir = None
            _global_fdtd = None
            _global_csx = None
            _global_project_tag = None
            _global_metadata = None
            _global_solve_result = None
            message = (
                "OpenEMS and CSXCAD are not installed; native execution is unavailable. "
                "No analytical fallback was run."
            )
            log(f"[openems] {message}")
            return {
                "success": False,
                "engine": "openems",
                "error": message,
                "failure": {
                    "category": "engine_unavailable",
                    "message": message,
                    "retryable": False,
                    "evidence": [],
                },
            }

        overrides = self.merge_skill_overrides(skill_key, overrides)
        skill = load_skill_json(skill_key)
        params = _read_canonical(skill, overrides)

        pattern = str(skill.get("hfss_pattern", "passive_cuboid")).strip().lower()
        builder = _PATTERN_BUILDERS.get(pattern)
        if builder is None:
            return {"success": False, "error": f"Pattern '{pattern}' not supported by OpenEMS backend."}

        freq = float(params.get("frequency_ghz", 60.0))
        cw = float(params.get("cell_width", 2.5))
        ch = float(params.get("cell_height", 2.5))
        st = float(params.get("substrate_thickness", 1.0))
        er = float(params.get("substrate_er", _SUBSTRATE_ER.get(str(params.get("substrate_material", "PLA")), 2.55)))

        numeric_inputs = {
            "frequency_ghz": freq,
            "cell_width": cw,
            "cell_height": ch,
            "substrate_thickness": st,
            "substrate_er": er,
        }
        invalid = [
            name
            for name, value in numeric_inputs.items()
            if not math.isfinite(value) or value <= 0.0
        ]
        if invalid:
            return {
                "success": False,
                "engine": "openems",
                "error": "OpenEMS inputs must be finite and positive: " + ", ".join(invalid),
            }

        loss_tangent = float(params.get("substrate_loss_tangent", 0.0))
        if not math.isfinite(loss_tangent) or loss_tangent != 0.0:
            return {
                "success": False,
                "engine": "openems",
                "error": (
                    "This OpenEMS projector does not implement dielectric loss tangent; "
                    "a nonzero value cannot be silently discarded."
                ),
                "failure": {
                    "category": "unsupported_material_semantics",
                    "message": "Nonzero dielectric loss tangent is unsupported.",
                    "retryable": False,
                    "evidence": [],
                },
            }

        metal_material = str(params.get("metal_material", "pec")).strip().lower()
        if metal_material not in {"pec", "perfect electric conductor"}:
            return {
                "success": False,
                "engine": "openems",
                "error": (
                    f"OpenEMS AddMetal represents PEC, not finite-conductivity "
                    f"'{metal_material}'. No PEC substitution was made."
                ),
                "failure": {
                    "category": "unsupported_material_semantics",
                    "message": "Finite-conductivity metal projection is unsupported.",
                    "retryable": False,
                    "evidence": [],
                },
            }

        canonical_payload = params.get("_canonical")
        canonical_boundaries = (
            canonical_payload.get("boundaries", {})
            if isinstance(canonical_payload, dict)
            else {}
        )
        xy_boundary = str(canonical_boundaries.get("xy", "pec")).strip().lower()
        if xy_boundary not in {"pec", "electric"}:
            return {
                "success": False,
                "engine": "openems",
                "error": (
                    f"The OpenEMS projector implements PEC side walls, not '{xy_boundary}' "
                    "XY boundaries. No non-equivalent boundary substitution was made."
                ),
                "failure": {
                    "category": "unsupported_boundary_semantics",
                    "message": "Requested XY boundary semantics are unsupported.",
                    "retryable": False,
                    "evidence": [],
                },
            }

        tag = f"openems_{skill_key}_{freq:g}GHz_{int(time.time())}"
        sim_dir = OPENEMS_PROJECTS_DIR / tag
        sim_dir.mkdir(parents=True, exist_ok=True)

        if phase:
            phase("Building Geometry", f"Creating OpenEMS geometry for {skill_key}.", 0.3)
        log(f"[openems] Building {pattern} geometry: {cw}x{ch} mm, substrate er={er}, t={st} mm, f={freq} GHz")

        try:
            result = builder(
                cell_width_mm=cw,
                cell_height_mm=ch,
                substrate_thickness_mm=st,
                substrate_er=er,
                frequency_ghz=freq,
                sim_dir=sim_dir,
            )
        except Exception as exc:
            logger.exception("OpenEMS model failed")
            return {"success": False, "error": str(exc)}

        _global_sim_dir = sim_dir
        _global_project_tag = tag
        _global_metadata = {
            "skill_key": skill_key,
            "pattern": pattern,
            "frequency_ghz": freq,
            "cell_width_mm": cw,
            "cell_height_mm": ch,
            "substrate_thickness_mm": st,
            "substrate_er": er,
            "substrate_material": str(params.get("substrate_material", "PLA")),
            "mode": result.get("mode", "invalid"),
        }
        _global_solve_result = None

        log(f"[openems] Scene built: {tag} (mode={result.get('mode', 'invalid')})")
        return {
            "success": True,
            "mode": "openems",
            "project_name": tag,
            "project_file": str(sim_dir),
            "geometry_objects": ["GroundPlane", "Substrate"],
            "engine": "openems",
            "stage": "native_project_source_prepared",
            "execution_mode": "project_preparation_only",
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "outcome_contract": preparation_outcome("native_project_source_prepared"),
            "message": (
                f"OpenEMS scene '{tag}' created for review; native FDTD execution "
                "is disabled until a hash-bound runtime and result-evidence lifecycle is packaged."
            ),
        }

    def solve(self, log, phase=None):
        global _global_solve_result
        _global_solve_result = None
        message = (
            "OpenEMS native solve is disabled: MetaClaw has no reviewed, hash-bound "
            "OpenEMS executable/runtime profile, isolated process contract, convergence "
            "readback, or result-semantics verifier. The prepared XML is review-only."
        )
        log(f"[openems] {message}")
        if phase:
            phase("OpenEMS Blocked", "Native FDTD execution is not authorized.", 1.0)
        return {
            "success": False,
            "engine": "openems",
            "stage": "native_solver_launch_blocked",
            "execution_mode": "project_preparation_only",
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "error": message,
            "outcome_contract": failure_outcome("native_solver_launch_blocked"),
            "failure": {
                "category": "native_solver_lifecycle_unimplemented",
                "message": message,
                "retryable": False,
                "evidence": [
                    "reviewed_runtime_identity_missing",
                    "hash_bound_process_supervision_missing",
                    "scientific_result_verifier_missing",
                ],
            },
        }

    def report(self, log, phase=None):
        if _global_solve_result is None:
            return {"success": False, "error": "No OpenEMS solve result. Run solve first."}

        tag = _global_project_tag or "openems_report"
        csv_path = REPORTS_DIR / f"{tag}_S11.csv"

        if phase:
            phase("Generating Reports", "Writing S-parameter CSV.", 0.9)

        freq = _global_solve_result["freq_ghz"]
        mag = _global_solve_result["s11_mag_db"]
        phase_deg = _global_solve_result["s11_phase_deg"]

        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Freq [GHz]", "S11 [dB]", "S11 Phase [deg]"])
            for f, m, p in zip(freq, mag, phase_deg):
                writer.writerow([f"{f:.6f}", f"{m:.4f}", f"{p:.2f}"])

        log(f"[openems] S11 report: {csv_path.name} ({len(freq)} points)")
        return {
            "success": True,
            "report_file": str(csv_path),
            "report_dir": str(REPORTS_DIR),
            "parameters_exported": ["S11"],
            "rows": len(freq),
            "engine": "openems",
            "result_semantics_verified": False,
            "message": (
                f"Uncertified OpenEMS S11 artifact saved to {csv_path.name} "
                f"({len(freq)} frequency points)."
            ),
        }
