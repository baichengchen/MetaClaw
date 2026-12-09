"""Sionna RT ray-tracing backend for MetaClaw.

Sionna RT (https://github.com/NVlabs/sionna) is NVIDIA's differentiable
ray tracer for radio propagation modeling.  While MetaClaw's other engines
(HFSS, WiTwin, OpenEMS) simulate unit-cell EM behaviour, Sionna RT
simulates how a metasurface performs in a real environment — room-level
ray tracing, RIS phase optimization, and channel impulse response.

Public entry points follow the EngineBackend interface:
    1. ``model()``  – build scene (load environment, place TX/RX/RIS)
    2. ``solve()``  – run ray tracing (PathSolver)
    3. ``report()`` – extract channel metrics (CIR, path gain, coverage map)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from modules.engine_registry import EngineBackend, load_skill_json
from modules.simulation_outcome import failure_outcome, preparation_outcome

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sionna availability check
# ---------------------------------------------------------------------------
SIONNA_AVAILABLE = False
SIONNA_VERSION = "unknown"
try:
    import sionna
    SIONNA_VERSION = getattr(sionna, "__version__", "unknown")

    # Try importing RT components
    from sionna.rt import (
        Scene,
        Transmitter,
        Receiver,
        PlanarArray,
        PathSolver,
    )
    SIONNA_AVAILABLE = True
    logger.info("Sionna RT loaded successfully (v%s)", SIONNA_VERSION)
except ImportError as exc:
    logger.warning("Sionna RT not installed -- sionna backend disabled: %s", exc)

# ---------------------------------------------------------------------------
# Results directories
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
SIONNA_PROJECTS_DIR = RESULTS_DIR / "sionna_projects"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SIONNA_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_global_scene: Optional[Any] = None
_global_paths: Optional[Any] = None
_global_project_tag: Optional[str] = None
_global_metadata: Optional[Dict[str, Any]] = None

# ---------------------------------------------------------------------------
# Default scene configs
# ---------------------------------------------------------------------------
DEFAULT_RIS_CONFIG = {
    "num_rows": 16,
    "num_cols": 16,
    "element_spacing": 0.5,  # in wavelengths
    "position": [0, 0, 2.5],  # metres
    "orientation": [0, 0, 0],  # Euler angles (degrees)
}

DEFAULT_TX_CONFIG = {
    "position": [-5, 0, 3],
    "num_rows": 1,
    "num_cols": 1,
}

DEFAULT_RX_CONFIG = {
    "position": [5, 0, 1.5],
    "num_rows": 1,
    "num_cols": 1,
}


# ---------------------------------------------------------------------------
# Standalone analytical utility (never routed through the Sionna RT engine)
# ---------------------------------------------------------------------------
def _analytical_ris_channel(
    frequency_ghz: float,
    tx_pos: List[float],
    rx_pos: List[float],
    ris_pos: List[float],
    num_elements: int,
    *,
    freq_points: int = 201,
    bw_ghz: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Return an analytical RIS-assisted channel estimate for diagnostics.

    ``SionnaEngineBackend`` intentionally never calls this function. Native
    scene or PathSolver failures are terminal and cannot activate an estimate.

    Uses the far-field RIS path gain model:
        PG_RIS = (N * lambda / (4*pi))^2 / (d_tx_ris * d_ris_rx)^2

    where N is the number of RIS elements (assuming ideal phase alignment).
    """
    c0 = 299_792_458.0
    f_center = frequency_ghz * 1e9
    lam = c0 / f_center

    # Distances
    tx = np.array(tx_pos)
    rx = np.array(rx_pos)
    ris = np.array(ris_pos)
    d_tx_ris = np.linalg.norm(tx - ris)
    d_ris_rx = np.linalg.norm(ris - rx)
    d_los = np.linalg.norm(tx - rx)

    # Frequency sweep
    f_low = max(1e9, f_center - bw_ghz / 2 * 1e9)
    f_high = f_center + bw_ghz / 2 * 1e9
    freqs = np.linspace(f_low, f_high, freq_points)
    lam_sweep = c0 / freqs

    # Free-space path loss (LOS)
    fspl_los = (4 * np.pi * d_los / lam_sweep) ** 2
    pg_los_db = -10 * np.log10(fspl_los + 1e-30)

    # RIS-assisted path gain (ideal phase alignment)
    pg_ris = (num_elements * lam_sweep / (4 * np.pi)) ** 2 / (d_tx_ris * d_ris_rx) ** 2
    pg_ris_db = 10 * np.log10(pg_ris + 1e-30)

    # Combined (coherent sum approximation)
    pg_total_linear = 1 / fspl_los + pg_ris
    pg_total_db = 10 * np.log10(pg_total_linear + 1e-30)

    return {
        "freq_ghz": freqs / 1e9,
        "path_gain_los_db": pg_los_db,
        "path_gain_ris_db": pg_ris_db,
        "path_gain_total_db": pg_total_db,
        "d_tx_ris_m": float(d_tx_ris),
        "d_ris_rx_m": float(d_ris_rx),
        "d_los_m": float(d_los),
        "num_elements": num_elements,
    }


# ---------------------------------------------------------------------------
# EngineBackend implementation
# ---------------------------------------------------------------------------
class SionnaEngineBackend(EngineBackend):
    """Sionna RT ray-tracing engine for MetaClaw."""

    engine_name = "sionna"

    def model(self, skill_key, overrides, log, phase=None):
        global _global_scene, _global_paths, _global_project_tag, _global_metadata

        overrides = self.merge_skill_overrides(skill_key, overrides)
        skill = load_skill_json(skill_key)
        defaults = skill.get("defaults", {})
        canonical = skill.get("canonical", {})
        params = {**defaults, **{k: v for k, v in overrides.items() if v is not None and v != ""}}

        _global_scene = None
        _global_paths = None
        _global_project_tag = None
        _global_metadata = None
        if not SIONNA_AVAILABLE:
            message = (
                "Sionna RT is not installed; native ray tracing is unavailable. "
                "No analytical fallback was run."
            )
            log(f"[sionna] {message}")
            return {
                "success": False,
                "engine": "sionna",
                "error": message,
                "failure": {
                    "category": "engine_unavailable",
                    "message": message,
                    "retryable": False,
                    "evidence": [],
                },
            }

        freq = float(params.get("frequency_ghz", canonical.get("frequency", {}).get("center_ghz", 60.0)))
        tag = f"sionna_{skill_key}_{freq:g}GHz_{int(time.time())}"

        if phase:
            phase("Building Scene", f"Sionna RT scene for {skill_key}", 0.2)

        # RIS config from overrides or defaults
        ris_rows = int(params.get("ris_rows", DEFAULT_RIS_CONFIG["num_rows"]))
        ris_cols = int(params.get("ris_cols", DEFAULT_RIS_CONFIG["num_cols"]))
        num_elements = ris_rows * ris_cols

        metadata = {
            "skill_key": skill_key,
            "frequency_ghz": freq,
            "ris_elements": num_elements,
            "ris_rows": ris_rows,
            "ris_cols": ris_cols,
            "tx_position": DEFAULT_TX_CONFIG["position"],
            "rx_position": DEFAULT_RX_CONFIG["position"],
            "ris_position": DEFAULT_RIS_CONFIG["position"],
        }

        if num_elements > 0:
            message = (
                "The registered Sionna RT adapter has no reviewed native RIS geometry/material "
                "translator. A free-space TX/RX scene cannot represent the requested RIS, so "
                "execution is blocked."
            )
            log(f"[sionna] {message}")
            return {
                "success": False,
                "engine": "sionna",
                "error": message,
                "failure": {
                    "category": "unsupported_geometry_semantics",
                    "message": message,
                    "retryable": False,
                    "evidence": [],
                },
            }

        try:
            return self._model_sionna(skill_key, params, metadata, tag, log, phase)
        except Exception as exc:
            message = f"Sionna RT scene construction failed: {exc}. No analytical fallback was run."
            log(f"[sionna] {message}")
            return {
                "success": False,
                "engine": "sionna",
                "error": message,
                "failure": {
                    "category": "native_scene_failure",
                    "message": message,
                    "retryable": False,
                    "evidence": [],
                },
            }

    def _model_sionna(self, skill_key, params, metadata, tag, log, phase_cb):
        """Build a real Sionna RT scene."""
        global _global_scene, _global_paths, _global_project_tag, _global_metadata
        from sionna.rt import Scene, Transmitter, Receiver, PlanarArray

        freq = metadata["frequency_ghz"] * 1e9

        # Load a built-in scene or create empty
        scene = Scene()
        scene.frequency = freq

        # TX/RX arrays
        scene.tx_array = PlanarArray(
            num_rows=DEFAULT_TX_CONFIG["num_rows"],
            num_cols=DEFAULT_TX_CONFIG["num_cols"],
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="iso",
            polarization="V",
        )
        scene.rx_array = PlanarArray(
            num_rows=DEFAULT_RX_CONFIG["num_rows"],
            num_cols=DEFAULT_RX_CONFIG["num_cols"],
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="iso",
            polarization="V",
        )

        # Place TX and RX
        tx = Transmitter("tx", position=DEFAULT_TX_CONFIG["position"])
        rx = Receiver("rx", position=DEFAULT_RX_CONFIG["position"])
        scene.add(tx)
        scene.add(rx)

        _global_scene = scene
        _global_paths = None
        _global_project_tag = tag
        _global_metadata = metadata

        log(f"[sionna] Sionna RT scene built: TX at {DEFAULT_TX_CONFIG['position']}, RX at {DEFAULT_RX_CONFIG['position']}")
        return {
            "success": True,
            "engine": "sionna",
            "mode": "sionna_rt",
            "project_name": tag,
            "geometry_objects": ["TX", "RX"],
            "stage": "native_scene_prepared",
            "execution_mode": "scene_preparation_only",
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "outcome_contract": preparation_outcome("native_scene_prepared"),
            "message": (
                f"Sionna RT free-space TX/RX scene '{tag}' created for review; PathSolver "
                "execution is disabled until a reviewed runtime and evidence lifecycle exists."
            ),
        }

    def solve(self, log, phase=None):
        global _global_paths
        _global_paths = None
        message = (
            "Sionna RT native solve is disabled: MetaClaw has no reviewed, hash-bound "
            "Sionna/Mitsuba runtime profile, isolated execution contract, or certified "
            "path/CIR semantics verifier. Scene preparation does not authorize PathSolver."
        )
        log(f"[sionna] {message}")
        if phase:
            phase("Sionna RT Blocked", "Native PathSolver execution is not authorized.", 1.0)
        return {
            "success": False,
            "engine": "sionna",
            "stage": "native_solver_launch_blocked",
            "execution_mode": "scene_preparation_only",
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
                    "isolated_execution_supervision_missing",
                    "scientific_result_verifier_missing",
                ],
            },
        }

    def report(self, log, phase=None):
        if _global_paths is None:
            return {"success": False, "error": "No Sionna solve result. Run solve first."}

        tag = _global_project_tag or "sionna_report"

        if phase:
            phase("Generating Report", "Writing channel metrics CSV.", 0.9)

        # A dictionary is the old analytical fallback representation.  Keep
        # rejecting it even if stale in-process state or a test injects one.
        if isinstance(_global_paths, dict):
            message = (
                "Analytical Sionna fallback state is not an accepted native ray-tracing "
                "result and cannot be reported as solver output."
            )
            log(f"[sionna] {message}")
            return {
                "success": False,
                "engine": "sionna",
                "error": message,
                "failure": {
                    "category": "surrogate_result_rejected",
                    "message": message,
                    "retryable": False,
                    "evidence": [],
                },
            }

        # Handle real Sionna paths object
        try:
            cir = _global_paths.cir(out_type="numpy")
            csv_path = REPORTS_DIR / f"{tag}_cir.csv"

            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["tap_index", "magnitude", "delay_ns"])
                # Flatten CIR data
                a, tau = cir
                for i in range(min(len(tau.flat), 100)):
                    writer.writerow([i, f"{abs(a.flat[i]):.6e}", f"{tau.flat[i] * 1e9:.4f}"])

            log(f"[sionna] CIR report: {csv_path.name}")
            return {
                "success": True,
                "engine": "sionna",
                "report_file": str(csv_path),
                "parameters_exported": ["CIR"],
                "result_semantics_verified": False,
                "message": (
                    f"Uncertified Sionna RT channel impulse response saved to {csv_path.name}."
                ),
            }
        except Exception as exc:
            return {"success": False, "error": f"Report generation failed: {exc}"}
