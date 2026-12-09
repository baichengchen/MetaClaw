"""Witwin simulation backend for MetaClaw.

This module mirrors the role of ``pyaedt_integration.py`` but drives the
Witwin EM engine instead of ANSYS HFSS.  The public entry points follow the
same three-step convention used by the HFSS modeler so the rest of MetaClaw
can call either backend interchangeably:

    1. ``model_unit_cell_witwin()`` – build scene geometry
    2. ``run_simulation_witwin()``  – execute the EM solve
    3. ``generate_report_witwin()`` – extract S-parameter CSV

API cheat-sheet: legacy witwin.core (<0.3) -> witwin 0.3 + witwin-maxwell 0.4
-----------------------------------------------------------------------------
| Old (witwin.core < 0.3)              | New (witwin.core 0.3 / witwin.maxwell 0.4) |
|--------------------------------------|--------------------------------------------|
| witwin.core.SceneBase(structures,    | witwin.maxwell.Scene(domain, grid,         |
|   sources, monitors, metadata, dev)  |   boundary, structures=, sources=,         |
|                                      |   monitors=, metadata=, device=)           |
| implicit domain from structures      | wm.Domain(bounds=((x0,x1),(y0,y1),(z0,z1)))|
| solver-owned grid                    | wm.GridSpec.uniform(dl) / .auto(...)       |
| metadata-only "floquet_periodic"     | wm.BoundarySpec.faces(default="periodic",  |
|                                      |   num_layers=N, strength=S,                |
|                                      |   z_low="pec", z_high="pml")               |
| sources added by solver              | wm.PlaneWave(direction, polarization,      |
|                                      |   source_time=wm.GaussianPulse(f0,fwidth)) |
| monitors added by solver             | wm.FluxMonitor(name, axis="z", position=,  |
|                                      |   frequencies=[Hz...], normal_direction=)  |
| (no public solve entry)              | sim = wm.Simulation.fdtd(scene,            |
|                                      |   frequencies=[Hz...]); result = wm.run(sim)|
| (no S-parameter path)                | wm.postprocess.compute_s_parameters(       |
|                                      |   result, flux_monitor_name,               |
|                                      |   reference_result=vacuum_run)  (mag only) |
| witwin.core.Material(eps_r, mu_r,    | Material on older cores, PhysicalMaterial  |
|   sigma_e, name)                     |   with volumetric geometry on core 0.4     |
| witwin.core.Box/Structure            | unchanged (re-exported by witwin.maxwell)  |
Notes: FDTD executes on the prebuilt CUDA kernel only (CPU is not supported);
``compute_s_parameters`` returns |S11| (no phase) via flux subtraction against
a reference (vacuum) run at the same monitor plane.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
from metaclaw_core import yaml_io
import logging
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from modules.simulation_outcome import (
    evidence_only_outcome,
    failure_outcome,
    scientific_success_outcome,
)

def _owned_metadata(value):
    """Preserve typed physical metadata; unsupported objects cannot become evidence."""
    if isinstance(value, np.generic):
        return _owned_metadata(value.item())
    if isinstance(value, np.ndarray):
        return _owned_metadata(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_owned_metadata(item) for item in value]
    if isinstance(value, dict):
        return {key: _owned_metadata(item) for key,item in value.items()}
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise ValueError('Unsupported WiTwin evidence metadata: ' + type(value).__name__)


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Witwin availability checks
#
#   WITWIN_AVAILABLE          – the *legacy* witwin.core scene API (< 0.3,
#                               exposing SceneBase) is importable.  witwin
#                               0.3.x removed SceneBase, so this is expected
#                               to be False on current installs.
#   WITWIN_MAXWELL_AVAILABLE  – the witwin-maxwell full-wave package is
#                               importable.  This is the gate for the native
#                               FDTD solve path.
# ---------------------------------------------------------------------------
WITWIN_AVAILABLE = False
WITWIN_MAXWELL_AVAILABLE = False
WITWIN_IMPORT_ERRORS: Dict[str, str] = {}
WITWIN_CORE_VERSION: Optional[str] = None
WITWIN_MAXWELL_VERSION: Optional[str] = None

torch = None  # type: ignore[assignment]
SceneBase = None  # legacy (< 0.3) scene container; kept for the fallback path
Box = Material = Structure = None  # type: ignore[assignment]
_wmx = None  # witwin.maxwell namespace when available
_uses_physical_material = False

try:
    import witwin.core as _core
    from witwin.core import Box, Structure  # noqa: F811
    try:
        from witwin.core import Material  # noqa: F811
    except ImportError:
        from witwin.core import PhysicalMaterial as Material  # noqa: F811
        _uses_physical_material = True

    _core_version = getattr(_core, "__version__", "unknown")
    WITWIN_CORE_VERSION = str(_core_version)
    try:
        from witwin.core import SceneBase  # noqa: F811  (legacy < 0.3 only)

        WITWIN_AVAILABLE = True
        logger.info("Witwin legacy core API loaded (v%s)", _core_version)
    except ImportError as exc:
        WITWIN_IMPORT_ERRORS["witwin.core.SceneBase"] = str(exc)
        logger.info(
            "witwin.core v%s present without SceneBase (>=0.3 core contract); "
            "legacy scene backend disabled",
            _core_version,
        )
except ImportError as exc:
    WITWIN_IMPORT_ERRORS["witwin.core"] = str(exc)
    logger.warning("WiTwin unit-cell geometry API unavailable: %s", exc)

# PyTorch is a large native runtime and is only useful after Witwin's core
# package has been found. Avoid loading it into Flask and unrelated solver
# paths when the optional Witwin engine is absent.
if WITWIN_CORE_VERSION is not None:
    try:
        import torch  # noqa: F811
    except ImportError as exc:  # pragma: no cover - torch is a hard witwin dep
        WITWIN_IMPORT_ERRORS["torch"] = str(exc)

if torch is not None:
    try:
        import witwin.maxwell as _wmx  # noqa: F811

        WITWIN_MAXWELL_AVAILABLE = True
        try:
            WITWIN_MAXWELL_VERSION = importlib.metadata.version("witwin-maxwell")
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover - editable installs
            WITWIN_MAXWELL_VERSION = str(getattr(_wmx, "__version__", "unknown"))
        logger.info(
            "witwin.maxwell loaded -- native full-wave FDTD path enabled "
            "(CUDA available: %s)",
            torch.cuda.is_available(),
        )
    except ImportError as exc:
        WITWIN_IMPORT_ERRORS["witwin.maxwell"] = str(exc)
        if "witwin.core" not in WITWIN_IMPORT_ERRORS:
            logger.warning(
                "witwin.core is installed but witwin.maxwell is not importable; "
                "full-wave path disabled: %s",
                exc,
            )

# ---------------------------------------------------------------------------
# Results directories (mirrors pyaedt_integration layout)
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
WITWIN_PROJECTS_DIR = RESULTS_DIR / "witwin_projects"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
WITWIN_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global state (matches the singleton pattern used by pyaedt_integration)
# ---------------------------------------------------------------------------
_global_scene: Optional[Any] = None
_global_ref_scene: Optional[Any] = None  # vacuum normalization scene (maxwell path)
_global_solve_result: Optional[Dict[str, Any]] = None
_global_project_tag: Optional[str] = None

# ---------------------------------------------------------------------------
# Full-wave solve settings
# ---------------------------------------------------------------------------
_FW_FREQ_POINTS = 11          # frequency samples across the band
_FW_BANDWIDTH_GHZ = 14.0      # analysis band (matches the analytical estimate)
_FW_STEPS_PER_WAVELENGTH = 20  # in the densest dielectric
_FW_PML_LAYERS = 12
_FW_PML_STRENGTH = 1e6
_FDTD_STABLE_ABI_VERSION = "stable_abi_v3"
_FDTD_REQUIRED_STABLE_OPS = (
    "update_magnetic_hx_standard_bounded",
    "update_magnetic_hy_standard_bounded",
    "update_magnetic_hz_standard_bounded",
    "update_electric_ex_standard_bounded",
    "update_electric_ey_standard_bounded",
    "update_electric_ez_standard_bounded",
    "sample_wire_emf",
    "update_wire_state",
    "deposit_wire_current",
)
_SOLVE_EVIDENCE_SCHEMA = "metaclaw.witwin-maxwell-solve-evidence/2.0"
_TAG_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# ---------------------------------------------------------------------------
# Material database (maps MetaClaw material names → Witwin Material objects)
# ---------------------------------------------------------------------------
_MATERIAL_DB: Dict[str, Dict[str, float]] = {
    # Substrates
    "FR4_epoxy":                     {"eps_r": 4.4,   "mu_r": 1.0, "sigma_e": 0.0},
    "Rogers RT/duroid 5880 (tm)":    {"eps_r": 2.2,   "mu_r": 1.0, "sigma_e": 0.0},
    "silicon":                       {"eps_r": 11.9,  "mu_r": 1.0, "sigma_e": 0.0},
    "alumina":                       {"eps_r": 9.8,   "mu_r": 1.0, "sigma_e": 0.0},
    "ABS":                           {"eps_r": 2.5,   "mu_r": 1.0, "sigma_e": 0.0},
    "PLA":                           {"eps_r": 2.55,  "mu_r": 1.0, "sigma_e": 0.0},
    "Nylon":                         {"eps_r": 2.55,  "mu_r": 1.0, "sigma_e": 0.0},
    "PETG":                          {"eps_r": 2.6,   "mu_r": 1.0, "sigma_e": 0.0},
    # Metals (high conductivity)
    "copper":                        {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 5.8e7},
    "aluminum":                      {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 3.8e7},
    "silver":                        {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 6.3e7},
    "gold":                          {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 4.1e7},
    "pec":                           {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 1.0e15},
    # Vacuum / air
    "air":                           {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 0.0},
    "vacuum":                        {"eps_r": 1.0,   "mu_r": 1.0, "sigma_e": 0.0},
}


def _get_material(
    name: str, *, explicit_properties: Optional[Dict[str, float]] = None,
    thickness_m: Optional[float] = None,
) -> "Material":
    """Resolve a material without silently replacing unknown media by vacuum."""

    props = explicit_properties or _MATERIAL_DB.get(name)
    if props is None:
        raise ValueError(
            f"Unknown Witwin material '{name}'. Supply reviewed explicit properties."
        )
    if _uses_physical_material and thickness_m is not None:
        return Material(**props, name=name, geometry_mode="volumetric", thickness_m=thickness_m)
    return Material(eps_r=props["eps_r"], mu_r=props["mu_r"], sigma_e=props["sigma_e"], name=name)


def _witwin_unavailable_failure(context: str) -> Dict[str, Any]:
    """Structured fail-closed payload when no witwin API level is importable."""

    return {
        "success": False,
        "error": (
            "Witwin backend unavailable: neither the legacy witwin.core scene API "
            "nor the witwin-maxwell full-wave package is importable "
            f"({context}). Install witwin + witwin-maxwell in the control-plane "
            "environment."
        ),
        "engine": "witwin",
        "failure": {
            "category": "backend_unavailable",
            "stage": context,
            "legacy_core_available": WITWIN_AVAILABLE,
            "maxwell_available": WITWIN_MAXWELL_AVAILABLE,
            "import_errors": dict(WITWIN_IMPORT_ERRORS),
        },
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "outcome_contract": failure_outcome("witwin_backend_unavailable"),
    }


def _failure_payload(
    *,
    error: str,
    category: str,
    stage: str,
    reason: Optional[str] = None,
    **extra: Any,
) -> Dict[str, Any]:
    """Return the common fail-closed shape used by the public three-step API."""

    return {
        "success": False,
        "error": error,
        "engine": "witwin",
        "failure": {"category": category, "stage": stage},
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "outcome_contract": failure_outcome(reason or category),
        **extra,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_tag_token(value: Any, *, fallback: str) -> str:
    token = _TAG_TOKEN_RE.sub("_", str(value or "").strip()).strip("._-")
    return (token or fallback)[:80]


def _solver_stats_are_executed(stats: Dict[str, Any]) -> bool:
    """Require positive native timestep evidence rather than a truthy result object."""

    try:
        return (
            int(stats.get("steps_run", 0)) > 0
            and int(stats.get("time_steps", 0)) > 0
            and math.isfinite(float(stats.get("dt", 0.0)))
            and float(stats.get("dt", 0.0)) > 0.0
        )
    except (TypeError, ValueError):
        return False


def _verify_fullwave_solve_evidence(
    solve_result: Dict[str, Any],
) -> tuple[bool, list[str]]:
    """Bind report semantics to the exact retained native-solve artifact.

    This is an integrity/consistency check, not a claim that a JSON file is a
    cryptographic attestation from Witwin.  Scientific success additionally
    requires the in-process native solve path to set ``solver_execution_verified``.
    """

    blockers: list[str] = []
    artifact_value = solve_result.get("solve_artifact")
    expected_sha256 = str(solve_result.get("solve_artifact_sha256") or "")
    if not artifact_value:
        return False, ["solve_artifact_missing"]

    artifact_path = Path(str(artifact_value))
    if not artifact_path.is_file():
        return False, ["solve_artifact_not_found"]
    try:
        if artifact_path.resolve().parent != WITWIN_PROJECTS_DIR.resolve():
            blockers.append("solve_artifact_outside_project_directory")
    except OSError:
        blockers.append("solve_artifact_path_unresolvable")
    if len(expected_sha256) != 64:
        blockers.append("solve_artifact_digest_missing")
    else:
        try:
            if _sha256_file(artifact_path) != expected_sha256:
                blockers.append("solve_artifact_digest_mismatch")
        except OSError:
            blockers.append("solve_artifact_unreadable")

    try:
        if artifact_path.suffix.lower() not in {'.yaml', '.yml'}:
            return False, [*blockers, "solve_artifact_requires_current_yaml"]
        payload = yaml_io.read_yaml(artifact_path)
    except (OSError, UnicodeError, ValueError):
        return False, [*blockers, "solve_artifact_invalid_yaml"]
    if not isinstance(payload, dict):
        return False, [*blockers, "solve_artifact_not_an_object"]

    expected_fields = {
        "schema": _SOLVE_EVIDENCE_SCHEMA,
        "engine": "witwin",
        "execution_mode": "witwin_maxwell_fdtd",
        "solver_execution_verified": True,
        "result_quantity": "S11_magnitude_from_flux_subtraction",
    }
    for key, expected in expected_fields.items():
        if payload.get(key) != expected:
            blockers.append(f"solve_artifact_{key}_mismatch")

    project_tag = solve_result.get("project_tag")
    if not project_tag or payload.get("project_tag") != project_tag:
        blockers.append("solve_artifact_project_tag_mismatch")
    elif (not isinstance(solve_result.get("evidence_id"), str)
          or not re.fullmatch(r"[0-9a-f]{32}", solve_result["evidence_id"])
          or payload.get("evidence_id") != solve_result["evidence_id"]
          or artifact_path.name != f"{project_tag}_{solve_result['evidence_id']}_maxwell_solve.yaml"):
        blockers.append("solve_artifact_filename_mismatch")
    if _global_project_tag and project_tag != _global_project_tag:
        blockers.append("solve_artifact_active_project_mismatch")

    for role in ("dut", "reference"):
        stats = payload.get(f"solver_stats_{role}")
        if not isinstance(stats, dict) or not _solver_stats_are_executed(stats):
            blockers.append(f"solve_artifact_{role}_execution_not_verified")

    comparisons = (
        ("frequencies_ghz", "freq_ghz"),
        ("s11_mag_db", "s11_mag_db"),
        ("p_incident_w", "p_incident_w"),
        ("p_reflected_w", "p_reflected_w"),
    )
    for artifact_key, result_key in comparisons:
        try:
            retained = np.asarray(payload[artifact_key], dtype=float)
            in_memory = np.asarray(solve_result[result_key], dtype=float)
            if (
                retained.ndim != 1
                or retained.shape != in_memory.shape
                or not np.allclose(retained, in_memory, rtol=1e-12, atol=1e-15)
            ):
                blockers.append(f"solve_artifact_{artifact_key}_mismatch")
        except (KeyError, TypeError, ValueError):
            blockers.append(f"solve_artifact_{artifact_key}_invalid")

    return not blockers, blockers


# ---------------------------------------------------------------------------
# Native CUDA FDTD kernel loader
# ---------------------------------------------------------------------------
def _ensure_native_fdtd_kernel() -> Dict[str, Any]:
    """Make witwin.maxwell's compiled FDTD extension available.

    witwin-maxwell ships a prebuilt Stable-ABI CUDA kernel, but its default
    loader imports ``fdtd.cuda.build`` first, whose module-level
    ``torch.utils.cpp_extension`` import can fail on environments with a
    broken setuptools vendoring chain -- before the prebuilt path is ever
    consulted.  Load the packaged prebuilt library directly (same ABI-marker
    check the upstream loader performs) and seed the backend's extension
    cache; fall back to the upstream loader when the prebuilt is absent.
    """

    if not WITWIN_MAXWELL_AVAILABLE:
        raise RuntimeError("witwin.maxwell is not importable; no FDTD kernel to load.")

    from witwin.maxwell.fdtd.cuda import backend as _cuda_backend

    if _cuda_backend._COMPILED_EXTENSION is not None:
        extension = _cuda_backend._COMPILED_EXTENSION
        if hasattr(extension, "is_available") and not extension.is_available():
            raise RuntimeError("The loaded Witwin FDTD extension reports CUDA unavailable.")
        return {
            "loaded": True,
            "source": "already_loaded",
            "path": str(getattr(extension, "__file__", "unknown")),
        }

    suffix = ".pyd" if os.name == "nt" else ".so"
    prebuilt = (
        Path(_cuda_backend.__file__).resolve().parent
        / "prebuilt"
        / f"witwin_maxwell_fdtd_cuda{suffix}"
    )
    marker = prebuilt.parent / f"{prebuilt.name}.abi"
    if (
        prebuilt.exists()
        and marker.exists()
        and marker.read_text(encoding="utf-8").strip() == _FDTD_STABLE_ABI_VERSION
    ):
        torch.ops.load_library(str(prebuilt))
        namespace = torch.ops.witwin_maxwell_fdtd_cuda
        if all(hasattr(namespace, name) for name in _FDTD_REQUIRED_STABLE_OPS):
            class _PrebuiltStableOpsShim:
                """Attribute view of the dispatcher ops (mirrors upstream)."""

                __file__ = str(prebuilt)

                def is_available(self) -> bool:
                    return bool(torch.cuda.is_available())

                def debug_linear_indices(self, shape):
                    size_x, size_y, size_z = (int(v) for v in shape)
                    return namespace.debug_linear_indices(size_x, size_y, size_z)

                def __getattr__(self, name: str):
                    return getattr(namespace, name)

            _cuda_backend._COMPILED_EXTENSION = _PrebuiltStableOpsShim()
            logger.info("Loaded packaged prebuilt witwin FDTD CUDA kernel: %s", prebuilt)
            return {"loaded": True, "source": "packaged_prebuilt", "path": str(prebuilt)}
        raise ImportError(
            f"Prebuilt witwin FDTD library {prebuilt} does not register the "
            "required Stable-ABI Maxwell operators."
        )

    # No usable prebuilt: defer to witwin's own loader (may JIT-compile).
    _cuda_backend.get_compiled_extension()
    return {"loaded": True, "source": "witwin_loader"}


# ---------------------------------------------------------------------------
# Skill → Scene builders
# ---------------------------------------------------------------------------
def _build_passive_cuboid_scene(
    cell_width_mm: float,
    cell_height_mm: float,
    substrate_thickness_mm: float,
    substrate_material: str,
    substrate_er: float,
    metal_material: str,
    frequency_ghz: float,
    *,
    device: str = "cpu",
) -> "SceneBase":
    """Legacy (< 0.3) SceneBase build for the passive-cuboid unit cell.

    Retained only for environments still running the pre-0.3 witwin core.
    The scene it produces is *not* solvable by this module; downstream it
    feeds the explicitly labeled analytical TLM estimate.
    """
    ground_thickness_mm = 0.015  # 15 µm copper ground

    substrate_mat = _get_material(
        substrate_material,
        explicit_properties={"eps_r": substrate_er, "mu_r": 1.0, "sigma_e": 0.0},
    )
    metal_mat = _get_material(metal_material)
    air_mat = _get_material("air")

    mm = 1e-3
    cw = cell_width_mm * mm
    ch = cell_height_mm * mm
    st = substrate_thickness_mm * mm
    gt = ground_thickness_mm * mm

    wavelength_m = 299_792_458.0 / (frequency_ghz * 1e9)
    air_height = max(st * 10, wavelength_m * 1.5)

    ground = Structure(
        geometry=Box(position=(0, 0, -gt / 2), size=(cw, ch, gt), device=device),
        material=metal_mat,
        name="GroundPlane",
        priority=10,
    )
    substrate = Structure(
        geometry=Box(position=(0, 0, st / 2), size=(cw, ch, st), device=device),
        material=substrate_mat,
        name="Substrate",
        priority=5,
    )
    air_box = Structure(
        geometry=Box(
            position=(0, 0, st + air_height / 2),
            size=(cw, ch, air_height),
            device=device,
        ),
        material=air_mat,
        name="AirBox",
        priority=0,
    )

    scene = SceneBase(
        structures=[ground, substrate, air_box],
        sources=[],
        monitors=[],
        metadata={
            "skill_key": "millimirror",
            "pattern": "passive_cuboid",
            "frequency_ghz": frequency_ghz,
            "cell_width_mm": cell_width_mm,
            "cell_height_mm": cell_height_mm,
            "substrate_thickness_mm": substrate_thickness_mm,
            "substrate_material": substrate_material,
            "substrate_eps_r": substrate_er,
            "metal_material": metal_material,
            "boundary": "floquet_periodic",
            "ports": "floquet_two_port",
            "port1_deembed_offset_mm": 0.0,
            "units": "SI_metres",
        },
        device=device,
    )
    return scene


_S11_FLUX_MONITOR = "s11_flux"


def _build_passive_cuboid_maxwell_scenes(
    cell_width_mm: float,
    cell_height_mm: float,
    substrate_thickness_mm: float,
    substrate_material: str,
    substrate_er: float,
    metal_material: str,
    frequency_ghz: float,
    *,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Build DUT + reference witwin.maxwell scenes for the passive-cuboid cell.

    Unit-cell model (normal-incidence Floquet mode, specular order only):
      * x/y: periodic boundaries over one cell period
      * z_low: PEC boundary standing in for the metal-backed ground plane
        (the ground metal is modeled as an ideal conductor boundary because a
        15 µm sheet is far below the FDTD cell size)
      * z_high: CPML absorber
      * excitation: soft plane wave traveling -z, x-polarized, Gaussian pulse
      * observable: frequency-domain flux through a plane between the source
        and the substrate; |S11| follows from flux subtraction against an
        identical vacuum reference run (witwin.maxwell.postprocess).
    """

    substrate_mat = _get_material(
        substrate_material,
        explicit_properties={"eps_r": substrate_er, "mu_r": 1.0, "sigma_e": 0.0},
        thickness_m=substrate_thickness_mm * 1e-3,
    )
    # Validate the requested ground metal against the reviewed DB even though
    # the ground is realized as a PEC boundary rather than meshed metal.
    _get_material(metal_material)

    mm = 1e-3
    c0 = 299_792_458.0
    cw = cell_width_mm * mm
    ch = cell_height_mm * mm
    st = substrate_thickness_mm * mm

    f0 = frequency_ghz * 1e9
    lam0 = c0 / f0
    bw_hz = min(_FW_BANDWIDTH_GHZ * 1e9, 1.6 * f0)  # keep band edges > 0
    f_low = max(1e9, f0 - bw_hz / 2)
    f_high = f0 + bw_hz / 2
    freqs_hz = [float(f) for f in np.linspace(f_low, f_high, _FW_FREQ_POINTS)]

    # Grid resolved against the shortest in-band wavelength inside the
    # densest dielectric, and against the substrate thickness.
    lam_min_diel = c0 / (f_high * math.sqrt(max(substrate_er, 1.0)))
    dl = min(lam_min_diel / _FW_STEPS_PER_WAVELENGTH, st / 4.0)

    air_height = max(st * 10.0, lam0 * 1.5)
    z_top = st + air_height + (_FW_PML_LAYERS + 4) * dl

    domain = _wmx.Domain(bounds=((-cw / 2, cw / 2), (-ch / 2, ch / 2), (0.0, z_top)))
    grid = _wmx.GridSpec.uniform(dl)

    substrate = Structure(
        geometry=Box(position=(0, 0, st / 2), size=(cw, ch, st), device=device),
        material=substrate_mat,
        name="Substrate",
        priority=5,
    )

    pulse = _wmx.GaussianPulse(frequency=f0, fwidth=max(bw_hz, 0.2 * f0))
    source = _wmx.PlaneWave(
        direction=(0.0, 0.0, -1.0),
        polarization=(1.0, 0.0, 0.0),
        source_time=pulse,
        injection="soft",
        name="floquet_incident",
    )
    monitor = _wmx.FluxMonitor(
        _S11_FLUX_MONITOR,
        axis="z",
        position=st + 0.45 * air_height,
        frequencies=freqs_hz,
        normal_direction="-",
    )

    boundary_dut = _wmx.BoundarySpec.faces(
        default="periodic",
        num_layers=_FW_PML_LAYERS,
        strength=_FW_PML_STRENGTH,
        z_low="pec",
        z_high="pml",
    )
    boundary_ref = _wmx.BoundarySpec.faces(
        default="periodic",
        num_layers=_FW_PML_LAYERS,
        strength=_FW_PML_STRENGTH,
        z_low="pml",
        z_high="pml",
    )

    metadata = {
        "skill_key": "millimirror",
        "pattern": "passive_cuboid",
        "frequency_ghz": frequency_ghz,
        "frequencies_hz": freqs_hz,
        "cell_width_mm": cell_width_mm,
        "cell_height_mm": cell_height_mm,
        "substrate_thickness_mm": substrate_thickness_mm,
        "substrate_material": substrate_material,
        "substrate_eps_r": substrate_er,
        "metal_material": metal_material,
        "ground_model": "pec_boundary",
        "boundary": "periodic_xy__pec_zlow__pml_zhigh",
        "excitation": "soft_plane_wave_normal_incidence_x_pol",
        "s11_extraction": "flux_subtraction_vs_vacuum_reference",
        "grid_dl_m": dl,
        "air_height_m": air_height,
        "domain_z_top_m": z_top,
        "pml_layers": _FW_PML_LAYERS,
        "units": "SI_metres",
        "engine_api": "witwin_maxwell_fdtd",
    }

    dut_scene = _wmx.Scene(
        domain=domain,
        grid=grid,
        boundary=boundary_dut,
        structures=[substrate],
        sources=[source],
        monitors=[monitor],
        metadata=metadata,
        device=device,
    )
    ref_scene = _wmx.Scene(
        domain=domain,
        grid=grid,
        boundary=boundary_ref,
        structures=[],
        sources=[source],
        monitors=[monitor],
        metadata={**metadata, "role": "vacuum_reference"},
        device=device,
    )
    return {"dut": dut_scene, "ref": ref_scene, "frequencies_hz": freqs_hz}


# Pattern dispatch tables
_PATTERN_BUILDERS = {
    "passive_cuboid": _build_passive_cuboid_scene,
}
_PATTERN_BUILDERS_MAXWELL = {
    "passive_cuboid": _build_passive_cuboid_maxwell_scenes,
}


def _is_maxwell_scene(scene: Any) -> bool:
    return bool(
        WITWIN_MAXWELL_AVAILABLE
        and _wmx is not None
        and isinstance(scene, _wmx.Scene)
    )


def _is_legacy_scene(scene: Any) -> bool:
    return bool(
        WITWIN_AVAILABLE
        and SceneBase is not None
        and isinstance(scene, SceneBase)
    )


# ---------------------------------------------------------------------------
# Public API – Step 1: Model
# ---------------------------------------------------------------------------
def model_unit_cell_witwin(
    frequency_ghz: float = 60.0,
    substrate_material: str = "PLA",
    metal_material: str = "copper",
    substrate_er: float = 2.55,
    substrate_thickness: float = 1.0,
    cell_size: float = 2.5,
    pattern_type: str = "passive_cuboid",
    cell_width_mm: Optional[float] = None,
    cell_height_mm: Optional[float] = None,
    skill_key: Optional[str] = None,
    hfss_profile: Optional[Dict[str, Any]] = None,
    force_two_port: bool = True,
) -> Dict[str, Any]:
    """Build the unit-cell scene in Witwin.  Drop-in replacement for
    ``pyaedt_integration.model_unit_cell_basic``.

    Prefers the witwin.maxwell full-wave Scene when available; otherwise
    falls back to the legacy SceneBase container (analytical-estimate path),
    and fails closed when neither API level is importable.
    """

    global _global_scene, _global_ref_scene, _global_solve_result, _global_project_tag

    # A failed rebuild must never leave a previously solved scene available to
    # the next bare ``run_simulation_witwin()`` call.
    _global_scene = None
    _global_ref_scene = None
    _global_solve_result = None
    _global_project_tag = None

    if not (WITWIN_MAXWELL_AVAILABLE or WITWIN_AVAILABLE):
        return _witwin_unavailable_failure("model_unit_cell")

    try:
        cw = float(cell_width_mm if cell_width_mm is not None else cell_size)
        ch = float(cell_height_mm if cell_height_mm is not None else cell_size)
        frequency_ghz = float(frequency_ghz)
        substrate_er = float(substrate_er)
        substrate_thickness = float(substrate_thickness)
    except (TypeError, ValueError) as exc:
        return _failure_payload(
            error=f"Witwin numeric inputs could not be parsed: {exc}",
            category="invalid_input",
            stage="model_input_validation",
            reason="witwin_invalid_numeric_input",
        )

    numeric_inputs = {
        "frequency_ghz": frequency_ghz,
        "substrate_er": substrate_er,
        "substrate_thickness": substrate_thickness,
        "cell_width_mm": cw,
        "cell_height_mm": ch,
    }
    invalid = [
        name
        for name, value in numeric_inputs.items()
        if not math.isfinite(float(value)) or float(value) <= 0.0
    ]
    if invalid:
        return _failure_payload(
            error="Witwin inputs must be finite and positive: " + ", ".join(invalid),
            category="invalid_input",
            stage="model_input_validation",
            reason="witwin_invalid_numeric_input",
        )
    if not str(substrate_material).strip() or not str(metal_material).strip():
        return _failure_payload(
            error="Witwin material names cannot be empty.",
            category="invalid_input",
            stage="model_input_validation",
            reason="witwin_invalid_material_input",
        )

    effective_pattern = str(pattern_type or "").strip().lower()
    use_maxwell = WITWIN_MAXWELL_AVAILABLE
    builders = _PATTERN_BUILDERS_MAXWELL if use_maxwell else _PATTERN_BUILDERS
    builder = builders.get(effective_pattern)
    if builder is None:
        return _failure_payload(
            error=f"Pattern '{effective_pattern}' is not yet supported by the Witwin backend.",
            category="unsupported_pattern",
            stage="model_dispatch",
            reason="witwin_pattern_unsupported",
        )

    try:
        device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        logger.info(
            "Building Witwin scene on device=%s (api=%s)",
            device,
            "witwin_maxwell" if use_maxwell else "legacy_scene_base",
        )

        built = builder(
            cell_width_mm=cw,
            cell_height_mm=ch,
            substrate_thickness_mm=substrate_thickness,
            substrate_material=substrate_material,
            substrate_er=substrate_er,
            metal_material=metal_material,
            frequency_ghz=frequency_ghz,
            device=device,
        )

        if use_maxwell:
            scene = built["dut"]
            _global_ref_scene = built["ref"]
        else:
            scene = built
            _global_ref_scene = None

        tag_token = _safe_tag_token(skill_key, fallback=effective_pattern)
        tag = (
            f"witwin_{tag_token}_{frequency_ghz:g}GHz_"
            f"{time.time_ns()}"
        )
        _global_scene = scene
        _global_solve_result = None
        _global_project_tag = tag

        meta_path = WITWIN_PROJECTS_DIR / f"{tag}_meta.yaml"
        yaml_io.write_yaml(meta_path, {"schema":"metaclaw.witwin-scene-metadata/2", "metadata":_owned_metadata(scene.metadata)})

        structure_names = [s.name for s in scene.structures]
        logger.info("Witwin scene built: %s  structures=%s", tag, structure_names)

        return {
            "success": True,
            "project_name": tag,
            "project_file": str(meta_path),
            "geometry_objects": structure_names,
            "engine_api": "witwin_maxwell" if use_maxwell else "legacy_scene_base",
            "device": str(scene.device),
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "message": (
                f"Witwin {'full-wave' if use_maxwell else 'legacy'} scene '{tag}' created "
                f"with {len(scene.structures)} structures on {device}."
            ),
            "engine": "witwin",
        }

    except Exception as exc:
        logger.exception("Witwin model_unit_cell failed")
        _global_scene = None
        _global_ref_scene = None
        _global_solve_result = None
        _global_project_tag = None
        return _failure_payload(
            error=f"Witwin scene construction failed: {exc}",
            category="model_build_failed",
            stage="model_build",
            reason="witwin_model_build_failed",
        )


# ---------------------------------------------------------------------------
# Public API – Step 2: Solve
# ---------------------------------------------------------------------------

def _analytical_reflectarray_s11(
    frequency_ghz: float,
    substrate_er: float,
    substrate_thickness_mm: float,
    cell_width_mm: float,
    *,
    freq_points: int = 201,
    bw_ghz: float = 14.0,
) -> Dict[str, np.ndarray]:
    """Compute an analytical S11 estimate for a metal-backed dielectric slab.

    Uses the transmission-line model for a grounded dielectric slab:
        Z_in = j * Z_d * tan(beta_d * d)
        Gamma = (Z_in - Z_0) / (Z_in + Z_0)

    This is an explicit non-full-wave estimate and must never be reported
    as a Witwin Maxwell solver result.
    """
    c0 = 299_792_458.0                     # m/s
    Z0 = 376.73                             # free-space impedance
    d  = substrate_thickness_mm * 1e-3      # m
    er = substrate_er

    Z_d = Z0 / math.sqrt(er)               # dielectric impedance

    f_center = frequency_ghz * 1e9
    f_low  = max(1e9, f_center - bw_ghz / 2 * 1e9)
    f_high = f_center + bw_ghz / 2 * 1e9
    freqs = np.linspace(f_low, f_high, freq_points)

    beta_d = 2 * np.pi * freqs * math.sqrt(er) / c0
    Z_in = 1j * Z_d * np.tan(beta_d * d)
    gamma = (Z_in - Z0) / (Z_in + Z0)

    s11_mag_db = 20 * np.log10(np.abs(gamma) + 1e-30)
    s11_phase_deg = np.degrees(np.angle(gamma))
    freqs_ghz = freqs / 1e9

    return {
        "freq_ghz": freqs_ghz,
        "s11_mag_db": s11_mag_db,
        "s11_phase_deg": s11_phase_deg,
        "gamma": gamma,
    }


def _run_maxwell_fdtd_solve() -> Dict[str, Any]:
    """Execute the native witwin.maxwell FDTD solve (DUT + vacuum reference).

    Fails closed with the exact stage on any error; never substitutes an
    analytical estimate for a failed full-wave solve.
    """
    global _global_solve_result

    stage = "preflight"
    try:
        if torch is None or not torch.cuda.is_available():
            return _failure_payload(
                error=(
                    "witwin.maxwell FDTD executes on the native CUDA kernel only "
                    "and torch.cuda.is_available() is False."
                ),
                category="cuda_unavailable",
                stage=stage,
                reason="witwin_maxwell_cuda_unavailable",
            )

        stage = "kernel_load"
        kernel_info = _ensure_native_fdtd_kernel()

        stage = "construct"
        meta = _global_scene.metadata
        freqs_hz = [float(f) for f in meta["frequencies_hz"]]
        sim_dut = _wmx.Simulation.fdtd(_global_scene, frequencies=freqs_hz)
        sim_ref = _wmx.Simulation.fdtd(_global_ref_scene, frequencies=freqs_hz)

        stage = "solve"
        t0 = time.time()
        logger.info(
            "Running witwin.maxwell FDTD (vacuum reference + DUT) at %.1f GHz center",
            float(meta["frequency_ghz"]),
        )
        result_ref = _wmx.run(sim_ref)
        t_ref = time.time() - t0
        result_dut = _wmx.run(sim_dut)
        elapsed = time.time() - t0

        stage = "extract"
        if str(getattr(result_ref, "method", "")).lower() != "fdtd" or str(
            getattr(result_dut, "method", "")
        ).lower() != "fdtd":
            raise ValueError("witwin.maxwell returned a non-FDTD result object.")

        sparams = _wmx.postprocess.compute_s_parameters(
            result_dut,
            _S11_FLUX_MONITOR,
            reference_result=result_ref,
        )
        freq_ghz = np.asarray(
            sparams["frequencies"].detach().cpu().numpy(), dtype=float
        ) / 1e9
        s11_mag_db = np.asarray(sparams["S11_db"].detach().cpu().numpy(), dtype=float)
        p_inc = np.asarray(sparams["P_incident"].detach().cpu().numpy(), dtype=float)
        p_refl = np.asarray(sparams["P_reflected"].detach().cpu().numpy(), dtype=float)

        expected_freq_ghz = np.asarray(freqs_hz, dtype=float) / 1e9
        expected_shape = expected_freq_ghz.shape
        arrays = (freq_ghz, s11_mag_db, p_inc, p_refl)
        if (
            not expected_shape
            or expected_shape[0] == 0
            or any(array.ndim != 1 or array.shape != expected_shape for array in arrays)
            or not all(np.all(np.isfinite(array)) for array in arrays)
            or not np.all(np.diff(freq_ghz) > 0.0)
            or not np.allclose(freq_ghz, expected_freq_ghz, rtol=1e-12, atol=1e-12)
            or not np.all(p_inc > 0.0)
            or not np.all(p_refl >= 0.0)
        ):
            raise ValueError(
                "witwin.maxwell solve produced inconsistent, empty, or non-finite "
                "S-parameter evidence."
            )

        stats_dut = {k: v for k, v in result_dut.solver_stats.items()}
        stats_ref = {k: v for k, v in result_ref.solver_stats.items()}
        if not _solver_stats_are_executed(stats_dut) or not _solver_stats_are_executed(
            stats_ref
        ):
            raise ValueError(
                "witwin.maxwell result lacks positive timestep execution evidence "
                "for the DUT or reference run."
            )

        stage = "retain_evidence"
        tag = _global_project_tag or "witwin_solve"
        evidence_id = uuid.uuid4().hex
        artifact_path = WITWIN_PROJECTS_DIR / f"{tag}_{evidence_id}_maxwell_solve.yaml"
        artifact_payload = {
            "schema": _SOLVE_EVIDENCE_SCHEMA,
            "engine": "witwin",
            "execution_mode": "witwin_maxwell_fdtd",
            "solver_execution_verified": True,
            "result_quantity": "S11_magnitude_from_flux_subtraction",
            "project_tag": tag,
            "evidence_id": evidence_id,
            "kernel": kernel_info,
            "device": str(_global_scene.device),
            "runtime": {
                "witwin_core_version": WITWIN_CORE_VERSION,
                "witwin_maxwell_version": WITWIN_MAXWELL_VERSION,
                "torch_version": str(torch.__version__),
                "cuda_runtime": str(torch.version.cuda),
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
            },
            "frequencies_ghz": freq_ghz.tolist(),
            "s11_mag_db": s11_mag_db.tolist(),
            "p_incident_w": p_inc.tolist(),
            "p_reflected_w": p_refl.tolist(),
            "s11_phase_available": False,
            "elapsed_sec_total": elapsed,
            "elapsed_sec_reference": t_ref,
            "solver_stats_dut": stats_dut,
            "solver_stats_reference": stats_ref,
            "scene_metadata": dict(meta),
            "fidelity_limits": [
                "S11 magnitude only; witwin-maxwell flux postprocessing does not recover phase.",
                "A single mesh was run; grid-convergence uncertainty was not evaluated.",
                "The 15 um copper backing is represented by an ideal PEC z-low boundary.",
                "Flux subtraction can be ill-conditioned for weak reflection.",
            ],
        }
        yaml_io.write_yaml(artifact_path, _owned_metadata(artifact_payload))
        artifact_sha256 = _sha256_file(artifact_path)

        _global_solve_result = {
            "execution_mode": "witwin_maxwell_fdtd",
            "project_tag": tag,
            "evidence_id": evidence_id,
            "freq_ghz": freq_ghz,
            "s11_mag_db": s11_mag_db,
            "s11_phase_deg": None,  # flux-based extraction: magnitude only
            "p_incident_w": p_inc,
            "p_reflected_w": p_refl,
            "solve_artifact": str(artifact_path),
            "solve_artifact_sha256": artifact_sha256,
            "solver_stats": stats_dut,
            "solver_execution_verified": True,
            "result_quantity": "S11_magnitude_from_flux_subtraction",
        }

        steps_run = stats_dut.get("steps_run")
        logger.info(
            "witwin.maxwell FDTD completed: %s steps, %.2f s total (%d freq points)",
            steps_run,
            elapsed,
            freq_ghz.size,
        )

        return {
            "success": True,
            "mode": "witwin_maxwell_fdtd",
            "execution_mode": "witwin_maxwell_fdtd",
            "solver_execution_verified": True,
            "result_semantics_verified": False,
            "engine": "witwin",
            "elapsed_sec": elapsed,
            "device": str(_global_scene.device),
            "time_steps": steps_run,
            "dt_sec": stats_dut.get("dt"),
            "frequency_points": int(freq_ghz.size),
            "kernel_source": kernel_info.get("source"),
            "solve_artifact": str(artifact_path),
            "solve_artifact_sha256": artifact_sha256,
            "result_quantity": "S11_magnitude_from_flux_subtraction",
            "s11_phase_available": False,
            "convergence_verified": False,
            "message": (
                f"witwin.maxwell FDTD solve completed in {elapsed:.2f}s "
                f"({steps_run} timesteps x2 runs, {freq_ghz.size} frequency points) "
                f"on {_global_scene.device}; evidence: {artifact_path.name}"
            ),
        }

    except Exception as exc:
        _global_solve_result = None
        logger.exception("witwin.maxwell FDTD solve failed at stage '%s'", stage)
        return _failure_payload(
            error=f"witwin.maxwell FDTD solve failed at stage '{stage}': {exc}",
            category="witwin_maxwell_solve_failed",
            stage=stage,
            reason="witwin_maxwell_solve_failed",
        )


def run_simulation_witwin() -> Dict[str, Any]:
    """Run the EM solve for the currently loaded Witwin scene (Step 2).

    * witwin.maxwell Scene  → native full-wave FDTD solve (CUDA kernel);
      solver claims are backed by retained solve artifacts.
    * legacy/other scene    → explicit analytical TLM estimate, always
      labeled ``analytical_tlm`` and never promoted to solver success.
    """
    global _global_solve_result

    # Never allow a failed rerun to leave the preceding solver data reportable.
    _global_solve_result = None

    if _global_scene is None:
        return _failure_payload(
            error="No Witwin scene loaded. Run model_unit_cell_witwin first.",
            category="scene_missing",
            stage="solve_preflight",
            reason="witwin_scene_missing",
        )

    if _is_maxwell_scene(_global_scene):
        if _global_ref_scene is None:
            return _failure_payload(
                error=(
                    "Witwin full-wave scene is loaded without its vacuum reference "
                    "scene; rebuild with model_unit_cell_witwin."
                ),
                category="missing_reference_scene",
                stage="solve_preflight",
                reason="witwin_reference_scene_missing",
            )
        if not _is_maxwell_scene(_global_ref_scene):
            return _failure_payload(
                error="Witwin vacuum reference is not a witwin.maxwell Scene.",
                category="invalid_reference_scene",
                stage="solve_preflight",
                reason="witwin_reference_scene_invalid",
            )
        return _run_maxwell_fdtd_solve()

    if not (WITWIN_AVAILABLE or WITWIN_MAXWELL_AVAILABLE):
        return _witwin_unavailable_failure("run_simulation")

    if not _is_legacy_scene(_global_scene):
        return _failure_payload(
            error=(
                "Loaded Witwin scene does not match either the current maxwell.Scene "
                "contract or the legacy SceneBase contract; refusing an analytical fallback."
            ),
            category="scene_api_mismatch",
            stage="solve_preflight",
            reason="witwin_scene_api_mismatch",
        )

    try:
        meta = _global_scene.metadata
        freq = float(meta["frequency_ghz"])
        er   = float(meta["substrate_eps_r"])
        th   = float(meta["substrate_thickness_mm"])
        cw   = float(meta["cell_width_mm"])

        logger.info("Running Witwin analytical solve at %.1f GHz (er=%.2f, t=%.2f mm)", freq, er, th)
        t0 = time.time()

        result = _analytical_reflectarray_s11(
            frequency_ghz=freq,
            substrate_er=er,
            substrate_thickness_mm=th,
            cell_width_mm=cw,
        )

        elapsed = time.time() - t0
        logger.info("Witwin solve completed in %.3f s (%d freq points)", elapsed, len(result["freq_ghz"]))

        _global_solve_result = {
            **result,
            "execution_mode": "analytical_tlm",
            "solver_execution_verified": False,
            "result_semantics_verified": False,
        }
        return {
            "success": True,
            "mode": "analytical_tlm",
            "execution_mode": "analytical_tlm",
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "message": (
                f"Witwin-associated analytical TLM estimate completed in {elapsed:.3f}s "
                f"({len(result['freq_ghz'])} points); no Witwin Maxwell solve was run."
            ),
            "engine": "witwin",
            "elapsed_sec": elapsed,
        }

    except Exception as exc:
        _global_solve_result = None
        logger.exception("Witwin simulation failed")
        return _failure_payload(
            error=f"Witwin analytical estimate failed: {exc}",
            category="analytical_estimate_failed",
            stage="solve",
            reason="witwin_analytical_estimate_failed",
        )


# ---------------------------------------------------------------------------
# Public API – Step 3: Report
# ---------------------------------------------------------------------------
def generate_report_witwin() -> Dict[str, Any]:
    """Export S-parameter CSV from the Witwin solve (Step 3)."""

    if _global_solve_result is None:
        return _failure_payload(
            error="No Witwin simulation result. Run run_simulation_witwin first.",
            category="solve_result_missing",
            stage="report_preflight",
            reason="witwin_solve_result_missing",
        )

    try:
        tag = _global_project_tag or "witwin_report"
        csv_path = REPORTS_DIR / f"{tag}_S11.csv"

        execution_mode = str(_global_solve_result.get("execution_mode") or "").strip().lower()
        if execution_mode not in {"witwin_maxwell_fdtd", "analytical_tlm"}:
            return _failure_payload(
                error=f"Unrecognized Witwin solve execution mode: {execution_mode or 'missing'}.",
                category="solve_result_invalid",
                stage="report_preflight",
                reason="witwin_solve_result_mode_invalid",
            )

        freq = np.asarray(_global_solve_result["freq_ghz"], dtype=float)
        mag = np.asarray(_global_solve_result["s11_mag_db"], dtype=float)
        phase = _global_solve_result.get("s11_phase_deg")
        if (
            freq.ndim != 1
            or mag.ndim != 1
            or freq.size == 0
            or freq.shape != mag.shape
            or not np.all(np.isfinite(freq))
            or not np.all(np.isfinite(mag))
            or not np.all(freq > 0.0)
            or not np.all(np.diff(freq) > 0.0)
        ):
            return _failure_payload(
                error="Witwin solve arrays must be finite, non-empty, aligned 1D data.",
                category="solve_result_invalid",
                stage="report_preflight",
                reason="witwin_solve_arrays_invalid",
            )

        if execution_mode == "witwin_maxwell_fdtd":
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Freq [GHz]", "S11 [dB]"])
                for f, m in zip(freq, mag):
                    writer.writerow([f"{f:.9g}", f"{m:.9g}"])

            solve_artifact = _global_solve_result.get("solve_artifact")
            evidence_verified, blockers = _verify_fullwave_solve_evidence(
                _global_solve_result
            )
            if _global_solve_result.get("solver_execution_verified") is not True:
                blockers.append("in_process_solver_execution_not_verified")
            semantics_verified = evidence_verified and not blockers
            report_sha256 = _sha256_file(csv_path)
            logger.info(
                "Witwin full-wave S11 report written to %s (%d rows)", csv_path, freq.size
            )
            return {
                "success": True,
                "report_file": str(csv_path),
                "report_dir": str(REPORTS_DIR),
                "parameters_exported": ["S11"],
                "rows": int(freq.size),
                "engine": "witwin",
                "execution_mode": "witwin_maxwell_fdtd",
                "result_quantity": "S11_magnitude_from_flux_subtraction",
                "s11_phase_available": False,
                "solve_artifact": solve_artifact,
                "solve_artifact_sha256": _global_solve_result.get(
                    "solve_artifact_sha256"
                ),
                "report_sha256": report_sha256,
                "solver_execution_verified": (
                    _global_solve_result.get("solver_execution_verified") is True
                ),
                "result_semantics_verified": semantics_verified,
                "scientific_claim_blockers": blockers,
                "convergence_verified": False,
                "fidelity_limits": [
                    "S11 magnitude only; phase is unavailable from flux subtraction.",
                    "A single mesh was run; grid convergence was not evaluated.",
                    "The copper ground is represented as an ideal PEC boundary.",
                ],
                "message": (
                    f"witwin.maxwell FDTD |S11| saved to {csv_path.name} "
                    f"({freq.size} frequency points); solve evidence "
                    f"{'verified' if semantics_verified else 'NOT VERIFIED'}: "
                    f"{Path(str(solve_artifact)).name if solve_artifact else 'MISSING'}"
                ),
            }

        # Analytical estimate path (explicitly non-solver output)
        phase_array = np.asarray(phase, dtype=float)
        if (
            phase_array.ndim != 1
            or phase_array.shape != freq.shape
            or not np.all(np.isfinite(phase_array))
        ):
            return _failure_payload(
                error="Analytical Witwin report requires finite phase data aligned to frequency.",
                category="solve_result_invalid",
                stage="report_preflight",
                reason="witwin_analytical_phase_invalid",
            )
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Freq [GHz]", "S11 [dB]", "S11 Phase [deg]"])
            for f, m, p in zip(freq, mag, phase_array):
                writer.writerow([f"{f:.9g}", f"{m:.9g}", f"{p:.9g}"])

        logger.info("Witwin S11 report written to %s (%d rows)", csv_path, freq.size)

        return {
            "success": True,
            "report_file": str(csv_path),
            "report_dir": str(REPORTS_DIR),
            "parameters_exported": ["S11"],
            "rows": int(freq.size),
            "engine": "witwin",
            "execution_mode": "analytical_tlm",
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "message": (
                f"Analytical TLM estimate saved to {csv_path.name} "
                f"({freq.size} frequency points); this is not solver output."
            ),
        }

    except Exception as exc:
        logger.exception("Witwin report generation failed")
        return _failure_payload(
            error=f"Witwin report generation failed: {exc}",
            category="report_generation_failed",
            stage="report",
            reason="witwin_report_generation_failed",
        )


# ---------------------------------------------------------------------------
# Convenience: run all three steps in one call
# ---------------------------------------------------------------------------
def simulate_skill_witwin(
    skill_key: str = "millimirror",
    frequency_ghz: float = 60.0,
    substrate_material: str = "PLA",
    metal_material: str = "copper",
    substrate_er: float = 2.55,
    substrate_thickness: float = 1.0,
    cell_width_mm: float = 2.5,
    cell_height_mm: float = 2.5,
    pattern_type: str = "passive_cuboid",
) -> Dict[str, Any]:
    """One-shot convenience: model → solve → report."""
    model = model_unit_cell_witwin(
        frequency_ghz=frequency_ghz,
        substrate_material=substrate_material,
        metal_material=metal_material,
        substrate_er=substrate_er,
        substrate_thickness=substrate_thickness,
        cell_width_mm=cell_width_mm,
        cell_height_mm=cell_height_mm,
        pattern_type=pattern_type,
        skill_key=skill_key,
    )
    if not model.get("success"):
        return model

    solve = run_simulation_witwin()
    if not solve.get("success"):
        return solve

    report = generate_report_witwin()
    if not report.get("success"):
        return report

    execution_mode = str(
        solve.get("execution_mode") or solve.get("mode") or "unspecified"
    ).strip().lower()
    full_wave_verified = (
        execution_mode == "witwin_maxwell_fdtd"
        and solve.get("solver_execution_verified") is True
        and report.get("result_semantics_verified") is True
    )

    if full_wave_verified:
        return {
            "success": True,
            "engine": "witwin",
            "stage": "scientific_success",
            "execution_mode": execution_mode,
            "solver_execution_verified": True,
            "result_semantics_verified": True,
            "result_quantity": report.get(
                "result_quantity", "S11_magnitude_from_flux_subtraction"
            ),
            "s11_phase_available": False,
            "convergence_verified": False,
            "scientific_claim_blockers": [],
            "fidelity_limits": list(report.get("fidelity_limits") or []),
            "outcome_contract": scientific_success_outcome(),
            "model": model,
            "simulation": solve,
            "report": report,
            "message": (
                f"witwin.maxwell FDTD solve for {skill_key} completed with retained "
                f"solver evidence. CSV: {report.get('report_file', 'N/A')}; "
                f"solve artifact: {solve.get('solve_artifact', 'N/A')}"
            ),
        }

    is_analytical = execution_mode == "analytical_tlm"
    solve_verified = solve.get("solver_execution_verified") is True and not is_analytical
    evidence_scope = (
        "witwin_scene_with_analytical_tlm_estimate_only"
        if is_analytical
        else "witwin_maxwell_pipeline_without_verified_result_semantics"
    )
    blockers = list(report.get("scientific_claim_blockers") or [])
    if not solve_verified:
        blockers.append("solver_execution_not_verified")
    if report.get("result_semantics_verified") is not True:
        blockers.append("result_semantics_not_verified")

    return {
        "success": False,
        "engine": "witwin",
        "stage": "analytical_estimate_retained" if is_analytical else "evidence_retained",
        "execution_mode": execution_mode,
        "solver_execution_verified": solve_verified,
        "result_semantics_verified": False,
        "scientific_claim_blockers": list(dict.fromkeys(blockers)),
        "outcome_contract": evidence_only_outcome(evidence_scope),
        "model": model,
        "simulation": solve,
        "report": report,
        "message": (
            (
                f"Witwin scene plus analytical TLM estimate retained for {skill_key}; "
                "no Witwin Maxwell solve is claimed."
            )
            if is_analytical
            else (
                f"Witwin Maxwell pipeline evidence was retained for {skill_key}, "
                "but result semantics were not verified; scientific success is not claimed."
            )
        )
        + f" CSV: {report.get('report_file', 'N/A')}",
    }


# ---------------------------------------------------------------------------
# EngineBackend adapter for the engine registry
# ---------------------------------------------------------------------------
from modules.engine_registry import EngineBackend, load_skill_json


def _read_canonical(skill: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Extract simulation parameters from canonical IR, falling back to defaults."""
    canonical = skill.get("canonical")
    defaults = skill.get("defaults", {})
    params = {**defaults, **{k: v for k, v in overrides.items() if v is not None and v != ""}}

    if canonical:
        uc = canonical.get("unit_cell", {})
        layers = canonical.get("layers", [])
        freq = canonical.get("frequency", {})
        flags = canonical.get("design_flags", {})

        # Find primary substrate and metal layers
        substrate = next((l for l in layers if l.get("role") == "dielectric"), {})
        metal = next((l for l in layers if l.get("role") == "metal"), {})

        params.setdefault("cell_width", uc.get("width_mm", params.get("cell_width", 2.5)))
        params.setdefault("cell_height", uc.get("height_mm", params.get("cell_height", 2.5)))
        params.setdefault("frequency_ghz", freq.get("center_ghz", params.get("frequency_ghz", 60.0)))
        params.setdefault("substrate_er", substrate.get("eps_r", params.get("substrate_er", 2.55)))
        params.setdefault("substrate_thickness", substrate.get("thickness_mm", params.get("substrate_thickness", 1.0)))
        params.setdefault("substrate_material", substrate.get("material", params.get("substrate_material", "PLA")))
        params.setdefault("metal_material", metal.get("material", params.get("metal_material", "copper")))
        params["_canonical"] = canonical

    return params


class WitwinEngineBackend(EngineBackend):
    """Registry-compatible wrapper around the Witwin simulation functions."""

    engine_name = "witwin"

    def model(self, skill_key, overrides, log, phase=None):
        overrides = self.merge_skill_overrides(skill_key, overrides)
        skill = load_skill_json(skill_key)
        params = _read_canonical(skill, overrides)
        witwin_profile = skill.get("witwin", {})
        if not isinstance(witwin_profile, dict):
            witwin_profile = {}
        pattern = str(
            witwin_profile.get("pattern")
            or skill.get("hfss_pattern")
            or "passive_cuboid"
        )
        log(f"[witwin] Building scene for {skill_key}...")
        if phase is not None:
            phase("Building Model", f"Creating Witwin scene for {skill_key}.", 0.25)
        return model_unit_cell_witwin(
            frequency_ghz=float(params.get("frequency_ghz", 60.0)),
            substrate_material=str(params.get("substrate_material", "PLA")),
            metal_material=str(params.get("metal_material", "copper")),
            substrate_er=float(params.get("substrate_er", 2.55)),
            substrate_thickness=float(params.get("substrate_thickness", 1.0)),
            cell_width_mm=float(params.get("cell_width", 2.5)),
            cell_height_mm=float(params.get("cell_height", 2.5)),
            pattern_type=pattern,
            skill_key=skill_key,
        )

    def solve(self, log, phase=None):
        if _is_maxwell_scene(_global_scene):
            log("[witwin] Running native witwin.maxwell FDTD solve (DUT + vacuum reference)...")
            detail = "Running native Witwin Maxwell FDTD DUT and reference solves."
        else:
            log("[witwin] Running explicit analytical TLM estimate; no Maxwell solver is invoked...")
            detail = "Running the explicitly non-solver analytical TLM estimate."
        if phase is not None:
            phase("Running Simulation", detail, 0.65)
        return run_simulation_witwin()

    def report(self, log, phase=None):
        if _global_solve_result and _global_solve_result.get("execution_mode") == "witwin_maxwell_fdtd":
            log("[witwin] Exporting witwin.maxwell FDTD S-parameter CSV...")
            detail = "Writing the hash-bound Witwin Maxwell magnitude report."
        else:
            log("[witwin] Exporting analytical-estimate CSV...")
            detail = "Writing the explicitly analytical estimate report."
        if phase is not None:
            phase("Generating Report", detail, 0.9)
        return generate_report_witwin()
