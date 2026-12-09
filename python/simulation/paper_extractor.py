"""Paper → Canonical IR extraction using Gemma 3 27B (or any configured LLM).

Extracts engine-agnostic metasurface parameters from paper text and outputs
a validated canonical IR YAML mapping ready for a nonexecutable skill draft.

Usage::

    # Python API
    from paper_extractor import extract_from_paper, extract_and_validate
    canonical, errors = extract_and_validate(paper_text)

    # CLI
    python paper_extractor.py papers/millimirror.pdf
    python paper_extractor.py --text "Section II: Unit Cell Design..."
"""

from __future__ import annotations

from metaclaw_core import external_json  # Ollama/OpenAI-compatible HTTP only.
from metaclaw_core.yaml_io import dumps as yaml_dumps, loads as yaml_loads, write_yaml, YamlError
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .bounded_http import bounded_timeout_seconds, read_bounded_json_object
except ImportError:  # Direct execution with python/simulation on sys.path.
    from bounded_http import bounded_timeout_seconds, read_bounded_json_object  # type: ignore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
EXTRACTION_MODEL = os.environ.get("METACLAW_EXTRACTION_MODEL", "gemma3:27b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# ---------------------------------------------------------------------------
# Few-shot examples (curated from real MetaClaw skills)
# ---------------------------------------------------------------------------
EXAMPLE_MILLIMIRROR_INPUT = """Section II: Unit Cell Design
The proposed unit cell consists of a 2.5 mm × 2.5 mm dielectric cuboid printed using HP PA 12
(polyamide/nylon, εr ≈ 2.55). The cuboid sits on a 15 μm copper ground plane. The cuboid height
is the sole design variable, varied from 0.5 mm to 2.0 mm to achieve full 360° reflection phase
coverage. The structure is simulated using Floquet port excitation with periodic boundary conditions
at 60 GHz (WiGig band, 57–71 GHz). The design is purely reflective (single S11 output)."""

EXAMPLE_MILLIMIRROR_OUTPUT = {
    "schema_version": "1.0.0",
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 2.5, "height_mm": 2.5},
    "layers": [
        {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.015},
        {
            "name": "substrate", "role": "dielectric", "material": "PLA",
            "thickness_mm": 1.0, "eps_r": 2.55,
            "parametric": {"field": "thickness_mm", "min": 0.5, "max": 2.0}
        }
    ],
    "pattern": "none",
    "pattern_params": {},
    "boundaries": {"xy": "periodic", "z_min": "pec", "z_top": "open"},
    "ports": [{"type": "floquet", "location": "top", "deembed_mm": 0.0}],
    "frequency": {
        "center_ghz": 60, "start_ghz": 57, "stop_ghz": 71,
        "sweep_points": 141, "sweep_type": "Interpolating"
    },
    "outputs": ["S11"],
    "design_flags": {"transmissive": False, "ground_plane": True, "is_unit_cell": True}
}

EXAMPLE_RFLENS_INPUT = """Section III: Unit Cell Architecture
The transmitarray unit cell uses a dual-patch topology on F4B substrate (εr = 2.65, tan δ = 0.002).
The upper passive patch has a C-shaped slot; the lower active patch has an O-shaped slot with two
PIN diodes (SMP1340-040LF). The cell period is 24 mm × 24 mm. The two patches are connected by a
center via (diameter 0.8 mm) through a thin FR4 spacer (εr = 4.2, tan δ = 0.015, 0.1 mm thick).
Each F4B substrate layer is 3 mm thick. Total stack thickness is 6.2 mm. The design has 4 metallic
layers and operates at 5.5 GHz (WiFi). Floquet port excitation with periodic boundaries.
The unit cell is intended for indoor wireless coverage steering, uses a microcontroller to switch
PIN-diode states, is fabricated as a PCB prototype, and is validated with VNA measurements.
Full S-matrix (S11, S12, S21, S22) extracted."""

EXAMPLE_RFLENS_OUTPUT = {
    "schema_version": "1.0.0",
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 24.0, "height_mm": 24.0},
    "layers": [
        {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
        {"name": "lower_substrate", "role": "dielectric", "material": "F4B",
         "thickness_mm": 3.0, "eps_r": 2.65, "loss_tangent": 0.002},
        {"name": "spacer", "role": "dielectric", "material": "FR4",
         "thickness_mm": 0.1, "eps_r": 4.2, "loss_tangent": 0.015},
        {"name": "upper_substrate", "role": "dielectric", "material": "F4B",
         "thickness_mm": 3.0, "eps_r": 2.65, "loss_tangent": 0.002},
        {"name": "patch", "role": "metal", "material": "copper", "thickness_mm": 0.035}
    ],
    "pattern": "patch",
    "pattern_params": {
        "patch_length_mm": 14.0, "patch_width_mm": 9.8,
        "slot_size_mm": 4.0, "via_diameter_mm": 0.8,
        "pin_diode": "SMP1340-040LF"
    },
    "boundaries": {"xy": "periodic", "z_min": "pec", "z_top": "open"},
    "ports": [{"type": "floquet", "location": "both", "deembed_mm": 0.0}],
    "frequency": {"center_ghz": 5.5},
    "outputs": ["S11", "S12", "S21", "S22"],
    "design_flags": {"transmissive": True, "ground_plane": True, "is_unit_cell": True,
                     "reconfigurable": True},
    "application_context": {
        "task_type": "coverage",
        "objective": "Indoor wireless coverage steering"
    },
    "modality": {
        "primary": "rf",
        "data_sources": ["VNA_trace"]
    },
    "control_loop": {
        "closed_loop": False,
        "control_target": "PIN diode state",
        "update_policy": "static"
    },
    "fabrication": {
        "process": "pcb",
        "fabricated": True
    },
    "measurement": {
        "artifact_types": ["vna_trace"],
        "instrument_types": ["VNA"],
        "measured": True
    },
    "deployment": {
        "environment_type": "indoor",
        "mounting_surface": "wall",
        "real_world_validated": True
    }
}

EXAMPLE_TMM_INPUT = """Section IV: Biosensor Stack Optimization
The MetaBioliQ sensor uses a multi-layer dielectric stack optimized at 60 GHz for sweat sensing.
The transfer-matrix method (TMM) is used to optimize layer thicknesses for target S11 and S21
response. The stack is planar (no patterned metal). Optimization runs 1000 iterations targeting
60 GHz center frequency. Output: full S-matrix."""

EXAMPLE_TMM_OUTPUT = {
    "schema_version": "1.0.0",
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 10.0, "height_mm": 10.0},
    "layers": [
        {"name": "stack", "role": "dielectric", "material": "custom_multilayer",
         "thickness_mm": 1.0, "eps_r": 3.0}
    ],
    "pattern": "none",
    "pattern_params": {},
    "boundaries": {"xy": "periodic", "z_min": "open", "z_top": "open"},
    "ports": [{"type": "waveguide", "location": "both", "deembed_mm": 0.0}],
    "frequency": {"center_ghz": 60},
    "outputs": ["S11", "S21", "S12", "S22"],
    "design_flags": {"transmissive": True, "ground_plane": False, "is_unit_cell": True}
}

# --- Optics example ---
EXAMPLE_OPTICS_INPUT = """Section II: Metalens Design
The all-dielectric metalens consists of TiO2 nanopillars on a fused silica substrate.
The nanopillars have a fixed height of 600 nm and diameters varying from 80 to 300 nm
to achieve full 2π phase coverage. The unit cell period is 450 nm × 450 nm.
The metalens is designed for 633 nm (HeNe laser line). TiO2 has n = 2.40 and
k ≈ 0 at 633 nm. The substrate is fused silica (n = 1.46). Periodic boundary
conditions are used in FDTD simulation. Output: transmittance and phase."""

EXAMPLE_OPTICS_OUTPUT = {
    "schema_version": "1.0.0",
    "physics_domain": "optics",
    "unit_cell": {"width_mm": 0.00045, "height_mm": 0.00045},
    "layers": [
        {"name": "substrate", "role": "dielectric", "material": "fused_silica",
         "thickness_mm": 0.5, "refractive_index": 1.46, "extinction_coeff": 0.0,
         "wavelength_nm": 633},
        {"name": "nanopillar", "role": "dielectric", "material": "TiO2",
         "thickness_mm": 0.0006, "refractive_index": 2.40, "extinction_coeff": 0.0,
         "wavelength_nm": 633,
         "parametric": {"field": "diameter_nm", "min": 80, "max": 300}}
    ],
    "pattern": "nanopillar",
    "pattern_params": {"height_nm": 600, "diameter_nm": None},
    "boundaries": {"xy": "periodic", "z_min": "pml", "z_top": "pml"},
    "excitation": {"type": "plane_wave", "location": "bottom", "polarization": "linear_x"},
    "frequency": {"wavelength_nm": 633},
    "outputs": ["transmittance", "phase_transmission"],
    "design_flags": {"transmissive": True, "ground_plane": False, "is_unit_cell": True}
}

# --- Acoustics example ---
EXAMPLE_ACOUSTICS_INPUT = """Section III: Acoustic Metasurface Unit Cell
The unit cell is a Helmholtz resonator with a 20 mm × 20 mm footprint and 40 mm depth.
The walls are 3D-printed PLA (density 1240 kg/m³, speed of sound 2400 m/s). The resonator
has a 5 mm diameter neck opening and a 15 mm × 15 mm × 30 mm cavity. The target absorption
frequency is 500 Hz (λ = 686 mm in air). The design is backed by a rigid wall. Normal-incidence
plane wave excitation. Outputs: absorption coefficient and transmission loss."""

EXAMPLE_ACOUSTICS_OUTPUT = {
    "schema_version": "1.0.0",
    "physics_domain": "acoustics",
    "unit_cell": {"width_mm": 20.0, "height_mm": 20.0, "depth_mm": 40.0},
    "layers": [
        {"name": "rigid_backing", "role": "elastic_solid", "material": "PLA",
         "thickness_mm": 2.0, "density_kg_m3": 1240, "speed_m_s": 2400},
        {"name": "cavity_air", "role": "fluid", "material": "air",
         "thickness_mm": 30.0, "density_kg_m3": 1.225, "speed_m_s": 343},
        {"name": "neck_plate", "role": "elastic_solid", "material": "PLA",
         "thickness_mm": 5.0, "density_kg_m3": 1240, "speed_m_s": 2400}
    ],
    "pattern": "helmholtz",
    "pattern_params": {"neck_diameter_mm": 5.0, "cavity_size_mm": [15, 15, 30]},
    "boundaries": {"xy": "periodic", "z_min": "rigid", "z_top": "open"},
    "excitation": {"type": "plane_wave", "location": "top"},
    "frequency": {"center_hz": 500},
    "outputs": ["absorption_coefficient", "transmission_loss"],
    "design_flags": {"transmissive": False, "ground_plane": False, "is_unit_cell": True}
}

EXAMPLE_FOUNDATION_INPUT = """Section V: Wearable Metasurface Glucose Monitoring System
The sensing element is a 12 mm 脳 12 mm passive resonant metasurface on a 0.8 mm Rogers RO4350B
substrate (蔚r = 3.66, tan 未 = 0.0037) above a 35 渭m copper ground plane. A square copper patch of
9 mm 脳 9 mm includes a 1 mm sensing gap. The device operates at 60 GHz and reports reflected
magnitude and phase. The sensing workflow fine-tunes a transformer-based foundation model from
synthetic EM sweeps and measured VNA traces. The model is deployed on a mobile NPU for on-body
glucose estimation. The prototype is fabricated as a PCB and evaluated indoors on wearable subjects."""

EXAMPLE_FOUNDATION_OUTPUT = {
    "schema_version": "1.0.0",
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 12.0, "height_mm": 12.0},
    "layers": [
        {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
        {"name": "substrate", "role": "dielectric", "material": "Rogers RO4350B",
         "thickness_mm": 0.8, "eps_r": 3.66, "loss_tangent": 0.0037},
        {"name": "patch", "role": "metal", "material": "copper", "thickness_mm": 0.035}
    ],
    "pattern": "patch",
    "pattern_params": {"patch_length_mm": 9.0, "patch_width_mm": 9.0, "sensing_gap_mm": 1.0},
    "boundaries": {"xy": "periodic", "z_min": "pec", "z_top": "open"},
    "ports": [{"type": "floquet", "location": "top", "deembed_mm": 0.0}],
    "frequency": {"center_ghz": 60.0},
    "outputs": ["S11", "phase_S11"],
    "design_flags": {"transmissive": False, "ground_plane": True, "is_unit_cell": True},
    "application_context": {
        "task_type": "health_sensing",
        "objective": "On-body glucose estimation"
    },
    "modality": {
        "primary": "mmwave",
        "data_sources": ["synthetic_em_sweeps", "VNA_trace"]
    },
    "model_stack": {
        "family": "foundation_model",
        "backbone": "transformer",
        "training_mode": "fine_tuning",
        "deployment_target": "npu",
        "synthetic_data": True
    },
    "fabrication": {
        "process": "pcb",
        "fabricated": True
    },
    "measurement": {
        "artifact_types": ["vna_trace"],
        "instrument_types": ["VNA"],
        "measured": True
    },
    "deployment": {
        "environment_type": "on_body",
        "mounting_surface": "body",
        "real_world_validated": True
    }
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
EXTRACTION_SYSTEM_PROMPT = """You are a multi-domain metasurface/metamaterial parameter extraction agent. Given text from a research paper, you extract the unit cell simulation parameters into a structured YAML data format called the "canonical IR".

DOMAIN DETECTION — determine the physics domain first:
- "rf" or "electromagnetics": GHz/MHz frequencies, εr, S-parameters, PCB substrates, copper/aluminum
- "optics": nm wavelengths, THz frequencies, refractive index n/k, nanopillars, metalens, plasmonic
- "acoustics": Hz/kHz frequencies, density, speed of sound, Helmholtz resonators, absorption coefficient

RULES:
1. Output ONLY one valid YAML mapping — no markdown, no explanation, no extra text.
2. ALWAYS include "schema_version": "1.0.0" as the first field and "physics_domain" as the second field.
3. Use millimeters for all dimensions (convert nm → mm by ÷1e6, μm → mm by ÷1e3).
4. If a value is not stated in the paper, use null. Do NOT guess or hallucinate.
5. Layers are ordered bottom-to-top.
6. Optional metadata blocks should be included only when the paper text explicitly supports them.
7. For an RF range (span or start/stop), emit explicit sweep_points and sweep_type. Use the deterministic lowering policy of 101 points and "Interpolating" unless the paper states solver settings.

DOMAIN-SPECIFIC RULES:

RF/Electromagnetics:
- Material props: eps_r, loss_tangent, sigma_S_m
- Frequency: center_ghz, span_ghz, start_ghz, stop_ghz
- Patterns: none, patch, split_ring, meander, cross_slot, cross_dipole, huygens, strip
- Outputs: S11, S12, S21, S22, phase_S11, phase_S21, gain
- For metals without stated thickness, use 0.035 mm (1 oz copper)

Optics/Photonics:
- Material props: refractive_index, extinction_coeff, wavelength_nm (reference λ for n,k)
- Frequency: wavelength_nm (preferred) or center_thz
- Patterns: none, nanopillar, nanodisk, nanorod, v_antenna, grating, bullseye
- Outputs: reflectance, transmittance, absorptance, phase_transmission, diffraction_efficiency, polarization_conversion
- Include excitation.polarization (TE, TM, linear_x, linear_y, LHCP, RHCP)

Acoustics:
- Material props: density_kg_m3, speed_m_s, damping
- Layer roles: fluid, elastic_solid (in addition to dielectric, air_gap)
- Frequency: center_hz
- Patterns: none, helmholtz, labyrinthine, membrane, coiled, perforated_plate
- Outputs: absorption_coefficient, transmission_loss, insertion_loss
- Boundaries: rigid (instead of pec for solid walls)

YAML OUTPUT SHAPE (type placeholders describe values):
schema_version: 1.0.0
physics_domain: rf | electromagnetics | optics | acoustics
unit_cell:
  width_mm: <number>
  height_mm: <number>
layers:
  - name: <string>
    role: metal | dielectric | air_gap | fluid | elastic_solid
    material: <string>
    thickness_mm: <number>
    eps_r: <number|null>
    loss_tangent: <number|null>
    refractive_index: <number|null>
    extinction_coeff: <number|null>
    wavelength_nm: <number|null>
    density_kg_m3: <number|null>
    speed_m_s: <number|null>
    damping: <number|null>
    parametric:
      field: <string>
      min: <number>
      max: <number>
pattern: <string>
pattern_params: <mapping of pattern-specific values>
boundaries:
  xy: periodic | pml | rigid
  z_min: pec | open | pml | rigid
  z_top: open | pml
excitation:
  type: <string>
  location: top | bottom | both
  polarization: <string|null>
ports:
  - type: floquet | waveguide | lumped
    location: top | bottom | both
    deembed_mm: <number>
frequency:
  center_ghz: <number|null>
  start_ghz: <number|null>
  stop_ghz: <number|null>
  sweep_points: <integer|null>
  sweep_type: Interpolating | Discrete | Fast | null
  wavelength_nm: <number|null>
  center_hz: <number|null>
outputs: [<domain-appropriate output terms>]
design_flags:
  transmissive: <bool>
  ground_plane: <bool>
  is_unit_cell: <bool>
  reconfigurable: <bool>
application_context:
  task_type: <string>
  objective: <string>
  target_metrics: [<string>]
modality:
  primary: <string>
  secondary: [<string>]
  data_sources: [<string>]
model_stack:
  family: <string>
  backbone: <string>
  training_mode: <string>
  deployment_target: <string>
  synthetic_data: <bool>
  multimodal_fusion: <bool>
  signal_text_alignment: <bool>
  hardware_in_the_loop: <bool>
control_loop:
  closed_loop: <bool>
  control_target: <string>
  update_policy: <string>
  observation_sources: [<string>]
fabrication:
  process: <string>
  tolerance_mm: <number|null>
  fabricated: <bool>
measurement:
  artifact_types: [<string>]
  instrument_types: [<string>]
  measured: <bool>
deployment:
  environment_type: <string>
  mounting_surface: <string>
  real_world_validated: <bool>
digital_twin:
  scene_ref: <string>
  scene_kind: <string>
  surface_instance:
    instance_id: <string>
    source_ref: <string>
    mount_reference: <string>
provenance:
  paper_source: <string>
  extraction_model: <string>
  extraction_date: <string>
  measurement_files: [<string>]
parametric may be null when absent; other optional metadata blocks require stated paper evidence.
"""


def _build_extraction_prompt(paper_text: str) -> str:
    """Build the few-shot extraction prompt with examples from all domains."""
    ex1_out = yaml_dumps(EXAMPLE_MILLIMIRROR_OUTPUT)
    ex2_out = yaml_dumps(EXAMPLE_RFLENS_OUTPUT)
    ex3_out = yaml_dumps(EXAMPLE_TMM_OUTPUT)
    ex4_out = yaml_dumps(EXAMPLE_OPTICS_OUTPUT)
    ex5_out = yaml_dumps(EXAMPLE_ACOUSTICS_OUTPUT)
    ex6_out = yaml_dumps(EXAMPLE_FOUNDATION_OUTPUT)

    return f"""Here are six examples of paper text → canonical IR extraction across RF, optics, and acoustics:

=== EXAMPLE 1 — RF: reflective passive cuboid ===
INPUT:
{EXAMPLE_MILLIMIRROR_INPUT}

OUTPUT:
{ex1_out}

=== EXAMPLE 2 — RF: transmissive patch array with PIN diodes ===
INPUT:
{EXAMPLE_RFLENS_INPUT}

OUTPUT:
{ex2_out}

=== EXAMPLE 3 — RF: TMM biosensor (no patterned metal) ===
INPUT:
{EXAMPLE_TMM_INPUT}

OUTPUT:
{ex3_out}

=== EXAMPLE 4 — Optics: TiO2 nanopillar metalens ===
INPUT:
{EXAMPLE_OPTICS_INPUT}

OUTPUT:
{ex4_out}

=== EXAMPLE 5 — Acoustics: Helmholtz resonator absorber ===
INPUT:
{EXAMPLE_ACOUSTICS_INPUT}

OUTPUT:
{ex5_out}

=== EXAMPLE 6 - RF + foundation model wearable sensing ===
INPUT:
{EXAMPLE_FOUNDATION_INPUT}

OUTPUT:
{ex6_out}

=== YOUR TASK ===
Detect the physics domain from the paper text. Extract the canonical IR. Output ONLY one valid YAML mapping.

INPUT:
{paper_text[:8000]}

OUTPUT:
"""


# ---------------------------------------------------------------------------
# LLM call (direct Ollama HTTP — avoids depending on llm_handler.py)
# ---------------------------------------------------------------------------
def _call_ollama(prompt: str, system: str, model: str = EXTRACTION_MODEL) -> str:
    """Call Ollama via OpenAI-compatible endpoint."""
    import urllib.request
    import urllib.error

    base = OLLAMA_BASE_URL
    if not base.endswith("/v1"):
        base = f"{base}/v1"

    payload = external_json.dumps({
        "model": model,
        "temperature": 0.05,
        "max_tokens": 2000,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    timeout = bounded_timeout_seconds(
        os.environ.get("OLLAMA_TIMEOUT_MS"), default_ms=180_000
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = read_bounded_json_object(resp, label="Ollama paper extraction response")
        choices = body.get("choices", [])
        if not choices:
            return ""
        msg = choices[0].get("message", {})
        return (msg.get("content") or "").strip()


def _call_llm(prompt: str, system: str) -> str:
    """Call the configured LLM. Tries extraction model first, falls back to llm_handler."""
    try:
        return _call_ollama(prompt, system)
    except Exception as e:
        # Fallback: try the main LLM handler
        try:
            from llm_handler import _raw_llm_call
            return _raw_llm_call(prompt, system=system)
        except Exception:
            raise RuntimeError(f"LLM call failed: {e}")


# ---------------------------------------------------------------------------
# YAML extraction from LLM output
# ---------------------------------------------------------------------------
def _extract_yaml_from_response(text: str) -> Dict[str, Any]:
    """Read one complete bounded mapping; never salvage embedded model output."""
    if not isinstance(text, str) or len(text) > 262_144:
        raise ValueError("Paper extraction reply exceeds its text limit.")
    try:
        result = yaml_loads(text.strip(), max_bytes=1_048_576, max_depth=32, max_nodes=16_384)
    except (YamlError, UnicodeError) as exc:
        raise ValueError("Paper extraction reply must be one complete valid YAML mapping.") from exc
    if not isinstance(result, dict):
        raise ValueError("Paper extraction reply must be a YAML mapping.")
    return result


def _extract_json_from_response(text: str) -> Dict[str, Any]:
    """Read-only compatibility name; no JSON encoding or prose extraction."""
    return _extract_yaml_from_response(text)


def _attach_extraction_provenance(
    canonical: Dict[str, Any],
    *,
    paper_source: str | None = None,
    extraction_model: str | None = None,
) -> Dict[str, Any]:
    """Attach extraction metadata without overwriting existing provenance."""
    if not isinstance(canonical, dict):
        return canonical

    result = dict(canonical)
    provenance_value = result.get("provenance")
    provenance = dict(provenance_value) if isinstance(provenance_value, dict) else {}
    now = datetime.now(timezone.utc)

    if paper_source and not provenance.get("paper_source"):
        provenance["paper_source"] = paper_source
    model_name = extraction_model or EXTRACTION_MODEL
    if model_name and not provenance.get("extraction_model"):
        provenance["extraction_model"] = model_name
    if not provenance.get("extraction_timestamp"):
        provenance["extraction_timestamp"] = now.isoformat().replace("+00:00", "Z")
    if not provenance.get("extraction_date"):
        provenance["extraction_date"] = now.date().isoformat()

    fabrication = result.get("fabrication")
    if (
        isinstance(fabrication, dict)
        and "fabricated" not in provenance
        and fabrication.get("fabricated") is not None
    ):
        provenance["fabricated"] = bool(fabrication.get("fabricated"))

    measurement = result.get("measurement")
    if (
        isinstance(measurement, dict)
        and "measured" not in provenance
        and measurement.get("measured") is not None
    ):
        provenance["measured"] = bool(measurement.get("measured"))

    if provenance:
        result["provenance"] = provenance
    return result


def _portable_paper_source(pdf_path: str) -> str:
    """Return a portable paper source identifier instead of a machine-specific absolute path."""
    path = Path(pdf_path)
    try:
        resolved = path.resolve()
    except Exception:
        resolved = path

    anchor_names = {"papers", "mobilePapers"}
    parts = list(resolved.parts)
    for index, part in enumerate(parts):
        if part in anchor_names:
            remainder = parts[index:]
            if remainder:
                return "/".join(remainder)
    if path.name:
        return path.name
    return str(pdf_path)


# ---------------------------------------------------------------------------
# Text extraction from PDF
# ---------------------------------------------------------------------------
def _extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using markitdown or pdfminer fallback."""
    pdf_path = str(Path(pdf_path).resolve())

    # Try markitdown first
    try:
        result = subprocess.run(
            [sys.executable, "-m", "markitdown", pdf_path],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass

    # Try pdfminer
    try:
        from pdfminer.high_level import extract_text  # type: ignore
        return extract_text(pdf_path)
    except ImportError:
        pass

    # Try PyMuPDF
    try:
        import fitz  # type: ignore
        doc = fitz.open(pdf_path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except ImportError:
        pass

    raise RuntimeError(
        f"Cannot extract text from {pdf_path}. "
        "Install one of: markitdown, pdfminer.six, or PyMuPDF."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_from_paper(paper_text: str, paper_source: str | None = None) -> Dict[str, Any]:
    """Extract canonical IR from paper text using Gemma 3 27B.

    Returns the canonical IR dict.
    Raises ValueError if LLM output is not one valid YAML mapping.
    """
    prompt = _build_extraction_prompt(paper_text)
    raw = _call_llm(prompt, EXTRACTION_SYSTEM_PROMPT)
    canonical = _extract_yaml_from_response(raw)
    return _attach_extraction_provenance(canonical, paper_source=paper_source)


def extract_and_validate(paper_text: str, paper_source: str | None = None) -> Tuple[Dict[str, Any], List[str]]:
    """Extract canonical IR and validate it.

    Returns (canonical_dict, error_list).  Empty error_list = valid.
    """
    from canonical_validator import validate_canonical

    canonical = extract_from_paper(paper_text, paper_source=paper_source)
    errors = validate_canonical(canonical)
    return canonical, errors


def extract_from_pdf(pdf_path: str) -> Tuple[Dict[str, Any], List[str]]:
    """Full pipeline: PDF → text → canonical IR → validate.

    Returns (canonical_dict, error_list).
    """
    resolved_path = str(Path(pdf_path).resolve())
    text = _extract_text_from_pdf(resolved_path)
    return extract_and_validate(text, paper_source=_portable_paper_source(pdf_path))


def create_skill_draft(
    pdf_path: str,
    skill_key: str,
    label: str,
    description: str = "",
) -> Dict[str, Any]:
    """Create a complete nonexecutable skill YAML draft from a paper PDF.

    Returns a full skill mapping with canonical block populated.
    """
    canonical, errors = extract_from_pdf(pdf_path)

    freq = canonical.get("frequency", {})
    center = freq.get("center_ghz", 0)
    uc = canonical.get("unit_cell", {})
    layers = canonical.get("layers", [])

    # Find primary substrate
    substrate = next(
        (l for l in layers if l.get("role") == "dielectric"),
        {"material": "unknown", "eps_r": 1.0, "thickness_mm": 1.0},
    )
    metal = next(
        (l for l in layers if l.get("role") == "metal"),
        {"material": "copper"},
    )

    # Map canonical pattern to hfss_pattern
    pattern_map = {
        "none": "passive_cuboid",
        "patch": "patch_array",
        "split_ring": "split_ring_resonator",
        "meander": "meander_line",
        "cross_slot": "pmsat_dual_band",
        "cross_dipole": "cross_dipole",
        "huygens": "split_ring_resonator",
        "strip": "passive_cuboid",
    }
    hfss_pattern = pattern_map.get(canonical.get("pattern", "none"), "passive_cuboid")

    flags = canonical.get("design_flags", {})
    is_tmm = not flags.get("ground_plane", True) and canonical.get("pattern") == "none"

    skill: Dict[str, Any] = {
        "key": skill_key,
        "profile_schema_version": "1.0.0",
        "label": label,
        "description": description or f"Extracted from {Path(pdf_path).name}",
        "paper_file": Path(pdf_path).name,
        "engine": "tmm" if is_tmm else "hfss",
        "status": "invalid_extraction" if errors else "planned",
        "hfss_pattern": hfss_pattern,
        "canonical": canonical,
        "defaults": {
            "cell_width": uc.get("width_mm", 1.0),
            "cell_height": uc.get("height_mm", 1.0),
            "substrate_er": substrate.get("eps_r", 1.0),
            "substrate_thickness": substrate.get("thickness_mm", 1.0),
            "frequency_ghz": center,
            "substrate_material": substrate.get("material", "unknown"),
            "metal_material": metal.get("material", "copper"),
        },
        "simulation": {
            "force_two_port": flags.get("transmissive", False),
            "report_terms": canonical.get("outputs", ["S11"]),
        },
        "engines": ["hfss"],
        "implemented": False,
        "ui_enabled": False,
        "author_verified": False,
    }

    if errors:
        skill["_extraction_warnings"] = errors

    return skill


def extract_to_skill_yaml(
    paper_path_or_text: str,
    output_path: Optional[str] = None,
    is_text: bool = False,
) -> Dict[str, Any]:
    """Wrap extracted data in a nonexecutable YAML skill draft with validation status."""
    if is_text:
        canonical, errors = extract_and_validate(paper_path_or_text)
        source_name = "text_input"
    else:
        canonical, errors = extract_from_pdf(paper_path_or_text)
        source_name = Path(paper_path_or_text).stem

    provenance = canonical.get("provenance", {}) if isinstance(canonical, dict) else {}
    paper_title = str(provenance.get("title", "")).strip()
    display_name = paper_title or source_name.replace("_", " ").replace("-", " ").title()

    frequency = canonical.get("frequency", {}) if isinstance(canonical, dict) else {}
    application_context = canonical.get("application_context", {}) if isinstance(canonical, dict) else {}
    modality = canonical.get("modality", {}) if isinstance(canonical, dict) else {}
    fabrication = canonical.get("fabrication", {}) if isinstance(canonical, dict) else {}
    measurement = canonical.get("measurement", {}) if isinstance(canonical, dict) else {}

    description_parts: List[str] = []
    physics_domain = canonical.get("physics_domain", "") if isinstance(canonical, dict) else ""
    pattern = canonical.get("pattern", "") if isinstance(canonical, dict) else ""
    task_type = application_context.get("task_type", "")
    center_ghz = frequency.get("center_ghz")
    if physics_domain:
        description_parts.append(str(physics_domain).upper())
    if pattern:
        description_parts.append(str(pattern))
    if task_type:
        description_parts.append(str(task_type))
    if center_ghz is not None:
        description_parts.append(f"{center_ghz} GHz")

    tags: List[str] = []
    for candidate in (
        str(physics_domain).lower() if physics_domain else "",
        str(pattern) if pattern else "",
        str(modality.get("primary", "")),
        str(task_type).lower().replace(" ", "_") if task_type else "",
        "fabricated" if fabrication.get("fabricated") else "",
        "measured" if measurement.get("measured") else "",
    ):
        if candidate and candidate not in tags:
            tags.append(candidate)

    skill: Dict[str, Any] = {
        "name": display_name,
        "status": "invalid_extraction" if errors else "draft",
        "implemented": False,
        "ui_enabled": False,
        "author_verified": False,
        "description": " | ".join(description_parts) if description_parts else f"Extracted from {source_name}",
        "tags": tags,
        "canonical": canonical,
    }
    if errors:
        skill["_extraction_warnings"] = errors

    if output_path:
        write_yaml(output_path, skill)

    return skill


def extract_to_skill_json(paper_path_or_text: str, output_path: Optional[str] = None, is_text: bool = False) -> Dict[str, Any]:
    """Compatibility import; new exports require a YAML destination."""
    return extract_to_skill_yaml(paper_path_or_text, output_path=output_path, is_text=is_text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract canonical IR from a paper PDF")
    parser.add_argument("input", help="Path to PDF file, or use --text for raw text")
    parser.add_argument("--text", action="store_true", help="Treat input as raw text, not a file path")
    parser.add_argument("--skill-key", help="Generate a full nonexecutable skill YAML draft with this key")
    parser.add_argument("--to-skill", action="store_true", help="Wrap output as a nonexecutable skill YAML envelope")
    parser.add_argument("--label", default="", help="Skill display label")
    parser.add_argument("--model", default=EXTRACTION_MODEL, help=f"LLM model (default: {EXTRACTION_MODEL})")
    parser.add_argument("--output", "-o", help="Write output to file instead of stdout")
    args = parser.parse_args()

    if args.model != EXTRACTION_MODEL:
        os.environ["METACLAW_EXTRACTION_MODEL"] = args.model
        globals()["EXTRACTION_MODEL"] = args.model

    validation_errors = []
    if args.to_skill:
        result = extract_to_skill_yaml(args.input, is_text=args.text)
    elif args.skill_key:
        if args.text:
            print("--skill-key requires a PDF path, not --text", file=sys.stderr)
            sys.exit(1)
        result = create_skill_draft(args.input, args.skill_key, args.label or args.skill_key)
    elif args.text:
        canonical, errs = extract_and_validate(args.input)
        result = canonical
        if errs:
            print(f"Warnings: {errs}", file=sys.stderr)
    else:
        canonical, errs = extract_from_pdf(args.input)
        result = canonical
        if errs:
            print(f"Warnings: {errs}", file=sys.stderr)

    validation_errors = result.get("_extraction_warnings", []) if args.to_skill or args.skill_key else errs
    output_yaml = yaml_dumps(result)

    if args.output:
        write_yaml(args.output, result)
        print(f"Written to {args.output}", file=sys.stderr)
    else:
        print(output_yaml, end="")
    if validation_errors:
        sys.exit(2)
