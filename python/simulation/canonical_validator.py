"""Validate a canonical IR block against the MetaClaw schema.

Supports multi-domain validation: RF, electromagnetics, optics, and acoustics.

Usage::

    from canonical_validator import validate_canonical
    errors = validate_canonical(skill_json["canonical"])
    if errors:
        print("Validation failed:", errors)
"""

from __future__ import annotations

from metaclaw_core import yaml_io
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

try:
    from .multiphysics_ir import validate_multiphysics_problem
except ImportError:  # Imported with python/simulation directly on sys.path.
    from multiphysics_ir import validate_multiphysics_problem  # type: ignore

SCHEMA_PATH = Path(__file__).resolve().parent / "canonical_schema.yaml"
CANONICAL_SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Known materials per domain (non-exhaustive — unknown names are warnings)
# ---------------------------------------------------------------------------
KNOWN_RF_METALS = {
    "copper", "aluminum", "pec", "gold", "silver", "steel",
    "weldable_steel", "tin",
}
KNOWN_RF_DIELECTRICS = {
    "PLA", "ABS", "FR4", "FR4_epoxy", "Rogers RT/duroid 5880",
    "Rogers RT/duroid 5880 (tm)", "Rogers RO4003C", "F4B",
    "silicon", "glass", "air", "vacuum", "PETG", "nylon",
    "PVC", "paper", "polyimide",
}
KNOWN_OPTICS_MATERIALS = {
    "silicon", "SiO2", "Si3N4", "TiO2", "GaAs", "GaN", "ITO",
    "gold", "silver", "aluminum", "chromium",
    "glass", "fused_silica", "sapphire", "diamond",
    "PMMA", "SU8", "PDMS", "photoresist",
    "air", "vacuum", "water",
}
KNOWN_ACOUSTICS_MATERIALS = {
    "air", "water", "steel", "aluminum", "copper", "glass",
    "rubber", "foam", "concrete", "wood", "PLA", "ABS",
    "polyurethane", "melamine_foam", "fiberglass",
    "acrylic", "PMMA", "silicone",
}
KNOWN_MATERIALS = KNOWN_RF_METALS | KNOWN_RF_DIELECTRICS | KNOWN_OPTICS_MATERIALS | KNOWN_ACOUSTICS_MATERIALS

VALID_DOMAINS = {"rf", "electromagnetics", "optics", "acoustics"}

VALID_ROLES = {"metal", "dielectric", "air_gap", "fluid", "elastic_solid"}

VALID_PATTERNS_RF = {"none", "patch", "split_ring", "meander", "cross_slot",
                     "cross_dipole", "huygens", "strip"}
VALID_PATTERNS_OPTICS = {"none", "nanopillar", "nanodisk", "nanorod",
                         "v_antenna", "grating", "bullseye"}
VALID_PATTERNS_ACOUSTICS = {"none", "helmholtz", "labyrinthine", "membrane",
                            "coiled", "perforated_plate"}
VALID_PATTERNS = VALID_PATTERNS_RF | VALID_PATTERNS_OPTICS | VALID_PATTERNS_ACOUSTICS

VALID_PORT_TYPES = {"floquet", "waveguide", "lumped", "coaxial"}
VALID_PORT_LOCATIONS = {"top", "bottom", "both"}

VALID_EXCITATION_TYPES = {
    "floquet_port", "waveguide_port", "lumped_port", "coaxial_port",
    "plane_wave", "gaussian_beam", "dipole",
    "point_source", "piston_source",
}

VALID_OUTPUTS_RF = {"S11", "S12", "S21", "S22", "phase_S11", "phase_S21", "gain",
                    "impedance", "insertion_loss"}
VALID_OUTPUTS_OPTICS = {"reflectance", "transmittance", "absorptance",
                        "phase_reflection", "phase_transmission",
                        "diffraction_efficiency", "polarization_conversion",
                        "far_field", "near_field", "field_profile"}
VALID_OUTPUTS_ACOUSTICS = {"transmission_loss", "absorption_coefficient",
                           "insertion_loss", "impedance",
                           "far_field", "near_field", "field_profile"}
VALID_OUTPUTS_SIONNA = {"path_gain", "channel_impulse_response", "delay_spread"}
VALID_OUTPUTS = VALID_OUTPUTS_RF | VALID_OUTPUTS_OPTICS | VALID_OUTPUTS_ACOUSTICS | VALID_OUTPUTS_SIONNA

VALID_BOUNDARY = {"periodic", "pml", "pec", "pmc", "open", "rigid", "impedance", "radiation"}


@lru_cache(maxsize=1)
def _schema_validator():
    """Build and cache the authoritative Draft 2020-12 validator."""
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError as exc:  # Schema validation is intentionally fail-closed.
        raise RuntimeError(
            "The 'jsonschema' package is required for canonical IR validation."
        ) from exc

    schema = yaml_io.read_yaml(SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _format_schema_path(path: Any) -> str:
    rendered = "$"
    for part in path:
        rendered += f"[{part}]" if isinstance(part, int) else f".{part}"
    return rendered


def _schema_errors(data: Dict[str, Any]) -> List[str]:
    try:
        validator = _schema_validator()
    except Exception as exc:
        return [f"canonical schema unavailable: {exc}"]
    ordered = sorted(
        validator.iter_errors(data),
        key=lambda error: (list(error.absolute_path), error.message),
    )
    return [
        f"schema {_format_schema_path(error.absolute_path)}: {error.message}"
        for error in ordered
    ]


def _ensure_string(errors: List[str], label: str, value: Any) -> None:
    if value is not None and not isinstance(value, str):
        errors.append(f"{label} must be a string, got {type(value).__name__}")


def _ensure_bool(errors: List[str], label: str, value: Any) -> None:
    if value is not None and not isinstance(value, bool):
        errors.append(f"{label} must be a boolean, got {type(value).__name__}")


def _ensure_number(errors: List[str], label: str, value: Any, *, minimum: float | None = None) -> None:
    if value is None:
        return
    if not isinstance(value, (int, float)):
        errors.append(f"{label} must be a number, got {type(value).__name__}")
        return
    if minimum is not None and value < minimum:
        errors.append(f"{label} must be >= {minimum}, got {value!r}")


def _ensure_str_list(errors: List[str], label: str, value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        errors.append(f"{label} must be an array of strings, got {type(value).__name__}")
        return
    for i, item in enumerate(value):
        if not isinstance(item, str):
            errors.append(f"{label}[{i}] must be a string, got {type(item).__name__}")


def _ensure_number_list(errors: List[str], label: str, value: Any, *, length: int | None = None) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        errors.append(f"{label} must be an array of numbers, got {type(value).__name__}")
        return
    if length is not None and len(value) != length:
        errors.append(f"{label} must have length {length}, got {len(value)}")
    for i, item in enumerate(value):
        if not isinstance(item, (int, float)):
            errors.append(f"{label}[{i}] must be a number, got {type(item).__name__}")


def _ensure_object(errors: List[str], label: str, value: Any) -> bool:
    if value is None:
        return False
    if not isinstance(value, dict):
        errors.append(f"{label} must be an object, got {type(value).__name__}")
        return False
    return True


def validate_canonical(data: Dict[str, Any]) -> List[str]:
    """Validate the canonical JSON Schema contract and cross-field semantics."""
    if not isinstance(data, dict):
        return ["canonical block must be a JSON object"]

    errors: List[str] = _schema_errors(data)

    # ---- schema_version ----
    schema_version = data.get("schema_version")
    if schema_version != CANONICAL_SCHEMA_VERSION:
        errors.append(
            "schema_version must be explicitly set to "
            f"{CANONICAL_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    # ---- physics_domain ----
    domain = data.get("physics_domain")
    if domain is None:
        errors.append("missing required field: physics_domain")
    if domain not in VALID_DOMAINS:
        errors.append(f"physics_domain={domain!r} not in {VALID_DOMAINS}")
        domain = None

    # ---- unit_cell ----
    uc = data.get("unit_cell")
    if not uc:
        errors.append("missing required field: unit_cell")
    elif not isinstance(uc, dict):
        errors.append("unit_cell must be an object")
    else:
        for dim in ("width_mm", "height_mm"):
            v = uc.get(dim)
            if v is None:
                errors.append(f"unit_cell.{dim} is required")
            elif not isinstance(v, (int, float)) or v <= 0:
                errors.append(f"unit_cell.{dim} must be a positive number, got {v!r}")

    # ---- layers ----
    layers = data.get("layers")
    if not layers:
        errors.append("missing required field: layers (need at least 1 layer)")
    elif not isinstance(layers, list):
        errors.append("layers must be an array")
    else:
        for i, layer in enumerate(layers):
            prefix = f"layers[{i}]"
            if not isinstance(layer, dict):
                errors.append(f"{prefix} must be an object")
                continue
            for req in ("name", "role", "material", "thickness_mm"):
                if req not in layer:
                    errors.append(f"{prefix}.{req} is required")
            role = layer.get("role")
            if role and role not in VALID_ROLES:
                errors.append(f"{prefix}.role={role!r} not in {VALID_ROLES}")
            thickness = layer.get("thickness_mm")
            if thickness is not None and (not isinstance(thickness, (int, float)) or thickness < 0):
                errors.append(f"{prefix}.thickness_mm must be >= 0, got {thickness!r}")

            # Domain-specific material property checks
            if domain in ("rf", "electromagnetics"):
                if role == "dielectric" and "eps_r" not in layer:
                    errors.append(f"{prefix} is dielectric but missing eps_r (required for {domain})")
            elif domain == "optics":
                if role == "dielectric" and "refractive_index" not in layer and "eps_r" not in layer:
                    errors.append(f"{prefix} is dielectric but missing refractive_index or eps_r (required for optics)")
            elif domain == "acoustics":
                if role in ("dielectric", "fluid", "elastic_solid"):
                    if "density_kg_m3" not in layer:
                        errors.append(f"{prefix} missing density_kg_m3 (required for acoustics)")
                    if "speed_m_s" not in layer:
                        errors.append(f"{prefix} missing speed_m_s (required for acoustics)")

    # ---- pattern ----
    pattern = data.get("pattern", "none")
    if pattern not in VALID_PATTERNS:
        errors.append(f"pattern={pattern!r} not in {VALID_PATTERNS}")
    elif domain in ("rf", "electromagnetics") and pattern not in VALID_PATTERNS_RF:
        errors.append(f"pattern={pattern!r} is not valid for {domain}")
    elif domain == "optics" and pattern not in VALID_PATTERNS_OPTICS:
        errors.append(f"pattern={pattern!r} is not valid for optics")
    elif domain == "acoustics" and pattern not in VALID_PATTERNS_ACOUSTICS:
        errors.append(f"pattern={pattern!r} is not valid for acoustics")

    pattern_params = data.get("pattern_params")
    if pattern != "none" and not isinstance(pattern_params, dict):
        errors.append("pattern_params must be an object when pattern is not 'none'")
    if pattern == "split_ring" and isinstance(pattern_params, dict) and not pattern_params:
        errors.append("pattern_params must include sourced split-ring dimensions")

    # ---- boundaries ----
    bounds = data.get("boundaries")
    if bounds and isinstance(bounds, dict):
        for key in ("xy", "z_min", "z_top"):
            val = bounds.get(key)
            if val and val not in VALID_BOUNDARY:
                errors.append(f"boundaries.{key}={val!r} not in {VALID_BOUNDARY}")

    # ---- excitation (new) ----
    excitation = data.get("excitation")
    if excitation and isinstance(excitation, dict):
        etype = excitation.get("type")
        if etype and etype not in VALID_EXCITATION_TYPES:
            errors.append(f"excitation.type={etype!r} not in {VALID_EXCITATION_TYPES}")

    # ---- ports (legacy, still valid) ----
    ports = data.get("ports")
    if ports and isinstance(ports, list):
        for i, port in enumerate(ports):
            prefix = f"ports[{i}]"
            if not isinstance(port, dict):
                errors.append(f"{prefix} must be an object")
                continue
            ptype = port.get("type")
            if ptype and ptype not in VALID_PORT_TYPES:
                errors.append(f"{prefix}.type={ptype!r} not in {VALID_PORT_TYPES}")
            ploc = port.get("location")
            if ploc and ploc not in VALID_PORT_LOCATIONS:
                errors.append(f"{prefix}.location={ploc!r} not in {VALID_PORT_LOCATIONS}")

    # ---- frequency ----
    freq = data.get("frequency")
    if not freq:
        errors.append("missing required field: frequency")
    elif not isinstance(freq, dict):
        errors.append("frequency must be an object")
    else:
        # At least one center frequency required
        center_ghz = freq.get("center_ghz")
        center_thz = freq.get("center_thz")
        center_hz = freq.get("center_hz")
        wavelength_nm = freq.get("wavelength_nm")

        has_center = any(v is not None for v in [center_ghz, center_thz, center_hz, wavelength_nm])
        if not has_center:
            errors.append("frequency needs at least one of: center_ghz, center_thz, wavelength_nm, center_hz")

        if domain in ("rf", "electromagnetics") and center_ghz is None:
            errors.append(f"frequency.center_ghz is required for {domain}")
        elif domain == "optics" and center_thz is None and wavelength_nm is None:
            errors.append("frequency.center_thz or frequency.wavelength_nm is required for optics")
        elif domain == "acoustics" and center_hz is None:
            errors.append("frequency.center_hz is required for acoustics")

        # Domain-specific frequency sanity checks
        if domain in ("rf", "electromagnetics") and center_ghz is not None:
            if not isinstance(center_ghz, (int, float)) or center_ghz <= 0:
                errors.append(f"frequency.center_ghz must be positive, got {center_ghz!r}")
            elif center_ghz > 1000:
                errors.append(f"frequency.center_ghz={center_ghz} GHz — did you mean THz for optics?")

        if domain == "optics":
            if wavelength_nm is not None:
                if not isinstance(wavelength_nm, (int, float)) or wavelength_nm <= 0:
                    errors.append(f"frequency.wavelength_nm must be positive, got {wavelength_nm!r}")
                elif wavelength_nm > 100_000:
                    errors.append(f"frequency.wavelength_nm={wavelength_nm} nm seems too large (>100 µm)")
            elif center_thz is not None:
                if not isinstance(center_thz, (int, float)) or center_thz <= 0:
                    errors.append(f"frequency.center_thz must be positive, got {center_thz!r}")

        if domain == "acoustics" and center_hz is not None:
            if not isinstance(center_hz, (int, float)) or center_hz <= 0:
                errors.append(f"frequency.center_hz must be positive, got {center_hz!r}")
            elif center_hz > 1e6:
                errors.append(f"frequency.center_hz={center_hz} Hz — above 1 MHz, are you sure this is acoustics?")

        sweep_requested = any(
            freq.get(name) is not None
            for name in (
                "span_ghz", "start_ghz", "stop_ghz",
                "span_thz", "start_thz", "stop_thz",
                "wavelength_start_nm", "wavelength_stop_nm",
                "span_hz", "start_hz", "stop_hz",
            )
        )
        if sweep_requested:
            if freq.get("sweep_points") is None:
                errors.append("frequency.sweep_points is required when a frequency sweep is requested")
            if freq.get("sweep_type") is None and domain in ("rf", "electromagnetics"):
                errors.append("frequency.sweep_type is required for an RF/electromagnetics sweep")

    # ---- outputs ----
    outputs = data.get("outputs")
    if not outputs:
        errors.append("missing required field: outputs")
    elif not isinstance(outputs, list):
        errors.append("outputs must be an array")
    else:
        for o in outputs:
            if o not in VALID_OUTPUTS:
                errors.append(f"output={o!r} not in valid outputs")
            elif domain in ("rf", "electromagnetics") and o not in (VALID_OUTPUTS_RF | VALID_OUTPUTS_SIONNA):
                errors.append(f"output={o!r} is not valid for {domain}")
            elif domain == "optics" and o not in VALID_OUTPUTS_OPTICS:
                errors.append(f"output={o!r} is not valid for optics")
            elif domain == "acoustics" and o not in VALID_OUTPUTS_ACOUSTICS:
                errors.append(f"output={o!r} is not valid for acoustics")

    # ---- optional cross-physics research metadata ----
    app_context = data.get("application_context")
    if _ensure_object(errors, "application_context", app_context):
        _ensure_string(errors, "application_context.task_type", app_context.get("task_type"))
        _ensure_string(errors, "application_context.objective", app_context.get("objective"))
        _ensure_str_list(errors, "application_context.target_metrics", app_context.get("target_metrics"))
        _ensure_str_list(errors, "application_context.metrics", app_context.get("metrics"))
        _ensure_str_list(errors, "application_context.domain_tags", app_context.get("domain_tags"))

    modality = data.get("modality")
    if _ensure_object(errors, "modality", modality):
        _ensure_string(errors, "modality.primary", modality.get("primary"))
        _ensure_str_list(errors, "modality.secondary", modality.get("secondary"))
        _ensure_str_list(errors, "modality.data_sources", modality.get("data_sources"))
        _ensure_str_list(errors, "modality.bands", modality.get("bands"))

    model_stack = data.get("model_stack")
    if _ensure_object(errors, "model_stack", model_stack):
        _ensure_string(errors, "model_stack.family", model_stack.get("family"))
        _ensure_string(errors, "model_stack.backbone", model_stack.get("backbone"))
        _ensure_string(errors, "model_stack.training_mode", model_stack.get("training_mode"))
        _ensure_string(errors, "model_stack.deployment_target", model_stack.get("deployment_target"))
        _ensure_bool(errors, "model_stack.synthetic_data", model_stack.get("synthetic_data"))
        _ensure_bool(errors, "model_stack.uses_synthetic_data", model_stack.get("uses_synthetic_data"))
        _ensure_bool(errors, "model_stack.multimodal_fusion", model_stack.get("multimodal_fusion"))
        _ensure_bool(errors, "model_stack.uses_multimodal_fusion", model_stack.get("uses_multimodal_fusion"))
        _ensure_bool(errors, "model_stack.signal_text_alignment", model_stack.get("signal_text_alignment"))
        _ensure_bool(errors, "model_stack.uses_signal_text_alignment", model_stack.get("uses_signal_text_alignment"))
        _ensure_bool(errors, "model_stack.hardware_in_the_loop", model_stack.get("hardware_in_the_loop"))
        _ensure_bool(errors, "model_stack.uses_hardware_in_loop", model_stack.get("uses_hardware_in_loop"))

    control_loop = data.get("control_loop")
    if _ensure_object(errors, "control_loop", control_loop):
        _ensure_bool(errors, "control_loop.closed_loop", control_loop.get("closed_loop"))
        _ensure_str_list(errors, "control_loop.observation_sources", control_loop.get("observation_sources"))
        _ensure_str_list(errors, "control_loop.feedback_sources", control_loop.get("feedback_sources"))
        _ensure_string(errors, "control_loop.control_target", control_loop.get("control_target"))
        _ensure_string(errors, "control_loop.adaptation_target", control_loop.get("adaptation_target"))
        _ensure_string(errors, "control_loop.update_policy", control_loop.get("update_policy"))
        _ensure_string(errors, "control_loop.controller_type", control_loop.get("controller_type"))
        _ensure_number(errors, "control_loop.retune_interval_ms", control_loop.get("retune_interval_ms"), minimum=0)
        _ensure_number(errors, "control_loop.retuning_interval_ms", control_loop.get("retuning_interval_ms"), minimum=0)

    fabrication = data.get("fabrication")
    if _ensure_object(errors, "fabrication", fabrication):
        _ensure_string(errors, "fabrication.process", fabrication.get("process"))
        _ensure_str_list(errors, "fabrication.material_library", fabrication.get("material_library"))
        _ensure_string(errors, "fabrication.material_system", fabrication.get("material_system"))
        _ensure_number(errors, "fabrication.tolerance_mm", fabrication.get("tolerance_mm"), minimum=0)
        _ensure_str_list(errors, "fabrication.postprocess", fabrication.get("postprocess"))
        _ensure_bool(errors, "fabrication.fabricated", fabrication.get("fabricated"))
        _ensure_bool(errors, "fabrication.manufacturable", fabrication.get("manufacturable"))

    measurement = data.get("measurement")
    if _ensure_object(errors, "measurement", measurement):
        _ensure_str_list(errors, "measurement.artifact_types", measurement.get("artifact_types"))
        _ensure_str_list(errors, "measurement.instrument_types", measurement.get("instrument_types"))
        _ensure_str_list(errors, "measurement.dataset_refs", measurement.get("dataset_refs"))
        _ensure_bool(errors, "measurement.calibration_required", measurement.get("calibration_required"))
        _ensure_str_list(errors, "measurement.file_refs", measurement.get("file_refs"))
        _ensure_str_list(errors, "measurement.measurement_files", measurement.get("measurement_files"))
        _ensure_bool(errors, "measurement.measured", measurement.get("measured"))
        _ensure_bool(errors, "measurement.hardware_in_loop", measurement.get("hardware_in_loop"))

    deployment = data.get("deployment")
    if _ensure_object(errors, "deployment", deployment):
        _ensure_string(errors, "deployment.environment_type", deployment.get("environment_type"))
        _ensure_string(errors, "deployment.mounting_surface", deployment.get("mounting_surface"))
        _ensure_string(errors, "deployment.mounting_type", deployment.get("mounting_type"))
        _ensure_string(errors, "deployment.mobility", deployment.get("mobility"))
        _ensure_bool(errors, "deployment.real_world_validated", deployment.get("real_world_validated"))
        _ensure_number(errors, "deployment.power_budget_mw", deployment.get("power_budget_mw"), minimum=0)
        _ensure_number(errors, "deployment.latency_budget_ms", deployment.get("latency_budget_ms"), minimum=0)

    digital_twin = data.get("digital_twin")
    if _ensure_object(errors, "digital_twin", digital_twin):
        _ensure_string(errors, "digital_twin.scene_ref", digital_twin.get("scene_ref"))
        _ensure_string(errors, "digital_twin.scene_kind", digital_twin.get("scene_kind"))
        _ensure_string(errors, "digital_twin.surface_instance_ref", digital_twin.get("surface_instance_ref"))
        _ensure_string(errors, "digital_twin.twin_format", digital_twin.get("twin_format"))
        _ensure_string(errors, "digital_twin.twin_fidelity", digital_twin.get("twin_fidelity"))
        _ensure_string(errors, "digital_twin.sync_mode", digital_twin.get("sync_mode"))

        surface_instance = digital_twin.get("surface_instance")
        if surface_instance is not None and _ensure_object(errors, "digital_twin.surface_instance", surface_instance):
            _ensure_string(errors, "digital_twin.surface_instance.instance_id", surface_instance.get("instance_id"))
            _ensure_string(errors, "digital_twin.surface_instance.source_ref", surface_instance.get("source_ref"))
            _ensure_string(errors, "digital_twin.surface_instance.mount_reference", surface_instance.get("mount_reference"))
            _ensure_string(errors, "digital_twin.surface_instance.mount_surface", surface_instance.get("mount_surface"))
            _ensure_number_list(errors, "digital_twin.surface_instance.mount_pos", surface_instance.get("mount_pos"), length=3)
            _ensure_number_list(errors, "digital_twin.surface_instance.mount_orientation_deg", surface_instance.get("mount_orientation_deg"), length=3)
            rows = surface_instance.get("rows")
            cols = surface_instance.get("cols")
            if rows is not None and (not isinstance(rows, int) or rows < 1):
                errors.append(f"digital_twin.surface_instance.rows must be a positive integer, got {rows!r}")
            if cols is not None and (not isinstance(cols, int) or cols < 1):
                errors.append(f"digital_twin.surface_instance.cols must be a positive integer, got {cols!r}")

        control_profile = digital_twin.get("control_profile")
        if control_profile is not None and _ensure_object(errors, "digital_twin.control_profile", control_profile):
            _ensure_string(errors, "digital_twin.control_profile.mode", control_profile.get("mode"))
            _ensure_string(errors, "digital_twin.control_profile.controller_ref", control_profile.get("controller_ref"))

        deployment_constraints = digital_twin.get("deployment_constraints")
        if deployment_constraints is not None and _ensure_object(errors, "digital_twin.deployment_constraints", deployment_constraints):
            _ensure_number(errors, "digital_twin.deployment_constraints.max_power_w", deployment_constraints.get("max_power_w"), minimum=0)
            _ensure_number(errors, "digital_twin.deployment_constraints.max_mass_g", deployment_constraints.get("max_mass_g"), minimum=0)
            _ensure_number(errors, "digital_twin.deployment_constraints.max_latency_ms", deployment_constraints.get("max_latency_ms"), minimum=0)

    multiphysics = data.get("multiphysics")
    if multiphysics is not None:
        for error in validate_multiphysics_problem(multiphysics):
            errors.append(f"multiphysics: {error}")

    provenance = data.get("provenance")
    if _ensure_object(errors, "provenance", provenance):
        _ensure_string(errors, "provenance.paper_source", provenance.get("paper_source"))
        _ensure_string(errors, "provenance.extraction_model", provenance.get("extraction_model"))
        _ensure_string(errors, "provenance.extraction_date", provenance.get("extraction_date"))
        _ensure_string(errors, "provenance.extraction_timestamp", provenance.get("extraction_timestamp"))
        _ensure_string(errors, "provenance.simulation_tool", provenance.get("simulation_tool"))
        if provenance.get("solver_settings") is not None and not isinstance(provenance.get("solver_settings"), dict):
            errors.append(f"provenance.solver_settings must be an object, got {type(provenance.get('solver_settings')).__name__}")
        _ensure_str_list(errors, "provenance.measurement_files", provenance.get("measurement_files"))
        sim_to_real_delta = provenance.get("sim_to_real_delta")
        if sim_to_real_delta is not None and not isinstance(sim_to_real_delta, (str, dict)):
            errors.append(f"provenance.sim_to_real_delta must be a string or object, got {type(sim_to_real_delta).__name__}")
        _ensure_str_list(errors, "provenance.known_failure_modes", provenance.get("known_failure_modes"))
        source_pages = provenance.get("source_pages")
        if source_pages is not None:
            if not isinstance(source_pages, list):
                errors.append(f"provenance.source_pages must be an array of positive integers, got {type(source_pages).__name__}")
            else:
                for i, item in enumerate(source_pages):
                    if not isinstance(item, int) or item < 1:
                        errors.append(f"provenance.source_pages[{i}] must be a positive integer, got {item!r}")
        _ensure_bool(errors, "provenance.fabricated", provenance.get("fabricated"))
        _ensure_bool(errors, "provenance.measured", provenance.get("measured"))
        _ensure_string(errors, "provenance.reviewer_notes", provenance.get("reviewer_notes"))

    # Schema and semantic checks can express the same defect differently. Keep
    # the actionable set while suppressing exact duplicates deterministically.
    return list(dict.fromkeys(errors))


def validate_skill_canonical(skill_json: Dict[str, Any]) -> List[str]:
    """Validate the canonical block inside a full skill JSON."""
    canonical = skill_json.get("canonical")
    if canonical is None:
        return ["skill JSON has no 'canonical' block"]
    return validate_canonical(canonical)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python canonical_validator.py <skill.yaml>")
        sys.exit(1)

    path = Path(sys.argv[1])
    data = yaml_io.read_yaml(path)

    # Accept either a bare canonical block or a full skill document
    if "canonical" in data:
        errs = validate_skill_canonical(data)
    elif "unit_cell" in data:
        errs = validate_canonical(data)
    else:
        print(f"No 'canonical' or 'unit_cell' key found in {path}")
        sys.exit(1)

    if errs:
        print(f"INVALID ({len(errs)} errors):")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("VALID")
