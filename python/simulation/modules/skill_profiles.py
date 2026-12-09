from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from metaclaw_core import yaml_io


SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"
HFSS_PROFILE_SCHEMA_PATH = (
    Path(__file__).resolve().parent.parent / "hfss_skill_profile.schema.yaml"
)

GENERIC_PATTERN_FAMILY_ALIASES = {
    "split_ring": "split_ring_resonator",
    "srr": "split_ring_resonator",
    "cuboid": "passive_cuboid",
}

GENERIC_PATTERN_FAMILIES = {
    "cross_dipole",
    "patch_array",
    "split_ring_resonator",
    "passive_cuboid",
    "resistive_square_loop",
    "jerusalem_cross",
    "circular_patch",
    "meander_line",
    "phase_gradient_array",
    "geometric_phase_element",
    "pmsat_dual_band",
}

HFSS_PROFILE_SCHEMA_VERSION = "1.0.0"
PRODUCTION_STATUS = "production"
NON_PRODUCTION_STATUSES = {"planned", "placeholder", "concept", "deprecated"}
CANONICAL_COMPILER_INTERFACE = "canonical_control_plane"


class SkillProfileValidationError(ValueError):
    """One exception containing every catalog defect found in a load pass."""

    def __init__(self, errors: Iterable[str]):
        self.errors = tuple(str(error) for error in errors)
        count = len(self.errors)
        details = "\n".join(f"  - {error}" for error in self.errors)
        super().__init__(f"HFSS skill catalog validation failed ({count} error(s)):\n{details}")


def _read_yaml_strict(path: Path) -> Dict[str, Any]:
    raw = yaml_io.read_yaml(path, max_bytes=1024 * 1024)
    if not isinstance(raw, dict):
        raise ValueError("top-level YAML value must be a mapping")
    return raw


@lru_cache(maxsize=1)
def _hfss_profile_validator():
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError as exc:
        raise RuntimeError(
            "The 'jsonschema' package is required for HFSS skill profile validation."
        ) from exc

    schema = _read_yaml_strict(HFSS_PROFILE_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _json_path(path: Iterable[Any]) -> str:
    rendered = "$"
    for part in path:
        rendered += f"[{part}]" if isinstance(part, int) else f".{part}"
    return rendered


def is_hfss_skill_profile(profile: Dict[str, Any]) -> bool:
    """Return True only for direct deterministic HFSS profiles.

    Legacy direct profiles are recognized by their ``hfss`` block only when no
    other engine is declared. In particular, ``llm_hfss`` and ``tmm`` are not
    aliases for this catalog contract.
    """
    if not isinstance(profile, dict):
        return False
    if str(profile.get("execution_interface") or "").strip().lower() == CANONICAL_COMPILER_INTERFACE:
        return False
    engine = str(profile.get("engine") or "").strip().lower()
    if engine:
        return engine == "hfss"
    return isinstance(profile.get("hfss"), dict)


def is_canonical_compiler_skill_profile(profile: Dict[str, Any]) -> bool:
    """Return True only for server-owned canonical construction entries."""

    return (
        isinstance(profile, dict)
        and str(profile.get("execution_interface") or "").strip().lower()
        == CANONICAL_COMPILER_INTERFACE
    )


def validate_canonical_compiler_skill_profile(profile: Dict[str, Any]) -> list[str]:
    """Bind a catalog entry to the immutable trusted compiler registry.

    These profiles are selectable construction tools, not legacy direct HFSS
    modeler profiles.  They bypass that schema only after this stricter binding
    proves the exact compiler, solver, projection profile, manifest hash,
    parameters, and output domain.
    """

    if not isinstance(profile, dict):
        return ["profile must be a JSON object"]
    if not is_canonical_compiler_skill_profile(profile):
        return ["execution_interface must be exactly 'canonical_control_plane'"]
    try:
        try:
            from ..canonical_skill_compiler import CANONICAL_SKILL_COMPILERS
        except ImportError:
            from canonical_skill_compiler import CANONICAL_SKILL_COMPILERS  # type: ignore
    except Exception as exc:
        return [f"canonical compiler registry unavailable: {exc}"]

    errors: list[str] = []
    key = str(profile.get("key") or "").strip().lower()
    compiler = CANONICAL_SKILL_COMPILERS.get(key)
    if compiler is None:
        return [f"no trusted canonical compiler is registered for key {key!r}"]
    binding = profile.get("canonical_compiler")
    if not isinstance(binding, dict):
        return ["canonical_compiler must be an object"]
    allowed_binding_keys = {
        "schema_version",
        "compiler_id",
        "solver",
        "projection_profile",
        "output_domain",
        "compiler_manifest_sha256",
        "parameters",
    }
    unknown = sorted(set(binding) - allowed_binding_keys)
    missing = sorted(allowed_binding_keys - set(binding))
    if unknown:
        errors.append(
            "canonical_compiler contains unsupported keys: " + ", ".join(unknown)
        )
    if missing:
        errors.append(
            "canonical_compiler is missing required keys: " + ", ".join(missing)
        )
    expected = {
        "schema_version": "metaclaw.canonical-skill-compiler/1.0",
        "compiler_id": compiler.compiler_id,
        "solver": compiler.solver,
        "projection_profile": compiler.projection_profile,
        "output_domain": compiler.output_domain,
        "compiler_manifest_sha256": compiler.manifest_sha256,
        "parameters": {
            name: specification.manifest()
            for name, specification in sorted(compiler.parameters.items())
        },
    }
    for field, expected_value in expected.items():
        if binding.get(field) != expected_value:
            errors.append(
                f"canonical_compiler.{field} must equal {expected_value!r}"
            )
    if str(profile.get("engine") or "").strip().lower() != compiler.solver:
        errors.append(f"engine must equal compiler solver {compiler.solver!r}")
    defaults = profile.get("defaults")
    if not isinstance(defaults, dict):
        errors.append("defaults must be an object")
    else:
        if set(defaults) != set(compiler.parameters):
            errors.append(
                "defaults must contain exactly the compiler parameters: "
                + ", ".join(sorted(compiler.parameters))
            )
        for name, specification in compiler.parameters.items():
            value = defaults.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or float(value) != specification.default
            ):
                errors.append(
                    f"defaults.{name} must equal compiler default {specification.default!r}"
                )
    if profile.get("implemented") is not True:
        errors.append("canonical compiler profile must set implemented=true")
    # Existing WebUI model/simulate buttons dispatch the legacy engine path.
    # Canonical compiler skills are command-planner sources until that UI is
    # explicitly wired to the artifact DAG, so exposing them there would be a
    # dangerous interface mismatch even when inert source generation is exact.
    expected_ui = False
    if profile.get("ui_enabled") is not expected_ui:
        errors.append(
            f"ui_enabled must be {str(expected_ui).lower()} for this compiler lifecycle"
        )
    output_contract = profile.get("output_contract")
    if not isinstance(output_contract, dict) or output_contract.get("kind") != compiler.output_domain:
        errors.append(
            f"output_contract.kind must equal compiler output domain {compiler.output_domain!r}"
        )
    return list(dict.fromkeys(errors))


def _canonical_validation_errors(profile: Dict[str, Any]) -> list[str]:
    try:
        from ..canonical_validator import validate_canonical
    except ImportError:  # Imported with python/simulation directly on sys.path.
        from canonical_validator import validate_canonical  # type: ignore
    return validate_canonical(profile.get("canonical"))


def _production_consistency_errors(profile: Dict[str, Any]) -> list[str]:
    errors: list[str] = []
    defaults = profile.get("defaults")
    canonical = profile.get("canonical")
    if not isinstance(defaults, dict) or not isinstance(canonical, dict):
        return errors

    unit_cell = canonical.get("unit_cell")
    frequency = canonical.get("frequency")
    layers = canonical.get("layers")
    if isinstance(unit_cell, dict):
        comparisons = (
            ("cell_width", "width_mm"),
            ("cell_height", "height_mm"),
        )
        for default_key, canonical_key in comparisons:
            if defaults.get(default_key) != unit_cell.get(canonical_key):
                errors.append(
                    f"defaults.{default_key} must equal canonical.unit_cell.{canonical_key}"
                )
    if isinstance(frequency, dict) and defaults.get("frequency_ghz") != frequency.get("center_ghz"):
        errors.append("defaults.frequency_ghz must equal canonical.frequency.center_ghz")

    if isinstance(layers, list):
        dielectric_layers = [
            layer for layer in layers
            if isinstance(layer, dict) and layer.get("role") == "dielectric"
        ]
        metal_layers = [
            layer for layer in layers
            if isinstance(layer, dict) and layer.get("role") == "metal"
        ]
        substrate_material = defaults.get("substrate_material")
        if substrate_material and not any(
            layer.get("material") == substrate_material for layer in dielectric_layers
        ):
            errors.append("defaults.substrate_material must identify a canonical dielectric layer")
        substrate_thickness = defaults.get("substrate_thickness")
        if substrate_thickness is not None and not any(
            layer.get("thickness_mm") == substrate_thickness for layer in dielectric_layers
        ):
            errors.append("defaults.substrate_thickness must match a canonical dielectric layer")
        substrate_er = defaults.get("substrate_er")
        if substrate_er is not None and not any(
            layer.get("eps_r") == substrate_er for layer in dielectric_layers
        ):
            errors.append("defaults.substrate_er must match a canonical dielectric layer")
        substrate_loss_tangent = defaults.get("substrate_loss_tangent")
        if substrate_loss_tangent is not None and not any(
            layer.get("loss_tangent") == substrate_loss_tangent for layer in dielectric_layers
        ):
            errors.append("defaults.substrate_loss_tangent must match a canonical dielectric layer")
        metal_material = defaults.get("metal_material")
        if metal_material and not any(
            str(layer.get("material") or "").lower() == str(metal_material).lower()
            for layer in metal_layers
        ):
            errors.append("defaults.metal_material must identify a canonical metal layer")
    return errors


def validate_hfss_skill_profile(profile: Dict[str, Any]) -> list[str]:
    """Validate one direct HFSS profile structurally and semantically."""
    if not isinstance(profile, dict):
        return ["profile must be a JSON object"]
    if not is_hfss_skill_profile(profile):
        return ["profile is not a direct HFSS profile (engine must be exactly 'hfss')"]

    errors: list[str] = []
    try:
        validator = _hfss_profile_validator()
        schema_errors = sorted(
            validator.iter_errors(profile),
            key=lambda error: (list(error.absolute_path), error.message),
        )
        errors.extend(
            f"schema {_json_path(error.absolute_path)}: {error.message}"
            for error in schema_errors
        )
    except Exception as exc:
        errors.append(f"HFSS profile schema unavailable: {exc}")
        return errors

    status = profile.get("status")
    implemented = profile.get("implemented")
    ui_enabled = profile.get("ui_enabled")
    if status == PRODUCTION_STATUS:
        if implemented is not True:
            errors.append("production profile must set implemented=true")
        if ui_enabled is not True:
            errors.append("production profile must set ui_enabled=true")
        if profile.get("author_verified") is not True:
            errors.append("production profile must set author_verified=true")

        note = str((profile.get("hfss") or {}).get("geometry_note") or "").lower()
        if "placeholder" in note or "approximation" in note:
            errors.append("production profile cannot declare placeholder/approximate HFSS geometry")

        errors.extend(f"canonical: {error}" for error in _canonical_validation_errors(profile))
        errors.extend(_production_consistency_errors(profile))
    elif status in NON_PRODUCTION_STATUSES:
        if implemented is not False:
            errors.append(f"{status} profile must set implemented=false")
        if ui_enabled is not False:
            errors.append(f"{status} profile must set ui_enabled=false")

    return list(dict.fromkeys(errors))


def _is_extraction_artifact(raw: Dict[str, Any]) -> bool:
    return (
        not raw.get("key")
        and str(raw.get("skill_source") or "").strip().lower()
        in {"batch_extract", "batch_extracted"}
    )


def _load_skill_profiles_from_dir(skills_dir: Path) -> Dict[str, Dict[str, Any]]:
    profiles: Dict[str, Dict[str, Any]] = {}
    source_by_key: Dict[str, Path] = {}
    errors: list[str] = []
    if not skills_dir.exists():
        return profiles

    for path in sorted(skills_dir.glob("*.yaml")):
        try:
            raw = _read_yaml_strict(path)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
            continue

        # Batch extraction failures are evidence records, not runnable profiles.
        if _is_extraction_artifact(raw):
            continue

        key_value = raw.get("key")
        key = str(key_value or "").strip().lower()
        if not key:
            errors.append(f"{path.name}: missing non-empty profile key")
            continue
        if key != path.stem.lower():
            errors.append(
                f"{path.name}: profile key {key!r} must match filename stem {path.stem.lower()!r}"
            )
        if key in profiles:
            errors.append(
                f"{path.name}: duplicate profile key {key!r}; already declared by "
                f"{source_by_key[key].name}"
            )
            continue

        if is_canonical_compiler_skill_profile(raw):
            errors.extend(
                f"{path.name}: {error}"
                for error in validate_canonical_compiler_skill_profile(raw)
            )
        elif is_hfss_skill_profile(raw):
            errors.extend(
                f"{path.name}: {error}" for error in validate_hfss_skill_profile(raw)
            )
            if key == "polar_srr_flowform":
                from .polar_srr_handoff import validate_polar_srr_handoff_contract

                errors.extend(
                    f"{path.name}: {error}"
                    for error in validate_polar_srr_handoff_contract(raw)
                )

        profiles[key] = raw
        source_by_key[key] = path

    if errors:
        raise SkillProfileValidationError(errors)
    return profiles


@lru_cache(maxsize=1)
def _load_default_skill_profiles() -> Dict[str, Dict[str, Any]]:
    return _load_skill_profiles_from_dir(SKILLS_DIR)


def load_skill_profiles(skills_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load the catalog, raising one actionable exception for all defects."""
    if skills_dir is None:
        return _load_default_skill_profiles()
    return _load_skill_profiles_from_dir(Path(skills_dir))


def clear_skill_profile_cache() -> None:
    _load_default_skill_profiles.cache_clear()
    _hfss_profile_validator.cache_clear()


def get_skill_profile(skill_key: Optional[str]) -> Optional[Dict[str, Any]]:
    key = str(skill_key or "").strip().lower()
    if not key:
        return None
    return load_skill_profiles().get(key)


def get_skill_pattern_family(skill_key: Optional[str]) -> Optional[str]:
    profile = get_skill_profile(skill_key)
    if not profile:
        return None
    family = str(profile.get("hfss_pattern") or "").strip().lower()
    if not family:
        return None
    family = GENERIC_PATTERN_FAMILY_ALIASES.get(family, family)
    return family if family in GENERIC_PATTERN_FAMILIES else None


def normalize_pattern_family(pattern_type: Optional[str], default: str = "cross_dipole") -> str:
    key = str(pattern_type or "").strip().lower()
    if not key:
        return default

    key = GENERIC_PATTERN_FAMILY_ALIASES.get(key, key)
    if key in GENERIC_PATTERN_FAMILIES:
        return key

    return get_skill_pattern_family(key) or default
