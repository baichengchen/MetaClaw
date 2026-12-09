"""Deterministic screening for scoped physical and computational limits.

A bound is only evaluated when its validity assumptions and required inputs
are explicit.  Passing a screen means only that this registered bound did not
rule the claim out; it is never a proof that the design is achievable.
"""

from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple


SCHEMA = "metaclaw.fundamental-limit-screen/2.0"
REGISTRY_SCHEMA = "metaclaw.fundamental-limit-registry/2.0"
SPEED_OF_LIGHT_M_S = 299_792_458.0
NUMERIC_RELATIVE_TOLERANCE = 1.0e-12


LIMIT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "em.aperture_gain.passive_planar/v1": {
        "classification": "physics_bound",
        "decision_strength": "hard_rejection_under_explicit_assumptions",
        "domain": "electromagnetics",
        "statement": "For the explicitly scoped conventional aperture-current class with effective aperture bounded by the declared physical support, G <= 4*pi*A/lambda^2.",
        "validity_domain": [
            "passive planar aperture antenna",
            "physical aperture area is the illuminated projected aperture",
            "homogeneous free-space exterior",
            "far-field gain at the stated frequency",
            "conventional aperture currents with no superdirective/supergain interpretation",
            "complete radiating aperture support is the declared physical area",
            "effective aperture is bounded by that physical area",
        ],
        "required_inputs": [
            "frequency_hz",
            "physical_aperture_area_m2",
            "claimed_gain_dbi",
            "antenna_class",
            "passive",
            "exterior_medium",
            "aperture_current_class",
            "complete_aperture_field_support",
            "effective_aperture_bounded_by_physical_area",
        ],
        "applicability_predicates": {
            "antenna_class": "passive_planar_aperture",
            "passive": True,
            "exterior_medium": "free_space",
            "aperture_current_class": "conventional_no_superdirectivity",
            "complete_aperture_field_support": True,
            "effective_aperture_bounded_by_physical_area": True,
        },
        "source": {
            "title": "NASA AIAA-2007-1831 aperture antenna relation",
            "url": "https://ntrs.nasa.gov/api/citations/20070032925/downloads/20070032925.pdf",
        },
    },
    "em.chu_electric_dipole_q/v1": {
        "classification": "physics_bound",
        "decision_strength": "hard_rejection_under_explicit_assumptions",
        "domain": "electromagnetics",
        "statement": "For the scoped lowest electric-dipole spherical mode, radiation Q >= (ka)^-3 + (ka)^-1.",
        "validity_domain": [
            "passive antenna enclosed by radius a",
            "homogeneous lossless exterior",
            "lowest electric-dipole TM spherical mode",
            "electrically small ka < 1",
            "radiation-Q convention matches the registered stored-energy definition",
            "single untuned TM10-mode comparison",
        ],
        "required_inputs": [
            "frequency_hz",
            "enclosing_radius_m",
            "claimed_radiation_q",
            "mode",
            "passive",
            "homogeneous_lossless_exterior",
            "q_definition",
            "tuning_model",
        ],
        "applicability_predicates": {
            "mode": "electric_dipole_tm10",
            "passive": True,
            "homogeneous_lossless_exterior": True,
            "q_definition": "registered_radiation_q_stored_energy",
            "tuning_model": "single_untuned_tm10_mode",
        },
        "source": {
            "title": "L. J. Chu, Physical Limitations of Omni-Directional Antennas",
            "doi": "10.1063/1.1715038",
            "url": "https://pubs.aip.org/jap/article/19/12/1163/159807/Physical-Limitations-of-Omni-Directional-Antennas",
        },
    },
    "em.rozanov_metal_backed_absorber/v1": {
        "classification": "physics_bound",
        "decision_strength": "hard_rejection_under_explicit_assumptions",
        "domain": "electromagnetics",
        "statement": "A passive LTI metal-backed absorber obeys |ln(rho_max)|*Delta(lambda) <= 2*pi^2*mu_s*d for the scoped constant in-band reflection claim.",
        "validity_domain": [
            "passive linear time-invariant multilayer slab",
            "perfectly conducting backing plane",
            "normal incidence from free space",
            "claimed amplitude reflection magnitude holds across the wavelength interval",
            "causal response",
            "declared static-permeability profile supports the scalar bound input",
        ],
        "required_inputs": [
            "absorber_thickness_m",
            "wavelength_min_m",
            "wavelength_max_m",
            "max_reflection_magnitude",
            "static_relative_permeability",
            "passive",
            "linear_time_invariant",
            "metal_backed",
            "normal_incidence",
            "incident_medium",
            "causal",
            "static_permeability_profile",
        ],
        "applicability_predicates": {
            "passive": True,
            "linear_time_invariant": True,
            "metal_backed": True,
            "normal_incidence": True,
            "incident_medium": "free_space",
            "causal": True,
            "static_permeability_profile": "uniform_scalar_declared_value",
        },
        "source": {
            "title": "K. N. Rozanov, Ultimate thickness to bandwidth ratio of radar absorbers",
            "doi": "10.1109/8.884491",
            "url": "https://doi.org/10.1109/8.884491",
        },
    },
    "computing.amdahl_fixed_workload/v1": {
        "classification": "scaling_law",
        "decision_strength": "stated_model_inconsistency_only",
        "domain": "computer_science",
        "statement": "Under the stated fixed-workload model, speedup <= 1/((1-p)+p/N).",
        "validity_domain": [
            "fixed workload",
            "parallel fraction p is invariant",
            "N identical processors",
            "idealized model does not credit workload scaling",
        ],
        "required_inputs": [
            "parallel_fraction",
            "processor_count",
            "claimed_speedup",
            "workload_model",
            "parallel_fraction_invariant",
            "identical_processors",
            "communication_and_contention_ignored",
        ],
        "applicability_predicates": {
            "workload_model": "fixed",
            "parallel_fraction_invariant": True,
            "identical_processors": True,
            "communication_and_contention_ignored": True,
        },
        "source": {
            "title": "G. M. Amdahl, Validity of the single processor approach to achieving large scale computing capabilities",
            "doi": "10.1145/1465482.1465560",
            "url": "https://doi.org/10.1145/1465482.1465560",
        },
    },
}


def list_fundamental_limits() -> Dict[str, Any]:
    """Return the versioned registry without executable implementation detail."""

    return {
        "schema": REGISTRY_SCHEMA,
        "limits": [dict({"limit_id": key}, **value) for key, value in LIMIT_REGISTRY.items()],
    }


def screen_fundamental_limit(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate one explicitly selected bound and return a scoped diagnosis."""

    limit_id = str(request.get("limit_id") or "")
    inputs = request.get("inputs")
    definition = LIMIT_REGISTRY.get(limit_id)
    source_sha256 = hashlib.sha256(_canonical_json(request).encode("utf-8")).hexdigest()
    if definition is None:
        return _report(
            limit_id,
            "unsupported_limit",
            ["fundamental_limit_unsupported"],
            source_sha256,
            errors=["limit_id_not_registered"],
        )
    if not isinstance(inputs, Mapping):
        return _report(
            limit_id,
            "insufficient_evidence",
            ["fundamental_limit_evidence_insufficient"],
            source_sha256,
            definition=definition,
            errors=["inputs_must_be_an_object"],
        )

    evaluator = _EVALUATORS[limit_id]
    errors, diagnostics = evaluator(inputs)
    outside_domain = [
        error
        for error in errors
        if error.startswith("validity_assumption_outside_domain:")
    ]
    if outside_domain:
        terminal = "outside_validity_domain"
        claims = ["fundamental_limit_outside_validity_domain"]
    elif errors:
        terminal = "insufficient_evidence"
        claims = ["fundamental_limit_evidence_insufficient"]
    elif diagnostics["violated"]:
        if definition["classification"] == "scaling_law":
            terminal = "model_inconsistent"
            claims = ["scaling_model_violated"]
        else:
            terminal = "infeasible"
            claims = ["fundamental_limit_violated"]
    else:
        terminal = "not_ruled_out"
        claims = ["no_registered_fundamental_violation_found"]
    return _report(
        limit_id,
        terminal,
        claims,
        source_sha256,
        definition=definition,
        inputs=inputs,
        errors=errors,
        diagnostics=diagnostics,
    )


def _aperture_gain(inputs: Mapping[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    errors = _require_assumptions(
        inputs,
        {
            "antenna_class": "passive_planar_aperture",
            "passive": True,
            "exterior_medium": "free_space",
            "aperture_current_class": "conventional_no_superdirectivity",
            "complete_aperture_field_support": True,
            "effective_aperture_bounded_by_physical_area": True,
        },
    )
    frequency = _positive(inputs, "frequency_hz", errors)
    area = _positive(inputs, "physical_aperture_area_m2", errors)
    claimed_dbi = _finite(inputs, "claimed_gain_dbi", errors)
    efficiency = _finite(inputs, "aperture_efficiency_upper_bound", errors, default=1.0)
    if efficiency is not None and not 0.0 < efficiency <= 1.0:
        errors.append("aperture_efficiency_upper_bound_must_be_in_0_1")
    if errors:
        return sorted(set(errors)), {}
    wavelength = SPEED_OF_LIGHT_M_S / frequency
    maximum_linear = efficiency * 4.0 * math.pi * area / wavelength**2
    maximum_dbi = 10.0 * math.log10(maximum_linear)
    return [], _comparison(
        claimed=claimed_dbi,
        bound=maximum_dbi,
        relation="claimed_gain_dbi <= maximum_gain_dbi",
        units="dBi",
        extra={"wavelength_m": wavelength, "maximum_gain_linear": maximum_linear},
    )


def _chu_q(inputs: Mapping[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    errors = _require_assumptions(
        inputs,
        {
            "mode": "electric_dipole_tm10",
            "passive": True,
            "homogeneous_lossless_exterior": True,
            "q_definition": "registered_radiation_q_stored_energy",
            "tuning_model": "single_untuned_tm10_mode",
        },
    )
    frequency = _positive(inputs, "frequency_hz", errors)
    radius = _positive(inputs, "enclosing_radius_m", errors)
    claimed_q = _positive(inputs, "claimed_radiation_q", errors)
    if errors:
        return sorted(set(errors)), {}
    ka = 2.0 * math.pi * frequency * radius / SPEED_OF_LIGHT_M_S
    if ka >= 1.0:
        return ["chu_small_antenna_scope_requires_ka_below_1"], {"ka": ka}
    minimum_q = 1.0 / ka**3 + 1.0 / ka
    diagnostics = _comparison(
        claimed=-claimed_q,
        bound=-minimum_q,
        relation="claimed_radiation_q >= minimum_radiation_q",
        units="dimensionless",
        extra={
            "ka": ka,
            "claimed_radiation_q": claimed_q,
            "minimum_radiation_q": minimum_q,
        },
    )
    diagnostics["violated"] = claimed_q < minimum_q * (1.0 - NUMERIC_RELATIVE_TOLERANCE)
    diagnostics["margin"] = claimed_q - minimum_q
    return [], diagnostics


def _rozanov(inputs: Mapping[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    errors = _require_assumptions(
        inputs,
        {
            "passive": True,
            "linear_time_invariant": True,
            "metal_backed": True,
            "normal_incidence": True,
            "incident_medium": "free_space",
            "causal": True,
            "static_permeability_profile": "uniform_scalar_declared_value",
        },
    )
    thickness = _positive(inputs, "absorber_thickness_m", errors)
    wavelength_min = _positive(inputs, "wavelength_min_m", errors)
    wavelength_max = _positive(inputs, "wavelength_max_m", errors)
    reflection = _positive(inputs, "max_reflection_magnitude", errors)
    permeability = _positive(inputs, "static_relative_permeability", errors)
    if reflection is not None and reflection >= 1.0:
        errors.append("max_reflection_magnitude_must_be_below_1")
    if wavelength_min is not None and wavelength_max is not None and wavelength_max <= wavelength_min:
        errors.append("wavelength_max_m_must_exceed_wavelength_min_m")
    if errors:
        return sorted(set(errors)), {}
    required_integral = abs(math.log(reflection)) * (wavelength_max - wavelength_min)
    available_integral = 2.0 * math.pi**2 * permeability * thickness
    minimum_thickness = required_integral / (2.0 * math.pi**2 * permeability)
    return [], _comparison(
        claimed=required_integral,
        bound=available_integral,
        relation="required_reflection_band_integral <= thickness_bound",
        units="m",
        extra={
            "required_integral_m": required_integral,
            "available_integral_m": available_integral,
            "minimum_thickness_m": minimum_thickness,
        },
    )


def _amdahl(inputs: Mapping[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    errors = _require_assumptions(
        inputs,
        {
            "workload_model": "fixed",
            "parallel_fraction_invariant": True,
            "identical_processors": True,
            "communication_and_contention_ignored": True,
        },
    )
    parallel_fraction = _finite(inputs, "parallel_fraction", errors)
    processor_count = _positive(inputs, "processor_count", errors)
    claimed_speedup = _positive(inputs, "claimed_speedup", errors)
    if parallel_fraction is not None and not 0.0 <= parallel_fraction <= 1.0:
        errors.append("parallel_fraction_must_be_in_0_1")
    if processor_count is not None and not float(processor_count).is_integer():
        errors.append("processor_count_must_be_an_integer")
    if errors:
        return sorted(set(errors)), {}
    maximum_speedup = 1.0 / ((1.0 - parallel_fraction) + parallel_fraction / processor_count)
    return [], _comparison(
        claimed=claimed_speedup,
        bound=maximum_speedup,
        relation="claimed_speedup <= amdahl_maximum_speedup",
        units="dimensionless",
        extra={"maximum_speedup": maximum_speedup},
    )


def _comparison(
    *,
    claimed: float,
    bound: float,
    relation: str,
    units: str,
    extra: Mapping[str, Any],
) -> Dict[str, Any]:
    tolerance = NUMERIC_RELATIVE_TOLERANCE * max(abs(bound), 1.0)
    return {
        "violated": claimed > bound + tolerance,
        "relation": relation,
        "claimed": claimed,
        "bound": bound,
        "margin": bound - claimed,
        "units": units,
        **dict(extra),
    }


def _require_assumptions(
    inputs: Mapping[str, Any], expected: Mapping[str, Any]
) -> List[str]:
    errors: List[str] = []
    for name, required in expected.items():
        if name not in inputs:
            errors.append(f"validity_assumption_missing:{name}")
        elif inputs.get(name) != required:
            errors.append(
                "validity_assumption_outside_domain:"
                f"{name}={inputs.get(name)!r};required={required!r}"
            )
    return errors


def _positive(
    inputs: Mapping[str, Any], name: str, errors: List[str]
) -> float | None:
    value = _finite(inputs, name, errors)
    if value is not None and value <= 0.0:
        errors.append(f"{name}_must_be_positive")
    return value


def _finite(
    inputs: Mapping[str, Any],
    name: str,
    errors: List[str],
    *,
    default: float | None = None,
) -> float | None:
    raw = inputs.get(name, default)
    if isinstance(raw, bool):
        errors.append(f"{name}_must_be_finite")
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        errors.append(f"{name}_must_be_finite")
        return None
    if not math.isfinite(value):
        errors.append(f"{name}_must_be_finite")
        return None
    return value


def _report(
    limit_id: str,
    terminal: str,
    claims: Sequence[str],
    source_sha256: str,
    *,
    definition: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    errors: Sequence[str] = (),
    diagnostics: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    definition_object = dict(definition or {})
    return {
        "schema": SCHEMA,
        "limit_id": limit_id,
        "terminal": terminal,
        "success": terminal
        in {
            "infeasible",
            "model_inconsistent",
            "not_ruled_out",
            "outside_validity_domain",
        },
        "diagnosis_success": terminal
        in {"infeasible", "model_inconsistent", "outside_validity_domain"},
        "validity_domain_status": (
            "outside_validity_domain"
            if terminal == "outside_validity_domain"
            else "insufficient_evidence"
            if terminal == "insufficient_evidence"
            else "satisfied"
        ),
        "claims": list(claims),
        "source_sha256": source_sha256,
        "definition": definition_object,
        "premise_assessments": _premise_assessments(definition_object, inputs),
        "errors": sorted(set(errors)),
        "diagnostics": dict(diagnostics or {}),
        "solver_execution_authorized": False,
        "feasibility_proven": False,
    }


def _premise_assessments(
    definition: Mapping[str, Any], inputs: Mapping[str, Any] | None
) -> List[Dict[str, Any]]:
    """Expose every encoded applicability decision as structured evidence."""

    predicates = definition.get("applicability_predicates")
    if not isinstance(predicates, Mapping):
        return []
    supplied = inputs if isinstance(inputs, Mapping) else {}
    assessments: List[Dict[str, Any]] = []
    for premise_id, required in predicates.items():
        present = premise_id in supplied
        observed = supplied.get(premise_id) if present else None
        assessments.append(
            {
                "premise_id": str(premise_id),
                "required": required,
                "observed_present": present,
                "observed": observed,
                "status": (
                    "satisfied"
                    if present and observed == required
                    else "outside_validity_domain"
                    if present
                    else "missing"
                ),
            }
        )
    return assessments


_EVALUATORS: Dict[
    str, Callable[[Mapping[str, Any]], Tuple[List[str], Dict[str, Any]]]
] = {
    "em.aperture_gain.passive_planar/v1": _aperture_gain,
    "em.chu_electric_dipole_q/v1": _chu_q,
    "em.rozanov_metal_backed_absorber/v1": _rozanov,
    "computing.amdahl_fixed_workload/v1": _amdahl,
}


def _canonical_json(value: Any) -> str:
    return "# metaclaw.fundamental-limit-yaml/2\n" + yaml_io.dumps(value, sort_keys=True)
