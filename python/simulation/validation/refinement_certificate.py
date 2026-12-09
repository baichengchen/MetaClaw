"""Independent mesh/refinement certification for scalar quantities of interest.

This module does not trust a solver's ``Converged: Yes`` flag.  It consumes
three or more separately attested solves, checks that their characteristic
resolution is refined at a consistent ratio, estimates observed order, and
computes a Richardson extrapolation plus a fine-grid GCI-style uncertainty.

The module is intentionally solver-neutral and deterministic.  Running the
additional solves remains the responsibility of a solver oracle or campaign
runtime; this code certifies the retained evidence after those solves finish.
"""

from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


SCHEMA = "metaclaw.refinement-certificate/2.0"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def certify_refinement(
    observations: Sequence[Mapping[str, Any]],
    *,
    relative_tolerance: float = 0.02,
    refinement_ratio_tolerance: float = 0.05,
    minimum_observed_order: float = 0.1,
    maximum_observed_order: float = 10.0,
    safety_factor: float = 1.25,
    absolute_floor: float = 1.0e-15,
) -> Dict[str, Any]:
    """Create an evidence-bound independent refinement certificate.

    Each observation must contain ``run_id``, ``characteristic_size``,
    ``value``, ``quantity``, ``unit`` and ``artifact_sha256``.  Smaller
    characteristic size means finer resolution.  More than three observations
    are retained, but the three finest are used for Richardson diagnostics.
    """

    policy = {
        "relative_tolerance": float(relative_tolerance),
        "refinement_ratio_tolerance": float(refinement_ratio_tolerance),
        "minimum_observed_order": float(minimum_observed_order),
        "maximum_observed_order": float(maximum_observed_order),
        "safety_factor": float(safety_factor),
        "absolute_floor": float(absolute_floor),
    }
    input_errors = _validate_policy(policy)
    normalized: List[Dict[str, Any]] = []
    for index, observation in enumerate(observations):
        item, errors = _normalize_observation(observation, index)
        normalized.append(item)
        input_errors.extend(errors)

    if len(normalized) < 3:
        input_errors.append("at_least_three_refinement_observations_required")

    run_ids = [item["run_id"] for item in normalized if item.get("run_id")]
    if len(run_ids) != len(set(run_ids)):
        input_errors.append("run_ids_must_be_unique")
    artifact_hashes = [
        item["artifact_sha256"] for item in normalized if item.get("artifact_sha256")
    ]
    if len(artifact_hashes) != len(set(artifact_hashes)):
        input_errors.append("artifact_sha256_values_must_be_unique")
    quantities = {item["quantity"] for item in normalized if item.get("quantity")}
    units = {item["unit"] for item in normalized if item.get("unit")}
    if len(quantities) > 1:
        input_errors.append("quantity_mismatch_across_refinement_observations")
    if len(units) > 1:
        input_errors.append("unit_mismatch_across_refinement_observations")
    mode_identity_hashes = [
        item["mode_identity_sha256"]
        for item in normalized
        if item.get("mode_identity_sha256")
    ]
    if mode_identity_hashes and len(mode_identity_hashes) != len(normalized):
        input_errors.append("mode_identity_sha256_required_for_all_observations")
    if len(set(mode_identity_hashes)) > 1:
        input_errors.append("mode_identity_mismatch_across_refinement_observations")

    normalized.sort(key=lambda item: item.get("characteristic_size", math.inf), reverse=True)
    diagnostics: Dict[str, Any] = {
        "method": "three_finest_grid_richardson_gci",
        "used_run_ids": [],
        "observed_order": None,
        "extrapolated_value": None,
        "fine_value": None,
        "relative_extrapolation_error": None,
        "fine_grid_gci": None,
        "refinement_ratios": [],
        "differences": [],
        "asymptotic_difference_reduction": False,
    }
    scientific_failures: List[str] = []

    if not input_errors:
        used = normalized[-3:]
        diagnostics["used_run_ids"] = [item["run_id"] for item in used]
        diagnostics, scientific_failures = _richardson_diagnostics(
            used,
            policy=policy,
            diagnostics=diagnostics,
        )

    input_errors = sorted(set(input_errors))
    scientific_failures = sorted(set(scientific_failures))
    if input_errors:
        terminal = "insufficient_evidence"
        claims = ["independent_refinement_evidence_insufficient"]
    elif scientific_failures:
        terminal = "not_certified"
        claims = ["independent_refinement_not_verified"]
    else:
        terminal = "certified"
        claims = ["independent_refinement_verified"]

    source = {
        "observations": normalized,
        "policy": policy,
    }
    source_sha256 = hashlib.sha256(_canonical_json(source).encode("utf-8")).hexdigest()
    return {
        "schema": SCHEMA,
        "terminal": terminal,
        "success": terminal == "certified",
        "claims": claims,
        "source_sha256": source_sha256,
        "quantity": next(iter(quantities), ""),
        "unit": next(iter(units), ""),
        "observation_count": len(normalized),
        "observations": normalized,
        "policy": policy,
        "diagnostics": diagnostics,
        "input_errors": input_errors,
        "scientific_failures": scientific_failures,
        "solver_declared_convergence_used": False,
    }


def write_refinement_certificate(
    path: Path,
    observations: Sequence[Mapping[str, Any]],
    **policy: Any,
) -> Dict[str, Any]:
    """Atomically retain a certificate artifact and return its file evidence."""

    destination = Path(path)
    if destination.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current validation records require a YAML path')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Current validation output must be new')
    certificate = certify_refinement(observations, **policy)
    payload = (yaml_io.dumps(certificate, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return {
        "certificate": certificate,
        "artifact": {
            "path": str(destination.resolve()),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        },
    }


def verify_refinement_certificate(certificate: Mapping[str, Any]) -> Dict[str, Any]:
    """Replay a retained certificate and reject changed conclusions or policy."""

    errors: List[str] = []
    if certificate.get("schema") != SCHEMA:
        errors.append("certificate_schema_invalid")
    observations = certificate.get("observations")
    policy = certificate.get("policy")
    if not isinstance(observations, list):
        errors.append("certificate_observations_invalid")
        observations = []
    if not isinstance(policy, Mapping):
        errors.append("certificate_policy_invalid")
        policy = {}
    replay: Dict[str, Any] | None = None
    if not errors:
        try:
            replay = certify_refinement(
                observations,
                relative_tolerance=policy["relative_tolerance"],
                refinement_ratio_tolerance=policy["refinement_ratio_tolerance"],
                minimum_observed_order=policy["minimum_observed_order"],
                maximum_observed_order=policy["maximum_observed_order"],
                safety_factor=policy["safety_factor"],
                absolute_floor=policy["absolute_floor"],
            )
        except (KeyError, TypeError, ValueError):
            errors.append("certificate_policy_invalid")
    if replay is not None and _canonical_json(dict(certificate)) != _canonical_json(replay):
        errors.append("certificate_replay_mismatch")
    return {
        "schema": "metaclaw.refinement-certificate-verification/2.0",
        "success": not errors,
        "errors": sorted(set(errors)),
        "source_sha256": certificate.get("source_sha256"),
        "terminal": certificate.get("terminal"),
        "replayed_terminal": replay.get("terminal") if replay else None,
    }


def _richardson_diagnostics(
    used: Sequence[Mapping[str, Any]],
    *,
    policy: Mapping[str, float],
    diagnostics: Dict[str, Any],
) -> tuple[Dict[str, Any], List[str]]:
    failures: List[str] = []
    coarse, medium, fine = used
    h1, h2, h3 = (float(item["characteristic_size"]) for item in used)
    v1, v2, v3 = (float(item["value"]) for item in used)
    r21 = h1 / h2
    r32 = h2 / h3
    diagnostics["refinement_ratios"] = [r21, r32]
    ratio_error = abs(r21 - r32) / max(r21, r32)
    if r21 <= 1.0 or r32 <= 1.0:
        failures.append("characteristic_size_does_not_strictly_refine")
    if ratio_error > policy["refinement_ratio_tolerance"]:
        failures.append("refinement_ratio_inconsistent")

    d21 = abs(v2 - v1)
    d32 = abs(v3 - v2)
    diagnostics["differences"] = [d21, d32]
    diagnostics["fine_value"] = v3

    signed21 = v2 - v1
    signed32 = v3 - v2
    diagnostics["signed_differences"] = [signed21, signed32]
    if d21 == 0.0 and d32 == 0.0:
        failures.append("identical_values_do_not_demonstrate_refinement_convergence")
        diagnostics["exact_plateau"] = True
        return diagnostics, failures
    if d21 <= 0.0 or d32 <= 0.0:
        failures.append("observed_order_not_estimable")
        return diagnostics, failures
    if d32 >= d21:
        failures.append("refinement_differences_do_not_decrease")
    if signed21 * signed32 <= 0.0:
        failures.append("oscillatory_or_stalled_refinement_not_supported")
    diagnostics["asymptotic_difference_reduction"] = d32 < d21

    representative_ratio = math.sqrt(r21 * r32)
    try:
        observed_order = math.log(d21 / d32) / math.log(representative_ratio)
    except (ValueError, ZeroDivisionError):
        failures.append("observed_order_not_estimable")
        return diagnostics, failures
    diagnostics["observed_order"] = observed_order
    if not math.isfinite(observed_order):
        failures.append("observed_order_not_finite")
        return diagnostics, failures
    if observed_order < policy["minimum_observed_order"]:
        failures.append("observed_order_below_minimum")
    if observed_order > policy["maximum_observed_order"]:
        failures.append("observed_order_above_maximum")

    denominator = representative_ratio**observed_order - 1.0
    if not math.isfinite(denominator) or denominator <= 0.0:
        failures.append("richardson_denominator_invalid")
        return diagnostics, failures
    extrapolated = v3 + (v3 - v2) / denominator
    scale = max(abs(extrapolated), abs(v3), policy["absolute_floor"])
    relative_error = abs(v3 - extrapolated) / scale
    fine_gci = policy["safety_factor"] * d32 / (scale * denominator)
    diagnostics.update(
        {
            "extrapolated_value": extrapolated,
            "relative_extrapolation_error": relative_error,
            "fine_grid_gci": fine_gci,
            "exact_plateau": False,
        }
    )
    if relative_error > policy["relative_tolerance"]:
        failures.append("richardson_relative_error_exceeds_tolerance")
    if fine_gci > policy["relative_tolerance"]:
        failures.append("fine_grid_gci_exceeds_tolerance")
    return diagnostics, failures


def _normalize_observation(
    observation: Mapping[str, Any], index: int
) -> tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    if not isinstance(observation, Mapping):
        return {
            "run_id": "",
            "characteristic_size": None,
            "value": None,
            "quantity": "",
            "unit": "",
            "artifact_sha256": "",
            "mode_identity_sha256": "",
        }, [f"observations[{index}]_must_be_an_object"]

    run_id = str(observation.get("run_id") or "").strip()
    quantity = str(observation.get("quantity") or "").strip()
    unit = str(observation.get("unit") or "").strip()
    artifact_sha256 = str(observation.get("artifact_sha256") or "").strip().lower()
    mode_identity_sha256 = str(
        observation.get("mode_identity_sha256") or ""
    ).strip().lower()
    characteristic_size = _finite_float(observation.get("characteristic_size"))
    value = _finite_float(observation.get("value"))
    if not run_id:
        errors.append(f"observations[{index}].run_id_missing")
    if not quantity:
        errors.append(f"observations[{index}].quantity_missing")
    if not unit:
        errors.append(f"observations[{index}].unit_missing")
    if characteristic_size is None or characteristic_size <= 0.0:
        errors.append(f"observations[{index}].characteristic_size_invalid")
    if value is None:
        errors.append(f"observations[{index}].value_invalid")
    if not _SHA256_RE.fullmatch(artifact_sha256):
        errors.append(f"observations[{index}].artifact_sha256_invalid")
    if mode_identity_sha256 and not _SHA256_RE.fullmatch(mode_identity_sha256):
        errors.append(f"observations[{index}].mode_identity_sha256_invalid")
    return {
        "run_id": run_id,
        "characteristic_size": characteristic_size,
        "value": value,
        "quantity": quantity,
        "unit": unit,
        "artifact_sha256": artifact_sha256,
        "mode_identity_sha256": mode_identity_sha256,
    }, errors


def _validate_policy(policy: Mapping[str, float]) -> List[str]:
    errors: List[str] = []
    for key in (
        "relative_tolerance",
        "refinement_ratio_tolerance",
        "minimum_observed_order",
        "maximum_observed_order",
        "safety_factor",
        "absolute_floor",
    ):
        value = policy[key]
        if not math.isfinite(value) or value <= 0.0:
            errors.append(f"policy.{key}_must_be_positive_and_finite")
    if policy["minimum_observed_order"] >= policy["maximum_observed_order"]:
        errors.append("policy.observed_order_bounds_invalid")
    return errors


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _canonical_json(value: Any) -> str:
    return yaml_io.dumps(value, sort_keys=True)
