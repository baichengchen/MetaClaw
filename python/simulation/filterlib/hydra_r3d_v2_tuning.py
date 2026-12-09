"""Fail-closed, no-launch calibration and tuning for Hydra-R3D v2.

This module turns *already analyzed* HFSS evidence into deterministic geometry
proposals.  It does not launch AEDT, query a license, synthesize solver output,
or claim that a proposal is a verified filter.  In particular:

* isolated-cavity frequency correction uses the reviewed TE101 frequency law;
* aperture, external-Q, signed-k, and branch-map inverses require at least
  three strictly monotonic, uncertainty-separated HFSS points;
* assembled-response tuning uses only a local, bracketed trust-region model;
* every proposed geometry still requires nominal and independent fine-mesh
  production-Discrete HFSS verification.

The schemas are deliberately small and exact.  Hashes are semantic SHA-256
values over versioned canonical YAML with the record's own hash field omitted.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
from .artifact_io import ENCODING, artifact_identity, plain_data

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .hydra_r3d import canonical_sha256
from .hydra_r3d_v2 import (
    HydraR3DV2Design,
    generate_hydra_r3d_v2_design,
)


VARIABLE_CATALOG_SCHEMA = "metaclaw.hydra-r3d-v2-tuning-variable-catalog/1.1"
STATE_SCHEMA = "metaclaw.hydra-r3d-v2-tuning-state/1.1"
COUPON_SAMPLE_SCHEMA = "metaclaw.hydra-r3d-v2-bound-coupon-sample/1.1"
DIAGNOSTIC_SAMPLE_SCHEMA = "metaclaw.hydra-r3d-v2-bound-diagnostic-sample/1.1"
SYNTHETIC_DIAGNOSTIC_SCHEMA = "metaclaw.hydra-r3d-v2-synthetic-diagnostic/1.1"
MONOTONIC_FIT_SCHEMA = "metaclaw.hydra-r3d-v2-monotonic-inverse-fit/1.1"
PROPOSAL_SCHEMA = "metaclaw.hydra-r3d-v2-tuning-proposal/1.1"
HISTORY_ENTRY_SCHEMA = "metaclaw.hydra-r3d-v2-tuning-history-entry/1.1"
HISTORY_SCHEMA = "metaclaw.hydra-r3d-v2-tuning-history/1.1"

COUPON_CAMPAIGN_ANALYSIS_SCHEMA = (
    "metaclaw.hydra-r3d-v2-coupon-campaign-analysis/1.1"
)
COUPON_ANALYSIS_SCHEMA = "metaclaw.hydra-r3d-v2-coupon-analysis/1.1"
BOUND_DIAGNOSTIC_SCHEMA = "metaclaw.hydra-r3d-bound-diagnostic-evaluation/1.1"
BOUND_RUN_INSPECTION_SCHEMA = "metaclaw.hydra-r3d-bound-run-inspection/1.1"

SHA256_RE = re.compile(r"[0-9a-f]{64}")
C_M_PER_S = 299_792_458.0
MODE_NAMES = ("Ax", "Ay", "Bx", "By", "Cx", "Cy")
PATHS = ("A", "B", "C")
F0_HZ = 10.0e9
BW_HZ = 819_672_131.147541

EXPECTED_COUPON_FAMILIES = {
    **{f"coupon_cavity_{mode.lower()}": "isolated_cavity" for mode in MODE_NAMES},
    "coupon_k_ax_ay": "resonator_pair_signed_k",
    "coupon_k_bx_by": "resonator_pair_signed_k",
    "coupon_k_cx_cy": "resonator_pair_signed_k",
    "coupon_k_ay_by": "resonator_pair_signed_k",
    "coupon_k_by_cy": "resonator_pair_signed_k",
    "coupon_k_ay_cy_sidecar": "resonator_pair_signed_k",
    **{f"coupon_qe_source_{path.lower()}": "external_q_end_to_end" for path in PATHS},
    **{f"coupon_qe_load_{path.lower()}": "external_q_end_to_end" for path in PATHS},
    "coupon_branch_input": "complex_branch_map",
    "coupon_branch_output": "complex_branch_map",
}

QE_VARIABLES = {
    **{f"coupon_qe_source_{path.lower()}": f"{path}SourceIrisWidth" for path in PATHS},
    **{f"coupon_qe_load_{path.lower()}": f"{path}LoadIrisWidth" for path in PATHS},
}
K_VARIABLES = {
    "coupon_k_ax_ay": "AInternalIrisWidth",
    "coupon_k_bx_by": "BInternalIrisWidth",
    "coupon_k_cx_cy": "CInternalIrisWidth",
    "coupon_k_ay_by": "AyBySlotX",
    "coupon_k_by_cy": "ByCySlotX",
    "coupon_k_ay_cy_sidecar": "SidecarWidth",
}
BRANCH_VARIABLES = {
    "input": {path: f"{path}SourceIrisWidth" for path in PATHS},
    "output": {path: f"{path}LoadIrisWidth" for path in PATHS},
}
FULL_ASSEMBLY_VARIABLES = (
    "InputMatchWidth",
    "OutputMatchWidth",
    "JunctionBridgeLength",
    "StraightLaneLength",
)


class HydraTuningEvidenceError(ValueError):
    """Raised when a tuning input is malformed, stale, or insufficiently bound."""


class HydraTuningDataRequired(ValueError):
    """Raised by a direct inverse request when multi-point truth is absent."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HydraTuningEvidenceError(f"{label} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise HydraTuningEvidenceError(f"{label} must be finite")
    return result


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _canonical_without(record: Mapping[str, Any], hash_field: str) -> str:
    payload = {key: value for key, value in record.items() if key != hash_field}
    return canonical_sha256(payload)


def _seal(payload: Mapping[str, Any], hash_field: str) -> dict[str, Any]:
    result = deepcopy(dict(payload))
    if hash_field in result:
        raise ValueError(f"payload already contains {hash_field}")
    result["encoding"] = ENCODING
    result[hash_field] = canonical_sha256(result)
    return result


def _require_seal(record: Mapping[str, Any], hash_field: str, label: str) -> None:
    if record.get("encoding") != ENCODING:
        raise HydraTuningEvidenceError(f"{label} encoding mismatch")
    retained = record.get(hash_field)
    if not _is_sha256(retained) or retained != _canonical_without(record, hash_field):
        raise HydraTuningEvidenceError(f"{label} SHA-256 mismatch")


def _require_exact_keys(
    record: Mapping[str, Any], required: Iterable[str], label: str
) -> None:
    expected = set(required) | {"encoding"}
    if record.get("encoding") != ENCODING:
        raise HydraTuningEvidenceError(f"{label} encoding mismatch")
    actual = set(record)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise HydraTuningEvidenceError(
            f"{label} key set mismatch; missing={missing}, extra={extra}"
        )


def _quantized_delta(delta_mm: float, resolution_mm: float) -> float:
    """Round a signed change to the nearest manufacturing resolution.

    Python's binary/banker's rounding is intentionally avoided so repeated
    proposals are platform-stable at half-grid values.
    """

    value = _finite(delta_mm, "delta_mm")
    resolution = _finite(resolution_mm, "resolution_mm")
    if resolution <= 0.0:
        raise HydraTuningEvidenceError("manufacturing resolution must be positive")
    magnitude = math.floor(abs(value) / resolution + 0.5) * resolution
    return math.copysign(magnitude, value) if magnitude else 0.0


@dataclass(frozen=True, slots=True)
class HydraTuningPolicy:
    manufacturing_resolution_mm: float = 0.025
    cavity_max_step_mm: float = 0.50
    aperture_max_step_mm: float = 0.30
    branch_max_step_mm: float = 0.20
    initial_trust_radius_mm: float = 0.30
    minimum_trust_radius_mm: float = 0.025
    maximum_trust_radius_mm: float = 1.00
    monotonic_min_points: int = 3
    monotonic_sigma_separation: float = 3.0
    maximum_inverse_uncertainty_mm: float = 0.20
    maximum_local_model_relative_residual: float = 0.25
    trust_shrink_ratio: float = 0.50
    trust_expand_ratio: float = 2.00
    trust_reject_rho: float = 0.10
    trust_shrink_rho: float = 0.25
    trust_expand_rho: float = 0.75

    def __post_init__(self) -> None:
        positive = (
            self.manufacturing_resolution_mm,
            self.cavity_max_step_mm,
            self.aperture_max_step_mm,
            self.branch_max_step_mm,
            self.initial_trust_radius_mm,
            self.minimum_trust_radius_mm,
            self.maximum_trust_radius_mm,
            self.monotonic_sigma_separation,
            self.maximum_inverse_uncertainty_mm,
            self.maximum_local_model_relative_residual,
            self.trust_shrink_ratio,
            self.trust_expand_ratio,
        )
        if any(not math.isfinite(float(value)) or value <= 0.0 for value in positive):
            raise ValueError("tuning policy positive fields must be finite and positive")
        if self.monotonic_min_points < 3:
            raise ValueError("aperture inverse fits require at least three points")
        if not (
            self.minimum_trust_radius_mm
            <= self.initial_trust_radius_mm
            <= self.maximum_trust_radius_mm
        ):
            raise ValueError("trust-region radius ordering is invalid")
        if not 0.0 <= self.trust_reject_rho <= self.trust_shrink_rho < self.trust_expand_rho:
            raise ValueError("trust-region rho thresholds are invalid")

    def to_payload(self) -> dict[str, Any]:
        return {
            "manufacturing_resolution_mm": self.manufacturing_resolution_mm,
            "cavity_max_step_mm": self.cavity_max_step_mm,
            "aperture_max_step_mm": self.aperture_max_step_mm,
            "branch_max_step_mm": self.branch_max_step_mm,
            "initial_trust_radius_mm": self.initial_trust_radius_mm,
            "minimum_trust_radius_mm": self.minimum_trust_radius_mm,
            "maximum_trust_radius_mm": self.maximum_trust_radius_mm,
            "monotonic_min_points": self.monotonic_min_points,
            "monotonic_sigma_separation": self.monotonic_sigma_separation,
            "maximum_inverse_uncertainty_mm": self.maximum_inverse_uncertainty_mm,
            "maximum_local_model_relative_residual": self.maximum_local_model_relative_residual,
            "trust_shrink_ratio": self.trust_shrink_ratio,
            "trust_expand_ratio": self.trust_expand_ratio,
            "trust_reject_rho": self.trust_reject_rho,
            "trust_shrink_rho": self.trust_shrink_rho,
            "trust_expand_rho": self.trust_expand_rho,
        }


def build_hydra_tuning_variable_catalog(
    design: HydraR3DV2Design | None = None,
) -> dict[str, Any]:
    """Derive the only automatically adjustable variables from Hydra v2."""

    chosen = generate_hydra_r3d_v2_design() if design is None else design
    chosen.validate_integrity()
    variables: list[dict[str, Any]] = []
    for cavity in chosen.physical_spec["cavities"]:
        mode = str(cavity["mode"])
        value = float(cavity["length_mm"])
        variables.append(
            {
                "id": f"CavityLength{mode}",
                "kind": "compound_cavity_length",
                "stage": "cavity_frequency",
                "value_mm": value,
                "minimum_mm": value - 1.5,
                "maximum_mm": value + 1.5,
                "physical_ids": [str(cavity["physical_id"])],
                "backend_name": None,
                "rebuild_required": True,
            }
        )
    for item in chosen.physical_spec["solver_parameters"]:
        variables.append(
            {
                "id": str(item["id"]),
                "kind": "native_solver_parameter",
                "stage": (
                    "junction_branch_map"
                    if item["id"] in {"InputMatchWidth", "OutputMatchWidth"}
                    else "aperture_qe_k"
                ),
                "value_mm": float(item["value"]),
                "minimum_mm": float(item["minimum"]),
                "maximum_mm": float(item["maximum"]),
                "physical_ids": [
                    str(ref["primitive_id"])
                    for ref in chosen.geometry_parameter_refs
                    if ref["parameter_id"] == item["id"]
                ],
                "backend_name": str(item["backend_names"]["hfss"]),
                "rebuild_required": False,
            }
        )
    parameters = chosen.physical_spec["parameters"]
    for identifier, source, stage in (
        ("SidecarWidth", "sidecar_width_mm", "aperture_qe_k"),
        ("JunctionBridgeLength", "junction_bridge_length_mm", "junction_branch_map"),
        ("StraightLaneLength", "straight_lane_length_mm", "junction_branch_map"),
    ):
        record = parameters[source]
        variables.append(
            {
                "id": identifier,
                "kind": "compound_rebuild_parameter",
                "stage": stage,
                "value_mm": float(record["value_mm"]),
                "minimum_mm": float(record["minimum_mm"]),
                "maximum_mm": float(record["maximum_mm"]),
                "physical_ids": (
                    [
                        "air_cross_ay_cy_a_tap",
                        "air_cross_ay_cy_sidecar",
                        "air_cross_ay_cy_c_tap",
                    ]
                    if identifier == "SidecarWidth"
                    else []
                ),
                "backend_name": None,
                "rebuild_required": True,
            }
        )
    variables.sort(key=lambda item: item["id"])
    if len({item["id"] for item in variables}) != len(variables):
        raise ValueError("Hydra v2 tuning variable IDs are duplicated")
    payload = {
        "schema": VARIABLE_CATALOG_SCHEMA,
        "encoding": ENCODING,
        "design_artifact_id": chosen.artifact_id,
        "base_geometry_sha256": chosen.geometry_sha256,
        "design_integrity_sha256": chosen.integrity_sha256,
        "manufacturing_contract": {
            "minimum_wall_mm": float(
                chosen.physical_spec["manufacturing"]["minimum_wall_mm"]
            ),
            "dimensional_tolerance_mm": float(
                chosen.physical_spec["manufacturing"]["dimensional_tolerance_mm"]
            ),
            "lane_te20_decay_minimum_length_mm": 38.5,
            "sidecar_width_maximum_for_cutoff_mm": 5.5,
            "minimum_second_cavity_common_overlap_mm": 10.0,
        },
        "variables": variables,
    }
    return _seal(payload, "catalog_sha256")


def _catalog_records(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if catalog.get("schema") != VARIABLE_CATALOG_SCHEMA:
        raise HydraTuningEvidenceError("variable catalog schema mismatch")
    _require_seal(catalog, "catalog_sha256", "variable catalog")
    records = catalog.get("variables")
    if not isinstance(records, list) or not records:
        raise HydraTuningEvidenceError("variable catalog is empty")
    result: dict[str, Mapping[str, Any]] = {}
    for item in records:
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
            raise HydraTuningEvidenceError("variable catalog entry is malformed")
        if item["id"] in result:
            raise HydraTuningEvidenceError("variable catalog IDs are duplicated")
        minimum = _finite(item.get("minimum_mm"), f"{item['id']}.minimum_mm")
        maximum = _finite(item.get("maximum_mm"), f"{item['id']}.maximum_mm")
        value = _finite(item.get("value_mm"), f"{item['id']}.value_mm")
        if not minimum <= value <= maximum:
            raise HydraTuningEvidenceError("catalog seed violates its bounds")
        result[item["id"]] = item
    return result


def _hard_geometry_audit(
    values_mm: Mapping[str, Any], catalog: Mapping[str, Any]
) -> dict[str, Any]:
    records = _catalog_records(catalog)
    if set(values_mm) != set(records):
        raise HydraTuningEvidenceError("state variable roster differs from the v2 catalog")
    checks: list[dict[str, Any]] = []
    normalized: dict[str, float] = {}
    for identifier, record in records.items():
        value = _finite(values_mm[identifier], identifier)
        minimum = float(record["minimum_mm"])
        maximum = float(record["maximum_mm"])
        passed = minimum <= value <= maximum
        checks.append(
            {
                "name": f"bound:{identifier}",
                "passed": passed,
                "value_mm": value,
                "minimum_mm": minimum,
                "maximum_mm": maximum,
            }
        )
        normalized[identifier] = value

    # The second resonators must retain enough common x overlap for all three
    # reviewed cross-coupling features after independent cavity trims.
    intervals = []
    for path in PATHS:
        first = normalized[f"CavityLength{path}x"]
        second = normalized[f"CavityLength{path}y"]
        intervals.append((first + 2.0, first + 2.0 + second))
    overlap = min(high for _, high in intervals) - max(low for low, _ in intervals)
    minimum_overlap = float(
        catalog["manufacturing_contract"][
            "minimum_second_cavity_common_overlap_mm"
        ]
    )
    checks.append(
        {
            "name": "second_cavity_common_cross_coupling_overlap",
            "passed": overlap >= minimum_overlap,
            "observed_mm": overlap,
            "minimum_mm": minimum_overlap,
        }
    )
    straight = normalized["StraightLaneLength"]
    checks.append(
        {
            "name": "straight_lane_te20_evanescent_decay_length",
            "passed": straight >= 38.5,
            "observed_mm": straight,
            "minimum_mm": 38.5,
        }
    )
    sidecar = normalized["SidecarWidth"]
    checks.append(
        {
            "name": "sidecar_below_cutoff_reviewed_width",
            "passed": sidecar <= 5.5,
            "observed_mm": sidecar,
            "maximum_mm": 5.5,
        }
    )
    # Aperture maxima in v2 leave at least the reviewed 0.8 mm ligament.
    aperture_ids = [
        key
        for key in normalized
        if key.endswith("IrisWidth") or key.endswith("SlotX")
    ]
    checks.append(
        {
            "name": "aperture_manufacturing_bounds",
            "passed": all(
                float(records[key]["minimum_mm"])
                <= normalized[key]
                <= float(records[key]["maximum_mm"])
                for key in aperture_ids
            ),
            "minimum_wall_mm": 0.8,
            "aperture_ids": aperture_ids,
        }
    )
    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "normalized_values_mm": normalized,
        "audit_sha256": canonical_sha256(checks),
    }


def create_hydra_tuning_state(
    *,
    values_mm: Mapping[str, Any] | None = None,
    realization: str = "canonical_bound_geometry",
    geometry_sha256: str | None = None,
    parent_proposal_sha256: str | None = None,
    catalog: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one immutable parameter state.

    ``solver_realized`` states must carry the geometry SHA-256 emitted by the
    rebuilt design.  ``proposed_unrealized`` states deliberately carry no
    geometry hash and cannot be paired with solver evidence.
    """

    chosen_catalog = (
        build_hydra_tuning_variable_catalog() if catalog is None else deepcopy(dict(catalog))
    )
    records = _catalog_records(chosen_catalog)
    chosen_values = (
        {key: float(record["value_mm"]) for key, record in records.items()}
        if values_mm is None
        else dict(values_mm)
    )
    audit = _hard_geometry_audit(chosen_values, chosen_catalog)
    if not audit["passed"]:
        failed = [item["name"] for item in audit["checks"] if not item["passed"]]
        raise HydraTuningEvidenceError(f"state violates hard geometry constraints: {failed}")
    if realization not in {
        "canonical_bound_geometry",
        "solver_realized",
        "proposed_unrealized",
    }:
        raise HydraTuningEvidenceError("unknown state realization class")
    if realization == "canonical_bound_geometry":
        expected = chosen_catalog["base_geometry_sha256"]
        if geometry_sha256 is not None and geometry_sha256 != expected:
            raise HydraTuningEvidenceError("canonical state geometry hash mismatch")
        geometry_sha256 = expected
    elif realization == "solver_realized":
        if not _is_sha256(geometry_sha256):
            raise HydraTuningEvidenceError("solver-realized state requires geometry SHA-256")
    elif geometry_sha256 is not None:
        raise HydraTuningEvidenceError("unrealized proposal cannot assert a geometry SHA-256")
    if parent_proposal_sha256 is not None and not _is_sha256(parent_proposal_sha256):
        raise HydraTuningEvidenceError("parent proposal SHA-256 is malformed")
    payload = {
        "schema": STATE_SCHEMA,
        "encoding": ENCODING,
        "catalog_sha256": chosen_catalog["catalog_sha256"],
        "realization": realization,
        "geometry_sha256": geometry_sha256,
        "parent_proposal_sha256": parent_proposal_sha256,
        "values_mm": audit["normalized_values_mm"],
        "hard_geometry_audit": {
            "passed": audit["passed"],
            "checks": audit["checks"],
            "audit_sha256": audit["audit_sha256"],
        },
    }
    return _seal(payload, "state_sha256")


def validate_hydra_tuning_state(
    state: Mapping[str, Any], *, catalog: Mapping[str, Any] | None = None
) -> dict[str, float]:
    chosen_catalog = build_hydra_tuning_variable_catalog() if catalog is None else catalog
    _require_exact_keys(
        state,
        {
            "schema",
            "catalog_sha256",
            "realization",
            "geometry_sha256",
            "parent_proposal_sha256",
            "values_mm",
            "hard_geometry_audit",
            "state_sha256",
        },
        "tuning state",
    )
    if state.get("schema") != STATE_SCHEMA:
        raise HydraTuningEvidenceError("tuning state schema mismatch")
    _require_seal(state, "state_sha256", "tuning state")
    if state.get("catalog_sha256") != chosen_catalog.get("catalog_sha256"):
        raise HydraTuningEvidenceError("tuning state uses a stale variable catalog")
    values = state.get("values_mm")
    if not isinstance(values, Mapping):
        raise HydraTuningEvidenceError("tuning state values are missing")
    audit = _hard_geometry_audit(values, chosen_catalog)
    retained = state.get("hard_geometry_audit")
    if not isinstance(retained, Mapping) or retained != {
        "passed": audit["passed"],
        "checks": audit["checks"],
        "audit_sha256": audit["audit_sha256"],
    }:
        raise HydraTuningEvidenceError("tuning state hard-geometry audit is stale")
    if not audit["passed"]:
        raise HydraTuningEvidenceError("tuning state violates hard geometry constraints")
    realization = state.get("realization")
    geometry = state.get("geometry_sha256")
    if realization in {"canonical_bound_geometry", "solver_realized"}:
        if not _is_sha256(geometry):
            raise HydraTuningEvidenceError("realized state lacks geometry SHA-256")
    elif realization == "proposed_unrealized":
        if geometry is not None:
            raise HydraTuningEvidenceError("unrealized state asserts a geometry SHA-256")
    else:
        raise HydraTuningEvidenceError("tuning state realization class is invalid")
    return dict(audit["normalized_values_mm"])


def _validate_coupon_case_analysis(
    coupon_id: str,
    result: Mapping[str, Any],
    design_bindings: Mapping[str, Any],
) -> str:
    expected_family = EXPECTED_COUPON_FAMILIES[coupon_id]
    if result.get("schema") != COUPON_ANALYSIS_SCHEMA:
        raise HydraTuningEvidenceError(f"{coupon_id} analysis schema mismatch")
    if result.get("coupon_id") != coupon_id or result.get("family") != expected_family:
        raise HydraTuningEvidenceError(f"{coupon_id} identity/family mismatch")
    _require_seal(result, "analysis_sha256", f"{coupon_id} analysis")
    evidence_class = result.get("evidence_class")
    if evidence_class not in {"solver_native", "synthetic_only"}:
        raise HydraTuningEvidenceError(f"{coupon_id} evidence class is invalid")
    if not _is_sha256(result.get("evidence_sha256")):
        raise HydraTuningEvidenceError(f"{coupon_id} evidence hash is invalid")
    bindings = result.get("bindings")
    if not isinstance(bindings, Mapping):
        raise HydraTuningEvidenceError(f"{coupon_id} bindings are missing")
    for key in (
        "artifact_id",
        "design_integrity_sha256",
        "design_payload_sha256",
        "circuit_design_sha256",
        "circuit_matrix_sha256",
        "geometry_sha256",
        "construction_validation_sha256",
    ):
        if bindings.get(key) != design_bindings.get(key):
            raise HydraTuningEvidenceError(f"{coupon_id} design binding {key} is stale")
    metrics = result.get("metrics")
    if not isinstance(metrics, Mapping):
        raise HydraTuningEvidenceError(f"{coupon_id} metrics are missing")
    required_metric = {
        "isolated_cavity": "measured_frequency_hz",
        "resonator_pair_signed_k": "measured_signed_physical_k",
        "external_q_end_to_end": "measured_qe",
        "complex_branch_map": "complex_branch_map",
    }[expected_family]
    if required_metric not in metrics:
        raise HydraTuningEvidenceError(f"{coupon_id} lacks {required_metric}")
    if required_metric != "complex_branch_map":
        _finite(metrics[required_metric], f"{coupon_id}.{required_metric}")
    else:
        branch = metrics[required_metric]
        if not isinstance(branch, Mapping) or set(branch) != set(PATHS):
            raise HydraTuningEvidenceError(f"{coupon_id} complex branch map is malformed")
        for path in PATHS:
            value = branch[path]
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise HydraTuningEvidenceError(f"{coupon_id} branch {path} is malformed")
            _finite(value[0], f"{coupon_id}.{path}.real")
            _finite(value[1], f"{coupon_id}.{path}.imag")
    return str(evidence_class)


def validate_coupon_campaign_analysis(analysis: Mapping[str, Any]) -> str:
    """Validate the analyzer output and return its real evidence class."""

    if analysis.get("schema") != COUPON_CAMPAIGN_ANALYSIS_SCHEMA:
        raise HydraTuningEvidenceError("coupon campaign analysis schema mismatch")
    _require_seal(analysis, "campaign_analysis_sha256", "coupon campaign analysis")
    if not _is_sha256(analysis.get("campaign_sha256")):
        raise HydraTuningEvidenceError("coupon campaign SHA-256 is invalid")
    bindings = analysis.get("design_bindings")
    if not isinstance(bindings, Mapping):
        raise HydraTuningEvidenceError("coupon campaign design bindings are missing")
    for key in (
        "artifact_id",
        "design_integrity_sha256",
        "design_payload_sha256",
        "circuit_design_sha256",
        "circuit_matrix_sha256",
        "geometry_sha256",
        "construction_validation_sha256",
    ):
        if key not in bindings or (key.endswith("sha256") and not _is_sha256(bindings[key])):
            raise HydraTuningEvidenceError(f"coupon campaign binding {key} is invalid")
    cases = analysis.get("case_analyses")
    if not isinstance(cases, Mapping) or set(cases) != set(EXPECTED_COUPON_FAMILIES):
        raise HydraTuningEvidenceError("coupon campaign must contain exactly twenty analyses")
    if analysis.get("analysis_count") != 20:
        raise HydraTuningEvidenceError("coupon campaign analysis_count must be 20")
    evidence_classes = {
        _validate_coupon_case_analysis(coupon_id, cases[coupon_id], bindings)
        for coupon_id in sorted(cases)
    }
    if len(evidence_classes) != 1:
        raise HydraTuningEvidenceError("coupon campaign mixes evidence classes")
    evidence_class = next(iter(evidence_classes))
    asserted_solver_native = analysis.get("all_evidence_solver_native") is True
    if asserted_solver_native != (evidence_class == "solver_native"):
        raise HydraTuningEvidenceError("coupon campaign solver-native assertion is inconsistent")
    gauge = analysis.get("gauge_compatibility")
    if not isinstance(gauge, Mapping):
        raise HydraTuningEvidenceError("coupon campaign gauge analysis is missing")
    if "gauge_analysis_sha256" in gauge:
        _require_seal(gauge, "gauge_analysis_sha256", "coupon gauge analysis")
    return evidence_class


def bind_coupon_campaign_sample(
    state: Mapping[str, Any], analysis: Mapping[str, Any]
) -> dict[str, Any]:
    validate_hydra_tuning_state(state)
    if state.get("realization") == "proposed_unrealized":
        raise HydraTuningEvidenceError("unrealized state cannot bind coupon evidence")
    evidence_class = validate_coupon_campaign_analysis(analysis)
    geometry = analysis["design_bindings"]["geometry_sha256"]
    if geometry != state.get("geometry_sha256"):
        raise HydraTuningEvidenceError("coupon analysis geometry differs from its tuning state")
    payload = {
        "schema": COUPON_SAMPLE_SCHEMA,
        "encoding": ENCODING,
        "state": deepcopy(dict(state)),
        "state_sha256": state["state_sha256"],
        "source_analysis": deepcopy(dict(analysis)),
        "source_analysis_sha256": analysis["campaign_analysis_sha256"],
        "evidence_class": evidence_class,
        "geometry_sha256": geometry,
        "promotion_scope": "calibration_input_only",
    }
    return _seal(payload, "sample_sha256")


def validate_coupon_campaign_sample(sample: Mapping[str, Any]) -> None:
    _require_exact_keys(
        sample,
        {
            "schema",
            "state",
            "state_sha256",
            "source_analysis",
            "source_analysis_sha256",
            "evidence_class",
            "geometry_sha256",
            "promotion_scope",
            "sample_sha256",
        },
        "coupon calibration sample",
    )
    if sample.get("schema") != COUPON_SAMPLE_SCHEMA:
        raise HydraTuningEvidenceError("coupon sample schema mismatch")
    _require_seal(sample, "sample_sha256", "coupon sample")
    state = sample.get("state")
    analysis = sample.get("source_analysis")
    if not isinstance(state, Mapping) or not isinstance(analysis, Mapping):
        raise HydraTuningEvidenceError("coupon sample state/analysis is missing")
    validate_hydra_tuning_state(state)
    evidence_class = validate_coupon_campaign_analysis(analysis)
    if (
        sample.get("state_sha256") != state.get("state_sha256")
        or sample.get("source_analysis_sha256")
        != analysis.get("campaign_analysis_sha256")
        or sample.get("evidence_class") != evidence_class
        or sample.get("geometry_sha256") != state.get("geometry_sha256")
        or sample.get("geometry_sha256")
        != analysis["design_bindings"]["geometry_sha256"]
        or sample.get("promotion_scope") != "calibration_input_only"
    ):
        raise HydraTuningEvidenceError("coupon sample cross-binding mismatch")


def _rehash_bound_artifact(analysis: Mapping[str, Any]) -> None:
    artifact = analysis.get("artifact")
    if not isinstance(artifact, Mapping):
        raise HydraTuningEvidenceError("bound diagnostic artifact is missing")
    path_value = artifact.get("path")
    if not isinstance(path_value, str) or not _is_sha256(artifact.get("sha256")):
        raise HydraTuningEvidenceError("bound diagnostic artifact binding is malformed")
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise HydraTuningEvidenceError("bound diagnostic artifact path is unsafe")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != artifact["sha256"]:
        raise HydraTuningEvidenceError("bound diagnostic Touchstone hash mismatch")


def validate_bound_diagnostic_analysis(analysis: Mapping[str, Any]) -> None:
    if analysis.get("schema") != BOUND_DIAGNOSTIC_SCHEMA:
        raise HydraTuningEvidenceError("bound diagnostic analysis schema mismatch")
    _require_seal(analysis, "bound_diagnostic_sha256", "bound diagnostic analysis")
    inner = {
        key: deepcopy(value)
        for key, value in analysis.items()
        if key not in {"bound_run", "bound_diagnostic_sha256"}
    }
    retained_inner = inner.pop("diagnostic_sha256", None)
    if not _is_sha256(retained_inner) or retained_inner != canonical_sha256(inner):
        raise HydraTuningEvidenceError("inner diagnostic SHA-256 mismatch")
    bound_run = analysis.get("bound_run")
    if not isinstance(bound_run, Mapping):
        raise HydraTuningEvidenceError("bound diagnostic run inspection is missing")
    if bound_run.get("schema") != BOUND_RUN_INSPECTION_SCHEMA:
        raise HydraTuningEvidenceError("bound diagnostic run inspection schema mismatch")
    _require_seal(bound_run, "inspection_sha256", "bound run inspection")
    if not (
        bound_run.get("profile") == "diagnostic_interpolating"
        and bound_run.get("integrity_verified") is True
        and bound_run.get("native_solve_verified") is True
        and bound_run.get("promotion_eligible") is False
        and analysis.get("promotion_eligible") is False
        and analysis.get("fullwave_validated") is False
        and analysis.get("production_spacing_gates_applied") is False
        and analysis.get("production_notch_gates_applied") is False
    ):
        raise HydraTuningEvidenceError("diagnostic promotion/nonpromotion contract drift")
    _rehash_bound_artifact(analysis)


def bind_bound_diagnostic_sample(
    state: Mapping[str, Any], analysis: Mapping[str, Any]
) -> dict[str, Any]:
    validate_hydra_tuning_state(state)
    if state.get("realization") == "proposed_unrealized":
        raise HydraTuningEvidenceError("unrealized state cannot bind diagnostic evidence")
    validate_bound_diagnostic_analysis(analysis)
    bound_run = analysis["bound_run"]
    geometry = bound_run.get("geometry_sha256")
    if geometry != state.get("geometry_sha256"):
        raise HydraTuningEvidenceError("diagnostic geometry differs from its tuning state")
    payload = {
        "schema": DIAGNOSTIC_SAMPLE_SCHEMA,
        "encoding": ENCODING,
        "state": deepcopy(dict(state)),
        "state_sha256": state["state_sha256"],
        "source_analysis": deepcopy(dict(analysis)),
        "source_analysis_sha256": analysis["bound_diagnostic_sha256"],
        "evidence_class": "solver_native",
        "geometry_sha256": geometry,
        "promotion_scope": "nonpromoting_101_point_geometry_diagnostic",
    }
    return _seal(payload, "sample_sha256")


def load_bound_diagnostic_sample(
    run_root: str | Path, state: Mapping[str, Any]
) -> dict[str, Any]:
    """Re-open and independently evaluate a solved diagnostic run root."""

    from .hydra_r3d_bound_evidence import evaluate_hydra_bound_diagnostic_run

    analysis = evaluate_hydra_bound_diagnostic_run(run_root)
    return bind_bound_diagnostic_sample(state, analysis)


def create_synthetic_diagnostic_sample(
    state: Mapping[str, Any],
    *,
    residual_vector: Sequence[float],
    diagnostic_checks_passed: bool = False,
) -> dict[str, Any]:
    """Create an explicit synthetic-only fixture for no-launch tests.

    This helper cannot emit ``solver_native`` and its samples are permanently
    ineligible for either a production-run recommendation or promotion.
    """

    validate_hydra_tuning_state(state)
    residual = [_finite(value, "synthetic residual") for value in residual_vector]
    if len(residual) != 4:
        raise HydraTuningEvidenceError("synthetic diagnostic residual must have four terms")
    source = _seal(
        {
            "schema": SYNTHETIC_DIAGNOSTIC_SCHEMA,
            "encoding": ENCODING,
            "residual_vector": residual,
            "objective": 0.5 * float(np.dot(residual, residual)),
            "diagnostic_checks_passed": bool(diagnostic_checks_passed),
            "promotion_eligible": False,
            "hfss_solver_export": False,
            "synthetic_fixture": True,
        },
        "synthetic_analysis_sha256",
    )
    payload = {
        "schema": DIAGNOSTIC_SAMPLE_SCHEMA,
        "encoding": ENCODING,
        "state": deepcopy(dict(state)),
        "state_sha256": state["state_sha256"],
        "source_analysis": source,
        "source_analysis_sha256": source["synthetic_analysis_sha256"],
        "evidence_class": "synthetic_only",
        "geometry_sha256": state.get("geometry_sha256"),
        "promotion_scope": "synthetic_test_fixture_only",
    }
    return _seal(payload, "sample_sha256")


def validate_diagnostic_sample(sample: Mapping[str, Any]) -> None:
    _require_exact_keys(
        sample,
        {
            "schema",
            "state",
            "state_sha256",
            "source_analysis",
            "source_analysis_sha256",
            "evidence_class",
            "geometry_sha256",
            "promotion_scope",
            "sample_sha256",
        },
        "diagnostic sample",
    )
    if sample.get("schema") != DIAGNOSTIC_SAMPLE_SCHEMA:
        raise HydraTuningEvidenceError("diagnostic sample schema mismatch")
    _require_seal(sample, "sample_sha256", "diagnostic sample")
    state = sample.get("state")
    source = sample.get("source_analysis")
    if not isinstance(state, Mapping) or not isinstance(source, Mapping):
        raise HydraTuningEvidenceError("diagnostic sample state/source is missing")
    validate_hydra_tuning_state(state)
    if sample.get("state_sha256") != state.get("state_sha256"):
        raise HydraTuningEvidenceError("diagnostic sample state hash mismatch")
    evidence_class = sample.get("evidence_class")
    if evidence_class == "solver_native":
        validate_bound_diagnostic_analysis(source)
        expected_sha = source["bound_diagnostic_sha256"]
        geometry = source["bound_run"]["geometry_sha256"]
        scope = "nonpromoting_101_point_geometry_diagnostic"
    elif evidence_class == "synthetic_only":
        if source.get("schema") != SYNTHETIC_DIAGNOSTIC_SCHEMA:
            raise HydraTuningEvidenceError("synthetic diagnostic schema mismatch")
        _require_seal(source, "synthetic_analysis_sha256", "synthetic diagnostic")
        if not (
            source.get("synthetic_fixture") is True
            and source.get("hfss_solver_export") is False
            and source.get("promotion_eligible") is False
        ):
            raise HydraTuningEvidenceError("synthetic diagnostic provenance is contradictory")
        expected_sha = source["synthetic_analysis_sha256"]
        geometry = state.get("geometry_sha256")
        scope = "synthetic_test_fixture_only"
    else:
        raise HydraTuningEvidenceError("diagnostic sample evidence class is invalid")
    if (
        sample.get("source_analysis_sha256") != expected_sha
        or sample.get("geometry_sha256") != geometry
        or sample.get("geometry_sha256") != state.get("geometry_sha256")
        or sample.get("promotion_scope") != scope
    ):
        raise HydraTuningEvidenceError("diagnostic sample cross-binding mismatch")


def fit_monotonic_inverse(
    points: Sequence[Mapping[str, Any]],
    *,
    target_y: float,
    variable_id: str,
    observable: str,
    policy: HydraTuningPolicy | None = None,
) -> dict[str, Any]:
    """Fit a bracketed piecewise-linear inverse to >=3 monotonic truth points."""

    chosen = policy or HydraTuningPolicy()
    if len(points) < chosen.monotonic_min_points:
        raise HydraTuningDataRequired(
            f"{variable_id}/{observable} requires at least "
            f"{chosen.monotonic_min_points} distinct HFSS points"
        )
    normalized = []
    for index, item in enumerate(points):
        if not isinstance(item, Mapping):
            raise HydraTuningEvidenceError("monotonic point is not an object")
        x = _finite(item.get("x_mm"), f"point[{index}].x_mm")
        y = _finite(item.get("y"), f"point[{index}].y")
        sigma = _finite(item.get("sigma_y"), f"point[{index}].sigma_y")
        if sigma <= 0.0:
            raise HydraTuningEvidenceError("monotonic point uncertainty must be positive")
        source = item.get("source_sample_sha256")
        if not _is_sha256(source):
            raise HydraTuningEvidenceError("monotonic point lacks a bound source hash")
        normalized.append(
            {"x_mm": x, "y": y, "sigma_y": sigma, "source_sample_sha256": source}
        )
    normalized.sort(key=lambda item: item["x_mm"])
    x = np.asarray([item["x_mm"] for item in normalized], dtype=float)
    y = np.asarray([item["y"] for item in normalized], dtype=float)
    sigma = np.asarray([item["sigma_y"] for item in normalized], dtype=float)
    if np.any(np.diff(x) <= 0.0):
        raise HydraTuningEvidenceError("monotonic fit x values must be distinct")
    dy = np.diff(y)
    direction = 1 if np.all(dy > 0.0) else -1 if np.all(dy < 0.0) else 0
    if direction == 0:
        raise HydraTuningDataRequired(
            f"{variable_id}/{observable} samples are not strictly monotonic"
        )
    separation = np.abs(dy) / np.sqrt(sigma[:-1] ** 2 + sigma[1:] ** 2)
    if float(np.min(separation)) < chosen.monotonic_sigma_separation:
        raise HydraTuningDataRequired(
            f"{variable_id}/{observable} monotonic trend is not uncertainty-separated"
        )
    target = _finite(target_y, "target_y")
    low_y, high_y = float(np.min(y)), float(np.max(y))
    if not low_y <= target <= high_y:
        raise HydraTuningDataRequired(
            f"{variable_id}/{observable} target is outside measured HFSS range"
        )
    # Reverse decreasing data so np.searchsorted sees an increasing ordinate.
    yy = y if direction > 0 else y[::-1]
    xx = x if direction > 0 else x[::-1]
    ss = sigma if direction > 0 else sigma[::-1]
    upper = int(np.searchsorted(yy, target, side="right"))
    upper = max(1, min(upper, len(yy) - 1))
    lower = upper - 1
    slope = float((yy[upper] - yy[lower]) / (xx[upper] - xx[lower]))
    if abs(slope) <= 1.0e-15:
        raise HydraTuningDataRequired("monotonic inverse local slope is numerically zero")
    estimated = float(xx[lower] + (target - yy[lower]) / slope)
    sigma_y = float(max(ss[lower], ss[upper]))
    inverse_sigma = abs(sigma_y / slope)
    if inverse_sigma > chosen.maximum_inverse_uncertainty_mm:
        raise HydraTuningDataRequired(
            f"{variable_id}/{observable} inverse uncertainty exceeds the trust limit"
        )
    payload = {
        "schema": MONOTONIC_FIT_SCHEMA,
        "encoding": ENCODING,
        "variable_id": variable_id,
        "observable": observable,
        "points": normalized,
        "point_count": len(normalized),
        "direction": "increasing" if direction > 0 else "decreasing",
        "minimum_adjacent_sigma_separation": float(np.min(separation)),
        "target_y": target,
        "measured_y_range": [low_y, high_y],
        "measured_x_range_mm": [float(np.min(x)), float(np.max(x))],
        "bracket_x_mm": [float(xx[lower]), float(xx[upper])],
        "bracket_y": [float(yy[lower]), float(yy[upper])],
        "local_slope_per_mm": slope,
        "estimated_x_mm": estimated,
        "estimated_x_uncertainty_mm": inverse_sigma,
        "interpolation_only": True,
        "extrapolation_used": False,
        "trained_surrogate_claimed": False,
        "single_point_inverse_rejected": True,
    }
    return _seal(payload, "fit_sha256")


def update_trust_region_radius(
    radius_mm: float,
    *,
    actual_reduction: float,
    predicted_reduction: float,
    step_norm_mm: float,
    policy: HydraTuningPolicy | None = None,
) -> dict[str, Any]:
    chosen = policy or HydraTuningPolicy()
    radius = _finite(radius_mm, "radius_mm")
    actual = _finite(actual_reduction, "actual_reduction")
    predicted = _finite(predicted_reduction, "predicted_reduction")
    step = _finite(step_norm_mm, "step_norm_mm")
    if radius <= 0.0 or step < 0.0:
        raise HydraTuningEvidenceError("trust radius must be positive and step nonnegative")
    rho = actual / predicted if predicted > 0.0 else -math.inf
    accepted = actual > 0.0 and predicted > 0.0 and rho >= chosen.trust_reject_rho
    if not accepted or rho < chosen.trust_shrink_rho:
        updated = max(chosen.minimum_trust_radius_mm, radius * chosen.trust_shrink_ratio)
        action = "shrink"
    elif rho > chosen.trust_expand_rho and step >= 0.8 * radius:
        updated = min(chosen.maximum_trust_radius_mm, radius * chosen.trust_expand_ratio)
        action = "expand"
    else:
        updated = radius
        action = "hold"
    return {
        "accepted": accepted,
        "rho": rho,
        "action": action,
        "previous_radius_mm": radius,
        "updated_radius_mm": updated,
        "actual_reduction": actual,
        "predicted_reduction": predicted,
        "step_norm_mm": step,
    }


def create_tuning_history(
    entries: Sequence[Mapping[str, Any]] = (),
    *,
    trust_radius_mm: float | None = None,
    policy: HydraTuningPolicy | None = None,
) -> dict[str, Any]:
    chosen = policy or HydraTuningPolicy()
    radius = chosen.initial_trust_radius_mm if trust_radius_mm is None else _finite(
        trust_radius_mm, "trust_radius_mm"
    )
    if not chosen.minimum_trust_radius_mm <= radius <= chosen.maximum_trust_radius_mm:
        raise HydraTuningEvidenceError("history trust radius is outside policy bounds")
    retained = [deepcopy(dict(entry)) for entry in entries]
    for index, entry in enumerate(retained):
        if entry.get("schema") != HISTORY_ENTRY_SCHEMA:
            raise HydraTuningEvidenceError("history entry schema mismatch")
        _require_seal(entry, "entry_sha256", f"history entry {index}")
        if entry.get("iteration") != index:
            raise HydraTuningEvidenceError("history iterations are not contiguous")
    return _seal(
        {
            "schema": HISTORY_SCHEMA,
            "encoding": ENCODING,
            "entries": retained,
            "iteration_count": len(retained),
            "trust_radius_mm": radius,
        },
        "history_sha256",
    )


def validate_tuning_history(
    history: Mapping[str, Any], *, policy: HydraTuningPolicy | None = None
) -> None:
    chosen = policy or HydraTuningPolicy()
    if history.get("schema") != HISTORY_SCHEMA:
        raise HydraTuningEvidenceError("tuning history schema mismatch")
    _require_seal(history, "history_sha256", "tuning history")
    rebuilt = create_tuning_history(
        history.get("entries", []),
        trust_radius_mm=_finite(history.get("trust_radius_mm"), "history trust radius"),
        policy=chosen,
    )
    if rebuilt != dict(history):
        raise HydraTuningEvidenceError("tuning history content is noncanonical")


def _diagnostic_residual(sample: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    validate_diagnostic_sample(sample)
    source = sample["source_analysis"]
    if sample["evidence_class"] == "synthetic_only":
        residual = np.asarray(source["residual_vector"], dtype=float)
        objective = float(source["objective"])
        if abs(objective - 0.5 * float(residual @ residual)) > 1.0e-12:
            raise HydraTuningEvidenceError("synthetic diagnostic objective mismatch")
        return residual, objective
    metrics = source.get("metrics")
    if not isinstance(metrics, Mapping):
        raise HydraTuningEvidenceError("bound diagnostic metrics are missing")
    peak = _finite(metrics.get("peak_frequency_hz"), "diagnostic peak frequency")
    center_s21 = _finite(metrics.get("center_s21_db"), "diagnostic center S21")
    return_loss = _finite(metrics.get("worst_return_loss_db"), "diagnostic return loss")
    phase_fit = metrics.get("complex_target_phase_fit")
    if not isinstance(phase_fit, Mapping):
        raise HydraTuningEvidenceError("diagnostic complex target fit is missing")
    complex_error = _finite(phase_fit.get("max_complex_error"), "diagnostic complex error")
    residual = np.asarray(
        [
            (peak - F0_HZ) / (BW_HZ / 2.0),
            max(0.0, -3.0 - center_s21) / 3.0,
            max(0.0, 8.0 - return_loss) / 8.0,
            complex_error / 0.20,
        ],
        dtype=float,
    )
    return residual, 0.5 * float(residual @ residual)


def record_tuning_outcome(
    history: Mapping[str, Any],
    proposal: Mapping[str, Any],
    realized_state: Mapping[str, Any],
    *,
    observed_objective: float,
    policy: HydraTuningPolicy | None = None,
) -> dict[str, Any]:
    chosen = policy or HydraTuningPolicy()
    validate_tuning_history(history, policy=chosen)
    validate_hydra_tuning_state(realized_state)
    if proposal.get("schema") != PROPOSAL_SCHEMA:
        raise HydraTuningEvidenceError("proposal schema mismatch")
    _require_seal(proposal, "proposal_sha256", "tuning proposal")
    if realized_state.get("parent_proposal_sha256") != proposal.get("proposal_sha256"):
        raise HydraTuningEvidenceError("realized state is not bound to this proposal")
    baseline = _finite(proposal.get("baseline_objective"), "proposal baseline objective")
    predicted = _finite(proposal.get("predicted_objective"), "proposal predicted objective")
    observed = _finite(observed_objective, "observed objective")
    step_norm = math.sqrt(
        sum(float(item["delta_mm"]) ** 2 for item in proposal.get("updates", []))
    )
    update = update_trust_region_radius(
        history["trust_radius_mm"],
        actual_reduction=baseline - observed,
        predicted_reduction=baseline - predicted,
        step_norm_mm=step_norm,
        policy=chosen,
    )
    entry = _seal(
        {
            "schema": HISTORY_ENTRY_SCHEMA,
            "encoding": ENCODING,
            "iteration": history["iteration_count"],
            "proposal_sha256": proposal["proposal_sha256"],
            "realized_state_sha256": realized_state["state_sha256"],
            "stage": proposal["stage"],
            "baseline_objective": baseline,
            "predicted_objective": predicted,
            "observed_objective": observed,
            "actual_reduction": update["actual_reduction"],
            "predicted_reduction": update["predicted_reduction"],
            "rho": update["rho"],
            "accepted": update["accepted"],
            "trust_action": update["action"],
            "previous_trust_radius_mm": update["previous_radius_mm"],
            "updated_trust_radius_mm": update["updated_radius_mm"],
            "step_norm_mm": step_norm,
        },
        "entry_sha256",
    )
    return create_tuning_history(
        [*history["entries"], entry],
        trust_radius_mm=update["updated_radius_mm"],
        policy=chosen,
    )


def _current_sample(
    samples: Sequence[Mapping[str, Any]], state_sha256: str, label: str
) -> Mapping[str, Any] | None:
    matches = [sample for sample in samples if sample.get("state_sha256") == state_sha256]
    if len(matches) > 1:
        hashes = {sample.get("sample_sha256") for sample in matches}
        if len(hashes) > 1:
            raise HydraTuningEvidenceError(f"multiple conflicting current {label} samples")
    return matches[0] if matches else None


def _case_metrics(sample: Mapping[str, Any], coupon_id: str) -> Mapping[str, Any]:
    return sample["source_analysis"]["case_analyses"][coupon_id]["metrics"]


def _observable_uncertainty(coupon_id: str, metrics: Mapping[str, Any]) -> float:
    residual = max(1.0e-6, abs(float(metrics.get("fit_complex_residual", 0.001))))
    family = EXPECTED_COUPON_FAMILIES[coupon_id]
    if family == "external_q_end_to_end":
        return max(0.005 * abs(float(metrics["measured_qe"])), residual * abs(float(metrics["measured_qe"])))
    if family == "resonator_pair_signed_k":
        return max(5.0e-5, residual * abs(float(metrics["measured_signed_physical_k"])))
    if family == "isolated_cavity":
        return max(5.0e4, residual * abs(float(metrics["measured_frequency_hz"])))
    return max(0.005, residual)


def _ofat_points(
    samples: Sequence[Mapping[str, Any]],
    current_state: Mapping[str, Any],
    *,
    variable_id: str,
    coupon_id: str,
    metric: str,
    absolute_value: bool = False,
) -> list[dict[str, Any]]:
    current_values = current_state["values_mm"]
    points: list[dict[str, Any]] = []
    for sample in samples:
        values = sample["state"]["values_mm"]
        if any(
            float(values[key]) != float(current_values[key])
            for key in current_values
            if key != variable_id
        ):
            continue
        metrics = _case_metrics(sample, coupon_id)
        value = _finite(metrics.get(metric), f"{coupon_id}.{metric}")
        points.append(
            {
                "x_mm": float(values[variable_id]),
                "y": abs(value) if absolute_value else value,
                "sigma_y": _observable_uncertainty(coupon_id, metrics),
                "source_sample_sha256": sample["sample_sha256"],
            }
        )
    # A repeated state is not an independent x point.  Identical replicated
    # samples are collapsed; contradictory duplicates are refused.
    by_x: dict[float, dict[str, Any]] = {}
    for point in points:
        x = point["x_mm"]
        if x in by_x:
            earlier = by_x[x]
            if abs(float(earlier["y"]) - float(point["y"])) > max(
                float(earlier["sigma_y"]), float(point["sigma_y"])
            ):
                raise HydraTuningEvidenceError(
                    f"replicate disagreement for {variable_id}/{coupon_id}"
                )
            # Deterministically retain the lexicographically earlier binding.
            if point["source_sample_sha256"] < earlier["source_sample_sha256"]:
                by_x[x] = point
        else:
            by_x[x] = point
    return [by_x[key] for key in sorted(by_x)]


def _te101_frequency_hz(length_mm: float, broad_mm: float = 22.86) -> float:
    length = _finite(length_mm, "cavity length") * 1.0e-3
    broad = _finite(broad_mm, "cavity broad dimension") * 1.0e-3
    return 0.5 * C_M_PER_S * math.sqrt(1.0 / broad**2 + 1.0 / length**2)


def _cavity_inverse_length(
    current_length_mm: float, measured_hz: float, target_hz: float
) -> dict[str, float]:
    analytic_current = _te101_frequency_hz(current_length_mm)
    offset = measured_hz - analytic_current
    desired_analytic = target_hz - offset
    cutoff = 0.5 * C_M_PER_S / (22.86e-3)
    if desired_analytic <= cutoff:
        raise HydraTuningDataRequired("cavity correction is outside the TE101 analytic domain")
    inverse_square = (2.0 * desired_analytic / C_M_PER_S) ** 2 - (1.0 / 22.86e-3) ** 2
    if inverse_square <= 0.0:
        raise HydraTuningDataRequired("cavity inverse produced a nonphysical length")
    estimated = 1.0e3 / math.sqrt(inverse_square)
    return {
        "analytic_current_frequency_hz": analytic_current,
        "solver_loading_offset_hz": offset,
        "target_frequency_hz": target_hz,
        "estimated_length_mm": estimated,
    }


def _bounded_updates(
    current_state: Mapping[str, Any],
    raw_targets: Mapping[str, float],
    *,
    per_variable_step_mm: float,
    trust_radius_mm: float,
    catalog: Mapping[str, Any],
    policy: HydraTuningPolicy,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    records = _catalog_records(catalog)
    current = {key: float(value) for key, value in current_state["values_mm"].items()}
    deltas: dict[str, float] = {}
    for identifier in sorted(raw_targets):
        if identifier not in records:
            raise HydraTuningEvidenceError(f"unknown Hydra v2 decision variable {identifier}")
        target = _finite(raw_targets[identifier], f"target {identifier}")
        record = records[identifier]
        clipped = min(float(record["maximum_mm"]), max(float(record["minimum_mm"]), target))
        delta = max(-per_variable_step_mm, min(per_variable_step_mm, clipped - current[identifier]))
        deltas[identifier] = delta
    norm = math.sqrt(sum(value * value for value in deltas.values()))
    if norm > trust_radius_mm > 0.0:
        scale = trust_radius_mm / norm
        deltas = {key: value * scale for key, value in deltas.items()}
    proposed = dict(current)
    updates: list[dict[str, Any]] = []
    for identifier in sorted(deltas):
        delta = _quantized_delta(deltas[identifier], policy.manufacturing_resolution_mm)
        record = records[identifier]
        value = min(
            float(record["maximum_mm"]),
            max(float(record["minimum_mm"]), current[identifier] + delta),
        )
        delta = value - current[identifier]
        if abs(delta) < 0.5 * policy.manufacturing_resolution_mm:
            continue
        proposed[identifier] = value
        updates.append(
            {
                "variable_id": identifier,
                "current_mm": current[identifier],
                "raw_target_mm": float(raw_targets[identifier]),
                "proposed_mm": value,
                "delta_mm": delta,
                "minimum_mm": float(record["minimum_mm"]),
                "maximum_mm": float(record["maximum_mm"]),
                "backend_name": record["backend_name"],
                "physical_ids": list(record["physical_ids"]),
                "rebuild_required": bool(record["rebuild_required"]),
            }
        )
    audit = _hard_geometry_audit(proposed, catalog)
    if not audit["passed"]:
        raise HydraTuningEvidenceError("bounded update projection violates hard geometry constraints")
    return updates, proposed


def _coupon_status(sample: Mapping[str, Any]) -> dict[str, Any]:
    analysis = sample["source_analysis"]
    cases = analysis["case_analyses"]
    groups = {
        "cavity": [key for key, family in EXPECTED_COUPON_FAMILIES.items() if family == "isolated_cavity"],
        "aperture": [key for key, family in EXPECTED_COUPON_FAMILIES.items() if family in {"resonator_pair_signed_k", "external_q_end_to_end"}],
        "branch": ["coupon_branch_input", "coupon_branch_output"],
    }
    status = {
        name: all(cases[key].get("numeric_gates_passed") is True for key in keys)
        for name, keys in groups.items()
    }
    status["gauge"] = analysis["gauge_compatibility"].get("passed") is True
    status["all_solver_native"] = sample["evidence_class"] == "solver_native"
    status["coupon_stage_ready"] = bool(
        status["cavity"] and status["aperture"] and status["branch"] and status["gauge"]
    )
    return status


def _branch_corrected_metrics(
    sample: Mapping[str, Any], side: str
) -> dict[str, dict[str, float]]:
    analysis = sample["source_analysis"]
    gauge_record = analysis["gauge_compatibility"]
    gauge = gauge_record.get("diagonal_resonator_gauge")
    if not isinstance(gauge, Mapping) or set(gauge) != set(MODE_NAMES):
        raise HydraTuningDataRequired("branch correction requires a complete diagonal gauge")
    coupon_id = f"coupon_branch_{side}"
    raw = _case_metrics(sample, coupon_id)["complex_branch_map"]
    # Terminal target signs and amplitude ratios come from the exact circuit
    # values already copied into the external-Q case analyses.
    values: dict[str, complex] = {}
    target_weights: dict[str, float] = {}
    for path in PATHS:
        mode = f"{path}x" if side == "input" else f"{path}y"
        qe_id = f"coupon_qe_{'source' if side == 'input' else 'load'}_{path.lower()}"
        edge = _case_metrics(sample, qe_id).get("circuit_edge")
        target_qe = _finite(_case_metrics(sample, qe_id).get("target_qe"), f"{qe_id}.target_qe")
        # |M_terminal| = 1/sqrt(FBW*Qe); normalization removes the common scale.
        target_weights[path] = 1.0 / math.sqrt((BW_HZ / F0_HZ) * target_qe)
        pair = raw[path]
        value = complex(float(pair[0]), float(pair[1]))
        # The exact edge sign is recoverable from the normalized matrix sign.
        # Case metrics do not retain it, but the diagonal gauge compatibility
        # already resolved signs.  Its residuals are therefore the authority
        # for phase; use corrected complex values only for signed residuals.
        sign = 1
        if isinstance(edge, list) and len(edge) == 2:
            # Source terminal edges are negative in the canonical matrix; load
            # edges are positive.  Preserve this explicit Hydra-v2 contract.
            sign = -1 if side == "input" else 1
        values[path] = value / (sign * int(gauge[mode]))
    magnitude_norm = math.sqrt(sum(abs(value) ** 2 for value in values.values()))
    target_norm = math.sqrt(sum(value * value for value in target_weights.values()))
    if magnitude_norm <= 1.0e-12 or target_norm <= 1.0e-12:
        raise HydraTuningDataRequired("branch map has a zero normalization")
    phases = np.asarray([math.atan2(values[path].imag, values[path].real) for path in PATHS])
    common = math.atan2(float(np.sum(np.sin(phases))), float(np.sum(np.cos(phases))))
    result: dict[str, dict[str, float]] = {}
    for path in PATHS:
        phase = math.atan2(values[path].imag, values[path].real)
        residual = math.degrees(math.atan2(math.sin(phase - common), math.cos(phase - common)))
        result[path] = {
            "normalized_amplitude": abs(values[path]) / magnitude_norm,
            "target_normalized_amplitude": target_weights[path] / target_norm,
            "signed_phase_residual_deg": residual,
            "target_phase_residual_deg": 0.0,
        }
    return result


def _branch_ofat_points(
    samples: Sequence[Mapping[str, Any]],
    current_state: Mapping[str, Any],
    *,
    side: str,
    path: str,
    variable_id: str,
    observable: str,
) -> list[dict[str, Any]]:
    current = current_state["values_mm"]
    points = []
    for sample in samples:
        values = sample["state"]["values_mm"]
        if any(float(values[key]) != float(current[key]) for key in current if key != variable_id):
            continue
        metrics = _branch_corrected_metrics(sample, side)[path]
        points.append(
            {
                "x_mm": float(values[variable_id]),
                "y": float(metrics[observable]),
                "sigma_y": (
                    0.005 if observable == "normalized_amplitude" else 0.25
                ),
                "source_sample_sha256": sample["sample_sha256"],
            }
        )
    unique: dict[float, dict[str, Any]] = {}
    for point in points:
        unique.setdefault(point["x_mm"], point)
    return [unique[key] for key in sorted(unique)]


def _geometry_defect_reasons(
    coupon_sample: Mapping[str, Any] | None,
    diagnostic_sample: Mapping[str, Any] | None,
) -> list[str]:
    reasons: list[str] = []
    if coupon_sample is not None:
        analysis = coupon_sample["source_analysis"]
        gauge = analysis["gauge_compatibility"]
        if gauge.get("pair_cycle_contradictions"):
            reasons.append("coupling_cycle_parity_contradiction")
        for coupon_id, result in analysis["case_analyses"].items():
            metrics = result["metrics"]
            if int(metrics.get("unmodeled_in_band_pole_count", 0)) > 0:
                reasons.append(f"unmodeled_in_band_pole:{coupon_id}")
            sidecar = metrics.get("sidecar_loaded_pole_audit")
            if isinstance(sidecar, Mapping) and int(sidecar.get("unmodeled_in_band_pole_count", 0)) > 0:
                reasons.append("sidecar_unmodeled_loaded_pole")
    if diagnostic_sample is not None and diagnostic_sample["evidence_class"] == "solver_native":
        source = diagnostic_sample["source_analysis"]
        failed = {
            item.get("name")
            for item in source.get("gates", [])
            if isinstance(item, Mapping) and item.get("passed") is not True
        }
        for gate in ("diagnostic_reciprocity", "diagnostic_passivity"):
            if gate in failed:
                reasons.append(gate)
        metrics = source["metrics"]
        if float(metrics["peak_s21_db"]) < -20.0 or float(metrics["center_s21_db"]) < -20.0:
            reasons.append("assembled_transmission_below_minus_20_db")
        if abs(float(metrics["peak_frequency_hz"]) - F0_HZ) > 1.5 * BW_HZ:
            reasons.append("assembled_peak_far_outside_design_band")
    return sorted(set(reasons))


def _diagnostic_local_model(
    samples: Sequence[Mapping[str, Any]],
    current_state: Mapping[str, Any],
    *,
    active_variables: Sequence[str],
    policy: HydraTuningPolicy,
) -> dict[str, Any]:
    current_sample = _current_sample(samples, current_state["state_sha256"], "diagnostic")
    if current_sample is None:
        raise HydraTuningDataRequired("assembled trust model needs a current diagnostic sample")
    r0, objective0 = _diagnostic_residual(current_sample)
    current_values = current_state["values_mm"]
    columns: list[np.ndarray] = []
    used_variables: list[str] = []
    calibrations: list[dict[str, Any]] = []
    span_by_variable: dict[str, float] = {}
    for variable in active_variables:
        points: list[tuple[float, np.ndarray, str]] = []
        for sample in samples:
            values = sample["state"]["values_mm"]
            if any(
                float(values[key]) != float(current_values[key])
                for key in current_values
                if key != variable
            ):
                continue
            residual, _ = _diagnostic_residual(sample)
            points.append((float(values[variable]), residual, str(sample["sample_sha256"])))
        unique = {point[0]: point for point in points}
        ordered = [unique[key] for key in sorted(unique)]
        xs = np.asarray([item[0] for item in ordered], dtype=float)
        if len(ordered) < 3 or not (float(np.min(xs)) < float(current_values[variable]) < float(np.max(xs))):
            continue
        matrix = np.column_stack([np.ones(len(xs)), xs - float(current_values[variable])])
        responses = np.stack([item[1] for item in ordered], axis=0)
        coefficients, _, _, _ = np.linalg.lstsq(matrix, responses, rcond=None)
        fitted = matrix @ coefficients
        scale = max(float(np.linalg.norm(responses - np.mean(responses, axis=0))), 1.0e-12)
        relative_residual = float(np.linalg.norm(fitted - responses) / scale)
        if relative_residual > policy.maximum_local_model_relative_residual:
            continue
        slope = coefficients[1, :]
        if float(np.linalg.norm(slope)) <= 1.0e-9:
            continue
        columns.append(slope)
        used_variables.append(variable)
        span_by_variable[variable] = min(
            float(current_values[variable]) - float(np.min(xs)),
            float(np.max(xs)) - float(current_values[variable]),
        )
        calibrations.append(
            {
                "variable_id": variable,
                "point_count": len(ordered),
                "x_range_mm": [float(np.min(xs)), float(np.max(xs))],
                "brackets_current_state": True,
                "relative_linear_fit_residual": relative_residual,
                "residual_sensitivity_per_mm": [float(value) for value in slope],
                "source_sample_sha256": [item[2] for item in ordered],
                "local_linear_model_only": True,
                "trained_surrogate_claimed": False,
            }
        )
    if not columns:
        raise HydraTuningDataRequired(
            "assembled trust model needs bracketed three-point OFAT diagnostics"
        )
    jacobian = np.column_stack(columns)
    regularization = 1.0e-6 * max(float(np.linalg.norm(jacobian, ord=2)) ** 2, 1.0)
    step = -np.linalg.solve(
        jacobian.T @ jacobian + regularization * np.eye(len(used_variables)),
        jacobian.T @ r0,
    )
    for index, variable in enumerate(used_variables):
        step[index] = max(-span_by_variable[variable], min(span_by_variable[variable], step[index]))
    return {
        "variables": used_variables,
        "step_mm": step,
        "baseline_residual": r0,
        "baseline_objective": objective0,
        "predicted_residual": r0 + jacobian @ step,
        "calibrations": calibrations,
    }


def _experiment_requests(
    current_state: Mapping[str, Any],
    variables: Sequence[str],
    *,
    half_span_mm: float,
    catalog: Mapping[str, Any],
    evidence_kind: str,
) -> list[dict[str, Any]]:
    records = _catalog_records(catalog)
    current = current_state["values_mm"]
    requests = []
    for variable in sorted(variables):
        record = records[variable]
        values = sorted(
            {
                max(float(record["minimum_mm"]), float(current[variable]) - half_span_mm),
                float(current[variable]),
                min(float(record["maximum_mm"]), float(current[variable]) + half_span_mm),
            }
        )
        requests.append(
            {
                "variable_id": variable,
                "required_distinct_points": 3,
                "requested_values_mm": values,
                "all_other_variables_fixed_to_state_sha256": current_state["state_sha256"],
                "required_evidence": evidence_kind,
                "monotonicity_must_be_observed_not_assumed": True,
            }
        )
    return requests


def _proposal(
    *,
    current_state: Mapping[str, Any],
    catalog: Mapping[str, Any],
    history: Mapping[str, Any],
    policy: HydraTuningPolicy,
    stage: str,
    classification: str,
    next_action: str,
    updates: Sequence[Mapping[str, Any]],
    proposed_values: Mapping[str, float],
    evidence_hashes: Sequence[str],
    evidence_classes: Sequence[str],
    models: Sequence[Mapping[str, Any]] = (),
    blockers: Sequence[str] = (),
    requested_experiments: Sequence[Mapping[str, Any]] = (),
    baseline_objective: float = 0.0,
    predicted_objective: float = 0.0,
    plot_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    audit = _hard_geometry_audit(proposed_values, catalog)
    if not audit["passed"]:
        raise HydraTuningEvidenceError("proposal violates hard geometry constraints")
    update_records = [deepcopy(dict(item)) for item in updates]
    candidate_state = create_hydra_tuning_state(
        values_mm=proposed_values,
        realization="proposed_unrealized",
        parent_proposal_sha256=None,
        catalog=catalog,
    )
    # Candidate state cannot include the proposal hash without a circular hash.
    # The proposal binds the candidate state; after rebuilding, the realized
    # state binds back through ``parent_proposal_sha256``.
    payload = {
        "schema": PROPOSAL_SCHEMA,
        "encoding": ENCODING,
        "engine": "bounded_physics_and_local_hfss_truth_v1",
        "stage": stage,
        "classification": classification,
        "next_action": next_action,
        "current_state_sha256": current_state["state_sha256"],
        "catalog_sha256": catalog["catalog_sha256"],
        "history_sha256": history["history_sha256"],
        "policy": policy.to_payload(),
        "evidence_sha256": sorted(set(evidence_hashes)),
        "evidence_classes": sorted(set(evidence_classes)),
        "synthetic_evidence_used": "synthetic_only" in evidence_classes,
        "models": [deepcopy(dict(item)) for item in models],
        "updates": update_records,
        "candidate_state": candidate_state,
        "hard_geometry_audit": {
            "passed": audit["passed"],
            "checks": audit["checks"],
            "audit_sha256": audit["audit_sha256"],
        },
        "requested_experiments": [deepcopy(dict(item)) for item in requested_experiments],
        "blockers": list(dict.fromkeys(str(item) for item in blockers)),
        "baseline_objective": float(baseline_objective),
        "predicted_objective": float(predicted_objective),
        "plot_data": deepcopy(dict(plot_data or {})),
        "proposal_is_verified_design": False,
        "promotion_eligible": False,
        "hfss_final_verification_required": True,
        "final_verification_contract": {
            "nominal_production_discrete_run_required": True,
            "independent_fine_mesh_production_discrete_run_required": True,
            "bound_filesystem_verifier_required": True,
            "diagnostic_interpolating_run_is_not_final_verification": True,
            "finite_conductivity_and_hardware_measurement_are_separate": True,
        },
        "stop_criteria": {
            "geometry_updates_stop_when_coupon_targets_and_branch_gauge_pass": True,
            "diagnostic_iteration_stops_when_all_nonpromoting_diagnostic_checks_pass": True,
            "minimum_trust_radius_mm": policy.minimum_trust_radius_mm,
            "a_successful_stop_only_admits_production_verification": True,
        },
    }
    sealed = _seal(payload, "proposal_sha256")
    # This non-hashed convenience template shows exactly how the realized
    # state must bind back after a geometry generator supplies its real hash.
    sealed["realization_binding_template"] = {
        "parent_proposal_sha256": sealed["proposal_sha256"],
        "candidate_state_sha256": candidate_state["state_sha256"],
        "geometry_sha256": "required_from_rebuilt_geometry",
    }
    # Re-seal after adding the template.
    sealed.pop("proposal_sha256")
    return _seal(sealed, "proposal_sha256")


def propose_hydra_r3d_v2_tuning(
    current_state: Mapping[str, Any],
    *,
    coupon_samples: Sequence[Mapping[str, Any]] = (),
    diagnostic_samples: Sequence[Mapping[str, Any]] = (),
    history: Mapping[str, Any] | None = None,
    policy: HydraTuningPolicy | None = None,
) -> dict[str, Any]:
    """Return the next deterministic, bounded Hydra-v2 action.

    The function never silently falls back to a guessed aperture model.  When
    truth data are insufficient it returns concrete three-point experiment
    requests and no geometry change.
    """

    chosen_policy = policy or HydraTuningPolicy()
    catalog = build_hydra_tuning_variable_catalog()
    current_values = validate_hydra_tuning_state(current_state, catalog=catalog)
    chosen_history = create_tuning_history(policy=chosen_policy) if history is None else deepcopy(dict(history))
    validate_tuning_history(chosen_history, policy=chosen_policy)
    retained_coupon = [deepcopy(dict(sample)) for sample in coupon_samples]
    retained_diagnostic = [deepcopy(dict(sample)) for sample in diagnostic_samples]
    for sample in retained_coupon:
        validate_coupon_campaign_sample(sample)
    for sample in retained_diagnostic:
        validate_diagnostic_sample(sample)
    current_coupon = _current_sample(retained_coupon, current_state["state_sha256"], "coupon")
    current_diagnostic = _current_sample(retained_diagnostic, current_state["state_sha256"], "diagnostic")
    evidence_hashes = [sample["sample_sha256"] for sample in [*retained_coupon, *retained_diagnostic]]
    evidence_classes = [sample["evidence_class"] for sample in [*retained_coupon, *retained_diagnostic]]

    defects = _geometry_defect_reasons(current_coupon, current_diagnostic)
    if defects:
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="geometry_family_audit",
            classification="geometry_defect",
            next_action=(
                "Stop dimensional optimization; inspect native union/contact/port readbacks, "
                "coupling-cycle parity, and the loaded sidecar pole inventory."
            ),
            updates=[],
            proposed_values=current_values,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            blockers=defects,
            plot_data={"defect_reasons": defects},
        )

    if current_coupon is None:
        classification = (
            "calibration_or_coupling_update"
            if current_diagnostic is not None
            else "hfss_truth_data_required"
        )
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="coupon_truth_acquisition",
            classification=classification,
            next_action="Run the hash-bound twenty-coupon campaign for this exact geometry state.",
            updates=[],
            proposed_values=current_values,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            blockers=["current_geometry_has_no_bound_coupon_campaign_analysis"],
            requested_experiments=[
                {
                    "required_evidence": "complete_hash_bound_twenty_coupon_campaign",
                    "state_sha256": current_state["state_sha256"],
                    "synthetic_evidence_not_promotable": True,
                }
            ],
        )

    status = _coupon_status(current_coupon)
    cases = current_coupon["source_analysis"]["case_analyses"]

    # Stage 1: analytic TE101 length correction with one solver-native offset
    # per cavity.  No aperture law is inferred here.
    if not status["cavity"]:
        raw: dict[str, float] = {}
        models = []
        residual_bars = []
        for mode in MODE_NAMES:
            coupon_id = f"coupon_cavity_{mode.lower()}"
            metrics = cases[coupon_id]["metrics"]
            measured = _finite(metrics["measured_frequency_hz"], f"{coupon_id}.measured")
            target = _finite(metrics["target_frequency_hz"], f"{coupon_id}.target")
            residual_bars.append(
                {
                    "label": mode,
                    "observed_hz": measured,
                    "target_hz": target,
                    "error_hz": measured - target,
                }
            )
            if abs(measured - target) <= float(metrics.get("frequency_abs_error_hz_max", 5.0e6)):
                continue
            variable = f"CavityLength{mode}"
            inverse = _cavity_inverse_length(current_values[variable], measured, target)
            raw[variable] = inverse["estimated_length_mm"]
            models.append(
                {
                    "kind": "te101_loaded_offset_inverse",
                    "variable_id": variable,
                    "source_sample_sha256": current_coupon["sample_sha256"],
                    **inverse,
                    "single_point_scope": "analytic_frequency_law_with_solver_offset_only",
                    "not_used_for_aperture_qe_or_k": True,
                }
            )
        updates, proposed = _bounded_updates(
            current_state,
            raw,
            per_variable_step_mm=chosen_policy.cavity_max_step_mm,
            trust_radius_mm=max(chosen_history["trust_radius_mm"], chosen_policy.cavity_max_step_mm),
            catalog=catalog,
            policy=chosen_policy,
        )
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="cavity_frequency",
            classification="calibration_or_coupling_update",
            next_action=(
                "Rebuild shifted cavity/downstream positions, then rerun all six isolated-cavity coupons."
            ),
            updates=updates,
            proposed_values=proposed,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            models=models,
            blockers=[] if updates else ["frequency_error_below_actionable_manufacturing_step"],
            plot_data={"cavity_frequency_residuals": residual_bars},
        )

    # Stage 2: every aperture inverse is a measured, bracketed, monotonic fit.
    if not status["aperture"]:
        raw: dict[str, float] = {}
        models = []
        requests = []
        residual_bars = []
        for coupon_id, variable in {**QE_VARIABLES, **K_VARIABLES}.items():
            result = cases[coupon_id]
            if result.get("numeric_gates_passed") is True:
                continue
            metrics = result["metrics"]
            if coupon_id in QE_VARIABLES:
                metric = "measured_qe"
                target = float(metrics["target_qe"])
                absolute = False
                observable = "external_q"
            else:
                measured_signed = float(metrics["measured_signed_physical_k"])
                target_signed = float(metrics["target_signed_physical_k"])
                if measured_signed * target_signed <= 0.0:
                    return _proposal(
                        current_state=current_state,
                        catalog=catalog,
                        history=chosen_history,
                        policy=chosen_policy,
                        stage="coupling_sign_audit",
                        classification="geometry_defect",
                        next_action="Reject this aperture/sign realization; do not tune a sign error with width.",
                        updates=[],
                        proposed_values=current_values,
                        evidence_hashes=evidence_hashes,
                        evidence_classes=evidence_classes,
                        blockers=[f"signed_coupling_parity_mismatch:{coupon_id}"],
                    )
                metric = "measured_signed_physical_k"
                target = abs(target_signed)
                absolute = True
                observable = "absolute_signed_k"
            observed = abs(float(metrics[metric])) if absolute else float(metrics[metric])
            residual_bars.append(
                {
                    "label": coupon_id,
                    "observed": observed,
                    "target": target,
                    "relative_error": (observed - target) / max(abs(target), 1.0e-15),
                }
            )
            points = _ofat_points(
                retained_coupon,
                current_state,
                variable_id=variable,
                coupon_id=coupon_id,
                metric=metric,
                absolute_value=absolute,
            )
            try:
                fit = fit_monotonic_inverse(
                    points,
                    target_y=target,
                    variable_id=variable,
                    observable=observable,
                    policy=chosen_policy,
                )
            except HydraTuningDataRequired as exc:
                requests.extend(
                    _experiment_requests(
                        current_state,
                        [variable],
                        half_span_mm=chosen_policy.aperture_max_step_mm,
                        catalog=catalog,
                        evidence_kind=f"solver_native_coupon_analysis:{coupon_id}",
                    )
                )
                models.append(
                    {
                        "kind": "monotonic_inverse_unavailable",
                        "variable_id": variable,
                        "observable": observable,
                        "reason": str(exc),
                        "observed_point_count": len(points),
                        "single_point_inverse_used": False,
                    }
                )
                continue
            raw[variable] = float(fit["estimated_x_mm"])
            models.append(fit)
        if requests:
            return _proposal(
                current_state=current_state,
                catalog=catalog,
                history=chosen_history,
                policy=chosen_policy,
                stage="aperture_qe_k_calibration",
                classification="calibration_or_coupling_update",
                next_action="Run the requested OFAT coupon points; do not invent a one-point aperture inverse.",
                updates=[],
                proposed_values=current_values,
                evidence_hashes=evidence_hashes,
                evidence_classes=evidence_classes,
                models=models,
                blockers=["bracketed_monotonic_multi_point_hfss_fit_required"],
                requested_experiments=requests,
                plot_data={"coupling_qe_residuals": residual_bars},
            )
        updates, proposed = _bounded_updates(
            current_state,
            raw,
            per_variable_step_mm=chosen_policy.aperture_max_step_mm,
            trust_radius_mm=chosen_history["trust_radius_mm"],
            catalog=catalog,
            policy=chosen_policy,
        )
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="aperture_qe_k_calibration",
            classification="calibration_or_coupling_update",
            next_action="Apply bounded aperture changes and rerun affected plus cross-check coupons.",
            updates=updates,
            proposed_values=proposed,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            models=models,
            plot_data={
                "coupling_qe_residuals": residual_bars,
                "calibration_curves": [model for model in models if model.get("schema") == MONOTONIC_FIT_SCHEMA],
            },
        )

    # Stage 3: correct branch amplitude ratios and relative phase.  A common
    # phase is a port-reference gauge and is intentionally not optimized.
    if not (status["branch"] and status["gauge"]):
        raw: dict[str, float] = {}
        models = []
        requests = []
        branch_plot = []
        for side in ("input", "output"):
            current_metrics = _branch_corrected_metrics(current_coupon, side)
            for path in PATHS:
                variable = BRANCH_VARIABLES[side][path]
                record = current_metrics[path]
                branch_plot.append({"side": side, "path": path, **record})
                amplitude_points = _branch_ofat_points(
                    retained_coupon,
                    current_state,
                    side=side,
                    path=path,
                    variable_id=variable,
                    observable="normalized_amplitude",
                )
                phase_points = _branch_ofat_points(
                    retained_coupon,
                    current_state,
                    side=side,
                    path=path,
                    variable_id=variable,
                    observable="signed_phase_residual_deg",
                )
                try:
                    amplitude_fit = fit_monotonic_inverse(
                        amplitude_points,
                        target_y=record["target_normalized_amplitude"],
                        variable_id=variable,
                        observable=f"{side}_{path}_normalized_amplitude",
                        policy=chosen_policy,
                    )
                    phase_fit = fit_monotonic_inverse(
                        phase_points,
                        target_y=0.0,
                        variable_id=variable,
                        observable=f"{side}_{path}_relative_phase_deg",
                        policy=chosen_policy,
                    )
                except HydraTuningDataRequired as exc:
                    requests.extend(
                        _experiment_requests(
                            current_state,
                            [variable],
                            half_span_mm=chosen_policy.branch_max_step_mm,
                            catalog=catalog,
                            evidence_kind=f"solver_native_complex_branch_map:{side}",
                        )
                    )
                    models.append(
                        {
                            "kind": "branch_inverse_unavailable",
                            "variable_id": variable,
                            "reason": str(exc),
                            "single_point_inverse_used": False,
                        }
                    )
                    continue
                # One existing iris dimension must compromise between measured
                # phase and amplitude inverses.  Inverse-uncertainty weighting
                # is deterministic and stays inside both observed brackets.
                wa = 1.0 / max(float(amplitude_fit["estimated_x_uncertainty_mm"]) ** 2, 1.0e-12)
                wp = 1.0 / max(float(phase_fit["estimated_x_uncertainty_mm"]) ** 2, 1.0e-12)
                estimate = (
                    wa * float(amplitude_fit["estimated_x_mm"])
                    + wp * float(phase_fit["estimated_x_mm"])
                ) / (wa + wp)
                lower = max(
                    min(amplitude_fit["bracket_x_mm"]),
                    min(phase_fit["bracket_x_mm"]),
                )
                upper = min(
                    max(amplitude_fit["bracket_x_mm"]),
                    max(phase_fit["bracket_x_mm"]),
                )
                if lower > upper:
                    return _proposal(
                        current_state=current_state,
                        catalog=catalog,
                        history=chosen_history,
                        policy=chosen_policy,
                        stage="junction_branch_map",
                        classification="geometry_defect",
                        next_action="Add a reviewed independent phase-trim degree of freedom; one iris cannot meet both branch targets.",
                        updates=[],
                        proposed_values=current_values,
                        evidence_hashes=evidence_hashes,
                        evidence_classes=evidence_classes,
                        blockers=[f"branch_amplitude_phase_brackets_do_not_intersect:{side}:{path}"],
                        models=[*models, amplitude_fit, phase_fit],
                        plot_data={"branch_residuals": branch_plot},
                    )
                raw[variable] = min(upper, max(lower, estimate))
                models.extend([amplitude_fit, phase_fit])
        if requests:
            return _proposal(
                current_state=current_state,
                catalog=catalog,
                history=chosen_history,
                policy=chosen_policy,
                stage="junction_branch_map",
                classification="calibration_or_coupling_update",
                next_action="Run requested three-point complex branch-map sweeps with all other dimensions fixed.",
                updates=[],
                proposed_values=current_values,
                evidence_hashes=evidence_hashes,
                evidence_classes=evidence_classes,
                models=models,
                blockers=["branch_phase_amplitude_monotonic_truth_required"],
                requested_experiments=requests,
                plot_data={"branch_residuals": branch_plot},
            )
        updates, proposed = _bounded_updates(
            current_state,
            raw,
            per_variable_step_mm=chosen_policy.branch_max_step_mm,
            trust_radius_mm=chosen_history["trust_radius_mm"],
            catalog=catalog,
            policy=chosen_policy,
        )
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="junction_branch_map",
            classification="calibration_or_coupling_update",
            next_action="Apply branch-map update and rerun both four-port branch coupons plus the six signed-k coupons.",
            updates=updates,
            proposed_values=proposed,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            models=models,
            plot_data={"branch_residuals": branch_plot, "calibration_curves": models},
        )

    # Stage 4: the coupon model is admitted.  A bound coarse diagnostic can
    # either admit a production run or support a local trust-region iteration;
    # it can never itself promote the filter.
    if current_diagnostic is None:
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="assembled_diagnostic",
            classification="calibration_or_coupling_update",
            next_action="Run one bound 101-point Interpolating full-assembly diagnostic for this exact state.",
            updates=[],
            proposed_values=current_values,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            blockers=["bound_assembled_diagnostic_required"],
            requested_experiments=[
                {
                    "required_evidence": "bound_101_point_interpolating_diagnostic",
                    "state_sha256": current_state["state_sha256"],
                    "promotion_eligible": False,
                }
            ],
        )

    residual, objective = _diagnostic_residual(current_diagnostic)
    diagnostic_passed = (
        current_diagnostic["evidence_class"] == "solver_native"
        and current_diagnostic["source_analysis"].get("diagnostic_checks_passed") is True
    )
    if diagnostic_passed and status["all_solver_native"]:
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="production_verification_admission",
            classification="production_run_candidate",
            next_action=(
                "Freeze this geometry and run nominal plus independent fine-mesh production-Discrete HFSS verification."
            ),
            updates=[],
            proposed_values=current_values,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            baseline_objective=objective,
            predicted_objective=objective,
            plot_data={"diagnostic_residual_vector": [float(value) for value in residual]},
        )
    if diagnostic_passed and not status["all_solver_native"]:
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="solver_native_coupon_confirmation",
            classification="calibration_or_coupling_update",
            next_action="Replace synthetic coupon fixtures with solver-native, hash-bound coupon evidence.",
            updates=[],
            proposed_values=current_values,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            blockers=["synthetic_coupon_evidence_cannot_admit_production_run"],
            baseline_objective=objective,
            predicted_objective=objective,
        )

    try:
        model = _diagnostic_local_model(
            retained_diagnostic,
            current_state,
            active_variables=FULL_ASSEMBLY_VARIABLES,
            policy=chosen_policy,
        )
    except HydraTuningDataRequired as exc:
        requests = _experiment_requests(
            current_state,
            FULL_ASSEMBLY_VARIABLES,
            half_span_mm=min(0.10, chosen_history["trust_radius_mm"] / 2.0),
            catalog=catalog,
            evidence_kind="bound_101_point_interpolating_diagnostic",
        )
        return _proposal(
            current_state=current_state,
            catalog=catalog,
            history=chosen_history,
            policy=chosen_policy,
            stage="assembled_trust_region",
            classification="calibration_or_coupling_update",
            next_action="Run bracketed local diagnostic perturbations before fitting the full-assembly residual.",
            updates=[],
            proposed_values=current_values,
            evidence_hashes=evidence_hashes,
            evidence_classes=evidence_classes,
            blockers=[str(exc)],
            requested_experiments=requests,
            baseline_objective=objective,
            predicted_objective=objective,
            plot_data={"diagnostic_residual_vector": [float(value) for value in residual]},
        )
    raw_targets = {
        variable: current_values[variable] + float(delta)
        for variable, delta in zip(model["variables"], model["step_mm"])
    }
    updates, proposed = _bounded_updates(
        current_state,
        raw_targets,
        per_variable_step_mm=chosen_history["trust_radius_mm"],
        trust_radius_mm=chosen_history["trust_radius_mm"],
        catalog=catalog,
        policy=chosen_policy,
    )
    actual_step = np.asarray(
        [
            next((float(item["delta_mm"]) for item in updates if item["variable_id"] == variable), 0.0)
            for variable in model["variables"]
        ]
    )
    jacobian = np.column_stack(
        [np.asarray(item["residual_sensitivity_per_mm"]) for item in model["calibrations"]]
    )
    predicted_residual = model["baseline_residual"] + jacobian @ actual_step
    predicted_objective = 0.5 * float(predicted_residual @ predicted_residual)
    return _proposal(
        current_state=current_state,
        catalog=catalog,
        history=chosen_history,
        policy=chosen_policy,
        stage="assembled_trust_region",
        classification="calibration_or_coupling_update",
        next_action="Apply this bounded local step and rerun the same bound 101-point diagnostic before accepting or expanding it.",
        updates=updates,
        proposed_values=proposed,
        evidence_hashes=evidence_hashes,
        evidence_classes=evidence_classes,
        models=model["calibrations"],
        baseline_objective=model["baseline_objective"],
        predicted_objective=predicted_objective,
        plot_data={
            "diagnostic_residual_before": [float(value) for value in model["baseline_residual"]],
            "diagnostic_residual_predicted": [float(value) for value in predicted_residual],
            "variable_steps_mm": [
                {"variable_id": item["variable_id"], "delta_mm": item["delta_mm"]}
                for item in updates
            ],
        },
    )


__all__ = [
    "BOUND_DIAGNOSTIC_SCHEMA",
    "COUPON_SAMPLE_SCHEMA",
    "DIAGNOSTIC_SAMPLE_SCHEMA",
    "HISTORY_SCHEMA",
    "HydraTuningDataRequired",
    "HydraTuningEvidenceError",
    "HydraTuningPolicy",
    "MONOTONIC_FIT_SCHEMA",
    "PROPOSAL_SCHEMA",
    "STATE_SCHEMA",
    "VARIABLE_CATALOG_SCHEMA",
    "bind_bound_diagnostic_sample",
    "bind_coupon_campaign_sample",
    "build_hydra_tuning_variable_catalog",
    "create_hydra_tuning_state",
    "create_synthetic_diagnostic_sample",
    "create_tuning_history",
    "fit_monotonic_inverse",
    "load_bound_diagnostic_sample",
    "propose_hydra_r3d_v2_tuning",
    "record_tuning_outcome",
    "update_trust_region_radius",
    "validate_bound_diagnostic_analysis",
    "validate_coupon_campaign_analysis",
    "validate_coupon_campaign_sample",
    "validate_diagnostic_sample",
    "validate_hydra_tuning_state",
    "validate_tuning_history",
]
