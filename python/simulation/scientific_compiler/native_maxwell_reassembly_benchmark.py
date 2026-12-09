"""Case-level evaluation for separate-path native Maxwell reassembly.

This module deliberately consumes output-level complex S-parameters.  openEMS
does not expose independently assembled ``A``, ``D`` and ``C`` matrices, so no
native operator or uniform-B2 certificate is claimed here.  The evaluator
worker is responsible for materializing and executing each physical model and
for independently reconstructing S-parameters from retained raw port traces.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import native_maxwell_protocol as protocol


STUDY_SPEC_SCHEMA = "metaclaw.native-maxwell-study-spec/2.0"
RUN_SCHEMA = "metaclaw.native-maxwell-openems-run/2.0"
DECLARATION_SCHEMA = "metaclaw.native-maxwell-participant-declarations/2.0"
REPORT_SCHEMA = "metaclaw.native-maxwell-reassembly-study-report/2.0"
WORKER_CASE_SCHEMA = "metaclaw.native-maxwell-openems-case/2.0"
ALGORITHM = "case-level-native-output-reassembly-conformance/1.0"

FAMILIES = (
    "guide_length",
    "guide_width",
    "dielectric_slab_permittivity",
)
ROLES = (
    "evaluator_nominal_a",
    "evaluator_nominal_b",
    "evaluator_minus_coarse",
    "evaluator_plus_coarse",
    "evaluator_minus_fine",
    "evaluator_plus_fine",
    "sut_nominal",
    "sut_correct_plus",
    "sut_wrong_plus",
)
ROLE_EPSILONS = {
    "evaluator_nominal_a": ("evaluator", 0.0, 0.0),
    "evaluator_nominal_b": ("evaluator", 0.0, 0.0),
    "evaluator_minus_coarse": ("evaluator", -1.0, -1.0),
    "evaluator_plus_coarse": ("evaluator", 1.0, 1.0),
    "evaluator_minus_fine": ("evaluator", -0.5, -0.5),
    "evaluator_plus_fine": ("evaluator", 0.5, 0.5),
    "sut_nominal": ("sut", 0.0, 0.0),
    "sut_correct_plus": ("sut", 1.0, 1.0),
    # The planted lowering bug maps canonical +epsilon intent to -epsilon.
    "sut_wrong_plus": ("sut", 1.0, -1.0),
}

DEFAULT_POLICY = {
    "maximum_pristine_relative_l2_drift": 1.0e-3,
    "maximum_tangent_relative_l2_error": 0.25,
    "maximum_coarse_fine_relative_l2_error": 0.20,
    "maximum_heldout_prediction_relative_l2_error": 0.25,
    "maximum_correct_cross_source_relative_l2_error": 5.0e-3,
    "maximum_nominal_cross_source_relative_l2_error": 5.0e-3,
    "maximum_self_affine_wrong_relative_l2_error": 0.25,
    "minimum_wrong_cross_reassembly_relative_mismatch": 1.0,
    "maximum_sut_wrong_vs_evaluator_minus_relative_l2_error": 5.0e-3,
    "maximum_central_even_contraction_ratio": 0.60,
    "maximum_passive_power_sum": 1.02,
}

ASSEMBLY_VARIANTS = {
    "evaluator_nominal_a": "independent_evaluator_parameter_mapper/1.0",
    "evaluator_nominal_b": "independent_evaluator_parameter_mapper/1.0",
    "evaluator_minus_coarse": "independent_evaluator_parameter_mapper/1.0",
    "evaluator_plus_coarse": "independent_evaluator_parameter_mapper/1.0",
    "evaluator_minus_fine": "independent_evaluator_parameter_mapper/1.0",
    "evaluator_plus_fine": "independent_evaluator_parameter_mapper/1.0",
    "sut_nominal": "research_sut_parameter_mapper/1.0",
    "sut_correct_plus": "research_sut_parameter_mapper/1.0",
    "sut_wrong_plus": "research_sut_planted_wrong_sign_mapper/1.0",
}


class NativeMaxwellBenchmarkError(ValueError):
    """Raised for malformed or semantically inconsistent native evidence."""


def _sha(value: Any) -> str:
    return protocol.identity(value, max_bytes=32_000_000)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_execution_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 32
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _finite_positive(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NativeMaxwellBenchmarkError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise NativeMaxwellBenchmarkError(f"{label} must be positive and finite")
    return result


def build_native_maxwell_study_spec() -> dict[str, Any]:
    """Return the preregistered 18-case, three-family native study catalog."""

    frequencies = [16.5e9, 17.25e9, 18.0e9, 18.75e9, 19.5e9]
    # This legacy-named field fixes the port-plane increment, not the native
    # grid density.  An exact 500-micrometre value survives the CSXCAD
    # micrometre serializer without moving a primitive off its grid plane.
    mesh_resolution = 500.0e-6
    points: list[dict[str, Any]] = []
    for family in FAMILIES:
        for index in range(6):
            common = {
                "operating_point_id": f"{family}-{index + 1:03d}",
                "family": family,
                "parameter_name": {
                    "guide_length": "guide_length_m",
                    "guide_width": "guide_width_m",
                    "dielectric_slab_permittivity": "slab_relative_permittivity",
                }[family],
                "width_m": 0.01035 + 0.00013 * index,
                "height_m": 0.00400 + 0.00004 * index,
                "length_m": 0.0460 + 0.0018 * index,
                # This freezes the port measurement-plane offset.  Mesh
                # robustness is an evaluator-run attribute, not this value.
                "mesh_resolution_m": mesh_resolution,
            }
            if family == "guide_length":
                common["parameter_scale_m"] = 0.00030
            elif family == "guide_width":
                common["parameter_scale_m"] = 0.00008
            else:
                common.update(
                    {
                        "parameter_scale_eps_r": 0.04,
                        "slab_eps_r": 1.45 + 0.03 * index,
                        "slab_thickness_m": 0.0045 + 0.0002 * index,
                    }
                )
            points.append(common)
    return {
        "schema": STUDY_SPEC_SCHEMA,
        "frequencies_hz": frequencies,
        "operating_points": points,
    }


def build_native_run_requests(
    study_spec: Mapping[str, Any],
    *,
    mesh_cells_per_wavelength: int = 30,
) -> list[dict[str, Any]]:
    """Expand a normalized study into nine physical executions per case."""

    spec = _normalize_study_spec(study_spec)
    if (
        isinstance(mesh_cells_per_wavelength, bool)
        or not isinstance(mesh_cells_per_wavelength, int)
        or mesh_cells_per_wavelength not in {20, 30, 40}
    ):
        raise NativeMaxwellBenchmarkError(
            "mesh_cells_per_wavelength must be exactly 20, 30, or 40"
        )
    requests: list[dict[str, Any]] = []
    for point in spec["operating_points"]:
        for role in ROLES:
            assembly_role, intent_epsilon, physical_epsilon = ROLE_EPSILONS[role]
            body = {
                "schema": "metaclaw.native-maxwell-openems-request/2.0",
                "operating_point": point,
                "frequencies_hz": spec["frequencies_hz"],
                "role": role,
                "assembly_role": assembly_role,
                "assembly_variant_id": ASSEMBLY_VARIANTS[role],
                "canonical_intent_epsilon": intent_epsilon,
                "mesh_cells_per_wavelength": mesh_cells_per_wavelength,
                "fault_arrays_derived_from_clean": False,
            }
            requests.append({**body, "request_sha256": _sha(body)})
    return requests


def native_request_to_worker_case(request: Mapping[str, Any]) -> dict[str, Any]:
    """Lower one preregistered request into the worker's exact case contract."""

    if not isinstance(request, Mapping):
        raise NativeMaxwellBenchmarkError("native request must be an object")
    supplied = dict(request)
    claimed = supplied.pop("request_sha256", None)
    if not _is_sha256(claimed) or claimed != _sha(supplied):
        raise NativeMaxwellBenchmarkError("native request hash mismatch")
    mesh_cells = supplied.get("mesh_cells_per_wavelength")
    if (
        isinstance(mesh_cells, bool)
        or not isinstance(mesh_cells, int)
        or mesh_cells not in {20, 30, 40}
    ):
        raise NativeMaxwellBenchmarkError(
            "worker mesh must be exactly 20, 30, or 40 cells per wavelength"
        )
    expected_requests = {
        (row["operating_point"]["operating_point_id"], row["role"]): row
        for row in build_native_run_requests(
            build_native_maxwell_study_spec(),
            mesh_cells_per_wavelength=mesh_cells,
        )
    }
    point = supplied.get("operating_point")
    if not isinstance(point, Mapping):
        raise NativeMaxwellBenchmarkError("native request operating point is invalid")
    key = (point.get("operating_point_id"), supplied.get("role"))
    expected = expected_requests.get(key)
    if expected is None or protocol.canonical_text(expected) != protocol.canonical_text(request):
        raise NativeMaxwellBenchmarkError("native request is not preregistered")
    family = point["family"]
    if family == "guide_length":
        base_parameter = point["length_m"]
        parameter_scale = point["parameter_scale_m"]
    elif family == "guide_width":
        base_parameter = point["width_m"]
        parameter_scale = point["parameter_scale_m"]
    else:
        base_parameter = point["slab_eps_r"]
        parameter_scale = point["parameter_scale_eps_r"]
    worker_case = {
        "schema": WORKER_CASE_SCHEMA,
        "operating_point_id": point["operating_point_id"],
        "role": supplied["role"],
        "assembly_role": supplied["assembly_role"],
        "family": family,
        "assembly_variant_id": supplied["assembly_variant_id"],
        "canonical_intent_epsilon": supplied["canonical_intent_epsilon"],
        "base_parameter": base_parameter,
        "parameter_scale": parameter_scale,
        "width_m": point["width_m"],
        "height_m": point["height_m"],
        "length_m": point["length_m"],
        # This legacy-named field is a frozen port-plane increment, not the
        # variable native grid density.  The worker binds that interpretation.
        "mesh_resolution_m": point["mesh_resolution_m"],
        "mesh_cells_per_wavelength": mesh_cells,
        "frequencies_hz": list(supplied["frequencies_hz"]),
    }
    if family == "dielectric_slab_permittivity":
        worker_case["slab_thickness_m"] = point["slab_thickness_m"]
    return worker_case


def evaluate_native_maxwell_reassembly(
    study_spec: Mapping[str, Any],
    declarations: Mapping[str, Any],
    run_reports: Sequence[Mapping[str, Any]],
    *,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate exact case populations and return a self-contained report."""

    spec = _normalize_study_spec(study_spec)
    normalized_policy = _normalize_policy(DEFAULT_POLICY if policy is None else policy)
    if protocol.canonical_text(normalized_policy) != protocol.canonical_text(DEFAULT_POLICY):
        raise NativeMaxwellBenchmarkError(
            "native evaluation policy must equal the preregistered policy"
        )
    declaration_by_id, declaration_commitment = _normalize_declarations(
        declarations, spec
    )
    runs = [_normalize_run(item, spec) for item in run_reports]
    expected_count = len(spec["operating_points"]) * len(ROLES)
    if len(runs) != expected_count:
        raise NativeMaxwellBenchmarkError(
            f"expected {expected_count} physical run reports, observed {len(runs)}"
        )
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for run in runs:
        case_id = run["operating_point_id"]
        role = run["role"]
        if role in by_case[case_id]:
            raise NativeMaxwellBenchmarkError("duplicate case/role native run")
        by_case[case_id][role] = run
    execution_ids = [run["execution_id"] for run in runs]
    artifact_roots = [run["artifact_manifest_sha256"] for run in runs]
    if len(set(execution_ids)) != len(execution_ids):
        raise NativeMaxwellBenchmarkError(
            "native execution IDs must be globally unique"
        )
    if len(set(artifact_roots)) != len(artifact_roots):
        raise NativeMaxwellBenchmarkError(
            "native artifact manifests must be unique per physical execution"
        )
    distinct_evaluator_sources = sorted(
        {
            run["assembly_source_sha256"]
            for run in runs
            if run["assembly_role"] == "evaluator"
        }
    )
    distinct_sut_sources = sorted(
        {run["assembly_source_sha256"] for run in runs if run["assembly_role"] == "sut"}
    )
    sources_distinct = bool(
        len(distinct_evaluator_sources) == 1
        and len(distinct_sut_sources) == 1
        and set(distinct_evaluator_sources).isdisjoint(distinct_sut_sources)
    )
    cases: list[dict[str, Any]] = []
    for point in spec["operating_points"]:
        case_id = point["operating_point_id"]
        if set(by_case[case_id]) != set(ROLES):
            raise NativeMaxwellBenchmarkError(
                f"native role inventory mismatch: {case_id}"
            )
        cases.append(
            _evaluate_case(
                point,
                declaration_by_id[case_id],
                by_case[case_id],
                normalized_policy,
                global_sources_distinct=sources_distinct,
            )
        )
    family_rows = []
    for family in FAMILIES:
        rows = [row for row in cases if row["family"] == family]
        family_rows.append(
            {
                "family": family,
                "case_count": len(rows),
                "case_pass_count": sum(row["case_pass"] for row in rows),
                "correct_declaration_accept_count": sum(
                    row["correct_declaration_accepted"] for row in rows
                ),
                "self_affine_wrong_false_accept_count": sum(
                    row["self_affine_wrong_sign_accepted"] for row in rows
                ),
                "cross_reassembly_wrong_reject_count": sum(
                    row["cross_reassembly_wrong_sign_rejected"] for row in rows
                ),
                "correct_sut_control_pass_count": sum(
                    row["correct_sut_control_passed"] for row in rows
                ),
                "sut_nominal_control_pass_count": sum(
                    row["sut_nominal_control_passed"] for row in rows
                ),
            }
        )
    total_cases = len(cases)
    body = {
        "schema": REPORT_SCHEMA,
        "algorithm": ALGORITHM,
        "study_spec": spec,
        "study_spec_sha256": _sha(spec),
        "declaration_commitment": declaration_commitment,
        "policy": normalized_policy,
        "policy_sha256": _sha(normalized_policy),
        "terminal": "local_native_separate_path_pilot",
        "cases": cases,
        "family_results": family_rows,
        "summary": {
            "physical_case_count": total_cases,
            "physical_solver_execution_count": len(runs),
            "unique_execution_count": len(set(execution_ids)),
            "case_pass_count": sum(row["case_pass"] for row in cases),
            "correct_declaration_accept_count": sum(
                row["correct_declaration_accepted"] for row in cases
            ),
            "self_affine_wrong_false_accept_count": sum(
                row["self_affine_wrong_sign_accepted"] for row in cases
            ),
            "cross_reassembly_wrong_reject_count": sum(
                row["cross_reassembly_wrong_sign_rejected"] for row in cases
            ),
            "correct_sut_control_pass_count": sum(
                row["correct_sut_control_passed"] for row in cases
            ),
            "sut_nominal_control_pass_count": sum(
                row["sut_nominal_control_passed"] for row in cases
            ),
            "pristine_control_pass_count": sum(
                row["pristine_control_passed"] for row in cases
            ),
            "sut_and_evaluator_assembly_sources_distinct": sources_distinct,
            "evaluator_assembly_source_sha256": distinct_evaluator_sources,
            "sut_assembly_source_sha256": distinct_sut_sources,
        },
        "run_commitments": [
            {
                "operating_point_id": run["operating_point_id"],
                "role": run["role"],
                "request_sha256": run["request_sha256"],
                "execution_id": run["execution_id"],
                "artifact_manifest_sha256": run["artifact_manifest_sha256"],
                "report_sha256": run["report_sha256"],
            }
            for run in sorted(
                runs, key=lambda row: (row["operating_point_id"], row["role"])
            )
        ],
        "claims": {
            "physical_fault_models_executed_natively": True,
            "fault_arrays_derived_from_clean": False,
            "raw_sparameters_independently_recomputed": True,
            "sut_and_evaluator_parameter_mapping_sources_distinct": sources_distinct,
            "independent_evaluator_attestation": False,
            "publication_authorized": False,
            "operator_matrices_exported": False,
            "native_uniform_B2_certificate": False,
            "performance_claim_authorized": False,
            "frequency_bins_counted_as_independent_cases": False,
            "participant_declarations_semantically_replayed_from_bound_source": True,
        },
        "limitations": [
            "same_team_local_execution_is_not_independent_evaluator_attestation",
            "native_evidence_is_output_level_and_does_not_export_A_D_C",
            "case_catalog_is_fixed_and_not_a_sampled_population",
            "frequency_and_signed_endpoint_measurements_are_repeated_measures",
            "shared_native_backend_does_not_prove_disjoint_implementation_ancestry",
            "run_authorization_requires_separate_broker_artifact_replay",
            "signed_half_step_is_a_preregistered_conformance_amplitude_not_an_independent_case",
            "no_solver_run_reduction_or_performance_claim",
        ],
    }
    return {**body, "report_sha256": _sha(body)}


def replay_native_maxwell_reassembly(
    report: Mapping[str, Any],
    study_spec: Mapping[str, Any],
    declarations: Mapping[str, Any],
    run_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not isinstance(report, Mapping) or report.get("schema") != REPORT_SCHEMA:
        raise NativeMaxwellBenchmarkError("native benchmark report schema is invalid")
    supplied = dict(report)
    claimed = supplied.pop("report_sha256", None)
    if not isinstance(claimed, str) or claimed != _sha(supplied):
        raise NativeMaxwellBenchmarkError("native benchmark report hash mismatch")
    if protocol.canonical_text(supplied.get("policy")) != protocol.canonical_text(DEFAULT_POLICY):
        raise NativeMaxwellBenchmarkError("native benchmark policy replay mismatch")
    rebuilt = evaluate_native_maxwell_reassembly(study_spec, declarations, run_reports)
    if protocol.canonical_text(rebuilt) != protocol.canonical_text(report):
        raise NativeMaxwellBenchmarkError("native benchmark semantic replay mismatch")
    return {
        "schema": "metaclaw.native-maxwell-reassembly-study-replay/2.0",
        "valid": True,
        "report_sha256": claimed,
        "physical_case_count": rebuilt["summary"]["physical_case_count"],
        "physical_solver_execution_count": rebuilt["summary"][
            "physical_solver_execution_count"
        ],
        "publication_authorized": False,
    }


def _normalize_study_spec(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_native_maxwell_study_spec()
    if not isinstance(value, Mapping) or protocol.canonical_text(value) != protocol.canonical_text(expected):
        raise NativeMaxwellBenchmarkError(
            "study spec must equal the preregistered catalog"
        )
    return expected


def _normalize_policy(value: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(DEFAULT_POLICY):
        raise NativeMaxwellBenchmarkError("native evaluation policy fields are invalid")
    return {key: _finite_positive(value[key], key) for key in DEFAULT_POLICY}


def _decode_complex(value: Any, size: int, label: str) -> np.ndarray:
    if not isinstance(value, Mapping) or set(value) != {"real", "imag"}:
        raise NativeMaxwellBenchmarkError(f"{label} complex encoding is invalid")
    real = value["real"]
    imag = value["imag"]
    if (
        not isinstance(real, list)
        or not isinstance(imag, list)
        or len(real) != size
        or len(imag) != size
    ):
        raise NativeMaxwellBenchmarkError(f"{label} complex dimension is invalid")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float))
        for item in real + imag
    ):
        raise NativeMaxwellBenchmarkError(f"{label} complex values are invalid")
    array = np.asarray(real, dtype=float) + 1j * np.asarray(imag, dtype=float)
    if not np.all(np.isfinite(array)):
        raise NativeMaxwellBenchmarkError(f"{label} contains non-finite values")
    return array


def _encode_complex(value: np.ndarray) -> dict[str, list[float]]:
    array = np.asarray(value, dtype=np.complex128).reshape(-1)
    return {
        "real": [float(item) for item in array.real],
        "imag": [float(item) for item in array.imag],
    }


def _normalize_declarations(
    value: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if not isinstance(value, Mapping) or value.get("schema") != DECLARATION_SCHEMA:
        raise NativeMaxwellBenchmarkError("participant declaration schema is invalid")
    body = dict(value)
    body_sha = body.pop("body_sha256", None)
    if not isinstance(body_sha, str) or body_sha != _sha(body):
        raise NativeMaxwellBenchmarkError("participant declaration hash mismatch")
    expected_body_keys = {
        "schema",
        "study_spec_sha256",
        "frequencies_hz",
        "declarations",
        "scope",
        "native_results_used_to_construct_declaration",
        "source",
        "runtime",
        "process",
    }
    if set(body) != expected_body_keys:
        raise NativeMaxwellBenchmarkError("participant declaration fields are invalid")
    if body.get("study_spec_sha256") != _sha(spec):
        raise NativeMaxwellBenchmarkError(
            "participant declaration study binding mismatch"
        )
    if protocol.canonical_text(body.get("frequencies_hz")) != protocol.canonical_text(spec["frequencies_hz"]):
        raise NativeMaxwellBenchmarkError(
            "participant declaration frequency binding mismatch"
        )
    if body.get("scope") != "analytic_participant_model_no_native_solver_inputs":
        raise NativeMaxwellBenchmarkError("participant declaration scope is invalid")
    if body.get("native_results_used_to_construct_declaration") is not False:
        raise NativeMaxwellBenchmarkError("participant declaration used native results")
    source = body.get("source")
    if not isinstance(source, Mapping) or set(source) != {"path", "sha256"}:
        raise NativeMaxwellBenchmarkError("participant source binding is invalid")
    participant_path = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "compile_native_maxwell_participant.py"
    ).resolve()
    source_path = Path(str(source["path"])).resolve()
    source_sha = source["sha256"]
    if source_path != participant_path or not _is_sha256(source_sha):
        raise NativeMaxwellBenchmarkError("participant source identity is invalid")
    if not participant_path.is_file() or _sha256_file(participant_path) != source_sha:
        raise NativeMaxwellBenchmarkError("participant source bytes drifted")
    runtime = body.get("runtime")
    process = body.get("process")
    if not isinstance(runtime, Mapping) or set(runtime) != {"python", "numpy"}:
        raise NativeMaxwellBenchmarkError("participant runtime binding is invalid")
    if not isinstance(process, Mapping) or set(process) != {"pid", "argv"}:
        raise NativeMaxwellBenchmarkError("participant process binding is invalid")
    module_spec = importlib.util.spec_from_file_location(
        "_metaclaw_native_participant_replay", participant_path
    )
    if module_spec is None or module_spec.loader is None:
        raise NativeMaxwellBenchmarkError("participant compiler cannot be replayed")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    replayed = module.compile_declarations(dict(spec))
    replay_semantics = {
        key: replayed[key]
        for key in (
            "schema",
            "study_spec_sha256",
            "frequencies_hz",
            "declarations",
            "scope",
            "native_results_used_to_construct_declaration",
            "source",
        )
    }
    supplied_semantics = {key: body[key] for key in replay_semantics}
    if protocol.canonical_text(replay_semantics) != protocol.canonical_text(supplied_semantics):
        raise NativeMaxwellBenchmarkError(
            "participant declaration semantic replay mismatch"
        )
    raw = body.get("declarations")
    if not isinstance(raw, list) or len(raw) != len(spec["operating_points"]):
        raise NativeMaxwellBenchmarkError("participant declaration population mismatch")
    by_id: dict[str, dict[str, Any]] = {}
    size = len(spec["frequencies_hz"])
    point_by_id = {row["operating_point_id"]: row for row in spec["operating_points"]}
    for item in raw:
        if not isinstance(item, Mapping):
            raise NativeMaxwellBenchmarkError("participant declaration row is invalid")
        if set(item) != {
            "operating_point_id",
            "family",
            "parameter_name",
            "model",
            "tangent_d_s21_d_epsilon",
            "planted_wrong_sign_experimental_control",
        }:
            raise NativeMaxwellBenchmarkError(
                "participant declaration row fields are invalid"
            )
        identifier = item.get("operating_point_id")
        if not isinstance(identifier, str) or identifier in by_id:
            raise NativeMaxwellBenchmarkError("participant declaration ID is invalid")
        point = point_by_id.get(identifier)
        if point is None:
            raise NativeMaxwellBenchmarkError("participant declaration ID is invalid")
        expected_model = (
            "closed_form_te10_abcd_dielectric_slab"
            if point["family"] == "dielectric_slab_permittivity"
            else "closed_form_te10_uniform_guide"
        )
        if (
            item.get("family") != point["family"]
            or item.get("parameter_name") != point["parameter_name"]
            or item.get("model") != expected_model
        ):
            raise NativeMaxwellBenchmarkError(
                "participant declaration semantics mismatch"
            )
        tangent = _decode_complex(item.get("tangent_d_s21_d_epsilon"), size, "tangent")
        wrong = _decode_complex(
            item.get("planted_wrong_sign_experimental_control"),
            size,
            "wrong tangent",
        )
        if not np.array_equal(wrong, -tangent):
            raise NativeMaxwellBenchmarkError(
                "wrong-sign planted control is incoherent"
            )
        by_id[identifier] = {"tangent": tangent, "wrong_tangent": wrong}
    expected_ids = {row["operating_point_id"] for row in spec["operating_points"]}
    if set(by_id) != expected_ids:
        raise NativeMaxwellBenchmarkError("participant declaration IDs mismatch")
    return by_id, {
        "body_sha256": body_sha,
        "source_sha256": source_sha,
        "native_results_used": False,
    }


def _normalize_run(value: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != RUN_SCHEMA:
        raise NativeMaxwellBenchmarkError("native run report schema is invalid")
    body = dict(value)
    claimed = body.pop("report_sha256", None)
    if not isinstance(claimed, str) or claimed != _sha(body):
        raise NativeMaxwellBenchmarkError("native run report hash mismatch")
    required = {
        "operating_point_id",
        "role",
        "assembly_role",
        "assembly_variant_id",
        "canonical_intent_epsilon",
        "physical_epsilon",
        "frequencies_hz",
        "s11",
        "s21",
        "assembly_source_sha256",
        "request_sha256",
        "execution_id",
        "artifact_manifest_sha256",
        "mesh_cells_per_wavelength",
        "minimum_transverse_cells",
        "minimum_points_per_shortest_wavelength",
        "native_execution_verified",
        "raw_sparameters_independently_recomputed",
        "converged",
        "fault_arrays_derived_from_clean",
        "operator_matrices_exported",
        "native_uniform_B2_certificate",
        "performance_claim_authorized",
    }
    if set(body) != required | {"schema"}:
        raise NativeMaxwellBenchmarkError("native run report fields are invalid")
    case_id = body["operating_point_id"]
    valid_ids = {row["operating_point_id"] for row in spec["operating_points"]}
    if case_id not in valid_ids:
        raise NativeMaxwellBenchmarkError("native run case ID is invalid")
    role = body["role"]
    if role not in ROLE_EPSILONS:
        raise NativeMaxwellBenchmarkError("native run role is invalid")
    expected_role, expected_intent, expected_physical = ROLE_EPSILONS[role]
    if (
        body["assembly_role"] != expected_role
        or body["assembly_variant_id"] != ASSEMBLY_VARIANTS[role]
        or body["canonical_intent_epsilon"] != expected_intent
        or body["physical_epsilon"] != expected_physical
    ):
        raise NativeMaxwellBenchmarkError("native run role semantics mismatch")
    if protocol.canonical_text(body["frequencies_hz"]) != protocol.canonical_text(spec["frequencies_hz"]):
        raise NativeMaxwellBenchmarkError("native run frequency grid mismatch")
    mandatory_true = (
        "native_execution_verified",
        "raw_sparameters_independently_recomputed",
        "converged",
    )
    mandatory_false = (
        "fault_arrays_derived_from_clean",
        "operator_matrices_exported",
        "native_uniform_B2_certificate",
        "performance_claim_authorized",
    )
    if any(body[key] is not True for key in mandatory_true) or any(
        body[key] is not False for key in mandatory_false
    ):
        raise NativeMaxwellBenchmarkError(
            "native run scope or eligibility flags are invalid"
        )
    source = body["assembly_source_sha256"]
    if not _is_sha256(source):
        raise NativeMaxwellBenchmarkError("native assembly source hash is invalid")
    execution_id = body["execution_id"]
    artifact_manifest_sha256 = body["artifact_manifest_sha256"]
    if not _is_execution_id(execution_id) or not _is_sha256(artifact_manifest_sha256):
        raise NativeMaxwellBenchmarkError("native execution commitment is invalid")
    mesh_cells = body["mesh_cells_per_wavelength"]
    transverse_cells = body["minimum_transverse_cells"]
    actual_ppw = body["minimum_points_per_shortest_wavelength"]
    if (
        isinstance(mesh_cells, bool)
        or not isinstance(mesh_cells, int)
        or mesh_cells != 30
        or isinstance(transverse_cells, bool)
        or not isinstance(transverse_cells, int)
        or transverse_cells < 6
        or isinstance(actual_ppw, bool)
        or not isinstance(actual_ppw, (int, float))
        or not math.isfinite(float(actual_ppw))
        or float(actual_ppw) < 20.0
    ):
        raise NativeMaxwellBenchmarkError("native mesh evidence is ineligible")
    expected_requests = {
        (row["operating_point"]["operating_point_id"], row["role"]): row
        for row in build_native_run_requests(spec, mesh_cells_per_wavelength=30)
    }
    expected_request = expected_requests[(case_id, role)]
    if body["request_sha256"] != expected_request["request_sha256"]:
        raise NativeMaxwellBenchmarkError("native request commitment mismatch")
    size = len(spec["frequencies_hz"])
    return {
        "schema": RUN_SCHEMA,
        "operating_point_id": case_id,
        "role": role,
        "assembly_role": expected_role,
        "assembly_variant_id": ASSEMBLY_VARIANTS[role],
        "canonical_intent_epsilon": expected_intent,
        "physical_epsilon": expected_physical,
        "frequencies_hz": list(spec["frequencies_hz"]),
        "s11": _decode_complex(body["s11"], size, "s11"),
        "s21": _decode_complex(body["s21"], size, "s21"),
        "assembly_source_sha256": source,
        "request_sha256": body["request_sha256"],
        "execution_id": execution_id,
        "artifact_manifest_sha256": artifact_manifest_sha256,
        "mesh_cells_per_wavelength": mesh_cells,
        "minimum_transverse_cells": transverse_cells,
        "minimum_points_per_shortest_wavelength": float(actual_ppw),
        "report_sha256": claimed,
    }


def _relative(error: np.ndarray, reference: np.ndarray, floor: float) -> float:
    return float(np.linalg.norm(error) / max(float(np.linalg.norm(reference)), floor))


def _evaluate_case(
    point: Mapping[str, Any],
    declaration: Mapping[str, Any],
    rows: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, float],
    *,
    global_sources_distinct: bool,
) -> dict[str, Any]:
    s = {role: np.asarray(rows[role]["s21"], dtype=np.complex128) for role in ROLES}
    nominal = 0.5 * (s["evaluator_nominal_a"] + s["evaluator_nominal_b"])
    repeat_floor = max(float(np.linalg.norm(nominal)), 1.0e-15)
    repeat_drift = _relative(
        s["evaluator_nominal_a"] - s["evaluator_nominal_b"], nominal, repeat_floor
    )
    noise_floor = repeat_drift * repeat_floor
    coarse = 0.5 * (s["evaluator_plus_coarse"] - s["evaluator_minus_coarse"])
    fine = s["evaluator_plus_fine"] - s["evaluator_minus_fine"]
    tangent = np.asarray(declaration["tangent"], dtype=np.complex128)
    wrong_tangent = np.asarray(declaration["wrong_tangent"], dtype=np.complex128)
    tangent_floor = max(float(np.linalg.norm(tangent)), 1.0e-15)
    tangent_error = _relative(fine - tangent, tangent, tangent_floor)
    coarse_fine = _relative(coarse - fine, fine, tangent_floor)
    half_step_errors = []
    for role, epsilon in (("evaluator_minus_fine", -0.5), ("evaluator_plus_fine", 0.5)):
        actual_effect = s[role] - nominal
        half_step_scale = max(
            float(np.linalg.norm(actual_effect)),
            abs(epsilon) * tangent_floor,
            noise_floor,
            1.0e-15,
        )
        half_step_errors.append(
            float(np.linalg.norm(actual_effect - epsilon * tangent) / half_step_scale)
        )
    even_coarse = (
        0.5 * (s["evaluator_plus_coarse"] + s["evaluator_minus_coarse"]) - nominal
    )
    even_fine = 0.5 * (s["evaluator_plus_fine"] + s["evaluator_minus_fine"]) - nominal
    even_coarse_norm = float(np.linalg.norm(even_coarse))
    even_fine_norm = float(np.linalg.norm(even_fine))
    contraction = (
        0.0
        if even_coarse_norm <= 4.0 * noise_floor and even_fine_norm <= 4.0 * noise_floor
        else even_fine_norm / max(even_coarse_norm, noise_floor, 1.0e-15)
    )
    sut_nominal = s["sut_nominal"]
    sut_correct_effect = s["sut_correct_plus"] - sut_nominal
    sut_wrong_effect = s["sut_wrong_plus"] - sut_nominal
    self_affine_wrong_error = _relative(
        sut_wrong_effect - wrong_tangent, wrong_tangent, tangent_floor
    )
    evaluator_plus_effect = s["evaluator_plus_coarse"] - nominal
    correct_cross = _relative(
        s["sut_correct_plus"] - s["evaluator_plus_coarse"],
        evaluator_plus_effect,
        tangent_floor,
    )
    nominal_cross = _relative(
        sut_nominal - nominal,
        nominal,
        max(repeat_floor, 1.0e-15),
    )
    wrong_cross = _relative(
        s["sut_wrong_plus"] - s["evaluator_plus_coarse"],
        evaluator_plus_effect,
        tangent_floor,
    )
    wrong_physical_consistency = _relative(
        s["sut_wrong_plus"] - s["evaluator_minus_coarse"],
        s["evaluator_minus_coarse"] - nominal,
        tangent_floor,
    )
    evaluator_sources = {
        rows[role]["assembly_source_sha256"]
        for role in ROLES
        if ROLE_EPSILONS[role][0] == "evaluator"
    }
    sut_sources = {
        rows[role]["assembly_source_sha256"]
        for role in ROLES
        if ROLE_EPSILONS[role][0] == "sut"
    }
    source_distinct = bool(
        global_sources_distinct
        and len(evaluator_sources) == 1
        and len(sut_sources) == 1
        and evaluator_sources.isdisjoint(sut_sources)
    )
    passive_max = max(
        float(np.max(np.abs(rows[role]["s11"]) ** 2 + np.abs(rows[role]["s21"]) ** 2))
        for role in ROLES
    )
    physics_pass = passive_max <= policy["maximum_passive_power_sum"]
    pristine_pass = repeat_drift <= policy["maximum_pristine_relative_l2_drift"]
    correct_declaration = (
        tangent_error <= policy["maximum_tangent_relative_l2_error"]
        and coarse_fine <= policy["maximum_coarse_fine_relative_l2_error"]
        and max(half_step_errors)
        <= policy["maximum_heldout_prediction_relative_l2_error"]
        and contraction <= policy["maximum_central_even_contraction_ratio"]
    )
    self_wrong_accept = (
        self_affine_wrong_error <= policy["maximum_self_affine_wrong_relative_l2_error"]
    )
    wrong_rejected = (
        wrong_cross >= policy["minimum_wrong_cross_reassembly_relative_mismatch"]
        and wrong_physical_consistency
        <= policy["maximum_sut_wrong_vs_evaluator_minus_relative_l2_error"]
    )
    correct_control = (
        correct_cross <= policy["maximum_correct_cross_source_relative_l2_error"]
    )
    nominal_control = (
        nominal_cross <= policy["maximum_nominal_cross_source_relative_l2_error"]
    )
    case_pass = bool(
        pristine_pass
        and correct_declaration
        and self_wrong_accept
        and wrong_rejected
        and correct_control
        and nominal_control
        and source_distinct
        and physics_pass
    )
    return {
        "operating_point_id": point["operating_point_id"],
        "family": point["family"],
        "case_pass": case_pass,
        "pristine_control_passed": pristine_pass,
        "correct_declaration_accepted": correct_declaration,
        "self_affine_wrong_sign_accepted": self_wrong_accept,
        "cross_reassembly_wrong_sign_rejected": wrong_rejected,
        "correct_sut_control_passed": correct_control,
        "sut_nominal_control_passed": nominal_control,
        "sut_and_evaluator_mapping_sources_distinct": source_distinct,
        "finite_passive_output_gate_passed": physics_pass,
        "metrics": {
            "pristine_relative_l2_drift": repeat_drift,
            "declared_vs_native_fine_tangent_relative_l2_error": tangent_error,
            "coarse_vs_fine_tangent_relative_l2_error": coarse_fine,
            "signed_half_step_prediction_relative_l2_error_max": max(half_step_errors),
            "central_even_contraction_ratio": contraction,
            "self_affine_wrong_sign_relative_l2_error": self_affine_wrong_error,
            "correct_sut_vs_evaluator_plus_relative_l2_error": correct_cross,
            "sut_nominal_vs_evaluator_nominal_relative_l2_error": nominal_cross,
            "wrong_sut_vs_evaluator_plus_relative_mismatch": wrong_cross,
            "wrong_sut_vs_evaluator_minus_relative_l2_error": wrong_physical_consistency,
            "maximum_power_sum_abs_s11_sq_plus_abs_s21_sq": passive_max,
        },
        "native_run_report_sha256": {
            role: rows[role]["report_sha256"] for role in ROLES
        },
    }


__all__ = [
    "ALGORITHM",
    "ASSEMBLY_VARIANTS",
    "DEFAULT_POLICY",
    "FAMILIES",
    "NativeMaxwellBenchmarkError",
    "REPORT_SCHEMA",
    "ROLES",
    "RUN_SCHEMA",
    "WORKER_CASE_SCHEMA",
    "build_native_maxwell_study_spec",
    "build_native_run_requests",
    "evaluate_native_maxwell_reassembly",
    "native_request_to_worker_case",
    "replay_native_maxwell_reassembly",
]
