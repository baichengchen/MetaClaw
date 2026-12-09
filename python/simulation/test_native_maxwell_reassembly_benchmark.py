from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from scientific_compiler import native_maxwell_protocol as protocol
from scientific_compiler.native_maxwell_reassembly_benchmark import (
    ASSEMBLY_VARIANTS,
    DEFAULT_POLICY,
    NativeMaxwellBenchmarkError,
    ROLE_EPSILONS,
    ROLES,
    RUN_SCHEMA,
    build_native_maxwell_study_spec,
    build_native_run_requests,
    evaluate_native_maxwell_reassembly,
    native_request_to_worker_case,
    replay_native_maxwell_reassembly,
)


ROOT = Path(__file__).resolve().parents[2]
PARTICIPANT = ROOT / "scripts" / "compile_native_maxwell_participant.py"


def _participant_module():
    spec = importlib.util.spec_from_file_location(
        "native_participant_for_test", PARTICIPANT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(value: object) -> str:
    return protocol.identity(value)


def _complex(value: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(value, dtype=np.complex128).reshape(-1)
    return {
        "real": [float(item) for item in values.real],
        "imag": [float(item) for item in values.imag],
    }


def _fixture(*, same_source: bool = False):
    study = build_native_maxwell_study_spec()
    declarations = _participant_module().compile_declarations(study)
    declaration_by_id = {
        row["operating_point_id"]: row for row in declarations["declarations"]
    }
    reports = []
    request_by_key = {
        (row["operating_point"]["operating_point_id"], row["role"]): row
        for row in build_native_run_requests(study)
    }
    size = len(study["frequencies_hz"])
    for point_index, point in enumerate(study["operating_points"]):
        case_id = point["operating_point_id"]
        declaration = declaration_by_id[case_id]
        tangent = np.asarray(
            declaration["tangent_d_s21_d_epsilon"]["real"]
        ) + 1j * np.asarray(declaration["tangent_d_s21_d_epsilon"]["imag"])
        phase = np.linspace(0.2, 1.0, size) + 0.03 * point_index
        nominal = 0.60 * np.exp(1j * phase)
        quadratic = 0.01 * tangent * np.exp(0.2j)
        for role in ROLES:
            assembly_role, intent, physical = ROLE_EPSILONS[role]
            if role == "evaluator_nominal_a":
                s21 = nominal
            elif role == "evaluator_nominal_b":
                s21 = nominal * (1.0 + 1.0e-7j)
            elif role == "sut_nominal":
                s21 = nominal
            else:
                s21 = nominal + physical * tangent + physical**2 * quadratic
            body = {
                "schema": RUN_SCHEMA,
                "operating_point_id": case_id,
                "role": role,
                "assembly_role": assembly_role,
                "assembly_variant_id": ASSEMBLY_VARIANTS[role],
                "canonical_intent_epsilon": intent,
                "physical_epsilon": physical,
                "frequencies_hz": list(study["frequencies_hz"]),
                "s11": _complex(np.zeros(size, dtype=np.complex128)),
                "s21": _complex(s21),
                "assembly_source_sha256": (
                    "a" * 64
                    if assembly_role == "evaluator" or same_source
                    else "b" * 64
                ),
                "request_sha256": request_by_key[(case_id, role)]["request_sha256"],
                "execution_id": _sha(
                    {"case": case_id, "role": role, "kind": "execution"}
                )[:32],
                "artifact_manifest_sha256": _sha(
                    {"case": case_id, "role": role, "kind": "artifacts"}
                ),
                "mesh_cells_per_wavelength": 30,
                "minimum_transverse_cells": 8,
                "minimum_points_per_shortest_wavelength": 30.0,
                "native_execution_verified": True,
                "raw_sparameters_independently_recomputed": True,
                "converged": True,
                "fault_arrays_derived_from_clean": False,
                "operator_matrices_exported": False,
                "native_uniform_B2_certificate": False,
                "performance_claim_authorized": False,
            }
            reports.append({**body, "report_sha256": _sha(body)})
    return study, declarations, reports


def _rehash(row: dict) -> None:
    body = dict(row)
    body.pop("report_sha256", None)
    row["report_sha256"] = _sha(body)


def test_preregistered_catalog_has_three_families_six_cases_and_162_runs():
    study = build_native_maxwell_study_spec()
    assert len(study["operating_points"]) == 18
    assert {row["family"] for row in study["operating_points"]} == {
        "guide_length",
        "guide_width",
        "dielectric_slab_permittivity",
    }
    requests = build_native_run_requests(study)
    assert len(requests) == 162
    assert (
        len(
            {
                (row["operating_point"]["operating_point_id"], row["role"])
                for row in requests
            }
        )
        == 162
    )
    wrong = next(row for row in requests if row["role"] == "sut_wrong_plus")
    assert wrong["canonical_intent_epsilon"] == 1.0
    assert "physical_epsilon" not in wrong
    assert wrong["assembly_variant_id"] == "research_sut_planted_wrong_sign_mapper/1.0"
    worker_case = native_request_to_worker_case(wrong)
    assert worker_case["canonical_intent_epsilon"] == 1.0
    assert "physical_epsilon" not in worker_case
    assert worker_case["mesh_cells_per_wavelength"] == 30
    assert worker_case["base_parameter"] > 0.0


def test_worker_case_lowering_is_exactly_preregistered():
    request = build_native_run_requests(build_native_maxwell_study_spec())[0]
    forged = copy.deepcopy(request)
    forged["operating_point"]["width_m"] += 1.0e-6
    body = dict(forged)
    body.pop("request_sha256")
    forged["request_sha256"] = _sha(body)
    with pytest.raises(NativeMaxwellBenchmarkError, match="not preregistered"):
        native_request_to_worker_case(forged)


def test_case_level_with_without_result_and_semantic_replay():
    study, declarations, reports = _fixture()
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    assert result["terminal"] == "local_native_separate_path_pilot"
    assert result["summary"]["physical_case_count"] == 18
    assert result["summary"]["physical_solver_execution_count"] == 162
    assert result["summary"]["case_pass_count"] == 18
    assert result["summary"]["correct_declaration_accept_count"] == 18
    assert result["summary"]["self_affine_wrong_false_accept_count"] == 18
    assert result["summary"]["cross_reassembly_wrong_reject_count"] == 18
    assert result["summary"]["correct_sut_control_pass_count"] == 18
    assert result["claims"]["publication_authorized"] is False
    replay = replay_native_maxwell_reassembly(result, study, declarations, reports)
    assert replay["valid"] is True


def test_frequency_bins_are_not_counted_as_cases():
    study, declarations, reports = _fixture()
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    assert len(study["frequencies_hz"]) == 5
    assert result["summary"]["physical_case_count"] == 18
    assert result["claims"]["frequency_bins_counted_as_independent_cases"] is False


def test_missing_physical_run_fails_closed():
    study, declarations, reports = _fixture()
    with pytest.raises(NativeMaxwellBenchmarkError, match="expected 162"):
        evaluate_native_maxwell_reassembly(study, declarations, reports[:-1])


@pytest.mark.parametrize(
    "field,value",
    [
        ("raw_sparameters_independently_recomputed", False),
        ("native_execution_verified", False),
        ("converged", False),
        ("fault_arrays_derived_from_clean", True),
        ("native_uniform_B2_certificate", True),
        ("performance_claim_authorized", True),
    ],
)
def test_scope_or_native_eligibility_forgery_fails_closed(field, value):
    study, declarations, reports = _fixture()
    reports[0][field] = value
    _rehash(reports[0])
    with pytest.raises(NativeMaxwellBenchmarkError, match="scope or eligibility"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)


def test_same_mapping_source_cannot_pass_cases():
    study, declarations, reports = _fixture(same_source=True)
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    assert result["summary"]["sut_and_evaluator_assembly_sources_distinct"] is False
    assert result["summary"]["case_pass_count"] == 0


def test_cross_reassembly_detects_when_wrong_sut_maps_to_positive_geometry():
    study, declarations, reports = _fixture()
    case = study["operating_points"][0]["operating_point_id"]
    rows = {row["role"]: row for row in reports if row["operating_point_id"] == case}
    rows["sut_wrong_plus"]["s21"] = copy.deepcopy(rows["sut_correct_plus"]["s21"])
    _rehash(rows["sut_wrong_plus"])
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    first = next(row for row in result["cases"] if row["operating_point_id"] == case)
    assert first["cross_reassembly_wrong_sign_rejected"] is False
    assert first["case_pass"] is False


def test_report_mutation_even_when_self_rehashed_fails_semantic_replay():
    study, declarations, reports = _fixture()
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    forged = copy.deepcopy(result)
    forged["summary"]["case_pass_count"] = 0
    body = dict(forged)
    body.pop("report_sha256")
    forged["report_sha256"] = _sha(body)
    with pytest.raises(NativeMaxwellBenchmarkError, match="semantic replay"):
        replay_native_maxwell_reassembly(forged, study, declarations, reports)


def test_declaration_native_result_contamination_is_rejected():
    study, declarations, reports = _fixture()
    declarations["native_results_used_to_construct_declaration"] = True
    body = dict(declarations)
    body.pop("body_sha256")
    declarations["body_sha256"] = _sha(body)
    with pytest.raises(NativeMaxwellBenchmarkError, match="used native results"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)


def test_study_drift_is_rejected_before_scoring():
    study, declarations, reports = _fixture()
    study["frequencies_hz"][0] += 1.0
    with pytest.raises(NativeMaxwellBenchmarkError, match="preregistered"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)


def test_primary_policy_cannot_be_retuned_after_evidence():
    study, declarations, reports = _fixture()
    policy = dict(DEFAULT_POLICY)
    policy["maximum_tangent_relative_l2_error"] = 0.5
    with pytest.raises(NativeMaxwellBenchmarkError, match="preregistered policy"):
        evaluate_native_maxwell_reassembly(study, declarations, reports, policy=policy)


def test_duplicate_execution_or_artifact_identity_is_rejected():
    study, declarations, reports = _fixture()
    reports[1]["execution_id"] = reports[0]["execution_id"]
    _rehash(reports[1])
    with pytest.raises(NativeMaxwellBenchmarkError, match="execution IDs"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)

    study, declarations, reports = _fixture()
    reports[1]["artifact_manifest_sha256"] = reports[0]["artifact_manifest_sha256"]
    _rehash(reports[1])
    with pytest.raises(NativeMaxwellBenchmarkError, match="artifact manifests"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)


def test_role_local_source_switch_cannot_hide_shared_ancestry():
    study, declarations, reports = _fixture()
    one_sut = next(row for row in reports if row["role"] == "sut_correct_plus")
    one_sut["assembly_source_sha256"] = "c" * 64
    _rehash(one_sut)
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    assert result["summary"]["sut_and_evaluator_assembly_sources_distinct"] is False
    assert result["summary"]["case_pass_count"] == 0


def test_passivity_violation_fails_the_physical_case_gate():
    study, declarations, reports = _fixture()
    case_id = study["operating_points"][0]["operating_point_id"]
    row = next(
        item
        for item in reports
        if item["operating_point_id"] == case_id
        and item["role"] == "evaluator_nominal_a"
    )
    row["s11"] = _complex(np.full(5, 2.0 + 0.0j))
    _rehash(row)
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    case = next(
        item for item in result["cases"] if item["operating_point_id"] == case_id
    )
    assert case["finite_passive_output_gate_passed"] is False
    assert case["case_pass"] is False


def test_participant_semantic_metadata_cannot_be_retagged():
    study, declarations, reports = _fixture()
    declarations["declarations"][0]["family"] = "guide_width"
    body = dict(declarations)
    body.pop("body_sha256")
    declarations["body_sha256"] = _sha(body)
    with pytest.raises(NativeMaxwellBenchmarkError, match="semantic replay mismatch"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)


def test_sut_nominal_corruption_is_not_hidden_by_matching_endpoint():
    study, declarations, reports = _fixture()
    case_id = study["operating_points"][0]["operating_point_id"]
    row = next(
        item
        for item in reports
        if item["operating_point_id"] == case_id and item["role"] == "sut_nominal"
    )
    values = np.asarray(row["s21"]["real"]) + 1j * np.asarray(row["s21"]["imag"])
    row["s21"] = _complex(values * np.exp(0.1j))
    _rehash(row)
    result = evaluate_native_maxwell_reassembly(study, declarations, reports)
    case = next(
        item for item in result["cases"] if item["operating_point_id"] == case_id
    )
    assert case["sut_nominal_control_passed"] is False
    assert case["case_pass"] is False


def test_contradictory_extra_run_field_is_rejected():
    study, declarations, reports = _fixture()
    reports[0]["independent_evaluator_attestation"] = True
    _rehash(reports[0])
    with pytest.raises(NativeMaxwellBenchmarkError, match="fields are invalid"):
        evaluate_native_maxwell_reassembly(study, declarations, reports)
