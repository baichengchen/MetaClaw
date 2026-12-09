from __future__ import annotations

from metaclaw_core.yaml_io import loads as yaml_loads
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import modules.comsol_certification as certification  # noqa: E402
from modules.comsol_certification import (  # noqa: E402
    BENCHMARK_ID,
    CERTIFICATION_SCOPE,
    CERTIFICATE_SCHEMA,
    CertificationInputError,
    ImmutableOutputError,
    LIMITATIONS,
    _evaluate_convergence,
    _evaluate_heat_field,
    _load_yaml_bounded,
    _normalize_solver_source,
    _parameter_map,
    _require_exact_keys,
    _resolve_regular_artifact,
    certify_campaign,
    verify_detached_sha256,
    write_immutable_yaml_bundle,
)


def _analytic_field() -> tuple[list[list[float]], list[float], list[float], list[list[int]]]:
    coordinates = [
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.1, 0.02, 0.0],
        [0.0, 0.02, 0.0],
    ]
    temperatures = [400.0, 300.0, 300.0, 400.0]
    imaginary = [0.0, 0.0, 0.0, 0.0]
    triangles = [[0, 1, 2], [0, 2, 3]]
    return coordinates, temperatures, imaginary, triangles


def _solver_source(level: int) -> str:
    return "\n".join(
        (
            'model.param().set("L", "0.10[m]", "Rectangle length");',
            'model.param().set("H", "0.02[m]", "Rectangle height");',
            'model.param().set("T_hot", "400[K]", "Hot");',
            'model.param().set("T_cold", "300[K]", "Cold");',
            '"thermalconductivity", new String[]{"238[W/(m*K)]"}',
            'model.physics().create("ht", "HeatTransfer", "geom1");',
            'feature("temp1").selection().set(new int[]{1});',
            'feature("temp2").selection().set(new int[]{4});',
            f'model.mesh("mesh1").autoMeshSize({level});',
            'model.study("std1").create("stat", "Stationary");',
            'model.study("std1").run();',
            'model.sol("sol1").isEmpty();',
        )
    )


def _convergence_levels() -> list[dict[str, float | int]]:
    return [
        {
            "mesh_level": 6,
            "triangle_count": 10,
            "vertex_count": 8,
            "degrees_of_freedom": 20,
            "area_mean_temperature_K": 350.0,
        },
        {
            "mesh_level": 5,
            "triangle_count": 20,
            "vertex_count": 14,
            "degrees_of_freedom": 40,
            "area_mean_temperature_K": 350.0 + 1.0e-12,
        },
        {
            "mesh_level": 4,
            "triangle_count": 40,
            "vertex_count": 25,
            "degrees_of_freedom": 80,
            "area_mean_temperature_K": 350.0 + 2.0e-12,
        },
    ]


def test_analytic_rectangle_passes_all_field_gates() -> None:
    metrics, failures = _evaluate_heat_field(*_analytic_field())

    assert failures == []
    assert metrics["domain_area_m2"] == pytest.approx(0.002, abs=1e-15)
    assert metrics["area_mean_temperature_K"] == pytest.approx(350.0, abs=1e-12)
    assert metrics["max_temperature_abs_error_K"] == 0.0
    assert metrics["boundary_temperature_abs_error_K"] == 0.0


def test_temperature_perturbation_is_rejected() -> None:
    coordinates, temperatures, imaginary, triangles = _analytic_field()
    temperatures[2] += 1.0e-3

    _, failures = _evaluate_heat_field(coordinates, temperatures, imaginary, triangles)

    assert any("maximum analytic temperature error" in item for item in failures)
    assert any("area-mean temperature error" in item for item in failures)


@pytest.mark.parametrize(
    ("mutator", "expected"),
    [
        (lambda c, t, i: i.__setitem__(1, 1e-3), "imaginary temperature"),
        (lambda c, t, i: c[1].__setitem__(0, 0.2), "outside the benchmark domain"),
        (lambda c, t, i: c[2].__setitem__(2, 0.1), "two-dimensional z=0 plane"),
        (lambda c, t, i: t.__setitem__(0, math.inf), "nonfinite value"),
    ],
)
def test_invalid_field_samples_fail_closed(mutator, expected: str) -> None:
    coordinates, temperatures, imaginary, triangles = _analytic_field()
    mutator(coordinates, temperatures, imaginary)

    _, failures = _evaluate_heat_field(coordinates, temperatures, imaginary, triangles)

    assert any(expected in item for item in failures)


def test_degenerate_and_incomplete_triangulation_is_rejected() -> None:
    coordinates, temperatures, imaginary, _ = _analytic_field()

    _, failures = _evaluate_heat_field(
        coordinates, temperatures, imaginary, [[0, 1, 1], [0, 1, 2]]
    )

    assert any("three distinct vertices" in item for item in failures)
    assert any("not referenced" in item for item in failures)
    assert any("domain area error" in item for item in failures)


def test_three_level_mesh_independence_passes_without_claiming_order() -> None:
    metrics, failures = _evaluate_convergence(_convergence_levels())

    assert failures == []
    assert metrics["mesh_independent_within_tolerance"] is True
    assert metrics["asymptotic_convergence_order_applicable"] is False
    assert metrics["asymptotic_convergence_order"] is None


def test_mesh_independence_requires_strict_refinement() -> None:
    levels = _convergence_levels()
    levels[2]["degrees_of_freedom"] = levels[1]["degrees_of_freedom"]

    _, failures = _evaluate_convergence(levels)

    assert "degrees_of_freedom must increase strictly from coarse to fine" in failures


def test_mesh_independence_rejects_excess_interlevel_delta() -> None:
    levels = _convergence_levels()
    levels[2]["area_mean_temperature_K"] = 350.1

    metrics, failures = _evaluate_convergence(levels)

    assert metrics["mesh_independent_within_tolerance"] is False
    assert any("above" in item for item in failures)


def test_mesh_independence_requires_exact_level_count_and_order() -> None:
    _, too_few = _evaluate_convergence(_convergence_levels()[:2])
    reversed_levels = list(reversed(_convergence_levels()))
    _, wrong_order = _evaluate_convergence(reversed_levels)

    assert too_few == ["mesh-independence sweep requires exactly three levels"]
    assert any("fixed coarse-to-fine sequence" in item for item in wrong_order)


def test_solver_source_normalizes_only_mesh_level_and_final_newline() -> None:
    normalized = [_normalize_solver_source(_solver_source(level), level) for level in (6, 5, 4)]

    assert normalized[0] == normalized[1] == normalized[2]
    assert normalized[0].endswith("\n")
    assert "__MESH_LEVEL__" in normalized[0]


def test_solver_source_rejects_wrong_or_multiple_mesh_levels() -> None:
    with pytest.raises(CertificationInputError, match="exactly autoMeshSize"):
        _normalize_solver_source(_solver_source(6), 5)
    with pytest.raises(CertificationInputError, match="exactly autoMeshSize"):
        _normalize_solver_source(_solver_source(6) + '\nmodel.mesh("mesh1").autoMeshSize(6);', 6)


def test_exported_parameters_require_exact_benchmark_bindings() -> None:
    parameters = [
        {"name": "verification_stage", "expression": "5"},
        {"name": "verification_run_id", "expression": "123"},
        {"name": "L", "expression": "0.10[m]"},
        {"name": "H", "expression": "0.02[m]"},
        {"name": "T_hot", "expression": "400[K]"},
        {"name": "T_cold", "expression": "300[K]"},
    ]

    assert _parameter_map(parameters)["verification_run_id"] == "123"
    parameters[2]["expression"] = "0.20[m]"
    with pytest.raises(CertificationInputError, match="does not match benchmark"):
        _parameter_map(parameters)


def test_exported_parameters_reject_duplicates_and_invalid_run_id() -> None:
    duplicate = [
        {"name": "verification_stage", "expression": "5"},
        {"name": "verification_stage", "expression": "5"},
    ]
    with pytest.raises(CertificationInputError, match="duplicate"):
        _parameter_map(duplicate)

    parameters = [
        {"name": "verification_stage", "expression": "5"},
        {"name": "verification_run_id", "expression": "not-a-run"},
        {"name": "L", "expression": "0.10[m]"},
        {"name": "H", "expression": "0.02[m]"},
        {"name": "T_hot", "expression": "400[K]"},
        {"name": "T_cold", "expression": "300[K]"},
    ]
    with pytest.raises(CertificationInputError, match="positive integer"):
        _parameter_map(parameters)


def test_exported_parameters_reject_unreviewed_additions() -> None:
    parameters = [
        {"name": "verification_stage", "expression": "5"},
        {"name": "verification_run_id", "expression": "123"},
        {"name": "L", "expression": "0.10[m]"},
        {"name": "H", "expression": "0.02[m]"},
        {"name": "T_hot", "expression": "400[K]"},
        {"name": "T_cold", "expression": "300[K]"},
        {"name": "unreviewed", "expression": "1"},
    ]

    with pytest.raises(CertificationInputError, match="parameter set differs"):
        _parameter_map(parameters)


def test_strict_yaml_rejects_duplicate_keys(tmp_path: Path) -> None:
    source = tmp_path / "duplicate.yaml"
    source.write_text('{"schema": 1, "schema": 2}', encoding="utf-8")

    with pytest.raises(CertificationInputError, match="Duplicate mapping key"):
        _load_yaml_bounded(source)


def test_exact_key_validation_rejects_missing_and_extra_fields() -> None:
    with pytest.raises(CertificationInputError, match="missing=.*b.*extra=.*c"):
        _require_exact_keys({"a": 1, "c": 2}, ("a", "b"), "fixture")


def test_relative_artifact_resolution_rejects_traversal(tmp_path: Path) -> None:
    (tmp_path / "inside.txt").write_text("ok", encoding="utf-8")

    assert _resolve_regular_artifact(tmp_path, "inside.txt", "fixture").is_file()
    with pytest.raises(CertificationInputError, match="normalized relative path"):
        _resolve_regular_artifact(tmp_path, "../outside.txt", "fixture")
    with pytest.raises(CertificationInputError, match="normalized relative path"):
        _resolve_regular_artifact(tmp_path, str((tmp_path / "inside.txt").resolve()), "fixture")


def test_relative_artifact_resolution_rejects_symlinks_when_supported(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("evidence", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not available to this test process")

    with pytest.raises(CertificationInputError, match="symlink"):
        _resolve_regular_artifact(tmp_path, "link.txt", "fixture")


def test_immutable_bundle_writes_and_verifies_detached_hash(tmp_path: Path) -> None:
    report = tmp_path / "report.yaml"
    digest = write_immutable_yaml_bundle(report, {"status": "ok", "value": 1})

    assert len(digest) == 64
    assert verify_detached_sha256(report) is True
    assert yaml_loads(report.read_text(encoding="utf-8"))["status"] == "ok"
    assert not (tmp_path / "report.yaml.lock").exists()


def test_immutable_bundle_refuses_overwrite_and_active_lock(tmp_path: Path) -> None:
    report = tmp_path / "report.yaml"
    write_immutable_yaml_bundle(report, {"status": "first"})
    with pytest.raises(ImmutableOutputError, match="overwrite"):
        write_immutable_yaml_bundle(report, {"status": "second"})

    locked = tmp_path / "locked.yaml"
    (tmp_path / "locked.yaml.lock").write_text("pid=1\n", encoding="ascii")
    with pytest.raises(ImmutableOutputError, match="lock already exists"):
        write_immutable_yaml_bundle(locked, {"status": "blocked"})


def test_immutable_bundle_does_not_clobber_a_racing_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "report.yaml"
    real_link = certification.os.link

    def racing_link(source, destination):
        destination = Path(destination)
        if destination == report and not destination.exists():
            destination.write_text("racing writer\n", encoding="utf-8")
        return real_link(source, destination)

    monkeypatch.setattr(certification.os, "link", racing_link)
    with pytest.raises(ImmutableOutputError, match="appeared during publication"):
        write_immutable_yaml_bundle(report, {"status": "must-not-overwrite"})

    assert report.read_text(encoding="utf-8") == "racing writer\n"


def test_detached_hash_fails_after_report_or_sidecar_tampering(tmp_path: Path) -> None:
    report = tmp_path / "report.yaml"
    write_immutable_yaml_bundle(report, {"status": "ok"})
    report.write_text('{"status":"tampered"}\n', encoding="utf-8")
    assert verify_detached_sha256(report) is False

    second = tmp_path / "second.yaml"
    write_immutable_yaml_bundle(second, {"status": "ok"})
    second.with_name("second.yaml.sha256").write_text("0" * 64 + "  second.yaml\n", encoding="ascii")
    assert verify_detached_sha256(second) is False


def test_malformed_campaign_emits_hash_bound_rejection_without_overclaim(tmp_path: Path) -> None:
    manifest = tmp_path / "campaign.manifest.yaml"
    manifest.write_text("{}\n", encoding="utf-8")
    certificate = tmp_path / "certificate.yaml"

    report = certify_campaign(manifest, certificate)

    assert report["schema"] == CERTIFICATE_SCHEMA
    assert report["status"] == "rejected"
    assert report["adapter_benchmark_certified"] is False
    assert report["arbitrary_customer_model_scientific_validity"] is False
    assert report["outcome_contract"]["scientific_success"] is False
    assert report["provenance_boundary"]["digitally_signed"] is False
    assert report["provenance_boundary"]["independent_license_checkout_attested"] is False
    assert verify_detached_sha256(certificate) is True


def test_scope_and_limitations_explicitly_exclude_arbitrary_models() -> None:
    assert BENCHMARK_ID == "steady-conduction-rectangle-linear-v1"
    assert CERTIFICATION_SCOPE.endswith("benchmark-only")
    assert any("arbitrary customer model" in limitation for limitation in LIMITATIONS)
