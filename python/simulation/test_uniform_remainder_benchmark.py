from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from metaclaw_core import yaml_io
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from scientific_compiler import uniform_remainder_benchmark as benchmark
from scientific_compiler import operator_observability_benchmark as baseline
from scientific_compiler.uniform_remainder_benchmark import (
    METHOD_IDS,
    PUBLIC_DEFAULT_INTEGRITY_KEY,
    UniformRemainderBenchmarkConfig,
    UniformRemainderBenchmarkError,
    _exact_minimum_cost_subset,
    _non_affine_stress_case,
    _validation_grid,
    replay_uniform_remainder_benchmark,
    run_uniform_remainder_benchmark,
    write_uniform_remainder_benchmark,
)


def _quick_config() -> UniformRemainderBenchmarkConfig:
    return UniformRemainderBenchmarkConfig(
        evaluation_seeds=(73,),
        primary_grid_size=9,
        primary_radius=0.01,
        validation_point_count=5,
        robustness_radii=(0.01,),
        robustness_noise_std_scales=(1.0,),
        robustness_grid_sizes=(9,),
        robustness_directions=("unseen_lower_inclusion",),
        maximum_parallel_workers=1,
    )


@pytest.fixture(scope="module")
def quick_report() -> dict:
    return run_uniform_remainder_benchmark(_quick_config())


def test_config_is_fixed_and_rejects_invalid_domains() -> None:
    identity = UniformRemainderBenchmarkConfig().public_identity()
    assert identity["evaluation_seeds"] == [73, 89, 101, 127, 149, 173]
    assert identity["angular_frequencies"] == [0.42, 0.58, 0.74]
    assert identity["validation_point_count"] == 121
    assert identity["hmac_key_scope"] == "public_default_reproducibility_key"
    assert identity["scope"] == (
        "finite_affine_A_only_sparse_scalar_te_mechanism_extension"
    )
    reconstructed = benchmark._config_from_identity(
        identity, evaluator_integrity_key=PUBLIC_DEFAULT_INTEGRITY_KEY
    )
    assert reconstructed.public_identity() == identity
    with pytest.raises(UniformRemainderBenchmarkError, match="odd"):
        UniformRemainderBenchmarkConfig(validation_point_count=120)
    with pytest.raises(UniformRemainderBenchmarkError, match="direction"):
        UniformRemainderBenchmarkConfig(primary_direction="made_up")
    with pytest.raises(UniformRemainderBenchmarkError, match="integrity"):
        UniformRemainderBenchmarkConfig(evaluator_integrity_key=b"short")
    with pytest.raises(UniformRemainderBenchmarkError, match="integer"):
        UniformRemainderBenchmarkConfig(primary_grid_size=9.5)  # type: ignore[arg-type]
    with pytest.raises(UniformRemainderBenchmarkError, match="integer"):
        UniformRemainderBenchmarkConfig(robustness_grid_sizes=(9.5,))  # type: ignore[arg-type]
    with pytest.raises(UniformRemainderBenchmarkError, match="seeds"):
        UniformRemainderBenchmarkConfig(evaluation_seeds=(True,))
    with pytest.raises(UniformRemainderBenchmarkError, match="parallel"):
        UniformRemainderBenchmarkConfig(maximum_parallel_workers=True)


def test_validation_grid_is_signed_fixed_and_contains_zero() -> None:
    values = _validation_grid(0.03, 121)
    assert values.shape == (121,)
    assert values[0] == -0.03
    assert values[-1] == 0.03
    assert values[60] == 0.0
    assert np.array_equal(values, -values[::-1])


def _selection_probe(
    probe_id: str, tangent: float, bounds: dict[str, float | None]
) -> dict:
    return {
        "probe_id": probe_id,
        "tangent_whitened_l2_at_radius": tangent,
        "methods": {
            method_id: {
                "certified": bounds[method_id] is not None,
                "uniform_whitened_l2_remainder_bound": bounds[method_id],
            }
            for method_id in METHOD_IDS
        },
    }


def test_exact_subset_enumeration_proves_catalog_minimum_and_fails_closed() -> None:
    probes = [
        _selection_probe(
            "frequency-0",
            4.0,
            {
                "global_state_neumann": 1.0,
                "output_moment_b1": 0.5,
                "output_moment_b2": 0.25,
            },
        ),
        _selection_probe(
            "frequency-1",
            2.0,
            {
                "global_state_neumann": 0.5,
                "output_moment_b1": 0.4,
                "output_moment_b2": 0.2,
            },
        ),
        _selection_probe(
            "frequency-2",
            1.0,
            {
                "global_state_neumann": 0.5,
                "output_moment_b1": None,
                "output_moment_b2": 0.1,
            },
        ),
    ]
    selected = _exact_minimum_cost_subset(
        probes, method_id="output_moment_b1", required_separation=3.29
    )
    assert selected["enumerated_nonempty_subset_count"] == 7
    assert selected["minimum_total_cost"] == 1.0
    assert selected["selected_probe_ids"] == ["frequency-0"]
    chosen = next(
        row for row in selected["subsets"] if row["probe_ids"] == ["frequency-0"]
    )
    assert (
        chosen["joint_tangent_whitened_l2_lower_rounding_guard"]
        <= chosen["joint_tangent_whitened_l2"]
    )
    assert (
        chosen["joint_uniform_remainder_bound_upper_rounding_guard"]
        >= chosen["joint_uniform_remainder_bound"]
    )
    assert (
        chosen["required_mahalanobis_separation_upper_rounding_guard"]
        > chosen["required_mahalanobis_separation"]
    )
    assert (
        next(row for row in selected["subsets"] if row["probe_ids"] == ["frequency-2"])[
            "eligible"
        ]
        is False
    )
    assert selected["floating_point_separation_gate_passed"] is True
    assert "certified" not in selected
    assert "signed endpoints" in selected["amplitude_scope"]


def test_separation_boundary_is_a_float_gate_not_a_certificate() -> None:
    probes = [
        _selection_probe(
            f"frequency-{index}",
            3.29 if index == 0 else 0.0,
            {method_id: 0.0 for method_id in METHOD_IDS},
        )
        for index in range(3)
    ]
    selected = _exact_minimum_cost_subset(
        probes, method_id="output_moment_b2", required_separation=3.29
    )
    assert selected["floating_point_separation_gate_passed"] is False
    assert selected["terminal"] == "insufficient_floating_point_separation"
    assert selected["selected_probe_ids"] == []
    assert "stored floating-point" in selected["proof_scope"]


def test_aggregate_cost_label_preserves_floating_point_gate_scope() -> None:
    family = {
        "minimum_cost_selection": {
            method_id: {
                "floating_point_separation_gate_passed": True,
                "minimum_total_cost": 1.0,
            }
            for method_id in METHOD_IDS
        },
        "probes": [
            {
                "operator_terminal": "certified",
                "methods": {
                    method_id: {"certified": False} for method_id in METHOD_IDS
                },
            }
        ],
        "operator_certified_probe_count": 1,
        "probe_count": 1,
    }
    spec = {
        "scenario_id": "pure-test",
        "axis": "primary",
        "axis_value": "fixed",
        "grid_size": 9,
        "direction": "unseen_lower_inclusion",
        "radius": 0.01,
        "noise_std_scale": 1.0,
    }
    aggregate = benchmark._aggregate_scenario(spec, [family])
    for method in aggregate["methods"].values():
        assert method["minimum_costs_for_floating_point_gate_passed_families"] == [1.0]
        assert "minimum_costs_for_certified_families" not in method


def test_affine_A_only_scope_rejects_source_or_observation_deltas() -> None:
    zero_a = sparse.csc_matrix((2, 2), dtype=np.complex128)
    zero_b = np.zeros(2, dtype=np.complex128)
    zero_c = sparse.csr_matrix((2, 2), dtype=np.complex128)
    accepted = benchmark._require_operator_only_perturbation(
        SimpleNamespace(delta_a=zero_a, delta_b=zero_b, delta_c=zero_c),
        state_dimension=2,
        output_dimension=2,
    )
    assert np.array_equal(accepted[1], zero_b)

    with pytest.raises(UniformRemainderBenchmarkError, match="delta_b=0"):
        benchmark._require_operator_only_perturbation(
            SimpleNamespace(
                delta_a=zero_a,
                delta_b=np.asarray([1.0, 0.0], dtype=np.complex128),
                delta_c=zero_c,
            ),
            state_dimension=2,
            output_dimension=2,
        )
    with pytest.raises(UniformRemainderBenchmarkError, match="delta_b=0"):
        benchmark._require_operator_only_perturbation(
            SimpleNamespace(
                delta_a=zero_a,
                delta_b=zero_b,
                delta_c=sparse.csr_matrix(
                    np.asarray([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
                ),
            ),
            state_dimension=2,
            output_dimension=2,
        )


def test_channel_binding_rejects_C_and_unequal_covariance_row_permutations() -> None:
    problem = baseline.build_sparse_te_problem(
        seed=73, grid_size=9, angular_frequency=0.42
    )
    system, _ = baseline._operator_compiler_inputs(
        problem,
        fault_ids=("unseen_lower_inclusion",),
        reassembly_epsilons=(0.0025, 0.005, 0.01),
        include_diagnostic=True,
    )
    covariance = benchmark._output_covariance_bundle(problem, 1.0)
    binding = benchmark._bind_output_channels(
        problem,
        system.observation_c,
        covariance,
        noise_std_scale=1.0,
    )
    assert binding["ordered_channel_ids"] == list(covariance.channel_ids)
    assert len(binding["channels"]) == system.observation_c.shape[0]

    permutation = np.asarray([3, 1, 2, 0, 4], dtype=int)
    assert covariance.matrix[0, 0] != covariance.matrix[3, 3]
    permuted_matrix = covariance.matrix[np.ix_(permutation, permutation)]
    coherently_rehashed_wrong_order = benchmark._OutputCovarianceBundle(
        matrix=permuted_matrix,
        channel_ids=covariance.channel_ids,
        channel_sources=covariance.channel_sources,
        matrix_sha256=benchmark._dense_complex_sha256(permuted_matrix),
        row_sha256s=tuple(
            benchmark._dense_complex_sha256(permuted_matrix[index : index + 1])
            for index in range(permuted_matrix.shape[0])
        ),
    )
    with pytest.raises(UniformRemainderBenchmarkError, match="covariance rows"):
        benchmark._bind_output_channels(
            problem,
            system.observation_c,
            coherently_rehashed_wrong_order,
            noise_std_scale=1.0,
        )

    with pytest.raises(UniformRemainderBenchmarkError, match="observation rows"):
        benchmark._bind_output_channels(
            problem,
            system.observation_c[permutation, :],
            covariance,
            noise_std_scale=1.0,
        )


def test_robustness_specs_are_disclosed_one_factor_at_a_time() -> None:
    config = UniformRemainderBenchmarkConfig()
    specs = benchmark._scenario_specs(config)
    assert len(specs) == 1 + 4 + 4 + 3 + 2
    for spec in specs:
        if spec["axis"] != "grid":
            assert spec["grid_size"] == config.primary_grid_size
        if spec["axis"] != "direction":
            assert spec["direction"] == config.primary_direction
        if spec["axis"] != "radius":
            assert spec["radius"] == config.primary_radius
        if spec["axis"] != "noise":
            assert spec["noise_std_scale"] == config.primary_noise_std_scale


def test_non_affine_stress_case_is_explicitly_unsupported() -> None:
    result = _non_affine_stress_case()
    assert result["terminal"] == "not_attempted_unsupported_non_affine_family"
    assert result["evaluation_executed"] is False
    assert result["certificate_emitted"] is False
    assert "quadratic" in result["requested_family"]


def test_quick_study_compares_three_bounds_and_uses_validation_only(
    quick_report: dict,
) -> None:
    primary = quick_report["results"]["primary"]
    assert primary["family_count"] == 1
    assert set(primary["methods"]) == set(METHOD_IDS)
    family = primary["families"][0]
    assert family["probe_count"] == 3
    for probe in family["probes"]:
        if probe["operator_terminal"] != "certified":
            assert all(
                method["certified"] is False for method in probe["methods"].values()
            )
            continue
        assert probe["interval_validation"]["point_count"] == 5
        assert (
            probe["interval_validation"]["role"]
            == "fixed_grid_validation_only_not_certificate_construction"
        )
        assert set(probe["methods"]) == set(METHOD_IDS)
        channel_contract = probe["output_channel_contract"]
        assert channel_contract["outputs"] == channel_contract["covariance_outputs"]
        assert len(set(channel_contract["outputs"])) == len(channel_contract["outputs"])
        channel_binding = probe["output_channel_binding"]
        assert channel_binding["ordered_channel_ids"] == channel_contract["outputs"]
        assert all(
            item["observation_row_sha256"] and item["covariance_row_sha256"]
            for item in channel_binding["channels"]
        )
        assert probe["methods"]["global_state_neumann"]["certified"] is True
        for method_id in ("output_moment_b1", "output_moment_b2"):
            method = probe["methods"][method_id]
            if method["certified"]:
                assert method["uniform_whitened_l2_remainder_bound"] >= 0
                validation = probe["interval_validation"]["methods"][method_id]
                assert validation["all_fixed_points_covered"] is True
    assert quick_report["claims"]["new_neumann_or_krylov_theorem_claimed"] is False
    assert quick_report["claims"]["affine_A_only_zero_delta_b_zero_delta_C_enforced"]
    assert (
        quick_report["claims"]["unsupported_non_affine_path_marked_out_of_scope"]
        is True
    )
    assert quick_report["claims"]["non_affine_rejection_execution_claimed"] is False
    assert quick_report["claims"]["maxwell_physics_certified"] is False
    assert (
        quick_report["results"]["stress_cases"]["non_affine"]["terminal"]
        == "not_attempted_unsupported_non_affine_family"
    )
    assert (
        quick_report["results"]["experimental_contract"]["robustness_design"]
        == "one_factor_at_a_time"
    )
    assert (
        quick_report["results"]["experimental_contract"]["joint_interactions_evaluated"]
        is False
    )


def test_report_hash_hmac_and_semantic_replay(quick_report: dict) -> None:
    replay = replay_uniform_remainder_benchmark(
        quick_report,
        trusted_integrity_keys={
            _quick_config().evaluator_key_id: PUBLIC_DEFAULT_INTEGRITY_KEY
        },
    )
    assert replay["valid"] is True
    assert replay["source_manifest_verified"] is True
    assert replay["runtime_manifest_verified"] is True
    assert replay["semantic_replay_verified"] is True
    assert replay["benchmark_definition_semantics_verified"] is True
    assert replay["claim_semantics_verified"] is True
    assert replay["limitation_semantics_verified"] is True

    alias_retag = copy.deepcopy(quick_report)
    alias_retag["integrity_envelope"]["evaluator_key_id"] = "retagged-key-alias"
    alias_semantic = {
        key: value for key, value in alias_retag.items() if key != "report_sha256"
    }
    alias_retag["report_sha256"] = benchmark._sha256_json(alias_semantic)
    with pytest.raises(UniformRemainderBenchmarkError, match="identities disagree"):
        replay_uniform_remainder_benchmark(
            alias_retag,
            trusted_integrity_keys={"retagged-key-alias": PUBLIC_DEFAULT_INTEGRITY_KEY},
        )

    tampered = copy.deepcopy(quick_report)
    tampered["claims"]["native_solver_evidence"] = True
    body = {
        key: value
        for key, value in tampered.items()
        if key not in {"integrity_envelope", "report_sha256"}
    }
    tampered["integrity_envelope"] = benchmark._attest(
        body,
        key_id=_quick_config().evaluator_key_id,
        key=PUBLIC_DEFAULT_INTEGRITY_KEY,
    )
    semantic = {key: value for key, value in tampered.items() if key != "report_sha256"}
    tampered["report_sha256"] = benchmark._sha256_json(semantic)
    with pytest.raises(UniformRemainderBenchmarkError, match="claims replay"):
        replay_uniform_remainder_benchmark(
            tampered,
            trusted_integrity_keys={
                _quick_config().evaluator_key_id: PUBLIC_DEFAULT_INTEGRITY_KEY
            },
        )


def test_run_fails_if_source_manifest_changes_during_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifests = iter(
        (
            {"schema": "test-source/1", "manifest_sha256": "a" * 64},
            {"schema": "test-source/1", "manifest_sha256": "b" * 64},
        )
    )
    stable_runtime = {
        "schema": "test-runtime/1",
        "runtime_manifest_sha256": "c" * 64,
    }
    monkeypatch.setattr(benchmark, "_source_manifest", lambda: next(manifests))
    monkeypatch.setattr(
        benchmark, "_runtime_manifest", lambda: copy.deepcopy(stable_runtime)
    )
    monkeypatch.setattr(benchmark, "_run_experiment_matrix", lambda config: {})
    with pytest.raises(UniformRemainderBenchmarkError, match="changed during"):
        benchmark.run_uniform_remainder_benchmark(_quick_config())


def test_atomic_writer_refuses_overwrite(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_report = {"schema": "test-report/1", "result": [1, 2, 3]}
    monkeypatch.setattr(
        benchmark,
        "run_uniform_remainder_benchmark",
        lambda config: copy.deepcopy(dummy_report),
    )
    output = tmp_path / "uniform.yaml"
    retained = write_uniform_remainder_benchmark(output, _quick_config())
    assert retained == dummy_report
    assert yaml_io.loads(output.read_text(encoding="utf-8")) == dummy_report
    assert not list(tmp_path.glob(".uniform.yaml.*.tmp"))
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_uniform_remainder_benchmark(output, _quick_config())

    racing_output = tmp_path / "racing.yaml"
    real_link = benchmark.os.link

    def create_racer_then_link(source, destination) -> None:
        Path(destination).write_bytes(b"racer-won\n")
        real_link(source, destination)

    monkeypatch.setattr(benchmark.os, "link", create_racer_then_link)
    with pytest.raises(FileExistsError):
        write_uniform_remainder_benchmark(racing_output, _quick_config())
    assert racing_output.read_bytes() == b"racer-won\n"
    assert not list(tmp_path.glob(".racing.yaml.*.tmp"))


def test_atomic_writer_uses_unique_owned_temps_for_concurrent_writers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_report = {"schema": "test-report/1", "result": [1, 2, 3]}
    monkeypatch.setattr(
        benchmark,
        "run_uniform_remainder_benchmark",
        lambda config: copy.deepcopy(dummy_report),
    )
    output = tmp_path / "concurrent.yaml"
    real_mkstemp = benchmark.tempfile.mkstemp
    barrier = threading.Barrier(2)
    temporary_names: list[str] = []
    names_lock = threading.Lock()

    def synchronized_mkstemp(*args, **kwargs):
        descriptor, name = real_mkstemp(*args, **kwargs)
        with names_lock:
            temporary_names.append(name)
        barrier.wait(timeout=5)
        return descriptor, name

    monkeypatch.setattr(benchmark.tempfile, "mkstemp", synchronized_mkstemp)

    def attempt_write():
        try:
            return write_uniform_remainder_benchmark(output, _quick_config())
        except FileExistsError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: attempt_write(), range(2)))

    assert len(set(temporary_names)) == 2
    assert sum(isinstance(item, dict) for item in outcomes) == 1
    assert sum(isinstance(item, FileExistsError) for item in outcomes) == 1
    assert yaml_io.loads(output.read_text(encoding="utf-8")) == dummy_report
    assert not list(tmp_path.glob(".concurrent.yaml.*.tmp"))
