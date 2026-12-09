"""Production-contract tests for strict three-path coupling networks."""

from dataclasses import replace
from metaclaw_core import yaml_io
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import filterlib.branched as branched_module
from filterlib.branched import synthesize_topology
from filterlib.parallel_paths import (
    CrossCoupling,
    HYDRA6_FIXED_CROSS_COUPLINGS,
    HYDRA6_TX_ZEROS,
    ThreePathSynthesisError,
    cascade_negative_control,
    hydra6_initial_matrix,
    hydra6_spec,
    hydra6_topology,
    make_three_path_topology,
    strict_cascade_template,
    synthesize_hydra6,
    synthesize_three_path,
    three_path_sparameters,
)
from filterlib.synthesis import generalized_chebyshev


@pytest.fixture(scope="module")
def hydra_result():
    return synthesize_hydra6(n_starts=1, seed=0)


def test_hydra_graph_contract_is_strict_deterministic_and_yaml_safe():
    topology = hydra6_topology()
    assert hydra6_spec().technology == "lumped"
    assert topology.path_lengths == (2, 2, 2)
    assert topology.paths == ((1, 2), (3, 4), (5, 6))
    assert topology.source == 0 and topology.load == 7
    assert topology.node_labels == ("S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L")
    assert topology.base_edges == frozenset(
        {
            (0, 1), (1, 2), (2, 7),
            (0, 3), (3, 4), (4, 7),
            (0, 5), (5, 6), (6, 7),
        }
    )
    assert topology.cross_edges == frozenset({(2, 4), (2, 6), (4, 6)})
    assert topology.fixed_couplings == {
        coupling.nodes: coupling.value
        for coupling in HYDRA6_FIXED_CROSS_COUPLINGS
    }
    payload = topology.to_payload()
    assert payload["schema"] == "metaclaw.three-path-topology/2.0"
    assert payload["graph_invariants"]["source_degree_from_base_graph"] == 3
    assert payload["graph_invariants"]["load_degree_from_base_graph"] == 3
    assert len(payload["graph_sha256"]) == 64
    assert yaml_io.loads(yaml_io.dumps(payload)) == payload
    assert hydra6_topology().to_payload() == payload


@pytest.mark.parametrize(
    "lengths, message",
    [
        ((2, 2), "exactly three"),
        ((2, 2, 2, 2), "exactly three"),
        ((2, 0, 2), ">= 1"),
        ((2, True, 2), "must be an integer"),
        ((2, 1.5, 2), "must be an integer"),
    ],
)
def test_three_path_factory_rejects_invalid_lengths(lengths, message):
    with pytest.raises(ValueError, match=message):
        make_three_path_topology(lengths)


def test_three_path_factory_rejects_ambiguous_or_non_cross_edges():
    with pytest.raises(TypeError, match="CrossCoupling instance"):
        make_three_path_topology((2, 2, 2), [((2, 4), 0.2)])
    with pytest.raises(ValueError, match="duplicate undirected"):
        make_three_path_topology(
            (2, 2, 2),
            [CrossCoupling((2, 4)), CrossCoupling((4, 2))],
        )
    with pytest.raises(ValueError, match="different paths"):
        make_three_path_topology((2, 2, 2), [CrossCoupling((1, 2))])
    with pytest.raises(ValueError, match="resonator nodes"):
        make_three_path_topology((2, 2, 2), [CrossCoupling((0, 4))])
    with pytest.raises(ValueError, match="finite real"):
        CrossCoupling((2, 4), np.nan)
    with pytest.raises(ValueError, match="cannot have value zero"):
        CrossCoupling((2, 4), 0.0, required=True)


def test_public_topology_constructor_cannot_bypass_factory_invariants():
    valid = hydra6_topology()
    with pytest.raises(ValueError, match="source=0"):
        replace(valid, source=1)
    with pytest.raises(ValueError, match="deterministic contiguous"):
        replace(valid, paths=((1, 2), (3, 5), (4, 6)))
    with pytest.raises(ValueError, match="required divider"):
        replace(valid, base_edges=frozenset(set(valid.base_edges) - {(0, 1)}))
    bad_labels = list(valid.node_labels)
    bad_labels[1] = "S"
    with pytest.raises(ValueError, match="unique nonempty"):
        replace(valid, node_labels=tuple(bad_labels))


def test_pinned_hydra_synthesis_is_exact_active_and_evidenced(hydra_result):
    result = hydra_result
    assert result.exact and result.residual < 1e-6
    assert result.M.shape == (8, 8)
    assert np.array_equal(result.M, result.M.T)
    diagnostics = result.diagnostics
    assert diagnostics["fixed_coupling_count"] == 3
    assert diagnostics["free_edge_count"] == 9
    assert diagnostics["free_parameter_count"] == 15
    assert diagnostics["initial_matrix_provided"] is True
    assert len(diagnostics["initial_matrix_sha256"]) == 64
    assert diagnostics["matrix_checks"]["fixed_coupling_max_abs_error"] == 0.0
    assert diagnostics["matrix_checks"]["fixed_couplings_preserved"] is True
    assert diagnostics["three_path"]["all_required_edges_active"] is True
    assert diagnostics["three_path"]["three_paths_active"] is True
    assert diagnostics["start_diagnostics"][0]["initializer"] == "provided_initial_matrix"
    for record in diagnostics["fixed_coupling_readback"]:
        i, j = record["edge"]
        assert record["requested"] == record["readback"] == result.M[i, j]
        assert record["abs_error"] == 0.0
    payload = result.to_payload()
    assert payload["fidelity"] == {
        "circuit_response": "circuit_exact",
        "physical_mapping": "not_provided",
        "full_wave_validation": "not_run",
        "geometry_performance_claim": False,
    }
    assert payload["fit"]["circuit_exact"] is True
    assert len(payload["design_sha256"]) == 64
    yaml_io.dumps(payload)


def test_result_matrix_snapshot_is_read_only_and_evidence_cannot_go_stale(
    hydra_result,
):
    before = hydra_result.to_payload()
    assert hydra_result.M.flags.writeable is False
    assert hydra_result.fit.M.flags.writeable is False
    with pytest.raises(ValueError):
        hydra_result.M[2, 4] = 4.5
    with pytest.raises(ValueError):
        hydra_result.fit.M[4, 2] = 4.5
    with pytest.raises(ValueError):
        hydra_result.M.setflags(write=True)
    after = hydra_result.to_payload()
    assert after["design_sha256"] == before["design_sha256"]
    assert after["coupling_matrix"][2][4] == pytest.approx(0.2838156675243346)
    assert after["integrity"]["topology"]["fixed_coupling_max_abs_error"] == 0.0


def test_result_rejects_reassigned_nested_fit_matrix():
    result = synthesize_hydra6(n_starts=1)
    original = result.fit.M
    result.fit.M = np.array(original, copy=True)
    with pytest.raises(
        ValueError,
        match="fit.M no longer references its frozen snapshot",
    ):
        result.to_payload()


def test_caller_selected_alternate_pin_can_still_synthesize_exactly():
    """Arbitrary constraints are real inputs, not frozen unconstrained output."""
    topology = make_three_path_topology(
        (2, 2, 2),
        (
            CrossCoupling((2, 4), 0.30),
            CrossCoupling((2, 6), None),
            CrossCoupling((4, 6), None),
        ),
    )
    result = synthesize_three_path(
        hydra6_spec(), topology, n_starts=4, seed=0
    )
    assert result.exact and result.residual < 1e-6
    assert result.M[2, 4] == 0.30
    assert result.M[2, 4] != hydra6_initial_matrix()[2, 4]
    assert result.diagnostics["fixed_coupling_count"] == 1
    assert result.diagnostics["free_edge_count"] == 11
    assert result.diagnostics["fixed_coupling_readback"] == [
        {
            "edge": [2, 4],
            "requested": 0.30,
            "readback": 0.30,
            "abs_error": 0.0,
        }
    ]


def test_incompatible_caller_pins_fail_closed_with_retained_evidence():
    topology = make_three_path_topology(
        (2, 2, 2),
        (
            CrossCoupling((2, 4), 0.30),
            CrossCoupling((2, 6), -0.22),
            CrossCoupling((4, 6), -0.55),
        ),
    )
    with pytest.raises(ThreePathSynthesisError, match="failed closed") as caught:
        synthesize_three_path(hydra6_spec(), topology, n_starts=2, seed=0)
    retained = caught.value.result
    assert retained.exact is False
    assert retained.residual > 1e-3
    assert retained.diagnostics["fixed_coupling_count"] == 3
    assert retained.diagnostics["matrix_checks"]["fixed_couplings_preserved"] is True
    assert "dense_response_residual_above_exact_tolerance" in retained.diagnostics["failure_reasons"]


def test_collapsed_nonexact_candidate_is_retained_but_cannot_make_claims():
    topology = make_three_path_topology(
        (2, 2, 2),
        (CrossCoupling((1, 4), None),),
    )
    spec = hydra6_spec()
    with pytest.raises(ThreePathSynthesisError, match="failed closed") as caught:
        synthesize_three_path(spec, topology, n_starts=4, seed=0)

    retained = caught.value.result
    checks = retained.diagnostics["three_path_result_snapshot"]["topology_checks"]
    assert retained.exact is False
    assert retained.M.flags.writeable is False
    assert checks["topology_claim_valid"] is False
    assert checks["all_required_edges_active"] is False
    assert checks["inactive_required_edges"]
    assert "inactive_required_edges" in checks["claim_violations"]
    with pytest.raises(ValueError, match="collapses required topology edges"):
        retained.to_payload()
    with pytest.raises(ValueError, match="collapses required topology edges"):
        three_path_sparameters(
            retained,
            [spec.f0_hz - spec.bw_hz, spec.f0_hz + spec.bw_hz],
            spec.f0_hz,
            spec.bw_hz,
        )


def test_exact_response_with_collapsed_required_edge_is_retained_and_wrapped():
    topology = make_three_path_topology(
        (2, 2, 2),
        HYDRA6_FIXED_CROSS_COUPLINGS
        + (CrossCoupling((1, 3), None, required=True),),
    )
    with pytest.raises(ThreePathSynthesisError, match="failed closed") as caught:
        synthesize_three_path(
            hydra6_spec(),
            topology,
            n_starts=1,
            seed=0,
            initial_matrix=hydra6_initial_matrix(),
        )

    retained = caught.value.result
    checks = retained.diagnostics["three_path_result_snapshot"]["topology_checks"]
    assert retained.circuit_exact is True
    assert retained.exact is False
    assert retained.topology_claim_valid is False
    assert checks["inactive_required_edges"] == [[1, 3]]
    assert checks["topology_claim_valid"] is False
    with pytest.raises(ValueError, match=r"collapses required topology edges \[\(1, 3\)\]"):
        retained.to_payload()


def test_direct_solver_rejects_bad_pins_and_bad_initial_matrix():
    synth = generalized_chebyshev(6, 20.0, list(HYDRA6_TX_ZEROS))
    topology = hydra6_topology()
    with pytest.raises(ValueError, match="outside the selected topology"):
        synthesize_topology(
            synth, topology.edges, n_starts=1,
            fixed_couplings={(1, 4): 0.2},
        )
    with pytest.raises(ValueError, match="repeats undirected edge"):
        synthesize_topology(
            synth, topology.edges, n_starts=1,
            fixed_couplings={(2, 4): 0.2, (4, 2): 0.2},
        )
    with pytest.raises(ValueError, match="endpoints must be integers"):
        synthesize_topology(
            synth, topology.edges, n_starts=1,
            fixed_couplings={(True, 4): 0.2},
        )
    bad_seed = hydra6_initial_matrix()
    bad_seed[2, 4] += 0.01
    bad_seed[4, 2] += 0.01
    with pytest.raises(ValueError, match="does not match fixed value"):
        synthesize_three_path(
            hydra6_spec(), topology, n_starts=1, initial_matrix=bad_seed
        )
    leaking = hydra6_initial_matrix()
    leaking[1, 3] = leaking[3, 1] = 0.01
    with pytest.raises(ValueError, match="outside the selected topology"):
        synthesize_three_path(
            hydra6_spec(), topology, n_starts=1, initial_matrix=leaking
        )


@pytest.mark.parametrize("stop_on_exact", [True, False])
def test_solver_returns_candidate_with_best_dense_verification(
    monkeypatch, stop_on_exact
):
    """A lower fit-grid residual must not hide a later dense-grid exact fit."""
    synth = generalized_chebyshev(2, 20.0, [])
    template = frozenset({(0, 1), (1, 2), (2, 3)})
    calls = {"count": 0}

    def fake_least_squares(_fun, x0, **_kwargs):
        calls["count"] += 1
        marker = float(calls["count"])
        x = np.asarray(x0, dtype=float).copy()
        x[0] = marker
        fake_fun = np.zeros(4 * 241)
        fake_fun[0] = marker * 1e-9
        return SimpleNamespace(
            x=x,
            fun=fake_fun,
            success=True,
            status=1,
            nfev=1,
        )

    def fake_dense(matrix, _synth, _omega):
        return 1e-3 if matrix[0, 1] < 1.5 else 1e-9

    monkeypatch.setattr(branched_module, "least_squares", fake_least_squares)
    monkeypatch.setattr(branched_module, "_max_sdiff", fake_dense)
    result = synthesize_topology(
        synth, template, n_starts=2, seed=0, stop_on_exact=stop_on_exact
    )
    assert result.exact is True
    assert result.M[0, 1] == 2.0
    assert result.residual == 1e-9
    assert result.diagnostics["best_fit_residual"] == 1e-9
    assert result.diagnostics["returned_candidate_fit_residual"] == 2e-9
    assert result.diagnostics["starts_run"] == 2


def test_response_is_reciprocal_passive_and_hits_all_four_blockers(hydra_result):
    spec = hydra6_spec()
    f0 = spec.f0_hz
    bw = spec.bw_hz
    omega = np.asarray(spec.tx_zeros, dtype=float)
    blockers = (omega * bw + np.sqrt((omega * bw) ** 2 + 4.0 * f0 ** 2)) / 2.0
    frequencies = np.unique(
        np.concatenate((np.linspace(2.1e9, 2.85e9, 1001), blockers))
    )
    lossless = three_path_sparameters(
        hydra_result, frequencies, f0, bw
    )
    assert np.array_equal(lossless["S12"], lossless["S21"])
    assert lossless["diagnostics"]["reciprocity_max_abs_error"] == 0.0
    assert lossless["diagnostics"]["passive"] is True
    assert lossless["diagnostics"]["lossless_unitarity_max_abs_error"] < 1e-12
    assert lossless["full_wave_validated"] is False

    lossy_blockers = three_path_sparameters(
        hydra_result, np.sort(blockers), f0, bw, qu=600.0
    )
    blocker_db = 20.0 * np.log10(np.maximum(np.abs(lossy_blockers["S21"]), 1e-300))
    assert np.max(blocker_db) < -40.0
    assert lossy_blockers["diagnostics"]["passive"] is True
    assert lossy_blockers["diagnostics"]["max_scattering_singular_value"] < 1.0
    assert lossy_blockers["diagnostics"]["lossless_unitarity_max_abs_error"] is None


def test_response_validation_is_fail_closed(hydra_result):
    spec = hydra6_spec()
    frequencies = np.array([2.3e9, 2.4e9, 2.5e9])
    asymmetric = hydra_result.M.copy()
    asymmetric[1, 2] += 0.1
    with pytest.raises(ValueError, match="symmetric"):
        three_path_sparameters(asymmetric, frequencies, spec.f0_hz, spec.bw_hz)
    with pytest.raises(ValueError, match="strictly increasing"):
        three_path_sparameters(
            hydra_result, frequencies[::-1], spec.f0_hz, spec.bw_hz
        )
    with pytest.raises(ValueError, match="qu must be positive"):
        three_path_sparameters(
            hydra_result, frequencies, spec.f0_hz, spec.bw_hz, qu=0.0
        )

    leaking_matrix = np.array(hydra_result.M, copy=True)
    leaking_matrix[1, 3] = leaking_matrix[3, 1] = 0.01
    with pytest.raises(ValueError, match="off-template leakage"):
        three_path_sparameters(
            leaking_matrix,
            frequencies,
            spec.f0_hz,
            spec.bw_hz,
            topology=hydra_result.topology,
        )
    collapsed_matrix = np.array(hydra_result.M, copy=True)
    collapsed_matrix[0, 1] = collapsed_matrix[1, 0] = 0.0
    with pytest.raises(ValueError, match="collapses required"):
        three_path_sparameters(
            collapsed_matrix,
            frequencies,
            spec.f0_hz,
            spec.bw_hz,
            topology=hydra_result.topology,
        )
    bypass_matrix = np.array(hydra_result.M, copy=True)
    bypass_matrix[0, 7] = bypass_matrix[7, 0] = 0.01
    with pytest.raises(ValueError, match="direct source-load bypass"):
        three_path_sparameters(
            bypass_matrix,
            frequencies,
            spec.f0_hz,
            spec.bw_hz,
            topology=hydra_result.topology,
        )
    pin_mismatch = np.array(hydra_result.M, copy=True)
    pin_mismatch[2, 4] = pin_mismatch[4, 2] = 4.5
    with pytest.raises(ValueError, match="fixed pin"):
        three_path_sparameters(
            pin_mismatch,
            frequencies,
            spec.f0_hz,
            spec.bw_hz,
            topology=hydra_result.topology,
        )


def test_strict_equal_order_cascade_is_a_retained_negative_control():
    assert strict_cascade_template(6) == frozenset(
        (node, node + 1) for node in range(7)
    )
    result = cascade_negative_control(hydra6_spec(), n_starts=1, seed=0)
    assert result.exact is False
    assert result.residual > 0.1
    assert result.diagnostics["finite_zero_bound"] == 0
    assert result.diagnostics["requested_finite_zeros"] == 4
    assert result.diagnostics["minimum_path_condition_satisfied"] is False
    assert "requested_zeros_exceed_minimum_path_bound" in result.diagnostics["failure_reasons"]
    assert "dense_response_residual_above_exact_tolerance" in result.diagnostics["failure_reasons"]
