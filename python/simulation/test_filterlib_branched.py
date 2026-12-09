"""Tests for arbitrary-topology coupling-matrix synthesis (Agent BRANCHED-CORE).

Fidelity: circuit-exact.  exact=True means the fitted coupling matrix
reproduces the synthesis polynomials' S-parameters to < 1e-6 max abs complex
error on a dense 1001-point check grid (under the pinned antiphase identity
S_cm == -S_poly, see filterlib.synthesis docstring).

Realizability findings baked into these tests (numbers from the scan):
  * extended_box_4 (bifurcated quadruplet) realizes the single asymmetric
    TZ [1.8] circuit-exact (~1e-14), consistent with the minimum path rule
    bound of 1 zero (shortest S-L path crosses 3 resonators).
  * parallel_3x2_6 (3-to-1 divider feeding three parallel 2-resonator
    branches) is exactly realizable (~1e-14) for [] (all-pole!),
    [1.6,-1.6], and [1.6,-1.6,2.5,-2.5] at N=6 RL=20 -- the multipath
    numerator cancellations needed for fewer than the generic 4 zeros are
    achievable.  Minimum-path bound: 4 zeros max (2 resonators on the
    shortest path).
  * Negative control: removing the S-1 edge from extended_box_4 leaves the
    source disconnected; best residual ~1.8 (no transmission possible), so
    the optimizer cannot cheat the template constraint.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest

from filterlib.synthesis import (generalized_chebyshev, transversal_matrix,
                                 rotate_to_folded)
from filterlib.response import cm_sparams, polys_sparams
from filterlib.branched import (TOPOLOGY_TEMPLATES, BranchedResult,
                                transversal_template, synthesize_topology,
                                topology_diagnostics, realizability_scan,
                                scan_table)


OMEGA = np.linspace(-3.0, 3.0, 601)


def _template_mask(edges, N):
    """Boolean allowed-nonzero mask (off-diagonal) from an edge set."""
    n = N + 2
    T = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        T[i, j] = T[j, i] = True
    for k in range(1, N + 1):
        T[k, k] = True                   # resonator diagonal always free
    return T

def _assert_template_compliance(M, template_name_or_edges, N):
    edges = (TOPOLOGY_TEMPLATES[template_name_or_edges]
             if isinstance(template_name_or_edges, str)
             else template_name_or_edges)
    T = _template_mask(edges, N)
    assert np.max(np.abs(M[~T])) < 1e-8, "coupling outside template"
    assert M[0, 0] == 0.0 and M[-1, -1] == 0.0   # M_SS = M_LL = 0

def _full_sparams(M, omega):
    """All four S-parameters (cm_sparams omits S12; reciprocity check)."""
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    W = np.zeros((n, n)); W[1:-1, 1:-1] = np.eye(n - 2)
    R = np.zeros((n, n)); R[0, 0] = R[-1, -1] = 1.0
    A = M[None] + omega[:, None, None] * W[None] - 1j * R[None]
    Ainv = np.linalg.inv(A)
    return {"S11": 1.0 + 2j * Ainv[:, 0, 0], "S21": -2j * Ainv[:, -1, 0],
            "S12": -2j * Ainv[:, 0, -1], "S22": 1.0 + 2j * Ainv[:, -1, -1]}


# ---------------------------------------------------------------- regression

def test_folded4_regression_matches_rotate_to_folded():
    """'folded_4' template reproduces the analytically-rotated folded matrix
    response circuit-exact (N=4, RL=22, zeros [1.8, -1.8])."""
    synth = generalized_chebyshev(4, 22.0, [1.8, -1.8])
    res = synthesize_topology(synth, "folded_4", n_starts=16, seed=0)
    assert isinstance(res, BranchedResult)
    assert res.exact and res.residual < 1e-6
    assert res.template_name == "folded_4"
    assert res.n_converged >= 1
    _assert_template_compliance(res.M, "folded_4", 4)
    # response identical to the closed-form folded reduction
    Mf = rotate_to_folded(transversal_matrix(synth))
    rf = cm_sparams(Mf, OMEGA)
    rb = cm_sparams(res.M, OMEGA)
    assert np.max(np.abs(rb["S11"] - rf["S11"])) < 1e-5
    assert np.max(np.abs(rb["S21"] - rf["S21"])) < 1e-5


def test_deterministic_given_seed():
    synth = generalized_chebyshev(4, 22.0, [1.8, -1.8])
    r1 = synthesize_topology(synth, "folded_4", n_starts=4, seed=7)
    r2 = synthesize_topology(synth, "folded_4", n_starts=4, seed=7)
    assert np.array_equal(r1.M, r2.M)
    assert r1.residual == r2.residual


# ----------------------------------------------------- extended box (branched)

def test_extended_box_asymmetric_zero():
    """extended_box_4 (two parallel 2-resonator paths 1-2-4 / 1-3-4) realizes
    the single asymmetric TZ [1.8] circuit-exact -- a topology no standard
    ladder/folded/CT/CQ synthesis produces."""
    synth = generalized_chebyshev(4, 22.0, [1.8])
    res = synthesize_topology(synth, "extended_box_4", n_starts=32, seed=0)
    assert res.exact and res.residual < 1e-6
    _assert_template_compliance(res.M, "extended_box_4", 4)
    assert np.max(np.abs(res.M - res.M.T)) == 0.0        # symmetric matrix

    sp = _full_sparams(res.M, OMEGA)
    # reciprocity: S12 == S21 (exactly, from matrix symmetry)
    assert np.max(np.abs(sp["S12"] - sp["S21"])) < 1e-12
    # unitarity (losslessness): |S11|^2 + |S21|^2 == 1
    err = np.abs(np.abs(sp["S11"]) ** 2 + np.abs(sp["S21"]) ** 2 - 1.0)
    assert np.max(err) < 1e-8
    # prescribed transmission zero present at omega = +1.8
    s21 = cm_sparams(res.M, np.array([1.8]))["S21"][0]
    db = 20.0 * np.log10(max(abs(s21), 1e-300))
    assert db < -80.0, f"S21(1.8) = {db:.1f} dB"
    # asymmetric response requires nonzero resonator self-couplings
    assert np.max(np.abs(np.diag(res.M)[1:-1])) > 1e-3
    # matches the polynomial ground truth (antiphase identity)
    rp = polys_sparams(synth, OMEGA)
    rm = cm_sparams(res.M, OMEGA)
    assert np.max(np.abs(rm["S11"] + rp["S11"])) < 1e-6
    assert np.max(np.abs(rm["S21"] + rp["S21"])) < 1e-6
    assert res.diagnostics["terminal"] == "circuit_exact"
    assert res.diagnostics["source_load_connected"] is True
    assert res.diagnostics["finite_zero_bound"] == 1
    assert res.diagnostics["minimum_path_condition_satisfied"] is True
    assert res.diagnostics["seed"] == 0
    assert res.diagnostics["starts_run"] >= 1
    assert res.diagnostics["best_verification_residual"] == res.residual


# --------------------------------------------- parallel 3x2 divider/combiner

def test_parallel_3x2_realizability():
    """parallel_3x2_6: source feeds 3 parallel 2-resonator branches that
    recombine at the load (N=6, RL=20).  Scan finding (numbers verified,
    seed=0): [], [1.6,-1.6] and [1.6,-1.6,2.5,-2.5] are ALL exactly
    realizable (best residuals ~2e-14 to ~4e-14) -- including the all-pole
    case, i.e. the three-path cancellation can push every would-be
    multipath zero to infinity.  Minimum-path bound: <= 4 finite TZs."""
    rows = realizability_scan(6, 20.0,
                              [[], [1.6, -1.6], [1.6, -1.6, 2.5, -2.5]],
                              ["parallel_3x2_6"], n_starts=48, seed=0)
    table = scan_table(rows)
    by_tz = {tuple(r["tx_zeros"]): r for r in rows}
    # both mandated cases are exactly realizable -- assert, not fallback
    assert by_tz[()]["exact"], f"all-pole not exact:\n{table}"
    assert by_tz[(1.6, -1.6)]["exact"], f"[1.6,-1.6] not exact:\n{table}"
    # generic-numerator 4-zero case as well
    assert by_tz[(1.6, -1.6, 2.5, -2.5)]["exact"], table
    for r in rows:
        assert r["residual"] < 1e-6
        assert r["min_path_bound"] == 4          # 2 resonators on shortest path
        assert r["n_converged"] >= 1
        assert any("minimum path rule" in line for line in r["design_log"])

    # spot-check the symmetric-pair case end to end: template compliance +
    # zeros actually present in the matrix response
    synth = generalized_chebyshev(6, 20.0, [1.6, -1.6])
    res = synthesize_topology(synth, "parallel_3x2_6", n_starts=48, seed=0)
    assert res.exact
    _assert_template_compliance(res.M, "parallel_3x2_6", 6)
    for w0 in (1.6, -1.6):
        s21 = cm_sparams(res.M, np.array([w0]))["S21"][0]
        assert 20.0 * np.log10(max(abs(s21), 1e-300)) < -80.0


# ------------------------------------------------------------ negative control

def test_negative_control_missing_source_coupling():
    """A template with no S-1 edge leaves the source disconnected: the
    optimizer must NOT be able to fake a fit (proves it cannot cheat the
    template constraint)."""
    synth = generalized_chebyshev(4, 22.0, [1.8])
    res = synthesize_topology(synth, "negative_disconnected_4", n_starts=8, seed=0)
    assert not res.exact
    assert res.template_name == "negative_disconnected_4"
    assert res.residual > 0.5                 # observed ~1.8; transmission = 0
    assert res.n_converged == 0
    assert any("disconnected" in line for line in res.design_log)
    assert res.diagnostics["terminal"] == "not_circuit_exact"
    assert res.diagnostics["source_load_connected"] is False
    assert res.diagnostics["minimum_path_condition_satisfied"] is False
    assert "source_and_load_disconnected" in res.diagnostics["failure_reasons"]
    assert "dense_response_residual_above_exact_tolerance" in res.diagnostics["failure_reasons"]


def test_topology_diagnostics_are_explicit_and_json_safe():
    import json

    good = topology_diagnostics("extended_box_4", 4, 1)
    assert good["component_count"] == 1
    assert good["shortest_path_resonators"] == 3
    assert good["finite_zero_bound"] == 1
    assert good["minimum_path_rule_scope"] == "necessary_not_sufficient"
    assert good["minimum_path_condition_satisfied"] is True
    assert json.loads(json.dumps(good)) == good

    over_bound = topology_diagnostics("extended_box_4", 4, 2)
    assert over_bound["source_load_connected"] is True
    assert over_bound["minimum_path_condition_satisfied"] is False

    negative = topology_diagnostics("negative_disconnected_4", 4, 1)
    assert negative["source_load_connected"] is False
    assert 0 in negative["isolated_nodes"]
    assert negative["finite_zero_bound"] is None


# ------------------------------------------------------------- transversal gen

def test_transversal_template_generated_for_any_n():
    for N in (2, 4, 6):
        edges = transversal_template(N)
        assert edges == frozenset({(0, k) for k in range(1, N + 1)}
                                  | {(k, N + 1) for k in range(1, N + 1)})
    assert (0, 5) in transversal_template(4, include_sl=True)
    assert TOPOLOGY_TEMPLATES["transversal_4"] == transversal_template(4)
    # 'transversal' resolves against synth.N and reproduces the closed form
    synth = generalized_chebyshev(4, 22.0, [1.8, -1.8])
    res = synthesize_topology(synth, "transversal", n_starts=16, seed=0)
    assert res.exact
    rt = cm_sparams(transversal_matrix(synth), OMEGA)
    rb = cm_sparams(res.M, OMEGA)
    assert np.max(np.abs(rb["S21"] - rt["S21"])) < 1e-5


# ---------------------------------------------------------------- fast solver

def test_batched_port_column_solver_matches_lapack():
    """The vectorized Gaussian-elimination port-column solver equals
    np.linalg.inv columns 0 and n-1 on random complex-symmetric batches."""
    from filterlib.branched import _solve_source_load_columns
    rng = np.random.default_rng(3)
    for n in (3, 6, 8):
        A = rng.normal(size=(37, n, n)) + 1j * rng.normal(size=(37, n, n))
        A = A + np.transpose(A, (0, 2, 1))              # complex symmetric
        A += 4.0 * np.eye(n)                            # well conditioned
        X = _solve_source_load_columns(A)
        Ainv = np.linalg.inv(A)
        assert np.max(np.abs(X[:, :, 0] - Ainv[:, :, 0])) < 1e-10
        assert np.max(np.abs(X[:, :, 1] - Ainv[:, :, -1])) < 1e-10


# ------------------------------------------------------------------ validation

def test_invalid_inputs_rejected():
    synth = generalized_chebyshev(4, 22.0, [1.8, -1.8])
    with pytest.raises(ValueError):
        synthesize_topology(synth, "no_such_template")
    with pytest.raises(ValueError):
        synthesize_topology(synth, frozenset({(0, 9)}))      # node out of range
    with pytest.raises(ValueError):
        synthesize_topology(synth, frozenset())              # no edges
    synth6 = generalized_chebyshev(6, 20.0, [])
    with pytest.raises(ValueError):
        synthesize_topology(synth6, "folded_4")              # order mismatch
    with pytest.raises(ValueError):
        synthesize_topology(synth, "folded_4",
                            f_weight=np.ones(10))            # wrong weight len
    with pytest.raises(ValueError):
        synthesize_topology(synth, "folded_4", n_starts=0)
    with pytest.raises(ValueError):
        synthesize_topology(synth, "folded_4", seed=1.5)
    with pytest.raises(ValueError):
        synthesize_topology(synth, "folded_4",
                            f_weight=np.full(241, np.nan))
    with pytest.raises(ValueError):
        synthesize_topology(synth, frozenset({(0, 0), (1, 5)}))


def test_f_weight_accepted():
    """Callable per-frequency weighting still reaches circuit-exact."""
    synth = generalized_chebyshev(4, 22.0, [1.8, -1.8])
    res = synthesize_topology(synth, "folded_4", n_starts=8, seed=0,
                              f_weight=lambda w: 1.0 + (np.abs(w) <= 1.0))
    assert res.exact
