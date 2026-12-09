"""Strict selected Maxwell algebra; these tests are not RFIC physics evidence."""
from dataclasses import replace
from decimal import Decimal, localcontext
import struct

import numpy as np
import pytest
from scipy import sparse

from metaclaw_solvers.rfic_inverse.maxwell_solve import (
    MaxwellSolveFailure, SolvePolicy, coherent_observations, memory_plan,
    original_residual, port_network, read_native_operator, solve_selected,
    solve_selected_contained,
    operator_diagnostics,
    add_twofold_state, project_twofold, combine_twofold_states,
    load_twofold_result,
)


def csr(value):
    return sparse.csr_matrix(value, dtype=complex)


def policy(**changes):
    return replace(SolvePolicy(memory_budget_bytes=64 * 2**20, timeout_seconds=20,
                               restart=12, maximum_cycles=6, preconditioner_block_size=3), **changes)


def complex_problem(n=18):
    rng = np.random.default_rng(5101)
    a = np.diag(2 + np.arange(n) / n + 0.2j)
    a += np.diag(np.full(n - 1, -1.4 + .4j), 1)
    a += np.diag(np.full(n - 1, .07 - .02j), -1)
    a[0, -1], a[-1, 0] = .17 + .21j, -.31j
    b = rng.normal(size=(n, 4)) + 1j * rng.normal(size=(n, 4))
    # Shared block Arnoldi must handle duplicate sources and very different
    # magnitudes without silently treating a small source as converged.
    b[:, 1] = (2 + 3j) * b[:, 0]
    b[:, 2] *= 1e-12
    b[:, 3] *= 1e9
    c = rng.normal(size=(5, n)) + 1j * rng.normal(size=(5, n))
    return a, b, c


def test_complex_nonnormal_rank_deficient_rhs_and_individual_source_scales():
    a, b, c = complex_problem()
    result = solve_selected(csr(a), csr(b), csr(c), policy=policy(source_batch_size=4))
    expected = c @ np.linalg.solve(a, b)
    np.testing.assert_allclose(result["response"], expected, rtol=1e-9, atol=1e-22)
    report = result["diagnostics"]
    assert report["solver_completed"] and not report["physical_qualification"]
    assert not report["numerical_qualification"]  # a solve is not a refinement campaign
    assert report["maximum_original_relative_residual"] <= 1e-10
    assert len(report["source_batches"][0]["residual_history"][-1]) == 4
    assert not report["memory"]["full_inverse_formed"]


def test_streamed_batches_preserve_all_off_block_coupling():
    a, b, c = complex_problem()
    result = solve_selected(csr(a), csr(b), csr(c), policy=policy(source_batch_size=1))
    np.testing.assert_allclose(result["response"], c @ np.linalg.solve(a, b), rtol=1e-9, atol=1e-22)
    assert len(result["diagnostics"]["source_batches"]) == 4
    block_diagonal = sparse.block_diag([a[k:k + 3, k:k + 3] for k in range(0, len(a), 3)]).toarray()
    assert np.linalg.norm(result["response"] - c @ np.linalg.solve(block_diagonal, b)) > 1e8


def test_lossy_discrete_curl_curl_selected_response_and_geometric_perturbation():
    # Explicit 3-component discrete curl. This exercises indefinite complex
    # Maxwell algebra at a fixed nondimensional frequency, not a qualified mesh.
    derivative = np.array([[-1, 1, 0], [0, -1, 1], [1, 0, -1]], float)
    z = np.zeros_like(derivative)
    curl = np.block([[z, -derivative, derivative], [derivative, z, -derivative],
                     [-derivative, derivative, z]])
    mass = np.diag(np.linspace(.8, 1.5, 9) + .3j)
    a = curl.T @ curl - 1.7**2 * mass
    b = np.eye(9, dtype=complex)[:, [0, 3, 7]]
    c = np.vstack([b.T, np.eye(9, dtype=complex)[[2, 5]]])
    first = solve_selected(csr(a), csr(b), csr(c), policy=policy(restart=12))
    altered = a.copy()
    altered[4, 4] -= .25 + .03j
    second = solve_selected(csr(altered), csr(b), csr(c), policy=policy(restart=12))
    np.testing.assert_allclose(first["response"], c @ np.linalg.solve(a, b), atol=2e-11)
    np.testing.assert_allclose(second["response"], c @ np.linalg.solve(altered, b), atol=2e-11)
    assert np.max(abs(first["response"] - second["response"])) > 1e-4


def test_compensated_residual_keeps_exact_product_and_cancellation_terms():
    # Binary64 multiplication rounds (1+2^-27)*(1-2^-27) to 1. Product error
    # must survive checking against b=1 even when every summation is exact.
    a = np.array([[1e16, 1, -1e16], [0, 1 + 2**-27, 0], [0, 0, 2 + 3j]])
    x = np.array([[1, 1j], [1 - 2**-27, .1 - .3j], [1, .2 + .4j]])
    b = a @ x
    residual, _ = original_residual(csr(a), x, b, chunk_rows=1)
    with localcontext() as context:
        context.prec = 80
        expected = np.empty_like(x)
        for row in range(3):
            for col in range(2):
                real, imag = Decimal.from_float(float(b[row, col].real)), Decimal.from_float(float(b[row, col].imag))
                for index in range(3):
                    ar, ai = (Decimal.from_float(float(v)) for v in (a[row, index].real, a[row, index].imag))
                    xr, xi = (Decimal.from_float(float(v)) for v in (x[index, col].real, x[index, col].imag))
                    real -= ar * xr - ai * xi
                    imag -= ar * xi + ai * xr
                expected[row, col] = complex(float(real), float(imag))
    np.testing.assert_allclose(residual, expected, atol=1e-31, rtol=1e-14)
    assert residual[1, 0].real == 2**-54
    assert np.linalg.norm(residual) > .1


def test_original_residual_does_not_hide_small_column_failure_in_global_norm():
    a = csr(np.eye(2))
    b = np.array([[1e12, 1e-12], [0, 0]], complex)
    x = b.copy()
    x[1, 1] = 2e-22
    _, residuals = original_residual(a, x, b)
    assert residuals[0] == 0
    assert residuals[1] == pytest.approx(2e-10)
    assert residuals[1] > 1e-10


def test_unrepresentable_residual_products_do_not_become_false_zero_residuals():
    with pytest.raises(ValueError, match="underflow"):
        original_residual(csr([[1e-100]]), np.array([[1e-220]], complex), np.array([[1e-320]], complex))


@pytest.mark.parametrize("change", [dict(residual_tolerance=1.01e-10),
    dict(residual_tolerance=float("nan")), dict(memory_budget_bytes=True),
    dict(timeout_seconds=float("inf")), dict(restart=0), dict(source_batch_size=-1)])
def test_policy_cannot_relax_residual_or_use_unbounded_work(change):
    with pytest.raises(ValueError):
        policy(**change)


def test_failure_is_retained_and_no_partial_matrix_is_returned():
    a, b, c = complex_problem()
    with pytest.raises(MaxwellSolveFailure, match="strict tolerance") as failure:
        solve_selected(csr(a), csr(b), csr(c), policy=policy(restart=1, maximum_cycles=1,
                                                          preconditioner_block_size=1))
    report = failure.value.diagnostics
    assert not report["solver_completed"]
    assert report["source_batches"][0]["maximum_original_relative_residual"] > 1e-10
    assert report["source_batches"][0]["iterations"] == 1
    assert "response" not in report


def test_memory_is_rejected_before_any_factorization(monkeypatch):
    from metaclaw_solvers.rfic_inverse import maxwell_solve
    def forbidden(*args, **kwargs):
        raise AssertionError("Memory failure must precede local factor creation")
    monkeypatch.setattr(maxwell_solve.linalg, "lu_factor", forbidden)
    with pytest.raises(MaxwellSolveFailure, match="memory budget"):
        solve_selected(csr(np.eye(4)), csr(np.eye(4)), csr(np.eye(4)),
                       policy=policy(memory_budget_bytes=1024))


def test_selected_memory_scales_with_rhs_batch_not_all_source_states():
    a, b, c = complex_problem()
    first = memory_plan(csr(a), csr(b[:, :1]), csr(c), policy(source_batch_size=1))
    many = memory_plan(csr(a), csr(b), csr(c), policy(source_batch_size=1))
    assert not many["full_source_states_retained"]
    assert many["source_batch_size"] == first["source_batch_size"] == 1
    assert many["estimated_peak_bytes"] - first["estimated_peak_bytes"] < b.nbytes * 8


def test_zero_rhs_and_singular_preconditioner_fail_closed():
    with pytest.raises(MaxwellSolveFailure, match="nonzero norm"):
        solve_selected(csr(np.eye(3)), csr(np.zeros((3, 1))), csr(np.eye(3)), policy=policy())
    with pytest.raises(MaxwellSolveFailure, match="Singular block"):
        solve_selected(csr([[0, 1], [1, 0]]), csr(np.eye(2)), csr(np.eye(2)),
                       policy=policy(preconditioner_block_size=1))


def test_cancellation_and_deadline_retain_failure(monkeypatch):
    from metaclaw_solvers.rfic_inverse import maxwell_solve
    arguments = [csr(np.eye(3)), csr(np.eye(3)), csr(np.eye(3))]
    with pytest.raises(MaxwellSolveFailure, match="cancelled") as failure:
        solve_selected(*arguments, policy=policy(), cancel_check=lambda: True)
    assert failure.value.diagnostics["failure"]["type"] == "InterruptedError"
    times = iter([0, 21, 22])
    monkeypatch.setattr(maxwell_solve.time, "monotonic", lambda: next(times))
    with pytest.raises(MaxwellSolveFailure, match="deadline") as failure:
        solve_selected(*arguments, policy=policy())
    assert failure.value.diagnostics["failure"]["type"] == "TimeoutError"


def native_wire(tmp_path, *, nonzero_boundary=False, source_count=2):
    a = np.array([[2 + 1j, -.4], [.3j, 1.7],], complex)
    b = np.array([[1 + .2j, 2 - 1j, 0], [3j, .2, 0]], complex)
    c = np.array([[.7j, 1.8], [-2, .3j], [.2, .9]], complex)
    d = np.zeros((3, 3), complex)
    if nonzero_boundary:
        d[-1, -1] = 1
    augmented = csr(np.block([[a, b], [c, d]]))
    path = tmp_path / "native.apf"
    path.write_bytes(b"MCAPF001" + struct.pack("<QQQ", 5, augmented.nnz, 3)
        + augmented.indptr.astype("<i8").tobytes() + augmented.indices.astype("<i8").tobytes()
        + augmented.data.astype("<c16").tobytes() + np.arange(2, 5, dtype="<i8").tobytes())
    return path, a, b[:, :source_count], c


def test_native_export_feeds_exact_unmodified_selected_solver(tmp_path):
    path, a, b, c = native_wire(tmp_path)
    native = read_native_operator(path, source_count=2, memory_budget_bytes=2**20)
    for key, expected in (("operator", a), ("sources", b), ("observations", c)):
        np.testing.assert_array_equal(native[key].toarray(), expected)
    result = solve_selected(native["operator"], native["sources"], native["observations"], policy=policy())
    np.testing.assert_allclose(result["response"], c @ np.linalg.solve(a, b), atol=1e-13)
    assert not native["physical_qualification"]


def test_native_reader_rejects_omitted_sources_and_nonzero_boundary(tmp_path):
    path, *_ = native_wire(tmp_path)
    with pytest.raises(ValueError, match="source columns"):
        read_native_operator(path, source_count=1, memory_budget_bytes=2**20)
    native_wire(tmp_path, nonzero_boundary=True)
    with pytest.raises(ValueError, match="Schur boundary"):
        read_native_operator(path, source_count=2, memory_budget_bytes=2**20)


def test_native_reader_size_budget_and_truncated_input(tmp_path):
    path, *_ = native_wire(tmp_path)
    with pytest.raises(MemoryError):
        read_native_operator(path, source_count=2, memory_budget_bytes=128)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="length"):
        read_native_operator(path, source_count=2, memory_budget_bytes=2**20)


def test_multiport_actual_vi_recovers_nonreciprocal_s_and_rms_power():
    s = np.array([[.1j, .25 - .1j], [1.8 + .3j, -.2]], complex)
    excitation = np.array([[2 + .1j, .2j], [-.7, .8 - .4j]])
    outgoing = s @ excitation
    r = np.array([25, 75])[:, None]
    v = np.sqrt(r) * (excitation + outgoing)
    i = (excitation - outgoing) / np.sqrt(r)
    result = port_network(v, i, [25, 75])
    np.testing.assert_allclose(result["S"], s, atol=1e-14)
    np.testing.assert_allclose(result["accepted_power_W"],
                               np.sum(abs(excitation)**2 - abs(outgoing)**2, axis=0))
    assert result["power_identity_absolute_error_W"] < 1e-13
    assert not result["physical_port_qualification"]


def test_incomplete_ill_conditioned_or_complex_reference_ports_rejected():
    with pytest.raises(ValueError, match="Complete"):
        port_network(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError, match="ill-conditioned"):
        port_network(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="Real positive"):
        port_network(np.eye(2), np.eye(2), [50 + 1j, 50])


def test_coherent_field_coefficients_match_fresh_simultaneous_solve():
    a, b, c = complex_problem()
    b = b[:, [0, 2]]
    b[:, 1] *= 1e12
    basis = solve_selected(csr(a), csr(b), csr(c), policy=policy())["response"]
    incident = np.array([[1 + .3j, -.2j], [.1 + .2j, .4]], complex)
    desired = np.array([.03 + .04j, -.02 + .01j])
    fields = coherent_observations(basis, incident, desired)
    coefficients = np.linalg.solve(incident, desired)
    fresh = solve_selected(csr(a), csr((b @ coefficients)[:, None]), csr(c), policy=policy())
    np.testing.assert_allclose(fields["observations"], fresh["response"][:, 0], atol=2e-11)
    assert not fields["physical_field_qualification"]
    zero = coherent_observations(basis, incident, np.zeros(2))
    np.testing.assert_array_equal(zero["observations"], np.zeros(c.shape[0]))
    assert np.linalg.norm(fields["observations"] - basis @ desired) > 1e-2


def test_field_reconstruction_does_not_admit_rank_deficient_source_basis():
    with pytest.raises(ValueError, match="Ill-conditioned"):
        coherent_observations(np.ones((5, 2)), np.ones((2, 2)), np.ones(2))


def test_ilu_is_contained_and_preserves_the_unequilibrated_original_equation(tmp_path):
    a, b, c = complex_problem()
    # Units differ radically between rows and columns; the preconditioner can
    # equilibrate them, but the checked equation and observed response cannot.
    rows, columns = np.logspace(-3, 3, len(a)), np.logspace(-2, 2, len(a))
    a = rows[:, None] * a * columns[None, :]
    b = rows[:, None] * b
    p = policy(preconditioner="equilibrated_ilu", memory_budget_bytes=2**30)
    with pytest.raises(ValueError, match="contained"):
        solve_selected(csr(a), csr(b), csr(c), policy=p)
    result = solve_selected_contained(csr(a), csr(b), csr(c), policy=p, workdir=tmp_path / "contained")
    np.testing.assert_allclose(result["response"], c @ np.linalg.solve(a, b), rtol=1e-8, atol=1e-20)
    report = result["diagnostics"]
    assert report["owned_process_exited"] and report["solver_completed"]
    assert report["numerical_solve"]["maximum_original_relative_residual"] <= 1e-10
    assert report["numerical_solve"]["preconditioner"]["row_magnitude_max"] > 1e5
    assert not report["numerical_solve"]["preconditioner"]["operator_modified"]
    assert (tmp_path / "contained/process.yaml").is_file()


def test_contained_deadline_terminates_only_owned_worker_and_retains_receipt(tmp_path):
    arguments = [csr(np.eye(4))] * 3
    with pytest.raises(MaxwellSolveFailure, match="deadline") as failure:
        solve_selected_contained(*arguments,
            policy=policy(timeout_seconds=.02, preconditioner="equilibrated_ilu",
                          memory_budget_bytes=2**30), workdir=tmp_path / "timeout")
    assert failure.value.diagnostics["owned_process_exited"]
    assert not failure.value.diagnostics["solver_completed"]
    assert (tmp_path / "timeout/process.yaml").is_file()


def test_contained_cancel_does_not_start_a_child(tmp_path, monkeypatch):
    from metaclaw_solvers.rfic_inverse import maxwell_solve
    def forbidden(*args, **kwargs):
        raise AssertionError("Cancelled operation must not launch")
    monkeypatch.setattr(maxwell_solve.subprocess, "Popen", forbidden)
    with pytest.raises(MaxwellSolveFailure, match="cancelled") as failure:
        solve_selected_contained(*([csr(np.eye(3))] * 3),
            policy=policy(memory_budget_bytes=2**30), workdir=tmp_path / "cancel",
            cancel_check=lambda: True)
    assert failure.value.diagnostics["owned_process_exited"]


def test_operator_diagnostics_do_not_mislabel_scaling_as_condition_or_nullspace():
    diagnostics = operator_diagnostics(csr([[1e-12, 0], [3e5j, 2e3]]))
    assert diagnostics["nonzero_row_scale_ratio"] == 3e17
    assert diagnostics["zero_rows"] == diagnostics["zero_columns"] == 0
    assert not diagnostics["condition_number_estimated"]
    assert not diagnostics["gradient_nullspace_tested"]


def test_singular_ilu_preserves_failure_and_original_operator_diagnostics(tmp_path):
    with pytest.raises(MaxwellSolveFailure, match="singular") as failure:
        solve_selected_contained(csr([[1, 1], [1, 1]]), csr(np.eye(2)), csr(np.eye(2)),
            policy=policy(preconditioner="equilibrated_ilu", memory_budget_bytes=2**30),
            workdir=tmp_path / "singular")
    result = failure.value.diagnostics
    assert result["owned_process_exited"] and not result["solver_completed"]
    assert result["numerical_solve"]["operator"]["zero_rows"] == 0
    assert (tmp_path / "singular/iterations.yaml").is_file()


def test_twofold_state_retains_correction_below_high_ulp_and_projects_it():
    high = np.ones((2, 1), complex)
    low = np.zeros_like(high)
    correction = np.array([[2**-60 + 1j * 2**-59], [0]], complex)
    corrected_high, corrected_low = add_twofold_state(high, low, correction)
    assert corrected_high[0, 0].real == high[0, 0].real
    assert corrected_low[0, 0].real == 2**-60
    a = csr([[1e16, -1e16], [0, 1]])
    source = np.array([[1e16 * (2**-60 + 1j * 2**-59)], [1]], complex)
    residual, relative = original_residual(a, corrected_high, source, state_low=corrected_low)
    np.testing.assert_array_equal(residual, np.zeros_like(source))
    np.testing.assert_array_equal(relative, [0])
    np.testing.assert_array_equal(project_twofold(a, corrected_high, corrected_low), source)
    assert np.linalg.norm(a @ (corrected_high + corrected_low) - source) > 1e-3


def test_contained_twofold_refinement_repairs_rounding_floor_without_loosening_equation(tmp_path):
    a = csr([[1, 1], [1, 1 + 2**-27]])
    b = np.array([[.1 + .2j], [.3 - .4j]])
    warm = np.linalg.solve(a.toarray(), b)
    _, before = original_residual(a, warm, b)
    assert before[0] > 1e-10
    p = policy(preconditioner="equilibrated_lu_refinement", retain_states=True, memory_budget_bytes=2**30)
    path = tmp_path / "twofold"
    result = solve_selected_contained(a, csr(b), csr(np.eye(2)), policy=p, workdir=path, initial_state=warm)
    record = result["diagnostics"]["numerical_solve"]
    assert record["initial_state"] == "retained supplied complex128 state"
    assert record["maximum_original_relative_residual"] < 1e-20
    assert record["source_batches"][0]["high_only_relative_residual"][0] > 1e-10
    assert record["factorizations"] == 1 and record["refinement_rhs_blocks"] == 1
    hi = np.load(path / "state_high.npy")
    lo = np.load(path / "state_low.npy")
    with localcontext() as context:
        context.prec = 80
        error2 = Decimal(0)
        source2 = Decimal(0)
        for row in range(2):
            real, imag = (Decimal.from_float(float(v)) for v in (b[row, 0].real, b[row, 0].imag))
            source2 += real * real + imag * imag
            for col in range(2):
                coefficient = Decimal.from_float(float(a[row, col].real))
                real -= coefficient * (Decimal.from_float(float(hi[col, 0].real)) + Decimal.from_float(float(lo[col, 0].real)))
                imag -= coefficient * (Decimal.from_float(float(hi[col, 0].imag)) + Decimal.from_float(float(lo[col, 0].imag)))
            error2 += real * real + imag * imag
        independent = float((error2 / source2).sqrt())
    assert independent < 1e-20
    assert independent == pytest.approx(record["maximum_original_relative_residual"], abs=1e-30)


def test_direct_factor_fill_rejection_retains_actual_statistics(tmp_path):
    with pytest.raises(MaxwellSolveFailure, match="fill") as failure:
        solve_selected_contained(csr([[2, 1], [1, 2]]), csr(np.eye(2)), csr(np.eye(2)),
            policy=policy(preconditioner="equilibrated_lu_refinement", direct_fill_factor_limit=1,
                          memory_budget_bytes=2**30), workdir=tmp_path / "factor-limit")
    factor = failure.value.diagnostics["numerical_solve"]["preconditioner"]
    assert factor["factor_nnz"] == 6 and factor["actual_fill_factor"] == 1.5
    assert factor["fill_factor_limit"] == 1
    assert not failure.value.diagnostics["solver_completed"]


def test_fresh_mmd_lu_refinement_has_no_retained_native_state(tmp_path):
    a = csr([[2 + .2j, -1], [.5j, 1]])
    b = csr(np.eye(2))
    result = solve_selected_contained(a, b, b,
        policy=policy(preconditioner="equilibrated_lu_refinement", column_ordering="MMD_AT_PLUS_A",
                      memory_budget_bytes=2**30), workdir=tmp_path / "fresh")
    np.testing.assert_allclose(result["response"], np.linalg.solve(a.toarray(), np.eye(2)), atol=1e-14)
    assert result["diagnostics"]["numerical_solve"]["initial_state"] == "fresh sparse-LU solve"


def test_retained_twofold_round_trip_cannot_drop_low_state_or_high_only_projection(tmp_path):
    a = csr([[1, 1], [1, 1 + 2**-27]])
    b = np.array([[.1 + .2j], [.3 - .4j]])
    warm = np.linalg.solve(a.toarray(), b)
    path = tmp_path / "roundtrip"
    result = solve_selected_contained(a, csr(b), a,
        policy=policy(preconditioner="equilibrated_lu_refinement", retain_states=True,
                      memory_budget_bytes=2**30), workdir=path, initial_state=warm)
    assert result["state_artifacts"]["both_required"]
    loaded = load_twofold_result(path, memory_budget_bytes=64*2**20)
    assert loaded["pair_verified"] and not loaded["physical_qualification"]
    np.testing.assert_allclose(loaded["response"], b, atol=1e-15)
    low = np.load(path / "state_low.npy")
    np.save(path / "state_low.npy", np.zeros_like(low))
    with pytest.raises(ValueError, match="original Maxwell residual"):
        load_twofold_result(path, memory_budget_bytes=64*2**20)
    np.save(path / "state_low.npy", low)
    np.save(path / "response.npy", a @ np.load(path / "state_high.npy"))
    with pytest.raises(ValueError, match="twofold projection"):
        load_twofold_result(path, memory_budget_bytes=64*2**20)
    (path / "state_low.npy").unlink()
    with pytest.raises(ValueError, match="Both regular high and low"):
        load_twofold_result(path, memory_budget_bytes=64*2**20)


def test_coherent_twofold_complex_products_match_independent_decimal80():
    high=np.asarray([[1e16+2e16j,-1e16-2e16j],[.1+.3j,.2-.7j],[1e12-3j,-2e11+1j]])
    low=np.asarray([[1.+.25j,0.],[1e-18+.2e-18j,-3e-18j],[1e-6+2e-17j,2e-7j]])
    weights=np.asarray([[.1+.2j,.3-.7j],[.1+.2j,-.5+.2j]])
    actual_hi,actual_lo=combine_twofold_states(high,low,weights,chunk_rows=1)
    with localcontext() as ctx:
        ctx.prec=80
        d=lambda v:Decimal.from_float(float(v))
        for row in range(3):
            for column in range(2):
                er,ei=Decimal(0),Decimal(0)
                for source in range(2):
                    xr=d(high[row,source].real)+d(low[row,source].real)
                    xi=d(high[row,source].imag)+d(low[row,source].imag)
                    cr,ci=d(weights[source,column].real),d(weights[source,column].imag)
                    er+=xr*cr-xi*ci;ei+=xr*ci+xi*cr
                for component,expected in [('real',er),('imag',ei)]:
                    actual=d(getattr(actual_hi[row,column],component))+d(getattr(actual_lo[row,column],component))
                    assert abs(actual-expected)<=max(abs(expected),Decimal(1))*Decimal('1e-28')
    # The first row cancels its huge high components; the low component is physical state.
    assert abs(actual_hi[0,0]-(.05+.225j))<1e-15
    assert abs(((high+low)@weights)[0,0]-actual_hi[0,0])>.1


def test_coherent_twofold_zero_drive_is_exact_and_cancellable():
    high=np.ones((4,2),complex);low=np.full_like(high,1e-20)
    a,b=combine_twofold_states(high,low,np.zeros((2,1),complex))
    assert np.array_equal(a,np.zeros_like(a)) and np.array_equal(b,np.zeros_like(b))
    def stop():raise TimeoutError('cancelled')
    with pytest.raises(TimeoutError,match='cancelled'):
        combine_twofold_states(high,low,np.ones((2,1)),checkpoint=stop)


@pytest.mark.parametrize('high,low,weights',[(np.ones((0,2)),np.ones((0,2)),np.ones((2,1))),
    (np.ones((3,2)),np.ones((3,2)),np.ones((3,1))),
    (np.ones((3,2)),np.ones((3,2)),np.empty((2,0))),
    (np.ones((3,2)),np.full((3,2),np.nan),np.ones((2,1)))])
def test_coherent_twofold_rejects_incomplete_or_nonfinite_inputs(high,low,weights):
    with pytest.raises(ValueError):combine_twofold_states(high,low,weights)
