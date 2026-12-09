"""Discrete cyclic-system equivalence, not a continuum dome qualification."""
import numpy as np
import pytest

from metaclaw_solvers.lens.rotational import (
    CyclicAdmissionError,
    CyclicNumericalError,
    MAX_BLOCK_ENTRIES,
    MAX_SECTORS,
    MAX_WORKSPACE_BYTES,
    solve_cyclic,
)


def _assemble(block_row):
    """Independent direct assembly: deliberately no FFT or production helper."""
    count = len(block_row)
    return np.block([[block_row[(column - row) % count]
                      for column in range(count)] for row in range(count)])


def _example(count=7, dimension=3):
    rng = np.random.default_rng(249061)
    blocks = (rng.normal(size=(count, dimension, dimension))
              + 1j * rng.normal(size=(count, dimension, dimension))) * .03
    blocks[0] += 2 * np.eye(dimension)
    rhs = rng.normal(size=(count, dimension)) + 1j * rng.normal(size=(count, dimension))
    return blocks, rhs


@pytest.mark.parametrize("count,dimension", [(1, 1), (2, 3), (5, 2), (8, 4)])
def test_all_modes_match_independent_complex_dense_system(count, dimension):
    blocks, rhs = _example(count, dimension)
    original_blocks, original_rhs = blocks.copy(), rhs.copy()
    result = solve_cyclic(blocks, rhs)
    dense = _assemble(blocks)
    expected = np.linalg.solve(dense, rhs.ravel()).reshape(rhs.shape)
    assert np.linalg.norm(result.solution - expected) / np.linalg.norm(expected) < 1e-11
    direct_residual = np.linalg.norm(dense @ result.solution.ravel() - rhs.ravel()) / np.linalg.norm(rhs)
    assert direct_residual < 1e-11
    assert result.normalized_residual < 1e-11
    assert result.solved_modes == tuple(range(count))
    assert result.omitted_rhs_energy_fractions == (0.0,)
    assert not result.solution.flags.writeable
    assert not result.modal_solution.flags.writeable
    np.testing.assert_array_equal(blocks, original_blocks)
    np.testing.assert_array_equal(rhs, original_rhs)


def test_block_row_fourier_sign_with_a_nonzero_complex_harmonic():
    count, mode = 7, 2
    blocks = np.array([2+.1j, .3+.2j, -.1+.04j, .08-.2j, .15j, .11, -.2j])[:, None, None]
    exact = np.exp(2j * np.pi * mode * np.arange(count) / count)[:, None] * (1-.3j)
    rhs = (_assemble(blocks) @ exact.ravel()).reshape(exact.shape)
    result = solve_cyclic(blocks, rhs, modes=[mode])
    np.testing.assert_allclose(result.solution, exact, rtol=1e-11, atol=1e-13)
    assert result.solved_modes == (mode,)
    assert result.omitted_rhs_energy_fractions[0] < 1e-24
    # The first-column sign is genuinely a different problem in this fixture.
    wrong_eigenvalue = np.fft.fft(blocks, axis=0)[mode, 0, 0]
    assert abs(wrong_eigenvalue - sum(blocks[l, 0, 0] * np.exp(2j*np.pi*mode*l/count)
                                    for l in range(count))) > .1


def test_multiple_rhs_and_explicit_zero_rhs_do_not_mask_a_column():
    blocks, rhs = _example()
    excitations = np.stack([rhs, 2j * rhs, np.zeros_like(rhs)], axis=-1)
    result = solve_cyclic(blocks, excitations)
    expected = np.linalg.solve(_assemble(blocks), excitations.reshape(21, 3)).reshape(excitations.shape)
    np.testing.assert_allclose(result.solution, expected, rtol=1e-11, atol=1e-13)
    assert len(result.relative_residuals) == 3
    assert result.relative_residuals[2] == 0
    assert result.rhs_count == 3
    np.testing.assert_allclose(result.solution[..., 1], 2j * result.solution[..., 0], atol=1e-13)


def test_omission_is_checked_for_each_rhs_not_aggregate_energy():
    count = 8
    blocks = np.zeros((count, 1, 1), complex)
    blocks[0] = 1
    excitations = np.empty((count, 1, 2), complex)
    excitations[:, 0, 0] = 1e20  # Would hide the second RHS under a pooled check.
    excitations[:, 0, 1] = np.exp(2j * np.pi * np.arange(count) / count)
    with pytest.raises(CyclicAdmissionError, match="omit substantive RHS"):
        solve_cyclic(blocks, excitations, modes=[0])


def test_roundoff_scale_omission_is_reported_and_enters_full_residual():
    count = 8
    blocks = np.zeros((count, 1, 1))
    blocks[0] = 1
    rhs = (np.ones(count) + 1e-13 * np.exp(2j*np.pi*np.arange(count)/count))[:, None]
    result = solve_cyclic(blocks, rhs, modes=[0])
    assert 0 < result.omitted_rhs_energy_fractions[0] < 1e-24
    assert 5e-14 < result.normalized_residual < 2e-13
    direct_residual = np.linalg.norm(result.solution-rhs) / np.linalg.norm(rhs)
    assert result.normalized_residual == pytest.approx(direct_residual, rel=.01)
    with pytest.raises(CyclicAdmissionError, match="omit substantive RHS"):
        solve_cyclic(blocks, rhs, modes=[0], omitted_rhs_energy_tolerance=0)


def test_zero_forcing_and_omitted_singular_blocks_have_no_uniqueness_claim():
    blocks = np.ones((4, 1, 1))  # Only mode zero is invertible.
    with pytest.raises(CyclicNumericalError, match="modal block 1 is singular"):
        solve_cyclic(blocks, np.ones((4, 1)))
    particular = solve_cyclic(blocks, np.ones((4, 1)), modes=[0])
    np.testing.assert_allclose(particular.solution, .25)
    empty = solve_cyclic(blocks, np.zeros((4, 1)), modes=[])
    assert empty.solved_modes == ()
    assert empty.normalized_residual == 0
    np.testing.assert_array_equal(empty.solution, 0)


@pytest.mark.parametrize("modes", [[True], [1.0], [-1], [7], [1, 1], "all", np.array([False])])
def test_reject_invalid_or_ambiguous_mode_indices(modes):
    blocks, rhs = _example()
    with pytest.raises(CyclicAdmissionError, match="mode"):
        solve_cyclic(blocks, rhs, modes=modes)


@pytest.mark.parametrize("value", [True, -1., 1e-10, np.inf, np.nan, "0"])
def test_omission_tolerance_cannot_hide_substantive_modes(value):
    blocks, rhs = _example()
    with pytest.raises(CyclicAdmissionError, match="tolerance"):
        solve_cyclic(blocks, rhs, omitted_rhs_energy_tolerance=value)


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, MAX_WORKSPACE_BYTES+1])
def test_reject_invalid_memory_budget(value):
    blocks, rhs = _example()
    with pytest.raises(CyclicAdmissionError, match="memory"):
        solve_cyclic(blocks, rhs, memory_budget_bytes=value)


@pytest.mark.parametrize("which,value", [("blocks", np.nan), ("blocks", np.inf), ("rhs", -np.inf)])
def test_nonfinite_input_rejected(which, value):
    blocks, rhs = _example()
    (blocks if which == "blocks" else rhs).flat[0] = value
    with pytest.raises(CyclicAdmissionError, match="finite"):
        solve_cyclic(blocks, rhs)


def test_strict_shapes_and_numeric_array_types():
    blocks, rhs = _example()
    cases = [(blocks.tolist(), rhs), (blocks.astype(object), rhs),
             (blocks, rhs.astype(bool)), (blocks, rhs[:, :2]),
             (blocks[:, :, :2], rhs), (blocks, rhs[..., None, None]),
             (blocks, np.zeros((7, 3, 0))), (np.zeros((0, 3, 3)), np.zeros((0, 3)))]
    for operator, forcing in cases:
        with pytest.raises(CyclicAdmissionError):
            solve_cyclic(operator, forcing)


def test_resource_rejections_precede_fft_and_array_scan(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("large array scanned or FFT allocated before admission")
    monkeypatch.setattr(np, "isfinite", unexpected)
    monkeypatch.setattr(np.fft, "ifft", unexpected)
    # Broadcast views do not allocate their nominal large payloads.
    large = np.broadcast_to(np.zeros((1, 1, 1)), (MAX_SECTORS+1, 1, 1))
    with pytest.raises(CyclicAdmissionError, match="sector count"):
        solve_cyclic(large, np.broadcast_to(np.zeros((1, 1)), (MAX_SECTORS+1, 1)))
    too_many_blocks = np.broadcast_to(np.zeros((1, 1, 1)), (17, 256, 256))
    assert too_many_blocks.size > MAX_BLOCK_ENTRIES
    with pytest.raises(CyclicAdmissionError, match="coefficient count"):
        solve_cyclic(too_many_blocks, np.zeros((17, 256)))
    too_much_work = np.broadcast_to(np.zeros((1, 1, 1)), (5, 256, 256))
    with pytest.raises(CyclicAdmissionError, match="factorization work"):
        solve_cyclic(too_much_work, np.zeros((5, 256)))
    blocks, rhs = np.ones((2, 1, 1)), np.ones((2, 1))
    with pytest.raises(CyclicAdmissionError, match="workspace requires"):
        solve_cyclic(blocks, rhs, memory_budget_bytes=1)


def test_extreme_finite_values_fail_without_nonfinite_results():
    with pytest.raises(CyclicNumericalError):
        solve_cyclic(np.full((2, 1, 1), 1.5e308), np.ones((2, 1)))


def test_bad_numerical_solve_fails_full_system_residual(monkeypatch):
    blocks, rhs = _example()
    monkeypatch.setattr(np.linalg, "solve", lambda operator, forcing: np.zeros_like(forcing))
    with pytest.raises(CyclicNumericalError, match="full-system relative residual"):
        solve_cyclic(blocks, rhs)


def test_vector_ring_two_polarizations_reduce_to_plus_minus_one_modes():
    """A tiny C_12 point-dipole system, not a meshed dielectric dome.

    Independent assembly uses the full 36x36 Cartesian electric Green dyadic.
    The reducer sees only the first 3x3 block row in local cylindrical bases.
    Both transverse axial plane waves contain +/-1 azimuthal modes, not m=0.
    """
    from metaclaw_solvers.lens.pngf import C0, electric_dyadic

    count, frequency, radius = 12, 60e9, .001
    azimuth = 2*np.pi*np.arange(count)/count
    positions = np.column_stack((radius*np.cos(azimuth), radius*np.sin(azimuth), np.full(count, .0003)))
    rotations = np.array([[[np.cos(phi), -np.sin(phi), 0.],
                           [np.sin(phi), np.cos(phi), 0.], [0., 0., 1.]] for phi in azimuth])
    wavenumber = 2*np.pi*frequency/C0
    epsilon = 2.57-.03855j  # Identical assumed isotropic dipoles; no material characterization.
    alpha_static = 3 * (.0002**3) * (epsilon-1)/(epsilon+2)
    alpha = alpha_static / (1+1j*wavenumber**3*alpha_static/(6*np.pi))
    full_green = electric_dyadic(positions, positions, frequency, self_diagonal=True)
    cartesian_operator = np.eye(3*count) - alpha*full_green
    cartesian_rhs = np.tile(np.eye(3)[:, :2], (count, 1, 1)) * np.exp(-1j*wavenumber*positions[:, 2, None, None]) * alpha
    cartesian_reference = np.linalg.solve(cartesian_operator, cartesian_rhs.reshape(3*count, 2)).reshape(count, 3, 2)

    # Compute only the representative sector's nonself interactions for K.
    row_green = electric_dyadic(positions[:1], positions[1:], frequency).reshape(3, count-1, 3)
    block_row = np.empty((count, 3, 3), complex)
    block_row[0] = np.eye(3)
    for column in range(1, count):
        block_row[column] = -alpha * rotations[0].T @ row_green[:, column-1, :] @ rotations[column]
    local_rhs = np.einsum("nji,njk->nik", rotations, cartesian_rhs)

    # Establish rotational covariance of the ACTUAL independently built matrix.
    for row in range(count):
        for column in range(count):
            full_block = cartesian_operator[3*row:3*row+3, 3*column:3*column+3]
            local_block = rotations[row].T @ full_block @ rotations[column]
            np.testing.assert_allclose(local_block, block_row[(column-row) % count], rtol=1e-11, atol=1e-14)
    modal_rhs = np.fft.fft(local_rhs, axis=0, norm="ortho")
    active = tuple(mode for mode in range(count) if np.linalg.norm(modal_rhs[mode]) > 1e-12*np.linalg.norm(modal_rhs))
    assert active == (1, count-1)
    with pytest.raises(CyclicAdmissionError, match="omit substantive RHS"):
        solve_cyclic(block_row, local_rhs, modes=[0])

    reduced = solve_cyclic(block_row, local_rhs, modes=[1, count-1])
    cartesian_reconstructed = np.einsum("nij,njk->nik", rotations, reduced.solution)
    for excitation in range(2):
        relative_error = (np.linalg.norm(cartesian_reconstructed[..., excitation]-cartesian_reference[..., excitation])
                          / np.linalg.norm(cartesian_reference[..., excitation]))
        assert relative_error < 1e-11
    residual = (np.linalg.norm(cartesian_operator @ cartesian_reconstructed.reshape(3*count, 2)
                               - cartesian_rhs.reshape(3*count, 2)) / np.linalg.norm(cartesian_rhs))
    assert residual < 1e-11
    assert reduced.normalized_residual < 1e-11
    assert reduced.solved_modes == (1, 11)
    assert max(reduced.omitted_rhs_energy_fractions) < 1e-24
    all_modes = solve_cyclic(block_row, local_rhs)
    assert np.linalg.norm(all_modes.solution-reduced.solution)/np.linalg.norm(all_modes.solution) < 1e-11

    # A material/geometry asymmetry is not repaired or inferred by the API.
    perturbed = cartesian_operator.copy()
    perturbed[:3, :3] *= 1.1
    assert np.linalg.norm(perturbed @ cartesian_reconstructed.reshape(3*count, 2)
                          - cartesian_rhs.reshape(3*count, 2))/np.linalg.norm(cartesian_rhs) > .01
