"""Uniform-lattice FFT PNGF path: exactness against the dense route, independent references,
admission (uniform representability, memory, scene cell cap), cancellation and dispatch.
All solves are real; nothing is mocked. Tolerances are those declared in
tmp/lens-designer/working-size-20260922/protocol.yaml before the first run."""
from copy import deepcopy
import math
import tracemalloc

import numpy as np
import pytest

from metaclaw_solvers.lens import analytical, pngf, pngf_fft
from metaclaw_solvers.lens.pngf import (
    C0, EPS0, METHOD, LensPngfCache, PngfAdmissionError, evaluate_fields, preflight, prepare_bank, solve_volume,
)
from metaclaw_solvers.lens.pngf_fft import (
    METHOD_FFT, GreenSpectrum, PngfNumericalFailure, bicgstab, evaluate_fields_fft, lattice_from_mask,
    polarizability, preflight_fft, solve_uniform, uniform_voxelize_candidate,
)
from metaclaw_solvers.lens.test_pngf import plane, tiny_scene

EPS = 2.57 - .03855j
TOL_DIPOLE, TOL_SCATTER, TOL_TOTAL, TOL_BASIS = 1e-8, 1e-8, 1e-9, 1e-8


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cube_lattice(n=3, side=3e-4, eps=EPS, mask=None):
    pitch = side / n
    occupancy = np.ones((n, n, n), bool) if mask is None else mask
    return lattice_from_mask(occupancy, pitch, origin_m=(-side / 2 + pitch / 2,) * 3, permittivity=eps)


def independent_green(observers, sources, freq):
    """Independently expressed dipole field identity (retained completion protocol form)."""
    k = 2 * np.pi * freq / C0
    matrix = np.zeros((len(observers) * 3, len(sources) * 3), complex)
    for i, o in enumerate(observers):
        for j, s in enumerate(sources):
            d = o - s
            r = np.linalg.norm(d)
            if r == 0:
                continue
            n = d / r
            nn = np.outer(n, n)
            matrix[3 * i:3 * i + 3, 3 * j:3 * j + 3] = np.exp(-1j * k * r) / (4 * np.pi) * (
                k * k / r * (np.eye(3) - nn) + (1 / r**3 + 1j * k / r**2) * (3 * nn - np.eye(3)))
    return matrix


def independent_solve(positions, volume, eps, incident, freq):
    k = 2 * np.pi * freq / C0
    alpha = 1 / (1 / (3 * volume * (eps - 1) / (eps + 2)) + 1j * k**3 / (6 * np.pi))
    diagonal = np.repeat(np.broadcast_to(alpha, (len(positions),)), 3)
    interaction = independent_green(positions, positions, freq)
    return np.linalg.solve(np.eye(3 * len(positions)) - diagonal[:, None] * interaction, diagonal * incident.reshape(-1)).reshape(-1, 3)


def fft_scene(size=1.4e-3, thickness=2e-4, max_voxels=2000, memory_mb=512):
    """Dense-inadmissible (>384 cells) but uniform-representable scene: size/0.1mm squared x 2 layers."""
    spec, candidate = tiny_scene(True, True, "bistatic")
    spec["lenses"][0].update(size_m=[size, size])
    spec["solver"].update(max_voxels=max_voxels, domain_min_m=[-.004, -.004, .009], domain_max_m=[.004, .004, .012])
    spec["optimization"]["max_memory_mb"] = memory_mb
    candidate = deepcopy(candidate)
    candidate["id"] = f"physical-fft-{size:g}-{thickness:g}"
    candidate["lenses"][0].update(size_m=[size, size], thickness_m=[thickness])
    return spec, candidate


def test_fft_operator_equals_dense_green_matrix():
    lattice = cube_lattice(3)
    bank, _ = prepare_bank(lattice.positions_m, lattice.cell_volume_m3, 63e9, cache=LensPngfCache())
    rng = np.random.default_rng(7)
    x = rng.standard_normal((27, 3)) + 1j * rng.standard_normal((27, 3))
    reference = (bank.green @ x.reshape(-1)).reshape(27, 3)
    assert rel(GreenSpectrum(lattice, 63e9).apply(x), reference) < 1e-13
    # complex64 spectrum is qualified only as a reported alternative; complex128 stays the default.
    assert rel(GreenSpectrum(lattice, 63e9, dtype=np.complex64).apply(x), reference) < 1e-5
    # A rotated lattice keeps world-frame components: compare with the dense dyadic of the rotated centres.
    rotation = analytical.rotation_matrix([10., -20., 35.])
    rotated = lattice_from_mask(np.ones((2, 3, 2), bool), lattice.pitch_m, origin_m=(1e-4, -2e-4, 3e-4), permittivity=EPS, rotation=rotation)
    y = rng.standard_normal((rotated.count, 3)) + 1j * rng.standard_normal((rotated.count, 3))
    dense = pngf.electric_dyadic(rotated.positions_m, rotated.positions_m, 63e9, self_diagonal=True)
    assert rel(GreenSpectrum(rotated, 63e9).apply(y), (dense @ y.reshape(-1)).reshape(-1, 3)) < 1e-13


def test_fft_solve_matches_dense_on_identical_catalogue():
    lattice = cube_lattice(3)
    probes = np.array([[0., 0., .002], [.001, 0., .003], [-.0005, .0007, .0025]])
    first = plane(lattice.positions_m)
    incident = np.stack([first, np.roll(first, 1, axis=1) * (.3 - .8j)], axis=-1)
    background = np.stack([plane(probes), np.roll(plane(probes), 1, axis=1) * (.3 - .8j)], axis=-1)
    bank, _ = prepare_bank(lattice.positions_m, lattice.cell_volume_m3, 63e9, cache=LensPngfCache())
    dense = solve_volume(bank, EPS, incident, probes, background, candidate_id="dense-27", cache=LensPngfCache())
    fft = solve_uniform(lattice, EPS, incident, probes, background, candidate_id="fft-27", frequency_hz=63e9)
    assert rel(fft["reduced_dipoles"], dense["reduced_dipoles"]) < TOL_DIPOLE
    assert rel(fft["scattered_fields"], dense["scattered_fields"]) < TOL_SCATTER
    assert rel(fft["total_fields"], dense["total_fields"]) < TOL_TOTAL
    np.testing.assert_allclose(fft["total_fields"], fft["background_fields"] + fft["scattered_fields"], atol=1e-13)
    evidence = fft["evidence"]
    assert evidence["method"] == METHOD_FFT and evidence["candidate_id"] == "fft-27"
    assert evidence["equation_residual"] <= 1e-10 and evidence["voxel_count"] == 27 and evidence["source_columns"] == 2
    assert evidence["native_yee_preparation"] is False and evidence["continuum_validated"] is False
    assert evidence["phase_convention"] == "exp(+j omega t)" and evidence["limitations"]
    assert all(info["true_residual"] <= 1e-10 for info in evidence["krylov"])
    # Field-error implication of the declared tolerance on this case.
    k = 2 * np.pi * 63e9 / C0
    alpha = 3 * lattice.cell_volume_m3 * (EPS - 1) / (EPS + 2)
    scale = abs(1 / alpha + 1j * k**3 / (6 * np.pi))
    system = (bank.green - np.eye(81) * (1 / alpha + 1j * k**3 / (6 * np.pi))) / scale
    bound = float(np.linalg.cond(system)) * 2e-10
    assert rel(fft["reduced_dipoles"], dense["reduced_dipoles"]) < bound


def test_independent_numpy_assembly_and_dipole_volume_reference():
    from metaclaw_solvers.antenna.dipole_volume import solve_dipole_volume
    lattice = cube_lattice(2)
    probes = np.array([[0., 0., .002], [.001, 0., .003]])
    fft = solve_uniform(lattice, EPS, plane(lattice.positions_m), probes, plane(probes), candidate_id="fft-8", frequency_hz=63e9)
    direct = independent_solve(lattice.positions_m, lattice.cell_volume_m3, EPS, plane(lattice.positions_m), 63e9)
    assert rel(fft["reduced_dipoles"][..., 0], direct) < TOL_DIPOLE
    independent_total = plane(probes) + (independent_green(probes, lattice.positions_m, 63e9) @ direct.reshape(-1)).reshape(-1, 3)
    assert rel(fft["total_fields"][..., 0], independent_total) < TOL_TOTAL
    reference = solve_dipole_volume(lattice.positions_m, lattice.cell_volume_m3, EPS.conjugate(), 63e9)
    assert rel(fft["reduced_dipoles"][..., 0], reference.dipole_moments_cm.conjugate() / EPS0) < TOL_DIPOLE


def test_refinement_decreases_and_geometry_change_keeps_identity():
    probes = np.array([[0., 0., .002], [.001, 0., .003]])
    results = []
    for n in (2, 3, 4):
        lattice = cube_lattice(n)
        fft = solve_uniform(lattice, EPS, plane(lattice.positions_m), probes, plane(probes), candidate_id=f"cube-{n}", frequency_hz=63e9)
        bank, _ = prepare_bank(lattice.positions_m, lattice.cell_volume_m3, 63e9, cache=LensPngfCache())
        dense = solve_volume(bank, EPS, plane(lattice.positions_m), probes, plane(probes), candidate_id=f"dense-{n}", cache=LensPngfCache())
        assert rel(fft["total_fields"], dense["total_fields"]) < TOL_TOTAL
        results.append(fft)
    change = [rel(results[i + 1]["total_fields"], results[i]["total_fields"]) for i in (0, 1)]
    assert change[1] < change[0] and change[1] < .002
    # Remove the upper physical half: a changed volume, same declared candidate identity handling.
    mask = np.ones((4, 4, 4), bool)
    mask[:, :, 2:] = False
    half = cube_lattice(4, mask=mask)
    thinner = solve_uniform(half, EPS, plane(half.positions_m), probes, plane(probes), candidate_id="half-thickness", frequency_hz=63e9)
    assert np.linalg.norm(thinner["total_fields"] - results[2]["total_fields"]) > 1e-5
    assert rel(thinner["total_fields"], results[2]["total_fields"]) > 1e-8
    assert thinner["evidence"]["candidate_id"] == "half-thickness" and thinner["evidence"]["voxel_count"] == 32


def sphere_cross_sections_from_dipoles(lattice, reduced, incident, k, order):
    cosine, weights = np.polynomial.legendre.leggauss(order)
    phi = 2 * np.pi * np.arange(2 * order) / (2 * order)
    integrated = 0.
    for z, weight in zip(cosine, weights):
        radius = math.sqrt(max(0., 1 - z * z))
        directions = np.column_stack((radius * np.cos(phi), radius * np.sin(phi), np.full(2 * order, z)))
        coherent = np.exp(1j * k * (directions @ lattice.positions_m.T)) @ reduced
        transverse = coherent - directions * np.sum(directions * coherent, axis=1)[:, None]
        integrated += float(weight) * (2 * np.pi / (2 * order)) * float(np.sum(np.abs(transverse)**2))
    scattering = k**4 * integrated / (16 * np.pi**2)
    extinction = float(-k * np.imag(np.vdot(incident, reduced)))
    return scattering, extinction


def test_independent_mie_sphere_on_uniform_lattice():
    from metaclaw_solvers.antenna.mie_reference import sphere_cross_sections
    pitch, cells = 1e-5, 10
    grid = np.arange(-cells, cells + 1)
    mask = (grid[:, None, None]**2 + grid[None, :, None]**2 + grid[None, None, :]**2) <= cells**2
    lattice = lattice_from_mask(mask, pitch, origin_m=(-cells * pitch,) * 3, permittivity=EPS)
    effective_radius = np.cbrt(3 * lattice.count * pitch**3 / (4 * np.pi))
    k = 2 * np.pi * 63e9 / C0
    assert abs(k * effective_radius - .13) < .01
    incident = plane(lattice.positions_m)
    result = solve_uniform(lattice, EPS, incident, np.array([[0., 0., .002]]), plane(np.array([[0., 0., .002]])),
                           candidate_id="sphere", frequency_hz=63e9)
    reduced = result["reduced_dipoles"][..., 0]
    scattering, extinction = sphere_cross_sections_from_dipoles(lattice, reduced, incident, k, 24)
    scattering_fine, _ = sphere_cross_sections_from_dipoles(lattice, reduced, incident, k, 48)
    assert abs(scattering_fine / scattering - 1) < 1e-6
    exact = sphere_cross_sections(effective_radius, 63e9, EPS.conjugate())
    # Frozen small-sphere tolerances; volume-equivalent radius convention declared in protocol.yaml.
    assert abs(scattering / exact.scattering_m2 - 1) < .02
    assert abs(extinction / exact.extinction_m2 - 1) < .03
    assert extinction >= scattering > 0


def test_scene_evaluation_matches_dense_including_goal_basis():
    spec, candidate = tiny_scene(True, True, "bistatic")
    goal = np.asarray(spec["beams"][0]["goal"]["points_m"], float)
    probes = np.concatenate([np.array([[0., 0., .012], [.001, 0., .02]]), goal])
    dense = evaluate_fields(spec, candidate, probes, 63e9, spec["beams"][0], cache=LensPngfCache())
    assert dense["evidence"]["method"] == METHOD
    fft = evaluate_fields_fft(spec, candidate, probes, 63e9, spec["beams"][0], cache=LensPngfCache())
    assert fft["evidence"]["method"] == METHOD_FFT and fft["evidence"]["candidate_id"] == candidate["id"]
    assert fft["evidence"]["voxel_count"] == 72 and fft["evidence"]["equation_residual"] <= 1e-10
    for side in ("tx", "rx"):
        assert rel(fft[side], dense[side]) < TOL_TOTAL
        assert rel(fft["bare_" + side], dense["bare_" + side]) < 1e-12
        assert rel(fft["basis_" + side][2], dense["basis_" + side][2]) < TOL_BASIS
        assert np.isnan(fft["basis_" + side][:2]).all()
    assert fft["evidence"]["goal_rows_with_exact_basis"] == [2]
    assert fft["evidence"]["source_columns"] == 5 and fft["evidence"]["beam_weight_change_requires_resolve"]
    assert fft["evidence"]["preflight"]["admissible"]
    np.testing.assert_allclose(fft["evidence"]["voxel_geometry"]["selected_pitch_m"], [1e-4, 1e-4, 1e-4], rtol=1e-12)


def test_automatic_dispatch_when_dense_is_inadmissible_matches_independent_solve():
    spec, candidate = fft_scene()
    goal = np.asarray(spec["beams"][0]["goal"]["points_m"], float)
    probes = np.concatenate([np.array([[0., 0., .012], [.001, 0., .02]]), goal])
    admission = preflight(spec, candidate, observation_count=len(probes))
    assert admission["admissible"] and admission["method"] == METHOD_FFT and admission["voxel_count"] == 392
    assert "384" in admission["dense_rejection"]
    tracemalloc.start()
    result = evaluate_fields(spec, candidate, probes, 63e9, spec["beams"][0], cache=LensPngfCache())
    _, heap_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert result["evidence"]["method"] == METHOD_FFT and result["evidence"]["candidate_id"] == candidate["id"]
    account = admission["requirement"]
    assert heap_peak <= account["peak_bytes"] - account["terms"]["runtime_overhead_measured"] - account["terms"]["retained_records_all_states"]
    summary, _ = uniform_voxelize_candidate(spec, candidate)
    assert not summary.materialized and summary.count == 392
    lattice, _ = uniform_voxelize_candidate(spec, candidate, materialize=True)
    assert lattice.materialized and lattice.count == 392 and lattice.shape == summary.shape
    incident = analytical.source_fields(spec, "tx", spec["beams"][0], lattice.positions_m, 63e9)
    direct = independent_solve(lattice.positions_m, lattice.cell_volume_m3, lattice.permittivity[0], incident, 63e9)
    independent = analytical.source_fields(spec, "tx", spec["beams"][0], probes, 63e9) + (
        independent_green(probes, lattice.positions_m, 63e9) @ direct.reshape(-1)).reshape(-1, 3)
    assert rel(result["tx"], independent) < TOL_TOTAL
    assert np.linalg.norm(result["tx"] - result["bare_tx"]) > 1e-4


def test_non_uniform_thickness_keeps_dense_rejection_and_is_never_rounded():
    spec, candidate = fft_scene(thickness=2.5e-4)
    with pytest.raises(PngfAdmissionError, match="not an exact multiple"):
        uniform_voxelize_candidate(spec, candidate)
    admission = preflight(spec, candidate)
    assert not admission["admissible"] and admission["method"] == METHOD
    assert "384" in admission["reason"] and admission["uniform_grid_path"]["representable"] is False
    assert candidate["lenses"][0]["thickness_m"] == [2.5e-4]
    with pytest.raises(PngfAdmissionError, match="384"):
        evaluate_fields(spec, candidate, np.array([[0., 0., .02]]), 63e9, spec["beams"][0], cache=LensPngfCache())
    rotated_spec, rotated = fft_scene()
    rotated["lenses"].append(deepcopy(rotated["lenses"][0]))
    rotated["lenses"][1]["transform"] = {"position_m": [0, 0, .011], "rotation_deg": [0, 0, 30]}
    with pytest.raises(PngfAdmissionError, match="share one rotation"):
        uniform_voxelize_candidate(rotated_spec, rotated)


def test_memory_and_scene_cell_cap_fail_closed_with_exact_requirement():
    spec, candidate = fft_scene(memory_mb=1)
    admission = preflight(spec, candidate)
    assert not admission["admissible"] and admission["method"] == METHOD_FFT
    assert "whole-job requirement" in admission["reason"] and str(admission["requirement"]["peak_bytes"]) in admission["reason"]
    assert admission["requirement"]["peak_bytes"] > 1024**2 and admission["memory_budget_bytes"] == 1024**2
    with pytest.raises(PngfAdmissionError, match="whole-job requirement"):
        evaluate_fields(spec, candidate, np.array([[0., 0., .02]]), 63e9, spec["beams"][0], cache=LensPngfCache())
    capped_spec, capped = fft_scene(max_voxels=390)
    capped_admission = preflight(capped_spec, capped)
    assert not capped_admission["admissible"] and "solver.max_voxels 390" in capped_admission["reason"]
    assert capped_admission["voxel_count"] == 392


def test_cancellation_and_nonconvergence_fail_closed():
    spec, candidate = fft_scene()
    with pytest.raises(InterruptedError):
        evaluate_fields_fft(spec, candidate, np.array([[0., 0., .02]]), 63e9, spec["beams"][0], cancel=lambda: True)
    lattice = cube_lattice(3)
    alpha, _, _, _ = polarizability(lattice, EPS, 63e9)
    with pytest.raises(PngfNumericalFailure, match="declared tolerance"):
        bicgstab(GreenSpectrum(lattice, 63e9).apply, alpha, plane(lattice.positions_m), max_iterations=1, tolerance=1e-14)


def test_default_working_size_scene_is_rejected_with_exact_requirement():
    from metaclaw_core.lens_contract import default_scene
    spec = default_scene()
    candidate = analytical.compile_candidate(spec)
    admission = preflight(spec, candidate)
    assert not admission["admissible"] and admission["method"] == METHOD_FFT
    assert admission["voxel_count"] == 672760 and admission["lattice_shape"] == [176, 176, 41]
    assert admission["requirement"]["peak_bytes"] > admission["memory_budget_bytes"] == 512 * 1024**2
    assert "material/band bound" in admission["reason"] and "Uniform-grid FFT path not admitted" in admission["reason"]
    assert "solver.max_voxels 512" in admission["reason"] and admission["pitch_refined_below_request"]
    assert spec["lenses"][0]["size_m"] == [.04, .04] and spec["solver"]["voxel_size_m"] == .001
    with pytest.raises(PngfAdmissionError, match="Uniform-grid FFT path not admitted"):
        analytical.evaluate(spec, candidate, "pngf")
