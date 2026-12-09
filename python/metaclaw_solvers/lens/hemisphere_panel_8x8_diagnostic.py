"""Bounded vector scattering of an 8x8-patch contiguous 10 mm radome panel.

The 2.49 m hemispherical shell is locally tangent to within 2.5 um over this
5 mm panel, below either voxel pitch. The open finite panel retains edge
diffraction and is not a periodic/infinite-sheet transmission coefficient.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import psutil

from metaclaw_solvers.lens.pngf import C0
from metaclaw_solvers.lens.pngf_fft import accounting, lattice_from_mask, solve_uniform

FREQUENCY_HZ = 60e9
K = 2 * math.pi * FREQUENCY_HZ / C0
DESIGN_PITCH_M = C0 / FREQUENCY_HZ / 8
RADIUS_M = 2.49
PANEL_PATCHES = 8
WIDTH_M = PANEL_PATCHES * DESIGN_PITCH_M
THICKNESS_M = .010
EPSILON_R = 2.57 - .03855j
ANGLES_DEG = (0., 70.)
PROBES_M = np.array([[0., 0., .0105]] + [[x, 0., .012] for x in np.linspace(-.0025, .0025, 5)])
MEMORY_BUDGET_BYTES = 512 * 1024**2
RUN_TIMEOUT_SECONDS = 60


def wave(points):
    out = np.zeros((len(points), 3, len(ANGLES_DEG)), complex)
    for i, angle_deg in enumerate(ANGLES_DEG):
        angle = math.radians(angle_deg)
        out[:, 1, i] = np.exp(-1j * K * (math.sin(angle) * points[:, 0] + math.cos(angle) * points[:, 2]))
    return out


def one_case(nxy, nz):
    process = psutil.Process(os.getpid())
    dx, dz = WIDTH_M / nxy, THICKNESS_M / nz
    lattice = lattice_from_mask(np.ones((nxy, nxy, nz), bool),
                                [dx, dx, dz],
                                origin_m=[-WIDTH_M / 2 + dx / 2, -WIDTH_M / 2 + dx / 2, dz / 2],
                                permittivity=EPSILON_R)
    admitted = accounting(lattice, observation_count=len(PROBES_M), source_elements=2,
                          goal_count=1, states=1, observation_points=len(PROBES_M))
    if admitted["peak_bytes"] > MEMORY_BUDGET_BYTES:
        raise MemoryError(f"FFT PNGF accounted peak {admitted['peak_bytes']} exceeds declared budget {MEMORY_BUDGET_BYTES}")
    if admitted["peak_bytes"] * 2 > psutil.virtual_memory().available:
        raise MemoryError("Less than 2x accounted peak is currently available")
    started = time.perf_counter()
    deadline = started + RUN_TIMEOUT_SECONDS
    result = solve_uniform(lattice, EPSILON_R, wave(lattice.positions_m), PROBES_M,
                           wave(PROBES_M), candidate_id=f"8x8-panel-{nxy}x{nxy}x{nz}",
                           frequency_hz=FREQUENCY_HZ,
                           cancel=lambda: time.perf_counter() > deadline)
    done = time.perf_counter()
    ratio = result["total_fields"][:, 1, :] / result["background_fields"][:, 1, :]
    memory = process.memory_info()
    return {
        "shape": [nxy, nxy, nz], "voxel_count": lattice.count,
        "vector_unknown_count": 3 * lattice.count, "voxel_pitch_m": [dx, dx, dz],
        "accounted_peak_bytes": admitted["peak_bytes"],
        "material_cell_phase_rad": result["evidence"]["maximum_material_cell_phase"],
        "equation_residual": result["evidence"]["equation_residual"],
        "krylov": result["evidence"]["krylov"],
        "spectrum_bytes": result["evidence"]["green_spectrum_bytes"],
        "elapsed_seconds": done - started, "rss_bytes_after": memory.rss,
        "peak_working_set_bytes": getattr(memory, "peak_wset", None),
        "normalized_e_y": [[{"real": float(z.real), "imag": float(z.imag),
                             "amplitude": float(abs(z)), "phase_rad": float(np.angle(z))}
                            for z in row] for row in ratio],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the complete JSON result to this file")
    args = parser.parse_args()
    process = psutil.Process(os.getpid())
    started = time.perf_counter()
    cases = [one_case(24, 48), one_case(32, 64)]
    def values(case):
        return np.array([[complex(v["real"], v["imag"]) for v in row] for row in case["normalized_e_y"]])
    coarse, fine = map(values, cases)
    record = {
        "method": "vector dielectric discrete-dipole volume integral with FFT Green matvec and BiCGSTAB",
        "scope": "finite contiguous 8x8 design-patch panel; open edges; local tangent of 2.49 m hemisphere",
        "frequency_hz": FREQUENCY_HZ, "hemisphere_radius_m": RADIUS_M,
        "maximum_panel_curvature_sag_m": RADIUS_M - math.sqrt(RADIUS_M**2 - WIDTH_M**2 / 2),
        "design_patch_pitch_m": DESIGN_PITCH_M, "panel_width_m": WIDTH_M,
        "panel_thickness_m": THICKNESS_M,
        "relative_permittivity": {"real": EPSILON_R.real, "imag": EPSILON_R.imag},
        "angles_deg": ANGLES_DEG, "polarization": "TE E_y",
        "probes_m_from_inner_pole": PROBES_M.tolist(), "cases": cases,
        "max_absolute_complex_refinement_change": float(np.max(abs(coarse - fine))),
        "max_relative_complex_refinement_change": float(np.max(abs(coarse - fine) / np.maximum(abs(fine), 1e-12))),
        "total_wall_seconds": time.perf_counter() - started,
        "peak_working_set_bytes": getattr(process.memory_info(), "peak_wset", None),
    }
    rendered = json.dumps(record, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
