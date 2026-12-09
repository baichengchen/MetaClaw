"""Reproduce a bounded vector Maxwell panel diagnostic for the 60 GHz dome.

The local tangent approximation drops under-voxel curvature of a 2.49 m dome.
Only one finite design patch is solved. The full dome is outside this model.
Run with ``python -m metaclaw_solvers.lens.hemisphere_panel_diagnostic --output FILE``.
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
from metaclaw_solvers.lens.pngf_fft import lattice_from_mask, solve_uniform

FREQUENCY_HZ = 60e9
K = 2 * math.pi * FREQUENCY_HZ / C0
PITCH_M = C0 / FREQUENCY_HZ / 8
RADIUS_M = 2.49
THICKNESS_M = .010
EPSILON_R = 2.57 - .03855j
ANGLES_DEG = (0., 70.)
PROBES_M = np.array([[0., 0., .0105], [0., 0., .012]])


def wave(points):
    out = np.zeros((len(points), 3, len(ANGLES_DEG)), complex)
    for i, angle_deg in enumerate(ANGLES_DEG):
        angle = math.radians(angle_deg)
        out[:, 1, i] = np.exp(-1j * K * (math.sin(angle) * points[:, 0] + math.cos(angle) * points[:, 2]))
    return out


def one_case(nxy, nz):
    process = psutil.Process(os.getpid())
    dx, dz = PITCH_M / nxy, THICKNESS_M / nz
    lattice = lattice_from_mask(np.ones((nxy, nxy, nz), bool),
                                [dx, dx, dz],
                                origin_m=[-PITCH_M / 2 + dx / 2, -PITCH_M / 2 + dx / 2, dz / 2],
                                permittivity=EPSILON_R)
    deadline = time.perf_counter() + 60
    started = time.perf_counter()
    result = solve_uniform(lattice, EPSILON_R, wave(lattice.positions_m), PROBES_M,
                           wave(PROBES_M), candidate_id=f"10mm-pole-{nxy}x{nxy}x{nz}",
                           frequency_hz=FREQUENCY_HZ,
                           cancel=lambda: time.perf_counter() > deadline)
    done = time.perf_counter()
    ratio = result["total_fields"][:, 1, :] / result["background_fields"][:, 1, :]
    return {
        "shape": [nxy, nxy, nz], "voxel_count": lattice.count,
        "vector_unknown_count": 3 * lattice.count, "voxel_pitch_m": [dx, dx, dz],
        "material_cell_phase_rad": result["evidence"]["maximum_material_cell_phase"],
        "equation_residual": result["evidence"]["equation_residual"],
        "krylov": result["evidence"]["krylov"],
        "spectrum_bytes": result["evidence"]["green_spectrum_bytes"],
        "elapsed_seconds": done - started, "rss_bytes_after": process.memory_info().rss,
        "peak_working_set_bytes": getattr(process.memory_info(), "peak_wset", None),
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
    cases = [one_case(3, 48), one_case(4, 64)]
    def values(case):
        return np.array([[complex(v["real"], v["imag"]) for v in row] for row in case["normalized_e_y"]])
    coarse, fine = map(values, cases)
    record = {
        "method": "vector dielectric discrete-dipole volume integral with FFT Green matvec and BiCGSTAB",
        "scope": "finite one-patch pole column using local tangent plane; not whole hemisphere",
        "frequency_hz": FREQUENCY_HZ, "hemisphere_radius_m": RADIUS_M,
        "maximum_pole_patch_curvature_sag_m": RADIUS_M - math.sqrt(RADIUS_M**2 - PITCH_M**2 / 2),
        "patch_width_m": PITCH_M, "column_thickness_m": THICKNESS_M,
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
