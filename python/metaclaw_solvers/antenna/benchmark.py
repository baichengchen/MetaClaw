"""Create-only, reproducible DDA-versus-Mie sphere benchmark; no antenna claim."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from metaclaw_core import yaml_io
import math
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import time

import numpy as np
import scipy

from . import dipole_volume, mie_reference
from .dipole_volume import solve_dipole_volume
from .mie_reference import SPEED_OF_LIGHT_M_S, sphere_cross_sections


SCHEMA = "metaclaw.dielectric_sphere_benchmark/1.0"
STORAGE_SCHEMA = "metaclaw.dielectric-sphere-benchmark-storage/2"
# Acceptance is deliberately scoped to these small, weak-contrast spheres.
# It is not the accuracy target for antennas, fields, or arbitrary dielectrics.
FINE_CROSS_SECTION_RELATIVE_LIMIT = .15
POWER_BALANCE_RELATIVE_LIMIT = 1e-7
RESIDUAL_LIMIT = 1e-10
LEVELS = (2, 4, 8)
SOURCE_PATHS = {
    "benchmark.py": Path(__file__),
    "dipole_volume.py": Path(dipole_volume.__file__),
    "mie_reference.py": Path(mie_reference.__file__),
    "metaclaw_core/yaml_io.py": Path(yaml_io.__file__),
}
SOURCE_FILES = tuple(SOURCE_PATHS)
IMPORTED_SOURCE_SHA256 = {
    "benchmark.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "dipole_volume.py": dipole_volume.IMPORTED_SOURCE_SHA256,
    "mie_reference.py": mie_reference.IMPORTED_SOURCE_SHA256,
    "metaclaw_core/yaml_io.py": hashlib.sha256(Path(yaml_io.__file__).read_bytes()).hexdigest(),
}


def sphere_voxels(radius_m: float, cells_across_diameter: int) -> tuple[np.ndarray, float]:
    """Center-inside cubes on a bounded grid, all centered on the same sphere.

    The default 2/4/8 grids share domain boundaries and have nested cells.
    Cubes approximate the sphere: their volume error is retained, not hidden
    by comparing with a different equivalent-volume sphere.
    """
    if isinstance(radius_m, bool) or not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius must be positive and finite")
    if type(cells_across_diameter) is not int or cells_across_diameter not in LEVELS:
        raise ValueError("bounded benchmark supports only 2, 4, or 8 cells across diameter")
    count = cells_across_diameter
    spacing = 2 * radius_m / count
    volume = spacing * spacing * spacing
    if not math.isfinite(volume) or volume < sys.float_info.min:
        raise ValueError("cell volume is outside the representable numerical domain")
    # Decide containment before SI scaling; squaring microscopic coordinates
    # can underflow and wrongly admit every cube in the bounding box.
    grid = (np.arange(count) + .5) * 2 / count - 1
    coordinates = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    points = coordinates[np.sum(coordinates**2, axis=1) <= 1] * radius_m
    return points, volume


def _yaml_bytes(document: dict) -> bytes:
    return yaml_io.dumps({"storage_schema": STORAGE_SCHEMA, "encoding": "yaml-v2", "payload": document}, sort_keys=True).encode("utf-8")


def _hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _new_file(root: Path, relative: str, payload: bytes) -> dict:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": relative, "sha256": _hash(payload), "byte_length": len(payload)}


def _verify_artifacts(root: Path, artifacts: list[dict]) -> None:
    """Reopen all retained bytes before final admission; hashes are not trust."""
    names: set[str] = set()
    for record in artifacts:
        relative = record["path"]
        name = PurePosixPath(relative)
        if (not isinstance(relative, str) or name.is_absolute() or ".." in name.parts
                or "\\" in relative or ":" in relative or str(name) != relative
                or relative.casefold() in names):
            raise RuntimeError("benchmark artifact roster contains an unsafe or duplicate path")
        names.add(relative.casefold())
        target = root.joinpath(*name.parts)
        for item in (target, *target.parents):
            if item == root.parent:
                break
            state = item.lstat()
            if item.is_symlink() or getattr(state, "st_file_attributes", 0) & 0x400:
                raise RuntimeError("benchmark artifact traverses a link or reparse point")
        if not target.is_file() or target.stat().st_nlink != 1:
            raise RuntimeError("benchmark artifact must be an unlinked regular file")
        payload = target.read_bytes()
        if len(payload) != record["byte_length"] or _hash(payload) != record["sha256"]:
            raise RuntimeError("benchmark artifact bytes changed before admission")
    retained: set[str] = set()
    for item in root.rglob("*"):
        state = item.lstat()
        if item.is_symlink() or getattr(state, "st_file_attributes", 0) & 0x400:
            raise RuntimeError("benchmark directory contains a link or reparse point")
        if item.is_file():
            retained.add(item.relative_to(root).as_posix().casefold())
    if retained != names:
        raise RuntimeError("benchmark directory contains missing or unrostered artifacts")


def run_sphere_benchmark(output_directory: Path) -> dict:
    """Run six real solves and retain inputs, dipoles, source, and comparison.

    Output directory must not exist. A process/math failure leaves its partial
    artifacts with no accepted manifest. A numerical comparison failure writes
    a final report with accepted=false and causes the CLI to return exit 1.
    """
    root = Path(output_directory).absolute()
    # Never follow a link into somebody else's output/evidence directory.
    for parent in (root, *root.parents):
        if parent.is_symlink() or (hasattr(parent, "is_junction") and parent.is_junction()):
            raise ValueError("benchmark output must not traverse links or junctions")
        if parent.exists() and getattr(parent.stat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("benchmark output must not traverse reparse points")
    source_payloads = {name: path.read_bytes() for name, path in SOURCE_PATHS.items()}
    if any(_hash(payload) != IMPORTED_SOURCE_SHA256[name] for name, payload in source_payloads.items()):
        raise RuntimeError("source changed since import; restart the benchmark process")
    root.mkdir(parents=True, exist_ok=False)
    artifacts = [_new_file(root, "sources/" + name, payload)
                 for name, payload in source_payloads.items()]
    frequency = 2.45e9
    radius = .25 * SPEED_OF_LIGHT_M_S / (2 * math.pi * frequency)
    started = time.perf_counter()
    cases = []
    for case_id, eps in (("lossless", 1.44 + 0j), ("lossy", 1.44 + .02j)):
        reference = sphere_cross_sections(radius, frequency, eps)
        records = []
        for level in LEVELS:
            positions, volume = sphere_voxels(radius, level)
            inputs = {
                "frequency_hz": frequency, "radius_m": radius,
                "relative_permittivity": [eps.real, eps.imag],
                "positions_m": positions.tolist(), "cell_volume_m3": volume,
                "incident_direction": [0., 0., 1.], "polarization": [1., 0., 0.],
                "incident_amplitude_v_m": 1., "quadrature_order": 16,
            }
            prefix = f"cases/{case_id}-{level}"
            artifacts.append(_new_file(root, prefix + "-input.yaml", _yaml_bytes(inputs)))
            tick = time.perf_counter()
            result = solve_dipole_volume(positions, volume, eps, frequency, quadrature_order=16)
            elapsed = time.perf_counter() - tick
            moments = np.asarray(result.dipole_moments_cm)
            artifacts.append(_new_file(root, prefix + "-dipoles.yaml", _yaml_bytes({
                "units": "coulomb metre", "real": moments.real.tolist(),
                "imaginary": moments.imag.tolist(),
            })))
            errors = {
                "scattering": abs(result.scattering_cross_section_m2 - reference.scattering_m2) / reference.scattering_m2,
                "extinction": abs(result.extinction_cross_section_m2 - reference.extinction_m2) / reference.extinction_m2,
            }
            # Lossless absorption is compared absolutely, never relative to zero.
            if eps.imag:
                errors["absorption"] = abs(result.absorption_cross_section_m2 - reference.absorption_m2) / reference.absorption_m2
            records.append({
                "cells_across_diameter": level, "dipole_count": len(positions),
                "voxel_volume_relative_error": len(positions) * volume / (4 / 3 * math.pi * radius**3) - 1,
                "wall_seconds": elapsed, "relative_residual": result.relative_residual,
                "power_balance_relative_error": result.power_balance_relative_error,
                "quadrature_relative_error": result.quadrature_relative_error,
                "scattering_m2": result.scattering_cross_section_m2,
                "extinction_m2": result.extinction_cross_section_m2,
                "absorption_m2": result.absorption_cross_section_m2,
                "mie_relative_errors": errors,
            })
        accepted = all(
            item["relative_residual"] <= RESIDUAL_LIMIT
            and item["power_balance_relative_error"] <= POWER_BALANCE_RELATIVE_LIMIT
            for item in records
        ) and max(records[-1]["mie_relative_errors"].values()) <= FINE_CROSS_SECTION_RELATIVE_LIMIT
        cases.append({
            "case_id": case_id, "accepted": bool(accepted), "levels": records,
            "mie_reference": {
                "method": "spherical Bessel boundary-condition expansion",
                "scattering_m2": reference.scattering_m2, "extinction_m2": reference.extinction_m2,
                "absorption_m2": reference.absorption_m2, "multipole_order": reference.multipole_order,
            },
        })
    for name, payload in source_payloads.items():
        if SOURCE_PATHS[name].read_bytes() != payload:
            raise RuntimeError("benchmark source changed during execution; no report admitted")
    _verify_artifacts(root, artifacts)
    report = {
        "schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
        "accepted": all(case["accepted"] for case in cases),
        "evidence_class": "in_house_dielectric_scattering_benchmark",
        "claims": {
            "numerical_execution": True, "independent_mie_comparison": True,
            "antenna_solver_validated": False, "mesh_independence": False,
            "hfss_validated": False, "measurement_validated": False,
            "real_time_validated": False, "training_admissible": False,
        },
        "limits": {
            "fine_cross_section_relative_error": FINE_CROSS_SECTION_RELATIVE_LIMIT,
            "power_balance_relative_error": POWER_BALANCE_RELATIVE_LIMIT,
            "linear_residual": RESIDUAL_LIMIT,
        },
        "runtime": {
            "python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "precision": "complex128 CPU", "wall_seconds": time.perf_counter() - started,
        },
        "cases": cases, "artifacts": artifacts,
    }
    report["report_sha256"] = _hash(_yaml_bytes(report))
    _new_file(root, "benchmark.yaml", _yaml_bytes(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new benchmark directory (prefer tmp/)")
    args = parser.parse_args(argv)
    try:
        result = run_sphere_benchmark(args.output)
    except (ValueError, OSError, ArithmeticError, RuntimeError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    print(yaml_io.dumps({"accepted": result["accepted"], "report": str(args.output.absolute() / "benchmark.yaml"),
                      "evidence_class": result["evidence_class"], "claims": result["claims"]}), end="")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
