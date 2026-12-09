"""Benchmark structure checks; mocked numerics exist only in pytest scratch.

These tests do not provide solver accuracy evidence. The real six-solve CLI
benchmark is retained separately and must independently pass its comparisons.
"""

import hashlib
from metaclaw_core import yaml_io
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_solvers.antenna import benchmark


def _canonical(document):
    return benchmark._yaml_bytes(document)


@pytest.mark.parametrize("level,expected_count", [(2, 8), (4, 32), (8, 280)])
def test_sphere_voxel_counts_alignment_and_original_radius(level, expected_count):
    radius = 0.005
    points, volume = benchmark.sphere_voxels(radius, level)
    spacing = 2 * radius / level
    assert len(points) == expected_count
    assert volume == pytest.approx(spacing**3, rel=1e-14)
    assert np.all(np.linalg.norm(points, axis=1) <= radius)
    assert np.mean(points, axis=0) == pytest.approx([0, 0, 0], abs=1e-17)
    indices = (points + radius) / spacing - 0.5
    assert indices == pytest.approx(np.rint(indices), abs=1e-12)
    assert np.min(indices) == pytest.approx(0)
    assert np.max(indices) == pytest.approx(level - 1)
    assert len(np.unique(points, axis=0)) == expected_count


@pytest.mark.parametrize("radius,level", [(0, 2), (-1, 2), (math.nan, 2), (math.inf, 2), (True, 2), (1, 0), (1, 3), (1, 9), (1, True), (1, 4.0)])
def test_voxelizer_refuses_invalid_or_unbounded_inputs(radius, level):
    with pytest.raises(ValueError):
        benchmark.sphere_voxels(radius, level)


@pytest.mark.parametrize("radius", [1e-200, 1e200])
def test_voxelizer_refuses_unrepresentable_volume_instead_of_changing_sphere(radius):
    with pytest.raises((ValueError, ArithmeticError)):
        benchmark.sphere_voxels(radius, 4)


def _stub_solves(monkeypatch, *, before_return=None, rejected=False):
    """Stub only the numeric solver to exercise artifact lifecycle cheaply."""
    calls = []

    def solve(positions, volume, eps, frequency, **kwargs):
        calls.append((len(positions), eps, frequency, kwargs))
        radius = 0.25 * benchmark.SPEED_OF_LIGHT_M_S / (2 * math.pi * frequency)
        reference = benchmark.sphere_cross_sections(radius, frequency, eps)
        if before_return:
            before_return(len(calls))
        return SimpleNamespace(
            dipole_moments_cm=np.zeros_like(positions, dtype=complex),
            scattering_cross_section_m2=reference.scattering_m2 * (2 if rejected else 1),
            extinction_cross_section_m2=reference.extinction_m2,
            absorption_cross_section_m2=reference.absorption_m2,
            relative_residual=0.0,
            power_balance_relative_error=0.0,
            quadrature_relative_error=0.0,
        )

    monkeypatch.setattr(benchmark, "solve_dipole_volume", solve)
    return calls


def test_new_benchmark_report_has_self_hash_and_rehashable_complete_roster(tmp_path, monkeypatch):
    calls = _stub_solves(monkeypatch)
    root = tmp_path / "unit-test-mocked-benchmark"
    report = benchmark.run_sphere_benchmark(root)
    assert len(calls) == 6
    assert [call[0] for call in calls] == [8, 32, 280, 8, 32, 280]
    assert report["schema"] == benchmark.SCHEMA
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    assert hashlib.sha256(_canonical(body)).hexdigest() == report["report_sha256"]
    assert yaml_io.read_yaml(root / "benchmark.yaml")["payload"] == report
    seen = set()
    for artifact in report["artifacts"]:
        relative = artifact["path"]
        assert relative not in seen
        seen.add(relative)
        path = root / relative
        assert not path.is_symlink()
        assert path.resolve().is_relative_to(root.resolve())
        data = path.read_bytes()
        assert len(data) == artifact["byte_length"]
        assert hashlib.sha256(data).hexdigest() == artifact["sha256"]
    files = {str(path.relative_to(root)).replace("\\", "/") for path in root.rglob("*") if path.is_file()}
    assert seen == files - {"benchmark.yaml"}
    assert len(seen) == len(benchmark.SOURCE_FILES) + 12
    for claim in ("antenna_solver_validated", "mesh_independence", "hfss_validated", "measurement_validated", "real_time_validated", "training_admissible"):
        assert report["claims"][claim] is False


def test_existing_directory_is_untouched_and_numerics_never_run(tmp_path, monkeypatch):
    root = tmp_path / "existing"
    root.mkdir()
    sentinel = root / "already-retained.bin"
    sentinel.write_bytes(b"existing evidence")
    calls = _stub_solves(monkeypatch)
    with pytest.raises(FileExistsError):
        benchmark.run_sphere_benchmark(root)
    assert calls == []
    assert list(root.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"existing evidence"


def test_new_file_is_exclusive(tmp_path):
    artifact = benchmark._new_file(tmp_path, "nested/data.yaml", b"first")
    with pytest.raises(FileExistsError):
        benchmark._new_file(tmp_path, "nested/data.yaml", b"second")
    assert (tmp_path / artifact["path"]).read_bytes() == b"first"


def test_numerical_failure_retains_partial_inputs_without_final_admission(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise ArithmeticError("injected solver failure")

    monkeypatch.setattr(benchmark, "solve_dipole_volume", fail)
    root = tmp_path / "unit-test-failed-benchmark"
    with pytest.raises(ArithmeticError, match="injected solver failure"):
        benchmark.run_sphere_benchmark(root)
    assert (root / "cases/lossless-2-input.yaml").is_file()
    assert not (root / "benchmark.yaml").exists()


def test_failed_numeric_comparison_has_explicit_rejected_report(tmp_path, monkeypatch):
    _stub_solves(monkeypatch, rejected=True)
    root = tmp_path / "unit-test-rejected-comparison"
    report = benchmark.run_sphere_benchmark(root)
    assert report["accepted"] is False
    assert all(case["accepted"] is False for case in report["cases"])
    assert (root / "benchmark.yaml").is_file()


def test_changed_rostered_artifact_blocks_final_admission(tmp_path, monkeypatch):
    root = tmp_path / "unit-test-corrupt-artifact"

    def corrupt_on_final_solve(count):
        if count == 6:
            (root / "cases/lossless-2-input.yaml").write_bytes(b"corrupted input")

    _stub_solves(monkeypatch, before_return=corrupt_on_final_solve)
    with pytest.raises((ValueError, OSError, RuntimeError), match="(?i)(artifact|hash|input|changed|roster)"):
        benchmark.run_sphere_benchmark(root)
    assert not (root / "benchmark.yaml").exists()


def test_unrostered_extra_file_blocks_final_admission(tmp_path, monkeypatch):
    root = tmp_path / "unit-test-extra-artifact"

    def add_on_final_solve(count):
        if count == 6:
            (root / "unrostered.yaml").write_bytes(b"{}")

    _stub_solves(monkeypatch, before_return=add_on_final_solve)
    with pytest.raises((ValueError, OSError, RuntimeError), match="(?i)(artifact|roster|unexpected|inventory)"):
        benchmark.run_sphere_benchmark(root)
    assert not (root / "benchmark.yaml").exists()


def test_current_yaml_retains_inputs_dipoles_and_rejected_verdict(tmp_path, monkeypatch):
    # Neither the dipole solver nor analytical expansion is executed.
    monkeypatch.setattr(benchmark, 'sphere_cross_sections', lambda *a: SimpleNamespace(
        scattering_m2=1., extinction_m2=2., absorption_m2=1., multipole_order=2))
    _stub_solves(monkeypatch, rejected=True)
    root=tmp_path/'fixture'
    result=benchmark.run_sphere_benchmark(root)
    record=yaml_io.read_yaml(root/'benchmark.yaml')
    assert record['storage_schema']==benchmark.STORAGE_SCHEMA
    assert record['encoding']=='yaml-v2' and record['payload']==result
    assert result['accepted'] is False
    inputs=yaml_io.read_yaml(root/'cases/lossy-2-input.yaml')['payload']
    assert inputs['relative_permittivity']==[1.44,.02]
    dipoles=yaml_io.read_yaml(root/'cases/lossy-2-dipoles.yaml')['payload']
    assert dipoles['units']=='coulomb metre' and dipoles['real']==[[0.,0.,0.]]*8
    assert (root/'sources/metaclaw_core/yaml_io.py').is_file()
    assert not list(root.rglob('*.json'))
