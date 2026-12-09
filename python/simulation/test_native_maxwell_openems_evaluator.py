from __future__ import annotations

import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "native_maxwell_openems_evaluator.py"
SPEC = importlib.util.spec_from_file_location(
    "native_maxwell_openems_evaluator", SCRIPT
)
assert SPEC and SPEC.loader
worker = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = worker
SPEC.loader.exec_module(worker)


def _case() -> dict:
    return {
        "schema": worker.CASE_SCHEMA,
        "operating_point_id": "v4-replay",
        "role": "evaluator_nominal_a",
        "assembly_role": "evaluator",
        "assembly_variant_id": "independent_evaluator_parameter_mapper/1.0",
        "family": "guide_length",
        "canonical_intent_epsilon": 0.0,
        "base_parameter": 0.05,
        "parameter_scale": 0.001,
        "width_m": 0.0107,
        "height_m": 0.0043,
        "length_m": 0.05,
        "mesh_resolution_m": 0.001,
        "mesh_cells_per_wavelength": 30,
        "frequencies_hz": np.linspace(20e9, 26e9, 201).tolist(),
    }


def _copy_v4_raw(target: Path, *, include_npz: bool = True) -> None:
    source = ROOT / "research" / "artifacts" / "observability_native_openems_v4"
    names = (*worker.RAW_NAMES, *(("native-sparameters.npz",) if include_npz else ()))
    for name in names:
        shutil.copy2(source / name, target / name)


def test_retained_v4_raw_replay_matches_retained_npz_in_temp(tmp_path: Path) -> None:
    _copy_v4_raw(tmp_path)
    result = worker.recompute_sparameters(tmp_path, worker.normalize_case(_case()))
    with np.load(tmp_path / "native-sparameters.npz", allow_pickle=False) as data:
        assert np.allclose(result["s11"], data["s11"], rtol=1e-10, atol=1e-12)
        assert np.allclose(result["s21"], data["s21"], rtol=1e-10, atol=1e-12)


def test_protocol_process_retention_and_scope_with_mocked_generator_and_subprocess(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "openEMS.exe"
    executable.write_bytes(b"native-exe")

    def generator(_case: dict, xml: Path) -> None:
        xml.write_text("<openEMS/>", encoding="utf-8")

    def fake_popen(argv, cwd, stdout, stderr, shell):
        assert shell is False
        assert argv[0] == str(executable)
        _copy_v4_raw(Path(cwd), include_npz=False)
        return mock.Mock(
            pid=731,
            returncode=0,
            communicate=mock.Mock(return_value=(b"Energy: ~1e-30 (-60 dB)", b"")),
        )

    with mock.patch.object(worker.subprocess, "Popen", side_effect=fake_popen):
        report = worker.evaluate_case(
            _case(), tmp_path / "run", executable, generator=generator
        )
    assert report["native_execution_verified"] is True
    assert report["raw_sparameters_independently_recomputed"] is True
    assert report["converged"] is True
    assert report["scope"] == worker.SCOPE
    assert report["process"]["pid"] == 731
    assert (tmp_path / "run" / "openems-model.xml").is_file()
    assert (tmp_path / "run" / "openems-stdout.txt").read_bytes()
    assert (
        tmp_path / "run" / "retained-worker-source.py"
    ).read_bytes() == SCRIPT.read_bytes()
    mapper_source = ROOT / "scripts" / "native_maxwell_evaluator_mapper.py"
    assert (
        tmp_path / "run" / "retained-assembly-mapper-source.py"
    ).read_bytes() == mapper_source.read_bytes()
    assert len(report["raw_artifacts"]) == 4
    assert (
        worker.verify_run(tmp_path / "run" / "native-maxwell-report.yaml")["valid"]
        is True
    )
    (tmp_path / "run" / "retained-worker-source.py").write_bytes(b"tampered")
    replay = worker.verify_run(tmp_path / "run" / "native-maxwell-report.yaml")
    assert replay["valid"] is False
    assert any("source_artifact" in error for error in replay["errors"])


def test_raw_zero_and_rehash_fails_independent_replay(tmp_path: Path) -> None:
    _copy_v4_raw(tmp_path)
    target = tmp_path / "port_ut_0"
    rows = np.loadtxt(target, comments="%")
    rows[:, 1] = 0.0
    np.savetxt(target, rows)
    assert (
        hashlib.sha256(target.read_bytes()).hexdigest()
        != "c181982b4c29acce6ec7a6e5db8a7eef2db66303313ff746e410dfa6cb0d9f29"
    )
    result = worker.recompute_sparameters(tmp_path, worker.normalize_case(_case()))
    with np.load(tmp_path / "native-sparameters.npz", allow_pickle=False) as data:
        assert not np.allclose(result["s21"], data["s21"], rtol=1e-10, atol=1e-12)


def test_executable_substitution_after_launch_is_rejected(tmp_path: Path) -> None:
    executable = tmp_path / "openEMS.exe"
    executable.write_bytes(b"before")

    def generator(_case: dict, xml: Path) -> None:
        xml.write_text("<openEMS/>", encoding="utf-8")

    def fake_popen(_argv, cwd, **_kwargs):
        _copy_v4_raw(Path(cwd), include_npz=False)
        executable.write_bytes(b"after")
        return mock.Mock(
            pid=42,
            returncode=0,
            communicate=mock.Mock(return_value=(b"Energy: ~1e-30 (-60 dB)", b"")),
        )

    with mock.patch.object(worker.subprocess, "Popen", side_effect=fake_popen):
        with pytest.raises(RuntimeError, match="changed during run"):
            worker.evaluate_case(
                _case(), tmp_path / "run", executable, generator=generator
            )


def test_evaluator_and_sut_mappers_have_disjoint_hashed_assembly_sources() -> None:
    evaluator = worker.normalize_case(_case())
    sut = _case()
    sut.update(
        {
            "role": "sut_correct_plus",
            "assembly_role": "sut",
            "assembly_variant_id": "research_sut_parameter_mapper/1.0",
            "canonical_intent_epsilon": 1.0,
        }
    )
    sut_normalized = worker.normalize_case(sut)
    assert (
        evaluator["assembly_source_sha256"] != sut_normalized["assembly_source_sha256"]
    )
    assert evaluator["physical_parameter"] == pytest.approx(0.05)
    assert sut_normalized["physical_parameter"] == pytest.approx(0.051)


@pytest.mark.parametrize(
    ("role", "assembly_role", "variant", "epsilon", "physical"),
    [
        (
            "evaluator_minus_coarse",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            -1.0,
            -1.0,
        ),
        (
            "evaluator_minus_fine",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            -0.5,
            -0.5,
        ),
        (
            "evaluator_nominal_a",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            0.0,
            0.0,
        ),
        (
            "evaluator_plus_fine",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            0.5,
            0.5,
        ),
        (
            "evaluator_plus_coarse",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            1.0,
            1.0,
        ),
        (
            "sut_wrong_plus",
            "sut",
            "research_sut_planted_wrong_sign_mapper/1.0",
            1.0,
            -1.0,
        ),
    ],
)
def test_signed_physical_parameter_is_role_derived(
    role: str, assembly_role: str, variant: str, epsilon: float, physical: float
) -> None:
    case = _case()
    case["role"] = role
    case["assembly_role"] = assembly_role
    case["assembly_variant_id"] = variant
    case["canonical_intent_epsilon"] = epsilon
    normalized = worker.normalize_case(case)
    assert normalized["physical_epsilon"] == physical
    assert normalized["physical_parameter"] == pytest.approx(0.05 + physical * 0.001)


@pytest.mark.parametrize("family", ["guide_length", "guide_width"])
def test_signed_geometry_roles_share_one_conservative_mesh_topology(
    family: str,
) -> None:
    rows = []
    anchor_indices = []
    for role, assembly_role, variant, epsilon in (
        (
            "evaluator_minus_coarse",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            -1.0,
        ),
        (
            "evaluator_nominal_a",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            0.0,
        ),
        (
            "evaluator_plus_coarse",
            "evaluator",
            "independent_evaluator_parameter_mapper/1.0",
            1.0,
        ),
    ):
        case = _case()
        case.update(
            {
                "family": family,
                "role": role,
                "assembly_role": assembly_role,
                "assembly_variant_id": variant,
                "canonical_intent_epsilon": epsilon,
                "base_parameter": (
                    case["length_m"] if family == "guide_length" else case["width_m"]
                ),
                "parameter_scale": 0.0003 if family == "guide_length" else 0.00008,
            }
        )
        normalized = worker.normalize_case(case)
        metrics = worker._mesh_metrics(normalized)
        rows.append(metrics)
        z_lines = worker._anchored_z_mesh_lines(normalized)
        increment = normalized["mesh_resolution_m"]
        anchors = [
            10.0 * increment,
            15.0 * increment,
            normalized["length_m"] - 15.0 * increment,
            normalized["length_m"] - 10.0 * increment,
        ]
        anchor_indices.append(tuple(z_lines.index(anchor) for anchor in anchors))
        assert metrics["minimum_points_per_wavelength"] >= 30.0
        assert min(np.diff(z_lines)) >= 0.45 * max(np.diff(z_lines))
    assert len({tuple(row["grid_line_counts"]) for row in rows}) == 1
    assert len({row["actual_cells"] for row in rows}) == 1
    assert len(set(anchor_indices)) == 1


def test_dielectric_roles_share_worst_case_mesh_density() -> None:
    rows = []
    for role, epsilon in (
        ("evaluator_minus_coarse", -1.0),
        ("evaluator_nominal_a", 0.0),
        ("evaluator_plus_coarse", 1.0),
    ):
        case = _case()
        case.update(
            {
                "family": "dielectric_slab_permittivity",
                "role": role,
                "assembly_variant_id": "independent_evaluator_parameter_mapper/1.0",
                "canonical_intent_epsilon": epsilon,
                "base_parameter": 1.5,
                "parameter_scale": 0.05,
                "slab_thickness_m": 0.005,
            }
        )
        normalized = worker.normalize_case(case)
        rows.append(worker._mesh_metrics(normalized))
    assert len({tuple(row["grid_line_counts"]) for row in rows}) == 1
    assert len({row["actual_cells"] for row in rows}) == 1


def test_segment_anchoring_is_structural_not_catalog_accidental() -> None:
    rows = []
    anchors = []
    for role, epsilon in (
        ("evaluator_minus_coarse", -1.0),
        ("evaluator_nominal_a", 0.0),
        ("evaluator_plus_coarse", 1.0),
    ):
        case = _case()
        case.update(
            {
                "role": role,
                "canonical_intent_epsilon": epsilon,
                "base_parameter": 0.05,
                "parameter_scale": 0.001,
                "mesh_resolution_m": 0.001,
                "frequencies_hz": [20.0e9, 23.0e9, 26.0e9],
                "mesh_cells_per_wavelength": 30,
            }
        )
        normalized = worker.normalize_case(case)
        z_lines = worker._anchored_z_mesh_lines(normalized)
        increment = normalized["mesh_resolution_m"]
        physical_anchors = [
            10.0 * increment,
            15.0 * increment,
            normalized["length_m"] - 15.0 * increment,
            normalized["length_m"] - 10.0 * increment,
        ]
        rows.append(len(z_lines))
        anchors.append(tuple(z_lines.index(value) for value in physical_anchors))
    assert len(set(rows)) == 1
    assert len(set(anchors)) == 1
