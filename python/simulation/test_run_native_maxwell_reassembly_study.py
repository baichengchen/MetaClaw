from __future__ import annotations

import hashlib
from scientific_compiler import native_maxwell_protocol as protocol
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_native_maxwell_reassembly_study as coordinator


def _fake_runtime(tmp_path: Path) -> tuple[Path, Path, Path]:
    venv = tmp_path / "venv"
    interpreter = venv / "Scripts" / "python.exe"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"pinned-test-python")
    site = venv / "Lib" / "site-packages"
    for package in ("openEMS", "CSXCAD"):
        root = site / package
        root.mkdir(parents=True)
        (root / "__init__.py").write_text(f"NAME = {package!r}\n", encoding="utf-8")
        (root / f"_{package}.pyd").write_bytes(f"native-{package}".encode())
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    executable = runtime / "openEMS.exe"
    executable.write_bytes(b"pinned-test-openems")
    (runtime / "openEMS.dll").write_bytes(b"pinned-test-dll")
    return interpreter, executable, runtime


def _config(
    tmp_path: Path,
    *,
    mode: str = "smoke",
    resume: bool = False,
    prepare_only: bool = False,
    include_mesh_robustness: bool = False,
) -> coordinator.StudyConfig:
    interpreter, executable, runtime = _fake_runtime(tmp_path)
    return coordinator.StudyConfig(
        output_dir=tmp_path / "study",
        worker_interpreter=interpreter,
        openems_executable=executable,
        openems_install_path=runtime,
        csxcad_install_path=runtime,
        mode=mode,
        max_workers=4,
        threads_per_run=1,
        timeout_seconds=30.0,
        resume=resume,
        prepare_only=prepare_only,
        include_mesh_robustness=include_mesh_robustness,
    )


def _install_fake_native(monkeypatch: pytest.MonkeyPatch, output: Path) -> list[Any]:
    calls: list[Any] = []

    def fake_run(request: Any) -> dict[str, Any]:
        assert (output / coordinator.PRECOMMIT_NAME).is_file()
        assert not (output / coordinator.MANIFEST_NAME).exists()
        calls.append(request)
        solver = Path(request.evidence_dir) / "solver"
        solver.mkdir(parents=True)
        (solver / "native-maxwell-report.yaml").write_text("{}\n", encoding="utf-8")
        return {"valid": True}

    def fake_verify(
        report_path: Path,
        *,
        expected_case: dict[str, Any],
        trusted_worker_source_sha256: str,
        trusted_assembly_source_sha256: str,
        trusted_openems_executable_sha256: str,
        trusted_protocol_source_sha256: str,
        trusted_codec_source_sha256: str,
    ) -> dict[str, Any]:
        del trusted_worker_source_sha256, trusted_openems_executable_sha256
        token = hashlib.sha256(str(report_path.resolve()).encode()).hexdigest()
        frequencies = list(expected_case["frequencies_hz"])
        count = len(frequencies)
        role = str(expected_case["role"])
        physical = {
            "evaluator_nominal_a": 0.0,
            "evaluator_nominal_b": 0.0,
            "evaluator_minus_coarse": -1.0,
            "evaluator_plus_coarse": 1.0,
            "evaluator_minus_fine": -0.5,
            "evaluator_plus_fine": 0.5,
            "sut_nominal": 0.0,
            "sut_correct_plus": 1.0,
            "sut_wrong_plus": -1.0,
        }[role]
        signal = np.full(count, 0.5 + 0.01 * physical, dtype=np.complex128)
        return {
            "schema": "metaclaw.native-maxwell-output-reassembly/2.0",
            "valid": True,
            "execution_id": token[:32],
            "operating_point_id": expected_case["operating_point_id"],
            "role": role,
            "assembly_role": expected_case["assembly_role"],
            "assembly_variant_id": expected_case["assembly_variant_id"],
            "canonical_intent_epsilon": expected_case["canonical_intent_epsilon"],
            "physical_epsilon": physical,
            "frequencies_hz": frequencies,
            "s11": np.full(count, 0.1, dtype=np.complex128),
            "s21": signal,
            "report_sha256": token,
            "assembly_source_sha256": trusted_assembly_source_sha256,
            "artifact_manifest_sha256": hashlib.sha256(
                (token + "artifact").encode()
            ).hexdigest(),
            "mesh_cells_per_wavelength": expected_case["mesh_cells_per_wavelength"],
            "minimum_transverse_cells": 8,
            "mesh": {"minimum_points_per_wavelength": 29.5},
        }

    monkeypatch.setattr(coordinator, "run_native_maxwell_worker", fake_run)
    monkeypatch.setattr(coordinator, "verify_native_maxwell_run", fake_verify)
    return calls


def _install_fake_benchmark(
    monkeypatch: pytest.MonkeyPatch, observed: list[int]
) -> None:
    def fake_evaluate(spec: Any, declarations: Any, runs: Any) -> dict[str, Any]:
        del spec, declarations
        observed.append(len(runs))
        body = {
            "schema": "test.native-benchmark/1.0",
            "terminal": "local_native_separate_path_pilot",
            "run_count": len(runs),
            "publication_authorized": False,
        }
        return {**body, "report_sha256": coordinator._sha_yaml(body)}

    def fake_replay(
        report: Any, spec: Any, declarations: Any, runs: Any
    ) -> dict[str, Any]:
        del spec, declarations
        assert report["run_count"] == len(runs)
        return {"valid": True, "publication_authorized": False}

    monkeypatch.setattr(
        coordinator, "evaluate_native_maxwell_reassembly", fake_evaluate
    )
    monkeypatch.setattr(coordinator, "replay_native_maxwell_reassembly", fake_replay)


def test_full_executes_exact_162_after_durable_precommit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, mode="full")
    calls = _install_fake_native(monkeypatch, Path(config.output_dir))
    evaluated: list[int] = []
    _install_fake_benchmark(monkeypatch, evaluated)

    result = coordinator.run_study(config)

    assert len(calls) == 162
    assert evaluated == [162]
    assert result["primary_study_completed"] is True
    assert result["primary_physical_case_count"] == 18
    assert result["primary_physical_solver_execution_count"] == 162
    assert result["total_physical_solver_execution_count"] == 162
    assert result["scope"]["publication_authorized"] is False
    assert len(result["run_entries"]) == 162


def test_smoke_is_nine_runs_and_never_claims_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    calls = _install_fake_native(monkeypatch, Path(config.output_dir))
    monkeypatch.setattr(
        coordinator,
        "evaluate_native_maxwell_reassembly",
        lambda *args, **kwargs: pytest.fail("smoke must not run the primary evaluator"),
    )

    result = coordinator.run_study(config)

    assert len(calls) == 9
    assert result["terminal"] == "local_native_smoke_only"
    assert result["primary_study_completed"] is False
    assert result["primary_physical_case_count"] == 1
    assert result["benchmark_report"] is None


def test_resume_replays_every_existing_run_without_launching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _config(tmp_path)
    calls = _install_fake_native(monkeypatch, Path(first.output_dir))
    original = coordinator.run_study(first)
    assert len(calls) == 9

    calls.clear()
    resumed = coordinator.run_study(
        coordinator.StudyConfig(**{**first.__dict__, "resume": True})
    )

    assert calls == []
    assert resumed == original


def test_resume_rejects_adapted_report_tamper_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _config(tmp_path)
    calls = _install_fake_native(monkeypatch, Path(first.output_dir))
    coordinator.run_study(first)
    calls.clear()
    adapted = next(Path(first.output_dir).rglob(coordinator.ADAPTED_RUN_NAME))
    payload = protocol.loads(adapted.read_text(encoding="utf-8"))
    payload["converged"] = False
    adapted.write_text(protocol.canonical_text(payload), encoding="utf-8")

    with pytest.raises(
        coordinator.NativeStudyCoordinatorError, match="adapted report replay mismatch"
    ):
        coordinator.run_study(
            coordinator.StudyConfig(**{**first.__dict__, "resume": True})
        )
    assert calls == []


def test_partial_run_directory_fails_closed_before_any_new_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = _config(tmp_path, prepare_only=True)
    coordinator.run_study(prepared)
    request_set = protocol.loads(
        (Path(prepared.output_dir) / coordinator.REQUESTS_NAME).read_text(
            encoding="utf-8"
        )
    )
    entry = request_set["entries"][0]
    task = coordinator._RunTask(entry["cohort"], entry["request"], entry["worker_case"])
    coordinator._run_dir(Path(prepared.output_dir), task).mkdir(parents=True)
    calls = _install_fake_native(monkeypatch, Path(prepared.output_dir))

    with pytest.raises(
        coordinator.NativeStudyCoordinatorError, match="partial native run"
    ):
        coordinator.run_study(
            coordinator.StudyConfig(
                **{**prepared.__dict__, "resume": True, "prepare_only": False}
            )
        )
    assert calls == []


def test_precommit_runtime_drift_blocks_resume(tmp_path: Path) -> None:
    prepared = _config(tmp_path, prepare_only=True)
    coordinator.run_study(prepared)
    Path(prepared.openems_executable).write_bytes(b"changed-openems")

    with pytest.raises(
        coordinator.NativeStudyCoordinatorError,
        match="precommit/source/runtime semantic replay failed",
    ):
        coordinator.run_study(
            coordinator.StudyConfig(
                **{**prepared.__dict__, "resume": True, "prepare_only": False}
            )
        )


def test_mesh_robustness_precommits_54_separate_ofat_runs(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        mode="full",
        prepare_only=True,
        include_mesh_robustness=True,
    )
    result = coordinator.run_study(config)
    request_set = protocol.loads(
        (Path(config.output_dir) / coordinator.REQUESTS_NAME).read_text(
            encoding="utf-8"
        )
    )
    robustness = [
        entry
        for entry in request_set["entries"]
        if entry["cohort"].startswith("mesh-robustness-")
    ]

    assert result["native_execution_count"] == 0
    assert len(request_set["entries"]) == 216
    assert len(robustness) == 54
    assert {
        entry["worker_case"]["mesh_cells_per_wavelength"] for entry in robustness
    } == {
        20,
        30,
        40,
    }
    assert {entry["worker_case"]["operating_point_id"] for entry in robustness} == {
        f"{family}-006" for family in coordinator.FAMILIES
    }
    assert all(
        entry["worker_case"]["role"] in coordinator.EVALUATOR_ROLES
        for entry in robustness
    )


def test_existing_output_requires_explicit_resume(tmp_path: Path) -> None:
    config = _config(tmp_path, prepare_only=True)
    coordinator.run_study(config)
    with pytest.raises(coordinator.NativeStudyCoordinatorError, match="use --resume"):
        coordinator.run_study(config)
