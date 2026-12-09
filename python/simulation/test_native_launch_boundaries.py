from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from unittest import mock

import pytest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modules import openems_integration as openems  # noqa: E402
from modules import pyaedt_integration as legacy_hfss  # noqa: E402
from modules import sionna_integration as sionna  # noqa: E402
from modules.comsol_integration import (  # noqa: E402
    COMSOL_APPROVED_BATCH_SHA256_ENV,
    COMSOL_APPROVED_COMPILE_SHA256_ENV,
    COMSOL_APPROVED_PROBLEM_SHA256_ENV,
    COMSOL_APPROVED_PROFILE_ID_ENV,
    COMSOL_APPROVED_TEMPLATE_SHA256_ENV,
    COMSOL_NATIVE_EXECUTION_POLICY_ENV,
    COMSOL_REVIEWED_NATIVE_PROFILE_ID,
    ComsolBatchRequest,
    ComsolEngineBackend,
    ComsolInstallation,
    ComsolNativeLaunchAuthorization,
    execute_comsol_batch,
    run_comsol_problem,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _comsol_fixture(tmp_path: Path):
    root = tmp_path / "COMSOL62"
    root.mkdir()
    batch = root / "comsolbatch.exe"
    compile_exe = root / "comsolcompile.exe"
    batch.write_bytes(b"reviewed-batch")
    compile_exe.write_bytes(b"reviewed-compile")
    template = tmp_path / "reviewed.mph"
    template.write_bytes(b"reviewed-template")
    problem_sha = "1" * 64
    installation = ComsolInstallation(
        root=root,
        version="6.2",
        launcher_command=(str(root / "comsol.exe"),),
        batch_command=(str(batch),),
        compile_command=(str(compile_exe),),
        source="test",
    )
    authorization = ComsolNativeLaunchAuthorization(
        profile_id=COMSOL_REVIEWED_NATIVE_PROFILE_ID,
        problem_sha256=problem_sha,
        template_sha256=_sha(template),
        batch_executable_sha256=_sha(batch),
        compile_executable_sha256=_sha(compile_exe),
        template_id="rf_nearfield_probe",
    )
    environment = {
        COMSOL_NATIVE_EXECUTION_POLICY_ENV: "1",
        COMSOL_APPROVED_PROFILE_ID_ENV: authorization.profile_id,
        COMSOL_APPROVED_PROBLEM_SHA256_ENV: authorization.problem_sha256,
        COMSOL_APPROVED_TEMPLATE_SHA256_ENV: authorization.template_sha256,
        COMSOL_APPROVED_BATCH_SHA256_ENV: authorization.batch_executable_sha256,
        COMSOL_APPROVED_COMPILE_SHA256_ENV: authorization.compile_executable_sha256,
    }
    request = ComsolBatchRequest(
        input_file=template,
        output_file=tmp_path / "solution.mph",
        batch_log=tmp_path / "batch.log",
        output_directory=tmp_path,
    )
    return installation, authorization, environment, request


def test_comsol_direct_runner_omitted_allow_launch_does_not_discover_or_spawn(
    tmp_path: Path,
) -> None:
    with (
        mock.patch("modules.comsol_integration.discover_comsol") as discover,
        mock.patch("modules.comsol_integration.execute_comsol_batch") as execute,
        mock.patch("modules.comsol_integration._run_bounded_subprocess") as helper,
    ):
        result = run_comsol_problem(
            {"schema_name": "metaclaw.multiphysics_problem"},
            tmp_path / "run",
            resource_assignment={},
        )

    assert result["success"] is False
    assert result["failure"]["category"] == "native_launch_not_authorized"
    assert result["allow_launch"] is False
    assert result["launch_attempted"] is False
    discover.assert_not_called()
    execute.assert_not_called()
    helper.assert_not_called()


def test_comsol_server_policy_mismatch_blocks_before_discovery(tmp_path: Path) -> None:
    resources = {
        "allow_launch": True,
        "reviewed_profile_id": COMSOL_REVIEWED_NATIVE_PROFILE_ID,
        "expected_problem_sha256": "1" * 64,
        "expected_template_sha256": "2" * 64,
        "expected_batch_sha256": "3" * 64,
        "expected_compile_sha256": "4" * 64,
    }
    with mock.patch("modules.comsol_integration.discover_comsol") as discover:
        result = run_comsol_problem(
            {"schema_name": "metaclaw.multiphysics_problem"},
            tmp_path / "run",
            resource_assignment=resources,
            environ={},
        )

    assert result["failure"]["category"] == "server_native_execution_policy_rejected"
    discover.assert_not_called()


def test_comsol_low_level_batch_requires_bound_authorization_before_popen(
    tmp_path: Path,
) -> None:
    installation, _authorization, environment, request = _comsol_fixture(tmp_path)
    popen = mock.Mock()
    with pytest.raises(ValueError, match="authorization is required"):
        execute_comsol_batch(
            installation,
            request,
            expected_input_sha256=_sha(request.input_file),
            popen_factory=popen,
            environ=environment,
        )
    popen.assert_not_called()


def test_comsol_low_level_batch_accepts_exact_reviewed_tuple(tmp_path: Path) -> None:
    installation, authorization, environment, request = _comsol_fixture(tmp_path)

    class Completed:
        def __init__(self) -> None:
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")
            self.returncode = 0
            self.pid = 4242

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

    popen = mock.Mock(return_value=Completed())
    result = execute_comsol_batch(
        installation,
        request,
        authorization=authorization,
        expected_input_sha256=_sha(request.input_file),
        popen_factory=popen,
        environ=environment,
        timeout_seconds=1.0,
    )

    assert result["returncode"] == 0
    assert result["runtime_identity_verified"] is True
    assert result["native_launch_identity"]["profile_id"] == COMSOL_REVIEWED_NATIVE_PROFILE_ID
    assert popen.call_count == 1
    assert popen.call_args.kwargs["shell"] is False


def test_comsol_backend_omitted_allow_launch_is_preflight_only() -> None:
    backend = ComsolEngineBackend()
    backend.model = mock.Mock(
        return_value={"success": True, "engine": "comsol", "stage": "input_prepared"}
    )
    backend.solve = mock.Mock(side_effect=AssertionError("solve must not run"))

    result = backend.simulate_skill("comsol_multiphysics", {}, lambda _line: None)

    assert result["execution_mode"] == "preflight_only"
    assert result["allow_launch"] is False
    assert result["launch_attempted"] is False
    backend.solve.assert_not_called()


def test_openems_solve_is_structurally_blocked_without_native_call() -> None:
    native = mock.Mock()
    previous_fdtd = openems._global_fdtd
    previous_metadata = openems._global_metadata
    try:
        openems._global_fdtd = native
        openems._global_metadata = {"mode": "openems"}
        result = openems.OpenEmsEngineBackend().solve(lambda _line: None)
    finally:
        openems._global_fdtd = previous_fdtd
        openems._global_metadata = previous_metadata

    assert result["success"] is False
    assert result["launch_attempted"] is False
    assert result["failure"]["category"] == "native_solver_lifecycle_unimplemented"
    native.Run.assert_not_called()


def test_sionna_solve_is_structurally_blocked_without_pathsolver() -> None:
    previous_scene = sionna._global_scene
    previous_metadata = sionna._global_metadata
    try:
        sionna._global_scene = mock.Mock()
        sionna._global_metadata = {"frequency_ghz": 60.0}
        with mock.patch.object(sionna, "SIONNA_AVAILABLE", True):
            result = sionna.SionnaEngineBackend().solve(lambda _line: None)
    finally:
        sionna._global_scene = previous_scene
        sionna._global_metadata = previous_metadata

    assert result["success"] is False
    assert result["launch_attempted"] is False
    assert result["failure"]["category"] == "native_solver_lifecycle_unimplemented"


def test_legacy_pyaedt_low_level_launches_are_unconditionally_blocked() -> None:
    with (
        mock.patch.object(legacy_hfss, "PYAEDT_AVAILABLE", True),
        mock.patch.object(legacy_hfss, "Hfss") as hfss,
        mock.patch.object(legacy_hfss, "Desktop") as desktop,
        mock.patch.object(legacy_hfss.subprocess, "Popen") as popen,
    ):
        with pytest.raises(legacy_hfss.LegacyHfssExecutionDisabled):
            legacy_hfss._new_isolated_hfss(project="blocked.aedt")
        with pytest.raises(legacy_hfss.LegacyHfssExecutionDisabled):
            legacy_hfss._ensure_managed_desktop(new_desktop=True)
        with pytest.raises(legacy_hfss.LegacyHfssExecutionDisabled):
            legacy_hfss._launch_explicit_grpc_server(8927)

    hfss.assert_not_called()
    desktop.assert_not_called()
    popen.assert_not_called()


def test_legacy_pyaedt_public_entrypoints_return_structured_blockers() -> None:
    for result in (
        legacy_hfss.create_empty_hfss_project(),
        legacy_hfss.model_unit_cell_basic(),
        legacy_hfss.run_simulation_step2(),
        legacy_hfss.generate_report_step3(),
    ):
        assert result["success"] is False
        assert result["allow_launch"] is False
        assert result["launch_attempted"] is False
        assert result["failure"]["category"] == "legacy_solver_execution_disabled"
