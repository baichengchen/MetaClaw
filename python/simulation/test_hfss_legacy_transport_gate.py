from __future__ import annotations

import shutil
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import antenna_design_loop  # noqa: E402
import app as simulation_app  # noqa: E402
import geometry_translators  # noqa: E402
import modeler  # noqa: E402
from adapters.hfss_adapter import render_hfss_pyaedt_script  # noqa: E402
from modules import hfss_transport_gate as gate  # noqa: E402
from modules import pyaedt_integration as backend  # noqa: E402


REJECTED_BUILD = {
    "policy_id": gate.AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
    "accepted": False,
    "reason": "aedt_transport_build_not_allowlisted",
    "classification": "unknown_aedt_build",
    "aedt_sha256": "a" * 64,
    "aedt_file_version": "2024.2.0.1",
}

VERIFIED_BASE_BUILD = {
    "aedt_sha256": "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199",
    "aedt_file_version": "2024.2.0.1",
    "classification": "aedt_2024_r2_pyaedt_grpc_verified",
}


class HfssLegacyTransportGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = REPO_ROOT / "tmp" / "test_hfss_legacy_transport_gate"
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self) -> None:
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    @staticmethod
    def denied_error() -> gate.HfssTransportGateError:
        return gate.HfssTransportGateError(REJECTED_BUILD)

    def fake_executable(self) -> Path:
        executable = self.tmp_root / "ansysedt.exe"
        executable.write_bytes(b"test-only executable identity")
        return executable

    def test_verified_v242_base_build_is_standard_production_identity(self) -> None:
        executable = self.fake_executable()
        payload = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=executable,
            environment={},
            platform_name="nt",
            hash_reader=lambda _path: VERIFIED_BASE_BUILD["aedt_sha256"],
            version_reader=lambda _path: VERIFIED_BASE_BUILD["aedt_file_version"],
        )

        self.assertTrue(payload["accepted"])
        self.assertEqual("accepted", payload["reason"])
        self.assertEqual(
            VERIFIED_BASE_BUILD["classification"], payload["classification"]
        )
        self.assertTrue(payload["identity_metadata_matches"])
        self.assertEqual(1, payload["allowlisted_build_count"])
        self.assertEqual("2024.2", payload["supported_aedt_release"])

    def test_unknown_build_fails_closed(self) -> None:
        executable = self.fake_executable()
        payload = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=executable,
            environment={},
            platform_name="nt",
            hash_reader=lambda _path: "a" * 64,
            version_reader=lambda _path: "2024.2.5.0",
        )

        self.assertIn(
            VERIFIED_BASE_BUILD["aedt_sha256"],
            gate.LOOPBACK_VERIFIED_AEDT_EXECUTABLES,
        )
        self.assertFalse(payload["accepted"])
        self.assertEqual("aedt_transport_build_not_allowlisted", payload["reason"])

    def test_any_exactly_verified_2024_r2_patch_level_is_supported(self) -> None:
        executable = self.fake_executable()
        digest = "a" * 64
        payload = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=executable,
            environment={},
            platform_name="nt",
            hash_reader=lambda _path: digest,
            version_reader=lambda _path: "2024.2.0.1",
            verified_builds={digest: {"file_version": "2024.2.0.1"}},
        )

        self.assertTrue(payload["accepted"])
        self.assertEqual("accepted", payload["reason"])

    def test_symlinked_executable_identity_is_rejected_before_hashing(self) -> None:
        executable = self.fake_executable()
        linked = self.tmp_root / "linked-ansysedt.exe"
        try:
            linked.symlink_to(executable)
        except OSError:
            self.skipTest("This test account cannot create symlinks.")
        hash_reader = mock.Mock(return_value="a" * 64)
        payload = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=linked,
            environment={},
            platform_name="nt",
            hash_reader=hash_reader,
            version_reader=lambda _path: "2024.2.5.0",
            verified_builds={"a" * 64: {"file_version": "2024.2.5.0"}},
        )

        self.assertFalse(payload["accepted"])
        self.assertEqual("canonical_executable_reparse_forbidden", payload["reason"])
        hash_reader.assert_not_called()

    def test_allowlisted_identity_still_rejects_legacy_transport_switches(self) -> None:
        executable = self.fake_executable()
        digest = "a" * 64
        verified = {digest: {"file_version": "2024.2.5.0"}}

        accepted = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=executable,
            environment={},
            platform_name="nt",
            hash_reader=lambda _path: digest,
            version_reader=lambda _path: "2024.2.5.0",
            verified_builds=verified,
        )
        pre_grpc = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=executable,
            environment={gate.LEGACY_GRPC_ARGUMENT_ENVIRONMENT: "1"},
            platform_name="nt",
            hash_reader=lambda _path: digest,
            version_reader=lambda _path: "2024.2.5.0",
            verified_builds=verified,
        )
        legacy_com = gate.evaluate_hfss_transport_compatibility(
            canonical_executable=executable,
            environment={gate.LEGACY_COM_ENVIRONMENT: "true"},
            platform_name="nt",
            hash_reader=lambda _path: digest,
            version_reader=lambda _path: "2024.2.5.0",
            verified_builds=verified,
        )

        self.assertTrue(accepted["accepted"])
        self.assertEqual("legacy_grpc_arguments_forbidden", pre_grpc["reason"])
        self.assertEqual("grpc_transport_required", legacy_com["reason"])

    def test_rejection_does_not_bind_pyaedt_environment(self) -> None:
        environment: dict[str, str] = {}
        with mock.patch.object(
            gate, "evaluate_hfss_transport_compatibility", return_value=dict(REJECTED_BUILD)
        ):
            with self.assertRaises(gate.HfssTransportGateError):
                gate.require_hfss_transport_compatible(environment=environment)

        self.assertEqual({}, environment)

    def test_legacy_policy_identity_matches_generated_simir_runner(self) -> None:
        script = render_hfss_pyaedt_script()

        self.assertIn(gate.AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID, script)
        self.assertIn(VERIFIED_BASE_BUILD["aedt_sha256"], script)
        self.assertIn(VERIFIED_BASE_BUILD["aedt_file_version"], script)
        self.assertIn('LEGACY_COM_ENVIRONMENT = "METACLAW_PREFER_PYAEDT_COM"', script)
        self.assertIn('re.fullmatch(r"2024\\.2\\.(\\d+)\\.\\d+", file_version)', script)
        self.assertIn("aedt_2024_r2_pyaedt_grpc_verified", script)

    def test_backend_constructors_and_raw_server_never_run_when_denied(self) -> None:
        hfss_factory = mock.Mock(name="Hfss")
        desktop_factory = mock.Mock(name="Desktop")
        popen = mock.Mock(name="Popen")

        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Hfss", hfss_factory
        ), mock.patch.object(backend, "Desktop", desktop_factory), mock.patch.object(
            backend,
            "require_hfss_transport_compatible",
            side_effect=self.denied_error(),
        ), mock.patch.object(backend.subprocess, "Popen", popen):
            with self.assertRaises(backend.LegacyHfssExecutionDisabled):
                backend._new_isolated_hfss(project="blocked.aedt")
            with self.assertRaises(backend.LegacyHfssExecutionDisabled):
                backend._ensure_managed_desktop(new_desktop=True)
            with self.assertRaises(backend.LegacyHfssExecutionDisabled):
                backend._launch_explicit_grpc_server(50051)

        hfss_factory.assert_not_called()
        desktop_factory.assert_not_called()
        popen.assert_not_called()

    def test_backend_rechecks_gate_immediately_before_hfss_design_binding(self) -> None:
        hfss_factory = mock.Mock(name="Hfss")

        with mock.patch.object(backend, "Hfss", hfss_factory), mock.patch.object(
            backend, "_ensure_managed_desktop", return_value=object()
        ), mock.patch.object(
            backend,
            "require_hfss_transport_compatible",
            side_effect=self.denied_error(),
        ):
            with self.assertRaises(backend.LegacyHfssExecutionDisabled):
                backend._bind_hfss_to_desktop(
                    project_path=None,
                    design_name="BlockedDesign",
                    new_desktop_if_needed=False,
                )

        hfss_factory.assert_not_called()

    def test_modeler_does_not_call_backend_when_denied(self) -> None:
        instance = modeler.HFSSModeler()
        create_project = mock.Mock(name="create_empty_hfss_project")

        with mock.patch.object(instance, "_session_alive", return_value=False), mock.patch.object(
            modeler.backend, "PYAEDT_AVAILABLE", True
        ), mock.patch.object(modeler.backend, "Desktop", object()), mock.patch.object(
            modeler.backend, "create_empty_hfss_project", create_project
        ), mock.patch.object(
            modeler,
            "require_hfss_transport_compatible",
            side_effect=self.denied_error(),
        ):
            result = instance.start_hfss(log=lambda _message: None)

        self.assertFalse(result["success"])
        self.assertEqual("aedt_transport_gate", result["stage"])
        self.assertEqual(REJECTED_BUILD["reason"], result["aedt_transport_compatibility"]["reason"])
        create_project.assert_not_called()

    def test_registered_legacy_hfss_backend_never_calls_stateful_modeler(self) -> None:
        stateful_modeler = mock.Mock(spec=modeler.HFSSModeler)
        legacy_backend = modeler.HfssEngineBackend(stateful_modeler)
        logger = mock.Mock()

        direct_results = [
            legacy_backend.start(logger),
            legacy_backend.model("automs", {}, logger),
            legacy_backend.solve(logger),
            legacy_backend.report(logger),
        ]

        self.assertTrue(all(result["success"] is False for result in direct_results))
        self.assertTrue(
            all(result["launch_attempted"] is False for result in direct_results)
        )
        self.assertTrue(
            all(
                result["outcome_contract"]["scientific_success"] is False
                for result in direct_results
            )
        )

        # AutoMS is a placeholder profile with no deterministic reviewed
        # lowering. The shared runtime-profile gate must reject dispatch before
        # the legacy backend's three-step pipeline can run.
        with self.assertRaisesRegex(ValueError, "not executable"):
            legacy_backend.simulate_skill("automs", {}, logger)

        stateful_modeler.start_hfss.assert_not_called()
        stateful_modeler.model_unit_cell.assert_not_called()
        stateful_modeler.run_simulation.assert_not_called()
        stateful_modeler.generate_reports.assert_not_called()

    def test_antenna_executor_is_unconditionally_fail_closed_without_spawn(self) -> None:
        script = self.tmp_root / "generated_antenna.py"
        script.write_text("raise AssertionError('must not execute')\n", encoding="utf-8")
        with mock.patch("subprocess.run") as run:
            result = antenna_design_loop.execute_pyaedt_script(script)

        self.assertFalse(result["success"])
        self.assertEqual("legacy_generated_script_execution_blocked", result["stage"])
        self.assertFalse(result["launch_attempted"])
        self.assertEqual("hfss_simir", result["canonical_route"])
        self.assertFalse(result["outcome_contract"]["scientific_success"])
        run.assert_not_called()

    def test_app_antenna_job_ignores_direct_launch_flags(self) -> None:
        generated = {
            "success": True,
            "status": "needs_hfss_validation",
            "outcome_contract": {
                "schema": "metaclaw.simulation-outcome/v1",
                "phase": "preflight",
                "status": "hfss_handoff_prepared",
                "terminal": False,
                "operation_completed": True,
                "scientific_success": False,
            },
        }
        with mock.patch.object(
            antenna_design_loop,
            "run_antenna_design_loop",
            return_value=generated,
        ) as run_loop:
            result = simulation_app._run_antenna_design_loop_job(
                {"description": "test", "run_hfss": "true", "solve_hfss": "true"},
                log=lambda _message: None,
            )

        kwargs = run_loop.call_args.kwargs
        self.assertIs(kwargs["run_hfss"], False)
        self.assertIs(kwargs["solve_hfss"], False)
        self.assertFalse(result["hfss_launch_request"]["accepted"])
        self.assertFalse(result["hfss_launch_request"]["launch_attempted"])

    def test_geometry_translator_never_constructs_hfss_from_legacy_ir(self) -> None:
        hfss_factory = mock.Mock(name="Hfss")
        ansys_module = types.ModuleType("ansys")
        aedt_module = types.ModuleType("ansys.aedt")
        core_module = types.ModuleType("ansys.aedt.core")
        core_module.Hfss = hfss_factory
        ansys_module.aedt = aedt_module
        aedt_module.core = core_module
        fake_modules = {
            "ansys": ansys_module,
            "ansys.aedt": aedt_module,
            "ansys.aedt.core": core_module,
        }

        with mock.patch.dict(sys.modules, fake_modules):
            result = geometry_translators.HfssGeometryTranslator().translate(
                [], lambda _message: None
            )

        self.assertFalse(result["success"])
        self.assertEqual("legacy_geometry_execution_blocked", result["stage"])
        self.assertEqual("blocked", result["execution_mode"])
        self.assertFalse(result["launch_attempted"])
        self.assertFalse(result["outcome_contract"]["scientific_success"])
        hfss_factory.assert_not_called()

    def test_multiphysics_handoff_does_not_start_or_release_hfss_when_denied(self) -> None:
        step_file = self.tmp_root / "fixture.step"
        step_file.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
        start_hfss = mock.Mock(name="start_hfss")
        release_hfss = mock.Mock(name="release_hfss")

        with mock.patch.object(
            simulation_app.backend, "PYAEDT_AVAILABLE", True
        ), mock.patch.object(
            simulation_app, "_enforce_dynamic_scene_live_gate", return_value=None
        ), mock.patch.object(
            simulation_app,
            "require_hfss_transport_compatible",
            side_effect=self.denied_error(),
        ), mock.patch.object(
            simulation_app.MODELER, "start_hfss", start_hfss
        ), mock.patch.object(
            simulation_app, "_release_multiphysics_hfss_session", release_hfss
        ):
            result = simulation_app._run_multiphysics_pyaedt(
                {"step_file": str(step_file), "output_dir": str(self.tmp_root)},
                log=lambda _message: None,
            )

        self.assertFalse(result["success"])
        self.assertEqual("legacy_multiphysics_hfss_execution_blocked", result["stage"])
        self.assertFalse(result["launch_attempted"])
        start_hfss.assert_not_called()
        release_hfss.assert_not_called()

    def test_step_import_without_modeler_is_not_reported_as_success(self) -> None:
        fake_hfss = types.SimpleNamespace(modeler=None)
        with mock.patch.object(
            simulation_app.backend, "_global_hfss_instance", fake_hfss
        ), mock.patch.object(simulation_app.MODELER, "_hfss", None):
            result = simulation_app._try_import_step_into_hfss(
                str(self.tmp_root / "fixture.step"),
                log=lambda _message: None,
            )

        self.assertFalse(result["success"])
        self.assertFalse(result["imported"])
        self.assertEqual(result["status"], "hfss_modeler_unavailable")

    def test_false_importer_return_is_not_success_evidence(self) -> None:
        fake_modeler = types.SimpleNamespace(import_3d_cad=lambda _path: False)
        fake_hfss = types.SimpleNamespace(modeler=fake_modeler)
        with mock.patch.object(
            simulation_app.backend, "_global_hfss_instance", fake_hfss
        ), mock.patch.object(simulation_app.MODELER, "_hfss", None):
            result = simulation_app._try_import_step_into_hfss(
                str(self.tmp_root / "fixture.step"),
                log=lambda _message: None,
            )

        self.assertFalse(result["success"])
        self.assertFalse(result["imported"])
        self.assertEqual(result["status"], "step_import_unverified")

    def test_setup_failure_is_not_reported_as_ready(self) -> None:
        class FakeHfss:
            setups = []

            def __setitem__(self, _name, _value):
                return None

            @staticmethod
            def create_setup(_name):
                return None

            @staticmethod
            def create_linear_step_sweep(**_kwargs):
                return object()

        result = simulation_app._apply_multiphysics_hfss_setup(
            FakeHfss(),
            {"frequency_ghz": 60.0},
            log=lambda _message: None,
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "setup_unverified")
        self.assertFalse(result["setup_ready"])
        self.assertTrue(result["sweep_ready"])

    def test_multiphysics_handoff_cannot_bypass_canonical_control_plane(self) -> None:
        step_file = self.tmp_root / "fixture.step"
        step_file.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
        fake_hfss = object()
        with mock.patch.object(
            simulation_app.backend, "PYAEDT_AVAILABLE", True
        ), mock.patch.object(
            simulation_app, "_enforce_dynamic_scene_live_gate", return_value=None
        ), mock.patch.object(
            simulation_app, "require_hfss_transport_compatible", return_value={"accepted": True}
        ), mock.patch.object(
            simulation_app.MODELER, "start_hfss", return_value={"success": True}
        ), mock.patch.object(
            simulation_app.backend, "_global_hfss_instance", fake_hfss
        ), mock.patch.object(
            simulation_app,
            "_try_import_step_into_hfss",
            return_value={
                "success": False,
                "imported": False,
                "status": "step_import_unverified",
                "error": "No importer produced success evidence.",
            },
        ), mock.patch.object(
            simulation_app,
            "_apply_multiphysics_hfss_setup",
            return_value={"success": True},
        ), mock.patch(
            "hfss_readback.collect_hfss_readback",
            return_value={"success": True},
        ), mock.patch.object(
            simulation_app,
            "_release_multiphysics_hfss_session",
            return_value={"attempted": True, "released": True},
        ):
            result = simulation_app._run_multiphysics_pyaedt(
                {"step_file": str(step_file), "output_dir": str(self.tmp_root)},
                log=lambda _message: None,
            )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["stage"], "legacy_multiphysics_hfss_execution_blocked"
        )
        self.assertFalse(result["launch_attempted"])
        self.assertFalse(result["outcome_contract"]["scientific_success"])


if __name__ == "__main__":
    unittest.main()
