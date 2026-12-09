from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import modeler
from modules import pyaedt_integration as backend


class _SetupOnlyHfss:
    existing_analysis_setups = ["Setup1"]
    existing_analysis_sweeps = ["Setup1 : Sweep1"]
    nominal_sweep = "Setup1 : Sweep1"
    post = SimpleNamespace(get_solution_data=lambda **_: None)
    odesktop = None

    def get_traces_for_plot(self):
        return ["dB(S(1,1))"]


class _SolvedHfss(_SetupOnlyHfss):
    def analyze(self, **_kwargs):
        return True

    def is_solved(self, _setup_name="Setup1"):
        return True


class HfssRuntimeHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._backend_session = {
            "desktop": backend._global_desktop_instance,
            "hfss": backend._global_hfss_instance,
            "port": backend._global_hfss_grpc_port,
            "identity": backend._global_desktop_identity,
        }
        self._transport_gate_patch = mock.patch.object(
            backend,
            "require_hfss_transport_compatible",
            return_value={
                "accepted": True,
                "canonical_executable": r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
            },
        )
        self._transport_gate_patch.start()
        with modeler._TIMED_OUT_HFSS_CALLS_LOCK:
            self._timed_out_call_events = set(modeler._TIMED_OUT_HFSS_CALL_EVENTS)
            modeler._TIMED_OUT_HFSS_CALL_EVENTS.clear()

    def tearDown(self) -> None:
        self._transport_gate_patch.stop()
        backend._global_desktop_instance = self._backend_session["desktop"]
        backend._global_hfss_instance = self._backend_session["hfss"]
        backend._global_hfss_grpc_port = self._backend_session["port"]
        backend._global_desktop_identity = self._backend_session["identity"]
        with modeler._TIMED_OUT_HFSS_CALLS_LOCK:
            modeler._TIMED_OUT_HFSS_CALL_EVENTS.clear()
            modeler._TIMED_OUT_HFSS_CALL_EVENTS.update(self._timed_out_call_events)

    @staticmethod
    def _aedt_identity(pid: int = 4242, create_time: float = 100.0) -> dict:
        return {
            "pid": pid,
            "create_time": create_time,
            "executable": r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
        }

    def test_production_profile_materials_are_created_with_declared_assumptions(self) -> None:
        class Materials:
            mat_names_aedt = []
            material_keys = {}

            def __init__(self) -> None:
                self.created = {}

            def add_material(self, name):
                material = SimpleNamespace()
                self.created[name] = material
                return material

        for name, permittivity in (
            ("HP PA 12", 2.55),
            ("HP 3D HR PA 12", 2.57),
        ):
            materials = Materials()
            hfss = SimpleNamespace(materials=materials)
            self.assertEqual(name, backend._ensure_hfss_material(hfss, name))
            created = materials.created[name]
            self.assertEqual(permittivity, created.permittivity)
            self.assertEqual(0.0, created.dielectric_loss_tangent)
            self.assertEqual(0.0, created.conductivity)

    def test_grpc_is_the_default_backend(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(backend._env_flag("METACLAW_PREFER_PYAEDT_COM", False))
        with mock.patch.dict(os.environ, {"METACLAW_PREFER_PYAEDT_COM": "true"}, clear=True):
            self.assertTrue(backend._env_flag("METACLAW_PREFER_PYAEDT_COM", False))

    def test_native_project_paths_are_collision_safe(self) -> None:
        first = Path(backend._new_hfss_project_path("Shared Project"))
        second = Path(backend._new_hfss_project_path("Shared Project"))
        model = modeler.HFSSModeler()
        third = Path(model._project_path("Shared Project"))
        fourth = Path(model._project_path("Shared Project"))

        self.assertNotEqual(first, second)
        self.assertNotEqual(third, fourth)
        for candidate in (first, second, third, fourth):
            self.assertEqual(candidate.suffix, ".aedt")
            self.assertRegex(candidate.stem, r"^Shared_Project_[0-9a-f]{32}$")

    def test_fabrication_step_holds_modeler_lock_through_native_export(self) -> None:
        export_called = threading.Event()
        result_box = {}

        class FakeHfss:
            @staticmethod
            def export_3d_model(*, file_name, file_path, **_kwargs):
                export_called.set()
                (Path(file_path) / file_name).write_bytes(b"native-step")
                return True

        hfss_modeler = modeler.HFSSModeler()
        hfss_modeler._state.hfss_running = True
        hfss_modeler._state.skill_key = "millimirror"
        hfss_modeler._hfss = FakeHfss()

        with tempfile.TemporaryDirectory() as temporary_directory, mock.patch.object(
            hfss_modeler,
            "_session_alive",
            return_value=True,
        ):
            output_directory = Path(temporary_directory)

            def export() -> None:
                result_box["result"] = hfss_modeler.export_fabrication_step(
                    expected_skill_key="millimirror",
                    output_directory=output_directory,
                    file_name="millimirror.step",
                )

            hfss_modeler._lock.acquire()
            worker = threading.Thread(target=export, daemon=True)
            try:
                worker.start()
                self.assertFalse(export_called.wait(timeout=0.15))
            finally:
                hfss_modeler._lock.release()
            worker.join(timeout=5)

            self.assertFalse(worker.is_alive())
            self.assertTrue(export_called.is_set())
            self.assertTrue(result_box["result"]["success"])
            self.assertEqual(
                Path(result_box["result"]["step_file"]).read_bytes(),
                b"native-step",
            )

    def test_isolated_hfss_constructor_never_reuses_an_existing_desktop(self) -> None:
        factory = mock.Mock(return_value=object())
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Hfss", factory
        ):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._new_isolated_hfss(
                    project="Project.aedt",
                    design="Design1",
                    solution_type="Modal",
                )

        factory.assert_not_called()

    def test_missing_managed_desktop_refuses_arbitrary_attach(self) -> None:
        desktop_factory = mock.Mock()
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Desktop", desktop_factory
        ), mock.patch.object(backend, "_global_desktop_instance", None):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._ensure_managed_desktop(new_desktop=False)
        desktop_factory.assert_not_called()

    def test_stale_desktop_rebind_requires_complete_stored_identity(self) -> None:
        stale = SimpleNamespace(aedt_process_id=4242)
        desktop_factory = mock.Mock()
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Desktop", desktop_factory
        ), mock.patch.object(backend, "_global_desktop_instance", stale), mock.patch.object(
            backend, "_global_desktop_identity", None
        ), mock.patch.object(backend, "_is_desktop_instance_alive", return_value=False):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._ensure_managed_desktop(new_desktop=False)

        desktop_factory.assert_not_called()

    def test_stale_desktop_rebind_refuses_pid_reuse_identity_mismatch(self) -> None:
        stale = SimpleNamespace(aedt_process_id=4242)
        desktop_factory = mock.Mock()
        expected = self._aedt_identity()
        observed_reused_pid = self._aedt_identity(create_time=200.0)
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Desktop", desktop_factory
        ), mock.patch.object(backend, "_global_desktop_instance", stale), mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(backend, "_is_desktop_instance_alive", return_value=False), mock.patch.object(
            backend, "_capture_aedt_process_identity", return_value=observed_reused_pid
        ):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._ensure_managed_desktop(new_desktop=False)

        desktop_factory.assert_not_called()

    def test_stale_desktop_rebind_accepts_only_exact_identity(self) -> None:
        stale = SimpleNamespace(aedt_process_id=4242)
        rebound = SimpleNamespace(
            aedt_process_id=4242,
            port=50051,
            odesktop=SimpleNamespace(GetProcessID=lambda: 4242),
        )
        desktop_factory = mock.Mock(return_value=rebound)
        expected = self._aedt_identity()
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Desktop", desktop_factory
        ), mock.patch.object(backend, "_global_desktop_instance", stale), mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(backend, "_is_desktop_instance_alive", return_value=False), mock.patch.object(
            backend, "_capture_aedt_process_identity", side_effect=[expected, expected]
        ):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._ensure_managed_desktop(new_desktop=False)

        desktop_factory.assert_not_called()

    def test_identity_mismatch_falls_back_only_to_new_isolated_desktop(self) -> None:
        stale = SimpleNamespace(aedt_process_id=4242)
        fresh = SimpleNamespace(aedt_process_id=5252, port=50052)
        desktop_factory = mock.Mock(return_value=fresh)
        expected = self._aedt_identity()
        reused = self._aedt_identity(create_time=200.0)
        fresh_identity = self._aedt_identity(pid=5252, create_time=300.0)
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Desktop", desktop_factory
        ), mock.patch.object(backend, "PREFER_PYAEDT_COM", False), mock.patch.object(
            backend, "_global_desktop_instance", stale
        ), mock.patch.object(backend, "_global_desktop_identity", expected), mock.patch.object(
            backend, "_is_desktop_instance_alive", return_value=False
        ), mock.patch.object(
            backend, "_capture_aedt_process_identity", side_effect=[reused, fresh_identity]
        ):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._ensure_managed_desktop(new_desktop=True)

        desktop_factory.assert_not_called()

    def test_rebind_refuses_handle_that_returns_a_different_pid(self) -> None:
        stale = SimpleNamespace(aedt_process_id=4242)
        wrong = SimpleNamespace(
            aedt_process_id=9999,
            port=50051,
            odesktop=SimpleNamespace(GetProcessID=lambda: 9999),
        )
        desktop_factory = mock.Mock(return_value=wrong)
        expected = self._aedt_identity()
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
            backend, "Desktop", desktop_factory
        ), mock.patch.object(backend, "_global_desktop_instance", stale), mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(backend, "_is_desktop_instance_alive", return_value=False), mock.patch.object(
            backend, "_capture_aedt_process_identity", return_value=expected
        ):
            with self.assertRaisesRegex(
                backend.LegacyHfssExecutionDisabled, "hash-bound"
            ):
                backend._ensure_managed_desktop(new_desktop=False)

        desktop_factory.assert_not_called()

    def test_global_release_refuses_identity_mismatch_without_touching_process(self) -> None:
        release = mock.Mock()
        desktop = SimpleNamespace(aedt_process_id=4242, release_desktop=release)
        expected = self._aedt_identity()
        reused = self._aedt_identity(create_time=200.0)
        with mock.patch.object(backend, "_global_desktop_instance", desktop), mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(
            backend, "_capture_aedt_process_identity", return_value=reused
        ), mock.patch.object(backend, "_is_windows_pid_alive", return_value=True):
            result = backend._release_global_desktop()
            self.assertIs(backend._global_desktop_instance, desktop)
            self.assertEqual(expected, backend._global_desktop_identity)

        self.assertFalse(result)
        release.assert_not_called()

    def test_global_release_callback_is_not_process_exit_evidence(self) -> None:
        release = mock.Mock(return_value=True)
        desktop = SimpleNamespace(aedt_process_id=4242, release_desktop=release)
        expected = self._aedt_identity()
        with mock.patch.object(
            backend, "_global_desktop_instance", desktop
        ), mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(
            backend, "_capture_aedt_process_identity", return_value=expected
        ):
            result = backend._release_global_desktop()
            self.assertIs(backend._global_desktop_instance, desktop)
            self.assertEqual(backend._global_desktop_identity, expected)

        self.assertFalse(result)
        release.assert_called_once()

    def test_global_release_clears_handles_only_after_verified_exit(self) -> None:
        release = mock.Mock(return_value=True)
        desktop = SimpleNamespace(aedt_process_id=4242, release_desktop=release)
        expected = self._aedt_identity()
        with mock.patch.object(
            backend, "_global_desktop_instance", desktop
        ), mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(
            backend,
            "_capture_aedt_process_identity",
            side_effect=[expected, None],
        ), mock.patch.object(
            backend, "_is_windows_pid_alive", return_value=False
        ):
            result = backend._release_global_desktop()
            self.assertIsNone(backend._global_desktop_instance)
            self.assertIsNone(backend._global_desktop_identity)

        self.assertTrue(result)
        release.assert_called_once()

    def test_hfss_mock_mode_is_removed(self) -> None:
        for name in (
            "_hfss_mock_enabled",
            "_mark_hfss_synthetic_result",
            "_is_hfss_synthetic_result",
            "_resolve_mock_response_profile",
            "HFSS_DEFAULT_MOCK_RESPONSE",
        ):
            self.assertFalse(hasattr(backend, name), name)
        self.assertFalse(hasattr(backend.PyAEDTSimulator, "_generate_mock_results"))
        self.assertFalse(hasattr(modeler.HFSSModeler, "_mock_model_unit_cell"))

    def test_missing_pyaedt_complete_wrapper_fails_closed_without_synthetic_data(self) -> None:
        simulator_factory = mock.Mock(name="PyAEDTSimulator")
        with mock.patch.object(backend, "PYAEDT_AVAILABLE", False), mock.patch.object(
            backend, "PyAEDTSimulator", simulator_factory
        ), mock.patch.object(backend.pd.DataFrame, "to_csv") as to_csv:
            result = backend.run_complete_hfss_simulation()

        self.assertFalse(result["success"])
        self.assertIn("PyAEDT/HFSS is unavailable", result["error"])
        self.assertNotIn("data", result)
        self.assertNotIn("status", result)
        self.assertNotIn("synthetic", result)
        self.assertNotIn("mock", result)
        simulator_factory.assert_not_called()
        to_csv.assert_not_called()

    def test_modeler_missing_pyaedt_fails_closed_without_synthetic_model(self) -> None:
        instance = modeler.HFSSModeler()
        skill = {
            "key": "fixture",
            "label": "Fixture",
            "status": "production",
            "implemented": True,
            "ui_enabled": True,
            "hfss_pattern": "passive_cuboid",
            "skill_file": "fixture.json",
            "hfss": {"mock_response": {"q_factor": 12, "loss": 0.1}},
        }
        params = {
            "frequency_ghz": 10.0,
            "cell_width": 1.0,
            "cell_height": 1.0,
            "substrate_material": "air",
            "substrate_er": 1.0,
            "substrate_thickness": 1.0,
        }
        model_basic = mock.Mock(name="model_unit_cell_basic")
        with mock.patch.object(instance, "get_skill", return_value=skill), mock.patch.object(
            instance, "_merge_params", return_value=params
        ), mock.patch.object(instance, "_session_alive", return_value=False), mock.patch.object(
            modeler.backend, "PYAEDT_AVAILABLE", False
        ), mock.patch.object(
            modeler.backend, "model_unit_cell_basic", model_basic
        ):
            result = instance.model_unit_cell("fixture", {}, lambda _message: None)

        self.assertFalse(result["success"])
        self.assertIn("PyAEDT/HFSS is not available", result["error"])
        self.assertNotIn("status", result)
        self.assertNotIn("synthetic", result)
        self.assertNotIn("mock_response", result)
        model_basic.assert_not_called()
        self.assertFalse(instance._state.simulation_started)
        self.assertIsNone(instance._state.last_result)

    def test_crash_proof_wrapper_is_blocked_before_constructing_simulator(self) -> None:
        simulator_factory = mock.Mock(name="PyAEDTSimulator")
        with mock.patch.object(backend, "PyAEDTSimulator", simulator_factory):
            result = backend.simulate_unit_cell_crash_proof()

        self.assertFalse(result["success"])
        self.assertEqual(
            "legacy_solver_execution_disabled", result["failure"]["category"]
        )
        self.assertFalse(result["launch_attempted"])
        simulator_factory.assert_not_called()

    def test_live_available_complete_wrapper_is_blocked_before_csv_export(self) -> None:
        tmp_root = HERE.parent.parent / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as directory:
            output_dir = Path(directory)
            fake_simulator = SimpleNamespace(
                simulate_unit_cell_complete=lambda *_args, **_kwargs: {
                    "frequencies": [9.0, 10.0, 11.0],
                    "s11": [0.1, 0.2, 0.1],
                    "s21": [0.9, 0.8, 0.9],
                },
                results_dirs={"sparameters": output_dir},
                last_error=None,
            )
            with mock.patch.object(backend, "PYAEDT_AVAILABLE", True), mock.patch.object(
                backend, "PyAEDTSimulator", return_value=fake_simulator
            ), mock.patch.object(backend.pd.DataFrame, "to_csv") as to_csv:
                result = backend.run_complete_hfss_simulation()

            to_csv.assert_not_called()
            self.assertEqual([], list(output_dir.glob("sparameters_*.csv")))

        self.assertFalse(result["success"])
        self.assertEqual(
            "legacy_solver_execution_disabled", result["failure"]["category"]
        )
        self.assertFalse(result["launch_attempted"])

    def test_setup_existence_is_not_solve_evidence(self) -> None:
        simulator = backend.PyAEDTSimulator.__new__(backend.PyAEDTSimulator)
        simulator.hfss = _SetupOnlyHfss()
        simulator.simulation_solved = True

        result = simulator.generate_simulation_report()

        self.assertFalse(result["success"])
        self.assertEqual(
            "legacy_solver_execution_disabled", result["failure"]["category"]
        )
        self.assertFalse(result["launch_attempted"])

    def test_analysis_requires_and_accepts_actual_solution_evidence(self) -> None:
        simulator = backend.PyAEDTSimulator.__new__(backend.PyAEDTSimulator)
        simulator.hfss = _SolvedHfss()

        with self.assertRaisesRegex(
            backend.LegacyHfssExecutionDisabled, "hash-bound"
        ):
            simulator._run_hfss_analysis("Setup1")

    def test_solver_error_token_catches_aedt_setup_failure(self) -> None:
        simulator = backend.PyAEDTSimulator.__new__(backend.PyAEDTSimulator)
        simulator.hfss = None

        failure = simulator._solver_failure_from_messages(
            after_messages=["HFSS: Error in Solving Setup Setup1"],
        )

        self.assertIn("Error in Solving Setup", failure)

    @staticmethod
    def _owned_modeler() -> modeler.HFSSModeler:
        instance = modeler.HFSSModeler.__new__(modeler.HFSSModeler)
        instance._owned_process = None
        instance._state = modeler.SessionState(
            hfss_running=True,
            session_owned=True,
            owned_pid=4242,
            owned_process_create_time=100.0,
            owned_process_executable=r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
        )
        return instance

    def test_force_kill_refuses_pid_identity_mismatch(self) -> None:
        import psutil

        instance = self._owned_modeler()
        observed = {
            "pid": 4242,
            "create_time": 200.0,
            "executable": r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
        }
        with mock.patch.object(
            modeler, "_capture_process_identity", return_value=observed
        ), mock.patch.object(psutil, "Process") as process:
            result = instance._terminate_owned_process()

        self.assertTrue(result["refused"])
        self.assertFalse(result["terminated"])
        process.assert_not_called()

    def test_force_kill_refuses_when_identity_cannot_be_proven(self) -> None:
        instance = self._owned_modeler()
        with mock.patch.object(modeler, "_capture_process_identity", return_value=None), mock.patch.object(
            modeler.backend, "_is_windows_pid_alive", return_value=True
        ), mock.patch.object(modeler.subprocess, "run") as run:
            result = instance._terminate_owned_process()

        self.assertTrue(result["refused"])
        self.assertIn("Could not prove", result["reason"])
        run.assert_not_called()

    def test_force_kill_allows_only_matching_ansysedt_identity(self) -> None:
        import psutil

        instance = self._owned_modeler()
        observed = {
            "pid": 4242,
            "create_time": 100.0,
            "executable": r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
        }
        with mock.patch.object(
            modeler,
            "_capture_process_identity",
            side_effect=[observed, observed, None],
        ), mock.patch.object(psutil, "pid_exists", return_value=False), mock.patch.object(
            psutil, "Process"
        ) as process_factory, mock.patch.object(
            psutil, "wait_procs"
        ) as wait_procs:
            process = process_factory.return_value
            wait_procs.return_value = ([process], [])
            result = instance._terminate_owned_process()

        self.assertTrue(result["terminated"])
        process_factory.assert_called_once_with(4242)
        process.terminate.assert_called_once_with()
        process.kill.assert_not_called()

    def test_process_signal_is_not_exit_evidence(self) -> None:
        import psutil

        instance = self._owned_modeler()
        observed = self._aedt_identity()
        with mock.patch.object(
            modeler,
            "_capture_process_identity",
            side_effect=[observed, observed, observed, observed],
        ), mock.patch.object(psutil, "Process") as process_factory, mock.patch.object(
            psutil, "wait_procs"
        ) as wait_procs:
            process = process_factory.return_value
            wait_procs.return_value = ([], [process])
            result = instance._terminate_owned_process()

        self.assertFalse(result["terminated"])
        self.assertFalse(result["already_stopped"])
        self.assertIn("remained live", result["reason"])
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()

    def test_graceful_modeler_close_requires_verified_process_exit(self) -> None:
        instance = self._owned_modeler()
        instance._lock = threading.RLock()
        with mock.patch.object(instance, "_session_alive", return_value=True), mock.patch.object(
            instance, "_close_handle_with_timeout", return_value=(True, None)
        ) as close_handle, mock.patch.object(
            instance,
            "_terminate_owned_process",
            return_value={
                "terminated": False,
                "already_stopped": False,
                "refused": True,
                "reason": "The live process identity could not be verified.",
            },
        ) as terminate, mock.patch.object(
            instance, "_drop_backend_session_references"
        ) as drop_references, mock.patch.object(
            instance, "_reset_session_state"
        ) as reset_state:
            result = instance.close_hfss(log=lambda _message: None)

        self.assertFalse(result["success"])
        self.assertTrue(result["force_close_refused"])
        close_handle.assert_called_once()
        terminate.assert_called_once()
        drop_references.assert_not_called()
        reset_state.assert_not_called()

    def test_graceful_modeler_close_accepts_independently_verified_exit(self) -> None:
        instance = self._owned_modeler()
        instance._lock = threading.RLock()
        with mock.patch.object(instance, "_session_alive", return_value=True), mock.patch.object(
            instance, "_close_handle_with_timeout", return_value=(True, None)
        ), mock.patch.object(
            instance,
            "_terminate_owned_process",
            return_value={
                "terminated": False,
                "already_stopped": True,
                "refused": False,
                "reason": "The launch-bound process exited.",
            },
        ), mock.patch.object(
            instance, "_drop_backend_session_references"
        ) as drop_references, mock.patch.object(
            instance, "_reset_session_state"
        ) as reset_state:
            result = instance.close_hfss(log=lambda _message: None)

        self.assertTrue(result["success"])
        self.assertNotIn("forced", result)
        drop_references.assert_called_once()
        reset_state.assert_called_once()

    def test_backend_watchdog_timeout_is_never_reported_as_operation_success(self) -> None:
        instance = modeler.HFSSModeler.__new__(modeler.HFSSModeler)
        release_worker = threading.Event()

        def blocked_target():
            release_worker.wait(timeout=5)
            return {"success": True}

        try:
            with mock.patch.object(
                instance, "_requires_hfss_thread_affinity", return_value=False
            ), mock.patch.object(
                instance,
                "_force_close_without_lock",
                return_value={
                    "success": True,
                    "forced": True,
                    "requires_modeler_reset": True,
                },
            ):
                result = instance._run_backend_call_with_watchdog(
                    target=blocked_target,
                    log=lambda _message: None,
                    timeout_sec=0,
                    heartbeat_sec=1,
                    timeout_reason="fixture timeout",
                )

            self.assertFalse(result["success"])
            self.assertEqual(result["status"], "timeout")
            self.assertEqual(result["error"], "fixture timeout")
            self.assertTrue(result["cleanup_success"])
            self.assertTrue(result["requires_modeler_reset"])
        finally:
            release_worker.set()
            deadline = time.time() + 2
            while time.time() < deadline:
                active, _completed = modeler._timed_out_hfss_call_barrier_status()
                if not active:
                    break
                time.sleep(0.01)

    def test_startup_timeout_adopts_only_backend_launch_identity_for_cleanup(self) -> None:
        instance = modeler.HFSSModeler.__new__(modeler.HFSSModeler)
        instance._state = modeler.SessionState(params={})
        instance._desktop = None
        instance._hfss = None
        instance._owned_process = None
        expected = self._aedt_identity()

        def verify_adopted_identity():
            self.assertTrue(instance._state.session_owned)
            self.assertEqual(instance._state.owned_pid, expected["pid"])
            self.assertEqual(
                instance._state.owned_process_create_time,
                expected["create_time"],
            )
            self.assertEqual(
                instance._state.owned_process_executable,
                expected["executable"],
            )
            return {
                "terminated": False,
                "already_stopped": True,
                "refused": False,
            }

        with mock.patch.object(
            backend, "_global_desktop_identity", expected
        ), mock.patch.object(
            backend, "_global_desktop_instance", object()
        ), mock.patch.object(
            modeler, "_capture_process_identity", return_value=expected
        ), mock.patch.object(
            instance,
            "_terminate_owned_process",
            side_effect=verify_adopted_identity,
        ), mock.patch.object(
            instance, "_invalidate_hfss_worker"
        ), mock.patch.object(
            instance, "_drop_backend_session_references"
        ), mock.patch.object(
            instance, "_reset_session_state"
        ):
            result = instance._force_close_without_lock(
                log=lambda _message: None,
                reason="startup timeout",
            )

        self.assertTrue(result["success"])
        self.assertTrue(result["forced"])

    def test_new_hfss_session_is_blocked_while_timed_out_worker_is_active(self) -> None:
        finished = threading.Event()
        modeler._register_timed_out_hfss_call(finished)
        instance = modeler.HFSSModeler.__new__(modeler.HFSSModeler)
        instance._lock = threading.RLock()
        try:
            with mock.patch.object(backend, "create_empty_hfss_project") as create_project:
                result = instance.start_hfss(log=lambda _message: None)

            self.assertFalse(result["success"])
            self.assertEqual(result["status"], "stale_worker_quarantine")
            self.assertTrue(result["requires_process_restart"])
            create_project.assert_not_called()
        finally:
            finished.set()
            modeler._timed_out_hfss_call_barrier_status()

    def test_global_force_close_never_enumerates_or_kills_processes(self) -> None:
        with mock.patch.object(backend, "_release_global_desktop", return_value=True) as release:
            self.assertTrue(backend.force_close_all_hfss())
        release.assert_called_once_with(close_projects=True, close_desktop=True)


if __name__ == "__main__":
    unittest.main()
