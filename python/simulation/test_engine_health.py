from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from metaclaw_core.yaml_io import loads


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class EngineHealthTests(unittest.TestCase):
    def test_engine_health_codec_imports_without_inherited_pythonpath(self) -> None:
        import app

        with mock.patch.dict(os.environ, {"PYTHONPATH": ""}), mock.patch.dict(
            app.ENGINE_HEALTH_SPECS,
            {"codec_fixture": {"label": "Standard library probe", "checks": [["math"]],
                               "readiness_label": "Discovery only; native execution unqualified"}},
        ):
            result = app._probe_engine_health_uncached("codec_fixture")
        self.assertTrue(result["available"], result)
        self.assertEqual(result["matched_modules"], ["math"])
        self.assertFalse(result["ready_for_execution"])
        self.assertFalse(result["scientific_ready"])

    def test_engine_health_subprocess_cannot_write_managed_dependency_bytecode(self) -> None:
        import app

        completed = SimpleNamespace(returncode=0, stdout='available: true\n', stderr="")
        with mock.patch.object(app.subprocess, "run", return_value=completed) as run:
            result = app._probe_engine_health_uncached("witwin")
        self.assertTrue(result["available"])
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [sys.executable, "-B", "-c"])
        self.assertEqual(command[3], app._ENGINE_HEALTH_PROBE_SCRIPT)
        self.assertEqual(loads(command[4])["engine"], "witwin")
        self.assertEqual(run.call_args.kwargs["timeout"], app.ENGINE_HEALTH_CHECK_TIMEOUT_SECONDS)

    def test_machine_cli_reads_one_complete_yaml_document_and_keeps_diagnostics_separate(self) -> None:
        import app

        completed = SimpleNamespace(returncode=0, stdout='action: enqueue\ntasks:\n  - action: model\n    label: μ antenna\n', stderr='diagnostic only\n')
        with mock.patch.object(app, '_build_metaclaw_cli_base', return_value=(['node', 'fixture'], {})), mock.patch.object(app.subprocess, 'run', return_value=completed) as run:
            result = app._run_metaclaw_cli_yaml(['--queue-audit-yaml', 'input: fixture'])
        self.assertEqual(result['tasks'][0]['label'], 'μ antenna')
        self.assertEqual(run.call_args.kwargs['stderr'], app.subprocess.PIPE)
        completed.stdout = 'action: enqueue\naction: cancel\n'
        with mock.patch.object(app, '_build_metaclaw_cli_base', return_value=(['node', 'fixture'], {})), mock.patch.object(app.subprocess, 'run', return_value=completed):
            with self.assertRaisesRegex(RuntimeError, 'one valid YAML payload'):
                app._run_metaclaw_cli_yaml(['--queue-audit-yaml', 'input: fixture'])

    def test_legacy_filter_child_also_disables_managed_dependency_bytecode(self) -> None:
        import app

        with mock.patch.object(app.Path, "is_file", return_value=True), mock.patch.object(
            app, "run_bounded_streaming_process", return_value=SimpleNamespace(returncode=1)
        ) as run:
            result = app._run_filter_hfss_validate_job(
                {"geometry_path": "fixture.json", "fstart_hz": 1e9, "fstop_hz": 2e9},
                lambda line: None,
                None,
            )
        self.assertFalse(result["success"])
        self.assertEqual(run.call_args.args[0][:2], [sys.executable, "-B"])

    def test_repo_skill_catalog_exposes_only_bounded_ui_capability_hints(self) -> None:
        import app

        skills = {skill["key"]: skill for skill in app._load_repo_skills()}
        near_field = skills["hfss_near_field_explicit_grid"]
        far_field = skills["hfss_far_field_realized_gain"]
        comsol = skills["comsol_nearfield"]

        self.assertEqual(
            near_field["ui_simir_path"],
            "fixtures/hfss_near_field_explicit_grid.simir.json",
        )
        self.assertEqual(
            far_field["ui_simir_path"],
            "fixtures/hfss_far_field_realized_gain.simir.json",
        )
        self.assertTrue(comsol["has_embedded_problem"])
        self.assertNotIn("defaults", near_field)
        self.assertNotIn("multiphysics_problem", comsol)

    def test_harp_health_discovers_rust_binaries_without_a_python_solver(self) -> None:
        import tempfile
        import app

        spec = app.ENGINE_HEALTH_SPECS["harp_v1"]
        self.assertEqual(spec["checks"], [])
        self.assertNotIn("metaclaw_solvers", repr(spec))
        with tempfile.TemporaryDirectory() as folder:
            worker, kernel = Path(folder, "scene-worker.exe"), Path(folder, "kernel.ptx")
            worker.write_bytes(b"fixture")
            kernel.write_bytes(b"fixture")
            environment = {"METACLAW_SCENE_WORKER": str(worker), "METACLAW_HARP_KERNEL_PTX": str(kernel),
                           "METACLAW_HARP_GENERIC_WORKER": str(Path(folder, "absent-generic-worker.exe"))}
            with mock.patch.dict(os.environ, environment):
                result = app._probe_engine_health_uncached("harp_v1")
            self.assertTrue(result["available"], result)
            self.assertEqual(result["status"], "discovered")
            self.assertEqual(result["path"], os.path.abspath(worker))
            self.assertEqual(result["files"]["scene_worker"]["source"], "environment")
            self.assertTrue(result["routes"]["antenna"]["package_discovered"])
            self.assertEqual(result["routes"]["legacy_passive"]["status"], "missing_route_dependency")
            self.assertEqual(result["routes"]["legacy_passive"]["missing_files"], ["generic_worker"])
            self.assertTrue(any("METACLAW_HARP_GENERIC_WORKER" in note for note in result["notes"]))
            self.assertFalse(result["ready_for_execution"])
            self.assertFalse(result["scientific_ready"])
            kernel.unlink()
            with mock.patch.dict(os.environ, environment):
                result = app._probe_engine_health_uncached("harp_v1")
            self.assertFalse(result["available"])
            self.assertEqual(result["status"], "not_installed")
            self.assertEqual(result["missing_files"], ["scene_kernel"])
            self.assertEqual(result["modules"], {})

    def test_harp_health_finds_generic_worker_in_installed_suite(self) -> None:
        import tempfile
        import app

        with tempfile.TemporaryDirectory() as folder:
            install = Path(folder, 'installation')
            suite = install / 'metaclaw-suite'
            worker = suite / 'bin' / 'metaclaw-harp-generic-worker.exe'
            worker.parent.mkdir(parents=True)
            worker.write_bytes(b'fixture executable')
            environment = {"METACLAW_HARP_GENERIC_WORKER": "", "METACLAW_INSTALL_DIR": ""}
            for layout in ('environment', 'installation', 'suite_bundle'):
                with self.subTest(layout=layout):
                    root = Path(folder, 'checkout')
                    if layout == 'environment':
                        environment['METACLAW_INSTALL_DIR'] = str(install)
                    elif layout == 'installation':
                        environment['METACLAW_INSTALL_DIR'] = ''
                        root = install
                    else:
                        root = suite / 'designer'
                    with mock.patch.dict(os.environ, environment), mock.patch.object(app, 'PROJECT_ROOT', root):
                        result = app._probe_engine_health_uncached('harp_v1')
                    self.assertTrue(result['files']['generic_worker']['found'], result)
                    self.assertEqual(Path(result['files']['generic_worker']['path']), worker)
                    self.assertTrue(result['routes']['legacy_passive']['package_discovered'])
                    self.assertFalse(result['ready_for_execution'])
                    self.assertFalse(result['scientific_ready'])
            environment.update(METACLAW_INSTALL_DIR=str(install),
                               METACLAW_HARP_GENERIC_WORKER=str(Path(folder, 'missing-worker.exe')))
            with mock.patch.dict(os.environ, environment):
                result = app._probe_engine_health_uncached('harp_v1')
            self.assertFalse(result['files']['generic_worker']['found'])
            self.assertEqual(result['files']['generic_worker']['source'], 'environment')

    def test_harp_health_finds_scene_worker_and_kernel_in_installed_suite(self) -> None:
        import tempfile
        import app

        with tempfile.TemporaryDirectory() as folder:
            install = Path(folder, 'installation')
            suite = install / 'metaclaw-suite'
            worker = suite / 'bin' / 'metaclaw-scene-worker.exe'
            kernel = suite / 'kernels' / 'metaclaw_harp_device.ptx'
            worker.parent.mkdir(parents=True)
            kernel.parent.mkdir(parents=True)
            worker.write_bytes(b'fixture executable')
            kernel.write_bytes(b'fixture kernel')
            environment = {"METACLAW_SCENE_WORKER": "", "METACLAW_HARP_KERNEL_PTX": "",
                           "METACLAW_INSTALL_DIR": str(install)}
            with mock.patch.dict(os.environ, environment), \
                    mock.patch.object(app, 'PROJECT_ROOT', Path(folder, 'checkout')):
                result = app._probe_engine_health_uncached('harp_v1')
            self.assertTrue(result['available'], result)
            self.assertEqual(Path(result['files']['scene_worker']['path']), worker)
            self.assertEqual(Path(result['files']['scene_kernel']['path']), kernel)
            self.assertFalse(result['ready_for_execution'])
            kernel.unlink()
            with mock.patch.dict(os.environ, environment), \
                    mock.patch.object(app, 'PROJECT_ROOT', Path(folder, 'checkout')):
                result = app._probe_engine_health_uncached('harp_v1')
            self.assertFalse(result['available'])
            self.assertEqual(result['missing_files'], ['scene_kernel'])

    def test_xfdtd_backend_has_fail_closed_health_spec(self) -> None:
        import app

        self.assertIn("remcom_xfdtd", app.list_engines())
        spec = app.ENGINE_HEALTH_SPECS["remcom_xfdtd"]
        self.assertEqual(spec["label"], "Remcom XFdtd")
        self.assertTrue(any("xfsolver.exe" in item for item in spec["executable_patterns"]))
        self.assertIn("generated XFdtd fixture", spec["readiness_label"])
        self.assertIn("does not verify", spec["discovery_note"])

    @unittest.skipUnless(
        importlib.util.find_spec("ansys.aedt.core"),
        "ansys.aedt.core is not installed in this environment",
    )
    def test_hfss_health_treats_modern_pyaedt_namespace_as_primary(self) -> None:
        from app import _probe_engine_health

        result = _probe_engine_health("hfss")

        self.assertTrue(result["available"], result)
        self.assertIn("ansys.aedt.core", result["matched_modules"])
        self.assertNotIn("pyaedt", result["missing_modules"])
        self.assertIn("pyaedt", result["optional_modules"])
        self.assertEqual(result["status"], "discovered")
        self.assertFalse(result["ready_for_execution"])
        self.assertFalse(result["scientific_ready"])
        self.assertIn("Legacy route disabled", result["readiness_label"])
        self.assertIn("HFSS SimIR/canonical", result["readiness_label"])
        if "pyaedt" in result["optional_missing_modules"]:
            notes = " ".join(result["notes"])
            self.assertIn("ansys.aedt.core", notes)
            self.assertIn("supported PyAEDT namespace", notes)

    def test_close_hfss_releases_multiphysics_global_session_when_modeler_is_idle(self) -> None:
        import app
        from modules import pyaedt_integration as backend

        calls = []
        original_modeler = app.MODELER
        original_desktop = getattr(backend, "_global_desktop_instance", None)
        original_hfss = getattr(backend, "_global_hfss_instance", None)
        original_identity = getattr(backend, "_global_desktop_identity", None)
        original_release = getattr(backend, "_release_global_desktop", None)
        try:
            app.MODELER = SimpleNamespace(
                close_hfss=lambda log=None, phase=None: {
                    "success": False,
                    "error": "No MetaClaw HFSS session is currently running.",
                }
            )
            backend._global_desktop_instance = object()
            backend._global_hfss_instance = None
            expected_identity = {
                "pid": 4242,
                "create_time": 100.0,
                "executable": r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
            }
            backend._global_desktop_identity = expected_identity

            def fake_release(close_projects=True, close_desktop=True):
                calls.append((close_projects, close_desktop))
                backend._global_desktop_instance = None
                backend._global_hfss_instance = None
                return True

            backend._release_global_desktop = fake_release

            cleanup = {
                "attempted": False,
                "terminated": False,
                "released": True,
                "identity_verified": True,
                "already_stopped": True,
                "remaining_process_pids": [],
            }
            with mock.patch.object(
                app,
                "_terminate_owned_aedt_children",
                return_value=cleanup,
            ) as terminate:
                result = app._close_hfss_with_recovery(
                    job_id=None,
                    log=lambda message: None,
                )

            self.assertTrue(result["success"], result)
            self.assertEqual(calls, [(True, True)])
            self.assertTrue(result["multiphysics_release"]["released"])
            terminate.assert_called_once_with(
                log=mock.ANY,
                expected_identity=expected_identity,
            )
        finally:
            app.MODELER = original_modeler
            backend._global_desktop_instance = original_desktop
            backend._global_hfss_instance = original_hfss
            backend._global_desktop_identity = original_identity
            backend._release_global_desktop = original_release


if __name__ == "__main__":
    unittest.main()
