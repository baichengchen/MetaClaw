from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from metaclaw_core.yaml_io import loads as load_yaml, read_yaml
from simulation.validation.report_storage import read_report, canonical_report_path
from unittest import mock


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from validation.hfss_stackup_terminal_smoke import (
    _stackup_terminal_build_plan,
    _validate_stackup_terminal_build_plan,
    run_hfss_stackup_terminal_license_gated_retry,
    run_hfss_stackup_terminal_smoke,
)


class FakeObject:
    def __init__(self, name: str):
        self.name = name


class FakeSetup:
    def __init__(self, name: str):
        self.name = name
        self.props = {}
        self.update_calls = 0

    def update(self):
        self.update_calls += 1
        return True


class FakeHfss:
    last_instance = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.solution_type = kwargs.get("solution_type")
        self.created_setups = []
        self.analyze_calls = []
        self.export_calls = []
        self.save_project_calls = 0
        self.close_project_calls = []
        self.release_desktop_calls = []
        project = Path(kwargs["project"])
        project.parent.mkdir(parents=True, exist_ok=True)
        project.write_text("fake stackup terminal aedt\n", encoding="utf-8")
        (project.parent / f"{project.stem}.aedtresults").mkdir(exist_ok=True)
        FakeHfss.last_instance = self

    def create_setup(self, name, setup_type=None):
        setup = FakeSetup(name)
        setup.setup_type = setup_type
        self.created_setups.append(setup)
        return setup

    def analyze_setup(self, name):
        self.analyze_calls.append(name)
        return True

    def export_results(self, export_folder):
        self.export_calls.append(export_folder)
        export_dir = Path(export_folder)
        export_dir.mkdir(parents=True, exist_ok=True)
        exported = export_dir / "MetaClaw_Stackup_Terminal_Setup.s1p"
        exported.write_text("fake exported result\n", encoding="utf-8")
        return [str(exported)]

    def save_project(self):
        self.save_project_calls += 1
        return True

    def close_project(self, save=False):
        self.close_project_calls.append({"save": save})
        return True

    def release_desktop(self, **kwargs):
        self.release_desktop_calls.append(kwargs)
        return True


class FakePatch(FakeObject):
    def __init__(self, name: str):
        super().__init__(name)
        self.port_calls = []

    def create_lumped_port(self, reference_layer, port_name=None, **kwargs):
        self.port_calls.append({"reference_layer": reference_layer, "port_name": port_name, "kwargs": kwargs})
        return FakeObject(port_name or "FakeTerminalPort")


class FakeSignalLayer(FakeObject):
    def __init__(self, name: str):
        super().__init__(name)
        self.patch_calls = []

    def add_patch(self, **kwargs):
        self.patch_calls.append(kwargs)
        return FakePatch(kwargs.get("patch_name", "FakePatch"))


class FakeStackup3D:
    last_instance = None

    def __init__(self, hfss, frequency):
        self.hfss = hfss
        self.frequency = frequency
        self.layers = []
        self.resize_calls = []
        FakeStackup3D.last_instance = self

    def add_ground_layer(self, name, **kwargs):
        layer = FakeObject(name)
        self.layers.append(("ground", layer, kwargs))
        return layer

    def add_dielectric_layer(self, name, **kwargs):
        layer = FakeObject(name)
        self.layers.append(("dielectric", layer, kwargs))
        return layer

    def add_signal_layer(self, name, **kwargs):
        layer = FakeSignalLayer(name)
        self.layers.append(("signal", layer, kwargs))
        return layer

    def resize_around_element(self, element):
        self.resize_calls.append(element)
        return True


class HfssStackupTerminalSmokeTests(unittest.TestCase):
    def _valid_stackup_build_plan(self) -> dict:
        return _stackup_terminal_build_plan(
            project_path=Path("metaclaw_hfss_stackup_terminal_smoke.aedt"),
            design_name="MetaClaw_HFSS_StackupTerminalSmoke",
            frequency_hz=5.8e9,
            max_passes=1,
            graphical=False,
        )

    def test_stackup_terminal_smoke_skip_without_import_or_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"

            def forbidden_import(name: str):
                raise AssertionError(f"should not import {name}")

            report = run_hfss_stackup_terminal_smoke(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=report_path,
                history_path=None,
                allow_launch=False,
                preflight=False,
                import_module_func=forbidden_import,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "skipped")
            self.assertEqual(report["reason"], "live_hfss_not_enabled")
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(read_report(report_path)["status"], "skipped")

    def test_stackup_terminal_preflight_accepts_injected_modules_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_hfss_stackup_terminal_smoke(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=Path(tmp) / "report.json",
                history_path=None,
                preflight=True,
                allow_launch=False,
                include_aedt_environment_preflight=False,
                pyaedt_module=types.SimpleNamespace(Hfss=FakeHfss),
                stackup_module=types.SimpleNamespace(Stackup3D=FakeStackup3D),
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "preflight_passed")
            self.assertFalse(report["execution"]["attempted"])
            build_plan = report["stackup_build_plan"]
            self.assertEqual(build_plan["solution_type"], "Terminal")
            self.assertEqual(build_plan["frequency_expr"], "5.8GHz")
            self.assertEqual([layer["kind"] for layer in build_plan["layers"]], ["ground", "dielectric", "signal"])
            self.assertEqual(build_plan["layers"][0]["material"], "copper")
            self.assertEqual(build_plan["patch"]["name"], "MetaClaw_Stackup_Terminal_Patch")
            self.assertEqual(build_plan["port"]["reference_layer"], "MetaClaw_Ground")
            self.assertEqual(report["stackup_preflight"]["stackup_build_plan"]["setup"]["maximum_passes"], 1)
            self.assertTrue(report["stackup_build_plan_validation"]["success"])
            self.assertTrue(report["stackup_preflight"]["stackup_build_plan_validation"]["success"])
            check_names = {check["name"] for check in report["stackup_preflight"]["checks"]}
            self.assertIn("stackup_build_plan_layer_topology", check_names)
            self.assertIn("stackup_build_plan_port_reference_layer_exists", check_names)
            self.assertIn("stackup_build_plan_port_reference_layer_is_ground", check_names)
            self.assertIn("stackup_build_plan_setup_pass_contract", check_names)
            self.assertIn("pyaedt_hfss_class_callable", check_names)
            self.assertIn("stackup3d_class_callable", check_names)

    def test_stackup_terminal_build_plan_validation_rejects_bad_port_reference(self) -> None:
        build_plan = self._valid_stackup_build_plan()
        build_plan["port"]["reference_layer"] = "MissingGround"

        validation = _validate_stackup_terminal_build_plan(build_plan)

        self.assertFalse(validation["success"])
        failed = {check["name"] for check in validation["checks"] if not check["success"]}
        self.assertEqual(failed, {"stackup_build_plan_port_reference_layer_exists"})

    def test_stackup_terminal_build_plan_validation_rejects_port_on_non_ground_layer(self) -> None:
        build_plan = self._valid_stackup_build_plan()
        build_plan["port"]["reference_layer"] = "MetaClaw_Signal"

        validation = _validate_stackup_terminal_build_plan(build_plan)

        self.assertFalse(validation["success"])
        failed = {check["name"] for check in validation["checks"] if not check["success"]}
        self.assertEqual(failed, {"stackup_build_plan_port_reference_layer_is_ground"})

    def test_stackup_terminal_build_plan_validation_rejects_bad_setup_contract(self) -> None:
        build_plan = self._valid_stackup_build_plan()
        build_plan["frequency_expr"] = "6GHz"
        build_plan["setup"]["frequency"] = "6GHz"
        build_plan["setup"]["maximum_passes"] = 2
        build_plan["setup"]["minimum_converged_passes"] = 2
        build_plan["setup"]["save_fields"] = True

        validation = _validate_stackup_terminal_build_plan(build_plan)

        self.assertFalse(validation["success"])
        failed = {check["name"] for check in validation["checks"] if not check["success"]}
        self.assertIn("stackup_build_plan_frequency_expression_matches_hz", failed)
        self.assertIn("stackup_build_plan_setup_passes_positive", failed)
        self.assertIn("stackup_build_plan_setup_pass_contract", failed)

    def test_stackup_terminal_live_path_solves_exports_and_cleans_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            side_effect=[[], []],
        ):
            output_dir = Path(tmp) / "hfss_stackup"
            report = run_hfss_stackup_terminal_smoke(
                output_dir=output_dir,
                report_path=Path(tmp) / "report.json",
                history_path=None,
                allow_launch=True,
                include_aedt_environment_preflight=False,
                pyaedt_module=types.SimpleNamespace(Hfss=FakeHfss),
                stackup_module=types.SimpleNamespace(Stackup3D=FakeStackup3D),
            )

            hfss = FakeHfss.last_instance
            stackup = FakeStackup3D.last_instance
            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["launch_kwargs"]["solution_type"], "Terminal")
            self.assertTrue(report["launch_kwargs"]["non_graphical"])
            self.assertEqual(report["stackup_build_plan"]["patch"]["length_mm"], 9.57)
            self.assertEqual(report["stackup_build_plan"]["port"]["name"], "MetaClaw_Stackup_Terminal_Port")
            self.assertEqual(report["stackup_build_plan"]["setup"]["frequency"], "5.8GHz")
            self.assertTrue(report["stackup_build_plan_validation"]["success"])
            self.assertEqual(stackup.frequency, 5.8e9)
            self.assertEqual([kind for kind, _layer, _kwargs in stackup.layers], ["ground", "dielectric", "signal"])
            self.assertEqual(hfss.created_setups[0].props["Frequency"], "5.8GHz")
            self.assertEqual(hfss.created_setups[0].props["MaximumPasses"], 1)
            self.assertEqual(hfss.analyze_calls, ["MetaClaw_Stackup_Terminal_Setup"])
            self.assertTrue(report["export_check"]["success"])
            self.assertTrue(report["export_check"]["exported_files"])
            self.assertEqual(hfss.close_project_calls, [{"save": False}])
            self.assertEqual(hfss.release_desktop_calls, [{"close_projects": True, "close_desktop": True}])
            self.assertFalse((output_dir / "metaclaw_hfss_stackup_terminal_smoke.aedt").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_stackup_terminal_smoke.aedtresults").exists())
            self.assertFalse(report["cleanup"]["processes_remaining_after_cleanup"])

    def test_stackup_terminal_live_blocks_existing_hfss_before_import(self) -> None:
        existing = [
            {
                "ProcessName": "ansysedt.exe",
                "Id": 9001,
                "Path": "C:\\Program Files\\AnsysEM\\ansysedt.exe",
                "CreationDate": "20260619010101.000000-420",
            }
        ]

        def forbidden_import(name: str):
            raise AssertionError(f"should not import {name}")

        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            return_value=existing,
        ):
            report = run_hfss_stackup_terminal_smoke(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=Path(tmp) / "report.json",
                history_path=None,
                allow_launch=True,
                include_aedt_environment_preflight=False,
                import_module_func=forbidden_import,
            )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_blocked")
            self.assertEqual(report["reason"], "existing_hfss_processes")
            self.assertFalse(report["execution"]["attempted"])

    def test_stackup_terminal_live_blocks_zero_license_feature_before_launch(self) -> None:
        def forbidden_import(name: str):
            raise AssertionError(f"should not import {name}")

        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            return_value=[],
        ), mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_zero_license_preflight(),
        ):
            report = run_hfss_stackup_terminal_smoke(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=Path(tmp) / "report.json",
                history_path=None,
                allow_launch=True,
                import_module_func=forbidden_import,
            )

            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "live_preflight_blocked")
            self.assertEqual(report["reason"], "license_feature_unavailable")
            self.assertFalse(report["execution"]["attempted"])
            self.assertTrue(report["live_license_feature_gate"]["blocked"])
            self.assertEqual(report["live_license_feature_gate"]["available_count"], 0)

    def test_stackup_terminal_license_gated_retry_defers_zero_license_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            return_value=[],
        ), mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_zero_license_preflight(),
        ):
            root = Path(tmp)
            report = run_hfss_stackup_terminal_license_gated_retry(
                output_dir=root / "hfss_stackup",
                report_path=root / "retry.json",
                stackup_report_path=root / "stackup.json",
                history_path=None,
                allow_launch=True,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "deferred_license_unavailable")
            self.assertFalse(report["ready"])
            self.assertFalse(report["live_attempted"])
            self.assertFalse(report["live_success"])
            self.assertEqual(report["license_gate"]["reason"], "license_feature_unavailable")
            self.assertEqual(report["license_gate"]["available_count"], 0)
            self.assertEqual(report["retry_decision"]["decision"], "defer_before_launch")
            self.assertEqual(report["retry_decision"]["reason"], "license_feature_unavailable")
            self.assertTrue(report["retry_decision"]["live_requested"])
            self.assertFalse(report["retry_decision"]["live_attempted"])
            self.assertEqual(report["retry_decision"]["license_available_count"], 0)
            self.assertEqual(report["stackup_terminal_smoke"]["status"], "live_preflight_blocked")
            written = read_report(root / "retry.json")
            self.assertEqual(written["status"], "deferred_license_unavailable")
            self.assertEqual(written["retry_decision"]["decision"], "defer_before_launch")

    def test_stackup_terminal_license_gated_retry_reports_not_ready_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            return_value=[],
        ), mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_zero_license_preflight(),
        ):
            root = Path(tmp)
            report = run_hfss_stackup_terminal_license_gated_retry(
                output_dir=root / "hfss_stackup",
                report_path=root / "retry.json",
                stackup_report_path=root / "stackup.json",
                history_path=None,
                allow_launch=False,
                preflight_only=True,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "deferred_license_unavailable")
            self.assertFalse(report["ready"])
            self.assertFalse(report["live_attempted"])
            self.assertFalse(report["execution"]["attempted"])
            self.assertEqual(report["license_gate"]["reason"], "license_feature_unavailable")
            self.assertEqual(report["license_gate"]["available_count"], 0)
            self.assertEqual(report["retry_decision"]["decision"], "not_ready_for_supervised_launch")
            self.assertEqual(report["retry_decision"]["reason"], "license_feature_unavailable")
            self.assertFalse(report["retry_decision"]["live_requested"])
            self.assertFalse(report["retry_decision"]["live_attempted"])
            self.assertFalse(report["retry_decision"]["license_ready"])
            written = read_report(root / "retry.json")
            self.assertEqual(written["retry_decision"]["decision"], "not_ready_for_supervised_launch")

    def test_stackup_terminal_license_gated_retry_reports_ready_without_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_available_license_preflight(available_count=2),
        ):
            report = run_hfss_stackup_terminal_license_gated_retry(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=Path(tmp) / "retry.json",
                stackup_report_path=Path(tmp) / "stackup.json",
                history_path=None,
                allow_launch=False,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "ready_for_live_retry")
            self.assertTrue(report["ready"])
            self.assertFalse(report["live_attempted"])
            self.assertEqual(report["stackup_build_plan"]["solution_type"], "Terminal")
            self.assertEqual(report["stackup_build_plan"]["setup"]["maximum_passes"], 1)
            self.assertTrue(report["stackup_build_plan_validation"]["success"])
            self.assertEqual(report["license_gate"]["available_count"], 2)
            self.assertEqual(report["retry_decision"]["decision"], "ready_for_supervised_launch")
            self.assertFalse(report["retry_decision"]["live_requested"])
            self.assertTrue(report["retry_decision"]["license_ready"])

    def test_stackup_terminal_license_gated_retry_delegates_when_ready_and_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            side_effect=[[], []],
        ), mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_available_license_preflight(available_count=1),
        ):
            report = run_hfss_stackup_terminal_license_gated_retry(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=Path(tmp) / "retry.json",
                stackup_report_path=Path(tmp) / "stackup.json",
                history_path=None,
                allow_launch=True,
                pyaedt_module=types.SimpleNamespace(Hfss=FakeHfss),
                stackup_module=types.SimpleNamespace(Stackup3D=FakeStackup3D),
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "live_retry_completed")
            self.assertTrue(report["ready"])
            self.assertTrue(report["live_attempted"])
            self.assertTrue(report["live_success"])
            self.assertEqual(report["stackup_terminal_smoke"]["status"], "completed")
            self.assertEqual(report["retry_decision"]["decision"], "live_completed")
            self.assertTrue(report["retry_decision"]["live_requested"])
            self.assertTrue(report["retry_decision"]["live_attempted"])

    def test_stackup_terminal_live_license_override_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            side_effect=[[], []],
        ), mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_zero_license_preflight(),
        ):
            report = run_hfss_stackup_terminal_smoke(
                output_dir=Path(tmp) / "hfss_stackup",
                report_path=Path(tmp) / "report.json",
                history_path=None,
                allow_launch=True,
                allow_unavailable_license_feature=True,
                pyaedt_module=types.SimpleNamespace(Hfss=FakeHfss),
                stackup_module=types.SimpleNamespace(Stackup3D=FakeStackup3D),
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertFalse(report["live_license_feature_gate"]["blocked"])
            self.assertTrue(report["live_license_feature_gate"]["allow_unavailable_license_feature"])
            self.assertEqual(report["live_license_feature_gate"]["available_count"], 0)

    def test_stackup_terminal_history_preserves_blocked_and_preflight_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "validation.hfss_generated_runner_smoke._hfss_processes",
            return_value=[],
        ), mock.patch(
            "validation.hfss_stackup_terminal_smoke._run_stackup_terminal_preflight",
            return_value=_zero_license_preflight(),
        ):
            root = Path(tmp)
            report_path = root / "latest.json"
            history_path = root / "history.json"
            output_dir = root / "hfss_stackup"
            first = run_hfss_stackup_terminal_smoke(
                output_dir=output_dir,
                report_path=report_path,
                history_path=history_path,
                preflight=True,
            )
            self.assertEqual(first["status"], "preflight_passed")

            second = run_hfss_stackup_terminal_smoke(
                output_dir=output_dir,
                report_path=report_path,
                history_path=history_path,
                allow_launch=True,
                pyaedt_module=types.SimpleNamespace(Hfss=FakeHfss),
                stackup_module=types.SimpleNamespace(Stackup3D=FakeStackup3D),
            )

            self.assertEqual(second["status"], "live_preflight_blocked")
            history = read_report(history_path)
            self.assertEqual(history["record_count"], 2)
            self.assertEqual(history["preflight_passed_count"], 1)
            self.assertEqual(history["live_blocked_count"], 1)
            self.assertEqual(history["license_probe_checked_count"], 2)
            self.assertEqual(history["latest_license_available_count"], 0)
            self.assertEqual([record["status"] for record in history["records"]], ["preflight_passed", "live_preflight_blocked"])
            self.assertEqual([record["license_available_count"] for record in history["records"]], [0, 0])
            self.assertEqual(history["latest_live_block"]["reason"], "license_feature_unavailable")


def _zero_license_preflight() -> dict:
    return _available_license_preflight(available_count=0)


def _available_license_preflight(*, available_count: int) -> dict:
    return {
        "success": True,
        "checks": [],
        "warnings": [],
        "errors": [],
        "diagnostics": {
            "aedt_environment": {
                "success": True,
                "diagnostics": {
                    "license_feature_probe": {
                        "completed": True,
                        "feature": "electronics_desktop",
                        "available_count": available_count,
                    }
                },
            }
        },
    }


if __name__ == "__main__":
    unittest.main()
