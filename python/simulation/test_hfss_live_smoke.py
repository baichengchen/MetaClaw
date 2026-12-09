from __future__ import annotations

from metaclaw_core import yaml_io
import sys
import tempfile
import types
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from validation.hfss_live_smoke import run_hfss_live_smoke


class FakeObject:
    def __init__(self, name: str):
        self.name = name


class FakeModeler:
    def __init__(self):
        self.boxes = []

    def create_box(self, origin, sizes, name, material):
        self.boxes.append({"origin": origin, "sizes": sizes, "name": name, "material": material})
        return FakeObject(name)


class FakeRadField:
    def __init__(self, owner):
        self.owner = owner
        self.add_calls = []
        self.edit_calls = []

    def AddRadFieldSourceGroup(self, args):
        self.add_calls.append(args)
        group_name = str(args[0]).replace("NAME:", "", 1)
        if group_name not in self.owner.radiation_children:
            self.owner.radiation_children.append(group_name)

    def EditRadFieldSourceGroup(self, *args):
        self.edit_calls.append(args)


class FakeHfss:
    last_instance = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.solution_type = kwargs.get("solution_type")
        self.modeler = FakeModeler()
        self.axis_directions = types.SimpleNamespace(YPos=4)
        self.oradfield = FakeRadField(self)
        self.odesign = object()
        self.radiation_children = []
        self.sources = []
        self.edit_sources_calls = []
        self.close_project_calls = []
        self.release_desktop_calls = []
        project = Path(kwargs["project"])
        project.parent.mkdir(parents=True, exist_ok=True)
        project.write_text("fake aedt project\n", encoding="utf-8")
        (project.parent / f"{project.stem}.aedtresults").mkdir(exist_ok=True)
        FakeHfss.last_instance = self

    @property
    def excitation_names(self):
        return list(self.sources)

    def lumped_port(self, **kwargs):
        source = f"{kwargs['name']}:1"
        self.sources.append(source)
        return FakeObject(kwargs["name"])

    def get_all_source_modes(self):
        return list(self.sources)

    def get_all_sources(self):
        return [source.split(":", 1)[0] for source in self.sources]

    def get_oo_name(self, node):
        if node is self.odesign:
            return ["Radiation"]
        return list(self.radiation_children)

    def get_oo_object(self, node, name):
        return f"{name}_node"

    def edit_sources(self, assignment, **kwargs):
        self.edit_sources_calls.append({"assignment": assignment, "kwargs": kwargs})
        return True

    def close_project(self, save=False):
        self.close_project_calls.append({"save": save})
        return True

    def release_desktop(self, **kwargs):
        self.release_desktop_calls.append(kwargs)
        return True


class FailingEditSourcesHfss(FakeHfss):
    def edit_sources(self, assignment, **kwargs):
        self.edit_sources_calls.append({"assignment": assignment, "kwargs": kwargs})
        raise RuntimeError("edit source failure")


class HfssLiveSmokeTests(unittest.TestCase):
    def test_live_smoke_skip_without_allow_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.yaml"

            def forbidden_import(name: str):
                raise AssertionError(f"should not import {name}")

            report = run_hfss_live_smoke(
                output_dir=Path(tmp) / "hfss_live",
                report_path=report_path,
                allow_launch=False,
                import_module_func=forbidden_import,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "skipped")
            self.assertEqual(report["reason"], "live_hfss_not_enabled")
            self.assertFalse(report["cleanup"]["release_desktop_called"])
            self.assertTrue(report_path.is_file())
            self.assertEqual(yaml_io.loads(report_path.read_text(encoding="utf-8"))["report"]["status"], "skipped")

    def test_live_smoke_releases_desktop_after_fake_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "hfss_live"
            report = run_hfss_live_smoke(
                output_dir=output_dir,
                report_path=Path(tmp) / "report.yaml",
                allow_launch=True,
                pyaedt_module=types.SimpleNamespace(Hfss=FakeHfss),
            )

            hfss = FakeHfss.last_instance
            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["launch_kwargs"]["solution_type"], "Terminal")
            self.assertTrue(report["launch_kwargs"]["non_graphical"])
            self.assertEqual(len(hfss.oradfield.add_calls), 1)
            self.assertIn("NAME:MetaClaw_Smoke_SourceGroup", hfss.oradfield.add_calls[0][0])
            self.assertEqual(len(hfss.edit_sources_calls), 1)
            assignment = hfss.edit_sources_calls[0]["assignment"]
            self.assertEqual(len(assignment), 2)
            self.assertIn(("0W", "0deg", True, "50ohm", "0ohm"), assignment.values())
            self.assertEqual(hfss.edit_sources_calls[0]["kwargs"]["max_available_power"], "1W")
            self.assertEqual(hfss.close_project_calls, [{"save": False}])
            self.assertEqual(hfss.release_desktop_calls, [{"close_projects": True, "close_desktop": True}])
            self.assertFalse((output_dir / "metaclaw_hfss_live_smoke.aedt").exists())
            self.assertFalse((output_dir / "metaclaw_hfss_live_smoke.aedtresults").exists())

    def test_live_smoke_releases_desktop_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_hfss_live_smoke(
                output_dir=Path(tmp) / "hfss_live",
                report_path=Path(tmp) / "report.yaml",
                allow_launch=True,
                pyaedt_module=types.SimpleNamespace(Hfss=FailingEditSourcesHfss),
            )

            hfss = FailingEditSourcesHfss.last_instance
            self.assertFalse(report["success"])
            self.assertEqual(report["status"], "failed")
            self.assertIn("edit source failure", report["message"])
            self.assertEqual(hfss.close_project_calls, [{"save": False}])
            self.assertEqual(hfss.release_desktop_calls, [{"close_projects": True, "close_desktop": True}])


if __name__ == "__main__":
    unittest.main()
