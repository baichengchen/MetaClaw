from __future__ import annotations

from metaclaw_core import yaml_io
from metaclaw_solvers.sionna_ris import records
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import xml.etree.ElementTree as ET
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters import AdapterLossSeverity  # noqa: E402
from adapters.sionna_adapter import SionnaRtAdapter, render_sionna_runner_script, render_sionna_scene_xml  # noqa: E402


class SionnaAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_sionna_adapter"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def load_fixture(self, name: str):
        path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / name
        return yaml_io.loads(path.read_text(encoding="utf-8"))

    def test_translates_scene_fixture_to_sionna_artifacts(self):
        simir = self.load_fixture("scene_office_ris.simir.json")
        result = SionnaRtAdapter().translate(simir, self.tmp_root)

        self.assertTrue(result.success)
        self.assertTrue(all(loss.severity != AdapterLossSeverity.ERROR for loss in result.losses))
        self.assertIn("sionna_ris_passive_geometry", [loss.code for loss in result.losses])

        artifact_paths = {Path(item.path).name for item in result.artifacts}
        self.assertIn("simir_input.yaml", artifact_paths)
        self.assertIn("scene.xml", artifact_paths)
        self.assertIn("run_sionna.py", artifact_paths)
        self.assertIn("sionna_manifest.yaml", artifact_paths)

        scene_xml = (self.tmp_root / "scene.xml").read_text(encoding="utf-8")
        self.assertIn('type="radio-material"', scene_xml)
        self.assertIn('id="mesh_node_room_floor"', scene_xml)
        self.assertIn('id="mesh_node_ris_plane"', scene_xml)
        ET.fromstring(scene_xml)

        script = (self.tmp_root / "run_sionna.py").read_text(encoding="utf-8")
        self.assertNotIn("from sionna", script)
        self.assertNotIn("PathSolver", script)
        self.assertNotIn("load_scene", script)
        self.assertIn('"launch_attempted": False', script)
        self.assertIn("native_solver_lifecycle_unimplemented", script)
        compile(script, str(self.tmp_root / "run_sionna.py"), "exec")

        manifest = records.read(self.tmp_root / "sionna_manifest.yaml", allow_legacy=False)
        self.assertEqual(manifest["adapter"]["adapter_id"], "sionna_rt")
        self.assertEqual(manifest["simir_id"], "fixture_scene_office_ris")
        self.assertEqual(manifest["execution_mode"], "translation_only")
        self.assertFalse(manifest["allow_launch"])
        self.assertFalse(manifest["launch_attempted"])
        self.assertNotIn("run_command", manifest)

    def test_rejects_non_ray_tracing_fixture(self):
        simir = self.load_fixture("object_patch.simir.json")
        result = SionnaRtAdapter().translate(simir, self.tmp_root)

        self.assertFalse(result.success)
        self.assertEqual(result.artifacts, [])
        self.assertIn("unsupported_study_type", [loss.code for loss in result.losses])

    def test_rendered_scene_xml_is_parseable(self):
        simir = self.load_fixture("scene_office_ris.simir.json")
        xml_text = render_sionna_scene_xml(simir)
        root = ET.fromstring(xml_text)
        self.assertEqual(root.tag, "scene")
        self.assertGreaterEqual(len(root.findall("shape")), 7)

    def test_rendered_script_compiles(self):
        code = compile(render_sionna_runner_script(), "run_sionna.py", "exec")
        self.assertIsNotNone(code)

    def test_inert_guard_writes_yaml_and_preserves_original_records(self):
        namespace = {"__name__": "_test_sionna_guard"}
        exec(compile(render_sionna_runner_script(), "run_sionna.py", "exec"), namespace)
        target = self.tmp_root / "sionna_result.yaml"
        stdout = StringIO()
        with patch.object(sys, "argv", ["run_sionna.py", "--output", str(target)]), redirect_stdout(stdout):
            self.assertEqual(namespace["main"](), 78)
        result = records.read(target, allow_legacy=False)
        self.assertEqual(records.decode(stdout.getvalue()), result)
        self.assertEqual(result["schema"], "metaclaw.sionna-adapter-disabled-result/2")
        self.assertFalse(result["launch_attempted"])
        self.assertFalse(result["solver_execution_verified"])
        self.assertEqual(result["failure"]["category"], "native_solver_lifecycle_unimplemented")

        original = target.with_suffix(".json")
        original.write_bytes(b'{"original":true}\n')
        current_bytes = target.read_bytes()
        with patch.object(sys, "argv", ["run_sionna.py", "--output", str(target)]):
            with self.assertRaisesRegex(ValueError, "cannot be resealed"):
                namespace["main"]()
        self.assertEqual(original.read_bytes(), b'{"original":true}\n')
        self.assertEqual(target.read_bytes(), current_bytes)
        with self.assertRaisesRegex(ValueError, "read-only"):
            SionnaRtAdapter().translate(self.load_fixture("scene_office_ris.simir.json"), self.tmp_root)


if __name__ == "__main__":
    unittest.main()
