from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from materials import MaterialLibraryStore  # noqa: E402
from materials.vendor_import import (  # noqa: E402
    convert_aedt_export_to_library,
    convert_remcom_material_dir_to_library,
    discover_remcom_material_dirs,
    parse_remcom_mtl_file,
)


class MaterialVendorImportTest(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_material_vendor_import"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def test_convert_aedt_export_payload(self):
        raw = {
            "materials": {
                "Copper": {
                    "permittivity": 1,
                    "permeability": 0.999991,
                    "conductivity": 58000000,
                    "thermal_conductivity": 401,
                    "mass_density": 8933,
                },
                "FR4_epoxy": {
                    "permittivity": 4.4,
                    "dielectric_loss_tangent": 0.02,
                },
            }
        }
        payload = convert_aedt_export_to_library(raw, source_path=self.tmp_root / "aedt_export.json", tool_version="2026.1")
        store = MaterialLibraryStore(payload)

        copper = store.resolve("Copper", required_domains=["em"])
        self.assertEqual(copper.material_class, "metal")
        self.assertEqual(copper.domain("em")["conductivity"]["value"], 58000000.0)
        self.assertEqual(copper.payload["backend_mappings"]["aedt"]["native_name"], "Copper")

        fr4 = store.resolve("FR4 epoxy")
        self.assertEqual(fr4.domain("em")["loss_tangent"]["value"], 0.02)

    def test_parse_and_convert_remcom_mtl_directory(self):
        material_dir = self.tmp_root / "materials"
        material_dir.mkdir()
        (material_dir / "Brick 1-40 GHz.mtl").write_text(
            "\n".join(
                [
                    "begin_<CompositeSurfaceMaterial> Brick 1-40 GHz",
                    "Material 1",
                    "FrequencyDependentLayeredDielectric",
                    "begin_<Color>",
                    "diffuse 0.5 0.2 0.2 1.0",
                    "end_<Color>",
                    "begin_<FrequencyDependentDielectricLayer> Brick",
                    "Thickness 0.300000",
                    "ElectricParameter 1000000000.000000 3.910000 0.023800",
                    "ElectricParameter 2000000000.000000 3.910000 0.026591",
                    "end_<FrequencyDependentDielectricLayer>",
                    "end_<CompositeSurfaceMaterial>",
                ]
            ),
            encoding="utf-8",
        )
        (material_dir / "Free Space.mtl").write_text(
            "\n".join(
                [
                    "begin_<Material> Free Space",
                    "Material 3",
                    "Freespace",
                    "thickness 0.000",
                    "end_<Material>",
                ]
            ),
            encoding="utf-8",
        )

        parsed = parse_remcom_mtl_file(material_dir / "Brick 1-40 GHz.mtl")
        self.assertEqual(parsed["name"], "Brick 1-40 GHz")
        self.assertEqual(len(parsed["electric_parameters"]), 2)

        payload = convert_remcom_material_dir_to_library(material_dir)
        store = MaterialLibraryStore(payload)
        brick = store.resolve("Brick 1-40 GHz", required_domains=["em"])
        self.assertEqual(brick.domain("em")["epsilon_r"]["basis"], "tabular")
        self.assertEqual(brick.domain("em")["conductivity"]["value"][0], [1000000000.0, 0.0238])

        free_space = store.resolve("Free Space")
        self.assertEqual(free_space.material_class, "vacuum")

    def test_cli_style_convert_aedt_output_round_trip(self):
        raw_path = self.tmp_root / "aedt.json"
        output_path = self.tmp_root / "materials.yaml"
        raw_path.write_text(json.dumps({"materials": {"Air": {"permittivity": 1, "conductivity": 0}}}), encoding="utf-8")

        payload = convert_aedt_export_to_library(json.loads(raw_path.read_text(encoding="utf-8")), source_path=raw_path)
        store = MaterialLibraryStore(payload, path=output_path)
        store.save()

        reloaded = MaterialLibraryStore.load(output_path)
        self.assertEqual(reloaded.resolve("Air").id, "aedt_air")

    def test_discovers_local_remcom_material_dir_when_installed(self):
        dirs = discover_remcom_material_dirs()
        if dirs:
            self.assertTrue(any(path.name == "materials" for path in dirs))


if __name__ == "__main__":
    unittest.main()
