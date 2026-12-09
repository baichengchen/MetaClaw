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

from materials import (  # noqa: E402
    COMMON_MATERIAL_IDS,
    MaterialLibraryStore,
    common_material_seed_payload,
    merge_material_library_payloads,
    seed_common_materials_to_library,
    validate_library_payload,
)
from simir import geometry_ir_to_simir  # noqa: E402


def base_glass_payload():
    return {
        "schema_version": "metaclaw.material-library/0.1",
        "generated_at": "2026-06-18T00:00:00Z",
        "sources": [
            {
                "id": "source_vendor_fixture",
                "kind": "vendor_library",
                "name": "Fixture vendor material library",
                "license_note": "Fixture data only.",
            }
        ],
        "materials": [
            {
                "id": "vendor_glass",
                "name": "Glass",
                "aliases": ["glass"],
                "class": "dielectric",
                "composition": None,
                "em": {
                    "epsilon_r": {"value": 5.5, "unit": "1", "basis": "constant", "source_id": "source_vendor_fixture"},
                    "conductivity": {"value": 0.02, "unit": "S/m", "basis": "constant", "source_id": "source_vendor_fixture"},
                },
                "provenance": {"source_ids": ["source_vendor_fixture"], "confidence": "vendor"},
            }
        ],
    }


class CommonMaterialSeedTest(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_common_material_seed"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def test_common_seed_payload_validates_and_resolves_core_aliases(self):
        payload = common_material_seed_payload()
        validate_library_payload(payload)
        store = MaterialLibraryStore(payload)

        self.assertTrue(set(COMMON_MATERIAL_IDS).issubset(set(store.material_ids())))
        for query, expected_id in [
            ("air", "air_dry_20c"),
            ("copper", "copper_annealed_20c"),
            ("FR-4", "fr4_generic_rf_estimate"),
            ("plastic bag", "ldpe_plastic_bag_generic"),
            ("paper box", "paper_cardboard_dry_generic"),
            ("fruit", "water_rich_fruit_generic_2_45ghz"),
            ("human body", "human_body_tissue_generic_2_45ghz"),
            ("glass", "soda_lime_glass_itu_p2040_60ghz"),
        ]:
            with self.subTest(query=query):
                self.assertEqual(store.resolve(query, required_domains=["em"]).id, expected_id)

    def test_merge_preserves_existing_vendor_aliases_and_adds_non_colliding_seeds(self):
        merged = merge_material_library_payloads([base_glass_payload()])
        store = MaterialLibraryStore(merged)

        self.assertEqual(store.resolve("glass", required_domains=["em"]).id, "vendor_glass")
        self.assertEqual(store.resolve("window glass", required_domains=["em"]).id, "soda_lime_glass_itu_p2040_60ghz")
        self.assertEqual(store.resolve("human body", required_domains=["em"]).id, "human_body_tissue_generic_2_45ghz")

    def test_seed_common_materials_to_library_round_trip(self):
        base_path = self.tmp_root / "base_materials.json"
        output_path = self.tmp_root / "material_library.yaml"
        base_path.write_text(json.dumps(base_glass_payload()), encoding="utf-8")

        store = seed_common_materials_to_library(output_path=output_path, base_paths=[base_path])

        self.assertTrue(output_path.is_file())
        reloaded = MaterialLibraryStore.load(output_path)
        self.assertEqual(store.material_ids(), reloaded.material_ids())
        self.assertEqual(reloaded.resolve("FR4", required_domains=["em"]).id, "fr4_generic_rf_estimate")
        self.assertEqual(reloaded.resolve("glass", required_domains=["em"]).id, "vendor_glass")

    def test_seeded_materials_ground_legacy_geometry_into_simir(self):
        store = MaterialLibraryStore(common_material_seed_payload())
        ops = [
            {"op": "box", "name": "bag", "center": [0, 0, 0], "size": [60, 40, 2], "material": "plastic bag"},
            {"op": "frequency", "center_ghz": 2.45},
            {"op": "output", "terms": ["S11"]},
        ]

        result = geometry_ir_to_simir(ops, material_store=store)

        self.assertTrue(result.success, result.errors)
        material = next(item for item in result.simir["materials"] if item["id"] == "ldpe_plastic_bag_generic")
        self.assertEqual(material["domains"]["em"]["relative_permittivity"]["value"], 2.3)
        self.assertTrue(any("Grounded material 'plastic bag'" in warning for warning in result.warnings))


if __name__ == "__main__":
    unittest.main()
