from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from materials import (  # noqa: E402
    MaterialLibraryStore,
    MaterialLookupError,
    MaterialValidationError,
    validate_library_payload,
)


def sample_library_payload():
    return {
        "schema_version": "metaclaw.material-library/0.1",
        "generated_at": "2026-06-18T00:00:00Z",
        "sources": [
            {
                "id": "source_internal_measurement_001",
                "kind": "measurement",
                "name": "MetaClaw internal material calibration fixture",
                "license_note": "Local measurement metadata; no vendor library data included.",
            }
        ],
        "materials": [
            {
                "id": "air_dry_20c",
                "name": "Dry air at 20 C",
                "aliases": ["air", "free space air"],
                "class": "air",
                "composition": None,
                "visual": {"color_srgb": [0.75, 0.9, 1.0, 0.18], "opacity": 0.18},
                "em": {
                    "epsilon_r": {"value": 1.0006, "unit": "1", "basis": "constant", "source_id": "source_internal_measurement_001"},
                    "mu_r": {"value": 1.0, "unit": "1", "basis": "constant", "source_id": "source_internal_measurement_001"},
                    "conductivity": {"value": 0.0, "unit": "S/m", "basis": "constant", "source_id": "source_internal_measurement_001"},
                },
                "provenance": {"source_ids": ["source_internal_measurement_001"], "confidence": "measured"},
            },
            {
                "id": "fr4_epoxy_internal",
                "name": "FR4 epoxy internal calibration coupon",
                "aliases": ["FR4", "FR-4", "glass epoxy"],
                "class": "composite",
                "composition": None,
                "visual": {"color_srgb": [0.2, 0.58, 0.34, 1.0], "opacity": 1.0},
                "em": {
                    "epsilon_r": {"value": 4.35, "unit": "1", "basis": "constant", "source_id": "source_internal_measurement_001"},
                    "loss_tangent": {"value": 0.018, "unit": "1", "basis": "constant", "source_id": "source_internal_measurement_001"},
                },
                "thermal": {
                    "density": {"value": 1850.0, "unit": "kg/m^3", "basis": "constant", "source_id": "source_internal_measurement_001"}
                },
                "provenance": {"source_ids": ["source_internal_measurement_001"], "confidence": "measured"},
            },
        ],
    }


class MaterialStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_material_store"
        resolved = self.tmp_root.resolve()
        expected_parent = (REPO_ROOT / "tmp").resolve()
        self.assertTrue(str(resolved).startswith(str(expected_parent)))
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def test_validate_resolve_and_search_alias(self):
        payload = sample_library_payload()
        validate_library_payload(payload)
        store = MaterialLibraryStore(payload)

        fr4 = store.resolve("FR-4", required_domains=["em"])
        self.assertEqual(fr4.id, "fr4_epoxy_internal")
        self.assertTrue(fr4.has_domain("thermal"))

        results = store.search("glass epoxy", required_domains=["em"])
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].material.id, "fr4_epoxy_internal")
        self.assertIn("alias", results[0].matched_fields)

        with self.assertRaises(MaterialLookupError):
            store.resolve("air", required_domains=["mechanical"])

    def test_search_frequency_compatible_requires_explicit_covering_range(self):
        payload = sample_library_payload()
        payload["materials"][1]["em"]["epsilon_r"]["valid_ranges"] = [{"min": 0.001, "max": 1.0, "unit": "GHz"}]
        payload["materials"].append(
            {
                "id": "fr4_mmwave_laminate",
                "name": "FR4-compatible high-frequency laminate",
                "aliases": ["mmwave laminate"],
                "class": "composite",
                "composition": None,
                "em": {
                    "epsilon_r": {
                        "value": 3.2,
                        "unit": "1",
                        "basis": "constant",
                        "valid_ranges": [{"min": 1.0, "max": 100.0, "unit": "GHz"}],
                        "source_id": "source_internal_measurement_001",
                    }
                },
                "provenance": {"source_ids": ["source_internal_measurement_001"], "confidence": "measured"},
            }
        )
        store = MaterialLibraryStore(payload)

        results = store.search_frequency_compatible(
            "FR4",
            start_hz=60.0e9,
            stop_hz=60.0e9,
            property_names=["epsilon_r"],
        )

        self.assertEqual([item.material.id for item in results], ["fr4_mmwave_laminate"])
        self.assertEqual(results[0].covering_properties[0]["property_name"], "epsilon_r")
        self.assertEqual(results[0].covering_properties[0]["valid_start_hz"], 1.0e9)

    def test_save_and_load_round_trip(self):
        target = self.tmp_root / "materials.yaml"
        store = MaterialLibraryStore(sample_library_payload(), path=target)
        saved_path = store.save()

        reloaded = MaterialLibraryStore.load(saved_path)
        self.assertEqual(reloaded.resolve("free space air").id, "air_dry_20c")
        self.assertEqual(reloaded.material_ids(), ["air_dry_20c", "fr4_epoxy_internal"])

    def test_validation_rejects_alias_collision(self):
        payload = sample_library_payload()
        payload["materials"].append(
            {
                "id": "other_fr4",
                "name": "Other FR4",
                "aliases": ["FR-4"],
                "class": "composite",
                "composition": None,
                "provenance": {"source_ids": ["source_internal_measurement_001"], "confidence": "measured"},
            }
        )
        with self.assertRaises(MaterialValidationError) as ctx:
            validate_library_payload(payload)
        self.assertTrue(any("maps to both" in item for item in ctx.exception.errors))

    def test_validation_rejects_missing_source_and_composition_reference(self):
        payload = sample_library_payload()
        payload["materials"][1]["provenance"]["source_ids"] = ["missing_source"]
        payload["materials"][1]["composition"] = {
            "components": [{"material_id": "missing_material", "fraction": 1.0, "fraction_basis": "volume"}]
        }
        with self.assertRaises(MaterialValidationError) as ctx:
            validate_library_payload(payload)
        text = "\n".join(ctx.exception.errors)
        self.assertIn("unknown source", text)
        self.assertIn("unknown material", text)


if __name__ == "__main__":
    unittest.main()
