from __future__ import annotations

import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from materials import MaterialLibraryStore, common_material_seed_payload
from simir import geometry_ir_to_simir, identity_transform, make_imported_asset_geometry, scene_ir_to_simir, validate_simir


def material_grounding_payload():
    return {
        "schema_version": "metaclaw.material-library/0.1",
        "generated_at": "2026-06-18T00:00:00Z",
        "sources": [
            {
                "id": "source_internal_measurement_001",
                "kind": "measurement",
                "name": "MetaClaw internal material calibration fixture",
                "license_note": "Local measurement metadata; no vendor library data included.",
            },
            {
                "id": "source_remcom_fixture",
                "kind": "vendor_library",
                "name": "Wireless InSite material files",
                "vendor": "Remcom",
                "tool": "Wireless InSite",
                "path": "C:/Program Files/Remcom/Wireless InSite/materials",
                "license_note": "Use according to the local Remcom license.",
            },
        ],
        "materials": [
            {
                "id": "fr4_epoxy_internal",
                "name": "FR4 epoxy internal calibration coupon",
                "aliases": ["FR4", "FR-4", "glass epoxy"],
                "class": "composite",
                "composition": None,
                "em": {
                    "epsilon_r": {"value": 4.35, "unit": "1", "basis": "constant", "source_id": "source_internal_measurement_001"},
                    "loss_tangent": {"value": 0.018, "unit": "1", "basis": "constant", "source_id": "source_internal_measurement_001"},
                },
                "thermal": {
                    "density": {"value": 1850.0, "unit": "kg/m^3", "basis": "constant", "source_id": "source_internal_measurement_001"}
                },
                "provenance": {"source_ids": ["source_internal_measurement_001"], "confidence": "measured"},
            },
            {
                "id": "remcom_concrete",
                "name": "Concrete",
                "aliases": ["concrete"],
                "class": "dielectric",
                "composition": None,
                "em": {
                    "epsilon_r": {"value": 7.0, "unit": "1", "basis": "constant", "source_id": "source_remcom_fixture"},
                    "conductivity": {"value": 0.015, "unit": "S/m", "basis": "constant", "source_id": "source_remcom_fixture"},
                },
                "backend_mappings": {"remcom_wireless_insite": {"native_name": "Concrete"}},
                "provenance": {"source_ids": ["source_remcom_fixture"], "confidence": "vendor"},
            },
        ],
    }


class SimIRConverterTests(unittest.TestCase):
    def _document_with_imported_asset(self, path: str = "assets/enclosure.step", asset_format: str = "step"):
        result = geometry_ir_to_simir(
            [
                {"op": "box", "name": "imported_part", "size": [1, 1, 1], "material": "copper"},
                {"op": "frequency", "center_ghz": 10},
                {"op": "output", "terms": ["S11"]},
            ],
            material_store=MaterialLibraryStore(common_material_seed_payload()),
        )
        self.assertTrue(result.success, result.errors)
        result.simir["nodes"][0]["geometry"] = make_imported_asset_geometry(
            path,
            asset_format,
            import_options={"length_unit": "mm", "heal": True, "preserve_names": True},
            import_transform=identity_transform(scale=[1.0, 1.0, 1.0]),
        )
        return result.simir

    def test_imported_asset_geometry_is_normalized_and_schema_valid(self) -> None:
        document = self._document_with_imported_asset("assets\\cad\\enclosure.STEP", ".STEP")
        asset = document["nodes"][0]["geometry"]["asset"]
        self.assertEqual(asset["path"], "assets/cad/enclosure.STEP")
        self.assertEqual(asset["format"], "step")
        self.assertEqual(validate_simir(document), [])

    def test_imported_asset_rejects_unsafe_or_non_normalized_paths(self) -> None:
        for path in ("../outside.step", "/absolute/part.step", "C:/parts/part.step", "https://example.test/part.step", "assets//part.step"):
            with self.subTest(path=path):
                errors = validate_simir(self._document_with_imported_asset(path))
                self.assertTrue(any("geometry.asset.path" in error for error in errors), errors)

    def test_imported_asset_rejects_unknown_format_and_options(self) -> None:
        document = self._document_with_imported_asset(asset_format="dwg")
        document["nodes"][0]["geometry"]["asset"]["import_options"]["run_script"] = True
        errors = validate_simir(document)
        self.assertTrue(any("'dwg' is not one of" in error for error in errors), errors)
        self.assertTrue(any("run_script" in error for error in errors), errors)

    def test_geometry_ir_to_simir_produces_schema_valid_document(self) -> None:
        ops = [
            {"op": "domain", "physics": "rf"},
            {"op": "box", "name": "substrate", "center": [0, 0, 0.8], "size": [24, 24, 1.6], "material": "FR4", "eps_r": 4.4, "loss_tangent": 0.02},
            {"op": "box", "name": "patch", "center": [0, 0, 1.62], "size": [10, 8, 0.035], "material": "copper", "sigma_S_m": 58000000},
            {"op": "ground_plane", "name": "backplane", "z": -0.0175, "size": [24, 24, 0.035], "material": "copper", "thickness": 0.035},
            {"op": "port", "type": "floquet", "location": "top"},
            {"op": "boundary", "xy": "periodic", "z_min": "pec", "z_top": "open"},
            {"op": "frequency", "center_ghz": 0.915},
            {"op": "output", "terms": ["S11", "far_field"]},
        ]

        result = geometry_ir_to_simir(ops, document_id="unit_test_geometry")

        self.assertTrue(result.success, result.errors)
        self.assertEqual(validate_simir(result.simir), [])
        self.assertEqual(result.simir["schema"]["name"], "metaclaw.simir")
        self.assertEqual(result.simir["units"]["length"], "mm")
        self.assertEqual({node["id"] for node in result.simir["nodes"]}, {"node_substrate", "node_patch", "node_backplane"})
        self.assertEqual(result.simir["boundaries"][1]["target"], "node_backplane")
        self.assertEqual(result.simir["boundaries"][1]["properties"], {"side": "z_min"})
        self.assertEqual(result.simir["studies"][0]["kind"], "fem_frequency_domain")
        self.assertEqual(result.simir["adapter_policy"]["preferred_targets"], ["hfss", "ansys_aedt"])

    def test_geometry_ir_boolean_relation_is_preserved(self) -> None:
        ops = [
            {"op": "box", "name": "outer", "center": [0, 0, 0], "size": [2, 2, 2], "material": "PLA", "eps_r": 2.55},
            {"op": "box", "name": "void", "center": [0, 0, 0], "size": [1, 1, 1], "material": "air", "eps_r": 1.0},
            {"op": "subtract", "target": "outer", "tool": "void"},
            {"op": "frequency", "center_ghz": 77},
            {"op": "output", "terms": ["S11"]},
        ]

        result = geometry_ir_to_simir(ops)

        self.assertTrue(result.success, result.errors)
        self.assertEqual(result.simir["relations"][0]["kind"], "boolean_subtract")
        self.assertEqual(result.simir["relations"][0]["source"], "node_outer")
        self.assertEqual(result.simir["relations"][0]["target"], "node_void")

    def test_legacy_pec_requires_one_explicitly_sized_ground(self) -> None:
        base = [{"op": "boundary", "z_min": "pec"},
                {"op": "frequency", "center_ghz": 77},
                {"op": "output", "terms": ["S11"]}]
        for grounds in (
            [],
            [{"op": "ground_plane"}],
            [{"op": "ground_plane", "size": [0, 2]}],
            [{"op": "ground_plane", "name": name, "size": [2, 2]} for name in ("a", "b")],
        ):
            with self.subTest(grounds=grounds):
                result = geometry_ir_to_simir([*base, *grounds])
                self.assertFalse(result.success)
                self.assertTrue(any("exactly one explicit ground_plane" in error for error in result.errors), result.errors)

    def test_legacy_pec_resolves_ground_declared_after_boundary(self) -> None:
        result = geometry_ir_to_simir([
            {"op": "boundary", "z_min": "pec"},
            {"op": "ground_plane", "name": "backplane", "size": [3, 4], "thickness": 0.02},
            {"op": "frequency", "center_ghz": 77},
            {"op": "output", "terms": ["S11"]},
        ], material_store=MaterialLibraryStore(common_material_seed_payload()))
        self.assertTrue(result.success, result.errors)
        self.assertEqual(result.simir["nodes"][0]["geometry"]["parameters"]["size"], [3, 4, 0.02])
        self.assertEqual(result.simir["boundaries"][0]["target"], "node_backplane")
        self.assertEqual(result.simir["boundaries"][0]["properties"], {"side": "z_min"})

    def test_deterministic_hollow_cube_has_explicit_ground_footprint(self) -> None:
        from geometry_agent import generate_hollow_cube_ir

        ops = generate_hollow_cube_ir(77)
        ground = next(op for op in ops if op["op"] == "ground_plane")
        cube = next(op for op in ops if op.get("name") == "outer_cube")
        self.assertEqual(ground["size"][:2], cube["size"][:2])
        result = geometry_ir_to_simir(
            ops, material_store=MaterialLibraryStore(common_material_seed_payload())
        )
        self.assertTrue(result.success, result.errors)

    def test_scene_ir_to_simir_produces_schema_valid_document(self) -> None:
        ops = [
            {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3, "wall_material": "drywall"},
            {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20, "antenna_type": "omni"},
            {"op": "rx", "pos": [8, 6, 1.0], "antenna_type": "omni"},
            {"op": "ris", "pos": [5, 0.05, 2.0], "rows": 16, "cols": 16},
            {"op": "obstacle", "type": "person", "pos": [4, 4, 0.85]},
            {"op": "frequency", "center_ghz": 60},
        ]

        result = scene_ir_to_simir(ops, document_id="unit_test_scene")

        self.assertTrue(result.success, result.errors)
        self.assertEqual(validate_simir(result.simir), [])
        self.assertEqual(result.simir["units"]["length"], "m")
        self.assertEqual(result.simir["studies"][0]["kind"], "ray_tracing")
        self.assertTrue(any(sensor["kind"] == "transmitter" for sensor in result.simir["sensors"]))
        self.assertTrue(any(node["kind"] == "human_body" for node in result.simir["nodes"]))
        self.assertEqual(result.simir["adapter_policy"]["preferred_targets"], ["sionna_rt", "remcom_wireless_insite"])

    def test_validate_simir_rejects_missing_material_reference(self) -> None:
        ops = [
            {"op": "room", "width_m": 5, "length_m": 4, "height_m": 3},
            {"op": "tx", "pos": [1, 1, 2]},
            {"op": "frequency", "center_ghz": 5.8},
        ]
        result = scene_ir_to_simir(ops)
        self.assertTrue(result.success, result.errors)
        result.simir["nodes"][0]["material_slots"][0]["material_id"] = "mat_missing"

        errors = validate_simir(result.simir)

        self.assertTrue(any("mat_missing" in error for error in errors))

    def test_geometry_conversion_grounds_material_from_library_alias(self) -> None:
        store = MaterialLibraryStore(material_grounding_payload())
        ops = [
            {"op": "box", "name": "substrate", "center": [0, 0, 0.8], "size": [24, 24, 1.6], "material": "FR-4"},
            {"op": "frequency", "center_ghz": 5.8},
            {"op": "output", "terms": ["S11"]},
        ]

        result = geometry_ir_to_simir(ops, material_store=store)

        self.assertTrue(result.success, result.errors)
        material = next(item for item in result.simir["materials"] if item["id"] == "fr4_epoxy_internal")
        self.assertEqual(material["domains"]["em"]["relative_permittivity"]["value"], 4.35)
        self.assertEqual(material["domains"]["em"]["relative_permittivity"]["source_ref"], "source_internal_measurement_001")
        self.assertEqual(material["provenance"][0]["kind"], "measurement")
        self.assertTrue(any("Grounded material 'FR-4'" in warning for warning in result.warnings))

    def test_scene_conversion_uses_vendor_material_record_when_available(self) -> None:
        store = MaterialLibraryStore(material_grounding_payload())
        ops = [
            {"op": "room", "width_m": 5, "length_m": 4, "height_m": 3, "wall_material": "concrete"},
            {"op": "tx", "pos": [1, 1, 2]},
            {"op": "rx", "pos": [4, 3, 1]},
            {"op": "frequency", "center_ghz": 28},
        ]

        result = scene_ir_to_simir(ops, material_store=store)

        self.assertTrue(result.success, result.errors)
        room = next(item for item in result.simir["nodes"] if item["id"] == "node_room")
        wall_slot = next(slot for slot in room["material_slots"] if slot["slot"] == "walls")
        self.assertEqual(wall_slot["material_id"], "remcom_concrete")
        material = next(item for item in result.simir["materials"] if item["id"] == "remcom_concrete")
        self.assertEqual(material["backend_names"]["remcom_wireless_insite"], "Concrete")
        self.assertEqual(material["provenance"][0]["kind"], "vendor_library")


if __name__ == "__main__":
    unittest.main()
