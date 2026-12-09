"""Tests for bridging canonical IR records to deployment/twin IR."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from twin_ir import (
    attach_surface_instance_to_canonical,
    make_wall_ris,
    surface_instance_from_canonical,
    validate_surface_instance,
)


def _base_canonical() -> dict:
    return {
        "physics_domain": "rf",
        "unit_cell": {"width_mm": 24.0, "height_mm": 24.0},
        "layers": [
            {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
            {
                "name": "substrate",
                "role": "dielectric",
                "material": "F4B",
                "thickness_mm": 3.0,
                "eps_r": 2.65,
            },
        ],
        "pattern": "patch",
        "pattern_params": {},
        "frequency": {"center_ghz": 5.8},
        "outputs": ["S11"],
        "application_context": {"objective": "Indoor dead-zone coverage steering"},
        "control_loop": {"closed_loop": True, "update_policy": "adaptive", "retune_interval_ms": 50.0},
    }


class TwinBridgeTests(unittest.TestCase):
    def test_attach_surface_instance_to_canonical_adds_twin_block(self) -> None:
        canonical = _base_canonical()
        surface = make_wall_ris(
            source_ref="skills/rflens_5ghz.yaml",
            room_scene="office_10x8_5g8",
            wall="south",
            center_pos=[5.0, 0.05, 2.0],
            rows=16,
            cols=16,
            control_mode="adaptive",
        )

        enriched = attach_surface_instance_to_canonical(canonical, surface, scene_kind="room")
        twin = enriched.get("digital_twin", {})

        self.assertEqual(twin.get("scene_ref"), "office_10x8_5g8")
        self.assertEqual(twin.get("scene_kind"), "room")
        self.assertEqual(twin.get("surface_instance", {}).get("source_ref"), "skills/rflens_5ghz.yaml")
        self.assertEqual(enriched.get("deployment", {}).get("mounting_surface"), "wall")
        self.assertEqual(enriched.get("deployment", {}).get("environment_type"), "indoor")
        self.assertEqual(enriched.get("control_loop", {}).get("closed_loop"), True)

    def test_surface_instance_from_canonical_uses_metadata(self) -> None:
        canonical = _base_canonical()
        canonical["digital_twin"] = {
            "scene_ref": "office_10x8_5g8",
            "surface_instance": {
                "instance_id": "ris_south_001",
                "source_ref": "skills/rflens_5ghz.yaml",
                "mount_surface": "wall",
                "mount_pos": [5.0, 0.05, 2.0],
                "mount_orientation_deg": [0.0, 0.0, 0.0],
                "rows": 16,
                "cols": 16,
            },
            "control_profile": {"mode": "adaptive", "controller_ref": "agents/coverage-controller"},
            "deployment_constraints": {"max_power_w": 2.5, "max_mass_g": 150.0, "max_latency_ms": 25.0},
        }
        canonical["deployment"] = {"mounting_surface": "wall"}
        canonical["control_loop"] = {"closed_loop": True, "update_policy": "adaptive", "retuning_interval_ms": 50.0}

        surface = surface_instance_from_canonical(canonical)

        self.assertEqual(surface.instance_id, "ris_south_001")
        self.assertEqual(surface.source_ref, "skills/rflens_5ghz.yaml")
        self.assertEqual(surface.scene_ref, "office_10x8_5g8")
        self.assertEqual(surface.mount_surface, "wall")
        self.assertEqual(surface.mount_pos, [5.0, 0.05, 2.0])
        self.assertEqual(surface.mount_orientation_deg, [0.0, 0.0, 0.0])
        self.assertEqual(surface.rows, 16)
        self.assertEqual(surface.cols, 16)
        self.assertEqual(surface.control_profile.mode, "adaptive")
        self.assertEqual(surface.control_profile.controller_ref, "agents/coverage-controller")
        self.assertEqual(surface.control_profile.update_policy, "adaptive")
        self.assertEqual(surface.control_profile.retune_interval_ms, 50.0)
        self.assertEqual(surface.deployment_constraints.max_power_w, 2.5)
        self.assertEqual(surface.notes, "Indoor dead-zone coverage steering")
        self.assertEqual(validate_surface_instance(surface), [])

    def test_attach_then_round_trip_surface_preserves_mount_metadata(self) -> None:
        canonical = _base_canonical()
        surface = make_wall_ris(
            source_ref="skills/rfmagus_28ghz.yaml",
            room_scene="office_demo",
            wall="east",
            center_pos=[9.95, 4.0, 2.2],
            rows=32,
            cols=16,
            control_mode="adaptive",
        )

        enriched = attach_surface_instance_to_canonical(canonical, surface, scene_kind="room")
        reconstructed = surface_instance_from_canonical(enriched)

        self.assertEqual(reconstructed.source_ref, surface.source_ref)
        self.assertEqual(reconstructed.scene_ref, surface.scene_ref)
        self.assertEqual(reconstructed.mount_surface, surface.mount_surface)
        self.assertEqual(reconstructed.mount_pos, surface.mount_pos)
        self.assertEqual(reconstructed.mount_orientation_deg, surface.mount_orientation_deg)
        self.assertEqual(reconstructed.rows, surface.rows)
        self.assertEqual(reconstructed.cols, surface.cols)


if __name__ == "__main__":
    unittest.main()
