"""No-launch tests for the versioned direct-HFSS skill catalog."""

from __future__ import annotations

import copy
from metaclaw_core import yaml_io
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modules.skill_profiles import (  # noqa: E402
    HFSS_PROFILE_SCHEMA_PATH,
    SkillProfileValidationError,
    is_canonical_compiler_skill_profile,
    is_hfss_skill_profile,
    load_skill_profiles,
    validate_hfss_skill_profile,
    validate_canonical_compiler_skill_profile,
)


class HfssSkillProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profiles = load_skill_profiles()

    def test_profile_schema_is_valid_draft_2020_12(self) -> None:
        from jsonschema import Draft202012Validator

        schema = yaml_io.loads(HFSS_PROFILE_SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)

    def test_every_direct_hfss_profile_validates(self) -> None:
        direct = {
            key: profile
            for key, profile in self.profiles.items()
            if is_hfss_skill_profile(profile)
        }
        self.assertTrue(direct)
        failures = {
            key: validate_hfss_skill_profile(profile)
            for key, profile in direct.items()
            if validate_hfss_skill_profile(profile)
        }
        self.assertEqual({}, failures)

    def test_only_truthful_profiles_are_production_and_ui_enabled(self) -> None:
        production = {
            key
            for key, profile in self.profiles.items()
            if is_hfss_skill_profile(profile) and profile.get("status") == "production"
        }
        self.assertEqual({"metasight", "millimirror"}, production)
        for key, profile in self.profiles.items():
            if not is_hfss_skill_profile(profile):
                continue
            if key in production:
                self.assertIs(profile.get("implemented"), True)
                self.assertIs(profile.get("ui_enabled"), True)
            else:
                self.assertIs(profile.get("implemented"), False)
                self.assertIs(profile.get("ui_enabled"), False)

    def test_known_approximations_are_not_production(self) -> None:
        for key in ("automs", "mmwall", "rflens"):
            profile = self.profiles[key]
            self.assertEqual("placeholder", profile.get("status"))
            self.assertIs(profile.get("implemented"), False)
            self.assertIs(profile.get("ui_enabled"), False)

    def test_production_dielectrics_have_explicit_loss_and_source_materials(self) -> None:
        expected_materials = {
            "millimirror": "HP PA 12",
            "metasight": "HP 3D HR PA 12",
        }
        for key, expected_material in expected_materials.items():
            profile = self.profiles[key]
            defaults = profile["defaults"]
            dielectric = next(
                layer for layer in profile["canonical"]["layers"]
                if layer["role"] == "dielectric"
            )
            self.assertEqual(expected_material, defaults["substrate_material"])
            self.assertEqual(expected_material, dielectric["material"])
            self.assertIn("loss_tangent", dielectric)
            self.assertEqual(
                defaults["substrate_loss_tangent"], dielectric["loss_tangent"]
            )
            self.assertIn("explicit", defaults["substrate_material_note"].lower())

    def test_llm_hfss_and_tmm_are_not_direct_hfss_profiles(self) -> None:
        self.assertFalse(is_hfss_skill_profile(self.profiles["capacitive_touch_sensor"]))
        self.assertFalse(is_hfss_skill_profile(self.profiles["metabioliq_60ghz"]))

    def test_canonical_compiler_profiles_are_registry_bound_not_legacy_hfss(self) -> None:
        canonical = {
            key: profile
            for key, profile in self.profiles.items()
            if is_canonical_compiler_skill_profile(profile)
        }
        self.assertEqual(
            {
                "hfss_canonical_nearfield",
                "hfss_canonical_farfield",
                "comsol_canonical_nearfield",
                "comsol_canonical_farfield",
                "remcom_xfdtd_canonical_nearfield",
                "remcom_xfdtd_canonical_farfield",
            },
            set(canonical),
        )
        for key, profile in canonical.items():
            self.assertEqual([], validate_canonical_compiler_skill_profile(profile), key)
            self.assertFalse(is_hfss_skill_profile(profile), key)

    def test_canonical_compiler_profile_rejects_forged_binding_or_defaults(self) -> None:
        profile = copy.deepcopy(self.profiles["hfss_canonical_nearfield"])
        profile["canonical_compiler"]["compiler_manifest_sha256"] = "0" * 64
        profile["defaults"]["frequency_ghz"] = 77.0
        errors = validate_canonical_compiler_skill_profile(profile)
        self.assertTrue(any("compiler_manifest_sha256" in error for error in errors), errors)
        self.assertTrue(any("defaults.frequency_ghz" in error for error in errors), errors)

    def test_canonical_compiler_profile_rejects_parameter_contract_drift(self) -> None:
        profile = copy.deepcopy(self.profiles["hfss_canonical_nearfield"])
        profile["canonical_compiler"]["parameters"]["frequency_ghz"]["minimum"] = 0.0
        errors = validate_canonical_compiler_skill_profile(profile)
        self.assertTrue(any("canonical_compiler.parameters" in error for error in errors), errors)

        profile = copy.deepcopy(self.profiles["remcom_xfdtd_canonical_nearfield"])
        del profile["canonical_compiler"]["parameters"]["substrate_er"]["canonical_unit"]
        errors = validate_canonical_compiler_skill_profile(profile)
        self.assertTrue(any("canonical_compiler.parameters" in error for error in errors), errors)

    def test_production_profile_rejects_placeholder_geometry(self) -> None:
        profile = copy.deepcopy(self.profiles["millimirror"])
        profile["hfss"]["geometry_note"] = "Current geometry is a placeholder approximation."
        errors = validate_hfss_skill_profile(profile)
        self.assertTrue(any("placeholder" in error for error in errors), errors)

    def test_production_profile_requires_provenance(self) -> None:
        profile = copy.deepcopy(self.profiles["metasight"])
        del profile["canonical"]["provenance"]
        errors = validate_hfss_skill_profile(profile)
        self.assertTrue(any("provenance" in error for error in errors), errors)

    def test_loader_aggregates_parse_and_duplicate_key_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.yaml").write_text('{"key": "broken",', encoding="utf-8")
            (root / "duplicate.yaml").write_text(
                '{"key": "duplicate", "key": "again"}',
                encoding="utf-8",
            )
            with self.assertRaises(SkillProfileValidationError) as caught:
                load_skill_profiles(root)
        message = str(caught.exception)
        self.assertIn("broken.yaml", message)
        self.assertIn("duplicate.yaml", message)
        self.assertIn("Duplicate mapping key", message)

    def test_loader_rejects_duplicate_profile_keys_across_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = {
                "key": "first",
                "label": "First",
                "engine": "tmm",
                "implemented": False,
                "ui_enabled": False,
            }
            (root / "first.yaml").write_text(yaml_io.dumps(profile), encoding="utf-8")
            (root / "second.yaml").write_text(yaml_io.dumps(profile), encoding="utf-8")
            with self.assertRaises(SkillProfileValidationError) as caught:
                load_skill_profiles(root)
        self.assertIn("duplicate profile key 'first'", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
