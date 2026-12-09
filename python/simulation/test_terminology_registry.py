from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
import unittest


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
TMP_ROOT = PROJECT_ROOT / "tmp"
sys.path.insert(0, str(HERE))

from terminology.export_training_data import iter_examples
from terminology.normalizer import ContextualNormalizer
from terminology.registry import (
    DEFAULT_MAPPING_DIR,
    MappingValidationError,
    TerminologyRegistry,
)
import terminology.registry as registry_module


CORE_SOLVER_IDS = {
    "ansys_lumerical_fdtd",
    "comsol",
    "cst",
    "feko",
    "hfss",
    "meep",
    "openems",
    "remcom_wireless_insite",
    "remcom_xfdtd",
    "sionna_rt",
    "tmm",
    "witwin",
}


class TerminologyRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        cls.registry = TerminologyRegistry(DEFAULT_MAPPING_DIR)

    def test_documented_groups_have_two_sources_without_executable_translation(self):
        groups = 'boundary circuit circuit.filter circuit.termination device domain excitation execution formulation geometry geometry.primitive interface interface.port material material.electromagnetic mesh mesh.adaptive numerical_method physics propagation result sensor study study.frequency study.solution_type study.sweep_type workflow'.split()
        for key in groups:
            with self.subTest(group=key):
                concept = self.registry.concepts[key]
                self.assertNotIn('A canonical group', concept.description)
                rows = [(solver.id, term) for solver in self.registry.solvers.values()
                        for term in solver.terms if term.canonical == key]
                self.assertGreaterEqual(len({solver for solver, _ in rows}), 2)
                self.assertTrue(all(term.source_url.startswith('https://') for _, term in rows))
                self.assertTrue(all(term.kind == 'group' and not term.native_path
                                    and not term.permits_from_canonical() for _, term in rows))

    def test_every_mapping_file_loads_and_core_profiles_are_present(self) -> None:
        mapping_files = {
            path.resolve()
            for path in DEFAULT_MAPPING_DIR.glob("*.toml")
            if path.name != "canonical.toml"
        }
        loaded_files = {
            Path(solver.source_path).resolve()
            for solver in self.registry.solvers.values()
        }

        self.assertEqual(loaded_files, mapping_files)
        self.assertTrue(CORE_SOLVER_IDS.issubset(self.registry.solvers))
        for solver in self.registry.solvers.values():
            with self.subTest(solver=solver.id):
                self.assertTrue(solver.terms)
                self.assertTrue(solver.mapping_version)
                self.assertEqual(solver.schema_version.split(".", 1)[0], "1")

    def test_catalog_hierarchy_contains_each_concept_once(self) -> None:
        catalog = self.registry.catalog()
        visited: list[str] = []

        def visit(nodes: list[dict[str, object]], ancestors: tuple[str, ...] = ()) -> None:
            for node in nodes:
                concept_id = str(node["id"])
                self.assertNotIn(concept_id, ancestors)
                visited.append(concept_id)
                visit(node["children"], (*ancestors, concept_id))  # type: ignore[arg-type]

        visit(catalog["hierarchy"])

        self.assertEqual(len(visited), len(set(visited)))
        self.assertEqual(set(visited), set(self.registry.concepts))
        self.assertEqual(
            self.registry.concepts["formulation.frequency_domain"].parent,
            "formulation",
        )
        self.assertEqual(
            self.registry.concepts["numerical_method.finite_element"].parent,
            "numerical_method",
        )
        self.assertEqual(
            self.registry.concepts["domain.absorbing_layer"].parent,
            "domain",
        )

    def test_every_ordered_solver_pair_has_a_complete_verification_report(self) -> None:
        solver_ids = sorted(self.registry.solvers)
        checked_pairs = 0
        for source in solver_ids:
            for target in solver_ids:
                if source == target:
                    continue
                with self.subTest(source=source, target=target):
                    result = self.registry.verify_pair(source, target)
                    counts = result["counts"]
                    classified = sum(
                        counts[key]
                        for key in ("exact", "lossy", "conditional", "unmapped", "ambiguous")
                    )
                    self.assertEqual(classified, result["total_source_representations"])
                    self.assertFalse(result["solver_execution_verified"])
                    self.assertEqual(
                        result["verification_scope"],
                        "terminology_and_config_representations_only",
                    )
                    checked_pairs += 1

        self.assertEqual(checked_pairs, len(solver_ids) * (len(solver_ids) - 1))

    def test_hfss_frequency_is_ambiguous_without_scope_and_resolves_with_scope(self) -> None:
        ambiguous = self.registry.translate(
            "Frequency",
            source="hfss",
            target="canonical",
        )

        self.assertEqual(ambiguous.status, "ambiguous")
        self.assertEqual(
            {candidate["id"] for candidate in ambiguous.candidates},
            {"excitation.frequency", "study.frequency.solve"},
        )
        self.assertIn("ambiguous_source_term", {loss["code"] for loss in ambiguous.losses})

        cases = {
            "analysis_setup": "study.frequency.solve",
            "excitation": "excitation.frequency",
        }
        for scope, canonical_id in cases.items():
            with self.subTest(scope=scope):
                result = self.registry.translate(
                    "Frequency",
                    source="hfss",
                    target="canonical",
                    context={"scope": scope},
                )
                self.assertEqual(result.status, "exact")
                self.assertEqual(result.canonical_id, canonical_id)
                self.assertEqual(result.output, canonical_id)

    def test_contextual_normalizer_can_only_choose_registry_candidates(self) -> None:
        selected = ContextualNormalizer(
            self.registry,
            selector=lambda _term, _solver, _candidates, _context: "study.frequency.solve",
        ).normalize("Frequency", solver="hfss")

        self.assertEqual(selected.status, "exact")
        self.assertEqual(selected.canonical_id, "study.frequency.solve")
        self.assertFalse(selected.round_trip_safe)
        self.assertIn("model_disambiguated", {loss["code"] for loss in selected.losses})

        rejected = ContextualNormalizer(
            self.registry,
            selector=lambda _term, _solver, _candidates, _context: "invented.by.model",
        ).normalize("Frequency", solver="hfss")

        self.assertEqual(rejected.status, "ambiguous")
        self.assertIsNone(rejected.output)
        self.assertIn("invalid_model_selection", {loss["code"] for loss in rejected.losses})

        lossy = ContextualNormalizer(
            self.registry,
            selector=lambda _term, _solver, _candidates, _context: "interface.port.wave",
        ).normalize("Port", solver="ansys_lumerical_fdtd")
        self.assertEqual(lossy.status, "lossy")
        self.assertEqual(lossy.canonical_id, "interface.port.wave")
        self.assertIn("broader_mapping", {loss["code"] for loss in lossy.losses})

        def unavailable_selector(*_args: object) -> str:
            raise RuntimeError("local model unavailable")

        unavailable = ContextualNormalizer(self.registry, selector=unavailable_selector).normalize(
            "Frequency",
            solver="hfss",
        )
        self.assertEqual(unavailable.status, "ambiguous")
        self.assertIsNone(unavailable.output)
        self.assertIn("model_selection_failed", {loss["code"] for loss in unavailable.losses})

    def test_bare_remcom_solver_alias_is_ambiguous(self) -> None:
        with self.assertRaises(KeyError) as raised:
            self.registry.resolve_solver("Remcom")

        message = str(raised.exception)
        self.assertIn("Ambiguous solver vocabulary", message)
        self.assertIn("remcom_wireless_insite", message)
        self.assertIn("remcom_xfdtd", message)

    def test_cross_solver_translation_reports_exact_and_lossy_semantics(self) -> None:
        exact = self.registry.translate("Box", source="hfss", target="comsol")

        self.assertEqual(exact.status, "exact")
        self.assertEqual(exact.canonical_id, "geometry.primitive.box")
        self.assertEqual(exact.output, "Block")
        self.assertTrue(exact.round_trip_safe)
        self.assertEqual(exact.losses, [])

        lossy = self.registry.translate("Rectangle", source="hfss", target="comsol")

        self.assertEqual(lossy.status, "lossy")
        self.assertEqual(lossy.canonical_id, "geometry.primitive.plane")
        self.assertEqual(lossy.output, "Rectangle")
        self.assertFalse(lossy.round_trip_safe)
        self.assertIn("narrower_mapping", {loss["code"] for loss in lossy.losses})

    def test_characteristic_modes_are_not_translated_to_resonant_eigenmodes(self) -> None:
        canonical = self.registry.translate("CMA", source="feko", target="canonical")
        self.assertEqual(canonical.status, "exact")
        self.assertEqual(canonical.canonical_id, "formulation.characteristic_mode")
        self.assertEqual(canonical.output, "formulation.characteristic_mode")

        for term, source, target in (
            ("Characteristic Mode Analysis", "feko", "hfss"),
            ("characteristic mode", "canonical", "hfss"),
            ("Eigenmode", "hfss", "feko"),
        ):
            with self.subTest(term=term, source=source, target=target):
                result = self.registry.translate(term, source=source, target=target)
                self.assertEqual(result.status, "unmapped")
                self.assertIsNone(result.output)
                self.assertFalse(result.round_trip_safe)

        eigenmode = self.registry.translate("Eigenmode", source="hfss", target="canonical")
        self.assertEqual(eigenmode.canonical_id, "formulation.eigenmode")
        self.assertEqual(eigenmode.status, "exact")

    def test_radio_devices_have_scene_definitions_and_primary_sources(self) -> None:
        for alias, concept_id, role in (
            ("TX", "device.transmitter", "transmitting"),
            ("RX", "device.receiver", "receiving"),
        ):
            with self.subTest(concept=concept_id):
                result = self.registry.translate(alias, source="canonical", target="canonical")
                self.assertEqual(result.canonical_id, concept_id)
                concept = self.registry.concepts[concept_id]
                description = concept.description.casefold()
                for required_meaning in (role, "position", "orientation", "antenna"):
                    self.assertIn(required_meaning, description)
                self.assertNotIn("a canonical term", description)
                self.assertIn("https://nvlabs.github.io/sionna/rt/api/radio_devices.html", concept.source_urls)

    def test_config_translation_preserves_values_and_unknown_keys(self) -> None:
        source = {
            "setup": {"props": {"Frequency": "10GHz"}},
            "opaque_future_option": {
                "hfss.modeler.create_box": [1.0, 2.0, {"opaque_leaf": True}],
            },
        }
        original = deepcopy(source)

        result = self.registry.translate_config(
            source,
            source="hfss",
            target="canonical",
            source_version="2024.2",
            target_version="1.1",
            strict=False,
        )

        self.assertEqual(source, original)
        self.assertTrue(result["success"])
        self.assertEqual(result["source_product_version"], "2024.2")
        self.assertEqual(result["target_product_version"], "1.1")
        self.assertEqual(result["path_contract"], "flattened_dotted_keys")
        self.assertEqual(result["config"]["study.frequency.solve"], "10GHz")
        self.assertEqual(
            result["config"]["opaque_future_option.geometry.primitive.box"],
            [1.0, 2.0, {"opaque_leaf": True}],
        )
        self.assertEqual(result["translated_key_count"], 2)
        self.assertEqual(result["unresolved_count"], 0)
        self.assertTrue(
            any(
                loss["code"] == "opaque_config_prefix_preserved"
                for report in result["reports"]
                for loss in report["losses"]
            )
        )

    def test_since_and_until_version_gates_are_inclusive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="terminology-version-", dir=TMP_ROOT) as raw_dir:
            mapping_dir = Path(raw_dir)
            shutil.copy2(DEFAULT_MAPPING_DIR / "canonical.toml", mapping_dir / "canonical.toml")
            (mapping_dir / "versioned.toml").write_text(
                textwrap.dedent(
                    """\
                    schema_version = "1.0"
                    mapping_version = "1.0.0"

                    [solver]
                    id = "fixture_versioned"
                    name = "Versioned Fixture"
                    product = "Versioned Fixture"

                    [[terms]]
                    canonical = "geometry.primitive.box"
                    native = "Versioned Box"
                    since = "2025.1"
                    until = "2025.9"
                    """
                ),
                encoding="utf-8",
            )
            registry = TerminologyRegistry(mapping_dir)

            expected_statuses = {
                "2025.0": "unmapped",
                "2025.1": "exact",
                "2025.9": "exact",
                "2025.10": "unmapped",
            }
            for version, expected_status in expected_statuses.items():
                with self.subTest(version=version):
                    result = registry.translate(
                        "Versioned Box",
                        source="fixture_versioned",
                        target="canonical",
                        source_version=version,
                    )
                    self.assertEqual(result.status, expected_status)
                    self.assertEqual(result.source_product_version, version)

            unversioned = registry.translate(
                "Versioned Box",
                source="fixture_versioned",
                target="canonical",
            )
            self.assertEqual(unversioned.status, "exact")

    def test_documented_version_policy_rejects_unknown_versions(self) -> None:
        supported = self.registry.translate(
            "Block",
            source="comsol",
            target="canonical",
            source_version="6.3",
        )
        self.assertEqual(supported.status, "exact")

        with self.assertRaisesRegex(ValueError, "not documented"):
            self.registry.translate(
                "Block",
                source="comsol",
                target="canonical",
                source_version="5.0",
            )

    def test_mapping_requirements_must_be_satisfied_explicitly(self) -> None:
        conditional = self.registry.translate(
            "propagation.maximum_reflections",
            source="canonical",
            target="sionna_rt",
        )
        self.assertEqual(conditional.status, "conditional")
        self.assertEqual(conditional.output, "max_depth")
        self.assertIn("unmet_mapping_requirements", {loss["code"] for loss in conditional.losses})

        allowed = self.registry.translate(
            "propagation.maximum_reflections",
            source="canonical",
            target="sionna_rt",
            context={"specular_reflection": True},
        )
        self.assertEqual(allowed.status, "lossy")
        self.assertNotIn("unmet_mapping_requirements", {loss["code"] for loss in allowed.losses})

    def test_verify_pair_never_claims_solver_execution(self) -> None:
        result = self.registry.verify_pair(
            "hfss",
            "comsol",
            source_version="2024.2",
            target_version="6.3",
        )

        self.assertEqual(result["verification_scope"], "terminology_and_config_representations_only")
        self.assertFalse(result["solver_execution_verified"])
        self.assertEqual(result["source"], "hfss")
        self.assertEqual(result["target"], "comsol")
        self.assertGreater(result["total_source_representations"], 0)
        self.assertEqual(result["total_source_representations"], len(result["rows"]))
        self.assertGreaterEqual(result["coverage_ratio"], 0.0)
        self.assertLessEqual(result["coverage_ratio"], 1.0)
        self.assertIn("term", result["representation_counts"])
        self.assertIn("config", result["representation_counts"])
        self.assertEqual(
            sum(result["representation_counts"][name][status] for name in ("term", "config") for status in ("exact", "lossy", "conditional", "unmapped", "ambiguous")),
            result["total_source_representations"],
        )

    def test_training_export_is_deterministic_and_keeps_disambiguating_context(self) -> None:
        first = list(iter_examples(self.registry))
        second = list(iter_examples(self.registry))

        self.assertTrue(first)
        self.assertEqual(first, second)
        for example in first:
            with self.subTest(solver=example["solver"], input=example["input"]):
                self.assertIn(example["solver"], self.registry.solvers)
                self.assertIn(example["canonical_id"], self.registry.concepts)
                self.assertEqual(
                    example["mapping_version"],
                    self.registry.solvers[example["solver"]].mapping_version,
                )
                self.assertEqual(example["ontology_version"], self.registry.ontology_version)

        hfss_frequency = {
            (example["canonical_id"], example["context"]["scope"])
            for example in first
            if example["solver"] == "hfss" and example["input"] == "Frequency"
        }
        self.assertEqual(
            hfss_frequency,
            {
                ("excitation.frequency", "excitation"),
                ("study.frequency.solve", "analysis_setup"),
            },
        )
        self.assertTrue(
            any(
                example["solver"] == "hfss"
                and example["input"] == "setup.props.Frequency"
                and example["canonical_id"] == "study.frequency.solve"
                for example in first
            )
        )

    def test_future_schema_minor_loads_but_future_major_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="terminology-schema-", dir=TMP_ROOT) as raw_dir:
            root = Path(raw_dir)
            minor_dir = root / "minor"
            minor_dir.mkdir()
            self._write_schema_fixture(minor_dir, schema_version="1.99")

            registry = TerminologyRegistry(minor_dir)
            translated = registry.translate(
                "Future Box",
                source="future_fixture",
                target="canonical",
            )
            self.assertEqual(translated.status, "exact")
            self.assertEqual(translated.canonical_id, "geometry.box")

            major_dir = root / "major"
            major_dir.mkdir()
            self._write_schema_fixture(major_dir, schema_version="2.0")
            with self.assertRaisesRegex(
                MappingValidationError,
                "unsupported terminology schema major 2",
            ):
                TerminologyRegistry(major_dir)

    def test_default_registry_snapshot_refreshes_after_mapping_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="terminology-cache-", dir=TMP_ROOT) as raw_dir:
            mapping_dir = Path(raw_dir)
            shutil.copy2(DEFAULT_MAPPING_DIR / "canonical.toml", mapping_dir / "canonical.toml")
            shutil.copy2(DEFAULT_MAPPING_DIR / "hfss.toml", mapping_dir / "hfss.toml")
            original_dir = registry_module.DEFAULT_MAPPING_DIR
            original_registry = registry_module._DEFAULT_REGISTRY
            original_fingerprint = registry_module._DEFAULT_REGISTRY_FINGERPRINT
            try:
                registry_module.DEFAULT_MAPPING_DIR = mapping_dir
                registry_module._DEFAULT_REGISTRY = None
                registry_module._DEFAULT_REGISTRY_FINGERPRINT = ()
                first = registry_module.get_default_registry()
                with (mapping_dir / "hfss.toml").open("a", encoding="utf-8") as handle:
                    handle.write("\n# cache refresh fixture\n")
                second = registry_module.get_default_registry()
                self.assertIsNot(first, second)
                self.assertEqual(set(first.solvers), set(second.solvers))
            finally:
                registry_module.DEFAULT_MAPPING_DIR = original_dir
                registry_module._DEFAULT_REGISTRY = original_registry
                registry_module._DEFAULT_REGISTRY_FINGERPRINT = original_fingerprint

    def test_profile_view_switches_between_canonical_and_solver_vocabularies(self) -> None:
        profiles = self.registry.list_profiles()
        profile_ids = [item["id"] for item in profiles]
        self.assertEqual(profile_ids[0], "canonical")
        self.assertTrue(CORE_SOLVER_IDS.issubset(profile_ids))

        canonical_view = self.registry.profile_view("canonical")
        self.assertEqual(canonical_view["profile_id"], "canonical")
        self.assertEqual(canonical_view["mapped_concept_count"], len(self.registry.concepts))
        wave_canonical = next(
            item for item in canonical_view["concepts"] if item["canonical_id"] == "interface.port.wave"
        )
        self.assertEqual(wave_canonical["display_term"], "Wave port")
        self.assertEqual(wave_canonical["status"], "canonical")

        hfss_view = self.registry.profile_view("hfss")
        self.assertEqual(hfss_view["profile_id"], "hfss")
        wave_hfss = next(
            item for item in hfss_view["concepts"] if item["canonical_id"] == "interface.port.wave"
        )
        self.assertEqual(wave_hfss["display_term"], "Wave Port")
        self.assertEqual(wave_hfss["equivalence"], "exact")
        self.assertTrue(wave_hfss["native_path"])

        cst_view = self.registry.profile_view("cst")
        wave_cst = next(
            item for item in cst_view["concepts"] if item["canonical_id"] == "interface.port.wave"
        )
        self.assertEqual(wave_cst["display_term"], "Waveguide Port")

    @staticmethod
    def _write_schema_fixture(mapping_dir: Path, *, schema_version: str) -> None:
        (mapping_dir / "canonical.toml").write_text(
            textwrap.dedent(
                f"""\
                schema_version = "{schema_version}"
                future_top_level = "ignored safely"

                [ontology]
                id = "fixture"
                version = "1.0"
                future_ontology_metadata = "ignored safely"

                [[concepts]]
                id = "geometry"
                label = "Geometry"
                kind = "group"

                [[concepts]]
                id = "geometry.box"
                label = "Box"
                parent = "geometry"
                future_concept_metadata = "ignored safely"
                """
            ),
            encoding="utf-8",
        )
        (mapping_dir / "future_fixture.toml").write_text(
            textwrap.dedent(
                f"""\
                schema_version = "{schema_version}"
                mapping_version = "9.0.0"
                future_top_level = "ignored safely"

                [solver]
                id = "future_fixture"
                name = "Future Fixture"
                product = "Future Fixture"
                future_solver_metadata = "ignored safely"

                [[terms]]
                canonical = "geometry.box"
                native = "Future Box"
                future_term_metadata = "ignored safely"
                """
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    unittest.main()
