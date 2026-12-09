from __future__ import annotations

import copy
import hashlib
import io
import json  # Original retained artifacts only.
from metaclaw_core import yaml_io
import shutil
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters import AdapterLossSeverity  # noqa: E402
from adapters.hfss_adapter import HfssPyaedtAdapter  # noqa: E402
from extract_canonical import main as extract_canonical_main  # noqa: E402
from simir.skill_converter import (  # noqa: E402
    CanonicalExtractionError,
    _bundle_content_sha256,
    _extraction_validation_record,
    _hfss_adapter_assessment,
    _passive_cuboid_to_simir,
    _simir_semantic_sha256,
    _source_accounting,
    canonical_json_bytes,
    canonical_sha256,
    convert_hfss_skill_profile,
    extract_hfss_skill,
    load_canonical_extraction_schema,
    validate_canonical_extraction,
)
from simir.validate import validate_simir  # noqa: E402


CREATED_AT = "2026-07-13T00:00:00Z"
SKILLS = ("millimirror", "metasight")


class SkillSimIRExtractionTests(unittest.TestCase):
    def _skill_path(self, key: str) -> Path:
        return REPO_ROOT / "python" / "simulation" / "skills" / f"{key}.yaml"

    def _profile(self, key: str = "millimirror") -> dict:
        return yaml_io.read_yaml(self._skill_path(key))

    def _convert(self, profile: dict, *, created_at: str = CREATED_AT) -> dict:
        return convert_hfss_skill_profile(
            profile,
            source_path=f"python/simulation/skills/{profile['key']}.yaml",
            source_sha256=canonical_sha256(profile),
            created_at=created_at,
        )

    def test_production_passive_cuboids_extract_to_valid_hfss_simir(self) -> None:
        for key in SKILLS:
            with self.subTest(skill=key):
                bundle = extract_hfss_skill(self._skill_path(key), created_at=CREATED_AT)
                self.assertEqual(validate_canonical_extraction(bundle), [])
                simir = bundle["simir"]["document"]
                self.assertEqual(validate_simir(simir), [])

                assessment = HfssPyaedtAdapter().assess(simir)
                self.assertTrue(assessment.compatible)
                self.assertFalse(
                    [loss for loss in assessment.losses if loss.severity == AdapterLossSeverity.ERROR]
                )
                self.assertFalse(
                    [
                        loss
                        for loss in bundle["validation"]["extraction"]["losses"]
                        if loss["severity"] == "error"
                    ]
                )
                adapter_record = bundle["validation"]["hfss_adapter"]
                self.assertEqual(adapter_record["adapter_id"], assessment.adapter_id)
                self.assertEqual(adapter_record["compatible"], assessment.compatible)
                self.assertEqual(adapter_record["losses"], assessment.to_dict()["losses"])
                self.assertEqual(adapter_record["compatibility_status"], "compatible_with_warnings")
                self.assertEqual(adapter_record["severity_counts"]["error"], 0)
                warning_codes = {
                    loss["code"] for loss in adapter_record["losses"] if loss["severity"] == "warning"
                }
                self.assertEqual(
                    warning_codes,
                    {"hfss_mesh_policy_recommendations"},
                )
                self.assertIn(
                    "hfss_targeted_pec_side_auto_boundary",
                    {
                        loss["code"]
                        for loss in adapter_record["losses"]
                        if loss["severity"] == "info"
                    },
                )
                self.assertTrue(bundle["source"]["path"].startswith("python/simulation/skills/"))
                self.assertEqual(bundle["source"]["sha256"], canonical_sha256(self._profile(key)))
                self.assertEqual(bundle["source"]["hash_basis"], "metaclaw.canonical-extraction-yaml/2")
                self.assertEqual(bundle["source"]["document"], self._profile(key))
                accounting = bundle["validation"]["source_accounting"]
                accounted_paths = {
                    item["path"]
                    for category in ("mapped", "cross_checked", "ignored")
                    for item in accounting[category]
                }
                self.assertIn("canonical", accounted_paths)
                self.assertIn("catalog_schema_version", accounted_paths)
                self.assertIn("hfss.geometry", accounted_paths)
                self.assertIn("defaults.frequency_ghz", accounted_paths)
                self.assertIn("hfss.mock_response", accounted_paths)
                self.assertIn("paper_title", accounted_paths)
                if key == "millimirror":
                    ignored_by_path = {
                        item["path"]: item["reason"]
                        for item in accounting["ignored"]
                    }
                    self.assertIn("alternate_engine_blockers", ignored_by_path)
                    self.assertIn("fail-closed routing constraints", ignored_by_path["alternate_engine_blockers"])
                self.assertNotIn(str(REPO_ROOT), canonical_json_bytes(bundle).decode("utf-8"))

    def test_parametric_range_is_preserved_and_nominal_only_lowering_is_explicit(self) -> None:
        millimirror = extract_hfss_skill(self._skill_path("millimirror"), created_at=CREATED_AT)
        extraction = millimirror["validation"]["extraction"]
        self.assertEqual(extraction["status"], "complete_with_warnings")
        self.assertEqual([loss["code"] for loss in extraction["losses"]], ["hfss_parameter_sweep_not_lowered"])
        substrate = next(node for node in millimirror["simir"]["document"]["nodes"] if node["id"] == "node_substrate")
        self.assertEqual(substrate["parameterization"]["thickness_mm"]["min"], 0.5)
        self.assertEqual(substrate["parameterization"]["thickness_mm"]["max"], 2.0)
        self.assertEqual(substrate["parameterization"]["nominal_value"], 1.0)

        metasight = extract_hfss_skill(self._skill_path("metasight"), created_at=CREATED_AT)
        self.assertEqual(metasight["validation"]["extraction"]["status"], "complete")
        self.assertEqual(metasight["validation"]["extraction"]["losses"], [])

    def test_shared_catalog_schema_version_is_required_and_cross_checked(self) -> None:
        missing = self._profile()
        del missing["catalog_schema_version"]
        with self.assertRaisesRegex(CanonicalExtractionError, "catalog_schema_version"):
            self._convert(missing)

        unsupported = self._profile()
        unsupported["catalog_schema_version"] = "metaclaw.runtime-skill-profile/999.0"
        with self.assertRaisesRegex(CanonicalExtractionError, "catalog_schema_version"):
            self._convert(unsupported)

    def test_conversion_is_deterministic_and_semantic_hashes_exclude_time(self) -> None:
        profile = self._profile()
        first = self._convert(profile)
        repeat = self._convert(copy.deepcopy(profile))
        later = self._convert(copy.deepcopy(profile), created_at="2026-07-14T12:30:00-07:00")

        self.assertEqual(first, repeat)
        self.assertNotEqual(first["metadata"]["created_at"], later["metadata"]["created_at"])
        self.assertNotEqual(
            first["simir"]["document"]["metadata"]["created_at"],
            later["simir"]["document"]["metadata"]["created_at"],
        )
        self.assertEqual(first["canonical"]["sha256"], later["canonical"]["sha256"])
        self.assertEqual(first["simir"]["semantic_sha256"], later["simir"]["semantic_sha256"])
        self.assertEqual(first["metadata"]["content_sha256"], later["metadata"]["content_sha256"])

    def test_alternate_engine_blockers_are_hash_bound_but_not_lowered_as_solver_data(self) -> None:
        profile = self._profile()
        original = self._convert(profile)
        profile["alternate_engine_blockers"]["openems"] += " Reviewed routing note."
        changed = self._convert(profile)

        self.assertNotEqual(original["source"]["sha256"], changed["source"]["sha256"])
        self.assertNotEqual(
            original["metadata"]["content_sha256"],
            changed["metadata"]["content_sha256"],
        )
        # SimIR provenance is intentionally bound to the exact source profile,
        # so its semantic hash must also change even though the routing note is
        # not emitted as solver geometry, materials, boundaries, or study data.
        self.assertNotEqual(
            original["simir"]["semantic_sha256"],
            changed["simir"]["semantic_sha256"],
        )
        self.assertNotIn(
            "Reviewed routing note.",
            canonical_json_bytes(changed["simir"]["document"]).decode("utf-8"),
        )

    def test_current_canonical_binding_uses_yaml(self) -> None:
        left = {"z": [3, 2, 1], "é": {"b": True, "a": None}}
        right = {"é": {"a": None, "b": True}, "z": [3, 2, 1]}
        expected_bytes = ("# metaclaw.canonical-extraction-yaml/2\n" + yaml_io.dumps(left, sort_keys=True)).encode("utf-8")
        self.assertEqual(canonical_json_bytes(left), expected_bytes)
        self.assertEqual(canonical_sha256(left), hashlib.sha256(expected_bytes).hexdigest())
        self.assertEqual(canonical_sha256(left), canonical_sha256(right))

    def test_missing_required_boundary_fails_closed(self) -> None:
        profile = self._profile()
        del profile["canonical"]["boundaries"]["z_top"]
        with self.assertRaisesRegex(CanonicalExtractionError, r"canonical\.boundaries.*z_top"):
            self._convert(profile)

    def test_missing_material_property_fails_closed(self) -> None:
        profile = self._profile()
        del profile["canonical"]["layers"][1]["eps_r"]
        with self.assertRaisesRegex(CanonicalExtractionError, "eps_r"):
            self._convert(profile)

        profile = self._profile()
        profile["canonical"]["layers"][0]["material"] = "unreviewed conductor"
        profile["defaults"]["metal_material"] = "unreviewed conductor"
        with self.assertRaisesRegex(CanonicalExtractionError, "sigma_S_m"):
            self._convert(profile)

    def test_catalog_validation_rejects_missing_paper_and_provenance(self) -> None:
        profile = self._profile()
        del profile["paper_title"]
        with self.assertRaisesRegex(CanonicalExtractionError, r"paper_title"):
            self._convert(profile)

        profile = self._profile()
        del profile["canonical"]["provenance"]["paper_source"]
        with self.assertRaisesRegex(CanonicalExtractionError, r"provenance.*paper_source"):
            self._convert(profile)

    def test_source_reader_rejects_duplicate_yaml_keys_before_conversion(self) -> None:
        tmp_dir = REPO_ROOT / "tmp" / "test_skill_simir_duplicate_yaml"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        source = tmp_dir / "duplicate.yaml"
        profile_text = self._skill_path("millimirror").read_text(encoding="utf-8")
        duplicate_text = profile_text.replace(
            'key: millimirror',
            'key: millimirror\nkey: shadowed',
            1,
        )
        self.assertNotEqual(profile_text, duplicate_text)
        source.write_text(duplicate_text, encoding="utf-8", newline="\n")
        try:
            with self.assertRaisesRegex(CanonicalExtractionError, r"[Dd]uplicate.*key"):
                extract_hfss_skill(source, created_at=CREATED_AT)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_closed_solver_subtrees_reject_added_hfss_primitive_and_variable(self) -> None:
        profile = self._profile()
        profile["hfss"]["geometry"]["layers"][0]["primitives"].append(
            {"kind": "box", "size": [1, 1, 1]}
        )
        with self.assertRaisesRegex(CanonicalExtractionError, r"primitives.*too long"):
            self._convert(profile)

        profile = self._profile()
        profile["hfss"]["variables"]["rogue_solver_variable"] = "1mm"
        with self.assertRaisesRegex(CanonicalExtractionError, r"variables.*Additional properties"):
            self._convert(profile)

    def test_unknown_pattern_and_topology_fail_closed(self) -> None:
        for field, value in (("hfss_pattern", "patch_array"),):
            profile = self._profile()
            profile[field] = value
            with self.subTest(field=field):
                with self.assertRaisesRegex(CanonicalExtractionError, r"hfss_pattern"):
                    self._convert(profile)

        profile = self._profile()
        profile["canonical"]["pattern"] = "patch"
        profile["canonical"]["pattern_params"] = {"width_mm": 1.0}
        with self.assertRaisesRegex(CanonicalExtractionError, r"canonical\.pattern"):
            self._convert(profile)

    def test_missing_sweep_contract_and_output_disagreement_fail_closed(self) -> None:
        profile = self._profile()
        del profile["canonical"]["frequency"]["sweep_points"]
        with self.assertRaisesRegex(CanonicalExtractionError, "sweep_points"):
            self._convert(profile)

        profile = self._profile()
        profile["simulation"]["report_terms"] = ["S22"]
        with self.assertRaisesRegex(CanonicalExtractionError, "report_terms"):
            self._convert(profile)

    def test_bundle_schema_is_versioned_and_rejects_hash_tampering(self) -> None:
        schema = load_canonical_extraction_schema()
        self.assertEqual(schema["properties"]["schema"]["properties"]["name"]["const"], "metaclaw.canonical_extraction")
        self.assertEqual(schema["properties"]["schema"]["properties"]["version"]["const"], "2.0")
        bundle = self._convert(self._profile())
        bundle["canonical"]["document"]["unit_cell"]["width_mm"] += 0.01
        errors = validate_canonical_extraction(bundle)
        self.assertTrue(any("canonical.sha256" in error for error in errors), errors)
        self.assertTrue(any("content_sha256" in error for error in errors), errors)

    def test_recomputed_hashes_do_not_hide_canonical_or_simir_tampering(self) -> None:
        canonical_tamper = self._convert(self._profile())
        canonical_tamper["canonical"]["document"]["unit_cell"]["width_mm"] += 0.01
        canonical_tamper["canonical"]["sha256"] = canonical_sha256(
            canonical_tamper["canonical"]["document"]
        )
        canonical_tamper["metadata"]["content_sha256"] = _bundle_content_sha256(canonical_tamper)
        errors = validate_canonical_extraction(canonical_tamper)
        self.assertTrue(any("source.document.canonical" in error for error in errors), errors)
        self.assertTrue(any("deterministic solver mapping" in error for error in errors), errors)

        simir_tamper = self._convert(self._profile())
        simir_tamper["simir"]["document"]["nodes"][0]["geometry"]["parameters"]["size"][0] += 0.01
        simir_tamper["simir"]["semantic_sha256"] = _simir_semantic_sha256(
            simir_tamper["simir"]["document"]
        )
        simir_tamper["metadata"]["content_sha256"] = _bundle_content_sha256(simir_tamper)
        errors = validate_canonical_extraction(simir_tamper)
        self.assertTrue(any("deterministic solver mapping" in error for error in errors), errors)

    def test_embedded_adapter_losses_and_source_accounting_are_untrusted(self) -> None:
        bundle = self._convert(self._profile())
        bundle["validation"]["hfss_adapter"]["losses"][0]["message"] = "tampered"
        bundle["validation"]["source_accounting"]["ignored"][0]["reason"] = "tampered"
        bundle["metadata"]["content_sha256"] = _bundle_content_sha256(bundle)
        errors = validate_canonical_extraction(bundle)
        self.assertTrue(any("HfssPyaedtAdapter assessment and losses" in error for error in errors), errors)
        self.assertTrue(any("source-field disposition" in error for error in errors), errors)

    def test_coherent_source_backend_tampering_still_runs_production_semantic_gate(self) -> None:
        bundle = self._convert(self._profile())
        source = bundle["source"]["document"]
        canonical = bundle["canonical"]["document"]

        # Simulate a sophisticated artifact rewrite: the backend-only flag is
        # changed, then every public hash, mapped SimIR document, adapter claim,
        # extraction claim, and source-accounting record is recomputed coherently.
        source["hfss"]["geometry"]["transmissive"] = True
        source_sha256 = canonical_sha256(source)
        bundle["source"]["sha256"] = source_sha256
        simir, normalizations, losses = _passive_cuboid_to_simir(
            source,
            canonical,
            source_path=bundle["source"]["path"],
            source_sha256=source_sha256,
            created_at=bundle["metadata"]["created_at"],
        )
        bundle["simir"]["document"] = simir
        bundle["simir"]["semantic_sha256"] = _simir_semantic_sha256(simir)
        bundle["validation"]["hfss_adapter"] = _hfss_adapter_assessment(simir)
        bundle["validation"]["extraction"] = _extraction_validation_record(
            normalizations,
            losses,
        )
        bundle["validation"]["source_accounting"] = _source_accounting(source)
        bundle["validation"]["canonical_simir"] = {"consistent": True, "errors": []}
        bundle["metadata"]["content_sha256"] = _bundle_content_sha256(bundle)

        errors = validate_canonical_extraction(bundle)
        self.assertTrue(
            any(
                "source/canonical production semantic validation failed" in error
                and "hfss.geometry.transmissive disagrees" in error
                for error in errors
            ),
            errors,
        )

    def test_original_accepted_artifacts_are_not_current_generation(self) -> None:
        for key in SKILLS:
            artifact_path = REPO_ROOT / "src/agents/ir/canonical" / f"{key}.canonical-extraction.json"
            accepted = json.loads(artifact_path.read_text(encoding="utf-8"))
            self.assertEqual(accepted["schema"]["version"], "1.0")
            self.assertIn("requires schema 2.0", validate_canonical_extraction(accepted)[0])

    def test_cli_publishes_bundle_and_simir_sidecar_as_one_transaction(self) -> None:
        output_dir = REPO_ROOT / "tmp" / "test_skill_simir_extraction_cli"
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        bundle_path = output_dir / "millimirror.canonical-extraction.yaml"
        stdout = io.StringIO()
        stderr = io.StringIO()
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                result = extract_canonical_main(
                    [
                        "--skill",
                        "millimirror",
                        "--created-at",
                        CREATED_AT,
                        "--output",
                        bundle_path.relative_to(REPO_ROOT).as_posix(),
                    ]
                )
            self.assertEqual(result, 0, stderr.getvalue())
            summary = yaml_io.loads(stdout.getvalue())
            simir_path = output_dir / "millimirror.simir.yaml"
            self.assertEqual(summary["bundle_output"], bundle_path.relative_to(REPO_ROOT).as_posix())
            self.assertEqual(summary["simir_output"], simir_path.relative_to(REPO_ROOT).as_posix())
            self.assertEqual(summary["hfss_compatibility_status"], "compatible_with_warnings")
            self.assertEqual(summary["adapter_severity_counts"]["warning"], 1)
            self.assertEqual(
                set(summary["adapter_warning_codes"]),
                {"hfss_mesh_policy_recommendations"},
            )
            self.assertEqual(summary["extraction_loss_codes"], ["hfss_parameter_sweep_not_lowered"])
            bundle = yaml_io.read_yaml(bundle_path)
            sidecar = yaml_io.read_yaml(simir_path)
            self.assertEqual(sidecar, bundle["simir"]["document"])
        finally:
            if output_dir.exists():
                shutil.rmtree(output_dir)


if __name__ == "__main__":
    unittest.main()
