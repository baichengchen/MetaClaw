from __future__ import annotations

from metaclaw_core import yaml_io


import sys
import unittest
from pathlib import Path
from unittest import mock


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class TerminologyApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import app

        cls.app_module = app

    def setUp(self) -> None:
        self.client = self.app_module.app.test_client()

    def test_terminology_page_renders_non_executing_translation_ui(self) -> None:
        response = self.client.get("/terminology")
        dashboard = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(dashboard.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("MetaClaw Terminology Library", html)
        self.assertIn("/api/terminology/catalog", html)
        self.assertIn("/api/terminology/search", html)
        self.assertIn("/api/terminology/verify", html)
        self.assertIn("/api/terminology/translate", html)
        self.assertIn("these APIs never launch a solver", html)
        self.assertIn("Use configured Ollama only for ambiguity", html)
        dashboard_html = dashboard.get_data(as_text=True)
        self.assertIn('/terminology', dashboard_html)
        self.assertNotIn("window.open('/terminology'", dashboard_html)

    def test_registry_validation_error_does_not_leak_local_paths(self) -> None:
        from terminology import MappingValidationError

        with mock.patch.object(
            self.app_module,
            "_terminology_registry",
            side_effect=MappingValidationError(r"C:\private\mapping.toml: parser detail"),
        ):
            response = self.client.post(
                "/api/terminology/translate",
                data=yaml_io.dumps({"term": "Box", "source": "hfss", "target": "canonical"}), content_type="application/yaml",
            )
        self.assertEqual(response.status_code, 500)
        payload = yaml_body(response)
        self.assertEqual(payload["error_code"], "terminology_registry_unavailable")
        self.assertNotIn("private", response.get_data(as_text=True))

    def test_structured_version_values_are_rejected(self) -> None:
        response = self.client.post(
            "/api/terminology/translate",
            data=yaml_io.dumps({
                "term": "Box",
                "source": "hfss",
                "target": "canonical",
                "source_version": [2024, 2],
            }), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(yaml_body(response)["error_code"], "invalid_translation_request")

    def test_undocumented_solver_version_is_rejected(self) -> None:
        response = self.client.get(
            "/api/terminology/verify?source=canonical&target=comsol&target_version=5.0"
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(yaml_body(response)["error_code"], "invalid_version")

    def test_catalog_separates_vocabulary_from_registered_simir_adapters(self) -> None:
        from simir.adapter_selection import available_simir_adapters

        response = self.client.get("/api/terminology/catalog")

        self.assertEqual(response.status_code, 200)
        payload = yaml_body(response)
        self.assertTrue(payload["success"], payload)
        catalog = payload["catalog"]
        coverage = catalog["coverage"]
        vocabulary = coverage["vocabulary"]
        adapters = coverage["simir_adapters"]
        by_solver = {item["solver_id"]: item for item in coverage["by_solver"]}
        expected_adapter_ids = sorted(
            adapter.capability.adapter_id for adapter in available_simir_adapters()
        )
        expected_registered_solver_ids = {"comsol", "hfss", "sionna_rt"}

        self.assertEqual(vocabulary["coverage_kind"], "terminology_mapping")
        self.assertFalse(vocabulary["implies_simir_adapter"])
        self.assertEqual(vocabulary["solver_count"], len(catalog["solvers"]))
        self.assertEqual(adapters["coverage_kind"], "registered_simir_adapter")
        self.assertEqual(adapters["registered_adapter_ids"], expected_adapter_ids)
        self.assertEqual(adapters["adapter_count"], len(expected_adapter_ids))
        self.assertFalse(adapters["implies_solver_runtime_installed"])
        self.assertEqual(set(by_solver), set(vocabulary["solver_ids"]))
        self.assertEqual(
            {solver_id for solver_id, item in by_solver.items() if item["simir_adapter_registered"]},
            expected_registered_solver_ids,
        )
        for solver_id, item in by_solver.items():
            with self.subTest(solver=solver_id):
                self.assertTrue(item["mapped_adapter_ids"])
                if solver_id not in expected_registered_solver_ids:
                    self.assertEqual(item["registered_simir_adapter_ids"], [])
                    self.assertFalse(item["simir_adapter_registered"])
        self.assertFalse(payload["execution_policy"]["artifact_translation"])
        self.assertFalse(payload["execution_policy"]["solver_execution"])

    def test_search_returns_canonical_hierarchy_matches(self) -> None:
        response = self.client.get("/api/terminology/search?q=frequency&limit=10")

        self.assertEqual(response.status_code, 200)
        payload = yaml_body(response)
        self.assertTrue(payload["success"], payload)
        self.assertGreater(payload["result_count"], 0)
        self.assertTrue(
            any(
                item.get("source") == "canonical" and "frequency" in str(item.get("id") or "")
                for item in payload["results"]
            ),
            payload,
        )
        self.assertFalse(payload["execution_policy"]["solver_execution"])

    def test_full_catalog_contains_definitions_and_native_mapping_metadata(self) -> None:
        response = self.client.get("/api/terminology/catalog?include_terms=true")

        self.assertEqual(response.status_code, 200)
        catalog = yaml_body(response)["catalog"]
        concepts = []

        def visit(nodes):
            for item in nodes:
                concepts.append(item)
                visit(item.get("children") or [])

        visit(catalog["hierarchy"])
        self.assertEqual(len(concepts), catalog["canonical_concept_count"])
        self.assertTrue(all(str(item.get("description") or "").strip() for item in concepts))
        hfss = next(item for item in catalog["solvers"] if item["id"] == "hfss")
        wave_port = next(item for item in hfss["terms"] if item["canonical"] == "interface.port.wave")
        self.assertEqual(wave_port["native"], "Wave Port")
        self.assertIn("source_url", wave_port)
        self.assertIn("notes", wave_port)

    def test_search_can_find_multiword_native_api_names_and_restrict_vocabulary(self) -> None:
        response = self.client.get("/api/terminology/search?q=wave%20port&solver=hfss&limit=10")

        self.assertEqual(response.status_code, 200)
        payload = yaml_body(response)
        self.assertTrue(payload["success"], payload)
        self.assertTrue(any(item.get("canonical_id") == "interface.port.wave" for item in payload["results"]))
        self.assertTrue(all(item.get("source") in {"canonical", "hfss"} for item in payload["results"]))

    def test_library_assets_are_served_as_separate_cacheable_resources(self) -> None:
        import re
        from html.parser import HTMLParser

        class AssetCollector(HTMLParser):
            def __init__(self):
                super().__init__()
                self.assets = []

            def handle_starttag(self, tag, attrs):
                attributes = dict(attrs)
                if tag in {"link", "script"}:
                    self.assets.append((tag, attributes))

        page = self.client.get("/terminology")
        self.assertEqual(page.status_code, 200)
        collector = AssetCollector()
        collector.feed(page.get_data(as_text=True))
        css_url = "/static/terminology-library.css"
        js_url = "/static/terminology-library.js"
        self.assertEqual(sum(tag == "link" and attrs.get("href") == css_url
                             and attrs.get("rel") == "stylesheet"
                             for tag, attrs in collector.assets), 1)
        self.assertEqual(sum(tag == "script" and attrs.get("src") == js_url
                             and "defer" in attrs
                             for tag, attrs in collector.assets), 1)

        resources = {}
        for url, mime_types in (
            (css_url, {"text/css"}),
            (js_url, {"text/javascript", "application/javascript"}),
        ):
            with self.subTest(asset=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                self.assertIn(response.mimetype, mime_types)
                self.assertTrue(response.data)
                self.assertTrue(response.headers.get("ETag"))
                cached = self.client.get(url, headers={"If-None-Match": response.headers["ETag"]})
                self.assertEqual(cached.status_code, 304)
                self.assertEqual(cached.data, b"")
                resources[url] = response.get_data(as_text=True)

        # Inspect declarations inside a narrow-screen media block; formatting or
        # the exact breakpoint may change without breaking the responsive layout.
        css = resources[css_url]
        stacked_selectors = set()
        for media in re.finditer(r"@media\s*\(\s*max-width\s*:\s*(\d+)px\s*\)\s*\{", css):
            if not 480 <= int(media.group(1)) <= 800:
                continue
            depth, end = 1, media.end()
            while depth and end < len(css):
                depth += (css[end] == "{") - (css[end] == "}")
                end += 1
            self.assertEqual(depth, 0, "Unclosed responsive media block")
            for rule in re.finditer(r"([^{}]+)\{([^{}]*)\}", css[media.end():end - 1]):
                declarations = dict(part.split(":", 1) for part in rule.group(2).split(";") if ":" in part)
                declarations = {key.strip(): value.strip() for key, value in declarations.items()}
                if declarations.get("grid-template-columns") == "1fr":
                    stacked_selectors.update(selector.strip() for selector in rule.group(1).split(","))
        self.assertTrue({".tl-explorer", ".tl-translation-grid", ".tl-fields", ".tl-coverage-grid"}
                        <= stacked_selectors, "Library grids must stack on narrow screens")

    def test_search_validates_query_and_limit(self) -> None:
        missing = self.client.get("/api/terminology/search")
        invalid = self.client.get("/api/terminology/search?q=mesh&limit=many")
        out_of_range = self.client.get("/api/terminology/search?q=mesh&limit=101")

        self.assertEqual(missing.status_code, 400)
        self.assertEqual(yaml_body(missing)["error_code"], "missing_query")
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(yaml_body(invalid)["error_code"], "invalid_limit")
        self.assertEqual(out_of_range.status_code, 400)
        self.assertEqual(yaml_body(out_of_range)["error_code"], "invalid_limit")

    def test_translate_term_is_versioned_and_non_executing(self) -> None:
        response = self.client.post(
            "/api/terminology/translate",
            data=yaml_io.dumps({
                "term": "study.frequency.solve",
                "source": "canonical",
                "target": "canonical",
                "context": {"physics": "em"},
                "representation": "config",
                "versions": {"source": "0.1", "target": "0.2"},
                "strict": True,
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 200)
        payload = yaml_body(response)
        self.assertTrue(payload["success"], payload)
        self.assertEqual(payload["kind"], "term")
        self.assertEqual(payload["result"]["canonical_id"], "study.frequency.solve")
        self.assertEqual(payload["result"]["output"], "study.frequency.solve")
        self.assertEqual(payload["result"]["representation"], "config")
        self.assertEqual(payload["result"]["source_product_version"], "0.1")
        self.assertEqual(payload["result"]["target_product_version"], "0.2")
        self.assertFalse(payload["execution_policy"]["artifact_translation"])
        self.assertFalse(payload["execution_policy"]["solver_execution"])

    def test_optional_ollama_assist_is_lazy_and_candidate_constrained(self) -> None:
        exact_factory = mock.Mock(side_effect=AssertionError("Ollama must not run for exact terms"))
        with mock.patch(
            "terminology.ollama_selector.OllamaCandidateSelector.from_environment",
            exact_factory,
        ):
            exact_response = self.client.post(
                "/api/terminology/translate",
                data=yaml_io.dumps({
                    "term": "Box",
                    "source": "hfss",
                    "target": "comsol",
                    "model_assist": True,
                }), content_type="application/yaml",
            )

        self.assertEqual(exact_response.status_code, 200)
        exact_payload = yaml_body(exact_response)
        self.assertTrue(exact_payload["success"], exact_payload)
        self.assertEqual(exact_payload["model_assist"]["resolution"], "not_needed")
        exact_factory.assert_not_called()

        with mock.patch(
            "terminology.ollama_selector.OllamaCandidateSelector.from_environment",
            return_value=lambda _term, _solver, _candidates, _context: "study.frequency.solve",
        ):
            assisted_response = self.client.post(
                "/api/terminology/translate",
                data=yaml_io.dumps({
                    "term": "Frequency",
                    "source": "hfss",
                    "target": "feko",
                    "model_assist": True,
                    "context": {"sentence": "Use Frequency for the analysis setup."},
                }), content_type="application/yaml",
            )

        self.assertEqual(assisted_response.status_code, 200)
        assisted_payload = yaml_body(assisted_response)
        self.assertTrue(assisted_payload["success"], assisted_payload)
        self.assertEqual(assisted_payload["result"]["canonical_id"], "study.frequency.solve")
        self.assertEqual(assisted_payload["result"]["output"], "Single Frequency")
        self.assertEqual(assisted_payload["model_assist"]["resolution"], "candidate_selected")
        self.assertEqual(assisted_payload["model_assist"]["authoritative_translation"], "deterministic_registry")
        self.assertFalse(assisted_payload["execution_policy"]["artifact_translation"])

    def test_model_assist_rejects_configuration_translation(self) -> None:
        response = self.client.post(
            "/api/terminology/translate",
            data=yaml_io.dumps({
                "config": {"setup.props.Frequency": "10GHz"},
                "source": "hfss",
                "target": "comsol",
                "model_assist": True,
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(yaml_body(response)["error_code"], "invalid_model_assist")

    def test_verify_pair_is_explicitly_terminology_only(self) -> None:
        response = self.client.get(
            "/api/terminology/verify"
            "?source=canonical&target=canonical&source_version=0.1&target_version=0.2"
        )

        self.assertEqual(response.status_code, 200)
        payload = yaml_body(response)
        self.assertTrue(payload["success"], payload)
        self.assertEqual(
            payload["result"]["verification_scope"],
            "terminology_and_config_representations_only",
        )
        self.assertFalse(payload["result"]["solver_execution_verified"])
        self.assertFalse(payload["execution_policy"]["artifact_translation"])
        self.assertFalse(payload["execution_policy"]["solver_execution"])

    def test_translate_config_forwards_versions_and_preserves_values(self) -> None:
        config = {
            "study.frequency.solve": 60,
            "study.frequency.points": 401,
        }
        response = self.client.post(
            "/api/terminology/translate",
            data=yaml_io.dumps({
                "config": config,
                "source": "canonical",
                "target": "canonical",
                "source_version": "1.0",
                "target_version": "1.1",
                "strict": True,
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 200)
        payload = yaml_body(response)
        self.assertTrue(payload["success"], payload)
        self.assertEqual(payload["kind"], "config")
        self.assertEqual(payload["result"]["config"], config)
        self.assertEqual(payload["result"]["translated_key_count"], 2)
        self.assertEqual(payload["result"]["source_product_version"], "1.0")
        self.assertEqual(payload["result"]["target_product_version"], "1.1")

    def test_translate_rejects_ambiguous_or_invalid_request_shapes(self) -> None:
        cases = [
            ({}, "invalid_translation_input"),
            ({"term": "mesh", "config": {}, "source": "canonical", "target": "canonical"}, "invalid_translation_input"),
            ({"term": "mesh", "target": "canonical"}, "missing_vocabulary"),
            ({"term": "mesh", "source": "canonical", "target": "canonical", "context": []}, "invalid_context"),
            ({"term": "mesh", "source": "canonical", "target": "canonical", "strict": "yes"}, "invalid_strict"),
            ({"term": "mesh", "source": "canonical", "target": "canonical", "model_assist": "yes"}, "invalid_model_assist"),
            ({"term": "mesh", "source": "canonical", "target": "canonical", "representation": "script"}, "invalid_representation"),
            ({"config": [], "source": "canonical", "target": "canonical"}, "invalid_config"),
        ]

        for body, error_code in cases:
            with self.subTest(error_code=error_code, body=body):
                response = self.client.post("/api/terminology/translate", data=yaml_io.dumps(body), content_type="application/yaml")
                self.assertEqual(response.status_code, 400)
                payload = yaml_body(response)
                self.assertFalse(payload["success"])
                self.assertEqual(payload["error_code"], error_code)

    def test_unknown_solver_error_is_safe_yaml(self) -> None:
        response = self.client.post(
            "/api/terminology/translate",
            data=yaml_io.dumps({
                "term": "mesh",
                "source": "not-a-real-solver",
                "target": "canonical",
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 400)
        payload = yaml_body(response)
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error_code"], "unknown_solver_vocabulary")
        self.assertNotIn("Traceback", payload["error"])


if __name__ == "__main__":
    unittest.main()
