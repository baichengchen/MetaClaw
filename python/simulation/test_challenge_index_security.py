from __future__ import annotations

from metaclaw_core.yaml_io import loads, dumps
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app
import batch_extract_papers
from challenge_miner import ChallengeIndexError, load_index, write_index


class ChallengeIndexIoTests(unittest.TestCase):
    def test_yaml_precedence_keeps_legacy_original_and_rejects_invalid_current_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / 'challenge_index.json'
            original = b'[{"title":"legacy"}]'
            legacy.write_bytes(original)
            canonical = legacy.with_suffix('.yaml')
            self.assertEqual(load_index(canonical), [{'title': 'legacy'}])
            write_index([{'title': 'current'}], canonical)
            self.assertEqual(load_index(legacy), [{'title': 'current'}])
            canonical.write_text('- title: one\n  title: two\n', encoding='utf-8')
            with self.assertRaises(ChallengeIndexError):
                load_index(canonical)
            self.assertEqual(legacy.read_bytes(), original)
            with self.assertRaisesRegex(ChallengeIndexError, 'destination'):
                write_index([{'title': 'new'}], legacy)

    def test_load_index_rejects_oversized_content_before_yaml_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "challenge_index.yaml"
            path.write_bytes(b"[{}]")

            with self.assertRaisesRegex(ChallengeIndexError, "byte limit"):
                load_index(path, max_bytes=3)

    def test_load_index_rejects_non_array_and_non_object_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "challenge_index.yaml"
            for payload in ({"papers": []}, ["not-an-object"]):
                with self.subTest(payload=payload):
                    path.write_text(dumps(payload), encoding="utf-8")
                    with self.assertRaises(ChallengeIndexError):
                        load_index(path)

    def test_write_index_is_atomic_and_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "nested" / "challenge_index.yaml"
            expected = [{"title": "Bounded fixture", "year": 2026}]

            write_index(expected, path)

            self.assertEqual(load_index(path), expected)
            self.assertEqual(list(path.parent.glob(f".{path.name}.*.tmp")), [])

    def test_batch_index_loader_uses_requested_papers_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "first"
            second = root / "second"
            write_index([{"title": "first"}], first / "challenge_index.yaml")
            write_index([{"title": "second"}], second / "challenge_index.yaml")

            self.assertEqual(
                batch_extract_papers._load_challenge_index(second)[0]["title"],
                "second",
            )

    def test_batch_pdf_lookup_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            outside = root.parent / "outside.pdf"
            outside.write_bytes(b"%PDF-1.4\n")
            try:
                result = batch_extract_papers._find_pdf(
                    {
                        "filename": "../outside.pdf",
                        "conf": "MobiCom",
                        "year": 2026,
                    },
                    root,
                )
            finally:
                outside.unlink(missing_ok=True)

            self.assertIsNone(result)


class ChallengeIndexApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.output_root = self.root / "output"
        self.skills_root = self.root / "skills"
        self.output_root.mkdir()
        self.skills_root.mkdir()
        self.originals = {
            "CHALLENGE_INDEX_PATH": app.CHALLENGE_INDEX_PATH,
            "CHALLENGE_INDEX_OUTPUT_ROOT": app.CHALLENGE_INDEX_OUTPUT_ROOT,
            "SKILLS_DIR": app.SKILLS_DIR,
        }
        app.CHALLENGE_INDEX_OUTPUT_ROOT = self.output_root
        app.CHALLENGE_INDEX_PATH = self.output_root / "challenge_index.yaml"
        app.SKILLS_DIR = self.skills_root
        app._invalidate_challenge_index_cache()
        self.client = app.app.test_client()

    def tearDown(self) -> None:
        for name, value in self.originals.items():
            setattr(app, name, value)
        app._invalidate_challenge_index_cache()
        self.temporary_directory.cleanup()

    def test_api_uses_configured_index_and_removes_private_source_paths(self) -> None:
        write_index(
            [
                {
                    "title": "Configured paper",
                    "year": 2026,
                    "category": "rf_sensing",
                    "metaclaw_relevance": "high",
                    "filename": "C:\\private\\paper.pdf",
                    "source_record": "C:\\private\\record.json",
                }
            ],
            app.CHALLENGE_INDEX_PATH,
        )

        response = self.client.get("/api/challenge-index")

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = loads(response.get_data(as_text=True))
        self.assertEqual(payload["source"], "configured")
        self.assertEqual(payload["papers"][0]["title"], "Configured paper")
        self.assertEqual(payload["papers"][0]["filename"], "paper.pdf")
        self.assertNotIn("source_record", payload["papers"][0])
        self.assertNotIn("private", response.get_data(as_text=True))

    def test_malformed_configured_index_falls_back_without_500(self) -> None:
        app.CHALLENGE_INDEX_PATH.write_text("{not-json", encoding="utf-8")
        fallback = [{"title": "Fallback", "category": "other"}]

        with patch(
            "challenge_miner.build_index_from_directory", return_value=fallback
        ) as build:
            response = self.client.get("/api/challenge-index")

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(loads(response.get_data(as_text=True))["source"], "skills_fallback")
        self.assertEqual(loads(response.get_data(as_text=True))["papers"][0]["title"], "Fallback")
        build.assert_called_once_with(self.skills_root)

    def test_paper_search_requires_a_bounded_yaml_mapping(self) -> None:
        for body in ([], "query"):
            with self.subTest(body=body):
                response = self.client.post("/api/paper-search", data=dumps(body), content_type="application/yaml")
                self.assertEqual(response.status_code, 400)

        too_long = self.client.post(
            "/api/paper-search",
            data=dumps({"query": "x" * (app.MAX_PAPER_SEARCH_QUERY_CHARS + 1)}), content_type="application/yaml",
        )
        self.assertEqual(too_long.status_code, 422)

        invalid_relevance = self.client.post(
            "/api/paper-search", data=dumps({"min_relevance": "critical"}), content_type="application/yaml"
        )
        self.assertEqual(invalid_relevance.status_code, 422)

    def test_paper_search_uses_configured_index(self) -> None:
        write_index(
            [
                {
                    "title": "RIS beam steering",
                    "category": "ris_phase_design",
                    "metaclaw_relevance": "high",
                    "challenge_summary": "Bounded configured record",
                },
                {
                    "title": "Unrelated",
                    "category": "other",
                    "metaclaw_relevance": "low",
                },
            ],
            app.CHALLENGE_INDEX_PATH,
        )

        response = self.client.post(
            "/api/paper-search",
            data=dumps({
                "query": "beam",
                "category": "ris_phase_design",
                "min_relevance": "high",
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = loads(response.get_data(as_text=True))
        self.assertTrue(payload["success"])
        self.assertTrue(payload["operation_completed"])
        self.assertFalse(payload["scientific_success"])
        self.assertFalse(payload["solver_execution"])
        self.assertNotIn("analysis_mode", payload)
        self.assertNotIn("outcome_contract", payload)
        self.assertEqual(payload["source"], "configured")
        self.assertEqual(payload["total_matches"], 1)
        self.assertEqual(payload["results"][0]["title"], "RIS beam steering")

    def test_paper_search_reports_completed_empty_results_as_success(self) -> None:
        write_index([{"title": "Unrelated record", "category": "other"}], app.CHALLENGE_INDEX_PATH)

        response = self.client.post("/api/paper-search", data=dumps({"query": "unmatched-query"}), content_type="application/yaml")

        self.assertEqual(response.status_code, 200)
        payload = loads(response.get_data(as_text=True))
        self.assertTrue(payload["success"])
        self.assertTrue(payload["operation_completed"])
        self.assertEqual(payload["total_matches"], 0)
        self.assertEqual(payload["results"], [])
        self.assertEqual(payload["category_breakdown"], {})

    def test_paper_search_uses_real_structured_skill_fallback_without_false_failure(self) -> None:
        source = HERE / "skills" / "polar_srr_flowform.yaml"
        (self.skills_root / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

        response = self.client.post("/api/paper-search", data=dumps({"query": "FlowForm"}), content_type="application/yaml")

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = loads(response.get_data(as_text=True))
        self.assertTrue(payload["success"])
        self.assertEqual(payload["source"], "skills_fallback")
        self.assertEqual(payload["total_matches"], 1)
        self.assertEqual(payload["results"][0]["title"], "Polar-SRR FlowForm 60 GHz handoff")
        self.assertFalse(payload["solver_execution"])
        self.assertFalse(payload["scientific_success"])

    def test_paper_search_index_failure_remains_an_actionable_error(self) -> None:
        with patch.object(app, "_load_challenge_papers", side_effect=ValueError("unavailable")):
            response = self.client.post("/api/paper-search", data=dumps({"query": "metasurface"}), content_type="application/yaml")

        self.assertEqual(response.status_code, 503)
        self.assertFalse(loads(response.get_data(as_text=True))["success"])
        self.assertEqual(loads(response.get_data(as_text=True))["error"], "Paper index unavailable.")
        self.assertNotIn("results", loads(response.get_data(as_text=True)))


if __name__ == "__main__":
    unittest.main()
