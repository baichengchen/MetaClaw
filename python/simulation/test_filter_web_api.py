"""Web API tests for the Filter Designer (/filter + /api/filter/*).

The HFSS validation job is exercised through the real job queue but with the
worker-side handler patched, so no solver is launched by this suite.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from metaclaw_core.yaml_io import loads, dumps


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app


def yaml_reply(response):
    assert response.mimetype == "application/yaml"
    return loads(response.get_data())


DEMO_SPEC = {
    "f0_hz": 2.44e9,
    "bw_hz": 2.0e8,
    "order": 4,
    "return_loss_db": 20.0,
    "tx_zeros": [1.8, -1.8],
}
DEMO_TEXT = (
    "four pole filter at 2.44 GHz, 200 MHz bandwidth, 20 dB return loss, "
    "two transmission zeros"
)
HYDRA_CROSS = [
    {"nodes": [2, 4], "value": 0.2838156675243346},
    {"nodes": [2, 6], "value": -0.2034286500669322},
    {"nodes": [4, 6], "value": -0.5720057886111216},
]
HYDRA_SPEC = {
    "f0_hz": 2.44e9,
    "bw_hz": 2.0e8,
    "order": 6,
    "return_loss_db": 20.0,
    "tx_zeros": [-2.4, -1.35, 1.55, 2.8],
    "topology": "parallel_3x2_6",
    "technology": "lumped",
    "cross_couplings": HYDRA_CROSS,
}
HYDRA_TEXT = (
    "A 3-to-1 divider feeding parallel paths that recombine, with arbitrary "
    "cross-couplings"
)


class FilterDesignApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.app.test_client()

    def _design(self, body):
        return self.client.post("/api/filter/design", data=dumps(body), content_type="application/yaml")

    def test_filter_page_renders_with_nonced_scripts(self) -> None:
        response = self.client.get("/filter")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("MetaClaw Filter Designer", html)
        self.assertIn('src="/static/control-auth.js"', html)
        self.assertNotIn("{{ csp_nonce }}", html)  # nonce must be substituted
        self.assertIn("const compatibilityHfssEnabled = false;", html)
        self.assertIn("Run native HFSS", html)
        self.assertIn("/api/filter/canonical-hfss", html)
        self.assertIn("Hydra-6 three-path candidate", html)
        self.assertIn('value="parallel_3x2_6"', html)

    def test_valid_spec_returns_full_design_payload(self) -> None:
        response = self._design({"spec": DEMO_SPEC})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_reply(response)
        for key in (
            "ok",
            "coupling_matrix",
            "coupling_matrix_transversal",
            "coupling_matrix_folded",
            "response",
            "ideal_response",
            "geometry",
            "svg",
            "design_log",
            "couplings",
        ):
            self.assertIn(key, data, key)
        self.assertTrue(data["ok"])
        matrix = data["coupling_matrix"]
        self.assertEqual(len(matrix), DEMO_SPEC["order"] + 2)
        self.assertEqual(len(matrix[0]), DEMO_SPEC["order"] + 2)
        for curves in (data["response"], data["ideal_response"]):
            n = len(curves["f_hz"])
            self.assertGreater(n, 100)
            self.assertEqual(len(curves["s11_db"]), n)
            self.assertEqual(len(curves["s21_db"]), n)
        # Ideal lossless curve: mid-band |S21| should be near 0 dB.
        mid = len(data["ideal_response"]["s21_db"]) // 2
        self.assertGreater(data["ideal_response"]["s21_db"][mid], -0.5)
        self.assertTrue(str(data["svg"]).startswith("<svg"))
        geometry = data["geometry"]
        self.assertEqual(geometry["schema"], "metaclaw.filter-geometry/1.0")
        self.assertEqual(len(geometry["ports"]), 2)
        self.assertTrue(data["design_log"])
        self.assertTrue(all(isinstance(line, str) for line in data["design_log"]))

    def test_junk_body_returns_consistent_400(self) -> None:
        response = self._design([])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            yaml_reply(response),
            {"success": False, "error": "A YAML mapping is required."},
        )
        malformed = self.client.post(
            "/api/filter/design", data=b"{not-yaml", content_type="application/yaml"
        )
        self.assertEqual(malformed.status_code, 400)
        legacy = self.client.post("/api/filter/design", json={"spec": DEMO_SPEC})
        self.assertEqual(legacy.status_code, 415)

    def test_out_of_range_order_returns_clean_4xx(self) -> None:
        response = self._design({"spec": {**DEMO_SPEC, "order": 40}})
        self.assertEqual(response.status_code, 422)
        data = yaml_reply(response)
        self.assertFalse(data["success"])
        self.assertIn("order", data["error"])
        self.assertNotIn("Traceback", response.get_data(as_text=True))

    def test_invalid_spec_fields_are_rejected(self) -> None:
        cases = (
            {},  # missing everything
            {**DEMO_SPEC, "f0_hz": 5e12},  # above 100 GHz
            {**DEMO_SPEC, "bw_hz": -1.0},
            {**DEMO_SPEC, "return_loss_db": 90},
            {**DEMO_SPEC, "tx_zeros": [0.5]},  # inside passband
            {**DEMO_SPEC, "tx_zeros": [1.5, -1.5, 2.5]},  # > order-2 zeros
            {**DEMO_SPEC, "topology": "star"},
            {**DEMO_SPEC, "order": True},
        )
        for spec in cases:
            with self.subTest(spec=spec):
                response = self._design({"spec": spec})
                self.assertEqual(response.status_code, 422)
                self.assertFalse(yaml_reply(response)["success"])

    def test_extreme_json_integers_fail_cleanly_in_every_numeric_surface(self) -> None:
        enormous = 10**400
        cases = (
            ({**DEMO_SPEC, "f0_hz": enormous}, "f0_hz"),
            ({**DEMO_SPEC, "tx_zeros": [enormous]}, "tx_zeros"),
            (
                {
                    **HYDRA_SPEC,
                    "cross_couplings": [
                        {"nodes": [2, 4], "value": enormous},
                    ],
                },
                "cross_couplings",
            ),
        )
        for spec, expected in cases:
            with self.subTest(expected=expected):
                response = self._design({"spec": spec})
                self.assertEqual(response.status_code, 422)
                data = yaml_reply(response)
                self.assertFalse(data["success"])
                self.assertIn(expected, data["error"])
                self.assertNotIn("Traceback", response.get_data(as_text=True))

    def test_natural_language_spec_parses_to_expected_fields(self) -> None:
        response = self._design({"text": DEMO_TEXT})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        spec = yaml_reply(response)["spec"]
        self.assertEqual(spec["order"], 4)
        self.assertAlmostEqual(spec["f0_hz"], 2.44e9)
        self.assertAlmostEqual(spec["bw_hz"], 2.0e8)
        self.assertAlmostEqual(spec["return_loss_db"], 20.0)
        self.assertEqual(len(spec["tx_zeros"]), 2)
        self.assertAlmostEqual(sum(spec["tx_zeros"]), 0.0)  # symmetric pair

    def test_branched_example_selects_transversal_topology(self) -> None:
        response = self._design(
            {
                "text": (
                    "transversal branched four pole filter at 2.44 GHz, "
                    "200 MHz bandwidth, 20 dB return loss, two transmission zeros"
                )
            }
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(yaml_reply(response)["spec"]["topology"], "transversal")

    def test_natural_language_without_frequency_is_rejected(self) -> None:
        response = self._design({"text": "a really nice filter please"})
        self.assertEqual(response.status_code, 422)
        self.assertIn("frequency", yaml_reply(response)["error"].lower())

    def test_hydra_six_returns_graph_evidence_and_strict_cascade_control(self) -> None:
        response = self._design({"spec": HYDRA_SPEC})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_reply(response)
        self.assertEqual(data["spec"]["topology"], "parallel_3x2_6")
        self.assertEqual(data["spec"]["technology"], "lumped")
        self.assertEqual(data["spec"]["cross_couplings"], HYDRA_CROSS)
        self.assertIsNone(data["geometry"])
        self.assertIsNone(data["svg"])
        self.assertIsNone(data["couplings"])
        self.assertEqual(len(data["coupling_matrix"]), 8)
        self.assertEqual(len(data["coupling_matrix_cascade"]), 8)
        self.assertIn("graph", data["network"])
        self.assertEqual(data["network"]["fidelity"]["physical_mapping"], "not_provided")
        self.assertEqual(data["network"]["fidelity"]["full_wave_validation"], "not_run")
        graph = data["network"]["graph"]
        self.assertEqual(graph["node_labels"], ["S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L"])
        self.assertEqual(
            [path["nodes"] for path in graph["paths"]],
            [[1, 2], [3, 4], [5, 6]],
        )
        evidence = data["evidence"]
        self.assertEqual(evidence["fidelity"], "circuit-exact")
        self.assertTrue(evidence["circuit_exact"])
        self.assertLess(evidence["dense_complex_response_residual"], evidence["exact_tolerance"])
        self.assertFalse(evidence["scientific_spec_validated"])
        self.assertEqual(evidence["geometry_state"], "not-generated")
        self.assertEqual(evidence["hfss_state"], "not_run")
        control = evidence["cascade_negative_control"]
        self.assertFalse(control["circuit_exact"])
        self.assertTrue(control["expected_failure_observed"])
        self.assertEqual(control["shortest_path_resonators"], 6)
        self.assertEqual(control["finite_zero_bound"], 0)
        self.assertEqual(control["requested_finite_zeros"], 4)
        self.assertIn("requested_zeros_exceed_minimum_path_bound", control["failure_reasons"])
        performance = evidence["circuit_performance"]
        self.assertEqual(
            evidence["uniform_qu_sensitivity"]["assumed_unloaded_qu"], 600.0
        )
        self.assertEqual(data["response"]["qu_estimate"], 600.0)
        self.assertLess(performance["hydra_worst_s11_db"], -19.9)
        self.assertEqual(len(performance["transmission_zero_comparison"]), 4)
        self.assertTrue(
            all(
                row["hydra_below_display_floor"]
                for row in performance["transmission_zero_comparison"]
            )
        )
        self.assertEqual(len(data["cascade_response"]["f_hz"]), 401)

    def test_hydra_natural_language_defaults_without_frequency(self) -> None:
        response = self._design({"text": HYDRA_TEXT})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        spec = yaml_reply(response)["spec"]
        self.assertEqual(spec["topology"], "parallel_3x2_6")
        self.assertEqual(spec["technology"], "lumped")
        self.assertEqual(spec["order"], 6)
        self.assertEqual(spec["f0_hz"], 2.44e9)
        self.assertEqual(spec["bw_hz"], 2.0e8)
        self.assertEqual(spec["tx_zeros"], [-2.4, -1.35, 1.55, 2.8])
        self.assertEqual(spec["cross_couplings"], HYDRA_CROSS)

    def test_hydra_parser_recognizes_line_wrapped_three_to_one_phrase(self) -> None:
        spec, log = app._parse_filter_spec_text(
            "A 3-\nto-1 divider feeding parallel paths that recombine, with "
            "arbitrary cross-couplings"
        )
        self.assertEqual(spec["topology"], "parallel_3x2_6")
        self.assertEqual(spec["f0_hz"], 2.44e9)
        self.assertEqual(spec["bw_hz"], 2.0e8)
        self.assertEqual(spec["cross_couplings"], HYDRA_CROSS)
        self.assertTrue(any("Recognized Hydra-6" in line for line in log))

    def test_hydra_requires_order_six_and_circuit_only_technology(self) -> None:
        cases = (
            ({**HYDRA_SPEC, "order": 5}, "order=6"),
            ({**HYDRA_SPEC, "technology": "microstrip_open_loop"}, "circuit-only"),
        )
        for spec, expected in cases:
            with self.subTest(spec=spec):
                response = self._design({"spec": spec})
                self.assertEqual(response.status_code, 422)
                self.assertIn(expected, yaml_reply(response)["error"])

    def test_hydra_cross_couplings_are_strict_and_never_silently_dropped(self) -> None:
        bad_values = (
            None,
            [],
            [HYDRA_CROSS[0], HYDRA_CROSS[0], HYDRA_CROSS[2]],
            [HYDRA_CROSS[0], HYDRA_CROSS[1], {"nodes": [1, 2], "value": 0.1}],
            [HYDRA_CROSS[0], HYDRA_CROSS[1], {"nodes": [0, 3], "value": 0.1}],
            [HYDRA_CROSS[0], HYDRA_CROSS[1], {"nodes": [4, 6], "value": "0.2"}],
            [HYDRA_CROSS[0], HYDRA_CROSS[1], {"nodes": [4, 6], "value": 0.0}],
            [HYDRA_CROSS[0], HYDRA_CROSS[1], {"nodes": [4, 6], "value": 0.2, "x": 1}],
        )
        for cross_couplings in bad_values:
            with self.subTest(cross_couplings=cross_couplings):
                spec = {**HYDRA_SPEC, "cross_couplings": cross_couplings}
                response = self._design({"spec": spec})
                self.assertEqual(response.status_code, 422)
                self.assertIn("cross_couplings", yaml_reply(response)["error"])

        canonical = {**DEMO_SPEC, "cross_couplings": HYDRA_CROSS}
        response = self._design({"spec": canonical})
        self.assertEqual(response.status_code, 422)
        self.assertIn("only", yaml_reply(response)["error"])

    def test_hydra_allows_any_bounded_unique_interpath_pin_map(self) -> None:
        caller_selected = [
            {"nodes": [5, 2], "value": -0.125},
            {"nodes": [1, 4], "value": 0.2},
        ]
        validated = app._validated_filter_spec(
            {**HYDRA_SPEC, "cross_couplings": caller_selected}
        )
        self.assertEqual(
            validated["cross_couplings"],
            [
                {"nodes": [1, 4], "value": 0.2},
                {"nodes": [2, 5], "value": -0.125},
            ],
        )

        all_interpath_pairs = [
            (1, 3), (1, 4), (2, 3), (2, 4),
            (1, 5), (1, 6), (2, 5), (2, 6),
            (3, 5), (3, 6), (4, 5), (4, 6),
        ]
        maximum = [
            {"nodes": list(pair), "value": 0.01 * (index + 1)}
            for index, pair in enumerate(all_interpath_pairs)
        ]
        validated = app._validated_filter_spec(
            {**HYDRA_SPEC, "cross_couplings": maximum}
        )
        self.assertEqual(len(validated["cross_couplings"]), 12)

        with self.assertRaisesRegex(ValueError, "between 1 and 12"):
            app._validated_filter_spec(
                {
                    **HYDRA_SPEC,
                    "cross_couplings": maximum
                    + [{"nodes": [3, 1], "value": 0.5}],
                }
            )

        with self.assertRaisesRegex(ValueError, "duplicate pair 1-3"):
            app._validated_filter_spec(
                {
                    **HYDRA_SPEC,
                    "cross_couplings": [
                        {"nodes": [1, 3], "value": 0.1},
                        {"nodes": [3, 1], "value": 0.2},
                    ],
                }
            )

    def test_three_start_budget_retains_known_alternate_feasible_coverage(self) -> None:
        from filterlib.parallel_paths import (
            CrossCoupling,
            hydra6_spec,
            make_three_path_topology,
            synthesize_three_path,
        )

        topology = make_three_path_topology(
            (2, 2, 2),
            (
                CrossCoupling((2, 4), 0.30),
                CrossCoupling((2, 6), None),
                CrossCoupling((4, 6), None),
            ),
        )
        result = synthesize_three_path(
            hydra6_spec(), topology, n_starts=3, seed=0
        )
        self.assertTrue(result.exact)
        self.assertLess(result.residual, 1e-6)

    def test_custom_hydra_search_is_single_flight_and_always_releases(self) -> None:
        from filterlib import parallel_paths

        custom_spec = {
            **HYDRA_SPEC,
            "cross_couplings": [
                {"nodes": [2, 4], "value": 0.30},
                {"nodes": [2, 6], "value": -0.22},
                {"nodes": [4, 6], "value": -0.55},
            ],
        }
        real_synthesize = parallel_paths.synthesize_three_path
        search_started = threading.Event()
        release_search = threading.Event()
        observed_starts = []
        first_result = {}

        def blocking_synthesize(*args, **kwargs):
            observed_starts.append(kwargs.get("n_starts"))
            if kwargs.get("initial_matrix") is None:
                search_started.set()
                if not release_search.wait(timeout=10):
                    raise RuntimeError("controlled custom search timed out")
                raise RuntimeError("controlled custom topology rejection")
            return real_synthesize(*args, **kwargs)

        def run_first_custom_request() -> None:
            try:
                with app.app.test_client() as client:
                    response = client.post(
                        "/api/filter/design", data=dumps({"spec": custom_spec}), content_type="application/yaml"
                    )
                    first_result["status"] = response.status_code
                    first_result["data"] = yaml_reply(response)
            except BaseException as exc:  # pragma: no cover - surfaced below
                first_result["exception"] = exc

        with patch.object(
            parallel_paths, "synthesize_three_path", side_effect=blocking_synthesize
        ):
            worker = threading.Thread(target=run_first_custom_request)
            worker.start()
            try:
                self.assertTrue(search_started.wait(timeout=5))

                busy = self._design({"spec": custom_spec})
                self.assertEqual(busy.status_code, 429)
                self.assertEqual(busy.headers.get("Retry-After"), "5")
                busy_data = yaml_reply(busy)
                self.assertTrue(busy_data["retryable"])
                self.assertIn("one at a time", busy_data["error"])
                self.assertLess(len(busy_data["error"]), 256)

                canonical = self._design({"spec": HYDRA_SPEC})
                self.assertEqual(
                    canonical.status_code, 200, canonical.get_data(as_text=True)
                )
                existing = self._design({"spec": DEMO_SPEC})
                self.assertEqual(
                    existing.status_code, 200, existing.get_data(as_text=True)
                )
            finally:
                release_search.set()
                worker.join(timeout=10)

            self.assertFalse(worker.is_alive())
            self.assertNotIn("exception", first_result)
            self.assertEqual(first_result.get("status"), 422)
            self.assertIn(
                "bounded to three starts", first_result["data"]["error"]
            )

            # The first request's exception path must release the process gate.
            after_release = self._design({"spec": custom_spec})
            self.assertEqual(after_release.status_code, 422)
            self.assertNotEqual(after_release.status_code, 429)

        self.assertEqual(sorted(observed_starts), [1, 3, 3])


class FilterExportApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = app.app.test_client()
        design = cls.client.post("/api/filter/design", data=dumps({"spec": DEMO_SPEC}), content_type="application/yaml")
        assert design.status_code == 200, design.get_data(as_text=True)
        cls.design = yaml_reply(design)

    def test_export_geometry_json_round_trips(self) -> None:
        response = self.client.post(
            "/api/filter/export",
            data=dumps({"geometry": self.design["geometry"], "format": "yaml"}), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_reply(response)
        self.assertEqual(data["filename"], "filter_geometry.yaml")
        parsed = loads(data["content"])
        self.assertEqual(parsed, self.design["geometry"])
        self.assertEqual(parsed["schema"], "metaclaw.filter-geometry/1.0")

    def test_export_geometry_dxf(self) -> None:
        response = self.client.post(
            "/api/filter/export",
            data=dumps({"geometry": self.design["geometry"], "format": "dxf"}), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_reply(response)
        self.assertEqual(data["filename"], "filter_geometry.dxf")
        self.assertIn("LWPOLYLINE", data["content"])
        self.assertIn("EOF", data["content"])

    def test_export_response_s2p(self) -> None:
        response = self.client.post(
            "/api/filter/export",
            data=dumps({"response": self.design["response"], "format": "s2p"}), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_reply(response)
        self.assertEqual(data["filename"], "filter_response.s2p")
        self.assertIn("# HZ S RI R 50", data["content"])
        n_rows = sum(
            1
            for line in data["content"].splitlines()
            if line and not line.startswith(("!", "#"))
        )
        self.assertEqual(n_rows, len(self.design["response"]["f_hz"]))

    def test_export_rejects_bad_inputs(self) -> None:
        self.assertEqual(
            self.client.post("/api/filter/export", data=dumps([]), content_type="application/yaml").status_code, 400
        )
        self.assertEqual(
            self.client.post(
                "/api/filter/export", data=dumps({"format": "exe"}), content_type="application/yaml"
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/filter/export", data=dumps({"format": "dxf", "geometry": {"schema": "x"}}), content_type="application/yaml"
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/filter/export",
                data=dumps({"format": "s2p", "response": {"f_hz": [1.0]}}), content_type="application/yaml",
            ).status_code,
            422,
        )


class FilterHfssJobApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = app.app.test_client()
        design = cls.client.post("/api/filter/design", data=dumps({"spec": DEMO_SPEC}), content_type="application/yaml")
        assert design.status_code == 200, design.get_data(as_text=True)
        cls.geometry = yaml_reply(design)["geometry"]

    def test_validate_hfss_enqueues_and_status_returns_curves(self) -> None:
        fake_result = {
            "success": True,
            "message": "Compatibility-HFSS validation completed.",
            "fidelity": "compatibility-HFSS",
            "scientific_spec_validated": False,
            "s2p_path": "unused.s2p",
            "s2p": {
                "f_hz": [2.0e9, 2.44e9, 3.0e9],
                "s11_db": [-1.0, -25.0, -0.8],
                "s21_db": [-30.0, -0.2, -28.0],
            },
        }
        # Patch the worker-side handler: the queue/status plumbing stays real,
        # but no AEDT process is launched by the test suite.
        with patch.dict(
            os.environ, {"METACLAW_ALLOW_COMPATIBILITY_FILTER_HFSS": "1"}
        ), patch.object(app, "_run_filter_hfss_validate_job", return_value=fake_result):
            response = self.client.post(
                "/api/filter/validate-hfss", data=dumps({"geometry": self.geometry}), content_type="application/yaml"
            )
            self.assertEqual(
                response.status_code, 202, response.get_data(as_text=True)
            )
            payload = yaml_reply(response)
            self.assertTrue(payload["ok"])
            job_id = payload["job_id"]
            self.assertTrue(job_id)

            deadline = time.time() + 30.0
            status = None
            while time.time() < deadline:
                poll = self.client.get(f"/api/filter/hfss-status/{job_id}")
                self.assertEqual(poll.status_code, 200)
                status = yaml_reply(poll)
                if status.get("status") in ("success", "error"):
                    break
                time.sleep(0.2)
        self.assertIsNotNone(status)
        self.assertEqual(status.get("status"), "success", status)
        self.assertEqual(status.get("s2p"), fake_result["s2p"])
        self.assertEqual(status.get("fidelity"), "compatibility-HFSS")
        self.assertIs(status.get("scientific_spec_validated"), False)

    def test_validate_hfss_is_fail_closed_before_queue_by_default(self) -> None:
        with patch.dict(
            os.environ, {"METACLAW_ALLOW_COMPATIBILITY_FILTER_HFSS": ""}
        ), patch.object(
            app,
            "_start_action_job",
            side_effect=AssertionError("job queue must not be reached"),
        ):
            response = self.client.post(
                "/api/filter/validate-hfss", data=dumps({"geometry": self.geometry}), content_type="application/yaml"
            )
        self.assertEqual(response.status_code, 503)
        payload = yaml_reply(response)
        self.assertFalse(payload["success"])
        self.assertEqual(payload["fidelity"], "not-run")
        self.assertIs(payload["scientific_spec_validated"], False)
        self.assertIn("hash-bound SimIR", payload["error"])

    def test_validate_hfss_rejects_invalid_geometry(self) -> None:
        with patch.dict(
            os.environ, {"METACLAW_ALLOW_COMPATIBILITY_FILTER_HFSS": "1"}
        ):
            response = self.client.post(
                "/api/filter/validate-hfss", data=dumps({"geometry": {"schema": "nope"}}), content_type="application/yaml"
            )
        self.assertEqual(response.status_code, 422)
        self.assertFalse(yaml_reply(response)["success"])

    def test_validate_hfss_rejects_non_object_body(self) -> None:
        with patch.dict(
            os.environ, {"METACLAW_ALLOW_COMPATIBILITY_FILTER_HFSS": "1"}
        ):
            response = self.client.post("/api/filter/validate-hfss", data=dumps([]), content_type="application/yaml")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            yaml_reply(response),
            {"success": False, "error": "A YAML mapping is required."},
        )

    def test_hfss_status_unknown_job_is_404(self) -> None:
        response = self.client.get("/api/filter/hfss-status/does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertFalse(yaml_reply(response)["success"])


class HydraR3dProductApiTests(unittest.TestCase):
    """Construction-product surface; every test is explicitly no-solver."""

    def setUp(self) -> None:
        self.client = app.app.test_client()
        with app._FILTER_HYDRA_R3D_REGISTRY_LOCK:
            app._FILTER_HYDRA_R3D_REGISTRY.clear()

    def _generate(self):
        with patch.object(
            app,
            "_start_action_job",
            side_effect=AssertionError("Hydra-R3D construction routes must not queue a solver"),
        ), patch.object(
            app.subprocess,
            "Popen",
            side_effect=AssertionError("Hydra-R3D construction routes must not launch a process"),
        ):
            return self.client.post(
                "/api/filter/hydra-r3d/generate",
                data=dumps({"profile": "hydra-r3d-xband-v1"}), content_type="application/yaml",
            )

    def test_generate_is_server_owned_content_addressed_and_fullwave_closed(self) -> None:
        response = self._generate()
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        payload = yaml_reply(response)
        self.assertTrue(payload["success"])
        self.assertRegex(payload["artifact_id"], r"^hydra-r3d-[0-9a-f]{16}$")
        self.assertEqual(payload["stage"]["stage"], "generated")
        self.assertEqual(payload["stage"]["construction"]["state"], "not_run")
        self.assertIsNone(payload["construction"])
        self.assertFalse(payload["fullwave_action"]["enabled"])
        self.assertEqual(payload["fullwave_action"]["state"], "not_run")
        self.assertIs(payload["fullwave_action"]["scientific_spec_validated"], False)
        self.assertIn("HFSS has not been run", payload["fullwave_action"]["blockers"][0])

        design = payload["design"]
        self.assertEqual(design["design_id"], "hydra-r3d-xband-v1")
        self.assertEqual(design["physical_spec"]["physical_resonators"], 6)
        self.assertEqual(
            design["physical_spec"]["envelope"]["size_mm"],
            [127.0, 67.72, 28.32],
        )
        self.assertEqual(len(design["geometry"]["air_void_primitives"]), 25)
        self.assertEqual(len(design["geometry"]["ports"]), 2)
        self.assertEqual(len(design["geometry_sha256"]), 64)
        self.assertEqual(len(design["circuit_design_sha256"]), 64)

    def test_generate_rejects_client_matrix_geometry_and_unbounded_input(self) -> None:
        for body in (
            {"circuit_matrix": [[1.0]]},
            {"geometry": {"path": "../../outside"}},
            {"profile": "caller-selected"},
        ):
            with self.subTest(body=body):
                response = self.client.post("/api/filter/hydra-r3d/generate", data=dumps(body), content_type="application/yaml")
                self.assertEqual(response.status_code, 422)
                self.assertFalse(yaml_reply(response)["success"])
        response = self.client.post("/api/filter/hydra-r3d/generate", data=dumps([]), content_type="application/yaml")
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/filter/hydra-r3d/generate",
            data=dumps({"profile": "hydra-r3d-xband-v1", "padding": "x" * 5000}),
            content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 422)

    def test_construction_validation_is_hash_bound_idempotent_and_fetchable(self) -> None:
        generated = yaml_reply(self._generate())
        artifact_id = generated["artifact_id"]
        geometry_hash = generated["design"]["geometry_sha256"]

        mismatch = self.client.post(
            f"/api/filter/hydra-r3d/{artifact_id}/validate-construction",
            data=dumps({"geometry_sha256": "0" * 64}), content_type="application/yaml",
        )
        self.assertEqual(mismatch.status_code, 409)
        self.assertIn("does not match", yaml_reply(mismatch)["error"])

        with patch.object(
            app,
            "_start_action_job",
            side_effect=AssertionError("construction validation must not queue HFSS"),
        ):
            response = self.client.post(
                f"/api/filter/hydra-r3d/{artifact_id}/validate-construction",
                data=dumps({"geometry_sha256": geometry_hash}), content_type="application/yaml",
            )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        validated = yaml_reply(response)
        self.assertTrue(validated["validation_performed"])
        self.assertTrue(validated["construction"]["passed"])
        self.assertEqual(validated["stage"]["stage"], "construction_validated")
        checks = validated["construction"]["checks"]
        self.assertGreaterEqual(len(checks), 15)
        self.assertTrue(all(check["passed"] for check in checks))
        self.assertEqual(validated["construction"]["claims"]["hfss_run"], "not_run")
        self.assertIs(
            validated["construction"]["claims"]["scientific_spec_validated"], False
        )

        repeat = self.client.post(
            f"/api/filter/hydra-r3d/{artifact_id}/validate-construction",
            data=dumps({"geometry_sha256": geometry_hash}), content_type="application/yaml",
        )
        self.assertEqual(repeat.status_code, 200)
        self.assertFalse(yaml_reply(repeat)["validation_performed"])
        fetched = self.client.get(f"/api/filter/hydra-r3d/{artifact_id}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(yaml_reply(fetched)["stage"]["stage"], "construction_validated")

    def test_unknown_and_malformed_artifact_ids_are_404(self) -> None:
        for artifact_id in (
            "hydra-r3d-0000000000000000",
            "not-an-artifact",
            "hydra-r3d-../../outside",
        ):
            with self.subTest(artifact_id=artifact_id):
                response = self.client.get(
                    "/api/filter/hydra-r3d/" + artifact_id.replace("/", "%2F")
                )
                self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
